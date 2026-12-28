"""
Two-Stage Training Script for Physics-Guided Hidden Object Detection

Training stages:

    Stage 1 — Self-Supervised Physics Pre-Training (config.stage1_epochs):
        Training signal: PDE residual loss only (no segmentation labels).
        Only the PhysicsEncoder is updated.
        The visual backbone is frozen to preserve Task 1 representations.
        Unlabeled thermal sequences suffice for this stage.

        Objective: embed Fourier heat diffusion and Newton's cooling laws
        into the encoder latent space.  This gives the model a physical
        prior for recognizing hidden objects via their temperature decay.

    Stage 2 — Joint Fine-Tuning (remaining epochs):
        Training signal: seg loss + PDE loss + count loss (+ optional contrastive).
        All model components are trained end-to-end.
        The visual backbone uses a lower learning rate (pretrained features).

Frame times:
    Read from the dataset's Times/<sample>.npy (seconds) where it exists, otherwise
    frames are config.thermal_dt apart. They are passed to the encoder and the PDE loss.

Selection of the best epoch:
    With a validation list (config.val_source, by default <dataset>/val.txt if it exists) the
    best epoch is the one with the highest mIoU on it, and its checkpoint is scored once on
    config.eval_source after training ("Test mIoU"). A validation list that shares samples
    with config.train_source or config.eval_source is refused. Without one, config.eval_source
    selects the epoch, so the reported score is biased upwards, and a warning says so.

Success criteria:
    - Fewer missed fruits vs. RGB-only baseline.
    - Real-time on Jetson Orin (≤ 200% latency overhead).
    - Cross-species transfer: ≤ 5–10 labeled clips per new fruit type.

Usage:
    # Single GPU
    python train.py --dataset hiddenfruits --devices 0

    # Resume from a checkpoint written by this script (always continues in Stage 2)
    python train.py --devices 0 --continue logs/.../checkpoint/epoch-last.pth

    # Multi-GPU distributed
    python -m torch.distributed.launch --nproc_per_node=4 train.py \
        --dataset hiddenfruits --devices 0,1,2,3
"""

import os
import os.path as osp
import random
import sys
import time
import argparse
from easydict import EasyDict
from tqdm import tqdm

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.backends.cudnn as cudnn
from torch.nn.parallel import DistributedDataParallel

_HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, _HERE)

from configs.config_hiddenfruits import config
from models.builder import HiddenObjectsTask2, sync_batchnorm
from dataloader.thermal_sequence_dataset import (
    get_train_loader, get_val_loader, ThermalSequenceDataset, ThermalSequenceValPre,
)

from engine.engine import Engine
from engine.logger import get_logger
from engine.splits import check_val_list
from utils.lr_policy import WarmUpPolyLR
from utils.pyt_utils import all_reduce_tensor, ensure_dir, link_file, parse_devices
from utils.metric import hist_info, compute_score

try:
    from tensorboardX import SummaryWriter
    HAS_TB = True
except ImportError:
    HAS_TB = False

# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description='HiddenObjects Task 2 Training')
parser.add_argument('--ablate_alpha', action='store_true',
                    help='Ablation: replace learned alpha_map with constant alpha_min')
parser.add_argument('--ablate_k',     action='store_true',
                    help='Ablation: replace learned k_map with constant k_min')
parser.add_argument('--legacy_head_init', action='store_true',
                    help='Reproduce earlier runs: initialise the output layers of the alpha and k '
                         'heads of the physics encoder with the earlier, 8 times larger scale '
                         '(default: scaled by the number of inputs). No effect on weights that '
                         'a checkpoint provides')
parser.add_argument('--random_backbone', action='store_true',
                    help='Start the VMamba backbone from random weights. Without this flag its '
                         'pretrained weights are loaded, and a file that is missing or does '
                         'not fit is an error')
logger = get_logger()

os.environ['MASTER_PORT'] = '16006'


# ---------------------------------------------------------------------------
# Distributed helper
# ---------------------------------------------------------------------------

def average_gradients(params, world_size):
    """
    Replace the gradients of `params` by their mean over all processes.

    DistributedDataParallel does this for a forward pass that goes through the wrapper.
    Stage 1 calls forward_physics_pretrain on the unwrapped model, so it has to be done
    explicitly; without it every process trains its own copy of the parameters.
    Every process must call this with the same parameters having gradients, which holds
    here because all processes run the same graph. One all-reduce per call.
    """
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return
    flat = torch.cat([g.reshape(-1) for g in grads])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat.div_(world_size)
    offset = 0
    for g in grads:
        n = g.numel()
        g.copy_(flat[offset:offset + n].view_as(g))
        offset += n


def logged_values(engine, *losses):
    """
    The given scalar losses as floats, averaged over the processes. For logging only: the
    tensors are detached, so the gradients do not depend on this call. Every process must
    call it with the same number of losses.
    """
    values = torch.stack([loss.detach().float() for loss in losses])
    if engine.distributed:
        values = all_reduce_tensor(values, world_size=engine.world_size)
    return values.tolist()


# ---------------------------------------------------------------------------
# Evaluator (simple validation loop)
# ---------------------------------------------------------------------------

def evaluate(model, val_dataset, cfg, device):
    """Run validation and return mIoU."""
    model.eval()
    conf_mat = None
    preprocess = ThermalSequenceValPre(
        mean=cfg.norm_mean.tolist(), std=cfg.norm_std.tolist()
    )

    with torch.no_grad():
        for sample in tqdm(val_dataset, desc='Eval', leave=False):
            rgb       = sample['data'].unsqueeze(0).to(device)
            therm_seq = sample['thermal_seq'].unsqueeze(0).to(device)
            times     = sample['times'].unsqueeze(0).to(device)   # [1, T] seconds
            label     = sample['label'].numpy()

            pred = model(rgb, therm_seq, times=times)   # [1, C, H, W]
            pred = torch.argmax(pred, dim=1).squeeze(0).cpu().numpy()

            h, w = label.shape
            hist, labeled, correct = hist_info(cfg.num_classes, pred, label)
            if conf_mat is None:
                conf_mat = hist
            else:
                conf_mat += hist

    if conf_mat is None:
        return 0.0

    # compute_score(hist, correct, labeled) returns
    # (iou, mean_IoU, mean_IoU_no_back, freq_IoU, mean_pixel_acc, pixel_acc);
    # only the confusion matrix is needed for mIoU.
    mean_iou = compute_score(conf_mat, 0, 1)[1]
    return float(mean_iou)


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

with Engine(custom_parser=parser) as engine:
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Ablation overrides: update config in-place before model is built.
    # Gives each ablation its own log/checkpoint directory.
    # ------------------------------------------------------------------
    if args.ablate_alpha:
        config.ablate_alpha   = True
        config.log_dir        = config.log_dir + '_ablate_alpha'
        config.tb_dir         = osp.join(config.log_dir, 'tb')
        config.checkpoint_dir = osp.join(config.log_dir, 'checkpoint')
        config.log_dir_link   = config.log_dir   # else the default log folder becomes a link to this one
        config.log_file       = osp.join(config.log_dir, f'log_ablate_alpha.log')
        logger.info('[Ablation] alpha_map will be held constant at alpha_min.')
    if args.ablate_k:
        config.ablate_k       = True
        config.log_dir        = config.log_dir + '_ablate_k'
        config.tb_dir         = osp.join(config.log_dir, 'tb')
        config.checkpoint_dir = osp.join(config.log_dir, 'checkpoint')
        config.log_dir_link   = config.log_dir   # else the default log folder becomes a link to this one
        config.log_file       = osp.join(config.log_dir, f'log_ablate_k.log')
        logger.info('[Ablation] k_map will be held constant at k_min.')
    if args.legacy_head_init:
        config.legacy_head_init = True
        logger.info('[Legacy] the alpha and k output layers of the physics encoder start with '
                    'the scale of earlier versions (--legacy_head_init).')

    cudnn.benchmark = True
    seed = config.seed + (engine.local_rank if engine.distributed else 0)
    torch.manual_seed(seed)
    np.random.seed(seed)        # the augmentation draws from NumPy
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # -----------------------------------------------------------------------
    # Data loaders
    # -----------------------------------------------------------------------
    train_loader, train_sampler = get_train_loader(
        engine, config, num_frames=config.num_temporal_frames
    )
    # val_dataset selects the best epoch. test_dataset is scored once at the end, or is None
    # without a validation list: then the test list does the selecting.
    val_source = getattr(config, 'val_source', None)
    if val_source:
        check_val_list(
            val_source, (config.train_source, config.eval_source),
            'To train without a validation list, set val_source = None in the config: '
            'eval_source then selects the best epoch and its score is biased upwards.')
        _, val_dataset = get_val_loader(EasyDict({**config, 'eval_source': val_source}),
                                        num_frames=config.num_temporal_frames)
        _, test_dataset = get_val_loader(config, num_frames=config.num_temporal_frames)
        logger.info(f'Selection: best epoch by mIoU on {val_source}; {config.eval_source} is '
                    f'scored once at the end.')
    else:
        _, val_dataset = get_val_loader(config, num_frames=config.num_temporal_frames)
        test_dataset = None
        logger.warning(f'No validation list (val_source in the config): {config.eval_source} '
                       f'selects the best epoch, so its score is optimistically biased.')

    # An epoch cannot draw more batches than the loader provides (it drops the last
    # incomplete batch). config.niters_per_epoch is num_train_imgs // batch_size + 1,
    # which is one more than a training set of exactly num_train_imgs samples yields.
    batches_available = len(train_loader)
    if batches_available == 0:
        raise RuntimeError(
            f'The training set at {config.train_source} has fewer samples than one batch '
            f'(batch_size={config.batch_size}).')
    if config.niters_per_epoch > batches_available:
        logger.info(
            f'niters_per_epoch: config asks for {config.niters_per_epoch} iterations, the '
            f'training loader provides {batches_available} batches per epoch; using '
            f'{batches_available}.')
        config.niters_per_epoch = batches_available

    # -----------------------------------------------------------------------
    # TensorBoard
    # -----------------------------------------------------------------------
    if HAS_TB and ((engine.distributed and engine.local_rank == 0) or not engine.distributed):
        tb_dir = osp.join(
            config.tb_dir, time.strftime('%b%d_%d-%H-%M', time.localtime())
        )
        ensure_dir(config.tb_dir)
        tb = SummaryWriter(log_dir=tb_dir)
        engine.link_tb(tb_dir, osp.join(config.tb_dir, 'tb'))
    else:
        tb = None

    # -----------------------------------------------------------------------
    # Model & criterion
    # -----------------------------------------------------------------------
    criterion = nn.CrossEntropyLoss(
        reduction='mean', ignore_index=config.background
    )

    sync_bn = bool(getattr(config, 'sync_bn', False)) and engine.distributed
    if engine.distributed:
        logger.info(
            f'{engine.world_size} processes: config.batch_size={config.batch_size} is the batch '
            f'size of each process (effective batch size '
            f'{config.batch_size * engine.world_size}), and BatchNorm statistics are computed '
            + ('over all processes (sync_bn = True).' if sync_bn else
               'per process (sync_bn = False in the config).'))
    elif getattr(config, 'sync_bn', False):
        logger.info('sync_bn = True in the config has no effect with one process.')

    # A resumed run takes every weight from its checkpoint
    model = HiddenObjectsTask2(
        cfg=config, criterion=criterion,
        load_backbone_weights=not (args.random_backbone or engine.continue_state_object),
    )

    # -----------------------------------------------------------------------
    # Distributed setup
    # -----------------------------------------------------------------------
    if sync_bn:
        model = sync_batchnorm(model)
    if engine.distributed:
        model.cuda()
        model = DistributedDataParallel(
            model,
            device_ids=[engine.local_rank],
            output_device=engine.local_rank,
            find_unused_parameters=True,  # some heads may be skipped in Stage 1
        )
    else:
        model.to(device)

    engine.register_state(
        dataloader=train_loader, model=model, optimizer=None
    )

    # Checkpoints are written during Stage 2 only, so --continue always resumes inside
    # Stage 2: Stage 1 is skipped, and the checkpoint is restored further down, once the
    # Stage 2 optimizer whose state it holds has been created.
    resuming = bool(engine.continue_state_object)
    # With both maps constant the PDE loss depends on no weight, so Stage 1 cannot train.
    both_ablated = config.ablate_alpha and config.ablate_k
    stage1_epochs_to_run = 0 if resuming or both_ablated else config.stage1_epochs

    # -----------------------------------------------------------------------
    # Stage 1: Self-supervised physics pre-training
    # -----------------------------------------------------------------------

    logger.info('=' * 60)
    logger.info('Stage 1: Self-supervised Physics Pre-Training')
    if resuming:
        logger.info(f'  Skipped: resuming from {engine.continue_state_object}')
    elif both_ablated:
        logger.info('  Skipped: --ablate_alpha and --ablate_k hold both maps constant, so the '
                    'PDE loss has nothing to train.')
    else:
        logger.info(f'  Epochs: {config.stage1_epochs}')
        logger.info(f'  Only PhysicsEncoder is trained (backbone frozen).')
    logger.info('=' * 60)

    # Freeze backbone during Stage 1
    if engine.distributed:
        model.module.freeze_backbone()
    else:
        model.freeze_backbone()

    # Stage 1 optimizer: only PhysicsEncoder parameters
    if engine.distributed:
        phy_params = list(model.module.physics_encoder.parameters())
    else:
        phy_params = list(model.physics_encoder.parameters())

    optimizer_s1 = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, phy_params),
        lr=config.stage1_lr,
        weight_decay=config.weight_decay,
    )

    total_iter_s1 = config.stage1_epochs * config.niters_per_epoch
    lr_s1 = WarmUpPolyLR(
        config.stage1_lr, config.lr_power, total_iter_s1,
        config.niters_per_epoch * 5  # 5-epoch warmup
    )

    model.train()
    best_mean_iou = 0.0
    best_epoch    = 0
    best_ckpt     = None      # file of the best epoch

    for epoch in range(1, stage1_epochs_to_run + 1):
        if engine.distributed:
            train_sampler.set_epoch(epoch)

        pbar = tqdm(
            range(config.niters_per_epoch),
            desc=f'Stage1 Epoch {epoch}/{config.stage1_epochs}',
            file=sys.stdout,
        )
        dataloader = iter(train_loader)
        sum_pde = 0.0

        for idx in pbar:
            engine.update_iteration(epoch, idx)
            batch = next(dataloader)

            # Learning rate of this iteration, set before the optimizer step
            cur_iter = (epoch - 1) * config.niters_per_epoch + idx
            lr_now = lr_s1.get_lr(cur_iter)
            for pg in optimizer_s1.param_groups:
                pg['lr'] = lr_now

            rgb       = batch['data'].to(device, non_blocking=True)
            therm_seq = batch['thermal_seq'].to(device, non_blocking=True)
            T_amb_b   = batch['T_amb'].to(device, non_blocking=True)
            times     = batch['times'].to(device, non_blocking=True)   # [B, T] seconds

            # Stage 1: physics pre-training forward
            _model = model.module if engine.distributed else model
            pde_loss, phy_dict = _model.forward_physics_pretrain(
                rgb, therm_seq, T_amb=T_amb_b.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1),
                times=times,
            )

            optimizer_s1.zero_grad()
            pde_loss.backward()
            if engine.distributed:
                # Keep the PhysicsEncoder identical on all processes (see average_gradients)
                average_gradients(phy_params, engine.world_size)
            torch.nn.utils.clip_grad_norm_(phy_params, max_norm=1.0)
            optimizer_s1.step()

            pde_value, = logged_values(engine, pde_loss)
            sum_pde += pde_value
            pbar.set_description(
                f'Stage1 {epoch}/{config.stage1_epochs} '
                f'pde={pde_value:.4f} avg={sum_pde/(idx+1):.4f} lr={lr_now:.2e}'
            )

        if tb and ((engine.distributed and engine.local_rank == 0) or not engine.distributed):
            tb.add_scalar('stage1/pde_loss', sum_pde / config.niters_per_epoch, epoch)

    if not (resuming or both_ablated):
        logger.info('Stage 1 complete.')

    # -----------------------------------------------------------------------
    # Stage 2: Joint fine-tuning
    # -----------------------------------------------------------------------

    logger.info('=' * 60)
    logger.info('Stage 2: Joint Fine-Tuning')
    logger.info(f'  Epochs: {config.nepochs - config.stage1_epochs}')
    logger.info(f'  Full model: backbone + physics encoder + PCAF + decoder.')
    logger.info(f'  Learning rate: {config.lr:.2e} for the new modules, '
                f'x{config.backbone_lr_scale} for the backbone.')
    logger.info('=' * 60)

    # Unfreeze backbone for joint training
    if engine.distributed:
        model.module.unfreeze_backbone()
    else:
        model.unfreeze_backbone()

    # Stage 2 optimizer: parameter groups with different LRs
    _model = model.module if engine.distributed else model
    param_groups = _model.parameter_groups(
        base_lr=config.lr,
        backbone_lr_scale=config.backbone_lr_scale,
    )

    # Learning-rate scale of each group relative to config.lr: 1.0 for the new modules,
    # config.backbone_lr_scale for the backbone. The schedule below multiplies by it;
    # writing one value to every group would cancel the backbone's lower rate.
    lr_scales = [pg['lr'] for pg in _model.parameter_groups(
        base_lr=1.0, backbone_lr_scale=config.backbone_lr_scale)]

    optimizer = torch.optim.AdamW(
        param_groups, betas=(0.9, 0.999), weight_decay=config.weight_decay
    )

    stage2_epochs = config.nepochs - config.stage1_epochs
    total_iter_s2 = stage2_epochs * config.niters_per_epoch
    lr_s2 = WarmUpPolyLR(
        config.lr, config.lr_power, total_iter_s2,
        config.niters_per_epoch * config.warm_up_epoch,
    )

    engine.register_state(dataloader=train_loader, model=model, optimizer=optimizer)

    # The ablations change the forward pass but no weight, so a checkpoint cannot show
    # them by itself: record them in every checkpoint.
    ablation = {'ablate_alpha': bool(getattr(config, 'ablate_alpha', False)),
                'ablate_k':     bool(getattr(config, 'ablate_k', False))}
    engine.checkpoint_settings = ablation

    # Resume: restore model and optimizer, continue with the epoch after the saved one.
    start_epoch = 1
    if resuming:
        engine.restore_checkpoint()          # sets engine.state.epoch = saved epoch + 1
        saved_epoch = engine.state.epoch - 1
        if engine.restored_settings is None:
            logger.warning(
                'The checkpoint does not record whether it was trained with --ablate_alpha '
                f'or --ablate_k. Continuing with the settings of this run: {ablation}.')
        else:
            differing = {k: v for k, v in ablation.items()
                         if bool(engine.restored_settings.get(k, False)) != v}
            if differing:
                raise RuntimeError(
                    f'{engine.continue_state_object} was trained with '
                    f'{dict(engine.restored_settings)}, but this run has {ablation}. '
                    f'Pass the same --ablate_alpha / --ablate_k flags as the original run.')
        start_epoch = engine.state.epoch - config.stage1_epochs
        if start_epoch < 2:
            raise RuntimeError(
                f'{engine.continue_state_object} was saved at epoch {saved_epoch}, but '
                f'checkpoints are written in Stage 2 only, i.e. after epoch '
                f'{config.stage1_epochs}. It does not belong to this configuration.')
        logger.info(f'Resumed from epoch {saved_epoch}; continuing with Stage 2 epoch '
                    f'{start_epoch}/{stage2_epochs}.')
        if start_epoch > stage2_epochs:
            logger.info('The checkpoint is from the last epoch: nothing left to train.')

        # The best score is not stored in the checkpoint. Validate the restored model
        # once so that later epochs are compared with it and not with zero.
        if (not engine.distributed) or (engine.local_rank == 0):
            model.eval()
            best_mean_iou = evaluate(
                model.module if engine.distributed else model,
                val_dataset, config, device,
            )
            best_epoch = saved_epoch
            best_ckpt  = osp.realpath(engine.continue_state_object)   # epoch-last.pth is a link
            logger.info(f'[Epoch {saved_epoch}] mIoU of the restored model = '
                        f'{best_mean_iou:.4f}')

    model.train()

    for epoch in range(start_epoch, stage2_epochs + 1):
        global_epoch = config.stage1_epochs + epoch

        if engine.distributed:
            train_sampler.set_epoch(global_epoch)

        pbar = tqdm(
            range(config.niters_per_epoch),
            desc=f'Stage2 Epoch {epoch}/{stage2_epochs}',
            file=sys.stdout,
        )
        dataloader = iter(train_loader)
        sum_total = 0.0
        sum_seg   = 0.0
        sum_pde   = 0.0

        for idx in pbar:
            engine.update_iteration(global_epoch, idx)
            batch = next(dataloader)

            # Learning rate of this iteration, set before the optimizer step: the
            # schedule value times each group's scale. (Rates stored in a restored
            # optimizer are therefore never used.)
            cur_iter = (epoch - 1) * config.niters_per_epoch + idx
            lr_now = lr_s2.get_lr(cur_iter)
            for pg, scale in zip(optimizer.param_groups, lr_scales):
                pg['lr'] = lr_now * scale

            rgb       = batch['data'].to(device, non_blocking=True)
            therm_seq = batch['thermal_seq'].to(device, non_blocking=True)
            label     = batch['label'].to(device, non_blocking=True)
            T_amb_b   = batch['T_amb'].to(device, non_blocking=True)
            count_gt  = batch['count_gt'].to(device, non_blocking=True)
            times     = batch['times'].to(device, non_blocking=True)   # [B, T] seconds

            # Ignore samples where count annotation is unavailable
            count_gt_in = count_gt if (count_gt >= 0).all() else None

            total_loss, losses = model(
                rgb, therm_seq, label=label,
                count_gt=count_gt_in,
                T_amb=T_amb_b.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1),
                times=times,
            )

            # Backpropagate this process's own loss: DistributedDataParallel averages
            # the gradients over the processes. The mean loss over the processes is for
            # logging only; backpropagating through it would divide every gradient by
            # world_size on top of that average.
            loss_value, seg_value, pde_value = logged_values(
                engine, total_loss, losses['seg'], losses['pde'])

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                _model.trainable_parameters(), max_norm=1.0
            )
            optimizer.step()

            sum_total += loss_value
            sum_seg   += seg_value
            sum_pde   += pde_value

            pbar.set_description(
                f'S2 {epoch}/{stage2_epochs} '
                f'loss={loss_value:.3f} '
                f'seg={seg_value:.3f} '
                f'pde={pde_value:.4f} '
                f'lr={lr_now:.2e}'
            )

        # TensorBoard
        n = config.niters_per_epoch
        if tb and ((engine.distributed and engine.local_rank == 0) or not engine.distributed):
            tb.add_scalar('stage2/total_loss', sum_total / n, global_epoch)
            tb.add_scalar('stage2/seg_loss',   sum_seg   / n, global_epoch)
            tb.add_scalar('stage2/pde_loss',   sum_pde   / n, global_epoch)

        # Checkpoint and validation
        save_cond = (
            (global_epoch >= config.checkpoint_start_epoch)
            and (global_epoch % config.checkpoint_step == 0)
        ) or (epoch == stage2_epochs)

        if save_cond:
            is_rank0 = (not engine.distributed) or (engine.local_rank == 0)
            if is_rank0:
                engine.save_and_link_checkpoint(
                    config.checkpoint_dir,
                    config.log_dir,
                    config.log_dir_link,
                )

            # Validation
            torch.cuda.empty_cache()
            if is_rank0:
                model.eval()
                mean_iou = evaluate(
                    model.module if engine.distributed else model,
                    val_dataset, config, device,
                )
                logger.info(
                    f'[Epoch {global_epoch}] mIoU = {mean_iou:.4f} '
                    f'(best = {best_mean_iou:.4f} @ epoch {best_epoch})'
                )
                if tb:
                    tb.add_scalar('val/mIoU', mean_iou, global_epoch)

                if mean_iou > best_mean_iou:
                    # Remove previous best checkpoint to save disk space
                    old_ckpt = osp.join(config.checkpoint_dir, f'epoch-{best_epoch}.pth')
                    if osp.exists(old_ckpt):
                        os.remove(old_ckpt)
                    best_mean_iou = mean_iou
                    best_epoch    = global_epoch
                    best_ckpt     = osp.join(config.checkpoint_dir, f'epoch-{best_epoch}.pth')
                else:
                    cur_ckpt = osp.join(config.checkpoint_dir, f'epoch-{global_epoch}.pth')
                    if osp.exists(cur_ckpt):
                        os.remove(cur_ckpt)
                    # epoch-last.pth pointed at the file just removed: point it at the
                    # checkpoint that is kept, so that it can be passed to --continue.
                    last_link = osp.join(config.checkpoint_dir, 'epoch-last.pth')
                    kept_ckpt = osp.join(config.checkpoint_dir, f'epoch-{best_epoch}.pth')
                    if osp.exists(kept_ckpt):
                        link_file(kept_ckpt, last_link)
                    elif osp.lexists(last_link):
                        os.remove(last_link)

                model.train()

    logger.info(f'Training complete. Best mIoU = {best_mean_iou:.4f} @ epoch {best_epoch}.')

    # -----------------------------------------------------------------------
    # Test score of the best epoch (only with a validation list)
    # -----------------------------------------------------------------------
    if test_dataset is not None and ((not engine.distributed) or engine.local_rank == 0):
        if best_ckpt is None:
            logger.warning('No epoch was selected on the validation list, so the test list was '
                           'not scored.')
        else:
            _model.load_state_dict(torch.load(best_ckpt, map_location='cpu')['model'])
            test_iou = evaluate(_model, test_dataset, config, device)
            logger.info(f'Test mIoU: {test_iou:.4f}  (checkpoint of epoch {best_epoch}, '
                        f'{config.eval_source})')
            if tb:
                tb.add_scalar('test/mIoU', test_iou, best_epoch)

    if tb:
        tb.close()
