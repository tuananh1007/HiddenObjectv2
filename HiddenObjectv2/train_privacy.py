"""
Privacy-Suppression Training Script — IJCV Revision

Option A: Entropy-Maximization Regularization

The goal is to show that a simple privacy loss applied during fruit training
causes the model to "forget" how to detect persons (cross-domain), while
maintaining fruit detection accuracy.

Method:
  - Train normally on fruit data (Stage 2 joint fine-tuning, no Stage 1).
  - For each fruit batch, also sample a FLIR person thermal frame.
  - Pass the FLIR person frame through the model (no label — inference mode
    for privacy loss only).
  - Compute entropy-maximization loss:
        L_priv = -mean(H(softmax(logits)))
    where H(p) = -sum(p * log(p + eps)).
    This pushes the model toward *uniform* predictions on person frames,
    i.e., maximum uncertainty = privacy protection.
  - Total loss = L_fruit + privacy_lambda * L_priv

Starting from a pretrained fruit checkpoint (--resume), so Stage 1 is skipped. The model
is rebuilt from the settings stored in that checkpoint (thermal encoder, temporal PCAF,
...) and every weight has to fit; otherwise the script stops. For a checkpoint without
stored settings, --backbone, --num-frames, --img-h and --img-w describe the model.
Without --resume a new model is trained, whose vmamba_* backbone starts from its ImageNet
weights, or from random weights with --random-backbone. --legacy-head-init gives the
output layers of its physics encoder the initial scale of earlier versions; the
checkpoints of such a run record the choice as legacy_head_init.

The person frames come from <flir-dir>/train.txt. evaluate_privacy.py scores
<flir-dir>/test.txt, so the suppression is measured on frames that were not trained
on. The two lists still share frames and videos unless the dataset was built with
`tools/prepare_flir_adas_thermal.py --split-by-video`.

Selection of best.pth. With a fruit validation list (--val-file, or <data-dir>/val.txt if
it exists), best.pth is the checkpoint with the highest fruit mIoU on that list. After
training it is loaded again and scored once on the fruit test.txt ("Test fruit mIoU"). A
validation list that shares samples with train.txt or test.txt is refused. Without a
validation list the fruit test split selects the checkpoint, as in earlier versions; the
reported score is then biased upwards and a warning says so. Every checkpoint stores what
selected best.pth: 'selection_split' ('val' or 'test') and 'selection_file'. Its scores
('miou', 'best_miou') are on that split.

Usage:
    CUDA_VISIBLE_DEVICES=0 python train_privacy.py \\
        --resume logs/multiseed_synth_lc_seed42/ckpt/best.pth \\
        --privacy_lambda 0.5 \\
        --stage2_epochs 10 \\
        --devices 0

Reference:
    IJCV Revision — HiddenObject: Privacy-Aware Cross-Domain Suppression
"""

import os
import shlex
import sys
import time
import argparse
import logging

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:1280')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np

# ------------------------------------------------------------------
# Path setup
# ------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from dataloader.thermal_sequence_dataset import (
    ThermalSequenceDataset,
    ThermalSequenceTrainPre,
    ThermalSequenceValPre,
)

try:
    from tensorboardX import SummaryWriter
    HAS_TB = True
except ImportError:
    HAS_TB = False


# ===========================================================================
# Reuse SyntheticModel from train_synthetic.py
# ===========================================================================
import importlib.util
_ts_spec = importlib.util.spec_from_file_location(
    'train_synthetic',
    os.path.join(_HERE, 'tools', 'train_synthetic.py'),
)
_ts = importlib.util.module_from_spec(_ts_spec)
_ts_spec.loader.exec_module(_ts)
SyntheticModel = _ts.SyntheticModel
compute_miou   = _ts.compute_miou
TeeLogger      = _ts.TeeLogger

from tools.inspect_checkpoint import load_model_for_eval


# ===========================================================================
# Privacy loss: entropy maximization
# ===========================================================================

def entropy_maximization_loss(logits: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Push model predictions toward maximum uncertainty (uniform distribution)
    on person frames.  This is the privacy-suppression objective.

    Args:
        logits: [B, C, H, W]  raw segmentation logits from model forward pass.
        eps:    small constant for numerical stability inside log.

    Returns:
        Scalar loss (positive scalar).  Minimising this loss maximises entropy.

        We compute the normalised negative entropy (divided by log(C) so the
        range is [0, 1] regardless of num_classes):

            L_priv = 1 - mean_over_pixels(H(softmax(logits)) / log(C))

        When predictions are perfectly uniform H = log(C), so L_priv = 0.
        When predictions are perfectly confident H = 0, so L_priv = 1.

        Minimising L_priv pushes predictions toward the uniform distribution,
        maximising uncertainty / forgetting about person structure.
    """
    C = logits.shape[1]
    max_entropy = float(np.log(max(C, 2)))                 # log(C)

    probs  = F.softmax(logits, dim=1)                      # [B, C, H, W]
    log_p  = torch.log(probs + eps)                        # [B, C, H, W]
    # per-pixel entropy H = -sum_c p_c * log(p_c)
    H_pixel = -torch.sum(probs * log_p, dim=1)             # [B, H, W]
    # Normalise to [0, 1] and flip: 0 = max entropy (desired), 1 = confident
    L_priv = 1.0 - H_pixel.mean() / max_entropy
    return L_priv


# ===========================================================================
# Validation helper
# ===========================================================================

@torch.no_grad()
def validate(model, val_dataset, device, num_classes, log, val_hw=None, split_name='Val'):
    """mIoU on val_dataset, logged under split_name."""
    model.eval()
    all_preds  = []
    all_labels = []

    for i in range(len(val_dataset)):
        sample = val_dataset[i]
        rgb   = sample['data'].unsqueeze(0).to(device)
        therm = sample['thermal_seq'].unsqueeze(0).to(device)
        times = sample['times'].unsqueeze(0).to(device)
        lbl   = sample['label'].numpy()

        # Resize to training resolution (mirrors train_synthetic.py behaviour)
        if val_hw is not None:
            rgb   = F.interpolate(rgb,   size=val_hw, mode='bilinear', align_corners=False)
            therm = F.interpolate(therm, size=val_hw, mode='bilinear', align_corners=False)

        seg_out = model(rgb, therm, times=times)  # [1, C, H, W]

        # Resize to label shape if needed
        lH, lW = lbl.shape
        if seg_out.shape[-2:] != (lH, lW):
            seg_out = F.interpolate(
                seg_out, size=(lH, lW), mode='bilinear', align_corners=False
            )

        pred = seg_out.argmax(1).squeeze(0).cpu().numpy()
        all_preds.append(pred.ravel())
        all_labels.append(lbl.ravel())

    all_preds  = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    miou, per_cls = compute_miou(all_preds, all_labels, num_classes,
                                 return_per_class=True)
    cls_str = '  '.join(f'IoU_cls{c}={v:.4f}'
                        for c, v in enumerate(per_cls)
                        if not np.isnan(v))
    log.info(f'      {split_name:<4} mIoU = {miou:.4f}  ({cls_str})')
    model.train()
    return miou


def check_val_list(data_dir: str, val_file: str):
    """
    Raise ValueError if the fruit validation list is empty or shares samples with the
    training or test list of data_dir. Selecting on training samples rewards memorising
    them, and selecting on test samples biases the test score.
    """
    def names(path):
        with open(path) as f:
            return {line.strip() for line in f if line.strip()}

    val = names(val_file)
    if not val:
        raise ValueError(f'The validation list {val_file} is empty.')
    for split in ('train', 'test'):
        other  = os.path.join(data_dir, f'{split}.txt')
        shared = sorted(val & names(other))
        if shared:
            raise ValueError(
                f'{len(shared)} of {len(val)} samples of the validation list {val_file} are also '
                f'in {other} (for example {shared[0]}). Remove them from one of the two lists, or '
                f'pass --val-file with a list of other samples. To train without a validation '
                f'split, remove {os.path.join(data_dir, "val.txt")} and leave out --val-file: the '
                f'test split then selects best.pth and its score is biased upwards.')


# ===========================================================================
# FLIR person loader (no labels needed — only thermal + RGB)
# ===========================================================================

def build_flir_loader(flir_dir: str, num_frames: int, batch_size: int,
                      num_workers: int, split: str = 'train',
                      img_h: int = 120, img_w: int = 160,
                      thermal_dt: float = 0.1) -> DataLoader:
    """
    Build a DataLoader for FLIR person thermal sequences.
    split='train' reads train.txt and split='val' reads test.txt. Training must use
    'train': evaluate_privacy.py measures the suppression on test.txt.
    thermal_dt: seconds between frames, for samples without a Times/ file.

    Labels are loaded by the dataset class but ignored in the training loop.
    """
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    split_file = os.path.join(flir_dir, 'test.txt' if split == 'val' else 'train.txt')

    setting = {
        'rgb_root':       os.path.join(flir_dir, 'RGB'),
        'rgb_format':     '.png',
        'thermal_root':   os.path.join(flir_dir, 'Thermal'),
        'thermal_format': '.npy',
        'gt_root':        os.path.join(flir_dir, 'Label'),
        'gt_format':      '.png',
        'transform_gt':   False,
        'count_root':     os.path.join(flir_dir, 'Counts'),
        'train_source':   split_file,
        'eval_source':    split_file,
        'class_names':    ['background', 'person'],
    }

    # Use val preprocessing (no augmentation) — we only need realistic person frames
    pre = ThermalSequenceValPre(mean=mean, std=std)
    dataset = ThermalSequenceDataset(
        setting=setting, split_name='val',
        preprocess=pre, num_frames=num_frames, frame_interval=thermal_dt,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, dataset


# ===========================================================================
# Argument parsing
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description='Privacy-suppression training via entropy maximization'
    )
    # ---- Data ----
    p.add_argument('--data-dir',
                   default='datasets/HiddenFruits_LowContrast',
                   help='Fruit training dataset directory')
    p.add_argument('--val-file',      default=None,
                   help='Fruit validation list that selects best.pth (default: '
                        '<data-dir>/val.txt if it exists; otherwise the fruit test split '
                        'selects the checkpoint and a warning is logged). It must not share '
                        'samples with train.txt or test.txt')
    p.add_argument('--flir-dir',
                   default='datasets/FLIR_ADAS_Person',
                   help='FLIR ADAS Person dataset directory (for privacy frames)')
    # ---- Model ----
    p.add_argument('--backbone',      default='vmamba_tiny',
                   choices=['stub', 'vmamba_tiny', 'vmamba_small'])
    p.add_argument('--random-backbone', action='store_true',
                   help='Start a vmamba_* backbone from random weights. Without this flag its '
                        'ImageNet weights are loaded, and a file that is missing or does not '
                        'fit is an error (the stub has no pretrained weights). Not allowed with '
                        '--resume, which takes all weights from the checkpoint')
    p.add_argument('--legacy-head-init', action='store_true',
                   help='Without --resume: initialise the output layers of the alpha and k heads '
                        'of the physics encoder with the earlier, 8 times larger scale, to '
                        'reproduce earlier runs (default: scaled by the number of inputs). Not '
                        'allowed with --resume, which takes all weights from the checkpoint')
    p.add_argument('--num-frames',    type=int, default=4)
    p.add_argument('--img-h',         type=int, default=120)
    p.add_argument('--img-w',         type=int, default=160)
    p.add_argument('--thermal-dt',    type=float, default=None,
                   help='Seconds between stored thermal frames, for samples without a '
                        'Times/<sample>.npy file (default: the value stored in the --resume '
                        'checkpoint, otherwise 0.1). The frames of the default --data-dir, the '
                        'low-contrast set, are 0.5 s apart: pass 0.5 for a copy of it without '
                        'Times/')
    # ---- Checkpoint ----
    p.add_argument('--resume',        default=None,
                   help='Path to pretrained fruit checkpoint (.pth) to start from')
    # ---- Privacy ----
    p.add_argument('--privacy_lambda', type=float, default=0.1,
                   help='Weight for entropy-maximization privacy loss '
                        '(0.05-0.2 recommended; higher = stronger privacy suppression)')
    # ---- Training ----
    p.add_argument('--stage2_epochs', type=int, default=10,
                   help='Number of Stage-2 fine-tuning epochs (no Stage 1)')
    p.add_argument('--batch-size',    type=int, default=2)
    p.add_argument('--lr',            type=float, default=6e-5)
    p.add_argument('--weight-decay',  type=float, default=0.01)
    p.add_argument('--num-workers',   type=int, default=4)
    # ---- Eval ----
    p.add_argument('--val-every',     type=int, default=2)
    p.add_argument('--ckpt-every',    type=int, default=5)
    # ---- Misc ----
    p.add_argument('--devices',       default='0',
                   help='GPU device id(s), e.g. "0"')
    p.add_argument('--seed',          type=int, default=42)
    p.add_argument('--log-dir',       default=None,
                   help='Override log directory')
    args = p.parse_args()
    if args.thermal_dt is not None and not args.thermal_dt > 0:
        p.error('--thermal-dt must be positive')
    if args.random_backbone and args.resume:
        p.error('--random-backbone cannot be combined with --resume: all weights come from the '
                'checkpoint')
    if args.legacy_head_init and args.resume:
        p.error('--legacy-head-init cannot be combined with --resume: all weights come from the '
                'checkpoint')
    return args


# ===========================================================================
# Main
# ===========================================================================

def main():
    args = parse_args()
    data_dir_arg = args.data_dir      # as given, for model_config

    # ------------------------------------------------------------------
    # Resolve paths
    # ------------------------------------------------------------------
    if not os.path.isabs(args.data_dir):
        args.data_dir = os.path.join(_HERE, args.data_dir)
    if not os.path.isabs(args.flir_dir):
        args.flir_dir = os.path.join(_HERE, args.flir_dir)
    if args.val_file is not None:
        if not os.path.isabs(args.val_file):
            args.val_file = os.path.join(_HERE, args.val_file)
        if not os.path.isfile(args.val_file):
            raise FileNotFoundError(f'--val-file {args.val_file} does not exist')
    else:
        default_val = os.path.join(args.data_dir, 'val.txt')
        args.val_file = default_val if os.path.isfile(default_val) else None
    if args.val_file is not None:
        check_val_list(args.data_dir, args.val_file)     # before anything is written

    # ------------------------------------------------------------------
    # Device & reproducibility
    # ------------------------------------------------------------------
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.backends.cudnn.benchmark = False

    # ------------------------------------------------------------------
    # Log directory
    # ------------------------------------------------------------------
    log_dir = args.log_dir or os.path.join(_HERE, 'logs', 'privacy_suppression')
    ckpt_dir = os.path.join(log_dir, 'ckpt')
    os.makedirs(ckpt_dir, exist_ok=True)

    log = TeeLogger(os.path.join(log_dir, 'train.log'))

    tb = None
    if HAS_TB:
        tb = SummaryWriter(log_dir=os.path.join(log_dir, 'tb'))
        log.info(f'TensorBoard logs → {os.path.join(log_dir, "tb")}')

    # ------------------------------------------------------------------
    # Build model (before the datasets, which need its thermal_dt)
    # ------------------------------------------------------------------
    t0 = time.time()
    if args.resume:
        log.info(f'  Loading checkpoint: {args.resume}')
        model, cfg = load_model_for_eval(
            args.resume, device, passes_times=True, num_classes=2,
            backbone_type=args.backbone, num_frames=args.num_frames,
            img_size=(args.img_h, args.img_w), thermal_dt=args.thermal_dt)
        args.thermal_dt = cfg['thermal_dt']
        log.info(f'  All weights loaded  (thermal encoder {cfg["thermal_encoder"]}, '
                 f'temporal PCAF {"on" if cfg["temporal_pcaf"] else "off"})')
    else:
        log.info('  No --resume checkpoint given; starting from scratch.')
        if args.thermal_dt is None:
            args.thermal_dt = 0.1
        model = SyntheticModel(
            num_classes=2,
            physics_hidden_dim=64,
            physics_out_dim=64,
            num_temporal_frames=args.num_frames,
            decoder_dim=128,
            pcaf_num_heads=4,
            img_size=(args.img_h, args.img_w),
            backbone_type=args.backbone,
            temporal_pcaf=False,
            w_contrast=0.0,
            thermal_dt=args.thermal_dt,
            pretrained_backbone=not args.random_backbone,
            legacy_head_init=args.legacy_head_init,
        ).to(device)
    # Stored in every checkpoint, so that evaluate_privacy.py can rebuild the model. The
    # split that selects best.pth is added below
    ckpt_meta = {'model_config': {**model.model_config, 'data': data_dir_arg,
                                  'num_frames': args.num_frames}}
    if not args.resume:
        # How the physics encoder started. With --resume its weights come from that file,
        # which is the place to look
        ckpt_meta['legacy_head_init'] = args.legacy_head_init
    log.info(f'  Model built in {time.time() - t0:.1f}s')
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    log.info(f'  Total params: {total_params:.2f}M')
    log.info('')

    # ------------------------------------------------------------------
    # Fruit dataset
    # ------------------------------------------------------------------
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    fruit_setting = {
        'rgb_root':       os.path.join(args.data_dir, 'RGB'),
        'rgb_format':     '.png',
        'thermal_root':   os.path.join(args.data_dir, 'Thermal'),
        'thermal_format': '.npy',
        'gt_root':        os.path.join(args.data_dir, 'Label'),
        'gt_format':      '.png',
        'transform_gt':   False,
        'count_root':     os.path.join(args.data_dir, 'Counts'),
        'train_source':   os.path.join(args.data_dir, 'train.txt'),
        'eval_source':    os.path.join(args.data_dir, 'test.txt'),
        'class_names':    ['background', 'fruit'],
    }
    selection_file = args.val_file or fruit_setting['eval_source']
    ckpt_meta['selection_split'] = 'val' if args.val_file else 'test'
    ckpt_meta['selection_file']  = selection_file

    train_pre = ThermalSequenceTrainPre(
        crop_h=args.img_h, crop_w=args.img_w, mean=mean, std=std
    )
    val_pre = ThermalSequenceValPre(mean=mean, std=std)

    train_dataset = ThermalSequenceDataset(
        setting=fruit_setting, split_name='train',
        preprocess=train_pre, num_frames=args.num_frames, frame_interval=args.thermal_dt,
    )

    def _eval_dataset(source):
        return ThermalSequenceDataset(
            setting={**fruit_setting, 'eval_source': source}, split_name='val',
            preprocess=val_pre, num_frames=args.num_frames, frame_interval=args.thermal_dt,
        )

    # val_dataset selects best.pth. test_dataset is scored once at the end, or is None
    # when there is no validation split and the test split does the selecting.
    val_dataset  = _eval_dataset(selection_file)
    test_dataset = _eval_dataset(fruit_setting['eval_source']) if args.val_file else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
    )

    # ------------------------------------------------------------------
    # FLIR person loader (privacy frames, no labels used)
    # ------------------------------------------------------------------
    flir_loader, flir_dataset = build_flir_loader(
        flir_dir=args.flir_dir,
        num_frames=args.num_frames,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        split='train',
        img_h=args.img_h,
        img_w=args.img_w,
        thermal_dt=args.thermal_dt,
    )

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------
    log.info('=' * 65)
    log.info('  HiddenObject — Privacy-Suppression Training')
    log.info(f'  Device:         {device}')
    if args.legacy_head_init:
        log.info('  Physics encoder: the alpha and k output layers start with the scale of '
                 'earlier versions (--legacy-head-init)')
    log.info(f'  Backbone:       {args.backbone}'
             + ('  (random weights: --random-backbone)'
                if args.random_backbone and args.backbone != 'stub' else ''))
    log.info(f'  Fruit data:     {args.data_dir}')
    log.info(f'  FLIR person:    {args.flir_dir}  ({len(flir_dataset)} privacy sequences from train.txt)')
    log.info(f'  Privacy lambda: {args.privacy_lambda}')
    log.info(f'  Stage 2 epochs: {args.stage2_epochs}')
    log.info(f'  Train samples:  {len(train_dataset)}  Val samples: {len(val_dataset)}'
             + (f'  Test samples: {len(test_dataset)}' if test_dataset is not None else ''))
    if test_dataset is None:
        log.info(f'  WARNING: no validation split ({os.path.join(args.data_dir, "val.txt")} not '
                 f'found, --val-file not given): the fruit test split selects best.pth, so its '
                 f'score is optimistically biased.')
    else:
        log.info(f'  Selection:      best.pth by fruit mIoU on {args.val_file}; test split scored '
                 f'once at the end')
    log.info(f'  Resume from:    {args.resume}')
    log.info(f'  Thermal dt:     {args.thermal_dt} s (for samples without Times/)')
    log.info(f'  Log dir:        {log_dir}')
    log.info('=' * 65)

    # ------------------------------------------------------------------
    # Stage 2: Privacy-aware joint fine-tuning
    # ------------------------------------------------------------------
    log.info('--- Stage 2 (Privacy): Joint Fine-Tuning with Entropy Regularization ---')

    param_groups = [
        {'params': model.physics_encoder.parameters(),    'lr': args.lr},
        {'params': model.count_guided_attn.parameters(),  'lr': args.lr},
        {'params': model.pcaf.parameters(),               'lr': args.lr},
        {'params': model.decoder.parameters(),            'lr': args.lr},
        {'params': model.backbone.parameters(),           'lr': args.lr * 0.1},
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.stage2_epochs, eta_min=args.lr * 0.01
    )

    best_miou   = 0.0
    best_epoch  = 0
    best_path   = os.path.join(ckpt_dir, 'best.pth')
    flir_iter   = iter(flir_loader)   # cycle through FLIR privacy frames

    model.train()

    for epoch in range(1, args.stage2_epochs + 1):
        t_ep = time.time()
        sum_total = sum_fruit = sum_priv = 0.0
        n_iters = 0

        fruit_iter = iter(train_loader)

        for batch in fruit_iter:
            # ---- Fruit batch ----
            rgb       = batch['data'].to(device, non_blocking=True)
            therm_seq = batch['thermal_seq'].to(device, non_blocking=True)
            label     = batch['label'].to(device, non_blocking=True)
            T_amb_b   = batch['T_amb'].to(device, non_blocking=True)
            times     = batch['times'].to(device, non_blocking=True)
            count_gt  = batch['count_gt'].to(device, non_blocking=True)
            count_gt_in = count_gt if (count_gt >= 0).all() else None

            # Standard fruit loss (seg + PDE + count)
            fruit_loss, losses = model(
                rgb, therm_seq,
                label=label,
                count_gt=count_gt_in,
                T_amb=T_amb_b.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1),
                times=times,
            )

            # ---- FLIR person batch (privacy regularization) ----
            # Cycle the FLIR loader if exhausted
            try:
                flir_batch = next(flir_iter)
            except StopIteration:
                flir_iter = iter(flir_loader)
                flir_batch = next(flir_iter)

            flir_rgb   = flir_batch['data'].to(device, non_blocking=True)
            flir_therm = flir_batch['thermal_seq'].to(device, non_blocking=True)
            flir_times = flir_batch['times'].to(device, non_blocking=True)

            # Resize FLIR frames to match model img_size if needed
            if flir_rgb.shape[-2:] != (args.img_h, args.img_w):
                flir_rgb = F.interpolate(
                    flir_rgb,
                    size=(args.img_h, args.img_w),
                    mode='bilinear', align_corners=False,
                )
                flir_therm = F.interpolate(
                    flir_therm,
                    size=(args.img_h, args.img_w),
                    mode='bilinear', align_corners=False,
                )

            # Forward pass on FLIR frames (no labels — privacy path).
            # Run in eval mode to prevent FLIR person statistics from corrupting
            # the BatchNorm running means/vars that belong to the fruit domain.
            # model.eval() disables BN stat tracking; gradients still flow.
            model.eval()
            flir_logits = model(flir_rgb, flir_therm, times=flir_times)   # [B, C, H, W]
            model.train()

            # Entropy-maximization privacy loss
            priv_loss = entropy_maximization_loss(flir_logits)

            # ---- Combined loss ----
            total_loss = fruit_loss + args.privacy_lambda * priv_loss

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            sum_total += total_loss.item()
            sum_fruit += fruit_loss.item()
            sum_priv  += priv_loss.item()
            n_iters   += 1

        scheduler.step()
        elapsed = time.time() - t_ep

        avg_total = sum_total / max(n_iters, 1)
        avg_fruit = sum_fruit / max(n_iters, 1)
        avg_priv  = sum_priv  / max(n_iters, 1)

        log.info(
            f'[S2-priv] Epoch {epoch:3d}/{args.stage2_epochs}  '
            f'total={avg_total:.4f}  fruit={avg_fruit:.4f}  '
            f'priv={avg_priv:.4f}  t={elapsed:.1f}s'
        )

        if tb:
            tb.add_scalar('privacy/total_loss', avg_total, epoch)
            tb.add_scalar('privacy/fruit_loss', avg_fruit, epoch)
            tb.add_scalar('privacy/priv_loss',  avg_priv,  epoch)

        # Validation on fruit dataset
        if epoch % args.val_every == 0 or epoch == args.stage2_epochs:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            miou = validate(
                model, val_dataset, device, 2, log,
                val_hw=(args.img_h, args.img_w),
            )
            if tb:
                tb.add_scalar('val/fruit_mIoU', miou, epoch)

            if miou > best_miou:
                best_miou  = miou
                best_epoch = epoch
                torch.save({
                    'epoch':        epoch,
                    'miou':         best_miou,
                    'privacy_lambda': args.privacy_lambda,
                    'model_state':  model.state_dict(),
                    **ckpt_meta,
                }, best_path)
                log.info(f'      *** New best fruit mIoU={best_miou:.4f}  '
                         f'saved → {best_path}')

        # Periodic checkpoint
        if epoch % args.ckpt_every == 0 or epoch == args.stage2_epochs:
            ckpt_path = os.path.join(ckpt_dir, f's2_privacy_epoch_{epoch:03d}.pth')
            torch.save({
                'epoch':         epoch,
                'model_state':   model.state_dict(),
                'opt_state':     optimizer.state_dict(),
                'best_miou':     best_miou,
                'privacy_lambda': args.privacy_lambda,
                **ckpt_meta,
            }, ckpt_path)
            log.info(f'      Saved checkpoint → {ckpt_path}')

    # ------------------------------------------------------------------
    # Test score of the selected checkpoint (only with a validation split)
    # ------------------------------------------------------------------
    test_miou = None
    if test_dataset is not None:
        if best_epoch == 0:
            log.info('  WARNING: no checkpoint was selected on the validation split, '
                     'so the test split was not scored.')
        else:
            log.info(f'--- Fruit test split, checkpoint of epoch {best_epoch} ---')
            model.load_state_dict(torch.load(best_path, map_location=device)['model_state'])
            test_miou = validate(
                model, test_dataset, device, 2, log,
                val_hw=(args.img_h, args.img_w), split_name='Test',
            )
            if tb:
                tb.add_scalar('test/fruit_mIoU', test_miou, best_epoch)

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    log.info('')
    log.info('=' * 65)
    log.info('  Privacy-Suppression Training Complete')
    log.info(f'  Stage 2 epochs:  {args.stage2_epochs}')
    log.info(f'  Privacy lambda:  {args.privacy_lambda}')
    log.info(f'  Best fruit mIoU: {best_miou:.4f}  @ epoch {best_epoch}  '
             f'({"validation" if test_dataset is not None else "test"} split)')
    if test_miou is not None:
        log.info(f'  Test fruit mIoU: {test_miou:.4f}')
    log.info(f'  Best checkpoint: {best_path}')
    log.info(f'  Logs saved to:   {log_dir}')
    log.info('=' * 65)
    if best_epoch:
        # Absolute paths: the command runs from any folder
        path = lambda p: shlex.quote(os.path.abspath(p))
        log.info('')
        log.info('Next step: score best.pth on the FLIR person and the fruit test split.')
        log.info(f'  python {path(os.path.join(_HERE, "evaluate_privacy.py"))} \\')
        log.info(f'    --ckpt {path(best_path)} \\')
        log.info(f'    --flir-dir {path(args.flir_dir)} \\')
        log.info(f'    --fruit-dir {path(args.data_dir)} \\')
        log.info(f'    --backbone {args.backbone} --num-frames {args.num_frames} '
                 f'--img-h {args.img_h} --img-w {args.img_w}')

    if tb:
        tb.close()


if __name__ == '__main__':
    main()
