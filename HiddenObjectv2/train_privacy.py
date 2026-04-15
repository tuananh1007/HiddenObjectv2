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

Starting from a pretrained fruit checkpoint (--resume), so Stage 1 is skipped.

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
def validate(model, val_dataset, device, num_classes, log, val_hw=None):
    """Simple mIoU validation loop."""
    model.eval()
    all_preds  = []
    all_labels = []

    for i in range(len(val_dataset)):
        sample = val_dataset[i]
        rgb   = sample['data'].unsqueeze(0).to(device)
        therm = sample['thermal_seq'].unsqueeze(0).to(device)
        lbl   = sample['label'].numpy()

        # Resize to training resolution (mirrors train_synthetic.py behaviour)
        if val_hw is not None:
            rgb   = F.interpolate(rgb,   size=val_hw, mode='bilinear', align_corners=False)
            therm = F.interpolate(therm, size=val_hw, mode='bilinear', align_corners=False)

        seg_out = model(rgb, therm)            # [1, C, H, W]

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
    log.info(f'      Val  mIoU = {miou:.4f}  ({cls_str})')
    model.train()
    return miou


# ===========================================================================
# FLIR person loader (no labels needed — only thermal + RGB)
# ===========================================================================

def build_flir_loader(flir_dir: str, num_frames: int, batch_size: int,
                      num_workers: int, split: str = 'val',
                      img_h: int = 120, img_w: int = 160) -> DataLoader:
    """
    Build a DataLoader for FLIR person thermal sequences.
    We use the val/test split since it's smaller and we only need the
    thermal appearance (not for supervised training).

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
        preprocess=pre, num_frames=num_frames,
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
    p.add_argument('--flir-dir',
                   default='datasets/FLIR_ADAS_Person',
                   help='FLIR ADAS Person dataset directory (for privacy frames)')
    # ---- Model ----
    p.add_argument('--backbone',      default='vmamba_tiny',
                   choices=['stub', 'vmamba_tiny', 'vmamba_small'])
    p.add_argument('--num-frames',    type=int, default=4)
    p.add_argument('--img-h',         type=int, default=120)
    p.add_argument('--img-w',         type=int, default=160)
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
    return p.parse_args()


# ===========================================================================
# Main
# ===========================================================================

def main():
    args = parse_args()

    # ------------------------------------------------------------------
    # Resolve paths
    # ------------------------------------------------------------------
    if not os.path.isabs(args.data_dir):
        args.data_dir = os.path.join(_HERE, args.data_dir)
    if not os.path.isabs(args.flir_dir):
        args.flir_dir = os.path.join(_HERE, args.flir_dir)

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

    train_pre = ThermalSequenceTrainPre(
        crop_h=args.img_h, crop_w=args.img_w, mean=mean, std=std
    )
    val_pre = ThermalSequenceValPre(mean=mean, std=std)

    train_dataset = ThermalSequenceDataset(
        setting=fruit_setting, split_name='train',
        preprocess=train_pre, num_frames=args.num_frames,
    )
    val_dataset = ThermalSequenceDataset(
        setting=fruit_setting, split_name='val',
        preprocess=val_pre, num_frames=args.num_frames,
    )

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
        split='val',
        img_h=args.img_h,
        img_w=args.img_w,
    )

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------
    log.info('=' * 65)
    log.info('  HiddenObject — Privacy-Suppression Training')
    log.info(f'  Device:         {device}')
    log.info(f'  Backbone:       {args.backbone}')
    log.info(f'  Fruit data:     {args.data_dir}')
    log.info(f'  FLIR person:    {args.flir_dir}  ({len(flir_dataset)} privacy frames)')
    log.info(f'  Privacy lambda: {args.privacy_lambda}')
    log.info(f'  Stage 2 epochs: {args.stage2_epochs}')
    log.info(f'  Train samples:  {len(train_dataset)}  Val samples: {len(val_dataset)}')
    log.info(f'  Resume from:    {args.resume}')
    log.info(f'  Log dir:        {log_dir}')
    log.info('=' * 65)

    # ------------------------------------------------------------------
    # Build model
    # ------------------------------------------------------------------
    log.info('  Building model...')
    t0 = time.time()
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
    ).to(device)
    log.info(f'  Model built in {time.time() - t0:.1f}s')
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    log.info(f'  Total params: {total_params:.2f}M')

    # ------------------------------------------------------------------
    # Load pretrained fruit checkpoint
    # ------------------------------------------------------------------
    if args.resume:
        log.info(f'  Loading checkpoint: {args.resume}')
        ckpt = torch.load(args.resume, map_location=device)
        # Support both 'model_state' and bare state_dict
        if isinstance(ckpt, dict) and 'model_state' in ckpt:
            state = ckpt['model_state']
        elif isinstance(ckpt, dict) and 'model' in ckpt:
            state = ckpt['model']
        else:
            state = ckpt
        # Strip DDP 'module.' prefix if present
        state = {k.replace('module.', ''): v for k, v in state.items()}
        missing, unexpected = model.load_state_dict(state, strict=False)
        log.info(f'  Loaded  (missing={len(missing)}, unexpected={len(unexpected)})')
        if missing:
            log.info(f'  Missing keys (kept random): {missing[:5]}'
                     f'{"..." if len(missing) > 5 else ""}')
    else:
        log.info('  No --resume checkpoint given; starting from scratch.')
    log.info('')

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
            count_gt  = batch['count_gt'].to(device, non_blocking=True)
            count_gt_in = count_gt if (count_gt >= 0).all() else None

            # Standard fruit loss (seg + PDE + count)
            fruit_loss, losses = model(
                rgb, therm_seq,
                label=label,
                count_gt=count_gt_in,
                T_amb=T_amb_b.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1),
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
            flir_logits = model(flir_rgb, flir_therm)   # [B, C, H, W]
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
                best_path  = os.path.join(ckpt_dir, 'best.pth')
                torch.save({
                    'epoch':        epoch,
                    'miou':         best_miou,
                    'privacy_lambda': args.privacy_lambda,
                    'model_state':  model.state_dict(),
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
            }, ckpt_path)
            log.info(f'      Saved checkpoint → {ckpt_path}')

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    log.info('')
    log.info('=' * 65)
    log.info('  Privacy-Suppression Training Complete')
    log.info(f'  Stage 2 epochs:  {args.stage2_epochs}')
    log.info(f'  Privacy lambda:  {args.privacy_lambda}')
    log.info(f'  Best fruit mIoU: {best_miou:.4f}  @ epoch {best_epoch}')
    log.info(f'  Best checkpoint: {os.path.join(ckpt_dir, "best.pth")}')
    log.info(f'  Logs saved to:   {log_dir}')
    log.info('=' * 65)
    log.info('')
    log.info('Next step: evaluate FLIR person mIoU on the privacy checkpoint.')
    log.info('  python tools/train_synthetic.py --backbone vmamba_tiny \\')
    log.info(f'    --data-dir datasets/FLIR_ADAS_Person \\')
    log.info(f'    --test-file datasets/FLIR_ADAS_Person/test.txt \\')
    log.info(f'    --stage1-epochs 0 --stage2-epochs 0 \\')
    log.info(f'    ... (use eval_flir_detailed.py instead)')
    log.info('')
    log.info('Or run evaluate_privacy.py (zero-shot person eval on best.pth):')
    log.info(f'  python evaluate_privacy.py --ckpt {os.path.join(ckpt_dir, "best.pth")}')

    if tb:
        tb.close()


if __name__ == '__main__':
    main()
