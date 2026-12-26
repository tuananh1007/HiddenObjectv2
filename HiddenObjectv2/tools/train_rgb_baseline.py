"""
RGB-only segmentation baselines.

Trains U-Net and DeepLabv3+ using ONLY the RGB channel (no thermal input)
on the occluded-RGB dataset (HiddenFruits_HeatPulse_Occ), where fruit pixels
are covered by foliage texture.  These baselines quantify how much the
thermal modality contributes to mIoU — the core Hidden Object V2 claim.

Architectures:
    unet        4-stage stride-2 encoder (RGB only) + skip-connection decoder
    deeplabv3p  4-stage stride-2 encoder + ASPP + DeepLabv3+ decoder

Both architectures use the same encoder design as StubBackbone but with
3-channel RGB-only input (no thermal concatenation).

Splits, as in train_synthetic.py: <data-dir>/train.txt, val.txt (optional) and test.txt.
  With a validation file (--val-file, or <data-dir>/val.txt if it exists), best.pth is the
  checkpoint with the highest validation mIoU, and it is scored once on the test file after
  training ("Test mIoU"). Without one, the test file selects the checkpoint, as in earlier
  versions; the reported score is then biased upwards and a warning says so. --val-file none
  asks for that although <data-dir>/val.txt exists. A validation file that shares samples
  with train.txt or test.txt is refused.

Image size: training uses random crops of --img-h x --img-w, taken after rescaling the image
  by 0.75, 1 or 1.25; a smaller image is filled up by reflection. Validation and test use the
  whole image at its own size.

Usage:
    # U-Net on occluded-RGB dataset
    python tools/train_rgb_baseline.py \\
        --data-dir datasets/HiddenFruits_HeatPulse_Occ \\
        --arch unet --epochs 50 --batch-size 4 --lr 3e-4 \\
        --log-dir logs/rgb_unet_occ

    # DeepLabv3+ on occluded-RGB dataset
    python tools/train_rgb_baseline.py \\
        --data-dir datasets/HiddenFruits_HeatPulse_Occ \\
        --arch deeplabv3p --epochs 50 --batch-size 4 --lr 3e-4 \\
        --log-dir logs/rgb_deeplabv3p_occ

    # Run both back-to-back (for comparison table)
    python tools/train_rgb_baseline.py \\
        --data-dir datasets/HiddenFruits_HeatPulse_Occ \\
        --arch unet --epochs 50 --log-dir logs/rgb_unet_occ && \\
    python tools/train_rgb_baseline.py \\
        --data-dir datasets/HiddenFruits_HeatPulse_Occ \\
        --arch deeplabv3p --epochs 50 --log-dir logs/rgb_deeplabv3p_occ
"""

import os
import sys
import time
import argparse
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np

# ------------------------------------------------------------------
# Path setup (mirrors train_synthetic.py)
# ------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)   # Code/HiddenObjectv2/
sys.path.insert(0, _ROOT)

from dataloader.thermal_sequence_dataset import (
    ThermalSequenceDataset,
    ThermalSequenceTrainPre,
    ThermalSequenceValPre,
)
from engine.splits import check_val_list

try:
    from tensorboardX import SummaryWriter
    HAS_TB = True
except ImportError:
    HAS_TB = False


# ===========================================================================
# Shared encoder (RGB-only)
# ===========================================================================

class RGBEncoder(nn.Module):
    """
    4-stage stride-2 CNN, RGB-only input (3 channels).
    Returns 4 feature maps finest→coarsest:
        [B, 64,  H/2,  W/2]
        [B, 128, H/4,  W/4]
        [B, 256, H/8,  W/8]
        [B, 512, H/16, W/16]
    """
    CHANNELS = (64, 128, 256, 512)

    def __init__(self):
        super().__init__()
        in_ch = 3
        stages = []
        for out_ch in self.CHANNELS:
            stages.append(nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.SiLU(inplace=True),
            ))
            in_ch = out_ch
        self.stages = nn.ModuleList(stages)

    def forward(self, x):
        feats = []
        for stage in self.stages:
            x = stage(x)
            feats.append(x)
        return feats  # [e1(H/2), e2(H/4), e3(H/8), e4(H/16)]


# ===========================================================================
# U-Net
# ===========================================================================

class _UpBlock(nn.Module):
    """Upsample + concat skip + Conv-BN-SiLU."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class RGBUNet(nn.Module):
    """
    RGB-only U-Net.

    Encoder: 4 stride-2 stages → [H/2, H/4, H/8, H/16] feature maps.
    Decoder: 4 upsampling stages with skip connections → full-resolution logits.
    Params: ~3.9 M
    """

    def __init__(self, num_classes: int = 2):
        super().__init__()
        C = RGBEncoder.CHANNELS   # (64, 128, 256, 512)
        self.encoder = RGBEncoder()

        # Decoder (coarse→fine)
        self.up3 = _UpBlock(C[3], C[2], C[2])  # 512 + 256 → 256  (H/8)
        self.up2 = _UpBlock(C[2], C[1], C[1])  # 256 + 128 → 128  (H/4)
        self.up1 = _UpBlock(C[1], C[0], C[0])  # 128 + 64  → 64   (H/2)
        self.up0 = nn.Sequential(               # 64 → 32           (H)
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(C[0], 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.head = nn.Conv2d(32, num_classes, kernel_size=1)

        self.seg_criterion = nn.CrossEntropyLoss(ignore_index=255)

    def forward(self, rgb: torch.Tensor, label=None):
        e1, e2, e3, e4 = self.encoder(rgb)
        x = self.up3(e4, e3)   # H/8
        x = self.up2(x, e2)    # H/4
        x = self.up1(x, e1)    # H/2
        x = self.up0(x)        # H
        logits = self.head(x)  # [B, num_classes, H, W]

        if logits.shape[-2:] != rgb.shape[-2:]:
            logits = F.interpolate(logits, size=rgb.shape[-2:],
                                   mode='bilinear', align_corners=False)

        if label is None:
            return logits
        return self.seg_criterion(logits, label.long()), logits


# ===========================================================================
# DeepLabv3+
# ===========================================================================

class _ASPPBranch(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dilation: int):
        super().__init__()
        padding = dilation if dilation > 1 else 0
        kernel  = 3 if dilation > 1 else 1
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel,
                      padding=padding, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling (5 branches: 1×1 + 3 dilated + global)."""

    def __init__(self, in_ch: int = 512, out_ch: int = 256,
                 rates: tuple = (6, 12, 18)):
        super().__init__()
        self.branches = nn.ModuleList([
            _ASPPBranch(in_ch, out_ch, 1),                     # 1×1
            *[_ASPPBranch(in_ch, out_ch, r) for r in rates],   # dilated 3×3
        ])
        self.global_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        n = len(self.branches) + 1  # branches + global
        self.project = nn.Sequential(
            nn.Conv2d(out_ch * n, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = [b(x) for b in self.branches]
        gp = self.global_branch(x)
        gp = F.interpolate(gp, size=x.shape[-2:], mode='bilinear', align_corners=False)
        out.append(gp)
        return self.project(torch.cat(out, dim=1))


class RGBDeepLabV3Plus(nn.Module):
    """
    RGB-only DeepLabv3+.

    Encoder:         4 stride-2 stages.
    ASPP:            on stage-4 features (H/16).
    Low-level feat:  stage-2 features (H/4), projected to 48 ch.
    Decoder:         upsample ASPP to H/4, concat low-level, 2×Conv, upsample to H.
    Params: ~4.5 M
    """

    def __init__(self, num_classes: int = 2):
        super().__init__()
        C = RGBEncoder.CHANNELS   # (64, 128, 256, 512)
        self.encoder = RGBEncoder()

        self.aspp = ASPP(in_ch=C[3], out_ch=256, rates=(6, 12, 18))

        # Low-level features: project stage-2 (H/4, 128ch) to 48ch
        self.low_proj = nn.Sequential(
            nn.Conv2d(C[1], 48, kernel_size=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )

        # Decoder: after concat (256+48=304) → 256 → 256 → num_classes
        self.decoder = nn.Sequential(
            nn.Conv2d(256 + 48, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_classes, kernel_size=1),
        )

        self.seg_criterion = nn.CrossEntropyLoss(ignore_index=255)

    def forward(self, rgb: torch.Tensor, label=None):
        e1, e2, e3, e4 = self.encoder(rgb)

        # ASPP on coarsest features
        aspp_out = self.aspp(e4)  # [B, 256, H/16, W/16]

        # Upsample ASPP output to low-level feature scale (H/4)
        aspp_up = F.interpolate(aspp_out, size=e2.shape[-2:],
                                mode='bilinear', align_corners=False)

        # Low-level features
        low = self.low_proj(e2)    # [B, 48, H/4, W/4]

        # Fuse and decode
        fused  = torch.cat([aspp_up, low], dim=1)   # [B, 304, H/4, W/4]
        logits = self.decoder(fused)                 # [B, num_classes, H/4, W/4]

        # Upsample to full resolution
        logits = F.interpolate(logits, size=rgb.shape[-2:],
                               mode='bilinear', align_corners=False)

        if label is None:
            return logits
        return self.seg_criterion(logits, label.long()), logits


# ===========================================================================
# Metrics
# ===========================================================================

def compute_miou(preds: np.ndarray, labels: np.ndarray, num_classes: int,
                 return_per_class: bool = False):
    """Mean IoU over the classes that occur (ignores 255); with return_per_class,
    (mIoU, [IoU per class]) with NaN for a class that does not occur."""
    mask   = labels != 255
    preds  = preds[mask]
    labels = labels[mask]
    ious   = []
    for c in range(num_classes):
        tp    = np.sum((preds == c) & (labels == c))
        fn    = np.sum((preds != c) & (labels == c))
        fp    = np.sum((preds == c) & (labels != c))
        denom = tp + fn + fp
        if denom > 0:
            ious.append(tp / denom)
        else:
            ious.append(float('nan'))
    valid = [v for v in ious if not np.isnan(v)]
    miou  = float(np.mean(valid)) if valid else 0.0
    return (miou, ious) if return_per_class else miou


# ===========================================================================
# Logging
# ===========================================================================

class TeeLogger:
    def __init__(self, log_path: str):
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        fh = logging.FileHandler(log_path, mode='w')
        fh.setFormatter(logging.Formatter('%(message)s'))
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(logging.Formatter('%(message)s'))
        name = f'rgb_baseline_{os.getpid()}'
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        self.logger.addHandler(fh)
        self.logger.addHandler(sh)

    def info(self, msg: str):
        self.logger.info(msg)


# ===========================================================================
# Train / Validate
# ===========================================================================

def train_epoch(model, loader, optimizer, device, epoch, num_epochs, log):
    model.train()
    total_loss = 0.0
    n_iters    = 0
    t0 = time.perf_counter()

    for batch in loader:
        rgb   = batch['data'].to(device, non_blocking=True)    # [B, 3, H, W]
        label = batch['label'].to(device, non_blocking=True)   # [B, H, W]

        loss, _ = model(rgb, label)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        n_iters    += 1

    avg = total_loss / max(n_iters, 1)
    elapsed = time.perf_counter() - t0
    log.info(f'[E] Epoch {epoch:3d}/{num_epochs}  loss={avg:.4f}  t={elapsed:.1f}s')
    return avg


@torch.no_grad()
def validate(model, val_dataset, device, num_classes, log, split_name='Val'):
    """Score the model on val_dataset, log it under split_name; (mIoU, [IoU per class])."""
    model.eval()
    all_preds  = []
    all_labels = []

    for sample in val_dataset:
        rgb = sample['data'].unsqueeze(0).to(device)
        lbl = sample['label'].numpy()

        logits = model(rgb)
        if logits.shape[-2:] != lbl.shape:
            logits = F.interpolate(logits, size=lbl.shape,
                                   mode='bilinear', align_corners=False)
        pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()
        all_preds.append(pred.ravel())
        all_labels.append(lbl.ravel())

    preds  = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    miou, per_cls = compute_miou(preds, labels, num_classes, return_per_class=True)
    log.info(f'      {split_name:<4} mIoU = {miou:.4f}')
    return miou, per_cls


# ===========================================================================
# Dataset helpers (mirrors train_synthetic.py)
# ===========================================================================

def _build_datasets(data_dir, num_frames, img_h, img_w, batch_size, num_workers, val_file=None):
    """
    (training loader, val_ds, test_ds). val_ds selects best.pth. test_ds is scored once at
    the end, or is None without a val_file: then the test split does the selecting.
    """
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    setting = {
        'rgb_root':       os.path.join(data_dir, 'RGB'),
        'rgb_format':     '.png',
        'thermal_root':   os.path.join(data_dir, 'Thermal'),
        'thermal_format': '.npy',
        'gt_root':        os.path.join(data_dir, 'Label'),
        'gt_format':      '.png',
        'transform_gt':   False,
        'count_root':     os.path.join(data_dir, 'Counts'),
        'train_source':   os.path.join(data_dir, 'train.txt'),
        'eval_source':    os.path.join(data_dir, 'test.txt'),
        'class_names':    ['background', 'fruit'],
    }
    train_pre = ThermalSequenceTrainPre(crop_h=img_h, crop_w=img_w, mean=mean, std=std)
    val_pre   = ThermalSequenceValPre(mean=mean, std=std)
    train_ds  = ThermalSequenceDataset(setting, 'train', train_pre, num_frames)
    test_ds   = ThermalSequenceDataset(setting, 'val',   val_pre,   num_frames)
    if val_file:
        val_ds = ThermalSequenceDataset({**setting, 'eval_source': val_file}, 'val',
                                        val_pre, num_frames)
    else:
        val_ds, test_ds = test_ds, None
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                        num_workers=num_workers, pin_memory=True, drop_last=True)
    return loader, val_ds, test_ds


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description='RGB-only segmentation baselines'
    )
    parser.add_argument('--data-dir',    default='datasets/HiddenFruits_HeatPulse_Occ')
    parser.add_argument('--arch',        default='unet',
                        choices=['unet', 'deeplabv3p'],
                        help='Baseline architecture')
    parser.add_argument('--epochs',      type=int, default=50)
    parser.add_argument('--batch-size',  type=int, default=4)
    parser.add_argument('--lr',          type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-2)
    parser.add_argument('--num-frames',  type=int, default=4,
                        help='Thermal frames (used by dataloader; not fed to model)')
    parser.add_argument('--img-h',       type=int, default=120,
                        help='Height of the training crops (default: 120). Validation and test '
                             'use the whole image at its own size')
    parser.add_argument('--img-w',       type=int, default=160,
                        help='Width of the training crops (default: 160)')
    parser.add_argument('--val-every',   type=int, default=5)
    parser.add_argument('--ckpt-every',  type=int, default=10)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--seed',        type=int, default=42)
    parser.add_argument('--log-dir',     default=None)
    parser.add_argument('--val-file',    default=None,
                        help='Validation split file that selects best.pth (default: '
                             '<data-dir>/val.txt if it exists; otherwise the test split '
                             'selects the checkpoint and a warning is logged). It must share '
                             'no sample with train.txt or test.txt. none: do not use '
                             '<data-dir>/val.txt')
    args = parser.parse_args()

    if not os.path.isabs(args.data_dir):
        args.data_dir = os.path.join(_ROOT, args.data_dir)
    no_val_file = args.val_file == 'none'        # do not use <data-dir>/val.txt
    if no_val_file:
        args.val_file = None
    if args.val_file and not os.path.isabs(args.val_file):
        args.val_file = os.path.join(_ROOT, args.val_file)
    if args.val_file and not os.path.isfile(args.val_file):
        parser.error(f'--val-file {args.val_file} does not exist')
    default_val = os.path.join(args.data_dir, 'val.txt')
    if args.val_file is None and not no_val_file and os.path.isfile(default_val):
        args.val_file = default_val
    if args.val_file:                            # before anything is written
        check_val_list(
            args.val_file, [os.path.join(args.data_dir, f'{s}.txt') for s in ('train', 'test')],
            'To train without a validation split, pass --val-file none: the test split then '
            'selects best.pth and its score is biased upwards.')

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.backends.cudnn.benchmark = False

    import time as _t
    ts = _t.strftime('%Y%m%d_%H%M%S')
    log_dir  = args.log_dir or os.path.join(_ROOT, 'logs', f'rgb_{args.arch}_{ts}')
    ckpt_dir = os.path.join(log_dir, 'ckpt')
    os.makedirs(ckpt_dir, exist_ok=True)

    log = TeeLogger(os.path.join(log_dir, 'train.log'))

    tb = None
    if HAS_TB:
        tb = SummaryWriter(os.path.join(log_dir, 'tb'))
        log.info(f'TensorBoard logs → {log_dir}/tb')

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    loader, val_ds, test_ds = _build_datasets(
        args.data_dir, args.num_frames, args.img_h, args.img_w,
        args.batch_size, args.num_workers, args.val_file,
    )

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    if args.arch == 'unet':
        model = RGBUNet(num_classes=2).to(device)
    else:
        model = RGBDeepLabV3Plus(num_classes=2).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    log.info('=' * 65)
    log.info('  RGB-only Baseline')
    log.info(f'  Architecture : {args.arch}')
    log.info(f'  Device       : {device}')
    log.info(f'  Data dir     : {args.data_dir}')
    log.info(f'  Train/Val    : {len(loader.dataset)}/{len(val_ds)}'
             + (f'  Test: {len(test_ds)}' if test_ds is not None else ''))
    if test_ds is None:
        reason = ('--val-file none' if no_val_file else
                  f'{default_val} not found, --val-file not given')
        log.info(f'  WARNING: no validation split ({reason}): the test split selects '
                 f'best.pth, so its score is optimistically biased.')
    else:
        # tools/aggregate_ijcv_results.py recognises a run with a validation split by this line
        log.info(f'  Selection:    best.pth by mIoU on {args.val_file}; test split scored once at the end')
    log.info(f'  Image size   : training crops {args.img_h}x{args.img_w}; validation and test at '
             f'the size of the images')
    log.info(f'  Batch size   : {args.batch_size}  Iters/epoch: {len(loader)}')
    log.info(f'  Epochs       : {args.epochs}')
    log.info(f'  Log dir      : {log_dir}')
    log.info(f'  Total params : {total_params/1e6:.2f}M')
    log.info('=' * 65)

    # ------------------------------------------------------------------
    # Optimiser + scheduler
    # ------------------------------------------------------------------
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.1
    )

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    best_miou    = 0.0
    best_obj_iou = float('nan')
    best_epoch   = 0
    best_path    = os.path.join(ckpt_dir, 'best.pth')

    for epoch in range(1, args.epochs + 1):
        avg_loss = train_epoch(model, loader, optimizer, device,
                               epoch, args.epochs, log)
        scheduler.step()

        if tb:
            tb.add_scalar('train/loss', avg_loss, epoch)
            tb.add_scalar('lr', scheduler.get_last_lr()[0], epoch)

        if epoch % args.val_every == 0 or epoch == args.epochs:
            miou, per_cls = validate(model, val_ds, device, 2, log)
            if tb:
                tb.add_scalar('val/miou', miou, epoch)
            if miou > best_miou:
                best_miou    = miou
                best_obj_iou = per_cls[1]
                best_epoch   = epoch
                torch.save({'epoch': epoch, 'arch': args.arch,
                            'model_state': model.state_dict(),
                            'miou': miou}, best_path)
                log.info(f'      *** New best mIoU={miou:.4f}  '
                         f'saved → {best_path}')

        if epoch % args.ckpt_every == 0:
            ckpt_path = os.path.join(ckpt_dir, f'epoch_{epoch:03d}.pth')
            torch.save({'epoch': epoch, 'arch': args.arch,
                        'model_state': model.state_dict()}, ckpt_path)
            log.info(f'      Saved checkpoint → {ckpt_path}')

    # ------------------------------------------------------------------
    # Test score of the selected checkpoint (only with a validation split)
    # ------------------------------------------------------------------
    test_scores = None
    if test_ds is not None:
        if best_epoch == 0:
            log.info('  WARNING: no checkpoint was selected on the validation split, '
                     'so the test split was not scored.')
        else:
            log.info(f'--- Test split, checkpoint of epoch {best_epoch} ---')
            model.load_state_dict(torch.load(best_path, map_location=device)['model_state'])
            test_scores = validate(model, test_ds, device, 2, log, split_name='Test')
            if tb:
                tb.add_scalar('test/miou', test_scores[0], best_epoch)

    # The two score lines have the format of train_synthetic.py
    log.info('')
    log.info('=' * 65)
    log.info(f'  Training complete')
    log.info(f'  Best mIoU:     {best_miou:.4f}  @ epoch {best_epoch}  '
             f'(IoU_fruit={best_obj_iou:.4f}, {"validation" if test_ds is not None else "test"} split)')
    if test_scores is not None:
        log.info(f'  Test mIoU:     {test_scores[0]:.4f}  (IoU_fruit={test_scores[1][1]:.4f})')
    log.info(f'  Logs      : {log_dir}')
    log.info('=' * 65)


if __name__ == '__main__':
    main()
