"""
Standalone evaluation with configurable multi-scale TTA.

Loads any trained checkpoint and evaluates mIoU with different TTA settings,
making it easy to compare single-scale flip-only TTA vs multi-scale TTA without
re-training.

Usage (from Code/HiddenObjectv2/):
  # Baseline — no TTA
  python tools/eval_tta.py \\
      --checkpoint logs/kfuji_vmamba_v2/ckpt/best.pth \\
      --backbone   vmamba_tiny \\
      --data-dir   datasets/KFuji_HiddenFruits_Ellipse \\
      --img-h 373  --img-w 548

  # Flip-only TTA (v2 setting)
  python tools/eval_tta.py ... --tta

  # Multi-scale TTA: 3 scales × 2 orientations = 6 passes
  python tools/eval_tta.py ... --tta --tta-scales 0.75,1.0,1.25

  # Sweep all TTA configs and print comparison table
  python tools/eval_tta.py ... --sweep
"""

import os
import sys
import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# ---------------------------------------------------------------------------
# Path setup (same as train_synthetic.py)
# ---------------------------------------------------------------------------
_HERE  = os.path.dirname(os.path.abspath(__file__))
_ROOT  = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from models.encoders.physics_encoder import PhysicsEncoder
from models.fusion.pcaf              import MultiScalePCAF
from models.decoders.physics_decoder import PhysicsDecoder
from dataloader.thermal_sequence_dataset import (
    ThermalSequenceDataset, ThermalSequenceValPre,
)


# ---------------------------------------------------------------------------
# Backbone helpers
# ---------------------------------------------------------------------------

class StubBackbone(nn.Module):
    CHANNELS = (64, 128, 256, 512)

    def __init__(self):
        super().__init__()
        in_ch, stages = 6, []
        for out_ch in self.CHANNELS:
            stages.append(nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1),
                nn.BatchNorm2d(out_ch), nn.SiLU(inplace=True),
            ))
            in_ch = out_ch
        self.stages = nn.ModuleList(stages)

    def forward(self, rgb, modal_x):
        if modal_x.shape[1] == 1:
            modal_x = modal_x.expand(-1, 3, -1, -1)
        x = torch.cat([rgb, modal_x], dim=1)
        feats = []
        for s in self.stages:
            x = s(x); feats.append(x)
        return feats


def _build_vmamba(backbone_name: str, pretrained=None):
    """Build a VMamba backbone.  Returns (backbone, channels)."""
    from models.encoders.dual_vmamba import vssm_tiny, vssm_small, vssm_base
    if backbone_name == 'vmamba_tiny':
        return vssm_tiny(pretrained=pretrained), [96, 192, 384, 768]
    elif backbone_name == 'vmamba_small':
        return vssm_small(pretrained=pretrained), [96, 192, 384, 768]
    else:
        raise ValueError(f"Unknown backbone: {backbone_name}")


class FullModel(nn.Module):
    def __init__(self, backbone_type, img_size, num_frames=4):
        super().__init__()
        self.physics_encoder = PhysicsEncoder(
            hidden_dim=64, out_dim=64, num_temporal_frames=num_frames)
        if backbone_type == 'stub':
            self.backbone = StubBackbone()
            vis_ch = list(StubBackbone.CHANNELS)
        else:
            self.backbone, vis_ch = _build_vmamba(backbone_type)
        self.pcaf = MultiScalePCAF(
            physics_dim=64, vision_dims=list(reversed(vis_ch)),
            fused_dims=[128] * 4, num_heads=4,
        )
        self.decoder = PhysicsDecoder(
            in_channels_list=[128] * 4, phy_dim=64,
            num_classes=2, decoder_dim=128, img_size=img_size,
        )

    def forward(self, rgb, therm):
        _, _, f_phy = self.physics_encoder(therm, rgb)
        t_frame = therm.mean(1, keepdim=True).expand(-1, 3, -1, -1)
        vis = self.backbone(rgb, t_frame)
        fused = self.pcaf(f_phy, list(reversed(vis)))
        seg_out, _, _, _ = self.decoder(fused, f_phy)
        return seg_out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_miou(preds, labels, num_classes=2):
    mask = labels != 255
    p, l = preds[mask], labels[mask]
    ious = []
    for c in range(num_classes):
        tp = np.sum((p == c) & (l == c))
        fn = np.sum((p != c) & (l == c))
        fp = np.sum((p == c) & (l != c))
        d  = tp + fn + fp
        if d > 0:
            ious.append(tp / d)
    return float(np.mean(ious)) if ious else 0.0


# ---------------------------------------------------------------------------
# Evaluation with TTA
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, val_dataset, device, tta=False, tta_scales=None):
    """
    Returns mIoU over val_dataset.

    tta_scales: list of float scale factors (default [1.0]).
    When tta=True, each scale is also evaluated with a horizontal flip.
    Total forward passes = len(tta_scales) * (2 if tta else 1).
    """
    model.eval()
    if tta_scales is None:
        tta_scales = [1.0]

    all_preds, all_labels = [], []

    for sample in val_dataset:
        rgb   = sample['data'].unsqueeze(0).to(device)
        therm = sample['thermal_seq'].unsqueeze(0).to(device)
        lbl   = sample['label'].numpy()
        lH, lW = lbl.shape

        logit_sum = None

        for scale in tta_scales:
            if abs(scale - 1.0) > 1e-4:
                sH = max(32, int(rgb.shape[-2] * scale))
                sW = max(32, int(rgb.shape[-1] * scale))
                rgb_s   = F.interpolate(rgb,   size=(sH, sW), mode='bilinear', align_corners=False)
                therm_s = F.interpolate(therm, size=(sH, sW), mode='bilinear', align_corners=False)
            else:
                rgb_s, therm_s = rgb, therm

            seg = model(rgb_s, therm_s)
            if seg.shape[-2:] != (lH, lW):
                seg = F.interpolate(seg, size=(lH, lW), mode='bilinear', align_corners=False)
            logit_sum = seg if logit_sum is None else logit_sum + seg

            if tta:
                seg_f = model(torch.flip(rgb_s, [-1]), torch.flip(therm_s, [-1]))
                seg_f = torch.flip(seg_f, [-1])
                if seg_f.shape[-2:] != (lH, lW):
                    seg_f = F.interpolate(seg_f, size=(lH, lW), mode='bilinear', align_corners=False)
                logit_sum = logit_sum + seg_f

        pred = torch.argmax(logit_sum, dim=1).squeeze(0).cpu().numpy()
        all_preds.append(pred.ravel())
        all_labels.append(lbl.ravel())

    return compute_miou(np.concatenate(all_preds), np.concatenate(all_labels))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Evaluate trained checkpoint with TTA')
    parser.add_argument('--checkpoint',  required=True,
                        help='Path to .pth checkpoint (must contain model_state)')
    parser.add_argument('--backbone',    default='stub',
                        choices=['stub', 'vmamba_tiny', 'vmamba_small', 'vmamba_base'])
    parser.add_argument('--data-dir',    default='datasets/KFuji_HiddenFruits_Ellipse')
    parser.add_argument('--img-h',       type=int, default=373)
    parser.add_argument('--img-w',       type=int, default=548)
    parser.add_argument('--num-frames',  type=int, default=4)
    parser.add_argument('--tta',         action='store_true',
                        help='Apply horizontal flip at each scale')
    parser.add_argument('--tta-scales',  default='1.0',
                        help='Comma-separated scale factors, e.g. 0.75,1.0,1.25')
    parser.add_argument('--sweep',       action='store_true',
                        help='Sweep multiple TTA configurations and print a comparison table')
    args = parser.parse_args()

    # Resolve relative paths
    if not os.path.isabs(args.data_dir):
        args.data_dir = os.path.join(_ROOT, args.data_dir)
    if not os.path.isabs(args.checkpoint):
        args.checkpoint = os.path.join(_ROOT, args.checkpoint)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # Dataset
    setting = {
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
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    pre  = ThermalSequenceValPre(mean=mean, std=std)
    val_ds = ThermalSequenceDataset(
        setting=setting, split_name='val',
        preprocess=pre, num_frames=args.num_frames,
    )
    print(f'Val samples: {len(val_ds)}')

    # Model
    print(f'Loading model ({args.backbone}) from {args.checkpoint} ...')
    model = FullModel(
        backbone_type=args.backbone,
        img_size=(args.img_h, args.img_w),
        num_frames=args.num_frames,
    ).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    key  = 'model_state' if 'model_state' in ckpt else 'state_dict'
    model.load_state_dict(ckpt[key], strict=False)
    model.eval()
    print('Checkpoint loaded.\n')

    if args.sweep:
        # ---------------------------------------------------------------
        # Sweep: compare several TTA configs in one run
        # ---------------------------------------------------------------
        configs = [
            ('No TTA',                       False, [1.0]),
            ('Flip only',                    True,  [1.0]),
            ('Scale [0.75,1.0,1.25]',        False, [0.75, 1.0, 1.25]),
            ('Flip + Scale [0.75,1.0,1.25]', True,  [0.75, 1.0, 1.25]),
            ('Flip + Scale [0.9,1.0,1.1]',   True,  [0.9, 1.0, 1.1]),
        ]
        print(f'{"Config":<40}  {"mIoU":>7}  {"Passes":>7}  {"Time":>7}')
        print('-' * 70)
        for name, use_tta, scales in configs:
            n_passes = len(scales) * (2 if use_tta else 1)
            t0 = time.perf_counter()
            miou = evaluate(model, val_ds, device, tta=use_tta, tta_scales=scales)
            elapsed = time.perf_counter() - t0
            print(f'{name:<40}  {miou*100:>6.2f}%  {n_passes:>7d}  {elapsed:>5.1f}s')
    else:
        # ---------------------------------------------------------------
        # Single evaluation
        # ---------------------------------------------------------------
        tta_scales = [float(s.strip()) for s in args.tta_scales.split(',')]
        n_passes   = len(tta_scales) * (2 if args.tta else 1)
        print(f'TTA: {"on" if args.tta else "off"}  '
              f'scales={tta_scales}  passes/sample={n_passes}')
        t0   = time.perf_counter()
        miou = evaluate(model, val_ds, device, tta=args.tta, tta_scales=tta_scales)
        elapsed = time.perf_counter() - t0
        print(f'\nmIoU = {miou*100:.2f}%  ({elapsed:.1f}s total)')


if __name__ == '__main__':
    main()
