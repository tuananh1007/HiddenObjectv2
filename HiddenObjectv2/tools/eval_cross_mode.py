"""
Cross-mode evaluation: heat-pulse vs. passive comparison.

Loads a trained checkpoint (from train_synthetic.py) and evaluates it on any
dataset directory, then prints per-class IoU and mIoU (pixels labelled 255 are
ignored).  Designed for the four-cell cross-evaluation matrix:

    Train mode  \\  Eval mode │  heat_pulse  │   passive
    ────────────────────────────────────────────────────
    heat_pulse               │   same-mode  │ cross-mode
    passive                  │ cross-mode   │  same-mode

Usage:
    python tools/eval_cross_mode.py \
        --ckpt  logs/kfuji_hp/ckpt/best.pth \
        --data-dir datasets/HiddenFruits_HeatPulse \
        --num-frames 4 --img-h 120 --img-w 160

    # Cross-mode: heat-pulse model on passive data
    python tools/eval_cross_mode.py \
        --ckpt  logs/kfuji_hp/ckpt/best.pth \
        --data-dir datasets/HiddenFruits_Passive

    # Full 2×2 comparison helper (run all four combos):
    python tools/eval_cross_mode.py --compare \
        --ckpt-hp  logs/hp/ckpt/best.pth \
        --ckpt-pa  logs/pa/ckpt/best.pth \
        --data-hp  datasets/HiddenFruits_HeatPulse \
        --data-pa  datasets/HiddenFruits_Passive
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F

_HERE  = os.path.dirname(os.path.abspath(__file__))
_ROOT  = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from dataloader.thermal_sequence_dataset import (
    ThermalSequenceDataset,
    ThermalSequenceValPre,
)
from tools.inspect_checkpoint import load_model_for_eval
from tools.metrics import IGNORE_LABEL

# Import compute_miou from train_synthetic without running main()
import importlib.util
_ts_spec = importlib.util.spec_from_file_location(
    'train_synthetic',
    os.path.join(_HERE, 'train_synthetic.py'),
)
_ts = importlib.util.module_from_spec(_ts_spec)
_ts_spec.loader.exec_module(_ts)
compute_miou   = _ts.compute_miou


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_val_dataset(data_dir, num_frames, model):
    """Test split of data_dir. Frames without a Times/ file get the spacing the model
    was trained with."""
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
    pre = ThermalSequenceValPre(mean=mean, std=std)
    return ThermalSequenceDataset(setting, 'val', pre, num_frames,
                                  frame_interval=model.model_config['thermal_dt'])


def _load_model(ckpt_path, num_frames, img_h, img_w, device,
                backbone_type='stub'):
    # Temporal PCAF comes from the checkpoint (model_config, or the temporal_pgca
    # weights of older files).
    model, _ = load_model_for_eval(
        ckpt_path, device, passes_times=True, num_classes=2, backbone_type=backbone_type,
        num_frames=num_frames, img_size=(img_h, img_w))
    return model


@torch.no_grad()
def evaluate(model, dataset, device, num_classes=2):
    """Run inference on dataset; return (mIoU, per_class_iou_dict)."""
    all_preds  = []
    all_labels = []

    for sample in dataset:
        rgb   = sample['data'].unsqueeze(0).to(device)
        therm = sample['thermal_seq'].unsqueeze(0).to(device)
        times = sample['times'].unsqueeze(0).to(device)
        lbl   = sample['label'].numpy()

        seg_out = model(rgb, therm, times=times)
        if seg_out.shape[-2:] != lbl.shape:
            seg_out = F.interpolate(
                seg_out, size=lbl.shape, mode='bilinear', align_corners=False
            )
        pred = torch.argmax(seg_out, dim=1).squeeze(0).cpu().numpy()
        all_preds.append(pred.ravel())
        all_labels.append(lbl.ravel())

    preds  = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)

    miou, ious = compute_miou(preds, labels, num_classes, return_per_class=True)
    names = ['background', 'fruit']
    # A class that is neither labelled nor predicted is reported as 0
    per_cls = {names[c]: 0.0 if np.isnan(ious[c]) else ious[c] for c in range(num_classes)}

    return miou, per_cls


def _dataset_mode(data_dir):
    """Read mode.txt from dataset root, fallback to 'unknown'."""
    p = os.path.join(data_dir, 'mode.txt')
    if os.path.exists(p):
        return open(p).read().strip()
    return 'unknown'


def _thermal_contrast_stats(data_dir, num_frames=4):
    """
    Compute mean fruit-vs-background ΔT across test samples.
    Returns (mean_delta_t0, mean_delta_tlast) — contrast at first/last frame.
    """
    therm_dir = os.path.join(data_dir, 'Thermal')
    label_dir = os.path.join(data_dir, 'Label')
    test_file = os.path.join(data_dir, 'test.txt')
    if not os.path.exists(test_file):
        return None, None

    from PIL import Image as _PIL
    names = [l.strip() for l in open(test_file) if l.strip()]
    dt0_list, dtL_list = [], []

    for name in names:
        npy = os.path.join(therm_dir, name + '.npy')
        lbl = os.path.join(label_dir, name + '.png')
        if not (os.path.exists(npy) and os.path.exists(lbl)):
            continue
        seq = np.load(npy)                         # [T, H, W]
        label = np.array(_PIL.open(lbl).convert('L'))
        mask = (label > 0) & (label != IGNORE_LABEL)       # fruit pixels

        if mask.sum() == 0:
            continue

        for frame_idx, dt_list in [(0, dt0_list), (-1, dtL_list)]:
            frame = seq[frame_idx]
            T_fruit = frame[mask].mean()
            T_bg    = frame[label == 0].mean()
            dt_list.append(T_fruit - T_bg)

    mean_dt0 = float(np.mean(dt0_list)) if dt0_list else float('nan')
    mean_dtL = float(np.mean(dtL_list)) if dtL_list else float('nan')
    return mean_dt0, mean_dtL


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Cross-mode evaluation for heat-pulse vs. passive comparison'
    )

    # Single-checkpoint eval
    parser.add_argument('--ckpt',      default=None,
                        help='Path to trained checkpoint (.pth)')
    parser.add_argument('--data-dir',  default=None,
                        help='Dataset root directory to evaluate on')
    parser.add_argument('--num-frames', type=int, default=4)
    parser.add_argument('--img-h',      type=int, default=120)
    parser.add_argument('--img-w',      type=int, default=160)
    parser.add_argument('--backbone',   default='stub',
                        choices=['stub', 'vmamba_tiny', 'vmamba_small'])

    # Full 2×2 comparison mode
    parser.add_argument('--compare',   action='store_true',
                        help='Run full 2×2 cross-mode comparison')
    parser.add_argument('--ckpt-hp',   default=None,
                        help='heat_pulse model checkpoint (for --compare)')
    parser.add_argument('--ckpt-pa',   default=None,
                        help='passive model checkpoint (for --compare)')
    parser.add_argument('--data-hp',   default=None,
                        help='HeatPulse dataset dir (for --compare)')
    parser.add_argument('--data-pa',   default=None,
                        help='Passive dataset dir (for --compare)')

    args = parser.parse_args()

    # Resolve relative paths from HiddenObjectv2 root
    def _abs(p):
        if p and not os.path.isabs(p):
            return os.path.join(_ROOT, p)
        return p

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}\n')

    if args.compare:
        # ----------------------------------------------------------------
        # Full 2×2 matrix
        # ----------------------------------------------------------------
        ckpt_hp = _abs(args.ckpt_hp)
        ckpt_pa = _abs(args.ckpt_pa)
        data_hp = _abs(args.data_hp)
        data_pa = _abs(args.data_pa)

        for path in [ckpt_hp, ckpt_pa, data_hp, data_pa]:
            if path is None:
                parser.error('--compare requires --ckpt-hp, --ckpt-pa, --data-hp, --data-pa')
            if not os.path.exists(path):
                raise FileNotFoundError(path)

        # Print thermal contrast statistics
        print('=== Thermal Contrast Statistics (test split) ===')
        for label, ddir in [('HeatPulse', data_hp), ('Passive', data_pa)]:
            dt0, dtL = _thermal_contrast_stats(ddir, args.num_frames)
            print(f'  {label:10s}  ΔT(frame 0) = {dt0:+.2f}°C   '
                  f'ΔT(last frame) = {dtL:+.2f}°C')
        print()

        print('=== Loading models ===')
        model_hp = _load_model(ckpt_hp, args.num_frames, args.img_h, args.img_w, device, args.backbone)
        model_pa = _load_model(ckpt_pa, args.num_frames, args.img_h, args.img_w, device, args.backbone)
        print('  Both models loaded.\n')

        print('=== Building datasets ===')
        # One per model: the two may have been trained with another --thermal-dt
        hp_for_hp, hp_for_pa = (_build_val_dataset(data_hp, args.num_frames, m)
                                for m in (model_hp, model_pa))
        pa_for_hp, pa_for_pa = (_build_val_dataset(data_pa, args.num_frames, m)
                                for m in (model_hp, model_pa))
        print(f'  HeatPulse test: {len(hp_for_hp)} samples')
        print(f'  Passive   test: {len(pa_for_pa)} samples\n')

        results = {}
        combos = [
            ('hp_on_hp', model_hp, hp_for_hp, 'HeatPulse model → HeatPulse data (same-mode)'),
            ('hp_on_pa', model_hp, pa_for_hp, 'HeatPulse model → Passive data   (cross-mode)'),
            ('pa_on_hp', model_pa, hp_for_pa, 'Passive   model → HeatPulse data (cross-mode)'),
            ('pa_on_pa', model_pa, pa_for_pa, 'Passive   model → Passive data   (same-mode)'),
        ]

        print('=== Evaluation ===')
        for key, mdl, ds, desc in combos:
            print(f'  {desc}')
            miou, per_cls = evaluate(mdl, ds, device)
            results[key] = (miou, per_cls)
            bg_iou   = per_cls['background']
            fruit_iou = per_cls['fruit']
            print(f'    mIoU={miou:.4f}  bg={bg_iou:.4f}  fruit={fruit_iou:.4f}\n')

        print()
        print('╔══════════════════════════════════════════════════════════════╗')
        print('║         2×2 Cross-Mode Evaluation Matrix (mIoU)             ║')
        print('╠══════════════════════╦═══════════════╦══════════════════════╣')
        print('║  Train \\ Eval        ║  HeatPulse    ║  Passive             ║')
        print('╠══════════════════════╬═══════════════╬══════════════════════╣')
        hp_hp = results['hp_on_hp'][0]
        hp_pa = results['hp_on_pa'][0]
        pa_hp = results['pa_on_hp'][0]
        pa_pa = results['pa_on_pa'][0]
        print(f'║  HeatPulse (active)  ║  {hp_hp:.4f} ✓     ║  {hp_pa:.4f}             ║')
        print(f'║  Passive (diurnal)   ║  {pa_hp:.4f}       ║  {pa_pa:.4f} ✓           ║')
        print('╚══════════════════════╩═══════════════╩══════════════════════╝')
        print()
        print(f'  Δ same-mode advantage (HeatPulse): {hp_hp - pa_hp:+.4f}')
        print(f'  Δ same-mode advantage (Passive):   {pa_pa - hp_pa:+.4f}')
        print(f'  Cross-mode gap (HP→PA vs PA→PA):   {pa_pa - hp_pa:+.4f}')
        print()

    else:
        # ----------------------------------------------------------------
        # Single checkpoint eval
        # ----------------------------------------------------------------
        if not args.ckpt or not args.data_dir:
            parser.error('Provide --ckpt and --data-dir, or use --compare')

        ckpt_path = _abs(args.ckpt)
        data_dir  = _abs(args.data_dir)

        mode = _dataset_mode(data_dir)
        print(f'Dataset mode : {mode}')

        dt0, dtL = _thermal_contrast_stats(data_dir, args.num_frames)
        print(f'ΔT(frame 0)  : {dt0:+.2f}°C  (fruit − background)')
        print(f'ΔT(last)     : {dtL:+.2f}°C')
        print()

        print(f'Loading model from {ckpt_path} ...')
        model = _load_model(ckpt_path, args.num_frames, args.img_h, args.img_w, device, args.backbone)

        ds = _build_val_dataset(data_dir, args.num_frames, model)
        print(f'Evaluating on {len(ds)} test samples ...\n')

        miou, per_cls = evaluate(model, ds, device)
        print(f'mIoU           : {miou:.4f}')
        for cls, iou in per_cls.items():
            print(f'  {cls:12s}: {iou:.4f}')


if __name__ == '__main__':
    main()
