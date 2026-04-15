"""
Empirical Privacy Boundary Validation — SNR vs Detection Success

For each test sample, computes the thermal SNR (signal-to-noise ratio) as:
    SNR = |mean(T_object) - mean(T_background)| / noise_std

Then bins samples by SNR and reports mIoU and detection rate per bin,
empirically validating Proposition 1's identifiability condition.

Usage:
    python tools/eval_snr_boundary.py \
        --ckpt logs/exp13_person_baseline_vmamba/ckpt/best.pth \
        --data-dir datasets/FLIR_ADAS_Person \
        --backbone vmamba_tiny --img-h 373 --img-w 548 --num-frames 4

    python tools/eval_snr_boundary.py \
        --ckpt logs/exp11_baseline_vmamba/ckpt/best.pth \
        --data-dir datasets/FLIR_ADAS_Person \
        --backbone vmamba_tiny --img-h 373 --img-w 548 --num-frames 4 \
        --name "Zero-shot Apple→Person"
"""

import os, sys, argparse, json
import numpy as np
import torch
import torch.nn.functional as F

_HERE  = os.path.dirname(os.path.abspath(__file__))
_ROOT  = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

import importlib.util
_spec = importlib.util.spec_from_file_location(
    'train_synthetic', os.path.join(_HERE, 'train_synthetic.py'))
_ts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ts)
SyntheticModel = _ts.SyntheticModel

from dataloader.thermal_sequence_dataset import (
    ThermalSequenceDataset, ThermalSequenceValPre,
)


def compute_sample_snr(thermal_npy, label_npy, noise_std=0.3):
    """Compute per-sample thermal SNR from raw thermal sequence and label.

    SNR = |mean(T_obj) - mean(T_bg)| / noise_std

    Uses the mean frame (average over T) for spatial SNR.
    """
    # thermal_npy: [T, H, W] or we get the mean frame
    if thermal_npy.ndim == 3:
        t_mean = thermal_npy.mean(axis=0)  # [H, W]
    else:
        t_mean = thermal_npy

    fg = label_npy > 0
    bg = label_npy == 0

    if not fg.any() or not bg.any():
        return float('nan')

    T_obj = float(t_mean[fg].mean())
    T_bg  = float(t_mean[bg].mean())
    snr   = abs(T_obj - T_bg) / noise_std
    return snr


@torch.no_grad()
def evaluate_with_snr(model, val_dataset, data_dir, device, noise_std=0.3):
    """Run evaluation, collecting per-sample SNR and IoU."""
    model.eval()
    results = []

    for i, sample in enumerate(val_dataset):
        rgb   = sample['data'].unsqueeze(0).to(device)
        therm = sample['thermal_seq'].unsqueeze(0).to(device)
        lbl   = sample['label'].numpy()
        lH, lW = lbl.shape

        # Forward pass
        with torch.backends.cudnn.flags(benchmark=False):
            seg_out = model(rgb, therm)
        if seg_out.shape[-2:] != (lH, lW):
            seg_out = F.interpolate(seg_out, size=(lH, lW),
                                    mode='bilinear', align_corners=False)
        pred = torch.argmax(seg_out, dim=1).squeeze(0).cpu().numpy()

        # Per-sample metrics
        fg = lbl == 1
        bg = lbl == 0
        if fg.any():
            tp = np.sum((pred == 1) & fg)
            fn = np.sum((pred != 1) & fg)
            fp = np.sum((pred == 1) & bg)
            denom = tp + fn + fp
            obj_iou = tp / denom if denom > 0 else float('nan')
            detected = obj_iou > 0
        else:
            obj_iou = float('nan')
            detected = False

        # Overall mIoU for this sample
        ious = []
        for c in range(2):
            tp_c = np.sum((pred == c) & (lbl == c))
            fn_c = np.sum((pred != c) & (lbl == c))
            fp_c = np.sum((pred == c) & (lbl != c))
            d = tp_c + fn_c + fp_c
            ious.append(tp_c / d if d > 0 else float('nan'))
        miou = float(np.nanmean(ious))

        # Compute SNR from raw thermal sequence
        therm_raw = sample['thermal_seq'].numpy()  # [T, H, W] normalized
        snr = compute_sample_snr(therm_raw, lbl, noise_std)

        # Also compute cooling rate gap if T > 1
        if therm_raw.shape[0] > 1:
            cooling = therm_raw[0] - therm_raw[-1]  # first - last frame
            if fg.any() and bg.any():
                cool_obj = float(cooling[fg].mean())
                cool_bg  = float(cooling[bg].mean())
                cool_gap = abs(cool_obj - cool_bg)
            else:
                cool_gap = float('nan')
        else:
            cool_gap = float('nan')

        results.append({
            'idx': i,
            'snr': snr,
            'cooling_gap': cool_gap,
            'obj_iou': obj_iou,
            'miou': miou,
            'detected': bool(detected),
            'fg_fraction': float(fg.sum()) / fg.size if fg.size > 0 else 0,
        })

        if (i + 1) % 50 == 0:
            print(f'  [{i+1}/{len(val_dataset)}] snr={snr:.2f} obj_iou={obj_iou:.4f}')

    return results


def bin_results(results, n_bins=5, by='snr'):
    """Bin results by SNR (or cooling_gap) and report per-bin stats."""
    valid = [r for r in results if not np.isnan(r[by]) and not np.isnan(r['obj_iou'])]
    if not valid:
        return []

    values = np.array([r[by] for r in valid])
    bin_edges = np.percentile(values, np.linspace(0, 100, n_bins + 1))
    # Ensure unique edges
    bin_edges = np.unique(bin_edges)
    n_bins = len(bin_edges) - 1

    bins = []
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b < n_bins - 1:
            in_bin = [r for r in valid if lo <= r[by] < hi]
        else:
            in_bin = [r for r in valid if lo <= r[by] <= hi]

        if not in_bin:
            continue

        obj_ious = [r['obj_iou'] for r in in_bin]
        mious    = [r['miou'] for r in in_bin]
        detects  = [r['detected'] for r in in_bin]

        bins.append({
            'bin_lo': float(lo),
            'bin_hi': float(hi),
            'bin_mid': float((lo + hi) / 2),
            'n': len(in_bin),
            'mean_obj_iou': float(np.nanmean(obj_ious)),
            'mean_miou': float(np.nanmean(mious)),
            'detection_rate': float(np.mean(detects)),
            'std_obj_iou': float(np.nanstd(obj_ious)),
        })

    return bins


def main():
    parser = argparse.ArgumentParser(description='SNR vs detection boundary eval')
    parser.add_argument('--ckpt',       required=True)
    parser.add_argument('--data-dir',   required=True)
    parser.add_argument('--split',      default='test')
    parser.add_argument('--name',       default='')
    parser.add_argument('--num-frames', type=int, default=4)
    parser.add_argument('--img-h',      type=int, default=373)
    parser.add_argument('--img-w',      type=int, default=548)
    parser.add_argument('--backbone',   default='vmamba_tiny',
                        choices=['stub', 'vmamba_tiny', 'vmamba_small', 'vmamba_base'])
    parser.add_argument('--noise-std',  type=float, default=0.3,
                        help='Assumed sensor noise std (°C) for SNR computation')
    parser.add_argument('--n-bins',     type=int, default=5)
    parser.add_argument('--out-json',   default=None,
                        help='Save results to JSON file')
    args = parser.parse_args()

    if not os.path.isabs(args.data_dir):
        args.data_dir = os.path.join(_ROOT, args.data_dir)
    if not os.path.isabs(args.ckpt):
        args.ckpt = os.path.join(_ROOT, args.ckpt)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model
    ckpt_data = torch.load(args.ckpt, map_location=device)
    model = SyntheticModel(
        num_classes=2, physics_hidden_dim=64, physics_out_dim=64,
        num_temporal_frames=args.num_frames, decoder_dim=128,
        pcaf_num_heads=4, img_size=(args.img_h, args.img_w),
        backbone_type=args.backbone, w_contrast=0.0,
    ).to(device)
    model.load_state_dict(ckpt_data['model_state'], strict=False)
    model.eval()

    # Dataset
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    split_file = f'{args.split}.txt'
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
        'eval_source':    os.path.join(args.data_dir, split_file),
        'class_names':    ['background', 'object'],
    }
    val_pre = ThermalSequenceValPre(mean=mean, std=std)
    val_ds  = ThermalSequenceDataset(setting, 'val', val_pre, args.num_frames)

    title = args.name or f'{args.backbone} on {os.path.basename(args.data_dir)}'
    print(f'\n{"="*70}')
    print(f'  SNR Boundary Validation: {title}')
    print(f'  Dataset: {os.path.basename(args.data_dir)} ({len(val_ds)} samples)')
    print(f'  Noise std: {args.noise_std}°C  |  Bins: {args.n_bins}')
    print(f'{"="*70}\n')

    results = evaluate_with_snr(model, val_ds, args.data_dir, device, args.noise_std)

    # Overall stats
    valid = [r for r in results if not np.isnan(r['obj_iou'])]
    if valid:
        overall_miou = float(np.nanmean([r['miou'] for r in valid]))
        overall_detect = float(np.mean([r['detected'] for r in valid]))
        snr_vals = [r['snr'] for r in valid if not np.isnan(r['snr'])]
        print(f'\n  Overall: mIoU={overall_miou*100:.2f}%  '
              f'detect={overall_detect*100:.1f}%  n={len(valid)}')
        if snr_vals:
            print(f'  SNR range: [{min(snr_vals):.2f}, {max(snr_vals):.2f}]  '
                  f'median={np.median(snr_vals):.2f}')

    # Bin by SNR
    snr_bins = bin_results(results, args.n_bins, by='snr')
    if snr_bins:
        print(f'\n  {"SNR Range":>20s}  {"n":>5s}  {"mIoU":>8s}  '
              f'{"Obj IoU":>8s}  {"Detect":>8s}')
        print(f'  {"-"*55}')
        for b in snr_bins:
            print(f'  [{b["bin_lo"]:6.2f}, {b["bin_hi"]:6.2f}]  '
                  f'{b["n"]:5d}  {b["mean_miou"]*100:7.2f}%  '
                  f'{b["mean_obj_iou"]*100:7.2f}%  '
                  f'{b["detection_rate"]*100:7.1f}%')

    # Bin by cooling gap
    cool_bins = bin_results(results, args.n_bins, by='cooling_gap')
    if cool_bins:
        print(f'\n  {"Cool Gap Range":>20s}  {"n":>5s}  {"mIoU":>8s}  '
              f'{"Obj IoU":>8s}  {"Detect":>8s}')
        print(f'  {"-"*55}')
        for b in cool_bins:
            print(f'  [{b["bin_lo"]:6.4f}, {b["bin_hi"]:6.4f}]  '
                  f'{b["n"]:5d}  {b["mean_miou"]*100:7.2f}%  '
                  f'{b["mean_obj_iou"]*100:7.2f}%  '
                  f'{b["detection_rate"]*100:7.1f}%')

    # Save JSON
    if args.out_json:
        out_path = args.out_json if os.path.isabs(args.out_json) \
                   else os.path.join(_ROOT, args.out_json)
        with open(out_path, 'w') as f:
            json.dump({
                'name': title,
                'noise_std': args.noise_std,
                'n_samples': len(results),
                'overall_miou': overall_miou if valid else None,
                'overall_detect': overall_detect if valid else None,
                'per_sample': results,
                'snr_bins': snr_bins,
                'cooling_bins': cool_bins,
            }, f, indent=2)
        print(f'\n  Saved: {out_path}')

    print()


if __name__ == '__main__':
    main()
