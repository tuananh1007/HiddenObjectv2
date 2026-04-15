"""
Occlusion-level analysis for KFuji: stratify test samples by the
difficulty of the trivial cooling-rate baseline (proxy for thermal
contrast / occlusion difficulty) and report model performance per stratum.

Also computes an "RGB visibility score" per sample: how well the fruit
region in the label mask correlates with distinctive RGB features.
Samples where the RGB visibility is LOW but thermal performance is HIGH
are evidence of the physics-guided advantage under occlusion.

Produces a JSON report and prints a summary table.

Usage:
    python tools/eval_occlusion_analysis.py \
        --data-dir datasets/KFuji_HiddenFruits \
        --ckpt logs/kfuji_vmamba_v5_full/ckpt/s2_epoch_030.pth \
        --backbone vmamba_tiny --img-h 373 --img-w 548
"""

import os, sys, argparse, json
import numpy as np
from PIL import Image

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

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def compute_iou(pred, gt, cls=1):
    p = (pred == cls)
    g = (gt == cls)
    inter = (p & g).sum()
    union = (p | g).sum()
    if union == 0:
        return 1.0 if inter == 0 else 0.0
    return float(inter) / float(union)


def rgb_visibility_score(rgb_path, label):
    """
    Compute how visually distinct the object region is from the background in RGB.
    Uses the absolute mean color difference between object and background regions
    normalized by the overall image standard deviation.
    Low score → object blends into background (occluded/camouflaged).
    """
    img = np.array(Image.open(rgb_path).convert('RGB')).astype(np.float32)
    # Resize label to match image if needed
    if img.shape[:2] != label.shape:
        from PIL import Image as PILImage
        label_resized = np.array(PILImage.fromarray(label.astype(np.uint8)).resize(
            (img.shape[1], img.shape[0]), PILImage.NEAREST))
    else:
        label_resized = label

    obj_mask = label_resized == 1
    bg_mask  = label_resized == 0

    if not obj_mask.any() or not bg_mask.any():
        return 0.0

    obj_mean = img[obj_mask].mean(axis=0)  # [3]
    bg_mean  = img[bg_mask].mean(axis=0)   # [3]
    img_std  = img.std() + 1e-6

    color_diff = np.linalg.norm(obj_mean - bg_mean)
    return float(color_diff / img_std)


def trivial_baseline_iou(thermal_npy, label):
    """
    Compute the trivial cooling-rate threshold baseline mIoU for a single sample.
    Threshold: pixels where |T(0) - T(last)| > optimal_tau.
    We sweep tau on this sample and return the best mIoU.
    """
    frame0 = thermal_npy[0]
    frame_last = thermal_npy[-1]
    cooling_rate = np.abs(frame0 - frame_last)

    best_miou = 0.0
    for tau in np.linspace(cooling_rate.min(), cooling_rate.max(), 100):
        pred = (cooling_rate > tau).astype(np.int32)
        obj_iou = compute_iou(pred, label, 1)
        bg_iou  = compute_iou(pred, label, 0)
        miou = (obj_iou + bg_iou) / 2.0
        if miou > best_miou:
            best_miou = miou
    return best_miou


@torch.no_grad()
def evaluate_all(model, dataset, data_dir, device):
    """Run model inference and compute per-sample metrics."""
    model.eval()
    results = []

    for idx in range(len(dataset)):
        sample = dataset[idx]
        name = dataset.file_names[idx]

        rgb_t  = sample['data'].unsqueeze(0).to(device)
        therm_t = sample['thermal_seq'].unsqueeze(0).to(device)
        gt = sample['label'].numpy().astype(np.int32)

        seg_out = model(rgb_t, therm_t)
        if seg_out.shape[-2:] != gt.shape:
            seg_out = F.interpolate(seg_out, size=gt.shape,
                                    mode='bilinear', align_corners=False)
        pred = torch.argmax(seg_out, dim=1).squeeze(0).cpu().numpy().astype(np.int32)

        obj_iou = compute_iou(pred, gt, 1)
        bg_iou  = compute_iou(pred, gt, 0)
        model_miou = (obj_iou + bg_iou) / 2.0

        # Thermal data
        therm_np = sample['thermal_seq'].numpy()

        # Trivial baseline
        trivial_miou = trivial_baseline_iou(therm_np, gt)

        # RGB visibility score
        rgb_path = os.path.join(data_dir, 'RGB', name + '.png')
        if os.path.exists(rgb_path):
            vis_score = rgb_visibility_score(rgb_path, gt)
        else:
            vis_score = float('nan')

        # Thermal SNR
        t_mean = therm_np.mean(axis=0)
        obj_mask = (gt == 1)
        bg_mask  = (gt == 0)
        if obj_mask.any() and bg_mask.any():
            snr = abs(float(t_mean[obj_mask].mean()) - float(t_mean[bg_mask].mean())) / 0.3
        else:
            snr = 0.0

        results.append({
            'name': name, 'idx': idx,
            'model_miou': model_miou, 'obj_iou': obj_iou,
            'trivial_miou': trivial_miou,
            'advantage': model_miou - trivial_miou,
            'rgb_visibility': vis_score,
            'snr': snr,
            'obj_pixels': int(obj_mask.sum()),
        })

        if (idx + 1) % 50 == 0:
            print(f'  Evaluated {idx+1}/{len(dataset)}')

    return results


def stratify_and_report(results, key='trivial_miou', n_bins=4):
    """Bin results into quartiles by a given key."""
    values = [r[key] for r in results]
    percentiles = np.linspace(0, 100, n_bins + 1)
    boundaries = np.percentile(values, percentiles)

    strata = []
    for i in range(n_bins):
        lo, hi = boundaries[i], boundaries[i + 1]
        if i < n_bins - 1:
            group = [r for r in results if lo <= r[key] < hi]
        else:
            group = [r for r in results if lo <= r[key] <= hi]

        if not group:
            continue

        strata.append({
            'bin': f'Q{i+1} [{lo:.3f}, {hi:.3f}]',
            'n': len(group),
            'mean_model_miou': float(np.mean([r['model_miou'] for r in group])),
            'mean_trivial_miou': float(np.mean([r['trivial_miou'] for r in group])),
            'mean_advantage': float(np.mean([r['advantage'] for r in group])),
            'mean_rgb_vis': float(np.nanmean([r['rgb_visibility'] for r in group])),
            'mean_snr': float(np.mean([r['snr'] for r in group])),
        })

    return strata


def main():
    parser = argparse.ArgumentParser(description='Occlusion-level analysis')
    parser.add_argument('--ckpt',       required=True)
    parser.add_argument('--data-dir',   required=True)
    parser.add_argument('--backbone',   default='vmamba_tiny',
                        choices=['stub', 'vmamba_tiny', 'vmamba_small', 'vmamba_base'])
    parser.add_argument('--num-frames', type=int, default=4)
    parser.add_argument('--img-h',      type=int, default=373)
    parser.add_argument('--img-w',      type=int, default=548)
    parser.add_argument('--out-json',   default=None)
    parser.add_argument('--device',     default='cuda')
    args = parser.parse_args()

    if not os.path.isabs(args.data_dir):
        args.data_dir = os.path.join(_ROOT, args.data_dir)
    if not os.path.isabs(args.ckpt):
        args.ckpt = os.path.join(_ROOT, args.ckpt)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # Build model
    model = SyntheticModel(
        num_classes=2, physics_hidden_dim=64, physics_out_dim=64,
        num_temporal_frames=args.num_frames, decoder_dim=128,
        pcaf_num_heads=4, img_size=(args.img_h, args.img_w),
        backbone_type=args.backbone,
    ).to(device)

    ckpt_data = torch.load(args.ckpt, map_location='cpu')
    state = ckpt_data if not isinstance(ckpt_data, dict) else \
        ckpt_data.get('model_state', ckpt_data.get('model', ckpt_data.get('state_dict', ckpt_data)))
    model.load_state_dict(state, strict=False)
    model.eval()

    # Build dataset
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
        'class_names':    ['background', 'object'],
    }
    pre = ThermalSequenceValPre(mean=MEAN.tolist(), std=STD.tolist())
    dataset = ThermalSequenceDataset(setting=setting, split_name='val',
                                     preprocess=pre, num_frames=args.num_frames)
    print(f'Dataset: {len(dataset)} test samples')

    # Evaluate
    results = evaluate_all(model, dataset, args.data_dir, device)

    # Stratify by trivial baseline difficulty
    print('\n' + '='*70)
    print('  Stratification by Trivial Baseline Difficulty (proxy for occlusion)')
    print('='*70)
    trivial_strata = stratify_and_report(results, key='trivial_miou', n_bins=4)
    print(f'  {"Quartile":<30} {"n":>4} {"Model":>8} {"Trivial":>8} {"Adv.":>8} {"RGB vis":>8}')
    print(f'  {"-"*70}')
    for s in trivial_strata:
        print(f'  {s["bin"]:<30} {s["n"]:>4} {s["mean_model_miou"]:>7.2%} '
              f'{s["mean_trivial_miou"]:>7.2%} {s["mean_advantage"]:>+7.2%} '
              f'{s["mean_rgb_vis"]:>8.3f}')

    # Stratify by RGB visibility
    print('\n' + '='*70)
    print('  Stratification by RGB Visibility Score')
    print('='*70)
    rgb_strata = stratify_and_report(results, key='rgb_visibility', n_bins=4)
    print(f'  {"Quartile":<30} {"n":>4} {"Model":>8} {"Trivial":>8} {"Adv.":>8} {"SNR":>8}')
    print(f'  {"-"*70}')
    for s in rgb_strata:
        print(f'  {s["bin"]:<30} {s["n"]:>4} {s["mean_model_miou"]:>7.2%} '
              f'{s["mean_trivial_miou"]:>7.2%} {s["mean_advantage"]:>+7.2%} '
              f'{s["mean_snr"]:>8.3f}')

    # Overall summary
    print('\n  Overall:')
    print(f'    Model mIoU:   {np.mean([r["model_miou"] for r in results]):.4f}')
    print(f'    Trivial mIoU: {np.mean([r["trivial_miou"] for r in results]):.4f}')
    print(f'    Advantage:    {np.mean([r["advantage"] for r in results]):+.4f}')

    # Save JSON
    out_json = args.out_json or os.path.join(_ROOT, 'logs', 'eval_occlusion_analysis.json')
    report = {
        'data_dir': args.data_dir,
        'ckpt': args.ckpt,
        'n_samples': len(results),
        'by_trivial_difficulty': trivial_strata,
        'by_rgb_visibility': rgb_strata,
        'per_sample': results,
    }
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, 'w') as f:
        json.dump(report, f, indent=2)
    print(f'\nSaved → {out_json}')


if __name__ == '__main__':
    main()
