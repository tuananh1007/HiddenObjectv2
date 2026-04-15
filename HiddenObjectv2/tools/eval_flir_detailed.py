"""
Detailed FLIR evaluation: per-class IoU, per-sample object IoU histogram,
size-stratified analysis, and cross-material evaluation.

Produces a JSON report and prints a LaTeX-ready table.

Usage:
    python tools/eval_flir_detailed.py \
        --ckpt logs/exp13_person_baseline_vmamba/ckpt/s2_epoch_030.pth \
        --data-dir datasets_hr/FLIR_ADAS_Person \
        --backbone vmamba_tiny --img-h 373 --img-w 548 \
        --name "Person in-domain VMamba"

    # Cross-material: evaluate Person checkpoint on Vehicle data
    python tools/eval_flir_detailed.py \
        --ckpt logs/exp13_person_baseline_vmamba/ckpt/s2_epoch_030.pth \
        --data-dir datasets_hr/FLIR_ADAS_Vehicle \
        --backbone vmamba_tiny --img-h 373 --img-w 548 \
        --name "Person->Vehicle VMamba"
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

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]


def compute_sample_iou(pred, label, cls=1):
    p = (pred == cls)
    g = (label == cls)
    inter = (p & g).sum()
    union = (p | g).sum()
    if union == 0:
        return 1.0 if inter == 0 else 0.0
    return float(inter) / float(union)


@torch.no_grad()
def evaluate_detailed(model, dataset, data_dir, device):
    model.eval()
    results = []

    for i in range(len(dataset)):
        sample = dataset[i]
        name = dataset.file_names[i]

        rgb   = sample['data'].unsqueeze(0).to(device)
        therm = sample['thermal_seq'].unsqueeze(0).to(device)
        lbl   = sample['label'].numpy().astype(np.uint8)
        lH, lW = lbl.shape

        seg_out = model(rgb, therm)
        if seg_out.shape[-2:] != (lH, lW):
            seg_out = F.interpolate(seg_out, size=(lH, lW),
                                    mode='bilinear', align_corners=False)
        pred = torch.argmax(seg_out, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

        obj_iou = compute_sample_iou(pred, lbl, cls=1)
        bg_iou  = compute_sample_iou(pred, lbl, cls=0)
        miou    = (obj_iou + bg_iou) / 2.0

        # Object size (in pixels)
        obj_pixels = int((lbl == 1).sum())

        # Thermal SNR
        therm_np = sample['thermal_seq'].numpy()
        t_mean = therm_np.mean(axis=0)
        obj_mask = (lbl == 1)
        bg_mask  = (lbl == 0)
        if obj_mask.any() and bg_mask.any():
            snr = abs(float(t_mean[obj_mask].mean()) - float(t_mean[bg_mask].mean())) / 0.3
        else:
            snr = 0.0

        results.append({
            'name': name, 'idx': i,
            'obj_iou': obj_iou, 'bg_iou': bg_iou, 'miou': miou,
            'obj_pixels': obj_pixels, 'snr': snr,
            'detected': obj_iou > 0,
        })

        if (i + 1) % 50 == 0:
            print(f'  Evaluated {i+1}/{len(dataset)}')

    return results


def stratify_by_size(results, bins=None):
    """Bin results by object pixel count."""
    if bins is None:
        bins = [0, 500, 2000, 10000, 50000, float('inf')]
    labels = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        hi_str = f'{int(hi)}' if hi < float('inf') else '∞'
        labels.append(f'[{int(lo)}, {hi_str})')

    strata = {l: [] for l in labels}
    for r in results:
        for (lo, hi), l in zip(zip(bins[:-1], bins[1:]), labels):
            if lo <= r['obj_pixels'] < hi:
                strata[l].append(r)
                break

    rows = []
    for l in labels:
        group = strata[l]
        if not group:
            continue
        rows.append({
            'size_bin': l,
            'n': len(group),
            'mean_obj_iou': float(np.mean([r['obj_iou'] for r in group])),
            'mean_miou': float(np.mean([r['miou'] for r in group])),
            'detection_rate': float(np.mean([r['detected'] for r in group])),
            'mean_snr': float(np.mean([r['snr'] for r in group])),
        })
    return rows


def print_report(results, name, size_rows):
    """Print summary to stdout."""
    obj_ious = [r['obj_iou'] for r in results]
    bg_ious  = [r['bg_iou'] for r in results]
    mious    = [r['miou'] for r in results]

    print(f'\n{"="*60}')
    print(f'  {name}')
    print(f'{"="*60}')
    print(f'  Samples:        {len(results)}')
    print(f'  mIoU:           {np.mean(mious):.4f} ± {np.std(mious):.4f}')
    print(f'  Background IoU: {np.mean(bg_ious):.4f} ± {np.std(bg_ious):.4f}')
    print(f'  Object IoU:     {np.mean(obj_ious):.4f} ± {np.std(obj_ious):.4f}')
    print(f'  Detection rate: {np.mean([r["detected"] for r in results]):.1%}')
    print(f'  Zero-IoU cases: {sum(1 for r in results if r["obj_iou"] == 0)}')
    print(f'  Low IoU (<0.3): {sum(1 for r in results if r["obj_iou"] < 0.3)}')

    print(f'\n  Size-stratified breakdown:')
    print(f'  {"Size bin":<20} {"n":>5} {"Obj IoU":>10} {"mIoU":>10} {"Det%":>8} {"SNR":>8}')
    print(f'  {"-"*60}')
    for row in size_rows:
        print(f'  {row["size_bin"]:<20} {row["n"]:>5} '
              f'{row["mean_obj_iou"]:>10.4f} {row["mean_miou"]:>10.4f} '
              f'{row["detection_rate"]:>7.1%} {row["mean_snr"]:>8.3f}')


def main():
    parser = argparse.ArgumentParser(description='Detailed FLIR evaluation')
    parser.add_argument('--ckpt',       required=True)
    parser.add_argument('--data-dir',   required=True)
    parser.add_argument('--name',       default='FLIR Eval')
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
        num_classes=2,
        physics_hidden_dim=64, physics_out_dim=64,
        num_temporal_frames=args.num_frames,
        decoder_dim=128, pcaf_num_heads=4,
        img_size=(args.img_h, args.img_w),
        backbone_type=args.backbone,
    ).to(device)

    ckpt_data = torch.load(args.ckpt, map_location='cpu')
    state = ckpt_data if not isinstance(ckpt_data, dict) else \
        ckpt_data.get('model_state', ckpt_data.get('model', ckpt_data.get('state_dict', ckpt_data)))
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f'Loaded: {len(missing)} missing, {len(unexpected)} unexpected keys')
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
    pre = ThermalSequenceValPre(mean=MEAN, std=STD)
    dataset = ThermalSequenceDataset(setting=setting, split_name='val',
                                     preprocess=pre, num_frames=args.num_frames)
    print(f'Dataset: {len(dataset)} samples from {args.data_dir}')

    # Evaluate
    results = evaluate_detailed(model, dataset, args.data_dir, device)
    size_rows = stratify_by_size(results)
    print_report(results, args.name, size_rows)

    # Save JSON
    out_json = args.out_json or os.path.join(
        _ROOT, 'logs', f'eval_flir_detailed_{os.path.basename(args.data_dir)}.json')
    report = {
        'name': args.name,
        'ckpt': args.ckpt,
        'data_dir': args.data_dir,
        'n_samples': len(results),
        'mIoU': float(np.mean([r['miou'] for r in results])),
        'bg_IoU': float(np.mean([r['bg_iou'] for r in results])),
        'obj_IoU': float(np.mean([r['obj_iou'] for r in results])),
        'detection_rate': float(np.mean([r['detected'] for r in results])),
        'size_stratified': size_rows,
        'per_sample': results,
    }
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, 'w') as f:
        json.dump(report, f, indent=2)
    print(f'\nSaved → {out_json}')


if __name__ == '__main__':
    main()
