"""
Cross-Material Transfer Evaluation — Experiment 12 (Real-World Generalization)

Tests whether a model trained on SYNTHETIC hidden-apple heat-pulse sequences
can segment objects in REAL-WORLD FLIR ADAS thermal images of vehicles and people.

This is a much stronger test of physics-encoder generalization than synthetic
cross-species transfer (Exp 11), because:
  - Source domain: synthetic, indoor, controlled heat-pulse, fruit tissue (α≈0.3)
  - Target domain: real, outdoor, steady-state thermal, metal/human (α varies 5-50×)
  - No domain overlap in material type, acquisition protocol, or scene context

The cross-material gap directly probes whether the physics encoder learns
truly material-agnostic PDE representations (hypothesis) vs. fruit-specific
thermal fingerprints (null hypothesis).

Usage:
    python tools/eval_cross_material.py \
        --ckpt logs/cross_species_baseline/ckpt/best.pth \
        --data-dir datasets/FLIR_ADAS_Person \
        --name "Baseline on FLIR-Person"

    python tools/eval_cross_material.py \
        --ckpt logs/cross_species_contrast/ckpt/best.pth \
        --data-dir datasets/FLIR_ADAS_Person \
        --name "Contrastive on FLIR-Person"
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

import importlib.util
_spec = importlib.util.spec_from_file_location(
    'train_synthetic', os.path.join(_HERE, 'train_synthetic.py')
)
_ts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ts)
SyntheticModel = _ts.SyntheticModel

from dataloader.thermal_sequence_dataset import (
    ThermalSequenceDataset, ThermalSequenceValPre,
)


def compute_metrics(preds, labels, num_classes=2):
    """Returns (overall_mIoU, per_class_IoU, detection_rate_for_class1)."""
    mask   = labels != 255
    preds  = preds[mask]
    labels = labels[mask]
    ious   = []
    for c in range(num_classes):
        tp = np.sum((preds == c) & (labels == c))
        fn = np.sum((preds != c) & (labels == c))
        fp = np.sum((preds == c) & (labels != c))
        denom = tp + fn + fp
        ious.append(tp / denom if denom > 0 else float('nan'))
    return float(np.nanmean(ious)), ious


@torch.no_grad()
def evaluate(model, val_dataset, device):
    model.eval()
    all_preds  = []
    all_labels = []
    per_sample_obj_ious = []

    for sample in val_dataset:
        rgb   = sample['data'].unsqueeze(0).to(device)
        therm = sample['thermal_seq'].unsqueeze(0).to(device)
        lbl   = sample['label'].numpy()
        lH, lW = lbl.shape

        with torch.backends.cudnn.flags(benchmark=False):
            seg_out = model(rgb, therm)
        if seg_out.shape[-2:] != (lH, lW):
            seg_out = F.interpolate(seg_out, size=(lH, lW),
                                    mode='bilinear', align_corners=False)
        pred = torch.argmax(seg_out, dim=1).squeeze(0).cpu().numpy()

        all_preds.append(pred.ravel())
        all_labels.append(lbl.ravel())

        # Per-sample object IoU (class 1)
        tp = np.sum((pred == 1) & (lbl == 1))
        fn = np.sum((pred != 1) & (lbl == 1))
        fp = np.sum((pred == 1) & (lbl != 1))
        denom = tp + fn + fp
        per_sample_obj_ious.append(tp / denom if denom > 0 else float('nan'))

    preds  = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    miou, per_cls = compute_metrics(preds, labels)
    detect_rate   = float(np.nanmean(np.array(per_sample_obj_ious) > 0))
    mean_obj_iou  = float(np.nanmean(per_sample_obj_ious))

    return {
        'mIoU':          miou,
        'bg_IoU':        per_cls[0],
        'obj_IoU':       per_cls[1],
        'mean_obj_IoU':  mean_obj_iou,
        'detection_rate': detect_rate,
        'n_samples':     len(per_sample_obj_ious),
    }


def main():
    parser = argparse.ArgumentParser(description='Cross-material zero-shot eval')
    parser.add_argument('--ckpt',       required=True, help='Model checkpoint .pth')
    parser.add_argument('--data-dir',   required=True, help='FLIR ADAS subset root')
    parser.add_argument('--split',      default='test', choices=['train', 'test'])
    parser.add_argument('--name',       default='', help='Label for output')
    parser.add_argument('--num-frames', type=int, default=4)
    parser.add_argument('--img-h',      type=int, default=120)
    parser.add_argument('--img-w',      type=int, default=160)
    parser.add_argument('--backbone',   default='stub',
                        choices=['stub', 'vmamba_tiny', 'vmamba_small', 'vmamba_base'])
    args = parser.parse_args()

    if not os.path.isabs(args.data_dir):
        args.data_dir = os.path.join(_ROOT, args.data_dir)
    if not os.path.isabs(args.ckpt):
        args.ckpt = os.path.join(_ROOT, args.ckpt)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model
    ckpt_data = torch.load(args.ckpt, map_location=device)
    model = SyntheticModel(
        num_classes=2,
        physics_hidden_dim=64,
        physics_out_dim=64,
        num_temporal_frames=args.num_frames,
        decoder_dim=128,
        pcaf_num_heads=4,
        img_size=(args.img_h, args.img_w),
        backbone_type=args.backbone,
        w_contrast=0.0,
    ).to(device)
    model.load_state_dict(ckpt_data['model_state'], strict=False)
    model.eval()

    # Dataset
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    split_file = 'test.txt' if args.split == 'test' else 'train.txt'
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

    # Read material metadata
    species_file = os.path.join(args.data_dir, 'species.txt')
    material = (open(species_file).read().strip()
                if os.path.exists(species_file) else '?')

    print(f'\n{"="*60}')
    print(f'  {args.name or args.ckpt}')
    print(f'  Dataset : {os.path.basename(args.data_dir)}')
    print(f'  Material: {material}  |  n={len(val_ds)}  |  device={device}')
    print(f'{"="*60}')

    metrics = evaluate(model, val_ds, device)

    print(f'  mIoU          : {metrics["mIoU"]*100:.2f}%')
    print(f'  Background IoU: {metrics["bg_IoU"]*100:.2f}%')
    print(f'  Object IoU    : {metrics["obj_IoU"]*100:.2f}%')
    print(f'  Mean obj IoU  : {metrics["mean_obj_IoU"]*100:.2f}%')
    print(f'  Detection rate: {metrics["detection_rate"]*100:.1f}%  '
          f'(fraction scenes with obj IoU > 0)')
    print()

    # Machine-readable line
    print(f'RESULT name={args.name!r}  '
          f'material={material}  '
          f'mIoU={metrics["mIoU"]:.6f}  '
          f'obj_IoU={metrics["obj_IoU"]:.6f}  '
          f'detect={metrics["detection_rate"]:.4f}  '
          f'n={metrics["n_samples"]}')


if __name__ == '__main__':
    main()
