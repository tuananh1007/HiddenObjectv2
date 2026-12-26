"""
Cross-Species Transfer Evaluation

Loads a trained SyntheticModel checkpoint and evaluates zero-shot on an
arbitrary dataset (e.g., synthetic orange or pear), reporting:
  - Val mIoU (overall)
  - Per-class IoU: background (class 0) and fruit (class 1)
  - Fraction of scenes where fruit IoU > 0 (detection rate)

This is the zero-shot setting: the model was trained on apples and has never
seen orange/pear thermal sequences.

Usage:
    python tools/eval_cross_species.py \\
        --ckpt logs/cross_species_baseline/ckpt/best.pth \\
        --data-dir datasets/HiddenFruits_Orange_HeatPulse \\
        --split test \\
        --name "Baseline on Orange"

    python tools/eval_cross_species.py \\
        --ckpt logs/cross_species_contrast/ckpt/best.pth \\
        --data-dir datasets/HiddenFruits_Orange_HeatPulse \\
        --split test \\
        --name "Contrastive on Orange"
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_HERE  = os.path.dirname(os.path.abspath(__file__))
_ROOT  = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from dataloader.thermal_sequence_dataset import (
    ThermalSequenceDataset, ThermalSequenceValPre,
)
from tools.inspect_checkpoint import load_model_for_eval


def compute_miou_per_class(preds, labels, num_classes=2):
    """Returns (overall_miou, per_class_iou_list, detection_rate)."""
    mask = labels != 255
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
def evaluate(model, val_dataset, device, verbose=False):
    model.eval()
    all_preds  = []
    all_labels = []
    fruit_ious = []

    for i, sample in enumerate(val_dataset):
        rgb   = sample['data'].unsqueeze(0).to(device)
        therm = sample['thermal_seq'].unsqueeze(0).to(device)
        times = sample['times'].unsqueeze(0).to(device)
        lbl   = sample['label'].numpy()
        lH, lW = lbl.shape
        if (lbl == 255).all():
            # Nothing to score: such an image would otherwise count as not detected
            print(f'  {sample["fn"]}: no labelled pixel, left out')
            continue

        with torch.backends.cudnn.flags(benchmark=False):
            seg_out = model(rgb, therm, times=times)
        if seg_out.shape[-2:] != (lH, lW):
            seg_out = F.interpolate(seg_out, size=(lH, lW),
                                    mode='bilinear', align_corners=False)
        pred = torch.argmax(seg_out, dim=1).squeeze(0).cpu().numpy()

        all_preds.append(pred.ravel())
        all_labels.append(lbl.ravel())

        # Per-sample fruit IoU
        tp = np.sum((pred == 1) & (lbl == 1))
        fn = np.sum((pred != 1) & (lbl == 1))
        fp = np.sum((pred == 1) & (lbl != 1) & (lbl != 255))
        denom = tp + fn + fp
        fruit_ious.append(tp / denom if denom > 0 else float('nan'))

    if not all_preds:
        raise ValueError('No image of this split has a labelled pixel.')
    preds  = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    miou, per_cls = compute_miou_per_class(preds, labels, num_classes=2)
    detect_rate = float(np.nanmean(np.array(fruit_ious) > 0))
    mean_fruit_iou = float(np.nanmean(fruit_ious))

    return {
        'mIoU':           miou,
        'bg_IoU':         per_cls[0],
        'fruit_IoU':      per_cls[1],
        'mean_fruit_IoU': mean_fruit_iou,
        'detection_rate': detect_rate,
    }


def main():
    parser = argparse.ArgumentParser(description='Cross-species zero-shot eval')
    parser.add_argument('--ckpt',     required=True, help='Model checkpoint .pth')
    parser.add_argument('--data-dir', required=True, help='Target species dataset root')
    parser.add_argument('--split',    default='test', choices=['train', 'test'])
    parser.add_argument('--name',     default='',     help='Label for output')
    parser.add_argument('--num-frames', type=int, default=4)
    parser.add_argument('--img-h',      type=int, default=120)
    parser.add_argument('--img-w',      type=int, default=160)
    parser.add_argument('--backbone',   default='stub',
                        choices=['stub', 'vmamba_tiny', 'vmamba_small'])
    args = parser.parse_args()

    if not os.path.isabs(args.data_dir):
        args.data_dir = os.path.join(_ROOT, args.data_dir)
    if not os.path.isabs(args.ckpt):
        args.ckpt = os.path.join(_ROOT, args.ckpt)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model
    model, cfg = load_model_for_eval(
        args.ckpt, device, passes_times=True, num_classes=2, backbone_type=args.backbone,
        num_frames=args.num_frames, img_size=(args.img_h, args.img_w))

    # Dataset
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    split_file = 'test.txt' if args.split == 'test' else 'train.txt'
    setting = {
        'rgb_root':      os.path.join(args.data_dir, 'RGB'),
        'rgb_format':    '.png',
        'thermal_root':  os.path.join(args.data_dir, 'Thermal'),
        'thermal_format': '.npy',
        'gt_root':       os.path.join(args.data_dir, 'Label'),
        'gt_format':     '.png',
        'transform_gt':  False,
        'count_root':    os.path.join(args.data_dir, 'Counts'),
        'train_source':  os.path.join(args.data_dir, 'train.txt'),
        'eval_source':   os.path.join(args.data_dir, split_file),
        'class_names':   ['background', 'fruit'],
    }
    val_pre = ThermalSequenceValPre(mean=mean, std=std)
    val_ds  = ThermalSequenceDataset(setting, 'val', val_pre, args.num_frames,
                                 frame_interval=cfg['thermal_dt'])

    # Read species tag
    species_file = os.path.join(args.data_dir, 'species.txt')
    species = open(species_file).read().strip() if os.path.exists(species_file) else '?'

    print(f'\n{"="*60}')
    print(f'  {args.name or args.ckpt}')
    print(f'  Dataset: {os.path.basename(args.data_dir)}  (species={species}, n={len(val_ds)})')
    print(f'{"="*60}')

    metrics = evaluate(model, val_ds, device)

    print(f'  mIoU:           {metrics["mIoU"]*100:.2f}%')
    print(f'  Background IoU: {metrics["bg_IoU"]*100:.2f}%')
    print(f'  Fruit IoU:      {metrics["fruit_IoU"]*100:.2f}%')
    print(f'  Mean fruit IoU: {metrics["mean_fruit_IoU"]*100:.2f}%')
    print(f'  Detection rate: {metrics["detection_rate"]*100:.1f}%  '
          f'(fraction scenes with fruit IoU > 0)')
    print()

    # Machine-readable output for the report script
    print(f'RESULT name={args.name!r}  '
          f'species={species}  '
          f'mIoU={metrics["mIoU"]:.6f}  '
          f'fruit_IoU={metrics["fruit_IoU"]:.6f}  '
          f'detect={metrics["detection_rate"]:.4f}')


if __name__ == '__main__':
    main()
