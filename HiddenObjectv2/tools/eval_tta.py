"""
Standalone evaluation with configurable multi-scale TTA.

Loads any trained checkpoint and evaluates mIoU with different TTA settings,
making it easy to compare single-scale flip-only TTA vs multi-scale TTA without
re-training.

The model runs with its count-guided gate, as it was trained. Earlier versions of this
tool used a private copy of the model without the gate, so for a checkpoint whose gate
scalar is not zero (see tools/inspect_checkpoint.py) the scores differ slightly from theirs.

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

Which split --sweep uses. With a validation list (--val-file, or <data-dir>/val.txt if it
exists) the table is computed on it, the setting with the highest mIoU is chosen (the first
one of equals) and the test split is scored once with that setting. Without one, or with
--val-file none, the table is computed on the test split and a warning says so. Without
--sweep nothing is chosen, and the test split is scored with the setting given.
"""

import os
import sys
import argparse
import time

import torch
import torch.nn.functional as F
import numpy as np

# ---------------------------------------------------------------------------
# Path setup (same as train_synthetic.py)
# ---------------------------------------------------------------------------
_HERE  = os.path.dirname(os.path.abspath(__file__))
_ROOT  = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from dataloader.thermal_sequence_dataset import (
    ThermalSequenceDataset, ThermalSequenceValPre,
)
from tools.inspect_checkpoint import load_model_for_eval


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
        times = sample['times'].unsqueeze(0).to(device)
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

            seg = model(rgb_s, therm_s, times=times)
            if seg.shape[-2:] != (lH, lW):
                seg = F.interpolate(seg, size=(lH, lW), mode='bilinear', align_corners=False)
            logit_sum = seg if logit_sum is None else logit_sum + seg

            if tta:
                seg_f = model(torch.flip(rgb_s, [-1]), torch.flip(therm_s, [-1]), times=times)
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
                        choices=['stub', 'vmamba_tiny', 'vmamba_small'])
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
    parser.add_argument('--val-file',    default=None,
                        help='Validation split file on which --sweep chooses the setting that is '
                             'then scored on the test split (default: <data-dir>/val.txt if it '
                             'exists). "none": sweep on the test split')
    args = parser.parse_args()

    # Resolve relative paths
    if not os.path.isabs(args.data_dir):
        args.data_dir = os.path.join(_ROOT, args.data_dir)
    if not os.path.isabs(args.checkpoint):
        args.checkpoint = os.path.join(_ROOT, args.checkpoint)
    if args.val_file is not None and args.val_file != 'none':
        if not args.sweep:
            parser.error('--val-file is only used with --sweep: without it no setting is chosen')
        if not os.path.isabs(args.val_file):
            args.val_file = os.path.join(_ROOT, args.val_file)
        if not os.path.isfile(args.val_file):
            parser.error(f'--val-file {args.val_file} does not exist')
    elif args.val_file is None and args.sweep:
        default_val = os.path.join(args.data_dir, 'val.txt')
        args.val_file = default_val if os.path.isfile(default_val) else 'none'
    use_val = args.sweep and args.val_file != 'none'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # Model
    print(f'Loading model ({args.backbone}) from {args.checkpoint} ...')
    model, cfg = load_model_for_eval(
        args.checkpoint, device, passes_times=True, num_classes=2, backbone_type=args.backbone,
        num_frames=args.num_frames, img_size=(args.img_h, args.img_w))
    print('Checkpoint loaded.')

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

    def split_dataset(split_file):
        return ThermalSequenceDataset(
            setting={**setting, 'eval_source': split_file}, split_name='val',
            preprocess=pre, num_frames=args.num_frames, frame_interval=cfg['thermal_dt'],
        )

    test_ds = split_dataset(setting['eval_source'])
    if use_val:
        sweep_ds = split_dataset(args.val_file)
        if len(sweep_ds) == 0:
            sys.exit(f'ERROR: the validation list {args.val_file} is empty')
        shared = sorted(set(sweep_ds.file_names) & set(test_ds.file_names))
        if shared:
            sys.exit(f'ERROR: {len(shared)} sample(s) of the validation list {args.val_file} are '
                     f'also in {setting["eval_source"]}, e.g. {", ".join(shared[:3])}. Give another '
                     f'list with --val-file, or --val-file none to sweep on the test split.')
        print(f'Validation samples: {len(sweep_ds)} ({args.val_file})')
        print(f'Test samples: {len(test_ds)}\n')
    else:
        sweep_ds = test_ds
        print(f'Val samples: {len(test_ds)}\n')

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
        if use_val:
            print('Sweep on the validation split:')
        print(f'{"Config":<40}  {"mIoU":>7}  {"Passes":>7}  {"Time":>7}')
        print('-' * 70)
        best = None      # (mIoU, name, flip, scales)
        for name, use_tta, scales in configs:
            n_passes = len(scales) * (2 if use_tta else 1)
            t0 = time.perf_counter()
            miou = evaluate(model, sweep_ds, device, tta=use_tta, tta_scales=scales)
            elapsed = time.perf_counter() - t0
            print(f'{name:<40}  {miou*100:>6.2f}%  {n_passes:>7d}  {elapsed:>5.1f}s')
            if best is None or miou > best[0]:
                best = (miou, name, use_tta, scales)
        if use_val:
            val_miou, name, use_tta, scales = best
            test_miou = evaluate(model, test_ds, device, tta=use_tta, tta_scales=scales)
            print(f'\nChosen on the validation split: {name}  (validation mIoU = {val_miou*100:.2f}%)')
            print(f'Test mIoU with this setting = {test_miou*100:.2f}%')
        else:
            print('WARNING: this table is computed on the test split, so the score of a setting '
                  'chosen from it is biased upwards. Choose it on a validation list (--val-file).')
    else:
        # ---------------------------------------------------------------
        # Single evaluation
        # ---------------------------------------------------------------
        tta_scales = [float(s.strip()) for s in args.tta_scales.split(',')]
        n_passes   = len(tta_scales) * (2 if args.tta else 1)
        print(f'TTA: {"on" if args.tta else "off"}  '
              f'scales={tta_scales}  passes/sample={n_passes}')
        t0   = time.perf_counter()
        miou = evaluate(model, test_ds, device, tta=args.tta, tta_scales=tta_scales)
        elapsed = time.perf_counter() - t0
        print(f'\nmIoU = {miou*100:.2f}%  ({elapsed:.1f}s total)')


if __name__ == '__main__':
    main()
