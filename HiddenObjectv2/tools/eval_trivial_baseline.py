"""
Trivial Baseline Evaluation — Cooling-Rate Threshold

Demonstrates that a zero-parameter baseline (single threshold on thermal
cooling rate) achieves ~99.25% mIoU on KFuji, proving benchmark saturation.

Baselines computed:
  1. All-background: predict class 0 for every pixel
  2. Single-frame threshold: T_frame0 > τ  (warm = fruit)
  3. Cooling-rate threshold: (T_frame0 - T_frame3) > τ  (fast-cooling = fruit)

For baselines 2 & 3, the optimal threshold τ is swept on the TEST set itself
(i.e., oracle threshold), making the baseline as strong as possible.  This is
intentional: even with oracle access, the trivial method establishes a ceiling
for what thermal signal alone can achieve without any learned parameters.

Reports: mIoU, IoU_bg, IoU_fruit for each baseline.

Usage (from Code/HiddenObjectv2/):
    conda run -n hiddenfruit python tools/eval_trivial_baseline.py \
        --data-dir datasets/KFuji_HiddenFruits \
        --split test

    # Specific GT variant:
    conda run -n hiddenfruit python tools/eval_trivial_baseline.py \
        --data-dir datasets/KFuji_HiddenFruits_BBox \
        --split test
"""

import os
import argparse
import numpy as np
from PIL import Image


def load_sample(data_dir, name):
    """Load thermal frames 0 & last + binary label for a single sample."""
    therm_path = os.path.join(data_dir, 'Thermal', f'{name}.npy')
    thermal = np.load(therm_path, mmap_mode='r')  # [T, H, W]
    frame0 = thermal[0].copy()
    frame_last = thermal[-1].copy()

    label_path = os.path.join(data_dir, 'Label', f'{name}.png')
    label = np.array(Image.open(label_path).convert('L'), dtype=np.int32)
    label = (label > 0).astype(np.int32)

    return frame0, frame_last, label


def compute_iou_per_class(preds, labels, num_classes=2):
    """Returns (mIoU, [IoU_bg, IoU_fruit])."""
    ious = []
    for c in range(num_classes):
        tp = np.sum((preds == c) & (labels == c))
        fn = np.sum((preds != c) & (labels == c))
        fp = np.sum((preds == c) & (labels != c))
        denom = tp + fn + fp
        ious.append(tp / denom if denom > 0 else float('nan'))
    miou = float(np.nanmean(ious))
    return miou, ious


def eval_all_background(all_labels):
    """Baseline 1: predict background everywhere."""
    preds = np.zeros_like(all_labels)
    return compute_iou_per_class(preds, all_labels)


def eval_threshold(all_signal, all_labels, n_steps=500):
    """
    Sweep threshold on `signal > τ` → fruit, find oracle-best mIoU.
    Returns (best_miou, best_ious, best_threshold).

    Uses searchsorted for O(N log N + n_steps log N) instead of
    O(N * n_steps) brute force.
    """
    sig_min = float(np.min(all_signal))
    sig_max = float(np.max(all_signal))
    thresholds = np.linspace(sig_min, sig_max, n_steps)

    n_pos = int(np.sum(all_labels == 1))
    n_neg = int(np.sum(all_labels == 0))

    sig_pos = np.sort(all_signal[all_labels == 1])
    sig_neg = np.sort(all_signal[all_labels == 0])

    best_miou = -1.0
    best_ious = None
    best_tau = None

    for tau in thresholds:
        # pred=1 where signal > tau
        tp1 = n_pos - int(np.searchsorted(sig_pos, tau, side='right'))
        fp1 = n_neg - int(np.searchsorted(sig_neg, tau, side='right'))
        fn1 = n_pos - tp1
        tp0 = n_neg - fp1
        fp0 = fn1
        fn0 = fp1

        d_bg = tp0 + fp0 + fn0
        d_fr = tp1 + fp1 + fn1
        iou_bg = tp0 / d_bg if d_bg > 0 else float('nan')
        iou_fr = tp1 / d_fr if d_fr > 0 else float('nan')
        miou = (iou_bg + iou_fr) / 2.0

        if miou > best_miou:
            best_miou = miou
            best_ious = [iou_bg, iou_fr]
            best_tau = float(tau)

    return best_miou, best_ious, best_tau


def main():
    parser = argparse.ArgumentParser(
        description='Trivial baseline evaluation on KFuji thermal sequences')
    parser.add_argument('--data-dir', required=True,
                        help='Dataset root (e.g., datasets/KFuji_HiddenFruits)')
    parser.add_argument('--split', default='test', choices=['train', 'test'],
                        help='Which split to evaluate on (default: test)')
    parser.add_argument('--n-steps', type=int, default=500,
                        help='Number of threshold steps for sweep (default: 500)')
    parser.add_argument('--test-file', default=None,
                        help='Override split file (default: <data-dir>/<split>.txt)')
    args = parser.parse_args()

    # Load split file
    split_file = args.test_file or os.path.join(args.data_dir, f'{args.split}.txt')
    with open(split_file) as f:
        names = [line.strip() for line in f if line.strip()]
    print(f'Dataset: {args.data_dir}')
    print(f'Split: {args.split} ({len(names)} samples)')
    print()

    # Load all data
    all_labels = []
    all_frame0 = []
    all_cooling = []

    for i, name in enumerate(names):
        frame0, frame_last, label = load_sample(args.data_dir, name)
        cooling_rate = frame0 - frame_last

        all_labels.append(label.ravel())
        all_frame0.append(frame0.ravel())
        all_cooling.append(cooling_rate.ravel())

        if (i + 1) % 50 == 0:
            print(f'  Loaded {i + 1}/{len(names)} samples...')

    all_labels = np.concatenate(all_labels)
    all_frame0 = np.concatenate(all_frame0)
    all_cooling = np.concatenate(all_cooling)
    n_pixels = len(all_labels)

    print(f'  Total pixels: {n_pixels:,}')
    fg_frac = np.mean(all_labels > 0) * 100
    print(f'  Foreground coverage: {fg_frac:.2f}%')
    print()

    # Thermal statistics
    fruit_mask = all_labels == 1
    bg_mask = all_labels == 0
    print('Thermal statistics:')
    print(f'  Frame 0 — fruit mean: {np.mean(all_frame0[fruit_mask]):.2f} C, '
          f'bg mean: {np.mean(all_frame0[bg_mask]):.2f} C, '
          f'gap: {np.mean(all_frame0[fruit_mask]) - np.mean(all_frame0[bg_mask]):.2f} C')
    print(f'  Cooling — fruit mean: {np.mean(all_cooling[fruit_mask]):.2f} C, '
          f'bg mean: {np.mean(all_cooling[bg_mask]):.2f} C, '
          f'gap: {np.mean(all_cooling[fruit_mask]) - np.mean(all_cooling[bg_mask]):.2f} C')
    print()

    # ── Baseline 1: All-background ──
    miou_bg, ious_bg = eval_all_background(all_labels)
    print('=' * 65)
    print('Baseline 1: All-background (predict class 0 everywhere)')
    print(f'  mIoU:      {miou_bg * 100:.2f}%')
    print(f'  IoU_bg:    {ious_bg[0] * 100:.2f}%')
    print(f'  IoU_fruit: {ious_bg[1] * 100:.2f}%')
    print()

    # ── Baseline 2: Single-frame threshold ──
    print('Sweeping single-frame threshold (T_frame0 > tau)...')
    miou_sf, ious_sf, tau_sf = eval_threshold(all_frame0, all_labels, args.n_steps)
    print('=' * 65)
    print(f'Baseline 2: Single-frame threshold (T_frame0 > {tau_sf:.3f} C)')
    print(f'  mIoU:      {miou_sf * 100:.2f}%')
    print(f'  IoU_bg:    {ious_sf[0] * 100:.2f}%')
    print(f'  IoU_fruit: {ious_sf[1] * 100:.2f}%')
    print()

    # ── Baseline 3: Cooling-rate threshold ──
    print('Sweeping cooling-rate threshold (T_frame0 - T_last > tau)...')
    miou_cr, ious_cr, tau_cr = eval_threshold(all_cooling, all_labels, args.n_steps)
    print('=' * 65)
    print(f'Baseline 3: Cooling-rate threshold (delta_T > {tau_cr:.3f} C)')
    print(f'  mIoU:      {miou_cr * 100:.2f}%')
    print(f'  IoU_bg:    {ious_cr[0] * 100:.2f}%')
    print(f'  IoU_fruit: {ious_cr[1] * 100:.2f}%')
    print()

    # ── Summary table ──
    print('=' * 65)
    print('SUMMARY')
    print('=' * 65)
    print(f'{"Method":<45} {"mIoU":>7} {"IoU_bg":>8} {"IoU_fr":>8} {"Params":>8}')
    print('-' * 65)
    print(f'{"All-background":<45} {miou_bg*100:>6.2f}% {ious_bg[0]*100:>7.2f}% {ious_bg[1]*100:>7.2f}% {"0":>8}')
    print(f'{"Single-frame (T0 > " + f"{tau_sf:.1f}C)":<45} {miou_sf*100:>6.2f}% {ious_sf[0]*100:>7.2f}% {ious_sf[1]*100:>7.2f}% {"1":>8}')
    print(f'{"Cooling-rate (dT > " + f"{tau_cr:.1f}C)":<45} {miou_cr*100:>6.2f}% {ious_cr[0]*100:>7.2f}% {ious_cr[1]*100:>7.2f}% {"1":>8}')
    print('-' * 65)
    print()
    print(f'Note: thresholds are oracle-optimal (swept on {args.split} set).')
    print(f'The cooling-rate baseline has ZERO learnable parameters —')
    print(f'the threshold is the only free choice, and it was given')
    print(f'oracle access to pick the best value.')


if __name__ == '__main__':
    main()
