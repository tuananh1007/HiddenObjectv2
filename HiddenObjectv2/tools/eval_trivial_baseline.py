"""
Trivial Baseline Evaluation — thresholds without any learning

A dataset that one threshold on the thermal data solves cannot support a claim about
learned physics. This tool measures how far single thresholds get.

Baselines computed by default:
  1. All-background: predict class 0 for every pixel
  2. Single-frame threshold: T_frame0 > τ  (warm = fruit)
  3. Cooling-rate threshold: (T_frame0 - T_last) > τ  (fast-cooling = fruit)

For baselines 2 & 3, the threshold τ is swept on the evaluated split itself (i.e.,
oracle threshold), making the baseline as strong as possible: it is the ceiling of
what one global threshold on that signal can reach.

With --extended, the sweep also covers signals that need no labels:
  - first, last and mean frame, each minus its image median (removes the scene's
    overall temperature)
  - the same three after a Gaussian blur of the frame (--blur-sigma pixels; removes
    sensor noise)
  - |T_frame0 - T_last|, so that warming and cooling both count
Either side of the threshold may be the object ("> τ" or "<= τ"), since a hidden
object can be colder than its surroundings. Two scores are reported per signal: with
the side and threshold chosen on the evaluated split (oracle, upper bound), and with
both chosen on the training labels (--train-file). The second is a fair competitor
for a trained model.

Reports: mIoU, IoU_bg, IoU_fruit for each baseline, pooled over pixels. Pixels
labelled 255 are ignored; every other non-zero label counts as fruit. Pixels are
binned between the candidate thresholds, so memory use does not grow with the
number of images, and the counts at each threshold are exact.

Usage (from Code/HiddenObjectv2/):
    conda run -n hiddenfruit python tools/eval_trivial_baseline.py \
        --data-dir datasets/KFuji_HiddenFruits \
        --split test

    # All signals, with the threshold also chosen on the training split
    conda run -n hiddenfruit python tools/eval_trivial_baseline.py \
        --data-dir datasets/HiddenFruits_HeatPulse --extended
"""

import os
import sys
import json
import argparse
import numpy as np
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

from tools.metrics import IGNORE_LABEL, confusion_matrix, metrics_from_confusion

# Signals of baselines 2 and 3, always computed
FRAME0, COOLING = 'T0', 'T0 - Tlast'


def load_sample(data_dir, name):
    """Load a sample: (thermal [T, H, W] float32, label [H, W] with 0, 1 or 255)."""
    therm_path = os.path.join(data_dir, 'Thermal', f'{name}.npy')
    thermal = np.load(therm_path).astype(np.float32)
    if not np.isfinite(thermal).all():
        raise ValueError(f'{therm_path} holds values that are not finite')

    label_path = os.path.join(data_dir, 'Label', f'{name}.png')
    raw = np.array(Image.open(label_path).convert('L'), dtype=np.int32)
    if raw.shape != thermal.shape[1:]:
        raise ValueError(f'{name}: label {raw.shape} and thermal frames {thermal.shape[1:]} '
                         'differ in size')
    label = np.where(raw == IGNORE_LABEL, IGNORE_LABEL, (raw > 0).astype(np.int32))
    return thermal, label


def compute_signals(thermal, extended=False, blur_sigma=2.0):
    """{signal name: [H, W] array}, computed from the frames only."""
    first, last = thermal[0], thermal[-1]
    signals = {FRAME0: first, COOLING: first - last}
    if extended:
        from scipy.ndimage import gaussian_filter
        signals['|T0 - Tlast|'] = np.abs(first - last)
        frames = {'T0': first, 'Tlast': last, 'Tmean': thermal.mean(axis=0)}
        for key, frame in frames.items():
            signals[f'{key} - median'] = frame - np.median(frame)
        for key, frame in frames.items():
            smooth = gaussian_filter(frame, blur_sigma)
            signals[f'blur({key}) - median'] = smooth - np.median(smooth)
    return signals


class ThresholdSweep:
    """Pixel counts of one signal between equally spaced thresholds, per class."""

    def __init__(self, low, high, n_steps):
        self.thresholds = np.linspace(low, high, n_steps)
        self.pos = np.zeros(n_steps + 1, dtype=np.int64)   # object pixels per bin
        self.neg = np.zeros(n_steps + 1, dtype=np.int64)   # background pixels per bin

    def add(self, signal, label):
        # Bin i holds the pixels that exceed exactly the first i thresholds
        bins = np.searchsorted(self.thresholds, signal.ravel().astype(np.float64), side='left')
        flat = label.ravel()
        n = len(self.pos)
        self.pos += np.bincount(bins[flat == 1], minlength=n)
        self.neg += np.bincount(bins[flat == 0], minlength=n)

    def best(self, both_sides=False, select_by='miou'):
        """
        The rule with the highest mIoU or object IoU on the pixels added.

        Returns dict(side, tau, cm); side '>' means signal > tau is the object,
        '<=' the opposite, which is tried only if both_sides is set.
        """
        n_pos, n_neg = self.pos.sum(), self.neg.sum()
        # Pixels above threshold j are those of all bins after j
        above_pos = n_pos - np.cumsum(self.pos)[:-1]
        above_neg = n_neg - np.cumsum(self.neg)[:-1]
        best, best_score = None, -1.0
        for side in ('>', '<=') if both_sides else ('>',):
            tp, fp = (above_pos, above_neg) if side == '>' else (n_pos - above_pos, n_neg - above_neg)
            iou_fr = tp / (n_pos + fp)
            with np.errstate(invalid='ignore'):     # 0/0 only without any background pixel
                iou_bg = (n_neg - fp) / (n_neg + n_pos - tp)
            score = (iou_bg + iou_fr) / 2.0 if select_by == 'miou' else iou_fr
            j = int(np.nanargmax(score))
            if score[j] > best_score:
                best_score = score[j]
                cm = np.array([[n_neg - fp[j], fp[j]], [n_pos - tp[j], tp[j]]], dtype=np.int64)
                best = {'side': side, 'tau': float(self.thresholds[j]), 'cm': cm}
        return best


def sweep_split(data_dir, names, n_steps, extended=False, blur_sigma=2.0, fixed_rules=None,
                progress=False):
    """
    Read a split twice: once for the range of each signal, once to count pixels.

    fixed_rules {signal: {'side', 'tau'}} are applied as they are during the second
    pass.

    Returns ({signal: ThresholdSweep}, {signal: confusion matrix of its fixed rule},
             stats) with stats = pixel counts per class and mean signals per class.
    """
    low, high, sums = {}, {}, {}
    n_pixels = np.zeros(2, dtype=np.int64)
    n_ignored = 0
    for i, name in enumerate(names):
        thermal, label = load_sample(data_dir, name)
        masks = [label == 0, label == 1]
        keep = label != IGNORE_LABEL
        n_pixels += [m.sum() for m in masks]
        n_ignored += int((~keep).sum())
        for key, sig in compute_signals(thermal, extended, blur_sigma).items():
            if keep.any():
                low[key]  = min(low.get(key, np.inf), float(sig[keep].min()))
                high[key] = max(high.get(key, -np.inf), float(sig[keep].max()))
            sums[key] = sums.get(key, 0) + np.array([sig[m].sum(dtype=np.float64) for m in masks])
        if progress and (i + 1) % 50 == 0:
            print(f'  Loaded {i + 1}/{len(names)} samples...')
    if n_pixels[1] == 0:
        raise ValueError(f'none of the {len(names)} samples has a labelled object pixel, so no '
                         'threshold can be scored')

    sweeps = {key: ThresholdSweep(low[key], high[key], n_steps) for key in low}
    fixed = {key: np.zeros((2, 2), dtype=np.int64) for key in fixed_rules or {}}
    for name in names:
        thermal, label = load_sample(data_dir, name)
        for key, sig in compute_signals(thermal, extended, blur_sigma).items():
            sweeps[key].add(sig, label)
            if key in fixed:
                rule = fixed_rules[key]
                above = sig.astype(np.float64) > rule['tau']
                fixed[key] += confusion_matrix(above if rule['side'] == '>' else ~above, label)
    with np.errstate(invalid='ignore'):
        means = {key: s / n_pixels for key, s in sums.items()}
    return sweeps, fixed, {'n_pixels': n_pixels, 'n_ignored': n_ignored, 'means': means}


def read_names(path):
    with open(path) as f:
        names = [line.strip() for line in f if line.strip()]
    if not names:
        raise ValueError(f'{path} lists no samples')
    return names


def print_extended(rows, split):
    """Table of all signals: threshold tuned on the evaluated split and on train."""
    rule = lambda r: f'{r["side"]:>2} {r["tau"]:.3f}'
    print('=' * 100)
    print('ALL SIGNALS (either side of the threshold may be the object)')
    print('=' * 100)
    print(f'{"":<24}|{f"threshold chosen on {split} (oracle)":^36}|{"threshold chosen on train labels":^36}')
    cols = f'{"rule":>14} {"IoU_fr":>9} {"mIoU":>9}  '
    print(f'{"Signal":<24}|{cols} |{cols}')
    print('-' * 100)
    for key, row in rows.items():
        cells = [f'{rule(row[k]):>14} {row[k]["object_iou"]*100:>8.2f}% {row[k]["miou"]*100:>8.2f}%  '
                 for k in ('oracle', 'train')]
        print(f'{key:<24}|{cells[0]} |{cells[1]}')
    print('-' * 100)
    for k, text in (('oracle', f'chosen on {split}'), ('train', 'chosen on train')):
        key = max(rows, key=lambda s: rows[s][k]['object_iou'])
        print(f'Best object IoU, threshold {text}: {rows[key][k]["object_iou"]*100:.2f}%  '
              f'(mIoU {rows[key][k]["miou"]*100:.2f}%)  signal: {key}')
    print('Note: naming the best row picks the signal on the evaluated split in both cases.')
    print()


def main():
    parser = argparse.ArgumentParser(
        description='Trivial baseline evaluation on thermal sequences')
    parser.add_argument('--data-dir', required=True,
                        help='Dataset root (e.g., datasets/KFuji_HiddenFruits)')
    parser.add_argument('--split', default='test', choices=['train', 'test'],
                        help='Which split to evaluate on (default: test)')
    parser.add_argument('--n-steps', type=int, default=500,
                        help='Number of threshold steps for sweep (default: 500)')
    parser.add_argument('--test-file', default=None,
                        help='Override split file (default: <data-dir>/<split>.txt)')
    parser.add_argument('--extended', action='store_true',
                        help='Also evaluate the label-free signals, and thresholds chosen on '
                             'the training split')
    parser.add_argument('--train-file', default=None,
                        help='With --extended: samples whose labels choose the threshold '
                             '(default: <data-dir>/train.txt)')
    parser.add_argument('--blur-sigma', type=float, default=2.0,
                        help='With --extended: sigma of the Gaussian blur in pixels (default: 2)')
    parser.add_argument('--select-by', default='miou', choices=['miou', 'object_iou'],
                        help='Score that chooses the thresholds (default: miou)')
    parser.add_argument('--out-json', default=None, help='Also write the results to this file')
    args = parser.parse_args()
    if args.n_steps < 2:
        parser.error('--n-steps must be at least 2')
    if args.train_file and not args.extended:
        parser.error('--train-file is used only with --extended')

    # Load split file
    split_file = args.test_file or os.path.join(args.data_dir, f'{args.split}.txt')
    names = read_names(split_file)
    print(f'Dataset: {args.data_dir}')
    print(f'Split: {args.split} ({len(names)} samples)')
    print()

    # Thresholds from the training labels, before the evaluated split is read
    train_rules = None
    if args.extended:
        train_file = args.train_file or os.path.join(args.data_dir, 'train.txt')
        train_names = read_names(train_file)
        overlap = len(set(names) & set(train_names))
        if overlap:
            print(f'WARNING: {overlap} of the {len(names)} evaluated samples are also in '
                  f'{train_file}; the "chosen on train" scores are not independent. '
                  f'Use --train-file for folds.\n')
        sweeps, _, _ = sweep_split(args.data_dir, train_names, args.n_steps, True, args.blur_sigma)
        train_rules = {key: sw.best(True, args.select_by) for key, sw in sweeps.items()}

    sweeps, fixed, stats = sweep_split(args.data_dir, names, args.n_steps, args.extended,
                                       args.blur_sigma, train_rules, progress=True)
    n_bg, n_fr = (int(n) for n in stats['n_pixels'])

    print(f'  Total pixels: {n_bg + n_fr:,}')
    if stats['n_ignored']:
        print(f'  Ignored pixels (label {IGNORE_LABEL}): {stats["n_ignored"]:,}')
    print(f'  Foreground coverage: {n_fr / (n_bg + n_fr) * 100:.2f}%')
    print()

    # Thermal statistics
    print('Thermal statistics:')
    for title, key in (('Frame 0', FRAME0), ('Cooling', COOLING)):
        bg, fr = stats['means'][key]
        print(f'  {title} — fruit mean: {fr:.2f} C, bg mean: {bg:.2f} C, gap: {fr - bg:.2f} C')
    print()

    def score(cm):
        m = metrics_from_confusion(cm)
        return m['miou'], m['iou_per_class']

    # ── Baseline 1: All-background ──
    miou_bg, ious_bg = score([[n_bg, 0], [n_fr, 0]])
    print('=' * 65)
    print('Baseline 1: All-background (predict class 0 everywhere)')
    print(f'  mIoU:      {miou_bg * 100:.2f}%')
    print(f'  IoU_bg:    {ious_bg[0] * 100:.2f}%')
    print(f'  IoU_fruit: {ious_bg[1] * 100:.2f}%')
    print()

    # ── Baseline 2: Single-frame threshold ──
    print('Sweeping single-frame threshold (T_frame0 > tau)...')
    best_sf = sweeps[FRAME0].best(select_by=args.select_by)
    tau_sf, (miou_sf, ious_sf) = best_sf['tau'], score(best_sf['cm'])
    print('=' * 65)
    print(f'Baseline 2: Single-frame threshold (T_frame0 > {tau_sf:.3f} C)')
    print(f'  mIoU:      {miou_sf * 100:.2f}%')
    print(f'  IoU_bg:    {ious_sf[0] * 100:.2f}%')
    print(f'  IoU_fruit: {ious_sf[1] * 100:.2f}%')
    print()

    # ── Baseline 3: Cooling-rate threshold ──
    print('Sweeping cooling-rate threshold (T_frame0 - T_last > tau)...')
    best_cr = sweeps[COOLING].best(select_by=args.select_by)
    tau_cr, (miou_cr, ious_cr) = best_cr['tau'], score(best_cr['cm'])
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

    rows = {}
    if args.extended:
        for key, sweep in sweeps.items():
            rows[key] = {}
            oracle = sweep.best(True, args.select_by)
            for how, rule, cm in (('oracle', oracle, oracle['cm']),
                                  ('train', train_rules[key], fixed[key])):
                rows[key][how] = {'side': rule['side'], 'tau': rule['tau'],
                                  **metrics_from_confusion(cm)}
        print()
        print_extended(rows, args.split)

    if args.out_json:
        report = {
            'data_dir': args.data_dir, 'split_file': split_file, 'n_samples': len(names),
            'foreground_fraction': n_fr / (n_bg + n_fr), 'select_by': args.select_by,
            'baselines': {
                'all_background': {'miou': miou_bg, 'object_iou': ious_bg[1]},
                'single_frame': {'tau': tau_sf, 'miou': miou_sf, 'object_iou': ious_sf[1]},
                'cooling_rate': {'tau': tau_cr, 'miou': miou_cr, 'object_iou': ious_cr[1]},
            },
            'signals': rows,
        }
        out_dir = os.path.dirname(os.path.abspath(args.out_json))
        os.makedirs(out_dir, exist_ok=True)
        with open(args.out_json, 'w') as f:
            json.dump(report, f, indent=2)
        print(f'Saved: {args.out_json}')


if __name__ == '__main__':
    main()
