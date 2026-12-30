"""
Rescale Thermal Contrast — Create Low-Contrast Variant of Real Dataset

Compresses thermal deviation from ambient by a scaling factor α:

    T_new(x,y,t) = T_amb + α × (T_old(x,y,t) − T_amb) + ε

where T_amb = 10th-percentile of the last frame (the default estimate of
the data loader), α ∈ (0, 1), and ε ~ N(0, noise_std²).

This is physically equivalent to applying a weaker heat pulse:
  - Spatial patterns preserved (real fruit shapes + foliage)
  - Temporal dynamics preserved (relative cooling rates same)
  - Only amplitude reduced

The cooling-rate gap scales linearly with α:
  Original gap ≈ 6.3°C  →  α=0.2 gives gap ≈ 1.26°C
                         →  α=0.1 gives gap ≈ 0.63°C

Output: new dataset directory with rescaled Thermal/*.npy, and
symlinks for those of RGB/, Label/, Counts/, Times/, train.txt, val.txt and
test.txt that the source has. The frame times stay valid because no frame is added
or removed. Truth/ is not carried over: the ambient temperature used here is an
estimate and noise is added, so the stored parameters no longer describe the
new frames exactly.

Usage (from Code/HiddenObjectv2/):
    python tools/rescale_thermal_contrast.py \\
        --src datasets/KFuji_HiddenFruits \\
        --dst datasets/KFuji_HiddenFruits_LowContrast \\
        --scale 0.2 --noise-std 0.10 --seed 42
"""

import os
import argparse
import numpy as np


def rescale_thermal(src_dir, dst_dir, scale, noise_std, seed):
    """Rescale all thermal .npy files and symlink everything else."""
    rng = np.random.default_rng(seed)

    # Create output directories
    dst_thermal = os.path.join(dst_dir, 'Thermal')
    os.makedirs(dst_thermal, exist_ok=True)

    # Symlink the non-thermal directories and split files the source has. lexists also
    # finds a dangling link of an earlier run
    missing = []
    for item in ['RGB', 'Label', 'Counts', 'Times', 'train.txt', 'val.txt', 'test.txt']:
        src_path = os.path.join(os.path.abspath(src_dir), item)
        dst_path = os.path.join(dst_dir, item)
        if os.path.lexists(dst_path):
            os.remove(dst_path)
        if os.path.exists(src_path):
            os.symlink(src_path, dst_path)
        else:
            missing.append(item)
    if missing:
        print(f'  Not in the source, so not linked: {", ".join(missing)}')

    # Symlink any split directories, after removing the links of an earlier run: the source
    # may no longer have those folders
    for item in os.listdir(dst_dir):
        if item.startswith('splits_') and os.path.islink(os.path.join(dst_dir, item)):
            os.remove(os.path.join(dst_dir, item))
    for item in os.listdir(src_dir):
        if item.startswith('splits_'):
            src_path = os.path.join(os.path.abspath(src_dir), item)
            dst_path = os.path.join(dst_dir, item)
            if os.path.exists(dst_path):      # a real folder, not a link of this tool
                continue
            os.symlink(src_path, dst_path)

    # Process thermal files
    therm_files = sorted([f for f in os.listdir(os.path.join(src_dir, 'Thermal'))
                          if f.endswith('.npy')])
    n_total = len(therm_files)

    stats_gaps_before = []
    stats_gaps_after = []

    for i, fname in enumerate(therm_files):
        src_path = os.path.join(src_dir, 'Thermal', fname)
        thermal = np.load(src_path)  # [T, H, W] float32

        # Estimate ambient: 10th percentile of last frame
        T_amb = float(np.percentile(thermal[-1], 10))

        # Rescale deviation from ambient
        thermal_new = T_amb + scale * (thermal - T_amb)

        # Add sensor noise
        if noise_std > 0:
            noise = rng.normal(0, noise_std, thermal_new.shape).astype(np.float32)
            thermal_new = thermal_new + noise

        thermal_new = thermal_new.astype(np.float32)

        # Save
        np.save(os.path.join(dst_thermal, fname), thermal_new)

        # Stats: load label to compute gap
        label_path = os.path.join(src_dir, 'Label', fname.replace('.npy', '.png'))
        if os.path.exists(label_path):
            from PIL import Image
            label = np.array(Image.open(label_path).convert('L'))
            fg = label > 0
            if fg.any():
                cooling_old = thermal[0] - thermal[-1]
                cooling_new = thermal_new[0] - thermal_new[-1]
                stats_gaps_before.append(cooling_old[fg].mean() - cooling_old[~fg].mean())
                stats_gaps_after.append(cooling_new[fg].mean() - cooling_new[~fg].mean())

        if (i + 1) % 100 == 0 or (i + 1) == n_total:
            print(f'  [{i+1}/{n_total}] processed')

    # Summary
    if stats_gaps_before:
        gap_before = np.mean(stats_gaps_before)
        gap_after = np.mean(stats_gaps_after)
        print(f'\nCooling-rate gap (fruit − bg):')
        print(f'  Before rescaling: {gap_before:.3f} °C')
        print(f'  After rescaling:  {gap_after:.3f} °C  (×{scale})')
        print(f'  Noise added:      {noise_std:.3f} °C')


def main():
    parser = argparse.ArgumentParser(
        description='Create low-contrast variant of a thermal dataset')
    parser.add_argument('--src', required=True,
                        help='Source dataset root (e.g., datasets/KFuji_HiddenFruits)')
    parser.add_argument('--dst', required=True,
                        help='Output dataset root')
    parser.add_argument('--scale', type=float, default=0.2,
                        help='Deviation scaling factor α ∈ (0, 1). '
                             'Default 0.2 reduces 6.3°C gap to ~1.26°C.')
    parser.add_argument('--noise-std', type=float, default=0.10,
                        help='Additional Gaussian sensor noise (°C). Default 0.10.')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    print(f'Source:     {args.src}')
    print(f'Output:     {args.dst}')
    print(f'Scale (α):  {args.scale}')
    print(f'Noise std:  {args.noise_std} °C')
    print(f'Seed:       {args.seed}')
    print()

    rescale_thermal(args.src, args.dst, args.scale, args.noise_std, args.seed)
    print(f'\nDone. Dataset saved to {args.dst}/')


if __name__ == '__main__':
    main()
