"""
Prepare Caltech Aerial RGB-Thermal (CART) Dataset (ECCV 2024)
for the HiddenFruits / ThermalSequenceDataset format.

Source:  https://github.com/aerorobotics/caltech-aerial-rgbt-dataset
Paper:   Lee et al., "Caltech Aerial RGB-Thermal Dataset in the Wild", ECCV 2024

The CART dataset provides:
  - labeled_rgbt_pairs/   : paired & co-registered RGB + thermal16 + segmentation masks
  - labeled_thermal_singles/: thermal-only with masks (larger set, no RGB)

This script processes the labeled_rgbt_pairs subset (2282 paired samples).

CART data format (labeled_rgbt_pairs):
  - RGB images:   color/<name>_eo-<fid>.jpg         (960x600, 3ch uint8)
  - Thermal16:    thermal16/<name>_thermal-<fid>.tiff (960x600, uint16, raw radiometric)
  - Thermal8:     thermal8/<name>_thermal-<fid>.jpg   (960x600, uint8, AGC normalized)
  - Masks:        annotations/<name>_mask-<fid>.png   (960x600, grayscale, class indices)
  - Overlays:     thermal_ann_overlay/                 (visualization only)

  The thermal16 images contain raw FLIR Boson 640 sensor counts (uint16).
  These are NOT in a standard temperature unit -- they are raw radiometric
  counts that would need per-flight calibration to convert to Kelvin.
  The repo's autoscale.py normalizes them with percentile-based scaling.
  We store them as raw float32, letting the model handle normalization.

Semantic segmentation classes (12 total, stored as uint8 indices in masks):
  0: unknown        1: background      2: bare ground     3: rocky terrain
  4: structures      5: road            6: shrubs          7: trees
  8: sky             9: water          10: vehicles       11: person

Dataset splits (from repo/splits/rgbt_splits/):
  rgb_train.txt / rgb_val.txt / rgb_test.txt         (1731 / 272 / 279)
  thermal16_train.txt / thermal16_val.txt / thermal16_test.txt

Output format (ThermalSequenceDataset compatible):
  datasets/CART/
    RGB/         <name>.png     3-channel uint8
    Thermal/     <name>.npy     float32 [T, H, W]  (T=1, single frame)
    Label/       <name>.png     uint8 segmentation mask
    Counts/      <name>.txt     number of distinct foreground classes in the scene
    train.txt
    test.txt     (val + test merged)
    species.txt
    mode.txt
    classes.txt

Note: CART provides single-frame thermal (not temporal sequences).
We store as [1, H, W] .npy arrays, compatible with ThermalSequenceDataset.

Usage:
    conda run -n hiddenfruit python tools/prepare_cart.py \\
        --cart-root datasets/CART_raw \\
        --out-root datasets \\
        --height 120 --width 160
"""

import os
import sys
import argparse
import numpy as np
from PIL import Image
import tifffile

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

# CART semantic class mapping (from class_color_mapping.csv)
CART_CLASSES = {
    0:  'unknown',
    1:  'background',
    2:  'bare_ground',
    3:  'rocky_terrain',
    4:  'structures',
    5:  'road',
    6:  'shrubs',
    7:  'trees',
    8:  'sky',
    9:  'water',
    10: 'vehicles',
    11: 'person',
}

# Classes considered "ignore" for counting
IGNORE_CLASSES = {0, 1}  # unknown, background


def parse_args():
    p = argparse.ArgumentParser(description='Prepare CART dataset')
    p.add_argument('--cart-root', default='datasets/CART_raw',
                   help='Root of raw CART data (with labeled_rgbt_pairs/ and repo/)')
    p.add_argument('--out-root', default='datasets',
                   help='Output root directory')
    p.add_argument('--height', type=int, default=120,
                   help='Output image height')
    p.add_argument('--width', type=int, default=160,
                   help='Output image width')
    p.add_argument('--label-mode', default='multiclass',
                   choices=['multiclass', 'binary_nonbg'],
                   help='multiclass: keep all 12 classes; '
                        'binary_nonbg: fg=1 (everything except bg/unknown/sky), bg=0')
    p.add_argument('--max-samples', type=int, default=0,
                   help='Cap total samples (0=no limit)')
    return p.parse_args()


def parse_split_file(split_path):
    """
    Parse a CART split file. Format per line: image_path,mask_path
    Returns list of (image_relpath, mask_relpath) tuples.
    """
    entries = []
    with open(split_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(',')
            if len(parts) >= 2:
                entries.append((parts[0], parts[1]))
    return entries


def frame_id_from_path(path):
    """
    Extract frame ID from a CART filename.
    e.g. 'color/caltech_duck_ONR_2023-03-22-14-31-06_eo-15716.jpg' -> '15716'
         'annotations/caltech_duck_ONR_2023-03-22-14-31-06_mask-15716.png' -> '15716'
    """
    basename = os.path.splitext(os.path.basename(path))[0]
    # Frame ID is after the last hyphen
    parts = basename.rsplit('-', 1)
    if len(parts) == 2:
        return parts[1]
    return basename


def sample_name_from_mask(mask_rel):
    """
    Create a unique sample name from the mask relative path.
    e.g. 'annotations/caltech_duck_ONR_2023-03-22-14-31-06_mask-15716.png'
      -> 'caltech_duck_ONR_2023-03-22-14-31-06_mask-15716'
    """
    return os.path.splitext(os.path.basename(mask_rel))[0]


def main():
    args = parse_args()

    # Resolve paths
    if not os.path.isabs(args.cart_root):
        args.cart_root = os.path.join(_ROOT, args.cart_root)
    if not os.path.isabs(args.out_root):
        args.out_root = os.path.join(_ROOT, args.out_root)

    pairs_root = os.path.join(args.cart_root, 'labeled_rgbt_pairs')
    splits_dir = os.path.join(args.cart_root, 'repo', 'splits', 'rgbt_splits')

    # Check paths
    if not os.path.isdir(pairs_root):
        print(f"ERROR: labeled_rgbt_pairs not found at {pairs_root}")
        print("  Make sure to unzip labeled_rgbt_pairs.zip first.")
        sys.exit(1)
    if not os.path.isdir(splits_dir):
        print(f"ERROR: Split files not found at {splits_dir}")
        print(f"  Make sure the repo was cloned into {args.cart_root}/repo/")
        sys.exit(1)

    # Output directory
    out_dir = os.path.join(args.out_root, 'CART')
    os.makedirs(os.path.join(out_dir, 'RGB'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'Thermal'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'Label'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'Counts'), exist_ok=True)

    # Load split files
    # RGB:     color/<name>_eo-<fid>.jpg, annotations/<name>_mask-<fid>.png
    # Thermal: thermal16/<name>_thermal-<fid>.tiff, annotations/<name>_mask-<fid>.png
    rgb_train = parse_split_file(os.path.join(splits_dir, 'rgb_train.txt'))
    rgb_val   = parse_split_file(os.path.join(splits_dir, 'rgb_val.txt'))
    rgb_test  = parse_split_file(os.path.join(splits_dir, 'rgb_test.txt'))

    t16_train = parse_split_file(os.path.join(splits_dir, 'thermal16_train.txt'))
    t16_val   = parse_split_file(os.path.join(splits_dir, 'thermal16_val.txt'))
    t16_test  = parse_split_file(os.path.join(splits_dir, 'thermal16_test.txt'))

    print(f"CART dataset split sizes (from split files):")
    print(f"  RGB-T train: {len(rgb_train)}")
    print(f"  RGB-T val:   {len(rgb_val)}")
    print(f"  RGB-T test:  {len(rgb_test)}")
    print(f"  Total:       {len(rgb_train) + len(rgb_val) + len(rgb_test)}")

    # Build paired lookup: mask_name -> (rgb_rel, thermal_rel, mask_rel)
    # The RGB and thermal splits share the same annotation files
    def build_paired(rgb_entries, therm_entries):
        """Match RGB and thermal entries by their shared annotation."""
        rgb_by_mask = {}
        for rgb_rel, mask_rel in rgb_entries:
            mask_base = os.path.basename(mask_rel)
            rgb_by_mask[mask_base] = rgb_rel

        paired = {}
        for therm_rel, mask_rel in therm_entries:
            mask_base = os.path.basename(mask_rel)
            if mask_base in rgb_by_mask:
                paired[mask_base] = (rgb_by_mask[mask_base], therm_rel, mask_rel)
        return paired

    train_paired = build_paired(rgb_train, t16_train)
    val_paired   = build_paired(rgb_val, t16_val)
    test_paired  = build_paired(rgb_test, t16_test)

    print(f"\nPaired samples (RGB + Thermal16 + Mask):")
    print(f"  Train: {len(train_paired)}")
    print(f"  Val:   {len(val_paired)}")
    print(f"  Test:  {len(test_paired)}")

    # Process all samples
    train_names = []
    test_names = []

    all_splits = [
        ('train', train_paired),
        ('test', val_paired),    # merge val into test
        ('test', test_paired),
    ]

    total = sum(len(p) for _, p in all_splits)
    processed = 0
    skipped = 0
    thermal_raw_min = float('inf')
    thermal_raw_max = float('-inf')
    class_pixel_counts = np.zeros(12, dtype=np.int64)

    for split_name, paired_dict in all_splits:
        for mask_base, (rgb_rel, therm_rel, mask_rel) in sorted(paired_dict.items()):
            if args.max_samples > 0 and processed >= args.max_samples:
                break

            # Construct full paths
            rgb_path   = os.path.join(pairs_root, rgb_rel)
            therm_path = os.path.join(pairs_root, therm_rel)
            mask_path  = os.path.join(pairs_root, mask_rel)

            # Check files exist
            missing = False
            for p in [rgb_path, therm_path, mask_path]:
                if not os.path.exists(p):
                    if skipped < 5:
                        print(f"  SKIP (missing): {p}")
                    skipped += 1
                    missing = True
                    break
            if missing:
                continue

            # Sample name from annotation file
            sample_name = os.path.splitext(mask_base)[0]

            try:
                # --- RGB ---
                rgb_img = Image.open(rgb_path).convert('RGB')
                rgb_img = rgb_img.resize((args.width, args.height), Image.BILINEAR)
                rgb_arr = np.array(rgb_img, dtype=np.uint8)

                # --- Thermal16 (raw radiometric) ---
                therm_raw = tifffile.imread(therm_path).astype(np.float32)
                # Resize using PIL float32 mode
                therm_pil = Image.fromarray(therm_raw, mode='F')
                therm_resized = np.array(
                    therm_pil.resize((args.width, args.height), Image.BILINEAR)
                )
                # Store as [T=1, H, W] float32
                thermal_seq = therm_resized[np.newaxis].astype(np.float32)

                # Track raw thermal statistics (excluding zero/invalid pixels)
                valid = therm_raw[therm_raw > 0]
                if len(valid) > 0:
                    thermal_raw_min = min(thermal_raw_min, float(valid.min()))
                    thermal_raw_max = max(thermal_raw_max, float(valid.max()))

                # --- Mask (already indexed, grayscale uint8) ---
                mask_img = Image.open(mask_path)
                # Ensure grayscale
                if mask_img.mode != 'L':
                    mask_img = mask_img.convert('L')
                mask_img = mask_img.resize((args.width, args.height), Image.NEAREST)
                label = np.array(mask_img, dtype=np.uint8)

                # Track class distribution
                for cls_id in range(12):
                    class_pixel_counts[cls_id] += (label == cls_id).sum()

                # Apply label mode transformation
                if args.label_mode == 'binary_nonbg':
                    # Foreground: everything except unknown(0), background(1), sky(8)
                    fg = np.isin(label, [2, 3, 4, 5, 6, 7, 9, 10, 11])
                    label = fg.astype(np.uint8)

                # Count: number of distinct foreground classes present
                if args.label_mode == 'multiclass':
                    fg_classes = set(np.unique(label)) - IGNORE_CLASSES
                    count = len(fg_classes)
                else:
                    count = int(label.max() > 0)

                # --- Save outputs ---
                Image.fromarray(rgb_arr).save(
                    os.path.join(out_dir, 'RGB', f'{sample_name}.png'))
                np.save(
                    os.path.join(out_dir, 'Thermal', f'{sample_name}.npy'), thermal_seq)
                Image.fromarray(label).save(
                    os.path.join(out_dir, 'Label', f'{sample_name}.png'))
                with open(os.path.join(out_dir, 'Counts', f'{sample_name}.txt'), 'w') as f:
                    f.write(str(count))

                if split_name == 'train':
                    train_names.append(sample_name)
                else:
                    test_names.append(sample_name)

                processed += 1
                if processed % 200 == 0:
                    print(f"  Processed {processed}/{total} "
                          f"(raw thermal range: [{thermal_raw_min:.0f}, {thermal_raw_max:.0f}])")

            except Exception as e:
                print(f"  WARNING: Failed to process {mask_base}: {e}")
                import traceback
                traceback.print_exc()
                skipped += 1
                continue

    # Write split files
    with open(os.path.join(out_dir, 'train.txt'), 'w') as f:
        f.write('\n'.join(sorted(train_names)))
    with open(os.path.join(out_dir, 'test.txt'), 'w') as f:
        f.write('\n'.join(sorted(test_names)))
    with open(os.path.join(out_dir, 'species.txt'), 'w') as f:
        f.write('aerial_outdoor')
    with open(os.path.join(out_dir, 'mode.txt'), 'w') as f:
        f.write('real_world_aerial')

    # Write class names
    with open(os.path.join(out_dir, 'classes.txt'), 'w') as f:
        for idx in sorted(CART_CLASSES.keys()):
            f.write(f'{idx}: {CART_CLASSES[idx]}\n')

    # Print summary
    total_pixels = class_pixel_counts.sum()
    print(f"\n{'='*60}")
    print(f"CART dataset preprocessing complete!")
    print(f"{'='*60}")
    print(f"  Output directory: {out_dir}")
    print(f"  Train samples:    {len(train_names)}")
    print(f"  Test samples:     {len(test_names)} (val+test merged)")
    print(f"  Skipped:          {skipped}")
    print(f"  Image size:       {args.width} x {args.height}")
    print(f"  Thermal:          raw uint16 -> float32 [1, {args.height}, {args.width}]")
    print(f"  Raw thermal range: [{thermal_raw_min:.0f}, {thermal_raw_max:.0f}] (sensor counts)")
    print(f"  Label mode:       {args.label_mode}")

    print(f"\n  Class pixel distribution:")
    for idx in sorted(CART_CLASSES.keys()):
        pct = 100.0 * class_pixel_counts[idx] / total_pixels if total_pixels > 0 else 0
        bar = '#' * int(pct / 2)
        print(f"    {idx:2d} {CART_CLASSES[idx]:15s}: {pct:5.1f}%  {bar}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
