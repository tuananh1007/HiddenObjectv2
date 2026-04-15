"""
Prepare IRTPVC, CART, and CitrusFarm datasets for training at 373×548 resolution.

IRTPVC:  Pulsed thermography, 256×320, 32 frames → resize to 373×548, subsample to 8 frames
CART:    Aerial RGB-Thermal, 960×600, single frame → resize to 373×548, duplicate to T=4
CitrusFarm: LWIR orchard, 640×512, individual frames → stack T=8 consecutive, resize to 373×548

Usage (from Code/HiddenObjectv2/):
    python tools/prepare_new_datasets.py --dataset irtpvc
    python tools/prepare_new_datasets.py --dataset cart
    python tools/prepare_new_datasets.py --dataset citrusfarm
"""

import os
import sys
import argparse
import numpy as np
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

TARGET_H, TARGET_W = 373, 548


# ---------------------------------------------------------------------------
# IRTPVC: Resize + temporal subsample
# ---------------------------------------------------------------------------
def prepare_irtpvc(src_dir, dst_dir, num_frames=8):
    """Resize IRTPVC from 256×320 to 373×548, subsample 32→num_frames frames."""
    os.makedirs(os.path.join(dst_dir, 'RGB'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'Thermal'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'Label'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'Counts'), exist_ok=True)

    therm_dir = os.path.join(src_dir, 'Thermal')
    samples = sorted([f.replace('.npy', '') for f in os.listdir(therm_dir) if f.endswith('.npy')])

    # Log-spaced frame indices for subsampling (captures fast early + slow late decay)
    total_frames = 32
    frame_indices = np.unique(np.geomspace(1, total_frames, num_frames).astype(int) - 1)
    # Ensure we have exactly num_frames
    if len(frame_indices) < num_frames:
        extra = np.linspace(0, total_frames - 1, num_frames).astype(int)
        frame_indices = np.unique(np.concatenate([frame_indices, extra]))[:num_frames]
    frame_indices = sorted(frame_indices[:num_frames])
    print(f'  Frame indices (from 32): {frame_indices}')

    for i, name in enumerate(samples):
        # Thermal: load, subsample, resize
        therm = np.load(os.path.join(therm_dir, f'{name}.npy'))  # [32, 256, 320]
        therm_sub = therm[frame_indices]  # [num_frames, 256, 320]

        # Resize each frame to target resolution
        therm_resized = np.zeros((num_frames, TARGET_H, TARGET_W), dtype=np.float32)
        for fi in range(num_frames):
            img = Image.fromarray(therm_sub[fi])
            img = img.resize((TARGET_W, TARGET_H), Image.BILINEAR)
            therm_resized[fi] = np.array(img, dtype=np.float32)
        np.save(os.path.join(dst_dir, 'Thermal', f'{name}.npy'), therm_resized)

        # RGB: resize
        rgb_path = os.path.join(src_dir, 'RGB', f'{name}.png')
        if os.path.exists(rgb_path):
            rgb = Image.open(rgb_path).convert('RGB')
            rgb = rgb.resize((TARGET_W, TARGET_H), Image.BILINEAR)
            rgb.save(os.path.join(dst_dir, 'RGB', f'{name}.png'))

        # Label: resize with nearest interpolation
        label_path = os.path.join(src_dir, 'Label', f'{name}.png')
        if os.path.exists(label_path):
            label = Image.open(label_path).convert('L')
            label = label.resize((TARGET_W, TARGET_H), Image.NEAREST)
            label.save(os.path.join(dst_dir, 'Label', f'{name}.png'))

        # Counts: copy
        count_path = os.path.join(src_dir, 'Counts', f'{name}.txt')
        if os.path.exists(count_path):
            with open(count_path) as f:
                count = f.read().strip()
            with open(os.path.join(dst_dir, 'Counts', f'{name}.txt'), 'w') as f:
                f.write(count)

        print(f'  [{i+1}/{len(samples)}] {name}  thermal: {therm_resized.shape}')

    # Copy split files
    for split_file in ['train.txt', 'test.txt', 'mode.txt']:
        src_path = os.path.join(src_dir, split_file)
        if os.path.exists(src_path):
            with open(src_path) as f:
                content = f.read()
            with open(os.path.join(dst_dir, split_file), 'w') as f:
                f.write(content)

    print(f'\n  IRTPVC ready: {dst_dir}/')


# ---------------------------------------------------------------------------
# CART: Resize + frame duplication for temporal compatibility
# ---------------------------------------------------------------------------
def prepare_cart(raw_dir, dst_dir, num_frames=4):
    """Resize CART from 960×600 to 373×548, duplicate single frame to T=num_frames."""
    os.makedirs(os.path.join(dst_dir, 'RGB'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'Thermal'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'Label'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'Counts'), exist_ok=True)

    color_dir = os.path.join(raw_dir, 'color')
    therm_dir = os.path.join(raw_dir, 'thermal16')
    ann_dir = os.path.join(raw_dir, 'annotations')

    # Get sample base names from annotations (mask-XXXXX pattern)
    ann_files = sorted([f for f in os.listdir(ann_dir) if f.endswith('.png')])
    n_total = len(ann_files)

    # Build name mapping: mask name → base prefix + frame number
    # e.g., "2022-05-15_ColoradoRiver_flight1_mask-00000" →
    #   eo: "2022-05-15_ColoradoRiver_flight1_eo-00000"
    #   thermal: "2022-05-15_ColoradoRiver_flight1_thermal-00000"
    def mask_to_eo(mask_name):
        return mask_name.replace('_mask-', '_eo-')

    def mask_to_thermal(mask_name):
        return mask_name.replace('_mask-', '_thermal-')

    # Load existing split from preprocessed CART if available
    split_dir = os.path.join(_ROOT, 'datasets', 'CART')
    train_mask_names = set()
    test_mask_names = set()
    if os.path.exists(os.path.join(split_dir, 'train.txt')):
        with open(os.path.join(split_dir, 'train.txt')) as f:
            train_mask_names = set(f.read().strip().split('\n'))
    if os.path.exists(os.path.join(split_dir, 'test.txt')):
        with open(os.path.join(split_dir, 'test.txt')) as f:
            test_mask_names = set(f.read().strip().split('\n'))

    all_train = []
    all_test = []

    for i, ann_fname in enumerate(ann_files):
        mask_name = ann_fname.replace('.png', '')
        # Use mask_name as the canonical sample name (matches existing splits)
        name = mask_name

        # RGB: resolve eo filename, resize
        eo_fname = mask_to_eo(mask_name) + '.jpg'
        rgb_path = os.path.join(color_dir, eo_fname)
        if os.path.exists(rgb_path):
            rgb = Image.open(rgb_path).convert('RGB')
            rgb = rgb.resize((TARGET_W, TARGET_H), Image.BILINEAR)
            rgb.save(os.path.join(dst_dir, 'RGB', f'{name}.png'))

        # Thermal: load uint16 TIFF, resize, duplicate to T frames
        therm_fname = mask_to_thermal(mask_name) + '.tiff'
        therm_path = os.path.join(therm_dir, therm_fname)
        if not os.path.exists(therm_path):
            continue
        therm = Image.open(therm_path)
        therm = therm.resize((TARGET_W, TARGET_H), Image.BILINEAR)
        therm_arr = np.array(therm, dtype=np.float32)
        # Stack as T identical frames
        therm_seq = np.stack([therm_arr] * num_frames, axis=0)  # [T, H, W]
        np.save(os.path.join(dst_dir, 'Thermal', f'{name}.npy'), therm_seq)

        # Annotation: resize with nearest (class indices)
        ann_path = os.path.join(ann_dir, f'{name}.png')
        if os.path.exists(ann_path):
            ann = Image.open(ann_path).convert('L')
            ann = ann.resize((TARGET_W, TARGET_H), Image.NEAREST)
            # Binarize: foreground = any class > 1 (0=unknown, 1=background)
            ann_arr = np.array(ann, dtype=np.uint8)
            binary = ((ann_arr > 1) & (ann_arr != 8)).astype(np.uint8)  # exclude sky (8)
            Image.fromarray(binary).save(os.path.join(dst_dir, 'Label', f'{name}.png'))

            # Count: number of unique foreground classes present
            fg_classes = set(ann_arr[binary > 0].tolist())
            with open(os.path.join(dst_dir, 'Counts', f'{name}.txt'), 'w') as f:
                f.write(str(len(fg_classes)))

        # Assign to split (mask_name matches train.txt/test.txt entries)
        if mask_name in train_mask_names:
            all_train.append(name)
        elif mask_name in test_mask_names:
            all_test.append(name)
        else:
            # Default: 80/20 split
            if i < int(0.8 * n_total):
                all_train.append(name)
            else:
                all_test.append(name)

        if (i + 1) % 200 == 0 or (i + 1) == n_total:
            print(f'  [{i+1}/{n_total}] processed')

    with open(os.path.join(dst_dir, 'train.txt'), 'w') as f:
        f.write('\n'.join(sorted(all_train)))
    with open(os.path.join(dst_dir, 'test.txt'), 'w') as f:
        f.write('\n'.join(sorted(all_test)))
    with open(os.path.join(dst_dir, 'mode.txt'), 'w') as f:
        f.write('real_world_aerial')

    print(f'\n  CART ready: {dst_dir}/')
    print(f'  Train: {len(all_train)}  Test: {len(all_test)}')


# ---------------------------------------------------------------------------
# CitrusFarm: Stack consecutive frames into temporal sequences
# ---------------------------------------------------------------------------
def prepare_citrusfarm(src_dir, dst_dir, num_frames=8, stride=4):
    """Stack consecutive CitrusFarm thermal frames into T=num_frames sequences.

    Since there are no labels, we create pseudo-labels (all zeros) and mark
    this as an unlabeled dataset for physics pretraining only.
    """
    os.makedirs(os.path.join(dst_dir, 'RGB'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'Thermal'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'Label'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'Counts'), exist_ok=True)

    therm_dir = os.path.join(src_dir, 'Thermal')
    all_files = sorted([f for f in os.listdir(therm_dir) if f.endswith('.npy')])

    # Group by sequence prefix (e.g., seq_01_13B_Jackal_frame_XXXXX)
    from collections import defaultdict
    seq_groups = defaultdict(list)
    for f in all_files:
        # Format: seq_XX_XXX_Jackal_frame_XXXXX.npy
        parts = f.rsplit('_frame_', 1)
        if len(parts) == 2:
            seq_groups[parts[0]].append(f)
        else:
            seq_groups['default'].append(f)

    train_names = []
    test_names = []

    # Load original splits to determine train/test per sequence
    train_set = set()
    test_set = set()
    if os.path.exists(os.path.join(src_dir, 'train.txt')):
        with open(os.path.join(src_dir, 'train.txt')) as f:
            train_set = set(f.read().strip().split('\n'))
    if os.path.exists(os.path.join(src_dir, 'test.txt')):
        with open(os.path.join(src_dir, 'test.txt')) as f:
            test_set = set(f.read().strip().split('\n'))

    total_seqs = 0
    for seq_prefix, files in sorted(seq_groups.items()):
        files.sort()
        n_files = len(files)

        # Determine split from first file
        first_name = files[0].replace('.npy', '')
        is_test = first_name in test_set

        # Create sequences with stride
        for start in range(0, n_files - num_frames + 1, stride):
            seq_files = files[start:start + num_frames]
            if len(seq_files) < num_frames:
                break

            # Load and stack frames
            frames = []
            for sf in seq_files:
                frame = np.load(os.path.join(therm_dir, sf))  # [512, 640] float32
                # Resize to target
                img = Image.fromarray(frame)
                img = img.resize((TARGET_W, TARGET_H), Image.BILINEAR)
                frames.append(np.array(img, dtype=np.float32))
            therm_seq = np.stack(frames, axis=0)  # [T, H, W]

            # Name: seq prefix + start index
            seq_name = f'{seq_prefix}_s{start:05d}'
            np.save(os.path.join(dst_dir, 'Thermal', f'{seq_name}.npy'), therm_seq)

            # Pseudo-RGB from first frame (grayscale → 3ch)
            t0 = frames[0]
            t0_norm = ((t0 - t0.min()) / (t0.max() - t0.min() + 1e-8) * 255).astype(np.uint8)
            rgb = np.stack([t0_norm] * 3, axis=-1)
            Image.fromarray(rgb).save(os.path.join(dst_dir, 'RGB', f'{seq_name}.png'))

            # Empty label (all background — no annotations)
            label = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)
            Image.fromarray(label).save(os.path.join(dst_dir, 'Label', f'{seq_name}.png'))

            # Count = 0 (no objects annotated)
            with open(os.path.join(dst_dir, 'Counts', f'{seq_name}.txt'), 'w') as f:
                f.write('0')

            if is_test:
                test_names.append(seq_name)
            else:
                train_names.append(seq_name)

            total_seqs += 1

        print(f'  {seq_prefix}: {n_files} frames → {total_seqs} sequences so far')

    with open(os.path.join(dst_dir, 'train.txt'), 'w') as f:
        f.write('\n'.join(sorted(train_names)))
    with open(os.path.join(dst_dir, 'test.txt'), 'w') as f:
        f.write('\n'.join(sorted(test_names)))
    with open(os.path.join(dst_dir, 'mode.txt'), 'w') as f:
        f.write('real_world_orchard')

    print(f'\n  CitrusFarm ready: {dst_dir}/')
    print(f'  Total sequences: {total_seqs}')
    print(f'  Train: {len(train_names)}  Test: {len(test_names)}')
    print(f'  NOTE: No labels available — use for physics pretraining only (PDE loss)')


def main():
    parser = argparse.ArgumentParser(description='Prepare new datasets at 373×548')
    parser.add_argument('--dataset', required=True,
                        choices=['irtpvc', 'cart', 'citrusfarm', 'all'])
    args = parser.parse_args()

    if args.dataset in ('irtpvc', 'all'):
        print('=== Preparing IRTPVC ===')
        prepare_irtpvc(
            src_dir=os.path.join(_ROOT, 'datasets', 'IRTPVC'),
            dst_dir=os.path.join(_ROOT, 'datasets', 'IRTPVC_HR'),
            num_frames=8,
        )

    if args.dataset in ('cart', 'all'):
        print('\n=== Preparing CART ===')
        prepare_cart(
            raw_dir=os.path.join(_ROOT, 'datasets', 'CART_raw', 'labeled_rgbt_pairs'),
            dst_dir=os.path.join(_ROOT, 'datasets', 'CART_HR'),
            num_frames=4,
        )

    if args.dataset in ('citrusfarm', 'all'):
        print('\n=== Preparing CitrusFarm ===')
        prepare_citrusfarm(
            src_dir=os.path.join(_ROOT, 'datasets', 'CitrusFarm', 'CitrusFarm_processed'),
            dst_dir=os.path.join(_ROOT, 'datasets', 'CitrusFarm_HR'),
            num_frames=8,
            stride=4,
        )


if __name__ == '__main__':
    main()
