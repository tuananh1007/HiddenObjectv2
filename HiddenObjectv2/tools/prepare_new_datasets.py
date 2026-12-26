"""
Prepare IRTPVC, CART, and CitrusFarm datasets for training at 373×548 resolution.

IRTPVC:  Pulsed thermography, 256×320, 32 frames → resize to 373×548, subsample to 8 frames
         (log-spaced from the first to the last frame; Times/<name>.npy holds their times)
CART:    Aerial RGB-Thermal, 960×600, single frame → resize to 373×548, duplicate to T=4.
         The copies hold no change over time, so no Times/ is written. No Counts/ either: the
         labels are land-cover classes, not objects (see prepare_cart); --legacy-counts writes
         the number of classes in each image, as earlier versions did
CitrusFarm: LWIR orchard, 640×512, individual frames → stack T=8 consecutive, resize to 373×548.
         Times/<name>.npy follows from the frame numbers in the file names and
         --citrusfarm-frame-interval; --citrusfarm-no-times writes no Times/, as earlier
         versions did

Usage (from Code/HiddenObjectv2/):
    python tools/prepare_new_datasets.py --dataset irtpvc --irtpvc-frame-interval <seconds>
    python tools/prepare_new_datasets.py --dataset cart
    python tools/prepare_new_datasets.py --dataset citrusfarm
"""

import os
import re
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
def select_log_spaced_frames(total_frames, num_frames):
    """Choose num_frames distinct, increasing frame indices from 0 to total_frames - 1.

    The indices are log-spaced: dense early, where a pulsed sequence cools fast, and
    sparse late. Where rounding would repeat an index, the next free one is taken. The
    first and last frames are always included (only the first when num_frames is 1).

    Returns an int array [num_frames].
    """
    if num_frames < 1:
        raise ValueError(f'num_frames must be at least 1, got {num_frames}')
    if num_frames > total_frames:
        raise ValueError(f'cannot select {num_frames} distinct frames from a sequence '
                         f'of {total_frames}')
    ideal = np.rint(np.geomspace(1, total_frames, num_frames)).astype(int) - 1
    indices = []
    for i, idx in enumerate(ideal):
        if indices:
            idx = max(idx, indices[-1] + 1)
        # Leave room for the frames still to be chosen.
        indices.append(min(int(idx), total_frames - num_frames + i))
    return np.array(indices, dtype=int)


def prepare_irtpvc(src_dir, dst_dir, num_frames=8, frame_interval=1.0):
    """Resize IRTPVC from 256×320 to 373×548 and select num_frames of its frames.

    frame_interval is the time between two source frames in seconds. Each sample's
    Times/<name>.npy is the selected indices times this interval.
    """
    os.makedirs(os.path.join(dst_dir, 'RGB'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'Thermal'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'Label'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'Counts'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'Times'), exist_ok=True)

    therm_dir = os.path.join(src_dir, 'Thermal')
    samples = sorted([f.replace('.npy', '') for f in os.listdir(therm_dir) if f.endswith('.npy')])

    selections = {}  # source length → selected frame indices
    print(f'  Source frame interval: {frame_interval} s')

    for i, name in enumerate(samples):
        # Thermal: load, subsample, resize
        therm = np.load(os.path.join(therm_dir, f'{name}.npy'))  # [32, 256, 320]
        total_frames = len(therm)
        if total_frames not in selections:
            selections[total_frames] = select_log_spaced_frames(total_frames, num_frames)
            print(f'  Frame indices (from {total_frames}): '
                  f'{selections[total_frames].tolist()}')
        frame_indices = selections[total_frames]
        therm_sub = therm[frame_indices]  # [num_frames, 256, 320]
        np.save(os.path.join(dst_dir, 'Times', f'{name}.npy'),
                (frame_indices * frame_interval).astype(np.float32))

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
    for split_file in ['train.txt', 'val.txt', 'test.txt', 'mode.txt']:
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
def prepare_cart(raw_dir, dst_dir, num_frames=4, legacy_counts=False):
    """Resize CART from 960×600 to 373×548, duplicate single frame to T=num_frames.

    No object counts are written by default. The CART masks are semantic, without instances,
    and most of the classes that become foreground here are land cover: bare ground, rocky
    terrain, road, shrubs, trees and water, beside structures, vehicles and person. Neither
    the number of classes nor the number of connected regions counts objects: adjoining trees
    are one region, and a road that a tree covers in the middle is two. Without a count file
    the trainers leave a sample out of the count losses.

    legacy_counts writes the number of foreground classes in the image to Counts/ instead.
    """
    os.makedirs(os.path.join(dst_dir, 'RGB'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'Thermal'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'Label'), exist_ok=True)
    if legacy_counts:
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
    n_positional = 0    # samples in neither list, split by their position instead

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

            if legacy_counts:
                # Number of unique foreground classes present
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
            n_positional += 1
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
    if n_positional:
        print(f'  WARNING: {n_positional} of {len(all_train) + len(all_test)} samples are in neither '
              f'train.txt nor test.txt of {split_dir},\n'
              '           so they were split by position: the first 80% of all file names to '
              'train, the rest to test.\n'
              '           Neighbouring frames of one flight may then be on both sides, and '
              'the test score is optimistic.\n'
              '           Run tools/prepare_cart.py first to use the split of the dataset.')
    if legacy_counts:
        print('  Counts/ holds the number of classes in each image (--legacy-counts), not of '
              'objects.')
    else:
        print('  No Counts/ written: the labels are land-cover classes without instances, so '
              'they give no object count.\n'
              '  The trainers leave these samples out of the count losses.')
    print(f'  CAUTION: the {num_frames} frames of every sequence are copies of one image. They hold '
          'no change over time,\n'
          '           so the physics loss has no signal on them (it is lowest at '
          'alpha = k = 0). No Times/ written.')


# ---------------------------------------------------------------------------
# CitrusFarm: Stack consecutive frames into temporal sequences
# ---------------------------------------------------------------------------
def frame_numbers(files):
    """The numbers in <sequence>_frame_<number>.npy file names, as an int array.

    They must increase in the order given; ValueError otherwise, or if a name has no number.
    """
    advice = 'so the frame times are unknown. Pass --citrusfarm-no-times to write no Times/'
    numbers = []
    for f in files:
        match = re.search(r'_frame_([0-9]+)\.npy$', f)
        if match is None:
            raise ValueError(f'{f} is not named <sequence>_frame_<number>.npy, {advice}')
        numbers.append(int(match.group(1)))
        if len(numbers) > 1 and numbers[-1] <= numbers[-2]:
            raise ValueError(f'the frame numbers do not increase in file-name order at {f}, {advice}')
    return np.array(numbers)


def prepare_citrusfarm(src_dir, dst_dir, num_frames=8, stride=4, frame_interval=0.1,
                       write_times=True):
    """Stack consecutive CitrusFarm thermal frames into T=num_frames sequences.

    frame_interval is the time in seconds between two frames whose numbers differ by one.
    Each sample's Times/<name>.npy holds the seconds from its first frame, taken from the
    frame numbers, so missing frames give longer steps. write_times=False writes no Times/.

    Since there are no labels, we create pseudo-labels (all zeros) and mark
    this as an unlabeled dataset for physics pretraining only.
    """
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

    # Read before anything is written, so that a bad file name leaves no partial folder
    seq_numbers = {}
    if write_times:
        seq_numbers = {prefix: frame_numbers(sorted(files))
                       for prefix, files in seq_groups.items()}

    os.makedirs(os.path.join(dst_dir, 'RGB'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'Thermal'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'Label'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'Counts'), exist_ok=True)
    if write_times:
        os.makedirs(os.path.join(dst_dir, 'Times'), exist_ok=True)

    train_names = []
    test_names = []
    n_uneven = 0        # sequences whose frame numbers are not consecutive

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
            if write_times:
                offsets = seq_numbers[seq_prefix][start:start + num_frames]
                offsets = offsets - offsets[0]
                n_uneven += int(offsets[-1] != num_frames - 1)
                np.save(os.path.join(dst_dir, 'Times', f'{seq_name}.npy'),
                        (offsets * frame_interval).astype(np.float32))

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
    if write_times:
        print(f'  Times/ written: {frame_interval:g} s assumed between consecutive frame numbers; '
              f'{n_uneven} of {total_seqs} sequences skip numbers and have longer steps')
    else:
        print('  No Times/ written (--citrusfarm-no-times)')
    print(f'  NOTE: No labels available — use for physics pretraining only (PDE loss)')


def refuse_stale_files(folder, reason, advice):
    """Stop if folder exists from an earlier run: this run would not replace it."""
    if os.path.exists(folder):
        raise SystemExit(f'{folder} exists from an earlier run, and the loader would still read '
                         f'it, although {reason}. Delete it{advice}.')


def main():
    parser = argparse.ArgumentParser(description='Prepare new datasets at 373×548')
    parser.add_argument('--dataset', required=True,
                        choices=['irtpvc', 'cart', 'citrusfarm', 'all'])
    parser.add_argument('--irtpvc-frame-interval', type=float, default=1.0, metavar='SECONDS',
                        help='Seconds between two consecutive IRTPVC source frames, used to '
                             'write Times/. The default 1.0 is a placeholder, not a measured '
                             'value: set it to the real acquisition interval before reading '
                             'anything physical into alpha and k.')
    parser.add_argument('--legacy-counts', action='store_true',
                        help='CART: write the number of classes in each image to Counts/, as '
                             'earlier versions did (default: no Counts/, because the labels are '
                             'land-cover classes and not objects)')
    parser.add_argument('--citrusfarm-frame-interval', type=float, default=0.1, metavar='SECONDS',
                        help='CitrusFarm: seconds between two frames whose numbers differ by one, '
                             'used to write Times/ (default 0.1: the thermal camera records at '
                             '10 Hz). Set it if the frames were thinned out and numbered anew')
    parser.add_argument('--citrusfarm-no-times', action='store_true',
                        help='CitrusFarm: write no Times/ folder, as earlier versions did')
    args = parser.parse_args()
    if not (np.isfinite(args.irtpvc_frame_interval) and args.irtpvc_frame_interval > 0):
        parser.error('--irtpvc-frame-interval must be a positive number of seconds')
    if not (np.isfinite(args.citrusfarm_frame_interval) and args.citrusfarm_frame_interval > 0):
        parser.error('--citrusfarm-frame-interval must be a positive number of seconds')

    cart_dir       = os.path.join(_ROOT, 'datasets', 'CART_HR')
    citrusfarm_dir = os.path.join(_ROOT, 'datasets', 'CitrusFarm_HR')
    if args.dataset in ('cart', 'all') and not args.legacy_counts:
        refuse_stale_files(os.path.join(cart_dir, 'Counts'), 'CART has no object counts',
                           ', or pass --legacy-counts to write it again')
    if args.dataset in ('citrusfarm', 'all') and args.citrusfarm_no_times:
        refuse_stale_files(os.path.join(citrusfarm_dir, 'Times'),
                           '--citrusfarm-no-times is given', '')

    if args.dataset in ('irtpvc', 'all'):
        print('=== Preparing IRTPVC ===')
        prepare_irtpvc(
            src_dir=os.path.join(_ROOT, 'datasets', 'IRTPVC'),
            dst_dir=os.path.join(_ROOT, 'datasets', 'IRTPVC_HR'),
            num_frames=8,
            frame_interval=args.irtpvc_frame_interval,
        )

    if args.dataset in ('cart', 'all'):
        print('\n=== Preparing CART ===')
        prepare_cart(
            raw_dir=os.path.join(_ROOT, 'datasets', 'CART_raw', 'labeled_rgbt_pairs'),
            dst_dir=cart_dir,
            num_frames=4,
            legacy_counts=args.legacy_counts,
        )

    if args.dataset in ('citrusfarm', 'all'):
        print('\n=== Preparing CitrusFarm ===')
        prepare_citrusfarm(
            src_dir=os.path.join(_ROOT, 'datasets', 'CitrusFarm', 'CitrusFarm_processed'),
            dst_dir=citrusfarm_dir,
            num_frames=8,
            stride=4,
            frame_interval=args.citrusfarm_frame_interval,
            write_times=not args.citrusfarm_no_times,
        )


if __name__ == '__main__':
    main()
