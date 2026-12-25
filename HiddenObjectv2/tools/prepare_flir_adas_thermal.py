"""
Prepare FLIR ADAS v2 Thermal Dataset for Cross-Material Transfer Evaluation

Converts FLIR ADAS v2 thermal video frames into the HiddenFruits dataset format
(T=4 temporal sequences) for zero-shot cross-material generalization testing.

The physics encoder trained on synthetic hidden-apple heat-pulse sequences is
tested on real-world outdoor thermal images of vehicles, pedestrians, and other
objects — a much more aggressive cross-material test.

Key design decisions:
  - T=4 consecutive frames from the same video (spaced 15 frames apart at ~30fps)
    → 0.5s intervals, captures genuine thermal dynamics (not static).
  - RGB input: grayscale thermal replicated to 3-channel pseudo-RGB.
    (FLIR RGB has different resolution/alignment; pseudo-RGB isolates the
     physics encoder test from the visual backbone).
  - Thermal values: uint8 [0,255] AGC → float32 [0,1].
    Saved as [T, H, W] NPY matching ThermalSequenceDataset expected format.
  - Labels: COCO bounding boxes of the first frame rasterized to binary segmentation
    mask. By default any annotated object, of any category, is class 1 in both
    subsets. With --class-specific-labels the Person subset labels (and counts) only
    PERSON_CATS and the Vehicle subset only VEHICLE_CATS; every other object is
    background.
  - Two category subsets created:
      FLIR_ADAS_Person    — sequences with >=1 person annotation
      FLIR_ADAS_Vehicle   — sequences with >=1 car/bus/truck annotation
  - Train/test split. By default the last 20% of each video's sequences are test.
    This does NOT avoid leakage: consecutive sequences share all but one frame, so
    test sequences next to the cut share frames with training sequences, and both
    sides show the same video. The two subsets are also cut separately, so one
    sequence can be in the training set of one and the test set of the other.
    With --split-by-video whole videos are assigned to train or test (20% of the
    videos), once, for both subsets, and the assignment is the same in every run.

Output structure (same as HiddenFruits):
    datasets/FLIR_ADAS_Person/
    ├── RGB/         <seq_id>.png     3-channel uint8 (pseudo-RGB from thermal frame 0)
    ├── Thermal/     <seq_id>.npy     float32 [T, H, W]
    ├── Label/       <seq_id>.png     uint8 {0=bg, 1=object}
    ├── Counts/      <seq_id>.txt     number of objects in sequence
    ├── species.txt                   'flir_person'
    ├── mode.txt                      'real_world'
    ├── train.txt
    └── test.txt

Usage:
    cd Code/HiddenObjectv2
    python tools/prepare_flir_adas_thermal.py \
        --flir-root datasets/FLIR_ADAS_v2 \
        --out-root datasets \
        --height 120 --width 160 \
        --split train     # use FLIR train split

    # Without leakage between train and test, and with one class per subset:
    python tools/prepare_flir_adas_thermal.py \
        --flir-root datasets/FLIR_ADAS_v2 \
        --out-root datasets_by_video \
        --split-by-video --class-specific-labels
"""

import os
import re
import sys
import random
import json
import argparse
import numpy as np
from PIL import Image, ImageDraw
from collections import defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)


# ---------------------------------------------------------------------------
# Category groups
# ---------------------------------------------------------------------------
PERSON_CATS  = {'person', 'rider'}
VEHICLE_CATS = {'car', 'bus', 'truck', 'train', 'motor', 'bike'}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--flir-root', default='datasets/FLIR_ADAS_v2')
    p.add_argument('--out-root',  default='datasets')
    p.add_argument('--split',     default='train', choices=['train', 'val'])
    p.add_argument('--height',    type=int, default=120)
    p.add_argument('--width',     type=int, default=160)
    p.add_argument('--num-frames',type=int, default=4)
    p.add_argument('--max-seqs',  type=int, default=2000,
                   help='Cap total sequences per subset (0=no limit)')
    p.add_argument('--split-by-video', action='store_true',
                   help='Assign whole videos to train or test, once for both subsets, so '
                        'that no video is on both sides (default: cut every video at 80%% '
                        'of its sequences, which lets train and test share frames)')
    p.add_argument('--class-specific-labels', action='store_true',
                   help='Label only persons in the Person subset and only vehicles in the '
                        'Vehicle subset (default: any annotated object in both)')
    return p.parse_args()


def split_videos(videos, test_fraction=0.20, seed=42):
    """Choose the test videos: a fixed pseudo-random fraction of the given ones.

    The choice depends only on the set of video names, not on their order. Returns the
    set of test videos; both sides get at least one video.
    """
    videos = sorted(set(videos))
    if len(videos) < 2:
        raise ValueError(f'--split-by-video needs at least 2 videos, found {len(videos)}')
    random.Random(seed).shuffle(videos)
    n_test = min(max(1, int(round(len(videos) * test_fraction))), len(videos) - 1)
    return set(videos[:n_test])


def load_coco(flir_root, split):
    subdir = f'images_thermal_{split}'
    coco_path = os.path.join(flir_root, subdir, 'coco.json')
    with open(coco_path) as f:
        coco = json.load(f)

    cats = {c['id']: c['name'] for c in coco['categories']}

    # image_id → annotations
    img_to_anns = defaultdict(list)
    for ann in coco['annotations']:
        img_to_anns[ann['image_id']].append(ann)

    # image_id → image info
    img_id_to_info = {img['id']: img for img in coco['images']}

    data_dir = os.path.join(flir_root, subdir, 'data')
    return coco, cats, img_to_anns, img_id_to_info, data_dir


def group_by_video(coco):
    """Returns dict: video_id → sorted list of (frame_num, image_id, filename)."""
    vid_to_frames = defaultdict(list)
    for img in coco['images']:
        fname = img['file_name']  # may include subpath
        basename = os.path.basename(fname)
        m = re.match(r'(video-[A-Za-z0-9]+)-frame-(\d+)', basename)
        if m:
            vid_to_frames[m.group(1)].append(
                (int(m.group(2)), img['id'], basename)
            )
    for vid in vid_to_frames:
        vid_to_frames[vid].sort(key=lambda x: x[0])
    return vid_to_frames


def find_t4_sequences(vid_to_frames, num_frames, frame_step=15):
    """Find all runs of `num_frames` consecutive frames (spaced exactly `frame_step`)."""
    sequences = []  # list of (video_id, [image_id × num_frames])
    for vid, frames in vid_to_frames.items():
        frame_nums = [f[0] for f in frames]
        ids        = [f[1] for f in frames]
        for i in range(len(frames) - num_frames + 1):
            steps = [frame_nums[i+j+1] - frame_nums[i+j] for j in range(num_frames-1)]
            if all(s == frame_step for s in steps):
                sequences.append((vid, [ids[i+j] for j in range(num_frames)]))
    return sequences


def classify_sequence(seq_ids, img_to_anns, cats, person_cats, vehicle_cats):
    """
    Returns (has_person, has_vehicle, n_objects, anns_frame0)
    using annotations from all frames in the sequence.
    """
    has_person  = False
    has_vehicle = False
    obj_ids_seen = set()
    anns_frame0 = img_to_anns[seq_ids[0]]

    for sid in seq_ids:
        for ann in img_to_anns[sid]:
            cat_name = cats[ann['category_id']]
            if cat_name in person_cats:
                has_person = True
            if cat_name in vehicle_cats:
                has_vehicle = True
            obj_ids_seen.add(ann.get('id', id(ann)))

    return has_person, has_vehicle, len(obj_ids_seen), anns_frame0


def rasterize_bboxes(anns, img_w, img_h, target_w, target_h):
    """Convert COCO bboxes to binary segmentation mask at target resolution."""
    mask = Image.new('L', (img_w, img_h), 0)
    draw = ImageDraw.Draw(mask)
    sx = img_w / img_w  # 1.0 (same coords as annotations)
    for ann in anns:
        if 'bbox' not in ann:
            continue
        x, y, bw, bh = ann['bbox']
        x0, y0 = int(x), int(y)
        x1, y1 = int(x + bw), int(y + bh)
        # Clamp
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(img_w-1, x1), min(img_h-1, y1)
        if x1 > x0 and y1 > y0:
            draw.rectangle([x0, y0, x1, y1], fill=1)
    mask = mask.resize((target_w, target_h), Image.NEAREST)
    return np.array(mask, dtype=np.uint8)


def load_thermal_seq(seq_ids, img_id_to_info, data_dir, target_h, target_w):
    """Load T thermal frames → float32 [T, H, W] normalized to [0,1]."""
    frames = []
    for sid in seq_ids:
        info = img_id_to_info[sid]
        fname = os.path.basename(info['file_name'])
        path  = os.path.join(data_dir, fname)
        img   = Image.open(path).convert('L')
        img   = img.resize((target_w, target_h), Image.BILINEAR)
        arr   = np.array(img, dtype=np.float32) / 255.0
        frames.append(arr)
    return np.stack(frames, axis=0)  # [T, H, W]


def make_pseudo_rgb(thermal_frame_0, target_h, target_w):
    """Replicate grayscale thermal as 3-channel pseudo-RGB uint8."""
    t = (thermal_frame_0 * 255).clip(0, 255).astype(np.uint8)
    return np.stack([t, t, t], axis=-1)  # [H, W, 3]


def write_dataset(out_dir, species, mode, sequences_data):
    """
    sequences_data: list of dicts with keys:
        'name', 'rgb', 'thermal', 'label', 'count', 'split'
    """
    os.makedirs(os.path.join(out_dir, 'RGB'),     exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'Thermal'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'Label'),   exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'Counts'),  exist_ok=True)

    train_names = []
    test_names  = []

    for item in sequences_data:
        name = item['name']
        # RGB
        Image.fromarray(item['rgb']).save(
            os.path.join(out_dir, 'RGB', f'{name}.png'))
        # Thermal
        np.save(os.path.join(out_dir, 'Thermal', f'{name}.npy'), item['thermal'])
        # Label
        Image.fromarray(item['label']).save(
            os.path.join(out_dir, 'Label', f'{name}.png'))
        # Count
        with open(os.path.join(out_dir, 'Counts', f'{name}.txt'), 'w') as f:
            f.write(str(item['count']))

        if item['split'] == 'train':
            train_names.append(name)
        else:
            test_names.append(name)

    with open(os.path.join(out_dir, 'train.txt'), 'w') as f:
        f.write('\n'.join(train_names))
    with open(os.path.join(out_dir, 'test.txt'), 'w') as f:
        f.write('\n'.join(test_names))
    with open(os.path.join(out_dir, 'species.txt'), 'w') as f:
        f.write(species)
    with open(os.path.join(out_dir, 'mode.txt'), 'w') as f:
        f.write(mode)

    return len(train_names), len(test_names)


def prepare_subset(subset_name, sequences, img_to_anns, img_id_to_info,
                   data_dir, cats, out_root, args, species_label,
                   test_videos=None, label_cats=None):
    """Prepare one subset dataset (person or vehicle).

    test_videos: set of videos that go to test, all others to train. None cuts every
                 video at 80% of its sequences instead.
    label_cats:  category names to label and count. None takes every annotation.
    """
    out_dir = os.path.join(out_root, subset_name)
    print(f'\n[{subset_name}] {len(sequences)} candidate sequences → target {out_dir}')

    # Group by video
    vid_to_seqs = defaultdict(list)
    for vid, seq_ids in sequences:
        vid_to_seqs[vid].append(seq_ids)

    all_items = []
    for vid, vid_seqs in sorted(vid_to_seqs.items()):
        n = len(vid_seqs)
        n_test = max(1, int(round(n * 0.20)))
        for i, seq_ids in enumerate(vid_seqs):
            if test_videos is None:
                split = 'test' if i >= (n - n_test) else 'train'
            else:
                split = 'test' if vid in test_videos else 'train'

            # Load thermal
            thermal = load_thermal_seq(
                seq_ids, img_id_to_info, data_dir, args.height, args.width)

            # Build label from frame 0 annotations
            info0  = img_id_to_info[seq_ids[0]]
            img_w0 = info0['width']
            img_h0 = info0['height']
            anns0  = img_to_anns[seq_ids[0]]
            if label_cats is not None:
                anns0 = [a for a in anns0 if cats[a['category_id']] in label_cats]
            label  = rasterize_bboxes(anns0, img_w0, img_h0, args.width, args.height)

            # Pseudo-RGB from frame 0
            rgb = make_pseudo_rgb(thermal[0], args.height, args.width)

            # Count: unique annotated instances in frame 0
            count = len(anns0)

            # Sequence name: vid + index of the sequence among this subset's sequences
            # of the video (so the same name can mean another window in the other subset)
            seq_name = f'{vid}_f{i:05d}'
            all_items.append({
                'name':    seq_name,
                'rgb':     rgb,
                'thermal': thermal,
                'label':   label,
                'count':   count,
                'split':   split,
            })

    # Cap sequences
    if args.max_seqs > 0 and len(all_items) > args.max_seqs:
        # Random subset, which keeps the train/test proportion approximately
        random.seed(42)
        random.shuffle(all_items)
        all_items = all_items[:args.max_seqs]

    if test_videos is not None:
        sides = {item['split'] for item in all_items}
        if sides != {'train', 'test'}:
            raise ValueError(
                f'{subset_name}: the video-level split leaves no '
                f'{" and no ".join(sorted({"train", "test"} - sides))} sequence, because '
                'too few videos show this class')

    n_train, n_test = write_dataset(out_dir, species_label, 'real_world', all_items)

    # Print label stats
    fruit_pixels = sum(item['label'].sum() for item in all_items)
    total_pixels = sum(item['label'].size for item in all_items)
    frac = fruit_pixels / total_pixels * 100
    print(f'  → train={n_train}  test={n_test}  '
          f'object_pixel_fraction={frac:.1f}%')
    if label_cats is not None:
        # A sequence is selected if any of its frames shows the class, but only the
        # first frame is labelled.
        n_empty = sum(1 for item in all_items if not item['label'].any())
        print(f'  → {n_empty} sequences have an empty label: the class appears only '
              'after their first frame, or is too small at this resolution')

    return n_train, n_test


def main():
    args = parse_args()
    if not os.path.isabs(args.flir_root):
        args.flir_root = os.path.join(_ROOT, args.flir_root)
    if not os.path.isabs(args.out_root):
        args.out_root = os.path.join(_ROOT, args.out_root)

    print(f'Loading FLIR ADAS v2 ({args.split} split)...')
    coco, cats, img_to_anns, img_id_to_info, data_dir = load_coco(
        args.flir_root, args.split)
    print(f'  Images: {len(coco["images"])}  Annotations: {len(coco["annotations"])}')

    vid_to_frames = group_by_video(coco)
    print(f'  Videos: {len(vid_to_frames)}')

    all_seqs = find_t4_sequences(vid_to_frames, args.num_frames)
    print(f'  T={args.num_frames} sequences (step=15): {len(all_seqs)}')

    # Classify sequences
    person_seqs  = []
    vehicle_seqs = []
    for vid, seq_ids in all_seqs:
        has_p, has_v, n_obj, _ = classify_sequence(
            seq_ids, img_to_anns, cats, PERSON_CATS, VEHICLE_CATS)
        if has_p:
            person_seqs.append((vid, seq_ids))
        if has_v:
            vehicle_seqs.append((vid, seq_ids))

    print(f'  Person sequences:  {len(person_seqs)}')
    print(f'  Vehicle sequences: {len(vehicle_seqs)}')

    test_videos = None
    if args.split_by_video:
        # Decided once, on the videos that either subset uses, and shared by both.
        videos = {vid for vid, _ in person_seqs + vehicle_seqs}
        test_videos = split_videos(videos)
        print(f'  Split by video: {len(videos) - len(test_videos)} train videos, '
              f'{len(test_videos)} test videos')
    else:
        print('  WARNING: without --split-by-video every video is cut at 80% of its '
              'sequences.\n'
              '           Consecutive sequences overlap, so train and test share frames '
              'and videos,\n'
              '           and the Person and Vehicle subsets are cut separately, so a '
              'sequence can be\n'
              '           in the training set of one and the test set of the other. '
              'Scores are optimistic.')

    # Prepare person subset
    prepare_subset(
        'FLIR_ADAS_Person', person_seqs,
        img_to_anns, img_id_to_info, data_dir, cats,
        args.out_root, args, 'flir_person', test_videos=test_videos,
        label_cats=PERSON_CATS if args.class_specific_labels else None)

    # Prepare vehicle subset
    prepare_subset(
        'FLIR_ADAS_Vehicle', vehicle_seqs,
        img_to_anns, img_id_to_info, data_dir, cats,
        args.out_root, args, 'flir_vehicle', test_videos=test_videos,
        label_cats=VEHICLE_CATS if args.class_specific_labels else None)

    print('\nDone.')


if __name__ == '__main__':
    main()
