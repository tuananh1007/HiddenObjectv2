"""
prepare_kfuji.py — Convert KFuji RGB-DS dataset to HiddenFruits format.

KFuji RGB-DS (Zenodo 3715991) — actual structure after extraction:
  preprocessed data/
    images/         <name>_RGBp.jpg     perspective-corrected RGB  (548×373)
                    <name>_RGBhr.jpg    high-res RGB
                    <name>_DS.mat       MATLAB struct with Depth + IR channels
    annotations/    <name>_RGB.csv      ellipse annotations (id,cx,cy,rx,ry,class)
    square_annotations1/ <name>_RGB.xml Pascal-VOC-like bboxes
    sets/           train.txt  val.txt  test.txt  (pre-defined splits, 967 total)

Mask types (--mask-type):
  box     Filled bounding rectangles from square_annotations1 XMLs (original)
  ellipse Filled ellipses from annotations CSVs — tighter, more accurate GT

Output directory structure (matches ThermalSequenceDataset):
  <out_dir>/
    RGB/          <name>.png
    Thermal/      <name>.npy       float32 [T, H, W] simulated sequence
    Label/        <name>.png       binary mask (1=fruit, 0=background)
    Counts/       <name>.txt       number of apples
    train.txt
    val.txt       only with --val-split: the original validation list
    test.txt      the original test list; without --val-split, original val + test

Thermal sequence simulation:
  The thermal frames are NOT measured. They are simulated FROM THE LABEL MASK, so the
  label is part of the input and a score on this data does not measure the detection
  of hidden fruit. KFuji has one static Kinect IR frame per scene (in _DS.mat); it is
  an active near-infrared intensity image, not a temperature. Every frame t is
    baseline (the IR frame mapped to 18–35 °C, the same in all frames)
    + 8 °C * exp(-0.5 t) * the fruit mask blurred with sigma = 2 + 3 t pixels
    + noise (0.3 °C)
  The first frame minus the last therefore cancels the scene and leaves the blurred
  mask. The sequence does not follow the heat equation of the physics loss and has no
  physical frame interval, so no Times/ folder is written.
  If a sample's IR channel cannot be read, the RGB green channel replaces it. The tool
  counts these samples; --strict-ir stops at the first one instead.

Usage:
  python tools/prepare_kfuji.py \\
      --kfuji-dir  "datasets/preprocessed data" \\
      --out-dir    datasets/KFuji_HiddenFruits \\
      --num-frames 4

After running, train with:
  python tools/train_synthetic.py \\
      --data-dir datasets/KFuji_HiddenFruits \\
      --backbone vmamba_tiny \\
      --img-h 373 --img-w 548
"""

import os
import sys
import argparse
import math
import random
import xml.etree.ElementTree as ET

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Annotation parsing
# ---------------------------------------------------------------------------

def parse_csv_ellipses(csv_path: str):
    """
    Parse KFuji annotations/<name>_RGB.csv.
    Format (no header): id,cx,cy,rx,ry,class
    Returns list of (cx, cy, rx, ry) in image coordinates.
    """
    ellipses = []
    try:
        with open(csv_path) as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) >= 5:
                    _, cx, cy, rx, ry = parts[:5]
                    ellipses.append((float(cx), float(cy), float(rx), float(ry)))
    except Exception as e:
        print(f"  [WARN] CSV parse error {csv_path}: {e}")
    return ellipses


def ellipses_to_mask(ellipses, H: int, W: int) -> np.ndarray:
    """Draw filled ellipses onto a binary mask."""
    mask = np.zeros((H, W), dtype=np.uint8)
    for (cx, cy, rx, ry) in ellipses:
        center = (int(round(cx)), int(round(cy)))
        axes   = (max(1, int(round(rx))), max(1, int(round(ry))))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 1, -1)
    return mask


def parse_xml(xml_path: str):
    """
    Parse KFuji square_annotations1 XML.
    Format uses <bbox><xmin> ... </bbox> (not Pascal VOC's <bndbox>).
    Returns list of (xmin, ymin, xmax, ymax).
    """
    boxes = []
    try:
        root = ET.parse(xml_path).getroot()
        for obj in root.iter('object'):
            bb = obj.find('bbox')
            if bb is None:
                bb = obj.find('bndbox')   # fallback for standard Pascal VOC
            if bb is not None:
                xmin = float(bb.find('xmin').text)
                ymin = float(bb.find('ymin').text)
                xmax = float(bb.find('xmax').text)
                ymax = float(bb.find('ymax').text)
                boxes.append((xmin, ymin, xmax, ymax))
    except Exception as e:
        print(f"  [WARN] XML parse error {xml_path}: {e}")
    return boxes


# ---------------------------------------------------------------------------
# IR loading from _DS.mat (the caller falls back to the RGB green channel)
# ---------------------------------------------------------------------------

def load_ir_from_mat(mat_path: str):
    """
    Load IR channel from Kinect _DS.mat file.
    Returns (float32 [H, W] array, None), or (None, reason) if it cannot be read.
    """
    if not os.path.exists(mat_path):
        return None, '_DS.mat file not found'
    try:
        import scipy.io as sio
        mat = sio.loadmat(mat_path)
        # KFuji DS struct fields: 'rgb', 'depth', 'ir' (or 'IR', 'S')
        for key in ('ir', 'IR', 'S', 's', 'intensity'):
            if key in mat:
                arr = mat[key].astype(np.float32)
                if arr.ndim == 3:
                    arr = arr[:, :, 0]   # take first channel if multi-channel
                return arr, None
    except Exception as e:
        return None, f'_DS.mat file not readable ({type(e).__name__}: {e})'
    names = sorted(key for key in mat if not key.startswith('__'))
    return None, f'no known IR variable in the _DS.mat file (it holds {names})'


# ---------------------------------------------------------------------------
# Thermal sequence simulation
# ---------------------------------------------------------------------------

def simulate_thermal_sequence(ir_img: np.ndarray, mask: np.ndarray,
                               num_frames: int = 4,
                               delta_T: float = 8.0,
                               noise_std: float = 0.3) -> np.ndarray:
    """
    Convert single IR image + binary fruit mask → simulated LWIR sequence.
    Output: float32 [T, H, W] in approximate °C.
    """
    ir_f = ir_img.astype(np.float32)
    max_val = ir_f.max()
    if max_val > 1.0:
        ir_f = ir_f / max_val
    base_temp = 18.0 + ir_f * 17.0   # map to [18, 35] °C

    fruit_heat = mask.astype(np.float32)
    frames = []
    for t in range(num_frames):
        sigma  = 2.0 + t * 3.0
        decay  = math.exp(-0.5 * t)
        plume  = cv2.GaussianBlur(fruit_heat, (0, 0), sigma) * delta_T * decay
        noise  = np.random.normal(0.0, noise_std, base_temp.shape).astype(np.float32)
        frames.append(base_temp + plume + noise)
    return np.stack(frames, axis=0)


# ---------------------------------------------------------------------------
# Mask from bounding boxes
# ---------------------------------------------------------------------------

def boxes_to_mask(boxes, H: int, W: int) -> np.ndarray:
    mask = np.zeros((H, W), dtype=np.uint8)
    for (xmin, ymin, xmax, ymax) in boxes:
        x1, y1 = max(0, int(round(xmin))), max(0, int(round(ymin)))
        x2, y2 = min(W - 1, int(round(xmax))), min(H - 1, int(round(ymax)))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 1
    return mask


# ---------------------------------------------------------------------------
# Main conversion
# ---------------------------------------------------------------------------

def convert(kfuji_preprocessed: str, out_dir: str, num_frames: int, seed: int,
            mask_type: str = 'ellipse', val_split: bool = False,
            strict_ir: bool = False):
    old_val = os.path.join(out_dir, 'val.txt')
    if not val_split and os.path.exists(old_val):
        raise RuntimeError(
            f'{old_val} exists from an earlier run with --val-split. Without that option '
            'its samples would also go to test.txt, and the trainer would select its '
            'checkpoint on test samples. Pass --val-split, or delete val.txt.')

    random.seed(seed)
    np.random.seed(seed)

    img_dir     = os.path.join(kfuji_preprocessed, 'images')
    ann_dir     = os.path.join(kfuji_preprocessed, 'square_annotations1')
    ellipse_dir = os.path.join(kfuji_preprocessed, 'annotations')
    sets_dir    = os.path.join(kfuji_preprocessed, 'sets')

    # Output dirs
    for d in ['RGB', 'Thermal', 'Label', 'Counts']:
        os.makedirs(os.path.join(out_dir, d), exist_ok=True)

    # Load pre-defined splits (strip _RGB suffix from names in sets/)
    def load_split(fname):
        path = os.path.join(sets_dir, fname)
        if not os.path.exists(path):
            return []
        with open(path) as f:
            return [l.strip() for l in f if l.strip()]

    train_names = load_split('train.txt')
    val_names   = load_split('val.txt')
    test_names  = load_split('test.txt')

    print(f"Splits: {len(train_names)} train, {len(val_names)} val, {len(test_names)} test")

    if val_split and not val_names:
        raise RuntimeError(f"--val-split needs {os.path.join(sets_dir, 'val.txt')}, "
                           'which is missing or empty')

    good_train, good_val, good_test = [], [], []
    skipped = 0
    ir_fallbacks = {}   # reason → number of samples that use the green channel

    def process_one(name, split_list):
        nonlocal skipped
        # Image: name ends with _RGB → look for name_RGBp.jpg
        img_path = os.path.join(img_dir, name + 'p.jpg')
        if not os.path.exists(img_path):
            img_path = os.path.join(img_dir, name + 'hr.jpg')
        if not os.path.exists(img_path):
            img_path = os.path.join(img_dir, name + '.jpg')
        if not os.path.exists(img_path):
            skipped += 1
            return

        # Load RGB first (need H, W for mask building)
        rgb = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if rgb is None:
            skipped += 1
            return
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]

        # Build segmentation mask
        base = name[:-4] if name.endswith('_RGB') else name
        if mask_type == 'ellipse':
            csv_path = os.path.join(ellipse_dir, name + '.csv')
            ellipses = parse_csv_ellipses(csv_path) if os.path.exists(csv_path) else []
            if ellipses:
                mask  = ellipses_to_mask(ellipses, H, W)
                count = len(ellipses)
            else:
                # Fall back to bounding boxes if CSV missing
                xml_path = os.path.join(ann_dir, name + '.xml')
                boxes    = parse_xml(xml_path) if os.path.exists(xml_path) else []
                mask     = boxes_to_mask(boxes, H, W)
                count    = len(boxes)
        else:
            xml_path = os.path.join(ann_dir, name + '.xml')
            boxes    = parse_xml(xml_path) if os.path.exists(xml_path) else []
            mask     = boxes_to_mask(boxes, H, W)
            count    = len(boxes)

        # Load IR (from _DS.mat or fallback to green channel)
        mat_path = os.path.join(img_dir, base + '_DS.mat')
        ir_img, ir_problem = load_ir_from_mat(mat_path)
        if ir_img is None:
            if strict_ir:
                raise RuntimeError(f'{base}: no IR channel, {ir_problem} [{mat_path}]')
            ir_fallbacks[ir_problem] = ir_fallbacks.get(ir_problem, 0) + 1
            ir_img = rgb[:, :, 1].astype(np.float32)   # green channel proxy
        else:
            # Resize IR to match RGB resolution if needed
            if ir_img.shape[:2] != (H, W):
                ir_img = cv2.resize(ir_img, (W, H), interpolation=cv2.INTER_LINEAR)

        # Simulate thermal sequence
        therm_seq = simulate_thermal_sequence(ir_img, mask, num_frames=num_frames)

        # Save — use base name (drop _RGB suffix) as the sample key
        out_name = base
        cv2.imwrite(os.path.join(out_dir, 'RGB', out_name + '.png'),
                    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        np.save(os.path.join(out_dir, 'Thermal', out_name + '.npy'),
                therm_seq.astype(np.float32))
        cv2.imwrite(os.path.join(out_dir, 'Label', out_name + '.png'), mask)
        with open(os.path.join(out_dir, 'Counts', out_name + '.txt'), 'w') as f:
            f.write(str(count))

        split_list.append(out_name)

    print("Converting training samples...")
    for name in train_names:
        process_one(name, good_train)

    # Same order with and without --val-split, so the simulated noise is the same.
    print("Converting eval samples...")
    for name in val_names:
        process_one(name, good_val)
    for name in test_names:
        process_one(name, good_test)

    if not val_split:
        # Merge val into test (both are small held-out sets)
        good_test = good_val + good_test
        good_val = []

    counts = f"{len(good_train)} train, "
    if val_split:
        counts += f"{len(good_val)} val, "
    print(f"Done: {counts}{len(good_test)} test  (skipped {skipped})")

    n_done = len(good_train) + len(good_val) + len(good_test)
    n_fallback = sum(ir_fallbacks.values())
    print(f"IR channel: {n_done - n_fallback} of {n_done} samples use it, "
          f"{n_fallback} fell back to the RGB green channel")
    for reason, n in sorted(ir_fallbacks.items(), key=lambda item: -item[1]):
        print(f"  [WARN] {n} samples: {reason}")

    if n_done == 0:
        print("[ERROR] No samples converted.")
        sys.exit(1)
    if val_split and not good_val:
        raise RuntimeError('--val-split: none of the validation samples could be converted')

    # Write split files
    with open(os.path.join(out_dir, 'train.txt'), 'w') as f:
        f.write('\n'.join(good_train) + '\n')
    with open(os.path.join(out_dir, 'test.txt'), 'w') as f:
        f.write('\n'.join(good_test) + '\n')
    if val_split:
        with open(old_val, 'w') as f:
            f.write('\n'.join(good_val) + '\n')

    print(f"Output: {out_dir}")

    # Sanity check
    print("\nSample check (first 3 train):")
    for n in good_train[:3]:
        therm = np.load(os.path.join(out_dir, 'Thermal', n + '.npy'))
        lbl   = cv2.imread(os.path.join(out_dir, 'Label', n + '.png'), cv2.IMREAD_GRAYSCALE)
        cnt   = open(os.path.join(out_dir, 'Counts', n + '.txt')).read().strip()
        print(f"  {n}: thermal={therm.shape}  label={lbl.shape}  "
              f"fruit_px={int(lbl.sum())}  apples={cnt}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Convert KFuji RGB-DS to HiddenFruits ThermalSequenceDataset format'
    )
    parser.add_argument('--kfuji-dir',  default='datasets/preprocessed data',
                        help='Path to "preprocessed data/" directory from KFuji zip')
    parser.add_argument('--out-dir',    default='datasets/KFuji_HiddenFruits',
                        help='Output dataset directory')
    parser.add_argument('--num-frames', type=int, default=4,
                        help='Number of simulated thermal frames (T)')
    parser.add_argument('--mask-type', default='ellipse', choices=['box', 'ellipse'],
                        help='GT mask source: ellipse=CSV annotations (tighter), '
                             'box=square_annotations1 XMLs (original)')
    parser.add_argument('--val-split', action='store_true',
                        help="Write the dataset's own validation list to val.txt and leave "
                             'those samples out of test.txt (default: merge them into test.txt)')
    parser.add_argument('--strict-ir', action='store_true',
                        help='Stop if the IR channel of a sample cannot be read, instead of '
                             'using the RGB green channel')
    parser.add_argument('--seed',       type=int, default=42)
    args = parser.parse_args()

    convert(
        kfuji_preprocessed = args.kfuji_dir,
        out_dir            = args.out_dir,
        num_frames         = args.num_frames,
        seed               = args.seed,
        mask_type          = args.mask_type,
        val_split          = args.val_split,
        strict_ir          = args.strict_ir,
    )


if __name__ == '__main__':
    main()
