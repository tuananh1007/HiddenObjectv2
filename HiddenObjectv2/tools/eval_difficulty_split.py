"""
Difficulty-Based Split Analysis — Cooling-Rate Baseline vs Learned Model

Ranks test images by how well the trivial cooling-rate baseline performs
on each one (per-image mIoU), then splits into Easy/Hard subsets and
evaluates the trained model on each.  This reveals WHERE the learned model
earns its advantage over the trivial baseline.

Steps:
  1. Sweep global optimal cooling-rate threshold τ* on all test pixels
  2. Apply τ* per-image → per-image baseline mIoU
  3. Rank images, split at median and bottom-25%
  4. Load trained model, run inference per-image
  5. Compute model mIoU on Easy / Hard subsets separately
  6. Print comparison table

Pixels labelled 255 are ignored; every other non-zero label counts as fruit.

Usage (from Code/HiddenObjectv2/):
    conda run -n hiddenfruit python tools/eval_difficulty_split.py \
        --data-dir datasets/KFuji_HiddenFruits \
        --checkpoint logs/kfuji_vmamba_v6_trueGT/ckpt/best.pth \
        --gpu 0

The backbone, image size and number of frames are those stored in the checkpoint. For a
checkpoint without stored settings (model_config) they are vmamba_tiny (or the stub, if the
weights are its), 373 x 548 and 4 frames, unless --backbone, --img-h, --img-w or
--num-frames say otherwise.
"""

import os
import os.path as osp
import sys
import argparse
import numpy as np
from PIL import Image

_HERE = osp.dirname(osp.abspath(__file__))
_ROOT = osp.abspath(osp.join(_HERE, '..'))
sys.path.insert(0, _ROOT)

from tools.metrics import IGNORE_LABEL


# ── Trivial baseline helpers (reused from eval_trivial_baseline.py) ──────

def load_sample(data_dir, name):
    """Load thermal frames 0 & last + label (0, 1 or 255) for a single sample."""
    therm_path = osp.join(data_dir, 'Thermal', f'{name}.npy')
    thermal = np.load(therm_path, mmap_mode='r')  # [T, H, W]
    frame0 = thermal[0].copy()
    frame_last = thermal[-1].copy()

    label_path = osp.join(data_dir, 'Label', f'{name}.png')
    label = np.array(Image.open(label_path).convert('L'), dtype=np.int32)
    label = np.where(label == IGNORE_LABEL, IGNORE_LABEL, label > 0).astype(np.int32)

    return frame0, frame_last, label


def compute_iou_per_class(preds, labels, num_classes=2):
    """Returns (mIoU, [IoU_bg, IoU_fruit]); pixels labelled 255 are ignored."""
    keep = labels != IGNORE_LABEL
    preds, labels = preds[keep], labels[keep]
    ious = []
    for c in range(num_classes):
        tp = np.sum((preds == c) & (labels == c))
        fn = np.sum((preds != c) & (labels == c))
        fp = np.sum((preds == c) & (labels != c))
        denom = tp + fn + fp
        ious.append(tp / denom if denom > 0 else float('nan'))
    miou = float(np.nanmean(ious))
    return miou, ious


def sweep_global_threshold(all_cooling_flat, all_labels_flat, n_steps=500):
    """Find oracle-optimal global threshold on concatenated pixels."""
    keep = all_labels_flat != IGNORE_LABEL
    all_cooling_flat, all_labels_flat = all_cooling_flat[keep], all_labels_flat[keep]
    sig_min = float(np.min(all_cooling_flat))
    sig_max = float(np.max(all_cooling_flat))
    thresholds = np.linspace(sig_min, sig_max, n_steps)

    n_pos = int(np.sum(all_labels_flat == 1))
    n_neg = int(np.sum(all_labels_flat == 0))
    sig_pos = np.sort(all_cooling_flat[all_labels_flat == 1])
    sig_neg = np.sort(all_cooling_flat[all_labels_flat == 0])

    best_miou, best_tau = -1.0, None
    for tau in thresholds:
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
            best_tau = float(tau)

    return best_tau, best_miou


def apply_threshold_per_image(cooling, label, tau):
    """Apply a fixed threshold to a single image, return per-image mIoU."""
    pred = (cooling > tau).astype(np.int32)
    return compute_iou_per_class(pred.ravel(), label.ravel())


# ── Model inference helpers ──────────────────────────────────────────────

def load_model(checkpoint_path, device, backbone=None, temporal_pcaf=None, num_frames=None,
               img_h=None, img_w=None):
    """Rebuild the model of a checkpoint. None for a setting: as stored in the checkpoint,
    or the default of the module docstring if it stores none.

    Returns (model, (img_h, img_w), num_frames)."""
    import torch
    from tools.inspect_checkpoint import get_state_dict, load_model_for_eval

    ckpt = torch.load(checkpoint_path, map_location='cpu')
    state, _ = get_state_dict(ckpt)
    stored = ckpt.get('model_config')
    if stored is None:
        is_stub = any(k.endswith('backbone.stages.0.0.weight') for k in state)
        stored = {'backbone_type': 'stub' if is_stub else 'vmamba_tiny',
                  'num_frames': 4, 'img_size': (373, 548)}
    img_size = (img_h or stored['img_size'][0], img_w or stored['img_size'][1])
    model, cfg = load_model_for_eval(
        checkpoint_path, device, passes_times=True, num_classes=2,
        backbone_type=backbone or stored['backbone_type'],
        num_frames=num_frames or stored.get('num_frames') or stored['num_temporal_frames'],
        img_size=img_size, temporal_pcaf=temporal_pcaf)
    return model, cfg['img_size'], cfg['num_frames']


def load_val_dataset(data_dir, num_frames=4, test_file=None, frame_interval=0.1):
    """Build validation dataset pointing at the right split.

    frame_interval: seconds between frames, for samples without a Times/ file."""
    from dataloader.thermal_sequence_dataset import (
        ThermalSequenceDataset, ThermalSequenceValPre,
    )

    setting = {
        'rgb_root':       osp.join(data_dir, 'RGB'),
        'rgb_format':     '.png',
        'thermal_root':   osp.join(data_dir, 'Thermal'),
        'thermal_format': '.npy',
        'gt_root':        osp.join(data_dir, 'Label'),
        'gt_format':      '.png',
        'transform_gt':   False,
        'count_root':     osp.join(data_dir, 'Counts'),
        'train_source':   osp.join(data_dir, 'train.txt'),
        'eval_source':    test_file or osp.join(data_dir, 'test.txt'),
        'class_names':    ['background', 'fruit'],
    }

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    preprocess = ThermalSequenceValPre(mean=mean, std=std)

    dataset = ThermalSequenceDataset(
        setting, 'val', preprocess, num_frames, frame_interval=frame_interval,
    )
    return dataset


def model_predict_per_image(model, dataset, names, device, val_hw=None):
    """Run model inference and return dict {name: pred_cls}."""
    import torch
    import torch.nn.functional as F

    preds = {}
    names_set = set(names)
    print(f'  Running model inference on {len(dataset)} images...')
    with torch.no_grad():
        for i in range(len(dataset)):
            sample = dataset[i]
            fn = sample['fn']
            if fn not in names_set:
                continue

            rgb = sample['data'].unsqueeze(0).to(device)
            therm = sample['thermal_seq'].unsqueeze(0).to(device)
            times = sample['times'].unsqueeze(0).to(device)
            label_shape = sample['label'].numpy().shape

            # Resize to training resolution (same as validate() in train_synthetic.py)
            if val_hw is not None:
                rgb   = F.interpolate(rgb,   size=val_hw, mode='bilinear', align_corners=False)
                therm = F.interpolate(therm, size=val_hw, mode='bilinear', align_corners=False)

            with torch.backends.cudnn.flags(benchmark=False):
                seg_out = model(rgb, therm, times=times)

            # Resize back to label resolution
            if seg_out.shape[-2:] != label_shape:
                seg_out = F.interpolate(
                    seg_out, size=label_shape,
                    mode='bilinear', align_corners=False,
                )
            pred_cls = seg_out.argmax(1).squeeze(0).cpu().numpy()
            preds[fn] = pred_cls

            if len(preds) % 50 == 0:
                print(f'    {len(preds)}/{len(names)} done...')

    return preds


# ── Subset evaluation ────────────────────────────────────────────────────

def eval_subset(names, baseline_preds, model_preds, labels):
    """Compute aggregate mIoU for baseline and model on a subset of names."""
    bl_all_p, bl_all_l = [], []
    md_all_p, md_all_l = [], []

    for name in names:
        lbl = labels[name].ravel()
        bl_all_p.append(baseline_preds[name].ravel())
        bl_all_l.append(lbl)
        md_all_p.append(model_preds[name].ravel())
        md_all_l.append(lbl)

    bl_p = np.concatenate(bl_all_p)
    bl_l = np.concatenate(bl_all_l)
    md_p = np.concatenate(md_all_p)
    md_l = np.concatenate(md_all_l)

    bl_miou, bl_cls = compute_iou_per_class(bl_p, bl_l)
    md_miou, md_cls = compute_iou_per_class(md_p, md_l)
    return bl_miou, bl_cls, md_miou, md_cls


# ── Main ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Difficulty-based split: trivial baseline vs model')
    parser.add_argument('--data-dir', required=True,
                        help='Dataset root (e.g. datasets/KFuji_HiddenFruits)')
    parser.add_argument('--checkpoint', required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--test-file', default=None,
                        help='Override test split file')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU device ID')
    parser.add_argument('--backbone', default=None,
                        choices=['stub', 'vmamba_tiny', 'vmamba_small'],
                        help='Backbone of the checkpoint (default: as stored in it)')
    parser.add_argument('--num-frames', type=int, default=None,
                        help='Thermal frames per sample (default: as stored in the checkpoint, else 4)')
    parser.add_argument('--img-h', type=int, default=None,
                        help='Input height (default: as stored in the checkpoint, else 373)')
    parser.add_argument('--img-w', type=int, default=None,
                        help='Input width (default: as stored in the checkpoint, else 548)')
    parser.add_argument('--n-steps', type=int, default=500,
                        help='Threshold sweep steps')
    args = parser.parse_args()

    if not osp.isabs(args.data_dir):
        args.data_dir = osp.join(_ROOT, args.data_dir)
    if args.checkpoint and not osp.isabs(args.checkpoint):
        args.checkpoint = osp.join(_ROOT, args.checkpoint)
    if args.test_file and not osp.isabs(args.test_file):
        args.test_file = osp.join(_ROOT, args.test_file)

    split_file = args.test_file or osp.join(args.data_dir, 'test.txt')
    with open(split_file) as f:
        names = [line.strip() for line in f if line.strip()]

    print(f'Dataset:    {args.data_dir}')
    print(f'Split:      {split_file} ({len(names)} samples)')
    print(f'Checkpoint: {args.checkpoint}')
    print()

    # ── Step 1: Load all thermal data ────────────────────────────────────
    print('Step 1: Loading thermal data + labels...')
    per_image = {}  # name → (cooling, label)
    all_cooling_flat, all_labels_flat = [], []

    for i, name in enumerate(names):
        frame0, frame_last, label = load_sample(args.data_dir, name)
        if (label == IGNORE_LABEL).all():
            print(f'  {name}: no labelled pixel, left out')
            continue
        cooling = frame0 - frame_last
        per_image[name] = (cooling, label)
        all_cooling_flat.append(cooling.ravel())
        all_labels_flat.append(label.ravel())
        if (i + 1) % 100 == 0:
            print(f'  {i + 1}/{len(names)} loaded...')

    names = [n for n in names if n in per_image]
    all_cooling_flat = np.concatenate(all_cooling_flat)
    all_labels_flat = np.concatenate(all_labels_flat)
    print(f'  {len(names)} samples, {len(all_cooling_flat):,} pixels total')
    print()

    # ── Step 2: Find global optimal threshold ────────────────────────────
    print('Step 2: Sweeping global cooling-rate threshold...')
    tau_star, global_miou = sweep_global_threshold(
        all_cooling_flat, all_labels_flat, args.n_steps,
    )
    print(f'  τ* = {tau_star:.3f} C   global mIoU = {global_miou * 100:.2f}%')
    print()

    # ── Step 3: Per-image baseline mIoU ──────────────────────────────────
    print('Step 3: Computing per-image baseline mIoU with τ*...')
    per_image_miou = {}
    baseline_preds = {}
    label_store = {}

    for name in names:
        cooling, label = per_image[name]
        miou, _ = apply_threshold_per_image(cooling, label, tau_star)
        per_image_miou[name] = miou
        baseline_preds[name] = (cooling > tau_star).astype(np.int32)
        label_store[name] = label

    mious = np.array([per_image_miou[n] for n in names])
    print(f'  Per-image baseline mIoU:  mean={np.mean(mious)*100:.2f}%  '
          f'median={np.median(mious)*100:.2f}%  '
          f'min={np.min(mious)*100:.2f}%  max={np.max(mious)*100:.2f}%')
    print()

    # ── Step 4: Rank and split ───────────────────────────────────────────
    print('Step 4: Ranking images by difficulty...')
    sorted_names = sorted(names, key=lambda n: per_image_miou[n])

    n = len(sorted_names)
    n_q1 = n // 4           # bottom 25% = hardest
    n_med = n // 2           # bottom 50%

    hard_25 = set(sorted_names[:n_q1])
    hard_50 = set(sorted_names[:n_med])
    easy_50 = set(sorted_names[n_med:])
    easy_75 = set(sorted_names[n_q1:])

    print(f'  Hard-25%:  {len(hard_25)} images  '
          f'(baseline mIoU ≤ {per_image_miou[sorted_names[n_q1-1]]*100:.2f}%)')
    print(f'  Hard-50%:  {len(hard_50)} images  '
          f'(baseline mIoU ≤ {per_image_miou[sorted_names[n_med-1]]*100:.2f}%)')
    print(f'  Easy-50%:  {len(easy_50)} images  '
          f'(baseline mIoU > {per_image_miou[sorted_names[n_med]]*100:.2f}%)')
    print(f'  Easy-75%:  {len(easy_75)} images')
    print()

    # Print the 10 hardest images
    print('  10 hardest images (lowest baseline mIoU):')
    for name in sorted_names[:10]:
        cooling, label = per_image[name]
        fg_pct = np.mean(label[label != IGNORE_LABEL] > 0) * 100
        print(f'    {name:40s}  mIoU={per_image_miou[name]*100:6.2f}%  '
              f'fg={fg_pct:.1f}%')
    print()

    # ── Step 5: Load model and run inference ─────────────────────────────
    print('Step 5: Loading model and running inference...')
    import torch
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    model, val_hw, num_frames = load_model(
        args.checkpoint, device,
        backbone=args.backbone, num_frames=args.num_frames,
        img_h=args.img_h, img_w=args.img_w,
    )
    dataset = load_val_dataset(args.data_dir, num_frames, args.test_file,
                               frame_interval=model.model_config['thermal_dt'])

    model_preds_dict = model_predict_per_image(
        model, dataset, names, device, val_hw=val_hw,
    )
    print(f'  Model predictions: {len(model_preds_dict)} images')
    print()

    # ── Step 6: Evaluate subsets ─────────────────────────────────────────
    print('Step 6: Evaluating subsets...')
    print()

    subsets = [
        ('All',      names),
        ('Hard-25%', [n for n in sorted_names if n in hard_25]),
        ('Hard-50%', [n for n in sorted_names if n in hard_50]),
        ('Easy-50%', [n for n in sorted_names if n in easy_50]),
        ('Easy-75%', [n for n in sorted_names if n in easy_75]),
    ]

    print('=' * 95)
    print(f'{"Subset":<12} {"N":>5}  '
          f'{"BL mIoU":>8} {"BL IoU_bg":>10} {"BL IoU_fr":>10}  '
          f'{"Model mIoU":>10} {"Mod IoU_bg":>10} {"Mod IoU_fr":>10}  '
          f'{"Δ mIoU":>8}')
    print('-' * 95)

    for label, subset_names in subsets:
        bl_miou, bl_cls, md_miou, md_cls = eval_subset(
            subset_names, baseline_preds, model_preds_dict, label_store,
        )
        delta = (md_miou - bl_miou) * 100
        print(f'{label:<12} {len(subset_names):>5}  '
              f'{bl_miou*100:>7.2f}% {bl_cls[0]*100:>9.2f}% {bl_cls[1]*100:>9.2f}%  '
              f'{md_miou*100:>9.2f}% {md_cls[0]*100:>9.2f}% {md_cls[1]*100:>9.2f}%  '
              f'{delta:>+7.2f} pp')

    print('-' * 95)
    print()

    # ── Step 7: Per-image model mIoU distribution ────────────────────────
    print('Per-image model mIoU on Hard-25% subset:')
    for name in sorted_names[:n_q1]:
        bl_m = per_image_miou[name]
        if name in model_preds_dict:
            md_m, _ = compute_iou_per_class(
                model_preds_dict[name].ravel(), label_store[name].ravel(),
            )
            delta = (md_m - bl_m) * 100
            print(f'  {name:40s}  BL={bl_m*100:6.2f}%  Model={md_m*100:6.2f}%  '
                  f'Δ={delta:+6.2f} pp')

    # ── Write split files for reproducibility ────────────────────────────
    split_dir = osp.join(args.data_dir, 'splits_difficulty')
    os.makedirs(split_dir, exist_ok=True)

    for tag, subset_names in [('hard25', [n for n in sorted_names if n in hard_25]),
                               ('hard50', [n for n in sorted_names if n in hard_50]),
                               ('easy50', [n for n in sorted_names if n in easy_50]),
                               ('easy75', [n for n in sorted_names if n in easy_75])]:
        path = osp.join(split_dir, f'{tag}.txt')
        with open(path, 'w') as f:
            f.write('\n'.join(subset_names) + '\n')
        print(f'  Saved: {path} ({len(subset_names)} samples)')

    print()
    print('Done.')


if __name__ == '__main__':
    main()
