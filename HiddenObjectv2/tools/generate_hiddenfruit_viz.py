#!/usr/bin/env python3
"""
Generate qualitative visualization for HiddenFruits_Real.

Shows: RGB | Thermal (T=0) | Thermal (T=-1) | Ground Truth | Prediction
for representative test windows.

Usage (from Code/HiddenObjectv2/):
    python tools/generate_hiddenfruit_viz.py --ckpt logs/hiddenfruit_real_seed42/ckpt/best.pth
"""

import os, sys, argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

_HERE  = os.path.dirname(os.path.abspath(__file__))
_ROOT  = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from dataloader.thermal_sequence_dataset import (
    ThermalSequenceDataset, ThermalSequenceValPre,
)
from tools.inspect_checkpoint import load_model_for_eval
from tools.metrics import IGNORE_LABEL

DATA_DIR = os.path.join(_ROOT, 'datasets', 'HiddenFruits_Real')
OUT_DIR  = os.path.join(_ROOT, '..', '..', 'Docs', 'IJCV_SI_HiddenObjects', 'figures')
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD  = np.array([0.229, 0.224, 0.225])


def load_model(ckpt_path, num_frames=8, device='cuda'):
    model, _ = load_model_for_eval(
        ckpt_path, device, passes_times=True, num_classes=2, backbone_type='vmamba_tiny',
        num_frames=num_frames, img_size=(480, 360))
    return model


def make_dataset(num_frames=8, frame_interval=0.1):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    setting = {
        'rgb_root':       os.path.join(DATA_DIR, 'RGB'),
        'rgb_format':     '.png',
        'thermal_root':   os.path.join(DATA_DIR, 'Thermal'),
        'thermal_format': '.npy',
        'gt_root':        os.path.join(DATA_DIR, 'Label'),
        'gt_format':      '.png',
        'transform_gt':   False,
        'count_root':     os.path.join(DATA_DIR, 'Counts'),
        'train_source':   os.path.join(DATA_DIR, 'train.txt'),
        'eval_source':    os.path.join(DATA_DIR, 'test.txt'),
        'class_names':    ['background', 'object'],
    }
    val_pre = ThermalSequenceValPre(mean=mean, std=std)
    return ThermalSequenceDataset(setting, 'val', val_pre, num_frames,
                                  frame_interval=frame_interval)


def predict(model, sample, device):
    rgb   = sample['data'].unsqueeze(0).to(device)
    therm = sample['thermal_seq'].unsqueeze(0).to(device)
    times = sample['times'].unsqueeze(0).to(device)
    label = sample['label'].numpy()
    lH, lW = label.shape
    with torch.no_grad():
        seg_out = model(rgb, therm, times=times)
        if seg_out.shape[-2:] != (lH, lW):
            seg_out = F.interpolate(seg_out, size=(lH, lW),
                                    mode='bilinear', align_corners=False)
        pred = torch.argmax(seg_out, dim=1).squeeze(0).cpu().numpy()
    return pred


def denorm_rgb(rgb_tensor):
    img = rgb_tensor.numpy().transpose(1, 2, 0)
    img = img * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(img, 0, 1)


def thermal_frame(therm_seq, idx, percentile=(1, 99)):
    # therm_seq: [T, H, W] or [C*T, H, W] — take channel 0 of each frame
    # ThermalSequenceValPre produces [T*1, H, W] for single-channel thermal
    T = therm_seq.shape[0]
    frame = therm_seq[idx].numpy() if torch.is_tensor(therm_seq) else therm_seq[idx]
    vmin, vmax = np.percentile(frame, list(percentile))
    return np.clip((frame - vmin) / (vmax - vmin + 1e-8), 0, 1)


def overlay_mask(gray_img_01, mask, color_rgb=(1.0, 0.2, 0.2), alpha=0.50):
    """Overlay binary mask on a grayscale [0,1] image, returning HWC float."""
    base = np.stack([gray_img_01]*3, axis=2)  # HWC
    out  = base.copy()
    for c, col in enumerate(color_rgb):
        out[:, :, c] = np.where(mask > 0,
                                base[:, :, c] * (1-alpha) + col * alpha,
                                base[:, :, c])
    return np.clip(out, 0, 1)


def per_sample_iou(pred, gt):
    """Fruit IoU; pixels labelled 255 are ignored."""
    pred = np.where(gt == IGNORE_LABEL, 0, pred)
    inter = int(((pred == 1) & (gt == 1)).sum())
    union = int(((pred == 1) | (gt == 1)).sum())
    return inter / union if union > 0 else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', default='logs/hiddenfruit_real_seed42/ckpt/best.pth')
    parser.add_argument('--num-frames', type=int, default=8)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--n-samples', type=int, default=6,
                        help='Number of samples to visualise')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    model = load_model(args.ckpt, num_frames=args.num_frames, device=device)
    dataset = make_dataset(num_frames=args.num_frames,
                           frame_interval=model.model_config['thermal_dt'])
    print(f'Test set size: {len(dataset)}')

    # Compute per-sample IoU to select representative examples
    ious, indices = [], []
    for i in range(len(dataset)):
        sample = dataset[i]
        gt     = sample['label'].numpy()
        if (gt == IGNORE_LABEL).all():
            print(f'  {sample["fn"]}: no labelled pixel, left out')
            continue
        pred   = predict(model, sample, device)
        iou    = per_sample_iou(pred, gt)
        ious.append(iou)
        indices.append(i)

    ious = np.array(ious)
    print(f'Mean Fruit IoU: {ious.mean()*100:.1f}%  '
          f'Detect rate: {(ious > 0).mean()*100:.1f}%  n={len(ious)}')

    # Select representative samples: spread across IoU percentiles
    # Pick ~n_samples evenly spaced by IoU rank for diversity
    n = args.n_samples
    sorted_idx = np.argsort(ious)
    # Choose samples from different quintiles: avoid all-low or all-high
    picks = [indices[sorted_idx[int(len(sorted_idx) * q)]] for q in
             np.linspace(0.10, 0.90, n)]

    os.makedirs(OUT_DIR, exist_ok=True)

    nrows = len(picks)
    ncols = 5  # RGB | Thermal T=0 | Thermal T=-1 | GT | Prediction
    col_labels = ['RGB', 'Thermal ($t\\!=\\!0$)', 'Thermal ($t\\!=\\!T{-}1$)',
                  'Ground Truth', 'Prediction']

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(ncols * 2.0, nrows * 1.6 + 0.5),
        gridspec_kw={'hspace': 0.04, 'wspace': 0.04},
        squeeze=False,
    )

    plt.rcParams.update({'font.size': 8})

    for row_i, idx in enumerate(picks):
        sample = dataset[idx]
        pred   = predict(model, sample, device)
        gt     = sample['label'].numpy()
        iou    = per_sample_iou(pred, gt)

        rgb_img  = denorm_rgb(sample['data'])           # HWC [0,1]
        therm    = sample['thermal_seq']                 # [T, H, W]
        T        = therm.shape[0]
        t0_img   = thermal_frame(therm, 0)              # HW [0,1]
        tN_img   = thermal_frame(therm, T-1)            # HW [0,1]

        # GT and pred overlays on last thermal frame
        gt_overlay   = overlay_mask(tN_img, np.where(gt == IGNORE_LABEL, 0, gt),
                                    color_rgb=(0.1, 0.9, 0.1))
        pred_overlay = overlay_mask(tN_img, pred, color_rgb=(1.0, 0.15, 0.15))

        imgs = [rgb_img, t0_img, tN_img, gt_overlay, pred_overlay]

        for col_j, (ax, img) in enumerate(zip(axes[row_i], imgs)):
            if img.ndim == 2:
                ax.imshow(img, cmap='inferno', vmin=0, vmax=1, aspect='auto',
                          interpolation='bilinear')
            else:
                ax.imshow(img, aspect='auto', interpolation='bilinear')
            ax.axis('off')
            if row_i == 0:
                ax.set_title(col_labels[col_j], fontsize=8.5, fontweight='bold',
                             pad=3)

    plt.tight_layout()

    out_path = os.path.join(OUT_DIR, 'hiddenfruit_real_qualitative.pdf')
    fig.savefig(out_path, dpi=200, bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)
    print(f'Saved: {out_path}')


if __name__ == '__main__':
    main()
