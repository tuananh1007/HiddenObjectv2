"""
Generate failure case analysis for FLIR Person (and optionally IRTPVC).

Produces figures showing successful and failed detections, sorted by IoU.

Usage (from Code/HiddenObjectv2/):
  python tools/viz_failure_cases.py --dataset flir_person
  python tools/viz_failure_cases.py --dataset irtpvc
"""

import os, sys, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image

import torch
import torch.nn.functional as F

_HERE  = os.path.dirname(os.path.abspath(__file__))
_ROOT  = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from models.builder import HiddenObjectsTask2
from dataloader.thermal_sequence_dataset import (
    ThermalSequenceDataset, ThermalSequenceValPre,
)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 8,
    'figure.dpi': 200,
})

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MASK_CMAP = ListedColormap(['#000000', '#FF4444'])


def make_dataset(data_dir, num_frames=4):
    setting = {
        'rgb_root':       os.path.join(data_dir, 'RGB'),
        'rgb_format':     '.png',
        'thermal_root':   os.path.join(data_dir, 'Thermal'),
        'thermal_format': '.npy',
        'gt_root':        os.path.join(data_dir, 'Label'),
        'gt_format':      '.png',
        'transform_gt':   False,
        'count_root':     os.path.join(data_dir, 'Counts'),
        'train_source':   os.path.join(data_dir, 'train.txt'),
        'eval_source':    os.path.join(data_dir, 'test.txt'),
        'class_names':    ['background', 'object'],
    }
    pre = ThermalSequenceValPre(mean=MEAN.tolist(), std=STD.tolist())
    return ThermalSequenceDataset(setting=setting, split_name='val',
                                  preprocess=pre, num_frames=num_frames)


def build_model(ckpt_path, backbone='vmamba_tiny', num_frames=4,
                img_h=373, img_w=548, num_classes=2, device='cuda'):
    from types import SimpleNamespace
    cfg = SimpleNamespace(
        backbone='v1_tiny' if backbone == 'vmamba_tiny' else 'stub',
        image_height=img_h, image_width=img_w,
        num_temporal_frames=num_frames,
        physics_hidden_dim=64, physics_out_dim=64,
        decoder_dim=128, pcaf_num_heads=4,
        num_classes=num_classes,
    )
    model = HiddenObjectsTask2(cfg=cfg, criterion=None)
    ckpt = torch.load(ckpt_path, map_location='cpu')
    state = ckpt if not isinstance(ckpt, dict) else ckpt.get('model_state', ckpt.get('model', ckpt.get('state_dict', ckpt)))
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f'  Loaded checkpoint: {len(missing)} missing, {len(unexpected)} unexpected keys')
    model = model.to(device).eval()
    return model


def compute_iou(pred, gt, cls=1):
    """Compute IoU for a single class."""
    p = (pred == cls)
    g = (gt == cls)
    inter = (p & g).sum()
    union = (p | g).sum()
    if union == 0:
        return 1.0 if inter == 0 else 0.0
    return float(inter) / float(union)


@torch.no_grad()
def evaluate_all(model, dataset, device='cuda'):
    """Run inference on entire dataset, return per-sample metrics."""
    results = []
    for idx in range(len(dataset)):
        sample = dataset[idx]
        name = dataset.file_names[idx]

        rgb_t = sample['data'].unsqueeze(0).to(device)
        therm_t = sample['thermal_seq'].unsqueeze(0).to(device)

        seg_out = model(rgb_t, therm_t)
        pred = torch.argmax(seg_out, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        gt = sample['label'].numpy().astype(np.uint8)

        obj_iou = compute_iou(pred, gt, cls=1)
        bg_iou = compute_iou(pred, gt, cls=0)
        miou = (obj_iou + bg_iou) / 2.0
        detected = obj_iou > 0

        # Compute thermal SNR
        therm_np = sample['thermal_seq'].numpy()
        t_mean = therm_np.mean(axis=0)  # average across frames
        obj_mask = (gt == 1)
        bg_mask = (gt == 0)
        if obj_mask.any() and bg_mask.any():
            snr = abs(t_mean[obj_mask].mean() - t_mean[bg_mask].mean()) / 0.3
        else:
            snr = 0.0

        results.append({
            'idx': idx, 'name': name,
            'obj_iou': obj_iou, 'bg_iou': bg_iou,
            'miou': miou, 'detected': detected,
            'snr': snr, 'pred': pred, 'gt': gt,
        })

        if (idx + 1) % 50 == 0:
            print(f'  Evaluated {idx + 1}/{len(dataset)}')

    return results


def make_failure_figure(results, dataset, data_dir, out_path,
                        n_success=3, n_fail=3):
    """Create figure showing best successes and worst failures."""
    # Sort by object IoU
    sorted_results = sorted(results, key=lambda r: r['obj_iou'])

    # Worst failures (lowest IoU)
    failures = [r for r in sorted_results if r['obj_iou'] < 0.5][:n_fail]
    # Best successes (highest IoU)
    successes = sorted_results[-n_success:][::-1]

    rows = failures + successes
    n = len(rows)

    # Insert a thin spacer row between failures and successes
    n_fail_actual = len(failures)
    has_sep = bool(failures and successes)
    total_rows = n + (1 if has_sep else 0)
    height_ratios = []
    for i in range(total_rows):
        if has_sep and i == n_fail_actual:
            height_ratios.append(0.15)  # spacer row
        else:
            height_ratios.append(1.0)

    fig, all_axes = plt.subplots(total_rows, 5,
                                 figsize=(12, 1.6 * n + 0.5),
                                 gridspec_kw={'hspace': 0.02, 'wspace': 0.05,
                                              'height_ratios': height_ratios})
    if total_rows == 1:
        all_axes = all_axes[np.newaxis, :]

    # Hide spacer row and build axes array without it
    if has_sep:
        for ax in all_axes[n_fail_actual]:
            ax.set_visible(False)
        axes = np.concatenate([all_axes[:n_fail_actual], all_axes[n_fail_actual + 1:]], axis=0)
    else:
        axes = all_axes

    col_titles = ['RGB', 'Thermal ($t{=}0$)', 'Ground Truth', 'Prediction', 'Overlay']

    for i, r in enumerate(rows):
        idx = r['idx']
        sample = dataset[idx]
        name = r['name']

        # Load raw RGB
        rgb_path = os.path.join(data_dir, 'RGB', name + '.png')
        if os.path.exists(rgb_path):
            rgb_raw = np.array(Image.open(rgb_path).convert('RGB'))
        else:
            rgb_t = sample['data'].numpy().transpose(1, 2, 0)
            rgb_raw = np.clip((rgb_t * STD + MEAN) * 255, 0, 255).astype(np.uint8)

        # Thermal
        therm_path = os.path.join(data_dir, 'Thermal', name + '.npy')
        if os.path.exists(therm_path):
            therm_raw = np.load(therm_path).astype(np.float32)
        else:
            therm_raw = sample['thermal_seq'].numpy()

        t0 = therm_raw[0] if therm_raw.ndim == 3 else therm_raw
        t0_norm = (t0 - t0.min()) / (t0.max() - t0.min() + 1e-6)

        gt = r['gt']
        pred = r['pred']

        # Resize for display
        pred_h, pred_w = pred.shape
        rgb_disp = np.array(Image.fromarray(rgb_raw).resize((pred_w, pred_h)))

        # Overlay: green=GT, red=pred, yellow=overlap
        overlay_img = rgb_disp.copy().astype(np.float32)
        gt_mask = (gt == 1)
        pred_mask = (pred == 1)
        # Green for GT only
        gt_only = gt_mask & ~pred_mask
        overlay_img[gt_only] = overlay_img[gt_only] * 0.4 + np.array([60, 255, 60]) * 0.6
        # Red for pred only (false positive)
        pred_only = pred_mask & ~gt_mask
        overlay_img[pred_only] = overlay_img[pred_only] * 0.4 + np.array([255, 60, 60]) * 0.6
        # Yellow for overlap (true positive)
        overlap = gt_mask & pred_mask
        overlay_img[overlap] = overlay_img[overlap] * 0.4 + np.array([255, 255, 60]) * 0.6
        overlay_img = np.clip(overlay_img, 0, 255).astype(np.uint8)

        axes[i, 0].imshow(rgb_disp, aspect='auto')
        axes[i, 1].imshow(t0_norm, cmap='inferno', aspect='auto')
        axes[i, 2].imshow(gt, cmap=MASK_CMAP, vmin=0, vmax=1, aspect='auto')
        axes[i, 3].imshow(pred, cmap=MASK_CMAP, vmin=0, vmax=1, aspect='auto')
        axes[i, 4].imshow(overlay_img, aspect='auto')

        status = 'FAIL' if r['obj_iou'] < 0.5 else 'OK'
        label = f"{status}: IoU={r['obj_iou']:.1%}\nSNR={r['snr']:.3f}"
        color = 'red' if status == 'FAIL' else 'green'
        axes[i, 0].text(-0.02, 0.5, label, fontsize=7, rotation=0,
                        transform=axes[i, 0].transAxes,
                        ha='right', va='center', color=color)

    for j, t in enumerate(col_titles):
        axes[0, j].set_title(t, fontsize=9, fontweight='bold')

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.subplots_adjust(hspace=0.02, wspace=0.05, left=0.08, right=1.0)
    fig.canvas.draw()

    # Add separator line in the spacer row
    if has_sep:
        spacer_pos = all_axes[n_fail_actual, 0].get_position()
        sep_y = spacer_pos.y0 + spacer_pos.height / 2.0
        left_pos = all_axes[n_fail_actual, 0].get_position()
        right_pos = all_axes[n_fail_actual, -1].get_position()
        fig.add_artist(plt.Line2D([left_pos.x0, right_pos.x1], [sep_y, sep_y],
                                   transform=fig.transFigure,
                                   color='gray', linestyle='--', linewidth=0.8))

    plt.savefig(out_path, bbox_inches='tight', dpi=200, pad_inches=0.02)
    plt.close()
    print(f'Saved → {out_path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='flir_person',
                        choices=['flir_person', 'flir_vehicle', 'irtpvc'])
    parser.add_argument('--ckpt', default=None)
    parser.add_argument('--out-dir', default=None)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--n-success', type=int, default=3)
    parser.add_argument('--n-fail', type=int, default=3)
    args = parser.parse_args()

    configs = {
        'flir_person': {
            'data_dir': os.path.join(_ROOT, 'datasets_hr', 'FLIR_ADAS_Person'),
            'ckpt': os.path.join(_ROOT, 'logs', 'exp13_person_baseline_vmamba', 'ckpt', 's2_epoch_030.pth'),
            'num_frames': 4,
        },
        'flir_vehicle': {
            'data_dir': os.path.join(_ROOT, 'datasets_hr', 'FLIR_ADAS_Vehicle'),
            'ckpt': os.path.join(_ROOT, 'logs', 'exp14_vehicle_baseline_vmamba', 'ckpt', 's2_epoch_030.pth'),
            'num_frames': 4,
        },
        'irtpvc': {
            'data_dir': os.path.join(_ROOT, 'datasets', 'IRTPVC_HR'),
            'ckpt': os.path.join(_ROOT, 'logs', 'irtpvc_vmamba', 'ckpt', 's2_epoch_030.pth'),
            'num_frames': 8,
        },
    }

    cfg = configs[args.dataset]
    ckpt_path = args.ckpt or cfg['ckpt']
    data_dir = cfg['data_dir']

    out_dir = args.out_dir or os.path.join(_ROOT, 'figures_paper')
    os.makedirs(out_dir, exist_ok=True)

    # Find best checkpoint
    if not os.path.exists(ckpt_path):
        ckpt_dir = os.path.dirname(ckpt_path)
        if os.path.exists(ckpt_dir):
            ckpts = sorted([f for f in os.listdir(ckpt_dir) if f.endswith('.pth')])
            if ckpts:
                ckpt_path = os.path.join(ckpt_dir, ckpts[-1])

    print(f'Dataset: {args.dataset}')
    print(f'Checkpoint: {ckpt_path}')
    print(f'Data dir: {data_dir}')

    model = build_model(ckpt_path, num_frames=cfg['num_frames'], device=args.device)
    ds = make_dataset(data_dir, num_frames=cfg['num_frames'])

    print(f'Evaluating {len(ds)} samples...')
    results = evaluate_all(model, ds, args.device)

    # Print summary
    ious = [r['obj_iou'] for r in results]
    detect_rate = sum(1 for r in results if r['detected']) / len(results)
    print(f'\nSummary:')
    print(f'  Mean object IoU: {np.mean(ious):.4f}')
    print(f'  Detection rate:  {detect_rate:.1%}')
    print(f'  Failures (IoU=0): {sum(1 for r in results if r["obj_iou"] == 0)}')
    print(f'  Low IoU (<0.3):   {sum(1 for r in results if r["obj_iou"] < 0.3)}')

    # Print worst 10
    sorted_by_iou = sorted(results, key=lambda r: r['obj_iou'])
    print(f'\nWorst 10:')
    for r in sorted_by_iou[:10]:
        print(f'  {r["name"]}: obj_iou={r["obj_iou"]:.4f}, snr={r["snr"]:.4f}')

    out_path = os.path.join(out_dir, f'failure_analysis_{args.dataset}.pdf')
    make_failure_figure(results, ds, data_dir, out_path,
                        n_success=args.n_success, n_fail=args.n_fail)


if __name__ == '__main__':
    main()
