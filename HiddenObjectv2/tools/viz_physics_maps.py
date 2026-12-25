"""
Generate physics parameter (α, k) map visualizations for the IJCV paper.

Produces a figure showing: RGB | Thermal (t=0) | α map | k map | GT | Prediction
for selected samples from KFuji and FLIR Person datasets.

Usage (from Code/HiddenObjectv2/):
  python tools/viz_physics_maps.py

A Stage 1 checkpoint (s1_epoch_*.pth) holds a trained physics encoder and an untrained
decoder. It is refused unless --allow-stage1 is given; the figure then has the α and k
maps but no prediction column.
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

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE  = os.path.dirname(os.path.abspath(__file__))
_ROOT  = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from dataloader.thermal_sequence_dataset import (
    ThermalSequenceDataset, ThermalSequenceValPre,
)
from tools.inspect_checkpoint import load_model_for_eval
from tools.metrics import IGNORE_LABEL

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 8,
    'figure.dpi': 200,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.spines.left': False,
    'axes.spines.bottom': False,
})

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MASK_CMAP = ListedColormap(['#000000', '#FF4444'])


def make_dataset(data_dir, num_frames=4, split='test', frame_interval=0.1):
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
        'eval_source':    os.path.join(data_dir, f'{split}.txt'
                                       if split == 'test'
                                       else os.path.join(data_dir, 'train.txt')),
        'class_names':    ['background', 'fruit'],
    }
    pre = ThermalSequenceValPre(mean=MEAN.tolist(), std=STD.tolist())
    return ThermalSequenceDataset(setting=setting, split_name='val',
                                  preprocess=pre, num_frames=num_frames,
                                  frame_interval=frame_interval)


def build_model(ckpt_path, backbone='vmamba_tiny', num_frames=4,
                img_h=373, img_w=548, num_classes=2, device='cuda', allow_stage1=False):
    """Returns (model, training stage of the checkpoint or None)."""
    model, cfg = load_model_for_eval(
        ckpt_path, device, passes_times=True, num_classes=num_classes, backbone_type=backbone,
        num_frames=num_frames, img_size=(img_h, img_w), allow_stage1=allow_stage1)
    return model, cfg['stage']


@torch.no_grad()
def extract_physics_maps(model, rgb_t, therm_t, times_t, device='cuda', with_pred=True):
    """Run the physics encoder and, if with_pred, the full model.

    Returns the alpha and k maps and the prediction (None without with_pred)."""
    rgb = rgb_t.to(device)
    therm = therm_t.to(device)
    times = times_t.to(device)

    # Extract physics maps
    alpha_map, k_map, f_phy = model.physics_encoder(therm, rgb, times=times)

    pred = None
    if with_pred:
        seg_out = model(rgb, therm, times=times)
        pred = torch.argmax(seg_out, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    alpha_np = alpha_map.squeeze().cpu().numpy()
    k_np = k_map.squeeze().cpu().numpy()

    return alpha_np, k_np, pred


def visualize_grid(samples_data, out_path, title='Physics Parameter Maps'):
    """Create a grid: RGB | Thermal | α map | k map | GT | Prediction.

    The last column is left out if the samples have no prediction."""
    n = len(samples_data)
    has_pred = samples_data[0]['pred'] is not None
    n_cols = 6 if has_pred else 5
    fig, axes = plt.subplots(n, n_cols, figsize=(14 * n_cols / 6, 1.6 * n + 0.5),
                             gridspec_kw={'hspace': 0.02, 'wspace': 0.05})
    if n == 1:
        axes = axes[np.newaxis, :]

    col_titles = ['RGB', 'Thermal ($t{=}0$)', r'$\hat{\alpha}$ map',
                  r'$\hat{k}$ map', 'Ground Truth', 'Prediction'][:n_cols]

    # Collect global ranges for shared colorbars
    all_alpha = [sd['alpha'] for sd in samples_data]
    all_k = [sd['k_map'] for sd in samples_data]
    alpha_vmin = min(a.min() for a in all_alpha)
    alpha_vmax = max(a.max() for a in all_alpha)
    k_vmin = min(k.min() for k in all_k)
    k_vmax = max(k.max() for k in all_k)

    for i, sd in enumerate(samples_data):
        rgb_raw = sd['rgb_raw']
        therm_raw = sd['therm_raw']
        alpha = sd['alpha']
        k_map = sd['k_map']
        gt = sd['gt']
        pred = sd['pred']

        # Thermal t=0 normalized
        t0 = therm_raw[0] if therm_raw.ndim == 3 else therm_raw
        t0_norm = (t0 - t0.min()) / (t0.max() - t0.min() + 1e-6)

        axes[i, 0].imshow(rgb_raw)
        axes[i, 1].imshow(t0_norm, cmap='inferno')
        im_a = axes[i, 2].imshow(alpha, cmap='viridis', vmin=alpha_vmin, vmax=alpha_vmax)
        im_k = axes[i, 3].imshow(k_map, cmap='plasma', vmin=k_vmin, vmax=k_vmax)
        # Ignored pixels (label 255) stay blank
        axes[i, 4].imshow(np.ma.masked_equal(gt, IGNORE_LABEL), cmap=MASK_CMAP, vmin=0, vmax=1)
        if has_pred:
            axes[i, 5].imshow(pred, cmap=MASK_CMAP, vmin=0, vmax=1)

    for j, t in enumerate(col_titles):
        axes[0, j].set_title(t, fontsize=9, fontweight='bold')

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.subplots_adjust(hspace=0.02, wspace=0.05)
    fig.canvas.draw()

    # Shared colorbars below the alpha and k columns
    for col, im in [(2, im_a), (3, im_k)]:
        pos = axes[-1, col].get_position()
        cbar_ax = fig.add_axes([pos.x0, pos.y0 - 0.025, pos.width, 0.01])
        cb = fig.colorbar(im, cax=cbar_ax, orientation='horizontal')
        cb.ax.tick_params(labelsize=6)

    plt.savefig(out_path, bbox_inches='tight', dpi=200, pad_inches=0.02)
    plt.close()
    print(f'Saved → {out_path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='kfuji',
                        choices=['kfuji', 'flir_person', 'heatpulse', 'lowcontrast'])
    parser.add_argument('--ckpt', default=None, help='Checkpoint path')
    parser.add_argument('--allow-stage1', action='store_true',
                        help='Accept a Stage 1 checkpoint. Only its physics encoder is trained, '
                             'so the figure leaves out the prediction')
    parser.add_argument('--num-samples', type=int, default=4)
    parser.add_argument('--out-dir', default=None)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    # Dataset configs
    configs = {
        'kfuji': {
            'data_dir': os.path.join(_ROOT, 'datasets', 'KFuji_HiddenFruits'),
            'ckpt': os.path.join(_ROOT, 'logs', 'kfuji_vmamba_v5_full', 'ckpt', 's2_epoch_030.pth'),
            'num_frames': 4,
            'backbone': 'vmamba_tiny',
        },
        'flir_person': {
            'data_dir': os.path.join(_ROOT, 'datasets_hr', 'FLIR_ADAS_Person'),
            'ckpt': os.path.join(_ROOT, 'logs', 'exp13_person_baseline_vmamba', 'ckpt', 's2_epoch_030.pth'),
            'num_frames': 4,
            'backbone': 'vmamba_tiny',
        },
        'heatpulse': {
            'data_dir': os.path.join(_ROOT, 'datasets', 'HiddenFruits_HeatPulse_HR'),
            'ckpt': os.path.join(_ROOT, 'logs', 'exp8_heatpulse_vmamba', 'ckpt', 's2_epoch_030.pth'),
            'num_frames': 8,
            'backbone': 'vmamba_tiny',
        },
        'lowcontrast': {
            'data_dir': os.path.join(_ROOT, 'datasets', 'HiddenFruits_LowContrast'),
            'ckpt': os.path.join(_ROOT, 'logs', 'lowcontrast_vmamba_v5', 'ckpt', 's2_epoch_030.pth'),
            'num_frames': 8,
            'backbone': 'vmamba_tiny',
        },
    }

    cfg = configs[args.dataset]
    ckpt_path = args.ckpt or cfg['ckpt']
    data_dir = cfg['data_dir']
    num_frames = cfg['num_frames']

    out_dir = args.out_dir or os.path.join(_ROOT, 'figures_paper')
    os.makedirs(out_dir, exist_ok=True)

    print(f'Dataset: {args.dataset}')
    print(f'Checkpoint: {ckpt_path}')
    print(f'Data dir: {data_dir}')

    # Check checkpoint exists
    # Find best checkpoint
    if not os.path.exists(ckpt_path):
        # Try to find any checkpoint in the log dir
        ckpt_dir = os.path.dirname(ckpt_path)
        if os.path.exists(ckpt_dir):
            ckpts = sorted([f for f in os.listdir(ckpt_dir) if f.endswith('.pth')])
            if ckpts:
                ckpt_path = os.path.join(ckpt_dir, ckpts[-1])
                print(f'Using checkpoint: {ckpt_path}')

    # Build model
    model, stage = build_model(ckpt_path, backbone=cfg['backbone'], num_frames=num_frames,
                               device=args.device, allow_stage1=args.allow_stage1)
    if stage == 1:
        print('Stage 1 checkpoint: only the α and k maps are shown, no prediction.')

    # Build dataset
    ds = make_dataset(data_dir, num_frames=num_frames,
                      frame_interval=model.model_config['thermal_dt'])

    # Select samples (evenly spaced)
    n = min(args.num_samples, len(ds))
    indices = np.linspace(0, len(ds) - 1, n, dtype=int)

    samples_data = []
    for idx in indices:
        sample = ds[idx]
        name = ds.file_names[idx]

        # Load raw RGB
        rgb_path = os.path.join(data_dir, 'RGB', name + '.png')
        if os.path.exists(rgb_path):
            rgb_raw = np.array(Image.open(rgb_path).convert('RGB'))
        else:
            # Denormalize from tensor
            rgb_t = sample['data'].numpy().transpose(1, 2, 0)
            rgb_raw = np.clip((rgb_t * STD + MEAN) * 255, 0, 255).astype(np.uint8)

        # Raw thermal
        therm_path = os.path.join(data_dir, 'Thermal', name + '.npy')
        if os.path.exists(therm_path):
            therm_raw = np.load(therm_path).astype(np.float32)
        else:
            therm_raw = sample['thermal_seq'].numpy()

        # Extract physics maps
        rgb_t = sample['data'].unsqueeze(0)
        therm_t = sample['thermal_seq'].unsqueeze(0)
        alpha, k_map, pred = extract_physics_maps(
            model, rgb_t, therm_t, sample['times'].unsqueeze(0), args.device,
            with_pred=stage != 1)

        # Resize raw images to match the prediction (or, without one, the α map)
        out_h, out_w = (alpha if pred is None else pred).shape
        rgb_raw = np.array(Image.fromarray(rgb_raw).resize((out_w, out_h)))
        gt = sample['label'].numpy().astype(np.uint8)

        samples_data.append({
            'name': name,
            'rgb_raw': rgb_raw,
            'therm_raw': therm_raw,
            'alpha': alpha,
            'k_map': k_map,
            'gt': gt,
            'pred': pred,
        })
        print(f'  [{idx}] {name}: α range [{alpha.min():.3f}, {alpha.max():.3f}], '
              f'k range [{k_map.min():.3f}, {k_map.max():.3f}]')

    out_path = os.path.join(out_dir, f'physics_maps_{args.dataset}.pdf')
    visualize_grid(samples_data, out_path,
                   title=f'Physics Parameter Maps — {args.dataset.upper()}')


if __name__ == '__main__':
    main()
