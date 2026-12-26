"""
Generate qualitative comparison figures for IJCV manuscript.

Produces multi-column comparison grids:
  RGB | Thermal (frame 0) | Ground Truth | Prediction

Scenarios:
  1. KFuji VMamba — high-SNR fruit detection
  2. Occluded fruits — RGB-only vs physics-guided (core claim)
  3. FLIR Person — cross-material generalization
  4. CART — domain boundary success

Pixels labelled 255 are not labelled: they are gray in the ground truth and prediction
panels, so that they read neither as background nor as a wrong detection.

Usage (from Code/HiddenObjectv2/):
    python tools/generate_qualitative_figures.py
"""

import os, sys, argparse
import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image

_HERE  = os.path.dirname(os.path.abspath(__file__))
_ROOT  = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

import importlib.util
_spec2 = importlib.util.spec_from_file_location(
    'train_rgb_baseline', os.path.join(_HERE, 'train_rgb_baseline.py'))
_rgb = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(_rgb)
RGBUNet = _rgb.RGBUNet
RGBDeepLabV3Plus = _rgb.RGBDeepLabV3Plus

from dataloader.thermal_sequence_dataset import (
    ThermalSequenceDataset, ThermalSequenceValPre,
)
from tools.inspect_checkpoint import load_model_for_eval
from tools.metrics import IGNORE_LABEL

OUT_DIR = os.path.join(_ROOT, '..', '..', 'Docs', 'IJCV_SI_HiddenObjects', 'figures')

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD  = np.array([0.229, 0.224, 0.225])

# Overlay colors
PRED_CMAP = ListedColormap(['none', '#FF4444AA'])  # red overlay for predicted
GT_CMAP   = ListedColormap(['none', '#44FF44AA'])   # green overlay for GT


def load_model(ckpt_path, backbone='vmamba_tiny', num_frames=8,
               img_h=373, img_w=548, device='cuda'):
    """Load a SyntheticModel checkpoint."""
    model, _ = load_model_for_eval(
        ckpt_path, device, passes_times=True, num_classes=2, backbone_type=backbone,
        num_frames=num_frames, img_size=(img_h, img_w))
    return model


def load_rgb_model(ckpt_path, device='cuda'):
    """Load an RGB-only UNet checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device)
    model = RGBUNet(num_classes=2).to(device)
    model.load_state_dict(ckpt['model_state'], strict=True)
    model.eval()
    return model


def load_deeplabv3p_model(ckpt_path, device='cuda'):
    """Load an RGB-only DeepLabv3+ checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device)
    model = RGBDeepLabV3Plus(num_classes=2).to(device)
    model.load_state_dict(ckpt['model_state'], strict=True)
    model.eval()
    return model


def make_dataset(data_dir, model, split='test', num_frames=8):
    """Create a validation dataset for one model of load_model(): samples without a
    Times/ file get the frame spacing that model was trained with."""
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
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
        'eval_source':    os.path.join(data_dir, f'{split}.txt'),
        'class_names':    ['background', 'object'],
    }
    val_pre = ThermalSequenceValPre(mean=mean, std=std)
    return ThermalSequenceDataset(setting, 'val', val_pre, num_frames,
                                  frame_interval=model.model_config['thermal_dt'])


def predict(model, sample, device='cuda', is_rgb_only=False):
    """Run inference and return prediction mask."""
    rgb   = sample['data'].unsqueeze(0).to(device)
    label = sample['label'].numpy()
    lH, lW = label.shape

    with torch.no_grad():
        if is_rgb_only:
            seg_out = model(rgb)
        else:
            therm = sample['thermal_seq'].unsqueeze(0).to(device)
            times = sample['times'].unsqueeze(0).to(device)
            seg_out = model(rgb, therm, times=times)
        if seg_out.shape[-2:] != (lH, lW):
            seg_out = F.interpolate(seg_out, size=(lH, lW),
                                    mode='bilinear', align_corners=False)
        pred = torch.argmax(seg_out, dim=1).squeeze(0).cpu().numpy()
    return pred


def denorm_rgb(rgb_tensor):
    """Convert normalized CHW tensor back to HWC uint8 for display."""
    img = rgb_tensor.numpy().transpose(1, 2, 0)  # CHW → HWC
    img = img * IMAGENET_STD + IMAGENET_MEAN
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img


def thermal_to_display(thermal_seq):
    """Convert first frame of thermal sequence to displayable image."""
    frame = thermal_seq[0].numpy() if torch.is_tensor(thermal_seq) else thermal_seq[0]
    # Normalize to 0-1
    vmin, vmax = np.percentile(frame, [2, 98])
    if vmax - vmin < 1e-6:
        vmin, vmax = frame.min(), frame.max()
    frame_norm = np.clip((frame - vmin) / (vmax - vmin + 1e-8), 0, 1)
    return frame_norm


def overlay_mask(rgb_img, mask, color, label, alpha=0.45):
    """Overlay a mask (non-zero = object) on an RGB image. The mask is not shown where
    label is IGNORE_LABEL; those pixels are blended with gray instead."""
    ignored = label == IGNORE_LABEL
    out = rgb_img.astype(np.float32).copy()
    color_rgb = np.array(color[:3], dtype=np.float32)
    for c in range(3):
        out[:, :, c] = np.where((mask > 0) & ~ignored,
                                out[:, :, c] * (1 - alpha) + color_rgb[c] * 255 * alpha,
                                out[:, :, c])
    out[ignored] = out[ignored] * 0.3 + 128 * 0.7
    return np.clip(out, 0, 255).astype(np.uint8)


def make_grid_figure(samples_data, row_labels, col_labels, out_path,
                     figsize_per_cell=(2.2, 1.6)):
    """
    Create a grid figure.
    samples_data: list of lists of images (rows x cols).
                  Each image is either HWC uint8 (RGB) or HW float (grayscale).
    """
    nrows = len(samples_data)
    ncols = len(samples_data[0])
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(figsize_per_cell[0] * ncols,
                                      figsize_per_cell[1] * nrows + 0.4),
                             gridspec_kw={'hspace': 0.02, 'wspace': 0.05},
                             squeeze=False)
    for r in range(nrows):
        for c in range(ncols):
            ax = axes[r][c]
            img = samples_data[r][c]
            if img.ndim == 2:
                ax.imshow(img, cmap='inferno', vmin=0, vmax=1, aspect='auto')
            else:
                ax.imshow(img, aspect='auto')
            ax.axis('off')
            if r == 0:
                ax.set_title(col_labels[c], fontsize=10, fontweight='bold')

    plt.subplots_adjust(hspace=0.02, wspace=0.05)
    plt.savefig(out_path, dpi=200, bbox_inches='tight', pad_inches=0.02)
    plt.close()
    print(f'  Saved: {out_path}')


def generate_kfuji_figure(device):
    """Figure 1: KFuji VMamba — high-SNR fruit detection."""
    print('\n[1/4] KFuji VMamba qualitative results...')
    ckpt = os.path.join(_ROOT, 'logs', 'kfuji_vmamba_v5_full', 'ckpt', 'best.pth')
    data_dir = os.path.join(_ROOT, 'datasets', 'KFuji_HiddenFruits')
    if not os.path.exists(ckpt) or not os.path.isdir(data_dir):
        print('  SKIP: checkpoint or dataset not found')
        return

    model = load_model(ckpt, 'vmamba_tiny', num_frames=8, device=device)
    ds = make_dataset(data_dir, model, num_frames=8)

    # Pick 3 diverse samples (evenly spaced)
    indices = [0, len(ds) // 3, 2 * len(ds) // 3]
    rows = []
    row_labels = []
    for idx in indices:
        sample = ds[idx]
        pred = predict(model, sample, device)
        rgb = denorm_rgb(sample['data'])
        therm = thermal_to_display(sample['thermal_seq'])
        gt = sample['label'].numpy()

        # Overlay prediction on RGB
        pred_overlay = overlay_mask(rgb, pred, [1.0, 0.2, 0.2], gt)
        gt_overlay = overlay_mask(rgb, gt, [0.2, 1.0, 0.2], gt)

        rows.append([rgb, therm, gt_overlay, pred_overlay])
        row_labels.append(sample['fn'][:12])

    col_labels = ['RGB Input', 'Thermal (t=0)', 'Ground Truth', 'Prediction']
    out = os.path.join(OUT_DIR, 'qual_kfuji.pdf')
    make_grid_figure(rows, row_labels, col_labels, out)


def generate_occlusion_figure(device):
    """Figure 2: Occluded fruits — RGB-only baselines vs physics-guided."""
    print('\n[2/4] Occlusion comparison (RGB baselines vs physics)...')
    phys_ckpt  = os.path.join(_ROOT, 'logs', 'exp9_physics_vmamba', 'ckpt', 'best.pth')
    unet_ckpt  = os.path.join(_ROOT, 'logs', 'rgb_unet_occ', 'ckpt', 'best.pth')
    dlv3_ckpt  = os.path.join(_ROOT, 'logs', 'rgb_deeplabv3p_occ', 'ckpt', 'best.pth')
    data_dir   = os.path.join(_ROOT, 'datasets', 'HiddenFruits_HeatPulse_Occ_HR')
    if not os.path.exists(phys_ckpt):
        phys_ckpt = os.path.join(_ROOT, 'logs', 'physics_occ', 'ckpt', 'best.pth')

    missing = []
    if not os.path.exists(phys_ckpt): missing.append('phys')
    if not os.path.exists(unet_ckpt): missing.append('unet')
    if not os.path.isdir(data_dir): missing.append('data')
    if missing:
        print(f'  SKIP: missing {missing}')
        return

    phys_model = load_model(phys_ckpt, 'vmamba_tiny', num_frames=8, device=device)
    unet_model = load_rgb_model(unet_ckpt, device)
    dlv3_model = load_deeplabv3p_model(dlv3_ckpt, device) if os.path.exists(dlv3_ckpt) else None
    ds = make_dataset(data_dir, phys_model, num_frames=8)

    indices = [0, len(ds) // 3, 2 * len(ds) // 3]
    rows = []
    row_labels = []
    for idx in indices:
        sample = ds[idx]
        pred_phys = predict(phys_model, sample, device)
        pred_unet = predict(unet_model, sample, device, is_rgb_only=True)
        rgb = denorm_rgb(sample['data'])
        therm = thermal_to_display(sample['thermal_seq'])
        gt = sample['label'].numpy()

        gt_overlay   = overlay_mask(rgb, gt, [0.2, 1.0, 0.2], gt)
        unet_overlay = overlay_mask(rgb, pred_unet, [1.0, 0.6, 0.0], gt)  # orange
        phys_overlay = overlay_mask(rgb, pred_phys, [1.0, 0.2, 0.2], gt)  # red

        if dlv3_model is not None:
            pred_dlv3 = predict(dlv3_model, sample, device, is_rgb_only=True)
            dlv3_overlay = overlay_mask(rgb, pred_dlv3, [0.8, 0.4, 0.0], gt)  # dark orange
            rows.append([rgb, therm, gt_overlay, unet_overlay, dlv3_overlay, phys_overlay])
        else:
            rows.append([rgb, therm, gt_overlay, unet_overlay, phys_overlay])
        row_labels.append(sample['fn'][:12])

    if dlv3_model is not None:
        col_labels = ['RGB Input', 'Thermal (t=0)', 'Ground Truth',
                      'RGB U-Net', 'RGB DLv3+', 'Ours (Physics)']
    else:
        col_labels = ['RGB Input', 'Thermal (t=0)', 'Ground Truth',
                      'RGB U-Net', 'Ours (Physics)']
    out = os.path.join(OUT_DIR, 'qual_occlusion.pdf')
    make_grid_figure(rows, row_labels, col_labels, out)


def generate_flir_figure(device):
    """Figure 3: FLIR Person — Stub vs VMamba + cross-material generalization."""
    print('\n[3/4] FLIR Person qualitative results...')
    vmamba_person_ckpt = os.path.join(
        _ROOT, 'logs', 'exp13_person_baseline_vmamba', 'ckpt', 'best.pth')
    vmamba_vehicle_ckpt = os.path.join(
        _ROOT, 'logs', 'exp14_vehicle_baseline_vmamba', 'ckpt', 'best.pth')
    stub_person_ckpt = os.path.join(
        _ROOT, 'logs', 'cross_real_baseline_full', 'ckpt', 'best.pth')
    data_dir = os.path.join(_ROOT, 'datasets', 'FLIR_ADAS_Person')

    if not os.path.exists(vmamba_person_ckpt) or not os.path.isdir(data_dir):
        print('  SKIP: VMamba person checkpoint or dataset not found')
        return

    # VMamba in-domain (Person→Person)
    vmamba_person = load_model(vmamba_person_ckpt, 'vmamba_tiny', num_frames=4,
                               img_h=373, img_w=548, device=device)
    # Stub in-domain (Person→Person)
    stub_person = None
    if os.path.exists(stub_person_ckpt):
        stub_person = load_model(stub_person_ckpt, 'stub', num_frames=4,
                                  img_h=373, img_w=548, device=device)
    # VMamba cross-material (Vehicle→Person)
    vmamba_xmat = None
    if os.path.exists(vmamba_vehicle_ckpt):
        vmamba_xmat = load_model(vmamba_vehicle_ckpt, 'vmamba_tiny', num_frames=4,
                                  img_h=373, img_w=548, device=device)

    ds = make_dataset(data_dir, vmamba_person, num_frames=4)
    # The other models may have been trained with another frame spacing
    ds_stub = make_dataset(data_dir, stub_person, num_frames=4) if stub_person else None
    ds_xmat = make_dataset(data_dir, vmamba_xmat, num_frames=4) if vmamba_xmat else None

    indices = [0, len(ds) // 4, len(ds) // 2, 3 * len(ds) // 4]
    rows = []
    row_labels = []
    for idx in indices:
        sample = ds[idx]
        pred_vmamba = predict(vmamba_person, sample, device)
        rgb = denorm_rgb(sample['data'])
        therm = thermal_to_display(sample['thermal_seq'])
        gt = sample['label'].numpy()

        gt_overlay     = overlay_mask(rgb, gt, [0.2, 1.0, 0.2], gt)
        vmamba_overlay = overlay_mask(rgb, pred_vmamba, [1.0, 0.2, 0.2], gt)  # red

        row = [rgb, therm, gt_overlay]
        if stub_person is not None:
            pred_stub = predict(stub_person, ds_stub[idx], device)
            stub_overlay = overlay_mask(rgb, pred_stub, [1.0, 0.6, 0.0], gt)  # orange
            row.append(stub_overlay)
        row.append(vmamba_overlay)
        if vmamba_xmat is not None:
            pred_xmat = predict(vmamba_xmat, ds_xmat[idx], device)
            xmat_overlay = overlay_mask(rgb, pred_xmat, [0.4, 0.4, 1.0], gt)  # blue
            row.append(xmat_overlay)

        rows.append(row)
        row_labels.append(sample['fn'][:16])

    col_labels = ['RGB Input', 'Thermal (t=0)', 'Ground Truth']
    if stub_person is not None:
        col_labels.append('Stub (Per)')
    col_labels.append('VMamba (Per)')
    if vmamba_xmat is not None:
        col_labels.append('VMamba (Veh→Per)')

    out = os.path.join(OUT_DIR, 'qual_flir_person.pdf')
    make_grid_figure(rows, row_labels, col_labels, out)


def generate_cart_figure(device):
    """Figure 4: CART aerial — domain boundary success."""
    print('\n[4/4] CART aerial qualitative results...')
    ckpt = os.path.join(_ROOT, 'logs', 'cart_vmamba', 'ckpt', 'best.pth')
    data_dir = os.path.join(_ROOT, 'datasets', 'CART_HR')
    if not os.path.exists(ckpt) or not os.path.isdir(data_dir):
        print('  SKIP: checkpoint or dataset not found')
        return

    model = load_model(ckpt, 'vmamba_tiny', num_frames=4,
                       img_h=373, img_w=548, device=device)
    ds = make_dataset(data_dir, model, num_frames=4)

    indices = [0, len(ds) // 3, 2 * len(ds) // 3]
    rows = []
    row_labels = []
    for idx in indices:
        sample = ds[idx]
        pred = predict(model, sample, device)
        rgb = denorm_rgb(sample['data'])
        therm = thermal_to_display(sample['thermal_seq'])
        gt = sample['label'].numpy()

        pred_overlay = overlay_mask(rgb, pred, [1.0, 0.2, 0.2], gt)
        gt_overlay = overlay_mask(rgb, gt, [0.2, 1.0, 0.2], gt)

        rows.append([rgb, therm, gt_overlay, pred_overlay])
        row_labels.append(sample['fn'][:16])

    col_labels = ['RGB Input', 'Thermal (t=0)', 'Ground Truth', 'Prediction']
    out = os.path.join(OUT_DIR, 'qual_cart.pdf')
    make_grid_figure(rows, row_labels, col_labels, out)


def main():
    parser = argparse.ArgumentParser(description='Generate qualitative figures')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--figures', default='all',
                        help='Comma-separated: kfuji,occlusion,flir,cart or all')
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    print(f'Output dir: {OUT_DIR}')

    figs = args.figures.split(',') if args.figures != 'all' else \
           ['kfuji', 'occlusion', 'flir', 'cart']

    if 'kfuji' in figs:
        generate_kfuji_figure(device)
    if 'occlusion' in figs:
        generate_occlusion_figure(device)
    if 'flir' in figs:
        generate_flir_figure(device)
    if 'cart' in figs:
        generate_cart_figure(device)

    print('\nDone.')


if __name__ == '__main__':
    main()
