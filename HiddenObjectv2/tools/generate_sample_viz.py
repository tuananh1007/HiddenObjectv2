"""
Generate sample input/prediction visualization figures for the combined report.

Produces:
  report_combined/figures/fig7_synthetic_samples.png
  report_combined/figures/fig8_real_samples.png

Each figure shows a grid: RGB | Thermal (t=0) | Thermal decay (t3−t0) | GT mask | Predicted mask | Overlay

Usage (from Code/HiddenObjectv2/):
  conda run -n hiddenfruit python tools/generate_sample_viz.py
"""

import os, sys, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE  = os.path.dirname(os.path.abspath(__file__))
_ROOT  = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from models.encoders.physics_encoder import PhysicsEncoder
from models.fusion.pcaf              import MultiScalePCAF
from models.decoders.physics_decoder import PhysicsDecoder
from dataloader.thermal_sequence_dataset import (
    ThermalSequenceDataset, ThermalSequenceValPre,
)

FIG_DIR = os.path.join(_ROOT, 'report_combined', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9,
    'figure.dpi': 150,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.spines.left': False,
    'axes.spines.bottom': False,
})

# Custom colormap for masks
MASK_CMAP = ListedColormap(['#000000', '#FF4444'])   # black bg, red fruit

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class StubBackbone(nn.Module):
    CHANNELS = (64, 128, 256, 512)
    def __init__(self):
        super().__init__()
        in_ch, stages = 6, []
        for out_ch in self.CHANNELS:
            stages.append(nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1),
                nn.BatchNorm2d(out_ch), nn.SiLU(inplace=True),
            ))
            in_ch = out_ch
        self.stages = nn.ModuleList(stages)

    def forward(self, rgb, modal_x):
        if modal_x.shape[1] == 1:
            modal_x = modal_x.expand(-1, 3, -1, -1)
        x = torch.cat([rgb, modal_x], dim=1)
        feats = []
        for s in self.stages:
            x = s(x); feats.append(x)
        return feats


class FullModel(nn.Module):
    def __init__(self, img_size, num_frames=4):
        super().__init__()
        self.physics_encoder = PhysicsEncoder(
            hidden_dim=64, out_dim=64, num_temporal_frames=num_frames)
        self.backbone = StubBackbone()
        vis_ch = list(StubBackbone.CHANNELS)
        self.pcaf = MultiScalePCAF(
            physics_dim=64, vision_dims=list(reversed(vis_ch)),
            fused_dims=[128] * 4, num_heads=4,
        )
        self.decoder = PhysicsDecoder(
            in_channels_list=[128] * 4, phy_dim=64,
            num_classes=2, decoder_dim=128, img_size=img_size,
        )

    def forward(self, rgb, therm):
        _, _, f_phy = self.physics_encoder(therm, rgb)
        t_frame = therm.mean(1, keepdim=True).expand(-1, 3, -1, -1)
        vis = self.backbone(rgb, t_frame)
        fused = self.pcaf(f_phy, list(reversed(vis)))
        seg_out, _, _, _ = self.decoder(fused, f_phy)
        return seg_out


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def make_dataset(data_dir, num_frames=4):
    """Build ThermalSequenceDataset (val split) for a given directory."""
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
        'class_names':    ['background', 'fruit'],
    }
    pre = ThermalSequenceValPre(mean=MEAN.tolist(), std=STD.tolist())
    return ThermalSequenceDataset(setting=setting, split_name='val',
                                  preprocess=pre, num_frames=num_frames)


def load_by_name(dataset, name):
    """Fetch a sample from dataset by filename, return raw RGB/thermal too."""
    # Find index
    idx = dataset.file_names.index(name)
    sample = dataset[idx]
    # Also load raw RGB and thermal for display (before normalization)
    rgb_raw  = np.array(Image.open(
        os.path.join(dataset.rgb_root, name + dataset.rgb_format)
    ).convert('RGB'), dtype=np.uint8)
    therm_raw = np.load(
        os.path.join(dataset.thermal_root, name + '.npy')
    ).astype(np.float32)
    lbl_raw   = sample['label'].numpy().astype(np.uint8)
    return dict(
        name=name,
        rgb_raw=rgb_raw,
        therm_raw=therm_raw,
        lbl=lbl_raw,
        rgb_t=sample['data'].unsqueeze(0),
        therm_t=sample['thermal_seq'].unsqueeze(0),
    )


@torch.no_grad()
def predict(model, sample, device):
    rgb_t   = sample['rgb_t'].to(device)
    therm_t = sample['therm_t'].to(device)
    logits  = model(rgb_t, therm_t)                # 1×2×H×W
    pred    = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
    prob    = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()   # H×W fruit prob
    return pred, prob


# ---------------------------------------------------------------------------
# Visualisation helper
# ---------------------------------------------------------------------------

def thermal_display(therm_raw):
    """Return a single thermal frame (t=0, normalised to [0,1]) suitable for imshow."""
    t = therm_raw[0]
    return (t - t.min()) / (t.max() - t.min() + 1e-6)


def thermal_decay(therm_raw):
    """t3 − t0 decay map, normalised."""
    d = therm_raw[3] - therm_raw[0]
    return (d - d.min()) / (d.max() - d.min() + 1e-6)


def overlay(rgb_raw, pred):
    """Blend prediction mask on RGB."""
    out = rgb_raw.copy().astype(np.float32)
    mask = pred.astype(bool)
    out[mask] = out[mask] * 0.45 + np.array([255, 60, 60], dtype=np.float32) * 0.55
    return np.clip(out, 0, 255).astype(np.uint8)


def make_figure(samples_data, title, outpath, ncols=6):
    """
    samples_data: list of dicts with keys:
      rgb_raw, therm_raw, lbl, pred, prob, name
    Columns: RGB | Thermal t=0 | Thermal decay | Ground Truth | Prediction | Overlay
    """
    n = len(samples_data)
    col_titles = ['RGB Input', 'Thermal (t₀)', 'Thermal Decay\n(t₃ − t₀)', 'Ground Truth', 'Prediction\n(CNN Stub)', 'Overlay']

    fig, axes = plt.subplots(n, ncols, figsize=(ncols * 2.6, n * 2.5 + 0.6))
    if n == 1:
        axes = [axes]

    fig.suptitle(title, fontsize=13, fontweight='bold', y=1.01)

    for row, d in enumerate(samples_data):
        rgb   = d['rgb_raw']
        therm = d['therm_raw']
        lbl   = d['lbl']
        pred  = d['pred']

        t0_img     = thermal_display(therm)
        decay_img  = thermal_decay(therm)
        ov_img     = overlay(rgb, pred)

        # Compute per-sample IoU for annotation
        tp = np.sum((pred == 1) & (lbl == 1))
        fn = np.sum((pred != 1) & (lbl == 1))
        fp = np.sum((pred == 1) & (lbl != 1))
        iou = tp / (tp + fn + fp + 1e-6) * 100

        imgs = [rgb, t0_img, decay_img, lbl, pred, ov_img]
        cmaps = [None, 'inferno', 'RdBu_r', MASK_CMAP, MASK_CMAP, None]
        vmins = [None, None, None, 0, 0, None]
        vmaxs = [None, None, None, 1, 1, None]

        for col, (img, cmap, vmin, vmax) in enumerate(zip(imgs, cmaps, vmins, vmaxs)):
            ax = axes[row][col]
            if cmap is None:
                ax.imshow(img)
            else:
                ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
            ax.axis('off')
            if row == 0:
                ax.set_title(col_titles[col], fontsize=9, fontweight='bold', pad=4)

        # Row label
        short_name = d['name'].replace('BD', 'BD').replace('_inf_', '\n_inf_').replace('_sup_', '\n_sup_')
        axes[row][0].set_ylabel(f"{d['name']}\nmIoU={iou:.1f}%",
                                fontsize=7.5, labelpad=4, rotation=0,
                                ha='right', va='center')

    # Legend for masks
    patch_bg   = mpatches.Patch(color='black',  label='Background')
    patch_fruit= mpatches.Patch(color='#FF4444', label='Fruit')
    fig.legend(handles=[patch_bg, patch_fruit], loc='lower center',
               ncol=2, fontsize=9, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(rect=[0, 0.02, 1, 1])
    fig.savefig(outpath, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {outpath}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # -----------------------------------------------------------------------
    # (A) Synthetic data — model trained on HiddenFruits_SynTrain (120×160)
    # -----------------------------------------------------------------------
    SYN_DIR   = os.path.join(_ROOT, 'datasets', 'HiddenFruits_SynTrain')
    SYN_CKPT  = os.path.join(_ROOT, 'logs', 'synthetic_20260313_012014', 'ckpt', 'best.pth')
    SYN_IMG_H, SYN_IMG_W = 120, 160

    print('\n--- Loading synthetic model ---')
    syn_model = FullModel(img_size=(SYN_IMG_H, SYN_IMG_W), num_frames=4).to(device)
    ckpt = torch.load(SYN_CKPT, map_location=device)
    key  = 'model_state' if 'model_state' in ckpt else 'state_dict'
    syn_model.load_state_dict(ckpt[key], strict=False)
    syn_model.eval()
    print('Synthetic model loaded.')

    # Pick 4 synthetic test samples: dense, mid, sparse, multi-cluster
    syn_ds    = make_dataset(SYN_DIR, num_frames=4)
    syn_names = ['test_0005', 'test_0026', 'test_0008', 'test_0038']

    syn_data = []
    for name in syn_names:
        s = load_by_name(syn_ds, name)
        pred, prob = predict(syn_model, s, device)
        s['pred'] = pred
        s['prob'] = prob
        syn_data.append(s)

    make_figure(
        syn_data,
        title='Synthetic Dataset — Sample Inputs & Predictions\n(CNN Stub, 99.90% mIoU on HiddenFruits_SynTrain test set)',
        outpath=os.path.join(FIG_DIR, 'fig7_synthetic_samples.png'),
    )

    # -----------------------------------------------------------------------
    # (B) Real KFuji data — v5 CNN Stub (best real model)
    # -----------------------------------------------------------------------
    REAL_DIR  = os.path.join(_ROOT, 'datasets', 'KFuji_HiddenFruits_Ellipse')
    REAL_CKPT = os.path.join(_ROOT, 'logs', 'synthetic_20260316_171444', 'ckpt', 'best.pth')
    REAL_IMG_H, REAL_IMG_W = 373, 548

    print('\n--- Loading real-data model (v5 CNN Stub) ---')
    real_model = FullModel(img_size=(REAL_IMG_H, REAL_IMG_W), num_frames=4).to(device)
    ckpt = torch.load(REAL_CKPT, map_location=device)
    key  = 'model_state' if 'model_state' in ckpt else 'state_dict'
    real_model.load_state_dict(ckpt[key], strict=False)
    real_model.eval()
    print('Real model loaded.')

    # Pick 4 KFuji test samples with varied fruit density
    real_ds    = make_dataset(REAL_DIR, num_frames=4)
    real_names = [
        'BD11_sup_201710_046_04',   # ~56% fruit — dense scene
        'BD04_inf_201724_055_04',   # ~39% fruit — mid density
        'BD12_inf_201711_008_09',   # ~36% fruit — mixed
        'BD12_inf_201711_095_02',   # ~39% fruit — lower canopy
    ]

    real_data = []
    for name in real_names:
        s = load_by_name(real_ds, name)
        pred, prob = predict(real_model, s, device)
        s['pred'] = pred
        s['prob'] = prob
        real_data.append(s)

    make_figure(
        real_data,
        title='KFuji Real Dataset — Sample Inputs & Predictions\n(v5 CNN Stub, 99.81% mIoU on KFuji_HiddenFruits_Ellipse test set)',
        outpath=os.path.join(FIG_DIR, 'fig8_real_samples.png'),
    )

    print('\nDone.')


if __name__ == '__main__':
    main()
