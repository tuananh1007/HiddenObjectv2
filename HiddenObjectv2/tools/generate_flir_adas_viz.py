"""
Generate FLIR ADAS sample visualization for the combined report.

FLIR ADAS v2 is used for Stage 1 physics pre-training only (no segmentation
labels).  This script visualises 4 representative outdoor automotive thermal
frames and the physics encoder's internal representations — demonstrating that
the encoder generalises to a third domain (urban driving) beyond orchards and
pedestrian-surveillance imagery.

Columns:
  Visible (RGB) | Thermal (8-bit → °C) | α map | k map | f_phy (mean) | GT Boxes

GT boxes come from FLIR ADAS v2 COCO annotations (thermal_train/coco.json).
Annotated classes: person, car, bicycle, dog (thermal domain annotations).

Note on single-frame limitation:
  FLIR ADAS provides one thermal frame per scene (no temporal sequence).
  The physics encoder receives the same frame repeated ×4, so ∂T/∂t ≈ 0.
  The α/k maps therefore reflect spatial IR texture (relative emissivity)
  rather than true thermodynamic cooling curves — consistent with the LLVIP
  pretraining limitation.

Usage (from Code/HiddenObjectv2/):
  conda run -n hiddenfruit python tools/generate_flir_adas_viz.py \\
      --flir-dir datasets/FLIR_ADAS_v2 \\
      --out      report_combined/figures/fig10_flir_adas_samples.png
"""

import os
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from PIL import Image

import torch

_HERE  = os.path.dirname(os.path.abspath(__file__))
_ROOT  = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from models.encoders.physics_encoder import PhysicsEncoder

FIG_DIR = os.path.join(_ROOT, 'report_combined', 'figures')
CKPT    = os.path.join(_ROOT, 'logs', 'physics_pretrain_flir_combined', 'physics_encoder.pth')
# Fallback to the LLVIP+KFuji combined checkpoint if FLIR run not yet available
CKPT_FALLBACK = os.path.join(_ROOT, 'logs', 'physics_pretrain_combined', 'physics_encoder.pth')

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
T_MIN, T_MAX = 0.0, 60.0   # FLIR ADAS 8-bit thermal → °C (approx. calibration)

# FLIR ADAS v2 class names (COCO format, 1-indexed in annotations)
FLIR_CLASSES = {1: 'person', 2: 'car', 3: 'bicycle', 17: 'dog'}
CLASS_COLORS = {'person': '#00FF88', 'car': '#FF6622', 'bicycle': '#22AAFF', 'dog': '#FFDD00'}


# ---------------------------------------------------------------------------
# Load physics encoder (prefer FLIR-combined, fall back to LLVIP+KFuji)
# ---------------------------------------------------------------------------

def load_physics_encoder(device):
    ckpt_path = CKPT if os.path.exists(CKPT) else CKPT_FALLBACK
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f'No physics encoder checkpoint found.\n'
            f'  Tried: {CKPT}\n'
            f'  Also:  {CKPT_FALLBACK}\n'
            f'  Run Stage 1 pretraining first:\n'
            f'    bash tools/pretrain_physics_flir_combined.sh'
        )
    print(f'  Loading encoder from: {ckpt_path}')
    enc = PhysicsEncoder(hidden_dim=64, out_dim=64, num_temporal_frames=4).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    if 'model_state' in ckpt:
        state = {k.replace('physics_encoder.', ''): v
                 for k, v in ckpt['model_state'].items()
                 if k.startswith('physics_encoder.')}
    else:
        state = ckpt
    missing, unexpected = enc.load_state_dict(state, strict=False)
    n_all = len(enc.state_dict())
    print(f'  physics_encoder: {n_all - len(missing)} of {n_all} tensors loaded')
    # temporal_proj is absent from older encoder files and not used here
    needed = [k for k in missing if not k.startswith('temporal_proj.')]
    if needed:
        raise RuntimeError(f'{ckpt_path} lacks {len(needed)} physics encoder tensors, which would '
                           f'stay random: {", ".join(needed[:5])}{", ..." if len(needed) > 5 else ""}')
    if missing:
        print(f'  Not in the checkpoint and not used here: {", ".join(missing)}')
    if unexpected:
        print(f'  WARNING: {len(unexpected)} tensors of the checkpoint were not used: '
              f'{", ".join(unexpected[:5])}{", ..." if len(unexpected) > 5 else ""}')
    enc.eval()
    return enc, ckpt_path


# ---------------------------------------------------------------------------
# FLIR ADAS v2 sample loader
# ---------------------------------------------------------------------------

def load_coco_boxes(coco_json_path, image_id):
    """Return list of (class_name, x, y, w, h) for a given image_id."""
    if not os.path.exists(coco_json_path):
        return []
    with open(coco_json_path) as f:
        coco = json.load(f)
    cat_map = {c['id']: c['name'] for c in coco.get('categories', [])}
    boxes = []
    for ann in coco.get('annotations', []):
        if ann['image_id'] == image_id:
            cls = cat_map.get(ann['category_id'], str(ann['category_id']))
            x, y, w, h = ann['bbox']
            boxes.append((cls, x, y, w, h))
    return boxes


def load_flir_sample(flir_dir, split, image_filename, num_frames=4,
                     target_h=None, target_w=None):
    """
    Load a single FLIR ADAS v2 sample.

    FLIR v2 layout:
        <flir_dir>/images_thermal_<split>/data/<file>.jpeg
        <flir_dir>/images_rgb_<split>/data/<file>.jpg      (optional RGB)
        <flir_dir>/images_thermal_<split>/coco.json        (COCO annotations)
    """
    split_key  = 'val' if split == 'test' else 'train'
    therm_dir  = os.path.join(flir_dir, f'images_thermal_{split_key}', 'data')
    rgb_dir    = os.path.join(flir_dir, f'images_rgb_{split_key}',     'data')
    coco_json  = os.path.join(flir_dir, f'images_thermal_{split_key}', 'coco.json')

    stem = os.path.splitext(image_filename)[0]

    # -- Thermal image -------------------------------------------------------
    therm_path = None
    for ext in ('.jpeg', '.jpg', '.png'):
        p = os.path.join(therm_dir, stem + ext)
        if os.path.exists(p):
            therm_path = p
            break
    if therm_path is None:
        raise FileNotFoundError(f'Thermal image not found: {os.path.join(therm_dir, stem)}.*')

    ir_pil = Image.open(therm_path).convert('L')
    orig_w, orig_h = ir_pil.size

    if target_h and target_w:
        ir_pil = ir_pil.resize((target_w, target_h), Image.BILINEAR)
    ir_arr = np.array(ir_pil, dtype=np.float32)
    H, W   = ir_arr.shape

    # 8-bit → °C (FLIR ADAS approximate calibration)
    therm_frame = (ir_arr / 255.0) * (T_MAX - T_MIN) + T_MIN
    therm_seq   = np.stack([therm_frame] * num_frames, axis=0)  # [T, H, W]

    # -- Visible image -------------------------------------------------------
    vis_arr = None
    for ext in ('.jpg', '.jpeg', '.png'):
        p = os.path.join(rgb_dir, stem + ext)
        if os.path.exists(p):
            vis_pil = Image.open(p).convert('RGB')
            if target_h and target_w:
                vis_pil = vis_pil.resize((target_w, target_h), Image.BILINEAR)
            vis_arr = np.array(vis_pil, dtype=np.uint8)
            break
    if vis_arr is None:
        # Greyscale placeholder from thermal
        vis_arr = np.stack([ir_arr.astype(np.uint8)] * 3, axis=-1)

    # -- Normalise RGB for model input ---------------------------------------
    vis_f = vis_arr.astype(np.float32) / 255.0
    vis_n = (vis_f - MEAN) / STD
    rgb_t   = torch.from_numpy(vis_n.transpose(2, 0, 1)).float().unsqueeze(0)
    therm_t = torch.from_numpy(therm_seq).float().unsqueeze(0)

    # -- COCO bounding boxes (scaled to target resolution) ------------------
    boxes = []
    if os.path.exists(coco_json):
        # Find image id from filename
        with open(coco_json) as f:
            coco = json.load(f)
        img_id = None
        for img_info in coco.get('images', []):
            if os.path.splitext(os.path.basename(img_info['file_name']))[0] == stem:
                img_id = img_info['id']
                break
        if img_id is not None:
            scale_x = W / orig_w
            scale_y = H / orig_h
            cat_map = {c['id']: c['name'] for c in coco.get('categories', [])}
            for ann in coco.get('annotations', []):
                if ann['image_id'] == img_id:
                    cls = cat_map.get(ann['category_id'], str(ann['category_id']))
                    x, y, w, h = ann['bbox']
                    boxes.append((cls, x * scale_x, y * scale_y,
                                  w * scale_x, h * scale_y))

    return dict(
        name=stem,
        ir_raw=ir_arr,
        vis_raw=vis_arr,
        therm_seq=therm_seq,
        rgb_t=rgb_t,
        therm_t=therm_t,
        boxes=boxes,
    )


# ---------------------------------------------------------------------------
# Run physics encoder
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_encoder(enc, sample, device):
    rgb_t   = sample['rgb_t'].to(device)
    therm_t = sample['therm_t'].to(device)
    alpha, k, f_phy = enc(therm_t, rgb_t)
    alpha  = alpha.squeeze().cpu().numpy()
    k      = k.squeeze().cpu().numpy()
    f_mean = f_phy.squeeze(0).mean(0).cpu().numpy()
    return alpha, k, f_mean


def normalise(arr):
    lo, hi = arr.min(), arr.max()
    return (arr - lo) / (hi - lo + 1e-8)


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def make_figure(samples_data, outpath, ckpt_label):
    n      = len(samples_data)
    ncols  = 6
    col_titles = [
        'Visible (RGB)', 'Thermal\n(8-bit → °C)', 'α map\n(Thermal diffusivity)',
        'k map\n(Cooling coefficient)', 'f_phy\n(Physics feature)', 'GT Boxes\n(COCO)'
    ]

    fig, axes = plt.subplots(n, ncols, figsize=(ncols * 2.6, n * 2.5 + 0.8))
    if n == 1:
        axes = [axes]

    fig.suptitle(
        f'FLIR ADAS v2 — Outdoor Automotive Thermal Dataset\n'
        f'Physics encoder outputs  |  Checkpoint: {ckpt_label}\n'
        f'(Used for Stage 1 physics pre-training only; '
        f'α/k maps reflect IR texture due to single-frame pseudo-sequence)',
        fontsize=10, fontweight='bold', y=1.02
    )

    for row, d in enumerate(samples_data):
        alpha  = d['alpha']
        k      = d['k']
        f_mean = d['f_mean']
        vis    = d['vis_raw']
        ir     = d['ir_raw']
        boxes  = d['boxes']

        imgs  = [vis, ir, normalise(alpha), normalise(k), normalise(f_mean), None]
        cmaps = [None, 'inferno', 'plasma', 'viridis', 'hot', None]

        for col in range(ncols):
            ax = axes[row][col]
            if col == 5:
                # GT box overlay on thermal (more informative than RGB for FLIR)
                ax.imshow(ir, cmap='inferno', interpolation='bilinear')
                for (cls, x, y, w, h) in boxes:
                    color = CLASS_COLORS.get(cls, '#FFFFFF')
                    rect  = patches.Rectangle(
                        (x, y), w, h, linewidth=1.5, edgecolor=color, facecolor='none')
                    ax.add_patch(rect)
            else:
                img, cmap = imgs[col], cmaps[col]
                ax.imshow(img, cmap=cmap, interpolation='bilinear')

            ax.axis('off')
            if row == 0:
                ax.set_title(col_titles[col], fontsize=9, fontweight='bold', pad=4)

        # Count objects per class
        cls_counts = {}
        for (cls, *_) in boxes:
            cls_counts[cls] = cls_counts.get(cls, 0) + 1
        obj_str = ', '.join(f'{v}{k}' for k, v in sorted(cls_counts.items()))
        if not obj_str:
            obj_str = '(no ann)'
        axes[row][0].set_ylabel(
            f"{d['name']}\n{obj_str}",
            fontsize=7.5, labelpad=4, rotation=0, ha='right', va='center'
        )

    # Class legend for GT boxes
    legend_handles = [
        patches.Patch(edgecolor=c, facecolor='none', linewidth=1.5, label=cls)
        for cls, c in CLASS_COLORS.items()
    ]
    fig.legend(handles=legend_handles, loc='lower center', ncol=len(legend_handles),
               fontsize=8, bbox_to_anchor=(0.5, -0.01))

    # Colorbar (representative)
    cbar_ax = fig.add_axes([0.15, -0.04, 0.7, 0.013])
    sm = plt.cm.ScalarMappable(cmap='plasma')
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
    cb.set_label('Normalised physics map value (α, k, f_phy)', fontsize=8)
    cb.set_ticks([0, 0.5, 1])
    cb.set_ticklabels(['Low', 'Mid', 'High'])

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    fig.savefig(outpath, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'Saved: {outpath}')


# ---------------------------------------------------------------------------
# Auto-select diverse samples from FLIR ADAS v2 train split
# ---------------------------------------------------------------------------

def pick_samples(flir_dir, split='train', n=4):
    """
    Pick n representative filenames from FLIR ADAS v2.
    Tries to read the COCO annotations and select images with varied object
    counts (dense, mid, sparse, mixed classes).
    Falls back to picking the first n images if annotations unavailable.
    """
    split_key = 'val' if split == 'test' else 'train'
    coco_json = os.path.join(flir_dir, f'images_thermal_{split_key}', 'coco.json')
    therm_dir = os.path.join(flir_dir, f'images_thermal_{split_key}', 'data')

    if os.path.exists(coco_json):
        with open(coco_json) as f:
            coco = json.load(f)

        # Build image_id → annotation count and class diversity
        ann_per_img = {}
        cls_per_img = {}
        for ann in coco.get('annotations', []):
            iid = ann['image_id']
            ann_per_img[iid] = ann_per_img.get(iid, 0) + 1
            cls_per_img.setdefault(iid, set()).add(ann['category_id'])

        # Sort images by annotation count (descending) and pick varied samples
        img_list = coco.get('images', [])
        annotated = [(img['id'], img['file_name'],
                      ann_per_img.get(img['id'], 0),
                      len(cls_per_img.get(img['id'], set())))
                     for img in img_list
                     if ann_per_img.get(img['id'], 0) > 0]

        if len(annotated) < n:
            annotated = [(img['id'], img['file_name'], 0, 0) for img in img_list[:n]]

        annotated.sort(key=lambda x: -x[2])  # sort by object count desc

        # Select: most dense, ~75th percentile, ~25th percentile, most multi-class
        picks = []
        if len(annotated) >= 4:
            picks.append(annotated[0])          # densest
            picks.append(annotated[len(annotated) // 4])
            picks.append(annotated[len(annotated) * 3 // 4])
            # most diverse classes
            annotated_by_cls = sorted(annotated, key=lambda x: -x[3])
            for p in annotated_by_cls:
                if p not in picks:
                    picks.append(p)
                    break
        else:
            picks = annotated[:n]

        # COCO file_names include the 'data/' prefix; strip it for load_flir_sample
        return [os.path.splitext(os.path.basename(p[1]))[0] for p in picks[:n]]

    # Fallback: first n files in thermal directory
    import glob
    files = sorted(glob.glob(os.path.join(therm_dir, '*.jpeg')) +
                   glob.glob(os.path.join(therm_dir, '*.jpg')))
    return [os.path.splitext(os.path.basename(f))[0] for f in files[:n]]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='FLIR ADAS physics encoder visualisation')
    parser.add_argument('--flir-dir', default=os.path.join(_ROOT, 'datasets', 'FLIR_ADAS_v2'),
                        help='FLIR ADAS v2 root directory')
    parser.add_argument('--split', default='train', choices=['train', 'test'])
    parser.add_argument('--out', default=os.path.join(FIG_DIR, 'fig10_flir_adas_samples.png'))
    parser.add_argument('--target-h', type=int, default=512,
                        help='Resize thermal/RGB to this height for faster inference')
    parser.add_argument('--target-w', type=int, default=640)
    parser.add_argument('--device', default=None,
                        help='Device override: "cpu" or "cuda" (default: cuda if available)')
    args = parser.parse_args()

    if not os.path.isdir(args.flir_dir):
        print(f'ERROR: FLIR ADAS v2 directory not found: {args.flir_dir}')
        print()
        print('Download FLIR ADAS v2 (free, requires form):')
        print('  https://www.flir.com/oem/adas/adas-dataset-form/')
        print()
        print('Then extract to:')
        print(f'  {args.flir_dir}')
        print()
        print('Expected structure:')
        print('  images_thermal_train/data/*.jpeg')
        print('  images_rgb_train/data/*.jpg')
        print('  images_thermal_train/coco.json')
        raise SystemExit(1)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    print('Loading physics encoder...')
    enc, ckpt_path = load_physics_encoder(device)
    ckpt_label = os.path.basename(os.path.dirname(ckpt_path))
    print(f'Loaded from: {ckpt_label}')

    print(f'Selecting representative FLIR ADAS v2 samples ({args.split} split)...')
    stems = pick_samples(args.flir_dir, split=args.split, n=4)
    print(f'Selected: {stems}')

    samples = []
    for stem in stems:
        print(f'  Processing {stem} ...')
        fname = stem + '.jpeg'
        s = load_flir_sample(
            args.flir_dir, args.split, fname,
            target_h=args.target_h, target_w=args.target_w,
        )
        alpha, k, f_mean = run_encoder(enc, s, device)
        s['alpha']  = alpha
        s['k']      = k
        s['f_mean'] = f_mean
        samples.append(s)

    make_figure(samples, args.out, ckpt_label)
    print('Done.')


if __name__ == '__main__':
    main()
