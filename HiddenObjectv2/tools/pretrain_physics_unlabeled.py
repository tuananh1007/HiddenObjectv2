"""
Stage 1 physics pretraining on *unlabeled* thermal data (self-supervised).

Motivation:
  The PDE residual loss requires only a thermal sequence and ambient temperature
  estimate — no segmentation labels.  Any large corpus of thermal or near-IR
  video can therefore serve as free supervision for learning material
  diffusivity (alpha) and conductivity (k) maps.

  This script accepts any dataset directory that contains:
      <data-dir>/RGB/     *.png  (or *.jpg) — visible-spectrum frames
      <data-dir>/Thermal/ *.npy  — float32 [T, H, W] temperature sequences

  It does NOT require Label/ or Counts/ subdirectories.

Dataset sources supported:
  • KFuji training split (--use-kfuji-train) — repurposes the 619 labelled
    KFuji images as unlabeled pretraining data (labels are never loaded).
  • Any custom thermal dataset following the RGB + Thermal directory layout.
  • Multiple directories at once (--extra-dirs).

Output:
  Saves a physics encoder checkpoint to --out-ckpt (default:
  logs/physics_pretrain_<timestamp>/physics_encoder.pth).
  This checkpoint can be loaded into train_synthetic.py via --stage2-only to
  skip Stage 1, or used to warm-start Stage 1 of a new run.

Usage:
  # Pretrain on KFuji train split (619 real orchard images)
  python tools/pretrain_physics_unlabeled.py \\
      --data-dir  datasets/KFuji_HiddenFruits_Ellipse \\
      --split     train \\
      --epochs    30 \\
      --batch-size 4 \\
      --out-ckpt  logs/physics_pretrain/physics_encoder.pth

  # Then fine-tune the full model (Stage 2 only) seeded with this encoder:
  python tools/train_synthetic.py \\
      --data-dir datasets/KFuji_HiddenFruits_Ellipse \\
      --backbone vmamba_tiny \\
      --stage2-only logs/physics_pretrain/physics_encoder.pth \\
      --img-h 373 --img-w 548
"""

import os
import sys
import glob
import time
import argparse
import logging

from PIL import Image as _PIL_Image
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_HERE  = os.path.dirname(os.path.abspath(__file__))
_ROOT  = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from models.encoders.physics_encoder import PhysicsEncoder
from losses.physics_loss             import PDEResidualLoss


# ---------------------------------------------------------------------------
# Unlabeled thermal dataset (KFuji / npy format)
# ---------------------------------------------------------------------------

class UnlabeledThermalDataset(Dataset):
    """
    Loads (RGB image, thermal sequence) pairs without requiring any labels.

    Directory layout expected:
        data_dir/
          RGB/        <name>.png  (or .jpg)
          Thermal/    <name>.npy  float32 [T, H, W]

    If a split_file is provided (plain-text, one stem per line) only those
    samples are loaded.  Otherwise all .npy files in Thermal/ are used.

    T_amb is estimated per-sample as the 5th-percentile temperature of the
    first thermal frame (cold background assumption), which is a reasonable
    approximation when active heating is applied to the object of interest.
    """

    RGB_EXTS = ('.png', '.jpg', '.jpeg')

    def __init__(
        self,
        data_dir: str,
        split_file: str = None,
        num_frames: int = 4,
        crop_h: int = None,
        crop_w: int = None,
        mean=(0.485, 0.456, 0.406),
        std =(0.229, 0.224, 0.225),
    ):
        self.thermal_dir = os.path.join(data_dir, 'Thermal')
        self.rgb_dir     = os.path.join(data_dir, 'RGB')
        self.num_frames  = num_frames
        self.crop_h      = crop_h
        self.crop_w      = crop_w
        self.mean = np.array(mean, dtype=np.float32)
        self.std  = np.array(std,  dtype=np.float32)

        # Build sample list
        if split_file and os.path.exists(split_file):
            with open(split_file) as f:
                names = [l.strip() for l in f if l.strip()]
        else:
            names = [
                os.path.splitext(os.path.basename(p))[0]
                for p in glob.glob(os.path.join(self.thermal_dir, '*.npy'))
            ]
            names.sort()

        # Keep only names that have a thermal file
        self.names = [
            n for n in names
            if os.path.exists(os.path.join(self.thermal_dir, n + '.npy'))
        ]

    def __len__(self):
        return len(self.names)

    def _find_rgb(self, name):
        for ext in self.RGB_EXTS:
            p = os.path.join(self.rgb_dir, name + ext)
            if os.path.exists(p):
                return p
        return None

    def __getitem__(self, idx):
        name = self.names[idx]

        # --- Thermal --------------------------------------------------------
        therm = np.load(os.path.join(self.thermal_dir, name + '.npy'))  # [T, H, W]
        T_all, H, W = therm.shape

        # Select num_frames evenly-spaced frames
        if T_all >= self.num_frames:
            indices = np.linspace(0, T_all - 1, self.num_frames, dtype=int)
            therm   = therm[indices]
        else:
            # Repeat last frame to reach num_frames
            pad = np.stack([therm[-1]] * (self.num_frames - T_all))
            therm = np.concatenate([therm, pad], axis=0)

        # Estimate ambient temperature from 5th percentile of first frame
        T_amb = float(np.percentile(therm[0], 5))

        # --- RGB ------------------------------------------------------------
        rgb_path = self._find_rgb(name)
        if rgb_path is not None:
            _pil = _PIL_Image.open(rgb_path).convert('RGB')
            if _pil.size != (W, H):  # PIL size is (width, height)
                _pil = _pil.resize((W, H), _PIL_Image.BILINEAR)
            rgb = np.array(_pil, dtype=np.float32) / 255.0
        else:
            # No RGB: use grey frame (physics encoder can work with it)
            rgb = np.ones((H, W, 3), dtype=np.float32) * 0.5

        # --- Optional random crop -------------------------------------------
        if self.crop_h and self.crop_w:
            if H >= self.crop_h and W >= self.crop_w:
                y0 = np.random.randint(0, H - self.crop_h + 1)
                x0 = np.random.randint(0, W - self.crop_w + 1)
                rgb   = rgb  [y0:y0+self.crop_h, x0:x0+self.crop_w]
                therm = therm[:, y0:y0+self.crop_h, x0:x0+self.crop_w]

        # --- Normalise RGB --------------------------------------------------
        rgb = (rgb - self.mean) / self.std
        rgb = torch.tensor(rgb.transpose(2, 0, 1)).float()  # [3, H, W]
        therm = torch.tensor(therm.astype(np.float32))      # [T, H, W]

        return {
            'data':        rgb,
            'thermal_seq': therm,
            'T_amb':       torch.tensor(T_amb, dtype=torch.float32),
            'name':        name,
        }


# ---------------------------------------------------------------------------
# Single-frame IR image dataset (LLVIP / FLIR ADAS / generic IR)
# ---------------------------------------------------------------------------

class SingleFrameIRDataset(Dataset):
    """
    Loads single-frame infrared images from a flat directory.

    Supports LLVIP and FLIR ADAS thermal image formats:
      LLVIP:     <data-dir>/infrared/{train|test}/*.jpg  (8-bit gray, 640×512)
      FLIR ADAS: <data-dir>/thermal_8_bit/*.jpg           (8-bit gray, variable)
      Generic:   <data-dir>/<ir-subdir>/*.{jpg,png}       (any 8-bit IR images)

    Since these datasets lack calibrated temperature sequences, each image is
    treated as a single thermal frame.  We convert 8-bit pixel values to an
    approximate temperature range [T_min, T_max] °C (linear mapping) and
    repeat the frame num_frames times to match the PhysicsEncoder's expected
    [T, H, W] input.  T_amb is estimated from the 5th percentile as usual.

    A paired visible image directory can be supplied via rgb_dir for richer
    physics pretraining.  If absent, a grey placeholder is used.
    """

    IMG_EXTS = ('.jpg', '.jpeg', '.png', '.tiff', '.tif')

    def __init__(
        self,
        ir_dir:     str,
        rgb_dir:    str = None,
        num_frames: int = 4,
        crop_h:     int = None,
        crop_w:     int = None,
        t_min:      float = 15.0,   # pixel=0   → T_min °C
        t_max:      float = 55.0,   # pixel=255 → T_max °C
        mean=(0.485, 0.456, 0.406),
        std =(0.229, 0.224, 0.225),
    ):
        self.ir_dir     = ir_dir
        self.rgb_dir    = rgb_dir
        self.num_frames = num_frames
        self.crop_h     = crop_h
        self.crop_w     = crop_w
        self.t_min      = t_min
        self.t_max      = t_max
        self.mean = np.array(mean, dtype=np.float32)
        self.std  = np.array(std,  dtype=np.float32)

        paths = []
        for ext in self.IMG_EXTS:
            paths.extend(glob.glob(os.path.join(ir_dir, f'*{ext}')))
            paths.extend(glob.glob(os.path.join(ir_dir, f'*{ext.upper()}')))
        self.paths = sorted(set(paths))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        ir_path = self.paths[idx]
        name    = os.path.splitext(os.path.basename(ir_path))[0]

        # --- Load IR image → temperature -----------------------------------
        try:
            ir = np.array(_PIL_Image.open(ir_path).convert('L'))
        except Exception:
            ir = np.zeros((256, 320), dtype=np.uint8)
        H, W = ir.shape
        # Linear mapping: pixel [0,255] → temperature [T_min, T_max]
        therm_frame = (ir.astype(np.float32) / 255.0) * (self.t_max - self.t_min) + self.t_min
        # Repeat num_frames times: [T, H, W]
        therm = np.stack([therm_frame] * self.num_frames, axis=0)

        T_amb = float(np.percentile(therm_frame, 5))

        # --- Optional random crop ------------------------------------------
        if self.crop_h and self.crop_w and H >= self.crop_h and W >= self.crop_w:
            y0 = np.random.randint(0, H - self.crop_h + 1)
            x0 = np.random.randint(0, W - self.crop_w + 1)
            therm = therm[:, y0:y0+self.crop_h, x0:x0+self.crop_w]
            H2, W2 = self.crop_h, self.crop_w
        else:
            H2, W2 = H, W

        # --- Paired RGB (optional) -----------------------------------------
        rgb = None
        if self.rgb_dir:
            for ext in self.IMG_EXTS:
                p = os.path.join(self.rgb_dir, name + ext)
                if os.path.exists(p):
                    rgb = np.array(_PIL_Image.open(p).convert('RGB'))
                    break
        if rgb is not None:
            # rgb is uint8 HWC from PIL; resize before float conversion
            if rgb.shape[:2] != (H2, W2):
                rgb = np.array(_PIL_Image.fromarray(rgb).resize((W2, H2), _PIL_Image.BILINEAR))
            if self.crop_h and self.crop_w and H >= self.crop_h and W >= self.crop_w:
                # crop already applied to therm; apply same crop to rgb loaded at full res
                orig_h, orig_w = H, W
                rgb_full_path = self.paths[idx].replace(
                    os.path.basename(self.paths[idx]),
                    name + os.path.splitext(self.paths[idx])[1])
                if os.path.exists(rgb_full_path):
                    rgb_full = np.array(_PIL_Image.open(rgb_full_path).convert('RGB'))
                    if rgb_full.shape[:2] != (orig_h, orig_w):
                        rgb_full = np.array(
                            _PIL_Image.fromarray(rgb_full).resize((orig_w, orig_h), _PIL_Image.BILINEAR))
                    rgb = rgb_full[y0:y0+H2, x0:x0+W2] if 'y0' in dir() else rgb
            rgb = rgb.astype(np.float32) / 255.0
        if rgb is None:
            rgb = np.ones((H2, W2, 3), dtype=np.float32) * 0.5

        # --- Normalise RGB -------------------------------------------------
        rgb = (rgb - self.mean) / self.std
        rgb   = torch.tensor(rgb.transpose(2, 0, 1)).float()
        therm = torch.tensor(therm.astype(np.float32))

        return {
            'data':        rgb,
            'thermal_seq': therm,
            'T_amb':       torch.tensor(T_amb, dtype=torch.float32),
            'name':        name,
        }


def build_llvip_dataset(data_dir, split, num_frames, crop_h, crop_w):
    """
    Build SingleFrameIRDataset from LLVIP directory layout:
        <data-dir>/infrared/{train|test}/*.jpg
        <data-dir>/visible/{train|test}/*.jpg   (optional RGB)
    """
    split_name = 'train' if split == 'train' else 'test'
    ir_dir  = os.path.join(data_dir, 'infrared', split_name)
    rgb_dir = os.path.join(data_dir, 'visible', split_name)
    if not os.path.isdir(ir_dir):
        # Some LLVIP downloads flatten to <data-dir>/infrared/*.jpg
        ir_dir  = os.path.join(data_dir, 'infrared')
        rgb_dir = os.path.join(data_dir, 'visible')
    rgb_dir = rgb_dir if os.path.isdir(rgb_dir) else None
    return SingleFrameIRDataset(ir_dir, rgb_dir=rgb_dir,
                                 num_frames=num_frames, crop_h=crop_h, crop_w=crop_w)


def build_flir_dataset(data_dir, split, num_frames, crop_h, crop_w):
    """
    Build SingleFrameIRDataset from FLIR ADAS directory layout.

    Supports both FLIR ADAS v1 and v2:

      FLIR ADAS v2 (primary):
        <data-dir>/images_thermal_train/data/*.jpeg   (train thermal)
        <data-dir>/images_rgb_train/data/*.jpg        (train RGB, optional)
        <data-dir>/images_thermal_val/data/*.jpeg     (val thermal)
        <data-dir>/images_rgb_val/data/*.jpg          (val RGB, optional)

      FLIR ADAS v1 / legacy:
        <data-dir>/thermal_8_bit/*.jpg
        <data-dir>/images/thermal/*.jpg
        <data-dir>/rgb/*.jpg             (optional paired visible)

    The `split` parameter ('train' or 'test') selects train vs val splits in v2.
    For v1 / flat layouts the split is ignored (all images are used).
    """
    split_key = 'val' if split == 'test' else 'train'

    # --- FLIR ADAS v2 detection -------------------------------------------
    v2_ir  = os.path.join(data_dir, f'images_thermal_{split_key}', 'data')
    v2_rgb = os.path.join(data_dir, f'images_rgb_{split_key}',     'data')
    if os.path.isdir(v2_ir):
        rgb_dir = v2_rgb if os.path.isdir(v2_rgb) else None
        return SingleFrameIRDataset(v2_ir, rgb_dir=rgb_dir,
                                    num_frames=num_frames, crop_h=crop_h, crop_w=crop_w)

    # If split_key was val but only train exists (user ran --split train on v2)
    # treat entire train dir as the corpus regardless of split flag
    v2_ir_train = os.path.join(data_dir, 'images_thermal_train', 'data')
    if os.path.isdir(v2_ir_train):
        v2_rgb_train = os.path.join(data_dir, 'images_rgb_train', 'data')
        rgb_dir = v2_rgb_train if os.path.isdir(v2_rgb_train) else None
        return SingleFrameIRDataset(v2_ir_train, rgb_dir=rgb_dir,
                                    num_frames=num_frames, crop_h=crop_h, crop_w=crop_w)

    # --- FLIR ADAS v1 / legacy flat layout --------------------------------
    for subdir in ('thermal_8_bit', os.path.join('images', 'thermal'), 'thermal'):
        ir_dir = os.path.join(data_dir, subdir)
        if os.path.isdir(ir_dir):
            break
    else:
        ir_dir = data_dir  # fallback: images directly in data_dir

    rgb_dir = None
    for rgb_sub in ('rgb', 'RGB', os.path.join('images', 'rgb')):
        p = os.path.join(data_dir, rgb_sub)
        if os.path.isdir(p):
            rgb_dir = p
            break

    return SingleFrameIRDataset(ir_dir, rgb_dir=rgb_dir,
                                 num_frames=num_frames, crop_h=crop_h, crop_w=crop_w)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

class TeeLogger:
    def __init__(self, log_path: str):
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        logging.basicConfig(
            level=logging.INFO, format='%(message)s',
            handlers=[
                logging.StreamHandler(sys.stdout),
                logging.FileHandler(log_path, mode='w'),
            ],
        )
        self.logger = logging.getLogger('pretrain')

    def info(self, msg: str):
        self.logger.info(msg)


def train_one_epoch(encoder, pde_loss, loader, optimizer, device, epoch, num_epochs, log):
    encoder.train()
    total_pde = 0.0
    n = 0
    t0 = time.perf_counter()

    for batch in loader:
        rgb   = batch['data'].to(device, non_blocking=True)
        therm = batch['thermal_seq'].to(device, non_blocking=True)
        T_amb = batch['T_amb'].to(device, non_blocking=True).view(-1, 1, 1, 1)

        alpha_map, k_map, _ = encoder(therm, rgb)
        loss, _ = pde_loss(therm, alpha_map, k_map, T_amb)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        optimizer.step()

        total_pde += loss.item()
        n += 1

    avg = total_pde / max(n, 1)
    elapsed = time.perf_counter() - t0
    log.info(f'Epoch {epoch:3d}/{num_epochs}  pde={avg:.4f}  t={elapsed:.1f}s')
    return avg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Self-supervised Stage 1 physics pretraining on unlabeled thermal data')
    parser.add_argument('--data-dir',    default='datasets/KFuji_HiddenFruits_Ellipse',
                        help='Dataset root directory')
    parser.add_argument('--dataset-format', default='kfuji',
                        choices=['kfuji', 'llvip', 'flir', 'ir_images'],
                        help=(
                            'kfuji     — RGB/ + Thermal/*.npy layout (default)\n'
                            'llvip     — LLVIP: infrared/{train|test}/*.jpg + visible/\n'
                            'flir      — FLIR ADAS: thermal_8_bit/*.jpg + rgb/\n'
                            'ir_images — single-frame IR images directly in --data-dir'
                        ))
    parser.add_argument('--split',       default='train',  choices=['train', 'test', 'all'],
                        help='"train" uses train.txt, "test" uses test.txt, '
                             '"all" scans all .npy files in Thermal/')
    parser.add_argument('--extra-dirs',  default='',
                        help='Comma-separated extra data dirs (same layout) for larger corpus')
    parser.add_argument('--epochs',      type=int, default=30)
    parser.add_argument('--batch-size',  type=int, default=4)
    parser.add_argument('--lr',          type=float, default=6e-4)
    parser.add_argument('--weight-decay',type=float, default=1e-2)
    parser.add_argument('--num-frames',  type=int, default=4)
    parser.add_argument('--crop-h',      type=int, default=None,
                        help='Random crop height (None = use full image)')
    parser.add_argument('--crop-w',      type=int, default=None,
                        help='Random crop width  (None = use full image)')
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--out-ckpt',    default=None,
                        help='Output checkpoint path (default: logs/physics_pretrain_<ts>/physics_encoder.pth)')
    parser.add_argument('--seed',        type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Resolve paths
    if not os.path.isabs(args.data_dir):
        args.data_dir = os.path.join(_ROOT, args.data_dir)

    # Log / checkpoint dir
    if args.out_ckpt:
        out_ckpt = args.out_ckpt if os.path.isabs(args.out_ckpt) \
                   else os.path.join(_ROOT, args.out_ckpt)
    else:
        ts = time.strftime('%Y%m%d_%H%M%S')
        out_ckpt = os.path.join(_ROOT, 'logs', f'physics_pretrain_{ts}', 'physics_encoder.pth')
    os.makedirs(os.path.dirname(out_ckpt), exist_ok=True)

    log_path = os.path.join(os.path.dirname(out_ckpt), 'pretrain.log')
    log = TeeLogger(log_path)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log.info('=' * 60)
    log.info('  Stage 1 Physics Pretraining — Unlabeled Thermal Data')
    log.info(f'  Device:     {device}')
    log.info(f'  Data dir:   {args.data_dir}')
    log.info(f'  Format:     {args.dataset_format}')
    log.info(f'  Split:      {args.split}')
    log.info(f'  Epochs:     {args.epochs}')
    log.info(f'  Batch size: {args.batch_size}')
    log.info(f'  LR:         {args.lr}')
    log.info('=' * 60)

    # --- Datasets -----------------------------------------------------------
    fmt = args.dataset_format

    if fmt == 'kfuji':
        split_file = None
        if args.split == 'train':
            split_file = os.path.join(args.data_dir, 'train.txt')
        elif args.split == 'test':
            split_file = os.path.join(args.data_dir, 'test.txt')
        main_ds = UnlabeledThermalDataset(
            args.data_dir, split_file=split_file,
            num_frames=args.num_frames, crop_h=args.crop_h, crop_w=args.crop_w,
        )
    elif fmt == 'llvip':
        main_ds = build_llvip_dataset(
            args.data_dir, args.split,
            args.num_frames, args.crop_h, args.crop_w,
        )
    elif fmt == 'flir':
        main_ds = build_flir_dataset(
            args.data_dir, args.split,
            args.num_frames, args.crop_h, args.crop_w,
        )
    else:  # ir_images — images directly in data_dir
        main_ds = SingleFrameIRDataset(
            args.data_dir, num_frames=args.num_frames,
            crop_h=args.crop_h, crop_w=args.crop_w,
        )

    datasets = [main_ds]

    # Extra directories (always treated as kfuji npy format unless --dataset-format overrides)
    for extra in [d.strip() for d in args.extra_dirs.split(',') if d.strip()]:
        if not os.path.isabs(extra):
            extra = os.path.join(_ROOT, extra)
        if os.path.isdir(extra):
            # Extra dirs: try kfuji npy first, fall back to IR images
            npy_thermal = os.path.join(extra, 'Thermal')
            if os.path.isdir(npy_thermal):
                datasets.append(UnlabeledThermalDataset(
                    extra, num_frames=args.num_frames,
                    crop_h=args.crop_h, crop_w=args.crop_w,
                ))
            else:
                datasets.append(SingleFrameIRDataset(
                    extra, num_frames=args.num_frames,
                    crop_h=args.crop_h, crop_w=args.crop_w,
                ))
            log.info(f'  Extra dir:  {extra}')

    if len(datasets) > 1:
        from torch.utils.data import ConcatDataset
        dataset = ConcatDataset(datasets)
    else:
        dataset = main_ds

    log.info(f'  Total samples: {len(dataset)}')

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
    )

    # --- Model + loss -------------------------------------------------------
    encoder  = PhysicsEncoder(hidden_dim=64, out_dim=64,
                               num_temporal_frames=args.num_frames).to(device)
    pde_loss = PDEResidualLoss(dt=0.1, dx=1.0, smoothness_weight=0.01, range_weight=0.001).to(device)

    total_params = sum(p.numel() for p in encoder.parameters()) / 1e6
    log.info(f'  PhysicsEncoder params: {total_params:.2f}M\n')

    optimizer = torch.optim.AdamW(
        encoder.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

    # --- Training loop ------------------------------------------------------
    best_loss = float('inf')
    for epoch in range(1, args.epochs + 1):
        avg_pde = train_one_epoch(
            encoder, pde_loss, loader, optimizer, device, epoch, args.epochs, log)
        scheduler.step()

        if avg_pde < best_loss:
            best_loss = avg_pde

    # --- Save ---------------------------------------------------------------
    # Wrap the encoder in a full-model state dict so --stage2-only can load it.
    # We save both the raw encoder weights and a "model_state" dict that
    # train_synthetic.py's --stage2-only path can consume.
    encoder_state = encoder.state_dict()
    # Prefix keys with "physics_encoder." to match SyntheticModel state dict
    model_state_partial = {'physics_encoder.' + k: v for k, v in encoder_state.items()}

    torch.save({
        'epoch':               args.epochs,
        'best_pde_loss':       best_loss,
        'model_state':         model_state_partial,   # partial SyntheticModel state
        'encoder_state_dict':  encoder_state,         # raw PhysicsEncoder weights
        'args':                vars(args),
    }, out_ckpt)

    log.info(f'\nBest PDE loss: {best_loss:.4f}')
    log.info(f'Checkpoint saved → {out_ckpt}')
    log.info('\nTo fine-tune from this checkpoint:')
    log.info(f'  python tools/train_synthetic.py \\')
    log.info(f'      --data-dir {args.data_dir} \\')
    log.info(f'      --stage2-only {out_ckpt} \\')
    log.info(f'      --img-h <H> --img-w <W>')


if __name__ == '__main__':
    main()
