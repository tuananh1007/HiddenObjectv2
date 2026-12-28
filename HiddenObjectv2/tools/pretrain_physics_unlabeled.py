"""
Stage 1 physics pretraining on *unlabeled* thermal data (self-supervised).

Motivation:
  The PDE residual loss requires only a thermal sequence and ambient temperature
  estimate — no segmentation labels.  Any large corpus of thermal or near-IR
  video can therefore serve as free supervision for learning material
  diffusivity (alpha) and cooling (k) maps.

  The sequence must show temperatures that change over time. A still image repeated
  T times has a time derivative of zero, so the loss is lowest at alpha = k = 0 and
  the encoder is taught to output zero. The still-image formats (llvip, flir,
  ir_images, and any --extra-dirs folder without a Thermal/ subfolder) therefore
  need --allow-static-images.

  This script accepts any dataset directory that contains:
      <data-dir>/RGB/     *.png  (or *.jpg) — visible-spectrum frames
      <data-dir>/Thermal/ *.npy  — float32 [T, H, W] temperature sequences
      <data-dir>/Times/   *.npy  — optional, float32 [T] seconds from the first
                                   frame; without it frames are --thermal-dt apart

  It does NOT require Label/ or Counts/ subdirectories.

Dataset sources supported:
  • KFuji training split (--split train) — repurposes the 619 labelled
    KFuji images as unlabeled pretraining data (labels are never loaded).
  • Any custom thermal dataset following the RGB + Thermal directory layout.
  • Multiple directories at once (--extra-dirs). --split applies to these too:
    with --split train only the samples in each folder's own train.txt are used.

Output:
  Saves a physics encoder checkpoint to --out-ckpt (default:
  logs/physics_pretrain_<timestamp>/physics_encoder.pth).
  This checkpoint can be loaded into train_synthetic.py via --stage2-only to
  skip Stage 1, or used to warm-start Stage 1 of a new run.
  The weights fit one thermal branch only: pass the same --thermal-encoder here and
  to train_synthetic.py. The checkpoint stores it under 'thermal_encoder'. The same holds
  for --thermal-dt if the data has no Times/ folder. The command printed at the end
  contains both where they differ from the defaults.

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
import inspect
import logging

from PIL import Image as _PIL_Image
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, Dataset, DataLoader

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_HERE  = os.path.dirname(os.path.abspath(__file__))
_ROOT  = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from models.encoders.physics_encoder import PhysicsEncoder, THERMAL_ENCODERS
from losses.physics_loss             import PDEResidualLoss


class UnreadableFileError(RuntimeError):
    """A file of the dataset that exists but cannot be read. Its message names the file."""


def read_image(path, mode):
    """Read a whole image file and convert it to the PIL mode; UnreadableFileError if it fails."""
    try:
        with _PIL_Image.open(path) as img:
            return img.convert(mode)
    except MemoryError:
        raise
    except Exception as e:      # PIL raises many types, SyntaxError included
        raise UnreadableFileError(f'cannot read {path}: {type(e).__name__}: {e}') from e


def read_array(path, mmap_mode=None):
    """np.load that raises UnreadableFileError, with the path, if the file cannot be read."""
    try:
        return np.load(path, mmap_mode=mmap_mode)
    except MemoryError:
        raise
    except Exception as e:
        raise UnreadableFileError(f'cannot read {path}: {type(e).__name__}: {e}') from e


STILL_IMAGE_FORMATS = ('llvip', 'flir', 'ir_images')

STILL_IMAGE_REASON = (
    'These are still images: one frame is repeated for every time step, so dT/dt is '
    'zero everywhere and the physics loss is lowest at alpha = k = 0. Pretraining on '
    'them teaches the encoder to output zero, not material properties.'
)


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
          Times/      <name>.npy  float32 [T], optional: seconds from the first frame

    If a split_file is provided (plain-text, one stem per line) only those
    samples are loaded, and the file must exist.  Its names without a file in
    Thermal/ are left out and listed in the attribute `missing`.  Otherwise all
    .npy files in Thermal/ are used.

    Each sample carries the times of its frames: from Times/ if present, otherwise
    thermal_dt seconds apart.  The frames that are selected from a longer sequence
    keep their own times.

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
        thermal_dt: float = 0.1,
    ):
        self.thermal_dt  = thermal_dt
        self.times_dir   = os.path.join(data_dir, 'Times')
        self.thermal_dir = os.path.join(data_dir, 'Thermal')
        self.rgb_dir     = os.path.join(data_dir, 'RGB')
        self.num_frames  = num_frames
        self.crop_h      = crop_h
        self.crop_w      = crop_w
        self.mean = np.array(mean, dtype=np.float32)
        self.std  = np.array(std,  dtype=np.float32)

        # Build sample list
        if split_file:
            if not os.path.exists(split_file):
                raise FileNotFoundError(
                    f'Split file not found: {split_file}. Use --split all to train on '
                    'every sequence of the folder.')
            with open(split_file) as f:
                names = [l.strip() for l in f if l.strip()]
        else:
            names = [
                os.path.splitext(os.path.basename(p))[0]
                for p in glob.glob(os.path.join(self.thermal_dir, '*.npy'))
            ]
            names.sort()

        # Keep only names that have a thermal file
        self.names, self.missing = [], []
        for n in names:
            found = os.path.exists(os.path.join(self.thermal_dir, n + '.npy'))
            (self.names if found else self.missing).append(n)

    def __len__(self):
        return len(self.names)

    def _load_times(self, name, n_frames):
        """Times [n_frames] of the stored frames, in seconds."""
        path = os.path.join(self.times_dir, name + '.npy')
        if not os.path.exists(path):
            return np.arange(n_frames, dtype=np.float32) * self.thermal_dt
        times = read_array(path).astype(np.float32)
        if times.shape != (n_frames,):
            raise ValueError(f'{path} has shape {times.shape}, but the thermal sequence '
                             f'has {n_frames} frames')
        if not np.isfinite(times).all() or not (np.diff(times) > 0).all():
            raise ValueError(f'{path}: times must be finite and strictly increasing, '
                             f'got {times.tolist()}')
        return times

    def _find_rgb(self, name):
        for ext in self.RGB_EXTS:
            p = os.path.join(self.rgb_dir, name + ext)
            if os.path.exists(p):
                return p
        return None

    def __getitem__(self, idx):
        name = self.names[idx]

        # --- Thermal --------------------------------------------------------
        therm = read_array(os.path.join(self.thermal_dir, name + '.npy'))  # [T, H, W]
        T_all, H, W = therm.shape
        times = self._load_times(name, T_all)

        # Select num_frames evenly-spaced frames
        if T_all >= self.num_frames:
            indices = np.linspace(0, T_all - 1, self.num_frames, dtype=int)
            therm   = therm[indices]
            times   = times[indices]
        else:
            # Repeat last frame to reach num_frames, at the spacing of the last two
            n_pad = self.num_frames - T_all
            pad   = np.stack([therm[-1]] * n_pad)
            therm = np.concatenate([therm, pad], axis=0)
            step  = times[-1] - times[-2] if T_all > 1 else self.thermal_dt
            times = np.concatenate([times, times[-1] + step * np.arange(1, n_pad + 1)])
        times = times.astype(np.float32)

        # Estimate ambient temperature from 5th percentile of first frame
        T_amb = float(np.percentile(therm[0], 5))

        # --- RGB ------------------------------------------------------------
        rgb_path = self._find_rgb(name)
        if rgb_path is not None:
            _pil = read_image(rgb_path, 'RGB')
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
            'times':       torch.from_numpy(times),   # [T] seconds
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
    The repeated frame has no time derivative, so the physics loss is lowest at
    alpha = k = 0 on this data (see STILL_IMAGE_REASON).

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
        thermal_dt: float = 0.1,
    ):
        self.thermal_dt = thermal_dt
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
        ir = np.array(read_image(ir_path, 'L'))
        H, W = ir.shape
        # Linear mapping: pixel [0,255] → temperature [T_min, T_max]
        therm_frame = (ir.astype(np.float32) / 255.0) * (self.t_max - self.t_min) + self.t_min
        # Repeat num_frames times: [T, H, W]
        therm = np.stack([therm_frame] * self.num_frames, axis=0)

        T_amb = float(np.percentile(therm_frame, 5))

        # --- Paired RGB (optional), at the size of the IR image ------------
        rgb = None
        if self.rgb_dir:
            for ext in self.IMG_EXTS:
                p = os.path.join(self.rgb_dir, name + ext)
                if os.path.exists(p):
                    _pil = read_image(p, 'RGB')
                    if _pil.size != (W, H):  # PIL size is (width, height)
                        _pil = _pil.resize((W, H), _PIL_Image.BILINEAR)
                    rgb = np.array(_pil, dtype=np.float32) / 255.0
                    break
        if rgb is None:
            rgb = np.ones((H, W, 3), dtype=np.float32) * 0.5

        # --- Optional random crop, the same window in both -----------------
        if self.crop_h and self.crop_w and H >= self.crop_h and W >= self.crop_w:
            y0 = np.random.randint(0, H - self.crop_h + 1)
            x0 = np.random.randint(0, W - self.crop_w + 1)
            rgb   = rgb  [y0:y0+self.crop_h, x0:x0+self.crop_w]
            therm = therm[:, y0:y0+self.crop_h, x0:x0+self.crop_w]

        # --- Normalise RGB -------------------------------------------------
        rgb = (rgb - self.mean) / self.std
        rgb   = torch.tensor(rgb.transpose(2, 0, 1)).float()
        therm = torch.tensor(therm.astype(np.float32))

        return {
            'data':        rgb,
            'thermal_seq': therm,
            'T_amb':       torch.tensor(T_amb, dtype=torch.float32),
            'times':       torch.arange(self.num_frames, dtype=torch.float32) * self.thermal_dt,
            'name':        name,
        }


class SkipUnreadable(Dataset):
    """
    Wraps a dataset so that a sample with an unreadable file is replaced by the next one.

    Each sample gets the entry 'unreadable': the messages of the files that failed on the
    way to it, one per line, or an empty string. It travels with the batch because DataLoader
    workers cannot report to the main process otherwise.
    """

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        errors = []
        for step in range(len(self.dataset)):
            try:
                sample = self.dataset[(idx + step) % len(self.dataset)]
            except UnreadableFileError as e:
                errors.append(str(e).replace('\n', ' '))
            else:
                return {**sample, 'unreadable': '\n'.join(errors)}
        raise RuntimeError(f'none of the {len(self.dataset)} samples can be read; the first '
                           f'failure: {errors[0]}')


def build_llvip_dataset(data_dir, split, num_frames, crop_h, crop_w, thermal_dt=0.1):
    """
    Build SingleFrameIRDataset from LLVIP directory layout:
        <data-dir>/infrared/{train|test}/*.jpg
        <data-dir>/visible/{train|test}/*.jpg   (optional RGB)
    split 'all' takes the images of both folders.
    """
    if split == 'all':
        parts = [s for s in ('train', 'test')
                 if os.path.isdir(os.path.join(data_dir, 'infrared', s))]
        if parts:
            return ConcatDataset([
                build_llvip_dataset(data_dir, s, num_frames, crop_h, crop_w, thermal_dt)
                for s in parts])
    split_name = 'train' if split == 'train' else 'test'
    ir_dir  = os.path.join(data_dir, 'infrared', split_name)
    rgb_dir = os.path.join(data_dir, 'visible', split_name)
    if not os.path.isdir(ir_dir):
        # Some LLVIP downloads flatten to <data-dir>/infrared/*.jpg
        ir_dir  = os.path.join(data_dir, 'infrared')
        rgb_dir = os.path.join(data_dir, 'visible')
    rgb_dir = rgb_dir if os.path.isdir(rgb_dir) else None
    return SingleFrameIRDataset(ir_dir, rgb_dir=rgb_dir,
                                 num_frames=num_frames, crop_h=crop_h, crop_w=crop_w,
                                 thermal_dt=thermal_dt)


def build_flir_dataset(data_dir, split, num_frames, crop_h, crop_w, thermal_dt=0.1):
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

    The `split` parameter selects the v2 folders: 'train', 'test' (the val folder) or
    'all' (those that exist). FileNotFoundError if the folder of 'train' or 'test' is missing
    while the other one is there.
    For v1 / flat layouts the split is ignored (all images are used).
    """
    if split == 'all':
        # Only the folders that exist: asking for a missing one is an error
        parts = [s for s, key in (('train', 'train'), ('test', 'val'))
                 if os.path.isdir(os.path.join(data_dir, f'images_thermal_{key}', 'data'))]
        if parts:
            return ConcatDataset([
                build_flir_dataset(data_dir, s, num_frames, crop_h, crop_w, thermal_dt)
                for s in parts])
    split_key = 'val' if split == 'test' else 'train'

    # --- FLIR ADAS v2 detection -------------------------------------------
    v2_ir  = os.path.join(data_dir, f'images_thermal_{split_key}', 'data')
    v2_rgb = os.path.join(data_dir, f'images_rgb_{split_key}',     'data')
    if os.path.isdir(v2_ir):
        rgb_dir = v2_rgb if os.path.isdir(v2_rgb) else None
        return SingleFrameIRDataset(v2_ir, rgb_dir=rgb_dir,
                                    num_frames=num_frames, crop_h=crop_h, crop_w=crop_w,
                                    thermal_dt=thermal_dt)

    v2_other = os.path.join(
        data_dir, f'images_thermal_{"train" if split_key == "val" else "val"}', 'data')
    if os.path.isdir(v2_other):
        raise FileNotFoundError(
            f'--split {split} needs the folder {v2_ir}, which does not exist. The other images '
            f'of this FLIR ADAS v2 folder, in {v2_other}, are not used in its place.')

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
                                 num_frames=num_frames, crop_h=crop_h, crop_w=crop_w,
                                 thermal_dt=thermal_dt)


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


def accepts_times(module):
    """True if the module's forward takes the optional `times` argument."""
    return 'times' in inspect.signature(module.forward).parameters


def train_one_epoch(encoder, pde_loss, loader, optimizer, device, epoch, num_epochs, log,
                    encoder_times=False, loss_times=False, unreadable=None):
    """One epoch of the PDE loss.

    encoder_times, loss_times: whether to pass the frame times to the encoder and to
    the loss (see accepts_times). A loss without them uses its fixed time step.
    unreadable: with a SkipUnreadable dataset, the set of failures already logged. New ones
    are logged and added, and the number of replaced samples is logged after the epoch.
    """
    encoder.train()
    total_pde = 0.0
    n = 0
    n_replaced = 0
    t0 = time.perf_counter()

    for batch in loader:
        rgb   = batch['data'].to(device, non_blocking=True)
        therm = batch['thermal_seq'].to(device, non_blocking=True)
        T_amb = batch['T_amb'].to(device, non_blocking=True).view(-1, 1, 1, 1)

        times = batch['times'].to(device, non_blocking=True)

        if unreadable is not None:
            for errors in filter(None, batch['unreadable']):
                n_replaced += 1
                for error in errors.split('\n'):
                    if error not in unreadable:
                        unreadable.add(error)
                        log.info(f'  WARNING: {error}. Another sample is used instead.')

        alpha_map, k_map, _ = encoder(
            therm, rgb, **({'times': times} if encoder_times else {}))
        loss, _ = pde_loss(
            therm, alpha_map, k_map, T_amb, **({'times': times} if loss_times else {}))

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        optimizer.step()

        total_pde += loss.item()
        n += 1

    avg = total_pde / max(n, 1)
    elapsed = time.perf_counter() - t0
    log.info(f'Epoch {epoch:3d}/{num_epochs}  pde={avg:.4f}  t={elapsed:.1f}s')
    if unreadable is not None:
        log.info(f'  Unreadable files: {n_replaced} samples replaced in this epoch, '
                 f'{len(unreadable)} different files so far')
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
                            'ir_images — single-frame IR images directly in --data-dir\n'
                            'All but kfuji are still images and need --allow-static-images.'
                        ))
    parser.add_argument('--allow-static-images', action='store_true',
                        help='Accept still-image corpora (formats llvip, flir, ir_images and '
                             'extra dirs without a Thermal/ folder). ' + STILL_IMAGE_REASON)
    parser.add_argument('--split',       default='train',  choices=['train', 'test', 'all'],
                        help='"train" uses train.txt, "test" uses test.txt, '
                             '"all" scans all .npy files in Thermal/. Applies to '
                             '--extra-dirs with a Thermal/ folder as well. For llvip and flir '
                             'it selects the image folders: train, test (val for flir) or both')
    parser.add_argument('--skip-unreadable', action='store_true',
                        help='Replace a sample whose image or array file cannot be read by '
                             'another sample, log each such file once and their number after '
                             'every epoch (default: stop with an error that names the file)')
    parser.add_argument('--extra-dirs',  default='',
                        help='Comma-separated extra data dirs for a larger corpus: RGB/ + '
                             'Thermal/ folders, or folders of still IR images')
    parser.add_argument('--epochs',      type=int, default=30)
    parser.add_argument('--batch-size',  type=int, default=4)
    parser.add_argument('--lr',          type=float, default=6e-4)
    parser.add_argument('--weight-decay',type=float, default=1e-2)
    parser.add_argument('--num-frames',  type=int, default=4)
    parser.add_argument('--thermal-dt',  type=float, default=0.1,
                        help='Seconds between frames for samples without a Times/ file '
                             '(default 0.1)')
    parser.add_argument('--thermal-encoder', default='per_frame', choices=THERMAL_ENCODERS,
                        help='Thermal branch to pretrain (default per_frame). Must be the one '
                             'the checkpoint is used with in train_synthetic.py')
    parser.add_argument('--legacy-head-init', action='store_true',
                        help='Reproduce earlier runs: initialise the output layers of the alpha '
                             'and k heads with the earlier, 8 times larger scale, with which k '
                             'stayed at its lower limit inside objects in most runs measured '
                             '(default: scaled by the number of inputs)')
    parser.add_argument('--crop-h',      type=int, default=None,
                        help='Random crop height (None = use full image)')
    parser.add_argument('--crop-w',      type=int, default=None,
                        help='Random crop width  (None = use full image)')
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--out-ckpt',    default=None,
                        help='Output checkpoint path (default: logs/physics_pretrain_<ts>/physics_encoder.pth)')
    parser.add_argument('--seed',        type=int, default=42)
    args = parser.parse_args()
    if not args.thermal_dt > 0:
        parser.error(f'--thermal-dt must be positive, got {args.thermal_dt}')

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Resolve paths
    if not os.path.isabs(args.data_dir):
        args.data_dir = os.path.join(_ROOT, args.data_dir)
    extra_dirs = [d if os.path.isabs(d) else os.path.join(_ROOT, d)
                  for d in (d.strip() for d in args.extra_dirs.split(',')) if d]

    # Still-image corpora, checked before anything is written
    still = []
    if args.dataset_format in STILL_IMAGE_FORMATS:
        still.append(f'--data-dir {args.data_dir} (format {args.dataset_format})')
    for extra in extra_dirs:
        if not os.path.isdir(extra):
            raise FileNotFoundError(f'--extra-dirs: folder not found: {extra}')
        if not os.path.isdir(os.path.join(extra, 'Thermal')):
            still.append(f'--extra-dirs {extra} (no Thermal/ folder)')
    if still and not args.allow_static_images:
        parser.error('still-image data: ' + '; '.join(still) + '. ' + STILL_IMAGE_REASON
                     + ' Use recorded sequences, or pass --allow-static-images to train on '
                       'them anyway.')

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
    log.info(f'  Encoder:    {args.thermal_encoder}'
             + ('  (alpha and k output layers start with the scale of earlier versions: '
                '--legacy-head-init)' if args.legacy_head_init else ''))
    log.info(f'  Frame step: {args.thermal_dt} s where a sample has no Times/ file')
    log.info('=' * 60)
    if still:
        log.info('  WARNING (--allow-static-images): ' + STILL_IMAGE_REASON)
        for item in still:
            log.info(f'    still images: {item}')

    # --- Datasets -----------------------------------------------------------
    fmt = args.dataset_format

    def build_sequence_dataset(data_dir):
        """RGB/ + Thermal/ folder, restricted to the samples of --split."""
        split_file = None if args.split == 'all' \
            else os.path.join(data_dir, f'{args.split}.txt')
        ds = UnlabeledThermalDataset(
            data_dir, split_file=split_file,
            num_frames=args.num_frames, crop_h=args.crop_h, crop_w=args.crop_w,
            thermal_dt=args.thermal_dt,
        )
        if ds.missing:
            log.info(f'  WARNING: {len(ds.missing)} of {len(ds.missing) + len(ds)} names in '
                     f'{split_file} have no file in {ds.thermal_dir} and are left out: '
                     + ', '.join(ds.missing[:5]) + (', ...' if len(ds.missing) > 5 else ''))
        if len(ds) == 0:
            raise ValueError(f'no sample left in {data_dir}: ' + (
                f'no name in {split_file} has a .npy file in {ds.thermal_dir}' if split_file
                else f'there is no .npy file in {ds.thermal_dir}'))
        for name in ds.names:
            # Some prepared folders (CART_HR) store one image repeated as a sequence.
            try:
                first = read_array(os.path.join(ds.thermal_dir, name + '.npy'), mmap_mode='r')
            except UnreadableFileError:
                if args.skip_unreadable:
                    continue
                raise
            if (first == first[:1]).all():
                log.info(f'  WARNING: all frames of the first sample of {data_dir} are '
                         'identical. ' + STILL_IMAGE_REASON)
            break
        return ds

    if fmt == 'kfuji':
        main_ds = build_sequence_dataset(args.data_dir)
    elif fmt == 'llvip':
        main_ds = build_llvip_dataset(
            args.data_dir, args.split,
            args.num_frames, args.crop_h, args.crop_w, args.thermal_dt,
        )
    elif fmt == 'flir':
        main_ds = build_flir_dataset(
            args.data_dir, args.split,
            args.num_frames, args.crop_h, args.crop_w, args.thermal_dt,
        )
    else:  # ir_images — images directly in data_dir
        main_ds = SingleFrameIRDataset(
            args.data_dir, num_frames=args.num_frames,
            crop_h=args.crop_h, crop_w=args.crop_w, thermal_dt=args.thermal_dt,
        )

    if fmt in ('llvip', 'flir') and args.split == 'all':
        for part in getattr(main_ds, 'datasets', [main_ds]):
            log.info(f'  Images:     {part.ir_dir}  ({len(part)} samples)')

    datasets = [main_ds]

    # Extra directories: sequences if there is a Thermal/ folder, still images otherwise
    for extra in extra_dirs:
        if os.path.isdir(os.path.join(extra, 'Thermal')):
            extra_ds = build_sequence_dataset(extra)
        else:
            extra_ds = SingleFrameIRDataset(
                extra, num_frames=args.num_frames,
                crop_h=args.crop_h, crop_w=args.crop_w, thermal_dt=args.thermal_dt,
            )
            if len(extra_ds) == 0:
                raise ValueError(f'--extra-dirs: no image in {extra}. Only files directly in the '
                                 f'folder count ({", ".join(SingleFrameIRDataset.IMG_EXTS)})')
        datasets.append(extra_ds)
        log.info(f'  Extra dir:  {extra}  ({len(extra_ds)} samples)')

    if len(datasets) > 1:
        dataset = ConcatDataset(datasets)
    else:
        dataset = main_ds

    log.info(f'  Total samples: {len(dataset)}')
    unreadable = None
    if args.skip_unreadable:
        dataset, unreadable = SkipUnreadable(dataset), set()

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
    )
    if len(loader) == 0:
        raise ValueError(f'{len(dataset)} samples do not fill one batch of {args.batch_size}')

    # --- Model + loss -------------------------------------------------------
    encoder  = PhysicsEncoder(hidden_dim=64, out_dim=64,
                               num_temporal_frames=args.num_frames,
                               thermal_encoder=args.thermal_encoder,
                               thermal_dt=args.thermal_dt,
                               legacy_head_init=args.legacy_head_init).to(device)
    pde_loss = PDEResidualLoss(dt=args.thermal_dt, dx=1.0, smoothness_weight=0.01, range_weight=0.001).to(device)
    encoder_times = accepts_times(encoder)
    loss_times    = accepts_times(pde_loss)
    if not loss_times:
        log.info(f'  WARNING: this version of the physics loss takes no frame times; it assumes '
                 f'{args.thermal_dt} s between frames for every sample')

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
            encoder, pde_loss, loader, optimizer, device, epoch, args.epochs, log,
            encoder_times=encoder_times, loss_times=loss_times, unreadable=unreadable)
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
        'thermal_encoder':     args.thermal_encoder,
        'args':                vars(args),
    }, out_ckpt)

    log.info(f'\nBest PDE loss: {best_loss:.4f}')
    log.info(f'Checkpoint saved → {out_ckpt}')
    log.info('\nTo fine-tune from this checkpoint:')
    log.info(f'  python tools/train_synthetic.py \\')
    log.info(f'      --data-dir {args.data_dir} \\')
    log.info(f'      --stage2-only {out_ckpt} \\')
    if args.thermal_encoder != 'per_frame':
        log.info(f'      --thermal-encoder {args.thermal_encoder} \\')
    if args.thermal_dt != parser.get_default('thermal_dt'):
        log.info(f'      --thermal-dt {args.thermal_dt} \\')
    log.info(f'      --img-h <H> --img-w <W>')


if __name__ == '__main__':
    main()
