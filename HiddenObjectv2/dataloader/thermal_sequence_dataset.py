"""
Thermal Sequence Dataset for Physics-Guided Hidden Object Detection

Loads synchronized RGB + LWIR thermal video sequences captured after a
controlled heat pulse.  Each sample contains:

    rgb:          [3, H, W]        Single aligned RGB frame (normalized).
    thermal_seq:  [T, H, W]        LWIR sequence of T frames (raw temperature).
    times:        [T]              Frame times in seconds (float32, increasing).
    label:        [H, W]           Segmentation ground truth (integer class map).
    T_amb:        scalar            Estimated ambient temperature.
    count_gt:     int               Number of hidden objects in the scene.
    pixel_size:   [2]              Source pixels per returned pixel in y and x (only with
                                   return_pixel_size).
    fn:           str               Sample identifier.

Dataset directory structure:
    root/
      RGB/          <name>.png       (one RGB frame per scene)
      Thermal/      <name>/          (folder of T frames: 0000.png … 0007.png)
                    OR <name>.npy    (pre-stacked [T,H,W] float array)
      Label/        <name>.png       (segmentation mask)
      Counts/       <name>.txt       (optional: one integer = object count)
      Times/        <name>.npy       (optional: float32 [T], seconds from the first
                                     frame, strictly increasing, one entry per
                                     stored thermal frame; without it, frames are
                                     taken as evenly spaced by frame_interval)
      train.txt     (one sample name per line)
      val.txt       (optional, same format)
      test.txt

Temperature encoding in thermal images:
    - 16-bit PNG:  raw_value / 100.0 − 273.15  → degrees Celsius
    - 8-bit PNG:   normalized; use a provided calibration scale
    - .npy arrays: stored directly as float32 Celsius / Kelvin

The dataset supports two acquisition modes:
    - heat_pulse:    recordings after an active heat-gun pulse (ΔT = 10–100°F)
    - passive:       natural diurnal heating/cooling without active pulse
"""

import os
import glob
import zlib
import numpy as np
import torch
import torch.utils.data as data
from PIL import Image as _PILImage


# How T_amb can be estimated, see estimate_ambient()
AMBIENT_ESTIMATES = {
    'percentile': 'the 10th percentile of the last frame',
    'decay': 'the temperature that the coolest tenth of the pixels is cooling towards',
}


def estimate_ambient(seq: np.ndarray, times: np.ndarray, method: str = 'percentile') -> float:
    """
    Ambient temperature of a scene from its frames.

    'percentile': the 10th percentile of the last frame. Too high while the coolest part of
        the scene is still cooling.
    'decay': the temperature that the coolest part is cooling towards. A surface without heat
        flow from its neighbours follows T_amb + A · exp(−k·t); this curve is fitted to the
        mean of the tenth of the pixels with the lowest mean over the frames. That tenth has
        to be mostly of one material: a slowly cooling one in it, or a sensor that drifts,
        shifts the estimate. It is 'percentile' where the frames do not show a decay: fewer
        than 3 frames; less than 0.1 degree of cooling from the first frame to the last; a
        deviation from the curve (root mean square) of more than 5% of that cooling; or an
        estimate that lies more than twice that cooling below the last value. The curve has
        three parameters, so with 3 or 4 frames the deviation says little, and the last
        condition is what bounds the error.

    Args:
        seq:   [T, H, W] temperatures in degrees
        times: [T] seconds, increasing
    """
    percentile = float(np.percentile(seq[-1], 10))
    if method == 'percentile' or len(seq) < 3:
        return percentile
    mean = seq.mean(axis=0)
    curve = seq[:, mean <= np.quantile(mean, 0.1)].mean(axis=1, dtype=np.float64)
    cooling = curve[0] - curve[-1]
    if not cooling >= 0.1:
        return percentile

    # Least squares: T_amb and A are linear for a given rate; the rate is searched on a grid
    # that is refined three times around the best value.
    t = np.asarray(times, np.float64) - times[0]
    low, high = np.log(0.05 / t[-1]), np.log(30 / t[-1])
    for _ in range(4):
        grid = np.linspace(low, high, 41)
        basis = np.exp(-np.exp(grid)[:, None] * t)                        # [rates, T]
        centred = basis - basis.mean(axis=1, keepdims=True)
        A = centred @ curve / (centred ** 2).sum(axis=1)
        ambient = curve.mean() - A * basis.mean(axis=1)
        error = ((ambient[:, None] + A[:, None] * basis - curve) ** 2).mean(axis=1)
        best = int(np.argmin(error))
        low, high = grid[max(best - 1, 0)], grid[min(best + 1, 40)]
    ambient = float(ambient[best])
    decays = (A[best] > 0 and np.sqrt(error[best]) <= 0.05 * cooling
              and curve[-1] - ambient <= 2 * cooling)
    return ambient if decays else percentile


# ---------------------------------------------------------------------------
# Preprocessing transforms
# ---------------------------------------------------------------------------

class ThermalSequenceTrainPre:
    """
    Preprocessing for training:
      - Random horizontal flip (geometric augmentation).
      - Random scale in [0.75, 1.25].
      - Random crop to (crop_h, crop_w).
      - ImageNet normalization for RGB.
      - Thermal frames get the same geometry but no normalization: the
        returned values stay in the units of the files (raw temperature).
    """

    def __init__(
        self,
        crop_h: int = 480,
        crop_w: int = 640,
        mean: list = None,
        std: list  = None,
        scale_range: list = None,
    ):
        self.crop_h = crop_h
        self.crop_w = crop_w
        self.mean = np.array(mean or [0.485, 0.456, 0.406], dtype=np.float32)
        self.std  = np.array(std  or [0.229, 0.224, 0.225], dtype=np.float32)
        self.scale_range = scale_range or [0.75, 1.0, 1.25]

    def __call__(self, rgb, thermal_seq, label):
        """
        Args:
            rgb:         [H, W, 3]   uint8 BGR (from OpenCV)
            thermal_seq: [T, H, W]   float32 temperature values
            label:       [H, W]      uint8 / int16 class mask
        Returns:
            rgb:         [3, crop_h, crop_w]   float32 tensor
            thermal_seq: [T, crop_h, crop_w]   float32 tensor
            label:       [crop_h, crop_w]       int64 tensor
        """
        return self.apply(rgb, thermal_seq, label)[:3]

    def apply(self, rgb, thermal_seq, label):
        """
        Like __call__, with a fourth output that describes the geometry:
            pixel_size:      (y, x) source pixels per pixel of the rescaled image
            object_fraction: object pixels in the crop / object pixels in the whole rescaled
                             image, or None if that image has none. Object pixels are those
                             labelled neither 0 nor 255. Where a small image is filled up by
                             reflection, mirrored object pixels count as well, so the
                             fraction can exceed 1.
        """
        H, W = rgb.shape[:2]
        T = thermal_seq.shape[0]

        # Random scale
        scale = np.random.choice(self.scale_range)
        new_h = int(H * scale)
        new_w = int(W * scale)

        rgb = np.array(_PILImage.fromarray(rgb).resize((new_w, new_h), _PILImage.BILINEAR))
        label = np.array(_PILImage.fromarray(label).resize((new_w, new_h), _PILImage.NEAREST))
        # Resize each thermal frame
        thermal_resized = np.stack([
            np.array(_PILImage.fromarray(thermal_seq[t], mode='F').resize((new_w, new_h), _PILImage.BILINEAR))
            for t in range(T)
        ], axis=0)

        def object_pixels(lab):
            return int(np.count_nonzero((lab != 0) & (lab != 255)))
        n_objects = object_pixels(label)

        # Pad if smaller than crop
        pad_h = max(self.crop_h - new_h, 0)
        pad_w = max(self.crop_w - new_w, 0)
        if pad_h > 0 or pad_w > 0:
            rgb = np.pad(rgb, [(0, pad_h), (0, pad_w), (0, 0)], mode='reflect')
            label = np.pad(label, [(0, pad_h), (0, pad_w)], mode='reflect')
            thermal_resized = np.pad(
                thermal_resized, [(0, 0), (0, pad_h), (0, pad_w)], mode='reflect'
            )

        # Random crop
        h_off = np.random.randint(0, rgb.shape[0] - self.crop_h + 1)
        w_off = np.random.randint(0, rgb.shape[1] - self.crop_w + 1)
        rgb   = rgb[h_off:h_off + self.crop_h, w_off:w_off + self.crop_w]
        label = label[h_off:h_off + self.crop_h, w_off:w_off + self.crop_w]
        thermal_resized = thermal_resized[
            :, h_off:h_off + self.crop_h, w_off:w_off + self.crop_w
        ]

        geometry = {
            'pixel_size':      (H / new_h, W / new_w),
            'object_fraction': object_pixels(label) / n_objects if n_objects else None,
        }

        # Random horizontal flip
        if np.random.rand() > 0.5:
            rgb = np.fliplr(rgb).copy()
            label = np.fliplr(label).copy()
            thermal_resized = np.flip(thermal_resized, axis=2).copy()

        # Normalize RGB (ImageNet stats)
        rgb = rgb.astype(np.float32) / 255.0
        rgb = (rgb - self.mean) / self.std
        rgb = rgb.transpose(2, 0, 1)  # HWC → CHW

        return rgb, thermal_resized, label, geometry


class ThermalSequenceValPre:
    """
    Preprocessing for validation/test: ImageNet normalization of the RGB image
    only. No augmentation, and the thermal frames are returned unchanged.
    """

    def __init__(
        self,
        mean: list = None,
        std: list  = None,
    ):
        self.mean = np.array(mean or [0.485, 0.456, 0.406], dtype=np.float32)
        self.std  = np.array(std  or [0.229, 0.224, 0.225], dtype=np.float32)

    def __call__(self, rgb, thermal_seq, label):
        rgb = rgb.astype(np.float32) / 255.0
        rgb = (rgb - self.mean) / self.std
        rgb = rgb.transpose(2, 0, 1)
        return rgb, thermal_seq, label


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

TIME_MODES = ('none', 'shuffle', 'reverse', 'repeat_first', 'repeat_mean')


class ThermalSequenceDataset(data.Dataset):
    """
    Dataset for loading synchronized RGB + LWIR thermal video sequences.

    Handles the two thermal data formats used in HiddenFruits:
      1. Pre-stacked .npy:  <sample_name>.npy  →  float32 array [T, H, W]
      2. Frame sequence:    <sample_name>/  →  sorted list of .png files
         16-bit PNG decoded as raw_value / 100.0 − 273.15 °C

    Args:
        setting:    Dict with dataset paths and config.
        split_name: 'train' or 'val'.
        preprocess: Callable preprocessing transform.
        num_frames: Number of temporal frames T to load.
        frame_interval: Seconds between stored frames, used for samples without
                    a Times/<sample>.npy file.
        time_mode:  Control applied to the returned frames after resampling;
                    'times' is left unchanged, so the model is still told that
                    the frames are in order:
                      none          frames as recorded
                      shuffle       fixed permutation seeded from the sample name
                                    (never the identity when T > 1)
                      reverse       last frame first
                      repeat_first  first frame T times
                      repeat_mean   time-mean frame T times
                    T_amb is estimated from the frames that are returned, so it
                    carries nothing from frames the control removed.
        ambient:    How T_amb is estimated, see estimate_ambient().

        count_follows_crop: Multiply the object count by the fraction of the object pixels
                    that the crop shows (see ThermalSequenceTrainPre.apply). A count of
                    -1, and the count of an image without object pixels, stay as they are.
        return_pixel_size: Add 'pixel_size' to every sample.
                    Both need a preprocess with the method apply(), as
                    ThermalSequenceTrainPre has.

    The time stamps are read from setting['times_root'] if given, else from the
    folder Times/ beside the thermal folder.
    """

    def __init__(self, setting: dict, split_name: str, preprocess=None, num_frames: int = 8,
                 frame_interval: float = 0.1, time_mode: str = 'none',
                 count_follows_crop: bool = False, return_pixel_size: bool = False,
                 ambient: str = 'percentile'):
        super().__init__()
        if ambient not in AMBIENT_ESTIMATES:
            raise ValueError(f'ambient must be one of {list(AMBIENT_ESTIMATES)}, got {ambient!r}')
        self.ambient = ambient
        if (count_follows_crop or return_pixel_size) and not hasattr(preprocess, 'apply'):
            raise ValueError('count_follows_crop and return_pixel_size need a preprocess that '
                             'reports its geometry, such as ThermalSequenceTrainPre')
        self.count_follows_crop = count_follows_crop
        self.return_pixel_size  = return_pixel_size
        assert split_name in ('train', 'val')
        if not frame_interval > 0:
            raise ValueError(f'frame_interval must be positive, got {frame_interval}')
        if time_mode not in TIME_MODES:
            raise ValueError(f'time_mode must be one of {TIME_MODES}, got {time_mode!r}')
        self.frame_interval = float(frame_interval)
        self.time_mode = time_mode
        self.split = split_name
        self.preprocess = preprocess
        self.num_frames = num_frames

        # Paths
        self.rgb_root      = setting['rgb_root']
        self.rgb_format    = setting.get('rgb_format', '.png')
        self.thermal_root  = setting['thermal_root']
        self.thermal_format = setting.get('thermal_format', '.npy')
        self.times_root    = setting.get('times_root') or os.path.join(
            os.path.dirname(os.path.normpath(self.thermal_root)), 'Times')
        self.gt_root       = setting['gt_root']
        self.gt_format     = setting.get('gt_format', '.png')
        self.gt_transform  = setting.get('transform_gt', False)
        self.count_root    = setting.get('count_root', None)
        self.class_names   = setting.get('class_names', [])

        source = setting['train_source'] if split_name == 'train' else setting['eval_source']
        self.file_names = self._read_source(source)

    def _read_source(self, source_path: str):
        with open(source_path) as f:
            return [line.strip() for line in f if line.strip()]

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, index: int):
        name = self.file_names[index]

        # ---- RGB ---------------------------------------------------
        rgb_path = os.path.join(self.rgb_root, name + self.rgb_format)
        if not os.path.exists(rgb_path):
            raise FileNotFoundError(f"RGB image not found: {rgb_path}")
        # Use PIL instead of cv2 to avoid numpy 1.26.4 ABI dtype corruption
        rgb = np.array(_PILImage.open(rgb_path).convert('RGB'), dtype=np.uint8)

        # ---- Thermal Sequence --------------------------------------
        thermal_seq, times = self._load_thermal(name)  # [T, H, W], [T] float32

        T_amb = estimate_ambient(thermal_seq, times, self.ambient)

        # ---- Ground Truth ------------------------------------------
        gt_path = os.path.join(self.gt_root, name + self.gt_format)
        if not os.path.exists(gt_path):
            raise FileNotFoundError(f"Label not found: {gt_path}")
        label = np.array(_PILImage.open(gt_path).convert('L'), dtype=np.int32)
        if self.gt_transform:
            label = label - 1  # shift 1-indexed to 0-indexed

        # ---- Count (optional) -------------------------------------
        count_gt = -1
        if self.count_root is not None:
            cnt_path = os.path.join(self.count_root, name + '.txt')
            if os.path.exists(cnt_path):
                with open(cnt_path) as f:
                    count_gt = int(f.read().strip())

        # ---- Preprocessing ----------------------------------------
        geometry = None
        if self.count_follows_crop or self.return_pixel_size:
            rgb, thermal_seq, label, geometry = self.preprocess.apply(rgb, thermal_seq, label)
            fraction = geometry['object_fraction']
            if self.count_follows_crop and count_gt >= 0 and fraction is not None:
                count_gt = count_gt * fraction
        elif self.preprocess is not None:
            rgb, thermal_seq, label = self.preprocess(rgb, thermal_seq, label)

        # ---- Convert to tensors -----------------------------------
        rgb_t     = torch.from_numpy(np.ascontiguousarray(rgb)).float()
        therm_t   = torch.from_numpy(np.ascontiguousarray(thermal_seq)).float()
        label_t   = torch.from_numpy(np.ascontiguousarray(label)).long()
        times_t   = torch.from_numpy(times)
        T_amb_t   = torch.tensor(T_amb, dtype=torch.float32)
        count_t   = torch.tensor(count_gt, dtype=torch.float32)

        sample = {
            'data':        rgb_t,        # [3, H, W]
            'thermal_seq': therm_t,      # [T, H, W]
            'times':       times_t,      # [T] seconds
            'label':       label_t,      # [H, W]
            'T_amb':       T_amb_t,      # scalar
            'count_gt':    count_t,      # scalar (-1 if unavailable)
            'fn':          name,
            'n':           len(self.file_names),
        }
        if self.return_pixel_size:
            sample['pixel_size'] = torch.tensor(geometry['pixel_size'], dtype=torch.float32)
        return sample

    def _load_thermal(self, name: str):
        """
        Load a thermal sequence and its frame times, resample both to num_frames
        and apply time_mode to the frames.

        Returns:
            (seq [T, H, W] float32, times [T] float32)

        Supports two formats:
          1. .npy file: float32 array [T, H, W]
          2. Directory of PNG files: sorted list of 16-bit grayscale images
             decoded as: temp_celsius = raw_uint16 / 100.0 − 273.15
        """
        npy_path = os.path.join(self.thermal_root, name + '.npy')
        if os.path.exists(npy_path):
            seq = np.load(npy_path).astype(np.float32)
            # Ensure shape [T, H, W]
            if seq.ndim == 2:
                seq = seq[np.newaxis]   # single frame
        else:
            # Load from directory of PNG files
            seq_dir = os.path.join(self.thermal_root, name)
            if os.path.isdir(seq_dir):
                frame_paths = sorted(glob.glob(os.path.join(seq_dir, '*.png')))
                if not frame_paths:
                    frame_paths = sorted(glob.glob(os.path.join(seq_dir, '*.tiff')))
                # Lazy import: cv2 only needed for 16-bit PNG thermal sequences.
                # KFuji/LLVIP use .npy so this branch is rarely executed.
                try:
                    import cv2 as _cv2
                    _cv2_read = lambda p: _cv2.imread(p, _cv2.IMREAD_ANYDEPTH)
                except ImportError:
                    # PIL fallback: open as-is; 16-bit PNG gives mode 'I'
                    def _cv2_read(p):
                        arr = np.array(_PILImage.open(p))
                        return arr.view(np.uint16) if arr.dtype == np.int32 else arr

                frames = []
                for fp in frame_paths:
                    img = _cv2_read(fp)
                    if img is None:
                        continue
                    if img.dtype == np.uint16:
                        # FLIR LWIR encoding: raw / 100 − 273.15 → °C
                        img = img.astype(np.float32) / 100.0 - 273.15
                    else:
                        img = img.astype(np.float32)
                    frames.append(img)
                seq = np.stack(frames, axis=0) if frames else np.zeros((1, 480, 640), np.float32)
            else:
                raise FileNotFoundError(
                    f"Thermal data not found for '{name}'. "
                    f"Expected: {npy_path} or directory {seq_dir}"
                )

        times = self._load_times(name, seq.shape[0])
        # Ensure we have exactly num_frames frames
        seq, times = self._fix_temporal_length(seq, times)
        return self._apply_time_mode(seq, name), times.astype(np.float32)

    def _load_times(self, name: str, n_frames: int) -> np.ndarray:
        """
        Times of the stored frames in seconds, float64 [n_frames]: Times/<name>.npy
        if it exists, else multiples of frame_interval.
        """
        path = os.path.join(self.times_root, name + '.npy')
        if not os.path.exists(path):
            return np.arange(n_frames, dtype=np.float64) * self.frame_interval
        times = np.load(path).astype(np.float64)
        if times.shape != (n_frames,):
            raise ValueError(
                f'{path} has shape {times.shape}, but the thermal sequence has '
                f'{n_frames} frame(s): expected one time per frame')
        if not np.isfinite(times).all() or not (np.diff(times) > 0).all():
            raise ValueError(f'{path}: times must be finite and strictly increasing, '
                             f'got {times.tolist()}')
        return times

    def _apply_time_mode(self, seq: np.ndarray, name: str) -> np.ndarray:
        """Apply the frame control self.time_mode (see the class docstring)."""
        T = seq.shape[0]
        if self.time_mode == 'none' or T == 1:
            return seq
        if self.time_mode == 'reverse':
            return seq[::-1].copy()
        if self.time_mode == 'repeat_first':
            return np.repeat(seq[:1], T, axis=0)
        if self.time_mode == 'repeat_mean':
            return np.repeat(seq.mean(axis=0, keepdims=True), T, axis=0)
        # shuffle: crc32 is stable across processes, unlike hash(). Own generator,
        # so the augmentation random stream is not touched.
        rng  = np.random.RandomState(zlib.crc32(name.encode('utf-8')))
        perm = rng.permutation(T)
        while (perm == np.arange(T)).all():
            perm = rng.permutation(T)
        return seq[perm]

    def _fix_temporal_length(self, seq: np.ndarray, times: np.ndarray):
        """
        Resample the frames and their times to exactly self.num_frames entries, by
        linear interpolation at the same (fractional) frame indices, so the
        returned times are the real times of the returned frames.

        A single stored frame is repeated; the copies get times frame_interval
        apart because times must increase.
        """
        T_orig = seq.shape[0]
        if T_orig == self.num_frames:
            return seq, times
        if T_orig == 1:
            return (np.repeat(seq, self.num_frames, axis=0),
                    times[0] + np.arange(self.num_frames) * self.frame_interval)

        # Linear interpolation along the time axis
        indices = np.linspace(0, T_orig - 1, self.num_frames)
        lo = np.floor(indices).astype(int)
        hi = np.clip(lo + 1, 0, T_orig - 1)
        w  = (indices - lo).astype(np.float32)

        out = (1 - w[:, None, None]) * seq[lo] + w[:, None, None] * seq[hi]
        return out.astype(np.float32), np.interp(indices, np.arange(T_orig), times)

    def get_length(self):
        return len(self.file_names)


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def get_train_loader(engine, cfg, num_frames: int = 8):
    """
    Create training DataLoader for HiddenFruits thermal sequences.

    Args:
        engine: HiddenObjectv1-compatible Engine (handles distributed sampling).
        cfg:    EasyDict config (see configs/config_hiddenfruits.py).
        num_frames: Number of LWIR frames per sample.

    Returns:
        (DataLoader, Sampler or None)
    """
    import torch.distributed as dist
    from torch.utils.data import DataLoader, DistributedSampler

    setting = {
        'rgb_root':      cfg.rgb_root_folder,
        'rgb_format':    cfg.rgb_format,
        'thermal_root':  cfg.thermal_root_folder,
        'thermal_format': cfg.thermal_format,
        'gt_root':       cfg.gt_root_folder,
        'gt_format':     cfg.gt_format,
        'transform_gt':  cfg.gt_transform,
        'count_root':    getattr(cfg, 'count_root_folder', None),
        'train_source':  cfg.train_source,
        'eval_source':   cfg.eval_source,
        'class_names':   cfg.class_names,
    }

    preprocess = ThermalSequenceTrainPre(
        crop_h=cfg.image_height,
        crop_w=cfg.image_width,
        mean=cfg.norm_mean.tolist(),
        std=cfg.norm_std.tolist(),
        scale_range=getattr(cfg, 'train_scale_array', [0.75, 1.0, 1.25]),
    )

    dataset = ThermalSequenceDataset(setting, 'train', preprocess, num_frames,
                                     frame_interval=getattr(cfg, 'thermal_dt', 0.1))

    sampler = None
    if engine.distributed:
        sampler = DistributedSampler(dataset)

    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        drop_last=True,
        shuffle=(sampler is None),
        sampler=sampler,
        pin_memory=True,
    )

    return loader, sampler


def get_val_loader(cfg, num_frames: int = 8):
    """Create validation DataLoader."""
    from torch.utils.data import DataLoader

    setting = {
        'rgb_root':      cfg.rgb_root_folder,
        'rgb_format':    cfg.rgb_format,
        'thermal_root':  cfg.thermal_root_folder,
        'thermal_format': cfg.thermal_format,
        'gt_root':       cfg.gt_root_folder,
        'gt_format':     cfg.gt_format,
        'transform_gt':  cfg.gt_transform,
        'count_root':    getattr(cfg, 'count_root_folder', None),
        'train_source':  cfg.train_source,
        'eval_source':   cfg.eval_source,
        'class_names':   cfg.class_names,
    }

    preprocess = ThermalSequenceValPre(
        mean=cfg.norm_mean.tolist(),
        std=cfg.norm_std.tolist(),
    )

    dataset = ThermalSequenceDataset(setting, 'val', preprocess, num_frames,
                                     frame_interval=getattr(cfg, 'thermal_dt', 0.1))

    loader = DataLoader(
        dataset,
        batch_size=1,
        num_workers=4,
        shuffle=False,
        pin_memory=True,
    )

    return loader, dataset
