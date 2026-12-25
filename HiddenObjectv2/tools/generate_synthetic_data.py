"""
Synthetic Thermal Dataset Generator

Generates physically-realistic thermal sequences using the governing heat equation:

    ∂T/∂t = alpha(x,y) ∇²T(x,y,t) − k(x,y) (T(x,y,t) − T_amb)

Each scene contains 1–3 synthetic "fruit" objects (ellipses) embedded in a
background (foliage-like).  The objects lie in the same plane as the background:
there is no occluding layer in front of them, and --occlude-rgb only leaves them
unpainted in the RGB image.  The material parameters differ between fruit and
background by about 25 times in alpha and 8 times in k:

    Fruit:       alpha ≈ 0.3 mm²/s,  k ≈ 0.5  (high water, slow cooling)
    Background:  alpha ≈ 8.0 mm²/s,  k ≈ 4.0  (dry foliage, fast cooling)

Three acquisition modes:

    heat_pulse  Active heat-gun pulse applied before recording.  The pulse
                heats the entire surface; fruit retains heat much longer due
                to high water content (low α, low k).
                  Background ΔT_init ≈  3– 8 °C above ambient
                  Fruit      ΔT_init ≈ 15–40 °C above ambient
                → Large initial contrast; fruit clearly glows.

    passive     Natural diurnal heating only (solar radiation, no active
                pulse).  Fruit and background absorb solar energy similarly,
                but fruit cools more slowly, giving a subtle thermal contrast.
                  Background ΔT_init ≈ 0.5–2 °C above ambient
                  Fruit      ΔT_init ≈ 1–  4 °C above ambient
                → Weak initial contrast; only material-property difference
                  drives the slow build-up of fruit-vs-background signal.

    low_contrast  Deliberately reduced material-property gap + overlapping
                  initial temperatures + higher sensor noise.  Designed so
                  that a trivial cooling-rate threshold achieves only ~60-80%
                  mIoU, demonstrating the need for learned physics models.
                    Background α ≈ 2–5,  k ≈ 1.5–3.5  (reduced from 6–10, 3–6)
                    Fruit      α ≈ 0.15–0.5, k ≈ 0.3–0.8  (species preset)
                    Background ΔT_init ≈ 1–3 °C   (overlaps fruit range)
                    Fruit      ΔT_init ≈ 1.5–4 °C
                    Sensor noise ≈ 0.10 °C  (2× normal)
                    dt = 0.5 s per frame  (longer simulation for subtle signal)
                    2–6 fruits per scene  (more cluttered)
                  → Material ratio ~5:1 (vs ~20:1 in heat_pulse); cooling-rate
                    distributions overlap; learned spatial/temporal features needed.

Output directory structure (matches HiddenFruits dataset format):
    datasets/HiddenFruits_<Mode>/
    ├── RGB/          <name>.png         3-channel uint8
    ├── Thermal/      <name>.npy         float32 [T, H, W] in °C
    ├── Label/        <name>.png         uint8  {0=bg, 1=fruit}
    ├── Counts/       <name>.txt         integer fruit count
    ├── Times/        <name>.npy         float32 [T], seconds from the first frame
    ├── Truth/        <name>.npz         the simulated physics: alpha [H, W],
    │                                    k [H, W] and the scalar T_amb (°C)
    ├── mode.txt                         'heat_pulse', 'passive' or 'low_contrast'
    ├── train.txt
    ├── val.txt                          only with --n-val N (N > 0)
    └── test.txt

Train, validation and test samples come from three separate random streams, so
--n-val does not change the train and test samples that --seed gives.

The image borders are zero-flux, in the same discrete form as in the physics loss
(losses/physics_loss.py): every edge pixel is repeated once outside the image. Earlier
versions gave edge pixels the Laplacian of their inner neighbour instead. --legacy-border
brings that back and reproduces their train and test samples exactly.

Usage:
    python tools/generate_synthetic_data.py \
        --out-dir datasets/HiddenFruits \
        --n-train 100 --n-test 30 \
        --height 240 --width 320 --frames 4

    # Active heat-pulse dataset:
    python tools/generate_synthetic_data.py \
        --out-dir datasets/HiddenFruits_HeatPulse \
        --mode heat_pulse --n-train 200 --n-test 50

    # Passive (diurnal) dataset:
    python tools/generate_synthetic_data.py \
        --out-dir datasets/HiddenFruits_Passive \
        --mode passive --n-train 200 --n-test 50

    # Occluded-RGB dataset (fruits hidden under foliage in RGB; thermal unchanged):
    python tools/generate_synthetic_data.py \
        --out-dir datasets/HiddenFruits_HeatPulse_Occ \
        --mode heat_pulse --occlude-rgb --n-train 200 --n-test 50

    # With a validation split, on which the trainer selects its checkpoint:
    python tools/generate_synthetic_data.py \
        --out-dir datasets/HiddenFruits_HeatPulse \
        --mode heat_pulse --n-train 200 --n-val 50 --n-test 50

    # Minimal smoke-test dataset (fast):
    python tools/generate_synthetic_data.py --smoke-test
"""

import os
import argparse
import numpy as np
from PIL import Image, ImageDraw


# ---------------------------------------------------------------------------
# Physics simulation
# ---------------------------------------------------------------------------

def _laplacian(T: np.ndarray, legacy_border: bool = False) -> np.ndarray:
    """5-point finite-difference Laplacian ∇²T with zero-flux boundary.

    The edge pixels are replicated outside the image, as in PDEResidualLoss, so no heat
    crosses the border. legacy_border=True is the rule of earlier versions: an edge pixel
    takes the Laplacian of its inner neighbour, which is not a zero-flux border.
    """
    if not legacy_border:
        P = np.pad(T, 1, mode='edge')
        return P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:] - 4 * T

    lap = np.zeros_like(T)
    lap[1:-1, 1:-1] = (
        T[:-2,  1:-1]   # T(y-1, x)
        + T[2:,  1:-1]  # T(y+1, x)
        + T[1:-1, :-2]  # T(y, x-1)
        + T[1:-1,  2:]  # T(y, x+1)
        - 4 * T[1:-1, 1:-1]
    )
    # Edge pixels: the Laplacian of the inner neighbour
    lap[0,  :] = lap[1,  :]
    lap[-1, :] = lap[-2, :]
    lap[:,  0] = lap[:,  1]
    lap[:, -1] = lap[:, -2]
    return lap


def simulate_thermal_sequence(
    alpha_map: np.ndarray,   # [H, W]  per-pixel thermal diffusivity
    k_map:     np.ndarray,   # [H, W]  per-pixel cooling coefficient
    T_init:    np.ndarray,   # [H, W]  initial temperature field (°C)
    T_amb:     float,        # ambient temperature (°C)
    n_frames:  int,
    dt:        float  = 0.1, # seconds between output frames
    n_substeps: int   = 5,   # Euler sub-steps per output frame (stability)
    noise_std: float  = 0.05,# thermal sensor noise (°C)
    rng:       np.random.Generator = None,
    legacy_border: bool = False,  # see _laplacian
) -> np.ndarray:
    """
    Simulate the heat equation and return n_frames temperature snapshots.

    CFL stability requires dt_sub <= dx² / (2 * alpha_max).  With
    alpha_max=8, dx=1 pixel, n_substeps=5 → dt_sub = 0.02 s → stable.

    Returns: np.ndarray [n_frames, H, W] float32
    """
    if rng is None:
        rng = np.random.default_rng()

    dt_sub = dt / n_substeps
    T = T_init.copy().astype(np.float64)
    frames = []

    for _ in range(n_frames):
        for _ in range(n_substeps):
            lap = _laplacian(T, legacy_border)
            dT = alpha_map * lap - k_map * (T - T_amb)
            T = T + dt_sub * dT
            # Soft clamp: temperatures stay within physical range
            T = np.clip(T, T_amb - 2.0, T_init.max() + 2.0)
        noise = rng.normal(0, noise_std, T.shape)
        frames.append((T + noise).astype(np.float32))

    return np.stack(frames, axis=0)  # [T, H, W]


# ---------------------------------------------------------------------------
# Scene generation
# ---------------------------------------------------------------------------

def _random_ellipse_mask(H, W, cx, cy, rx, ry, angle_deg=0, rng=None):
    """Return a binary mask [H, W] for a filled rotated ellipse."""
    if rng is None:
        rng = np.random.default_rng()
    yy, xx = np.mgrid[:H, :W]
    cos_a = np.cos(np.deg2rad(angle_deg))
    sin_a = np.sin(np.deg2rad(angle_deg))
    dx = xx - cx
    dy = yy - cy
    x_rot = cos_a * dx + sin_a * dy
    y_rot = -sin_a * dx + cos_a * dy
    mask = (x_rot / rx) ** 2 + (y_rot / ry) ** 2 <= 1.0
    return mask.astype(np.uint8)



# ---------------------------------------------------------------------------
# Species thermophysical presets
# ---------------------------------------------------------------------------
# Values informed by the governing heat equation (Eq. 2) physical parameter ranges.
# All species obey the same PDE; only alpha/k ranges differ, reflecting
# differences in water content, cell structure, and peel properties.
#
# Apple (Malus domestica):
#   High water content (~85%), thin skin. Benchmark values from the proposal.
# Orange (Citrus sinensis):
#   Thick, waxy peel (~8 mm). Peel alpha is lower than apple flesh (peel acts
#   as an insulating layer). k is also lower — orange retains heat longer.
# Pear (Pyrus communis):
#   Similar water content to apple (~84%) but slightly different flesh density.
#   alpha/k ranges overlap with apple but are systematically shifted.

SPECIES_PRESETS = {
    'apple': {
        'alpha': (0.15, 0.50),   # mm²/s  — thermal diffusivity of fruit
        'k':     (0.30, 0.80),   # cooling coefficient
        'rgb_r': (160, 220),     # reddish/green hue
        'rgb_g': (40,  100),
        'rgb_b': (10,   50),
    },
    'orange': {
        'alpha': (0.08, 0.18),   # waxy peel: slow diffusion (lower α)
        'k':     (0.15, 0.35),   # slower cooling (lower k)
        'rgb_r': (200, 240),     # orange hue
        'rgb_g': (100, 150),
        'rgb_b': (10,   30),
    },
    'pear': {
        'alpha': (0.20, 0.45),   # similar to apple but slightly higher
        'k':     (0.38, 0.75),   # slightly higher k than apple
        'rgb_r': (150, 190),     # yellowish-green hue
        'rgb_g': (160, 200),
        'rgb_b': (50,   90),
    },
}


def frame_interval(mode: str, dt: float = 0.1) -> float:
    """Seconds between output frames in the given mode.

    low_contrast uses a fixed 0.5 s, so that its small material differences have
    time to show; the other modes use dt.
    """
    return 0.5 if mode == 'low_contrast' else dt


def generate_scene(
    H: int = 240,
    W: int = 320,
    n_frames: int = 4,
    n_fruits: int = None,   # None → random 1–3
    dt: float = 0.1,
    rng: np.random.Generator = None,
    mode: str = 'heat_pulse',  # 'heat_pulse' | 'passive'
    occlude_rgb: bool = False,  # replace fruit pixels in RGB with background texture
    species: str = 'apple',    # 'apple' | 'orange' | 'pear'
    legacy_border: bool = False,  # border rule of earlier versions, see _laplacian
    noise_std: float = None,   # sensor noise in °C; None → the noise of the mode
):
    """
    Generate one synthetic scene.

    Args:
        mode: Acquisition mode controlling initial temperature field.
            'heat_pulse'    — active heat-gun pulse before recording;
                              large initial ΔT (fruit 15–40 °C above ambient).
            'passive'       — natural diurnal heating only;
                              small initial ΔT (fruit 1–4 °C above ambient).
            'low_contrast'  — reduced material gap + overlapping temps;
                              designed to challenge trivial baselines.
        noise_std: Any value, 0 included, uses the same random draws, so the scene
            itself does not depend on it.

    Returns:
        rgb      [H, W, 3]  uint8 (foliage background + fruit regions)
        thermal  [n_frames, H, W] float32 (°C)
        label    [H, W]  uint8  {0=bg, 1=fruit}
        alpha_gt [H, W]  float32 (ground-truth alpha field)
        k_gt     [H, W]  float32 (ground-truth k field)
        count    int     number of fruit objects
        T_amb    float   ambient temperature
    """
    if mode not in ('heat_pulse', 'passive', 'low_contrast'):
        raise ValueError(f"mode must be 'heat_pulse', 'passive', or 'low_contrast', got '{mode}'")
    if species not in SPECIES_PRESETS:
        raise ValueError(f"species must be one of {list(SPECIES_PRESETS)}, got '{species}'")
    if rng is None:
        rng = np.random.default_rng()
    if n_fruits is None:
        if mode == 'low_contrast':
            n_fruits = int(rng.integers(2, 7))  # 2–6 fruits (more cluttered)
        else:
            n_fruits = int(rng.integers(1, 4))  # 1, 2, or 3

    T_amb = float(rng.uniform(18.0, 24.0))  # ambient 18–24°C

    # -----------------------------------------------------------------------
    # Material maps
    # -----------------------------------------------------------------------
    # Background: foliage-like — fast cooling
    # low_contrast mode narrows the gap to make trivial baselines struggle.
    if mode == 'low_contrast':
        alpha_bg = rng.uniform(2.0, 5.0)   # reduced from [6, 10]
        k_bg     = rng.uniform(1.5, 3.5)   # reduced from [3, 6]
    else:
        alpha_bg = rng.uniform(6.0, 10.0)
        k_bg     = rng.uniform(3.0, 6.0)

    alpha_map = np.full((H, W), alpha_bg, dtype=np.float64)
    k_map     = np.full((H, W), k_bg,     dtype=np.float64)

    # Initial background temperature depends on acquisition mode:
    #   heat_pulse    — pulse heats the whole surface (bg also heated by gun)
    #   passive       — only mild diurnal solar absorption
    #   low_contrast  — small ΔT, overlapping with fruit initial temps
    if mode == 'heat_pulse':
        T_bg_init = T_amb + rng.uniform(3.0, 8.0)
    elif mode == 'low_contrast':
        T_bg_init = T_amb + rng.uniform(1.0, 3.0)
    else:  # passive
        T_bg_init = T_amb + rng.uniform(0.5, 2.0)

    T_init = np.full((H, W), T_bg_init, dtype=np.float64)

    # -----------------------------------------------------------------------
    # Place fruits
    # -----------------------------------------------------------------------
    label = np.zeros((H, W), dtype=np.uint8)
    fruit_masks = []

    margin = 20
    preset = SPECIES_PRESETS[species]

    for _ in range(n_fruits):
        # Random position and size
        cx = int(rng.integers(margin + 20, W - margin - 20))
        cy = int(rng.integers(margin + 20, H - margin - 20))
        rx = int(rng.integers(12, 32))
        ry = int(rng.integers(10, 28))
        angle = float(rng.uniform(0, 180))

        mask = _random_ellipse_mask(H, W, cx, cy, rx, ry, angle, rng)

        # Fruit material parameters from species preset
        alpha_fruit = rng.uniform(*preset['alpha'])
        k_fruit     = rng.uniform(*preset['k'])

        # Initial fruit temperature: much higher for heat_pulse mode because
        # the high-water fruit absorbs and retains heat from the gun pulse.
        # In passive mode only diurnal solar absorption gives a small excess.
        # In low_contrast mode, fruit ΔT overlaps heavily with background ΔT.
        if mode == 'heat_pulse':
            T_fruit_init = T_amb + rng.uniform(15.0, 40.0)
        elif mode == 'low_contrast':
            T_fruit_init = T_amb + rng.uniform(1.5, 4.0)
        else:  # passive
            T_fruit_init = T_amb + rng.uniform(1.0, 4.0)

        alpha_map[mask == 1] = alpha_fruit
        k_map[mask == 1]     = k_fruit
        T_init[mask == 1]    = T_fruit_init
        label[mask == 1]     = 1
        fruit_masks.append(mask)

    # -----------------------------------------------------------------------
    # Simulate thermal sequence
    # -----------------------------------------------------------------------
    if mode == 'low_contrast':
        # Longer inter-frame interval (0.5s vs 0.1s) → 4s total for 8 frames
        # so subtle material differences have time to manifest.
        # More sub-steps for CFL stability at the larger dt.
        # Higher sensor noise to challenge per-pixel thresholding.
        sim_substeps = 25
        sim_noise = 0.10
    else:
        sim_substeps = 5
        sim_noise = 0.05
    if noise_std is not None:
        sim_noise = noise_std

    sim_dt = frame_interval(mode, dt)

    thermal = simulate_thermal_sequence(
        alpha_map, k_map, T_init, T_amb,
        n_frames=n_frames, dt=sim_dt, n_substeps=sim_substeps,
        noise_std=sim_noise, rng=rng, legacy_border=legacy_border,
    )  # [T, H, W] float32

    # -----------------------------------------------------------------------
    # Synthetic RGB image
    # -----------------------------------------------------------------------
    rgb = _make_rgb(H, W, label, fruit_masks, rng, occlude_rgb=occlude_rgb,
                   species=species)

    return rgb, thermal, label, alpha_map.astype(np.float32), k_map.astype(np.float32), n_fruits, T_amb


def _make_rgb(H, W, label, fruit_masks, rng, occlude_rgb=False, species='apple'):
    """
    Generate a plausible RGB image:
      - Background: green-ish foliage texture
      - Fruits: species-specific color (apple=red, orange=orange, pear=yellow-green)
        (unless occlude_rgb=True, in which case fruit pixels are covered
         by the background foliage texture — simulating leaves hiding fruit)
    """
    preset = SPECIES_PRESETS.get(species, SPECIES_PRESETS['apple'])
    # Background: textured green
    r_bg = rng.integers(20, 60, (H, W)).astype(np.uint8)
    g_bg = rng.integers(60, 120, (H, W)).astype(np.uint8)
    b_bg = rng.integers(10, 50, (H, W)).astype(np.uint8)
    rgb = np.stack([r_bg, g_bg, b_bg], axis=-1)

    # Add random noise / texture
    noise = rng.integers(-15, 15, (H, W, 3))
    rgb = np.clip(rgb.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    if occlude_rgb:
        # Fruits are visually hidden: the foliage texture covers them.
        # Consume the same RNG draws that non-occluded path would use so
        # thermal sequences remain identical between occluded and non-occluded
        # datasets generated with the same seed.
        for mask in fruit_masks:
            rng.integers(160, 220)          # fruit_r (discarded)
            rng.integers(40, 100)           # fruit_g (discarded)
            rng.integers(10, 50)            # fruit_b (discarded)
            rng.integers(-20, 20, (mask.sum(), 3))  # fruit_noise (discarded)
        # rgb already contains only foliage texture — fruits not painted
    else:
        # Fruit colours: species-specific hue ranges
        for mask in fruit_masks:
            fruit_r = int(rng.integers(*preset['rgb_r']))
            fruit_g = int(rng.integers(*preset['rgb_g']))
            fruit_b = int(rng.integers(*preset['rgb_b']))
            rgb[mask == 1, 0] = fruit_r
            rgb[mask == 1, 1] = fruit_g
            rgb[mask == 1, 2] = fruit_b
            # Specular highlight (brighter centre)
            fruit_noise = rng.integers(-20, 20, (mask.sum(), 3))
            rgb[mask == 1] = np.clip(
                rgb[mask == 1].astype(np.int16) + fruit_noise, 0, 255
            ).astype(np.uint8)

    return rgb


# ---------------------------------------------------------------------------
# Dataset writing
# ---------------------------------------------------------------------------

SPLITS = ('train', 'val', 'test')


def _split_rng(split: str, seed: int) -> np.random.Generator:
    """Random stream of one split.

    The train and test seeds are fixed: published datasets depend on them.  The
    validation stream is seeded with a pair of integers, which no single-integer
    seed reproduces, so it cannot repeat the train or test stream of another --seed.
    """
    if split == 'train':
        return np.random.default_rng(seed)
    if split == 'test':
        return np.random.default_rng(seed + 9999)
    if split == 'val':
        return np.random.default_rng([seed, 1])
    raise ValueError(f'split must be one of {SPLITS}, got {split!r}')


def write_dataset(
    out_dir: str,
    split: str,
    n_samples: int,
    H: int = 240,
    W: int = 320,
    n_frames: int = 4,
    seed: int = 42,
    verbose: bool = True,
    mode: str = 'heat_pulse',
    occlude_rgb: bool = False,
    species: str = 'apple',
    legacy_border: bool = False,
    noise_std: float = None,
):
    """Generate and save n_samples scenes for the given split.

    legacy_border, noise_std: see generate_scene.
    """
    rgb_dir   = os.path.join(out_dir, 'RGB')
    therm_dir = os.path.join(out_dir, 'Thermal')
    label_dir = os.path.join(out_dir, 'Label')
    count_dir = os.path.join(out_dir, 'Counts')
    times_dir = os.path.join(out_dir, 'Times')
    truth_dir = os.path.join(out_dir, 'Truth')
    rng = _split_rng(split, seed)
    for d in [rgb_dir, therm_dir, label_dir, count_dir, times_dir, truth_dir]:
        os.makedirs(d, exist_ok=True)

    # Write dataset metadata once (at dataset root level, only for 'train' split).
    if split == 'train':
        with open(os.path.join(out_dir, 'mode.txt'), 'w') as f:
            f.write(mode + '\n')
        with open(os.path.join(out_dir, 'species.txt'), 'w') as f:
            f.write(species + '\n')

    # Frame times are the same for every sample of a mode.
    times = (np.arange(n_frames) * frame_interval(mode)).astype(np.float32)
    names = []

    for i in range(n_samples):
        name = f'{split}_{i:04d}'
        rgb, thermal, label, alpha_gt, k_gt, count, T_amb = generate_scene(
            H=H, W=W, n_frames=n_frames, rng=rng, mode=mode,
            occlude_rgb=occlude_rgb, species=species,
            legacy_border=legacy_border, noise_std=noise_std,
        )

        # Save RGB
        Image.fromarray(rgb).save(os.path.join(rgb_dir, f'{name}.png'))

        # Save thermal sequence [T, H, W] float32
        np.save(os.path.join(therm_dir, f'{name}.npy'), thermal)

        # Save label
        Image.fromarray(label).save(os.path.join(label_dir, f'{name}.png'))

        # Save count
        with open(os.path.join(count_dir, f'{name}.txt'), 'w') as f:
            f.write(str(count))

        # Save frame times and the ground-truth physics
        np.save(os.path.join(times_dir, f'{name}.npy'), times)
        np.savez_compressed(os.path.join(truth_dir, f'{name}.npz'),
                            alpha=alpha_gt, k=k_gt, T_amb=np.float32(T_amb))

        names.append(name)

        if verbose and (i + 1) % 20 == 0:
            print(f'  [{split}] {i+1}/{n_samples}')

    # Write split file
    with open(os.path.join(out_dir, f'{split}.txt'), 'w') as f:
        f.write('\n'.join(names) + '\n')

    print(f'[{split}] {n_samples} samples saved to {out_dir}/')
    return names


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Generate synthetic HiddenFruits thermal dataset'
    )
    parser.add_argument('--out-dir', type=str,
                        default='datasets/HiddenFruits',
                        help='Output root directory')
    parser.add_argument('--n-train', type=int, default=100)
    parser.add_argument('--n-val',   type=int, default=0,
                        help='Number of validation samples, listed in val.txt '
                             '(default 0: no validation split). The train and test '
                             'samples do not depend on this number.')
    parser.add_argument('--n-test',  type=int, default=30)
    parser.add_argument('--height',  type=int, default=240)
    parser.add_argument('--width',   type=int, default=320)
    parser.add_argument('--frames',  type=int, default=4,
                        help='Number of thermal frames per sample')
    parser.add_argument('--seed',    type=int, default=42)
    parser.add_argument('--mode', default='heat_pulse',
                        choices=['heat_pulse', 'passive', 'low_contrast'],
                        help='Thermal acquisition mode: '
                             '"heat_pulse" = active heat-gun pulse '
                             '(fruit ΔT 15-40°C, bg ΔT 3-8°C); '
                             '"passive" = natural diurnal heating '
                             '(fruit ΔT 1-4°C, bg ΔT 0.5-2°C); '
                             '"low_contrast" = reduced material gap + '
                             'overlapping initial temps + higher noise '
                             '(designed to challenge trivial baselines).')
    parser.add_argument('--species', default='apple',
                        choices=['apple', 'orange', 'pear'],
                        help='Fruit species: controls thermophysical parameters '
                             '(alpha/k ranges) and RGB hue. '
                             'apple = Malus domestica (default); '
                             'orange = Citrus sinensis (waxy peel, lower alpha/k); '
                             'pear = Pyrus communis (similar to apple, shifted ranges).')
    parser.add_argument('--occlude-rgb', action='store_true',
                        help='Replace fruit pixels in RGB with background foliage '
                             'texture (fruits visually hidden; thermal unchanged). '
                             'Use to create the hidden-object RGB-ablation dataset.')
    parser.add_argument('--legacy-border', action='store_true',
                        help='Border rule of earlier versions of this tool (edge pixels take '
                             'the Laplacian of their inner neighbour), which reproduces their '
                             'samples exactly. Default: zero-flux borders, as in the physics '
                             'loss.')
    parser.add_argument('--smoke-test', action='store_true',
                        help='Generate tiny dataset for quick sanity check '
                             '(20 train, 8 test, 120x160, 4 frames)')
    args = parser.parse_args()

    if args.smoke_test:
        args.out_dir = 'datasets/HiddenFruits_SmokeTest'
        args.n_train = 20
        args.n_test  = 8
        args.height  = 120
        args.width   = 160
        args.frames  = 4
        print('[smoke-test] Generating tiny dataset ...')

    if args.n_val < 0:
        parser.error(f'--n-val must not be negative, got {args.n_val}')
    old_val = os.path.join(args.out_dir, 'val.txt')
    if args.n_val == 0 and os.path.exists(old_val):
        parser.error(f'{old_val} exists from an earlier run, and the trainer would '
                     'select its checkpoint on those old samples. Pass --n-val to '
                     'regenerate them, or delete val.txt.')

    print(f'Output dir  : {args.out_dir}')
    print(f'Species     : {args.species}')
    print(f'Mode        : {args.mode}')
    print(f'Occlude RGB : {args.occlude_rgb}')
    print(f'Resolution  : {args.height} x {args.width}')
    print(f'Frames      : {args.frames}')
    print(f'Interval    : {frame_interval(args.mode)} s between frames')
    print(f'Border      : {"legacy" if args.legacy_border else "zero-flux"}')
    print(f'Train/Val/Test : {args.n_train} / {args.n_val} / {args.n_test}')
    print()

    write_dataset(args.out_dir, 'train', args.n_train,
                  args.height, args.width, args.frames, args.seed,
                  mode=args.mode, occlude_rgb=args.occlude_rgb, species=args.species,
                  legacy_border=args.legacy_border)
    if args.n_val > 0:
        write_dataset(args.out_dir, 'val', args.n_val,
                      args.height, args.width, args.frames, args.seed,
                      mode=args.mode, occlude_rgb=args.occlude_rgb, species=args.species,
                      legacy_border=args.legacy_border)
    write_dataset(args.out_dir, 'test',  args.n_test,
                  args.height, args.width, args.frames, args.seed,
                  mode=args.mode, occlude_rgb=args.occlude_rgb, species=args.species,
                  legacy_border=args.legacy_border)

    print('\nDone.  Run the smoke test:')
    print('  python tools/smoke_test.py')


if __name__ == '__main__':
    main()
