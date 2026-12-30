"""
Compare the alpha and k maps of a trained physics encoder with the simulated ones.

tools/generate_synthetic_data.py stores the alpha map (pixels² per second), the k map
(per second) and the ambient temperature of every scene in Truth/<sample>.npz. This tool
runs the physics encoder of a checkpoint on the stored images and compares its maps with
them. Real data and KFuji have no such truth.

Units. At scale 1 a pixel of the input is a pixel of the truth. For another --scales value
the input is resized as in training, and alpha is compared in two units:
  source px     predicted / true alpha. A model trained with --scale-aware-pde is trained
                to give this at every scale.
  rescaled px   predicted / (true alpha * scale²). Without the option the physics loss
                counts the pixels of the resized image, which are 1/scale source pixels
                wide, so this is what such a model is trained to give.
k does not depend on the pixel size.

Where alpha can be learned. The scenes start with one temperature per object and one in the
background. Away from the borders between materials the temperature stays flat, its
Laplacian is zero but for sensor noise, and the heat equation holds for any alpha. Alpha is
therefore scored separately for the pixels within --band pixels of a border (counted in the
stored image) and for the rest. A border is where the true alpha or k changes, so it also
runs between two objects that touch. In the background of heat-pulse scenes the heat gets a
few pixels further than the default band, so the fit below can come out right for "the rest"
too; it rests on those few pixels and says nothing about the others. k enters the equation
wherever the temperature differs from ambient, and is scored over all pixels.

How to read a ratio (predicted / true). Three questions, three comparisons:
  against 1               Are the maps physically right?
  against "loss optimum"  Has the encoder learned what its physics loss asks for?
  "fit"                   What do the frames determine at all?
A model that had learned its physics loss would follow the loss optimum of the unit it was
trained in, scale by scale; the short runs tried, all with --legacy-head-init, do not. Compare
the trend across scales only for a model that is close to the optimum at all of them. A ratio
that is constant in source px
is not by itself the work of --scale-aware-pde: a network that hardly reacts to the scale of
its input gives that too. Compare models trained with and without the option, over several
seeds.

Both references have no network. They use the frames, times and ambient temperature that the
loader returns, so they are what the physics loss sees. With fewer than 3 frames there are
none.

"loss optimum": the maps, one alpha and one k per pixel, that minimise the physics loss of the
image: the equation plus 0.01 times the smoothness term. They are limited to values >= 0, like
the maps of the encoder. The smoothness term pulls alpha across the very borders where alpha is
scored, so the optimum is far from the truth there. It is computed for both units; at scale 1
they are the same.
  - A target, not a bound: it is computed per whole image, while one network is trained on
    crops at mixed scales and, in Stage 2, for the segmentation too.
  - The range term (weight 0.001) is left out. With it the medians near borders
    change by less than 0.5% (20 heat-pulse scenes at three scales, 20 passive ones at scale 1).
  - Where neither the frames nor the smoothness term fix a value, a ridge of 1e-10 of the
    diagonal picks the smallest one.
  - It takes most of the time: about 10 seconds per image for the scales 0.75, 1 and 1.25
    at 120x160, about 1 minute and 2.7 GB of memory at 240x320, on an idle CPU. It was not run
    on larger images; the tool stops if the machine has too little memory for it.
    Sequences without sensor noise take minutes per image.
    The solver runs on one CPU thread: the command sets OPENBLAS_NUM_THREADS and
    MKL_NUM_THREADS to 1 unless they are set already. To change that, set the variable of
    the library that scipy uses, normally OPENBLAS_NUM_THREADS. MKL_NUM_THREADS also sets
    the threads of the encoder on a CPU, which then runs about half as fast.
    --references-from takes the numbers from the --out-json file of an earlier call, for
    another checkpoint on the same data, as they stand there; --no-loss-optimum leaves
    them out.

"fit": for each image, and separately for objects and background, one alpha and one k by least
squares on the equation alone, without smoothing: alpha from the pixels of the area it is
scored on, k from all pixels. The ratio is the same in both units. Its limits:
  - It uses the estimate of the ambient temperature that the loss of the checkpoint used
    (--ambient of tools/train_synthetic.py), as the loss optimum does. The 10th percentile
    of the last frame is too high while the background still cools, and the fitted k of the
    background is too then. The column "true T_amb" repeats the fit with the true ambient
    temperature.
  - Noise in the Laplacian pulls alpha towards zero where the Laplacian is weak.
  - Frames are further apart than the time steps of the simulation.
  - Resizing blends the two sides of a border, which distorts alpha there. In the
    background the fit then fails altogether: at scales other than 1, read the objects.
The fit is not bounded: a ratio near or below zero means that the data do not determine it.

Reported, pooled over the pixels of the split; pixels labelled 255 are left out:
  true, model   median of the true and of the predicted map
  ratio         median of predicted / true; 1 is perfect
  within x2     share of the pixels within a factor of 2 of the truth
  informative   yes if the fit puts at least half of these pixels within a factor of 2 of
                the truth; the share stands beside it. NO means that a factor of 2 is too
                strict a test there, not that any value is right: a ratio far from the fit
                still shows an error. Always NO for alpha away from borders
  contrast      background median / object median, for the true and the predicted map
  rank          Spearman correlation between the predicted and the true map over the pixels
                of one image, averaged over images. Images in which either map is constant
                have none and are left out; their number is given. The true map has a few
                values only, so a prediction without equal values cannot reach 1 even if it
                orders all materials correctly: the highest possible value stands beside it.
The table shows scale 1 (or the first scale, if 1 is not asked for). The last lines, one per
scale, start with ALPHA. --out-json holds all numbers of all scales. A number that cannot be
computed is shown as "-": no such pixels, or no reference.

Usage:
    python tools/eval_physics_maps.py --ckpt logs/run/ckpt/best.pth \\
        --data-dir datasets/HiddenFruits_HeatPulse --scales 0.75 1 1.25 \\
        --out-json logs/physics_maps.json

Checkpoints of tools/train_synthetic.py and train_privacy.py are accepted, Stage 1 files
included, and the physics_encoder.pth of tools/pretrain_physics_unlabeled.py. The model
settings come from the checkpoint.
"""

import os
import sys
import json
import pickle
import hashlib
import argparse

# One thread for the solver of the loss optimum: on all cores it is no faster on an idle
# machine and many times slower when other processes run. Read when numpy is loaded, and set
# only for the command, so that importing this file changes nothing for the caller.
if __name__ == '__main__':
    for _name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(_name, '1')

import numpy as np
import scipy.sparse as sp
import torch
from PIL import Image
from scipy.linalg import solveh_banded
from scipy.ndimage import distance_transform_edt
from scipy.sparse.linalg import cg

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from dataloader.thermal_sequence_dataset import (
    AMBIENT_ESTIMATES, ThermalSequenceDataset, ThermalSequenceValPre,
)
from losses.physics_loss import PDEResidualLoss, prepare_times
from models.encoders.physics_encoder import PhysicsEncoder
from tools.eval_time_controls import _json_safe
from tools.inspect_checkpoint import load_model_for_eval
from tools.metrics import IGNORE_LABEL

REGIONS = ('objects', 'background', 'both')
AREAS = ('border', 'rest')                 # alpha; k is scored over all pixels
SOURCE, RESCALED = 'source px', 'rescaled px'
EXACT = 1e-9                               # error allowed in the loss optimum, in units of alpha and k


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def resize(image, scale, resample):
    """A 2-D or RGB array resized like in ThermalSequenceTrainPre."""
    h, w = image.shape[:2]
    return np.array(Image.fromarray(image).resize((int(w * scale), int(h * scale)), resample))


class RescaledValPre(ThermalSequenceValPre):
    """The validation preprocessing after the rescaling of the training loader."""

    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def __call__(self, rgb, thermal_seq, label):
        return super().__call__(resize(rgb, self.scale, Image.BILINEAR),
                                self.frames(thermal_seq),
                                resize(label, self.scale, Image.NEAREST))

    def frames(self, thermal_seq):
        return np.stack([resize(f, self.scale, Image.BILINEAR) for f in thermal_seq])


def check_truth(data_dir, names):
    """Stop unless every sample has its stored truth and thermal frames."""
    again = ('Only tools/generate_synthetic_data.py writes the true maps: datasets of its earlier '
             'versions have none and must be generated again, folders made by '
             'tools/rescale_thermal_contrast.py have none by design (for low contrast with true '
             'maps, use the generator with --mode low_contrast), and real data have none.')
    truth = os.path.join(data_dir, 'Truth')
    if not os.path.isdir(truth):
        raise SystemExit(f'ERROR: {data_dir} has no Truth/ folder, so there is nothing to compare '
                         f'with. {again}')
    for folder, ext in (('Truth', '.npz'), ('Thermal', '.npy')):
        missing = [n for n in names if not os.path.exists(os.path.join(data_dir, folder, n + ext))]
        if missing:
            raise SystemExit(f'ERROR: {len(missing)} of {len(names)} samples have no {ext} file in '
                             f'{os.path.join(data_dir, folder)}: {", ".join(missing[:5])}. {again}')


def check_labels(data_dir, names):
    """The sizes (h, w) of the labels. Stops unless they hold 0, 1 and 255 only, and a 0 or 1
    at all."""
    labelled, sizes = False, set()
    for name in names:
        with Image.open(os.path.join(data_dir, 'Label', name + '.png')) as im:
            values = np.unique(np.array(im.convert('L')))
            sizes.add(im.size[::-1])
        if not np.isin(values, (0, 1, IGNORE_LABEL)).all():
            raise SystemExit(f'ERROR: the label of {name} holds {values.tolist()}, expected 0 '
                             f'(background), 1 (object) and {IGNORE_LABEL} (not labelled)')
        labelled = labelled or (values != IGNORE_LABEL).any()
    if not labelled:
        raise SystemExit(f'ERROR: every pixel of the {len(names)} label(s) is {IGNORE_LABEL} (not '
                         'labelled), so there is nothing to score.')
    return sizes


def border_band(alpha, k, band):
    """Pixels within `band` pixels of a change of the true material (the pixels on both
    sides of the change are at distance 1)."""
    edge = np.zeros(alpha.shape, bool)
    for m in (alpha, k):
        dy, dx = m[1:] != m[:-1], m[:, 1:] != m[:, :-1]
        edge[1:] |= dy
        edge[:-1] |= dy
        edge[:, 1:] |= dx
        edge[:, :-1] |= dx
    if not edge.any():
        return edge
    return distance_transform_edt(~edge) + 1 <= band


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------

def _median(x):
    return float(np.median(x)) if len(x) else float('nan')


def _ranks(x):
    """Ranks of x from 1; equal values share their mean rank."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse.reshape(-1)]


def spearman(pred, true):
    """(rank correlation, highest value for a pred without equal values), or None if either
    map is constant."""
    if len(true) < 2 or (pred == pred[0]).all() or (true == true[0]).all():
        return None
    p, t = _ranks(pred), _ranks(true)
    untied = np.sqrt((len(t) ** 2 - 1) / 12)               # deviation of the ranks 1..n
    return (float(np.mean((p - p.mean()) * (t - t.mean())) / (p.std() * t.std())),
            float(t.std() / untied))


def compare(pred, true):
    """Medians and ratio of paired pixel values (the true ones are positive)."""
    ratio = pred / true
    return {'n_pixels': len(true), 'true_median': _median(true), 'pred_median': _median(pred),
            'median_ratio': _median(ratio),
            'within_factor_2': float(np.mean((ratio >= .5) & (ratio <= 2))) if len(ratio)
            else float('nan')}


def score_map(images, factor=1.0):
    """
    Scores of one map over a split.

    images: per image (predicted values, true values, object flags), 1-D arrays over the
            pixels to score. Pixels without a prediction (NaN) are left out.
    factor: the true values are multiplied by it.
    """
    images = [tuple(a[np.isfinite(p)] for a in (p, t * factor, o)) for p, t, o in images]
    pred, true, obj = (np.concatenate(a) for a in zip(*images))
    out = {'objects': compare(pred[obj], true[obj]),
           'background': compare(pred[~obj], true[~obj]), 'both': compare(pred, true)}

    def contrast(key):
        low = out['objects'][key]
        return out['background'][key] / low if low else float('nan')
    ranks = [spearman(p, t) for p, t, _ in images]
    found = [r for r in ranks if r is not None]
    mean = np.mean(found, axis=0) if found else (float('nan'),) * 2
    out.update(contrast_true=contrast('true_median'), contrast_pred=contrast('pred_median'),
               rank=float(mean[0]), rank_highest=float(mean[1]), rank_images=len(found),
               rank_images_left_out=len(ranks) - len(found))
    return out


# ---------------------------------------------------------------------------
# References without a network
# ---------------------------------------------------------------------------

def loss_terms(frames, times, T_amb, pixel_size=None):
    """
    The terms (dT_dt, lap, excess) of the loss's equation for one image, [T-2, H, W] each.

    frames [T, H, W] and times [T] as tensors; pixel_size (y, x) in source pixels, or None for
    the unit of the resized image.
    """
    seq = frames[None].double()
    size = None if pixel_size is None else torch.tensor([pixel_size], dtype=torch.float64)
    terms = PDEResidualLoss().equation_terms(
        seq, torch.full((1, 1, 1, 1), float(T_amb), dtype=torch.float64),
        prepare_times(times, 1, len(frames), seq), size)
    return [t[0].numpy() for t in terms]


def fit_alpha_k(dT_dt, lap, excess, mask):
    """Least-squares (alpha, k) of dT_dt = alpha * lap - k * excess, arrays [frames, H, W],
    over the pixels of mask. NaN if the pixels do not determine both."""
    A = np.stack([lap[:, mask].ravel(), -excess[:, mask].ravel()], axis=1)
    if len(A) >= 2:
        (alpha, k), _, rank, _ = np.linalg.lstsq(A, dT_dt[:, mask].ravel(), rcond=None)
        if rank == 2:
            return alpha, k
    return np.nan, np.nan


def fit_maps(terms, masks, obj, valid):
    """
    The fit as maps {'border': alpha, 'rest': alpha, 'k': k}, constant per region and NaN
    where there is none. terms as loss_terms() returns them; masks {'border', 'rest'}.
    """
    maps = {name: np.full(obj.shape, np.nan) for name in (*masks, 'k')}
    for region in (valid & obj, valid & ~obj):
        for name, mask in masks.items():
            maps[name][region & mask] = fit_alpha_k(*terms, region & mask)[0]
        maps['k'][region] = fit_alpha_k(*terms, region)[1]
    return maps


def _filter_matrix(kernel, h, w):
    """The 3x3 correlation with `kernel` as a sparse matrix on the h * w pixels in row order,
    with replicated edge pixels like in the loss."""
    index = np.arange(h * w).reshape(h, w)
    padded = np.pad(index, 1, mode='edge')
    columns = np.stack([padded[i:i + h, j:j + w].ravel() for i in range(3) for j in range(3)], 1)
    return sp.csr_matrix((np.tile(np.asarray(kernel, np.float64).ravel(), h * w), columns.ravel(),
                          np.arange(0, 9 * h * w + 1, 9)), shape=(h * w, h * w))


def optimum_bytes(h, w):
    """Memory of the band matrix that loss_optimum() solves for an image of h x w pixels."""
    return 8 * 2 * h * w * (4 * min(h, w) + 5)


def _solve_band(A, b):
    """x of A x = b, exactly, for a symmetric positive definite sparse band matrix A."""
    A = sp.triu(A).tocoo()
    width = int((A.col - A.row).max())
    band = np.zeros((width + 1, len(b)), order='F')
    band[width + A.row - A.col, A.col] = A.data
    return solveh_banded(band, b, overwrite_ab=True, overwrite_b=True)


def _pair_inverse(A, free):
    """The inverse of A without all its entries between pixels (alpha and k of a pixel stand next
    to each other) and without the values that are not free: a preconditioner."""
    d, i = A.diagonal(), np.flatnonzero(free)
    cross = A.diagonal(1)[::2] * (free[::2] & free[1::2])
    det = d[::2] * d[1::2] - cross ** 2
    main, side = np.empty(len(d)), np.zeros(len(d) - 1)
    main[::2], main[1::2], side[::2] = d[1::2] / det, d[::2] / det, -cross / det
    return sp.diags([side, main, side], [-1, 0, 1], format='csr')[i][:, i]


class NotFound(RuntimeError):
    """_minimise_positive() did not settle which values are 0."""


def _minimise_positive(A, b):
    """
    The x >= 0 that minimises x·Ax / 2 - b·x, for the matrix A of loss_optimum().

    An active set: solve for the values that are not held at 0, then hold those that came out
    negative and release those whose gradient is negative, until nothing changes. Conjugate
    gradients, first with a loose and then with a tighter tolerance, find which values are 0;
    the exact solver confirms or corrects that, and the result is always its solution.
    """
    diagonal = A.diagonal()
    free, x = np.ones(len(b), bool), np.zeros(len(b))
    for tolerance, steps in ((1e-4, 30), (1e-6, 30), (EXACT, 200)):
        for _ in range(steps):
            i = np.flatnonzero(free)
            y = np.zeros(len(b))
            if len(i):
                part = A[i][:, i]
                y[i] = (_solve_band(part, b[i]) if tolerance == EXACT else
                        cg(part, b[i], x0=x[i], rtol=tolerance / 100, maxiter=300,
                           M=_pair_inverse(A, free))[0])
            x = y
            # The step that would bring a held value to its own optimum, in the unit of x
            step = (b - A @ x) / diagonal
            wrong = np.where(free, x < -tolerance, step > tolerance)
            if not wrong.any():
                break
            free ^= wrong
        else:
            if tolerance == EXACT:
                raise NotFound('the loss optimum was not found in 200 steps; pass '
                               '--no-loss-optimum to leave it out')
    return np.maximum(x, 0)


def loss_optimum(terms, ridge=1e-10):
    """
    The maps (alpha, k), [H, W] each and >= 0, that minimise PDEResidualLoss without its range
    term:

        mean((dT_dt - alpha * lap + k * excess)²) + weight * (smooth(alpha) + smooth(k))

    A quadratic problem with bounds, solved exactly: see _minimise_positive(). Its matrix is a
    band matrix if the pixels are numbered along the shorter side of the image. The diagonal
    is raised by the share ridge, which keeps the system solvable where neither term fixes a
    value.
    """
    loss = PDEResidualLoss()
    wide = terms[0].shape[1] < terms[0].shape[2]
    if wide:                      # the smoothness term is the same for a transposed image
        terms = [t.transpose(0, 2, 1) for t in terms]
    _, h, w = terms[0].shape
    n = h * w
    dT_dt, lap, excess = (t.reshape(-1, n) for t in terms)
    smooth = sum(m.T @ m for m in (_filter_matrix(kernel[0, 0], h, w)
                                   for kernel in (loss.sobel_x, loss.sobel_y)))
    # alpha and k of a pixel stand next to each other
    A = sp.kron(loss.smoothness_weight * smooth, sp.identity(2), 'csr')
    a, k = np.arange(0, 2 * n, 2), np.arange(1, 2 * n, 2)
    cross = -(lap * excess).mean(0)
    A = A + sp.csr_matrix((np.concatenate([(lap ** 2).mean(0), (excess ** 2).mean(0), cross, cross]),
                           (np.concatenate([a, k, a, k]), np.concatenate([a, k, k, a]))), A.shape)
    b = np.empty(2 * n)
    b[a], b[k] = (dT_dt * lap).mean(0), -(dT_dt * excess).mean(0)
    x = _minimise_positive((A + ridge * sp.diags(A.diagonal())).tocsr(), b)
    maps = x[a].reshape(h, w), x[k].reshape(h, w)
    return tuple(m.T for m in maps) if wide else maps


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

UNITS = {'optimum_source_px': 'alpha_source_px', 'optimum_rescaled_px': 'alpha_rescaled_px'}


@torch.no_grad()
def evaluate(encoder, data_dir, list_file, scale, num_frames, thermal_dt, device='cpu', band=3,
             max_samples=None, with_optimum=True, ambient='percentile'):
    """
    Scores of the encoder and of the references at one scale, over the samples of list_file.
    ambient: the estimate of the ambient temperature that the references use.
    """
    dataset = ThermalSequenceDataset(
        {'rgb_root': os.path.join(data_dir, 'RGB'),
         'thermal_root': os.path.join(data_dir, 'Thermal'),
         'gt_root': os.path.join(data_dir, 'Label'),
         'eval_source': list_file}, 'val', RescaledValPre(scale), num_frames,
        frame_interval=thermal_dt, ambient=ambient)
    dataset.file_names = dataset.file_names[:max_samples]

    pixels, factors, stored_frames = {}, [], set()
    for i, name in enumerate(dataset.file_names):
        sample = dataset[i]
        label = sample['label'].numpy()
        with np.load(os.path.join(data_dir, 'Truth', name + '.npz')) as f:
            alpha, k, T_amb = f['alpha'], f['k'], float(f['T_amb'])
        stored = np.load(os.path.join(data_dir, 'Thermal', name + '.npy'), mmap_mode='r').shape
        if not alpha.shape == k.shape == stored[1:]:
            raise ValueError(f'{name}: the true maps have shape {alpha.shape} and {k.shape}, the '
                             f'thermal frames {stored[1:]}')
        stored_frames.add(stored[0])

        near = border_band(alpha, k, band).astype(np.uint8)
        near, alpha, k = (resize(m, scale, Image.NEAREST) for m in (near, alpha, k))
        masks = {'border': near == 1, 'rest': near == 0}
        valid, obj = label != IGNORE_LABEL, label == 1
        pixel_size = [old / new for new, old in zip(label.shape, stored[1:])]
        factors.append(1 / (pixel_size[0] * pixel_size[1]))

        a, b, _ = encoder(sample['thermal_seq'][None].to(device), sample['data'][None].to(device),
                          times=sample['times'][None].to(device))
        a, b = (m[0, 0].cpu().numpy().astype(np.float64) for m in (a, b))
        maps = {'model': {'border': a, 'rest': a, 'k': b}}
        if len(sample['times']) >= 3:
            def terms(ambient, size):
                return loss_terms(sample['thermal_seq'], sample['times'], ambient, size)
            source = terms(sample['T_amb'], pixel_size)
            maps['fit'] = fit_maps(source, masks, obj, valid)
            maps['fit_true_T_amb'] = fit_maps(terms(T_amb, pixel_size), masks, obj, valid)
            if with_optimum:
                try:
                    best = {'optimum_source_px': loss_optimum(source)}
                    best['optimum_rescaled_px'] = (
                        best['optimum_source_px'] if pixel_size == [1, 1]
                        else loss_optimum(terms(sample['T_amb'], None)))
                except NotFound as e:
                    raise SystemExit(f'ERROR: {name} at scale {scale:g}: {e}')
                maps.update({s: {'border': a, 'rest': a, 'k': b} for s, (a, b) in best.items()})
        for s, by_name in maps.items():
            for m, values in by_name.items():
                use = valid & masks[m] if m in masks else valid
                pixels.setdefault((s, m), []).append(
                    (values[use], (k if m == 'k' else alpha)[use], obj[use]))

    # Sizes are rounded down in the resizing, so images of odd size differ from scale² a little
    factor = float(np.mean(factors))

    def scores(source, *units):
        """units: keys to report alpha under. None if there is no such reference."""
        if (source, 'k') not in pixels:
            return None
        out = {u: {a: score_map(pixels[source, a], factor if u == 'alpha_rescaled_px' else 1.0)
                   for a in AREAS} for u in units}
        out['k'] = score_map(pixels[source, 'k'])
        return out

    # The fit is made in source pixels; a loss that counts rescaled pixels gives it times the
    # factor, compared with truth times the factor. The ratio is the same in both units. Each
    # loss optimum is compared in the unit of its own loss.
    return {'scale': scale, 'input_size': list(label.shape), 'rescaled_factor': factor,
            'stored_frames': sorted(stored_frames), 'model': scores('model', *UNITS.values()),
            'fit': scores('fit', 'alpha_source_px'),
            'fit_true_T_amb': scores('fit_true_T_amb', 'alpha_source_px'),
            **{s: scores(s, unit) for s, unit in UNITS.items()}}


# ---------------------------------------------------------------------------
# The loss optimum of an earlier call
# ---------------------------------------------------------------------------

def content_hashes(data_dir, names):
    """SHA-1 over the files of the samples in each folder that the references depend on."""
    out = {}
    for folder, ext in (('Truth', '.npz'), ('Thermal', '.npy'), ('Times', '.npy'), ('Label', '.png')):
        digest = hashlib.sha1()
        for name in names:
            path = os.path.join(data_dir, folder, name + ext)
            if os.path.exists(path):                       # Times/ is optional
                with open(path, 'rb') as f:
                    digest.update(f'{name} {os.path.getsize(path)} '.encode() + f.read())
        out[folder] = digest.hexdigest()
    return out


def read_references(path, comparison, scales):
    """
    The loss optimum per scale, {scale: {'optimum_source_px': ..., 'optimum_rescaled_px': ...}},
    from the --out-json file of an earlier call. Stops with the first difference unless the file
    describes the same comparison (the entries that main() puts into `comparison`). The numbers
    themselves are taken as they stand in the file.
    """
    def stop(why):
        raise SystemExit(f'ERROR: --references-from {path}: {why}')

    try:
        with open(path) as f:
            report = json.load(f)
    except (OSError, ValueError) as e:
        stop(f'cannot be read ({e})')
    damaged = 'not an --out-json file of this tool, or changed'
    if not isinstance(report, dict) or not isinstance(report.get('scales'), list):
        stop(damaged)
    for key, here in comparison.items():
        # Files written before the entry existed all used the percentile
        there = report.get(key, 'percentile' if key == 'ambient' else None)
        if key == 'sha1':
            for folder, digest in here.items():
                if not isinstance(there, dict) or there.get(folder) != digest:
                    stop(f'made with other files in {folder}/')
        elif key == 'data_dir':
            if not isinstance(there, str) or os.path.realpath(there) != os.path.realpath(here):
                stop(f'data_dir is {there} there and {here} here')
        elif there != here:
            if key == 'samples' and isinstance(there, list):
                stop(f'other samples ({len(there)} there, {len(here)} here)')
            stop(f'{key} is {there} there and {here} here')
    try:
        found = {r['scale']: {s: r[s] for s in UNITS} for r in report['scales']}
    except (KeyError, TypeError):
        stop(damaged)
    for scale in scales:
        if scale not in found:
            stop(f'holds no scale {scale:g}')
        if None in found[scale].values():
            stop('holds no loss optimum (made with --no-loss-optimum, or with fewer than 3 frames)')
        for s, unit in UNITS.items():
            if not _is_complete(found[scale][s], unit):
                stop(damaged)
    return found


def _is_complete(scores, unit):
    """Whether scores, as evaluate() gives them for a loss optimum, hold every number that the
    output shows."""
    try:
        cells = [scores[unit][area][region] for area in AREAS for region in REGIONS]
        cells += [scores['k'][region] for region in REGIONS]
        return all(isinstance(cell, dict) and isinstance(cell['median_ratio'], (int, float, type(None)))
                   for cell in cells)
    except (KeyError, TypeError):
        return False


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------

def load_encoder(path, device, **overrides):
    """
    (physics encoder, settings) of a checkpoint. The settings are num_frames, thermal_dt,
    ambient (how its loss estimated the ambient temperature; 'percentile' if not recorded),
    trained_in (SOURCE, RESCALED, 'one scale' or 'unknown'), img_size (None if not recorded)
    and notes, a list of remarks on how the checkpoint was trained.
    """
    ckpt = torch.load(path, map_location='cpu')
    if isinstance(ckpt, dict) and 'encoder_state_dict' in ckpt:
        return _load_pretrained_encoder(path, ckpt, device, **overrides)

    model, cfg = load_model_for_eval(path, device, passes_times=True, allow_stage1=True, **overrides)
    notes = []
    if 'model_state' not in ckpt:
        trained_in = 'unknown'
        notes.append('a bare state dict does not say whether --scale-aware-pde was given')
    else:
        # Files without the entry were written before the option existed, or by train_privacy.py
        trained_in = SOURCE if ckpt.get('scale_aware_pde', False) else RESCALED
        if (ckpt.get('model_config') or {}).get('pde_unscaled_only', False):
            trained_in = 'one scale'      # the physics loss took no rescaled sample
    if isinstance(ckpt, dict) and ckpt.get('border_aware_pde', False):
        notes.append('trained with --border-aware-pde: the loss optimum shown is that of the '
                     'loss without the option')
    if cfg['time_mode'] not in (None, 'none'):
        notes.append(f'trained with --time-mode {cfg["time_mode"]}, but given the frames as recorded')
    if cfg['w_pde'] == 0:
        notes.append('trained with --w-pde 0: no physics loss in Stage 2')
    for name in ('alpha', 'k'):
        if cfg[f'ablate_{name}']:
            notes.append(f'trained with --ablate-{name}: its {name} map is constant')
    return model.physics_encoder, {
        'num_frames': cfg['num_frames'], 'thermal_dt': cfg['thermal_dt'],
        'trained_in': trained_in, 'notes': notes, 'ambient': ckpt.get('ambient', 'percentile'),
        'img_size': cfg['img_size'] if ckpt.get('model_config') else None}


def _load_pretrained_encoder(path, ckpt, device, backbone_type=None, num_frames=None,
                             thermal_dt=None):
    """The same for a file of tools/pretrain_physics_unlabeled.py. All weights must match."""
    from tools.train_synthetic import _infer_model_config
    if backbone_type is not None:
        raise ValueError(f'{path} holds a physics encoder only: --backbone does not apply')
    args = ckpt.get('args') or {}
    num_frames = num_frames or args.get('num_frames')
    thermal_dt = thermal_dt or args.get('thermal_dt')
    if num_frames is None or thermal_dt is None:
        raise ValueError(f'{path} does not record its frames: pass --num-frames and --thermal-dt')
    state = ckpt['encoder_state_dict']
    cfg = _infer_model_config({'physics_encoder.' + k: v for k, v in state.items()})
    encoder = PhysicsEncoder(hidden_dim=cfg['physics_hidden_dim'], out_dim=cfg['physics_out_dim'],
                             thermal_encoder=cfg['thermal_encoder'], thermal_dt=thermal_dt)
    encoder.load_state_dict(state)
    print(f'  Loaded {path}: all weights matched (physics encoder only, {cfg["thermal_encoder"]})')
    return encoder.to(device).eval(), {
        'num_frames': num_frames, 'thermal_dt': thermal_dt, 'trained_in': 'one scale',
        'img_size': None, 'ambient': 'percentile',
        'notes': ['pre-training does not rescale images, so it says nothing about other scales',
                  'its loss took the ambient temperature as the 5th percentile of the first frame, '
                  'not as in the loss optimum and the fit']}


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _num(x, spec='.3g'):
    return '-' if x is None or np.isnan(x) else format(x, spec)


def fit_share(result, name, region):
    """Share of the pixels on which the fit comes within a factor of 2 of the truth, NaN without
    a fit. name: 'border', 'rest' or 'k'."""
    if not result['fit']:
        return float('nan')
    fit = result['fit']['k'] if name == 'k' else result['fit']['alpha_source_px'][name]
    return fit[region]['within_factor_2']


def is_informative(result, name, region):
    """Whether that share is at least one half; None if there is no fit. Never for alpha away
    from borders, where the frames do not determine it."""
    if name == 'rest':
        return False
    share = fit_share(result, name, region)
    return None if np.isnan(share) else share >= 0.5


def _informative_cell(result, name, region):
    flag = is_informative(result, name, region)
    if flag is None:
        return '-'
    if name == 'rest':
        return 'NO'
    # Rounded down, so that "NO (fit 50%)" cannot appear
    percent = int(100 * fit_share(result, name, region) + 1e-9)
    return f'{"yes" if flag else "NO"} (fit {percent}%)'


def print_table(result, band):
    h, w = result['input_size']
    # Ratio of the loss optimum in the unit of the table, source px
    columns = [result[s] for s in ('optimum_source_px', 'fit', 'fit_true_T_amb')]
    print(f'\nScale {result["scale"]:g} (input {h}x{w}); alpha in source pixels²/s, k in 1/s. '
          'Each ratio is a median of value / true.')
    line = '-' * 118
    print(f'{"":<25}{"":>9}{"":>10}{"model /":>10}{"within":>8}  |{"loss optimum":>13}'
          f'{"fit":>9}{"fit, true":>11}  |')
    print(f'{"":<25}{"true":>9}{"model":>10}{"true":>10}{"x2":>8}  |{"/ true":>13}'
          f'{"/ true":>9}{"T_amb":>11}  | informative')
    print(line)
    for name, title in (('border', f'alpha, <= {band} px from border'),
                        ('rest', 'alpha, elsewhere'), ('k', 'k, all pixels')):
        def pick(source):
            return source['k'] if name == 'k' else source['alpha_source_px'][name]
        print(title)
        for region in REGIONS:
            r = pick(result['model'])[region]
            o, f, g = (pick(s)[region]['median_ratio'] if s else None for s in columns)
            flag = '' if region == 'both' else _informative_cell(result, name, region)
            print(f'  {region:<23}{_num(r["true_median"]):>9}{_num(r["pred_median"]):>10}'
                  f'{_num(r["median_ratio"]):>10}{_num(r["within_factor_2"], ".0%"):>8}  |'
                  f'{_num(o):>13}{_num(f):>9}{_num(g):>11}  | {flag}'.rstrip())
    print(line)
    model = result['model']
    for name, s in (('alpha near borders', model['alpha_source_px']['border']), ('k', model['k'])):
        left = s['rank_images_left_out']
        print(f'{name + ":":<20}median background / objects {_num(s["contrast_pred"])} '
              f'(true {_num(s["contrast_true"])})   rank {_num(s["rank"])} '
              f'(at most {_num(s["rank_highest"])} without ties)'
              + (f', {left} image(s) with a constant map left out' if left else ''))


def alpha_line(result, trained_in):
    """The one-line summary of a scale; scripts/run_scale_aware_pde.sh reads it by position.
    Objects and background stay apart: their true alpha differs by a factor of about 25, so
    one median over both can hide errors in each."""
    def ratio(source, unit, region):
        return _num(result[source] and result[source][unit]['border'][region]['median_ratio'])

    parts = []
    for region in ('objects', 'background'):
        both = [f'{ratio(a, UNITS["optimum_source_px"], region)} {SOURCE} '
                f'{ratio(b, UNITS["optimum_rescaled_px"], region)} {RESCALED}'
                for a, b in (('model', 'model'), tuple(UNITS))]
        parts.append(f'{region} model {both[0]}, loss optimum {both[1]}, '
                     f'fit {ratio("fit", "alpha_source_px", region)}')
    return f'ALPHA scale {result["scale"]:g}: {"; ".join(parts)}; trained in: {trained_in}'


LEGEND = """
How to read it:
  true, model     medians of the true and of the predicted map
  model / true    are the maps physically right? 1 is; "within x2" is the share of the pixels
                  between half and twice the truth
  loss optimum    the positive maps that minimise the physics loss of each image. The loss also
                  smooths across borders, so this is not 1. A model close to it has learned what
                  its physics loss asks for. A target, not a bound: one network is trained on crops
                  at mixed scales and, in Stage 2, for the segmentation too.
  fit             what the frames determine at all: one value for all objects of an image and one
                  for its background, from the heat equation alone. "true T_amb": with the true
                  ambient temperature, which the loss has to estimate.
  informative     yes if the fit is within x2 on at least half of the pixels (its share is in
                  brackets). NO: with the ambient temperature that the loss estimates, the fit
                  does not get that close, so do not judge the model by a factor of 2 there; a
                  ratio far from the fit still shows an error.
                  Always NO for alpha away from borders, where any alpha fits the equation.
  background /    how far apart the two materials are, as predicted and in truth
  objects
  rank            does the map order the pixels like the truth? 0: no, negative: in reverse. The
                  value after "at most" is reached by a map that orders the materials correctly.

Alpha near borders at each scale, median of value / true (source px: alpha per stored pixel;
rescaled px: per pixel of the resized image). A model that had learned its physics loss would
follow the loss optimum in the unit it was trained in, scale by scale; the short runs tried,
all with the earlier initial scale of the output layers (--legacy-head-init), do not.
Compare the trend only for a model that is close to it at all scales, and compare runs with and
without --scale-aware-pde over several seeds: a network that ignores the scale is constant in
source px."""


def main():
    parser = argparse.ArgumentParser(
        description='Compare the alpha and k maps of a physics encoder with the simulated ones')
    parser.add_argument('--ckpt', required=True,
                        help='checkpoint of tools/train_synthetic.py or train_privacy.py (Stage 1 '
                             'files included), or of tools/pretrain_physics_unlabeled.py')
    parser.add_argument('--data-dir', required=True,
                        help='dataset of tools/generate_synthetic_data.py, with its Truth/ folder')
    parser.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    parser.add_argument('--backbone', default=None,
                        choices=['stub', 'vmamba_tiny', 'vmamba_small'],
                        help='default: from the checkpoint')
    parser.add_argument('--num-frames', type=int, default=None,
                        help='default: from the checkpoint')
    parser.add_argument('--thermal-dt', type=float, default=None,
                        help='seconds between frames for samples without a Times/ file '
                             '(default: from the checkpoint)')
    parser.add_argument('--scales', type=float, nargs='+', default=[1.0],
                        help='resize the input by these factors (default 1; training uses 0.75, '
                             '1 and 1.25)')
    parser.add_argument('--band', type=int, default=3,
                        help='width in stored pixels of the area near a border (default 3)')
    parser.add_argument('--max-samples', type=int, default=None,
                        help='use only the first samples of the split')
    parser.add_argument('--no-loss-optimum', action='store_true',
                        help='leave out the reference "loss optimum", which takes most of the time '
                             'on a CPU')
    parser.add_argument('--references-from', metavar='JSON', default=None,
                        help='take the loss optimum from the --out-json file of an earlier call on the '
                             'same data with the same settings, for any checkpoint. The data files '
                             'and settings are checked, the numbers in the file are not')
    parser.add_argument('--out-json', default=None, help='also write all numbers here')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    if not all(s > 0 and np.isfinite(s) for s in args.scales) or len(set(args.scales)) < len(args.scales):
        parser.error(f'--scales must be positive and different, got {args.scales}')
    for name in ('band', 'max_samples', 'num_frames', 'thermal_dt'):
        if getattr(args, name) is not None and not getattr(args, name) > 0:
            parser.error(f'--{name.replace("_", "-")} must be positive')
    if args.references_from and args.no_loss_optimum:
        parser.error('--references-from and --no-loss-optimum exclude each other')
    data_dir, ckpt_path, references, out = (
        p if p is None or os.path.isabs(p) else os.path.join(_ROOT, p)
        for p in (args.data_dir, args.ckpt, args.references_from, args.out_json))
    list_file = os.path.join(data_dir, f'{args.split}.txt')
    for path in (list_file, ckpt_path, references):
        if path and not os.path.isfile(path):
            parser.error(f'{path} does not exist')
    with open(list_file) as f:
        names = [line.strip() for line in f if line.strip()][:args.max_samples]
    if not names:
        parser.error(f'{list_file} lists no samples')
    check_truth(data_dir, names)
    sizes = check_labels(data_dir, names)
    for scale in args.scales:
        for h, w in sizes:
            if min(int(h * scale), int(w * scale)) < 8:
                parser.error(f'--scales {scale:g} leaves an image of {int(h * scale)}x{int(w * scale)} '
                             f'pixels ({h}x{w} stored); at least 8 a side are needed')
    solve = not args.no_loss_optimum and not references
    if solve and hasattr(os, 'sysconf'):
        need, (h, w) = max((optimum_bytes(*(int(n * max(args.scales)) for n in size)), size)
                           for size in sizes)
        have = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
        if need > 0.9 * have:
            parser.error(f'the loss optimum of images of {h}x{w} at scale {max(args.scales):g} needs '
                         f'{need / 1e9:.0f} GB of memory, this machine has {have / 1e9:.0f} GB: pass '
                         '--no-loss-optimum or smaller --scales')

    try:
        encoder, cfg = load_encoder(ckpt_path, args.device, backbone_type=args.backbone,
                                    num_frames=args.num_frames, thermal_dt=args.thermal_dt)
    except (ValueError, RuntimeError, pickle.UnpicklingError, EOFError) as e:
        raise SystemExit(f'ERROR: {ckpt_path} cannot be used: {e}')
    # What the loss optimum depends on, besides the scale. Nothing here belongs to the checkpoint
    # except the number and the distance of the frames and the ambient estimate.
    comparison = {'data_dir': data_dir, 'split': args.split, 'samples': names, 'band': args.band,
                  'num_frames': cfg['num_frames'], 'thermal_dt': cfg['thermal_dt'],
                  'ambient': cfg['ambient'], 'sha1': content_hashes(data_dir, names)}
    earlier = read_references(references, comparison, args.scales) if references else {}
    results = [{**evaluate(encoder, data_dir, list_file, scale, cfg['num_frames'], cfg['thermal_dt'],
                           args.device, args.band, args.max_samples, solve, cfg['ambient']),
                **earlier.get(scale, {})} for scale in args.scales]

    print(f'\nPhysics maps against the truth: {ckpt_path}')
    print(f'Data: {list_file} ({len(names)} samples)   alpha trained in: {cfg["trained_in"]}')
    if results[0]['fit']:
        print(f'Ambient temperature in the {"fit" if args.no_loss_optimum else "loss optimum and the fit"}: '
              f'{AMBIENT_ESTIMATES[cfg["ambient"]]}.')
    if references:
        print(f'Loss optimum taken from {references}.')
    if cfg['img_size'] and sizes != {tuple(cfg['img_size'])}:
        print(f'Trained on {cfg["img_size"][0]}x{cfg["img_size"][1]} crops; evaluated on whole images '
              f'at their stored size, {" and ".join(f"{h}x{w}" for h, w in sorted(sizes))}, where the '
              'truth is defined.')
    for note in cfg['notes']:
        print(f'NOTE: {note}.')
    shown = next((r for r in results if r['scale'] == 1), results[0])
    stored = shown['stored_frames']
    if stored != [cfg['num_frames']]:
        used = ('the model' if not shown['fit'] else 'the model and the fit' if args.no_loss_optimum
                else 'the model, the loss optimum and the fit')
        print(f'NOTE: the loader resamples the {" or ".join(map(str, stored))} stored frames to '
              f'{cfg["num_frames"]}, for {used}.')
    if not shown['fit']:
        print(f'NOTE: no loss optimum and no fit: with {cfg["num_frames"]} frame(s) per sample the '
              'physics loss has no equation (it needs 3).')
    elif args.no_loss_optimum:
        print('NOTE: loss optimum left out (--no-loss-optimum).')
    print_table(shown, args.band)
    print(LEGEND)
    for r in results:
        print(alpha_line(r, cfg['trained_in']))

    if out:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        for r in results:
            r['informative'] = {name: {region: is_informative(r, name, region)
                                       for region in REGIONS[:2]} for name in (*AREAS, 'k')}
        report = {'ckpt': ckpt_path, 'n_samples': len(names), 'trained_in': cfg['trained_in'],
                  'notes': cfg['notes'], **comparison, 'references_from': references,
                  'scales': results}
        with open(out, 'w') as f:
            json.dump(_json_safe(report), f, indent=2, allow_nan=False)
        print(f'Saved: {out}')


if __name__ == '__main__':
    main()
