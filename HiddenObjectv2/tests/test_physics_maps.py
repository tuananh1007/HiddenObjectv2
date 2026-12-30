"""tools/eval_physics_maps.py: units, regions, scores, the two references, and refusals."""

import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import ROOT, run_tool
from dataloader.thermal_sequence_dataset import ThermalSequenceTrainPre
from losses.physics_loss import PDEResidualLoss
from tools import eval_physics_maps as tool
from tools import generate_synthetic_data as generator
from tools.pretrain_physics_unlabeled import PhysicsEncoder

SCALES = (0.75, 1, 1.25)


class TrueMaps:
    """Stand-in for the encoder: returns the true maps of the test scenes in turn, alpha
    times alpha_factor."""

    def __init__(self, data, scale, alpha_factor=1.0):
        self.names = iter((data / 'test.txt').read_text().split())
        self.data, self.scale, self.alpha_factor = data, scale, alpha_factor

    def __call__(self, thermal, rgb, times=None):
        with np.load(self.data / 'Truth' / f'{next(self.names)}.npz') as f:
            alpha, k = (torch.from_numpy(tool.resize(f[m], self.scale, Image.NEAREST))[None, None]
                        for m in ('alpha', 'k'))
        assert alpha.shape[2:] == thermal.shape[2:] == rgb.shape[2:]
        return alpha * self.alpha_factor, k, None


def evaluate(data, encoder, scale=1, num_frames=4, with_optimum=False, **kw):
    return tool.evaluate(encoder, str(data), str(data / 'test.txt'), scale, num_frames, 0.1,
                         with_optimum=with_optimum, **kw)


@pytest.fixture
def data(tmp_path, heat_pulse_dir):
    return shutil.copytree(heat_pulse_dir, tmp_path / 'data')


# --- units ----------------------------------------------------------------------------

@pytest.mark.parametrize('scale', SCALES)
def test_true_maps_score_one(heat_pulse_dir, scale):
    for unit, factor in (('alpha_source_px', 1), ('alpha_rescaled_px', scale ** 2)):
        model = evaluate(heat_pulse_dir, TrueMaps(heat_pulse_dir, scale, factor), scale)['model']
        for s in (model[unit]['border'], model[unit]['rest'], model['k']):
            for region in tool.REGIONS:
                assert s[region]['n_pixels'] > 0 and s[region]['within_factor_2'] == 1
                assert s[region]['median_ratio'] == pytest.approx(1, abs=1e-5)
            assert s['rank'] == pytest.approx(1) and s['contrast_pred'] == pytest.approx(s['contrast_true'])
            assert s['rank_images'] == 2 and s['rank_highest'] < 1
        # In the other unit the same map is off by scale²
        other = {'alpha_source_px': 'alpha_rescaled_px', 'alpha_rescaled_px': 'alpha_source_px'}[unit]
        assert model[other]['border']['objects']['median_ratio'] == pytest.approx(
            scale ** (-2 if factor == 1 else 2), rel=1e-5)


@pytest.mark.parametrize('scale', SCALES)
def test_unit_follows_from_the_loss(scale):
    """The alpha that solves the loss's equation on a resized smooth field is the source alpha
    with the pixel size, and scale² times that without it."""
    alpha, k, w, H, W = 2.0, 0.5, 0.1, 120, 160
    h, wd = int(H * scale), int(W * scale)
    y, x = (np.arange(n) / scale + 0.5 / scale - 0.5 for n in (h, wd))     # pixel centres
    times = np.arange(3) * 0.01
    field = np.cos(w * x)[None] * np.cos(w * y)[:, None]
    seq = np.stack([20 + 10 * np.exp(-(k + 2 * alpha * w ** 2) * t) * field for t in times])
    inner = np.zeros((h, wd), bool)
    inner[2:-2, 2:-2] = True
    found = []
    for size in (None, torch.full((1, 2), 1 / scale, dtype=torch.float64)):
        dT_dt, lap, excess = (t[0].numpy() for t in PDEResidualLoss().equation_terms(
            torch.from_numpy(seq)[None], torch.full((1, 1, 1, 1), 20., dtype=torch.float64),
            torch.from_numpy(times)[None], size))
        # A single mode does not separate alpha from k, so k is given
        found.append(float(((dT_dt + k * excess) * lap)[:, inner].sum() / (lap[:, inner] ** 2).sum()))
    assert found[0] == pytest.approx(alpha * scale ** 2, rel=0.01)
    assert found[1] == pytest.approx(alpha, rel=0.01)


@pytest.mark.parametrize('scale', SCALES)
def test_input_is_resized_as_in_training(scale):
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (40, 60, 3), dtype=np.uint8)
    thermal = rng.random((4, 40, 60), dtype=np.float32)
    label = rng.integers(0, 2, (40, 60)).astype(np.int32)
    ours = tool.RescaledValPre(scale)(rgb, thermal, label)
    train = ThermalSequenceTrainPre(int(40 * scale), int(60 * scale), scale_range=[scale])
    np.random.seed(0)
    flips = set()
    for _ in range(12):
        theirs = train(rgb, thermal, label)
        flipped = not np.array_equal(theirs[2], ours[2])
        flips.add(flipped)
        for a, b in zip(ours, theirs):
            np.testing.assert_array_equal(a, b[..., ::-1] if flipped else b)
    assert flips == {False, True}


# --- pixels that count ------------------------------------------------------------------

def test_label_255_is_ignored(data):
    names = (data / 'test.txt').read_text().split()
    before = evaluate(data, TrueMaps(data, 1))
    for name in names:
        path = data / 'Label' / f'{name}.png'
        label = np.array(Image.open(path))
        label[:, :80] = 255
        Image.fromarray(label).save(path)

    class WrongWhereIgnored(TrueMaps):
        def __call__(self, *a, **kw):
            alpha, k, _ = super().__call__(*a, **kw)
            alpha[..., :80], k[..., :80] = 1e6, 1e6
            return alpha, k, None

    after = evaluate(data, WrongWhereIgnored(data, 1))
    s = after['model']
    assert s['k']['both']['n_pixels'] == 2 * 120 * 80
    assert before['model']['k']['both']['n_pixels'] == 2 * 120 * 160
    for m in (s['k'], s['alpha_source_px']['border'], s['alpha_source_px']['rest']):
        assert m['both']['median_ratio'] == 1 and m['both']['within_factor_2'] == 1

    # The frames there do not enter the fit either. The ambient estimate reads the whole
    # frame, so only the fit with the true ambient temperature is compared.
    for name in names:
        path = data / 'Thermal' / f'{name}.npy'
        frames = np.load(path)
        frames[:, :, :78] = 500.
        np.save(path, frames)
    changed = evaluate(data, WrongWhereIgnored(data, 1))
    assert changed['fit_true_T_amb'] == after['fit_true_T_amb']


def test_border_band():
    alpha = np.full((9, 12), 8.0)
    alpha[:, 4:] = 0.3                                     # two touching objects
    alpha[:, 8:] = 0.2
    k = np.ones_like(alpha)
    assert tool.border_band(alpha, k, 1)[0].nonzero()[0].tolist() == [3, 4, 7, 8]
    assert tool.border_band(alpha, k, 2)[0].nonzero()[0].tolist() == [2, 3, 4, 5, 6, 7, 8, 9]
    assert not tool.border_band(k, k, 3).any()


@pytest.mark.filterwarnings('error')
def test_images_without_objects_and_constant_maps(data):
    names = (data / 'test.txt').read_text().split()
    for name in names:
        Image.fromarray(np.zeros((120, 160), np.uint8)).save(data / 'Label' / f'{name}.png')
        np.savez(data / 'Truth' / f'{name}.npz', alpha=np.full((120, 160), 8, np.float32),
                 k=np.full((120, 160), 4, np.float32), T_amb=np.float32(20))
    result = evaluate(data, TrueMaps(data, 1))
    border, rest = (result['model']['alpha_source_px'][a] for a in tool.AREAS)
    assert border['both']['n_pixels'] == 0 and np.isnan(border['both']['median_ratio'])
    assert rest['objects']['n_pixels'] == 0 and rest['background']['median_ratio'] == 1
    assert np.isnan(rest['rank']) and rest['rank_images_left_out'] == 2
    tool.print_table(result, 3)
    assert tool.alpha_line(result, tool.SOURCE).startswith('ALPHA scale 1: objects model - ')


def test_rank_correlation():
    from scipy.stats import spearmanr
    rng = np.random.default_rng(1)
    true = rng.choice([0.3, 0.4, 8.0], 200, p=[.1, .1, .8])
    pred = true + rng.normal(0, 2, 200)
    rank, highest = tool.spearman(pred, true)
    assert rank == pytest.approx(spearmanr(pred, true)[0])
    ordered = true + rng.random(200) * 0.05                # right order, no equal values
    assert tool.spearman(ordered, true)[0] == pytest.approx(highest)
    assert tool.spearman(np.ones(200), true) is None and tool.spearman(pred, np.ones(200)) is None


def test_scores_are_medians():
    """One pixel far off moves a mean, not the median."""
    pred, true = np.array([1., 3., 100., 2.4, 0.2]), np.array([1., 2., 4., 2., 1.])
    s = tool.compare(pred, true)                           # ratios 1, 1.5, 25, 1.2, 0.2
    assert s['median_ratio'] == pytest.approx(1.2) and s['within_factor_2'] == pytest.approx(0.6)
    assert s['pred_median'] == 2.4 and s['true_median'] == 2


def test_contrast_is_background_over_objects():
    obj = np.array([True, True, True, False, False, False])
    s = tool.score_map([(np.array([1., 2., 3., 10., 20., 30.]),
                         np.array([.5, .5, .5, 4., 4., 4.]), obj)])
    assert s['contrast_pred'] == pytest.approx(10) and s['contrast_true'] == pytest.approx(8)


@pytest.mark.parametrize('name', ['border', 'k'])
@pytest.mark.parametrize('share, flag, cell', [
    (0.62, True, 'yes (fit 62%)'), (0.5, True, 'yes (fit 50%)'), (0.48, False, 'NO (fit 48%)'),
    (0.57, True, 'yes (fit 57%)'), (0.4999, False, 'NO (fit 49%)'),
    (float('nan'), None, '-')])
def test_informative_follows_the_share_of_the_fit(name, share, flag, cell):
    good, this = {'within_factor_2': 1.0}, {'within_factor_2': share}
    regions = {'objects': good, 'background': this}
    everywhere = {'objects': good, 'background': good}
    result = {'fit': {'k': everywhere, 'alpha_source_px': {'border': everywhere, 'rest': everywhere}}}
    if name == 'k':
        result['fit']['k'] = regions
    else:
        result['fit']['alpha_source_px']['border'] = regions
    assert tool.is_informative(result, name, 'background') is flag
    assert tool._informative_cell(result, name, 'background') == cell
    assert tool.is_informative(result, name, 'objects') is True
    assert tool.is_informative(result, 'rest', 'objects') is False
    assert tool._informative_cell(result, 'rest', 'objects') == 'NO'


def test_table_columns(capsys):
    """Every column of the table holds the number that its heading names."""
    def scores(first):
        # Another number for each quantity and region
        parts = [{region: {'true_median': 1, 'pred_median': 2, 'median_ratio': first + 10 * i + j,
                           'within_factor_2': 0.25} for j, region in enumerate(tool.REGIONS)}
                 for i in range(3)]
        for part in parts:
            part.update(contrast_true=20., contrast_pred=30., rank=0.5, rank_highest=0.9,
                        rank_images_left_out=0)
        return {'alpha_source_px': dict(zip(tool.AREAS, parts)), 'k': parts[2]}
    tool.print_table({'scale': 1, 'input_size': [8, 9], 'model': scores(100),
                      'optimum_source_px': scores(200), 'fit': scores(300),
                      'fit_true_T_amb': scores(400)}, 3)
    lines = capsys.readouterr().out.splitlines()
    heading = next(s for s in lines if 'loss optimum' in s)
    assert heading.index('model /') < heading.index('loss optimum') < heading.index(' fit ') \
        < heading.index('fit, true')
    rows = [s.replace('|', ' ').split() for s in lines if s.strip().startswith(tool.REGIONS)]
    assert len(rows) == 9
    for n, row in enumerate(rows):
        assert row[0] == tool.REGIONS[n % 3]
        assert row[1:8] == ['1', '2', f'{100 + n // 3 * 10 + n % 3}', '25%'] + [
            f'{first + n // 3 * 10 + n % 3}' for first in (200, 300, 400)]


# --- the fit ------------------------------------------------------------------------------

def _fit(dt, noise_std, seed=0):
    """(alpha / true, k / true) of objects and background near the border of one fruit, with
    the true ambient temperature."""
    _, frames, label, alpha, k, _, T_amb = generator.generate_scene(
        120, 160, 4, n_fruits=1, dt=dt, noise_std=noise_std, rng=np.random.default_rng(seed))
    near, obj = tool.border_band(alpha, k, 3), label == 1
    terms = tool.loss_terms(torch.from_numpy(frames), torch.arange(4) * dt, T_amb)
    maps = tool.fit_maps(terms, {'border': near, 'rest': ~near}, obj, np.ones_like(obj))
    out = []
    for region in (obj, ~obj):
        i = tuple(np.argwhere(region & near)[0])
        out += [maps['border'][i] / alpha[i], maps['k'][i] / k[i]]
    return np.array(out)


@pytest.mark.parametrize('seed', range(3))
def test_fit_recovers_the_parameters_without_noise(seed):
    # Frames 0.01 s apart: within 8% everywhere. The rest is the finite time difference: it
    # shrinks with the frame distance.
    fine, finer = _fit(0.01, 0, seed), _fit(0.0025, 0, seed)
    np.testing.assert_allclose(fine, 1, atol=0.08)
    np.testing.assert_allclose(finer, 1, atol=0.03)
    # Frames 0.1 s apart, as in the datasets: objects within 10%. In the background near the
    # border the finite time difference makes alpha too high.
    np.testing.assert_allclose(_fit(0.1, 0, seed)[:2], 1, atol=0.1)


@pytest.mark.parametrize('scale', SCALES)
def test_fit_on_a_smooth_field(scale):
    """Two modes that decay at different rates determine alpha and k. The fit on the resized
    field gives the alpha of the source image, whatever the scale."""
    alpha, k = 2.0, 0.5
    h, w = int(120 * scale), int(160 * scale)
    y, x = (np.arange(n) / scale + 0.5 / scale - 0.5 for n in (h, w))      # pixel centres
    times = np.arange(3) * 0.01
    seq = 20 + sum(10 * np.exp(-(k + 2 * alpha * f ** 2) * times)[:, None, None]
                   * np.cos(f * y)[:, None] * np.cos(f * x) for f in (0.05, 0.15))
    inner = np.zeros((h, w), bool)
    inner[2:-2, 2:-2] = True
    terms = tool.loss_terms(torch.from_numpy(seq), torch.from_numpy(times), 20, (1 / scale,) * 2)
    maps = tool.fit_maps(terms, {'border': inner, 'rest': ~inner}, inner, inner)
    assert maps['border'][inner] == pytest.approx(alpha, rel=0.01)
    assert maps['k'][inner] == pytest.approx(k, rel=0.01)


def test_fit_needs_pixels_that_determine_it():
    flat = np.zeros((2, 5, 5))
    assert np.isnan(tool.fit_alpha_k(flat, flat, flat + 1, np.ones((5, 5), bool))).all()
    assert np.isnan(tool.fit_alpha_k(flat, flat, flat, np.zeros((5, 5), bool))).all()


# --- the loss optimum ------------------------------------------------------------------------

def _scene(noise_std=None, seed=0, size=(100, 120), mode='heat_pulse'):
    """Frames, times and ambient temperature as the loader gives them, true alpha and k."""
    _, frames, _, alpha, k, _, _ = generator.generate_scene(
        *size, 4, n_fruits=1, noise_std=noise_std, rng=np.random.default_rng(seed), mode=mode)
    return (torch.from_numpy(frames), torch.arange(4) * 0.1,
            float(np.percentile(frames[-1], 10)), alpha, k)


def _free_optimum(terms):
    """The maps that minimise the same loss without the limit to positive values."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(tool, '_minimise_positive', tool._solve_band)
        return tool.loss_optimum(terms)


@pytest.mark.parametrize('size, pixel_size, mode', [
    ((100, 120), None, 'heat_pulse'), ((120, 100), (1.25, 1.5), 'heat_pulse'),
    ((100, 120), (1.25, 1.5), 'passive'), ((120, 100), None, 'passive')])
def test_loss_optimum_minimises_the_loss(size, pixel_size, mode):
    """The optimality conditions of a minimum over maps >= 0, with the gradient of the real loss:
    zero where a value is positive, not negative where it is 0."""
    frames, times, T_amb, alpha, k = _scene(size=size, mode=mode, seed=7)
    terms = tool.loss_terms(frames, times, T_amb, pixel_size)
    best = tool.loss_optimum(terms)
    loss = PDEResidualLoss(range_weight=0).double()

    def value_and_gradient(maps):
        maps = [torch.tensor(m, dtype=torch.float64)[None, None].requires_grad_() for m in maps]
        value, _ = loss(frames[None].double(), *maps, torch.full((1, 1, 1, 1), T_amb).double(), times,
                        None if pixel_size is None else torch.tensor([pixel_size], dtype=torch.float64))
        return value.item(), np.stack([g[0, 0].numpy() for g in torch.autograd.grad(value, maps)])

    maps = np.stack(best)
    lowest, gradient = value_and_gradient(best)
    at_truth, scale = value_and_gradient((alpha, k))
    rounding = 1e-6 * np.abs(scale).max()
    assert (maps >= 0).all() and (maps == 0).any() and (maps > 0).any()
    assert np.abs(gradient[maps > 0]).max() < rounding and gradient[maps == 0].min() > -rounding
    assert gradient[maps == 0].max() > 100 * rounding      # the limit does hold values back

    free = _free_optimum(terms)
    assert np.min(free) < 0 and value_and_gradient(free)[0] < lowest < at_truth
    assert lowest < value_and_gradient(np.maximum(free, 0))[0]
    if mode == 'passive':                                  # a target that no encoder can give
        obj = tool.border_band(alpha, k, 3) & (alpha < 1)
        assert np.median(free[0][obj]) < 0 < np.median(best[0][obj])
    rng = np.random.default_rng(0)
    for amount in (1e-2, 1, -1):
        bumped = np.maximum(maps + amount * rng.random(maps.shape), 0)
        assert value_and_gradient(bumped)[0] > lowest
    if pixel_size:                                         # the other unit has another optimum
        other = tool.loss_optimum(tool.loss_terms(frames, times, T_amb))
        assert value_and_gradient(other)[0] > lowest


@pytest.mark.filterwarnings('error')
def test_loss_optimum_where_nothing_fixes_a_value():
    # Without noise the Laplacian is zero away from the borders. The ridge that keeps the
    # system solvable does not move the values near them.
    frames, times, T_amb, alpha, k = _scene(noise_std=0, size=(90, 100))
    terms = tool.loss_terms(frames, times, T_amb)
    near = tool.border_band(alpha, k, 3)
    maps, more = tool.loss_optimum(terms), tool.loss_optimum(terms, ridge=1e-9)
    for a, b in zip(maps, more):
        assert np.isfinite(a).all()
        np.testing.assert_allclose(a[near], b[near], atol=0.02)
        assert np.median(a[near]) == pytest.approx(np.median(b[near]), rel=1e-4)
    # Frames without any structure say nothing at all: the smallest maps
    for T_amb in (20, 21):
        flat = tool.loss_optimum(tool.loss_terms(torch.full((4, 30, 40), 20.), times, T_amb))
        assert np.abs(flat).max() < 1e-6
    # A surface that warms up although it is above ambient: k is held at 0 everywhere
    warming = torch.full((4, 30, 40), 20.) + times[:, None, None]
    assert (tool.loss_optimum(tool.loss_terms(warming, times, 10))[1] == 0).all()


def test_loss_optimum_that_is_not_found(monkeypatch, data):
    monkeypatch.setattr(tool, '_solve_band', lambda A, b: -np.ones(len(b)))
    with pytest.raises(tool.NotFound, match='--no-loss-optimum'):
        tool.loss_optimum(tool.loss_terms(torch.rand(4, 10, 12), torch.arange(4) * .1, 0))
    # The command names the sample and the scale
    first = (data / 'test.txt').read_text().split()[0]
    with pytest.raises(SystemExit, match=f'ERROR: {first} at scale 1: the loss optimum was not found'):
        evaluate(data, TrueMaps(data, 1), with_optimum=True)


def test_loss_optimum_needs_the_stated_memory(monkeypatch):
    frames, times, T_amb, _, _ = _scene()
    sizes, solve = [], tool.solveh_banded
    monkeypatch.setattr(tool, 'solveh_banded',
                        lambda ab, *a, **kw: sizes.append(ab.nbytes) or solve(ab, *a, **kw))
    tool.loss_optimum(tool.loss_terms(frames, times, T_amb))
    assert max(sizes) <= tool.optimum_bytes(100, 120)
    monkeypatch.setattr(tool, '_minimise_positive', tool._solve_band)       # nothing held at 0
    tool.loss_optimum(tool.loss_terms(frames, times, T_amb))
    assert sizes[-1] == tool.optimum_bytes(100, 120)


@pytest.mark.parametrize('scale', [0.75, 1])
def test_references_are_scored_in_the_unit_of_their_loss(heat_pulse_dir, scale):
    result = evaluate(heat_pulse_dir, TrueMaps(heat_pulse_dir, scale), scale, with_optimum=True,
                      max_samples=1)
    name = (heat_pulse_dir / 'test.txt').read_text().split()[0]
    with np.load(heat_pulse_dir / 'Truth' / f'{name}.npz') as f:
        near = tool.border_band(f['alpha'], f['k'], 3).astype(np.uint8)
        near, alpha = (tool.resize(m, scale, Image.NEAREST) for m in (near, f['alpha']))
    stored = np.load(heat_pulse_dir / 'Thermal' / f'{name}.npy')
    frames = torch.from_numpy(np.stack([tool.resize(f, scale, Image.BILINEAR) for f in stored]))
    times = torch.from_numpy(np.load(heat_pulse_dir / 'Times' / f'{name}.npy'))
    label = tool.resize(np.array(Image.open(heat_pulse_dir / 'Label' / f'{name}.png')), scale,
                        Image.NEAREST)
    for source, unit, size, factor in (
            ('optimum_source_px', 'alpha_source_px', (1 / scale,) * 2, 1),
            ('optimum_rescaled_px', 'alpha_rescaled_px', None, scale ** 2)):
        best, _ = tool.loss_optimum(tool.loss_terms(frames, times, np.percentile(stored[-1], 10), size))
        for region, value in (('objects', 1), ('background', 0)):
            use = (near == 1) & (label == value)
            assert result[source][unit]['border'][region]['median_ratio'] == pytest.approx(
                np.median(best[use] / (alpha[use] * factor)), rel=1e-4)
    a, b = (result[s][u]['border']['objects']['median_ratio'] for s, u in tool.UNITS.items())
    assert (a == b) == (scale == 1)

    # The fit, in source px: from the ambient temperature of the loader, and from the true one
    with np.load(heat_pulse_dir / 'Truth' / f'{name}.npz') as f:
        true_T_amb, k = float(f['T_amb']), tool.resize(f['k'], scale, Image.NEAREST)
    for source, T_amb in (('fit', np.percentile(stored[-1], 10)), ('fit_true_T_amb', true_T_amb)):
        terms = tool.loss_terms(frames, times, T_amb, (1 / scale,) * 2)
        for region, value in (('objects', 1), ('background', 0)):
            use = (near == 1) & (label == value)
            assert result[source]['alpha_source_px']['border'][region]['median_ratio'] == pytest.approx(
                np.median(tool.fit_alpha_k(*terms, use)[0] / alpha[use]), rel=1e-4)
            assert result[source]['k'][region]['median_ratio'] == pytest.approx(
                np.median(tool.fit_alpha_k(*terms, label == value)[1] / k[label == value]), rel=1e-4)


def test_references_use_the_frames_of_the_loader(tmp_path, trained_run):
    """8 stored frames and a model of 4: the references are those of the 4 frames it is given."""
    data, same = tmp_path / 'eight', tmp_path / 'four'
    run_tool('tools/generate_synthetic_data.py', '--out-dir', data, '--n-train', 1, '--n-test', 1,
             '--height', 100, '--width', 120, '--frames', 8)
    shutil.copytree(data, same)
    seen = []

    def encoder(thermal, rgb, times=None):
        seen.append((thermal[0].numpy(), times[0].numpy()))
        ones = torch.ones(1, 1, *thermal.shape[2:])
        return ones, ones, None

    result = evaluate(data, encoder, with_optimum=True)
    name = (data / 'test.txt').read_text().strip()
    frames, times = seen[0]
    assert frames.shape[0] == 4 and np.load(data / 'Thermal' / f'{name}.npy').shape[0] == 8
    np.save(same / 'Thermal' / f'{name}.npy', frames)
    np.save(same / 'Times' / f'{name}.npy', times)
    expected = evaluate(same, encoder, with_optimum=True)
    assert result.pop('stored_frames') == [8] and expected.pop('stored_frames') == [4]
    np.testing.assert_equal(result, expected)

    args = ('tools/eval_physics_maps.py', '--ckpt', trained_run[0] / 'ckpt' / 'best.pth',
            '--data-dir', data)
    out = run_tool(*args, '--no-loss-optimum')
    assert 'NOTE: the loader resamples the 8 stored frames to 4, for the model and the fit.' in out
    assert 'NOTE: loss optimum left out' in out and 'loss optimum - source px - rescaled px' in out
    out = run_tool(*args, '--num-frames', 2)
    assert 'NOTE: no loss optimum and no fit: with 2 frame(s)' in out
    assert 'NOTE: the loader resamples the 8 stored frames to 2, for the model.' in out
    assert 'loss optimum - source px - rescaled px, fit -;' in out


# --- the terms of the loss --------------------------------------------------------------------

def test_loss_equals_the_residual_of_its_terms():
    rng = torch.Generator().manual_seed(0)
    seq, maps = 20 + 5 * torch.rand(2, 5, 12, 16, generator=rng), torch.rand(2, 2, 12, 16, generator=rng)
    alpha, k = maps[:, :1], maps[:, 1:]
    times = torch.tensor([[0, .1, .3, .4, 1.], [0, .2, .3, .5, .9]])
    size, T_amb = torch.tensor([[1.3, 1.4], [.8, .8]]), torch.tensor([19., 21.]).view(2, 1, 1, 1)
    loss = PDEResidualLoss()
    dT_dt, lap, excess = loss.equation_terms(seq, T_amb, times, size)
    assert loss(seq, alpha, k, T_amb, times, size)[1]['pde'] == \
        ((dT_dt - alpha * lap + k * excess) ** 2).mean().item()


# --- the command ----------------------------------------------------------------------------

def test_datasets_without_truth_are_refused(data, trained_run):
    args = ('tools/eval_physics_maps.py', '--ckpt', trained_run[0] / 'ckpt' / 'best.pth',
            '--data-dir', data)
    name = (data / 'test.txt').read_text().split()[1]
    (data / 'Truth' / f'{name}.npz').unlink()
    out = run_tool(*args, expect=1)
    assert '1 of 2 samples' in out and name in out and 'generate_synthetic_data.py' in out
    shutil.rmtree(data / 'Truth')
    out = run_tool(*args, expect=1)
    assert 'has no Truth/ folder' in out and 'generate_synthetic_data.py' in out
    assert 'rescale_thermal_contrast.py' in out and '--mode low_contrast' in out


def test_a_split_without_labels_is_refused(data, trained_run):
    names = (data / 'test.txt').read_text().split()
    args = ('tools/eval_physics_maps.py', '--ckpt', trained_run[0] / 'ckpt' / 'best.pth',
            '--data-dir', data)
    for name in names:
        Image.fromarray(np.full((120, 160), 255, np.uint8)).save(data / 'Label' / f'{name}.png')
    out = run_tool(*args, expect=1)
    assert 'every pixel of the 2 label(s) is 255' in out and 'ALPHA' not in out
    Image.fromarray(np.full((120, 160), 7, np.uint8)).save(data / 'Label' / f'{names[0]}.png')
    assert f'the label of {names[0]} holds [7]' in run_tool(*args, expect=1)


def test_wrong_inputs_are_refused_in_one_line(trained_run, heat_pulse_dir, tmp_path):
    args = ('tools/eval_physics_maps.py', '--data-dir', heat_pulse_dir, '--ckpt')
    ckpt = trained_run[0] / 'ckpt' / 'best.pth'
    for extra, message in (
            ((tmp_path / 'no.pth',), 'no.pth does not exist'),
            ((ckpt, '--scales', 1, 0.05), '--scales 0.05 leaves an image of 6x8 pixels'),
            ((ckpt, '--scales', 1, 40), 'the loss optimum of images of 120x160 at scale 40 needs'),
            ((ckpt, '--references-from', tmp_path / 'no.json'), 'no.json does not exist'),
            ((ckpt, '--references-from', ckpt, '--no-loss-optimum'), 'exclude each other')):
        out = run_tool(*args, *extra, expect=2)
        assert message in out and 'Traceback' not in out
    # Files that are no checkpoint of the trainers
    (tmp_path / 'text.pth').write_text('no checkpoint')
    torch.save([1, 2], tmp_path / 'list.pth')
    torch.save({'model_state': {}}, tmp_path / 'empty.pth')
    (tmp_path / 'cut.pth').write_bytes(ckpt.read_bytes()[:1000])
    for name, message in (('text.pth', ''), ('list.pth', 'not a checkpoint'),
                          ('empty.pth', 'The checkpoint has no physics_encoder'), ('cut.pth', '')):
        out = run_tool(*args, tmp_path / name, '--no-loss-optimum', expect=1)
        assert f'ERROR: {tmp_path / name} cannot be used: {message}' in out
        assert 'Traceback' not in out and 'ALPHA' not in out


def test_solver_threads():
    """The command runs on one thread unless the caller says otherwise, set before numpy is
    loaded. Importing the file leaves the environment alone."""
    show = ('print("THREADS", os.environ.get("OPENBLAS_NUM_THREADS"), '
            'os.environ.get("MKL_NUM_THREADS"))')
    command = ('import os, sys, runpy\nsys.argv = ["tool", "--help"]\n'
               'try:\n    runpy.run_path("tools/eval_physics_maps.py", run_name="__main__")\n'
               'except SystemExit:\n    pass\n' + show)
    imported = 'import os, sys\nsys.path.insert(0, ".")\nimport tools.eval_physics_maps\n' + show
    env = {k: v for k, v in os.environ.items() if k not in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}
    for code, given, expected in ((command, {}, '1 1'), (imported, {}, 'None None'),
                                  (command, {'OPENBLAS_NUM_THREADS': '3'}, '3 1'),
                                  (imported, {'MKL_NUM_THREADS': '3'}, 'None 3')):
        out = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env={**env, **given},
                             stdout=subprocess.PIPE, encoding='utf-8', check=True).stdout
        assert out.splitlines()[-1] == f'THREADS {expected}'
    source = open(tool.__file__).read()
    assert source.index('os.environ.setdefault') < source.index('import numpy')


def test_references_from_an_earlier_call(trained_run, heat_pulse_dir, tmp_path):
    ckpt = trained_run[0] / 'ckpt' / 'best.pth'
    data = shutil.copytree(heat_pulse_dir, tmp_path / 'data')
    args = ('tools/eval_physics_maps.py', '--ckpt', ckpt, '--data-dir', data, '--max-samples', 1)
    first, second = tmp_path / 'first.json', tmp_path / 'second.json'
    direct = run_tool(*args, '--scales', 1, 0.75, '--out-json', first)
    # The numbers in the file, not new ones, are shown
    taken = run_tool(*args, '--scales', 1, 0.75, '--out-json', second, '--references-from', first)
    assert f'Loss optimum taken from {first}.' in taken.splitlines()
    drop = (f'Loss optimum taken from {first}.', f'Saved: {first}', f'Saved: {second}')
    assert [s for s in taken.splitlines() if s not in drop] == [
        s for s in direct.splitlines() if s not in drop]
    a, b = (json.loads(p.read_text()) for p in (first, second))
    assert a.pop('references_from') is None and b.pop('references_from') == str(first)
    assert a == b

    marked = json.loads(first.read_text())
    marked['scales'][0]['optimum_source_px']['alpha_source_px']['border']['objects']['median_ratio'] = 123.
    second.write_text(json.dumps(marked))
    assert 'loss optimum 123 source px' in run_tool(*args, '--references-from', second)

    # Another comparison, or changed files, are refused
    truth = data / 'Truth' / f'{(data / "test.txt").read_text().split()[0]}.npz'
    with np.load(truth) as f:
        maps = dict(f)
    np.savez(truth, **{**maps, 'alpha': maps['alpha'] * 2})
    for more, message in ((('--band', 4), 'band is 3 there and 4 here'),
                          ((), 'made with other files in Truth/')):
        out = run_tool(*args, *more, '--references-from', first, expect=1)
        assert f'ERROR: --references-from {first}: {message}' in out and 'ALPHA' not in out


def test_references_of_another_comparison_are_refused(data, tmp_path):
    names, path = (data / 'test.txt').read_text().split(), tmp_path / 'r.json'
    here = {'data_dir': str(data), 'split': 'test', 'samples': names, 'band': 3, 'num_frames': 4,
            'thermal_dt': 0.1, 'ambient': 'percentile', 'sha1': tool.content_hashes(str(data), names)}
    cell = dict.fromkeys(tool.REGIONS, {'median_ratio': 1})
    optimum = {s: {unit: dict.fromkeys(tool.AREAS, cell), 'k': cell} for s, unit in tool.UNITS.items()}
    good = {**here, 'scales': [{'scale': 1.0, 'fit': {}, **optimum}, {'scale': 0.75, **optimum}]}

    def read(wanted=(1,), **changes):
        path.write_text(json.dumps({**good, **changes}))
        return tool.read_references(str(path), here, wanted)

    assert read((0.75, 1)) == {1: optimum, 0.75: optimum}
    assert read(data_dir=f'{data}/../{data.name}/') and read(ckpt='other.pth')
    good.pop('ambient')                     # a file from before the entry existed
    assert read()
    for changes, message in (
            ({'scales': good['scales'][1:]}, 'holds no scale 1'),
            ({'scales': [{**good['scales'][0], 'optimum_source_px': None}]}, 'holds no loss optimum'),
            ({'scales': None}, 'not an --out-json file'),
            ({'scales': 5}, 'not an --out-json file'),
            ({'scales': [{**optimum}]}, 'not an --out-json file of this tool, or changed'),
            ({'scales': [{'scale': 1.0, 'optimum_source_px': optimum['optimum_source_px']}]},
             'not an --out-json file of this tool, or changed'),
            ({'scales': [{'scale': 1.0, **optimum, 'optimum_rescaled_px': {'k': cell}}]},
             'not an --out-json file of this tool, or changed'),
            ({'scales': [{'scale': 1.0, **optimum, 'optimum_source_px': {
                **optimum['optimum_source_px'], 'k': {'objects': {}}}}]},
             'not an --out-json file of this tool, or changed'),
            ({'scales': [{'scale': 1.0, **optimum, 'optimum_source_px': {
                **optimum['optimum_source_px'], 'k': dict.fromkeys(tool.REGIONS, 'median_ratio')}}]},
             'not an --out-json file of this tool, or changed'),
            ({'scales': [{'scale': 1.0, **optimum, 'optimum_source_px': {
                **optimum['optimum_source_px'], 'k': dict.fromkeys(tool.REGIONS, {'median_ratio': 'x'})}}]},
             'not an --out-json file of this tool, or changed'),
            ({'sha1': 'abc'}, 'made with other files in Truth/'),
            ({'samples': 2}, 'samples is 2 there'),
            ({'data_dir': '/other'}, 'data_dir is /other there'),
            ({'split': 'val'}, 'split is val there and test here'),
            ({'samples': names[:1]}, 'other samples (1 there, 2 here)'),
            ({'samples': names[::-1]}, 'other samples (2 there, 2 here)'),
            ({'num_frames': 3}, 'num_frames is 3 there and 4 here'),
            ({'thermal_dt': 0.5}, 'thermal_dt is 0.5 there and 0.1 here'),
            ({'band': None}, 'band is None there and 3 here'),
            ({'ambient': 'decay'}, 'ambient is decay there and percentile here'),
            ({'sha1': None}, 'made with other files in Truth/')):
        with pytest.raises(SystemExit) as stop:
            read(**changes)
        assert message in str(stop.value) and str(path) in str(stop.value)
    for folder, ext in (('Truth', 'npz'), ('Thermal', 'npy'), ('Times', 'npy'), ('Label', 'png')):
        file = data / folder / f'{names[1]}.{ext}'
        stored = file.read_bytes()
        file.write_bytes(stored[:-1] + b'x')
        here['sha1'] = tool.content_hashes(str(data), names)
        with pytest.raises(SystemExit, match=f'made with other files in {folder}/'):
            read()
        file.write_bytes(stored)
    path.write_text('no json')
    with pytest.raises(SystemExit, match='cannot be read'):
        tool.read_references(str(path), here, (1,))


def test_command_on_a_trained_run(trained_run, heat_pulse_dir, tmp_path):
    ckpt = trained_run[0] / 'ckpt'
    out = run_tool('tools/eval_physics_maps.py', '--ckpt', ckpt / 'best.pth', '--data-dir',
                   heat_pulse_dir, '--scales', *SCALES, '--out-json', tmp_path / 'o' / 'maps.json')
    assert 'Warning' not in out and 'alpha trained in: rescaled px' in out
    assert 'Trained on 64x80 crops' in out and '120x160' in out
    lines = [s for s in out.splitlines() if s.startswith('ALPHA ')]
    assert [s.split(':')[0] for s in lines] == [f'ALPHA scale {s:g}' for s in SCALES]
    assert all(s.endswith('trained in: rescaled px') for s in lines)
    report = json.loads((tmp_path / 'o' / 'maps.json').read_text())
    assert report['n_samples'] == 2 and [r['input_size'] for r in report['scales']] == [
        [90, 120], [120, 160], [150, 200]]
    for r, line in zip(report['scales'], lines):
        for region in ('objects', 'background'):
            src, res = (r['model'][f'alpha_{u}_px']['border'][region]['median_ratio']
                        for u in ('source', 'rescaled'))
            assert src == pytest.approx(res * r['scale'] ** 2)
            best = [r[s][u]['border'][region]['median_ratio'] for s, u in tool.UNITS.items()]
            fit = r['fit']['alpha_source_px']['border'][region]['median_ratio']
            assert (f'{region} model {src:.3g} source px {res:.3g} rescaled px, loss optimum '
                    f'{best[0]:.3g} source px {best[1]:.3g} rescaled px, fit {fit:.3g};') in line
        assert r['informative']['rest'] == {'objects': False, 'background': False}

    share = report['scales'][1]['fit']['alpha_source_px']['border']['objects']['within_factor_2']
    assert f'(fit {int(share * 100)}%)' in out and 'without ties)' in out
    assert 'NOTE: the loader' not in out

    # Only the physics encoder is used, so a Stage 1 file is accepted
    out = run_tool('tools/eval_physics_maps.py', '--ckpt', ckpt / 's1_epoch_001.pth', '--data-dir',
                   heat_pulse_dir, '--split', 'train', '--max-samples', 1, '--no-loss-optimum')
    assert '(1 samples)' in out and out.count('ALPHA ') == 1


def test_checkpoint_settings_are_read(trained_run, tmp_path):
    ckpt = torch.load(trained_run[0] / 'ckpt' / 'best.pth')
    path = tmp_path / 'c.pth'
    torch.save({**ckpt, 'scale_aware_pde': True, 'time_mode': 'shuffle'}, path)
    encoder, cfg = tool.load_encoder(path, 'cpu')
    assert cfg['trained_in'] == 'source px' and 'shuffle' in cfg['notes'][0]
    assert not encoder.training and cfg['num_frames'] == 4
    torch.save({k: v for k, v in ckpt.items() if k != 'scale_aware_pde'}, path)
    assert tool.load_encoder(path, 'cpu')[1]['trained_in'] == 'rescaled px'
    torch.save(ckpt['model_state'], path)
    with pytest.warns(UserWarning, match='no model_config'):
        assert tool.load_encoder(path, 'cpu')[1]['trained_in'] == 'unknown'


@pytest.mark.parametrize('kind', ['per_frame', 'features'])
def test_pretrained_encoder_file(tmp_path, kind):
    torch.manual_seed(0)
    trained = PhysicsEncoder(hidden_dim=8, out_dim=16, thermal_encoder=kind).eval()
    state, path = trained.state_dict(), tmp_path / 'physics_encoder.pth'
    ckpt = {'model_state': {'physics_encoder.' + k: v for k, v in state.items()},
            'encoder_state_dict': state, 'args': {'num_frames': 4, 'thermal_dt': 0.5}}
    torch.save(ckpt, path)
    encoder, cfg = tool.load_encoder(path, 'cpu')
    assert cfg['trained_in'] == 'one scale' and cfg['thermal_dt'] == encoder.thermal_dt == 0.5
    seq, rgb = 20 + torch.rand(1, 4, 16, 20), torch.rand(1, 3, 16, 20)
    with torch.no_grad():
        for a, b in zip(trained(seq, rgb, times=torch.arange(4.)), encoder(seq, rgb, times=torch.arange(4.))):
            assert torch.equal(a, b)
    with pytest.raises(ValueError, match='--backbone'):
        tool.load_encoder(path, 'cpu', backbone_type='stub')
    state.pop('alpha_head.1.weight')
    torch.save(ckpt, path)
    with pytest.raises(RuntimeError, match='alpha_head'):
        tool.load_encoder(path, 'cpu')
