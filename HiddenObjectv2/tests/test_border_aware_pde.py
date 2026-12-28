"""The options of the physics loss for the background next to hot objects: decoupled and
k_edge_weight of PDEResidualLoss, and --border-aware-pde of tools/train_synthetic.py."""

import math

import pytest
import torch

from losses.physics_loss import PDEResidualLoss, prepare_times
from tools import train_synthetic
from tools.train_synthetic import (BORDER_AWARE_K_EDGE_W, SyntheticModel,
                                   build_model_from_checkpoint)

B, T, H, W = 2, 5, 7, 9
UNEVEN = torch.tensor([[0.0, 0.1, 0.25, 0.3, 0.5], [0.0, 0.2, 0.3, 0.45, 0.5]])
PIXEL_SIZE = torch.tensor([[1.25, 0.8], [1.0, 2.0]])
PLAIN = dict(smoothness_weight=0.0, range_weight=0.0)       # the residual term alone


def _inputs(dtype=torch.float32, frames=T):
    """Random frames near 25 degrees, positive maps and an ambient temperature."""
    gen = torch.Generator().manual_seed(0)
    seq = 25 + 3 * torch.rand(B, frames, H, W, generator=gen, dtype=torch.float64)
    alpha = 0.1 + torch.rand(B, 1, H, W, generator=gen, dtype=torch.float64)
    k = 0.1 + torch.rand(B, 1, H, W, generator=gen, dtype=torch.float64)
    ambient = torch.full((B, 1, 1, 1), 22.0, dtype=torch.float64)
    return [x.to(dtype) for x in (seq, alpha, k, ambient)]


def _run(loss, seq, alpha, k, ambient=None, **kwargs):
    """(total, entries, gradient of alpha, gradient of k)"""
    alpha, k = (m.detach().clone().requires_grad_() for m in (alpha, k))
    total, entries = loss(seq, alpha, k, ambient, **kwargs)
    total.backward()
    return total.detach(), entries, alpha.grad, k.grad


def _best_alpha(seq, k, ambient, times=None, pixel_size=None):
    """Least-squares alpha of each pixel for the given k, not below 0."""
    if times is not None:
        times = prepare_times(times, *seq.shape[:2], seq)
    if pixel_size is not None:
        pixel_size = pixel_size.to(seq)
    dT_dt, lap, excess = PDEResidualLoss().equation_terms(seq, ambient, times, pixel_size)
    fit = (lap * (dT_dt + k * excess)).sum(1, keepdim=True) / (lap ** 2).sum(1, keepdim=True)
    return fit.clamp(min=0)


# ---------------------------------------------------------------------------
# Default
# ---------------------------------------------------------------------------

def test_the_default_loss_is_the_plain_residual():
    seq, alpha, k, ambient = _inputs()
    results = [_run(loss, seq, alpha, k, ambient) for loss in
               (PDEResidualLoss(), PDEResidualLoss(decoupled=False, k_edge_weight=0))]

    # The same loss written out from the terms of the equation
    a, c = alpha.clone().requires_grad_(), k.clone().requires_grad_()
    loss = PDEResidualLoss()
    dT_dt, lap, excess = loss.equation_terms(seq, ambient)
    expected = (((dT_dt - a * lap + c * excess) ** 2).mean()
                + 0.01 * (loss._smoothness(a) + loss._smoothness(c))
                + 0.001 * loss._range_penalty(a, c))
    expected.backward()

    for total, entries, grad_alpha, grad_k in results:
        assert set(entries) == {'pde', 'smooth', 'range', 'total'}
        assert entries == results[0][1] and entries['total'] == total.item()
        assert torch.allclose(total, expected.detach(), rtol=1e-6)
        assert torch.allclose(grad_alpha, a.grad, rtol=1e-5, atol=1e-7)
        assert torch.allclose(grad_k, c.grad, rtol=1e-5, atol=1e-7)
    assert all(torch.equal(x, y) for x, y in zip(results[0][2:], results[1][2:]))


# ---------------------------------------------------------------------------
# decoupled
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('extra', [{}, {'times': UNEVEN}, {'pixel_size': PIXEL_SIZE},
                                   {'times': UNEVEN, 'pixel_size': PIXEL_SIZE}],
                         ids=['plain', 'times', 'pixel_size', 'both'])
def test_decoupled_changes_only_the_gradient_of_k(dtype, extra):
    seq, alpha, k, ambient = _inputs(dtype)
    plain = _run(PDEResidualLoss(), seq, alpha, k, ambient, **extra)
    other = _run(PDEResidualLoss(decoupled=True), seq, alpha, k, ambient, **extra)
    assert other[0].dtype == dtype and torch.equal(other[0], plain[0]) and other[1] == plain[1]
    assert torch.allclose(other[2], plain[2], rtol=1e-6, atol=0)
    assert (other[3] - plain[3]).abs().max() > 0.1 * plain[3].abs().max()

    # With the best alpha of each pixel both losses give k the same gradient
    best = _best_alpha(seq, k, ambient, **extra)
    assert (best == 0).any() and (best > 0).any()            # with and without the bound
    plain, other = (_run(PDEResidualLoss(decoupled=d, **PLAIN), seq, best, k, ambient, **extra)
                    for d in (False, True))
    tolerance = 1e-4 if dtype == torch.float32 else 1e-10
    assert plain[3].abs().max() > 0
    assert (other[3] - plain[3]).abs().max() < tolerance * plain[3].abs().max()


def test_decoupled_gradient_of_k_is_that_of_the_minimised_residual():
    """Against finite differences of the residual with the best alpha put in."""
    seq, alpha, k, ambient = _inputs(torch.float64)
    grad = _run(PDEResidualLoss(decoupled=True, **PLAIN), seq, alpha, k, ambient)[3]

    def minimised(k):
        return PDEResidualLoss(**PLAIN)(seq, _best_alpha(seq, k, ambient), k, ambient)[0]

    step = 1e-5
    for index in ((0, 0, 0, 0), (0, 0, 3, 4), (1, 0, 6, 2)):
        change = torch.zeros_like(k)
        change[index] = step
        slope = (minimised(k + change) - minimised(k - change)) / (2 * step)
        assert slope.item() == pytest.approx(grad[index].item(), rel=1e-5, abs=1e-9)


def test_decoupled_needs_two_interior_frames():
    loss = PDEResidualLoss(decoupled=True)
    seq, alpha, k, ambient = _inputs(frames=3)
    with pytest.raises(ValueError, match='at least 4 frames, got 3'):
        loss(seq, alpha, k, ambient)
    total, entries = loss(seq[:, :2], alpha, k, ambient)
    assert total == 0 and entries == {'pde': 0.0, 'smooth': 0.0, 'range': 0.0, 'total': 0.0}
    loss(_inputs(frames=4)[0], alpha, k, ambient)


def test_decoupled_accepts_frames_without_any_laplacian():
    seq = torch.linspace(30, 26, T).view(1, T, 1, 1).expand(B, T, H, W)
    _, alpha, k, ambient = _inputs()
    results = [_run(PDEResidualLoss(decoupled=d, **PLAIN), seq, alpha, k, ambient)
               for d in (False, True)]
    assert torch.isfinite(results[1][3]).all()
    assert torch.allclose(results[1][3], results[0][3], rtol=1e-5)      # alpha plays no part


def test_full_precision_under_autocast():
    seq, alpha, k, ambient = _inputs()
    loss = PDEResidualLoss(decoupled=True, k_edge_weight=3.0)
    expected = _run(loss, seq, alpha, k, ambient)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        got = _run(loss, seq, alpha, k, ambient)
    assert got[0].dtype == torch.float32 and got[1] == expected[1]
    assert all(torch.equal(x, y) for x, y in zip(got[2:], expected[2:]))


def test_an_alpha_that_is_too_low_does_not_push_k_down():
    # excess = 2 cosh(0.3 x) exp(-RATE t). Away from the left and right edges the 5-point
    # Laplacian of cosh(0.3 x) is Q cosh(0.3 x) with Q = 2 cosh(0.3) - 2, so there
    #     lap = Q * excess   and   dT/dt = -rate * excess   (rate: finite difference of exp)
    # and the residual is (k - rate - alpha * Q) * excess. alpha = ALPHA with
    # k = ALPHA * Q + rate solves the equation, with both terms 9 times dT/dt or more.
    ALPHA, RATE, dt = 5.0, 0.05, 0.1
    Q, rate = 2 * math.cosh(0.3) - 2, math.sinh(RATE * dt) / dt
    x = torch.arange(W, dtype=torch.float64) - W // 2
    decay = torch.exp(-RATE * dt * torch.arange(T, dtype=torch.float64))
    excess = 2 * decay.view(1, T, 1, 1) * torch.cosh(0.3 * x).expand(1, 1, H, W)
    ambient = torch.full((1, 1, 1, 1), 22.0, dtype=torch.float64)
    seq = ambient + excess
    inner = (..., slice(1, -1))                              # without the two edge columns

    terms = PDEResidualLoss(dt=dt).double().equation_terms(seq, ambient)
    dT_dt, lap, difference = (term[inner] for term in terms)
    assert torch.allclose(lap, Q * difference) and torch.allclose(dT_dt, -rate * difference)
    assert (ALPHA * lap > 9 * dT_dt.abs()).all()

    def gradient_of_k(decoupled, alpha, k):
        maps = [torch.full((1, 1, H, W), v, dtype=torch.float64) for v in (alpha, k)]
        loss = PDEResidualLoss(dt=dt, decoupled=decoupled, **PLAIN)
        return _run(loss, seq, *maps, ambient)[3][inner]

    k_true = ALPHA * Q + rate
    # The residual is (ALPHA - alpha) * Q * excess > 0: a descent step on it lowers k,
    # although k is right. Some alpha >= 0 fits this k exactly, so nothing is left for k.
    for alpha in (0.0, 0.5 * ALPHA, 0.9 * ALPHA):
        plain, other = gradient_of_k(False, alpha, k_true), gradient_of_k(True, alpha, k_true)
        assert (plain > 0).all()
        assert (other.abs() < 1e-9 * plain).all()
    # Below k = rate the pixel cools faster than k allows and no alpha >= 0 can make up for
    # it: k is pushed up.
    assert (gradient_of_k(True, 0.5 * ALPHA, 0.5 * rate) < 0).all()


# ---------------------------------------------------------------------------
# k_edge
# ---------------------------------------------------------------------------

def _k_edge(seq, k, **kwargs):
    loss = PDEResidualLoss(k_edge_weight=1.0, **kwargs)
    return loss(seq, torch.ones_like(k), k)[1]['k_edge']


def test_k_edge_equals_the_formula():
    # Interior frames with the mean [[0, 2], [1, 6]]; the first and the last frame do not count
    seq = torch.tensor([[[90., 0.], [0., 50.]],
                        [[-1., 1.], [1., 4.]],
                        [[1., 3.], [1., 8.]],
                        [[0., 70.], [30., 0.]]])[None]
    k = torch.tensor([[[[0.0, 1.0], [3.0, 3.0]]]])
    # down the columns: steps of k 3 and 2 at 1 and 4 degrees; along the rows: 1 and 0 at 2 and 5
    for scale in (2.0, 0.5):
        expected = (3 * math.exp(-1 / scale) + 2 * math.exp(-4 / scale) + math.exp(-2 / scale)) / 4
        assert _k_edge(seq, k, k_edge_scale=scale) == pytest.approx(expected, rel=1e-6)


def test_k_edge_is_zero_for_a_constant_k():
    assert _k_edge(_inputs()[0], torch.full((B, 1, H, W), 0.3)) == 0


def test_a_step_of_k_costs_less_across_a_temperature_step():
    k = torch.full((1, 1, H, W), 0.1)
    k[..., 4:] = 0.5
    level = torch.full((1, T, H, W), 25.0)
    same_place, elsewhere = level.clone(), level.clone()
    same_place[..., 4:] += 8
    elsewhere[..., 7:] += 8
    cost = _k_edge(level, k)
    assert cost == pytest.approx(0.4 / W, rel=1e-5)          # one step of 0.4 in each row
    assert _k_edge(same_place, k) == pytest.approx(math.exp(-4) * cost, rel=1e-5)
    assert _k_edge(elsewhere, k) == pytest.approx(cost, rel=1e-5)


@pytest.mark.parametrize('decoupled', [False, True])
def test_k_edge_is_part_of_the_total_and_trains_only_k(decoupled):
    seq, alpha, k, ambient = _inputs(torch.float64)
    results = []
    for weight in (0.0, 3.0):
        frames = seq.clone().requires_grad_()
        loss = PDEResidualLoss(decoupled=decoupled, k_edge_weight=weight)
        results.append((*_run(loss, frames, alpha, k, ambient), frames.grad))
    without, with_ = results
    assert set(with_[1]) - set(without[1]) == {'k_edge'} and with_[1]['k_edge'] > 0
    assert with_[1]['total'] == with_[0].item()
    assert with_[1]['total'] == pytest.approx(without[1]['total'] + 3 * with_[1]['k_edge'], rel=1e-12)
    assert all(with_[1][name] == without[1][name] for name in ('pde', 'smooth', 'range'))
    assert torch.equal(with_[2], without[2]) and not torch.allclose(with_[3], without[3])
    assert torch.equal(with_[4], without[4])                 # no gradient into the frames


@pytest.mark.parametrize('bad', [{'k_edge_weight': -1.0}, {'k_edge_weight': 1.0, 'k_edge_scale': 0.0},
                                 {'k_edge_scale': -2.0}, {'k_edge_scale': float('nan')},
                                 {'k_edge_weight': float('nan')}, {'k_edge_weight': float('inf')},
                                 {'k_edge_scale': float('inf')}])
def test_bad_k_edge_settings_are_refused(bad):
    with pytest.raises(ValueError, match='k_edge_weight must be finite and >= 0'):
        PDEResidualLoss(**bad)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

SMALL = ('--num-workers', 0, '--img-h', 32, '--img-w', 48)


@pytest.mark.parametrize('option', [False, True])
def test_trainer_passes_and_records_the_option(monkeypatch, run_main, capsys, heat_pulse_dir,
                                               tmp_path, option):
    used, loss_forward = [], PDEResidualLoss.forward

    def spy(self, *args, **kwargs):
        used.append((self.decoupled, self.k_edge_weight))
        return loss_forward(self, *args, **kwargs)

    monkeypatch.setattr(PDEResidualLoss, 'forward', spy)
    run_main(train_synthetic, '--data-dir', heat_pulse_dir, *SMALL, '--stage1-epochs', 1,
             '--stage2-epochs', 1, '--batch-size', 4, '--log-dir', tmp_path,
             *(['--border-aware-pde'] if option else []))
    settings = (option, BORDER_AWARE_K_EDGE_W if option else 0)
    assert used == [settings] * 2                            # one batch in each stage
    assert ('Physics loss: k trained on' in capsys.readouterr().out) == option

    for name in ('s1_epoch_001.pth', 's2_epoch_001.pth', 'best.pth'):
        ckpt = torch.load(str(tmp_path / 'ckpt' / name), map_location='cpu')
        assert ckpt['border_aware_pde'] is option
        config = ckpt['model_config']
        assert (config['pde_decoupled'], config['pde_k_edge_w']) == settings
    model, _ = build_model_from_checkpoint(ckpt)
    assert (model.pde_loss.decoupled, model.pde_loss.k_edge_weight) == settings


def test_three_frames_are_refused(run_main, capsys, tmp_path):
    with pytest.raises(SystemExit) as stop:
        run_main(train_synthetic, '--data-dir', tmp_path, '--border-aware-pde', '--num-frames', 3,
                 '--log-dir', tmp_path / 'run')
    assert stop.value.code == 2
    assert '--border-aware-pde needs --num-frames 4 or more' in capsys.readouterr().err
    assert not (tmp_path / 'run').exists()


@pytest.mark.parametrize('ablation', ['--ablate-alpha', '--ablate-k'])
def test_ablations_are_refused(run_main, capsys, tmp_path, ablation):
    with pytest.raises(SystemExit) as stop:
        run_main(train_synthetic, '--data-dir', tmp_path, '--border-aware-pde', ablation,
                 '--log-dir', tmp_path / 'run')
    assert stop.value.code == 2
    assert '--border-aware-pde cannot be combined with --ablate-alpha or --ablate-k' in (
        capsys.readouterr().err)
    assert not (tmp_path / 'run').exists()


def test_model_is_rebuilt_with_the_stored_settings():
    model = SyntheticModel(physics_hidden_dim=8, physics_out_dim=16, img_size=(32, 48),
                           pde_decoupled=True, pde_k_edge_w=7.0, pde_k_edge_scale=1.5)
    ckpt = {'model_state': model.state_dict(), 'model_config': model.model_config}

    def settings(ckpt, **overrides):
        loss = build_model_from_checkpoint(ckpt, **overrides)[0].pde_loss
        return loss.decoupled, loss.k_edge_weight, loss.k_edge_scale

    assert settings(ckpt) == (True, 7.0, 1.5)
    with pytest.warns(UserWarning, match='pde_decoupled: True -> False'):    # a run-time setting
        assert settings(ckpt, pde_decoupled=False) == (False, 7.0, 1.5)

    # Files written before the option existed have none of the three entries
    names = ('pde_decoupled', 'pde_k_edge_w', 'pde_k_edge_scale')
    assert set(names) <= set(ckpt['model_config'])
    ckpt['model_config'] = {k: v for k, v in ckpt['model_config'].items() if k not in names}
    assert settings(ckpt) == (False, 0.0, 2.0)


@pytest.mark.parametrize('stored, option', [(None, False), (None, True), (True, True), (True, False)])
def test_stage2_only_warns_about_another_physics_loss(run_main, capsys, heat_pulse_dir, tmp_path,
                                                      stored, option):
    torch.manual_seed(0)
    ckpt = {'model_state': SyntheticModel(img_size=(32, 48)).state_dict()}
    if stored is not None:                                   # older files have no such entry
        ckpt['border_aware_pde'] = stored
    torch.save(ckpt, tmp_path / 's1.pth')
    run_main(train_synthetic, '--data-dir', heat_pulse_dir, *SMALL, '--stage2-only',
             tmp_path / 's1.pth', '--stage2-epochs', 0, '--log-dir', tmp_path / 'run',
             *(['--border-aware-pde'] if option else []))
    out = capsys.readouterr().out
    with_, without = ('this run', 'the checkpoint') if option else ('the checkpoint', 'this run')
    warning = f'WARNING: {with_} uses --border-aware-pde and {without} does not'
    assert (warning in out) == ('uses --border-aware-pde' in out) == (bool(stored) != option)
