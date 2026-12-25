"""The PDE residual on an analytic solution of the heat equation.

    T(x, y, t) = T_amb + A exp(-r t) cos(pi m (x + 1/2) / W) cos(pi n (y + 1/2) / H)

solves dT/dt = alpha lap(T) - k (T - T_amb) with zero flux through the image borders. The
cosine is an exact eigenvector of the 5-point Laplacian with replicated edges, so with
r = alpha * mu + k the only error left is that of the time derivative.
"""

import math

import pytest
import torch

from losses.physics_loss import PDEResidualLoss, prepare_times

H, W, M, N = 24, 32, 2, 1
ALPHA, K, T_AMB, AMPLITUDE = 3.0, 0.5, 21.0, 10.0
MU = 4.0 - 2.0 * math.cos(math.pi * M / W) - 2.0 * math.cos(math.pi * N / H)   # -eigenvalue

UNIFORM = [0.00, 0.02, 0.04, 0.06, 0.08, 0.10]
UNEVEN  = [0.00, 0.01, 0.03, 0.04, 0.08, 0.10]


def _solution(times):
    t = torch.tensor(times, dtype=torch.float64)
    x = torch.cos(math.pi * M * (torch.arange(W, dtype=torch.float64) + 0.5) / W)
    y = torch.cos(math.pi * N * (torch.arange(H, dtype=torch.float64) + 0.5) / H)
    decay = torch.exp(-(ALPHA * MU + K) * t)
    return T_AMB + AMPLITUDE * decay[None, :, None, None] * (y[:, None] * x)[None, None], t


def _pde(seq, alpha, k, times, dt=0.02):
    loss = PDEResidualLoss(dt=dt).double()
    maps = [torch.full((1, 1, H, W), v, dtype=torch.float64) for v in (alpha, k)]
    ambient = torch.full((1, 1, 1, 1), T_AMB, dtype=torch.float64)
    return loss(seq, *maps, ambient, times=times)[1]['pde']


@pytest.mark.parametrize('times, pass_times', [(UNIFORM, False), (UNIFORM, True), (UNEVEN, True)])
def test_residual_is_smallest_at_the_true_parameters(times, pass_times):
    seq, t = _solution(times)
    t = t if pass_times else None
    true = _pde(seq, ALPHA, K, t)
    scale = _pde(seq, 0.0, 0.0, t)              # mean squared dT/dt
    assert true < 1e-6 * scale                  # over all pixels, the border included
    for alpha, k in ((0.0, 0.0), (2 * ALPHA, K), (ALPHA / 2, K), (ALPHA, 2 * K), (ALPHA, 0.0)):
        assert _pde(seq, alpha, k, t) > 1e3 * true, (alpha, k)


def test_uneven_frames_need_their_times():
    seq, t = _solution(UNEVEN)
    assert _pde(seq, ALPHA, K, None) > 1e3 * _pde(seq, ALPHA, K, t)


def test_laplacian_at_the_border():
    loss = PDEResidualLoss().double()
    seq, _ = _solution([0.0])
    lap = loss._laplacian(seq)[0, 0]
    assert torch.allclose(lap, -MU * (seq[0, 0] - T_AMB), atol=1e-9)
    # Padding with zeros would give -25 at the edges and -50 in the corners
    flat = torch.full((1, 1, 6, 7), 25.0, dtype=torch.float64)
    assert loss._laplacian(flat).abs().max() == 0


def test_time_derivative_is_exact_for_a_parabola_at_uneven_times():
    t = torch.tensor([[0.0, 0.3, 0.5, 1.7, 2.0]], dtype=torch.float64)
    seq = (4.0 - 3.0 * t + 2.0 * t ** 2)[:, :, None, None]
    got = PDEResidualLoss().double()._temporal_deriv(seq, t)[0, :, 0, 0]
    assert torch.allclose(got, (-3.0 + 4.0 * t)[0, 1:-1])


def test_constant_maps_have_no_smoothness_penalty():
    assert PDEResidualLoss()._smoothness(torch.full((1, 1, 8, 9), 5.0)) == 0


@pytest.mark.parametrize('bad', [
    [0.0, 0.1, 0.1, 0.2, 0.3, 0.4], [0.0, 0.2, 0.1, 0.3, 0.4, 0.5],
    [0.0, 0.1, float('nan'), 0.3, 0.4, 0.5], [0.0, 0.1, 0.2, 0.3, 0.4, float('inf')],
    [0.0, 0.1, 0.2]])
def test_bad_times_are_refused(bad):
    seq, _ = _solution(UNIFORM)
    with pytest.raises(ValueError):
        _pde(seq, ALPHA, K, torch.tensor(bad, dtype=torch.float64))


def test_a_single_non_finite_time_is_refused():
    with pytest.raises(ValueError, match='finite'):
        prepare_times(torch.tensor([float('inf')]), 1, 1, torch.zeros(1))


@pytest.mark.parametrize('pass_times', [False, True])
def test_loss_keeps_full_precision_under_autocast(pass_times):
    seq, t = _solution(UNIFORM)
    seq, t = seq.float(), t.float() if pass_times else None
    torch.manual_seed(0)
    alpha, k = (torch.rand(1, 1, H, W, requires_grad=True) for _ in range(2))
    results = []
    for enabled in (False, True):
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=enabled):
            total, parts = PDEResidualLoss(dt=0.02)(seq, alpha, k, times=t)
        assert total.dtype == torch.float32
        results.append((total, parts, *torch.autograd.grad(total, (alpha, k))))
    full, mixed = results
    assert full[1] == mixed[1] and all(torch.equal(full[i], mixed[i]) for i in (0, 2, 3))


def test_half_precision_maps_are_accepted():
    """The encoder returns half-precision maps under autocast."""
    seq, _ = _solution(UNIFORM)
    maps = [torch.full((1, 1, H, W), v) for v in (0.5, 0.25)]       # exact in bfloat16
    loss = PDEResidualLoss(dt=0.02)
    assert torch.equal(loss(seq.float(), *maps)[0],
                       loss(seq.float(), *(m.bfloat16() for m in maps))[0])


def test_fewer_than_three_frames_give_zero():
    seq, t = _solution(UNIFORM[:2])
    assert _pde(seq, ALPHA, K, t) == 0
