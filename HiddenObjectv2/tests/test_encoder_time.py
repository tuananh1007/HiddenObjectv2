"""Does the thermal encoder see the order of the frames, and their times?"""

import math

import numpy as np
import pytest
import torch

from models.encoders.physics_encoder import PhysicsEncoder, ThermographicFeatures


def _encoder(kind):
    torch.manual_seed(0)
    return PhysicsEncoder(hidden_dim=16, out_dim=16, num_temporal_frames=6,
                          thermal_encoder=kind).eval()


def _cooling_scene(T=6, H=24, W=32):
    """Pixels that cool at different rates, with a little noise."""
    torch.manual_seed(1)
    rate = torch.rand(1, 1, H, W) * 2.0
    t = torch.arange(T).view(1, T, 1, 1) * 0.1
    return 20.0 + 10.0 * torch.exp(-rate * t) + 0.05 * torch.randn(1, T, H, W), \
        torch.rand(1, 3, H, W)


def _largest_change(encoder, seq_a, seq_b, rgb, **kwargs):
    with torch.no_grad():
        a, b = encoder(seq_a, rgb, **kwargs), encoder(seq_b, rgb, **kwargs)
    return max((x - y).abs().max().item() / x.abs().max().item() for x, y in zip(a, b))


@pytest.mark.parametrize('order', [[5, 4, 3, 2, 1, 0], [2, 0, 5, 1, 4, 3]])
def test_per_frame_ignores_frame_order(order):
    seq, rgb = _cooling_scene()
    assert _largest_change(_encoder('per_frame'), seq, seq[:, order], rgb) < 1e-4


@pytest.mark.parametrize('kind', ['factored3d', 'features'])
def test_time_aware_encoders_see_frame_order(kind):
    seq, rgb = _cooling_scene()
    assert _largest_change(_encoder(kind), seq, seq.flip(1), rgb) > 1e-2


def test_use_factored_conv3d_is_an_alias():
    assert PhysicsEncoder(hidden_dim=8, out_dim=8,
                          use_factored_conv3d=True).thermal_encoder == 'factored3d'


def test_only_the_features_encoder_uses_the_times():
    seq, rgb = _cooling_scene()
    t = torch.arange(6) * 0.1
    for kind, used in (('per_frame', False), ('factored3d', False), ('features', True)):
        enc = _encoder(kind)
        with torch.no_grad():
            a, b = enc(seq, rgb, times=t)[2], enc(seq, rgb, times=10 * t)[2]
        assert torch.equal(a, b) != used, kind


def _scale(seq):
    """Half the 1st-to-99th percentile range of one sequence, at least 0.1 degree."""
    values = np.sort(seq.numpy().ravel())
    low, high = (values[round(q * (values.size - 1))] for q in (0.01, 0.99))
    return max(0.5 * (high - low), 0.1)


def _rates(decay):
    """Undo the compression of the decay channel; rates in 1/s."""
    return 0.01 * torch.sinh(decay * math.asinh(10.0 / 0.01))


def test_features_measure_the_cooling():
    """A linear ramp has the known slope and no curvature, also at uneven times."""
    times = torch.tensor([[0.0, 0.1, 0.4, 1.0, 2.0]])
    rate = torch.linspace(1.0, 3.0, 64).view(1, 1, 8, 8)            # degrees per second
    seq = 30.0 - rate * times.view(1, 5, 1, 1)
    contrast, slope, curvature, decay, laplacian = ThermographicFeatures()(seq, times)[0]
    scale = _scale(seq)
    # Slope is the change over half the clip (1 s) in units of the scale, then asinh
    assert torch.allclose(slope, torch.asinh(-rate[0, 0] * 1.0 / scale), rtol=1e-3)
    assert curvature.abs().max() < 1e-3
    assert (decay > 0).all()
    assert contrast[0, 0] > contrast[-1, -1]                         # slow cooling stays warm
    mean = seq[0].mean(0).numpy()
    wide = np.pad(mean, 1, mode='edge')
    expected = (wide[:-2, 1:-1] + wide[2:, 1:-1] + wide[1:-1, :-2] + wide[1:-1, 2:] - 4 * mean) / scale
    np.testing.assert_allclose(laplacian.numpy(), np.arcsinh(expected), atol=1e-3)

    still = ThermographicFeatures()(seq[:, :1], times[:, :1])[0]
    assert (still[1:4] == 0).all(), 'one frame has no slope, curvature or decay'


def test_features_measure_a_parabola():
    """T = 20 + a tau² + b tau has the quadratic coefficient a, at uneven times."""
    times = torch.tensor([[0.0, 0.5, 0.7, 2.0, 3.1, 4.0]])
    tau = (times / 2.0 - 1.0).view(1, 6, 1, 1)
    a = torch.linspace(-2.0, 2.0, 64).view(1, 1, 8, 8)
    seq = 20.0 + a * tau ** 2 + 0.5 * tau
    curvature = ThermographicFeatures()(seq, times)[0, 2]
    assert torch.allclose(curvature, torch.asinh(a[0, 0] / _scale(seq)), atol=1e-3)


AMBIENT = 21.0
EVEN = np.linspace(0.0, 1.0, 8)
UNEVEN = np.array([0.0, 0.03, 0.08, 0.15, 0.3, 0.5, 0.7, 1.0])


def _exponential_rate(k, clip, spacing=EVEN, start=20.0):
    """Recovered rate of pixels that start `start` degrees from ambient and decay at k, and of
    the background at ambient. Half of the image is background, so ambient is known exactly."""
    t = torch.tensor(spacing * clip, dtype=torch.float32)
    seq = torch.full((1, len(t), 12, 16), AMBIENT)
    seq[:, :, :, 8:] += start * torch.exp(-k * t).view(1, -1, 1, 1)
    decay = ThermographicFeatures()(seq, t[None])[0, 3]
    assert torch.isfinite(decay).all()
    rates = _rates(decay)
    return rates[0, -1].item(), rates[:, :8].abs().max().item()


@pytest.mark.parametrize('spacing', [EVEN, UNEVEN], ids=['even', 'uneven'])
@pytest.mark.parametrize('clip', [0.7, 3.5, 31.0])
def test_decay_channel_recovers_the_rate(clip, spacing):
    last = 0.0
    for k in (0.01, 0.05, 0.1, 0.5, 2.0, 3.5, 6.0):
        rate, at_ambient = _exponential_rate(k, clip, spacing)
        if 20.0 * math.exp(-k * clip) > 0.5:         # still above the floor in the last frame
            assert rate == pytest.approx(k, rel=0.1), k
        else:                                        # a lower bound that does not fall back
            assert 0 < rate < 1.02 * k, k
            assert rate > 0.95 * last, k
        assert at_ambient < 1e-6
        last = rate


@pytest.mark.parametrize('spacing', [EVEN, UNEVEN], ids=['even', 'uneven'])
def test_warming_towards_ambient_is_the_same_rate(spacing):
    """Cold pixels must be under 10% of the image, or they set the ambient estimate."""
    t = torch.tensor(spacing * 3.5, dtype=torch.float32)
    seq = torch.full((1, len(t), 12, 16), AMBIENT)
    seq[:, :, 2:4, 2:4] -= 15.0 * torch.exp(-0.5 * t).view(1, -1, 1, 1)
    seq[:, :, 8:10, 8:10] += 15.0 * torch.exp(-0.5 * t).view(1, -1, 1, 1)
    rates = _rates(ThermographicFeatures()(seq, t[None])[0, 3])
    assert rates[2, 2].item() == pytest.approx(0.5, rel=0.02)
    assert rates[2, 2].item() == pytest.approx(rates[8, 8].item(), rel=1e-3)


@pytest.mark.parametrize('degrees, height, width, noise', [
    (5.0, 8, 12, 0.05), (5.0, 12, 14, 0.05), (5.0, 30, 30, 0.05), (20.0, 8, 12, 0.0)])
def test_small_warm_objects_keep_the_channels_bounded(degrees, height, width, noise):
    """An object under about 1% of the image does not enter the scale of the sequence."""
    torch.manual_seed(0)
    t = torch.arange(8) * 0.5
    seq = AMBIENT + noise * torch.randn(1, 8, 120, 160)
    seq[:, :, 40:40 + height, 60:60 + width] += degrees * torch.exp(-0.3 * t).view(1, 8, 1, 1)
    features = ThermographicFeatures()(seq, t[None])[0]
    assert features.abs().max() < 6.7
    assert features[0, 41, 61] > 1.0                                 # and the object stands out


def test_features_have_finite_gradients_for_the_frames():
    """The adversarial evaluation differentiates with respect to the thermal input."""
    t = torch.arange(8) * 4.0                      # cools below the floor within the clip
    seq = torch.full((1, 8, 12, 16), AMBIENT)
    seq[:, :, 4:8, 4:8] += 20.0 * torch.exp(-1.0 * t).view(1, 8, 1, 1)
    seq.requires_grad_(True)
    ThermographicFeatures()(seq, t[None]).sum().backward()
    assert torch.isfinite(seq.grad).all() and seq.grad.abs().max() > 0


def test_features_encoder_has_no_per_frame_output():
    seq, rgb = _cooling_scene()
    with pytest.raises(RuntimeError, match='per-frame features'):
        _encoder('features').forward_temporal(seq, rgb)


@pytest.mark.parametrize('kwargs, sees_order', [
    ({}, False), ({'temporal_pcaf': True}, False),
    ({'thermal_encoder': 'factored3d'}, True), ({'thermal_encoder': 'features'}, True)])
def test_order_through_the_whole_model(kwargs, sees_order):
    """Temporal PCAF attends over the frames, but without their positions."""
    from tools.train_synthetic import SyntheticModel
    seq, rgb = _cooling_scene(H=32, W=48)
    torch.manual_seed(0)
    model = SyntheticModel(physics_hidden_dim=16, physics_out_dim=16, num_temporal_frames=6,
                           img_size=(32, 48), **kwargs).eval()
    with torch.no_grad():
        a, b = model(rgb, seq), model(rgb, seq.flip(1))
    change = ((a - b).abs().max() / a.abs().max()).item()
    assert change > 1e-3 if sees_order else change < 1e-4, change
