"""Frame times on their way to the encoder and the physics loss: the model of train.py, and
the pretraining tool."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

import models.builder as builder
from conftest import run_tool
from tools.pretrain_physics_unlabeled import UnlabeledThermalDataset

T, H, W = 4, 32, 48


@pytest.fixture
def model(monkeypatch):
    """HiddenObjectsTask2 with the stub CNN in place of VMamba."""
    from tools.train_synthetic import StubBackbone
    channels = [16, 24, 32, 40]
    monkeypatch.setattr(builder, '_build_v1_backbone',
                        lambda name, pretrained=None: (StubBackbone(channels), channels))
    torch.manual_seed(0)
    cfg = SimpleNamespace(image_height=H, image_width=W, num_classes=2, physics_hidden_dim=8,
                          physics_out_dim=16, num_temporal_frames=T, backbone='v1_tiny',
                          decoder_dim=32, pcaf_num_heads=4, thermal_dt=0.1,
                          bn_eps=1e-3, bn_momentum=0.1)
    return builder.HiddenObjectsTask2(cfg, criterion=nn.CrossEntropyLoss()).eval()


@pytest.fixture
def batch():
    torch.manual_seed(1)
    return (torch.rand(2, 3, H, W), 20.0 + torch.rand(2, T, H, W).cumsum(1),
            torch.zeros(2, H, W, dtype=torch.long))


def _pde(model, batch, times):
    """The physics loss in Stage 1 and in Stage 2."""
    rgb, seq, label = batch
    kwargs = {} if times is None else {'times': times}
    with torch.no_grad():
        return (model.forward_physics_pretrain(rgb, seq, **kwargs)[1]['pde'],
                model(rgb, seq, label=label, **kwargs)[1]['pde_sub']['pde'])


def test_uniform_times_give_the_loss_without_times(model, batch):
    uniform = torch.arange(T).expand(2, T) * 0.1
    assert _pde(model, batch, uniform) == pytest.approx(_pde(model, batch, None), rel=1e-4)


def test_the_loss_uses_the_times(model, batch):
    slower = torch.arange(T).expand(2, T) * 1.0
    for fast, slow in zip(_pde(model, batch, None), _pde(model, batch, slower)):
        assert abs(slow - fast) > 0.05 * fast


def test_the_encoder_receives_the_times(model, batch):
    seen = []
    model.physics_encoder.register_forward_pre_hook(
        lambda module, args, kwargs: seen.append(kwargs.get('times')), with_kwargs=True)
    times = torch.tensor([[0.0, 0.5, 1.0, 3.0]] * 2)
    _pde(model, batch, times)
    with torch.no_grad():
        model(batch[0], batch[1], times=times)
    assert len(seen) == 3 and all(torch.equal(t, times) for t in seen)


@pytest.mark.parametrize('encoder', ['features', 'factored3d'])
def test_pretraining_starts_a_run_with_the_same_encoder(encoder, heat_pulse_dir, tmp_path):
    ckpt = tmp_path / 'pre' / 'physics_encoder.pth'
    dt = 0.5 if encoder == 'features' else 0.1
    out = run_tool('tools/pretrain_physics_unlabeled.py', '--data-dir', heat_pulse_dir, '--epochs', 1,
                   '--batch-size', 2, '--crop-h', 32, '--crop-w', 48, '--num-workers', 0,
                   '--thermal-encoder', encoder, '--thermal-dt', dt, '--out-ckpt', ckpt)
    command = out[out.index('To fine-tune from this checkpoint'):]
    assert f'--thermal-encoder {encoder} ' in command
    assert ('--thermal-dt 0.5 ' in command) == ('--thermal-dt' in command) == (dt == 0.5)
    assert torch.load(ckpt, map_location='cpu')['thermal_encoder'] == encoder
    train = ['tools/train_synthetic.py', '--data-dir', heat_pulse_dir, '--stage2-only', ckpt,
             '--stage2-epochs', 1, '--batch-size', 2, '--img-h', 32, '--img-w', 48,
             '--num-workers', 0]
    out = run_tool(*train, '--thermal-encoder', encoder, '--log-dir', tmp_path / 'same')
    loaded = [line for line in out.splitlines() if 'physics_encoder:' in line][0].split()
    assert loaded[1] == loaded[3], loaded                    # "N of N tensors loaded"
    assert ('trained with --thermal-dt 0.5, this run uses 0.1' in out) == (dt == 0.5)
    out = run_tool(*train, '--log-dir', tmp_path / 'other', expect=1)
    assert 'physics_encoder tensors were not loaded' in out


@pytest.mark.parametrize('bad', [float('inf'), float('nan')])
def test_pretraining_refuses_non_finite_times(bad, tmp_path):
    for folder, array in (('Thermal', np.zeros((3, 8, 8), np.float32)),
                          ('Times', np.array([0.0, 0.1, bad], np.float32))):
        (tmp_path / folder).mkdir()
        np.save(tmp_path / folder / 'a.npy', array)
    with pytest.raises(ValueError, match='finite'):
        UnlabeledThermalDataset(str(tmp_path), num_frames=3)[0]
