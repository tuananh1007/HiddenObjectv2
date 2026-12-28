"""Initial scale of the alpha and k output layers of the physics encoder, and the option
that restores the scale of earlier versions in each trainer."""

import math
import types

import pytest
import torch
import torch.nn as nn

import models.builder as builder
import train_privacy
from models.encoders.physics_encoder import THERMAL_ENCODERS, PhysicsEncoder
from tools import pretrain_physics_unlabeled, train_synthetic
from tools.train_synthetic import StubBackbone, SyntheticModel
from conftest import run_tool

OUTPUT_LAYERS = ('alpha_head.1.weight', 'k_head.1.weight')


def _encoder(seed=0, **kwargs):
    torch.manual_seed(seed)
    return PhysicsEncoder(**kwargs)


@pytest.mark.parametrize('thermal_encoder', THERMAL_ENCODERS)
@pytest.mark.parametrize('hidden_dim', [8, 64])
def test_only_the_two_output_layers_change(thermal_encoder, hidden_dim):
    new = _encoder(hidden_dim=hidden_dim, thermal_encoder=thermal_encoder).state_dict()
    old = _encoder(hidden_dim=hidden_dim, thermal_encoder=thermal_encoder,
                   legacy_head_init=True).state_dict()
    assert set(OUTPUT_LAYERS) <= set(new) and set(new) == set(old)
    for name in new:
        if name in OUTPUT_LAYERS:
            assert new[name].shape == (1, hidden_dim, 1, 1)
            assert torch.allclose(old[name], new[name] * math.sqrt(hidden_dim), rtol=1e-5)
        else:
            assert torch.equal(old[name], new[name]), name


def test_the_momentum_encoder_is_built_with_the_same_output_layers():
    """With --use-moco --moco-legacy-init the momentum encoder keeps its random weights in
    Stage 2, so a run of an earlier version needs both options."""
    states = {}
    for legacy in (False, True):
        torch.manual_seed(0)
        states[legacy] = SyntheticModel(physics_hidden_dim=16, physics_out_dim=16, img_size=(32, 48),
                                        use_moco=True, w_contrast=0.1,
                                        legacy_head_init=legacy).state_dict()
    for name in OUTPUT_LAYERS:
        for legacy in (False, True):
            assert torch.equal(states[legacy]['encoder_k.' + name],
                               states[legacy]['physics_encoder.' + name])
        assert torch.allclose(states[True]['encoder_k.' + name],
                              4 * states[False]['encoder_k.' + name], rtol=1e-5)
    assert all(torch.equal(states[True][name], states[False][name]) for name in states[True]
               if not name.endswith(OUTPUT_LAYERS))


def test_legacy_head_init_equals_the_earlier_rule(monkeypatch):
    """legacy_head_init=True against a copy of the initialisation that earlier versions used."""
    def committed(self, legacy_head_init=False):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv3d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    legacy = _encoder(3, legacy_head_init=True).state_dict()
    monkeypatch.setattr(PhysicsEncoder, '_init_weights', committed)
    earlier = _encoder(3).state_dict()
    assert all(torch.equal(legacy[name], earlier[name]) for name in earlier)


def _raw_maps(encoder):
    """Outputs of the two output layers, before the softplus, for one random batch."""
    raw = {}
    hooks = [getattr(encoder, head)[-1].register_forward_hook(
        lambda module, inputs, output, head=head: raw.__setitem__(head, output.detach()))
        for head in ('alpha_head', 'k_head')]
    torch.manual_seed(1)
    encoder.train()(torch.randn(2, 4, 48, 64) * 8 + 30, torch.randn(2, 3, 48, 64))
    for hook in hooks:
        hook.remove()
    return raw


def test_raw_maps_start_about_one_unit_wide():
    new, old = _raw_maps(_encoder(hidden_dim=64)), _raw_maps(_encoder(hidden_dim=64, legacy_head_init=True))
    for head in ('alpha_head', 'k_head'):
        assert 0.4 < new[head].std() < 2.5
        assert new[head].abs().max() < 10                    # the softplus still has a slope there
        assert torch.allclose(old[head], 8 * new[head], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize('legacy', [False, True])
def test_first_step_of_stage_1(monkeypatch, capsys, run_main, heat_pulse_dir, tmp_path, legacy):
    """With the earlier scale, the first optimiser step throws k below the range in which the
    softplus has a usable slope on a large share of the pixels. The default does not."""
    raw, losses, pretrain = [], [], SyntheticModel.forward_physics_pretrain

    def spy(self, *args, **kwargs):
        hook = self.physics_encoder.k_head[-1].register_forward_hook(
            lambda module, inputs, output: raw.append(output.detach()))
        try:
            out = pretrain(self, *args, **kwargs)
        finally:
            hook.remove()
        losses.append(out[0].item())
        return out

    monkeypatch.setattr(SyntheticModel, 'forward_physics_pretrain', spy)
    run_main(train_synthetic, '--data-dir', heat_pulse_dir, '--stage1-epochs', 2, '--stage1-only',
             '--batch-size', 4, '--img-h', 120, '--img-w', 160, '--num-workers', 0, '--seed', 0,
             '--log-dir', tmp_path / 'run', *(['--legacy-head-init'] if legacy else []))
    out = capsys.readouterr().out

    assert len(raw) == 2                                     # 4 training scenes: one step per epoch
    # softplus'(-7) is 0.0009: below that a map hardly follows its gradient
    stuck = [(r < -7).float().mean().item() for r in raw]
    if legacy:
        assert stuck[1] > 0.05, (losses, stuck)
    else:
        assert losses[0] < 2000 and stuck[1] < 0.02, (losses, stuck)
    assert ('--legacy-head-init' in out) == legacy

    ckpt = torch.load(str(tmp_path / 'run' / 'ckpt' / 's1_epoch_002.pth'), map_location='cpu')
    assert ckpt['legacy_head_init'] is legacy
    assert 'legacy_head_init' not in ckpt['model_config']    # not needed to rebuild the model
    model, config = train_synthetic.build_model_from_checkpoint(ckpt)
    assert 'legacy_head_init' not in config
    assert all(torch.equal(v, ckpt['model_state'][k]) for k, v in model.state_dict().items()
               if k.startswith('physics_encoder.'))


def test_model_config_can_still_be_rebuilt_without_the_option():
    """Checkpoints written before the option existed hold neither entry."""
    torch.manual_seed(0)
    model = SyntheticModel(physics_hidden_dim=8, physics_out_dim=16, img_size=(32, 48),
                           legacy_head_init=True)
    assert 'legacy_head_init' not in model.model_config
    rebuilt, _ = train_synthetic.build_model_from_checkpoint(
        {'model_state': model.state_dict(), 'model_config': model.model_config})
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in rebuilt.state_dict().items())
    with pytest.raises(TypeError, match='unknown setting'):
        train_synthetic.build_model_from_checkpoint(
            {'model_state': model.state_dict(), 'model_config': model.model_config},
            legacy_head_init=True)


# ---------------------------------------------------------------------------
# The other trainers pass the option on
# ---------------------------------------------------------------------------

@pytest.fixture
def encoder_arguments(monkeypatch):
    """Records legacy_head_init of every PhysicsEncoder that is built."""
    seen, init = [], PhysicsEncoder.__init__

    def spy(self, *args, **kwargs):
        seen.append(kwargs.get('legacy_head_init', False))
        init(self, *args, **kwargs)

    monkeypatch.setattr(PhysicsEncoder, '__init__', spy)
    return seen


@pytest.mark.parametrize('legacy', [False, True])
def test_pretraining_passes_the_option_on(encoder_arguments, run_main, heat_pulse_dir, tmp_path,
                                          caplog, legacy):
    out_ckpt = tmp_path / 'physics_encoder.pth'
    run_main(pretrain_physics_unlabeled, '--data-dir', heat_pulse_dir, '--split', 'train',
             '--epochs', 1, '--batch-size', 2, '--crop-h', 32, '--crop-w', 48, '--num-workers', 0,
             '--out-ckpt', out_ckpt, *(['--legacy-head-init'] if legacy else []))
    assert encoder_arguments == [legacy]
    assert ('--legacy-head-init' in caplog.text) == legacy
    assert torch.load(str(out_ckpt), map_location='cpu')['args']['legacy_head_init'] is legacy


@pytest.mark.parametrize('legacy', [False, True])
def test_privacy_training_passes_the_option_on(monkeypatch, run_main, heat_pulse_dir, tmp_path, legacy):
    class Stop(Exception):
        pass

    def model(**kwargs):
        assert kwargs['legacy_head_init'] is legacy
        raise Stop
    monkeypatch.setattr(train_privacy, 'SyntheticModel', model)
    with pytest.raises(Stop):
        run_main(train_privacy, '--data-dir', heat_pulse_dir, '--flir-dir', heat_pulse_dir,
                 '--log-dir', tmp_path / 'log', *(['--legacy-head-init'] if legacy else []))


def test_privacy_training_refuses_the_option_with_resume(tmp_path):
    out = run_tool('train_privacy.py', '--legacy-head-init', '--resume', tmp_path / 'x.pth', expect=2)
    assert '--legacy-head-init cannot be combined with --resume' in out


@pytest.mark.parametrize('setting', [None, False, True])
def test_the_model_of_train_py_passes_the_option_on(encoder_arguments, monkeypatch, setting):
    channels = [16, 24, 32, 40]
    monkeypatch.setattr(builder, '_build_v1_backbone',
                        lambda name, pretrained=None: (StubBackbone(channels), channels))
    cfg = types.SimpleNamespace(image_height=32, image_width=48, num_classes=2, physics_hidden_dim=8,
                                physics_out_dim=16, num_temporal_frames=4, backbone='v1_tiny',
                                decoder_dim=32, pcaf_num_heads=4, thermal_dt=0.1,
                                bn_eps=1e-3, bn_momentum=0.1)
    if setting is not None:                                  # configurations without the entry
        cfg.legacy_head_init = setting
    builder.HiddenObjectsTask2(cfg, criterion=nn.CrossEntropyLoss())
    assert encoder_arguments == [bool(setting)]
