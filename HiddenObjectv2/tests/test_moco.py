"""The momentum (key) encoder of --use-moco at the start of Stage 2."""

import pytest
import torch

from tools import train_synthetic
from tools.train_synthetic import SyntheticModel


def _key_equals_query(model):
    """{name: equal} over all parameters and buffers of the key encoder and its head."""
    pairs = ((model.physics_encoder, model.encoder_k), (model.proj_q, model.proj_k))
    return {f'{i}.{name}': torch.equal(tensor, key.state_dict()[name])
            for i, (query, key) in enumerate(pairs) for name, tensor in query.state_dict().items()}


def _small_model(**kwargs):
    torch.manual_seed(0)
    return SyntheticModel(physics_hidden_dim=8, physics_out_dim=16, img_size=(32, 48), **kwargs)


def test_sync_copies_parameters_and_batchnorm_statistics():
    model = _small_model(use_moco=True, w_contrast=0.1, moco_queue_size=8)
    with torch.no_grad():
        for module in (model.physics_encoder, model.proj_q):
            for tensor in module.state_dict().values():      # weights and BatchNorm statistics
                tensor.add_(1)
    before = _key_equals_query(model)
    assert not any(before.values())
    assert any('running_mean' in name for name in before)

    model.moco_sync_momentum()
    assert all(_key_equals_query(model).values())
    key_params = [*model.encoder_k.parameters(), *model.proj_k.parameters()]
    assert not any(p.requires_grad for p in key_params)
    with torch.no_grad():                                    # a copy, not the same memory
        next(model.physics_encoder.parameters()).add_(1)
    assert not all(_key_equals_query(model).values())


def test_sync_without_moco_does_nothing():
    model = _small_model()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    model.moco_sync_momentum()
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


@pytest.mark.parametrize('start', ['stage 1', 'stage2-only'])
@pytest.mark.parametrize('legacy', [False, True])
def test_key_encoder_at_the_first_step_of_stage_2(monkeypatch, capsys, run_main, heat_pulse_dir,
                                                  tmp_path, start, legacy):
    seen, forward = [], SyntheticModel.forward

    def spy(self, *args, label=None, **kwargs):
        if label is not None:
            seen.append(_key_equals_query(self))
        return forward(self, *args, label=label, **kwargs)

    monkeypatch.setattr(SyntheticModel, 'forward', spy)
    args = ['--data-dir', heat_pulse_dir, '--stage2-epochs', 1, '--batch-size', 2, '--img-h', 32,
            '--img-w', 48, '--num-workers', 0, '--use-moco', '--w-contrast', 0.1,
            '--log-dir', tmp_path / 'run']
    if start == 'stage 1':
        args += ['--stage1-epochs', 1]
    else:                                                    # a pretrained encoder alone
        torch.manual_seed(5)
        state = {f'physics_encoder.{k}': v
                 for k, v in SyntheticModel(img_size=(32, 48)).physics_encoder.state_dict().items()}
        torch.save({'model_state': state}, tmp_path / 'pre.pth')
        args += ['--stage2-only', tmp_path / 'pre.pth']
    run_main(train_synthetic, *args, *(['--moco-legacy-init'] if legacy else []))
    out = capsys.readouterr().out

    first = seen[0]
    if legacy:
        assert not all(first.values())
    else:
        assert all(first.values()), [name for name, equal in first.items() if not equal]
        assert not all(seen[1].values())                     # from there on the momentum update
    assert ('it starts Stage 2 from the random initialisation' in out) == legacy
    assert ('MoCo: momentum encoder and projection head copied' in out) == (not legacy)
    ckpt = torch.load(str(tmp_path / 'run' / 'ckpt' / 's2_epoch_001.pth'), map_location='cpu')
    assert ckpt['moco_legacy_init'] is legacy
    train_synthetic.build_model_from_checkpoint(ckpt)
