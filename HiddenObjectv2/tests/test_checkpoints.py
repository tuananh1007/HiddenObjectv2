"""Training run, model_config in checkpoints, and strict loading."""

import copy
import json
import re
import shutil

import pytest
import torch

import train_privacy
from conftest import run_tool
from tools import train_synthetic
from tools.eval_time_controls import CONTROLS
from tools.inspect_checkpoint import load_model_for_eval
from tools.train_synthetic import SyntheticModel, _load_pretrained, build_model_from_checkpoint

SMALL = dict(physics_hidden_dim=8, physics_out_dim=16, num_temporal_frames=4,
             img_size=(32, 48))


def _checkpoint(**kwargs):
    torch.manual_seed(0)
    model = SyntheticModel(**{**SMALL, **kwargs}).eval()
    with torch.no_grad():
        model.count_guided_attn.gamma.fill_(0.5)       # so that the gate matters too
    return model, {'model_state': model.state_dict(), 'model_config': model.model_config}


def _inputs():
    torch.manual_seed(1)
    return torch.rand(1, 3, 32, 48), 20 + 5 * torch.rand(1, 4, 32, 48), \
        torch.tensor([[0.0, 0.5, 1.0, 3.0]])


class _Log(list):
    def info(self, msg):
        self.append(msg)


@pytest.mark.parametrize('kwargs', [
    {}, {'temporal_pcaf': True}, {'thermal_encoder': 'factored3d'},
    {'thermal_encoder': 'features', 'thermal_dt': 0.5, 'ablate_k': True},
    {'use_moco': True, 'w_contrast': 0.1, 'moco_queue_size': 8}])
def test_round_trip(tmp_path, kwargs):
    model, ckpt = _checkpoint(**kwargs)
    torch.save(ckpt, tmp_path / 'c.pth')
    again, config = build_model_from_checkpoint(str(tmp_path / 'c.pth'))
    for key, value in {**SMALL, **kwargs}.items():
        assert config[key] == value
    rgb, seq, times = _inputs()
    with torch.no_grad():
        assert torch.equal(model(rgb, seq, times=times), again(rgb, seq, times=times))


@pytest.mark.parametrize('override', [
    {'temporal_pcaf': True}, {'thermal_encoder': 'factored3d'}, {'ablate_alpha': True},
    {'backbone_type': 'vmamba_tiny'}])
def test_contradicting_setting_is_refused(override):
    with pytest.raises(ValueError, match='contradict'):
        build_model_from_checkpoint(_checkpoint()[1], **override)


def test_incomplete_or_foreign_weights_are_refused():
    _, good = _checkpoint()
    name = 'physics_encoder.thermal_3d.0.conv.weight'
    for change, message in (
            (lambda s: s.pop(name), 'missing from the checkpoint'),
            (lambda s: s.update(extra=torch.zeros(1)), 'not in the model'),
            (lambda s: s.update({name: torch.zeros(8, 1, 5, 5)}), 'shape of')):
        ckpt = {**good, 'model_state': copy.copy(good['model_state'])}
        change(ckpt['model_state'])
        with pytest.raises(RuntimeError, match=message):
            build_model_from_checkpoint(ckpt)


def test_unknown_setting_is_refused():
    with pytest.raises(TypeError, match='temporal'):
        build_model_from_checkpoint(_checkpoint()[1], temporal=True)


@pytest.mark.parametrize('kwargs', [
    {}, {'temporal_pcaf': True}, {'thermal_encoder': 'factored3d'}, {'thermal_encoder': 'features'}])
def test_checkpoint_without_model_config(kwargs):
    """Files written before model_config existed: read the architecture off the weights."""
    model, ckpt = _checkpoint(**kwargs)
    del ckpt['model_config']
    with pytest.warns(UserWarning, match='no model_config'):
        again, config = build_model_from_checkpoint(ckpt, img_size=(32, 48))
    for key, value in kwargs.items():
        assert config[key] == value
    rgb, seq, _ = _inputs()
    with torch.no_grad():
        assert torch.equal(model(rgb, seq), again(rgb, seq))


def test_checkpoint_of_the_old_3d_encoder_is_refused():
    _, ckpt = _checkpoint()
    state = dict(ckpt['model_state'])
    state['physics_encoder.thermal_3d.0.conv.weight'] = torch.zeros(8, 1, 3, 3, 3)
    with pytest.raises(RuntimeError, match='3D convolutions'):
        build_model_from_checkpoint({'model_state': state})


def test_stage2_does_not_start_from_a_partial_encoder():
    _, ckpt = _checkpoint(thermal_encoder='factored3d')
    model = SyntheticModel(**SMALL)
    with pytest.raises(RuntimeError, match='allow-partial-pretrain'):
        _load_pretrained(model, ckpt, _Log(), allow_partial=False)
    log = _Log()
    _load_pretrained(model, ckpt, log, allow_partial=True)
    assert any('WARNING' in line for line in log)
    # A pretraining checkpoint holds the physics encoder only
    state = {k: v for k, v in _checkpoint()[1]['model_state'].items()
             if k.startswith('physics_encoder.')}
    _load_pretrained(model, {'model_state': state}, _Log(), allow_partial=False)


@pytest.mark.parametrize('where', ['args', 'model_config'])       # pretraining tool, trainer
def test_stage2_warns_about_other_thermal_settings(where):
    def warnings_for(**stored):
        _, ckpt = _checkpoint()
        del ckpt['model_config']
        log = _Log()
        _load_pretrained(SyntheticModel(**SMALL, thermal_dt=0.1), {**ckpt, where: stored}, log,
                         allow_partial=False)
        return [line for line in log if 'WARNING' in line]

    assert warnings_for(thermal_dt=0.1, thermal_encoder='per_frame') == warnings_for() == []
    line, = warnings_for(thermal_dt=0.5, thermal_encoder='per_frame')
    assert '--thermal-dt 0.5, this run uses 0.1' in line
    line, = warnings_for(thermal_dt=0.1, thermal_encoder='features')
    assert '--thermal-encoder features, this run uses per_frame' in line


def test_unknown_counts_train_no_count_head():
    model, _ = _checkpoint()
    rgb, seq, times = (x.expand(2, *x.shape[1:]) for x in _inputs())
    label = torch.zeros(2, 32, 48, dtype=torch.long)
    losses = [model(rgb, seq, label=label, count_gt=torch.tensor(c), times=times)[1]
              for c in ([-1.0, -1.0], [50.0, -1.0], [50.0, 50.0])]
    assert losses[0]['count'] == 0 and losses[0]['count_early'] == 0
    # Both samples are the same, so leaving one out does not change the mean
    assert losses[1]['count'].item() == pytest.approx(losses[2]['count'].item(), rel=1e-5) != 0


def test_training_selects_on_val_and_scores_test_once(trained_run, training_dir, tmp_path):
    log_dir, out = trained_run
    assert 'val.txt; test split scored once at the end' in out
    assert re.search(r'\*\*\* New best mIoU=[\d.]+', out)
    assert len(re.findall(r'Test mIoU = ', out)) == 1
    assert 'IoU_fruit=' in out

    # Score best.pth again on both lists: the stored score, which selected the file, must
    # be the validation score, and the logged test score the one on test.txt
    best = log_dir / 'ckpt' / 'best.pth'
    score = {}
    for split in ('val', 'test'):
        report = tmp_path / f'{split}.json'
        run_tool('tools/eval_time_controls.py', '--ckpt', best, '--data-dir', training_dir,
                 '--test-file', training_dir / f'{split}.txt', '--out-json', report)
        score[split] = json.loads(report.read_text())['controls']['identity']['miou']
    assert abs(score['val'] - score['test']) > 0.01       # otherwise this test shows nothing
    assert torch.load(str(best), map_location='cpu')['miou'] == pytest.approx(score['val'], abs=1e-4)
    logged = float(re.search(r'Test mIoU:\s+([\d.]+)', out).group(1))
    assert logged == pytest.approx(score['test'], abs=2e-4)

    for name in ('best.pth', 's1_epoch_001.pth', 's2_epoch_001.pth'):
        ckpt = torch.load(str(log_dir / 'ckpt' / name), map_location='cpu')
        config = build_model_from_checkpoint(ckpt)[1]
        assert config['num_frames'] == 4 and tuple(config['img_size']) == (64, 80)
        assert config['thermal_encoder'] == 'per_frame' and config['backbone_type'] == 'stub'


@pytest.mark.parametrize('trainer, args', [
    (train_synthetic, ('--stage1-epochs', 0, '--stage2-epochs', 2)),
    (train_privacy, ('--stage2_epochs', 2, '--flir-dir', 'DATA'))])
def test_the_test_split_scores_the_selected_checkpoint(monkeypatch, run_main, heat_pulse_dir,
                                                       tmp_path, trainer, args):
    """With one epoch the last model is the best one. Here the first of two epochs is made
    the best, and the model that is scored on the test split must be the one of that epoch."""
    calls = []

    def fake_validate(model, dataset, *_, split_name='Val', return_per_class=False, **__):
        weights = {k: v.clone() for k, v in model.state_dict().items()}
        calls.append((split_name, dataset.file_names, weights))
        miou = 0.9 if len(calls) == 1 else 0.1
        return (miou, [miou, miou]) if return_per_class else miou

    monkeypatch.setattr(trainer, 'validate', fake_validate)
    run_main(trainer, *(heat_pulse_dir if a == 'DATA' else a for a in args), '--backbone', 'stub',
             '--data-dir', heat_pulse_dir, '--val-every', 1, '--ckpt-every', 5, '--batch-size', 2,
             '--img-h', 32, '--img-w', 48, '--num-workers', 0, '--log-dir', tmp_path / 'run')

    names = {s: (heat_pulse_dir / f'{s}.txt').read_text().split() for s in ('val', 'test')}
    assert [(split, files) for split, files, _ in calls] == [
        ('Val', names['val']), ('Val', names['val']), ('Test', names['test'])]
    first, last, scored = (weights for _, _, weights in calls)
    assert any(not torch.equal(first[k], last[k]) for k in first)
    assert all(torch.equal(first[k], scored[k]) for k in first)
    best = torch.load(str(tmp_path / 'run' / 'ckpt' / 'best.pth'), map_location='cpu')
    assert best['miou'] == 0.9


def test_without_val_split_the_trainer_warns(run_main, capsys, heat_pulse_dir, tmp_path):
    data = tmp_path / 'data'
    shutil.copytree(heat_pulse_dir, data)
    (data / 'val.txt').unlink()
    run_main(train_synthetic, '--data-dir', data, '--stage1-epochs', 0, '--stage2-epochs', 0,
             '--num-workers', 0, '--log-dir', tmp_path / 'run')
    assert 'WARNING: no validation split' in capsys.readouterr().out


def test_time_controls_and_inspection(trained_run, heat_pulse_dir, tmp_path):
    ckpt = trained_run[0] / 'ckpt' / 'best.pth'
    run_tool('tools/eval_time_controls.py', '--ckpt', ckpt, '--data-dir', heat_pulse_dir,
             '--out-json', tmp_path / 'c.json')
    controls = json.loads((tmp_path / 'c.json').read_text())['controls']
    assert set(controls) == set(CONTROLS)
    # per_frame encoder: a new frame order changes the logits by rounding only
    for name in ('identity', 'reverse', 'shuffle'):
        assert controls[name]['max_logit_change'] < 1e-3, name
    assert controls['repeat_first']['max_logit_change'] > 1e-3

    out = run_tool('tools/inspect_checkpoint.py', ckpt)
    assert 'model_config:' in out and '4-D: per_frame' in out
    assert re.search(r'Temporal PCAF:\s+absent', out)


# --- files the evaluation tools must refuse -------------------------------------

def test_stage1_checkpoint_is_refused(trained_run, heat_pulse_dir):
    stage1 = trained_run[0] / 'ckpt' / 's1_epoch_001.pth'
    with pytest.raises(ValueError, match=r'Stage 1.*best\.pth or an s2_epoch_'):
        load_model_for_eval(str(stage1), 'cpu')
    _, config = load_model_for_eval(str(stage1), 'cpu', allow_stage1=True)
    assert config['stage'] == 1
    for name, stage in (('best.pth', None), ('s2_epoch_001.pth', 2)):
        assert load_model_for_eval(str(stage1.parent / name), 'cpu')[1]['stage'] == stage
    out = run_tool('tools/eval_cross_material.py', '--ckpt', stage1, '--data-dir', heat_pulse_dir,
                   '--img-h', 64, '--img-w', 80, expect=1)
    assert 'Stage 1 checkpoint' in out and 'RESULT' not in out


def test_physics_map_figure_of_a_stage1_checkpoint_has_no_prediction(tmp_path):
    pytest.importorskip('matplotlib')
    from tools import viz_physics_maps as viz
    _, ckpt = _checkpoint()
    path = str(tmp_path / 's1.pth')
    torch.save({**ckpt, 'stage': 1}, path)
    build = dict(backbone='stub', img_h=32, img_w=48, device='cpu')
    with pytest.raises(ValueError, match='Stage 1'):
        viz.build_model(path, **build)
    model, stage = viz.build_model(path, allow_stage1=True, **build)
    assert stage == 1
    alpha, k, pred = viz.extract_physics_maps(model, *_inputs(), 'cpu', with_pred=False)
    assert alpha.shape == k.shape == (32, 48) and pred is None
    image = _inputs()[1][0].numpy()
    viz.visualize_grid([dict(rgb_raw=image[0], therm_raw=image, alpha=alpha, k_map=k,
                             gt=alpha > 1, pred=pred)], str(tmp_path / 'maps.png'))
    assert (tmp_path / 'maps.png').exists()


@pytest.mark.parametrize('layout', ['key model', 'physics_loss entries', 'bare physics_loss entries'])
def test_checkpoint_of_train_py_is_refused(tmp_path, layout):
    state = dict(_checkpoint()[1]['model_state'])
    if layout != 'key model':
        state['physics_loss.laplacian_kernel'] = torch.zeros(1, 1, 3, 3)
    ckpt = {'key model': {'model': state, 'epoch': 3},
            'physics_loss entries': {'model_state': state}}.get(layout, state)
    torch.save(ckpt, tmp_path / 'epoch-3.pth')
    with pytest.raises(ValueError, match=r'train\.py.*eval\.py'):
        load_model_for_eval(str(tmp_path / 'epoch-3.pth'), 'cpu')


# --- privacy scripts --------------------------------------------------------------

def test_privacy_scripts_rebuild_the_model_of_the_checkpoint(heat_pulse_dir, training_dir, tmp_path):
    """The settings of the checkpoint survive fine-tuning; nothing is left random. best.pth is
    selected on val.txt and scored on test.txt."""
    _, ckpt = _checkpoint(thermal_encoder='features', thermal_dt=0.5)
    torch.save(ckpt, tmp_path / 'fruit.pth')
    size = ('--backbone', 'stub', '--img-h', 32, '--img-w', 48)
    out = train_out = run_tool(
                   'train_privacy.py', '--resume', tmp_path / 'fruit.pth', *size,
                   '--data-dir', training_dir, '--flir-dir', heat_pulse_dir,
                   '--stage2_epochs', 1, '--num-workers', 0, '--log-dir', tmp_path / 'run')
    assert 'All weights loaded' in out and 'Thermal dt:     0.5 s' in out
    best = tmp_path / 'run' / 'ckpt' / 'best.pth'
    _, config = load_model_for_eval(str(best), 'cpu', passes_times=True)
    assert config['thermal_encoder'] == 'features' and config['thermal_dt'] == 0.5
    assert config['physics_hidden_dim'] == 8

    data = ('--fruit-dir', training_dir, '--flir-dir', heat_pulse_dir)
    out = run_tool('evaluate_privacy.py', '--ckpt', best, *size, *data)
    assert 'all weights matched' in out

    # Score best.pth again: evaluate_privacy.py on test.txt, eval_time_controls.py on val.txt
    test_score = json.loads((tmp_path / 'run' / 'privacy_eval_results.json').read_text())['fruit_miou']
    run_tool('tools/eval_time_controls.py', '--ckpt', best, '--data-dir', training_dir,
             '--test-file', training_dir / 'val.txt', '--out-json', tmp_path / 'val.json')
    val_score = json.loads((tmp_path / 'val.json').read_text())['controls']['identity']['miou']
    assert abs(val_score - test_score) > 0.01             # otherwise this shows nothing
    saved = torch.load(str(best), map_location='cpu')
    assert saved['miou'] == pytest.approx(val_score, abs=1e-4)
    assert saved['selection_split'] == 'val'
    assert saved['selection_file'] == str(training_dir / 'val.txt')
    logged = float(re.search(r'Test fruit mIoU:\s+([\d.]+)', train_out).group(1))
    assert logged == pytest.approx(test_score, abs=2e-4)

    # A file without the decoder used to be scored with a random one
    ckpt['model_state'] = {k: v for k, v in ckpt['model_state'].items() if not k.startswith('decoder.')}
    torch.save(ckpt, tmp_path / 'part.pth')
    for args in (('evaluate_privacy.py', '--ckpt', tmp_path / 'part.pth', *data),
                 ('train_privacy.py', '--resume', tmp_path / 'part.pth', '--data-dir', heat_pulse_dir,
                  '--flir-dir', heat_pulse_dir, '--log-dir', tmp_path / 'part')):
        assert 'missing from the checkpoint: decoder.' in run_tool(*args, *size, expect=1)


def _privacy_args(data, log_dir, *extra):
    return ('--backbone', 'stub', '--img-h', 32, '--img-w', 48, '--num-workers', 0, '--data-dir', data,
            '--flir-dir', data, '--stage2_epochs', 1, '--log-dir', log_dir, *extra)


def test_privacy_training_without_val_split_warns(run_main, capsys, heat_pulse_dir, tmp_path):
    data = tmp_path / 'data'
    shutil.copytree(heat_pulse_dir, data)
    (data / 'val.txt').unlink()
    run_main(train_privacy, *_privacy_args(data, tmp_path / 'run'))
    out = capsys.readouterr().out
    assert out.count('WARNING: no validation split') == 1
    assert '*** New best fruit mIoU=' in out and 'Test fruit mIoU' not in out
    for name in ('best.pth', 's2_privacy_epoch_001.pth'):
        ckpt = torch.load(str(tmp_path / 'run' / 'ckpt' / name), map_location='cpu')
        assert ckpt['selection_split'] == 'test' and ckpt['selection_file'] == str(data / 'test.txt')


@pytest.mark.parametrize('split', ['train', 'test'])
def test_privacy_training_refuses_a_val_list_that_overlaps(run_main, heat_pulse_dir, tmp_path, split):
    names = [(heat_pulse_dir / f'{s}.txt').read_text().split()[0] for s in ('val', split)]
    (tmp_path / 'mine.txt').write_text('\n'.join(names) + '\n')
    args = _privacy_args(heat_pulse_dir, tmp_path / 'run', '--val-file', tmp_path / 'mine.txt')
    with pytest.raises(ValueError, match=rf'1 of 2 samples .*{split}\.txt.*pass --val-file'):
        run_main(train_privacy, *args)
    assert not (tmp_path / 'run').exists()
