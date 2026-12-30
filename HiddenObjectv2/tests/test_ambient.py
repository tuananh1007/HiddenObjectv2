"""Estimates of the ambient temperature for the physics loss (estimate_ambient, --ambient)."""

import json

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import run_tool
from dataloader.thermal_sequence_dataset import (
    AMBIENT_ESTIMATES, ThermalSequenceDataset, ThermalSequenceTrainPre, estimate_ambient)
from tools import generate_synthetic_data as generator
from tools import train_synthetic
from tools.train_synthetic import SyntheticModel

T = np.arange(4) * 0.1
SMALL = ('--img-h', 32, '--img-w', 48, '--num-workers', 0, '--backbone', 'stub')


def _cooling(times, ambient=20., start=6., rate=4., objects=0.15, noise=0.0, size=(60, 80)):
    """Background that cools at the given rate, and an object that is hotter and hardly cools."""
    frames = np.empty((len(times), *size))
    frames[:] = (ambient + start * np.exp(-rate * np.asarray(times)))[:, None, None]
    n = int(round(objects * size[1]))
    frames[:, :, :n] = (ambient + 30 * np.exp(-0.5 * np.asarray(times)))[:, None, None]
    frames += np.random.RandomState(0).normal(0, noise, frames.shape)
    return frames.astype(np.float32)


def _p10(frames):
    return float(np.percentile(frames[-1], 10))


def test_percentile_is_that_of_the_last_frame():
    frames = np.random.RandomState(0).rand(4, 20, 30).astype(np.float32)
    assert estimate_ambient(frames, T) == estimate_ambient(frames, T, 'percentile') == _p10(frames)


@pytest.mark.parametrize('times', [T, T[:3], np.arange(8) * 0.5, [0, 0.05, 0.3, 0.35], T + 7],
                         ids=['4 frames', '3 frames', 'long clip', 'uneven', 'late start'])
@pytest.mark.parametrize('rate', [2.5, 4., 6.])
def test_decay_finds_the_temperature_that_the_scene_cools_towards(times, rate):
    frames = _cooling(times, ambient=21.3, rate=rate)
    assert estimate_ambient(frames, times, 'decay') == pytest.approx(21.3, abs=0.01)
    assert _p10(frames) - 21.3 == pytest.approx(6 * np.exp(-rate * times[-1]), abs=0.01)


@pytest.mark.parametrize('objects', [0, 0.5, 0.8])
def test_decay_does_not_depend_on_the_share_of_the_objects(objects):
    frames = _cooling(T, objects=objects, noise=0.05)
    assert estimate_ambient(frames, T, 'decay') == pytest.approx(20, abs=0.12)


@pytest.mark.parametrize('mode, frames, worst', [('heat_pulse', 4, 0.1), ('heat_pulse', 8, 0.1),
                                                 ('low_contrast', 4, 0.15), ('passive', 4, 0.1)])
def test_decay_on_generated_scenes(mode, frames, worst):
    times = np.arange(frames) * generator.frame_interval(mode)
    decay, percentile = [], []
    for seed in range(6):
        scene = generator.generate_scene(H=100, W=120, n_frames=frames, mode=mode,
                                         rng=np.random.default_rng(seed))
        seq, ambient = scene[1], scene[-1]
        decay.append(abs(estimate_ambient(seq, times, 'decay') - ambient))
        percentile.append(abs(estimate_ambient(seq, times) - ambient))
    assert max(decay) < worst
    if (mode, frames) == ('heat_pulse', 4):
        assert min(percentile) > 0.2


def _still(noise):
    return np.repeat(_cooling(T)[:1], 4, axis=0) + np.random.RandomState(1).normal(
        0, noise, (4, 60, 80)).astype(np.float32)


@pytest.mark.parametrize('frames, times', [
    (_cooling(T[:1]), T[:1]), (_cooling(T[:2]), T[:2]), (_still(0), T), (_still(0.05), T),
    (_cooling(T)[::-1], T), (_cooling(T)[[1, 3, 0, 2]], T), (_cooling(T, rate=0.1), T),
    (_cooling(T, start=0.1), T), (_cooling(T, start=-5), T),
    (_cooling([0, 0, 0, 0, .3, .3, .3, .3]), np.arange(8) * 0.1)],
    ids=['1 frame', '2 frames', 'still', 'still with noise', 'reversed', 'shuffled',
         'too slow to tell', 'hardly cooling', 'warming up', 'no exponential'])
def test_decay_falls_back_to_the_percentile(frames, times):
    assert estimate_ambient(frames, times, 'decay') == _p10(frames)


# --- loader ------------------------------------------------------------------------------

def _dataset(root, crop, **kwargs):
    setting = {'rgb_root': root / 'RGB', 'thermal_root': root / 'Thermal', 'gt_root': root / 'Label',
               'train_source': root / 'train.txt', 'eval_source': root / 'test.txt'}
    return ThermalSequenceDataset(setting, 'train', ThermalSequenceTrainPre(*crop), num_frames=4,
                                  **kwargs)


def test_loader_uses_the_estimate_on_the_whole_stored_frames(heat_pulse_dir):
    name = (heat_pulse_dir / 'train.txt').read_text().split()[0]
    frames = np.load(heat_pulse_dir / 'Thermal' / f'{name}.npy')
    times = np.load(heat_pulse_dir / 'Times' / f'{name}.npy')
    for method in AMBIENT_ESTIMATES:
        sample = _dataset(heat_pulse_dir, (32, 48), ambient=method)[0]
        assert sample['T_amb'].item() == pytest.approx(estimate_ambient(frames, times, method), abs=1e-5)
    assert _dataset(heat_pulse_dir, (32, 48))[0]['T_amb'].item() == pytest.approx(_p10(frames), abs=1e-5)


def test_the_estimate_uses_the_frames_that_are_returned(heat_pulse_dir):
    """A frame that is repeated shows no decay."""
    dataset = _dataset(heat_pulse_dir, (32, 48), ambient='decay', time_mode='repeat_first')
    frames = np.load(heat_pulse_dir / 'Thermal' / f'{dataset.file_names[0]}.npy')
    assert dataset[0]['T_amb'].item() == pytest.approx(np.percentile(frames[0], 10), abs=1e-5)


def test_unknown_estimates_are_refused(heat_pulse_dir):
    with pytest.raises(ValueError, match='ambient must be one of'):
        _dataset(heat_pulse_dir, (32, 48), ambient='mean')


# --- training ----------------------------------------------------------------------------

@pytest.mark.parametrize('options, method', [
    ((), 'percentile'), (('--ambient', 'decay'), 'decay'), (('--border-aware-pde',), 'decay'),
    (('--border-aware-pde', '--ambient', 'percentile'), 'percentile')])
def test_training_uses_and_records_the_estimate(monkeypatch, run_main, capsys, heat_pulse_dir,
                                                tmp_path, options, method):
    seen = []

    def stage1(model, loader, optimizer, *args, **kwargs):
        seen.extend((name, value.item()) for batch in loader
                    for name, value in zip(batch['fn'], batch['T_amb']))
        optimizer.step()                                     # without gradients: no change
        return 0.0

    monkeypatch.setattr(train_synthetic, 'train_stage1', stage1)
    run_main(train_synthetic, '--data-dir', heat_pulse_dir, *SMALL, '--stage1-epochs', 1,
             '--stage1-only', '--log-dir', tmp_path, *options)
    assert seen
    for name, value in seen:
        frames, times = (np.load(heat_pulse_dir / sub / f'{name}.npy') for sub in ('Thermal', 'Times'))
        assert value == pytest.approx(estimate_ambient(frames, times, method), abs=1e-5)
    assert f'{AMBIENT_ESTIMATES[method]} (--ambient {method})' in capsys.readouterr().out
    ckpt = torch.load(str(tmp_path / 'ckpt' / 's1_epoch_001.pth'), map_location='cpu')
    assert ckpt['ambient'] == method


@pytest.mark.parametrize('recorded, given, warned', [
    ('decay', 'decay', False), ('percentile', 'percentile', False), (None, 'percentile', False),
    (None, 'decay', True), ('percentile', 'decay', True), ('decay', 'percentile', True)])
def test_stage2_warns_of_another_estimate(monkeypatch, run_main, capsys, heat_pulse_dir, tmp_path,
                                          recorded, given, warned):
    monkeypatch.setattr(train_synthetic, 'train_stage2', lambda *a, **kw: (0., 0., 0., 0., 0.))
    torch.manual_seed(0)
    model = SyntheticModel(img_size=(32, 48))
    torch.save({'model_state': model.state_dict(), 'model_config': model.model_config,
                **({} if recorded is None else {'ambient': recorded})}, tmp_path / 's1.pth')
    try:
        run_main(train_synthetic, '--data-dir', heat_pulse_dir, *SMALL, '--stage2-only',
                 tmp_path / 's1.pth', '--stage2-epochs', 0, '--log-dir', tmp_path / 'run',
                 '--ambient', given)
    except SystemExit:
        pass
    out = capsys.readouterr().out
    assert 'Weights loaded.' in out
    assert ('took the ambient temperature as' in out) == warned


def test_stage2_names_the_estimate_of_the_pretraining_tool(run_main, capsys, heat_pulse_dir, tmp_path):
    torch.manual_seed(0)
    state = SyntheticModel(img_size=(32, 48)).state_dict()
    encoder = {k.split('.', 1)[1]: v for k, v in state.items() if k.startswith('physics_encoder.')}
    torch.save({'encoder_state_dict': encoder,
                'model_state': {f'physics_encoder.{k}': v for k, v in encoder.items()}}, tmp_path / 'p.pth')
    run_main(train_synthetic, '--data-dir', heat_pulse_dir, *SMALL, '--stage2-only',
             tmp_path / 'p.pth', '--stage2-epochs', 0, '--log-dir', tmp_path / 'run')
    assert ('took the ambient temperature as the 5th percentile of the first frame, that of this run '
            'takes it as the 10th percentile of the last frame' in capsys.readouterr().out)


# --- comparison with the truth -------------------------------------------------------------

def test_the_comparison_uses_the_estimate_of_the_checkpoint(heat_pulse_dir, tmp_path):
    torch.manual_seed(0)
    model = SyntheticModel(img_size=(100, 120))
    reports = {}
    for method in (None, 'percentile', 'decay'):
        ckpt, out = tmp_path / f'{method}.pth', tmp_path / f'{method}.json'
        torch.save({'model_state': model.state_dict(),
                    'model_config': {**model.model_config, 'num_frames': 4},
                    **({} if method is None else {'ambient': method})}, ckpt)
        shown = run_tool('tools/eval_physics_maps.py', '--ckpt', ckpt, '--data-dir', heat_pulse_dir,
                         '--scales', 1, '--no-loss-optimum', '--out-json', out)
        assert f'in the fit: {AMBIENT_ESTIMATES[method or "percentile"]}.' in shown
        reports[method] = json.loads(out.read_text())
        assert reports[method]['ambient'] == (method or 'percentile')
    k = {m: r['scales'][0]['fit']['k']['background']['median_ratio'] for m, r in reports.items()}
    assert k[None] == k['percentile'] > 1.1 and 0.9 < k['decay'] < 1.1
