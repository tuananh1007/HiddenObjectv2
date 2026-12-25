"""Frame times in the evaluation tools, and the aggregation of training logs."""

import importlib
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from conftest import ROOT
from tools import aggregate_ijcv_results, train_synthetic

DT = 0.5


@pytest.fixture(scope='module')
def features_checkpoint(tmp_path_factory):
    """Untrained model whose encoder needs the frame times; trained "at" DT seconds."""
    torch.manual_seed(0)
    model = train_synthetic.SyntheticModel(
        physics_hidden_dim=8, physics_out_dim=16, num_temporal_frames=4, img_size=(120, 160),
        thermal_encoder='features', thermal_dt=DT)
    path = tmp_path_factory.mktemp('ckpt') / 'features.pth'
    torch.save({'model_state': model.state_dict(), 'model_config': model.model_config}, path)
    return path


@pytest.mark.parametrize('tool, args', [
    ('eval_adversarial', ['--epsilons', '0.01', '--pgd-steps', '1']), ('eval_cross_material', []),
    ('eval_cross_mode', []), ('eval_cross_species', []), ('eval_flir_detailed', ['--out-json', 'OUT']),
    ('eval_occlusion_analysis', ['--out-json', 'OUT']), ('eval_snr_boundary', []),
    ('eval_tta', ['--tta']), ('eval_time_controls', [])])
@pytest.mark.parametrize('with_file', [True, False])
def test_tools_pass_the_frame_times(monkeypatch, tmp_path, heat_pulse_dir, features_checkpoint,
                                    tool, args, with_file):
    """The model gets the times in Times/, or else frames at the checkpoint's thermal_dt."""
    data = tmp_path / 'data'
    shutil.copytree(heat_pulse_dir, data)
    expected = np.arange(4, dtype=np.float32) * DT
    for path in (data / 'Times').glob('*.npy'):
        if with_file:
            expected = np.array([0, 1, 3, 7], dtype=np.float32)
            np.save(path, expected)
        else:
            path.unlink()

    seen, forward = [], train_synthetic.SyntheticModel.forward

    def spy(self, *a, times=None, **kw):
        seen.append(times)
        return forward(self, *a, times=times, **kw)

    monkeypatch.setattr(train_synthetic.SyntheticModel, 'forward', spy)
    monkeypatch.setattr(sys, 'argv', [
        tool, '--checkpoint' if tool == 'eval_tta' else '--ckpt', str(features_checkpoint),
        '--data-dir', str(data), '--backbone', 'stub', '--img-h', '120', '--img-w', '160',
        '--num-frames', '4', *(str(tmp_path / 'o.json') if a == 'OUT' else a for a in args)])
    importlib.import_module(f'tools.{tool}').main()
    assert len(seen) >= 2
    for times in seen:
        assert times is not None, 'the model was called without times'
        np.testing.assert_allclose(times.numpy(), expected[None])


# --- aggregation --------------------------------------------------------------------

BEST = ('      *** New best mIoU=0.6000  saved\n      Val  mIoU = 0.5500  (IoU_bg=0.9)\n'
        '  Best mIoU:     0.6000  @ global epoch 3  (IoU_fruit=0.3000, {} split)\n')
TEST = '      Test mIoU = 0.5012  (IoU_bg=0.9)\n' + BEST + '  Test mIoU:     0.5012  (IoU_fruit=0.1)\n'


def _logs(root, *texts):
    for i, text in enumerate(texts):
        folder = root / 'logs' / f'run_seed{i}'
        folder.mkdir(parents=True)
        (folder / 'train.log').write_text(text)


def test_aggregation_prefers_the_final_test_score(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(aggregate_ijcv_results, '_ROOT', str(tmp_path))
    _logs(tmp_path, BEST.format('test'), TEST.format('validation'),
          'Best mIoU: 61.5 %\n')                          # older log, in percent
    group = aggregate_ijcv_results.collect_multiseed('run_seed*', 'x')
    assert group['values'] == pytest.approx([60.0, 50.12, 61.5])
    assert group['sources'] == ['best', 'test', 'best']
    aggregate_ijcv_results.warn_if_mixed('x', group['sources'])
    assert 'WARNING: x mixes final test scores (1 runs)' in capsys.readouterr().out
    aggregate_ijcv_results.warn_if_mixed('x', ['test', 'test'])
    assert capsys.readouterr().out == ''


def test_aggregation_report_marks_the_scores(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(aggregate_ijcv_results, '_ROOT', str(tmp_path))
    monkeypatch.setattr(sys, 'argv', ['aggregate'])
    _logs(tmp_path, BEST.format('test'), TEST.format('validation'))
    for i in range(2):
        (tmp_path / 'logs' / f'run_seed{i}').rename(
            tmp_path / 'logs' / f'multiseed_flir_person_seed{i}')
    aggregate_ijcv_results.main()
    out = capsys.readouterr().out
    assert 'score: best, test' in out and 'WARNING: Person mixes' in out


SELECTION = '  Selection:    best.pth by mIoU on /d/val.txt; test split scored once at the end\n'


def test_aggregation_marks_validation_scores(monkeypatch, tmp_path, capsys):
    """Runs with a validation split whose log has no final test score."""
    monkeypatch.setattr(aggregate_ijcv_results, '_ROOT', str(tmp_path))
    _logs(tmp_path, SELECTION + '      *** New best mIoU=0.6000  saved\n',       # stopped early
          BEST.format('validation'), BEST.format('test'),
          SELECTION + TEST.format('validation'))
    group = aggregate_ijcv_results.collect_multiseed('run_seed*', 'x')
    assert group['sources'] == ['val', 'val', 'best', 'test']
    assert group['values'] == pytest.approx([60.0, 60.0, 60.0, 50.12])

    def warning(*sources):
        aggregate_ijcv_results.warn_if_mixed('x', list(sources))
        return capsys.readouterr().out
    assert warning('val', 'val') == ''
    out = warning('val', 'best')
    assert 'validation scores' in out and 'test scores (' not in out
    out = warning(*group['sources'])
    assert 'final test scores (1 runs)' in out
    assert 'validation scores of runs without a test score (2 runs)' in out
    assert 'selected on the test split (1 runs)' in out


# --- summaries of the experiment scripts ----------------------------------------------

@pytest.mark.parametrize('text, score, label', [
    (TEST.format('validation'), '0.5012 test', 'test score'),
    (BEST.format('test'), '0.6000 selection', 'split that selected the checkpoint'),
    ('nothing yet\n', '? -', 'no score'), (None, '? -', 'no score')])
def test_script_summaries_name_the_score(tmp_path, text, score, label):
    log = tmp_path / 'train.log'
    if text is not None:
        log.write_text(text)
    code = (f'set -euo pipefail; source "{ROOT}/scripts/_common.sh"; read -r S K <<< "$(read_score "{log}")"; '
            'echo "$S $K$(score_label "$K")"')
    out = subprocess.run(['bash', '-c', code], stdout=subprocess.PIPE, check=True, encoding='utf-8').stdout
    assert out.startswith(score + ' ') and label in out
