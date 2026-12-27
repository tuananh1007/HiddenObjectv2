"""How the evaluation tools choose, score and label, and the inputs of exported models."""

import inspect
import os
import shutil
import subprocess
import sys
import types
import warnings

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import ROOT, run_tool
from tools import (aggregate_ijcv_results, eval_physics_maps, eval_tta, export_edge,
                   train_synthetic)

SIZE = ['--img-h', '64', '--img-w', '80']


def make_checkpoint(path, encoder='per_frame', **settings):
    torch.manual_seed(0)
    settings = {'num_temporal_frames': 4, 'img_size': (64, 80), 'thermal_dt': 0.5, **settings}
    model = train_synthetic.SyntheticModel(physics_hidden_dim=8, physics_out_dim=16,
                                           thermal_encoder=encoder, **settings)
    torch.save({'model_state': model.state_dict(), 'model_config': model.model_config}, path)
    return path


# --- eval_tta.py ----------------------------------------------------------------------

@pytest.fixture
def tta(monkeypatch, tmp_path, heat_pulse_dir, capsys):
    """Runs eval_tta.main() on a copy of the data with scores set per split and setting;
    returns (output, calls)."""
    data = tmp_path / 'data'
    shutil.copytree(heat_pulse_dir, data)
    ckpt = make_checkpoint(tmp_path / 'm.pth')
    calls = []

    def evaluate(model, dataset, device, tta=False, tta_scales=None):
        split = dataset.file_names[0].split('_')[0]
        calls.append((split, tta, tuple(tta_scales)))
        if split == 'val':                                 # best and tied: flip, 0.9-1.1
            return 0.7 if tta and 0.75 not in tta_scales else 0.5
        return 0.6 if 0.75 in tta_scales else 0.4          # the test split prefers others

    monkeypatch.setattr(eval_tta, 'evaluate', evaluate)

    def run(*args):
        calls.clear()
        capsys.readouterr()
        monkeypatch.setattr(sys, 'argv', ['eval_tta', '--checkpoint', str(ckpt), '--data-dir',
                                          str(data), *SIZE, *map(str, args)])
        eval_tta.main()
        return capsys.readouterr().out, list(calls)
    run.data = data
    return run


def test_sweep_chooses_on_the_validation_list(tta):
    out, calls = tta('--sweep')
    assert [c[0] for c in calls] == ['val'] * 5 + ['test']
    assert calls[-1] == ('test', True, (1.0,))             # the first of the two best
    assert 'Chosen on the validation split: Flip only  (validation mIoU = 70.00%)' in out
    assert 'Test mIoU with this setting = 40.00%' in out and 'WARNING' not in out


@pytest.mark.parametrize('remove', [True, False])
def test_sweep_without_validation_list(tta, remove):
    if remove:
        (tta.data / 'val.txt').unlink()
        out, calls = tta('--sweep')
    else:
        out, calls = tta('--sweep', '--val-file', 'none')
    assert [c[0] for c in calls] == ['test'] * 5
    assert out.splitlines()[-1].startswith('WARNING: this table is computed on the test split')
    assert 'Chosen' not in out


def test_single_setting_is_scored_on_the_test_split(tta):
    out, calls = tta('--tta')
    assert calls == [('test', True, (1.0,))] and 'mIoU = 40.00%' in out and 'WARNING' not in out


def test_unusable_validation_lists_are_refused(tta, tmp_path, capsys):
    names = (tta.data / 'test.txt').read_text().split()
    shared = tmp_path / 'shared.txt'
    shared.write_text(names[0] + '\n')
    with pytest.raises(SystemExit) as err:
        tta('--sweep', '--val-file', shared)
    assert names[0] in str(err.value) and '--val-file none' in str(err.value)
    shared.write_text('')
    with pytest.raises(SystemExit) as err:
        tta('--sweep', '--val-file', shared)
    assert 'is empty' in str(err.value)
    for args, message in ((['--sweep', '--val-file', tmp_path / 'x.txt'], 'does not exist'),
                          (['--val-file', shared], 'only used with --sweep')):
        with pytest.raises(SystemExit):
            tta(*args)
        assert message in capsys.readouterr().err


# --- export_edge.py -------------------------------------------------------------------

def _export(tmp_path, monkeypatch, encoder, *args):
    """Runs export_edge.main() and returns the examples it would trace with."""
    seen = {}
    monkeypatch.setattr(export_edge, 'quantize_dynamic_int8', lambda model: model)

    def onnx(model, rgb, therm, path, opset=17, times_example=None):
        seen['onnx'] = times_example
        open(path, 'w').close()
        return 0.0

    def torchscript(model, rgb, therm, path, times_example=None):
        seen['ts'] = times_example
        return None, 'not run'
    monkeypatch.setattr(export_edge, 'export_onnx', onnx)
    monkeypatch.setattr(export_edge, 'export_torchscript', torchscript)
    ckpt = make_checkpoint(tmp_path / f'{encoder}.pth', encoder)
    monkeypatch.setattr(sys, 'argv', [
        'export_edge', '--checkpoint', str(ckpt), '--out-dir', str(tmp_path / 'out'), *SIZE,
        '--batch-size', '2', '--skip-accuracy', '--skip-benchmark', '--device', 'cpu', *args])
    export_edge.main()
    return seen, (tmp_path / 'out' / 'export_report.txt').read_text(encoding='utf-8')


def test_only_features_models_get_a_times_input(tmp_path, monkeypatch, capsys):
    seen, report = _export(tmp_path, monkeypatch, 'features')
    for times in seen.values():
        np.testing.assert_allclose(times.numpy(), [[0, .5, 1, 1.5]] * 2)
    assert 'File inputs:  rgb, thermal, times\n' in report
    capsys.readouterr()

    seen, report = _export(tmp_path, monkeypatch, 'features', '--fixed-times')
    assert seen == {'onnx': None, 'ts': None}
    assert 'rgb, thermal (frames 0.5 s apart)' in report
    assert 'right only for frames 0.5 s apart' in capsys.readouterr().out

    for encoder in ('per_frame', 'factored3d'):
        seen, report = _export(tmp_path, monkeypatch, encoder)
        assert seen == {'onnx': None, 'ts': None} and 'File inputs' not in report


SPACINGS = ([[0, .5, 1, 1.5]], [[0, .1, .4, 3.]])


def _inputs(encoder, tmp_path):
    from tools.inspect_checkpoint import load_model_for_eval
    ckpt = make_checkpoint(tmp_path / f'{encoder}.pth', encoder)
    model = export_edge.FullModel(load_model_for_eval(ckpt, 'cpu', passes_times=True)[0]).eval()
    rng = torch.Generator().manual_seed(3)
    rgb = torch.randn(1, 3, 64, 80, generator=rng)
    decay = torch.linspace(1, 0.2, 4).view(1, 4, 1, 1)
    therm = 20 + 15 * torch.rand(1, 1, 64, 80, generator=rng) * decay
    return model, rgb, therm


def _check_export(run, model, rgb, therm):
    """run(rgb, therm, times) equals the model for both spacings, and the spacings differ."""
    outputs = []
    for times in map(torch.tensor, SPACINGS):
        with torch.no_grad():
            expected = model(rgb, therm, times=times)
        outputs.append(run(rgb, therm, times))
        torch.testing.assert_close(outputs[-1], expected, rtol=1e-3, atol=1e-3)
    assert (outputs[0] - outputs[1]).abs().max() > 0.05


@pytest.mark.skipif(not hasattr(torch.jit, 'trace'), reason='this PyTorch has no torch.jit.trace')
@pytest.mark.filterwarnings('ignore::torch.jit.TracerWarning')
def test_torchscript_export_follows_the_times(tmp_path):
    model, rgb, therm = _inputs('features', tmp_path)
    path = str(tmp_path / 'm.pt')
    size, error = export_edge.export_torchscript(model, rgb, therm, path,
                                                 times_example=torch.tensor(SPACINGS[0]))
    assert error is None and size > 0
    _check_export(torch.jit.load(path), model, rgb, therm)


def _tracing_exporter():
    """Whether torch.onnx.export traces the model by default, as in the pinned PyTorch."""
    dynamo = inspect.signature(torch.onnx.export).parameters.get('dynamo')
    return dynamo is None or not dynamo.default


@pytest.mark.skipif(not _tracing_exporter(), reason='torch.onnx.export does not trace here')
@pytest.mark.filterwarnings('ignore')
def test_onnx_export_follows_the_times(tmp_path):
    pytest.importorskip('onnx')
    ort = pytest.importorskip('onnxruntime')
    model, rgb, therm = _inputs('features', tmp_path)
    path = str(tmp_path / 'm.onnx')
    with export_edge._PCAFAttentionONNXPatch():
        export_edge.export_onnx(model, rgb, therm, path, times_example=torch.tensor(SPACINGS[0]))
    session = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    assert [i.name for i in session.get_inputs()] == ['rgb', 'thermal', 'times']

    def run(*inputs):
        return torch.from_numpy(session.run(
            None, dict(zip(('rgb', 'thermal', 'times'), (x.numpy() for x in inputs))))[0])
    _check_export(run, model, rgb, therm)


# --- eval.py --------------------------------------------------------------------------

@pytest.fixture
def run_eval(monkeypatch, tmp_path):
    """Runs eval.main() with fixed predictions; returns (results, log lines)."""
    import eval as module

    class Model(torch.nn.Module):
        def __init__(self, preds):
            super().__init__()
            self.preds, self.decoder = list(preds), torch.nn.Identity()

        def forward(self, rgb, thermal):
            pred = torch.from_numpy(self.preds.pop(0))
            seg = torch.nn.functional.one_hot(pred, 2).permute(2, 0, 1)[None].float()
            return self.decoder((seg, torch.tensor([1.0])))[0]

    def run(labels, preds):
        samples = [{'data': torch.zeros(3, 24, 32), 'thermal_seq': torch.zeros(4, 24, 32),
                    'label': torch.from_numpy(y), 'count_gt': torch.tensor(1.), 'fn': f's{i}'}
                   for i, y in enumerate(labels)]
        lines = []
        torch.save({'model': {}}, tmp_path / 'c.pth')
        monkeypatch.setattr(module, 'HiddenObjectsTask2', lambda **kw: Model(preds))
        monkeypatch.setattr(module, 'load_weights', lambda *a, **kw: None)
        monkeypatch.setattr(module, 'get_val_loader', lambda *a, **kw: (None, samples))
        monkeypatch.setattr(module, 'logger', types.SimpleNamespace(
            info=lines.append, warning=lines.append, error=lines.append))
        monkeypatch.setattr(sys, 'argv', ['eval', '--checkpoint', str(tmp_path / 'c.pth')])
        return module.main(), lines
    return run


def test_f_measure_leaves_out_images_without_objects(run_eval):
    fruit = np.zeros((24, 32), np.int64)
    fruit[8:18, 6:22] = 1
    empty, hidden = np.zeros_like(fruit), np.where(fruit == 1, 255, 0)
    pred = np.roll(fruit, 3, axis=1)

    alone, lines = run_eval([fruit], [pred])
    assert 0 < alone['F_beta_w'] < 1 and not any('left out' in s for s in lines)
    # false detections in images without an object: no score of 1 for F any more
    mixed, lines = run_eval([fruit, empty, hidden], [pred, pred, pred])
    assert mixed['F_beta_w'] == alone['F_beta_w']
    assert any('mean over 1 images; 2 without an object left out' in s for s in lines)
    assert mixed['S_alpha'] != alone['S_alpha']               # the others still count them
    none, _ = run_eval([empty], [pred])
    assert np.isnan(none['F_beta_w'])


# --- figures --------------------------------------------------------------------------

def test_qualitative_overlays_ignore_255():
    from tools.generate_qualitative_figures import overlay_mask
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (24, 32, 3), dtype=np.uint8)
    label = (rng.random((24, 32)) < 0.3).astype(np.int64)
    red = [1.0, 0.2, 0.2]
    plain = overlay_mask(rgb, label, red, label)
    np.testing.assert_array_equal(plain[label == 0], rgb[label == 0])

    ignored = label.copy()
    ignored[:, :10] = 255
    for mask in (ignored, np.ones_like(label), np.zeros_like(label)):     # label, predictions
        out = overlay_mask(rgb, mask, red, ignored)
        np.testing.assert_array_equal(
            out[:, :10], np.clip(rgb[:, :10].astype(np.float32) * 0.3 + 128 * 0.7, 0, 255).astype(np.uint8))
    np.testing.assert_array_equal(overlay_mask(rgb, ignored, red, ignored)[:, 10:], plain[:, 10:])


def test_sample_figure_names_the_fruit_iou(monkeypatch, tmp_path):
    monkeypatch.setattr(os, 'makedirs', lambda *a, **kw: None)      # the tool makes its folder on import
    from tools import generate_sample_viz as tool
    figures = []
    monkeypatch.setattr(tool.plt, 'close', figures.append)          # keep the figure to look at
    label = np.zeros((24, 32), np.uint8)
    label[8:18, 6:22] = 1
    pred = label.copy()
    pred[8:13] = 0
    tool.make_figure([{'rgb_raw': np.zeros((24, 32, 3), np.uint8), 'lbl': label, 'pred': pred,
                       'therm_raw': np.random.rand(4, 24, 32), 'name': 'a'}], 't', tmp_path / 'f.png')
    first, *others = figures[0].axes
    assert first.yaxis.label.get_text() == 'a\nIoU (fruit)=50.0%'
    # The label is drawn: the axis of the first panel is on, those of the other panels are off
    assert first.axison and first.yaxis.label.get_visible()
    assert not any(ax.axison for ax in others)
    import matplotlib.pyplot
    matplotlib.pyplot.close(figures[0])


# --- checkpoint settings and options ----------------------------------------------------

def test_difficulty_split_uses_the_stored_settings(tmp_path, capsys):
    from tools.eval_difficulty_split import load_model
    path = make_checkpoint(tmp_path / 'a.pth', num_temporal_frames=6)
    with warnings.catch_warnings():
        warnings.simplefilter('error')                      # no setting is overridden
        model, size, frames = load_model(path, 'cpu')
    assert model.model_config['backbone_type'] == 'stub' and size == (64, 80) and frames == 6

    with pytest.warns(UserWarning, match='img_size'):
        assert load_model(path, 'cpu', img_h=32)[1:] == ((32, 80), 6)
    with pytest.raises(ValueError, match='backbone_type'):
        load_model(path, 'cpu', backbone='vmamba_tiny')

    # Without stored settings: the values the tool always used, and the stub if it is one
    ckpt = torch.load(path)
    del ckpt['model_config']
    torch.save(ckpt, path)
    model, size, frames = load_model(path, 'cpu')
    assert model.model_config['backbone_type'] == 'stub' and size == (373, 548) and frames == 4


def test_difficulty_split_runs_on_a_stub_checkpoint(tmp_path, heat_pulse_dir):
    data = tmp_path / 'data'
    shutil.copytree(heat_pulse_dir, data)
    out = run_tool('tools/eval_difficulty_split.py', '--data-dir', data, '--checkpoint',
                   make_checkpoint(tmp_path / 'a.pth'), '--test-file', data / 'train.txt')
    assert 'backbone stub' in out and 'Model predictions: 4 images' in out and 'Done.' in out


def test_evaluate_privacy_refuses_unknown_backbones():
    out = run_tool('evaluate_privacy.py', '--ckpt', 'x.pth', '--backbone', 'vmamba_base', expect=2)
    assert "invalid choice: 'vmamba_base'" in out and 'vmamba_small' in out


# --- summaries --------------------------------------------------------------------------

BEST = '      *** New best mIoU={0}  saved\n'
DONE = '  Training complete\n  Best mIoU:     {0}  @ global epoch 3  (IoU_fruit=0.3, {1} split)\n'
SELECTION = '  Selection:    best.pth by mIoU on /d/val.txt; test split scored once at the end\n'
FINISHED = BEST + DONE.replace('{1}', 'test')
WITH_VAL = SELECTION + BEST + DONE.replace('{1}', 'validation') + '  Test mIoU:     {1}  (IoU_fruit=0.1)\n'
STOPPED = SELECTION + BEST

FAKE_PYTHON = '''#!{python}
import os, sys
args = sys.argv[1:]
with open('commands.txt', 'a') as f:
    f.write(' '.join(args) + chr(10))
if args[0] == 'tools/eval_physics_maps.py':
    run = args[args.index('--ckpt') + 1].split('/')[1]
    text = open('logtext/' + run + '.maps').read()
    print(text)
    sys.exit(0 if 'ALPHA' in text else 1)
folder = args[args.index('--log-dir') + 1]
os.makedirs(folder)
text = open('logtext/' + os.path.basename(folder)).read()
open(folder + '/train.log', 'w').write(text)
'''


def _run_script(root, script, logs, *args, expect=0):
    """Runs a script in a copy of scripts/ with a stand-in for python, which writes logs[name]
    as the train.log of the run whose log folder is called name, and prints logs[name.maps] as
    the output of tools/eval_physics_maps.py; returns all the script printed and the commands
    it ran."""
    shutil.copytree(os.path.join(ROOT, 'scripts'), root / 'scripts')
    (root / 'logtext').mkdir()
    for name, text in logs.items():
        (root / 'logtext' / name).write_text(text)
    python = root / 'fake_python'
    python.write_text(FAKE_PYTHON.format(python=sys.executable))
    python.chmod(0o755)
    env = dict(os.environ, PYTHON=str(python), GPU_A='0', GPU_B='0', SKIP_PREFLIGHT='1')
    out = subprocess.run(['bash', str(root / 'scripts' / script), *args], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8', timeout=60)
    assert out.returncode == expect, out.stdout
    return out.stdout, (root / 'commands.txt').read_text()


def _phase3(root, logs):
    """The rows of the script's table and the commands it ran."""
    text, commands = _run_script(root, 'run_phase3_pretrain_ablation.sh',
                                 {f'hiddenfruit_real_{name}': log for name, log in logs.items()})
    rows = {line.split('|')[0].strip(): line.split('|')[1:] for line in text.splitlines() if '|' in line}
    return {k: [c.strip() for c in v] for k, v in rows.items()}, commands


def test_phase3_summary_has_a_mean(tmp_path):
    rows, commands = _phase3(tmp_path, {
        'nopretrain_seed42': FINISHED.format('0.6000'), 'nopretrain_seed43': FINISHED.format('0.7001'),
        'nopretrain_seed44': BEST.format('0.9000'),                       # stopped early
        'flirpretrain_seed42': WITH_VAL.format('0.9000', '0.5000'),
        'flirpretrain_seed43': WITH_VAL.format('0.9000', '0.5200'),
        'flirpretrain_seed44': WITH_VAL.format('0.9000', '0.5400')})
    assert rows['nopretrain'] == ['0.6000 (selection)', '0.7001 (selection)',
                                  '0.9000 (selection, unfinished)', '0.6501 (selection, n=2)']
    assert rows['flirpretrain'][-1] == '0.5200 (test, n=3)'
    assert len(commands.splitlines()) == 6


def test_phase3_summary_does_not_mix_kinds(tmp_path):
    logs = {f'{v}_seed{s}': 'nothing\n' for v in ('nopretrain', 'flirpretrain') for s in (42, 43, 44)}
    logs['nopretrain_seed42'] = FINISHED.format('0.6000')
    logs['nopretrain_seed43'] = WITH_VAL.format('0.9000', '0.5000')
    rows, _ = _phase3(tmp_path, logs)
    assert rows['nopretrain'] == ['0.6000 (selection)', '0.5000 (test)', '? (no score)',
                                  'none (scores of both kinds)']
    assert rows['flirpretrain'][-1] == 'none (no finished run)'


def _scale_aware(root, logs, *args, expect=0):
    """The rows of the tables of scripts/run_scale_aware_pde.sh by dataset, the commands it
    ran and all it printed. logs: '<dataset>_<variant>_seed<seed>' -> text of the train.log."""
    text, commands = _run_script(root, 'run_scale_aware_pde.sh', {
        '{0}_pde_{1}'.format(*name.split('_', 1)): log for name, log in logs.items()}, *args,
        expect=expect)
    tables, dataset = {}, None
    for line in text.split('Summary:')[1].splitlines():
        if line.endswith(', mIoU:'):
            dataset = line.split(',')[0]
        elif '|' in line and dataset:
            cells = [c.strip() for c in line.split('|')]
            tables.setdefault(dataset, {})[cells[0]] = cells[1:]
    return tables, commands, text


# The runs of scripts/run_all_full_res.sh that the comparison repeats
HEATPULSE_RUN = ('tools/train_synthetic.py --data-dir datasets/HiddenFruits_HeatPulse --backbone stub '
                 '--stage1-epochs 20 --stage2-epochs 30 --batch-size 8 --img-h 120 --img-w 160 '
                 '--num-workers 4 --val-every 5').split()
KFUJI_RUN = ('tools/train_synthetic.py --data-dir datasets/KFuji_HiddenFruits_Ellipse --backbone vmamba_tiny '
             '--stage2-only logs/physics_pretrain_combined/physics_encoder.pth --stage2-epochs 30 '
             '--batch-size 4 --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 --val-every 5').split()


def test_scale_aware_script_compares_the_two_variants(tmp_path):
    logs = {f'heatpulse_{v}_seed{s}': FINISHED.format('0.9900')
            for v in ('default', 'scaleaware') for s in (42, 43, 44)}
    logs.update({
        'kfuji_default_seed42': WITH_VAL.format('0.9000', '0.6000'),
        'kfuji_default_seed43': WITH_VAL.format('0.9000', '0.6100'),
        'kfuji_default_seed44': WITH_VAL.format('0.9000', '0.6200'),
        'kfuji_scaleaware_seed42': WITH_VAL.format('0.9000', '0.6300'),
        'kfuji_scaleaware_seed43': WITH_VAL.format('0.9000', '0.6000'),
        'kfuji_scaleaware_seed44': STOPPED.format('0.9500')})             # stopped early
    tables, commands, _ = _scale_aware(tmp_path, logs)
    kfuji = tables['kfuji']
    assert kfuji['default'] == ['0.6000 (test)', '0.6100 (test)', '0.6200 (test)',
                                '0.6100 (test, n=3)', '0.0200']
    assert kfuji['scaleaware'] == ['0.6300 (test)', '0.6000 (test)', '0.9500 (selection, unfinished)',
                                   '0.6150 (test, n=2)', '0.0300']
    # The differences use only the seeds that finished in both variants
    assert kfuji['scaleaware - default'] == ['+0.0300', '-0.0100', '-', '+0.0100 (test, n=2 seeds in both)', '-']
    assert tables['heatpulse']['scaleaware - default'][:4] == [
        '+0.0000', '+0.0000', '+0.0000', '+0.0000 (selection, n=3 seeds in both)']

    # Each seed is trained twice per dataset: the released command, with and without the option
    runs = [line.split() for line in commands.splitlines()]
    assert len(runs) == 12
    for name, released, block in (('heatpulse', HEATPULSE_RUN, runs[:6]), ('kfuji', KFUJI_RUN, runs[6:])):
        for seed, plain, aware in zip((42, 43, 44), block[0::2], block[1::2]):
            assert plain == released + ['--seed', str(seed), '--log-dir', f'logs/{name}_pde_default_seed{seed}']
            assert aware == released + ['--scale-aware-pde', '--seed', str(seed),
                                        '--log-dir', f'logs/{name}_pde_scaleaware_seed{seed}']


def test_scale_aware_script_runs_one_dataset(tmp_path):
    logs = {f'heatpulse_{v}_seed{s}': 'nothing\n' for v in ('default', 'scaleaware') for s in (42, 43, 44)}
    logs['heatpulse_default_seed43'] = FINISHED.format('0.5000')
    tables, commands, out = _scale_aware(tmp_path, logs, 'heatpulse')
    assert list(tables) == ['heatpulse'] and len(commands.splitlines()) == 6
    assert 'KFuji' not in commands
    # One finished run has a mean and no spread; the other variant has neither, so no difference
    assert tables['heatpulse']['default'] == ['? (no score)', '0.5000 (selection)', '? (no score)',
                                              '0.5000 (selection, n=1)', '-']
    assert tables['heatpulse']['scaleaware'][-2:] == ['none (no finished run)', '-']
    assert 'scaleaware - default' not in tables['heatpulse'] and 'has no mean' in out

    bad = subprocess.run(['bash', str(tmp_path / 'scripts' / 'run_scale_aware_pde.sh'), 'flir'],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8')
    assert bad.returncode == 2 and "unknown dataset 'flir'" in bad.stdout


def _maps(source, rescaled, unit):
    """What tools/eval_physics_maps.py prints for a model with these ratios at three scales."""
    def scores(**ratio):
        # The background gets other numbers, which must not show up in the summary
        return {f'alpha_{u}_px': {'border': {'objects': {'median_ratio': x},
                                             'background': {'median_ratio': 77.}}}
                for u, x in ratio.items()}
    return 'a table\n' + ''.join(eval_physics_maps.alpha_line(
        {'scale': scale, 'model': scores(source=a, rescaled=b), 'fit': scores(source=fit),
         'optimum_source_px': scores(source=best), 'optimum_rescaled_px': scores(rescaled=best / 10)},
        unit) + '\n' for scale, a, b, fit, best in zip(
            (0.75, 1, 1.25), source, rescaled, (1.5, 1.1, 0.9), (40., 20., 30.)))


def test_scale_aware_script_compares_the_maps_with_the_truth(tmp_path):
    (tmp_path / 'datasets' / 'HiddenFruits_HeatPulse' / 'Truth').mkdir(parents=True)
    logs = {f'heatpulse_{v}_seed{s}': FINISHED.format('0.9900')
            for v in ('default', 'scaleaware') for s in (42, 43, 44)}
    logs['heatpulse_default_seed44'] = BEST.format('0.9000')                # stopped early
    for s in (42, 43):
        logs[f'heatpulse_default_seed{s}.maps'] = _maps((1, 2, 3), (2, 2, 2), 'rescaled px')
    for s in (42, 43, 44):
        logs[f'heatpulse_scaleaware_seed{s}.maps'] = _maps((4, 4, 4), (7, 4, 3), 'source px')
    tables, commands, out = _scale_aware(tmp_path, logs, 'heatpulse')
    rows = tables['heatpulse']
    assert rows['default s42'] == rows['default s43'] == ['1 2 3', '2 2 2', 'rescaled px']
    assert rows['default s44'][0].startswith('none')
    assert rows['scaleaware s44'] == ['4 4 4', '7 4 3', 'source px']
    assert rows['loss optimum'] == ['40 20 30', '4 2 3', '-']
    assert rows['fit'] == ['1.5 1.1 0.9', '1.5 1.1 0.9', '-'] and 'Skipped' not in out
    assert out.count('How to read the alpha table') == 1 and '77' not in out.split('Summary:')[1]
    assert rows['scaleaware - default'][0] == '+0.0000'                     # the scores stay

    maps = [line.split() for line in commands.splitlines() if 'eval_physics_maps' in line]
    runs = [f'logs/heatpulse_pde_{v}_seed{s}' for v, s in (
        ('default', 42), ('default', 43), ('scaleaware', 42), ('scaleaware', 43), ('scaleaware', 44))]
    # The first run computes the loss optimum, the others read it from there
    assert maps == [['tools/eval_physics_maps.py', '--ckpt', f'{run}/ckpt/best.pth', '--data-dir',
                     'datasets/HiddenFruits_HeatPulse', '--scales', '0.75', '1', '1.25',
                     *(['--references-from', f'{runs[0]}/physics_maps.json'] if run != runs[0] else []),
                     '--out-json', f'{run}/physics_maps.json'] for run in runs]
    assert (tmp_path / runs[0] / 'physics_maps.txt').read_text().startswith('a table\nALPHA scale 0.75')


def test_scale_aware_script_reports_a_failed_map_comparison(tmp_path):
    (tmp_path / 'datasets' / 'HiddenFruits_HeatPulse' / 'Truth').mkdir(parents=True)
    logs = {f'heatpulse_{v}_seed{s}': FINISHED.format('0.9900')
            for v in ('default', 'scaleaware') for s in (42, 43, 44)}
    logs.update({f'{run}.maps': _maps((1, 1, 1), (1, 1, 1), 'source px') for run in list(logs)})
    logs['heatpulse_default_seed43.maps'] = 'an error\n'
    tables, commands, out = _scale_aware(tmp_path, logs, 'heatpulse', expect=1)
    assert 'failed, see logs/heatpulse_pde_default_seed43/physics_maps.txt' in out
    assert commands.count('eval_physics_maps') == 6                         # the others still ran
    assert tables['heatpulse']['default s43'][0].startswith('none')
    assert tables['heatpulse']['default s44'][0] == '1 1 1'


def test_scale_aware_script_computes_the_references_until_a_comparison_succeeds(tmp_path):
    (tmp_path / 'datasets' / 'HiddenFruits_HeatPulse' / 'Truth').mkdir(parents=True)
    logs = {f'heatpulse_{v}_seed{s}': FINISHED.format('0.9900')
            for v in ('default', 'scaleaware') for s in (42, 43, 44)}
    logs.update({f'{run}.maps': _maps((1, 1, 1), (1, 1, 1), 'source px') for run in list(logs)})
    for run in ('default_seed42', 'scaleaware_seed42'):
        logs[f'heatpulse_{run}.maps'] = 'an error\n'
    _, commands, _ = _scale_aware(tmp_path, logs, 'heatpulse', expect=1)
    maps = [line.split() for line in commands.splitlines() if 'eval_physics_maps' in line]
    taken = [m[m.index('--references-from') + 1] if '--references-from' in m else None for m in maps]
    assert taken == [None, None] + ['logs/heatpulse_pde_default_seed43/physics_maps.json'] * 4


def test_scale_aware_script_skips_the_maps_without_truth(tmp_path):
    logs = {f'heatpulse_{v}_seed{s}': FINISHED.format('0.9900')
            for v in ('default', 'scaleaware') for s in (42, 43, 44)}
    tables, commands, out = _scale_aware(tmp_path, logs, 'heatpulse')
    assert 'eval_physics_maps' not in commands
    assert 'Skipped: datasets/HiddenFruits_HeatPulse has no Truth/ folder' in out.split('Summary:')[1]
    assert out.count('Truth/') == 1 and 'How to read the alpha table' not in out
    assert not any(row.startswith(('default s', 'loss', 'fit')) for row in tables['heatpulse'])


def test_scale_aware_script_explains_only_rows_that_are_there(tmp_path):
    (tmp_path / 'datasets' / 'HiddenFruits_HeatPulse' / 'Truth').mkdir(parents=True)
    logs = {f'heatpulse_{v}_seed{s}': FINISHED.format('0.9900')
            for v in ('default', 'scaleaware') for s in (42, 43, 44)}
    logs.update({f'{run}.maps': 'an error\n' for run in list(logs)})
    tables, _, out = _scale_aware(tmp_path, logs, 'heatpulse', expect=1)
    assert 'How to read the alpha table' not in out and 'fit' not in tables['heatpulse']


def test_scale_aware_script_does_not_compare_scores_of_two_kinds(tmp_path):
    logs = {f'kfuji_default_seed{s}': FINISHED.format('0.7000') for s in (42, 43, 44)}
    logs.update({f'kfuji_scaleaware_seed{s}': WITH_VAL.format('0.9000', '0.6000') for s in (42, 43, 44)})
    tables, _, out = _scale_aware(tmp_path, logs, 'kfuji')
    assert tables['kfuji']['default'][-2:] == ['0.7000 (selection, n=3)', '0.0000']
    assert tables['kfuji']['scaleaware'][-2:] == ['0.6000 (test, n=3)', '0.0000']
    assert 'scaleaware - default' not in tables['kfuji'] and 'different kinds of score' in out


def _aggregate(root, monkeypatch, capsys, *texts):
    monkeypatch.setattr(aggregate_ijcv_results, '_ROOT', str(root))
    monkeypatch.setattr(sys, 'argv', ['aggregate'])
    for i, text in enumerate(texts):
        folder = root / 'logs' / f'multiseed_flir_person_seed{i}'
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'train.log').write_text(text)
    aggregate_ijcv_results.main()
    return next(s for s in capsys.readouterr().out.split('\n\n') if 'Person:' in s)


def test_unfinished_runs_are_not_counted_as_test_scores(tmp_path, monkeypatch, capsys):
    a, b = WITH_VAL.format('0.9000', '0.5000'), WITH_VAL.format('0.9000', '0.6000')
    out = _aggregate(tmp_path, monkeypatch, capsys, a, b, STOPPED.format('0.9500'))
    assert 'Person: 55.00 ± 5.00%' in out and 'n=2, score: test, test, val' in out
    assert '1 of 3 runs did not finish' in out and 'left out of the mean' in out
    assert 'mixes' not in out

    out = _aggregate(tmp_path, monkeypatch, capsys, *[STOPPED.format('0.9500')] * 3)
    assert 'Person: 95.00 ± 0.00%' in out and 'n=3, score: val, val, val' in out
    assert '3 of 3 runs did not finish' in out and 'left out' not in out

    out = _aggregate(tmp_path, monkeypatch, capsys, a, b, a)
    assert 'WARNING' not in out and 'n=3' in out
