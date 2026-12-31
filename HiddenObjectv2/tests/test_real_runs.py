"""The runs on real recordings: data preparation, rules without a network, run list, statistics."""

import io
import itertools
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import zipfile

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from conftest import ROOT, run_tool
from tools import prepare_real_data, real_runs, summarize_real
from tools.eval_per_sample import evaluate, summarize
from tools.prepare_real_data import (CITRUS_SCENES, PVC_GROUPS, PVC_OFFSETS, citrus_folds, convert_pvc,
                                     halve, prepare_citrus, prepare_pvc, pvc_folds)
from tools.real_baselines import BASELINES, baselines_pvc, choose_threshold, Data, fit_logistic
from tools.real_runs import ARMS, TIERS, Setup, make_run, tiers

PLATES = sorted(p for g in PVC_GROUPS for p in g)


def recording(h=8, w=10, frames=1810, flash=11):
    """Raw counts of a plate: 7000 + pixel offset at rest, a flash, cooling like t^-1/2."""
    rest = 7000 + np.arange(h * w).reshape(h, w)
    t = np.arange(frames) - flash
    heat = np.where(t < -2, 0, np.where(t <= 0, 900 + 50 * t, 900 / np.sqrt(np.maximum(t, 1) + 1)))
    return (rest[..., None] + heat).round().astype(np.uint16)


# --- preparation ------------------------------------------------------------

def test_plate_frames_are_means_around_their_times_above_the_resting_value():
    raw = recording()
    frames, seconds = convert_pvc(raw)
    assert frames.shape == (8, 8, 10) and frames.dtype == np.float32
    np.testing.assert_allclose(seconds, [0.4, 1.0, 2.3, 5.4, 13.0, 31.1, 74.4, 178.0])
    assert np.ptp(frames, axis=(1, 2)).max() < 0.011          # the pixel offsets are gone
    above = raw[0, 0].astype(float) - 7000
    np.testing.assert_allclose(frames[0, 0, 0], above[15] / 100, rtol=1e-6)        # one frame
    np.testing.assert_allclose(frames[4, 0, 0], above[11 + 117:11 + 144].mean() / 100, rtol=1e-6)
    np.testing.assert_allclose(frames[7, 0, 0], above[11 + 1762:11 + 1799].mean() / 100, rtol=1e-6)


@pytest.mark.parametrize('raw', [recording(flash=14), recording(frames=1500)])
def test_a_plate_with_another_flash_or_too_few_frames_is_refused(raw):
    with pytest.raises(SystemExit):
        convert_pvc(raw)


def write_raw_pvc(folder):
    from scipy.io import savemat
    folder.mkdir()
    rng = np.random.RandomState(0)
    for p in PLATES:
        path = folder / f'Z_{p:03d}.mat'
        savemat(path, {'imageArray': recording() + rng.randint(0, 5, (8, 10, 1)).astype(np.uint16),
                       'Fs': '10', 'numberImages': '1810'})
        if p % 2:                       # as a single downloaded file: a .zip under the old name
            data = path.read_bytes()
            with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
                z.writestr(path.name, data)
        mask = np.zeros((8, 10), np.uint8)
        mask[2:5, 2:5] = mask[6, 8] = 255
        Image.fromarray(mask).save(folder / f'Z_{p:03d}_mask.png')


@pytest.fixture(scope='module')
def small_pvc(tmp_path_factory):
    base = tmp_path_factory.mktemp('pvc')
    write_raw_pvc(base / 'raw')
    prepare_pvc(str(base / 'raw'), str(base / 'out'))
    return base


def test_prepared_plates(small_pvc):
    out = small_pvc / 'out'

    def load(name):
        return np.load(out / 'Thermal' / f'{name}.npy'), np.array(Image.open(out / 'Label' / f'{name}.png'))
    for p in PLATES:
        full, label = load(f'Z_{p:03d}')
        half, half_label = load(f'H_{p:03d}')
        # The half-size copy is what the trainer makes of the full plate at half its size
        resized = F.interpolate(torch.from_numpy(full)[None], size=(4, 5), mode='bilinear',
                                align_corners=False)[0].numpy()
        np.testing.assert_allclose(half, resized, atol=1e-5)
        assert label.sum() == 10 and set(np.unique(label)) == {0, 1}
        # Rows 2-4 and columns 2-4: one full block, two half ones, a quarter; one pixel alone is lost
        assert half_label.tolist() == [[0] * 5, [0, 1, 1, 0, 0], [0, 1, 0, 0, 0], [0] * 5]
        one, one_label = load(f'F_{p:03d}')
        assert np.array_equal(one, full[[5]]) and np.array_equal(one_label, label)
        assert np.array_equal(load(f'G_{p:03d}')[0], half[[5]])
        for name, n in ((f'Z_{p:03d}', 8), (f'H_{p:03d}', 8), (f'F_{p:03d}', 1), (f'G_{p:03d}', 1)):
            times = np.load(out / 'Times' / f'{name}.npy')
            assert times.dtype == np.float32 and len(times) == n and times[0] == 0
            assert (out / 'Counts' / f'{name}.txt').read_text() == '2\n'
            rgb = np.array(Image.open(out / 'RGB' / f'{name}.png'))
            assert (rgb == 128).all() and rgb.shape[:2] == load(name)[1].shape
    np.testing.assert_allclose(np.load(out / 'Times' / 'Z_002.npy'),
                               (np.array(PVC_OFFSETS) - 4) / 10, rtol=1e-6)


def test_the_loader_repeats_the_single_frame(small_pvc):
    from dataloader.thermal_sequence_dataset import ThermalSequenceDataset, ThermalSequenceValPre
    out = small_pvc / 'out'
    data = ThermalSequenceDataset(
        {'rgb_root': str(out / 'RGB'), 'thermal_root': str(out / 'Thermal'),
         'gt_root': str(out / 'Label'), 'eval_source': str(out / 'folds_frame' / 'fold0' / 'test.txt')},
        'val', ThermalSequenceValPre(), 8, frame_interval=0.1)
    s = data[0]
    assert s['fn'] == 'F_004' and s['thermal_seq'].shape[0] == 8 and (np.diff(s['times']) > 0).all()
    assert (s['thermal_seq'] == s['thermal_seq'][:1]).all()


def test_prepare_from_a_zip_gives_the_same_and_keeps_other_folders(small_pvc, tmp_path):
    with zipfile.ZipFile(tmp_path / 'irtpvc.zip', 'w') as z:
        for f in (small_pvc / 'raw').iterdir():
            z.write(f, f'data/{f.name}')
    prepare_pvc(str(tmp_path / 'irtpvc.zip'), str(tmp_path / 'out'))
    for f in (small_pvc / 'out').rglob('*'):
        if f.is_file():
            assert (tmp_path / 'out' / f.relative_to(small_pvc / 'out')).read_bytes() == f.read_bytes()
    with pytest.raises(SystemExit, match='--force'):
        prepare_pvc(str(tmp_path / 'irtpvc.zip'), str(tmp_path / 'out'))
    prepare_pvc(str(tmp_path / 'irtpvc.zip'), str(tmp_path / 'out'), force=True)
    (tmp_path / 'mine').mkdir()
    (tmp_path / 'mine' / 'notes.txt').write_text('x')
    with pytest.raises(SystemExit, match='no prepared.json'):
        prepare_pvc(str(tmp_path / 'irtpvc.zip'), str(tmp_path / 'mine'), force=True)
    assert (tmp_path / 'mine' / 'notes.txt').exists()
    (small_pvc / 'raw' / 'Z_009_mask.png').rename(tmp_path / 'gone.png')
    try:
        with pytest.raises(SystemExit, match='Z_009_mask.png'):
            prepare_pvc(str(small_pvc / 'raw'), str(tmp_path / 'new'))
    finally:
        (tmp_path / 'gone.png').rename(small_pvc / 'raw' / 'Z_009_mask.png')
    assert not (tmp_path / 'new').exists()


@pytest.mark.parametrize('folds, units', [(pvc_folds(), PLATES), (citrus_folds(), list(CITRUS_SCENES))])
def test_folds(folds, units):
    assert sorted(u for _, _, test in folds for u in test) == units       # each unit tested once
    assert sorted(u for _, val, _ in folds for u in val) == units
    for train, val, test in folds:
        assert sorted(train + val + test) == units                        # so the lists are disjoint
    assert pvc_folds()[0][1:] == ([2, 8, 17], [4, 9, 13])                 # published split


def write_raw_citrus(folder):
    for d in ('RGB', 'Thermal', 'Label'):
        (folder / d).mkdir(parents=True)
    rng = np.random.RandomState(1)
    for i, scene in enumerate(CITRUS_SCENES):
        clip, label = rng.rand(120, 6, 4) + 20, np.zeros((6, 4), np.uint8)
        label[2:4, 1 + i % 2] = 1
        for w in range(113):
            np.save(folder / 'Thermal' / f'{scene}_W{w:03d}.npy', clip[w:w + 8].astype(np.float32))
            Image.fromarray((clip[w] * 10).astype(np.uint8)).convert('RGB').save(
                folder / 'RGB' / f'{scene}_W{w:03d}.png')
            Image.fromarray(label).save(folder / 'Label' / f'{scene}_W{w:03d}.png')


def test_prepared_citrus_windows_share_no_frame(tmp_path):
    write_raw_citrus(tmp_path / 'raw')
    out = tmp_path / 'out'
    prepare_citrus(str(tmp_path / 'raw'), str(out))
    names = [f'{s}_W{w:03d}' for s in CITRUS_SCENES for w in range(0, 113, 8)]
    assert len(names) == 120 and sorted(p.stem for p in (out / 'both' / 'Thermal').iterdir()) == names
    frames = np.concatenate([np.load(out / 'both' / 'Thermal' / f'{n}.npy') for n in names])
    assert len({f.tobytes() for f in frames}) == len(frames) == 960
    for n in names[:20]:
        assert not np.load(out / 'rgb' / 'Thermal' / f'{n}.npy').any()
        assert (np.array(Image.open(out / 'thermal' / 'RGB' / f'{n}.png')) == 128).all()
        for d, same in (('rgb', 'RGB'), ('thermal', 'Thermal'), ('rgb', 'Label'), ('thermal', 'Label')):
            ext = '.npy' if same == 'Thermal' else '.png'
            assert (out / d / same / (n + ext)).read_bytes() == (out / 'both' / same / (n + ext)).read_bytes()
    for d in ('both', 'rgb', 'thermal'):
        lists = [(out / d / 'folds' / 'fold3' / f'{s}.txt').read_text().split() for s in ('train', 'val', 'test')]
        assert [len(x) for x in lists] == [90, 15, 15]
        assert {n[:6] for n in lists[1]} == {'SCENE4'} and {n[:6] for n in lists[2]} == {'SCENE3'}
    # A label that changes within a clip would make "one clip, one scene" wrong
    Image.fromarray(np.ones((6, 4), np.uint8)).save(tmp_path / 'raw' / 'Label' / 'SCENE2_W008.png')
    with pytest.raises(SystemExit, match='SCENE2_W008'):
        prepare_citrus(str(tmp_path / 'raw'), str(tmp_path / 'other'))


# --- rules without a network ------------------------------------------------

def test_threshold_is_the_best_of_all():
    rng = np.random.RandomState(3)
    signals = [rng.randint(0, 12, (6, 7)).astype(float) for _ in range(3)]
    labels = [rng.rand(6, 7) < 0.2 + 0.05 * s for s in signals]
    x, y = np.concatenate([s.ravel() for s in signals]), np.concatenate([q.ravel() for q in labels])
    best = max((((x > c) & y).sum() / ((x > c) | y).sum(), c) for c in np.arange(-0.5, 12))
    threshold, score = choose_threshold(signals, labels)
    assert score == pytest.approx(best[0])
    assert ((x > threshold) & y).sum() / ((x > threshold) | y).sum() == pytest.approx(score)


def test_logistic_regression_finds_the_weights():
    rng = np.random.RandomState(0)
    X = rng.randn(40000, 3) * [1, 5, 0.1] + [0, 10, 3]
    z = 1.5 * X[:, 0] - 0.4 * (X[:, 1] - 10) - 1
    score = fit_logistic(X, rng.rand(len(X)) < 1 / (1 + np.exp(-z)))
    np.testing.assert_allclose(score(X), z, atol=0.25)


def test_baselines_do_not_look_at_the_test_labels(small_pvc, tmp_path):
    root = str(small_pvc / 'out')
    train, test = ['Z_003', 'Z_005', 'Z_007'], ['Z_004']
    first, second = Data(root), Data(root)
    truth = second.label('Z_004').copy()
    a = baselines_pvc(first, train, test)
    # The same predictions scored against another test label: only the score may change
    second.cache['label', 'Z_004'] = ~truth
    b = baselines_pvc(second, train, test)
    assert set(a) == set(b) == set(BASELINES['pvc'])
    n = truth.size
    for rule in ('frame', 'pixels', 'pixels_half', 'mean'):
        # IoU against a label and against its complement belong to one prediction with tp and fp
        tp_fp = [(tp, fp) for tp in range(truth.sum() + 1) for fp in range(n - truth.sum() + 1)
                 if abs(tp / (truth.sum() + fp) - a[rule]['Z_004']) < 1e-9
                 and abs(fp / (n - truth.sum() + tp) - b[rule]['Z_004']) < 1e-9]
        assert tp_fp, rule


# --- scores per sample ------------------------------------------------------

def test_per_sample_scores_pool_to_the_trainers_test_score(training_dir, trained_run, tmp_path):
    log_dir, console = trained_run
    printed = real_runs.printed_scores(os.path.join(log_dir, 'train.log'))
    result = evaluate(os.path.join(log_dir, 'ckpt', 'best.pth'), str(training_dir),
                      {'val': str(training_dir / 'val.txt'), 'test': str(training_dir / 'test.txt')})
    for split in ('val', 'test'):
        assert result[split]['pooled']['object_iou'] == pytest.approx(printed[split], abs=6e-5)
        assert list(result[split]['object_iou']) == (training_dir / f'{split}.txt').read_text().split()
    out = run_tool('tools/eval_per_sample.py', '--ckpt', os.path.join(log_dir, 'ckpt', 'best.pth'),
                   '--data-dir', training_dir, '--out-json', tmp_path / 'x.json')
    assert json.loads((tmp_path / 'x.json').read_text()) == json.loads(json.dumps(result['test']))
    assert 'Mean object IoU over 2 samples' in out


def test_a_sample_without_an_object_has_no_score():
    result = summarize({'a': np.array([[90, 0], [5, 5]]), 'b': np.array([[97, 3], [0, 0]])})
    assert result['object_iou'] == {'a': 0.5, 'b': None}
    assert result['pooled']['object_iou'] == pytest.approx(5 / 13)


# --- run list ---------------------------------------------------------------

def options(run):
    """{option: value} of a run, without the paths."""
    args, out = run['args'], {}
    for i, a in enumerate(args):
        if a.startswith('--') and a not in ('--data-dir', '--train-file', '--val-file', '--test-file'):
            out[a] = args[i + 1] if i + 1 < len(args) and not args[i + 1].startswith('--') else True
    return out


def difference(which, a, b):
    x, y = (options(make_run(Setup(which), arm, 1, 0, '3e-4', 4)) for arm in (a, b))
    return {k: (x.get(k), y.get(k)) for k in {*x, *y} if x.get(k) != y.get(k)}


def test_arms_differ_only_in_what_they_compare():
    physics = {'--stage1-epochs': ('0', '100'), '--w-pde': ('0', '0.1')}
    assert difference('pvc', 'D0', 'D1') == {'--time-mode': (None, 'shuffle')}
    assert difference('pvc', 'D0', 'D5') == {}                            # other samples only
    assert difference('pvc', 'D0', 'D3') == physics
    assert difference('pvc', 'D3', 'D4') == {'--border-aware-pde': (None, True)}
    assert difference('pvc', 'P0', 'P1') == {'--time-mode': (None, 'shuffle')}
    assert difference('pvc', 'P0', 'P5') == {}
    assert difference('pvc', 'P0', 'D0') == {'--thermal-encoder': ('features', 'factored3d'),
                                             '--img-h': ('256', '128'), '--img-w': ('320', '160')}
    assert difference('citrus', 'C3', 'C1') == difference('citrus', 'C3', 'C5') == {}
    assert difference('citrus', 'C3', 'C4') == {'--stage1-epochs': ('0', '20'), '--w-pde': ('0', '0.1')}


def test_tiers(tmp_path):
    setup = Setup('pvc', out=str(tmp_path))
    setup.save_settings(lr='1e-4', batch=2)
    plan = tiers(setup)
    assert {t: len(r) for t, r in plan.items()} == {'quick': 3, 'tune': 6, 'split': 12, 'folds': 60,
                                                         'features': 54, 'border': 18}
    assert set(plan) == set(TIERS['pvc'])
    assert all(len({r['id'] for r in runs}) == len(runs) for runs in plan.values())
    assert {r['lr'] for t in ('split', 'folds', 'features', 'border') for r in plan[t]} == {'1e-4'}
    assert {r['fold'] for r in plan['split']} == {0} and {r['fold'] for r in plan['folds']} == {1, 2, 3, 4, 5}
    assert all(options(r)['--batch-size'] == '2' for runs in plan.values() for r in runs)
    assert {r['arm'] for r in plan['folds']} == {'D0', 'D5', 'D1', 'D3'}
    # The same id always means the same command
    by_id = {}
    for r in itertools.chain(*plan.values()):
        assert by_id.setdefault(r['id'], r['args']) == r['args']
    citrus = tiers(Setup('citrus', out=str(tmp_path)))
    assert {t: len(r) for t, r in citrus.items()} == {'arms': 64, 'physics': 16}


def test_every_run_uses_all_8_frames():
    for which in ARMS:
        for smoke in (False, True):
            for run in itertools.chain(*tiers(Setup(which, smoke=smoke)).values()):
                assert options(run)['--num-frames'] == '8'


def test_options_exist_in_the_trainer():
    known = set(re.findall(r'--[a-z0-9-]+', run_tool('tools/train_synthetic.py', '--help')))
    used = {a for w in ARMS for runs in tiers(Setup(w)).values() for r in runs
            for a in r['args'] if a.startswith('--')}
    assert used <= known


# --- training, on prepared plates of the real size with made-up content ------

@pytest.fixture(scope='module')
def prepared_pvc(tmp_path_factory):
    base = tmp_path_factory.mktemp('prepared')
    (base / 'raw').mkdir()
    yy, xx = np.indices((256, 320))
    for p in PLATES:
        (base / 'raw' / f'Z_{p:03d}.mat').write_bytes(b'')
        mask = (yy - 60 - 5 * p) ** 2 + (xx - 100 - 6 * p) ** 2 < 300
        Image.fromarray((mask * 255).astype(np.uint8)).save(base / 'raw' / f'Z_{p:03d}_mask.png')

    def load(data, name):
        return np.zeros((256, 320, 1), np.uint16) + int(name[2:])

    def convert(frames, name=''):
        p = int(name[2:])
        mask = (yy - 60 - 5 * p) ** 2 + (xx - 100 - 6 * p) ** 2 < 300
        t = np.array(PVC_OFFSETS) / 10
        noise = np.random.RandomState(p).randn(8, 256, 320) * 0.05
        return (9 * (t[:, None, None] + 1) ** -0.5 + mask + noise).astype(np.float32), t
    with pytest.MonkeyPatch.context() as m:
        m.setattr(prepare_real_data, 'load_pvc_recording', load)
        m.setattr(prepare_real_data, 'convert_pvc', convert)
        prepare_pvc(str(base / 'raw'), str(base / 'data'))
    return base / 'data'


def one_run(setup):
    return {'quick': tiers(setup)['quick'][:1]}


def test_a_run_is_trained_scored_and_not_repeated(prepared_pvc, tmp_path, monkeypatch, capfd):
    setup = Setup('pvc', smoke=True, data=str(prepared_pvc), out=str(tmp_path / 'runs'))
    assert real_runs.check(setup) == 0
    monkeypatch.setattr(real_runs, 'check', lambda s: 0)        # once is enough here
    run = one_run(setup)['quick'][0]
    everything = tiers
    monkeypatch.setattr(real_runs, 'tiers', lambda s: {**everything(s), **one_run(s)})
    monkeypatch.setattr(real_runs, 'gpus', lambda: [None])
    # Remains of an interrupted run are replaced
    (tmp_path / 'runs' / run['id'] / 'ckpt').mkdir(parents=True)
    (tmp_path / 'runs' / run['id'] / 'run.json').write_text(json.dumps(dict(run, commit='x')))
    assert real_runs.full(setup, 'quick') == 0
    folder = tmp_path / 'runs' / run['id']
    scores = json.loads((folder / 'scores.json').read_text())
    assert list(scores['test']['object_iou']) == ['Z_004', 'Z_009', 'Z_013']
    config = torch.load(folder / 'ckpt' / 'best.pth', map_location='cpu', weights_only=False)['model_config']
    assert config['num_frames'] == 8 and config['thermal_encoder'] == 'factored3d'
    assert list(scores['val']['object_iou']) == ['Z_002', 'Z_008', 'Z_017']
    assert os.listdir(folder / 'ckpt') == ['best.pth']
    assert json.loads((folder / 'run.json').read_text())['seconds'] > 0

    before = (folder / 'train.log').stat().st_mtime_ns
    assert real_runs.full(setup, 'quick') == 0
    assert '1 finished before, 0 to do' in capfd.readouterr().out
    assert (folder / 'train.log').stat().st_mtime_ns == before

    # Other options under the same name are an error, not silently mixed
    setup.save_settings(batch=4)
    changed = dict(run, args=run['args'] + ['--fix-gamma0'])
    with pytest.raises(SystemExit, match='other options'):
        real_runs.finished(setup, changed)
    # So is a result from other data
    with monkeypatch.context() as m:
        m.setattr(Setup, 'data_sha1', lambda self: 'other')
        with pytest.raises(SystemExit, match='other data'):
            real_runs.finished(setup, run)

    # Scores that differ from those of the trainer are not accepted
    log = folder / 'train.log'
    log.write_text(re.sub(r'(Test mIoU:.*IoU_fruit=)[0-9.]+', r'\g<1>0.9999', log.read_text()))
    (folder / 'scores.json').unlink()
    with pytest.raises(SystemExit, match='not written'):
        real_runs.score(setup, str(folder))
    assert not (folder / 'scores.json').exists()


def test_failing_runs_are_reported_and_stop_the_tier(prepared_pvc, tmp_path, monkeypatch, capsys):
    setup = Setup('pvc', smoke=True, data=str(prepared_pvc), out=str(tmp_path / 'runs'))
    bad = tmp_path / 'bad.py'
    bad.write_text('print("no memory left"); raise SystemExit(3)')
    monkeypatch.setattr(real_runs, 'check', lambda s: 0)
    monkeypatch.setattr(real_runs, 'gpus', lambda: [None])
    monkeypatch.setattr(real_runs, 'TRAINER', str(bad))
    assert real_runs.full(setup, 'tune') == 1
    out = capsys.readouterr().out
    assert out.count('no memory left') == 3 and 'Stopped after three failures' in out
    assert 'lr' not in setup.settings()


def test_a_bad_gpu_does_not_stop_the_other_one(prepared_pvc, tmp_path, monkeypatch, capsys):
    setup = Setup('pvc', smoke=True, data=str(prepared_pvc), out=str(tmp_path / 'runs'))
    monkeypatch.setattr(real_runs, 'check', lambda s: 0)
    monkeypatch.setattr(real_runs, 'gpus', lambda: [0, 1])
    setup.save_settings(lr='3e-4')

    def execute(setup, run, gpu, say, processes, lock):
        time.sleep(0.02 if gpu else 0.1)
        return gpu == 0
    monkeypatch.setattr(real_runs, 'execute', execute)
    assert real_runs.full(setup, 'split') == 1
    out = capsys.readouterr().out
    assert 'three failures in a row on GPU 1' in out and '9 done, 3 failed, 0 not started' in out


def test_gpus_count_within_the_visible_ones(monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '3, 5')
    assert real_runs.child_options(1, None)['env']['CUDA_VISIBLE_DEVICES'] == '5'
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES')
    assert real_runs.child_options(1, None)['env']['CUDA_VISIBLE_DEVICES'] == '1'


@pytest.mark.parametrize('sig, nohup, driver_ends, survives', [
    (signal.SIGTERM, False, True, False), (signal.SIGHUP, False, True, False),
    (signal.SIGHUP, True, False, True), (signal.SIGKILL, False, True, True)])
def test_no_second_start_while_a_training_is_alive(sig, nohup, driver_ends, survives, tmp_path, monkeypatch):
    """A plain kill or a closed terminal ends the training too, not after nohup. After kill -9 it lives
    on, and holds the lock."""
    monkeypatch.setattr(real_runs, 'LOCK_WAIT', 1)
    trainer, driver, out = tmp_path / 'trainer.py', tmp_path / 'driver.py', tmp_path / 'runs'
    trainer.write_text(f'import os, time\nopen({str(tmp_path / "pid")!r} + ".tmp", "w").write(str(os.getpid()))\n'
                       f'os.rename({str(tmp_path / "pid")!r} + ".tmp", {str(tmp_path / "pid")!r})\ntime.sleep(60)')
    driver.write_text(f'''import signal, sys
# What nohup does. Set in both cases: the tests may themselves run under nohup
signal.signal(signal.SIGHUP, signal.{"SIG_IGN" if nohup else "SIG_DFL"})
sys.path.insert(0, {ROOT!r})
from tools import real_runs
real_runs.TRAINER, real_runs.check, real_runs.gpus = {str(trainer)!r}, lambda s: 0, lambda: [None]
setup = real_runs.Setup('pvc', smoke=True, out={str(out)!r})
sys.exit(real_runs.full(setup, 'quick', real_runs.lock_output(setup)))''')
    p = subprocess.Popen([sys.executable, str(driver)], stdout=subprocess.PIPE, encoding='utf-8')
    pid = tmp_path / 'pid'
    for _ in range(600):
        if pid.exists():
            break
        time.sleep(0.1)
    pid = int(pid.read_text())
    try:
        p.send_signal(sig)
        if driver_ends:
            p.wait(30)
        else:
            time.sleep(1)
            assert p.poll() is None
        if survives:
            os.kill(pid, 0)
            with pytest.raises(SystemExit, match='left behind'):
                real_runs.lock_output(Setup('pvc', out=str(out)))
        else:
            assert p.returncode == 130
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
            real_runs.lock_output(Setup('pvc', out=str(out))).close()
    finally:
        for end in (p.kill, lambda: os.kill(pid, signal.SIGKILL)):
            try:
                end()
            except ProcessLookupError:
                pass
        p.wait()
        p.stdout.close()


def test_a_start_waits_for_the_rest_of_a_stopped_one(tmp_path):
    setup = Setup('pvc', out=str(tmp_path))
    first = real_runs.lock_output(setup)
    threading.Timer(1, first.close).start()
    real_runs.lock_output(setup).close()


def test_pilot_without_an_optional_arm(tmp_path, monkeypatch, capsys):
    setup = Setup('pvc', out=str(tmp_path))
    monkeypatch.setattr(real_runs, 'check', lambda s: 0)
    monkeypatch.setattr(real_runs, 'gpus', lambda: [None])
    peaks = {'D0': 5, 'D3': 6, 'D4': 6, 'P0': None}
    monkeypatch.setattr(real_runs, 'pilot_run', lambda s, run, *a:
                        peaks[run['arm']] and {'peak_gb': peaks[run['arm']], 'minutes': 60})
    assert real_runs.pilot(setup) == 0
    out = capsys.readouterr().out
    assert setup.settings()['batch'] == 4 and 'features not possible' in out
    assert re.search(r'folds +60 runs +60\.0 h', out)
    setup.save_settings(lr='3e-4')
    with pytest.raises(SystemExit, match='pilot run of P0 failed'):
        real_runs.full(setup, 'features')
    peaks['D3'] = 7.5                               # too much for the main arms: a smaller batch for all
    assert real_runs.pilot(setup) == 0 and setup.settings()['batch'] == 2
    peaks['D0'] = None
    assert real_runs.pilot(setup) == 1


def test_an_interruption_never_leaves_a_folder_that_blocks_the_next_start(tmp_path, monkeypatch):
    folder = tmp_path / 'run'
    real_runs.new_run_folder(str(folder), {'id': 1})
    (folder / 'train.log').write_text('old')
    for name in ('write_json', 'rename'):           # a full disk, then a kill while renaming
        with monkeypatch.context() as m:
            def fail(*a, **k):
                raise OSError('no space left')
            m.setattr(real_runs if name == 'write_json' else os, name, fail)
            with pytest.raises(OSError):
                real_runs.new_run_folder(str(folder), {'id': 2})
        assert (folder / 'run.json').exists() and (folder / 'train.log').exists()
    real_runs.new_run_folder(str(folder), {'id': 2})
    assert os.listdir(tmp_path) == ['run'] and os.listdir(folder) == ['run.json']


def test_a_run_whose_scores_do_not_match_is_trained_again(prepared_pvc, tmp_path, monkeypatch):
    setup = Setup('pvc', smoke=True, data=str(prepared_pvc), out=str(tmp_path / 'runs'))
    trainer = tmp_path / 'trainer.py'
    trainer.write_text(f'open({str(tmp_path / "calls")!r}, "a").write("x")')      # leaves no checkpoint
    monkeypatch.setattr(real_runs, 'TRAINER', str(trainer))
    run = tiers(setup)['quick'][0]
    for n in (1, 2):
        assert not real_runs.execute(setup, run, None, print, set())
        assert (tmp_path / 'calls').read_text() == 'x' * n
    # Killed while scoring: the training is kept
    killed = tmp_path / 'killed.py'
    killed.write_text('import os; os.kill(os.getpid(), 15)')
    monkeypatch.setattr(real_runs, '__file__', str(killed))
    for _ in range(2):
        assert not real_runs.execute(setup, run, None, print, set())
        assert (tmp_path / 'calls').read_text() == 'xxx'


def test_order_of_the_steps_is_enforced(tmp_path, monkeypatch):
    monkeypatch.setattr(real_runs, 'LOCK_WAIT', 0)
    setup = Setup('pvc', out=str(tmp_path))
    with pytest.raises(SystemExit, match='pilot'):
        real_runs.full(setup, 'quick')
    setup.save_settings(pilot={}, batch=4)
    with pytest.raises(SystemExit, match='tune'):
        real_runs.full(setup, 'folds')
    lock = real_runs.lock_output(setup)
    with pytest.raises(SystemExit, match='another pilot or training'):
        real_runs.lock_output(setup)
    lock.close()


def test_check_finds_a_plate_in_two_lists(prepared_pvc, tmp_path, capsys):
    import shutil
    shutil.copytree(prepared_pvc, tmp_path / 'data')
    with open(tmp_path / 'data' / 'folds_frame' / 'fold2' / 'train.txt', 'a') as f:
        f.write('F_003\n')
    setup = Setup('pvc', smoke=True, data=str(tmp_path / 'data'), out=str(tmp_path / 'runs'))
    assert real_runs.check(setup) == 1
    out = capsys.readouterr().out
    assert 'folds_frame/fold2/train.txt' in out
    (tmp_path / 'data' / 'Thermal' / 'H_007.npy').unlink()
    assert real_runs.check(setup) == 1
    assert 'folds_half/fold0/train.txt' in capsys.readouterr().out


# --- statistics and summary -------------------------------------------------

def test_sign_flip_test_and_holm():
    d = np.array([0.1, -0.02, 0.05, 0.03, 0.0, 0.07])
    signs = np.array(list(itertools.product([1, -1], repeat=6)))
    assert summarize_real.sign_flip_p(d) == pytest.approx(
        np.mean(np.abs((signs * d).sum(1)) >= abs(d.sum()) - 1e-9))
    assert summarize_real.sign_flip_p(np.ones(8)) == pytest.approx(2 / 256)
    assert summarize_real.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert summarize_real.holm([0.5, 0.9, 0.001]) == pytest.approx([1.0, 1.0, 0.003])
    low, high = summarize_real.bootstrap_interval(np.array([0.1, 0.2, 0.3, 0.2]))
    assert 0.1 <= low < 0.2 < high <= 0.3
    assert [summarize_real.verdict(m, p) for m, p in ((0.04, 0.01), (-0.04, 0.01), (0.02, 0.001), (0.1, 0.06))] \
        == ['helps', 'hurts', 'inconclusive', 'inconclusive']


def write_scores(setup, values, skip=(), commit=lambda run: 'a' * 40):
    """Finished runs whose object IoU is values(arm, unit, seed)."""
    lists = {f: test for f, (_, _, test) in enumerate(pvc_folds() if setup.which == 'pvc' else citrus_folds())}
    for runs in tiers(setup).values():
        for r in runs:
            if r['id'] in skip:
                continue
            names = [f'Z_{p:03d}' for p in lists[r['fold']]] if setup.which == 'pvc' else \
                [f'{s}_W{w:03d}' for s in lists[r['fold']] for w in range(0, 113, 8)]
            if r['arm'].endswith('5') and setup.which == 'pvc':
                names = [n.replace('Z', 'F') for n in names]
            scores = {n: values(r['arm'], n, r['seed']) for n in names}
            real_runs.write_json(setup.path(r['id'], 'run.json'),
                                 dict(r, commit=commit(r), uncommitted_changes=False))
            real_runs.write_json(setup.path(r['id'], 'scores.json'),
                                 {'test': {'object_iou': scores, 'pooled': {}}})


def pvc_values(arm, name, seed):
    plate = int(name.split('_')[1])
    wobble = 0.01 * ((plate * 7 + seed) % 5)
    return 0.4 + 0.01 * plate + {'D0': 0.1, 'D5': 0.0, 'D1': 0.09, 'D3': 0.02 + wobble}.get(arm, 0.05) + wobble


def test_pvc_summary_gives_verdicts_only_when_complete(tmp_path, capsys):
    setup = Setup('pvc', data=str(tmp_path / 'not_there'), out=str(tmp_path))
    setup.save_settings(lr='3e-4', batch=4)
    hole, half_done = 'pvc_D3_fold4_seed2_lr3e-4', 'pvc_D4_fold0_seed1_lr3e-4'
    write_scores(setup, pvc_values, skip=(hole, half_done))
    assert 'time' not in summarize_real.summarize_pvc(setup)
    out = capsys.readouterr().out
    assert 'No verdicts yet: 1 runs' in out and hole in out and 'HELPS' not in out

    # Different code: no verdict unless asked for
    write_scores(setup, pvc_values, skip=(half_done,), commit=lambda r: str(r['seed']) * 40)
    result = summarize_real.summarize_pvc(setup)
    out = capsys.readouterr().out
    assert 'time' not in result and 'No verdicts from mixed code' in out and 'HELPS' not in out
    # A secondary arm with a seed missing is not compared
    assert 'border-aware bundle' not in result and 'D3 + border-aware bundle   INCOMPLETE: 1 runs' in out
    result = summarize_real.summarize_pvc(setup, allow_mixed=True)
    assert result['time']['verdict'] == 'helps' and 'MIXED CODE' in capsys.readouterr().out

    write_scores(setup, pvc_values)
    real_runs.write_json(setup.path('baselines_pvc.json'),
                         {'pixels_half': {f'Z_{p:03d}': 0.9 for p in PLATES}})
    result = summarize_real.summarize_pvc(setup)
    out = capsys.readouterr().out
    assert result['time']['verdict'] == 'helps' and result['time']['mean'] == pytest.approx(0.1)
    assert result['order']['verdict'] == 'inconclusive'          # certain, but only 0.01
    assert result['physics']['verdict'] == 'hurts'
    assert result['time']['units'] == 19 and result['time']['p_holm'] < 1e-4
    assert 'adds nothing over looking at each pixel alone' in out
    assert 'verdict' not in result['border-aware bundle']


def test_citrus_summary(tmp_path, capsys):
    setup = Setup('citrus', data=str(tmp_path / 'not_there'), out=str(tmp_path))
    base = {s: 0.1 + 0.02 * i for i, s in enumerate(CITRUS_SCENES)}

    def values(arm, name, seed):
        scene = name[:6]
        return base[scene] + {'C3': 0.2, 'C1': 0.19 if scene in ('SCENE0', 'SCENE1') else 0.25}.get(arm, 0)
    write_scores(setup, values)
    assert not summarize_real.summarize_citrus(setup)
    assert 'the baselines are missing' in capsys.readouterr().out
    real_runs.write_json(setup.path('baselines_citrus.json'), {'colour': base})
    result = summarize_real.summarize_citrus(setup)
    assert result['colour']['verdict'] == 'beats' and result['colour']['better'] == 8
    assert result['thermal']['verdict'] == 'inconclusive' and result['thermal']['better'] == 2
    assert result['colour']['mean'] == pytest.approx(0.2)


# --- start script -----------------------------------------------------------

@pytest.mark.parametrize('args, expected', [([], 2), (['check', 'apples'], 2), (['fly', 'pvc'], 2),
                                            (['prepare', 'pvc'], 2), (['full', 'pvc'], 2)])
def test_start_script_explains_wrong_calls(args, expected, tmp_path):
    p = subprocess.run(['bash', os.path.join(ROOT, 'scripts', 'run_real.sh'), *args],
                       env=dict(os.environ, PYTHON=sys.executable), cwd=tmp_path,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8')
    assert p.returncode == expected, p.stdout
    assert 'Usage' in p.stdout or 'usage' in p.stdout


def test_start_script_lists_the_commands(tmp_path):
    p = subprocess.run(['bash', os.path.join(ROOT, 'scripts', 'run_real.sh'), 'list', 'pvc', 'quick'],
                       env=dict(os.environ, PYTHON=sys.executable), cwd=tmp_path,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding='utf-8')
    lines = p.stdout.splitlines()
    assert p.returncode == 0 and len(lines) == 4 and lines[0].startswith('# quick')
    assert all('--log-dir logs/real/pvc_D' in line for line in lines[1:])
