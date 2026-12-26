"""Sample lists, counts and frame times written or read by the data tools."""

import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from conftest import ROOT, run_tool
from tools import make_loto_splits, prepare_new_datasets
from tools.pretrain_physics_unlabeled import UnlabeledThermalDataset, build_flir_dataset

TREES = ('BD04', 'BD11', 'BD12')


# --- leave-one-tree-out -----------------------------------------------------------

@pytest.fixture
def loto(tmp_path, monkeypatch):
    """Write the lists given and return {(tree, split): names} of the folds."""
    def run(*args, **lists):
        for split, names in lists.items():
            (tmp_path / f'{split}.txt').write_text('\n'.join(names) + '\n')
        monkeypatch.setattr(sys, 'argv', ['loto', '--data-dir', str(tmp_path), *args])
        make_loto_splits.main()
        return {(tree, p.stem): p.read_text().split()
                for tree in TREES for p in (tmp_path / 'splits_loto' / f'fold_{tree}').iterdir()}
    return run


def test_loto_pools_the_validation_list(loto, capsys):
    train = ['BD04_0', 'BD11_0', 'BD12_0']
    folds = loto(train=train, val=['BD04_1', 'BD11_1', 'BD11_0'], test=['BD12_2'])
    everything = sorted(train + ['BD04_1', 'BD11_1', 'BD12_2'])
    for tree in TREES:
        assert folds[tree, 'test'] == [n for n in everything if n.startswith(tree)]
        assert folds[tree, 'train'] == [n for n in everything if not n.startswith(tree)]
        assert (tree, 'val') not in folds
    out = capsys.readouterr().out
    assert '2 samples added (1 are repeated or in the other lists already)' in out
    assert 'Total samples: 6' in out and '--val-file none' in out


def test_loto_keeps_a_repeated_validation_name_once(loto, capsys):
    folds = loto(train=['BD04_0', 'BD11_0'], val=['BD12_1', 'BD12_1', 'BD04_1'], test=['BD12_2'])
    assert folds['BD12', 'test'] == ['BD12_1', 'BD12_2']
    assert folds['BD11', 'train'] == ['BD04_0', 'BD04_1', 'BD12_1', 'BD12_2']
    assert '2 samples added (1 are repeated or in the other lists already)' in capsys.readouterr().out


def test_loto_without_a_validation_list(loto, capsys):
    folds = loto(train=['BD04_0', 'BD11_0', 'BD12_0'], test=['BD12_2'])
    assert folds['BD04', 'train'] == ['BD11_0', 'BD12_0', 'BD12_2']
    out = capsys.readouterr().out
    assert 'Pooled' not in out and '--val-file' not in out


@pytest.mark.skipif(shutil.which('bash') is None, reason='needs bash')
@pytest.mark.parametrize('with_val', [False, True])
def test_loto_script_turns_the_validation_list_off(tmp_path, with_val):
    """Runs a copy of the script with an interpreter that only records its arguments."""
    shutil.copytree(os.path.join(ROOT, 'scripts'), tmp_path / 'scripts')
    data = tmp_path / 'datasets' / 'KFuji_HiddenFruits'
    data.mkdir(parents=True)
    if with_val:
        (data / 'val.txt').write_text('BD04_1\n')
    record, fake = tmp_path / 'calls.txt', tmp_path / 'python'
    fake.write_text(f'#!/bin/sh\necho "$*" >> "{record}"\n')
    fake.chmod(0o755)
    p = subprocess.run(['bash', tmp_path / 'scripts' / 'run_loto.sh'], text=True,
                       env=dict(os.environ, PYTHON=str(fake), SKIP_PREFLIGHT='1'),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
    assert p.returncode == 0, p.stdout
    training = [c for c in record.read_text().splitlines() if 'train_synthetic.py' in c]
    assert len(training) == 3
    for tree, call in zip(TREES, training):
        test_list = f'--test-file datasets/KFuji_HiddenFruits/splits_loto/fold_{tree}/test.txt'
        assert f'{test_list} {"--val-file none " if with_val else ""}--backbone' in call
    assert ('trains with --val-file none' in p.stdout) == with_val


# --- CART -------------------------------------------------------------------------

@pytest.fixture
def prepare(tmp_path, monkeypatch):
    """Run main() of prepare_new_datasets with tmp_path as the code root and small images."""
    monkeypatch.setattr(prepare_new_datasets, '_ROOT', str(tmp_path))
    monkeypatch.setattr(prepare_new_datasets, 'TARGET_H', 6)
    monkeypatch.setattr(prepare_new_datasets, 'TARGET_W', 8)

    def run(*args):
        monkeypatch.setattr(sys, 'argv', ['prepare', '--dataset', *args])
        prepare_new_datasets.main()
    return run


@pytest.fixture
def cart(tmp_path):
    raw = tmp_path / 'datasets' / 'CART_raw' / 'labeled_rgbt_pairs'
    for folder in ('color', 'thermal16', 'annotations'):
        (raw / folder).mkdir(parents=True)
    label = np.ones((6, 8), np.uint8)
    label[0], label[2:4, :2], label[2:4, 4:6], label[5] = 8, 10, 10, 5   # sky, 2 vehicles, road
    Image.fromarray(label).save(raw / 'annotations' / 'f_mask-0.png')
    Image.fromarray(np.full((6, 8), 7, np.uint16)).save(raw / 'thermal16' / 'f_thermal-0.tiff')
    return tmp_path / 'datasets' / 'CART_HR'


def test_cart_writes_no_counts_and_no_times(prepare, cart, capsys):
    prepare('cart')
    out = capsys.readouterr().out
    assert 'No Counts/ written' in out and 'CAUTION: the 4 frames of every sequence are copies of one image' in out
    assert {p.name for p in cart.iterdir() if p.is_dir()} == {'RGB', 'Thermal', 'Label'}


def test_cart_legacy_counts(prepare, cart, capsys):
    prepare('cart', '--legacy-counts')
    assert (cart / 'Counts' / 'f_mask-0.txt').read_text() == '2'      # vehicles and road
    assert 'copies of one image' in capsys.readouterr().out
    # The default must not leave them behind, where the loader would read them
    with pytest.raises(SystemExit, match='Counts exists from an earlier run'):
        prepare('cart')
    prepare('cart', '--legacy-counts')


# --- CitrusFarm -------------------------------------------------------------------

@pytest.fixture
def citrusfarm(tmp_path):
    """Write one sequence with the given frame numbers; returns the output folder."""
    def write(names):
        src = tmp_path / 'datasets' / 'CitrusFarm' / 'CitrusFarm_processed' / 'Thermal'
        src.mkdir(parents=True)
        for i, name in enumerate(names):
            np.save(src / f'{name}.npy', np.full((6, 8), i, np.float32))
        return tmp_path / 'datasets' / 'CitrusFarm_HR'
    return write


@pytest.mark.parametrize('args, step', [((), 0.1), (('--citrusfarm-frame-interval', '0.5'), 0.5)])
def test_citrusfarm_times_follow_the_frame_numbers(prepare, citrusfarm, capsys, args, step):
    numbers = np.array([0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13])
    out = citrusfarm([f'seq_01_frame_{n:05d}' for n in numbers])
    prepare('citrusfarm', *args)
    for start in (0, 4):
        times = np.load(out / 'Times' / f'seq_01_s{start:05d}.npy')
        chosen = numbers[start:start + 8]
        assert times.dtype == np.float32
        np.testing.assert_allclose(times, (chosen - chosen[0]) * step, rtol=1e-6)
        assert np.load(out / 'Thermal' / f'seq_01_s{start:05d}.npy')[:, 0, 0].tolist() == list(
            range(start, start + 8))
    text = capsys.readouterr().out
    assert f'{step:g} s assumed' in text and '1 of 2 sequences skip numbers' in text


@pytest.mark.parametrize('names, message', [
    ([f'plain{i}' for i in range(8)], 'is not named'),
    ([f'seq_01_frame_{i}' for i in range(4, 12)], 'do not increase'),
])
def test_citrusfarm_times_need_frame_numbers(prepare, citrusfarm, names, message):
    out = citrusfarm(names)
    with pytest.raises(ValueError, match=message):
        prepare('citrusfarm')
    assert not out.exists()
    prepare('citrusfarm', '--citrusfarm-no-times')
    assert not (out / 'Times').exists() and len(list((out / 'Thermal').iterdir())) == 1


def test_citrusfarm_refuses_times_of_an_earlier_run(prepare, citrusfarm):
    citrusfarm([f'seq_01_frame_{i:05d}' for i in range(8)])
    prepare('citrusfarm')
    with pytest.raises(SystemExit, match='Times exists from an earlier run'):
        prepare('citrusfarm', '--citrusfarm-no-times')


# --- pretraining ------------------------------------------------------------------

def _flir(root, *keys):
    for key in keys:
        folder = root / f'images_thermal_{key}' / 'data'
        folder.mkdir(parents=True)
        Image.fromarray(np.zeros((6, 8), np.uint8)).save(folder / f'{key}.jpeg')
    return str(root)


@pytest.mark.parametrize('present, split, missing', [('train', 'test', 'val'),
                                                     ('val', 'train', 'train')])
def test_flir_split_without_its_folder(tmp_path, present, split, missing):
    root = _flir(tmp_path, present)
    with pytest.raises(FileNotFoundError, match=f'images_thermal_{missing}'):
        build_flir_dataset(root, split, 4, None, None)
    assert len(build_flir_dataset(root, 'all', 4, None, None)) == 1


def test_flir_splits_that_exist(tmp_path):
    root = _flir(tmp_path, 'train', 'val')
    for split, key in (('train', 'train'), ('test', 'val')):
        assert [os.path.basename(p) for p in build_flir_dataset(root, split, 4, None, None).paths] \
            == [f'{key}.jpeg']


def test_dataset_lists_names_without_a_file(heat_pulse_dir, tmp_path):
    split = tmp_path / 'list.txt'
    split.write_text('gone_0\ntrain_0001\ngone_1\ntrain_0000\n')
    ds = UnlabeledThermalDataset(str(heat_pulse_dir), split_file=str(split))
    assert ds.names == ['train_0001', 'train_0000'] and ds.missing == ['gone_0', 'gone_1']


def _pretrain(tmp_path, data, *args, expect=0):
    return run_tool('tools/pretrain_physics_unlabeled.py', '--data-dir', data, '--epochs', 1,
                    '--batch-size', 2, '--crop-h', 32, '--crop-w', 32, '--num-workers', 0,
                    '--out-ckpt', tmp_path / 'out' / 'p.pth', *args, expect=expect)


def test_pretraining_names_the_missing_samples(heat_pulse_dir, tmp_path):
    data = tmp_path / 'data'
    shutil.copytree(heat_pulse_dir, data)
    present = (data / 'train.txt').read_text().split()
    gone = [f'gone_{i}' for i in range(7)]
    (data / 'train.txt').write_text('\n'.join(gone + present[:2]) + '\n')
    out = _pretrain(tmp_path, data)
    assert '7 of 9 names' in out and 'gone_0, gone_1, gone_2, gone_3, gone_4, ...' in out
    assert 'gone_5' not in out and 'Total samples: 2' in out
    (data / 'train.txt').write_text('\n'.join(gone) + '\n')
    out = _pretrain(tmp_path, data, expect=1)
    assert f'no sample left in {data}' in out


@pytest.mark.parametrize('kind', ['sequences', 'images'])
def test_pretraining_refuses_an_empty_extra_dir(heat_pulse_dir, tmp_path, kind):
    extra = tmp_path / 'extra'
    (extra / ('Thermal' if kind == 'sequences' else 'nested')).mkdir(parents=True)
    (extra / 'train.txt').write_text('')
    out = _pretrain(tmp_path, heat_pulse_dir, '--extra-dirs', extra, '--allow-static-images',
                    expect=1)
    assert ('no sample left in' if kind == 'sequences' else 'no image in') in out
    assert str(extra) in out and not (tmp_path / 'out' / 'p.pth').exists()
