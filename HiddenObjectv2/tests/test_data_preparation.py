"""Generator border, FLIR times and validation split, CART and tree splits, pretraining input."""

import hashlib
import json
import os
import re
import shutil
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import run_tool
from losses.physics_loss import PDEResidualLoss
from tools import (generate_synthetic_data as generator, make_loto_splits, prepare_flir_adas_thermal,
                   prepare_new_datasets, pretrain_physics_unlabeled as pretrain)
from tools.rescale_thermal_contrast import rescale_thermal


# --- generator border ---------------------------------------------------------

def _residual(thermal, alpha, k, T_amb, times):
    """Squared residual [T-2, H, W] of the physics loss."""
    loss = PDEResidualLoss()
    seq = torch.tensor(thermal, dtype=torch.float64)[None]
    dT_dt = loss._temporal_deriv(seq, torch.tensor(times, dtype=torch.float64)[None])[0].numpy()
    lap = loss._laplacian(seq[0, 1:-1, None])[:, 0].numpy()
    return (dT_dt - alpha * lap + k * (thermal[1:-1].astype(np.float64) - T_amb)) ** 2


def test_generator_laplacian_equals_that_of_the_loss():
    frame = np.random.default_rng(0).normal(25, 3, (9, 13))
    expected = PDEResidualLoss()._laplacian(torch.tensor(frame)[None, None])[0, 0].numpy()
    np.testing.assert_allclose(generator._laplacian(frame), expected, atol=1e-12)
    legacy = generator._laplacian(frame, legacy_border=True)
    np.testing.assert_allclose(legacy[1:-1, 1:-1], expected[1:-1, 1:-1], atol=1e-12)
    assert np.abs(legacy - expected)[0].max() > 1
    assert abs(generator._laplacian(frame).sum()) < 1e-9          # no heat crosses the border


@pytest.mark.parametrize('legacy', [False, True])
def test_true_parameters_fit_at_the_border(legacy):
    """A warm patch on the left edge: its residual there equals that of the next column."""
    y, x = np.mgrid[:60, :80]
    start = 20 + 10 * np.exp(-(x ** 2 + (y - 30) ** 2) / 200)
    alpha, k = np.full((60, 80), 4.0), np.full((60, 80), 2.0)
    seq = generator.simulate_thermal_sequence(alpha, k, start, 20.0, n_frames=6, dt=0.02,
                                              n_substeps=40, noise_std=0, legacy_border=legacy)
    r = _residual(seq, alpha, k, 20.0, np.arange(6) * 0.02)
    ratio = r[:, 1:-1, 0].mean() / r[:, 1:-1, 1].mean()
    assert ratio > 50 if legacy else 0.5 < ratio < 1.5


def test_noise_free_dataset(tmp_path):
    """noise_std=0 changes only the frames, and their residual is not larger at the border."""
    size = dict(H=100, W=110, n_frames=4, verbose=False)
    generator.write_dataset(str(tmp_path / 'noisy'), 'train', 2, **size)
    generator.write_dataset(str(tmp_path / 'clean'), 'train', 2, noise_std=0, **size)
    edge = np.ones((100, 110), bool)
    edge[1:-1, 1:-1] = False
    for name in ('train_0000', 'train_0001'):
        assert ((tmp_path / 'noisy/RGB' / f'{name}.png').read_bytes()
                == (tmp_path / 'clean/RGB' / f'{name}.png').read_bytes())
        clean, noisy = (np.load(tmp_path / d / 'Thermal' / f'{name}.npy') for d in ('clean', 'noisy'))
        assert 0.04 < (noisy - clean).std() < 0.06
        with np.load(tmp_path / 'clean/Truth' / f'{name}.npz') as t:
            r = _residual(clean, t['alpha'], t['k'], t['T_amb'],
                          np.load(tmp_path / 'clean/Times' / f'{name}.npy'))
        assert r[:, edge].mean() < 1.5 * r[:, ~edge].mean()


@pytest.mark.parametrize('mode', ['heat_pulse', 'passive', 'low_contrast'])
def test_legacy_border_equals_the_earlier_update_rule(mode, monkeypatch):
    """--legacy-border against a copy of the Laplacian that earlier versions used."""
    def committed(T, legacy_border):
        assert legacy_border
        lap = np.zeros_like(T)
        lap[1:-1, 1:-1] = (T[:-2, 1:-1] + T[2:, 1:-1] + T[1:-1, :-2] + T[1:-1, 2:]
                           - 4 * T[1:-1, 1:-1])
        lap[0, :], lap[-1, :] = lap[1, :], lap[-2, :]
        lap[:, 0], lap[:, -1] = lap[:, 1], lap[:, -2]
        return lap

    def scene():
        out = generator.generate_scene(H=100, W=110, n_frames=3, mode=mode, legacy_border=True,
                                       rng=np.random.default_rng(3))
        return [hashlib.sha256(np.ascontiguousarray(a)).hexdigest() for a in out[:5]]
    now = scene()
    monkeypatch.setattr(generator, '_laplacian', committed)
    assert now == scene()


# --- FLIR -----------------------------------------------------------------------

@pytest.fixture
def flir_root(tmp_path):
    """Stand-in for FLIR ADAS v2: 10 videos of 6 annotated frames, a person and a car in each."""
    data = tmp_path / 'flir' / 'images_thermal_train' / 'data'
    data.mkdir(parents=True)
    images, annotations = [], []
    for v in range(10):
        for f in range(6):
            name, i = f'video-V{v}-frame-{100 + f * 15:06d}-x.jpg', len(images)
            Image.fromarray(np.full((24, 32), 10 * v + f, np.uint8)).save(data / name)
            images.append({'id': i, 'file_name': f'data/{name}', 'width': 32, 'height': 24})
            annotations += [
                {'id': 2 * i, 'image_id': i, 'category_id': 1, 'bbox': [2, 2, 8, 12]},
                {'id': 2 * i + 1, 'image_id': i, 'category_id': 2, 'bbox': [18, 10, 10, 8]}]
    (data.parent / 'coco.json').write_text(json.dumps({
        'images': images, 'annotations': annotations,
        'categories': [{'id': 1, 'name': 'person'}, {'id': 2, 'name': 'car'}]}))
    return tmp_path / 'flir'


@pytest.fixture
def prepare_flir(monkeypatch, flir_root, tmp_path):
    def run(out, *args):
        monkeypatch.setattr(sys, 'argv', [
            'prepare', '--flir-root', str(flir_root), '--out-root', str(tmp_path / out),
            '--height', '24', '--width', '32', *args])
        prepare_flir_adas_thermal.main()
        return tmp_path / out
    return run


def _videos(root, subset, split):
    path = root / f'FLIR_ADAS_{subset}' / f'{split}.txt'
    return {n.split('_f')[0] for n in path.read_text().split()}


def _tree(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}


def test_flir_times(prepare_flir, capsys):
    out = prepare_flir('default')
    assert 'Times/ written: 0.5 s between' in capsys.readouterr().out
    for subset in ('Person', 'Vehicle'):
        folder = out / f'FLIR_ADAS_{subset}'
        assert ({p.stem for p in (folder / 'Times').iterdir()}
                == {p.stem for p in (folder / 'Thermal').iterdir()})
        for p in (folder / 'Times').iterdir():
            times = np.load(p)
            assert times.dtype == np.float32 and times.tolist() == [0, 0.5, 1.0, 1.5]
    other = prepare_flir('other', '--frame-interval', '0.25')
    assert np.load(next((other / 'FLIR_ADAS_Person' / 'Times').iterdir())).tolist() == [0, .25, .5, .75]

    # --no-times leaves out that folder and changes nothing else
    plain = _tree(prepare_flir('plain', '--no-times'))
    assert plain == {k: v for k, v in _tree(out).items() if '/Times/' not in k}


def test_flir_times_follow_the_frame_numbers():
    times = prepare_flir_adas_thermal.sequence_times([30, 45, 75, 82], 0.5)
    np.testing.assert_allclose(times, [0, 0.5, 1.5, 52 / 30], rtol=1e-6)


def test_flir_validation_videos(prepare_flir):
    without = prepare_flir('without', '--split-by-video')
    out     = prepare_flir('with', '--split-by-video', '--val-fraction', '0.2')
    assert not (without / 'FLIR_ADAS_Person' / 'val.txt').exists()
    parts = {s: _videos(out, 'Person', s) for s in ('train', 'val', 'test')}
    assert [len(parts[s]) for s in ('train', 'val', 'test')] == [6, 2, 2]
    assert len(set.union(*parts.values())) == 10                          # disjoint
    for split, videos in parts.items():
        assert videos == _videos(out, 'Vehicle', split)                   # shared by the subsets
    assert parts['test'] == _videos(without, 'Person', 'test')            # test is not affected
    assert parts['train'] | parts['val'] == _videos(without, 'Person', 'train')


def test_flir_refuses_options_that_make_no_sense(prepare_flir, capsys):
    for args, message in [
            (['--val-fraction', '0.2'], '--val-fraction needs --split-by-video'),
            (['--split-by-video', '--val-fraction', '1'], 'below 1'),
            (['--frame-interval', '0'], 'positive number')]:
        with pytest.raises(SystemExit):
            prepare_flir('bad', *args)
        assert message in capsys.readouterr().err
    with pytest.raises(ValueError, match='one must remain for training'):
        prepare_flir('bad', '--split-by-video', '--val-fraction', '0.9')


def test_flir_refuses_leftovers_of_an_earlier_run(prepare_flir):
    prepare_flir('out', '--split-by-video', '--val-fraction', '0.2')
    with pytest.raises(SystemExit, match='val.txt exists'):
        prepare_flir('out', '--split-by-video')
    with pytest.raises(SystemExit, match='Times exists'):
        prepare_flir('out', '--split-by-video', '--val-fraction', '0.2', '--no-times')


# --- CART -----------------------------------------------------------------------

@pytest.mark.parametrize('listed', [0, 3, 5])
def test_cart_warns_about_the_positional_split(tmp_path, monkeypatch, capsys, listed):
    raw, names = tmp_path / 'raw', [f'2022_flight1_mask-{i:05d}' for i in range(5)]
    for folder in ('color', 'thermal16', 'annotations'):
        (raw / folder).mkdir(parents=True)
    for n in names:
        Image.fromarray(np.full((6, 8), 3, np.uint8)).save(raw / 'annotations' / f'{n}.png')
        Image.fromarray(np.full((6, 8), 7, np.uint16)).save(
            raw / 'thermal16' / f'{n.replace("_mask-", "_thermal-")}.tiff')
    monkeypatch.setattr(prepare_new_datasets, '_ROOT', str(tmp_path))
    monkeypatch.setattr(prepare_new_datasets, 'TARGET_H', 6)
    monkeypatch.setattr(prepare_new_datasets, 'TARGET_W', 8)
    if listed:
        (tmp_path / 'datasets' / 'CART').mkdir(parents=True)
        (tmp_path / 'datasets' / 'CART' / 'train.txt').write_text('\n'.join(names[:listed]))
    prepare_new_datasets.prepare_cart(str(raw), str(tmp_path / 'out'), num_frames=2)
    out = capsys.readouterr().out
    if listed == 5:
        assert 'WARNING' not in out
    else:
        assert f'WARNING: {5 - listed} of 5 samples' in out and 'Neighbouring frames' in out
        assert (tmp_path / 'out' / 'test.txt').read_text().split() == names[4:]


# --- leave-one-tree-out -----------------------------------------------------------

@pytest.fixture
def trees(tmp_path, monkeypatch):
    names = [f'{t}_{i}' for t in ('BD04', 'BD11', 'BD12') for i in range(4)]
    (tmp_path / 'train.txt').write_text('\n'.join(names[::2]) + '\n')
    (tmp_path / 'test.txt').write_text('\n'.join(names[1::2]) + '\n')

    def run(*args):
        monkeypatch.setattr(sys, 'argv', ['loto', '--data-dir', str(tmp_path), *args])
        make_loto_splits.main()
        return {(tree, p.stem): {n.split('_')[0] for n in p.read_text().split()}
                for tree in ('BD04', 'BD11', 'BD12')
                for p in (tmp_path / 'splits_loto' / f'fold_{tree}').iterdir()}
    return run


def test_loto_validation_tree(trees, capsys):
    plain = trees()
    assert set(s for _, s in plain) == {'train', 'test'}
    assert plain['BD04', 'train'] == {'BD11', 'BD12'}
    folds = trees('--n-val-trees', '1')
    assert folds['BD04', 'train'] == {'BD12'} and folds['BD04', 'val'] == {'BD11'}
    assert folds['BD12', 'train'] == {'BD11'} and folds['BD12', 'val'] == {'BD04'}
    for tree in ('BD04', 'BD11', 'BD12'):
        assert folds[tree, 'test'] == plain[tree, 'test'] == {tree}
        assert folds[tree, 'val'] | folds[tree, 'train'] == plain[tree, 'train']
    # Without the option the list, whose tree trains again, does not stay behind
    assert trees() == plain
    assert 'Removed' in capsys.readouterr().out


@pytest.mark.parametrize('n', ['2', '-1'])
def test_loto_needs_a_training_tree(trees, n, tmp_path):
    with pytest.raises(SystemExit):
        trees('--n-val-trees', n)
    assert not (tmp_path / 'splits_loto').exists()


def test_trainer_reads_the_loto_validation_list(heat_pulse_dir, tmp_path):
    data = tmp_path / 'data'
    shutil.copytree(heat_pulse_dir, data)
    (data / 'val.txt').unlink()
    names = {'BD1': 'train_0000', 'BD2': 'train_0001', 'BD3': 'test_0000'}
    for tree, name in names.items():
        for folder, ext in (('RGB', 'png'), ('Thermal', 'npy'), ('Label', 'png'), ('Counts', 'txt'),
                            ('Times', 'npy')):
            shutil.copy(data / folder / f'{name}.{ext}', data / folder / f'{tree}_0.{ext}')
    (data / 'train.txt').write_text('BD1_0\nBD2_0\n')
    (data / 'test.txt').write_text('BD3_0\n')
    run_tool('tools/make_loto_splits.py', '--data-dir', data, '--n-val-trees', 1)
    fold = data / 'splits_loto' / 'fold_BD3'
    out = run_tool('tools/train_synthetic.py', '--data-dir', data, '--train-file', fold / 'train.txt',
                   '--val-file', fold / 'val.txt', '--test-file', fold / 'test.txt',
                   '--stage1-epochs', 1, '--stage2-epochs', 1, '--val-every', 1, '--batch-size', 1,
                   '--num-frames', 4, '--img-h', 64, '--img-w', 80, '--num-workers', 0,
                   '--log-dir', tmp_path / 'log')
    assert f'best.pth by mIoU on {fold / "val.txt"}' in out and 'Test mIoU:' in out


# --- pretraining --------------------------------------------------------------------

def _image(path, value=100):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((40, 48), value, np.uint8)).save(path)


def test_split_all_takes_every_llvip_and_flir_image(tmp_path):
    for i in range(3):
        _image(tmp_path / 'llvip/infrared/train' / f'a{i}.jpg')
        _image(tmp_path / 'flir/images_thermal_train/data' / f'a{i}.jpg')
    for i in range(2):
        _image(tmp_path / 'llvip/infrared/test' / f'b{i}.jpg')
        _image(tmp_path / 'flir/images_thermal_val/data' / f'b{i}.jpg')
    for build, root in ((pretrain.build_llvip_dataset, 'llvip'), (pretrain.build_flir_dataset, 'flir')):
        sizes = {s: len(build(str(tmp_path / root), s, 2, None, None)) for s in ('train', 'test', 'all')}
        assert sizes == {'train': 3, 'test': 2, 'all': 5}
        data = build(str(tmp_path / root), 'all', 2, None, None)
        assert [data[i]['name'] for i in range(5)] == ['a0', 'a1', 'a2', 'b0', 'b1']

    # Only one of the two folders: each image once
    shutil.rmtree(tmp_path / 'flir/images_thermal_val')
    shutil.rmtree(tmp_path / 'llvip/infrared/train')
    assert len(pretrain.build_flir_dataset(str(tmp_path / 'flir'), 'all', 2, None, None)) == 3
    assert len(pretrain.build_llvip_dataset(str(tmp_path / 'llvip'), 'all', 2, None, None)) == 2


@pytest.mark.parametrize('workers', [0, 1])
def test_unreadable_image(tmp_path, workers):
    for i in range(6):
        _image(tmp_path / 'ir' / f'{i}.png', 40 * i)
    good = (tmp_path / 'ir' / '1.png').read_bytes()
    (tmp_path / 'ir' / '1.png').write_bytes(good[:len(good) // 2])     # cut off
    (tmp_path / 'ir' / '2.png').write_bytes(b'not an image')
    args = ['tools/pretrain_physics_unlabeled.py', '--data-dir', tmp_path / 'ir',
            '--dataset-format', 'ir_images', '--allow-static-images', '--epochs', 2,
            '--batch-size', 2, '--num-frames', 3, '--num-workers', workers,
            '--out-ckpt', tmp_path / 'p.pth']
    out = run_tool(*args, expect=1)
    assert re.search(r'UnreadableFileError: .*cannot read .*[12]\.png', out, re.S)
    assert not (tmp_path / 'p.pth').exists()

    out = run_tool(*args, '--skip-unreadable')
    for i in (1, 2):                                                   # each named once
        assert out.count(f'WARNING: cannot read {tmp_path / "ir" / f"{i}.png"}') == 1
    assert out.count('Unreadable files: 2 samples replaced in this epoch, 2 different') == 2


def test_replacement_sample(tmp_path):
    for i in range(4):
        _image(tmp_path / f'{i}.png')
    for i in (0, 3):
        (tmp_path / f'{i}.png').write_bytes(b'')
    data = pretrain.SkipUnreadable(pretrain.SingleFrameIRDataset(str(tmp_path)))
    samples = [data[i] for i in range(4)]
    assert [s['name'] for s in samples] == ['1', '1', '2', '1']
    assert [len(s['unreadable'].splitlines()) for s in samples] == [1, 0, 0, 2]
    for i in (1, 2):
        (tmp_path / f'{i}.png').write_bytes(b'')
    with pytest.raises(RuntimeError, match='none of the 4 samples'):
        data[0]


def test_unreadable_sequence_is_named(heat_pulse_dir, tmp_path):
    data = tmp_path / 'data'
    shutil.copytree(heat_pulse_dir, data)
    first = data / 'Thermal' / 'train_0000.npy'
    first.write_bytes(first.read_bytes()[:500])
    args = ['tools/pretrain_physics_unlabeled.py', '--data-dir', data, '--epochs', 1,
            '--batch-size', 4, '--crop-h', 32, '--crop-w', 32, '--num-workers', 0,
            '--out-ckpt', tmp_path / 'p.pth']
    assert f'cannot read {first}' in run_tool(*args, expect=1)
    assert 'Unreadable files: 1 samples replaced' in run_tool(*args, '--skip-unreadable')


# --- contrast rescaling ---------------------------------------------------------------

def test_rescaling_removes_split_links_the_source_no_longer_has(heat_pulse_dir, tmp_path):
    src, dst = tmp_path / 'src', tmp_path / 'low'
    shutil.copytree(heat_pulse_dir, src)
    for folder in ('splits_loto', 'splits_old'):
        (src / folder).mkdir()
    rescale_thermal(str(src), str(dst), 0.2, 0.1, 42)
    assert (dst / 'splits_loto').is_symlink() and (dst / 'splits_old').is_symlink()
    (src / 'splits_old').rmdir()
    (dst / 'splits_own').mkdir()                          # not a link: stays
    rescale_thermal(str(src), str(dst), 0.2, 0.1, 42)
    assert not os.path.lexists(dst / 'splits_old')
    assert (dst / 'splits_loto').resolve() == (src / 'splits_loto').resolve()
    assert (dst / 'splits_own').is_dir() and not (dst / 'splits_own').is_symlink()
