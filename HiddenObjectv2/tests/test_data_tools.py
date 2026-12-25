"""Data generation, preparation, and the threshold baselines."""

import json
import os
import shutil
import sys

import numpy as np
import pytest
from PIL import Image

from conftest import run_tool
from tools import eval_trivial_baseline, generate_synthetic_data, prepare_flir_adas_thermal
from tools.metrics import compute_metrics
from tools.prepare_new_datasets import prepare_irtpvc, select_log_spaced_frames
from tools.pretrain_physics_unlabeled import SingleFrameIRDataset
from tools.rescale_thermal_contrast import rescale_thermal


def _files(folder, prefix):
    """{relative path: content} of the per-sample files that start with prefix.

    .npz files are zip archives with a time stamp, so their arrays are compared instead.
    """
    out = {}
    for p in sorted(folder.glob(f'*/{prefix}_*')):
        if p.suffix == '.npz':
            with np.load(p) as z:
                out[f'{p.parent.name}/{p.name}'] = {k: z[k].tobytes() for k in z.files}
        else:
            out[f'{p.parent.name}/{p.name}'] = p.read_bytes()
    return out


def _generate(monkeypatch, out, *args):
    monkeypatch.setattr(sys, 'argv', ['generate', '--out-dir', str(out), '--height', '100',
                                      '--width', '110', '--frames', '3', '--n-train', '2',
                                      '--n-test', '2', *args])
    generate_synthetic_data.main()


# --- generator --------------------------------------------------------------

@pytest.mark.parametrize('mode, interval', [('heat_pulse', 0.1), ('low_contrast', 0.5)])
def test_generator(monkeypatch, tmp_path, mode, interval):
    plain, with_val = tmp_path / 'plain', tmp_path / 'val'
    _generate(monkeypatch, plain, '--mode', mode)
    _generate(monkeypatch, with_val, '--mode', mode, '--n-val', '2')

    # The same seed gives the same samples, with or without a validation split
    for split in ('train', 'test'):
        a, b = _files(plain, split), _files(with_val, split)
        assert len(a) == 2 * 6 and a == b                 # 2 samples in 6 folders
    assert not (plain / 'val.txt').exists()
    names = {s: (with_val / f'{s}.txt').read_text().split() for s in ('train', 'val', 'test')}
    assert names['val'] == ['val_0000', 'val_0001']

    # Three separate random streams: no scene appears twice
    scenes = [np.load(with_val / 'Thermal' / f'{n}.npy').tobytes() for v in names.values() for n in v]
    assert len(set(scenes)) == 6

    for name in sum(names.values(), []):
        times = np.load(with_val / 'Times' / f'{name}.npy')
        assert times.dtype == np.float32
        np.testing.assert_allclose(times, np.arange(3) * interval, rtol=1e-6)
        label = np.array(Image.open(with_val / 'Label' / f'{name}.png'))
        with np.load(with_val / 'Truth' / f'{name}.npz') as truth:
            assert set(truth.files) == {'alpha', 'k', 'T_amb'}
            assert truth['alpha'].shape == truth['k'].shape == label.shape
            assert truth['T_amb'].shape == () and 18 <= truth['T_amb'] <= 24
            for key in ('alpha', 'k'):                    # fruit conducts and cools more slowly
                assert truth[key][label == 1].max() < truth[key][label == 0].min()


def test_generator_refuses_a_stale_validation_split(monkeypatch, tmp_path):
    _generate(monkeypatch, tmp_path, '--n-val', '1')
    with pytest.raises(SystemExit):
        _generate(monkeypatch, tmp_path)


# --- contrast rescaling -------------------------------------------------------

def test_rescaling_carries_times_and_validation_split(heat_pulse_dir, tmp_path):
    dst = tmp_path / 'low'
    for _ in range(2):                                    # a second run replaces the links
        rescale_thermal(str(heat_pulse_dir), str(dst), 0.2, 0.1, 42)
    for name in ('val.txt', 'train.txt', 'test.txt', 'Times/val_0000.npy', 'Label/val_0000.png'):
        assert (dst / name).read_bytes() == (heat_pulse_dir / name).read_bytes()
    assert not (dst / 'Truth').exists()

    # A source without them: nothing to link, and links of an earlier run are removed
    src = tmp_path / 'src'
    shutil.copytree(heat_pulse_dir, src)
    shutil.rmtree(src / 'Times')
    (src / 'val.txt').unlink()
    rescale_thermal(str(src), str(dst), 0.2, 0.1, 42)
    assert not os.path.lexists(dst / 'Times') and not os.path.lexists(dst / 'val.txt')


@pytest.mark.parametrize('absent', ['Counts', 'test.txt'])
def test_rescaling_links_only_what_the_source_has(heat_pulse_dir, tmp_path, absent, capsys):
    src, dst = tmp_path / 'src', tmp_path / 'low'
    shutil.copytree(heat_pulse_dir, src)
    (shutil.rmtree if (src / absent).is_dir() else os.remove)(src / absent)
    dst.mkdir()
    (dst / absent).symlink_to(src / absent)               # dangling, as an earlier version left it
    for _ in range(2):
        rescale_thermal(str(src), str(dst), 0.2, 0.1, 42)
        assert not os.path.lexists(dst / absent)
        assert all(os.path.exists(p) for p in dst.iterdir())
    assert f'not linked: {absent}\n' in capsys.readouterr().out


# --- IRTPVC -----------------------------------------------------------------

@pytest.mark.parametrize('total, n', [(32, 8), (32, 4), (32, 32), (9, 8), (100, 16), (32, 2)])
def test_irtpvc_frame_selection(total, n):
    idx = select_log_spaced_frames(total, n)
    assert len(idx) == n and (np.diff(idx) > 0).all()     # distinct and increasing
    assert idx[0] == 0 and idx[-1] == total - 1           # spans the whole sequence


def test_irtpvc_needs_enough_frames():
    with pytest.raises(ValueError):
        select_log_spaced_frames(6, 8)


def test_irtpvc_writes_the_times_of_the_selected_frames(tmp_path):
    (tmp_path / 'src' / 'Thermal').mkdir(parents=True)
    frames = np.broadcast_to(np.arange(32, dtype=np.float32)[:, None, None], (32, 8, 10))
    np.save(tmp_path / 'src' / 'Thermal' / 'p.npy', frames)
    prepare_irtpvc(str(tmp_path / 'src'), str(tmp_path / 'dst'), num_frames=4, frame_interval=0.5)
    times = np.load(tmp_path / 'dst' / 'Times' / 'p.npy')
    kept = np.load(tmp_path / 'dst' / 'Thermal' / 'p.npy')[:, 0, 0]
    np.testing.assert_allclose(times, kept * 0.5)
    assert times[-1] == 31 * 0.5


# --- FLIR -------------------------------------------------------------------

@pytest.fixture
def flir_index(tmp_path):
    """Small stand-in for FLIR ADAS v2: 6 videos of 9 frames, a person and a car in each."""
    data = tmp_path / 'flir' / 'images_thermal_train' / 'data'
    data.mkdir(parents=True)
    images, annotations = [], []
    for v in range(6):
        for f in range(9):
            name, i = f'video-V{v}-frame-{f * 15:06d}-x.jpg', len(images)
            Image.fromarray(np.full((24, 32), 10 * v + f, np.uint8)).save(data / name)
            images.append({'id': i, 'file_name': f'data/{name}', 'width': 32, 'height': 24})
            annotations += [
                {'id': 2 * i, 'image_id': i, 'category_id': 1, 'bbox': [2, 2, 8, 12]},
                {'id': 2 * i + 1, 'image_id': i, 'category_id': 2, 'bbox': [18, 10, 10, 8]}]
    index = {'images': images, 'annotations': annotations,
             'categories': [{'id': 1, 'name': 'person'}, {'id': 2, 'name': 'car'}]}
    (data.parent / 'coco.json').write_text(json.dumps(index))
    return tmp_path


def _prepare_flir(monkeypatch, root, *args):
    monkeypatch.setattr(sys, 'argv', [
        'prepare', '--flir-root', str(root / 'flir'), '--out-root', str(root / 'out'),
        '--height', '24', '--width', '32', *args])
    prepare_flir_adas_thermal.main()
    videos = {}
    for subset in ('Person', 'Vehicle'):
        for split in ('train', 'test'):
            names = (root / 'out' / f'FLIR_ADAS_{subset}' / f'{split}.txt').read_text().split()
            videos[subset, split] = {n.split('_f')[0] for n in names}
    return videos


def test_flir_video_split_is_disjoint(monkeypatch, flir_index):
    videos = _prepare_flir(monkeypatch, flir_index, '--split-by-video', '--class-specific-labels')
    train = videos['Person', 'train'] | videos['Vehicle', 'train']
    test  = videos['Person', 'test']  | videos['Vehicle', 'test']
    assert train and test and not train & test            # also across the two subsets
    assert len(train | test) == 6

    labels = [np.array(Image.open(flir_index / 'out' / f'FLIR_ADAS_{s}' / 'Label' / 'video-V0_f00000.png'))
              for s in ('Person', 'Vehicle')]
    assert labels[0][5, 5] == 1 and labels[0][12, 22] == 0       # person only
    assert labels[1][5, 5] == 0 and labels[1][12, 22] == 1       # car only


def test_flir_default_split_warns_about_shared_videos(monkeypatch, flir_index, capsys):
    videos = _prepare_flir(monkeypatch, flir_index)
    assert videos['Person', 'train'] & videos['Person', 'test']
    assert 'WARNING: without --split-by-video' in capsys.readouterr().out


def test_flir_video_split_depends_only_on_the_names():
    videos = [f'video-{i}' for i in range(20)]
    chosen = prepare_flir_adas_thermal.split_videos(videos)
    assert len(chosen) == 4 and chosen == prepare_flir_adas_thermal.split_videos(videos[::-1])


# --- pretraining --------------------------------------------------------------

def test_pretraining_refuses_still_images(tmp_path):
    out = run_tool('tools/pretrain_physics_unlabeled.py', '--data-dir', tmp_path,
                   '--dataset-format', 'ir_images', '--out-ckpt', tmp_path / 'p.pth', expect=2)
    assert '--allow-static-images' in out and 'alpha = k = 0' in out


def test_pretraining_refuses_a_still_image_extra_dir(heat_pulse_dir, tmp_path):
    still = tmp_path / 'still'
    still.mkdir()
    out = run_tool('tools/pretrain_physics_unlabeled.py', '--data-dir', heat_pulse_dir,
                   '--extra-dirs', still, '--out-ckpt', tmp_path / 'p.pth', expect=2)
    assert '--allow-static-images' in out and str(still) in out
    assert not (tmp_path / 'p.pth').exists()


def test_pretraining_extra_dir_uses_its_own_train_list(heat_pulse_dir, tmp_path):
    extra = tmp_path / 'extra'
    shutil.copytree(heat_pulse_dir, extra)                # 8 sequences in Thermal/
    (extra / 'train.txt').write_text('train_0002\n')
    out = run_tool('tools/pretrain_physics_unlabeled.py', '--data-dir', heat_pulse_dir,
                   '--extra-dirs', extra, '--split', 'train', '--epochs', 1, '--batch-size', 5,
                   '--crop-h', 32, '--crop-w', 32, '--num-workers', 0,
                   '--out-ckpt', tmp_path / 'p.pth')
    assert f'{extra}  (1 samples)' in out
    assert 'Total samples: 5' in out                      # 4 + 1


def test_pretraining_crops_rgb_and_infrared_alike(tmp_path):
    y, x = np.mgrid[:12, :20].astype(np.uint8)
    for folder, image in (('ir', y * 20 + x), ('rgb', np.stack([y, x, 0 * x + 200], axis=-1))):
        (tmp_path / folder).mkdir()
        Image.fromarray(image).save(tmp_path / folder / 'a.png')
    data = SingleFrameIRDataset(str(tmp_path / 'ir'), rgb_dir=str(tmp_path / 'rgb'), num_frames=2,
                                crop_h=6, crop_w=8, t_min=0.0, t_max=255.0,
                                mean=(0, 0, 0), std=(1, 1, 1))
    np.random.seed(0)
    corners = set()
    for _ in range(20):
        s = data[0]
        row, col, blue = np.rint(s['data'].numpy() * 255).astype(int)
        assert (blue == 200).all()                        # from the RGB file
        assert row.shape == (6, 8)
        np.testing.assert_array_equal(np.rint(s['thermal_seq'].numpy()), [row * 20 + col] * 2)
        corners.add((row[0, 0], col[0, 0]))
    assert len(corners) > 5                               # the window does move


# --- threshold baselines --------------------------------------------------------

def test_threshold_sweep_matches_brute_force():
    rng = np.random.default_rng(0)
    label = rng.integers(0, 2, 400)
    signal = label * 0.8 + rng.normal(size=400)
    signal, label = signal.astype(np.float32), np.where(rng.random(400) < 0.1, 255, label)
    sweep = eval_trivial_baseline.ThresholdSweep(signal.min(), signal.max(), 50)
    sweep.add(signal[:150], label[:150])
    sweep.add(signal[150:], label[150:])
    for sides in (['>'], ['>', '<=']):
        for score in ('miou', 'object_iou'):
            best = sweep.best(both_sides=len(sides) == 2, select_by=score)
            brute = max(compute_metrics((signal.astype(np.float64) > t) == (s == '>'), label)[score]
                        for t in sweep.thresholds for s in sides)
            rule = (signal.astype(np.float64) > best['tau']) == (best['side'] == '>')
            assert compute_metrics(rule, label)[score] == pytest.approx(brute)


def test_one_threshold_solves_a_heat_pulse_scene(heat_pulse_dir, tmp_path):
    out = run_tool('tools/eval_trivial_baseline.py', '--data-dir', heat_pulse_dir, '--extended',
                   '--out-json', tmp_path / 'b.json')
    assert 'Baseline 3: Cooling-rate threshold' in out
    report = json.loads((tmp_path / 'b.json').read_text())
    assert report['n_samples'] == 2
    assert report['baselines']['all_background']['object_iou'] == 0
    assert report['baselines']['single_frame']['object_iou'] > 0.8
    for name, row in report['signals'].items():           # the oracle is the upper bound
        assert row['oracle']['miou'] >= row['train']['miou'] - 1e-9, name
