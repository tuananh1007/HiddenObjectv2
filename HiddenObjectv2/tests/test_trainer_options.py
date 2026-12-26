"""Options of tools/train_synthetic.py for random crops and rescaling (--count-follows-crop,
--scale-aware-pde), the validation list, and the note on image sizes."""

import math
import re
import shutil

import numpy as np
import pytest
import torch
from PIL import Image

from dataloader.thermal_sequence_dataset import (
    ThermalSequenceDataset, ThermalSequenceTrainPre, ThermalSequenceValPre)
from losses.physics_loss import PDEResidualLoss
from tools import train_synthetic
from tools.train_synthetic import SyntheticModel, build_model_from_checkpoint

H, W = 50, 70


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

@pytest.fixture
def folder(tmp_path):
    """Samples 'fruit' (count 6), 'uncounted' (no count file) and 'empty' (count 3, no fruit)."""
    for sub in ('RGB', 'Thermal', 'Label', 'Counts'):
        (tmp_path / sub).mkdir()
    rng = np.random.RandomState(0)
    label = np.zeros((H, W), np.uint8)
    label[5:20, 8:30] = 1
    label[35:45, 50:66] = 2
    label[22:30] = 255                                  # not labelled: no object pixels
    for name, lab, count in (('fruit', label, 6), ('uncounted', label, None),
                             ('empty', np.where(label == 255, label, 0), 3)):
        Image.fromarray(rng.randint(0, 255, (H, W, 3), np.uint8)).save(tmp_path / 'RGB' / f'{name}.png')
        Image.fromarray(lab.astype(np.uint8)).save(tmp_path / 'Label' / f'{name}.png')
        np.save(tmp_path / 'Thermal' / f'{name}.npy', rng.rand(4, H, W).astype(np.float32))
        if count is not None:
            (tmp_path / 'Counts' / f'{name}.txt').write_text(str(count))
    (tmp_path / 'list.txt').write_text('fruit\nuncounted\nempty\n')
    return tmp_path


def _dataset(folder, crop, preprocess=None, scales=None, **kwargs):
    setting = {'rgb_root': folder / 'RGB', 'thermal_root': folder / 'Thermal',
               'gt_root': folder / 'Label', 'count_root': folder / 'Counts',
               'train_source': folder / 'list.txt', 'eval_source': folder / 'list.txt'}
    preprocess = preprocess or ThermalSequenceTrainPre(*crop, scale_range=scales)
    return ThermalSequenceDataset(setting, 'train', preprocess, num_frames=4, **kwargs)


def _get(dataset, index, seed):
    np.random.seed(seed)
    return dataset[index]


def _object_pixels(label):
    label = np.asarray(label)
    return int(((label != 0) & (label != 255)).sum())


def test_count_follows_the_crop(folder):
    stored = Image.open(folder / 'Label' / 'fruit.png')
    seen = set()
    for scale in (0.75, 1.0, 1.25):
        whole = _object_pixels(stored.resize((int(W * scale), int(H * scale)), Image.NEAREST))
        dataset = _dataset(folder, (24, 32), scales=[scale], count_follows_crop=True)
        for seed in range(12):
            sample = _get(dataset, 0, seed)
            expected = 6 * _object_pixels(sample['label']) / whole
            assert sample['count_gt'].item() == pytest.approx(expected, rel=1e-6)
            assert sample['count_gt'].dtype == torch.float32
            seen.add(round(expected, 3))
    assert min(seen) < 2 and len(seen) > 10              # the crops really differ

    whole_image = _dataset(folder, (H, W), scales=[1.0], count_follows_crop=True)
    assert _get(whole_image, 0, 0)['count_gt'] == 6


def test_counts_that_do_not_follow_the_crop(folder):
    dataset = _dataset(folder, (24, 32), count_follows_crop=True)
    for seed in range(6):
        assert _get(dataset, 1, seed)['count_gt'] == -1   # no count available
        assert _get(dataset, 2, seed)['count_gt'] == 3    # no object pixels to compare


def test_options_change_nothing_else(folder):
    plain   = _dataset(folder, (24, 32))
    options = _dataset(folder, (24, 32), count_follows_crop=True, return_pixel_size=True)
    for seed in range(6):
        a, b = _get(plain, 0, seed), _get(options, 0, seed)
        assert a['count_gt'] == 6 and set(b) - set(a) == {'pixel_size'}
        for key in ('data', 'thermal_seq', 'times', 'label', 'T_amb'):
            assert torch.equal(a[key], b[key]), key


@pytest.mark.parametrize('scale', [0.75, 1.0, 1.25])
def test_loader_reports_the_pixel_size(folder, scale):
    sample = _get(_dataset(folder, (24, 32), scales=[scale], return_pixel_size=True), 0, 0)
    # 50 * 0.75 = 37.5 is cut to 37 rows, so the exact spacing is not 1 / 0.75
    expected = [H / int(H * scale), W / int(W * scale)]
    assert sample['pixel_size'].tolist() == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize('option', ['count_follows_crop', 'return_pixel_size'])
def test_options_need_a_preprocess_that_reports_its_geometry(folder, option):
    with pytest.raises(ValueError, match='geometry'):
        _dataset(folder, None, preprocess=ThermalSequenceValPre(), **{option: True})


# ---------------------------------------------------------------------------
# Physics loss
# ---------------------------------------------------------------------------

ALPHA, K, T_AMB = 30.0, 0.5, 21.0


def _field(height, width):
    """A cosine pattern on a 120x160 image that decays by diffusion (ALPHA in pixels² of that
    image per second) and cooling, sampled on height x width pixels.
    Returns (sequence, times, pixel size)."""
    spacing = (120 / height, 160 / width)
    ky, kx = 3 * math.pi / 120, 4 * math.pi / 160
    y = torch.cos(ky * spacing[0] * (torch.arange(height, dtype=torch.float64) + 0.5))
    x = torch.cos(kx * spacing[1] * (torch.arange(width, dtype=torch.float64) + 0.5))
    t = torch.linspace(0, 1, 11, dtype=torch.float64)
    decay = torch.exp(-(ALPHA * (ky ** 2 + kx ** 2) + K) * t)
    seq = T_AMB + 10 * decay[None, :, None, None] * (y[:, None] * x)[None, None]
    return seq, t, torch.tensor([spacing], dtype=torch.float64)


def _pde(seq, times, pixel_size, alpha=ALPHA, dx=1.0):
    maps = [torch.full((1, 1, *seq.shape[-2:]), v, dtype=torch.float64) for v in (alpha, K)]
    ambient = torch.full((1, 1, 1, 1), T_AMB, dtype=torch.float64)
    return PDEResidualLoss(dx=dx).double()(seq, *maps, ambient, times=times,
                                           pixel_size=pixel_size)[1]['pde']


@pytest.mark.parametrize('height, width', [(90, 120), (120, 160), (150, 200), (90, 160)])
def test_true_diffusivity_fits_at_every_scale(height, width):
    seq, t, pixel_size = _field(height, width)
    conduction = _pde(seq, t, pixel_size, alpha=0.0)      # mean squared conduction term
    assert _pde(seq, t, pixel_size) < 1e-4 * conduction
    without = _pde(seq, t, None)
    if (height, width) == (120, 160):
        assert without < 1e-4 * conduction
    else:
        assert without > 1e-2 * conduction
    # dx is the size of a source pixel
    assert _pde(seq, t, pixel_size / 2, dx=2.0) == pytest.approx(_pde(seq, t, pixel_size), rel=1e-6)


def test_each_sample_of_a_batch_has_its_own_pixel_size():
    loss  = PDEResidualLoss()
    torch.manual_seed(0)
    seq   = torch.randn(3, 5, 9, 11)
    alpha, k = torch.rand(3, 1, 9, 11), torch.rand(3, 1, 9, 11)
    size  = torch.tensor([[1.0, 1.0], [1.3, 0.8], [0.8, 0.8]])
    ambient = torch.zeros(3, 1, 1, 1)
    batch = loss(seq, alpha, k, ambient, pixel_size=size)[1]['pde']
    one = [loss(seq[i:i+1], alpha[i:i+1], k[i:i+1], ambient[i:i+1], pixel_size=size[i:i+1])[1]['pde']
           for i in range(3)]
    assert batch == pytest.approx(sum(one) / 3, rel=1e-5) and len(set(one)) == 3
    # Pixels of size 1 are the default
    assert one[0] == pytest.approx(loss(seq[:1], alpha[:1], k[:1], ambient[:1])[1]['pde'], rel=1e-5)


@pytest.mark.parametrize('bad', [[1.0, 1.0], [[1.0, 0.0]], [[1.0, -1.0]], [[float('nan'), 1.0]],
                                 [[1.0, 1.0], [1.0, 1.0]]])
def test_bad_pixel_sizes_are_refused(bad):
    maps = torch.ones(1, 1, 6, 6)
    with pytest.raises(ValueError, match='pixel_size'):
        PDEResidualLoss()(torch.rand(1, 4, 6, 6), maps, maps, pixel_size=torch.tensor(bad))


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

SMALL = ('--stage1-epochs', 1, '--stage2-epochs', 1, '--batch-size', 2, '--num-workers', 0)


@pytest.mark.parametrize('options', [False, True])
def test_trainer_passes_and_records_the_options(monkeypatch, run_main, capsys, heat_pulse_dir,
                                                tmp_path, options):
    sizes, counts = [], []
    loss_forward, model_forward = PDEResidualLoss.forward, SyntheticModel.forward

    def loss_spy(self, *args, **kwargs):
        sizes.append(kwargs.get('pixel_size'))
        return loss_forward(self, *args, **kwargs)

    def model_spy(self, *args, count_gt=None, **kwargs):
        if count_gt is not None:
            counts.extend(count_gt.tolist())
        return model_forward(self, *args, count_gt=count_gt, **kwargs)

    monkeypatch.setattr(PDEResidualLoss, 'forward', loss_spy)
    monkeypatch.setattr(SyntheticModel, 'forward', model_spy)
    run_main(train_synthetic, '--data-dir', heat_pulse_dir, *SMALL, '--img-h', 32, '--img-w', 48,
             '--log-dir', tmp_path, *(['--count-follows-crop', '--scale-aware-pde'] if options else []))
    out = capsys.readouterr().out
    assert len(sizes) == 4 and len(counts) == 4           # two batches in each stage
    if options:
        allowed = [pytest.approx(1 / s, abs=1e-6) for s in (0.75, 1.0, 1.25)]
        assert all(size.shape == (2, 2) for size in sizes)
        assert all(value in allowed for size in sizes for value in size.flatten().tolist())
        assert any(count != int(count) or count == 0 for count in counts)
    else:
        assert sizes == [None] * 4
        assert all(count == int(count) and count > 0 for count in counts)
    assert ('Count target:' in out) == ('Physics loss: pixel size' in out) == options

    for name in ('s1_epoch_001.pth', 's2_epoch_001.pth', 'best.pth'):
        ckpt = torch.load(str(tmp_path / 'ckpt' / name), map_location='cpu')
        assert ckpt['scale_aware_pde'] is options and ckpt['count_follows_crop'] is options
    build_model_from_checkpoint(ckpt)


@pytest.mark.parametrize('stored, option', [(None, False), (None, True), (True, True), (True, False)])
def test_stage2_only_warns_about_another_unit_of_alpha(run_main, capsys, heat_pulse_dir, tmp_path,
                                                       stored, option):
    torch.manual_seed(0)
    ckpt = {'model_state': SyntheticModel(img_size=(32, 48)).state_dict()}
    if stored is not None:                                # older files have no such entry
        ckpt['scale_aware_pde'] = stored
    torch.save(ckpt, tmp_path / 's1.pth')
    run_main(train_synthetic, '--data-dir', heat_pulse_dir, '--stage2-only', tmp_path / 's1.pth',
             '--stage2-epochs', 0, '--num-workers', 0, '--img-h', 32, '--img-w', 48,
             '--log-dir', tmp_path / 'run', *(['--scale-aware-pde'] if option else []))
    assert ('--scale-aware-pde and' in capsys.readouterr().out) == (bool(stored) != option)


@pytest.mark.parametrize('height, width, factors', [
    (120, 160, None), (60, 160, ('0.5', '1')), (48, 64, ('0.4', '0.4'))])
def test_note_on_the_scale_of_validation(run_main, capsys, heat_pulse_dir, tmp_path, height, width,
                                         factors):
    run_main(train_synthetic, '--data-dir', heat_pulse_dir, '--stage1-epochs', 0,
             '--stage2-epochs', 0, '--num-workers', 0, '--img-h', height, '--img-w', width,
             '--log-dir', tmp_path)
    found = re.findall(rf'first training image is 120x160, not {height}x{width}.*'
                       r'factor of (\S+) in height and (\S+) in width', capsys.readouterr().out)
    assert found == ([factors] if factors else [])


@pytest.mark.parametrize('split', ['train', 'test'])
def test_overlapping_validation_list_is_refused(run_main, heat_pulse_dir, tmp_path, split):
    names = [(heat_pulse_dir / f'{s}.txt').read_text().split()[0] for s in ('val', split)]
    (tmp_path / 'mine.txt').write_text('\n'.join(names) + '\n')
    # The list given with --train-file or --test-file counts, not the one of the dataset
    shutil.copy(heat_pulse_dir / f'{split}.txt', tmp_path / 'other.txt')
    args = ('--data-dir', heat_pulse_dir, *SMALL, '--val-file', tmp_path / 'mine.txt',
            '--log-dir', tmp_path / 'run')
    for extra, listed in (((), f'{split}.txt'), ((f'--{split}-file', tmp_path / 'other.txt'), 'other.txt')):
        with pytest.raises(ValueError, match=rf'1 of 2 samples .*{listed} \(for example {names[1]}\)'
                                             r'.*--val-file none'):
            run_main(train_synthetic, *args, *extra)
    assert not (tmp_path / 'run').exists()


def test_empty_validation_list_is_refused(run_main, heat_pulse_dir, tmp_path):
    (tmp_path / 'mine.txt').write_text('\n')
    with pytest.raises(ValueError, match='is empty'):
        run_main(train_synthetic, '--data-dir', heat_pulse_dir, *SMALL,
                 '--val-file', tmp_path / 'mine.txt', '--log-dir', tmp_path / 'run')


def test_val_file_none_selects_on_the_test_split(run_main, capsys, heat_pulse_dir, tmp_path):
    assert (heat_pulse_dir / 'val.txt').exists()
    run_main(train_synthetic, '--data-dir', heat_pulse_dir, *SMALL, '--img-h', 32, '--img-w', 48,
             '--val-file', 'none', '--log-dir', tmp_path)
    out = capsys.readouterr().out
    assert 'WARNING: no validation split (--val-file none): the test split selects' in out
    assert 'test split)' in out and 'Test mIoU:' not in out and 'Test samples' not in out
