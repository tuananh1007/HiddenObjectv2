"""Frame times and frame controls through the data loader."""

import numpy as np
import pytest
import torch
from PIL import Image

from dataloader.thermal_sequence_dataset import ThermalSequenceDataset, ThermalSequenceValPre

TIMES = np.array([0.0, 1.0, 3.0, 7.0, 15.0], dtype=np.float32)
H, W = 6, 8


@pytest.fixture
def folder(tmp_path):
    """One sample 'a' whose thermal value is the time of the frame."""
    for d in ('RGB', 'Thermal', 'Label', 'Times'):
        (tmp_path / d).mkdir()
    Image.fromarray(np.zeros((H, W, 3), np.uint8)).save(tmp_path / 'RGB' / 'a.png')
    Image.fromarray(np.zeros((H, W), np.uint8)).save(tmp_path / 'Label' / 'a.png')
    np.save(tmp_path / 'Thermal' / 'a.npy', np.broadcast_to(TIMES[:, None, None], (5, H, W)))
    np.save(tmp_path / 'Times' / 'a.npy', TIMES)
    (tmp_path / 'test.txt').write_text('a\n')
    return tmp_path


def _load(folder, num_frames=5, **kwargs):
    setting = {'rgb_root': str(folder / 'RGB'), 'thermal_root': str(folder / 'Thermal'),
               'gt_root': str(folder / 'Label'), 'eval_source': str(folder / 'test.txt')}
    s = ThermalSequenceDataset(setting, 'val', ThermalSequenceValPre(), num_frames, **kwargs)[0]
    assert s['thermal_seq'].shape == (num_frames, H, W) and s['times'].shape == (num_frames,)
    assert s['times'].dtype == torch.float32
    return s['thermal_seq'][:, 0, 0].numpy(), s['times'].numpy()


def test_times_file_is_returned(folder):
    frames, times = _load(folder)
    np.testing.assert_array_equal(times, TIMES)
    np.testing.assert_array_equal(frames, TIMES)


@pytest.mark.parametrize('num_frames', [2, 3, 4, 8])
def test_times_are_resampled_with_the_frames(folder, num_frames):
    frames, times = _load(folder, num_frames)
    np.testing.assert_allclose(frames, times, rtol=1e-6)      # the frame still shows its own time
    assert (np.diff(times) > 0).all() and times[0] == 0 and times[-1] == 15


def test_frame_interval_is_used_without_a_times_file(folder):
    (folder / 'Times' / 'a.npy').unlink()
    np.testing.assert_allclose(_load(folder, frame_interval=0.5)[1], [0, 0.5, 1, 1.5, 2])
    # 3 of 5 frames: every second one, so twice the interval
    np.testing.assert_allclose(_load(folder, 3, frame_interval=0.5)[1], [0, 1, 2])


@pytest.mark.parametrize('bad', [TIMES[:4], TIMES[::-1], np.zeros(5, np.float32)])
def test_bad_times_file_is_refused(folder, bad):
    np.save(folder / 'Times' / 'a.npy', bad)
    with pytest.raises(ValueError, match='a.npy'):
        _load(folder)


def test_time_modes(folder):
    expected = {'none': TIMES, 'reverse': TIMES[::-1], 'repeat_first': np.zeros(5),
                'repeat_mean': np.full(5, TIMES.mean())}
    for mode, frames in expected.items():
        got, times = _load(folder, time_mode=mode)
        np.testing.assert_allclose(got, frames, rtol=1e-6, err_msg=mode)
        np.testing.assert_array_equal(times, TIMES)           # controls keep the time stamps


def test_shuffle_is_a_fixed_permutation(folder):
    got, times = _load(folder, time_mode='shuffle')
    assert sorted(got) == sorted(TIMES) and (got != TIMES).any()
    np.testing.assert_array_equal(times, TIMES)
    np.testing.assert_array_equal(got, _load(folder, time_mode='shuffle')[0])


def test_unknown_time_mode_is_refused(folder):
    with pytest.raises(ValueError, match='time_mode'):
        _load(folder, time_mode='backwards')
