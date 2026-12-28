"""Label 255 in the evaluation tools, their backbone choices, and scores of 1.0000 in logs."""

import importlib
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import ROOT, run_tool
from tools import aggregate_ijcv_results

H, W = 24, 32


@pytest.fixture
def scene():
    """(label without 255, the same with 255 on the left quarter and part of the fruit, a
    prediction with some errors)."""
    rng = np.random.default_rng(0)
    label = np.zeros((H, W), np.uint8)
    label[8:18, 6:22] = 1
    ignored = label.copy()
    ignored[:, :12] = 255
    pred = np.where(rng.random((H, W)) < 0.15, 1 - label, label).astype(np.uint8)
    return label, ignored, pred


class SceneModel(torch.nn.Module):
    """Returns fixed predictions, one per call."""
    model_config = {'thermal_dt': 0.1}

    def __init__(self, preds):
        super().__init__()
        self.preds = list(preds)

    def forward(self, rgb, thermal, times=None):
        pred = torch.from_numpy(self.preds.pop(0).astype(np.int64))
        return torch.nn.functional.one_hot(pred, 2).permute(2, 0, 1)[None].float()


class Scenes(list):
    @property
    def file_names(self):
        return [s['fn'] for s in self]


def make_scenes(*labels):
    rng = np.random.default_rng(1)
    return Scenes({'fn': f's{i}', 'data': torch.zeros(3, H, W), 'times': torch.arange(4.0),
                   'label': torch.from_numpy(label.astype(np.int64)),
                   'thermal_seq': torch.from_numpy(rng.normal(20, 1, (4, H, W)).astype(np.float32))}
                  for i, label in enumerate(labels))


def expected_iou(pred, label, cls):
    keep = label != 255
    p, y = pred[keep] == cls, label[keep] == cls
    return (p & y).sum() / (p | y).sum()


def evaluate(tool, preds, labels, tmp_path):
    """Per-image results of a tool."""
    module = importlib.import_module(f'tools.{tool}')
    model, scenes = SceneModel(preds), make_scenes(*labels)
    if tool == 'eval_flir_detailed':
        return module.evaluate_detailed(model, scenes, tmp_path, 'cpu')
    if tool == 'eval_snr_boundary':
        return module.evaluate_with_snr(model, scenes, tmp_path, 'cpu')
    if tool == 'viz_failure_cases':
        return module.evaluate_all(model, scenes, 'cpu')
    return module.evaluate_all(model, scenes, str(tmp_path), 'cpu')


PER_IMAGE = ['eval_flir_detailed', 'eval_occlusion_analysis', 'eval_snr_boundary',
             'viz_failure_cases']


@pytest.mark.parametrize('tool', PER_IMAGE)
def test_per_image_scores_ignore_255(tool, scene, tmp_path):
    label, ignored, pred = scene
    for y in (label, ignored):
        result, = evaluate(tool, [pred], [y], tmp_path)
        object_iou, bg_iou = expected_iou(pred, y, 1), expected_iou(pred, y, 0)
        assert result['obj_iou'] == pytest.approx(object_iou)
        assert result.get('miou', result.get('model_miou')) == pytest.approx(
            (object_iou + bg_iou) / 2)

    # The prediction on the ignored pixels changes nothing
    other = np.where(ignored == 255, 1 - pred, pred)
    a, = evaluate(tool, [pred], [ignored], tmp_path)
    b, = evaluate(tool, [other], [ignored], tmp_path)
    for key in set(a) - {'pred'}:
        np.testing.assert_equal(a[key], b[key], err_msg=key)       # equal, or both NaN


@pytest.mark.parametrize('tool', PER_IMAGE)
def test_image_without_labelled_pixel_is_left_out(tool, scene, tmp_path, capsys):
    label, _, pred = scene
    results = evaluate(tool, [pred, pred], [np.full((H, W), 255), label], tmp_path)
    assert len(results) == 1 and results[0]['idx'] == 1
    assert 's0: no labelled pixel, left out' in capsys.readouterr().out


def test_snr_and_fruit_fraction_ignore_255(scene, tmp_path):
    _, ignored, pred = scene
    from tools.eval_snr_boundary import compute_sample_snr
    seq = np.where(ignored == 255, 1000.0, np.where(ignored == 1, 23.0, 20.0))[None]
    assert compute_sample_snr(seq, ignored, noise_std=0.5) == pytest.approx(6.0)
    result, = evaluate('eval_snr_boundary', [pred], [ignored], tmp_path)
    assert result['fg_fraction'] == pytest.approx((ignored == 1).sum() / (ignored != 255).sum())


def test_trivial_baseline_range_ignores_255(scene):
    """An extreme value on an ignored pixel must not stretch the threshold sweep."""
    from tools.eval_occlusion_analysis import trivial_baseline_iou
    _, ignored, _ = scene
    seq = np.zeros((2, H, W))
    seq[0] = np.where(ignored == 1, 1.0, 0.0)
    assert trivial_baseline_iou(seq, ignored) == 1.0
    seq[0][ignored == 255] = 1e6
    assert trivial_baseline_iou(seq, ignored) == 1.0


def test_cross_mode_ignores_255(scene, tmp_path):
    from tools import eval_cross_mode
    _, ignored, pred = scene
    miou, per_class = eval_cross_mode.evaluate(SceneModel([pred]), make_scenes(ignored), 'cpu')
    assert per_class['fruit'] == pytest.approx(expected_iou(pred, ignored, 1))
    assert per_class['background'] == pytest.approx(expected_iou(pred, ignored, 0))
    assert miou == pytest.approx(np.mean(list(per_class.values())))
    # A class found nowhere is still printed as 0
    zeros = np.zeros((H, W), np.uint8)
    assert eval_cross_mode.evaluate(SceneModel([zeros]), make_scenes(zeros), 'cpu')[1]['fruit'] == 0

    for folder in ('Thermal', 'Label'):
        (tmp_path / folder).mkdir()
    (tmp_path / 'test.txt').write_text('a\n')
    Image.fromarray(ignored).save(tmp_path / 'Label' / 'a.png')
    frame = np.where(ignored == 255, 1000.0, np.where(ignored == 1, 25.0, 20.0))
    np.save(tmp_path / 'Thermal' / 'a.npy', np.stack([frame, frame]).astype(np.float32))
    assert eval_cross_mode._thermal_contrast_stats(str(tmp_path)) == pytest.approx((5.0, 5.0))


def test_difficulty_split_ignores_255(scene, tmp_path):
    from tools import eval_difficulty_split as tool
    _, ignored, pred = scene
    for folder in ('Thermal', 'Label'):
        (tmp_path / folder).mkdir()
    Image.fromarray(np.where(ignored == 1, 7, ignored).astype(np.uint8)).save(
        tmp_path / 'Label' / 'a.png')
    np.save(tmp_path / 'Thermal' / 'a.npy', np.zeros((2, H, W), np.float32))
    label = tool.load_sample(str(tmp_path), 'a')[2]
    assert (label == ignored).all()                  # 7 counts as fruit, 255 stays apart
    miou, per_class = tool.compute_iou_per_class(pred, label)
    assert per_class == pytest.approx([expected_iou(pred, ignored, c) for c in (0, 1)])

    cooling = np.where(ignored == 255, 1e6, ignored).astype(np.float64)
    tau, best = tool.sweep_global_threshold(cooling.ravel(), label.ravel(), 50)
    assert best == 1.0 and 0 <= tau < 1


def test_sample_figures_ignore_255(scene):
    from tools.generate_hiddenfruit_viz import per_sample_iou
    _, ignored, pred = scene
    assert per_sample_iou(pred, ignored) == pytest.approx(expected_iou(pred, ignored, 1))


# --- eval.py ------------------------------------------------------------------------

def test_structure_and_f_measure_ignore_255(scene):
    from eval import structure_measure, weighted_f_measure
    label, ignored, pred = scene
    valid = ignored != 255
    gt = (ignored == 1).astype(np.float32)
    pred = pred.astype(np.float32)
    flipped = np.where(valid, pred, 1 - pred)
    for score in (structure_measure, weighted_f_measure):
        assert score(pred, gt, valid=valid) == score(flipped, gt, valid=valid)
        # Everything labelled: the same number, to the last bit, as without the argument
        assert score(pred, label, valid=np.ones((H, W), bool)) == score(pred, label)
    # A perfect prediction reaches the structure measure of a fully labelled image
    assert structure_measure(gt, gt, valid=valid) == pytest.approx(structure_measure(gt, gt),
                                                                   abs=1e-4)


def test_measures_without_visible_fruit():
    """Fruit predicted on ignored pixels only, and no fruit elsewhere: nothing is wrong."""
    from eval import structure_measure, weighted_f_measure
    gt, pred = np.zeros((H, W)), np.zeros((H, W))
    valid = np.ones((H, W), bool)
    valid[:4], pred[:4] = False, 1
    assert structure_measure(pred, gt, valid=valid) == 1.0
    assert weighted_f_measure(pred, gt, valid=valid) == 1.0


# --- options, warnings, aggregation ----------------------------------------------------

@pytest.mark.parametrize('tool', ['eval_adversarial', 'eval_cross_material', 'eval_cross_mode',
                                  'eval_cross_species', 'eval_flir_detailed',
                                  'eval_occlusion_analysis', 'eval_snr_boundary', 'eval_tta',
                                  'export_edge'])
def test_vmamba_base_is_refused(tool, monkeypatch, capsys):
    module = importlib.import_module(f'tools.{tool}')
    monkeypatch.setattr(sys, 'argv', [tool, '--backbone', 'vmamba_base'])
    with pytest.raises(SystemExit):
        module.main()
    message = capsys.readouterr().err
    assert "invalid choice: 'vmamba_base'" in message and 'vmamba_small' in message


def test_cross_mode_compiles_without_warnings():
    source = (Path(ROOT) / 'tools' / 'eval_cross_mode.py').read_text(encoding='utf-8')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        compile(source, 'eval_cross_mode.py', 'exec')
    assert 'Train mode  \\  Eval mode' in importlib.import_module('tools.eval_cross_mode').__doc__


@pytest.mark.parametrize('line, percent', [
    ('  Best mIoU:     1.0000  @ global epoch 3  (IoU_fruit=1.0000, test split)', 100.0),
    ('      *** New best mIoU=1.0000  saved', 100.0),
    ('  Best mIoU : 1.0000  @ epoch 3', 100.0),
    ('Training complete. Best mIoU = 0.9999 @ epoch 3.', 99.99),
    ('  Best mIoU:     0.0000  @ global epoch 0', 0.0),
    ('Best mIoU: 61.5 %', 61.5), ('Best mIoU: 61.5', 61.5), ('Best mIoU: 1.0%', 1.0)])
def test_best_miou_is_converted_to_percent(tmp_path, line, percent):
    (tmp_path / 'train.log').write_text(line + '\n')
    assert aggregate_ijcv_results.parse_train_log(str(tmp_path))['miou'] == pytest.approx(percent)


def test_evaluation_tools_agree_on_a_dataset_with_255(tmp_path, heat_pulse_dir, trained_run):
    """The commands run on labels with 255, and two of them print the same class scores."""
    import shutil
    data = tmp_path / 'data'
    shutil.copytree(heat_pulse_dir, data)
    for name in (data / 'test.txt').read_text().split():
        path = data / 'Label' / f'{name}.png'
        label = np.array(Image.open(path))
        label[:, :60] = 255
        Image.fromarray(label).save(path)
    args = ['--ckpt', trained_run[0] / 'ckpt' / 'best.pth', '--data-dir', data,
            '--backbone', 'stub', '--num-frames', 4, '--img-h', 120, '--img-w', 160]
    text = run_tool('tools/eval_cross_mode.py', *args)
    scores = {line.split(':')[0].strip(): float(line.split(':')[1])
              for line in text.splitlines() if line.startswith(('mIoU', '  background', '  fruit'))}
    assert scores['mIoU'] == pytest.approx((scores['background'] + scores['fruit']) / 2, abs=1e-4)
    out = run_tool('tools/eval_cross_material.py', *args)
    # The first tool prints 4 decimals; a rounded string need not appear in the other output
    result = next(line for line in out.splitlines() if line.startswith('RESULT'))
    assert float(result.split('mIoU=')[1].split()[0]) == pytest.approx(scores['mIoU'], abs=1e-4)


@pytest.mark.parametrize('tool, key', [('eval_cross_material', 'mean_obj_IoU'),
                                       ('eval_cross_species', 'mean_fruit_IoU')])
def test_mean_object_iou_per_image_ignores_255(tool, key, scene):
    label, ignored, pred = scene
    module = importlib.import_module(f'tools.{tool}')
    for y in (label, ignored):
        result = module.evaluate(SceneModel([pred]), make_scenes(y), 'cpu')
        assert result[key] == pytest.approx(expected_iou(pred, y, 1))
    # The prediction on the ignored pixels changes nothing
    other = np.where(ignored == 255, 1 - pred, pred)
    assert (module.evaluate(SceneModel([other]), make_scenes(ignored), 'cpu')
            == module.evaluate(SceneModel([pred]), make_scenes(ignored), 'cpu'))


@pytest.mark.parametrize('tool, key', [('eval_cross_material', 'mean_obj_IoU'),
                                       ('eval_cross_species', 'mean_fruit_IoU')])
def test_cross_tools_leave_out_an_image_without_labelled_pixel(tool, key, scene, capsys):
    label, _, pred = scene
    module = importlib.import_module(f'tools.{tool}')
    alone = module.evaluate(SceneModel([pred]), make_scenes(label), 'cpu')
    both = module.evaluate(SceneModel([pred]), make_scenes(np.full((H, W), 255), label), 'cpu')
    assert 's0: no labelled pixel, left out' in capsys.readouterr().out
    assert both == alone and both['detection_rate'] == 1.0
    with pytest.raises(ValueError, match='labelled pixel'):
        module.evaluate(SceneModel([]), make_scenes(np.full((H, W), 255)), 'cpu')
