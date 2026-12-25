"""tools/metrics.py on cases small enough to count by hand."""

import math

import numpy as np
import pytest

from tools.metrics import SegmentationMetrics, compute_metrics, confusion_matrix


def test_hand_counted_case():
    label = np.array([[0, 0, 0, 0], [1, 1, 1, 255]])
    pred  = np.array([[0, 0, 0, 1], [1, 1, 0, 1]])
    assert confusion_matrix(pred, label).tolist() == [[3, 1], [1, 2]]
    m = compute_metrics(pred, label)
    assert m['iou_per_class'] == pytest.approx([3 / 5, 2 / 4])
    assert m['object_iou'] == pytest.approx(0.5)
    assert m['miou'] == pytest.approx(0.55)
    assert m['pixel_accuracy'] == pytest.approx(5 / 7)
    assert m['n_pixels'] == 7


def test_finding_nothing_scores_near_one_half():
    label = np.zeros(1000, int)
    label[:20] = 1
    m = compute_metrics(np.zeros(1000, int), label)
    assert m['object_iou'] == 0
    assert m['miou'] == pytest.approx(0.49)


def test_pooled_over_pixels_not_averaged_over_images():
    m = SegmentationMetrics()
    m.update(np.ones(90, int), np.ones(90, int))       # object IoU 1 on 90 pixels
    m.update(np.zeros(10, int), np.ones(10, int))      # object IoU 0 on 10 pixels
    assert m.compute()['object_iou'] == pytest.approx(0.9)


def test_absent_class_is_left_out():
    m = compute_metrics(np.zeros(5, int), np.zeros(5, int))
    assert math.isnan(m['object_iou']) and m['miou'] == 1.0


def test_only_ignored_pixels():
    m = compute_metrics(np.ones(3, int), np.full(3, 255))
    assert m['n_pixels'] == 0 and math.isnan(m['miou'])


def test_invalid_input_is_refused():
    with pytest.raises(ValueError, match='shape'):
        confusion_matrix(np.zeros(3, int), np.zeros(4, int))
    with pytest.raises(ValueError, match='expected'):
        confusion_matrix(np.zeros(3, int), np.array([0, 1, 2]))


def test_trainer_reports_the_same_numbers():
    from tools.train_synthetic import compute_miou
    rng = np.random.default_rng(0)
    pred, label = rng.integers(0, 2, 500), rng.choice([0, 1, 255], 500)
    miou, per_class = compute_miou(pred, label, 2, return_per_class=True)
    m = compute_metrics(pred, label)
    assert m['miou'] == pytest.approx(miou) and m['iou_per_class'] == pytest.approx(per_class)
