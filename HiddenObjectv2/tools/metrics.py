"""
Segmentation metrics from one confusion matrix, pooled over pixels.

Every number is computed from pixel counts summed over all images, so large and
small images do not get equal weight, and an image without objects needs no
special rule. Pixels labelled 255 are ignored.

mIoU averages the background with the object classes: with 1.5% object pixels a
model that finds nothing still scores about 49%. Report the object IoU first.

    m = SegmentationMetrics(num_classes=2)
    for pred, label in ...:
        m.update(pred, label)
    m.compute()   # {'miou', 'object_iou', 'iou_per_class', 'pixel_accuracy', 'n_pixels'}
"""

import numpy as np

IGNORE_LABEL = 255


def confusion_matrix(pred, label, num_classes=2, ignore_label=IGNORE_LABEL):
    """
    Pixel counts [num_classes, num_classes], int64; row = label, column = prediction.

    pred and label are integer arrays of the same shape. Pixels whose label is
    ignore_label are left out. A class index outside 0..num_classes-1 on any other
    pixel raises ValueError.
    """
    pred, label = np.asarray(pred), np.asarray(label)
    if pred.shape != label.shape:
        raise ValueError(f'prediction {pred.shape} and label {label.shape} differ in shape')
    keep = label != ignore_label
    p, y = pred[keep].astype(np.int64), label[keep].astype(np.int64)
    for what, a in (('prediction', p), ('label', y)):
        if a.size and (a.min() < 0 or a.max() >= num_classes):
            raise ValueError(f'{what} holds class {a.min()}..{a.max()}, '
                             f'expected 0..{num_classes - 1} (or {ignore_label} in the label)')
    return np.bincount(y * num_classes + p, minlength=num_classes ** 2).reshape(
        num_classes, num_classes)


def metrics_from_confusion(cm, object_class=1):
    """
    Metrics of a confusion matrix (rows = label, columns = prediction).

    iou_per_class   TP / (TP + FP + FN); NaN for a class that is neither labelled
                    nor predicted anywhere
    miou            mean of the entries of iou_per_class that are not NaN
    object_iou      iou_per_class[object_class]
    pixel_accuracy  correct pixels / counted pixels
    n_pixels        pixels counted (without the ignored ones)

    Without any counted pixel all ratios are NaN.
    """
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    iou = np.full(len(cm), np.nan)
    np.divide(tp, union, out=iou, where=union > 0)
    seen, total = iou[~np.isnan(iou)], cm.sum()
    return {
        'miou': float(seen.mean()) if seen.size else float('nan'),
        'object_iou': float(iou[object_class]),
        'iou_per_class': [float(v) for v in iou],
        'pixel_accuracy': float(tp.sum() / total) if total else float('nan'),
        'n_pixels': int(total),
    }


def compute_metrics(pred, label, num_classes=2, ignore_label=IGNORE_LABEL, object_class=1):
    """metrics_from_confusion for a single pair of arrays."""
    return metrics_from_confusion(
        confusion_matrix(pred, label, num_classes, ignore_label), object_class)


class SegmentationMetrics:
    """Sums the confusion matrix over images; compute() returns the metrics so far."""

    def __init__(self, num_classes=2, ignore_label=IGNORE_LABEL, object_class=1):
        self.num_classes, self.ignore_label = num_classes, ignore_label
        self.object_class = object_class
        self.cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred, label):
        self.cm += confusion_matrix(pred, label, self.num_classes, self.ignore_label)

    def compute(self):
        return metrics_from_confusion(self.cm, self.object_class)
