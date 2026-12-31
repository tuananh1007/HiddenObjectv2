"""
Object IoU of every sample of a list, for one checkpoint of tools/train_synthetic.py.

The trainers print one score pooled over all pixels of a split. A statement about scenes or
specimens needs one score for each of them: pooling hides that a gain comes from a single
scene, and pixels of one image are not independent.

The samples are predicted as the trainer predicts its validation and test split: resized to
the training size, frames changed as in training (--time-mode of the run), prediction resized
back to the label. The pooled score printed at the end is therefore the trainer's test score.

A sample without an object has no object IoU; it is listed with "-" and left out of the mean.

Usage (from the code root, HiddenObjectv2/):
    python tools/eval_per_sample.py --ckpt logs/run/ckpt/best.pth \\
        --data-dir datasets/HiddenFruits_HeatPulse --test-file datasets/HiddenFruits_HeatPulse/test.txt \\
        --out-json logs/run/per_sample.json
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from dataloader.thermal_sequence_dataset import ThermalSequenceDataset, ThermalSequenceValPre
from tools.inspect_checkpoint import load_model_for_eval
from tools.metrics import confusion_matrix, metrics_from_confusion


@torch.no_grad()
def per_sample_counts(model, dataset, device, img_size, num_classes=2):
    """{sample name: confusion matrix (label, prediction)} over a dataset."""
    out = {}
    for i in range(len(dataset)):
        s = dataset[i]
        label = s['label'].numpy()
        rgb, thermal = (F.interpolate(s[k][None].to(device), size=img_size, mode='bilinear',
                                      align_corners=False) for k in ('data', 'thermal_seq'))
        with torch.backends.cudnn.flags(benchmark=False):
            logits = model(rgb, thermal, times=s['times'][None].to(device))
        if logits.shape[-2:] != label.shape:
            logits = F.interpolate(logits, size=label.shape, mode='bilinear', align_corners=False)
        out[s['fn']] = confusion_matrix(logits.argmax(1)[0].cpu().numpy(), label, num_classes)
    return out


def summarize(counts):
    """{'object_iou': {name: IoU or None}, 'pooled': {...}} from per_sample_counts()."""
    ious = {}
    for name, cm in counts.items():
        iou = float(metrics_from_confusion(cm)['object_iou'])
        has_object = cm[1].sum() > 0
        ious[name] = iou if has_object and math.isfinite(iou) else None
    pooled = metrics_from_confusion(sum(counts.values()))
    return {'object_iou': ious,
            'pooled': {k: float(pooled[k]) for k in ('miou', 'object_iou')}}


def evaluate(ckpt, data_dir, lists, device=None):
    """{key: summary of its list file} for {key: list file}. Loads the checkpoint once."""
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, cfg = load_model_for_eval(ckpt, device, passes_times=True)
    out = {}
    for key, path in lists.items():
        dataset = ThermalSequenceDataset(
            {'rgb_root': os.path.join(data_dir, 'RGB'),
             'thermal_root': os.path.join(data_dir, 'Thermal'),
             'gt_root': os.path.join(data_dir, 'Label'), 'eval_source': path},
            'val', ThermalSequenceValPre(), cfg['num_frames'],
            frame_interval=cfg['thermal_dt'], time_mode=cfg.get('time_mode') or 'none')
        if len(dataset) == 0:
            raise ValueError(f'{path} lists no samples')
        out[key] = summarize(per_sample_counts(model, dataset, device, tuple(cfg['img_size']),
                                               cfg['num_classes']))
    return out


def main():
    parser = argparse.ArgumentParser(description='Object IoU of every sample, for one checkpoint')
    parser.add_argument('--ckpt', required=True, help='checkpoint of tools/train_synthetic.py')
    parser.add_argument('--data-dir', required=True, help='dataset root')
    parser.add_argument('--test-file', default=None, help='sample list (default: <data-dir>/test.txt)')
    parser.add_argument('--out-json', default=None, help='also write the results here')
    args = parser.parse_args()

    test_file = args.test_file or os.path.join(args.data_dir, 'test.txt')
    result = evaluate(args.ckpt, args.data_dir, {'test': test_file})['test']
    width = max(len(n) for n in result['object_iou'])
    for name, iou in result['object_iou'].items():
        print(f'{name:<{width}}  ' + ('     -' if iou is None else f'{iou:.4f}'))
    values = [v for v in result['object_iou'].values() if v is not None]
    mean = np.mean(values) if values else float('nan')
    print(f'Mean object IoU over {len(values)} samples: {mean:.4f}')
    print(f'Pooled over all pixels: object IoU {result["pooled"]["object_iou"]:.4f}, '
          f'mIoU {result["pooled"]["miou"]:.4f}')
    if args.out_json:
        with open(args.out_json, 'w') as f:
            json.dump(result, f, indent=1)


if __name__ == '__main__':
    main()
