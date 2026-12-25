"""
Frame-order and single-frame controls on a trained checkpoint.

Does the model use time? Every test sample is predicted once with its frames as
recorded (identity) and once per control. The RGB image and the frame times stay the
same, so the model is always told that the frames are in order:

  identity      frames as recorded
  reverse       last frame first
  shuffle       fixed permutation per sample, never the identity (the same one as
                --time-mode shuffle of the trainer)
  repeat_first  first frame T times       repeat_last  last frame T times
  repeat_mean   time-mean frame T times
  demean_time   time mean removed at every pixel, the sequence mean added back:
                only the change over time is left

Reported per control: object IoU, mIoU, the share of all predicted pixels that differ
from the identity run, and the largest change of any logit.

Reading the table:
  - reverse and shuffle change no pixel: the prediction does not depend on frame order,
    whatever the weights. This is always so for --thermal-encoder per_frame; the logits
    then differ by rounding only.
  - repeat_mean keeps the object IoU: the average frame is enough for the model.
  - demean_time collapses: the model reads absolute temperature, not its change.
  - reverse or shuffle lowers the object IoU: the model is sensitive to order. That
    order helps needs a second test: training with --time-mode shuffle.

Usage:
    python tools/eval_time_controls.py --ckpt logs/run/ckpt/best.pth \\
        --data-dir datasets/HiddenFruits_HeatPulse --out-json logs/time_controls.json

The model settings come from the checkpoint. A checkpoint without model_config also
needs --backbone (if it is a VMamba model), --num-frames, --img-h and --img-w.
"""

import os
import sys
import json
import math
import zlib
import argparse

import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from dataloader.thermal_sequence_dataset import ThermalSequenceDataset, ThermalSequenceValPre
from tools.inspect_checkpoint import load_model_for_eval
from tools.metrics import SegmentationMetrics

CONTROLS = ('identity', 'reverse', 'shuffle', 'repeat_first', 'repeat_last',
            'repeat_mean', 'demean_time')


def apply_control(x, control, name=''):
    """Apply one control to a thermal sequence x [1, T, H, W]; name seeds the shuffle."""
    T = x.shape[1]
    if control == 'identity':
        return x
    if control == 'reverse':
        return x.flip(1)
    if control == 'shuffle':
        if T < 2:
            raise ValueError('shuffle needs at least 2 frames')
        rng = np.random.RandomState(zlib.crc32(name.encode('utf-8')))
        perm = rng.permutation(T)
        while (perm == np.arange(T)).all():
            perm = rng.permutation(T)
        return x[:, torch.as_tensor(perm, device=x.device)]
    mean = x.mean(dim=1, keepdim=True)
    if control == 'demean_time':
        return x - mean + x.mean()
    frame = {'repeat_first': x[:, :1], 'repeat_last': x[:, -1:], 'repeat_mean': mean}[control]
    return frame.expand(-1, T, -1, -1).clone()


@torch.no_grad()
def run_controls(model, dataset, device, img_size, num_classes=2):
    """{control: metrics plus 'pixels_changed' and 'max_logit_change'} over a dataset."""
    metrics = {c: SegmentationMetrics(num_classes) for c in CONTROLS}
    changed = dict.fromkeys(CONTROLS, 0)
    max_change = dict.fromkeys(CONTROLS, 0.0)
    n_pixels = 0

    for i in range(len(dataset)):
        s = dataset[i]
        label = s['label'].numpy()
        times = s['times'][None].to(device)
        # Same input size as validation in train_synthetic.py
        rgb, therm = (F.interpolate(s[k][None].to(device), size=img_size,
                                    mode='bilinear', align_corners=False)
                      for k in ('data', 'thermal_seq'))
        n_pixels += label.size
        for c in CONTROLS:
            # Deterministic kernels, so that a changed pixel is due to the control
            with torch.backends.cudnn.flags(benchmark=False, deterministic=True):
                logits = model(rgb, apply_control(therm, c, s['fn']), times=times)
            pred = F.interpolate(logits, size=label.shape, mode='bilinear',
                                 align_corners=False).argmax(1)[0].cpu().numpy()
            if c == 'identity':
                base_pred, base_logits = pred, logits
            metrics[c].update(pred, label)
            changed[c] += int((pred != base_pred).sum())
            max_change[c] = max(max_change[c], (logits - base_logits).abs().max().item())

    return {c: dict(metrics[c].compute(), pixels_changed=changed[c] / n_pixels,
                    n_pixels_changed=changed[c], max_logit_change=max_change[c])
            for c in CONTROLS}


def _json_safe(v):
    """NaN is not valid JSON: write it as null."""
    if isinstance(v, dict):
        return {k: _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    return None if isinstance(v, float) and math.isnan(v) else v


def main():
    parser = argparse.ArgumentParser(
        description='Frame-order and single-frame controls on a trained checkpoint')
    parser.add_argument('--ckpt', required=True, help='checkpoint of tools/train_synthetic.py')
    parser.add_argument('--data-dir', required=True, help='dataset root')
    parser.add_argument('--test-file', default=None,
                        help='sample list (default: <data-dir>/test.txt)')
    parser.add_argument('--backbone', default=None,
                        choices=['stub', 'vmamba_tiny', 'vmamba_small'],
                        help='default: from the checkpoint')
    parser.add_argument('--num-frames', type=int, default=None,
                        help='default: from the checkpoint')
    parser.add_argument('--img-h', type=int, default=None, help='default: from the checkpoint')
    parser.add_argument('--img-w', type=int, default=None, help='default: from the checkpoint')
    parser.add_argument('--thermal-dt', type=float, default=None,
                        help='seconds between frames for samples without a Times/ file '
                             '(default: from the checkpoint)')
    parser.add_argument('--zero-gamma', action='store_true',
                        help='set the count-guided gate scalar to zero first')
    parser.add_argument('--out-json', default=None, help='also write the results here')
    args = parser.parse_args()

    if (args.img_h is None) != (args.img_w is None):
        parser.error('give both --img-h and --img-w, or neither')
    data_dir, ckpt_path = (p if os.path.isabs(p) else os.path.join(_ROOT, p)
                           for p in (args.data_dir, args.ckpt))
    test_file = args.test_file or os.path.join(data_dir, 'test.txt')
    if not os.path.isabs(test_file):
        test_file = os.path.join(_ROOT, test_file)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, cfg = load_model_for_eval(
        ckpt_path, device, passes_times=True, backbone_type=args.backbone,
        num_frames=args.num_frames, thermal_dt=args.thermal_dt,
        img_size=None if args.img_h is None else (args.img_h, args.img_w))
    if cfg['num_frames'] < 2:
        parser.error('the controls need a model with at least 2 frames')
    if args.zero_gamma:
        model.count_guided_attn.gamma.data.zero_()

    dataset = ThermalSequenceDataset(
        {'rgb_root': os.path.join(data_dir, 'RGB'),
         'thermal_root': os.path.join(data_dir, 'Thermal'),
         'gt_root': os.path.join(data_dir, 'Label'),
         'eval_source': test_file},
        'val', ThermalSequenceValPre(), cfg['num_frames'], frame_interval=cfg['thermal_dt'])
    if len(dataset) == 0:
        parser.error(f'{test_file} lists no samples')

    results = run_controls(model, dataset, device, tuple(cfg['img_size']), cfg['num_classes'])

    print(f'\nTime controls: {ckpt_path}')
    print(f'Data: {test_file} ({len(dataset)} samples)   thermal encoder: '
          f'{cfg["thermal_encoder"]}   frames: {cfg["num_frames"]}')
    if cfg['time_mode'] not in (None, 'none'):
        print(f'NOTE: this model was trained with --time-mode {cfg["time_mode"]}, so "identity" is '
              'not the input it was trained on.')
    print(f'\n{"Control":<14}{"Object IoU":>11}{"vs identity":>13}{"mIoU":>9}'
          f'{"Pixels changed":>16}{"Max logit change":>18}')
    print('-' * 81)
    base = results['identity']['object_iou']
    for c in CONTROLS:
        r = results[c]
        print(f'{c:<14}{r["object_iou"] * 100:>10.2f}%{(r["object_iou"] - base) * 100:>+10.2f} pp'
              f'{r["miou"] * 100:>8.2f}%{r["pixels_changed"] * 100:>15.4f}%'
              f'{r["max_logit_change"]:>18.2e}')
    print('-' * 81)
    if results['reverse']['n_pixels_changed'] == 0 and results['shuffle']['n_pixels_changed'] == 0:
        print('Reversing or shuffling the frames changes no predicted pixel: on these samples\n'
              'the prediction does not depend on frame order.')
    else:
        print('Reversing or shuffling the frames changes the prediction: the model is sensitive\n'
              'to frame order. Compare the object IoU to see whether order helps.')

    if args.out_json:
        out = args.out_json if os.path.isabs(args.out_json) else os.path.join(_ROOT, args.out_json)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        report = {'ckpt': ckpt_path, 'test_file': test_file, 'n_samples': len(dataset),
                  'thermal_encoder': cfg['thermal_encoder'], 'time_mode': cfg['time_mode'],
                  'num_frames': cfg['num_frames'],
                  'zero_gamma': args.zero_gamma, 'controls': results}
        with open(out, 'w') as f:
            json.dump(_json_safe(report), f, indent=2, allow_nan=False)
        print(f'Saved: {out}')


if __name__ == '__main__':
    main()
