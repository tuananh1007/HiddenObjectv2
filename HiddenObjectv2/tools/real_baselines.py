"""
Rules without a network on the real recordings, with the folds of scripts/run_real.sh.

A trained network that does not beat these has shown nothing. Everything a rule needs (threshold,
frame, weights) is fitted on the training list of a fold; its test list is only scored. The
validation list is not used.

pvc      frame       one threshold on one frame, frame minus its image median. Which of the 8
                     frames is chosen on the training plates and printed.
         pixels      logistic regression per pixel on the 8 frames (each blurred with a 1-pixel
                     Gaussian, minus its image median) and their squares, then a threshold
         pixels_half the same at half resolution, the score enlarged to the size of the label:
                     what the runs at half resolution (D0 ... D4) are compared with
         mean        the same on the mean of the 8 frames: no information about time
         background  no defect anywhere
citrus   temperature one threshold on the mean frame minus its image median, hot or cold side
         position    a disc of the mean fruit size at the mean fruit position of the training
                     clips. The fruit hangs at nearly the same height in all clips, so a network
                     can learn this without looking at the image.
         colour      logistic regression per pixel on red, green, blue, hue, saturation and value
                     and their squares, then a threshold: what colour alone gives

Scores are object IoU per test unit (plate, or clip: the mean over its 15 windows), written to
<out>/baselines_<set>.json and printed.

Usage (from the code root, HiddenObjectv2/):
    python tools/real_baselines.py pvc
    python tools/real_baselines.py citrus --out logs/real
"""

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from tools.prepare_real_data import CITRUS_OUT, PVC_BEST, PVC_OFFSETS, PVC_OUT, PVC_RATE

BASELINES = {'pvc': ('frame', 'pixels', 'pixels_half', 'mean', 'background'),
             'citrus': ('temperature', 'position', 'colour')}
RIDGE = 1e-4            # weight decay of the logistic regressions, features in units of their spread
BACKGROUND_SHARE = 4    # background pixels per object pixel in their fit


def read_list(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def unit_of(name):
    """Plate or clip of a sample: SCENE3_W016 → SCENE3, Z_004 → Z_004."""
    return name.split('_W')[0]


def iou(pred, label):
    union = np.count_nonzero(pred | label)
    return np.count_nonzero(pred & label) / union if union else float('nan')


def choose_threshold(signals, labels):
    """(threshold, IoU pooled over the images) of the best rule signal > threshold."""
    x = np.concatenate([s.ravel() for s in signals])
    y = np.concatenate([q.ravel() for q in labels])
    order = np.argsort(-x, kind='stable')
    x, hit = x[order], np.cumsum(y[order])
    score = hit / (np.arange(1, len(x) + 1) + y.sum() - hit)
    # A threshold must separate different values
    ends = np.append(np.flatnonzero(x[1:] != x[:-1]), len(x) - 1)
    best = ends[score[ends].argmax()]
    below = x[best + 1] if best + 1 < len(x) else x[best] - 1
    return (x[best] + below) / 2, float(score[best])


def fit_logistic(X, y, steps=25):
    """Newton's method on the penalised log loss. X [n, d], y [n] bool → function of [..., d]."""
    centre, spread = X.mean(0), X.std(0) + 1e-9
    A = np.concatenate([(X - centre) / spread, np.ones((len(X), 1))], 1)
    penalty = np.full(A.shape[1], RIDGE * len(X))
    penalty[-1] = 0
    w = np.zeros(A.shape[1])

    def loss(w):
        z = A @ w
        return np.logaddexp(0, z).sum() - z[y].sum() + 0.5 * (penalty * w * w).sum()

    current = loss(w)
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(A @ w, -50, 50)))
        grad = A.T @ (p - y) + penalty * w
        hess = (A * (p * (1 - p))[:, None]).T @ A + np.diag(penalty + 1e-9)
        step, size = np.linalg.solve(hess, grad), 1.0
        while size > 1e-6 and loss(w - size * step) > current:
            size /= 2
        new = loss(w - size * step)
        if new > current:
            break
        w, done, current = w - size * step, current - new < 1e-7 * abs(current), new
        if done:
            break
    return lambda F: ((F - centre) / spread) @ w[:-1] + w[-1]


def pixel_classifier(features, labels, seed=0):
    """(function of [H, W, d], threshold) fitted on images: features [H, W, d], labels bool."""
    rng, X, Y = np.random.RandomState(seed), [], []
    for f, q in zip(features, labels):
        pos, neg = np.flatnonzero(q), np.flatnonzero(~q)
        neg = rng.choice(neg, min(len(neg), BACKGROUND_SHARE * max(len(pos), 1)), replace=False)
        keep = np.concatenate([pos, neg])
        X.append(f.reshape(-1, f.shape[-1])[keep])
        Y.append(q.ravel()[keep])
    score = fit_logistic(np.concatenate(X).astype(np.float64), np.concatenate(Y))
    return score, choose_threshold([score(f) for f in features], labels)[0]


def with_squares(f):
    return np.concatenate([f, f * f], -1)


# ---------------------------------------------------------------------------
class Data:
    """Samples of one prepared set, read once."""

    def __init__(self, root):
        self.root, self.cache = root, {}

    def _get(self, kind, name, load):
        if (kind, name) not in self.cache:
            self.cache[kind, name] = load()
        return self.cache[kind, name]

    def path(self, folder, name, ext):
        return os.path.join(self.root, folder, name + ext)

    def label(self, name):
        return self._get('label', name, lambda: np.array(Image.open(self.path('Label', name, '.png'))) > 0)

    def centred(self, name, blur=0.0):
        """Frames minus their image medians [8, H, W]."""
        def load():
            from scipy.ndimage import gaussian_filter
            x = np.load(self.path('Thermal', name, '.npy')).astype(np.float64)
            if blur:
                x = np.stack([gaussian_filter(f, blur) for f in x])
            return (x - np.median(x, axis=(1, 2), keepdims=True)).astype(np.float32)
        return self._get(f'centred{blur}', name, load)

    def colour(self, name):
        def load():
            im = Image.open(self.path('RGB', name, '.png')).convert('RGB')
            return np.concatenate([np.array(im), np.array(im.convert('HSV'))], -1).astype(np.float32) / 255
        return self._get('colour', name, load)


def enlarge(x, shape):
    """Bilinear, as the trainer enlarges the output of a network to the size of the label."""
    import torch
    x = torch.from_numpy(np.asarray(x, dtype=np.float32))[None, None]
    return torch.nn.functional.interpolate(x, size=shape, mode='bilinear', align_corners=False)[0, 0].numpy()


def baselines_pvc(data, train, test):
    """{baseline: {plate: object IoU}} for one fold."""
    q, out = [data.label(n) for n in train], {}
    fits = [choose_threshold([data.centred(n)[j] for n in train], q) for j in range(8)]
    j = int(np.argmax([score for _, score in fits]))
    print(f'  frame chosen on the training plates: {j} ({PVC_OFFSETS[j] / PVC_RATE:g} s after the flash)'
          + ('' if j == PVC_BEST else f'. WARNING: the single-frame samples hold frame {PVC_BEST}'))
    out['frame'] = {n: iou(data.centred(n)[j] > fits[j][0], data.label(n)) for n in test}
    for key, features in (('pixels', lambda n: with_squares(np.moveaxis(data.centred(n, 1.0), 0, -1))),
                          ('mean', lambda n: with_squares(data.centred(n, 1.0).mean(0)[..., None]))):
        score, threshold = pixel_classifier([features(n) for n in train], q)
        out[key] = {n: iou(score(features(n)) > threshold, data.label(n)) for n in test}

    def half(n):
        return n.replace('Z_', 'H_')

    def features(n):
        return with_squares(np.moveaxis(data.centred(half(n), 0.5), 0, -1))
    score, threshold = pixel_classifier([features(n) for n in train], [data.label(half(n)) for n in train])
    out['pixels_half'] = {n: iou(enlarge(score(features(n)), data.label(n).shape) > threshold, data.label(n))
                          for n in test}
    out['background'] = {n: 0.0 for n in test}
    return out


def baselines_citrus(data, train, test):
    """{baseline: {clip: mean object IoU over its windows}} for one fold."""
    def per_clip(predict):
        scores = {}
        for n in test:
            scores.setdefault(unit_of(n), []).append(iou(predict(n), data.label(n)))
        return {clip: float(np.mean(v)) for clip, v in scores.items()}

    q, out = [data.label(n) for n in train], {}
    def mean_frame(n):
        return data.centred(n).mean(0)
    hot, cold = (choose_threshold([side * mean_frame(n) for n in train], q) for side in (1, -1))
    side, threshold = (1, hot[0]) if hot[1] >= cold[1] else (-1, cold[0])
    out['temperature'] = per_clip(lambda n: side * mean_frame(n) > threshold)

    firsts = [data.label(n) for n in sorted({unit_of(n): n for n in reversed(train)}.values())]
    centres = np.array([[c.mean() for c in np.nonzero(m)] for m in firsts])
    radius2 = np.mean([m.sum() for m in firsts]) / np.pi
    yy, xx = np.indices(firsts[0].shape)
    disc = (yy - centres[:, 0].mean()) ** 2 + (xx - centres[:, 1].mean()) ** 2 < radius2
    out['position'] = per_clip(lambda n: disc)

    # Three windows of each clip are enough for the fit: the RGB images of a clip hardly differ
    few = [n for n in train if int(n.split('_W')[1]) in (0, 56, 112)]
    score, threshold = pixel_classifier([with_squares(data.colour(n)) for n in few],
                                        [data.label(n) for n in few])
    out['colour'] = per_clip(lambda n: score(with_squares(data.colour(n))) > threshold)
    return out


def run(which, root, folds=None):
    """{baseline: {unit: object IoU}} over all folds (default: those in <root>/folds)."""
    data, total = Data(root), {b: {} for b in BASELINES[which]}
    if folds is None:
        base = os.path.join(root, 'folds')
        folds = [[read_list(os.path.join(base, f, f'{s}.txt')) for s in ('train', 'test')]
                 for f in sorted(os.listdir(base))]
    for i, (train, test) in enumerate(folds):
        part = (baselines_pvc if which == 'pvc' else baselines_citrus)(data, train, test)
        for b, scores in part.items():
            total[b].update({u: float(v) for u, v in scores.items()})
        print(f'fold {i}: ' + ', '.join(f'{b} {np.mean(list(v.values())):.3f}' for b, v in part.items()),
              flush=True)
    return total


def main():
    parser = argparse.ArgumentParser(description='Rules without a network on the real recordings')
    parser.add_argument('set', choices=['pvc', 'citrus'])
    parser.add_argument('--data-dir', default=None, help='prepared folder (default: as written by '
                                                         'tools/prepare_real_data.py)')
    parser.add_argument('--out', default=os.path.join(_ROOT, 'logs', 'real'), help='output folder')
    args = parser.parse_args()
    root = args.data_dir or os.path.join(_ROOT, PVC_OUT if args.set == 'pvc' else CITRUS_OUT)
    if not os.path.exists(os.path.join(root, 'prepared.json')):
        parser.error(f'{root} is not prepared. Run tools/prepare_real_data.py {args.set} first.')
    if args.set == 'citrus':
        root = os.path.join(root, 'both')
    result = run(args.set, root)
    units = sorted(next(iter(result.values())))
    print('\n' + f'{"unit":<8}' + ''.join(f'{b:>13}' for b in result))
    for u in units:
        print(f'{u:<8}' + ''.join(f'{result[b][u]:>13.3f}' for b in result))
    print(f'{"mean":<8}' + ''.join(f'{np.mean([result[b][u] for u in units]):>13.3f}' for b in result))
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f'baselines_{args.set}.json')
    with open(path, 'w') as f:
        json.dump(result, f, indent=1)
    print(f'Written to {path}')


if __name__ == '__main__':
    main()
