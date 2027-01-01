"""
Prepare the two sets of real recordings for scripts/run_real.sh.

pvc     PVC-Infrared: 19 PVC plates with round defects at several depths under the surface,
        heated by one flash and recorded for 3 minutes (https://www.kaggle.com/datasets/ziangwei/irtpvc,
        CC BY 4.0). --src is the folder with the unpacked files Z_002.mat ... Z_020.mat and
        Z_002_mask.png ..., or the downloaded .zip file itself. A .mat file that was downloaded
        on its own is a .zip archive under its old name; it is read as it is.

        One sample per plate:
          Thermal/  8 frames, float32: (raw count - count before the flash) / 100. The camera
                    counts have no calibration, so these are not degrees. The same constant is
                    used for every plate. The value of a plate at rest is 0 (= ambient).
          Times/    seconds from the first of the 8 frames, which lies 0.4 s after the flash
          RGB/      grey everywhere: the set has no RGB images
          Label/    0 background, 1 defect
          Counts/   number of connected defect regions
        The 8 times are spaced evenly in log time between 0.4 s and 178 s after the brightest
        frame. Each is the mean of the raw frames within 10% of that time (at least one), which
        lowers the noise of the late frames.

        Lists: train.txt, val.txt, test.txt are the split published with the data (13/3/3).
        folds/fold0 ... fold5 are the cross-validation used by scripts/run_real.sh: every plate is
        in the test list of one fold. Fold 0 is the published split.
        H_002 ... H_020 are the same plates at half size (128x160, mean of 2x2 pixels; a label
        pixel is a defect where at least half of its 4 pixels are). folds_half/ lists them for
        training, and the full-size plates for validation and test. The trainer resizes those to
        its --img-h x --img-w, but cuts its training crops without resizing: with 128x160, full-size
        training plates would show the defects at twice the size of the test plates.
        F_002 ... F_020 hold one frame only, the one 31 s after the flash (the loader repeats it),
        and folds_frame/ lists them. This is the best single frame for one threshold on the
        training plates of every fold (tools/real_baselines.py prints the choice). It is the control
        for "do the 8 frames help?": the mean of the 8 frames is a weak one, because the early
        frames, where most defects are not yet visible, dominate it.
        G_002 ... G_020 are its half-size copies, for training with folds_half_frame/.

citrus  HiddenFruits_Real: 8 clips of a potted citrus tree (FLIR One thermal camera), each cut into
        114 windows of 8 frames that start one frame apart. --src is the unpacked folder
        HiddenFruits_Real or its .zip file.

        Neighbouring windows share 7 of their 8 frames, so only every 8th window is kept: 15 per
        clip, without a common frame. Three folders with the same samples are written:
          both/     RGB and thermal frames as recorded
          rgb/      the thermal frames are 0 everywhere
          thermal/  the RGB image is grey everywhere
        folds/ in each folder holds one fold per clip: that clip is the test list, the next one
        the validation list. All windows of a clip share one label, so a clip is one scene.
        No Times/ are written: the set does not record the time between two frames.

Usage (from the code root, HiddenObjectv2/):
    python tools/prepare_real_data.py pvc --src datasets/raw/irtpvc.zip
    python tools/prepare_real_data.py citrus --src datasets/raw/HiddenFruits_Real.zip
"""

import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import zipfile

import numpy as np
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

GREY = 128

# ---------------------------------------------------------------------------
# PVC-Infrared
# ---------------------------------------------------------------------------
PVC_OUT = 'datasets/PVC_Infrared'
PVC_RATE = 10                       # frames per second
PVC_FLASH = 11                      # brightest frame, the same in all 19 recordings
PVC_REST = 6                        # frames before the flash reaches the plate
PVC_UNIT = 100.0                    # raw counts per stored unit
PVC_OFFSETS = (4, 10, 23, 54, 130, 311, 744, 1780)   # frames after the flash, log-spaced
PVC_BEST = 5                        # entry of PVC_OFFSETS that is kept in the single-frame samples
PVC_WINDOW = 0.1                    # half width of the averaging window, relative to the time

# Test plates of the 6 folds. Groups 0 and 1 are the published test and validation plates. The
# 13 others were dealt out in the order of their numbers, before any model was trained.
PVC_GROUPS = ((4, 9, 13), (2, 8, 17), (3, 10, 15, 20), (5, 11, 16), (6, 12, 18), (7, 14, 19))

# ---------------------------------------------------------------------------
# HiddenFruits_Real
# ---------------------------------------------------------------------------
CITRUS_OUT = 'datasets/HiddenFruits_Real8'
CITRUS_SCENES = tuple(f'SCENE{i}' for i in range(8))
CITRUS_WINDOWS = tuple(range(0, 113, 8))
CITRUS_INPUTS = ('both', 'rgb', 'thermal')


class Source:
    """Files of a folder (with its subfolders) or of a .zip archive, by file name or path end."""

    def __init__(self, path):
        self.zip = None
        if os.path.isdir(path):
            self.paths = [os.path.join(d, f) for d, _, files in os.walk(path) for f in files]
        elif zipfile.is_zipfile(path):
            self.zip = zipfile.ZipFile(path)
            self.paths = [n for n in self.zip.namelist() if not n.endswith('/')]
        else:
            raise SystemExit(f'ERROR: {path} is neither a folder nor a .zip file' if os.path.exists(path)
                             else f'ERROR: {path} does not exist')
        self.path = path

    def find(self, end):
        """The one path whose last components are end, or None."""
        hits = [p for p in self.paths if ('/' + p.replace(os.sep, '/')).endswith('/' + end)
                and '__MACOSX' not in p]
        if len(hits) > 1:
            raise SystemExit(f'ERROR: {self.path} holds {end} more than once: {sorted(hits)[:3]}')
        return hits[0] if hits else None

    def read(self, end):
        path = self.find(end)
        if path is None:
            raise SystemExit(f'ERROR: {end} is not in {self.path}')
        if self.zip:
            return self.zip.read(path)
        with open(path, 'rb') as f:
            return f.read()


def write_list(path, names):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write('\n'.join(names) + '\n')


def new_folder(out, force):
    """Create out. An existing one is kept unless --force is given."""
    if os.path.lexists(out):
        if not force:
            raise SystemExit(f'ERROR: {out} exists. Give --force to replace it.')
        if not os.path.exists(os.path.join(out, 'prepared.json')):
            raise SystemExit(f'ERROR: {out} has no prepared.json: it was not written by this tool, or not '
                             'to the end. --force does not replace it. Move or delete it yourself.')
        shutil.rmtree(out)
    os.makedirs(out)


def finish(out, **about):
    """Write prepared.json, with a checksum of all lists, frames, times and labels."""
    sha = hashlib.sha1()
    for folder, dirs, files in sorted(os.walk(out, followlinks=True)):
        for name in sorted(files):
            path = os.path.join(folder, name)
            sha.update(os.path.relpath(path, out).encode())
            if name.endswith('.npy'):
                sha.update(np.load(path).tobytes())
            elif name.endswith('.png'):
                with Image.open(path) as im:            # the file itself depends on the Pillow version
                    sha.update(np.array(im).tobytes())
            else:
                with open(path, 'rb') as f:
                    sha.update(f.read())
    with open(os.path.join(out, 'prepared.json'), 'w') as f:
        json.dump({**about, 'sha1': sha.hexdigest()}, f, indent=1)


def pvc_name(plate):
    return f'Z_{plate:03d}'


def halve(x):
    """Mean of 2x2 pixels over the last two axes. Equals the bilinear resize of the trainer."""
    if x.shape[-1] % 2 or x.shape[-2] % 2:
        raise SystemExit(f'ERROR: cannot halve an image of {x.shape[-2:]}')
    return (x[..., ::2, ::2] + x[..., 1::2, ::2] + x[..., ::2, 1::2] + x[..., 1::2, 1::2]) / 4


def pvc_folds():
    """[(train, val, test)] of plate numbers; validation is the next group."""
    n = len(PVC_GROUPS)
    return [(sorted(p for j in range(n) if j not in (i, (i + 1) % n) for p in PVC_GROUPS[j]),
             sorted(PVC_GROUPS[(i + 1) % n]), sorted(PVC_GROUPS[i])) for i in range(n)]


def load_pvc_recording(data, name):
    """Raw counts [H, W, frames], uint16, of one .mat file given as bytes."""
    from scipy.io import loadmat
    if zipfile.is_zipfile(io.BytesIO(data)):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            inner = [n for n in z.namelist() if n.endswith('.mat')]
            if len(inner) != 1:
                raise SystemExit(f'ERROR: {name}: expected one .mat file in it, found {inner}')
            data = z.read(inner[0])
    mat = loadmat(io.BytesIO(data))
    if 'imageArray' not in mat or 'Fs' not in mat:
        raise SystemExit(f'ERROR: {name}: no imageArray or Fs in it')
    frames, rate = mat['imageArray'], float(np.ravel(mat['Fs'])[0])
    if frames.ndim != 3 or rate != PVC_RATE:
        raise SystemExit(f'ERROR: {name}: expected [H, W, frames] at {PVC_RATE} frames per second, '
                         f'found {frames.shape} at {rate:g}')
    return frames


def convert_pvc(frames, name=''):
    """Raw counts [H, W, frames] → (8 frames [8, H, W] float32, seconds after the flash [8])."""
    if frames.shape[2] <= PVC_FLASH + PVC_OFFSETS[-1]:
        raise SystemExit(f'ERROR: {name}: only {frames.shape[2]} frames')
    level = frames[:, :, :PVC_FLASH + PVC_OFFSETS[2]].mean(axis=(0, 1), dtype=np.float64)
    if int(level.argmax()) != PVC_FLASH:
        raise SystemExit(f'ERROR: {name}: the brightest frame is {int(level.argmax())}, expected '
                         f'{PVC_FLASH} (counted from 0). Is the file complete?')
    rest = frames[:, :, :PVC_REST].mean(axis=2, dtype=np.float64)
    last = frames.shape[2] - 1 - PVC_FLASH
    out = []
    for k in PVC_OFFSETS:
        half = min(int(PVC_WINDOW * k), last - k)
        window = frames[:, :, PVC_FLASH + k - half:PVC_FLASH + k + half + 1]
        out.append((window.mean(axis=2, dtype=np.float64) - rest) / PVC_UNIT)
    return np.stack(out).astype(np.float32), np.array(PVC_OFFSETS) / PVC_RATE


def prepare_pvc(src, out, force=False):
    from scipy.ndimage import label as regions
    source = Source(src)
    plates = sorted(p for g in PVC_GROUPS for p in g)
    missing = [f for p in plates for f in (f'{pvc_name(p)}.mat', f'{pvc_name(p)}_mask.png')
               if source.find(f) is None]
    if missing:
        raise SystemExit(f'ERROR: {src} lacks {len(missing)} files, e.g. {missing[:4]}')
    new_folder(out, force)
    for d in ('RGB', 'Thermal', 'Label', 'Times', 'Counts'):
        os.makedirs(os.path.join(out, d))
    print(f'{"plate":<8}{"defects":>8}{"share":>8}   plate median of the {len(PVC_OFFSETS)} frames')
    for p in plates:
        name = pvc_name(p)
        frames, seconds = convert_pvc(load_pvc_recording(source.read(f'{name}.mat'), name), name)
        with Image.open(io.BytesIO(source.read(f'{name}_mask.png'))) as im:
            mask = np.array(im.convert('L'))
        if mask.shape != frames.shape[1:] or not set(np.unique(mask)) <= {0, 255}:
            raise SystemExit(f'ERROR: {name}_mask.png: expected values 0 and 255 at '
                             f'{frames.shape[1:]}, found {np.unique(mask)[:5]} at {mask.shape}')
        mask = (mask > 0).astype(np.uint8)
        n = regions(mask)[1]
        small = halve(mask.astype(np.float32)) >= 0.5
        half, half_label = halve(frames), small.astype(np.uint8)
        for sample, thermal, label in (
                (name, frames, mask), (f'H_{p:03d}', half, half_label),
                (f'F_{p:03d}', frames[[PVC_BEST]], mask), (f'G_{p:03d}', half[[PVC_BEST]], half_label)):
            np.save(os.path.join(out, 'Thermal', f'{sample}.npy'), thermal)
            np.save(os.path.join(out, 'Times', f'{sample}.npy'),
                    (seconds - seconds[0])[:len(thermal)].astype(np.float32))
            Image.fromarray(label).save(os.path.join(out, 'Label', f'{sample}.png'))
            Image.fromarray(np.full(label.shape + (3,), GREY, np.uint8)).save(
                os.path.join(out, 'RGB', f'{sample}.png'))
            with open(os.path.join(out, 'Counts', f'{sample}.txt'), 'w') as f:
                f.write(f'{n}\n')
        print(f'{name:<8}{n:>8}{mask.mean() * 100:>7.1f}%   '
              + ' '.join(f'{np.median(f):.2f}' for f in frames), flush=True)
    for i, lists in enumerate(pvc_folds()):
        for split, numbers in zip(('train', 'val', 'test'), lists):
            names = [pvc_name(p) for p in numbers]
            write_list(os.path.join(out, 'folds', f'fold{i}', f'{split}.txt'), names)
            for folder, train, test in (('folds_half', 'H', 'Z'), ('folds_frame', 'F', 'F'),
                                        ('folds_half_frame', 'G', 'F')):
                write_list(os.path.join(out, folder, f'fold{i}', f'{split}.txt'),
                           [f'{train if split == "train" else test}_{p:03d}' for p in numbers])
            if i == 0:
                write_list(os.path.join(out, f'{split}.txt'), names)
    finish(out, set='pvc', samples=len(plates), unit='raw counts / 100, 0 before the flash',
           seconds_after_flash=(np.array(PVC_OFFSETS) / PVC_RATE).tolist())
    print(f'{len(plates)} plates → {out}')


# ---------------------------------------------------------------------------
# HiddenFruits_Real
# ---------------------------------------------------------------------------
def citrus_name(scene, window):
    return f'{scene}_W{window:03d}'


def citrus_folds():
    """[(train, val, test)] of clip names; validation is the next clip."""
    s, n = CITRUS_SCENES, len(CITRUS_SCENES)
    return [([x for j, x in enumerate(s) if j not in (i, (i + 1) % n)], [s[(i + 1) % n]], [s[i]])
            for i in range(n)]


def prepare_citrus(src, out, force=False):
    source = Source(src)
    names = [citrus_name(s, w) for s in CITRUS_SCENES for w in CITRUS_WINDOWS]
    files = [('RGB', '.png'), ('Thermal', '.npy'), ('Label', '.png')]
    missing = [f'{d}/{n}{e}' for n in names for d, e in files if source.find(f'{d}/{n}{e}') is None]
    if missing:
        raise SystemExit(f'ERROR: {src} lacks {len(missing)} files, e.g. {missing[:4]}')
    new_folder(out, force)
    for d in CITRUS_INPUTS:
        os.makedirs(os.path.join(out, d))
    for d, _ in files:
        os.makedirs(os.path.join(out, 'both', d))
    os.makedirs(os.path.join(out, 'rgb', 'Thermal'))
    os.makedirs(os.path.join(out, 'thermal', 'RGB'))

    size, labels = None, {}
    for name in names:
        thermal = np.load(io.BytesIO(source.read(f'Thermal/{name}.npy')), allow_pickle=False)
        with Image.open(io.BytesIO(source.read(f'RGB/{name}.png'))) as im:
            rgb = np.array(im.convert('RGB'))
        with Image.open(io.BytesIO(source.read(f'Label/{name}.png'))) as im:
            mask = np.array(im)
        if thermal.ndim != 3 or len(thermal) != 8 or not np.isfinite(thermal).all():
            raise SystemExit(f'ERROR: Thermal/{name}.npy: expected 8 finite frames, '
                             f'found {thermal.shape}')
        if size is None:
            size = thermal.shape[1:]
        if thermal.shape[1:] != size or rgb.shape[:2] != size or mask.shape != size \
                or not set(np.unique(mask)) <= {0, 1} or not mask.any():
            raise SystemExit(f'ERROR: {name}: sizes differ or the label is not 0 and 1: '
                             f'{thermal.shape}, {rgb.shape}, {mask.shape}, {np.unique(mask)[:5]}')
        scene = name.split('_')[0]
        if not np.array_equal(labels.setdefault(scene, mask), mask):
            raise SystemExit(f'ERROR: {name}: its label differs from that of the first window of {scene}')
        np.save(os.path.join(out, 'both', 'Thermal', f'{name}.npy'), thermal.astype(np.float32))
        Image.fromarray(rgb).save(os.path.join(out, 'both', 'RGB', f'{name}.png'))
        Image.fromarray(mask.astype(np.uint8)).save(os.path.join(out, 'both', 'Label', f'{name}.png'))

    # The blank inputs are one file that all samples link to
    np.save(os.path.join(out, 'rgb', 'blank.npy'), np.zeros((8,) + size, np.float32))
    Image.fromarray(np.full(size + (3,), GREY, np.uint8)).save(os.path.join(out, 'thermal', 'blank.png'))
    for name in names:
        os.symlink('../blank.npy', os.path.join(out, 'rgb', 'Thermal', f'{name}.npy'))
        os.symlink('../blank.png', os.path.join(out, 'thermal', 'RGB', f'{name}.png'))
    for d, linked in (('rgb', ('RGB', 'Label')), ('thermal', ('Thermal', 'Label'))):
        for sub in linked:
            os.symlink(f'../both/{sub}', os.path.join(out, d, sub))

    for i, lists in enumerate(citrus_folds()):
        for split, scenes in zip(('train', 'val', 'test'), lists):
            members = [citrus_name(s, w) for s in scenes for w in CITRUS_WINDOWS]
            for d in CITRUS_INPUTS:
                write_list(os.path.join(out, d, 'folds', f'fold{i}', f'{split}.txt'), members)
    finish(out, set='citrus', samples=len(names), windows=list(CITRUS_WINDOWS))
    print(f'{len(names)} windows of {len(CITRUS_SCENES)} clips, {size[0]}x{size[1]} → {out}')


def main():
    parser = argparse.ArgumentParser(description='Prepare the real recordings for scripts/run_real.sh')
    parser.add_argument('set', choices=['pvc', 'citrus'])
    parser.add_argument('--src', required=True, help='folder with the downloaded files, or the .zip file')
    parser.add_argument('--out', default=None,
                        help=f'dataset folder to write (default: {PVC_OUT} or {CITRUS_OUT})')
    parser.add_argument('--force', action='store_true',
                        help='replace a folder that this tool wrote before')
    args = parser.parse_args()
    out = args.out or os.path.join(_ROOT, PVC_OUT if args.set == 'pvc' else CITRUS_OUT)
    (prepare_pvc if args.set == 'pvc' else prepare_citrus)(args.src, out, args.force)


if __name__ == '__main__':
    sys.exit(main())
