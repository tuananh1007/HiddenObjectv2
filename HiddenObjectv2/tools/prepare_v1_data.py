"""
Prepare data in HiddenObjectv1's expected format for baseline comparison.

Converts our datasets (which use .npy thermal sequences) to HiddenObjectv1's format
(which expects single-channel .png in a 'Modal' directory).

For temporal sequences, uses the mean frame across T frames as the
single thermal input for HiddenObjectv1 (giving HiddenObjectv1 the best possible static signal).

Usage:
    python tools/prepare_v1_data.py --dataset flir_person
    python tools/prepare_v1_data.py --dataset flir_vehicle
    python tools/prepare_v1_data.py --dataset occluded
"""

import os, sys, argparse, shutil
import numpy as np
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)


def convert_thermal_npy_to_png(src_dir, dst_dir, names):
    """Convert .npy thermal sequences to single-channel 8-bit .png (mean frame)."""
    os.makedirs(dst_dir, exist_ok=True)
    for i, name in enumerate(names):
        npy_path = os.path.join(src_dir, name + '.npy')
        if not os.path.exists(npy_path):
            # Try folder-based format
            folder = os.path.join(src_dir, name)
            if os.path.isdir(folder):
                frames = sorted(os.listdir(folder))
                imgs = [np.array(Image.open(os.path.join(folder, f))) for f in frames]
                thermal = np.stack(imgs).astype(np.float32)
            else:
                print(f'  WARNING: Missing thermal for {name}')
                continue
        else:
            thermal = np.load(npy_path).astype(np.float32)

        # Mean across temporal frames
        if thermal.ndim == 3:
            frame = thermal.mean(axis=0)
        else:
            frame = thermal

        # Normalize to 0-255
        vmin, vmax = frame.min(), frame.max()
        if vmax - vmin > 1e-6:
            normalized = ((frame - vmin) / (vmax - vmin) * 255).astype(np.uint8)
        else:
            normalized = np.zeros_like(frame, dtype=np.uint8)

        Image.fromarray(normalized).save(os.path.join(dst_dir, name + '.png'))

        if (i + 1) % 100 == 0:
            print(f'  Converted {i+1}/{len(names)} thermal images')


def symlink_or_copy(src, dst):
    """Create symlink (or copy if symlink fails)."""
    if os.path.exists(dst):
        return
    try:
        os.symlink(os.path.abspath(src), dst)
    except OSError:
        if os.path.isdir(src):
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)


def prepare_dataset(data_dir, out_dir, dataset_name):
    """Prepare a dataset in HiddenObjectv1 format."""
    print(f'\nPreparing {dataset_name}: {data_dir} -> {out_dir}')
    os.makedirs(out_dir, exist_ok=True)

    # Read file lists
    train_file = os.path.join(data_dir, 'train.txt')
    test_file  = os.path.join(data_dir, 'test.txt')

    with open(train_file) as f:
        train_names = [l.strip() for l in f if l.strip()]
    with open(test_file) as f:
        test_names = [l.strip() for l in f if l.strip()]
    all_names = train_names + test_names

    print(f'  Train: {len(train_names)}, Test: {len(test_names)}')

    # Symlink RGB and Label directories
    symlink_or_copy(os.path.join(data_dir, 'RGB'), os.path.join(out_dir, 'RGB'))
    symlink_or_copy(os.path.join(data_dir, 'Label'), os.path.join(out_dir, 'Label'))

    # Copy split files
    shutil.copy2(train_file, os.path.join(out_dir, 'train.txt'))
    shutil.copy2(test_file, os.path.join(out_dir, 'test.txt'))

    # Convert thermal .npy to Modal/ .png
    thermal_dir = os.path.join(data_dir, 'Thermal')
    modal_dir   = os.path.join(out_dir, 'Modal')
    if not os.path.exists(os.path.join(modal_dir, all_names[-1] + '.png')):
        print(f'  Converting thermal sequences to single-frame .png ...')
        convert_thermal_npy_to_png(thermal_dir, modal_dir, all_names)
    else:
        print(f'  Modal/ directory already populated, skipping conversion.')

    print(f'  Done: {out_dir}')
    return len(train_names), len(test_names)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True,
                        choices=['flir_person', 'flir_vehicle', 'occluded', 'all'])
    args = parser.parse_args()

    datasets = {
        'flir_person': {
            'data_dir': os.path.join(_ROOT, 'datasets_hr', 'FLIR_ADAS_Person'),
            'out_dir':  os.path.join(_ROOT, 'datasets_v1', 'FLIR_Person'),
        },
        'flir_vehicle': {
            'data_dir': os.path.join(_ROOT, 'datasets_hr', 'FLIR_ADAS_Vehicle'),
            'out_dir':  os.path.join(_ROOT, 'datasets_v1', 'FLIR_Vehicle'),
        },
        'occluded': {
            'data_dir': os.path.join(_ROOT, 'datasets', 'HiddenFruits_HeatPulse_Occ_HR'),
            'out_dir':  os.path.join(_ROOT, 'datasets_v1', 'HiddenFruits_Occ'),
        },
    }

    if args.dataset == 'all':
        for name, cfg in datasets.items():
            prepare_dataset(cfg['data_dir'], cfg['out_dir'], name)
    else:
        cfg = datasets[args.dataset]
        prepare_dataset(cfg['data_dir'], cfg['out_dir'], args.dataset)


if __name__ == '__main__':
    main()
