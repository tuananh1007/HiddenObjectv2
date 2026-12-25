"""Shared fixtures. The tests run on a CPU, with the stub backbone and generated data only.

    cd HiddenObjectv2/HiddenObjectv2      # the code root
    python -m pytest tests -q
"""

import logging
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def run_tool(*args, expect=0):
    """Run a script of the code root in a new process; returns stdout and stderr."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONIOENCODING='utf-8')
    p = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       encoding='utf-8', timeout=300)
    assert p.returncode == expect, f'exit status {p.returncode}, expected {expect}:\n{p.stdout}'
    return p.stdout


@pytest.fixture
def run_main(monkeypatch):
    """Run main() of a trainer in this process, so that a test can replace parts of it."""
    logger = logging.getLogger('train')        # each run adds its own handlers to it

    def run(module, *args):
        monkeypatch.setattr(sys, 'argv', [module.__file__, *map(str, args)])
        try:
            module.main()
        finally:
            for handler in logger.handlers[:]:
                handler.close()
                logger.removeHandler(handler)
    return run


@pytest.fixture(scope='session')
def heat_pulse_dir(tmp_path_factory):
    """Generated heat-pulse dataset: 4 training, 2 validation and 2 test scenes."""
    out = tmp_path_factory.mktemp('data') / 'heat_pulse'
    run_tool('tools/generate_synthetic_data.py', '--out-dir', out, '--mode', 'heat_pulse',
             '--n-train', 4, '--n-val', 2, '--n-test', 2,
             '--height', 120, '--width', 160, '--frames', 4)
    return out


@pytest.fixture(scope='session')
def training_dir(heat_pulse_dir, tmp_path_factory):
    """heat_pulse_dir with the lower half of every validation label marked as fruit.

    One epoch gives a model that predicts nearly one class everywhere, which scores almost
    the same on two splits of the same kind. With these labels the validation and the test
    score differ clearly, so a test can tell which split a score comes from.
    """
    out = tmp_path_factory.mktemp('data') / 'training'
    shutil.copytree(heat_pulse_dir, out)
    for name in (out / 'val.txt').read_text().split():
        path = out / 'Label' / f'{name}.png'
        label = np.array(Image.open(path))
        label[len(label) // 2:] = 1
        Image.fromarray(label).save(path)
    return out


@pytest.fixture(scope='session')
def trained_run(training_dir, tmp_path_factory):
    """(log folder, console output) of a run of one epoch per stage with a validation split."""
    log_dir = tmp_path_factory.mktemp('run')
    out = run_tool('tools/train_synthetic.py', '--data-dir', training_dir,
                   '--stage1-epochs', 1, '--stage2-epochs', 1, '--val-every', 1,
                   '--batch-size', 2, '--num-frames', 4, '--img-h', 64, '--img-w', 80,
                   '--num-workers', 0, '--log-dir', log_dir)
    return log_dir, out
