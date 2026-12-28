"""train.py (seeds, validation list, SyncBatchNorm), the RGB baseline (image size, validation
list), train_privacy.py and v1_train.py (random backbone, printed command)."""

import logging
import os
import re
import shlex
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

import models.builder as builder
import tools.train_rgb_baseline as train_rgb_baseline
import train_privacy
from conftest import ROOT, run_tool


@pytest.fixture(scope='module')
def small_dir(training_dir, tmp_path_factory):
    """training_dir at half the resolution (60x80)."""
    out = tmp_path_factory.mktemp('data') / 'small'
    shutil.copytree(training_dir, out)
    for path in [*out.glob('RGB/*.png'), *out.glob('Label/*.png')]:
        Image.fromarray(np.array(Image.open(path))[::2, ::2]).save(path)
    for path in out.glob('Thermal/*.npy'):
        np.save(path, np.load(path)[:, ::2, ::2])
    return out


def _run_code(code, *args, expect=0, **env):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONIOENCODING='utf-8', **env)
    if 'WORLD_SIZE' not in env or env['WORLD_SIZE'] == '1':
        env.pop('WORLD_SIZE', None)
    p = subprocess.run([sys.executable, '-c', code, *map(str, args)], cwd=ROOT, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8',
                       timeout=300)
    assert p.returncode == expect, p.stdout
    return p.stdout


# ---------------------------------------------------------------------------
# train.py
# ---------------------------------------------------------------------------

# train.py runs at import and builds a VMamba backbone: replace that by the stub, and the
# configuration by a small one. argv: data folder, log folder, val_source, extra Python code
# that runs before the training, arguments of train.py
_TRAIN_PY = '''
import runpy, sys
data, logs, val_source, before = sys.argv[1:5]
import torch
import models.builder as builder
from configs.config_hiddenfruits import config
from tools.train_synthetic import StubBackbone
for key, sub in (('rgb_root_folder', 'RGB'), ('thermal_root_folder', 'Thermal'),
                 ('gt_root_folder', 'Label'), ('count_root_folder', 'Counts'),
                 ('train_source', 'train.txt'), ('eval_source', 'test.txt')):
    config[key] = data + '/' + sub
config.update(image_height=60, image_width=80, num_temporal_frames=4, batch_size=2, num_workers=0,
              num_train_imgs=4, niters_per_epoch=2, stage1_epochs=1, nepochs=3,
              physics_hidden_dim=8, physics_out_dim=16, decoder_dim=32, pcaf_num_heads=2,
              checkpoint_start_epoch=1, checkpoint_step=1, warm_up_epoch=1,
              log_dir=logs, log_dir_link=logs, tb_dir=logs + '/tb', checkpoint_dir=logs + '/checkpoint',
              val_source=val_source or None)
builder._build_v1_backbone = lambda name, pretrained=None: (StubBackbone((8, 16, 32, 64)), [8, 16, 32, 64])
exec(before)
sys.argv = ['train.py', '-d', '0', *sys.argv[5:]]
scope = runpy.run_path('train.py', run_name='__main__')
if scope['best_ckpt']:
    saved = torch.load(scope['best_ckpt'], map_location='cpu')['model']
    model = scope['model'].state_dict()
    print('MODEL IS THE BEST CHECKPOINT', all(torch.equal(saved[k], model[k]) for k in saved))
'''


def _train_py(data, logs, val_source='', before='', *args, **kwargs):
    return _run_code(_TRAIN_PY, data, logs, val_source, before, *args, **kwargs)


def _kept(logs):
    """(file name, checkpoint) of the epoch that train.py kept."""
    path = (logs / 'checkpoint' / 'epoch-last.pth').resolve()
    return path.name, torch.load(str(path), map_location='cpu')


def test_train_py_repeats_a_run_without_worker_processes(small_dir, tmp_path):
    for run in 'ab':
        out = _train_py(small_dir, tmp_path / run)
        assert out.count('No validation list') == 1 and 'Test mIoU' not in out
    (name_a, a), (name_b, b) = (_kept(tmp_path / run) for run in 'ab')
    assert name_a == name_b
    assert all(torch.equal(a['model'][k], b['model'][k]) for k in a['model'])


_ENCODER_SPY = '''
from models.encoders.physics_encoder import PhysicsEncoder
init = PhysicsEncoder.__init__
def spy(self, *args, **kwargs):
    print('LEGACY HEAD INIT', kwargs['legacy_head_init'], flush=True)
    init(self, *args, **kwargs)
    raise SystemExit(0)                 # the model is all this test needs: no training
PhysicsEncoder.__init__ = spy
'''


@pytest.mark.parametrize('flag', [(), ('--legacy_head_init',)])
def test_train_py_passes_the_initial_scale_of_the_output_layers_on(small_dir, tmp_path, flag):
    out = _train_py(small_dir, tmp_path / 'run', '', _ENCODER_SPY, *flag)
    assert out.count(f'LEGACY HEAD INIT {bool(flag)}') == 1
    assert ('--legacy_head_init' in out) == bool(flag)


# Scores of the validation epochs: the first one is the best, so that the model of the best
# epoch is not the last one
_FALLING_SCORES = '''
import utils.metric as metric
real, given = metric.compute_score, [0.9, 0.1]
def compute_score(*args):
    return (None, given.pop(0)) if given else real(*args)
metric.compute_score = compute_score
'''


def test_train_py_selects_on_the_validation_list(small_dir, tmp_path):
    logs = tmp_path / 'log'
    out = _train_py(small_dir, logs, small_dir / 'val.txt', _FALLING_SCORES)
    assert 'No validation list' not in out and f'Selection: best epoch by mIoU on {small_dir}/val.txt' in out
    assert 'Best mIoU = 0.9000 @ epoch 2' in out and 'MODEL IS THE BEST CHECKPOINT True' in out
    score = re.search(r'Test mIoU: ([\d.]+)  \(checkpoint of epoch 2, .*test\.txt\)', out).group(1)

    # A resumed run scores the restored model on both lists; from another log folder too
    ckpt = tmp_path / 'moved.pth'
    shutil.copy((logs / 'checkpoint' / 'epoch-last.pth').resolve(), ckpt)
    lower = "import utils.metric as m; real = m.compute_score; given = [0.9, 0.1]\n" \
            "m.compute_score = lambda *a: (None, given.pop(0)) if given else real(*a)"
    out = _train_py(small_dir, tmp_path / 'other', small_dir / 'val.txt', lower,
                    '--continue', ckpt)
    assert 'Resumed from epoch 2' in out and f'Test mIoU: {score}  (checkpoint of epoch 2' in out


@pytest.mark.parametrize('split', ['train', 'test'])
def test_train_py_refuses_a_validation_list_that_overlaps(small_dir, tmp_path, split):
    names = [(small_dir / f'{s}.txt').read_text().split()[0] for s in ('val', split)]
    (tmp_path / 'mine.txt').write_text('\n'.join(names) + '\n')
    out = _train_py(small_dir, tmp_path / 'log', tmp_path / 'mine.txt', expect=1)
    assert '1 of 2 samples of the validation list' in out and names[1] in out
    assert not (tmp_path / 'log').exists()


def test_the_config_finds_val_txt(small_dir, tmp_path):
    code = 'from configs.config_hiddenfruits import config; print(config.val_source, config.sync_bn)'
    (tmp_path / 'datasets').mkdir()
    (tmp_path / 'datasets' / 'HiddenFruits').symlink_to(small_dir)
    env = dict(os.environ, PYTHONPATH=ROOT)
    out = subprocess.run([sys.executable, '-c', code], cwd=tmp_path, env=env, check=True,
                         stdout=subprocess.PIPE, encoding='utf-8').stdout
    assert out.split() == [str(tmp_path / 'datasets' / 'HiddenFruits' / 'val.txt'), 'False']
    (tmp_path / 'datasets' / 'HiddenFruits').unlink()
    out = subprocess.run([sys.executable, '-c', code], cwd=tmp_path, env=env, check=True,
                         stdout=subprocess.PIPE, encoding='utf-8').stdout
    assert out.split() == ['None', 'False']


# ---------------------------------------------------------------------------
# SyncBatchNorm
# ---------------------------------------------------------------------------

def _task2_model():
    from easydict import EasyDict
    from configs.config_hiddenfruits import config
    from tools.train_synthetic import StubBackbone
    cfg = EasyDict({**config, 'image_height': 32, 'image_width': 32, 'num_temporal_frames': 4,
                    'physics_hidden_dim': 8, 'physics_out_dim': 16, 'decoder_dim': 32,
                    'pcaf_num_heads': 2})
    build = builder._build_v1_backbone
    builder._build_v1_backbone = lambda *a, **k: (StubBackbone((8, 16, 32, 64)), [8, 16, 32, 64])
    try:
        return builder.HiddenObjectsTask2(cfg, criterion=nn.CrossEntropyLoss(ignore_index=255))
    finally:
        builder._build_v1_backbone = build


def test_sync_batchnorm_keeps_the_state_dict(monkeypatch):
    torch.manual_seed(0)
    model, other = _task2_model().eval(), _task2_model().eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    inputs = torch.randn(1, 3, 32, 32), torch.randn(1, 4, 32, 32)
    with torch.no_grad():
        expected = model(*inputs)

    with pytest.raises(RuntimeError, match='SyncBatchNorm needs CUDA'):
        builder.sync_batchnorm(model)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)     # the conversion runs on a CPU
    synced = builder.sync_batchnorm(model)
    layers = [m for m in synced.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    assert layers and all(isinstance(m, nn.SyncBatchNorm) for m in layers)
    after = synced.state_dict()
    assert list(after) == list(before) and all(torch.equal(after[k], before[k]) for k in before)

    other.load_state_dict(after)                                     # converted -> plain
    with torch.no_grad():
        assert torch.equal(other(*inputs), expected)
    synced.load_state_dict(other.state_dict())                       # and back


def test_train_py_refuses_sync_bn_on_a_cpu(small_dir, tmp_path):
    before = ('config.sync_bn = True; import torch.distributed as dist\n'
              'torch.cuda.set_device = dist.init_process_group = lambda *a, **k: None\n'
              'from torch.utils import data\n'
              'data.DistributedSampler = lambda d: data.SequentialSampler(d)')
    out = _train_py(small_dir, tmp_path / 'log', '', before, expect=1,
                    WORLD_SIZE='2', LOCAL_RANK='0')
    assert 'computed over all processes (sync_bn = True)' in out
    assert 'SyncBatchNorm needs CUDA' in out and 'Stage 1' not in out


# ---------------------------------------------------------------------------
# RGB baseline
# ---------------------------------------------------------------------------

def _baseline(run_main, data, log_dir, *args):
    try:
        run_main(train_rgb_baseline, '--data-dir', data, '--epochs', 1, '--batch-size', 2,
                 '--num-workers', 0, '--log-dir', log_dir, *args)
    finally:                               # this trainer has a logger of its own
        logger = logging.getLogger(f'rgb_baseline_{os.getpid()}')
        for handler in logger.handlers[:]:
            handler.close()
            logger.removeHandler(handler)
    return (log_dir / 'train.log').read_text(encoding='utf-8')


def test_rgb_baseline_trains_on_crops_of_the_given_size(small_dir):
    loader, val_ds, _ = train_rgb_baseline._build_datasets(str(small_dir), 4, 32, 48, 2, 0)
    batch = next(iter(loader))
    assert batch['data'].shape == (2, 3, 32, 48) and batch['label'].shape == (2, 32, 48)
    assert val_ds[0]['data'].shape == (3, 60, 80)                 # the whole image


def test_rgb_baseline_val_file_none(small_dir, tmp_path, run_main):
    log = _baseline(run_main, small_dir, tmp_path / 'log', '--val-file', 'none',
                    '--img-h', 32, '--img-w', 48)
    assert 'WARNING: no validation split (--val-file none)' in log
    assert 'training crops 32x48' in log and 'test split)' in log and 'Test mIoU:' not in log


@pytest.mark.parametrize('split', ['train', 'test'])
def test_rgb_baseline_refuses_a_validation_list_that_overlaps(small_dir, tmp_path, run_main, split):
    names = [(small_dir / f'{s}.txt').read_text().split()[0] for s in ('val', split)]
    (tmp_path / 'mine.txt').write_text('\n'.join(names) + '\n')
    with pytest.raises(ValueError, match=rf'1 of 2 samples .*{split}\.txt.*{names[1]}.*--val-file none'):
        _baseline(run_main, small_dir, tmp_path / 'log', '--val-file', tmp_path / 'mine.txt')
    assert not (tmp_path / 'log').exists()


# ---------------------------------------------------------------------------
# train_privacy.py and v1_train.py
# ---------------------------------------------------------------------------

def test_privacy_training_prints_a_command_that_runs(small_dir, tmp_path):
    folder = tmp_path / 'my run'                                  # a space needs quoting
    out = run_tool('train_privacy.py', '--backbone', 'stub', '--random-backbone', '--img-h', 32,
                   '--img-w', 48, '--num-workers', 0, '--data-dir', small_dir, '--flir-dir',
                   small_dir, '--stage2_epochs', 1, '--log-dir', folder)
    command = out.split('Next step:')[1].split('\n', 1)[1].replace('\\\n', ' ')
    python, *args = shlex.split(command.strip().splitlines()[0])
    assert python == 'python' and os.path.basename(args[0]) == 'evaluate_privacy.py'
    assert args[args.index('--ckpt') + 1] == str(folder / 'ckpt' / 'best.pth')
    assert 'all weights matched' in run_tool(*args)
    # A newly trained model records how its physics encoder started
    assert torch.load(str(folder / 'ckpt' / 'best.pth'), map_location='cpu')['legacy_head_init'] is False


@pytest.mark.parametrize('flag, pretrained', [((), True), (('--random-backbone',), False)])
def test_privacy_training_from_random_weights(monkeypatch, run_main, small_dir, tmp_path, flag, pretrained):
    class Stop(Exception):
        pass

    def model(**kwargs):
        assert kwargs['pretrained_backbone'] is pretrained
        raise Stop
    monkeypatch.setattr(train_privacy, 'SyntheticModel', model)
    with pytest.raises(Stop):
        run_main(train_privacy, '--data-dir', small_dir, '--flir-dir', small_dir,
                 '--log-dir', tmp_path / 'log', *flag)


def test_privacy_training_refuses_random_weights_with_resume(tmp_path):
    out = run_tool('train_privacy.py', '--random-backbone', '--resume', tmp_path / 'x.pth', expect=2)
    assert '--random-backbone cannot be combined with --resume' in out


# v1_train.py runs at import: stop it where it builds the model
_V1_TRAIN = '''
import runpy, sys, types
import dataloader.dataloader as loader
import models.builder as builder
loader.get_train_loader = lambda *a: (None, None)
sys.modules['tensorboardX'] = types.SimpleNamespace(SummaryWriter=lambda **k: None)
sys.modules['v1_eval'] = types.SimpleNamespace(SegEvaluator=None)
import engine.engine as engine
engine.Engine.link_tb = lambda *a: None
from configs.config_occluded_fruit import config
config.pretrained_model = 'weights.pth'
def model(cfg, load_backbone_weights, **kwargs):
    sys.exit(f'LOAD {load_backbone_weights} {cfg.pretrained_model}')
builder.EncoderDecoder = model
sys.argv = ['v1_train.py', '-d', '0', '-n', 'occluded_fruit', *sys.argv[1:]]
runpy.run_path('v1_train.py', run_name='__main__')
'''


def test_v1_train_from_random_weights():
    pytest.importorskip('cv2')
    assert 'LOAD True weights.pth' in _run_code(_V1_TRAIN, expect=1)
    assert 'LOAD False None' in _run_code(_V1_TRAIN, '--random_backbone', expect=1)
