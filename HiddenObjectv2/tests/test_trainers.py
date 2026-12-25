"""Contrastive second view, double ablation, RGB baseline selection and pretrained backbone
weights."""

import importlib.util
import logging
import os
import shutil
import subprocess
import sys
import types

import pytest
import torch
import torch.nn as nn

import tools.train_rgb_baseline as train_rgb_baseline
import tools.train_synthetic as train_synthetic
from conftest import ROOT, run_tool
from models.encoders.pretrained import load_pretrained_weights, resolve_weights
from tools.aggregate_ijcv_results import parse_train_log
from tools.train_synthetic import SyntheticModel, _augment_thermal_view, build_model_from_checkpoint

TRAIN_SIZE = ('--batch-size', 2, '--num-frames', 4, '--img-h', 64, '--img-w', 80,
              '--num-workers', 0)


# ---------------------------------------------------------------------------
# Contrastive second view
# ---------------------------------------------------------------------------

def test_second_view_flips_rgb_with_the_thermal_frames():
    # Both images are a ramp along x, so the sign of the slope shows the orientation
    ramp    = torch.linspace(0, 1000, 32)
    thermal = ramp.expand(2, 4, 16, 32)
    rgb     = ramp.expand(2, 3, 16, 32)
    times   = torch.arange(4.).expand(2, 4)
    seen = set()
    for seed in range(12):
        torch.manual_seed(seed)
        thermal2, _, rgb2 = _augment_thermal_view(thermal, times, rgb)
        flipped = bool((thermal2[..., -1] < thermal2[..., 0]).all())
        assert torch.equal(rgb2, rgb.flip(-1) if flipped else rgb)
        seen.add(flipped)
        torch.manual_seed(seed)                       # the same thermal view as without rgb
        assert torch.equal(_augment_thermal_view(thermal), thermal2)
    assert seen == {True, False}


@pytest.mark.parametrize('use_moco', [False, True])
def test_second_view_is_encoded_with_its_own_rgb(use_moco):
    torch.manual_seed(0)
    model = SyntheticModel(img_size=(32, 32), w_contrast=0.1, use_moco=use_moco)
    encoder = model.encoder_k if use_moco else model.physics_encoder
    seen = []
    encoder.register_forward_pre_hook(lambda module, args: seen.append(args[1]))
    rgb, thermal = torch.randn(2, 3, 32, 32), torch.randn(2, 4, 32, 32)
    rgb2 = rgb.flip(-1)
    model(rgb, thermal, label=torch.zeros(2, 32, 32), thermal_seq2=thermal.flip(-1), rgb2=rgb2)
    assert seen[-1] is rgb2


# ---------------------------------------------------------------------------
# Both ablations together
# ---------------------------------------------------------------------------

def test_both_ablations_skip_stage1(training_dir, tmp_path, run_main):
    run_main(train_synthetic, '--data-dir', training_dir, '--ablate-alpha', '--ablate-k',
             '--stage1-epochs', 1, '--stage2-epochs', 1, *TRAIN_SIZE, '--log-dir', tmp_path)
    log = (tmp_path / 'train.log').read_text(encoding='utf-8')
    assert log.count('Skipping Stage 1') == 1 and '[S1]' not in log
    assert '[S2] Epoch   1/1' in log and 'Test mIoU:' in log
    assert not list((tmp_path / 'ckpt').glob('s1_*'))


def test_stage1_only_with_both_ablations_is_refused():
    out = run_tool('tools/train_synthetic.py', '--ablate-alpha', '--ablate-k', '--stage1-only',
                   expect=2)
    assert 'nothing to train' in out


# train.py runs at import and builds a VMamba backbone: replace that by the stub, and the
# configuration by one for the generated data
_TRAIN_PY = '''
import runpy, sys
data, logs = sys.argv[1:3]
import models.builder as builder
from configs.config_hiddenfruits import config
from tools.train_synthetic import StubBackbone
for key, sub in (('rgb_root_folder', 'RGB'), ('thermal_root_folder', 'Thermal'),
                 ('gt_root_folder', 'Label'), ('count_root_folder', 'Counts'),
                 ('train_source', 'train.txt'), ('eval_source', 'test.txt')):
    config[key] = data + '/' + sub
config.update(image_height=120, image_width=160, num_temporal_frames=4, batch_size=2, num_workers=0,
              num_train_imgs=4, niters_per_epoch=2, stage1_epochs=1, nepochs=2,
              physics_hidden_dim=8, physics_out_dim=16, decoder_dim=32, pcaf_num_heads=2,
              checkpoint_start_epoch=1, checkpoint_step=1, warm_up_epoch=1, train_scale_array=[1.0],
              log_dir=logs, log_dir_link=logs, tb_dir=logs + '/tb', checkpoint_dir=logs + '/checkpoint')
def backbone(name, pretrained=None):
    print('BACKBONE WEIGHTS', pretrained)
    return StubBackbone((8, 16, 32, 64)), [8, 16, 32, 64]
builder._build_v1_backbone = backbone
sys.argv = ['train.py', '-d', '0', *sys.argv[3:]]
runpy.run_path('train.py', run_name='__main__')
'''


def _run_train_py(data, logs, *args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONIOENCODING='utf-8')
    env.pop('WORLD_SIZE', None)
    p = subprocess.run([sys.executable, '-c', _TRAIN_PY, str(data), str(logs), *args], cwd=ROOT,
                       env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       encoding='utf-8', timeout=300)
    assert p.returncode == 0, p.stdout
    return p.stdout


def test_train_py_with_both_ablations(training_dir, tmp_path):
    out = _run_train_py(training_dir, tmp_path / 'log', '--ablate_alpha', '--ablate_k')
    assert 'Skipped: --ablate_alpha and --ablate_k' in out and 'Stage 1 complete' not in out
    assert 'Training complete.' in out and 'BACKBONE WEIGHTS True' in out
    # A resumed run needs no backbone file: all weights come from the checkpoint
    last = next(tmp_path.glob('*/checkpoint/epoch-last.pth'))
    out = _run_train_py(training_dir, tmp_path / 'log', '--ablate_alpha', '--ablate_k',
                        '--continue', str(last))
    assert 'BACKBONE WEIGHTS None' in out


# ---------------------------------------------------------------------------
# RGB baseline
# ---------------------------------------------------------------------------

def _baseline(run_main, data_dir, log_dir):
    try:
        run_main(train_rgb_baseline, '--data-dir', data_dir, '--epochs', 1, '--val-every', 1,
                 *TRAIN_SIZE, '--log-dir', log_dir)
    finally:                               # this trainer has a logger of its own
        logger = logging.getLogger(f'rgb_baseline_{os.getpid()}')
        for handler in logger.handlers[:]:
            handler.close()
            logger.removeHandler(handler)
    return (log_dir / 'train.log').read_text(encoding='utf-8')


def _split_miou(ckpt, data_dir, split):
    model = train_rgb_baseline.RGBUNet()
    model.load_state_dict(ckpt['model_state'])
    datasets = train_rgb_baseline._build_datasets(str(data_dir), 4, 64, 80, 2, 0,
                                                  str(data_dir / 'val.txt'))
    log = types.SimpleNamespace(info=lambda msg: None)
    return train_rgb_baseline.validate(model, datasets[1 if split == 'val' else 2], 'cpu', 2, log)[0]


def test_rgb_baseline_selects_on_the_validation_split(training_dir, tmp_path, run_main):
    log  = _baseline(run_main, training_dir, tmp_path)
    ckpt = torch.load(tmp_path / 'ckpt' / 'best.pth', map_location='cpu')
    val, test = (_split_miou(ckpt, training_dir, s) for s in ('val', 'test'))
    assert abs(val - test) > 0.01
    assert ckpt['miou'] == pytest.approx(val)
    assert f'Best mIoU:     {val:.4f}' in log and 'validation split)' in log
    assert f'Test mIoU:     {test:.4f}' in log and 'WARNING' not in log
    result = parse_train_log(str(tmp_path))
    assert result['source'] == 'test' and result['miou'] == pytest.approx(100 * test, abs=0.01)


def test_rgb_baseline_without_validation_split_warns(training_dir, tmp_path, run_main):
    data = tmp_path / 'data'
    shutil.copytree(training_dir, data)
    (data / 'val.txt').unlink()
    log = _baseline(run_main, data, tmp_path / 'log')
    assert 'WARNING: no validation split' in log and 'test split)' in log
    assert 'Test mIoU:' not in log
    assert parse_train_log(str(tmp_path / 'log'))['source'] == 'best'


# ---------------------------------------------------------------------------
# Pretrained backbone weights
# ---------------------------------------------------------------------------

class _Backbone(nn.Module):
    """Tensors named like those of Backbone_VSSM."""

    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Linear(2, 2)
        self.outnorm0 = nn.LayerNorm(2)

    def load(self, path):
        load_pretrained_weights(self, str(path), new_prefixes=('outnorm',),
                                unused_prefixes=('classifier.',))


def _backbone_file(path, drop=(), **extra):
    state = {k: torch.full_like(v, 3.) for k, v in _Backbone().state_dict().items()
             if not k.startswith('outnorm') and k not in drop}
    torch.save({'model': {**state, 'classifier.head.weight': torch.zeros(2), **extra}}, path)
    return path


def test_backbone_weights_are_loaded(tmp_path, capsys):
    model = _Backbone()
    model.load(_backbone_file(tmp_path / 'w.pth'))
    assert (model.patch_embed.weight == 3).all() and (model.outnorm0.weight == 1).all()
    assert 'WARNING' not in capsys.readouterr().out
    model.load(_backbone_file(tmp_path / 'w.pth', **{'layers.9.weight': torch.zeros(1)}))
    assert 'WARNING: 1 tensors of the file were not used (layers.9.weight)' in capsys.readouterr().out


def test_backbone_weights_that_do_not_fit_are_an_error(tmp_path):
    def refused(path, match):
        with pytest.raises(RuntimeError, match=match):
            _Backbone().load(path)

    path = tmp_path / 'w.pth'
    refused(path, 'does not exist')
    path.write_bytes(b'not a checkpoint')
    refused(path, 'not a readable checkpoint')
    torch.save({'state_dict': {}}, path)
    refused(path, "no 'model' entry")
    refused(_backbone_file(path, drop=('patch_embed.bias',)), r'lacks 1 of the 4 .*patch_embed\.bias')
    refused(_backbone_file(path, **{'patch_embed.weight': torch.zeros(5, 5)}), 'size mismatch')


def test_which_file_a_backbone_loads():
    assert resolve_weights(True, 'pretrained/x.pth') == os.path.join(ROOT, 'pretrained/x.pth')
    assert resolve_weights('/data/own.pth', 'pretrained/x.pth') == '/data/own.pth'
    assert resolve_weights(None, 'pretrained/x.pth') is None


def test_checkpoint_needs_no_backbone_file(monkeypatch):
    asked = []

    def build(name, pretrained=None):
        asked.append(pretrained)
        return train_synthetic.StubBackbone(), list(SyntheticModel.STUB_CHANNELS)
    monkeypatch.setattr(train_synthetic, '_build_vmamba', build)
    model = SyntheticModel(backbone_type='vmamba_tiny', img_size=(32, 32))
    SyntheticModel(backbone_type='vmamba_tiny', img_size=(32, 32), pretrained_backbone=False)
    _, config = build_model_from_checkpoint(
        {'model_state': model.state_dict(), 'model_config': model.model_config})
    assert asked == [True, None, None]                # trainer, --random-backbone, checkpoint
    assert 'pretrained_backbone' not in model.model_config
    assert 'pretrained_backbone' not in config


@pytest.fixture
def dual_vmamba(monkeypatch):
    """models.encoders.dual_vmamba, with stand-ins for what this machine may lack: the compiled
    scan operation, fvcore and timm. Models can be built with it but not run."""
    layers = types.ModuleType('timm.models.layers')
    layers.DropPath = type('DropPath', (nn.Identity,), {})
    layers.to_2tuple = lambda x: (x, x)
    layers.trunc_normal_ = nn.init.trunc_normal_
    fvcore = types.ModuleType('fvcore.nn')
    for name in ('FlopCountAnalysis', 'flop_count_str', 'flop_count', 'parameter_count'):
        setattr(fvcore, name, None)
    for name, module in {'timm': types.ModuleType('timm'), 'timm.models': types.ModuleType('timm.models'),
                         'timm.models.layers': layers, 'fvcore': types.ModuleType('fvcore'),
                         'fvcore.nn': fvcore}.items():
        monkeypatch.setitem(sys.modules, name, module)
    for name in ('vmamba', 'dual_vmamba'):
        monkeypatch.delitem(sys.modules, f'models.encoders.{name}', raising=False)
    real = importlib.util.spec_from_file_location

    def spec(name, *args, **kwargs):
        if name != 'selective_scan_cuda':
            return real(name, *args, **kwargs)
        loader = types.SimpleNamespace(create_module=lambda s: None, exec_module=lambda m: None)
        return importlib.util.spec_from_loader(name, loader)
    monkeypatch.setattr(importlib.util, 'spec_from_file_location', spec)
    import models.encoders.dual_vmamba as module
    yield module
    for name in ('vmamba', 'dual_vmamba'):            # do not leave the stand-ins behind
        sys.modules.pop(f'models.encoders.{name}', None)


def test_vmamba_tiny_loads_a_classifier_file(dual_vmamba, tmp_path, monkeypatch, capsys):
    import models.encoders.pretrained as pretrained
    monkeypatch.setattr(pretrained, '_CODE_ROOT', str(tmp_path))
    with pytest.raises(RuntimeError, match='vssmtiny_dp01_ckpt_epoch_292.pth cannot be loaded'):
        dual_vmamba.vssm_tiny()
    model = dual_vmamba.vssm_tiny(pretrained=None)    # needs no file

    # A file with the key names of the original release, which the backbone renames
    state = {}
    for key, value in model.vssm.state_dict().items():
        if key.startswith('outnorm'):
            continue
        for new, old in (('patch_embed.0', 'patch_embed.proj'), ('patch_embed.2', 'patch_embed.norm'),
                         ('.op.', '.self_attention.'), ('.norm.', '.ln_1.')):
            if new != '.norm.' or '.blocks.' in key:
                key = key.replace(new, old)
        state[key] = torch.full_like(value, 0.5)
    state.update({'norm.weight': torch.zeros(768), 'head.weight': torch.zeros(1000, 768)})
    path = tmp_path / 'pretrained' / 'vmamba' / 'vssmtiny_dp01_ckpt_epoch_292.pth'
    path.parent.mkdir(parents=True)
    torch.save({'model': state}, path)
    model = dual_vmamba.vssm_tiny()
    assert all((v == 0.5).all() for k, v in model.vssm.state_dict().items()
               if not k.startswith('outnorm'))
    assert 'WARNING' not in capsys.readouterr().out
