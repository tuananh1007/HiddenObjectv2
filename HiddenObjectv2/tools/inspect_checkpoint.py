"""
Print what a checkpoint file contains, without building a model.

Usage:
    python tools/inspect_checkpoint.py CKPT [CKPT ...]

For each file: top-level keys, epoch and stored scores, model_config if present,
number of tensors and parameters (whole model and physics_encoder), the thermal
convolutions with their shapes, whether temporal PCAF weights are present, and the
value of the count-guided gate scalar.

Reads trainer checkpoints, pretraining checkpoints (physics encoder only) and bare
state dicts. The thermal convolutions tell which encoder the weights belong to:
4-D weights with one input channel see each frame on its own (per_frame), 4-D
weights with more input channels read the thermographic features (features), and
5-D weights convolve over time (factored3d if split into spatial_conv and
temporal_conv; otherwise a full 3D convolution of an older version, which this code
cannot run). The exit status is 1 if any file could not be read.

The evaluation tools also take their checkpoint loader, load_model_for_eval(), from
this file.
"""

import os
import re
import sys
import argparse
import warnings

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

# Where the different writers put the weights: train_synthetic.py and the
# pretraining script, engine/engine.py (train.py), others.
_STATE_KEYS = ('model_state', 'model', 'state_dict')


def get_state_dict(ckpt):
    """(state dict, where it was found) of a loaded checkpoint or bare state dict."""
    if not isinstance(ckpt, dict):
        raise ValueError(f'not a checkpoint: the file holds a {type(ckpt).__name__}')
    for key in _STATE_KEYS + ('encoder_state_dict',):
        if isinstance(ckpt.get(key), dict):
            return ckpt[key], key
    if ckpt and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
        return ckpt, 'the file itself (bare state dict)'
    raise ValueError(f'no weights found (top-level keys: {list(ckpt)[:10]})')


def _strip_module(state):
    """Remove the 'module.' prefix that DistributedDataParallel adds."""
    return {(k[len('module.'):] if k.startswith('module.') else k): v for k, v in state.items()}


# ---------------------------------------------------------------------------
# Loader shared by the evaluation tools
# ---------------------------------------------------------------------------

def load_model_for_eval(path, device, passes_times=False, allow_stage1=False, **overrides):
    """
    Rebuild the model of a checkpoint with train_synthetic.build_model_from_checkpoint
    (strict: a missing, unexpected or misshapen weight stops the tool).

    Two kinds of file are refused with ValueError:
      - Checkpoints of train.py. That model has other layer sizes and BatchNorm
        settings than SyntheticModel; eval.py evaluates it.
      - Stage 1 checkpoints (s1_epoch_*.pth). They hold the whole model, so loading
        them succeeds, but only the physics encoder was trained: the segmentation
        would come from a randomly initialised decoder.

    Args:
        path:         checkpoint of tools/train_synthetic.py or train_privacy.py, or a
                      bare state dict of the full SyntheticModel.
        device:       where to put the model.
        allow_stage1: accept a Stage 1 checkpoint. Only for a caller that looks at the
                      physics encoder alone and does not show a prediction.
        passes_times: True if the caller gives the model the frame times. If not, a
                      model with the 'features' encoder takes the frames as thermal_dt
                      apart, and a warning says so.
        overrides:    settings of the tool's command line (backbone_type, img_size,
                      num_frames, ...). They complete a checkpoint without
                      model_config; one that contradicts the checkpoint is an error,
                      except for run-time settings such as img_size and num_frames,
                      which are used with a warning.

    Returns (model in eval mode on device, settings used). The settings also hold
    'time_mode', the frame control the model was trained with, and 'stage', the
    training stage of the file (both None if not recorded; best.pth has no stage).
    """
    if _ROOT not in sys.path:
        sys.path.insert(0, _ROOT)
    from tools.train_synthetic import build_model_from_checkpoint

    ckpt = torch.load(path, map_location='cpu')
    state, where = get_state_dict(ckpt)
    state = _strip_module(state)
    if where == 'model' or any(k.startswith('physics_loss.') for k in state):
        raise ValueError(
            f'{path} is a checkpoint of train.py, whose model differs from the one this tool '
            'builds (layer sizes, BatchNorm settings). Evaluate it with: '
            'python eval.py --checkpoint <file>')
    stage = ckpt.get('stage')
    if stage == 1 and not allow_stage1:
        raise ValueError(
            f'{path} is a Stage 1 checkpoint: only its physics encoder is trained, the decoder '
            'and the backbone are not, so its segmentation is meaningless. Use best.pth or an '
            's2_epoch_*.pth file of the run.')
    full = {'model_state': state}
    if ckpt.get('model_config') is not None:
        full['model_config'] = ckpt['model_config']

    model, config = build_model_from_checkpoint(full, **overrides)
    print(f'  Loaded {path}: all weights matched '
          f'(backbone {config["backbone_type"]}, thermal encoder {config["thermal_encoder"]}, '
          f'temporal PCAF {"on" if config["temporal_pcaf"] else "off"})')
    if config['thermal_encoder'] == 'features' and not passes_times:
        warnings.warn(
            "this checkpoint uses the 'features' encoder, which needs the frame times, but this "
            f'tool does not pass them: frames are taken as {config["thermal_dt"]} s apart. '
            'Results are wrong for data with another frame spacing.', stacklevel=2)
    return model.to(device).eval(), {**config, 'time_mode': ckpt.get('time_mode'),
                                     'stage': stage}


# ---------------------------------------------------------------------------
# Inspection
# ---------------------------------------------------------------------------

def _count(state, prefix=''):
    """(number of tensors, number of elements) under a prefix; elements include buffers."""
    vals = [v for k, v in state.items() if k.startswith(prefix)]
    return len(vals), sum(v.numel() for v in vals)


def thermal_convolutions(state):
    """[(name, shape)] of the thermal branch's convolution weights."""
    pat = re.compile(r'^(physics_encoder\.)?thermal_3d\..*conv\.weight$')
    return [(k, tuple(v.shape)) for k, v in state.items() if pat.match(k)]


def encoder_kind(convs):
    """Describe the thermal encoder from the result of thermal_convolutions()."""
    if not convs:
        return 'no thermal convolutions found'
    name, shape = convs[0]
    if len(shape) == 4:
        if shape[1] == 1:
            return '4-D: per_frame (each frame convolved in 2D; frame order is not used)'
        return f'4-D: features ({shape[1]} thermographic channels computed over time)'
    if len(shape) == 5 and 'spatial_conv' in name:
        return '5-D: factored3d (convolutions over time)'
    if len(shape) == 5:
        return '5-D: full 3D convolution of an older version (cannot be loaded by this code)'
    return f'unknown layout {shape}'


def inspect(path):
    """Print the report for one file."""
    ckpt = torch.load(path, map_location='cpu')
    raw, where = get_state_dict(ckpt)
    state = {k: v for k, v in _strip_module(raw).items() if isinstance(v, torch.Tensor)}
    bare = raw is ckpt

    print(f'  Top-level keys:   {"none (bare state dict)" if bare else ", ".join(map(str, ckpt))}')
    print(f'  Weights in:       {where}')
    if not bare:
        for key, val in ckpt.items():
            # epoch, stage, miou, object_iou, best_*, time_mode, arch, ...
            if isinstance(val, (int, float, str)):
                print(f'  {key + ":":<17} {val}')
        if ckpt.get('model_config') is not None:
            print('  model_config:')
            for key, val in ckpt['model_config'].items():
                print(f'    {key:<22} {val}')
        else:
            print('  model_config:     absent')

    n, p = _count(state)
    print(f'  All weights:      {n} tensors, {p:,} values (buffers included)')
    n, p = _count(state, 'physics_encoder.')
    if n == 0 and any(k.startswith('thermal_3d.') for k in state):
        n, p = _count(state)                      # weights of the encoder alone
    print(f'  physics_encoder:  {n} tensors, {p:,} values')

    convs = thermal_convolutions(state)
    print(f'  Thermal branch:   {encoder_kind(convs)}')
    for name, shape in convs:
        print(f'    {name}  {list(shape)}')

    n_temporal = sum('temporal_pgca' in k for k in state)
    print(f'  Temporal PCAF:    {f"present ({n_temporal} tensors)" if n_temporal else "absent"}')
    gamma = state.get('count_guided_attn.gamma')
    print('  Gate scalar:      ' + ('absent' if gamma is None else
          f'{gamma.item():.6g}' + ('  (the gate is an identity)' if gamma.item() == 0 else '')))


def main():
    parser = argparse.ArgumentParser(
        description='Print what one or more checkpoint files contain.')
    parser.add_argument('ckpt', nargs='+', metavar='CKPT', help='checkpoint or state dict (.pth)')
    args = parser.parse_args()

    failed = 0
    for path in args.ckpt:
        print(f'\n{path}')
        try:
            inspect(path)
        except Exception as e:                    # report and go on with the next file
            print(f'  ERROR: {type(e).__name__}: {e}')
            failed += 1
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
