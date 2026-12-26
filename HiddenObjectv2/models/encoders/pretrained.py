"""
Loading ImageNet weights into a backbone.

Kept apart from vmamba.py so that it can be imported, and tested, on a machine without the
compiled selective-scan extension.
"""

import os

import torch

_CODE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def resolve_weights(pretrained, default_file):
    """
    Path of the weights file a backbone should load, or None for random initialisation.

    pretrained:   True for default_file, a path for another file, None or False for none.
    default_file: path relative to the code root.
    """
    if pretrained is None or pretrained is False:
        return None
    return os.path.join(_CODE_ROOT, default_file) if pretrained is True else os.fspath(pretrained)


def load_pretrained_weights(module, path, key='model', new_prefixes=(), unused_prefixes=()):
    """
    Load the state dict stored under `key` in the file `path` into `module`.

    RuntimeError if the file cannot be read, has no such entry, has a tensor of another
    shape, or leaves a tensor of the module without a value: training must not continue
    with a backbone that is random without anyone noticing.

    new_prefixes:    tensors of the module that the file is not expected to have.
    unused_prefixes: tensors of the file that the module does not need. Other unused tensors
                     are reported in a warning; the module is complete without them.
    """
    def fail(why):
        raise RuntimeError(
            f'The pretrained backbone weights {path} cannot be loaded: {why}\n'
            f'See "Download the VMamba ImageNet weights" in the top-level README. To train from '
            f'random weights on purpose, pass --random-backbone to tools/train_synthetic.py or '
            f'train_privacy.py, or --random_backbone to train.py or v1_train.py.')

    if not os.path.isfile(path):
        fail('the file does not exist.')
    try:
        ckpt = torch.load(path, map_location='cpu')
    except Exception as err:
        fail(f'it is not a readable checkpoint ({type(err).__name__}: {err}).')
    if not isinstance(ckpt, dict) or not isinstance(ckpt.get(key), dict):
        found = list(ckpt)[:10] if isinstance(ckpt, dict) else type(ckpt).__name__
        fail(f'it has no {key!r} entry with a state dict (found: {found}).')
    try:
        missing, unexpected = module.load_state_dict(ckpt[key], strict=False)
    except RuntimeError as err:                       # tensors of another shape
        fail(str(err))

    def outside(names, prefixes):
        return [n for n in names if not n.startswith(tuple(prefixes))]

    absent = outside(missing, new_prefixes)
    if absent:
        fail(f'it lacks {len(absent)} of the {len(module.state_dict())} tensors of the backbone '
             f'({", ".join(absent[:5])}{", ..." if len(absent) > 5 else ""}).')
    print(f'Loaded pretrained backbone weights from {path}')
    if missing:
        print(f'  Not in the file, initialised here as intended: {", ".join(missing)}')
    extra = outside(unexpected, unused_prefixes)
    if extra:
        print(f'  WARNING: {len(extra)} tensors of the file were not used '
              f'({", ".join(extra[:5])}{", ..." if len(extra) > 5 else ""}).')
