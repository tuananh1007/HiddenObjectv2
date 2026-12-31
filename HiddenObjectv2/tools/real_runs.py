"""
Training runs on the real recordings: checks, pilot, training. Called by scripts/run_real.sh,
whose header says what the runs are for and how to start them.

    python tools/real_runs.py check  pvc
    python tools/real_runs.py list   pvc folds      # print the commands, run nothing
    python tools/real_runs.py pilot  pvc
    python tools/real_runs.py full   pvc folds

Everything about a run (arm, fold, seed, options) comes from the one list built by tiers(), so
the pilot, the training and tools/summarize_real.py cannot disagree about it.

Files, under logs/real/ (logs/real_smoke/ with --smoke):
    settings.json          batch size and times measured by the pilot, learning rate chosen by the
                           tier "tune". Later steps read them.
    <run>/run.json         command, git commit, GPU, start and duration
    <run>/console.log      output of the trainer
    <run>/train.log, ckpt/best.pth      as always. The last checkpoint is deleted after scoring.
    <run>/scores.json      object IoU of every validation and test sample (tools/eval_per_sample.py).
                           A run is finished when this file exists; it is then never repeated. A run
                           that was interrupted starts again from the beginning. Do not prepare the
                           data anew in between: runs on other data are refused.
"""

import argparse
import contextlib
import fcntl
import json
import os
import queue
import re
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from tools.prepare_real_data import (CITRUS_OUT, CITRUS_SCENES, CITRUS_WINDOWS, PVC_GROUPS, PVC_OUT,
                                     citrus_folds, citrus_name, pvc_folds)

TRAINER = 'tools/train_synthetic.py'
VMAMBA_WEIGHTS = 'pretrained/vmamba/vssmtiny_dp01_ckpt_epoch_292.pth'

PVC_LRS = ('3e-4', '1e-4', '1e-3')      # the first is the trainer's default and wins a tie
PVC_BATCH, PVC_SMALL_BATCH = 4, 2
PVC_MAX_GB = 7.0                        # above this the pilot takes PVC_SMALL_BATCH for all arms
PVC_SEEDS = (0, 1, 2)
CITRUS_SEEDS = (0, 1)
MIN_FREE_GB = 15
LOCK_WAIT = 15          # seconds: the data loaders of a stopped training need some to end
# The pilot measures one arm of each kind. The others cost about as much
COST_LIKE = {'pvc': {'D5': 'D0', 'D1': 'D0', 'P5': 'P0', 'P1': 'P0'},
             'citrus': {'C1': 'C3', 'C2': 'C3', 'C5': 'C3'}}
OPTIONAL = ('D4', 'P0', 'C4')           # if one of these fails in the pilot, the others can still run

# Arms: (description, own options, subfolder of the prepared folder, folder with the lists).
# An option without a value has None.
NO_PHYSICS = {'--stage1-epochs': '0', '--w-pde': '0'}
ARMS = {
    'pvc': {
        # Convolutions over the frames themselves, at half resolution
        'D0': ('8 frames in order', NO_PHYSICS, '', 'folds_half'),
        'D5': ('best single frame', NO_PHYSICS, '', 'folds_half_frame'),
        'D1': ('8 frames shuffled', {**NO_PHYSICS, '--time-mode': 'shuffle'}, '', 'folds_half'),
        'D3': ('D0 + physics loss', {'--stage1-epochs': '100', '--w-pde': '0.1'}, '', 'folds_half'),
        'D4': ('D3 + border-aware bundle',
               {'--stage1-epochs': '100', '--w-pde': '0.1', '--border-aware-pde': None}, '', 'folds_half'),
        # Fixed temporal features and the mean frame, at full resolution: no single frame gets in
        'P0': ('8 frames in order, features', NO_PHYSICS, '', 'folds'),
        'P5': ('best single frame, features', NO_PHYSICS, '', 'folds_frame'),
        'P1': ('8 frames shuffled, features', {**NO_PHYSICS, '--time-mode': 'shuffle'}, '', 'folds'),
    },
    'citrus': {
        'C1': ('RGB only', NO_PHYSICS, 'rgb', 'folds'),
        'C2': ('RGB + mean thermal frame', {**NO_PHYSICS, '--time-mode': 'repeat_mean'}, 'both', 'folds'),
        'C3': ('RGB + 8 thermal frames', NO_PHYSICS, 'both', 'folds'),
        'C5': ('thermal only', NO_PHYSICS, 'thermal', 'folds'),
        'C4': ('C3 + physics loss', {'--stage1-epochs': '20', '--w-pde': '0.1'}, 'both', 'folds'),
    },
}
TIERS = {
    'pvc': {
        'quick': 'D0, D5, D1 on the published split, one seed: smallest useful subset, no verdict',
        'tune': 'learning rate: D0 and D5 at 3 rates, scored on the validation plates of fold 0',
        'split': 'published split: D0, D5, D1, D3, 3 seeds: descriptive',
        'folds': 'the same on folds 1 to 5: with "split" this gives the verdicts',
        'features': 'optional: P0, P5, P1 (features encoder, full resolution), all folds, 3 seeds',
        'border': 'optional: D4 (--border-aware-pde), all folds, 3 seeds',
    },
    'citrus': {
        'arms': 'C1, C2, C3, C5: one clip held out at a time, 2 seeds',
        'physics': 'C4: the same with the physics loss',
    },
}


# ---------------------------------------------------------------------------
# The list of runs
# ---------------------------------------------------------------------------
class Setup:
    """Folders and settings shared by all steps."""

    def __init__(self, which, smoke=False, data=None, out=None):
        self.which, self.smoke = which, smoke
        self.data = data or (PVC_OUT if which == 'pvc' else CITRUS_OUT)
        self.out = out or ('logs/real_smoke' if smoke else 'logs/real')

    def path(self, *parts):
        return os.path.join(_ROOT, self.out, *parts)      # an absolute self.out stays as it is

    def command(self, *words):
        """Command line of scripts/run_real.sh for messages."""
        return ('SMOKE=1 ' if self.smoke else '') + 'bash scripts/run_real.sh ' + ' '.join(words)

    def data_sha1(self):
        """Checksum that tools/prepare_real_data.py stored, None if the data is not there."""
        try:
            with open(os.path.join(_ROOT, self.data, 'prepared.json')) as f:
                return json.load(f).get('sha1')
        except FileNotFoundError:
            return None

    def settings(self):
        try:
            with open(self.path('settings.json')) as f:
                return json.load(f).get(self.which, {})
        except FileNotFoundError:
            return {}

    def save_settings(self, **new):
        path, everything = self.path('settings.json'), {}
        if os.path.exists(path):
            with open(path) as f:
                everything = json.load(f)
        everything.setdefault(self.which, {}).update(new)
        write_json(path, everything)


def write_json(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.tmp', 'w') as f:
        json.dump(content, f, indent=1)
    os.replace(path + '.tmp', path)


def make_run(setup, arm, fold, seed, lr, batch):
    """One run: {'id', 'arm', 'fold', 'seed', 'lr', 'data', 'lists', 'args'}."""
    _, options, sub, folds = ARMS[setup.which][arm]
    data = os.path.join(setup.data, sub) if sub else setup.data
    lists = {s: os.path.join(data, folds, f'fold{fold}', f'{s}.txt') for s in ('train', 'val', 'test')}
    if setup.which == 'pvc':
        conv3d = arm.startswith('D')
        base = {'--backbone': 'stub', '--thermal-encoder': 'factored3d' if conv3d else 'features',
                '--img-h': '128' if conv3d else '256', '--img-w': '160' if conv3d else '320',
                '--stage2-epochs': '400', '--num-workers': '2'}
    else:
        base = {'--backbone': 'vmamba_tiny', '--thermal-encoder': 'features',
                '--img-h': '480', '--img-w': '360', '--stage2-epochs': '30', '--num-workers': '4',
                '--thermal-dt': '2.5'}
    # The single-frame samples also run with 8 frames: the loader repeats the one they hold
    base.update({'--num-frames': '8', '--batch-size': str(batch), '--val-every': '5', **options})
    if setup.smoke:
        base.update({'--backbone': 'stub', '--stage2-epochs': '2', '--val-every': '1',
                     '--batch-size': '2', '--num-workers': '0',
                     '--img-h': '32' if arm.startswith('D') else '64',
                     '--img-w': '48' if setup.which == 'citrus' else '40' if arm.startswith('D') else '80'})
        if base['--stage1-epochs'] != '0':
            base['--stage1-epochs'] = '1'
    # The trainer keeps the last checkpoint anyway; no others are needed
    base.update({'--ckpt-every': '100000', '--lr': lr, '--seed': str(seed)})
    args = ['--data-dir', data]
    for s in ('train', 'val', 'test'):
        args += [f'--{s}-file', lists[s]]
    for key, value in base.items():
        args += [key] if value is None else [key, value]
    name = f'{setup.which}_{arm}_fold{fold}_seed{seed}' + (f'_lr{lr}' if setup.which == 'pvc' else '')
    return {'id': name, 'arm': arm, 'fold': fold, 'seed': seed, 'lr': lr, 'data': data,
            'lists': lists, 'args': args}


def tiers(setup, lr=None, batch=None):
    """{tier: [runs in the order in which they are started]}. A run can be in several tiers.

    Without a learning rate or batch size, those of settings.json are used, or the defaults."""
    chosen = setup.settings()
    if setup.which == 'citrus':
        def runs(arms):
            return [make_run(setup, a, f, s, '6e-5', 2) for s in CITRUS_SEEDS
                    for f in range(len(CITRUS_SCENES)) for a in arms]
        return {'arms': runs(('C3', 'C1', 'C5', 'C2')), 'physics': runs(('C4',))}
    lr = lr or chosen.get('lr', PVC_LRS[0])
    batch = batch or chosen.get('batch', PVC_BATCH)

    def run(arm, fold, seed, rate=lr):
        return make_run(setup, arm, fold, seed, rate, batch)
    main, folds = ('D0', 'D5', 'D1', 'D3'), range(len(PVC_GROUPS))
    return {
        'quick': [run(a, 0, 0, PVC_LRS[0]) for a in ('D0', 'D5', 'D1')],
        'tune': [run(a, 0, 0, rate) for rate in PVC_LRS for a in ('D0', 'D5')],
        'split': [run(a, 0, s) for s in PVC_SEEDS for a in main],
        'folds': [run(a, f, s) for s in PVC_SEEDS for f in folds[1:] for a in main],
        'features': [run(a, f, s) for s in PVC_SEEDS for f in folds for a in ('P0', 'P5', 'P1')],
        'border': [run('D4', f, s) for s in PVC_SEEDS for f in folds],
    }


def finished(setup, run):
    """Scores of a finished run, None if it is not finished. Stops if it had other options or data."""
    path = setup.path(run['id'], 'scores.json')
    if not os.path.exists(path):
        return None
    with open(setup.path(run['id'], 'run.json')) as f:
        info = json.load(f)
    if info['args'] != run['args']:
        old, new = (' '.join(a) for a in (info['args'], run['args']))
        raise SystemExit(f'ERROR: {setup.path(run["id"])} was trained with other options than '
                         f'planned now. Move it away or use another --out.\n  there: {old}\n  now:   {new}')
    if setup.data_sha1() not in (None, info.get('data_sha1')):
        raise SystemExit(f'ERROR: {setup.path(run["id"])} was trained on other data than is in '
                         f'{setup.data} now. Move it away or use another --out.')
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------
class Report:
    def __init__(self):
        self.failed = 0

    def __call__(self, ok, text, hint=''):
        self.failed += not ok
        print(('  ok      ' if ok else '  FAILED  ') + text + ('' if ok or not hint else f'\n          {hint}'))
        return ok


def git_state():
    """(commit or 'unknown', True if tracked files are changed)."""
    def git(*args):
        return subprocess.run(['git', '-C', _ROOT, *args], stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, encoding='utf-8')
    head = git('rev-parse', 'HEAD')
    if head.returncode:
        return 'unknown', False
    return head.stdout.strip(), bool(git('status', '--porcelain', '--untracked-files=no').stdout.strip())


def check_data(setup, report):
    import numpy as np
    import torch
    from PIL import Image
    from models.encoders.physics_encoder import ThermographicFeatures
    pvc = setup.which == 'pvc'
    root = os.path.join(_ROOT, setup.data)
    if not report(os.path.exists(os.path.join(root, 'prepared.json')), f'prepared data in {setup.data}',
                  'Run: ' + Setup(setup.which).command('prepare', setup.which, '<downloaded .zip or folder>')):
        return
    size = (256, 320) if pvc else (480, 360)
    folder = root if pvc else os.path.join(root, 'both')
    names = [f'Z_{p:03d}' for g in PVC_GROUPS for p in g] if pvc else \
        [citrus_name(s, w) for s in CITRUS_SCENES for w in CITRUS_WINDOWS]
    features, bad = ThermographicFeatures(), []
    for name in names:
        try:
            x = np.load(os.path.join(folder, 'Thermal', f'{name}.npy'))
            t = np.load(os.path.join(folder, 'Times', f'{name}.npy')) if pvc else np.arange(8) * 2.5
            q = np.array(Image.open(os.path.join(folder, 'Label', f'{name}.png')))
            fine = x.shape == (8,) + size and q.shape == size and set(np.unique(q)) == {0, 1} \
                and len(t) == 8 and (np.diff(t) > 0).all()
            x, t = torch.from_numpy(x)[None], torch.as_tensor(t, dtype=torch.float32)[None]
            # Also with the mean frame, where the spread over time is zero
            fine = fine and all(torch.isfinite(features(y, t)).all()
                                for y in (x, x.mean(1, keepdim=True).expand_as(x)))
        except (OSError, ValueError) as e:
            fine = False
            print(f'          {name}: {e}')
        if not fine:
            bad.append(name)
    report(not bad, f'{len(names)} samples: 8 frames of {size[0]}x{size[1]}, label 0/1, times '
                    'increasing, temporal features finite',
           f'{len(bad)} are not, e.g. {bad[:4]}. Prepare the data again with --force')

    # Lists as planned, and every list of every arm complete
    expected, wrong = pvc_folds() if pvc else citrus_folds(), []
    for arm in ARMS[setup.which]:
        for fold, split in enumerate(expected):
            run, units = make_run(setup, arm, fold, 0, '1', 2), []
            for s, plan in zip(('train', 'val', 'test'), split):
                path = os.path.join(_ROOT, run['lists'][s])
                found = open(path).read().split() if os.path.exists(path) else []
                units.append({unit_name(setup.which, n) for n in found})
                data = os.path.join(_ROOT, run['data'])
                if units[-1] != {unit_name(setup.which, f'Z_{p:03d}' if pvc else p) for p in plan} \
                        or not all(os.path.exists(os.path.join(data, d, n + e)) for n in found
                                   for d, e in (('RGB', '.png'), ('Thermal', '.npy'), ('Label', '.png'))):
                    wrong.append(run['lists'][s])
            if units[0] & units[1] or units[0] & units[2] or units[1] & units[2]:
                wrong.append(f'overlap in {arm} fold {fold}')
    report(not wrong, f'{len(expected)} folds for {len(ARMS[setup.which])} arms, no '
                      f'{"plate" if pvc else "clip"} in two lists of a fold', f'{wrong[:3]}')


def unit_name(which, sample):
    """Plate or clip of a sample: H_004 and F_004 → Z_004, SCENE3_W016 → SCENE3."""
    return 'Z_' + sample.split('_')[1] if which == 'pvc' else sample.split('_W')[0]


def check(setup):
    """Print what is there and what is missing. Returns the number of failures."""
    report = Report()
    print(f'Checks for {setup.which}' + (' (smoke test)' if setup.smoke else ''))
    import torch
    report(True, f'Python {sys.version.split()[0]}, PyTorch {torch.__version__}')
    if setup.smoke:
        print('  -       GPU not needed for the smoke test')
    elif report(torch.cuda.is_available(), 'GPU usable from PyTorch',
                'torch.cuda.is_available() is False. Try nvidia-smi and the environment of the README, '
                'or SMOKE=1 to test the steps without a GPU'):
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f'          GPU {i}: {p.name}, {p.total_memory / 2 ** 30:.1f} GB')
        if setup.which == 'citrus' and torch.cuda.get_device_properties(0).total_memory < 15 * 2 ** 30:
            print('          NOTE: the citrus runs are estimated to need 16 GB. The pilot will tell.')
    os.makedirs(setup.path(), exist_ok=True)
    free = shutil.disk_usage(setup.path()).free / 2 ** 30
    report(setup.smoke or free >= MIN_FREE_GB, f'{free:.0f} GB free for {setup.out}',
           f'at least {MIN_FREE_GB} GB are needed')
    helptext = subprocess.run([sys.executable, TRAINER, '--help'], cwd=_ROOT, encoding='utf-8',
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout
    known = set(re.findall(r'--[a-z0-9-]+', helptext))
    used = {a for runs in tiers(setup).values() for r in runs for a in r['args'] if a.startswith('--')}
    report(used <= known, f'{TRAINER} knows the {len(used)} options used', f'unknown: {sorted(used - known)}')
    if setup.which == 'citrus' and not setup.smoke:
        report(os.path.exists(os.path.join(_ROOT, VMAMBA_WEIGHTS)), f'{VMAMBA_WEIGHTS}',
               'ImageNet VMamba-Tiny weights, see Step 5 of the top-level README')
        p = subprocess.run([sys.executable, '-c', 'import models.encoders.dual_vmamba'], cwd=_ROOT,
                           encoding='utf-8', stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        report(p.returncode == 0, 'VMamba can be imported', ((p.stdout or '').strip().splitlines() or [''])[-1])
    check_data(setup, report)
    commit, changed = git_state()
    print(f'  -       code: commit {commit[:12]}' + (', with uncommitted changes' if changed else ''))
    if changed and not setup.smoke:
        print('          NOTE: commit them first, so that the results can be traced to their code')
    print('All checks passed.' if not report.failed else f'{report.failed} check(s) failed.')
    return report.failed


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------
def printed_scores(log):
    """{'val': object IoU of best.pth, 'test': ...} as printed at the end of a train.log."""
    with open(log, encoding='utf-8') as f:
        text = f.read()
    best = re.findall(r'Best mIoU:.*IoU_fruit=([0-9.]+|nan), validation split', text)
    test = re.findall(r'Test mIoU:\s+[0-9.]+\s+\(IoU_fruit=([0-9.]+|nan)\)', text)
    if 'Training complete' not in text or not best or not test:
        raise SystemExit(f'ERROR: {log} does not end with a validation and a test score')
    return {'val': float(best[-1]), 'test': float(test[-1])}


def score(setup, run_dir):
    """Write scores.json of a trained run. The pooled scores must be those the trainer printed."""
    from tools.eval_per_sample import evaluate
    with open(os.path.join(run_dir, 'run.json')) as f:
        info = json.load(f)
    lists = {s: os.path.join(_ROOT, info['lists'][s]) for s in ('val', 'test')}
    result = evaluate(os.path.join(run_dir, 'ckpt', 'best.pth'), os.path.join(_ROOT, info['data']), lists)
    printed = printed_scores(os.path.join(run_dir, 'train.log'))
    for s in lists:
        here = result[s]['pooled']['object_iou']
        if not abs(here - printed[s]) <= 0.002:
            raise SystemExit(f'ERROR: {run_dir}: object IoU on the {s} list is {here:.4f} here and '
                             f'{printed[s]:.4f} in train.log. The scores per sample are not written.')
    write_json(os.path.join(run_dir, 'scores.json'), result)
    ckpt = os.path.join(run_dir, 'ckpt')
    for name in os.listdir(ckpt):
        if name != 'best.pth':
            os.remove(os.path.join(ckpt, name))


def tail(path, lines=12):
    if not os.path.exists(path):
        return ''
    with open(path, encoding='utf-8', errors='replace') as f:
        return ''.join('      | ' + line for line in f.readlines()[-lines:])


def visible_gpu(index):
    """Name of a GPU for CUDA_VISIBLE_DEVICES. PyTorch counts within the list that is set already."""
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    return visible.split(',')[index].strip() if visible else str(index)


def child_options(gpu, lock):
    """Options of subprocess.Popen for a training: its GPU, and a share in the lock of the folder."""
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = visible_gpu(gpu)
    return {'cwd': _ROOT, 'env': env, 'pass_fds': (lock.fileno(),) if lock else ()}


def new_run_folder(folder, info):
    """Replace folder by one that holds only run.json. Can be interrupted at any point: the folder
    is either the old one or complete, and leftovers under other names are removed next time."""
    head, name = os.path.split(folder)
    new, old = (os.path.join(head, f'.{name}.{end}') for end in ('new', 'old'))
    for left in (new, old):
        if os.path.exists(left):
            shutil.rmtree(left)
    write_json(os.path.join(new, 'run.json'), info)
    if os.path.exists(folder):
        os.rename(folder, old)
    os.rename(new, folder)
    shutil.rmtree(old, ignore_errors=True)


def execute(setup, run, gpu, say, processes, lock=None):
    """Train and score one run. Returns True if it is finished afterwards."""
    folder = setup.path(run['id'])
    info_path, console = os.path.join(folder, 'run.json'), os.path.join(folder, 'console.log')

    def call(command, mode):
        with open(console, mode) as log:
            p = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, **child_options(gpu, lock))
            processes.add(p)
            try:
                return p.wait()
            finally:
                processes.discard(p)

    info = {}
    if os.path.exists(folder):
        if not os.path.exists(info_path):
            raise SystemExit(f'ERROR: {folder} holds no run.json, so it is not from this tool. Move it away.')
        with open(info_path) as f:
            info = json.load(f)
    if not (info.get('args') == run['args'] and info.get('data_sha1') == setup.data_sha1()
            and 'seconds' in info):                                     # not trained to the end
        commit, changed = git_state()
        info = dict(run, data_sha1=setup.data_sha1(), commit=commit, uncommitted_changes=changed,
                    gpu=gpu, started=time.strftime('%Y-%m-%d %H:%M:%S'))
        new_run_folder(folder, info)
        begin = time.time()
        if call([sys.executable, TRAINER, *run['args'], '--log-dir', folder], 'w'):
            say(f'FAILED {run["id"]}: training stopped, see {console}\n{tail(console)}')
            return False
        info['seconds'] = round(time.time() - begin, 1)
        write_json(info_path, info)
    code = call([sys.executable, os.path.abspath(__file__), 'score', setup.which, folder], 'a')
    if code:
        say(f'FAILED {run["id"]}: scoring stopped, see {console}\n{tail(console)}')
        if code > 0:                    # an error, not a kill: the next call trains it again
            del info['seconds']
            write_json(info_path, info)
    return not code


# ---------------------------------------------------------------------------
# full
# ---------------------------------------------------------------------------
def gpus():
    """GPU indices to use: GPU_A and GPU_B if both exist, each JOBS_PER_GPU times. They count within
    CUDA_VISIBLE_DEVICES if that is set."""
    import torch
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if not count:
        return [None]
    wanted = [int(os.environ.get(k, d)) for k, d in (('GPU_A', 0), ('GPU_B', 1))]
    found = sorted({g for g in wanted if g < count})
    if not found:
        raise SystemExit(f'ERROR: GPU_A and GPU_B name {wanted}, but there are {count} GPUs')
    return found * max(int(os.environ.get('JOBS_PER_GPU', 1)), 1)


def choose_lr(setup, runs):
    """Learning rate with the best mean object IoU over the validation plates, D0 and D5 together."""
    means = {}
    for rate in PVC_LRS:
        values = [v for r in runs if r['lr'] == rate
                  for v in finished(setup, r)['val']['object_iou'].values()]
        means[rate] = statistics.mean(values)
        print(f'  learning rate {rate}: mean object IoU {means[rate]:.3f} on the validation plates')
    best = max(PVC_LRS, key=lambda rate: means[rate])        # the first of equal ones
    setup.save_settings(lr=best, lr_scores=means)
    print(f'  chosen for every arm, fold and seed from now on: {best}')


def lock_output(setup):
    """Refuse to work in a folder that another call is using. The lock ends with the last process that
    holds it: this one and the trainings it started."""
    os.makedirs(setup.path(), exist_ok=True)
    lock, give_up = open(setup.path('.lock'), 'w'), time.time() + LOCK_WAIT
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return lock
        except OSError:
            if time.time() < give_up:
                time.sleep(0.5)
                continue
        lock.close()
        raise SystemExit(f'ERROR: another pilot or training is running in {setup.path()}, or a training '
                         'was left behind by a killed one (look for train_synthetic.py in ps aux). Two '
                         'of them would delete each other\'s unfinished runs. To use a second GPU set '
                         'GPU_B, to run several trainings on one GPU set JOBS_PER_GPU.')


@contextlib.contextmanager
def stop_like_ctrl_c():
    """A plain kill, or a closed terminal, stops the trainings too. After nohup a closed terminal does not."""
    def interrupt(*_):
        raise KeyboardInterrupt
    before = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGHUP)}
    for s, handler in before.items():
        if handler != signal.SIG_IGN:
            signal.signal(s, interrupt)
    try:
        yield
    finally:
        for s, handler in before.items():
            signal.signal(s, handler)


def full(setup, tier, lock=None):
    chosen = setup.settings()
    if not setup.smoke and 'pilot' not in chosen:
        raise SystemExit('ERROR: run the pilot first: ' + setup.command('pilot', setup.which))
    if setup.which == 'pvc' and tier not in ('quick', 'tune') and 'lr' not in chosen:
        raise SystemExit(f'ERROR: the tier "{tier}" needs the learning rate chosen by: '
                         + setup.command('full pvc tune'))
    runs = tiers(setup)[tier]
    for arm in sorted({COST_LIKE[setup.which].get(r['arm'], r['arm']) for r in runs}):
        if chosen.get('pilot', {}).get('arms', {}).get(arm, 0) is None:
            raise SystemExit(f'ERROR: the pilot run of {arm} failed, so "{tier}" would fail too. '
                             'Run the pilot again: ' + setup.command('pilot', setup.which))
    if check(setup):
        return 1
    todo = [r for r in runs if finished(setup, r) is None]
    workers = gpus()
    print(f'\n{tier}: {len(runs)} runs, {len(runs) - len(todo)} finished before, {len(todo)} to do, '
          f'{len(workers)} at a time')
    jobs, printing, processes = queue.Queue(), threading.Lock(), set()
    for r in todo:
        jobs.put(r)
    state, stop = {'done': 0, 'failed': 0}, threading.Event()

    def say(text):
        if stop.is_set():               # what ends now was stopped, it did not fail
            return
        with printing:
            print(f'[{time.strftime("%H:%M:%S")}] {text}', flush=True)

    def work(gpu):
        in_a_row = 0                    # for each worker: a faulty GPU must not stop the other one
        while not stop.is_set():
            try:
                run = jobs.get_nowait()
            except queue.Empty:
                return
            begin = time.time()
            say(f'start  {run["id"]}' + ('' if gpu is None else f'  (GPU {gpu})'))
            try:
                ok = execute(setup, run, gpu, say, processes, lock)
            except SystemExit as e:
                say(str(e))
                ok = False
            except Exception as e:      # a full disk, for example: report it, do not end silently
                say(f'FAILED {run["id"]}: {type(e).__name__}: {e}')
                ok = False
            if stop.is_set():
                return
            with printing:
                state['done' if ok else 'failed'] += 1
                left = len(todo) - state['done'] - state['failed']
            if ok:
                say(f'done   {run["id"]}  {(time.time() - begin) / 60:.1f} min, {left} left')
            in_a_row = 0 if ok else in_a_row + 1
            if in_a_row == 3:
                say('Stopped after three failures in a row' + ('' if gpu is None else f' on GPU {gpu}'))
                return

    threads = [threading.Thread(target=work, args=(g,), daemon=True) for g in workers]
    try:
        with stop_like_ctrl_c():
            for t in threads:
                t.start()
            for t in threads:
                while t.is_alive():
                    t.join(0.5)
    except KeyboardInterrupt:
        stop.set()
        for p in list(processes):
            p.terminate()
        for p in list(processes):
            try:
                p.wait(20)
            except subprocess.TimeoutExpired:
                p.kill()
        print('\nInterrupted. Finished runs are kept; the same command continues with the others.')
        return 130
    print(f'{tier}: {state["done"]} done, {state["failed"]} failed, {jobs.qsize()} not started')
    if state['done'] < len(todo):
        print('The same command tries the missing runs again.')
        return 1
    if tier == 'tune':
        choose_lr(setup, runs)
    return 0


# ---------------------------------------------------------------------------
# pilot
# ---------------------------------------------------------------------------
def measured_training(out_json, args):
    """Run the trainer in this process and record peak GPU memory and the time of a validation."""
    import torch
    from tools import train_synthetic
    times, original = [], train_synthetic.validate

    def timed(*a, **k):
        begin = time.time()
        try:
            return original(*a, **k)
        finally:
            times.append(time.time() - begin)
    train_synthetic.validate = timed
    sys.argv = [TRAINER, *args]
    begin = time.time()
    train_synthetic.main()
    peak = torch.cuda.max_memory_reserved() / 2 ** 30 if torch.cuda.is_available() else 0.0
    write_json(out_json, {'peak_gb': peak, 'validation_s': min(times), 'validations': sum(times),
                          'total_s': time.time() - begin})


def pilot_run(setup, run, gpu, lock=None):
    """Short run of the full size. Returns {'peak_gb', 'minutes' of a full run}, None if it failed."""
    folder = setup.path('pilot', run['id'])
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    args, planned = list(run['args']), {}
    for key in ('--stage1-epochs', '--stage2-epochs'):
        i = args.index(key) + 1
        planned[key] = int(args[i])
        args[i] = str(min(planned[key], 4))
    out, console = os.path.join(folder, 'pilot.json'), os.path.join(folder, 'console.log')
    begin = time.time()
    with open(console, 'w') as log:
        code = subprocess.run([sys.executable, os.path.abspath(__file__), 'measure', setup.which, out,
                               '--', *args, '--log-dir', folder], stdout=log, stderr=subprocess.STDOUT,
                              **child_options(gpu, lock)).returncode
    wall = time.time() - begin
    if code:
        print(f'  FAILED {run["arm"]}, see {console}\n{tail(console)}')
        return None
    with open(out) as f:
        m = json.load(f)
    with open(os.path.join(folder, 'train.log'), encoding='utf-8') as f:
        text = f.read()
    epochs = {s: [float(t) for t in re.findall(rf'^\[S{s}\] Epoch .*t=([0-9.]+)s', text, re.M)] for s in (1, 2)}
    # The first epoch is slower and left out
    per_epoch = {s: statistics.median(t[1:] or t) if t else 0.0 for s, t in epochs.items()}
    start_up = max(wall - sum(epochs[1]) - sum(epochs[2]) - m['validations'], 0.0)
    val_every = int(args[args.index('--val-every') + 1])
    seconds = (2 * start_up + planned['--stage1-epochs'] * per_epoch[1]
               + planned['--stage2-epochs'] * per_epoch[2]
               + (planned['--stage2-epochs'] / val_every + 3) * m['validation_s'])
    shutil.rmtree(os.path.join(folder, 'ckpt'), ignore_errors=True)
    print(f'  {run["arm"]}  {ARMS[setup.which][run["arm"]][0]:<28} peak {m["peak_gb"]:5.1f} GB   '
          f'{per_epoch[2]:6.2f} s per epoch   {seconds / 60:6.1f} min per run', flush=True)
    return {'peak_gb': round(m['peak_gb'], 2), 'minutes': round(seconds / 60, 2)}


def pilot(setup, lock=None):
    if check(setup):
        return 1
    chosen, workers = setup.settings(), gpus()
    like = COST_LIKE[setup.which]
    arms = [a for a in ARMS[setup.which] if a not in like]
    batches = (PVC_BATCH, PVC_SMALL_BATCH) if setup.which == 'pvc' else (2,)
    if any(finished(setup, r) for runs in tiers(setup).values() for r in runs):
        batches = (chosen.get('batch', batches[0]),)        # results exist: keep their batch size
    for batch in batches:
        size = 'tiny images (smoke test)' if setup.smoke else f'full size, batch {batch}'
        print(f'\nPilot: up to 4 epochs per stage, {size}'
              + ('' if workers[0] is None else f', GPU {workers[0]}'))
        lr = PVC_LRS[0] if setup.which == 'pvc' else '6e-5'
        measured = {}
        for a in arms:
            measured[a] = pilot_run(setup, make_run(setup, a, 0, 0, lr, batch), workers[0], lock)
            if measured[a] is None and a not in OPTIONAL:
                break
        # The batch size is that of the main arms
        needed = [m for a, m in measured.items() if a not in OPTIONAL]
        complete, peak = None not in needed, max((m['peak_gb'] for m in needed if m), default=0)
        if complete and (setup.which == 'citrus' or peak <= PVC_MAX_GB or batch == batches[-1]):
            break
        if batch != batches[-1]:
            print(f'  batch {batch} ' + (f'needs {peak:.1f} GB, more than {PVC_MAX_GB:g}' if complete
                                         else 'failed') + f': trying batch {batches[-1]} for every arm')
    if not complete:
        print('The pilot failed. ' + ('The citrus runs are estimated to need a GPU with 16 GB; batch and '
                                      'image size are part of the plan and are not reduced.'
                                      if setup.which == 'citrus' else 'Nothing was started.'))
        return 1
    setup.save_settings(batch=batch, pilot={'arms': measured, 'when': time.strftime('%Y-%m-%d %H:%M')})
    print('\nProjected time' + (f', {len(workers)} runs at a time (if they do not slow each other down)'
                                if len(workers) > 1 else ''))
    for tier, runs in tiers(setup).items():
        left = [r for r in runs if finished(setup, r) is None]
        costs = [measured[like.get(r['arm'], r['arm'])] for r in left]
        if None in costs:
            print(f'  {tier:<8} not possible: its pilot run failed')
            continue
        hours = sum(c['minutes'] for c in costs) / 60 / len(workers)
        print(f'  {tier:<8} {len(left):>3} runs  {hours:6.1f} h   {TIERS[setup.which][tier]}')
    if setup.which == 'pvc':
        print('  (runs that are in two tiers are trained once)')
    first = 'quick' if setup.which == 'pvc' else 'arms'
    print('Start one with: ' + setup.command('full', setup.which, first))
    return 0


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='Training runs on the real recordings')
    parser.add_argument('step', choices=['check', 'list', 'pilot', 'full', 'score', 'measure'],
                        help='score and measure are used by the other steps')
    parser.add_argument('set', choices=['pvc', 'citrus'])
    parser.add_argument('what', nargs='?', help='tier (list, full), run folder (score)')
    parser.add_argument('--smoke', action='store_true',
                        help='tiny images and 2 epochs, on the CPU if there is no GPU: tests the '
                             'chain, the scores mean nothing')
    parser.add_argument('--data', default=None, help='prepared data (default: as written by '
                                                     'tools/prepare_real_data.py)')
    parser.add_argument('--out', default=None, help='folder for the runs (default: logs/real)')
    argv, trainer_args = sys.argv[1:], []
    if argv[:1] == ['measure'] and '--' in argv:
        i = argv.index('--')
        argv, trainer_args = argv[:i], argv[i + 1:]
    args = parser.parse_args(argv)
    setup = Setup(args.set, args.smoke, args.data, args.out)
    if args.step == 'measure':
        return measured_training(args.what, trainer_args)
    if args.step == 'score':
        return score(setup, args.what)
    if args.step == 'check':
        return 1 if check(setup) else 0
    if args.step == 'pilot':
        lock = lock_output(setup)
        try:
            with stop_like_ctrl_c():
                return pilot(setup, lock)
        except KeyboardInterrupt:       # subprocess.run() has ended the training
            print('\nInterrupted.')
            return 130
    if args.step == 'full' or args.what:
        if args.what not in TIERS[args.set]:
            parser.error((f'unknown tier "{args.what}"' if args.what else 'give a tier') + f'; {args.set} has: '
                         + '; '.join(f'{t} ({d})' for t, d in TIERS[args.set].items()))
    if args.step == 'full':
        return full(setup, args.what, lock_output(setup))
    for tier, runs in tiers(setup).items():
        if args.what in (None, tier):
            print(f'# {tier}: {TIERS[args.set][tier]}')
            for r in runs:
                print(f'python {TRAINER} {" ".join(r["args"])} --log-dir {setup.out}/{r["id"]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
