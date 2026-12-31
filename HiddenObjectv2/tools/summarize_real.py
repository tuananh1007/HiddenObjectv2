"""
Tables and verdicts of the runs on the real recordings (scripts/run_real.sh summary).

The rules below were fixed before any of these runs was made. Do not change them after looking
at results; if a rule turns out to be wrong, say so next to the result.

PVC. The unit is the plate: object IoU on its test fold, averaged over the seeds. 19 plates.
  Primary comparisons, paired over the plates:
    time       D0 - D5   8 frames in order against the best single frame
    order      D0 - D1   against the same frames shuffled (one fixed order per sample, not the
                         recorded one). Their mean does not change, and a part of the network
                         sees only that: a lower limit for what the order adds
    physics    D3 - D0   physics loss on against off. D3 also has 100 epochs of Stage 1 more
  "helps" or "hurts" needs both: a sign-flip test over the plates with p < 0.05 after Holm's
  correction for the three comparisons, and a mean difference of at least 0.03. Everything else
  is "inconclusive", which does not mean "no effect".
  If D0 is not better than the pixel regression of tools/real_baselines.py at the same resolution
  on average, the network adds nothing over looking at each pixel alone, whatever the comparisons
  say.
  Descriptive, without a verdict: D4 - D3, all baselines, the runs with the features encoder.
  No verdict either if a run is missing or if the runs were made with different code (git commit).

Citrus. The unit is the clip: mean object IoU of its 15 windows, averaged over the seeds. 8 clips.
    colour     C3 - colour regression      thermal    C3 - C1
  "beats" needs at least 7 of the 8 clips better and a bootstrap interval of the mean difference
  above 0. Exploratory: 8 clips of one tree settle nothing.

The interval is a 95% percentile bootstrap over the units. The test looks at all 2^n ways to flip
the signs of the differences. Plates of one test fold share their networks, so they are not fully
independent; the fold means are printed for that reason.

Usage (from the code root, HiddenObjectv2/):
    python tools/summarize_real.py pvc
"""

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from tools.prepare_real_data import CITRUS_SCENES, PVC_GROUPS
from tools.real_runs import ARMS, TIERS, Setup, finished, tiers, unit_name, write_json

ALPHA, MIN_DIFFERENCE = 0.05, 0.03
PRIMARY = (('time', 'D0', 'D5'), ('order', 'D0', 'D1'), ('physics', 'D3', 'D0'))
SECONDARY = (('border-aware bundle', 'D4', 'D3'), ('features: time', 'P0', 'P5'),
             ('features: order', 'P0', 'P1'))
CITRUS_NEEDED = 7
# Judged by eye on the first, middle and last RGB image of each clip, before any run
VISIBLE = dict(zip(CITRUS_SCENES, ('mostly', 'mostly', 'partly', 'partly', 'mostly', 'barely',
                                   'partly', 'mostly')))


def bootstrap_interval(d, n=20000, seed=0):
    """95% percentile interval of the mean of the paired differences d."""
    d = np.asarray(d, dtype=float)
    means = d[np.random.RandomState(seed).randint(0, len(d), (n, len(d)))].mean(1)
    return tuple(float(v) for v in np.percentile(means, [2.5, 97.5]))


def sign_flip_p(d):
    """Two-sided exact p-value for a mean difference of 0: all 2^n sign patterns."""
    d = np.asarray(d, dtype=float)
    if len(d) > 22:
        raise ValueError('too many units to go through all sign patterns')
    sums = np.zeros(1)
    for v in np.abs(d):
        sums = np.concatenate([sums + v, sums - v])
    return float(np.mean(np.abs(sums) >= abs(d.sum()) - 1e-9))


def holm(p):
    """Holm-corrected p-values, in the order given."""
    p, out, running = np.asarray(p, dtype=float), np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p, kind='stable')):
        running = max(running, (len(p) - rank) * p[i])
        out[i] = min(running, 1.0)
    return [float(v) for v in out]


def verdict(mean, p_corrected):
    if p_corrected < ALPHA and abs(mean) >= MIN_DIFFERENCE:
        return 'helps' if mean > 0 else 'hurts'
    return 'inconclusive'


def collect(setup, tier_names):
    """({arm: {unit: {seed: object IoU}}}, {arm: [ids of missing runs]}, {arm: {commits}})."""
    scores, missing, commits, seen = {}, {}, {}, set()
    planned = tiers(setup)
    for tier in tier_names:
        for run in planned[tier]:
            if run['id'] in seen:
                continue
            seen.add(run['id'])
            result = finished(setup, run)
            if result is None:
                missing.setdefault(run['arm'], []).append(run['id'])
                continue
            with open(setup.path(run['id'], 'run.json')) as f:
                info = json.load(f)
            commits.setdefault(run['arm'], set()).add(
                info['commit'][:12] + ('+changes' if info['uncommitted_changes'] else ''))
            by_unit = {}
            for sample, v in result['test']['object_iou'].items():
                by_unit.setdefault(unit_name(setup.which, sample), []).append(v)
            for unit, values in by_unit.items():
                scores.setdefault(run['arm'], {}).setdefault(unit, {})[run['seed']] = float(np.mean(values))
    return scores, missing, commits


def seed_means(per_unit):
    return {u: float(np.mean(list(s.values()))) for u, s in per_unit.items()}


def compare(a, b, units):
    """Paired comparison of two {unit: score}."""
    d = np.array([a[u] - b[u] for u in units])
    low, high = bootstrap_interval(d)
    return {'mean': float(d.mean()), 'low': low, 'high': high, 'better': int((d > 0).sum()),
            'units': len(units), 'p': sign_flip_p(d)}


def show(name, a, b, c, end=''):
    print(f'  {name:<26}{a + " - " + b:<20}{c["mean"]:+.3f}  [{c["low"]:+.3f}, {c["high"]:+.3f}]  '
          f'better on {c["better"]}/{c["units"]}{end}')


def table(columns, units, extra=None):
    """columns: {title: {unit: score}}; units without a score show '-'."""
    print(f'\n{"":<8}' + ''.join(f'{t:>12}' for t in columns) + (f'{"in RGB":>9}' if extra else ''))
    for u in units:
        print(f'{u:<8}' + ''.join(f'{c[u]:>12.3f}' if u in c else f'{"-":>12}' for c in columns.values())
              + (f'{extra[u]:>9}' if extra else ''))
    print(f'{"mean":<8}' + ''.join(f'{np.mean([c[u] for u in units]):>12.3f}'
                                   if all(u in c for u in units) else f'{"-":>12}'
                                   for c in columns.values()))


def baselines(setup):
    path = setup.path(f'baselines_{setup.which}.json')
    if not os.path.exists(path):
        print('No baselines yet: ' + setup.command('baselines', setup.which))
        return {}
    with open(path) as f:
        return json.load(f)


def progress(setup):
    print('Runs')
    for tier, runs in tiers(setup).items():
        done = sum(finished(setup, r) is not None for r in runs)
        print(f'  {tier:<8} {done:>3} of {len(runs):>3} finished   {TIERS[setup.which][tier]}')
    if 'lr' in setup.settings():
        print(f'  learning rate chosen on the validation plates of fold 0: {setup.settings()["lr"]}')


def one_version(commits, arms, allow_mixed):
    """True if a verdict on these arms may be given: all their runs were made with the same code."""
    used = sorted(set().union(*(commits.get(a, ()) for a in arms)))
    if len(used) > 1:
        print(f'\nMIXED CODE: the runs of {", ".join(arms)} were made with {", ".join(used)}')
        if not allow_mixed:
            print('No verdicts from mixed code. If the changes between these versions cannot affect a\n'
                  'training, --allow-mixed-code gives them, with this remark.')
            return False
    elif any('+' in c or c.startswith('unknown') for c in used):
        print(f'\nNOTE: the code of the runs cannot be traced exactly: {used[0]}')
    return True


def show_arms(which, arms, missing):
    for a in arms:
        print(f'  {a}: {ARMS[which][a][0]}'
              + (f'   INCOMPLETE: {len(missing[a])} runs missing' if a in missing else ''))


def summarize_pvc(setup, allow_mixed=False):
    out, main = {}, ('D0', 'D5', 'D1', 'D3')
    scores, missing, commits = collect(setup, ('split', 'folds', 'border', 'features'))
    rules = baselines(setup)
    plates = [f'Z_{p:03d}' for p in sorted(p for g in PVC_GROUPS for p in g)]
    published = [f'Z_{p:03d}' for p in PVC_GROUPS[0]]
    means = {a: seed_means(s) for a, s in scores.items()}
    arms = [a for a in ARMS['pvc'] if a in means]
    print('\nObject IoU per plate, mean over the seeds')
    show_arms('pvc', arms, missing)
    table({**{a: means[a] for a in arms}, **rules}, plates)

    if any(all(u in means[a] for u in published) for a in arms):
        print('\nPublished split only (plates 4, 9, 13): three plates, no verdict')
        for a in arms:
            if all(u in means[a] for u in published):
                seeds = sorted({s for u in published for s in scores[a][u]})
                by_seed = [np.mean([scores[a][u][s] for u in published if s in scores[a][u]]) for s in seeds]
                print(f'  {a}  mean object IoU {np.mean(by_seed):.3f}   per seed '
                      + ' '.join(f'{v:.3f}' for v in by_seed))
        print('  The data set\'s authors report an average IoU of 0.722 on these plates. Their input,\n'
              '  networks and averaging differ, so the numbers cannot be compared directly.')

    needed = [m for a in main for m in missing.get(a, ())]
    if needed:
        print(f'\nNo verdicts yet: {len(needed)} runs of {", ".join(main)} are missing in "split" and '
              f'"folds", e.g. {needed[0]}')
    elif one_version(commits, main, allow_mixed):
        out.update(primary_comparisons(means, scores, plates))
    if not needed and 'pixels_half' in rules:
        c = compare(means['D0'], rules['pixels_half'], plates)
        out['D0 against pixel regression'] = c
        print('\nAgainst a regression on the 8 values of each pixel alone, at the same resolution')
        show('', 'D0', 'pixels_half', c)
        if c['mean'] <= 0:
            print('  The network does not exceed it: it adds nothing over looking at each pixel alone,\n'
                  '  whatever the comparisons above say.')

    others = [(name, a, b) for name, a, b in SECONDARY
              if a in means and b in means and a not in missing and b not in missing]
    if others:
        print('\nDescriptive, no verdict')
    for name, a, b in others:
        out[name] = compare(means[a], means[b], plates)
        show(name, a, b, out[name])
        one_version(commits, (a, b), True)
    if 'border-aware bundle' in out:
        print('  D4 changes three things at once (k trained at object borders, physics loss only on images\n'
              '  that were not rescaled, lower learning rate in Stage 1), so it does not say which matters.')
    if 'features: time' in out:
        print('  The features encoder gets five fixed maps, and the backbone the mean frame. No single frame\n'
              '  reaches the network in P0, so P0 - P5 judges this encoder, not the value of 8 frames.')
    return out


def primary_comparisons(means, scores, plates):
    out, results = {}, [compare(means[a], means[b], plates) for _, a, b in PRIMARY]
    corrected = holm([c['p'] for c in results])
    print('\nPrimary comparisons over 19 plates: mean difference [95% interval]')
    for (name, a, b), c, p in zip(PRIMARY, results, corrected):
        c.update(p_holm=p, verdict=verdict(c['mean'], p))
        out[name] = c
        show(name, a, b, c, f'  p {c["p"]:.4f}, corrected {p:.4f}   → {c["verdict"].upper()}')
    print('  inconclusive does not mean that there is no effect.')

    print('\nThe same differences per test fold (plates of a fold share their networks)')
    for name, a, b in PRIMARY:
        fold = [np.mean([means[a][f'Z_{p:03d}'] - means[b][f'Z_{p:03d}'] for p in g]) for g in PVC_GROUPS]
        print(f'  {name:<10}' + ' '.join(f'{v:+.3f}' for v in fold))
    print('Spread between seeds (standard deviation of the mean over the plates)')
    for a in sorted({x for _, *pair in PRIMARY for x in pair}):
        by_seed = [np.mean([scores[a][u][s] for u in plates]) for s in sorted(scores[a][plates[0]])]
        print(f'  {a:<10}{np.std(by_seed, ddof=1):.3f}   ' + ' '.join(f'{v:.3f}' for v in by_seed))
    return out


def summarize_citrus(setup, allow_mixed=False):
    out = {}
    scores, missing, commits = collect(setup, ('arms', 'physics'))
    rules = baselines(setup)
    means = {a: seed_means(s) for a, s in scores.items()}
    arms = [a for a in ('C3', 'C1', 'C5', 'C2', 'C4') if a in means]
    print('\nObject IoU per clip, mean over its windows and the seeds')
    show_arms('citrus', arms, missing)
    table({**{a: means[a] for a in arms}, **rules}, list(CITRUS_SCENES), VISIBLE)
    print('  in RGB: how much of the fruit is visible in the RGB images')
    needed = [m for a in ('C3', 'C1') for m in missing.get(a, ())]
    if needed or 'colour' not in rules:
        print('\nNo comparison yet: ' + (f'{len(needed)} runs of C3 and C1 are missing' if needed else
                                         'the baselines are missing'))
        return out
    if not one_version(commits, ('C3', 'C1'), allow_mixed):
        return out
    results = [compare(means['C3'], b, CITRUS_SCENES) for b in (rules['colour'], means['C1'])]
    print('\nComparisons over 8 clips: mean difference [95% interval]')
    for name, b, c, p in zip(('colour', 'thermal'), ('colour', 'C1'), results,
                             holm([c['p'] for c in results])):
        beats = c['better'] >= CITRUS_NEEDED and c['low'] > 0
        c.update(p_holm=p, verdict='beats' if beats else 'inconclusive')
        out[name] = c
        show(name, 'C3', b, c, f'  corrected p {p:.4f}   → {c["verdict"].upper()}')
    print('  Exploratory: 8 clips of one tree, filmed by hand. A gain from the 8 frames can come from\n'
          '  camera motion or sensor drift as well as from heat.')
    return out


def main():
    parser = argparse.ArgumentParser(description='Tables and verdicts of the runs on real recordings')
    parser.add_argument('set', choices=['pvc', 'citrus'])
    parser.add_argument('--allow-mixed-code', action='store_true',
                        help='give verdicts although the runs were made with different git commits')
    parser.add_argument('--smoke', action='store_true', help='summarize the smoke test')
    parser.add_argument('--data', default=None, help='as for tools/real_runs.py')
    parser.add_argument('--out', default=None, help='folder with the runs (default: logs/real)')
    args = parser.parse_args()
    setup = Setup(args.set, args.smoke, args.data, args.out)
    if args.smoke:
        print('SMOKE TEST: tiny images, 2 epochs. The numbers and verdicts below mean nothing.\n')
    progress(setup)
    out = (summarize_pvc if args.set == 'pvc' else summarize_citrus)(setup, args.allow_mixed_code)
    write_json(setup.path(f'summary_{args.set}.json'), out)


if __name__ == '__main__':
    main()
