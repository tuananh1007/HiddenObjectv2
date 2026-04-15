"""
Aggregate all IJCV revision experiment results into a single summary report.

Run this after all experiments complete to produce a consolidated report
with multi-seed means±std, temporal ablation tables, and comparison tables.

Usage:
    python tools/aggregate_ijcv_results.py
    python tools/aggregate_ijcv_results.py --out-dir figures_paper
"""

import os, sys, json, glob, re
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)


def parse_train_log(log_dir):
    """Extract best mIoU and final gamma from a training log directory."""
    result = {'best_miou': None, 'gamma': None, 'pde_loss': None}

    # Find the training log file
    log_files = glob.glob(os.path.join(log_dir, 'train.log'))
    if not log_files:
        log_files = glob.glob(os.path.join(log_dir, '*.log'))

    for log_file in log_files:
        try:
            with open(log_file) as f:
                lines = f.readlines()
        except Exception:
            continue

        for line in lines:
            # Look for best mIoU
            m = re.search(r'[Bb]est.*?mIoU[:\s=]+([0-9.]+)', line)
            if m:
                val = float(m.group(1))
                if val < 1.0:
                    val *= 100  # convert to percentage
                result['best_miou'] = val

            # Look for gamma
            m = re.search(r'gamma[:\s=]+([+-]?[0-9.]+)', line)
            if m:
                result['gamma'] = float(m.group(1))

            # Look for PDE loss
            m = re.search(r'PDE[:\s=]+([0-9.]+)', line)
            if m:
                result['pde_loss'] = float(m.group(1))

    return result


def collect_multiseed(pattern, label):
    """Collect results from multi-seed experiment directories."""
    dirs = sorted(glob.glob(os.path.join(_ROOT, 'logs', pattern)))
    if not dirs:
        return None

    mious = []
    for d in dirs:
        r = parse_train_log(d)
        if r['best_miou'] is not None:
            mious.append(r['best_miou'])

    if not mious:
        return None

    return {
        'label': label,
        'n_seeds': len(mious),
        'values': mious,
        'mean': float(np.mean(mious)),
        'std': float(np.std(mious)),
        'min': float(np.min(mious)),
        'max': float(np.max(mious)),
    }


def collect_temporal_ablation(pattern_prefix, label):
    """Collect temporal ablation results."""
    results = []
    for T in [1, 2, 4, 8]:
        d = os.path.join(_ROOT, 'logs', f'{pattern_prefix}_T{T}')
        if not os.path.exists(d):
            continue
        r = parse_train_log(d)
        if r['best_miou'] is not None:
            results.append({
                'T': T,
                'miou': r['best_miou'],
                'gamma': r.get('gamma'),
                'pde_loss': r.get('pde_loss'),
            })
    return {'label': label, 'results': results} if results else None


def load_json_reports():
    """Load all JSON evaluation reports."""
    reports = {}
    json_files = glob.glob(os.path.join(_ROOT, 'logs', 'eval_flir_*.json'))
    json_files += glob.glob(os.path.join(_ROOT, 'logs', 'adversarial_*.json'))
    json_files += glob.glob(os.path.join(_ROOT, 'logs', 'eval_occlusion_*.json'))

    for jf in json_files:
        try:
            with open(jf) as f:
                data = json.load(f)
            key = os.path.splitext(os.path.basename(jf))[0]
            reports[key] = data
        except Exception as e:
            print(f'  WARNING: Failed to load {jf}: {e}')

    return reports


def print_section(title):
    print(f'\n{"="*70}')
    print(f'  {title}')
    print(f'{"="*70}')


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', default=None)
    args = parser.parse_args()

    print_section('IJCV REVISION — EXPERIMENT RESULTS AGGREGATION')

    # ── 1. Multi-seed FLIR ──────────────────────────────────────────
    print_section('Multi-Seed FLIR Cross-Material (Table 7 with variance)')

    flir_seeds = {
        'Person':  collect_multiseed('multiseed_flir_person_seed*', 'Person'),
        'Vehicle': collect_multiseed('multiseed_flir_vehicle_seed*', 'Vehicle'),
    }

    for name, data in flir_seeds.items():
        if data:
            print(f'  {name}: {data["mean"]:.2f} ± {data["std"]:.2f}% '
                  f'(seeds: {data["values"]}, n={data["n_seeds"]})')
        else:
            print(f'  {name}: NOT FOUND')

    # ── 2. Multi-seed Low-Contrast ──────────────────────────────────
    print_section('Multi-Seed Low-Contrast (Table 9 with variance)')

    lc_seeds = {
        'Synthetic LC': collect_multiseed('multiseed_synth_lc_seed*', 'Synthetic LC'),
        'KFuji LC':     collect_multiseed('multiseed_kfuji_lc_seed*', 'KFuji LC'),
    }

    for name, data in lc_seeds.items():
        if data:
            print(f'  {name}: {data["mean"]:.2f} ± {data["std"]:.2f}% '
                  f'(seeds: {data["values"]}, n={data["n_seeds"]})')
        else:
            print(f'  {name}: NOT FOUND')

    # ── 3. Temporal Ablation ────────────────────────────────────────
    print_section('Temporal Frame Ablation (extends Table 11)')

    for prefix, label in [('temporal_ablation_lc', 'Low-Contrast'),
                           ('temporal_ablation_flir', 'FLIR Person')]:
        data = collect_temporal_ablation(prefix, label)
        if data and data['results']:
            print(f'\n  {label}:')
            print(f'  {"T":>4} {"mIoU":>10} {"gamma":>10} {"PDE":>10}')
            print(f'  {"-"*40}')
            for r in data['results']:
                g = f'{r["gamma"]:.4f}' if r['gamma'] is not None else 'N/A'
                p = f'{r["pde_loss"]:.1f}' if r['pde_loss'] is not None else 'N/A'
                print(f'  {r["T"]:>4} {r["miou"]:>9.2f}% {g:>10} {p:>10}')
        else:
            print(f'\n  {label}: NOT FOUND')

    # ── 4. FLIR Detailed Evaluation ─────────────────────────────────
    print_section('FLIR Detailed Per-Class IoU')

    json_reports = load_json_reports()
    for key in sorted(json_reports.keys()):
        if key.startswith('eval_flir'):
            r = json_reports[key]
            print(f'\n  {r.get("name", key)}:')
            print(f'    mIoU:       {r.get("mIoU", 0)*100:.2f}%')
            print(f'    BG IoU:     {r.get("bg_IoU", 0)*100:.2f}%')
            print(f'    Obj IoU:    {r.get("obj_IoU", 0)*100:.2f}%')
            print(f'    Detect%:    {r.get("detection_rate", 0)*100:.1f}%')
            if 'size_stratified' in r:
                print(f'    Size-stratified:')
                for s in r['size_stratified']:
                    print(f'      {s["size_bin"]:<20} n={s["n"]:>3} '
                          f'obj_iou={s["mean_obj_iou"]:.4f} '
                          f'det={s["detection_rate"]:.1%}')

    # ── 5. Adversarial on FLIR ──────────────────────────────────────
    print_section('Adversarial Robustness on FLIR Person')

    for key in sorted(json_reports.keys()):
        if key.startswith('adversarial'):
            r = json_reports[key]
            print(f'  {r.get("name", key)}:')
            if 'results' in r:
                for entry in r['results']:
                    print(f'    eps={entry.get("epsilon", "?"):<6} '
                          f'FGSM={entry.get("fgsm_miou", 0)*100:.2f}% '
                          f'PGD={entry.get("pgd_miou", 0)*100:.2f}%')

    # ── 6. Occlusion Analysis ───────────────────────────────────────
    print_section('KFuji Occlusion-Level Analysis')

    for key in sorted(json_reports.keys()):
        if 'occlusion' in key:
            r = json_reports[key]
            if 'by_trivial_difficulty' in r:
                print(f'  By trivial baseline difficulty:')
                for s in r['by_trivial_difficulty']:
                    print(f'    {s["bin"]:<30} n={s["n"]:>3} '
                          f'model={s["mean_model_miou"]:.4f} '
                          f'trivial={s["mean_trivial_miou"]:.4f} '
                          f'adv={s["mean_advantage"]:+.4f}')

    # ── Save consolidated report ────────────────────────────────────
    out_dir = args.out_dir or os.path.join(_ROOT, 'logs')
    out_file = os.path.join(out_dir, 'ijcv_revision_summary.json')

    summary = {
        'multiseed_flir': {k: v for k, v in flir_seeds.items() if v},
        'multiseed_lowcontrast': {k: v for k, v in lc_seeds.items() if v},
        'json_reports': list(json_reports.keys()),
    }
    with open(out_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'\n\nSaved summary → {out_file}')


if __name__ == '__main__':
    main()
