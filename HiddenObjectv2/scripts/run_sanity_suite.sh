#!/usr/bin/env bash
# run_sanity_suite.sh
# ─────────────────────────────────────────────────────────────────────
# Checks to run before trusting a result on a dataset:
#   1. How far does a single threshold on the thermal data get?
#      (tools/eval_trivial_baseline.py --extended; needs train.txt and test.txt)
#   2. With a checkpoint: does the model beat that threshold, and does it use time?
#      (tools/eval_time_controls.py on the same test.txt)
#
# Usage (paths are relative to the code root, HiddenObjectv2/, or absolute):
#   bash scripts/run_sanity_suite.sh DATA_DIR [CKPT]
#
# What the numbers in the summary mean (object IoU, pooled over all test pixels):
#   All background          object IoU is 0. The mIoU beside it is what a model that finds
#                           nothing still scores (about 49% with 2% object pixels).
#   Best threshold, train   Best single-threshold rule whose threshold was chosen on the
#                           training labels. This is the number a trained model has to beat.
#   Best threshold, test    The same with the threshold tuned on the test labels: the most
#                           one global threshold can reach on these signals.
#                           In both rows the signal itself is the best one on the test split.
#   Model                   The checkpoint on the frames as recorded.
#   Reversed, shuffled      The same model with the frames in another order. The frame times
#                           stay as they are, so the model is told the frames are in order.
#   Mean frame repeated     Every frame replaced by the average frame: no change over time.
#
# Checks. The limits are conventions of this script, not statistics; set them with the
# environment variables given.
#   DATASET       FAIL if the train-chosen threshold reaches EASY (90)% object IoU. One
#                 threshold then solves the data, and a high score on it says nothing about
#                 learned physics.
#   MODEL         FAIL if the model is not at least MARGIN (5) points of object IoU above the
#                 train-chosen threshold. Do not use this dataset as evidence for the model.
#   FRAME ORDER   FAIL if neither reversing nor shuffling lowers the object IoU by at least
#                 TIME_MARGIN (1) points. This run does not support a claim that the order
#                 of the frames matters. Always so for the default per_frame encoder, which
#                 does not see the order.
#   TIME          FAIL if the repeated mean frame stays within TIME_MARGIN points of the
#                 recorded frames. The model then needs one average frame, not dynamics.
# A PASS of the last two means that the trained model is sensitive to time, not that time
# makes it better. For that, train again with --time-mode shuffle and --time-mode repeat_mean
# (tools/train_synthetic.py) and compare several seeds.
#
# A FAIL is a result, not an error: the exit code is 0 when everything ran, and not 0 when an
# input is missing or an evaluation stopped.
#
# Output: OUT_DIR (default logs/sanity/<dataset name>) gets baselines.txt and baselines.json,
# and with a checkpoint time_controls.txt and time_controls.json.
#
# Environment: PYTHON, SKIP_PREFLIGHT, CUDA_VISIBLE_DEVICES, OUT_DIR, EASY, MARGIN, TIME_MARGIN.
# The baselines need no GPU. The time controls use one if there is one.
# ─────────────────────────────────────────────────────────────────────

set -eo pipefail

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    echo "Usage: bash scripts/run_sanity_suite.sh DATA_DIR [CKPT]" >&2
    exit 2
fi

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

DATA_DIR="${1%/}"
CKPT="${2:-}"
OUT_DIR="${OUT_DIR:-logs/sanity/$(basename "$DATA_DIR")}"

require_path "$DATA_DIR/Thermal" "$HINT_DATASET"
require_path "$DATA_DIR/train.txt" "The threshold is chosen on the training labels."
require_path "$DATA_DIR/test.txt"
if [ -n "$CKPT" ]; then
    require_path "$CKPT" "A checkpoint of tools/train_synthetic.py, for example logs/<run>/ckpt/best.pth."
fi
preflight_done

mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
# Results of an earlier run must not end up in this summary
rm -f "$OUT_DIR"/{baselines,time_controls}.{txt,json}

echo ">>> Threshold baselines on $DATA_DIR"
"$PY" tools/eval_trivial_baseline.py --data-dir "$DATA_DIR" --split test --extended \
    --select-by object_iou --out-json "$OUT_DIR/baselines.json" 2>&1 | tee "$OUT_DIR/baselines.txt"

if [ -n "$CKPT" ]; then
    echo ""
    echo ">>> Time controls on $CKPT"
    "$PY" tools/eval_time_controls.py --ckpt "$CKPT" --data-dir "$DATA_DIR" \
        --out-json "$OUT_DIR/time_controls.json" 2>&1 | tee "$OUT_DIR/time_controls.txt"
fi

echo ""
EASY="${EASY:-90}" MARGIN="${MARGIN:-5}" TIME_MARGIN="${TIME_MARGIN:-1}" \
"$PY" - "$OUT_DIR" "$CKPT" <<'PYEOF'
import json, os, sys

out_dir, ckpt = sys.argv[1:3]
easy, margin, time_margin = (float(os.environ[k]) for k in ('EASY', 'MARGIN', 'TIME_MARGIN'))
base = json.load(open(os.path.join(out_dir, 'baselines.json')))


def row(name, m, note=''):
    print(f'{name:<30}{m["object_iou"] * 100:>10.2f}%{m["miou"] * 100:>9.2f}%  {note}')


def check(name, ok, text):
    print(f'{name:<12} {"PASS" if ok else "FAIL"}  {text}')


print('=' * 78)
print(f'SANITY SUMMARY  {base["data_dir"]}  ({base["n_samples"]} test samples)')
print('=' * 78)
print(f'{"":<30}{"Object IoU":>11}{"mIoU":>10}')
row('All background', base['baselines']['all_background'])
best = {}
for how, label in (('train', 'Best threshold, train-chosen'), ('oracle', 'Best threshold, test-chosen')):
    signal = max(base['signals'], key=lambda s: base['signals'][s][how]['object_iou'])
    best[how] = base['signals'][signal][how]
    row(label, best[how], signal)
rule = best['train']['object_iou'] * 100

if ckpt:
    ctl = json.load(open(os.path.join(out_dir, 'time_controls.json')))
    c = ctl['controls']
    row('Model', c['identity'], ckpt)
    for key, label in (('reverse', 'Model, frames reversed'), ('shuffle', 'Model, frames shuffled'),
                       ('repeat_mean', 'Model, mean frame repeated')):
        row(label, c[key], f'{c[key]["pixels_changed"] * 100:.3f}% of pixels change')
print('-' * 78)

check('DATASET', rule < easy, f'one threshold reaches {rule:.1f}% object IoU (limit {easy:g}%)')
if ckpt:
    model = c['identity']['object_iou'] * 100
    drop = {k: model - v['object_iou'] * 100 for k, v in c.items()}
    check('MODEL', model - rule >= margin,
          f'{model - rule:+.1f} points against that threshold (needs {margin:+g})')
    check('FRAME ORDER', max(drop['reverse'], drop['shuffle']) >= time_margin,
          f'reversing costs {drop["reverse"]:.2f} points, shuffling {drop["shuffle"]:.2f} '
          f'(needs {time_margin:g})')
    check('TIME', drop['repeat_mean'] >= time_margin,
          f'repeating the mean frame costs {drop["repeat_mean"]:.2f} points (needs {time_margin:g})')
    if ctl['thermal_encoder'] == 'per_frame':
        print('NOTE: the per_frame encoder cannot see the order of the frames.')
    if ctl['time_mode'] not in (None, 'none'):
        print(f'NOTE: trained with --time-mode {ctl["time_mode"]}; the recorded frames are not '
              'what this model was trained on.')
else:
    print('No checkpoint given: a model has to beat the train-chosen threshold.')
print(f'Details: {out_dir}')
PYEOF
