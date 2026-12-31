#!/usr/bin/env bash
# Runs on real recordings.
#
#   pvc     19 PVC plates with hidden defects, heated by a flash (public, 3 GB download). Does
#           the change over time help? Does frame order? Does the physics loss?
#   citrus  8 clips of a potted citrus tree (HiddenFruits_Real). Does thermal data add anything to
#           RGB? Exploratory: 8 clips.
#
# Steps, in this order (from the code root, HiddenObjectv2/):
#   bash scripts/run_real.sh prepare   pvc datasets/raw/irtpvc.zip     # convert the download, 1 minute
#   bash scripts/run_real.sh check     pvc     # GPU, disk, data, folds, options
#   bash scripts/run_real.sh baselines pvc     # rules without a network, CPU, 1 minute
#   bash scripts/run_real.sh pilot     pvc     # 4 epochs of each kind of run: memory, projected hours
#   bash scripts/run_real.sh full      pvc quick     # one tier of runs, see below
#   bash scripts/run_real.sh summary   pvc     # tables, and verdicts once the tiers are complete
#   bash scripts/run_real.sh list      pvc     # print every training command, run nothing
#
# Tiers of pvc:    quick   3 runs: does everything work, first impression, no verdict
#                  tune    6 runs: learning rate, chosen on validation plates
#                  split   12 runs: the published split
#                  folds   60 runs: the other 5 folds. "split" and "folds" give the verdicts
#                  features  54 runs, optional: the features encoder at full resolution
#                  border  18 runs, optional: --border-aware-pde
# Tiers of citrus: arms    64 runs     physics  16 runs. Needs VMamba and about 16 GB of GPU memory.
#
# "full" can be stopped (Ctrl-C) and started again: finished runs are kept, an interrupted run
# starts again from its beginning. Do not change the code or prepare the data anew in between:
# "summary" gives no verdicts from mixed code versions. The arms, the comparisons and what counts as a result are fixed
# in tools/real_runs.py and tools/summarize_real.py.
#
# Long tiers in the background:
#   mkdir -p logs/console
#   tmux new-session -d -s real "bash scripts/run_real.sh full pvc folds >> logs/console/real.log 2>&1"
#
# Environment: PYTHON, GPU_A, GPU_B (used if it exists, set it equal to GPU_A to use one GPU; both
#   count within CUDA_VISIBLE_DEVICES if that is set),
#   JOBS_PER_GPU (trainings at once on each GPU, default 1; the pilot prints the memory of one),
#   SMOKE=1 (tiny images, 2 epochs, works without a GPU: tests the whole chain on the real files in
#   logs/real_smoke/; its scores mean nothing).

set -euo pipefail
CALLED_FROM="$PWD"
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"      # moves to the code root
export GPU_A GPU_B

usage() {
    echo "Usage: bash scripts/run_real.sh prepare|check|baselines|pilot|full|summary|list pvc|citrus [download or tier]" >&2
    exit 2
}
[ $# -ge 2 ] || usage
STEP="$1"; DATASET="$2"; shift 2
case "$DATASET" in pvc|citrus) ;; *) usage ;; esac

EXTRA=() OUT=logs/real
if [ "${SMOKE:-0}" = "1" ]; then
    EXTRA=(--smoke) OUT=logs/real_smoke
fi

case "$STEP" in
    prepare)
        [ $# -ge 1 ] || { echo "ERROR: give the downloaded .zip file or folder" >&2; usage; }
        SRC="$1"; shift
        if [ -e "$CALLED_FROM/$SRC" ]; then SRC="$CALLED_FROM/$SRC"; fi
        exec "$PY" tools/prepare_real_data.py "$DATASET" --src "$SRC" "$@" ;;
    baselines)
        exec "$PY" tools/real_baselines.py "$DATASET" --out "$OUT" "$@" ;;
    check|pilot|full|list)
        exec "$PY" tools/real_runs.py "$STEP" "$DATASET" "$@" ${EXTRA[@]+"${EXTRA[@]}"} ;;
    summary)
        exec "$PY" tools/summarize_real.py "$DATASET" "$@" ${EXTRA[@]+"${EXTRA[@]}"} ;;
    *) usage ;;
esac
