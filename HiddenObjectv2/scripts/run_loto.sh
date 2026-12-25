#!/usr/bin/env bash
# run_loto.sh
# Leave-One-Tree-Out (LOTO) cross-validation on KFuji.
#
# KFuji has only 3 trees (BD04, BD11, BD12).  The standard split mixes views
# of the same scenes across train/test, inflating mIoU.  LOTO tests whether
# the model generalises to an UNSEEN tree — a much harder evaluation.
#
# Runs v6 Temporal PCAF (best model) with True GT on all 3 folds:
#   Fold BD04: train on BD11+BD12 (872 samples), test on BD04 (95 samples)
#   Fold BD11: train on BD04+BD12 (590 samples), test on BD11 (377 samples)
#   Fold BD12: train on BD04+BD11 (472 samples), test on BD12 (495 samples)
#
# Also runs the trivial cooling-rate baseline on each fold's test set for
# direct comparison.
#
# All experiments sequential on GPU_A.
# Results saved to logs/loto_fold_BD{04,11,12}/
# Master log: logs/console/loto_master.log
#
# Usage (from the code root, HiddenObjectv2/):
#   mkdir -p logs/console
#   tmux new-session -d -s loto "bash scripts/run_loto.sh >> logs/console/loto_master.log 2>&1"
# Environment: PYTHON, GPU_A, SKIP_PREFLIGHT.

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

echo "============================================================"
echo "  run_loto.sh — Leave-One-Tree-Out CV starting $(date)"
echo "  GPU $GPU_A free: $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU_A") MiB"
echo "============================================================"

run_exp() {
    local label="$1"; shift
    local logfile="$1"; shift
    echo ">>> [$label] starting at $(date)"
    "$@" 2>&1 | tee "$logfile"
    local rc=${PIPESTATUS[0]}
    echo ">>> [$label] finished (rc=$rc) at $(date)"
    return $rc
}

export CUDA_VISIBLE_DEVICES="$GPU_A"

DATA_DIR="datasets/KFuji_HiddenFruits"
PRETRAIN_CKPT="logs/physics_pretrain_flir_combined/physics_encoder.pth"
TREES=(BD04 BD11 BD12)

# Inputs
require_path datasets/KFuji_HiddenFruits \
    "'True GT' variant. The release does not record how it was built: tools/prepare_kfuji.py offers only box and ellipse masks."
require_path "$PRETRAIN_CKPT" "$HINT_PRETRAIN_FLIR_COMBINED"
require_path pretrained/vmamba/vssmtiny_dp01_ckpt_epoch_292.pth \
    "ImageNet VMamba-Tiny weights. Training stops without this file."
preflight_done

# The trainer selects best.pth on <data-dir>/val.txt when that file exists. Here it would do
# so for every fold, and the file can hold images of the tree that the fold holds out.
if [ -e "$DATA_DIR/val.txt" ]; then
    echo "ERROR: $DATA_DIR/val.txt exists. Every fold would select its checkpoint on it," >&2
    echo "       and it can hold images of the tree that the fold holds out." >&2
    echo "       Move the file away, or prepare the folder without --val-split." >&2
    exit 1
fi

# ── Generate LOTO splits (idempotent) ──
"$PY" tools/make_loto_splits.py --data-dir "$DATA_DIR"

# ── Train on each fold ──
OVERALL_RC=0
declare -A FOLD_RC
for tree in "${TREES[@]}"; do
    FOLD_RC[$tree]=0
    run_exp "LOTO fold $tree (v6 PCAF)" "logs_loto_fold_${tree}.txt" \
        "$PY" tools/train_synthetic.py \
            --data-dir "$DATA_DIR" \
            --train-file "$DATA_DIR/splits_loto/fold_${tree}/train.txt" \
            --test-file  "$DATA_DIR/splits_loto/fold_${tree}/test.txt" \
            --backbone vmamba_tiny \
            --stage2-only "$PRETRAIN_CKPT" \
            --stage2-epochs 30 --batch-size 2 \
            --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
            --temporal-pcaf \
            --log-dir "logs/loto_fold_${tree}" --val-every 5 \
        || FOLD_RC[$tree]=$?
done

# ── Trivial baselines on each fold ──
echo ""
echo "============================================================"
echo "  Trivial baselines per fold"
echo "============================================================"
for tree in "${TREES[@]}"; do
    echo ""
    echo "--- Trivial baseline: fold $tree (held-out test) ---"
    "$PY" tools/eval_trivial_baseline.py \
            --data-dir "$DATA_DIR" \
            --split test \
            --test-file "$DATA_DIR/splits_loto/fold_${tree}/test.txt" \
        2>&1
done

# ── Summary ──
echo ""
echo "============================================================"
echo "  LOTO SUMMARY — $(date)"
echo "============================================================"
for tree in "${TREES[@]}"; do
    best="logs/loto_fold_${tree}/ckpt/best.pth"
    if [ -f "$best" ]; then
        echo "  ✓ fold_${tree}  rc=${FOLD_RC[$tree]}"
    else
        echo "  ✗ fold_${tree}  rc=${FOLD_RC[$tree]}  (missing: $best)"
    fi
    OVERALL_RC=$(( OVERALL_RC | FOLD_RC[$tree] ))
done
echo ""
echo "  Overall RC: $OVERALL_RC"
echo "============================================================"
exit $OVERALL_RC
