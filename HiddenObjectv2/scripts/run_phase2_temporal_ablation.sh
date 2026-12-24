#!/usr/bin/env bash
# Phase 2: Temporal frame ablation on HiddenFruits_Real
# T ∈ {1, 2, 4}. The T=8 runs (seeds 42/43/44) come from scripts/run_phase0_real_seeds.sh;
# the summary at the end reads the seed 42 log and prints "?" if it is missing.
# Uses 1 seed per T (seed 42) — sufficient for ablation comparison.
# Runs T=1 (GPU_A) and T=2 (GPU_B) in parallel, then T=4 on GPU_A.
# With GPU_B equal to GPU_A the three runs go one after the other.
#
# Usage (from the code root, HiddenObjectv2/):
#   bash scripts/run_phase2_temporal_ablation.sh
#   Environment variables: PYTHON, GPU_A, GPU_B, SKIP_PREFLIGHT (see scripts/_common.sh).

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

TRAIN=tools/train_synthetic.py
DATA=datasets/HiddenFruits_Real
PRETRAIN=logs/physics_pretrain_citrusfarm/physics_encoder.pth

COMMON_ARGS="--backbone vmamba_tiny
    --stage2-only $PRETRAIN
    --stage2-epochs 30
    --batch-size 2
    --img-h 480 --img-w 360
    --lr 6e-5
    --num-workers 4
    --val-every 5
    --ckpt-every 10
    --data-dir $DATA
    --seed 42"

require_path "$DATA" "$HINT_DATASET"
require_path "$PRETRAIN" "$HINT_PRETRAIN_CITRUSFARM"
require_path "$VMAMBA_WEIGHTS" "$HINT_VMAMBA_WEIGHTS"
preflight_done

mkdir -p logs/console

echo "========================================================"
echo "Phase 2: Temporal Ablation on HiddenFruits_Real (seed 42)"
echo "$(date)"
echo "========================================================"

# ── B1: T=1 on GPU_A, B2: T=2 on GPU_B (parallel) ───────────────────────────
echo ""
echo "--- B1 (T=1, GPU $GPU_A) + B2 (T=2, GPU $GPU_B) ---"

rm -rf logs/hiddenfruit_real_T1_seed42 logs/hiddenfruit_real_T2_seed42

run_bg "$GPU_A" logs/console/hiddenfruit_T1_s42.log "$PY" $TRAIN \
    $COMMON_ARGS \
    --num-frames 1 \
    --log-dir logs/hiddenfruit_real_T1_seed42

run_bg "$GPU_B" logs/console/hiddenfruit_T2_s42.log "$PY" $TRAIN \
    $COMMON_ARGS \
    --num-frames 2 \
    --log-dir logs/hiddenfruit_real_T2_seed42

wait_bg
echo "T=1 and T=2 done."

# ── B3: T=4 on GPU_A ─────────────────────────────────────────────────────────
echo ""
echo "--- B3 (T=4, GPU $GPU_A) ---"

rm -rf logs/hiddenfruit_real_T4_seed42

CUDA_VISIBLE_DEVICES="$GPU_A" "$PY" $TRAIN \
    $COMMON_ARGS \
    --num-frames 4 \
    --log-dir logs/hiddenfruit_real_T4_seed42 \
    > logs/console/hiddenfruit_T4_s42.log 2>&1

echo ""
echo "========================================================"
echo "Phase 2 complete.  $(date)"
echo "Best mIoU per T:"
for T in 1 2 4 8; do
    LOG="logs/hiddenfruit_real_T${T}_seed42/train.log"
    if [ "$T" = "8" ]; then LOG="logs/hiddenfruit_real_seed42/train.log"; fi
    BEST=$(grep "New best mIoU" "$LOG" 2>/dev/null | tail -1 | grep -oP 'mIoU=\K[0-9.]+' || echo "?")
    echo "  T=$T: mIoU=$BEST"
done
echo "========================================================"
