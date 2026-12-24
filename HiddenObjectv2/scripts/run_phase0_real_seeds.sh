#!/usr/bin/env bash
# T=8 reference runs on HiddenFruits_Real, seeds 42, 43 and 44.
# Phase 2 reads the seed 42 run as its T=8 row, phase 3 uses the three runs as C3
# (CitrusFarm pretrain), and phase 4 evaluates the seed 42 checkpoint.
#
# The original launch command was not in the release. The command below is reconstructed
# from phases 2 and 3: the shared arguments of phase 3 (BASE_ARGS) plus the CitrusFarm
# Stage 1 checkpoint that phase 2 passes to --stage2-only.
#
# Runs seeds 42 (GPU_A) and 43 (GPU_B) in parallel, then seed 44 on GPU_A.
# With GPU_B equal to GPU_A the runs go one after the other.
# A seed whose train.log contains "Training complete" is skipped. A seed folder that holds
# ckpt/best.pth without a completed train.log (a downloaded checkpoint, or a run that was
# interrupted) is kept and the seed is skipped with a notice: delete the folder to retrain it.
# Any other seed folder is deleted and the seed is trained from the start.
#
# Usage (from the code root, HiddenObjectv2/):
#   bash scripts/run_phase0_real_seeds.sh
#   Environment variables: PYTHON, GPU_A, GPU_B, SKIP_PREFLIGHT (see scripts/_common.sh).

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

TRAIN=tools/train_synthetic.py
DATA=datasets/HiddenFruits_Real
PRETRAIN=logs/physics_pretrain_citrusfarm/physics_encoder.pth

BASE_ARGS="--backbone vmamba_tiny
    --stage2-epochs 30
    --batch-size 2
    --num-frames 8
    --img-h 480 --img-w 360
    --lr 6e-5
    --num-workers 4
    --val-every 5
    --ckpt-every 10
    --data-dir $DATA"

require_path "$DATA" "$HINT_DATASET"
require_path "$PRETRAIN" "$HINT_PRETRAIN_CITRUSFARM"
require_path "$VMAMBA_WEIGHTS" "$HINT_VMAMBA_WEIGHTS"
preflight_done

# start_seed GPU SEED: start one run unless it has already finished.
start_seed() {
    local gpu="$1" seed="$2"
    local run_dir="logs/hiddenfruit_real_seed${seed}"

    if grep -q "Training complete" "$run_dir/train.log" 2>/dev/null; then
        echo "  Seed $seed already completed ($run_dir), skipping."
        return 0
    fi
    if [ -e "$run_dir/ckpt/best.pth" ]; then
        echo "  Seed $seed: $run_dir/ckpt/best.pth exists but train.log does not say 'Training complete'."
        echo "           Keeping it and skipping this seed. Delete $run_dir to retrain it."
        return 0
    fi

    echo "  Seed $seed  (GPU $gpu)"
    rm -rf "$run_dir"
    run_bg "$gpu" "logs/console/hiddenfruit_real_s${seed}.log" "$PY" $TRAIN \
        $BASE_ARGS \
        --stage2-only $PRETRAIN \
        --seed "$seed" \
        --log-dir "$run_dir"
}

echo "========================================================"
echo "Reference runs: T=8 on HiddenFruits_Real, seeds 42/43/44"
echo "$(date)"
echo "========================================================"

echo ""
echo "--- Seeds 42 and 43 ---"
start_seed "$GPU_A" 42
start_seed "$GPU_B" 43
wait_bg

echo ""
echo "--- Seed 44 ---"
start_seed "$GPU_A" 44
wait_bg

echo ""
echo "========================================================"
echo "Reference runs complete.  $(date)"
echo "Best mIoU per seed:"
for SEED in 42 43 44; do
    LOG="logs/hiddenfruit_real_seed${SEED}/train.log"
    BEST=$(grep "New best mIoU" "$LOG" 2>/dev/null | tail -1 | grep -oP 'mIoU=\K[0-9.]+' || echo "?")
    NOTE=""
    if ! grep -q "Training complete" "$LOG" 2>/dev/null; then
        NOTE="  (kept as found: train.log does not show a completed run)"
    fi
    echo "  seed $SEED: mIoU=$BEST$NOTE"
done
echo "========================================================"
