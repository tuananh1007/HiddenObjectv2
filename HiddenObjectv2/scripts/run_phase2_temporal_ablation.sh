#!/usr/bin/env bash
# Phase 2: Temporal frame ablation on HiddenFruits_Real
# T ∈ {1, 2, 4} — T=8 is already running (seeds 42/43/44).
# Uses 1 seed per T (seed 42) — sufficient for ablation comparison.
# Runs sequentially: T=1+T=2 in parallel on GPU 0+1, then T=4 on GPU 0.

set -euo pipefail
cd "$(dirname "$0")"

PY=/home/andy/miniconda3/envs/hiddenfruit/bin/python3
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

echo "========================================================"
echo "Phase 2: Temporal Ablation on HiddenFruits_Real (seed 42)"
echo "$(date)"
echo "========================================================"

# ── B1: T=1 on GPU 0, B2: T=2 on GPU 1 (parallel) ───────────────────────────
echo ""
echo "--- B1 (T=1, GPU 0) + B2 (T=2, GPU 1) in parallel ---"

rm -rf logs/hiddenfruit_real_T1_seed42 logs/hiddenfruit_real_T2_seed42

CUDA_VISIBLE_DEVICES=0 nohup $PY $TRAIN \
    $COMMON_ARGS \
    --num-frames 1 \
    --log-dir logs/hiddenfruit_real_T1_seed42 \
    > /tmp/hiddenfruit_T1_s42.log 2>&1 &
PID_T1=$!
echo "T=1 PID: $PID_T1"

CUDA_VISIBLE_DEVICES=1 nohup $PY $TRAIN \
    $COMMON_ARGS \
    --num-frames 2 \
    --log-dir logs/hiddenfruit_real_T2_seed42 \
    > /tmp/hiddenfruit_T2_s42.log 2>&1 &
PID_T2=$!
echo "T=2 PID: $PID_T2"

wait $PID_T1 $PID_T2
echo "T=1 and T=2 done."

# ── B3: T=4 on GPU 0 ─────────────────────────────────────────────────────────
echo ""
echo "--- B3 (T=4, GPU 0) ---"

rm -rf logs/hiddenfruit_real_T4_seed42

CUDA_VISIBLE_DEVICES=0 $PY $TRAIN \
    $COMMON_ARGS \
    --num-frames 4 \
    --log-dir logs/hiddenfruit_real_T4_seed42 \
    > /tmp/hiddenfruit_T4_s42.log 2>&1

echo ""
echo "========================================================"
echo "Phase 2 complete.  $(date)"
echo "Best mIoU per T:"
for T in 1 2 4 8; do
    LOG="logs/hiddenfruit_real_T${T}_seed42/train.log"
    if [ "$T" = "8" ]; then LOG="/tmp/hiddenfruit_real_train.log"; fi
    BEST=$(grep "New best mIoU" "$LOG" 2>/dev/null | tail -1 | grep -oP 'mIoU=\K[0-9.]+' || echo "?")
    echo "  T=$T: mIoU=$BEST"
done
echo "========================================================"
