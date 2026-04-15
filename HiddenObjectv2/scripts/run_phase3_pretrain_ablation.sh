#!/usr/bin/env bash
# Phase 3: Pretraining ablation on HiddenFruits_Real
# Compares:
#   C1: No pretraining (random PhysicsEncoder init)
#   C2: FLIR ADAS v2 pretrain  (generic real-world LWIR)
#   C3: CitrusFarm pretrain    (domain-matched citrus LWIR) — already done seeds 42/43/44
# Seeds: 42, 43, 44 for C1 and C2 (3 seeds each for mean±std).
# Runs: C1-s42 + C2-s42 in parallel, then s43, then s44.

set -euo pipefail
cd "$(dirname "$0")"

PY=/home/andy/miniconda3/envs/hiddenfruit/bin/python3
TRAIN=tools/train_synthetic.py
DATA=datasets/HiddenFruits_Real
FLIR_PRETRAIN=logs/physics_pretrain_flir_combined/physics_encoder.pth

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

echo "========================================================"
echo "Phase 3: Pretraining Ablation on HiddenFruits_Real"
echo "$(date)"
echo "========================================================"

for SEED in 42 43 44; do
    echo ""
    echo "=== Seed $SEED ==="

    # C1: No pretrain (random init — omit --stage2-only)
    echo "  C1: No pretrain, seed $SEED  (GPU 0)"
    rm -rf "logs/hiddenfruit_real_nopretrain_seed${SEED}"
    CUDA_VISIBLE_DEVICES=0 nohup $PY $TRAIN \
        $BASE_ARGS \
        --seed $SEED \
        --log-dir "logs/hiddenfruit_real_nopretrain_seed${SEED}" \
        > "/tmp/hiddenfruit_nopretrain_s${SEED}.log" 2>&1 &
    PID_C1=$!
    echo "  C1 PID: $PID_C1"

    # C2: FLIR ADAS pretrain
    echo "  C2: FLIR pretrain, seed $SEED  (GPU 1)"
    rm -rf "logs/hiddenfruit_real_flirpretrain_seed${SEED}"
    CUDA_VISIBLE_DEVICES=1 nohup $PY $TRAIN \
        $BASE_ARGS \
        --stage2-only $FLIR_PRETRAIN \
        --seed $SEED \
        --log-dir "logs/hiddenfruit_real_flirpretrain_seed${SEED}" \
        > "/tmp/hiddenfruit_flirpretrain_s${SEED}.log" 2>&1 &
    PID_C2=$!
    echo "  C2 PID: $PID_C2"

    wait $PID_C1 $PID_C2
    echo "  Seed $SEED done."
done

echo ""
echo "========================================================"
echo "Phase 3 complete.  $(date)"
echo ""
echo "Best mIoU summary:"
echo "  Pretrain      | s42    | s43    | s44    | mean"
for VARIANT in nopretrain flirpretrain; do
    MIOU_LIST=""
    SUM=0; N=0
    for SEED in 42 43 44; do
        LOG="logs/hiddenfruit_real_${VARIANT}_seed${SEED}/train.log"
        BEST=$(grep "New best mIoU" "$LOG" 2>/dev/null | tail -1 | grep -oP 'mIoU=\K[0-9.]+' || echo "?")
        MIOU_LIST="$MIOU_LIST $BEST"
    done
    echo "  $VARIANT | $MIOU_LIST"
done
echo "  citrusfarm    | (see hiddenfruit_real_seed42/43/44)"
echo "========================================================"
