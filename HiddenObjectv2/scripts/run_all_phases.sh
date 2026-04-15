#!/usr/bin/env bash
# Master script: chains Phase 1 → Phase 2 → Phase 3
# Waits for all currently-running seeds (42, 43, 44) to finish before Phase 2/3.
# Phase 1 (zero-shot, inference-only) starts immediately on GPU 0.

set -euo pipefail
cd "$(dirname "$0")"

SEED42_PID=2469025   # from running process list
SEED43_PID=2469744
# Seed 44 is launched by launch_seed44.sh watcher; find it dynamically

echo "========================================================"
echo "Master experiment runner — $(date)"
echo "========================================================"

# ── Phase 1: zero-shot evals (start now, inference ~10 min total) ─────────────
echo ""
echo ">>> Phase 1: Zero-shot evals (running now on GPU 0)"
bash run_phase1_zeroshot.sh
echo ">>> Phase 1 done."

# ── Wait for seed 42 and 43 to finish ────────────────────────────────────────
echo ""
echo ">>> Waiting for seed 42 (PID $SEED42_PID) and seed 43 (PID $SEED43_PID)..."
while kill -0 $SEED42_PID 2>/dev/null || kill -0 $SEED43_PID 2>/dev/null; do
    sleep 60
done
echo ">>> Seeds 42+43 finished."

# Wait for seed 44 (launched by watcher)
echo ">>> Waiting for seed 44 to start and finish..."
while true; do
    PID44=$(pgrep -f "seed 44\|seed44\|log-dir logs/hiddenfruit_real_seed44" 2>/dev/null | head -1 || true)
    if [ -n "$PID44" ]; then
        echo "  Seed 44 found (PID $PID44), waiting..."
        wait $PID44 2>/dev/null || true
        break
    fi
    # Also check if log dir exists and training has completed
    if grep -q "Training complete" logs/hiddenfruit_real_seed44/train.log 2>/dev/null; then
        echo "  Seed 44 already completed."
        break
    fi
    sleep 60
done
echo ">>> All seeds (42, 43, 44) finished."

# ── Phase 2: temporal ablation ────────────────────────────────────────────────
echo ""
echo ">>> Phase 2: Temporal ablation T=1,2,4"
bash run_phase2_temporal_ablation.sh
echo ">>> Phase 2 done."

# ── Phase 3: pretraining ablation ────────────────────────────────────────────
echo ""
echo ">>> Phase 3: Pretraining ablation"
bash run_phase3_pretrain_ablation.sh
echo ">>> Phase 3 done."

# ── Phase 4: cross-material from fine-tuned HiddenFruits_Real ────────────────
echo ""
echo ">>> Phase 4: Cross-material evals (HiddenFruits_Real -> KFuji / FLIR-Person)"
PY=/home/andy/miniconda3/envs/hiddenfruit/bin/python3
LOG_DIR=logs/crossmaterial_from_hiddenfruit
mkdir -p "$LOG_DIR"

# D1: HiddenFruits_Real (seed 42 best) -> FLIR Person
echo "--- D1: HiddenFruits_Real -> FLIR Person ---"
CUDA_VISIBLE_DEVICES=0 $PY tools/eval_cross_material.py \
    --ckpt  logs/hiddenfruit_real_seed42/ckpt/best.pth \
    --data-dir datasets_hr/FLIR_ADAS_Person \
    --backbone vmamba_tiny \
    --num-frames 4 \
    --img-h 373 --img-w 548 \
    --name "D1: HiddenFruits_Real->FLIR-Person" \
    2>&1 | tee "$LOG_DIR/D1_real_to_flir_person.log"

# D2: HiddenFruits_Real (seed 42 best) -> KFuji test
echo "--- D2: HiddenFruits_Real -> KFuji ---"
CUDA_VISIBLE_DEVICES=0 $PY tools/eval_cross_material.py \
    --ckpt  logs/hiddenfruit_real_seed42/ckpt/best.pth \
    --data-dir datasets/KFuji_HiddenFruits_Ellipse \
    --backbone vmamba_tiny \
    --num-frames 4 \
    --img-h 373 --img-w 548 \
    --name "D2: HiddenFruits_Real->KFuji" \
    2>&1 | tee "$LOG_DIR/D2_real_to_kfuji.log"

echo ">>> Phase 4 done."

echo ""
echo "========================================================"
echo "ALL PHASES COMPLETE — $(date)"
echo "========================================================"
