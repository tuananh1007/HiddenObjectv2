#!/usr/bin/env bash
# Phase 1: Zero-shot evaluation on HiddenFruits_Real test split
# All models evaluated at their TRAINED resolution (373×548).
# Predictions are bilinearly upsampled to label size (480×360) inside eval_cross_material.py.
# Runs on GPU_A (inference only, ~2-3 GB VRAM needed).
#
# Usage (from the code root, HiddenObjectv2/):
#   bash scripts/run_phase1_zeroshot.sh
#   Environment variables: PYTHON, GPU_A, SKIP_PREFLIGHT,
#   HEATPULSE_CKPT, PASSIVE_CKPT (see scripts/_common.sh).

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

LOG_DIR=logs/zeroshot_hiddenfruit_real

EVAL="tools/eval_cross_material.py"
DATA=datasets/HiddenFruits_Real

# No released script writes these two checkpoints; override the paths through the environment.
HEATPULSE_CKPT="${HEATPULSE_CKPT:-logs/exp8_heatpulse_vmamba/ckpt/best.pth}"
PASSIVE_CKPT="${PASSIVE_CKPT:-logs/exp8_passive_vmamba/ckpt/best.pth}"

require_path "$DATA" "$HINT_DATASET"
require_path logs/kfuji_vmamba_v5_full/ckpt/best.pth "Produced by: bash scripts/run_all_full_res.sh"
require_path "$HEATPULSE_CKPT" "No released script writes this path. Point HEATPULSE_CKPT at a VMamba-Tiny checkpoint trained on datasets/HiddenFruits_HeatPulse with tools/train_synthetic.py."
require_path "$PASSIVE_CKPT" "No released script writes this path. Point PASSIVE_CKPT at a VMamba-Tiny checkpoint trained on datasets/HiddenFruits_Passive with tools/train_synthetic.py."
require_path logs/multiseed_flir_person_seed42/ckpt/best.pth "Produced by: bash scripts/run_ijcv_multiseed_flir.sh"
preflight_done

mkdir -p "$LOG_DIR"

echo "========================================================"
echo "Phase 1: Zero-shot evals → HiddenFruits_Real"
echo "GPU $GPU_A  |  $(date)"
echo "========================================================"

# ── A1: KFuji v5 (apple, simulated, T=4, 373×548) ────────────────────────────
echo ""
echo "--- A1: KFuji v5 -> HiddenFruits_Real ---"
CUDA_VISIBLE_DEVICES="$GPU_A" "$PY" $EVAL \
    --ckpt  logs/kfuji_vmamba_v5_full/ckpt/best.pth \
    --data-dir $DATA \
    --backbone vmamba_tiny \
    --num-frames 4 \
    --img-h 373 --img-w 548 \
    --name "A1: KFuji_v5 zero-shot" \
    2>&1 | tee "$LOG_DIR/A1_kfuji_v5.log"

# ── A2: HeatPulse (synthetic active, T=8, 373×548) ───────────────────────────
echo ""
echo "--- A2: HeatPulse -> HiddenFruits_Real ---"
CUDA_VISIBLE_DEVICES="$GPU_A" "$PY" $EVAL \
    --ckpt  "$HEATPULSE_CKPT" \
    --data-dir $DATA \
    --backbone vmamba_tiny \
    --num-frames 8 \
    --img-h 373 --img-w 548 \
    --name "A2: HeatPulse zero-shot" \
    2>&1 | tee "$LOG_DIR/A2_heatpulse.log"

# ── A3: Passive (synthetic diurnal, T=8, 373×548) ────────────────────────────
echo ""
echo "--- A3: Passive -> HiddenFruits_Real ---"
CUDA_VISIBLE_DEVICES="$GPU_A" "$PY" $EVAL \
    --ckpt  "$PASSIVE_CKPT" \
    --data-dir $DATA \
    --backbone vmamba_tiny \
    --num-frames 8 \
    --img-h 373 --img-w 548 \
    --name "A3: Passive zero-shot" \
    2>&1 | tee "$LOG_DIR/A3_passive.log"

# ── D3: FLIR Person -> HiddenFruits_Real ─────────────────────────────────────
echo ""
echo "--- D3: FLIR Person -> HiddenFruits_Real ---"
CUDA_VISIBLE_DEVICES="$GPU_A" "$PY" $EVAL \
    --ckpt  logs/multiseed_flir_person_seed42/ckpt/best.pth \
    --data-dir $DATA \
    --backbone vmamba_tiny \
    --num-frames 4 \
    --img-h 373 --img-w 548 \
    --name "D3: FLIR-Person zero-shot" \
    2>&1 | tee "$LOG_DIR/D3_flir_person.log"

echo ""
echo "========================================================"
echo "Phase 1 complete.  Results in $LOG_DIR/"
echo "$(date)"
echo "========================================================"

# Print summary
echo ""
echo "=== SUMMARY ==="
for f in "$LOG_DIR"/*.log; do
    label=$(grep "name\|A[0-9]\|D[0-9]" "$f" | head -1 || echo "$(basename $f)")
    miou=$(grep "mIoU" "$f" | tail -1 || echo "?")
    obj=$(grep "Object IoU" "$f" | tail -1 || echo "?")
    det=$(grep "Detection rate" "$f" | tail -1 || echo "?")
    echo "$(basename $f .log): $miou  $obj  $det"
done
