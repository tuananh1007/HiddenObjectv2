#!/usr/bin/env bash
# run_ijcv_eval_flir_detailed.sh
# ─────────────────────────────────────────────────────────────────────
# Evaluate existing FLIR checkpoints with detailed per-class IoU,
# size-stratified breakdown, and cross-material reports.
#
# Uses existing checkpoints — no training needed. Fast (~5 min total).
#
# Usage (from Code/HiddenObjectv2/):
#   bash run_ijcv_eval_flir_detailed.sh
# ─────────────────────────────────────────────────────────────────────

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

EVAL_CMD="conda run -n hiddenfruit --no-capture-output python tools/eval_flir_detailed.py"

VMAMBA_ARGS="--backbone vmamba_tiny --img-h 373 --img-w 548 --num-frames 4"

echo "============================================================"
echo "  IJCV Detailed FLIR Evaluation"
echo "  GPU: $CUDA_VISIBLE_DEVICES"
echo "============================================================"

# ── In-domain evaluations ───────────────────────────────────────────
echo ""
echo ">>> Person in-domain (VMamba)"
$EVAL_CMD \
    --ckpt logs/exp13_person_baseline_vmamba/ckpt/s2_epoch_030.pth \
    --data-dir datasets_hr/FLIR_ADAS_Person \
    $VMAMBA_ARGS \
    --name "Person in-domain VMamba" \
    --out-json logs/eval_flir_person_indomain_vmamba.json

echo ""
echo ">>> Vehicle in-domain (VMamba)"
$EVAL_CMD \
    --ckpt logs/exp14_vehicle_baseline_vmamba/ckpt/s2_epoch_030.pth \
    --data-dir datasets_hr/FLIR_ADAS_Vehicle \
    $VMAMBA_ARGS \
    --name "Vehicle in-domain VMamba" \
    --out-json logs/eval_flir_vehicle_indomain_vmamba.json

# ── Cross-material evaluations ──────────────────────────────────────
echo ""
echo ">>> Person->Vehicle cross-material (VMamba)"
$EVAL_CMD \
    --ckpt logs/exp13_person_baseline_vmamba/ckpt/s2_epoch_030.pth \
    --data-dir datasets_hr/FLIR_ADAS_Vehicle \
    $VMAMBA_ARGS \
    --name "Person->Vehicle VMamba" \
    --out-json logs/eval_flir_person2vehicle_vmamba.json

echo ""
echo ">>> Vehicle->Person cross-material (VMamba)"
$EVAL_CMD \
    --ckpt logs/exp14_vehicle_baseline_vmamba/ckpt/s2_epoch_030.pth \
    --data-dir datasets_hr/FLIR_ADAS_Person \
    $VMAMBA_ARGS \
    --name "Vehicle->Person VMamba" \
    --out-json logs/eval_flir_vehicle2person_vmamba.json

echo ""
echo "============================================================"
echo "  All FLIR evaluations complete — $(date)"
echo "  JSON reports in logs/eval_flir_*.json"
echo "============================================================"
