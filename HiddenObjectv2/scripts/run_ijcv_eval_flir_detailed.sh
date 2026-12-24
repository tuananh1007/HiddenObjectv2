#!/usr/bin/env bash
# run_ijcv_eval_flir_detailed.sh
# ─────────────────────────────────────────────────────────────────────
# Evaluate existing FLIR checkpoints with detailed per-class IoU,
# size-stratified breakdown, and cross-material reports.
#
# Uses existing checkpoints — no training needed. Fast (~5 min total).
#
# Usage (from the code root, HiddenObjectv2/):
#   bash scripts/run_ijcv_eval_flir_detailed.sh
#
# Environment: PYTHON, SKIP_PREFLIGHT, CUDA_VISIBLE_DEVICES (default 0). This script runs one
# job at a time, so GPU_A and GPU_B do not apply.
# PERSON_CKPT and VEHICLE_CKPT override the checkpoints that are evaluated.
# ─────────────────────────────────────────────────────────────────────

set -e

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

EVAL_CMD=("$PY" tools/eval_flir_detailed.py)
PERSON_CKPT="${PERSON_CKPT:-logs/exp13_person_baseline_vmamba/ckpt/s2_epoch_030.pth}"
VEHICLE_CKPT="${VEHICLE_CKPT:-logs/exp14_vehicle_baseline_vmamba/ckpt/s2_epoch_030.pth}"

VMAMBA_ARGS="--backbone vmamba_tiny --img-h 373 --img-w 548 --num-frames 4"

FLIR_HR_HINT="Build it with: python tools/prepare_flir_adas_thermal.py --flir-root datasets/FLIR_ADAS_v2 --out-root datasets_hr --height 373 --width 548"

require_path "$PERSON_CKPT" \
    "No released script writes this path. Point PERSON_CKPT at a VMamba-Tiny checkpoint trained on datasets_hr/FLIR_ADAS_Person with tools/train_synthetic.py. scripts/run_ijcv_multiseed_flir.sh trains comparable models (logs/multiseed_flir_person_seed42/ckpt/s2_epoch_030.pth)."
require_path "$VEHICLE_CKPT" \
    "No released script writes this path. Point VEHICLE_CKPT at a VMamba-Tiny checkpoint trained on datasets_hr/FLIR_ADAS_Vehicle with tools/train_synthetic.py. scripts/run_ijcv_multiseed_flir.sh trains comparable models (logs/multiseed_flir_vehicle_seed42/ckpt/s2_epoch_030.pth)."
require_path datasets_hr/FLIR_ADAS_Person "$FLIR_HR_HINT"
require_path datasets_hr/FLIR_ADAS_Vehicle "$FLIR_HR_HINT"
preflight_done

echo "============================================================"
echo "  IJCV Detailed FLIR Evaluation"
echo "  GPU: $CUDA_VISIBLE_DEVICES"
echo "============================================================"

# ── In-domain evaluations ───────────────────────────────────────────
echo ""
echo ">>> Person in-domain (VMamba)"
"${EVAL_CMD[@]}" \
    --ckpt "$PERSON_CKPT" \
    --data-dir datasets_hr/FLIR_ADAS_Person \
    $VMAMBA_ARGS \
    --name "Person in-domain VMamba" \
    --out-json logs/eval_flir_person_indomain_vmamba.json

echo ""
echo ">>> Vehicle in-domain (VMamba)"
"${EVAL_CMD[@]}" \
    --ckpt "$VEHICLE_CKPT" \
    --data-dir datasets_hr/FLIR_ADAS_Vehicle \
    $VMAMBA_ARGS \
    --name "Vehicle in-domain VMamba" \
    --out-json logs/eval_flir_vehicle_indomain_vmamba.json

# ── Cross-material evaluations ──────────────────────────────────────
echo ""
echo ">>> Person->Vehicle cross-material (VMamba)"
"${EVAL_CMD[@]}" \
    --ckpt "$PERSON_CKPT" \
    --data-dir datasets_hr/FLIR_ADAS_Vehicle \
    $VMAMBA_ARGS \
    --name "Person->Vehicle VMamba" \
    --out-json logs/eval_flir_person2vehicle_vmamba.json

echo ""
echo ">>> Vehicle->Person cross-material (VMamba)"
"${EVAL_CMD[@]}" \
    --ckpt "$VEHICLE_CKPT" \
    --data-dir datasets_hr/FLIR_ADAS_Person \
    $VMAMBA_ARGS \
    --name "Vehicle->Person VMamba" \
    --out-json logs/eval_flir_vehicle2person_vmamba.json

echo ""
echo "============================================================"
echo "  All FLIR evaluations complete — $(date)"
echo "  JSON reports in logs/eval_flir_*.json"
echo "============================================================"
