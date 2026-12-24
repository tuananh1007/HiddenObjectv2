#!/usr/bin/env bash
# run_ijcv_temporal_ablation.sh
# ─────────────────────────────────────────────────────────────────────
# Temporal frame ablation (T=1,2,4,8) on LOW-CONTRAST and FLIR Person
# datasets. Extends Table 11 (which only covers HeatPulse) to the two
# datasets where temporal information should matter most.
#
# If T>T_available, the dataset's native T is used (FLIR has 4 frames).
# T=1 replicates a single frame; PDE loss is zero.
#
# 2 datasets × 4 T values = 8 training runs.
#
# Usage (from the code root, HiddenObjectv2/):
#   bash scripts/run_ijcv_temporal_ablation.sh              # all
#   bash scripts/run_ijcv_temporal_ablation.sh lowcontrast  # low-contrast only
#   bash scripts/run_ijcv_temporal_ablation.sh flir         # FLIR Person only
#
# Environment: PYTHON, SKIP_PREFLIGHT, CUDA_VISIBLE_DEVICES (default 0). This script runs one
# job at a time, so GPU_A and GPU_B do not apply.
# ─────────────────────────────────────────────────────────────────────

set -e

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

DATASET="${1:-all}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

COMMON_ARGS=(
    --backbone  vmamba_tiny
    --stage2-only logs/physics_pretrain_flir_combined/physics_encoder.pth
    --stage2-epochs 30
    --batch-size 2
    --img-h 373
    --img-w 548
    --lr 6e-5
    --num-workers 4
    --val-every 5
    --ckpt-every 10
    --seed 42
)

FLIR_HR_HINT="Build it with: python tools/prepare_flir_adas_thermal.py --flir-root datasets/FLIR_ADAS_v2 --out-root datasets_hr --height 373 --width 548"
VMAMBA_HINT="ImageNet VMamba-Tiny weights. Without this file the backbone is randomly initialised. See the official VMamba repository."

require_path logs/physics_pretrain_flir_combined/physics_encoder.pth "$HINT_PRETRAIN_FLIR_COMBINED"
require_path pretrained/vmamba/vssmtiny_dp01_ckpt_epoch_292.pth "$VMAMBA_HINT"
case "$DATASET" in
    lowcontrast|all) require_path datasets/HiddenFruits_LowContrast \
        "Build it with: python tools/generate_synthetic_data.py --out-dir datasets/HiddenFruits_LowContrast --mode low_contrast --frames 8" ;;
esac
case "$DATASET" in
    flir|all) require_path datasets_hr/FLIR_ADAS_Person "$FLIR_HR_HINT" ;;
esac
preflight_done

echo "============================================================"
echo "  IJCV Temporal Frame Ablation (T=1,2,4,8)"
echo "  Dataset: $DATASET"
echo "  GPU: $CUDA_VISIBLE_DEVICES"
echo "============================================================"

run_exp() {
    local label="$1"; shift
    local logfile="$1"; shift
    echo ""
    echo ">>> [$label] starting at $(date)"
    "$@" 2>&1 | tee "$logfile"
    local rc=${PIPESTATUS[0]}
    echo ">>> [$label] finished (rc=$rc) at $(date)"
    return $rc
}

# ── Low-Contrast Temporal Ablation ────────────────────────────��─────
# Native T=8 for synthetic low-contrast dataset
run_lowcontrast() {
    for T in 1 2 4 8; do
        run_exp "LowContrast T=$T" "logs_temporal_lc_T${T}.txt" \
            "$PY" tools/train_synthetic.py \
                "${COMMON_ARGS[@]}" \
                --data-dir datasets/HiddenFruits_LowContrast \
                --num-frames "$T" \
                --log-dir "logs/temporal_ablation_lc_T${T}" \
        || echo "WARNING: LowContrast T=$T failed with rc=$?"
    done
}

# ── FLIR Person Temporal Ablation ───────────────────────────────────
# Native T=4 for FLIR. T=8 will be clamped to available frames by dataloader.
run_flir() {
    for T in 1 2 4; do
        run_exp "FLIR-Person T=$T" "logs_temporal_flir_T${T}.txt" \
            "$PY" tools/train_synthetic.py \
                "${COMMON_ARGS[@]}" \
                --data-dir datasets_hr/FLIR_ADAS_Person \
                --num-frames "$T" \
                --log-dir "logs/temporal_ablation_flir_T${T}" \
        || echo "WARNING: FLIR-Person T=$T failed with rc=$?"
    done
}

case "$DATASET" in
    lowcontrast) run_lowcontrast ;;
    flir)        run_flir ;;
    all)         run_lowcontrast; run_flir ;;
    *)           echo "Unknown '$DATASET'. Use: lowcontrast | flir | all"; exit 1 ;;
esac

echo ""
echo "============================================================"
echo "  Temporal ablation complete — $(date)"
echo "  Check logs/temporal_ablation_*/"
echo "============================================================"
