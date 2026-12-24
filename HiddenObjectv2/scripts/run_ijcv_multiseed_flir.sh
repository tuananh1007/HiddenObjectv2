#!/usr/bin/env bash
# run_ijcv_multiseed_flir.sh
# ─────────────────────────────────────────────────────────────────────
# Multi-seed (42/43/44) training for FLIR cross-material experiments.
# Reproduces Table 7 (bidirectional cross-material transfer) with
# variance estimates for IJCV revision.
#
# 4 directions × 3 seeds = 12 training runs (VMamba-Tiny baseline only,
# no contrastive, since that's the headline result).
#
# Each run: ~368 s/epoch × 30 epochs ≈ 3 hours (timed on an RTX 6000 Ada).
# Total: ~36 hours sequential (or ~12h with 3 GPUs).
#
# Usage (from the code root, HiddenObjectv2/):
#   bash scripts/run_ijcv_multiseed_flir.sh              # all seeds + directions
#   bash scripts/run_ijcv_multiseed_flir.sh person        # person training only
#   bash scripts/run_ijcv_multiseed_flir.sh vehicle       # vehicle training only
#
# Environment: PYTHON, SKIP_PREFLIGHT, CUDA_VISIBLE_DEVICES (default 0). This script runs one
# job at a time, so GPU_A and GPU_B do not apply.
# ─────────────────────────────────────────────────────────────────────

set -e

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

DIRECTION="${1:-all}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

SEEDS=(42 43 44)

COMMON_ARGS=(
    --backbone  vmamba_tiny
    --stage2-only logs/physics_pretrain_flir_combined/physics_encoder.pth
    --stage2-epochs 30
    --batch-size 2
    --num-frames 4
    --img-h 373
    --img-w 548
    --lr 6e-5
    --num-workers 4
    --val-every 5
    --ckpt-every 10
)

FLIR_HR_HINT="Build it with: python tools/prepare_flir_adas_thermal.py --flir-root datasets/FLIR_ADAS_v2 --out-root datasets_hr --height 373 --width 548"
VMAMBA_HINT="ImageNet VMamba-Tiny weights. Without this file the backbone is randomly initialised. See the official VMamba repository."

require_path logs/physics_pretrain_flir_combined/physics_encoder.pth "$HINT_PRETRAIN_FLIR_COMBINED"
require_path pretrained/vmamba/vssmtiny_dp01_ckpt_epoch_292.pth "$VMAMBA_HINT"
case "$DIRECTION" in
    person|all)  require_path datasets_hr/FLIR_ADAS_Person "$FLIR_HR_HINT" ;;
esac
case "$DIRECTION" in
    vehicle|all) require_path datasets_hr/FLIR_ADAS_Vehicle "$FLIR_HR_HINT" ;;
esac
preflight_done

echo "============================================================"
echo "  IJCV Multi-Seed FLIR Cross-Material Training"
echo "  Seeds: ${SEEDS[*]}"
echo "  Direction: $DIRECTION"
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

# ── Person training (Exps 13) ───────────────────────────────────────
run_person() {
    for seed in "${SEEDS[@]}"; do
        run_exp "Person seed=$seed" "logs_multiseed_flir_person_s${seed}.txt" \
            "$PY" tools/train_synthetic.py \
                "${COMMON_ARGS[@]}" \
                --data-dir datasets_hr/FLIR_ADAS_Person \
                --seed "$seed" \
                --log-dir "logs/multiseed_flir_person_seed${seed}" \
        || echo "WARNING: Person seed=$seed failed with rc=$?"
    done
}

# ── Vehicle training (Exps 14) ──────────────────────────────────────
run_vehicle() {
    for seed in "${SEEDS[@]}"; do
        run_exp "Vehicle seed=$seed" "logs_multiseed_flir_vehicle_s${seed}.txt" \
            "$PY" tools/train_synthetic.py \
                "${COMMON_ARGS[@]}" \
                --data-dir datasets_hr/FLIR_ADAS_Vehicle \
                --seed "$seed" \
                --log-dir "logs/multiseed_flir_vehicle_seed${seed}" \
        || echo "WARNING: Vehicle seed=$seed failed with rc=$?"
    done
}

case "$DIRECTION" in
    person)  run_person ;;
    vehicle) run_vehicle ;;
    all)     run_person; run_vehicle ;;
    *)       echo "Unknown direction '$DIRECTION'. Use: person | vehicle | all"; exit 1 ;;
esac

echo ""
echo "============================================================"
echo "  Multi-seed FLIR training complete — $(date)"
echo "  Check logs/multiseed_flir_*/"
echo "============================================================"
