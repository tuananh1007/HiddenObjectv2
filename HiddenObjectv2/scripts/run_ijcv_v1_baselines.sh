#!/usr/bin/env bash
# run_ijcv_v1_baselines.sh
# ─────────────────────────────────────────────────────────────────────
# Train v1 baseline (standard RGB-T Mamba fusion, no physics) as a baseline
# comparison for the IJCV paper on:
#   1. FLIR Person
#   2. FLIR Vehicle
#   3. Occluded fruit dataset
#
# This establishes what standard multimodal fusion achieves WITHOUT
# the physics-guided components (PhysicsEncoder, PCAF, CGA).
#
# Prerequisites:
#   1. Prepare data in v1 format:
#      python tools/prepare_v1_data.py --dataset all     (this script runs it as step 0)
#
#   2. Ensure VMamba pretrained weights are available:
#      pretrained/vmamba/vssmtiny_dp01_ckpt_epoch_292.pth
#
# Usage (from the code root, HiddenObjectv2/):
#   bash scripts/run_ijcv_v1_baselines.sh              # all 3 datasets
#   bash scripts/run_ijcv_v1_baselines.sh flir_person  # FLIR Person only
#   bash scripts/run_ijcv_v1_baselines.sh occluded     # Occluded fruit only
#
# Environment: PYTHON, SKIP_PREFLIGHT, CUDA_VISIBLE_DEVICES (default 0). This script runs one
# job at a time, so GPU_A and GPU_B do not apply.
# ─────────────────────────────────────────────────────────────────────

set -e

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

TARGET="${1:-all}"
GPU="${CUDA_VISIBLE_DEVICES:-0}"

FLIR_HR_HINT="Build it with: python tools/prepare_flir_adas_thermal.py --flir-root datasets/FLIR_ADAS_v2 --out-root datasets_hr --height 373 --width 548"
# Step 0 converts FLIR Person, FLIR Vehicle and the occluded set, in that order, and stops
# at the first one that is missing. So each target needs its own dataset and those before it.
case "$TARGET" in
    flir_person)
        require_path datasets_hr/FLIR_ADAS_Person "$FLIR_HR_HINT"
        ;;
    flir_vehicle)
        require_path datasets_hr/FLIR_ADAS_Person "$FLIR_HR_HINT"
        require_path datasets_hr/FLIR_ADAS_Vehicle "$FLIR_HR_HINT"
        ;;
    occluded|all)
        require_path datasets_hr/FLIR_ADAS_Person "$FLIR_HR_HINT"
        require_path datasets_hr/FLIR_ADAS_Vehicle "$FLIR_HR_HINT"
        require_path datasets/HiddenFruits_HeatPulse_Occ_HR \
            "Read by tools/prepare_v1_data.py. The release records no command that builds it."
        ;;
    *)
        echo "Unknown target '$TARGET'. Use: flir_person | flir_vehicle | occluded | all" >&2
        exit 1
        ;;
esac
require_path pretrained/vmamba/vssmtiny_dp01_ckpt_epoch_292.pth \
    "ImageNet VMamba-Tiny weights. Without this file the backbone is randomly initialised. See the official VMamba repository."
preflight_done

echo "============================================================"
echo "  IJCV V1 Baseline Training"
echo "  Project dir: $PROJECT_DIR"
echo "  Target: $TARGET"
echo "  GPU: $GPU"
echo "============================================================"

# Step 0: Prepare data if not already done
echo ""
echo ">>> Step 0: Preparing v1-format data..."
"$PY" tools/prepare_v1_data.py --dataset all 2>&1 | tail -10

run_v1() {
    local dataset_name="$1"
    local label="$2"
    local logfile="$3"

    echo ""
    echo ">>> [$label] starting at $(date)"
    "$PY" v1_train.py -n "$dataset_name" -d 0 \
        2>&1 | tee "$logfile"
    local rc=${PIPESTATUS[0]}
    echo ">>> [$label] finished (rc=$rc) at $(date)"
    return $rc
}

# ── FLIR Person ─────────────────────────────────────────────────────
run_flir_person() {
    run_v1 \
        "flir_person" \
        "V1 FLIR-Person" \
        "$PROJECT_DIR/logs_v1_flir_person.txt"
}

# ── FLIR Vehicle ────────────────────────────────────────────────────
run_flir_vehicle() {
    run_v1 \
        "flir_vehicle" \
        "V1 FLIR-Vehicle" \
        "$PROJECT_DIR/logs_v1_flir_vehicle.txt"
}

# ── Occluded Fruit ──────────────────────────────────────────────────
run_occluded() {
    run_v1 \
        "occluded_fruit" \
        "V1 Occluded-Fruit" \
        "$PROJECT_DIR/logs_v1_occluded.txt"
}

case "$TARGET" in
    flir_person)  run_flir_person ;;
    flir_vehicle) run_flir_vehicle ;;
    occluded)     run_occluded ;;
    all)          run_flir_person; run_flir_vehicle; run_occluded ;;
    *)            echo "Unknown target '$TARGET'. Use: flir_person | flir_vehicle | occluded | all"; exit 1 ;;
esac

echo ""
echo "============================================================"
echo "  V1 baselines complete — $(date)"
echo "  Check: log_final/log_flir_*/"
echo "         log_final/log_occluded/"
echo "============================================================"
