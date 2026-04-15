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
# Each run: ~368 s/epoch × 30 epochs ≈ 3 hours on a single RTX 6000 Ada.
# Total: ~36 hours sequential (or ~12h with 3 GPUs).
#
# Usage (from Code/HiddenObjectv2/):
#   bash run_ijcv_multiseed_flir.sh              # all seeds + directions
#   bash run_ijcv_multiseed_flir.sh person        # person training only
#   bash run_ijcv_multiseed_flir.sh vehicle       # vehicle training only
# ─────────────────────────────────────────────────────────────────────

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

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
    conda run -n hiddenfruit --no-capture-output "$@" 2>&1 | tee "$logfile"
    local rc=${PIPESTATUS[0]}
    echo ">>> [$label] finished (rc=$rc) at $(date)"
    return $rc
}

# ── Person training (Exps 13) ───────────────────────────────────────
run_person() {
    for seed in "${SEEDS[@]}"; do
        run_exp "Person seed=$seed" "logs_multiseed_flir_person_s${seed}.txt" \
            python tools/train_synthetic.py \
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
            python tools/train_synthetic.py \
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
