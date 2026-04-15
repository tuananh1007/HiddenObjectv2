#!/usr/bin/env bash
# run_ijcv_multiseed_lowcontrast.sh
# ─────────────────────────────────────────────────────────────────────
# Multi-seed (42/43/44) training for low-contrast experiments.
# Reproduces Table 9 (low-contrast evaluation) with variance estimates.
#
# 2 datasets × 3 seeds = 6 training runs.
# Synthetic LC: ~1.8 s/epoch × 30 epochs (fast, stub-like)
# KFuji LC: ~232 s/epoch × 30 epochs ≈ 2 hours each
#
# Usage (from Code/HiddenObjectv2/):
#   bash run_ijcv_multiseed_lowcontrast.sh
#   bash run_ijcv_multiseed_lowcontrast.sh synthetic   # synthetic only
#   bash run_ijcv_multiseed_lowcontrast.sh kfuji       # kfuji only
# ─────────────────────────────────────────────────────────────────────

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DATASET="${1:-all}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

SEEDS=(42 43 44)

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
)

echo "============================================================"
echo "  IJCV Multi-Seed Low-Contrast Training"
echo "  Seeds: ${SEEDS[*]}"
echo "  Dataset: $DATASET"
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

# ── Synthetic Low-Contrast ──────────────────────────────────────────
run_synthetic() {
    for seed in "${SEEDS[@]}"; do
        run_exp "Synthetic-LC seed=$seed" "logs_multiseed_synth_lc_s${seed}.txt" \
            python tools/train_synthetic.py \
                "${COMMON_ARGS[@]}" \
                --data-dir datasets/HiddenFruits_LowContrast \
                --num-frames 8 \
                --seed "$seed" \
                --log-dir "logs/multiseed_synth_lc_seed${seed}" \
        || echo "WARNING: Synthetic-LC seed=$seed failed with rc=$?"
    done
}

# ── KFuji Low-Contrast ─────────────────────────────────────────────
run_kfuji() {
    for seed in "${SEEDS[@]}"; do
        run_exp "KFuji-LC seed=$seed" "logs_multiseed_kfuji_lc_s${seed}.txt" \
            python tools/train_synthetic.py \
                "${COMMON_ARGS[@]}" \
                --data-dir datasets/KFuji_HiddenFruits_LowContrast \
                --num-frames 4 \
                --seed "$seed" \
                --log-dir "logs/multiseed_kfuji_lc_seed${seed}" \
        || echo "WARNING: KFuji-LC seed=$seed failed with rc=$?"
    done
}

case "$DATASET" in
    synthetic) run_synthetic ;;
    kfuji)     run_kfuji ;;
    all)       run_synthetic; run_kfuji ;;
    *)         echo "Unknown dataset '$DATASET'. Use: synthetic | kfuji | all"; exit 1 ;;
esac

echo ""
echo "============================================================"
echo "  Multi-seed low-contrast training complete — $(date)"
echo "  Check logs/multiseed_synth_lc_*/ and logs/multiseed_kfuji_lc_*/"
echo "============================================================"
