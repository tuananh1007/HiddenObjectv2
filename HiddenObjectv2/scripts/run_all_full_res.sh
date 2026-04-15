#!/usr/bin/env bash
# run_all_full_res.sh
# Run all full-resolution experiments across 2x RTX 6000 Ada GPUs in parallel.
# GPU 0: KFuji VMamba experiments (v5, v6-temporal, ablate-alpha, ablate-k)
# GPU 1: Comparison and cross-species/real-world experiments (stub backbone)
#
# Usage (from Code/HiddenObjectv2/):
#   bash run_all_full_res.sh
#
# Each experiment's output is tee'd to a per-run .txt file.
# Both GPU groups run in background; the script waits for both.

OURS_V2_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$OURS_V2_DIR"

echo "============================================================"
echo "  run_all_full_res.sh — starting $(date)"
echo "  Working dir: $OURS_V2_DIR"
echo "============================================================"

run_exp() {
    local label="$1"; shift
    local logfile="$1"; shift
    echo ">>> [$label] starting at $(date)"
    conda run -n hiddenfruit --no-capture-output "$@" 2>&1 | tee "$logfile"
    local rc=${PIPESTATUS[0]}
    echo ">>> [$label] finished (rc=$rc) at $(date)"
    return $rc
}

# ----------------------------------------------------------------
# GPU 0: KFuji VMamba experiments (sequential on GPU 0)
# ----------------------------------------------------------------
run_gpu0() {
    local RC=0

    run_exp "v5 VMamba 373x548" "logs_kfuji_vmamba_v5_full.txt" \
        python tools/train_synthetic.py \
            --data-dir datasets/KFuji_HiddenFruits_Ellipse \
            --backbone vmamba_tiny \
            --stage2-only logs/physics_pretrain_combined/physics_encoder.pth \
            --stage2-epochs 30 --batch-size 4 \
            --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
            --log-dir logs/kfuji_vmamba_v5_full --val-every 5 \
        || RC=$?

    run_exp "v6 Temporal PCAF 373x548" "logs_kfuji_vmamba_v6_full.txt" \
        python tools/train_synthetic.py \
            --data-dir datasets/KFuji_HiddenFruits_Ellipse \
            --backbone vmamba_tiny \
            --stage2-only logs/physics_pretrain_flir_combined/physics_encoder.pth \
            --stage2-epochs 30 --batch-size 4 \
            --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
            --temporal-pcaf \
            --log-dir logs/kfuji_vmamba_v6_full --val-every 5 \
        || RC=$?

    run_exp "ablate-alpha 373x548" "logs_kfuji_ablate_alpha_full.txt" \
        python tools/train_synthetic.py \
            --data-dir datasets/KFuji_HiddenFruits_Ellipse \
            --backbone vmamba_tiny \
            --stage2-only logs/physics_pretrain_flir_combined/physics_encoder.pth \
            --stage2-epochs 30 --batch-size 4 \
            --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
            --temporal-pcaf --ablate-alpha \
            --log-dir logs/kfuji_ablate_alpha_full --val-every 5 \
        || RC=$?

    run_exp "ablate-k 373x548" "logs_kfuji_ablate_k_full.txt" \
        python tools/train_synthetic.py \
            --data-dir datasets/KFuji_HiddenFruits_Ellipse \
            --backbone vmamba_tiny \
            --stage2-only logs/physics_pretrain_flir_combined/physics_encoder.pth \
            --stage2-epochs 30 --batch-size 4 \
            --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
            --temporal-pcaf --ablate-k \
            --log-dir logs/kfuji_ablate_k_full --val-every 5 \
        || RC=$?

    echo "[GPU 0] All VMamba experiments done (RC=$RC) at $(date)"
    return $RC
}

# ----------------------------------------------------------------
# GPU 1: Stub backbone experiments (sequential on GPU 1)
# ----------------------------------------------------------------
run_gpu1() {
    local RC=0

    run_exp "compare heat-pulse" "logs_compare_heat_pulse_full.txt" \
        python tools/train_synthetic.py \
            --data-dir datasets/HiddenFruits_HeatPulse \
            --backbone stub --stage1-epochs 20 --stage2-epochs 30 \
            --batch-size 8 --img-h 120 --img-w 160 --num-workers 4 \
            --log-dir logs/compare_heat_pulse_full --val-every 5 \
        || RC=$?

    run_exp "compare passive" "logs_compare_passive_full.txt" \
        python tools/train_synthetic.py \
            --data-dir datasets/HiddenFruits_Passive \
            --backbone stub --stage1-epochs 20 --stage2-epochs 30 \
            --batch-size 8 --img-h 120 --img-w 160 --num-workers 4 \
            --log-dir logs/compare_passive_full --val-every 5 \
        || RC=$?

    run_exp "cross-species baseline" "logs_cross_species_baseline_full.txt" \
        python tools/train_synthetic.py \
            --data-dir datasets/HiddenFruits_HeatPulse \
            --backbone stub --stage1-epochs 20 --stage2-epochs 30 \
            --batch-size 8 --img-h 120 --img-w 160 --num-workers 4 \
            --log-dir logs/cross_species_baseline_full --val-every 5 \
        || RC=$?

    run_exp "cross-species +SimCLR w=0.1" "logs_cross_species_contrast_full.txt" \
        python tools/train_synthetic.py \
            --data-dir datasets/HiddenFruits_HeatPulse \
            --backbone stub --stage1-epochs 20 --stage2-epochs 30 \
            --batch-size 8 --img-h 120 --img-w 160 --num-workers 4 \
            --w-contrast 0.1 \
            --log-dir logs/cross_species_contrast_full --val-every 5 \
        || RC=$?

    run_exp "cross-species +MoCo w=0.1 (Exp16)" "logs_cross_species_moco_w01_full.txt" \
        python tools/train_synthetic.py \
            --data-dir datasets/HiddenFruits_HeatPulse \
            --backbone stub --stage1-epochs 20 --stage2-epochs 30 \
            --batch-size 8 --img-h 120 --img-w 160 --num-workers 4 \
            --w-contrast 0.1 --use-moco \
            --log-dir logs/cross_species_moco_w01_full --val-every 5 \
        || RC=$?

    run_exp "cross-species +MoCo w=0.01 (NEW)" "logs_cross_species_moco_w001.txt" \
        python tools/train_synthetic.py \
            --data-dir datasets/HiddenFruits_HeatPulse \
            --backbone stub --stage1-epochs 20 --stage2-epochs 30 \
            --batch-size 8 --img-h 120 --img-w 160 --num-workers 4 \
            --w-contrast 0.01 --use-moco \
            --log-dir logs/cross_species_moco_w001 --val-every 5 \
        || RC=$?

    run_exp "FLIR Person baseline (Exp13)" "logs_cross_real_baseline_full.txt" \
        python tools/train_synthetic.py \
            --data-dir datasets/FLIR_ADAS_Person \
            --backbone stub --stage1-epochs 10 --stage2-epochs 30 \
            --batch-size 16 --img-h 120 --img-w 160 --num-workers 4 \
            --log-dir logs/cross_real_baseline_full --val-every 5 \
        || RC=$?

    run_exp "FLIR Person +contrast (Exp13)" "logs_cross_real_contrast_full.txt" \
        python tools/train_synthetic.py \
            --data-dir datasets/FLIR_ADAS_Person \
            --backbone stub --stage1-epochs 10 --stage2-epochs 30 \
            --batch-size 16 --img-h 120 --img-w 160 --num-workers 4 \
            --w-contrast 0.1 \
            --log-dir logs/cross_real_contrast_full --val-every 5 \
        || RC=$?

    run_exp "FLIR Vehicle baseline (Exp14)" "logs_cross_vehicle_baseline_full.txt" \
        python tools/train_synthetic.py \
            --data-dir datasets/FLIR_ADAS_Vehicle \
            --backbone stub --stage1-epochs 10 --stage2-epochs 30 \
            --batch-size 16 --img-h 120 --img-w 160 --num-workers 4 \
            --log-dir logs/cross_vehicle_baseline_full --val-every 5 \
        || RC=$?

    run_exp "FLIR Vehicle +contrast (Exp14)" "logs_cross_vehicle_contrast_full.txt" \
        python tools/train_synthetic.py \
            --data-dir datasets/FLIR_ADAS_Vehicle \
            --backbone stub --stage1-epochs 10 --stage2-epochs 30 \
            --batch-size 16 --img-h 120 --img-w 160 --num-workers 4 \
            --w-contrast 0.1 \
            --log-dir logs/cross_vehicle_contrast_full --val-every 5 \
        || RC=$?

    echo "[GPU 1] All stub experiments done (RC=$RC) at $(date)"
    return $RC
}

# ----------------------------------------------------------------
# Launch both GPU groups in parallel
# ----------------------------------------------------------------

# Set CUDA device env var inside the function context by wrapping each
# function call. We use subshells so the env var is scoped.

echo "Launching GPU 0 (VMamba) experiments in background..."
( export CUDA_VISIBLE_DEVICES=0; run_gpu0 ) > logs_gpu0_master.txt 2>&1 &
PID_GPU0=$!

echo "Launching GPU 1 (stub) experiments in background..."
( export CUDA_VISIBLE_DEVICES=1; run_gpu1 ) > logs_gpu1_master.txt 2>&1 &
PID_GPU1=$!

echo "GPU 0 PID: $PID_GPU0  |  GPU 1 PID: $PID_GPU1"
echo "Experiments running. Monitor with:"
echo "  tail -f logs_gpu0_master.txt"
echo "  tail -f logs_gpu1_master.txt"
echo ""

# Wait and capture exit codes
GPU0_EXIT=0
GPU1_EXIT=0
wait $PID_GPU0 || GPU0_EXIT=$?
wait $PID_GPU1 || GPU1_EXIT=$?

# ----------------------------------------------------------------
# Summary
# ----------------------------------------------------------------
echo ""
echo "============================================================"
echo "  SUMMARY — $(date)"
echo "============================================================"
echo "  GPU 0 (VMamba KFuji) : exit $GPU0_EXIT"
echo "  GPU 1 (Stub experiments) : exit $GPU1_EXIT"
echo ""
echo "  Checkpoints:"
for d in kfuji_vmamba_v5_full kfuji_vmamba_v6_full kfuji_ablate_alpha_full kfuji_ablate_k_full \
          compare_heat_pulse_full compare_passive_full cross_species_baseline_full \
          cross_species_contrast_full cross_species_moco_w01_full cross_species_moco_w001 \
          cross_real_baseline_full cross_real_contrast_full \
          cross_vehicle_baseline_full cross_vehicle_contrast_full; do
    best="logs/$d/ckpt/best.pth"
    if [ -f "$best" ]; then
        echo "    ✓ $d"
    else
        echo "    ✗ $d  (missing: $best)"
    fi
done
echo ""
if [ "$GPU0_EXIT" -ne 0 ] || [ "$GPU1_EXIT" -ne 0 ]; then
    echo "  WARNING: one or more experiments exited with non-zero status."
    exit 1
else
    echo "  All experiments completed successfully."
fi
echo "============================================================"
