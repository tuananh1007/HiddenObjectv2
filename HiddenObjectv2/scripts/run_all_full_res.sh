#!/usr/bin/env bash
# run_all_full_res.sh
# Run all full-resolution experiments in two groups, one per GPU, in parallel.
# GPU_A: KFuji VMamba experiments (v5, v6-temporal, ablate-alpha, ablate-k)
# GPU_B: Comparison and cross-species/real-world experiments (stub backbone)
# When GPU_A equals GPU_B the two groups run one after the other.
#
# Usage (from the code root, HiddenObjectv2/):
#   bash scripts/run_all_full_res.sh
# Environment: PYTHON, GPU_A, GPU_B, SKIP_PREFLIGHT.
#
# Each experiment's output is tee'd to a per-run .txt file.
# Each group's console output goes to logs/console/gpu{0,1}_master.log.

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

echo "============================================================"
echo "  run_all_full_res.sh — starting $(date)"
echo "  Working dir: $PROJECT_DIR"
echo "============================================================"

# Inputs
require_path datasets/KFuji_HiddenFruits_Ellipse \
    "Build it with: python tools/prepare_kfuji.py --kfuji-dir '<KFuji>/preprocessed data' --out-dir datasets/KFuji_HiddenFruits_Ellipse --mask-type ellipse"
require_path datasets/HiddenFruits_HeatPulse \
    "Build it with: python tools/generate_synthetic_data.py --out-dir datasets/HiddenFruits_HeatPulse --mode heat_pulse"
require_path datasets/HiddenFruits_Passive \
    "Build it with: python tools/generate_synthetic_data.py --out-dir datasets/HiddenFruits_Passive --mode passive"
require_path datasets/FLIR_ADAS_Person \
    "Build it with: python tools/prepare_flir_adas_thermal.py --flir-root datasets/FLIR_ADAS_v2 --out-root datasets --height 120 --width 160"
require_path datasets/FLIR_ADAS_Vehicle \
    "Build it with: python tools/prepare_flir_adas_thermal.py --flir-root datasets/FLIR_ADAS_v2 --out-root datasets --height 120 --width 160"
require_path logs/physics_pretrain_combined/physics_encoder.pth "$HINT_PRETRAIN_COMBINED"
require_path logs/physics_pretrain_flir_combined/physics_encoder.pth "$HINT_PRETRAIN_FLIR_COMBINED"
require_path pretrained/vmamba/vssmtiny_dp01_ckpt_epoch_292.pth \
    "ImageNet VMamba-Tiny weights. Without this file the backbone is randomly initialised."
preflight_done

run_exp() {
    local label="$1"; shift
    local logfile="$1"; shift
    echo ">>> [$label] starting at $(date)"
    "$@" 2>&1 | tee "$logfile"
    local rc=${PIPESTATUS[0]}
    echo ">>> [$label] finished (rc=$rc) at $(date)"
    return $rc
}

# ----------------------------------------------------------------
# Group 1 (GPU_A): KFuji VMamba experiments, sequential
# ----------------------------------------------------------------
run_gpu0() {
    local RC=0

    run_exp "v5 VMamba 373x548" "logs_kfuji_vmamba_v5_full.txt" \
        "$PY" tools/train_synthetic.py \
            --data-dir datasets/KFuji_HiddenFruits_Ellipse \
            --backbone vmamba_tiny \
            --stage2-only logs/physics_pretrain_combined/physics_encoder.pth \
            --stage2-epochs 30 --batch-size 4 \
            --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
            --log-dir logs/kfuji_vmamba_v5_full --val-every 5 \
        || RC=$?

    run_exp "v6 Temporal PCAF 373x548" "logs_kfuji_vmamba_v6_full.txt" \
        "$PY" tools/train_synthetic.py \
            --data-dir datasets/KFuji_HiddenFruits_Ellipse \
            --backbone vmamba_tiny \
            --stage2-only logs/physics_pretrain_flir_combined/physics_encoder.pth \
            --stage2-epochs 30 --batch-size 4 \
            --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
            --temporal-pcaf \
            --log-dir logs/kfuji_vmamba_v6_full --val-every 5 \
        || RC=$?

    run_exp "ablate-alpha 373x548" "logs_kfuji_ablate_alpha_full.txt" \
        "$PY" tools/train_synthetic.py \
            --data-dir datasets/KFuji_HiddenFruits_Ellipse \
            --backbone vmamba_tiny \
            --stage2-only logs/physics_pretrain_flir_combined/physics_encoder.pth \
            --stage2-epochs 30 --batch-size 4 \
            --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
            --temporal-pcaf --ablate-alpha \
            --log-dir logs/kfuji_ablate_alpha_full --val-every 5 \
        || RC=$?

    run_exp "ablate-k 373x548" "logs_kfuji_ablate_k_full.txt" \
        "$PY" tools/train_synthetic.py \
            --data-dir datasets/KFuji_HiddenFruits_Ellipse \
            --backbone vmamba_tiny \
            --stage2-only logs/physics_pretrain_flir_combined/physics_encoder.pth \
            --stage2-epochs 30 --batch-size 4 \
            --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
            --temporal-pcaf --ablate-k \
            --log-dir logs/kfuji_ablate_k_full --val-every 5 \
        || RC=$?

    echo "[GPU $GPU_A] All VMamba experiments done (RC=$RC) at $(date)"
    return $RC
}

# ----------------------------------------------------------------
# Group 2 (GPU_B): stub backbone experiments, sequential
# ----------------------------------------------------------------
run_gpu1() {
    local RC=0

    run_exp "compare heat-pulse" "logs_compare_heat_pulse_full.txt" \
        "$PY" tools/train_synthetic.py \
            --data-dir datasets/HiddenFruits_HeatPulse \
            --backbone stub --stage1-epochs 20 --stage2-epochs 30 \
            --batch-size 8 --img-h 120 --img-w 160 --num-workers 4 \
            --log-dir logs/compare_heat_pulse_full --val-every 5 \
        || RC=$?

    run_exp "compare passive" "logs_compare_passive_full.txt" \
        "$PY" tools/train_synthetic.py \
            --data-dir datasets/HiddenFruits_Passive \
            --backbone stub --stage1-epochs 20 --stage2-epochs 30 \
            --batch-size 8 --img-h 120 --img-w 160 --num-workers 4 \
            --log-dir logs/compare_passive_full --val-every 5 \
        || RC=$?

    run_exp "cross-species baseline" "logs_cross_species_baseline_full.txt" \
        "$PY" tools/train_synthetic.py \
            --data-dir datasets/HiddenFruits_HeatPulse \
            --backbone stub --stage1-epochs 20 --stage2-epochs 30 \
            --batch-size 8 --img-h 120 --img-w 160 --num-workers 4 \
            --log-dir logs/cross_species_baseline_full --val-every 5 \
        || RC=$?

    run_exp "cross-species +SimCLR w=0.1" "logs_cross_species_contrast_full.txt" \
        "$PY" tools/train_synthetic.py \
            --data-dir datasets/HiddenFruits_HeatPulse \
            --backbone stub --stage1-epochs 20 --stage2-epochs 30 \
            --batch-size 8 --img-h 120 --img-w 160 --num-workers 4 \
            --w-contrast 0.1 \
            --log-dir logs/cross_species_contrast_full --val-every 5 \
        || RC=$?

    run_exp "cross-species +MoCo w=0.1 (Exp16)" "logs_cross_species_moco_w01_full.txt" \
        "$PY" tools/train_synthetic.py \
            --data-dir datasets/HiddenFruits_HeatPulse \
            --backbone stub --stage1-epochs 20 --stage2-epochs 30 \
            --batch-size 8 --img-h 120 --img-w 160 --num-workers 4 \
            --w-contrast 0.1 --use-moco \
            --log-dir logs/cross_species_moco_w01_full --val-every 5 \
        || RC=$?

    run_exp "cross-species +MoCo w=0.01 (NEW)" "logs_cross_species_moco_w001.txt" \
        "$PY" tools/train_synthetic.py \
            --data-dir datasets/HiddenFruits_HeatPulse \
            --backbone stub --stage1-epochs 20 --stage2-epochs 30 \
            --batch-size 8 --img-h 120 --img-w 160 --num-workers 4 \
            --w-contrast 0.01 --use-moco \
            --log-dir logs/cross_species_moco_w001 --val-every 5 \
        || RC=$?

    run_exp "FLIR Person baseline (Exp13)" "logs_cross_real_baseline_full.txt" \
        "$PY" tools/train_synthetic.py \
            --data-dir datasets/FLIR_ADAS_Person \
            --backbone stub --stage1-epochs 10 --stage2-epochs 30 \
            --batch-size 16 --img-h 120 --img-w 160 --num-workers 4 \
            --log-dir logs/cross_real_baseline_full --val-every 5 \
        || RC=$?

    run_exp "FLIR Person +contrast (Exp13)" "logs_cross_real_contrast_full.txt" \
        "$PY" tools/train_synthetic.py \
            --data-dir datasets/FLIR_ADAS_Person \
            --backbone stub --stage1-epochs 10 --stage2-epochs 30 \
            --batch-size 16 --img-h 120 --img-w 160 --num-workers 4 \
            --w-contrast 0.1 \
            --log-dir logs/cross_real_contrast_full --val-every 5 \
        || RC=$?

    run_exp "FLIR Vehicle baseline (Exp14)" "logs_cross_vehicle_baseline_full.txt" \
        "$PY" tools/train_synthetic.py \
            --data-dir datasets/FLIR_ADAS_Vehicle \
            --backbone stub --stage1-epochs 10 --stage2-epochs 30 \
            --batch-size 16 --img-h 120 --img-w 160 --num-workers 4 \
            --log-dir logs/cross_vehicle_baseline_full --val-every 5 \
        || RC=$?

    run_exp "FLIR Vehicle +contrast (Exp14)" "logs_cross_vehicle_contrast_full.txt" \
        "$PY" tools/train_synthetic.py \
            --data-dir datasets/FLIR_ADAS_Vehicle \
            --backbone stub --stage1-epochs 10 --stage2-epochs 30 \
            --batch-size 16 --img-h 120 --img-w 160 --num-workers 4 \
            --w-contrast 0.1 \
            --log-dir logs/cross_vehicle_contrast_full --val-every 5 \
        || RC=$?

    echo "[GPU $GPU_B] All stub experiments done (RC=$RC) at $(date)"
    return $RC
}

# ----------------------------------------------------------------
# Launch both GPU groups
# ----------------------------------------------------------------

# Each group runs in a subshell so that CUDA_VISIBLE_DEVICES is scoped to it.
mkdir -p logs/console
LOG_A=logs/console/gpu0_master.log
LOG_B=logs/console/gpu1_master.log
GPU0_EXIT=0
GPU1_EXIT=0

if [ "$GPU_A" = "$GPU_B" ]; then
    echo "Running the VMamba group on GPU $GPU_A, output in $LOG_A"
    ( export CUDA_VISIBLE_DEVICES="$GPU_A"; run_gpu0 ) > "$LOG_A" 2>&1 || GPU0_EXIT=$?
    echo "Running the stub group on GPU $GPU_B, output in $LOG_B"
    ( export CUDA_VISIBLE_DEVICES="$GPU_B"; run_gpu1 ) > "$LOG_B" 2>&1 || GPU1_EXIT=$?
else
    echo "Launching GPU $GPU_A (VMamba) experiments in background..."
    ( export CUDA_VISIBLE_DEVICES="$GPU_A"; run_gpu0 ) > "$LOG_A" 2>&1 &
    PID_GPU0=$!

    echo "Launching GPU $GPU_B (stub) experiments in background..."
    ( export CUDA_VISIBLE_DEVICES="$GPU_B"; run_gpu1 ) > "$LOG_B" 2>&1 &
    PID_GPU1=$!

    echo "GPU $GPU_A PID: $PID_GPU0  |  GPU $GPU_B PID: $PID_GPU1"
    echo "Experiments running. Monitor with:"
    echo "  tail -f $LOG_A"
    echo "  tail -f $LOG_B"
    echo ""

    # Wait and capture exit codes
    wait $PID_GPU0 || GPU0_EXIT=$?
    wait $PID_GPU1 || GPU1_EXIT=$?
fi

# ----------------------------------------------------------------
# Summary
# ----------------------------------------------------------------
echo ""
echo "============================================================"
echo "  SUMMARY — $(date)"
echo "============================================================"
echo "  GPU $GPU_A (VMamba KFuji) : exit $GPU0_EXIT"
echo "  GPU $GPU_B (Stub experiments) : exit $GPU1_EXIT"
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
