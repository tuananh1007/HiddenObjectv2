#!/usr/bin/env bash
# run_ijcv_all.sh
# ─────────────────────────────────────────────────────────────────────
# Master script for ALL IJCV revision experiments.
#
# Organizes experiments into phases by dependency and resource usage:
#
#   Phase 0: Data preparation (fast, CPU only)
#   Phase 1: Eval-only experiments (use existing checkpoints, ~30 min total)
#   Phase 2: Training experiments — multi-seed (long, GPU-bound)
#   Phase 3: Training experiments — temporal ablation (medium)
#   Phase 4: HiddenObjectv1 baseline comparison (long, GPU-bound)
#
# Estimated total wall time (single GPU, sequential):
#   Phase 0: ~5 min
#   Phase 1: ~1 hour
#   Phase 2: ~42 hours (12 FLIR runs × 3h + 6 LC runs × 2h)
#   Phase 3: ~14 hours (7 runs × 2h)
#   Phase 4: ~10 hours (3 HiddenObjectv1 configs × 3h)
#   Total:   ~67 hours sequential
#
# With 2 GPUs in parallel, total ~35 hours.
#
# Usage (from the code root, HiddenObjectv2/):
#   bash scripts/run_ijcv_all.sh                  # run everything
#   bash scripts/run_ijcv_all.sh phase1           # eval-only (fast)
#   bash scripts/run_ijcv_all.sh phase2           # multi-seed training
#   bash scripts/run_ijcv_all.sh phase3           # temporal ablation
#   bash scripts/run_ijcv_all.sh phase4           # v1 baselines
#   bash scripts/run_ijcv_all.sh phase1 phase2    # combine phases
#
# Scheduling:
#   # Run tomorrow at 8am:
#   echo "cd $(pwd) && bash scripts/run_ijcv_all.sh 2>&1 | tee run_ijcv_all.log" | at 08:00 tomorrow
#
#   # Or use nohup for immediate background execution:
#   nohup bash scripts/run_ijcv_all.sh > run_ijcv_all.log 2>&1 &
#
#   # Or with screen:
#   screen -dmS ijcv bash -c 'bash scripts/run_ijcv_all.sh 2>&1 | tee run_ijcv_all.log'
#
# Environment: PYTHON, SKIP_PREFLIGHT, CUDA_VISIBLE_DEVICES (default 0), and PERSON_CKPT and
# VEHICLE_CKPT for the phase 1 evaluations. Phases run one job at a time, so GPU_A and GPU_B
# do not apply.
# ─────────────────────────────────────────────────────────────────────

set -e

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# If no phases specified, run all
if [ $# -eq 0 ]; then
    PHASES="phase0 phase1 phase2 phase3 phase4"
else
    PHASES="$*"
fi

# A step that ends with a non-zero exit code (including a called script that stops at its
# input check) does not stop the later steps. The failures are listed at the end and the
# script then exits 1.
FAILED_STEPS=()
check_step() {   # check_step NAME EXIT_CODE
    if [ "$2" -ne 0 ]; then
        echo "  WARNING: step '$1' ended with exit code $2" >&2
        FAILED_STEPS+=("$1 (exit $2)")
    fi
    return 0
}

# Inputs of the python calls made directly here; each called script checks its own.
for phase in $PHASES; do
    case "$phase" in
        phase0)
            FLIR_HR_HINT="Build it with: python tools/prepare_flir_adas_thermal.py --flir-root datasets/FLIR_ADAS_v2 --out-root datasets_hr --height 373 --width 548"
            require_path datasets_hr/FLIR_ADAS_Person "$FLIR_HR_HINT"
            require_path datasets_hr/FLIR_ADAS_Vehicle "$FLIR_HR_HINT"
            require_path datasets/HiddenFruits_HeatPulse_Occ_HR \
                "Read by tools/prepare_v1_data.py. The release records no command that builds it."
            ;;
        phase1)
            require_path logs/kfuji_vmamba_v5_full/ckpt/s2_epoch_030.pth \
                "Produced by scripts/run_all_full_res.sh"
            require_path datasets/KFuji_HiddenFruits \
                "'True GT' variant. The release does not record how it was built: tools/prepare_kfuji.py offers only box and ellipse masks."
            ;;
    esac
done
preflight_done

START_TIME=$(date +%s)

echo "================================================================"
echo "  IJCV REVISION — MASTER EXPERIMENT RUNNER"
echo "  Started: $(date)"
echo "  GPU: $CUDA_VISIBLE_DEVICES"
echo "  Phases: $PHASES"
echo "  Working dir: $PROJECT_DIR"
echo "================================================================"


# ══════════════════════════════════════════════════════════════════════
# Phase 0: Data Preparation
# ══════════════════════════════════════════════════════════════════════
run_phase0() {
    echo ""
    echo "╔══════════════════════════════════════════════════════════════╗"
    echo "║  PHASE 0: Data Preparation                                  ║"
    echo "╚══════════════════════════════════════════════════════════════╝"

    echo ">>> Preparing HiddenObjectv1-format datasets..."
    "$PY" tools/prepare_v1_data.py --dataset all \
        2>&1 | tee logs_phase0_data_prep.txt
    check_step "phase0 data preparation" "${PIPESTATUS[0]}"
    echo "  Phase 0 complete."
}


# ══════════════════════════════════════════════════════════════════════
# Phase 1: Eval-Only Experiments (existing checkpoints)
# ══════════════════════════════════════════════════════════════════════
run_phase1() {
    echo ""
    echo "╔══════════════════════════════════════════════════════════════╗"
    echo "║  PHASE 1: Evaluation-Only Experiments (~1 hour)             ║"
    echo "╚══════════════════════════════════════════════════════════════╝"

    # 1a. Detailed FLIR evaluation (per-class IoU, size-stratified)
    echo ""
    echo "─── 1a: Detailed FLIR Per-Class IoU ───"
    bash "$SCRIPTS_DIR/run_ijcv_eval_flir_detailed.sh" 2>&1 | tee logs_phase1_flir_detailed.txt
    check_step "phase1a FLIR detailed evaluation" "${PIPESTATUS[0]}"

    # 1b. Adversarial evaluation on FLIR Person
    echo ""
    echo "─── 1b: Adversarial Robustness on FLIR Person ───"
    bash "$SCRIPTS_DIR/run_ijcv_eval_adversarial_flir.sh" 2>&1 | tee logs_phase1_adversarial_flir.txt
    check_step "phase1b adversarial evaluation" "${PIPESTATUS[0]}"

    # 1c. Occlusion-level analysis on KFuji
    echo ""
    echo "─── 1c: KFuji Occlusion Analysis ───"
    "$PY" tools/eval_occlusion_analysis.py \
            --ckpt logs/kfuji_vmamba_v5_full/ckpt/s2_epoch_030.pth \
            --data-dir datasets/KFuji_HiddenFruits \
            --backbone vmamba_tiny --img-h 373 --img-w 548 \
        2>&1 | tee logs_phase1_occlusion_analysis.txt
    check_step "phase1c occlusion analysis" "${PIPESTATUS[0]}"

    echo ""
    echo "  Phase 1 complete."
}


# ══════════════════════════════════════════════════════════════════════
# Phase 2: Multi-Seed Training
# ══════════════════════════════════════════════════════════════════════
run_phase2() {
    echo ""
    echo "╔══════════════════════════════════════════════════════════════╗"
    echo "║  PHASE 2: Multi-Seed Training (~42 hours)                   ║"
    echo "╚══════════════════════════════════════════════════════════════╝"

    # 2a. FLIR cross-material multi-seed
    echo ""
    echo "─── 2a: Multi-seed FLIR Cross-Material ───"
    bash "$SCRIPTS_DIR/run_ijcv_multiseed_flir.sh" 2>&1 | tee logs_phase2_multiseed_flir.txt
    check_step "phase2a multi-seed FLIR" "${PIPESTATUS[0]}"

    # 2b. Low-contrast multi-seed
    echo ""
    echo "─── 2b: Multi-seed Low-Contrast ───"
    bash "$SCRIPTS_DIR/run_ijcv_multiseed_lowcontrast.sh" 2>&1 | tee logs_phase2_multiseed_lowcontrast.txt
    check_step "phase2b multi-seed low-contrast" "${PIPESTATUS[0]}"

    echo ""
    echo "  Phase 2 complete."
}


# ══════════════════════════════════════════════════════════════════════
# Phase 3: Temporal Ablation
# ══════════════════════════════════════════════════════════════════════
run_phase3() {
    echo ""
    echo "╔══════════════════════════════════════════════════════════════╗"
    echo "║  PHASE 3: Temporal Frame Ablation (~14 hours)               ║"
    echo "╚══════════════════════════════════════════════════════════════╝"

    bash "$SCRIPTS_DIR/run_ijcv_temporal_ablation.sh" 2>&1 | tee logs_phase3_temporal_ablation.txt
    check_step "phase3 temporal ablation" "${PIPESTATUS[0]}"

    echo ""
    echo "  Phase 3 complete."
}


# ══════════════════════════════════════════════════════════════════════
# Phase 4: HiddenObjectv1 Baselines
# ══════════════════════════════════════════════════════════════════════
run_phase4() {
    echo ""
    echo "╔══════════════════════════════════════════════════════════════╗"
    echo "║  PHASE 4: HiddenObjectv1 Baseline Comparison (~10 hours)             ║"
    echo "╚══════════════════════════════════════════════════════════════╝"

    bash "$SCRIPTS_DIR/run_ijcv_v1_baselines.sh" 2>&1 | tee logs_phase4_v1_baselines.txt
    check_step "phase4 v1 baselines" "${PIPESTATUS[0]}"

    echo ""
    echo "  Phase 4 complete."
}


# ══════════════════════════════════════════════════════════════════════
# Execute requested phases
# ══════════════════════════════════════════════════════════════════════
for phase in $PHASES; do
    case "$phase" in
        phase0) run_phase0 ;;
        phase1) run_phase1 ;;
        phase2) run_phase2 ;;
        phase3) run_phase3 ;;
        phase4) run_phase4 ;;
        *)      echo "WARNING: Unknown phase '$phase', skipping." ;;
    esac
done


# ══════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════
END_TIME=$(date +%s)
ELAPSED=$(( END_TIME - START_TIME ))
HOURS=$(( ELAPSED / 3600 ))
MINS=$(( (ELAPSED % 3600) / 60 ))

echo ""
echo "================================================================"
if [ "${#FAILED_STEPS[@]}" -eq 0 ]; then
    echo "  IJCV REVISION EXPERIMENTS COMPLETE"
else
    echo "  IJCV REVISION EXPERIMENTS FINISHED WITH ${#FAILED_STEPS[@]} FAILED STEP(S):"
    for step in "${FAILED_STEPS[@]}"; do
        echo "    - $step"
    done
fi
echo "  Finished: $(date)"
echo "  Elapsed:  ${HOURS}h ${MINS}m"
echo ""
echo "  Results:"
echo "    Phase 1 (eval):    logs/eval_flir_*.json"
echo "                       logs/adversarial_flir_*.json"
echo "                       logs/eval_occlusion_analysis.json"
echo "    Phase 2 (seeds):   logs/multiseed_flir_*/"
echo "                       logs/multiseed_*_lc_*/"
echo "    Phase 3 (temporal): logs/temporal_ablation_*/"
echo "    Phase 4 (v1):      log_final/log_flir_*/"
echo "                       log_final/log_occluded/"
echo "================================================================"

if [ "${#FAILED_STEPS[@]}" -ne 0 ]; then
    exit 1
fi
