#!/usr/bin/env bash
# Master script. Runs, in this order:
#   Phase 1         zero-shot evals on HiddenFruits_Real   (run_phase1_zeroshot.sh)
#   Reference runs  T=8 training, seeds 42/43/44           (run_phase0_real_seeds.sh)
#   Phase 2         temporal ablation T=1,2,4              (run_phase2_temporal_ablation.sh)
#   Phase 3         pretraining ablation                   (run_phase3_pretrain_ablation.sh)
#   Phase 4         cross-material evals of the seed 42 reference run (below)
#
# Usage (from the code root, HiddenObjectv2/):
#   bash scripts/run_all_phases.sh
#   Environment variables: PYTHON, GPU_A, GPU_B, SKIP_PREFLIGHT,
#   HEATPULSE_CKPT, PASSIVE_CKPT (see scripts/_common.sh).

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

# No released script writes these two checkpoints; override the paths through the environment.
HEATPULSE_CKPT="${HEATPULSE_CKPT:-logs/exp8_heatpulse_vmamba/ckpt/best.pth}"
PASSIVE_CKPT="${PASSIVE_CKPT:-logs/exp8_passive_vmamba/ckpt/best.pth}"

# Inputs of all phases, checked here so that a missing one stops the run at the start
# and not after days of training.
require_path datasets/HiddenFruits_Real "$HINT_DATASET"
require_path logs/kfuji_vmamba_v5_full/ckpt/best.pth "Produced by: bash scripts/run_all_full_res.sh"
require_path "$HEATPULSE_CKPT" "No released script writes this path. Point HEATPULSE_CKPT at a VMamba-Tiny checkpoint trained on datasets/HiddenFruits_HeatPulse with tools/train_synthetic.py."
require_path "$PASSIVE_CKPT" "No released script writes this path. Point PASSIVE_CKPT at a VMamba-Tiny checkpoint trained on datasets/HiddenFruits_Passive with tools/train_synthetic.py."
require_path logs/multiseed_flir_person_seed42/ckpt/best.pth "Produced by: bash scripts/run_ijcv_multiseed_flir.sh"
require_path logs/physics_pretrain_citrusfarm/physics_encoder.pth "$HINT_PRETRAIN_CITRUSFARM"
require_path logs/physics_pretrain_flir_combined/physics_encoder.pth "$HINT_PRETRAIN_FLIR_COMBINED"
require_path datasets_hr/FLIR_ADAS_Person "Produced by: python tools/prepare_flir_adas_thermal.py --flir-root datasets/FLIR_ADAS_v2 --out-root datasets_hr --height 373 --width 548"
require_path datasets/KFuji_HiddenFruits_Ellipse "Produced by tools/prepare_kfuji.py with --out-dir datasets/KFuji_HiddenFruits_Ellipse --mask-type ellipse. $HINT_DATASET"
require_path "$VMAMBA_WEIGHTS" "$HINT_VMAMBA_WEIGHTS"
preflight_done

echo "========================================================"
echo "Master experiment runner — $(date)"
echo "========================================================"

# ── Phase 1: zero-shot evals (inference, ~10 min total) ──────────────────────
echo ""
echo ">>> Phase 1: Zero-shot evals (GPU $GPU_A)"
bash "$SCRIPTS_DIR/run_phase1_zeroshot.sh"
echo ">>> Phase 1 done."

# ── Reference runs: T=8, seeds 42/43/44 (read by phases 2 to 4) ───────────────
echo ""
echo ">>> Reference runs: T=8, seeds 42/43/44"
bash "$SCRIPTS_DIR/run_phase0_real_seeds.sh"
echo ">>> Reference runs done."

# ── Phase 2: temporal ablation ────────────────────────────────────────────────
echo ""
echo ">>> Phase 2: Temporal ablation T=1,2,4"
bash "$SCRIPTS_DIR/run_phase2_temporal_ablation.sh"
echo ">>> Phase 2 done."

# ── Phase 3: pretraining ablation ────────────────────────────────────────────
echo ""
echo ">>> Phase 3: Pretraining ablation"
bash "$SCRIPTS_DIR/run_phase3_pretrain_ablation.sh"
echo ">>> Phase 3 done."

# ── Phase 4: cross-material from fine-tuned HiddenFruits_Real ────────────────
echo ""
echo ">>> Phase 4: Cross-material evals (HiddenFruits_Real -> KFuji / FLIR-Person)"
LOG_DIR=logs/crossmaterial_from_hiddenfruit
mkdir -p "$LOG_DIR"

# D1: HiddenFruits_Real (seed 42 best) -> FLIR Person
echo "--- D1: HiddenFruits_Real -> FLIR Person ---"
CUDA_VISIBLE_DEVICES="$GPU_A" "$PY" tools/eval_cross_material.py \
    --ckpt  logs/hiddenfruit_real_seed42/ckpt/best.pth \
    --data-dir datasets_hr/FLIR_ADAS_Person \
    --backbone vmamba_tiny \
    --num-frames 4 \
    --img-h 373 --img-w 548 \
    --name "D1: HiddenFruits_Real->FLIR-Person" \
    2>&1 | tee "$LOG_DIR/D1_real_to_flir_person.log"

# D2: HiddenFruits_Real (seed 42 best) -> KFuji test
echo "--- D2: HiddenFruits_Real -> KFuji ---"
CUDA_VISIBLE_DEVICES="$GPU_A" "$PY" tools/eval_cross_material.py \
    --ckpt  logs/hiddenfruit_real_seed42/ckpt/best.pth \
    --data-dir datasets/KFuji_HiddenFruits_Ellipse \
    --backbone vmamba_tiny \
    --num-frames 4 \
    --img-h 373 --img-w 548 \
    --name "D2: HiddenFruits_Real->KFuji" \
    2>&1 | tee "$LOG_DIR/D2_real_to_kfuji.log"

echo ">>> Phase 4 done."

echo ""
echo "========================================================"
echo "ALL PHASES COMPLETE — $(date)"
echo "========================================================"
