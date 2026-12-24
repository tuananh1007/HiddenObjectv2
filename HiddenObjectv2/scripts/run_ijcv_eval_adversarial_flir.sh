#!/usr/bin/env bash
# run_ijcv_eval_adversarial_flir.sh
# ─────────────────────────────────────────────────────────────────────
# Run adversarial robustness evaluation (FGSM + PGD-10) on FLIR Person
# using existing checkpoints. Extends Table 10 (KFuji only) to real data.
#
# Eval-only — no training needed. ~20 min per epsilon × 6 epsilons × 2 attacks.
#
# Usage (from the code root, HiddenObjectv2/):
#   bash scripts/run_ijcv_eval_adversarial_flir.sh
#
# Environment: PYTHON, SKIP_PREFLIGHT, CUDA_VISIBLE_DEVICES (default 0). This script runs one
# job at a time, so GPU_A and GPU_B do not apply.
# PERSON_CKPT overrides the checkpoint that is evaluated.
# ─────────────────────────────────────────────────────────────────────

set -e

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

PERSON_CKPT="${PERSON_CKPT:-logs/exp13_person_baseline_vmamba/ckpt/s2_epoch_030.pth}"
FLIR_HR_HINT="Build it with: python tools/prepare_flir_adas_thermal.py --flir-root datasets/FLIR_ADAS_v2 --out-root datasets_hr --height 373 --width 548"

require_path "$PERSON_CKPT" \
    "No released script writes this path. Point PERSON_CKPT at a VMamba-Tiny checkpoint trained on datasets_hr/FLIR_ADAS_Person with tools/train_synthetic.py. scripts/run_ijcv_multiseed_flir.sh trains comparable models (logs/multiseed_flir_person_seed42/ckpt/s2_epoch_030.pth)."
require_path datasets_hr/FLIR_ADAS_Person "$FLIR_HR_HINT"
preflight_done

echo "============================================================"
echo "  IJCV Adversarial Evaluation on FLIR Person"
echo "  GPU: $CUDA_VISIBLE_DEVICES"
echo "============================================================"

echo ""
echo ">>> FLIR Person VMamba-Tiny adversarial eval"
"$PY" tools/eval_adversarial.py \
        --ckpt "$PERSON_CKPT" \
        --data-dir datasets_hr/FLIR_ADAS_Person \
        --backbone vmamba_tiny \
        --img-h 373 --img-w 548 \
        --num-frames 4 \
        --epsilons 0.001,0.005,0.01,0.02,0.05,0.1 \
        --pgd-steps 10 \
        --name "FLIR Person VMamba-Tiny" \
        --out-json logs/adversarial_flir_person_vmamba.json \
    2>&1 | tee logs_adversarial_flir_person.txt
RC=${PIPESTATUS[0]}

echo ""
echo "============================================================"
echo "  Adversarial eval complete — $(date)"
echo "  Report: logs/adversarial_flir_person_vmamba.json"
echo "============================================================"
exit "$RC"
