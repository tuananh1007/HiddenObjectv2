#!/usr/bin/env bash
# run_ijcv_eval_adversarial_flir.sh
# ─────────────────────────────────────────────────────────────────────
# Run adversarial robustness evaluation (FGSM + PGD-10) on FLIR Person
# using existing checkpoints. Extends Table 10 (KFuji only) to real data.
#
# Eval-only — no training needed. ~20 min per epsilon × 6 epsilons × 2 attacks.
#
# Usage (from Code/HiddenObjectv2/):
#   bash run_ijcv_eval_adversarial_flir.sh
# ─────────────────────────────────────────────────────────────────────

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

echo "============================================================"
echo "  IJCV Adversarial Evaluation on FLIR Person"
echo "  GPU: $CUDA_VISIBLE_DEVICES"
echo "============================================================"

echo ""
echo ">>> FLIR Person VMamba-Tiny adversarial eval"
conda run -n hiddenfruit --no-capture-output \
    python tools/eval_adversarial.py \
        --ckpt logs/exp13_person_baseline_vmamba/ckpt/s2_epoch_030.pth \
        --data-dir datasets_hr/FLIR_ADAS_Person \
        --backbone vmamba_tiny \
        --img-h 373 --img-w 548 \
        --num-frames 4 \
        --epsilons 0.001,0.005,0.01,0.02,0.05,0.1 \
        --pgd-steps 10 \
        --name "FLIR Person VMamba-Tiny" \
        --out-json logs/adversarial_flir_person_vmamba.json \
    2>&1 | tee logs_adversarial_flir_person.txt

echo ""
echo "============================================================"
echo "  Adversarial eval complete — $(date)"
echo "  Report: logs/adversarial_flir_person_vmamba.json"
echo "============================================================"
