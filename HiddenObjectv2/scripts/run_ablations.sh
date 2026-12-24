#!/usr/bin/env bash
# run_ablations.sh
# Two ablation studies for the PhysicsEncoder:
#   1. Disable alpha  — hold alpha_map = alpha_min (constant)
#   2. Disable k      — hold k_map = k_min (constant)
#
# Matches the settings from the temporal-PCAF baseline run on KFuji_HiddenFruits_Ellipse
# (backbone=vmamba_tiny, stage1=20, stage2=30, batch=2, temporal-pcaf).
#
# Log dirs:
#   logs/kfuji_ablate_alpha/
#   logs/kfuji_ablate_k/
#
# Usage (from the code root, HiddenObjectv2/):
#   bash scripts/run_ablations.sh          # run both sequentially
#   bash scripts/run_ablations.sh alpha    # run only ablate-alpha
#   bash scripts/run_ablations.sh k        # run only ablate-k
# Environment: PYTHON, SKIP_PREFLIGHT, CUDA_VISIBLE_DEVICES.

set -e

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

ABLATION="${1:-both}"

COMMON_ARGS=(
    --data-dir  datasets/KFuji_HiddenFruits_Ellipse
    --backbone  vmamba_tiny
    --stage2-only logs/physics_pretrain_flir_combined/physics_encoder.pth
    --stage2-epochs 30
    --batch-size 2
    --num-frames 4
    --img-h 128
    --img-w 192
    --lr 6e-5
    --temporal-pcaf
    --val-every 5
)

# Inputs
require_path datasets/KFuji_HiddenFruits_Ellipse \
    "Build it with: python tools/prepare_kfuji.py --kfuji-dir '<KFuji>/preprocessed data' --out-dir datasets/KFuji_HiddenFruits_Ellipse --mask-type ellipse"
require_path logs/physics_pretrain_flir_combined/physics_encoder.pth "$HINT_PRETRAIN_FLIR_COMBINED"
require_path pretrained/vmamba/vssmtiny_dp01_ckpt_epoch_292.pth \
    "ImageNet VMamba-Tiny weights. Without this file the backbone is randomly initialised."
preflight_done

echo "============================================================"
echo " HiddenObject PhysicsEncoder Ablation Studies"
echo " Dataset: KFuji_HiddenFruits_Ellipse"
echo " Backbone: vmamba_tiny  |  S1=20  S2=30  bs=2  temporal-pcaf"
echo " Running: $ABLATION"
echo "============================================================"

run_ablate_alpha() {
    echo ""
    echo "------------------------------------------------------------"
    echo " Ablation 1/2: Disable alpha  (alpha_map = alpha_min const)"
    echo "------------------------------------------------------------"
    "$PY" tools/train_synthetic.py \
        "${COMMON_ARGS[@]}" \
        --ablate-alpha \
        --log-dir logs/kfuji_ablate_alpha \
        2>&1 | tee logs_ablate_alpha.txt
    echo "[Done] Ablate-alpha training complete."
}

run_ablate_k() {
    echo ""
    echo "------------------------------------------------------------"
    echo " Ablation 2/2: Disable k      (k_map = k_min constant)"
    echo "------------------------------------------------------------"
    "$PY" tools/train_synthetic.py \
        "${COMMON_ARGS[@]}" \
        --ablate-k \
        --log-dir logs/kfuji_ablate_k \
        2>&1 | tee logs_ablate_k.txt
    echo "[Done] Ablate-k training complete."
}

case "$ABLATION" in
    alpha) run_ablate_alpha ;;
    k)     run_ablate_k ;;
    both)  run_ablate_alpha; run_ablate_k ;;
    *)     echo "Unknown ablation '$ABLATION'. Use: alpha | k | both"; exit 1 ;;
esac

echo ""
echo "============================================================"
echo " All requested ablations finished."
echo " Logs:  logs_ablate_alpha.txt  /  logs_ablate_k.txt"
echo " Ckpts: logs/kfuji_ablate_alpha/  /  logs/kfuji_ablate_k/"
echo "============================================================"
