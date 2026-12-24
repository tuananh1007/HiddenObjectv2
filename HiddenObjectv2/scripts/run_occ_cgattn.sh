#!/usr/bin/env bash
# run_occ_cgattn.sh
# Occluded-RGB and count-guided attention experiments.
#
# Experiments covered:
#   physics_occ       — Exp 9: physics model on HiddenFruits_HeatPulse_Occ
#   rgb_unet_occ      — Exp 9: RGB-only UNet baseline
#   rgb_deeplabv3p_occ — Exp 9: RGB-only DeepLabV3+ baseline
#   cg_attn_heatpulse — Exp 10: count-guided attention on HeatPulse
#   cg_attn_passive   — Exp 10: count-guided attention on Passive
#
# All run sequentially on GPU_B. Total wall time: ~30 min.
#
# Usage (from the code root, HiddenObjectv2/):
#   bash scripts/run_occ_cgattn.sh
# Environment: PYTHON, GPU_B, SKIP_PREFLIGHT.

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

export CUDA_VISIBLE_DEVICES="$GPU_B"

echo "============================================================"
echo "  run_occ_cgattn.sh — starting $(date)"
echo "  GPU $GPU_B free: $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU_B") MiB"
echo "============================================================"

# Inputs
require_path datasets/HiddenFruits_HeatPulse_Occ \
    "Build it with: python tools/generate_synthetic_data.py --out-dir datasets/HiddenFruits_HeatPulse_Occ --mode heat_pulse --occlude-rgb"
require_path datasets/HiddenFruits_HeatPulse \
    "Build it with: python tools/generate_synthetic_data.py --out-dir datasets/HiddenFruits_HeatPulse --mode heat_pulse"
require_path datasets/HiddenFruits_Passive \
    "Build it with: python tools/generate_synthetic_data.py --out-dir datasets/HiddenFruits_Passive --mode passive"
preflight_done

run_exp() {
    local label="$1"; shift
    local logfile="$1"; shift
    echo ""
    echo ">>> [$label] starting at $(date)"
    "$@" 2>&1 | tee "$logfile"
    local rc=${PIPESTATUS[0]}
    echo ">>> [$label] finished (rc=$rc) at $(date)"
    return $rc
}

RC=0

# ── Exp 9: Physics model on occluded dataset ──────────────────────────────────
run_exp "physics_occ" "logs_physics_occ.txt" \
    "$PY" tools/train_synthetic.py \
        --data-dir datasets/HiddenFruits_HeatPulse_Occ \
        --backbone stub \
        --stage1-epochs 20 --stage2-epochs 30 \
        --batch-size 8 \
        --img-h 120 --img-w 160 \
        --num-workers 4 \
        --log-dir logs/physics_occ \
        --val-every 5 \
    || RC=$?

# ── Exp 9: RGB-only baselines ─────────────────────────────────────────────────
run_exp "rgb_unet_occ" "logs_rgb_unet_occ.txt" \
    "$PY" tools/train_rgb_baseline.py \
        --data-dir datasets/HiddenFruits_HeatPulse_Occ \
        --arch unet \
        --epochs 50 \
        --batch-size 8 \
        --img-h 120 --img-w 160 \
        --num-workers 4 \
        --log-dir logs/rgb_unet_occ \
    || RC=$?

run_exp "rgb_deeplabv3p_occ" "logs_rgb_deeplabv3p_occ.txt" \
    "$PY" tools/train_rgb_baseline.py \
        --data-dir datasets/HiddenFruits_HeatPulse_Occ \
        --arch deeplabv3p \
        --epochs 50 \
        --batch-size 8 \
        --img-h 120 --img-w 160 \
        --num-workers 4 \
        --log-dir logs/rgb_deeplabv3p_occ \
    || RC=$?

# ── Exp 10: Count-guided attention ────────────────────────────────────────────
run_exp "cg_attn_heatpulse" "logs_cg_attn_heatpulse.txt" \
    "$PY" tools/train_synthetic.py \
        --data-dir datasets/HiddenFruits_HeatPulse \
        --backbone stub \
        --stage1-epochs 20 --stage2-epochs 30 \
        --batch-size 8 \
        --img-h 120 --img-w 160 \
        --num-workers 4 \
        --log-dir logs/cg_attn_heatpulse \
        --val-every 5 \
    || RC=$?

run_exp "cg_attn_passive" "logs_cg_attn_passive.txt" \
    "$PY" tools/train_synthetic.py \
        --data-dir datasets/HiddenFruits_Passive \
        --backbone stub \
        --stage1-epochs 20 --stage2-epochs 30 \
        --batch-size 8 \
        --img-h 120 --img-w 160 \
        --num-workers 4 \
        --log-dir logs/cg_attn_passive \
        --val-every 5 \
    || RC=$?

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
echo "============================================================"
echo "  SUMMARY — $(date)"
echo "============================================================"
for d in physics_occ rgb_unet_occ rgb_deeplabv3p_occ cg_attn_heatpulse cg_attn_passive; do
    best="logs/$d/ckpt/best.pth"
    [ -f "$best" ] && echo "  ✓ $d" || echo "  ✗ $d  (no best.pth)"
done
echo "  Overall RC: $RC"
echo "============================================================"
exit $RC
