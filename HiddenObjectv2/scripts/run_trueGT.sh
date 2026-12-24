#!/usr/bin/env bash
# run_trueGT.sh
# Re-run all KFuji VMamba experiments using the original/true GT labels
# (KFuji_HiddenFruits) instead of the ellipse approximation (KFuji_HiddenFruits_Ellipse).
#
# True GT: 12.76% FG coverage (precise fruit masks)
# Ellipse GT: 31.59% FG coverage (~2.5× looser approximation)
#
# Physics pretrain checkpoints are reused as-is (PDE loss is self-supervised;
# no segmentation labels are used during pretraining).
#
# All experiments run one after the other on GPU_A.
#
# The release does not record how datasets/KFuji_HiddenFruits was built:
# tools/prepare_kfuji.py offers only box and ellipse masks.
#
# Results saved to logs/kfuji_*_trueGT/
# Master log: logs/console/trueGT_master.log
#
# Usage (from the code root, HiddenObjectv2/):
#   mkdir -p logs/console
#   bash scripts/run_trueGT.sh > logs/console/trueGT_master.log 2>&1
# Environment: PYTHON, GPU_A, GPU_B (only for the free-memory line), SKIP_PREFLIGHT.

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

echo "============================================================"
echo "  run_trueGT.sh — starting $(date)"
echo "  GPU $GPU_A free: $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU_A") MiB"
echo "  GPU $GPU_B free: $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU_B") MiB"
echo "============================================================"

# Inputs
require_path datasets/KFuji_HiddenFruits \
    "'True GT' variant. The release does not record how it was built: tools/prepare_kfuji.py offers only box and ellipse masks."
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

# ── All experiments sequential on GPU_A ──────────────────────────────────────
# Sequential avoids session-kill SIGKILL that terminated the parallel attempt.
# All experiments use --batch-size 2 to avoid VRAM OOM SIGKILL at 373×548
# (B=4 uses ~46 GiB which is too close to the 49 GiB limit; B=2 uses ~24 GiB).

export CUDA_VISIBLE_DEVICES="$GPU_A"

V5_RC=0; V6_RC=0; AA_RC=0; AK_RC=0

run_exp "v5 VMamba trueGT 373x548" "logs_kfuji_vmamba_v5_trueGT.txt" \
    "$PY" tools/train_synthetic.py \
        --data-dir datasets/KFuji_HiddenFruits \
        --backbone vmamba_tiny \
        --stage2-only logs/physics_pretrain_combined/physics_encoder.pth \
        --stage2-epochs 30 --batch-size 2 \
        --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
        --log-dir logs/kfuji_vmamba_v5_trueGT --val-every 5 \
    || V5_RC=$?

run_exp "v6 Temporal PCAF trueGT 373x548" "logs_kfuji_vmamba_v6_trueGT.txt" \
    "$PY" tools/train_synthetic.py \
        --data-dir datasets/KFuji_HiddenFruits \
        --backbone vmamba_tiny \
        --stage2-only logs/physics_pretrain_flir_combined/physics_encoder.pth \
        --stage2-epochs 30 --batch-size 2 \
        --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
        --temporal-pcaf \
        --log-dir logs/kfuji_vmamba_v6_trueGT --val-every 5 \
    || V6_RC=$?

run_exp "ablate-alpha trueGT 373x548" "logs_kfuji_ablate_alpha_trueGT.txt" \
    "$PY" tools/train_synthetic.py \
        --data-dir datasets/KFuji_HiddenFruits \
        --backbone vmamba_tiny \
        --stage2-only logs/physics_pretrain_flir_combined/physics_encoder.pth \
        --stage2-epochs 30 --batch-size 2 \
        --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
        --temporal-pcaf --ablate-alpha \
        --log-dir logs/kfuji_ablate_alpha_trueGT --val-every 5 \
    || AA_RC=$?

run_exp "ablate-k trueGT 373x548" "logs_kfuji_ablate_k_trueGT.txt" \
    "$PY" tools/train_synthetic.py \
        --data-dir datasets/KFuji_HiddenFruits \
        --backbone vmamba_tiny \
        --stage2-only logs/physics_pretrain_flir_combined/physics_encoder.pth \
        --stage2-epochs 30 --batch-size 2 \
        --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
        --temporal-pcaf --ablate-k \
        --log-dir logs/kfuji_ablate_k_trueGT --val-every 5 \
    || AK_RC=$?

# ── Summary ───────────────────────────────────────────────────────────────────
OVERALL_RC=$(( V5_RC | V6_RC | AA_RC | AK_RC ))

echo ""
echo "============================================================"
echo "  SUMMARY — $(date)"
echo "============================================================"
for d in kfuji_vmamba_v5_trueGT kfuji_vmamba_v6_trueGT \
          kfuji_ablate_alpha_trueGT kfuji_ablate_k_trueGT; do
    best="logs/$d/ckpt/best.pth"
    if [ -f "$best" ]; then
        echo "  ✓ $d"
    else
        echo "  ✗ $d  (missing: $best)"
    fi
done
echo ""
echo "  v5 rc=$V5_RC  v6 rc=$V6_RC  ablate-alpha rc=$AA_RC  ablate-k rc=$AK_RC"
echo "  Overall RC: $OVERALL_RC"
echo "============================================================"
exit $OVERALL_RC
