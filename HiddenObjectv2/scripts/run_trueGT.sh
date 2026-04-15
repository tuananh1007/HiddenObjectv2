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
# Parallelism:
#   Round 1 (parallel): v5 on GPU 0,  v6 on GPU 1
#   Round 2 (parallel): ablate-α on GPU 0,  ablate-k on GPU 1
#
# Results saved to logs/kfuji_*_trueGT/
# Master log: logs_trueGT_master.txt
#
# Usage (from Code/HiddenObjectv2/):
#   bash run_trueGT.sh

OURS_V2_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$OURS_V2_DIR"

echo "============================================================"
echo "  run_trueGT.sh — starting $(date)"
echo "  GPU 0 free: $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0) MiB"
echo "  GPU 1 free: $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1) MiB"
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

# ── All experiments sequential on GPU 0 ──────────────────────────────────────
# Sequential avoids session-kill SIGKILL that terminated the parallel attempt.
# GPU 0 is used exclusively; GPU 1 left free.
# All experiments use --batch-size 2 to avoid VRAM OOM SIGKILL at 373×548
# (B=4 uses ~46 GiB which is too close to the 49 GiB limit; B=2 uses ~24 GiB).

export CUDA_VISIBLE_DEVICES=0

V5_RC=0; V6_RC=0; AA_RC=0; AK_RC=0

run_exp "v5 VMamba trueGT 373x548" "logs_kfuji_vmamba_v5_trueGT.txt" \
    python tools/train_synthetic.py \
        --data-dir datasets/KFuji_HiddenFruits \
        --backbone vmamba_tiny \
        --stage2-only logs/physics_pretrain_combined/physics_encoder.pth \
        --stage2-epochs 30 --batch-size 2 \
        --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
        --log-dir logs/kfuji_vmamba_v5_trueGT --val-every 5 \
    || V5_RC=$?

run_exp "v6 Temporal PCAF trueGT 373x548" "logs_kfuji_vmamba_v6_trueGT.txt" \
    python tools/train_synthetic.py \
        --data-dir datasets/KFuji_HiddenFruits \
        --backbone vmamba_tiny \
        --stage2-only logs/physics_pretrain_flir_combined/physics_encoder.pth \
        --stage2-epochs 30 --batch-size 2 \
        --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
        --temporal-pcaf \
        --log-dir logs/kfuji_vmamba_v6_trueGT --val-every 5 \
    || V6_RC=$?

run_exp "ablate-alpha trueGT 373x548" "logs_kfuji_ablate_alpha_trueGT.txt" \
    python tools/train_synthetic.py \
        --data-dir datasets/KFuji_HiddenFruits \
        --backbone vmamba_tiny \
        --stage2-only logs/physics_pretrain_flir_combined/physics_encoder.pth \
        --stage2-epochs 30 --batch-size 2 \
        --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
        --temporal-pcaf --ablate-alpha \
        --log-dir logs/kfuji_ablate_alpha_trueGT --val-every 5 \
    || AA_RC=$?

run_exp "ablate-k trueGT 373x548" "logs_kfuji_ablate_k_trueGT.txt" \
    python tools/train_synthetic.py \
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
