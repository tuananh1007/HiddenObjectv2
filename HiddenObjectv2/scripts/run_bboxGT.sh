#!/usr/bin/env bash
# run_bboxGT.sh
# Run all KFuji VMamba experiments using bounding-box GT labels
# (KFuji_HiddenFruits_BBox) — third annotation-quality variant alongside
# ellipse GT (KFuji_HiddenFruits_Ellipse) and true seg-mask GT (KFuji_HiddenFruits).
#
# BBox GT: 12.76% FG coverage (filled rectangles from Pascal VOC XMLs)
# True GT: 12.76% FG coverage (precise fruit silhouettes)
# Ellipse GT: 31.59% FG coverage (~2.5× looser approximation)
#
# Note: bbox and true GT have the same mean FG coverage, but different shapes
# (squares vs precise fruit silhouettes).
#
# All experiments use --batch-size 2 (B=4 at 373×548 causes VRAM OOM SIGKILL).
# Physics pretrain checkpoints reused as-is (PDE loss is self-supervised).
#
# All experiments sequential on GPU 0.
# Results saved to logs/kfuji_*_bboxGT/
# Master log: logs_bboxGT_master.txt
#
# Usage (from Code/HiddenObjectv2/):
#   tmux new-session -d -s bboxGT "bash run_bboxGT.sh >> logs_bboxGT_master.txt 2>&1"

OURS_V2_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$OURS_V2_DIR"

echo "============================================================"
echo "  run_bboxGT.sh — starting $(date)"
echo "  GPU 0 free: $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0) MiB"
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

export CUDA_VISIBLE_DEVICES=0

V5_RC=0; V6_RC=0; AA_RC=0; AK_RC=0

run_exp "v5 VMamba bboxGT 373x548" "logs_kfuji_vmamba_v5_bboxGT.txt" \
    python tools/train_synthetic.py \
        --data-dir datasets/KFuji_HiddenFruits_BBox \
        --backbone vmamba_tiny \
        --stage2-only logs/physics_pretrain_combined/physics_encoder.pth \
        --stage2-epochs 30 --batch-size 2 \
        --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
        --log-dir logs/kfuji_vmamba_v5_bboxGT --val-every 5 \
    || V5_RC=$?

run_exp "v6 Temporal PCAF bboxGT 373x548" "logs_kfuji_vmamba_v6_bboxGT.txt" \
    python tools/train_synthetic.py \
        --data-dir datasets/KFuji_HiddenFruits_BBox \
        --backbone vmamba_tiny \
        --stage2-only logs/physics_pretrain_flir_combined/physics_encoder.pth \
        --stage2-epochs 30 --batch-size 2 \
        --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
        --temporal-pcaf \
        --log-dir logs/kfuji_vmamba_v6_bboxGT --val-every 5 \
    || V6_RC=$?

run_exp "ablate-alpha bboxGT 373x548" "logs_kfuji_ablate_alpha_bboxGT.txt" \
    python tools/train_synthetic.py \
        --data-dir datasets/KFuji_HiddenFruits_BBox \
        --backbone vmamba_tiny \
        --stage2-only logs/physics_pretrain_flir_combined/physics_encoder.pth \
        --stage2-epochs 30 --batch-size 2 \
        --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
        --temporal-pcaf --ablate-alpha \
        --log-dir logs/kfuji_ablate_alpha_bboxGT --val-every 5 \
    || AA_RC=$?

run_exp "ablate-k bboxGT 373x548" "logs_kfuji_ablate_k_bboxGT.txt" \
    python tools/train_synthetic.py \
        --data-dir datasets/KFuji_HiddenFruits_BBox \
        --backbone vmamba_tiny \
        --stage2-only logs/physics_pretrain_flir_combined/physics_encoder.pth \
        --stage2-epochs 30 --batch-size 2 \
        --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
        --temporal-pcaf --ablate-k \
        --log-dir logs/kfuji_ablate_k_bboxGT --val-every 5 \
    || AK_RC=$?

# ── Summary ───────────────────────────────────────────────────────────────────
OVERALL_RC=$(( V5_RC | V6_RC | AA_RC | AK_RC ))

echo ""
echo "============================================================"
echo "  SUMMARY — $(date)"
echo "============================================================"
for d in kfuji_vmamba_v5_bboxGT kfuji_vmamba_v6_bboxGT \
          kfuji_ablate_alpha_bboxGT kfuji_ablate_k_bboxGT; do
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
