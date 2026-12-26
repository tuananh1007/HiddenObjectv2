#!/usr/bin/env bash
# Phase 3: Pretraining ablation on HiddenFruits_Real
# Compares:
#   C1: No pretraining (random PhysicsEncoder init)
#   C2: FLIR ADAS v2 pretrain  (generic real-world LWIR)
#   C3: CitrusFarm pretrain    (domain-matched citrus LWIR); trained for seeds 42/43/44
#       by scripts/run_phase0_real_seeds.sh, not here
# Seeds: 42, 43, 44 for C1 and C2 (3 seeds each for mean±std).
# Runs: C1-s42 (GPU_A) + C2-s42 (GPU_B) in parallel, then s43, then s44.
# With GPU_B equal to GPU_A the runs go one after the other.
#
# Usage (from the code root, HiddenObjectv2/):
#   bash scripts/run_phase3_pretrain_ablation.sh
#   Environment variables: PYTHON, GPU_A, GPU_B, SKIP_PREFLIGHT (see scripts/_common.sh).

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

TRAIN=tools/train_synthetic.py
DATA=datasets/HiddenFruits_Real
FLIR_PRETRAIN=logs/physics_pretrain_flir_combined/physics_encoder.pth

BASE_ARGS="--backbone vmamba_tiny
    --stage2-epochs 30
    --batch-size 2
    --num-frames 8
    --img-h 480 --img-w 360
    --lr 6e-5
    --num-workers 4
    --val-every 5
    --ckpt-every 10
    --data-dir $DATA"

require_path "$DATA" "$HINT_DATASET"
require_path "$FLIR_PRETRAIN" "$HINT_PRETRAIN_FLIR_COMBINED"
require_path "$VMAMBA_WEIGHTS" "$HINT_VMAMBA_WEIGHTS"
preflight_done

echo "========================================================"
echo "Phase 3: Pretraining Ablation on HiddenFruits_Real"
echo "$(date)"
echo "========================================================"

for SEED in 42 43 44; do
    echo ""
    echo "=== Seed $SEED ==="

    # C1: No pretrain (random init — omit --stage2-only)
    echo "  C1: No pretrain, seed $SEED  (GPU $GPU_A)"
    rm -rf "logs/hiddenfruit_real_nopretrain_seed${SEED}"
    run_bg "$GPU_A" "logs/console/hiddenfruit_nopretrain_s${SEED}.log" "$PY" $TRAIN \
        $BASE_ARGS \
        --seed $SEED \
        --log-dir "logs/hiddenfruit_real_nopretrain_seed${SEED}"

    # C2: FLIR ADAS pretrain
    echo "  C2: FLIR pretrain, seed $SEED  (GPU $GPU_B)"
    rm -rf "logs/hiddenfruit_real_flirpretrain_seed${SEED}"
    run_bg "$GPU_B" "logs/console/hiddenfruit_flirpretrain_s${SEED}.log" "$PY" $TRAIN \
        $BASE_ARGS \
        --stage2-only $FLIR_PRETRAIN \
        --seed $SEED \
        --log-dir "logs/hiddenfruit_real_flirpretrain_seed${SEED}"

    wait_bg
    echo "  Seed $SEED done."
done

echo ""
echo "========================================================"
echo "Phase 3 complete.  $(date)"
echo ""
echo "mIoU summary:"
echo "  test:      final test score (run with a validation split)"
echo "  selection: best score on the split that selected the checkpoint"
echo "  mean:      over the seeds that finished; none if their scores are of both kinds"
echo "  Pretrain      | s42    | s43    | s44    | mean"
for VARIANT in nopretrain flirpretrain; do
    MIOU_LIST=""
    FINISHED=()       # scores of the seeds that finished
    KINDS=""          # their kinds, each named once
    for SEED in 42 43 44; do
        LOG="logs/hiddenfruit_real_${VARIANT}_seed${SEED}/train.log"
        read -r SCORE KIND <<< "$(read_score "$LOG")"
        if [ "$SCORE" = "?" ]; then
            MIOU_LIST="$MIOU_LIST ? (no score) |"
        elif grep -q "Training complete" "$LOG"; then
            MIOU_LIST="$MIOU_LIST $SCORE ($KIND) |"
            FINISHED+=("$SCORE")
            case " $KINDS " in *" $KIND "*) ;; *) KINDS="${KINDS:+$KINDS }$KIND" ;; esac
        else
            MIOU_LIST="$MIOU_LIST $SCORE ($KIND, unfinished) |"
        fi
    done
    case "$KINDS" in
        "")   MEAN="none (no finished run)" ;;
        *" "*) MEAN="none (scores of both kinds)" ;;
        *)    MEAN="$(printf '%s\n' "${FINISHED[@]}" \
                      | LC_ALL=C awk '{ s += $1 } END { printf "%.4f", s / NR }') ($KINDS, n=${#FINISHED[@]})" ;;
    esac
    echo "  $VARIANT |$MIOU_LIST $MEAN"
done
echo "  citrusfarm    | (see hiddenfruit_real_seed42/43/44)"
echo "========================================================"
