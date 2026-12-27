#!/usr/bin/env bash
# Does --scale-aware-pde change the accuracy?
# Trains two configurations of scripts/run_all_full_res.sh, each in two variants:
#   default:     the physics loss takes a pixel size of 1 at every scale (the released runs)
#   scaleaware:  the same command with --scale-aware-pde
# Seeds: 42, 43, 44 for both variants, so that the difference between the variants can be
# set against the spread between seeds. The two runs of a seed start from the same weights
# and see the same batches.
#
#   heatpulse  "compare heat-pulse": stub backbone, 120x160, Stage 1 and Stage 2 in the
#              trainer, so the option acts in both stages. The thermal frames are simulated
#              heat conduction, which is what the physics loss models.
#   kfuji      "v5": VMamba-Tiny, 373x548, Stage 2 from the LLVIP + KFuji physics checkpoint.
#              The option acts in Stage 2 only: the Stage 1 checkpoint comes from
#              tools/pretrain_physics_unlabeled.py, which has no such option (it does not
#              rescale its images). The log of each scaleaware run therefore holds one
#              WARNING line saying that the checkpoint was trained without it.
#              The KFuji thermal frames are simulated from the label mask and do not follow
#              the heat equation (see tools/prepare_kfuji.py), so this part shows whether
#              the option costs accuracy on the paper's main dataset, not whether the
#              fitted alpha is more correct.
#
# Runs per dataset: default (GPU_A) + scaleaware (GPU_B) in parallel for seed 42, then 43,
# then 44. With GPU_B equal to GPU_A the runs go one after the other.
#
# The summary gives the final test score if the dataset has a val.txt
# (tools/generate_synthetic_data.py --n-val, tools/prepare_kfuji.py --val-split). Without
# one, the test split selects the checkpoint and the scores are biased upwards, for both
# variants alike.
#
# Usage (from the code root, HiddenObjectv2/):
#   bash scripts/run_scale_aware_pde.sh              # both datasets
#   bash scripts/run_scale_aware_pde.sh heatpulse    # heat-pulse only
#   bash scripts/run_scale_aware_pde.sh kfuji        # KFuji only
#   Environment variables: PYTHON, GPU_A, GPU_B, SKIP_PREFLIGHT (see scripts/_common.sh).

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

DATASET="${1:-all}"
case "$DATASET" in
    heatpulse|kfuji|all) ;;
    *) echo "ERROR: unknown dataset '$DATASET' (heatpulse, kfuji or all)" >&2; exit 2 ;;
esac

TRAIN=tools/train_synthetic.py
SEEDS=(42 43 44)

HEATPULSE_DATA=datasets/HiddenFruits_HeatPulse
HEATPULSE_ARGS="--data-dir $HEATPULSE_DATA
    --backbone stub
    --stage1-epochs 20 --stage2-epochs 30
    --batch-size 8
    --img-h 120 --img-w 160
    --num-workers 4
    --val-every 5"

KFUJI_DATA=datasets/KFuji_HiddenFruits_Ellipse
KFUJI_PRETRAIN=logs/physics_pretrain_combined/physics_encoder.pth
KFUJI_ARGS="--data-dir $KFUJI_DATA
    --backbone vmamba_tiny
    --stage2-only $KFUJI_PRETRAIN
    --stage2-epochs 30
    --batch-size 4
    --img-h 373 --img-w 548
    --lr 6e-5
    --num-workers 4
    --val-every 5"

case "$DATASET" in
    heatpulse|all) require_path "$HEATPULSE_DATA" \
        "Build it with: python tools/generate_synthetic_data.py --out-dir $HEATPULSE_DATA --mode heat_pulse" ;;
esac
case "$DATASET" in
    kfuji|all)
        require_path "$KFUJI_DATA" \
            "Build it with: python tools/prepare_kfuji.py --kfuji-dir '<KFuji>/preprocessed data' --out-dir $KFUJI_DATA --mask-type ellipse"
        require_path "$KFUJI_PRETRAIN" "$HINT_PRETRAIN_COMBINED"
        require_path "$VMAMBA_WEIGHTS" "$HINT_VMAMBA_WEIGHTS" ;;
esac
preflight_done

# train_pairs NAME ARGS: both variants of every seed, into logs/NAME_pde_<variant>_seed<seed>
train_pairs() {
    local name="$1" args="$2" seed
    for seed in "${SEEDS[@]}"; do
        echo ""
        echo "=== $name, seed $seed ==="

        echo "  default: pixel size 1  (GPU $GPU_A)"
        rm -rf "logs/${name}_pde_default_seed${seed}"
        run_bg "$GPU_A" "logs/console/${name}_pde_default_s${seed}.log" "$PY" $TRAIN \
            $args \
            --seed "$seed" \
            --log-dir "logs/${name}_pde_default_seed${seed}"

        echo "  scaleaware: --scale-aware-pde  (GPU $GPU_B)"
        rm -rf "logs/${name}_pde_scaleaware_seed${seed}"
        run_bg "$GPU_B" "logs/console/${name}_pde_scaleaware_s${seed}.log" "$PY" $TRAIN \
            $args \
            --scale-aware-pde \
            --seed "$seed" \
            --log-dir "logs/${name}_pde_scaleaware_seed${seed}"

        wait_bg
        echo "  $name, seed $seed done."
    done
}

# summary NAME: table of the scores of both variants and of their differences per seed
summary() {
    local name="$1" variant seed log score kind row kinds mean spread
    local -A finished=()      # "variant:seed" -> score, for the runs that finished
    local -A kind_of=()       # variant -> the kind of its scores, "" if none or of both kinds
    echo ""
    echo "$name, mIoU:"
    echo "  Variant     | s42    | s43    | s44    | mean | spread"
    for variant in default scaleaware; do
        row=""
        kinds=""              # kinds of the finished runs, each named once
        local scores=()
        for seed in "${SEEDS[@]}"; do
            log="logs/${name}_pde_${variant}_seed${seed}/train.log"
            read -r score kind <<< "$(read_score "$log")"
            if [ "$score" = "?" ]; then
                row="$row ? (no score) |"
            elif grep -q "Training complete" "$log"; then
                row="$row $score ($kind) |"
                finished["$variant:$seed"]="$score"
                scores+=("$score")
                case " $kinds " in *" $kind "*) ;; *) kinds="${kinds:+$kinds }$kind" ;; esac
            else
                row="$row $score ($kind, unfinished) |"
            fi
        done
        case "$kinds" in
            "")
                kind_of[$variant]=""
                row="$row none (no finished run) | -" ;;
            *" "*)
                kind_of[$variant]=""
                row="$row none (scores of both kinds) | -" ;;
            *)
                kind_of[$variant]="$kinds"
                read -r mean spread <<< "$(printf '%s\n' "${scores[@]}" | LC_ALL=C awk '
                    NR == 1 { lo = $1; hi = $1 }
                    { s += $1; if ($1 < lo) lo = $1; if ($1 > hi) hi = $1 }
                    END { printf "%.4f %s", s / NR, (NR > 1 ? sprintf("%.4f", hi - lo) : "-") }')"
                row="$row $mean ($kinds, n=${#scores[@]}) | $spread" ;;
        esac
        echo "  $variant |$row"
    done

    # Differences, over the seeds that finished in both variants
    if [ -z "${kind_of[default]}" ] || [ -z "${kind_of[scaleaware]}" ]; then
        echo "  No difference: one of the variants has no mean."
        return 0
    fi
    if [ "${kind_of[default]}" != "${kind_of[scaleaware]}" ]; then
        echo "  No difference: the two variants have different kinds of score."
        return 0
    fi
    row=""
    local diffs=() diff
    for seed in "${SEEDS[@]}"; do
        if [ -n "${finished[default:$seed]:-}" ] && [ -n "${finished[scaleaware:$seed]:-}" ]; then
            diff=$(LC_ALL=C awk -v a="${finished[scaleaware:$seed]}" -v b="${finished[default:$seed]}" \
                       'BEGIN { printf "%+.4f", a - b }')
            diffs+=("$diff")
            row="$row $diff |"
        else
            row="$row - |"
        fi
    done
    if [ "${#diffs[@]}" -eq 0 ]; then
        echo "  No difference: no seed finished in both variants."
        return 0
    fi
    mean=$(printf '%s\n' "${diffs[@]}" | LC_ALL=C awk '{ s += $1 } END { printf "%+.4f", s / NR }')
    echo "  scaleaware - default |$row $mean (${kind_of[default]}, n=${#diffs[@]} seeds in both) | -"
}

echo "========================================================"
echo "Scale-aware physics loss: $DATASET"
echo "$(date)"
echo "========================================================"

case "$DATASET" in heatpulse|all) train_pairs heatpulse "$HEATPULSE_ARGS" ;; esac
case "$DATASET" in kfuji|all)     train_pairs kfuji "$KFUJI_ARGS" ;; esac

echo ""
echo "========================================================"
echo "Scale-aware physics loss: complete.  $(date)"
echo ""
echo "Summary:"
echo "  test:      final test score (run with a validation split)"
echo "  selection: best score on the split that selected the checkpoint"
echo "  mean:      over the seeds that finished; none if their scores are of both kinds"
echo "  spread:    highest minus lowest score of those seeds"
echo "  The last row is scaleaware minus default for each seed, and the mean of these."
case "$DATASET" in heatpulse|all) summary heatpulse ;; esac
case "$DATASET" in kfuji|all)     summary kfuji ;; esac
echo ""
echo "  Three seeds give an indication, not a proof. Read a mean difference that is smaller"
echo "  than the larger of the two spreads as no measured effect."
echo "========================================================"
