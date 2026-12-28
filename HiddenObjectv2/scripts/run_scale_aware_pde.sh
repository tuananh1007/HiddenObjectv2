#!/usr/bin/env bash
# Does --scale-aware-pde change the accuracy, and does it make alpha consistent across scales?
# Trains two configurations of scripts/run_all_full_res.sh, each in two variants:
#   default:     the physics loss takes a pixel size of 1 at every scale, as in the released
#                runs (the alpha and k output layers start with the present scale, see
#                --legacy-head-init of tools/train_synthetic.py)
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
# After the heat-pulse runs, tools/eval_physics_maps.py compares the alpha map of every
# finished run (ckpt/best.pth) with the simulated one, on the test images resized by 0.75, 1
# and 1.25. Its output goes to logs/<run>/physics_maps.txt and .json. This needs the Truth/
# folder that tools/generate_synthetic_data.py writes. Datasets of its earlier versions and
# folders made by tools/rescale_thermal_contrast.py have none; the comparison is then skipped
# with a message. KFuji has no true maps.
# One run is compared after the other. The first comparison also computes the loss optimum (see
# below) on one CPU thread: about 10 seconds per test image of 120x160 and 1 minute per image
# of 240x320 on an idle CPU. The optimum does not depend on the model, so the other runs take it
# from the physics_maps.json of the first one that succeeded (--references-from).
# With both datasets, the KFuji runs start after this comparison, so that a failing KFuji run
# cannot cost its output files (the script then stops before the summary). To keep the GPUs busy
# meanwhile, start "kfuji" in a second call once the heat-pulse training is done.
#
# The summary then has one row per variant and seed with the median of predicted / true alpha
# on the object side of the object borders, at the three scales and in both units:
#   source px    alpha per pixel of the stored image, the unit scaleaware is trained in
#   rescaled px  alpha per pixel of the resized image, the unit default is trained in
# and two rows without a network, the same for all runs:
#   loss optimum  the positive maps that minimise the physics loss of each image. Its smoothness
#                 term also acts across the borders, so this is neither 1 nor constant across
#                 scales.
#   fit           one alpha for all objects of an image and one for its background, from the
#                 heat equation alone, without smoothing
# Three questions, three comparisons:
#   ratio against 1             are the maps physically right?
#   ratio against loss optimum  has the encoder learned what its physics loss asks for? A target,
#                               not a bound: the optimum is computed per whole image, while one
#                               network is trained on crops at mixed scales and, in Stage 2, for
#                               the segmentation too.
#   fit                         what do the frames determine at all?
# A model that had learned its physics loss would follow the loss optimum of the unit it was
# trained in, scale by scale. The short runs tried, all with --legacy-head-init, do not. Compare
# the trend across scales only for a model that is close to the optimum at all three. A network
# that ignores the scale looks
# constant in source px, so compare the two variants with each other, over the seeds. The
# background is in physics_maps.txt.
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
MAPS=tools/eval_physics_maps.py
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

# physics_maps NAME DATA: compares the maps of the finished runs of NAME with DATA/Truth. The
# first comparison that succeeds computes the loss optimum, the later ones read it from there. A
# failure is reported and does not stop the script, which then exits with status 1. Without
# DATA/Truth it does nothing, and maps_summary says so.
MAPS_FAILED=0
physics_maps() {
    local name="$1" data="$2" variant seed run computed=""
    [ -d "$data/Truth" ] || return 0
    echo ""
    echo "=== $name, alpha and k maps against the truth ==="
    for variant in default scaleaware; do
        for seed in "${SEEDS[@]}"; do
            run="logs/${name}_pde_${variant}_seed${seed}"
            if ! grep -q "Training complete" "$run/train.log" 2>/dev/null; then
                echo "  $variant, seed $seed: not finished, left out"
                continue
            fi
            echo "  $variant, seed $seed: output in $run/physics_maps.txt"
            if ! CUDA_VISIBLE_DEVICES="$GPU_A" "$PY" $MAPS \
                    --ckpt "$run/ckpt/best.pth" --data-dir "$data" \
                    --scales 0.75 1 1.25 ${computed:+--references-from "$computed"} \
                    --out-json "$run/physics_maps.json" > "$run/physics_maps.txt" 2>&1; then
                echo "ERROR: $MAPS failed, see $run/physics_maps.txt" >&2
                MAPS_FAILED=1
            else
                computed="${computed:-$run/physics_maps.json}"
            fi
        done
    done
}

# maps_columns FILE WHAT: "source px | rescaled px" of WHAT (model, optimum or fit) for the
# objects, at the scales of the ALPHA lines in FILE; nothing if there are none. The fields of
# a line of tools/eval_physics_maps.py:
#   ALPHA scale S: objects model A source px B rescaled px, loss optimum C source px D rescaled px, fit E; ...
#   1     2     3  4       5     6 7      8  9 10       11  12   13      14 15    16 17 18     19  20  21
maps_columns() {
    LC_ALL=C awk -v what="$2" '
        BEGIN { i = what == "model" ? 6 : what == "optimum" ? 14 : 21; j = what == "fit" ? i : i + 3 }
        /^ALPHA / { gsub(/;/, ""); a = a " " $i; b = b " " $j }
        END { if (a != "") printf "%s | %s", substr(a, 2), substr(b, 2) }' "$1" 2>/dev/null || true
}

# maps_summary NAME DATA: the ALPHA lines of physics_maps, one row per run and the references
MAPS_SHOWN=0
maps_summary() {
    local name="$1" data="$2" variant seed file row unit first=""
    echo ""
    echo "$name, alpha near object borders (object side), median of value / true:"
    if [ ! -d "$data/Truth" ]; then
        echo "  Skipped: $data has no Truth/ folder, so there are no true maps to compare with."
        echo "  Only tools/generate_synthetic_data.py writes one; earlier versions of it did not."
        return 0
    fi
    echo "  Run            | source px at x0.75, x1, x1.25 | rescaled px at x0.75, x1, x1.25 | trained in"
    for variant in default scaleaware; do
        for seed in "${SEEDS[@]}"; do
            file="logs/${name}_pde_${variant}_seed${seed}/physics_maps.txt"
            row=$(maps_columns "$file" model)
            if [ -z "$row" ]; then
                echo "  $variant s$seed | none (no finished run, or the comparison failed)"
                continue
            fi
            unit=$(sed -n '/^ALPHA /{s/.*trained in: //p;q;}' "$file")
            echo "  $variant s$seed | $row | $unit"
            first="${first:-$file}"
        done
    done
    if [ -n "$first" ]; then
        echo "  loss optimum | $(maps_columns "$first" optimum) | -"
        echo "  fit | $(maps_columns "$first" fit) | -"
        MAPS_SHOWN=1
    fi
}

echo "========================================================"
echo "Scale-aware physics loss: $DATASET"
echo "$(date)"
echo "========================================================"

case "$DATASET" in
    heatpulse|all)
        train_pairs heatpulse "$HEATPULSE_ARGS"
        physics_maps heatpulse "$HEATPULSE_DATA" ;;
esac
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
case "$DATASET" in
    heatpulse|all)
        summary heatpulse
        maps_summary heatpulse "$HEATPULSE_DATA" ;;
esac
case "$DATASET" in kfuji|all)     summary kfuji ;; esac
echo ""
echo "  Three seeds give an indication, not a proof. Read a mean difference that is smaller"
echo "  than the larger of the two spreads as no measured effect."
if [ "$MAPS_SHOWN" -eq 1 ]; then
    echo ""
    echo "  How to read the alpha table (source px: per pixel of the stored image; rescaled px: per"
    echo "  pixel of the resized one; trained in: the unit of the run's physics loss):"
    echo "    against 1             are the maps physically right?"
    echo "    against loss optimum  has the encoder learned what its physics loss asks for? This row is"
    echo "                          the best positive map for that loss, which also smooths across the"
    echo "                          borders. A target, not a bound: it is computed per whole image,"
    echo "                          while one network is trained on crops at mixed scales and, in"
    echo "                          Stage 2, for the segmentation too."
    echo "    fit                   what the frames determine at all, from the heat equation alone"
    echo "  A model that had learned its physics loss would follow the loss optimum in the unit it was"
    echo "  trained in, scale by scale; the short runs tried, all with --legacy-head-init, do not."
    echo "  Compare the trend only for a run that is close to it at all three scales. A network that"
    echo "  ignores the scale is constant in"
    echo "  source px, so the option shows an effect only if the two variants differ by more than"
    echo "  their seeds do."
    echo "  Background, k and more: logs/<run>/physics_maps.txt"
fi
echo "========================================================"
if [ "$MAPS_FAILED" -ne 0 ]; then
    echo "ERROR: the comparison with the true maps failed for at least one run, see above." >&2
    exit 1
fi
