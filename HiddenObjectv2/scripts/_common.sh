#!/usr/bin/env bash
# Shared setup for every scripts/run_*.sh. Source it, do not run it:
#
#   source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
#
# It does three things:
#   1. Moves to the code root (the folder that holds tools/, train.py, datasets/ and logs/),
#      so the relative paths in the scripts resolve wherever the script is called from.
#   2. Picks the interpreter and the GPUs from the environment:
#        PYTHON   interpreter to use            (default: `python` of the active environment;
#                                                run `conda activate hiddenobjectv2` first)
#        GPU_A    first GPU index               (default: 0)
#        GPU_B    second GPU index, for scripts that run two jobs at once (default: 1).
#                 Set GPU_B equal to GPU_A on a single-GPU machine: the two jobs then run
#                 one after the other.
#   3. Provides helpers:
#        require_path PATH [HINT]   record a missing input file or folder
#        preflight_done             stop with the list of missing inputs
#                                   (SKIP_PREFLIGHT=1 turns this into a warning)
#        run_bg GPU LOG CMD...      run CMD on GPU with its output in LOG
#        wait_bg                    wait for the jobs started with run_bg; names the log of
#                                   each job that failed and returns 1 if any did
#        read_score LOG             print the score of a train.log of tools/train_synthetic.py
#                                   and its kind: "0.6123 test" is the final test score of a
#                                   run with a validation split, "0.6123 selection" the best
#                                   score on the split that selected the checkpoint. "? -" if
#                                   the log is missing or holds no score
#        score_label KIND           the words for a kind printed by read_score

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPTS_DIR/.." && pwd)"
cd "$PROJECT_DIR" || { echo "ERROR: cannot enter $PROJECT_DIR" >&2; exit 1; }

PY="${PYTHON:-python}"
GPU_A="${GPU_A:-0}"
GPU_B="${GPU_B:-1}"

# Hints shown when a common input is missing.
HINT_DATASET="See 'Dataset Preparation' in the top-level README."
HINT_PRETRAIN_FLIR_COMBINED="Stage 1 physics checkpoint. Build it with: bash tools/pretrain_physics_flir_combined.sh"
HINT_PRETRAIN_COMBINED="Stage 1 physics checkpoint (LLVIP + KFuji). See 'Experiment scripts' in HiddenObjectv2/README.md."
HINT_PRETRAIN_CITRUSFARM="Stage 1 physics checkpoint (CitrusFarm). See 'Experiment scripts' in HiddenObjectv2/README.md."
VMAMBA_WEIGHTS="pretrained/vmamba/vssmtiny_dp01_ckpt_epoch_292.pth"
HINT_VMAMBA_WEIGHTS="ImageNet VMamba-Tiny weights. Without this file the backbone is randomly initialised. See Step 5 of the top-level README."

_PREFLIGHT_MISSING=0

require_path() {
    local path="$1" hint="${2:-}"
    if [ ! -e "$path" ]; then
        echo "MISSING: $path" >&2
        if [ -n "$hint" ]; then
            echo "         $hint" >&2
        fi
        _PREFLIGHT_MISSING=$((_PREFLIGHT_MISSING + 1))
    fi
    return 0
}

preflight_done() {
    if [ "$_PREFLIGHT_MISSING" -eq 0 ]; then
        return 0
    fi
    if [ "${SKIP_PREFLIGHT:-0}" = "1" ]; then
        echo "WARNING: $_PREFLIGHT_MISSING input(s) missing; continuing because SKIP_PREFLIGHT=1." >&2
        _PREFLIGHT_MISSING=0
        return 0
    fi
    echo "ERROR: $_PREFLIGHT_MISSING input(s) missing, listed above (paths are relative to $PROJECT_DIR)." >&2
    echo "       Set SKIP_PREFLIGHT=1 to run anyway." >&2
    exit 1
}

_BG_PIDS=()
_BG_LOGS=()
_BG_FAILED=0

run_bg() {
    local gpu="$1" log="$2"
    shift 2
    mkdir -p "$(dirname "$log")"
    if [ "$GPU_A" = "$GPU_B" ]; then
        echo "  running on GPU $gpu, output in $log"
        local rc=0
        CUDA_VISIBLE_DEVICES="$gpu" "$@" > "$log" 2>&1 || rc=$?
        if [ "$rc" -ne 0 ]; then
            echo "ERROR: job failed (exit $rc), see $log" >&2
            _BG_FAILED=1
        fi
    else
        CUDA_VISIBLE_DEVICES="$gpu" "$@" > "$log" 2>&1 &
        _BG_PIDS+=("$!")
        _BG_LOGS+=("$log")
        echo "  started PID $! on GPU $gpu, output in $log"
    fi
    return 0
}

wait_bg() {
    local rc=0 job_rc i
    for i in "${!_BG_PIDS[@]}"; do
        job_rc=0
        wait "${_BG_PIDS[$i]}" || job_rc=$?
        if [ "$job_rc" -ne 0 ]; then
            echo "ERROR: job failed (exit $job_rc), see ${_BG_LOGS[$i]}" >&2
            rc=1
        fi
    done
    _BG_PIDS=()
    _BG_LOGS=()
    if [ "$_BG_FAILED" -ne 0 ]; then
        rc=1
    fi
    _BG_FAILED=0
    return "$rc"
}

read_score() {
    local log="$1" score
    # The line "Test mIoU = ..." just before the summary has "=" and does not match
    score=$(grep -oP '^\s*Test mIoU:\s+\K[0-9.]+' "$log" 2>/dev/null | tail -1) || score=""
    if [ -n "$score" ]; then
        echo "$score test"
        return 0
    fi
    score=$(grep "New best mIoU" "$log" 2>/dev/null | tail -1 | grep -oP 'mIoU=\K[0-9.]+') || score=""
    if [ -n "$score" ]; then
        echo "$score selection"
    else
        echo "? -"
    fi
}

score_label() {
    case "$1" in
        test)      echo "  (test score)" ;;
        selection) echo "  (best score on the split that selected the checkpoint)" ;;
        *)         echo "  (no score in the log)" ;;
    esac
}
