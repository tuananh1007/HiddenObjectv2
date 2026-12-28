#!/usr/bin/env bash
# =============================================================================
#  pretrain_physics_flir_combined.sh
#
#  Stage 1 physics pretraining on the FULL three-corpus dataset:
#    LLVIP  (12,025 train IR frames  — urban surveillance)
#    FLIR ADAS v2 (8,862 train thermal frames — outdoor automotive)
#    KFuji  (619  labeled images repurposed as unlabeled — orchard)
#    ──────────────────────────────────────────────────────────────
#    Total   ≈ 21,506 samples
#
#  LLVIP and FLIR are used as STILL IMAGES: each frame is repeated for every time step,
#  so dT/dt is zero and the physics loss is lowest at alpha = k = 0. On about 97% of this
#  corpus the encoder is therefore taught to output zero, not material properties. The
#  script keeps the documented pipeline runnable by passing --allow-static-images.
#
#  Prerequisites:
#    1. LLVIP already present at datasets/LLVIP/  (see download_datasets.sh)
#    2. FLIR ADAS v2 manually downloaded and extracted to datasets/FLIR_ADAS_v2/
#       (Get it from https://adas-dataset-v2.flirconservator.com/,
#        download FLIR_ADAS_v2.zip ~5.2 GB, extract to datasets/FLIR_ADAS_v2/)
#    3. KFuji present at datasets/KFuji_HiddenFruits_Ellipse/
#
#  Usage (from the code root, HiddenObjectv2/, with the hiddenobjectv2 environment active):
#    bash tools/pretrain_physics_flir_combined.sh [--epochs N] [--batch-size B] [--lr LR]
#                                                 [--legacy-head-init]
#  --legacy-head-init is passed on to the pretraining: the alpha and k output layers of
#  the physics encoder then start with the scale of earlier versions.
#  PYTHON sets the interpreter (default: `python` of the active environment).
#
#  The checkpoint is saved to:
#    logs/physics_pretrain_flir_combined/physics_encoder.pth
#
#  With --stage2 the script runs the pretraining above (again, if it was already done,
#  overwriting the checkpoint) and then fine-tunes the CNN stub on KFuji:
#    bash tools/pretrain_physics_flir_combined.sh --stage2
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
PY="${PYTHON:-python}"

# Defaults
EPOCHS=15
BATCH=2
LR=6e-4
CROP_H=256
CROP_W=256
DO_STAGE2=0
HEAD_INIT=()

while [[ $# -gt 0 ]]; do
    case $1 in
        --epochs)     EPOCHS="$2";     shift 2 ;;
        --batch-size) BATCH="$2";      shift 2 ;;
        --lr)         LR="$2";         shift 2 ;;
        --stage2)     DO_STAGE2=1;     shift ;;
        --legacy-head-init) HEAD_INIT=(--legacy-head-init); shift ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

# Paths
LLVIP_DIR="$ROOT/datasets/LLVIP"
FLIR_DIR="$ROOT/datasets/FLIR_ADAS_v2"
KFUJI_DIR="$ROOT/datasets/KFuji_HiddenFruits_Ellipse"
OUT_CKPT="$ROOT/logs/physics_pretrain_flir_combined/physics_encoder.pth"

# ── Preflight checks ──────────────────────────────────────────────────────────
echo "============================================================"
echo "  FLIR + LLVIP + KFuji Combined Physics Pretraining"
echo "  $(date)"
echo "============================================================"
echo ""

MISSING=0

if [[ ! -d "$LLVIP_DIR/infrared/train" ]]; then
    echo "  ERROR: LLVIP not found at $LLVIP_DIR"
    echo "         Run:  bash tools/download_datasets.sh --out-dir datasets/ --llvip"
    MISSING=1
fi

if [[ ! -d "$FLIR_DIR" ]]; then
    echo ""
    echo "  ERROR: FLIR ADAS v2 not found at $FLIR_DIR"
    echo ""
    echo "  Download instructions:"
    echo "    1. Go to: https://adas-dataset-v2.flirconservator.com/"
    echo "    2. Follow the steps on that page to get access"
    echo "    3. Download FLIR_ADAS_v2.zip (~5.2 GB)"
    echo "    4. Extract:  unzip FLIR_ADAS_v2.zip -d $ROOT/datasets/"
    echo "    5. Verify:   ls $FLIR_DIR/images_thermal_train/data/ | wc -l"
    echo "       Expected: 8862 images"
    echo ""
    MISSING=1
else
    # Count FLIR frames
    FLIR_TRAIN="$FLIR_DIR/images_thermal_train/data"
    if [[ -d "$FLIR_TRAIN" ]]; then
        N_FLIR=$(find "$FLIR_TRAIN" -name "*.jpeg" -o -name "*.jpg" | wc -l)
        echo "  FLIR ADAS v2 train frames: $N_FLIR"
    else
        echo "  WARNING: Expected $FLIR_TRAIN/ not found."
        echo "           Check that FLIR_ADAS_v2.zip extracted correctly."
        MISSING=1
    fi
fi

if [[ ! -d "$KFUJI_DIR/Thermal" ]]; then
    echo "  ERROR: KFuji dataset not found at $KFUJI_DIR"
    MISSING=1
fi

if [[ $MISSING -ne 0 ]]; then
    echo ""
    echo "  ── Cannot proceed: missing datasets. Resolve the above errors first. ──"
    exit 1
fi

# Count other datasets
N_LLVIP=$(find "$LLVIP_DIR/infrared/train" -name "*.jpg" | wc -l)
N_KFUJI=$(find "$KFUJI_DIR/Thermal" -name "*.npy" | wc -l)
N_TOTAL=$((N_LLVIP + N_FLIR + N_KFUJI))

echo "  LLVIP train IR frames:     $N_LLVIP"
echo "  KFuji thermal sequences:   $N_KFUJI"
echo "  ─────────────────────────────────"
echo "  Total pretraining samples: $N_TOTAL"
echo ""
echo "  Output checkpoint: $OUT_CKPT"
echo "  Epochs: $EPOCHS   Batch: $BATCH   LR: $LR"
echo "  Crop: ${CROP_H}×${CROP_W}"
echo ""

# ── Stage 1: Physics pretraining ─────────────────────────────────────────────
mkdir -p "$(dirname "$OUT_CKPT")"

echo "============================================================"
echo "  Stage 1: Physics Pretraining"
echo "============================================================"
echo "  NOTE: LLVIP and FLIR are still images. The physics loss is degenerate on them"
echo "        (lowest at alpha = k = 0); --allow-static-images accepts that knowingly."

# --allow-static-images: LLVIP and FLIR are still images, on which the physics objective
# is degenerate (see the header).
"$PY" "$ROOT/tools/pretrain_physics_unlabeled.py" \
    --data-dir        "$FLIR_DIR" \
    --dataset-format  flir \
    --split           train \
    --allow-static-images \
    --extra-dirs      "$LLVIP_DIR/infrared/train,$KFUJI_DIR" \
    --epochs          "$EPOCHS" \
    --batch-size      "$BATCH" \
    --lr              "$LR" \
    --crop-h          "$CROP_H" \
    --crop-w          "$CROP_W" \
    --num-workers     4 \
    --out-ckpt        "$OUT_CKPT" \
    ${HEAD_INIT[@]+"${HEAD_INIT[@]}"}

echo ""
echo "  Checkpoint saved: $OUT_CKPT"

# ── (Optional) Stage 2: Fine-tune CNN Stub on KFuji ─────────────────────────
if [[ $DO_STAGE2 -eq 1 ]]; then
    echo ""
    echo "============================================================"
    echo "  Stage 2: CNN Stub Fine-tuning from FLIR+LLVIP+KFuji ckpt"
    echo "============================================================"

    "$PY" "$ROOT/tools/train_synthetic.py" \
        --data-dir       "$KFUJI_DIR" \
        --backbone       stub \
        --stage2-only    "$OUT_CKPT" \
        --img-h          373  --img-w 548 \
        --stage2-epochs  30 \
        --batch-size     1 \
        --lr             6e-5 \
        --tta --tta-scales 0.9,1.0,1.1 \
        --log-dir        "$ROOT/logs/kfuji_cnn_flir_combined"

    echo ""
    echo "  Fine-tuning complete."
    echo "  Evaluate with (from the code root, HiddenObjectv2/):"
    echo "    python tools/eval_tta.py \\"
    echo "        --checkpoint $ROOT/logs/kfuji_cnn_flir_combined/ckpt/best.pth \\"
    echo "        --backbone stub \\"
    echo "        --data-dir $KFUJI_DIR \\"
    echo "        --img-h 373 --img-w 548 \\"
    echo "        --tta --tta-scales 0.9,1.0,1.1"
fi

echo ""
echo "============================================================"
echo "  Done."
echo "  Next steps (from the code root, HiddenObjectv2/):"
echo "    # Fine-tune VMamba from this checkpoint:"
echo "    python tools/train_synthetic.py \\"
echo "        --data-dir $KFUJI_DIR \\"
echo "        --backbone vmamba_tiny \\"
echo "        --stage2-only $OUT_CKPT \\"
echo "        --img-h 256 --img-w 384 \\"
echo "        --stage2-epochs 30 --batch-size 2 --lr 6e-5 \\"
echo "        --tta --tta-scales 0.9,1.0,1.1 \\"
echo "        --log-dir $ROOT/logs/kfuji_vmamba_flir_combined"
echo "============================================================"
