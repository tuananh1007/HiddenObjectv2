#!/usr/bin/env bash
# =============================================================================
#  Download LLVIP and FLIR ADAS datasets for expanded physics pretraining
#
#  LLVIP (Large-scale Visible-Infrared Paired dataset):
#    12,025 aligned RGB+IR pairs, 640×512, pedestrian surveillance scenes.
#    Publication: Jia et al. ICCV 2021.  License: CC BY-NC 4.0.
#    Direct download from GitHub release (no login required).
#
#  FLIR ADAS v2:
#    8,862 aligned thermal+RGB frames from automotive scenes.
#    License: CC BY-NC-ND 4.0.  Requires form submission at flir.com.
#    This script prints manual download instructions for FLIR.
#
#  Usage (from the code root, HiddenObjectv2/, with the hiddenobjectv2 environment active):
#    bash tools/download_datasets.sh --out-dir datasets/ [--llvip] [--flir] [--all]
#  PYTHON sets the interpreter (default: `python` of the active environment).
# =============================================================================
set -euo pipefail

PY="${PYTHON:-python}"

OUT_DIR="datasets"
DO_LLVIP=0
DO_FLIR=0

while [[ $# -gt 0 ]]; do
    case $1 in
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --llvip)   DO_LLVIP=1;   shift ;;
        --flir)    DO_FLIR=1;    shift ;;
        --all)     DO_LLVIP=1; DO_FLIR=1; shift ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

if [[ $DO_LLVIP -eq 0 && $DO_FLIR -eq 0 ]]; then
    echo "Usage: $0 --out-dir datasets/ [--llvip] [--flir] [--all]"
    echo "  --llvip  Download LLVIP dataset (~2.8 GB)"
    echo "  --flir   Print FLIR ADAS download instructions (requires manual form)"
    echo "  --all    Both"
    exit 0
fi

mkdir -p "$OUT_DIR"
cd "$OUT_DIR"

# =============================================================================
# LLVIP
# =============================================================================
if [[ $DO_LLVIP -eq 1 ]]; then
    echo "============================================================"
    echo "  Downloading LLVIP dataset..."
    echo "============================================================"

    LLVIP_DIR="LLVIP"
    if [[ -d "$LLVIP_DIR/infrared/train" && -d "$LLVIP_DIR/visible/train" ]]; then
        echo "  LLVIP already downloaded at $(pwd)/$LLVIP_DIR"
    else
        mkdir -p "$LLVIP_DIR"

        # LLVIP is hosted on GitHub LFS via bupt-ai-cz/LLVIP
        # The dataset is split into parts; use the direct Baidu/OneDrive link
        # or the GitHub release asset.
        # Primary mirror: Hugging Face datasets (no login, no LFS quota issues)
        echo "  Attempting download from Hugging Face Hub..."
        if command -v "$PY" &>/dev/null; then
            "$PY" - <<'PYEOF'
import subprocess, sys, os, zipfile

# Download LLVIP.zip (~3.7 GB) from Hugging Face datasets
# Repo: jsonhash/LLVIP  (verified 2026-03-15, contains infrared/ + visible/ dirs)
try:
    from huggingface_hub import hf_hub_download
    print("  Downloading LLVIP.zip from Hugging Face (~3.7 GB)...")
    zip_path = hf_hub_download(
        repo_id="jsonhash/LLVIP",
        repo_type="dataset",
        filename="LLVIP.zip",
        local_dir="LLVIP_tmp",
    )
    print(f"  Downloaded to: {zip_path}")
    print("  Extracting...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(".")
    import shutil
    shutil.rmtree("LLVIP_tmp", ignore_errors=True)
    print("  LLVIP extracted successfully.")
    sys.exit(0)
except Exception as e:
    print(f"  Hugging Face download failed: {e}")

# Fallback: direct wget
print("  Trying direct wget fallback...")
os.makedirs("LLVIP_tmp", exist_ok=True)
url = "https://huggingface.co/datasets/jsonhash/LLVIP/resolve/main/LLVIP.zip"
subprocess.run(["wget", "-q", "--show-progress", "-O", "LLVIP_tmp/LLVIP.zip", url], check=True)
print("  Extracting...")
with zipfile.ZipFile("LLVIP_tmp/LLVIP.zip") as z:
    z.extractall(".")
import shutil
shutil.rmtree("LLVIP_tmp", ignore_errors=True)
print("  LLVIP extracted successfully.")
PYEOF
        else
            echo "  ERROR: $PY not found. Activate the hiddenobjectv2 environment or set PYTHON."
            exit 1
        fi
    fi

    # Verify structure
    if [[ -d "$LLVIP_DIR/infrared/train" ]]; then
        N_TRAIN=$(ls "$LLVIP_DIR/infrared/train/" | wc -l)
        N_TEST=$(ls  "$LLVIP_DIR/infrared/test/"  | wc -l)
        echo "  LLVIP train IR images: $N_TRAIN"
        echo "  LLVIP test  IR images: $N_TEST"
        echo "  Path: $(pwd)/$LLVIP_DIR"
    else
        echo "  WARNING: Expected $LLVIP_DIR/infrared/train/ not found."
        echo "  Manually download from: https://bupt-ai-cz.github.io/LLVIP/"
    fi

    echo ""
    echo "  NOTE: LLVIP images are stills. The physics loss is degenerate on them (lowest at"
    echo "  alpha = k = 0), so the encoder learns to output zero. --allow-static-images is"
    echo "  needed to run this anyway."
    echo "  Pretrain with LLVIP (run from the code root, HiddenObjectv2/):"
    echo "    python tools/pretrain_physics_unlabeled.py \\"
    echo "        --data-dir datasets/LLVIP \\"
    echo "        --dataset-format llvip \\"
    echo "        --allow-static-images \\"
    echo "        --split train \\"
    echo "        --epochs 30 \\"
    echo "        --batch-size 4 \\"
    echo "        --crop-h 160 --crop-w 160 \\"
    echo "        --out-ckpt logs/physics_pretrain_llvip/physics_encoder.pth"
fi

# =============================================================================
# FLIR ADAS v2
# =============================================================================
if [[ $DO_FLIR -eq 1 ]]; then
    echo "============================================================"
    echo "  FLIR ADAS v2 — Manual Download Required"
    echo "============================================================"
    echo ""
    echo "  FLIR ADAS v2 requires accepting a license agreement on the FLIR website."
    echo "  Automated download is not possible."
    echo ""
    echo "  Steps:"
    echo "    1. Go to: https://adas-dataset-v2.flirconservator.com/"
    echo "    2. Follow the steps on that page to get access"
    echo "    3. Download 'FLIR_ADAS_v2.zip' (~5.2 GB)"
    echo "    4. Extract to: $(pwd)/FLIR_ADAS_v2/"
    echo ""
    echo "  Expected structure after extraction:"
    echo "    FLIR_ADAS_v2/"
    echo "      images_thermal_train/"
    echo "        data/  (*.jpeg thermal images)"
    echo "      images_rgb_train/"
    echo "        data/  (*.jpg RGB images)"
    echo "      images_thermal_val/"
    echo "        data/"
    echo "      images_rgb_val/"
    echo "        data/"
    echo ""
    echo "  NOTE: FLIR images are stills. The physics loss is degenerate on them (lowest at"
    echo "  alpha = k = 0), so the encoder learns to output zero. --allow-static-images is"
    echo "  needed to run this anyway."
    echo "  Pretrain with FLIR ADAS v2 (after manual download, from the code root, HiddenObjectv2/):"
    echo "    python tools/pretrain_physics_unlabeled.py \\"
    echo "        --data-dir datasets/FLIR_ADAS_v2 \\"
    echo "        --dataset-format flir \\"
    echo "        --allow-static-images \\"
    echo "        --epochs 30 \\"
    echo "        --batch-size 4 \\"
    echo "        --crop-h 160 --crop-w 160 \\"
    echo "        --out-ckpt logs/physics_pretrain_flir/physics_encoder.pth"
fi

# =============================================================================
# Combined corpus pretraining command
# =============================================================================
echo ""
echo "============================================================"
echo "  Combined Corpus Pretraining (after datasets are ready)"
echo "  Run from the code root, HiddenObjectv2/"
echo "============================================================"
echo ""
echo "  # The corpora have different image sizes, so a crop is required: without"
echo "  # --crop-h/--crop-w a mixed batch cannot be stacked. 256x256 is the crop that"
echo "  # tools/pretrain_physics_flir_combined.sh uses; the crop used for the released"
echo "  # checkpoints is not recorded."
echo ""
echo "  # LLVIP and FLIR images are stills: one frame is repeated for every time step, so the"
echo "  # physics loss is degenerate on them (lowest at alpha = k = 0) and the encoder learns"
echo "  # to output zero. --allow-static-images is needed to run these commands anyway."
echo ""
echo "  # Option A: KFuji + LLVIP only (FLIR not yet downloaded)"
echo "  python tools/pretrain_physics_unlabeled.py \\"
echo "      --data-dir datasets/LLVIP \\"
echo "      --dataset-format llvip \\"
echo "      --allow-static-images \\"
echo "      --extra-dirs datasets/KFuji_HiddenFruits_Ellipse \\"
echo "      --epochs 50 \\"
echo "      --batch-size 4 \\"
echo "      --crop-h 256 --crop-w 256 \\"
echo "      --out-ckpt logs/physics_pretrain_combined/physics_encoder.pth"
echo ""
echo "  # Option B: KFuji + LLVIP + FLIR ADAS"
echo "  python tools/pretrain_physics_unlabeled.py \\"
echo "      --data-dir datasets/LLVIP \\"
echo "      --dataset-format llvip \\"
echo "      --allow-static-images \\"
echo "      --extra-dirs datasets/FLIR_ADAS_v2/images_thermal_train/data,datasets/KFuji_HiddenFruits_Ellipse \\"
echo "      --epochs 50 \\"
echo "      --batch-size 4 \\"
echo "      --crop-h 256 --crop-w 256 \\"
echo "      --out-ckpt logs/physics_pretrain_combined/physics_encoder.pth"
echo ""
echo "  # v5 fine-tuning from combined pretrain:"
echo "  python tools/train_synthetic.py \\"
echo "      --data-dir datasets/KFuji_HiddenFruits_Ellipse \\"
echo "      --backbone vmamba_tiny \\"
echo "      --stage2-only logs/physics_pretrain_combined/physics_encoder.pth \\"
echo "      --img-h 373 --img-w 548 \\"
echo "      --stage2-epochs 30 --batch-size 1 --lr 6e-5 \\"
echo "      --tta --tta-scales 0.9,1.0,1.1 \\"
echo "      --log-dir logs/kfuji_vmamba_v5_combined"
echo ""
echo "Done."
