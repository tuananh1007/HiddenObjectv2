# Physics-Regularized Latent Representations for Hidden Object Inference from Thermal Dynamics

**Tuan-Anh Vu · M. Khalid Jawed**

Department of Mechanical and Aerospace Engineering, University of California, Los Angeles

*International Journal of Computer Vision (IJCV), Special Issue on Responsible Imaging*

---

## Overview

This repository provides the official implementation of **HiddenObject** — a physics-guided thermal segmentation framework that embeds Fourier heat-diffusion and Newton's law-of-cooling directly into a learned latent space for detecting objects hidden beneath foliage and clutter.

**Key idea:** Instead of relying on absolute thermal contrast (only 10–30°F between fruits and foliage), we exploit the *rate of temperature change*, governed by material-specific thermal diffusivity α and Newton cooling rate k. These span **three orders of magnitude** across materials, producing discriminative heat-decay fingerprints that remain informative even when objects are fully occluded.

**Highlights:**
- 96.81% mIoU on KFuji hidden-fruit detection — **>42 pp** over RGB-only baseline
- Count-Guided Spatial Attention (CGA) gate with learnable γ as a thermal-SNR reliability indicator
- Physics Encoder pre-trained without labels (PDE residual self-supervision)
- Cross-material generalization: person ↔ vehicle with <1 pp mIoU variation on FLIR ADAS v2
- Lightweight CNN backbone: **22.2 MB ONNX**, **6.7 ms FP16** (149 FPS on RTX 4060)

---

## Repository Structure

```
.
├── README.md               ← this file
├── LICENSE
├── CITATION.cff
└── HiddenObjectv2/               ← all code (physics-guided + VMamba backbone)
    ├── environment.yml     ← Conda environment
    ├── train.py            ← 2-stage training (Stage 1: PDE pretrain, Stage 2: joint fine-tune)
    ├── eval.py             ← Evaluation with metrics
    ├── v1_train.py         ← V1 baseline training (standard RGB-T, no physics)
    ├── v1_eval.py          ← V1 baseline evaluation
    ├── configs/
    │   ├── config_hiddenfruits.py         # Main config
    │   ├── config_flir_person.py          # V1 baseline: FLIR Person
    │   └── ...                            # V1 baseline configs
    ├── models/
    │   ├── builder.py                     # HiddenObjectsTask2 + EncoderDecoder (v1)
    │   ├── encoders/
    │   │   ├── physics_encoder.py         # PhysicsEncoder
    │   │   ├── dual_vmamba.py             # VMamba backbone (from Wan et al.)
    │   │   ├── vmamba.py                  # Core SSM layers
│   │   ├── pretrained.py              # Loading of the ImageNet weights
    │   │   └── selective_scan/            # CUDA kernel
    │   ├── fusion/pcaf.py                 # PCAF
    │   ├── decoders/physics_decoder.py    # PhysicsDecoder
    │   └── attention/count_guided_attention.py
    ├── engine/              ← distributed training engine
    ├── utils/               ← shared utilities (LR scheduling, metrics, etc.)
    ├── losses/
    │   └── physics_loss.py
    ├── dataloader/
    │   ├── thermal_sequence_dataset.py    # v2 temporal sequences
    │   └── RGBXDataset.py                 # v1 RGB-X pairs
    ├── tools/                             ← dataset prep, eval, visualization
    ├── scripts/                           ← experiment runner shell scripts, sanity suite
    └── tests/                             ← unit tests (CPU, no downloads)
```

---

## Installation

### Prerequisites
- Linux (Ubuntu 20.04 / 22.04 recommended)
- NVIDIA GPU with CUDA 12.1 (tested: RTX A6000 48 GB and RTX 4060 8GB)
- Conda (Miniconda or Anaconda)

### Step 1 — Clone

```bash
git clone https://github.com/StructuresComp/HiddenObjectv2.git
cd HiddenObjectv2/HiddenObjectv2
```

The second `HiddenObjectv2` is the folder that holds the code (the *code root*). Every command in this README and in the [code README](HiddenObjectv2/README.md) runs from there.

### Step 2 — Create conda environment

```bash
conda env create -f environment.yml
conda activate hiddenobjectv2
```

The pip list in `environment.yml` does not include `mamba-ssm` and `causal-conv1d`: both build from source and import torch while building, which fails inside `conda env create`. The code tries to import `mamba_ssm` and continues without it, using the selective-scan extension of Step 3. To install them anyway, run this after activation (it needs the CUDA compiler):

```bash
pip install --no-build-isolation "causal-conv1d>=1.2.0" "mamba-ssm>=2.0.0"
```

### Step 3 — Selective-scan CUDA extension (optional rebuild)

A prebuilt binary for CPython 3.10 on Linux x86-64 is included in `models/encoders/selective_scan/`, and the VMamba code loads it. Rebuild it only if it does not load on your machine. The build needs `nvcc` matching your CUDA version:

```bash
cd models/encoders/selective_scan
pip install --no-build-isolation -e .
cd -
```

### Step 4 — Verify installation

```bash
python tools/smoke_test.py --device cuda
# Expected: 7 PASS lines in < 60 seconds
```

To verify without a GPU:
```bash
python tools/smoke_test.py --device cpu
```

The unit tests need no GPU, VMamba or dataset either, and take one to two minutes on four CPU cores:
```bash
python -m pytest tests -q
```

### Step 5 — Download the VMamba ImageNet weights

The `vmamba_tiny` backbone loads ImageNet weights from a fixed path under the code root:

```
pretrained/vmamba/vssmtiny_dp01_ckpt_epoch_292.pth
```

The file is an asset of the VMamba v0 classification release: [release page](https://github.com/MzeroMiko/VMamba/releases/tag/%23v0cls), [direct link](https://github.com/MzeroMiko/VMamba/releases/download/%23v0cls/vssmtiny_dp01_ckpt_epoch_292.pth). Keep the file name unchanged.

If the file is missing or does not fit the backbone, training **stops with an error** that names the problem. To train from random weights on purpose, pass `--random-backbone` to `tools/train_synthetic.py` or `train_privacy.py` (there only without `--resume`), or `--random_backbone` to `train.py` or `v1_train.py`. Every experiment script that trains a VMamba model checks for the file before it starts; `SKIP_PREFLIGHT=1` turns that check into a warning, but the training itself still stops. Evaluating a checkpoint and resuming with `train.py --continue` or `v1_train.py --continue` do not need the file. Neither does the `stub` backbone.

---

## Datasets

### Public Datasets (required for full reproduction)

| Dataset | Description | Download |
|---------|-------------|----------|
| **KFuji RGB-DS** | Apple occlusion RGB, depth and near-infrared; the thermal frames are simulated from the near-infrared image and the label mask | [GRAP, Universitat de Lleida](https://grap.udl.cat/en/publications/kfuji-rgb-ds-database/) |
| **FLIR ADAS v2** | Aligned RGB-thermal pairs, person + vehicle | [Teledyne FLIR](https://adas-dataset-v2.flirconservator.com/) |
| **IRTPVC** | PVC-Infrared: pulsed thermography sequences of PVC plates with subsurface defects | [Kaggle](https://www.kaggle.com/datasets/ziangwei/irtpvc), [paper](https://doi.org/10.3390/app13052901) |
| **CART** | Caltech Aerial RGB-Thermal dataset: aerial RGB-thermal pairs with semantic segmentation labels | [Paper](https://arxiv.org/abs/2403.08997) |
| **CitrusFarm** | Citrus orchard RGB-thermal | [Project page](https://ucr-robotics.github.io/Citrus-Farm-Dataset/) |
| **LLVIP** | Low-light visible-infrared paired pedestrian | [GitHub](https://github.com/bupt-ai-cz/LLVIP) |

### HiddenFruits Datasets (our data, provided separately)

| Dataset | Description |
|---------|-------------|
| **HiddenFruits_HeatPulse** | Synthetic apples under active heat-pulse acquisition |
| **HiddenFruits_Passive** | Same scenes under passive (diurnal) acquisition |
| **HiddenFruits_LowContrast** | Reduced thermal contrast variant |
| **HiddenFruits_Real** | Real thermal and RGB sequences of a potted citrus tree, recorded by hand with a FLIR One thermal camera, in °C |

**Download:** <https://ucla.box.com/s/0modrmuhdiug20fe0v7mo2kr2i0bczof> (~20 GB, 16 datasets)

### Dataset Preparation

Extract the raw downloads to these folders first (paths relative to the code root):

| Raw data | Expected at |
|----------|-------------|
| KFuji RGB-DS | `datasets/preprocessed data/` (the folder with `images/`, `annotations/`, `square_annotations1/`, `sets/`) |
| FLIR ADAS v2 | `datasets/FLIR_ADAS_v2/` (with `images_thermal_train/`) |
| CART | `datasets/CART_raw/labeled_rgbt_pairs/`, and the CART code repository at `datasets/CART_raw/repo/` (for the split files) |

```bash
# KFuji → HiddenFruits thermal format, one dataset per mask type
python tools/prepare_kfuji.py \
    --kfuji-dir "datasets/preprocessed data" \
    --out-dir datasets/KFuji_HiddenFruits_Ellipse --mask-type ellipse
python tools/prepare_kfuji.py \
    --kfuji-dir "datasets/preprocessed data" \
    --out-dir datasets/KFuji_HiddenFruits_BBox --mask-type box

# FLIR ADAS v2 → our format; each call writes FLIR_ADAS_Person and FLIR_ADAS_Vehicle
# 120x160, for the stub runs in scripts/run_all_full_res.sh
python tools/prepare_flir_adas_thermal.py \
    --flir-root datasets/FLIR_ADAS_v2 --out-root datasets \
    --height 120 --width 160
# 373x548, for the VMamba runs
python tools/prepare_flir_adas_thermal.py \
    --flir-root datasets/FLIR_ADAS_v2 --out-root datasets_hr \
    --height 373 --width 548

# CART dataset → datasets/CART
python tools/prepare_cart.py --cart-root datasets/CART_raw --out-root datasets

# LLVIP → datasets/LLVIP (physics pre-training only)
pip install huggingface_hub
bash tools/download_datasets.sh --out-dir datasets/ --llvip

# Synthetic data (no download needed)
python tools/generate_synthetic_data.py \
    --n-train 500 --n-test 100 --height 480 --width 640 --frames 8 \
    --out-dir datasets/HiddenFruits_SynTrain
```

#### Options for a sound evaluation

These options are off by default. The commands above build the data as earlier versions did, with two exceptions: FLIR folders now get `Times/` (`--no-times` leaves it out), and synthetic scenes have another border (`--legacy-border` restores the old one). `tools/prepare_new_datasets.py` also writes its CART and CitrusFarm folders differently by default, see below. See [Numbers That Differ from Earlier Versions](#numbers-that-differ-from-earlier-versions).

```bash
# Synthetic data with a validation split, on which the trainer selects its checkpoint.
# The train and test samples are the same as without --n-val
python tools/generate_synthetic_data.py \
    --mode heat_pulse --n-train 200 --n-val 50 --n-test 50 --frames 8 \
    --out-dir datasets/HiddenFruits_HeatPulse_Val

# KFuji: keep the dataset's own validation list in val.txt instead of merging it into test.txt;
# stop if a sample has no infrared channel instead of using the green channel
python tools/prepare_kfuji.py \
    --kfuji-dir "datasets/preprocessed data" \
    --out-dir datasets/KFuji_HiddenFruits_Ellipse_Val --mask-type ellipse \
    --val-split --strict-ir

# FLIR: whole videos go to train, validation (10% of the videos) or test, the same for both
# subsets; the Person subset labels only persons and the Vehicle subset only vehicles
python tools/prepare_flir_adas_thermal.py \
    --flir-root datasets/FLIR_ADAS_v2 --out-root datasets_by_video \
    --height 373 --width 548 --split-by-video --val-fraction 0.1 --class-specific-labels

# IRTPVC from the published recordings → datasets/PVC_Infrared (see "Runs on Real Recordings")
python tools/prepare_real_data.py pvc --src datasets/raw/irtpvc.zip

# IRTPVC from an intermediate folder datasets/IRTPVC that is not part of the release: seconds between
# two of its frames. 1.0 is a placeholder
python tools/prepare_new_datasets.py --dataset irtpvc --irtpvc-frame-interval 1.0

# KFuji, Leave-One-Tree-Out: in each fold one tree for testing, one for validation, one for training
python tools/make_loto_splits.py --data-dir datasets/KFuji_HiddenFruits_Ellipse --n-val-trees 1
```

- **FLIR without `--split-by-video`:** every video is cut at 80% of its sequences. Consecutive sequences overlap, so train and test share frames and videos. The two subsets are cut separately, so a Person training sequence can be a Vehicle test sequence. By default, both subsets also label every annotated object, of any class.
- **FLIR `--val-fraction F`** needs `--split-by-video`. F is a fraction of all videos, and at least one is taken. They come from the training videos; the test videos stay the same.
- **FLIR frame times:** `--frame-interval` (default 0.5 s) is the time between two annotated frames, which are 15 video frames apart at about 30 fps. It is a nominal value: the images carry no time stamps.
- **IRTPVC:** the published recordings hold 1810 frames at 10 frames per second. `tools/prepare_new_datasets.py` reads a folder with 32 frames per plate instead; how those were taken from the recordings is not recorded, so their interval is unknown. Use `tools/prepare_real_data.py`, which writes the true times.
- **Leave-One-Tree-Out folds:** give the trainer all three lists of a fold with `--train-file`, `--val-file` and `--test-file`. It looks for `val.txt` only in the dataset folder, not in the fold. If the dataset folder has a `val.txt`, its samples are pooled with those of `train.txt` and `test.txt` before the folds are built, so that file can hold images of the held-out tree: for folds without a validation tree, pass `--val-file none`. `scripts/run_loto.sh` builds its folds without validation trees, removes a fold's `val.txt`, and passes `--val-file none` when the dataset folder has a `val.txt`.
- **CART:** run `tools/prepare_cart.py` before `tools/prepare_new_datasets.py --dataset cart`, which reads its split lists. Samples in neither list are split by file name, 80% to train, so neighbouring frames of one flight may be on both sides. The tool prints a warning when that happens. The labels are land-cover classes without instances, so no `Counts/` is written and the samples do not train the count heads; `--legacy-counts` writes the number of classes in each image, as earlier versions did. The four frames of a sequence are copies of one image: they hold no change over time, the physics loss has no signal on them, and no `Times/` is written. The tool stops if `datasets/CART_HR/Counts` is left from an earlier run and `--legacy-counts` is not given.
- **CitrusFarm:** `tools/prepare_new_datasets.py --dataset citrusfarm` writes `Times/` from the frame numbers in the file names, with `--citrusfarm-frame-interval` seconds (default 0.1, a 10 Hz camera) between consecutive numbers. The files carry no rate, so set the interval if your frames were thinned out and numbered anew. The tool stops if a name has no frame number or the numbers do not increase; `--citrusfarm-no-times` leaves the folder out, as earlier versions did.
- **KFuji thermal frames are simulated from the label mask**: a blurred copy of the mask, cooling over time, is added to the near-infrared image (or to the green channel if a sample has none). The label is therefore part of the input, and a high score does not show that hidden fruit can be detected.
- **Scenes from `tools/generate_synthetic_data.py` have no occluding layer.** `--occlude-rgb` only leaves the fruit out of the RGB image.

The experiment scripts read the folders below. `HiddenFruits_HeatPulse`, `_Passive` and `_LowContrast` can be regenerated with `tools/generate_synthetic_data.py`; the release does not record the sample counts and image sizes used for the paper. The generator writes into the output folder without asking, so do not point it at a downloaded copy.

| Folder | How to get it |
|--------|---------------|
| `datasets/KFuji_HiddenFruits_Ellipse`, `datasets/KFuji_HiddenFruits_BBox` | `tools/prepare_kfuji.py`, commands above |
| `datasets/KFuji_HiddenFruits` | The scripts call this the "true GT" variant. The release does not record how it was built: `tools/prepare_kfuji.py` offers only ellipse and box masks, and writes ellipse masks to this folder by default |
| `datasets/KFuji_HiddenFruits_LowContrast` | `python tools/rescale_thermal_contrast.py --src datasets/KFuji_HiddenFruits --dst datasets/KFuji_HiddenFruits_LowContrast --scale 0.2 --noise-std 0.10 --seed 42` |
| `datasets/FLIR_ADAS_{Person,Vehicle}`, `datasets_hr/FLIR_ADAS_{Person,Vehicle}` | `tools/prepare_flir_adas_thermal.py`, commands above |
| `datasets/HiddenFruits_HeatPulse` | Data download, or `python tools/generate_synthetic_data.py --mode heat_pulse --out-dir datasets/HiddenFruits_HeatPulse` |
| `datasets/HiddenFruits_Passive` | Data download, or `python tools/generate_synthetic_data.py --mode passive --out-dir datasets/HiddenFruits_Passive` |
| `datasets/HiddenFruits_LowContrast` | Data download, or `python tools/generate_synthetic_data.py --mode low_contrast --frames 8 --out-dir datasets/HiddenFruits_LowContrast` |
| `datasets/HiddenFruits_HeatPulse_Occ` | `python tools/generate_synthetic_data.py --mode heat_pulse --occlude-rgb --out-dir datasets/HiddenFruits_HeatPulse_Occ` |
| `datasets/HiddenFruits_HeatPulse_Occ_HR` | Read by `tools/prepare_v1_data.py`. The release records no command for it |
| `datasets/HiddenFruits_Real` | Data download. The release has no script that builds it |
| `datasets/PVC_Infrared`, `datasets/HiddenFruits_Real8` | `tools/prepare_real_data.py`, see [Runs on Real Recordings](#runs-on-real-recordings) |
| `datasets/CitrusFarm_HR` | `python tools/prepare_new_datasets.py --dataset citrusfarm`, which reads `datasets/CitrusFarm/CitrusFarm_processed/`. The release has no script that builds that input from the raw data. Used for physics pre-training only |
| `datasets_v1/` | `python tools/prepare_v1_data.py --dataset all` (for the V1 baselines) |

### Dataset Format

All datasets use the same structure:

```
datasets/<DatasetName>/
├── RGB/       <sample_id>.png          aligned RGB frame [H×W×3]
├── Thermal/   <sample_id>.npy          float32 array [T×H×W] in °C or normalized AGC
│           OR <sample_id>/<frame>.png  16-bit FLIR PNGs (converted automatically)
├── Label/     <sample_id>.png          integer mask (0=background, 1=object)
├── Counts/    <sample_id>.txt          (optional) integer object count per sample
├── Times/     <sample_id>.npy          (optional) float32 [T], time of each frame in seconds
├── Truth/     <sample_id>.npz          (synthetic data only) true alpha [H×W], k [H×W] and T_amb
├── train.txt                           one sample ID per line
├── val.txt                             (optional) selects the checkpoint
└── test.txt
```

- **`Times/`** holds seconds from the first frame, strictly increasing, one entry per stored thermal frame. Uneven spacing is allowed. Without the file, frames are taken as `--thermal-dt` seconds apart (default 0.1). The physics loss and the `features` encoder use these times. Where the file exists, `--thermal-dt` has no effect. Both trainers and the evaluation tools read them; the evaluation tools take the spacing for samples without the file from the checkpoint. The synthetic generator and the FLIR, IRTPVC and CitrusFarm preparation write them; `tools/rescale_thermal_contrast.py` carries them over.
  - **Datasets without `Times/`** (downloaded copies, and everything prepared before the tools wrote times) are read as 0.1 s per frame. The low-contrast scenes and the FLIR frames are about 0.5 s apart, so pass `--thermal-dt 0.5` for a copy without `Times/`.
  - **FLIR:** newly prepared folders have `Times/` with 0.5 s between frames, so the FLIR commands below use 0.5 s in the physics loss. The released runs used 0.1 s. To use 0.1 s again, prepare FLIR with `--no-times`; other changes are listed under [Numbers That Differ](#numbers-that-differ-from-earlier-versions).
- **`Truth/`** is not read by the trainer. `tools/eval_physics_maps.py` compares predicted α and k maps with it. Only the synthetic generator writes the folder. Datasets of its earlier versions have none: generate them again to use that tool. Folders made by `tools/rescale_thermal_contrast.py` have none by design; `tools/generate_synthetic_data.py --mode low_contrast` gives a low-contrast set with one.
- **`val.txt`**: if it exists, `tools/train_synthetic.py` selects `best.pth` on it and scores the test split once, after training. Without it the test split selects the checkpoint, the reported score is biased upwards, and the log says so. `tools/train_rgb_baseline.py` selects and reports in the same way, `train_privacy.py` does so with the fruit dataset, and `train.py` with the list set as `val_source` in its config (by default the `val.txt` of the dataset, if it exists). In the first three, `--val-file` names another list. All four stop if the validation list is empty or shares samples with the training or test list. To train without the validation list although `val.txt` exists, pass `--val-file none` to `tools/train_synthetic.py` or `tools/train_rgb_baseline.py`, or set `val_source = None` in the config of `train.py`; the test split then selects the checkpoint.
- **Label value 255** means "not labelled". The trainers, `eval.py` and the `tools/eval_*.py` scripts ignore such pixels. `tools/generate_qualitative_figures.py` draws them gray. Fruit must therefore be 1: a mask saved as 0 and 255 is read as background and unlabelled pixels, without any fruit. No preparation tool writes 255.

---

## Quick Start

### Option A — Smoke test with synthetic data (fastest)

```bash
# Generate tiny smoke-test dataset (20 samples, ~5 seconds)
python tools/generate_synthetic_data.py --smoke-test
# → datasets/HiddenFruits_SmokeTest/

# Run smoke test: verifies all physics modules end-to-end
python tools/smoke_test.py --data-dir datasets/HiddenFruits_SmokeTest
# Expected: 8 PASS lines (7 module checks + dataset loading)
```

### Option B — Full synthetic training (no real data needed)

```bash
# Generate training set
python tools/generate_synthetic_data.py \
    --n-train 500 --n-test 100 --height 480 --width 640 --frames 8 \
    --out-dir datasets/HiddenFruits_SynTrain

# Train with stub backbone (CPU/GPU, no VMamba CUDA ext needed)
python tools/train_synthetic.py \
    --data-dir datasets/HiddenFruits_SynTrain \
    --backbone stub \
    --stage1-epochs 30 --stage2-epochs 50 --batch-size 4

# Train with VMamba backbone (requires CUDA + selective_scan extension)
python tools/train_synthetic.py \
    --data-dir datasets/HiddenFruits_SynTrain \
    --backbone vmamba_tiny \
    --stage1-epochs 30 --stage2-epochs 50 --batch-size 2 --lr 6e-5
```

---

## Training

### 2-Stage Training Pipeline

**Stage 1 — Self-Supervised Physics Pre-Training**
Only the PhysicsEncoder is trained using the PDE residual loss (no segmentation labels), the mean over pixels and interior frames of one squared residual:

```
L_PDE = mean( [ ∂T/∂t − α(x,y) ∇²T + k(x,y) (T − T_amb) ]² )
```

The code adds two small terms: spatial smoothness of α and k (weight 0.01), and a penalty when they leave a plausible range (weight 0.001). `--border-aware-pde` adds a third. Image borders are treated as zero-flux. With fewer than 3 frames there is no time derivative and all of these terms are zero.

**Stage 2 — Joint Fine-Tuning**
All modules trained end-to-end:
```
L = L_seg + λ_pde * L_PDE + λ_count * L_count
```
`tools/train_synthetic.py` uses λ_pde = 0.1 (`--w-pde`) and λ_count = 0.05, the latter for each of the two count heads. Samples without a count file do not train the count heads.

### Does the Model Use Time?

**With the default settings, no: the output does not depend on the order of the frames.** The thermal branch of the PhysicsEncoder has three modes, chosen with `--thermal-encoder`:

| Mode | What it computes | Frame order | Frame times |
|------|------------------|-------------|-------------|
| `per_frame` (default, the released behaviour) | The same 2D convolutions on every frame, then the average over frames | not used | not used |
| `factored3d` | (2+1)D convolutions that mix neighbouring frames, then the average | used | not used |
| `features` | Mean, slope, curvature, decay rate and Laplacian of each pixel, all bounded, then the 2D convolutions once | used | used |

The decay rate in `features` comes from a weighted straight-line fit to the logarithm of the temperature above ambient, using the frame times. It cannot resolve rates much above one per frame interval (about 0.8 per second on an evenly spaced clip of 8 frames over 31 s), it is zero for pixels that stay within 0.5 °C of ambient, and with heat conduction it is an effective rate, not Newton's k.

A `per_frame` model can still gain from several frames, because averaging removes noise. The physics loss does use frame order and times in every mode, but only as a training signal. `features` cannot be combined with `--temporal-pcaf`. `--temporal-pcaf` does not make a `per_frame` model sensitive to order: its attention over the frames has no notion of their position. Weights of one mode do not fit another.

The config-driven `train.py` always builds the default `per_frame` encoder: its model builder has no option for the mode, and frame times reach its physics loss only.

Whether `factored3d` or `features` is more accurate has not been measured on the paper's datasets; the results below are not from these modes.

### Training Commands

`tools/train_synthetic.py` is the trainer the experiment scripts use, for synthetic and real data alike. The commands below are taken from those scripts. Each run writes `train.log` to `--log-dir` and checkpoints to `<log-dir>/ckpt/`: `best.pth` (highest mIoU on `val.txt` if the dataset has one, otherwise on `test.txt`) and `s2_epoch_<N>.pth`.

`--stage2-only <checkpoint>` skips Stage 1 and starts from an existing Stage 1 physics checkpoint. It stops if a tensor of the physics encoder is missing from the checkpoint or has another shape, so the checkpoint must come from the same `--thermal-encoder` (`tools/pretrain_physics_unlabeled.py` has that flag too; default `per_frame`). Build the two used by the KFuji and FLIR runs first:

```bash
# LLVIP + KFuji → logs/physics_pretrain_combined/physics_encoder.pth
python tools/pretrain_physics_unlabeled.py \
    --data-dir datasets/LLVIP --dataset-format llvip \
    --extra-dirs datasets/KFuji_HiddenFruits_Ellipse \
    --allow-static-images \
    --epochs 50 --batch-size 4 --crop-h 256 --crop-w 256 \
    --out-ckpt logs/physics_pretrain_combined/physics_encoder.pth

# FLIR + LLVIP + KFuji → logs/physics_pretrain_flir_combined/physics_encoder.pth
bash tools/pretrain_physics_flir_combined.sh
```

The first command is the one `tools/download_datasets.sh` prints ("Option A"). The two datasets differ in image size, so a crop is required: without one, a batch that mixes them fails. The 256×256 crop is the one `tools/pretrain_physics_flir_combined.sh` uses; the release does not record which crop the original checkpoint was trained with.

**Why `--allow-static-images`?** LLVIP and FLIR are used as still images: one frame is repeated for every time step. ∂T/∂t is then zero everywhere, and the physics loss is lowest at α = k = 0. Pre-training on them teaches the encoder to output zero, not material properties. The tool refuses such data unless this flag is given. The flag keeps the documented pipeline runnable; it does not make the objective meaningful. Recorded sequences (`--dataset-format kfuji`: RGB + `Thermal/` folders) do not need it.

The tool stops at an image or array it cannot read and names the file. `--skip-unreadable` uses another sample instead, logs each such file once and prints the number of replaced samples after every epoch.

```bash
# KFuji, VMamba-Tiny (from scripts/run_all_full_res.sh)
python tools/train_synthetic.py \
    --data-dir datasets/KFuji_HiddenFruits_Ellipse \
    --backbone vmamba_tiny \
    --stage2-only logs/physics_pretrain_combined/physics_encoder.pth \
    --stage2-epochs 30 --batch-size 4 \
    --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
    --log-dir logs/kfuji_vmamba_v5_full --val-every 5

# HiddenFruits HeatPulse, CNN stub, both stages (from scripts/run_all_full_res.sh)
python tools/train_synthetic.py \
    --data-dir datasets/HiddenFruits_HeatPulse \
    --backbone stub --stage1-epochs 20 --stage2-epochs 30 \
    --batch-size 8 --img-h 120 --img-w 160 --num-workers 4 \
    --log-dir logs/compare_heat_pulse_full --val-every 5

# FLIR ADAS Person, VMamba-Tiny (from scripts/run_ijcv_multiseed_flir.sh)
python tools/train_synthetic.py \
    --backbone vmamba_tiny \
    --stage2-only logs/physics_pretrain_flir_combined/physics_encoder.pth \
    --stage2-epochs 30 --batch-size 2 --num-frames 4 \
    --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
    --val-every 5 --ckpt-every 10 \
    --data-dir datasets_hr/FLIR_ADAS_Person \
    --seed 42 --log-dir logs/multiseed_flir_person_seed42

# FLIR ADAS Vehicle, VMamba-Tiny (from scripts/run_ijcv_multiseed_flir.sh)
python tools/train_synthetic.py \
    --backbone vmamba_tiny \
    --stage2-only logs/physics_pretrain_flir_combined/physics_encoder.pth \
    --stage2-epochs 30 --batch-size 2 --num-frames 4 \
    --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
    --val-every 5 --ckpt-every 10 \
    --data-dir datasets_hr/FLIR_ADAS_Vehicle \
    --seed 42 --log-dir logs/multiseed_flir_vehicle_seed42

# HiddenFruits_Real, VMamba-Tiny (from scripts/run_phase0_real_seeds.sh)
python tools/train_synthetic.py \
    --backbone vmamba_tiny \
    --stage2-epochs 30 --batch-size 2 --num-frames 8 \
    --img-h 480 --img-w 360 --lr 6e-5 --num-workers 4 \
    --val-every 5 --ckpt-every 10 \
    --data-dir datasets/HiddenFruits_Real \
    --stage2-only logs/physics_pretrain_citrusfarm/physics_encoder.pth \
    --seed 42 --log-dir logs/hiddenfruit_real_seed42
```

The original HiddenFruits_Real command was not released; the one above is reconstructed from the phase 2 and phase 3 scripts. The settings of its CitrusFarm Stage 1 checkpoint are not recorded either; the [code README](HiddenObjectv2/README.md) gives a pre-training command with the tool's default settings. No released script trains VMamba on HiddenFruits_HeatPulse.

#### Trainer flags for controls and ablations

| Flag | Default | Meaning |
|------|---------|---------|
| `--thermal-encoder {per_frame,factored3d,features}` | `per_frame` | Thermal branch, see [above](#does-the-model-use-time) |
| `--thermal-dt S` | 0.1 | Seconds between stored frames, for samples without a `Times/` file. Use 0.5 for low-contrast scenes without `Times/`; see [Dataset Format](#dataset-format) for FLIR |
| `--stage1-lr LR` | 2 × `--lr`, with `--border-aware-pde` 6 × `--lr` | Learning rate at the start of Stage 1; it falls to a twentieth of that along a cosine. Stored in the checkpoint as `stage1_lr` |
| `--ambient {percentile,decay}` | `percentile`, with `--border-aware-pde` `decay` | Ambient temperature in the physics loss. `percentile`: the 10th percentile of the last frame, which is too high while the background still cools. `decay`: the temperature that the coolest tenth of the image is cooling towards, or the percentile where the frames show no such cooling ([details](#fitted-α-and-k-against-the-simulated-values)). `decay` was checked on generated scenes only. Stored in the checkpoint as `ambient`; `--stage2-only` warns if the checkpoint and the run differ |
| `--w-pde W` | 0.1 | Weight of the physics loss in Stage 2. 0 switches it off |
| `--time-mode {none,shuffle,reverse,repeat_first,repeat_mean}` | `none` | Control: change the frames of every split and leave their times as they are |
| `--fix-gamma0` | off | Keep the count-guided gate at zero, which makes it an identity |
| `--val-file FILE` | `val.txt` if it exists | Split that selects `best.pth`. It must share no sample with the training or test split. `none`: do not use `val.txt`; the test split then selects, with a warning |
| `--count-follows-crop` | off | Multiply the object count of a training sample by the share of the object pixels that its random crop shows. The target can then be a fraction. Where an image is smaller than the crop it is filled up by reflection, and the mirrored objects count too, so the target can also exceed the stored count. Without it, the target is the count of the whole image. Validation and test are not affected |
| `--scale-aware-pde` | off | Give the physics loss the pixel size of the randomly rescaled training image, so that α is in pixels² per second of the stored image at every scale. Without it, the pixel size is 1 at every scale. Loss values with and without the flag cannot be compared |
| `--border-aware-pde` | off | Physics loss for the background next to hot objects, where the plain loss leaves α near zero ([what it changes](#fitted-α-and-k-against-the-simulated-values)). Where diffusion heats a pixel, k is trained on the residual that the best α would leave, elsewhere on the plain residual; k is held level between thermal edges. The physics loss then takes only samples that training did not rescale: Stage 1 does not rescale, and Stage 2 leaves the rescaled samples of a batch out of the physics term, so at batch size 2 about 56% of its steps have one. It needs `--num-frames` 4 or more and cannot be combined with `--ablate-alpha` or `--ablate-k`; `--scale-aware-pde` changes nothing together with it. Its weight was chosen on heat-pulse scenes, whose objects are tens of degrees warmer than the background; where the contrast is a few degrees it can pull k towards one value over the image (calculated, not trained). The `pde=` value in the log includes the added term and, in Stage 2, is the mean over the steps that had a physics term. Stage 1 starts at three times the usual learning rate unless `--stage1-lr` is given, and the ambient temperature is estimated by `--ambient decay` unless `percentile` is given |
| `--moco-legacy-init` | off | With `--use-moco`: leave the momentum encoder at its random initialisation when Stage 2 starts, as [earlier versions did](#numbers-that-differ-from-earlier-versions). To reproduce a run of an earlier version, give `--legacy-head-init` too: the momentum encoder then keeps randomly initialised α and k output layers |
| `--legacy-head-init` | off | Initialise the output layers of the α and k heads of the physics encoder as [earlier versions did](#numbers-that-differ-from-earlier-versions), 8 times larger than now. With that start k stayed at its lower limit inside objects in most runs measured ([details](#fitted-α-and-k-against-the-simulated-values)). No effect on weights that `--stage2-only` loads; with `--use-moco --moco-legacy-init` the momentum encoder keeps its random output layers unless the checkpoint holds a momentum encoder, so the flag matters there too. `tools/pretrain_physics_unlabeled.py`, `tools/pretrain_physics_flir_combined.sh` and `train_privacy.py` have the same flag, `train.py` has `--legacy_head_init` |
| `--allow-partial-pretrain` | off | Let `--stage2-only` start although part of the physics encoder is not in the checkpoint |
| `--random-backbone` | off | Start a VMamba backbone from random weights. Without it, missing ImageNet weights are an error ([Step 5](#step-5--download-the-vmamba-imagenet-weights)) |
| `--ablate-alpha`, `--ablate-k` | off | Hold the α or the k map constant. With both, the physics loss has nothing to train, so Stage 1 is skipped |

The effect of `--count-follows-crop` and `--scale-aware-pde` on accuracy has not been measured, nor has the effect of `--scale-aware-pde` on α in a full-length run. These two options and `--border-aware-pde` are recorded in the checkpoint, and `--stage2-only` warns if the checkpoint and the run differ in `--scale-aware-pde` (only if α is then in different units: with `--border-aware-pde` it is in source pixels with or without that option) or in `--border-aware-pde`, or if the checkpoint comes from one of the first two [versions](#numbers-that-differ-from-earlier-versions) of `--border-aware-pde`, whose physics loss was another one. `--border-aware-pde` has been measured only in [short runs on generated heat-pulse scenes](#fitted-α-and-k-against-the-simulated-values). `scripts/run_scale_aware_pde.sh` is there to measure the effect of `--scale-aware-pde`: it trains the heat-pulse run and the KFuji v5 run of `scripts/run_all_full_res.sh` with and without the option for seeds 42, 43 and 44, and prints the scores, the spread between seeds and the difference for each seed. For the heat-pulse runs it also compares α with the simulated values at the scales 0.75, 1 and 1.25, computing the loss optimum once for all runs ([how to read this](#fitted-α-and-k-against-the-simulated-values)), if the dataset has a `Truth/` folder. Only the heat-pulse frames are simulated heat conduction; the KFuji frames are simulated from the label mask, so that part shows whether the option costs accuracy on KFuji, not whether α is more correct.

Training crops each image at its own scale (times 0.75, 1 or 1.25; Stage 1 with `--border-aware-pde` at the stored scale only), while validation and test resize the whole image to `--img-h` × `--img-w`. If the first training image has another size than that, the log says at the start by which factor objects change size.

Checkpoints store the model settings (`model_config`), and the evaluation tools rebuild the model from them. The log gives the object IoU (`IoU_fruit`) beside each mIoU.

```bash
# Time-aware encoder on data with a validation split (see "Options for a sound evaluation")
python tools/train_synthetic.py \
    --data-dir datasets/HiddenFruits_HeatPulse_Val \
    --backbone stub --thermal-encoder features --num-frames 8 \
    --stage1-epochs 20 --stage2-epochs 30 --batch-size 8 \
    --log-dir logs/heat_pulse_features_seed42

# The same run on shuffled frames. If it scores as well, frame order does not help
python tools/train_synthetic.py \
    --data-dir datasets/HiddenFruits_HeatPulse_Val \
    --backbone stub --thermal-encoder features --num-frames 8 \
    --stage1-epochs 20 --stage2-epochs 30 --batch-size 8 \
    --time-mode shuffle --log-dir logs/heat_pulse_features_shuffle_seed42
```

#### The config-driven trainer

**`train.py`** is a separate, config-driven trainer. It takes its dataset, backbone, schedule and log folder from `configs/config_hiddenfruits.py` (by default `datasets/HiddenFruits`, the `v1_small` backbone and 500 epochs) and accepts only `--ablate_alpha`, `--ablate_k`, `--legacy_head_init` (the [earlier initial scale](#numbers-that-differ-from-earlier-versions) of the α and k output layers), `--random_backbone`, `-d/--devices`, `-c/--continue`, `--local-rank`, `-p/--port` and `-n/--dataset_name`; the dataset name is ignored. Edit the config to change anything else. It reads `Times/` like the other trainer; samples without it are taken as `thermal_dt` (in the config) seconds per frame. An epoch runs `num_train_imgs // batch_size + 1` iterations, or one pass over the training set if that is shorter. `python tools/generate_synthetic_data.py --n-train 1000 --n-test 200 --height 480 --width 640 --frames 8` writes a set of the configured size to `datasets/HiddenFruits`. Checkpoints are written during Stage 2 only, and a run keeps only its best epoch (`epoch-<N>.pth`, with `epoch-last.pth` linked to it); `--continue <checkpoint>` resumes from one, skipping Stage 1. Runs share one log folder, so move or delete old checkpoints before starting a new run without `--continue`. The checkpoint records the `--ablate_alpha` / `--ablate_k` setting, and a resume with different flags is refused. The `v1_small` backbone loads its ImageNet weights from `pretrained/vmamba/vssmsmall_dp03_ckpt_epoch_238.pth`, or from the file set as `pretrained_model` in the config; a new run stops if the file is missing, unless `--random_backbone` is given. With both ablation flags Stage 1 is skipped, and Stage 2 has as many epochs as otherwise. Unlike `tools/train_synthetic.py`, `train.py` can use several GPUs. `batch_size` in the config is then the batch size of each process, not the total, and BatchNorm statistics are computed per process; the log says so at the start. `sync_bn = True` in the config computes them over all processes with SyncBatchNorm. It needs CUDA, has no effect with one process, and leaves the names and shapes of the weights in a checkpoint as they are; training with it has not been tested. The logged loss values are averages over the processes.

`train.py` selects its best epoch on `val_source` in the config, by default the dataset's `val.txt` if it exists, and then scores that checkpoint once on `eval_source` (`test.txt`), logged as `Test mIoU:`. Without a validation list, `eval_source` selects the epoch, its score is biased upwards, and the log warns about it. The configured `seed` also seeds NumPy and Python's `random`; with several processes each one adds its local rank.

```bash
# Single GPU
python train.py --devices 0

# Resume from the checkpoint train.py kept (the best epoch so far)
python train.py --devices 0 \
    --continue logs/HiddenFruits_v1_small_task2_physics/checkpoint/epoch-last.pth

# Multi-GPU distributed training
python -m torch.distributed.launch --nproc_per_node=4 train.py --devices 0,1,2,3
```

### Run All IJCV Experiments (automated)

```bash
# IJCV experiments: data preparation, evaluation, multi-seed training,
# temporal ablation, V1 baselines (about 67 hours on one GPU, as estimated in the script)
bash scripts/run_ijcv_all.sh

# Parts of it
bash scripts/run_ijcv_all.sh phase1         # evaluation only
bash scripts/run_ijcv_multiseed_flir.sh     # Multi-seed (42,43,44) on FLIR
bash scripts/run_ijcv_temporal_ablation.sh  # T=1,2,4,8 ablation (T=1,2,4 on FLIR)

# Not part of run_ijcv_all.sh
bash scripts/run_real.sh check pvc          # Real recordings, see the next section
bash scripts/run_all_full_res.sh            # KFuji (VMamba); HeatPulse, Passive and FLIR (stub)
bash scripts/run_ablations.sh               # PhysicsEncoder ablations: constant α, constant k
bash scripts/run_scale_aware_pde.sh         # Heat-pulse and KFuji with and without
                                            # --scale-aware-pde (3 seeds each); compares the
                                            # heat-pulse α maps with the truth
bash scripts/run_all_phases.sh              # HiddenFruits_Real: zero-shot evaluation, T=8 runs
                                            # (3 seeds), temporal and pre-training ablations,
                                            # transfer to FLIR Person and KFuji
```

The scripts depend on datasets and checkpoints that other commands produce. Each one checks its inputs, lists those that are missing and stops; `SKIP_PREFLIGHT=1` turns this into a warning. `run_ijcv_all.sh` checks only the inputs it reads itself: the scripts it calls check their own when they start. If one of them stops or fails, `run_ijcv_all.sh` goes on with the next step, lists the failed steps at the end and exits with code 1. The inputs of every script, where each comes from, and the environment variables that select the interpreter and GPUs are listed in [Experiment scripts](HiddenObjectv2/README.md#experiment-scripts).

- Phase 1 of `run_ijcv_all.sh` evaluates FLIR checkpoints at paths that no released script writes. Set `PERSON_CKPT` and `VEHICLE_CKPT` to your own, for example those from `run_ijcv_multiseed_flir.sh`.
- `run_all_phases.sh` trains the reference runs `logs/hiddenfruit_real_seed42`, `43` and `44` unless they exist. A seed folder is kept when its `train.log` shows a completed run or when it holds `ckpt/best.pth`; any other seed folder is deleted and retrained.

### Runs on Real Recordings

Most results of this project come from generated scenes, or from thermal frames that were simulated from the label. `scripts/run_real.sh` trains and compares models on two sets that a thermal camera recorded:

| Set | What it is | Question |
|-----|------------|----------|
| `pvc` | PVC-Infrared: 19 PVC plates with defects at several depths under the surface, heated by one flash, 3 minutes each (public) | Do 8 frames help over the best single one? Does their order matter? Does the physics loss help? |
| `citrus` | HiddenFruits_Real: 8 clips of a potted citrus tree, filmed by hand with a FLIR One thermal camera | Does thermal data add anything to RGB? Exploratory |

**Status: prepared, not run.** The data preparation, the rules without a network and the whole chain of steps were tested on the real files, on a CPU with tiny images. No training at full size has been made, and nothing here was tested on a GPU.

```bash
mkdir -p datasets/raw

# PVC-Infrared, 3 GB, no account needed
curl -L -o datasets/raw/irtpvc.zip https://www.kaggle.com/api/v1/datasets/download/ziangwei/irtpvc

bash scripts/run_real.sh prepare   pvc datasets/raw/irtpvc.zip   # → datasets/PVC_Infrared, 1 minute
bash scripts/run_real.sh check     pvc         # GPU, disk space, data, folds, options
bash scripts/run_real.sh baselines pvc         # rules without a network (CPU, 1 minute)
bash scripts/run_real.sh pilot     pvc         # 4 epochs of each kind of run: memory, projected hours
bash scripts/run_real.sh full      pvc quick   # 3 runs: a first impression, no verdict
bash scripts/run_real.sh full      pvc tune    # 6 runs: chooses the learning rate
bash scripts/run_real.sh full      pvc split   # 12 runs: the published split
bash scripts/run_real.sh full      pvc folds   # 60 runs: the other 5 folds
bash scripts/run_real.sh summary   pvc         # tables; verdicts once "split" and "folds" are complete
```

Two more tiers are optional and give no verdicts: `features` (54 runs, the `features` encoder at full resolution) and `border` (18 runs, `--border-aware-pde`).

PVC-Infrared is published under CC BY 4.0, and its page adds "for academic and research use only". Please cite its [paper](https://doi.org/10.3390/app13052901).

For `citrus`, put `HiddenFruits_Real.zip` from the [data folder](#hiddenfruits-datasets-our-data-provided-separately) into `datasets/raw/`. The tiers are different, and no learning rate is tuned:

```bash
bash scripts/run_real.sh prepare   citrus datasets/raw/HiddenFruits_Real.zip   # → datasets/HiddenFruits_Real8
bash scripts/run_real.sh check     citrus
bash scripts/run_real.sh baselines citrus
bash scripts/run_real.sh pilot     citrus
bash scripts/run_real.sh full      citrus arms      # 64 runs
bash scripts/run_real.sh full      citrus physics   # 16 runs
bash scripts/run_real.sh summary   citrus
```

The citrus runs need the VMamba weights and, by estimate, a GPU with 16 GB. The PVC runs should fit into 8 GB.

- **Time.** The pilot measures it on your GPU. Scaled from the FLIR runs of this project, one run of either set may take about 15 minutes, so about 20 hours for the verdicts on PVC. This is a guess. On a large GPU, `JOBS_PER_GPU=3` trains three models at once.
- **Stopping is safe.** Finished runs are kept, and the same command continues with the rest. An interrupted run starts again from its beginning.
- **Do not change the code between the runs.** Each run stores its git commit, and the summary gives no verdicts from runs of different commits. `summary pvc --allow-mixed-code` overrides this, for changes that cannot affect a training. Runs on data that was prepared anew are refused.
- **Try the chain first** with `SMOKE=1 bash scripts/run_real.sh full pvc quick`, which needs no GPU. Its scores mean nothing.

**Arms.** The arms of one set share folds and seeds and differ only as listed. The PVC arms use the `stub` backbone, because that set has no RGB images.

| Arm | Input and loss | Comparison |
|-----|----------------|------------|
| D0 | 8 frames in order, `factored3d` encoder at half resolution, no physics loss | with the pixel regression below |
| D5 | the best single frame, 31 s after the flash | D0 − D5, **time** |
| D1 | the 8 frames shuffled, a fixed order for each sample | D0 − D1, **order** |
| D3 | D0 with the physics loss, 100 epochs of Stage 1 first | D3 − D0, **physics** |
| D4 | D3 with `--border-aware-pde` | D4 − D3, no verdict: the flag changes the training of k at object borders, takes the physics loss only on images that were not rescaled, and lowers the Stage 1 learning rate |
| P0, P5, P1 | as D0, D5, D1 with the `features` encoder at full resolution | no verdict, see below |
| C1, C5, C2, C3, C4 | citrus: RGB only, thermal only, RGB + mean frame, RGB + 8 frames, C3 with the physics loss; `features` encoder | C3 − C1 and C3 − colour regression |

What each comparison can show:

- **Time:** whether this network, given the 8 frames themselves, finds the defects better than from the best single frame.
- **Order:** whether a gain needs the frames in their order. The backbone sees only their mean, which shuffling does not change, so this is a lower limit.
- **Physics:** whether this physics loss with its Stage 1 changes the segmentation. It is not a test of physics-informed learning in general.
- **`features` arms:** only what the five fixed maps of that encoder are worth. The network gets these maps and the mean frame but no single frame, so it loses the best frame when it gets eight. A pixel regression on exactly these inputs reaches 0.497, on the 8 frames 0.545. "P0 is no better than P5" would therefore not mean that time is useless.

**What counts as a result** was fixed before any run, in `tools/summarize_real.py`:

- **PVC:** the unit is the plate (19), scored when it is in the test fold and averaged over 3 seeds. "Helps" or "hurts" needs p < 0.05 in a sign-flip test over the plates, corrected for the three comparisons, and a mean difference of at least 0.03 object IoU. Anything else is "inconclusive", which does not mean "no effect". Plates of one fold share their networks, so the differences are also printed per fold.
- **Citrus:** the unit is the clip (8), not the window. "Beats" needs 7 of the 8 clips and an interval above 0.
- The learning rate is the only tuned setting. It is chosen with D0 and D5 on the validation plates of fold 0, which are the test plates of fold 1. The `features` arms use the same value without a search of their own.

**The bar without a network** (`tools/real_baselines.py`, fitted on the training list of each fold, mean object IoU over plates or clips):

| Set | Rule | Object IoU |
|-----|------|-----------|
| PVC | one threshold on the best single frame | 0.485 |
| PVC | logistic regression per pixel, 8 frames | 0.545 |
| PVC | the same at half resolution, as in D0 to D4 | 0.549 |
| PVC | logistic regression per pixel, mean of the 8 frames | 0.262 |
| Citrus | one threshold on the mean frame | 0.050 |
| Citrus | a disc at the mean fruit position of the 6 training clips | 0.122 |
| Citrus | logistic regression per pixel on colour | 0.221 |

If D0 stays below 0.549, the network adds nothing over looking at each pixel alone. All scores are taken at full resolution.

**Limits.**

- **PVC values are camera counts**, not degrees: (count − count before the flash) / 100. The RGB input is a grey image.
- **The physics loss does not describe a flash-heated plate well.** Heat flows into the depth, so the surface cools roughly like t^(−1/2), while the loss assumes a constant cooling rate k and flow along the surface only. The 8 frames are also far apart. α and k fitted here have no physical meaning.
- **PVC cannot tell the two estimates of the ambient temperature apart** (`--ambient percentile` and `decay`): they agree within 0.01 there.
- **The published split has three test plates.** The authors of the set report an average IoU of 0.722 on them; their input, networks and averaging differ, so the numbers are not directly comparable.
- **PVC says nothing about leaves**, and the citrus set hardly tests "hidden": the fruit is mostly visible in RGB in clips 0, 1, 4 and 7, partly in 2, 3 and 6, barely in 5. It hangs at nearly the same height in all clips.
- **Citrus has 912 windows but 8 scenes.** Neighbouring windows share 7 of 8 frames; the preparation keeps 15 separate ones per clip. The camera is held by hand, and the median temperature of the image drifts by about 2 °C within a clip, so a gain from 8 frames can come from motion or drift. The time between frames is not recorded; `--thermal-dt 2.5` is nominal.
- **The citrus thermal frames are coarser than their size.** They are stored at 480×360, but each is a 160×120 image enlarged three times.
- With batch 4 and 12 or 13 training plates, an incomplete last batch of an epoch is dropped. This is the same for all arms. Runs on a GPU are not repeatable to the last digit.

---

## Checks Before Trusting a Result

A high score supports the method only if a trivial rule cannot reach it. Run the suite on every dataset, and on every checkpoint you report:

```bash
# Dataset alone: how far does one threshold get? (CPU)
bash scripts/run_sanity_suite.sh datasets/HiddenFruits_HeatPulse

# Dataset and checkpoint: does the model beat the threshold, and does it use time?
bash scripts/run_sanity_suite.sh datasets/HiddenFruits_HeatPulse \
    logs/compare_heat_pulse_full/ckpt/best.pth
```

It prints one summary with four checks and writes the details to `logs/sanity/<dataset>/`. The limits are conventions; the header of the script explains them and how to change them.

| Check | It fails when | What a failure means |
|-------|---------------|----------------------|
| DATASET | One threshold, chosen on the training labels, reaches 90% object IoU | The data is solved without learning. It cannot support a claim about learned physics |
| MODEL | The model is less than 5 points of object IoU above that threshold | Do not use this dataset as evidence for the model |
| FRAME ORDER | Neither reversing nor shuffling the frames costs 1 point | The result does not depend on frame order. A `per_frame` model always fails |
| TIME | Replacing every frame by the average frame costs less than 1 point | The model needs one average frame, not thermal dynamics |

- **Threshold baselines** (`tools/eval_trivial_baseline.py --extended`) try label-free signals: the first, last and mean frame minus the image median, the same after a blur, and first minus last. The threshold is chosen on the training labels (a fair competitor) and on the test labels (an upper bound).
- **Time controls** (`tools/eval_time_controls.py`) change the frames of a trained model at test time. A drop shows that the model is sensitive to time, not that time makes it better. For that, train again with `--time-mode shuffle` and `--time-mode repeat_mean` and compare several seeds.
- **Report the object IoU.** mIoU averages in the background: with 2% object pixels, a model that finds nothing still scores 49% mIoU.
- **Check what a file contains** before comparing checkpoints. `tools/inspect_checkpoint.py` prints the stored settings and scores, the encoder type, whether temporal PCAF weights are present, and the value of the gate scalar γ:

```bash
python tools/inspect_checkpoint.py logs/compare_heat_pulse_full/ckpt/best.pth
```

### Fitted α and k against the Simulated Values

`tools/eval_physics_maps.py` compares the α and k maps of a checkpoint with the ones the synthetic generator used (`Truth/`). It needs no segmentation, so it also accepts Stage 1 checkpoints and the `physics_encoder.pth` of `tools/pretrain_physics_unlabeled.py`:

```bash
python tools/eval_physics_maps.py --ckpt logs/compare_heat_pulse_full/ckpt/best.pth \
    --data-dir datasets/HiddenFruits_HeatPulse --scales 0.75 1 1.25 \
    --out-json logs/physics_maps_heat_pulse.json
```

**Reading it.** Every ratio is the median of value / true; the column "within x2" gives the share of the pixels between half and twice the truth. Three comparisons answer three questions:

| Compare the model's ratio with | Question |
|--------------------------------|----------|
| 1 | Are the maps physically right? |
| "loss optimum": the positive maps, one α and one k per pixel, that minimise the physics loss of the image (the equation plus 0.01 times the smoothness term) | Has the encoder learned what its physics loss asks for? This is a target, not a bound: it is computed per whole image, while one network is trained on crops at mixed scales and, in Stage 2, for the segmentation too |
| "fit": one α and one k for all objects of an image and one of each for its background, from the equation alone, without smoothing | What do the frames determine at all? |

- **α can be learned only near object borders.** Each object and the background start at one temperature, so away from the borders the Laplacian is zero but for sensor noise, and any α fits the heat equation. The tool scores α separately within 3 pixels of a border (`--band`) and elsewhere. k is scored over all pixels.
- **The column "informative"** says `yes` where the fit comes within a factor of 2 on at least half of the pixels, with that share beside it. `NO` means that a factor of 2 is too strict a test for the model there, not that any value is right: a ratio far from the fit still shows an error. It is always `NO` for α away from borders. α of the background near borders sits on the threshold: 38% to 54% on sets of 20 to 50 scenes, 29% to 67% on sets of 15. With the true ambient temperature the share is about 80% or more, so there the `NO` comes from the ambient estimate of the loss, not from the frames. (All of this is for a checkpoint trained with `--ambient percentile`.)
- **A model that learned its loss perfectly would not reach 1.** The smoothness term pulls α across the borders where it is scored. On 50 heat-pulse scenes (120×160, 4 frames, default noise) the loss optimum for α near borders, against the fit:

  | Scale | Objects: optimum, source px | Objects: optimum, rescaled px | Objects: fit | Background: optimum, source px | Background: optimum, rescaled px |
  |-------|------|------|------|------|------|
  | 0.75 | 6.22 | 4.44 | 1.29 | 0.39 | 0.47 |
  | 1 | 2.41 | 2.41 | 1.04 | 0.33 | 0.33 |
  | 1.25 | 2.29 | 2.69 | 0.90 | 0.30 | 0.23 |

  These are for `--ambient percentile`, and they are medians: at scale 1 only 27% of the object pixels and 28% of the background pixels of the optimum are within a factor of 2 of the truth. The level differs strongly between small sets. At scale 1 the optimum was 2.1 to 2.7 for objects and 0.33 to 0.35 for the background on three sets of 20 scenes, and 1.8 to 3.2 and 0.25 to 0.41 on 17 sets of 6 cut from the same 110 scenes. The object fit was 1.02 to 1.05 on the three sets of 20 and 0.88 to 1.09 on the sets of 6. Compare ratios on one test set only.
- **Units across scales.** "source px" compares α with the true α, the unit a model with `--scale-aware-pde` is trained in; "rescaled px" compares it with the true α times scale², the unit of a model without the option. The physics loss of a model trained with `--border-aware-pde` saw one scale only (files of the first version of that option: all three). A model that had learned its physics loss would follow the loss optimum of its own unit, scale by scale; the short runs tried, all with the earlier initial scale of the output layers (`--legacy-head-init`), do not. Compare the trend across scales only for a model that is close to the optimum at all three. A network that ignores the scale of its input looks constant in "source px", so compare runs with and without the option, over several seeds. At 0.75 and 1.25 the fit fails for the background near borders, so read the objects there.
- **The ambient temperature.** The loss optimum and the fit use the estimate that the loss of the checkpoint used (`--ambient`; the output names it), so they differ between checkpoints trained with different estimates. On the 15 test scenes of the runs below, k of the background is 1.44 times the truth in the fit and 1.75 times in the loss optimum with `percentile`, and 0.98 and 1.06 times with `decay`; α of the background near borders is 0.53 times the truth in the fit with `percentile` and 0.69 times with `decay`, as with the true ambient temperature.
- **Other limits of the fit** (50 heat-pulse scenes at scale 1, `--ambient percentile`):
  - α of the background near borders comes out at about half its value. Without noise and with the true ambient temperature it is about 1.3 times too high, because of the finite time difference. The default sensor noise lowers it to about 0.7, because it is large against the Laplacian left at this frame spacing, and the ambient temperature that the loss estimates lowers it to about 0.5.
  - k of the background comes out about 1.5 times too high (1.5 to 1.6 on sets of 20 to 50 scenes, 1.4 to 1.65 on sets of 15), because the loss takes the 10th percentile of the last frame as the ambient temperature while the background is still cooling. With the true ambient temperature it is right (column "true T_amb"). On 20 scenes with 8 stored frames it was 0.9 times the truth, and 1.1 times when the loader resamples them to 4.
  - In passive scenes the sensor noise leaves only α of the objects near borders usable, in low-contrast scenes no α at all (20 scenes each at scale 1). The loss optimum near borders is 0.42 times the truth for objects and 0.04 times for the background in the passive scenes. In the low-contrast scenes its median is 0 for both: the loss holds at least half of these pixels at the lowest value allowed.
- **Good segmentation says nothing about the maps.** Four short runs (stub, 24 training scenes, 6 + 4 epochs, batch size 4) on one generated set, and the same four with the initial scale of earlier versions (`--legacy-head-init`), scored at scale 1 on the 15 test scenes with `best.pth`. Each map column is the median of model / true:

  | Seed | Start of the output layers | Test mIoU | k, objects | k, background | α near borders, objects | α near borders, background |
  |------|------|------|------|------|------|------|
  | 42 | present | 0.975 | 1.04 | 0.60 | 1.16 | 0.017 |
  | 43 | present | 0.976 | 1.01 | 0.46 | 1.60 | 0.008 |
  | 44 | present | 0.973 | 1.03 | 0.57 | 1.42 | 0.009 |
  | 45 | present | 0.974 | 0.97 | 0.47 | 1.03 | 0.011 |
  | 42 | earlier | 0.976 | 0.00002 | 1.71 | 7.95 | 0.002 |
  | 43 | earlier | 0.905 | 0.79 | 1.59 | 1.24 | 0.008 |
  | 44 | earlier | 0.975 | 0.00002 | 1.60 | 5.82 | 0.0006 |
  | 45 | earlier | 0.976 | 0.00002 | 1.66 | 2.39 | 0.00002 |

  In the four runs with the present start, k of the objects is right (99% or more of the pixels within a factor of 2) and α of the objects near borders is within a factor of 2 on 66% to 91% of the pixels. Two things stay wrong at a test mIoU of 0.97: α of the background near borders is about a hundredth of the truth, so the order of α between the two materials is reversed (rank −0.71 to −0.80), and k of the background is about half the truth, with 50% to 61% of the pixels within a factor of 2. A longer run (seed 42, 20 + 4 epochs at batch size 2, test mIoU 0.991) brought k to 1.08 times the truth for objects and 1.10 for the background, and α of the objects near borders to 0.82; α of the background near borders stayed at 0.003. Rounding differences alone can move the values of a run: a repeat of seed 42 with the earlier start gave a test mIoU of 0.979 and an α near borders of 7.2 times the truth for objects and 0.0014 for the background (7.95 and 0.002 in the table), with k of the objects again at its lower limit; a repeat with the present start gave the same values as in the table. See [Known Faults](#known-faults-documented-but-not-fixed).
- **Why k of the objects sat at its lower limit with the earlier start.** The output layers of the two heads were initialised 8 times larger than now, so the raw maps started tens of units wide. On the first batch the physics loss was 1 300 to 18 000 for seeds 42 to 45, against 52 to 235 with the present start, and the first optimiser step moved the median raw k inside objects to between −16 and −33 (seed 42: from +8 to −21), against −2 to −3 with the present start. At −21 the softplus passes on less than a billionth of the gradient. At the three checkpoints examined (seed 42) the loss asked for a higher k on 96% to 99% of the object pixels, with its lowest value near the true k, but that did not reach the weights; a small slope kept in the backward pass of the softplus alone brought k back. Gradient clipping and the size of the gradient played no part in the first step. Where k is zero, α has to explain the cooling alone: with k at zero in the objects the loss asks for an α 10 times (near borders) to 18 times (inside) too high there, and with k at zero in the strip of background beside them, where it had fallen too, for an α of 0 (3 test scenes, seed 42). The encoder itself can represent the maps: trained on the true maps directly it reached 0.91 to 0.97 times the truth for both maps and both materials.
- **Whether k comes back later is a matter of chance.** With the earlier start it did in one of the four runs above (seed 43, from the third epoch on), and not in the longer run of seed 42 (20 + 4 epochs at batch size 2, test mIoU 0.990), where k of the objects was still at its lower limit and α near borders 9.95 times the truth for objects and 0.003 for the background. With the present start it fell to the limit in one run, in the first two epochs of seed 42 (as scored with the running BatchNorm statistics), and came back in the third. α of the objects is not too high at every checkpoint of a run with k at its limit: at the end of Stage 1 of seed 45 with the earlier start it was 0.0007 times the truth near borders.
- **Why α of the background stays near zero next to objects.** The background beside a hot object takes up heat from it by diffusion and loses it by cooling, and these two nearly cancel. In 45 heat-pulse scenes without sensor noise, α∇²T and k(T − T_amb) are 50 and 58 degrees per second at 1 pixel from an object, 28 and 31 at 2 pixels and 15 and 18 at 3 (root mean square), while ∂T/∂t is 7, 4 and 4. The residual is the small difference of the two large terms, so it tolerates almost no mismatch between α and k: maps whose α and k are off by more than about 3%, 7% and 14% of their values at 1, 2 and 3 pixels, independently of each other, cost more than α = 0 with a low k (15 test scenes). That pair fits because the strip cools at the rate of the object that feeds it. No run brought every pixel of the strip to the truth (for the closest, see `--border-aware-pde` below), so this is the best supported explanation, not a proof.
  - *The network is not that exact, and the loss rewards it for shrinking both maps.* An encoder trained on the true maps has α and k of the strip at 0.92 and 0.96 times the truth, but is off by about 20% pixel by pixel. Its squared residual there is 51 on the 15 test scenes; the best single pair of values for all of them has 10.6, at α 0.05 and k 0.16 times the truth. Stage 1 started from those weights fell to α 0.10 to 0.11 and k 0.18 to 0.21 times the truth in 36 steps (two runs with different random streams), on frames without noise, with the true ambient temperature and without rescaling, while the squared residual of the strip fell from 51 to 10.5. With one background material in all scenes and the BatchNorm statistics held fixed, which removes two sources of error, the same 36 steps left the strip at 0.44 and 0.43 (one seed).
  - *Sensor noise, the smoothness term, the ambient estimate and the random rescaling are not needed for it.* Training from the usual start on the same scenes without noise left α and k of the strip at 0.042 and 0.12 times the truth, against 0.040 and 0.10 with noise (seed 42; 0.026 and 0.10 both ways for seed 43). Without the smoothness term they were 0.040 and 0.10, without rescaling 0.036 and 0.08, with the true ambient temperature 0.025 and 0.004 (36 steps, one seed each; these runs end near their starting α, so the runs from the true maps above are the stronger evidence. Those runs kept the smoothness term, so for it there is only the short run). All four do lower what the loss favours for maps that are exact: one factor on the true α of each scene and one on its true k fit the strip best at 1.26 and 1.20 without noise, at 0.81 and 0.81 with the default noise, and at 0.60 and 0.67 with the ambient estimate of the loss as well; the smoothness term lowers α further; and over the mix of the three training scales the best factor on α at 1 pixel falls from above 1 to 0.04, without noise.
  - *In longer runs k of the strip falls below the k of the objects.* At the end of the plain 20 + 4 epoch runs in the table below it is 0.09 to 0.11 times the truth at 1 pixel, 0.015 to 0.021 at 2 and below 0.001 at 3, where α is 0.001 times the truth or less.
- **`--border-aware-pde` changes five things, for that strip.** Where diffusion heats a pixel (the sum of ∇²T · (T − T_amb) over the interior frames is positive), k receives the gradient of the residual that the best α ≥ 0 of the pixel would leave, so an α that is off balance no longer pushes k down there; elsewhere k is trained on the plain residual, and the value of the loss and the gradient of α stay as they are. A term holds k level except across sharp temperature steps (weight 30; at a step of 2 degrees its weight has fallen to 0.37), which pulls k of the strip towards that of the background beyond it. The physics loss takes only samples that training did not rescale: Stage 1 does not rescale, and Stage 2 leaves the rescaled samples of a batch out of the physics term, not out of its other losses. Stage 1 starts at 6 × `--lr` instead of 2 × `--lr`. And the ambient temperature is estimated by `--ambient decay` (the reasons follow below). Runs with and without the option (stub, the 24 training scenes of the table above, batch size 2; `best.pth`, selected on 6 validation scenes, scored at scale 1 on the 15 test scenes; medians of model / true):

  | Seed | Physics loss | Epochs | Test mIoU | k, objects | k, background | α near borders, objects | α near borders, background | α of the background at 1 / 2 / 3 px | k of the background at 1 / 2 / 3 px |
  |------|------|------|------|------|------|------|------|------|------|
  | 42 | plain | 20 + 4 | 0.991 | 1.08 | 1.10 | 0.82 | 0.003 | 0.008 / 0.002 / 0.001 | 0.10 / 0.017 / 0.0006 |
  | 43 | plain | 20 + 4 | 0.987 | 0.99 | 1.05 | 0.87 | 0.001 | 0.006 / 0.0009 / 0.0003 | 0.09 / 0.015 / 0.0008 |
  | 44 | plain | 20 + 4 | 0.988 | 1.11 | 1.01 | 1.08 | 0.003 | 0.014 / 0.002 / 0.001 | 0.11 / 0.021 / 0.0002 |
  | 42 | `--border-aware-pde` | 20 + 4 | 0.989 | 1.06 | 0.91 | 1.34 | 0.62 | 0.11 / 0.65 / 0.85 | 0.22 / 0.67 / 0.93 |
  | 43 | `--border-aware-pde` | 20 + 4 | 0.988 | 1.09 | 0.90 | 0.41 | 0.35 | 0.07 / 0.35 / 0.52 | 0.15 / 0.43 / 0.82 |
  | 44 | `--border-aware-pde` | 20 + 4 | 0.987 | 1.12 | 0.90 | 1.04 | 0.66 | 0.14 / 0.66 / 0.82 | 0.28 / 0.70 / 0.91 |
  | 45 | `--border-aware-pde` | 20 + 4 | 0.989 | 1.01 | 0.89 | 0.94 | 0.58 | 0.10 / 0.58 / 0.74 | 0.21 / 0.64 / 0.88 |
  | 46 | `--border-aware-pde` | 20 + 4 | 0.987 | 1.05 | 0.91 | 0.76 | 0.56 | 0.12 / 0.57 / 0.74 | 0.23 / 0.63 / 0.88 |
  | 42 | `--border-aware-pde` | 60 + 4 | 0.992 | 1.11 | 0.93 | 1.24 | 0.76 | 0.21 / 0.81 / 0.86 | 0.33 / 0.84 / 0.93 |
  | 43 | `--border-aware-pde` | 60 + 4 | 0.986 | 1.03 | 0.91 | 0.75 | 0.71 | 0.19 / 0.72 / 0.83 | 0.30 / 0.80 / 0.93 |

  The plain runs used `--ambient percentile`, the default without the option, so the rows differ in the ambient estimate too. Give both runs the same `--ambient` to see the effect of the rest of the option alone.
  - *What it gains.* At 20 + 4 epochs α of the background near borders is 0.35 to 0.66 times the truth instead of 0.001 to 0.003, with 22% to 61% of those pixels within a factor of 2 (none without the option), and its median is above that of the objects again: the rank agreement of α near borders is 0.69 to 0.82, against −0.78 to −0.82 without the option (0.92 is the most a map can reach there). With a Stage 1 of 60 epochs it is 0.76 and 0.71 times the truth, with 68% and 65% of those pixels within a factor of 2, and the rank agreement is 0.78 and 0.81. No plain run of 60 + 4 epochs was made, so how much of the difference between 20 and 60 epochs the option accounts for is not known. k of the background is 0.89 to 0.95 times the truth in all runs, against 1.01 to 1.10 in the plain runs, so its median is no better than there; 91% to 94% of its pixels are within a factor of 2. The test mIoU is about the same as in the plain runs: 0.989, 0.988 and 0.987 against 0.991, 0.987 and 0.988 at 20 + 4 epochs (seeds 42 to 44). Use a Stage 1 of 60 epochs on a set of this size if the maps matter.
  - *What stays wrong.* α and k of the strip are too low, also after a Stage 1 of 60 epochs. α of the objects near borders differs between seeds: 0.41 to 1.34 times the truth at 20 + 4 epochs and 0.59 to 1.24 in eight runs with a Stage 1 of 60, against 0.82 to 1.08 without the option. The pixel at the object is improved, not fixed: at 20 + 4 epochs its α is 0.07 to 0.14 times the truth and its k 0.15 to 0.28, and at the end of a 60-epoch Stage 1 α is 0.19 and 0.20 and k 0.32 and 0.31 (seeds 42 and 43). From those two checkpoints, eight runs that differ in the random draws of Stage 2 (order, rescaling and mirroring of the samples) ended at an α of 0.17 to 0.21 (mean 0.19) and a k of 0.30 to 0.33 (mean 0.32). The two 60 + 4 rows of the table are two of them.
  - *Why the ambient temperature is estimated from the cooling.* The 10th percentile of the last frame is 0.3 to 1.5 degrees too high on the 15 test scenes, because their background is still cooling. The loss then asks for a k of the background that is too high (1.75 times the truth in the loss optimum). `--ambient decay` fits T_amb + A · exp(−kt) to the mean of the coolest tenth of the pixels. All 45 scenes of the set use that fit, and it is at most 0.06 degrees off. The two estimates in training (five seeds at 20 + 4 epochs; eight runs with a Stage 1 of 60, two seeds; mean and range):

    | Epochs | Ambient estimate | k, background | α near borders, background | α near borders, objects | k, objects | α of the pixel at the object | Test mIoU |
    |------|------|------|------|------|------|------|------|
    | 20 + 4 | `percentile` (fourth version) | 1.45 (1.43 to 1.48) | 0.67 (0.51 to 0.83) | 0.87 (0.63 to 1.19) | 1.12 (1.08 to 1.16) | 0.13 (0.08 to 0.24) | 0.990 (0.988 to 0.992) |
    | 20 + 4 | `decay` (now) | 0.90 (0.89 to 0.91) | 0.55 (0.35 to 0.66) | 0.90 (0.41 to 1.34) | 1.07 (1.01 to 1.12) | 0.11 (0.07 to 0.14) | 0.988 (0.987 to 0.989) |
    | 60 + 4 | `percentile` (fourth version) | 1.62 (1.58 to 1.66) | 1.02 (0.96 to 1.08) | 1.16 (0.99 to 1.29) | 1.10 (1.07 to 1.14) | 0.25 (0.23 to 0.29) | 0.988 (0.982 to 0.994) |
    | 60 + 4 | `decay` (now) | 0.92 (0.90 to 0.95) | 0.71 (0.65 to 0.76) | 0.92 (0.59 to 1.24) | 1.07 (1.03 to 1.11) | 0.19 (0.17 to 0.21) | 0.990 (0.986 to 0.992) |

    k of the background is right to about a tenth. α of the background next to objects is lower than before and further from the truth, after a short Stage 1 (0.55 against 0.67 times) and after a long one (0.71 against 1.02). The value near 1 there was probably partly two errors that cancelled: a k that was too high, which the added term carries into the strip, and a network that stops short of what its loss asks for (see the next bullet). At 20 + 4 epochs the test mIoU was lower with `decay` for all five seeds, by 0.0003 to 0.0035; with the longer Stage 1 it was higher in five of the eight pairs.
  - *Why the strip stays too low.* An earlier version of this file blamed the sensor noise: the loss of the option would ask for half of the true α there. That was wrong; the calculation had left out the term that holds k level. With the whole loss, solved without a network on two sets of ten generated heat-pulse scenes, α at 1, 2 and 3 pixels from the objects is 1.07, 1.05 and 1.01 times the truth in one set and 1.07, 1.08 and 1.03 in the other, with k at 1.03 to 1.04 times. Without sensor noise it is 0.04 to 0.09 higher. So the loss asks for about the right values, and the networks stop far below them. The likely reason: beside an object ∇²T and T − T_amb fall off almost in proportion, so an α and a k that are both too low leave nearly the same residual as the true ones, and little pushes a network to correct them. With the true maps the loss of the option is 3.7 (median of ten scenes). It is 3.9 with the pixel at the object at 0.19 times the true α and 0.32 times the true k, about where a Stage 1 of 60 epochs ends, but 13.9 if only α is that low and 12.4 if only k is. A network is also slow to resolve the pixel at the object: one trained for 20 epochs on the true maps instead of the physics loss had α at 0.41 times the truth there, and at 0.75 over the strip (seed 42).
  - *What was tried against it and is not in the code.* Letting the added term act at full weight wherever diffusion heats both pixels, up to the edge of the object, made α of the strip worse: 0.22 and 0.13 times the truth after a Stage 1 of 20 epochs, against 0.58 and 0.35 with the option as it is (seeds 42 and 43). Taking the temperature steps from the first frame changed little (0.61, seed 42). A third change did raise α of the strip. It fitted α at the pixels beside a temperature edge with the k of the level ground on the same side of the edge and drew k towards that value, with a limit on the influence of large errors. Stage 1 was at 2 × `--lr`, because earlier forms of the change at 3 × `--lr` or more drove α of the objects near their borders to zero or close to it for at least one seed. After 20 + 4 epochs (seeds 42 to 45; mean and range):

    | | α near borders, background | α of the pixel at the object | α near borders, objects | k, background | Test mIoU |
    |------|------|------|------|------|------|
    | the option as it is | 0.55 (0.35 to 0.66) | 0.11 (0.07 to 0.14) | 0.93 (0.41 to 1.34) | 0.90 (0.89 to 0.91) | 0.988 (0.987 to 0.989) |
    | with the third change | 0.73 (0.68 to 0.82) | 0.71 (0.67 to 0.80) | 0.91 (0.46 to 1.37) | 0.81 (0.76 to 0.86) | 0.986 (0.980 to 0.993) |

    It was not adopted: k of the background moved away from the truth for all four seeds and the test mIoU fell for three of them, by 0.001 to 0.007. It missed limits that had been fixed before the runs. A Stage 1 of 60 epochs was therefore not run with this form. Two runs that took a 60-epoch Stage 1 from an earlier, slightly different form (seeds 42 and 43) ended with α of the strip at 0.84 and 0.82 times the truth, k of the background at 0.89 and 0.90 and a test mIoU of 0.985 and 0.988; the option as it is gives 0.71, 0.92 and 0.990 on average at that length.
  - *Why only with this option.* Without `--border-aware-pde` the new estimate did not bring k of the background closer to the truth: it went from 1.10 to 0.89 times for seed 42, as far off on the other side, and from 1.05 to 0.80 times for seed 43 (20 + 4 epochs), with a test mIoU of 0.989 and 0.990 against 0.991 and 0.987. Trained with the plain loss, k of the background ends below the value that the loss asks for, and the ambient temperature that is too high made up for that. α of the strip stayed near zero (0.008 and 0.004). `--ambient decay` can be given there too.
  - *Where `--ambient decay` is weak.* It was checked on generated scenes only; no real recording was available. On 40 scenes each its largest error was 0.06 degrees for heat-pulse scenes with 4 frames, 0.06 for passive and 0.09 for low-contrast ones, against 2.10, 0.47 and 0.12 for the percentile. With a sensor that drifts upwards by 0.05 degrees per frame it is 0.26 degrees too high (the percentile 1.0). An offset of 0.05 degrees that differs at random from frame to frame gives an error of about 0.3 degrees at the usual cooling rates (at most 1.1 in 30 scenes), and there is little left to gain where the scene cools slowly: where the last frame is still two thirds of the starting difference above ambient the error is 3.0 degrees, against 4.0 for the percentile, and at six sevenths 4.9 against 5.1 (root mean square, calculated for a start 6 degrees above ambient; the estimate was worse than the percentile in at most 0.3% of the draws). With 4 frames the curve has almost as many parameters as there are values, so the fit cannot notice this by itself; what bounds the error is that an estimate further than twice the observed cooling below the last value is not used. It has not been validated on any camera recording: check the maps with both settings before relying on it there. Still images that are repeated as frames, frames in another order (`--time-mode`) and clips of fewer than 3 frames normally get the percentile, so a control run with `--time-mode` then differs from the main run in the kind of estimate as well. With `--ambient percentile` in both the kind is the same, but not the value: it comes from the last frame that the loader returns, which the control changes.
  - *Why Stage 1 starts at a higher rate.* All runs from here to the end of this list used `--ambient percentile`. At 2 × `--lr` a Stage 1 of 20 epochs (240 steps) ended with α and k of the strip still far too low. The falling rate held them back, not only the number of steps: at the same step 240, with the same seed and data, α of the strip was 0.67 and 0.33 times the truth in runs of 60 epochs, whose rate was then still at three quarters of its start, and 0.25 and 0.12 in runs of 20, whose rate had fallen to a twentieth (seeds 42 and 43). Stage 1 runs of 20 epochs with one change each, α of the strip in times the truth:

    | Stage 1 rate | Seed 42 | Seed 43 | Seed 44 |
    |------|------|------|------|
    | 2 × `--lr` | 0.25 | 0.12 | 0.23 |
    | 2 × `--lr`, level for three quarters of the epochs | 0.48 | 0.26 | not run |
    | 2 × `--lr`, 8 × `--lr` for the output layers of the α and k heads | 0.52 | 0.49 | not run |
    | 4 × `--lr` | 0.59 | 0.15 | not run |
    | 6 × `--lr` (chosen) | 0.74 | 0.53 | 0.62 |
    | 10 × `--lr` | 0.88 | not run | not run |

    At 10 × `--lr` the training loss jumped from 16 to 55 for one epoch. If the loss jumps on other data, lower `--stage1-lr`. After a Stage 1 of 60 epochs and Stage 2 (eight runs at each rate, two seeds; mean and range):

    | Stage 1 rate | α near borders, background | α near borders, objects | k, background | α of the pixel at the object | k of that pixel | Test mIoU |
    |------|------|------|------|------|------|------|
    | 2 × `--lr` (third version) | 0.88 (0.68 to 1.01) | 1.20 (0.90 to 1.47) | 1.45 (1.40 to 1.51) | 0.30 (0.15 to 0.52) | 0.49 (0.31 to 0.72) | 0.989 (0.984 to 0.992) |
    | 6 × `--lr` (fourth version) | 1.02 (0.96 to 1.08) | 1.16 (0.99 to 1.29) | 1.62 (1.58 to 1.66) | 0.25 (0.23 to 0.29) | 0.41 (0.38 to 0.45) | 0.988 (0.982 to 0.994) |

    The maps of the runs differ less at the higher rate, the test mIoU does not. It costs a little at the pixel at the object, and k of the background ends further above the truth. While the rate is high α of the objects can fall for a time: to 0.12 times the truth at epoch 20 of one 60-epoch run, which ended Stage 1 at 1.07. All training runs in the bullets below had Stage 1 at 2 × `--lr`.
  - *Why k is decoupled from α only where diffusion heats a pixel.* The first two versions of the option did it at every pixel, and in the second α of the objects near borders was 1.6 to 1.9 times the truth. In Stage 1 runs of 20 epochs (seed 42, with rescaled samples in the loss) α and k of the second pixel inside the objects were 4.3 and 0.70 times the truth with only the decoupling at every pixel, 1.1 and 1.05 with only the added term, 1.7 and 1.01 with both, and 1.0 and 1.12 with neither. Beside an object the two terms of the equation work against each other and the decoupling is needed; inside a hot object both cool the pixel, and it is not. The likely reason, not a proven one: inside an object the Laplacian is small from the second pixel on, and at the second pixel a k that is 1% too low raises the α that the equation asks for by 0.1 to 0.15 times the truth (0.03 at the third). With the decoupling a larger α hides such a k, while a k that is too high stays visible, because the best α stops at 0, so a network that gives objects of different k nearly the same value tends to a lower one. At the second pixel k was 0.81 times (only the decoupling) and 0.96 times (both changes) the k that the frames ask for with the ambient estimate of the loss, but in one of two 60-epoch runs α was too high with k only 1% below it. Leaving out the smoothness term, or giving the loss the true ambient temperature, did not lower α of the objects (Stage 1 continued for 10 epochs with k decoupled at every pixel, two seeds).
  - *What that changes.* With a Stage 1 of 60 epochs at 2 × `--lr`, seeds 42 and 43, eight runs of each version after Stage 2 (medians of model / true; mean over the runs and range):

    | k decoupled | α near borders, objects | k, objects | α near borders, background | α of the pixel at the object | Test mIoU |
    |------|------|------|------|------|------|
    | at every pixel (second version) | 1.78 (1.65 to 1.92) | 1.04 (0.98 to 1.12) | 0.93 (0.72 to 1.09) | 0.35 (0.13 to 0.55) | 0.991 (0.986 to 0.993) |
    | where diffusion heats it (third version) | 1.20 (0.90 to 1.47) | 1.09 (1.03 to 1.16) | 0.88 (0.68 to 1.01) | 0.30 (0.15 to 0.52) | 0.989 (0.984 to 0.992) |

    The excess of α inside the objects is smaller, not gone, and single runs end on either side of the truth. Away from borders α of the objects is 0.87 to 1.80 times the truth in these runs (mean 1.29), against 1.23 to 1.91 (mean 1.56) in the second version. At 20 + 4 epochs the change cost some of the gain beside the objects: α of the background near borders was 0.35, 0.26 and 0.36 times the truth in the second version (seeds 42, 43 and 44) and 0.23, 0.12 and 0.28 in the third. The higher rate of Stage 1 more than makes up for that.
  - *Neither change to the loss does it alone.* Stage 1 of seed 42 with only the first ended with α and k of the strip at 0.002 and 0.01 times the truth, with only the second at 0.04 and 0.14, with both at 0.30 and 0.52, and with neither at 0.003 and 0.02 (20 epochs each, with rescaled samples in the loss and k decoupled at every pixel).
  - *Why rescaled samples are left out.* Resizing a frame blends object and background in the pixels at their border, and a pixel that holds more than about 15% (scale 0.75) to 30% (scale 1.25) of an object cools like the object. On frames resized as training resizes them, the squared residual that the best α leaves at the true k of the background is 714 (scale 0.75) and 499 (scale 1.25) on average in the first background pixel, against 2.9 at the stored scale, and it is smallest at 0.15 times the true k, close to the k of the objects, which is 0.08 to 0.15 times that of the background (15 test scenes). The median hardly moves (1.9 and 1.8 against 1.35): 37% and 23% of those pixels carry the error. It needs neither sensor noise nor the ambient estimate (706 and 488 without noise, 789 and 539 with the true ambient temperature as well, against 0.6 at the stored scale), and the pixel size does not enter, because the best α absorbs it. Under those last conditions, shifting an image by half a pixel in both directions at its stored scale produces it too (2 137), while the same scenes simulated directly on the coarser or the finer grid do not show it (0.6). Nearest-neighbour or area resizing and whole-number factors do not avoid it, and nearest-neighbour resizing adds errors further from the border.
  - *What leaving them out changes.* The first version of the option kept rescaled samples in the loss. With a Stage 1 of 60 epochs, compared at the pixel at the object for the same two seeds, both with k decoupled at every pixel and Stage 1 at 2 × `--lr` (after Stage 2: eight runs of each, four random streams per seed):

    | Rescaled samples in the physics loss | α, end of Stage 1 | k, end of Stage 1 | α after Stage 2, mean (range) | k after Stage 2, mean (range) |
    |------|------|------|------|------|
    | yes | 0.25 and 0.14 | 0.35 and 0.26 | 0.22 (0.16 to 0.31) | 0.31 (0.27 to 0.41) |
    | no | 0.42 and 0.44 | 0.56 and 0.57 | 0.35 (0.13 to 0.55) | 0.54 (0.30 to 0.80) |

    The ranges overlap: a single run can end below one with rescaled samples. Over the whole strip the two differ little after Stage 2 (α 0.87 times the truth with rescaled samples and 0.93 without, on average). Runs with a Stage 1 of 20 epochs show no gain. In the 60-epoch pair of seed 42 the run without rescaled samples was behind until epoch 30 (k 0.23 against 0.30) and ahead from epoch 40 (0.48 against 0.27).
  - *Fewer steps of Stage 2 have a physics term.* About one sample in three is not rescaled, so about 56% of the steps have one at batch size 2 (33% at 1, 80% at 4), as the mean over those samples; `pde=` in the log is the mean over those steps, and nan if an epoch had none. Drawing a second, unscaled batch for the physics term in every step was tried as well and is not in the code: a step took about 60% longer with the stub backbone, and α of the pixel at the object did not differ measurably (0.37 against 0.39, means of six runs each, with k decoupled at every pixel; the 0.39 leaves out two of the eight runs above, whose mean is 0.35).
  - *Where the option does not fit.* The added term is in units of k and its scale in degrees, while the residual grows with the square of the temperature contrast. In one low-contrast and one passive generated scene the temperature steps at object borders are too small for the term to spare them (weights of 0.85 and 0.73, against 0.03 or less in heat-pulse scenes), and for a k of 0.5 in the objects and 2 in the background the term at weight 30 is four to five times the squared residual that maps of zero would leave. There it can outweigh the equation and pull k towards one value over the image. This was calculated on one scene of each type; no training was run on such scenes. Use the option for scenes with a contrast of tens of degrees. Frames that were resized when a dataset was prepared, or that are stored at another size than the RGB image, keep blended borders whatever the option does. With images of the crop size, Stage 1 varies them only by mirroring.
  - *Objects that are not the hottest thing around.* An object that is warmer than the ambient estimate but cooler than what surrounds it, or that touches a hotter one, has k decoupled at its rim, so α may come out too high there. Where the temperature is level the sign of ∇²T is that of the noise, and k is decoupled at about half of the pixels. No training was run on scenes with cooler objects.
  - *Not measured:* full-length runs, among them the heat-pulse run of `scripts/run_all_full_res.sh` (which does not use the option; with it, Stage 1 would have about 500 steps), a GPU, VMamba, real data (also not for `--ambient decay`), training on passive or low-contrast scenes, scoring at other scales than 1, other batch sizes, other values of `--lr`, the higher rate of Stage 1 without the option, other weights or scales of the added term, the other two thermal encoders, and the option together with `--use-moco` or `--w-contrast`. `--scale-aware-pde` changes nothing together with the option. `tools/pretrain_physics_unlabeled.py`, `train.py` and `train_privacy.py` do not have the option. For a checkpoint trained with it, `tools/eval_physics_maps.py` notes that its loss optimum is that of the loss without the option, and gives "one scale" as the unit that α was trained in.
- **`--scale-aware-pde` has been looked at only with the earlier start.** In six runs on one set (seed 42, three with and three without the option) α near borders was 7 to 12 times the truth for objects and 0.002 to 0.009 times for the background, and no effect of the option was visible. One pair on another set gave 10.5 times for objects without the option and 3.8 times with it, and about 0.0001 times for the background in both; one pair cannot tell the option from the seed. k of the objects was at its lower limit in all eight. With the present start the option has not been tried.
- **Check a run with the tool,** on a Stage 1 checkpoint and on `best.pth`. A map at its lower limit shows in the column `model` as 1e-05 for k or 1e-08 for α; that is a median, so it appears once half of the pixels of a material are there. The tool needs a generated dataset with `Truth/`; for other data `tools/viz_physics_maps.py` draws the maps without a comparison. Apart from the one pair on another set, all of these training results come from short runs on a CPU with the stub backbone and the `per_frame` encoder on one set of heat-pulse scenes (or copies of it without noise or with one background material), scored at scale 1. With the present start, full-length runs, VMamba, real data, passive and low-contrast scenes, the other two thermal encoders, `--scale-aware-pde` and other scales have not been measured, and `--border-aware-pde` only in the runs described above.
- **Both references use the frames that the loader returns**, as the physics loss does; a note says if they were resampled from more or fewer stored frames.
- **Cost.** The loss optimum takes most of the time. For the three scales it needs about 10 seconds per image at 120×160, and about 1 minute and 2.7 GB of memory at 240×320, on an idle CPU. It was not run on larger images; the tool stops if the machine has too little memory for it. The solver runs on one CPU thread, because on all cores it becomes many times slower when other processes run; the command sets `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1 unless they are set. To change that, set the variable of the library that scipy uses, normally `OPENBLAS_NUM_THREADS`; `MKL_NUM_THREADS` also sets the threads of the encoder on a CPU, which then runs about half as fast. Sequences without sensor noise take minutes per image. The numbers do not depend on the checkpoint: `--references-from first.json` takes them from the `--out-json` file of an earlier call, and stops if that file is for other data or settings; the numbers in it are taken as they stand. `--no-loss-optimum` leaves them out.

### Known Faults, Documented but Not Fixed

**Behaviour of the released runs that is kept by default.** Each has an option that corrects it, for the background next to objects and for the ambient temperature only in part:

| Default behaviour | Correction |
|-------------------|------------|
| The `per_frame` encoder does not use the order of the frames | `--thermal-encoder factored3d` or `features` ([details](#does-the-model-use-time)) |
| Count targets do not follow the crop: the target is the count of the whole image, although the training input is a random crop that may show fewer objects | `--count-follows-crop` in `tools/train_synthetic.py` |
| The physics loss takes a pixel size of 1 although training rescales images at random, so the fitted α changes with the scale | `--scale-aware-pde` in `tools/train_synthetic.py`. It does not arise with `--border-aware-pde`, whose physics loss takes no rescaled sample |
| Next to hot objects the physics loss leaves α of the background near zero and k at a fraction of its value | `--border-aware-pde` in `tools/train_synthetic.py`, for scenes with a strong thermal contrast. A partial correction: in the short runs measured, α of the background within 3 pixels of objects rises to 0.35 to 0.66 times the truth with a Stage 1 of 20 epochs and to 0.65 to 0.76 with 60 (no run without the option has that length), and in the pixel at the object to 0.07 to 0.14 and to 0.17 to 0.21 ([details](#fitted-α-and-k-against-the-simulated-values)) |
| The ambient temperature in the physics loss is the 10th percentile of the last frame, which is too high while the background still cools | `--ambient decay` in `tools/train_synthetic.py`, the default there with `--border-aware-pde`. Without that option it did not bring k of the background closer to the truth in two short runs ([details](#fitted-α-and-k-against-the-simulated-values)) |
| Without a validation list, the test split selects the checkpoint and its score is biased upwards | Build one with `--n-val` (synthetic), `--val-split` (KFuji), `--split-by-video --val-fraction` (FLIR) or `--n-val-trees` (Leave-One-Tree-Out). The trainers use `val.txt` by themselves; the lists of a fold go to `--val-file`, and `train.py` takes `val_source` from its config |
| Without a validation list, `tools/eval_tta.py --sweep` compares its settings on the test split, so choosing one tunes it on the test data | A `val.txt` in the dataset, or `--val-file` |
| `train.py` on several GPUs computes BatchNorm statistics per process | `sync_bn = True` in the config; training with it has not been tested |
| FLIR train and test share videos and frames, and both subsets label every object | `--split-by-video` and `--class-specific-labels` in `tools/prepare_flir_adas_thermal.py` |
| `tools/prepare_kfuji.py` uses the green channel if a sample has no infrared channel | `--strict-ir` |

**Still open.** Training:

- **Training and validation scales differ in `tools/train_synthetic.py`:** training crops the image at its own scale (times 0.75, 1 or 1.25; Stage 1 with `--border-aware-pde` at the stored scale only), while validation and the final test resize the whole image to `--img-h` × `--img-w`. If the images are larger than the crop, objects are smaller at validation than in training. The log gives the factor.
- **`train.py` and `train_privacy.py` have none of `--count-follows-crop`, `--scale-aware-pde`, `--border-aware-pde` and `--ambient`**, although they rescale and crop in the same way and use the same physics loss. Their ambient temperature is the 10th percentile of the last frame. `train_privacy.py --resume` uses a pixel size of 1 without a warning, also for a checkpoint trained with `--scale-aware-pde`.
- **α is not in mm²/s.** With `--scale-aware-pde` it is in pixels² per second of the stored image, because the size of a pixel in the scene is not known. The Laplacian feature of the `features` encoder is per pixel of the rescaled image, with or without the flag.
- **The physics loss is a finite-difference approximation.** It takes differences between stored frames, while the synthetic generator integrates in smaller time steps. The residual at the true parameters is therefore not zero. `tools/eval_physics_maps.py` shows how far the parameters that fit it best are from the true ones. This is a limit of any such loss, not a fault of the generator.
- **Count heads can start at zero:** both end in a ReLU, and a freshly initialised head can output 0 for whole batches, which then give it no gradient. The early count head recovered in all short runs tried, but learns slowly at first. The head in the decoder started at 0 for a whole batch in about 10 to 16 of 100 seeds on small generated sets. It became active again in every run tried with the default settings, mostly within a few training steps, in two runs only after 60 to 70.
- **`--w-contrast` without `--use-moco` gives almost no training signal at batch size 2**, the default. The features end in a BatchNorm layer, so at the start of training the embeddings of the two scenes of a batch are exact opposites, and they stay close to that while the learned offset of that layer and the gate scalar γ are small. When the two views of each scene also agree, the loss is practically 0 and has almost no gradient; the log then shows `contrast=0.0000`. It can be larger at times, for example with the `features` encoder. The flag still changes a seeded run, because the second view draws random numbers and updates the BatchNorm statistics. From batch size 3 on the loss is usually larger, but it varies a lot between batches at 3 or 4. Use a larger batch or `--use-moco`. Also, one of the two embeddings is taken after the count-guided gate and the other before it.
- **`train.py` and `train_privacy.py` leave out the count loss of a whole batch** if one of its samples has no count. `tools/train_synthetic.py` leaves out only that sample.
- **`v1_train.py`** selects its best epoch on `eval_source`, the test list. It does not seed NumPy or Python's `random`, and with several processes it uses the local rank as the seed and ignores the one in the config.
- **`tools/train_rgb_baseline.py` validates and tests on images at their own size**, while `tools/train_synthetic.py` resizes them to `--img-h` × `--img-w`. If the images have another size, the two models are compared at different input sizes.
- **`train_privacy.py`** has no `--val-file none`: move `val.txt` away to train without it. It accepts `--devices` but does not use it.
- **The TensorBoard value `stage2/contrast_loss`** is the total minus the segmentation loss and the unweighted physics loss, not the contrastive loss. The value in the log is right.
- **The smoothness term of the physics loss moves the α that it favours near object borders.** Its weight is 0.01, and it takes differences per pixel of the resized image, also with `--scale-aware-pde`. On 50 generated heat-pulse scenes the positive maps that minimise the loss have α near borders at 2.4 times the truth for objects and 0.33 times for the background; one value per region fitted to the equation alone gives 1.04 and 0.53 ([details](#fitted-α-and-k-against-the-simulated-values)).
- **Ambient temperature in other places.** The default of the physics loss, the 10th percentile of the last frame, is 0.9 degrees too high on average in 50 heat-pulse scenes with 4 frames, and raises the k that the loss favours in the background to 1.5 times the truth in the fit and 1.8 times in the loss optimum on the same scenes. `--ambient decay` corrects that in `tools/train_synthetic.py`. The `features` encoder makes its own estimate, the 10th percentile, inside the network whatever `--ambient` says, and `tools/rescale_thermal_contrast.py` scales the contrast around the 10th percentile.
- **α of the background stays near zero next to objects,** at 0.001 to 0.02 times the truth at the end of the runs with the present start (0.03 to 0.04 at the end of Stage 1 in the short ones), so the order of α between objects and background is reversed. k stays low in that strip too. The measurements point to this cause: diffusion and cooling nearly cancel there, so the residual is the small difference of two large terms, a network whose α and k are off by more than about 3% to 14%, depending on the distance, lowers its loss by shrinking both, and it ends at α near zero with a low k ([measurements](#fitted-α-and-k-against-the-simulated-values)). `--border-aware-pde` brings α within 3 pixels of objects to 0.35 to 0.66 times the truth in the runs with a Stage 1 of 20 epochs and to 0.65 to 0.76 in those with 60 (no run without the option has that length), and its median there is above that of the objects again. But it stays too low, most of all in the pixel at the object (0.07 to 0.14, and 0.17 to 0.21 with the longer Stage 1). The loss asks for about the true value in that pixel (1.07 times, in two sets of ten scenes), but it changes little when α and k are both too low there, which is the likely reason why the networks stop short of it. α of the objects near borders is 0.4 to 1.3 times the truth, and the option was not made for scenes with a contrast of a few degrees. The default loss is unchanged.
- **A map that falls far below zero before the softplus often does not come back,** because the softplus passes on almost no gradient there. With the present initial scale of the output layers, k of the objects was right at the end of the four short runs and the longer one measured; in one of them it still fell to its lower limit in the first two epochs and came back in the third. Nothing prevents such a fall later, at other learning rates or on other data; `tools/eval_physics_maps.py` shows it as a map at its lower limit.
- **The range penalty on k starts at 2**, while the backgrounds of the generated heat-pulse and passive scenes have k between 3 and 6. Its weight is 0.001, and it changes the α that the loss favours near borders by less than 0.5% in heat-pulse scenes (20 scenes, scales 0.75, 1 and 1.25) and in passive scenes (20 scenes, scale 1). The backgrounds of low-contrast scenes (k between 1.5 and 3.5) cross the limit only in part.

Data and pretraining:

- **`tools/pretrain_physics_unlabeled.py` takes another ambient temperature:** the 5th percentile of the first frame. In heat-pulse scenes that is the heated background, 3.3 degrees above ambient on average in 50 scenes. The effect on the encoder has not been measured, and the tool has no `--ambient`.
- **The generated scenes have a smaller material contrast than the overview names:** objects and background differ by a factor of about 25 in α and 8 in k in heat-pulse and passive scenes, and by less in low-contrast ones, not by three orders of magnitude. The backgrounds also lie mostly outside the values that [the table of materials](#physics-background) lists for foliage: α 6 to 10 and k 3 to 6 in heat-pulse and passive scenes, against 2 to 6 and 1.5 to 3.5 in the table. The low-contrast scenes use α 2 to 5 and k 1.5 to 3.5.
- **`tools/prepare_cart.py`** still writes the number of classes in the image as the count, or 0 or 1 with `--label-mode binary_nonbg`. This is not a number of objects.
- **CART folders from `tools/prepare_new_datasets.py`** hold copies of one image as frames. Pixels of the class "unknown" become background, not 255.
- **CitrusFarm folders** have empty labels and a count of 0 although nothing is annotated. Use them for physics pre-training only: supervised training would learn that there is no object. The frames come from a moving robot, while the physics loss assumes a fixed view.

Evaluation:

- **Detection rates are not comparable between tools** on data with images without objects, see [What Each Score Means](#what-each-score-means).
- **`tools/eval_difficulty_split.py`** fails with fewer than 4 test images, because the hardest quarter is then empty.
- **Exported `features` models:** `tools/jetson_calibrate.py` feeds only the RGB and thermal inputs, so INT8 calibration needs an export with `--fixed-times`. These models have not been tested with TensorRT or in the FP16 benchmark of `tools/export_edge.py`.
- **`tools/export_edge.py`** prints a failed ONNX or TorchScript export but still exits with status 0.
- **`Test mIoU:` in a `train.py` log is not read by the aggregator:** `tools/aggregate_ijcv_results.py` and the summaries of the experiment scripts look for `Test mIoU:` at the start of a line, while the log of `train.py` puts the date in front of it. For such a log the aggregator would report the validation score, marked `best`, and the script summaries would find no score. All their present inputs are logs of `tools/train_synthetic.py`, which they read correctly.
- **`tools/generate_sample_viz.py`** has the mIoU of the released runs written into its figure titles (99.90% and 99.81%), whatever the checkpoint files at its fixed paths hold.
- **`tools/generate_cga_figures.py`** skips epochs whose gate scalar γ is negative, because its pattern for the log has no minus sign.

### Numbers That Differ from Earlier Versions

- **RGB baselines, crop size:** `tools/train_rgb_baseline.py` now trains on crops of `--img-h` × `--img-w` (default 120×160). It used to ignore both and train on 480×640 crops, filling smaller images up by reflection. This changes the two baseline runs of `scripts/run_occ_cgattn.sh`, which pass 120×160. `--img-h 480 --img-w 640` gives the earlier behaviour.
- **`train.py` with a `val.txt` in the configured dataset** now selects its best epoch on that list and scores the test list once at the end. It used to select on `eval_source`; `val_source = None` in the config brings that back. A config whose `eval_source` was set to `val.txt` now stops, because the two lists overlap: set it back to `test.txt`.
- **`train.py` with `num_workers = 0`** gives other results than before, because NumPy and Python's `random` are now seeded from the config. Two such runs with the same seed used to differ. With worker processes (the config has 8) the random numbers are the same as before.
- **Overlapping validation lists** now stop `tools/train_synthetic.py` and `tools/train_rgb_baseline.py`. They used to print a warning and go on.
- **CART:** `tools/prepare_new_datasets.py` no longer writes `Counts/`, so training on a newly prepared `CART_HR` has no count loss. `--legacy-counts` writes the earlier files. Folders prepared earlier are read as before.
- **CitrusFarm:** newly prepared folders have `Times/`. The physics loss changes only for sequences that skip frame numbers, or if `--thermal-dt` or `--citrusfarm-frame-interval` is not 0.1. `--citrusfarm-no-times` gives the earlier folder.
- **Leave-One-Tree-Out folds** of a folder with a `val.txt` now include its samples, which used to be in no fold.
- **`eval.py`, weighted F-measure:** images without an object are left out of the mean, and the log says how many. Such an image used to score 1 as soon as one pixel was predicted as background, so the mean was too high. If no image has an object the score is `nan`. Data where every image has an object gives the same score as before.
- **`tools/eval_tta.py --sweep`** computes its table on `val.txt` if the dataset has one, chooses the best setting there and scores it once on the test split. The table used to show test scores always; `--val-file none` gives that table.
- **`tools/eval_difficulty_split.py`** takes backbone, image size and number of frames from the checkpoint. It used to evaluate at 373×548 unless `--img-h` and `--img-w` were given, and always with 4 frames, so scores change for checkpoints trained at another size or with another number of frames; `--img-h 373 --img-w 548 --num-frames 4` gives the earlier setting.
- **`tools/generate_sample_viz.py`** now draws its row labels (sample name and fruit IoU). They were set but hidden, so the figures gain a column of text on the left.
- **`tools/aggregate_ijcv_results.py`** leaves runs that have a validation split but no final test score out of the mean, the deviation and n of a group with other runs, and warns about them. They used to be averaged with the test scores.
- **Pretraining on incomplete data:** `--split train` or `--split test` on a FLIR v2 folder without the images of that split stops with an error; `--split test` used to take the training images. An `--extra-dirs` folder without a usable image is an error too, and names in a split file without a `Thermal/` file are counted in a warning.
- **FLIR runs on newly prepared data:** `tools/prepare_flir_adas_thermal.py` now writes `Times/`, and the physics loss then uses 0.5 s between frames instead of the 0.1 s of the released runs. This applies to the README commands and the experiment scripts alike. `--no-times` gives the earlier folder. Folders prepared earlier are read as before, and at evaluation a `per_frame` model does not use the times.
- **Synthetic data:** the image border in `tools/generate_synthetic_data.py` is now zero-flux, as in the physics loss. Only `Thermal/` changes, near the border and by about 0.01 °C at most in the scenes checked. `--legacy-border` reproduces the samples of earlier versions exactly.
- **Runs with `--w-contrast`** (five of the runs in `scripts/run_all_full_res.sh`): when the second thermal view is mirrored, its RGB image is now mirrored too. It used to stay as it was. Runs without the flag are unchanged.
- **RGB baselines:** `tools/train_rgb_baseline.py` selects `best.pth` on `val.txt` if the dataset has one, or on `--val-file`, and scores it once on the test split. Without a validation list the test split selects as before, and the log warns that the score is biased.
- **VMamba runs without the ImageNet weights** used to continue with a random backbone after printing one line. They now stop.
- **Data with label 255:** the evaluation tools that counted such pixels as fruit or background now ignore them, including the mean object IoU per image of `tools/eval_cross_material.py` and `tools/eval_cross_species.py`. An image without any labelled pixel is left out and named. Scores on data without 255 do not change.
- **Pretraining:** `--split all` now uses the training and the test (FLIR: validation) images of LLVIP and FLIR; it used to read only the LLVIP test images or only the FLIR training images. An unreadable still image used to be replaced by zeros and now stops the run, unless `--skip-unreadable` is given.
- **`train.py` on several GPUs** logs the physics loss of Stage 1 and the segmentation and physics losses of Stage 2 as averages over the processes. They used to be those of the first process. Training is unchanged.
- **`tools/aggregate_ijcv_results.py`** reads a best mIoU of exactly 1.0000 as 100%. It used to report 1%.
- **Every run that trains the physics encoder from random weights** (Stage 1 of `tools/train_synthetic.py` and of `train.py`, `tools/pretrain_physics_unlabeled.py`, and `train_privacy.py` without `--resume`): the output layers of the α and k heads now start 8 times smaller, so these runs give other results than before. With the earlier start, k stayed at its lower limit inside objects in three of four short runs on one generated set, and α took over its part of the cooling; with the present one it did in none of four. The test mIoU was 0.97 to 0.98 in all of these runs but one with the earlier start (0.905) ([details](#fitted-α-and-k-against-the-simulated-values)). `--legacy-head-init` (`--legacy_head_init` in `train.py`) reproduces the earlier start exactly; every other initial weight is the same either way. The flag restores the start only: the other changes in this list still apply. The experiment scripts keep their commands and have no switch for the flag, so every run in them without `--stage2-only`, and every Stage 1 checkpoint trained anew, uses the present start. To reproduce an earlier run, add the flag to the command in the script; `tools/pretrain_physics_flir_combined.sh` passes `--legacy-head-init` on. A run that takes the encoder from a checkpoint (`--stage2-only`, `--resume`, `--continue`) is unchanged for that checkpoint, except with `--use-moco --moco-legacy-init` and a checkpoint without a momentum encoder, where the momentum encoder keeps its random weights.
- **`--border-aware-pde` runs** of `tools/train_synthetic.py`: the option has changed four times since it was added. Its first version also took rescaled samples into the physics loss and has no `pde_unscaled_only` in the `model_config` of its checkpoints; the second left them out and has `pde_decoupled` True there; the third decoupled k from α only where diffusion heats a pixel and has `pde_decoupled` 'heated'; all three started Stage 1 at 2 × `--lr`, and their checkpoints have no entry `stage1_lr`. The fourth started it at 6 × `--lr`. The first four took the 10th percentile of the last frame as the ambient temperature, and their checkpoints have no entry `ambient`; the present one uses `--ambient decay`, which lowers k of the background from 1.4 to 1.7 times the truth to 0.9 times, and α of the background next to objects with it. `--ambient percentile` gives the fourth version again, and with `--stage1-lr` at twice the value of `--lr` the third. Results of the five cannot be compared ([what changed](#fitted-α-and-k-against-the-simulated-values)). Checkpoints of the earlier versions are rebuilt with the loss they were trained with, and `--stage2-only` warns when the physics loss of the checkpoint was that of the first or the second version, or its ambient estimate another one. Runs without the option are unchanged.
- **`--use-moco` runs:** the momentum encoder used to keep its random initialisation when Stage 2 started after Stage 1 or `--stage2-only`. It is now copied from the trained encoder at that point, so these runs give other results than before. `--moco-legacy-init` together with `--legacy-head-init` reproduces the earlier start of Stage 2; the change of the physics loss below applies either way. The experiment scripts keep their commands, so the MoCo runs of `scripts/run_all_full_res.sh` use the new behaviour.
- **`train_privacy.py`** selects `best.pth` on `val.txt` if the fruit dataset has one, and reports the test score of that checkpoint once. Its person frames now come from the FLIR `train.txt`; they used to come from the `test.txt` that `evaluate_privacy.py` scores.
- **Physics loss:** the image border is now treated as zero-flux in the loss (it was padded with zeros), so loss values, and models trained with the loss, differ from earlier versions.
- **`tools/eval_tta.py`, `tools/export_edge.py` and `tools/generate_sample_viz.py`** used to run a copy of the model without the count-guided gate. They now run the trained model with it, so their numbers change slightly for checkpoints whose gate scalar γ is not zero.
- **Frame times:** where a dataset has `Times/`, or stored sequences are resampled to another number of frames, the physics loss uses the real spacing of the frames. It used to assume 0.1 s in every case.
- **Count losses:** samples without a count file (count -1) no longer train the count heads.
- **PVC-Infrared preparation:** `tools/prepare_new_datasets.py` selects frames over the whole sequence. It used to keep frames 0, 1, 3, 4, 6, 8, 10 and 13 of 32, so a newly prepared copy differs from an earlier one.
- **Physics pretraining:** `--extra-dirs` folders with a `train.txt` contribute only their training sequences (they used to contribute every sequence, test ones included), and with cropping the RGB crop is read from the RGB image (it used to be read from the infrared image). Checkpoints pretrained with the documented commands therefore differ from earlier ones.

---

## Evaluation

### Standard Evaluation

Checkpoints from `tools/train_synthetic.py` are evaluated with the `tools/eval_*.py` scripts. They load every weight or stop: a wrong `--backbone` or an incomplete file ends with a list of the differences. Another image size or number of frames than in training is used as given, with a warning. `--backbone` takes `stub`, `vmamba_tiny` or `vmamba_small`. Pixels labelled 255 are ignored. Two kinds of file are refused: Stage 1 checkpoints (`s1_epoch_*.pth`), whose decoder is untrained (use `best.pth` or an `s2_epoch_*.pth`), and checkpoints of `train.py`, which `eval.py` evaluates.

```bash
# FLIR Person, in-domain (from scripts/run_ijcv_eval_flir_detailed.sh)
python tools/eval_flir_detailed.py \
    --ckpt logs/multiseed_flir_person_seed42/ckpt/s2_epoch_030.pth \
    --data-dir datasets_hr/FLIR_ADAS_Person \
    --backbone vmamba_tiny --img-h 373 --img-w 548 --num-frames 4 \
    --name "Person in-domain VMamba" \
    --out-json logs/eval_flir_person_indomain_vmamba.json
```

`eval.py` builds the model from `configs/config_hiddenfruits.py` and evaluates a checkpoint on the dataset set there:

```bash
# train.py keeps the best epoch as epoch-<N>.pth and links epoch-last.pth to it
python eval.py \
    --checkpoint logs/HiddenFruits_v1_small_task2_physics/checkpoint/epoch-last.pth \
    --devices 0
```

It reads weights written by `train.py` or by `tools/train_synthetic.py`. The checkpoint must come from a model with the configured backbone, feature sizes and temporal PCAF setting: if a model weight is missing from the checkpoint or has a different shape, or the checkpoint holds weights the model lacks, `eval.py` lists the differences and stops (`--allow-partial` evaluates anyway). Image size and number of frames do not change any weight, so `eval.py` cannot check them: set them in the config as in training. The `--ablate_alpha` / `--ablate_k` setting is read from `train.py` checkpoints; for other checkpoints pass the flags to `eval.py`. For `tools/train_synthetic.py` checkpoints the specialized scripts below are usually simpler, because they take the model settings on the command line.

**Metrics reported by `eval.py`:**
- `mIoU`, `mAcc` — standard segmentation, plus IoU per class
- `S_α` — structure measure
- `F_β^w` — weighted F-measure. Images without an object are left out, because it is undefined there; the log says how many
- Count MAE
- Average latency (ms) on device

### What Each Score Means

The tools do not all average in the same way, so compare scores only between rows with the same definition. "Pooled" means that pixel counts are summed over the split before the IoU is taken, so large objects weigh more. "Per image" means that every image has its own score and the scores are averaged. mIoU is always the mean of the background and the object IoU. An image counts as detected if its object IoU is above 0, that is, if at least one object pixel is found.

| Script | Main score | Detection rate |
|--------|------------|----------------|
| `eval.py` | mIoU and mAcc, pooled, over the classes in the config. `S_α` and `F_β^w`: per image | not reported |
| `evaluate_privacy.py` | mIoU, pooled, for the fruit and the FLIR person split separately; also the mean prediction entropy per image | not reported |
| `tools/eval_time_controls.py` | Object IoU, pooled; mIoU, pooled, beside it | not reported |
| `tools/eval_physics_maps.py` | No segmentation score: median of predicted / true α and k and the share within a factor of 2, pooled over pixels; rank correlation per image, over the images in which neither map is constant | not reported |
| `tools/eval_trivial_baseline.py` | mIoU and IoU per class, pooled. With `--extended`, the object IoU comes first | not reported |
| `tools/eval_tta.py` | mIoU, pooled | not reported |
| `tools/eval_adversarial.py` | mIoU, pooled, without attack and for each ε | not reported |
| `tools/eval_cross_mode.py` | mIoU and IoU per class, pooled | not reported |
| `tools/eval_cross_material.py`, `tools/eval_cross_species.py` | mIoU and object IoU, pooled; also the mean object IoU per image, without images that have neither an object nor a prediction | Over all images. An image without an object counts as not detected |
| `tools/eval_difficulty_split.py` | mIoU, pooled over the images of each subset. The subsets are ranked by the per-image mIoU of the cooling-rate baseline | not reported |
| `tools/eval_flir_detailed.py` | mIoU and object IoU, per image. A class that is neither labelled nor predicted in an image scores 1 | Over all images. An image without an object and without a prediction counts as detected |
| `tools/eval_occlusion_analysis.py` | mIoU, per image; an absent class scores 1. The trivial baseline uses the best threshold for each image | not reported |
| `tools/eval_snr_boundary.py` | mIoU, per image, over the images with an object; the object IoU for each bin likewise | Over the images with an object only |

`tools/train_synthetic.py` logs the pooled mIoU and object IoU.

### Specialized Evaluation Scripts

The checkpoints below come from the training commands above.

```bash
# SNR boundary validation (reproduces Table / Fig. snr_boundary)
python tools/eval_snr_boundary.py \
    --ckpt logs/kfuji_vmamba_v5_full/ckpt/best.pth \
    --data-dir datasets/KFuji_HiddenFruits_Ellipse \
    --backbone vmamba_tiny --img-h 373 --img-w 548 --num-frames 4 \
    --out-json logs/snr_boundary_kfuji.json

python tools/eval_snr_boundary.py \
    --ckpt logs/multiseed_flir_person_seed42/ckpt/best.pth \
    --data-dir datasets_hr/FLIR_ADAS_Person \
    --backbone vmamba_tiny --img-h 373 --img-w 548 --num-frames 4 \
    --out-json logs/snr_boundary_flir_person.json

# Adversarial robustness, FGSM and PGD (from scripts/run_ijcv_eval_adversarial_flir.sh).
# Only the thermal input is attacked. On FLIR the RGB input is a copy of the first thermal
# frame, so the model keeps a clean copy; add --attack-rgb to attack that too
python tools/eval_adversarial.py \
    --ckpt logs/multiseed_flir_person_seed42/ckpt/s2_epoch_030.pth \
    --data-dir datasets_hr/FLIR_ADAS_Person \
    --backbone vmamba_tiny --img-h 373 --img-w 548 --num-frames 4 \
    --epsilons 0.001,0.005,0.01,0.02,0.05,0.1 --pgd-steps 10 \
    --out-json logs/adversarial_flir_person_vmamba.json

# Cross-material generalization, one call per direction
# person → vehicle
python tools/eval_cross_material.py \
    --ckpt logs/multiseed_flir_person_seed42/ckpt/s2_epoch_030.pth \
    --data-dir datasets_hr/FLIR_ADAS_Vehicle \
    --backbone vmamba_tiny --img-h 373 --img-w 548 --num-frames 4 \
    --name "Person->Vehicle"
# vehicle → person
python tools/eval_cross_material.py \
    --ckpt logs/multiseed_flir_vehicle_seed42/ckpt/s2_epoch_030.pth \
    --data-dir datasets_hr/FLIR_ADAS_Person \
    --backbone vmamba_tiny --img-h 373 --img-w 548 --num-frames 4 \
    --name "Vehicle->Person"

# In-domain and cross-material FLIR evaluation in one go, with JSON reports
PERSON_CKPT=logs/multiseed_flir_person_seed42/ckpt/s2_epoch_030.pth \
VEHICLE_CKPT=logs/multiseed_flir_vehicle_seed42/ckpt/s2_epoch_030.pth \
bash scripts/run_ijcv_eval_flir_detailed.sh

# Temporal ablation (T=1,2,4,8 frames); trains the models
bash scripts/run_ijcv_temporal_ablation.sh

# Occlusion robustness on KFuji (from scripts/run_ijcv_all.sh, phase 1)
python tools/eval_occlusion_analysis.py \
    --ckpt logs/kfuji_vmamba_v5_full/ckpt/s2_epoch_030.pth \
    --data-dir datasets/KFuji_HiddenFruits \
    --backbone vmamba_tiny --img-h 373 --img-w 548

# Leave-One-Tree-Out cross-validation on KFuji (trees BD04, BD11, BD12); trains the models
bash scripts/run_loto.sh
```

---

## Pre-trained Models

| Model | Dataset | Backbone | mIoU | Download |
|-------|---------|----------|------|----------|
| HiddenObject-Tiny | HiddenFruits HeatPulse | VMamba-Tiny | 96.81% | *coming soon* |
| HiddenObject-Tiny | FLIR ADAS Person | VMamba-Tiny | 61.7% | *coming soon* |
| HiddenObject-Tiny | FLIR ADAS Vehicle | VMamba-Tiny | 60.9% | *coming soon* |
| HiddenObject-Stub | HiddenFruits HeatPulse | CNN Stub | 98.48% | *coming soon* |

Download and place checkpoints at `HiddenObjectv2/logs/<experiment>/ckpt/best.pth`.

---

## Main Results

### Table 1 — KFuji Hidden Fruit Detection (mIoU %)

| Method | Backbone | mIoU | Fruit IoU | Detect Rate |
|--------|----------|------|-----------|-------------|
| RGB-only (DeepLabV3+) | ResNet-50 | 54.3 | 8.6 | 42.1% |
| V1 baseline (no physics) | VMamba-Tiny | 71.4 | 42.8 | 76.3% |
| **HiddenObject (ours)** | **VMamba-Tiny** | **96.81** | **93.6** | **100%** |
| **HiddenObject (ours)** | CNN Stub | **98.48** | **96.97** | **100%** |

### Table 2 — Cross-Material Generalization on FLIR ADAS v2

| Train → Test | mIoU | Δ vs. in-domain |
|-------------|------|-----------------|
| Person → Person | 61.7% | — |
| Person → Vehicle | 60.9% | −0.8 pp |
| Vehicle → Vehicle | 62.3% | — |
| Vehicle → Person | 61.8% | −0.5 pp |

### Table 3 — Active vs. Passive Acquisition (HiddenFruits)

| Backbone | Train | Test HeatPulse | Test Passive |
|----------|-------|---------------|--------------|
| Stub | HeatPulse | 99.91% ✓ | 99.81% (−0.10%) |
| Stub | Passive | 96.18% (−3.79%) | 99.97% ✓ |
| VMamba | HeatPulse | 98.48% ✓ | 47.56% (−50.92%) |
| VMamba | Passive | 96.40% (−1.01%) | 97.41% ✓ |

---

## Edge Deployment (Jetson Orin)

```bash
# Export to ONNX and TorchScript → export/stub_release/model.onnx
# (stub checkpoint from the HiddenFruits HeatPulse training command above)
python tools/export_edge.py \
    --checkpoint logs/compare_heat_pulse_full/ckpt/best.pth \
    --backbone stub --img-h 480 --img-w 640 \
    --data-dir datasets/HiddenFruits_HeatPulse \
    --out-dir export/stub_release

# On the Jetson: build the FP32, FP16 and INT8 TensorRT engines and measure latency
bash tools/jetson_deploy.sh \
    --model export/stub_release/model.onnx --backbone stub \
    --img-h 480 --img-w 640 \
    --calib-dir datasets/HiddenFruits_HeatPulse

# On the Jetson: write only the INT8 calibration cache (jetson_deploy.sh --calib-dir does this itself)
python3 tools/jetson_calibrate.py \
    --onnx export/stub_release/model.onnx \
    --data-dir datasets/HiddenFruits_HeatPulse \
    --img-h 480 --img-w 640
```

The image size must be the same in all three commands. The two Jetson tools default to 192×256.

The exported ONNX and TorchScript files have the inputs `rgb` and `thermal`. A model with the `features` encoder has a third one, `times` [batch, T]: float32 seconds, strictly increasing (the file does not check them). `--fixed-times` leaves it out; the file is then right only for frames spaced by the `--thermal-dt` that the model was trained with. INT8 calibration with `tools/jetson_calibrate.py` needs such a file, because it feeds only the first two inputs.

**Latency targets:** ≤ 200% overhead vs. RGB-only baseline.

| Backbone | Model size | FP16 latency | FPS |
|----------|-----------|-------------|-----|
| CNN Stub | 22.2 MB | 6.7 ms | 149 |
| VMamba-Tiny | 87 MB | ~18 ms | ~55 |

---

## Physics Background

The governing heat equation:

```
∂T/∂t = α(x,y) ∇²T(x,y,t) − k(x,y)(T(x,y,t) − T_amb)
```

Material property contrast (3 orders of magnitude):

| Material | α (mm²/s) | k (s⁻¹) |
|----------|-----------|---------|
| Fruit (dense, water-rich) | 0.15 – 0.50 | 0.30 – 0.80 |
| Foliage (thin, low density) | 2.0 – 6.0 | 1.5 – 3.5 |
| Air | ~22 | ~5 |

The PhysicsEncoder is pre-trained (Stage 1, self-supervised) to minimize the PDE residual, estimating α(x,y) and k(x,y) per pixel without segmentation labels.

---

## Citation

If you use this code or data, please cite:

```bibtex
@article{vu2026hiddenobject,
  title   = {Physics-Regularized Latent Representations for Hidden Object
             Inference from Thermal Dynamics},
  author  = {Vu, Tuan-Anh and Jawed, M. Khalid},
  journal = {International Journal of Computer Vision},
  year    = {2026},
  note    = {Special Issue on Responsible Imaging}
}
```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

The VMamba backbone code (adapted from Wan et al.) is also MIT licensed.

**Dataset licenses:** KFuji RGB-DS (academic use), FLIR ADAS v2 (FLIR non-commercial), IRTPVC (CC BY 4.0, "for academic and research use only"). See respective dataset pages.

---

## Acknowledgments

This work was supported by the National Institute of Food and Agriculture, United States Department of Agriculture (grant #2024-67021-42528).

The VMamba backbone is adapted from [Wan et al., 2025](https://arxiv.org/abs/2404.04256).
