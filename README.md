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

If the file is missing, the code prints `Failed loading checkpoint` and continues with a **randomly initialised backbone**. Every experiment script that trains a VMamba model checks for the file and stops if it is missing (`SKIP_PREFLIGHT=1` turns this into a warning). The `stub` backbone needs no weights.

---

## Datasets

### Public Datasets (required for full reproduction)

| Dataset | Description | Download |
|---------|-------------|----------|
| **KFuji RGB-DS** | Apple occlusion RGB + depth; we synthesize thermal from near-IR | [GRAP, Universitat de Lleida](https://grap.udl.cat/en/publications/kfuji-rgb-ds-database/) |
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
| **HiddenFruits_Real** | Real orchard thermal sequences (near-IR → thermal mapping) |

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

These options are off by default, so the commands above build the data as before.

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

# FLIR: whole videos go to train or test, the same for both subsets; the Person subset labels
# only persons and the Vehicle subset only vehicles
python tools/prepare_flir_adas_thermal.py \
    --flir-root datasets/FLIR_ADAS_v2 --out-root datasets_by_video \
    --height 373 --width 548 --split-by-video --class-specific-labels

# IRTPVC, read from datasets/IRTPVC: seconds between two source frames. 1.0 is a placeholder: set your camera's interval
python tools/prepare_new_datasets.py --dataset irtpvc --irtpvc-frame-interval 1.0
```

- **FLIR without `--split-by-video`:** every video is cut at 80% of its sequences. Consecutive sequences overlap, so train and test share frames and videos. The two subsets are cut separately, so a Person training sequence can be a Vehicle test sequence. By default, both subsets also label every annotated object, of any class.
- **KFuji thermal frames are simulated from the label mask**: a blurred copy of the mask is added to a static image. The label is therefore part of the input, and a high score does not show that hidden fruit can be detected.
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

- **`Times/`** holds seconds from the first frame, strictly increasing, one entry per stored thermal frame. Uneven spacing is allowed. Without the file, frames are taken as `--thermal-dt` seconds apart (default 0.1). The physics loss and the `features` encoder use these times. Both trainers and the evaluation tools read them; the evaluation tools take the spacing for samples without the file from the checkpoint. The synthetic generator and the IRTPVC preparation write them; `tools/rescale_thermal_contrast.py` carries them over.
  - **Datasets without `Times/`** (downloaded copies, FLIR, and everything generated before the generator wrote times) are read as 0.1 s per frame. The low-contrast scenes are 0.5 s apart, so pass `--thermal-dt 0.5` for a copy without `Times/`. FLIR frames are also about 0.5 s apart: the FLIR commands below use 0.1 s, which reproduces the released runs, and `--thermal-dt 0.5` is the physical value.
- **`Truth/`** is not read by the trainer. It is there to compare predicted α and k maps with the simulated ones.
- **`val.txt`**: if it exists, `tools/train_synthetic.py` selects `best.pth` on it and scores the test split once, after training. Without it the test split selects the checkpoint, the reported score is biased upwards, and the log says so. `train_privacy.py` does the same with the fruit dataset (`--val-file` names another list) and stops if the validation list shares samples with `train.txt` or `test.txt`; the other trainer only warns about that.
- **Label value 255** is ignored by the trainer (`tools/train_synthetic.py`), the trivial baselines, the time controls and `tools/metrics.py`. The other evaluation scripts do not all handle it, so do not rely on it there. No preparation tool writes 255.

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

The code adds two small terms: spatial smoothness of α and k (weight 0.01), and a penalty when they leave a plausible range (weight 0.001). Image borders are treated as zero-flux. With fewer than 3 frames there is no time derivative and all of these terms are zero.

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
| `--w-pde W` | 0.1 | Weight of the physics loss in Stage 2. 0 switches it off |
| `--time-mode {none,shuffle,reverse,repeat_first,repeat_mean}` | `none` | Control: change the frames of every split and leave their times as they are |
| `--fix-gamma0` | off | Keep the count-guided gate at zero, which makes it an identity |
| `--val-file FILE` | `val.txt` if it exists | Split that selects `best.pth` |
| `--moco-legacy-init` | off | With `--use-moco`: leave the momentum encoder at its random initialisation when Stage 2 starts, as [earlier versions did](#numbers-that-differ-from-earlier-versions) |
| `--allow-partial-pretrain` | off | Let `--stage2-only` start although part of the physics encoder is not in the checkpoint |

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

**`train.py`** is a separate, config-driven trainer. It takes its dataset, backbone, schedule and log folder from `configs/config_hiddenfruits.py` (by default `datasets/HiddenFruits`, the `v1_small` backbone and 500 epochs) and accepts only `--ablate_alpha`, `--ablate_k`, `-d/--devices`, `-c/--continue`, `--local-rank`, `-p/--port` and `-n/--dataset_name`; the dataset name is ignored. Edit the config to change anything else. It reads `Times/` like the other trainer; samples without it are taken as `thermal_dt` (in the config) seconds per frame. An epoch runs `num_train_imgs // batch_size + 1` iterations, or one pass over the training set if that is shorter. `python tools/generate_synthetic_data.py --n-train 1000 --n-test 200 --height 480 --width 640 --frames 8` writes a set of the configured size to `datasets/HiddenFruits`. Checkpoints are written during Stage 2 only, and a run keeps only its best epoch (`epoch-<N>.pth`, with `epoch-last.pth` linked to it); `--continue <checkpoint>` resumes from one, skipping Stage 1. Runs share one log folder, so move or delete old checkpoints before starting a new run without `--continue`. The checkpoint records the `--ablate_alpha` / `--ablate_k` setting, and a resume with different flags is refused. The `v1_small` backbone looks for its ImageNet weights at `pretrained/vmamba/vssmsmall_dp03_ckpt_epoch_238.pth`. Unlike `tools/train_synthetic.py`, `train.py` can use several GPUs:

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
bash scripts/run_all_full_res.sh            # KFuji (VMamba); HeatPulse, Passive and FLIR (stub)
bash scripts/run_ablations.sh               # PhysicsEncoder ablations: constant α, constant k
bash scripts/run_all_phases.sh              # HiddenFruits_Real: zero-shot evaluation, T=8 runs
                                            # (3 seeds), temporal and pre-training ablations,
                                            # transfer to FLIR Person and KFuji
```

The scripts depend on datasets and checkpoints that other commands produce. Each one checks its inputs, lists those that are missing and stops; `SKIP_PREFLIGHT=1` turns this into a warning. `run_ijcv_all.sh` checks only the inputs it reads itself: the scripts it calls check their own when they start. If one of them stops or fails, `run_ijcv_all.sh` goes on with the next step, lists the failed steps at the end and exits with code 1. The inputs of every script, where each comes from, and the environment variables that select the interpreter and GPUs are listed in [Experiment scripts](HiddenObjectv2/README.md#experiment-scripts).

- Phase 1 of `run_ijcv_all.sh` evaluates FLIR checkpoints at paths that no released script writes. Set `PERSON_CKPT` and `VEHICLE_CKPT` to your own, for example those from `run_ijcv_multiseed_flir.sh`.
- `run_all_phases.sh` trains the reference runs `logs/hiddenfruit_real_seed42`, `43` and `44` unless they exist. A seed folder is kept when its `train.log` shows a completed run or when it holds `ckpt/best.pth`; any other seed folder is deleted and retrained.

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

### Known Faults, Documented but Not Fixed

- **Synthetic data:** the generator's Laplacian treats the image border differently from the physics loss, so the residual at the border of generated data is not exactly zero at the true parameters.
- **FLIR preparation** writes no `Times/`; pass `--thermal-dt` instead.

### Numbers That Differ from Earlier Versions

- **`--use-moco` runs:** the momentum encoder used to keep its random initialisation when Stage 2 started after Stage 1 or `--stage2-only`. It is now copied from the trained encoder at that point, so these runs give other results than before. `--moco-legacy-init` reproduces the earlier start of Stage 2; the change of the physics loss below applies either way. The experiment scripts keep their commands, so the MoCo runs of `scripts/run_all_full_res.sh` use the new behaviour.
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

Checkpoints from `tools/train_synthetic.py` are evaluated with the `tools/eval_*.py` scripts. They load every weight or stop: a wrong `--backbone` or an incomplete file ends with a list of the differences. Another image size or number of frames than in training is used as given, with a warning. Two kinds of file are refused: Stage 1 checkpoints (`s1_epoch_*.pth`), whose decoder is untrained (use `best.pth` or an `s2_epoch_*.pth`), and checkpoints of `train.py`, which `eval.py` evaluates.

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
- `F_β^w` — weighted F-measure
- Count MAE
- Average latency (ms) on device

The detection rate (IoU > 0) is reported by `tools/eval_snr_boundary.py`.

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

**Dataset licenses:** KFuji RGB-DS (academic use), FLIR ADAS v2 (FLIR non-commercial), IRTPVC (research use). See respective dataset pages.

---

## Acknowledgments

This work was supported by the National Institute of Food and Agriculture, United States Department of Agriculture (grant #2024-67021-42528).

The VMamba backbone is adapted from [Wan et al., 2025](https://arxiv.org/abs/2404.04256).
