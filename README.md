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
    └── scripts/                           ← experiment runner shell scripts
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
├── train.txt                           one sample ID per line
└── test.txt
```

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
Only the PhysicsEncoder is trained using the PDE residual loss (no segmentation labels):

```
L_PDE = |∂T/∂t − α(x,y)∇²T| + |∂T/∂t + k(x,y)(T − T_amb)|
```

**Stage 2 — Joint Fine-Tuning**
All modules trained end-to-end:
```
L = L_seg + λ_pde * L_PDE + λ_count * L_count
```

### Training Commands

`tools/train_synthetic.py` is the trainer the experiment scripts use, for synthetic and real data alike. The commands below are taken from those scripts. Each run writes `train.log` to `--log-dir` and checkpoints to `<log-dir>/ckpt/`: `best.pth` (highest mIoU on `test.txt`; the trainer has no separate validation split) and `s2_epoch_<N>.pth`.

`--stage2-only <checkpoint>` skips Stage 1 and starts from an existing Stage 1 physics checkpoint. Build the two used by the KFuji and FLIR runs first:

```bash
# LLVIP + KFuji → logs/physics_pretrain_combined/physics_encoder.pth
python tools/pretrain_physics_unlabeled.py \
    --data-dir datasets/LLVIP --dataset-format llvip \
    --extra-dirs datasets/KFuji_HiddenFruits_Ellipse \
    --epochs 50 --batch-size 4 --crop-h 256 --crop-w 256 \
    --out-ckpt logs/physics_pretrain_combined/physics_encoder.pth

# FLIR + LLVIP + KFuji → logs/physics_pretrain_flir_combined/physics_encoder.pth
bash tools/pretrain_physics_flir_combined.sh
```

The first command is the one `tools/download_datasets.sh` prints ("Option A"). The two datasets differ in image size, so a crop is required: without one, a batch that mixes them fails. The 256×256 crop is the one `tools/pretrain_physics_flir_combined.sh` uses; the release does not record which crop the original checkpoint was trained with.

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

**`train.py`** is a separate, config-driven trainer. It takes its dataset, backbone, schedule and log folder from `configs/config_hiddenfruits.py` (by default `datasets/HiddenFruits`, the `v1_small` backbone and 500 epochs) and accepts only `--ablate_alpha`, `--ablate_k`, `-d/--devices`, `-c/--continue`, `--local-rank`, `-p/--port` and `-n/--dataset_name`; the dataset name is ignored. Edit the config to change anything else. An epoch runs `num_train_imgs // batch_size + 1` iterations, or one pass over the training set if that is shorter. `python tools/generate_synthetic_data.py --n-train 1000 --n-test 200 --height 480 --width 640 --frames 8` writes a set of the configured size to `datasets/HiddenFruits`. Checkpoints are written during Stage 2 only, and a run keeps only its best epoch (`epoch-<N>.pth`, with `epoch-last.pth` linked to it); `--continue <checkpoint>` resumes from one, skipping Stage 1. Runs share one log folder, so move or delete old checkpoints before starting a new run without `--continue`. The checkpoint records the `--ablate_alpha` / `--ablate_k` setting, and a resume with different flags is refused. The `v1_small` backbone looks for its ImageNet weights at `pretrained/vmamba/vssmsmall_dp03_ckpt_epoch_238.pth`. Unlike `tools/train_synthetic.py`, `train.py` can use several GPUs:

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

## Evaluation

### Standard Evaluation

Checkpoints from `tools/train_synthetic.py` are evaluated with the `tools/eval_*.py` scripts:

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

# Adversarial robustness, FGSM and PGD (from scripts/run_ijcv_eval_adversarial_flir.sh)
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
