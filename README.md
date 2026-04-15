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
cd HiddenObjectv2
```

### Step 2 — Create conda environment

```bash
conda env create -f environment.yml
conda activate hiddenobjectv2
```

### Step 3 — Build selective-scan CUDA extension

```bash
cd models/encoders/selective_scan
pip install -e .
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

---

## Datasets

### Public Datasets (required for full reproduction)

| Dataset | Description | Download |
|---------|-------------|----------|
| **KFuji RGB-DS** | Apple occlusion RGB + depth; we synthesize thermal from near-IR | [Uni. Girona](http://www.grap.udl.cat/publicacions/Datasets/KFuji_RGBDS/) |
| **FLIR ADAS v2** | Aligned RGB-thermal pairs, person + vehicle | [FLIR](https://www.flir.com/oem/adas/adas-dataset-form/) |
| **IRTPVC** | Thermal video of people in controlled environment | [Project page](https://github.com/yimingli1998/IRTPVC) |
| **CART** | Agricultural cart detection with RGB-thermal | [Paper](https://arxiv.org/abs/2310.00970) |
| **CitrusFarm** | Citrus orchard RGB-thermal | [Project page](https://tronger.github.io/CitrusFarm/) |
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

```bash
cd HiddenObjectv2

# KFuji → HiddenFruits thermal format
python tools/prepare_kfuji.py \
    --src datasets/KFuji_HiddenFruits_raw \
    --dst datasets/KFuji_HiddenFruits

# FLIR ADAS v2 → our format
python tools/prepare_flir_adas_thermal.py \
    --src datasets/FLIR_ADAS_v2_raw \
    --dst-person datasets/FLIR_ADAS_Person \
    --dst-vehicle datasets/FLIR_ADAS_Vehicle

# CART dataset
python tools/prepare_cart.py \
    --src datasets/CART_raw \
    --dst datasets/CART

# Synthetic data (no download needed)
python tools/generate_synthetic_data.py \
    --n-train 500 --n-test 100 --height 480 --width 640 --frames 8 \
    --out-dir datasets/HiddenFruits_SynTrain
```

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
cd HiddenObjectv2

# Generate tiny smoke-test dataset (20 samples, ~5 seconds)
python tools/generate_synthetic_data.py --smoke-test
# → datasets/HiddenFruits_SmokeTest/

# Run smoke test: verifies all physics modules end-to-end
python tools/smoke_test.py --data-dir datasets/HiddenFruits_SmokeTest
# Expected: 7 PASS lines
```

### Option B — Full synthetic training (no real data needed)

```bash
# Generate training set
python tools/generate_synthetic_data.py \
    --n-train 500 --n-test 100 --height 480 --width 640 --frames 8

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

```bash
cd HiddenObjectv2

# HiddenFruits HeatPulse (primary benchmark)
python train.py \
    --dataset hiddenfruit_heatpulse \
    --backbone vmamba_tiny \
    --devices 0 \
    --stage1-epochs 30 --epochs 200 \
    --batch-size 4 --lr 6e-5 \
    --log-dir logs/heatpulse_vmamba_seed42 \
    --seed 42

# HiddenFruits_Real (fine-tuning from HeatPulse checkpoint)
python tools/train_synthetic.py \
    --data-dir datasets/HiddenFruits_Real \
    --backbone vmamba_tiny \
    --ckpt logs/heatpulse_vmamba_seed42/ckpt/best.pth \
    --stage1-epochs 10 --stage2-epochs 30 \
    --batch-size 2 --lr 2e-5 \
    --log-dir logs/hiddenfruit_real_seed42

# FLIR ADAS Person
python train.py \
    --dataset flir_person \
    --backbone vmamba_tiny \
    --devices 0 \
    --stage1-epochs 20 --epochs 150 \
    --batch-size 4 --lr 6e-5 \
    --log-dir logs/flir_person_vmamba

# Multi-GPU distributed training
python -m torch.distributed.launch --nproc_per_node=4 train.py \
    --dataset hiddenfruit_heatpulse --devices 0,1,2,3 \
    --backbone vmamba_tiny --batch-size 16 --lr 2e-4
```

### Run All IJCV Experiments (automated)

```bash
# Full experimental pipeline (~25 GPU-hours on RTX A6000 48 GB)
cd HiddenObjectv2
bash scripts/run_ijcv_all.sh

# Individual phases
bash scripts/run_all_phases.sh          # Phases 1–4 sequentially
bash scripts/run_ijcv_temporal_ablation.sh  # T=1,2,4,8 ablation
bash scripts/run_ijcv_multiseed_flir.sh     # Multi-seed (42,43,44) on FLIR
bash scripts/run_ablations.sh               # Architecture ablation studies
```

---

## Evaluation

### Standard Evaluation

```bash
cd HiddenObjectv2

python eval.py \
    --checkpoint logs/heatpulse_vmamba_seed42/ckpt/best.pth \
    --dataset hiddenfruit_heatpulse \
    --devices 0
```

**Metrics reported:**
- `mIoU`, `mAcc` — standard segmentation
- `S_α` — structure measure
- `F_β^w` — weighted F-measure
- Detection rate (IoU > 0) and count MAE
- Latency (ms) on device

### Specialized Evaluation Scripts

```bash
# SNR boundary validation (reproduces Table / Fig. snr_boundary)
python tools/eval_snr_boundary.py \
    --ckpt logs/heatpulse_vmamba_seed42/ckpt/best.pth \
    --data-dir datasets/KFuji_HiddenFruits \
    --backbone vmamba_tiny --num-frames 8 \
    --out-json logs/snr_boundary_kfuji.json

python tools/eval_snr_boundary.py \
    --ckpt logs/flir_person_vmamba/ckpt/best.pth \
    --data-dir datasets/FLIR_ADAS_Person \
    --backbone vmamba_tiny --img-h 373 --img-w 548 --num-frames 4 \
    --out-json logs/snr_boundary_flir_person.json

# Adversarial robustness
python tools/eval_adversarial.py \
    --ckpt logs/flir_person_vmamba/ckpt/best.pth \
    --data-dir datasets/FLIR_ADAS_Person \
    --eps-list 0.01 0.05 0.10 0.20

# Cross-material generalization (person → vehicle, vehicle → person)
python tools/eval_cross_material.py \
    --ckpt-person logs/flir_person_vmamba/ckpt/best.pth \
    --ckpt-vehicle logs/flir_vehicle_vmamba/ckpt/best.pth \
    --data-dir-person datasets/FLIR_ADAS_Person \
    --data-dir-vehicle datasets/FLIR_ADAS_Vehicle

# Temporal ablation (T=1,2,4,8 frames)
bash scripts/run_ijcv_temporal_ablation.sh

# Occlusion robustness
python tools/eval_occlusion_analysis.py \
    --ckpt logs/heatpulse_vmamba_seed42/ckpt/best.pth \
    --data-dir datasets/HiddenFruits_HeatPulse_Occ

# Leave-One-Test-Out cross-species (apple → orange, pear)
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
cd HiddenObjectv2

# Export to ONNX + TensorRT
python tools/export_edge.py \
    --ckpt logs/heatpulse_stub_seed42/ckpt/best.pth \
    --backbone stub --img-h 480 --img-w 640 \
    --out-dir export/stub_release

# Calibrate on Jetson
python tools/jetson_calibrate.py --export-dir export/stub_release

# Deploy
bash tools/jetson_deploy.sh export/stub_release
```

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
