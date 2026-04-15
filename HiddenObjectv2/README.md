# HiddenObjectv2 — HiddenObject Physics-Guided Code

This directory contains all training, evaluation, and analysis code for the HiddenObject framework.
For installation and high-level reproducibility instructions, see the [top-level README](../README.md).

---

## Directory Layout

```
HiddenObjectv2/
├── train.py                   Main 2-stage trainer (Stage 1 PDE pretrain + Stage 2 fine-tune)
├── eval.py                    Full evaluation suite (mIoU, mAcc, S_α, F_β^w, count MAE)
├── train_privacy.py           Privacy-guided training variant
├── evaluate_privacy.py        Privacy metrics (membership inference, attribute inference)
├── environment.yml            Conda environment (Python 3.10, PyTorch 2.1, CUDA 12.1)
│
├── configs/
│   └── config_hiddenfruits.py Full config (dataset paths, model hyper-params, training schedule)
│
├── models/
│   ├── builder.py             Model factory — assembles full HiddenObjectsTask2 from config
│   ├── encoders/
│   │   └── physics_encoder.py PhysicsEncoder: 3D-conv thermal encoder → α(x,y), k(x,y) maps
│   ├── fusion/
│   │   └── pcaf.py            PCAF: Multi-scale Physics-Guided Cross-Attention Fusion
│   ├── decoders/
│   │   └── physics_decoder.py PhysicsDecoder: FPN decoder with FiLM conditioning from f_phy
│   └── attention/
│       └── count_guided_attention.py CGA gate with learnable γ (SNR diagnostic)
│
├── losses/
│   └── physics_loss.py        PDE residual loss + contrastive thermal loss
│
├── dataloader/
│   └── thermal_sequence_dataset.py  PyTorch Dataset: RGB + thermal sequence + label + count
│
├── tools/                     Per-task utilities (see table below)
└── scripts/                   Shell scripts for complete experiment pipelines
```

---

## Tools Reference

### Training

| Script | Purpose | Key Args |
|--------|---------|----------|
| `tools/train_synthetic.py` | Standalone trainer (stub or VMamba backbone) | `--backbone`, `--data-dir`, `--stage1-epochs`, `--stage2-epochs` |
| `tools/pretrain_physics_unlabeled.py` | Self-supervised physics pre-training only | `--thermal-dir`, `--epochs` |
| `tools/train_rgb_baseline.py` | RGB-only baseline (DeepLabV3+ / U-Net) | `--arch`, `--data-dir` |

### Dataset Preparation

| Script | Converts | Output |
|--------|---------|--------|
| `tools/prepare_kfuji.py` | KFuji RGB-DS → HiddenFruits format | `datasets/KFuji_HiddenFruits/` |
| `tools/prepare_flir_adas_thermal.py` | FLIR ADAS v2 zip → person/vehicle splits | `datasets/FLIR_ADAS_{Person,Vehicle}/` |
| `tools/prepare_cart.py` | CART raw → standard format | `datasets/CART/` |
| `tools/prepare_new_datasets.py` | Generic new dataset converter | configurable |
| `tools/prepare_v1_data.py` | Convert to v1 baseline format | `datasets_v1/` |
| `tools/preprocess_hiddenfruit_real.py` | Real orchard near-IR → thermal mapping | `datasets/HiddenFruits_Real/` |
| `tools/rescale_thermal_contrast.py` | Rescale thermal contrast for low-contrast variant | in-place |
| `tools/generate_synthetic_data.py` | Synthesize thermal sequences from PDE | `datasets/HiddenFruits_SynTrain/` |
| `tools/make_loto_splits.py` | Leave-One-Test-Out train/test splits | modifies `{train,test}.txt` |
| `tools/download_datasets.sh` | Download public datasets (requires academic access) | — |

### Evaluation

| Script | Measures | Key Args |
|--------|---------|----------|
| `tools/eval_snr_boundary.py` | Detection rate vs. thermal SNR quintile | `--ckpt`, `--data-dir`, `--out-json` |
| `tools/eval_adversarial.py` | mIoU under FGSM/PGD thermal perturbations | `--eps-list`, `--steps` |
| `tools/eval_cross_material.py` | Cross-material transfer (person↔vehicle) | `--ckpt-person`, `--ckpt-vehicle` |
| `tools/eval_cross_mode.py` | Active (heat-pulse) ↔ passive (diurnal) transfer | `--ckpt`, `--mode` |
| `tools/eval_cross_species.py` | Leave-one-out cross-fruit transfer | `--ckpt`, `--species` |
| `tools/eval_occlusion_analysis.py` | Occlusion robustness by occlusion level | `--ckpt`, `--data-dir` |
| `tools/eval_difficulty_split.py` | Per-difficulty-tier metrics | `--ckpt`, `--tier` |
| `tools/eval_tta.py` | Test-time augmentation (flip/scale) | `--ckpt`, `--scales` |
| `tools/eval_trivial_baseline.py` | Trivial baselines (mean prediction, etc.) | `--data-dir` |
| `tools/eval_flir_detailed.py` | Detailed FLIR ADAS per-class metrics | `--ckpt`, `--data-dir` |
| `tools/aggregate_ijcv_results.py` | Consolidate all experiment JSON results → tables | `--log-dir` |
| `tools/smoke_test.py` | End-to-end sanity check (no real data needed) | `--device`, `--data-dir` |

### Visualization

| Script | Output |
|--------|--------|
| `tools/viz_physics_maps.py` | Estimated α(x,y) and k(x,y) overlays |
| `tools/viz_failure_cases.py` | Grid of failure cases colored by IoU |
| `tools/generate_hiddenfruit_viz.py` | RGB | Thermal T=0 | Thermal T=N-1 | GT | Pred figure |
| `tools/generate_qualitative_figures.py` | Multi-row qualitative comparison grid |
| `tools/generate_sample_viz.py` | Input/output sample thumbnails |
| `tools/generate_cga_figures.py` | CGA attention map visualization |
| `tools/generate_flir_adas_viz.py` | FLIR ADAS qualitative results |

### Edge Deployment

| Script | Purpose |
|--------|---------|
| `tools/export_edge.py` | Export to ONNX + TensorRT (INT8/FP16) |
| `tools/jetson_calibrate.py` | INT8 calibration for Jetson Orin |
| `tools/jetson_deploy.sh` | Deploy and benchmark on Jetson |

---

## Reproducing IJCV Results Step by Step

### 0. Setup

```bash
conda activate hiddenobjectv2
cd HiddenObjectv2
export CUDA_VISIBLE_DEVICES=0   # adjust to your GPU
```

### 1. Prepare all datasets

```bash
# Synthetic (no download needed)
python tools/generate_synthetic_data.py \
    --n-train 1000 --n-test 200 --height 480 --width 640 --frames 8

# Real datasets (download first; see tools/download_datasets.sh)
python tools/prepare_kfuji.py        --src /data/KFuji_RGB-DS --dst datasets/KFuji_HiddenFruits
python tools/prepare_flir_adas_thermal.py --src /data/FLIR_ADAS_v2 \
    --dst-person datasets/FLIR_ADAS_Person --dst-vehicle datasets/FLIR_ADAS_Vehicle
python tools/prepare_cart.py         --src /data/CART_raw    --dst datasets/CART
```

### 2. Physics pre-training (unlabeled thermal, Stage 1 only)

```bash
python tools/pretrain_physics_unlabeled.py \
    --thermal-dir datasets/KFuji_HiddenFruits/Thermal \
    --epochs 50 --lr 1e-3 \
    --out-dir logs/pretrain_physics_kfuji
```

### 3. Full training — HiddenFruits HeatPulse (primary benchmark)

```bash
for SEED in 42 43 44; do
  python tools/train_synthetic.py \
    --data-dir datasets/KFuji_HiddenFruits \
    --backbone vmamba_tiny \
    --stage1-epochs 30 --stage2-epochs 200 \
    --batch-size 4 --lr 6e-5 \
    --seed $SEED \
    --log-dir logs/kfuji_vmamba_seed${SEED}
done
```

### 4. FLIR ADAS experiments

```bash
# Person (in-domain)
python train.py \
    --dataset flir_person --backbone vmamba_tiny --devices 0 \
    --stage1-epochs 20 --epochs 150 --batch-size 4 --lr 6e-5 \
    --log-dir logs/flir_person_vmamba --seed 42

# Vehicle (in-domain)
python train.py \
    --dataset flir_vehicle --backbone vmamba_tiny --devices 0 \
    --stage1-epochs 20 --epochs 150 --batch-size 4 --lr 6e-5 \
    --log-dir logs/flir_vehicle_vmamba --seed 42
```

### 5. Cross-material generalization

```bash
python tools/eval_cross_material.py \
    --ckpt-person  logs/flir_person_vmamba/ckpt/best.pth \
    --ckpt-vehicle logs/flir_vehicle_vmamba/ckpt/best.pth \
    --data-dir-person  datasets/FLIR_ADAS_Person \
    --data-dir-vehicle datasets/FLIR_ADAS_Vehicle \
    --backbone vmamba_tiny
```

### 6. Temporal ablation (T = 1, 2, 4, 8 frames)

```bash
bash scripts/run_ijcv_temporal_ablation.sh
```

### 7. SNR boundary validation

```bash
python tools/eval_snr_boundary.py \
    --ckpt  logs/kfuji_vmamba_seed42/ckpt/best.pth \
    --data-dir datasets/KFuji_HiddenFruits \
    --backbone vmamba_tiny --num-frames 8 \
    --out-json logs/snr_boundary_kfuji.json

python tools/eval_snr_boundary.py \
    --ckpt  logs/flir_person_vmamba/ckpt/best.pth \
    --data-dir datasets/FLIR_ADAS_Person \
    --backbone vmamba_tiny --img-h 373 --img-w 548 --num-frames 4 \
    --out-json logs/snr_boundary_flir_person.json
```

### 8. Adversarial robustness

```bash
python tools/eval_adversarial.py \
    --ckpt logs/flir_person_vmamba/ckpt/best.pth \
    --data-dir datasets/FLIR_ADAS_Person \
    --backbone vmamba_tiny --img-h 373 --img-w 548 \
    --eps-list 0.01 0.05 0.10 0.20 0.50 \
    --out-json logs/adversarial_flir_person.json
```

### 9. HiddenFruits_Real fine-tuning

```bash
python tools/train_synthetic.py \
    --data-dir datasets/HiddenFruits_Real \
    --backbone vmamba_tiny \
    --ckpt logs/kfuji_vmamba_seed42/ckpt/best.pth \
    --stage1-epochs 5 --stage2-epochs 30 \
    --batch-size 2 --lr 2e-5 \
    --log-dir logs/hiddenfruit_real_seed42 --seed 42
```

### 10. Aggregate all results

```bash
python tools/aggregate_ijcv_results.py \
    --log-dir logs/ \
    --out-dir logs/ijcv_summary/
```

---

## Model Architecture Details

### PhysicsEncoder

- **Input:** LWIR thermal sequence `[B, T, H, W]` + RGB `[B, 3, H, W]`
- **3D Conv branch** extracts spatiotemporal dynamics from T-frame burst
- **2D Conv branch** extracts spatial context from RGB
- **Outputs:** per-pixel `α(x,y)`, `k(x,y)` maps + physics feature `f_phy [B, C, H, W]`
- **Stage 1 training:** PDE residual loss — no labels required

### Count-Guided Spatial Attention (CGA)

- Reweights `f_phy` via `f_phy* = f_phy * (1 + γ · attn)`
- Learnable scalar `γ` tracks dataset-level SNR (7.2× range on CNN backbone)
- Auxiliary count prediction head: `n̂_early` (training signal only)

### Multi-Scale PCAF

- Queries ← `f_phy*`; Keys/Values ← `f_vis` (4-scale FPN from VMamba)
- Physics-Guided Cross-Attention (PGCA) + Spatial-Guided Cross-Attention (SGCA)
- Applied at all 4 FPN scales for multi-resolution physics integration

### FPN Decoder + FiLM (PhysicsDecoder)

- Top-down FPN decoder with skip connections
- FiLM conditioning: `f_phy` provides per-FPN-level scale and shift offsets
- **Output heads:** segmentation mask + count estimate

---

## Environment Details

```
Python  3.10
PyTorch 2.1.0  +  CUDA 12.1
torchvision     0.16.0
timm            0.4.12   (exact version required for VMamba backbone)
mamba-ssm       ≥ 2.0.0
causal-conv1d   ≥ 1.2.0
scipy, numpy, opencv-python, tqdm, tensorboardX
```

> **Note on CUDA extension:** The `selective_scan_cuda` CUDA extension must be compiled
> from source (`cd models/encoders/selective_scan && pip install -e .`).
> Pre-built wheels are NOT available; compilation requires `nvcc` matching your CUDA version.

---

## Troubleshooting

**`ImportError: selective_scan_cuda`**
```bash
cd models/encoders/selective_scan
pip install -e .
```

**CUDA out of memory during training**
```bash
# Reduce batch size or enable gradient checkpointing
python tools/train_synthetic.py ... --batch-size 2 --grad-checkpoint
# Or set allocator config (required for 7×7 SGCA kernel)
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:1280
```

**`ModuleNotFoundError: No module named 'models'` when running from tools/**
```bash
# Always run from HiddenObjectv2/ root, not from tools/
cd /path/to/HiddenObject-PhysicsGuided/HiddenObjectv2
python tools/train_synthetic.py ...
```
