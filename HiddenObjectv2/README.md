# HiddenObjectv2 — HiddenObject Physics-Guided Code

This directory contains all training, evaluation, and analysis code for the HiddenObject framework.
For installation and high-level reproducibility instructions, see the [top-level README](../README.md).

Every command in both READMEs runs from this folder, the code root. After cloning, that is
`cd HiddenObjectv2/HiddenObjectv2`.

---

## Directory Layout

```
HiddenObjectv2/
├── train.py                   Config-driven 2-stage trainer (reads configs/config_hiddenfruits.py)
├── eval.py                    Evaluation with the config's model (mIoU, mAcc, S_α, F_β^w, count MAE)
├── train_privacy.py           Privacy-guided training variant
├── evaluate_privacy.py        Privacy check: fruit mIoU and zero-shot FLIR Person mIoU
├── v1_train.py                V1 baseline training (standard RGB-T, no physics)
├── v1_eval.py                 V1 baseline evaluation
├── v1_eval_cross_material.py  V1 baseline cross-material evaluation
├── requirements_v1.txt        Package list for the V1 baseline
├── environment.yml            Conda environment (Python 3.10, PyTorch 2.1, CUDA 12.1)
│
├── configs/
│   ├── config_hiddenfruits.py Config of train.py and eval.py (dataset paths, model, schedule)
│   └── config_*.py            V1 baseline configs (FLIR Person/Vehicle, occluded fruit, ...)
│
├── models/
│   ├── builder.py             Model factory — assembles full HiddenObjectsTask2 from config
│   ├── encoders/
│   │   ├── physics_encoder.py PhysicsEncoder: 3D-conv thermal encoder → α(x,y), k(x,y) maps
│   │   ├── dual_vmamba.py     VMamba backbone (tiny, small, base)
│   │   ├── vmamba.py          Core SSM layers
│   │   └── selective_scan/    CUDA kernel: source and a prebuilt binary (CPython 3.10, Linux x86-64)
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
│   ├── thermal_sequence_dataset.py  PyTorch Dataset: RGB + thermal sequence + label + count
│   └── RGBXDataset.py               V1 baseline dataset: RGB-X pairs
│
├── engine/                    Training engine, logger, V1 evaluator
├── utils/                     Shared utilities (LR schedules, metrics, ...)
│
├── tools/                     Per-task utilities (see table below)
└── scripts/                   Shell scripts for complete experiment pipelines (see Experiment Scripts)
```

---

## Tools Reference

### Training

| Script | Purpose | Key Args |
|--------|---------|----------|
| `tools/train_synthetic.py` | Trainer used by the experiment scripts (stub or VMamba backbone) | `--backbone`, `--data-dir`, `--stage1-epochs`, `--stage2-epochs`, `--stage2-only CKPT`, `--num-frames`, `--img-h`, `--img-w` |
| `tools/pretrain_physics_unlabeled.py` | Self-supervised physics pre-training only | `--data-dir`, `--dataset-format`, `--extra-dirs`, `--epochs`, `--out-ckpt` |
| `tools/pretrain_physics_flir_combined.sh` | Physics pre-training on FLIR ADAS v2 + LLVIP + KFuji | `--epochs`, `--batch-size`, `--lr`, `--stage2` |
| `tools/train_rgb_baseline.py` | RGB-only baseline (DeepLabV3+ / U-Net) | `--arch {unet,deeplabv3p}`, `--data-dir` |

`tools/train_synthetic.py` does not read a config file; every setting is a command-line flag.
`--stage2-only CKPT` skips Stage 1 and loads every weight in `CKPT` whose name and shape match, so it
accepts a Stage 1 physics checkpoint or a full model checkpoint. Checkpoints go to
`<log-dir>/ckpt/` (`best.pth`, `s2_epoch_030.pth`, ...).

`train.py` is a separate, config-driven trainer. It always loads `configs/config_hiddenfruits.py`
(dataset `datasets/HiddenFruits`, VMamba-Small backbone), and dataset, backbone, epochs, batch size and
learning rate are changed in that file. On the command line it accepts only `--ablate_alpha`,
`--ablate_k`, `-d/--devices`, `-c/--continue`, `-p/--port`, `--local-rank` and `-n/--dataset_name`
(the dataset name is ignored). An epoch runs `num_train_imgs // batch_size + 1` iterations, or one pass
over the training set if that is shorter. Checkpoints are written during Stage 2 only, and a run keeps
only its best epoch (`epoch-<N>.pth`, with `epoch-last.pth` linked to it); `--continue <checkpoint>`
resumes from one, skipping Stage 1. Runs share one log folder, so move or delete old checkpoints before
starting a new run without `--continue`. The checkpoint records the `--ablate_alpha` / `--ablate_k`
setting, and a resume with different flags is refused.

### Dataset Preparation

| Script | Purpose | Output |
|--------|---------|--------|
| `tools/prepare_kfuji.py` | KFuji RGB-DS → HiddenFruits format, box or ellipse masks (`--mask-type`) | `--out-dir` |
| `tools/prepare_flir_adas_thermal.py` | Extracted FLIR ADAS v2 → person/vehicle splits | `<out-root>/FLIR_ADAS_{Person,Vehicle}/` |
| `tools/prepare_cart.py` | CART raw → standard format | `datasets/CART/` |
| `tools/prepare_new_datasets.py` | IRTPVC, CART and CitrusFarm → 373×548 (`--dataset`) | `datasets/{IRTPVC,CART,CitrusFarm}_HR/` |
| `tools/prepare_v1_data.py` | Convert to v1 baseline format | `datasets_v1/` |
| `tools/rescale_thermal_contrast.py` | Rescale thermal contrast for low-contrast variant | `--dst` (`--src` is not changed) |
| `tools/generate_synthetic_data.py` | Synthesize thermal sequences from PDE | `--out-dir` (default `datasets/HiddenFruits/`) |
| `tools/make_loto_splits.py` | Leave-One-Tree-Out train/test splits | `<data-dir>/splits_loto/fold_<tree>/{train,test}.txt` |
| `tools/download_datasets.sh` | Download LLVIP (`--llvip`); print the manual FLIR ADAS v2 steps (`--flir`) | `<out-dir>/LLVIP/` |

### Evaluation

| Script | Measures | Key Args |
|--------|---------|----------|
| `tools/eval_snr_boundary.py` | Detection rate vs. thermal SNR quintile | `--ckpt`, `--data-dir`, `--out-json` |
| `tools/eval_adversarial.py` | mIoU under FGSM/PGD thermal perturbations | `--ckpt`, `--data-dir`, `--epsilons a,b,c`, `--pgd-steps` |
| `tools/eval_cross_material.py` | Cross-material transfer (person↔vehicle), one direction per call | `--ckpt`, `--data-dir`, `--name` |
| `tools/eval_cross_mode.py` | Active (heat-pulse) ↔ passive (diurnal) transfer | `--ckpt`, `--data-dir`; or `--compare` with `--ckpt-hp`, `--ckpt-pa`, `--data-hp`, `--data-pa` |
| `tools/eval_cross_species.py` | Zero-shot transfer to another fruit species | `--ckpt`, `--data-dir`, `--name` |
| `tools/eval_occlusion_analysis.py` | Occlusion robustness, stratified by difficulty of the trivial baseline | `--ckpt`, `--data-dir`, `--out-json` |
| `tools/eval_difficulty_split.py` | Metrics on easy and hard subsets of the test set, ranked by the trivial baseline | `--checkpoint`, `--data-dir`, `--test-file`, `--gpu` |
| `tools/eval_tta.py` | Test-time augmentation (flip/scale) | `--checkpoint`, `--tta`, `--tta-scales a,b,c`, `--sweep` |
| `tools/eval_trivial_baseline.py` | Trivial baselines (all background, single-frame threshold, cooling-rate threshold) | `--data-dir`, `--split`, `--test-file` |
| `tools/eval_flir_detailed.py` | Detailed FLIR ADAS per-class metrics | `--ckpt`, `--data-dir`, `--name`, `--out-json` |
| `tools/aggregate_ijcv_results.py` | Consolidate results under `logs/` (training logs and JSON reports) → tables | `--out-dir` |
| `tools/smoke_test.py` | End-to-end sanity check (no real data needed) | `--device`, `--data-dir` |

Pass `--backbone`, `--img-h`, `--img-w` and `--num-frames` to match the checkpoint. The defaults differ:
`eval_cross_material.py`, `eval_cross_mode.py` and `eval_cross_species.py` use the stub backbone at
120×160; `eval_snr_boundary.py`, `eval_adversarial.py`, `eval_flir_detailed.py` and
`eval_occlusion_analysis.py` use VMamba-Tiny at 373×548.

`eval.py` (`--checkpoint`, `--devices`, `--save-preds`, `--allow-partial`, `--ablate_alpha`, `--ablate_k`)
builds the model from `configs/config_hiddenfruits.py` and evaluates on the dataset set there; it always
reports the average latency (`--benchmark-latency` is accepted and has no effect). It reads weights
written by `train.py` (key `model`) or by `tools/train_synthetic.py` (key `model_state`). If a model
weight is missing from the checkpoint or has a different shape, or the checkpoint holds weights the model
lacks, it lists the differences and stops; `--allow-partial` evaluates anyway. Three settings change no
weight and cannot be checked this way: image size and number of frames must be set in the config as in
training, and the alpha/k ablation is read from `train.py` checkpoints or, for other checkpoints, taken
from `--ablate_alpha` / `--ablate_k`. Checkpoints from `tools/train_synthetic.py` match only when the
config has the backbone, feature sizes and temporal PCAF setting they were trained with, so the
`tools/eval_*.py` scripts above, which take these on the command line, are usually simpler for them.

### Visualization

| Script | Output |
|--------|--------|
| `tools/viz_physics_maps.py` | Estimated α(x,y) and k(x,y) overlays |
| `tools/viz_failure_cases.py` | Successful and failed detections, sorted by IoU |
| `tools/generate_hiddenfruit_viz.py` | RGB, thermal T=0, thermal T=N-1, GT and prediction figure |
| `tools/generate_qualitative_figures.py` | Multi-row qualitative comparison grid |
| `tools/generate_sample_viz.py` | Input/output sample thumbnails |
| `tools/generate_cga_figures.py` | CGA curves: γ trajectory, losses, validation mIoU with and without CGA |
| `tools/generate_flir_adas_viz.py` | FLIR ADAS qualitative results |

### Edge Deployment

| Script | Purpose | Key Args |
|--------|---------|----------|
| `tools/export_edge.py` | Export to ONNX (`<out-dir>/model.onnx`), TorchScript and dynamic INT8, with benchmarks | `--checkpoint`, `--backbone`, `--out-dir`, `--onnx-h`, `--onnx-w` |
| `tools/jetson_calibrate.py` | INT8 calibration cache for TensorRT (runs on the Jetson) | `--onnx`, `--data-dir`, `--out-cache` |
| `tools/jetson_deploy.sh` | Build FP32/FP16/INT8 TensorRT engines and benchmark them on the Jetson | `--model`, `--backbone`, `--calib-dir`, `--no-profile` |

---

## Reproducing IJCV Results Step by Step

### 0. Setup

```bash
conda activate hiddenobjectv2
cd HiddenObjectv2/HiddenObjectv2   # the code root; skip this if you are already there
export CUDA_VISIBLE_DEVICES=0   # adjust to your GPU
```

### 1. Prepare all datasets

The top-level README links the download of `HiddenFruits_HeatPulse`, `HiddenFruits_Passive`,
`HiddenFruits_LowContrast` and `HiddenFruits_Real`. The release has no builder for `HiddenFruits_Real`.
The commands below generate the synthetic folders the scripts read, with the tool's default image size
and number of samples; the release does not record the values used for the paper. The tool writes into an
existing folder without asking, so skip the folders you downloaded.

```bash
# Synthetic (no download needed)
# datasets/HiddenFruits, the folder configs/config_hiddenfruits.py (train.py, eval.py) reads
python tools/generate_synthetic_data.py \
    --n-train 1000 --n-test 200 --height 480 --width 640 --frames 8

# Synthetic folders the experiment scripts read
python tools/generate_synthetic_data.py --out-dir datasets/HiddenFruits_HeatPulse --mode heat_pulse
python tools/generate_synthetic_data.py --out-dir datasets/HiddenFruits_Passive --mode passive
python tools/generate_synthetic_data.py --out-dir datasets/HiddenFruits_LowContrast --mode low_contrast --frames 8
python tools/generate_synthetic_data.py --out-dir datasets/HiddenFruits_HeatPulse_Occ --mode heat_pulse --occlude-rgb
```

```bash
# Real datasets (download first)
# KFuji RGB-DS, extracted to "datasets/preprocessed data"
python tools/prepare_kfuji.py --kfuji-dir "datasets/preprocessed data" \
    --out-dir datasets/KFuji_HiddenFruits_Ellipse --mask-type ellipse
python tools/prepare_kfuji.py --kfuji-dir "datasets/preprocessed data" \
    --out-dir datasets/KFuji_HiddenFruits_BBox --mask-type box

# FLIR ADAS v2, extracted to datasets/FLIR_ADAS_v2. Each call writes FLIR_ADAS_Person and FLIR_ADAS_Vehicle
python tools/prepare_flir_adas_thermal.py --flir-root datasets/FLIR_ADAS_v2 \
    --out-root datasets --height 120 --width 160
python tools/prepare_flir_adas_thermal.py --flir-root datasets/FLIR_ADAS_v2 \
    --out-root datasets_hr --height 373 --width 548

# CART: needs datasets/CART_raw/labeled_rgbt_pairs and the CART repository cloned to datasets/CART_raw/repo
python tools/prepare_cart.py --cart-root datasets/CART_raw --out-root datasets

# CitrusFarm: reads datasets/CitrusFarm/CitrusFarm_processed, writes datasets/CitrusFarm_HR
python tools/prepare_new_datasets.py --dataset citrusfarm

# LLVIP: downloads to datasets/LLVIP (run "pip install huggingface_hub" first)
bash tools/download_datasets.sh --out-dir datasets/ --llvip
```

`datasets/KFuji_HiddenFruits` is the variant the scripts call "true GT". The release does not record how
its masks were made: `tools/prepare_kfuji.py` offers only box and ellipse masks. That folder is also the
tool's default `--out-dir`, so always pass `--out-dir`. The low-contrast KFuji variant is derived from it:

```bash
python tools/rescale_thermal_contrast.py \
    --src datasets/KFuji_HiddenFruits --dst datasets/KFuji_HiddenFruits_LowContrast \
    --scale 0.2 --noise-std 0.10 --seed 42
```

`tools/prepare_new_datasets.py` expects CitrusFarm frames already converted to one `.npy` file per frame
in `CitrusFarm_processed/Thermal/`. The release has no script for that conversion.

### 2. Physics pre-training (unlabeled thermal, Stage 1 only)

The experiment scripts read three Stage 1 checkpoints.

```bash
# FLIR ADAS v2 + LLVIP + KFuji → logs/physics_pretrain_flir_combined/physics_encoder.pth
# (the command that tools/pretrain_physics_flir_combined.sh runs after checking the datasets)
python tools/pretrain_physics_unlabeled.py \
    --data-dir datasets/FLIR_ADAS_v2 --dataset-format flir --split train \
    --extra-dirs datasets/LLVIP/infrared/train,datasets/KFuji_HiddenFruits_Ellipse \
    --epochs 15 --batch-size 2 --lr 6e-4 \
    --crop-h 256 --crop-w 256 --num-workers 4 \
    --out-ckpt logs/physics_pretrain_flir_combined/physics_encoder.pth

# LLVIP + KFuji → logs/physics_pretrain_combined/physics_encoder.pth
python tools/pretrain_physics_unlabeled.py \
    --data-dir datasets/LLVIP --dataset-format llvip \
    --extra-dirs datasets/KFuji_HiddenFruits_Ellipse \
    --epochs 50 --batch-size 4 --crop-h 256 --crop-w 256 \
    --out-ckpt logs/physics_pretrain_combined/physics_encoder.pth

# CitrusFarm → logs/physics_pretrain_citrusfarm/physics_encoder.pth
python tools/pretrain_physics_unlabeled.py \
    --data-dir datasets/CitrusFarm_HR --dataset-format kfuji --split train \
    --out-ckpt logs/physics_pretrain_citrusfarm/physics_encoder.pth
```

- **LLVIP + KFuji:** this is the command `tools/download_datasets.sh` prints at its end ("Option A").
  A crop is required, because a batch that mixes LLVIP and KFuji images fails when their sizes differ.
  256×256 is the crop of `tools/pretrain_physics_flir_combined.sh`; the crop size of the original run is
  not recorded.
- **CitrusFarm:** the release contains no command for this checkpoint. The one above uses the tool's
  defaults (30 epochs, batch size 4, learning rate 6e-4, 4 frames); the original settings are not
  recorded.

### 3. Full training — KFuji hidden fruits (primary benchmark)

The v5 run of `scripts/run_all_full_res.sh` (ellipse masks, 373×548):

```bash
python tools/train_synthetic.py \
    --data-dir datasets/KFuji_HiddenFruits_Ellipse \
    --backbone vmamba_tiny \
    --stage2-only logs/physics_pretrain_combined/physics_encoder.pth \
    --stage2-epochs 30 --batch-size 4 \
    --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
    --log-dir logs/kfuji_vmamba_v5_full --val-every 5
```

Three seeds with both stages, on the "true GT" variant. This loop is not part of a released script and
trains on crops at the tool's default size (120×160, 4 frames):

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

The seed 42 runs of `scripts/run_ijcv_multiseed_flir.sh`, which also trains seeds 43 and 44:

```bash
# Person (in-domain)
python tools/train_synthetic.py \
    --data-dir datasets_hr/FLIR_ADAS_Person \
    --backbone vmamba_tiny \
    --stage2-only logs/physics_pretrain_flir_combined/physics_encoder.pth \
    --stage2-epochs 30 --batch-size 2 --num-frames 4 \
    --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
    --val-every 5 --ckpt-every 10 \
    --seed 42 --log-dir logs/multiseed_flir_person_seed42

# Vehicle (in-domain)
python tools/train_synthetic.py \
    --data-dir datasets_hr/FLIR_ADAS_Vehicle \
    --backbone vmamba_tiny \
    --stage2-only logs/physics_pretrain_flir_combined/physics_encoder.pth \
    --stage2-epochs 30 --batch-size 2 --num-frames 4 \
    --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
    --val-every 5 --ckpt-every 10 \
    --seed 42 --log-dir logs/multiseed_flir_vehicle_seed42
```

### 5. Cross-material generalization

One call per direction. The checkpoints come from step 4; the epoch, resolution and frame count are those
of `scripts/run_ijcv_eval_flir_detailed.sh`.

```bash
# Person → Vehicle
python tools/eval_cross_material.py \
    --ckpt logs/multiseed_flir_person_seed42/ckpt/s2_epoch_030.pth \
    --data-dir datasets_hr/FLIR_ADAS_Vehicle \
    --backbone vmamba_tiny --img-h 373 --img-w 548 --num-frames 4 \
    --name "Person->Vehicle"

# Vehicle → Person
python tools/eval_cross_material.py \
    --ckpt logs/multiseed_flir_vehicle_seed42/ckpt/s2_epoch_030.pth \
    --data-dir datasets_hr/FLIR_ADAS_Person \
    --backbone vmamba_tiny --img-h 373 --img-w 548 --num-frames 4 \
    --name "Vehicle->Person"
```

`scripts/run_ijcv_eval_flir_detailed.sh` runs both in-domain and both cross-material evaluations with
per-class and size-stratified IoU:

```bash
PERSON_CKPT=logs/multiseed_flir_person_seed42/ckpt/s2_epoch_030.pth \
VEHICLE_CKPT=logs/multiseed_flir_vehicle_seed42/ckpt/s2_epoch_030.pth \
bash scripts/run_ijcv_eval_flir_detailed.sh
```

### 6. Temporal ablation (T = 1, 2, 4, 8 frames)

```bash
bash scripts/run_ijcv_temporal_ablation.sh
```

This runs T = 1, 2, 4, 8 on HiddenFruits_LowContrast and T = 1, 2, 4 on FLIR Person, whose sequences have
4 frames.

### 7. SNR boundary validation

```bash
python tools/eval_snr_boundary.py \
    --ckpt  logs/kfuji_vmamba_v5_full/ckpt/best.pth \
    --data-dir datasets/KFuji_HiddenFruits_Ellipse \
    --backbone vmamba_tiny --img-h 373 --img-w 548 --num-frames 4 \
    --out-json logs/snr_boundary_kfuji.json

python tools/eval_snr_boundary.py \
    --ckpt  logs/multiseed_flir_person_seed42/ckpt/best.pth \
    --data-dir datasets_hr/FLIR_ADAS_Person \
    --backbone vmamba_tiny --img-h 373 --img-w 548 --num-frames 4 \
    --out-json logs/snr_boundary_flir_person.json
```

### 8. Adversarial robustness

Settings from `scripts/run_ijcv_eval_adversarial_flir.sh`; the checkpoint comes from step 4.

```bash
python tools/eval_adversarial.py \
    --ckpt logs/multiseed_flir_person_seed42/ckpt/s2_epoch_030.pth \
    --data-dir datasets_hr/FLIR_ADAS_Person \
    --backbone vmamba_tiny --img-h 373 --img-w 548 --num-frames 4 \
    --epsilons 0.001,0.005,0.01,0.02,0.05,0.1 --pgd-steps 10 \
    --name "FLIR Person VMamba-Tiny" \
    --out-json logs/adversarial_flir_person_vmamba.json
```

### 9. HiddenFruits_Real fine-tuning

`scripts/run_phase0_real_seeds.sh` trains seeds 42, 43 and 44. Its command for seed 42 is below. The
original launch command is not in the release; the script reconstructs it from phases 2 and 3.
The Stage 1 checkpoint is the CitrusFarm one from step 2.

```bash
python tools/train_synthetic.py \
    --data-dir datasets/HiddenFruits_Real \
    --backbone vmamba_tiny \
    --stage2-only logs/physics_pretrain_citrusfarm/physics_encoder.pth \
    --stage2-epochs 30 --batch-size 2 --num-frames 8 \
    --img-h 480 --img-w 360 --lr 6e-5 --num-workers 4 \
    --val-every 5 --ckpt-every 10 \
    --seed 42 --log-dir logs/hiddenfruit_real_seed42
```

### 10. Aggregate all results

```bash
python tools/aggregate_ijcv_results.py
```

It reads `logs/` under the code root, prints the tables and writes `logs/ijcv_revision_summary.json`.
`--out-dir` changes where the summary is written; the folder must already exist.

---

## Experiment Scripts

`scripts/run_*.sh` run the complete experiments. Activate the environment and start them from the code
root (they also change to it themselves), for example:

```bash
bash scripts/run_all_full_res.sh
bash scripts/run_ijcv_multiseed_flir.sh person
bash scripts/run_ijcv_all.sh phase2 phase3
```

Before the first experiment, each script checks its inputs, lists the missing ones with a hint, and stops
with exit code 1. `run_ijcv_all.sh` checks only the inputs it reads itself; the scripts it calls check their
own when they start (see the notes below the table). Runs can take days, so start them inside `tmux`, `screen` or `nohup`.

Environment variables:

| Variable | Meaning |
|----------|---------|
| `PYTHON` | Interpreter (default: `python` of the active environment) |
| `GPU_A`, `GPU_B` | GPU indices (default 0 and 1) for the phase scripts, `run_all_full_res.sh`, `run_bboxGT.sh`, `run_trueGT.sh`, `run_loto.sh` and `run_occ_cgattn.sh`. On a single-GPU machine set `GPU_B` equal to `GPU_A`; jobs that would run in parallel then run one after the other |
| `CUDA_VISIBLE_DEVICES` | GPU for `run_ablations.sh` and the `run_ijcv_*.sh` scripts (default 0 for the latter), which run one job at a time and ignore `GPU_A` and `GPU_B` |
| `SKIP_PREFLIGHT=1` | Turn the missing-input error into a warning |
| `PERSON_CKPT`, `VEHICLE_CKPT` | FLIR checkpoints for the `run_ijcv_eval_*.sh` scripts and phase 1 of `run_ijcv_all.sh` |
| `HEATPULSE_CKPT`, `PASSIVE_CKPT` | Synthetic-data checkpoints for `run_phase1_zeroshot.sh` and `run_all_phases.sh` |

"Step 1" and "step 2" in the last column refer to the walk-through above. Every script that trains a
VMamba model also needs the ImageNet weights described under [Environment Details](#environment-details).
These scripts check for that file.

| Script | What it runs | Inputs it needs | What produces each input |
|--------|--------------|-----------------|--------------------------|
| `run_all_full_res.sh` | On `GPU_A`, 4 VMamba-Tiny runs on KFuji at 373×548 (v5, v6 temporal PCAF, constant α, constant k). On `GPU_B`, 10 stub runs at 120×160 (heat-pulse vs. passive, cross-species, FLIR Person and Vehicle, with and without contrastive loss) | `datasets/KFuji_HiddenFruits_Ellipse`, `HiddenFruits_HeatPulse`, `HiddenFruits_Passive`, `FLIR_ADAS_Person`, `FLIR_ADAS_Vehicle`; `logs/physics_pretrain_combined`, `logs/physics_pretrain_flir_combined` | Datasets: step 1 (FLIR at 120×160). Checkpoints: step 2 |
| `run_ablations.sh [alpha\|k]` | Constant-α and constant-k ablations on KFuji at 128×192 | `datasets/KFuji_HiddenFruits_Ellipse`; `logs/physics_pretrain_flir_combined` | Step 1; step 2 |
| `run_bboxGT.sh` | The 4 KFuji runs of `run_all_full_res.sh` with box masks and batch size 2 | `datasets/KFuji_HiddenFruits_BBox`; `logs/physics_pretrain_combined`, `logs/physics_pretrain_flir_combined` | Step 1; step 2 |
| `run_trueGT.sh` | The same 4 runs on the "true GT" variant | `datasets/KFuji_HiddenFruits`; the same two checkpoints | Dataset: not recorded (step 1). Checkpoints: step 2 |
| `run_loto.sh` | Leave-One-Tree-Out cross-validation on KFuji: 3 folds with temporal PCAF, plus the trivial baselines on each fold | `datasets/KFuji_HiddenFruits`; `logs/physics_pretrain_flir_combined` | Dataset: not recorded (step 1). Checkpoint: step 2 |
| `run_occ_cgattn.sh` | On `GPU_B`: stub physics model and RGB-only U-Net and DeepLabV3+ on occluded RGB; stub runs with count-guided attention on heat-pulse and passive | `datasets/HiddenFruits_HeatPulse_Occ`, `HiddenFruits_HeatPulse`, `HiddenFruits_Passive` | Step 1 |
| `run_ijcv_all.sh [phase0 … phase4]` | Phase 0: V1 data preparation. Phase 1: the two `run_ijcv_eval_*.sh` scripts and the KFuji occlusion analysis. Phase 2: the two `run_ijcv_multiseed_*.sh` scripts. Phase 3: `run_ijcv_temporal_ablation.sh`. Phase 4: `run_ijcv_v1_baselines.sh` | Inputs of the scripts it calls; for phase 1 also `logs/kfuji_vmamba_v5_full/ckpt/s2_epoch_030.pth` and `datasets/KFuji_HiddenFruits` | See the rows of those scripts. KFuji checkpoint: `run_all_full_res.sh`. Dataset: not recorded (step 1) |
| `run_ijcv_multiseed_flir.sh [person\|vehicle]` | FLIR Person and Vehicle training at 373×548, seeds 42, 43, 44 | `datasets_hr/FLIR_ADAS_Person`, `datasets_hr/FLIR_ADAS_Vehicle`; `logs/physics_pretrain_flir_combined` | Step 1 (FLIR at 373×548); step 2 |
| `run_ijcv_multiseed_lowcontrast.sh [synthetic\|kfuji]` | Synthetic and KFuji low-contrast training, seeds 42, 43, 44 | `datasets/HiddenFruits_LowContrast`, `datasets/KFuji_HiddenFruits_LowContrast`; `logs/physics_pretrain_flir_combined` | Step 1; step 2 |
| `run_ijcv_temporal_ablation.sh [lowcontrast\|flir]` | T = 1, 2, 4, 8 on low contrast and T = 1, 2, 4 on FLIR Person | `datasets/HiddenFruits_LowContrast`, `datasets_hr/FLIR_ADAS_Person`; `logs/physics_pretrain_flir_combined` | Step 1; step 2 |
| `run_ijcv_eval_flir_detailed.sh` | Per-class and size-stratified FLIR evaluation, 2 in-domain and 2 cross-material | `datasets_hr/FLIR_ADAS_Person`, `datasets_hr/FLIR_ADAS_Vehicle`; `PERSON_CKPT`, `VEHICLE_CKPT` | Step 1; checkpoints: see below |
| `run_ijcv_eval_adversarial_flir.sh` | FGSM and PGD-10 on FLIR Person, 6 values of ε | `datasets_hr/FLIR_ADAS_Person`; `PERSON_CKPT` | Step 1; checkpoint: see below |
| `run_ijcv_v1_baselines.sh [flir_person\|flir_vehicle\|occluded]` | V1 baseline training on FLIR Person, FLIR Vehicle and occluded fruit; first converts all three datasets to `datasets_v1/` | `datasets_hr/FLIR_ADAS_Person`; for `flir_vehicle` also `datasets_hr/FLIR_ADAS_Vehicle`; for `occluded` and for all three also `datasets/HiddenFruits_HeatPulse_Occ_HR` (the conversion handles the datasets in this order and stops at the first missing one) | FLIR: step 1. `HiddenFruits_HeatPulse_Occ_HR`: the release records no command |
| `run_phase0_real_seeds.sh` | T = 8 reference runs on HiddenFruits_Real, seeds 42, 43, 44 (reconstructed command, see step 9) | `datasets/HiddenFruits_Real`; `logs/physics_pretrain_citrusfarm` | Data download; step 2 |
| `run_phase1_zeroshot.sh` | Zero-shot evaluation of 4 checkpoints (KFuji, heat-pulse, passive, FLIR Person) on HiddenFruits_Real | `datasets/HiddenFruits_Real`; `logs/kfuji_vmamba_v5_full/ckpt/best.pth`, `logs/multiseed_flir_person_seed42/ckpt/best.pth`, `HEATPULSE_CKPT`, `PASSIVE_CKPT` | Data download; `run_all_full_res.sh`; `run_ijcv_multiseed_flir.sh`; last two: see below |
| `run_phase2_temporal_ablation.sh` | T = 1, 2, 4 on HiddenFruits_Real, seed 42; the summary also reads the T = 8 run | `datasets/HiddenFruits_Real`; `logs/physics_pretrain_citrusfarm`; `logs/hiddenfruit_real_seed42/train.log` (summary only, not checked) | Data download; step 2; `run_phase0_real_seeds.sh` |
| `run_phase3_pretrain_ablation.sh` | Pretraining ablation on HiddenFruits_Real, seeds 42, 43, 44: without a pretrained checkpoint, and with the FLIR + LLVIP + KFuji one. The CitrusFarm variant is the phase 0 runs | `datasets/HiddenFruits_Real`; `logs/physics_pretrain_flir_combined` | Data download; step 2 |
| `run_all_phases.sh` | Phase 1, the phase 0 reference runs, phase 2, phase 3, then phase 4: the seed 42 reference run evaluated on FLIR Person and KFuji | Inputs of the four phase scripts; `datasets_hr/FLIR_ADAS_Person`, `datasets/KFuji_HiddenFruits_Ellipse` | See the rows of those scripts; step 1 |

`logs/physics_pretrain_*` stands for the file `physics_encoder.pth` in that folder.

**Checkpoints that no released script writes.** The defaults of `PERSON_CKPT`
(`logs/exp13_person_baseline_vmamba/ckpt/s2_epoch_030.pth`), `VEHICLE_CKPT`
(`logs/exp14_vehicle_baseline_vmamba/ckpt/s2_epoch_030.pth`), `HEATPULSE_CKPT`
(`logs/exp8_heatpulse_vmamba/ckpt/best.pth`) and `PASSIVE_CKPT`
(`logs/exp8_passive_vmamba/ckpt/best.pth`) are not produced by any script here. For the FLIR ones, use the
models that `run_ijcv_multiseed_flir.sh` trains, as in step 5. For the other two, train VMamba-Tiny on
`datasets/HiddenFruits_HeatPulse` and `datasets/HiddenFruits_Passive` with `tools/train_synthetic.py`; the
original settings are not recorded.

**Things to know before running:**

- The phase scripts delete the folders of their own earlier runs. `run_phase0_real_seeds.sh` keeps a seed
  folder whose `train.log` contains `Training complete` or that holds `ckpt/best.pth` (for example a
  downloaded checkpoint) and skips that seed; any other `logs/hiddenfruit_real_seed<SEED>` folder is deleted
  and the seed is trained from the start.
- In phase 3, the runs without a pretrained checkpoint only leave out `--stage2-only`, so
  `tools/train_synthetic.py` first runs its default 20 epochs of Stage 1 on HiddenFruits_Real.
- `run_ijcv_all.sh` goes on when a step fails, including a called script that stops at its input check.
  It lists the failed steps at the end and exits with code 1. The output of each step is in the
  `logs_phase*.txt` files in the code root.
- When a background job of a phase script fails, the script names the job's log file and stops after the
  other job of the pair has finished.
- Console output of the phase scripts' background jobs and of the two groups in `run_all_full_res.sh` goes
  to `logs/console/`.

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
scipy, numpy (< 2), opencv-python, tqdm, tensorboardX
einops, easydict, fvcore, pillow, tifffile, matplotlib, packaging, setuptools (< 81), onnx (< 1.18)
```

`mamba-ssm` (≥ 2.0.0) and `causal-conv1d` (≥ 1.2.0) are not installed by `environment.yml`: both build from
source and import torch while building, which fails inside `conda env create`. `models/encoders/vmamba.py`
tries to import `mamba_ssm` and continues without it. To install them, run after activation:
`pip install --no-build-isolation "causal-conv1d>=1.2.0" "mamba-ssm>=2.0.0"`.

> **Note on CUDA extension:** The repository includes a prebuilt `selective_scan_cuda` binary for
> CPython 3.10 on Linux x86-64
> (`models/encoders/selective_scan/selective_scan_cuda.cpython-310-x86_64-linux-gnu.so`), and the VMamba
> code loads this exact file. To rebuild it from source, run `pip install --no-build-isolation -e .` in
> `models/encoders/selective_scan`; compilation requires `nvcc` matching your CUDA version.

**VMamba ImageNet weights.** The VMamba backbones load ImageNet weights from a fixed path relative to
the code root. For VMamba-Tiny, download
[`vssmtiny_dp01_ckpt_epoch_292.pth`](https://github.com/MzeroMiko/VMamba/releases/download/%23v0cls/vssmtiny_dp01_ckpt_epoch_292.pth)
from the [v0 classification release](https://github.com/MzeroMiko/VMamba/releases/tag/%23v0cls) of the
official VMamba repository and save it as

```
pretrained/vmamba/vssmtiny_dp01_ckpt_epoch_292.pth
```

If the file is missing, the code only prints `Failed loading checkpoint form ...` and continues with a
randomly initialised backbone. `train.py` uses VMamba-Small by default and expects
`pretrained/vmamba/vssmsmall_dp03_ckpt_epoch_238.pth`.

Optional packages, not installed by `environment.yml`: `mamba-ssm` and `causal-conv1d` (see above),
`huggingface_hub` (LLVIP download), and `tensorrt` and `pycuda` (Jetson only).

---

## Troubleshooting

**`ImportError: selective_scan_cuda`**
```bash
# The included binary is for CPython 3.10 on Linux x86-64; this rebuilds it
cd models/encoders/selective_scan
pip install --no-build-isolation -e .
cd -
```

**CUDA out of memory during training**
```bash
# Reduce the batch size, here to 2 as in scripts/run_bboxGT.sh
python tools/train_synthetic.py \
    --data-dir datasets/KFuji_HiddenFruits_BBox \
    --backbone vmamba_tiny \
    --stage2-only logs/physics_pretrain_combined/physics_encoder.pth \
    --stage2-epochs 30 --batch-size 2 \
    --img-h 373 --img-w 548 --lr 6e-5 --num-workers 4 \
    --log-dir logs/kfuji_vmamba_v5_bboxGT --val-every 5
# Or set allocator config (required for 7×7 SGCA kernel)
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:1280
```

**`ModuleNotFoundError: No module named 'models'` when running from tools/**
```bash
# Always run from the code root (the inner HiddenObjectv2/ folder), not from tools/
cd /path/to/HiddenObjectv2/HiddenObjectv2
python tools/smoke_test.py
```
