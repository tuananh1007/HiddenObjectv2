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
│   │   ├── physics_encoder.py PhysicsEncoder: thermal sequence + RGB → α(x,y), k(x,y) maps, f_phy
│   │   ├── dual_vmamba.py     VMamba backbone (tiny, small, base)
│   │   ├── vmamba.py          Core SSM layers
│   │   ├── pretrained.py      Loading of the ImageNet weights; stops if they do not fit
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
├── scripts/                   Shell scripts for complete experiment pipelines (see Experiment Scripts)
└── tests/                     Unit tests: CPU, no downloads (python -m pytest tests -q)
```

---

## Tools Reference

### Training

| Script | Purpose | Key Args |
|--------|---------|----------|
| `tools/train_synthetic.py` | Trainer used by the experiment scripts (stub or VMamba backbone) | `--backbone`, `--data-dir`, `--stage1-epochs`, `--stage2-epochs`, `--stage2-only CKPT`, `--num-frames`, `--img-h`, `--img-w`; more below |
| `tools/pretrain_physics_unlabeled.py` | Self-supervised physics pre-training only | `--data-dir`, `--dataset-format`, `--extra-dirs`, `--epochs`, `--out-ckpt`, `--thermal-encoder`, `--thermal-dt`, `--split {train,test,all}`, `--allow-static-images`, `--skip-unreadable`, `--legacy-head-init` |
| `tools/pretrain_physics_flir_combined.sh` | Physics pre-training on FLIR ADAS v2 + LLVIP + KFuji | `--epochs`, `--batch-size`, `--lr`, `--stage2` |
| `tools/train_rgb_baseline.py` | RGB-only baseline (DeepLabV3+ / U-Net) | `--arch {unet,deeplabv3p}`, `--data-dir`, `--val-file`, `--img-h` and `--img-w` (size of the training crops; validation and test use whole images at their own size) |

`tools/train_synthetic.py` does not read a config file; every setting is a command-line flag.
`--stage2-only CKPT` skips Stage 1 and loads every weight in `CKPT` whose name and shape match, so it
accepts a Stage 1 physics checkpoint or a full model checkpoint. If a tensor of the physics encoder is
missing or has another shape, it lists the tensors and stops; `--allow-partial-pretrain` trains anyway,
with those tensors random. Checkpoints go to `<log-dir>/ckpt/` (`best.pth`, `s2_epoch_030.pth`, ...).

Settings for time, controls and model selection (the defaults keep the released behaviour, except for the initial scale of the α and k output
layers, see `--legacy-head-init`, for `--use-moco` runs, see `--moco-legacy-init`, and for other
`--w-contrast` runs, see [Numbers That Differ](../README.md#numbers-that-differ-from-earlier-versions)):

| Flag | Default | Meaning |
|------|---------|---------|
| `--thermal-encoder {per_frame,factored3d,features}` | `per_frame` | Thermal branch, see [PhysicsEncoder](#physicsencoder). The default does not use the order of the frames |
| `--thermal-dt S` | 0.1 | Seconds between stored frames, for samples without a `Times/<sample>.npy` file. No effect on samples that have one |
| `--stage1-lr LR` | 2 × `--lr`, with `--border-aware-pde` 6 × `--lr` | Learning rate at the start of Stage 1; it falls to a twentieth of that along a cosine. The checkpoint records it as `stage1_lr` (None if the run had no Stage 1) |
| `--ambient {percentile,decay}` | `percentile`, with `--border-aware-pde` `decay` | Ambient temperature in the physics loss: the 10th percentile of the last frame, or the temperature that the coolest tenth of the image is cooling towards (`estimate_ambient` in `dataloader/thermal_sequence_dataset.py`, which lists when it falls back to the percentile). The checkpoint records it as `ambient` (absent: `percentile`), and `--stage2-only` warns if the checkpoint and the run differ. `decay` was checked on generated scenes only |
| `--w-pde W` | 0.1 | Weight of the physics loss in Stage 2 |
| `--time-mode {none,shuffle,reverse,repeat_first,repeat_mean}` | `none` | Control: change the frames of every split after loading, leaving their times as they are |
| `--fix-gamma0` | off | Keep the count-guided gate scalar at zero (the gate is then an identity) |
| `--val-file FILE` | `<data-dir>/val.txt` if it exists | Split that selects `best.pth`; the test split is then scored once, after training. The run stops if the list is empty or shares samples with the training or test split. `none`: do not use `<data-dir>/val.txt`; the test split then selects |
| `--count-follows-crop` | off | Multiply the object count of a training sample by the share of the object pixels (labels other than 0 and 255) that its random crop shows. Mirrored objects in the border of an image that is smaller than the crop count too, so the target can exceed the stored count. Without it, the target is the count of the whole image |
| `--scale-aware-pde` | off | Give the physics loss the pixel size of the randomly rescaled training image, so that α is in pixels² per second of the stored image at every scale. Without it, the pixel size is 1. `--stage2-only` warns if the checkpoint and the run differ in this (only if α is then in different units: with `--border-aware-pde` it is in source pixels with or without this option) |
| `--border-aware-pde` | off | Physics loss for the background next to hot objects, where the plain loss leaves α near zero (`PDEResidualLoss(decoupled='heated', k_edge_weight=30)`, see [PhysicsEncoder](#physicsencoder)). The physics loss then takes only samples that training did not rescale: Stage 1 does not rescale, and Stage 2 leaves the rescaled samples of a batch out of the physics term. Stage 1 starts at 6 × `--lr` unless `--stage1-lr` is given, and the ambient temperature is estimated by `--ambient decay` unless `percentile` is given. Needs `--num-frames` 4 or more; an error with `--ablate-alpha` or `--ablate-k`; `--scale-aware-pde` changes nothing together with it. The checkpoint records it as `border_aware_pde`, and `--stage2-only` warns if the checkpoint and the run differ in this, or if both use it but the checkpoint comes from one of the first two [versions](../README.md#numbers-that-differ-from-earlier-versions) of the option, whose physics loss was another one. The `pde=` value in the log includes the added term and, in Stage 2, is the mean over the batches that had a sample for the physics term (nan if none had) |
| `--moco-legacy-init` | off | With `--use-moco`: leave the momentum encoder at its random initialisation when Stage 2 starts. By default it is copied from the physics encoder there, after Stage 1 or `--stage2-only`. Earlier versions did not do that; this flag together with `--legacy-head-init` reproduces their behaviour, because the momentum encoder then keeps randomly initialised α and k output layers |
| `--legacy-head-init` | off | Initialise the 1×1 output layers of the α and k heads of the physics encoder as earlier versions did, 8 times larger than now. With that start k stayed at its lower limit inside objects in most runs measured, see [PhysicsEncoder](#physicsencoder). Every other initial weight is the same with and without the flag. No effect on weights that `--stage2-only` loads; with `--use-moco --moco-legacy-init` the momentum encoder keeps its random output layers unless the checkpoint holds a momentum encoder, so the flag matters there too. The checkpoint records the flag as `legacy_head_init`; a file of `tools/train_synthetic.py` without this entry had the earlier start. After `--stage2-only` the entry says nothing about the loaded encoder: look at the Stage 1 checkpoint. `tools/pretrain_physics_unlabeled.py` stores the flag under `args`, `train_privacy.py` stores it without `--resume`, and `train.py` only logs it |
| `--random-backbone` | off | Start a VMamba backbone from random weights. Without it, ImageNet weights that are missing or do not fit are an error, also with `--stage2-only`, which loads no backbone weights from a physics checkpoint |
| `--ablate-alpha`, `--ablate-k` | off | Hold the α or the k map constant. With both, Stage 1 has nothing to train and is skipped; adding `--stage1-only` is then an error |

Without a validation file the test split selects `best.pth`, so the reported score is biased upwards; the
log warns about it. With one, `Best mIoU` in the log is the validation score and the log ends with a
`Test mIoU:` line. `tools/aggregate_ijcv_results.py` reads the `Test mIoU:` line if there is one and
`Best mIoU` otherwise. It marks each run with `test`, with `val` (a run with a validation split that has no
test score, for example one that stopped early) or with `best` (selected on the test split). It warns about
`val` runs and leaves them out of the mean, the deviation and n if the group has other runs. A group that
mixes `test` and `best` is averaged, with a warning. `tools/train_rgb_baseline.py` selects, warns and logs in
the same way, accepts `--val-file none` too, and its logs are read alike.

**Data without `Times/`** (downloaded copies, and everything prepared before the tools wrote times):
low-contrast scenes and FLIR frames are about 0.5 s apart and need `--thermal-dt 0.5`.

**FLIR:** newly prepared folders have `Times/` with 0.5 s between frames, so the FLIR commands in this README
and the experiment scripts use 0.5 s in the physics loss. The released runs used 0.1 s. To use 0.1 s again,
prepare FLIR with `--no-times`; other changes are listed under
[Numbers That Differ](../README.md#numbers-that-differ-from-earlier-versions).

Every checkpoint holds `model_state` and `model_config`, the settings needed to rebuild the model:

```python
from tools.train_synthetic import build_model_from_checkpoint
model, config = build_model_from_checkpoint('logs/<run>/ckpt/best.pth')   # on the CPU, eval mode
```

It raises an error if a weight is missing, unexpected or of another shape, or if a requested setting
contradicts the checkpoint. Checkpoints from before `model_config` existed also load. The encoder type and
temporal PCAF are then read from the weights, and the other settings are passed as arguments, for example
`backbone_type='vmamba_tiny', img_size=(373, 548), num_frames=4`.

`train.py` is a separate, config-driven trainer. It always loads `configs/config_hiddenfruits.py`
(dataset `datasets/HiddenFruits`, VMamba-Small backbone), and dataset, backbone, epochs, batch size and
learning rate are changed in that file. It reads `Times/` too; samples without it are taken as
`thermal_dt` (in the config) seconds per frame. It always builds the default `per_frame` encoder: its model
builder has no option for the mode, and frame times reach its physics loss only. On the command line it accepts only `--ablate_alpha`,
`--ablate_k`, `--legacy_head_init` (the earlier initial scale of the α and k output layers, see [PhysicsEncoder](#physicsencoder)), `--random_backbone`, `-d/--devices`, `-c/--continue`, `-p/--port`, `--local-rank` and `-n/--dataset_name`
(the dataset name is ignored). An epoch runs `num_train_imgs // batch_size + 1` iterations, or one pass
over the training set if that is shorter. Checkpoints are written during Stage 2 only, and a run keeps
only its best epoch (`epoch-<N>.pth`, with `epoch-last.pth` linked to it); `--continue <checkpoint>`
resumes from one, skipping Stage 1. Runs share one log folder, so move or delete old checkpoints before
starting a new run without `--continue`. The checkpoint records the `--ablate_alpha` / `--ablate_k`
setting, and a resume with different flags is refused. With both ablation flags Stage 1 is skipped.

A new run loads ImageNet weights into the backbone, from the file `pretrained_model` in the config or, if that
is `None`, from the standard file of the variant (see [Environment Details](#environment-details)). It stops if
they cannot be loaded; `--random_backbone` starts from random weights. `--continue` does not need the file.
With several processes, `batch_size` is the batch size of each process and BatchNorm statistics are computed
per process, as the log says at the start; the logged loss values are averages over the processes.
`sync_bn = True` in the config computes the statistics over all processes with SyncBatchNorm. It needs CUDA
and has no effect with one process. Checkpoints fit both settings. Training with it has not been tested.

The best epoch is selected on `val_source` in the config, by default the dataset's `val.txt` if it exists. Its
checkpoint is then scored once on `eval_source` (`test.txt`), logged as `Test mIoU:`. Without a validation list
`eval_source` selects the epoch, its score is biased upwards, and the log warns about it. A validation list that
is empty or shares samples with `train_source` or `eval_source` stops the run. `eval.py` reads `eval_source`
only. `seed` in the config also seeds NumPy and Python's `random`; each process adds its local rank.

### Dataset Preparation

| Script | Purpose | Output |
|--------|---------|--------|
| `tools/prepare_kfuji.py` | KFuji RGB-DS → HiddenFruits format, box or ellipse masks (`--mask-type`). The thermal frames are simulated from the label mask. `--val-split` writes `val.txt`; `--strict-ir` stops if a sample has no infrared channel | `--out-dir` |
| `tools/prepare_flir_adas_thermal.py` | Extracted FLIR ADAS v2 → person/vehicle splits. By default train and test share videos and frames, and both subsets label every object; `--split-by-video` and `--class-specific-labels` change that. With `--split-by-video`, `--val-fraction F` moves that fraction of the videos from train to `val.txt`. Writes `Times/`: `--frame-interval` is the time between annotated frames (default 0.5 s, nominal), `--no-times` leaves the folder out. Stops if the output folder holds a `Times/` or `val.txt` of an earlier run that the new options would not write | `<out-root>/FLIR_ADAS_{Person,Vehicle}/` |
| `tools/prepare_cart.py` | CART raw → standard format | `datasets/CART/` |
| `tools/prepare_new_datasets.py` | IRTPVC, CART and CitrusFarm → 373×548 (`--dataset`). IRTPVC keeps 8 log-spaced frames from first to last and writes their times; it reads an intermediate folder that is not released, so set `--irtpvc-frame-interval` to its interval in seconds (the default 1.0 is a placeholder), or use `tools/prepare_real_data.py` with the published recordings. CART uses the split lists in `datasets/CART`, so run `tools/prepare_cart.py` first; samples in neither list are split by file name, with a warning. The CART labels are land-cover classes, so no `Counts/` is written (`--legacy-counts` writes the number of classes in each image, as earlier versions did); its frames are copies of one image, so there is no `Times/`. CitrusFarm gets `Times/` from the frame numbers in the file names: `--citrusfarm-frame-interval` is the time between consecutive numbers (default 0.1 s), `--citrusfarm-no-times` leaves the folder out | `datasets/{IRTPVC,CART,CitrusFarm}_HR/` |
| `tools/prepare_real_data.py` | The published PVC-Infrared recordings (`pvc`) and HiddenFruits_Real (`citrus`) → data and folds of `scripts/run_real.sh`. `--src` takes the downloaded `.zip` or a folder | `datasets/PVC_Infrared/`, `datasets/HiddenFruits_Real8/` |
| `tools/prepare_v1_data.py` | Convert to v1 baseline format | `datasets_v1/` |
| `tools/rescale_thermal_contrast.py` | Rescale thermal contrast for low-contrast variant. Links the other folders, `Times/` and the split files as far as the source has them, but not `Truth/` | `--dst` (`--src` is not changed) |
| `tools/generate_synthetic_data.py` | Synthesize thermal sequences from PDE, with frame times (`Times/`) and the true α, k and ambient temperature (`Truth/`). `--n-val N` adds a validation split and leaves the train and test samples unchanged. Borders are zero-flux, as in the physics loss; `--legacy-border` reproduces the samples of earlier versions | `--out-dir` (default `datasets/HiddenFruits/`) |
| `tools/make_loto_splits.py` | Leave-One-Tree-Out train/test splits. The samples of `train.txt`, `test.txt` and, if present, `val.txt` are pooled first; with a `val.txt` and no validation trees, pass `--val-file none` to the trainer. `--n-val-trees N` moves N training trees of each fold to `val.txt` (KFuji has three trees, so N can only be 1). Pass that file to the trainer with `--val-file`; a later run without the option removes it | `<data-dir>/splits_loto/fold_<tree>/{train,test}.txt`, and `val.txt` with `--n-val-trees` |
| `tools/download_datasets.sh` | Download LLVIP (`--llvip`); print the manual FLIR ADAS v2 steps (`--flir`) | `<out-dir>/LLVIP/` |

The folder format, including `Times/`, `Truth/` and `val.txt`, is described under "Dataset Format" in the
[top-level README](../README.md#dataset-format).

### Checks before trusting a result

| Script | What it tells you | Key Args |
|--------|-------------------|----------|
| `scripts/run_sanity_suite.sh DATA_DIR [CKPT]` | One summary: how far a single threshold gets on the dataset and, with a checkpoint, whether the model beats it and uses time. Limits and their meaning are in its header | `OUT_DIR`, `EASY`, `MARGIN`, `TIME_MARGIN` (environment) |
| `tools/eval_time_controls.py` | Object IoU with the frames reversed, shuffled, replaced by the first, last or mean frame, or with the time mean removed, and how many predicted pixels change | `--ckpt`, `--data-dir`, `--test-file`, `--zero-gamma`, `--out-json` |
| `tools/eval_trivial_baseline.py --extended` | Best single threshold on nine label-free signals, chosen on the training labels and on the test labels | `--train-file`, `--blur-sigma`, `--select-by`, `--out-json` |
| `tools/eval_physics_maps.py` | How close the predicted α and k maps are to the simulated ones, beside two references without a network: the positive maps that minimise the physics loss, and a fit of its equation alone. The first takes most of the time; `--references-from` reads it from the `--out-json` file of an earlier call on the same data, `--no-loss-optimum` leaves it out. The command solves it on one CPU thread: it sets `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1 unless they are set. Only for datasets of the synthetic generator with a `Truth/` folder. α is informative only near object borders; [how to read the output](../README.md#fitted-α-and-k-against-the-simulated-values) | `--ckpt`, `--data-dir`, `--split`, `--scales`, `--band`, `--max-samples`, `--references-from`, `--no-loss-optimum`, `--out-json` |
| `tools/inspect_checkpoint.py CKPT [CKPT ...]` | Stored settings and scores, encoder type, temporal PCAF weights and gate scalar γ, without building a model | |

```bash
bash scripts/run_sanity_suite.sh datasets/HiddenFruits_HeatPulse \
    logs/compare_heat_pulse_full/ckpt/best.pth
python tools/inspect_checkpoint.py logs/compare_heat_pulse_full/ckpt/best.pth
```

`tools/metrics.py` holds the metrics the new tools share: object IoU, mIoU, IoU per class and pixel
accuracy, pooled over pixels. Label 255 means "not labelled" and is ignored there, in the trainers, in
`eval.py` and in the `tools/eval_*.py` scripts. An image without any labelled pixel is left out where
scores are computed per image, and the tool names it. No preparation tool writes 255.

Behaviour that is kept by default, with the option that corrects it, and faults that are still open are listed
under "Known Faults" in the [top-level README](../README.md#known-faults-documented-but-not-fixed), and results that changed with a fix
under [Numbers That Differ from Earlier Versions](../README.md#numbers-that-differ-from-earlier-versions).

### Evaluation

The tools do not all average in the same way, and they count detections differently: see
[What Each Score Means](../README.md#what-each-score-means).

| Script | Measures | Key Args |
|--------|---------|----------|
| `tools/eval_snr_boundary.py` | Detection rate vs. thermal SNR quintile | `--ckpt`, `--data-dir`, `--out-json` |
| `tools/eval_adversarial.py` | mIoU under FGSM/PGD thermal perturbations; with `--attack-rgb` the RGB input is attacked too (on FLIR it is a copy of the first thermal frame) | `--ckpt`, `--data-dir`, `--epsilons a,b,c`, `--pgd-steps`, `--attack-rgb` |
| `tools/eval_cross_material.py` | Cross-material transfer (person↔vehicle), one direction per call | `--ckpt`, `--data-dir`, `--name` |
| `tools/eval_cross_mode.py` | Active (heat-pulse) ↔ passive (diurnal) transfer | `--ckpt`, `--data-dir`; or `--compare` with `--ckpt-hp`, `--ckpt-pa`, `--data-hp`, `--data-pa` |
| `tools/eval_cross_species.py` | Zero-shot transfer to another fruit species | `--ckpt`, `--data-dir`, `--name` |
| `tools/eval_occlusion_analysis.py` | Occlusion robustness, stratified by difficulty of the trivial baseline | `--ckpt`, `--data-dir`, `--out-json` |
| `tools/eval_difficulty_split.py` | Metrics on easy and hard subsets of the test set, ranked by the trivial baseline. Backbone, image size and number of frames come from the checkpoint; one without stored settings is taken as 373×548 with 4 frames | `--checkpoint`, `--data-dir`, `--test-file`, `--gpu`, `--backbone`, `--num-frames` |
| `tools/eval_tta.py` | Test-time augmentation (flip/scale). `--sweep` compares settings on `<data-dir>/val.txt` or `--val-file`, then scores the best one once on the test split. Without a validation list, or with `--val-file none`, it compares them on the test split, with a warning | `--checkpoint`, `--tta`, `--tta-scales a,b,c`, `--sweep`, `--val-file` |
| `tools/eval_per_sample.py` | Object IoU of every sample, its mean, and the pooled score that the trainer prints | `--ckpt`, `--data-dir`, `--test-file`, `--out-json` |
| `tools/eval_trivial_baseline.py` | Trivial baselines (all background, single-frame threshold, cooling-rate threshold); more signals with `--extended` | `--data-dir`, `--split`, `--test-file`, `--extended` |
| `tools/eval_flir_detailed.py` | Detailed FLIR ADAS per-class metrics | `--ckpt`, `--data-dir`, `--name`, `--out-json` |
| `tools/aggregate_ijcv_results.py` | Consolidate results under `logs/` (training logs and JSON reports) → tables. Marks each score as `test` (final test score), `val` (validation score of a run without a test score, left out of the mean of a group with other runs) or `best` (best test score during training) | `--out-dir` |
| `tools/smoke_test.py` | End-to-end sanity check (no real data needed) | `--device`, `--data-dir` |

Pass `--backbone` (`stub`, `vmamba_tiny` or `vmamba_small`), `--img-h`, `--img-w` and `--num-frames` to match
the checkpoint. The ImageNet weights are not needed: every weight comes from the checkpoint. The tools load every
weight or stop, so a wrong `--backbone` ends with an error; another image size or number of frames is used
as given, with a warning. Temporal PCAF and the thermal encoder are read from the checkpoint. The tools
pass the frame times of the dataset to the model; samples without `Times/` get the `--thermal-dt` the
checkpoint was trained with. The files that `tools/export_edge.py` writes for a `features` model have a
third input for the times. The defaults differ:
`eval_cross_material.py`, `eval_cross_mode.py` and `eval_cross_species.py` use the stub backbone at
120×160; `eval_snr_boundary.py`, `eval_adversarial.py`, `eval_flir_detailed.py` and
`eval_occlusion_analysis.py` use VMamba-Tiny at 373×548. `eval_difficulty_split.py` uses the stored settings.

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

The tools refuse two kinds of file:

- **Stage 1 checkpoints** (`s1_epoch_*.pth`): only the physics encoder is trained. Use `best.pth` or an
  `s2_epoch_*.pth`. `tools/viz_physics_maps.py --allow-stage1` accepts one and shows the α and k maps only.
  `tools/eval_physics_maps.py` uses only the physics encoder and accepts them too.
- **Checkpoints of `train.py`**: their model has other layer sizes. Use `eval.py`.

`evaluate_privacy.py` and `train_privacy.py --resume` load checkpoints in the same strict way.
`train_privacy.py --thermal-dt` sets the frame spacing for data without `Times/`. By default it is the
value in the checkpoint, or 0.1; its default dataset, the low-contrast set, needs 0.5. Without `--resume`,
`train_privacy.py --random-backbone` starts a VMamba backbone from random weights, and `--legacy-head-init` gives the
α and k output layers of the physics encoder their earlier initial scale; neither can be combined with `--resume`. At its end, the script prints
the `evaluate_privacy.py` command that scores `best.pth` on the person and the fruit test split.

`train_privacy.py` selects `best.pth` by fruit mIoU on `<data-dir>/val.txt`, or on the list given with
`--val-file`, and then scores it once on the fruit `test.txt` (`Test fruit mIoU:` in the log). It stops if
the validation list shares samples with `train.txt` or `test.txt`. Without a validation list the test split
selects the checkpoint, its score is biased upwards, and the log says so. Every checkpoint stores which
split selected `best.pth` (`selection_split`, `selection_file`).

`tools/eval_tta.py`, `tools/export_edge.py` and `tools/generate_sample_viz.py` used to run a copy of the
model without the count-guided gate. They now run the trained model with it, so their numbers change
slightly for checkpoints whose gate scalar γ is not zero.

### Visualization

| Script | Output |
|--------|--------|
| `tools/viz_physics_maps.py` | Estimated α(x,y) and k(x,y) overlays. `tools/eval_physics_maps.py` compares the maps with the simulated ones in numbers |
| `tools/viz_failure_cases.py` | Successful and failed detections, sorted by IoU |
| `tools/generate_hiddenfruit_viz.py` | RGB, thermal T=0, thermal T=N-1, GT and prediction figure |
| `tools/generate_qualitative_figures.py` | Multi-row qualitative comparison grid. Pixels labelled 255 are gray |
| `tools/generate_sample_viz.py` | Input/output sample thumbnails, with the fruit IoU of each image |
| `tools/generate_cga_figures.py` | CGA curves: γ trajectory, losses, validation mIoU with and without CGA |
| `tools/generate_flir_adas_viz.py` | FLIR ADAS qualitative results |

### Edge Deployment

| Script | Purpose | Key Args |
|--------|---------|----------|
| `tools/export_edge.py` | Export to ONNX (`<out-dir>/model.onnx`), TorchScript and dynamic INT8, with benchmarks. The ONNX and TorchScript files take `rgb` and `thermal`; those of a `features` model also take `times` [batch, T] in seconds, strictly increasing, unless `--fixed-times` is given: they are then right only for the `--thermal-dt` stored in the checkpoint | `--checkpoint`, `--backbone`, `--out-dir`, `--onnx-h`, `--onnx-w`, `--fixed-times` |
| `tools/jetson_calibrate.py` | INT8 calibration cache for TensorRT (runs on the Jetson). Feeds `rgb` and `thermal` only, so a `features` model must be exported with `--fixed-times` | `--onnx`, `--data-dir`, `--out-cache` |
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
    --allow-static-images \
    --epochs 15 --batch-size 2 --lr 6e-4 \
    --crop-h 256 --crop-w 256 --num-workers 4 \
    --out-ckpt logs/physics_pretrain_flir_combined/physics_encoder.pth

# LLVIP + KFuji → logs/physics_pretrain_combined/physics_encoder.pth
python tools/pretrain_physics_unlabeled.py \
    --data-dir datasets/LLVIP --dataset-format llvip \
    --extra-dirs datasets/KFuji_HiddenFruits_Ellipse \
    --allow-static-images \
    --epochs 50 --batch-size 4 --crop-h 256 --crop-w 256 \
    --out-ckpt logs/physics_pretrain_combined/physics_encoder.pth

# CitrusFarm → logs/physics_pretrain_citrusfarm/physics_encoder.pth
python tools/pretrain_physics_unlabeled.py \
    --data-dir datasets/CitrusFarm_HR --dataset-format kfuji --split train \
    --out-ckpt logs/physics_pretrain_citrusfarm/physics_encoder.pth
```

- **`--allow-static-images`:** LLVIP and FLIR are used as still images, one frame repeated for every time
  step. ∂T/∂t is then zero and the physics loss is lowest at α = k = 0, so pre-training on them teaches the
  encoder to output zero, not material properties. The tool refuses such data without this flag. The flag
  keeps the documented pipeline runnable and does not change the objective.
- **Images used:** for LLVIP and FLIR v2, `--split all` takes the train and the test (FLIR: val) folders and logs
  each one. A file that cannot be read stops the run with its name; `--skip-unreadable` uses the next sample
  instead, logs each such file once and prints the number of replaced samples after every epoch.
- **Encoder type:** `--thermal-encoder` chooses the encoder to train (default `per_frame`). Give
  `tools/train_synthetic.py` the same value: the weights of one mode do not fit another. The same goes for
  `--thermal-dt` when the data has no `Times/`. The tool ends by printing the fine-tuning command with both
  flags where they differ from the defaults, and `--stage2-only` warns when they differ from the checkpoint.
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
| `GPU_A`, `GPU_B` | GPU indices (default 0 and 1) for the phase scripts, `run_all_full_res.sh`, `run_bboxGT.sh`, `run_trueGT.sh`, `run_loto.sh`, `run_occ_cgattn.sh`, `run_scale_aware_pde.sh` and `run_real.sh`. On a single-GPU machine set `GPU_B` equal to `GPU_A`; jobs that would run in parallel then run one after the other |
| `CUDA_VISIBLE_DEVICES` | GPU for `run_ablations.sh` and the `run_ijcv_*.sh` scripts (default 0 for the latter), which run one job at a time and ignore `GPU_A` and `GPU_B` |
| `SKIP_PREFLIGHT=1` | Turn the missing-input error into a warning. A VMamba training run without its ImageNet weights still stops |
| `PERSON_CKPT`, `VEHICLE_CKPT` | FLIR checkpoints for the `run_ijcv_eval_*.sh` scripts and phase 1 of `run_ijcv_all.sh` |
| `HEATPULSE_CKPT`, `PASSIVE_CKPT` | Synthetic-data checkpoints for `run_phase1_zeroshot.sh` and `run_all_phases.sh` |

"Step 1" and "step 2" in the last column refer to the walk-through above. Every script that trains a
VMamba model also needs the ImageNet weights described under [Environment Details](#environment-details).
These scripts check for that file.

| Script | What it runs | Inputs it needs | What produces each input |
|--------|--------------|-----------------|--------------------------|
| `run_all_full_res.sh` | On `GPU_A`, 4 VMamba-Tiny runs on KFuji at 373×548 (v5, v6 temporal PCAF, constant α, constant k). On `GPU_B`, 10 stub runs at 120×160 (heat-pulse vs. passive, cross-species, FLIR Person and Vehicle, with and without contrastive loss). The 10 stub runs train Stage 1 with the present initial scale of the α and k output layers, so they differ from runs of earlier versions; `--legacy-head-init` added to their commands brings the earlier start back. The two MoCo runs (`--use-moco`) also use the synchronised momentum encoder and need `--moco-legacy-init` as well. In all five runs with contrastive loss, the RGB image is now mirrored together with the second thermal view | `datasets/KFuji_HiddenFruits_Ellipse`, `HiddenFruits_HeatPulse`, `HiddenFruits_Passive`, `FLIR_ADAS_Person`, `FLIR_ADAS_Vehicle`; `logs/physics_pretrain_combined`, `logs/physics_pretrain_flir_combined` | Datasets: step 1 (FLIR at 120×160). Checkpoints: step 2 |
| `run_ablations.sh [alpha\|k]` | Constant-α and constant-k ablations on KFuji at 128×192 | `datasets/KFuji_HiddenFruits_Ellipse`; `logs/physics_pretrain_flir_combined` | Step 1; step 2 |
| `run_scale_aware_pde.sh [heatpulse\|kfuji]` | The heat-pulse run (stub) and the v5 KFuji run of `run_all_full_res.sh`, each with and without `--scale-aware-pde`, seeds 42, 43, 44 (12 runs). The summary gives the scores, the mean and the spread of each variant, and the difference for each seed. For the finished heat-pulse runs it also runs `tools/eval_physics_maps.py` at the scales 0.75, 1 and 1.25, writes `physics_maps.txt` and `physics_maps.json` into the run folder, and prints α against the truth near object borders, one row per run and two rows for the references without a network. The first comparison that succeeds computes the loss optimum, the others read it from its `physics_maps.json`; without `Truth/` in the dataset this part is skipped with a message. On KFuji the option acts in Stage 2 only, because the Stage 1 checkpoint is trained without it, and the thermal frames there do not follow the heat equation | `datasets/HiddenFruits_HeatPulse`; `datasets/KFuji_HiddenFruits_Ellipse`, `logs/physics_pretrain_combined` | Step 1; step 2 |
| `run_real.sh STEP pvc\|citrus [TIER]` | Comparisons on two sets of real recordings, in steps: `prepare`, `check`, `baselines`, `pilot`, `full`, `summary`, `list`. Arms, tiers and rules: [Runs on Real Recordings](../README.md#runs-on-real-recordings). `full` keeps finished runs; `SMOKE=1` tests the chain without a GPU | `datasets/PVC_Infrared` or `datasets/HiddenFruits_Real8`; VMamba weights for `citrus` | Step `prepare`, from the downloaded `.zip` |
| `run_bboxGT.sh` | The 4 KFuji runs of `run_all_full_res.sh` with box masks and batch size 2 | `datasets/KFuji_HiddenFruits_BBox`; `logs/physics_pretrain_combined`, `logs/physics_pretrain_flir_combined` | Step 1; step 2 |
| `run_trueGT.sh` | The same 4 runs on the "true GT" variant | `datasets/KFuji_HiddenFruits`; the same two checkpoints | Dataset: not recorded (step 1). Checkpoints: step 2 |
| `run_loto.sh` | Leave-One-Tree-Out cross-validation on KFuji: 3 folds with temporal PCAF, plus the trivial baselines on each fold. If the dataset has a `val.txt`, its samples are pooled into the folds and each fold trains with `--val-file none` | `datasets/KFuji_HiddenFruits`; `logs/physics_pretrain_flir_combined` | Dataset: not recorded (step 1). Checkpoint: step 2 |
| `run_occ_cgattn.sh` | On `GPU_B`: stub physics model and RGB-only U-Net and DeepLabV3+ on occluded RGB; stub runs with count-guided attention on heat-pulse and passive. The two RGB-only runs train on 120×160 crops; earlier versions ignored that size and used 480×640 | `datasets/HiddenFruits_HeatPulse_Occ`, `HiddenFruits_HeatPulse`, `HiddenFruits_Passive` | Step 1 |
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
- The summaries of phases 0, 2 and 3 print the final test score of a run with a validation split and label
  it as such. For other runs they print the best score on the split that selected the checkpoint. The phase 3
  summary also gives the mean over the seeds that finished, or none if their scores are of both kinds.
  `run_scale_aware_pde.sh` prints the same, and the difference between its two variants for each seed
  that finished in both. If its comparison with the true α maps fails for a run, it names the output file,
  goes on, and exits with code 1 at the end.
- When a background job of a phase script or of `run_scale_aware_pde.sh` fails, the script names the
  job's log file and stops after the other job of the pair has finished. Started again,
  `run_scale_aware_pde.sh` trains all its runs from the start.
- Console output of the background jobs of the phase scripts and of `run_scale_aware_pde.sh`, and of the
  two groups in `run_all_full_res.sh`, goes to `logs/console/`.

---

## Model Architecture Details

### PhysicsEncoder

- **Input:** LWIR thermal sequence `[B, T, H, W]` + RGB `[B, 3, H, W]`
- **Thermal branch**, chosen with `--thermal-encoder`:
  - `per_frame` (default, the released behaviour): the same 2D convolutions on every frame, then the mean
    over frames. **The output does not depend on the order of the frames or on their times**, with or
    without `--temporal-pcaf`. The class is called `Conv3dBlock`, but it is not a 3D convolution
  - `factored3d`: (2+1)D convolutions that mix neighbouring frames, then the mean. Uses the order of the
    frames, not their times
  - `features`: five bounded values per pixel computed from the frames and their times (mean, slope,
    curvature, decay rate, Laplacian of the mean), then the 2D convolutions once. The decay rate is a
    weighted straight-line fit to the logarithm of the temperature above ambient. Uses order and times.
    Cannot be combined with `--temporal-pcaf`. The decay rate is zero for pixels that stay within 0.5 °C of
    ambient, and it cannot separate rates above about 0.8 per second on an evenly spaced clip of 8 frames
    over 31 s
- **RGB branch** (2D convolutions) extracts spatial context
- **Outputs:** per-pixel `α(x,y)`, `k(x,y)` maps + physics feature `f_phy [B, C, H, W]`. Each map is
  `softplus(raw) + minimum` (α 1e-8, k 1e-5), where `raw` comes from a 1×1 convolution
- **Initial scale of the two output layers:** they are scaled by their number of inputs, so the raw maps
  start about one unit wide around zero. Earlier versions scaled them like every other convolution, by
  their number of outputs, which is 1: 8 times larger at the width of 64. The physics loss then started
  tens of times higher, the first optimiser step threw the raw k inside objects far below zero, and in
  most runs measured it stayed there, because the softplus passes on almost no gradient so far below
  zero, see
  [Fitted α and k](../README.md#fitted-α-and-k-against-the-simulated-values). `--legacy-head-init`
  (`tools/train_synthetic.py`, `tools/pretrain_physics_unlabeled.py`,
  `tools/pretrain_physics_flir_combined.sh`, `train_privacy.py`) and `--legacy_head_init` (`train.py`)
  reproduce the earlier start
- **Stage 1 training:** PDE residual loss, no labels required: the mean of
  `(∂T/∂t − α∇²T + k(T − T_amb))²` over pixels and interior frames, computed with the frame times and
  zero-flux image borders. It needs at least 3 frames
- **Next to hot objects** the background takes up heat by diffusion and loses it by cooling, the two
  terms of the equation nearly cancel, and a network that is a few percent off balance lowers its loss
  by shrinking both maps: the plain loss leaves α of the background near zero there, with a low k.
  `--border-aware-pde` (`tools/train_synthetic.py` only) sets two options of `PDEResidualLoss` and
  keeps rescaled samples out of the loss. `decoupled='heated'` gives k the gradient of the residual
  that the best α ≥ 0 of the pixel would leave where diffusion heats the pixel, and that of the plain
  residual elsewhere; the value of the loss and the gradient of α do not change. (`decoupled=True` does
  it at every pixel, as the first two versions of the option did, and raises α inside objects.)
  `k_edge_weight=30` adds a term that holds k level except across sharp temperature steps (its weight
  falls to 0.37 at a step of `k_edge_scale`, 2 degrees). The loss takes only samples that training did
  not rescale, because resizing blends object and background at their border and such a pixel does
  not obey the equation with the parameters of the background: Stage 1 does not rescale, and Stage 2
  leaves the rescaled samples of a batch out of the physics term. Stage 1 starts
  at 6 × `--lr` instead of 2 × `--lr`, because at the lower rate a short Stage 1 ended with α of the
  strip still far too low. The ambient temperature is
  estimated by `--ambient decay`, because the 10th percentile of the last frame is too high while the
  background still cools, and k of the background with it. In the short runs measured α of the
  background within 3 pixels of objects was 0.35 to 0.66 times the truth with the option and a Stage 1
  of 20 epochs, against 0.001 to 0.003 without the option, and 0.65 to 0.76 with the option and 60
  epochs (no run without it has that length). The pixel at the object stayed lower (0.07 to 0.14, and
  0.17 to 0.21 with 60 epochs). α of the objects near borders was 0.4 to 1.3 times the truth with 20
  epochs and 0.6 to 1.2 with 60, against 0.8 to 1.1 without the option, and k of the background about
  0.9 times, against 1.0 to 1.1, see
  [Fitted α and k](../README.md#fitted-α-and-k-against-the-simulated-values). The weight was chosen
  on objects tens of degrees warmer than the background; where the contrast is a few degrees it can
  pull k towards one value over the image (calculated, not trained)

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

**VMamba ImageNet weights.** In a new training run, the VMamba backbones load ImageNet weights from a
fixed path under the code root. For VMamba-Tiny, download
[`vssmtiny_dp01_ckpt_epoch_292.pth`](https://github.com/MzeroMiko/VMamba/releases/download/%23v0cls/vssmtiny_dp01_ckpt_epoch_292.pth)
from the [v0 classification release](https://github.com/MzeroMiko/VMamba/releases/tag/%23v0cls) of the
official VMamba repository and save it as

```
pretrained/vmamba/vssmtiny_dp01_ckpt_epoch_292.pth
```

If the file is missing, unreadable, or lacks a tensor of the backbone, training stops with an error that says
which. `--random-backbone` (`tools/train_synthetic.py`, and `train_privacy.py` without `--resume`) and
`--random_backbone` (`train.py`, `v1_train.py`) train from random weights instead. Evaluation and a run resumed with `--continue` do
not need the file. `train.py` uses VMamba-Small by default and expects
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
