"""
Configuration for Physics-Guided Hidden Object Detection

Dataset: HiddenFruits
  - RGB + LWIR thermal sequence + depth
  - Multiple fruit species: strawberries, blueberries, tomatoes, etc.
  - Two modes: heat-pulse (active) and passive thermal

For now, uses the ACOD-K12 agricultural dataset as a stand-in, with a
directory structure adapted for thermal sequence loading.

Training schedule:
  Stage 1 (self-supervised, physics pre-training):
    ~100 epochs, PhysicsEncoder only, PDEResidualLoss.
    No annotation cost — unlabeled thermal clips suffice.

  Stage 2 (joint fine-tuning):
    ~400 epochs, full model, combined seg + physics + count loss.

Success criteria:
  - Measure missed fruit count and detection increase vs. RGB baseline.
  - Real-time on Jetson Orin: ≤ 200% latency overhead vs. RGB-only.
  - Cross-species transfer: ≤ 5–10 labeled clips per new species.
"""

import os
import os.path as osp
import sys
import time
import numpy as np
from easydict import EasyDict as edict

C = edict()
config = C
cfg = C

C.seed = 42

C.root_dir = os.path.abspath(os.path.join(os.getcwd(), './'))
C.abs_dir  = osp.realpath('.')

# ===========================================================================
# Dataset paths — HiddenFruits
# ===========================================================================
C.dataset_name = 'HiddenFruits'
C.dataset_path = osp.join(C.root_dir, 'datasets', 'HiddenFruits')

# RGB images
C.rgb_root_folder = osp.join(C.dataset_path, 'RGB')
C.rgb_format = '.png'

# LWIR thermal sequences (either .npy stacks or directories of PNG frames)
C.thermal_root_folder  = osp.join(C.dataset_path, 'Thermal')
C.thermal_format       = '.npy'      # or '.png' for per-frame directories

# Segmentation labels (integer class maps, 0-indexed)
C.gt_root_folder = osp.join(C.dataset_path, 'Label')
C.gt_format      = '.png'
C.gt_transform   = False             # True if labels are 1-indexed

# Optional: per-scene object counts (auxiliary task)
C.count_root_folder = osp.join(C.dataset_path, 'Counts')

# Train / test split files (one sample name per line)
C.train_source = osp.join(C.dataset_path, 'train.txt')
C.eval_source  = osp.join(C.dataset_path, 'test.txt')

# Validation list: train.py selects its best epoch on it and scores eval_source once at the
# end. It must share no sample with train_source or eval_source. None: eval_source selects
# the epoch, and its score is then biased upwards. eval.py does not read this entry.
C.val_source = osp.join(C.dataset_path, 'val.txt')
if not osp.isfile(C.val_source):
    C.val_source = None

# Class definitions (adapt to your fruit + background labels)
C.num_classes = 2                    # background (0) + fruit (1)
C.class_names = ['background', 'fruit']
C.background  = 255                  # ignore index for cross-entropy

# ===========================================================================
# Image configuration
# ===========================================================================
C.image_height = 480
C.image_width  = 640
C.norm_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
C.norm_std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Number of LWIR frames per sample (after heat pulse)
# Targeting ~0.8 seconds of data at 10 Hz → 8 frames
C.num_temporal_frames = 8

# ===========================================================================
# Thermal physics parameters
# ===========================================================================
C.thermal_dt = 0.1      # seconds between consecutive frames (inverse of fps)
C.thermal_dx = 1.0      # spatial resolution scale (normalized; set to physical
                        # mm/pixel when known for absolute alpha/k values)

# ===========================================================================
# Model configuration
# ===========================================================================

# HiddenObjectv1 VMamba (Task 1 baseline)
C.backbone = 'v1_small'              # v1_tiny / v1_small / v1_base
C.pretrained_model = None            # ImageNet weights file for the backbone; None = the default
                                     # file of the variant under pretrained/vmamba/

# Physics encoder
C.physics_hidden_dim = 64            # intermediate channel dim inside PhysicsEncoder
C.physics_out_dim    = 128           # output dim of f_phy

# Ablation flags (set via --ablate_alpha / --ablate_k CLI args in train.py)
C.ablate_alpha = False               # True → replace learned alpha_map with constant alpha_min
C.ablate_k     = False               # True → replace learned k_map with constant k_min

# PCAF
C.pcaf_num_heads  = 8                # attention heads; head_dim = fused_dim / num_heads
# Temporal PCAF: maintain temporal resolution through PCAF so the attention
# can reason over the full thermal decay trajectory (rather than a single
# mean-pooled feature map).  Adds TemporalPhysicsGuidedCrossAttention before
# the standard spatial PGCA at every scale.  Set False to revert to PCAF v5.
C.temporal_pcaf   = True

# Physics decoder
C.decoder_dim = 256                  # unified channel dim throughout FPN decoder

# ===========================================================================
# Loss weights
# ===========================================================================
C.w_seg      = 1.0      # segmentation cross-entropy weight
C.w_phy      = 0.1      # PDE residual loss weight
C.w_count    = 0.05     # count L1 loss weight
C.w_contrast = 0.0      # contrastive loss weight (enable for cross-species transfer)

# PDE loss regularization
C.pde_smooth_w = 0.01   # smoothness regularizer weight for alpha/k maps
C.pde_range_w  = 0.001  # physical-range penalty weight

# Contrastive loss temperature (SimCLR)
C.contrastive_temp = 0.07

# ===========================================================================
# Optimizer
# ===========================================================================
C.optimizer    = 'AdamW'
C.lr           = 6e-5
C.lr_power     = 0.9
C.momentum     = 0.9
C.weight_decay = 0.01

# Backbone gets 10× lower LR (pretrained features need gentle fine-tuning)
C.backbone_lr_scale = 0.1

# ===========================================================================
# Training schedule
# ===========================================================================
C.num_train_imgs = 1000              # update to actual dataset size
C.num_eval_imgs  = 200

C.batch_size  = 4
C.num_workers = 8

# Stage 1: self-supervised physics pre-training (no labels)
C.stage1_epochs = 100
C.stage1_lr     = 1e-4               # higher LR for physics encoder pretraining

# Stage 2: joint fine-tuning
C.nepochs     = 500                  # total epochs (includes Stage 1)
C.niters_per_epoch = C.num_train_imgs // C.batch_size + 1
C.warm_up_epoch    = 10

# Data augmentation scales
C.train_scale_array = [0.75, 1.0, 1.25]

# BN parameters
C.fix_bias   = True
C.bn_eps     = 1e-3
C.bn_momentum = 0.1
# With several processes: False computes BatchNorm statistics in each process on its own;
# True computes them over all processes with SyncBatchNorm, which needs CUDA. No effect
# with one process. The weights in a checkpoint have the same names and shapes either way.
C.sync_bn     = False

# ===========================================================================
# Evaluation
# ===========================================================================
C.eval_stride_rate = 2 / 3
C.eval_scale_array = [1]
C.eval_flip        = False
C.eval_crop_size   = [480, 640]

# ===========================================================================
# Checkpointing
# ===========================================================================
C.checkpoint_start_epoch = 50
C.checkpoint_step        = 5

# ===========================================================================
# Paths
# ===========================================================================
def add_path(path):
    if path not in sys.path:
        sys.path.insert(0, path)

add_path(C.root_dir)

_tag = f'{C.dataset_name}_{C.backbone}_task2_physics'
C.log_dir      = osp.abspath(osp.join('logs', _tag))
C.tb_dir       = osp.abspath(osp.join(C.log_dir, 'tb'))
C.log_dir_link = C.log_dir
C.checkpoint_dir = osp.abspath(osp.join(C.log_dir, 'checkpoint'))

exp_time = time.strftime('%Y_%m_%d_%H_%M_%S', time.localtime())
C.log_file          = osp.join(C.log_dir, f'log_{exp_time}.log')
C.link_log_file     = osp.join(C.log_dir, 'log_last.log')
C.val_log_file      = osp.join(C.log_dir, f'val_{exp_time}.log')
C.link_val_log_file = osp.join(C.log_dir, 'val_last.log')


if __name__ == '__main__':
    print('=== HiddenFruits Task 2 Config ===')
    print(f'  Dataset:    {C.dataset_name}')
    print(f'  Backbone:   {C.backbone}')
    print(f'  Classes:    {C.num_classes} ({C.class_names})')
    print(f'  Frames:     {C.num_temporal_frames} thermal frames @ dt={C.thermal_dt}s')
    print(f'  Physics:    f_phy dim={C.physics_out_dim}, FPN dim={C.decoder_dim}')
    print(f'  Stage 1:    {C.stage1_epochs} epochs (self-supervised PDE pretraining)')
    print(f'  Stage 2:    {C.nepochs - C.stage1_epochs} epochs (joint fine-tuning)')
    print(f'  Loss weights: seg={C.w_seg}, pde={C.w_phy}, count={C.w_count}')
    print(f'  Log dir:    {C.log_dir}')
