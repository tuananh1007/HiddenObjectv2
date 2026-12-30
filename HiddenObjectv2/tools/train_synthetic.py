"""
Standalone training script for HiddenObject on synthetic thermal data.

Supports two backbone options:
  --backbone stub        Lightweight 4-stage CNN (default, no extra deps)
  --backbone vmamba_tiny VMamba-Tiny (requires selective_scan CUDA ext)
  --backbone vmamba_small VMamba-Small
  The VMamba backbones start from ImageNet weights under pretrained/vmamba/ and stop
  with an error if these cannot be loaded; --random-backbone trains without them.

Two-stage training (mirrors train.py but self-contained):
  Stage 1 — Physics pre-training:  PDE residual loss only, PhysicsEncoder only
  Stage 2 — Joint fine-tuning:     seg + PDE + count losses, all modules

Logs saved to: logs/synthetic_YYYYMMDD_HHMMSS/
  train.log        plain-text metrics (one line per epoch)
  tb/              TensorBoard event files (optional)
  ckpt/            model checkpoints (.pth)

Splits: <data-dir>/train.txt, val.txt (optional) and test.txt.
  With a validation file (--val-file, or <data-dir>/val.txt if it exists),
  best.pth is the checkpoint with the highest validation mIoU, and it is scored
  once on the test file after training ("Test mIoU"). Without one, the test file
  selects the checkpoint, as in earlier versions; the reported score is then
  biased upwards and a warning says so. --val-file none asks for that although
  <data-dir>/val.txt exists. A validation file that shares samples with the
  training or test file is refused.

Image size: training uses random crops of --img-h x --img-w, taken after rescaling
  the image by 0.75, 1 or 1.25 (Stage 1 with --border-aware-pde: without rescaling).
  Validation and test resize the whole image to --img-h x --img-w; the log says so
  when the images have another size.
  --count-follows-crop multiply the object count of a training sample by the share
                       of the object pixels that its crop shows (mirrored objects
                       in the filled-up border of a small image count too).
                       Without it, the target is the count of the whole image.
  --scale-aware-pde    give the physics loss the pixel size of the rescaled
                       training image, so that alpha is in pixels² per second of
                       the stored image at every scale. Without it, the pixel
                       size is 1 at every scale.

Physics loss next to objects:
  --border-aware-pde   in the background beside a hot object the two terms of the
                       equation nearly cancel, and the plain residual settles on
                       alpha near 0 with a low k there. With this option
                       - where diffusion heats a pixel, k is trained on the
                         residual that the best alpha would leave, elsewhere on
                         the plain residual; k is held level between thermal
                         edges
                         (PDEResidualLoss(decoupled='heated', k_edge_weight=30));
                       - the physics loss takes only samples that training did
                         not rescale, because resizing blends object and
                         background at their border, and a pixel that mixes the
                         two does not obey the equation with the parameters of
                         the background. Stage 1 does not rescale: it takes
                         crops of the stored image, and images of the crop size
                         vary only by mirroring. Stage 2 leaves the rescaled
                         samples of a batch out of the physics term, not out of
                         the other losses. About one sample in three is not
                         rescaled, so about 56% of its steps have a physics term
                         at batch size 2 (33% at 1, 80% at 4), as the mean over
                         those samples. Frames that were resized when the
                         dataset was prepared, or that are stored at another
                         size than the RGB image, keep their blended borders.
                       Stage 1 then starts at six times --lr instead of twice:
                       at the lower rate alpha beside the objects was still far
                       too low when a Stage 1 of 240 steps ended. --stage1-lr
                       sets another rate; lower it if the loss jumps.
                       The ambient temperature is then estimated by --ambient
                       decay (see below).
                       It needs --num-frames 4 or more and cannot be combined
                       with --ablate-alpha or --ablate-k; --scale-aware-pde
                       changes nothing together with it. The weight was chosen
                       on heat-pulse scenes, whose objects are tens of degrees
                       warmer than the background; with a contrast of a few
                       degrees it can pull k towards one value over the image.
                       In the log, pde= then includes the added term. In Stage 2
                       it is the mean over the batches that had a sample for
                       the physics term (nan if none had), while total= counts
                       the term as 0 in the other batches; neither is comparable
                       with a run without the option.

Ambient temperature in the physics loss:
  --ambient            percentile (default without --border-aware-pde): the 10th
                       percentile of the last frame. While the background still
                       cools this is too high, and so is the k that the loss asks
                       for in the background.
                       decay (default with --border-aware-pde): the temperature
                       that the coolest tenth of the image is cooling towards,
                       from an exponential fitted to its mean in each frame. It
                       is the percentile where the frames show no such decay
                       (estimate_ambient in dataloader/thermal_sequence_dataset.py
                       lists the conditions), so --time-mode shuffle, reverse and
                       the repeat modes normally use the percentile. It was checked
                       on generated scenes only. A common offset that differs from
                       frame to frame, as cameras can have, disturbs it, most of
                       all where the scene cools slowly.

Time:
  --thermal-dt S       seconds between frames (default 0.1) for samples without a
                       Times/<sample>.npy file. Times/ files take precedence.
                       A line in the log says when the dataset has no Times/ folder.
  --thermal-encoder    per_frame (default; the output does not depend on the order
                       of the frames), factored3d ((2+1)D convolutions over time),
                       or features (per-pixel mean, slope, curvature, decay rate
                       and Laplacian computed with the frame times; not available
                       with --temporal-pcaf).
  --time-mode          control experiment applied to the frames of every split:
                       shuffle, reverse, repeat_first or repeat_mean.
Controls:
  --w-pde W            weight of the PDE loss in Stage 2 (default 0.1).
  --fix-gamma0         keep the count-guided gate scalar at zero, which makes the
                       gate an identity.
  --allow-partial-pretrain
                       let --stage2-only start although some physics_encoder
                       tensors are absent from the checkpoint or have another
                       shape (they stay randomly initialised).
  --moco-legacy-init   with --use-moco, do not copy the query encoder into the
                       momentum encoder at the start of Stage 2. Earlier versions
                       behaved this way: the momentum encoder then starts Stage 2
                       without the weights of Stage 1 or --stage2-only. Only for
                       reproducing earlier runs, which also need
                       --legacy-head-init: the momentum encoder then keeps
                       randomly initialised output layers.
  --legacy-head-init   initialise the output layers of the alpha and k heads of the
                       physics encoder as earlier versions did, 8 times larger.
                       With that start, k stayed at its lower limit inside
                       objects in most runs measured (README, "Numbers That
                       Differ from Earlier Versions"). No effect on weights that
                       --stage2-only loads; with --use-moco --moco-legacy-init
                       the momentum encoder keeps its random output layers, so
                       the option matters there too. Only for reproducing
                       earlier runs.

Checkpoint contents (all files):
  epoch          global epoch (for Stage 1 files, the Stage 1 epoch)
  model_state    state dict of SyntheticModel
  model_config   dict: every constructor argument of SyntheticModel, plus 'data'
                 (--data-dir as given) and 'num_frames'. Read it back with
                 build_model_from_checkpoint().
  time_mode      the --time-mode the model was trained with
  moco_legacy_init  whether --moco-legacy-init was given
  legacy_head_init  whether --legacy-head-init was given (absent from files
                 that this script wrote before the option existed, which all
                 used that start). After --stage2-only it says nothing about
                 the physics encoder, whose weights came from the file given
                 there: look at that file.
  count_follows_crop, scale_aware_pde, border_aware_pde  whether these options
                 were given (absent from files written before they existed: not
                 given). A file with border_aware_pde comes from an earlier
                 version of that option if its model_config has no
                 pde_unscaled_only (the physics loss also took rescaled samples)
                 or has pde_decoupled True (k was decoupled at every pixel,
                 which raised alpha inside objects), or if it has no stage1_lr
                 (Stage 1 started at twice --lr) or no ambient (percentile)
  ambient        how the physics loss estimated the ambient temperature (--ambient;
                 absent from files written before the entry existed: percentile)
  stage1_lr      learning rate at the start of Stage 1; None if the run had no
                 Stage 1 (absent from files written before the entry existed:
                 twice --lr)
  best.pth adds  miou, object_iou  (on the split that selected it)
  s1_epoch_*.pth and s2_epoch_*.pth add  stage, opt_state
  s2_epoch_*.pth adds  best_miou, best_epoch

Usage:
  # Stub backbone (fast, no special deps)
  python tools/train_synthetic.py \\
      --data-dir datasets/HiddenFruits_SynTrain \\
      --stage1-epochs 20 --stage2-epochs 30 --batch-size 2

  # VMamba backbone
  python tools/train_synthetic.py \\
      --data-dir datasets/HiddenFruits_SynTrain \\
      --backbone vmamba_tiny \\
      --stage1-epochs 20 --stage2-epochs 30 --batch-size 2 --lr 6e-5
"""

import os
import sys
import time
import argparse
import inspect
import logging
import warnings

# Must be set before importing torch / initialising CUDA.
# The 7×7 depthwise conv in SGCA.local_ctx allocates a ~1.28 GiB im2col
# workspace during forward that is freed then needed again during backward.
# Without this, the default allocator splits that block between forward and
# backward, leaving no contiguous chunk for the 1.07 GiB backward workspace.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:1280')

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import copy
import numpy as np

# ------------------------------------------------------------------
# Path setup
# ------------------------------------------------------------------
_HERE  = os.path.dirname(os.path.abspath(__file__))
_ROOT  = os.path.dirname(_HERE)                  # Code/HiddenObjectv2/
sys.path.insert(0, _ROOT)

from models.encoders.physics_encoder import PhysicsEncoder, THERMAL_ENCODERS
from models.fusion.pcaf import MultiScalePCAF, MultiScaleTemporalPCAF
from models.decoders.physics_decoder import PhysicsDecoder
from models.attention.count_guided_attention import CountGuidedSpatialAttention
from losses.physics_loss import PDEResidualLoss, ContrastiveThermalLoss
from dataloader.thermal_sequence_dataset import (
    AMBIENT_ESTIMATES,
    ThermalSequenceDataset,
    ThermalSequenceTrainPre,
    ThermalSequenceValPre,
    TIME_MODES,
)
from engine.splits import check_val_list

try:
    from tensorboardX import SummaryWriter
    HAS_TB = True
except ImportError:
    HAS_TB = False


# ===========================================================================
# Thermal view augmentation (for contrastive learning)
# ===========================================================================

@torch.no_grad()
def _augment_thermal_view(thermal_seq: torch.Tensor, times: torch.Tensor = None,
                          rgb: torch.Tensor = None):
    """
    Create a second augmented view of a thermal sequence for contrastive learning.

    Augmentations (all physics-consistent):
      1. Gaussian noise: σ sampled uniformly in [0.1, 0.5] °C, simulates
         sensor noise variability across different LWIR cameras.
      2. Temporal jitter: randomly drop 1 interior frame and re-interpolate
         back to T frames, simulating different frame-rate captures.
      3. Random horizontal flip (50% probability), of the RGB image too if given:
         the encoder sees both and they must show the same scene.

    These perturbations change *how* the sequence is captured but not the
    underlying thermophysical properties (alpha, k), so a species-agnostic
    encoder should map both views to nearby latents.

    Args:
        thermal_seq: [B, T, H, W]  float32 thermal frames.
        times:       [B, T]        frame times (optional).
        rgb:         [B, 3, H, W]  RGB image of the scene (optional).
    Returns:
        augmented:   [B, T, H, W]  float32 second view. With times or rgb, a tuple
        (augmented, times2, rgb2) without the entries that were not given: times2
        are the times of the augmented frames, rgb2 is the RGB image that belongs
        to the second view.
    """
    B, T, H, W = thermal_seq.shape
    aug = thermal_seq.clone()

    # 1. Per-batch Gaussian noise with random σ
    sigma = torch.empty(B, 1, 1, 1, device=thermal_seq.device).uniform_(0.1, 0.5)
    aug = aug + sigma * torch.randn_like(aug)

    # 2. Temporal jitter: drop one interior frame, re-interpolate
    if T > 3:
        drop_idx = torch.randint(1, T - 1, (1,)).item()
        keep = [i for i in range(T) if i != drop_idx]           # T-1 frames
        aug_short = aug[:, keep]                                  # [B, T-1, H, W]
        # Interpolate back to T frames along the time axis
        aug_flat   = aug_short.view(B * (T - 1), 1, H, W)
        # Unsqueeze to (B, 1, T-1, H, W) for trilinear
        aug_5d     = aug_short.unsqueeze(1)                       # [B, 1, T-1, H, W]
        aug_interp = F.interpolate(aug_5d, size=(T, H, W),
                                   mode='trilinear', align_corners=False)
        aug = aug_interp.squeeze(1)                               # [B, T, H, W]
        if times is not None:
            # Same interpolation along time, so each new frame keeps its real time
            times = F.interpolate(times[:, keep].unsqueeze(1), size=T,
                                  mode='linear', align_corners=False).squeeze(1)

    # 3. Random horizontal flip (same decision for all frames in the batch)
    if torch.rand(1).item() > 0.5:
        aug = aug.flip(dims=[-1])
        if rgb is not None:
            rgb = rgb.flip(dims=[-1])

    out = (aug,) + tuple(x for x in (times, rgb) if x is not None)
    return out if len(out) > 1 else aug


# ===========================================================================
# VMamba backbone
# ===========================================================================

class StubBackbone(nn.Module):
    """
    4-stage stride-2 CNN that mimics VMamba's output format.
    Input:  concatenated [rgb, thermal_3ch] → [B, 6, H, W]
    Output: list of 4 feature maps, finest→coarsest
            [B, C0, H/2, W/2], [B, C1, H/4, W/4], [B, C2, H/8, W/8], [B, C3, H/16, W/16]
    """

    def __init__(self, channels=(64, 128, 256, 512)):
        super().__init__()
        in_ch = 6  # 3 RGB + 3 thermal (replicated)
        stages = []
        for out_ch in channels:
            stages.append(nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.SiLU(inplace=True),
            ))
            in_ch = out_ch
        self.stages = nn.ModuleList(stages)

    def forward(self, rgb: torch.Tensor, modal_x: torch.Tensor):
        """
        Args:
            rgb:     [B, 3, H, W]
            modal_x: [B, 1 or 3, H, W]  thermal frame
        Returns:
            list of 4 feature maps, finest → coarsest
        """
        if modal_x.shape[1] == 1:
            modal_x = modal_x.expand(-1, 3, -1, -1)
        x = torch.cat([rgb, modal_x], dim=1)  # [B, 6, H, W]
        feats = []
        for stage in self.stages:
            x = stage(x)
            feats.append(x)
        return feats   # finest → coarsest (each stage halves spatial dims)


# ===========================================================================
# VMamba backbone factory
# ===========================================================================

def _build_vmamba(backbone_name: str, pretrained=None):
    """
    Build a VMamba backbone.  Returns (backbone, channels).
    channels = [C1, C2, C3, C4] finest→coarsest.
    pretrained: True for the ImageNet weights (an error if they cannot be loaded), a
                path for another file, None for random weights.
    """
    from models.encoders.dual_vmamba import vssm_tiny, vssm_small
    if backbone_name == 'vmamba_tiny':
        return vssm_tiny(pretrained=pretrained), [96, 192, 384, 768]
    elif backbone_name == 'vmamba_small':
        return vssm_small(pretrained=pretrained), [96, 192, 384, 768]
    else:
        raise ValueError(f"Unknown backbone: {backbone_name}")


# ===========================================================================
# Model wrapper
# ===========================================================================

# Constructor arguments of SyntheticModel that only choose the initial weights. They
# are not part of model_config: a checkpoint holds every weight.
_INIT_ONLY_ARGS = ('pretrained_backbone', 'legacy_head_init')

# k_edge_weight of the physics loss with --border-aware-pde, with the default
# k_edge_scale of 2 degrees. Both were chosen on simulated heat-pulse scenes, whose
# objects are tens of degrees warmer than the background; see PDEResidualLoss for
# other contrasts.
BORDER_AWARE_K_EDGE_W = 30.0

# Learning rate of Stage 1 with --border-aware-pde, in units of --lr (2 without). alpha of
# the background has to grow to ten times its value at the start and follows k of the zone
# beside the objects, which is still far too low when a short Stage 1 at the lower rate
# ends.
BORDER_AWARE_STAGE1_LR = 6.0


class SyntheticModel(nn.Module):
    """Full physics-guided pipeline; backbone is either StubBackbone or VMamba."""

    STUB_CHANNELS = (64, 128, 256, 512)   # finest→coarsest

    def __init__(
        self,
        num_classes: int = 2,
        physics_hidden_dim: int = 64,
        physics_out_dim: int = 64,
        num_temporal_frames: int = 4,
        decoder_dim: int = 128,
        pcaf_num_heads: int = 4,
        img_size: tuple = (120, 160),
        thermal_dt: float = 0.1,
        thermal_dx: float = 1.0,
        pde_smooth_w: float = 0.01,
        pde_range_w: float = 0.001,
        pde_decoupled=False,           # PDEResidualLoss(decoupled=...): False, True or 'heated'
        pde_k_edge_w: float = 0.0,     # PDEResidualLoss(k_edge_weight=...)
        pde_k_edge_scale: float = 2.0, # PDEResidualLoss(k_edge_scale=...)
        pde_unscaled_only: bool = False,   # PDE loss only on samples that training did not rescale
        backbone_type: str = 'stub',  # 'stub' | 'vmamba_tiny' | 'vmamba_small'
        temporal_pcaf: bool = False,  # enable temporal decay trajectory attention
        w_contrast: float = 0.0,      # weight for SimCLR contrastive loss
        contrastive_temp: float = 0.07,
        use_moco: bool = False,        # replace SimCLR with MoCo momentum encoder
        moco_queue_size: int = 256,    # number of negative keys in MoCo queue
        moco_momentum: float = 0.999,  # EMA momentum for momentum encoder update
        moco_proj_dim: int = 128,      # projection head output dim for MoCo
        ablate_alpha: bool = False,   # Ablation: hold alpha_map = alpha_min constant
        ablate_k: bool = False,       # Ablation: hold k_map = k_min constant
        thermal_encoder: str = 'per_frame',  # 'per_frame' | 'factored3d' | 'features'
        w_pde: float = 0.1,           # weight of the PDE loss in Stage 2
        pretrained_backbone: bool = True,  # load ImageNet weights into a VMamba backbone
        legacy_head_init: bool = False,    # PhysicsEncoder: output layers start as in earlier versions
    ):
        # Every constructor argument, so that a checkpoint can rebuild this model
        # (see build_model_from_checkpoint), except pretrained_backbone and
        # legacy_head_init, which only say where the initial weights come from.
        # Taken before any other local exists.
        _args = {k: v for k, v in locals().items()
                 if k not in ('self', '__class__') + _INIT_ONLY_ARGS}
        super().__init__()
        if temporal_pcaf and thermal_encoder == 'features':
            raise ValueError("temporal_pcaf needs per-frame features, which "
                             "thermal_encoder='features' does not produce")
        _args['img_size'] = tuple(int(v) for v in img_size)
        self.model_config  = _args
        self.w_pde         = w_pde
        self.num_classes   = num_classes
        self.img_size      = img_size
        self.temporal_pcaf = temporal_pcaf

        self.physics_encoder = PhysicsEncoder(
            hidden_dim=physics_hidden_dim,
            out_dim=physics_out_dim,
            num_temporal_frames=num_temporal_frames,
            ablate_alpha=ablate_alpha,
            ablate_k=ablate_k,
            thermal_encoder=thermal_encoder,
            thermal_dt=thermal_dt,
            legacy_head_init=legacy_head_init,
        )

        # Count-Guided Spatial Attention: inserted between PhysicsEncoder and PCAF.
        # Predicts a spatial density map + early count from f_phy, then reweights
        # f_phy toward high-density regions.  γ=0 at init → identity startup.
        self.count_guided_attn = CountGuidedSpatialAttention(
            in_dim=physics_out_dim,
            bottleneck=64,
        )

        if backbone_type == 'stub':
            self.backbone = StubBackbone(channels=self.STUB_CHANNELS)
            vis_channels = list(self.STUB_CHANNELS)   # finest→coarsest
        else:
            self.backbone, vis_channels = _build_vmamba(
                backbone_type, pretrained=True if pretrained_backbone else None)

        self.vis_channels = vis_channels  # stored for parameter_groups

        # PCAF receives features coarse→fine
        _pcaf_cls = MultiScaleTemporalPCAF if temporal_pcaf else MultiScalePCAF
        self.pcaf = _pcaf_cls(
            physics_dim=physics_out_dim,
            vision_dims=list(reversed(vis_channels)),   # coarse→fine
            fused_dims=[decoder_dim] * 4,
            num_heads=pcaf_num_heads,
        )

        self.decoder = PhysicsDecoder(
            in_channels_list=[decoder_dim] * 4,
            phy_dim=physics_out_dim,
            num_classes=num_classes,
            decoder_dim=decoder_dim,
            img_size=img_size,
        )

        self.pde_loss = PDEResidualLoss(
            dt=thermal_dt, dx=thermal_dx,
            smoothness_weight=pde_smooth_w,
            range_weight=pde_range_w,
            decoupled=pde_decoupled,
            k_edge_weight=pde_k_edge_w,
            k_edge_scale=pde_k_edge_scale,
        )
        self.pde_unscaled_only = pde_unscaled_only
        self.seg_criterion   = nn.CrossEntropyLoss(ignore_index=255)
        self.count_criterion = nn.L1Loss()
        # Contrastive loss (disabled when w_contrast=0)
        self.w_contrast       = w_contrast
        self.contrastive_temp = contrastive_temp
        self.contrastive_loss = ContrastiveThermalLoss(temperature=contrastive_temp)
        # MoCo v2: momentum encoder + projection heads + queue
        self.use_moco = use_moco
        if use_moco:
            # Copies of the random weights. The trainer copies again at the start of
            # Stage 2, see moco_sync_momentum().
            self.encoder_k = copy.deepcopy(self.physics_encoder)
            for p in self.encoder_k.parameters():
                p.requires_grad_(False)
            self.proj_q = nn.Sequential(
                nn.Linear(physics_out_dim, physics_out_dim),
                nn.ReLU(inplace=True),
                nn.Linear(physics_out_dim, moco_proj_dim),
            )
            self.proj_k = copy.deepcopy(self.proj_q)
            for p in self.proj_k.parameters():
                p.requires_grad_(False)
            # Normalised queue: [moco_proj_dim, moco_queue_size]
            queue = F.normalize(torch.randn(moco_proj_dim, moco_queue_size), dim=0)
            self.register_buffer('moco_queue', queue)
            self.register_buffer('moco_queue_ptr', torch.zeros(1, dtype=torch.long))
            self.moco_queue_size = moco_queue_size
            self.moco_momentum   = moco_momentum

    def forward_physics_pretrain(self, rgb, thermal_seq, T_amb=None, times=None,
                                 pixel_size=None):
        """Stage 1: PDE residual only, no labels required.

        times: [B, T] frame times in seconds; None means thermal_dt apart.
        pixel_size: [B, 2] source pixels per pixel in y and x; None means 1."""
        alpha_map, k_map, _ = self.physics_encoder(thermal_seq, rgb, times=times)
        pde_loss, pde_dict, _ = self._physics_loss(thermal_seq, alpha_map, k_map, T_amb, times,
                                                   pixel_size)
        return pde_loss, pde_dict

    def _physics_loss(self, thermal_seq, alpha_map, k_map, T_amb, times, pixel_size):
        """(PDE loss, its entries, whether any sample took part).

        With pde_unscaled_only, only the samples that training did not rescale
        (pixel_size 1) take part: resizing blends object and background at their border,
        and a pixel that mixes the two does not obey the heat equation with the
        parameters of the background. Without such a sample the loss is a zero that
        still backpropagates, with zeros as entries. pixel_size None is taken to mean
        that no sample was rescaled."""
        if self.pde_unscaled_only and pixel_size is not None:
            keep = (pixel_size == 1).all(dim=1)
            if not bool(keep.any()):
                entries = dict.fromkeys(('pde', 'smooth', 'range', 'total'), 0.0)
                if self.pde_loss.k_edge_weight > 0:
                    entries['k_edge'] = 0.0
                return alpha_map.sum() * 0, entries, False
            if not bool(keep.all()):
                thermal_seq, alpha_map, k_map = thermal_seq[keep], alpha_map[keep], k_map[keep]
                if T_amb is not None and T_amb.dim() > 0 and T_amb.shape[0] == keep.shape[0]:
                    T_amb = T_amb[keep]
                if times is not None and times.dim() == 2 and times.shape[0] == keep.shape[0]:
                    times = times[keep]
            pixel_size = None
        loss, entries = self.pde_loss(thermal_seq, alpha_map, k_map, T_amb, times=times,
                                      pixel_size=pixel_size)
        return loss, entries, True

    def forward(self, rgb, thermal_seq, label=None, count_gt=None, T_amb=None,
                thermal_seq2=None, times=None, times2=None, rgb2=None, pixel_size=None):
        """Stage 2: full forward with all losses (logits only if label is None).

        count_gt: [B] object counts; samples with a negative count (no count
                  available) are left out of both count losses.
        times:    [B, T] frame times in seconds; None means thermal_dt apart.
        times2:   frame times of thermal_seq2; None means the same as times.
        rgb2:     RGB image aligned with thermal_seq2; None means rgb.
        pixel_size: [B, 2] source pixels per pixel in y and x, for the PDE loss;
                  None means 1."""
        if times2 is None:
            times2 = times
        if rgb2 is None:
            rgb2 = rgb
        if self.temporal_pcaf:
            alpha_map, k_map, f_phy, f_phy_temporal = \
                self.physics_encoder.forward_temporal(thermal_seq, rgb, times=times)
        else:
            alpha_map, k_map, f_phy = self.physics_encoder(thermal_seq, rgb, times=times)
            f_phy_temporal = None

        # Count-Guided Spatial Attention: reweights f_phy toward fruit-dense
        # regions; count_early is used for auxiliary L1 supervision.
        f_phy, count_early = self.count_guided_attn(f_phy)

        thermal_frame = thermal_seq.mean(dim=1, keepdim=True).expand(-1, 3, -1, -1)
        vis_feats = self.backbone(rgb, thermal_frame)          # finest→coarsest
        vis_feats_cf = list(reversed(vis_feats))               # coarse→fine
        if self.temporal_pcaf:
            fused_feats = self.pcaf(f_phy, vis_feats_cf, f_phy_temporal)
        else:
            fused_feats = self.pcaf(f_phy, vis_feats_cf)

        seg_out, count_out, _, _ = self.decoder(fused_feats, f_phy)

        if label is None:
            return seg_out

        seg_loss    = self.seg_criterion(seg_out, label.long())
        pde_loss, _, pde_used = self._physics_loss(thermal_seq, alpha_map, k_map, T_amb, times,
                                                   pixel_size)
        # A count of -1 means "not annotated": train the count heads on the others.
        has_count = None if count_gt is None else (count_gt.view(-1) >= 0)
        if has_count is not None and bool(has_count.any()):
            count_gt_f   = count_gt.float().view(-1, 1)[has_count]
            count_loss   = self.count_criterion(count_out[has_count],   count_gt_f)
            count_early_loss = self.count_criterion(count_early[has_count], count_gt_f)
        else:
            count_loss       = seg_out.new_zeros(())
            count_early_loss = seg_out.new_zeros(())

        # Contrastive loss on global-pooled f_phy embeddings.
        # thermal_seq2 is an augmented second view passed in from the training loop.
        if thermal_seq2 is not None and self.use_moco:
            # ── MoCo v2 path ────────────────────────────────────────────────
            # Query: online encoder (gradients flow back through physics_encoder)
            q = F.adaptive_avg_pool2d(f_phy, 1).flatten(1)   # [B, D]
            q = F.normalize(self.proj_q(q), dim=1)            # [B, P]
            # Key: momentum encoder on augmented view (no gradients)
            with torch.no_grad():
                if self.temporal_pcaf:
                    _, _, f_phy_k, _ = self.encoder_k.forward_temporal(
                        thermal_seq2, rgb2, times=times2)
                else:
                    _, _, f_phy_k = self.encoder_k(thermal_seq2, rgb2, times=times2)
                k = F.adaptive_avg_pool2d(f_phy_k, 1).flatten(1)   # [B, D]
                k = F.normalize(self.proj_k(k), dim=1)              # [B, P]
            # InfoNCE: pos = (q, k+), neg = queue
            l_pos = torch.einsum('bd,bd->b', q, k).unsqueeze(1)        # [B, 1]
            l_neg = torch.einsum('bd,dk->bk', q,
                                 self.moco_queue.clone().detach())      # [B, K]
            logits = torch.cat([l_pos, l_neg], dim=1) / self.contrastive_temp
            moco_lbl = torch.zeros(logits.shape[0], dtype=torch.long,
                                   device=logits.device)
            contrast_loss = F.cross_entropy(logits, moco_lbl)
            self._moco_dequeue_enqueue(k)
        elif thermal_seq2 is not None and self.w_contrast > 0:
            # ── Original SimCLR path (legacy, B=2 regime) ───────────────────
            _, _, f_phy2 = self.physics_encoder(thermal_seq2, rgb2, times=times2)
            z1 = F.adaptive_avg_pool2d(f_phy, 1).flatten(1)   # [B, D]
            z2 = F.adaptive_avg_pool2d(f_phy2, 1).flatten(1)  # [B, D]
            contrast_loss = self.contrastive_loss(z1, z2)
        else:
            contrast_loss = seg_out.new_zeros(())

        total = (
            seg_loss
            + self.w_pde * pde_loss
            + 0.05 * count_loss
            + 0.05 * count_early_loss
            + self.w_contrast * contrast_loss
        )
        return total, {
            'seg': seg_loss, 'pde': pde_loss,
            'count': count_loss, 'count_early': count_early_loss,
            'contrast': contrast_loss,
            'pde_used': pde_used,    # False: no sample of the batch took part in the PDE loss
        }

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad_(False)

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad_(True)

    @torch.no_grad()
    def moco_sync_momentum(self):
        """Copy the query encoder and its projection head into the key side (MoCo v2).

        Copies the complete state, parameters and buffers. The key side stays without
        gradients. Does nothing without MoCo.

        Called once at the start of Stage 2, because the key side is created as a copy
        of the random initialisation and neither Stage 1 nor --stage2-only updates it.

        BatchNorm during Stage 2: moco_update_momentum() averages parameters only. The
        key encoder is in train mode like the rest of the model, so its key forward pass
        normalises with the statistics of the key batch and updates its own running
        statistics from them. After this copy they evolve separately from those of the
        query encoder, and no forward pass of the training uses them.
        """
        if not self.use_moco:
            return
        self.encoder_k.load_state_dict(self.physics_encoder.state_dict())
        self.proj_k.load_state_dict(self.proj_q.state_dict())

    @torch.no_grad()
    def moco_update_momentum(self):
        """EMA update of momentum encoder and projection head (MoCo v2).

        Called once per optimiser step from the training loop.
        encoder_k ← m·encoder_k + (1−m)·physics_encoder
        proj_k    ← m·proj_k    + (1−m)·proj_q
        Parameters only; see moco_sync_momentum() for the BatchNorm statistics.
        """
        if not self.use_moco:
            return
        m = self.moco_momentum
        for pq, pk in zip(self.physics_encoder.parameters(),
                          self.encoder_k.parameters()):
            pk.data = pk.data * m + pq.data * (1.0 - m)
        for pq, pk in zip(self.proj_q.parameters(),
                          self.proj_k.parameters()):
            pk.data = pk.data * m + pq.data * (1.0 - m)

    @torch.no_grad()
    def _moco_dequeue_enqueue(self, keys: torch.Tensor):
        """Circular FIFO enqueue of momentum keys [B, P] into the queue [P, K]."""
        B = keys.shape[0]
        ptr = int(self.moco_queue_ptr)
        end = ptr + B
        if end <= self.moco_queue_size:
            self.moco_queue[:, ptr:end] = keys.T
        else:
            tail = self.moco_queue_size - ptr
            self.moco_queue[:, ptr:]    = keys[:tail].T
            self.moco_queue[:, :B-tail] = keys[tail:].T
        self.moco_queue_ptr[0] = end % self.moco_queue_size


# ===========================================================================
# Rebuilding a model from a checkpoint
# ===========================================================================

# Entries of model_config that are not constructor arguments of SyntheticModel.
_CONFIG_EXTRAS = ('data', 'num_frames')

# Settings that may legitimately differ between training and evaluation. An
# override that differs from the stored value is used, with a warning. For every
# other setting such an override is an error.
_RUNTIME_KEYS = (
    'img_size', 'num_temporal_frames', 'num_frames', 'data', 'thermal_dt', 'thermal_dx',
    'pde_smooth_w', 'pde_range_w', 'pde_decoupled', 'pde_k_edge_w', 'pde_k_edge_scale',
    'pde_unscaled_only',
    'w_pde', 'w_contrast', 'contrastive_temp',
    'use_moco', 'moco_queue_size', 'moco_momentum', 'moco_proj_dim',
)

# state_dict prefixes that inference does not need: loss-module buffers (fixed
# kernels, rebuilt by the constructor) and the MoCo training machinery.
_LOSS_PREFIXES = ('pde_loss.', 'seg_criterion.', 'count_criterion.', 'contrastive_loss.')
_MOCO_PREFIXES = ('encoder_k.', 'proj_q.', 'proj_k.', 'moco_queue')


def _infer_model_config(state: dict) -> dict:
    """The constructor arguments that can be read off the weights of a checkpoint
    written before model_config existed."""
    cfg = {}
    cfg['temporal_pcaf'] = any('temporal_pgca' in k for k in state)

    enc = 'physics_encoder.thermal_3d.0.'
    if enc + 'spatial_conv.weight' in state:
        cfg['thermal_encoder'] = 'factored3d'
        cfg['physics_hidden_dim'] = state[enc + 'spatial_conv.weight'].shape[0]
    elif enc + 'conv.weight' in state:
        w = state[enc + 'conv.weight']
        if w.dim() == 5:
            raise RuntimeError(
                f'{enc}conv.weight has shape {tuple(w.shape)}: this checkpoint comes from a '
                f'version whose thermal branch used full 3D convolutions. This code has no such '
                f'encoder, so the checkpoint cannot be loaded.')
        # per_frame reads one thermal channel, features reads the feature stack
        cfg['thermal_encoder'] = 'per_frame' if w.shape[1] == 1 else 'features'
        cfg['physics_hidden_dim'] = w.shape[0]
    else:
        raise RuntimeError(f'The checkpoint has no {enc}* weights: it does not hold a SyntheticModel.')

    if 'physics_encoder.f_phy_proj.1.weight' in state:
        cfg['physics_out_dim'] = state['physics_encoder.f_phy_proj.1.weight'].shape[0]
    if 'backbone.stages.0.0.weight' in state:
        cfg['backbone_type'] = 'stub'
    if 'moco_queue' in state:
        cfg['use_moco'] = True
        cfg['moco_proj_dim'], cfg['moco_queue_size'] = state['moco_queue'].shape
    return cfg


def build_model_from_checkpoint(ckpt, **overrides):
    """
    Rebuild the SyntheticModel a checkpoint was saved from and load its weights.

    Args:
        ckpt:      Loaded checkpoint (dict with 'model_state', or a bare state
                   dict), or the path of one.
        overrides: SyntheticModel constructor arguments, 'num_frames' or 'data'.
                   None means "not given". num_frames and num_temporal_frames are
                   the same setting; give either.

    With 'model_config' in the checkpoint, that defines the model. An override may
    change a run-time setting (image size, number of frames, thermal_dt, loss
    weights, MoCo), with a warning if it differs from the stored value; one that
    contradicts any other stored setting raises ValueError.

    Without 'model_config' (older files), temporal PCAF, encoder type, encoder
    widths, the stub backbone and MoCo are inferred from the weights, and an
    override that contradicts them raises ValueError. The rest comes from the
    overrides: backbone_type is required for a VMamba checkpoint, and a warning
    lists the settings that were neither inferred nor given.

    Returns:
        (model, model_config): the model on the CPU in eval mode, and the complete
        settings used, with the keys of a stored model_config.

    Raises:
        RuntimeError if any weight is missing, unexpected or of another shape.
        Only the buffers of the loss modules and MoCo entries are exempt.

    The ImageNet weights of a VMamba backbone are not needed: every backbone weight
    comes from the checkpoint.
    """
    if isinstance(ckpt, (str, os.PathLike)):
        ckpt = torch.load(ckpt, map_location='cpu')
    if not isinstance(ckpt, dict):
        raise TypeError(f'expected a checkpoint dict or a path, got {type(ckpt).__name__}')
    state = ckpt.get('model_state')
    if state is None:
        if not ckpt or not all(isinstance(v, torch.Tensor) for v in ckpt.values()):
            raise RuntimeError(f"The checkpoint has no 'model_state' (keys: {list(ckpt)[:10]})")
        state = ckpt

    defaults = {name: par.default for name, par in
                inspect.signature(SyntheticModel.__init__).parameters.items()
                if name not in ('self',) + _INIT_ONLY_ARGS}

    overrides = {k: v for k, v in overrides.items() if v is not None}
    unknown = sorted(set(overrides) - set(defaults) - set(_CONFIG_EXTRAS))
    if unknown:
        raise TypeError(f'unknown setting(s) {unknown}; valid: '
                        f'{sorted(set(defaults) | set(_CONFIG_EXTRAS))}')
    if 'img_size' in overrides:
        overrides['img_size'] = tuple(int(v) for v in overrides['img_size'])
    n_frames = {overrides[k] for k in ('num_frames', 'num_temporal_frames') if k in overrides}
    if len(n_frames) > 1:
        raise ValueError('num_frames and num_temporal_frames are the same setting '
                         f'but were given different values: {sorted(n_frames)}')
    if n_frames:
        overrides['num_frames'] = overrides['num_temporal_frames'] = n_frames.pop()

    stored = ckpt.get('model_config') if state is not ckpt else None
    if stored is not None:
        known  = dict(stored)
        source = 'its model_config'
        bad = sorted(set(known) - set(defaults) - set(_CONFIG_EXTRAS))
        if bad:
            raise RuntimeError(f'model_config holds settings this version does not know: {bad}')
        if 'img_size' in known:
            known['img_size'] = tuple(known['img_size'])
    else:
        known  = _infer_model_config(state)
        source = 'its weights'

    conflicts = [f'{k}: checkpoint {known[k]!r}, requested {v!r}'
                 for k, v in overrides.items()
                 if k in known and k not in _RUNTIME_KEYS and known[k] != v]
    if conflicts:
        raise ValueError(f'The requested settings contradict the checkpoint ({source}): '
                         + '; '.join(conflicts))
    changed = [f'{k}: {known[k]!r} -> {v!r}' for k, v in overrides.items()
               if k in known and k in _RUNTIME_KEYS and known[k] != v]
    if changed:
        warnings.warn('build_model_from_checkpoint: using settings other than those stored in '
                      'the checkpoint: ' + '; '.join(changed), stacklevel=2)

    config = {**defaults, 'data': None, 'num_frames': None, **known, **overrides}
    if config['num_frames'] is None:
        config['num_frames'] = config['num_temporal_frames']
    if stored is None:
        if 'backbone_type' not in known and 'backbone_type' not in overrides:
            raise ValueError("The checkpoint has no model_config and its backbone is not the stub: "
                             "pass backbone_type='vmamba_tiny' or 'vmamba_small'")
        # Only settings that change what the model computes at inference
        assumed = [f'{k}={config[k]!r}' for k in
                   ('img_size', 'num_temporal_frames', 'thermal_dt', 'ablate_alpha', 'ablate_k')
                   if k not in known and k not in overrides]
        if assumed:
            warnings.warn('build_model_from_checkpoint: the checkpoint has no model_config; '
                          'assuming ' + ', '.join(assumed), stacklevel=2)

    model = SyntheticModel(**{k: v for k, v in config.items() if k not in _CONFIG_EXTRAS},
                           pretrained_backbone=False)

    model_sd = model.state_dict()
    exempt   = _LOSS_PREFIXES + _MOCO_PREFIXES
    required = {k for k in model_sd if not k.startswith(exempt)}
    given    = {k for k in state if not k.startswith(exempt)}
    problems = [f'missing from the checkpoint: {k}' for k in sorted(required - given)]
    problems += [f'not in the model: {k}' for k in sorted(given - required)]
    problems += [f'shape of {k}: checkpoint {tuple(state[k].shape)}, model {tuple(model_sd[k].shape)}'
                 for k in sorted(required & given) if state[k].shape != model_sd[k].shape]
    if problems:
        shown = problems[:20] + ([f'... and {len(problems) - 20} more'] if len(problems) > 20 else [])
        raise RuntimeError(
            f'The checkpoint does not match the model built from {source} and the given settings '
            f'({len(problems)} problem(s)):\n  ' + '\n  '.join(shown))
    load = {k: state[k] for k in given}
    # MoCo entries are restored where they fit; they are not needed for inference.
    load.update({k: v for k, v in state.items() if k.startswith(_MOCO_PREFIXES)
                 and k in model_sd and v.shape == model_sd[k].shape})
    model.load_state_dict(load, strict=False)   # completeness was checked above
    return model.eval(), config


def _warn_other_thermal_settings(model, ckpt: dict, log):
    """
    Warn when the checkpoint was trained with another frame spacing or thermal encoder
    than the model uses.

    The settings are read from model_config (tools/train_synthetic.py) or args
    (tools/pretrain_physics_unlabeled.py). Older files hold neither; nothing is said then.
    """
    stored = ckpt.get('model_config') or ckpt.get('args') or {}
    for key, effect in (
            ('thermal_dt', 'samples without a Times/ file had another time scale there'),
            ('thermal_encoder', 'the weights belong to another thermal branch')):
        if key in stored and stored[key] != model.model_config[key]:
            log.info(f'    WARNING: the checkpoint was trained with --{key.replace("_", "-")} {stored[key]}, '
                     f'this run uses {model.model_config[key]}: {effect}.')


def _load_pretrained(model, ckpt: dict, log, allow_partial: bool):
    """
    Start Stage 2 from the weights in ckpt['model_state'].

    Tensors whose shape differs from the model's are skipped and listed. Every
    physics_encoder tensor of the model has to be loaded, otherwise RuntimeError
    is raised unless allow_partial is set: a partly loaded encoder would run
    without any visible sign that its other layers are random.

    A stored thermal_dt or thermal_encoder that differs from the model's gives a warning.
    """
    if not isinstance(ckpt, dict) or 'model_state' not in ckpt:
        raise RuntimeError("--stage2-only: the checkpoint has no 'model_state' entry")
    _warn_other_thermal_settings(model, ckpt, log)
    state    = ckpt['model_state']
    model_sd = model.state_dict()
    skipped  = [k for k in state if k in model_sd and state[k].shape != model_sd[k].shape]
    missing, unexpected = model.load_state_dict(
        {k: v for k, v in state.items() if k not in skipped}, strict=False)

    enc_all  = [k for k in model_sd if k.startswith('physics_encoder.')]
    not_loaded = [k for k in enc_all if k in missing]          # includes skipped ones
    absent   = [k for k in not_loaded if k not in skipped]

    log.info(f'    physics_encoder: {len(enc_all) - len(not_loaded)} of {len(enc_all)} tensors loaded')
    log.info(f'    Whole model: missing={len(missing)}, unexpected={len(unexpected)}, '
             f'skipped for shape={len(skipped)}  (missing tensors keep their initialisation)')
    for k in skipped:
        log.info(f'      skipped {k}: checkpoint {tuple(state[k].shape)}, '
                 f'model {tuple(model_sd[k].shape)}')
    for k in absent:
        log.info(f'      not in checkpoint: {k}')
    if not_loaded:
        msg = (f'{len(not_loaded)} of {len(enc_all)} physics_encoder tensors were not loaded '
               f'({len(not_loaded) - len(absent)} with another shape, {len(absent)} absent from the '
               f'checkpoint), so they are random. The checkpoint probably comes from another '
               f'--thermal-encoder or an older encoder version.')
        if not allow_partial:
            raise RuntimeError(msg + ' Pass --allow-partial-pretrain to train anyway.')
        log.info(f'    WARNING: {msg} Continuing because of --allow-partial-pretrain.')


# ===========================================================================
# Metrics helpers
# ===========================================================================

def compute_miou(preds: np.ndarray, labels: np.ndarray, num_classes: int,
                 return_per_class: bool = False):
    """Mean Intersection-over-Union over all classes (ignores 255).

    When *return_per_class* is True, returns ``(mIoU, per_class_ious)``
    where *per_class_ious* is a list of length *num_classes*.
    """
    mask = labels != 255
    preds  = preds[mask]
    labels = labels[mask]
    ious = []
    for c in range(num_classes):
        tp = np.sum((preds == c) & (labels == c))
        fn = np.sum((preds != c) & (labels == c))
        fp = np.sum((preds == c) & (labels != c))
        denom = tp + fn + fp
        if denom > 0:
            ious.append(tp / denom)
        else:
            ious.append(float('nan'))
    valid = [v for v in ious if not np.isnan(v)]
    miou = float(np.mean(valid)) if valid else 0.0
    if return_per_class:
        return miou, ious
    return miou


# ===========================================================================
# Logging helpers
# ===========================================================================

class TeeLogger:
    """Write to both stdout and a log file simultaneously.

    Uses a dedicated 'train' child logger with its own handlers so that
    engine/logger.py's ``get_logger()`` (which clears the ROOT logger's
    handlers via ``del logger.handlers[:]`` at import time of dual_vmamba.py)
    cannot destroy our FileHandler.  Setting propagate=False prevents double-
    logging via the root logger after it gets a new handler from get_logger().
    """

    def __init__(self, log_path: str):
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self._log_path = log_path
        self._file_handler = logging.FileHandler(log_path, mode='w')
        self._file_handler.setFormatter(logging.Formatter('%(message)s'))
        self._file_handler.setLevel(logging.INFO)

        self._stream_handler = logging.StreamHandler(sys.stdout)
        self._stream_handler.setFormatter(logging.Formatter('%(message)s'))
        self._stream_handler.setLevel(logging.INFO)

        self.logger = logging.getLogger('train')
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False   # don't let the root logger swallow msgs
        self.logger.addHandler(self._file_handler)
        self.logger.addHandler(self._stream_handler)

    def info(self, msg: str):
        self.logger.info(msg)


# ===========================================================================
# Training stages
# ===========================================================================

def train_stage1(model, loader, optimizer, device, epoch, num_epochs, log):
    model.train()
    model.freeze_backbone()

    total_pde = 0.0
    n_iters = 0
    t0 = time.perf_counter()

    for batch in loader:
        rgb       = batch['data'].to(device, non_blocking=True)        # [B,3,H,W]
        therm     = batch['thermal_seq'].to(device, non_blocking=True) # [B,T,H,W]
        T_amb     = batch['T_amb'].to(device, non_blocking=True)       # [B]
        T_amb     = T_amb.view(-1, 1, 1, 1)                            # [B,1,1,1]

        times     = batch['times'].to(device, non_blocking=True)       # [B,T]
        pixel_size = batch.get('pixel_size')       # with --scale-aware-pde or --border-aware-pde
        if pixel_size is not None:
            pixel_size = pixel_size.to(device, non_blocking=True)      # [B,2]

        pde_loss, _ = model.forward_physics_pretrain(rgb, therm, T_amb, times=times,
                                                     pixel_size=pixel_size)

        optimizer.zero_grad()
        pde_loss.backward()
        nn.utils.clip_grad_norm_(model.physics_encoder.parameters(), 1.0)
        optimizer.step()

        total_pde += pde_loss.item()
        n_iters   += 1

    avg_pde = total_pde / max(n_iters, 1)
    elapsed = time.perf_counter() - t0
    log.info(
        f'[S1] Epoch {epoch:3d}/{num_epochs}  '
        f'pde={avg_pde:.4f}  '
        f't={elapsed:.1f}s'
    )
    return avg_pde


def train_stage2(model, loader, optimizer, device, epoch, num_epochs, log, scaler=None):
    model.train()
    model.unfreeze_backbone()

    total_loss = total_seg = total_pde = total_cnt = total_cnt_early = total_contrast = 0.0
    n_iters = n_pde = 0
    t0 = time.perf_counter()

    use_contrast = model.w_contrast > 0

    for batch in loader:
        rgb      = batch['data'].to(device, non_blocking=True)
        therm    = batch['thermal_seq'].to(device, non_blocking=True)
        label    = batch['label'].to(device, non_blocking=True)
        T_amb    = batch['T_amb'].to(device, non_blocking=True).view(-1, 1, 1, 1)
        times    = batch['times'].to(device, non_blocking=True)
        count_gt = batch.get('count_gt')
        if count_gt is not None:
            count_gt = count_gt.to(device, non_blocking=True)
        pixel_size = batch.get('pixel_size')       # with --scale-aware-pde or --border-aware-pde
        if pixel_size is not None:
            pixel_size = pixel_size.to(device, non_blocking=True)

        # Generate augmented second view (thermal, times, RGB) for contrastive loss
        therm2, times2, rgb2 = (_augment_thermal_view(therm, times, rgb) if use_contrast
                                else (None, None, None))

        optimizer.zero_grad()
        if scaler is not None:
            with autocast():
                loss, losses = model(rgb, therm, label=label, count_gt=count_gt,
                                     T_amb=T_amb, thermal_seq2=therm2,
                                     times=times, times2=times2, rgb2=rgb2,
                                     pixel_size=pixel_size)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss, losses = model(rgb, therm, label=label, count_gt=count_gt,
                                 T_amb=T_amb, thermal_seq2=therm2,
                                 times=times, times2=times2, rgb2=rgb2,
                                 pixel_size=pixel_size)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        # MoCo v2: EMA-update momentum encoder after each optimiser step
        if model.use_moco:
            model.moco_update_momentum()

        total_loss      += loss.item()
        total_seg       += losses['seg'].item()
        if losses['pde_used']:
            total_pde   += losses['pde'].item()
            n_pde       += 1
        total_cnt       += losses['count'].item()
        total_cnt_early += losses['count_early'].item()
        total_contrast  += losses['contrast'].item()
        n_iters         += 1

    n = max(n_iters, 1)
    # Mean over the batches in which the PDE loss had a sample; nan if there was none
    avg_pde = total_pde / n_pde if n_pde else float('nan')
    elapsed = time.perf_counter() - t0
    gamma_val = model.count_guided_attn.gamma.item()
    contrast_str = f'  contrast={total_contrast/n:.4f}' if use_contrast else ''
    log.info(
        f'[S2] Epoch {epoch:3d}/{num_epochs}  '
        f'total={total_loss/n:.4f}  '
        f'seg={total_seg/n:.4f}  '
        f'pde={avg_pde:.4f}  '
        f'cnt={total_cnt/n:.4f}  '
        f'cnt_early={total_cnt_early/n:.4f}'
        f'{contrast_str}  '
        f'γ={gamma_val:.4f}  '
        f't={elapsed:.1f}s'
    )
    return total_loss / n, total_seg / n, avg_pde


@torch.no_grad()
def validate(model, val_dataset, device, num_classes, log, tta=False, tta_scales=None,
             val_hw=None, split_name='Val', return_per_class=False):
    """
    Evaluate on val_dataset and log mIoU and per-class IoU under split_name.

    Returns mIoU, or (mIoU, [IoU per class]) if return_per_class is set.

    Multi-scale TTA:
      For each scale s in tta_scales the input is resized to (H*s, W*s), the
      model runs, logits are upsampled back to label resolution, and accumulated.
      When --tta is also set, each scale is augmented with a horizontal flip,
      giving len(tta_scales)*2 forward passes.
    """
    model.eval()
    all_preds  = []
    all_labels = []

    if tta_scales is None:
        tta_scales = [1.0]

    for sample in val_dataset:
        rgb   = sample['data'].unsqueeze(0).to(device)      # [1, 3, H, W]
        therm = sample['thermal_seq'].unsqueeze(0).to(device)
        times = sample['times'].unsqueeze(0).to(device)     # [1, T]
        lbl   = sample['label'].numpy()
        lH, lW = lbl.shape

        # Resize to training resolution to avoid OOM on full-res images.
        # Outputs are resized back to label resolution before metric accumulation.
        if val_hw is not None:
            rgb   = F.interpolate(rgb,   size=val_hw, mode='bilinear', align_corners=False)
            therm = F.interpolate(therm, size=val_hw, mode='bilinear', align_corners=False)

        logit_sum = None

        for scale in tta_scales:
            # --- scale input ------------------------------------------------
            if abs(scale - 1.0) > 1e-4:
                sH = max(32, int(rgb.shape[-2] * scale))
                sW = max(32, int(rgb.shape[-1] * scale))
                rgb_s   = F.interpolate(rgb,   size=(sH, sW), mode='bilinear', align_corners=False)
                therm_s = F.interpolate(therm, size=(sH, sW), mode='bilinear', align_corners=False)
            else:
                rgb_s, therm_s = rgb, therm

            # --- original orientation ---------------------------------------
            # Disable cuDNN benchmark during single-sample validation.
            # PhysicsEncoder convolves full-resolution features of every frame.
            # At batch=1 (different from the batch=B used during training) cuDNN benchmarks a new
            # algorithm and may request a >4 GiB workspace.  Disabling
            # benchmark here forces a deterministic, memory-efficient path.
            with torch.backends.cudnn.flags(benchmark=False):
                seg_out = model(rgb_s, therm_s, times=times)
            if seg_out.shape[-2:] != (lH, lW):
                seg_out = F.interpolate(seg_out, size=(lH, lW), mode='bilinear', align_corners=False)
            logit_sum = seg_out if logit_sum is None else logit_sum + seg_out

            # --- horizontal flip at this scale (when --tta) -----------------
            if tta:
                rgb_f   = torch.flip(rgb_s,   dims=[-1])
                therm_f = torch.flip(therm_s, dims=[-1])
                with torch.backends.cudnn.flags(benchmark=False):
                    seg_f = model(rgb_f, therm_f, times=times)
                seg_f   = torch.flip(seg_f, dims=[-1])
                if seg_f.shape[-2:] != (lH, lW):
                    seg_f = F.interpolate(seg_f, size=(lH, lW), mode='bilinear', align_corners=False)
                logit_sum = logit_sum + seg_f

        pred = torch.argmax(logit_sum, dim=1).squeeze(0).cpu().numpy()
        all_preds.append(pred.ravel())
        all_labels.append(lbl.ravel())

    preds  = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    miou, per_cls = compute_miou(preds, labels, num_classes, return_per_class=True)
    cls_names = ['bg', 'fruit'] if num_classes == 2 else [f'c{i}' for i in range(num_classes)]
    parts = '  '.join(f'IoU_{cls_names[i]}={per_cls[i]:.4f}' for i in range(num_classes)
                       if not np.isnan(per_cls[i]))
    log.info(f'      {split_name:<4} mIoU = {miou:.4f}  ({parts})')
    return (miou, per_cls) if return_per_class else miou


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(description='Train HiddenObject on synthetic data')
    parser.add_argument('--data-dir',       default='datasets/HiddenFruits_SynTrain',
                        help='Path to synthetic dataset root')
    parser.add_argument('--backbone',       default='stub',
                        choices=['stub', 'vmamba_tiny', 'vmamba_small'],
                        help='Visual backbone (stub=lightweight CNN, vmamba_*=VMamba)')
    parser.add_argument('--random-backbone', action='store_true',
                        help='Start a vmamba_* backbone from random weights. Without this flag '
                             'its ImageNet weights are loaded, and a file that is missing or '
                             'does not fit is an error (the stub has no pretrained weights)')
    parser.add_argument('--stage1-epochs',  type=int, default=20)
    parser.add_argument('--stage2-epochs',  type=int, default=30)
    parser.add_argument('--batch-size',     type=int, default=2)
    parser.add_argument('--stage2-batch-size', type=int, default=None,
                        help='Batch size for Stage 2 (defaults to --batch-size)')
    parser.add_argument('--stage1-only',    action='store_true',
                        help='Run Stage 1 only and save checkpoint, then exit')
    parser.add_argument('--stage2-only',    default=None, metavar='CKPT',
                        help='Run Stage 2 only, loading Stage 1 weights from CKPT')
    parser.add_argument('--num-frames',     type=int, default=4)
    parser.add_argument('--img-h',          type=int, default=120)
    parser.add_argument('--img-w',          type=int, default=160)
    parser.add_argument('--lr',             type=float, default=3e-4)
    parser.add_argument('--stage1-lr',      type=float, default=None,
                        help='Learning rate at the start of Stage 1, which falls to a twentieth of '
                             'it along a cosine (default: twice --lr, with --border-aware-pde '
                             f'{BORDER_AWARE_STAGE1_LR:g} times --lr)')
    parser.add_argument('--weight-decay',   type=float, default=1e-2)
    parser.add_argument('--num-workers',    type=int, default=2)
    parser.add_argument('--tta',            action='store_true',
                        help='Enable test-time augmentation (horizontal flip) during val')
    parser.add_argument('--tta-scales',    default='1.0',
                        help='Comma-separated scale factors for multi-scale TTA '
                             '(e.g. 0.75,1.0,1.25). Active only when --tta is set. '
                             'Default 1.0 = single-scale (original behaviour).')
    parser.add_argument('--val-every',      type=int, default=5,
                        help='Run validation every N epochs (Stage 2 only)')
    parser.add_argument('--ckpt-every',     type=int, default=10,
                        help='Save checkpoint every N epochs')
    parser.add_argument('--seed',           type=int, default=42)
    parser.add_argument('--log-dir',        default=None,
                        help='Override log directory (default: logs/synthetic_<timestamp>)')
    parser.add_argument('--temporal-pcaf', action='store_true',
                        help='Enable temporal decay trajectory attention (TemporalPCAF)')
    parser.add_argument('--w-contrast',    type=float, default=0.0,
                        help='Weight for contrastive loss on physics-aware '
                             'latents (0 = disabled). Recommended: 0.1.')
    parser.add_argument('--use-moco',      action='store_true',
                        help='Replace SimCLR with MoCo v2 momentum encoder '
                             '(requires --w-contrast > 0). Effective queue provides '
                             'many negatives even at batch_size=2.')
    parser.add_argument('--moco-queue-size', type=int, default=256,
                        help='Number of negative keys in the MoCo queue (default: 256)')
    parser.add_argument('--moco-legacy-init', action='store_true',
                        help='With --use-moco: reproduce earlier runs, in which the momentum '
                             'encoder kept its random initialisation at the start of Stage 2 '
                             '(default: it is copied from the query encoder there)')
    parser.add_argument('--legacy-head-init', action='store_true',
                        help='Reproduce earlier runs: initialise the output layers of the alpha '
                             'and k heads of the physics encoder with the earlier, 8 times larger '
                             'scale, with which k stayed at its lower limit inside objects in '
                             'most runs measured (default: scaled by the number of inputs)')
    parser.add_argument('--ablate-alpha', action='store_true',
                        help='Ablation: replace learned alpha_map with constant alpha_min')
    parser.add_argument('--ablate-k',     action='store_true',
                        help='Ablation: replace learned k_map with constant k_min')
    parser.add_argument('--train-file',   default=None,
                        help='Override train split file (default: <data-dir>/train.txt)')
    parser.add_argument('--test-file',    default=None,
                        help='Override test split file (default: <data-dir>/test.txt)')
    parser.add_argument('--val-file',     default=None,
                        help='Validation split file that selects best.pth (default: '
                             '<data-dir>/val.txt if it exists; otherwise the test split '
                             'selects the checkpoint and a warning is logged). It must share '
                             'no sample with the training or test split. none: do not use '
                             '<data-dir>/val.txt')
    parser.add_argument('--count-follows-crop', action='store_true',
                        help='Multiply the object count of a training sample by the share of the '
                             'object pixels that its random crop shows; mirrored objects in '
                             'the filled-up border of an image smaller than the crop count too '
                             '(default: the count of the whole image is the target)')
    parser.add_argument('--scale-aware-pde', action='store_true',
                        help='Give the physics loss the pixel size of the randomly rescaled '
                             'training image, so that alpha is in pixels^2/s of the stored image '
                             'at every scale (default: pixel size 1 at every scale)')
    parser.add_argument('--ambient',        default=None, choices=AMBIENT_ESTIMATES,
                        help='Ambient temperature in the physics loss: the 10th percentile of the '
                             'last frame, or the temperature that the coolest tenth of the image '
                             'is cooling towards (default: percentile, with --border-aware-pde '
                             'decay)')
    parser.add_argument('--border-aware-pde', action='store_true',
                        help='Physics loss for the background next to objects: where diffusion heats '
                             'a pixel, k is trained on the residual that the best alpha would '
                             'leave, elsewhere on the plain residual; k is held level between '
                             f'thermal edges (weight {BORDER_AWARE_K_EDGE_W:g}, chosen for '
                             'heat-pulse scenes; it can flatten k where objects are only a few '
                             'degrees warmer); the physics loss takes only samples that '
                             'training does not rescale, so Stage 1 does not rescale and Stage 2 '
                             'leaves rescaled samples out of this loss. Stage 1 starts at '
                             f'{BORDER_AWARE_STAGE1_LR:g} times --lr unless --stage1-lr is given, '
                             'and the ambient temperature is estimated by --ambient decay unless '
                             'percentile is given. '
                             'Needs --num-frames 4 or '
                             'more; not with --ablate-alpha or --ablate-k (default: the plain '
                             'residual)')
    parser.add_argument('--w-pde',        type=float, default=0.1,
                        help='Weight of the PDE residual loss in Stage 2 (default: 0.1)')
    parser.add_argument('--thermal-dt',   type=float, default=0.1,
                        help='Seconds between stored thermal frames, for samples without a '
                             'Times/<sample>.npy file (default: 0.1)')
    parser.add_argument('--thermal-encoder', default='per_frame', choices=THERMAL_ENCODERS,
                        help='Thermal branch: per_frame (default; ignores frame order), '
                             'factored3d (convolutions over time) or features (per-pixel '
                             'slope, curvature, decay rate etc. from the frame times)')
    parser.add_argument('--time-mode',    default='none', choices=TIME_MODES,
                        help='Control: change the frames of every split after loading, '
                             'leaving their time stamps as they are')
    parser.add_argument('--fix-gamma0',   action='store_true',
                        help='Keep the count-guided gate scalar at zero (gate = identity)')
    parser.add_argument('--allow-partial-pretrain', action='store_true',
                        help='With --stage2-only: continue even if some physics_encoder '
                             'tensors are not loaded from the checkpoint')
    args = parser.parse_args()
    if args.temporal_pcaf and args.thermal_encoder == 'features':
        parser.error('--temporal-pcaf needs per-frame features, which '
                     '--thermal-encoder features does not produce')
    if not args.thermal_dt > 0:
        parser.error('--thermal-dt must be positive')
    if args.stage1_lr is None:
        args.stage1_lr = args.lr * (BORDER_AWARE_STAGE1_LR if args.border_aware_pde else 2)
    elif not args.stage1_lr > 0:
        parser.error('--stage1-lr must be positive')
    if args.ambient is None:
        args.ambient = 'decay' if args.border_aware_pde else 'percentile'
    if args.border_aware_pde and args.num_frames < 4:
        parser.error('--border-aware-pde needs --num-frames 4 or more: one alpha fits a single '
                     'interior frame, and k would not be trained')
    if args.border_aware_pde and (args.ablate_alpha or args.ablate_k):
        parser.error('--border-aware-pde cannot be combined with --ablate-alpha or --ablate-k: '
                     'it trains k for the alpha that fits best, which needs both maps trained')
    # With both maps constant the PDE loss depends on no weight: Stage 1 cannot train anything.
    skip_stage1 = args.ablate_alpha and args.ablate_k and not args.stage2_only
    if skip_stage1 and args.stage1_only:
        parser.error('--stage1-only cannot be combined with --ablate-alpha and --ablate-k '
                     'together: with both maps constant, Stage 1 has nothing to train')
    if skip_stage1:
        args.stage1_epochs = 0
    data_dir_arg = args.data_dir      # as given, for model_config

    # Parse TTA scale list
    tta_scales = [float(s.strip()) for s in args.tta_scales.split(',')]

    # ------------------------------------------------------------------
    # Resolve paths relative to HiddenObjectv2 root (not tools/)
    # ------------------------------------------------------------------
    if not os.path.isabs(args.data_dir):
        args.data_dir = os.path.join(_ROOT, args.data_dir)
    if args.train_file and not os.path.isabs(args.train_file):
        args.train_file = os.path.join(_ROOT, args.train_file)
    if args.test_file and not os.path.isabs(args.test_file):
        args.test_file = os.path.join(_ROOT, args.test_file)
    no_val_file = args.val_file == 'none'        # do not use <data-dir>/val.txt
    if no_val_file:
        args.val_file = None
    if args.val_file and not os.path.isabs(args.val_file):
        args.val_file = os.path.join(_ROOT, args.val_file)
    if args.val_file and not os.path.isfile(args.val_file):
        parser.error(f'--val-file {args.val_file} does not exist')
    default_val = os.path.join(args.data_dir, 'val.txt')
    if args.val_file is None and not no_val_file and os.path.isfile(default_val):
        args.val_file = default_val
    if args.val_file:                            # before anything is written
        check_val_list(
            args.val_file,
            [args.train_file or os.path.join(args.data_dir, 'train.txt'),
             args.test_file or os.path.join(args.data_dir, 'test.txt')],
            'To train without a validation split, pass --val-file none: the test split then '
            'selects best.pth and its score is biased upwards.')

    # ------------------------------------------------------------------
    # Device & reproducibility
    # ------------------------------------------------------------------
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        # Disable cuDNN benchmark globally.  PhysicsEncoder convolves
        # full-resolution features of every frame;
        # with benchmark=True, cuDNN selects an algorithm that may request
        # >4 GiB workspace for both training and validation, causing OOM on
        # 8 GiB GPUs even at batch=2.
        torch.backends.cudnn.benchmark = False

    # ------------------------------------------------------------------
    # Log directory
    # ------------------------------------------------------------------
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    log_dir = args.log_dir or os.path.join(_ROOT, 'logs', f'synthetic_{timestamp}')
    ckpt_dir = os.path.join(log_dir, 'ckpt')
    os.makedirs(ckpt_dir, exist_ok=True)

    log = TeeLogger(os.path.join(log_dir, 'train.log'))

    tb = None
    if HAS_TB:
        tb = SummaryWriter(log_dir=os.path.join(log_dir, 'tb'))
        log.info(f'TensorBoard logs → {os.path.join(log_dir, "tb")}')

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    setting = {
        'rgb_root':       os.path.join(args.data_dir, 'RGB'),
        'rgb_format':     '.png',
        'thermal_root':   os.path.join(args.data_dir, 'Thermal'),
        'thermal_format': '.npy',
        'gt_root':        os.path.join(args.data_dir, 'Label'),
        'gt_format':      '.png',
        'transform_gt':   False,
        'count_root':     os.path.join(args.data_dir, 'Counts'),
        'train_source':   args.train_file or os.path.join(args.data_dir, 'train.txt'),
        'eval_source':    args.test_file or os.path.join(args.data_dir, 'test.txt'),
        'class_names':    ['background', 'fruit'],
    }

    train_pre = ThermalSequenceTrainPre(
        crop_h=args.img_h, crop_w=args.img_w,
        mean=mean, std=std,
    )
    val_pre = ThermalSequenceValPre(mean=mean, std=std)

    def _train_dataset(preprocess):
        return ThermalSequenceDataset(
            setting=setting, split_name='train',
            preprocess=preprocess, num_frames=args.num_frames,
            frame_interval=args.thermal_dt, time_mode=args.time_mode,
            count_follows_crop=args.count_follows_crop,
            return_pixel_size=args.scale_aware_pde or args.border_aware_pde,
            ambient=args.ambient,
        )

    train_dataset = _train_dataset(train_pre)
    # With --border-aware-pde the physics loss takes only samples that were not rescaled,
    # so Stage 1, which has no other loss, does not rescale.
    stage1_dataset = train_dataset if not args.border_aware_pde else _train_dataset(
        ThermalSequenceTrainPre(crop_h=args.img_h, crop_w=args.img_w, mean=mean, std=std,
                                scale_range=[1.0]))

    def _eval_dataset(source):
        return ThermalSequenceDataset(
            setting={**setting, 'eval_source': source}, split_name='val',
            preprocess=val_pre, num_frames=args.num_frames,
            frame_interval=args.thermal_dt, time_mode=args.time_mode,
        )

    # val_dataset selects best.pth. test_dataset is scored once at the end, or is
    # None when there is no validation split and the test split does the selecting.
    if args.val_file:
        val_dataset  = _eval_dataset(args.val_file)
        test_dataset = _eval_dataset(setting['eval_source'])
    else:
        val_dataset  = _eval_dataset(setting['eval_source'])
        test_dataset = None

    s2_bs = args.stage2_batch_size if args.stage2_batch_size is not None else args.batch_size

    train_loader = DataLoader(
        stage1_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
    )
    train_loader_s2 = DataLoader(
        train_dataset,
        batch_size=s2_bs,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
    )

    log.info('=' * 65)
    log.info('  HiddenObject — Synthetic Training  (+CountGuidedAttn)')
    log.info(f'  Device:       {device}')
    log.info(f'  Backbone:     {args.backbone}'
             + ('  (random weights: --random-backbone)'
                if args.random_backbone and args.backbone != 'stub' else ''))
    log.info(f'  Data dir:     {args.data_dir}')
    log.info(f'  Train samples:{len(train_dataset)}  Val samples:{len(val_dataset)}'
             + (f'  Test samples:{len(test_dataset)}' if test_dataset is not None else ''))
    if test_dataset is None:
        reason = ('--val-file none' if no_val_file else
                  f'{default_val} not found, --val-file not given')
        log.info(f'  WARNING: no validation split ({reason}): the test split selects best.pth, so '
                 f'its score is optimistically biased.')
    else:
        log.info(f'  Selection:    best.pth by mIoU on {args.val_file}; test split scored once at the end')
    if len(train_dataset):
        with Image.open(os.path.join(setting['rgb_root'],
                                     train_dataset.file_names[0] + setting['rgb_format'])) as im:
            im_w, im_h = im.size
        if (im_h, im_w) != (args.img_h, args.img_w):
            log.info(f'  NOTE: the first training image is {im_h}x{im_w}, not {args.img_h}x{args.img_w}: '
                     f'training crops images at their own scale (times 0.75 to 1.25), validation and '
                     f'test resize the whole image to {args.img_h}x{args.img_w}, which changes the size '
                     f'of objects by a factor of {args.img_h / im_h:.3g} in height and '
                     f'{args.img_w / im_w:.3g} in width.'
                     + (' Stage 1 does not rescale (--border-aware-pde).'
                        if args.border_aware_pde else ''))
    log.info(f'  Batch size:   {args.batch_size} (S1) / {s2_bs} (S2)  '
             f'Iters/epoch: {len(train_loader)}')
    log.info('  Stage 1:      ' + (
        'none' if args.stage2_only or skip_stage1 else
        f'{args.stage1_epochs} epochs  (PDE pretraining, learning rate {args.stage1_lr:g})'))
    log.info(f'  Stage 2:      {args.stage2_epochs} epochs  (joint fine-tuning)')
    log.info(f'  CG-Attn:      enabled  (γ=0 init, w_count_early=0.05)')
    log.info(f'  Thermal:      encoder={args.thermal_encoder}  dt={args.thermal_dt}s (without Times/)  '
             f'w_pde={args.w_pde}')
    if not os.path.isdir(train_dataset.times_root):
        log.info(f'  NOTE: the dataset has no Times/ folder: frames are assumed {args.thermal_dt} s '
                 f'apart (--thermal-dt). Data with another real spacing needs that flag '
                 f'(low-contrast scenes and FLIR sequences: about 0.5 s).')
    if args.time_mode != 'none':
        log.info(f'  [CONTROL]     time_mode={args.time_mode} on all splits')
    if args.count_follows_crop:
        log.info('  Count target: scaled by the share of the object pixels in the training crop')
    if args.scale_aware_pde and not args.border_aware_pde:
        log.info('  Physics loss: pixel size follows the training scale (alpha in source pixels^2/s)')
    if args.border_aware_pde:
        log.info(f'  Physics loss: k trained on the residual left by the best alpha at the pixels '
                 f'that diffusion heats, on the plain residual elsewhere, and held level between '
                 f'thermal edges (weight {BORDER_AWARE_K_EDGE_W:g}); only on samples that '
                 f'training does not rescale: Stage 1 does not rescale, Stage 2 leaves the '
                 f'rescaled samples out of this loss')
        if args.scale_aware_pde:
            log.info('                --scale-aware-pde changes nothing then: every sample of '
                     'the physics loss has a pixel size of 1')
    log.info(f'  Ambient:      {AMBIENT_ESTIMATES[args.ambient]} (--ambient {args.ambient}), '
             f'in the physics loss')
    if args.fix_gamma0:
        log.info('  [CONTROL]     gate scalar gamma fixed at 0')
    if args.w_contrast > 0:
        if args.use_moco:
            _cl_tag = f'  (MoCo v2: K={args.moco_queue_size} queue  w={args.w_contrast})'
        else:
            _cl_tag = f'  (SimCLR/NT-Xent: w={args.w_contrast})'
    else:
        _cl_tag = '  (disabled)'
    log.info(f'  Contrast:     w_contrast={args.w_contrast}{_cl_tag}')
    if args.use_moco and args.moco_legacy_init and not args.stage1_only \
            and (args.stage2_only or args.stage1_epochs > 0):
        log.info('  WARNING (--moco-legacy-init): the momentum encoder of --use-moco is copied from the '
                 'randomly initialised physics encoder and not re-synchronised with the weights of '
                 'Stage 1 or --stage2-only: it starts Stage 2 from the random initialisation (or from '
                 'the momentum encoder in the --stage2-only checkpoint, if that holds one).')
    if args.legacy_head_init:
        log.info('  [LEGACY]      the alpha and k output layers of the physics encoder start with '
                 'the scale of earlier versions (--legacy-head-init)')
        if args.stage2_only:
            log.info('                --stage2-only replaces these weights where the checkpoint holds '
                     'them, so the option changes '
                     + ('only a momentum encoder that the checkpoint does not hold'
                        if args.use_moco and args.moco_legacy_init else 'nothing then'))
    if args.ablate_alpha or args.ablate_k:
        flags = []
        if args.ablate_alpha: flags.append('alpha=const(alpha_min)')
        if args.ablate_k:     flags.append('k=const(k_min)')
        log.info(f'  [ABLATION]    {", ".join(flags)}')
    log.info(f'  Log dir:      {log_dir}')
    log.info('=' * 65)

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    log.info('  Building model...')
    _t0 = time.time()
    model = SyntheticModel(
        num_classes=2,
        physics_hidden_dim=64,
        physics_out_dim=64,
        num_temporal_frames=args.num_frames,
        decoder_dim=128,
        pcaf_num_heads=4,
        img_size=(args.img_h, args.img_w),
        backbone_type=args.backbone,
        temporal_pcaf=args.temporal_pcaf,
        w_contrast=args.w_contrast,
        use_moco=args.use_moco,
        moco_queue_size=args.moco_queue_size,
        ablate_alpha=args.ablate_alpha,
        ablate_k=args.ablate_k,
        thermal_dt=args.thermal_dt,
        thermal_encoder=args.thermal_encoder,
        w_pde=args.w_pde,
        pde_decoupled='heated' if args.border_aware_pde else False,
        pde_k_edge_w=BORDER_AWARE_K_EDGE_W if args.border_aware_pde else 0.0,
        pde_unscaled_only=args.border_aware_pde,
        pretrained_backbone=not args.random_backbone,
        legacy_head_init=args.legacy_head_init,
    ).to(device)
    # Stored in every checkpoint; read by build_model_from_checkpoint()
    ckpt_meta = {
        'model_config': {**model.model_config, 'data': data_dir_arg, 'num_frames': args.num_frames},
        'time_mode':    args.time_mode,
        'moco_legacy_init': args.moco_legacy_init,
        'legacy_head_init': args.legacy_head_init,
        'count_follows_crop': args.count_follows_crop,
        'scale_aware_pde':  args.scale_aware_pde,
        'border_aware_pde': args.border_aware_pde,
        'ambient':          args.ambient,
        # None: this run had no Stage 1
        'stage1_lr': None if args.stage2_only or skip_stage1 else args.stage1_lr,
    }
    log.info(f'  Model built in {time.time()-_t0:.1f}s')

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    log.info(f'  Total params: {total_params:.2f}M')
    log.info('')

    # ------------------------------------------------------------------
    # Stage 1: Physics pre-training  (skipped if --stage2-only)
    # ------------------------------------------------------------------
    if args.stage2_only:
        log.info(f'--- Skipping Stage 1: loading weights from {args.stage2_only} ---')
        ckpt = torch.load(args.stage2_only, map_location=device)
        # A pretraining checkpoint holds only physics_encoder.* tensors; the other
        # modules keep their initialisation.
        _load_pretrained(model, ckpt, log, args.allow_partial_pretrain)
        # With pde_unscaled_only the physics loss saw a pixel size of 1 only, so alpha is in
        # source pixels whether or not --scale-aware-pde was given
        ckpt_unscaled = bool((ckpt.get('model_config') or {}).get('pde_unscaled_only', False))
        ckpt_scale_aware = bool(ckpt.get('scale_aware_pde', False))
        if (ckpt_scale_aware != args.scale_aware_pde
                and (ckpt_scale_aware or ckpt_unscaled)
                != (args.scale_aware_pde or args.border_aware_pde)):
            with_, without = (('this run', 'the checkpoint') if args.scale_aware_pde else
                              ('the checkpoint', 'this run'))
            log.info(f'    WARNING: {with_} uses --scale-aware-pde and {without} does not: alpha is '
                     f'in source pixels^2/s in the one, in pixels^2/s of the rescaled image in the '
                     f'other.')
        if bool(ckpt.get('border_aware_pde', False)) != args.border_aware_pde:
            with_, without = (('this run', 'the checkpoint') if args.border_aware_pde else
                              ('the checkpoint', 'this run'))
            log.info(f'    WARNING: {with_} uses --border-aware-pde and {without} does not: the '
                     f'two physics losses ask for different maps next to objects.')
        elif args.border_aware_pde:
            older = ([] if ckpt_unscaled else ['also took rescaled samples'])
            if (ckpt.get('model_config') or {}).get('pde_decoupled') != 'heated':
                older.append('decoupled k from alpha at every pixel')
            if older:
                log.info(f'    WARNING: the checkpoint comes from an earlier version of '
                         f'--border-aware-pde, whose physics loss {" and ".join(older)}; this '
                         f'run does not.')
        # Files of tools/pretrain_physics_unlabeled.py, which has an estimate of its own
        ckpt_ambient = ('the 5th percentile of the first frame' if 'encoder_state_dict' in ckpt
                        else AMBIENT_ESTIMATES[ckpt.get('ambient', 'percentile')])
        if ckpt_ambient != AMBIENT_ESTIMATES[args.ambient]:
            log.info(f'    WARNING: the physics loss of the checkpoint took the ambient temperature '
                     f'as {ckpt_ambient}, that of this run takes it as '
                     f'{AMBIENT_ESTIMATES[args.ambient]}: the two ask for a different k.')
        log.info('    Weights loaded.\n')
    elif skip_stage1:
        log.info('--- Skipping Stage 1: --ablate-alpha and --ablate-k hold both maps constant, '
                 'so the PDE loss has nothing to train ---\n')
    else:
        log.info('--- Stage 1: Physics Pre-Training ---')
        opt_s1 = torch.optim.AdamW(
            model.physics_encoder.parameters(),
            lr=args.stage1_lr,
            weight_decay=args.weight_decay,
        )
        sched_s1 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_s1, T_max=args.stage1_epochs, eta_min=args.stage1_lr / 20
        )

        for epoch in range(1, args.stage1_epochs + 1):
            avg_pde = train_stage1(
                model, train_loader, opt_s1, device,
                epoch, args.stage1_epochs, log,
            )
            sched_s1.step()

            if tb:
                tb.add_scalar('stage1/pde_loss', avg_pde, epoch)

            if epoch % args.ckpt_every == 0 or epoch == args.stage1_epochs:
                ckpt_path = os.path.join(ckpt_dir, f's1_epoch_{epoch:03d}.pth')
                torch.save({
                    'epoch': epoch,
                    'stage': 1,
                    'model_state': model.state_dict(),
                    'opt_state':   opt_s1.state_dict(),
                    **ckpt_meta,
                }, ckpt_path)
                log.info(f'      Saved checkpoint → {ckpt_path}')

        log.info(f'Stage 1 complete.\n')

        if args.stage1_only:
            log.info('--stage1-only flag set, exiting after Stage 1.')
            return

        del opt_s1, sched_s1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 2: Joint fine-tuning
    # ------------------------------------------------------------------
    if args.fix_gamma0:
        # After loading, so that a gate value in a --stage2-only checkpoint is reset too
        with torch.no_grad():
            model.count_guided_attn.gamma.zero_()
        model.count_guided_attn.gamma.requires_grad_(False)

    best_miou = 0.0
    best_obj_iou = float('nan')
    best_epoch = 0
    best_path  = os.path.join(ckpt_dir, 'best.pth')
    log.info('--- Stage 2: Joint Fine-Tuning ---')
    if args.use_moco and not args.moco_legacy_init:
        # Also when --stage2-only loaded a momentum encoder: this is a new Stage 2, not the
        # continuation of the one that wrote the checkpoint.
        model.moco_sync_momentum()
        log.info('    MoCo: momentum encoder and projection head copied from the query side')
    _s2_param_groups = [
        {'params': model.physics_encoder.parameters(),    'lr': args.lr},
        {'params': model.count_guided_attn.parameters(),  'lr': args.lr},
        {'params': model.pcaf.parameters(),               'lr': args.lr},
        {'params': model.decoder.parameters(),            'lr': args.lr},
        {'params': model.backbone.parameters(),           'lr': args.lr * 0.1},
    ]
    if args.use_moco:
        # proj_q is trained; encoder_k and proj_k are momentum-updated (no grad)
        _s2_param_groups.append({'params': model.proj_q.parameters(), 'lr': args.lr})
    opt_s2 = torch.optim.AdamW(_s2_param_groups, weight_decay=args.weight_decay)
    sched_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_s2, T_max=args.stage2_epochs, eta_min=args.lr * 0.01,
    )
    # VMamba's selective_scan_cuda kernel is fp32-only; disable AMP for it.
    scaler = GradScaler() if (torch.cuda.is_available() and args.backbone == 'stub') else None

    for epoch in range(1, args.stage2_epochs + 1):
        global_epoch = args.stage1_epochs + epoch

        avg_total, avg_seg, avg_pde = train_stage2(
            model, train_loader_s2, opt_s2, device,
            epoch, args.stage2_epochs, log, scaler=scaler,
        )
        sched_s2.step()

        if tb:
            tb.add_scalar('stage2/total_loss',    avg_total, global_epoch)
            tb.add_scalar('stage2/seg_loss',      avg_seg,   global_epoch)
            if avg_pde == avg_pde:     # nan: no batch of the epoch had a PDE loss
                tb.add_scalar('stage2/pde_loss',  avg_pde,   global_epoch)
            tb.add_scalar('stage2/cg_gamma',
                          model.count_guided_attn.gamma.item(), global_epoch)
            if args.w_contrast > 0 and avg_pde == avg_pde:
                tb.add_scalar('stage2/contrast_loss', avg_total - avg_seg - avg_pde,
                              global_epoch)  # approximate; logged separately

        # Validation
        if epoch % args.val_every == 0 or epoch == args.stage2_epochs:
            if torch.cuda.is_available():
                torch.cuda.synchronize()   # surface any async CUDA error from training
                torch.cuda.empty_cache()  # prevent fragmentation OOM during val forward
            miou, per_cls = validate(
                model, val_dataset, device, 2, log, tta=args.tta, tta_scales=tta_scales,
                val_hw=(args.img_h, args.img_w), return_per_class=True)
            obj_iou = float(per_cls[1])
            if tb:
                tb.add_scalar('val/mIoU', miou, global_epoch)
                tb.add_scalar('val/object_IoU', obj_iou, global_epoch)
            if miou > best_miou:
                best_miou    = miou
                best_obj_iou = obj_iou
                best_epoch   = global_epoch
                torch.save({
                    'epoch': global_epoch,
                    'miou':  best_miou,
                    'object_iou': best_obj_iou,
                    'model_state': model.state_dict(),
                    **ckpt_meta,
                }, best_path)
                log.info(f'      *** New best mIoU={best_miou:.4f}  saved → {best_path}'
                         f'  (IoU_fruit={best_obj_iou:.4f})')

        # Periodic checkpoint
        if epoch % args.ckpt_every == 0 or epoch == args.stage2_epochs:
            ckpt_path = os.path.join(ckpt_dir, f's2_epoch_{epoch:03d}.pth')
            torch.save({
                'epoch':       global_epoch,
                'stage':       2,
                'model_state': model.state_dict(),
                'opt_state':   opt_s2.state_dict(),
                'best_miou':   best_miou,
                'best_epoch':  best_epoch,
                **ckpt_meta,
            }, ckpt_path)
            log.info(f'      Saved checkpoint → {ckpt_path}')

    # ------------------------------------------------------------------
    # Test score of the selected checkpoint (only with a validation split)
    # ------------------------------------------------------------------
    test_scores = None
    if test_dataset is not None:
        if best_epoch == 0:
            log.info('  WARNING: no checkpoint was selected on the validation split, '
                     'so the test split was not scored.')
        else:
            log.info(f'--- Test split, checkpoint of global epoch {best_epoch} ---')
            model.load_state_dict(torch.load(best_path, map_location=device)['model_state'])
            test_scores = validate(
                model, test_dataset, device, 2, log, tta=args.tta, tta_scales=tta_scales,
                val_hw=(args.img_h, args.img_w), split_name='Test', return_per_class=True)
            if tb:
                tb.add_scalar('test/mIoU', test_scores[0], best_epoch)
                tb.add_scalar('test/object_IoU', test_scores[1][1], best_epoch)

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    total_epochs = args.stage1_epochs + args.stage2_epochs
    log.info('')
    log.info('=' * 65)
    log.info('  Training complete')
    log.info(f'  Total epochs:  {total_epochs} (S1={args.stage1_epochs}, S2={args.stage2_epochs})')
    log.info(f'  Best mIoU:     {best_miou:.4f}  @ global epoch {best_epoch}  '
             f'(IoU_fruit={best_obj_iou:.4f}, {"validation" if test_dataset is not None else "test"} split)')
    if test_scores is not None:
        log.info(f'  Test mIoU:     {test_scores[0]:.4f}  (IoU_fruit={test_scores[1][1]:.4f})')
    log.info(f'  Logs saved to: {log_dir}')
    log.info('=' * 65)

    if tb:
        tb.close()


if __name__ == '__main__':
    main()
