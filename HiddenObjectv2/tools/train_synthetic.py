"""
Standalone training script for HiddenObject on synthetic thermal data.

Supports two backbone options:
  --backbone stub        Lightweight 4-stage CNN (default, no extra deps)
  --backbone vmamba_tiny VMamba-Tiny (requires selective_scan CUDA ext)
  --backbone vmamba_small VMamba-Small

Two-stage training (mirrors train.py but self-contained):
  Stage 1 — Physics pre-training:  PDE residual loss only, PhysicsEncoder only
  Stage 2 — Joint fine-tuning:     seg + PDE + count losses, all modules

Logs saved to: logs/synthetic_YYYYMMDD_HHMMSS/
  train.log        plain-text metrics (one line per epoch)
  tb/              TensorBoard event files (optional)
  ckpt/            model checkpoints (.pth)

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
import logging

# Must be set before importing torch / initialising CUDA.
# The 7×7 depthwise conv in SGCA.local_ctx allocates a ~1.28 GiB im2col
# workspace during forward that is freed then needed again during backward.
# Without this, the default allocator splits that block between forward and
# backward, leaving no contiguous chunk for the 1.07 GiB backward workspace.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:1280')

import torch
import torch.nn as nn
import torch.nn.functional as F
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

from models.encoders.physics_encoder import PhysicsEncoder
from models.fusion.pcaf import MultiScalePCAF, MultiScaleTemporalPCAF
from models.decoders.physics_decoder import PhysicsDecoder
from models.attention.count_guided_attention import CountGuidedSpatialAttention
from losses.physics_loss import PDEResidualLoss, ContrastiveThermalLoss
from dataloader.thermal_sequence_dataset import (
    ThermalSequenceDataset,
    ThermalSequenceTrainPre,
    ThermalSequenceValPre,
)

try:
    from tensorboardX import SummaryWriter
    HAS_TB = True
except ImportError:
    HAS_TB = False


# ===========================================================================
# Thermal view augmentation (for contrastive learning)
# ===========================================================================

@torch.no_grad()
def _augment_thermal_view(thermal_seq: torch.Tensor) -> torch.Tensor:
    """
    Create a second augmented view of a thermal sequence for contrastive learning.

    Augmentations (all physics-consistent):
      1. Gaussian noise: σ sampled uniformly in [0.1, 0.5] °C, simulates
         sensor noise variability across different LWIR cameras.
      2. Temporal jitter: randomly drop 1 interior frame and re-interpolate
         back to T frames, simulating different frame-rate captures.
      3. Random horizontal flip (50% probability).

    These perturbations change *how* the sequence is captured but not the
    underlying thermophysical properties (alpha, k), so a species-agnostic
    encoder should map both views to nearby latents.

    Args:
        thermal_seq: [B, T, H, W]  float32 thermal frames.
    Returns:
        augmented:   [B, T, H, W]  float32 second view.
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

    # 3. Random horizontal flip (same decision for all frames in the batch)
    if torch.rand(1).item() > 0.5:
        aug = aug.flip(dims=[-1])

    return aug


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
    """
    from models.encoders.dual_vmamba import vssm_tiny, vssm_small, vssm_base
    if backbone_name == 'vmamba_tiny':
        return vssm_tiny(pretrained=pretrained), [96, 192, 384, 768]
    elif backbone_name == 'vmamba_small':
        return vssm_small(pretrained=pretrained), [96, 192, 384, 768]
    else:
        raise ValueError(f"Unknown backbone: {backbone_name}")


# ===========================================================================
# Model wrapper
# ===========================================================================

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
    ):
        super().__init__()
        self.num_classes   = num_classes
        self.img_size      = img_size
        self.temporal_pcaf = temporal_pcaf

        self.physics_encoder = PhysicsEncoder(
            hidden_dim=physics_hidden_dim,
            out_dim=physics_out_dim,
            num_temporal_frames=num_temporal_frames,
            ablate_alpha=ablate_alpha,
            ablate_k=ablate_k,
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
            self.backbone, vis_channels = _build_vmamba(backbone_type)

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
        )
        self.seg_criterion   = nn.CrossEntropyLoss(ignore_index=255)
        self.count_criterion = nn.L1Loss()
        # Contrastive loss (disabled when w_contrast=0)
        self.w_contrast       = w_contrast
        self.contrastive_temp = contrastive_temp
        self.contrastive_loss = ContrastiveThermalLoss(temperature=contrastive_temp)
        # MoCo v2: momentum encoder + projection heads + queue
        self.use_moco = use_moco
        if use_moco:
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

    def forward_physics_pretrain(self, rgb, thermal_seq, T_amb=None):
        """Stage 1: PDE residual only, no labels required."""
        alpha_map, k_map, _ = self.physics_encoder(thermal_seq, rgb)
        pde_loss, pde_dict = self.pde_loss(thermal_seq, alpha_map, k_map, T_amb)
        return pde_loss, pde_dict

    def forward(self, rgb, thermal_seq, label=None, count_gt=None, T_amb=None,
                thermal_seq2=None):
        """Stage 2: full forward with all losses."""
        if self.temporal_pcaf:
            alpha_map, k_map, f_phy, f_phy_temporal = \
                self.physics_encoder.forward_temporal(thermal_seq, rgb)
        else:
            alpha_map, k_map, f_phy = self.physics_encoder(thermal_seq, rgb)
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
        pde_loss, _ = self.pde_loss(thermal_seq, alpha_map, k_map, T_amb)
        if count_gt is not None:
            count_gt_f   = count_gt.float().view(-1, 1)
            count_loss   = self.count_criterion(count_out,   count_gt_f)
            count_early_loss = self.count_criterion(count_early, count_gt_f)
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
                        thermal_seq2, rgb)
                else:
                    _, _, f_phy_k = self.encoder_k(thermal_seq2, rgb)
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
            _, _, f_phy2 = self.physics_encoder(thermal_seq2, rgb)
            z1 = F.adaptive_avg_pool2d(f_phy, 1).flatten(1)   # [B, D]
            z2 = F.adaptive_avg_pool2d(f_phy2, 1).flatten(1)  # [B, D]
            contrast_loss = self.contrastive_loss(z1, z2)
        else:
            contrast_loss = seg_out.new_zeros(())

        total = (
            seg_loss
            + 0.1  * pde_loss
            + 0.05 * count_loss
            + 0.05 * count_early_loss
            + self.w_contrast * contrast_loss
        )
        return total, {
            'seg': seg_loss, 'pde': pde_loss,
            'count': count_loss, 'count_early': count_early_loss,
            'contrast': contrast_loss,
        }

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad_(False)

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad_(True)

    @torch.no_grad()
    def moco_update_momentum(self):
        """EMA update of momentum encoder and projection head (MoCo v2).

        Called once per optimiser step from the training loop.
        encoder_k ← m·encoder_k + (1−m)·physics_encoder
        proj_k    ← m·proj_k    + (1−m)·proj_q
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

        pde_loss, _ = model.forward_physics_pretrain(rgb, therm, T_amb)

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
    n_iters = 0
    t0 = time.perf_counter()

    use_contrast = model.w_contrast > 0

    for batch in loader:
        rgb      = batch['data'].to(device, non_blocking=True)
        therm    = batch['thermal_seq'].to(device, non_blocking=True)
        label    = batch['label'].to(device, non_blocking=True)
        T_amb    = batch['T_amb'].to(device, non_blocking=True).view(-1, 1, 1, 1)
        count_gt = batch.get('count_gt')
        if count_gt is not None:
            count_gt = count_gt.to(device, non_blocking=True)

        # Generate augmented second thermal view for contrastive loss
        therm2 = _augment_thermal_view(therm) if use_contrast else None

        optimizer.zero_grad()
        if scaler is not None:
            with autocast():
                loss, losses = model(rgb, therm, label=label, count_gt=count_gt,
                                     T_amb=T_amb, thermal_seq2=therm2)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss, losses = model(rgb, therm, label=label, count_gt=count_gt,
                                 T_amb=T_amb, thermal_seq2=therm2)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        # MoCo v2: EMA-update momentum encoder after each optimiser step
        if model.use_moco:
            model.moco_update_momentum()

        total_loss      += loss.item()
        total_seg       += losses['seg'].item()
        total_pde       += losses['pde'].item()
        total_cnt       += losses['count'].item()
        total_cnt_early += losses['count_early'].item()
        total_contrast  += losses['contrast'].item()
        n_iters         += 1

    n = max(n_iters, 1)
    elapsed = time.perf_counter() - t0
    gamma_val = model.count_guided_attn.gamma.item()
    contrast_str = f'  contrast={total_contrast/n:.4f}' if use_contrast else ''
    log.info(
        f'[S2] Epoch {epoch:3d}/{num_epochs}  '
        f'total={total_loss/n:.4f}  '
        f'seg={total_seg/n:.4f}  '
        f'pde={total_pde/n:.4f}  '
        f'cnt={total_cnt/n:.4f}  '
        f'cnt_early={total_cnt_early/n:.4f}'
        f'{contrast_str}  '
        f'γ={gamma_val:.4f}  '
        f't={elapsed:.1f}s'
    )
    return total_loss / n, total_seg / n, total_pde / n


@torch.no_grad()
def validate(model, val_dataset, device, num_classes, log, tta=False, tta_scales=None,
             val_hw=None):
    """
    Evaluate on val_dataset.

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
            # PhysicsEncoder.forward() always calls forward_temporal(), which
            # runs 3D convolutions on [1, C, T, H, W].  At batch=1 (different
            # from the batch=B used during training) cuDNN benchmarks a new
            # algorithm and may request a >4 GiB workspace.  Disabling
            # benchmark here forces a deterministic, memory-efficient path.
            with torch.backends.cudnn.flags(benchmark=False):
                seg_out = model(rgb_s, therm_s)
            if seg_out.shape[-2:] != (lH, lW):
                seg_out = F.interpolate(seg_out, size=(lH, lW), mode='bilinear', align_corners=False)
            logit_sum = seg_out if logit_sum is None else logit_sum + seg_out

            # --- horizontal flip at this scale (when --tta) -----------------
            if tta:
                rgb_f   = torch.flip(rgb_s,   dims=[-1])
                therm_f = torch.flip(therm_s, dims=[-1])
                with torch.backends.cudnn.flags(benchmark=False):
                    seg_f = model(rgb_f, therm_f)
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
    log.info(f'      Val  mIoU = {miou:.4f}  ({parts})')
    return miou


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(description='Train HiddenObject on synthetic data')
    parser.add_argument('--data-dir',       default='datasets/HiddenFruits_SynTrain',
                        help='Path to synthetic dataset root')
    parser.add_argument('--backbone',       default='stub',
                        choices=['stub', 'vmamba_tiny', 'vmamba_small', 'vmamba_base'],
                        help='Visual backbone (stub=lightweight CNN, vmamba_*=VMamba)')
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
    parser.add_argument('--ablate-alpha', action='store_true',
                        help='Ablation: replace learned alpha_map with constant alpha_min')
    parser.add_argument('--ablate-k',     action='store_true',
                        help='Ablation: replace learned k_map with constant k_min')
    parser.add_argument('--train-file',   default=None,
                        help='Override train split file (default: <data-dir>/train.txt)')
    parser.add_argument('--test-file',    default=None,
                        help='Override test split file (default: <data-dir>/test.txt)')
    args = parser.parse_args()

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

    # ------------------------------------------------------------------
    # Device & reproducibility
    # ------------------------------------------------------------------
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        # Disable cuDNN benchmark globally.  PhysicsEncoder.forward_temporal()
        # runs Conv3d on [B, C, T, H, W] and Conv2d on the collapsed output;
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

    train_dataset = ThermalSequenceDataset(
        setting=setting, split_name='train',
        preprocess=train_pre, num_frames=args.num_frames,
    )
    val_dataset = ThermalSequenceDataset(
        setting=setting, split_name='val',
        preprocess=val_pre, num_frames=args.num_frames,
    )

    s2_bs = args.stage2_batch_size if args.stage2_batch_size is not None else args.batch_size

    train_loader = DataLoader(
        train_dataset,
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
    log.info(f'  Backbone:     {args.backbone}')
    log.info(f'  Data dir:     {args.data_dir}')
    log.info(f'  Train samples:{len(train_dataset)}  Val samples:{len(val_dataset)}')
    log.info(f'  Batch size:   {args.batch_size} (S1) / {s2_bs} (S2)  '
             f'Iters/epoch: {len(train_loader)}')
    log.info(f'  Stage 1:      {args.stage1_epochs} epochs  (PDE pretraining)')
    log.info(f'  Stage 2:      {args.stage2_epochs} epochs  (joint fine-tuning)')
    log.info(f'  CG-Attn:      enabled  (γ=0 init, w_count_early=0.05)')
    if args.w_contrast > 0:
        if args.use_moco:
            _cl_tag = f'  (MoCo v2: K={args.moco_queue_size} queue  w={args.w_contrast})'
        else:
            _cl_tag = f'  (SimCLR/NT-Xent: w={args.w_contrast})'
    else:
        _cl_tag = '  (disabled)'
    log.info(f'  Contrast:     w_contrast={args.w_contrast}{_cl_tag}')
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
    ).to(device)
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
        # strict=False: the pretrain checkpoint contains only physics_encoder.*
        # keys.  All other components (backbone, pcaf, decoder) retain their
        # current initialisation (VMamba keeps its ImageNet-pretrained weights).
        # Also drop any checkpoint keys whose shape doesn't match the model
        # (e.g. Conv3d weights when the model now uses Conv2d in Conv3dBlock).
        model_sd = model.state_dict()
        ckpt_sd = {k: v for k, v in ckpt['model_state'].items()
                   if k not in model_sd or v.shape == model_sd[k].shape}
        missing, unexpected = model.load_state_dict(ckpt_sd, strict=False)
        log.info(f'    physics_encoder weights loaded  '
                 f'(missing={len(missing)}, unexpected={len(unexpected)})')
        if missing:
            log.info(f'    Missing (not in ckpt, kept random/pretrained): '
                     f'{missing[:3]}{"…" if len(missing) > 3 else ""}')
        log.info('    Weights loaded.\n')
    else:
        log.info('--- Stage 1: Physics Pre-Training ---')
        opt_s1 = torch.optim.AdamW(
            model.physics_encoder.parameters(),
            lr=args.lr * 2,
            weight_decay=args.weight_decay,
        )
        sched_s1 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_s1, T_max=args.stage1_epochs, eta_min=args.lr * 0.1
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
    best_miou = 0.0
    best_epoch = 0
    log.info('--- Stage 2: Joint Fine-Tuning ---')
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
            tb.add_scalar('stage2/pde_loss',      avg_pde,   global_epoch)
            tb.add_scalar('stage2/cg_gamma',
                          model.count_guided_attn.gamma.item(), global_epoch)
            if args.w_contrast > 0:
                tb.add_scalar('stage2/contrast_loss', avg_total - avg_seg - avg_pde,
                              global_epoch)  # approximate; logged separately

        # Validation
        if epoch % args.val_every == 0 or epoch == args.stage2_epochs:
            if torch.cuda.is_available():
                torch.cuda.synchronize()   # surface any async CUDA error from training
                torch.cuda.empty_cache()  # prevent fragmentation OOM during val forward
            miou = validate(model, val_dataset, device, 2, log, tta=args.tta, tta_scales=tta_scales,
                            val_hw=(args.img_h, args.img_w))
            if tb:
                tb.add_scalar('val/mIoU', miou, global_epoch)
            if miou > best_miou:
                best_miou  = miou
                best_epoch = global_epoch
                best_path  = os.path.join(ckpt_dir, 'best.pth')
                torch.save({
                    'epoch': global_epoch,
                    'miou':  best_miou,
                    'model_state': model.state_dict(),
                }, best_path)
                log.info(f'      *** New best mIoU={best_miou:.4f}  saved → {best_path}')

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
            }, ckpt_path)
            log.info(f'      Saved checkpoint → {ckpt_path}')

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    total_epochs = args.stage1_epochs + args.stage2_epochs
    log.info('')
    log.info('=' * 65)
    log.info('  Training complete')
    log.info(f'  Total epochs:  {total_epochs} (S1={args.stage1_epochs}, S2={args.stage2_epochs})')
    log.info(f'  Best mIoU:     {best_miou:.4f}  @ global epoch {best_epoch}')
    log.info(f'  Logs saved to: {log_dir}')
    log.info('=' * 65)

    if tb:
        tb.close()


if __name__ == '__main__':
    main()
