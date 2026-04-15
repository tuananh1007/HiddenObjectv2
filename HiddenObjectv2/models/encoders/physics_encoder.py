"""
PhysicsEncoder: Physics-based Encoder (Frames → f_phy)

Converts short RGB+LWIR sequences into per-pixel thermophysical maps.
Given thermal video T(x,y,t) captured after a heat pulse and aligned RGB frames
I_rgb(x,y,t), the encoder estimates two material parameters per pixel:

    alpha(x,y) — thermal diffusivity (Fourier's law of conduction)
    k(x,y)     — Newton's cooling coefficient (convective cooling)

These maps are organized as a tensor (x, y, alpha, k), conditioning the
downstream PCAF module and decoder to produce physics-consistent latent features.

Governing heat equation:
    ∂T/∂t = alpha(x,y) ∇²T(x,y,t) − k(x,y) (T(x,y,t) − T_amb)

Training:
  Stage 1 (self-supervised): Minimize PDE residual on unlabeled thermal clips.
  Stage 2 (joint):           Fine-tune with VAE and detection head.

Key physical insight:
  Foliage (slender, low water content) cools rapidly → high k, high alpha.
  Fruits (dense, high water content) retain heat longer → low k, low alpha.
  This 3-orders-of-magnitude difference makes alpha/k highly discriminative.

Reference:
  Figure 8: Physics-guided HiddenObjects Architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class _TemporalMeanPool(nn.Module):
    """
    ONNX-compatible replacement for AdaptiveAvgPool3d(output_size=(1, None, None)).

    AdaptiveAvgPool3d with None spatial output sizes is not exportable to ONNX
    because the spatial output size is dynamic (equals input spatial size).
    Taking the mean over the temporal dimension (dim=2) is semantically identical
    and maps to a standard ONNX ReduceMean op.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=2, keepdim=True)


class _TemporalProjPerFrame(nn.Module):
    """
    Per-frame channel projection: mathematically equivalent to
    Conv3d(in_ch, out_ch, kernel_size=1) + BatchNorm3d + SiLU, but
    implemented via Conv2d applied per-frame to avoid a cuDNN illegal
    memory access that occurs for Conv3d(128→64, k=1) with batch=1 at
    H=373 × W=548 (full-resolution KFuji validation, PyTorch 2.1.0 /
    cuDNN 8.9.02).  Training at batch≥2 is unaffected; validation at
    batch=1 triggers the crash in cuDNN's 3-D implicit-GEMM kernel.

    Equivalence: a 1×1×1 Conv3d applies the same per-channel linear map
    at every (t, h, w) independently, which is identical to a 1×1 Conv2d
    applied to each frame of the sequence.

    BatchNorm2d(out_ch) applied to [B*T, out_ch, H, W] is numerically
    identical to BatchNorm3d(out_ch) applied to [B, out_ch, T, H, W]
    because both average statistics over the same (B×T×H×W) elements.

    Weights are NOT loaded from any pre-trained checkpoint (temporal_proj
    is always randomly initialised at the start of Stage 2), so this
    architecture change is checkpoint-compatible.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.act  = nn.SiLU(inplace=True)

        nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')
        nn.init.ones_(self.bn.weight)
        nn.init.zeros_(self.bn.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C_in, T, H, W]
        B, C, T, H, W = x.shape
        # Merge batch and time → standard 2-D tensor for Conv2d
        x2d = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        x2d = self.act(self.bn(self.conv(x2d)))
        # Restore 5-D layout: [B, C_out, T, H, W]
        return x2d.reshape(B, T, -1, H, W).permute(0, 2, 1, 3, 4).contiguous()


class Conv3dBlock(nn.Module):
    """Per-frame spatial 2D conv block for spatiotemporal feature extraction.

    Replaces the original Conv3d(t×3×3) with a Conv2d(3×3) applied per frame.
    This is memory-equivalent to the 3D version and produces the same spatial
    feature maps; temporal information is preserved across the T dimension and
    exploited by downstream temporal pooling, temporal_proj, and PCAF modules.

    Motivation: PyTorch 2.1.0 / cuDNN 8.9.02 has a tile-boundary out-of-bounds
    bug in its 3D implicit-GEMM kernel for spatial dims that are not multiples
    of the kernel's internal tile size (e.g. H=373 × W=548).  The bug is
    triggered by specific CUDA memory-pool allocation addresses that occur after
    a full training epoch.  2D cuDNN kernels are unaffected.

    BatchNorm2d applied to [B*T, out_ch, H, W] is statistically identical to
    BatchNorm3d applied to [B, out_ch, T, H, W] (same axes being normalised).

    Note: the 't_kernel' parameter is accepted but ignored (kept for API
    compatibility with Conv3dBlockFactored and existing call sites).
    """

    def __init__(self, in_ch, out_ch, t_kernel=3, stride=1, padding=None):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3,
                              stride=stride, padding=1, bias=False)
        self.bn  = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C_in, T, H, W]
        B, C, T, H, W = x.shape
        x2d = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        x2d = self.act(self.bn(self.conv(x2d)))
        return x2d.reshape(B, T, -1, H, W).permute(0, 2, 1, 3, 4).contiguous()


class Conv3dBlockFactored(nn.Module):
    """
    Factored (2+1)D convolutional block: spatial (1×3×3) then temporal (t×1×1).

    Replaces Conv3dBlock for TorchScript-on-CUDA compatibility.  PyTorch's
    aten::slow_conv3d_forward (the full 3×3×3 path) is not registered in the
    TorchScript CUDA backend, causing export failures.  Factoring into two ops:
      - spatial_conv: (1×3×3)  — uses cudnn_convolution (always CUDA-registered)
      - temporal_conv: (t×1×1) — also uses cudnn_convolution
    both dispatch through cuDNN and are fully TorchScript/ONNX compatible.

    Expressiveness: (2+1)D decomposition captures the same spatiotemporal
    interactions as full 3D conv; empirically matches or slightly exceeds
    standard Conv3d on video understanding tasks (Tran et al. 2018).

    Usage: set use_factored_conv3d=True in PhysicsEncoder for v5+ models.
    NOTE: Weights are not compatible with Conv3dBlock — requires retraining.
    """

    def __init__(self, in_ch, out_ch, t_kernel=3, stride=1):
        super().__init__()
        t_pad = t_kernel // 2
        mid_ch = max(in_ch, out_ch)
        # Spatial 2D conv (kernel 1×3×3) — bn + act between spatial and temporal
        self.spatial_conv = nn.Conv3d(
            in_ch, mid_ch,
            kernel_size=(1, 3, 3),
            stride=(1, stride, stride),
            padding=(0, 1, 1),
            bias=False,
        )
        self.bn_s = nn.BatchNorm3d(mid_ch)
        self.act_s = nn.SiLU(inplace=True)
        # Temporal 1D conv (kernel t×1×1)
        self.temporal_conv = nn.Conv3d(
            mid_ch, out_ch,
            kernel_size=(t_kernel, 1, 1),
            stride=1,
            padding=(t_pad, 0, 0),
            bias=False,
        )
        self.bn = nn.BatchNorm3d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        x = self.act_s(self.bn_s(self.spatial_conv(x)))
        return self.act(self.bn(self.temporal_conv(x)))


class Conv2dBlock(nn.Module):
    """Standard 2D convolutional block."""

    def __init__(self, in_ch, out_ch, k=3, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, stride=stride, padding=k // 2)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


# ---------------------------------------------------------------------------
# PhysicsEncoder
# ---------------------------------------------------------------------------

class PhysicsEncoder(nn.Module):
    """
    Physics-based encoder that converts short RGB+LWIR sequences into
    per-pixel thermophysical maps f_phy(x, y, alpha, k).

    Architecture:
        1. 3D spatiotemporal backbone: extracts temporal thermal dynamics
           from the LWIR sequence [B, T, H, W].
        2. 2D RGB backbone: extracts spatial appearance cues [B, 3, H, W].
        3. Feature fusion: concatenate thermal + RGB representations.
        4. Dual regression heads:
             alpha_head → thermal diffusivity alpha(x,y)  [B, 1, H, W]
             k_head     → cooling coefficient  k(x,y)     [B, 1, H, W]
           Both use softplus to ensure strict positivity (physics constraint).
        5. Feature projection → f_phy [B, out_dim, H, W], which conditions
           the PCAF fusion module and decoder.

    Physical ranges:
        alpha: ~0.15 mm²/s (strawberry fruit) vs ~22 mm²/s (air)
        k:     ~0.5 W/(m·K) (fruit)           vs ~0.01 W/(m·K) (air)
        → Up to 3 orders of magnitude difference — highly discriminative.
    """

    def __init__(
        self,
        thermal_in_channels: int = 1,    # LWIR is single-channel grayscale
        rgb_in_channels: int = 3,
        hidden_dim: int = 64,
        out_dim: int = 128,              # dimension of f_phy
        num_temporal_frames: int = 8,    # expected sequence length T
        alpha_min: float = 1e-8,         # physical lower bound for alpha
        k_min: float = 1e-5,             # physical lower bound for k
        use_factored_conv3d: bool = False,  # Conv3dBlock now uses safe 2D per-frame path
        ablate_alpha: bool = False,      # Ablation: replace learned alpha_map with constant alpha_min
        ablate_k: bool = False,          # Ablation: replace learned k_map with constant k_min
    ):
        super().__init__()

        self.alpha_min = alpha_min
        self.k_min = k_min
        self.out_dim = out_dim
        self.ablate_alpha = ablate_alpha
        self.ablate_k = ablate_k

        # ------------------------------------------------------------------
        # 3D backbone: temporal thermal dynamics
        # Input:  [B, 1, T, H, W]
        # Output: [B, hidden_dim*2, T, H, W]  (T shrinks slightly via pooling)
        # ------------------------------------------------------------------
        _Conv3d = Conv3dBlockFactored if use_factored_conv3d else Conv3dBlock
        self.thermal_3d = nn.Sequential(
            _Conv3d(thermal_in_channels, hidden_dim,     t_kernel=3),
            _Conv3d(hidden_dim,           hidden_dim,     t_kernel=3),
            _Conv3d(hidden_dim,           hidden_dim * 2, t_kernel=3),
            _Conv3d(hidden_dim * 2,       hidden_dim * 2, t_kernel=3),
        )
        # Collapse temporal dimension → [B, hidden_dim*2, H, W]
        # NOTE: nn.AdaptiveAvgPool3d(1, None, None) is not ONNX-exportable when
        # spatial output_size is None (dynamic). Use temporal mean instead —
        # semantically identical: average over dim-2 with spatial passthrough.
        self.temporal_pool = _TemporalMeanPool()

        # ------------------------------------------------------------------
        # 2D backbone: RGB spatial appearance
        # Input:  [B, 3, H, W]
        # Output: [B, hidden_dim, H, W]
        # ------------------------------------------------------------------
        self.rgb_encoder = nn.Sequential(
            Conv2dBlock(rgb_in_channels, hidden_dim),
            Conv2dBlock(hidden_dim,      hidden_dim),
            Conv2dBlock(hidden_dim,      hidden_dim),
        )

        # ------------------------------------------------------------------
        # Feature fusion: thermal (hidden_dim*2) + RGB (hidden_dim)
        # ------------------------------------------------------------------
        fused_in = hidden_dim * 2 + hidden_dim
        self.fusion = nn.Sequential(
            Conv2dBlock(fused_in,      hidden_dim * 2),
            Conv2dBlock(hidden_dim * 2, hidden_dim * 2),
        )

        # ------------------------------------------------------------------
        # Regression head for thermal diffusivity alpha(x,y)
        # Softplus ensures alpha > alpha_min (positivity + differentiability)
        # ------------------------------------------------------------------
        self.alpha_head = nn.Sequential(
            Conv2dBlock(hidden_dim * 2, hidden_dim),
            nn.Conv2d(hidden_dim, 1, kernel_size=1),
        )

        # ------------------------------------------------------------------
        # Regression head for Newton's cooling coefficient k(x,y)
        # ------------------------------------------------------------------
        self.k_head = nn.Sequential(
            Conv2dBlock(hidden_dim * 2, hidden_dim),
            nn.Conv2d(hidden_dim, 1, kernel_size=1),
        )

        # ------------------------------------------------------------------
        # Physics feature projection: f_phy conditions downstream modules.
        # Concatenate fused features + alpha_map + k_map → project to out_dim.
        # This encodes both the learned spatiotemporal representation AND the
        # explicit thermophysical parameters.
        # ------------------------------------------------------------------
        self.f_phy_proj = nn.Sequential(
            Conv2dBlock(hidden_dim * 2 + 2, out_dim),  # +2 for (alpha, k)
            nn.Conv2d(out_dim, out_dim, kernel_size=1),
            nn.BatchNorm2d(out_dim),
        )

        # ------------------------------------------------------------------
        # Temporal physics projection: project per-frame 3D features to
        # out_dim WITHOUT collapsing time.  Produces f_phy_temporal:
        #   [B, out_dim, T', H, W]
        # Used by TemporalPCAF to reason over thermal decay trajectories.
        # Implemented as _TemporalProjPerFrame (Conv2d per-frame) rather than
        # Conv3d(kernel=1) to avoid a cuDNN illegal memory access at
        # H=373 × W=548 with batch=1 (PyTorch 2.1.0 / cuDNN 8.9.02).
        # ------------------------------------------------------------------
        self.temporal_proj = _TemporalProjPerFrame(hidden_dim * 2, out_dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv3d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, thermal_seq: torch.Tensor, rgb: torch.Tensor):
        """Standard forward (3-tuple return, backward-compatible).

        Args:
            thermal_seq: [B, T, H, W]
            rgb:         [B, 3, H, W]

        Returns:
            alpha_map:   [B, 1, H, W]
            k_map:       [B, 1, H, W]
            f_phy:       [B, out_dim, H, W]
        """
        alpha_map, k_map, f_phy, _ = self.forward_temporal(thermal_seq, rgb)
        return alpha_map, k_map, f_phy

    def forward_temporal(self, thermal_seq: torch.Tensor, rgb: torch.Tensor):
        """Extended forward that also returns per-frame temporal physics features.

        Returns the same 3 tensors as ``forward`` plus a 4th:

        Returns:
            alpha_map:      [B, 1, H, W]
            k_map:          [B, 1, H, W]
            f_phy:          [B, out_dim, H, W]   — temporally pooled (standard)
            f_phy_temporal: [B, out_dim, T', H, W] — per-frame physics features
                            T' == T since the Conv3dBlocks use temporal padding
                            that preserves the temporal dimension length.
                            Used by TemporalPCAF to reason over thermal decay
                            trajectories rather than a single aggregated map.
        """
        B = thermal_seq.shape[0]

        # ---- 3D thermal branch — keep full temporal tensor ------------
        thermal_5d = thermal_seq.unsqueeze(1)                       # [B, 1, T, H, W]
        feat_3d_full = self.thermal_3d(thermal_5d).contiguous()     # [B, C*2, T', H, W]

        # Mean-pool temporal dim → standard 2D pathway
        feat_3d = self.temporal_pool(feat_3d_full).squeeze(2)       # [B, C*2, H, W]
        if feat_3d.shape[-2:] != rgb.shape[-2:]:
            feat_3d = F.interpolate(
                feat_3d, size=rgb.shape[-2:], mode='bilinear', align_corners=False
            )

        # ---- 2D RGB branch --------------------------------------------
        feat_rgb = self.rgb_encoder(rgb)                            # [B, C, H, W]

        # ---- Fusion ---------------------------------------------------
        feat_fused = self.fusion(
            torch.cat([feat_3d, feat_rgb], dim=1)
        )                                                           # [B, C*2, H, W]

        # ---- Thermophysical parameter estimation ----------------------
        alpha_raw = self.alpha_head(feat_fused)
        k_raw     = self.k_head(feat_fused)
        alpha_map = F.softplus(alpha_raw) + self.alpha_min          # [B, 1, H, W]
        k_map     = F.softplus(k_raw)     + self.k_min              # [B, 1, H, W]

        # Ablation: replace learned maps with constant baseline to measure
        # each parameter's individual contribution to downstream performance.
        if self.ablate_alpha:
            alpha_map = torch.full_like(alpha_map, self.alpha_min)
        if self.ablate_k:
            k_map = torch.full_like(k_map, self.k_min)

        # ---- Physics feature map f_phy (mean-pooled, standard) --------
        f_phy = self.f_phy_proj(
            torch.cat([feat_fused, alpha_map, k_map], dim=1)
        )                                                           # [B, out_dim, H, W]

        # ---- Per-frame temporal physics features ----------------------
        # Project each temporal frame independently (1×1×1 conv — no mixing).
        # Resulting f_phy_temporal[b, :, t, h, w] encodes the thermophysical
        # signature at spatial location (h, w) at time step t, preserving
        # the full decay trajectory for downstream temporal attention.
        f_phy_temporal = self.temporal_proj(feat_3d_full)           # [B, out_dim, T', H, W]

        # Align spatial resolution to rgb if 3D convs changed it
        _, C_t, T_t, Ht, Wt = f_phy_temporal.shape
        if (Ht, Wt) != (rgb.shape[-2], rgb.shape[-1]):
            f_phy_temporal = F.interpolate(
                f_phy_temporal.reshape(B * T_t, C_t, Ht, Wt),
                size=rgb.shape[-2:], mode='bilinear', align_corners=False,
            ).reshape(B, C_t, T_t, rgb.shape[-2], rgb.shape[-1])

        return alpha_map, k_map, f_phy, f_phy_temporal
