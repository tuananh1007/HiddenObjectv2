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

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from losses.physics_loss import prepare_times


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
    """Conv2d(3×3) + BatchNorm + SiLU applied to every frame separately.

    Despite its name this is not a 3D convolution: it never mixes frames, and it
    computes different features from the Conv3d(t×3×3) it replaced. A stack of
    these blocks followed by a mean over time gives an output that does not
    depend on the order of the frames. Use Conv3dBlockFactored to mix frames.

    Motivation: PyTorch 2.1.0 / cuDNN 8.9.02 has a tile-boundary out-of-bounds
    bug in its 3D implicit-GEMM kernel for spatial dims that are not multiples
    of the kernel's internal tile size (e.g. H=373 × W=548).  The bug is
    triggered by specific CUDA memory-pool allocation addresses that occur after
    a full training epoch.  2D cuDNN kernels are unaffected.

    BatchNorm2d applied to [B*T, out_ch, H, W] is statistically identical to
    BatchNorm3d applied to [B, out_ch, T, H, W] (same axes being normalised).

    Note: the 't_kernel' parameter (temporal kernel size) is accepted but
    ignored; it is kept so that Conv3dBlockFactored can be used interchangeably.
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

    Usage: PhysicsEncoder(thermal_encoder='factored3d'), or the older alias
    use_factored_conv3d=True.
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
# Thermographic features (no learned parameters)
# ---------------------------------------------------------------------------

def _percentile(x: torch.Tensor, q: float) -> torch.Tensor:
    """Nearest-rank percentile (q in [0, 1]) of each row of x [B, N] → [B].

    kthvalue is used because torch.quantile limits the size of its input.
    """
    n = int(x.shape[1])                 # a tensor while the model is traced
    return x.kthvalue(1 + int(round(q * (n - 1))), dim=1).values


class ThermographicFeatures(nn.Module):
    """
    Per-pixel thermographic features of a sequence with known frame times.

    Input:  thermal_seq [B, T, H, W] in degrees, times [B, T] in seconds.
    Output: [B, 5, H, W], channels in this order:

      0 contrast   asinh of: time-mean frame minus its spatial median, over S
      1 slope      asinh of: least-squares line over time, as the temperature
                   change over half the clip, over S  (negative = cooling)
      2 curvature  asinh of: quadratic coefficient of the least-squares parabola,
                   with time mapped to [-1, 1] over the clip, over S
      3 decay      rate r in 1/s at which the pixel approaches ambient (below),
                   compressed to [-1, 1]
      4 laplacian  asinh of: 5-point Laplacian of the mean frame with replicated
                   edges (per pixel²), over S

    Scaling. S is one robust scale per sequence: half the distance between the
    1st and 99th percentile of all its values (all pixels and frames), but at
    least MIN_SCALE. It brings the bulk of the values to order one both for a
    20-degree heat pulse and for a 0.3-degree passive scene; the absolute
    contrast is given up on purpose. A warm object that covers less than about 1%
    of the image lies outside the percentiles and does not enter S, so its scaled
    values can reach hundreds. Channels 0, 1, 2 and 4 are therefore passed through
    asinh: the identity near zero (0.88 at 1), logarithmic for large values (6.0 at
    200, i.e. 20 degrees over the smallest S; the Laplacian at the corner of such an
    object is twice that and gives 6.7).

    Decay rate. With e = T - ambient, Newton cooling gives log|e| a straight line
    in time with slope -k. r is minus the slope of a weighted least-squares line
    through y = log(max(|e|, MIN_EXCESS) / MIN_EXCESS), with weights w = e²
    (the inverse variance of log|e| under constant temperature noise):

        r = - sum w (t - t_w)(y - y_w) / (sum w (t - t_w)² + reg),
        reg = DECAY_REG * MIN_EXCESS² * sum (t - mean t)²,

    t_w and y_w being weighted means. A pixel colder than ambient that warms
    towards it has the same positive r. While |e| > MIN_EXCESS in every frame the
    regulariser lowers r by at most 0.1%; where it never exceeds MIN_EXCESS, y and r
    are zero. A frame at the floor next to one above it gets a weight of up to
    MIN_EXCESS² (rising linearly until the neighbour is at 2 * MIN_EXCESS). It shows
    by when the excess was gone; with e² alone a pixel that cools within one frame
    interval would have a single weighted frame and r = 0, like a pixel at ambient.

    Limits. Once the excess has fallen below the floor r underestimates k, and a
    rate much above 1 / (frame spacing) cannot be resolved. With roughly even spacing r
    then saturates near log(first excess / MIN_EXCESS) / (first frame interval). For a
    pixel 20 degrees above ambient in an evenly spaced clip of 8 frames over 31 s that
    is 0.8/s: every k above about 0.8/s looks alike. With a first interval much shorter
    than the clip the regulariser, which grows with the length of the clip, lowers this
    limit, and r is not monotone in k once the excess is below the floor. Frames at
    31 s * [0, .03, .1, .2, .35, .5, .8, 1] and 20 degrees give at most 1.93/s where the
    formula says 3.97/s, and r falls from 1.87 at k = 2.4/s to 1.61 near k = 3.25/s
    before it rises again.
    The channel is exactly zero for a pixel within MIN_EXCESS (0.5 degrees) of ambient
    in every frame, so scenes with less contrast leave it at zero everywhere.
    An error of the ambient estimate changes r where the excess is of similar size.
    With heat conduction r is an effective rate of the pixel, not Newton's k.

    Slope and curvature are relative to the length of the clip, so the decay
    channel is the one that carries the physical time scale. Useful rates run from
    below 0.001/s (whole fruit) to several per second (simulated leaves), hence a
    fixed asinh compression: r is clipped to ±MAX_RATE and mapped to
    asinh(r / RATE_KNEE) / asinh(MAX_RATE / RATE_KNEE), linear below RATE_KNEE and
    logarithmic above (0.001/s gives 0.013, 0.01/s 0.12, 0.1/s 0.39, 1/s 0.70).

    Ambient is estimated as the 10th percentile of the last frame, as the data
    loader does by default.

    With one frame, channels 1 to 3 are zero; with two, channel 2 is zero.
    """

    NUM_CHANNELS = 5
    MIN_SCALE  = 0.1     # degrees; about twice the noise of an uncooled camera
    MIN_EXCESS = 0.5     # degrees; floor of |T - ambient| in the decay rate
    DECAY_REG  = 0.001   # regulariser of the decay rate, relative to a flat signal at the floor
    MAX_RATE   = 10.0    # 1/s
    RATE_KNEE  = 0.01    # 1/s

    def forward(self, thermal_seq: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        # Small differences of large temperatures: half precision is not enough,
        # so leave autocast.
        with torch.autocast(device_type=thermal_seq.device.type, enabled=False):
            return self._features(thermal_seq.float(), times.float())

    def _features(self, seq: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        B, T, H, W = seq.shape
        mean = seq.mean(dim=1)                                      # [B, H, W]

        flat  = seq.reshape(B, -1)
        scale = 0.5 * (_percentile(flat, 0.99) - _percentile(flat, 0.01))
        scale = scale.clamp(min=self.MIN_SCALE).view(B, 1, 1)

        median   = _percentile(mean.reshape(B, -1), 0.5).view(B, 1, 1)
        contrast = (mean - median) / scale

        padded = F.pad(mean.unsqueeze(1), (1, 1, 1, 1), mode='replicate').squeeze(1)
        lap = (padded[:, :-2, 1:-1] + padded[:, 2:, 1:-1]
               + padded[:, 1:-1, :-2] + padded[:, 1:-1, 2:] - 4.0 * mean) / scale

        slope = curv = decay = torch.zeros_like(mean)
        if T > 1:
            half = 0.5 * (times[:, -1:] - times[:, :1])             # [B, 1] seconds
            tau  = (times - times[:, :1]) / half - 1.0              # [-1, 1]
            tc   = tau - tau.mean(dim=1, keepdim=True)
            dev  = seq - mean.unsqueeze(1)

            def fit(basis):   # least-squares coefficient on a zero-mean basis [B, T]
                w = basis / (basis ** 2).sum(dim=1, keepdim=True)
                return (w[:, :, None, None] * dev).sum(dim=1)

            half_change = fit(tc)                                   # degrees per half clip
            slope = half_change / scale
            if T > 2:
                # tau² with its mean and its projection on tc removed; the
                # coefficient on this is that of the full parabola fit.
                q = tau ** 2
                q = q - q.mean(dim=1, keepdim=True)
                q = q - tc * (q * tc).sum(dim=1, keepdim=True) / (tc ** 2).sum(dim=1, keepdim=True)
                curv = fit(q) / scale

            ambient = _percentile(seq[:, -1].reshape(B, -1), 0.10).view(B, 1, 1)
            rate    = self._decay_rate(seq - ambient.unsqueeze(1), times)
            rate    = rate.clamp(-self.MAX_RATE, self.MAX_RATE)
            decay   = torch.asinh(rate / self.RATE_KNEE) \
                / math.asinh(self.MAX_RATE / self.RATE_KNEE)

        return torch.stack([torch.asinh(contrast), torch.asinh(slope), torch.asinh(curv),
                            decay, torch.asinh(lap)], dim=1)

    def _decay_rate(self, excess: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        """Rate [B, H, W] in 1/s at which excess [B, T, H, W] decays (class docstring).
        Needs at least two frames."""
        floor = self.MIN_EXCESS
        size  = excess.abs() / floor                                # 1 = at the floor
        y     = torch.log(size.clamp(min=1.0))

        # How far the neighbouring frames are above the floor, 0 to 1
        above  = (size - 1.0).clamp(0.0, 1.0)
        ends   = torch.zeros_like(above[:, :1])
        beside = torch.maximum(torch.cat([ends, above[:, :-1]], dim=1),
                               torch.cat([above[:, 1:], ends], dim=1))
        w = torch.maximum(size ** 2, beside)                        # units of floor²

        t   = (times - times.mean(dim=1, keepdim=True))[:, :, None, None]
        reg = self.DECAY_REG * (t ** 2).sum(dim=1)
        # The bound only avoids 0/0 where every excess is zero; y is zero there too
        total = w.sum(dim=1, keepdim=True).clamp(min=1e-12)
        dt = t - (w * t).sum(dim=1, keepdim=True) / total
        dy = y - (w * y).sum(dim=1, keepdim=True) / total
        return -(w * dt * dy).sum(dim=1) / ((w * dt ** 2).sum(dim=1) + reg)


# ---------------------------------------------------------------------------
# PhysicsEncoder
# ---------------------------------------------------------------------------

THERMAL_ENCODERS = ('per_frame', 'factored3d', 'features')


class PhysicsEncoder(nn.Module):
    """
    Physics-based encoder that converts short RGB+LWIR sequences into
    per-pixel thermophysical maps f_phy(x, y, alpha, k).

    Architecture:
        1. Thermal branch on the LWIR sequence [B, T, H, W], one of
           (thermal_encoder):
             per_frame   (default) every frame goes through the same 2D
                         convolutions, then the frames are averaged. The output
                         does not depend on the order of the frames or on their
                         times: only on the set of frames.
             factored3d  (2+1)D convolutions that mix neighbouring frames, then
                         the average. Sensitive to frame order; frame times are
                         not used.
             features    ThermographicFeatures (mean, slope, curvature, decay
                         rate, Laplacian) computed with the frame times, then
                         the 2D convolutions once. Sensitive to order and times.
                         Provides no per-frame features, so it cannot be used
                         with temporal PCAF.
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

    num_temporal_frames is accepted for compatibility and not used: every mode
    takes sequences of any length. use_factored_conv3d=True is an older alias for
    thermal_encoder='factored3d'. thermal_dt is the frame interval in seconds
    assumed by the features mode when forward() is not given times.
    legacy_head_init=True starts the output layers of the two heads as earlier
    versions did (see _init_weights); it only matters for a model that is trained
    from its random initialisation.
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
        use_factored_conv3d: bool = False,  # alias for thermal_encoder='factored3d'
        ablate_alpha: bool = False,      # Ablation: replace learned alpha_map with constant alpha_min
        ablate_k: bool = False,          # Ablation: replace learned k_map with constant k_min
        thermal_encoder: str = 'per_frame',  # 'per_frame' | 'factored3d' | 'features'
        thermal_dt: float = 0.1,         # frame interval (s) when no times are given
        legacy_head_init: bool = False,  # initialise the alpha and k output layers as earlier versions did
    ):
        super().__init__()

        if thermal_encoder not in THERMAL_ENCODERS:
            raise ValueError(f'thermal_encoder must be one of {THERMAL_ENCODERS}, '
                             f'got {thermal_encoder!r}')
        if use_factored_conv3d:
            if thermal_encoder == 'features':
                raise ValueError("use_factored_conv3d=True means thermal_encoder='factored3d' "
                                 "and contradicts thermal_encoder='features'")
            thermal_encoder = 'factored3d'
        self.thermal_encoder = thermal_encoder
        self.thermal_dt = thermal_dt

        self.alpha_min = alpha_min
        self.k_min = k_min
        self.out_dim = out_dim
        self.ablate_alpha = ablate_alpha
        self.ablate_k = ablate_k

        # ------------------------------------------------------------------
        # Thermal trunk
        # Input:  [B, 1, T, H, W], or [B, 5, 1, H, W] in features mode
        # Output: [B, hidden_dim*2, T, H, W]  (T is preserved)
        # ------------------------------------------------------------------
        _Conv3d = Conv3dBlockFactored if thermal_encoder == 'factored3d' else Conv3dBlock
        if thermal_encoder == 'features':
            if thermal_in_channels != 1:
                raise ValueError("thermal_encoder='features' needs single-channel thermal frames")
            self.thermal_features = ThermographicFeatures()
            thermal_in_channels = ThermographicFeatures.NUM_CHANNELS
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
        # The features mode has no per-frame features to project.
        # ------------------------------------------------------------------
        self.temporal_proj = (
            None if thermal_encoder == 'features'
            else _TemporalProjPerFrame(hidden_dim * 2, out_dim)
        )

        self._init_weights(legacy_head_init)

    def _init_weights(self, legacy_head_init: bool = False):
        """
        Kaiming initialisation of every convolution; BatchNorm starts as the identity.

        The 1x1 output layers of the alpha and k heads are scaled by their number of
        inputs (fan_in), every other convolution by its number of outputs (fan_out).
        With fan_out a layer with one output channel gets the standard deviation
        sqrt(2) whatever its width: 8 times the fan_in value at hidden_dim 64. The raw
        maps then start tens of units wide, the physics loss starts tens of times
        higher, the first optimiser steps can throw the raw values of k inside objects
        far below zero, and the softplus passes on almost no gradient that could bring
        them back: k then often stays at k_min there, and alpha takes over its part of
        the cooling. With fan_in the raw maps start about one unit wide around zero.

        legacy_head_init=True uses fan_out for the two output layers too, as earlier
        versions did. Both rules draw the same random numbers: the two output layers
        differ by the constant factor sqrt(hidden_dim) and every other weight is the same.
        """
        heads = () if legacy_head_init else (self.alpha_head[-1], self.k_head[-1])
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv3d)):
                mode = 'fan_in' if any(m is head for head in heads) else 'fan_out'
                nn.init.kaiming_normal_(m.weight, mode=mode, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, thermal_seq: torch.Tensor, rgb: torch.Tensor,
                times: torch.Tensor = None):
        """Standard forward (3-tuple return, backward-compatible).

        Args:
            thermal_seq: [B, T, H, W]
            rgb:         [B, 3, H, W]
            times:       [B, T] or [T] frame times in seconds. Used by the
                         features mode only (None: frames thermal_dt apart).

        Returns:
            alpha_map:   [B, 1, H, W]
            k_map:       [B, 1, H, W]
            f_phy:       [B, out_dim, H, W]
        """
        alpha_map, k_map, f_phy, _ = self._encode(thermal_seq, rgb, times)
        return alpha_map, k_map, f_phy

    def forward_temporal(self, thermal_seq: torch.Tensor, rgb: torch.Tensor,
                         times: torch.Tensor = None):
        """Extended forward that also returns per-frame temporal physics features.

        Returns the same 3 tensors as ``forward`` plus a 4th:

        Returns:
            alpha_map:      [B, 1, H, W]
            k_map:          [B, 1, H, W]
            f_phy:          [B, out_dim, H, W]   — temporally pooled (standard)
            f_phy_temporal: [B, out_dim, T', H, W] — per-frame physics features
                            T' == T since the Conv3dBlocks use temporal padding
                            that preserves the temporal dimension length.
                            Used by TemporalPCAF to reason over the frames
                            rather than a single aggregated map.

        Raises RuntimeError in features mode, which has no per-frame features.
        """
        if self.thermal_encoder == 'features':
            raise RuntimeError(
                "forward_temporal needs per-frame features, but thermal_encoder='features' "
                "reduces the sequence to one feature stack. Use thermal_encoder='per_frame' or "
                "'factored3d' with temporal PCAF."
            )
        return self._encode(thermal_seq, rgb, times)

    def _encode(self, thermal_seq: torch.Tensor, rgb: torch.Tensor, times: torch.Tensor):
        """Shared body of forward and forward_temporal. f_phy_temporal is None in
        features mode."""
        B, T = thermal_seq.shape[:2]

        # ---- Thermal branch — keep full temporal tensor ---------------
        if self.thermal_encoder == 'features':
            if times is None:
                times = torch.arange(T, device=thermal_seq.device,
                                     dtype=torch.float32) * self.thermal_dt
            checked = prepare_times(times, B, T, thermal_seq.float())
            # While the model is traced for an export, prepare_times checks the example but
            # returns it as a constant of the graph. Times that are an input stay [B, T] as given.
            if not (torch.jit.is_tracing() and times.dim() == 2):
                times = checked
            thermal_5d = self.thermal_features(thermal_seq, times).unsqueeze(2)  # [B, 5, 1, H, W]
        else:
            thermal_5d = thermal_seq.unsqueeze(1)                   # [B, 1, T, H, W]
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

        if self.temporal_proj is None:
            return alpha_map, k_map, f_phy, None

        # ---- Per-frame temporal physics features ----------------------
        # Project each temporal frame independently (1×1×1 conv — no mixing).
        # Resulting f_phy_temporal[b, :, t, h, w] encodes the thermophysical
        # signature at spatial location (h, w) at time step t.
        f_phy_temporal = self.temporal_proj(feat_3d_full)           # [B, out_dim, T', H, W]

        # Align spatial resolution to rgb if 3D convs changed it
        _, C_t, T_t, Ht, Wt = f_phy_temporal.shape
        if (Ht, Wt) != (rgb.shape[-2], rgb.shape[-1]):
            f_phy_temporal = F.interpolate(
                f_phy_temporal.reshape(B * T_t, C_t, Ht, Wt),
                size=rgb.shape[-2:], mode='bilinear', align_corners=False,
            ).reshape(B, C_t, T_t, rgb.shape[-2], rgb.shape[-1])

        return alpha_map, k_map, f_phy, f_phy_temporal
