"""
Physics-based Cross-Attention Fusion (PCAF)
    f_mask, f_phy → f_fused

Key idea (Figure 9):
    - f_phy (physics features from the PhysicsEncoder) serves as QUERIES.
      Physics knows WHERE heat is retained → where hidden objects are.
    - f_mask (RGB-derived coarse mask features from an off-the-shelf
      detector like Faster R-CNN / YOLO) serves as KEYS and VALUES.
      Vision provides spatial context and filters irrelevant background.

  Two-stage attention:
    1. Physics-Guided Cross-Attention (PGCA):
         Q ← f_phy,  K,V ← f_mask
         Physics emphasizes heat-retaining regions while vision provides
         appearance-grounded spatial context.
    2. Spatial-Guided Cross-Attention (SGCA):
         Enforces neighborhood coherence via local depthwise context,
         preventing physically inconsistent, isolated detections.

  Output f_fused jointly encodes thermal decay dynamics AND visual cues,
  and feeds into the PhysicsDecoder.

  Central advantage over static RGB-thermal fusion:
    Existing fusion methods ignore how heat *diffuses through occluding
    material*.  PCAF embeds these physical priors directly into the
    attention mechanism, enabling reliable detection of fruits that
    remain invisible to conventional RGB pipelines.

Reference:
  Figure 9: Physics-based cross-attention fusion module
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# PyTorch version compatibility: scaled_dot_product_attention
#   - PyTorch ≥ 2.0: F.scaled_dot_product_attention  (public API)
#   - PyTorch 1.13.x: F._scaled_dot_product_attention (private, returns tuple)
#   - PyTorch < 1.13: manual fallback (matmul softmax)
# ---------------------------------------------------------------------------
if hasattr(F, 'scaled_dot_product_attention'):
    # PyTorch >= 2.0: uses FlashAttention or memory-efficient kernels natively
    _sdpa = F.scaled_dot_product_attention
else:
    # PyTorch 1.13 / fallback: manual fp16-safe implementation.
    # F._scaled_dot_product_attention (PyTorch 1.13) internally allocates the full
    # [B, H, L, L] attention matrix in fp32 even with fp16 Q/K/V — at L=12741 this
    # is 2.47 GiB which causes CUDA OOM on 8 GB GPUs.  Staying in fp16 halves this.
    def _sdpa(q, k, v, dropout_p=0.0):
        scale = q.size(-1) ** -0.5
        attn = torch.matmul(q * scale, k.transpose(-2, -1))  # stays in q.dtype
        attn = attn.softmax(dim=-1)
        if dropout_p > 0.0:
            attn = F.dropout(attn, p=dropout_p)
        return torch.matmul(attn, v)


# ---------------------------------------------------------------------------
# Sub-modules
# ---------------------------------------------------------------------------

class PhysicsGuidedCrossAttention(nn.Module):
    """
    Multi-head cross-attention where:
        Q ← physics features f_phy   (query: "where is heat retained?")
        K,V ← vision features f_mask (context: "what does the scene look like?")

    This directs visual attention to thermally significant regions —
    precisely the locations where hidden/occluded objects reside.
    """

    def __init__(
        self,
        physics_dim: int,
        vision_dim: int,
        attn_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        use_flash: bool = False,
    ):
        super().__init__()
        assert attn_dim % num_heads == 0, "attn_dim must be divisible by num_heads"

        self.num_heads = num_heads
        self.head_dim  = attn_dim // num_heads
        self.scale     = self.head_dim ** -0.5
        self.attn_dim  = attn_dim

        # Input layer-norms
        self.norm_q  = nn.LayerNorm(physics_dim)
        self.norm_kv = nn.LayerNorm(vision_dim)

        # Linear projections
        self.q_proj  = nn.Linear(physics_dim, attn_dim, bias=False)
        self.k_proj  = nn.Linear(vision_dim,  attn_dim, bias=False)
        self.v_proj  = nn.Linear(vision_dim,  attn_dim, bias=False)
        self.out_proj = nn.Linear(attn_dim,   attn_dim)

        self.dropout = nn.Dropout(dropout)

        # Learnable temperature for attention (per-head)
        self.log_temp = nn.Parameter(torch.zeros(num_heads))

    # Maximum tokens for Q/K/V attention.  At H/4 (93×137=12741) the fp32 softmax
    # workspace alone is ~2.47 GiB on an 8 GB GPU.  Pool down if N exceeds this.
    MAX_ATTN_TOKENS = 4096

    def forward(self, f_phy: torch.Tensor, f_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            f_phy:  [B, C_phy,  H, W]
            f_mask: [B, C_mask, H, W]

        Returns:
            out: [B, attn_dim, H, W]
        """
        B, _, H, W = f_phy.shape
        N = H * W

        # If the spatial grid is too large, pool before attention to keep the
        # N×N attention matrix (and its fp32 softmax workspace) within budget.
        if N > self.MAX_ATTN_TOKENS:
            import math
            s = math.ceil(math.sqrt(N / self.MAX_ATTN_TOKENS))
            f_phy_a  = F.avg_pool2d(f_phy,  kernel_size=s, stride=s)
            f_mask_a = F.avg_pool2d(f_mask, kernel_size=s, stride=s)
            _, _, Ha, Wa = f_phy_a.shape
            Na = Ha * Wa
        else:
            f_phy_a, f_mask_a, Ha, Wa, Na = f_phy, f_mask, H, W, N

        # Flatten spatial dims → [B, N, C]
        q_in = f_phy_a.permute(0, 2, 3, 1).reshape(B, Na, -1)
        k_in = f_mask_a.permute(0, 2, 3, 1).reshape(B, Na, -1)

        # Normalize
        q_in = self.norm_q(q_in)
        k_in = self.norm_kv(k_in)

        # Project to Q, K, V
        Q = self.q_proj(q_in)  # [B, N, attn_dim]
        K = self.k_proj(k_in)
        V = self.v_proj(k_in)

        # Reshape for multi-head: [B, heads, Na, head_dim]
        def split_heads(t):
            return t.reshape(B, Na, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        Q, K, V = split_heads(Q), split_heads(K), split_heads(V)

        # Per-head learnable temperature scaling applied to Q
        temp = self.log_temp.exp().view(1, self.num_heads, 1, 1)
        Q = Q * (temp * self.scale)

        # Memory-efficient attention (avoids materialising N×N matrix)
        dropout_p = self.dropout.p if self.training else 0.0
        out = _sdpa(Q, K, V, dropout_p=dropout_p)
        # out: [B, h, Na, head_dim]
        out = out.permute(0, 2, 1, 3).reshape(B, Na, self.attn_dim)
        out = self.out_proj(out)                           # [B, Na, attn_dim]

        # Reshape back to spatial: [B, attn_dim, Ha, Wa]
        out = out.reshape(B, Ha, Wa, self.attn_dim).permute(0, 3, 1, 2).contiguous()

        # Upsample back to original resolution if we pooled earlier
        if Na != N:
            out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)
        return out


class SpatialGuidedCrossAttention(nn.Module):
    """
    Spatial-guided attention block that enforces neighborhood coherence.

    Motivation: after the physics-guided cross-attention, detections should
    be spatially coherent — a hidden fruit occupies a connected region,
    not isolated pixels.  This module uses local depthwise convolutions to
    inject neighborhood context into the query/key computation.

    Implementation: efficient channel-wise gated attention with local context,
    followed by a residual connection to preserve the physics signal.
    """

    def __init__(self, dim: int, window_size: int = 7, num_groups: int = 8):
        super().__init__()
        self.dim = dim

        # Local spatial context: depthwise conv aggregates neighborhood
        self.local_ctx = nn.Conv2d(
            dim, dim,
            kernel_size=window_size,
            padding=window_size // 2,
            groups=dim,   # depthwise
        )

        # Gated fusion: produces a spatial modulation map
        self.gate = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1),
            nn.Sigmoid(),
        )

        # Channel mixing
        self.mix = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=num_groups),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim, dim, kernel_size=1),
        )

        self.norm = nn.GroupNorm(num_groups, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, H, W]
        Returns:
            out: [B, C, H, W]  — spatially coherent, residual-connected
        """
        # Disable CUDNN benchmark for large-workspace convolutions:
        # local_ctx (7×7 depthwise) and mix (grouped 3×3) at fine scales
        # (H/2=186×274) trigger CUDNN to request ~1.78 GiB workspace which
        # causes OOM due to CUDA virtual-address fragmentation.
        with torch.backends.cudnn.flags(benchmark=False):
            ctx  = self.local_ctx(x)             # local neighborhood context
            gate = self.gate(torch.cat([x, ctx], dim=1))
            out  = x * gate + ctx * (1 - gate)   # gated blend of global + local
            out  = self.mix(out)
        return self.norm(out + x)             # residual


class PhysicsGuidedFFN(nn.Module):
    """Point-wise feed-forward with physics feature injection (FiLM-style)."""

    def __init__(self, dim: int, phy_dim: int, expand: int = 2):
        super().__init__()
        self.fc1 = nn.Conv2d(dim, dim * expand, 1)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv2d(dim * expand, dim, 1)

        # FiLM: scale + shift from physics features
        self.scale = nn.Sequential(nn.Conv2d(phy_dim, dim, 1), nn.Sigmoid())
        self.shift = nn.Conv2d(phy_dim, dim, 1)

        self.norm = nn.GroupNorm(1, dim)

    def forward(self, x: torch.Tensor, f_phy: torch.Tensor) -> torch.Tensor:
        scale = self.scale(f_phy)
        shift = self.shift(f_phy)
        h = self.act(self.fc1(x))
        h = self.fc2(h)
        return self.norm(h * scale + shift + x)


# ---------------------------------------------------------------------------
# PCAF — Physics-based Cross-Attention Fusion
# ---------------------------------------------------------------------------

class PCAF(nn.Module):
    """
    Physics-based Cross-Attention Fusion (PCAF) module.

    Full pipeline:
        1. Align spatial resolutions of f_phy and f_mask.
        2. Physics-Guided Cross-Attention (PGCA):
               Q ← f_phy,  K,V ← f_mask
               Produces attention features weighted by thermal evidence.
        3. Residual add with projected f_phy (preserve physics signal).
        4. Spatial-Guided Cross-Attention (SGCA) for coherence.
        5. Physics-conditioned FFN (FiLM from f_phy).
        6. Output projection → f_fused [B, fused_dim, H, W].

    Args:
        physics_dim: Channel dimension of f_phy (from the PhysicsEncoder).
        vision_dim:  Channel dimension of f_mask (from vision backbone/detector).
        fused_dim:   Output dimension of f_fused.
        num_heads:   Number of attention heads in PGCA.
        dropout:     Attention dropout.
    """

    def __init__(
        self,
        physics_dim: int,
        vision_dim: int,
        fused_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.physics_dim = physics_dim
        self.vision_dim  = vision_dim
        self.fused_dim   = fused_dim

        # Ensure f_mask channels match vision_dim (adapter if needed)
        self.vision_adapt = (
            nn.Conv2d(vision_dim, vision_dim, 1)
            if vision_dim != vision_dim else nn.Identity()
        )

        # --- Stage 1: Physics-Guided Cross-Attention ---
        self.pgca = PhysicsGuidedCrossAttention(
            physics_dim=physics_dim,
            vision_dim=vision_dim,
            attn_dim=fused_dim,
            num_heads=num_heads,
            dropout=dropout,
        )

        # Residual projection: physics features → fused_dim
        self.phy_residual_proj = (
            nn.Conv2d(physics_dim, fused_dim, 1)
            if physics_dim != fused_dim else nn.Identity()
        )
        self.norm_after_pgca = nn.GroupNorm(1, fused_dim)

        # --- Stage 2: Spatial-Guided Cross-Attention ---
        self.sgca = SpatialGuidedCrossAttention(dim=fused_dim)

        # --- Stage 3: Physics-conditioned FFN ---
        self.ffn = PhysicsGuidedFFN(dim=fused_dim, phy_dim=physics_dim)

        # --- Output projection ---
        self.out_proj = nn.Sequential(
            nn.Conv2d(fused_dim, fused_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(fused_dim),
            nn.SiLU(inplace=True),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, f_phy: torch.Tensor, f_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            f_phy:  [B, physics_dim, H, W]
                    Physics features from the PhysicsEncoder (alpha/k-aware).
            f_mask: [B, vision_dim, H', W']
                    Coarse mask/vision features from an off-the-shelf RGB
                    detector (Faster R-CNN, YOLO) or the HiddenObjectv1 visual encoder.
                    Will be spatially aligned to f_phy's resolution.

        Returns:
            f_fused: [B, fused_dim, H, W]
                     Jointly encodes thermal decay dynamics and visual cues.
                     Used as input to the PhysicsDecoder.
        """
        # ---- Spatial alignment -----------------------------------------
        if f_mask.shape[-2:] != f_phy.shape[-2:]:
            f_mask = F.interpolate(
                f_mask, size=f_phy.shape[-2:], mode='bilinear', align_corners=False
            )

        # ---- Stage 1: Physics-Guided Cross-Attention -------------------
        # f_phy provides queries  → emphasizes heat-retaining regions
        # f_mask provides K,V    → supplies visual context
        pgca_out = self.pgca(f_phy, f_mask)               # [B, fused_dim, H, W]

        # Residual from physics features to preserve thermal signal
        phy_res  = self.phy_residual_proj(f_phy)
        x = self.norm_after_pgca(pgca_out + phy_res)      # [B, fused_dim, H, W]

        # ---- Stage 2: Spatial-Guided Cross-Attention -------------------
        # Enforces neighborhood coherence:
        # a hidden fruit occupies a connected region, not isolated pixels
        x = self.sgca(x)                                  # [B, fused_dim, H, W]

        # ---- Stage 3: Physics-conditioned FFN --------------------------
        # FiLM modulation from f_phy injects thermophysical cues at each
        # spatial location, linking the fused representation back to the
        # underlying heat transfer physics
        x = self.ffn(x, f_phy)                            # [B, fused_dim, H, W]

        # ---- Output projection -----------------------------------------
        f_fused = self.out_proj(x)                        # [B, fused_dim, H, W]

        return f_fused


# ---------------------------------------------------------------------------
# Temporal PCAF — decay trajectory reasoning
# ---------------------------------------------------------------------------

class TemporalPhysicsGuidedCrossAttention(nn.Module):
    """
    Extends PGCA to reason over full thermal decay trajectories.

    Standard PGCA receives a single mean-pooled f_phy [B, C, H, W] which
    discards when-in-time each spatial location was hottest or cooled fastest.
    This module instead accepts the full temporal sequence
    f_phy_temporal [B, C, T, H, W] and:

      1. Temporal self-attention (per spatial location, over T frames):
         Each pixel independently attends across its T physics vectors,
         learning which time steps carry the most discriminative signal.
         Fruit pixels (slow decay → high temperature persists) will learn to
         weight early frames; foliage pixels (fast decay) weight later frames.

      2. Learned temporal aggregation: a per-step scalar weight (softmax over T)
         produces a single trajectory-aware feature vector per spatial location.

      3. Standard PGCA cross-attention with visual features (same as PCAF).

    Memory: temporal self-attention operates on [B*N, T, C] tokens where T is
    small (typically 4–8).  Spatial N is pooled to ≤ MAX_SPATIAL_TOKENS before
    attention and upsampled after, matching the PGCA budget strategy.
    """

    MAX_SPATIAL_TOKENS = 2048  # pool if H*W exceeds this

    def __init__(
        self,
        physics_dim: int,
        vision_dim: int,
        attn_dim: int,
        num_temporal_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_temporal_heads = num_temporal_heads
        self.temporal_head_dim  = max(16, physics_dim // num_temporal_heads)
        _inner = num_temporal_heads * self.temporal_head_dim

        # Temporal self-attention
        self.temporal_norm = nn.LayerNorm(physics_dim)
        self.tq_proj       = nn.Linear(physics_dim, _inner, bias=False)
        self.tk_proj       = nn.Linear(physics_dim, _inner, bias=False)
        self.tv_proj       = nn.Linear(physics_dim, _inner, bias=False)
        self.t_out_proj    = nn.Linear(_inner, physics_dim)

        # Learned per-frame aggregation weight
        self.temp_agg = nn.Linear(physics_dim, 1)

        # Spatial cross-attention with visual features (reuses PGCA)
        self.pgca = PhysicsGuidedCrossAttention(
            physics_dim=physics_dim,
            vision_dim=vision_dim,
            attn_dim=attn_dim,
            num_heads=max(1, attn_dim // 64),
            dropout=dropout,
        )

    def forward(
        self, f_phy_temporal: torch.Tensor, f_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            f_phy_temporal: [B, C, T, H, W]
            f_mask:         [B, vision_dim, H, W]
        Returns:
            out: [B, attn_dim, H, W]
        """
        B, C, T, H, W = f_phy_temporal.shape
        N = H * W

        # -- Spatial pooling (if grid too large) --------------------------
        if N > self.MAX_SPATIAL_TOKENS:
            s = math.ceil(math.sqrt(N / self.MAX_SPATIAL_TOKENS))
            # Pool each frame: [B*T, C, H, W] → [B*T, C, Hp, Wp]
            f_flat  = f_phy_temporal.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
            f_pool  = F.avg_pool2d(f_flat, kernel_size=s, stride=s)
            _, _, Hp, Wp = f_pool.shape
            f_pool  = f_pool.reshape(B, T, C, Hp, Wp).permute(0, 2, 1, 3, 4)
        else:
            f_pool, Hp, Wp = f_phy_temporal, H, W
        Np = Hp * Wp

        # -- Temporal self-attention per spatial location -----------------
        # [B, C, T, Hp, Wp] → [B, Hp, Wp, T, C] → [B*Np, T, C]
        q_t = f_pool.permute(0, 3, 4, 2, 1).reshape(B * Np, T, C)
        q_n = self.temporal_norm(q_t)

        nh, hd = self.num_temporal_heads, self.temporal_head_dim
        tQ = self.tq_proj(q_n).reshape(B * Np, T, nh, hd).permute(0, 2, 1, 3)
        tK = self.tk_proj(q_n).reshape(B * Np, T, nh, hd).permute(0, 2, 1, 3)
        tV = self.tv_proj(q_n).reshape(B * Np, T, nh, hd).permute(0, 2, 1, 3)

        t_out = _sdpa(tQ, tK, tV, dropout_p=0.0)          # [B*Np, nh, T, hd]
        t_out = t_out.permute(0, 2, 1, 3).reshape(B * Np, T, -1)
        t_out = self.t_out_proj(t_out) + q_t              # [B*Np, T, C] + residual

        # -- Learned temporal aggregation ---------------------------------
        weights = F.softmax(self.temp_agg(t_out), dim=1)  # [B*Np, T, 1]
        f_agg   = (t_out * weights).sum(dim=1)             # [B*Np, C]
        f_agg   = f_agg.reshape(B, Hp, Wp, C).permute(0, 3, 1, 2).contiguous()

        # Upsample back to original resolution if pooled
        if Np != N:
            f_agg = F.interpolate(f_agg, size=(H, W), mode='bilinear', align_corners=False)

        # -- Cross-attention with visual features -------------------------
        return self.pgca(f_agg, f_mask)                   # [B, attn_dim, H, W]


class TemporalPCAF(PCAF):
    """
    Extends PCAF with a temporal decay trajectory attention stage (Stage 0).

    Architecture adds one new stage before the existing spatial PGCA:

        Stage 0 (NEW): TemporalPhysicsGuidedCrossAttention
            Input:  f_phy_temporal [B, C, T, H, W] + f_mask [B, V, H, W]
            Output: temporal_out [B, fused_dim, H, W]
            Learns per-pixel temporal weighting of the decay sequence.

        Stage 1: Spatial PGCA (existing) — f_phy × f_mask
        Blend:   Learned sigmoid gate merges Stage 0 and Stage 1 outputs.
        Stage 2: Spatial-Guided Cross-Attention (existing)
        Stage 3: Physics-conditioned FFN (existing)

    Backward-compatible: if f_phy_temporal=None, delegates to PCAF.forward().
    """

    def __init__(
        self,
        physics_dim: int,
        vision_dim: int,
        fused_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__(physics_dim, vision_dim, fused_dim, num_heads, dropout)

        # Temporal trajectory attention module
        self.temporal_pgca = TemporalPhysicsGuidedCrossAttention(
            physics_dim=physics_dim,
            vision_dim=vision_dim,
            attn_dim=fused_dim,
            num_temporal_heads=min(4, max(1, physics_dim // 16)),
            dropout=dropout,
        )

        # Sigmoid gate: blend temporal and spatial attention paths
        self.temporal_gate = nn.Sequential(
            nn.Conv2d(fused_dim * 2, fused_dim, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        f_phy: torch.Tensor,
        f_mask: torch.Tensor,
        f_phy_temporal: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            f_phy:          [B, physics_dim, H, W]
            f_mask:         [B, vision_dim, H', W']
            f_phy_temporal: [B, physics_dim, T, H, W]  (optional; None → PCAF)
        Returns:
            f_fused: [B, fused_dim, H, W]
        """
        if f_phy_temporal is None:
            return super().forward(f_phy, f_mask)

        # ---- Spatial alignment ------------------------------------------
        if f_mask.shape[-2:] != f_phy.shape[-2:]:
            f_mask = F.interpolate(
                f_mask, size=f_phy.shape[-2:], mode='bilinear', align_corners=False
            )

        # Align f_phy_temporal spatial dims to f_phy if they differ
        if f_phy_temporal.shape[-2:] != f_phy.shape[-2:]:
            B, C_t, T_t, Ht, Wt = f_phy_temporal.shape
            f_phy_temporal = F.interpolate(
                f_phy_temporal.reshape(B * T_t, C_t, Ht, Wt),
                size=f_phy.shape[-2:], mode='bilinear', align_corners=False,
            ).reshape(B, C_t, T_t, *f_phy.shape[-2:])

        # ---- Stage 0: Temporal trajectory attention ---------------------
        temporal_out = self.temporal_pgca(f_phy_temporal, f_mask)  # [B, fused_dim, H, W]

        # ---- Stage 1: Spatial PGCA (existing) ---------------------------
        pgca_out = self.pgca(f_phy, f_mask)                         # [B, fused_dim, H, W]
        phy_res  = self.phy_residual_proj(f_phy)                    # [B, fused_dim, H, W]

        # Blend temporal and spatial paths with a learned gate
        gate = self.temporal_gate(torch.cat([pgca_out, temporal_out], dim=1))
        x = self.norm_after_pgca(
            gate * pgca_out + (1.0 - gate) * temporal_out + phy_res
        )

        # ---- Stages 2 & 3: unchanged ------------------------------------
        x = self.sgca(x)
        x = self.ffn(x, f_phy)

        return self.out_proj(x)


# ---------------------------------------------------------------------------
# Multi-scale PCAF wrapper
# ---------------------------------------------------------------------------

class MultiScalePCAF(nn.Module):
    """
    Applies PCAF at each scale of the feature pyramid.

    The visual backbone (HiddenObjectv1 VMamba) produces multi-scale features
    [C1, C2, C3, C4] at increasing spatial strides.  This module applies
    one PCAF block per scale, then aggregates the results for the decoder.

    Args:
        physics_dim:       Dimension of f_phy (same at all scales; f_phy is
                           kept at the finest scale and interpolated).
        vision_dims:       List of channel dims from visual backbone stages.
        fused_dims:        List of output dims at each scale.
        num_heads:         Attention heads per scale.
    """

    def __init__(
        self,
        physics_dim: int,
        vision_dims: list,
        fused_dims: list,
        num_heads: int = 8,
    ):
        super().__init__()
        assert len(vision_dims) == len(fused_dims)
        self.pcaf_blocks = nn.ModuleList([
            PCAF(
                physics_dim=physics_dim,
                vision_dim=vd,
                fused_dim=fd,
                num_heads=min(num_heads, fd // 32),  # head_dim >= 32
            )
            for vd, fd in zip(vision_dims, fused_dims)
        ])

    def forward(
        self,
        f_phy: torch.Tensor,
        vision_feats: list,
    ) -> list:
        """
        Args:
            f_phy:        [B, physics_dim, H0, W0]  Finest-scale physics map.
            vision_feats: List of [B, C_i, H_i, W_i] from visual encoder scales.

        Returns:
            fused_feats:  List of [B, fused_dim_i, H_i, W_i].
        """
        fused = []
        for pcaf, vf in zip(self.pcaf_blocks, vision_feats):
            # Downsample f_phy to match this scale if necessary
            if f_phy.shape[-2:] != vf.shape[-2:]:
                f_phy_i = F.interpolate(
                    f_phy, size=vf.shape[-2:], mode='bilinear', align_corners=False
                )
            else:
                f_phy_i = f_phy
            fused.append(pcaf(f_phy_i, vf))
        return fused


# ---------------------------------------------------------------------------
# Multi-scale Temporal PCAF wrapper
# ---------------------------------------------------------------------------

class MultiScaleTemporalPCAF(nn.Module):
    """
    Applies TemporalPCAF at each scale of the feature pyramid.

    Identical to MultiScalePCAF except it uses TemporalPCAF blocks and accepts
    an optional f_phy_temporal argument for decay trajectory reasoning.

    Args:
        physics_dim:  Dimension of f_phy / per-frame features (all scales).
        vision_dims:  List of visual backbone channel dims (coarse→fine order).
        fused_dims:   List of output dims at each scale.
        num_heads:    Attention heads per scale.
    """

    def __init__(
        self,
        physics_dim: int,
        vision_dims: list,
        fused_dims: list,
        num_heads: int = 8,
    ):
        super().__init__()
        assert len(vision_dims) == len(fused_dims)
        self.pcaf_blocks = nn.ModuleList([
            TemporalPCAF(
                physics_dim=physics_dim,
                vision_dim=vd,
                fused_dim=fd,
                num_heads=min(num_heads, fd // 32),
            )
            for vd, fd in zip(vision_dims, fused_dims)
        ])

    def forward(
        self,
        f_phy: torch.Tensor,
        vision_feats: list,
        f_phy_temporal: torch.Tensor = None,
    ) -> list:
        """
        Args:
            f_phy:           [B, physics_dim, H0, W0]  finest-scale physics map.
            vision_feats:    List of [B, C_i, H_i, W_i] coarse→fine.
            f_phy_temporal:  [B, physics_dim, T, H0, W0]  optional temporal features.
                             Spatial alignment to each scale is handled inside
                             TemporalPCAF.forward().  Pass None to fall back to
                             standard spatial-only PCAF at every scale.

        Returns:
            fused_feats: List of [B, fused_dim_i, H_i, W_i].
        """
        fused = []
        for pcaf, vf in zip(self.pcaf_blocks, vision_feats):
            if f_phy.shape[-2:] != vf.shape[-2:]:
                f_phy_i = F.interpolate(
                    f_phy, size=vf.shape[-2:], mode='bilinear', align_corners=False
                )
            else:
                f_phy_i = f_phy
            # f_phy_temporal spatial alignment is done inside TemporalPCAF
            fused.append(pcaf(f_phy_i, vf, f_phy_temporal))
        return fused
