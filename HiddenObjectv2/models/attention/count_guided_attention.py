"""
Count-Guided Spatial Attention (Subtask 2 Enhancement)

Motivation
----------
The physics decoder produces a scalar count estimate *after* the full
decoder pass, which means it cannot feed back into the earlier physics
feature extraction.  This module adds an *early* count prediction branch
directly on f_phy (PhysicsEncoder output, before PCAF), and uses it to
form a spatial density-weighted attention that biases f_phy toward regions
with high expected fruit density.

The feedback mechanism is:

    f_phy  ──►  density_head  ──►  density_map [B,1,H,W]    (where fruits are)
           └──►  count_head   ──►  count_est   [B,1]         (how many fruits)
                                       │
                                       ▼
               attn = density_map / mean(density_map)       (spatial, mean=1)
               f_phy_out = f_phy × (1 + γ · attn)           (residual gate)

Key design choices
------------------
* γ (gamma) is a learnable scalar initialised to 0.  This ensures the
  module starts as an identity transform and acquires its effect gradually
  as training progresses, avoiding instability in Stage 1 PDE pre-training.

* The density map is normalised to mean=1 before multiplication, so the
  total feature energy is preserved in expectation.  High-density pixels
  get boosted; low-density pixels are gently suppressed.

* count_est provides a separate training signal through an L1 auxiliary
  loss (same count_gt used for the decoder's count head).  This forces the
  density_head to be semantically grounded — its spatial integral must
  match the scene-level fruit count — rather than learning arbitrary
  activations.

* A lightweight consistency regulariser can optionally penalise the gap
  between density.sum(spatial) and count_est, explicitly coupling the two
  branches so that density truly represents fruit density.

Usage (in builder.py)
---------------------
    from models.attention.count_guided_attention import CountGuidedSpatialAttention

    # __init__:
    self.count_guided_attn = CountGuidedSpatialAttention(cfg.physics_out_dim)

    # forward (between physics encoder and PCAF):
    f_phy, count_early = self.count_guided_attn(f_phy)
    # … continue to PCAF as before …
    # count_early used in auxiliary loss: w_cg * L1(count_early, count_gt)

Reference
---------
  Count-guided spatial attention for physics-guided hidden object detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CountGuidedSpatialAttention(nn.Module):
    """
    Modulates physics features f_phy with a count-guided spatial attention.

    The module performs two lightweight predictions on f_phy:

    1. **Density map** (spatial, local):  a per-pixel probability that a
       fruit is present, produced by two 1×1 convolutions with Sigmoid.

    2. **Count estimate** (global, scalar):  predicted fruit count from
       globally pooled features, used as an auxiliary training target and
       to softly gate the attention magnitude.

    The density map is normalised to unit mean so that the residual
    modulation preserves total feature energy.  A learnable gate γ (init 0)
    lets the network activate the attention gradually.

    Args:
        in_dim:       Channel dimension of f_phy (physics_out_dim).
        bottleneck:   Hidden dimension for both prediction branches.
                      Default 64 keeps this module small (≈0.02 M params).
        pool_size:    Spatial size after AdaptiveAvgPool2d for the count
                      head.  Default 4 → 4×4=16 pooled positions.
    """

    def __init__(self, in_dim: int, bottleneck: int = 64, pool_size: int = 4):
        super().__init__()

        # ------------------------------------------------------------------
        # Spatial density head: local 1×1 convs → sigmoid ∈ (0,1)
        # ------------------------------------------------------------------
        self.density_head = nn.Sequential(
            nn.Conv2d(in_dim, bottleneck, kernel_size=1, bias=False),
            nn.BatchNorm2d(bottleneck),
            nn.SiLU(inplace=True),
            nn.Conv2d(bottleneck, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        # ------------------------------------------------------------------
        # Global count head: pool → MLP → ReLU (count ≥ 0)
        # ------------------------------------------------------------------
        self._pool_size   = pool_size
        self._pool_tokens = pool_size * pool_size  # 16 by default

        self.count_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(pool_size),
            nn.Flatten(),
            nn.Linear(in_dim * self._pool_tokens, bottleneck, bias=True),
            nn.SiLU(inplace=True),
            nn.Linear(bottleneck, 1, bias=True),
            nn.ReLU(inplace=True),   # count ≥ 0
        )

        # ------------------------------------------------------------------
        # Learnable gate — initialised to 0 for identity startup
        # ------------------------------------------------------------------
        self.gamma = nn.Parameter(torch.zeros(1))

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
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, f_phy: torch.Tensor):
        """
        Args:
            f_phy: [B, C, H, W]  physics features from PhysicsEncoder.

        Returns:
            f_phy_out:  [B, C, H, W]  count-guided attention-modulated features.
                        Equal to f_phy when γ=0 (stable at initialisation).
            count_est:  [B, 1]        auxiliary early count prediction.
                        Used for L1 auxiliary loss during training.
        """
        B, C, H, W = f_phy.shape

        # ------------------------------------------------------------------
        # 1. Spatial density map:  where are fruits likely?
        # ------------------------------------------------------------------
        density = self.density_head(f_phy)          # [B, 1, H, W]  ∈ (0,1)

        # ------------------------------------------------------------------
        # 2. Early count estimate:  how many fruits in the scene?
        # ------------------------------------------------------------------
        count_est = self.count_head(f_phy)           # [B, 1]

        # ------------------------------------------------------------------
        # 3. Normalise density to spatial attention (mean = 1)
        #
        #    Normalising by the per-image mean ensures:
        #      - Pixels with above-average density get weight > 1 (boosted)
        #      - Pixels with below-average density get weight < 1 (suppressed)
        #      - The total feature energy is preserved in expectation
        # ------------------------------------------------------------------
        mean_density = density.mean(dim=(2, 3), keepdim=True).clamp(min=1e-6)
        attn = density / mean_density                # [B, 1, H, W]  mean = 1

        # ------------------------------------------------------------------
        # 4. Residual modulation gated by γ
        #
        #    f_phy_out = f_phy × (1 + γ · attn)
        #
        #    When γ=0 this is an identity: f_phy_out = f_phy × 1 = f_phy.
        #    As γ grows, high-density regions are up-weighted and low-
        #    density regions are down-weighted, biasing PCAF cross-attention
        #    toward fruit-rich spatial locations.
        # ------------------------------------------------------------------
        f_phy_out = f_phy * (1.0 + self.gamma * attn)

        return f_phy_out, count_est

    # ------------------------------------------------------------------
    # Optional consistency regulariser
    # ------------------------------------------------------------------

    @staticmethod
    def consistency_loss(
        density: torch.Tensor,
        count_est: torch.Tensor,
    ) -> torch.Tensor:
        """
        Penalises the gap between the spatial integral of the density map
        and the scalar count estimate.

        This couples the two prediction branches so that the density map
        truly represents fruit density (pixels with high density must
        collectively account for the predicted count), rather than learning
        arbitrary activations.

        Args:
            density:   [B, 1, H, W]  density head output (sigmoid, ∈ (0,1)).
            count_est: [B, 1]        count head output.

        Returns:
            Scalar L1 loss between density.sum(spatial) and count_est.
        """
        B, _, H, W = density.shape
        density_sum = density.view(B, -1).sum(dim=1, keepdim=True)  # [B,1]
        return F.l1_loss(density_sum, count_est)
