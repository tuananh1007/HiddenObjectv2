"""
PhysicsDecoder: Decoder Head
    f_fused, f_phy → Detections (segmentation masks, counts)

Design principles:
  1. FPN-style top-down decoder: multi-scale feature pyramid.
  2. At each scale, physics features are injected via FiLM conditioning
     (Feature-wise Linear Modulation) using alpha/k maps from the PhysicsEncoder.
  3. Final segmentation head outputs per-pixel class probabilities.
  4. Auxiliary count head estimates total hidden object count.
  5. Optional alpha/k visualization heads for interpretability / debugging.

Reference:
  Figure 8: Physics-guided HiddenObjects Architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class FiLMBlock(nn.Module):
    """
    Feature-wise Linear Modulation conditioned on physics parameters.

    Applies element-wise affine transform to features:
        out = scale(f_phy) * feat + shift(f_phy)

    This allows the decoder at each scale to ask:
      "Given the local thermal diffusivity and cooling dynamics,
       how should I weight these visual features?"

    Reference: Perez et al. (2018), "FiLM: Visual Reasoning with a
               General Conditioning Layer"
    """

    def __init__(self, feat_dim: int, phy_dim: int):
        super().__init__()
        # Physics → modulation parameters
        self.scale_head = nn.Sequential(
            nn.Conv2d(phy_dim, feat_dim, kernel_size=1),
            nn.Sigmoid(),   # scale ∈ (0, 1), suppresses irrelevant features
        )
        self.shift_head = nn.Sequential(
            nn.Conv2d(phy_dim, feat_dim, kernel_size=1),
        )
        self.norm = nn.GroupNorm(1, feat_dim)

    def forward(self, feat: torch.Tensor, f_phy: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat:  [B, feat_dim, H, W]
            f_phy: [B, phy_dim, H', W']  (will be spatially aligned)
        Returns:
            out:   [B, feat_dim, H, W]
        """
        if f_phy.shape[-2:] != feat.shape[-2:]:
            f_phy = F.interpolate(
                f_phy, size=feat.shape[-2:], mode='bilinear', align_corners=False
            )
        scale = self.scale_head(f_phy)
        shift = self.shift_head(f_phy)
        return self.norm(feat * scale + shift)


class PhysicsConditionedDecBlock(nn.Module):
    """
    One decoder stage: upsample + lateral connection + physics conditioning.

    Physics conditioning reinforces the decoder's detection confidence
    in regions with material properties consistent with the target object
    (e.g., high thermal retention → likely hidden fruit).
    """

    def __init__(self, in_dim: int, lateral_dim: int, phy_dim: int, out_dim: int):
        super().__init__()

        # Feature processing after lateral + upsampled fusion
        self.conv = nn.Sequential(
            nn.Conv2d(in_dim + lateral_dim, out_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_dim),
            nn.SiLU(inplace=True),
        )

        # Physics FiLM conditioning
        self.film = FiLMBlock(feat_dim=out_dim, phy_dim=phy_dim)

    def forward(
        self,
        x: torch.Tensor,
        lateral: torch.Tensor,
        f_phy: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x:       [B, in_dim, H, W]       upsampled features from coarser scale
            lateral: [B, lateral_dim, H, W]  skip connection from encoder
            f_phy:   [B, phy_dim, H', W']    physics feature map (PhysicsEncoder)
        Returns:
            out:     [B, out_dim, H, W]
        """
        # Upsample x to match lateral resolution
        if x.shape[-2:] != lateral.shape[-2:]:
            x = F.interpolate(x, size=lateral.shape[-2:], mode='bilinear', align_corners=False)

        # Fuse with skip connection
        fused = torch.cat([x, lateral], dim=1)  # [B, in_dim + lateral_dim, H, W]
        feat  = self.conv(fused)                 # [B, out_dim, H, W]

        # Physics conditioning via FiLM
        feat  = self.film(feat, f_phy)

        return feat


# ---------------------------------------------------------------------------
# PhysicsDecoder
# ---------------------------------------------------------------------------

class PhysicsDecoder(nn.Module):
    """
    Physics-conditioned FPN decoder head.

    Accepts multi-scale fused features from MultiScalePCAF (or the HiddenObjectv1
    MambaDecoder backbone), plus f_phy from the PhysicsEncoder, and produces:
        1. Segmentation map:  [B, num_classes, H, W]
        2. Count estimate:    [B, 1]  scalar count of hidden objects
        3. Alpha/k maps:      [B, 1, H, W] each (for interpretability)

    Pipeline:
        [coarse fused feats, ..., fine fused feats]  ←  from PCAF
                ↓  top-down FPN with physics FiLM at each scale
        [B, decoder_dim, H/4, W/4]
                ↓  4× upsample
        [B, decoder_dim, H, W]
                ↓  seg_head
        [B, num_classes, H, W]

    Args:
        in_channels_list: Channel dims of multi-scale PCAF outputs (coarse→fine).
        phy_dim:          Physics feature dimension (f_phy channels).
        num_classes:      Number of segmentation classes.
        decoder_dim:      Internal decoder feature dimension.
        img_size:         Full-resolution (H, W) of input images.
    """

    def __init__(
        self,
        in_channels_list: list,   # e.g., [768, 384, 192, 96] for v1_small
        phy_dim: int,
        num_classes: int,
        decoder_dim: int = 256,
        img_size: tuple = (480, 640),
    ):
        super().__init__()

        self.num_scales = len(in_channels_list)
        self.img_size   = img_size

        # Lateral 1×1 convolutions to normalize channel dims
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(c, decoder_dim, kernel_size=1)
            for c in in_channels_list
        ])

        # Physics-conditioned decoder blocks (top-down, coarse→fine)
        # Block i fuses scale i with scale i-1 (one finer)
        self.dec_blocks = nn.ModuleList([
            PhysicsConditionedDecBlock(
                in_dim=decoder_dim,
                lateral_dim=decoder_dim,
                phy_dim=phy_dim,
                out_dim=decoder_dim,
            )
            for _ in range(self.num_scales - 1)
        ])

        # FiLM block for the coarsest scale initialization
        self.coarse_film = FiLMBlock(feat_dim=decoder_dim, phy_dim=phy_dim)

        # ------------------------------------------------------------------
        # Segmentation head
        # Predicts dense per-pixel class probabilities.
        # Outputs at 1/4 stride, then upsampled to full resolution.
        # ------------------------------------------------------------------
        self.seg_head = nn.Sequential(
            nn.Conv2d(decoder_dim, decoder_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(decoder_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(decoder_dim, decoder_dim // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(decoder_dim // 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(decoder_dim // 2, num_classes, kernel_size=1),
        )

        # ------------------------------------------------------------------
        # Count head (auxiliary)
        # Estimates the number of hidden objects in the scene.
        # ------------------------------------------------------------------
        self.count_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(8),
            nn.Flatten(),
            nn.Linear(decoder_dim * 64, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
            nn.ReLU(inplace=True),  # count ≥ 0
        )

        # ------------------------------------------------------------------
        # Interpretability heads: reconstruct alpha/k from decoder features.
        # These are optional but support the "interpretable fingerprints"
        # objective of producing interpretable physics fingerprints.
        # ------------------------------------------------------------------
        self.alpha_interp_head = nn.Conv2d(decoder_dim, 1, kernel_size=1)
        self.k_interp_head     = nn.Conv2d(decoder_dim, 1, kernel_size=1)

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

    def forward(
        self,
        fused_feats: list,
        f_phy: torch.Tensor,
    ):
        """
        Args:
            fused_feats: List of [B, C_i, H_i, W_i] from PCAF, ordered
                         coarse → fine (index 0 = smallest spatial resolution).
            f_phy:       [B, phy_dim, H0, W0] physics feature map from the PhysicsEncoder
                         at the finest resolution.

        Returns:
            seg_out:     [B, num_classes, H, W]  segmentation logits.
            count_out:   [B, 1]                  estimated object count.
            alpha_vis:   [B, 1, H, W]            alpha interpretation map.
            k_vis:       [B, 1, H, W]            k interpretation map.
        """
        # Apply lateral projections to normalize channel dims
        laterals = [
            self.lateral_convs[i](fused_feats[i])
            for i in range(self.num_scales)
        ]
        # laterals[0] = coarsest, laterals[-1] = finest

        # Initialize top-down pathway from coarsest scale
        x = self.coarse_film(laterals[0], f_phy)  # [B, decoder_dim, H0, W0]

        # Top-down fusion: coarse→fine with physics conditioning
        for i in range(1, self.num_scales):
            x = self.dec_blocks[i - 1](x, laterals[i], f_phy)
        # x is now at finest scale [B, decoder_dim, H/4, W/4] approx.

        # Upsample to full image resolution for segmentation
        x_full = F.interpolate(x, size=self.img_size, mode='bilinear', align_corners=False)

        # Segmentation output
        seg_out = self.seg_head(x_full)                # [B, num_classes, H, W]

        # Count output (use detached features to avoid gradient conflict)
        count_out = self.count_head(x_full.detach())   # [B, 1]

        # Interpretability: alpha and k estimates from decoder features
        # (These provide visual "thermal fingerprints")
        alpha_vis = F.softplus(self.alpha_interp_head(x_full))  # [B, 1, H, W]
        k_vis     = F.softplus(self.k_interp_head(x_full))      # [B, 1, H, W]

        return seg_out, count_out, alpha_vis, k_vis
