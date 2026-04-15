"""
PDE Residual Loss for Physics-Guided Encoder (PhysicsEncoder)

The encoder is trained to minimize the residual of the heat diffusion equation
(ignoring the radiation term):

    ∂T(x,y,t)/∂t = alpha(x,y) ∇²T(x,y,t) − k(x,y) (T(x,y,t) − T_amb)   [Eq. 2]

where:
    ∇²  is the discrete spatial Laplacian (5-point stencil)
    ∂/∂t is approximated with central finite differences (interior frames)

Training signal:
  This loss provides a self-supervised training signal on *unlabeled* thermal
  clips: no segmentation annotations are needed to train the physics encoder.
  The model learns to predict alpha/k by fitting the governing PDE.

Additional regularization:
  - Smoothness: alpha and k should vary smoothly (materials have coherent regions).
  - Range:      Soft penalty when alpha/k exceed physically plausible bounds.
  - Contrastive (optional): See cross-species transfer loss below.

Reference:
  PDE residual loss — Eq. (1) and Eq. (2) in the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PDEResidualLoss(nn.Module):
    """
    Computes the heat-equation PDE residual loss from a thermal sequence
    and predicted per-pixel thermophysical parameters.

    Physical model:
        ∂T/∂t = alpha * ∇²T − k * (T − T_amb)

    Numerically:
        ∂T/∂t  ≈ (T[t+1] − T[t-1]) / (2·dt)          central differences
        ∇²T    ≈ Σ_neighbor(T) − 4·T / dx²             5-point Laplacian

    The loss is the mean squared PDE residual over all interior time steps
    and all spatial locations:
        L_pde = E_{x,y,t} [ (∂T/∂t − alpha·∇²T + k·(T−T_amb))² ]

    Args:
        dt:                Time interval between frames (seconds).
        dx:                Spatial resolution (mm/pixel); used for Laplacian
                           normalization (can leave at 1.0 if unknown).
        smoothness_weight: Weight for spatial smoothness of alpha, k maps.
        range_weight:      Weight for physical-range regularization.
    """

    def __init__(
        self,
        dt: float = 0.1,
        dx: float = 1.0,
        smoothness_weight: float = 0.01,
        range_weight: float = 0.001,
    ):
        super().__init__()

        self.dt = dt
        self.dx = dx
        self.smoothness_weight = smoothness_weight
        self.range_weight = range_weight

        # 5-point discrete Laplacian kernel: ∇²T ≈ conv(T, K) / dx²
        lap = torch.tensor(
            [[0.,  1., 0.],
             [1., -4., 1.],
             [0.,  1., 0.]], dtype=torch.float32
        ).view(1, 1, 3, 3) / (dx ** 2)
        self.register_buffer('laplacian_kernel', lap)

        # Sobel kernels for gradient magnitude (smoothness regularizer)
        sx = torch.tensor(
            [[-1., 0., 1.],
             [-2., 0., 2.],
             [-1., 0., 1.]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        sy = torch.tensor(
            [[-1., -2., -1.],
             [ 0.,  0.,  0.],
             [ 1.,  2.,  1.]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sx)
        self.register_buffer('sobel_y', sy)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _laplacian(self, T_frame: torch.Tensor) -> torch.Tensor:
        """
        Compute discrete Laplacian ∇²T for a batch of single-channel frames.

        Args:
            T_frame: [B, 1, H, W]
        Returns:
            lap:     [B, 1, H, W]
        """
        return F.conv2d(T_frame, self.laplacian_kernel, padding=1)

    def _temporal_deriv(self, T_seq: torch.Tensor) -> torch.Tensor:
        """
        Central-difference temporal derivative ∂T/∂t for interior frames.

        Args:
            T_seq:  [B, T, H, W]
        Returns:
            dT_dt:  [B, T-2, H, W]  (interior frames only)
        """
        return (T_seq[:, 2:] - T_seq[:, :-2]) / (2.0 * self.dt)

    def _smoothness(self, param: torch.Tensor) -> torch.Tensor:
        """
        Spatial smoothness loss via gradient magnitude.

        Args:
            param: [B, 1, H, W]
        Returns:
            scalar loss
        """
        gx = F.conv2d(param, self.sobel_x, padding=1)
        gy = F.conv2d(param, self.sobel_y, padding=1)
        return (gx ** 2 + gy ** 2).mean()

    @staticmethod
    def _range_penalty(alpha: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """
        Soft penalty keeping parameters within physically plausible bounds.

        Physical ranges:
            alpha: 0.15–22 mm²/s  →  safe soft-clamp [0.01, 30]
            k:     0.01–0.5 W/(m·K) → safe soft-clamp [1e-4, 2]
        """
        # relu(lb - x) > 0 when below lower bound
        # relu(x - ub) > 0 when above upper bound
        alpha_pen = F.relu(0.01  - alpha) + F.relu(alpha - 30.0)
        k_pen     = F.relu(1e-4  - k)     + F.relu(k     -  2.0)
        return (alpha_pen + k_pen).mean()

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        T_seq: torch.Tensor,
        alpha: torch.Tensor,
        k: torch.Tensor,
        T_amb: torch.Tensor = None,
    ):
        """
        Compute total physics loss.

        Args:
            T_seq:  [B, T, H, W]    Raw temperature values in the thermal sequence.
                                    Frames are ordered chronologically after the
                                    heat pulse.
            alpha:  [B, 1, H, W]    Predicted per-pixel thermal diffusivity.
            k:      [B, 1, H, W]    Predicted per-pixel cooling coefficient.
            T_amb:  [B, 1, H, W] or None.
                    Ambient temperature.  If None, estimated as the mean
                    temperature of the last frame (coolest → closest to ambient).

        Returns:
            total_loss:  Scalar tensor for backpropagation.
            losses_dict: Dict of individual loss values (for logging).
        """
        B, T, H, W = T_seq.shape

        if T < 3:
            # Need at least 3 frames for central differences
            zero = T_seq.new_zeros(())
            return zero, {'pde': 0.0, 'smooth': 0.0, 'range': 0.0, 'total': 0.0}

        # Estimate ambient temperature if not provided
        if T_amb is None:
            # Use the last frame as best proxy for ambient (coolest after pulse)
            T_amb = T_seq[:, -1].mean(dim=[1, 2], keepdim=True).unsqueeze(1)  # [B,1,1,1]

        # ------------------------------------------------------------------
        # PDE residual loss
        # ------------------------------------------------------------------
        dT_dt     = self._temporal_deriv(T_seq)   # [B, T-2, H, W]
        T_intr    = T_seq[:, 1:-1]                # [B, T-2, H, W]  interior frames

        # Laplacian for each interior frame: reshape for batch conv
        T_flat    = T_intr.reshape(B * (T - 2), 1, H, W)
        lap_flat  = self._laplacian(T_flat)        # [B*(T-2), 1, H, W]
        lap       = lap_flat.reshape(B, T - 2, H, W)

        # Broadcast alpha and k across interior frames
        alpha_exp = alpha.squeeze(1).unsqueeze(1).expand_as(dT_dt)  # [B, T-2, H, W]
        k_exp     = k.squeeze(1).unsqueeze(1).expand_as(dT_dt)      # [B, T-2, H, W]

        # T_amb broadcast: [B,1,1,1] → [B, T-2, H, W]
        T_amb_exp = T_amb.expand(B, 1, 1, 1).expand(B, T - 2, H, W)

        # Residual: ∂T/∂t − alpha·∇²T + k·(T − T_amb) = 0
        residual  = dT_dt - alpha_exp * lap + k_exp * (T_intr - T_amb_exp)
        pde_loss  = (residual ** 2).mean()

        # ------------------------------------------------------------------
        # Smoothness regularization
        # ------------------------------------------------------------------
        smooth_loss = self._smoothness(alpha) + self._smoothness(k)

        # ------------------------------------------------------------------
        # Range regularization (physical plausibility)
        # ------------------------------------------------------------------
        range_loss = self._range_penalty(alpha, k)

        # ------------------------------------------------------------------
        # Total
        # ------------------------------------------------------------------
        total = (
            pde_loss
            + self.smoothness_weight * smooth_loss
            + self.range_weight      * range_loss
        )

        losses_dict = {
            'pde':    pde_loss.item(),
            'smooth': smooth_loss.item(),
            'range':  range_loss.item(),
            'total':  total.item(),
        }

        return total, losses_dict


class ContrastiveThermalLoss(nn.Module):
    """
    Cross-species transfer: Contrastive loss over physics-aware latents for
    cross-species transfer learning (SimCLR-style).

    Objects from the same species (or same thermal conductivity regime)
    should have similar latent trajectories; objects from different regimes
    should be pushed apart.

    Fruits across species obey the same thermophysical PDEs (Eq. 1), so
    the physics-guided latent space naturally supports this invariance.
    A model trained on strawberries can adapt to blueberries by freezing
    the encoder (which captures alpha/k dynamics) and only fine-tuning the
    task-specific heads.

    Reference:
        Cross-species transfer learning; SimCLR (Chen et al., 2020)
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """
        NT-Xent contrastive loss between two augmented views of the same scene.

        Args:
            z1: [B, D]  Physics-aware embeddings from view 1.
            z2: [B, D]  Physics-aware embeddings from view 2.
                (e.g., different temperature trajectories of the same scene)
        Returns:
            Scalar loss.
        """
        B = z1.shape[0]
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)

        # Concatenate: [2B, D]
        z   = torch.cat([z1, z2], dim=0)
        sim = torch.matmul(z, z.T) / self.temperature  # [2B, 2B]

        # Mask self-similarity on diagonal
        mask = torch.eye(2 * B, device=z.device).bool()
        sim.masked_fill_(mask, float('-inf'))

        # Positive pairs: (i, i+B) and (i+B, i)
        labels = torch.cat([
            torch.arange(B, 2 * B, device=z.device),
            torch.arange(0, B,     device=z.device),
        ])

        loss = F.cross_entropy(sim, labels)
        return loss
