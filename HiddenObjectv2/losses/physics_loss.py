"""
PDE Residual Loss for Physics-Guided Encoder (PhysicsEncoder)

The encoder is trained to minimize the residual of the heat diffusion equation
(ignoring the radiation term):

    ∂T(x,y,t)/∂t = alpha(x,y) ∇²T(x,y,t) − k(x,y) (T(x,y,t) − T_amb)   [Eq. 2]

where:
    ∇²  is the discrete spatial Laplacian (5-point stencil, zero-flux borders:
        the image is extended by replicating its edge pixels)
    ∂/∂t is approximated at interior frames with the three-point formula, which
        accepts non-uniform frame times and equals the central difference when
        the frames are evenly spaced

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

import math
from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def prepare_times(times: torch.Tensor, B: int, T: int, ref: torch.Tensor) -> torch.Tensor:
    """
    Check frame time stamps and return them as [B, T] on the device and dtype of ``ref``.

    Args:
        times: [T] (shared by the batch) or [B, T], seconds, strictly increasing.
        B, T:  Batch size and number of frames of the sequence they describe.
        ref:   Tensor whose device and floating dtype the result takes.
    Raises:
        ValueError if the shape is wrong, or the times are not finite or do not
        strictly increase.
    """
    times = torch.as_tensor(times)
    if times.dim() == 1:
        times = times.unsqueeze(0)
    if times.dim() != 2 or times.shape[1] != T or times.shape[0] not in (1, B):
        raise ValueError(
            f'times must have shape [{T}] or [{B}, {T}] (one entry per frame), '
            f'got {tuple(times.shape)}'
        )
    times = times.to(device=ref.device, dtype=ref.dtype).expand(B, T)
    # An infinite last entry would pass the comparison, so finiteness is checked too.
    if not bool(torch.isfinite(times).all()) or not bool((times[:, 1:] > times[:, :-1]).all()):
        raise ValueError(
            f'times must be finite and strictly increasing within each sequence, '
            f'got {times.tolist()}'
        )
    return times


class PDEResidualLoss(nn.Module):
    """
    Computes the heat-equation PDE residual loss from a thermal sequence
    and predicted per-pixel thermophysical parameters.

    Physical model:
        ∂T/∂t = alpha * ∇²T − k * (T − T_amb)

    Numerically:
        ∂T/∂t  ≈ (h1·(T[t+1]−T[t])/h2 + h2·(T[t]−T[t-1])/h1) / (h1+h2)
                 with h1, h2 the intervals before and after frame t; for equal
                 intervals this is (T[t+1] − T[t-1]) / (2·dt)
        ∇²T    ≈ (Σ_neighbor(T) − 4·T) / dx²           5-point Laplacian

    For an image that was resized, forward() takes the size of its pixels: the second
    differences in y and x are then divided by the squares of dx * pixel_size, and alpha
    refers to the pixels of the image before resizing, whatever the scale.

    Image borders are treated as zero-flux: edge pixels are replicated. (Padding
    with zeros would put a 0-degree neighbour next to every edge pixel.)

    The loss is the mean squared PDE residual over all interior time steps
    and all spatial locations:
        L_pde = E_{x,y,t} [ (∂T/∂t − alpha·∇²T + k·(T−T_amb))² ]

    The loss is always computed in float32 (float64 for a float64 sequence), also
    under autocast: near 25 degrees half precision has steps of about 0.016 degree,
    as large as the frame-to-frame and pixel-to-pixel differences it would take.

    Args:
        dt:                Time interval between frames (seconds), used when
                           forward() is not given the frame times.
        dx:                Spatial resolution (mm/pixel); used for Laplacian
                           normalization (can leave at 1.0 if unknown).
        smoothness_weight: Weight for spatial smoothness of alpha, k maps.
        range_weight:      Weight for physical-range regularization.
        decoupled:         Train k on the residual that the best alpha would leave
                           (see below): 'heated' where diffusion works against the
                           cooling (in a scene warmer than ambient: where it heats
                           the pixel), True at every pixel. Default False.
        k_edge_weight:     Weight of the term that holds k level between thermal
                           edges (see below). Default 0: no such term.
        k_edge_scale:      Temperature step, in degrees, across which the weight of
                           that term falls to 1/e (0.37).

    Next to a hot object the background takes up heat by diffusion and loses it by
    cooling, and alpha·∇²T and k·(T − T_amb) are each several times larger than ∂T/∂t
    there. The residual is their small difference, so maps that are a few percent off
    balance cost more than alpha = 0 with a k near that of the object, and training ends
    at alpha near 0 with a k that low or lower. The two options below are meant for
    that zone and are to be used together:

    decoupled leaves the value of the loss and the gradient that alpha receives as they
    are. At the pixels concerned k receives the gradient of the residual minimised over
    alpha >= 0 at each pixel, so an alpha that is off balance does not push k down.
    Wherever the predicted alpha equals that minimiser the gradient of k is the same as
    without the option. The option assumes that alpha is trained: with an alpha that is
    held constant, k would be fitted to an alpha that the model does not produce. It needs
    at least two interior frames (T >= 4) that differ: one alpha fits a single frame, or
    several identical ones, at most pixels, and k would receive no gradient there.

    decoupled='heated' does this only where the sum of ∇²T · (T − T_amb) over the interior
    frames is positive: there alpha·∇²T and k·(T − T_amb) work against each other. Inside
    a hot object at its border both terms cool the pixel, and an alpha that is off balance
    does not push k to zero. With decoupled=True alpha came out too high there. The likely
    reason: where k is too high for a pixel the best alpha stops at 0 and the whole error
    counts, where k is too low a larger alpha hides most of it, so a model that gives
    objects of different k nearly the same value tends to a low one, and alpha makes up
    for it. Where the temperature is level the sign is that of the noise, and about half of
    the pixels are decoupled. An object that is warmer than ambient but cooler than its
    surroundings, or that touches a hotter one, is decoupled at its rim.

    k_edge_weight > 0 adds k_edge_weight · (sum of w · |difference of k| over the pairs
    of horizontal and of vertical neighbours) / (number of pixels), with
    w = exp(−|difference of the mean interior frame| / k_edge_scale): a change of k
    costs little across a sharp temperature step and much where the temperature is
    level. The equation leaves k nearly free in the warm zone around an object; this
    term pulls it towards the k of the background beyond. The pull is weak in the one
    or two pixels at the object, where the temperature is steepest. Differences are
    taken between pixels of the image as given, whatever pixel_size is. The term is in
    units of k and the scale in degrees, while the residual grows with the square of
    the temperature contrast: with a weight and a scale chosen on objects tens of
    degrees warmer than the background, the term can outweigh the residual where the
    contrast is a few degrees and pull k towards one value over the whole image.
    """

    def __init__(
        self,
        dt: float = 0.1,
        dx: float = 1.0,
        smoothness_weight: float = 0.01,
        range_weight: float = 0.001,
        decoupled: Union[bool, str] = False,
        k_edge_weight: float = 0.0,
        k_edge_scale: float = 2.0,
    ):
        super().__init__()
        if not (0 <= k_edge_weight < math.inf and 0 < k_edge_scale < math.inf):
            raise ValueError(f'k_edge_weight must be finite and >= 0 and k_edge_scale finite '
                             f'and > 0, got {k_edge_weight} and {k_edge_scale}')

        if decoupled not in (False, True, 'heated'):
            raise ValueError(f"decoupled must be False, True or 'heated', got {decoupled!r}")

        self.dt = dt
        self.dx = dx
        self.smoothness_weight = smoothness_weight
        self.range_weight = range_weight
        self.decoupled = decoupled
        self.k_edge_weight = k_edge_weight
        self.k_edge_scale = k_edge_scale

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

    def _laplacian(self, T_frame: torch.Tensor, pixel_size: torch.Tensor = None) -> torch.Tensor:
        """
        Compute discrete Laplacian ∇²T for a batch of single-channel frames,
        with replicated edge pixels (zero-flux borders).

        Args:
            T_frame:    [B, 1, H, W]
            pixel_size: [B, 2] pixel spacing in y and x in units of dx, or None for 1.
        Returns:
            lap:     [B, 1, H, W]
        """
        T_frame = F.pad(T_frame, (1, 1, 1, 1), mode='replicate')
        if pixel_size is None:
            return F.conv2d(T_frame, self.laplacian_kernel.to(T_frame.dtype))
        centre = 2.0 * T_frame[..., 1:-1, 1:-1]
        d2y = T_frame[..., 2:, 1:-1] + T_frame[..., :-2, 1:-1] - centre
        d2x = T_frame[..., 1:-1, 2:] + T_frame[..., 1:-1, :-2] - centre
        spacing2 = (pixel_size * self.dx) ** 2                     # [B, 2]
        return d2y / spacing2[:, 0, None, None, None] + d2x / spacing2[:, 1, None, None, None]

    def _temporal_deriv(self, T_seq: torch.Tensor, times: torch.Tensor = None) -> torch.Tensor:
        """
        Temporal derivative ∂T/∂t at the interior frames.

        Args:
            T_seq:  [B, T, H, W]
            times:  [B, T] strictly increasing seconds, or None for frames
                    evenly spaced by self.dt.
        Returns:
            dT_dt:  [B, T-2, H, W]  (interior frames only)
        """
        if times is None:
            return (T_seq[:, 2:] - T_seq[:, :-2]) / (2.0 * self.dt)
        # Derivative at t_i of the parabola through frames i-1, i, i+1: the two
        # one-sided slopes, each weighted by the length of the *other* interval.
        h     = (times[:, 1:] - times[:, :-1])[:, :, None, None]   # [B, T-1, 1, 1]
        slope = (T_seq[:, 1:] - T_seq[:, :-1]) / h                 # [B, T-1, H, W]
        h1, h2 = h[:, :-1], h[:, 1:]
        return (h2 * slope[:, :-1] + h1 * slope[:, 1:]) / (h1 + h2)

    def equation_terms(self, T_seq, T_amb, times=None, pixel_size=None):
        """
        The three finite-difference terms of the heat equation at the interior frames:

            dT_dt ≈ alpha · lap − k · excess

        forward() takes its residual from these terms, so parameters fitted to them solve
        the same equation as the loss.

        Args:
            T_seq:      [B, T, H, W], T >= 3
            T_amb:      [B, 1, 1, 1] ambient temperature
            times:      [B, T] as prepare_times() returns them, or None for self.dt
            pixel_size: [B, 2] size of a pixel in y and x (see forward()), or None for 1
        Returns:
            dT_dt, lap, excess: [B, T-2, H, W] each, with excess = T − T_amb
        """
        B, T, H, W = T_seq.shape
        dT_dt     = self._temporal_deriv(T_seq, times)  # [B, T-2, H, W]
        T_intr    = T_seq[:, 1:-1]                # [B, T-2, H, W]  interior frames

        # Laplacian for each interior frame: reshape for batch conv
        T_flat    = T_intr.reshape(B * (T - 2), 1, H, W)
        lap_flat  = self._laplacian(               # [B*(T-2), 1, H, W]
            T_flat, None if pixel_size is None else pixel_size.repeat_interleave(T - 2, dim=0))
        lap       = lap_flat.reshape(B, T - 2, H, W)

        # T_amb broadcast: [B,1,1,1] → [B, T-2, H, W]
        T_amb_exp = T_amb.expand(B, 1, 1, 1).expand(B, T - 2, H, W)
        return dT_dt, lap, T_intr - T_amb_exp

    def _smoothness(self, param: torch.Tensor) -> torch.Tensor:
        """
        Spatial smoothness loss via gradient magnitude. Edge pixels are
        replicated, so a constant map has zero loss everywhere.

        Args:
            param: [B, 1, H, W]
        Returns:
            scalar loss
        """
        param = F.pad(param, (1, 1, 1, 1), mode='replicate')
        gx = F.conv2d(param, self.sobel_x.to(param.dtype))
        gy = F.conv2d(param, self.sobel_y.to(param.dtype))
        return (gx ** 2 + gy ** 2).mean()

    def _k_edge(self, k: torch.Tensor, T_seq: torch.Tensor) -> torch.Tensor:
        """
        Sum of the absolute differences of k over the pairs of horizontal and of vertical
        neighbours, each weighted by exp(−|temperature difference| / k_edge_scale) of the
        mean interior frame, divided by the number of pixels.

        Args:
            k:     [B, 1, H, W]
            T_seq: [B, T, H, W], T >= 3
        Returns:
            scalar loss
        """
        guide = T_seq[:, 1:-1].mean(dim=1, keepdim=True).detach()
        total = k.new_zeros(())
        for dim in (2, 3):
            n = k.shape[dim] - 1
            step_k = k.narrow(dim, 1, n) - k.narrow(dim, 0, n)
            step_T = guide.narrow(dim, 1, n) - guide.narrow(dim, 0, n)
            total = total + (torch.exp(-step_T.abs() / self.k_edge_scale) * step_k.abs()).sum()
        return total / k.numel()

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
        times: torch.Tensor = None,
        pixel_size: torch.Tensor = None,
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
            times:  [B, T] or [T] frame times in seconds, strictly increasing
                    (ValueError otherwise). If None, frames are self.dt apart.
            pixel_size: [B, 2] size of a pixel in y and x, in source pixels, for images that
                    were resized (ValueError unless finite and positive). If None, 1.

        Returns:
            total_loss:  Scalar tensor for backpropagation.
            losses_dict: Dict of individual loss values (for logging).

        With fewer than 3 frames there is no interior frame and every term is zero.
        """
        # Full precision whatever the caller's autocast state (see the class docstring)
        dtype = torch.float64 if T_seq.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=T_seq.device.type, enabled=False):
            return self._loss(
                T_seq.to(dtype), alpha.to(dtype), k.to(dtype),
                None if T_amb is None else T_amb.to(dtype), times, pixel_size)

    def _loss(self, T_seq, alpha, k, T_amb, times, pixel_size=None):
        """Body of forward(), with every input in one floating type and autocast off."""
        B, T, H, W = T_seq.shape
        if times is not None:
            times = prepare_times(times, B, T, T_seq)
        if pixel_size is not None:
            pixel_size = torch.as_tensor(pixel_size).to(T_seq)
            if pixel_size.shape != (B, 2):
                raise ValueError(f'pixel_size must have shape [{B}, 2], got {tuple(pixel_size.shape)}')
            if not bool((torch.isfinite(pixel_size) & (pixel_size > 0)).all()):
                raise ValueError(f'pixel_size must be finite and positive, got {pixel_size.tolist()}')

        if T < 3:
            # Need at least 3 frames for the three-point time derivative
            zero = T_seq.new_zeros(())
            return zero, {'pde': 0.0, 'smooth': 0.0, 'range': 0.0, 'total': 0.0}

        # Estimate ambient temperature if not provided
        if T_amb is None:
            # Use the last frame as best proxy for ambient (coolest after pulse)
            T_amb = T_seq[:, -1].mean(dim=[1, 2], keepdim=True).unsqueeze(1)  # [B,1,1,1]

        # ------------------------------------------------------------------
        # PDE residual loss
        # ------------------------------------------------------------------
        dT_dt, lap, excess = self.equation_terms(T_seq, T_amb, times, pixel_size)

        # Broadcast alpha and k across interior frames
        alpha_exp = alpha.squeeze(1).unsqueeze(1).expand_as(dT_dt)  # [B, T-2, H, W]
        k_exp     = k.squeeze(1).unsqueeze(1).expand_as(dT_dt)      # [B, T-2, H, W]

        # Residual: ∂T/∂t − alpha·∇²T + k·(T − T_amb) = 0
        if self.decoupled:
            if T < 4:
                raise ValueError(f'decoupled needs at least 4 frames, got {T}')
            # The pixels at which k is decoupled [B, 1, H, W]
            apart = ((lap * excess).sum(1, keepdim=True) > 0 if self.decoupled == 'heated'
                     else torch.ones_like(lap[:, :1], dtype=torch.bool))
            # alpha everywhere, and k at the other pixels: the gradient of the plain residual
            k_plain  = torch.where(apart, k_exp.detach(), k_exp)
            residual = dT_dt - alpha_exp * lap + k_plain * excess
            pde_loss = (residual ** 2).mean()
            # k at these pixels: the gradient of the residual that the best alpha >= 0 of the
            # pixel leaves. Adding a term minus its own value changes the gradient and not
            # the loss.
            target   = dT_dt + k_exp * excess               # what alpha·∇²T has to explain
            best     = F.relu((lap * target).sum(1, keepdim=True)) / (
                (lap ** 2).sum(1, keepdim=True) + torch.finfo(lap.dtype).tiny)
            left     = (apart * (target - best * lap) ** 2).mean()
            pde_loss = pde_loss + (left - left.detach())
        else:
            residual  = dT_dt - alpha_exp * lap + k_exp * excess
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
        }
        if self.k_edge_weight > 0:
            k_edge_loss = self._k_edge(k, T_seq)
            total = total + self.k_edge_weight * k_edge_loss
            losses_dict['k_edge'] = k_edge_loss.item()
        losses_dict['total'] = total.item()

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
