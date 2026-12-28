"""
HiddenObjects: Physics-Guided Vision for Hidden Object Detection

Full model assembling all four components:

    PhysicsEncoder:
        thermal_seq + rgb → alpha_map, k_map, f_phy

    MultiScalePCAF:
        f_phy + vision_feats (from HiddenObjectv1 VMamba backbone) → fused_feats

    PhysicsDecoder:
        fused_feats + f_phy → seg_out, count_out, alpha_vis, k_vis

    Cross-Species Transfer Learning:
        Contrastive loss + meta-learning strategy (see train.py / losses/).

Architecture overview:

    ┌────────────────────────────────────────────────────────────────────┐
    │  RGB [B,3,H,W]  ────────────────────────────┐                     │
    │                                             ↓                     │
    │  Thermal seq                          HiddenObjectv1 VMamba          PCAF  │
    │  [B,T,H,W] ──→ PhysicsEncoder ──→ CountGuidedAttn ──→ f_fused    │
    │                 (alpha, k)          (density_map,     (f_phy       │
    │                                     count_early)      reweighted) │
    │                                                            ↓       │
    │                                                     PhysicsDecoder│
    │                                                          ↓         │
    │                                              seg_out / count_out  │
    └────────────────────────────────────────────────────────────────────┘

Training stages:
    Stage 1 (self-supervised, ~100 epochs):
        Only PhysicsEncoder is trained, using PDEResidualLoss on unlabeled
        thermal sequences.  This embeds Fourier/Newton physics into the encoder
        without requiring any annotations.

    Stage 2 (joint fine-tuning, ~400 epochs):
        Full model trained end-to-end with:
          - Segmentation loss (CrossEntropy)
          - PDE physics loss (weighted, from Stage 1)
          - Count loss (L1 regression)
          - Optional contrastive loss for cross-species transfer

Reference:
  ECCV26 Submission — HiddenObject: Modality-Flexible Fusion (baseline)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.encoders.physics_encoder import PhysicsEncoder
from models.fusion.pcaf import MultiScalePCAF, MultiScaleTemporalPCAF
from models.decoders.physics_decoder import PhysicsDecoder
from models.attention.count_guided_attention import CountGuidedSpatialAttention
from losses.physics_loss import PDEResidualLoss, ContrastiveThermalLoss


# ---------------------------------------------------------------------------
# Helper: build VMamba visual backbone
# ---------------------------------------------------------------------------

def _build_v1_backbone(backbone_name: str, pretrained=None):
    """
    Instantiate a VMamba dual-stream encoder.

    pretrained: True for the ImageNet weights of the variant, a path for another file,
                None for random weights. Weights that cannot be loaded are an error.

    Returns (backbone, channels) where channels = [C1, C2, C3, C4].
    """
    from models.encoders.dual_vmamba import vssm_tiny, vssm_small, vssm_base

    if backbone_name == 'v1_tiny':
        return vssm_tiny(pretrained=pretrained), [96, 192, 384, 768]
    elif backbone_name == 'v1_small':
        return vssm_small(pretrained=pretrained), [96, 192, 384, 768]
    elif backbone_name == 'v1_base':
        return vssm_base(pretrained=pretrained), [128, 256, 512, 1024]
    else:
        raise ValueError(f"Unknown backbone: {backbone_name}")


# ---------------------------------------------------------------------------
# Helper: BatchNorm over several processes
# ---------------------------------------------------------------------------

def sync_batchnorm(model):
    """
    Return the model with every BatchNorm layer replaced by SyncBatchNorm, which computes its
    statistics over all processes. Parameters, buffers and their names stay as they are, so
    checkpoints fit both forms. RuntimeError without CUDA, which SyncBatchNorm needs.
    """
    if not torch.cuda.is_available():
        raise RuntimeError('SyncBatchNorm needs CUDA, which is not available here. Set '
                           'sync_bn = False in the config.')
    return nn.SyncBatchNorm.convert_sync_batchnorm(model)


# ---------------------------------------------------------------------------
# Full HiddenObjects Task 2 Model
# ---------------------------------------------------------------------------

class HiddenObjectsTask2(nn.Module):
    """
    Physics-Guided Vision model for Hidden Object Detection.

    Args:
        cfg: EasyDict configuration (see configs/config_hiddenfruits.py).
        criterion: Segmentation loss function.
        norm_layer: Not used: the layers are BatchNorm. sync_batchnorm() converts them for a
                    run with several processes.
        load_backbone_weights: Load pretrained weights into the backbone: the file
                    cfg.pretrained_model if set, else the ImageNet weights of the variant;
                    RuntimeError if they cannot be loaded. train.py sets it for a new run.
                    Off by default, for a model whose weights come from a checkpoint.
    """

    def __init__(self, cfg, criterion=None, norm_layer=nn.BatchNorm2d,
                 load_backbone_weights=False):
        super().__init__()

        self.cfg        = cfg
        self.criterion  = criterion
        self.img_size   = (cfg.image_height, cfg.image_width)
        self.num_classes = cfg.num_classes

        # ------------------------------------------------------------------
        # PhysicsEncoder
        # Processes thermal video sequences → (alpha, k, f_phy)
        # ------------------------------------------------------------------
        self.physics_encoder = PhysicsEncoder(
            thermal_in_channels=1,
            rgb_in_channels=3,
            hidden_dim=cfg.physics_hidden_dim,
            out_dim=cfg.physics_out_dim,
            num_temporal_frames=cfg.num_temporal_frames,
            ablate_alpha=getattr(cfg, 'ablate_alpha', False),
            ablate_k=getattr(cfg, 'ablate_k', False),
            legacy_head_init=getattr(cfg, 'legacy_head_init', False),
        )

        # ------------------------------------------------------------------
        # HiddenObjectv1 VMamba — Task 1 baseline)
        # Processes RGB + single thermal frame (or mean frame) for appearance
        # ------------------------------------------------------------------
        self.backbone, self.vis_channels = _build_v1_backbone(
            cfg.backbone,
            pretrained=(getattr(cfg, 'pretrained_model', None) or True)
            if load_backbone_weights else None,
        )
        # vis_channels: list of [C1, C2, C3, C4] at strides [4, 8, 16, 32]

        # ------------------------------------------------------------------
        # Count-Guided Spatial Attention (between encoder and PCAF)
        # Predicts an early count estimate from f_phy and uses it to
        # generate a spatial density-weighted attention that biases f_phy
        # toward regions with high expected fruit density before PCAF.
        # γ is initialised to 0 → identity at startup, activates gradually.
        # ------------------------------------------------------------------
        self.count_guided_attn = CountGuidedSpatialAttention(
            in_dim=cfg.physics_out_dim,
            bottleneck=getattr(cfg, 'cg_attn_bottleneck', 64),
        )

        # Weight for the early-count auxiliary loss (default small)
        self.w_count_early = getattr(cfg, 'w_count_early', 0.05)

        # ------------------------------------------------------------------
        # Multi-Scale PCAF
        # Fuses physics features with visual features at each scale
        # fused_dims: match vis_channels but project to decoder_dim
        # ------------------------------------------------------------------
        fused_dims = [cfg.decoder_dim] * 4
        # vis_channels is finest→coarsest [C1..C4]; forward() reverses it to
        # coarse→fine before calling pcaf, so we must pass reversed dims here.
        self.temporal_pcaf = getattr(cfg, 'temporal_pcaf', False)
        _pcaf_cls = MultiScaleTemporalPCAF if self.temporal_pcaf else MultiScalePCAF
        self.pcaf = _pcaf_cls(
            physics_dim=cfg.physics_out_dim,
            vision_dims=list(reversed(self.vis_channels)),  # coarse→fine order
            fused_dims=fused_dims,                          # uniform decoder_dim
            num_heads=cfg.pcaf_num_heads,
        )

        # ------------------------------------------------------------------
        # PhysicsDecoder
        # Multi-scale FPN decoder with physics FiLM conditioning
        # NOTE: fused_feats from PCAF are ordered coarse→fine
        # coarse = index 0 → smallest spatial, fine = index 3 → largest spatial
        # HiddenObjectv1 backbone outputs at stages [0..3] = strides [4,8,16,32]
        # We pass them in coarse-to-fine order: [3,2,1,0] for the FPN
        # ------------------------------------------------------------------
        self.decoder = PhysicsDecoder(
            in_channels_list=fused_dims,          # all decoder_dim after PCAF
            phy_dim=cfg.physics_out_dim,
            num_classes=cfg.num_classes,
            decoder_dim=cfg.decoder_dim,
            img_size=self.img_size,
        )

        # ------------------------------------------------------------------
        # Physics loss (used in both stages)
        # ------------------------------------------------------------------
        self.physics_loss = PDEResidualLoss(
            dt=getattr(cfg, 'thermal_dt', 0.1),
            dx=getattr(cfg, 'thermal_dx', 1.0),
            smoothness_weight=getattr(cfg, 'pde_smooth_w', 0.01),
            range_weight=getattr(cfg, 'pde_range_w', 0.001),
        )

        # ------------------------------------------------------------------
        # Contrastive loss for cross-species transfer
        # ------------------------------------------------------------------
        self.contrastive_loss = ContrastiveThermalLoss(
            temperature=getattr(cfg, 'contrastive_temp', 0.07)
        )

        # Count loss (L1 regression)
        self.count_criterion = nn.L1Loss()

        # Loss weights
        self.w_seg    = getattr(cfg, 'w_seg',    1.0)
        self.w_phy    = getattr(cfg, 'w_phy',    0.1)
        self.w_count  = getattr(cfg, 'w_count',  0.05)
        self.w_contrast = getattr(cfg, 'w_contrast', 0.0)  # 0 during Stage 1/2

        if self.criterion:
            self._init_decoder_weights()

    def _init_decoder_weights(self):
        """Initialize newly added decoder/fusion weights (backbone uses pretrained)."""
        from utils.init_func import init_weight
        init_weight(
            self.decoder, nn.init.kaiming_normal_,
            nn.BatchNorm2d, self.cfg.bn_eps, self.cfg.bn_momentum,
            mode='fan_in', nonlinearity='relu',
        )
        init_weight(
            self.pcaf, nn.init.kaiming_normal_,
            nn.BatchNorm2d, self.cfg.bn_eps, self.cfg.bn_momentum,
            mode='fan_in', nonlinearity='relu',
        )
        # count_guided_attn has its own _init_weights; re-init here to keep
        # consistency with the rest of the decoder-side initialisation.
        init_weight(
            self.count_guided_attn, nn.init.kaiming_normal_,
            nn.BatchNorm2d, self.cfg.bn_eps, self.cfg.bn_momentum,
            mode='fan_in', nonlinearity='relu',
        )

    # ------------------------------------------------------------------
    # Backbone wrapper
    # ------------------------------------------------------------------

    def _extract_visual_features(
        self,
        rgb: torch.Tensor,
        thermal_frame: torch.Tensor,
    ):
        """
        Extract multi-scale visual features using the HiddenObjectv1 VMamba backbone.

        Args:
            rgb:           [B, 3, H, W]  RGB image.
            thermal_frame: [B, 1, H, W] or [B, 3, H, W]  Single thermal frame.
                           (The backbone expects a 3-channel or 1-channel input
                           depending on HiddenObjectv1's x_is_single_channel config.)

        Returns:
            feats: list of [B, C_i, H_i, W_i]  at strides [4,8,16,32].
        """
        # HiddenObjectv1's backbone expects (rgb, modal_x) and outputs list of 4 maps
        feats = self.backbone(rgb, thermal_frame)  # list of 4 tensors
        return feats

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        rgb: torch.Tensor,
        thermal_seq: torch.Tensor,
        label: torch.Tensor = None,
        count_gt: torch.Tensor = None,
        T_amb: torch.Tensor = None,
        thermal_seq2: torch.Tensor = None,  # second augmented view for cross-species transfer
        times: torch.Tensor = None,
    ):
        """
        Args:
            rgb:          [B, 3, H, W]    RGB frame.
            thermal_seq:  [B, T, H, W]    LWIR thermal video sequence.
            label:        [B, H, W]       Segmentation ground truth (optional).
            count_gt:     [B, 1]          Object count ground truth (optional).
            T_amb:        [B, 1, H, W]    Ambient temperature (optional).
            thermal_seq2: [B, T, H, W]    Second thermal view for contrastive
                                          loss (cross-species transfer, optional).
            times:        [B, T] or [T]   Frame times in seconds, strictly increasing
                                          (optional; also used for thermal_seq2).
                                          None: frames are cfg.thermal_dt apart.

        Returns:
            During inference (label=None):  seg_out [B, num_classes, H, W]
            During training  (label given):  total_loss scalar
        """
        B = rgb.shape[0]

        # ------------------------------------------------------------------
        # PhysicsEncoder
        # ------------------------------------------------------------------
        if self.temporal_pcaf:
            alpha_map, k_map, f_phy, f_phy_temporal = \
                self.physics_encoder.forward_temporal(thermal_seq, rgb, times=times)
        else:
            alpha_map, k_map, f_phy = self.physics_encoder(thermal_seq, rgb, times=times)
            f_phy_temporal = None
        # alpha_map: [B, 1, H, W]
        # k_map:     [B, 1, H, W]
        # f_phy:     [B, physics_out_dim, H, W]
        # f_phy_temporal: [B, physics_out_dim, T, H, W]  (or None)

        # ------------------------------------------------------------------
        # Count-Guided Spatial Attention
        # Modulates f_phy toward high fruit-density regions using an early
        # count prediction.  count_early is used for auxiliary L1 loss.
        # ------------------------------------------------------------------
        f_phy, count_early = self.count_guided_attn(f_phy)
        # f_phy:       [B, physics_out_dim, H, W]  (density-reweighted)
        # count_early: [B, 1]                      (early count estimate)

        # ------------------------------------------------------------------
        # HiddenObjectv1 VMamba backbone)
        # Use the first (or mean) thermal frame as the second modality
        # ------------------------------------------------------------------
        thermal_frame = thermal_seq.mean(dim=1, keepdim=True).expand(-1, 3, -1, -1)
        # → [B, 3, H, W] (replicate single-channel thermal to 3 channels)
        vis_feats = self._extract_visual_features(rgb, thermal_frame)
        # vis_feats: list [B,C1,H/4,W/4], [B,C2,H/8,W/8], ..., [B,C4,H/32,W/32]
        # HiddenObjectv1 orders: index 0 = finest (stride 4), index 3 = coarsest (stride 32)

        # ------------------------------------------------------------------
        # Multi-Scale PCAF (temporal or spatial)
        # Pass feats coarse→fine for FPN-style decoder
        # ------------------------------------------------------------------
        vis_feats_coarse_first = list(reversed(vis_feats))
        # index 0 = coarsest (stride 32), index 3 = finest (stride 4)
        if self.temporal_pcaf:
            fused_feats = self.pcaf(f_phy, vis_feats_coarse_first, f_phy_temporal)
        else:
            fused_feats = self.pcaf(f_phy, vis_feats_coarse_first)

        # ------------------------------------------------------------------
        # PhysicsDecoder
        # ------------------------------------------------------------------
        seg_out, count_out, alpha_vis, k_vis = self.decoder(fused_feats, f_phy)

        # ------------------------------------------------------------------
        # Inference path
        # ------------------------------------------------------------------
        if label is None:
            return seg_out

        # ------------------------------------------------------------------
        # Training: compute losses
        # ------------------------------------------------------------------
        losses = {}

        # 1. Segmentation loss (cross-entropy)
        seg_loss = self.criterion(seg_out, label.long())
        losses['seg'] = seg_loss

        # 2. PDE residual loss (physics consistency from the PhysicsEncoder)
        phy_loss, phy_dict = self.physics_loss(
            thermal_seq, alpha_map, k_map, T_amb, times=times)
        losses['pde']    = phy_loss
        losses['pde_sub'] = phy_dict

        # 3. Count loss (auxiliary, if ground-truth count provided)
        if count_gt is not None:
            count_gt_f = count_gt.float().unsqueeze(1)
            count_loss = self.count_criterion(count_out, count_gt_f)
            # Early count loss: auxiliary supervision on count_guided_attn
            count_early_loss = self.count_criterion(count_early, count_gt_f)
            losses['count']       = count_loss
            losses['count_early'] = count_early_loss
        else:
            losses['count']       = seg_out.new_zeros(())
            losses['count_early'] = seg_out.new_zeros(())

        # 4. Contrastive loss for cross-species transfer
        if thermal_seq2 is not None and self.w_contrast > 0:
            _, _, f_phy2 = self.physics_encoder(thermal_seq2, rgb, times=times)
            # Pool f_phy to [B, D] for contrastive loss
            z1 = f_phy.mean(dim=[2, 3])
            z2 = f_phy2.mean(dim=[2, 3])
            contrast_loss = self.contrastive_loss(z1, z2)
            losses['contrast'] = contrast_loss
        else:
            losses['contrast'] = seg_out.new_zeros(())

        # Total loss
        total = (
            self.w_seg         * losses['seg']
            + self.w_phy       * losses['pde']
            + self.w_count     * losses['count']
            + self.w_count_early * losses['count_early']
            + self.w_contrast  * losses['contrast']
        )

        return total, losses

    # ------------------------------------------------------------------
    # Stage 1 forward: physics pre-training only (no labels needed)
    # ------------------------------------------------------------------

    def forward_physics_pretrain(
        self,
        rgb: torch.Tensor,
        thermal_seq: torch.Tensor,
        T_amb: torch.Tensor = None,
        times: torch.Tensor = None,
    ):
        """
        Stage 1 forward pass: self-supervised PDE pre-training.

        Only the PhysicsEncoder is trained here.  No segmentation labels
        are required — the PDE residual loss provides the training signal.

        This embeds Fourier heat diffusion and Newton's cooling laws into
        the encoder WITHOUT any annotation cost.

        Args:
            rgb:         [B, 3, H, W]
            thermal_seq: [B, T, H, W]
            T_amb:       optional ambient temperature
            times:       [B, T] or [T] frame times in seconds (optional; None:
                         frames are cfg.thermal_dt apart)

        Returns:
            pde_loss:    Scalar PDE residual loss.
            losses_dict: Dict of individual loss components.
        """
        alpha_map, k_map, _ = self.physics_encoder(thermal_seq, rgb, times=times)
        pde_loss, losses_dict = self.physics_loss(
            thermal_seq, alpha_map, k_map, T_amb, times=times
        )
        return pde_loss, losses_dict

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def freeze_backbone(self):
        """Freeze the HiddenObjectv1 visual backbone (useful for Stage 1 pretraining)."""
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreeze the backbone for Stage 2 joint fine-tuning."""
        for p in self.backbone.parameters():
            p.requires_grad = True

    def freeze_physics_encoder(self):
        """
        Freeze PhysicsEncoder for cross-species transfer.
        The encoder captures thermal diffusion/cooling dynamics that are
        universal across fruit species.  Only the task-specific heads
        (PCAF + Decoder) are fine-tuned.
        """
        for p in self.physics_encoder.parameters():
            p.requires_grad = False

    def unfreeze_physics_encoder(self):
        for p in self.physics_encoder.parameters():
            p.requires_grad = True

    def trainable_parameters(self):
        """Return all trainable parameters."""
        return [p for p in self.parameters() if p.requires_grad]

    def parameter_groups(self, base_lr: float, backbone_lr_scale: float = 0.1):
        """
        Parameter groups for optimizer: lower LR for pretrained backbone,
        higher LR for newly initialized modules.
        """
        backbone_params = list(self.backbone.parameters())
        backbone_ids    = set(id(p) for p in backbone_params)

        new_params = [
            p for p in self.parameters()
            if id(p) not in backbone_ids and p.requires_grad
        ]
        bb_params = [
            p for p in backbone_params if p.requires_grad
        ]

        return [
            {'params': new_params,  'lr': base_lr},
            {'params': bb_params,   'lr': base_lr * backbone_lr_scale},
        ]


# ═══════════════════════════════════════════════════════════════════════
# V1 Baseline Model (EncoderDecoder — standard RGB-T segmentation)
# ═══════════════════════════════════════════════════════════════════════

from utils.init_func import init_weight
from utils.load_utils import load_pretrain
from engine.logger import get_logger

_v1_logger = get_logger()


class EncoderDecoder(nn.Module):
    """
    HiddenObjectv1 baseline: standard dual-stream encoder + segmentation decoder.
    No physics-guided components.  Used for IJCV baseline comparison.

    load_backbone_weights: load the ImageNet weights of a VMamba backbone (an error if that
        fails). None means only if a criterion is given: v1_train.py passes one, while the
        evaluation scripts pass none and load a complete checkpoint afterwards.
    """
    def __init__(self, cfg=None, criterion=None, norm_layer=nn.BatchNorm2d,
                 load_backbone_weights=None):
        super(EncoderDecoder, self).__init__()
        if load_backbone_weights is None:
            load_backbone_weights = criterion is not None
        if criterion is None:
            criterion = nn.CrossEntropyLoss(reduction='mean', ignore_index=255)
        self.channels = [64, 128, 320, 512]
        self.norm_layer = norm_layer
        self.deep_supervision = False
        if cfg.backbone == 'swin_s':
            _v1_logger.info('Using backbone: Swin-Transformer-small')
            from .encoders.dual_swin import swin_s as backbone
            self.channels = [96, 192, 384, 768]
            self.backbone = backbone(norm_fuse=norm_layer)
        elif cfg.backbone == 'swin_b':
            _v1_logger.info('Using backbone: Swin-Transformer-Base')
            from .encoders.dual_swin import swin_b as backbone
            self.channels = [128, 256, 512, 1024]
            self.backbone = backbone(norm_fuse=norm_layer)
        elif cfg.backbone == 'mit_b5':
            _v1_logger.info('Using backbone: Segformer-B5')
            from .encoders.dual_segformer import mit_b5 as backbone
            self.backbone = backbone(norm_fuse=norm_layer)
        elif cfg.backbone == 'mit_b4':
            _v1_logger.info('Using backbone: Segformer-B4')
            from .encoders.dual_segformer import mit_b4 as backbone
            self.backbone = backbone(norm_fuse=norm_layer)
        elif cfg.backbone == 'mit_b2':
            _v1_logger.info('Using backbone: Segformer-B2')
            from .encoders.dual_segformer import mit_b2 as backbone
            self.backbone = backbone(norm_fuse=norm_layer)
        elif cfg.backbone == 'mit_b1':
            _v1_logger.info('Using backbone: Segformer-B1')
            from .encoders.dual_segformer import mit_b1 as backbone
            self.backbone = backbone(norm_fuse=norm_layer)
        elif cfg.backbone == 'mit_b0':
            _v1_logger.info('Using backbone: Segformer-B0')
            self.channels = [32, 64, 160, 256]
            from .encoders.dual_segformer import mit_b0 as backbone
            self.backbone = backbone(norm_fuse=norm_layer)
        elif cfg.backbone == 'v1_tiny':
            _v1_logger.info('Using backbone: V-MAMBA')
            self.channels = [96, 192, 384, 768]
            from .encoders.dual_vmamba import vssm_tiny as backbone
            self.backbone = backbone(pretrained=load_backbone_weights)
        elif cfg.backbone == 'v1_small':
            _v1_logger.info('Using backbone: V-MAMBA')
            self.channels = [96, 192, 384, 768]
            from .encoders.dual_vmamba import vssm_small as backbone
            self.backbone = backbone(pretrained=load_backbone_weights)
        elif cfg.backbone == 'v1_base':
            _v1_logger.info('Using backbone: V-MAMBA')
            self.channels = [128, 256, 512, 1024]
            from .encoders.dual_vmamba import vssm_base as backbone
            self.backbone = backbone(pretrained=load_backbone_weights)
        else:
            _v1_logger.info('Using backbone: Segformer-B2')
            from .encoders.dual_segformer import mit_b2 as backbone
            self.backbone = backbone(norm_fuse=norm_layer)

        self.aux_head = None

        if cfg.decoder == 'MLPDecoder':
            _v1_logger.info('Using MLP Decoder')
            from .decoders.MLPDecoder import DecoderHead
            self.decode_head = DecoderHead(in_channels=self.channels, num_classes=cfg.num_classes, norm_layer=norm_layer, embed_dim=cfg.decoder_embed_dim)
        elif cfg.decoder == 'UPernet':
            _v1_logger.info('Using Upernet Decoder')
            from .decoders.UPernet import UPerHead
            self.decode_head = UPerHead(in_channels=self.channels, num_classes=cfg.num_classes, norm_layer=norm_layer, channels=512)
            from .decoders.fcnhead import FCNHead
            self.aux_index = 2
            self.aux_rate = 0.4
            self.aux_head = FCNHead(self.channels[2], cfg.num_classes, norm_layer=norm_layer)
        elif cfg.decoder == 'deeplabv3+':
            _v1_logger.info('Using Decoder: DeepLabV3+')
            from .decoders.deeplabv3plus import DeepLabV3Plus as Head
            self.decode_head = Head(in_channels=self.channels, num_classes=cfg.num_classes, norm_layer=norm_layer)
            from .decoders.fcnhead import FCNHead
            self.aux_index = 2
            self.aux_rate = 0.4
            self.aux_head = FCNHead(self.channels[2], cfg.num_classes, norm_layer=norm_layer)
        elif cfg.decoder == 'MambaDecoder':
            _v1_logger.info('Using Mamba Decoder')
            from .decoders.MambaDecoder import MambaDecoder
            self.deep_supervision = False
            self.decode_head = MambaDecoder(img_size=[cfg.image_height, cfg.image_width], in_channels=self.channels, num_classes=cfg.num_classes, embed_dim=self.channels[0], deep_supervision=self.deep_supervision)
        else:
            _v1_logger.info('No decoder(FCN-32s)')
            from .decoders.fcnhead import FCNHead
            self.decode_head = FCNHead(in_channels=self.channels[-1], kernel_size=3, num_classes=cfg.num_classes, norm_layer=norm_layer)

        self.criterion = criterion
        if self.criterion:
            self.init_weights(cfg, pretrained=cfg.pretrained_model)

    def init_weights(self, cfg, pretrained=None):
        if pretrained:
            if cfg.backbone != 'vmamba':
                _v1_logger.info('Loading pretrained model: {}'.format(pretrained))
                self.backbone.init_weights(pretrained=pretrained)
        _v1_logger.info('Initing weights ...')
        init_weight(self.decode_head, nn.init.kaiming_normal_,
                self.norm_layer, cfg.bn_eps, cfg.bn_momentum,
                mode='fan_in', nonlinearity='relu')
        if self.aux_head:
            init_weight(self.aux_head, nn.init.kaiming_normal_,
                self.norm_layer, cfg.bn_eps, cfg.bn_momentum,
                mode='fan_in', nonlinearity='relu')

    def encode_decode(self, rgb, modal_x):
        if not self.deep_supervision:
            orisize = rgb.shape
            x = self.backbone(rgb, modal_x)
            out = self.decode_head.forward(x)
            out = F.interpolate(out, size=orisize[2:], mode='bilinear', align_corners=False)
            if self.aux_head:
                aux_fm = self.aux_head(x[self.aux_index])
                aux_fm = F.interpolate(aux_fm, size=orisize[2:], mode='bilinear', align_corners=False)
                return out, aux_fm
            return out
        else:
            x = self.backbone(rgb, modal_x)
            x_last, x_output_0, x_output_1, x_output_2 = self.decode_head.forward(x)
            return x_last, x_output_0, x_output_1, x_output_2

    def forward(self, rgb, modal_x, label=None):
        if not self.deep_supervision:
            if self.aux_head:
                out, aux_fm = self.encode_decode(rgb, modal_x)
            else:
                out = self.encode_decode(rgb, modal_x)
            if label is not None:
                loss = self.criterion(out, label.long())
                if self.aux_head:
                    loss += self.aux_rate * self.criterion(aux_fm, label.long())
                return loss
            return out
        else:
            x_last, x_output_0, x_output_1, x_output_2 = self.encode_decode(rgb, modal_x)
            if label is not None:
                loss = self.criterion(x_last, label.long())
                loss += self.criterion(x_output_0, label.long())
                loss += self.criterion(x_output_1, label.long())
                loss += self.criterion(x_output_2, label.long())
                return loss
            return x_last

    def flops(self, shape=(3, 480, 640)):
        from fvcore.nn import FlopCountAnalysis, flop_count_str, flop_count, parameter_count
        import copy
        supported_ops = {
            "aten::silu": None,
            "aten::neg": None,
            "aten::exp": None,
            "aten::flip": None,
            "prim::PythonOp.SelectiveScanMamba": selective_scan_flop_jit,
            "prim::PythonOp.SelectiveScanOflex": selective_scan_flop_jit,
            "prim::PythonOp.SelectiveScanCore": selective_scan_flop_jit,
            "prim::PythonOp.SelectiveScanNRow": selective_scan_flop_jit,
        }
        model = copy.deepcopy(self)
        model.cuda().eval()
        input = (torch.randn((1, *shape), device=next(model.parameters()).device),
                 torch.randn((1, *shape), device=next(model.parameters()).device))
        params = parameter_count(model)[""]
        Gflops, unsupported = flop_count(model=model, inputs=input, supported_ops=supported_ops)
        del model, input
        return sum(Gflops.values()) * 1e9


# ── FLOPs helpers for selective scan ──────────────────────────────────

def print_jit_input_names(inputs):
    print("input params: ", end=" ", flush=True)
    try:
        for i in range(10):
            print(inputs[i].debugName(), end=" ", flush=True)
    except Exception:
        pass
    print("", flush=True)


def flops_selective_scan_fn(B=1, L=256, D=768, N=16, with_D=True, with_Z=False, with_complex=False):
    assert not with_complex
    flops = 9 * B * L * D * N
    if with_D:
        flops += B * D * L
    if with_Z:
        flops += B * D * L
    return flops


def selective_scan_flop_jit(inputs, outputs):
    print_jit_input_names(inputs)
    B, D, L = inputs[0].type().sizes()
    N = inputs[2].type().sizes()[1]
    flops = flops_selective_scan_fn(B=B, L=L, D=D, N=N, with_D=True, with_Z=False)
    return flops
