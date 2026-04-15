"""
Smoke Test for HiddenObject Physics Modules

Tests all physics components WITHOUT requiring the HiddenObjectv1 VMamba backbone
(which needs mamba_ssm CUDA extension).  A simple CNN stub replaces the
backbone so that the full pipeline can be exercised on any machine.

Run from Code/HiddenObjectv2/:
    python tools/smoke_test.py [--device cpu|cuda] [--data-dir PATH]

Tests performed:
  1. PhysicsEncoder  — 3D conv + alpha/k regression
  2. PDEResidualLoss — heat-equation PDE residual
  3. PCAF           — physics-guided cross-attention fusion
  4. PhysicsDecoder  — FPN decoder with FiLM conditioning
  5. Full pipeline   — all modules chained (backbone replaced by CNN stub)
  6. Dataloader      — synthetic dataset loading (if --data-dir given)
  7. Count head      — dimension check for object count regression
"""

import os
import sys
import time
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------------------------------------------------
# Path setup: add HiddenObjectv2 root so all local imports work
# -------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)           # Code/HiddenObjectv2/
sys.path.insert(0, _ROOT)

from models.encoders.physics_encoder import PhysicsEncoder
from models.fusion.pcaf import PCAF, MultiScalePCAF
from models.decoders.physics_decoder import PhysicsDecoder
from losses.physics_loss import PDEResidualLoss, ContrastiveThermalLoss


# -------------------------------------------------------------------
# Tiny test config
# -------------------------------------------------------------------

class SmokeCfg:
    """Tiny config for smoke testing — fits in <1 GB VRAM."""
    image_height   = 120
    image_width    = 160
    num_classes    = 2
    background     = 255
    num_temporal_frames = 4

    # Smaller dims to keep the test fast
    physics_hidden_dim = 32
    physics_out_dim    = 64
    decoder_dim        = 128   # must be ≥ 32 * num_heads
    pcaf_num_heads     = 4

    # Loss weights
    w_seg      = 1.0
    w_phy      = 0.1
    w_count    = 0.05
    w_contrast = 0.0

    # PDE params
    thermal_dt   = 0.1
    thermal_dx   = 1.0
    pde_smooth_w = 0.01
    pde_range_w  = 0.001

    contrastive_temp = 0.07
    bn_eps      = 1e-3
    bn_momentum = 0.1

    # Backbone stub channels (v1_tiny style: [96,192,384,768])
    # We use smaller values to save memory
    stub_channels = [64, 128, 256, 512]


cfg = SmokeCfg()
B  = 2
T  = cfg.num_temporal_frames
H  = cfg.image_height
W  = cfg.image_width


# -------------------------------------------------------------------
# Stub visual backbone
# -------------------------------------------------------------------

class StubBackbone(nn.Module):
    """
    Replaces the HiddenObjectv1 VMamba backbone with a lightweight CNN.

    Outputs 4 feature maps at strides [4, 8, 16, 32] with channels
    matching cfg.stub_channels.  This mimics the HiddenObjectv1 backbone output
    format without requiring mamba_ssm.
    """

    def __init__(self, channels):
        super().__init__()
        # Simple stride-2 convolutions to produce multi-scale features
        self.stages = nn.ModuleList()
        in_ch = 6  # RGB(3) + thermal(3) concatenated
        for out_ch in channels:
            self.stages.append(nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.SiLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.SiLU(inplace=True),
            ))
            in_ch = out_ch

    def forward(self, rgb, modal_x):
        """
        Args:
            rgb:     [B, 3, H, W]
            modal_x: [B, 3, H, W]  (thermal mean frame, 3-ch replicated)
        Returns:
            feats: list of [B, C_i, H/2^(i+2), W/2^(i+2)]
                   index 0 = finest (stride 4), index 3 = coarsest (stride 32)
        """
        x = torch.cat([rgb, modal_x], dim=1)   # [B, 6, H, W]
        feats = []
        for stage in self.stages:
            x = stage(x)
            feats.append(x)
        return feats   # list of 4 tensors


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------

def _rand(shape, device):
    return torch.randn(*shape, device=device)


def ok(name, t0=None):
    elapsed = f"  ({(time.perf_counter()-t0)*1000:.1f} ms)" if t0 else ""
    print(f"  [PASS] {name}{elapsed}")


def fail(name, err):
    print(f"  [FAIL] {name}: {err}")
    raise SystemExit(1)


# -------------------------------------------------------------------
# Individual module tests
# -------------------------------------------------------------------

def test_physics_encoder(device):
    print("\n[1] PhysicsEncoder")
    t0 = time.perf_counter()
    try:
        enc = PhysicsEncoder(
            hidden_dim=cfg.physics_hidden_dim,
            out_dim=cfg.physics_out_dim,
            num_temporal_frames=T,
        ).to(device)

        thermal_seq = _rand([B, T, H, W], device)
        rgb         = _rand([B, 3, H, W], device)

        alpha_map, k_map, f_phy = enc(thermal_seq, rgb)

        assert alpha_map.shape == (B, 1, H, W), f"alpha shape: {alpha_map.shape}"
        assert k_map.shape    == (B, 1, H, W), f"k shape: {k_map.shape}"
        assert f_phy.shape    == (B, cfg.physics_out_dim, H, W), f"f_phy shape: {f_phy.shape}"

        # Physics constraint: alpha and k must be strictly positive
        assert (alpha_map > 0).all(), "alpha_map contains non-positive values"
        assert (k_map     > 0).all(), "k_map contains non-positive values"

        n_params = sum(p.numel() for p in enc.parameters())
        ok(f"PhysicsEncoder — alpha{list(alpha_map.shape)}, k{list(k_map.shape)}, "
           f"f_phy{list(f_phy.shape)}  [{n_params/1e3:.1f}K params]", t0)
    except Exception as e:
        fail("PhysicsEncoder", e)
    return alpha_map, k_map, f_phy


def test_pde_loss(device):
    print("\n[2] PDEResidualLoss")
    t0 = time.perf_counter()
    try:
        loss_fn = PDEResidualLoss(
            dt=cfg.thermal_dt, dx=cfg.thermal_dx,
            smoothness_weight=cfg.pde_smooth_w,
            range_weight=cfg.pde_range_w,
        ).to(device)

        thermal_seq = _rand([B, T, H, W], device) * 5 + 20   # 15–25 °C
        alpha_map   = torch.abs(_rand([B, 1, H, W], device)) + 1e-6
        k_map       = torch.abs(_rand([B, 1, H, W], device)) + 1e-6
        T_amb       = torch.full([B, 1, 1, 1], 20.0, device=device)

        total_loss, loss_dict = loss_fn(thermal_seq, alpha_map, k_map, T_amb)

        assert total_loss.ndim == 0,    "PDE loss should be scalar"
        assert torch.isfinite(total_loss), f"PDE loss is not finite: {total_loss}"
        assert 'pde' in loss_dict,      "Missing 'pde' key in loss dict"

        # losses_dict values are already plain floats (.item() called internally)
        pde_val = loss_dict['pde']
        if hasattr(pde_val, 'item'):
            pde_val = pde_val.item()
        ok(f"PDEResidualLoss — total={total_loss.item():.5f}  "
           f"pde={pde_val:.5f}", t0)
    except Exception as e:
        fail("PDEResidualLoss", e)
    return total_loss


def test_pcaf(device):
    print("\n[3] PCAF")
    t0 = time.perf_counter()
    try:
        phy_dim    = cfg.physics_out_dim   # 64
        vis_dim    = cfg.stub_channels[0]  # 64
        fused_dim  = cfg.decoder_dim       # 128
        num_heads  = cfg.pcaf_num_heads    # 4

        pcaf = PCAF(
            physics_dim=phy_dim,
            vision_dim=vis_dim,
            fused_dim=fused_dim,
            num_heads=num_heads,
        ).to(device)

        f_phy  = _rand([B, phy_dim, H//4,  W//4],  device)
        f_mask = _rand([B, vis_dim, H//4,  W//4],  device)

        f_fused = pcaf(f_phy, f_mask)

        assert f_fused.shape == (B, fused_dim, H//4, W//4), \
            f"f_fused shape: {f_fused.shape}"
        assert torch.isfinite(f_fused).all(), "f_fused contains NaN/Inf"

        n_params = sum(p.numel() for p in pcaf.parameters())
        ok(f"PCAF — f_fused{list(f_fused.shape)}  [{n_params/1e3:.1f}K params]", t0)
    except Exception as e:
        fail("PCAF", e)


def test_multiscale_pcaf(device):
    print("\n[4] MultiScalePCAF")
    t0 = time.perf_counter()
    try:
        phy_dim   = cfg.physics_out_dim
        vis_dims  = cfg.stub_channels            # [64, 128, 256, 512]
        fused_dims = [cfg.decoder_dim] * 4       # [128, 128, 128, 128]

        ms_pcaf = MultiScalePCAF(
            physics_dim=phy_dim,
            vision_dims=vis_dims,
            fused_dims=fused_dims,
            num_heads=cfg.pcaf_num_heads,
        ).to(device)

        f_phy = _rand([B, phy_dim, H, W], device)

        # Coarse→fine vision features (strides 32, 16, 8, 4)
        # index 0 = coarsest [H/32, W/32], index 3 = finest [H/4, W/4]
        vis_feats = [
            _rand([B, vis_dims[i], H // (32 >> i), W // (32 >> i)], device)
            for i in range(4)
        ]

        fused = ms_pcaf(f_phy, vis_feats)

        assert len(fused) == 4
        for i, ff in enumerate(fused):
            expected_h = H // (32 >> i)
            expected_w = W // (32 >> i)
            assert ff.shape == (B, fused_dims[i], expected_h, expected_w), \
                f"fused[{i}] shape: {ff.shape}"

        ok(f"MultiScalePCAF — 4 scales fused, shapes {[list(ff.shape) for ff in fused]}", t0)
    except Exception as e:
        fail("MultiScalePCAF", e)
    return fused


def test_decoder(device):
    print("\n[5] PhysicsDecoder")
    t0 = time.perf_counter()
    try:
        phy_dim    = cfg.physics_out_dim
        fused_dims = [cfg.decoder_dim] * 4
        dec = PhysicsDecoder(
            in_channels_list=fused_dims,
            phy_dim=phy_dim,
            num_classes=cfg.num_classes,
            decoder_dim=cfg.decoder_dim,
            img_size=(H, W),
        ).to(device)

        # Coarse→fine fused features
        fused_feats = [
            _rand([B, fused_dims[i], H // (32 >> i), W // (32 >> i)], device)
            for i in range(4)
        ]
        f_phy = _rand([B, phy_dim, H, W], device)

        seg_out, count_out, alpha_vis, k_vis = dec(fused_feats, f_phy)

        assert seg_out.shape    == (B, cfg.num_classes, H, W), f"seg shape: {seg_out.shape}"
        assert count_out.shape  == (B, 1),                     f"count shape: {count_out.shape}"
        assert alpha_vis.shape  == (B, 1, H, W),               f"alpha_vis shape: {alpha_vis.shape}"
        assert k_vis.shape      == (B, 1, H, W),               f"k_vis shape: {k_vis.shape}"

        n_params = sum(p.numel() for p in dec.parameters())
        ok(f"PhysicsDecoder — seg{list(seg_out.shape)}, count{list(count_out.shape)}"
           f"  [{n_params/1e3:.1f}K params]", t0)
    except Exception as e:
        fail("PhysicsDecoder", e)


def test_full_pipeline(device):
    print("\n[6] Full pipeline (physics modules + StubBackbone)")
    t0 = time.perf_counter()
    try:
        # Build components
        enc = PhysicsEncoder(
            hidden_dim=cfg.physics_hidden_dim,
            out_dim=cfg.physics_out_dim,
            num_temporal_frames=T,
        ).to(device)

        backbone = StubBackbone(channels=cfg.stub_channels).to(device)

        # stub_channels is finest→coarsest; reversed() gives coarse→fine
        # (matching vis_feats_coarse_first ordering in the forward pass)
        ms_pcaf = MultiScalePCAF(
            physics_dim=cfg.physics_out_dim,
            vision_dims=list(reversed(cfg.stub_channels)),
            fused_dims=[cfg.decoder_dim] * 4,
            num_heads=cfg.pcaf_num_heads,
        ).to(device)

        decoder = PhysicsDecoder(
            in_channels_list=[cfg.decoder_dim] * 4,
            phy_dim=cfg.physics_out_dim,
            num_classes=cfg.num_classes,
            decoder_dim=cfg.decoder_dim,
            img_size=(H, W),
        ).to(device)

        loss_fn = nn.CrossEntropyLoss(ignore_index=cfg.background)
        pde_fn  = PDEResidualLoss(dt=cfg.thermal_dt, dx=cfg.thermal_dx).to(device)

        # ---- Fake inputs ----
        rgb         = _rand([B, 3, H, W],    device)
        thermal_seq = _rand([B, T, H, W],    device) * 5 + 20
        label       = torch.randint(0, 2, (B, H, W), device=device)
        count_gt    = torch.randint(1, 4,    (B, 1), device=device).float()
        T_amb       = torch.full([B, 1, 1, 1], 20.0, device=device)

        # ---- Forward ----
        # 2A
        alpha_map, k_map, f_phy = enc(thermal_seq, rgb)

        # Visual backbone
        thermal_frame = thermal_seq.mean(1, keepdim=True).expand(-1, 3, -1, -1)
        vis_feats = backbone(rgb, thermal_frame)   # list[4] finest→coarsest
        vis_feats_coarse_first = list(reversed(vis_feats))  # coarse→fine

        # 2B
        fused_feats = ms_pcaf(f_phy, vis_feats_coarse_first)

        # 2C
        seg_out, count_out, alpha_vis, k_vis = decoder(fused_feats, f_phy)

        # ---- Losses ----
        seg_loss = loss_fn(seg_out, label.long())
        pde_loss, _ = pde_fn(thermal_seq, alpha_map, k_map, T_amb)
        count_loss = F.l1_loss(count_out, count_gt)
        total = seg_loss + 0.1 * pde_loss + 0.05 * count_loss

        assert torch.isfinite(total), f"total loss is not finite: {total}"

        # ---- Backward ----
        total.backward()

        ok(f"Full pipeline — total_loss={total.item():.4f}  "
           f"(seg={seg_loss.item():.4f}, pde={pde_loss.item():.5f}, "
           f"count={count_loss.item():.4f})", t0)

        # Parameter count
        all_modules = [enc, backbone, ms_pcaf, decoder]
        total_params = sum(p.numel() for m in all_modules for p in m.parameters())
        print(f"         Total params: {total_params/1e6:.2f}M  "
              f"(excluding HiddenObjectv1 backbone)")

    except Exception as e:
        fail("Full pipeline", e)


def test_contrastive_loss(device):
    print("\n[7] ContrastiveThermalLoss")
    t0 = time.perf_counter()
    try:
        cl = ContrastiveThermalLoss(temperature=0.07).to(device)
        z1 = _rand([B, cfg.physics_out_dim], device)
        z2 = _rand([B, cfg.physics_out_dim], device)
        loss = cl(z1, z2)
        assert torch.isfinite(loss), f"contrastive loss is not finite: {loss}"
        ok(f"ContrastiveThermalLoss — loss={loss.item():.4f}", t0)
    except Exception as e:
        fail("ContrastiveThermalLoss", e)


def test_dataloader(device, data_dir):
    print(f"\n[8] ThermalSequenceDataset  (data_dir={data_dir})")
    t0 = time.perf_counter()
    try:
        # Build setting dict using the same keys as ThermalSequenceDataset.__init__
        setting = {
            'rgb_root':       os.path.join(data_dir, 'RGB'),
            'rgb_format':     '.png',
            'thermal_root':   os.path.join(data_dir, 'Thermal'),
            'thermal_format': '.npy',
            'gt_root':        os.path.join(data_dir, 'Label'),
            'gt_format':      '.png',
            'transform_gt':   False,
            'count_root':     os.path.join(data_dir, 'Counts'),
            'train_source':   os.path.join(data_dir, 'train.txt'),
            'eval_source':    os.path.join(data_dir, 'test.txt'),
            'class_names':    ['background', 'fruit'],
        }

        from dataloader.thermal_sequence_dataset import (
            ThermalSequenceDataset, ThermalSequenceValPre,
        )

        pre = ThermalSequenceValPre(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
        ds = ThermalSequenceDataset(
            setting=setting, split_name='val',  # 'val' reads from eval_source
            preprocess=pre, num_frames=T,
        )
        assert len(ds) > 0, "Dataset is empty"

        sample = ds[0]
        assert 'data'        in sample, "Missing 'data' key"
        assert 'thermal_seq' in sample, "Missing 'thermal_seq' key"
        assert 'label'       in sample, "Missing 'label' key"
        assert sample['data'].shape        == (3, H, W), \
            f"RGB shape: {sample['data'].shape}"
        assert sample['thermal_seq'].shape == (T, H, W), \
            f"Thermal shape: {sample['thermal_seq'].shape}"

        ok(f"ThermalSequenceDataset — {len(ds)} samples, "
           f"rgb{list(sample['data'].shape)}, "
           f"thermal{list(sample['thermal_seq'].shape)}", t0)

    except ImportError as e:
        print(f"  [SKIP] easydict not installed or module import failed: {e}")
    except FileNotFoundError:
        print(f"  [SKIP] data_dir not found: {data_dir}")
        print(f"         Run:  python tools/generate_synthetic_data.py --smoke-test")
    except Exception as e:
        fail("ThermalSequenceDataset", e)


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Smoke test for HiddenObject physics modules')
    parser.add_argument('--device', default=None,
                        help='cuda | cpu (default: auto-detect)')
    parser.add_argument('--data-dir', default='datasets/HiddenFruits_SmokeTest',
                        help='Path to synthetic dataset root '
                             '(generated by tools/generate_synthetic_data.py)')
    args = parser.parse_args()

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("=" * 60)
    print(f"  HiddenObject — Smoke Test")
    print(f"  Device : {device}")
    print(f"  Batch  : {B}  Frames: {T}  Spatial: {H}x{W}")
    print("=" * 60)

    test_physics_encoder(device)
    test_pde_loss(device)
    test_pcaf(device)
    test_multiscale_pcaf(device)
    test_decoder(device)
    test_full_pipeline(device)
    test_contrastive_loss(device)

    # Data loading test (only if data dir exists or --data-dir passed explicitly)
    data_dir = args.data_dir
    if os.path.isdir(data_dir) or args.data_dir != 'datasets/HiddenFruits_SmokeTest':
        test_dataloader(device, data_dir)
    else:
        print("\n[8] ThermalSequenceDataset  [SKIP — run generate_synthetic_data.py first]")

    print("\n" + "=" * 60)
    print("  All tests PASSED")
    print("=" * 60)


if __name__ == '__main__':
    main()
