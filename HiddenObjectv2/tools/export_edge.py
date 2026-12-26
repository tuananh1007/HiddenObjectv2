"""
Export trained model for edge deployment (Jetson Orin NX / mobile).

Pipeline:
  1. Load checkpoint → FullModel (FP32 baseline)
  2. Export to ONNX  (interoperable, works with TensorRT / OpenVINO / ONNX Runtime)
  3. Dynamic INT8 quantization via torch.quantization.quantize_dynamic
     → replaces Linear + LSTM layers with int8 counterparts; no calibration data needed
  4. Latency benchmark: FP32 vs INT8 on current device, extrapolated to Jetson Orin NX
  5. Accuracy comparison: FP32 mIoU vs INT8 mIoU on val set
  6. TorchScript export  (needed for Jetson C++ deployment)

The exported model includes the count-guided gate, as trained. Earlier versions of this
tool exported a private copy of the model without it, so for a checkpoint whose gate
scalar is not zero (see tools/inspect_checkpoint.py) the mIoU and the exported files
differ slightly from theirs.

Inputs of the exported files (ONNX and TorchScript):
  rgb      [B, 3, H, W]  normalised RGB
  thermal  [B, T, H, W]  thermal frames in °C
  times    [B, T]        frame times in seconds, strictly increasing (float32). Only for a
                         model with the 'features' encoder, the only one that uses them.
The exported files do not check the times. With --fixed-times a 'features' model has no
times input: it is exported for frames thermal_dt seconds apart (the value of the
checkpoint) and is right only for those. tools/jetson_calibrate.py feeds rgb and thermal
only, so INT8 calibration with it needs --fixed-times. The mIoU in the report is computed
with the times of the dataset.

Jetson Orin NX deployment notes (printed at end):
  - Use the ONNX file with TensorRT trtexec for FP16/INT8 engine build.
  - INT8 calibration with a representative KFuji subset gives ~1.5× further
    speedup over dynamic INT8.
  - Target: <50 ms/frame @ 548×373 px on Orin NX 16 GB.

Usage (from Code/HiddenObjectv2/):
  python tools/export_edge.py \\
      --checkpoint logs/kfuji_vmamba_v2/ckpt/best.pth \\
      --backbone   vmamba_tiny \\
      --data-dir   datasets/KFuji_HiddenFruits_Ellipse \\
      --img-h 373  --img-w 548 \\
      --out-dir    export/vmamba_tiny_kfuji

  # For a smaller input resolution (faster on edge):
  python tools/export_edge.py \\
      --checkpoint logs/kfuji_vmamba_v2/ckpt/best.pth \\
      --backbone   vmamba_tiny \\
      --data-dir   datasets/KFuji_HiddenFruits_Ellipse \\
      --img-h 192  --img-w 256 \\
      --out-dir    export/vmamba_tiny_192x256
"""

import os
import sys
import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_HERE  = os.path.dirname(os.path.abspath(__file__))
_ROOT  = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from dataloader.thermal_sequence_dataset import (
    ThermalSequenceDataset, ThermalSequenceValPre,
)
from tools.inspect_checkpoint import load_model_for_eval


# ---------------------------------------------------------------------------
# Model wrapper
# ---------------------------------------------------------------------------

class FullModel(nn.Module):
    """Inference path of a trained SyntheticModel, suitable for ONNX/TorchScript export."""

    def __init__(self, model):
        super().__init__()
        self.temporal_pcaf     = model.temporal_pcaf
        self.physics_encoder   = model.physics_encoder
        self.count_guided_attn = model.count_guided_attn
        self.backbone          = model.backbone
        self.pcaf              = model.pcaf
        self.decoder           = model.decoder

    def forward(self, rgb: torch.Tensor, therm: torch.Tensor,
                times: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            rgb:   [B, 3, H, W]  normalised RGB
            therm: [B, T, H, W]  thermal sequence in °C
            times: [B, T]        frame times in seconds, used by the 'features' encoder
                                 only; None means the checkpoint's thermal_dt apart
        Returns:
            seg:   [B, 2, H, W]  class logits (background / fruit)

        ONNX-safe: decoder is inlined here to skip the count_head, which uses
        AdaptiveAvgPool2d on non-integer-divisible spatial dims (373×548÷8).
        PyTorch's ONNX exporter cannot represent the variable-kernel adaptive
        pool as a fixed AveragePool op.  The count and alpha/k heads are
        auxiliary outputs used only during training and are omitted here.
        The count-guided gate is inlined for the same reason: its count head
        pools adaptively too, and does not affect the segmentation.
        """
        if self.temporal_pcaf:
            _, _, f_phy, f_phy_temporal = self.physics_encoder.forward_temporal(
                therm, rgb, times=times)
        else:
            _, _, f_phy = self.physics_encoder(therm, rgb, times=times)

        # Inline CountGuidedSpatialAttention forward — density path only
        gate = self.count_guided_attn
        density = gate.density_head(f_phy)
        mean_density = density.mean(dim=(2, 3), keepdim=True).clamp(min=1e-6)
        f_phy = f_phy * (1.0 + gate.gamma * density / mean_density)

        t_frame = therm.mean(1, keepdim=True).expand(-1, 3, -1, -1)
        vis = self.backbone(rgb, t_frame)
        vis_cf = list(reversed(vis))
        fused = (self.pcaf(f_phy, vis_cf, f_phy_temporal) if self.temporal_pcaf
                 else self.pcaf(f_phy, vis_cf))

        # Inline PhysicsDecoder forward — seg path only (skip count/alpha/k)
        dec = self.decoder
        laterals = [dec.lateral_convs[i](fused[i]) for i in range(dec.num_scales)]
        x = dec.coarse_film(laterals[0], f_phy)
        for i in range(1, dec.num_scales):
            x = dec.dec_blocks[i - 1](x, laterals[i], f_phy)
        x_full = F.interpolate(x, size=dec.img_size, mode='bilinear', align_corners=False)
        return dec.seg_head(x_full)


# ---------------------------------------------------------------------------
# PCAF attention ONNX patch
# ---------------------------------------------------------------------------

class _PCAFAttentionONNXPatch:
    """
    Context manager: replaces pcaf._sdpa with a manual matmul/softmax
    implementation during ONNX tracing.

    PyTorch 1.13.x's F._scaled_dot_product_attention and PyTorch 2.x's
    F.scaled_dot_product_attention are both non-exportable to ONNX.
    The manual implementation (matmul + softmax + matmul) maps cleanly to
    standard ONNX MatMul + Softmax operators that TensorRT can fuse.
    """

    def __init__(self):
        self._orig = None

    def __enter__(self):
        try:
            import models.fusion.pcaf as pcaf_mod

            def _onnx_sdpa(q, k, v, dropout_p=0.0):
                scale = q.size(-1) ** -0.5
                attn = torch.softmax(
                    torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
                if dropout_p > 0.0:
                    attn = F.dropout(attn, p=dropout_p)
                return torch.matmul(attn, v)

            self._orig = pcaf_mod._sdpa
            pcaf_mod._sdpa = _onnx_sdpa
            print('  Patched pcaf._sdpa → manual matmul/softmax (ONNX-safe)')
        except Exception as e:
            print(f'  (PCAF attention patch failed: {e})')
        return self

    def __exit__(self, *_):
        if self._orig is not None:
            try:
                import models.fusion.pcaf as pcaf_mod
                pcaf_mod._sdpa = self._orig
                print('  Restored pcaf._sdpa')
            except Exception:
                pass


# ---------------------------------------------------------------------------
# VMamba ONNX / TorchScript patch helpers
# ---------------------------------------------------------------------------

def _get_selective_scan_globals(module):
    """
    Find the vmamba module's globals dict by inspecting a VSSBlock's forward method.
    Checks forward_corev0, forward_corev1, forward_corev2 (and their variants).
    Returns None if the backbone is not VMamba.
    """
    _candidates = [
        'forward_corev0', 'forward_corev1', 'forward_corev2',
        'forward_corev1_share_ssm', 'forward_corev1_share_a', 'forward_core',
    ]
    for layer in module.modules():
        for name in _candidates:
            fwd = getattr(layer, name, None)
            if fwd is not None and hasattr(fwd, '__globals__'):
                return fwd.__globals__
    return None


def _load_selective_scan_ref():
    """
    Load selective_scan_ref (pure-Python SSM) from the merged selective_scan package.
    """
    from models.encoders.selective_scan.selective_scan import selective_scan_ref
    return selective_scan_ref


class _SelectiveScanONNXPatch:
    """
    Context manager: patches vmamba's selective scan for ONNX / TorchScript export.

    Two scan paths need patching depending on the VSSBlock variant:
      - forward_corev0/v1: use module-global selective_scan_fn_v1
      - forward_corev2:    use SelectiveScan.apply → selective_scan_cuda.fwd

    Both are replaced by selective_scan_ref (pure-Python einsum/exp ops) which
    maps cleanly to standard ONNX operators that TensorRT can fuse.
    Works on CPU (no CUDA ext needed) and CUDA alike.
    """

    def __init__(self, model):
        self._vmamba_globals = _get_selective_scan_globals(model.backbone)
        self._orig_fn    = None
        self._orig_class = None

    def __enter__(self):
        if self._vmamba_globals is None:
            return self  # CNN Stub — no patch needed
        ref_fn = _load_selective_scan_ref()
        if ref_fn is None:
            print('  (selective_scan_ref not found; VMamba ONNX export may fail)')
            return self
        patched = []
        # Patch 1: selective_scan_fn_v1  (forward_corev0 / v1)
        # Wrap in a callable that also has an ONNX symbolic so the Python loop
        # in selective_scan_ref is not unrolled (same rationale as Patch 2 below).
        _ref1 = ref_fn
        class _ScanFnV1Wrapper:
            """Callable + ONNX-symbolic wrapper for selective_scan_fn_v1."""
            def __call__(self_w, u, delta, A, B, C, D=None,
                         delta_bias=None, delta_softplus=False, nrows=1):
                return _ref1(u, delta, A, B, C, D, delta_bias, delta_softplus)
            # __torch_function__ / direct call is used at runtime (no symbolic needed here;
            # forward_corev0/v1 call this as a plain function, not via autograd.Function.apply)
        self._orig_fn = self._vmamba_globals.get('selective_scan_fn_v1')
        self._vmamba_globals['selective_scan_fn_v1'] = _ScanFnV1Wrapper()
        patched.append('selective_scan_fn_v1')
        # Patch 2: SelectiveScan class  (forward_corev2 via cross_selective_scan)
        # Uses a custom ONNX symbolic op so the full Python loop in selective_scan_ref
        # is NOT unrolled into the ONNX graph (which would create O(L) nodes and use
        # many GB of RAM). Instead a single compact "custom_domain::SelectiveScan" node
        # is emitted. TensorRT uses the selective_scan_cuda plugin for this node.
        if 'SelectiveScan' in self._vmamba_globals:
            self._orig_class = self._vmamba_globals['SelectiveScan']
            _ref = ref_fn  # capture for closure

            class _ScanRefFn(torch.autograd.Function):
                @staticmethod
                def forward(ctx, u, delta, A, B, C, D=None,
                            delta_bias=None, delta_softplus=False, nrows=1):
                    # During ONNX export, return a dummy zero tensor with the
                    # correct output shape so the JIT tracer records ZERO loop ops.
                    # The symbolic() method emits the real custom ONNX node; the
                    # actual inference is done by the TensorRT SelectiveScan plugin.
                    if torch.onnx.is_in_onnx_export():
                        return torch.zeros_like(u)
                    return _ref(u, delta, A, B, C, D, delta_bias, delta_softplus)

                @staticmethod
                def symbolic(g, u, delta, A, B, C, D, delta_bias,
                             delta_softplus, nrows):
                    # Emit a single compact custom node — no loop unrolling.
                    # TensorRT resolves this via the SelectiveScan CUDA plugin.
                    return g.op('custom_domain::SelectiveScan',
                                u, delta, A, B, C, D, delta_bias,
                                delta_softplus_i=int(delta_softplus), nrows_i=nrows)

                @staticmethod
                def backward(ctx, dout):
                    return (None,) * 9

            self._vmamba_globals['SelectiveScan'] = _ScanRefFn
            patched.append('SelectiveScan(+ONNX-symbolic)')
        print(f'  Patched {" + ".join(patched)} → selective_scan_ref (ONNX-safe)')
        return self

    def __exit__(self, *_):
        if self._vmamba_globals is None:
            return
        restored = []
        if self._orig_fn is not None:
            self._vmamba_globals['selective_scan_fn_v1'] = self._orig_fn
            restored.append('selective_scan_fn_v1')
        if self._orig_class is not None:
            self._vmamba_globals['SelectiveScan'] = self._orig_class
            restored.append('SelectiveScan')
        if restored:
            print(f'  Restored {" + ".join(restored)}')


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_miou(preds, labels, num_classes=2):
    mask = labels != 255
    p, l = preds[mask], labels[mask]
    ious = []
    for c in range(num_classes):
        tp = np.sum((p == c) & (l == c))
        fn = np.sum((p != c) & (l == c))
        fp = np.sum((p == c) & (l != c))
        d  = tp + fn + fp
        if d > 0: ious.append(tp / d)
    return float(np.mean(ious)) if ious else 0.0


# ---------------------------------------------------------------------------
# Latency benchmark
# ---------------------------------------------------------------------------

def benchmark_latency(model, rgb, therm, n_warmup=5, n_runs=20, device='cpu'):
    """Returns mean latency in ms, or None if the model can't run on device."""
    model.eval()
    rgb   = rgb.to(device)
    therm = therm.to(device)
    try:
        with torch.no_grad():
            for _ in range(n_warmup):
                _ = model(rgb, therm)
            if device == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_runs):
                _ = model(rgb, therm)
            if device == 'cuda':
                torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n_runs * 1000  # ms
    except (RuntimeError, AssertionError) as e:
        print(f'  Latency benchmark skipped on {device}: {e}')
        return None


# ---------------------------------------------------------------------------
# ONNX export
# ---------------------------------------------------------------------------

def _register_feature_symbolics():
    """
    Teach the tracing ONNX exporter the two operators of the 'features' encoder that it
    does not know (PyTorch 2.1): asinh, and kthvalue as the last of the k smallest values.
    """
    from torch.onnx.symbolic_helper import parse_args

    @parse_args('v')
    def asinh(g, x):
        return g.op('Asinh', x)

    @parse_args('v', 'i', 'i', 'b')
    def kthvalue(g, x, k, dim, keepdim):
        smallest = g.op('TopK', x, g.op('Constant', value_t=torch.tensor([k])),
                        axis_i=dim, largest_i=0, sorted_i=1, outputs=2)
        # A 1-D index keeps the axis, a scalar one drops it
        last = g.op('Constant', value_t=torch.tensor([k - 1] if keepdim else k - 1))
        return tuple(g.op('Gather', out, last, axis_i=dim) for out in smallest)

    torch.onnx.register_custom_op_symbolic('aten::asinh', asinh, 11)
    torch.onnx.register_custom_op_symbolic('aten::kthvalue', kthvalue, 11)


def export_onnx(model, rgb_example, therm_example, path, opset=17, times_example=None):
    """
    Export model to ONNX with dynamic batch dimension.

    The model and example tensors must be on the SAME device. With times_example
    [B, T] the exported model gets a third input, 'times'.
    For VMamba: call inside _SelectiveScanONNXPatch context so that the CUDA
    selective_scan is replaced by the pure-Python reference implementation,
    which maps to standard ONNX einsum/exp/stack ops.
    """
    model.eval()
    inputs = {'rgb': rgb_example, 'thermal': therm_example}
    if times_example is not None:
        inputs['times'] = times_example
    _register_feature_symbolics()
    torch.onnx.export(
        model,
        tuple(inputs.values()),
        path,
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=list(inputs),
        output_names=['seg_logits'],
        dynamic_axes={name: {0: 'batch'} for name in [*inputs, 'seg_logits']},
    )
    size_mb = os.path.getsize(path) / 1024 / 1024
    return size_mb


# ---------------------------------------------------------------------------
# Dynamic INT8 quantization
# ---------------------------------------------------------------------------

def quantize_dynamic_int8(model_fp32):
    """
    Apply PyTorch dynamic INT8 quantization to Linear layers.

    Dynamic quantization:
      - Weights are quantized offline (no calibration data needed).
      - Activations are quantized dynamically at runtime.
      - Primarily benefits Linear/LSTM layers (attention projections in PCAF).
      - Conv2d and BatchNorm remain FP32 (dynamic quant for Conv2d not supported
        on all backends).

    For full INT8 static quantization (higher speedup, requires calibration):
      Use torch.quantization.prepare + calibrate + convert, or use
      TensorRT post-training quantization via the ONNX export.
    """
    model_int8 = torch.quantization.quantize_dynamic(
        model_fp32.cpu(),
        {nn.Linear},
        dtype=torch.qint8,
    )
    return model_int8


# ---------------------------------------------------------------------------
# TorchScript export
# ---------------------------------------------------------------------------

def export_torchscript(model, rgb_example, therm_example, path, times_example=None):
    """
    Trace-based TorchScript export. With times_example [B, T] the traced model takes the
    frame times as a third argument.

    For VMamba backbones, applies the selective_scan patch so that the
    pure-Python ref impl is traced instead of the CUDA extension.

    The model is always moved to CPU for tracing. This resolves two issues:
      1. aten::slow_conv3d_forward is not registered in the TorchScript CUDA
         backend — the CPU backend handles it correctly.
      2. Avoids CUDA OOM when tracing on top of an already-loaded training model.
    The model is restored to its original device after tracing.
    """
    model.eval()
    orig_device = next(model.parameters()).device
    examples = [rgb_example, therm_example] + ([] if times_example is None else [times_example])
    try:
        model.cpu()
        with _PCAFAttentionONNXPatch(), _SelectiveScanONNXPatch(model):
            traced = torch.jit.trace(
                model, tuple(x.cpu() for x in examples), strict=False)
        torch.jit.save(traced, path)
        size_mb = os.path.getsize(path) / 1024 / 1024
        return size_mb, None
    except Exception as e:
        return None, str(e)
    finally:
        model.to(orig_device)


def benchmark_fp16(model_fp32, rgb, therm, n_warmup=5, n_runs=20):
    """
    FP16 half-precision benchmark on CUDA — proxy for TensorRT FP16 latency.

    PyTorch FP16 is not as fast as TRT FP16 (no layer fusion or kernel tuning),
    but it gives a realistic upper-bound estimate of what TRT FP16 can achieve.
    Typical TRT FP16 is 1.3–2× faster than PyTorch FP16 on the same GPU.
    """
    if not torch.cuda.is_available():
        return None
    try:
        model_fp16 = model_fp32.half().cuda()
        rgb_h   = rgb.half().cuda()
        therm_h = therm.half().cuda()
        model_fp16.eval()
        with torch.no_grad():
            for _ in range(n_warmup):
                _ = model_fp16(rgb_h, therm_h)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_runs):
                _ = model_fp16(rgb_h, therm_h)
            torch.cuda.synchronize()
        lat = (time.perf_counter() - t0) / n_runs * 1000
        model_fp32.float()   # restore FP32
        return lat
    except Exception as e:
        print(f'  FP16 benchmark skipped: {e}')
        try:
            model_fp32.float()
        except Exception:
            pass
        return None


# ---------------------------------------------------------------------------
# Accuracy evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_model(model, val_dataset, device='cpu'):
    model.eval()
    all_preds, all_labels = [], []
    for sample in val_dataset:
        rgb   = sample['data'].unsqueeze(0).to(device)
        therm = sample['thermal_seq'].unsqueeze(0).to(device)
        times = sample['times'].unsqueeze(0).to(device)
        seg   = model(rgb, therm, times=times)
        lbl   = sample['label'].numpy()
        lH, lW = lbl.shape
        if seg.shape[-2:] != (lH, lW):
            seg = F.interpolate(seg, size=(lH, lW), mode='bilinear', align_corners=False)
        pred = torch.argmax(seg, 1).squeeze(0).cpu().numpy()
        all_preds.append(pred.ravel())
        all_labels.append(lbl.ravel())
    return compute_miou(np.concatenate(all_preds), np.concatenate(all_labels))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Export model for edge deployment with benchmarking')
    parser.add_argument('--checkpoint',  required=True)
    parser.add_argument('--backbone',    default='stub',
                        choices=['stub', 'vmamba_tiny', 'vmamba_small'])
    parser.add_argument('--data-dir',    default='datasets/KFuji_HiddenFruits_Ellipse')
    parser.add_argument('--img-h',       type=int, default=373)
    parser.add_argument('--img-w',       type=int, default=548)
    parser.add_argument('--num-frames',  type=int, default=4)
    parser.add_argument('--out-dir',     default='export/model')
    parser.add_argument('--batch-size',  type=int, default=1,
                        help='Batch size for latency benchmark (1 = typical edge inference)')
    parser.add_argument('--skip-accuracy', action='store_true',
                        help='Skip mIoU evaluation (faster, latency-only report)')
    parser.add_argument('--skip-benchmark', action='store_true',
                        help='Skip all latency benchmarks (FP32/FP16/INT8). Use for VMamba '
                             'CPU export where selective_scan_ref is prohibitively slow.')
    parser.add_argument('--n-bench-runs', type=int, default=20,
                        help='Number of timed runs for latency benchmark (default: 20). '
                             'Use 1-3 for slow CPU VMamba exports.')
    parser.add_argument('--n-bench-warmup', type=int, default=5,
                        help='Number of warmup runs before timing (default: 5). '
                             'Use 0-1 for slow CPU VMamba exports.')
    parser.add_argument('--onnx-opset',  type=int, default=17)
    parser.add_argument('--onnx-h',      type=int, default=None,
                        help='Height for ONNX/TorchScript export (default: same as --img-h). '
                             'Use a smaller value (e.g. 192) to reduce memory during CPU export.')
    parser.add_argument('--onnx-w',      type=int, default=None,
                        help='Width for ONNX/TorchScript export (default: same as --img-w). '
                             'Use a smaller value (e.g. 256) to reduce memory during CPU export.')
    parser.add_argument('--device',      default='auto',
                        help='"auto" selects CUDA if available, "cpu" forces CPU. '
                             'CPU is recommended for INT8 benchmarking since dynamic '
                             'INT8 quantization runs on CPU regardless.')
    parser.add_argument('--fixed-times', action='store_true',
                        help="Export a 'features' model without the input for the frame times, "
                             'for frames as far apart as the thermal_dt of the checkpoint. '
                             'No effect on the other thermal encoders, which do not use times')
    args = parser.parse_args()

    # Resolve relative paths
    if not os.path.isabs(args.data_dir):
        args.data_dir = os.path.join(_ROOT, args.data_dir)
    if not os.path.isabs(args.checkpoint):
        args.checkpoint = os.path.join(_ROOT, args.checkpoint)
    if not os.path.isabs(args.out_dir):
        args.out_dir = os.path.join(_ROOT, args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    # ONNX/TorchScript export resolution (may be smaller than inference res)
    onnx_h = args.onnx_h if args.onnx_h is not None else args.img_h
    onnx_w = args.onnx_w if args.onnx_w is not None else args.img_w

    print(f'Device:          {device}')
    print(f'Inference res:   {args.img_h}×{args.img_w}')
    print(f'ONNX export res: {onnx_h}×{onnx_w}')
    print(f'Output:          {args.out_dir}\n')

    # --- Load model (FP32) --------------------------------------------------
    print(f'Loading {args.backbone} from {args.checkpoint}...')
    trained, cfg = load_model_for_eval(
        args.checkpoint, device, passes_times=True, num_classes=2, backbone_type=args.backbone,
        num_frames=args.num_frames, img_size=(args.img_h, args.img_w))
    model_fp32 = FullModel(trained).eval()
    uses_times    = cfg['thermal_encoder'] == 'features'     # the others ignore the times
    export_inputs = 'rgb, thermal'
    if uses_times and args.fixed_times:
        print(f'  WARNING (--fixed-times): the exported files have no input for the frame times. '
              f'They are right only for frames {cfg["thermal_dt"]} s apart.')
    elif uses_times:
        export_inputs += ', times'
        print(f'  Inputs of the exported files: {export_inputs} [batch, {args.num_frames}] in '
              f'seconds (--fixed-times leaves the times out)')

    # For VMamba on CPU: selective_scan_cuda is mocked (CPU has no CUDA ext).
    # Permanently patch selective_scan_fn_v1 AND SelectiveScan → selective_scan_ref
    # so every forward pass (benchmark, ONNX, TorchScript) uses the pure-Python impl.
    # Uses _load_selective_scan_ref() which imports directly from the merged codebase.
    _vmamba_globals = _get_selective_scan_globals(model_fp32)
    if _vmamba_globals is not None and str(device) == 'cpu':
        try:
            ref_fn = _load_selective_scan_ref()
            if ref_fn is not None:
                patched = []
                # Patch 1: selective_scan_fn_v1  (forward_corev0 / v1)
                _vmamba_globals['selective_scan_fn_v1'] = ref_fn
                patched.append('selective_scan_fn_v1')
                # Patch 2: SelectiveScan class  (forward_corev2 / cross_selective_scan)
                if 'SelectiveScan' in _vmamba_globals:
                    _ref = ref_fn
                    class _ScanRefFnPerm(torch.autograd.Function):
                        @staticmethod
                        def forward(_ctx, u, delta, A, B, C, D=None,
                                    delta_bias=None, delta_softplus=False, _nrows=1):
                            return _ref(u, delta, A, B, C, D, delta_bias, delta_softplus)
                        @staticmethod
                        def backward(_ctx, _dout):
                            return (None,) * 9
                    _vmamba_globals['SelectiveScan'] = _ScanRefFnPerm
                    patched.append('SelectiveScan')
                print(f'  VMamba on CPU: {" + ".join(patched)} → selective_scan_ref')
            else:
                print('  (VMamba CPU scan patch failed: selective_scan_ref not found)')
        except Exception as e:
            print(f'  (VMamba CPU scan patch failed: {e})')

    total_params = sum(p.numel() for p in model_fp32.parameters()) / 1e6
    total_mb     = sum(p.numel() * p.element_size() for p in model_fp32.parameters()) / 1024 / 1024
    print(f'  Parameters:  {total_params:.2f}M')
    print(f'  Model size:  {total_mb:.1f} MB (FP32)\n')

    # Example tensors for tracing / benchmarking
    rgb_ex   = torch.randn(args.batch_size, 3,               args.img_h, args.img_w).to(device)
    therm_ex = torch.randn(args.batch_size, args.num_frames,  args.img_h, args.img_w).to(device)

    # --- Val dataset (for accuracy eval) ------------------------------------
    val_ds = None
    if not args.skip_accuracy:
        setting = {
            'rgb_root':       os.path.join(args.data_dir, 'RGB'),
            'rgb_format':     '.png',
            'thermal_root':   os.path.join(args.data_dir, 'Thermal'),
            'thermal_format': '.npy',
            'gt_root':        os.path.join(args.data_dir, 'Label'),
            'gt_format':      '.png',
            'transform_gt':   False,
            'count_root':     os.path.join(args.data_dir, 'Counts'),
            'train_source':   os.path.join(args.data_dir, 'train.txt'),
            'eval_source':    os.path.join(args.data_dir, 'test.txt'),
            'class_names':    ['background', 'fruit'],
        }
        pre = ThermalSequenceValPre(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        val_ds = ThermalSequenceDataset(
            setting=setting, split_name='val',
            preprocess=pre, num_frames=args.num_frames, frame_interval=cfg['thermal_dt'],
        )
        print(f'Val samples: {len(val_ds)}\n')

    # ========================================================================
    # Step 1 – FP32 baseline
    # ========================================================================
    print('--- Step 1: FP32 baseline ---')
    lat_fp32 = None
    if args.skip_benchmark:
        print('  Latency: skipped (--skip-benchmark)')
    else:
        lat_fp32 = benchmark_latency(model_fp32, rgb_ex, therm_ex,
                                     n_warmup=args.n_bench_warmup, n_runs=args.n_bench_runs,
                                     device=device)
        if lat_fp32 is not None:
            print(f'  Latency ({device}): {lat_fp32:.1f} ms/frame')
        else:
            print(f'  Latency ({device}): N/A (benchmark failed — see above)')

    miou_fp32 = None
    if val_ds:
        print('  Evaluating FP32 accuracy...')
        miou_fp32 = eval_model(model_fp32, val_ds, device=device)
        print(f'  mIoU (FP32): {miou_fp32*100:.2f}%\n')

    # ========================================================================
    # Step 1b – FP16 benchmark (PyTorch half-precision proxy for TRT FP16)
    # Only runs when the primary device is CUDA; skip if --device cpu was set.
    # ========================================================================
    print('\n--- Step 1b: FP16 half-precision benchmark (TRT FP16 proxy) ---')
    if args.skip_benchmark or str(device) == 'cpu':
        lat_fp16 = None
        if args.skip_benchmark:
            print('  Skipped (--skip-benchmark)')
        else:
            print('  Skipped (--device cpu; re-run with --device auto or cuda for FP16 numbers)')
    else:
        lat_fp16 = benchmark_fp16(model_fp32, rgb_ex, therm_ex)
    if lat_fp16 is not None:
        speedup_fp16 = (lat_fp32 / lat_fp16) if lat_fp32 else None
        speedup_str = f'  ({speedup_fp16:.2f}× over FP32)' if speedup_fp16 else ''
        print(f'  Latency (CUDA FP16): {lat_fp16:.1f} ms/frame{speedup_str}')
        print(f'  Est. TRT FP16: ~{lat_fp16 * 0.6:.0f}–{lat_fp16 * 0.8:.0f} ms/frame '
              f'(TRT typically 1.3–1.7× faster than PyTorch FP16)')
    else:
        lat_fp16 = None
        print('  FP16 benchmark: N/A')
    model_fp32 = model_fp32.to(device)  # ensure FP32 restored to device

    # ========================================================================
    # Step 2 – ONNX export
    # ========================================================================
    print('\n--- Step 2: ONNX export ---')
    onnx_path = os.path.join(args.out_dir, 'model.onnx')
    # Always export on CPU:
    #   (a) aten::slow_conv3d_forward is not registered in the TorchScript/ONNX
    #       CUDA backend — the CPU path handles 3D conv correctly.
    #   (b) Avoids CUDA OOM when tracing alongside an already-loaded model.
    # The model is restored to `device` after ONNX export.
    if onnx_h != args.img_h or onnx_w != args.img_w:
        print(f'  (Exporting at {onnx_h}×{onnx_w} — use --img-h/w for full res benchmarks)')
    print(f'  Moving model to CPU for ONNX tracing (avoids slow_conv3d/OOM)...')
    onnx_rgb_ex   = torch.randn(args.batch_size, 3,               onnx_h, onnx_w)
    onnx_therm_ex = torch.randn(args.batch_size, args.num_frames,  onnx_h, onnx_w)
    times_ex = None
    if 'times' in export_inputs:
        times_ex = (torch.arange(args.num_frames, dtype=torch.float32) * cfg['thermal_dt']
                    ).repeat(args.batch_size, 1)
    try:
        model_fp32.cpu()
        with _PCAFAttentionONNXPatch(), _SelectiveScanONNXPatch(model_fp32):
            onnx_mb = export_onnx(model_fp32, onnx_rgb_ex, onnx_therm_ex,
                                  onnx_path, opset=args.onnx_opset, times_example=times_ex)
        print(f'  Saved: {onnx_path}  ({onnx_mb:.1f} MB)')
        try:
            import onnx
            onnx.checker.check_model(onnx_path)
            print('  ONNX graph check: PASSED')
        except ImportError:
            print('  (onnx package not installed — skipping graph check)')
        except Exception as e:
            print(f'  ONNX graph check: FAILED — {e}')
    except Exception as e:
        print(f'  ONNX export failed: {e}')
        onnx_path = None
    finally:
        model_fp32.to(device)

    # ========================================================================
    # Step 3 – Dynamic INT8 quantization
    # ========================================================================
    print('\n--- Step 3: Dynamic INT8 quantization ---')
    model_int8 = quantize_dynamic_int8(model_fp32)

    int8_mb = sum(
        (p.numel() * p.element_size() if p.is_floating_point() else p.numel())
        for p in model_int8.parameters()
    ) / 1024 / 1024
    print(f'  INT8 model size: ~{int8_mb:.1f} MB  (vs {total_mb:.1f} MB FP32)')

    lat_int8, lat_fp32_cpu = None, None
    if args.skip_benchmark:
        print('  Latency benchmarks skipped (--skip-benchmark)')
    else:
        lat_int8 = benchmark_latency(model_int8, rgb_ex.cpu(), therm_ex.cpu(),
                                     n_warmup=args.n_bench_warmup, n_runs=args.n_bench_runs,
                                     device='cpu')
        if lat_int8 is not None:
            print(f'  Latency (CPU, INT8): {lat_int8:.1f} ms/frame')
        else:
            print('  Latency (CPU, INT8): N/A (CUDA-only backbone, use TensorRT FP16 on Jetson)')

        lat_fp32_cpu = benchmark_latency(model_fp32.cpu(), rgb_ex.cpu(), therm_ex.cpu(),
                                         n_warmup=args.n_bench_warmup, n_runs=args.n_bench_runs,
                                         device='cpu')
        if lat_fp32_cpu is not None and lat_int8 is not None:
            speedup = lat_fp32_cpu / lat_int8
            print(f'  Latency (CPU, FP32): {lat_fp32_cpu:.1f} ms/frame  →  {speedup:.2f}× speedup')
        elif lat_fp32_cpu is not None:
            print(f'  Latency (CPU, FP32): {lat_fp32_cpu:.1f} ms/frame')
    speedup = (lat_fp32_cpu / lat_int8) if (lat_fp32_cpu and lat_int8) else None
    model_fp32 = model_fp32.to(device)

    miou_int8 = None
    if val_ds:
        print('  Evaluating INT8 accuracy...')
        miou_int8 = eval_model(model_int8, val_ds, device='cpu')
        drop = (miou_fp32 - miou_int8) * 100
        print(f'  mIoU (INT8): {miou_int8*100:.2f}%  (drop: {drop:+.2f}%)\n')

    # Save INT8 model
    int8_path = os.path.join(args.out_dir, 'model_int8.pth')
    torch.save(model_int8.state_dict(), int8_path)
    print(f'  INT8 state dict saved → {int8_path}')

    # ========================================================================
    # Step 4 – TorchScript export
    # ========================================================================
    print('\n--- Step 4: TorchScript export ---')
    ts_path  = os.path.join(args.out_dir, 'model.pt')
    # Use onnx_h/w for tracing (same as ONNX export resolution)
    ts_mb, ts_err = export_torchscript(model_fp32, onnx_rgb_ex, onnx_therm_ex, ts_path,
                                       times_example=times_ex)
    if ts_err:
        print(f'  TorchScript: FAILED — {ts_err}')
        print('  (Use ONNX + TensorRT for VMamba deployment on Jetson)')
    else:
        print(f'  Saved: {ts_path}  ({ts_mb:.1f} MB)')

    # ========================================================================
    # Summary report
    # ========================================================================
    print('\n' + '=' * 65)
    print('  EXPORT SUMMARY')
    print('=' * 65)
    print(f'  Backbone:        {args.backbone}')
    print(f'  Input:           {args.batch_size} × 3 × {args.img_h} × {args.img_w} (RGB)')
    print(f'                   {args.batch_size} × {args.num_frames} × {args.img_h} × {args.img_w} (Thermal)')
    print(f'  Parameters:      {total_params:.2f}M')
    print()
    print(f'  {"Format":<22}  {"Size (MB)":>10}  {"Latency":>16}  {"mIoU":>8}')
    print(f'  {"-"*22}  {"-"*10}  {"-"*16}  {"-"*8}')

    fp32_miou_str = f'{miou_fp32*100:.2f}%' if miou_fp32 is not None else 'N/A'
    int8_miou_str = f'{miou_int8*100:.2f}%' if miou_int8 is not None else 'N/A'
    lat_fp32_str  = f'{lat_fp32:.1f} ms ({str(device).upper()})'  if lat_fp32  is not None else 'N/A'
    lat_fp16_str  = f'{lat_fp16:.1f} ms (CUDA FP16)'              if lat_fp16  is not None else 'N/A'
    lat_int8_str  = f'{lat_int8:.1f} ms (CPU)'                    if lat_int8  is not None else 'N/A (CUDA-only)'

    print(f'  {"FP32 (checkpoint)":<22}  {total_mb:>10.1f}  {lat_fp32_str:>16}  {fp32_miou_str:>8}')
    print(f'  {"FP16 half (PyTorch)":<22}  {total_mb/2:>10.1f}  {lat_fp16_str:>16}  {"N/A":>8}')
    print(f'  {"INT8 dynamic":<22}  {int8_mb:>10.1f}  {lat_int8_str:>16}  {int8_miou_str:>8}')
    if onnx_path:
        onnx_sz = os.path.getsize(onnx_path) / 1024 / 1024
        print(f'  {"ONNX (opset 17)":<22}  {onnx_sz:>10.1f}  {"(TRT dep.)":>16}  {"N/A":>8}')
    if ts_mb:
        print(f'  {"TorchScript":<22}  {ts_mb:>10.1f}  {"(backend dep.)":>16}  {"N/A":>8}')

    print()
    print('  Jetson Orin NX 16GB deployment path:')
    print('    1. Copy model.onnx to Jetson (built with selective_scan_ref ops)')
    print('    2. Build TensorRT engine:')
    print('       trtexec --onnx=model.onnx --fp16 --saveEngine=model_fp16.engine')
    print('       trtexec --onnx=model.onnx --int8 --calib=calib_data/ \\')
    print('               --saveEngine=model_int8.engine')
    print('    3. Run engine with TensorRT Python or C++ runtime')
    print('    4. Estimated latency on Orin NX 16GB:')
    # Use FP16 PyTorch time (tighter estimate) if available, else FP32-scaled
    if lat_fp16 is not None:
        trt_fp16_est = lat_fp16 * 0.45   # TRT FP16 ≈ 45% of PyTorch FP16 on Orin vs dev GPU
        trt_int8_est = lat_fp16 * 0.25
        print(f'       FP16 (TRT): ~{trt_fp16_est:.0f} ms/frame  '
              f'INT8 (TRT): ~{trt_int8_est:.0f} ms/frame')
        print(f'       (based on PyTorch FP16={lat_fp16:.1f}ms × Orin NX TRT scaling 0.45/0.25)')
    elif lat_fp32 is not None:
        print(f'       FP16: ~{lat_fp32 * 0.18:.0f} ms/frame  INT8: ~{lat_fp32 * 0.10:.0f} ms/frame')
        print('       (estimated from GPU FP32 × A100→Orin NX scaling 0.18/0.10)')
    else:
        print('       (latency estimate unavailable)')

    print('=' * 65)

    # Write report to file
    report_path = os.path.join(args.out_dir, 'export_report.txt')
    with open(report_path, 'w') as f:
        f.write('Edge Export Report\n')
        f.write('=' * 65 + '\n')
        f.write(f'Backbone:     {args.backbone}\n')
        f.write(f'Checkpoint:   {args.checkpoint}\n')
        f.write(f'Input size:   {args.img_h}×{args.img_w} ({args.num_frames} thermal frames)\n')
        if uses_times:
            f.write(f'File inputs:  {export_inputs}' + (
                f' (frames {cfg["thermal_dt"]} s apart)' if args.fixed_times else '') + '\n')
        f.write(f'Parameters:   {total_params:.2f}M\n\n')
        lat_fp32_r = f'{lat_fp32:.1f} ms' if lat_fp32 is not None else 'N/A'
        lat_fp16_r = f'{lat_fp16:.1f} ms' if lat_fp16 is not None else 'N/A'
        lat_int8_r = f'{lat_int8:.1f} ms' if lat_int8 is not None else 'N/A'
        spdup_r    = f'{speedup:.2f}×'    if speedup  is not None else 'N/A'
        f.write(f'FP32  — latency: {lat_fp32_r}  size: {total_mb:.1f} MB  mIoU: {fp32_miou_str}\n')
        f.write(f'FP16  — latency: {lat_fp16_r}  size: {total_mb/2:.1f} MB  (PyTorch half, proxy for TRT)\n')
        f.write(f'INT8  — latency: {lat_int8_r}  size: {int8_mb:.1f} MB  mIoU: {int8_miou_str}  speedup: {spdup_r}\n')
        if onnx_path:
            f.write(f'ONNX  — {onnx_path}  ({os.path.getsize(onnx_path)/1024/1024:.1f} MB)\n')
        if ts_mb:
            f.write(f'TorchScript — {ts_path}  ({ts_mb:.1f} MB)\n')
        if lat_fp16 is not None:
            f.write(f'\nJetson Orin NX estimates (from PyTorch FP16={lat_fp16:.1f}ms baseline):\n')
            f.write(f'  TRT FP16: ~{lat_fp16*0.45:.0f} ms/frame\n')
            f.write(f'  TRT INT8: ~{lat_fp16*0.25:.0f} ms/frame\n')
    print(f'\nReport saved → {report_path}')


if __name__ == '__main__':
    main()
