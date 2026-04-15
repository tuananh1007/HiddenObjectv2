"""
TensorRT INT8 calibration data generator for Jetson deployment.

Reads KFuji validation samples (or any directory of RGB+thermal pairs) and
writes a calibration cache file that trtexec --int8 --calib= can consume.

Usage (on Jetson, after copying datasets):
    python jetson_calibrate.py \
        --onnx export/stub_v4_seed/model.onnx \
        --data-dir datasets/KFuji_HiddenFruits_Ellipse \
        --img-h 192 --img-w 256 \
        --num-frames 4 \
        --num-calib 100 \
        --out-cache trt_engines/calib.cache
"""

import argparse
import os
import struct
import hashlib

import numpy as np


# ---------------------------------------------------------------------------
# TensorRT calibrator (requires pycuda + tensorrt on Jetson)
# ---------------------------------------------------------------------------

def build_calibration_cache(onnx_path, data_dir, img_h, img_w, num_frames,
                             num_calib, out_cache):
    try:
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit  # noqa: F401
    except ImportError as e:
        raise ImportError(
            f'TensorRT/pycuda not found: {e}\n'
            'This script must run on Jetson with JetPack 5.x/6.x installed.'
        )

    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

    class KFujiCalibrator(trt.IInt8EntropyCalibrator2):
        def __init__(self, data_dir, img_h, img_w, num_frames, num_calib):
            super().__init__()
            self.img_h = img_h
            self.img_w = img_w
            self.num_frames = num_frames

            # Collect RGB file list
            rgb_dir = os.path.join(data_dir, 'RGB')
            if not os.path.isdir(rgb_dir):
                rgb_dir = data_dir
            self.rgb_files = sorted([
                os.path.join(rgb_dir, f)
                for f in os.listdir(rgb_dir)
                if f.lower().endswith(('.png', '.jpg', '.jpeg'))
            ])[:num_calib]

            therm_dir = os.path.join(data_dir, 'Thermal')
            self.therm_files = sorted([
                os.path.join(therm_dir, f)
                for f in os.listdir(therm_dir)
                if f.endswith('.npy')
            ])[:num_calib] if os.path.isdir(therm_dir) else []

            self.index = 0
            rgb_size   = num_calib * 3 * img_h * img_w * 4
            therm_size = num_calib * num_frames * img_h * img_w * 4
            self.d_rgb   = cuda.mem_alloc(rgb_size   // num_calib)
            self.d_therm = cuda.mem_alloc(therm_size // num_calib)

        def _load_rgb(self, path):
            from PIL import Image
            img = Image.open(path).convert('RGB').resize(
                (self.img_w, self.img_h), Image.BILINEAR)
            arr = np.array(img, dtype=np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            arr = (arr - mean) / std
            return arr.transpose(2, 0, 1)  # [3, H, W]

        def _load_therm(self, idx):
            if idx < len(self.therm_files):
                seq = np.load(self.therm_files[idx]).astype(np.float32)
                # seq shape: [T, H, W] or [H, W, T] — normalise to [T, H, W]
                if seq.ndim == 2:
                    seq = seq[None]
                if seq.shape[-1] <= seq.shape[0]:  # [H, W, T] → [T, H, W]
                    seq = seq.transpose(2, 0, 1)
                if seq.shape[0] < self.num_frames:
                    seq = np.concatenate(
                        [seq] * (self.num_frames // seq.shape[0] + 1), axis=0
                    )[:self.num_frames]
                from PIL import Image
                frames = []
                for t in range(self.num_frames):
                    fr = Image.fromarray(seq[t]).resize(
                        (self.img_w, self.img_h), Image.BILINEAR)
                    frames.append(np.array(fr, dtype=np.float32))
                return np.stack(frames, axis=0)  # [T, H, W]
            else:
                # Fallback: random thermal-range data
                return np.random.uniform(20, 40, (self.num_frames, self.img_h, self.img_w)
                                        ).astype(np.float32)

        def get_batch_size(self):
            return 1

        def get_batch(self, names):
            if self.index >= len(self.rgb_files):
                return None
            rgb_arr   = self._load_rgb(self.rgb_files[self.index])[None]   # [1,3,H,W]
            therm_arr = self._load_therm(self.index)[None]                  # [1,T,H,W]
            cuda.memcpy_htod(self.d_rgb,   np.ascontiguousarray(rgb_arr))
            cuda.memcpy_htod(self.d_therm, np.ascontiguousarray(therm_arr))
            self.index += 1
            if self.index % 10 == 0:
                print(f'  Calibrating: {self.index}/{len(self.rgb_files)}')
            return [self.d_rgb, self.d_therm]

        def read_calibration_cache(self):
            if os.path.exists(out_cache):
                with open(out_cache, 'rb') as f:
                    return f.read()
            return None

        def write_calibration_cache(self, cache):
            with open(out_cache, 'wb') as f:
                f.write(cache)
            print(f'  Calibration cache written → {out_cache}')

    calibrator = KFujiCalibrator(data_dir, img_h, img_w, num_frames, num_calib)

    builder  = trt.Builder(TRT_LOGGER)
    network  = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser   = trt.OnnxParser(network, TRT_LOGGER)
    config   = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1 GB
    config.set_flag(trt.BuilderFlag.INT8)
    config.int8_calibrator = calibrator

    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(f'  Parse error: {parser.get_error(i)}')
            raise RuntimeError('ONNX parse failed')

    print(f'  Building INT8 engine from {onnx_path} ...')
    engine_bytes = builder.build_serialized_network(network, config)
    if engine_bytes is None:
        raise RuntimeError('TRT engine build failed')
    print('  INT8 engine built successfully.')
    return out_cache


# ---------------------------------------------------------------------------
# Simple numpy-only calibration cache writer (for when TRT is not available
# on the dev machine — generates a fake cache for testing pipeline only)
# ---------------------------------------------------------------------------

def build_fake_cache(onnx_path, out_cache):
    """Write a placeholder calibration cache (for CI / pipeline testing only)."""
    model_hash = hashlib.md5(open(onnx_path, 'rb').read()).hexdigest()
    header = f'TRT-8xxx-EntropyCalibration2\n{model_hash}\n'.encode()
    with open(out_cache, 'wb') as f:
        f.write(header)
    print(f'Placeholder calibration cache written → {out_cache}')
    print('(Replace with real cache from Jetson before building INT8 engine)')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description='Build TRT INT8 calibration cache')
    ap.add_argument('--onnx',       required=True)
    ap.add_argument('--data-dir',   default='datasets/KFuji_HiddenFruits_Ellipse')
    ap.add_argument('--img-h',      type=int, default=192)
    ap.add_argument('--img-w',      type=int, default=256)
    ap.add_argument('--num-frames', type=int, default=4)
    ap.add_argument('--num-calib',  type=int, default=100,
                    help='Number of calibration images (100 is sufficient for INT8)')
    ap.add_argument('--out-cache',  default='trt_engines/calib.cache')
    ap.add_argument('--fake',       action='store_true',
                    help='Write placeholder cache (for testing on non-Jetson machines)')
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out_cache)), exist_ok=True)

    if args.fake:
        build_fake_cache(args.onnx, args.out_cache)
        return

    build_calibration_cache(
        onnx_path=args.onnx,
        data_dir=args.data_dir,
        img_h=args.img_h,
        img_w=args.img_w,
        num_frames=args.num_frames,
        num_calib=args.num_calib,
        out_cache=args.out_cache,
    )


if __name__ == '__main__':
    main()
