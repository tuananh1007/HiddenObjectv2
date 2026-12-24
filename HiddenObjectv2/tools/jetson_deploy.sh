#!/usr/bin/env bash
# =============================================================================
#  Jetson Orin NX — TensorRT Engine Build + Latency Profiling
#
#  Prerequisites (on Jetson):
#    - JetPack 5.x or 6.x  (TensorRT 8.x / 10.x)
#    - Python 3.8+  with numpy, Pillow, torch (Jetson wheel)
#    - onnxruntime-gpu  (optional, for ONNX Runtime baseline)
#    - ONNX model exported on dev machine with export_edge.py --onnx-h 192 --onnx-w 256
#
#  Usage (copy the model from the code root, HiddenObjectv2/; run the script on the Jetson):
#    scp export/stub_v4_seed/model.onnx jetson:/home/user/kfuji/
#    ssh jetson
#    chmod +x jetson_deploy.sh
#    ./jetson_deploy.sh --model /home/user/kfuji/model.onnx --backbone stub
#  INT8 calibration (--calib-dir) also needs jetson_calibrate.py in the same folder.
#  PYTHON sets the interpreter (default: python3, the name JetPack installs).
# =============================================================================
set -euo pipefail

PY="${PYTHON:-python3}"

# --------------------------------------------------------------------------
# Defaults
# --------------------------------------------------------------------------
ONNX_PATH=""
BACKBONE="stub"           # stub | vmamba_tiny
OUT_DIR="$(pwd)/trt_engines"
IMG_H=192
IMG_W=256
NUM_FRAMES=4
BATCH=1
CALIB_DIR=""              # optional: path to calibration images for INT8
RUN_PROFILE=1             # 1 = run trtexec --profilingVerbosity after build

# --------------------------------------------------------------------------
# Parse args
# --------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)     ONNX_PATH="$2";  shift 2 ;;
        --backbone)  BACKBONE="$2";   shift 2 ;;
        --out-dir)   OUT_DIR="$2";    shift 2 ;;
        --img-h)     IMG_H="$2";      shift 2 ;;
        --img-w)     IMG_W="$2";      shift 2 ;;
        --calib-dir) CALIB_DIR="$2";  shift 2 ;;
        --no-profile) RUN_PROFILE=0;  shift ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

if [[ -z "$ONNX_PATH" ]]; then
    echo "Usage: $0 --model <path/to/model.onnx> [--backbone stub|vmamba_tiny]"
    exit 1
fi

mkdir -p "$OUT_DIR"
MODEL_STEM="$(basename "$ONNX_PATH" .onnx)"

echo "============================================================"
echo "  Jetson Orin NX TensorRT Deployment"
echo "  ONNX:    $ONNX_PATH"
echo "  Backbone: $BACKBONE"
echo "  Input:   ${BATCH}×3×${IMG_H}×${IMG_W} (RGB) + ${BATCH}×${NUM_FRAMES}×${IMG_H}×${IMG_W} (Thermal)"
echo "  Out dir: $OUT_DIR"
echo "============================================================"

# --------------------------------------------------------------------------
# Verify trtexec is available
# --------------------------------------------------------------------------
if ! command -v trtexec &> /dev/null; then
    echo "ERROR: trtexec not found. Add TensorRT to PATH:"
    echo "  export PATH=\$PATH:/usr/src/tensorrt/bin"
    exit 1
fi
trtexec --version | head -3

# --------------------------------------------------------------------------
# Step 1: FP32 engine (baseline)
# --------------------------------------------------------------------------
FP32_ENGINE="${OUT_DIR}/${MODEL_STEM}_fp32.engine"
echo ""
echo "--- Step 1: FP32 engine ---"
trtexec \
    --onnx="$ONNX_PATH" \
    --saveEngine="$FP32_ENGINE" \
    --workspace=4096 \
    --iterations=50 \
    --warmUp=200 \
    --duration=10 \
    2>&1 | tee "${OUT_DIR}/build_fp32.log"
echo "  Saved: $FP32_ENGINE"

# --------------------------------------------------------------------------
# Step 2: FP16 engine
# --------------------------------------------------------------------------
FP16_ENGINE="${OUT_DIR}/${MODEL_STEM}_fp16.engine"
echo ""
echo "--- Step 2: FP16 engine ---"
trtexec \
    --onnx="$ONNX_PATH" \
    --saveEngine="$FP16_ENGINE" \
    --fp16 \
    --workspace=4096 \
    --iterations=50 \
    --warmUp=200 \
    --duration=10 \
    2>&1 | tee "${OUT_DIR}/build_fp16.log"
echo "  Saved: $FP16_ENGINE"

# --------------------------------------------------------------------------
# Step 3: INT8 engine (static quantization via calibration data if available,
#         else fall back to FP16 with INT8 ops)
# --------------------------------------------------------------------------
INT8_ENGINE="${OUT_DIR}/${MODEL_STEM}_int8.engine"
echo ""
echo "--- Step 3: INT8 engine ---"
if [[ -n "$CALIB_DIR" && -d "$CALIB_DIR" ]]; then
    echo "  Calibration dir: $CALIB_DIR"
    # Build calibration cache using Python helper (see jetson_calibrate.py)
    "$PY" "$(dirname "$0")/jetson_calibrate.py" \
        --onnx "$ONNX_PATH" \
        --data-dir "$CALIB_DIR" \
        --img-h "$IMG_H" --img-w "$IMG_W" \
        --num-frames "$NUM_FRAMES" \
        --out-cache "${OUT_DIR}/calib.cache"
    trtexec \
        --onnx="$ONNX_PATH" \
        --saveEngine="$INT8_ENGINE" \
        --int8 \
        --calib="${OUT_DIR}/calib.cache" \
        --workspace=4096 \
        --iterations=50 \
        --warmUp=200 \
        --duration=10 \
        2>&1 | tee "${OUT_DIR}/build_int8.log"
else
    echo "  No --calib-dir provided; using FP16+INT8 fallback (dynamic INT8 ops)"
    trtexec \
        --onnx="$ONNX_PATH" \
        --saveEngine="$INT8_ENGINE" \
        --fp16 --int8 \
        --workspace=4096 \
        --iterations=50 \
        --warmUp=200 \
        --duration=10 \
        2>&1 | tee "${OUT_DIR}/build_int8.log"
fi
echo "  Saved: $INT8_ENGINE"

# --------------------------------------------------------------------------
# Step 4: Extract latency numbers from build logs
# --------------------------------------------------------------------------
echo ""
echo "--- Step 4: Latency summary ---"

extract_latency() {
    local logfile="$1"
    local label="$2"
    # trtexec prints: "mean = X.XXX ms" in its throughput summary
    local mean_ms
    mean_ms=$(grep -oP 'mean = \K[\d.]+' "$logfile" | tail -1 || true)
    local p99_ms
    # Matches both "99% = X" and "percentile(99%) = X"; a missing value prints N/A.
    p99_ms=$(grep -oP '99%\)? = \K[\d.]+' "$logfile" | tail -1 || true)
    echo "  ${label}: mean=${mean_ms:-N/A} ms  p99=${p99_ms:-N/A} ms"
}

extract_latency "${OUT_DIR}/build_fp32.log" "FP32 engine"
extract_latency "${OUT_DIR}/build_fp16.log" "FP16 engine"
extract_latency "${OUT_DIR}/build_int8.log" "INT8 engine"

# --------------------------------------------------------------------------
# Step 5: Layer-level profiling for FP16 engine (identify bottlenecks)
# --------------------------------------------------------------------------
if [[ "$RUN_PROFILE" -eq 1 ]]; then
    echo ""
    echo "--- Step 5: Layer profiling (FP16) ---"
    trtexec \
        --loadEngine="$FP16_ENGINE" \
        --profilingVerbosity=detailed \
        --dumpLayerInfo \
        --iterations=20 \
        --warmUp=100 \
        2>&1 | tee "${OUT_DIR}/profile_fp16.log"
    echo "  Layer profile saved → ${OUT_DIR}/profile_fp16.log"
fi

# --------------------------------------------------------------------------
# Step 6: Python inference speed test
# --------------------------------------------------------------------------
echo ""
echo "--- Step 6: Python runtime inference check ---"
"$PY" - <<PYEOF
import tensorrt as trt
import numpy as np
import time

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def load_engine(path):
    with open(path, 'rb') as f, trt.Runtime(TRT_LOGGER) as rt:
        return rt.deserialize_cuda_engine(f.read())

import ctypes
try:
    import pycuda.driver as cuda
    import pycuda.autoinit  # noqa: F401
    HAS_PYCUDA = True
except ImportError:
    HAS_PYCUDA = False
    print('  pycuda not available — skipping Python runtime test')
    print('  Install: pip install pycuda')

if HAS_PYCUDA:
    engine = load_engine('${FP16_ENGINE}')
    context = engine.create_execution_context()

    # Allocate I/O buffers
    rgb_np   = np.random.rand(${BATCH}, 3, ${IMG_H}, ${IMG_W}).astype(np.float32)
    therm_np = np.random.rand(${BATCH}, ${NUM_FRAMES}, ${IMG_H}, ${IMG_W}).astype(np.float32)

    d_rgb   = cuda.mem_alloc(rgb_np.nbytes)
    d_therm = cuda.mem_alloc(therm_np.nbytes)
    out_shape = (${BATCH}, 2, ${IMG_H}, ${IMG_W})
    d_out   = cuda.mem_alloc(int(np.prod(out_shape)) * 4)  # float32

    cuda.memcpy_htod(d_rgb,   rgb_np)
    cuda.memcpy_htod(d_therm, therm_np)
    bindings = [int(d_rgb), int(d_therm), int(d_out)]

    # Warm-up
    for _ in range(5):
        context.execute_v2(bindings)
    cuda.Context.synchronize()

    # Benchmark
    N = 30
    t0 = time.perf_counter()
    for _ in range(N):
        context.execute_v2(bindings)
    cuda.Context.synchronize()
    lat_ms = (time.perf_counter() - t0) / N * 1000

    print(f'  Python TRT FP16 runtime: {lat_ms:.2f} ms/frame  ({1000/lat_ms:.1f} FPS)')
PYEOF

# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------
echo ""
echo "============================================================"
echo "  TensorRT Deployment Complete"
echo "  Engines:"
echo "    FP32: $FP32_ENGINE"
echo "    FP16: $FP16_ENGINE"
echo "    INT8: $INT8_ENGINE"
echo ""
echo "  Next steps:"
echo "    1. Use FP16 engine for production (best accuracy/speed tradeoff)"
echo "    2. Use INT8 engine with calibration for maximum throughput"
echo "    3. For C++ deployment: link libnvinfer.so, use engine deserialization"
echo "       See: /usr/src/tensorrt/samples/ for reference C++ code"
echo "============================================================"
