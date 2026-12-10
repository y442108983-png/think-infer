#!/usr/bin/env bash
set -euo pipefail

# Build Think-Infer CUDA engine (and optional CPU AVX2 vision encoder) from source.
# Usage:
#   ./scripts/build.sh                    # Auto-detect CUDA arch & build engine
#   ./scripts/build.sh --arch 86          # Build specifically for sm_86 (RTX 30 series)
#   ./scripts/build.sh --vision           # Also build zero-VRAM CPU AVX2 vision encoder

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
CMAKE="${CMAKE:-$(command -v /usr/bin/cmake || command -v cmake)}"
CUDA_ARCH="${OPEN_INFER_CUDA_ARCH:-}"
BUILD_VISION=0
JOBS="${OPEN_INFER_JOBS:-$(nproc)}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch) CUDA_ARCH="$2"; shift 2 ;;
    --vision) BUILD_VISION=1; shift ;;
    -j|--jobs) JOBS="$2"; shift 2 ;;
    -h|--help)
      sed -n '3,8p' "$0"
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$CUDA_ARCH" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '.[:space:]')
  if [[ -n "$CC" ]]; then
    CUDA_ARCH="$CC"
  fi
fi
CUDA_ARCH="${CUDA_ARCH:-86}"

echo "[think-infer] Building CUDA engine (sm_${CUDA_ARCH}, geometry=q4_lite, jobs=${JOBS})..."
"$CMAKE" -S "$ROOT/engine" -B "$ROOT/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_OWN_CPU_QUANT=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_BUILD_TESTS=OFF

"$CMAKE" --build "$ROOT/build" --target strata -j "$JOBS"
echo "[think-infer] Engine ready: $ROOT/build/strata"

if [[ "$BUILD_VISION" == "1" ]] && [[ -d "$ROOT/runtime/tools/vision" ]]; then
  echo "[think-infer] Building dual-mode (CPU AVX2 + optional CUDA --gpu) vision encoder (sm_${CUDA_ARCH})..."
  "$CMAKE" -S "$ROOT/runtime/tools/vision" -B "$ROOT/build-vision" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_VISION_CUDA=ON \
    -DSTRATA_PORTABLE=OFF \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"
  "$CMAKE" --build "$ROOT/build-vision" --target strata-vision -j "$JOBS"
  echo "[think-infer] Vision encoder ready: $ROOT/build-vision/bin/strata-vision"
fi
