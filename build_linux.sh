#!/usr/bin/env bash
set -euo pipefail
ARCH="${YOGO_CUDA_ARCH:-sm_86}"
mkdir -p build
echo "[YogoBuild] Compiling build/yogo-engine (${ARCH}) for Linux CUDA + AVX2..."
nvcc -O3 -std=c++17 -arch="${ARCH}" -use_fast_math \
  -Xcompiler "-O3 -mavx2 -mfma -pthread" \
  -Isrc src/engine.cu -o build/yogo-engine -lpthread
echo "[YogoBuild] Compiling build/pack_qwen35_pg24 (${ARCH})..."
nvcc -O3 -std=c++17 -arch="${ARCH}" -use_fast_math \
  -Xcompiler "-O3 -pthread" \
  -Isrc tools/pack_qwen35_pg24.cu -o build/pack_qwen35_pg24 -lpthread
echo "[YogoBuild] Compiling build/pack_pg24 (${ARCH})..."
nvcc -O3 -std=c++17 -arch="${ARCH}" -use_fast_math \
  -Xcompiler "-O3 -pthread" \
  -Isrc tools/pack_pg24.cu -o build/pack_pg24 -lpthread
echo "[YogoBuild] Done! Run: python3 yogo.py doctor"
