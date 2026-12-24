#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="${1:-data/model}"
WORK_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SDK="${SDK:-/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk}"

cd "$WORK_DIR"
echo "Building libb70native.dylib, libexl3metal_k3.dylib, libglm53.dylib..."
clang -O3 -shared -fPIC -isysroot "$SDK" b70_native.c -o libb70native.dylib -ldl
clang++ -O3 -std=c++17 -shared -fPIC -fobjc-arc -isysroot "$SDK" exl3_metal_k3.mm \
  -framework Metal -framework Foundation -o libexl3metal_k3.dylib
clang++ -O3 -std=c++17 -shared -fPIC -mcpu=apple-m4 -isysroot "$SDK" glm53_engine.cpp \
  -L. -Wl,-rpath,@loader_path -lb70native -lexl3metal_k3 -framework Accelerate -o libglm53.dylib

echo "Building glm53_manifest.bin from $MODEL_DIR..."
python3 build_manifest_glm53.py --model-dir "$MODEL_DIR" --work-dir "$WORK_DIR"
echo "Build complete!"
