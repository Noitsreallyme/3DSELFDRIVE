#!/usr/bin/env bash
# One-time setup on a RunPod GPU pod (any "PyTorch 2.x / CUDA 12+" template).
# Put the project and data on the network volume (/workspace) so they survive pod restarts.
#
#   cd /workspace/sdviz && bash runpod/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."

apt-get update -qq && apt-get install -y -qq ffmpeg git cmake build-essential unzip libgl1 >/dev/null
pip install -q --upgrade pip
pip install -q -r requirements.txt

# NCNN int8 tools (ncnn2table / ncnn2int8) are not on pip: build them once.
if ! command -v ncnn2int8 >/dev/null; then
  T=/workspace/.tools/ncnn
  [ -d "$T" ] || git clone -q --depth 1 --branch 20261020 https://github.com/Tencent/ncnn.git "$T"  # same release as the app runtime
  cmake -S "$T" -B "$T/build" -DCMAKE_BUILD_TYPE=Release -DNCNN_VULKAN=OFF -DNCNN_BUILD_EXAMPLES=OFF \
        -DNCNN_BUILD_BENCHMARK=OFF -DNCNN_BUILD_TESTS=OFF -DNCNN_PYTHON=OFF -DNCNN_SIMPLEOCV=ON >/dev/null
  make -C "$T/build" -j"$(nproc)" ncnn2table ncnn2int8 >/dev/null
  cp "$T/build/tools/quantize/ncnn2table" "$T/build/tools/quantize/ncnn2int8" /usr/local/bin/
fi

python -c "import torch;print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
echo "setup ok"
