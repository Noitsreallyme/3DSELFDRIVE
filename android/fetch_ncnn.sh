#!/usr/bin/env bash
# Download the prebuilt NCNN Android runtime (open source, BSD-3) into the app.
# Same release (20261020) as the int8 tools in runpod/setup.sh, so the model format matches.
set -euo pipefail
V=20261020
D="$(dirname "$0")/perception/src/main/cpp"
cd "$D"
[ -d "ncnn-$V-android-vulkan" ] && { echo "already there"; exit 0; }
curl -fL -o ncnn.zip "https://github.com/Tencent/ncnn/releases/download/$V/ncnn-$V-android-vulkan.zip"
unzip -q ncnn.zip && rm ncnn.zip
echo "ncnn ready in $D/ncnn-$V-android-vulkan"
