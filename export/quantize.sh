#!/usr/bin/env bash
# INT8-quantize the exported NCNN model with calibration on your own frames.
#
#   bash export/quantize.sh deploy/
#
# Needs ncnn2table and ncnn2int8 on PATH (runpod/setup.sh builds them).
# Inputs are raw RGB 0..255 because normalization is baked into the graph,
# so mean=0 and norm=1 here. Calibration images are already letterboxed to
# the model size by export.py, so the resize ncnn2table does is a no-op.
# method=aciq: KL picked far too tight an input range for the first conv in
# testing (int8 mAP collapsed to 0); ACIQ kept it within ~3 points of fp32.
set -euo pipefail
D="${1:-deploy}"
S=$(python3 -c "import json,sys;print(json.load(open('$D/sdnet.json'))['imgsz'])")

ncnn2table "$D/sdnet.ncnn.param" "$D/sdnet.ncnn.bin" "$D/calib.txt" "$D/sdnet.table" \
  mean=[0,0,0] norm=[1,1,1] shape=[$S,$S,3] pixel=RGB thread=8 method=aciq

# Keep the output heads in fp32 (precision-sensitive, cheap).
python3 "$(dirname "$0")/keep_heads_fp32.py" "$D/sdnet.ncnn.param" "$D/sdnet.table" "$D/sdnet_q.table"

ncnn2int8 "$D/sdnet.ncnn.param" "$D/sdnet.ncnn.bin" \
  "$D/sdnet-int8.ncnn.param" "$D/sdnet-int8.ncnn.bin" "$D/sdnet_q.table"

echo "INT8 model: $D/sdnet-int8.ncnn.{param,bin}"
echo "Now check the accuracy drop:  python export/check_quant.py $D --list <val.txt>"
