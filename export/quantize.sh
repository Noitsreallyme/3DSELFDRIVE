#!/usr/bin/env bash
# INT8-quantize an exported NCNN model with calibration on your own frames.
#
#   bash export/quantize.sh deploy            # detector  (sdnet)
#   bash export/quantize.sh deploy_lanes lanes # lane model (sdlane)
#
# Needs ncnn2table and ncnn2int8 on PATH (runpod/setup.sh builds them).
# Inputs are raw RGB 0..255 because normalization is baked into the graph,
# so mean=0 and norm=1 here. Calibration images are already resized to the
# model input by the export script, so ncnn2table's resize is a no-op.
# method=aciq: KL picked far too tight an input range for the first conv in
# testing (int8 mAP collapsed to 0); ACIQ kept it within ~3 points of fp32.
set -euo pipefail
D="${1:-deploy}"
M=sdnet; [ "${2:-}" = "lanes" ] && M=sdlane
read -r W H < <(python3 -c "import json;j=json.load(open('$D/$M.json'));print(j.get('w',j.get('imgsz')),j.get('h',j.get('imgsz')))")

ncnn2table "$D/$M.ncnn.param" "$D/$M.ncnn.bin" "$D/calib.txt" "$D/$M.table" \
  mean=[0,0,0] norm=[1,1,1] shape=[$W,$H,3] pixel=RGB thread=8 method=aciq

# Keep the output heads in fp32 (precision-sensitive, cheap).
python3 "$(dirname "$0")/keep_heads_fp32.py" "$D/$M.ncnn.param" "$D/$M.table" "$D/${M}_q.table"

ncnn2int8 "$D/$M.ncnn.param" "$D/$M.ncnn.bin" \
  "$D/$M-int8.ncnn.param" "$D/$M-int8.ncnn.bin" "$D/${M}_q.table"

echo "INT8 model: $D/$M-int8.ncnn.{param,bin}"
