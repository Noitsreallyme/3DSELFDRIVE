#!/usr/bin/env python3
"""Drop the output-head layers from an NCNN int8 table so they stay fp32.

Walks back from the graph output through shape/activation layers (Concat,
Sigmoid, Softmax, Reshape, Flatten, ...) to the first weight layers
(Convolution*, InnerProduct): those heads are the most precision-sensitive
(tiny traffic-light peaks, lane cell probabilities) and cheap to keep in fp32.

    python export/keep_heads_fp32.py deploy/sdnet.ncnn.param deploy/sdnet.table deploy/sdnet_q.table
"""
import sys

param, table_in, table_out = sys.argv[1:4]
layers = [l.split() for l in open(param).read().splitlines()[2:] if l.strip()]
producer = {}
for t in layers:
    ni, no = int(t[2]), int(t[3])
    for b in t[4 + ni:4 + ni + no]:
        producer[b] = t
WEIGHT = ("Convolution", "ConvolutionDepthWise", "InnerProduct")
heads, stack, seen = set(), ["out0"], set()
while stack:
    b = stack.pop()
    t = producer.get(b)
    if t is None or t[1] in seen:
        continue
    seen.add(t[1])
    if t[0].startswith(WEIGHT):
        heads.add(t[1])
        continue
    ni = int(t[2])
    stack.extend(t[4:4 + ni])
kept = [l for l in open(table_in) if l.split() and l.split()[0].removesuffix("_param_0") not in heads]
open(table_out, "w").writelines(kept)
print("fp32 heads:", ", ".join(sorted(heads)))
