#!/usr/bin/env python3
"""Drop the output-head convolutions from an NCNN int8 table so they stay fp32.

The heatmap / box heads feed the final Concat and are the most precision-
sensitive layers (tiny traffic-light peaks); keeping them fp32 costs ~1% speed.

    python export/keep_heads_fp32.py deploy/sdnet.ncnn.param deploy/sdnet.table deploy/sdnet_heads_fp32.table
"""
import sys

param, table_in, table_out = sys.argv[1:4]
lines = [l.split() for l in open(param).read().splitlines()[2:] if l.strip()]
concat = next(t for t in lines if t[0] == "Concat" and "out0" in t)
feeds = set(concat[4:4 + int(concat[2])])
heads = set()
for t in lines:
    if t[0].startswith("Convolution"):
        ni, no = int(t[2]), int(t[3])
        if set(t[4 + ni:4 + ni + no]) & feeds:
            heads.add(t[1])
kept = [l for l in open(table_in) if l.split() and l.split()[0].removesuffix("_param_0") not in heads]
open(table_out, "w").writelines(kept)
print("fp32 heads:", ", ".join(sorted(heads)))
