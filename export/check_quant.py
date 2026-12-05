#!/usr/bin/env python3
"""Compare mAP@0.5 of the fp32 and INT8 NCNN models on a validation list.

    python export/check_quant.py deploy/ --list dataset/val.txt --n 500

Runs the exact phone graph through NCNN's Python binding, decodes with the
same peak-picking the app uses, and prints per-class AP for both. If any
class drops more than ~3 points (traffic lights usually go first), keep that
class's head in fp16 or move on to quantization-aware training.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "train"))
from dataset import letterbox, read_labels  # noqa: E402
from loss_decode import average_precision, decode  # noqa: E402


def run_ncnn(param: Path, bin_: Path, imgs: list[np.ndarray], meta: dict) -> list[np.ndarray]:
    import ncnn

    net = ncnn.Net()
    net.opt.num_threads = 8
    net.load_param(str(param))
    net.load_model(str(bin_))
    nc = len(meta["names"])
    dets = []
    for lb in imgs:
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
        m = ncnn.Mat.from_pixels(rgb, ncnn.Mat.PixelType.PIXEL_RGB, rgb.shape[1], rgb.shape[0])
        ex = net.create_extractor()
        ex.input(meta["input"], m)
        _, out = ex.extract(meta["output"])
        o = torch.from_numpy(np.array(out))[None]
        dets += decode(o[:, :nc], o[:, nc:nc + 2], o[:, nc + 2:nc + 4], stride=meta["stride"])
    return dets


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("deploy", type=Path)
    ap.add_argument("--list", type=Path, required=True)
    ap.add_argument("--n", type=int, default=500)
    args = ap.parse_args()
    D = args.deploy
    meta = json.loads((D / "sdnet.json").read_text())
    S, nc = meta["imgsz"], len(meta["names"])

    files = [Path(l) for l in args.list.read_text().split() if l][: args.n]
    imgs, gts = [], []
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            continue
        lb, s, _, _ = letterbox(img, S)
        h, w = img.shape[:2]
        lab = read_labels(f)
        g = np.zeros((len(lab), 5), np.float32)
        if len(lab):
            g[:, 0] = lab[:, 0]
            g[:, 1] = (lab[:, 1] - lab[:, 3] / 2) * w * s
            g[:, 2] = (lab[:, 2] - lab[:, 4] / 2) * h * s
            g[:, 3] = (lab[:, 1] + lab[:, 3] / 2) * w * s
            g[:, 4] = (lab[:, 2] + lab[:, 4] / 2) * h * s
        imgs.append(lb)
        gts.append(g)

    rows = {}
    for tag, stem in [("fp32", "sdnet"), ("int8", "sdnet-int8")]:
        p = D / f"{stem}.ncnn.param"
        if not p.exists():
            print(f"skip {tag}: {p} missing")
            continue
        aps = average_precision(run_ncnn(p, D / f"{stem}.ncnn.bin", imgs, meta), gts, nc)
        rows[tag] = aps
        print(f"{tag}: mAP@0.5 = {np.nanmean(aps):.4f}")
    if len(rows) == 2:
        print(f"{'class':<11} {'fp32':>6} {'int8':>6} {'drop':>6}")
        for i, n in enumerate(meta["names"]):
            a, b = rows["fp32"][i], rows["int8"][i]
            if not np.isnan(a):
                flag = "  <-- check" if a - b > 0.03 else ""
                print(f"{n:<11} {a:6.3f} {b:6.3f} {a - b:6.3f}{flag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
