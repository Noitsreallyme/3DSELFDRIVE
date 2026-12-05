#!/usr/bin/env python3
"""Export SDLane for the phone (same toolchain as the detector).

    python export/export_lanes.py runs/lanes/best.pt --out deploy_lanes --calib-src /workspace/data/own
    bash export/quantize.sh deploy_lanes lanes      # INT8 with ACIQ, FC heads kept fp32
    python export/export_lanes.py runs/lanes/best.pt --out deploy_lanes --check-list <val.txt>

Input: RGB 0..255, 1x3xHxW, image *stretched* to WxH (no letterbox).
Output out0: flat [(G+1)*R*S location probs ([G+1][R][S]) | (T+1)*S type probs ([T+1][S]) | (R+1)*2 cross probs ([R+1][2])]
with S = 6 slots (4 lane lines + 2 road edges), T = 7 line types, cross = stop line / crosswalk row or absent.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "train"))
sys.path.insert(0, str(HERE.parent / "data"))
from common import list_images  # noqa: E402
from lane_model import (CROSS_NAMES, NUM_CROSS, NUM_SLOTS, NUM_TYPES, SLOT_NAMES, TYPE_NAMES,  # noqa: E402
                        LaneConfig, LaneExportWrapper, SDLane)

TYPES = TYPE_NAMES + ["none"]


def load(ckpt: Path):
    ck = torch.load(ckpt, map_location="cpu")
    cfg = LaneConfig(**ck["meta"]["cfg"])
    m = SDLane(cfg, ck["meta"].get("width", 1.0))
    m.load_state_dict(ck["model"])
    return LaneExportWrapper(m).eval(), cfg


def run_ncnn(param: Path, img_bgr: np.ndarray, cfg: LaneConfig) -> np.ndarray:
    import ncnn
    net = ncnn.Net()
    net.load_param(str(param))
    net.load_model(str(param.with_suffix(".bin")))
    rgb = cv2.cvtColor(cv2.resize(img_bgr, (cfg.w, cfg.h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    ex = net.create_extractor()
    ex.input("in0", ncnn.Mat.from_pixels(rgb, ncnn.Mat.PixelType.PIXEL_RGB, cfg.w, cfg.h))
    _, out = ex.extract("out0")
    return np.array(out).reshape(-1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--out", type=Path, default=Path("deploy_lanes"))
    ap.add_argument("--calib-src", type=Path, default=None)
    ap.add_argument("--calib-n", type=int, default=200)
    ap.add_argument("--check-list", type=Path, default=None, help="lane JSON list: compare fp32 vs int8 on it")
    args = ap.parse_args()
    wrap, cfg = load(args.ckpt)
    D = args.out
    D.mkdir(parents=True, exist_ok=True)

    if args.check_list:
        return check(D, cfg, args.check_list)

    x = torch.rand(1, 3, cfg.h, cfg.w) * 255
    torch.onnx.export(wrap, x, str(D / "sdlane.onnx"), input_names=["in0"], output_names=["out0"], opset_version=13, dynamo=False)
    torch.jit.trace(wrap, x).save(str(D / "sdlane.pt"))
    subprocess.run([shutil.which("pnnx") or "pnnx", "sdlane.pt", f"inputshape=[1,3,{cfg.h},{cfg.w}]", "fp16=0"],
                   cwd=D, check=True, stdout=subprocess.DEVNULL)
    for junk in ["sdlane.pnnx.param", "sdlane.pnnx.bin", "sdlane_pnnx.py", "sdlane.pnnx.onnx", "sdlane_ncnn.py"]:
        (D / junk).unlink(missing_ok=True)
    with torch.no_grad():
        ref = wrap(x).numpy().reshape(-1)
    try:
        import ncnn
        net = ncnn.Net()
        net.load_param(str(D / "sdlane.ncnn.param"))
        net.load_model(str(D / "sdlane.ncnn.bin"))
        ex = net.create_extractor()
        ex.input("in0", ncnn.Mat(x[0].numpy()).clone())
        _, o = ex.extract("out0")
        print(f"ncnn max|diff| = {np.abs(np.array(o).reshape(-1) - ref).max():.2e}")
    except ImportError:
        pass

    n_loc = (cfg.cells + 1) * cfg.rows * NUM_SLOTS
    n_typ = (NUM_TYPES + 1) * NUM_SLOTS
    n_cross = (cfg.rows + 1) * NUM_CROSS
    assert ref.size == n_loc + n_typ + n_cross
    (D / "sdlane.json").write_text(json.dumps({
        "model": "sdlane", "input": "in0", "output": "out0", "w": cfg.w, "h": cfg.h, "resize": "stretch",
        "pixel": "RGB", "range": "0-255", "rows": cfg.rows, "cells": cfg.cells, "row_top": cfg.row_top,
        "slots": SLOT_NAMES, "types": TYPES, "cross": CROSS_NAMES, "version": 2,
        "layout": {"loc": [0, n_loc], "loc_shape": [cfg.cells + 1, cfg.rows, NUM_SLOTS],
                   "type": [n_loc, n_loc + n_typ], "type_shape": [NUM_TYPES + 1, NUM_SLOTS],
                   "cross": [n_loc + n_typ, n_loc + n_typ + n_cross], "cross_shape": [cfg.rows + 1, NUM_CROSS]},
    }, indent=2))

    if args.calib_src:
        cdir = D / "calib"
        cdir.mkdir(exist_ok=True)
        imgs = [p for p in list_images(args.calib_src) if "_duplicates" not in p.parts]
        step = max(1, len(imgs) // args.calib_n)
        lines = []
        for p in imgs[::step][: args.calib_n]:
            img = cv2.imread(str(p))
            if img is None:
                continue
            dst = cdir / f"{p.stem}.jpg"
            cv2.imwrite(str(dst), cv2.resize(img, (cfg.w, cfg.h), interpolation=cv2.INTER_AREA))
            lines.append(str(dst.resolve()))
        (D / "calib.txt").write_text("\n".join(lines) + "\n")
        print(f"wrote {len(lines)} calibration frames")
    print(f"exported to {D}")
    return 0


def check(D: Path, cfg: LaneConfig, list_file: Path) -> int:
    """Mean |x| difference (px at 1280 width) and presence agreement, fp32 vs int8."""
    files = [Path(l) for l in list_file.read_text().split() if l][:300]
    G, R = cfg.cells, cfg.rows
    n_loc = (G + 1) * R * NUM_SLOTS
    dx, agree, total = [], 0, 0
    for f in files:
        img = cv2.imread(json.loads(f.read_text())["image"])
        if img is None:
            continue
        a = run_ncnn(D / "sdlane.ncnn.param", img, cfg)[:n_loc].reshape(G + 1, R, NUM_SLOTS)
        b = run_ncnn(D / "sdlane-int8.ncnn.param", img, cfg)[:n_loc].reshape(G + 1, R, NUM_SLOTS)
        pa, pb = a[G] < 0.5, b[G] < 0.5
        agree += (pa == pb).sum()
        total += pa.size
        cells = (np.arange(G) + 0.5).reshape(G, 1, 1)
        xa = (a[:G] * cells).sum(0) / a[:G].sum(0).clip(1e-6)
        xb = (b[:G] * cells).sum(0) / b[:G].sum(0).clip(1e-6)
        both = pa & pb
        dx += list((np.abs(xa - xb)[both] / G * 1280))
    print(f"int8 vs fp32: presence agreement {agree / max(total, 1):.4f}, mean |dx| {np.mean(dx) if dx else 0:.1f} px @1280")
    return 0


if __name__ == "__main__":
    sys.exit(main())
