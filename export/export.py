#!/usr/bin/env python3
"""Export a trained SDNet checkpoint for the phone.

    python export/export.py runs/finetune/best.pt --out deploy/ --imgsz 416

Produces in deploy/:
  sdnet.onnx                  portable graph (for inspection / other runtimes)
  sdnet.ncnn.param / .bin     NCNN fp32 graph (via pnnx), fp16 storage on device
  sdnet.json                  metadata the Android app reads (classes, size, stride, layout)
  calib/                      letterboxed calibration frames for INT8 (see quantize.sh)

Input contract (both torch and phone): RGB, float 0..255, 1x3xSxS, top-left
letterbox padded with 114. Normalization lives inside the graph.
Output: 1 x (nc+4) x S/4 x S/4 = [sigmoid heatmaps | log w,h | sigmoid offsets].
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
from dataset import FILL, letterbox  # noqa: E402
from model import MEAN, STD, ExportWrapper, SDNet  # noqa: E402


def load_wrapper(ckpt: Path) -> tuple[ExportWrapper, dict]:
    ck = torch.load(ckpt, map_location="cpu")
    meta = ck["meta"]
    model = SDNet(len(meta["names"]), width=meta.get("width", 1.0))
    # older checkpoints have no 3D heads: load what's there, export 2D-only
    missing, _ = model.load_state_dict(ck["model"], strict=False)
    bad = [k for k in missing if not k.startswith(("rot.", "dim."))]
    if bad:
        raise SystemExit(f"checkpoint is missing {bad[:5]}...")
    with3d = bool(meta.get("has3d", False)) and not any(k.startswith(("rot.", "dim.")) for k in missing)
    meta["has3d"] = with3d
    print(f"3D heads (yaw + size): {'exported' if with3d else 'not in this checkpoint'}")
    return ExportWrapper(model, with3d=with3d).eval(), meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--out", type=Path, default=Path("deploy"))
    ap.add_argument("--imgsz", type=int, default=0, help="export size (multiple of 32); default = training size")
    ap.add_argument("--calib-src", type=Path, default=None, help="folder of your own frames for INT8 calibration")
    ap.add_argument("--calib-n", type=int, default=200)
    args = ap.parse_args()

    wrap, meta = load_wrapper(args.ckpt)
    S = args.imgsz or meta["imgsz"]
    assert S % 32 == 0, "imgsz must be a multiple of 32"
    args.out.mkdir(parents=True, exist_ok=True)
    x = torch.rand(1, 3, S, S) * 255

    # ONNX
    onnx_path = args.out / "sdnet.onnx"
    torch.onnx.export(wrap, x, str(onnx_path), input_names=["in0"], output_names=["out0"], opset_version=13, dynamo=False)

    # TorchScript -> pnnx -> NCNN
    ts_path = args.out / "sdnet.pt"
    torch.jit.trace(wrap, x).save(str(ts_path))
    pnnx = shutil.which("pnnx")
    if pnnx is None:
        print("pnnx not found: pip install pnnx", file=sys.stderr)
        return 1
    subprocess.run([pnnx, ts_path.name, f"inputshape=[1,3,{S},{S}]", "fp16=0"], cwd=args.out, check=True,
                   stdout=subprocess.DEVNULL)
    for junk in ["sdnet.pnnx.param", "sdnet.pnnx.bin", "sdnet_pnnx.py", "sdnet.pnnx.onnx", "sdnet_ncnn.py"]:
        (args.out / junk).unlink(missing_ok=True)

    # Parity check: torch vs onnxruntime vs ncnn
    with torch.no_grad():
        ref = wrap(x).numpy()
    try:
        import onnxruntime as ort
        o = ort.InferenceSession(str(onnx_path)).run(None, {"in0": x.numpy()})[0]
        print(f"onnx  max|diff| = {np.abs(o - ref).max():.2e}")
    except ImportError:
        pass
    try:
        import ncnn
        net = ncnn.Net()
        net.load_param(str(args.out / "sdnet.ncnn.param"))
        net.load_model(str(args.out / "sdnet.ncnn.bin"))
        ex = net.create_extractor()
        ex.input("in0", ncnn.Mat(x[0].numpy()).clone())
        _, out = ex.extract("out0")
        print(f"ncnn  max|diff| = {np.abs(np.array(out)[None] - ref).max():.2e}")
    except ImportError:
        print("pip install ncnn to run the NCNN parity check")

    nc = len(meta["names"])
    (args.out / "sdnet.json").write_text(json.dumps({
        "model": "sdnet", "input": "in0", "output": "out0", "imgsz": S, "stride": meta["stride"],
        "pad_value": FILL, "letterbox": "top-left", "pixel": "RGB", "range": "0-255",
        "layout": {"heatmap": [0, nc], "log_wh": [nc, nc + 2], "offset": [nc + 2, nc + 4],
                   **({"rot_sin_cos": [nc + 4, nc + 6], "log_dim_ratio": [nc + 6, nc + 9]} if meta.get("has3d") else {})},
        "has3d": bool(meta.get("has3d", False)),
        "names": meta["names"], "train_mean": MEAN, "train_std": STD,
    }, indent=2))

    if args.calib_src:
        cdir = args.out / "calib"
        cdir.mkdir(exist_ok=True)
        imgs = list_images(args.calib_src)
        imgs = [p for p in imgs if "_duplicates" not in p.parts]
        step = max(1, len(imgs) // args.calib_n)
        lines = []
        for p in imgs[::step][: args.calib_n]:
            img = cv2.imread(str(p))
            if img is None:
                continue
            lb, *_ = letterbox(img, S)
            dst = cdir / f"{p.stem}.jpg"
            cv2.imwrite(str(dst), lb)
            lines.append(str(dst.resolve()))
        (args.out / "calib.txt").write_text("\n".join(lines) + "\n")
        print(f"wrote {len(lines)} calibration frames -> {cdir}")
    print(f"exported to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
