#!/usr/bin/env python3
"""Fetch comma.ai's openpilot driving model (MIT license) and prepare it for our phone pipeline.

    pip install onnx onnxruntime numpy
    python tools/openpilot/prepare_openpilot.py --out android/models

Writes android/models/op_driving.onnx (the unmodified model) and op_driving.json (its input specs and
output slices; the phone can't read the model's pickled metadata). Downloads from openpilot's own LFS
store (a Hugging Face bucket), and verifies the SHA-256 and size from the git LFS pointer on
openpilot's master branch (or --oid/--size for a pinned version).

Inputs (openpilot >= Dec 2026 "driving_supercombo"): new_img uint8 = 2 camera images (road, wide)
warped into comma's model frame, YUV420 packed as 6 x 128 x 256 each; desire, traffic_convention,
action_t; recurrent state inputs X with outputs next_X. Output "outputs" is one flat float vector,
sliced by metadata output_slices (lane_lines, lane_lines_prob, road_edges, lead, lead_prob, plan...).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import pickle
import re
import sys
import time
import urllib.request
from pathlib import Path

POINTER_URL = "https://raw.githubusercontent.com/commaai/openpilot/master/openpilot/selfdrive/modeld/models/driving_supercombo.onnx"
BUCKET_URL = "https://huggingface.co/buckets/commaai/openpilot-lfs/resolve/sha256/{oid}"


class SliceOnly(pickle.Unpickler):
    """output_slices is a pickled dict of slices: refuse anything else (no code execution)."""
    def find_class(self, module, name):
        if module == "builtins" and name in ("slice", "dict"):
            return {"slice": slice, "dict": dict}[name]
        raise pickle.UnpicklingError(f"refusing {module}.{name}")


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "sdviz-prepare/1.0"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.read()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("android/models"))
    ap.add_argument("--oid", help="sha256 of a pinned model version (else read from master's LFS pointer)")
    ap.add_argument("--size", type=int, default=0)
    ap.add_argument("--onnx", type=Path, help="use this local copy instead of downloading (still verified if --oid)")
    ap.add_argument("--bench", type=int, default=3, help="onnxruntime CPU timing runs (0 = skip)")
    a = ap.parse_args()

    oid, size = a.oid, a.size
    if not oid and not a.onnx:
        ptr = fetch(POINTER_URL).decode()
        m = re.search(r"oid sha256:([0-9a-f]{64})\s+size (\d+)", ptr)
        if not m:
            print("could not read the LFS pointer:\n" + ptr[:300]); return 1
        oid, size = m.group(1), int(m.group(2))
        print(f"openpilot master model: sha256 {oid}, {size / 1e6:.1f} MB")
    data = a.onnx.read_bytes() if a.onnx else fetch(BUCKET_URL.format(oid=oid))
    if oid:
        got = hashlib.sha256(data).hexdigest()
        if got != oid or (size and len(data) != size):
            print(f"CHECKSUM MISMATCH: got {got} ({len(data)} B), want {oid} ({size} B)"); return 1
        print("checksum OK")

    import onnx
    model = onnx.load_model_from_string(data)
    meta = {p.key: p.value for p in model.metadata_props}
    if "output_slices" not in meta:
        print("model has no output_slices metadata; keys:", list(meta)); return 1
    slices = SliceOnly(io.BytesIO(base64.b64decode(meta["output_slices"]))).load()
    init = {i.name for i in model.graph.initializer}

    def shape(vi):
        return [d.dim_value if d.HasField("dim_value") else 1 for d in vi.type.tensor_type.shape.dim]
    dt = {1: "float32", 2: "uint8", 10: "float16", 7: "int64", 9: "bool"}
    inputs = [{"name": i.name, "shape": shape(i), "dtype": dt.get(i.type.tensor_type.elem_type, str(i.type.tensor_type.elem_type))}
              for i in model.graph.input if i.name not in init]
    outputs = [{"name": o.name, "shape": shape(o), "dtype": dt.get(o.type.tensor_type.elem_type, "?")} for o in model.graph.output]
    out = {
        "source": "commaai/openpilot driving_supercombo.onnx (MIT)", "sha256": oid or hashlib.sha256(data).hexdigest(),
        "inputs": inputs, "outputs": outputs,
        "slices": {k: [s.start or 0, s.stop, s.step or 1] for k, s in slices.items()},
        "model_frame": {"w": 512, "h": 256, "med_fl": 910.0, "med_cy": 47.6, "sbig_fl": 455.0, "sbig_cy": 0.5 * (256 + 47.6)},
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "op_driving.onnx").write_bytes(data)
    (a.out / "op_driving.json").write_text(json.dumps(out, indent=2))
    print("inputs:");  [print("  ", i) for i in inputs]
    print("outputs:"); [print("  ", o) for o in outputs]
    print("slices:", ", ".join(f"{k}[{v[0]}:{v[1]}]" for k, v in out["slices"].items()))

    if a.bench:
        import numpy as np
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = 4
        sess = ort.InferenceSession(data, so, providers=["CPUExecutionProvider"])
        np_dt = {"float32": np.float32, "uint8": np.uint8, "float16": np.float16, "int64": np.int64, "bool": np.bool_}
        feed = {i["name"]: np.zeros(i["shape"], dtype=np_dt.get(i["dtype"], np.float32)) for i in inputs}
        for k in range(a.bench):
            t = time.time(); res = sess.run(None, feed); dt_ms = (time.time() - t) * 1e3
            print(f"  onnxruntime CPU run {k}: {dt_ms:.0f} ms (4 threads; a Galaxy A16 is ~4-8x slower)")
        o = dict(zip([x.name for x in sess.get_outputs()], res))
        print("  outputs ok:", {k: v.shape for k, v in o.items()})
    print(f"wrote {a.out / 'op_driving.onnx'} and {a.out / 'op_driving.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
