#!/usr/bin/env python3
"""Add motion predictions (vx, vz, pred path, running ade/fde) to a drive recording, as the phone
does live. Used for the Godot demo replay and for drives recorded before prediction existed.

    python predict/annotate_replay.py in.jsonl out.jsonl [--net runs/motion/motion.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from motion import MotionNet, MotionPredictor  # noqa: E402


def annotate(lines: list[str], net=None) -> list[str]:
    mp = MotionPredictor(net)
    out = []
    for line in lines:
        if not line.strip().startswith("{"):
            continue
        d = json.loads(line)
        objs = [{"id": o["id"], "cls": o["cls"], "x": o.get("rx", o["x"]), "z": o.get("rz", o["z"])} for o in d["objs"]]
        res = mp.step(d["t"] / 1000.0, d.get("yaw", 0.0), objs, d.get("speed", -1.0))
        for o in d["objs"]:
            for k in ("vx", "vz", "pred"):
                o.pop(k, None)
            p = res.get(o["id"])
            if p:
                o["vx"], o["vz"] = round(float(p["vx"]), 2), round(float(p["vz"]), 2)
                o["pred"] = [[round(float(x), 2), round(float(z), 2)] for x, z in p["path"]]
        r = mp.report()
        m = "net" if "net" in r else "cv"
        if m in r and not math.isnan(r[m]["fde"]):
            d["ade"], d["fde"] = round(r[m]["ade"], 2), round(r[m]["fde"], 2)
        out.append(json.dumps(d))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--net", type=Path, default=None)
    args = ap.parse_args()
    out = annotate(args.src.read_text().splitlines(), MotionNet.load(args.net) if args.net else None)
    args.dst.write_text("\n".join(out) + "\n")
    print(f"annotated {len(out)} frames -> {args.dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
