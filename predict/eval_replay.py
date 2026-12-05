#!/usr/bin/env python3
"""Score motion prediction on recorded drives: predicted vs where objects actually went.

    python predict/eval_replay.py drives/                       # CV Kalman vs "static" baseline
    python predict/eval_replay.py drives/ --net runs/motion/motion.json

Prints ADE (mean error over 0.5..3 s) and FDE (error at 3 s) in meters, overall and per group,
plus per-horizon errors. Skill = how much better than assuming nothing moves (1 - FDE/FDE_static).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from motion import MotionNet, MotionPredictor  # noqa: E402
from replay import drive_files, frames  # noqa: E402


def evaluate(files, net=None) -> dict:
    total = MotionPredictor(net)
    for f in files:
        mp = MotionPredictor(net)
        mp.stats, mp.stats_g = total.stats, total.stats_g   # pool scores across drives
        for t, yaw, speed, objs in frames(f):
            mp.step(t, yaw, objs, speed)
    return total.report()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--net", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None, help="also write the report here")
    args = ap.parse_args()
    files = drive_files(args.paths)
    if not files:
        print("no .jsonl drives found", file=sys.stderr)
        return 1
    r = evaluate(files, MotionNet.load(args.net) if args.net else None)
    print(f"{len(files)} drive(s)")
    for k, v in r.items():
        line = f"  {k:<22} ADE {v['ade']:.2f} m  FDE {v['fde']:.2f} m  (n={v['n']})"
        print(line)
        if "per_h" in v:
            print("  " + " " * 22 + " per horizon: " + ", ".join(f"{h} {e:.2f}" for h, e in v["per_h"].items()))
    st = r.get("static", {}).get("fde")
    for m in ("cv", "net"):
        if m in r and st:
            print(f"  skill vs static ({m}): {1 - r[m]['fde'] / st:+.0%} at 3 s")
    if args.json:
        args.json.write_text(json.dumps(r, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
