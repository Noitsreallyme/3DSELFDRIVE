#!/usr/bin/env python3
"""Convert open lane datasets into our lane format (one JSON per image).

Our format (lanes/<split>/<stem>.json):
  {"image": "/abs/path.jpg", "w": 1280, "h": 720,
   "lanes": [{"slot": 0..3, "pts": [[x, y], ...], "type": 0..3 or -1}]}
Slots (ego-relative, left to right): 0 = left-left, 1 = ego-left, 2 = ego-right, 3 = right-right.
Types: 0 solid white, 1 dashed white, 2 solid/double yellow, 3 dashed yellow, -1 unknown.

  BDD100K lane labels (same ETH host + license as the detection data, see runpod/get_bdd100k.sh)
    python data/convert_lanes.py bdd --root /workspace/data/bdd100k --split train --out /workspace/data/lanes/bdd_train
  TuSimple (label_data_*.json from the TuSimple lane benchmark)
    python data/convert_lanes.py tusimple --root /workspace/data/tusimple --out /workspace/data/lanes/tusimple

BDD100K draws many painted lines as two polylines (one per paint edge); those are merged.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

NUM_SLOTS = 4
# x position of the lane line at the image bottom decides its slot relative to the camera center
SLOT_NAMES = ["left-left", "ego-left", "ego-right", "right-right"]


def bezier(p0, p1, p2, p3, n=12):
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def poly_points(vertices, types: str) -> np.ndarray:
    """BDD poly2d: 'L' = vertex, 'C' = cubic bezier control point (pattern L C C L)."""
    v = np.asarray(vertices, np.float32)
    if not types or "C" not in types:
        return v
    out = [v[0:1]]
    i = 0
    while i < len(v) - 1:
        if i + 3 < len(v) and types[i + 1] == "C" and types[i + 2] == "C":
            out.append(bezier(v[i], v[i + 1], v[i + 2], v[i + 3])[1:])
            i += 3
        else:
            out.append(v[i + 1:i + 2])
            i += 1
    return np.concatenate(out)


def resample_rows(pts: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """x at each y (NaN outside the line's vertical extent)."""
    pts = pts[np.argsort(pts[:, 1])]
    if len(pts) < 2 or pts[-1, 1] - pts[0, 1] < 1:
        return np.full(len(ys), np.nan)
    _, idx = np.unique(pts[:, 1], return_index=True)
    pts = pts[idx]
    xs = np.interp(ys, pts[:, 1], pts[:, 0], left=np.nan, right=np.nan)
    return xs


def bottom_x(pts: np.ndarray, h: float) -> float:
    """Extrapolate the line to the image bottom using its lowest 40% of points."""
    pts = pts[np.argsort(pts[:, 1])]
    low = pts[int(len(pts) * 0.6):] if len(pts) >= 5 else pts
    if len(low) < 2 or np.ptp(low[:, 1]) < 1:
        return float(low[-1, 0])
    a, b = np.polyfit(low[:, 1], low[:, 0], 1)
    return float(a * h + b)


def assign_slots(lines: list[tuple[np.ndarray, int]], w: float, h: float) -> list[dict]:
    """Pick up to 2 lines left and 2 right of the camera center, by bottom-x."""
    cx = w / 2
    scored = [(bottom_x(p, h), p, t) for p, t in lines]
    left = sorted([s for s in scored if s[0] < cx], key=lambda s: -s[0])[:2]   # nearest first
    right = sorted([s for s in scored if s[0] >= cx], key=lambda s: s[0])[:2]
    out = []
    for k, s in enumerate(left):
        out.append({"slot": 1 - k, "pts": s[1].round(1).tolist(), "type": s[2]})
    for k, s in enumerate(right):
        out.append({"slot": 2 + k, "pts": s[1].round(1).tolist(), "type": s[2]})
    return out


def merge_double_edges(lines: list[tuple[np.ndarray, int]], h: float, tol: float) -> list[tuple[np.ndarray, int]]:
    """Merge polylines that run side by side within `tol` px (two edges of one painted line)."""
    ys = np.linspace(h * 0.45, h - 1, 24)
    xs = [resample_rows(p, ys) for p, _ in lines]
    used = [False] * len(lines)
    out = []
    for i in range(len(lines)):
        if used[i]:
            continue
        group = [i]
        for j in range(i + 1, len(lines)):
            if used[j]:
                continue
            both = ~np.isnan(xs[i]) & ~np.isnan(xs[j])
            if both.sum() >= 3 and np.nanmedian(np.abs(xs[i][both] - xs[j][both])) < tol:
                group.append(j)
                used[j] = True
        if len(group) == 1:
            out.append(lines[i])
        else:
            stack = np.stack([xs[g] for g in group])
            with np.errstate(all='ignore'), __import__('warnings').catch_warnings():
                __import__('warnings').simplefilter('ignore', RuntimeWarning)
                mx = np.nanmean(stack, 0)
            ok = ~np.isnan(mx)
            if ok.sum() >= 2:
                out.append((np.stack([mx[ok], ys[ok]], 1), lines[i][1]))
    return out


def bdd_type(cat: str, attrs: dict) -> int:
    cat = (cat or "").lower()
    style = (attrs or {}).get("laneStyle", attrs.get("style", "") if attrs else "")
    dashed = "dash" in str(style).lower()
    yellow = "yellow" in cat
    if "white" in cat or "yellow" in cat:
        return (2 if yellow else 0) + (1 if dashed else 0)
    return -1


def convert_bdd(root: Path, split: str, out: Path) -> int:
    cands = list((root / "labels").rglob(f"lane_{split}.json"))
    if not cands:
        print(f"no lane_{split}.json under {root}/labels (download the lane labels zip)", file=sys.stderr)
        return 0
    img_dir = root / "images" / "100k" / split
    W, H = 1280, 720
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for item in json.loads(cands[0].read_text()):
        lines = []
        for lab in item.get("labels") or []:
            cat = lab.get("category", "")
            attrs = lab.get("attributes") or {}
            direction = str(attrs.get("laneDirection", attrs.get("direction", "parallel"))).lower()
            if "vertical" in direction or "crosswalk" in cat or "curb" in cat:
                continue  # stop lines / crosswalks / curbs are not driving lanes
            for poly in lab.get("poly2d") or []:
                pts = poly_points(poly.get("vertices", []), poly.get("types", ""))
                if len(pts) >= 2 and np.ptp(pts[:, 1]) > 20:
                    lines.append((pts, bdd_type(cat, attrs)))
        src = img_dir / item["name"]
        if not src.exists():
            continue
        lines = merge_double_edges(lines, H, tol=18)
        lanes = assign_slots(lines, W, H)
        (out / f"{Path(item['name']).stem}.json").write_text(json.dumps(
            {"image": str(src.resolve()), "w": W, "h": H, "lanes": lanes}))
        n += 1
    return n


def convert_tusimple(root: Path, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for lbl in sorted(root.rglob("*.json")):
        for line in lbl.read_text().splitlines():
            if not line.strip().startswith("{"):
                continue
            d = json.loads(line)
            if "raw_file" not in d:
                continue
            ys = np.asarray(d["h_samples"], np.float32)
            lines = []
            for xs in d["lanes"]:
                xs = np.asarray(xs, np.float32)
                ok = xs >= 0
                if ok.sum() >= 2:
                    lines.append((np.stack([xs[ok], ys[ok]], 1), -1))
            src = root / d["raw_file"]
            if not src.exists():
                continue
            lanes = assign_slots(lines, 1280, 720)
            stem = d["raw_file"].replace("/", "_").rsplit(".", 1)[0]
            (out / f"{stem}.json").write_text(json.dumps({"image": str(src.resolve()), "w": 1280, "h": 720, "lanes": lanes}))
            n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["bdd", "tusimple"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default="train")
    args = ap.parse_args()
    n = convert_bdd(args.root, args.split, args.out) if args.dataset == "bdd" else convert_tusimple(args.root, args.out)
    print(f"{args.dataset}: wrote {n} lane annotations to {args.out}")
    return 0 if n else 1


if __name__ == "__main__":
    sys.exit(main())
