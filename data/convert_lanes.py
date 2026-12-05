#!/usr/bin/env python3
"""Convert open lane datasets into our lane format (one JSON per image).

Our format v2 (lanes/<split>/<stem>.json):
  {"v": 2, "image": "/abs/path.jpg", "w": 1280, "h": 720,
   "lanes": [{"slot": 0..5, "pts": [[x, y], ...], "type": 0..6 or -1}],
   "cross": [{"kind": 0|1, "y": px, "x1": px, "x2": px}]}
Slots: 0 = left-left, 1 = ego-left, 2 = ego-right, 3 = right-right lane line (ego-relative),
       4 = left road edge (curb), 5 = right road edge (curb).
Types: 0 solid white, 1 dashed white, 2 double white, 3 solid yellow, 4 dashed yellow,
       5 double yellow, 6 other (e.g. "single/double other"), -1 unknown.
       BDD100K styles are solid / dashed; dotted lines (Botts' dots) are labeled as dashed there.
cross: markings across the road nearest the car; kind 0 = stop line, 1 = crosswalk.

  BDD100K lane labels (same ETH host + license as the detection data, see runpod/get_bdd100k.sh)
    python data/convert_lanes.py bdd --root /workspace/data/bdd100k --split train --out /workspace/data/lanes/v2_bdd_train
  TuSimple (label_data_*.json from the TuSimple lane benchmark)
    python data/convert_lanes.py tusimple --root /workspace/data/tusimple --out /workspace/data/lanes/tusimple

BDD100K draws many painted lines as two polylines (one per paint edge); those are merged.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

NUM_SLOTS = 6
SLOT_NAMES = ["left-left", "ego-left", "ego-right", "right-right", "left-edge", "right-edge"]
TYPE_NAMES = ["solid_white", "dashed_white", "double_white", "solid_yellow", "dashed_yellow", "double_yellow", "other"]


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


def assign_slots(lines: list[tuple[np.ndarray, int]], w: float, h: float, curbs=None) -> list[dict]:
    """Pick up to 2 lines left and 2 right of the camera center (by bottom-x), plus the nearest curb each side."""
    cx = w / 2
    out_c = []
    if curbs:
        cs = [(bottom_x(p, h), p) for p in curbs]
        lc = sorted([c for c in cs if c[0] < cx], key=lambda c: -c[0])[:1]
        rc = sorted([c for c in cs if c[0] >= cx], key=lambda c: c[0])[:1]
        out_c = [{"slot": 4, "pts": c[1].astype(np.float64).round(1).tolist(), "type": -1} for c in lc] + \
                [{"slot": 5, "pts": c[1].astype(np.float64).round(1).tolist(), "type": -1} for c in rc]
    scored = [(bottom_x(p, h), p, t) for p, t in lines]
    left = sorted([s for s in scored if s[0] < cx], key=lambda s: -s[0])[:2]   # nearest first
    right = sorted([s for s in scored if s[0] >= cx], key=lambda s: s[0])[:2]
    out = []
    for k, s in enumerate(left):
        out.append({"slot": 1 - k, "pts": s[1].astype(np.float64).round(1).tolist(), "type": s[2]})
    for k, s in enumerate(right):
        out.append({"slot": 2 + k, "pts": s[1].astype(np.float64).round(1).tolist(), "type": s[2]})
    return out + out_c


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
    attrs = attrs or {}
    style = str(attrs.get("laneStyle", attrs.get("style", ""))).lower()
    dashed = "dash" in style or "dot" in style
    if "white" in cat or "yellow" in cat:
        base = 3 if "yellow" in cat else 0
        if "double" in cat:
            return base + 2
        return base + (1 if dashed else 0)
    if "other" in cat:
        return 6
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
        lines, curbs, cross = [], [], []
        for lab in item.get("labels") or []:
            cat = (lab.get("category", "") or "").lower()
            attrs = lab.get("attributes") or {}
            direction = str(attrs.get("laneDirection", attrs.get("direction", "parallel"))).lower()
            for poly in lab.get("poly2d") or []:
                pts = poly_points(poly.get("vertices", []), poly.get("types", ""))
                if len(pts) < 2:
                    continue
                if "crosswalk" in cat or "vertical" in direction:
                    # across the road: keep the edge nearest the car (largest y) and its x-extent
                    if np.ptp(pts[:, 0]) > 30:
                        cross.append({"kind": 1 if "crosswalk" in cat else 0, "y": float(pts[:, 1].max()),
                                      "x1": float(pts[:, 0].min()), "x2": float(pts[:, 0].max())})
                elif "curb" in cat:
                    if np.ptp(pts[:, 1]) > 20:
                        curbs.append(pts)
                elif np.ptp(pts[:, 1]) > 20:
                    lines.append((pts, bdd_type(cat, attrs)))
        src = img_dir / item["name"]
        if not src.exists():
            continue
        lines = merge_double_edges(lines, H, tol=18)
        lanes = assign_slots(lines, W, H, curbs=[p for p, _ in merge_double_edges([(c, -1) for c in curbs], H, tol=25)])
        # nearest stop line / crosswalk of each kind that crosses the image center column region
        near = {}
        for c in cross:
            if c["x1"] < W * 0.7 and c["x2"] > W * 0.3 and c["y"] > near.get(c["kind"], {"y": -1})["y"]:
                near[c["kind"]] = c
        (out / f"{Path(item['name']).stem}.json").write_text(json.dumps(
            {"v": 2, "image": os.path.abspath(src), "w": W, "h": H, "lanes": lanes,
             "cross": [{k: round(v, 1) if isinstance(v, float) else v for k, v in c.items()} for c in near.values()]}))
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
            (out / f"{stem}.json").write_text(json.dumps({"v": 2, "image": os.path.abspath(src), "w": 1280, "h": 720,
                                                          "lanes": lanes, "cross": None}))
            n += 1
    return n


def stats(d: Path) -> int:
    """Label coverage of a converted dir: line types, road edges, stop lines, crosswalks."""
    from collections import Counter
    types, slots, cross = Counter(), Counter(), Counter()
    n = 0
    for f in d.glob("*.json"):
        j = json.loads(f.read_text())
        n += 1
        for l in j["lanes"]:
            slots[SLOT_NAMES[l["slot"]]] += 1
            if l["slot"] < 4:
                types[TYPE_NAMES[l["type"]] if l["type"] >= 0 else "unknown"] += 1
        for c in j.get("cross") or []:
            cross[["stop_line", "crosswalk"][c["kind"]]] += 1
    print(f"{d}: {n} images")
    print("  line types: " + ", ".join(f"{k} {v}" for k, v in types.most_common()))
    print("  slots:      " + ", ".join(f"{k} {v}" for k, v in slots.most_common()))
    print("  across:     " + (", ".join(f"{k} {v}" for k, v in cross.most_common()) or "none"))
    return 0 if n else 1


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "stats":
        return stats(Path(sys.argv[2]))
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
