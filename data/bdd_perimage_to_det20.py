#!/usr/bin/env python3
"""Adapt BDD100K's 2018 per-image labels to the files our converters read.

The Berkeley mirror ships bdd100k_labels.zip with the 2018 schema:
  labels/bdd100k_labels_images_{train,val}.json
    [{name, attributes, labels: [{category, attributes, box2d | poly2d}]}]
This writes, next to it:
  labels/det_20/det_{split}.json            (det_20 category names, box2d only)
  labels/lane/polygons/lane_{split}.json    (lane markings: category = lane type,
                                             attributes.laneDirection / laneStyle)

    python data/bdd_perimage_to_det20.py --root /workspace/data/bdd100k

Idempotent: existing outputs are kept unless --force.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DET_MAP = {  # 2018 name -> det_20 name
    "person": "pedestrian", "rider": "rider", "car": "car", "truck": "truck", "bus": "bus",
    "train": "train", "motor": "motorcycle", "bike": "bicycle",
    "traffic light": "traffic light", "traffic sign": "traffic sign",
}
LANE_TYPES = {"crosswalk", "double other", "double white", "double yellow", "road curb",
              "single other", "single white", "single yellow"}


def lane_category(lab: dict) -> str | None:
    cat = (lab.get("category") or "").lower()
    attrs = lab.get("attributes") or {}
    if cat.startswith("lane/"):
        return cat.split("/", 1)[1]
    if cat in LANE_TYPES:
        return cat
    if cat == "lane":
        t = str(attrs.get("laneType", attrs.get("laneTypes", ""))).lower()
        return t if t else "single other"
    return None


def convert(src: Path, det_out: Path, lane_out: Path) -> tuple[int, int, int]:
    items = json.loads(src.read_text())
    det, lanes = [], []
    for it in items:
        dl, ll = [], []
        for lab in it.get("labels") or []:
            attrs = dict(lab.get("attributes") or {})
            cat = (lab.get("category") or "").lower()
            if lab.get("box2d") and cat in DET_MAP:
                # 2018 uses trafficLightColor too; keep the attribute as-is
                dl.append({"category": DET_MAP[cat], "attributes": attrs, "box2d": lab["box2d"]})
                continue
            lc = lane_category(lab)
            if lc and lab.get("poly2d"):
                poly = lab["poly2d"]
                # 2018 poly2d is a list of {vertices, types, closed}; very old dumps use a bare vertex list
                if poly and isinstance(poly[0], list):
                    poly = [{"vertices": poly, "types": "L" * len(poly), "closed": False}]
                attrs.setdefault("laneDirection", "parallel")
                attrs.setdefault("laneStyle", "solid")
                ll.append({"category": lc, "attributes": attrs, "poly2d": poly})
        det.append({"name": it["name"], "attributes": it.get("attributes", {}), "labels": dl})
        if ll:
            lanes.append({"name": it["name"], "labels": ll})
    det_out.parent.mkdir(parents=True, exist_ok=True)
    lane_out.parent.mkdir(parents=True, exist_ok=True)
    det_out.write_text(json.dumps(det))
    lane_out.write_text(json.dumps(lanes))
    return len(items), len(det), len(lanes)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="the bdd100k/ folder")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    lbl = args.root / "labels"
    ok = True
    for split in ("train", "val"):
        src = lbl / f"bdd100k_labels_images_{split}.json"
        det_out = lbl / "det_20" / f"det_{split}.json"
        lane_out = lbl / "lane" / "polygons" / f"lane_{split}.json"
        if det_out.exists() and lane_out.exists() and not args.force:
            print(f"{split}: already converted")
            continue
        if not src.exists():
            print(f"{split}: {src} missing", file=sys.stderr)
            ok = False
            continue
        n, nd, nl = convert(src, det_out, lane_out)
        print(f"{split}: {n} images -> det {nd}, lane {nl}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
