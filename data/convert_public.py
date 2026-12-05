#!/usr/bin/env python3
"""Phase 1: convert open public datasets into our YOLO-format class space.

Each converter writes <out>/images/*.jpg (symlinks by default) and
<out>/labels/*.txt using configs/classes.yaml ids.

  LISA Traffic Light (Kaggle mirror, CC BY-NC-SA 4.0)
    python data/convert_public.py lisa  --root LISA/ --out public/lisa
  BDD100K detection (det_20 JSON; non-commercial research license)
    python data/convert_public.py bdd   --root bdd100k/ --split train --out public/bdd_train

Licenses are non-commercial: fine for this personal project, re-check before
any public release.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_classes, name_to_id, write_yolo_label, xyxy_to_yolo  # noqa: E402

import cv2  # noqa: E402

# ---- LISA: tags in Annotations/**/frameAnnotationsBOX.csv ----
LISA_TAGS = {
    "stop": "tl_red", "stopLeft": "tl_red",
    "warning": "tl_yellow", "warningLeft": "tl_yellow",
    "go": "tl_green", "goLeft": "tl_green", "goForward": "tl_green",
}

# ---- BDD100K det_20 categories ----
BDD_CATS = {
    "car": "car", "truck": "truck", "bus": "bus", "motorcycle": "motorcycle",
    "bicycle": "bicycle", "pedestrian": "person", "rider": "person",
    "traffic sign": None,  # BDD doesn't split stop signs out; skip
}
BDD_TL = {"red": "tl_red", "yellow": "tl_yellow", "green": "tl_green", "none": "tl_off"}


def place_image(src: Path, dst: Path, copy: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(src.resolve(), dst)


def convert_lisa(root: Path, out: Path, copy: bool, n2i: dict[str, int]) -> int:
    per_image: dict[str, list] = defaultdict(list)
    img_index = {p.name: p for p in root.rglob("*.jpg")}
    for csv_path in root.rglob("frameAnnotationsBOX.csv"):
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f, delimiter=";"):
                tag = LISA_TAGS.get(row["Annotation tag"])
                if tag is None:
                    continue
                name = Path(row["Filename"]).name
                per_image[name].append((n2i[tag],
                                        float(row["Upper left corner X"]), float(row["Upper left corner Y"]),
                                        float(row["Lower right corner X"]), float(row["Lower right corner Y"])))
    n = 0
    for name, boxes in per_image.items():
        src = img_index.get(name)
        if src is None:
            continue
        h, w = cv2.imread(str(src)).shape[:2]
        stem = f"lisa_{src.parent.name}_{src.stem}"
        place_image(src, out / "images" / f"{stem}.jpg", copy)
        write_yolo_label(out / "labels" / f"{stem}.txt",
                         [(c, *xyxy_to_yolo(x1, y1, x2, y2, w, h)) for c, x1, y1, x2, y2 in boxes])
        n += 1
    return n


def convert_bdd(root: Path, split: str, out: Path, copy: bool, n2i: dict[str, int]) -> int:
    ann = root / "labels" / "det_20" / f"det_{split}.json"
    img_dir = root / "images" / "100k" / split
    W, H = 1280, 720  # all BDD100K images are 1280x720
    n = 0
    for item in json.loads(ann.read_text()):
        rows = []
        for lab in item.get("labels") or []:
            cat, box = lab.get("category"), lab.get("box2d")
            if box is None:
                continue
            if cat == "traffic light":
                ours = BDD_TL.get((lab.get("attributes") or {}).get("trafficLightColor", "none"), "tl_off")
            else:
                ours = BDD_CATS.get(cat)
            if ours is None:
                continue
            rows.append((n2i[ours], *xyxy_to_yolo(box["x1"], box["y1"], box["x2"], box["y2"], W, H)))
        src = img_dir / item["name"]
        if not src.exists():
            continue
        stem = f"bdd_{Path(item['name']).stem}"
        place_image(src, out / "images" / f"{stem}.jpg", copy)
        write_yolo_label(out / "labels" / f"{stem}.txt", rows)
        n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["lisa", "bdd"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default="train", help="bdd only: train or val")
    ap.add_argument("--copy", action="store_true", help="copy images instead of symlinking")
    args = ap.parse_args()

    names, _ = load_classes()
    n2i = name_to_id(names)
    if args.dataset == "lisa":
        n = convert_lisa(args.root, args.out, args.copy, n2i)
    else:
        n = convert_bdd(args.root, args.split, args.out, args.copy, n2i)
    print(f"{args.dataset}: wrote {n} labeled images to {args.out}")
    return 0 if n else 1


if __name__ == "__main__":
    sys.exit(main())
