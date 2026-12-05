#!/usr/bin/env python3
"""Phase 1: merge own + public sources into one train/val dataset.

Sources are folders with images/ and labels/ (convert_public.py output, or your
CVAT export unpacked next to the frames). Own footage is split by *video*, not by
frame, so near-identical frames from one drive never leak from train into val.

    python data/build_dataset.py --own cvat_export/ --public public/lisa public/bdd_train \
        --out dataset/ --val 0.15 --public-cap 20000

Writes dataset/{train,val}.txt, dataset/data.yaml and a class histogram.
"""
from __future__ import annotations

import argparse
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import label_path_for, list_images, load_classes  # noqa: E402

_FRAME_SUFFIX = re.compile(r"_\d{6}$")


def collect(src: Path) -> list[tuple[Path, Path]]:
    img_root = src / "images" if (src / "images").is_dir() else src
    lbl_root = src / "labels" if (src / "labels").is_dir() else src
    pairs = []
    for img in list_images(img_root):
        if "_duplicates" in img.parts:
            continue
        lbl = lbl_root / f"{img.stem}.txt"
        if not lbl.exists():
            lbl = img.with_suffix(".txt")  # CVAT YOLO export keeps txt beside the jpg
        if lbl.exists():
            pairs.append((img, lbl))
    return pairs


def video_of(img: Path) -> str:
    return _FRAME_SUFFIX.sub("", img.stem)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--own", type=Path, nargs="*", default=[])
    ap.add_argument("--public", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--public-cap", type=int, default=0, help="max public images per source (0 = all)")
    ap.add_argument("--own-repeat", type=int, default=2, help="oversample own footage N times in train")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    names, _ = load_classes()

    train: list[Path] = []
    val: list[Path] = []

    own = [p for s in args.own for p in collect(s)]
    videos = sorted({video_of(i) for i, _ in own})
    rng.shuffle(videos)
    n_val_vid = max(1, round(len(videos) * args.val)) if len(videos) > 1 else 0
    val_vids = set(videos[:n_val_vid])
    for img, _ in own:
        if video_of(img) in val_vids:
            val.append(img)
        else:
            train.extend([img] * args.own_repeat)

    for src in args.public:
        pairs = collect(src)
        rng.shuffle(pairs)
        if args.public_cap:
            pairs = pairs[: args.public_cap]
        k = round(len(pairs) * args.val)
        val += [i for i, _ in pairs[:k]]
        train += [i for i, _ in pairs[k:]]

    if not train:
        print("no labeled images found", file=sys.stderr)
        return 1
    rng.shuffle(train)

    args.out.mkdir(parents=True, exist_ok=True)
    # Absolute but NOT symlink-resolved: convert_public.py symlinks images/x.jpg -> the original
    # dataset file, and the label is found next to the *link* (../labels/x.txt). Resolving the
    # link would point into the raw dataset folder where no label exists (silent zero-box training).
    ab = lambda p: os.path.abspath(p)  # noqa: E731
    (args.out / "train.txt").write_text("".join(f"{ab(p)}\n" for p in train))
    (args.out / "val.txt").write_text("".join(f"{ab(p)}\n" for p in val))
    (args.out / "data.yaml").write_text(yaml.safe_dump({
        "path": str(args.out.resolve()), "train": "train.txt", "val": "val.txt",
        "nc": len(names), "names": [names[i] for i in sorted(names)],
    }, sort_keys=False))

    # Histogram through the exact path the trainer will use, so a broken lookup shows up here.
    hist: Counter = Counter()
    missing = 0
    for img in set(Path(ab(p)) for p in set(train) | set(val)):
        lbl = label_path_for(img)
        if lbl.exists():
            hist.update(int(l.split()[0]) for l in lbl.read_text().splitlines() if l.strip())
        else:
            missing += 1
    print(f"train={len(train)} val={len(val)} own_videos={len(videos)} (val videos={n_val_vid})")
    for i in sorted(names):
        flag = "  <-- low, label more" if hist[i] < 300 else ""
        print(f"  {names[i]:<11} {hist[i]:>7}{flag}")
    if missing:
        print(f"warning: {missing} images have no label file the trainer can find", file=sys.stderr)
    if sum(hist.values()) == 0:
        print("ERROR: zero boxes reachable from the image list; refusing to write a useless dataset", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
