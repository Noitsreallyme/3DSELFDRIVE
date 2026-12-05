#!/usr/bin/env python3
"""One-time downscale of training images (e.g. BDD100K 1280x720 -> 640x360), in parallel.

Full-size JPEG decoding starves the GPU on pods with a small CPU quota. Labels need
no change: detection labels are normalized (0..1) and lane JSONs store the original
w/h, which lane_data.py rescales from.

Detection sources (folders with images/ + labels/, from convert_public.py):
    python data/shrink.py det  /workspace/data/public/bdd_train /workspace/data/public/bdd_val --suffix _640
      -> /workspace/data/public/bdd_train_640/{images,labels}
Lane sources (folders of lane JSONs, from convert_lanes.py):
    python data/shrink.py lane /workspace/data/lanes/bdd_train /workspace/data/lanes/bdd_val --suffix _640
      -> /workspace/data/lanes/bdd_train_640/*.json pointing at /workspace/data/lanes/_img640/*.jpg

Idempotent: existing outputs are skipped, so an interrupted run can be resumed.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import IMG_EXTS, usable_cpus  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "train"))
from gpu_aug import jpeg_size  # noqa: E402

cv2.setNumThreads(1)
WIDTH = 640
QUALITY = 92


def shrink_one(job: tuple[str, str]) -> int:
    src, dst = job
    if os.path.exists(dst):
        return 0
    # IMREAD_REDUCED_COLOR_2 decodes straight to half size in libjpeg (much faster than full decode
    # + resize); only when the source is at least twice the target width.
    try:
        with open(src, "rb") as f:
            sw, _ = jpeg_size(f.read(65536))
    except (OSError, ValueError, struct.error):
        sw = 0
    img = cv2.imread(src, cv2.IMREAD_REDUCED_COLOR_2) if sw >= 2 * WIDTH else cv2.imread(src)
    if img is None:
        return -1
    h, w = img.shape[:2]
    if w != WIDTH:
        img = cv2.resize(img, (WIDTH, round(h * WIDTH / w)), interpolation=cv2.INTER_AREA)
    tmp = dst + ".tmp.jpg"
    cv2.imwrite(tmp, img, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
    os.replace(tmp, dst)
    return 1


def run(jobs: list[tuple[str, str]], procs: int) -> None:
    t0, done, bad = time.time(), 0, 0
    with Pool(procs) as pool:
        for i, r in enumerate(pool.imap_unordered(shrink_one, jobs, chunksize=64), 1):
            done += r == 1
            bad += r == -1
            if i % 5000 == 0:
                print(f"  {i}/{len(jobs)}  {i / (time.time() - t0):.0f} img/s", flush=True)
    print(f"  resized {done}, skipped {len(jobs) - done - bad}, unreadable {bad} in {time.time() - t0:.0f}s")


def det_sources(srcs: list[Path], suffix: str, procs: int) -> None:
    for src in srcs:
        dst = src.parent / f"{src.name}{suffix}"
        (dst / "images").mkdir(parents=True, exist_ok=True)
        lbl_link = dst / "labels"
        if not lbl_link.exists():
            os.symlink((src / "labels").resolve(), lbl_link)  # labels are resolution-independent
        jobs = []
        for p in sorted((src / "images").iterdir()):
            if p.suffix.lower() in IMG_EXTS:
                jobs.append((str(p.resolve()), str(dst / "images" / f"{p.stem}.jpg")))
        print(f"{src} -> {dst}: {len(jobs)} images")
        run(jobs, procs)


def lane_sources(srcs: list[Path], suffix: str, procs: int) -> None:
    for src in srcs:
        dst = src.parent / f"{src.name}{suffix}"
        img_dir = src.parent / f"_img{WIDTH}"
        dst.mkdir(parents=True, exist_ok=True)
        img_dir.mkdir(parents=True, exist_ok=True)
        jobs, metas = [], []
        for j in sorted(src.glob("*.json")):
            d = json.loads(j.read_text())
            out_img = img_dir / f"{Path(d['image']).stem}.jpg"
            jobs.append((d["image"], str(out_img)))
            d["image"] = str(out_img)
            metas.append((dst / j.name, d))
        print(f"{src} -> {dst}: {len(jobs)} images")
        run(jobs, procs)
        for path, d in metas:
            if Path(d["image"]).exists():
                path.write_text(json.dumps(d))


def main() -> int:
    global WIDTH
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["det", "lane"])
    ap.add_argument("sources", nargs="+", type=Path)
    ap.add_argument("--suffix", default="_640")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--procs", type=int, default=0, help="default: CPUs allowed by the container quota")
    args = ap.parse_args()
    WIDTH = args.width
    procs = args.procs or usable_cpus()
    print(f"using {procs} processes")
    (det_sources if args.kind == "det" else lane_sources)(args.sources, args.suffix, procs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
