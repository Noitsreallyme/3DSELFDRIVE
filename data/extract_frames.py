#!/usr/bin/env python3
"""Phase 1: turn phone drive recordings into training frames.

Extracts ~1 frame every 0.5 s with ffmpeg, then drops near-duplicate frames
(stopped at a light, parked) so CVAT time isn't wasted on 40 copies of a red light.

    python data/extract_frames.py rides/*.mp4 --out frames/ --fps 2 --width 1280
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def extract(video: Path, out_dir: Path, fps: float, width: int, quality: int) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = out_dir / f"{video.stem}_%06d.jpg"
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(video),
        "-vf", f"fps={fps},scale={width}:-2",
        "-q:v", str(quality),
        str(pattern),
    ]
    subprocess.run(cmd, check=True)
    return sorted(out_dir.glob(f"{video.stem}_*.jpg"))


def thumb(path: Path) -> np.ndarray | None:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return cv2.resize(img, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)


def dedupe(frames: list[Path], threshold: float, trash: Path) -> int:
    """Move frames whose mean abs diff vs the last kept frame is below threshold."""
    trash.mkdir(parents=True, exist_ok=True)
    last = None
    dropped = 0
    for f in frames:
        t = thumb(f)
        if t is None:
            continue
        if last is not None and float(np.mean(np.abs(t - last))) < threshold:
            shutil.move(str(f), trash / f.name)
            dropped += 1
            continue
        last = t
    return dropped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=2.0, help="frames per second to keep (2 = one per 0.5 s)")
    ap.add_argument("--width", type=int, default=1280, help="output width; height keeps aspect")
    ap.add_argument("--quality", type=int, default=3, help="ffmpeg JPEG q (2=best, 31=worst)")
    ap.add_argument("--dedupe", type=float, default=4.0, help="mean pixel diff below which a frame is a duplicate; 0 disables")
    args = ap.parse_args()

    if shutil.which("ffmpeg") is None:
        print("ffmpeg not found on PATH", file=sys.stderr)
        return 1

    total = kept = 0
    for v in args.videos:
        frames = extract(v, args.out, args.fps, args.width, args.quality)
        dropped = dedupe(frames, args.dedupe, args.out / "_duplicates") if args.dedupe > 0 else 0
        total += len(frames)
        kept += len(frames) - dropped
        print(f"{v.name}: {len(frames)} frames, {dropped} duplicates set aside")
    print(f"done: kept {kept}/{total} frames in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
