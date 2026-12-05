"""Shared helpers for the data harness."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CLASSES_YAML = ROOT / "configs" / "classes.yaml"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_classes(path: Path = CLASSES_YAML) -> tuple[dict[int, str], dict[int, int]]:
    cfg = yaml.safe_load(Path(path).read_text())
    names = {int(k): v for k, v in cfg["names"].items()}
    coco_map = {int(k): int(v) for k, v in (cfg.get("coco_map") or {}).items()}
    return names, coco_map


def name_to_id(names: dict[int, str]) -> dict[str, int]:
    return {v: k for k, v in names.items()}


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXTS)


def xyxy_to_yolo(x1, y1, x2, y2, w, h) -> tuple[float, float, float, float]:
    """Pixel corners -> normalized YOLO (cx, cy, bw, bh), clipped to the image."""
    x1, x2 = max(0.0, min(x1, x2)), min(float(w), max(x1, x2))
    y1, y2 = max(0.0, min(y1, y2)), min(float(h), max(y1, y2))
    return ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)


def write_yolo_label(path: Path, rows: list[tuple[int, float, float, float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n" for c, cx, cy, bw, bh in rows))


def label_path_for(img: Path) -> Path:
    """images/x.jpg -> labels/x.txt (our layout), else x.txt beside the image (CVAT export)."""
    img = Path(img)
    if img.parent.name == "images":
        cand = img.parent.parent / "labels" / f"{img.stem}.txt"
        if cand.exists():
            return cand
    return img.with_suffix(".txt")
