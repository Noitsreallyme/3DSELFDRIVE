"""Read recorded drives (JSONL from Perception.startRecording, or predict/simulate.py)."""
from __future__ import annotations

import json
from pathlib import Path


def frames(path: Path):
    """Yields (t_s, yaw_rad, speed_mps (-1 unknown), [{id, cls, x, z}]) using the raw lifted positions when recorded."""
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        d = json.loads(line)
        objs = [{"id": o["id"], "cls": o["cls"], "x": o.get("rx", o["x"]), "z": o.get("rz", o["z"])} for o in d.get("objs", [])]
        yield d["t"] / 1000.0, d.get("yaw", 0.0), d.get("speed", -1.0), objs


def drive_files(paths) -> list[Path]:
    out = []
    for p in paths:
        p = Path(p)
        out += sorted(p.rglob("*.jsonl")) if p.is_dir() else [p]
    return out
