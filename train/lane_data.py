"""Lane dataset: our JSON format (data/convert_lanes.py) -> row-anchor targets."""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from lane_model import NUM_SLOTS, NUM_TYPES, LaneConfig

# horizontal flip mirrors the slots: left-left <-> right-right, ego-left <-> ego-right
FLIP_SLOT = [3, 2, 1, 0]


def lane_xs(pts: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """x of the polyline at each anchor row; NaN where the line doesn't reach."""
    pts = pts[np.argsort(pts[:, 1])]
    _, idx = np.unique(pts[:, 1], return_index=True)
    pts = pts[idx]
    if len(pts) < 2:
        return np.full(len(ys), np.nan)
    return np.interp(ys, pts[:, 1], pts[:, 0], left=np.nan, right=np.nan)


class LaneDataset(Dataset):
    def __init__(self, list_file: Path, cfg: LaneConfig, train: bool):
        root = Path(list_file).parent
        self.items = [Path(l) if Path(l).is_absolute() else root / l for l in Path(list_file).read_text().split() if l]
        self.cfg, self.train = cfg, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        d = json.loads(self.items[i].read_text())
        img = cv2.imread(d["image"])
        cfg = self.cfg
        if img is None:
            img = np.full((d["h"], d["w"], 3), 114, np.uint8)
        H, W = img.shape[:2]
        sx, sy = W / d["w"], H / d["h"]
        lanes = [(l["slot"], np.asarray(l["pts"], np.float32) * [sx, sy], l.get("type", -1)) for l in d["lanes"]]

        # geometric aug: small zoom/shift (keeps the horizon roughly in place) + flip
        flip = False
        if self.train:
            s = random.uniform(1.0, 1.15)
            tx = random.uniform(-0.05, 0.05) * W - (s - 1) * W / 2
            ty = random.uniform(-0.04, 0.04) * H - (s - 1) * H / 2
            M = np.array([[s, 0, tx], [0, s, ty]], np.float32)
            img = cv2.warpAffine(img, M, (W, H), borderValue=(114, 114, 114))
            lanes = [(sl, p * s + [tx, ty], t) for sl, p, t in lanes]
            flip = random.random() < 0.5
            if flip:
                img = img[:, ::-1].copy()
                lanes = [(FLIP_SLOT[sl], np.stack([W - 1 - p[:, 0], p[:, 1]], 1), t) for sl, p, t in lanes]
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 1] *= random.uniform(0.7, 1.3)
            hsv[..., 2] *= random.uniform(0.55, 1.4)
            img = cv2.cvtColor(hsv.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)  # no hue jitter: yellow stays yellow

        ys = np.asarray(cfg.row_ys(H), np.float32)
        loc = np.full((cfg.rows, NUM_SLOTS), cfg.cells, np.int64)      # default: absent
        typ = np.full((NUM_SLOTS,), NUM_TYPES, np.int64)                 # default: no line
        typ_known = np.ones((NUM_SLOTS,), np.float32)
        for sl, p, t in lanes:
            xs = lane_xs(p, ys)
            ok = ~np.isnan(xs) & (xs >= 0) & (xs < W)
            if ok.sum() < 2:
                continue
            loc[ok, sl] = np.clip((xs[ok] / W * cfg.cells).astype(np.int64), 0, cfg.cells - 1)
            if t is None or t < 0:
                typ_known[sl] = 0.0
            else:
                typ[sl] = t
        x = cv2.resize(img, (cfg.w, cfg.h), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(cv2.cvtColor(x, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).copy()).float()
        return x, {"loc": torch.from_numpy(loc), "typ": torch.from_numpy(typ), "typ_known": torch.from_numpy(typ_known),
                   "W": torch.tensor(float(W)), "H": torch.tensor(float(H))}
