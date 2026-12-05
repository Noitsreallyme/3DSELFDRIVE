"""SDLane: our own lane-line model (row-anchor classification), random init.

Instead of segmenting pixels, for each of R fixed image rows and each of 4 lane
slots (left-left, ego-left, ego-right, right-right) the net classifies which of
G horizontal cells the line crosses, or "absent". That is one global decision
per row, so it sees through occlusions and worn paint, and decoding is a
softmax-expectation per row: trivial and fast on a phone.

    image 384x224 (stretched, RGB 0..255) -> SDNet backbone (ours) -> stride-32 map
      -> 1x1 conv to 8 ch -> flatten -> FC 512 -> FC (G+1)*R*4   location logits
                                                   -> FC 4*5      line type per slot

Line types: solid white, dashed white, solid/double yellow, dashed yellow, + "none".
"""
from __future__ import annotations

import torch
import torch.nn as nn

from model import MEAN, STD, SDNetBackbone, conv_bn

NUM_SLOTS = 4
NUM_TYPES = 4  # + 1 "no line" class in the head


class LaneConfig:
    def __init__(self, w: int = 384, h: int = 224, rows: int = 18, cells: int = 100, row_top: float = 0.42):
        self.w, self.h, self.rows, self.cells, self.row_top = w, h, rows, cells, row_top

    def row_ys(self, img_h: float) -> list[float]:
        """Anchor rows in image pixels (lower part of the frame, where the road is)."""
        top = self.row_top * img_h
        return [top + (img_h - 1 - top) * i / (self.rows - 1) for i in range(self.rows)]

    def to_dict(self):
        return dict(w=self.w, h=self.h, rows=self.rows, cells=self.cells, row_top=self.row_top)


class SDLane(nn.Module):
    def __init__(self, cfg: LaneConfig, width: float = 1.0, hidden: int = 512):
        super().__init__()
        self.cfg = cfg
        self.backbone = SDNetBackbone(width)
        c = self.backbone.out_channels[-1]
        self.reduce = conv_bn(c, 8, 1)
        feat = 8 * (cfg.h // 32) * (cfg.w // 32)
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(feat, hidden), nn.ReLU(inplace=True), nn.Dropout(0.1))
        self.loc = nn.Linear(hidden, (cfg.cells + 1) * cfg.rows * NUM_SLOTS)
        self.typ = nn.Linear(hidden, NUM_SLOTS * (NUM_TYPES + 1))
        self.register_buffer("in_scale", torch.tensor([1 / (255.0 * s) for s in STD]).view(1, 3, 1, 1))
        self.register_buffer("in_shift", torch.tensor([-m / s for m, s in zip(MEAN, STD)]).view(1, 3, 1, 1))

    def forward(self, x):
        """x: RGB 0..255 [B,3,H,W] -> loc [B, G+1, R, 4], typ [B, 5, 4]"""
        f = self.backbone(x * self.in_scale + self.in_shift)[-1]
        h = self.fc(self.reduce(f))
        B = x.shape[0]
        loc = self.loc(h).view(B, self.cfg.cells + 1, self.cfg.rows, NUM_SLOTS)
        typ = self.typ(h).view(B, NUM_TYPES + 1, NUM_SLOTS)
        return loc, typ


class LaneExportWrapper(nn.Module):
    """Phone graph: softmaxed probabilities, one flat output for easy C++ indexing.
    out0 = [ (G+1)*R*4 location probs (layout [G+1][R][4]) | 5*4 type probs (layout [5][4]) ]"""

    def __init__(self, m: SDLane):
        super().__init__()
        self.m = m

    def forward(self, x):
        loc, typ = self.m(x)
        return torch.cat([torch.softmax(loc, 1).flatten(1), torch.softmax(typ, 1).flatten(1)], 1)


def decode(loc_prob: torch.Tensor, cfg: LaneConfig, img_w: float, img_h: float, min_rows: int = 4):
    """loc_prob [G+1, R, 4] (softmaxed) -> per slot: list of (x, y) in image pixels (empty if absent).
    Mirrors the phone decoder: a row counts if P(absent) < 0.5; x = expectation over cells."""
    G = cfg.cells
    ys = cfg.row_ys(img_h)
    cell_x = (torch.arange(G, dtype=torch.float32) + 0.5) / G * img_w
    out = []
    for s in range(NUM_SLOTS):
        p = loc_prob[:, :, s]  # [G+1, R]
        pts = []
        for r in range(cfg.rows):
            if p[G, r] >= 0.5:
                continue
            q = p[:G, r]
            # expectation around the argmax (+-5 cells) so a far second peak can't pull it
            k = int(q.argmax())
            lo, hi = max(0, k - 5), min(G, k + 6)
            w = q[lo:hi]
            x = float((w * cell_x[lo:hi]).sum() / w.sum().clamp(min=1e-6))
            pts.append((x, ys[r]))
        out.append(pts if len(pts) >= min_rows else [])
    return out
