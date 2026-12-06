"""Dataset, augmentation and center-point targets for SDNet.

Training from random init needs strong augmentation: mosaic (4 images per
sample), random scale/translate, horizontal flip, brightness/contrast/saturation.
Hue is never jittered: it would turn red lights into yellow ones.
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))
from common import label_path_for  # noqa: E402
from gpu_aug import read_bytes  # noqa: E402

cv2.setNumThreads(1)  # dataloader workers: avoid 80 OpenCV threads fighting over a small CPU quota

FILL = 114
# Classes whose meaning flips under horizontal mirroring: none in our set
# (left-turn arrows are merged into plain states), so hflip is safe.


NCOL = 10  # cls, box (4), then optional 3D: sin(alpha), cos(alpha), log(L/Lp), log(W/Wp), log(H/Hp) (NaN = none)


def read_labels(img_path: Path) -> np.ndarray:
    """-> (N, 10) [cls, cx, cy, w, h, sin_a, cos_a, dL, dW, dH] normalized box; 3D columns NaN when the
    label line has only 5 values (most datasets). alpha = observed (local) yaw, see data/convert_zod.py."""
    p = label_path_for(img_path)
    if not p.exists():
        return np.zeros((0, NCOL), np.float32)
    out = []
    for l in p.read_text().splitlines():
        v = l.split()
        if len(v) >= 5:
            out.append([float(x) for x in v[:NCOL]] + [float("nan")] * (NCOL - min(len(v), NCOL)))
    return np.array(out, np.float32).reshape(-1, NCOL)


def _to_px(lab: np.ndarray, w: float, h: float) -> np.ndarray:
    """normalized labels -> (N, 10) [cls, x1, y1, x2, y2, 3D...] in pixels"""
    boxes = np.full((len(lab), NCOL), np.nan, np.float32)
    if len(lab):
        boxes[:, 0] = lab[:, 0]
        boxes[:, 1] = (lab[:, 1] - lab[:, 3] / 2) * w
        boxes[:, 2] = (lab[:, 2] - lab[:, 4] / 2) * h
        boxes[:, 3] = (lab[:, 1] + lab[:, 3] / 2) * w
        boxes[:, 4] = (lab[:, 2] + lab[:, 4] / 2) * h
        boxes[:, 5:] = lab[:, 5:]
    return boxes


def _hflip(boxes: np.ndarray, S: float) -> None:
    """mirror in place: x swaps, and the observed yaw changes sign (sin -> -sin)"""
    x1 = S - boxes[:, 3]
    boxes[:, 3] = S - boxes[:, 1]
    boxes[:, 1] = x1
    boxes[:, 5] = -boxes[:, 5]


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """Resize keeping aspect into size x size, top-left aligned (matches the app)."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = round(h * s), round(w * s)
    out = np.full((size, size, 3), FILL, np.uint8)
    out[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, s, 0, 0


def gaussian_radius(h: float, w: float, min_overlap: float = 0.7) -> float:
    """CenterNet radius so a center shifted by r still has IoU >= min_overlap."""
    a1, b1, c1 = 1, h + w, w * h * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(b1 ** 2 - 4 * a1 * c1)) / 2
    a2, b2, c2 = 4, 2 * (h + w), (1 - min_overlap) * w * h
    r2 = (b2 + math.sqrt(b2 ** 2 - 4 * a2 * c2)) / 2
    a3, b3, c3 = 4 * min_overlap, -2 * min_overlap * (h + w), (min_overlap - 1) * w * h
    r3 = (b3 + math.sqrt(b3 ** 2 - 4 * a3 * c3)) / 2
    return min(r1, r2, r3)


def draw_gaussian(hm: np.ndarray, cx: int, cy: int, r: int) -> None:
    d = 2 * r + 1
    sigma = d / 6
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    g = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    H, W = hm.shape
    l, ri = min(cx, r), min(W - cx, r + 1)
    t, b = min(cy, r), min(H - cy, r + 1)
    np.maximum(hm[cy - t:cy + b, cx - l:cx + ri], g[r - t:r + b, r - l:r + ri], out=hm[cy - t:cy + b, cx - l:cx + ri])


class DriveDataset(Dataset):
    def __init__(self, list_file: Path, imgsz: int, nc: int, train: bool, stride: int = 4,
                 max_objs: int = 128, mosaic: float = 0.5, min_box_px: float = 2.0, gpu: bool = False):
        root = Path(list_file).parent
        self.files = [Path(l) if Path(l).is_absolute() else root / l
                      for l in Path(list_file).read_text().split() if l]
        self.imgsz, self.nc, self.train, self.stride = imgsz, nc, train, stride
        self.max_objs, self.mosaic, self.min_box_px = max_objs, mosaic, min_box_px
        self.gpu = gpu  # True: return JPEG bytes + affine params; gpu_aug.GpuAssembler builds pixels on the GPU

    def __len__(self):
        return len(self.files)

    # ---------- loading ----------
    def _load(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """-> image BGR, boxes (N,5) [cls, x1, y1, x2, y2] in pixels."""
        img = cv2.imread(str(self.files[i]))
        if img is None:
            img = np.full((self.imgsz, self.imgsz, 3), FILL, np.uint8)
        h, w = img.shape[:2]
        return img, _to_px(read_labels(self.files[i]), w, h)

    def _affine(self, img, boxes, out_size, scale, tx, ty):
        """Scale + translate into an out_size canvas."""
        M = np.array([[scale, 0, tx], [0, scale, ty]], np.float32)
        out = cv2.warpAffine(img, M, (out_size, out_size), borderValue=(FILL, FILL, FILL))
        b = boxes.copy()
        b[:, [1, 3]] = b[:, [1, 3]] * scale + tx
        b[:, [2, 4]] = b[:, [2, 4]] * scale + ty
        return out, b

    def _single(self, i):
        img, boxes = self._load(i)
        S = self.imgsz
        s = S / max(img.shape[:2])
        if self.train:
            s *= random.uniform(0.6, 1.5)
            nw, nh = img.shape[1] * s, img.shape[0] * s
            tx = random.uniform(min(0, S - nw), max(0, S - nw))
            ty = random.uniform(min(0, S - nh), max(0, S - nh))
        else:
            tx = ty = 0.0
        return self._affine(img, boxes, S, s, tx, ty)

    def _mosaic(self, i):
        S = self.imgsz
        idx = [i] + [random.randrange(len(self)) for _ in range(3)]
        xc, yc = int(random.uniform(0.3, 0.7) * S), int(random.uniform(0.3, 0.7) * S)
        canvas = np.full((S, S, 3), FILL, np.uint8)
        all_b = []
        quads = [(0, 0, xc, yc), (xc, 0, S, yc), (0, yc, xc, S), (xc, yc, S, S)]
        for k, (x1, y1, x2, y2) in zip(idx, quads):
            img, b = self._load(k)
            s = S / max(img.shape[:2]) * random.uniform(0.5, 1.0)
            qw, qh = x2 - x1, y2 - y1
            # random crop of the scaled image into the quadrant
            nw, nh = img.shape[1] * s, img.shape[0] * s
            ox = x1 - random.uniform(0, max(0, nw - qw))
            oy = y1 - random.uniform(0, max(0, nh - qh))
            warped, b = self._affine(img, b, S, s, ox, oy)
            canvas[y1:y2, x1:x2] = warped[y1:y2, x1:x2]
            b[:, [1, 3]] = b[:, [1, 3]].clip(x1, x2)
            b[:, [2, 4]] = b[:, [2, 4]].clip(y1, y2)
            all_b.append(b)
        return canvas, np.concatenate(all_b) if all_b else np.zeros((0, NCOL), np.float32)

    def _photometric(self, img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] *= random.uniform(0.7, 1.3)  # saturation
        hsv[..., 2] *= random.uniform(0.6, 1.4)  # brightness (night/day)
        img = cv2.cvtColor(hsv.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
        if random.random() < 0.3:
            k = random.choice([3, 5])
            img = cv2.GaussianBlur(img, (k, k), 0)  # motion/focus blur
        return img

    # ---------- GPU path: same geometry, but only bytes + matrices leave the worker ----------
    def _load_meta(self, i: int):
        """-> jpeg bytes, w, h, boxes (N,5) [cls, x1, y1, x2, y2] px (same as _load, no decode)."""
        try:
            b, w, h = read_bytes(self.files[i])
        except (OSError, ValueError):
            return None
        return b, w, h, _to_px(read_labels(self.files[i]), w, h)

    @staticmethod
    def _move(boxes, s, tx, ty):
        b = boxes.copy()
        b[:, [1, 3]] = b[:, [1, 3]] * s + tx
        b[:, [2, 4]] = b[:, [2, 4]] * s + ty
        return b

    def _gpu_sample(self, i):
        S = self.imgsz
        parts = []
        if self.train and random.random() < self.mosaic:
            idx = [i] + [random.randrange(len(self)) for _ in range(3)]
            xc, yc = int(random.uniform(0.3, 0.7) * S), int(random.uniform(0.3, 0.7) * S)
            quads = [(0, 0, xc, yc), (xc, 0, S, yc), (0, yc, xc, S), (xc, yc, S, S)]
            all_b = []
            for k, (x1, y1, x2, y2) in zip(idx, quads):
                m = self._load_meta(k)
                if m is None:
                    continue
                b, w, h, bx = m
                s = S / max(w, h) * random.uniform(0.5, 1.0)
                ox = x1 - random.uniform(0, max(0, w * s - (x2 - x1)))
                oy = y1 - random.uniform(0, max(0, h * s - (y2 - y1)))
                parts.append((b, [[s, 0, ox], [0, s, oy]], (x1, y1, x2, y2)))
                bx = self._move(bx, s, ox, oy)
                bx[:, [1, 3]] = bx[:, [1, 3]].clip(x1, x2)
                bx[:, [2, 4]] = bx[:, [2, 4]].clip(y1, y2)
                all_b.append(bx)
            boxes = np.concatenate(all_b) if all_b else np.zeros((0, NCOL), np.float32)
        else:
            m = self._load_meta(i)
            if m is None:
                boxes = np.zeros((0, NCOL), np.float32)
            else:
                b, w, h, bx = m
                s = S / max(w, h)
                tx = ty = 0.0
                if self.train:
                    s *= random.uniform(0.6, 1.5)
                    tx = random.uniform(min(0, S - w * s), max(0, S - w * s))
                    ty = random.uniform(min(0, S - h * s), max(0, S - h * s))
                parts.append((b, [[s, 0, tx], [0, s, ty]], (0, 0, S, S)))
                boxes = self._move(bx, s, tx, ty)
        flip = False
        photo = [1.0, 1.0, 0.0]
        if self.train:
            photo = [random.uniform(0.6, 1.4), random.uniform(0.7, 1.3), 1.0 if random.random() < 0.3 else 0.0]
            if random.random() < 0.5:
                flip = True
                _hflip(boxes, S)
        return parts, photo, flip, self._finish_targets(boxes)

    def _finish_targets(self, boxes):
        if len(boxes):
            boxes[:, 1:5] = boxes[:, 1:5].clip(0, self.imgsz - 1e-3)
            keep = ((boxes[:, 3] - boxes[:, 1]) >= self.min_box_px) & ((boxes[:, 4] - boxes[:, 2]) >= self.min_box_px)
            boxes = boxes[keep]
        hm, wh, off, ind, mask, rot, dim, m3d = self._targets(boxes)
        gt = np.zeros((self.max_objs, 5), np.float32)
        k = min(len(boxes), self.max_objs)
        gt[:k] = boxes[:k, :5]
        return {"hm": hm, "wh": wh, "off": off, "ind": ind, "mask": mask, "gt": gt, "ngt": np.int64(k),
                "rot": rot, "dim": dim, "m3d": m3d}

    # ---------- targets ----------
    def _targets(self, boxes):
        S, st = self.imgsz, self.stride
        H = W = S // st
        hm = np.zeros((self.nc, H, W), np.float32)
        wh = np.zeros((self.max_objs, 2), np.float32)
        off = np.zeros((self.max_objs, 2), np.float32)
        ind = np.zeros((self.max_objs,), np.int64)
        mask = np.zeros((self.max_objs,), np.float32)
        rot = np.zeros((self.max_objs, 2), np.float32)
        dim = np.zeros((self.max_objs, 3), np.float32)
        m3d = np.zeros((self.max_objs,), np.float32)
        n = 0
        for row in boxes:
            c, x1, y1, x2, y2 = row[:5]
            bw, bh = x2 - x1, y2 - y1
            if bw < self.min_box_px or bh < self.min_box_px or n >= self.max_objs:
                continue
            cx, cy = (x1 + x2) / 2 / st, (y1 + y2) / 2 / st
            ix, iy = min(int(cx), W - 1), min(int(cy), H - 1)
            r = max(0, int(gaussian_radius(bh / st, bw / st)))
            draw_gaussian(hm[int(c)], ix, iy, r)
            wh[n] = (math.log(bw / st), math.log(bh / st))
            off[n] = (cx - ix, cy - iy)
            ind[n] = iy * W + ix
            mask[n] = 1
            if not np.isnan(row[5:]).any():
                rot[n] = row[5:7]
                dim[n] = row[7:10]
                m3d[n] = 1
            n += 1
        return hm, wh, off, ind, mask, rot, dim, m3d

    def __getitem__(self, i):
        if self.gpu:
            return self._gpu_sample(i)
        if self.train and random.random() < self.mosaic:
            img, boxes = self._mosaic(i)
        else:
            img, boxes = self._single(i)
        if self.train:
            img = self._photometric(img)
            if random.random() < 0.5:
                img = img[:, ::-1].copy()
                _hflip(boxes, self.imgsz)
        if len(boxes):
            boxes[:, 1:5] = boxes[:, 1:5].clip(0, self.imgsz - 1e-3)
            keep = ((boxes[:, 3] - boxes[:, 1]) >= self.min_box_px) & ((boxes[:, 4] - boxes[:, 2]) >= self.min_box_px)
            boxes = boxes[keep]
        x = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).copy()).float()  # 0..255, normalized inside SDNet
        hm, wh, off, ind, mask, rot, dim, m3d = self._targets(boxes)
        gt = np.zeros((self.max_objs, 5), np.float32)  # for eval: cls,x1,y1,x2,y2 (input px)
        k = min(len(boxes), self.max_objs)
        gt[:k] = boxes[:k, :5]
        return x, {
            "hm": torch.from_numpy(hm), "wh": torch.from_numpy(wh), "off": torch.from_numpy(off),
            "ind": torch.from_numpy(ind), "mask": torch.from_numpy(mask),
            "gt": torch.from_numpy(gt), "ngt": torch.tensor(k),
            "rot": torch.from_numpy(rot), "dim": torch.from_numpy(dim), "m3d": torch.from_numpy(m3d),
        }
