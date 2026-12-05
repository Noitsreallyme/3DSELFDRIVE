"""GPU data path: CPU workers only read JPEG bytes and pick random augmentation
parameters; the RTX 3090 does JPEG decoding (nvJPEG), geometry (letterbox, scale,
translate, mosaic, flip) and photometric jitter in batches.

Why: pods often give a container only a few CPU cores while showing 80; decoding
76k 1280x720 JPEGs per epoch on those cores starves the GPU.

Decoding has two modes (train.py --decode):
  workers  each loader worker decodes its parts with libjpeg's DCT-domain downscale
           (cv2.IMREAD_REDUCED_COLOR_2/4/8, picked so the image is still >= the size it is
           drawn at), so decoding scales with CPU cores and the GPU gets small uint8 images.
  gpu      nvJPEG in the training process. Its Huffman stage runs on ONE CPU thread there,
           which capped training at ~300-500 decodes/s on the 3090 pod (any batch size).

Each sample is described by "parts": (jpeg bytes, 2x3 affine src->canvas pixels,
canvas clip rect). A plain sample is one part covering the canvas; a mosaic is
four parts, one per quadrant. Boxes/lane points are transformed with the same
matrices on the CPU (cheap), so targets match the pixels exactly.
"""
from __future__ import annotations

import functools
import struct

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.io import ImageReadMode, decode_jpeg

FILL = 114.0
MAX_PARTS = 48  # images per grid_sample call: bounds the float32 working set (VRAM)
_REDUCED = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8}


def jpeg_size(b: bytes) -> tuple[int, int]:
    """(w, h) from a JPEG header without decoding."""
    i = 2
    n = len(b)
    while i < n:
        if b[i] != 0xFF:
            i += 1
            continue
        marker = b[i + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        seg = struct.unpack(">H", b[i + 2:i + 4])[0]
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            h, w = struct.unpack(">HH", b[i + 5:i + 9])
            return w, h
        i += 2 + seg
    raise ValueError("not a JPEG or no SOF marker")


def read_bytes(path) -> tuple[bytes, int, int]:
    with open(path, "rb") as f:
        b = f.read()
    w, h = jpeg_size(b)
    return b, w, h


def decode_part(b: bytes, M):
    """Worker-side decode at the coarsest libjpeg scale that is still >= the drawn size.
    Returns (uint8 RGB tensor [3,h,w], M adjusted to the reduced image's pixels)."""
    sc = max(abs(M[0][0]), abs(M[1][1]), 1e-6)       # canvas px per source px
    f = 1
    while f < 8 and sc * f * 2 <= 1.0:
        f *= 2
    img = cv2.imdecode(np.frombuffer(b, np.uint8), _REDUCED[f])
    if img is None:
        raise ValueError("bad JPEG")
    t = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)))
    # reduced pixel i covers full pixels [f*i, f*i+f): full = f * reduced (pixel-center consistent)
    M2 = [[M[0][0] * f, M[0][1] * f, M[0][2]], [M[1][0] * f, M[1][1] * f, M[1][2]]]
    return t, M2


def collate(batch, decode: bool = False):
    """Keeps the variable-size parts as Python lists; stacks fixed-size targets.
    decode=True: parts carry decoded uint8 tensors instead of JPEG bytes (see module doc)."""
    parts, photo, flip, targets = [], [], [], {}
    for si, (sp, ph, fl, tg) in enumerate(batch):
        for b, M, rect in sp:
            if decode:
                try:
                    b, M = decode_part(b, M)
                except ValueError:
                    continue
            parts.append((si, b, M, rect))
        photo.append(ph)
        flip.append(fl)
        for k, v in tg.items():
            targets.setdefault(k, []).append(v)
    targets = {k: torch.stack([torch.as_tensor(x) for x in v]) for k, v in targets.items()}
    return {"parts": parts, "photo": torch.tensor(photo, dtype=torch.float32),
            "flip": torch.tensor(flip, dtype=torch.bool), "B": len(batch)}, targets


def make_collate(decode: bool):
    return functools.partial(collate, decode=decode)


class GpuAssembler:
    """Turns a collated batch into a float RGB 0..255 tensor [B,3,H,W] on the GPU."""

    def __init__(self, out_w: int, out_h: int, device: torch.device):
        self.w, self.h, self.dev = out_w, out_h, device
        ys, xs = torch.meshgrid(torch.arange(out_h, device=device, dtype=torch.float32) + 0.5,
                                torch.arange(out_w, device=device, dtype=torch.float32) + 0.5, indexing="ij")
        self.grid_px = torch.stack([xs, ys, torch.ones_like(xs)], -1)  # [H, W, 3] canvas pixel centers

    @torch.no_grad()
    def __call__(self, meta) -> torch.Tensor:
        B = meta["B"]
        parts = meta["parts"]
        acc = torch.zeros((B, 3, self.h, self.w), device=self.dev)  # (pixel - FILL), 0 = empty
        if parts:
            if isinstance(parts[0][1], torch.Tensor):   # decoded by the loader workers
                imgs = [p[1].to(self.dev, non_blocking=True) for p in parts]
            else:                                       # nvJPEG here
                datas = [torch.frombuffer(bytearray(b), dtype=torch.uint8) for _, b, _, _ in parts]
                imgs = decode_jpeg(datas, mode=ImageReadMode.RGB, device=self.dev)
            # group parts by source size (BDD: all 1280x720) -> one batched grid_sample per group
            groups: dict = {}
            for k, img in enumerate(imgs):
                groups.setdefault(tuple(img.shape[1:]), []).append(k)
            chunks = [((ih, iw), ks[i:i + MAX_PARTS]) for (ih, iw), ks in groups.items()
                      for i in range(0, len(ks), MAX_PARTS)]
            for (ih, iw), ks in chunks:
                src = torch.stack([imgs[k] for k in ks]).float().sub_(FILL)       # [P,3,ih,iw]
                Ms = np.stack([np.vstack([np.asarray(parts[k][2], np.float64), [0, 0, 1]]) for k in ks])
                inv = torch.as_tensor(np.linalg.inv(Ms)[:, :2], dtype=torch.float32, device=self.dev)  # [P,2,3]
                # antialias: integer average-pool pre-shrink by the group's smallest downscale
                sc = float(min(abs(parts[k][2][0][0]) for k in ks))
                f = int(1.0 / sc) if sc < 0.5 else 1
                if f > 1:
                    src = F.avg_pool2d(src, f, f, ceil_mode=True)
                g = torch.einsum("hwc,pdc->phwd", self.grid_px, inv)               # [P,H,W,2] source px
                g = torch.stack([g[..., 0] / iw * 2 - 1, g[..., 1] / ih * 2 - 1], -1)
                out = F.grid_sample(src, g, mode="bilinear", padding_mode="zeros", align_corners=False)
                # clip each part to its canvas rect (mosaic quadrants), then add into its sample
                rects = torch.tensor([parts[k][3] for k in ks], device=self.dev, dtype=torch.float32)
                xs = self.grid_px[0, :, 0].view(1, 1, -1)
                ys = self.grid_px[:, 0, 1].view(1, -1, 1)
                m = ((xs >= rects[:, 0, None, None]) & (xs < rects[:, 2, None, None]) &
                     (ys >= rects[:, 1, None, None]) & (ys < rects[:, 3, None, None])).unsqueeze(1)
                si = torch.tensor([parts[k][0] for k in ks], device=self.dev)
                acc.index_add_(0, si, out * m)
        canvas = acc + FILL
        # flips
        f = meta["flip"].to(self.dev)
        if f.any():
            canvas[f] = canvas[f].flip(-1)
        # photometric: [brightness, saturation, blur]
        ph = meta["photo"].to(self.dev)
        if ph.numel():
            gray = (canvas * torch.tensor([0.299, 0.587, 0.114], device=self.dev).view(1, 3, 1, 1)).sum(1, keepdim=True)
            sat = ph[:, 1].view(B, 1, 1, 1)
            canvas = gray + sat * (canvas - gray)       # saturation (hue untouched: red stays red)
            canvas = canvas * ph[:, 0].view(B, 1, 1, 1)  # brightness
            blur = ph[:, 2] > 0
            if blur.any():
                k = torch.full((3, 1, 3, 3), 1 / 9, device=self.dev)
                canvas[blur] = F.conv2d(F.pad(canvas[blur], (1, 1, 1, 1), mode="replicate"), k, groups=3)
            canvas = canvas.clamp(0, 255)
        return canvas
