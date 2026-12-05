"""GPU data path: CPU workers only read JPEG bytes and pick random augmentation
parameters; the RTX 3090 does JPEG decoding (nvJPEG), geometry (letterbox, scale,
translate, mosaic, flip) and photometric jitter in batches.

Why: pods often give a container only a few CPU cores while showing 80; decoding
76k 1280x720 JPEGs per epoch on those cores starves the GPU.

Each sample is described by "parts": (jpeg bytes, 2x3 affine src->canvas pixels,
canvas clip rect). A plain sample is one part covering the canvas; a mosaic is
four parts, one per quadrant. Boxes/lane points are transformed with the same
matrices on the CPU (cheap), so targets match the pixels exactly.
"""
from __future__ import annotations

import struct

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.io import ImageReadMode, decode_jpeg

FILL = 114.0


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


def collate(batch):
    """Keeps the variable-size parts as Python lists; stacks fixed-size targets."""
    parts, photo, flip, targets = [], [], [], {}
    for si, (sp, ph, fl, tg) in enumerate(batch):
        for b, M, rect in sp:
            parts.append((si, b, M, rect))
        photo.append(ph)
        flip.append(fl)
        for k, v in tg.items():
            targets.setdefault(k, []).append(v)
    targets = {k: torch.stack([torch.as_tensor(x) for x in v]) for k, v in targets.items()}
    return {"parts": parts, "photo": torch.tensor(photo, dtype=torch.float32),
            "flip": torch.tensor(flip, dtype=torch.bool), "B": len(batch)}, targets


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
        canvas = torch.full((B, 3, self.h, self.w), FILL, device=self.dev)
        datas = [torch.frombuffer(bytearray(b), dtype=torch.uint8) for _, b, _, _ in meta["parts"]]
        if datas:
            imgs = decode_jpeg(datas, mode=ImageReadMode.RGB, device=self.dev)
        for (si, _, M, rect), img in zip(meta["parts"], imgs):
            x1, y1, x2, y2 = rect
            if x2 <= x1 or y2 <= y1:
                continue
            _, ih, iw = img.shape
            # inverse affine: canvas px -> source px
            A = np.vstack([np.asarray(M, np.float64), [0, 0, 1]])
            inv = torch.as_tensor(np.linalg.inv(A)[:2], dtype=torch.float32, device=self.dev)
            g = self.grid_px[y1:y2, x1:x2] @ inv.T                     # [h, w, 2] source px
            g = torch.stack([g[..., 0] / iw * 2 - 1, g[..., 1] / ih * 2 - 1], -1)  # -> [-1, 1]
            src = img.float().unsqueeze(0) - FILL                      # pad with FILL via zero padding
            sc = float(M[0][0])
            if sc < 0.9:  # big downscale: pre-shrink with antialiasing (grid coords are normalized, so unchanged)
                src = F.interpolate(src, size=(max(1, round(ih * sc)), max(1, round(iw * sc))),
                                    mode="bilinear", antialias=True, align_corners=False)
            out = F.grid_sample(src, g.unsqueeze(0), mode="bilinear", padding_mode="zeros", align_corners=False)
            canvas[si, :, y1:y2, x1:x2] = out[0] + FILL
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
