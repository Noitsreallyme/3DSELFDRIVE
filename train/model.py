"""SDNet: our own single-shot, anchor-free detector (center-point style).

Design goals: tiny, NCNN-friendly ops only (conv, BN folded at export, ReLU,
nearest upsample, add), and a decoder simple enough to hand-write in C++.

    image (416x416) -> backbone (strides 4/8/16/32) -> top-down FPN neck
    -> stride-4 feature map -> three heads:
         hm  [nc, H/4, W/4]  class heatmaps (object centers), sigmoid
         wh  [2,  H/4, W/4]  log box width/height in stride-4 cells
         off [2,  H/4, W/4]  sub-cell center offset (0..1)

Stride 4 keeps small, distant traffic lights detectable at 320-416 input.

Everything here is ours and starts from random weights: no pretrained
checkpoints, no third-party model code.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Input normalization baked into the exported graph: (x/255 - MEAN) / STD.
MEAN = (0.5, 0.5, 0.5)
STD = (0.25, 0.25, 0.25)


def conv_bn(c1: int, c2: int, k: int = 3, s: int = 1, g: int = 1, act: bool = True) -> nn.Sequential:
    layers = [nn.Conv2d(c1, c2, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(c2)]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class InvRes(nn.Module):
    """Inverted residual: 1x1 expand -> 3x3 depthwise -> 1x1 project."""

    def __init__(self, c1: int, c2: int, s: int, e: int = 4):
        super().__init__()
        h = c1 * e
        self.res = s == 1 and c1 == c2
        self.b = nn.Sequential(conv_bn(c1, h, 1), conv_bn(h, h, 3, s, g=h), conv_bn(h, c2, 1, act=False))

    def forward(self, x):
        y = self.b(x)
        return x + y if self.res else y


class SDNetBackbone(nn.Module):
    """Our backbone. width=1.0 is ~0.6 GFLOPs at 416x416."""

    def __init__(self, width: float = 1.0):
        super().__init__()
        c = [max(8, int(v * width)) for v in (16, 32, 64, 128, 256)]
        depth = (2, 3, 4, 3)
        self.stem = conv_bn(3, c[0], 3, 2)
        stages = []
        for i in range(4):
            blocks = [InvRes(c[i], c[i + 1], 2)] + [InvRes(c[i + 1], c[i + 1], 1) for _ in range(depth[i] - 1)]
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.ModuleList(stages)
        self.out_channels = c[1:]

    def forward(self, x):
        x = self.stem(x)
        feats = []
        for s in self.stages:
            x = s(x)
            feats.append(x)
        return feats  # strides 4, 8, 16, 32


class Neck(nn.Module):
    """Top-down FPN that ends at stride 4."""

    def __init__(self, in_ch: list[int], c: int):
        super().__init__()
        self.lat = nn.ModuleList([conv_bn(ci, c, 1) for ci in in_ch])
        self.smooth = nn.ModuleList([nn.Sequential(conv_bn(c, c, 3, g=c), conv_bn(c, c, 1)) for _ in in_ch[:-1]])

    def forward(self, feats):
        x = self.lat[-1](feats[-1])
        for i in range(len(feats) - 2, -1, -1):
            x = F.interpolate(x, scale_factor=2.0, mode="nearest") + self.lat[i](feats[i])
            x = self.smooth[i](x)
        return x


def head(c: int, out: int, bias: float = 0.0) -> nn.Sequential:
    h = nn.Sequential(conv_bn(c, c, 3, g=c), conv_bn(c, c, 1), nn.Conv2d(c, out, 1))
    nn.init.constant_(h[-1].bias, bias)
    return h


class SDNet(nn.Module):
    stride = 4

    def __init__(self, nc: int, width: float = 1.0, neck_ch: int = 64):
        super().__init__()
        self.nc = nc
        self.backbone = SDNetBackbone(width)
        self.neck = Neck(self.backbone.out_channels, neck_ch)
        self.hm = head(neck_ch, nc, bias=-2.19)  # prior p=0.1 so focal loss starts stable
        self.wh = head(neck_ch, 2)
        self.off = head(neck_ch, 2)
        # 3D heads (trained from Zenseact Open Dataset 3D boxes, see data/convert_zod.py):
        # rot = (sin, cos) of the observed yaw alpha; dim = log(size / class prior) for L, W, H
        self.rot = head(neck_ch, 2)
        self.dim = head(neck_ch, 3)
        # Normalization is part of the network, so training and the phone both feed raw RGB 0..255.
        self.register_buffer("in_scale", torch.tensor([1 / (255.0 * s) for s in STD]).view(1, 3, 1, 1))
        self.register_buffer("in_shift", torch.tensor([-m / s for m, s in zip(MEAN, STD)]).view(1, 3, 1, 1))

    def features(self, x):
        return self.neck(self.backbone(x * self.in_scale + self.in_shift))

    def forward(self, x):
        """x: RGB float 0..255, [B,3,S,S]."""
        f = self.features(x)
        return self.hm(f), self.wh(f), self.off(f), self.rot(f), self.dim(f)


class ExportWrapper(nn.Module):
    """What ships to the phone: takes RGB float 0..255, returns one tensor
    [1, nc+4, H/4, W/4] = sigmoid(hm) | log_wh | sigmoid(off), and with3d: + rot (sin, cos) | dim (3)
    = nc+9 channels (the phone checks the channel count)."""

    def __init__(self, model: SDNet, with3d: bool = False):
        super().__init__()
        self.model = model
        self.with3d = with3d

    def forward(self, x):
        # only run the heads that ship: unused branches in the traced graph crash pnnx
        m = self.model
        f = m.features(x)
        parts = [torch.sigmoid(m.hm(f)), m.wh(f), torch.sigmoid(m.off(f))]
        if self.with3d:
            parts += [m.rot(f), m.dim(f)]
        return torch.cat(parts, 1)
