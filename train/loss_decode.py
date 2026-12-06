"""Loss and decoder for SDNet. The decoder is the reference the phone's C++ mirrors."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def focal_loss(logits: torch.Tensor, gt: torch.Tensor, alpha: float = 2.0, beta: float = 4.0) -> torch.Tensor:
    """CornerNet/CenterNet penalty-reduced focal loss on gaussian heatmaps."""
    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    neg = 1 - pos
    pos_loss = torch.log(p) * (1 - p) ** alpha * pos
    neg_loss = torch.log(1 - p) * p ** alpha * (1 - gt) ** beta * neg
    n = pos.sum().clamp(min=1)
    return -(pos_loss.sum() + neg_loss.sum()) / n


def gather(feat: torch.Tensor, ind: torch.Tensor) -> torch.Tensor:
    """feat [B,C,H,W], ind [B,K] -> [B,K,C]"""
    B, C = feat.shape[:2]
    f = feat.reshape(B, C, -1).permute(0, 2, 1)
    return f.gather(1, ind.unsqueeze(2).expand(-1, -1, C))


def sdnet_loss(out, tgt, w_hm=1.0, w_wh=0.5, w_off=1.0, w_rot=1.0, w_dim=1.0, only3d=False):
    """only3d: train just the 3D heads (rot/dim) on 3D-labeled data; the 2D losses are skipped so a
    dataset with partial 2D labels (no traffic lights etc.) can't teach the detector to miss things."""
    hm, wh, off = out[:3]
    parts = {}
    total = hm.new_zeros((), dtype=torch.float32)
    if not only3d:
        l_hm = focal_loss(hm, tgt["hm"])
        m = tgt["mask"].unsqueeze(2)
        n = m.sum().clamp(min=1)
        l_wh = (F.l1_loss(gather(wh, tgt["ind"]).float(), tgt["wh"], reduction="none") * m).sum() / n
        l_off = (F.l1_loss(torch.sigmoid(gather(off, tgt["ind"]).float()), tgt["off"], reduction="none") * m).sum() / n
        total = total + w_hm * l_hm + w_wh * l_wh + w_off * l_off
        parts.update(hm=l_hm.item(), wh=l_wh.item(), off=l_off.item())
    if len(out) >= 5 and "m3d" in tgt:
        rot, dim = out[3], out[4]
        m3 = tgt["m3d"].unsqueeze(2)
        n3 = m3.sum()
        if float(n3) > 0:
            l_rot = (F.l1_loss(gather(rot, tgt["ind"]).float(), tgt["rot"], reduction="none") * m3).sum() / n3
            l_dim = (F.l1_loss(gather(dim, tgt["ind"]).float(), tgt["dim"], reduction="none") * m3).sum() / n3
            total = total + w_rot * l_rot + w_dim * l_dim
            parts.update(rot=l_rot.item(), dim=l_dim.item())
    return total, parts


@torch.no_grad()
def decode(hm_prob: torch.Tensor, wh: torch.Tensor, off_prob: torch.Tensor, stride: int = 4,
           topk: int = 100, conf: float = 0.05) -> list[np.ndarray]:
    """Inputs are *activated* maps (sigmoid hm, raw log-wh, sigmoid off), like the exported model.
    Returns per image an (N,6) array [x1,y1,x2,y2,score,cls] in input pixels.

    Peak picking = 3x3 max-pool equality, which replaces NMS."""
    B, C, H, W = hm_prob.shape
    peaks = (hm_prob == F.max_pool2d(hm_prob, 3, 1, 1)).float() * hm_prob
    scores, idx = peaks.reshape(B, -1).topk(min(topk, C * H * W))
    cls = idx // (H * W)
    pix = idx % (H * W)
    ys, xs = (pix // W).float(), (pix % W).float()
    res = []
    for b in range(B):
        k = scores[b] >= conf
        p = pix[b][k]
        o = off_prob[b].reshape(2, -1)[:, p]
        s = wh[b].reshape(2, -1)[:, p].float().exp()
        cx = (xs[b][k] + o[0]) * stride
        cy = (ys[b][k] + o[1]) * stride
        bw, bh = s[0] * stride, s[1] * stride
        det = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, scores[b][k], cls[b][k].float()], 1)
        res.append(det.cpu().numpy())
    return res


def iou_one_to_many(b: np.ndarray, bs: np.ndarray) -> np.ndarray:
    x1 = np.maximum(b[0], bs[:, 0]); y1 = np.maximum(b[1], bs[:, 1])
    x2 = np.minimum(b[2], bs[:, 2]); y2 = np.minimum(b[3], bs[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (b[2] - b[0]) * (b[3] - b[1]); a2 = (bs[:, 2] - bs[:, 0]) * (bs[:, 3] - bs[:, 1])
    return inter / np.maximum(a + a2 - inter, 1e-9)


def average_precision(dets: list[np.ndarray], gts: list[np.ndarray], nc: int, iou_thr: float = 0.5) -> np.ndarray:
    """VOC all-point AP per class. dets: (N,6) per image; gts: (M,5) [cls,x1,y1,x2,y2]. NaN = no GT."""
    aps = np.full(nc, np.nan)
    for c in range(nc):
        records, npos = [], 0
        gt_c = []
        for i, g in enumerate(gts):
            gc = g[g[:, 0] == c, 1:5]
            gt_c.append((gc, np.zeros(len(gc), bool)))
            npos += len(gc)
        for i, d in enumerate(dets):
            for row in d[d[:, 5] == c]:
                records.append((row[4], i, row[:4]))
        if npos == 0:
            continue
        records.sort(key=lambda r: -r[0])
        tp = np.zeros(len(records)); fp = np.zeros(len(records))
        for j, (_, i, box) in enumerate(records):
            gc, used = gt_c[i]
            if len(gc):
                ious = iou_one_to_many(box, gc)
                m = int(ious.argmax())
                if ious[m] >= iou_thr and not used[m]:
                    used[m] = True; tp[j] = 1; continue
            fp[j] = 1
        tp, fp = np.cumsum(tp), np.cumsum(fp)
        rec = tp / npos
        prec = tp / np.maximum(tp + fp, 1e-9)
        mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
        for k in range(len(mpre) - 2, -1, -1):
            mpre[k] = max(mpre[k], mpre[k + 1])
        ch = np.where(mrec[1:] != mrec[:-1])[0]
        aps[c] = float(np.sum((mrec[ch + 1] - mrec[ch]) * mpre[ch + 1]))
    return aps
