#!/usr/bin/env python3
"""Train SDNet from random init on the RTX 3090.

Stage A (from scratch, big public data):
    python train/train.py --data dataset_public/data.yaml --epochs 120 --batch 64 --imgsz 416 --out runs/pretrain
Stage B (adapt to your phone/camera/roads):
    python train/train.py --data dataset_own/data.yaml --init runs/pretrain/best.pt \
        --epochs 40 --lr 5e-4 --mosaic 0.3 --out runs/finetune

"--init" loads OUR earlier checkpoint, so the result is still fully self-trained.
Rough 3090 budget at 416 px, batch 64: ~70k images/epoch ≈ 6-8 min -> 120 epochs ≈ 12-16 h.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import DriveDataset  # noqa: E402
from loss_decode import average_precision, decode, sdnet_loss  # noqa: E402
from model import SDNet  # noqa: E402


class EMA:
    def __init__(self, model, decay=0.9998, tau=2000):
        self.m = copy.deepcopy(model).eval()
        self.updates, self.decay, self.tau = 0, decay, tau
        for p in self.m.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.tau))
        msd = model.state_dict()
        for k, v in self.m.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


@torch.no_grad()
def evaluate(model, loader, device, nc) -> tuple[float, np.ndarray]:
    model.eval()
    dets, gts = [], []
    for x, t in loader:
        hm, wh, off = model(x.to(device, non_blocking=True))
        out = decode(torch.sigmoid(hm.float()), wh.float(), torch.sigmoid(off.float()), stride=model.stride)
        dets += out
        for g, n in zip(t["gt"].numpy(), t["ngt"].numpy()):
            gts.append(g[:n])
    aps = average_precision(dets, gts, nc)
    return float(np.nanmean(aps)) if np.any(~np.isnan(aps)) else 0.0, aps


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("runs/sdnet"))
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--width", type=float, default=1.0, help="backbone width multiplier (0.75 for weak phones)")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=3, help="warmup epochs")
    ap.add_argument("--mosaic", type=float, default=0.5)
    ap.add_argument("--no-mosaic-last", type=int, default=10, help="turn mosaic off for the final N epochs")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--init", type=Path, default=None, help="our own earlier checkpoint to start from")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--max-iters", type=int, default=0, help="debug: stop each epoch after N iters")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.data.read_text())
    root = Path(cfg.get("path", args.data.parent))
    names = cfg["names"]
    nc = len(names)
    dev = torch.device(args.device)
    torch.backends.cudnn.benchmark = True

    train_ds = DriveDataset(root / cfg["train"], args.imgsz, nc, train=True, mosaic=args.mosaic)
    val_ds = DriveDataset(root / cfg["val"], args.imgsz, nc, train=False)
    tl = DataLoader(train_ds, args.batch, shuffle=True, num_workers=args.workers, pin_memory=True,
                    drop_last=len(train_ds) > args.batch, persistent_workers=args.workers > 0)
    vl = DataLoader(val_ds, args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)

    model = SDNet(nc, width=args.width).to(dev)
    if args.init:
        sd = torch.load(args.init, map_location="cpu")["model"]
        own = model.state_dict()
        sd = {k: v for k, v in sd.items() if k in own and v.shape == own[k].shape}
        model.load_state_dict(sd, strict=False)
        print(f"init from {args.init}: {len(sd)}/{len(own)} tensors")

    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    steps_per_epoch = args.max_iters or len(tl)
    total = args.epochs * steps_per_epoch
    warm = args.warmup * steps_per_epoch

    def lr_at(step):
        if step < warm:
            return args.lr * (step + 1) / warm
        return args.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))))

    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = EMA(model)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {"names": names, "imgsz": args.imgsz, "width": args.width, "stride": SDNet.stride}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))

    best, step = -1.0, 0
    for epoch in range(args.epochs):
        if epoch == args.epochs - args.no_mosaic_last:
            train_ds.mosaic = 0.0
        model.train()
        t0, run = time.time(), {}
        for it, (x, t) in enumerate(tl):
            if args.max_iters and it >= args.max_iters:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            x = x.to(dev, non_blocking=True)
            t = {k: v.to(dev, non_blocking=True) for k, v in t.items()}
            with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
                out = model(x)
            loss, parts = sdnet_loss(out, t)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            ema.update(model)
            step += 1
            for k, v in parts.items():
                run[k] = run.get(k, 0) + v
        n = max(1, it + 1 if not args.max_iters else min(it + 1, args.max_iters))
        msg = " ".join(f"{k}={v / n:.3f}" for k, v in run.items())
        print(f"epoch {epoch + 1}/{args.epochs} {msg} lr={lr_at(step):.2e} {time.time() - t0:.0f}s", flush=True)

        ck = {"model": ema.m.state_dict(), "meta": meta, "epoch": epoch + 1}
        torch.save(ck, args.out / "last.pt")
        if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
            m50, aps = evaluate(ema.m, vl, dev, nc)
            per = " ".join(f"{names[i]}={a:.2f}" for i, a in enumerate(aps) if not np.isnan(a))
            print(f"  val mAP@0.5={m50:.4f}  {per}", flush=True)
            if m50 > best:
                best = m50
                torch.save(ck, args.out / "best.pt")
    if best < 0:
        torch.save(ck, args.out / "best.pt")
    print(f"done. best mAP@0.5={best:.4f} -> {args.out / 'best.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
