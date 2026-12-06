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
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))
from common import usable_cpus  # noqa: E402
from dataset import DriveDataset  # noqa: E402
from gpu_aug import GpuAssembler, make_collate  # noqa: E402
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


def preflight(ds, name: str, n: int = 400) -> None:
    """Fail fast if the labels can't be found (e.g. a list that points at the raw images)."""
    from common import label_path_for
    import random as _r

    files = ds.files if len(ds.files) <= n else _r.Random(0).sample(ds.files, n)
    found = boxes = 0
    for f in files:
        p = label_path_for(f)
        if p.exists():
            found += 1
            boxes += sum(1 for l in p.read_text().splitlines() if l.strip())
    print(f"{name}: {found}/{len(files)} sampled images have labels, {boxes} boxes")
    if boxes == 0:
        ex = label_path_for(files[0]) if files else "?"
        raise SystemExit(f"ERROR: no labels found for the {name} list (e.g. looked for {ex}). "
                         "Rebuild the dataset with data/build_dataset.py.")


def maybe_compile(model, mode: str, dev):
    """torch.compile for training speed; falls back to eager if it isn't available/stable here.
    EMA, eval and checkpoints keep using the plain module (no _orig_mod key prefixes)."""
    if mode == "off" or (mode == "auto" and dev.type != "cuda"):
        return model
    try:
        c = torch.compile(model)
        print("torch.compile: on")
        return c
    except Exception as e:  # noqa: BLE001
        print(f"torch.compile unavailable ({e}); running eager")
        return model


class Profiler:
    """Times iterations [start, start+n) of the first epoch, split into: waiting for the loader,
    building images on the GPU, and the train step; then prints where the time goes. Only those
    iterations synchronize the GPU, so normal training speed is unaffected."""

    def __init__(self, dev, start: int = 5, n: int = 40):
        self.dev, self.start, self.n = dev, start, n
        self.acc = {"data wait": 0.0, "GPU image build": 0.0, "train step": 0.0}
        self.k = 0
        self.t = None
        self.done = dev.type != "cuda"

    def on(self, it) -> bool:
        return not self.done and self.start <= it < self.start + self.n

    def mark(self, it, name=None):
        if not self.on(it):
            return
        torch.cuda.synchronize(self.dev)
        now = time.perf_counter()
        if name and self.t is not None:
            self.acc[name] += now - self.t
        self.t = now

    def end_iter(self, it, batch_size):
        if not self.done and it + 1 == self.start:   # the clock starts at the end of the iteration before
            torch.cuda.synchronize(self.dev)
            self.t = time.perf_counter()
        if self.on(it) and it == self.start + self.n - 1:
            tot = sum(self.acc.values())
            parts = ", ".join(f"{k} {v / self.n * 1000:.0f} ms ({v / max(tot, 1e-9):.0%})" for k, v in self.acc.items())
            worst = max(self.acc, key=self.acc.get)
            print(f"profile per batch of {batch_size}: {parts}; ~{batch_size * self.n / max(tot, 1e-9):.0f} img/s; "
                  f"bottleneck: {worst}", flush=True)
            if torch.cuda.is_available():
                print(f"  GPU memory peak {torch.cuda.max_memory_allocated(self.dev) / 2**30:.1f} GB allocated, "
                      f"{torch.cuda.max_memory_reserved(self.dev) / 2**30:.1f} GB reserved", flush=True)
            self.done = True


def setup_gpu(dev, frac: float):
    """Cap this process's share of VRAM so two trainings can share one GPU (train_all.sh)."""
    if dev.type == "cuda" and frac > 0:
        idx = dev.index if dev.index is not None else torch.cuda.current_device()  # needs an explicit index
        torch.cuda.set_per_process_memory_fraction(frac, idx)
        print(f"GPU memory cap: {frac:.0%} of {torch.cuda.get_device_properties(idx).total_memory / 2**30:.0f} GB")


def pick_decode(mode: str, gpu_data: bool, workers: int) -> bool:
    """True = loader workers decode JPEGs (scales with cores); False = nvJPEG in this process."""
    if not gpu_data:
        return False
    return mode == "workers" or (mode == "auto" and workers >= 2)


def to_device(batch, dev, asm):
    """CPU path: (images, targets). GPU path: (meta, targets) -> images assembled on the GPU."""
    x, t = batch
    t = {k: v.to(dev, non_blocking=True) for k, v in t.items()}
    x = asm(x) if asm is not None else x.to(dev, non_blocking=True)
    return x, t


@torch.no_grad()
def evaluate(model, loader, device, nc, asm=None) -> tuple[float, np.ndarray]:
    model.eval()
    dets, gts = [], []
    for batch in loader:
        x, t = to_device(batch, device, asm)
        t = {k: v.cpu() for k, v in t.items()}
        hm, wh, off = model(x)[:3]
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
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.0, help="default: 2e-3 scaled by sqrt(batch/64)")
    ap.add_argument("--compile", choices=["auto", "on", "off"], default="auto", help="torch.compile the model (auto = on with CUDA)")
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=3, help="warmup epochs")
    ap.add_argument("--mosaic", type=float, default=0.5)
    ap.add_argument("--no-mosaic-last", type=int, default=10, help="turn mosaic off for the final N epochs")
    ap.add_argument("--workers", type=int, default=0, help="default: CPUs allowed by the container quota - 1")
    ap.add_argument("--data-device", choices=["auto", "gpu", "cpu"], default="auto",
                    help="gpu: augmentation on the GPU (workers read or decode JPEGs, see --decode)")
    ap.add_argument("--decode", choices=["auto", "workers", "gpu"], default="auto",
                    help="who decodes JPEGs with --data-device gpu: loader workers (reduced-size libjpeg, scales "
                         "with cores) or nvJPEG in the main process (one CPU thread). auto = workers if >= 2")
    ap.add_argument("--gpu-mem", type=float, default=0.0, help="cap this process at this fraction of VRAM (0 = no cap)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--init", type=Path, default=None, help="our own earlier checkpoint to start from")
    ap.add_argument("--only-3d", action="store_true",
                    help="train only the 3D heads (yaw + size) on 3D-labeled data (data/convert_zod.py); "
                         "everything else frozen, so 2D detection is unchanged. Use with --init.")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--max-iters", type=int, default=0, help="debug: stop each epoch after N iters")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.data.read_text())
    root = Path(cfg.get("path", args.data.parent))
    names = cfg["names"]
    nc = len(names)
    dev = torch.device(args.device)
    torch.backends.cudnn.benchmark = True

    gpu_data = args.data_device == "gpu" or (args.data_device == "auto" and dev.type == "cuda")
    cpus = usable_cpus()
    workers = args.workers or max(2, cpus - 1)
    torch.set_num_threads(max(1, min(4, cpus)))
    wdec = pick_decode(args.decode, gpu_data, workers)
    print(f"usable CPUs {cpus}, loader workers {workers}, data on {'GPU' if gpu_data else 'CPU'}"
          + (f", JPEG decode in {'loader workers' if wdec else 'nvJPEG'}" if gpu_data else ""))
    setup_gpu(dev, args.gpu_mem)
    train_ds = DriveDataset(root / cfg["train"], args.imgsz, nc, train=True, mosaic=args.mosaic, gpu=gpu_data)
    val_ds = DriveDataset(root / cfg["val"], args.imgsz, nc, train=False, gpu=gpu_data)
    asm = GpuAssembler(args.imgsz, args.imgsz, dev) if gpu_data else None
    kw = dict(num_workers=workers, pin_memory=True, collate_fn=make_collate(wdec) if gpu_data else None,
              persistent_workers=workers > 0, prefetch_factor=8 if workers > 0 else None)
    tl = DataLoader(train_ds, args.batch, shuffle=True, drop_last=len(train_ds) > args.batch, **kw)
    vl = DataLoader(val_ds, args.batch, shuffle=False, **kw)

    preflight(train_ds, "train")
    preflight(val_ds, "val")

    if not args.lr:
        args.lr = 2e-3 * (args.batch / 64) ** 0.5
    print(f"batch {args.batch}, lr {args.lr:.2e}")
    model = SDNet(nc, width=args.width).to(dev).to(memory_format=torch.channels_last)
    if args.init:
        sd = torch.load(args.init, map_location="cpu")["model"]
        own = model.state_dict()
        sd = {k: v for k, v in sd.items() if k in own and v.shape == own[k].shape}
        model.load_state_dict(sd, strict=False)
        print(f"init from {args.init}: {len(sd)}/{len(own)} tensors")

    if args.only_3d:
        for n_, p in model.named_parameters():
            p.requires_grad = n_.startswith(("rot.", "dim."))
        print("training only the 3D heads (rot, dim); backbone/neck/2D heads frozen")
    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        if not p.requires_grad:
            continue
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
    fwd = maybe_compile(model, args.compile, dev)
    args.out.mkdir(parents=True, exist_ok=True)
    init_has3d = False
    if args.init:
        init_has3d = bool(torch.load(args.init, map_location="cpu").get("meta", {}).get("has3d", False))
    meta = {"names": names, "imgsz": args.imgsz, "width": args.width, "stride": SDNet.stride,
            "has3d": bool(args.only_3d or init_has3d)}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))

    best, step = -1.0, 0
    prof = Profiler(dev)
    for epoch in range(args.epochs):
        if epoch == args.epochs - args.no_mosaic_last:
            train_ds.mosaic = 0.0
        model.train()
        t0, run = time.time(), {}
        for it, batch in enumerate(tl):
            if args.max_iters and it >= args.max_iters:
                break
            prof.mark(it, "data wait")
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            x, t = to_device(batch, dev, asm)
            x = x.contiguous(memory_format=torch.channels_last)
            prof.mark(it, "GPU image build")
            with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
                out = fwd(x)
            loss, parts = sdnet_loss(out, t, only3d=args.only_3d)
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
            run["pos"] = run.get("pos", 0) + t["mask"].sum()  # tensor: no per-step GPU sync
            prof.mark(it, "train step")
            prof.end_iter(it, args.batch)
        n = max(1, it + 1 if not args.max_iters else min(it + 1, args.max_iters))
        if float(run.get("pos", 0)) == 0 and not args.only_3d:
            raise SystemExit("ERROR: an entire epoch had zero object centers; labels are not reaching the loss.")
        run.pop("pos", None)
        msg = " ".join(f"{k}={v / n:.3f}" for k, v in run.items())
        print(f"epoch {epoch + 1}/{args.epochs} {msg} lr={lr_at(step):.2e} {time.time() - t0:.0f}s", flush=True)

        ck = {"model": ema.m.state_dict(), "meta": meta, "epoch": epoch + 1}
        torch.save(ck, args.out / "last.pt")
        if args.only_3d:  # 2D mAP can't change here; the newest 3D heads are the best ones
            torch.save(ck, args.out / "best.pt")
        if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
            m50, aps = evaluate(ema.m, vl, dev, nc, asm)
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
