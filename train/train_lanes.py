#!/usr/bin/env python3
"""Train SDLane (our lane model) from random init.

    python train/train_lanes.py --list-dir /workspace/data/lanes --epochs 60 --batch 64 --out runs/lanes

--list-dir must hold train.txt / val.txt listing lane JSONs (runpod/pipeline_lanes.sh makes them).
Metrics (val): row accuracy = GT rows predicted within 20 px (at 1280 px width) / GT rows;
false-row rate = predicted rows where there is no line / predicted rows; type accuracy per line
(7 types incl. double white / double yellow, solid vs dashed); cross-acc = stop line / crosswalk
correctly absent, or present within 1 anchor row.
Rough 3090 budget at 384x224, batch 128: ~70k images/epoch ~ 4-5 min -> 60 epochs ~ 4-5 h.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))
from common import usable_cpus  # noqa: E402
from gpu_aug import GpuAssembler, make_collate  # noqa: E402
from lane_data import LaneDataset  # noqa: E402
from lane_model import NUM_TYPES, LaneConfig, SDLane  # noqa: E402
from train import EMA, Profiler, maybe_compile, pick_decode, setup_gpu, to_device  # noqa: E402


def lane_loss(loc, typ, cross, t, cfg: LaneConfig, w_exp=0.5, w_typ=0.3, w_cross=0.3):
    G = cfg.cells
    gt = t["loc"]  # [B, R, S]
    l_cls = F.cross_entropy(loc.float(), gt, weight=None)
    # expectation L1 on rows that have a line: sharpens sub-cell position
    prob = torch.softmax(loc[:, :G].float(), 1)
    idx = torch.arange(G, device=loc.device, dtype=torch.float32).view(1, G, 1, 1)
    exp = (prob * idx).sum(1)
    pos = gt < G
    l_exp = (exp - gt.float()).abs()[pos].mean() / G * 10 if pos.any() else loc.sum() * 0
    # neighbouring rows of one line should move smoothly (structural prior)
    d = prob[:, :, 1:] - prob[:, :, :-1]
    l_sim = d.abs().sum(1).mean() * 0.1
    tl = F.cross_entropy(typ.float(), t["typ"], reduction="none")  # [B, S]
    l_typ = (tl * t["typ_known"]).sum() / t["typ_known"].sum().clamp(min=1)
    xl = F.cross_entropy(cross.float(), t["cross"], reduction="none")  # [B, K]
    xk = t["cross_known"].view(-1, 1).expand_as(xl)
    l_x = (xl * xk).sum() / xk.sum().clamp(min=1)
    total = l_cls + w_exp * l_exp + l_sim + w_typ * l_typ + w_cross * l_x
    return total, {"cls": l_cls.item(), "exp": float(l_exp), "sim": l_sim.item(), "typ": l_typ.item(), "cross": l_x.item()}


@torch.no_grad()
def evaluate(model, loader, dev, cfg: LaneConfig, asm=None):
    model.eval()
    G = cfg.cells
    hit = gt_rows = pred_rows = false_rows = 0
    typ_ok = typ_n = 0
    x_ok = x_n = 0
    R = cfg.rows
    for batch in loader:
        x, t = to_device(batch, dev, asm)
        t = {k: v.cpu() for k, v in t.items()}
        loc, typ, cross = model(x)
        prob = torch.softmax(loc.float(), 1).cpu()
        gt = t["loc"]
        present = prob[:, G] < 0.5                                   # [B, R, S]
        cells = torch.arange(G, dtype=torch.float32).view(1, G, 1, 1) + 0.5
        xpred = (prob[:, :G] * cells).sum(1) / prob[:, :G].sum(1).clamp(min=1e-6)
        has = gt < G
        tol = 20.0 / 1280.0 * G                                      # 20 px at 1280 width, in cells
        hit += ((xpred - (gt.float() + 0.5)).abs() < tol)[has & present].sum().item()
        gt_rows += has.sum().item()
        pred_rows += present.sum().item()
        false_rows += (present & ~has).sum().item()
        tp = typ.argmax(1).cpu()
        known = (t["typ_known"] > 0) & (t["typ"] < NUM_TYPES)
        typ_ok += (tp == t["typ"])[known].sum().item()
        typ_n += known.sum().item()
        xp, xg = cross.argmax(1).cpu(), t["cross"]                    # [B, K]
        ok = ((xp == R) & (xg == R)) | ((xp < R) & (xg < R) & ((xp - xg).abs() <= 1))
        kn = (t["cross_known"] > 0).view(-1, 1).expand_as(ok)
        x_ok += ok[kn].sum().item()
        x_n += kn.sum().item()
    acc = hit / max(gt_rows, 1)
    fr = false_rows / max(pred_rows, 1)
    return acc, fr, typ_ok / max(typ_n, 1), x_ok / max(x_n, 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("runs/lanes"))
    ap.add_argument("--w", type=int, default=384)
    ap.add_argument("--h", type=int, default=224)
    ap.add_argument("--rows", type=int, default=18)
    ap.add_argument("--cells", type=int, default=100)
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.0, help="default: 2e-3 scaled by sqrt(batch/64)")
    ap.add_argument("--compile", choices=["auto", "on", "off"], default="auto", help="torch.compile the model (auto = on with CUDA)")
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--workers", type=int, default=0, help="default: CPUs allowed by the container quota - 1")
    ap.add_argument("--data-device", choices=["auto", "gpu", "cpu"], default="auto")
    ap.add_argument("--decode", choices=["auto", "workers", "gpu"], default="auto", help="see train.py")
    ap.add_argument("--gpu-mem", type=float, default=0.0, help="cap this process at this fraction of VRAM (0 = no cap)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--init", type=Path, default=None)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--max-iters", type=int, default=0)
    args = ap.parse_args()

    cfg = LaneConfig(args.w, args.h, args.rows, args.cells)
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
    tr = LaneDataset(args.list_dir / "train.txt", cfg, train=True, gpu=gpu_data)
    va = LaneDataset(args.list_dir / "val.txt", cfg, train=False, gpu=gpu_data)
    asm = GpuAssembler(cfg.w, cfg.h, dev) if gpu_data else None
    kw = dict(num_workers=workers, pin_memory=True, collate_fn=make_collate(wdec) if gpu_data else None,
              persistent_workers=workers > 0, prefetch_factor=8 if workers > 0 else None)
    tl = DataLoader(tr, args.batch, shuffle=True, drop_last=len(tr) > args.batch, **kw)
    vl = DataLoader(va, args.batch, shuffle=False, **kw)

    if not args.lr:
        args.lr = 2e-3 * (args.batch / 64) ** 0.5
    print(f"batch {args.batch}, lr {args.lr:.2e}")
    model = SDLane(cfg, args.width).to(dev).to(memory_format=torch.channels_last)
    if args.init:
        sd = torch.load(args.init, map_location="cpu")["model"]
        own = model.state_dict()
        model.load_state_dict({k: v for k, v in sd.items() if k in own and v.shape == own[k].shape}, strict=False)
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0}], lr=args.lr)
    spe = args.max_iters or len(tl)
    total, warm = args.epochs * spe, args.warmup * spe

    def lr_at(step):
        if step < warm:
            return args.lr * (step + 1) / warm
        return args.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))))

    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ema = EMA(model, tau=1000)
    fwd = maybe_compile(model, args.compile, dev)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {"cfg": cfg.to_dict(), "width": args.width}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))

    best, step = -1.0, 0
    prof = Profiler(dev)
    for ep in range(args.epochs):
        model.train()
        t0, run, n = time.time(), {}, 0
        for it, batch in enumerate(tl):
            if args.max_iters and it >= args.max_iters:
                break
            prof.mark(it, "data wait")
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            x, t = to_device(batch, dev, asm)
            x = x.contiguous(memory_format=torch.channels_last)
            prof.mark(it, "GPU image build")
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                loc, typ, cross = fwd(x)
            loss, parts = lane_loss(loc, typ, cross, t, cfg)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            ema.update(model)
            step += 1
            n += 1
            for k, v in parts.items():
                run[k] = run.get(k, 0) + v
            run["_pos"] = run.get("_pos", 0) + (t["loc"] < cfg.cells).sum()
            prof.mark(it, "train step")
            prof.end_iter(it, args.batch)
        if float(run.pop("_pos", 0)) == 0:
            raise SystemExit("ERROR: an entire epoch had no lane points; check the lane JSONs / image paths.")
        print(f"epoch {ep + 1}/{args.epochs} " + " ".join(f"{k}={v / max(n, 1):.3f}" for k, v in run.items())
              + f" {time.time() - t0:.0f}s", flush=True)
        ck = {"model": ema.m.state_dict(), "meta": meta, "epoch": ep + 1}
        torch.save(ck, args.out / "last.pt")
        if (ep + 1) % args.eval_every == 0 or ep + 1 == args.epochs:
            acc, fr, ta, xa = evaluate(ema.m, vl, dev, cfg, asm)
            print(f"  val row-acc={acc:.4f} false-rows={fr:.4f} type-acc={ta:.4f} cross-acc={xa:.4f}", flush=True)
            score = acc - fr
            if score > best:
                best = score
                torch.save(ck, args.out / "best.pt")
    print(f"done -> {args.out / 'best.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
