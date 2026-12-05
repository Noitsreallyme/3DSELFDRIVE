#!/usr/bin/env python3
"""Train the small learned motion model (MotionNet) on recorded drives. Random init, ours.

    python predict/train_predictor.py drives/ --out runs/motion          # real phone recordings
    python predict/simulate.py --out /tmp/sim --drives 200 && \
    python predict/train_predictor.py /tmp/sim --out runs/motion_sim     # synthetic pre-training

Learns a correction to the constant-velocity Kalman path from the last 1 s of each track
(turning, braking, lane changes show up in the history). Every drive you record with the app
becomes training data: the "actual" future is simply where the object was measured later.
Drives are split by file (val = every 5th drive) so the score is on unseen drives.
Output: <out>/motion.json -> copy to android/models/motion.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_replay import evaluate  # noqa: E402
from motion import HORIZONS, MotionNet, MotionPredictor, features, rot  # noqa: E402
from replay import drive_files, frames  # noqa: E402


def samples(path: Path):
    """Run the CV predictor over one drive; return (features, cv path, actual path) per ready track-step."""
    mp = MotionPredictor()
    pts = defaultdict(list)      # id -> [(t, X, Z)] track-frame measurements
    cand = []                    # (id, t, feat, cv_ego[6,2], ex, ez, psi)
    for t, psi, speed, objs in frames(path):
        out = mp.step(t, psi, objs, speed)
        for i, h in mp.hist.items():
            if h and h[-1][0] == t:
                pts[i].append(h[-1])
        for i, o in out.items():
            kf = mp.kf[i]
            g = mp.kf[i].group
            f = features(mp.hist[i], t, kf.x, psi, g)
            if f is None:
                continue
            cand.append((i, t, f, np.asarray(o["path"], np.float32), mp.ex, mp.ez, psi))
    X, C, Y = [], [], []
    for i, t, f, cv, ex, ez, psi in cand:
        p = pts[i]
        ts = np.array([q[0] for q in p])
        act = []
        for h in HORIZONS:
            k = int(np.searchsorted(ts, t + h))
            if k >= len(ts) or k == 0 or ts[k] - ts[k - 1] > 0.3:
                break
            a = (t + h - ts[k - 1]) / (ts[k] - ts[k - 1])
            WX = p[k - 1][1] + a * (p[k][1] - p[k - 1][1])
            WZ = p[k - 1][2] + a * (p[k][2] - p[k - 1][2])
            act.append(rot(WX - ex, WZ - ez, -psi))
        if len(act) == len(HORIZONS):
            X.append(f)
            C.append(cv)
            Y.append(np.asarray(act, np.float32))
    return X, C, Y


def build(files):
    X, C, Y = [], [], []
    for f in files:
        a, b, c = samples(f)
        X += a
        C += b
        Y += c
    if not X:
        return None
    return (torch.tensor(np.stack(X)), torch.tensor(np.stack(C)).flatten(1), torch.tensor(np.stack(Y)).flatten(1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", type=Path, default=Path("runs/motion"))
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch", type=int, default=512)
    args = ap.parse_args()
    files = drive_files(args.paths)
    va_f = files[::5] if len(files) >= 5 else files[:1]
    tr_f = [f for f in files if f not in va_f] or files
    tr, va = build(tr_f), build(va_f)
    if tr is None or va is None:
        print("not enough tracked objects with 1 s of history and 3 s of future", file=sys.stderr)
        return 1
    print(f"drives: train {len(tr_f)}, val {len(va_f)}; samples: train {len(tr[0])}, val {len(va[0])}")

    torch.manual_seed(0)
    scale = 10.0
    net = nn.Sequential(nn.Linear(MotionNet.IN, args.hidden), nn.ReLU(), nn.Linear(args.hidden, args.hidden), nn.ReLU(),
                        nn.Linear(args.hidden, 2 * len(HORIZONS)))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)      # starts as exactly the CV path
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    def err(xb, cb, yb):
        pred = cb + net(xb / scale) * scale
        d = (pred - yb).view(len(xb), -1, 2)
        return d.norm(dim=2)          # [B, H] displacement errors (m)

    best = None
    for ep in range(args.epochs):
        net.train()
        perm = torch.randperm(len(tr[0]))
        for s in range(0, len(perm), args.batch):
            b = perm[s:s + args.batch]
            e = err(tr[0][b], tr[1][b], tr[2][b])
            loss = torch.nn.functional.smooth_l1_loss(e, torch.zeros_like(e))
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            e = err(*va)
            cv = (va[1] - va[2]).view(len(va[0]), -1, 2).norm(dim=2)
        ade, fde = e.mean().item(), e[:, -1].mean().item()
        if best is None or ade < best[0]:
            best = (ade, fde, {k: v.clone() for k, v in net.state_dict().items()})
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"epoch {ep + 1}: val ADE {ade:.2f} m FDE {fde:.2f} m   (CV alone: ADE {cv.mean():.2f} FDE {cv[:, -1].mean():.2f})")
    net.load_state_dict(best[2])
    args.out.mkdir(parents=True, exist_ok=True)
    lin = [m for m in net if isinstance(m, nn.Linear)]
    (args.out / "motion.json").write_text(json.dumps({
        "model": "motionnet", "version": 1, "in": MotionNet.IN, "horizons": list(HORIZONS), "scale": scale,
        "layers": [{"w": m.weight.detach().numpy().round(6).tolist(), "b": m.bias.detach().numpy().round(6).tolist()} for m in lin],
    }))
    # the same online scoring the phone does, on the held-out drives
    r_cv = evaluate(va_f)
    r_net = evaluate(va_f, MotionNet.load(args.out / "motion.json"))
    print(f"held-out drives, live scoring:  CV ADE {r_cv['cv']['ade']:.2f} FDE {r_cv['cv']['fde']:.2f}  |  "
          f"net ADE {r_net.get('net', r_net['cv'])['ade']:.2f} FDE {r_net.get('net', r_net['cv'])['fde']:.2f}")
    print(f"wrote {args.out / 'motion.json'}  -> copy to android/models/motion.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
