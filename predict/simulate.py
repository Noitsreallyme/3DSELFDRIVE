#!/usr/bin/env python3
"""Synthetic drives in the phone's recording format, to test prediction code end to end
(and to pre-train the learned model before there are enough real drives).

    python predict/simulate.py --out /tmp/sim --drives 20 --seconds 120

The ego car drives with speed changes and turns; other cars follow lanes, change lanes,
brake and turn; people walk and cross. Positions get the same noise model as the 3D lift
(predict/motion.py meas_sigma), at ~15 fps like a Galaxy A16.
Real drives are what count: synthetic numbers only show the code works.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from motion import meas_sigma  # noqa: E402


class Agent:
    def __init__(self, i, cls, X, Z, hd, v):
        self.id, self.cls, self.X, self.Z, self.hd, self.v = i, cls, X, Z, hd, v
        self.yr = 0.0          # yaw rate
        self.acc = 0.0
        self.lat = 0.0         # lane change lateral speed
        self.until = 0.0

    def step(self, dt, t, rng):
        if t >= self.until:   # pick a new maneuver
            self.yr, self.acc, self.lat = 0.0, 0.0, 0.0
            r = rng.random()
            if self.cls == "person":
                self.v = rng.choice([0.0, 1.2, 1.5, 2.5])
                if r < 0.3:
                    self.hd += rng.choice([-1, 1]) * math.pi / 2    # turn to cross
            elif r < 0.15:
                self.yr = rng.choice([-1, 1]) * rng.uniform(0.15, 0.35)  # turn
            elif r < 0.35:
                self.lat = rng.choice([-1, 1]) * rng.uniform(0.6, 1.2)   # lane change
            elif r < 0.55:
                self.acc = rng.uniform(-3.5, 2.0)                         # brake / speed up
            self.until = t + rng.uniform(1.5, 4.0)
        self.hd += self.yr * dt
        self.v = max(0.0, self.v + self.acc * dt)
        s, c = math.sin(self.hd), math.cos(self.hd)
        # heading hd: 0 = +Z (north), + = left (toward -X)
        self.X += (-s * self.v + c * self.lat) * dt
        self.Z += (c * self.v + s * self.lat) * dt


def ego_frame(ego, X, Z):
    dx, dz = X - ego.X, Z - ego.Z
    c, s = math.cos(-ego.hd), math.sin(-ego.hd)
    return dx * c - dz * s, dx * s + dz * c


def drive(seed: int, seconds: float, fps: float = 15.0):
    rng = random.Random(seed)
    ego = Agent(0, "ego", 0.0, 0.0, 0.0, rng.uniform(8, 20))
    agents, nid = [], 1

    def spawn():
        nonlocal nid
        cls = rng.choices(["car", "truck", "bus", "motorcycle", "bicycle", "person"], [60, 10, 4, 4, 4, 18])[0]
        ahead = rng.uniform(10, 70)
        lat = rng.choice([-7.0, -3.5, 0.0, 3.5, 7.0]) if cls != "person" else rng.choice([-9.0, 9.0])
        c, s = math.cos(ego.hd), math.sin(ego.hd)
        X = ego.X + c * lat - s * ahead
        Z = ego.Z + s * lat + c * ahead
        if cls == "person":
            v = rng.choice([0.0, 1.3])
        elif cls == "bicycle":
            v = rng.uniform(3, 7)
        else:
            v = max(0.0, ego.v + rng.uniform(-6, 6))
        hd = ego.hd + (math.pi if (lat < 0 and cls != "person" and rng.random() < 0.5) else 0.0)
        a = Agent(nid, cls, X, Z, hd, v)
        nid += 1
        return a

    out = []
    t, dt = 0.0, 1.0 / fps
    yaw_meas = 0.0
    while t < seconds:
        while len(agents) < 8:
            agents.append(spawn())
        ego.step(dt, t, rng)
        ego.v = min(max(ego.v, 0.0), 30.0)
        ego.lat = 0.0
        for a in agents:
            a.step(dt, t, rng)
        yaw_meas += ego.yr * dt + rng.gauss(0, 0.002)   # gyro noise/drift
        objs = []
        keep = []
        for a in agents:
            x, z = ego_frame(ego, a.X, a.Z)
            if z < -5 or z > 110 or abs(x) > 40:
                continue  # left the scene: replace
            keep.append(a)
            if 2.0 < z < 80.0 and abs(x) < z * 0.7 + 2 and rng.random() > 0.05:   # in view, 5% missed frames
                sx, sz = meas_sigma(z)
                rx, rz = x + rng.gauss(0, sx * 0.6), z + rng.gauss(0, sz * 0.6)
                objs.append({"id": a.id, "cls": a.cls, "x": round(rx, 3), "y": 0.0, "z": round(rz, 3),
                             "rx": round(rx, 3), "rz": round(rz, 3), "score": 0.8,
                             "gt": [round(x, 3), round(z, 3)]})
        agents = keep
        out.append({"t": int(t * 1000), "ms": 30.0, "pitch": 0.0, "roll": 0.0, "yaw": round(yaw_meas, 5),
                    "speed": round(ego.v * rng.uniform(0.97, 1.03), 2), "objs": objs})
        t += dt
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--drives", type=int, default=20)
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for k in range(args.drives):
        fr = drive(args.seed * 100000 + k, args.seconds)
        (args.out / f"sim_{k:03d}.jsonl").write_text("\n".join(json.dumps(f) for f in fr) + "\n")
    print(f"wrote {args.drives} drives to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
