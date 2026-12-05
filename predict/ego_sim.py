#!/usr/bin/env python3
"""Synthetic drives with a *consistent driver* (in the phone's recording format), to test that
EgoLearner (android/.../EgoLearner.kt) learns a driver's habits: following distance and braking
for a slowing car (IDM), stopping for red lights, pulling away on green, slowing for people.
Physics alone ("keep speed and turn rate") can't know any of that; the learner should beat it.

    python predict/ego_sim.py --out /tmp/ego --drives 30 --seconds 300
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path


def idm(v, v0, gap, dv, T=1.4, a=1.6, b=2.2, s0=2.5):
    s_star = s0 + max(0.0, v * T + v * dv / (2 * math.sqrt(a * b)))
    return a * (1 - (v / max(v0, 0.1)) ** 4 - (s_star / max(gap, 0.5)) ** 2)


def drive(seed: int, seconds: float, fps: float = 15.0):
    rng = random.Random(seed)
    dt = 1 / fps
    s, v, psi = 0.0, 10.0, 0.0
    v0 = rng.uniform(12, 18)               # this driver's cruise speed
    lead_s, lead_v, lead_id = 40.0, 12.0, 1
    light_s, light_state, light_t, light_id = 150.0, "tl_green", 0.0, 100
    yr, yr_until = 0.0, 0.0
    person = None
    out, t = [], 0.0
    while t < seconds:
        # lead car: random speed changes, sometimes stops
        if rng.random() < 0.01:
            lead_v = rng.choice([0.0, 6.0, 10.0, 14.0, 17.0])
        lead_v_now = lead_v
        lead_s += lead_v_now * dt
        if lead_s - s > 120 or lead_s < s:
            lead_s, lead_id = s + rng.uniform(30, 80), lead_id + 1
        # traffic light cycle
        light_t += dt
        if light_state == "tl_green" and light_t > 12: light_state, light_t = "tl_yellow", 0.0
        elif light_state == "tl_yellow" and light_t > 3: light_state, light_t = "tl_red", 0.0
        elif light_state == "tl_red" and light_t > 10: light_state, light_t = "tl_green", 0.0
        if light_s < s - 5:
            light_s, light_id = s + rng.uniform(150, 300), light_id + 1
        # people stepping out
        if person is None and rng.random() < 0.003:
            person = [s + rng.uniform(25, 50), 4.0, -1.3, rng.randint(1000, 9999)]
        if person:
            person[1] += person[2] * dt
            if abs(person[1]) > 5 or person[0] < s:
                person = None
        # this driver's behavior
        acc = idm(v, v0, lead_s - s - 4.5, v - lead_v_now)
        stop_line = light_s - 10 - s
        if light_state in ("tl_red", "tl_yellow") and 0 < stop_line < 70 and not (light_state == "tl_yellow" and stop_line < v * 1.2):
            acc = min(acc, idm(v, v0, stop_line, v))
        if person and abs(person[1]) < 2.5 and 0 < person[0] - s < 40:
            acc = min(acc, idm(v, v0, person[0] - s - 3, v))
        v = max(0.0, v + acc * dt)
        if t >= yr_until:   # gentle curves the driver follows (road shape)
            yr = rng.choice([0.0, 0.0, 0.0, 0.05, -0.05, 0.12, -0.12]) if v > 3 else 0.0
            yr_until = t + rng.uniform(3, 8)
        psi += yr * dt
        s += v * dt
        objs = []

        def add(i, cls, x, z):
            if 2 < z < 90:
                n = 0.03 + 0.01 * z
                objs.append({"id": i, "cls": cls, "x": round(x + rng.gauss(0, n), 2), "y": 0.0,
                             "z": round(z + rng.gauss(0, 3 * n), 2), "score": 0.8})

        add(lead_id, "car", 0.0, lead_s - s)
        add(light_id, light_state, 2.0, light_s - s)
        if person:
            add(person[3], "person", person[1], person[0] - s)
        out.append({"t": int(t * 1000), "ms": 30.0, "pitch": 0.0, "roll": 0.0, "yaw": round(psi, 5),
                    "speed": round(v * rng.uniform(0.98, 1.02), 3), "objs": objs})
        t += dt
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--drives", type=int, default=30)
    ap.add_argument("--seconds", type=float, default=300)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for k in range(args.drives):
        (args.out / f"ego_{k:03d}.jsonl").write_text("\n".join(json.dumps(f) for f in drive(k, args.seconds)) + "\n")
    print(f"wrote {args.drives} drives to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
