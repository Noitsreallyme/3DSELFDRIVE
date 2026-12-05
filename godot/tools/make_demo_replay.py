#!/usr/bin/env python3
"""Generate godot/replays/demo.jsonl: a 60 s synthetic drive in the same format the
phone records (Perception.startRecording), so the Godot scene can be tuned on a computer.

Scenario: cruise at ~30 mph behind a lead car, traffic in both side lanes, cones on the
right shoulder, a red light that stops us and turns green, then a stop sign.
Also an oncoming car in the far-left lane and a person crossing at the stop sign, and two
camera-health events so the alert card can be seen: "degraded" (view blurred, t 6-12 s) and
"offline" (no camera frames, t 50-53 s: frames carry no objects).
Noise is added to mimic real detections (jitter grows with distance).

    python3 godot/tools/make_demo_replay.py
"""
import json
import math
import random
from pathlib import Path

random.seed(7)
HZ = 15
DUR = 60.0
LANE = 3.7
OUT = Path(__file__).resolve().parent.parent / "replays" / "demo.jsonl"


def speed_profile(t):
    # cruise 13.4 m/s, brake for the light (t 14-20), wait, go (t 27-33), cruise
    if t < 14:
        return 13.4
    if t < 20:
        return 13.4 * (1 - (t - 14) / 6)
    if t < 27:
        return 0.0
    if t < 33:
        return 13.4 * (t - 27) / 6
    return 13.4


def main():
    dt = 1 / HZ
    ego_s = 0.0  # distance traveled
    # world objects: (id, cls, lane x, world s or None for moving, speed offset)
    light_s = 13.4 * 14 + 13.4 * 3 + 14.0  # where we stop (+ stop line gap)
    stop_sign_s = light_s + 260
    cones = [(100 + i, "cone", LANE * 1.5 + 0.6, 60 + i * 6) for i in range(6)]
    lines = []
    lead_gap = 24.0
    left_s = -10.0  # SUV in the left lane, starts slightly behind
    right_s = 40.0  # box truck in the right lane
    oncoming_s = 140.0  # oncoming car, far-left lane, world position
    oncoming_id, bus_id, bus_wrap = 50, 4, 0  # a re-spawned object gets a new id, like the real tracker
    t = 0.0
    while t < DUR:
        v = speed_profile(t)
        ego_s += v * dt
        # lead car keeps a gap that shrinks when stopped
        target_gap = 9.0 if v < 1 else 24.0
        lead_gap += (target_gap - lead_gap) * 0.02
        left_s += (v + 2.5 * (1 if v > 1 else 0)) * dt
        right_s += (v - 0.8 if v > 1 else 0) * dt
        oncoming_s -= 12.0 * dt
        if oncoming_s - ego_s < -5:
            oncoming_s = ego_s + 150.0
            oncoming_id += 1
        if int(ego_s // 300) != bus_wrap:
            bus_wrap = int(ego_s // 300)
            bus_id = 60 + bus_wrap

        objs = []

        def add(oid, cls, x, y, z):
            if z < 2 or z > 110:
                return
            n = 0.03 + z * 0.004
            objs.append({"id": oid, "cls": cls, "x": round(x + random.gauss(0, n * 0.5), 3),
                         "y": y, "z": round(z + random.gauss(0, n * 2), 3),
                         "score": round(random.uniform(0.6, 0.95), 2)})

        add(1, "car", random.gauss(0, 0.05), 0.75, lead_gap + 2.25)
        add(2, "car", -LANE, 0.75, left_s - ego_s + 40)
        add(3, "truck", LANE, 1.6, right_s - ego_s + 30)
        add(bus_id, "bus", -LANE, 1.6, 95 - (ego_s % 300) * 0.3)
        for cid, cls, x, s in cones:
            add(cid, cls, x, 0.35, s - ego_s)
        state = "tl_red" if t < 26 else "tl_green"
        if 25 <= t < 26:
            state = "tl_red"
        add(10, state, LANE * 0.5, 5.0, light_s + 10 - ego_s)
        add(11, state, -LANE * 0.5, 5.0, light_s + 10 - ego_s)
        add(20, "stop_sign", LANE * 1.5 + 1.0, 2.2, stop_sign_s - ego_s)
        if 40 < t < 48:
            add(30, "person", LANE * 1.5 + 2.0, 0.85, 70 - (t - 40) * 13.4)
        add(oncoming_id, "car", -2 * LANE, 0.75, oncoming_s - ego_s)
        if 44 < t < 58:  # person crossing the road at the stop sign, right to left
            add(31, "person", LANE * 2.2 - (t - 44) * 1.4, 0.85, stop_sign_s - ego_s - 4.0)

        cam, cam_reason = 0, 0
        if 6 <= t < 12:
            cam, cam_reason = 1, 2      # degraded: view blurred
        elif 50 <= t < 53:
            cam, cam_reason, objs = 2, 6, []   # offline: no camera frames
        # our own path for the next 3 s, as the self-learning model would predict it once it has
        # learned this driver (here: the actual future of the scripted drive, straight road)
        ego, d_acc = [], 0.0
        for k in range(1, 46):
            d_acc += speed_profile(t + k * dt) * dt
            if k in (8, 15, 23, 30, 38, 45):
                ego.append([0.0, round(d_acc, 2)])
        lines.append(json.dumps({"t": int(t * 1000), "ms": round(random.uniform(28, 41), 1),
                                 "pitch": round(4.5 + random.gauss(0, 0.1), 2), "roll": 0.0,
                                 "speed": round(v, 2), "cam": cam, "cam_reason": cam_reason, "ego": ego,
                                 "learn_km": round(41.3 + ego_s / 1000, 2), "ego_err": 1.1, "ego_err_phys": 1.8,
                                 "rec": True, "objs": objs}))
        t += dt
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} frames to {OUT}")


if __name__ == "__main__":
    main()
