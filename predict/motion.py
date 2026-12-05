"""Motion prediction for tracked objects: where will each car / person be in 0.5..3 s?

Reference implementation. android/perception/.../Motion.kt mirrors it line for line, so a
recorded drive replayed here gives the same numbers as the phone did live.

Frames
  ego frame:   x right, z forward (meters), origin on the road under the phone. Moves and turns with us.
  track frame: a fixed "world" frame from our own odometry: yaw psi from the gyro (+ = we turned
               left) and our speed (GPS, or estimated from parked things), integrated into a pose.
               Objects are tracked and predicted where they really move, so our own braking and
               turning don't count against the prediction. Paths are shown back in the ego frame of
               *now* ("where that car will be, relative to where we are").
  Speed unknown (< 0): the pose stops moving and this degrades to relative motion; still works,
  but our own speed changes then count as prediction error.

Models
  CV     constant-velocity Kalman filter per track (state x, z, vx, vz), distance-aware noise.
  static "it stays where it is relative to us" baseline. CV must beat it to mean anything.
  net    optional small learned model (predict/train_predictor.py) that corrects the CV path
         from the last 1 s of the track. Weights in a JSON the phone loads (assets/motion.json).

Scoring: every prediction is stored and, when its time comes, compared with where the object was
actually measured: displacement error per horizon; ADE = mean over horizons, FDE = at 3 s.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

HORIZONS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)   # seconds
HIST_N, HIST_DT = 10, 0.1                     # learned model input: 10 past points, 0.1 s apart
MIN_HITS = 5                                  # don't predict before a few updates...
MAX_VEL_SIGMA = 2.0                           # ...and before the velocity is known to +-2 m/s
MAX_EVAL_Z = 45.0                             # only score objects this close (depth error grows with z)
GROUPS = {"car": 0, "truck": 0, "bus": 0, "motorcycle": 1, "bicycle": 1, "person": 2}
GROUP_NAMES = ["vehicle", "two_wheeler", "person"]
# white-noise acceleration (m/s^2): lateral, longitudinal; per group
ACCEL = {0: (1.5, 3.0), 1: (1.5, 3.0), 2: (1.0, 1.0)}
# prior velocity spread at track start (m/s): cars can be anything up to highway speed, people walk
VEL0 = {0: 15.0, 1: 10.0, 2: 3.0}


def rot(x: float, z: float, psi: float) -> tuple[float, float]:
    """ego frame -> track frame (psi = our yaw, + left). Inverse: rot(x, z, -psi)."""
    c, s = math.cos(psi), math.sin(psi)
    return x * c - z * s, x * s + z * c


def meas_sigma(z: float) -> tuple[float, float]:
    """Measurement noise of the 3D lift (m): lateral, depth. Monocular depth error ~4% of range."""
    z = max(z, 1.0)
    return 0.25 + 0.015 * z, 0.3 + 0.04 * z


@dataclass
class Kalman:
    group: int
    x: np.ndarray = field(default_factory=lambda: np.zeros(4))
    P: np.ndarray = field(default_factory=lambda: np.diag([1.0, 4.0, 25.0, 25.0]))
    t: float = -1.0
    hits: int = 0

    def init(self, mx: float, mz: float, sx: float, sz: float, t: float):
        v0 = VEL0[self.group] ** 2
        self.x = np.array([mx, mz, 0.0, 0.0])
        self.P = np.diag([sx * sx, sz * sz, v0, v0])   # velocity unknown at start
        self.t, self.hits = t, 1

    def predict_to(self, t: float):
        dt = t - self.t
        if dt <= 0:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        ax, az = ACCEL[self.group]
        q = np.zeros((4, 4))
        for i, a in ((0, ax), (1, az)):
            a2 = a * a
            q[i, i] = a2 * dt ** 4 / 4
            q[i, i + 2] = q[i + 2, i] = a2 * dt ** 3 / 2
            q[i + 2, i + 2] = a2 * dt ** 2
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + q
        self.t = t

    def update(self, mx: float, mz: float, sx: float, sz: float, t: float) -> bool:
        """Returns False (and re-inits) when the measurement is an outlier (Mahalanobis^2 > 25): track swap / bad lift."""
        if self.hits == 0:
            self.init(mx, mz, sx, sz, t)
            return True
        self.predict_to(t)
        S = self.P[:2, :2] + np.diag([sx * sx, sz * sz])
        y = np.array([mx, mz]) - self.x[:2]
        Si = np.linalg.inv(S)
        if float(y @ Si @ y) > 25.0:
            self.init(mx, mz, sx, sz, t)
            return False
        K = self.P[:, :2] @ Si
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ np.eye(2, 4)) @ self.P
        self.hits += 1
        return True

    def ready(self) -> bool:
        return self.hits >= MIN_HITS and max(self.P[2, 2], self.P[3, 3]) < MAX_VEL_SIGMA ** 2

    def path(self) -> list[tuple[float, float]]:
        """Predicted track-frame positions at HORIZONS."""
        return [(self.x[0] + self.x[2] * h, self.x[1] + self.x[3] * h) for h in HORIZONS]


class MotionNet:
    """Tiny MLP that corrects the CV path. Input (all in the current ego frame, meters):
    [10 past offsets from the current position (dx, dz) | current x, z | CV velocity vx, vz | group one-hot(3)]
    Output: 6 (dx, dz) corrections added to the CV path. Same math as MotionNet in Motion.kt."""

    IN = HIST_N * 2 + 4 + 3

    def __init__(self, layers: list[tuple[np.ndarray, np.ndarray]], scale: float = 10.0):
        self.layers, self.scale = layers, scale

    @staticmethod
    def load(path) -> "MotionNet":
        d = json.loads(open(path).read())
        return MotionNet([(np.asarray(l["w"], np.float32), np.asarray(l["b"], np.float32)) for l in d["layers"]],
                         d.get("scale", 10.0))

    def __call__(self, feat: np.ndarray) -> np.ndarray:
        h = feat / self.scale
        for i, (w, b) in enumerate(self.layers):
            h = w @ h + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0)
        return h * self.scale


def features(hist: list[tuple[float, float, float]], t: float, kx: np.ndarray, psi: float, group: int):
    """hist: [(t, X, Z) track frame]. Returns the MotionNet input (ego frame at t) or None if < 1 s of history."""
    if not hist or t - hist[0][0] < HIST_N * HIST_DT - 1e-3:
        return None
    ts = np.array([h[0] for h in hist])
    X = np.array([h[1] for h in hist])
    Z = np.array([h[2] for h in hist])
    cx, cz = kx[0], kx[1]
    f = []
    for k in range(1, HIST_N + 1):
        tk = t - k * HIST_DT
        px, pz = np.interp(tk, ts, X), np.interp(tk, ts, Z)
        f += list(rot(px - cx, pz - cz, -psi))
    ex, ez = rot(cx, cz, -psi)
    vx, vz = rot(kx[2], kx[3], -psi)
    oh = [0.0, 0.0, 0.0]
    oh[group] = 1.0
    return np.array(f + [ex, ez, vx, vz] + oh, np.float32)


class _Stat:
    def __init__(self):
        self.sum = np.zeros(len(HORIZONS))
        self.n = np.zeros(len(HORIZONS))

    def add(self, k: int, e: float):
        self.sum[k] += e
        self.n[k] += 1

    def per_h(self):
        return self.sum / np.maximum(self.n, 1)

    def ade(self):
        return float(self.per_h()[self.n > 0].mean()) if self.n.any() else float("nan")

    def fde(self):
        return float(self.per_h()[-1]) if self.n[-1] else float("nan")


class MotionPredictor:
    """Per-track Kalman + optional net, plus live scoring against what actually happened."""

    def __init__(self, net: MotionNet | None = None):
        self.net = net
        self.ex = self.ez = 0.0       # our pose in the track frame
        self.t_last = -1.0
        self.last_speed = -1.0
        self.kf: dict[int, Kalman] = {}
        self.hist: dict[int, list] = {}
        self.pending: list = []       # (id, t_target, k, model, X, Z)
        self.stats = {m: _Stat() for m in ("cv", "static", "net")}
        self.stats_g = {(m, g): _Stat() for m in ("cv", "static", "net") for g in range(3)}

    def ego_motion(self, t: float, psi: float, speed: float):
        """Integrate our pose (speed in m/s along our heading; < 0 = unknown -> hold)."""
        if self.t_last >= 0 and speed >= 0:
            dt = min(t - self.t_last, 0.5)
            if dt > 0:
                fx, fz = rot(0.0, 1.0, psi)
                self.ex += fx * speed * dt
                self.ez += fz * speed * dt
        self.t_last = t
        self.last_speed = speed

    def to_track(self, x: float, z: float, psi: float) -> tuple[float, float]:
        X, Z = rot(x, z, psi)
        return X + self.ex, Z + self.ez

    def to_ego(self, X: float, Z: float, psi: float) -> tuple[float, float]:
        return rot(X - self.ex, Z - self.ez, -psi)

    def step(self, t: float, psi: float, objs: list[dict], speed: float = -1.0) -> dict[int, dict]:
        """objs: [{id, cls, x, z}] raw lifted positions (ego frame) at time t (s); psi our yaw; speed ours (m/s).
        Returns id -> {"vx","vz" (ego-frame axes, over ground m/s), "path": [(x, z) ego frame at HORIZONS], "src": model}."""
        self.ego_motion(t, psi, speed)
        out = {}
        seen = {}
        for o in objs:
            g = GROUPS.get(o["cls"])
            if g is None:
                continue
            X, Z = self.to_track(o["x"], o["z"], psi)
            seen[o["id"]] = (X, Z, o["z"], g)
            kf = self.kf.get(o["id"])
            if kf is None or kf.group != g:
                kf = self.kf[o["id"]] = Kalman(g)
                self.hist[o["id"]] = []
            sx, sz = meas_sigma(o["z"])
            if not kf.update(X, Z, sx, sz, t):
                # outlier = track swap or bad lift: its old predictions are about another object now
                self.hist[o["id"]] = []
                self.pending = [p for p in self.pending if p[0] != o["id"]]
            h = self.hist[o["id"]]
            h.append((t, X, Z))
            while h and t - h[0][0] > HIST_N * HIST_DT + 0.3:
                h.pop(0)
        self._score(t, seen)
        for i in list(self.kf):
            if i not in seen:
                del self.kf[i], self.hist[i]
        for i, (X, Z, z, g) in seen.items():
            kf = self.kf[i]
            if not kf.ready():
                continue
            cv = kf.path()
            path, src = cv, "cv"
            if self.net is not None:
                f = features(self.hist[i], t, kf.x, psi, g)
                if f is not None:
                    d = self.net(f)
                    path = []
                    for k, (px, pz) in enumerate(cv):
                        ex, ez = rot(px, pz, -psi)
                        path.append(rot(ex + float(d[2 * k]), ez + float(d[2 * k + 1]), psi))
                    src = "net"
            if z <= MAX_EVAL_Z:
                for k, hz in enumerate(HORIZONS):
                    self.pending.append((i, g, t + hz, k, "cv", *cv[k]))
                    self.pending.append((i, g, t + hz, k, "static", X, Z))
                    if src == "net":
                        self.pending.append((i, g, t + hz, k, "net", *path[k]))
            vx, vz = rot(kf.x[2], kf.x[3], -psi)
            out[i] = {"vx": vx, "vz": vz, "path": [self.to_ego(px, pz, psi) for px, pz in path], "src": src}
        return out

    def _score(self, t: float, seen: dict):
        keep = []
        for p in self.pending:
            i, g, tt, k, m, px, pz = p
            if t < tt - 0.05:
                keep.append(p)
                continue
            if t <= tt + 0.15 and i in seen:
                X, Z = seen[i][0], seen[i][1]
                e = math.hypot(X - px, Z - pz)
                self.stats[m].add(k, e)
                self.stats_g[(m, g)].add(k, e)
            # else: too late or the object is gone -> unscored
        self.pending = keep

    def report(self) -> dict:
        r = {}
        for m, s in self.stats.items():
            if s.n.any():
                r[m] = {"ade": s.ade(), "fde": s.fde(), "n": int(s.n.sum()),
                        "per_h": {f"{h}s": round(float(v), 3) for h, v in zip(HORIZONS, s.per_h())}}
        for (m, g), s in self.stats_g.items():
            if s.n.any():
                r.setdefault(f"{m}/{GROUP_NAMES[g]}", {"ade": s.ade(), "fde": s.fde(), "n": int(s.n.sum())})
        return r
