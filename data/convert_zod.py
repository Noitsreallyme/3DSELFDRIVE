#!/usr/bin/env python3
"""Zenseact Open Dataset (ZOD Frames) -> our detector labels WITH 3D orientation and size.

ZOD is CC BY-SA 4.0 (commercial use allowed, with attribution + share-alike on the data itself; see
docs/DATA_LICENSES.md). Download needs a link from Zenseact (apply at zod.zenseact.com), then:

    pip install "zod[cli]" pyquaternion
    zod download -y --url="<link>" --output-dir=/workspace/data/zod --subset=frames --version=full \
        --no-lidar --no-oxts --no-vehicle-data --no-dnat          # images (blurred) + annotations only
    python data/convert_zod.py --root /workspace/data/zod --version full --out /workspace/data/public/zod

Label line (normalized box, like every other source, plus 5 extra values):
    cls cx cy w h sin(alpha) cos(alpha) log(L/Lp) log(W/Wp) log(H/Hp)
alpha = observed ("local") yaw = heading - ray angle, our ego convention (x right, z forward):
heading psi = atan2(hx, hz) of the object's forward axis (0 = driving away from us, same way we face),
ray theta = atan2(x, z) of its center; alpha = psi - theta is what the box *looks like*, independent of
where it is in the image. The phone recovers psi = alpha + theta. Lp/Wp/Hp = class prior sizes, the
same numbers as android/.../Lift.kt.

Images are resized to --width (default 1280) on the way out (ZOD's are 3848 px wide).
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np

# our class ids (configs/classes.yaml) and size priors L, W, H (m) = Lift.kt
CLASSES = {"car": 0, "truck": 1, "bus": 2, "motorcycle": 3, "bicycle": 4, "person": 5}
PRIORS = {0: (4.5, 1.85, 1.5), 1: (7.5, 2.5, 3.2), 2: (12.0, 2.55, 3.2), 3: (2.1, 0.8, 1.4),
          4: (1.8, 0.6, 1.6), 5: (0.5, 0.5, 1.7)}
ZOD_MAP = {
    "Vehicle_Car": "car", "Vehicle_Van": "car", "Vehicle_Emergency": "car",
    "Vehicle_Truck": "truck", "Vehicle_Trailer": "truck", "Vehicle_HeavyEquip": "truck",
    "Vehicle_Bus": "bus",
    "VulnerableVehicle_Motorcycle": "motorcycle", "VulnerableVehicle_Bicycle": "bicycle",
    "Pedestrian": "person",
}


def observed_angle(center: np.ndarray, heading: np.ndarray) -> float:
    """camera frame (x right, y down, z forward): heading = object's forward axis."""
    psi = math.atan2(heading[0], heading[2])
    theta = math.atan2(center[0], center[2])
    a = psi - theta
    return math.atan2(math.sin(a), math.cos(a))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--version", default="full", choices=["full", "mini"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--min-px", type=float, default=12.0, help="skip boxes smaller than this (output pixels)")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    from zod import ZodFrames
    from zod.constants import AnnotationProject, Anonymization, Camera

    zod = ZodFrames(dataset_root=str(a.root), version=a.version)
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    (a.out / "labels").mkdir(parents=True, exist_ok=True)
    ids = sorted(zod.get_all_ids())
    if a.limit:
        ids = ids[: a.limit]
    n_img = n_box = n_3d = 0
    hist = np.zeros(12, int)
    for k, fid in enumerate(ids):
        frame = zod[fid]
        try:
            objs = frame.get_annotation(AnnotationProject.OBJECT_DETECTION)
        except Exception:
            continue
        cam = frame.info.get_key_camera_frame(anonymization=Anonymization.BLUR, camera=Camera.FRONT)
        img = cv2.imread(cam.filepath)
        if img is None:
            continue
        H0, W0 = img.shape[:2]
        s = a.width / W0
        img = cv2.resize(img, (a.width, int(round(H0 * s))), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        calib = frame.calibration
        lines = []
        for o in objs:
            if o.unclear:
                continue
            name = ZOD_MAP.get(o.subclass)
            if name is None:
                continue
            c = CLASSES[name]
            x1, y1, x2, y2 = (np.array(o.box2d.xyxy, float) * s).tolist()
            x1, x2 = max(0.0, x1), min(w - 1.0, x2)
            y1, y2 = max(0.0, y1), min(h - 1.0, y2)
            if x2 - x1 < a.min_px or y2 - y1 < a.min_px:
                continue
            row = [c, (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h]
            if o.box3d is not None:
                b = o.box3d.copy()
                b.convert_to(Camera.FRONT, calib)
                if b.center[2] > 1.0:  # in front of the camera
                    heading = b.orientation.rotate([1.0, 0.0, 0.0])
                    al = observed_angle(b.center, heading)
                    L, W_, H_ = b.size
                    pl, pw, ph = PRIORS[c]
                    row += [math.sin(al), math.cos(al), math.log(max(L, 0.1) / pl), math.log(max(W_, 0.1) / pw),
                            math.log(max(H_, 0.1) / ph)]
                    n_3d += 1
            lines.append(" ".join(f"{v:.6g}" if i else str(int(v)) for i, v in enumerate(row)))
            hist[c] += 1
            n_box += 1
        if not lines:
            continue
        stem = f"zod_{fid}"
        cv2.imwrite(str(a.out / "images" / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (a.out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n")
        n_img += 1
        if k % 1000 == 0:
            print(f"{k}/{len(ids)} frames, {n_img} images, {n_box} boxes ({n_3d} with 3D)", flush=True)
    print(f"done: {n_img} images, {n_box} boxes, {n_3d} with orientation + size -> {a.out}")
    print("per class:", {n: int(hist[i]) for n, i in CLASSES.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
