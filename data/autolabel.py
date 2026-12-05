#!/usr/bin/env python3
"""Phase 1: pre-label frames with an open COCO-pretrained detector for CVAT.

Writes YOLO-format labels in our class space (configs/classes.yaml), guesses
traffic-light colors by HSV, and packs a CVAT "YOLO 1.1" annotation zip you
upload onto a CVAT task that already holds the same images. You then only fix
mistakes and add cones.

    python data/autolabel.py frames/ --out prelabels/ --model yolo11x.pt --conf 0.35

Backends:
  ultralytics  any Ultralytics checkpoint (YOLO11, RT-DETR). Dev-time labeling aid only.
  onnx         a YOLOX / YOLOv8-style ONNX export run through onnxruntime, for a
               fully Apache-2.0 tool chain. Expects COCO-80 class order.
  sdnet        OUR OWN trained checkpoint (train/train.py output). Use this from the
               second labeling round on: fully self-built, and it predicts light colors.

    python data/autolabel.py frames/ --out prelabels/ --backend sdnet --model runs/stageA/best.pt
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import list_images, load_classes, name_to_id, write_yolo_label, xyxy_to_yolo  # noqa: E402
from tl_color import guess_state  # noqa: E402

COCO_TRAFFIC_LIGHT = 9


class UltralyticsBackend:
    def __init__(self, weights: str, conf: float, imgsz: int, device: str | None):
        from ultralytics import YOLO  # imported lazily: optional dependency

        self.model = YOLO(weights)
        self.kw = dict(conf=conf, imgsz=imgsz, verbose=False)
        if device:
            self.kw["device"] = device

    def __call__(self, img: np.ndarray) -> list[tuple[int, float, float, float, float, float]]:
        r = self.model.predict(img, **self.kw)[0]
        b = r.boxes
        return [
            (int(c), *map(float, xyxy), float(s))
            for c, xyxy, s in zip(b.cls.tolist(), b.xyxy.tolist(), b.conf.tolist())
        ]


class OnnxBackend:
    """Minimal YOLOv8-style head decoder: output (1, 4+80, N) in letterboxed px."""

    def __init__(self, weights: str, conf: float, imgsz: int, iou: float = 0.5):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(weights, providers=ort.get_available_providers())
        self.inp = self.sess.get_inputs()[0].name
        self.conf, self.imgsz, self.iou = conf, imgsz, iou

    def __call__(self, img: np.ndarray):
        h, w = img.shape[:2]
        s = self.imgsz / max(h, w)
        nh, nw = round(h * s), round(w * s)
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, np.uint8)
        canvas[:nh, :nw] = cv2.resize(img, (nw, nh))
        x = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255
        out = self.sess.run(None, {self.inp: x})[0][0]
        if out.shape[0] < out.shape[1]:
            out = out.T  # -> (N, 84)
        scores = out[:, 4:]
        cls = scores.argmax(1)
        conf = scores[np.arange(len(cls)), cls]
        keep = conf >= self.conf
        boxes, cls, conf = out[keep, :4], cls[keep], conf[keep]
        xyxy = np.stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2,
                         boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2], 1) / s
        idx = cv2.dnn.NMSBoxesBatched(
            [[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in xyxy],
            conf.tolist(), cls.tolist(), self.conf, self.iou)
        idx = np.array(idx).reshape(-1)
        return [(int(cls[i]), *map(float, xyxy[i]), float(conf[i])) for i in idx]


class SDNetBackend:
    """Our checkpoint. Returns detections already in OUR class ids (flag: native=True)."""

    native = True

    def __init__(self, weights: str, conf: float, imgsz: int, device: str | None):
        import torch

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "train"))
        from dataset import letterbox
        from loss_decode import decode
        from model import SDNet

        ck = torch.load(weights, map_location="cpu")
        meta = ck["meta"]
        self.model = SDNet(len(meta["names"]), width=meta.get("width", 1.0))
        self.model.load_state_dict(ck["model"])
        self.dev = torch.device(device if device and device != "cpu" else ("cuda" if torch.cuda.is_available() else "cpu"))
        if device and device.isdigit():
            self.dev = torch.device(f"cuda:{device}")
        self.model.to(self.dev).eval()
        self.imgsz = imgsz if imgsz % 32 == 0 else meta["imgsz"]
        self.conf, self.torch, self.letterbox, self.decode = conf, torch, letterbox, decode

    def __call__(self, img: np.ndarray):
        lb, s, _, _ = self.letterbox(img, self.imgsz)
        x = self.torch.from_numpy(cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).copy()).float()[None]
        with self.torch.no_grad():
            hm, wh, off = self.model(x.to(self.dev))
        d = self.decode(self.torch.sigmoid(hm), wh, self.torch.sigmoid(off), conf=self.conf)[0]
        return [(int(c), x1 / s, y1 / s, x2 / s, y2 / s, float(sc)) for x1, y1, x2, y2, sc, c in d]


def make_cvat_zip(zip_path: Path, names: dict[int, str], label_dir: Path, images: list[Path]) -> None:
    """CVAT 'YOLO 1.1' import layout: obj.names, obj.data, train.txt, obj_train_data/*.txt."""
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("obj.names", "".join(f"{names[i]}\n" for i in sorted(names)))
        z.writestr("obj.data", f"classes = {len(names)}\ntrain = data/train.txt\nnames = data/obj.names\nbackup = backup/\n")
        z.writestr("train.txt", "".join(f"data/obj_train_data/{p.name}\n" for p in images))
        for p in images:
            lbl = label_dir / f"{p.stem}.txt"
            z.writestr(f"obj_train_data/{p.stem}.txt", lbl.read_text() if lbl.exists() else "")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--backend", choices=["ultralytics", "onnx", "sdnet"], default="ultralytics")
    ap.add_argument("--model", default="yolo11x.pt", help="big model is fine here: this runs on the 3090, not the phone")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=1280, help="large input helps tiny distant traffic lights")
    ap.add_argument("--device", default=None, help="e.g. 0 for the first GPU")
    ap.add_argument("--min-px", type=int, default=6, help="drop boxes smaller than this on either side")
    args = ap.parse_args()

    names, coco_map = load_classes()
    n2i = name_to_id(names)
    if args.backend == "ultralytics":
        backend = UltralyticsBackend(args.model, args.conf, args.imgsz, args.device)
    elif args.backend == "onnx":
        backend = OnnxBackend(args.model, args.conf, args.imgsz)
    else:
        backend = SDNetBackend(args.model, args.conf, args.imgsz, args.device)
    native = getattr(backend, "native", False)

    images = list_images(args.frames)
    images = [p for p in images if "_duplicates" not in p.parts]
    if not images:
        print(f"no images under {args.frames}", file=sys.stderr)
        return 1

    label_dir = args.out / "labels"
    counts: dict[str, int] = {}
    for i, p in enumerate(images, 1):
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        rows = []
        for coco_id, x1, y1, x2, y2, _ in backend(img):
            if min(x2 - x1, y2 - y1) < args.min_px:
                continue
            if native:
                cid = coco_id  # already our class id
            elif coco_id == COCO_TRAFFIC_LIGHT:
                cid = n2i[guess_state(img[int(y1):int(y2), int(x1):int(x2)])]
            elif coco_id in coco_map:
                cid = coco_map[coco_id]
            else:
                continue
            rows.append((cid, *xyxy_to_yolo(x1, y1, x2, y2, w, h)))
            counts[names[cid]] = counts.get(names[cid], 0) + 1
        write_yolo_label(label_dir / f"{p.stem}.txt", rows)
        if i % 100 == 0:
            print(f"{i}/{len(images)}")

    zip_path = args.out / "cvat_prelabels.zip"
    make_cvat_zip(zip_path, names, label_dir, images)
    print(f"labeled {len(images)} images -> {label_dir}")
    print("boxes per class:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print(f"CVAT: create a task with these images, then Actions > Upload annotations > YOLO 1.1 > {zip_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
