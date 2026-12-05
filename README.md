# 3DSELFDRIVE (SDViz): an on-device self-driving visualizer, built from scratch

One phone: camera → **our** detector (SDNet, random init, trained on RunPod) → **our** tracker → display.
No pretrained weights, no third-party model code, no game engine. Open plumbing only:
PyTorch (training), ffmpeg, NCNN (on-phone inference runtime), Android SDK / CameraX.

```
data/      phase 1: frames from rides, pre-labels, public-dataset converters, train/val builder
train/     phase 2: SDNet model, dataset+augmentation, loss/decoder, training loop
export/    phase 2: ONNX + NCNN export, INT8 quantization, accuracy check
runpod/    pod setup, BDD100K download, one-shot pipeline
android/   phase 3: 2D proof app (Kotlin + C++), plus a host test for the C++ decoder
configs/   classes.yaml (the 12 classes, ids are baked into the model)
docs/      visual target for the 3D renderer (phase 5)
```

## Classes
car, truck, bus, motorcycle, bicycle, person, tl_red, tl_yellow, tl_green, tl_off, stop_sign, cone.

## SDNet (train/model.py)
Our anchor-free, center-point detector: inverted-residual backbone (strides 4–32) → top-down
FPN to stride 4 → three heads: class heatmaps, log box size, sub-cell offset. Stride-4 output
keeps far-away traffic lights detectable at 320–416 px input. "NMS" is a 3×3 peak check, so
the phone decoder is ~40 lines of C++. ~1.9 M params, ~2.7 GFLOPs at 416. `--width 0.75` for weak phones.
Input normalization is inside the graph: the phone feeds raw RGB 0–255.

## Run it

### 1. Your own footage (any computer with Python)
```bash
pip install -r requirements.txt
python data/extract_frames.py rides/*.mp4 --out frames/            # 2 fps, drops duplicates (red-light waits)
```
Label in CVAT (open source). Optional speed-up: `data/autolabel.py` pre-draws boxes; after the
first training round use **our own** checkpoint for this instead of a COCO model.
Export from CVAT as "YOLO 1.1" and unzip to `/workspace/data/own/`.

### 2. RunPod (any single GPU pod with the PyTorch template, network volume at /workspace)
```bash
cd /workspace/sdviz
bash runpod/setup.sh                                   # deps + NCNN int8 tools (pinned to the app's NCNN release)
bash runpod/get_bdd100k.sh /workspace/data/bdd100k     # official ETH mirror, no login, ~6 GB
bash runpod/pipeline.sh                                # convert → train from scratch → fine-tune → export → INT8 → check
```
From scratch needs a long run: plan **~12–16 h on a 3090/4090-class pod** for stage A (120 epochs over ~70k frames).
`EPOCHS_A=40 bash runpod/pipeline.sh` gives a usable first model in ~4–5 h.

### 3. Phone app (Android Studio on your computer)
```bash
cd android && ./fetch_ncnn.sh
cp ../deploy/sdnet-int8.ncnn.param ../deploy/sdnet-int8.ncnn.bin ../deploy/sdnet.json app/src/main/assets/
```
Open `android/` in Android Studio → Run. Landscape, phone on a mount, passenger operates.
The HUD shows fps, net time (ms) and CPU/GPU: that's the phase 2 on-phone benchmark.

## What's verified (in a Linux sandbox, CPU only)
- Frame extraction + dedupe, HSV traffic-light pre-label, dataset build split by video.
- SDNet trains end to end (synthetic data: mAP@0.5 0.97 in 30 short epochs).
- Export: torch = ONNX = NCNN to 1e-6. INT8 (ACIQ calibration, fp32 heads) = **0 mAP drop** on that test.
  KL calibration broke the model completely, so the script uses ACIQ.
- The app's C++ preprocessing + decoder match Python box-for-box, including 90° rotated frames (android/hosttest).
- Kotlin tracker: keeps IDs through a missed frame, ignores a one-frame traffic-light color glitch.
- Not yet compiled: the full Android app (the sandbox can't reach Google's Android SDK servers).

## Safety
Passenger/demo tool only. The driver never touches the screen. Mount must not block the view (Fla. Stat. §316.2004).
