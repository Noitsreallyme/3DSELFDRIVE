# 3DSELFDRIVE (SDViz): an on-device self-driving visualizer, built from scratch

One phone: camera → **our** detector (SDNet, random init, trained on RunPod) → **our** tracker →
**our** 3D lift → Godot 4 renders the scene (like Rivian renders its driver display in a game engine).
No pretrained weights, no third-party model code. Open plumbing only: PyTorch (training), ffmpeg,
NCNN (on-phone inference runtime), Android SDK / CameraX, Godot 4 (MIT), Blender (assets).
Target phone: Samsung Galaxy A16 (budget tier), scales up to faster phones.

```
data/      phase 1: frames from rides, pre-labels, public-dataset converters, train/val builder
train/     phase 2: SDNet model, dataset+augmentation, loss/decoder, training loop
export/    phase 2: ONNX + NCNN export, INT8 quantization, accuracy check
runpod/    pod setup, BDD100K download, one-shot pipeline
android/   perception/    camera → SDNet (C++/NCNN) → tracker → 3D lift → SceneState (shared library)
           app/           phases 3-4 debug app: live boxes + distances + bird's-eye view + drive recording
           godot-plugin/  exposes perception to Godot (Engine.get_singleton("SDVizPerception"))
           models/        put the trained model here (sdnet-int8.ncnn.param/.bin, sdnet.json)
           hosttest/      host check that the C++ decoder matches Python
godot/     phase 5: the 3D view (light road, dark ego car, blue path, chase cam) + desktop replay
blender/   the asset build scripts and .blend (models are exported to godot/models/)
configs/   classes.yaml (the 12 classes, ids are baked into the model)
docs/      visual target for the 3D renderer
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
bash runpod/get_bdd100k.sh /workspace/data/bdd100k     # ETH mirror, else Berkeley (md5-checked), ~6 GB
bash runpod/train_all.sh                               # detector + lane model at the same time on the one GPU (background)
tail -f logs/det.log logs/lanes.log                    # progress; `bash runpod/train_all.sh stop` stops both
```
(`bash runpod/pipeline.sh` / `bash runpod/pipeline_lanes.sh` run either one on its own.)
From scratch needs a long run: plan **~12–16 h on a 3090/4090-class pod** for stage A (120 epochs over ~70k frames).
`EPOCHS_A=40 bash runpod/pipeline.sh` gives a usable first model in ~4–5 h.

### 2b. Lane model (RunPod, after get_bdd100k.sh)
```bash
bash runpod/pipeline_lanes.sh      # BDD100K lane labels -> SDLane from scratch -> NCNN INT8
```
SDLane is our row-anchor lane model: for 18 image rows × 6 lines (left-left, ego-left, ego-right,
right-right, left road edge, right road edge) it picks which of 100 cells the line crosses (or "absent"),
plus each line's type (solid / dashed / double, white / yellow, other; BDD labels dotted lines as
dashed), plus the row of the nearest stop line and crosswalk. ~4–5 h for 60 epochs.
`python data/convert_lanes.py stats /workspace/data/lanes/v2_bdd_train` shows label coverage. Optional extra data: TuSimple under
`/workspace/data/tusimple` is picked up automatically.

### Data licenses
BDD100K data and labels are licensed for educational, research and not-for-profit use only
(see `docs/DATA_LICENSES.md`). Models trained on it are fine for this prototype; before selling
anything, get a commercial license from UC Berkeley or retrain on data you own.

### 3. Debug app: verify the model and distances (Android Studio)
```bash
cd android && ./fetch_ncnn.sh
cp ../deploy/sdnet-int8.ncnn.param ../deploy/sdnet-int8.ncnn.bin ../deploy/sdnet.json models/
```
Open `android/` in Android Studio → run the `app` configuration. Landscape, phone on a mount, passenger operates.
- HUD: fps, net time (ms), CPU/GPU (auto-picked by measuring both), pitch/roll from the gravity sensor.
- Bottom-right: bird's-eye view with 10 m rings. **Park at known distances and compare** (phase 4 check).
- Calibration lives in the app's `files/calibration.json`: camera height (tape measure!), pitch offset,
  lateral offset. Defaults come from the phone's lens specs.
- "Record" writes `drives/drive_*.jsonl` (all 3D objects per frame). Copy one to `godot/replays/`
  to replay a real drive on your computer.

### 4. The 3D view (Godot 4.7)
On your computer: open `godot/` in Godot 4.7 and press Play. Without a phone it replays
`replays/demo.jsonl` (regenerate with `python3 godot/tools/make_demo_replay.py`).

On the phone:
1. `bash godot/tools/copy_plugin.sh` (builds the perception plugin AARs, with the model inside).
2. In Godot: Project → Install Android Build Template; Project → Export → add Android,
   enable **Use Gradle Build**, permission **Camera**, architecture **arm64-v8a**.
3. Export / one-click deploy to the phone.

Scene: pale road from the Blender kit with scrolling dashes, dark ego car with spinning wheels,
chase camera, blue path ribbon that stops behind a lead car or before a red light, traffic-light
heads with live lamp states, alert toasts ("Red light ahead"). Ego speed is estimated from how fast
stationary objects (lights, signs, cones) approach. Lanes are a fixed 3-lane layout until the lane model exists.

## Self-learning: it learns how you drive (EgoLearner.kt, DriveRecorder.kt)
Mount the phone behind the windshield and drive; there is nothing to set up.
- **Every moment of driving is a lesson.** Each frame the phone predicts our own path for the next
  3 s (the blue ribbon). Three seconds later it knows where we really went (GPS speed + gyro), so it
  trains a small network of ours on that, in the background, continuously, and keeps it between drives.
- **What it learns:** physics alone keeps speed and turn rate; the network learns your corrections
  from context: the car ahead (distance, closing speed), red / yellow / green lights, stop signs,
  people in the path, your speed and recent turning. How early you brake, how you pull away, how
  you take curves.
- **Honest score:** each prediction is scored before it is trained on. The 3D view shows
  "learning your driving · 41.3 km · path error 1.1 m (-39% vs physics)".
- **Drives are recorded automatically** while moving (GPS fix, speed, yaw, detections, predicted
  path) with small camera snapshots at 2/s (640 px), capped at 5 GB (oldest deleted first), all on
  the phone, for training a stronger, camera-based path model on the pod later.
- Predicting other cars' motion is for a later version: off in the phone build, not drawn.
Test on a desktop: `python predict/ego_sim.py --out /tmp/ego && KOTLIN_LIB=... bash android/hosttest/ego/run.sh /tmp/ego/*.jsonl`
(on 30 simulated drives of one consistent driver it ends ~40% better than physics alone).

## Other road users' motion prediction (later version; off in the phone build) (predict/, Motion.kt)
Every tracked car, truck, bus, bike, motorcycle and person gets a predicted path for the next
0.5 to 3 s, live on the phone. Every prediction is stored and, when its time comes, checked against
where the object was actually measured. The app shows the running error in the HUD
("prediction error · avg 2.0 m · at 3 s 3.8 m") and draws each path on the road in the 3D view.
- Baseline: a constant-velocity Kalman filter per track, in a world frame built from our own
  gyro yaw and speed (GPS if location permission is granted, else estimated from parked things),
  so our own braking and turning don't count against it. Must beat a "nothing moves" baseline.
- Learned: a small MLP (ours, random init) that corrects the Kalman path from each track's last
  1 s. Every drive recorded with the app is training data (positions, yaw, speed are logged).
```bash
python predict/eval_replay.py drives/                                   # score recorded drives (ADE / FDE)
python predict/train_predictor.py drives/ --out runs/motion              # train the learned model
python predict/eval_replay.py drives/ --net runs/motion/motion.json      # compare
cp runs/motion/motion.json android/models/          # phone uses it if present
```
`predict/simulate.py` makes synthetic drives to test the code; only real drives say how good it is.
The phone code (Motion.kt) and the Python reference give identical scores on the same drive
(`android/hosttest/motion/run.sh`).

## What's verified (in a Linux sandbox, CPU only)
- Frame extraction + dedupe, HSV traffic-light pre-label, dataset build split by video.
- SDNet trains end to end (synthetic data: mAP@0.5 0.97 in 30 short epochs).
- Export: torch = ONNX = NCNN to 1e-6. INT8 (ACIQ calibration, fp32 heads) = **0 mAP drop** on that test.
  KL calibration broke the model completely, so the script uses ACIQ.
- The app's C++ preprocessing + decoder match Python box-for-box, including 90° rotated frames (android/hosttest).
- Kotlin tracker: keeps IDs through a missed frame, ignores a one-frame traffic-light color glitch.
- Lane model: converter merges BDD's double-edge polylines and assigns ego-relative slots; SDLane
  learns on synthetic roads (row accuracy 67%, line type 94% after a short run); INT8 vs fp32 agree on
  99.8% of rows within ~1 px.
- 3D lift: projected synthetic boxes back to 3D within ~1% (level) and ~3% (6° pitch + 4° roll).
- Kotlin perception core and Godot plugin compile (against Android/Godot 4.7.2 jars); GDScript parses.
- Not yet compiled/run: the CameraX parts and full APKs (the sandbox can't reach Google's Android SDK
  servers), and the Godot scene has not been opened in the editor yet.

## Safety
Passenger/demo tool only. The driver never touches the screen. Mount must not block the view (Fla. Stat. §316.2004).
