# SDViz handoff (for an assistant picking this up cold)

Repo: https://github.com/Noitsreallyme/3DSELFDRIVE (branch `main`, public, so do not commit secrets, pod
addresses or personal info). Owner: Talon. Goal: a Rivian-style 3D "what the car sees" visualizer that
runs fully on an Android phone (Samsung Galaxy A16, also tablets), with every neural net trained by us
from random init. Open-source plumbing (PyTorch, NCNN, Godot, Blender) is fine; pretrained weights are not.

## 1. Pipeline at a glance

```
phone camera (CameraX, Kotlin)
  -> CameraHealth (luma, sharpness, fps, thermal)          -> "CAMERA SYSTEM DEGRADED / OFFLINE" alert
  -> Detector: SDNet via NCNN (C++/JNI, Vulkan GPU or CPU)  -> boxes for 12 classes
  -> Tracker (IoU + Kalman-ish smoothing, ids)
  -> Lift: 2D box -> 3D position (road-plane + size-prior fusion, uses Calibration + IMU pitch/roll)
  -> Odometry (GPS speed, fallback speed from static objects), Horizon (IMU gravity pitch/roll, gyro yaw)
  -> EgoLearner: predicts OUR OWN path 0.5..3 s ahead, learns online from how you drive
  -> DriveRecorder: auto-records drives (jsonl + 2 fps 640 px snapshots, 5 GB cap)
  -> SceneState.pack() -> float array (format v5) -> Godot plugin -> Godot 4.7 3D scene
```

Product rules the owner set (keep them):
- comma.ai's openpilot model was added on the owner's request (reverses an earlier "no comma" rule).
- Phone version does NOT predict or draw other cars' future motion (`predictOthers=false`). Only our own
  path is drawn (the blue ribbon). Motion prediction for others exists in code for a later version.
- The car learns from how you drive (EgoLearner), using GPS + IMU.
- Camera alert wording is exact: "CAMERA SYSTEM DEGRADED — DRIVE WITH CAUTION" and "CAMERA SYSTEM OFFLINE".
  The alert card (`godot/scripts/camera_alert.gd` + Blender-rendered art) was redone to match the owner's
  reference image; don't restyle it casually.
- Do not scrape Tesla (or anyone's) footage. Checksum-verify downloaded datasets.

## 2. Repo layout

| Path | What |
|---|---|
| `configs/classes.yaml` | the 12 detector classes (car, truck, bus, person, bicycle, motorcycle, tl_red/yellow/green/off, stop_sign, cone, ...) |
| `data/` | dataset converters: `convert_public.py` (BDD100K → our format), `convert_lanes.py` (BDD lanes → SDLane v2 labels + stats), `build_dataset.py`, `shrink.py` (pre-resize JPEGs), `tl_color.py`, `autolabel.py` (own footage → CVAT), `extract_frames.py`, `common.py` |
| `train/` | `model.py` (SDNet, CenterNet-style), `train.py`, `dataset.py`, `loss_decode.py`, `gpu_aug.py` (GPU mosaic/aug), `lane_model.py` + `train_lanes.py` + `lane_data.py` (SDLane v2) |
| `export/` | `export.py` (PyTorch → NCNN, writes `deploy/`), `export_lanes.py`, `quantize.sh` (INT8), `check_quant.py` (per-class INT8 vs fp32), `keep_heads_fp32.py` |
| `runpod/` | `setup.sh`, `get_bdd100k.sh`, `pipeline.sh` (detector), `pipeline_lanes.sh`, `train_all.sh` (runs both at once) |
| `predict/` | Python twins of the phone's motion/ego logic + simulators and evaluators (`motion.py`, `ego_sim.py`, `simulate.py`, `replay.py`, `eval_replay.py`, `train_predictor.py`, `annotate_replay.py`) |
| `android/perception/` | the on-device library (Kotlin + C++). Key files under `src/main/java/dev/sdviz/perception/`: `Perception.kt` (orchestrator + `SceneState.pack`), `Detector.kt`, `Tracker.kt`, `Lift.kt`, `Calibration.kt`, `Horizon.kt`, `Odometry.kt`, `EgoLearner.kt`, `DriveRecorder.kt`, `CameraHealth.kt`, `Motion.kt`. C++: `src/main/cpp/sdnet.cpp`, `sdnet_jni.cpp`, `hash_shim.cpp`, `CMakeLists.txt` |
| `android/godot-plugin/` | `SDVizPlugin.kt`: Godot Android plugin exposing `start`, `getLatest`, `getFrameCount`, `getClassNames`, `startRecording`, `stopRecording`, `setMount`, `calibrateDistance`, `getCalibration`; signals `perception_started`, `perception_error` |
| `android/app/` | plain 2D debug app (camera + box overlay + bird's-eye view), useful to check the model without Godot |
| `android/models/` | put the exported model here: `sdnet.ncnn.param/.bin` (fp32) or `sdnet-int8.ncnn.*`, plus `sdnet.json`. Detector.kt prefers INT8 if present |
| `android/hosttest/{motion,ego}/` | JVM host tests for Motion.kt / EgoLearner.kt (run.sh, compiles with kotlinc jars) |
| `godot/` | the 3D app. `scripts/main.gd` (scene), `perception_source.gd` (plugin or demo replay), `perception_frame.gd` (parses pack v1..v5), `actor.gd`, `road.gd`, `path_ribbon.gd`, `hud.gd`, `camera_alert.gd`, `debug_panel.gd` (DEBUG menu); `models/` (GLBs from Blender); `replays/` (demo drive); `tools/make_demo_replay.py`, `copy_plugin.sh`; `addons/sdviz_perception/` (plugin glue, AARs go in `bin/`); `export_presets.cfg` (Android, gradle build, arm64, package `dev.sdviz.viz`) |
| `blender/` | scripts that build the vehicle/prop GLBs and the camera-alert art (`build_vehicles.py`, `build_props.py`, `export_all.py`, ...) |
| `docs/` | `BUILD_DEMO_APK.md` (full build steps), `DATA_LICENSES.md`, `visual_target.*` (look we're going for) |

## 3. Models

- **SDNet** (detector): CenterNet-style, heatmap + size + offset heads, 12 classes, input 320 px for the A16
  (416 for faster phones). Trained in two stages: A = public data (BDD100K) from random init, B = optional
  fine-tune on the owner's own footage.
- **SDLane v2** (lanes): row-anchor model with 6 slots (4 lane lines + left/right curb), 7 line types + none
  (solid/dashed white, solid/dashed/double yellow, double white, ...), plus a cross head for stop line /
  crosswalk ((R+1)×2 outputs). Trained (finished), exported by `export/export_lanes.py` to
  `deploy_lanes/sdlane-int8.ncnn.*` + `sdlane.json`; runs on the phone every 2nd frame (optional asset:
  without it no lines are drawn).
- Precision: INT8 hurt traffic-light classes at epoch 7 (tl_green 0.364 → 0.314), so the demo ships **fp32**.
  Re-run `export/check_quant.py` on newer checkpoints before switching to INT8.

## 4. Training on RunPod

- One RTX 3090 pod with a network volume at `/workspace`. Repo checked out at `/workspace/sdviz`, data under
  `/workspace/data`. Connection details and the SSH key are on the owner's Mac (`~/.ssh`), not in this repo.
- Start/stop: `cd /workspace/sdviz && git pull && bash runpod/train_all.sh` (detector + lanes concurrently,
  nohup'd); `bash runpod/train_all.sh stop`.
- Logs: `tail -f logs/det.log logs/lanes.log`; `nvidia-smi` for utilisation.
- Outputs: `runs/stageA/best.pt`, `runs/stageA/last.pt` (+ `deploy/`), `runs/lanes/best.pt` (+ `deploy_lanes/`).
- Knobs (env): `BATCH_DET` (96), `BATCH_LANES` (64), `GPU_MEM_DET` (0.6), `GPU_MEM_LANES` (0.35),
  `EPOCHS_A` (120), `IMGSZ` (320), `WORKERS`.
- Speed fixes already in: JPEG decode in loader workers via cv2 `IMREAD_REDUCED_COLOR_2/4/8` (nvJPEG in the
  main process was capped ~325 img/s), GPU augmentation, chunked batch assembly, per-process memory cap,
  `expandable_segments`. Results: detector epoch ~261 s (was 525), lanes ~463 img/s, GPU 69–99 %.
- Export a checkpoint for the phone:
  `python export/export.py runs/stageA/best.pt --out deploy --imgsz 320` → copy `deploy/sdnet.ncnn.param`,
  `sdnet.ncnn.bin`, `sdnet.json` into `android/models/`.
- Current state (when this was written): lane training finished; detector still training; the first demo
  APK used the epoch 7 detector checkpoint. Check `logs/det.log` for the current epoch/mAP and export the newest `best.pt`.

## 4b. Pod how-to: check progress, pull checkpoints, export, keep training

All commands run from the Mac (which holds the SSH key). Set once per terminal (fill in from the
RunPod console, "Connect" > "SSH over exposed TCP"):
```bash
POD="-p <PORT> root@<POD_IP>"            # e.g. what the private handoff copy lists
```

**Check progress**
```bash
ssh $POD 'cd /workspace/sdviz && tail -n 30 logs/det.log; tail -n 30 logs/lanes.log; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv'
ssh $POD 'cd /workspace/sdviz && grep -iE "epoch|map|val" logs/det.log | tail -n 20'      # detector scores per eval (every 5 epochs)
ssh $POD 'cd /workspace/sdviz && ls -la runs/stageA runs/lanes'                           # checkpoints + times
ssh $POD 'pgrep -af "train/train"'                                                         # is it still running?
```

**Export on the pod and pull the phone files** (fp32 detector; the lane model ships INT8 with fp32 heads)
```bash
ssh $POD 'cd /workspace/sdviz && python export/export.py runs/stageA/best.pt --out deploy --imgsz 320'
mkdir -p android/models
scp -P <PORT> root@<POD_IP>:/workspace/sdviz/deploy/{sdnet.ncnn.param,sdnet.ncnn.bin,sdnet.json} android/models/
scp -P <PORT> root@<POD_IP>:/workspace/sdviz/deploy_lanes/{sdlane-int8.ncnn.param,sdlane-int8.ncnn.bin,sdlane.json} android/models/
rm -f android/models/sdnet-int8.ncnn.*      # Detector.kt prefers INT8 if present; we ship fp32 for now
```
Use `best.pt` (highest validation score) normally; `last.pt` is the newest epoch. To try INT8 for the
detector: `bash export/quantize.sh deploy` then `python export/check_quant.py deploy --list /workspace/data/ds_public/val.txt --n 1000`
and only ship it if no class drops noticeably (traffic lights did at epoch 7).

**Pull the raw checkpoints too** (backup, or to evaluate on the Mac)
```bash
mkdir -p ckpt && scp -P <PORT> root@<POD_IP>:/workspace/sdviz/runs/stageA/{best,last}.pt ckpt/
scp -P <PORT> root@<POD_IP>:/workspace/sdviz/runs/lanes/{best,last}.pt ckpt/lanes_ 2>/dev/null || true
```
(The network volume at /workspace survives pod stops; the container disk does not.)

**Keep training / continue after a stop.** There is no optimizer-state resume; continue from our own
weights with `--init` (still fully self-trained) and a lower learning rate:
```bash
ssh $POD 'cd /workspace/sdviz && git pull && setsid nohup python train/train.py --data /workspace/data/ds_public/data.yaml \
  --init runs/stageA/last.pt --imgsz 320 --batch 96 --epochs 60 --lr 1e-3 --warmup 1 --out runs/stageA2 \
  > logs/det2.log 2>&1 & echo started'
# lanes, the same way:
ssh $POD 'cd /workspace/sdviz && setsid nohup python train/train_lanes.py --list-dir /workspace/data/lanes \
  --init runs/lanes/last.pt --epochs 30 --batch 64 --out runs/lanes2 > logs/lanes2.log 2>&1 & echo started'
```
Then export from `runs/stageA2/best.pt` (or `runs/lanes2/best.pt` with `export/export_lanes.py` +
`export/quantize.sh deploy_lanes lanes`). Starting both fresh at once (detector + lanes, from random
init) is `bash runpod/train_all.sh`; stop with `bash runpod/train_all.sh stop`.

**Fine-tune on the owner's own drives (stage B).** The phone records drives (jsonl + 2 fps 640 px
snapshots) to `Android/data/<package>/files/drives/`. Pull with `adb pull`, label with
`data/autolabel.py` → CVAT, put under `/workspace/data/own`, then `bash runpod/pipeline.sh` runs stage B
automatically.

**Rebuild the APK with new models:** copy into `android/models/` as above, then section 6 below.

## 4c. Car orientation + 3D size (detector yaw/size heads, Zenseact data)

The detector has two small extra heads: observed yaw (sin, cos) and 3D size (log ratio to the class
prior). They are trained ONLY on 3D-labeled data with everything else frozen, so 2D detection is not
touched. Data: Zenseact Open Dataset (CC BY-SA 4.0, commercial use OK). **The owner must request a
download link at zod.zenseact.com** (free, by form). Then on the pod:
```bash
pip install "zod[cli]" pyquaternion
zod download -y --url="<link from Zenseact>" --output-dir=/workspace/data/zod --subset=frames --version=full \
    --no-lidar --no-oxts --no-vehicle-data --no-dnat
python data/convert_zod.py --root /workspace/data/zod --version full --out /workspace/data/public/zod
python data/build_dataset.py --public /workspace/data/public/zod --out /workspace/data/ds_zod --val 0.05
python train/train.py --data /workspace/data/ds_zod/data.yaml --init runs/stageA/best.pt --only-3d \
    --imgsz 320 --batch 96 --epochs 30 --out runs/stage3d > logs/det3d.log 2>&1
python export/export.py runs/stage3d/best.pt --out deploy --imgsz 320   # prints "3D heads: exported"
```
`best.pt` of an --only-3d run = its newest epoch (2D mAP can't change). Watch `rot=` and `dim=` in the
log fall. The phone uses them automatically when present (sdnet.json has3d; C++ checks the channel
count): parked and side-on cars get their real heading, sizes pick Sedan/SUV/Pickup/Box truck, and
distance + self-calibration use each car's predicted height. Until then a box-shape guess turns
side-on cars (godot/scripts/actor.gd _shape_yaw).

## 4d. comma.ai openpilot model (lanes, road edges, lead, path)

MIT-licensed, not trained by us (owner's choice). On the Mac (it can reach Hugging Face):
```bash
pip install onnx onnxruntime numpy
python tools/openpilot/prepare_openpilot.py --out android/models   # downloads, verifies SHA-256, writes op_driving.json, benchmarks
```
It ships as an asset (~70 MB) and runs with ONNX Runtime on its own thread (OpenpilotModel.kt;
inputs warped from our one camera into comma's road + wide frames by cpp/opwarp.cpp). DEBUG >
MODELS turns it off or caps its rate. Its lane/edge geometry is fused with our lane model's paint
types (Perception.fuseLanes); its lead and plan show in DEBUG. Expected ~7-12 Hz on the A16.
Not verified on a device yet; host test: android/hosttest/openpilot/run.sh.

## 5. Data and licenses

- BDD100K (images, boxes, lane polylines) is the main training set. Its license is research / non-profit
  only; a commercial product needs a UC Berkeley license or retraining on data you own. See `docs/DATA_LICENSES.md`.
- Lane label coverage (train): dashed_white 65.5k, solid_white 48.2k, double_yellow 25.5k, solid_yellow 10.6k,
  double_white 3.6k, dashed_yellow 0.8k (weak); crosswalk 23.8k, stop_line 11.2k; curbs L 32.7k / R 36.9k.
- Own footage path: `data/autolabel.py` → CVAT → `build_dataset.py --own` (stage B).

## 6. Building the APK (details in docs/BUILD_DEMO_APK.md)

Built on the owner's Mac (the cloud sandbox can't reach Google's Android servers).
1. Android SDK + NDK **r29** (`ndkVersion "29.0.14206865"` in build.gradle.kts), JDK 17.
2. `bash godot/tools/copy_plugin.sh` (builds the :perception + :godot-plugin AARs, fetches the NCNN prebuilt,
   copies them to `godot/addons/sdviz_perception/bin/`); optional 2D app: `(cd android && ./gradlew :app:assembleDebug)`.
3. Godot 4.7 export: `godot --headless --path godot --export-debug "Android" ../build/SDViz-debug.apk`.

Known gotchas:
- **Link error `std::__ndk1::__hash_memory`** from the NCNN prebuilt's glslang with newer NDK libc++:
  fixed by `src/main/cpp/hash_shim.cpp` (keep it in CMakeLists).
- **`--install-android-build-template` hangs** headless: install the template from the editor menu, or unzip
  `android_source.zip` from the export templates into `godot/android/build/` and write the version to
  `godot/android/.build_version`.
- `gradlew` must be executable (fixed in git with `update-index --chmod=+x`).
- File transfer limit of ~20 MiB between assistant sessions / project files: move models via git, the pod,
  or directly on the Mac rather than through chat attachments.
- Godot↔Kotlin pack format must match: `SceneState.pack()` in Perception.kt and `perception_frame.gd`
  (currently v7: header 100 floats incl. lanes + openpilot, 30 per object incl. heading). Bump both together.

## 7. Distance / calibration math

- Camera intrinsics: `Calibration.fromLensSpecs` uses Camera2 `LENS_INTRINSIC_CALIBRATION` (scaled by
  stream width / active-array width; `focalSource=2`), else focal length / sensor width (`focalSource=1`),
  else a default guess (`0`). Saved in the app's `filesDir/calibration.json`; the phone's own focal always
  overrides a saved guess.
- Pitch = IMU gravity pitch (Horizon.kt) + saved `pitchOffsetDeg` (+ = looking down). Roll from IMU.
- Lift.kt computes two independent distances per object:
  - road plane: ray through the box bottom hits the road at `camHeight / tan(angle below level)`;
  - size prior: `fy * classHeight / boxHeightPx`;
  then fuses them. Debug menu shows both ("road", "size") and their ratio.
- Horizon row in the image: `y = cy − fy·tan(pitch)`.
- Park check ("I'm X m behind a car"): offset = atan(h/d) − atan((y_bottom − cy)/fy) − gravityPitch.
- Self-calibration (AutoCalib.kt): for each whole, confident car, beta = box-bottom angle below level
  (IMU-levelled) and zs = fy·1.5 m/boxHeightPx. Flat road: tan(beta + offset) = height / zs. Robust
  Gauss-Newton in ln(zs)-space (noise lives in zs), priors around the saved answer that tighten with
  persisted evidence, step-limited (5 cm, 0.5° per refit). Manual edits set autoHeight/autoPitch=false.
- Debug menu → DISTANCE / CALIBRATION has all manual tools (height, pitch slider, park check, size-prior
  height suggestion, camera view with the assumed horizon).

## 8. Open issues / next steps (in priority order)

1. Automatic calibration is implemented (AutoCalib.kt, see BUILD_DEMO_APK.md section 5) but not yet
   tested on a real drive. Watch DEBUG > auto status. Known: absolute scale rests on an average car height
   of 1.5 m (CAR_H); the host test shows ~2 % height error from car-height spread.
2. Wire SDLane v2 (then call `Perception.observeHorizon()` with the lane vanishing point) into the phone (NCNN, second net) and draw lane lines/curbs/stop lines in Godot.
3. Rebuild the APK with the newest detector checkpoint (fp32); re-check INT8 per class later.
4. Confirm the v5 debug UI compiles/works on device (written without a local Godot/Android build).
5. Stage B fine-tune on the owner's recorded drives (DriveRecorder output) once enough is collected.
6. Commercial licensing question for BDD100K-trained weights (see licenses).
