# Build the demo APKs (Mac)

Two APKs:
- **SDViz (3D view, Godot)**: the Rivian-style view. DEBUG button (bottom right) opens the debug menu:
  live camera / demo replay switch, replay speed + pause, perception + model timing, bird's-eye view
  of detections, self-learning panel, alert test buttons, device info, event log.
  Without a camera or model it falls back to the demo drive automatically.
- **SDViz Debug (2D app)**: live camera feed with boxes, BEV, calibration. `android/app`.

Needs: Android Studio (SDK 35 + NDK 29.0.14206865, see perception/build.gradle.kts), JDK 17, Godot 4.7 editor + its Android export templates.

## 1. Model from the pod (any checkpoint works; training continues)
On the pod:
```bash
cd /workspace/sdviz
CK=runs/stageA/best.pt; [ -f $CK ] || CK=runs/stageA/last.pt
python export/export.py $CK --out deploy_demo --imgsz 320      # fp32 NCNN (no INT8 step needed for the demo)
ls deploy_demo/sdnet.ncnn.param deploy_demo/sdnet.ncnn.bin deploy_demo/sdnet.json
```
On the Mac (repo root):
```bash
scp -P 26817 -i ~/.ssh/id_ed25519 root@64.119.209.250:/workspace/sdviz/deploy_demo/{sdnet.ncnn.param,sdnet.ncnn.bin,sdnet.json} android/models/
```
(The phone loads sdnet-int8.ncnn.* if present, else sdnet.ncnn.*. Lanes aren't on the phone yet.)

## 2. Plugin for Godot + 2D debug app
```bash
git pull
bash godot/tools/copy_plugin.sh                    # builds :perception + :godot-plugin AARs -> godot/addons/sdviz_perception/bin
(cd android && ./gradlew :app:assembleDebug)       # 2D app -> android/app/build/outputs/apk/debug/app-debug.apk
```

## 3. Godot APK
```bash
GODOT=/Applications/Godot.app/Contents/MacOS/Godot
$GODOT --headless --path godot --install-android-build-template   # once (creates godot/android/build); may hang, see below
mkdir -p build
$GODOT --headless --path godot --export-debug "Android" ../build/SDViz-debug.apk
```
If `--install-android-build-template` hangs (it did on the Mac), install the template by hand:
in the editor use Project > Install Android Build Template, or unzip `android_source.zip` from the
Godot export templates folder (`~/Library/Application Support/Godot/export_templates/4.7.*/`) into
`godot/android/build/` and write the template version (e.g. `4.7.2.stable`) to `godot/android/.build_version`.

If the export complains about the preset, open the project in the editor once (Project > Export >
Android), check: Gradle build on, arm64-v8a, Camera + Access Fine/Coarse Location permissions,
debug keystore set in Editor Settings > Export > Android; then rerun the export command.

### Optional models (put in android/models/ before step 2)
- Lane model: `sdlane-int8.ncnn.param/.bin` + `sdlane.json` from the pod's deploy_lanes/.
- comma.ai openpilot: `python tools/openpilot/prepare_openpilot.py --out android/models` (needs
  `pip install onnx onnxruntime numpy`; downloads ~70 MB from openpilot's LFS store, checks SHA-256).
Without them the app runs without lanes / openpilot (DEBUG shows "not installed").

## 4. Install
```bash
adb install -r build/SDViz-debug.apk
adb install -r android/app/build/outputs/apk/debug/app-debug.apk
```
Or copy the APKs to the phone/tablet and open them (allow "install unknown apps").
First launch asks for Camera (needed for live) and Location (optional: GPS speed for self-learning).

## 5. Distance calibration (automatic; DEBUG > DISTANCE / CALIBRATION to inspect or override)
Nothing to do: every start it reads the lens focal length from the phone (Camera2 factory intrinsics,
else lens specs), levels with the IMU (gravity pitch + roll), and while driving it fits camera height
and tilt offset from the cars it sees (AutoCalib.kt: road-contact angle vs size distance across
hundreds of cars), saved to the app's `calibration.json` so the next start continues from there.
It settles within ~2 minutes of traffic (host test: `android/hosttest/autocalib/run.sh`).
The debug section shows the auto status (height ± and tilt ±, samples, refits).

Manual overrides (each locks that value until "Back to auto"):
- camera height entry and tilt slider;
- park check: stop straight behind a parked car, tape-measure lens to its rear bumper, enter it,
  press Calibrate (solves the tilt exactly; removes the average-car-height scale assumption);
- camera view with the assumed horizon (should sit where the lanes meet), and the per-object table
  of road vs size distance (s/r near 1.00 = consistent).
Lane vanishing point: `Perception.observeHorizon()` is ready for it; it starts feeding once the
lane model runs on the phone.
