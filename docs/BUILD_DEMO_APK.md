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

## 4. Install
```bash
adb install -r build/SDViz-debug.apk
adb install -r android/app/build/outputs/apk/debug/app-debug.apk
```
Or copy the APKs to the phone/tablet and open them (allow "install unknown apps").
First launch asks for Camera (needed for live) and Location (optional: GPS speed for self-learning).

## 5. Calibrate distance (DEBUG > DISTANCE / CALIBRATION, live camera only)
1. Check the focal line. "factory intrinsics" or "lens specs" is good; "GUESS" means the phone gave
   no lens data and every distance will be off by the same factor.
2. Set the camera height (lens above the road; sedan windshield ~1.2-1.3 m, SUV ~1.5-1.7 m) and Apply.
3. Park check: stop straight behind a parked car on a flat road, tape-measure lens to its rear
   bumper, enter the distance, press Calibrate. This solves and saves the pitch offset.
4. Drive and watch the dashed horizon in the camera view (it should sit where the lanes meet) and
   the per-object table: "road" and "size" should agree (s/r near 1.00). The hint under the table
   says whether a mismatch looks like a height error (constant) or a pitch error (grows with distance).
Settings persist in the app's `calibration.json`.
