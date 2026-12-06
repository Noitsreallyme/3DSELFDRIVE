package dev.sdviz.perception

import android.content.Context
import android.hardware.camera2.CaptureRequest
import android.util.Size
import android.view.Surface
import android.view.WindowManager
import androidx.annotation.OptIn
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.UseCase
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import java.io.File
import java.util.concurrent.Executors

/** One placed object in the ego frame (meters; x right, y up, z forward). */
data class Object3D(
    val id: Int, val cls: Int, val name: String,
    val x: Float, val y: Float, val z: Float,
    val length: Float, val width: Float, val height: Float,
    val score: Float,
    /** box in upright image pixels, for 2D overlays */
    val bx1: Float, val by1: Float, val bx2: Float, val by2: Float,
    /** raw (unsmoothed) lifted position, what prediction is scored against */
    val rx: Float = x, val rz: Float = z,
    /** motion prediction: velocity over ground (ego axes, m/s) and path (x,z pairs at MotionConst.HORIZONS, ego frame now) */
    val pred: Prediction? = null,
    /** distance diagnostics: ground-plane estimate and size-prior estimate (m, NaN = none) */
    val zPlane: Float = Float.NaN, val zSize: Float = Float.NaN,
    /** heading over the ground, ego frame: 0 = facing the way we face, + = turned right (rad); NaN = unknown.
     *  From the detector's yaw head: heading = observed yaw + ray angle to the object. */
    val heading: Float = Float.NaN,
)

data class SceneState(
    val timeMs: Long,
    val frameW: Int, val frameH: Int,
    val inferMs: Float, val gpu: Boolean, val fps: Float,
    val pitchDeg: Float, val rollDeg: Float,
    val objects: List<Object3D>,
    val yawRad: Double = 0.0,
    val speedMps: Float = -1f,
    /** live prediction score this session (m): mean error over 0.5..3 s, error at 3 s, scored samples */
    val predAde: Float = Float.NaN, val predFde: Float = Float.NaN, val predN: Int = 0,
    /** camera health (CameraHealth): 0 ok, 1 degraded, 2 offline; reason code; raw measures */
    val camState: Int = 0, val camReason: Int = 0, val luma: Float = 0f, val sharpness: Float = 0f,
    /** our own predicted path (EgoLearner): x,z ego frame at 0.5..3 s; null = unknown (no speed) */
    val egoPath: FloatArray? = null,
    /** self-learning progress: km learned, path error of the learned model and of physics alone (m) */
    val learnedKm: Float = 0f, val egoErr: Float = Float.NaN, val egoErrPhysics: Float = Float.NaN,
    val recording: Boolean = false,
    /** GPS fix for the drive log: lat, lon, bearing, accuracy */
    val fix: DoubleArray? = null,
    /** calibration diagnostics: horizon row (0..1 of frame height), total pitch (deg), fx (px at frame width),
     *  camera height (m), pitch offset (deg), focal source (0 guess, 1 lens specs, 2 factory intrinsics) */
    val horizonY: Float = Float.NaN, val pitchTotalDeg: Float = 0f, val focalPx: Float = 0f,
    val camHeight: Float = 0f, val pitchOffsetDeg: Float = 0f, val focalSource: Int = 0,
    /** lane model present on this phone, and what it currently sees (null = nothing / not run) */
    val lanesAvailable: Boolean = false, val lanes: LaneState? = null,
    /** openpilot model: 0 not installed, 1 running, 2 switched off, 3 error; ms per run; seconds since its last result */
    val opState: Int = 0, val opMs: Float = 0f, val opAge: Float = Float.NaN,
    /** its lead car (probability, ahead m, lateral m + = right) and planned path (x right, z fwd at 0.5..3 s) */
    val opLead: FloatArray? = null, val opPlan: FloatArray? = null,
) {
    /**
     * Flat packing for the Godot bridge (one PackedFloat32Array per frame), version 7:
     * header (100): [7, timeMs/1000, inferMs, gpu, fps, pitchDeg, rollDeg, n, speed, predAde, predFde, predN,
     *               camState, camReason, 6 x (egoX, egoZ) (NaN = unknown), learnedKm, egoErr, egoErrPhysics,
     *               recording, horizonY, pitchTotalDeg, focalPx, camHeight, pitchOffsetDeg, focalSource, frameW/frameH,
     *               lanesAvailable, 6 slots x (conf (0 = not seen), type, a, b, c, zNear, zFar), stopLineZ, crosswalkZ]
     *               lane slot: x(z) = a + b z + c z^2 in the ego frame (m); slots 0 left-left, 1 ego-left,
     *               2 ego-right, 3 right-right, 4 left edge, 5 right edge; NaN z = none,
     *               opState, opMs, leadProb, leadZ, leadX, 6 x (planX, planZ), opAge]
     * then n x 30: id, cls, x, y, z, length, width, height, score, vx, vz, 6 x (px, pz), zPlane, zSize,
     *              box x1, y1, x2, y2 (0..1), heading (rad, ego frame, NaN = unknown)
     * then n x 29: id, cls, x, y, z, length, width, height, score, vx, vz, 6 x (px, pz)  (NaN = no prediction),
     *              zPlane, zSize, box x1, y1, x2, y2 (0..1 of the frame)
     * Must match godot/scripts/perception_frame.gd.
     */
    fun pack(): FloatArray {
        val out = FloatArray(HEADER + objects.size * STRIDE)
        out[0] = 7f; out[1] = (timeMs % 10_000_000L) / 1000f; out[2] = inferMs; out[3] = if (gpu) 1f else 0f
        out[4] = fps; out[5] = pitchDeg; out[6] = rollDeg; out[7] = objects.size.toFloat()
        out[8] = speedMps; out[9] = predAde; out[10] = predFde; out[11] = predN.toFloat()
        out[12] = camState.toFloat(); out[13] = camReason.toFloat()
        for (k in 0 until 12) out[14 + k] = egoPath?.getOrNull(k) ?: Float.NaN
        out[26] = learnedKm; out[27] = egoErr; out[28] = egoErrPhysics; out[29] = if (recording) 1f else 0f
        out[30] = horizonY; out[31] = pitchTotalDeg; out[32] = focalPx; out[33] = camHeight; out[34] = pitchOffsetDeg
        out[35] = focalSource.toFloat(); out[36] = if (frameH > 0) frameW / frameH.toFloat() else 16f / 9f
        out[37] = if (lanesAvailable) 1f else 0f
        lanes?.lines?.forEach { l ->
            if (l.slot !in 0..5) return@forEach
            val b = 38 + 7 * l.slot
            out[b] = l.conf.coerceAtLeast(0.01f); out[b + 1] = l.type.toFloat()
            out[b + 2] = l.a; out[b + 3] = l.b; out[b + 4] = l.c; out[b + 5] = l.zNear; out[b + 6] = l.zFar
        }
        out[80] = lanes?.stopZ ?: Float.NaN; out[81] = lanes?.crossZ ?: Float.NaN
        out[82] = opState.toFloat(); out[83] = opMs
        for (k in 0 until 3) out[84 + k] = opLead?.getOrNull(k) ?: Float.NaN
        for (k in 0 until 12) out[87 + k] = opPlan?.getOrNull(k) ?: Float.NaN
        out[99] = opAge
        objects.forEachIndexed { i, o ->
            val b = HEADER + i * STRIDE
            out[b] = o.id.toFloat(); out[b + 1] = o.cls.toFloat()
            out[b + 2] = o.x; out[b + 3] = o.y; out[b + 4] = o.z
            out[b + 5] = o.length; out[b + 6] = o.width; out[b + 7] = o.height; out[b + 8] = o.score
            val p = o.pred
            out[b + 9] = p?.vx ?: Float.NaN; out[b + 10] = p?.vz ?: Float.NaN
            for (k in 0 until 12) out[b + 11 + k] = p?.path?.getOrNull(k) ?: Float.NaN
            out[b + 23] = o.zPlane; out[b + 24] = o.zSize
            val fw = if (frameW > 0) frameW.toFloat() else 1f; val fh = if (frameH > 0) frameH.toFloat() else 1f
            out[b + 25] = o.bx1 / fw; out[b + 26] = o.by1 / fh; out[b + 27] = o.bx2 / fw; out[b + 28] = o.by2 / fh
            out[b + 29] = o.heading
        }
        return out
    }

    companion object { const val HEADER = 100; const val STRIDE = 30 }
}

/**
 * The whole on-device pipeline: CameraX frames -> SDNet -> tracker -> 3D lift -> SceneState.
 * Runs on its own thread; `listener` is called once per processed frame.
 *
 * Weak-phone behavior (Galaxy A16 tier): 720p analysis, latest-frame-only
 * backpressure, and a CPU-vs-GPU auto-pick (on Mali GPUs Vulkan is sometimes
 * slower than the big CPU cores, so we measure instead of guessing).
 */
class Perception(
    private val ctx: Context,
    private val listener: (SceneState) -> Unit,
) {
    val detector = Detector(ctx.assets, useGpu = true)
    val names get() = detector.names
    @Volatile private var cal0: Calibration = Calibration.load(ctx)
    /** Setting it (manual tools) saves it and restarts self-calibration from those values. */
    var calibration: Calibration
        get() = cal0
        set(v) { cal0 = v; Calibration.save(ctx, v); auto.reset(v.camHeight, v.pitchOffsetDeg) }

    /** Self-calibration from app start: camera height + pitch offset from the cars we see. */
    private val auto = calibration.let { AutoCalib(it.camHeight, it.pitchOffsetDeg, it.autoEvidence) }
    private var autoSavedT = 0.0

    /** Self-calibration status for the debug menu (JSON). */
    fun autoStatus(): String = org.json.JSONObject().apply {
        val c = calibration
        put("autoHeight", c.autoHeight); put("autoPitch", c.autoPitch)
        put("height", auto.height.toDouble()); put("heightSigma", auto.heightSigma.toDouble())
        put("pitchOffsetDeg", auto.offsetDeg.toDouble())
        put("pitchSigmaDeg", Math.toDegrees(auto.offsetSigmaRad.toDouble()))
        put("samples", auto.samples); put("fits", auto.fits); put("evidence", auto.evidence.toDouble())
        put("residualPct", if (auto.lastResidualPct.isNaN()) -1.0 else auto.lastResidualPct.toDouble())
        put("focalSource", c.focalSource)
    }.toString()

    /** Turn self-calibration back on (after a manual setting). */
    fun setAuto(height: Boolean, pitch: Boolean) {
        calibration = calibration.copy(autoHeight = height, autoPitch = pitch)
    }

    /** Lane-model hook: horizon row (pixels in the analysis frame) from the lane vanishing point. */
    fun observeHorizon(yPx: Float, frameW: Int, frameH: Int) {
        val c = calibration.scaledTo(frameW, frameH)
        auto.observeHorizon(yPx, c.cy, c.fy, lastGravityPitch)
    }

    private val tracker = Tracker(group = { c -> if (names[c].startsWith("tl_")) -1 else c })
    private val lift = Lift(names)
    /** Our lane model (optional asset). Lines are drawn only while it sees them. */
    private val laneDet = try { LaneDetector(ctx.assets) } catch (e: Throwable) { null }
    private val laneTracker = LaneTracker()
    private var laneState: LaneState? = null
    private var laneTick = 0
    private var lastYaw = 0.0
    private var lastYawT = 0.0
    var lanesEnabled = true
    /** comma.ai openpilot driving model (optional asset), loaded in the background at start */
    @Volatile var openpilot: OpenpilotModel? = null; private set
    @Volatile private var opLoading = false
    private val horizon = Horizon(ctx) { displayRotation() }
    private val odometry = Odometry(ctx)
    private val health = CameraHealth(ctx)
    /** Predicting OTHER road users' motion is for a later version: off by default (no compute spent,
     *  nothing shown). Recordings still log raw positions + yaw + speed, so it can be trained later. */
    var predictOthers = false
    private val motion by lazy {
        MotionPredictor(try { MotionNet.parse(ctx.assets.open("motion.json").bufferedReader().readText()) } catch (_: Exception) { null })
    }
    private val exec = Executors.newSingleThreadExecutor()
    private val smooth = HashMap<Int, FloatArray>() // per-track 3D smoothing
    private var lastNs = 0L
    private var fps = 0f
    /** Learns how you drive (our own path), continuously; saved in app storage. */
    private val ego = EgoLearner(File(ctx.filesDir, "ego_learner.txt"))
    /** Drives are recorded automatically while moving (+ small snapshots, capped); see DriveRecorder. */
    val recorder = DriveRecorder(File(ctx.getExternalFilesDir(null), "drives").apply { mkdirs() })
    var autoRecord = true

    // CPU/GPU auto-pick state
    private var benchPhase = 0 // 0 = measuring first backend, 1 = measuring second, 2 = decided
    private var benchFrames = 0
    private var benchSum = 0f
    private var firstAvg = 0f

    @Volatile var cameraUp = false; private set

    private fun displayRotation(): Int =
        (ctx.getSystemService(Context.WINDOW_SERVICE) as WindowManager).defaultDisplay?.rotation ?: Surface.ROTATION_90

    /** Bind the camera to `owner`. Pass a Preview use case to also show the live feed (2D app). */
    @OptIn(ExperimentalCamera2Interop::class)
    fun start(owner: LifecycleOwner, preview: Preview? = null) {
        if (openpilot == null && !opLoading) {
            opLoading = true
            Thread({ openpilot = try { OpenpilotModel(ctx.assets) } catch (t: Throwable) { null } }, "op-load").start()
        }
        horizon.start()
        odometry.start()
        val future = ProcessCameraProvider.getInstance(ctx)
        future.addListener({
            val provider = future.get()
            val res = ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY)
                .setResolutionStrategy(ResolutionStrategy(Size(1280, 720), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER))
                .build()
            val b = ImageAnalysis.Builder()
                .setResolutionSelector(res)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            // Driving: focus locked at infinity (no hunting). Auto-exposure stays on (tunnels, sun).
            Camera2Interop.Extender(b)
                .setCaptureRequestOption(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
                .setCaptureRequestOption(CaptureRequest.LENS_FOCUS_DISTANCE, 0f)
            val analysis = b.build().also { it.setAnalyzer(exec, ::onFrame) }
            val uses = listOfNotNull<UseCase>(preview, analysis).toTypedArray()
            provider.unbindAll()
            provider.bindToLifecycle(owner, CameraSelector.DEFAULT_BACK_CAMERA, *uses)
            cameraUp = true
        }, ContextCompat.getMainExecutor(ctx))
    }

    fun stop() {
        openpilot?.close(); openpilot = null; opLoading = false
        horizon.stop()
        odometry.stop()
        stopRecording()
        exec.execute { ego.flush() }
    }

    @Volatile private var lastLead: Pair<Float, Calibration>? = null
    @Volatile private var lastGravityPitch = 0f

    /**
     * "Park X m behind a car" check: with a car straight ahead at a measured distance (camera to
     * its rear bumper), set the pitch offset so the ground-plane distance matches. Returns the new
     * offset in degrees, or NaN if no car is straight ahead right now.
     */
    fun calibrateDistance(distanceM: Float): Float {
        val (bottomY, cal) = lastLead ?: return Float.NaN
        val off = Calibration.pitchOffsetForDistance(cal, bottomY, lastGravityPitch, distanceM)
        if (off.isNaN() || kotlin.math.abs(off) > 15f) return Float.NaN
        calibration = calibration.copy(pitchOffsetDeg = off, autoPitch = false)
        return off
    }

    /** Manual recording (the REC button). Automatic recording runs anyway while driving. */
    fun startRecording(): File = recorder.start(isManual = true)

    fun stopRecording() = recorder.stop()

    private fun onFrame(image: ImageProxy) {
        try {
            val plane = image.planes[0]
            val rot = image.imageInfo.rotationDegrees
            health.measure(plane.buffer, image.width, image.height, plane.rowStride)
            val r = detector.detect(plane.buffer, image.width, image.height, plane.rowStride, rot)
            autoPickBackend(r.inferMs)
            val tracks = tracker.step(r.dets)
            val (fw, fh) = if (rot % 180 == 0) image.width to image.height else image.height to image.width
            val cal = calibration.scaledTo(fw, fh)
            val pitch = (if (horizon.valid) horizon.pitchRad else 0f) + Math.toRadians(cal.pitchOffsetDeg.toDouble()).toFloat()
            val roll = if (horizon.valid) horizon.rollRad else 0f

            val tSec = android.os.SystemClock.elapsedRealtimeNanos() * 1e-9
            val alive = HashSet<Int>()
            val placed = tracks.mapNotNull { t ->
                val p = lift.place(t, cal, pitch, roll) ?: return@mapNotNull null
                alive += t.id
                Pair(t, p)
            }
            smooth.keys.retainAll(alive)
            selfCalibrate(tSec, tracks, cal, fw, fh, roll)
            // lanes: every 2nd frame (the tracker holds them in between)
            val ld = laneDet
            if (lanesEnabled && ld != null && ld.available && (laneTick++ % 2 == 0)) {
                val raw = ld.run(plane.buffer, image.width, image.height, plane.rowStride, rot, fw, fh)
                if (raw != null) {
                    val vy = LaneDecode.vanishY(raw, fw, fh)
                    laneState = laneTracker.update(raw, { x, y ->
                        val r = lift.ray(x, y, cal, pitch, roll)
                        if (r[1] < -1e-3f) floatArrayOf(r[0] / -r[1] * cal.camHeight + cal.lateralOffset, r[2] / -r[1] * cal.camHeight)
                        else null
                    }, vy, fw / 2f)
                    // straight, steady driving: the lane vanishing point is the true horizon -> tilt
                    val yaw = if (horizon.hasGyro) horizon.yawRad else 0.0
                    val yawRate = if (tSec - lastYawT in 0.01..1.0) kotlin.math.abs((yaw - lastYaw) / (tSec - lastYawT)) else 1.0
                    lastYaw = yaw; lastYawT = tSec
                    if (!vy.isNaN() && odometry.speed > 5f && yawRate < 0.03 && horizon.valid && calibration.autoPitch)
                        auto.observeHorizon(vy, cal.cy, cal.fy, horizon.pitchRad)
                }
            }
            // our speed from parked things (fallback when there is no GPS), then predict everyone's motion
            odometry.observeStatic(tSec, placed.filter { (t, _) -> names[t.cls].let { n -> n.startsWith("tl_") || n == "stop_sign" || n == "cone" } }
                .map { (t, p) -> Pair(t.id, p[2]) })
            val speed = odometry.speed
            val yaw = if (horizon.hasGyro) horizon.yawRad else 0.0
            val egoOut = if (speed >= 0f) ego.step(tSec, yaw, speed, placed.map { (t, p) -> EgoLearner.Obs(t.id, names[t.cls], p[0], p[2]) })
                else null
            if (autoRecord) recorder.auto(tSec, speed)
            recorder.frame(tSec, System.currentTimeMillis(), plane.buffer, image.width, image.height, plane.rowStride, rot)
            val preds = if (predictOthers)
                motion.step(tSec, yaw, speed, placed.map { (t, p) -> MotionPredictor.Obs(t.id, names[t.cls], p[0], p[2]) })
            else emptyMap()
            val objs = placed.map { (t, p) ->
                val s = smooth.getOrPut(t.id) { p.copyOf() }
                // distance gets more smoothing than lateral position (it's the noisier axis)
                s[0] += 0.5f * (p[0] - s[0]); s[1] = p[1]; s[2] += 0.3f * (p[2] - s[2])
                val pr = lift.size(t)
                val a = t.alpha
                val hd = if (a.isNaN()) Float.NaN else (a + kotlin.math.atan2(s[0], s[2])).let { kotlin.math.atan2(kotlin.math.sin(it), kotlin.math.cos(it)) }
                Object3D(t.id, t.cls, names[t.cls], s[0], s[1], s[2], pr.length, pr.width, pr.height, t.score,
                    t.x1, t.y1, t.x2, t.y2, rx = p[0], rz = p[2], pred = preds[t.id], zPlane = p[3], zSize = p[4], heading = hd)
            }

            val now = System.nanoTime()
            if (lastNs != 0L) fps = 0.9f * fps + 0.1f * (1e9f / (now - lastNs))
            lastNs = now
            health.update(tSec, fps, tracks.map { it.score })
            // comma's model: start a run if it's idle (warps this frame now, runs on its own thread)
            val op = openpilot
            op?.maybeRun(tSec, plane.buffer, image.width, image.height, plane.rowStride, rot, cal, pitch, roll)
            val opOut = op?.latest?.takeIf { tSec - op.latestT < 0.6 }
            val lanesNow = fuseLanes(if (lanesEnabled) laneState else null, opOut, cal)
            val opState = when { op == null -> 0; op.error != null -> 3; !op.available -> 0; !op.enabled -> 2; else -> 1 }
            val state = SceneState(System.currentTimeMillis(), fw, fh, r.inferMs, r.gpu, fps,
                Math.toDegrees(pitch.toDouble()).toFloat(), Math.toDegrees(roll.toDouble()).toFloat(), objs,
                yaw, speed,
                if (predictOthers) motion.ade() else Float.NaN, if (predictOthers) motion.fde() else Float.NaN,
                if (predictOthers) motion.scored() else 0,
                health.state, health.reason, health.luma, health.sharpness,
                egoOut?.path, (ego.metersLearned / 1000).toFloat(), ego.errLearned.toFloat(), ego.errPhysics.toFloat(),
                recorder.recording, odometry.fix,
                (cal.cy - cal.fy * kotlin.math.tan(pitch)) / fh, Math.toDegrees(pitch.toDouble()).toFloat(), cal.fx,
                cal.camHeight, cal.pitchOffsetDeg, cal.focalSource,
                (laneDet?.available == true && lanesEnabled) || opOut != null, lanesNow,
                opState, op?.lastMs ?: 0f, if (op != null && op.latestT > 0) (tSec - op.latestT).toFloat() else Float.NaN,
                opOut?.let { floatArrayOf(it.leadProb, it.leadX, it.leadY + cal.lateralOffset) },
                opOut?.let { planPoints(it, cal.lateralOffset) })
            lastLead = objs.filter { names[it.cls] in setOf("car", "truck", "bus") && kotlin.math.abs(it.x) < 1.6f }
                .minByOrNull { it.z }?.let { Pair(it.by2, cal) }
            lastGravityPitch = if (horizon.valid) horizon.pitchRad else 0f
            if (recorder.recording) recorder.line(toJson(state))
            listener(state)
        } finally {
            image.close()
        }
    }

    /** Feed whole, confident cars to AutoCalib; apply + persist its answer for the parameters still on auto. */
    private fun selfCalibrate(tSec: Double, tracks: List<Track>, cal: Calibration, fw: Int, fh: Int, roll: Float) {
        if (!horizon.valid) return
        val c0 = calibration
        if (!c0.autoHeight && !c0.autoPitch) return
        val g = horizon.pitchRad
        for (t in tracks) {
            if (names[t.cls] != "car" || !t.confirmed) continue
            if (!AutoCalib.boxOk(t.x1, t.y1, t.x2, t.y2, t.score, fw, fh, roll)) continue
            val cxp = (t.x1 + t.x2) / 2
            val rc = lift.ray(cxp, (t.y1 + t.y2) / 2, cal, g, roll)
            // this car's own height when the detector predicts it (removes the fleet-average scale bias)
            val carH = if (t.dh.isNaN()) AutoCalib.CAR_H else AutoCalib.CAR_H * kotlin.math.exp(t.dh.coerceIn(-0.4f, 0.4f))
            val zs = cal.fy * carH / (t.y2 - t.y1) * rc[2]
            val rb = lift.ray(cxp, t.y2, cal, g, roll)
            auto.observeCar(tSec, t.id, kotlin.math.atan(-rb[1] / rb[2]), zs, rc[0] / rc[2] * zs)
        }
        if (!auto.maybeFit(tSec)) return
        // only the parameters still on auto change; save at most every 20 s (it's a small file)
        val c = c0.copy(
            camHeight = if (c0.autoHeight) auto.height else c0.camHeight,
            pitchOffsetDeg = if (c0.autoPitch) auto.offsetDeg else c0.pitchOffsetDeg,
            autoEvidence = auto.evidence)
        if (tSec - autoSavedT > 20.0) { autoSavedT = tSec; Calibration.save(ctx, c) }
        cal0 = c // not the setter: that would restart AutoCalib from its own answer
    }

    /**
     * Our lane model + comma's: comma's geometry where it sees a line (trained on far more driving),
     * our paint type (solid/dashed/double, white/yellow) on top; our lines where comma sees none.
     */
    private fun fuseLanes(ours: LaneState?, op: OpParse.Out?, cal: Calibration): LaneState? {
        if (op == null) return ours
        val opLines = OpParse.toLanes(op, cal.lateralOffset)
        val bySlot = HashMap<Int, LaneLine>()
        ours?.lines?.forEach { bySlot[it.slot] = it }
        for (l in opLines) {
            val o = bySlot[l.slot]
            val type = o?.type ?: if (l.slot >= 4) 0 else 6 // unknown paint: "other" (drawn plain)
            bySlot[l.slot] = LaneLine(l.slot, type, maxOf(l.conf, o?.conf ?: 0f), l.a, l.b, l.c, l.zNear, l.zFar)
        }
        return LaneState(bySlot.values.sortedBy { it.slot }, ours?.stopZ ?: Float.NaN, ours?.crossZ ?: Float.NaN,
            ours?.vanishY ?: Float.NaN)
    }

    /** comma's plan at 0.5..3 s as (x right, z forward) pairs */
    private fun planPoints(o: OpParse.Out, lateral: Float): FloatArray? {
        val px = o.planX ?: return null; val py = o.planY ?: return null
        val out = FloatArray(12)
        for (k in 0 until 6) {
            val t = 0.5f * (k + 1)
            var i = 1
            while (i < OpParse.IDX_N - 1 && OpParse.T_IDXS[i] < t) i++
            val f = ((t - OpParse.T_IDXS[i - 1]) / (OpParse.T_IDXS[i] - OpParse.T_IDXS[i - 1])).coerceIn(0f, 1f)
            out[2 * k] = py[i - 1] + f * (py[i] - py[i - 1]) + lateral
            out[2 * k + 1] = px[i - 1] + f * (px[i] - px[i - 1])
        }
        return out
    }

    private fun autoPickBackend(ms: Float) {
        if (benchPhase == 2) return
        if (++benchFrames <= 5) return // warm-up frames (shader compile, caches)
        benchSum += ms
        if (benchFrames < 25) return
        val avg = benchSum / 20f
        benchFrames = 0; benchSum = 0f
        if (benchPhase == 0) {
            firstAvg = avg
            detector.load(!detector.gpu)
            benchPhase = 1
        } else {
            if (firstAvg < avg) detector.load(!detector.gpu) // first one was faster: switch back
            benchPhase = 2
        }
    }

    /** One recorded frame. Replays in Godot, and is training/eval data for motion prediction
     *  (predict/eval_replay.py, predict/train_predictor.py): rx/rz raw positions, yaw, speed. */
    private fun toJson(s: SceneState): String = buildString {
        append("{\"t\":").append(s.timeMs).append(",\"ms\":").append(s.inferMs)
        append(",\"pitch\":").append(s.pitchDeg).append(",\"roll\":").append(s.rollDeg)
        append(",\"yaw\":").append(s.yawRad).append(",\"speed\":").append(s.speedMps)
        if (!s.predAde.isNaN()) append(",\"ade\":").append(s.predAde).append(",\"fde\":").append(s.predFde)
        append(",\"cam\":").append(s.camState).append(",\"cam_reason\":").append(s.camReason)
        append(",\"lum\":").append(s.luma).append(",\"sharp\":").append(s.sharpness)
        s.fix?.let { f ->
            append(",\"gps\":[").append(f[0]).append(',').append(f[1]).append(',')
            append(if (f[2].isNaN()) "null" else f[2].toString()).append(',').append(if (f[3].isNaN()) "null" else f[3].toString()).append(']')
        }
        s.egoPath?.let { p ->
            append(",\"ego\":[")
            for (k in 0 until p.size / 2) { if (k > 0) append(','); append('[').append(p[2 * k]).append(',').append(p[2 * k + 1]).append(']') }
            append(']')
        }
        append(",\"objs\":[")
        s.objects.forEachIndexed { i, o ->
            if (i > 0) append(',')
            append("{\"id\":").append(o.id).append(",\"cls\":\"").append(o.name).append("\",\"x\":").append(o.x)
            append(",\"y\":").append(o.y).append(",\"z\":").append(o.z).append(",\"score\":").append(o.score)
            append(",\"rx\":").append(o.rx).append(",\"rz\":").append(o.rz)
            append(",\"box\":[").append(o.bx1).append(',').append(o.by1).append(',').append(o.bx2).append(',').append(o.by2).append(']')
            o.pred?.let { p ->
                append(",\"vx\":").append(p.vx).append(",\"vz\":").append(p.vz).append(",\"pred\":[")
                for (k in 0 until p.path.size / 2) {
                    if (k > 0) append(',')
                    append('[').append(p.path[2 * k]).append(',').append(p.path[2 * k + 1]).append(']')
                }
                append(']')
            }
            append('}')
        }
        append("]}")
    }
}
