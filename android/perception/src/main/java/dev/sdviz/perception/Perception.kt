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
import java.io.FileWriter
import java.util.concurrent.Executors

/** One placed object in the ego frame (meters; x right, y up, z forward). */
data class Object3D(
    val id: Int, val cls: Int, val name: String,
    val x: Float, val y: Float, val z: Float,
    val length: Float, val width: Float, val height: Float,
    val score: Float,
    /** box in upright image pixels, for 2D overlays */
    val bx1: Float, val by1: Float, val bx2: Float, val by2: Float,
)

data class SceneState(
    val timeMs: Long,
    val frameW: Int, val frameH: Int,
    val inferMs: Float, val gpu: Boolean, val fps: Float,
    val pitchDeg: Float, val rollDeg: Float,
    val objects: List<Object3D>,
) {
    /**
     * Flat packing for the Godot bridge (one PackedFloat32Array per frame):
     * [version=1, timeMs/1000, inferMs, gpu, fps, pitchDeg, rollDeg, n, then n x 9:
     *  id, cls, x, y, z, length, width, height, score]
     * Must match godot/scripts/scene_state.gd.
     */
    fun pack(): FloatArray {
        val out = FloatArray(8 + objects.size * STRIDE)
        out[0] = 1f; out[1] = (timeMs % 10_000_000L) / 1000f; out[2] = inferMs; out[3] = if (gpu) 1f else 0f
        out[4] = fps; out[5] = pitchDeg; out[6] = rollDeg; out[7] = objects.size.toFloat()
        objects.forEachIndexed { i, o ->
            val b = 8 + i * STRIDE
            out[b] = o.id.toFloat(); out[b + 1] = o.cls.toFloat()
            out[b + 2] = o.x; out[b + 3] = o.y; out[b + 4] = o.z
            out[b + 5] = o.length; out[b + 6] = o.width; out[b + 7] = o.height; out[b + 8] = o.score
        }
        return out
    }

    companion object { const val STRIDE = 9 }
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
    var calibration: Calibration = Calibration.load(ctx)
        set(v) { field = v; Calibration.save(ctx, v) }

    private val tracker = Tracker(group = { c -> if (names[c].startsWith("tl_")) -1 else c })
    private val lift = Lift(names)
    private val horizon = Horizon(ctx) { displayRotation() }
    private val exec = Executors.newSingleThreadExecutor()
    private val smooth = HashMap<Int, FloatArray>() // per-track 3D smoothing
    private var lastNs = 0L
    private var fps = 0f
    private var recorder: FileWriter? = null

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
        horizon.start()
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
        horizon.stop()
        stopRecording()
    }

    /** Log every SceneState as JSON lines (replay in Godot on a computer; future training metadata). */
    fun startRecording(): File {
        val dir = File(ctx.getExternalFilesDir(null), "drives").apply { mkdirs() }
        val f = File(dir, "drive_${System.currentTimeMillis()}.jsonl")
        recorder = FileWriter(f)
        return f
    }

    fun stopRecording() { recorder?.close(); recorder = null }

    private fun onFrame(image: ImageProxy) {
        try {
            val plane = image.planes[0]
            val rot = image.imageInfo.rotationDegrees
            val r = detector.detect(plane.buffer, image.width, image.height, plane.rowStride, rot)
            autoPickBackend(r.inferMs)
            val tracks = tracker.step(r.dets)
            val (fw, fh) = if (rot % 180 == 0) image.width to image.height else image.height to image.width
            val cal = calibration.scaledTo(fw, fh)
            val pitch = (if (horizon.valid) horizon.pitchRad else 0f) + Math.toRadians(cal.pitchOffsetDeg.toDouble()).toFloat()
            val roll = if (horizon.valid) horizon.rollRad else 0f

            val alive = HashSet<Int>()
            val objs = tracks.mapNotNull { t ->
                val p = lift.place(t, cal, pitch, roll) ?: return@mapNotNull null
                alive += t.id
                val s = smooth.getOrPut(t.id) { p.copyOf() }
                // distance gets more smoothing than lateral position (it's the noisier axis)
                s[0] += 0.5f * (p[0] - s[0]); s[1] = p[1]; s[2] += 0.3f * (p[2] - s[2])
                val pr = lift.prior(t.cls)
                Object3D(t.id, t.cls, names[t.cls], s[0], s[1], s[2], pr.length, pr.width, pr.height, t.score,
                    t.x1, t.y1, t.x2, t.y2)
            }
            smooth.keys.retainAll(alive)

            val now = System.nanoTime()
            if (lastNs != 0L) fps = 0.9f * fps + 0.1f * (1e9f / (now - lastNs))
            lastNs = now
            val state = SceneState(System.currentTimeMillis(), fw, fh, r.inferMs, r.gpu, fps,
                Math.toDegrees(pitch.toDouble()).toFloat(), Math.toDegrees(roll.toDouble()).toFloat(), objs)
            recorder?.let { w -> w.write(toJson(state)); w.write("\n") }
            listener(state)
        } finally {
            image.close()
        }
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

    private fun toJson(s: SceneState): String = buildString {
        append("{\"t\":").append(s.timeMs).append(",\"ms\":").append(s.inferMs)
        append(",\"pitch\":").append(s.pitchDeg).append(",\"roll\":").append(s.rollDeg).append(",\"objs\":[")
        s.objects.forEachIndexed { i, o ->
            if (i > 0) append(',')
            append("{\"id\":").append(o.id).append(",\"cls\":\"").append(o.name).append("\",\"x\":").append(o.x)
            append(",\"y\":").append(o.y).append(",\"z\":").append(o.z).append(",\"score\":").append(o.score)
            append(",\"box\":[").append(o.bx1).append(',').append(o.by1).append(',').append(o.bx2).append(',').append(o.by2).append("]}")
        }
        append("]}")
    }
}
