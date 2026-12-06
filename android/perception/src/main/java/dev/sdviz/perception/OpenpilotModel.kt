package dev.sdviz.perception

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.res.AssetManager
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * comma.ai's openpilot driving model (MIT), wrapped in our pipeline: lane lines, road edges, lead car and
 * the planned path, fused with our own lane model. Optional asset: op_driving.onnx + op_driving.json from
 * tools/openpilot/prepare_openpilot.py. Runs on its own thread with ONNX Runtime, as often as the phone
 * manages (it is heavy: ~7-12 Hz expected on a Galaxy A16), and never blocks our detector.
 *
 * Its two camera inputs (road + wide) both come from the phone's one camera, warped into comma's model
 * frame with our calibration (intrinsics, IMU pitch/roll): the "road" image at comma's 910 px focal length
 * and the "wide" one at 455 px. Recurrent state (inputs X with outputs next_X) is carried between runs.
 * The model was trained at 20 Hz; at a lower rate its motion/plan outputs are less sure, lanes are fine.
 */
class OpenpilotModel(assets: AssetManager) {
    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null
    private var inputs: List<Spec> = emptyList()
    private val slices = HashMap<String, IntArray>()
    private val state = HashMap<String, FloatArray>()
    private var newImgName = "new_img"
    private var mfW = 512; private var mfH = 256
    private var medFl = 910f; private var medCy = 47.6f; private var sbigFl = 455f; private var sbigCy = 151.8f
    private val exec = Executors.newSingleThreadExecutor()
    private val busy = AtomicBoolean(false)
    private val img = ByteBuffer.allocateDirect(2 * 6 * 128 * 256).order(ByteOrder.nativeOrder())
    private val imgRun = ByteBuffer.allocateDirect(2 * 6 * 128 * 256).order(ByteOrder.nativeOrder())

    private class Spec(val name: String, val shape: LongArray, val dtype: String) {
        val count get() = shape.fold(1L) { a, b -> a * b }.toInt()
    }

    var available = false; private set
    var error: String? = null; private set
    @Volatile var enabled = true
    @Volatile var lastMs = 0f; private set
    @Volatile var latest: OpParse.Out? = null; private set
    @Volatile var latestT = 0.0; private set
    /** minimum seconds between runs (the DEBUG menu can slow it down) */
    @Volatile var minInterval = 0.1
    private var lastStartT = -1.0

    init {
        try {
            val j = JSONObject(assets.open("op_driving.json").bufferedReader().readText())
            val ins = j.getJSONArray("inputs")
            inputs = List(ins.length()) {
                val o = ins.getJSONObject(it); val sh = o.getJSONArray("shape")
                Spec(o.getString("name"), LongArray(sh.length()) { k -> sh.getLong(k) }, o.getString("dtype"))
            }
            inputs.firstOrNull { it.dtype == "uint8" }?.let { newImgName = it.name }
            val sl = j.getJSONObject("slices")
            for (k in sl.keys()) { val a = sl.getJSONArray(k); slices[k] = intArrayOf(a.getInt(0), a.getInt(1), a.getInt(2)) }
            j.optJSONObject("model_frame")?.let { f ->
                mfW = f.optInt("w", 512); mfH = f.optInt("h", 256)
                medFl = f.optDouble("med_fl", 910.0).toFloat(); medCy = f.optDouble("med_cy", 47.6).toFloat()
                sbigFl = f.optDouble("sbig_fl", 455.0).toFloat(); sbigCy = f.optDouble("sbig_cy", 151.8).toFloat()
            }
            val outs = j.getJSONArray("outputs")
            val outNames = List(outs.length()) { outs.getJSONObject(it).getString("name") }.toSet()
            for (s in inputs) if ("next_${s.name}" in outNames) state[s.name] = FloatArray(s.count)
            val bytes = assets.open("op_driving.onnx").use { it.readBytes() }
            val e = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(2) // leave the big cores' rest for our detector
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                try { addXnnpack(mapOf("intra_op_num_threads" to "2")) } catch (_: Throwable) {}
            }
            session = e.createSession(bytes, opts)
            env = e
            available = true
        } catch (_: java.io.FileNotFoundException) {
            available = false // not installed: nothing runs, nothing drawn
        } catch (t: Throwable) {
            available = false; error = t.toString()
        }
    }

    /**
     * Called on the camera thread for every frame. If the model is idle and due, warp this frame into
     * comma's two model images now (a few ms, before the camera buffer is recycled) and run the network
     * on our worker thread.
     */
    fun maybeRun(tSec: Double, rgba: ByteBuffer, w: Int, h: Int, rowStride: Int, rotation: Int, cal: Calibration, pitch: Float, roll: Float) {
        if (!available || !enabled || busy.get() || tSec - lastStartT < minInterval) return
        busy.set(true)
        lastStartT = tSec
        val med = OpParse.warpMatrix(cal.fx, cal.fy, cal.cx, cal.cy, pitch, roll, medFl, mfW / 2f, medCy)
        val wide = OpParse.warpMatrix(cal.fx, cal.fy, cal.cx, cal.cy, pitch, roll, sbigFl, mfW / 2f, sbigCy)
        nativeWarp(rgba, w, h, rowStride, rotation, med, img, 0)
        nativeWarp(rgba, w, h, rowStride, rotation, wide, img, 6 * 128 * 256)
        imgRun.clear(); img.clear(); imgRun.put(img); imgRun.flip()
        exec.execute {
            try { runOnce(tSec) } catch (t: Throwable) { error = t.toString() } finally { busy.set(false) }
        }
    }

    private fun runOnce(tSec: Double) {
        val s = session ?: return
        val e = env ?: return
        val t0 = System.nanoTime()
        val feeds = LinkedHashMap<String, OnnxTensor>()
        try {
            for (sp in inputs) {
                feeds[sp.name] = when {
                    sp.name == newImgName -> {
                        imgRun.rewind()
                        OnnxTensor.createTensor(e, imgRun, sp.shape, ai.onnxruntime.OnnxJavaType.UINT8)
                    }
                    state.containsKey(sp.name) -> OnnxTensor.createTensor(e, FloatBuffer.wrap(state[sp.name]!!), sp.shape)
                    else -> OnnxTensor.createTensor(e, FloatBuffer.wrap(constInput(sp)), sp.shape)
                }
            }
            s.run(feeds).use { res ->
                var flat: FloatArray? = null
                for ((name, v) in res) {
                    val t = v as? OnnxTensor ?: continue
                    val fb = t.floatBuffer ?: continue
                    val arr = FloatArray(fb.remaining()).also { fb.get(it) }
                    if (name.startsWith("next_")) state[name.removePrefix("next_")]?.let { st -> if (st.size == arr.size) arr.copyInto(st) }
                    else if (name == "outputs" || flat == null) flat = arr
                }
                flat?.let { latest = OpParse.parse(it, slices); latestT = tSec }
            }
        } finally {
            feeds.values.forEach { it.close() }
        }
        lastMs = (System.nanoTime() - t0) / 1e6f
    }

    /** desire = none, US right-hand traffic, typical actuator delays */
    private fun constInput(sp: Spec): FloatArray {
        val a = FloatArray(sp.count)
        when (sp.name) {
            "traffic_convention" -> if (a.isNotEmpty()) a[0] = 1f
            "action_t" -> a.fill(0.5f)
        }
        return a
    }

    fun close() {
        exec.shutdown()
        session?.close()
    }

    private external fun nativeWarp(rgba: ByteBuffer, w: Int, h: Int, rowStride: Int, rotation: Int, m: FloatArray, out: ByteBuffer, outOffset: Int)

    companion object {
        init { System.loadLibrary("sdviz") }
    }
}
