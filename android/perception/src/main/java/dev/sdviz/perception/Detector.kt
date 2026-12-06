package dev.sdviz.perception

import android.content.res.AssetManager
import org.json.JSONObject
import java.nio.ByteBuffer

/** One raw detection in upright camera-frame pixels. */
data class Det(val x1: Float, val y1: Float, val x2: Float, val y2: Float, val score: Float, val cls: Int,
               /** observed yaw (rad) and log(size / class prior) L, W, H from the 3D heads; NaN if the model has none */
               val alpha: Float = Float.NaN, val dl: Float = Float.NaN, val dw: Float = Float.NaN, val dh: Float = Float.NaN)

class DetectResult(val dets: List<Det>, val inferMs: Float, val gpu: Boolean)

/**
 * Thin Kotlin wrapper over our C++ SDNet runtime (cpp/sdnet.cpp).
 * Model files + sdnet.json come from export/export.py and export/quantize.sh.
 */
class Detector(private val assets: AssetManager, useGpu: Boolean = true, private val threads: Int = 0) {
    val names: List<String>
    val imgsz: Int
    private val stride: Int
    private val modelBase: String
    var gpu = false
        private set

    init {
        val meta = JSONObject(assets.open("sdnet.json").bufferedReader().readText())
        val arr = meta.getJSONArray("names")
        names = List(arr.length()) { arr.getString(it) }
        imgsz = meta.getInt("imgsz")
        stride = meta.getInt("stride")
        modelBase = if (assetExists(assets, "sdnet-int8.ncnn.param")) "sdnet-int8.ncnn" else "sdnet.ncnn"
        load(useGpu)
    }

    /** (Re)load on GPU (Vulkan) or CPU. Returns whether the GPU is actually in use. */
    @Synchronized
    fun load(useGpu: Boolean): Boolean {
        check(nativeLoad(assets, "$modelBase.param", "$modelBase.bin", imgsz, stride, names.size, useGpu, threads)) {
            "failed to load $modelBase from assets"
        }
        gpu = useGpu
        return useGpu
    }

    /** rgba must be a direct buffer (CameraX RGBA_8888 plane). */
    @Synchronized
    fun detect(rgba: ByteBuffer, w: Int, h: Int, rowStride: Int, rotation: Int, conf: Float = 0.3f, topK: Int = 100): DetectResult {
        val f = nativeDetect(rgba, w, h, rowStride, rotation, conf, topK)
        if (f.size < 3) return DetectResult(emptyList(), 0f, false)
        val n = f[2].toInt()
        val dets = List(n) { i ->
            val o = 3 + 10 * i
            Det(f[o], f[o + 1], f[o + 2], f[o + 3], f[o + 4], f[o + 5].toInt(), f[o + 6], f[o + 7], f[o + 8], f[o + 9])
        }
        return DetectResult(dets, f[0], f[1] > 0.5f)
    }

    private fun assetExists(a: AssetManager, name: String) = a.list("")?.contains(name) == true

    private external fun nativeLoad(
        assets: AssetManager, param: String, bin: String, imgsz: Int, stride: Int, nc: Int, gpu: Boolean, threads: Int,
    ): Boolean

    private external fun nativeDetect(
        rgba: ByteBuffer, w: Int, h: Int, rowStride: Int, rotation: Int, conf: Float, topK: Int,
    ): FloatArray

    companion object {
        init { System.loadLibrary("sdviz") }
    }
}
