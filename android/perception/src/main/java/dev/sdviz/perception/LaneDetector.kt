package dev.sdviz.perception

import android.content.res.AssetManager
import org.json.JSONObject
import java.nio.ByteBuffer

/**
 * Our lane model (SDLane, C++ cpp/sdlane.cpp) on the phone. Optional: if sdlane.json is not in the
 * assets, [available] is false and no lanes are drawn (never a made-up layout).
 * Model files from export/export_lanes.py (+ quantize.sh): sdlane-int8.ncnn.* or sdlane.ncnn.*.
 */
class LaneDetector(private val assets: AssetManager, useGpu: Boolean = true, threads: Int = 0) {
    val meta: LaneMeta?
    var inferMs = 0f; private set

    init {
        meta = try {
            val j = JSONObject(assets.open("sdlane.json").bufferedReader().readText())
            val m = LaneMeta(j.getInt("w"), j.getInt("h"), j.getInt("rows"), j.getInt("cells"),
                j.getDouble("row_top").toFloat(), j.getJSONArray("slots").length(),
                j.getJSONArray("types").length() - 1, j.optJSONArray("cross")?.length() ?: 2)
            val base = if (assets.list("")?.contains("sdlane-int8.ncnn.param") == true) "sdlane-int8.ncnn" else "sdlane.ncnn"
            if (nativeLoad(assets, "$base.param", "$base.bin", m.w, m.h, useGpu, threads)) m else null
        } catch (e: Exception) {
            null
        }
    }

    val available get() = meta != null

    /** Raw lanes in upright-frame pixels (fw x fh), or null if the model is missing / failed. */
    fun run(rgba: ByteBuffer, w: Int, h: Int, rowStride: Int, rotation: Int, fw: Int, fh: Int): RawLanes? {
        val m = meta ?: return null
        val out = nativeRun(rgba, w, h, rowStride, rotation)
        if (out.size < 1 + m.total) return null
        inferMs = out[0]
        return LaneDecode.decode(out, 1, m, fw, fh)
    }

    private external fun nativeLoad(assets: AssetManager, param: String, bin: String, w: Int, h: Int, gpu: Boolean, threads: Int): Boolean
    private external fun nativeRun(rgba: ByteBuffer, w: Int, h: Int, rowStride: Int, rotation: Int): FloatArray

    companion object {
        init { System.loadLibrary("sdviz") }
    }
}
