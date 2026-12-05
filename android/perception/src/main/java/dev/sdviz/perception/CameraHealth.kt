package dev.sdviz.perception

import android.content.Context
import android.os.Build
import android.os.PowerManager
import java.nio.ByteBuffer
import kotlin.math.abs

/**
 * Is the camera giving us something we can trust? Drives the "CAMERA SYSTEM DEGRADED — DRIVE
 * WITH CAUTION" card in the 3D view. "No frames at all" (offline) is detected by the viewer,
 * since a stalled camera can't report itself.
 *
 * Per frame, from a sparse 48x27 sample of the RGBA image (cheap): mean brightness and mean
 * local gradient (sharpness). Plus frame rate, detector confidence and the phone's thermal state.
 * A problem must last ENTER_S to show and be gone for CLEAR_S to clear, so it doesn't flicker.
 *
 * Reason codes (also in godot/scripts/camera_alert.gd):
 *   1 low light, 2 view blurred or blocked, 3 frame rate low, 4 overheating, 5 low confidence,
 *   6 no camera frames (offline), 7 camera error (offline)
 */
class CameraHealth(ctx: Context) {
    companion object {
        const val OK = 0; const val DEGRADED = 1; const val OFFLINE = 2
        const val ENTER_S = 2.0; const val CLEAR_S = 3.0
        const val DARK = 28f        // mean luma (0..255): night with headlights is ~30-60
        const val BLOCKED = 8f      // lens covered
        const val BLUR = 1.0f       // mean |gradient| between neighboring pixels
    }

    private val pm = ctx.getSystemService(Context.POWER_SERVICE) as PowerManager
    var state = OK; private set
    var reason = 0; private set
    var luma = 0f; private set
    var sharpness = 0f; private set
    private var candStart = -1.0
    private var cand = 0
    private var lastBad = -1.0
    private val conf = ArrayDeque<Pair<Double, Float>>() // (t, mean track score) when there are tracks

    /** Sample brightness / sharpness from an RGBA_8888 plane. */
    fun measure(buf: ByteBuffer, w: Int, h: Int, rowStride: Int) {
        var sumL = 0f; var sumG = 0f; var n = 0
        for (gy in 0 until 27) {
            val y = (h - 2) * (gy + 0.5f) / 27f
            for (gx in 0 until 48) {
                val x = (w - 2) * (gx + 0.5f) / 48f
                val i = y.toInt() * rowStride + x.toInt() * 4
                val l = lum(buf, i)
                sumL += l
                sumG += abs(lum(buf, i + 4) - l) + abs(lum(buf, i + rowStride) - l)
                n++
            }
        }
        luma = sumL / n
        sharpness = sumG / (2 * n)
    }

    private fun lum(b: ByteBuffer, i: Int): Float =
        0.299f * (b.get(i).toInt() and 0xFF) + 0.587f * (b.get(i + 1).toInt() and 0xFF) + 0.114f * (b.get(i + 2).toInt() and 0xFF)

    /** t seconds; fps measured; scores of the confirmed tracks this frame. */
    fun update(t: Double, fps: Float, scores: List<Float>) {
        if (scores.isNotEmpty()) conf.addLast(Pair(t, scores.average().toFloat()))
        while (conf.isNotEmpty() && t - conf.first().first > 5.0) conf.removeFirst()
        val thermal = if (Build.VERSION.SDK_INT >= 29) pm.currentThermalStatus else 0
        val c = when {
            luma < BLOCKED -> 2
            luma < DARK -> 1
            sharpness < BLUR -> 2
            Build.VERSION.SDK_INT >= 29 && thermal >= PowerManager.THERMAL_STATUS_SEVERE -> 4
            fps in 0.1f..5f -> 3
            conf.size >= 20 && conf.map { it.second }.average() < 0.35 -> 5
            else -> 0
        }
        if (c != cand) { cand = c; candStart = t }
        if (c != 0 && t - candStart >= ENTER_S) {
            state = DEGRADED; reason = c; lastBad = t
        } else if (c != 0 && state == DEGRADED) {
            lastBad = t            // still bad (reason changing): keep showing the current one
        } else if (state != OK && t - lastBad > CLEAR_S) {
            state = OK; reason = 0
        }
    }
}
