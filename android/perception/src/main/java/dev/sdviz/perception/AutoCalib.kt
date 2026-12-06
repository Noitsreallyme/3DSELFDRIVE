package dev.sdviz.perception

import kotlin.math.abs
import kotlin.math.atan
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Self-calibration of the camera mount while driving: camera height above the road and the pitch
 * offset between the IMU's gravity pitch and the lens axis. No user steps; runs from app start.
 *
 * Every car we see gives two independent views of the same thing:
 *   - beta: how far below level its contact point (box bottom) is, from the IMU-levelled ray
 *   - zs:   its distance from its apparent size (fy * carHeight / boxHeightPx)
 * On a flat road  tan(beta + offset) = height / zs  for every car. Cars at many distances pin down
 * both unknowns: near cars mostly fix the height, far cars mostly fix the offset. One car is noisy
 * (cars differ in height, boxes jitter), so we fit hundreds of samples with robust weights, keep a
 * prior around the last saved answer (so it starts where it left off and changes smoothly), and
 * tighten that prior as evidence accumulates (persisted as `evidence`).
 *
 * A horizon observation (vanishing point of the lane lines, once the lane model runs on the phone)
 * fixes the offset directly; feed it with [observeHorizon].
 *
 * Absolute scale comes from the average car height (CAR_H): if the local fleet is taller on
 * average, height and all distances scale together. The "park X m behind a car" check in the debug
 * menu removes that last bit, and any manual setting locks that parameter (see Calibration.autoHeight
 * / autoPitch).
 *
 * Pure Kotlin (no Android), so it runs in host tests (android/hosttest/autocalib).
 */
class AutoCalib(
    height0: Float,
    pitchOffsetDeg0: Float,
    /** samples of evidence behind the starting values (persisted between runs) */
    var evidence: Float = 0f,
) {
    var height = height0; private set
    var offsetRad = Math.toRadians(pitchOffsetDeg0.toDouble()).toFloat(); private set
    /** 1-sigma uncertainty of the current answer */
    var heightSigma = 0f; private set
    var offsetSigmaRad = 0f; private set
    var samples = 0; private set        // accepted this session
    var fits = 0; private set
    /** mean |size vs road| disagreement of the samples after the fit (%) */
    var lastResidualPct = Float.NaN; private set

    private class S(val beta: Float, val x: Float) // x = 1 / zs
    private val buf = ArrayDeque<S>()
    private val hor = ArrayDeque<Float>()  // horizon-derived offset observations (rad)
    private val lastSampleT = HashMap<Int, Double>()
    private var newSince = 0
    private var lastFitT = -1e9

    /**
     * One detected car: beta = angle of its box-bottom ray below level (IMU-levelled, offset 0, rad),
     * zs = its size-prior forward distance (m, using CAR_H), lateral (m). Box sanity is checked by the
     * caller with [boxOk]. Returns true if it was used.
     */
    fun observeCar(tSec: Double, trackId: Int, beta: Float, zs: Float, lateral: Float): Boolean {
        if (zs < 4f || zs > 45f || abs(lateral) > 10f || beta.isNaN()) return false
        val last = lastSampleT[trackId]
        if (last != null && tSec - last < 0.5) return false // decorrelate: one sample per car per 0.5 s
        // implausible (hill crest, car on a ramp): more than ~8 deg away from the current model
        if (abs(beta - (atan(height / zs) - offsetRad)) > 0.14f) return false
        lastSampleT[trackId] = tSec
        if (lastSampleT.size > 200) lastSampleT.entries.removeIf { tSec - it.value > 5.0 }
        buf.addLast(S(beta, 1f / zs))
        if (buf.size > MAX_SAMPLES) buf.removeFirst()
        samples++; newSince++
        return true
    }

    /** Horizon row (pixels; cy, fy of the same frame) from the lane vanishing point, with the IMU pitch then. */
    fun observeHorizon(yPx: Float, cy: Float, fy: Float, gravityPitch: Float) {
        // horizon at y = cy - fy * tan(pitch)  ->  pitch = atan((cy - y) / fy)
        val off = atan((cy - yPx) / fy) - gravityPitch
        if (abs(off) > 0.25f) return
        hor.addLast(off)
        if (hor.size > 300) hor.removeFirst()
        newSince++
    }

    /**
     * Refit when there is enough new data. Returns true if height/offset changed.
     * Robust (Huber) Gauss-Newton on r = beta - atan(h x) + offset, weighted by the expected
     * noise of each sample, plus priors around the previous answer.
     */
    fun maybeFit(tSec: Double): Boolean {
        if (newSince < FIT_EVERY || tSec - lastFitT < 3.0 || buf.size + hor.size < MIN_SAMPLES) return false
        lastFitT = tSec
        val added = newSince
        newSince = 0
        val h0 = height; val o0 = offsetRad
        // prior strength: loose at first, tighter with evidence, never fully frozen (remounts)
        val sH = max(0.06f, 0.30f / sqrt(1f + evidence / 400f))
        val sO = max(0.006f, 0.07f / sqrt(1f + evidence / 400f))
        // Unknowns: u = ln(height), o = offset. The noisy quantity is the size distance (cars differ
        // in height), so residuals live there:  r = ln(x) - ln(tan(beta + o)) + u, with x = 1 / zs.
        // (Putting the noise on the angle side instead biases the height low: errors in variables.)
        val u0 = kotlin.math.ln(h0)
        var u = u0; var o = o0
        var resid = 0f
        for (iter in 0 until 6) {
            val sU = sH / kotlin.math.exp(u)
            var a11 = 1f / (sU * sU); var a12 = 0f; var a22 = 1f / (sO * sO)
            var b1 = (u0 - u) / (sU * sU); var b2 = (o0 - o) / (sO * sO)
            var sumAbs = 0f; var n = 0
            for (s in buf) {
                val ang = s.beta + o
                if (ang < 0.004f || ang > 1.2f) continue // at/above the horizon for this offset
                val sc = kotlin.math.sin(ang) * kotlin.math.cos(ang)
                val r = kotlin.math.ln(s.x) - kotlin.math.ln(kotlin.math.tan(ang)) + u
                // car-height spread (~10 %) plus box-bottom jitter, which matters far away
                val sig2 = 0.10f * 0.10f + (PX_NOISE / sc).let { it * it }
                val z = abs(r) / sqrt(sig2)
                val w = (if (z <= 1.5f) 1f else 1.5f / z) / sig2 // Huber
                val ju = 1f; val jo = -1f / sc
                a11 += w * ju * ju; a12 += w * ju * jo; a22 += w * jo * jo
                b1 -= w * ju * r; b2 -= w * jo * r
                sumAbs += abs(r); n++
            }
            for (ho in hor) { // r = (o - ho), sigma 0.5 deg
                val w = 1f / (0.0087f * 0.0087f)
                a22 += w; b2 -= w * (o - ho)
            }
            val det = a11 * a22 - a12 * a12
            if (det <= 0f) return false
            val du = (a22 * b1 - a12 * b2) / det
            val dO = (a11 * b2 - a12 * b1) / det
            u = (u + du).coerceIn(kotlin.math.ln(0.6f), kotlin.math.ln(2.6f))
            o = (o + dO).coerceIn(-0.26f, 0.26f)
            heightSigma = sqrt(a22 / det) * kotlin.math.exp(u); offsetSigmaRad = sqrt(a11 / det)
            resid = if (n == 0) 0f else sumAbs / n
            if (abs(du) < 1e-4f && abs(dO) < 1e-5f) break
        }
        val h = kotlin.math.exp(u)
        lastResidualPct = resid * 100f
        // move smoothly: at most 5 cm and 0.5 deg per refit
        height = h0 + (h - h0).coerceIn(-0.05f, 0.05f)
        offsetRad = o0 + (o - o0).coerceIn(-0.0087f, 0.0087f)
        evidence = min(MAX_EVIDENCE, evidence + added)
        fits++
        return abs(height - h0) > 1e-4f || abs(offsetRad - o0) > 1e-5f
    }

    /** A manual setting replaced a value: restart from it (keeps the evidence counter). */
    fun reset(height0: Float, pitchOffsetDeg0: Float) {
        height = height0
        offsetRad = Math.toRadians(pitchOffsetDeg0.toDouble()).toFloat()
    }

    val offsetDeg get() = Math.toDegrees(offsetRad.toDouble()).toFloat()

    companion object {
        /** Is this car box usable for calibration (whole car in view, sane shape, confident)? */
        fun boxOk(x1: Float, y1: Float, x2: Float, y2: Float, score: Float, frameW: Int, frameH: Int, roll: Float): Boolean {
            if (score < 0.5f || abs(roll) > 0.35f) return false
            val m = 3f
            if (x1 < m || y1 < m || x2 > frameW - m || y2 > frameH - m) return false // cut off by the frame
            val bh = y2 - y1; val bw = x2 - x1
            return bh >= 18f && bw / bh in 0.7f..3.8f
        }

        /** average car height (m), the scale reference; matches Lift's car prior */
        const val CAR_H = 1.5f
        const val PX_NOISE = 0.0025f   // rad, ~2 px at fy ~ 800
        const val MAX_SAMPLES = 800
        const val MIN_SAMPLES = 60
        const val FIT_EVERY = 40
        const val MAX_EVIDENCE = 20000f
    }
}
