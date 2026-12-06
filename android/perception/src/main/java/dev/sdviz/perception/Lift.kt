package dev.sdviz.perception

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

/**
 * 2D box -> 3D position in the ego frame, by geometry (no depth network).
 *
 * Ego frame (meters): origin on the road directly under the camera,
 * x = right, y = up, z = forward.
 *
 * Two independent distance estimates per object, then fused:
 *  1. Ground plane: the box bottom touches the road; intersect that pixel's ray
 *     with the plane y = 0 (camera at height h). Traffic lights / stop signs use
 *     a raised plane instead (typical mounting height).
 *  2. Size prior: a car is ~1.5 m tall, so depth = fy * 1.5 / box_height_px.
 * Near objects trust the ground plane (precise there); far objects, where a
 * one-pixel error in the box bottom is meters, trust the size prior more.
 * Estimates that disagree by more than 2x fall back to the size prior (hills, bumps).
 */
class Lift(private val names: List<String>) {

    data class Prior(val length: Float, val width: Float, val height: Float, val mountHeight: Float = 0f)

    /** Real-world sizes (m). mountHeight = typical height of the object's *center* above the road (0 = on road). */
    private val priors: Map<String, Prior> = mapOf(
        "car" to Prior(4.5f, 1.85f, 1.5f),
        "truck" to Prior(7.5f, 2.5f, 3.2f),
        "bus" to Prior(12f, 2.55f, 3.2f),
        "motorcycle" to Prior(2.1f, 0.8f, 1.4f),
        "bicycle" to Prior(1.8f, 0.6f, 1.6f),
        "person" to Prior(0.5f, 0.5f, 1.7f),
        "tl_red" to Prior(0.35f, 0.35f, 1.0f, 5.0f),
        "tl_yellow" to Prior(0.35f, 0.35f, 1.0f, 5.0f),
        "tl_green" to Prior(0.35f, 0.35f, 1.0f, 5.0f),
        "tl_off" to Prior(0.35f, 0.35f, 1.0f, 5.0f),
        "stop_sign" to Prior(0.08f, 0.75f, 0.75f, 2.2f),
        "cone" to Prior(0.35f, 0.35f, 0.7f),
    )
    private val fallback = Prior(1f, 1f, 1f)

    fun prior(cls: Int): Prior = priors[names.getOrNull(cls)] ?: fallback

    /** This object's size: the class prior, scaled by the detector's 3D size head when it has one
     *  (clamped to a sane range, so one odd frame can't make a 10 m tall car). */
    fun size(t: Track): Prior {
        val p = prior(t.cls)
        if (t.dl.isNaN() || p.mountHeight > 0f) return p
        fun f(v: Float) = kotlin.math.exp(v.coerceIn(-0.7f, 0.7f))
        return Prior(p.length * f(t.dl), p.width * f(t.dw), p.height * f(t.dh), p.mountHeight)
    }

    /**
     * Unit-free ray for pixel (px, py) in the *level* ego frame (y up),
     * after undoing camera roll and pitch.
     */
    fun ray(px: Float, py: Float, c: Calibration, pitch: Float, roll: Float): FloatArray {
        var x = (px - c.cx) / c.fx
        var y = (py - c.cy) / c.fy // image y points down
        // undo roll (rotate within the image plane so true "down" is +y)
        val cr = cos(roll); val sr = sin(roll)
        val xr = x * cr - y * sr
        val yr = x * sr + y * cr
        x = xr; y = yr
        // undo pitch (camera tilted down by `pitch`)
        val cp = cos(pitch); val sp = sin(pitch)
        val yDown = y * cp + sp
        val z = -y * sp + cp
        return floatArrayOf(x, -yDown, z) // y flipped to "up"
    }

    /**
     * Returns [x, y, z] of the object's footprint center (y = its center height),
     * or null when it can't be placed (e.g. box above the horizon with no prior).
     */
    fun place(t: Track, c: Calibration, pitch: Float, roll: Float): FloatArray? {
        val p = size(t)
        val boxH = t.y2 - t.y1
        val cxPix = (t.x1 + t.x2) / 2

        // 2. size prior: depth along the camera axis ~ fy * H / h_px.
        // Undo roll's inflation of the axis-aligned box first: H = h cos r + w sin r, W = w cos r + h sin r.
        val boxW = t.x2 - t.x1
        val cr = cos(roll); val sr = abs(sin(roll))
        val den = cr * cr - sr * sr
        val hEff = if (den > 0.5f) ((boxH * cr - boxW * sr) / den).coerceAtLeast(boxH * 0.5f) else boxH
        val zCam = if (hEff > 2f) c.fy * p.height / hEff else Float.NaN
        // camera-axis depth -> level-frame forward distance along the box-center ray
        val zSize = zCam * ray(cxPix, (t.y1 + t.y2) / 2, c, pitch, roll)[2]

        // 1. plane intersection
        val zPlane: Float
        val rayPix: FloatArray
        if (p.mountHeight > 0f) {
            // Raised objects: the box center sits at mountHeight above the road.
            rayPix = ray(cxPix, (t.y1 + t.y2) / 2, c, pitch, roll)
            val dy = p.mountHeight - c.camHeight // > 0: above the camera
            zPlane = if (rayPix[1] > 1e-3f && dy > 0) dy / rayPix[1] * rayPix[2] else Float.NaN
        } else {
            rayPix = ray(cxPix, t.y2, c, pitch, roll) // box bottom = contact with road
            zPlane = if (rayPix[1] < -1e-3f) c.camHeight / -rayPix[1] * rayPix[2] else Float.NaN
        }

        val z = fuse(zPlane, zSize) ?: return null
        if (z < 0.5f || z > 250f) return null
        // lateral position from the box center ray at that depth
        val r = ray(cxPix, (t.y1 + t.y2) / 2, c, pitch, roll)
        val x = r[0] / r[2] * z + c.lateralOffset
        val y = if (p.mountHeight > 0f) p.mountHeight else p.height / 2
        // the box face we see is the near side: move to the footprint center
        // (with a known yaw: half the footprint's extent along our line of sight)
        val a = t.alpha
        val half = if (a.isNaN()) p.length / 2 else (p.length * abs(cos(a)) + p.width * abs(sin(a))) / 2
        val zc = z + if (p.mountHeight > 0f) 0f else half
        // + diagnostics for the debug menu: the two independent distance estimates
        return floatArrayOf(x, y, zc, zPlane, zSize)
    }

    private fun fuse(zPlane: Float, zSize: Float): Float? {
        val okP = !zPlane.isNaN() && zPlane > 0
        val okS = !zSize.isNaN() && zSize > 0
        return when {
            okP && okS -> {
                val ratio = zPlane / zSize
                if (ratio > 2f || ratio < 0.5f) zSize
                else {
                    // ground-plane weight falls from 0.85 at 5 m to 0.3 at 60 m
                    val wP = (0.85f - 0.55f * ((zPlane - 5f) / 55f).coerceIn(0f, 1f))
                    wP * zPlane + (1 - wP) * zSize
                }
            }
            okP -> zPlane
            okS -> zSize
            else -> null
        }
    }
}
