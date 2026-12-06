package dev.sdviz.perception

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Lane model output -> lane lines on the road, with no fixed layout: a line exists only while the
 * model keeps seeing it. Pure Kotlin (host-testable); LaneDetector.kt runs the net.
 *
 * SDLane out0 (see export/export_lanes.py, sdlane.json):
 *   [ (G+1)*R*S location probs, index (g*R + r)*S + s | (T+1)*S type probs, t*S + s | (R+1)*2 cross probs, r*2 + k ]
 *   S = 6 slots: 0 left-left, 1 ego-left, 2 ego-right, 3 right-right, 4 left edge (curb), 5 right edge.
 *   T = 7 types: solid_white, dashed_white, double_white, solid_yellow, dashed_yellow, double_yellow, other (+ none).
 */
class LaneMeta(
    val w: Int, val h: Int, val rows: Int, val cells: Int, val rowTop: Float,
    val slots: Int = 6, val types: Int = 7, val cross: Int = 2,
) {
    val locSize get() = (cells + 1) * rows * slots
    val typeOff get() = locSize
    val crossOff get() = locSize + (types + 1) * slots
    val total get() = crossOff + (rows + 1) * cross
    fun rowY(r: Int, imgH: Float): Float {
        val top = rowTop * imgH
        return top + (imgH - 1 - top) * r / (rows - 1)
    }
}

/** One slot as seen in this frame, image pixels of the analysis frame. */
class RawLane(val slot: Int, val xs: FloatArray, val ys: FloatArray, val conf: Float, val type: Int, val typeProb: Float)

class RawLanes(val lanes: List<RawLane>, val stopY: Float, val crossY: Float)

/** A lane line on the road, ego frame: x(z) = a + b z + c z^2 for z in [zNear, zFar] (m). */
class LaneLine(val slot: Int, val type: Int, val conf: Float, val a: Float, val b: Float, val c: Float,
               val zNear: Float, val zFar: Float)

class LaneState(val lines: List<LaneLine>, val stopZ: Float, val crossZ: Float, val vanishY: Float)

object LaneDecode {
    /** Mirrors train/lane_model.py decode(): a row counts if P(absent) < 0.5; x = expectation within +-5 cells of the peak. */
    fun decode(p: FloatArray, off: Int, m: LaneMeta, fw: Int, fh: Int, minRows: Int = 4): RawLanes {
        if (p.size - off < m.total) return RawLanes(emptyList(), Float.NaN, Float.NaN)
        val G = m.cells; val R = m.rows; val S = m.slots
        fun loc(g: Int, r: Int, s: Int) = p[off + (g * R + r) * S + s]
        val out = ArrayList<RawLane>()
        for (s in 0 until S) {
            // line type: argmax incl. "none"
            var bt = 0; var bp = -1f
            for (t in 0..m.types) { val v = p[off + m.typeOff + t * S + s]; if (v > bp) { bp = v; bt = t } }
            if (bt == m.types) continue // "no line here"
            val xs = ArrayList<Float>(); val ys = ArrayList<Float>(); var confSum = 0f
            for (r in 0 until R) {
                val pa = loc(G, r, s)
                if (pa >= 0.5f) continue
                var k = 0; var kv = -1f
                for (g in 0 until G) { val v = loc(g, r, s); if (v > kv) { kv = v; k = g } }
                var ws = 0f; var wx = 0f
                for (g in max(0, k - 5) until min(G, k + 6)) { val v = loc(g, r, s); ws += v; wx += v * (g + 0.5f) }
                xs += wx / max(ws, 1e-6f) / G * fw
                ys += m.rowY(r, fh.toFloat())
                confSum += 1f - pa
            }
            if (xs.size < minRows) continue
            out += RawLane(s, xs.toFloatArray(), ys.toFloatArray(), confSum / xs.size, bt, bp)
        }
        fun crossY(k: Int): Float {
            if (p[off + m.crossOff + R * 2 + k] >= 0.5f) return Float.NaN
            var br = 0; var bv = -1f
            for (r in 0 until R) { val v = p[off + m.crossOff + r * 2 + k]; if (v > bv) { bv = v; br = r } }
            return m.rowY(br, fh.toFloat())
        }
        return RawLanes(out, crossY(0), crossY(1))
    }

    /**
     * Vanishing point row from the two ego lane lines (image space, straight road only): fit
     * x = m y + k to each, intersect. NaN unless both are confident and straight.
     */
    fun vanishY(raw: RawLanes, fw: Int, fh: Int): Float {
        val l = raw.lanes.firstOrNull { it.slot == 1 } ?: return Float.NaN
        val r = raw.lanes.firstOrNull { it.slot == 2 } ?: return Float.NaN
        if (l.conf < 0.75f || r.conf < 0.75f || l.xs.size < 6 || r.xs.size < 6) return Float.NaN
        val fl = fitLine(l) ?: return Float.NaN
        val fr = fitLine(r) ?: return Float.NaN
        val tol = 3f * fw / 640f
        if (fl[2] > tol || fr[2] > tol) return Float.NaN // curved: the straight-line vanishing point is wrong
        if (abs(fl[0] - fr[0]) < 0.2f) return Float.NaN
        val y = (fr[1] - fl[1]) / (fl[0] - fr[0])
        return if (y > 0.1f * fh && y < 0.8f * fh) y else Float.NaN
    }

    /** x = m y + k least squares -> [m, k, rms px] */
    private fun fitLine(l: RawLane): FloatArray? {
        val n = l.xs.size
        var sy = 0f; var sx = 0f; var syy = 0f; var sxy = 0f
        for (i in 0 until n) { sy += l.ys[i]; sx += l.xs[i]; syy += l.ys[i] * l.ys[i]; sxy += l.xs[i] * l.ys[i] }
        val d = n * syy - sy * sy
        if (abs(d) < 1e-3f) return null
        val m = (n * sxy - sx * sy) / d
        val k = (sx - m * sy) / n
        var e = 0f
        for (i in 0 until n) { val r = l.xs[i] - (m * l.ys[i] + k); e += r * r }
        return floatArrayOf(m, k, sqrt(e / n))
    }
}

/**
 * Per-slot temporal filter on the road plane: a line is shown after it was seen in 3 frames in a
 * row and dropped after 6 frames without it; its shape is smoothed; its type is a decaying vote.
 */
class LaneTracker(private val slots: Int = 6, private val types: Int = 7) {
    private class Slot {
        var hits = 0; var misses = 99; var shown = false
        var a = 0f; var b = 0f; var c = 0f; var zNear = 0f; var zFar = 0f; var conf = 0f
        val votes = FloatArray(8)
    }
    private val st = Array(slots) { Slot() }
    private val stopF = CrossFilter()
    private val crossF = CrossFilter()

    /** toGround(x, y) -> (X, Z) on the road in the ego frame (m), or null above the horizon. */
    fun update(raw: RawLanes, toGround: (Float, Float) -> FloatArray?, vanishY: Float, centerX: Float): LaneState {
        val seen = BooleanArray(slots)
        for (l in raw.lanes) {
            if (l.slot >= slots) continue
            val X = ArrayList<Float>(); val Z = ArrayList<Float>()
            for (i in l.xs.indices) {
                val g = toGround(l.xs[i], l.ys[i]) ?: continue
                if (g[1] in 2.5f..70f && abs(g[0]) < 20f) { X += g[0]; Z += g[1] }
            }
            if (X.size < 3) continue
            val zMin = Z.min(); val zMax = Z.max()
            if (zMax - zMin < 5f) continue
            val f = fit(X, Z, quadratic = zMax - zMin > 18f) ?: continue
            if (abs(f[0]) > 15f || abs(f[1]) > 0.6f) continue // nonsense geometry
            seen[l.slot] = true
            val s = st[l.slot]
            if (!s.shown && s.hits == 0 || abs(f[0] - s.a) > 1.5f) {
                s.a = f[0]; s.b = f[1]; s.c = f[2]; s.zNear = zMin; s.zFar = zMax; s.conf = l.conf
            } else {
                val k = 0.35f
                s.a += k * (f[0] - s.a); s.b += k * (f[1] - s.b); s.c += k * (f[2] - s.c)
                s.zNear += k * (zMin - s.zNear); s.zFar += k * (zMax - s.zFar); s.conf += k * (l.conf - s.conf)
            }
            for (t in s.votes.indices) s.votes[t] *= 0.85f
            if (l.type < s.votes.size) s.votes[l.type] += l.typeProb
        }
        val lines = ArrayList<LaneLine>()
        for (i in 0 until slots) {
            val s = st[i]
            if (seen[i]) { s.hits++; s.misses = 0 } else { s.hits = 0; s.misses++ }
            if (s.hits >= 3) s.shown = true
            if (s.misses >= 6) s.shown = false
            if (s.shown) {
                var bt = 0
                for (t in 0 until types) if (s.votes[t] > s.votes[bt]) bt = t
                val fade = if (s.misses == 0) 1f else 1f - s.misses / 6f
                lines += LaneLine(i, bt, s.conf * fade, s.a, s.b, s.c, s.zNear, s.zFar)
            }
        }
        val stop = stopF.update(if (raw.stopY.isNaN()) null else toGround(centerX, raw.stopY))
        val cw = crossF.update(if (raw.crossY.isNaN()) null else toGround(centerX, raw.crossY))
        return LaneState(lines, stop, cw, vanishY)
    }

    /** stop line / crosswalk distance: shown after 3 frames in a row, kept through 5 misses */
    private class CrossFilter {
        var z = Float.NaN; var hits = 0; var misses = 99; var shown = false
        fun update(g: FloatArray?): Float {
            if (g != null && g[1] in 2f..40f) {
                z = if (misses > 5 || z.isNaN()) g[1] else z + 0.4f * (g[1] - z)
                hits++; misses = 0
                if (hits >= 3) shown = true
            } else {
                hits = 0; misses++
                if (misses > 5) shown = false
            }
            return if (shown) z else Float.NaN
        }
    }

    /** weighted least squares x = a + b z (+ c z^2) -> [a, b, c] */
    private fun fit(X: List<Float>, Z: List<Float>, quadratic: Boolean): FloatArray? {
        val n = X.size
        if (!quadratic || n < 5) {
            var sz = 0.0; var sx = 0.0; var szz = 0.0; var sxz = 0.0
            for (i in 0 until n) { sz += Z[i]; sx += X[i]; szz += Z[i] * Z[i]; sxz += X[i] * Z[i] }
            val d = n * szz - sz * sz
            if (abs(d) < 1e-6) return null
            val b = (n * sxz - sx * sz) / d
            return floatArrayOf(((sx - b * sz) / n).toFloat(), b.toFloat(), 0f)
        }
        // normal equations 3x3
        val A = Array(3) { DoubleArray(3) }; val B = DoubleArray(3)
        for (i in 0 until n) {
            val z = Z[i].toDouble(); val v = doubleArrayOf(1.0, z, z * z)
            for (r in 0..2) { B[r] += v[r] * X[i]; for (c in 0..2) A[r][c] += v[r] * v[c] }
        }
        val sol = solve3(A, B) ?: return null
        return floatArrayOf(sol[0].toFloat(), sol[1].toFloat(), sol[2].toFloat())
    }

    private fun solve3(A: Array<DoubleArray>, B: DoubleArray): DoubleArray? {
        fun det(m: Array<DoubleArray>) = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
            m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        val d = det(A)
        if (abs(d) < 1e-9) return null
        return DoubleArray(3) { k -> det(Array(3) { r -> DoubleArray(3) { c -> if (c == k) B[r] else A[r][c] } }) / d }
    }
}
