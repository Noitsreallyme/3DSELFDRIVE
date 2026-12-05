package dev.sdviz.perception

import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * Motion prediction: where will each car / person be in 0.5..3 s, and how right were we?
 * Mirrors predict/motion.py line for line (the reference; replaying a recorded drive there
 * gives the same numbers as here). See that file for the full description.
 *
 * Track frame = a fixed "world" frame from our own odometry (gyro yaw + speed), so other
 * objects' predictions are about how *they* move. Paths are returned in the ego frame of now.
 * Every prediction is kept and scored when its time comes against where the object was
 * actually measured: ADE (mean over horizons) and FDE (at 3 s), plus a "static" baseline.
 */
object MotionConst {
    val HORIZONS = floatArrayOf(0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f)
    const val HIST_N = 10
    const val HIST_DT = 0.1
    const val MIN_HITS = 5
    const val MAX_VEL_SIGMA = 2.0
    const val MAX_EVAL_Z = 45f
    val GROUPS = mapOf("car" to 0, "truck" to 0, "bus" to 0, "motorcycle" to 1, "bicycle" to 1, "person" to 2)
    val ACCEL = arrayOf(doubleArrayOf(1.5, 3.0), doubleArrayOf(1.5, 3.0), doubleArrayOf(1.0, 1.0))
    val VEL0 = doubleArrayOf(15.0, 10.0, 3.0)

    fun measSigma(z: Float): Pair<Double, Double> {
        val zz = max(z, 1f).toDouble()
        return Pair(0.25 + 0.015 * zz, 0.3 + 0.04 * zz)
    }

    /** ego frame -> track frame orientation (psi = our yaw, + left). Inverse: rot(x, z, -psi). */
    fun rot(x: Double, z: Double, psi: Double): Pair<Double, Double> {
        val c = cos(psi); val s = sin(psi)
        return Pair(x * c - z * s, x * s + z * c)
    }
}

class Kalman(val group: Int) {
    val x = DoubleArray(4)
    val P = Array(4) { DoubleArray(4) }
    var t = -1.0
    var hits = 0

    fun init(mx: Double, mz: Double, sx: Double, sz: Double, t: Double) {
        val v0 = MotionConst.VEL0[group].let { it * it }
        x[0] = mx; x[1] = mz; x[2] = 0.0; x[3] = 0.0
        for (r in P) r.fill(0.0)
        P[0][0] = sx * sx; P[1][1] = sz * sz; P[2][2] = v0; P[3][3] = v0
        this.t = t; hits = 1
    }

    fun predictTo(t: Double) {
        val dt = t - this.t
        if (dt <= 0) return
        x[0] += x[2] * dt; x[1] += x[3] * dt
        // P = F P F^T with F = I + dt*(e0 e2^T + e1 e3^T)
        val fp = Array(4) { r -> DoubleArray(4) { c -> P[r][c] + (if (r < 2) dt * P[r + 2][c] else 0.0) } }
        for (r in 0..3) for (c in 0..3) P[r][c] = fp[r][c] + (if (c < 2) dt * fp[r][c + 2] else 0.0)
        val a = MotionConst.ACCEL[group]
        for (i in 0..1) {
            val a2 = a[i] * a[i]
            P[i][i] += a2 * dt * dt * dt * dt / 4
            P[i][i + 2] += a2 * dt * dt * dt / 2
            P[i + 2][i] += a2 * dt * dt * dt / 2
            P[i + 2][i + 2] += a2 * dt * dt
        }
        this.t = t
    }

    /** false (and re-init) when the measurement is an outlier (Mahalanobis^2 > 25). */
    fun update(mx: Double, mz: Double, sx: Double, sz: Double, t: Double): Boolean {
        if (hits == 0) { init(mx, mz, sx, sz, t); return true }
        predictTo(t)
        val s00 = P[0][0] + sx * sx; val s01 = P[0][1]; val s10 = P[1][0]; val s11 = P[1][1] + sz * sz
        val det = s00 * s11 - s01 * s10
        if (det <= 1e-12) { init(mx, mz, sx, sz, t); return false }
        val i00 = s11 / det; val i01 = -s01 / det; val i10 = -s10 / det; val i11 = s00 / det
        val y0 = mx - x[0]; val y1 = mz - x[1]
        val maha = y0 * (i00 * y0 + i01 * y1) + y1 * (i10 * y0 + i11 * y1)
        if (maha > 25.0) { init(mx, mz, sx, sz, t); return false }
        val k = Array(4) { r -> doubleArrayOf(P[r][0] * i00 + P[r][1] * i10, P[r][0] * i01 + P[r][1] * i11) }
        for (r in 0..3) x[r] += k[r][0] * y0 + k[r][1] * y1
        val p0 = P[0].copyOf(); val p1 = P[1].copyOf()
        for (r in 0..3) for (c in 0..3) P[r][c] -= k[r][0] * p0[c] + k[r][1] * p1[c]
        hits++
        return true
    }

    fun ready() = hits >= MotionConst.MIN_HITS &&
        max(P[2][2], P[3][3]) < MotionConst.MAX_VEL_SIGMA * MotionConst.MAX_VEL_SIGMA

    fun path(): Array<DoubleArray> = Array(MotionConst.HORIZONS.size) { k ->
        val h = MotionConst.HORIZONS[k].toDouble()
        doubleArrayOf(x[0] + x[2] * h, x[1] + x[3] * h)
    }
}

/** The small learned correction (predict/train_predictor.py -> assets/motion.json). */
class MotionNet(private val layers: List<Pair<Array<FloatArray>, FloatArray>>, private val scale: Float) {
    companion object {
        const val IN = MotionConst.HIST_N * 2 + 4 + 3

        fun parse(json: String): MotionNet {
            val o = org.json.JSONObject(json)
            val ls = o.getJSONArray("layers")
            val layers = (0 until ls.length()).map { i ->
                val l = ls.getJSONObject(i)
                val w = l.getJSONArray("w")
                val b = l.getJSONArray("b")
                Pair(Array(w.length()) { r -> val row = w.getJSONArray(r); FloatArray(row.length()) { c -> row.getDouble(c).toFloat() } },
                    FloatArray(b.length()) { b.getDouble(it).toFloat() })
            }
            return MotionNet(layers, o.optDouble("scale", 10.0).toFloat())
        }
    }

    fun run(feat: FloatArray): FloatArray {
        var h = FloatArray(feat.size) { feat[it] / scale }
        layers.forEachIndexed { li, (w, b) ->
            val o = FloatArray(w.size) { r -> var s = b[r]; val row = w[r]; for (c in row.indices) s += row[c] * h[c]; s }
            if (li < layers.size - 1) for (i in o.indices) if (o[i] < 0f) o[i] = 0f
            h = o
        }
        return FloatArray(h.size) { h[it] * scale }
    }
}

class Prediction(val vx: Float, val vz: Float, val path: FloatArray /* x0,z0,x1,z1.. ego frame */, val learned: Boolean)

class MotionPredictor(private val net: MotionNet?) {
    private class Pending(val id: Int, val g: Int, val tt: Double, val k: Int, val m: Int, val px: Double, val pz: Double)
    private class Stat { val sum = DoubleArray(MotionConst.HORIZONS.size); val n = IntArray(MotionConst.HORIZONS.size) }

    private val kf = HashMap<Int, Kalman>()
    private val hist = HashMap<Int, ArrayDeque<DoubleArray>>() // (t, X, Z)
    private val pending = ArrayList<Pending>()
    private val stats = Array(3) { Stat() } // 0 cv, 1 static, 2 net
    private var ex = 0.0; private var ez = 0.0; private var tLast = -1.0

    private fun egoMotion(t: Double, psi: Double, speed: Float) {
        if (tLast >= 0 && speed >= 0) {
            val dt = min(t - tLast, 0.5)
            if (dt > 0) {
                val (fx, fz) = MotionConst.rot(0.0, 1.0, psi)
                ex += fx * speed * dt; ez += fz * speed * dt
            }
        }
        tLast = t
    }

    private fun toEgo(X: Double, Z: Double, psi: Double) = MotionConst.rot(X - ex, Z - ez, -psi)

    class Obs(val id: Int, val cls: String, val x: Float, val z: Float)

    /** t seconds (monotonic), psi our yaw (rad, + left), speed ours (m/s, < 0 unknown). */
    fun step(t: Double, psi: Double, speed: Float, objs: List<Obs>): Map<Int, Prediction> {
        egoMotion(t, psi, speed)
        val seen = HashMap<Int, DoubleArray>() // X, Z, z, g
        for (o in objs) {
            val g = MotionConst.GROUPS[o.cls] ?: continue
            val (rx, rz) = MotionConst.rot(o.x.toDouble(), o.z.toDouble(), psi)
            val X = rx + ex; val Z = rz + ez
            seen[o.id] = doubleArrayOf(X, Z, o.z.toDouble(), g.toDouble())
            var k = kf[o.id]
            if (k == null || k.group != g) { k = Kalman(g); kf[o.id] = k; hist[o.id] = ArrayDeque() }
            val (sx, sz) = MotionConst.measSigma(o.z)
            if (!k.update(X, Z, sx, sz, t)) {
                // outlier = track swap or bad lift: its old predictions are about another object now
                hist[o.id]!!.clear()
                pending.removeAll { it.id == o.id }
            }
            val h = hist[o.id]!!
            h.addLast(doubleArrayOf(t, X, Z))
            while (h.isNotEmpty() && t - h.first()[0] > MotionConst.HIST_N * MotionConst.HIST_DT + 0.3) h.removeFirst()
        }
        score(t, seen)
        kf.keys.retainAll(seen.keys); hist.keys.retainAll(seen.keys)

        val out = HashMap<Int, Prediction>()
        for ((id, s) in seen) {
            val k = kf[id]!!
            if (!k.ready()) continue
            val g = s[3].toInt()
            val cv = k.path()
            var path = cv
            var learned = false
            if (net != null) {
                val f = features(hist[id]!!, t, k.x, psi, g)
                if (f != null) {
                    val d = net.run(f)
                    path = Array(cv.size) { i ->
                        val (ex0, ez0) = MotionConst.rot(cv[i][0], cv[i][1], -psi)
                        val (wx, wz) = MotionConst.rot(ex0 + d[2 * i], ez0 + d[2 * i + 1], psi)
                        doubleArrayOf(wx, wz)
                    }
                    learned = true
                }
            }
            if (s[2] <= MotionConst.MAX_EVAL_Z) {
                for (i in cv.indices) {
                    val tt = t + MotionConst.HORIZONS[i]
                    pending += Pending(id, g, tt, i, 0, cv[i][0], cv[i][1])
                    pending += Pending(id, g, tt, i, 1, s[0], s[1])
                    if (learned) pending += Pending(id, g, tt, i, 2, path[i][0], path[i][1])
                }
            }
            val (vx, vz) = MotionConst.rot(k.x[2], k.x[3], -psi)
            val p = FloatArray(path.size * 2)
            for (i in path.indices) { val (px, pz) = toEgo(path[i][0], path[i][1], psi); p[2 * i] = px.toFloat(); p[2 * i + 1] = pz.toFloat() }
            out[id] = Prediction(vx.toFloat(), vz.toFloat(), p, learned)
        }
        return out
    }

    private fun features(h: ArrayDeque<DoubleArray>, t: Double, kx: DoubleArray, psi: Double, g: Int): FloatArray? {
        if (h.isEmpty() || t - h.first()[0] < MotionConst.HIST_N * MotionConst.HIST_DT - 1e-3) return null
        val f = FloatArray(MotionNet.IN)
        for (k in 1..MotionConst.HIST_N) {
            val tk = t - k * MotionConst.HIST_DT
            val (px, pz) = interp(h, tk)
            val (dx, dz) = MotionConst.rot(px - kx[0], pz - kx[1], -psi)
            f[2 * (k - 1)] = dx.toFloat(); f[2 * (k - 1) + 1] = dz.toFloat()
        }
        val b = MotionConst.HIST_N * 2
        val (ex0, ez0) = MotionConst.rot(kx[0], kx[1], -psi)
        val (vx, vz) = MotionConst.rot(kx[2], kx[3], -psi)
        f[b] = ex0.toFloat(); f[b + 1] = ez0.toFloat(); f[b + 2] = vx.toFloat(); f[b + 3] = vz.toFloat()
        f[b + 4 + g] = 1f
        return f
    }

    /** np.interp semantics: clamp to the ends. */
    private fun interp(h: ArrayDeque<DoubleArray>, t: Double): Pair<Double, Double> {
        if (t <= h.first()[0]) return Pair(h.first()[1], h.first()[2])
        if (t >= h.last()[0]) return Pair(h.last()[1], h.last()[2])
        for (i in 1 until h.size) {
            val b = h[i]
            if (b[0] >= t) {
                val a = h[i - 1]
                val w = if (b[0] > a[0]) (t - a[0]) / (b[0] - a[0]) else 0.0
                return Pair(a[1] + w * (b[1] - a[1]), a[2] + w * (b[2] - a[2]))
            }
        }
        return Pair(h.last()[1], h.last()[2])
    }

    private fun score(t: Double, seen: Map<Int, DoubleArray>) {
        val it = pending.iterator()
        while (it.hasNext()) {
            val p = it.next()
            if (t < p.tt - 0.05) continue
            val s = seen[p.id]
            if (t <= p.tt + 0.15 && s != null) {
                val st = stats[p.m]
                st.sum[p.k] += hypot(s[0] - p.px, s[1] - p.pz); st.n[p.k]++
            }
            it.remove()
        }
    }

    /** Session scores of the model in use (net if loaded, else CV), and of the static baseline. */
    fun ade(m: Int = if (net != null && stats[2].n.sum() > 0) 2 else 0): Float {
        val s = stats[m]; var acc = 0.0; var c = 0
        for (i in s.n.indices) if (s.n[i] > 0) { acc += s.sum[i] / s.n[i]; c++ }
        return if (c > 0) (acc / c).toFloat() else Float.NaN
    }

    fun fde(m: Int = if (net != null && stats[2].n.sum() > 0) 2 else 0): Float {
        val s = stats[m]; val k = s.n.size - 1
        return if (s.n[k] > 0) (s.sum[k] / s.n[k]).toFloat() else Float.NaN
    }

    fun scored(m: Int = 0): Int = stats[m].n.sum()
}
