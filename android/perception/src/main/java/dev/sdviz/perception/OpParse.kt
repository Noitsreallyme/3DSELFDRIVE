package dev.sdviz.perception

import kotlin.math.exp
import kotlin.math.max

/**
 * Parsing of openpilot's driving model output (mirrors openpilot selfdrive/modeld/parse_model_outputs.py
 * and constants.py). Pure Kotlin, host-testable.
 *
 * Frame: x forward from the camera, y lateral. We treat + y as right (openpilot draws its left lane
 * line at negative y); [parse] checks that against the lines themselves (left line must be left of the
 * right one) and flips the sign if the model says otherwise, so a convention mistake can't mirror the road.
 */
object OpParse {
    const val IDX_N = 33
    val X_IDXS = FloatArray(IDX_N) { 192f * (it / 32f) * (it / 32f) }   // m ahead
    val T_IDXS = FloatArray(IDX_N) { 10f * (it / 32f) * (it / 32f) }    // s ahead
    const val PLAN_WIDTH = 15

    class Out(
        /** 4 lane lines (far-left, left, right, far-right) x 33 points: lateral y (m, + = right) at X_IDXS */
        val laneY: Array<FloatArray>?, val laneProb: FloatArray?,
        /** 2 road edges (left, right) x 33 lateral y, and their std at the near end (m) */
        val edgeY: Array<FloatArray>?, val edgeStd: FloatArray?,
        /** lead car for "now": x ahead (m), y lateral (m, + = right), speed (m/s), probability */
        val leadX: Float, val leadY: Float, val leadV: Float, val leadProb: Float,
        /** planned path: x (fwd), y (right) at T_IDXS */
        val planX: FloatArray?, val planY: FloatArray?,
    )

    private fun sigmoid(x: Float) = 1f / (1f + exp(-x.coerceIn(-30f, 30f)))

    fun parse(flat: FloatArray, slices: Map<String, IntArray>): Out {
        fun seg(name: String): FloatArray? {
            val s = slices[name] ?: return null
            val stop = minOf(s[1], flat.size)
            if (s[0] >= stop) return null
            return if (s[2] == 1) flat.copyOfRange(s[0], stop) else FloatArray((stop - s[0] + s[2] - 1) / s[2]) { flat[s[0] + it * s[2]] }
        }
        // MDN without hypotheses: first half mu, second half log-std
        val lane = seg("lane_lines")
        val laneY = lane?.takeIf { it.size >= 2 * 4 * IDX_N * 2 }?.let { r -> Array(4) { i -> FloatArray(IDX_N) { k -> r[(i * IDX_N + k) * 2] } } }
        val laneProb = seg("lane_lines_prob")?.let { r -> FloatArray(4) { i -> sigmoid(r.getOrElse(2 * i + 1) { -10f }) } }
        val edge = seg("road_edges")
        val n = 2 * IDX_N * 2
        val edgeY = edge?.takeIf { it.size >= 2 * n }?.let { r -> Array(2) { i -> FloatArray(IDX_N) { k -> r[(i * IDX_N + k) * 2] } } }
        val edgeStd = edge?.takeIf { it.size >= 2 * n }?.let { r -> FloatArray(2) { i -> exp(minOf(r[n + (i * IDX_N) * 2], 11f)) } }

        // lead: multi-hypothesis (2 hypotheses x (3 x 6 x 4 mu, same log-std, 3 weights)) or plain
        var leadX = Float.NaN; var leadY = Float.NaN; var leadV = Float.NaN
        seg("lead")?.let { r ->
            val sel = 3; val traj = 6; val w = 4
            val plain = sel * traj * w
            if (r.size == 2 * plain) {
                leadX = r[0]; leadY = r[1]; leadV = r[2]
            } else if (r.size % 2 == 0) {
                val per = r.size / 2                    // per hypothesis
                val nVal = (per - sel) / 2              // = traj * w per hypothesis
                // output 0 ("now"): pick the hypothesis with the highest weight logit for selection 0
                var best = 0; var bw = -1e30f
                for (h in 0 until 2) { val wl = r[h * per + per - sel + 0]; if (wl > bw) { bw = wl; best = h } }
                if (nVal >= w) { val b = best * per; leadX = r[b]; leadY = r[b + 1]; leadV = r[b + 2] }
            }
        }
        val leadProb = seg("lead_prob")?.let { sigmoid(it[0]) } ?: 0f
        // lateral sign check: ego-left line (1) must be left of ego-right (2) near the car
        val flip = laneY != null && laneY[1].take(8).average() > laneY[2].take(8).average()
        if (flip) {
            laneY?.forEach { c -> for (k in c.indices) c[k] = -c[k] }
            edgeY?.forEach { c -> for (k in c.indices) c[k] = -c[k] }
            leadY = -leadY
        }

        val plan = seg("plan")
        var planX: FloatArray? = null; var planY: FloatArray? = null
        if (plan != null && plan.size >= 2 * IDX_N * PLAN_WIDTH) {
            planX = FloatArray(IDX_N) { plan[it * PLAN_WIDTH] }
            planY = FloatArray(IDX_N) { (if (flip) -1f else 1f) * plan[it * PLAN_WIDTH + 1] }
        }
        return Out(laneY, laneProb, edgeY, edgeStd, leadX, leadY, leadV, leadProb, planX, planY)
    }

    /** Value of a 33-point curve at distance x (m), linear interpolation over X_IDXS. */
    fun at(curve: FloatArray, x: Float): Float {
        if (x <= X_IDXS[0]) return curve[0]
        for (k in 1 until IDX_N) if (x <= X_IDXS[k]) {
            val f = (x - X_IDXS[k - 1]) / max(1e-6f, X_IDXS[k] - X_IDXS[k - 1])
            return curve[k - 1] + f * (curve[k] - curve[k - 1])
        }
        return curve[IDX_N - 1]
    }

    /**
     * Lane lines / road edges from openpilot as our LaneLine slots (ego frame: x right, z forward),
     * fitted as x(z) = a + b z + c z^2 over 0..zFar. Slots 0..3 lines (if prob > 0.5), 4/5 edges (if
     * the edge is confident). Type -1 = unknown (our lane model supplies the paint type).
     */
    fun toLanes(o: Out, lateralOffset: Float, zFar: Float = 50f): List<LaneLine> {
        val res = ArrayList<LaneLine>()
        fun fitSlot(slot: Int, y: FloatArray, conf: Float) {
            // weighted LS on points 0..zFar
            val zs = ArrayList<Double>(); val xs = ArrayList<Double>()
            for (k in 0 until IDX_N) if (X_IDXS[k] in 0f..zFar) { zs += X_IDXS[k].toDouble(); xs += (y[k] + lateralOffset).toDouble() }
            if (zs.size < 4) return
            val A = Array(3) { DoubleArray(3) }; val B = DoubleArray(3)
            for (i in zs.indices) { val v = doubleArrayOf(1.0, zs[i], zs[i] * zs[i]); for (r in 0..2) { B[r] += v[r] * xs[i]; for (c in 0..2) A[r][c] += v[r] * v[c] } }
            val s = solve3(A, B) ?: return
            res += LaneLine(slot, -1, conf, s[0].toFloat(), s[1].toFloat(), s[2].toFloat(), 0f, zFar)
        }
        o.laneY?.let { ly -> for (i in 0 until 4) { val p = o.laneProb?.getOrNull(i) ?: 0f; if (p > 0.5f) fitSlot(i, ly[i], p) } }
        o.edgeY?.let { ey -> for (i in 0 until 2) { val sd = o.edgeStd?.getOrNull(i) ?: 9f; if (sd < 0.8f) fitSlot(4 + i, ey[i], (1f - sd).coerceIn(0.3f, 1f)) } }
        return res
    }

    private fun solve3(A: Array<DoubleArray>, B: DoubleArray): DoubleArray? {
        fun det(m: Array<DoubleArray>) = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
            m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        val d = det(A)
        if (kotlin.math.abs(d) < 1e-9) return null
        return DoubleArray(3) { k -> det(Array(3) { r -> DoubleArray(3) { c -> if (c == k) B[r] else A[r][c] } }) / d }
    }

    /**
     * Homography: comma model-frame pixel -> our upright camera pixel.
     * M = K_cam * V * R(roll, pitch, 0) * V^T * K_model^-1, V = view_from_device (x fwd, y right, z down
     * -> x right, y down, z fwd). pitch + = camera looking down (= openpilot's device_from_calib pitch);
     * roll: ours is + when gravity appears to the right in the image, openpilot's is the opposite.
     */
    fun warpMatrix(fx: Float, fy: Float, cx: Float, cy: Float, pitch: Float, roll: Float,
                   modelFl: Float, modelCx: Float, modelCy: Float): FloatArray {
        val r = -roll.toDouble(); val p = pitch.toDouble()
        val cr = kotlin.math.cos(r); val sr = kotlin.math.sin(r); val cp = kotlin.math.cos(p); val sp = kotlin.math.sin(p)
        // R = Ry(p) * Rx(r)  (yaw 0), device frame
        val R = arrayOf(
            doubleArrayOf(cp, sp * sr, sp * cr),
            doubleArrayOf(0.0, cr, -sr),
            doubleArrayOf(-sp, cp * sr, cp * cr))
        // V * R * V^T : V maps device (x,y,z) -> view (y, z, x)
        val V = arrayOf(doubleArrayOf(0.0, 1.0, 0.0), doubleArrayOf(0.0, 0.0, 1.0), doubleArrayOf(1.0, 0.0, 0.0))
        fun mul(a: Array<DoubleArray>, b: Array<DoubleArray>) = Array(3) { i -> DoubleArray(3) { j -> (0..2).sumOf { k -> a[i][k] * b[k][j] } } }
        fun tr(a: Array<DoubleArray>) = Array(3) { i -> DoubleArray(3) { j -> a[j][i] } }
        val Kc = arrayOf(doubleArrayOf(fx.toDouble(), 0.0, cx.toDouble()), doubleArrayOf(0.0, fy.toDouble(), cy.toDouble()), doubleArrayOf(0.0, 0.0, 1.0))
        val f = modelFl.toDouble()
        val KmInv = arrayOf(doubleArrayOf(1 / f, 0.0, -modelCx / f), doubleArrayOf(0.0, 1 / f, -modelCy / f), doubleArrayOf(0.0, 0.0, 1.0))
        val M = mul(mul(mul(mul(Kc, V), R), tr(V)), KmInv)
        return FloatArray(9) { M[it / 3][it % 3].toFloat() }
    }
}
