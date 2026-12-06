import dev.sdviz.perception.OpParse
import kotlin.math.abs

/** Checks the comma-model glue: warp homography conventions and output parsing (synthetic outputs). */
fun main() {
    var fails = 0
    fun check(ok: Boolean, what: String) { println((if (ok) "ok   " else "FAIL ") + what); if (!ok) fails++ }
    // 1. a camera identical to comma's model camera, level: identity warp
    val I = OpParse.warpMatrix(910f, 910f, 256f, 47.6f, 0f, 0f, 910f, 256f, 47.6f)
    check((0 until 9).all { abs(I[it] - (if (it % 4 == 0) 1f else 0f)) < 1e-4f }, "identity warp: ${I.toList()}")
    // 2. camera pitched DOWN: the horizon (model row cy) must map to a camera row ABOVE center
    val M = OpParse.warpMatrix(1000f, 1000f, 640f, 360f, 0.05f, 0f, 910f, 256f, 47.6f)
    val y = (M[3] * 256f + M[4] * 47.6f + M[5]) / (M[6] * 256f + M[7] * 47.6f + M[8])
    check(abs(y - (360f - 1000f * kotlin.math.tan(0.05f))) < 1f, "pitch down: horizon at camera row %.1f (expect %.1f)".format(y, 360f - 1000f * kotlin.math.tan(0.05f)))
    // 3. parse: 4 lane lines at -5.55, -1.85, 1.85, 5.55 m, probs high; plan straight
    val N = OpParse.IDX_N
    val lane = FloatArray(2 * 4 * N * 2); val ys = floatArrayOf(-5.55f, -1.85f, 1.85f, 5.55f)
    for (i in 0 until 4) for (k in 0 until N) lane[(i * N + k) * 2] = ys[i]
    val prob = FloatArray(8) { if (it % 2 == 1) 5f else -5f }
    val edges = FloatArray(2 * 2 * N * 2); for (k in 0 until N) { edges[k * 2] = -7f; edges[(N + k) * 2] = 7f }
    for (k in 2 * N * 2 until edges.size) edges[k] = -2f // log std
    val plan = FloatArray(2 * N * 15); for (k in 0 until N) plan[k * 15] = OpParse.X_IDXS[k]
    val parts = listOf("lane_lines" to lane, "lane_lines_prob" to prob, "road_edges" to edges, "plan" to plan)
    val slices = HashMap<String, IntArray>(); val flat = ArrayList<Float>()
    for ((n, a) in parts) { slices[n] = intArrayOf(flat.size, flat.size + a.size, 1); flat.addAll(a.toList()) }
    val o = OpParse.parse(flat.toFloatArray(), slices)
    val lanes = OpParse.toLanes(o, 0f)
    check(lanes.size == 6, "6 lines/edges: ${lanes.map { "%d:a=%.2f".format(it.slot, it.a) }}")
    check(abs((lanes.firstOrNull { it.slot == 1 }?.a ?: 0f) + 1.85f) < 0.05f, "ego-left at -1.85")
    // mirrored output gets flipped back
    for (i in 0 until 4) for (k in 0 until N) lane[(i * N + k) * 2] = -ys[i]
    val flat2 = flat.toFloatArray(); lane.copyInto(flat2, slices["lane_lines"]!![0])
    val l2 = OpParse.toLanes(OpParse.parse(flat2, slices), 0f)
    check(abs((l2.firstOrNull { it.slot == 1 }?.a ?: 0f) + 1.85f) < 0.05f, "mirrored convention auto-corrected")
    if (fails > 0) kotlin.system.exitProcess(1)
    println("all OK")
}
