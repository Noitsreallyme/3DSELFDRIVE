import dev.sdviz.perception.LaneDecode
import dev.sdviz.perception.LaneMeta
import dev.sdviz.perception.LaneTracker
import kotlin.math.abs

/**
 * Synthetic lane-model output for a straight road seen by a level camera (h = 1.3 m, fy = fx = 900,
 * 1280x720): ego lines at x = -1.85 / +1.85 m. Checks decode -> ground fit -> hysteresis -> vanishing
 * point, and that nothing is drawn when the model says "no line".
 */
fun main() {
    val m = LaneMeta(384, 224, 18, 100, 0.42f)
    val fw = 1280; val fh = 720; val f = 900f; val cx = 640f; val cy = 360f; val h = 1.3f
    fun frame(withLines: Boolean): FloatArray {
        val p = FloatArray(m.total)
        val G = m.cells; val R = m.rows; val S = m.slots
        for (s in 0 until S) {
            val xw = when (s) { 1 -> -1.85f; 2 -> 1.85f; else -> Float.NaN }
            for (r in 0 until R) {
                val y = m.rowY(r, fh.toFloat())
                val z = if (y > cy + 1) f * h / (y - cy) else Float.NaN
                val xp = if (!xw.isNaN() && !z.isNaN() && withLines) cx + f * xw / z else Float.NaN
                if (xp.isNaN() || xp < 0 || xp >= fw) { p[(G * R + r) * S + s] = 1f; continue }
                val g = (xp / fw * G).toInt().coerceIn(0, G - 1)
                p[(g * R + r) * S + s] = 1f
            }
            val present = withLines && (s == 1 || s == 2)
            p[m.typeOff + (if (present) (if (s == 1) 5 else 1) else 7) * S + s] = 1f
        }
        for (k in 0 until 2) p[m.crossOff + R * 2 + k] = 1f
        return p
    }
    val ground = { x: Float, y: Float -> if (y > cy + 1) { val z = f * h / (y - cy); floatArrayOf((x - cx) / f * z, z) } else null }
    val tr = LaneTracker()
    var fails = 0
    for (i in 0 until 4) {
        val raw = LaneDecode.decode(frame(true), 0, m, fw, fh)
        val vy = LaneDecode.vanishY(raw, fw, fh)
        val st = tr.update(raw, ground, vy, cx)
        println("frame $i: raw ${raw.lanes.map { it.slot }}, shown ${st.lines.map { "%d a=%.2f b=%.3f type=%d z=%.0f..%.0f".format(it.slot, it.a, it.b, it.type, it.zNear, it.zFar) }}, vanishY=%.1f".format(vy))
        if (i < 2 && st.lines.isNotEmpty()) { println("FAIL shown too early"); fails++ }
        if (i == 3) {
            val l = st.lines.firstOrNull { it.slot == 1 }; val r = st.lines.firstOrNull { it.slot == 2 }
            if (l == null || r == null || abs(l.a + 1.85f) > 0.15f || abs(r.a - 1.85f) > 0.15f || l.type != 5 || r.type != 1) { println("FAIL geometry/type"); fails++ }
            if (abs(vy - cy) > 6f) { println("FAIL vanishing point $vy"); fails++ }
        }
    }
    var st = tr.update(LaneDecode.decode(frame(false), 0, m, fw, fh), ground, Float.NaN, cx)
    for (i in 0 until 6) st = tr.update(LaneDecode.decode(frame(false), 0, m, fw, fh), ground, Float.NaN, cx)
    println("after 7 empty frames: shown ${st.lines.size}")
    if (st.lines.isNotEmpty()) { println("FAIL lines kept without detections"); fails++ }
    if (fails > 0) kotlin.system.exitProcess(1)
    println("all OK")
}
