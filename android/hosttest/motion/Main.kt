// Parity test: run Motion.kt over a recorded drive and print the same scores as predict/eval_replay.py.
import dev.sdviz.perception.*
import org.json.JSONObject
fun main(a: Array<String>) {
    val net = if (a.size > 1) MotionNet.parse(java.io.File(a[1]).readText()) else null
    val mp = MotionPredictor(net)
    for (line in java.io.File(a[0]).readLines()) {
        if (!line.startsWith("{")) continue
        val d = JSONObject(line)
        val objs = d.getJSONArray("objs")
        val obs = (0 until objs.length()).map { val o = objs.getJSONObject(it); MotionPredictor.Obs(o.getInt("id"), o.getString("cls"), o.getDouble("rx").toFloat(), o.getDouble("rz").toFloat()) }
        mp.step(d.getDouble("t") / 1000.0, d.getDouble("yaw"), d.getDouble("speed").toFloat(), obs)
    }
    println("cv ADE %.4f FDE %.4f n %d | static ADE %.4f FDE %.4f | net ADE %.4f FDE %.4f".format(mp.ade(0), mp.fde(0), mp.scored(0), mp.ade(1), mp.fde(1), mp.ade(2), mp.fde(2)))
}
