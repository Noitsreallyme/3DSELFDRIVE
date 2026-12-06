import dev.sdviz.perception.AutoCalib
import java.util.Random
import kotlin.math.atan

/**
 * Synthetic drive: cars at random distances, real car heights vary (sd 0.12 m), box bottoms jitter,
 * 5 % outliers. Checks AutoCalib recovers a camera height and pitch offset it was not told.
 *   KOTLIN_LIB=<gradle>/lib bash android/hosttest/autocalib/run.sh
 */
fun main() {
    var fails = 0
    for ((hTrue, oTrueDeg) in listOf(1.42f to 2.5f, 1.15f to -1.5f, 1.75f to 0.5f)) {
        val rnd = Random(7)
        val oTrue = Math.toRadians(oTrueDeg.toDouble()).toFloat()
        val ac = AutoCalib(1.25f, 0f)
        var t = 0.0
        val fy = 900f
        while (t < 600) { // 10 minutes of driving, ~6 cars in view, 10 fps
            for (id in 0 until 6) {
                val z = 5f + rnd.nextFloat() * 35f
                val hCar = 1.5f + 0.12f * rnd.nextGaussian().toFloat()
                var beta = atan(hTrue / z) - oTrue + (1.5f / fy) * rnd.nextGaussian().toFloat()
                if (rnd.nextFloat() < 0.05f) beta += 0.05f * (rnd.nextFloat() - 0.5f) * 2
                val zs = z * AutoCalib.CAR_H / hCar
                ac.observeCar(t, (t * 10).toInt() * 10 + id, beta, zs, 0f)
            }
            ac.maybeFit(t)
            t += 0.1
            if (t.toInt() % 120 == 0 && (t * 10).toInt() % 10 == 0)
                println("  t=%3.0fs  h=%.3f (±%.3f)  offset=%+.2f° (±%.2f)  n=%d".format(t, ac.height, ac.heightSigma, ac.offsetDeg,
                    Math.toDegrees(ac.offsetSigmaRad.toDouble()), ac.samples))
        }
        val okH = kotlin.math.abs(ac.height - hTrue) < 0.06f
        val okO = kotlin.math.abs(ac.offsetDeg - oTrueDeg) < 0.4f
        println("true h=%.2f offset=%+.1f°  ->  got h=%.3f offset=%+.2f°  %s".format(hTrue, oTrueDeg, ac.height, ac.offsetDeg,
            if (okH && okO) "OK" else "FAIL"))
        if (!(okH && okO)) fails++
    }
    if (fails > 0) { println("$fails FAILED"); kotlin.system.exitProcess(1) }
    println("all OK")
}
