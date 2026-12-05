// Runs EgoLearner over drives in order (learning continues across drives, like on the phone)
// and prints how its path error compares with physics alone as it learns.
import dev.sdviz.perception.EgoLearner
import org.json.JSONObject
import java.io.File

fun main(a: Array<String>) {
    val save = File(a[0])
    save.delete()
    var learner = EgoLearner(save)
    val files = a.drop(1).map(::File)
    for ((i, f) in files.withIndex()) {
        for (line in f.readLines()) {
            if (!line.startsWith("{")) continue
            val d = JSONObject(line)
            val objs = d.getJSONArray("objs")
            val obs = (0 until objs.length()).map { val o = objs.getJSONObject(it)
                EgoLearner.Obs(o.getInt("id"), o.getString("cls"), o.getDouble("x").toFloat(), o.getDouble("z").toFloat()) }
            learner.step(d.getDouble("t") / 1000.0, d.getDouble("yaw"), d.getDouble("speed").toFloat(), obs)
        }
        learner.flush()
        learner = EgoLearner(save)   // like restarting the app: weights and stats come back from disk
        println("after drive %2d: %.1f km learned, %d samples | path error: learned %.2f m, physics %.2f m".format(
            i + 1, learner.metersLearned / 1000, learner.samples, learner.errLearned, learner.errPhysics))
    }
}
