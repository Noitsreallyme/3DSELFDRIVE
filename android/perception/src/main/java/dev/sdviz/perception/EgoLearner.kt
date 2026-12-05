package dev.sdviz.perception

import java.io.File
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * Learns how YOU drive, on the phone, while you drive. No setup: mount it, drive.
 *
 * Every frame it predicts our own path for the next 0.5..3 s (that is the blue ribbon). Three
 * seconds later it knows where we really went (speed + gyro yaw, integrated), so every moment
 * of driving becomes a free training example. A small network of ours (random init) is trained
 * on those examples in the background, continuously, and saved so it keeps improving drive
 * after drive.
 *
 * Prediction = physics (keep speed and turn rate) + learned correction from context:
 *   our speed, acceleration, turn rate and its recent history; the car ahead in our lane
 *   (distance, closing speed); a red / yellow / green light ahead; a stop sign; a person in our path.
 * So it picks up your habits: how early you brake for a red light or a slowing car, how hard
 * you accelerate on green, how you take turns.
 *
 * Honest scoring: each prediction is scored BEFORE the network trains on it (error of the
 * learned path vs physics alone), so the shown improvement is on driving it hadn't seen.
 *
 * Pure Kotlin (no Android imports): android/hosttest/ego runs it on recorded / simulated drives.
 */
class EgoLearner(private val saveFile: File? = null, seed: Int = 1) {
    companion object {
        val H = doubleArrayOf(0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
        const val NF = 19
        const val NO = 12
        const val HID = 48
        const val OUT_SCALE = 5.0     // meters per unit of network output
        const val BUFFER = 20000
        const val BATCH = 32
        const val LR = 1e-3
        val VEHICLES = setOf("car", "truck", "bus", "motorcycle", "bicycle")

        /** physics prior: constant speed v and yaw rate w (rad/s, + left) -> (x right, z forward) */
        fun physics(v: Double, w: Double): DoubleArray {
            val out = DoubleArray(NO)
            for (k in H.indices) {
                val t = H[k]
                if (abs(w) < 1e-3) { out[2 * k] = 0.0; out[2 * k + 1] = v * t }
                else { out[2 * k] = -v / w * (1 - cos(w * t)); out[2 * k + 1] = v / w * sin(w * t) }
            }
            return out
        }
    }

    class Obs(val id: Int, val cls: String, val x: Float, val z: Float)
    class Output(val path: FloatArray /* x,z ego frame at H */, val learnedPath: Boolean)

    // ---- network: NF -> HID -> HID -> NO, ReLU, Adam ----
    private val rnd = Random(seed)
    private val shapes = arrayOf(intArrayOf(HID, NF), intArrayOf(HID, HID), intArrayOf(NO, HID))
    private val W = Array(3) { l -> DoubleArray(shapes[l][0] * shapes[l][1]) { (rnd.nextDouble() * 2 - 1) * sqrt(6.0 / (shapes[l][0] + shapes[l][1])) } }
    private val B = Array(3) { l -> DoubleArray(shapes[l][0]) }
    private val mW = Array(3) { DoubleArray(W[it].size) }; private val vW = Array(3) { DoubleArray(W[it].size) }
    private val mB = Array(3) { DoubleArray(B[it].size) }; private val vB = Array(3) { DoubleArray(B[it].size) }
    private var adamT = 0

    // ---- state ----
    private var ex = 0.0; private var ez = 0.0; private var tLast = -1.0
    private val poses = ArrayDeque<DoubleArray>()        // (t, X, Z, psi, v)
    private val pending = ArrayDeque<Triple<Double, DoubleArray, DoubleArray>>() // (t, features, physics)
    private val bufX = ArrayList<DoubleArray>(); private val bufP = ArrayList<DoubleArray>(); private val bufY = ArrayList<DoubleArray>()
    private var bufPos = 0
    private val leadHist = ArrayDeque<Triple<Double, Int, Double>>() // (t, id, dist)

    /** learning stats (persisted) */
    var metersLearned = 0.0; private set
    var samples = 0L; private set
    var errLearned = Double.NaN; private set   // EMA of mean path error (m), scored before training
    var errPhysics = Double.NaN; private set
    private var sinceSave = 0.0

    // after ALL property initializers, or they would overwrite what load() restored
    init {
        W[2].fill(0.0) // starts as pure physics; learns the correction
        saveFile?.let { if (it.exists()) runCatching { load(it.readText()) } }
    }

    fun step(t: Double, psi: Double, speed: Float, objs: List<Obs>): Output {
        // pose (our odometry): speed along heading + gyro yaw
        val v = max(speed.toDouble(), 0.0)
        if (tLast >= 0) {
            val dt = min(t - tLast, 0.5)
            if (dt > 0) { ex += -sin(psi) * v * dt; ez += cos(psi) * v * dt; metersLearned += v * dt; sinceSave += dt }
        }
        tLast = t
        poses.addLast(doubleArrayOf(t, ex, ez, psi, v))
        while (poses.isNotEmpty() && t - poses.first()[0] > H.last() + 2.0) poses.removeFirst()

        val f = features(t, v, objs)
        val w = f[2] / 5.0
        val phys = physics(v, w)
        if (speed >= 0) pending.addLast(Triple(t, f, phys))
        harvest(t)
        if (sinceSave > 60.0) { sinceSave = 0.0; flush() }

        val out = forward(f, null)
        val p = FloatArray(NO) { (phys[it] + out[it] * OUT_SCALE).toFloat() }
        return Output(p, adamT > 0)
    }

    /** Futures that have arrived become training examples: score first, then learn. */
    private fun harvest(t: Double) {
        while (pending.isNotEmpty() && t - pending.first().first >= H.last() + 0.05) {
            val (t0, f, phys) = pending.removeFirst()
            val p0 = poseAt(t0) ?: continue
            val y = DoubleArray(NO)
            var ok = true
            for (k in H.indices) {
                val pk = poseAt(t0 + H[k]) ?: run { ok = false; null } ?: break
                // future position in the ego frame at t0
                val dx = pk[1] - p0[1]; val dz = pk[2] - p0[2]; val c = cos(-p0[3]); val s = sin(-p0[3])
                y[2 * k] = dx * c - dz * s; y[2 * k + 1] = dx * s + dz * c
            }
            if (!ok) continue
            // prequential score (before training on it)
            val pred = forward(f, null)
            var eL = 0.0; var eP = 0.0
            for (k in H.indices) {
                eL += hypot(phys[2 * k] + pred[2 * k] * OUT_SCALE - y[2 * k], phys[2 * k + 1] + pred[2 * k + 1] * OUT_SCALE - y[2 * k + 1])
                eP += hypot(phys[2 * k] - y[2 * k], phys[2 * k + 1] - y[2 * k + 1])
            }
            eL /= H.size; eP /= H.size
            errLearned = if (errLearned.isNaN()) eL else errLearned + 0.002 * (eL - errLearned)
            errPhysics = if (errPhysics.isNaN()) eP else errPhysics + 0.002 * (eP - errPhysics)
            addSample(f, phys, y)
            samples++
            if (samples % 4 == 0L) trainStep()
        }
    }

    private fun poseAt(t: Double): DoubleArray? {
        if (poses.isEmpty() || t < poses.first()[0] - 1e-6 || t > poses.last()[0] + 1e-6) return null
        for (i in 1 until poses.size) {
            val b = poses[i]
            if (b[0] >= t) {
                val a = poses[i - 1]
                if (b[0] - a[0] > 0.6) return null
                val u = if (b[0] > a[0]) (t - a[0]) / (b[0] - a[0]) else 0.0
                return doubleArrayOf(t, a[1] + u * (b[1] - a[1]), a[2] + u * (b[2] - a[2]), a[3] + u * (b[3] - a[3]))
            }
        }
        return poses.last()
    }

    private fun addSample(f: DoubleArray, p: DoubleArray, y: DoubleArray) {
        if (bufX.size < BUFFER) { bufX.add(f); bufP.add(p); bufY.add(y) }
        else { bufX[bufPos] = f; bufP[bufPos] = p; bufY[bufPos] = y; bufPos = (bufPos + 1) % BUFFER }
    }

    // ---- context features ----
    private fun features(t: Double, v: Double, objs: List<Obs>): DoubleArray {
        val f = DoubleArray(NF)
        val pNow = poses.last()
        fun psiAgo(dt: Double): Double? = poseAt(t - dt)?.get(3)
        fun vAgo(dt: Double): Double? = poseAt(t - dt)?.let { a -> poses.firstOrNull { it[0] >= a[0] - 1e-6 }?.get(4) }
        val yawRate = psiAgo(0.25)?.let { (pNow[3] - it) / 0.25 } ?: 0.0
        f[0] = v / 10.0
        f[1] = (vAgo(1.0)?.let { (v - it) / 1.0 } ?: 0.0) / 3.0
        f[2] = yawRate * 5.0
        for (k in 1..4) {
            val a = psiAgo(0.25 * k); val b = psiAgo(0.25 * (k + 1))
            f[2 + k] = if (a != null && b != null) (a - b) / 0.25 * 5.0 else f[2]
        }
        // car ahead in our lane
        val lead = objs.filter { it.cls in VEHICLES && abs(it.x) < 1.6f && it.z > 0f }.minByOrNull { it.z }
        if (lead != null) {
            leadHist.addLast(Triple(t, lead.id, lead.z.toDouble()))
            f[7] = 1.0; f[8] = lead.z / 30.0
            val old = leadHist.firstOrNull { it.second == lead.id && t - it.first <= 0.6 }
            f[9] = if (old != null && t - old.first > 0.2) (old.third - lead.z) / (t - old.first) / 10.0 else 0.0
        } else f[8] = 1.5
        while (leadHist.isNotEmpty() && t - leadHist.first().first > 0.6) leadHist.removeFirst()
        // lights / stop sign / people
        val light = objs.filter { it.cls.startsWith("tl_") && abs(it.x) < 8f && it.z in 0f..90f }.minByOrNull { it.z }
        if (light != null) {
            when (light.cls) {
                "tl_red", "tl_yellow" -> { f[10] = 1.0; f[11] = light.z / 50.0 }
                "tl_green" -> { f[12] = 1.0; f[11] = light.z / 50.0 }
            }
        } else f[11] = 2.0
        val stop = objs.filter { it.cls == "stop_sign" && abs(it.x) < 10f && it.z in 0f..80f }.minByOrNull { it.z }
        if (stop != null) { f[13] = 1.0; f[14] = stop.z / 50.0 } else f[14] = 2.0
        val person = objs.filter { it.cls == "person" && abs(it.x) < 2.5f && it.z in 0f..60f }.minByOrNull { it.z }
        if (person != null) { f[15] = 1.0; f[16] = person.z / 30.0 } else f[16] = 2.0
        f[17] = v * v / 100.0
        f[18] = 1.0
        return f
    }

    // ---- MLP ----
    /** acts (if non-null) receives [h1, h2] for backprop. */
    private fun forward(x: DoubleArray, acts: Array<DoubleArray>?): DoubleArray {
        var h = x
        for (l in 0..2) {
            val (no, ni) = shapes[l].let { Pair(it[0], it[1]) }
            val o = DoubleArray(no)
            for (r in 0 until no) {
                var s = B[l][r]; val off = r * ni
                for (c in 0 until ni) s += W[l][off + c] * h[c]
                o[r] = if (l < 2) max(0.0, s) else s
            }
            if (l < 2) acts?.set(l, o)
            h = o
        }
        return h
    }

    private fun trainStep() {
        val n = bufX.size
        if (n < 256) return
        val gW = Array(3) { DoubleArray(W[it].size) }; val gB = Array(3) { DoubleArray(B[it].size) }
        val acts = arrayOf(DoubleArray(HID), DoubleArray(HID))
        repeat(BATCH) {
            val i = rnd.nextInt(n)
            val x = bufX[i]
            val out = forward(x, acts)
            // Huber(1 m) on the residual target, in network units
            var d = DoubleArray(NO) { k ->
                val e = (bufP[i][k] + out[k] * OUT_SCALE - bufY[i][k])
                (if (abs(e) < 1.0) e else if (e > 0) 1.0 else -1.0) * OUT_SCALE / BATCH
            }
            val ins = arrayOf(x, acts[0], acts[1])
            for (l in 2 downTo 0) {
                val ni = shapes[l][1]
                val inp = ins[l]
                for (r in d.indices) { gB[l][r] += d[r]; val off = r * ni; for (c in 0 until ni) gW[l][off + c] += d[r] * inp[c] }
                if (l > 0) {
                    val nd = DoubleArray(ni)
                    for (r in d.indices) { val off = r * ni; for (c in 0 until ni) nd[c] += W[l][off + c] * d[r] }
                    for (c in 0 until ni) if (inp[c] <= 0.0) nd[c] = 0.0
                    d = nd
                }
            }
        }
        adamT++
        val b1 = 0.9; val b2 = 0.999; val c1 = 1 - Math.pow(b1, adamT.toDouble()); val c2 = 1 - Math.pow(b2, adamT.toDouble())
        for (l in 0..2) {
            for (j in W[l].indices) {
                val g = gW[l][j] + 1e-5 * W[l][j]
                mW[l][j] = b1 * mW[l][j] + (1 - b1) * g; vW[l][j] = b2 * vW[l][j] + (1 - b2) * g * g
                W[l][j] -= LR * (mW[l][j] / c1) / (sqrt(vW[l][j] / c2) + 1e-8)
            }
            for (j in B[l].indices) {
                val g = gB[l][j]
                mB[l][j] = b1 * mB[l][j] + (1 - b1) * g; vB[l][j] = b2 * vB[l][j] + (1 - b2) * g * g
                B[l][j] -= LR * (mB[l][j] / c1) / (sqrt(vB[l][j] / c2) + 1e-8)
            }
        }
    }

    // ---- persistence (plain text, no JSON dependency) ----
    fun save(): String = buildString {
        append("sdviz-ego 1\n")
        append("$adamT $metersLearned $samples $errLearned $errPhysics\n")
        for (arr in W + B + mW + vW + mB + vB) { append(arr.joinToString(" ")); append('\n') }
    }

    private fun load(s: String) {
        val lines = s.split('\n')
        require(lines[0] == "sdviz-ego 1")
        val h = lines[1].split(' ')
        adamT = h[0].toInt(); metersLearned = h[1].toDouble(); samples = h[2].toLong()
        errLearned = h[3].toDouble(); errPhysics = h[4].toDouble()
        val all = W + B + mW + vW + mB + vB
        for ((i, arr) in all.withIndex()) {
            val v = lines[2 + i].split(' ').map { it.toDouble() }
            require(v.size == arr.size)
            for (j in arr.indices) arr[j] = v[j]
        }
    }

    fun flush() { saveFile?.let { runCatching { it.writeText(save()) } } }
}
