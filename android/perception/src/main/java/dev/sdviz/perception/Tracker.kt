package dev.sdviz.perception

/**
 * Our tracker: constant-velocity boxes + greedy IoU matching, ByteTrack-style
 * two-pass association (confident detections first, then weak ones to keep
 * existing tracks alive). Gives stable IDs for the 3D scene and kills flicker.
 *
 * Traffic-light state (red/yellow/green/off) is a *vote* over recent frames,
 * so one bad frame can't flip a light. Vehicles/people keep their class too.
 */
class Track(
    val id: Int,
    var x1: Float, var y1: Float, var x2: Float, var y2: Float,
    var cls: Int, var score: Float,
) {
    var vx1 = 0f; var vy1 = 0f; var vx2 = 0f; var vy2 = 0f
    var hits = 1
    var misses = 0
    val confirmed get() = hits >= 3
    private val votes = HashMap<Int, Float>()
    /** smoothed observed yaw (as a unit vector, so it averages across +-180) and size ratios; NaN = no 3D */
    var aSin = Float.NaN; var aCos = Float.NaN
    var dl = Float.NaN; var dw = Float.NaN; var dh = Float.NaN
    val alpha get() = if (aSin.isNaN()) Float.NaN else kotlin.math.atan2(aSin, aCos)

    fun update3d(d: Det) {
        if (d.alpha.isNaN()) return
        val s = kotlin.math.sin(d.alpha); val c = kotlin.math.cos(d.alpha)
        if (aSin.isNaN()) { aSin = s; aCos = c; dl = d.dl; dw = d.dw; dh = d.dh; return }
        val k = 0.25f
        aSin += k * (s - aSin); aCos += k * (c - aCos)
        dl += k * (d.dl - dl); dw += k * (d.dw - dw); dh += k * (d.dh - dh)
    }

    fun predict() {
        x1 += vx1; y1 += vy1; x2 += vx2; y2 += vy2
        vx1 *= 0.9f; vy1 *= 0.9f; vx2 *= 0.9f; vy2 *= 0.9f // damp so lost tracks don't fly off
    }

    fun update(d: Det, a: Float = 0.6f) {
        val nx1 = x1 + a * (d.x1 - x1); val ny1 = y1 + a * (d.y1 - y1)
        val nx2 = x2 + a * (d.x2 - x2); val ny2 = y2 + a * (d.y2 - y2)
        vx1 = 0.5f * vx1 + 0.5f * (nx1 - x1); vy1 = 0.5f * vy1 + 0.5f * (ny1 - y1)
        vx2 = 0.5f * vx2 + 0.5f * (nx2 - x2); vy2 = 0.5f * vy2 + 0.5f * (ny2 - y2)
        x1 = nx1; y1 = ny1; x2 = nx2; y2 = ny2
        score = d.score
        hits++
        misses = 0
        for (k in votes.keys.toList()) votes[k] = votes[k]!! * 0.8f
        votes[d.cls] = (votes[d.cls] ?: 0f) + d.score
        cls = votes.maxByOrNull { it.value }!!.key
        update3d(d)
    }
}

class Tracker(
    private val group: (Int) -> Int, // which classes may match each other (all TL states = one group)
    private val highConf: Float = 0.45f,
    private val iouMatch: Float = 0.3f,
    private val maxMisses: Int = 8,
) {
    private val tracks = ArrayList<Track>()
    private var nextId = 1

    fun step(dets: List<Det>): List<Track> {
        tracks.forEach { it.predict() }
        val unmatched = tracks.toMutableSet()
        val (high, low) = dets.partition { it.score >= highConf }
        val newbies = ArrayList<Det>()
        for ((pass, ds) in listOf(high, low).withIndex()) {
            // greedy by IoU, best pairs first
            val pairs = ArrayList<Triple<Float, Track, Det>>()
            for (d in ds) for (t in unmatched) {
                if (group(t.cls) != group(d.cls)) continue
                val iou = iou(t, d)
                if (iou >= iouMatch) pairs.add(Triple(iou, t, d))
            }
            pairs.sortByDescending { it.first }
            val usedD = HashSet<Det>()
            for ((_, t, d) in pairs) {
                if (t !in unmatched || d in usedD) continue
                t.update(d); unmatched.remove(t); usedD.add(d)
            }
            if (pass == 0) newbies += ds.filter { it !in usedD }
        }
        for (t in unmatched) t.misses++
        tracks.removeAll { it.misses > maxMisses || (!it.confirmed && it.misses > 1) }
        for (d in newbies) tracks.add(Track(nextId++, d.x1, d.y1, d.x2, d.y2, d.cls, d.score).also { it.update3d(d) })
        return tracks.filter { it.confirmed && it.misses <= 2 }
    }

    private fun iou(t: Track, d: Det): Float {
        val ix = maxOf(0f, minOf(t.x2, d.x2) - maxOf(t.x1, d.x1))
        val iy = maxOf(0f, minOf(t.y2, d.y2) - maxOf(t.y1, d.y1))
        val inter = ix * iy
        val u = (t.x2 - t.x1) * (t.y2 - t.y1) + (d.x2 - d.x1) * (d.y2 - d.y1) - inter
        return if (u > 0) inter / u else 0f
    }
}
