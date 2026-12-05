package dev.sdviz.perception

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.os.Looper
import android.os.SystemClock

/**
 * Our own speed (m/s), for motion prediction. Two sources:
 *  1. GPS speed, when the app has location permission (it never asks by itself: the host app does).
 *  2. Otherwise from parked things we track (lights, signs, cones): they approach at our speed.
 * < 0 = unknown (prediction then falls back to relative motion).
 */
class Odometry(private val ctx: Context) : LocationListener {
    private val lm = ctx.getSystemService(Context.LOCATION_SERVICE) as LocationManager
    @Volatile private var gpsSpeed = -1f
    /** last GPS fix (for the drive log): lat, lon, bearing deg (NaN unknown), horizontal accuracy m */
    @Volatile var fix: DoubleArray? = null; private set
    @Volatile private var gpsAtMs = 0L
    private var visSpeed = -1f
    private var visAtMs = 0L
    private val lastZ = HashMap<Int, DoubleArray>() // id -> (t, z)

    @SuppressLint("MissingPermission")
    fun start() {
        if (ctx.checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) != PackageManager.PERMISSION_GRANTED) return
        try {
            lm.requestLocationUpdates(LocationManager.GPS_PROVIDER, 200L, 0f, this, Looper.getMainLooper())
        } catch (_: Exception) { }
    }

    fun stop() = try { lm.removeUpdates(this) } catch (_: Exception) { }

    override fun onLocationChanged(l: Location) {
        if (l.hasSpeed()) { gpsSpeed = l.speed; gpsAtMs = SystemClock.elapsedRealtime() }
        fix = doubleArrayOf(l.latitude, l.longitude, if (l.hasBearing()) l.bearing.toDouble() else Double.NaN,
            if (l.hasAccuracy()) l.accuracy.toDouble() else Double.NaN)
    }

    /** Feed the static objects of a frame: (track id, raw distance z). */
    fun observeStatic(t: Double, objs: List<Pair<Int, Float>>) {
        val samples = ArrayList<Float>()
        val seen = HashSet<Int>()
        for ((id, z) in objs) {
            seen += id
            lastZ[id]?.let { p ->
                val dt = t - p[0]
                if (dt in 0.05..1.0 && z < 60f) samples += ((p[1] - z) / dt).toFloat()
            }
            lastZ[id] = doubleArrayOf(t, z.toDouble())
        }
        lastZ.keys.retainAll(seen)
        if (samples.isNotEmpty()) {
            samples.sort()
            val v = samples[samples.size / 2].coerceIn(0f, 70f)
            visSpeed = if (visSpeed < 0) v else visSpeed + 0.2f * (v - visSpeed)
            visAtMs = SystemClock.elapsedRealtime()
        }
    }

    val speed: Float get() {
        val now = SystemClock.elapsedRealtime()
        return when {
            gpsSpeed >= 0 && now - gpsAtMs < 3000 -> gpsSpeed
            visSpeed >= 0 && now - visAtMs < 4000 -> visSpeed
            else -> -1f
        }
    }
}
