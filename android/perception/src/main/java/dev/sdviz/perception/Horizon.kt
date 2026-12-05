package dev.sdviz.perception

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.view.Surface
import kotlin.math.asin
import kotlin.math.atan2
import kotlin.math.sqrt

/**
 * Camera pitch and roll from the gravity sensor. Pitch/roll drift corrupts every
 * distance, so we read them live instead of assuming a perfectly level mount.
 *
 * Conventions: pitch > 0 = camera looking down; roll > 0 = image rotated clockwise.
 * Android gravity readings point *up* (flat on a table: (0, 0, +9.81)).
 * The back camera looks along device -Z.
 *
 * Also our yaw (heading change, + = turned left) for motion prediction: the gyroscope's rotation
 * rate projected on the gravity direction, integrated. That is mount-independent: however the
 * phone sits, only rotation about "up" counts. Drifts slowly; prediction only needs a few seconds.
 */
class Horizon(ctx: Context, private val displayRotation: () -> Int) : SensorEventListener {
    private val sm = ctx.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val g = FloatArray(3)
    @Volatile var pitchRad = 0f; private set
    @Volatile var rollRad = 0f; private set
    @Volatile var valid = false; private set
    @Volatile var yawRad = 0.0; private set
    @Volatile var hasGyro = false; private set
    private var gyroNs = 0L

    fun start() {
        sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE)?.let {
            hasGyro = true
            sm.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME)
        }
        val s = sm.getDefaultSensor(Sensor.TYPE_GRAVITY) ?: sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER) ?: return
        sm.registerListener(this, s, SensorManager.SENSOR_DELAY_GAME)
    }

    fun stop() = sm.unregisterListener(this)

    override fun onSensorChanged(e: SensorEvent) {
        if (e.sensor.type == Sensor.TYPE_GYROSCOPE) {
            val n = sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2])
            if (gyroNs != 0L && n > 1f) {
                val dt = (e.timestamp - gyroNs) * 1e-9
                if (dt in 0.0..0.2) yawRad += dt * (e.values[0] * g[0] + e.values[1] * g[1] + e.values[2] * g[2]) / n
            }
            gyroNs = e.timestamp
            return
        }
        // Low-pass: accelerometer fallback is noisy under braking/bumps.
        val a = if (e.sensor.type == Sensor.TYPE_GRAVITY) 0.3f else 0.05f
        for (i in 0..2) g[i] += a * (e.values[i] - g[i])
        val n = sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2])
        if (n < 1f) return
        pitchRad = asin((g[2] / n).coerceIn(-1f, 1f))
        // "Down" (= -g) expressed in screen axes (right, down) for the current display rotation.
        val (right, down) = when (displayRotation()) {
            Surface.ROTATION_90 -> Pair(g[1], g[0])      // device top points to screen-left
            Surface.ROTATION_270 -> Pair(-g[1], -g[0])   // device top points to screen-right
            Surface.ROTATION_180 -> Pair(g[0], -g[1])
            else -> Pair(-g[0], g[1])
        }
        rollRad = atan2(right, down)
        valid = true
    }

    override fun onAccuracyChanged(s: Sensor?, a: Int) {}
}
