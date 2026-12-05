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
 */
class Horizon(ctx: Context, private val displayRotation: () -> Int) : SensorEventListener {
    private val sm = ctx.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val g = FloatArray(3)
    @Volatile var pitchRad = 0f; private set
    @Volatile var rollRad = 0f; private set
    @Volatile var valid = false; private set

    fun start() {
        val s = sm.getDefaultSensor(Sensor.TYPE_GRAVITY) ?: sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER) ?: return
        sm.registerListener(this, s, SensorManager.SENSOR_DELAY_GAME)
    }

    fun stop() = sm.unregisterListener(this)

    override fun onSensorChanged(e: SensorEvent) {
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
