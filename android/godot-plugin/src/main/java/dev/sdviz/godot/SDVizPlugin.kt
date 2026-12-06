package dev.sdviz.godot

import android.Manifest
import android.content.pm.PackageManager
import android.util.Log
import androidx.lifecycle.LifecycleOwner
import dev.sdviz.perception.Perception
import org.godotengine.godot.Godot
import org.godotengine.godot.plugin.GodotPlugin
import org.godotengine.godot.plugin.SignalInfo
import org.godotengine.godot.plugin.UsedByGodot
import java.util.concurrent.atomic.AtomicReference

/**
 * GDScript side (see godot/scripts/perception_source.gd):
 *
 *   var p = Engine.get_singleton("SDVizPerception")
 *   p.start()
 *   func _process(_d): var a: PackedFloat32Array = p.getLatest()   # SceneState.pack() layout
 *
 * Polling keeps all engine calls on Godot's own thread; the camera/NN run on a
 * background thread and only swap an atomic reference.
 */
class SDVizPlugin(godot: Godot) : GodotPlugin(godot) {
    private var perception: Perception? = null
    private val latest = AtomicReference(FloatArray(0))
    @Volatile private var frames = 0L
    private var pendingStart = false

    override fun getPluginName() = "SDVizPerception"

    override fun getPluginSignals(): Set<SignalInfo> = setOf(
        SignalInfo("perception_error", String::class.java),
        SignalInfo("perception_started"),
    )

    @UsedByGodot
    fun start(): Boolean {
        val act = activity ?: return false
        if (act.checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            pendingStart = true
            // camera is required; location is optional (GPS speed improves motion prediction)
            act.requestPermissions(arrayOf(Manifest.permission.CAMERA, Manifest.permission.ACCESS_FINE_LOCATION), REQ)
            return false
        }
        act.runOnUiThread {
            try {
                val p = perception ?: Perception(act) { s -> latest.set(s.pack()); frames++ }.also { perception = it }
                p.start(act as LifecycleOwner)
                emitSignal("perception_started")
            } catch (e: Exception) {
                Log.e(TAG, "start failed", e)
                emitSignal("perception_error", e.message ?: e.toString())
            }
        }
        return true
    }

    /** Latest packed SceneState (empty until the first frame). */
    @UsedByGodot
    fun getLatest(): FloatArray = latest.get()

    /** Increments once per processed camera frame; lets GDScript skip duplicate states. */
    @UsedByGodot
    fun getFrameCount(): Long = frames

    @UsedByGodot
    fun getClassNames(): Array<String> = perception?.names?.toTypedArray() ?: emptyArray()

    @UsedByGodot
    fun startRecording(): String = perception?.startRecording()?.absolutePath ?: ""

    @UsedByGodot
    fun stopRecording() { perception?.stopRecording() }

    /** Live calibration edits from an in-app settings panel. */
    @UsedByGodot
    fun setMount(camHeight: Float, pitchOffsetDeg: Float, lateralOffset: Float) {
        val p = perception ?: return
        val c = p.calibration
        // whatever the user changed by hand stops being self-calibrated (DEBUG > "Back to auto" undoes it)
        p.calibration = c.copy(camHeight = camHeight, pitchOffsetDeg = pitchOffsetDeg, lateralOffset = lateralOffset,
            autoHeight = c.autoHeight && kotlin.math.abs(camHeight - c.camHeight) < 0.005f,
            autoPitch = c.autoPitch && kotlin.math.abs(pitchOffsetDeg - c.pitchOffsetDeg) < 0.05f)
    }

    /**
     * "Park X m behind a car": with a car straight ahead at a tape-measured distance (camera to its
     * rear bumper), solve and save the pitch offset. Returns the new offset (deg), or NaN if no car
     * is straight ahead right now (or the answer is implausible, > 15 deg).
     */
    @UsedByGodot
    fun calibrateDistance(distance: Float): Float = perception?.calibrateDistance(distance) ?: Float.NaN

    /** Self-calibration status as JSON (height, pitch offset, uncertainties, samples, auto flags). */
    @UsedByGodot
    fun getAutoCalibration(): String = perception?.autoStatus() ?: ""

    /** Turn self-calibration back on for height and/or pitch after a manual setting. */
    @UsedByGodot
    fun setAutoCalibration(height: Boolean, pitch: Boolean) { perception?.setAuto(height, pitch) }

    /** comma.ai openpilot model on/off (DEBUG menu). */
    @UsedByGodot
    fun setOpenpilot(on: Boolean) { perception?.openpilot?.enabled = on }

    /** Max runs per second for the openpilot model (it's the heaviest net; lower = cooler phone). */
    @UsedByGodot
    fun setOpenpilotRate(hz: Float) { perception?.openpilot?.minInterval = 1.0 / hz.coerceIn(0.5f, 20f) }

    /** Lane model on/off (DEBUG menu). */
    @UsedByGodot
    fun setLanes(on: Boolean) { perception?.lanesEnabled = on }

    /** Current calibration as JSON (focal, principal point, height, pitch offset, focal source). */
    @UsedByGodot
    fun getCalibration(): String = perception?.calibration?.toJson() ?: ""

    override fun onMainRequestPermissionsResult(requestCode: Int, permissions: Array<out String>?, grantResults: IntArray?) {
        if (requestCode == REQ && pendingStart) {
            pendingStart = false
            if (grantResults?.firstOrNull() == PackageManager.PERMISSION_GRANTED) start()
            else emitSignal("perception_error", "camera permission denied")
        }
    }

    override fun onMainDestroy() {
        perception?.stop()
    }

    companion object {
        private const val TAG = "SDVizPlugin"
        private const val REQ = 4711
    }
}
