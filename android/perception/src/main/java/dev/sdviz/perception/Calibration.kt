package dev.sdviz.perception

import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import org.json.JSONObject
import java.io.File

/**
 * Camera + mount calibration. "90% of whether the viz looks real."
 *
 * Intrinsics are stored for a reference frame size and rescaled to whatever
 * resolution CameraX delivers. Defaults come from the phone's own lens specs
 * (focal length / sensor size); a checkerboard calibration overrides them.
 *
 * Stored at <files>/calibration.json so it survives reinstalls of the model.
 */
data class Calibration(
    val refW: Int = 1280,
    val refH: Int = 720,
    val fx: Float = 1000f,
    val fy: Float = 1000f,
    val cx: Float = 640f,
    val cy: Float = 360f,
    /** Camera height above the road, meters (tape measure, lens center to ground). */
    val camHeight: Float = 1.25f,
    /** Static pitch offset added to the gravity pitch (deg, + = looking down). Tune on a flat road. */
    val pitchOffsetDeg: Float = 0f,
    /** Lateral offset of the phone from the car's centerline (m, + = right). */
    val lateralOffset: Float = 0f,
    /** Distance from the camera back to the front bumper (m); used to place the ego car. */
    val camToBumper: Float = 1.9f,
) {
    fun scaledTo(w: Int, h: Int): Calibration {
        val sx = w / refW.toFloat()
        val sy = h / refH.toFloat()
        return copy(refW = w, refH = h, fx = fx * sx, fy = fy * sy, cx = cx * sx, cy = cy * sy)
    }

    fun toJson(): String = JSONObject().apply {
        put("refW", refW); put("refH", refH); put("fx", fx); put("fy", fy); put("cx", cx); put("cy", cy)
        put("camHeight", camHeight); put("pitchOffsetDeg", pitchOffsetDeg)
        put("lateralOffset", lateralOffset); put("camToBumper", camToBumper)
    }.toString(2)

    companion object {
        private const val FILE = "calibration.json"

        fun fromJson(s: String): Calibration {
            val j = JSONObject(s)
            val d = Calibration()
            fun f(k: String, def: Float) = j.optDouble(k, def.toDouble()).toFloat()
            return Calibration(
                j.optInt("refW", d.refW), j.optInt("refH", d.refH),
                f("fx", d.fx), f("fy", d.fy), f("cx", d.cx), f("cy", d.cy),
                f("camHeight", d.camHeight), f("pitchOffsetDeg", d.pitchOffsetDeg),
                f("lateralOffset", d.lateralOffset), f("camToBumper", d.camToBumper),
            )
        }

        fun load(ctx: Context): Calibration {
            val f = File(ctx.filesDir, FILE)
            return if (f.exists()) fromJson(f.readText()) else fromLensSpecs(ctx) ?: Calibration()
        }

        fun save(ctx: Context, c: Calibration) = File(ctx.filesDir, FILE).writeText(c.toJson())

        /**
         * Pinhole estimate from Camera2 lens specs for a 16:9 stream cropped from the sensor.
         * fx = focal_mm / sensor_width_mm * image_width. Good to a few percent; checkerboard is better.
         */
        fun fromLensSpecs(ctx: Context, w: Int = 1280, h: Int = 720): Calibration? = try {
            val cm = ctx.getSystemService(Context.CAMERA_SERVICE) as CameraManager
            val id = cm.cameraIdList.first {
                cm.getCameraCharacteristics(it).get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
            }
            val ch = cm.getCameraCharacteristics(id)
            val focal = ch.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)!!.first()
            val sensor = ch.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)!!
            // A 16:9 stream uses the full sensor width (4:3 sensor, cropped top/bottom).
            val fx = focal / sensor.width * w
            Calibration(refW = w, refH = h, fx = fx, fy = fx, cx = w / 2f, cy = h / 2f)
        } catch (e: Exception) {
            null
        }
    }
}
