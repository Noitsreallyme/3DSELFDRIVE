package dev.sdviz.perception

import android.graphics.Bitmap
import android.graphics.Matrix
import java.io.File
import java.io.FileOutputStream
import java.io.FileWriter
import java.nio.ByteBuffer
import java.util.concurrent.Executors

/**
 * Records drives with no button presses, so the phone learns from every drive.
 *
 * Starts when we've been moving (> 3 m/s) for 3 s; stops after 2 min stopped or 1 min without
 * a speed. Each drive is a folder drives/drive_<ms>/ with drive.jsonl (one line per frame: our
 * speed, yaw, GPS fix, detections, predicted path...) and frames/<ms>.jpg, small camera snapshots
 * at 2 per second (640 px) for training a stronger path model later on the pod.
 * Storage cap (default 5 GB): the oldest drives are deleted first. Everything stays on the phone.
 */
class DriveRecorder(private val dir: File, var capBytes: Long = 5L shl 30, var saveFrames: Boolean = true) {
    private var writer: FileWriter? = null
    private var driveDir: File? = null
    var manual = false; private set
    private var movingSince = -1.0
    private var stillSince = -1.0
    private var lastFrameT = -1.0
    private val io = Executors.newSingleThreadExecutor()
    val recording get() = writer != null

    fun start(isManual: Boolean = false): File {
        stop()
        val d = File(dir, "drive_${System.currentTimeMillis()}").apply { mkdirs() }
        if (saveFrames) File(d, "frames").mkdirs()
        driveDir = d
        writer = FileWriter(File(d, "drive.jsonl"))
        manual = isManual
        io.execute { enforceCap() }
        return d
    }

    fun stop() {
        writer?.close(); writer = null; driveDir = null; manual = false
    }

    /** Automatic start/stop from our speed (m/s, < 0 unknown). */
    fun auto(t: Double, speed: Float) {
        if (manual) return
        if (speed > 3f) { if (movingSince < 0) movingSince = t; stillSince = -1.0 } else movingSince = -1.0
        if (speed in 0f..0.5f || speed < 0f) { if (stillSince < 0) stillSince = t } else stillSince = -1.0
        if (!recording && movingSince >= 0 && t - movingSince >= 3.0) start()
        val limit = if (speed < 0f) 60.0 else 120.0
        if (recording && stillSince >= 0 && t - stillSince > limit) stop()
    }

    fun line(json: String) { writer?.let { it.write(json); it.write("\n") } }

    /** Maybe save a snapshot of this RGBA frame (2 per second). Copies the pixels; encodes off-thread. */
    fun frame(t: Double, wallMs: Long, buf: ByteBuffer, w: Int, h: Int, rowStride: Int, rotation: Int) {
        val d = driveDir ?: return
        if (!saveFrames || t - lastFrameT < 0.5) return
        lastFrameT = t
        val px = ByteArray(w * h * 4)
        val dup = buf.duplicate()
        for (y in 0 until h) { dup.position(y * rowStride); dup.get(px, y * w * 4, w * 4) }
        io.execute {
            try {
                val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
                bmp.copyPixelsFromBuffer(ByteBuffer.wrap(px))
                val s = 640f / maxOf(w, h)
                val m = Matrix().apply { postScale(s, s); postRotate(rotation.toFloat()) }
                val small = Bitmap.createBitmap(bmp, 0, 0, w, h, m, true)
                FileOutputStream(File(d, "frames/$wallMs.jpg")).use { small.compress(Bitmap.CompressFormat.JPEG, 80, it) }
                bmp.recycle(); small.recycle()
            } catch (_: Exception) { }
        }
    }

    /** Delete the oldest drives until everything fits under the cap. */
    private fun enforceCap() {
        val drives = (dir.listFiles() ?: return).filter { it.isDirectory && it.name.startsWith("drive_") }.sortedBy { it.name }
        var total = drives.sumOf { size(it) }
        for (d in drives) {
            if (total <= capBytes || d == driveDir) break
            total -= size(d)
            d.deleteRecursively()
        }
    }

    private fun size(f: File): Long = if (f.isDirectory) (f.listFiles() ?: emptyArray()).sumOf { size(it) } else f.length()
}
