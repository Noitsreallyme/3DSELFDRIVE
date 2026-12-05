package dev.sdviz.app

import android.Manifest
import androidx.annotation.OptIn
import android.content.pm.PackageManager
import android.hardware.camera2.CaptureRequest
import android.os.Bundle
import android.util.Size
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import java.util.concurrent.Executors

/**
 * Phase 3, 2D proof: camera -> our SDNet (NCNN, INT8) -> our tracker -> boxes with
 * traffic-light state colors drawn on the live preview. Proves the model on-device.
 */
class MainActivity : AppCompatActivity() {
    private lateinit var preview: PreviewView
    private lateinit var overlay: OverlayView
    private var detector: Detector? = null
    private lateinit var tracker: Tracker
    private val analysisExec = Executors.newSingleThreadExecutor()
    private var lastFrameNs = 0L
    private var fps = 0f

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val root = FrameLayout(this)
        preview = PreviewView(this).apply {
            scaleType = PreviewView.ScaleType.FIT_CENTER
            implementationMode = PreviewView.ImplementationMode.PERFORMANCE
        }
        overlay = OverlayView(this)
        val mp = ViewGroup.LayoutParams.MATCH_PARENT
        root.addView(preview, FrameLayout.LayoutParams(mp, mp))
        root.addView(overlay, FrameLayout.LayoutParams(mp, mp))
        setContentView(root)

        try {
            val det = Detector(assets)
            detector = det
            // All traffic-light states form one matching group so a light changing color keeps its ID.
            tracker = Tracker(group = { c -> if (det.names[c].startsWith("tl_")) -1 else c })
        } catch (e: Exception) {
            Toast.makeText(this, "Model missing: ${e.message}", Toast.LENGTH_LONG).show()
            tracker = Tracker(group = { it })
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            requestPermissions(arrayOf(Manifest.permission.CAMERA), 1)
        }
    }

    override fun onRequestPermissionsResult(code: Int, perms: Array<out String>, res: IntArray) {
        super.onRequestPermissionsResult(code, perms, res)
        if (res.firstOrNull() == PackageManager.PERMISSION_GRANTED) startCamera()
        else Toast.makeText(this, "Camera permission is required", Toast.LENGTH_LONG).show()
    }

    @OptIn(ExperimentalCamera2Interop::class)
    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            val selector169 = ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY)
                .setResolutionStrategy(ResolutionStrategy(Size(1280, 720), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER))
                .build()

            val previewUse = Preview.Builder().setResolutionSelector(selector169).build()
                .also { it.surfaceProvider = preview.surfaceProvider }

            val analysisBuilder = ImageAnalysis.Builder()
                .setResolutionSelector(selector169)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            // Driving: focus locked at infinity (no hunting), video-stable auto exposure.
            Camera2Interop.Extender(analysisBuilder)
                .setCaptureRequestOption(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
                .setCaptureRequestOption(CaptureRequest.LENS_FOCUS_DISTANCE, 0f)
                .setCaptureRequestOption(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF)
            val analysis = analysisBuilder.build()
            analysis.setAnalyzer(analysisExec) { image ->
                try {
                    val det = detector
                    if (det != null) {
                        val plane = image.planes[0]
                        val rot = image.imageInfo.rotationDegrees
                        val r = det.detect(plane.buffer, image.width, image.height, plane.rowStride, rot)
                        val tracks = tracker.step(r.dets)
                        val now = System.nanoTime()
                        if (lastFrameNs != 0L) fps = 0.9f * fps + 0.1f * (1e9f / (now - lastFrameNs))
                        lastFrameNs = now
                        val (fw, fh) = if (rot % 180 == 0) image.width to image.height else image.height to image.width
                        val hud = "%.0f fps · net %.0f ms · %s · %d objs".format(fps, r.inferMs, if (r.gpu) "GPU" else "CPU", tracks.size)
                        overlay.update(tracks, det.names, fw, fh, hud)
                    }
                } finally {
                    image.close()
                }
            }

            provider.unbindAll()
            provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, previewUse, analysis)
        }, ContextCompat.getMainExecutor(this))
    }

    override fun onDestroy() {
        super.onDestroy()
        analysisExec.shutdown()
    }
}
