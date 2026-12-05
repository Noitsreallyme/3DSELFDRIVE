package dev.sdviz.app

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Color
import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import dev.sdviz.perception.Perception

/**
 * Phases 3-4 debug app: live camera + tracked 2D boxes with distances, and a
 * bird's-eye wireframe of the 3D lift. The Godot app is the pretty one; this is
 * the one you calibrate and verify distances with.
 */
class MainActivity : AppCompatActivity() {
    private lateinit var preview: PreviewView
    private lateinit var overlay: OverlayView
    private lateinit var bev: BevView
    private var perception: Perception? = null
    private var recording = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val mp = ViewGroup.LayoutParams.MATCH_PARENT
        val root = FrameLayout(this)
        preview = PreviewView(this).apply {
            scaleType = PreviewView.ScaleType.FIT_CENTER
            implementationMode = PreviewView.ImplementationMode.PERFORMANCE
        }
        overlay = OverlayView(this)
        bev = BevView(this)
        root.addView(preview, FrameLayout.LayoutParams(mp, mp))
        root.addView(overlay, FrameLayout.LayoutParams(mp, mp))
        root.addView(bev, FrameLayout.LayoutParams(dp(220), dp(300), Gravity.END or Gravity.BOTTOM).apply { setMargins(0, 0, dp(12), dp(12)) })

        val bar = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        val rec = Button(this).apply { text = "Record" }
        rec.setOnClickListener {
            val p = perception ?: return@setOnClickListener
            recording = !recording
            if (recording) {
                val f = p.startRecording()
                rec.text = "Stop"; rec.setTextColor(Color.RED)
                Toast.makeText(this, "Recording to ${f.name}", Toast.LENGTH_SHORT).show()
            } else {
                p.stopRecording(); rec.text = "Record"; rec.setTextColor(Color.BLACK)
            }
        }
        val bevToggle = Button(this).apply { text = "BEV" }
        bevToggle.setOnClickListener { bev.visibility = if (bev.visibility == View.VISIBLE) View.GONE else View.VISIBLE }
        bar.addView(rec); bar.addView(bevToggle)
        root.addView(bar, FrameLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.START or Gravity.BOTTOM))
        setContentView(root)

        perception = try {
            Perception(this) { s -> overlay.update(s); bev.update(s) }
        } catch (e: Exception) {
            Toast.makeText(this, "Model missing: ${e.message}", Toast.LENGTH_LONG).show()
            null
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) startCamera()
        // camera is required; location is optional (GPS speed improves motion prediction)
        else requestPermissions(arrayOf(Manifest.permission.CAMERA, Manifest.permission.ACCESS_FINE_LOCATION), 1)
    }

    override fun onRequestPermissionsResult(code: Int, perms: Array<out String>, res: IntArray) {
        super.onRequestPermissionsResult(code, perms, res)
        if (res.firstOrNull() == PackageManager.PERMISSION_GRANTED) startCamera()
        else Toast.makeText(this, "Camera permission is required", Toast.LENGTH_LONG).show()
    }

    private fun startCamera() {
        val p = perception ?: return
        // Same 16:9 aspect as the analysis stream, so box coordinates line up with the preview.
        val sel = ResolutionSelector.Builder()
            .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY).build()
        val pv = Preview.Builder().setResolutionSelector(sel).build().also { it.surfaceProvider = preview.surfaceProvider }
        p.start(this, pv)
    }

    override fun onDestroy() {
        super.onDestroy()
        perception?.stop()
    }

    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()
}
