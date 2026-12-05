package dev.sdviz.app

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import dev.sdviz.perception.Object3D
import dev.sdviz.perception.SceneState

fun colorFor(name: String): Int = when (name) {
    "tl_red" -> Color.rgb(255, 50, 50)
    "tl_yellow" -> Color.rgb(255, 200, 0)
    "tl_green" -> Color.rgb(40, 230, 90)
    "tl_off" -> Color.GRAY
    "stop_sign" -> Color.rgb(220, 0, 0)
    "cone" -> Color.rgb(255, 120, 0)
    "person", "bicycle", "motorcycle" -> Color.rgb(255, 80, 200)
    else -> Color.rgb(80, 170, 255) // vehicles
}

/** Phase 3: tracked boxes over the camera preview (FIT_CENTER mapping), labeled with distance. */
class OverlayView(ctx: Context, attrs: AttributeSet? = null) : View(ctx, attrs) {
    @Volatile private var state: SceneState? = null

    private val box = Paint().apply { style = Paint.Style.STROKE; strokeWidth = 5f; isAntiAlias = true }
    private val fill = Paint().apply { style = Paint.Style.FILL }
    private val text = Paint().apply { color = Color.WHITE; textSize = 32f; isAntiAlias = true; isFakeBoldText = true }
    private val hud = Paint().apply { color = Color.WHITE; textSize = 38f; isAntiAlias = true; setShadowLayer(4f, 0f, 0f, Color.BLACK) }
    private val r = RectF()

    fun update(s: SceneState) { state = s; postInvalidate() }

    override fun onDraw(c: Canvas) {
        super.onDraw(c)
        val s = state ?: return
        val k = minOf(width / s.frameW.toFloat(), height / s.frameH.toFloat())
        val ox = (width - s.frameW * k) / 2f
        val oy = (height - s.frameH * k) / 2f
        for (o in s.objects) drawObj(c, o, k, ox, oy)
        c.drawText("%.0f fps · net %.0f ms %s · pitch %.1f° roll %.1f° · %d objs".format(
            s.fps, s.inferMs, if (s.gpu) "GPU" else "CPU", s.pitchDeg, s.rollDeg, s.objects.size), 24f, 50f, hud)
    }

    private fun drawObj(c: Canvas, o: Object3D, k: Float, ox: Float, oy: Float) {
        val col = colorFor(o.name)
        box.color = col
        r.set(ox + o.bx1 * k, oy + o.by1 * k, ox + o.bx2 * k, oy + o.by2 * k)
        c.drawRoundRect(r, 8f, 8f, box)
        val label = "${o.name.removePrefix("tl_")} %.0fm".format(o.z)
        val tw = text.measureText(label) + 12f
        fill.color = col
        c.drawRect(r.left, r.top - 38f, r.left + tw, r.top, fill)
        c.drawText(label, r.left + 6f, r.top - 9f, text)
    }
}
