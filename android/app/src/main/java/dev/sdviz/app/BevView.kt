package dev.sdviz.app

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import dev.sdviz.perception.SceneState

/**
 * Phase 4 debug: wireframe bird's-eye view of the lifted 3D objects, with
 * 10 m range rings. Park at known distances (tape measure) and compare the
 * numbers before trusting the 3D scene.
 */
class BevView(ctx: Context, attrs: AttributeSet? = null) : View(ctx, attrs) {
    @Volatile private var state: SceneState? = null
    var rangeM = 60f

    private val bg = Paint().apply { color = Color.argb(170, 15, 18, 22) }
    private val grid = Paint().apply { color = Color.argb(90, 255, 255, 255); style = Paint.Style.STROKE; strokeWidth = 2f }
    private val label = Paint().apply { color = Color.argb(160, 255, 255, 255); textSize = 22f; isAntiAlias = true }
    private val obj = Paint().apply { style = Paint.Style.STROKE; strokeWidth = 4f; isAntiAlias = true }
    private val ego = Paint().apply { color = Color.WHITE; style = Paint.Style.FILL }
    private val r = RectF()

    fun update(s: SceneState) { state = s; postInvalidate() }

    override fun onDraw(c: Canvas) {
        super.onDraw(c)
        c.drawRoundRect(0f, 0f, width.toFloat(), height.toFloat(), 18f, 18f, bg)
        val ppm = (height - 30f) / rangeM          // pixels per meter
        val ex = width / 2f
        val ey = height - 20f                      // camera position
        for (d in 10..rangeM.toInt() step 10) {
            val y = ey - d * ppm
            c.drawLine(8f, y, width - 8f, y, grid)
            c.drawText("${d}m", 10f, y - 4f, label)
        }
        c.drawLine(ex, ey, ex, 10f, grid)
        r.set(ex - 0.95f * ppm, ey, ex + 0.95f * ppm, ey + 4.8f * ppm)
        c.drawRect(r, ego)
        val s = state ?: return
        for (o in s.objects) {
            if (o.z > rangeM) continue
            obj.color = colorFor(o.name)
            val cx = ex + o.x * ppm
            val cy = ey - o.z * ppm
            r.set(cx - o.width / 2 * ppm, cy - o.length / 2 * ppm, cx + o.width / 2 * ppm, cy + o.length / 2 * ppm)
            c.drawRect(r, obj)
            c.drawText("%.1f".format(o.z), r.right + 4f, cy, label)
        }
    }
}
