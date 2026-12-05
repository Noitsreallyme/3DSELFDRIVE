package dev.sdviz.app

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View

/** Draws tracked boxes over the camera preview. Preview uses FIT_CENTER, so we mirror that mapping. */
class OverlayView(ctx: Context, attrs: AttributeSet? = null) : View(ctx, attrs) {
    private var tracks: List<Track> = emptyList()
    private var names: List<String> = emptyList()
    private var frameW = 1
    private var frameH = 1
    private var hud = ""

    private val box = Paint().apply { style = Paint.Style.STROKE; strokeWidth = 5f; isAntiAlias = true }
    private val fill = Paint().apply { style = Paint.Style.FILL }
    private val text = Paint().apply { color = Color.WHITE; textSize = 34f; isAntiAlias = true; isFakeBoldText = true }
    private val hudText = Paint().apply { color = Color.WHITE; textSize = 40f; isAntiAlias = true; setShadowLayer(4f, 0f, 0f, Color.BLACK) }
    private val r = RectF()

    fun update(tracks: List<Track>, names: List<String>, frameW: Int, frameH: Int, hud: String) {
        this.tracks = tracks; this.names = names; this.frameW = frameW; this.frameH = frameH; this.hud = hud
        postInvalidate()
    }

    private fun colorFor(name: String): Int = when (name) {
        "tl_red" -> Color.rgb(255, 50, 50)
        "tl_yellow" -> Color.rgb(255, 200, 0)
        "tl_green" -> Color.rgb(40, 230, 90)
        "tl_off" -> Color.GRAY
        "stop_sign" -> Color.rgb(220, 0, 0)
        "cone" -> Color.rgb(255, 120, 0)
        "person", "bicycle", "motorcycle" -> Color.rgb(255, 80, 200)
        else -> Color.rgb(80, 170, 255) // vehicles
    }

    override fun onDraw(c: Canvas) {
        super.onDraw(c)
        val s = minOf(width / frameW.toFloat(), height / frameH.toFloat())
        val ox = (width - frameW * s) / 2f
        val oy = (height - frameH * s) / 2f
        for (t in tracks) {
            val name = names.getOrElse(t.cls) { "?" }
            val col = colorFor(name)
            box.color = col
            r.set(ox + t.x1 * s, oy + t.y1 * s, ox + t.x2 * s, oy + t.y2 * s)
            c.drawRoundRect(r, 8f, 8f, box)
            val label = "#${t.id} ${name.removePrefix("tl_")}"
            val tw = text.measureText(label) + 12f
            fill.color = col
            c.drawRect(r.left, r.top - 40f, r.left + tw, r.top, fill)
            c.drawText(label, r.left + 6f, r.top - 9f, text)
        }
        c.drawText(hud, 24f, 52f, hudText)
    }
}
