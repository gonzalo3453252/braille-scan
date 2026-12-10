package pe.unmsm.braillescan

import android.animation.ValueAnimator
import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorFilter
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.RectF
import android.graphics.Typeface
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.os.SystemClock
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import kotlin.math.min
import kotlin.math.roundToInt

internal class Palette(val dark: Boolean) {
    private fun byMode(light: Long, night: Long) = (if (dark) night else light).toInt()
    val background = byMode(0xffeeeeec, 0xff161b21)
    val surface = byMode(0xfff5f5f3, 0xff242c35)
    val ink = byMode(0xff242a30, 0xfff3f6fb)
    val muted = byMode(0xff4d5761, 0xffb5c1ce)
    val stroke = byMode(0xffa4adb3, 0xff5f6d7b)
    val switchTrack = byMode(0xff697580, 0xff74828e)
    val divider = byMode(0xffd2d6d7, 0xff37434e)
    val accent = byMode(0xff245bc2, 0xff9dbfff)
    val onAccent = byMode(0xffffffff, 0xff10233f)
    val photo = byMode(0xffd7e0e5, 0xff2c3a46)
    val selected = byMode(0xffdce8fc, 0xff324760)
    val caution = byMode(0xffffe8c9, 0xff493920)
    val onCaution = byMode(0xff54360b, 0xffffdfaa)
}

internal enum class Icon { BACK, MORE, GEAR, MOON, CAMERA, GALLERY, CROP, ROTATE, SOUND, PAUSE, PLAY, TRANSLATE, CHEVRON, CLOSE, CHECK }
internal enum class ButtonStyle { PRIMARY, OUTLINE, QUIET }

internal class ScanUi(private val context: Context, val colors: Palette) {
    private val font = context.resources.getFont(R.font.atkinson)
    fun dp(px: Int) = (px * context.resources.displayMetrics.density).roundToInt()
    fun background(fill: Int, radius: Int = 8, border: Int? = null) = GradientDrawable().apply {
        setColor(fill)
        cornerRadius = dp(radius).toFloat()
        border?.let { setStroke(dp(1), it) }
    }

    fun ripple(fill: Int, radius: Int, border: Int?, ink: Int): Drawable {
        val hover = Color.argb(24, Color.red(ink), Color.green(ink), Color.blue(ink))
        val press = Color.argb(45, Color.red(ink), Color.green(ink), Color.blue(ink))
        val interaction = ColorStateList(arrayOf(intArrayOf(android.R.attr.state_pressed),
            intArrayOf(android.R.attr.state_focused), intArrayOf(android.R.attr.state_hovered), intArrayOf()),
            intArrayOf(press, press, hover, hover))
        return RippleDrawable(interaction, background(fill, radius, border), background(Color.WHITE, radius))
    }

    fun text(value: CharSequence, size: Int = 16, bold: Boolean = false,
             color: Int = colors.ink): TextView = TextView(context).apply {
        text = value
        textSize = size.toFloat()
        typeface = Typeface.create(font, if (bold) 700 else 400, false)
        setTextColor(color)
        includeFontPadding = false
        setLineSpacing(dp(3).toFloat(), 1f)
    }

    fun column() = LinearLayout(context).apply { orientation = LinearLayout.VERTICAL }
    fun row() = LinearLayout(context).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
    }

    fun button(label: String, style: ButtonStyle = ButtonStyle.QUIET, icon: Icon? = null,
               iconOnly: Boolean = false, minDp: Int = 48, onClick: () -> Unit): Button {
        val fg = if (style == ButtonStyle.PRIMARY) colors.onAccent else colors.ink
        return Button(context).apply {
            text = if (iconOnly) "" else label
            if (iconOnly) contentDescription = label
            typeface = Typeface.create(font, 700, false)
            textSize = 16f
            isAllCaps = false
            letterSpacing = 0f
            includeFontPadding = false
            setTextColor(fg)
            setPadding(dp(if (iconOnly) 12 else 10), dp(5), dp(if (iconOnly) 12 else 10), dp(5))
            minimumHeight = dp(minDp)
            minHeight = dp(minDp)
            minimumWidth = dp(if (iconOnly) 48 else 0)
            minWidth = dp(if (iconOnly) 48 else 0)
            gravity = Gravity.CENTER
            stateListAnimator = null
            backgroundTintList = null
            background = ripple(
                when (style) {
                    ButtonStyle.PRIMARY -> colors.accent
                    ButtonStyle.OUTLINE -> colors.surface
                    ButtonStyle.QUIET -> Color.TRANSPARENT
                }, 8, if (style == ButtonStyle.OUTLINE) colors.muted else null, fg)
            icon?.let {
                val d = icon(it, if (iconOnly) 24 else 19, fg)
                if (iconOnly) setCompoundDrawablesWithIntrinsicBounds(d, null, null, null)
                else {
                    setCompoundDrawablesRelativeWithIntrinsicBounds(d, null, null, null)
                    compoundDrawablePadding = dp(6)
                    addOnLayoutChangeListener { _, left, _, right, _, _, _, _, _ ->
                        val combined = paint.measureText(label) + dp(25)
                        val inset = ((right - left - combined) / 2).toInt().coerceAtLeast(dp(8))
                        if (paddingStart != inset) setPaddingRelative(inset, dp(5), inset, dp(5))
                    }
                }
            }
            setOnClickListener { onClick() }
        }
    }

    fun pair(first: View, second: View): LinearLayout = row().apply {
        addView(first, LinearLayout.LayoutParams(0, -1, 1f).apply { marginEnd = dp(12) })
        addView(second, LinearLayout.LayoutParams(0, -1, 1f))
    }

    fun rule() = View(context).apply { setBackgroundColor(colors.divider) }
    fun icon(icon: Icon, size: Int, color: Int = colors.ink): Drawable {
        val vector = when (icon) {
            Icon.GEAR -> R.drawable.icono_ajustes
            Icon.MOON -> R.drawable.icono_luna
            else -> return Glyph(icon, color, dp(size))
        }
        return requireNotNull(context.getDrawable(vector)).mutate().apply { setTint(color) }
    }
}

private class Glyph(private val icon: Icon, color: Int, private val size: Int) : Drawable() {
    private val p = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        this.color = color
        strokeWidth = 1.75f
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        style = Paint.Style.STROKE
    }

    override fun draw(c: Canvas) {
        val save = c.save()
        c.translate(bounds.left.toFloat(), bounds.top.toFloat())
        c.scale(bounds.width() / 24f, bounds.height() / 24f)
        fun line(vararg pts: Float) {
            val path = Path()
            path.moveTo(pts[0], pts[1])
            for (i in 2 until pts.size step 2) path.lineTo(pts[i], pts[i + 1])
            c.drawPath(path, p)
        }
        fun circle(x: Float, y: Float, r: Float, filled: Boolean = false) {
            if (filled) p.style = Paint.Style.FILL
            c.drawCircle(x, y, r, p)
            p.style = Paint.Style.STROKE
        }
        when (icon) {
            Icon.BACK -> { line(13f, 5f, 6f, 12f, 13f, 19f); line(6f, 12f, 20f, 12f) }
            Icon.MORE -> { for (x in listOf(5f, 12f, 19f)) circle(x, 12f, 1.7f, true) }
            Icon.GEAR, Icon.MOON -> Unit
            Icon.CAMERA -> {
                c.drawRoundRect(2f, 6f, 22f, 21f, 3f, 3f, p)
                line(8f, 6f, 9f, 3f, 15f, 3f, 16f, 6f)
                circle(12f, 13f, 3.5f)
            }
            Icon.GALLERY -> {
                c.drawRoundRect(3f, 3f, 21f, 21f, 2f, 2f, p)
                circle(8f, 8f, 1.2f)
                line(4f, 18f, 10f, 12f, 13f, 15f, 16f, 12f, 21f, 17f)
            }
            Icon.CROP -> { line(6f, 2f, 6f, 18f, 22f, 18f); line(2f, 6f, 18f, 6f, 18f, 22f) }
            Icon.ROTATE -> {
                c.drawArc(4f, 4f, 20f, 20f, 26f, 292f, false, p)
                line(19f, 3f, 19f, 8f, 14f, 8f)
            }
            Icon.SOUND -> {
                line(3f, 9f, 7f, 9f, 12f, 5f, 12f, 19f, 7f, 15f, 3f, 15f, 3f, 9f)
                c.drawArc(11f, 6f, 20f, 18f, -54f, 108f, false, p)
                c.drawArc(12f, 3f, 24f, 21f, -64f, 128f, false, p)
            }
            Icon.PAUSE -> { line(8f, 5f, 8f, 19f); line(16f, 5f, 16f, 19f) }
            Icon.PLAY -> line(8f, 4f, 20f, 12f, 8f, 20f, 8f, 4f)
            Icon.TRANSLATE -> {
                line(3f, 6f, 15f, 6f); line(9f, 3f, 9f, 6f)
                line(5f, 9f, 11f, 16f); line(13f, 6f, 11f, 12f, 4f, 17f)
                line(13f, 21f, 18f, 10f, 22f, 21f); line(15f, 17f, 21f, 17f)
            }
            Icon.CHEVRON -> line(9f, 5f, 16f, 12f, 9f, 19f)
            Icon.CLOSE -> { line(6f, 6f, 18f, 18f); line(18f, 6f, 6f, 18f) }
            Icon.CHECK -> line(4f, 12f, 9f, 17f, 20f, 6f)
        }
        c.restoreToCount(save)
    }

    override fun getIntrinsicWidth() = size
    override fun getIntrinsicHeight() = size
    override fun setAlpha(alpha: Int) { p.alpha = alpha }
    override fun setColorFilter(value: ColorFilter?) { p.colorFilter = value }
    @Deprecated("Required by the Drawable API")
    override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
}

internal class PagePreview(context: Context, private val palette: Palette, private val photo: Bitmap? = null,
                          private val crop: RectF = fullFrame(), private val scanning: Boolean = false) : View(context) {
    private val image = Paint(Paint.FILTER_BITMAP_FLAG)
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val paper = RectF()
    private val area = RectF()
    private val start = SystemClock.uptimeMillis()
    private val dp = resources.displayMetrics.density
    private val sample = listOf("⠥⠝⠁ ⠏⠷⠛⠊⠝⠁", "⠁ ⠇⠁ ⠧⠑⠵", "⠉⠁⠙⠁ ⠏⠥⠝⠞⠕", "⠉⠥⠑⠝⠞⠁")
    init {
        background = GradientDrawable().apply {
            setColor(palette.photo)
            cornerRadius = 16 * dp
        }
        clipToOutline = true
        if (photo == null) importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO
        else contentDescription = "Vista previa de la página"
    }
    override fun onDraw(canvas: Canvas) {
        if (width == 0 || height == 0) return
        val value = photo
        if (value == null) {
            drawSample(canvas)
            return
        }
        val pad = 9 * dp
        val scale = min((width - pad * 2) / value.width, (height - pad * 2) / value.height)
        val w = value.width * scale
        val h = value.height * scale
        paper.set((width - w) / 2, (height - h) / 2, (width + w) / 2, (height + h) / 2)
        canvas.drawBitmap(value, null, paper, image)
        area.set(paper.left + w * crop.left, paper.top + h * crop.top,
            paper.left + w * crop.right, paper.top + h * crop.bottom)
        if (crop != fullFrame()) {
            canvas.save()
            canvas.clipRect(paper)
            canvas.clipOutRect(area)
            paint.color = 0x73000000
            canvas.drawRect(paper, paint)
            canvas.restore()
            paint.color = palette.accent
            paint.strokeWidth = 2 * dp
            paint.style = Paint.Style.STROKE
            canvas.drawRect(area, paint)
            paint.style = Paint.Style.FILL
        }
        if (scanning) {
            val animate = ValueAnimator.areAnimatorsEnabled()
            val position = if (animate) (SystemClock.uptimeMillis() - start) % 1600 / 1600f else .5f
            val y = area.top + area.height() * position
            paint.color = palette.accent
            paint.strokeWidth = 2 * dp
            canvas.drawLine(area.left, y, area.right, y, paint)
            if (animate) postInvalidateOnAnimation()
        }
    }

    private fun drawSample(canvas: Canvas) {
        val w = min(width * .69f, 260 * dp)
        val h = min(height * .65f, 213 * dp)
        paper.set((width - w) / 2, (height - h) / 2, (width + w) / 2, (height + h) / 2)
        paint.color = Color.rgb(245, 244, 239)
        canvas.drawRoundRect(paper, 4 * dp, 4 * dp, paint)
        val cell = w / 15.5f
        val vertical = h / 5
        paint.color = Color.rgb(48, 61, 65)
        sample.forEachIndexed { row, line ->
            line.forEachIndexed { col, symbol ->
                val bits = symbol.code - 0x2800
                if (bits in 1..63) for (dot in 0..5) {
                    if (bits and (1 shl dot) != 0) {
                        val x = paper.left + cell + col * cell + dot / 3 * cell * .36f
                        val y = paper.top + vertical * .7f + row * vertical + dot % 3 * vertical * .17f
                        canvas.drawCircle(x, y, 1.35f * dp, paint)
                    }
                }
            }
        }
        paint.color = palette.accent
        paint.strokeWidth = 2.5f * dp
        val inset = 14 * dp
        val len = 20 * dp
        for (side in listOf(-1, 1)) for (verticalSide in listOf(-1, 1)) {
            val x = if (side < 0) inset else width - inset
            val y = if (verticalSide < 0) inset else height - inset
            val corner = Path().apply {
                moveTo(x - side * len, y); lineTo(x, y); lineTo(x, y - verticalSide * len)
            }
            paint.style = Paint.Style.STROKE
            canvas.drawPath(corner, paint)
            paint.style = Paint.Style.FILL
        }
    }
}
