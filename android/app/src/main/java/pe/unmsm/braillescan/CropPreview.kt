package pe.unmsm.braillescan

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PointF
import android.graphics.RectF
import android.os.Bundle
import android.view.accessibility.AccessibilityNodeInfo
import android.view.MotionEvent
import android.view.View
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

internal class CropPreview(
    context: Context,
    private val photo: Bitmap,
    initialSelection: RectF,
    private val onChange: (RectF) -> Unit
) : View(context) {
    private val edgePaint = Path()
    private val bitmapPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val viewport = RectF()
    private val frame = RectF()
    private val initialFrame = RectF()
    private var selection = RectF(initialSelection)
    private val down = PointF()
    private val touchSize = 24f * resources.displayMetrics.density
    private val stroke = 2f * resources.displayMetrics.density
    private var edgeX = 0
    private var edgeY = 0
    private var drawing = false

    init {
        importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_YES
        contentDescription = "Marco de recorte. Usa las acciones de accesibilidad para ajustar los bordes."
        isFocusable = true
    }

    override fun onInitializeAccessibilityNodeInfo(info: AccessibilityNodeInfo) {
        super.onInitializeAccessibilityNodeInfo(info)
        info.addAction(AccessibilityNodeInfo.AccessibilityAction(R.id.crop_left, "Recortar por la izquierda"))
        info.addAction(AccessibilityNodeInfo.AccessibilityAction(R.id.crop_top, "Recortar por arriba"))
        info.addAction(AccessibilityNodeInfo.AccessibilityAction(R.id.crop_right, "Recortar por la derecha"))
        info.addAction(AccessibilityNodeInfo.AccessibilityAction(R.id.crop_bottom, "Recortar por abajo"))
        info.addAction(AccessibilityNodeInfo.AccessibilityAction(R.id.expand_left, "Ampliar por la izquierda"))
        info.addAction(AccessibilityNodeInfo.AccessibilityAction(R.id.expand_top, "Ampliar por arriba"))
        info.addAction(AccessibilityNodeInfo.AccessibilityAction(R.id.expand_right, "Ampliar por la derecha"))
        info.addAction(AccessibilityNodeInfo.AccessibilityAction(R.id.expand_bottom, "Ampliar por abajo"))
    }

    override fun performAccessibilityAction(action: Int, args: Bundle?): Boolean {
        val previous = RectF(selection)
        when (action) {
            R.id.crop_left -> selection.left = min(selection.left + .05f, selection.right - .15f).coerceAtLeast(selection.left)
            R.id.crop_top -> selection.top = min(selection.top + .05f, selection.bottom - .15f).coerceAtLeast(selection.top)
            R.id.crop_right -> selection.right = max(selection.right - .05f, selection.left + .15f).coerceAtMost(selection.right)
            R.id.crop_bottom -> selection.bottom = max(selection.bottom - .05f, selection.top + .15f).coerceAtMost(selection.bottom)
            R.id.expand_left -> selection.left = max(0f, selection.left - .05f)
            R.id.expand_top -> selection.top = max(0f, selection.top - .05f)
            R.id.expand_right -> selection.right = min(1f, selection.right + .05f)
            R.id.expand_bottom -> selection.bottom = min(1f, selection.bottom + .05f)
            else -> return super.performAccessibilityAction(action, args)
        }
        if (previous == selection) {
            announceForAccessibility("El borde llegó a su límite")
            return true
        }
        positionFrame()
        onChange(RectF(selection))
        announceForAccessibility("Marco ajustado")
        invalidate()
        return true
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        val pad = stroke * 3
        val scale = min((w - pad * 2).coerceAtLeast(1f) / photo.width,
            (h - pad * 2).coerceAtLeast(1f) / photo.height)
        val photoWidth = photo.width * scale
        val photoHeight = photo.height * scale
        val x = (w - photoWidth) / 2
        val y = (h - photoHeight) / 2
        viewport.set(x, y, x + photoWidth, y + photoHeight)
        positionFrame()
    }

    fun reset() {
        selection.set(0f, 0f, 1f, 1f)
        positionFrame()
        onChange(RectF(selection))
        invalidate()
    }

    private fun positionFrame() {
        frame.set(
            viewport.left + selection.left * viewport.width(),
            viewport.top + selection.top * viewport.height(),
            viewport.left + selection.right * viewport.width(),
            viewport.top + selection.bottom * viewport.height()
        )
    }

    override fun onDraw(canvas: Canvas) {
        canvas.drawBitmap(photo, null, viewport, bitmapPaint)
        paint.color = 0x88000000.toInt()
        canvas.save()
        canvas.clipRect(viewport)
        canvas.clipOutRect(frame)
        canvas.drawRect(viewport, paint)
        canvas.restore()
        paint.color = 0x75FFFFFF
        paint.strokeWidth = stroke / 2
        for (third in 1..2) {
            val x = frame.left + third * frame.width() / 3
            val y = frame.top + third * frame.height() / 3
            canvas.drawLine(x, frame.top, x, frame.bottom, paint)
            canvas.drawLine(frame.left, y, frame.right, y, paint)
        }
        paint.style = Paint.Style.STROKE
        paint.color = Color.WHITE
        paint.strokeWidth = stroke / 2
        canvas.drawRect(frame, paint)
        val grip = min(stroke * 9, min(frame.width(), frame.height()) / 3)
        edgePaint.reset()
        for (sx in listOf(-1, 1)) for (sy in listOf(-1, 1)) {
            val x = if (sx < 0) frame.left else frame.right
            val y = if (sy < 0) frame.top else frame.bottom
            edgePaint.moveTo(x - sx * grip, y)
            edgePaint.lineTo(x, y)
            edgePaint.lineTo(x, y - sy * grip)
        }
        paint.color = 0xFF26323B.toInt()
        paint.strokeWidth = stroke * 1.8f
        canvas.drawPath(edgePaint, paint)
        paint.color = Color.WHITE
        paint.strokeWidth = stroke
        canvas.drawPath(edgePaint, paint)
        paint.style = Paint.Style.FILL
    }

    private fun nearestEdge(value: Float, lower: Float, upper: Float): Int {
        val lowDistance = abs(value - lower)
        val highDistance = abs(value - upper)
        if (min(lowDistance, highDistance) > touchSize) return 0
        return if (lowDistance <= highDistance) -1 else 1
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (viewport.isEmpty) return false
        val x = event.x.coerceIn(viewport.left, viewport.right)
        val y = event.y.coerceIn(viewport.top, viewport.bottom)
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                if (event.x !in viewport.left - touchSize..viewport.right + touchSize ||
                    event.y !in viewport.top - touchSize..viewport.bottom + touchSize) return false
                parent.requestDisallowInterceptTouchEvent(true)
                down.set(x, y)
                initialFrame.set(frame)
                val nearFrame = x in frame.left - touchSize..frame.right + touchSize &&
                    y in frame.top - touchSize..frame.bottom + touchSize
                edgeX = if (nearFrame) nearestEdge(x, frame.left, frame.right) else 0
                edgeY = if (nearFrame) nearestEdge(y, frame.top, frame.bottom) else 0
                drawing = (edgeX == 0 && edgeY == 0) &&
                    (initialFrame == viewport || !frame.contains(x, y))
            }
            MotionEvent.ACTION_MOVE -> {
                val minWidth = min(touchSize * 1.4f, viewport.width())
                val minHeight = min(touchSize * 1.4f, viewport.height())
                frame.set(initialFrame)
                when {
                    drawing -> {
                        if (abs(x - down.x) >= minWidth && abs(y - down.y) >= minHeight) {
                            frame.set(min(x, down.x), min(y, down.y), max(x, down.x), max(y, down.y))
                        }
                    }
                    edgeX == 0 && edgeY == 0 -> {
                        val dx = (x - down.x).coerceIn(viewport.left - frame.left, viewport.right - frame.right)
                        val dy = (y - down.y).coerceIn(viewport.top - frame.top, viewport.bottom - frame.bottom)
                        frame.offset(dx, dy)
                    }
                    else -> {
                        if (edgeX < 0) frame.left = (frame.left + x - down.x)
                            .coerceIn(viewport.left, max(viewport.left, frame.right - minWidth))
                        if (edgeX > 0) frame.right = (frame.right + x - down.x)
                            .coerceIn(min(viewport.right, frame.left + minWidth), viewport.right)
                        if (edgeY < 0) frame.top = (frame.top + y - down.y)
                            .coerceIn(viewport.top, max(viewport.top, frame.bottom - minHeight))
                        if (edgeY > 0) frame.bottom = (frame.bottom + y - down.y)
                            .coerceIn(min(viewport.bottom, frame.top + minHeight), viewport.bottom)
                    }
                }
                invalidate()
            }
            MotionEvent.ACTION_UP -> {
                selection.set(
                    (frame.left - viewport.left) / viewport.width(),
                    (frame.top - viewport.top) / viewport.height(),
                    (frame.right - viewport.left) / viewport.width(),
                    (frame.bottom - viewport.top) / viewport.height()
                )
                onChange(RectF(selection))
                parent.requestDisallowInterceptTouchEvent(false)
                performClick()
            }
            MotionEvent.ACTION_CANCEL -> {
                positionFrame()
                invalidate()
                parent.requestDisallowInterceptTouchEvent(false)
            }
        }
        return true
    }

    override fun performClick(): Boolean {
        super.performClick()
        return true
    }
}
