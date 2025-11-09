package com.example.objectdetectionapp

import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.View
import java.util.concurrent.CopyOnWriteArrayList

class OverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    data class Box(
        val x1: Float,
        val y1: Float,
        val x2: Float,
        val y2: Float,
        val label: String,
        val score: Float
    )

    private val boxes = CopyOnWriteArrayList<Box>()

    private val boxPaint = Paint().apply {
        color = Color.RED
        style = Paint.Style.STROKE
        strokeWidth = 5f
        isAntiAlias = true
    }

    private val textBgPaint = Paint().apply {
        color = Color.argb(160, 0, 0, 0)
        style = Paint.Style.FILL
        isAntiAlias = true
    }

    private val textPaint = Paint().apply {
        color = Color.WHITE
        textSize = 36f
        isAntiAlias = true
    }

    fun setDetections(
        detections: List<YoloOrt.Detection>,
        srcWidth: Int,
        srcHeight: Int,
        labels: List<String>
    ) {
        boxes.clear()

        if (srcWidth == 0 || srcHeight == 0 || width == 0 || height == 0) {
            invalidate()
            return
        }

        val scaleX = width.toFloat() / srcWidth.toFloat()
        val scaleY = height.toFloat() / srcHeight.toFloat()

        detections.forEach { d ->
            val label = labels.getOrNull(d.cls) ?: "cls ${d.cls}"
            boxes += Box(
                x1 = d.x1 * scaleX,
                y1 = d.y1 * scaleY,
                x2 = d.x2 * scaleX,
                y2 = d.y2 * scaleY,
                label = label,
                score = d.score
            )
        }

        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        boxes.forEach { box ->
            // 박스
            canvas.drawRect(box.x1, box.y1, box.x2, box.y2, boxPaint)

            // 라벨 + 점수
            val text = "${box.label} ${(box.score * 100).toInt()}%"
            val textBounds = Rect()
            textPaint.getTextBounds(text, 0, text.length, textBounds)

            val padding = 8f
            val left = box.x1
            val top = (box.y1 - textBounds.height() - padding * 2).coerceAtLeast(0f)
            val right = box.x1 + textBounds.width() + padding * 2
            val bottom = box.y1

            canvas.drawRect(left, top, right, bottom, textBgPaint)
            canvas.drawText(
                text,
                left + padding,
                bottom - padding,
                textPaint
            )
        }
    }
}

