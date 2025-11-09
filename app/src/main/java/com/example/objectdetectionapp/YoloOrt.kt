package com.example.objectdetectionapp

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OnnxValue
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min

class YoloOrt(
    context: Context,
    private val inputSize: Int = 416,
    private val confThresh: Float = 0.25f,
    private val iouThresh: Float = 0.45f,
    val labels: List<String>
) : AutoCloseable {

    data class Detection(
        val x1: Float,
        val y1: Float,
        val x2: Float,
        val y2: Float,
        val score: Float,
        val cls: Int
    )

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession

    init {
        // ⚠ assets 안의 실제 파일 이름과 맞추세요.
        // 1) 파일 이름이 "yolov7-tiny.onnx" 이면 그대로 두고
        // 2) 만약 "model.onnx" 라면 아래 줄을 "model.onnx"로 바꾸세요.
        val modelBytes = context.assets.open("yolov7-tiny.onnx").readBytes()

        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(2)
        }
        session = env.createSession(modelBytes, opts)
    }

    /** 메인 추론 함수 */
    fun infer(src: Bitmap): List<Detection> {
        val prep = preprocessLetterbox(src, inputSize)
        val inputName = session.inputNames.first()

        val inputs = mapOf(
            inputName to prep.tensor
        )

        val detections: List<Detection>

        // OrtSession.Result 는 AutoCloseable 이라 use 사용 가능
        session.run(inputs).use { results ->
            val output = results[0] as OnnxValue
            detections = parseToBoxes(output, confThresh, iouThresh, labels.size)
        }

        // padding + scale 보정해서 원본 좌표로 복원
        prep.tensor.close()

        return detections.map { d ->
            val x1 = ((d.x1 - prep.padW) / prep.scale).coerceAtLeast(0f)
            val y1 = ((d.y1 - prep.padH) / prep.scale).coerceAtLeast(0f)
            val x2 = ((d.x2 - prep.padW) / prep.scale)
            val y2 = ((d.y2 - prep.padH) / prep.scale)
            d.copy(x1 = x1, y1 = y1, x2 = x2, y2 = y2)
        }
    }

    // ------------ 전처리 ------------

    private data class Prep(
        val tensor: OnnxTensor,
        val scale: Float,
        val padW: Float,
        val padH: Float
    )

    private fun preprocessLetterbox(bmp: Bitmap, sz: Int): Prep {
        val srcW = bmp.width
        val srcH = bmp.height

        val scale = min(sz.toFloat() / srcW, sz.toFloat() / srcH)
        val nw = (srcW * scale).toInt()
        val nh = (srcH * scale).toInt()

        val resized = Bitmap.createScaledBitmap(bmp, nw, nh, true)
        val padded = Bitmap.createBitmap(sz, sz, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(padded)

        val padW = (sz - nw) / 2f
        val padH = (sz - nh) / 2f

        // YOLO letterbox 배경색 (114,114,114)
        canvas.drawColor(Color.rgb(114, 114, 114))
        canvas.drawBitmap(resized, padW, padH, null)

        val floatBuffer = FloatArray(1 * 3 * sz * sz)
        val pixels = IntArray(sz * sz)
        padded.getPixels(pixels, 0, sz, 0, 0, sz, sz)

        var idx = 0
        // CHW(1,3,H,W) + 0~1 정규화
        for (c in 0..2) {
            for (i in pixels.indices) {
                val v = when (c) {
                    0 -> (pixels[i] shr 16 and 0xFF) // R
                    1 -> (pixels[i] shr 8 and 0xFF)  // G
                    else -> (pixels[i] and 0xFF)    // B
                } / 255f
                floatBuffer[idx++] = v
            }
        }

        val shape = longArrayOf(1, 3, sz.toLong(), sz.toLong())
        val tensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(floatBuffer),
            shape
        )
        return Prep(tensor, scale, padW, padH)
    }

    // ------------ 후처리 ------------

    /** OnnxValue → [N, C] 2D float 배열 (배치 1 가정) */
    private fun to2DFloatArray(output: OnnxValue): Array<FloatArray> {
        val v = output.value  // getValue() 의 Kotlin 프로퍼티 접근
        return when (v) {
            is Array<*> -> {
                val a0 = v[0]
                if (a0 is Array<*>) {
                    @Suppress("UNCHECKED_CAST")
                    a0 as Array<FloatArray>        // [1, N, C]
                } else {
                    @Suppress("UNCHECKED_CAST")
                    v as Array<FloatArray>         // [N, C]
                }
            }
            else -> error("Unsupported YOLO output type: ${v::class}")
        }
    }

    private fun parseToBoxes(
        output: OnnxValue,
        confTh: Float,
        iouTh: Float,
        numClasses: Int
    ): List<Detection> {

        val rows = to2DFloatArray(output)
        val prelim = ArrayList<Detection>()

        for (row in rows) {
            if (row.size < 5 + numClasses) continue

            val cx = row[0]
            val cy = row[1]
            val w = row[2]
            val h = row[3]
            val obj = row[4]

            // 클래스별 스코어 중 최고값 찾기
            var bestC = 0
            var bestP = 0f
            for (c in 0 until numClasses) {
                val p = row[5 + c]
                if (p > bestP) {
                    bestP = p
                    bestC = c
                }
            }

            val score = obj * bestP
            if (score >= confTh) {
                val x1 = cx - w / 2f
                val y1 = cy - h / 2f
                prelim += Detection(
                    x1 = x1,
                    y1 = y1,
                    x2 = x1 + w,
                    y2 = y1 + h,
                    score = score,
                    cls = bestC
                )
            }
        }

        return nms(prelim, iouTh)
    }

    /** 같은 클래스끼리 NMS 적용 */
    private fun nms(dets: List<Detection>, iouTh: Float): List<Detection> {
        if (dets.isEmpty()) return dets

        val out = ArrayList<Detection>()
        val sorted = dets.sortedByDescending { it.score }
        val used = BooleanArray(sorted.size)

        for (i in sorted.indices) {
            if (used[i]) continue
            val a = sorted[i]
            out += a

            for (j in i + 1 until sorted.size) {
                if (used[j]) continue
                val b = sorted[j]
                if (a.cls != b.cls) continue
                if (iou(a, b) > iouTh) used[j] = true
            }
        }
        return out
    }

    private fun iou(a: Detection, b: Detection): Float {
        val xx1 = max(a.x1, b.x1)
        val yy1 = max(a.y1, b.y1)
        val xx2 = min(a.x2, b.x2)
        val yy2 = min(a.y2, b.y2)

        val inter = max(0f, xx2 - xx1) * max(0f, yy2 - yy1)
        val areaA = (a.x2 - a.x1) * (a.y2 - a.y1)
        val areaB = (b.x2 - b.x1) * (b.y2 - b.y1)
        return inter / (areaA + areaB - inter + 1e-6f)
    }

    override fun close() {
        session.close()
        env.close()
    }
}



