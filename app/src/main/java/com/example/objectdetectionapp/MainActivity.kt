package com.example.objectdetectionapp

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import java.nio.ByteBuffer
import java.util.Locale
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity(), TextToSpeech.OnInitListener {

    private lateinit var previewView: PreviewView
    private lateinit var overlay: OverlayView
    private lateinit var yolo: YoloOrt
    private lateinit var labels: List<String>

    private val cameraExecutor = Executors.newSingleThreadExecutor()

    //  TTS 관련
    private var tts: TextToSpeech? = null
    private var ttsReady: Boolean = false

    //  실시간 처리 제어용
    @Volatile
    private var isProcessingFrame = false
    private var lastSpokenLabels: String? = null
    private var lastSpokenTime: Long = 0L

    private val permLauncher =
        registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { result ->
            if (result.values.all { it }) {
                startCamera()
            } else {
                Toast.makeText(this, "카메라 권한이 필요합니다.", Toast.LENGTH_LONG).show()
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.preview)
        overlay = findViewById(R.id.overlay)

        // labels.txt & YOLO 초기화
        labels = assets.open("labels.txt").bufferedReader().readLines()
        yolo = YoloOrt(
            context = this,
            inputSize = 416,
            labels = labels
        )

        //  TTS 초기화
        tts = TextToSpeech(this, this)

        requestPerms()
    }

    //  TTS 초기화 콜백
    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            val res = tts?.setLanguage(Locale.KOREAN)  // 한국어 설정
            ttsReady = res == TextToSpeech.LANG_AVAILABLE || res == TextToSpeech.LANG_COUNTRY_AVAILABLE
        } else {
            ttsReady = false
        }
    }

    private fun requestPerms() {
        val need = arrayOf(Manifest.permission.CAMERA)
        if (need.all {
                ContextCompat.checkSelfPermission(this, it) ==
                        PackageManager.PERMISSION_GRANTED
            }) {
            startCamera()
        } else {
            permLauncher.launch(need)
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)

        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()

            val preview = Preview.Builder()
                .build()
                .also { it.setSurfaceProvider(previewView.surfaceProvider) }

            //  실시간 분석용 ImageAnalysis
            val imageAnalysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()

            imageAnalysis.setAnalyzer(cameraExecutor) { image ->
                // 한 프레임 처리 중이면 다음 프레임은 건너뜀
                if (isProcessingFrame) {
                    image.close()
                    return@setAnalyzer
                }
                isProcessingFrame = true

                val bitmap = imageProxyToBitmapRGBA(image)
                val rotation = image.imageInfo.rotationDegrees
                image.close()

                if (bitmap != null) {
                    val rotated = rotateBitmapIfNeeded(bitmap, rotation)

                    // YOLO 추론
                    val detections = yolo.infer(rotated)

                    runOnUiThread {
                        // 화면에 그리기
                        overlay.setDetections(
                            detections = detections,
                            srcWidth = rotated.width,
                            srcHeight = rotated.height,
                            labels = labels
                        )
                        //  TTS
                        speakDetectionsRealtime(detections)
                    }
                }

                isProcessingFrame = false
            }

            val selector = CameraSelector.DEFAULT_BACK_CAMERA

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    this, selector, preview, imageAnalysis
                )
            } catch (e: Exception) {
                e.printStackTrace()
                Toast.makeText(this, "카메라 시작 실패: ${e.message}", Toast.LENGTH_LONG).show()
            }

        }, ContextCompat.getMainExecutor(this))
    }

    //  ImageProxy → Bitmap (RGBA_8888 기준)
    private fun imageProxyToBitmapRGBA(image: ImageProxy): Bitmap? {
        return try {
            val plane = image.planes[0]
            val buffer: ByteBuffer = plane.buffer
            val bytes = ByteArray(buffer.remaining())
            buffer.get(bytes)

            val bmp = Bitmap.createBitmap(
                image.width,
                image.height,
                Bitmap.Config.ARGB_8888
            )
            bmp.copyPixelsFromBuffer(ByteBuffer.wrap(bytes))
            bmp
        } catch (e: Exception) {
            e.printStackTrace()
            null
        }
    }

    //  회전 보정
    private fun rotateBitmapIfNeeded(bmp: Bitmap, rotation: Int): Bitmap {
        if (rotation == 0) return bmp
        return try {
            val matrix = Matrix().apply {
                postRotate(rotation.toFloat())
            }
            Bitmap.createBitmap(
                bmp, 0, 0, bmp.width, bmp.height, matrix, true
            )
        } catch (e: Exception) {
            e.printStackTrace()
            bmp
        }
    }

    //  실시간 TTS — 장면이 바뀔 때만 읽기
    private fun speakDetectionsRealtime(detections: List<YoloOrt.Detection>) {
        if (!ttsReady) return
        if (detections.isEmpty()) return

        // 라벨 기준으로 개수 세기
        val labelCounts: Map<String, Int> = detections
            .mapNotNull { d -> labels.getOrNull(d.cls) }
            .groupingBy { it }
            .eachCount()

        if (labelCounts.isEmpty()) return

        // 개수 많은 순으로 정렬해서 문장 만들기
        val parts = labelCounts
            .entries
            .sortedByDescending { it.value }
            .map { (label, count) ->
                when (label) {
                    "사람" -> "${count}명 ${label}"   // 사람 → 명 단위
                    else   -> "${count}개 ${label}"   // 나머지 → 개 단위
                }
            }

        val text = "사물 인식 결과: " + parts.joinToString(", ")

        val now = System.currentTimeMillis()
        val currentKey = parts.joinToString("|") // 현재 장면 구분용 키

        //  이전과 같고, 2초 이내면 읽지 않음
        if (currentKey == lastSpokenLabels && now - lastSpokenTime < 2000L) {
            return
        }

        lastSpokenLabels = currentKey
        lastSpokenTime = now

        tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, "YOLO_TTS")
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        if (::yolo.isInitialized) {
            yolo.close()
        }
        //  TTS 정리
        tts?.stop()
        tts?.shutdown()
    }
}