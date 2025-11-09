package com.example.objectdetectionapp

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.widget.Button
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import java.nio.ByteBuffer
import java.util.Locale
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity(), TextToSpeech.OnInitListener {

    private lateinit var previewView: PreviewView
    private lateinit var overlay: OverlayView
    private lateinit var imageCapture: ImageCapture
    private lateinit var yolo: YoloOrt
    private lateinit var labels: List<String>

    private val cameraExecutor = Executors.newSingleThreadExecutor()

    //  TTS 관련
    private var tts: TextToSpeech? = null
    private var ttsReady: Boolean = false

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

        findViewById<Button>(R.id.btnCapture).setOnClickListener {
            takePictureAndDetect()
        }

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
            // 모델 라벨이 영어라서 미국 영어로 설정
            val res = tts?.setLanguage(Locale.US)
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

            imageCapture = ImageCapture.Builder()
                .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                .setTargetRotation(previewView.display.rotation)
                .build()

            val selector = CameraSelector.DEFAULT_BACK_CAMERA

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    this, selector, preview, imageCapture
                )
            } catch (e: Exception) {
                e.printStackTrace()
                Toast.makeText(this, "카메라 시작 실패: ${e.message}", Toast.LENGTH_LONG).show()
            }

        }, ContextCompat.getMainExecutor(this))
    }

    private fun takePictureAndDetect() {
        if (!::imageCapture.isInitialized) return

        imageCapture.takePicture(
            cameraExecutor,
            object : ImageCapture.OnImageCapturedCallback() {

                override fun onCaptureSuccess(image: ImageProxy) {
                    val bitmap = imageProxyToBitmap(image)
                    image.close()

                    if (bitmap != null) {
                        runDetections(bitmap)
                    } else {
                        runOnUiThread {
                            Toast.makeText(
                                this@MainActivity,
                                "이미지 변환 실패",
                                Toast.LENGTH_SHORT
                            ).show()
                        }
                    }
                }

                override fun onError(exception: ImageCaptureException) {
                    exception.printStackTrace()
                    runOnUiThread {
                        Toast.makeText(
                            this@MainActivity,
                            "캡처 실패: ${exception.message}",
                            Toast.LENGTH_LONG
                        ).show()
                    }
                }
            }
        )
    }

    //  회전 보정까지 포함한 변환 함수
    private fun imageProxyToBitmap(image: ImageProxy): Bitmap? {
        return try {
            val rotation = image.imageInfo.rotationDegrees

            val buffer: ByteBuffer = image.planes[0].buffer
            val bytes = ByteArray(buffer.remaining())
            buffer.get(bytes)

            val baseBitmap = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)

            if (rotation != 0) {
                val matrix = Matrix().apply {
                    postRotate(rotation.toFloat())
                }
                Bitmap.createBitmap(
                    baseBitmap,
                    0,
                    0,
                    baseBitmap.width,
                    baseBitmap.height,
                    matrix,
                    true
                )
            } else {
                baseBitmap
            }
        } catch (e: Exception) {
            e.printStackTrace()
            null
        }
    }

    private fun runDetections(bitmap: Bitmap) {
        cameraExecutor.execute {
            val detections = yolo.infer(bitmap)

            runOnUiThread {
                // 화면에 박스 그리기
                overlay.setDetections(
                    detections = detections,
                    srcWidth = bitmap.width,
                    srcHeight = bitmap.height,
                    labels = labels
                )

                //  TTS로 결과 읽기
                speakDetections(detections)
            }
        }
    }

    //  YOLO 탐지 결과를 음성으로 읽기
    private fun speakDetections(detections: List<YoloOrt.Detection>) {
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
                if (count == 1) "1 $label" else "$count ${label}s"
            }

        val text = "Detected " + parts.joinToString(", ")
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

