package pe.unmsm.braillescan

import android.app.Application
import android.graphics.Bitmap
import android.graphics.ColorSpace
import android.graphics.ImageDecoder
import android.graphics.Matrix
import android.graphics.RectF
import android.net.Uri
import android.os.Handler
import android.os.Looper
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.LiveData
import androidx.lifecycle.MutableLiveData
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.Future
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.roundToInt

internal enum class Screen {
    HOME, OPENING, REVIEW, CROP, ANALYSIS, CHECK, UNREADABLE, READING, EDIT,
    TRANSLATE, SETTINGS, VOICE, SIZE, LANGUAGE, PACKS, HELP, PRIVACY
}

internal data class Language(val code: String, val name: String, val voiceTag: String = code)

internal val inputLanguages = listOf(Language("es", "Español", "es-PE"), Language("en", "Inglés", "en-US"),
    Language("und", "Solo braille"))
internal val outputLanguages = listOf(Language("en", "Inglés", "en-US"), Language("es", "Español", "es-PE"),
    Language("pt", "Portugués", "pt-BR"), Language("fr", "Francés", "fr-FR"), Language("de", "Alemán", "de-DE"),
    Language("it", "Italiano", "it-IT"), Language("ru", "Ruso", "ru-RU"),
    Language("zh", "Chino", "zh-CN"), Language("ar", "Árabe", "ar-SA"))

internal class ScanModel(private val app: Application) : AndroidViewModel(app) {
    private val prefs = app.getSharedPreferences("braillescan", Application.MODE_PRIVATE)
    private val ui = Handler(Looper.getMainLooper())
    private val worker = Executors.newSingleThreadExecutor { task ->
        Thread(null, task, "BrailleScan OCR", NativeOcr.WORKER_STACK_BYTES)
    }
    private val changed = MutableLiveData(0)
    val changes: LiveData<Int> = changed
    private val nativeOcr = NativeOcr(app)
    private var job: Future<*>? = null
    private var pendingCapture: File? = null
    private var loadedCapture: File? = null
    private var originalPhoto: Uri? = null
    private var revision = 0
    private var packsOrigin = Screen.SETTINGS
    private var offline: OfflineLanguages? = null
    private var translationRequest: Int? = null
    private var translationVersion = 0
    private var decisionOpen = false
    private var deferredResult: (() -> Unit)? = null

    var screen = Screen.HOME
        private set
    private var settingsOrigin = Screen.HOME
    private var galleryOrigin = Screen.HOME
    var photo: Bitmap? = null
        private set
    var crop = fullFrame()
        private set
    var draftCrop = fullFrame()
    var page: Lectura? = null
        private set
    var original = ""
        private set
    var text = ""
        private set
    var textDraft = ""
    var showBraille = false
        private set
    var scanLanguage = inputLanguages.first()
        private set
    var error = ""
        private set
    var translated = ""
        private set
    var translationError = ""
        private set
    var translating = false
        private set
    var target = outputLanguages.firstOrNull { it.code == prefs.getString("target", "en") }
        ?: outputLanguages.first()
        private set

    var dark = prefs.getBoolean("dark", false)
        private set
    var fontSize = prefs.getInt("size", 1).coerceIn(0, 2)
        private set
    var speed = prefs.getFloat("speed", 1f).coerceIn(.6f, 1.6f)
        private set
    var language = inputLanguages.firstOrNull { it.code == prefs.getString("brailleLanguage", "es") }
        ?: inputLanguages.first()
        private set
    var ocrMode = OcrMode.entries.firstOrNull { it.name == prefs.getString("ocrMode", null) }
        ?: OcrMode.GENERAL
        private set

    var captura = Captura.FOTO
        private set

    fun seleccionarEntrada(value: Captura) {
        captura = value
        refresh()
    }

    val cropApplied get() = crop != fullFrame()
    val unsavedCrop get() = draftCrop != crop
    val unsavedText get() = textDraft != text
    val hasCorrections get() = text != original

    fun show(next: Screen) {
        screen = next
        refresh()
    }

    private fun refresh() { changed.value = (changed.value ?: 0) + 1 }

    fun home() {
        abortWork()
        discardReading()
        clearOriginal()
        photo = null
        crop = fullFrame()
        show(Screen.HOME)
    }

    private fun discardReading() {
        page = null
        original = ""
        text = ""
        textDraft = ""
        error = ""
        stopTranslation()
        translated = ""
        translationError = ""
    }

    private fun clearOriginal() {
        loadedCapture?.delete()
        loadedCapture = null
        originalPhoto = null
    }

    private fun abortWork() {
        revision++
        decisionOpen = false
        deferredResult = null
        job?.cancel(true)
        job = null
        pendingCapture?.delete()
        pendingCapture = null
    }

    fun cancelOpen() {
        abortWork()
        show(galleryOrigin)
    }

    fun load(uri: Uri, restoreOnError: Screen, temporary: File? = null) {
        abortWork()
        val token = revision
        galleryOrigin = restoreOnError
        pendingCapture = temporary
        show(Screen.OPENING)
        job = worker.submit {
            val result = runCatching {
                ImageDecoder.decodeBitmap(ImageDecoder.createSource(app.contentResolver, uri)) { decoder, info, _ ->
                    decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                    decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB))
                    val ratio = minOf(1.0, 2400.0 / maxOf(info.size.width, info.size.height))
                    decoder.setTargetSize((info.size.width * ratio).roundToInt().coerceAtLeast(1),
                        (info.size.height * ratio).roundToInt().coerceAtLeast(1))
                }
            }
            ui.post {
                if (token != revision) {
                    result.getOrNull()?.recycle()
                    temporary?.delete()
                    return@post
                }
                pendingCapture = null
                result.onSuccess {
                    clearOriginal()
                    loadedCapture = temporary
                    captura = Captura.FOTO
                    originalPhoto = uri
                    photo = it
                    crop = fullFrame()
                    discardReading()
                    show(Screen.REVIEW)
                }.onFailure {
                    temporary?.delete()
                    error = "No se pudo abrir la foto. Elige otra imagen."
                    show(restoreOnError)
                }
            }
            if (result.isSuccess && !Thread.currentThread().isInterrupted) {
                runCatching { nativeOcr.prepare() }
            }
        }
    }

    fun openCrop() {
        draftCrop = RectF(crop)
        show(Screen.CROP)
    }

    fun applyCrop() {
        if (unsavedCrop) {
            crop = RectF(draftCrop)
            discardReading()
        }
        show(Screen.REVIEW)
    }

    fun rotate() {
        val input = photo ?: return
        photo = Bitmap.createBitmap(input, 0, 0, input.width, input.height,
            Matrix().apply { postRotate(90f) }, true)
        clearOriginal()
        val r = crop
        crop = RectF(1f - r.bottom, r.left, 1f - r.top, r.right)
        discardReading()
        show(Screen.REVIEW)
    }

    fun analyze() {
        if (screen != Screen.REVIEW) return
        val input = photo ?: return
        abortWork()
        discardReading()
        val rect = RectF(crop)
        val uri = originalPhoto?.takeIf { rect == fullFrame() }
        val mode = ocrMode
        val selected = captura
        val profile = if (selected == Captura.FOTO) mode.profile else selected.profile
        val source = if (selected == Captura.FRENTE || selected == Captura.REVERSO) inputLanguages.first { it.code == "und" } else language
        val token = revision
        show(Screen.ANALYSIS)
        job = worker.submit {
            val result = runCatching {
                val part = cropBitmap(input, rect)
                try {
                    nativeOcr.recognize(profile, uri?.let {
                        { app.contentResolver.openInputStream(it) }
                    }, part)
                } finally {
                    if (part !== input) part.recycle()
                }
            }
            ui.post {
                if (token != revision || screen != Screen.ANALYSIS) return@post
                val complete = { completeAnalysis(result, source) }
                if (decisionOpen) deferredResult = complete else complete()
            }
        }
    }

    private fun completeAnalysis(result: Result<Lectura>, source: Language) {
        result.onSuccess { lectura ->
            if (lectura.celdas == 0 || lectura.braille.none { it in '\u2801'..'\u283f' }) {
                error = "No se encontraron celdas suficientes. Prueba un encuadre con margen alrededor de los puntos y luz lateral."
                show(Screen.UNREADABLE)
                return@onSuccess
            }
            page = lectura
            scanLanguage = source
            original = if (source.code == "und") "" else BrailleTexto.convertir(lectura.braille, source.code)
            text = original
            showBraille = source.code == "und"
            val needsReview = lectura.revisar ||
                lectura.braille.count { it == '\uFFFD' } * 10 > lectura.celdas
            show(if (needsReview) Screen.CHECK else Screen.READING)
        }.onFailure {
            android.util.Log.e("BrailleScan", "No se pudo reconocer la página", it)
            error = "No se pudo analizar la foto. Vuelve a intentarlo."
            show(Screen.UNREADABLE)
        }
    }

    fun selectOcrMode(mode: OcrMode) {
        ocrMode = mode
        prefs.edit().putString("ocrMode", mode.name).apply()
        refresh()
    }

    fun setAnalysisDecision(open: Boolean) {
        decisionOpen = open
        if (!open) {
            val pending = deferredResult
            deferredResult = null
            pending?.invoke()
        }
    }

    fun cancelAnalysis() {
        abortWork()
        show(Screen.REVIEW)
    }

    fun selectTab(braille: Boolean) {
        showBraille = braille
        refresh()
    }

    fun openEditor() {
        textDraft = text
        show(Screen.EDIT)
    }

    fun applyText() {
        val updated = textDraft.trim()
        if (text != updated) {
            text = updated
            stopTranslation()
            translated = ""
            translationError = ""
        }
        show(Screen.READING)
    }

    fun openSettings() {
        settingsOrigin = screen
        show(Screen.SETTINGS)
    }

    fun closeSettings() = show(settingsOrigin)
    fun setDark(value: Boolean) {
        dark = value
        prefs.edit().putBoolean("dark", value).apply()
        refresh()
    }
    fun setSize(value: Int) {
        fontSize = value
        prefs.edit().putInt("size", value).apply()
    }
    fun setSpeed(value: Float) {
        speed = value
        prefs.edit().putFloat("speed", value).apply()
    }
    fun setLanguage(value: Language) {
        language = value
        prefs.edit().putString("brailleLanguage", value.code).apply()
    }

    fun getOfflineLanguages(): OfflineLanguages =
        offline?.takeUnless { it.closed } ?: OfflineLanguages(app).also { offline = it }

    fun openPacks() {
        packsOrigin = screen
        show(Screen.PACKS)
    }

    fun closePacks() = show(packsOrigin)

    fun openTranslation() {
        if (text.isBlank() || scanLanguage.code == "und") return
        show(Screen.TRANSLATE)
        if (!translating && translated.isBlank()) translate(target)
    }

    fun selectTarget(language: Language) {
        if (target != language) translate(language)
    }

    fun translate(language: Language) {
        val source = scanLanguage.code
        if (source == "und" || text.isBlank()) return
        val input = text
        stopTranslation()
        val version = translationVersion
        translated = ""
        translationError = ""
        target = language
        prefs.edit().putString("target", language.code).apply()
        if (source == language.code) {
            translated = input
            refresh()
            return
        }
        val languages = runCatching { getOfflineLanguages() }.getOrElse {
            translationError = "Android no pudo iniciar el motor de traducción."
            refresh()
            return
        }
        translating = true
        refresh()
        translationRequest = languages.translate(source, language.code, input) { result ->
            if (version == translationVersion) {
                translationRequest = null
                translating = false
                translated = result.orEmpty()
                translationError = if (translated.isBlank()) "No se pudo traducir el texto." else ""
                if (screen == Screen.TRANSLATE) refresh()
            }
        }
    }

    private fun stopTranslation() {
        translationVersion++
        translationRequest?.let { offline?.cancelTranslation(it) }
        translationRequest = null
        translating = false
    }

    override fun onCleared() {
        clearOriginal()
        abortWork()
        stopTranslation()
        offline?.close()
        worker.shutdown()
        super.onCleared()
    }
}

internal fun fullFrame() = RectF(0f, 0f, 1f, 1f)

internal fun cropBitmap(bitmap: Bitmap, frame: RectF): Bitmap {
    val left = floor(bitmap.width * frame.left).toInt().coerceIn(0, bitmap.width - 1)
    val top = floor(bitmap.height * frame.top).toInt().coerceIn(0, bitmap.height - 1)
    val right = ceil(bitmap.width * frame.right).toInt().coerceIn(left + 1, bitmap.width)
    val bottom = ceil(bitmap.height * frame.bottom).toInt().coerceIn(top + 1, bitmap.height)
    return Bitmap.createBitmap(bitmap, left, top, right - left, bottom - top)
}
