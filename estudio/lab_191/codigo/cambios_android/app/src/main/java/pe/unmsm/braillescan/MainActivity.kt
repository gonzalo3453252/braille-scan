package pe.unmsm.braillescan

import android.app.AlertDialog
import android.app.Dialog
import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.drawable.ColorDrawable
import android.net.Uri
import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.Window
import android.view.WindowManager
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.PopupMenu
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.core.content.FileProvider
import androidx.core.view.WindowCompat
import androidx.core.view.doOnLayout
import androidx.core.widget.doAfterTextChanged
import java.io.File
import java.text.DecimalFormat
import java.text.DecimalFormatSymbols
import java.util.Locale
import kotlin.math.roundToInt

class MainActivity : ComponentActivity() {
    private val model: ScanModel by viewModels()
    private lateinit var ui: ScanUi
    private lateinit var content: LinearLayout
    private lateinit var pinnedHeader: LinearLayout
    private lateinit var pinnedActions: LinearLayout
    private var rememberedScroll = 0
    private var reader: ScrollView? = null
    private lateinit var speech: Speech
    private var cameraFile: File? = null
    private var pickerOpen = false
    private var sourceForPicker = Screen.HOME
    private var sizeOrigin = Screen.SETTINGS
    private var activeDialog: Dialog? = null
    private var rendered: Screen? = null
    private var speechStopped = false

    private val picker = registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        pickerOpen = false
        if (uri != null) model.load(uri, sourceForPicker)
    }
    private val camera = registerForActivityResult(ActivityResultContracts.TakePicture()) { success ->
        val file = cameraFile
        cameraFile = null
        if (file != null && success && file.length() > 0) {
            model.load(fileUri(file), sourceForPicker, file)
        } else {
            file?.delete()
            if (success) notice("La cámara devolvió una foto vacía. Inténtalo de nuevo.")
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        cameraFile = savedInstanceState?.getString("cameraFile")?.let { File(cacheDir, "capturas/$it") }
        pickerOpen = savedInstanceState?.getBoolean("pickerOpen") ?: false
        sourceForPicker = savedInstanceState?.getString("pickerSource")?.let(Screen::valueOf) ?: Screen.HOME
        sizeOrigin = savedInstanceState?.getString("sizeOrigin")?.let(Screen::valueOf) ?: Screen.SETTINGS
        File(cacheDir, "capturas").listFiles()?.forEach { old ->
            if (old != cameraFile && old.lastModified() < System.currentTimeMillis() - 86_400_000L) old.delete()
        }
        speech = createSpeech()
        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                if (model.screen == Screen.HOME) {
                    isEnabled = false
                    onBackPressedDispatcher.onBackPressed()
                } else back()
            }
        })
        model.changes.observe(this) { render() }
    }

    private fun createSpeech() = Speech(this) {
        if (!isDestroyed && model.screen in setOf(Screen.READING, Screen.TRANSLATE)) render()
    }

    override fun onSaveInstanceState(outState: Bundle) {
        cameraFile?.let { outState.putString("cameraFile", it.name) }
        outState.putBoolean("pickerOpen", pickerOpen)
        outState.putString("pickerSource", sourceForPicker.name)
        outState.putString("sizeOrigin", sizeOrigin.name)
        super.onSaveInstanceState(outState)
    }

    override fun onStart() {
        super.onStart()
        if (rendered != null && (speechStopped || model.screen == Screen.TRANSLATE)) render()
        speechStopped = false
    }

    override fun onStop() {
        if (::speech.isInitialized) {
            speechStopped = speech.state != SpeechState.IDLE
            speech.reset()
        }
        super.onStop()
    }

    override fun onDestroy() {
        activeDialog?.dismiss()
        if (::speech.isInitialized) speech.close()
        super.onDestroy()
    }

    private fun fileUri(file: File): Uri = FileProvider.getUriForFile(this, "$packageName.capturas", file)

    private fun takePicture() {
        if (cameraFile != null || pickerOpen) return
        sourceForPicker = model.screen
        var file: File? = null
        runCatching {
            val folder = File(cacheDir, "capturas").apply { mkdirs() }
            val capture = File.createTempFile("pagina-", ".jpg", folder)
            file = capture
            cameraFile = capture
            camera.launch(fileUri(capture))
        }.onFailure {
            file?.delete()
            cameraFile = null
            notice("No hay una cámara disponible. Puedes elegir una imagen de la galería.")
        }
    }

    private fun openPicker() {
        if (cameraFile != null || pickerOpen) return
        sourceForPicker = model.screen
        pickerOpen = true
        runCatching { picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) }
            .onFailure {
                pickerOpen = false
                notice("No se pudo abrir la galería de este dispositivo.")
            }
    }

    private fun render() {
        val screen = model.screen
        val keepScroll = rendered == screen && screen in setOf(Screen.READING, Screen.PACKS, Screen.TRANSLATE)
        rememberedScroll = if (keepScroll) reader?.scrollY ?: 0 else 0
        if (rendered != screen && ::speech.isInitialized) speech.reset()
        rendered = screen
        ui = ScanUi(this, Palette(model.dark))
        val c = ui.colors
        window.statusBarColor = c.background
        window.navigationBarColor = c.background
        WindowCompat.getInsetsController(window, window.decorView).apply {
            isAppearanceLightStatusBars = !c.dark
            isAppearanceLightNavigationBars = !c.dark
        }
        val root = ui.column().apply { setBackgroundColor(c.background) }
        root.addView(topbar(screen), LinearLayout.LayoutParams(-1, -2))
        root.addView(ui.rule(), LinearLayout.LayoutParams(-1, ui.dp(1)))
        val compact = resources.configuration.screenHeightDp < 630
        val width = if (resources.configuration.screenWidthDp > 600) ui.dp(560) else -1
        val inset = ui.dp(if (resources.configuration.screenWidthDp < 360) 16 else 24)
        pinnedHeader = ui.column().apply { setPadding(inset, 0, inset, 0) }
        pinnedActions = ui.column()
        root.addView(centered(pinnedHeader, width))
        content = ui.column().apply {
            setPadding(inset, ui.dp(if (compact || screen == Screen.READING) 12 else 20),
                inset, ui.dp(if (compact) 14 else 22))
        }
        val verticallyCentered = screen in setOf(Screen.HOME, Screen.ANALYSIS)
        val center = centered(content, width, if (verticallyCentered) Gravity.CENTER else Gravity.TOP)
        val scroll = ScrollView(this).apply {
            isFillViewport = true
            addView(center, FrameLayout.LayoutParams(-1, -2))
        }
        reader = scroll
        root.addView(scroll, LinearLayout.LayoutParams(-1, 0, 1f))
        root.addView(centered(pinnedActions, width))
        setContentView(root)
        if (rememberedScroll > 0) scroll.post { scroll.scrollTo(0, rememberedScroll) }

        when (screen) {
            Screen.HOME -> home()
            Screen.OPENING -> loading("Abriendo la foto…")
            Screen.REVIEW -> review()
            Screen.CROP -> crop()
            Screen.ANALYSIS -> analysis()
            Screen.CHECK -> failedScan(true)
            Screen.UNREADABLE -> failedScan(false)
            Screen.READING -> reading()
            Screen.EDIT -> edit()
            Screen.TRANSLATE -> translation()
            Screen.SETTINGS -> settings()
            Screen.VOICE -> voiceSettings()
            Screen.SIZE -> sizeSettings()
            Screen.LANGUAGE -> languageSettings()
            Screen.PACKS -> languagePacks()
            Screen.HELP -> help()
            Screen.PRIVACY -> privacy()
        }
        if (screen == Screen.READING || screen == Screen.TRANSLATE) {
            fitReadingActions(scroll, content, pinnedActions)
        }
        if (model.error.isNotBlank() && screen in setOf(Screen.HOME, Screen.REVIEW)) {
            val message = ui.text(model.error, 14, true, c.onCaution).apply {
                setPadding(ui.dp(12), ui.dp(10), ui.dp(12), ui.dp(10))
                background = ui.background(c.caution)
                accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE
            }
            content.addView(message, 0, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = ui.dp(12) })
        }
    }

    private fun centered(view: View, width: Int, verticalGravity: Int = Gravity.TOP) =
        FrameLayout(this).apply {
            addView(view, FrameLayout.LayoutParams(width, -2, verticalGravity or Gravity.CENTER_HORIZONTAL))
        }

    private fun topbar(screen: Screen): View {
        val title = when (screen) {
            Screen.HOME, Screen.OPENING, Screen.ANALYSIS -> "Braille Scan"
            Screen.REVIEW -> "Revisar foto"
            Screen.CROP -> "Recortar foto"
            Screen.CHECK, Screen.READING -> "Lectura"
            Screen.UNREADABLE -> "No se pudo leer"
            Screen.EDIT -> "Corregir texto"
            Screen.TRANSLATE -> "Traducir"
            Screen.SETTINGS -> "Ajustes"
            Screen.VOICE -> "Velocidad de voz"
            Screen.SIZE -> "Tamaño de lectura"
            Screen.LANGUAGE -> "Idioma braille"
            Screen.PACKS -> "Idiomas sin conexión"
            Screen.HELP -> "Ayuda de captura"
            Screen.PRIVACY -> "Política de privacidad"
        }
        val bar = ui.row().apply { setPadding(ui.dp(12), ui.dp(8), ui.dp(12), ui.dp(8)) }
        if (screen == Screen.HOME || screen == Screen.ANALYSIS || screen == Screen.OPENING) {
            val mark = ImageView(this).apply {
                setImageResource(R.drawable.braille_mark)
                importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
            }
            bar.addView(mark, LinearLayout.LayoutParams(ui.dp(27), ui.dp(27)).apply {
                marginStart = ui.dp(12)
                marginEnd = ui.dp(8)
            })
            bar.addView(ui.text(title, 22, true).apply { isAccessibilityHeading = true },
                LinearLayout.LayoutParams(0, -2, 1f))
            if (screen == Screen.HOME) bar.addView(
                ui.button("Ajustes", icon = Icon.GEAR, iconOnly = true) { model.openSettings() },
                LinearLayout.LayoutParams(ui.dp(48), -2))
            return bar.apply { minimumHeight = ui.dp(64) }
        }

        bar.addView(ui.button("Volver", icon = Icon.BACK, iconOnly = true, onClick = ::back),
            LinearLayout.LayoutParams(ui.dp(48), -2))
        bar.addView(ui.text(title, 22, true).apply { gravity = Gravity.CENTER; isAccessibilityHeading = true },
            LinearLayout.LayoutParams(0, -2, 1f))
        if (screen == Screen.READING) {
            val more = ui.button("Acciones de la página", icon = Icon.MORE, iconOnly = true) {}
            more.setOnClickListener { readingMenu(more) }
            bar.addView(more, LinearLayout.LayoutParams(ui.dp(48), -2))
        } else bar.addView(View(this), LinearLayout.LayoutParams(ui.dp(48), ui.dp(48)))
        return bar
    }

    private fun add(view: View, margin: Int = 0, height: Int = ViewGroup.LayoutParams.WRAP_CONTENT) {
        content.addView(view, LinearLayout.LayoutParams(-1, if (height >= 0) ui.dp(height) else height)
            .apply { topMargin = ui.dp(margin) })
    }

    private fun heading(title: String, margin: Int = 0) =
        add(ui.text(title, 27, true).apply { isAccessibilityHeading = true }, margin)

    private fun subtitle(text: String, margin: Int = 8) =
        add(ui.text(text, 16, false, ui.colors.muted), margin)

    private fun central(view: View, margin: Int, maxWidth: Int = 276) {
        val frame = FrameLayout(this)
        frame.addView(view, FrameLayout.LayoutParams(
            ui.dp(minOf(maxWidth, (resources.configuration.screenWidthDp - 48).coerceAtLeast(150))),
            -2, Gravity.CENTER))
        add(frame, margin)
    }

    private fun preview(scanning: Boolean = false, margin: Int = 14) {
        val viewport = resources.configuration.screenHeightDp
        val size = if (model.screen == Screen.HOME) (viewport - 340).coerceIn(154, 360)
            else (viewport / 2 - 48).coerceIn(150, 324)
        add(PagePreview(this, ui.colors, model.photo, model.crop, scanning), margin, size)
    }

    private fun home() {
        heading("Escanea una página")
        subtitle("Encuadra toda la hoja y enfoca los puntos.")
        preview()
        add(ui.pair(
            ui.button("Tomar foto", ButtonStyle.OUTLINE, Icon.CAMERA, minDp = 52, onClick = ::takePicture),
            ui.button("Galería", ButtonStyle.OUTLINE, Icon.GALLERY, minDp = 52, onClick = ::openPicker)
        ), 16)
    }

    private fun review() {
        subtitle(when (model.captura) {
            Captura.FOTO -> "Revisa que la hoja esté completa y nítida."
            Captura.FRENTE, Captura.REVERSO -> "Escaneo recto a 200 ppp. La salida conserva el orden de la imagen y se muestra en braille."
            Captura.AISLADA -> "Una sola letra latina vertical, con sombra arriba y luz abajo. No uses páginas ni tinta."
            Captura.IBERO -> "Solo para recortes como los de Iberoamericano. Usa las etiquetas de esa colección."
        }, 0)
        preview()
        add(ui.pair(
            ui.button("Girar 90°", icon = Icon.ROTATE) { protectCorrections(model::rotate) },
            ui.button("Recortar", icon = Icon.CROP) { model.openCrop() }
        ), 10)
        add(option("Tipo de entrada", model.captura.title, click = ::chooseCapture), 6)
        if (model.captura == Captura.FOTO) add(option("Modo de lectura", model.ocrMode.title, click = ::chooseOcrMode), 6)
        central(ui.button("Analizar foto", ButtonStyle.PRIMARY) { protectCorrections(model::analyze) }, 10)
        central(ui.button("Cambiar foto", icon = Icon.GALLERY, onClick = ::changePhoto), 6, 200)
    }

    private fun chooseCapture() {
        val items = Captura.entries
        AlertDialog.Builder(this)
            .setTitle("Tipo de entrada")
            .setSingleChoiceItems(items.map { it.title }.toTypedArray(), model.captura.ordinal) { dialog, index ->
                dialog.dismiss()
                model.seleccionarEntrada(items[index])
            }
            .setNegativeButton("Cancelar", null)
            .show()
    }

    private fun chooseOcrMode() {
        val modes = OcrMode.entries
        AlertDialog.Builder(this)
            .setTitle("Modo de lectura")
            .setSingleChoiceItems(modes.map { it.title }.toTypedArray(), model.ocrMode.ordinal) { dialog, index ->
                dialog.dismiss()
                model.selectOcrMode(modes[index])
            }
            .setNegativeButton("Cancelar", null)
            .show()
    }

    private fun crop() {
        val photo = model.photo ?: return
        subtitle("Arrastra las esquinas para ajustar el marco.", 0)
        val view = CropPreview(this, photo, model.draftCrop) { model.draftCrop = it }.apply {
            background = ui.background(ui.colors.photo, 16)
            clipToOutline = true
        }
        add(view, 12, minOf(372, maxOf(228, resources.configuration.screenHeightDp / 2 - 20)))
        add(ui.row().apply {
            addView(ui.button("Restablecer") { view.reset() }, LinearLayout.LayoutParams(-2, -2))
        }, 8)
        add(ui.pair(
            ui.button("Cancelar", ButtonStyle.OUTLINE, onClick = ::cancelCrop),
            ui.button("Aplicar", ButtonStyle.PRIMARY) {
                if (model.unsavedCrop) protectCorrections(model::applyCrop) else model.applyCrop()
            }
        ), 6)
    }

    private fun cancelCrop() {
        if (model.unsavedCrop) confirm("¿Salir sin aplicar?") { model.show(Screen.REVIEW) }
        else model.show(Screen.REVIEW)
    }

    private fun changePhoto() {
        val message = when {
            model.hasCorrections && model.cropApplied -> "Perderás el recorte y las correcciones del texto."
            model.hasCorrections -> "Perderás las correcciones del texto."
            model.cropApplied -> "Perderás el recorte actual."
            else -> null
        }
        if (message != null) confirm("¿Cambiar la foto?", message, onYes = ::openPicker) else openPicker()
    }

    private fun protectCorrections(action: () -> Unit) {
        if (model.hasCorrections) {
            confirm("¿Descartar las correcciones?", "Se perderán los cambios en el texto.", onYes = action)
        } else action()
    }

    private fun analysis() {
        preview(true, 10)
        add(ui.text("Analizando la foto", 27, true).apply {
            gravity = Gravity.CENTER; isAccessibilityHeading = true
            accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE
        }, 22)
        add(ui.text("Reconociendo puntos y renglones en este dispositivo.", color = ui.colors.muted)
            .apply { gravity = Gravity.CENTER }, 8)
        central(ui.button("Cancelar", ButtonStyle.OUTLINE, Icon.CLOSE, onClick = ::confirmAbort), 18, 154)
    }

    private fun confirmAbort() {
        model.setAnalysisDecision(true)
        confirm("¿Cancelar el análisis?", onClose = { model.setAnalysisDecision(false) },
            onYes = { model.cancelAnalysis() })
    }

    private fun failedScan(partial: Boolean) {
        if (partial) {
            add(ui.text("Revisa esta lectura", 20, true, ui.colors.onCaution).apply {
                background = ui.background(ui.colors.caution, 10)
                setPadding(ui.dp(14), ui.dp(12), ui.dp(14), ui.dp(12))
                isAccessibilityHeading = true
            })
            subtitle("Algunas celdas son dudosas. Compara el texto con la foto.")
        } else {
            heading("Revisa la foto")
            subtitle(model.error.ifBlank { "Enfoca los puntos y toma otra foto." })
        }
        preview()
        if (partial) add(ui.pair(
            ui.button("Cambiar foto", ButtonStyle.PRIMARY, onClick = ::changePhoto),
            ui.button("Ver lectura", ButtonStyle.OUTLINE) { model.show(Screen.READING) }), 16)
        else {
            central(ui.button("Revisar encuadre o modo") { model.show(Screen.REVIEW) }, 10)
            central(ui.button("Tomar otra foto", ButtonStyle.PRIMARY, Icon.CAMERA, onClick = ::takePicture), 16)
            central(ui.button("Cambiar foto", icon = Icon.GALLERY, onClick = ::changePhoto), 4, 200)
        }
    }

    private fun reading() {
        val data = model.page ?: return
        val canReadText = model.scanLanguage.code != "und"
        if (canReadText) {
            pinnedHeader.addView(ui.pair(
                tab("Texto", !model.showBraille) {
                    reader?.scrollTo(0, 0)
                    model.selectTab(false)
                },
                tab("Braille", model.showBraille) {
                    reader?.scrollTo(0, 0)
                    model.selectTab(true)
                }
            ).apply { isBaselineAligned = false }, LinearLayout.LayoutParams(-1, -2))
            pinnedHeader.addView(ui.rule(), LinearLayout.LayoutParams(-1, ui.dp(1)))
        }
        if (model.showBraille) {
            subtitle("Renglones", 12)
            data.braille.lineSequence().filter { it.isNotBlank() }.forEachIndexed { i, line ->
                add(ui.text("Renglón ${i + 1}", 14, true, ui.colors.muted), 14)
                val braid = ui.text(line, listOf(27, 32, 37)[model.fontSize]).apply {
                    typeface = android.graphics.Typeface.DEFAULT
                    setTextIsSelectable(true)
                }
                add(braid, 5)
            }
        } else {
            subtitle("${model.scanLanguage.name} · Texto preliminar", 0)
            add(ui.text(model.text.ifBlank { "Texto de la página vacío." }, listOf(20, 23, 27)[model.fontSize])
                .apply { setTextIsSelectable(true) }, 10)
            if ('\uFFFD' in model.text) subtitle("El símbolo � marca una celda que necesita revisión.", 10)
        }
        if (canReadText && model.text.isNotBlank()) {
            val actions = actionStrip()
            speechStatus(actions)
            actions.addView(ui.pair(
                speechButton(model.text, model.scanLanguage.voiceTag),
                ui.button("Traducir", ButtonStyle.OUTLINE, Icon.TRANSLATE) { model.openTranslation() }
            ), LinearLayout.LayoutParams(-1, -2))
        }
    }

    private fun fitReadingActions(scroll: ScrollView, result: LinearLayout, actions: LinearLayout) {
        if (actions.childCount == 0) return
        val gap = ui.dp(18)
        scroll.doOnLayout {
            if (result.height + gap > scroll.height) return@doOnLayout
            (actions.parent as ViewGroup).removeView(actions)
            val buttons = actions.getChildAt(1)
            buttons.setPadding(0, buttons.paddingTop, 0, buttons.paddingBottom)
            result.addView(actions, LinearLayout.LayoutParams(-1, -2).apply { topMargin = gap })
        }
    }

    private fun actionStrip(): LinearLayout {
        pinnedActions.addView(ui.rule(), LinearLayout.LayoutParams(-1, ui.dp(1)))
        val inset = ui.dp(if (resources.configuration.screenWidthDp < 360) 16 else 24)
        return ui.column().apply {
            setPadding(inset, ui.dp(10), inset, ui.dp(12))
            pinnedActions.addView(this, LinearLayout.LayoutParams(-1, -2))
        }
    }

    private fun tab(label: String, selected: Boolean, click: () -> Unit): View = ui.column().apply {
        addView(ui.button(label, onClick = click).apply { isSelected = selected; isActivated = selected },
            LinearLayout.LayoutParams(-1, -2))
        addView(View(context).apply {
            setBackgroundColor(if (selected) ui.colors.ink else Color.TRANSPARENT)
        }, LinearLayout.LayoutParams(-1, ui.dp(2)))
    }

    private fun speechStatus(actions: LinearLayout) {
        val message = speech.error ?: when (speech.state) {
            SpeechState.PREPARING -> "Preparando audio…"
            SpeechState.PAUSED -> "Lectura pausada"
            else -> null
        }
        message?.let {
            actions.addView(ui.text(it, 14, false, ui.colors.muted).apply {
                accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE
            }, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = ui.dp(7) })
        }
    }

    private fun speechButton(text: String, language: String): View {
        val (label, icon) = when (speech.state) {
            SpeechState.IDLE -> "Escuchar" to Icon.SOUND
            SpeechState.PREPARING -> "Cancelar audio" to Icon.CLOSE
            SpeechState.PLAYING -> "Pausar" to Icon.PAUSE
            SpeechState.PAUSED -> "Continuar" to Icon.PLAY
        }
        return ui.button(label, ButtonStyle.PRIMARY, icon) { speech.toggle(text, language, model.speed) }
    }

    private fun readingMenu(anchor: View) {
        PopupMenu(dialogContext(), anchor, Gravity.END).apply {
            menu.add(0, 1, 0, "Ver foto analizada")
            if (model.scanLanguage.code != "und") menu.add(0, 2, 1, "Corregir texto")
            menu.add(0, 3, 2, "Tamaño de lectura")
            menu.add(0, 4, 3, "Escanear otra página")
            setOnMenuItemClickListener {
                when (it.itemId) {
                    1 -> showOriginal()
                    2 -> model.openEditor()
                    3 -> { sizeOrigin = Screen.READING; model.show(Screen.SIZE) }
                    4 -> protectCorrections(model::home)
                }
                true
            }
            show()
        }
    }

    private fun showOriginal() {
        customDialog("Foto analizada") { box, dialog ->
            box.addView(PagePreview(this, ui.colors, model.photo, model.crop),
                LinearLayout.LayoutParams(-1, ui.dp(280)).apply { topMargin = ui.dp(12) })
            box.addView(ui.button("Cerrar", ButtonStyle.OUTLINE) { dialog.dismiss() },
                LinearLayout.LayoutParams(-1, -2).apply { topMargin = ui.dp(12) })
        }
    }

    private fun edit() {
        add(ui.text("Texto", 15, true).apply { isAccessibilityHeading = true })
        val editor = EditText(this).apply {
            setText(model.textDraft)
            hint = "Texto de la página"
            contentDescription = "Texto de la página"
            setTextColor(ui.colors.ink)
            setHintTextColor(ui.colors.muted)
            textSize = listOf(18, 21, 24)[model.fontSize].toFloat()
            minLines = 5
            gravity = Gravity.TOP or Gravity.START
            inputType = android.text.InputType.TYPE_CLASS_TEXT or
                android.text.InputType.TYPE_TEXT_FLAG_MULTI_LINE or android.text.InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
            background = ui.background(ui.colors.surface, 10, ui.colors.stroke)
            val p = ui.dp(14)
            setPadding(p, p, p, p)
            doAfterTextChanged { model.textDraft = it.toString() }
        }
        add(editor, 7)
        add(ui.pair(
            ui.button("Aplicar", ButtonStyle.PRIMARY) { hideKeyboard(); model.applyText() },
            ui.button("Restaurar original") {
                if (model.textDraft != model.original) confirm("¿Restaurar el texto original?") {
                    editor.setText(model.original)
                }
            }
        ), 14)
    }

    private fun hideKeyboard() {
        val view = currentFocus ?: return
        getSystemService(android.view.inputmethod.InputMethodManager::class.java)
            ?.hideSoftInputFromWindow(view.windowToken, 0)
        view.clearFocus()
    }

    private fun translation() {
        if (model.translationError.isEmpty()) speech.prime(model.translated, model.target.voiceTag, model.speed)
        add(option("Idioma de destino", model.target.name, icon = Icon.TRANSLATE, click = ::pickTarget))
        add(ui.rule(), 0, 1)
        when {
            model.translating -> loading("Traduciendo en el dispositivo…", 22)
            model.translationError.isNotEmpty() -> {
                subtitle(model.translationError, 18)
                central(ui.button("Reintentar", ButtonStyle.OUTLINE) { model.translate(model.target) }, 14)
            }
            model.translated.isNotEmpty() -> {
                val label = if (model.target == model.scanLanguage) "Texto original"
                    else "Traducción automática sin conexión"
                add(ui.text(label, 15, true, ui.colors.muted), 17)
                add(ui.text(model.translated, listOf(20, 23, 27)[model.fontSize]).apply {
                    textLocale = Locale.forLanguageTag(model.target.voiceTag)
                    setTextIsSelectable(true)
                    textDirection = View.TEXT_DIRECTION_FIRST_STRONG
                    textAlignment = View.TEXT_ALIGNMENT_TEXT_START
                }, 8)
                val actions = actionStrip()
                speechStatus(actions)
                actions.addView(speechButton(model.translated, model.target.voiceTag),
                    LinearLayout.LayoutParams(-1, -2))
            }
        }
    }

    private fun pickTarget() {
        customDialog("Idioma de destino") { box, dialog ->
            val list = ui.column()
            outputLanguages.forEach { language ->
                val status = if (language == model.scanLanguage) "Idioma del texto" else null
                list.addView(option(language.name, status, checked = language == model.target) {
                    dialog.dismiss()
                    if (language != model.target) {
                        speech.reset()
                        model.selectTarget(language)
                    }
                }, LinearLayout.LayoutParams(-1, -2))
            }
            val maxHeight = (resources.configuration.screenHeightDp - 170).coerceIn(100, 460)
            val scroll = ScrollView(this).apply { addView(list) }
            box.addView(scroll, LinearLayout.LayoutParams(-1, ui.dp(maxHeight)).apply { topMargin = ui.dp(8) })
            box.addView(ui.button("Cerrar", ButtonStyle.OUTLINE) { dialog.dismiss() },
                LinearLayout.LayoutParams(-1, -2).apply { topMargin = ui.dp(12) })
        }
    }

    private fun languagePacks() {
        subtitle("${outputLanguages.size} de ${outputLanguages.size} idiomas disponibles sin conexión.", 0)
        subtitle("La traducción y las voces vienen incluidas. Si ya tienes una voz sin conexión en Android, se usa esa voz.")
        outputLanguages.forEach { language ->
            add(ui.rule(), 10, 1)
            add(ui.text(language.name, 16, true), 10)
            subtitle("Traducción y voz", 3)
        }
    }

    private fun settings() {
        add(ui.text("Lectura", 15, true, ui.colors.muted).apply { isAccessibilityHeading = true })
        add(option("Velocidad de voz", speedLabel(model.speed), icon = Icon.SOUND) { model.show(Screen.VOICE) }, 6)
        add(ui.rule(), 0, 1)
        add(option("Tamaño de lectura", listOf("Pequeño","Mediano","Grande")[model.fontSize]) {
            sizeOrigin = Screen.SETTINGS; model.show(Screen.SIZE)
        })
        add(ui.rule(), 0, 1)
        add(option("Idioma braille", model.language.name, icon = Icon.TRANSLATE) { model.show(Screen.LANGUAGE) })
        add(ui.rule(), 0, 1)
        add(option("Idiomas sin conexión", "Traducción y voces") { model.openPacks() })
        add(ui.text("Apariencia", 15, true, ui.colors.muted).apply { isAccessibilityHeading = true }, 20)
        add(darkModeSwitch(), 6)
        add(ui.rule(), 0, 1)
        add(ui.text("Privacidad y ayuda", 15, true, ui.colors.muted).apply { isAccessibilityHeading = true }, 20)
        add(option("Política de privacidad") { model.show(Screen.PRIVACY) }, 6)
        add(ui.rule(), 0, 1)
        add(option("Ayuda de captura") { model.show(Screen.HELP) })
    }

    private fun darkModeSwitch(): View = ui.row().apply {
        minimumHeight = ui.dp(60)
        setPadding(ui.dp(12), 0, ui.dp(12), 0)
        val moon = ImageView(this@MainActivity).apply {
            setImageDrawable(ui.icon(Icon.MOON, 24))
            importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
        }
        addView(moon, LinearLayout.LayoutParams(ui.dp(24), ui.dp(24)).apply { marginEnd = ui.dp(12) })
        val toggle = Switch(this@MainActivity).apply {
            text = "Modo oscuro"
            textSize = 16f
            typeface = android.graphics.Typeface.create(resources.getFont(R.font.atkinson), 700, false)
            setTextColor(ui.colors.ink)
            minimumHeight = ui.dp(56)
            switchMinWidth = ui.dp(46)
            isClickable = true
            isFocusable = true
            isChecked = model.dark
            trackDrawable = ui.background(if (model.dark) ui.colors.accent else ui.colors.switchTrack, 14).apply {
                setSize(ui.dp(46), ui.dp(28))
            }
            thumbDrawable = android.graphics.drawable.InsetDrawable(
                ui.background(if (model.dark) ui.colors.onAccent else Color.WHITE, 11), ui.dp(4)
            ).apply {
                val shape = drawable as android.graphics.drawable.GradientDrawable
                shape.setSize(ui.dp(20), ui.dp(20))
            }
            background = ui.ripple(Color.TRANSPARENT, 8, null, ui.colors.ink)
            setOnCheckedChangeListener { _, enabled -> model.setDark(enabled) }
        }
        addView(toggle, LinearLayout.LayoutParams(0, -2, 1f))
        setOnClickListener { toggle.performClick() }
        importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
    }

    private fun option(title: String, detail: String? = null, checked: Boolean? = null,
                       icon: Icon? = null, click: () -> Unit): View {
        return ui.row().apply {
            minimumHeight = ui.dp(56)
            setPadding(ui.dp(12), ui.dp(7), ui.dp(12), ui.dp(7))
            background = ui.ripple(if (checked == true) ui.colors.selected else Color.TRANSPARENT,
                8, null, ui.colors.ink)
            icon?.let { icon ->
                addView(ImageView(this@MainActivity).apply {
                    setImageDrawable(ui.icon(icon, 23))
                    importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
                }, LinearLayout.LayoutParams(ui.dp(24), ui.dp(24)).apply { marginEnd = ui.dp(12) })
            }
            val label = ui.column().apply {
                addView(ui.text(title, 17, true))
                if (detail != null) addView(ui.text(detail, 14, false, ui.colors.muted),
                    LinearLayout.LayoutParams(-1, -2).apply { topMargin = ui.dp(3) })
            }
            addView(label, LinearLayout.LayoutParams(0, -2, 1f))
            if (checked != false) addView(ImageView(this@MainActivity).apply {
                setImageDrawable(ui.icon(if (checked == true) Icon.CHECK else Icon.CHEVRON, 22))
                importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
            }, LinearLayout.LayoutParams(ui.dp(24), ui.dp(24)))
            contentDescription = listOfNotNull(title, detail, if (checked == true) "Seleccionado" else null)
                .joinToString(". ")
            isFocusable = true
            isSelected = checked == true
            setOnClickListener { click() }
        }
    }

    private fun speedLabel(value: Float): String {
        if (kotlin.math.abs(value - 1f) < .001f) return "Normal · 1×"
        return DecimalFormat("0.0#", DecimalFormatSymbols(Locale.forLanguageTag("es-PE"))).format(value) + "×"
    }

    private fun voiceSettings() {
        val label = ui.text(speedLabel(model.speed), 25, true).apply { gravity = Gravity.CENTER }
        add(label)
        val slider = SeekBar(this).apply {
            max = 100
            progress = ((model.speed - .6f) * 100).roundToInt().coerceIn(0, 100)
            minimumHeight = ui.dp(48)
            contentDescription = "Velocidad de la voz"
            progressTintList = ColorStateList.valueOf(ui.colors.accent)
            thumbTintList = ColorStateList.valueOf(ui.colors.accent)
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(bar: SeekBar, step: Int, user: Boolean) {
                    label.text = speedLabel(.6f + step / 100f)
                }
                override fun onStartTrackingTouch(bar: SeekBar) = Unit
                override fun onStopTrackingTouch(bar: SeekBar) = Unit
            })
        }
        add(slider, 14)
        add(ui.pair(ui.text("Más lenta", 14, color = ui.colors.muted),
            ui.text("Más rápida", 14, color = ui.colors.muted).apply { gravity = Gravity.END }))
        central(ui.button("Listo", ButtonStyle.PRIMARY) {
            model.setSpeed(.6f + slider.progress / 100f); model.show(Screen.SETTINGS)
        }, 26)
    }

    private fun sizeSettings() {
        subtitle("Ajusta el tamaño del texto y el braille.", 0)
        choices(listOf("Pequeño", "Mediano", "Grande"), model.fontSize) {
            model.setSize(it); model.show(sizeOrigin)
        }
    }

    private fun languageSettings() {
        subtitle("Se usará al escanear otra página.", 0)
        choices(inputLanguages.map { it.name }, inputLanguages.indexOf(model.language)) {
            model.setLanguage(inputLanguages[it]); model.show(Screen.SETTINGS)
        }
    }

    private fun choices(labels: List<String>, current: Int, apply: (Int) -> Unit) {
        var selected = current
        val list = ui.column()
        fun update() {
            list.removeAllViews()
            labels.forEachIndexed { i, title ->
                list.addView(option(title, checked = selected == i) { selected = i; update() },
                    LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = ui.dp(8) })
            }
        }
        update()
        add(list, 16)
        central(ui.button("Listo", ButtonStyle.PRIMARY) { apply(selected) }, 16)
    }

    private fun loading(message: String, top: Int = 32) {
        add(ui.row().apply {
            val spinner = ProgressBar(this@MainActivity).apply {
                indeterminateTintList = ColorStateList.valueOf(ui.colors.accent)
            }
            addView(spinner, LinearLayout.LayoutParams(ui.dp(26), ui.dp(26)).apply { marginEnd = ui.dp(12) })
            addView(ui.text(message).apply { accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE },
                LinearLayout.LayoutParams(0, -2, 1f))
        }, top)
    }

    private fun help() {
        info("Encuadra el braille", "Puedes leer una página o un recorte. Deja un poco de margen alrededor de los puntos y evita cortar las celdas.")
        info("Busca luz suave", "La luz lateral ayuda a ver el relieve. Evita sombras fuertes y reflejos.")
        info("Enfoca los puntos", "Mantén el móvil paralelo a la hoja y quieto antes de capturar.")
        info("Si el braille está en una pantalla", "Elige el archivo original en Galería. Las líneas de la pantalla y los reflejos pueden tapar puntos.")
        info("Revisa el resultado", "Puedes corregir el texto reconocido antes de escucharlo o traducirlo.")
        info("Traducción automática", "Braille Scan usa los modelos locales de Mozilla para traducir. Revisa el resultado si vas a compartirlo.")
    }

    private fun privacy() {
        info("Fotos", "El reconocimiento se ejecuta en este dispositivo. Las fotos se usan para la lectura actual.")
        info("Lectura y traducción", "La traducción y la voz se generan en el dispositivo. Para la voz, se usa el motor local de Android o una voz incluida en Braille Scan.")
        info("Preferencias", "El tema, el tamaño, la velocidad y los idiomas se guardan en este dispositivo.")
    }

    private fun info(title: String, body: String) {
        add(ui.text(title, 18, true).apply { isAccessibilityHeading = true }, 12)
        subtitle(body, 5)
    }

    private fun back() {
        when (model.screen) {
            Screen.HOME -> finish()
            Screen.OPENING -> model.cancelOpen()
            Screen.REVIEW -> when {
                model.hasCorrections -> protectCorrections(model::home)
                model.cropApplied -> confirm("¿Volver al inicio?", "Perderás el recorte actual.", onYes = model::home)
                else -> model.home()
            }
            Screen.CROP -> cancelCrop()
            Screen.ANALYSIS -> confirmAbort()
            Screen.CHECK, Screen.UNREADABLE, Screen.READING -> model.show(Screen.REVIEW)
            Screen.EDIT -> {
                if (model.unsavedText) confirm("¿Salir sin aplicar?") { hideKeyboard(); model.show(Screen.READING) }
                else { hideKeyboard(); model.show(Screen.READING) }
            }
            Screen.TRANSLATE -> model.show(Screen.READING)
            Screen.SETTINGS -> model.closeSettings()
            Screen.SIZE -> model.show(sizeOrigin)
            Screen.PACKS -> model.closePacks()
            Screen.VOICE, Screen.LANGUAGE, Screen.HELP, Screen.PRIVACY -> model.show(Screen.SETTINGS)
        }
    }

    private fun confirm(title: String, description: String? = null, onClose: () -> Unit = {}, onYes: () -> Unit) {
        customDialog(title, onClose) { box, dialog ->
            if (description != null) box.addView(ui.text(description, 16, color = ui.colors.muted),
                LinearLayout.LayoutParams(-1, -2).apply { topMargin = ui.dp(8) })
            box.addView(ui.pair(
                ui.button("Sí", ButtonStyle.OUTLINE) { onYes(); dialog.dismiss() },
                ui.button("No", ButtonStyle.OUTLINE) { dialog.dismiss() }
            ), LinearLayout.LayoutParams(-1, -2).apply { topMargin = ui.dp(16) })
        }
    }

    private fun dialogContext(): Context = android.view.ContextThemeWrapper(this,
        if (model.dark) android.R.style.Theme_Material_Dialog_Alert else android.R.style.Theme_Material_Light_Dialog_Alert)

    private fun customDialog(title: String, onClose: () -> Unit = {},
                             body: (LinearLayout, Dialog) -> Unit) {
        activeDialog?.dismiss()
        val dialog = Dialog(dialogContext())
        activeDialog = dialog
        dialog.requestWindowFeature(Window.FEATURE_NO_TITLE)
        val box = ui.column().apply {
            background = ui.background(ui.colors.surface, 16, ui.colors.divider)
            val pad = ui.dp(20)
            setPadding(pad, pad, pad, pad)
            addView(ui.text(title, 23, true).apply { isAccessibilityHeading = true })
        }
        body(box, dialog)
        dialog.setContentView(box)
        dialog.setCanceledOnTouchOutside(true)
        dialog.setOnDismissListener {
            if (activeDialog === dialog) activeDialog = null
            onClose()
        }
        dialog.show()
        dialog.window?.apply {
            setBackgroundDrawable(ColorDrawable(Color.TRANSPARENT))
            addFlags(WindowManager.LayoutParams.FLAG_DIM_BEHIND)
            setDimAmount(.40f)
            setLayout(ui.dp(minOf(370, resources.configuration.screenWidthDp - 40)), -2)
        }
    }

    private fun notice(text: String) { Toast.makeText(this, text, Toast.LENGTH_LONG).show() }
}
