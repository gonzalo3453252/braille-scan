package pe.unmsm.braillescan

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.media.MediaPlayer
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.speech.tts.Voice
import android.util.Log
import java.io.File
import java.util.Locale

internal enum class SpeechState { IDLE, PREPARING, PLAYING, PAUSED }

internal class Speech(context: Context, private val onChange: () -> Unit) {
    private val app = context.applicationContext
    private val main = Handler(Looper.getMainLooper())
    private val voices = BundledSpeech(app)
    private val audioManager = app.getSystemService(AudioManager::class.java)
    private val attributes = AudioAttributes.Builder()
        .setUsage(AudioAttributes.USAGE_MEDIA)
        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
        .build()
    private val focus = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT)
        .setAudioAttributes(attributes)
        .setWillPauseWhenDucked(true)
        .setOnAudioFocusChangeListener({ if (it < 0 && state == SpeechState.PLAYING) pause() }, main)
        .build()

    private var engine: TextToSpeech? = null
    private var engineReady = false
    private var engineResolved = false
    private var current: Reading? = null
    private var clip: Clip? = null
    private var prefetched: Clip? = null
    private var priming: Preview? = null
    private var primeDelay: Runnable? = null
    @Volatile private var warmingLanguage: String? = null
    private var playback: MediaPlayer? = null
    private var deadline: Runnable? = null
    private var hasFocus = false
    private var serial = 0L
    private var closed = false

    var state = SpeechState.IDLE
        private set
    var error: String? = null
        private set
    private class Reading(val chunks: List<String>, val locale: Locale, val rate: Float) {
        @Volatile var cancelled = false
        var preparationStarted = false
        var voice: Voice? = null
        val parts = mutableListOf<File>()
        var audio: File? = null
        var started = false
    }

    private data class Preview(val text: String, val locale: Locale, val rate: Float)
    private data class Phrase(val text: String, val language: String, val rate: Float)

    private class Clip(val id: String, val phrase: Phrase, val file: File, val system: Boolean) {
        @Volatile var cancelled = false
        var ready: Boolean? = null
    }

    fun prime(text: String, language: String, rate: Float) {
        if (closed || state != SpeechState.IDLE || error != null) return
        val preview = Preview(text, Locale.forLanguageTag(language), rate.coerceIn(0.65f, 1.65f))
        if (priming == preview) return
        priming = preview
        if (warmingLanguage != preview.locale.language) warmingLanguage = null
        clearPrefetch()
        removePrimeDelay()
        if (engineResolved) {
            preparePreview()
        } else {
            primeDelay = Runnable { preparePreview() }.also { main.postDelayed(it, 1_200L) }
            initializeEngine()
        }
    }

    private fun preparePreview() {
        val preview = priming ?: return
        if (state != SpeechState.IDLE || installedVoice(preview.locale) != null) return
        val language = preview.locale.language
        if (preview.text.isBlank()) {
            if (warmingLanguage != language) {
                warmingLanguage = language
                voices.warm(language) { warmingLanguage != language }
            }
        } else {
            val first = SpeechFragments.split(preview.text, preview.locale).firstOrNull() ?: return
            buffer(Phrase(first, language, preview.rate))
        }
    }

    private fun removePrimeDelay() {
        primeDelay?.let(main::removeCallbacks)
        primeDelay = null
    }

    fun toggle(text: String, language: String, rate: Float) {
        when (state) {
            SpeechState.PREPARING -> finish(null)
            SpeechState.PLAYING -> pause()
            SpeechState.PAUSED -> startPlayback()
            SpeechState.IDLE -> startReading(text, language, rate)
        }
    }

    private fun startReading(text: String, language: String, rate: Float) {
        if (text.isBlank() || closed) return
        val locale = Locale.forLanguageTag(language)
        val reading = Reading(SpeechFragments.split(text, locale), locale, rate.coerceIn(0.65f, 1.65f))
        removePrimeDelay()
        current = reading
        error = null
        state = SpeechState.PREPARING
        onChange()

        val first = reading.chunks.firstOrNull()
        val buffered = prefetched?.let { it.phrase == Phrase(first.orEmpty(), locale.language, reading.rate) } == true
        if (engineResolved || buffered) {
            beginPreparation(reading)
        } else {
            schedule(1_200L) { beginPreparation(reading) }
            initializeEngine()
        }
    }

    private fun initializeEngine() {
        if (engine != null || engineResolved) return
        engine = runCatching {
            TextToSpeech(app) { status ->
                main.post {
                    if (closed) return@post
                    engineResolved = true
                    engineReady = status == TextToSpeech.SUCCESS
                    if (engineReady) engine?.setOnUtteranceProgressListener(listener)
                    val waiting = current
                    if (waiting != null) beginPreparation(waiting) else if (state == SpeechState.IDLE) {
                        removePrimeDelay()
                        preparePreview()
                    }
                }
            }
        }.getOrNull()
        if (engine == null) {
            engineResolved = true
            current?.let(::beginPreparation) ?: preparePreview()
        }
    }

    private val listener = object : UtteranceProgressListener() {
        override fun onStart(utteranceId: String?) = Unit

        override fun onDone(utteranceId: String?) {
            main.post { systemFinished(utteranceId, true) }
        }

        @Deprecated("Android callback")
        override fun onError(utteranceId: String?) {
            main.post { systemFinished(utteranceId, false) }
        }

        override fun onError(utteranceId: String?, errorCode: Int) {
            main.post { systemFinished(utteranceId, false) }
        }
    }

    private fun installedVoice(locale: Locale): Voice? {
        if (!engineReady) return null
        return runCatching {
            engine?.voices.orEmpty().filter {
                it.locale.language == locale.language && !it.isNetworkConnectionRequired &&
                    TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED !in it.features.orEmpty()
            }.maxWithOrNull(compareBy<Voice>(
                { it.locale.country == locale.country }, { it.quality }, { -it.latency }
            ))
        }.getOrNull()
    }

    private fun beginPreparation(reading: Reading) {
        if (current !== reading || reading.preparationStarted) return
        reading.preparationStarted = true
        clearDeadline()
        reading.voice = installedVoice(reading.locale)
        prepareNextPart(reading)
    }

    private fun prepareNextPart(reading: Reading) {
        val text = reading.chunks.getOrNull(reading.parts.size)
        if (text == null) {
            joinParts(reading)
            return
        }
        val phrase = Phrase(text, reading.locale.language, reading.rate)
        val voice = reading.voice
        if (voice != null) {
            if (!speakWithAndroid(phrase, voice)) failReading(reading)
        } else {
            useIncludedVoice(reading, phrase)
        }
    }

    private fun newClip(phrase: Phrase, system: Boolean): Clip? = runCatching {
        val file = File.createTempFile("braille-voz-", ".wav", app.cacheDir)
        Clip("braille-${++serial}", phrase, file, system)
    }.getOrNull()

    private fun speakWithAndroid(phrase: Phrase, voice: Voice): Boolean {
        val service = engine ?: return false
        val work = newClip(phrase, system = true) ?: return false
        clip = work
        val queued = runCatching {
            service.setVoice(voice) == TextToSpeech.SUCCESS &&
                service.setSpeechRate(phrase.rate) == TextToSpeech.SUCCESS &&
                service.synthesizeToFile(phrase.text, Bundle(), work.file, work.id) == TextToSpeech.SUCCESS
        }.getOrDefault(false)
        if (queued) schedule(7_000L) { systemFinished(work.id, false) }
        return queued
    }

    private fun systemFinished(id: String?, success: Boolean) {
        val work = clip ?: return
        if (!work.system || work.id != id) return
        val reading = current ?: return
        if (!success || !SpeechWave.hasAudio(work.file)) {
            failReading(reading)
            return
        }
        acceptPart(reading, work)
    }

    private fun useIncludedVoice(reading: Reading, phrase: Phrase) {
        val saved = prefetched?.takeIf { it.phrase == phrase && it.ready != false }
        if (saved != null) prefetched = null else clearPrefetch()
        val work = saved ?: newClip(phrase, system = false)
        if (work == null) {
            finish("No se pudo crear el audio. Revisa el espacio del dispositivo.")
            return
        }
        clip = work
        if (work.ready == true) acceptPart(reading, work)
        else if (saved == null) synthesize(work)
    }

    private fun buffer(phrase: Phrase) {
        if (prefetched?.phrase == phrase) return
        clearPrefetch()
        val work = newClip(phrase, system = false) ?: return
        prefetched = work
        synthesize(work)
    }

    private fun synthesize(work: Clip) {
        val (text, language, rate) = work.phrase
        voices.generate(language, text, rate, work.file, { work.cancelled }) { ok ->
            val ready = ok && SpeechWave.hasAudio(work.file)
            main.post {
                if (work.cancelled) return@post
                work.ready = ready
                val reading = current
                if (clip === work && reading != null) {
                    if (ready) acceptPart(reading, work) else failReading(reading)
                }
            }
        }
    }

    private fun clearPrefetch() {
        prefetched?.let {
            it.cancelled = true
            it.file.delete()
        }
        prefetched = null
    }

    private fun acceptPart(reading: Reading, work: Clip) {
        clip = null
        clearDeadline()
        reading.parts.add(work.file)
        prepareNextPart(reading)
    }

    private fun joinParts(reading: Reading) {
        if (reading.parts.size == 1) {
            openRecording(reading, reading.parts.removeAt(0))
            return
        }
        val output = runCatching { File.createTempFile("braille-voz-completa-", ".wav", app.cacheDir) }.getOrNull()
        if (output == null) {
            finish("No se pudo crear el audio. Revisa el espacio del dispositivo.")
            return
        }
        reading.audio = output
        voices.join(reading.parts.toList(), output, { reading.cancelled }) { complete ->
            main.post {
                if (current !== reading) return@post
                if (complete) {
                    clearParts(reading)
                    openRecording(reading, output)
                } else {
                    failReading(reading)
                }
            }
        }
    }

    private fun openRecording(reading: Reading, file: File) {
        reading.audio = file
        val opened = runCatching {
            val player = MediaPlayer()
            playback = player
            player.setAudioAttributes(attributes)
            player.setDataSource(file.absolutePath)
            player.setOnPreparedListener {
                if (current !== reading || playback !== player || state != SpeechState.PREPARING || reading.started) {
                    return@setOnPreparedListener
                }
                player.setOnPreparedListener(null)
                clearDeadline()
                player.isLooping = false
                startPlayback()
            }
            player.setOnCompletionListener { completeReading(reading, player) }
            player.setOnErrorListener { _, what, detail ->
                Log.w("BrailleScan", "Error de reproducción: $what/$detail")
                if (current === reading && playback === player) failReading(reading)
                true
            }
            player.prepareAsync()
        }.isSuccess
        if (opened) schedule(7_000L) { failReading(reading) }
        else failReading(reading)
    }

    private fun completeReading(reading: Reading, player: MediaPlayer) {
        if (current === reading && playback === player && reading.started) finish(null)
    }

    private fun failReading(reading: Reading) {
        if (reading.voice != null && !reading.started) {
            releaseAudio(reading)
            reading.voice = null
            prepareNextPart(reading)
        } else {
            finish("No se pudo reproducir la voz de este idioma. Toca Escuchar para reintentar.")
        }
    }

    private fun startPlayback() {
        val player = playback ?: return
        val reading = current ?: return
        val resuming = state == SpeechState.PAUSED
        if ((!resuming && state != SpeechState.PREPARING) || reading.started != resuming) return
        val remaining = runCatching { player.duration - player.currentPosition }.getOrDefault(0)
        if (remaining <= 0) {
            if (resuming) finish(null) else failReading(reading)
            return
        }
        hasFocus = audioManager.requestAudioFocus(focus) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED
        if (!hasFocus) {
            finish("No se pudo iniciar el audio. Toca Escuchar para reintentar.")
            return
        }
        if (runCatching { player.start() }.isFailure) {
            failReading(reading)
            return
        }
        reading.started = true
        // Also release the player if its completion event is missed.
        schedule(remaining.toLong() + 750L) { completeReading(reading, player) }
        state = SpeechState.PLAYING
        onChange()
    }

    private fun pause() {
        clearDeadline()
        runCatching { playback?.pause() }
        abandonFocus()
        state = SpeechState.PAUSED
        onChange()
    }

    private fun schedule(delay: Long, action: () -> Unit) {
        clearDeadline()
        deadline = Runnable { action() }.also { main.postDelayed(it, delay) }
    }

    private fun clearDeadline() {
        deadline?.let(main::removeCallbacks)
        deadline = null
    }

    private fun abandonFocus() {
        if (hasFocus) audioManager.abandonAudioFocusRequest(focus)
        hasFocus = false
    }

    private fun clearParts(reading: Reading) {
        reading.parts.forEach { it.delete() }
        reading.parts.clear()
    }

    private fun releaseAudio(reading: Reading?) {
        clearDeadline()
        val finished = clip
        val player = playback
        clip = null
        playback = null
        finished?.cancelled = true
        if (finished?.system == true) engine?.stop()
        player?.release()
        finished?.file?.delete()
        if (reading != null) {
            reading.audio?.delete()
            reading.audio = null
            clearParts(reading)
        }
        abandonFocus()
    }

    private fun finish(message: String?) {
        val preview = priming
        reset()
        priming = preview
        error = message
        onChange()
    }

    fun reset() {
        removePrimeDelay()
        priming = null
        warmingLanguage = null
        clearPrefetch()
        val reading = current
        current = null
        reading?.cancelled = true
        releaseAudio(reading)
        state = SpeechState.IDLE
        error = null
    }

    fun close() {
        closed = true
        reset()
        engine?.shutdown()
        engine = null
        voices.close()
    }

}
