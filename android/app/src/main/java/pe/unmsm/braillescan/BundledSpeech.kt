package pe.unmsm.braillescan

import android.content.Context
import android.util.Log
import com.k2fsa.sherpa.onnx.GenerationConfig
import com.k2fsa.sherpa.onnx.OfflineTts
import com.k2fsa.sherpa.onnx.OfflineTtsConfig
import com.k2fsa.sherpa.onnx.OfflineTtsKokoroModelConfig
import com.k2fsa.sherpa.onnx.OfflineTtsModelConfig
import com.k2fsa.sherpa.onnx.OfflineTtsVitsModelConfig
import java.io.File
import java.util.concurrent.Executors

internal class BundledSpeech(private val context: Context) {
    private companion object {
        val worker = Executors.newSingleThreadExecutor()
        val languages = setOf("es", "en", "pt", "fr", "it", "zh", "de", "ar", "ru")
    }

    // The phoneme tables and the native synthesizer are accessed on the same worker.
    private var cachedLanguage: String? = null
    private var synthesizer: OfflineTts? = null

    fun warm(language: String, cancelled: () -> Boolean) {
        worker.execute {
            if (cancelled()) return@execute
            runCatching { load(language) }.onFailure {
                Log.w("BrailleScan", "No se pudo precargar la voz para $language", it)
            }
        }
    }

    fun generate(
        language: String, text: String, rate: Float, file: File,
        cancelled: () -> Boolean, onDone: (Boolean) -> Unit,
    ) {
        worker.execute {
            if (cancelled()) return@execute
            val finished = runCatching {
                val engine = load(language)
                if (cancelled()) return@runCatching false
                val config = GenerationConfig(
                    sid = if (language == "zh") 10 else 0,
                    speed = rate,
                    silenceScale = 0.75f,
                )
                val audio = engine.generateWithConfig(text, config)
                !cancelled() && SpeechWave.write(file, audio.samples, audio.sampleRate)
            }.onFailure { Log.w("BrailleScan", "No se pudo sintetizar la voz para $language", it) }
                .getOrDefault(false)
            if (cancelled()) file.delete() else onDone(finished)
        }
    }

    fun join(parts: List<File>, file: File, cancelled: () -> Boolean, onDone: (Boolean) -> Unit) {
        worker.execute {
            val complete = !cancelled() && SpeechWave.join(parts, file, cancelled)
            if (cancelled()) file.delete() else onDone(complete)
        }
    }

    private fun load(language: String): OfflineTts {
        require(language in languages)
        if (cachedLanguage == language) synthesizer?.let { return it }
        release()
        val root = localPack(language)
        fun file(name: String) = File(root, name).absolutePath
        val chinese = language == "zh"
        val dataDir = if (chinese) "" else phonemeData().absolutePath
        val model = if (language == "ar") {
            OfflineTtsModelConfig(
                kokoro = OfflineTtsKokoroModelConfig(
                    model = file("model.onnx"), voices = file("voices.bin"),
                    tokens = file("tokens.txt"), dataDir = dataDir,
                ),
                numThreads = 2,
            )
        } else {
            OfflineTtsModelConfig(
                vits = OfflineTtsVitsModelConfig(
                    model = file("model.onnx"), tokens = file("tokens.txt"), dataDir = dataDir,
                    lexicon = if (chinese) file("lexicon.txt") else "",
                ),
                numThreads = 2,
            )
        }
        val rules = if (chinese) listOf("phone", "date", "number")
            .joinToString(",") { file("$it.fst") } else ""
        val config = OfflineTtsConfig(
            model = model, ruleFsts = rules, maxNumSentences = 1, silenceScale = 0.75f,
        )
        return OfflineTts(config = config).also {
            synthesizer = it
            cachedLanguage = language
        }
    }

    private fun localPack(name: String): File {
        val parent = File(context.noBackupFilesDir, "voice-models-1")
        val target = File(parent, name)
        if (target.isDirectory) return target

        // Keep just the most recently used model unpacked in private storage.
        parent.listFiles()?.forEach { it.deleteRecursively() }
        val staging = File(parent, "staging")
        try {
            copyAssets(name, staging)
            check(staging.renameTo(target))
        } finally {
            staging.deleteRecursively()
        }
        return target
    }

    private fun phonemeData(): File {
        val root = File(context.noBackupFilesDir, "voice-phonemes-2")
        val target = File(root, "espeak-ng-data")
        if (target.isDirectory) return target
        val staging = File(root, "espeak-ng-data.tmp")
        staging.deleteRecursively()
        try {
            copyAssets("espeak-ng-data", staging)
            check(staging.renameTo(target))
        } finally {
            staging.deleteRecursively()
        }
        return target
    }

    private fun copyAssets(pack: String, destination: File) {
        val prefix = "$pack/"
        val inputs = context.assets.open("voices/files.txt").bufferedReader().useLines { lines ->
            lines.filter { it.startsWith(prefix) }.toList()
        }
        check(inputs.isNotEmpty())
        for (inputPath in inputs) {
            val file = File(destination, inputPath.removePrefix(prefix))
            file.parentFile?.mkdirs()
            context.assets.open("voices/$inputPath").use { input ->
                file.outputStream().buffered().use { output -> input.copyTo(output) }
            }
        }
    }

    private fun release() {
        synthesizer?.release()
        synthesizer = null
        cachedLanguage = null
    }

    fun close() {
        worker.execute(::release)
    }
}
