package pe.unmsm.braillescan

import android.content.Context
import android.graphics.Bitmap
import com.chaquo.python.PyObject
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.util.zip.ZipInputStream

internal enum class OcrMode(val title: String, val profile: String) {
    GENERAL("General", "general"),
    DOUBLE_SIDED("Doble cara", "doble-cara")
}

internal enum class Captura(val title: String, val profile: String) {
    FOTO("Fotografía", ""),
    FRENTE("Escáner · frente", "frente"),
    REVERSO("Escáner · reverso", "reverso"),
    AISLADA("Celda latina aislada", "canonico"),
    IBERO("Celda · Iberoamericano", "celda")
}

internal data class Lectura(val braille: String, val celdas: Int, val revisar: Boolean)

internal class NativeOcr(context: Context, private val threads: Int = 2) {
    private val app = context.applicationContext

    fun prepare() {
        engine(app, threads)
    }

    fun recognize(profile: String, original: (() -> InputStream?)?, bitmap: Bitmap): Lectura {
        val photo = File.createTempFile("braille-", ".img", app.cacheDir)
        try {
            val copied = try {
                original?.invoke()?.use { input -> copyOriginal(input, photo) } ?: false
            } catch (_: IOException) {
                false
            }
            if (copied) {
                val packet = request(profile, photo)
                if (packet.optString("error") != "formato") return packet.reading(profile)
            }
            photo.outputStream().use { check(bitmap.compress(Bitmap.CompressFormat.PNG, 100, it)) }
            return request(profile, photo).reading(profile)
        } finally {
            photo.delete()
        }
    }

    fun request(profile: String, photo: File): JSONObject {
        require(profile in listOf("general", "doble-cara", "ambos","frente","reverso","celda","canonico","banco_escaneo"))
        val trace = if (java.lang.Boolean.getBoolean("braille.trace")) {
            File(checkNotNull(app.getExternalFilesDir(null)), "ocr-fallo-nativo.txt").absolutePath
        } else ""
        val packet = JSONObject(engine(app, threads).callAttr("read_file", photo.absolutePath, profile, trace).toString())
        if (!packet.has("error")) check(packet.getString("motor") == if (profile in listOf("general","doble-cara","ambos")) ENGINE else "191-experimental")
        return packet
    }

    private fun copyOriginal(input: InputStream, destination: File): Boolean {
        val buffer = ByteArray(32 * 1024)
        destination.outputStream().use { output ->
            var total = 0
            while (true) {
                val count = input.read(buffer)
                if (count < 0) return total > 0
                total += count
                if (total > MAX_BYTES) return false
                output.write(buffer, 0, count)
            }
        }
    }

    companion object {
        // Las bibliotecas nativas de inferencia necesitan más pila que un hilo Android estándar.
        const val WORKER_STACK_BYTES = 32L * 1024 * 1024
        private const val MAX_BYTES = 32 * 1024 * 1024
        private const val ENGINE = "rescate-franjas-android-1.9.1"
        private var module: PyObject? = null

        @Synchronized private fun engine(context: Context, threads: Int): PyObject {
            module?.let { return it }
            val models = extractModels(context)
            if (!Python.isStarted()) Python.start(AndroidPlatform(context))
            val reader = Python.getInstance().getModule("lector_android")
            val runtime = File(context.applicationInfo.nativeLibraryDir, "libonnxruntime.so")
            val concurrent = Runtime.getRuntime().availableProcessors() >= 4
            reader.callAttr("initialize", models.absolutePath, runtime.absolutePath, threads, concurrent)
            module = reader
            return reader
        }

        private fun extractModels(context: Context): File {
            val target = File(context.noBackupFilesDir, "ocr-modelos-19")
            if (target.isDirectory) return target
            val staging = File(context.noBackupFilesDir, "ocr-modelos-19.tmp")
            staging.deleteRecursively()
            check(staging.mkdirs())
            try {
                ZipInputStream(context.assets.open("ocr_modelos_19.zip")).use { archive ->
                    while (true) {
                        val entry = archive.nextEntry ?: break
                        val file = File(staging, entry.name).canonicalFile
                        check(file.path.startsWith(staging.canonicalPath + File.separator))
                        file.parentFile?.mkdirs()
                        file.outputStream().use { archive.copyTo(it) }
                        archive.closeEntry()
                    }
                }
                check(staging.renameTo(target))
            } finally {
                staging.deleteRecursively()
            }
            return target
        }
    }
}

internal fun JSONObject.reading(profile: String): Lectura {
    val data = getJSONObject("lecturas").getJSONObject(profile)
    return Lectura(data.getString("braille"), data.getInt("celdas"), data.optBoolean("revisar"))
}
