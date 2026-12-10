package pe.unmsm.braillescan

import java.io.BufferedOutputStream
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.math.sqrt

internal object SpeechWave {
    fun write(file: File, samples: FloatArray, rate: Int): Boolean {
        if (rate !in 8_000..48_000 || samples.size < rate / 20) return false
        var peak = 0f
        var energy = 0.0
        for (sample in samples) {
            if (!sample.isFinite()) return false
            peak = maxOf(peak, abs(sample))
            energy += sample.toDouble() * sample
        }
        if (peak < 0.001f) return false
        val rms = sqrt(energy / samples.size).toFloat()
        val gain = minOf((0.09f / rms).coerceIn(0.8f, 1.8f), 0.94f / peak)
        val dataSize = samples.size * 2
        val header = buffer(44).apply {
            putInt(0x46464952) // RIFF
            putInt(dataSize + 36)
            putInt(0x45564157) // WAVE
            putInt(0x20746d66) // fmt
            putInt(16)
            putShort(1) // PCM
            putShort(1) // Mono
            putInt(rate)
            putInt(rate * 2)
            putShort(2)
            putShort(16)
            putInt(0x61746164) // data
            putInt(dataSize)
        }
        BufferedOutputStream(file.outputStream()).use { stream ->
            stream.write(header.array())
            val pcm = buffer(8192)
            for (sample in samples) {
                val value = (sample * gain * Short.MAX_VALUE).roundToInt()
                pcm.putShort(value.toShort())
                if (!pcm.hasRemaining()) {
                    stream.write(pcm.array())
                    pcm.clear()
                }
            }
            stream.write(pcm.array(), 0, pcm.position())
        }
        return true
    }

    fun hasAudio(file: File): Boolean = runCatching {
        RandomAccessFile(file, "r").use { wav ->
            val header = readHeader(wav) ?: return false
            if (header.encoding == 1 && header.bits == 16) hasPcmSignal(wav, header.size) else true
        }
    }.getOrDefault(false)

    // Combine PCM frames without decoding or holding the whole reading in memory.
    fun join(parts: List<File>, destination: File, cancelled: () -> Boolean): Boolean = runCatching {
        var format: ByteArray? = null
        var length = 0L
        val block = ByteArray(16 * 1024)
        RandomAccessFile(destination, "rw").use { output ->
            output.setLength(0)
            for (part in parts) {
                if (cancelled()) return false
                RandomAccessFile(part, "r").use { input ->
                    val header = readHeader(input) ?: return false
                    if ((header.encoding != 1 && header.encoding != 3) ||
                        header.alignment <= 0 || header.size % header.alignment != 0L
                    ) return false
                    val previous = format
                    if (previous == null) {
                        format = header.format
                        output.writeInt(0x52494646) // RIFF
                        output.writeInt(0) // Updated after copying the data.
                        output.writeInt(0x57415645) // WAVE
                        output.writeInt(0x666d7420) // fmt
                        output.writeInt(Integer.reverseBytes(header.format.size))
                        output.write(header.format)
                        if (header.format.size % 2 != 0) output.writeByte(0)
                        output.writeInt(0x64617461) // data
                        output.writeInt(0)
                    } else if (!previous.contentEquals(header.format)) {
                        return false
                    }
                    if (length + header.size > 0xffff_ff00L) return false
                    length += header.size
                    var remaining = header.size
                    while (remaining > 0) {
                        if (cancelled()) return false
                        val count = minOf(remaining, block.size.toLong()).toInt()
                        input.readFully(block, 0, count)
                        output.write(block, 0, count)
                        remaining -= count
                    }
                }
            }
            val fmtSize = format?.size ?: return false
            if (length % 2 != 0L) output.writeByte(0)
            output.seek(24L + fmtSize + fmtSize % 2)
            output.writeInt(Integer.reverseBytes(length.toInt()))
            output.seek(4)
            output.writeInt(Integer.reverseBytes((output.length() - 8).toInt()))
        }
        !cancelled() && length > 0
    }.getOrDefault(false)

    private class WaveData(val format: ByteArray, val size: Long) {
        private val fields = ByteBuffer.wrap(format).order(ByteOrder.LITTLE_ENDIAN)
        val encoding = fields.getShort(0).toInt() and 0xffff
        val alignment = fields.getShort(12).toInt() and 0xffff
        val bits = fields.getShort(14).toInt() and 0xffff
    }

    // Leaves the file at the first sample. Accepts ancillary RIFF chunks.
    private fun readHeader(input: RandomAccessFile): WaveData? {
        if (input.length() <= 44 || input.readInt() != 0x52494646) return null
        input.skipBytes(4)
        if (input.readInt() != 0x57415645) return null
        var format: ByteArray? = null
        while (input.filePointer + 8 <= input.length()) {
            val type = input.readInt()
            val size = Integer.toUnsignedLong(Integer.reverseBytes(input.readInt()))
            val start = input.filePointer
            if (size > input.length() - start) return null
            when (type) {
                0x666d7420 -> {
                    if (size !in 16..65_536) return null
                    format = ByteArray(size.toInt()).also { input.readFully(it) }
                }
                0x64617461 -> {
                    val bytes = format ?: return null
                    return WaveData(bytes, size).takeIf { it.size > 0 && it.encoding > 0 }
                }
            }
            input.seek(start + size + size % 2)
        }
        return null
    }

    private fun hasPcmSignal(wav: RandomAccessFile, size: Long): Boolean {
        val pcm = buffer(8192)
        var remaining = size and -2L
        while (remaining > 0) {
            val bytes = minOf(remaining, pcm.capacity().toLong()).toInt()
            wav.readFully(pcm.array(), 0, bytes)
            pcm.rewind()
            repeat(bytes / 2) {
                if (abs(pcm.short.toInt()) > 12) return true
            }
            remaining -= bytes
        }
        return false
    }

    private fun buffer(size: Int) = ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN)
}
