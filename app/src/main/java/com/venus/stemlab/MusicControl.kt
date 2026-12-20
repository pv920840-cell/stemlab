package com.venus.stemlab

import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * How much of the backing is taken out of the vocal, the same idea as the More music / Less music
 * control in Stem Extractor.
 *
 * It works from the two files a separation already wrote, so it costs no model run: the app knows
 * the lead was made as lead = mix - BASE * backing, so any other amount is
 * lead + (BASE - amount) * backing. That means it applies to the MDX models, which split lead from
 * backing. MedleyVox splits one voice from another voice, where the same knob has no meaning, so
 * the control says so instead of pretending.
 */
object MusicControl {

    /** The amount the MDX models subtract at their default, from the model's own host contract. */
    const val BASE = 1.065f

    class Stereo(val left: FloatArray, val right: FloatArray, val sampleRate: Int)

    fun read(file: File): Stereo {
        RandomAccessFile(file, "r").use { handle ->
            val header = ByteArray(44)
            handle.readFully(header)
            val buffer = ByteBuffer.wrap(header).order(ByteOrder.LITTLE_ENDIAN)
            val sampleRate = buffer.getInt(24)
            val channels = buffer.getShort(22).toInt().coerceAtLeast(1)
            val dataBytes = buffer.getInt(40)
            val frames = dataBytes / (2 * channels)
            val raw = ByteArray(dataBytes)
            var read = 0
            while (read < dataBytes) {
                val n = handle.read(raw, read, dataBytes - read)
                if (n <= 0) break
                read += n
            }
            val shorts = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
            val left = FloatArray(frames)
            val right = FloatArray(frames)
            for (i in 0 until frames) {
                val l = if (shorts.remaining() > 0) shorts.get() else 0
                val r = if (channels >= 2 && shorts.remaining() > 0) shorts.get() else l
                left[i] = l / 32768f
                right[i] = r / 32768f
            }
            return Stereo(left, right, sampleRate)
        }
    }

    /** The vocal at a different amount of backing, given the vocal and backing already saved. */
    fun apply(lead: Stereo, backing: Stereo, amount: Float): Stereo {
        val n = minOf(lead.left.size, backing.left.size)
        val left = FloatArray(n)
        val right = FloatArray(n)
        val delta = BASE - amount
        for (i in 0 until n) {
            left[i] = (lead.left[i] + delta * backing.left[i]).coerceIn(-1f, 1f)
            right[i] = (lead.right[i] + delta * backing.right[i]).coerceIn(-1f, 1f)
        }
        return Stereo(left, right, lead.sampleRate)
    }

    /** Writes a short excerpt so Preview can play it without touching the saved files. */
    fun previewFile(context: android.content.Context, stereo: Stereo, seconds: Int = 10): File {
        val frames = minOf(stereo.left.size, stereo.sampleRate * seconds)
        val file = File(context.cacheDir, "stemlab-preview.wav")
        Dsp.writeWav(file, stereo.left.copyOfRange(0, frames), stereo.right.copyOfRange(0, frames), stereo.sampleRate)
        return file
    }
}
