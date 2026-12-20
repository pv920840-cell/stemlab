package com.venus.stemlab

import java.io.File

/** Writes a WAV file as the audio arrives, so nothing has to be held in memory first. */
class WavWriter(private val file: File, private val sampleRate: Int, private val channels: Int = 2) {
    private val handle = java.io.RandomAccessFile(file, "rw")
    private var framesWritten = 0L
    private val bytes = ByteArray(64 * 1024)

    init {
        handle.setLength(0)
        handle.write(ByteArray(44))
    }

    fun write(left: FloatArray, right: FloatArray, from: Int, count: Int) {
        if (count <= 0) return
        var offset = 0
        var frame = from
        val end = from + count
        while (frame < end) {
            var l = (left[frame].coerceIn(-1f, 1f) * 32767f).toInt()
            var r = (right[frame].coerceIn(-1f, 1f) * 32767f).toInt()
            bytes[offset++] = (l and 0xFF).toByte()
            bytes[offset++] = ((l shr 8) and 0xFF).toByte()
            bytes[offset++] = (r and 0xFF).toByte()
            bytes[offset++] = ((r shr 8) and 0xFF).toByte()
            frame++
            if (offset + 4 > bytes.size) {
                handle.write(bytes, 0, offset)
                offset = 0
            }
        }
        if (offset > 0) handle.write(bytes, 0, offset)
        framesWritten += count
    }

    fun close() {
        val dataBytes = framesWritten * 4
        handle.seek(0)
        val header = ByteArray(44)
        fun putInt(at: Int, value: Int) {
            header[at] = (value and 0xFF).toByte()
            header[at + 1] = ((value shr 8) and 0xFF).toByte()
            header[at + 2] = ((value shr 16) and 0xFF).toByte()
            header[at + 3] = ((value shr 24) and 0xFF).toByte()
        }
        fun putShort(at: Int, value: Int) {
            header[at] = (value and 0xFF).toByte()
            header[at + 1] = ((value shr 8) and 0xFF).toByte()
        }
        fun putTag(at: Int, tag: String) {
            tag.forEachIndexed { i, c -> header[at + i] = c.code.toByte() }
        }
        putTag(0, "RIFF")
        putInt(4, (36 + dataBytes).toInt())
        putTag(8, "WAVE")
        putTag(12, "fmt ")
        putInt(16, 16)
        putShort(20, 1)
        putShort(22, channels)
        putInt(24, sampleRate)
        putInt(28, sampleRate * channels * 2)
        putShort(32, channels * 2)
        putShort(34, 16)
        putTag(36, "data")
        putInt(40, dataBytes.toInt())
        handle.write(header)
        handle.close()
    }
}

/**
 * Runs a separator over a song piece by piece, so memory stays flat however long the song is.
 *
 * Each piece is read from disk, separated on its own, and appended to the outputs. Neighbouring
 * pieces overlap and are blended across the join so the seams are not audible. The peak memory is
 * one piece, never the song.
 */
object SegmentRunner {

    /** The four channels a separation produces: two for the first output, two for the second. */
    class Stems(val aLeft: FloatArray, val aRight: FloatArray, val bLeft: FloatArray, val bRight: FloatArray)

    fun run(
        pcm: PcmFile,
        segmentFrames: Int,
        overlapFrames: Int,
        firstOut: File,
        secondOut: File,
        onPercent: (Int) -> Unit,
        process: (FloatArray, FloatArray, Int) -> Stems
    ): Array<File> {
        val first = WavWriter(firstOut, pcm.sampleRate)
        val second = WavWriter(secondOut, pcm.sampleRate)
        val step = (segmentFrames - overlapFrames).coerceAtLeast(1)
        var carried: Stems? = null
        var start = 0L
        while (start < pcm.frames) {
            val count = minOf(segmentFrames.toLong(), pcm.frames - start).toInt()
            val left = FloatArray(count)
            val right = FloatArray(count)
            pcm.read(start, count, left, right)
            val stems = process(left, right, count)

            var from = 0
            val held = carried
            if (held != null) {
                val blend = minOf(held.aLeft.size, count)
                for (i in 0 until blend) {
                    val t = i.toFloat() / blend
                    stems.aLeft[i] = held.aLeft[i] * (1f - t) + stems.aLeft[i] * t
                    stems.aRight[i] = held.aRight[i] * (1f - t) + stems.aRight[i] * t
                    stems.bLeft[i] = held.bLeft[i] * (1f - t) + stems.bLeft[i] * t
                    stems.bRight[i] = held.bRight[i] * (1f - t) + stems.bRight[i] * t
                }
                first.write(stems.aLeft, stems.aRight, 0, blend)
                second.write(stems.bLeft, stems.bRight, 0, blend)
                from = blend
                carried = null
            }

            val keepFrom = (count - overlapFrames).coerceAtLeast(from)
            if (keepFrom > from) {
                first.write(stems.aLeft, stems.aRight, from, keepFrom - from)
                second.write(stems.bLeft, stems.bRight, from, keepFrom - from)
            }
            if (count > keepFrom) {
                carried = Stems(
                    stems.aLeft.copyOfRange(keepFrom, count),
                    stems.aRight.copyOfRange(keepFrom, count),
                    stems.bLeft.copyOfRange(keepFrom, count),
                    stems.bRight.copyOfRange(keepFrom, count)
                )
            }
            start += step
            onPercent(((start.toDouble() / pcm.frames) * 100).toInt().coerceIn(0, 100))
        }
        carried?.let {
            first.write(it.aLeft, it.aRight, 0, it.aLeft.size)
            second.write(it.bLeft, it.bRight, 0, it.bLeft.size)
        }
        first.close()
        second.close()
        return arrayOf(firstOut, secondOut)
    }
}
