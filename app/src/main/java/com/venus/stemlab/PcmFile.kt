package com.venus.stemlab

import android.content.Context
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * A song decoded once onto disk, so a long song costs the same memory as a short one.
 *
 * Nothing here is proportional to the length of the song: the decoder works in a fixed block and
 * appends it to a file, and callers read back the pieces they need. This exists because holding a
 * whole song in memory, which is what the first builds did, runs out of heap on any real track.
 */
class PcmFile private constructor(
    private val file: File,
    val sampleRate: Int,
    val frames: Long
) {
    private val handle = RandomAccessFile(file, "r")

    /** Reads [count] frames starting at [start] into the given arrays, zero filling past the end. */
    fun read(start: Long, count: Int, left: FloatArray, right: FloatArray) {
        val bytes = ByteArray(count * 4)
        handle.seek(start * 4)
        var filled = 0
        while (filled < bytes.size) {
            val read = handle.read(bytes, filled, bytes.size - filled)
            if (read <= 0) break
            filled += read
        }
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        for (i in 0 until count) {
            val l = if (buffer.remaining() > 0) buffer.get() else 0
            val r = if (buffer.remaining() > 0) buffer.get() else 0
            left[i] = l / 32768f
            right[i] = r / 32768f
        }
    }

    fun close() {
        try {
            handle.close()
        } catch (_: Throwable) {
        }
        file.delete()
    }

    companion object {
        /**
         * Decodes the song to 16 bit stereo at [targetRate]. Uses one fixed buffer, never a list of
         * samples, and resamples as it goes so the file is already at the rate the model wants.
         */
        fun decode(context: Context, uri: Uri, targetRate: Int, onPercent: (Int) -> Unit = {}): PcmFile {
            val out = File.createTempFile("stemlab-pcm", ".raw", context.cacheDir)
            val extractor = MediaExtractor()
            var codec: MediaCodec? = null
            try {
                extractor.setDataSource(context, uri, null)
                var track = -1
                var format: MediaFormat? = null
                for (i in 0 until extractor.trackCount) {
                    val f = extractor.getTrackFormat(i)
                    if (f.getString(MediaFormat.KEY_MIME).orEmpty().startsWith("audio/")) {
                        track = i
                        format = f
                        break
                    }
                }
                require(track >= 0 && format != null) { "That file has no audio track the phone can read." }
                extractor.selectTrack(track)
                val mime = format.getString(MediaFormat.KEY_MIME).orEmpty()
                var sourceRate = if (format.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                    format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                } else {
                    targetRate
                }
                var channels = if (format.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                    format.getInteger(MediaFormat.KEY_CHANNEL_COUNT).coerceAtLeast(1)
                } else {
                    1
                }
                val durationUs = if (format.containsKey(MediaFormat.KEY_DURATION)) {
                    format.getLong(MediaFormat.KEY_DURATION)
                } else {
                    0L
                }
                codec = MediaCodec.createDecoderByType(mime)
                codec.configure(format, null, null, 0)
                codec.start()

                val writer = RandomAccessFile(out, "rw")
                writer.setLength(0)
                val info = MediaCodec.BufferInfo()
                var inputDone = false
                var outputDone = false
                var idle = 0
                // Streaming resampler state, carried between buffers so the join is seamless.
                var previousLeft = 0f
                var previousRight = 0f
                var position = 0.0
                val step = sourceRate.toDouble() / targetRate
                var framesWritten = 0L
                val block = ByteArray(64 * 1024)

                fun writePair(l: Float, r: Float) {
                    val sl = (l.coerceIn(-1f, 1f) * 32767f).toInt().toShort()
                    val sr = (r.coerceIn(-1f, 1f) * 32767f).toInt().toShort()
                    if (block.size < 4) return
                    block[0] = (sl.toInt() and 0xFF).toByte()
                    block[1] = ((sl.toInt() shr 8) and 0xFF).toByte()
                    block[2] = (sr.toInt() and 0xFF).toByte()
                    block[3] = ((sr.toInt() shr 8) and 0xFF).toByte()
                    writer.write(block, 0, 4)
                    framesWritten++
                }

                fun feed(l: Float, r: Float) {
                    if (sourceRate == targetRate) {
                        writePair(l, r)
                        return
                    }
                    // Linear interpolation between the previous sample and this one.
                    while (position < 1.0) {
                        val t = position.toFloat()
                        writePair(previousLeft + (l - previousLeft) * t, previousRight + (r - previousRight) * t)
                        position += step
                    }
                    position -= 1.0
                    previousLeft = l
                    previousRight = r
                }

                while (!outputDone && idle < 20000) {
                    if (!inputDone) {
                        val inIdx = codec.dequeueInputBuffer(5000)
                        if (inIdx >= 0) {
                            val buffer = codec.getInputBuffer(inIdx)
                            if (buffer != null) {
                                buffer.clear()
                                val size = extractor.readSampleData(buffer, 0)
                                if (size < 0) {
                                    codec.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                                    inputDone = true
                                } else {
                                    val time = extractor.sampleTime.coerceAtLeast(0L)
                                    codec.queueInputBuffer(inIdx, 0, size, time, 0)
                                    extractor.advance()
                                    if (durationUs > 0) onPercent(((time * 100) / durationUs).toInt().coerceIn(0, 100))
                                }
                            }
                        }
                    }
                    val outIdx = codec.dequeueOutputBuffer(info, 5000)
                    when {
                        outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                            val f = codec.outputFormat
                            if (f.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                                sourceRate = f.getInteger(MediaFormat.KEY_SAMPLE_RATE).coerceAtLeast(8000)
                            }
                            if (f.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                                channels = f.getInteger(MediaFormat.KEY_CHANNEL_COUNT).coerceAtLeast(1)
                            }
                            idle = 0
                        }
                        outIdx >= 0 -> {
                            idle = 0
                            val buffer = codec.getOutputBuffer(outIdx)
                            if (buffer != null && info.size > 0) {
                                buffer.position(info.offset)
                                buffer.limit(info.offset + info.size)
                                val shorts = buffer.order(ByteOrder.nativeOrder()).asShortBuffer()
                                while (shorts.remaining() >= channels) {
                                    val l = shorts.get() / 32768f
                                    val r = if (channels >= 2) shorts.get() / 32768f else l
                                    feed(l, r)
                                }
                            }
                            codec.releaseOutputBuffer(outIdx, false)
                            if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) outputDone = true
                        }
                        outIdx == MediaCodec.INFO_TRY_AGAIN_LATER -> idle++
                    }
                }
                writer.close()
                require(framesWritten > 1000) { "That file decoded to almost nothing. Try another one." }
                return PcmFile(out, targetRate, framesWritten)
            } catch (t: Throwable) {
                out.delete()
                throw t
            } finally {
                try {
                    codec?.stop()
                    codec?.release()
                } catch (_: Throwable) {
                }
                extractor.release()
            }
        }
    }
}
