package com.venus.stemlab

import android.content.Context
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer

/**
 * Reads any audio the phone can decode into stereo floats, then resamples to what the model wants.
 * Kept here, apart from the screens, so another app can use it unchanged.
 */
object AudioReader {

    /** Decoded audio, interleaved stereo, at [sampleRate]. */
    class Stereo(val left: FloatArray, val right: FloatArray, val sampleRate: Int)

    fun read(context: Context, uri: Uri, targetRate: Int): Stereo {
        val extractor = MediaExtractor()
        var codec: MediaCodec? = null
        try {
            extractor.setDataSource(context, uri, null)
            var track = -1
            var format: MediaFormat? = null
            for (i in 0 until extractor.trackCount) {
                val f = extractor.getTrackFormat(i)
                val mime = f.getString(MediaFormat.KEY_MIME).orEmpty()
                if (mime.startsWith("audio/")) {
                    track = i
                    format = f
                    break
                }
            }
            require(track >= 0 && format != null) { "That file has no audio track the phone can read." }
            extractor.selectTrack(track)
            val mime = format.getString(MediaFormat.KEY_MIME).orEmpty()
            var rate = if (format.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
            } else {
                targetRate
            }
            var channels = if (format.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                format.getInteger(MediaFormat.KEY_CHANNEL_COUNT).coerceAtLeast(1)
            } else {
                1
            }
            codec = MediaCodec.createDecoderByType(mime)
            codec.configure(format, null, null, 0)
            codec.start()
            val left = ArrayList<Float>()
            val right = ArrayList<Float>()
            val info = MediaCodec.BufferInfo()
            var inputDone = false
            var outputDone = false
            var idle = 0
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
                                codec.queueInputBuffer(inIdx, 0, size, extractor.sampleTime.coerceAtLeast(0L), 0)
                                extractor.advance()
                            }
                        }
                    }
                }
                val outIdx = codec.dequeueOutputBuffer(info, 5000)
                when {
                    outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        val f = codec.outputFormat
                        if (f.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                            rate = f.getInteger(MediaFormat.KEY_SAMPLE_RATE).coerceAtLeast(8000)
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
                            val shorts = java.nio.ShortBuffer.allocate(info.size / 2)
                            buffer.order(java.nio.ByteOrder.nativeOrder()).asShortBuffer().let { sb ->
                                sb.get(shorts.array())
                            }
                            val data = shorts.array()
                            var i = 0
                            while (i + channels - 1 < data.size) {
                                val l = data[i] / 32768f
                                val r = if (channels >= 2) data[i + 1] / 32768f else l
                                left.add(l)
                                right.add(r)
                                i += channels
                            }
                        }
                        codec.releaseOutputBuffer(outIdx, false)
                        if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) outputDone = true
                    }
                    outIdx == MediaCodec.INFO_TRY_AGAIN_LATER -> idle++
                }
            }
            require(left.size > 1000) { "That file decoded to almost nothing. Try another one." }
            val l = left.toFloatArray()
            val r = right.toFloatArray()
            return if (rate == targetRate) Stereo(l, r, rate) else Stereo(resample(l, rate, targetRate), resample(r, rate, targetRate), targetRate)
        } finally {
            try {
                codec?.stop()
                codec?.release()
            } catch (_: Throwable) {
            }
            extractor.release()
        }
    }

    private fun resample(input: FloatArray, from: Int, to: Int): FloatArray {
        if (from == to || input.isEmpty()) return input
        val outSize = (input.size.toLong() * to / from).toInt().coerceAtLeast(1)
        val out = FloatArray(outSize)
        val step = from.toDouble() / to
        for (i in 0 until outSize) {
            val pos = i * step
            val i0 = pos.toInt().coerceIn(0, input.size - 1)
            val i1 = (i0 + 1).coerceAtMost(input.size - 1)
            val frac = (pos - i0).toFloat()
            out[i] = input[i0] * (1 - frac) + input[i1] * frac
        }
        return out
    }
}

/**
 * MDX-Net separation. The published graph takes a complex spectrogram chunk and returns the
 * complex spectrogram of everything except the lead vocal; the STFT, chunking, overlap and the
 * lead/backing split happen here, exactly as the model's own host contract says:
 * 44.1 kHz stereo, n_fft 5120, hop 1024, bins 0 to 2047 with the first three zeroed, 256 frame
 * chunks, and channels in left real, left imaginary, right real, right imaginary order.
 */
object MdxEngine {

    private const val N_FFT = 5120
    private const val HOP = 1024
    private const val DIM_F = 2048
    private const val CHUNK_FRAMES = 256
    private const val LEAD_COMPENSATION = 1.065f

    class Result(val backingLeft: FloatArray, val backingRight: FloatArray, val leadLeft: FloatArray, val leadRight: FloatArray, val sampleRate: Int)

    /** Holds one loaded model so a long song is not reloaded for every piece. */
    class Engine(modelFile: File) : AutoCloseable {
        private val env = OrtEnvironment.getEnvironment()
        private val session = env.createSession(
            modelFile.absolutePath,
            OrtSession.SessionOptions().apply { setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT) }
        )

        fun separate(left: FloatArray, right: FloatArray, peak: Float): Result =
            separateWith(session, env, left, right, peak) {}

        override fun close() {
            session.close()
        }
    }

    fun separate(
        modelFile: File,
        left: FloatArray,
        right: FloatArray,
        sampleRate: Int,
        onPercent: (Int) -> Unit
    ): Result {
        require(sampleRate == 44100) { "The MDX model needs 44.1 kHz audio." }
        val env = OrtEnvironment.getEnvironment()
        val session = env.createSession(modelFile.absolutePath, OrtSession.SessionOptions().apply { setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT) })
        try {
            return separateWith(session, env, left, right, 0f, onPercent)
        } finally {
            session.close()
        }
    }

    private fun separateWith(
        session: OrtSession,
        env: OrtEnvironment,
        left: FloatArray,
        right: FloatArray,
        givenPeak: Float,
        onPercent: (Int) -> Unit
    ): Result {
        run {
            val peak = if (givenPeak > 0f) {
                givenPeak
            } else {
                maxOf(
                    left.maxOfOrNull { kotlin.math.abs(it) } ?: 0f,
                    right.maxOfOrNull { kotlin.math.abs(it) } ?: 0f
                ).coerceAtLeast(1e-6f)
            }
            val l = FloatArray(left.size) { left[it] / peak }
            val r = FloatArray(right.size) { right[it] / peak }
            val fft = Dsp.Fft5120()
            val (specL, framesL, bins) = Dsp.stft(l, N_FFT, HOP, fft)
            val (specR, framesR, _) = Dsp.stft(r, N_FFT, HOP, fft)
            require(framesL == framesR)
            val frames = framesL
            val estL = DoubleArray(specL.size)
            val estR = DoubleArray(specR.size)
            val inputName = session.inputNames.first()
            var start = 0
            while (start < frames) {
                val count = minOf(CHUNK_FRAMES, frames - start)
                val buffer = FloatArray(4 * DIM_F * CHUNK_FRAMES)
                for (ch in 0 until 2) {
                    val spec = if (ch == 0) specL else specR
                    for (f in 0 until count) {
                        val frameBase = (start + f) * bins * 2
                        for (b in 0 until DIM_F) {
                            val re = if (b < 3) 0.0 else spec[frameBase + 2 * b]
                            val im = if (b < 3) 0.0 else spec[frameBase + 2 * b + 1]
                            buffer[((ch * 2) * DIM_F + b) * CHUNK_FRAMES + f] = re.toFloat()
                            buffer[((ch * 2 + 1) * DIM_F + b) * CHUNK_FRAMES + f] = im.toFloat()
                        }
                    }
                    val tensor = OnnxTensor.createTensor(
                        env,
                        FloatBuffer.wrap(buffer),
                        longArrayOf(1, 4, DIM_F.toLong(), CHUNK_FRAMES.toLong())
                    )
                    val output = session.run(mapOf(inputName to tensor)).use { it[0] }
                    val array = (output.value as java.nio.FloatBuffer).let { fb ->
                        val copy = FloatArray(fb.remaining())
                        fb.get(copy)
                        copy
                    }
                    tensor.close()
                    for (c in 0 until 2) {
                        val target = if (c == 0) estL else estR
                        for (b in 0 until DIM_F) {
                            for (f in 0 until count) {
                                val re = array[((c * 2) * DIM_F + b) * CHUNK_FRAMES + f].toDouble()
                                val im = array[((c * 2 + 1) * DIM_F + b) * CHUNK_FRAMES + f].toDouble()
                                val index = (start + f) * bins * 2 + 2 * b
                                target[index] = re
                                target[index + 1] = im
                            }
                        }
                    }
                }
                start += count
                onPercent((start * 100 / frames).coerceIn(0, 100))
            }
            val backingL = Dsp.istft(estL, frames, bins, l.size, N_FFT, HOP, fft)
            val backingR = Dsp.istft(estR, frames, bins, r.size, N_FFT, HOP, fft)
            val leadL = FloatArray(l.size) { l[it] - LEAD_COMPENSATION * backingL[it] }
            val leadR = FloatArray(r.size) { r[it] - LEAD_COMPENSATION * backingR[it] }
            return Result(
                FloatArray(l.size) { backingL[it] * peak },
                FloatArray(r.size) { backingR[it] * peak },
                FloatArray(l.size) { leadL[it] * peak },
                FloatArray(r.size) { leadR[it] * peak },
                44100
            )
        }
    }
}
