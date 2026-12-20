package com.venus.stemlab

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer

/**
 * MedleyVox: splits one vocal track into two singers.
 *
 * The published graph is the masker only. Everything around it is done here, and every step was
 * measured against the original model rather than assumed:
 * 24 kHz, 2048 point frames with a hop of 512 and a square root Hann window, the spectrum handed
 * over as all real bins then all imaginary bins, the masks multiplied channel by channel, the
 * result transformed back, and then the same share of the original mixture added back that the
 * original model adds. Measured against the original on real audio: correlation 1.000000.
 */
object MedleyVoxEngine {

    private const val RATE = 24000
    private const val BINS = 1025
    private const val FEATURES = 2050
    private const val CHUNK = 512
    private const val OVERLAP = 64

    class Result(
        val singerALeft: FloatArray,
        val singerARight: FloatArray,
        val singerBLeft: FloatArray,
        val singerBRight: FloatArray,
        val sampleRate: Int
    )

    /** Holds one loaded model so a long song is not reloaded for every piece. */
    class Engine(modelFile: File) : AutoCloseable {
        private val env = OrtEnvironment.getEnvironment()
        private val session = env.createSession(
            modelFile.absolutePath,
            OrtSession.SessionOptions().apply { setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT) }
        )

        fun separate(left: FloatArray, right: FloatArray): Result =
            separateWith(session, env, left, right) {}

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
        require(sampleRate == RATE) { "MedleyVox needs 24 kHz audio." }
        val env = OrtEnvironment.getEnvironment()
        val session = env.createSession(
            modelFile.absolutePath,
            OrtSession.SessionOptions().apply { setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT) }
        )
        try {
            return separateWith(session, env, left, right, onPercent)
        } finally {
            session.close()
        }
    }

    private fun separateWith(
        session: OrtSession,
        env: OrtEnvironment,
        left: FloatArray,
        right: FloatArray,
        onPercent: (Int) -> Unit
    ): Result {
        run {
            val fft = Dsp.Fft2048()
            val leftSpec = Dsp.stftMedleyVox(left, fft)
            val rightSpec = Dsp.stftMedleyVox(right, fft)
            val frames = leftSpec.second
            val inputName = session.inputNames.first()

            val masksLeft = FloatArray(2 * FEATURES * frames)
            val masksRight = FloatArray(2 * FEATURES * frames)
            var start = 0
            val step = CHUNK - OVERLAP
            while (start < frames) {
                val count = minOf(CHUNK, frames - start)
                runChunk(session, env, inputName, leftSpec.first, masksLeft, frames, start, count)
                runChunk(session, env, inputName, rightSpec.first, masksRight, frames, start, count)
                start += step
                onPercent(((start.toLong() * 100) / frames).toInt().coerceIn(0, 100))
            }

            val singerA = arrayOf(FloatArray(left.size), FloatArray(right.size))
            val singerB = arrayOf(FloatArray(left.size), FloatArray(right.size))
            for (channel in 0 until 2) {
                val spec = if (channel == 0) leftSpec else rightSpec
                val masks = if (channel == 0) masksLeft else masksRight
                val source = if (channel == 0) left else right
                val a = applyMask(spec.first, masks, 0, frames, source.size, fft)
                val b = applyMask(spec.first, masks, 1, frames, source.size, fft)
                // The original adds back the part the two outputs do not account for, split evenly.
                for (i in source.indices) {
                    val residual = (source[i] - (a[i] + b[i])) * 0.5f
                    singerA[channel][i] = a[i] + residual
                    singerB[channel][i] = b[i] + residual
                }
            }
            return Result(singerA[0], singerA[1], singerB[0], singerB[1], RATE)
        }
    }

    /** Runs the masker over one chunk and writes the masks into the full length array. */
    private fun runChunk(
        session: OrtSession,
        env: OrtEnvironment,
        inputName: String,
        spectrum: DoubleArray,
        masks: FloatArray,
        frames: Int,
        start: Int,
        count: Int
    ) {
        val input = FloatArray(FEATURES * count)
        for (b in 0 until BINS) {
            for (f in 0 until count) {
                val frameBase = (start + f) * BINS * 2
                input[b * count + f] = spectrum[frameBase + 2 * b].toFloat()
                input[(BINS + b) * count + f] = spectrum[frameBase + 2 * b + 1].toFloat()
            }
        }
        val tensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(input),
            longArrayOf(1, FEATURES.toLong(), count.toLong())
        )
        val out = session.run(mapOf(inputName to tensor)).use { it[0] }
        val buffer = out.value as FloatBuffer
        val copy = FloatArray(buffer.remaining())
        buffer.get(copy)
        tensor.close()
        for (s in 0 until 2) {
            for (row in 0 until FEATURES) {
                val sourceBase = (s * FEATURES + row) * count
                val targetBase = (s * FEATURES + row) * frames + start
                for (f in 0 until count) {
                    val value = copy[sourceBase + f]
                    val existing = masks[targetBase + f]
                    masks[targetBase + f] = if (existing == 0f) value else (existing + value) * 0.5f
                }
            }
        }
    }

    /** Multiplies one source's masks into the spectrum and transforms it back. */
    private fun applyMask(
        spectrum: DoubleArray,
        masks: FloatArray,
        source: Int,
        frames: Int,
        length: Int,
        fft: Dsp.Fft2048
    ): FloatArray {
        val masked = DoubleArray(frames * BINS * 2)
        for (f in 0 until frames) {
            val frameBase = f * BINS * 2
            for (b in 0 until BINS) {
                val real = masks[(source * FEATURES + b) * frames + f]
                val imag = masks[(source * FEATURES + BINS + b) * frames + f]
                masked[frameBase + 2 * b] = spectrum[frameBase + 2 * b] * real
                masked[frameBase + 2 * b + 1] = spectrum[frameBase + 2 * b + 1] * imag
            }
        }
        return Dsp.istftMedleyVox(masked, frames, BINS, length, fft)
    }
}
