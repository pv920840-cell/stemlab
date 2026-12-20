package com.venus.stemlab

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/**
 * The DSP the separation engines need, kept apart from the app's screens so it can be reused.
 *
 * The MDX models want a 5120 point STFT with a hop of 1024 at 44.1 kHz. 5120 is 5 times 1024, so
 * the transform is five 1024 point FFTs and a radix 5 combine, which is exact and fast enough on a
 * phone.
 */
object Dsp {

    /** Complex FFT of length 5 * 1024 = 5120, in place on separate real and imaginary arrays. */
    class Fft5120 {
        private val n = 5120
        private val sub = 1024
        private val cosTable = DoubleArray(n / 2) { cos(2.0 * PI * it / n) }
        private val sinTable = DoubleArray(n / 2) { sin(2.0 * PI * it / n) }
        private val subCos = DoubleArray(sub / 2) { cos(2.0 * PI * it / sub) }
        private val subSin = DoubleArray(sub / 2) { sin(2.0 * PI * it / sub) }

        fun forward(re: DoubleArray, im: DoubleArray) {
            val tw = Array(5) { DoubleArray(sub) }
            val twi = Array(5) { DoubleArray(sub) }
            for (r in 0 until 5) {
                val br = DoubleArray(sub)
                val bi = DoubleArray(sub)
                var k = 0
                while (k < sub) {
                    br[k] = re[5 * k + r]
                    bi[k] = im[5 * k + r]
                    k++
                }
                fft1024(br, bi)
                for (q in 0 until sub) {
                    val angle = -2.0 * PI * ((r.toLong() * q) % n) / n
                    val c = cos(angle)
                    val s = sin(angle)
                    tw[r][q] = br[q] * c - bi[q] * s
                    twi[r][q] = br[q] * s + bi[q] * c
                }
            }
            for (q in 0 until sub) {
                for (p in 0 until 5) {
                    var sumRe = 0.0
                    var sumIm = 0.0
                    for (r in 0 until 5) {
                        val angle = -2.0 * PI * ((p.toLong() * r * sub) % n) / n
                        val c = cos(angle)
                        val s = sin(angle)
                        sumRe += tw[r][q] * c - twi[r][q] * s
                        sumIm += tw[r][q] * s + twi[r][q] * c
                    }
                    val index = p * sub + q
                    re[index] = sumRe
                    im[index] = sumIm
                }
            }
        }

        fun inverse(re: DoubleArray, im: DoubleArray) {
            // Conjugate, forward, conjugate, scale.
            for (i in 0 until n) im[i] = -im[i]
            forward(re, im)
            for (i in 0 until n) {
                re[i] /= n
                im[i] = -im[i] / n
            }
        }

        private fun fft1024(re: DoubleArray, im: DoubleArray) {
            var i = 1
            var j = 0
            while (i < sub) {
                var bit = sub shr 1
                while (j and bit != 0) {
                    j = j xor bit
                    bit = bit shr 1
                }
                j = j or bit
                if (i < j) {
                    val tr = re[i]; re[i] = re[j]; re[j] = tr
                    val ti = im[i]; im[i] = im[j]; im[j] = ti
                }
                i++
            }
            var len = 2
            while (len <= sub) {
                val half = len / 2
                val step = sub / len
                var start = 0
                while (start < sub) {
                    var k = 0
                    while (k < half) {
                        val c = subCos[k * step]
                        val s = subSin[k * step]
                        val a = start + k
                        val b = a + half
                        val xr = re[b] * c + im[b] * s
                        val xi = -re[b] * s + im[b] * c
                        re[b] = re[a] - xr
                        im[b] = im[a] - xi
                        re[a] += xr
                        im[a] += xi
                        k++
                    }
                    start += len
                }
                len = len shl 1
            }
        }
    }

    /** Periodic Hann window, the one the model was trained with. */
    fun hann(n: Int): DoubleArray = DoubleArray(n) { 0.5 - 0.5 * cos(2.0 * PI * it / n) }

    /**
     * Short time Fourier transform of one channel. Returns the bins as pairs [real, imag] laid out
     * as [frame][bin] in a flat DoubleArray of length frames * bins * 2.
     */
    fun stft(
        samples: FloatArray,
        nFft: Int = 5120,
        hop: Int = 1024,
        fft: Fft5120 = Fft5120()
    ): Triple<DoubleArray, Int, Int> {
        val bins = nFft / 2 + 1
        val pad = nFft / 2
        val window = hann(nFft)
        val padded = FloatArray(samples.size + 2 * pad)
        // Reflect padding, as the model expects.
        for (i in 0 until pad) {
            padded[i] = samples[(pad - i).coerceIn(0, samples.size - 1)]
            padded[padded.size - 1 - i] = samples[(samples.size - 1 - pad + i).coerceIn(0, samples.size - 1)]
        }
        System.arraycopy(samples, 0, padded, pad, samples.size)
        val frames = 1 + (padded.size - nFft) / hop
        val out = DoubleArray(frames * bins * 2)
        val re = DoubleArray(nFft)
        val im = DoubleArray(nFft)
        for (f in 0 until frames) {
            java.util.Arrays.fill(re, 0.0)
            java.util.Arrays.fill(im, 0.0)
            for (k in 0 until nFft) re[k] = padded[f * hop + k] * window[k]
            fft.forward(re, im)
            val base = f * bins * 2
            for (b in 0 until bins) {
                out[base + 2 * b] = re[b]
                out[base + 2 * b + 1] = im[b]
            }
        }
        return Triple(out, frames, bins)
    }

    /** Inverse of [stft], with overlap add and window normalisation. */
    fun istft(
        spectrum: DoubleArray,
        frames: Int,
        bins: Int,
        length: Int,
        nFft: Int = 5120,
        hop: Int = 1024,
        fft: Fft5120 = Fft5120()
    ): FloatArray {
        val window = hann(nFft)
        val total = (frames - 1) * hop + nFft
        val acc = DoubleArray(total)
        val wsum = DoubleArray(total)
        val re = DoubleArray(nFft)
        val im = DoubleArray(nFft)
        for (f in 0 until frames) {
            val base = f * bins * 2
            for (b in 0 until bins) {
                re[b] = spectrum[base + 2 * b]
                im[b] = spectrum[base + 2 * b + 1]
            }
            // Only half the spectrum is carried; the rest is its conjugate mirror, which is what
            // makes the inverse come back as a real signal at full amplitude.
            for (b in 1 until bins - 1) {
                re[nFft - b] = re[b]
                im[nFft - b] = -im[b]
            }
            for (b in bins until nFft - (bins - 1)) {
                if (b > nFft - bins + 1) {
                    re[b] = 0.0
                    im[b] = 0.0
                }
            }
            fft.inverse(re, im)
            for (k in 0 until nFft) {
                val v = re[k] * window[k]
                acc[f * hop + k] += v
                wsum[f * hop + k] += window[k] * window[k]
            }
        }
        val pad = nFft / 2
        val out = FloatArray(length)
        for (i in 0 until length) {
            val index = i + pad
            if (index < total) {
                val w = wsum[index]
                out[i] = if (w > 1e-8) (acc[index] / w).toFloat() else 0f
            }
        }
        return out
    }

    /** Writes 16 bit stereo PCM to a WAV file. */

    /**
     * Complex FFT of length 2048, iterative radix 2, in place on separate real and imaginary
     * arrays. The MedleyVox models want 2048 point frames at 24 kHz.
     */
    class Fft2048 {
        private val n = 2048
        private val cosTable = DoubleArray(n / 2) { cos(2.0 * PI * it / n) }
        private val sinTable = DoubleArray(n / 2) { sin(2.0 * PI * it / n) }
        private val reversed = IntArray(n).also { table ->
            var bits = 0
            while ((1 shl bits) < n) bits++
            for (i in 0 until n) {
                var value = i
                var result = 0
                for (b in 0 until bits) {
                    result = (result shl 1) or (value and 1)
                    value = value shr 1
                }
                table[i] = result
            }
        }

        fun forward(re: DoubleArray, im: DoubleArray) {
            transform(re, im, inverse = false)
        }

        fun inverse(re: DoubleArray, im: DoubleArray) {
            transform(re, im, inverse = true)
        }

        private fun transform(re: DoubleArray, im: DoubleArray, inverse: Boolean) {
            for (i in 0 until n) {
                val j = reversed[i]
                if (j > i) {
                    var t = re[i]; re[i] = re[j]; re[j] = t
                    t = im[i]; im[i] = im[j]; im[j] = t
                }
            }
            var size = 2
            while (size <= n) {
                val half = size / 2
                val step = n / size
                for (start in 0 until n step size) {
                    var k = 0
                    for (offset in 0 until half) {
                        val wr = cosTable[k]
                        val wi = if (inverse) sinTable[k] else -sinTable[k]
                        val a = start + offset
                        val b = a + half
                        val xr = re[b] * wr - im[b] * wi
                        val xi = re[b] * wi + im[b] * wr
                        re[b] = re[a] - xr
                        im[b] = im[a] - xi
                        re[a] += xr
                        im[a] += xi
                        k += step
                    }
                }
                size *= 2
            }
            if (inverse) {
                for (i in 0 until n) {
                    re[i] /= n
                    im[i] /= n
                }
            }
        }
    }

    /** The window MedleyVox uses: the square root of a periodic Hann, so analysis and synthesis
     *  windows multiply back to a Hann and the round trip is exact at a quarter frame hop. */
    fun sqrtHann(n: Int): DoubleArray = DoubleArray(n) {
        kotlin.math.sqrt(0.5 - 0.5 * cos(2.0 * PI * it / n))
    }

    private const val MV_NFFT = 2048
    private const val MV_HOP = 512

    /** MedleyVox analysis: 2048 point frames, hop 512, square root Hann, reflect padding. */
    fun stftMedleyVox(samples: FloatArray, fft: Fft2048 = Fft2048()): Triple<DoubleArray, Int, Int> {
        val nFft = MV_NFFT
        val hop = MV_HOP
        val bins = nFft / 2 + 1
        val pad = nFft / 2
        val window = sqrtHann(nFft)
        val padded = FloatArray(samples.size + 2 * pad)
        for (i in 0 until pad) {
            padded[i] = samples[(pad - i).coerceIn(0, samples.size - 1)]
            padded[padded.size - 1 - i] = samples[(samples.size - 1 - pad + i).coerceIn(0, samples.size - 1)]
        }
        System.arraycopy(samples, 0, padded, pad, samples.size)
        val frames = 1 + (padded.size - nFft) / hop
        val out = DoubleArray(frames * bins * 2)
        val re = DoubleArray(nFft)
        val im = DoubleArray(nFft)
        for (f in 0 until frames) {
            java.util.Arrays.fill(re, 0.0)
            java.util.Arrays.fill(im, 0.0)
            for (k in 0 until nFft) re[k] = padded[f * hop + k] * window[k]
            fft.forward(re, im)
            val base = f * bins * 2
            for (b in 0 until bins) {
                out[base + 2 * b] = re[b]
                out[base + 2 * b + 1] = im[b]
            }
        }
        return Triple(out, frames, bins)
    }

    /** MedleyVox synthesis, the exact inverse of [stftMedleyVox]. */
    fun istftMedleyVox(
        spectrum: DoubleArray,
        frames: Int,
        bins: Int,
        length: Int,
        fft: Fft2048 = Fft2048()
    ): FloatArray {
        val nFft = MV_NFFT
        val hop = MV_HOP
        val window = sqrtHann(nFft)
        val total = (frames - 1) * hop + nFft
        val acc = DoubleArray(total)
        val wsum = DoubleArray(total)
        val re = DoubleArray(nFft)
        val im = DoubleArray(nFft)
        for (f in 0 until frames) {
            val base = f * bins * 2
            java.util.Arrays.fill(re, 0.0)
            java.util.Arrays.fill(im, 0.0)
            for (b in 0 until bins) {
                re[b] = spectrum[base + 2 * b]
                im[b] = spectrum[base + 2 * b + 1]
            }
            for (b in 1 until bins - 1) {
                re[nFft - b] = re[b]
                im[nFft - b] = -im[b]
            }
            fft.inverse(re, im)
            for (k in 0 until nFft) {
                val index = f * hop + k
                acc[index] += re[k] * window[k]
                wsum[index] += window[k] * window[k]
            }
        }
        val pad = nFft / 2
        val out = FloatArray(length)
        for (i in 0 until length) {
            val index = i + pad
            if (index < total) {
                val norm = wsum[index]
                out[i] = if (norm > 1e-8) (acc[index] / norm).toFloat() else 0f
            }
        }
        return out
    }

    fun writeWav(file: java.io.File, left: FloatArray, right: FloatArray, sampleRate: Int) {
        val frames = minOf(left.size, right.size)
        val dataBytes = frames * 4
        val header = java.nio.ByteBuffer.allocate(44).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        header.put("RIFF".toByteArray())
        header.putInt(36 + dataBytes)
        header.put("WAVE".toByteArray())
        header.put("fmt ".toByteArray())
        header.putInt(16)
        header.putShort(1)
        header.putShort(2)
        header.putInt(sampleRate)
        header.putInt(sampleRate * 4)
        header.putShort(4)
        header.putShort(16)
        header.put("data".toByteArray())
        header.putInt(dataBytes)
        file.outputStream().use { out ->
            out.write(header.array())
            val buffer = java.nio.ByteBuffer.allocate(frames * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN)
            for (i in 0 until frames) {
                buffer.putShort((left[i].coerceIn(-1f, 1f) * 32767f).toInt().toShort())
                buffer.putShort((right[i].coerceIn(-1f, 1f) * 32767f).toInt().toShort())
            }
            out.write(buffer.array())
        }
    }
}
