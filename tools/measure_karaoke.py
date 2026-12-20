"""Time one chunk and measure fidelity for one exported karaoke model.

Usage: measure_karaoke.py <model.onnx> <tag>
Prints JSON: chunk time, peak RSS, and the lead stem for a fixed test signal saved to
/tmp/lead_<tag>.wav so the caller can compare int8 against fp32 on the same input.
"""
import json
import resource
import sys
import time

import numpy as np
import onnxruntime as ort
import soundfile as sf

NFFT, HOP, BINS, FRAMES = 2048, 441, 1025, 1100
SR = 44100


def test_signal(seconds=11.0):
    n = int(SR * seconds)
    t = np.arange(n) / SR
    lead = 0.18 * np.sin(2 * np.pi * 440 * t + 4.0 * np.sin(2 * np.pi * 5.5 * t))
    back = 0.12 * np.sin(2 * np.pi * 330 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.8 * t))
    music = 0.20 * np.sin(2 * np.pi * 110 * t) + 0.10 * np.sin(2 * np.pi * 660 * t)
    rng = np.random.default_rng(11)
    mix = lead + back + music + 0.01 * rng.standard_normal(n)
    mix = mix / max(1e-9, np.abs(mix).max()) * 0.9
    return mix.astype(np.float32)


def pack(mix):
    win = np.hanning(NFFT + 1)[:-1]
    pad = NFFT // 2
    padded = np.pad(mix.astype(np.float64), (pad, pad), mode="reflect")
    frames = 1 + (len(padded) - NFFT) // HOP
    spec = np.zeros((frames, BINS), dtype=np.complex64)
    for i in range(frames):
        spec[i] = np.fft.rfft(padded[i * HOP:i * HOP + NFFT] * win)
    frames = min(frames, FRAMES)
    x = np.zeros((1, 2 * BINS, FRAMES, 2), np.float32)
    for t in range(frames):
        x[0, 0::2, t, 0] = spec[t].real
        x[0, 0::2, t, 1] = spec[t].imag
        x[0, 1::2, t, 0] = spec[t].real
        x[0, 1::2, t, 1] = spec[t].imag
    return x, win, frames


def unpack(out, win, frames):
    spec = np.zeros((frames, BINS), dtype=np.complex128)
    for t in range(frames):
        spec[t] = out[0, 0::2, t, 0] + 1j * out[0, 0::2, t, 1]
    acc = np.zeros((frames - 1) * HOP + NFFT)
    wsum = np.zeros_like(acc)
    for i in range(frames):
        frame = np.fft.irfft(spec[i], n=NFFT)
        acc[i * HOP:i * HOP + NFFT] += frame * win
        wsum[i * HOP:i * HOP + NFFT] += win * win
    return (acc / np.maximum(wsum, 1e-8))[NFFT // 2:NFFT // 2 + int(SR * 11.0)]


def main():
    path, tag = sys.argv[1], sys.argv[2]
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    t0 = time.time()
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    load = time.time() - t0
    name = sess.get_inputs()[0].name
    x, win, frames = pack(test_signal())
    sess.run(None, {name: x})
    t = time.time()
    out = sess.run(None, {name: x})[0]
    run = time.time() - t
    lead = unpack(out, win, frames)
    sf.write("/tmp/lead_%s.wav" % tag, lead.astype(np.float32), SR)
    print(json.dumps({
        "tag": tag,
        "load_seconds": round(load, 2),
        "chunk_seconds": round(run, 2),
        "chunk_audio_seconds": round(FRAMES * HOP / SR, 2),
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
        "output_shape": list(out.shape),
        "output_finite": bool(np.isfinite(out).all()),
        "lead_rms": float(np.sqrt(np.mean(lead ** 2))),
    }))


if __name__ == "__main__":
    main()
