"""Gate test for the public Musetric karaoke ONNX: load it, run one T=1100 window with host STFT."""
import json
import os
import numpy as np
import onnxruntime as ort
import soundfile as sf

NFFT, HOP, BINS, T = 2048, 441, 1025, 1100
MODEL = "/tmp/student/duality_kara2_student_core_t1100.onnx"


def stft_pack(mono, channel_major=False):
    win = np.hanning(NFFT + 1)[:-1]
    pad = NFFT // 2
    p = np.pad(mono.astype(np.float64), (pad, pad), mode="reflect")
    frames = 1 + (len(p) - NFFT) // HOP
    use = min(frames, T)
    spec = np.zeros((T, BINS), dtype=np.complex64)
    for i in range(use):
        spec[i] = np.fft.rfft(p[i * HOP:i * HOP + NFFT] * win)
    z = np.zeros((1, 2 * BINS, T, 2), np.float32)
    if channel_major:
        z[0, 0:BINS, :use, 0] = spec[:use].real.T
        z[0, 0:BINS, :use, 1] = spec[:use].imag.T
        z[0, BINS:2 * BINS, :use, 0] = spec[:use].real.T
        z[0, BINS:2 * BINS, :use, 1] = spec[:use].imag.T
    else:
        z[0, 0::2, :use, 0] = spec[:use].real.T
        z[0, 0::2, :use, 1] = spec[:use].imag.T
        z[0, 1::2, :use, 0] = spec[:use].real.T
        z[0, 1::2, :use, 1] = spec[:use].imag.T
    return z, spec, win, use


def istft(spec, win, use, length):
    acc = np.zeros((use - 1) * HOP + NFFT)
    wsum = np.zeros_like(acc)
    for i in range(use):
        frame = np.fft.irfft(spec[i], n=NFFT)
        acc[i * HOP:i * HOP + NFFT] += frame * win
        wsum[i * HOP:i * HOP + NFFT] += win * win
    out = acc / np.maximum(wsum, 1e-8)
    return out[NFFT // 2:NFFT // 2 + length]


def rms(a):
    return float(np.sqrt(np.mean(np.asarray(a) ** 2)))


def main():
    report = {}
    x, sr = sf.read("tools/testdata/mixture.wav", dtype="float32")
    n = int(len(x) * 44100 / sr)
    mono = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    z, spec, win, use = stft_pack(mono)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    sess = ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])
    report["input_shape"] = list(sess.get_inputs()[0].shape)
    report["output_shape_declared"] = list(sess.get_outputs()[0].shape)
    masks = sess.run(None, {sess.get_inputs()[0].name: z})[0]
    report["masks_shape"] = list(masks.shape)
    report["masks_finite"] = bool(np.isfinite(masks).all())
    report["masks_min"] = float(np.nanmin(masks))
    report["masks_max"] = float(np.nanmax(masks))

    def plane(p):
        return (p[0::2, :use, 0] + 1j * p[0::2, :use, 1]).T[:use]

    mix_spec = spec[:use]
    voc_spec = mix_spec * plane(masks[0])
    backing_spec = voc_spec * plane(masks[1])
    lead_spec = voc_spec - backing_spec
    inst_spec = mix_spec - voc_spec
    mix = istft(mix_spec, win, use, len(mono))
    stems = {
        "vocals": istft(voc_spec, win, use, len(mono)),
        "backing": istft(backing_spec, win, use, len(mono)),
        "lead": istft(lead_spec, win, use, len(mono)),
        "instrumental": istft(inst_spec, win, use, len(mono)),
    }
    report["frames_used"] = use
    report["mix_rms"] = rms(mix)
    report["stems"] = {k: {"rms": rms(v), "ratio_to_mix": rms(v) / max(rms(mix), 1e-12),
                           "finite": bool(np.isfinite(v).all())} for k, v in stems.items()}
    # second pass: channel-major packing, to see which one the graph actually expects
    z2, spec2, win2, use2 = stft_pack(mono, channel_major=True)
    m2 = sess.run(None, {sess.get_inputs()[0].name: z2})[0]
    mix2 = istft(spec2[:use2], win2, use2, len(mono))
    voc2 = istft(spec2[:use2] * (m2[0][0::2, :use2, 0] + 1j * m2[0][0::2, :use2, 1]).T[:use2], win2, use2, len(mono))
    inst2 = istft(spec2[:use2] - spec2[:use2] * (m2[0][0::2, :use2, 0] + 1j * m2[0][0::2, :use2, 1]).T[:use2], win2, use2, len(mono))
    report["channel_major"] = {
        "masks_finite": bool(np.isfinite(m2).all()),
        "masks_range": [float(np.nanmin(m2)), float(np.nanmax(m2))],
        "mix_rms": rms(mix2),
        "vocals_ratio": rms(voc2) / max(rms(mix2), 1e-12),
        "instrumental_ratio": rms(inst2) / max(rms(mix2), 1e-12),
    }
    text = json.dumps(report, indent=1)
    print(text)
    open("/tmp/gate_report.json", "w").write(text)


if __name__ == "__main__":
    main()
