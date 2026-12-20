"""Reproduce the reference separation for the public Musetric karaoke ONNX, host STFT in numpy."""
import json
import numpy as np
import onnxruntime as ort
import soundfile as sf

NFFT, HOP, BINS, T = 2048, 441, 1025, 1100
MODEL = "/tmp/student/duality_kara2_student_core_t1100.onnx"
DATA = "tools/testdata"


def stft(sig):
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NFFT) / NFFT)
    pad = np.pad(sig, ((0, 0), (NFFT // 2, NFFT // 2)))
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(T)[:, None]
    return np.fft.rfft(pad[:, idx] * win, axis=-1), win


def istft(spec, win, length):
    acc = np.zeros((2, (T - 1) * HOP + NFFT))
    wsum = np.zeros_like(acc)
    for i in range(T):
        frame = np.fft.irfft(spec[:, i, :], n=NFFT)      # (2, NFFT)
        acc[:, i * HOP:i * HOP + NFFT] += frame * win
        wsum[:, i * HOP:i * HOP + NFFT] += win * win
    return (acc / np.maximum(wsum, 1e-8))[:, NFFT // 2:NFFT // 2 + length]


def as_complex(mask):
    packed = mask[..., 0] + 1j * mask[..., 1]          # (2050, T)
    return packed.reshape(BINS, 2, T).transpose(1, 2, 0)   # (2, T, BINS)


def rms(a):
    return float(np.sqrt(np.mean(np.asarray(a) ** 2)))


def corr(a, b):
    n = min(a.shape[-1], b.shape[-1])
    return float(np.corrcoef(a[:, :n].ravel(), b[:, :n].ravel())[0, 1])


def main():
    mix_in, _ = sf.read(f"{DATA}/rehbara_mix.wav", dtype="float32")
    mix_in = mix_in.T.astype(np.float64)                # (2, N)
    spec, win = stft(mix_in)
    arr = spec.transpose(2, 0, 1).reshape(2 * BINS, T)  # row = 2*freq + channel
    rep = np.zeros((1, 2 * BINS, T, 2), np.float32)
    rep[0, :, :, 0] = arr.real
    rep[0, :, :, 1] = arr.imag

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    sess = ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])
    masks = sess.run(None, {sess.get_inputs()[0].name: rep})[0]

    m0, m1 = as_complex(masks[0]), as_complex(masks[1])
    voc_s = spec * m0
    back_s = voc_s * m1
    lead_s = voc_s - back_s
    inst_s = spec - voc_s
    n = mix_in.shape[1]
    out = {
        "masks_shape": list(masks.shape),
        "masks_finite": bool(np.isfinite(masks).all()),
        "mix": istft(spec, win, n), "vocals": istft(voc_s, win, n),
        "lead": istft(lead_s, win, n), "backing": istft(back_s, win, n),
        "instrumental": istft(inst_s, win, n),
    }
    refs = {k: sf.read(f"{DATA}/rehbara_{k}.wav", dtype="float32")[0].T for k in ("inst", "lead", "back")}
    report = {
        "masks_shape": out["masks_shape"],
        "masks_finite": out["masks_finite"],
        "masks_range": [float(np.nanmin(masks)), float(np.nanmax(masks))],
        "rms": {k: rms(out[k]) for k in ("mix", "vocals", "lead", "backing", "instrumental")},
        "rms_uvr": {k: rms(refs[k]) for k in refs},
        "corr_instrumental_vs_uvr": corr(out["instrumental"], refs["inst"]),
        "corr_lead_vs_uvr": corr(out["lead"], refs["lead"]),
        "corr_backing_vs_uvr": corr(out["backing"], refs["back"]),
    }
    text = json.dumps(report, indent=1)
    print(text)
    open("/tmp/gate_report.json", "w").write(text)


if __name__ == "__main__":
    main()
