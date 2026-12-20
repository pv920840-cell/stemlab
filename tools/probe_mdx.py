"""Compare a reference host (audio-separator) with the app's own numpy path on the same input.

Answers one question: what input convention do the 6144/3072 MDX models expect, so the app
can reproduce the reference host exactly. Prints numbers only.
"""
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf

SR = 44100
DUR = 5.0


def make_mix(path):
    n = int(SR * DUR)
    t = np.arange(n) / SR
    vocal = 0.20 * np.sin(2 * np.pi * 440 * t + 4.0 * np.sin(2 * np.pi * 5.5 * t))
    bass = 0.22 * np.sin(2 * np.pi * 110 * t)
    keys = 0.12 * np.sin(2 * np.pi * 660 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.7 * t))
    rng = np.random.default_rng(7)
    mix = vocal + bass + keys + 0.01 * rng.standard_normal(n)
    mix = mix / max(1e-9, np.abs(mix).max()) * 0.9
    sf.write(path, np.stack([mix, mix], 1), SR)
    return mix.astype(np.float32)


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def corr(a, b):
    n = min(len(a), len(b))
    return float(np.corrcoef(a[:n], b[:n])[0, 1])


def reference_run(model_filename, model_dir, mix_path, out_dir):
    from audio_separator.separator import Separator

    os.makedirs(out_dir, exist_ok=True)
    sep = Separator(model_file_dir=model_dir, output_dir=out_dir, output_format="WAV")
    sep.load_model(model_filename=model_filename)
    files = sep.separate(mix_path)
    stems = {}
    for f in files:
        name = os.path.basename(f)
        data, sr = sf.read(f, dtype="float32")
        if data.ndim > 1:
            data = data[:, 0]
        stems[name] = data
    return stems


def app_run(model_path, nfft, dimf, mix, normalise):
    """The app's own path: 256-frame chunks, bins 0..dimf-1 with the first three zeroed."""
    import onnxruntime as ort

    hop, chunk = 1024, 256
    peak = float(np.abs(mix).max())
    sig = (mix / peak).astype(np.float64)
    win = np.hanning(nfft + 1)[:-1]
    pad = nfft // 2
    padded = np.pad(sig, (pad, pad), mode="reflect")
    nf = 1 + (len(padded) - nfft) // hop
    spec = np.zeros((nf, nfft // 2 + 1), dtype=np.complex64)
    for i in range(nf):
        spec[i] = np.fft.rfft(padded[i * hop:i * hop + nfft] * win)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    est = np.zeros_like(spec)
    start = 0
    while start < nf:
        count = min(chunk, nf - start)
        block = spec[start:start + count, :dimf].T.copy()
        block[:3] = 0
        scale = 1.0
        if normalise == "chunk":
            scale = max(float(np.abs(block).max()), 1e-9)
            block = block / scale
        elif normalise == "song":
            scale = max(float(np.abs(spec[:, :dimf]).max()), 1e-9)
            block = block / scale
        buf = np.zeros((1, 4, dimf, chunk), dtype=np.float32)
        for ch in (0, 1):
            buf[0, ch * 2, :, :count] = block.real
            buf[0, ch * 2 + 1, :, :count] = block.imag
        out = sess.run(None, {iname: buf})[0][0]
        for ch in (0, 1):
            est[start:start + count, :dimf] = (out[ch * 2, :, :count] + 1j * out[ch * 2 + 1, :, :count]).T * scale
        start += count
    acc = np.zeros((nf - 1) * hop + nfft)
    wsum = np.zeros_like(acc)
    for i in range(nf):
        frame = np.fft.irfft(est[i].astype(np.complex128), n=nfft)
        acc[i * hop:i * hop + nfft] += frame * win
        wsum[i * hop:i * hop + nfft] += win * win
    return ((acc / np.maximum(wsum, 1e-8))[pad:pad + len(sig)] * peak).astype(np.float32)


def main():
    work = os.environ.get("PROBE_DIR", "/tmp/probe")
    os.makedirs(work, exist_ok=True)
    model_dir = os.path.join(work, "models")
    os.makedirs(model_dir, exist_ok=True)
    mix_path = os.path.join(work, "mix.wav")
    mix = make_mix(mix_path)
    report = {"mix_rms": rms(mix)}

    model_filename = "UVR-MDX-NET-Inst_HQ_3.onnx"
    try:
        stems = reference_run(model_filename, model_dir, mix_path, os.path.join(work, "ref"))
        report["reference_stems"] = {
            k: {"rms": rms(v), "corr_with_mix": corr(v, mix)} for k, v in stems.items()
        }
    except Exception as exc:  # noqa: BLE001 - report, do not fail the probe
        report["reference_error"] = f"{type(exc).__name__}: {exc}"
        stems = {}

    model_path = os.path.join(model_dir, model_filename)
    if not os.path.isfile(model_path):
        report["model_error"] = "model file missing after reference run"
        print(json.dumps(report, indent=1))
        return

    ref_inst = None
    for name, data in stems.items():
        if "instrumental" in name.lower() or "inst" in name.lower():
            ref_inst = data
    for mode in ("none", "chunk", "song"):
        try:
            out = app_run(model_path, 6144, 3072, mix, mode)
            entry = {"rms": rms(out), "corr_with_mix": corr(out, mix)}
            if ref_inst is not None:
                entry["corr_with_reference_instrumental"] = corr(out, ref_inst)
            report[f"app_{mode}"] = entry
        except Exception as exc:  # noqa: BLE001
            report[f"app_{mode}_error"] = f"{type(exc).__name__}: {exc}"

    text = json.dumps(report, indent=1)
    print(text)
    with open(os.path.join(work, "report.json"), "w", encoding="utf-8") as fh:
        fh.write(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write("```json\n" + json.dumps(report, indent=1) + "\n```\n")


if __name__ == "__main__":
    main()
