import json
import time
import urllib.request

import numpy as np
import onnxruntime as ort

BASE = "https://huggingface.co/musetric/mel-band-roformer-duality-kara2-student-onnx/resolve/main/"
FILES = ["duality_kara2_student_core_t1100.onnx", "duality_kara2_student_core_t1100.onnx.data"]
N_FFT, HOP, T = 2048, 441, 1100

for name in FILES:
    urllib.request.urlretrieve(BASE + name, name)

n = T * HOP
rng = np.random.default_rng(7)
t = np.arange(n) / 44100.0
voice = 0.32 * np.sin(2 * np.pi * 220 * t) + 0.18 * np.sin(2 * np.pi * 660 * t)
music = 0.25 * np.sin(2 * np.pi * 110 * t) + 0.05 * rng.standard_normal(n)
left = np.clip(voice + music, -1, 1)
right = np.clip(voice * 0.8 + music * 1.1, -1, 1)
stereo = np.stack([left, right], axis=1).astype(np.float32)

window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)
padded = np.pad(stereo, ((1024, 1024), (0, 0)))
spec = np.zeros((1, 2 * (N_FFT // 2 + 1), T, 2), dtype=np.float32)
for frame in range(T):
    start = frame * HOP
    chunk = padded[start:start + N_FFT] * window[:, None]
    f = np.fft.rfft(chunk, axis=0)
    for ch in range(2):
        spec[0, 2 * np.arange(N_FFT // 2 + 1) + ch, frame, 0] = f[:, ch].real
        spec[0, 2 * np.arange(N_FFT // 2 + 1) + ch, frame, 1] = f[:, ch].imag

print("available providers:", ort.get_available_providers())


def make(providers):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    return ort.InferenceSession(FILES[0], sess_options=so, providers=providers)


def timed(sess):
    name_in = sess.get_inputs()[0].name
    sess.run(None, {name_in: spec})
    started = time.perf_counter()
    out = sess.run(None, {name_in: spec})[0]
    return time.perf_counter() - started, out


results = {}
errors = {}
for label, providers in (("default", ["CPUExecutionProvider"]),
                         ("xnnpack", ["XNNPACKExecutionProvider", "CPUExecutionProvider"])):
    try:
        sess = make(providers)
        seconds, out = timed(sess)
        results[label] = (seconds, out)
        print(label, "seconds", round(seconds, 3), "out", out.shape)
    except Exception as exc:  # noqa: BLE001
        errors[label] = str(exc)
        print(label, "failed:", exc)

base = results["default"][1].ravel().astype(np.float64)
summary = {"onnxruntime": ort.__version__, "errors": errors}
for label, (seconds, out) in results.items():
    entry = {"seconds": round(seconds, 3)}
    if label != "default":
        other = out.ravel().astype(np.float64)
        entry["correlation"] = float(np.corrcoef(base, other)[0, 1])
        entry["max_abs_diff"] = float(np.max(np.abs(base - other)))
    summary[label] = entry
if "default" in results and "xnnpack" in results:
    summary["speedup"] = round(results["default"][0] / results["xnnpack"][0], 3)
print("SUMMARY " + json.dumps(summary))
