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
    print("downloaded", name)

# Synthetic 11 s stereo window: nothing of anyone's music, the same bytes every run.
n = T * HOP
rng = np.random.default_rng(7)
t = np.arange(n) / 44100.0
voice = 0.32 * np.sin(2 * np.pi * 220 * t) + 0.18 * np.sin(2 * np.pi * 660 * t)
music = 0.25 * np.sin(2 * np.pi * 110 * t) + 0.05 * rng.standard_normal(n)
left = np.clip(voice + music, -1, 1)
right = np.clip(voice * 0.8 + music * 1.1, -1, 1)
stereo = np.stack([left, right], axis=1).astype(np.float32)

# The app's own spectrogram: periodic Hann, centre pad 1024, hop 441, packed 2*freq+channel, re then im.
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
print("input", spec.shape, float(np.abs(spec).mean()))


def session(level):
    so = ort.SessionOptions()
    so.graph_optimization_level = level
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    return ort.InferenceSession(FILES[0], sess_options=so, providers=["CPUExecutionProvider"])


def run(sess):
    name_in = sess.get_inputs()[0].name
    out = sess.run(None, {name_in: spec})[0]
    return out


results = {}
for label, level in (("disabled", ort.GraphOptimizationLevel.ORT_DISABLE_ALL),
                     ("all", ort.GraphOptimizationLevel.ORT_ENABLE_ALL)):
    sess = session(level)
    run(sess)  # warm up
    started = time.perf_counter()
    out = run(sess)
    seconds = time.perf_counter() - started
    results[label] = (seconds, out)
    print(label, "seconds", round(seconds, 3), "out", out.shape)

a = results["disabled"][1].ravel().astype(np.float64)
b = results["all"][1].ravel().astype(np.float64)
corr = float(np.corrcoef(a, b)[0, 1])
maxdiff = float(np.max(np.abs(a - b)))
summary = {
    "seconds_disabled": round(results["disabled"][0], 3),
    "seconds_all": round(results["all"][0], 3),
    "speedup": round(results["disabled"][0] / results["all"][0], 3),
    "correlation": corr,
    "max_abs_diff": maxdiff,
    "onnxruntime": ort.__version__,
}
print("SUMMARY " + json.dumps(summary))
