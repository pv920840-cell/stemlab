import json
import os
import time
import urllib.request

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic

BASE = "https://huggingface.co/musetric/mel-band-roformer-duality-kara2-student-onnx/resolve/main/"
SRC, DATA = "duality_kara2_student_core_t1100.onnx", "duality_kara2_student_core_t1100.onnx.data"
N_FFT, HOP, T, F = 2048, 441, 1100, 1025

for name in (SRC, DATA):
    if not os.path.exists(name):
        urllib.request.urlretrieve(BASE + name, name)

# Quantised copy, built the way step 1 proved: widen fp16 weights, inline, then dynamic int8.
if not os.path.exists("int8_matmul.onnx"):
    model = onnx.load(SRC, load_external_data=True)
    for i, init in enumerate(model.graph.initializer):
        if init.data_type == TensorProto.FLOAT16:
            model.graph.initializer[i].CopyFrom(
                numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float32), init.name))
    # The graph carries float16 in three more places than the initializers: Constant tensors,
    # Cast nodes that narrow to float16, and declared value types. All three have to be widened,
    # or the quantiser inserts a dynamic quantise step in front of a float16 value and the model
    # it writes is invalid.
    import onnx as _onnx
    for node in model.graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.type == _onnx.AttributeProto.TENSOR and attr.t.data_type == TensorProto.FLOAT16:
                    attr.t.CopyFrom(numpy_helper.from_array(
                        numpy_helper.to_array(attr.t).astype(np.float32)))
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == TensorProto.FLOAT16:
                    attr.i = TensorProto.FLOAT
    def widen_type(value_info):
        if value_info.type.HasField("tensor_type") and \
                value_info.type.tensor_type.elem_type == TensorProto.FLOAT16:
            value_info.type.tensor_type.elem_type = TensorProto.FLOAT
    for vi in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output):
        widen_type(vi)
    onnx.save_model(model, "inline_fp32.onnx", save_as_external_data=False)
    quantize_dynamic("inline_fp32.onnx", "int8_matmul.onnx", weight_type=QuantType.QInt8,
                     per_channel=True, reduce_range=False, op_types_to_quantize=["MatMul", "Gemm"])

# A music-like window of the model's own length: three chords, a beat, and a moving formant
# "voice". It is generated here because the audio we would rather use belongs to a person and
# this repository is public.
n = T * HOP
rng = np.random.default_rng(11)
t = np.arange(n) / 44100.0
chords = [220.0, 261.63, 329.63]
music = np.zeros(n)
for k, f0 in enumerate(chords):
    seg = (t >= k * (n / 44100.0) / 3) & (t < (k + 1) * (n / 44100.0) / 3)
    for h in (1, 2, 3, 5):
        music += seg * (0.10 / h) * np.sin(2 * np.pi * f0 * h * t)
beat = np.zeros(n)
for b in range(int(n / 44100.0 * 2)):
    i0 = int(b * 22050)
    env = np.exp(-np.arange(0, min(4000, n - i0)) / 800.0)
    beat[i0:i0 + env.size] += 0.12 * env * rng.standard_normal(env.size)
voice = 0.22 * np.sin(2 * np.pi * (300 + 40 * np.sin(2 * np.pi * 3 * t)) * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.7 * t))
mix = np.clip(voice + music + beat, -1, 1).astype(np.float32)

window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)
padded = np.pad(mix, (1024, 1024))
spec = np.zeros((1, 2 * F, T, 2), dtype=np.float32)
frames = np.zeros((T, F), dtype=np.complex64)
for fr in range(T):
    start = fr * HOP
    chunk = padded[start:start + N_FFT] * window
    f = np.fft.rfft(chunk)
    frames[fr] = f
    spec[0, 2 * np.arange(F), fr, 0] = f.real
    spec[0, 2 * np.arange(F), fr, 1] = f.imag
    spec[0, 2 * np.arange(F) + 1, fr, 0] = f.real
    spec[0, 2 * np.arange(F) + 1, fr, 1] = f.imag


def masks_for(path, providers):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(path, sess_options=so, providers=providers)
    name_in = sess.get_inputs()[0].name
    sess.run(None, {name_in: spec})
    started = time.perf_counter()
    out = sess.run(None, {name_in: spec})[0]
    return out, time.perf_counter() - started


def plane(mask, p):
    return (mask[p, 0::2, :, 0] + 1j * mask[p, 0::2, :, 1]).T  # (T, F)


def to_signal(spec_frames, mask_frames):
    out = np.zeros(T * HOP + N_FFT)
    norm = np.zeros_like(out)
    for fr in range(T):
        frame = np.fft.irfft(spec_frames[fr] * mask_frames[fr], n=N_FFT)
        start = fr * HOP
        out[start:start + N_FFT] += frame * window
        norm[start:start + N_FFT] += window ** 2
    ok = norm > 1e-6
    out[ok] /= norm[ok]
    return out[:n]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x.astype(np.float64)))))


def stems(mask):
    m0, m1 = plane(mask, 0), plane(mask, 1)
    vocals = to_signal(frames, m0)
    backing = to_signal(frames * m0, m1)
    lead = vocals - backing
    instruments = mix - vocals
    return {"vocals": vocals, "backing": backing, "lead": lead, "instruments": instruments}


fp16_mask, fp16_seconds = masks_for(SRC, ["CPUExecutionProvider"])
int8_mask, int8_seconds = masks_for("int8_matmul.onnx", ["CPUExecutionProvider"])
a, b = stems(fp16_mask), stems(int8_mask)


def corr(x, y):
    return float(np.corrcoef(x.astype(np.float64), y.astype(np.float64))[0, 1])


summary = {
    "onnxruntime": ort.__version__,
    "fp16_seconds": round(fp16_seconds, 3),
    "int8_seconds": round(int8_seconds, 3),
    "speed_ratio": round(fp16_seconds / int8_seconds, 3),
    "corr_instrumental": corr(a["instruments"], b["instruments"]),
    "corr_lead": corr(a["lead"], b["lead"]),
    "rms_fp16": {"mix": rms(mix), **{k: rms(v) for k, v in a.items()}},
    "rms_int8": {"mix": rms(mix), **{k: rms(v) for k, v in b.items()}},
    "non_finite_fp16": int(np.count_nonzero(~np.isfinite(fp16_mask))),
    "non_finite_int8": int(np.count_nonzero(~np.isfinite(int8_mask))),
}
print("SUMMARY " + json.dumps(summary))
