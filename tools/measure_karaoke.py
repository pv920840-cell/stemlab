"""One chunk of the exported karaoke model: wall time and peak RSS, in a clean process."""
import json
import resource
import time

import numpy as np
import onnxruntime as ort

FRAMES = 1100
PATH = "/tmp/karaoke_net_fp16.onnx"

so = ort.SessionOptions()
so.intra_op_num_threads = 1
so.inter_op_num_threads = 1
so.enable_cpu_mem_arena = False
t0 = time.time()
sess = ort.InferenceSession(PATH, so, providers=["CPUExecutionProvider"])
load = time.time() - t0
name = sess.get_inputs()[0].name
x = np.zeros((1, 2050, FRAMES, 2), np.float32)
rng = np.random.default_rng(0)
x[0, :, :, 0] = rng.standard_normal((2050, FRAMES)).astype(np.float32) * 0.5
sess.run(None, {name: x})
t = time.time()
y = sess.run(None, {name: x})[0]
run = time.time() - t
print(json.dumps({
    "frames": FRAMES,
    "audio_seconds": FRAMES * 441 / 44100,
    "load_seconds": round(load, 2),
    "chunk_seconds": round(run, 2),
    "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
    "output_shape": list(y.shape),
    "output_finite": bool(np.isfinite(y).all()),
    "output_absmax": float(np.abs(y).max()),
}))
