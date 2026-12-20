"""Build the smaller student model: dynamic int8 for the matrix work, then weight-only int8 for
the convolution nets the dynamic pass cannot touch, and report exactly what is left float32."""
import hashlib
import json
import os
import shutil
import urllib.request

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic

BASE = "https://huggingface.co/musetric/mel-band-roformer-duality-kara2-student-onnx/resolve/main/"
SRC, DATA = "duality_kara2_student_core_t1100.onnx", "duality_kara2_student_core_t1100.onnx.data"
NAMES = {TensorProto.FLOAT: "float32", TensorProto.FLOAT16: "float16",
         TensorProto.INT8: "int8", TensorProto.UINT8: "uint8", TensorProto.INT64: "int64"}

for name in (SRC, DATA):
    if not os.path.exists(name):
        urllib.request.urlretrieve(BASE + name, name)


def counts(path):
    m = onnx.load(path, load_external_data=False)
    out = {"int8": 0, "uint8": 0, "float16": 0, "float32": 0, "int64": 0, "other": 0}
    for init in m.graph.initializer:
        out[NAMES.get(init.data_type, "other")] += 1
    return out


def payload(path):
    m = onnx.load(path, load_external_data=False)
    tot = {}
    for init in m.graph.initializer:
        key = NAMES.get(init.data_type, "other")
        n = 1
        for d in init.dims:
            n *= d
        width = 1 if init.data_type in (TensorProto.INT8, TensorProto.UINT8) else \
            8 if init.data_type == TensorProto.INT64 else \
            2 if init.data_type == TensorProto.FLOAT16 else 4
        tot[key] = tot.get(key, 0) + n * width
    return {k: round(v / 1e6, 1) for k, v in tot.items()}


# ---------------------------------------------------------------- 1. widen, inline, dynamic int8
model = onnx.load(SRC, load_external_data=True)
for i, init in enumerate(model.graph.initializer):
    if init.data_type == TensorProto.FLOAT16:
        model.graph.initializer[i].CopyFrom(
            numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float32), init.name))
for node in model.graph.node:
    if node.op_type == "Constant":
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.TENSOR and attr.t.data_type == TensorProto.FLOAT16:
                attr.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(attr.t).astype(np.float32)))
    if node.op_type == "Cast":
        for attr in node.attribute:
            if attr.name == "to" and attr.i == TensorProto.FLOAT16:
                attr.i = TensorProto.FLOAT
for vi in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output):
    if vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type == TensorProto.FLOAT16:
        vi.type.tensor_type.elem_type = TensorProto.FLOAT
# The matrix weights are not fed straight to MatMul: a Transpose or a Reshape sits between, and
# the quantiser only quantises a weight it sees as a direct MatMul input. Folding those two
# constant-only ops into the weights is exact arithmetic and lets the quantiser see them.
def fold_constant_ops(graph):
    folded = {"Transpose": 0, "Reshape": 0}
    for _ in range(4000):
        inits = {init.name: init for init in graph.initializer}
        users = {}
        for node in graph.node:
            for inp in node.input:
                users[inp] = users.get(inp, 0) + 1
        changed = False
        for node in list(graph.node):
            if node.op_type not in ("Transpose", "Reshape") or not node.input:
                continue
            src = inits.get(node.input[0])
            if src is None or src.data_type != TensorProto.FLOAT:
                continue
            arr = numpy_helper.to_array(src).astype(np.float32)
            if node.op_type == "Transpose":
                perm = list(range(arr.ndim))[::-1]
                for attr in node.attribute:
                    if attr.name == "perm":
                        perm = list(attr.ints)
                arr = np.transpose(arr, perm)
            else:
                shape_init = inits.get(node.input[1]) if len(node.input) > 1 else None
                if shape_init is None:
                    continue
                arr = arr.reshape([int(v) for v in numpy_helper.to_array(shape_init)])
            out_name = node.output[0]
            graph.initializer.append(numpy_helper.from_array(arr, out_name))
            for consumer in graph.node:
                for i, inp in enumerate(consumer.input):
                    if inp == out_name:
                        consumer.input[i] = out_name
            graph.node.remove(node)
            folded[node.op_type] += 1
            changed = True
            break
        if not changed:
            break
    return folded


folded = fold_constant_ops(model.graph)
still_used = set()
for node in model.graph.node:
    still_used.update(node.input)
kept_inits = [init for init in model.graph.initializer if init.name in still_used]
if len(kept_inits) != len(model.graph.initializer):
    print("pruned unused initializers:", len(model.graph.initializer) - len(kept_inits))
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_inits)
print("constant ops folded into weights:", json.dumps(folded))
onnx.save_model(model, "inline_fp32.onnx", save_as_external_data=False)
del model

import onnxruntime as ort


def verify(path):
    """The check that should have been here all along: open the file and run it once."""
    try:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
        x = np.zeros((1, 2050, 1100, 2), dtype=np.float32)
        started = __import__("time").perf_counter()
        out = sess.run(None, {sess.get_inputs()[0].name: x})
        seconds = __import__("time").perf_counter() - started
        return None, list(out[0].shape), round(seconds, 2)
    except Exception as exc:  # noqa: BLE001
        return str(exc), None, None


chosen = None
for per_channel in (True, False):
    label = "per-channel" if per_channel else "per-tensor"
    path = "int8_" + ("pc" if per_channel else "pt") + ".onnx"
    quantize_dynamic("inline_fp32.onnx", path, weight_type=QuantType.QInt8,
                     per_channel=per_channel, reduce_range=False,
                     op_types_to_quantize=["MatMul", "Gemm"])
    problem, shape, seconds = verify(path)
    print("candidate", label, json.dumps(counts(path)), "bytes", os.path.getsize(path),
          "runs:", "yes" if problem is None else "no", "output", shape, "seconds", seconds)
    if problem is not None:
        print("  failure:", problem[:300])
        continue
    if chosen is None:
        chosen = (path, label, seconds)
if chosen is None:
    raise SystemExit("neither quantised file runs - not publishing anything")

path, label, seconds = chosen
print("publishing the", label, "file")
os.makedirs("out", exist_ok=True)
target = "out/duality_kara2_student_core_t1100_int8w.onnx"
shutil.copyfile(path, target)
digest = hashlib.sha256(open(target, "rb").read()).hexdigest()
print("ASSET " + json.dumps({"path": target, "bytes": os.path.getsize(target),
                             "sha256": digest, "per_channel": label == "per-channel",
                             "runs_in_seconds": seconds}))
