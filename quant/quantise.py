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

quantize_dynamic("inline_fp32.onnx", "int8_matmul.onnx", weight_type=QuantType.QInt8,
                 per_channel=True, reduce_range=False, op_types_to_quantize=["MatMul", "Gemm"])
print("after dynamic int8:", json.dumps(counts("int8_matmul.onnx")),
      "megabytes by dtype:", json.dumps(payload("int8_matmul.onnx")),
      "bytes", os.path.getsize("int8_matmul.onnx"))

# ---------------------------------------------------------------- 2. weight-only int8 for the Convs
# The dynamic pass only quantises matrix work, so the band-split convolutions are still float32.
# Weight-only int8 keeps the graph's arithmetic in float: each Conv reads its int8 weights through
# a dequantise step with one scale per output channel. That is the gentlest way to shrink them.
m = onnx.load("int8_matmul.onnx", load_external_data=False)
inits = {init.name: init for init in m.graph.initializer}
conv_weights = []
for node in m.graph.node:
    if node.op_type == "Conv" and len(node.input) > 1:
        w = inits.get(node.input[1])
        if w is not None and w.data_type == TensorProto.FLOAT:
            conv_weights.append((node, w))
# Where the float32 bytes actually live: which ops consume them.
consumer = {}
for node in m.graph.node:
    for inp in node.input:
        init = inits.get(inp)
        if init is not None and init.data_type == TensorProto.FLOAT:
            n = 1
            for d in init.dims:
                n *= d
            consumer.setdefault(node.op_type, [0, 0])
            consumer[node.op_type][0] += 1
            consumer[node.op_type][1] += n * 4
print("float32 consumers:", json.dumps({k: {"tensors": v[0], "megabytes": round(v[1] / 1e6, 1)}
                                        for k, v in sorted(consumer.items(), key=lambda kv: -kv[1][1])}))
biggest = sorted(
    [(i.name, int(np.prod(i.dims)) * 4, i.dims) for i in m.graph.initializer
     if i.data_type == TensorProto.FLOAT], key=lambda x: -x[1])[:5]
print("largest float32 tensors:", json.dumps([[n, b, list(d)] for n, b, d in biggest]))
print("float32 convolution weights found:", len(conv_weights))

new_inits, new_nodes, dropped = [], [], set()
for node, w in conv_weights:
    arr = numpy_helper.to_array(w).astype(np.float32)
    if arr.ndim < 2:
        continue
    flat = arr.reshape(arr.shape[0], -1)
    scale = np.maximum(np.abs(flat).max(axis=1) / 127.0, 1e-8).astype(np.float32)
    q = np.clip(np.round(flat / scale[:, None]), -127, 127).astype(np.int8).reshape(arr.shape)
    q_name, s_name = w.name + "_int8", w.name + "_scale"
    new_inits.append(numpy_helper.from_array(q, q_name))
    new_inits.append(numpy_helper.from_array(scale, s_name))
    new_nodes.append(onnx.helper.make_node(
        "DequantizeLinear", [q_name, s_name], [w.name],
        name=w.name + "_dequant", axis=0))
    dropped.add(w.name)

kept = [init for init in m.graph.initializer if init.name not in dropped]
del m.graph.initializer[:]
m.graph.initializer.extend(kept + new_inits)
nodes = list(m.graph.node)
del m.graph.node[:]
m.graph.node.extend(new_nodes + nodes)
onnx.checker.check_model(m, full_check=False)
onnx.save_model(m, "int8_small.onnx", save_as_external_data=False)

print("final:", json.dumps(counts("int8_small.onnx")),
      "megabytes by dtype:", json.dumps(payload("int8_small.onnx")),
      "bytes", os.path.getsize("int8_small.onnx"))

os.makedirs("out", exist_ok=True)
target = "out/duality_kara2_student_core_t1100_int8w.onnx"
shutil.copyfile("int8_small.onnx", target)
digest = hashlib.sha256(open(target, "rb").read()).hexdigest()
print("ASSET " + json.dumps({"path": target, "bytes": os.path.getsize(target), "sha256": digest}))
