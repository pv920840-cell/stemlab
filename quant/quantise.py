import json
import os
import urllib.request

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic

BASE = "https://huggingface.co/musetric/mel-band-roformer-duality-kara2-student-onnx/resolve/main/"
SRC = "duality_kara2_student_core_t1100.onnx"
DATA = "duality_kara2_student_core_t1100.onnx.data"
NAMES = {TensorProto.FLOAT: "float32", TensorProto.FLOAT16: "float16",
         TensorProto.INT8: "int8", TensorProto.UINT8: "uint8"}


def counts(path):
    m = onnx.load(path, load_external_data=False)
    out = {"int8": 0, "uint8": 0, "float16": 0, "float32": 0, "other": 0}
    for init in m.graph.initializer:
        out[NAMES.get(init.data_type, "other")] += 1
    return out, os.path.getsize(path)


for name in (SRC, DATA):
    if not os.path.exists(name):
        urllib.request.urlretrieve(BASE + name, name)

src_counts, src_size = counts(SRC)
print("source", json.dumps(src_counts), "graph bytes", src_size,
      "data bytes", os.path.getsize(DATA))

# One self-contained float32 file: external data inlined, fp16 weights widened, because the
# dynamic quantiser only touches float32 weights and silently skips everything else.
model = onnx.load(SRC, load_external_data=True)
widened = 0
for i, init in enumerate(model.graph.initializer):
    if init.data_type == TensorProto.FLOAT16:
        arr = numpy_helper.to_array(init).astype(np.float32)
        model.graph.initializer[i].CopyFrom(numpy_helper.from_array(arr, init.name))
        widened += 1
print("widened fp16 initializers:", widened)
onnx.save_model(model, "inline_fp32.onnx", save_as_external_data=False)
inline_counts, inline_size = counts("inline_fp32.onnx")
print("inline", json.dumps(inline_counts), "bytes", inline_size)

quantize_dynamic("inline_fp32.onnx", "int8_matmul.onnx",
                 weight_type=QuantType.QInt8, per_channel=True, reduce_range=False,
                 op_types_to_quantize=["MatMul", "Gemm"])
q_counts, q_size = counts("int8_matmul.onnx")
print("int8 MatMul+Gemm", json.dumps(q_counts), "bytes", q_size,
      "ratio", round(q_size / inline_size, 3))

summary = {"source": src_counts, "source_bytes": src_size, "data_bytes": os.path.getsize(DATA),
           "inline_bytes": inline_size, "int8": q_counts, "int8_bytes": q_size,
           "ratio": round(q_size / inline_size, 3)}
if q_counts["int8"] == 0:
    quantize_dynamic("inline_fp32.onnx", "int8_all.onnx",
                     weight_type=QuantType.QInt8, per_channel=True, reduce_range=False,
                     op_types_to_quantize=["MatMul", "Gemm", "Conv"])
    q2_counts, q2_size = counts("int8_all.onnx")
    print("int8 MatMul+Gemm+Conv", json.dumps(q2_counts), "bytes", q2_size)
    summary["int8_with_conv"] = q2_counts
    summary["int8_with_conv_bytes"] = q2_size
print("SUMMARY " + json.dumps(summary))
