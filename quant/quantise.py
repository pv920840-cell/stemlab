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


import hashlib
import shutil

os.makedirs("out", exist_ok=True)
target = "out/duality_kara2_student_core_t1100_int8.onnx"
shutil.copyfile("int8_matmul.onnx", target)
digest = hashlib.sha256(open(target, "rb").read()).hexdigest()
size = os.path.getsize(target)
print("ASSET " + json.dumps({"path": target, "bytes": size, "sha256": digest}))
