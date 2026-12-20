An int8 copy of musetric's Mel-Band RoFormer Duality KARA 2 student ONNX model, made for testing on a phone.

Source: https://huggingface.co/musetric/mel-band-roformer-duality-kara2-student-onnx by musetric, Apache-2.0.
The model was distilled from Aname's Mel-Band Roformer Duality, and its lead and backing split was distilled from UVR MDX-Net KARA 2 by Anjok07 and contributors.

How this copy was made: the float16 weights were widened to float32, the external data was inlined into one file, and onnxruntime dynamic quantisation was applied with QInt8 weights, per channel, on MatMul and Gemm, and the convolution weights that pass cannot touch were converted to weight-only int8, one scale per output channel, dequantised inside the graph so the arithmetic stays in float.

Licence: Apache-2.0, the same as the source. This copy is not affiliated with or endorsed by musetric.

It is a smaller copy. Whether it is a faster one on any particular phone is not claimed here; it has only been measured on a desktop x86 runner so far.
