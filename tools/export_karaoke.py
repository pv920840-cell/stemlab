"""Export UVR's Mel-Band karaoke checkpoint to ONNX, network only, fp16.

Contract matches the app's host STFT: input stft_repr [1, 2050, T, 2] packed as
2*frequency + channel, output the lead-vocal spectrogram in the same packing.
The app derives backing and instruments itself.
"""
import json
import os
import subprocess
import sys

import torch
from einops import pack, rearrange, repeat, unpack

sys.path.insert(0, os.environ.get("MSS_DIR", "/opt/mss"))
from models.bs_roformer.mel_band_roformer import MelBandRoformer  # noqa: E402

CKPT = os.environ["CKPT"]
OUT_FP32 = "/tmp/karaoke_net_fp32.onnx"
OUT_FP16 = "/tmp/karaoke_net_fp16.onnx"

ARGS = dict(dim=384, depth=6, stereo=True, num_stems=1, time_transformer_depth=1,
            freq_transformer_depth=1, num_bands=60, dim_head=64, heads=8,
            attn_dropout=0, ff_dropout=0, flash_attn=True, dim_freqs_in=1025,
            sample_rate=44100, stft_n_fft=2048, stft_hop_length=441, stft_win_length=2048,
            stft_normalized=False, mask_estimator_depth=2)


class Net(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model
        self.register_buffer(
            "denom",
            model.num_bands_per_freq.repeat_interleave(model.audio_channels).clamp(min=1e-8),
        )

    def forward(self, stft_repr):
        m = self.m
        batch = stft_repr.shape[0]
        frames = stft_repr.shape[2]
        arange = torch.arange(batch)[..., None]
        x = stft_repr[arange, m.freq_indices]
        x = rearrange(x, "b f t c -> b t (f c)")
        x = m.band_split(x)
        for block in m.layers:
            time_t, freq_t = block
            x = rearrange(x, "b t f d -> b f t d")
            x, ps = pack([x], "* t d")
            x = time_t(x)
            x, = unpack(x, ps, "* t d")
            x = rearrange(x, "b f t d -> b t f d")
            x, ps = pack([x], "* f d")
            x = freq_t(x)
            x, = unpack(x, ps, "* f d")
        masks = torch.stack([fn(x) for fn in m.mask_estimators], dim=1)
        masks = rearrange(masks, "b n t (f c) -> b n f t c", c=2)
        sr = rearrange(stft_repr, "b f t c -> b 1 f t c")
        idx = repeat(m.freq_indices, "f -> b n f t", b=batch, n=1, t=frames)
        idx = idx.unsqueeze(-1).expand(-1, -1, -1, -1, 2)
        summed = torch.zeros_like(sr).scatter_add_(2, idx, masks)
        avg = summed / self.denom.view(1, 1, -1, 1, 1)
        sr_re, sr_im = sr[..., 0], sr[..., 1]
        m_re, m_im = avg[..., 0], avg[..., 1]
        out_re = sr_re * m_re - sr_im * m_im
        out_im = sr_re * m_im + sr_im * m_re
        return rearrange(torch.stack([out_re, out_im], dim=-1), "b 1 f t c -> b f t c")


def to_fp16(graph):
    """Half precision, with the operators that break when only half their inputs change left alone."""
    try:
        from onnxruntime.transformers.float16 import convert_float_to_float16 as ort_fp16
        return ort_fp16(graph, keep_io_types=True, op_block_list=["ScatterElements"])
    except Exception as exc:  # noqa: BLE001
        print("onnxruntime converter failed, falling back:", exc)
        from onnxconverter_common import float16
        return float16.convert_float_to_float16(graph, keep_io_types=True,
                                                disable_shape_infer=True,
                                                op_block_list=["Clip", "Pow", "Sqrt", "LayerNormalization"])


def verify_loads(path):
    try:
        return _verify_loads(path)
    except Exception as exc:  # noqa: BLE001
        return "fp16 load failed: " + str(exc)[-300:]


def _verify_loads(path):
    import numpy as np
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    x = np.zeros((1, 2050, 16, 2), np.float32)
    y = sess.run(None, {name: x})[0]
    assert y.shape == (1, 2050, 16, 2), y.shape
    assert np.isfinite(y).all()
    return "ok"


def main():
    model = MelBandRoformer(**ARGS)
    state = torch.load(CKPT, map_location="cpu", mmap=True, weights_only=False)
    model.load_state_dict(state, strict=True, assign=True)
    del state
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    net = Net(model).eval()
    dummy = torch.zeros(1, 2050, 32, 2)
    with torch.no_grad():
        shape = tuple(net(dummy).shape)
    torch.onnx.export(
        net, dummy, OUT_FP32,
        input_names=["stft_repr"], output_names=["lead"],
        opset_version=17, do_constant_folding=False, dynamo=False, external_data=True,
        dynamic_axes={"stft_repr": {2: "frames"}, "lead": {2: "frames"}},
    )
    del net, model


    import onnx
    graph = onnx.load(OUT_FP32)
    small = to_fp16(graph)
    onnx.save(small, OUT_FP16)
    fp16_status = verify_loads(OUT_FP16)

    out_int8 = "/tmp/karaoke_net_int8.onnx"
    from onnxruntime.quantization import QuantType, quantize_dynamic
    # The fp32 graph keeps its weights in a side file; materialise them first or the quantiser
    # walks past every initialiser and writes a file the same size as fp32.
    inline = "/tmp/karaoke_inline.onnx"
    onnx.save(onnx.load(OUT_FP32), inline)
    quantize_dynamic(inline, out_int8, weight_type=QuantType.QInt8, per_channel=True,
                     reduce_range=False, op_types_to_quantize=["MatMul", "Gemm", "Conv"])

    report = {
        "output_shape": list(shape),
        "fp32_bytes": os.path.getsize(OUT_FP32),
        "fp16_bytes": os.path.getsize(OUT_FP16),
        "int8_bytes": os.path.getsize(out_int8),
        "fp16_status": fp16_status,
    }
    report["int8_note"] = "not smaller than fp32" if os.path.getsize(out_int8) > 0.9 * os.path.getsize(OUT_FP32) else "smaller"
    report["inline_bytes"] = os.path.getsize(inline)

    import soundfile as sf
    import numpy as np
    if "fp32" in measures and "lead_rms" in measures["fp32"]:
        base, _ = sf.read("/tmp/lead_fp32.wav", dtype="float32")
        for tag in ("fp16", "int8"):
            if tag not in measures or "lead_rms" not in measures[tag]:
                continue
            other, _ = sf.read("/tmp/lead_%s.wav" % tag, dtype="float32")
            n = min(len(base), len(other))
            a, b = base[:n], other[:n]
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            report["vs_fp32_" + tag] = {
                "correlation": round(float(np.dot(a, b) / denom), 6) if denom > 0 else None,
                "rms_ratio": round(float(np.sqrt(np.mean(b ** 2)) / max(1e-9, np.sqrt(np.mean(a ** 2)))), 4),
                "max_abs_diff": round(float(np.max(np.abs(a - b))), 6),
            }
    text = json.dumps(report, indent=1)
    print(text)
    with open("/tmp/report_export.json", "w", encoding="utf-8") as fh:
        fh.write(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write("```json\n" + text + "\n```\n")


if __name__ == "__main__":
    main()
