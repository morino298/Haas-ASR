"""The GGUF converter's pieces on small synthetic tensors (no model file needed), and a
full conversion when ``HAAS_NEMO`` points at a .nemo file."""

import json

import numpy as np
import pytest
import torch

gguf = pytest.importorskip("gguf")

from ondevice.gguf.convert import (  # noqa: E402
    BATCH_NORM_EPS,
    add_value,
    convert,
    fold_batch_norms,
    storage_type,
)
from ondevice.gguf.q4k import quantize_q4_k  # noqa: E402

Q = gguf.GGMLQuantizationType


def test_fold_batch_norms_matches_conv_then_batchnorm():
    torch.manual_seed(0)
    d, k = 8, 9
    conv = torch.nn.Conv1d(d, d, k, padding=k // 2, groups=d, bias=False)
    bn = torch.nn.BatchNorm1d(d, eps=BATCH_NORM_EPS).eval()
    with torch.no_grad():
        for t in (bn.weight, bn.bias, bn.running_mean):
            t.normal_()
        bn.running_var.uniform_(0.5, 2.0)
    p = "encoder.layers.0.conv."
    weights = {p + "depthwise_conv.weight": conv.weight.detach().clone()}
    weights |= {
        p + f"batch_norm.{n}": getattr(bn, n).detach().clone()
        for n in ("weight", "bias", "running_mean", "running_var")
    }
    weights[p + "batch_norm.num_batches_tracked"] = torch.tensor(0)
    fold_batch_norms(weights)
    assert sorted(weights) == [p + "depthwise_conv.bias", p + "depthwise_conv.weight"]

    x = torch.randn(1, d, 20)
    with torch.no_grad():
        expected = bn(conv(x))
        folded = torch.nn.functional.conv1d(
            x,
            weights[p + "depthwise_conv.weight"],
            weights[p + "depthwise_conv.bias"],
            padding=k // 2,
            groups=d,
        )
    torch.testing.assert_close(folded, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("name", "shape", "weight_type", "expected"),
    [
        ("encoder.layers.3.feed_forward1.linear1.weight", (4096, 1024), Q.F32, Q.F32),
        ("encoder.layers.3.feed_forward1.linear1.weight", (4096, 1024), Q.F16, Q.F16),
        ("encoder.layers.3.feed_forward1.linear1.weight", (4096, 1024), Q.Q8_0, Q.Q8_0),
        ("encoder.layers.3.feed_forward1.linear1.weight", (4096, 1024), Q.Q4_K, Q.Q4_K),
        ("encoder.layers.3.self_attn.linear_q.weight", (1024, 160), Q.Q4_K, Q.Q8_0),
        ("encoder.layers.3.self_attn.linear_q.weight", (1024, 100), Q.Q4_K, Q.F16),
        ("encoder.layers.3.feed_forward1.linear1.bias", (4096,), Q.Q4_K, Q.F32),
        ("encoder.layers.3.conv.depthwise_conv.weight", (1024, 9), Q.Q4_K, Q.F32),
        ("encoder.pre_encode.conv.0.weight", (256, 1, 3, 3), Q.Q4_K, Q.F32),
        ("decoder.prediction.dec_rnn.layers.0.q_proj.weight", (512, 640), Q.Q4_K, Q.F16),
        ("joint.joint_net.2.weight", (3078, 640), Q.Q8_0, Q.F16),
        ("mode_tags.prednet_term", (1, 640), Q.Q4_K, Q.F32),
        ("speaker_modulation.proj.0.weight", (2048, 192), Q.Q8_0, Q.F32),
    ],
)
def test_storage_type(name, shape, weight_type, expected):
    assert storage_type(name, shape, weight_type) == expected


def test_add_value_types(tmp_path):
    path = tmp_path / "values.gguf"
    writer = gguf.GGUFWriter(str(path), "haas")
    values = {
        "t.bool": True,
        "t.int": 7,
        "t.float": 0.5,
        "t.str": "intended",
        "t.ints": [-1, -1],
        "t.floats": [0.5, 1.5],
        "t.strs": ["a", "b"],
        "t.empty": [],
        "t.nested": [[1, 2], [3]],
        "t.none": None,
    }
    for key, value in values.items():
        add_value(writer, key, value)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.close()

    fields = gguf.GGUFReader(str(path)).fields
    assert "t.none" not in fields

    def value(key):
        return fields[key].contents()

    assert value("t.bool") is True
    assert value("t.int") == 7 and fields["t.int"].types == [gguf.GGUFValueType.INT32]
    assert value("t.float") == pytest.approx(0.5)
    assert value("t.str") == "intended"
    assert value("t.ints") == [-1, -1]
    assert value("t.floats") == pytest.approx([0.5, 1.5])
    assert value("t.strs") == ["a", "b"]
    assert json.loads(value("t.empty")) == []
    assert json.loads(value("t.nested")) == [[1, 2], [3]]


def test_q4_k_round_trip():
    rng = np.random.default_rng(0)
    w = rng.standard_normal((64, 512)).astype(np.float32) * 0.05
    w[0, :256] = 0.25  # a flat block
    w[1, :256] = 0.0  # an all-zero block
    q = quantize_q4_k(w)
    assert q.shape == (64, 512 // 256 * 144) and q.dtype == np.uint8
    back = gguf.quants.dequantize(q, Q.Q4_K)
    assert back.shape == w.shape
    rel = np.sqrt(((back - w) ** 2).mean() / (w**2).mean())
    assert rel < 0.1  # ~0.07 for Gaussian weights, as with ggml's quantizer
    np.testing.assert_allclose(back[0, :256], 0.25, rtol=2e-3)
    np.testing.assert_array_equal(back[1, :256], 0.0)


def test_q4_k_rejects_ragged_rows():
    with pytest.raises(ValueError, match="multiple of 256"):
        quantize_q4_k(np.zeros((2, 100), np.float32))


def test_convert_real_model(tmp_path, nemo_path):
    out = tmp_path / "model.gguf"
    types = convert(nemo_path, out, "q8_0")
    reader = gguf.GGUFReader(str(out))
    fields = reader.fields
    assert fields["general.architecture"].contents() == "haas"
    for key in (
        "haas.encoder.d_model",
        "haas.prednet.pred_hidden",
        "haas.decoding.durations",
        "haas.preprocessor.n_fft",
        "tokenizer.ggml.tokens",
        "haas.tokenizer.no_space_before",
    ):
        assert key in fields, key
    names = {t.name for t in reader.tensors}
    assert names == set(types)
    assert types["encoder.layers.0.feed_forward1.linear1.weight"] == "Q8_0"
    assert types["preprocessor.featurizer.fb"] == "F32"
