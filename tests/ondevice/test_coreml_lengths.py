"""The float16 encoder's ``encoded_length`` against NeMo's, for every input length.

A tiny random encoder with the release encoder's subsampling (8x, depthwise striding),
converted to float16 as convert.py does and run through Core ML on the CPU, where float16
rounds integers above 2,048 (``precision.py``). No model file is needed; macOS only.
"""

import platform
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(platform.system() != "Darwin", reason="Core ML runs on macOS")

WINDOW = 3008  # the longest default window (30 s), well past float16's 2,048
N_MELS = 128


@pytest.fixture(scope="module")
def encoder():
    from nemo.collections.asr.modules import ConformerEncoder

    torch.manual_seed(0)
    return ConformerEncoder(
        feat_in=N_MELS,
        n_layers=1,
        d_model=32,
        subsampling="dw_striding",
        subsampling_factor=8,
        subsampling_conv_channels=8,
        ff_expansion_factor=2,
        self_attention_model="rel_pos",
        n_heads=2,
        conv_kernel_size=9,
        xscaling=True,
        untie_biases=True,
    ).eval()


@pytest.fixture(scope="module")
def model(encoder, tmp_path_factory):
    import coremltools as ct

    from ondevice.coreml.convert import convert_encoder
    from ondevice.coreml.encoder import EncoderExport

    ref = SimpleNamespace(
        encoder=encoder, joint_enc=torch.nn.Linear(32, 16), film_weight=None, film_bias=None
    )
    path = tmp_path_factory.mktemp("lengths") / "encoder.mlpackage"
    convert_encoder(EncoderExport(ref).eval(), WINDOW, "fp16").save(str(path))
    return ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_ONLY)


def test_encoded_length_is_exact_for_every_length(encoder, model):
    from nemo.collections.asr.parts.submodules.subsampling import calc_length

    pre = encoder.pre_encode
    lengths = torch.arange(1, WINDOW + 1)
    expected = calc_length(
        lengths,
        all_paddings=pre._left_padding + pre._right_padding,
        kernel_size=pre._kernel_size,
        stride=pre._stride,
        ceil_mode=pre._ceil_mode,
        repeat_num=pre._sampling_num,
    ).tolist()
    mel = np.zeros((1, N_MELS, WINDOW), np.float32)
    got = [
        int(model.predict({"mel": mel, "length": np.array([n], np.int32)})["encoded_length"][0])
        for n in range(1, WINDOW + 1)
    ]
    wrong = [
        (n, g, e) for n, g, e in zip(range(1, WINDOW + 1), got, expected, strict=True) if g != e
    ]
    assert not wrong, f"{len(wrong)} lengths differ (length, got, NeMo's): {wrong[:5]}"
