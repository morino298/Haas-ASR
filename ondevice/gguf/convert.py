"""Convert a Haas ``.nemo`` file to GGUF for the ``haas-gguf`` runtime.

    uv run --group ondevice python -m ondevice.gguf.convert \\
        --nemo Haas-ja-v1.5.nemo --out haas-ja-v1.5-f16.gguf --type f16

One file holds the whole ASR model: every mode, and the speaker-conditioning (FiLM)
parameters when the model has them. A model's speaker network (``speaker_embedder.*``,
which computes voiceprints) is left out: the runtime takes a voiceprint as input.
``general.name`` is the output file's name unless ``--name`` is given. Layout:

* tensors keep their NeMo state-dict names, with three changes: each encoder layer's
  BatchNorm is folded into its depthwise convolution (``conv.batch_norm.*`` dropped,
  ``conv.depthwise_conv.bias`` added), kernel-size-1 Conv1d weights are stored as 2-D
  matrices, and the mode and FiLM parameters get fixed names (``mode_tags.prednet_term``,
  ``speaker_modulation.proj.0.{weight,bias}``) whatever their module path;
* ``--type`` sets the encoder's matrix weights (attention, feed-forward, pointwise
  convolutions, subsampling output): f32, f16, q8_0 or q4_k, falling back to q8_0 / f16
  where a row size does not fit the block. Other tensors are f16 (f32 in an f32 file),
  and vectors, the mel filterbank, the window, KDA gate parameters, attention position
  biases, the subsampling convolutions, the folded depthwise kernels, the mode vectors
  and the FiLM projection are always f32 (they are small; the runtime's convolutions
  take f32 kernels, and the model keeps its FiLM weights in f32);
* hyperparameters are ``haas.*`` keys: every key of the NeMo config's encoder,
  prediction network and speaker-condition sections as given, plus the effective
  preprocessor settings and the decoding settings. ``haas.speaker.kind`` is always
  written (``film`` when the config leaves it out, as haas_asr reads it), and
  ``haas.speaker.embedder``, the speaker network's config, is kept as a JSON string for
  reference only: the network itself is not in the file.

Models the runtime cannot run exactly are refused here: time reduction inside the encoder
(``encoder.reduction``) and a normalised prediction network (``decoder.normalization_mode``).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import gguf
import numpy as np
import sentencepiece as spm
import torch
from gguf import GGMLQuantizationType as Q
from omegaconf import DictConfig, OmegaConf

from ondevice.common.tokenizer import tokenizer_json
from ondevice.gguf.q4k import QK_K, quantize_q4_k
from ondevice.reference.kda import NORM_EPS as PREDNET_NORM_EPS
from ondevice.reference.kda import QK_L2NORM_EPS
from ondevice.reference.model import (
    FILM_BIAS,
    FILM_WEIGHT,
    MODE_TERM,
    config_max_symbols,
    take_mode_tags,
    take_speaker_embedder,
    take_speaker_film,
)
from ondevice.reference.nemo_file import NemoFile, read_nemo

ARCH = "haas"
WEIGHT_TYPES = {"f32": Q.F32, "f16": Q.F16, "q8_0": Q.Q8_0, "q4_k": Q.Q4_K}

# NeMo module defaults the config does not carry (the prediction network's come from the
# reference's kda.py).
LAYER_NORM_EPS = 1e-5  # nn.LayerNorm in the Conformer layers
BATCH_NORM_EPS = 1e-5  # nn.BatchNorm1d in the Conformer convolution module
POS_EMB_BASE = 10000.0  # RelPositionalEncoding's sinusoid base
NORMALIZE_EPS = 1e-5  # added to the per-feature standard deviation

# Every tensor the runtime knows, after the renames above.
_LAYER = r"encoder\.layers\.\d+\."
KNOWN = re.compile(
    "|".join(
        [
            r"preprocessor\.featurizer\.(window|fb)",
            r"encoder\.pre_encode\.(conv\.\d+|out)\.(weight|bias)",
            _LAYER + r"norm_(feed_forward[12]|self_att|conv|out)\.(weight|bias)",
            _LAYER + r"feed_forward[12]\.linear[12]\.(weight|bias)",
            _LAYER + r"self_attn\.(linear_(q|k|v|out|pos)\.(weight|bias)|pos_bias_[uv])",
            _LAYER + r"conv\.(pointwise_conv[12]|depthwise_conv)\.(weight|bias)",
            r"decoder\.prediction\.embed\.weight",
            r"decoder\.prediction\.dec_rnn\.(norms\.\d+|final_norm)\.(weight|bias)",
            r"decoder\.prediction\.dec_rnn\.layers\.\d+\."
            r"([qkvbo]_proj|[qkv]_conv1d|[fg]_proj\.[01]|o_norm)\.(weight|bias)",
            r"decoder\.prediction\.dec_rnn\.layers\.\d+\.(A_log|dt_bias)",
            r"joint\.(enc|pred|joint_net\.2)\.(weight|bias)",
            re.escape(MODE_TERM),
            re.escape(FILM_WEIGHT),
            re.escape(FILM_BIAS),
        ]
    )
)
ENCODER_MATRIX = re.compile(
    r"encoder\.(pre_encode\.out|layers\.\d+\.(self_attn\.linear_(q|k|v|out|pos)"
    r"|feed_forward[12]\.linear[12]|conv\.pointwise_conv[12]))\.weight"
)
ALWAYS_F32 = re.compile(
    r"preprocessor\..*|encoder\.pre_encode\.conv\..*|.*\.(A_log|dt_bias|pos_bias_[uv])"
    r"|.*\.conv\.depthwise_conv\.weight|mode_tags\..*|speaker_modulation\..*"
)


# ---------------------------------------------------------------------- tensors
_BN_PARAMS = ("weight", "bias", "running_mean", "running_var")


def fold_batch_norms(weights: dict[str, torch.Tensor]) -> None:
    """Fold each Conformer convolution module's BatchNorm (eval statistics) into the
    depthwise convolution before it: w' = w * s, b' = (b - mean) * s + beta, with
    s = gamma / sqrt(var + eps)."""
    for key in [k for k in weights if k.endswith(".conv.batch_norm.weight")]:
        prefix = key.removesuffix("batch_norm.weight")
        bn = {n: weights.pop(f"{prefix}batch_norm.{n}").double() for n in _BN_PARAMS}
        weights.pop(f"{prefix}batch_norm.num_batches_tracked", None)
        scale = bn["weight"] / torch.sqrt(bn["running_var"] + BATCH_NORM_EPS)
        conv_w = f"{prefix}depthwise_conv.weight"
        conv_b = f"{prefix}depthwise_conv.bias"
        bias = weights.get(conv_b, torch.zeros_like(scale)).double()
        weights[conv_w] = (weights[conv_w].double() * scale[:, None, None]).float()
        weights[conv_b] = ((bias - bn["running_mean"]) * scale + bn["bias"]).float()


def collect_tensors(nemo: NemoFile) -> dict[str, np.ndarray]:
    """The model's tensors as float32 arrays under their GGUF names."""
    weights = dict(nemo.state_dict)
    _, _, mode_term = take_mode_tags(nemo.config, weights)
    _, film_weight, film_bias = take_speaker_film(nemo.config, weights)
    if embedder := take_speaker_embedder(weights):
        print(
            f"speaker network left out ({len(embedder)} speaker_embedder.* tensors): "
            "haas-gguf takes the voiceprint as input",
            file=sys.stderr,
        )
    fold_batch_norms(weights)
    tensors = {}
    for name, value in weights.items():
        if not KNOWN.fullmatch(name):
            raise ValueError(f"unknown parameter {name}: this converter does not support it")
        array = value.float().numpy()
        if array.ndim == 3 and array.shape[2] == 1:  # kernel-size-1 Conv1d -> matrix
            array = array[:, :, 0]
        tensors[name] = array
    for name, value in ((MODE_TERM, mode_term), (FILM_WEIGHT, film_weight), (FILM_BIAS, film_bias)):
        if value is not None:
            tensors[name] = value.numpy()
    return tensors


def storage_type(name: str, shape: tuple[int, ...], weight_type: Q) -> Q:
    """The GGUF type a tensor is stored in (see the module docstring)."""
    if weight_type == Q.F32 or len(shape) == 1 or ALWAYS_F32.fullmatch(name):
        return Q.F32
    if not ENCODER_MATRIX.fullmatch(name):
        return Q.F16
    row = shape[-1]
    if weight_type == Q.Q4_K and row % QK_K == 0:
        return Q.Q4_K
    if weight_type in (Q.Q4_K, Q.Q8_0) and row % 32 == 0:
        return Q.Q8_0
    return Q.F16


def encode_tensor(array: np.ndarray, qtype: Q) -> np.ndarray:
    if qtype == Q.Q4_K:
        return quantize_q4_k(array)
    return gguf.quants.quantize(array, qtype)


# ---------------------------------------------------------------------- metadata
def add_value(writer: gguf.GGUFWriter, key: str, value) -> None:
    """One config value, typed: bool, int32, float32, string, or a non-empty int32, float32
    or string array; anything else (empty or nested lists, mappings) as a JSON string.
    None is left out: an absent key means null."""
    T = gguf.GGUFValueType
    if value is None:
        return
    if isinstance(value, bool):
        writer.add_bool(key, value)
    elif isinstance(value, int):
        writer.add_int32(key, value)
    elif isinstance(value, float):
        writer.add_float32(key, value)
    elif isinstance(value, str):
        writer.add_string(key, value)
    elif isinstance(value, list) and value and all(type(v) is int for v in value):
        writer.add_key_value(key, value, T.ARRAY, T.INT32)
    elif isinstance(value, list) and value and all(type(v) in (int, float) for v in value):
        writer.add_key_value(key, [float(v) for v in value], T.ARRAY, T.FLOAT32)
    elif isinstance(value, list) and value and all(type(v) is str for v in value):
        writer.add_key_value(key, value, T.ARRAY, T.STRING)
    else:
        writer.add_string(key, json.dumps(value))


def add_section(writer: gguf.GGUFWriter, prefix: str, section: DictConfig) -> None:
    """Every key of a config section, as ``<prefix>.<key>``."""
    for key, value in OmegaConf.to_container(section, resolve=True).items():
        if key != "_target_":
            add_value(writer, f"{prefix}.{key}", value)


def add_preprocessor(writer: gguf.GGUFWriter, cfg: DictConfig) -> None:
    """The settings NeMo's featurizer actually uses (config values plus its defaults)."""
    from nemo.collections.asr.modules import AudioToMelSpectrogramPreprocessor

    args = {k: v for k, v in OmegaConf.to_container(cfg.preprocessor).items() if k != "_target_"}
    f = AudioToMelSpectrogramPreprocessor(**args).featurizer
    if f.exact_pad or f.frame_splicing != 1 or f.normalize != "per_feature" or not f.log:
        raise ValueError("the runtime supports centred STFT, per-feature normalisation, log mels")
    if f.log_zero_guard_type not in ("add", "clamp"):
        raise ValueError(f"log_zero_guard_type {f.log_zero_guard_type} is not supported")
    p = f"{ARCH}.preprocessor"
    writer.add_uint32(f"{p}.n_fft", int(f.n_fft))
    writer.add_uint32(f"{p}.win_length", int(f.win_length))
    writer.add_uint32(f"{p}.hop_length", int(f.hop_length))
    writer.add_uint32(f"{p}.n_mels", int(f.nfilt))
    writer.add_string(f"{p}.window", str(cfg.preprocessor.get("window", "hann")))
    writer.add_bool(f"{p}.center", True)
    writer.add_string(f"{p}.pad_mode", "constant")
    writer.add_float32(f"{p}.preemph", float(f.preemph or 0.0))
    writer.add_float32(f"{p}.mag_power", float(f.mag_power))
    writer.add_bool(f"{p}.log", True)
    writer.add_string(f"{p}.log_zero_guard_type", f.log_zero_guard_type)
    writer.add_float32(f"{p}.log_zero_guard_value", float(f.log_zero_guard_value_fn(torch.ones(1))))
    writer.add_string(f"{p}.normalize", "per_feature")
    writer.add_float32(f"{p}.normalize_eps", NORMALIZE_EPS)
    writer.add_float32(f"{p}.dither", 0.0)  # no dither at inference
    writer.add_uint32(f"{p}.pad_to", int(f.pad_to))


def add_tokenizer(writer: gguf.GGUFWriter, nemo: NemoFile) -> None:
    from nemo.collections.asr.parts.utils.tokenizer_utils import extract_punctuation_from_vocab

    sp = spm.SentencePieceProcessor(model_proto=nemo.tokenizer_model)
    n = sp.get_piece_size()
    pieces = [sp.id_to_piece(i) for i in range(n)]

    def token_type(i: int) -> int:
        if sp.is_unknown(i):
            return gguf.TokenType.UNKNOWN
        if sp.is_control(i):
            return gguf.TokenType.CONTROL
        if sp.is_byte(i):
            return gguf.TokenType.BYTE
        if sp.is_unused(i):
            return gguf.TokenType.UNUSED
        return gguf.TokenType.NORMAL

    writer.add_tokenizer_model("llama")  # GGUF's name for a SentencePiece vocabulary
    writer.add_token_list(pieces)
    writer.add_token_scores([sp.get_score(i) for i in range(n)])
    writer.add_token_types([token_type(i) for i in range(n)])
    writer.add_unk_token_id(sp.unk_id())
    # NeMo's BPE decoding removes a whitespace before any of these characters.
    punctuation = "".join(sorted(extract_punctuation_from_vocab(pieces)))
    writer.add_string(f"{ARCH}.tokenizer.no_space_before", punctuation)
    # What the runtime needs to encode custom vocabulary words; a tokenizer it cannot
    # encode with is converted without it, and the runtime then refuses --word.
    try:
        encoder = tokenizer_json(nemo.tokenizer_model)
    except ValueError as error:
        print(f"custom vocabulary is not available for this model: {error}")
        return
    writer.add_string(f"{ARCH}.tokenizer.model_type", encoder["model_type"])
    for key in ("add_dummy_prefix", "remove_extra_whitespaces", "escape_whitespaces"):
        writer.add_bool(f"{ARCH}.tokenizer.{key}", bool(encoder[key]))
    writer.add_string(f"{ARCH}.tokenizer.precompiled_charsmap", encoder["precompiled_charsmap"])


def check_supported(cfg: DictConfig) -> None:
    """Refuse settings the runtime does not implement (it would run them wrongly)."""
    if cfg.encoder.get("reduction"):
        raise ValueError(f"encoder.reduction {cfg.encoder.reduction!r} is not supported")
    if cfg.decoder.get("normalization_mode"):
        raise ValueError(
            f"decoder.normalization_mode {cfg.decoder.normalization_mode!r} is not supported"
        )


def add_metadata(writer: gguf.GGUFWriter, nemo: NemoFile, name: str, weight_type: str) -> None:
    cfg = nemo.config
    vocab_size = int(cfg.decoder.vocab_size)
    writer.add_name(name)
    writer.add_string(f"{ARCH}.weight_type", weight_type)
    writer.add_uint32(f"{ARCH}.sample_rate", int(cfg.preprocessor.get("sample_rate", 16000)))
    writer.add_uint32(f"{ARCH}.vocab_size", vocab_size)
    writer.add_uint32(f"{ARCH}.blank_id", vocab_size)
    add_preprocessor(writer, cfg)

    add_section(writer, f"{ARCH}.encoder", cfg.encoder)
    writer.add_float32(f"{ARCH}.encoder.layer_norm_eps", LAYER_NORM_EPS)
    writer.add_float32(f"{ARCH}.encoder.pos_emb_base", POS_EMB_BASE)
    writer.add_bool(f"{ARCH}.encoder.batch_norm_folded", True)

    add_section(writer, f"{ARCH}.prednet", cfg.decoder.prednet)
    writer.add_bool(f"{ARCH}.prednet.blank_as_pad", bool(cfg.decoder.get("blank_as_pad", True)))
    writer.add_float32(f"{ARCH}.prednet.norm_eps", PREDNET_NORM_EPS)
    writer.add_float32(f"{ARCH}.prednet.qk_l2norm_eps", QK_L2NORM_EPS)

    add_section(writer, f"{ARCH}.joint", cfg.joint.jointnet)
    writer.add_uint32(f"{ARCH}.joint.num_extra_outputs", int(cfg.joint.num_extra_outputs))

    durations = [int(d) for d in cfg.decoding.durations]
    if len(durations) != int(cfg.joint.num_extra_outputs):
        raise ValueError("decoding.durations and joint.num_extra_outputs disagree")
    add_value(writer, f"{ARCH}.decoding.durations", durations)
    writer.add_int32(f"{ARCH}.decoding.max_symbols", config_max_symbols(cfg) or 0)  # 0: no limit

    if cfg.get("mode_tags") is not None:
        writer.add_string(f"{ARCH}.modes.default", str(cfg.mode_tags.default))
        writer.add_array(f"{ARCH}.modes.tags", [str(t) for t in cfg.mode_tags.tags])
    if cfg.get("unified") is not None:
        add_section(writer, f"{ARCH}.unified", cfg.unified)
    if cfg.get("speaker_condition") is not None:
        add_section(writer, f"{ARCH}.speaker", cfg.speaker_condition)
        if cfg.speaker_condition.get("kind") is None:
            writer.add_string(f"{ARCH}.speaker.kind", "film")
    add_tokenizer(writer, nemo)


# ---------------------------------------------------------------------- main
def convert(nemo_path: Path, out: Path, weight_type: str, name: str | None = None) -> dict:
    """Write the GGUF file; returns {tensor name: storage type name}."""
    nemo = read_nemo(nemo_path)
    check_supported(nemo.config)
    tensors = collect_tensors(nemo)
    writer = gguf.GGUFWriter(str(out), arch=ARCH)
    add_metadata(writer, nemo, name or out.stem, weight_type)
    types = {}
    for tname, array in tensors.items():
        qtype = storage_type(tname, array.shape, WEIGHT_TYPES[weight_type])
        writer.add_tensor(tname, encode_tensor(array, qtype), raw_dtype=qtype)
        types[tname] = qtype.name
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return types


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nemo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--type", choices=sorted(WEIGHT_TYPES), default="f16")
    parser.add_argument("--name", help="general.name (default: the output file name)")
    args = parser.parse_args()
    types = convert(args.nemo, args.out, args.type, args.name)
    counts = {t: sum(v == t for v in types.values()) for t in sorted(set(types.values()))}
    size = args.out.stat().st_size / 2**20
    print(f"{args.out}: {len(types)} tensors {counts}, {size:.0f} MiB")


if __name__ == "__main__":
    main()
