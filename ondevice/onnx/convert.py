"""Convert a Haas ``.nemo`` file into an ONNX Runtime model directory.

    uv run --group ondevice python -m ondevice.onnx.convert \\
        --nemo Haas-ja-v1.5.nemo --name Haas-ja-v1.5 --out outputs/onnx \\
        --precision int8 fp16

writes one self-contained model directory per precision, ``<out>/<name>-<precision>/``:

    encoder.onnx              offline encoder + FiLM + joint.enc (batch 1, dynamic time)
    encoder_stream.onnx       unified streaming encoder with attention + conv DCC masks
    encoder_stream_fast.onnx  unified streaming encoder without DCC (for right >= conv_right_pad)
    encoder_weights.bin       deduplicated external weights shared by all encoder graphs
    decoder.bin               float32 folded-KDA + joint weights for fast native decoding
    decoder_step.onnx         float32 ONNX prediction network + joint (for pure-ORT runtimes)
    decoder_joint.onnx        float32 ONNX joint network (for pure-ORT runtimes)
    speaker.onnx              ReDimNet2 voiceprint network (models with speaker conditioning)
    config.json               runtime configuration (mel, modes, streaming, durations, ...)
    vocab.json                SentencePiece pieces in id order
    tokenizer.json            SentencePiece BPE model for custom vocabularies
    mel_window.f32, mel_filterbank.f32   frontend window and mel filterbank

Precisions (of the encoder; decoder and speaker network are always float32):

    fp32   float32 weights and compute (~2.3 GB shared weights)
    fp16   float16 weight storage (cast to float32 at compute; ~1.18 GB on disk)
    int8   per-channel symmetric INT8 dynamic quantization of MatMul/Gemm (~625 MB shared weights)
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

import onnx
from ondevice.common.export import (
    JointExport,
    StateLayout,
    StepExport,
    speaker_network,
    streaming_config,
    write_assets,
)
from ondevice.onnx.export import FastOnnxEncoderExport
from onnx import TensorProto, numpy_helper

PRECISIONS = ("fp32", "fp16", "int8")
ONNX_OPSET = 17
_EXTERNAL_ALIGN = 64
# Initializers at least this many bytes are deduplicated into `encoder_weights.bin`.
_EXTERNAL_THRESHOLD = 1024


def _export_encoder_fp32(ref, scratch: Path) -> dict[str, Path]:
    """Export optimized mask-free offline (and streaming) encoders as FP32 ONNX."""
    n_mels = int(ref.config.encoder.feat_in)
    subsampling = int(ref.config.encoder.subsampling_factor)
    trace_mel = 320
    trace_enc = trace_mel // subsampling
    exported: dict[str, Path] = {}

    def export_one(subdir: str, fname: str, streaming: bool, include_conv_mask: bool) -> None:
        exp = FastOnnxEncoderExport(
            ref, streaming=streaming, include_conv_mask=include_conv_mask
        ).eval()
        args: list[torch.Tensor] = [torch.zeros(1, n_mels, trace_mel)]
        input_names = ["mel"]
        # Batch is fixed to 1 (unpadded mask-free export); time axis is fully dynamic.
        dyn: dict[str, dict[int, str]] = {
            "mel": {2: "mel_frames"},
            "encoded_projected": {1: "enc_frames"},
        }
        if streaming:
            args.append(torch.zeros(1, 1, trace_enc, trace_enc))
            input_names.append("attn_mask")
            dyn["attn_mask"] = {2: "enc_frames", 3: "enc_frames"}
            if include_conv_mask:
                right_pad = max(exp.right_pad, 1)
                args.append(torch.zeros(1, right_pad, trace_enc))
                input_names.append("conv_right_mask")
                dyn["conv_right_mask"] = {2: "enc_frames"}
        if exp.has_speaker:
            dim = exp.film_weight.shape[1]
            args += [torch.zeros(1, dim), torch.zeros(1)]
            input_names += ["speaker_embedding", "speaker_weight"]

        out_dir = scratch / subdir
        out_dir.mkdir()
        out_path = out_dir / fname
        with torch.no_grad():
            torch.onnx.export(
                exp,
                tuple(args),
                str(out_path),
                dynamo=False,
                opset_version=ONNX_OPSET,
                input_names=input_names,
                output_names=["encoded_projected", "encoded_length"],
                dynamic_axes=dyn,
            )
        exported[fname] = out_path

    export_one("offline", "encoder.onnx", streaming=False, include_conv_mask=False)
    if ref.config.get("unified") is not None:
        export_one("stream", "encoder_stream.onnx", streaming=True, include_conv_mask=True)
        export_one(
            "stream_fast", "encoder_stream_fast.onnx", streaming=True, include_conv_mask=False
        )
    return exported


def _convert_model_fp16(model: onnx.ModelProto) -> onnx.ModelProto:
    """Convert large FP32 weight initializers (> 1 KB, 2D+ matrices) to FP16 on disk with
    a ``Cast(to=FLOAT)`` before each consumer. Reduces disk size by ~2x while keeping
    numerically exact FP32 compute across all Execution Providers (note: ORT constant-folds
    these casts back to FP32 in RAM at session load)."""
    m = copy.deepcopy(model)
    graph = m.graph
    cast_names: dict[str, str] = {}
    cast_nodes: list[onnx.NodeProto] = []
    for init in graph.initializer:
        if init.data_type != TensorProto.FLOAT:
            continue
        if len(init.dims) < 2:
            continue
        arr = numpy_helper.to_array(init)
        if arr.nbytes < _EXTERNAL_THRESHOLD:
            continue
        arr16 = arr.astype(np.float16)
        new_init = numpy_helper.from_array(arr16, name=init.name + "__f16")
        cast_out = init.name
        cast_names[init.name] = new_init.name
        init.CopyFrom(new_init)
        cast_nodes.append(
            onnx.helper.make_node(
                "Cast",
                inputs=[new_init.name],
                outputs=[cast_out],
                to=TensorProto.FLOAT,
                name=f"cast_f16_{len(cast_nodes)}",
            )
        )
    if cast_nodes:
        existing = list(graph.node)
        del graph.node[:]
        graph.node.extend(cast_nodes)
        graph.node.extend(existing)
    return m


def _quantize_model_int8(src_path: Path, dst_path: Path) -> onnx.ModelProto:
    """Per-channel symmetric QInt8 dynamic quantization of all MatMul/Gemm weights."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(src_path),
        model_output=str(dst_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        per_channel=True,
        weight_type=QuantType.QInt8,
        use_external_data_format=True,
    )
    return onnx.load(str(dst_path), load_external_data=True)


def _externalize_tensor(
    tensor: TensorProto,
    wf,
    weights_name: str,
    seen: dict[tuple[tuple[int, ...], int, bytes], tuple[int, int]],
    offset: int,
) -> int:
    arr = numpy_helper.to_array(tensor)
    raw = np.ascontiguousarray(arr).tobytes()
    if len(raw) < _EXTERNAL_THRESHOLD:
        return offset
    key = (tuple(tensor.dims), int(tensor.data_type), hashlib.sha256(raw).digest())
    loc = seen.get(key)
    if loc is None:
        pad = (-offset) % _EXTERNAL_ALIGN
        if pad:
            wf.write(b"\x00" * pad)
            offset += pad
        wf.write(raw)
        loc = (offset, len(raw))
        seen[key] = loc
        offset += len(raw)
    tensor.ClearField("raw_data")
    tensor.ClearField("float_data")
    tensor.ClearField("int32_data")
    tensor.ClearField("int64_data")
    tensor.ClearField("double_data")
    tensor.ClearField("uint64_data")
    tensor.ClearField("external_data")
    tensor.data_location = TensorProto.EXTERNAL
    for k, v in (
        ("location", weights_name),
        ("offset", str(loc[0])),
        ("length", str(loc[1])),
    ):
        entry = tensor.external_data.add()
        entry.key = k
        entry.value = v
    return offset


def _save_dedup_external(
    models: dict[str, onnx.ModelProto], target: Path, weights_name: str
) -> None:
    """Write every initializer and large Constant tensor (>= ``_EXTERNAL_THRESHOLD``) once
    into ``weights_name`` (64-byte aligned) and save each ``.onnx`` graph referencing it."""
    weights_path = target / weights_name
    seen: dict[tuple[tuple[int, ...], int, bytes], tuple[int, int]] = {}
    offset = 0

    with weights_path.open("wb") as wf:
        for name, model in models.items():
            for init in model.graph.initializer:
                offset = _externalize_tensor(init, wf, weights_name, seen, offset)
            for node in model.graph.node:
                if node.op_type == "Constant":
                    for attr in node.attribute:
                        if attr.type == onnx.AttributeProto.TENSOR and attr.HasField("t"):
                            offset = _externalize_tensor(attr.t, wf, weights_name, seen, offset)
            onnx.save_model(model, str(target / name), save_as_external_data=False)


def _export_decoder_onnx(ref, target: Path) -> None:
    layout = StateLayout.of(ref.prednet)
    hidden = ref.joint_out.in_features
    one_int = torch.zeros(1, dtype=torch.int32)
    with torch.no_grad():
        torch.onnx.export(
            StepExport(ref).eval(),
            (one_int, torch.zeros(1, layout.size), one_int, torch.zeros(1, hidden)),
            str(target / "decoder_step.onnx"),
            dynamo=False,
            opset_version=ONNX_OPSET,
            input_names=["label", "decoder_state", "mode", "encoded_projected"],
            output_names=[
                "decoder_projected",
                "next_decoder_state",
                "token",
                "duration",
                "label_logits",
            ],
        )
        torch.onnx.export(
            JointExport(ref).eval(),
            (torch.zeros(1, hidden), torch.zeros(1, hidden)),
            str(target / "decoder_joint.onnx"),
            dynamo=False,
            opset_version=ONNX_OPSET,
            input_names=["encoded_projected", "decoder_projected"],
            output_names=["token", "duration", "label_logits"],
        )


def _export_speaker_onnx(embedder: nn.Module, sample_rate: int, path: Path) -> None:
    wav = torch.zeros(1, 2 * sample_rate, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            embedder.eval(),
            (wav,),
            str(path),
            dynamo=False,
            opset_version=ONNX_OPSET,
            input_names=["audio"],
            output_names=["voiceprint"],
            dynamic_axes={"audio": {0: "batch", 1: "samples"}, "voiceprint": {0: "batch"}},
        )


def convert(
    ref,
    name: str,
    out: Path,
    precisions: list[str],
    overwrite: bool = False,
) -> list[Path]:
    """Write one self-contained ONNX model directory per precision."""
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError(f"the model name is a plain name, not a path: {name!r}")
    targets = {p: out / f"{name}-{p}" for p in precisions}
    taken = [t for t in targets.values() if t.exists() and any(t.iterdir())]
    if taken and not overwrite:
        listed = ", ".join(str(t) for t in taken)
        raise FileExistsError(f"not empty: {listed}; choose another --out or pass --overwrite")

    out.mkdir(parents=True, exist_ok=True)
    speaker = speaker_network(ref)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        scratch = Path(tmp)
        print("exporting encoder graphs (fp32 base)", flush=True)
        fp32_paths = _export_encoder_fp32(ref, scratch)
        fp32_models = {k: onnx.load(str(p), load_external_data=True) for k, p in fp32_paths.items()}

        shared_dir = scratch / "shared"
        shared_dir.mkdir()
        print("exporting decoder graphs", flush=True)
        _export_decoder_onnx(ref, shared_dir)
        enrollment_seconds = None
        if speaker is not None:
            print("exporting speaker network (ReDimNet2)", flush=True)
            embedder, enrollment_seconds = speaker
            sample_rate = int(ref.config.preprocessor.sample_rate)
            _export_speaker_onnx(embedder, sample_rate, shared_dir / "speaker.onnx")

        for precision, target in targets.items():
            if target.exists():
                shutil.rmtree(target)
            target.mkdir(parents=True)
            if precision == "fp32":
                enc_models = {k: copy.deepcopy(v) for k, v in fp32_models.items()}
            elif precision == "fp16":
                print("converting encoder weights to fp16", flush=True)
                enc_models = {k: _convert_model_fp16(v) for k, v in fp32_models.items()}
            elif precision == "int8":
                print("quantizing encoder weights to int8 (dynamic per-channel)", flush=True)
                qdir = scratch / "q_int8"
                qdir.mkdir(exist_ok=True)
                enc_models = {}
                for k, p in fp32_paths.items():
                    sub = qdir / Path(k).stem
                    sub.mkdir(exist_ok=True)
                    enc_models[k] = _quantize_model_int8(p, sub / k)
            else:
                raise ValueError(f"unknown precision {precision!r}; choose from {PRECISIONS}")

            _save_dedup_external(enc_models, target, "encoder_weights.bin")
            for f in shared_dir.iterdir():
                shutil.copy2(f, target / f.name)
            write_assets(ref, target, name, precision, enrollment_seconds, streaming_config(ref))
            total_mb = sum(f.stat().st_size for f in target.iterdir() if f.is_file()) / 2**20
            print(f"wrote {target} ({total_mb:.0f} MiB)", flush=True)

    return list(targets.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nemo", type=Path, required=True, help="the model's .nemo file")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument(
        "--name", required=True, help="model name, for config.json and the directories"
    )
    parser.add_argument(
        "--precision",
        nargs="+",
        choices=PRECISIONS,
        default=["int8"],
        help="encoder precisions to export",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="replace existing model directories"
    )
    args = parser.parse_args()

    from ondevice.reference import load

    ref = load(args.nemo)
    convert(ref, args.name, args.out, args.precision, args.overwrite)


if __name__ == "__main__":
    main()
