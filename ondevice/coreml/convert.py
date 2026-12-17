"""Convert a Haas ``.nemo`` file into Core ML models for macOS and iOS.

    uv run --group ondevice python -m ondevice.coreml.convert \\
        --nemo Haas-ja-v1.5.nemo --name Haas-ja-v1.5 --out outputs/coreml \\
        --precision fp16 int8

writes one self-contained model directory per precision, ``<out>/<name>-<precision>/``
(``--name`` is required: it is the model's name in config.json and the directories').
A directory that exists and is not empty is refused
unless ``--overwrite``, which clears it first:

    encoder.mlpackage     one function per input window, ``window_<mel frames>``, and
                          for models with streaming ``stream`` and ``stream_fast``
                          (``encoder.py``)
    decoder.bin           the prediction network and joint as float32 weights, which
                          the runtimes compute themselves (``ondevice.common.decoder``)
    speaker.mlpackage     models with a speaker network: audio -> voiceprint (float32;
                          ``speaker.py``)
    config.json           everything a runtime needs besides the models
    vocab.json            the SentencePiece pieces, in id order
    tokenizer.json        the SentencePiece model for encoding text (custom vocabulary;
                          ``ondevice.common.tokenizer``)
    mel_window.f32, mel_filterbank.f32   the frontend's window and filterbank

``--compile`` (macOS) also writes the compiled models (``<model>.mlmodelc``) for apps
that ship them instead of compiling the packages on the device.

Precisions (of the encoder; the decoder is always float32):

    fp32   float32 weights and compute (GPU and CPU; the Neural Engine computes in fp16)
    fp16   float16 weights and compute
    int8   int8 weights, linear symmetric per output channel; float16 compute
    int4   int4 weights, linear symmetric per block of 32 input channels; float16 compute
    pal4   4-bit palettised weights (k-means, a 16-entry table per 16 output channels)

The float16 encoders keep their length arithmetic in float32 (``precision.py``).

The encoder runs on fixed windows (``--windows``, seconds): a clip is padded to the
smallest window that holds it, and its padding is masked, so the window does not change
the result. Fixed shapes compile for the Neural Engine and run at full speed on the GPU.
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ondevice.common.export import speaker_network, streaming_config, write_assets
from ondevice.common.runtime import CHUNK_MARGIN_SECONDS
from ondevice.coreml.coreml_compat import deployment_target
from ondevice.coreml.coreml_compat import load as load_coremltools
from ondevice.coreml.encoder import EncoderExport, StreamingEncoderExport
from ondevice.coreml.precision import KeepLengthsInFloat32
from ondevice.coreml.speaker import convert_speaker

PRECISIONS = ("fp32", "fp16", "int8", "int4", "pal4")
DEFAULT_WINDOWS = (5.0, 10.0, 20.0, 30.0)
# The encoder functions for streaming, next to the offline windows' (window_function).
STREAM_FUNCTION = "stream"
FAST_STREAM_FUNCTION = "stream_fast"
# The fast streaming function's window holds the left context plus a chunk of at least
# FAST_STREAM_MIN_CHUNK and a right context of up to FAST_STREAM_MAX_RIGHT encoder
# frames (or the model's defaults, if larger): the low-latency settings. Longer steps
# run on the full streaming window.
FAST_STREAM_MIN_CHUNK = 2
FAST_STREAM_MAX_RIGHT = 12


@dataclass(frozen=True)
class FrameGrid:
    """How seconds map to the encoder's mel frames, from the model's config."""

    sample_rate: int
    hop: int  # samples per mel frame
    multiple: int  # windows are whole multiples: NeMo's feature padding and the subsampling

    @classmethod
    def of(cls, ref) -> FrameGrid:
        pad_to = int(ref.config.preprocessor.get("pad_to", 16))
        subsampling = int(ref.config.encoder.subsampling_factor)
        return cls(
            sample_rate=int(ref.config.preprocessor.sample_rate),
            hop=int(ref.preprocessor.featurizer.hop_length),
            multiple=math.lcm(max(pad_to, 1), subsampling),
        )

    def frames(self, seconds: float) -> int:
        """The window of mel frames that holds `seconds` of audio."""
        frames = math.ceil(round(seconds * self.sample_rate) / self.hop)
        return math.ceil(frames / self.multiple) * self.multiple

    def seconds(self, frames: int) -> float:
        return frames * self.hop / self.sample_rate


def window_frames(window_seconds: list[float], grid: FrameGrid) -> list[int]:
    """The windows in mel frames, after checking that the longest leaves a positive
    chunk for long audio (the runtimes cut it into chunks CHUNK_MARGIN_SECONDS shorter)."""
    if not window_seconds or min(window_seconds) <= 0:
        raise ValueError(f"windows must be positive seconds, got {window_seconds}")
    windows = sorted({grid.frames(s) for s in window_seconds})
    longest = grid.seconds(windows[-1])
    if longest <= CHUNK_MARGIN_SECONDS:
        raise ValueError(
            f"the longest window, {longest:.2f} s, must be longer than {CHUNK_MARGIN_SECONDS} s:"
            " long audio is cut into chunks that much shorter than it"
        )
    return windows


def window_function(frames: int) -> str:
    return f"window_{frames}"


# ---------------------------------------------------------------------------- encoder
def streaming_windows(ref, grid: FrameGrid) -> dict | None:
    """The ``streaming`` section of config.json (None for a model without streaming):
    the model's settings and the mel frames of the two streaming functions' windows.

    ``stream`` holds the longest step (the left context, the largest chunk, the largest
    right context). ``stream_fast`` has no convolution mask, so it serves the steps whose
    right context covers the convolution's right padding; its window is sized for the
    low-latency settings (see FAST_STREAM_MIN_CHUNK and FAST_STREAM_MAX_RIGHT)."""
    base = streaming_config(ref)
    if base is None:
        return None
    subsampling = int(ref.config.encoder.subsampling_factor)

    def mel_frames(encoder_frames: int) -> int:
        return math.ceil(encoder_frames * subsampling / grid.multiple) * grid.multiple

    left, chunk, right = base["left"], base["chunk"], base["right"]
    longest = left + max(base["chunks"]) + max(base["rights"])
    fast = min(
        longest, left + max(chunk, FAST_STREAM_MIN_CHUNK) + max(right, FAST_STREAM_MAX_RIGHT)
    )
    return {"window": mel_frames(longest), "fast_window": mel_frames(fast), **base}


class _FastStreamTrace(torch.nn.Module):
    """The fast streaming encoder of a model with a speaker condition, for tracing. Traced
    as a submodule call it converts to a function with fewer constant operations than
    traced directly, and the same outputs. The other functions are traced directly."""

    def __init__(self, inner: StreamingEncoderExport):
        super().__init__()
        self.inner = inner

    def forward(self, mel, length, attn_blocked, speaker_embedding, speaker_weight):
        return self.inner(mel, length, attn_blocked, speaker_embedding, speaker_weight)


def convert_encoder(export: EncoderExport, frames: int, precision: str):
    """One encoder function as a Core ML model (fp32 or fp16; see compress): a window of
    `frames` mel frames of the offline encoder, or of a streaming encoder."""
    ct = load_coremltools()
    n_mels = export.encoder._feat_in
    example = [torch.zeros(1, n_mels, frames), torch.tensor([frames], dtype=torch.int32)]
    inputs = [
        ct.TensorType(name="mel", shape=(1, n_mels, frames), dtype=np.float32),
        ct.TensorType(name="length", shape=(1,), dtype=np.int32),
    ]

    def add(name: str, *shape: int) -> None:
        example.append(torch.zeros(*shape))
        inputs.append(ct.TensorType(name=name, shape=shape, dtype=np.float32))

    outputs = ["encoded", "encoded_projected", "encoded_length"]
    streaming = isinstance(export, StreamingEncoderExport)
    if streaming:
        t_enc = frames // export.subsampling
        add("attn_blocked", 1, t_enc, t_enc)
        if export.include_conv_mask:
            add("conv_right_mask", 1, max(export.right_pad, 1), t_enc)
        else:
            outputs.remove("encoded")
    if export.has_speaker:
        add("speaker_embedding", 1, export.film_weight.shape[1])
        add("speaker_weight", 1)
    module = export
    if streaming and not export.include_conv_mask and export.has_speaker:
        module = _FastStreamTrace(export).eval()
    with torch.no_grad():
        traced = torch.jit.trace(module, tuple(example), check_trace=False)
    return ct.convert(
        traced,
        inputs=inputs,
        outputs=[ct.TensorType(name=n) for n in outputs],
        minimum_deployment_target=deployment_target(ct),
        compute_precision=(
            ct.precision.FLOAT32
            if precision == "fp32"
            else ct.transform.FP16ComputePrecision(op_selector=KeepLengthsInFloat32())
        ),
    )


def compress(model, precision: str):
    """Weight compression of a float16 model; fp16 and fp32 pass through."""
    if precision in ("fp32", "fp16"):
        return model
    from coremltools.optimize import coreml as cto

    if precision == "int8":
        op = cto.OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int8", granularity="per_channel"
        )
        return cto.linear_quantize_weights(model, cto.OptimizationConfig(global_config=op))
    if precision == "int4":
        op = cto.OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int4", granularity="per_block", block_size=32
        )
        return cto.linear_quantize_weights(model, cto.OptimizationConfig(global_config=op))
    if precision == "pal4":
        op = cto.OpPalettizerConfig(
            mode="kmeans", nbits=4, granularity="per_grouped_channel", group_size=16
        )
        return cto.palettize_weights(model, cto.OptimizationConfig(global_config=op))
    raise ValueError(f"unknown precision {precision!r}; choose from {PRECISIONS}")


def save_functions(models: dict[str, Path], destination: Path, default: str) -> None:
    """Merge single-function packages into one multifunction package (weights shared)."""
    ct = load_coremltools()
    desc = ct.utils.MultiFunctionDescriptor()
    for name, path in models.items():
        desc.add_function(str(path), src_function_name="main", target_function_name=name)
    desc.default_function_name = default
    if destination.exists():
        shutil.rmtree(destination)
    ct.utils.save_multifunction(desc, str(destination))


def _save_precisions(
    export: EncoderExport, frames: int, function: str, precisions: list[str], scratch: Path
) -> dict[str, Path]:
    """Convert one encoder function and save it in every precision (in `scratch`); the
    weight-compressed precisions start from the float16 model."""
    base, paths = {}, {}
    for precision in precisions:
        kind = "fp32" if precision == "fp32" else "fp16"
        if kind not in base:
            print(f"converting {function}, {frames} mel frames ({kind})", flush=True)
            base[kind] = convert_encoder(export, frames, kind)
        paths[precision] = scratch / f"encoder_{precision}_{function}.mlpackage"
        compress(base[kind], precision).save(str(paths[precision]))
    return paths


# ---------------------------------------------------------------------------- main
def compile_package(package: Path) -> None:
    """Write ``<name>.mlmodelc`` next to ``<name>.mlpackage`` (with Core ML on macOS), for
    apps that ship compiled models instead of compiling on the device."""
    ct = load_coremltools()
    compiled = package.with_suffix(".mlmodelc")
    if compiled.exists():
        shutil.rmtree(compiled)
    ct.models.utils.compile_model(str(package), str(compiled))


def convert(
    ref,
    name: str,
    out: Path,
    precisions: list[str],
    window_seconds: list[float],
    compile_models: bool = False,
    overwrite: bool = False,
) -> list[Path]:
    """Write a model directory per precision for a reference model (``ondevice.reference``);
    returns the directories. A directory that exists and is not empty is refused unless
    `overwrite`, which clears it (once the models are converted), so that no file of an
    earlier conversion (a compiled model the runtimes would prefer, a speaker network the
    new model lacks) is left next to the new ones."""
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError(f"the model name is a plain name, not a path: {name!r}")
    if compile_models and sys.platform != "darwin":
        raise ValueError("compiled models (--compile) are written by Core ML, on macOS only")
    grid = FrameGrid.of(ref)
    windows = window_frames(window_seconds, grid)
    streaming = streaming_windows(ref, grid)
    targets = {p: out / f"{name}-{p}" for p in precisions}
    odd = [t for t in targets.values() if t.is_symlink() or (t.exists() and not t.is_dir())]
    if odd:
        raise FileExistsError(f"not a directory: {', '.join(str(t) for t in odd)}")
    taken = [t for t in targets.values() if t.exists() and any(t.iterdir())]
    if taken and not overwrite:
        listed = ", ".join(str(t) for t in taken)
        raise FileExistsError(f"not empty: {listed}; choose another --out or pass --overwrite")
    speaker = speaker_network(ref)
    exports: dict[str, tuple[EncoderExport, int]] = {}  # function name: its module, frames
    offline = EncoderExport(ref).eval()
    for frames in windows:
        exports[window_function(frames)] = (offline, frames)
    if streaming is not None:
        stream = StreamingEncoderExport(ref, include_conv_mask=True).eval()
        stream_fast = StreamingEncoderExport(ref, include_conv_mask=False).eval()
        exports[STREAM_FUNCTION] = (stream, streaming["window"])
        exports[FAST_STREAM_FUNCTION] = (stream_fast, streaming["fast_window"])
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        scratch = Path(tmp)
        shared = []  # float32 models, the same in every directory
        enrollment_seconds = None
        if speaker is not None:
            print("converting the speaker network", flush=True)
            embedder, enrollment_seconds = speaker
            sample_rate = int(ref.config.preprocessor.sample_rate)
            shared.append(scratch / "speaker.mlpackage")
            convert_speaker(embedder, enrollment_seconds, sample_rate, shared[-1])
        parts: dict[str, dict[str, Path]] = {p: {} for p in precisions}
        for function, (export, frames) in exports.items():
            saved = _save_precisions(export, frames, function, precisions, scratch)
            for precision, path in saved.items():
                parts[precision][function] = path
        for precision, target in targets.items():
            if target.exists():
                shutil.rmtree(target)
            target.mkdir(parents=True)
            encoder_path = target / "encoder.mlpackage"
            save_functions(parts[precision], encoder_path, window_function(windows[-1]))
            for package in shared:
                shutil.copytree(package, target / package.name)
            write_assets(ref, target, name, precision, enrollment_seconds, streaming, windows)
            if compile_models:
                for package in [encoder_path, *shared]:
                    compile_package(target / package.name)
            print(f"wrote {target}", flush=True)
    return list(targets.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nemo", type=Path, required=True, help="the model's .nemo file")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument(
        "--name", required=True, help="model name, for config.json and the directories"
    )
    parser.add_argument(
        "--precision", nargs="+", choices=PRECISIONS, default=["fp16"], help="encoder precisions"
    )
    parser.add_argument(
        "--windows",
        type=float,
        nargs="+",
        default=list(DEFAULT_WINDOWS),
        help="encoder input windows in seconds; the longest is the longest chunk",
    )
    parser.add_argument(
        "--compile", action="store_true", help="also write compiled .mlmodelc models"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="replace existing model directories"
    )
    args = parser.parse_args()
    if args.compile and sys.platform != "darwin":
        parser.error("--compile needs macOS: Core ML compiles the models")

    from ondevice.reference import load

    ref = load(args.nemo)
    args.out.mkdir(parents=True, exist_ok=True)
    convert(ref, args.name, args.out, args.precision, args.windows, args.compile, args.overwrite)


if __name__ == "__main__":
    main()
