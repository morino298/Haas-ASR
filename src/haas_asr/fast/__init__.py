"""Fast transcription with Haas models on an NVIDIA GPU (CUDA), a CPU, or an Apple Silicon
GPU (MPS).

``accelerate(model)`` returns a ``FastTranscriber``: the same model work as
``haas_asr.transcribe`` (preprocessor, encoder, greedy decoding), scheduled for
throughput and with the encoder's hot paths replaced. Some parts round differently from
NeMo's own (marked below), so a few transcripts can differ slightly from those of
``transcribe``. Load the model on the device it will run on (on CUDA in bfloat16; on a
CPU or MPS ``accelerate`` sets the dtype itself), then::

    fast = haas_asr.fast.accelerate(model)
    texts = fast(audios)                        # one call: float32 arrays at 16 kHz
    texts = fast(audios, vocabulary=words, mode="intended", speaker=voiceprint)
    for texts in fast.pipelined(batches): ...   # many calls, decoding overlapped

A call takes what ``haas_asr.transcribe`` takes: a custom vocabulary (boosted and
guarded as there), a mode, and speaker conditioning (``[dim]``, ``[B, dim]``, or a
sequence of length ``B`` mixing voiceprints and ``None``). ``pipelined`` takes plain
calls only (set a mode and a single broadcast voiceprint around the loop).

``accelerate`` changes the model in place: ``haas_asr.transcribe_longform`` uses the
returned ``FastTranscriber`` automatically while it stays alive (or pass ``fast``
directly), and buffered streaming (``haas_asr.transcribe_streaming``, ``StreamSession``)
uses the fused Triton preprocessor, subsampling, mask-free MXFP8/FP8/BF16 streaming
encoder stack, and fused KDA prediction network. On CUDA, decoding runs through
``FastTDTDecoder`` for plain greedy calls (including the unboosted pass of guarded
vocabulary calls) and falls back to the model's NeMo decoder for boosted decoding, beam
search, or stateful streaming. Each call notices weights loaded or moved since
``accelerate``; after writes through ``.data``, call ``refresh(model)``.

The parts on CUDA, and the module holding each; those marked "rounds differently" can
change a few transcripts (a CPU or MPS model gets the folded encoder stack of ``encoder``,
``cpu_subsampling`` and ``cpu_tdt`` instead):

* length-sorted sub-batches under a padded-seconds budget, one decode per call
  (``engine``): rounds differently;
* multi-threaded pinned staging, dedicated H2D copy stream, and decoding of one call on
  a second CUDA stream while the next call is staged and encoded (``engine``,
  ``staging``);
* NeMo host syncs removed, reusable pinned D2H buffers, and batched SentencePiece
  detokenization (``_nemo_patches``);
* fused Triton frontend with bucketed STFT plans (``preprocessor``, ``stft``): rounds
  differently;
* ``dw_striding`` subsampling as NHWC Tensor-Core Triton kernels, output rows bucketed
  (``subsampling``): rounds differently;
* relative-position attention as a fused Triton FlashAttention kernel offline (no
  ``(B, H, T, T)`` bias tensor) or SDPA (``attention``): rounds differently;
* convolution module with batch norm folded in as a sliding-window Triton kernel
  (``conv``): rounds differently;
* all conformer layers as one ``torch.compile(dynamic=True)`` graph with vectorized
  SiLU (``encoder``), with dynamic rowwise FP8 / Blackwell MXFP8 (``fp8``,
  ``mxfp8``, ``precision="fp8"`` / ``"mxfp8"``) and optional AOTInductor native C++
  packaging (``aoti``, ``encoder_backend="aoti"``): rounds differently;
* fused 1-step Triton KDA prediction network with slim conv state (``kda``): rounds
  differently;
* masked in-place CUDA-graph TDT greedy decoder for KDA transducers (``tdt``):
  rounds differently (falls back to NeMo for phrase boosting, beam search, or alignments).

The engine sorts a call's clips by length, so one call of many clips gains more than
several small ones. The first calls compile the encoder and are much slower: warm up
with typical audio before timing anything. After the warm-up,
``gc.collect(); gc.freeze()`` keeps Python's garbage collector off the large heap left
by the model and the compiled graphs, whose full collections otherwise stall the
pipeline now and then.

Parts that do not apply to a model (no Triton, another subsampling, not bfloat16) are
skipped with a message saying why; ``FastTranscriber.installed`` lists what is on.
Importing this package needs neither a GPU nor Triton; ``accelerate`` raises
``ValueError`` for a model that is not a transducer.
"""

from __future__ import annotations

import sys
import weakref
from pathlib import Path

import torch

from haas_asr.fast._util import cxx_compiler, prediction_rnn
from haas_asr.fast.engine import (
    FastTranscriber,
    default_budget_s,
    require_transducer,
    sample_rate,
)
from haas_asr.model import mps_supports_bf16

__all__ = ["FastTranscriber", "accelerate", "refresh", "transcriber_for"]

_CPU_BF16_HW: bool | None = None
_CPU_INDUCTOR_OK: bool | None = None


def _cpu_has_hw_bf16() -> bool:
    """Deterministic check for native x86 hardware BF16 (Intel AMX / AVX-512 BF16,
    AMD Zen 4/5). On ARM64/Apple Silicon, Accelerate float32 GEMMs are faster than
    PyTorch CPU bfloat16, so CPU auto picks float32 there."""
    global _CPU_BF16_HW
    if _CPU_BF16_HW is not None:
        return _CPU_BF16_HW
    hw = False
    if sys.platform == "linux":
        try:
            flags = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
            hw = "amx_bf16" in flags or "avx512_bf16" in flags
        except OSError:
            hw = False
    if hw:
        try:
            with torch.inference_mode():
                a = torch.zeros(16, 32, dtype=torch.bfloat16)
                w = torch.zeros(32, 32, dtype=torch.bfloat16)
                torch.nn.functional.linear(a, w)
        except Exception:  # noqa: BLE001
            hw = False
    _CPU_BF16_HW = hw
    return hw


def _can_cpu_inductor() -> bool:
    """Whether PyTorch Inductor CPU C++ compilation works on this Linux host (cached)."""
    global _CPU_INDUCTOR_OK
    if _CPU_INDUCTOR_OK is not None:
        return _CPU_INDUCTOR_OK
    if cxx_compiler() is None:
        _CPU_INDUCTOR_OK = False
        return False
    try:
        with torch.inference_mode():
            fn = torch.compile(lambda x: x + 1.0)
            _ = fn(torch.zeros(4))
        _CPU_INDUCTOR_OK = True
    except Exception:  # noqa: BLE001
        _CPU_INDUCTOR_OK = False
    return _CPU_INDUCTOR_OK


def _cpu_int8_engine() -> str | None:
    """Fast x86 dynamic INT8 quantization engine if available (skips slow ARM qnnpack)."""
    engines = set(getattr(torch.backends.quantized, "supported_engines", ()))
    for eng in ("x86", "fbgemm"):
        if eng in engines:
            return eng
    return None


_FAST_TRANSCRIBERS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def transcriber_for(model) -> FastTranscriber | None:
    """Return the live ``FastTranscriber`` installed on ``model`` by ``accelerate``, or None."""
    try:
        ref = _FAST_TRANSCRIBERS.get(model)
    except TypeError:
        return None
    fast = ref() if ref is not None else None
    return fast if (fast is not None and fast.m is model) else None


def refresh(model) -> None:
    """Remake every derived weight of ``model``'s installed parts now. Each call already
    does this when it sees a weight written in place, replaced, cast or moved; writes it
    cannot see (through ``.data``, or in place on inference tensors) need this call."""
    enc = model.encoder
    fast = getattr(enc, "_fast_stack", None)
    if fast is not None:
        fast.refresh()
    fused = getattr(getattr(enc, "pre_encode", None), "_fused", None)
    if fused is not None:
        fused.refresh()
    fused_fb = getattr(
        getattr(getattr(model, "preprocessor", None), "featurizer", None),
        "_fused_filterbank",
        None,
    )
    if fused_fb is not None:
        fused_fb.refresh()
    fused_kda = getattr(prediction_rnn(model), "_fused_kda", None)
    if fused_kda is not None:
        fused_kda.refresh()
    fast_tdt = getattr(model, "_fast_tdt", None)
    if fast_tdt is not None:
        fast_tdt.refresh()


# SDPBackend.FLASH_ATTENTION is not offered: it takes no additive attention mask, and the
# relative-position scores reach scaled_dot_product_attention as one.
BACKENDS = ("auto", "efficient", "cudnn", "math")
PRECISIONS = ("auto", "bf16", "fp8", "mxfp8", "fp32", "int8")
ENCODER_BACKENDS = ("auto", "compile", "aoti", "eager")


def _sdpa_backend(name: str):
    from torch.nn.attention import SDPBackend

    return {
        "auto": None,  # PyTorch's choice
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
        "cudnn": SDPBackend.CUDNN_ATTENTION,
        "math": SDPBackend.MATH,
    }[name]


def _flash_off(attention_backend: str) -> str | None:
    """Why ``attention_backend`` rules out the parts built on the Triton FlashAttention
    kernel (FP8, MXFP8, AOTInductor), or None when it does not."""
    if attention_backend in ("auto", "efficient"):
        return None
    return f"attention_backend={attention_backend!r} disables Triton FlashAttention"


def _new_transcriber(model, budget_s: float, decode_priority: int) -> FastTranscriber:
    """A ``FastTranscriber`` on ``model``, registered for ``transcriber_for``."""
    fast = FastTranscriber(model, budget_s=budget_s, decode_priority=decode_priority)
    _FAST_TRANSCRIBERS[model] = weakref.ref(fast)
    return fast


def _finish(fast: FastTranscriber, headline: str, installed: list[str], skipped: list[str]):
    """Record what was installed on ``fast`` and say on stderr what was skipped, and why."""
    fast.installed = [headline, *installed]
    for s in skipped:
        print(f"haas_asr.fast: skipped {s}", file=sys.stderr, flush=True)
    return fast


def _accelerate_non_cuda(
    model,
    dev: torch.device,
    *,
    budget_s: float,
    compile_encoder: bool,
    precision: str,
    encoder_backend: str,
    attention_backend: str,
    fused_subsampling: bool,
    fast_tdt_decoder: bool,
    decode_priority: int,
) -> FastTranscriber:
    """Install the CPU or Apple Silicon MPS fast path on ``model`` in place."""
    from haas_asr.fast import cpu_subsampling, cpu_tdt
    from haas_asr.fast import encoder as stack

    installed: list[str] = []
    skipped: list[str] = []
    encoder = model.encoder

    if dev.type == "mps":
        if precision == "int8":
            raise ValueError("precision='int8' is supported on CPU only")
        auto_prec = "bf16" if mps_supports_bf16() else "fp32"
    else:
        auto_prec = "bf16" if _cpu_has_hw_bf16() else "fp32"
    if precision in ("fp8", "mxfp8"):
        skipped.append(f"{precision} encoder (CUDA only); using {auto_prec}")
        use_prec = auto_prec
    elif precision == "auto":
        use_prec = auto_prec
    else:
        use_prec = precision

    # Validate encoder eligibility before mutating weights/dtype.
    why_stack = stack.check(encoder) if (compile_encoder and use_prec != "int8") else None

    if use_prec == "bf16":
        model.to(dtype=torch.bfloat16)
    elif use_prec == "fp32":
        model.to(dtype=torch.float32)
    elif use_prec == "int8":
        model.to(dtype=torch.float32)
        eng = _cpu_int8_engine()
        if eng is not None:
            torch.backends.quantized.engine = eng
        elif "qnnpack" in getattr(torch.backends.quantized, "supported_engines", ()):
            torch.backends.quantized.engine = "qnnpack"
        torch.ao.quantization.quantize_dynamic(
            model.encoder, {torch.nn.Linear}, dtype=torch.qint8, inplace=True
        )
        installed.append("dynamic INT8 quantized encoder linears (cpu)")

    if compile_encoder and use_prec != "int8":
        if why_stack:
            skipped.append(f"fast encoder stack ({why_stack})")
        else:
            if dev.type == "mps":
                if encoder_backend in ("compile", "aoti"):
                    skipped.append(
                        f"encoder_backend={encoder_backend!r} on MPS; using folded eager stack"
                    )
                use_compile = False
            elif encoder_backend == "eager":
                use_compile = False
            elif encoder_backend == "compile":
                use_compile = True
            else:
                if encoder_backend == "aoti":
                    skipped.append("AOTInductor encoder (CUDA only); using CPU auto backend")
                # Linux compiles the stack with Inductor (C++/OpenMP); macOS and Windows
                # run the folded eager stack at once instead of waiting on a long compile.
                use_compile = sys.platform == "linux" and _can_cpu_inductor()
                if sys.platform == "linux" and not use_compile:
                    skipped.append("Inductor CPU compile (unavailable); using folded eager stack")
            if attention_backend == "cudnn":
                skipped.append("attention_backend='cudnn' (CUDA only); using default SDPA")
            sdpa = (
                None
                if attention_backend in ("auto", "efficient", "cudnn")
                else _sdpa_backend(attention_backend)
            )
            n = stack.install(encoder, sdpa, precision=use_prec, use_compile=use_compile)
            kind = "one compiled graph" if use_compile else "folded eager stack"
            installed.append(f"{n} conformer layers as {kind} ({dev.type} {use_prec})")

    if fused_subsampling and dev.type == "cpu":
        pre = getattr(encoder, "pre_encode", None)
        why_sub = cpu_subsampling.check(pre) if pre is not None else "no pre_encode"
        if why_sub:
            skipped.append(f"fast CPU subsampling ({why_sub})")
        else:
            fused_sub = cpu_subsampling.install(pre)
            mode_s = "channels_last oneDNN" if fused_sub.use_mkldnn else "NHWC 9-tap"
            installed.append(f"fast CPU dw_striding subsampling ({mode_s})")

    fast = _new_transcriber(model, budget_s, decode_priority)
    if fast_tdt_decoder:
        why_tdt = cpu_tdt.check(model)
        if why_tdt:
            skipped.append(f"fast CPU TDT decoder ({why_tdt})")
        else:
            fast_tdt = cpu_tdt.FastCPUTDTDecoder(model)
            fast._fast_tdt = fast_tdt
            model._fast_tdt = fast_tdt
            installed.append("active-row float32 CPU TDT greedy decoder with folded KDA")

    headline = f"length-sorted sub-batches of at most {budget_s:g} padded s"
    return _finish(fast, headline, installed, skipped)


def accelerate(
    model,
    *,
    budget_s: float | None = None,
    batch_hint: int = 512,
    compile_encoder: bool = True,
    precision: str = "auto",
    encoder_backend: str = "auto",
    aoti_cache_dir: str | Path | None = None,
    attention_backend: str = "efficient",
    fused_subsampling: bool = True,
    fast_tdt_decoder: bool = True,
    out_bucket: int = 1024,
    stft_quantum: int = 8192,
    decode_priority: int = -1,
) -> FastTranscriber:
    """Install the fast inference parts on ``model`` (in place) and return its
    ``FastTranscriber``. Works on NVIDIA CUDA GPUs, CPUs (Linux, macOS, and other
    non-CUDA platforms), and Apple Silicon MPS.

    Defaults (``precision="auto"``, ``encoder_backend="auto"``) select the
    highest-throughput configuration for the model's device (a few transcripts can differ
    slightly from ``haas_asr.transcribe``'s, see the module docstring):
    - **CUDA SM100+ (Blackwell)**: dynamic MXFP8 + ``torch.compile`` + ``FastTDTDecoder``
    - **CUDA SM90 (Hopper)**: dynamic hybrid rowwise FP8 + AOTInductor ``.pt2`` + ``FastTDTDecoder``
    - **CUDA older**: BF16 + ``torch.compile`` + ``FastTDTDecoder``
    - **CPU**: native hardware BF16 (Intel AMX / AVX-512 BF16 / AMD Zen 4+) or FP32,
      compiled (Linux with a C++ compiler: ``$CXX``, ``g++`` or ``c++``) or folded eager
      (macOS) encoder stack, cache-sized
      ``budget_s=40``, and active-row float32 ``FastCPUTDTDecoder`` (``precision="int8"``
      is opt-in for older x86 CPUs)
    - **MPS (Apple Silicon GPU)**: folded eager BF16 encoder + ``FastCPUTDTDecoder``

    Args:
        model: a loaded transducer on the device it will run on. On CUDA load it in
            bfloat16 (the kernels are bfloat16; float32 parts are skipped with a message);
            on a CPU or MPS ``accelerate`` casts it to the precision it picks.
        budget_s: padded seconds of audio per encoder sub-batch; None picks 1000 on CUDA,
            40 on a CPU and 200 on MPS. Lower it when memory is tight.
        batch_hint: the largest call expected, in clips; sizes what is prepared up front
            (warmed shapes, the decoder's batch width). CUDA only.
        compile_encoder: install the fast conformer encoder stack.
        precision: ``"auto"``, ``"bf16"``, ``"fp8"``, ``"mxfp8"`` (the last two CUDA
            only), ``"fp32"`` (CPU and MPS) or ``"int8"`` (CPU). ``"auto"`` is the list
            above. An explicit ``"fp8"`` or ``"mxfp8"`` is kept where the device supports
            it (``"fp8"`` stays rowwise FP8 on Blackwell) and falls back with a message
            where it does not; ``"fp32"`` and ``"int8"`` raise ValueError on a device that
            does not take them.
        encoder_backend: ``"auto"``, ``"compile"`` (``torch.compile``), ``"aoti"``
            (AOTInductor, CUDA only) or ``"eager"`` (the folded stack, not compiled).
        aoti_cache_dir: where AOTInductor ``.pt2`` packages are cached (default:
            ``aoti.default_cache_dir()``). CUDA only.
        attention_backend: the attention kernel: ``"efficient"``, ``"cudnn"`` (CUDA
            only), ``"math"`` or ``"auto"`` (PyTorch's choice). Anything but
            ``"efficient"`` and ``"auto"`` turns the FP8, MXFP8 and AOTInductor parts off.
        fused_subsampling: install the fast subsampling (Triton kernels on CUDA, an NHWC
            forward on a CPU; not on MPS).
        fast_tdt_decoder: install the fast greedy TDT decoder (``FastTDTDecoder`` on
            CUDA, ``FastCPUTDTDecoder`` on a CPU or MPS).
        out_bucket: the subsampling output's rows are rounded up to a multiple of this.
            CUDA only.
        stft_quantum: the STFT's rows are rounded up to a multiple of this; 0 turns the
            fused preprocessor and the bucketed STFT off. CUDA only.
        decode_priority: the CUDA stream priority of ``pipelined``'s decoding (lower is
            higher). CUDA only.

    The CUDA-only arguments are accepted and ignored on a CPU or MPS.

    Raises ValueError, before changing anything, for a model that is not a transducer."""
    if attention_backend not in BACKENDS:
        raise ValueError(f"attention_backend {attention_backend!r}: one of {BACKENDS}")
    if precision not in PRECISIONS:
        raise ValueError(f"precision {precision!r}: one of {PRECISIONS}")
    if encoder_backend not in ENCODER_BACKENDS:
        raise ValueError(f"encoder_backend {encoder_backend!r}: one of {ENCODER_BACKENDS}")
    require_transducer(model)
    dev = next(model.parameters()).device
    resolved_budget = default_budget_s(dev) if budget_s is None else float(budget_s)
    if dev.type != "cuda":
        return _accelerate_non_cuda(
            model,
            dev,
            budget_s=resolved_budget,
            compile_encoder=compile_encoder,
            precision=precision,
            encoder_backend=encoder_backend,
            attention_backend=attention_backend,
            fused_subsampling=fused_subsampling,
            fast_tdt_decoder=fast_tdt_decoder,
            decode_priority=decode_priority,
        )
    if precision in ("fp32", "int8"):
        raise ValueError(
            f"precision={precision!r} is for CPU; on CUDA use 'auto', 'fp8', 'mxfp8', or 'bf16'"
        )
    auto_precision = precision == "auto"
    if auto_precision:
        precision = "fp8"  # upgraded to MXFP8 below where the GPU has it
    flash_off = _flash_off(attention_backend)
    budget_s = resolved_budget
    from haas_asr.fast import subsampling  # imports Triton, if it is installed

    installed, skipped = [], []
    encoder = model.encoder
    if compile_encoder:
        from haas_asr.fast import aoti as aoti_mod
        from haas_asr.fast import encoder as stack
        from haas_asr.fast import fp8 as fp8_mod
        from haas_asr.fast import mxfp8 as mxfp8_mod

        why = stack.check(encoder)
        if why is None and encoder_backend != "eager" and subsampling.triton is None:
            why = "triton is not installed, and torch.compile needs it on a GPU"
        if why:
            skipped.append(f"compiled encoder stack ({why})")
        else:
            use_compile = encoder_backend != "eager"
            use_precision = precision
            if precision == "mxfp8":
                why_mx = mxfp8_mod.check(encoder) or flash_off
                if why_mx:
                    skipped.append(f"Blackwell MXFP8 encoder ({why_mx}); trying rowwise FP8")
                    use_precision = "fp8"
            elif (
                auto_precision
                and encoder_backend in ("auto", "compile")
                and flash_off is None
                and mxfp8_mod.check(encoder) is None
            ):
                # "auto" on Blackwell SM100+: native MXFP8 under torch.compile, which
                # scales 32-element blocks where rowwise FP8 scales whole rows.
                use_precision = "mxfp8"
            if use_precision == "fp8":
                why_fp8 = fp8_mod.check(encoder) or flash_off
                if why_fp8:
                    # "auto" takes bf16 quietly when the host simply has no FP8; any
                    # other reason, and an FP8 that was asked for, gets a message
                    if not (auto_precision and why_fp8 in fp8_mod.QUIET_REASONS):
                        skipped.append(f"dynamic rowwise FP8 encoder ({why_fp8}); using bf16")
                    use_precision = "bf16"

            p0 = next(encoder.layers[0].parameters(), None)
            cap = (
                torch.cuda.get_device_capability(p0.device)
                if p0 is not None and p0.device.type == "cuda"
                else None
            )
            # "auto" selects AOTI on Hopper (SM90), where it eliminates Python dispatch
            # overhead; Blackwell (SM100+) is faster with MXFP8/BF16 under torch.compile.
            want_aoti = encoder_backend == "aoti" or (
                encoder_backend == "auto" and cap == (9, 0) and use_precision != "mxfp8"
            )
            aoti_runner = None
            if want_aoti:
                if use_precision == "mxfp8":
                    skipped.append(
                        "AOTInductor encoder (MXFP8 uses torch.compile); using torch.compile"
                    )
                else:
                    why_aoti = aoti_mod.check(encoder, precision=use_precision) or flash_off
                    if why_aoti:
                        # "auto" on a host with no CUDA/Triton setup falls back quietly
                        if encoder_backend == "aoti" or why_aoti not in aoti_mod.QUIET_REASONS:
                            skipped.append(f"AOTInductor encoder ({why_aoti}); using torch.compile")
                    else:
                        try:
                            aoti_runner = aoti_mod.build_or_load(
                                encoder, precision=use_precision, cache_dir=aoti_cache_dir
                            )
                        except Exception as exc:  # noqa: BLE001 - fall back to torch.compile
                            skipped.append(f"AOTInductor encoder ({exc}); using torch.compile")
            n = stack.install(
                encoder,
                _sdpa_backend(attention_backend),
                precision=use_precision,
                aoti_runner=aoti_runner,
                use_compile=use_compile,
            )
            prec_note = (
                ", dynamic Blackwell MXFP8"
                if use_precision == "mxfp8"
                else (", dynamic rowwise FP8" if use_precision == "fp8" else "")
            )
            if aoti_runner is not None:
                installed.append(
                    f"{n} conformer layers as AOTInductor C++ (.pt2){prec_note}, "
                    f"attention backend {attention_backend}"
                )
            elif not use_compile:
                installed.append(
                    f"{n} conformer layers as folded eager stack{prec_note}, "
                    f"attention backend {attention_backend}"
                )
            else:
                installed.append(
                    f"{n} conformer layers as one compiled graph{prec_note}, "
                    f"attention backend {attention_backend}"
                )
    frames_per_s = sample_rate(model) // int(
        getattr(getattr(model.preprocessor, "featurizer", None), "hop_length", 160)
    )
    if fused_subsampling:
        pre = getattr(encoder, "pre_encode", None)
        why = subsampling.check(pre) if pre is not None else "no pre_encode"
        dtype = next(pre.parameters()).dtype if pre is not None and why is None else None
        if why is None and dtype != torch.bfloat16:
            why = f"weights are {dtype}, the kernels are bf16"
        if why:
            skipped.append(f"fused subsampling ({why})")
        else:
            fused = subsampling.install(pre, out_bucket)
            n = fused.warm(int(budget_s * frames_per_s) // 8 + 2 * batch_hint)
            installed.append(
                f"subsampling as custom Triton kernels, output rows bucketed to {out_bucket} "
                f"({n} shapes warmed)"
            )
    if stft_quantum:
        from haas_asr.fast import preprocessor, stft

        f = getattr(model.preprocessor, "featurizer", None)
        max_rows = int(budget_s * frames_per_s) + batch_hint
        if f is None or not hasattr(f, "stft") or getattr(f, "exact_pad", True):
            skipped.append("bucketed STFT (no NeMo featurizer with center=True)")
        elif f.window.device.type != "cuda":
            skipped.append("bucketed STFT (featurizer not on CUDA)")
        else:
            why_pre = preprocessor.check(f)
            if why_pre is None:
                n = preprocessor.install(f, stft_quantum, max_rows)
                installed.append(
                    f"fused Triton preprocessor, STFT rows bucketed to {stft_quantum} "
                    f"({n} FFT plans made)"
                )
            else:
                skipped.append(f"fused Triton preprocessor ({why_pre}); using bucketed STFT")
                n = stft.install(f, stft_quantum, max_rows)
                installed.append(f"STFT rows bucketed to {stft_quantum} ({n} FFT plans made)")
    from haas_asr.fast import kda

    dec_rnn = prediction_rnn(model)
    if dec_rnn is not None:
        why = kda.check(dec_rnn)
        if why is None and next(dec_rnn.parameters()).dtype != torch.bfloat16:
            why = f"weights are {next(dec_rnn.parameters()).dtype}, the kernel is bf16"
        if why:
            skipped.append(f"fused KDA predictor ({why})")
        else:
            kda.install(model)
            installed.append("fused 1-step Triton KDA prediction network with slim conv state")
    fast = _new_transcriber(model, budget_s, decode_priority)
    if fast_tdt_decoder and getattr(dec_rnn, "_fused_kda", None) is not None:
        from haas_asr.fast import tdt

        why_tdt = tdt.check(model)
        if why_tdt:
            skipped.append(f"fused CUDA-graph TDT decoder ({why_tdt})")
        else:
            fast_tdt = tdt.FastTDTDecoder(model, max_batch=batch_hint)
            fast._fast_tdt = fast_tdt
            model._fast_tdt = fast_tdt
            installed.append("fused masked in-place CUDA-graph TDT greedy decoder")
    headline = f"length-sorted sub-batches of at most {budget_s:g} padded s, pipelined decode"
    return _finish(fast, headline, installed, skipped)
