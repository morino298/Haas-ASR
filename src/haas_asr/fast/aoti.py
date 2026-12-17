"""AOTInductor (``.pt2``) dynamic-shape native C++ encoder backend for ``haas_asr.fast``.

Exports the full Conformer layer stack (including our custom ``@torch.library.triton_op``
RelPos FlashAttention, k=9 conv, and dynamic rowwise FP8 kernels) via
``torch.export.export`` + ``torch._inductor.aoti_compile_and_package`` into a single
native C++ shared object with dynamic shapes ``(B in [1..max_batch], T in [2..max_time])``.

The package runs without Python, Dynamo or Inductor dispatch and does not recompile for
new shapes mid-run, so the first call is as fast as later ones, with no shape-grid
padding. Compiled ``.pt2`` packages are cached on disk keyed by weight digest, kernel
source digest, precision, GPU architecture, and PyTorch/Triton/CUDA versions, so later
runs of the same checkpoint load the package instead of compiling it. The cache is not
pruned: every distinct checkpoint adds one package (it holds the encoder weights), and
deleting the cache directory (``default_cache_dir``) is safe at any time.
"""

from __future__ import annotations

import hashlib
import inspect
import math
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from haas_asr.fast import attention, conv, fp8
from haas_asr.fast._util import ENCODER_NOT_ON_CUDA, NO_TRITON, cxx_compiler

# ``check`` reasons that only mean the host has no CUDA/Triton setup: with
# ``encoder_backend="auto"``, ``accelerate`` falls back to torch.compile without a message.
QUIET_REASONS = frozenset({NO_TRITON, ENCODER_NOT_ON_CUDA})

try:
    import triton
except ImportError:  # no CUDA build of PyTorch / Triton (e.g. macOS)
    triton = None


def _find_cuda_include() -> Path | None:
    """Locate a directory containing ``cuda.h`` via ``CUDA_HOME``, PyTorch, or standard paths."""
    candidates: list[str | Path] = []
    if env_home := os.environ.get("CUDA_HOME"):
        candidates.append(env_home)
    try:
        from torch.utils.cpp_extension import CUDA_HOME as torch_cuda_home

        if torch_cuda_home:
            candidates.append(torch_cuda_home)
    except Exception:  # noqa: BLE001
        pass
    candidates.append("/usr/local/cuda")
    for base in candidates:
        inc = Path(base) / "include" / "cuda.h"
        if inc.is_file():
            return inc.parent
    return None


def check(encoder, *, precision: str = "bf16") -> str | None:
    """Why ``encoder`` cannot run via AOTInductor, or None if it can. A reason in
    ``QUIET_REASONS`` means the host has no CUDA/Triton setup at all."""
    if triton is None:
        return NO_TRITON
    if not (
        hasattr(torch, "export")
        and hasattr(torch._inductor, "aoti_compile_and_package")
        and hasattr(torch._inductor, "aoti_load_package")
    ):
        return "PyTorch lacks AOTInductor packaging (aoti_compile_and_package)"
    layers = list(getattr(encoder, "layers", ()))
    if not layers:
        return "no conformer layers"
    p = next(layers[0].parameters(), None)
    if p is None or p.device.type != "cuda":
        return ENCODER_NOT_ON_CUDA
    if p.dtype != torch.bfloat16:
        return f"weights are {p.dtype}, AOTInductor path expects bfloat16"
    if cxx_compiler() is None:
        return "no C++ compiler ($CXX, g++ or c++) found on PATH"
    if _find_cuda_include() is None:
        return "CUDA headers (cuda.h) not found; set CUDA_HOME to a CUDA toolkit directory"
    if precision == "fp8":
        return fp8.check(encoder)
    return fp8.check_triton_layers(layers)


class _BF16ExportStack(nn.Module):
    """Exportable BF16 Conformer stack using our custom Triton ops."""

    def __init__(self, enc):
        super().__init__()
        self.layers = enc.layers
        with torch.no_grad():
            for i, layer in enumerate(self.layers):
                attention.derive(layer.self_attn)
                conv.fold(layer.conv)
                self.register_buffer(f"l{i}_qkv_w", layer.self_attn._fast_qkv_w.detach())
                if layer.self_attn._fast_qkv_b is not None:
                    self.register_buffer(f"l{i}_qkv_b", layer.self_attn._fast_qkv_b.detach())
                w1, b1, wt, bf, w2, b2, _ = layer.conv._fast_fold
                self.register_buffer(f"l{i}_pw1_w", w1.detach())
                if b1 is not None:
                    self.register_buffer(f"l{i}_pw1_b", b1.detach())
                self.register_buffer(f"l{i}_dw_w", wt.detach())
                self.register_buffer(f"l{i}_dw_b", bf.detach())
                self.register_buffer(f"l{i}_pw2_w", w2.detach())
                if b2 is not None:
                    self.register_buffer(f"l{i}_pw2_b", b2.detach())

    def forward(
        self, x: torch.Tensor, pos_emb: torch.Tensor, valid_lens: torch.Tensor
    ) -> torch.Tensor:
        from haas_asr.fast.encoder import _silu_bf16

        B, T, _ = x.shape
        for i, layer in enumerate(self.layers):
            fc = float(layer.fc_factor)
            r = (
                x
                + layer.feed_forward1.linear2(
                    _silu_bf16(layer.feed_forward1.linear1(layer.norm_feed_forward1(x)))
                )
                * fc
            )
            attn = layer.self_attn
            H, d = attn.h, attn.d_k
            qkv = F.linear(
                layer.norm_self_att(r),
                getattr(self, f"l{i}_qkv_w"),
                getattr(self, f"l{i}_qkv_b", None),
            )
            q = qkv.view(B, T, 3, H, d)[:, :, 0]
            bd, _ = attention.relpos_scores(attn, q, pos_emb)
            ao = attention._relpos_flash_attn(
                qkv, attn.pos_bias_u, bd, valid_lens, True, H, d, 1.0 / math.sqrt(d)
            )
            r = r + attn.linear_out(ao)
            pw1 = F.linear(
                layer.norm_conv(r),
                getattr(self, f"l{i}_pw1_w"),
                getattr(self, f"l{i}_pw1_b", None),
            )
            co = conv._glu_dwconv9_silu(
                pw1, getattr(self, f"l{i}_dw_w"), getattr(self, f"l{i}_dw_b"), valid_lens, True
            )
            r = r + F.linear(co, getattr(self, f"l{i}_pw2_w"), getattr(self, f"l{i}_pw2_b", None))
            r = (
                r
                + layer.feed_forward2.linear2(
                    _silu_bf16(layer.feed_forward2.linear1(layer.norm_feed_forward2(r)))
                )
                * fc
            )
            x = layer.norm_out(r)
        return x


class _FP8ExportStack(nn.Module):
    """Exportable dynamic rowwise FP8 Conformer stack delegating to ``fp8.stack_forward``."""

    def __init__(self, enc, fast_accum_max_k: int):
        super().__init__()
        self.layers = enc.layers
        self.fast_accum_max_k = fast_accum_max_k
        self._meta: list[dict[str, tuple[str, str, str | None]]] = []
        with torch.no_grad():
            for i, layer in enumerate(self.layers):
                attention.derive(layer.self_attn)
                conv.fold(layer.conv)
                fp8.derive(layer)
                _, _, wt, bf, _, _, _ = layer.conv._fast_fold
                self.register_buffer(f"l{i}_dw_w", wt.detach())
                self.register_buffer(f"l{i}_dw_b", bf.detach())
                d_meta = {}
                for key, (w_t, w_sc, bias) in layer._fast_fp8.items():
                    wn, sn = f"l{i}_{key}_w", f"l{i}_{key}_s"
                    self.register_buffer(wn, w_t.detach())
                    self.register_buffer(sn, w_sc.detach())
                    bn = None
                    if bias is not None:
                        bn = f"l{i}_{key}_b"
                        self.register_buffer(bn, bias.detach())
                    d_meta[key] = (wn, sn, bn)
                self._meta.append(d_meta)

    def _get_fp8(self, i: int, key: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        wn, sn, bn = self._meta[i][key]
        return getattr(self, wn), getattr(self, sn), (getattr(self, bn) if bn is not None else None)

    def _get_dw(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return getattr(self, f"l{i}_dw_w"), getattr(self, f"l{i}_dw_b")

    def forward(
        self, x: torch.Tensor, pos_emb: torch.Tensor, valid_lens: torch.Tensor
    ) -> torch.Tensor:
        return fp8.stack_forward(
            self.layers,
            x,
            pos_emb,
            valid_lens,
            True,
            self.fast_accum_max_k,
            get_fp8=self._get_fp8,
            get_dw=self._get_dw,
        )


def _source_digest() -> str:
    """Hash our kernel and export-stack module sources so code edits invalidate cached .pt2s."""
    from haas_asr.fast import _util
    from haas_asr.fast import encoder as enc_mod

    h = hashlib.blake2b(digest_size=8)
    for mod in (attention, conv, enc_mod, fp8, _util):
        p = getattr(mod, "__file__", None)
        if p and Path(p).is_file():
            h.update(Path(p).read_bytes())
    p_self = Path(__file__)
    if p_self.is_file():
        h.update(p_self.read_bytes())
    return h.hexdigest()


def _cache_key(
    encoder, *, precision: str, fast_accum_max_k: int, max_batch: int, max_time: int
) -> str:
    dev = next(encoder.layers[0].parameters()).device
    cap = torch.cuda.get_device_capability(dev)
    h = hashlib.blake2b(digest_size=16)
    meta = (
        f"v2|src={_source_digest()}|torch={torch.__version__}"
        f"|triton={getattr(triton, '__version__', '')}|cuda={torch.version.cuda}"
        f"|gpu={torch.cuda.get_device_name(dev)}|sm={cap[0]}{cap[1]}"
        f"|prec={precision}|fak={fast_accum_max_k}|mb={max_batch}|mt={max_time}"
        f"|nl={len(encoder.layers)}"
    )
    h.update(meta.encode())
    for name, t in encoder.layers.state_dict().items():
        h.update(f"|{name}:{tuple(t.shape)}:{t.dtype}".encode())
        raw = t.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()
        h.update(raw)
    return f"conformer_{precision}_sm{cap[0]}{cap[1]}_{h.hexdigest()}"


def default_cache_dir() -> Path:
    """Where compiled ``.pt2`` packages are cached when ``accelerate`` gets no
    ``aoti_cache_dir``: ``$HAAS_ASR_CACHE_DIR/aoti``, else ``$XDG_CACHE_HOME/haas_asr/aoti``,
    else ``~/.cache/haas_asr/aoti``. Nothing prunes it; delete it to reclaim the space."""
    if base := os.environ.get("HAAS_ASR_CACHE_DIR"):
        return Path(base) / "aoti"
    if xdg := os.environ.get("XDG_CACHE_HOME"):
        return Path(xdg) / "haas_asr" / "aoti"
    return Path.home() / ".cache" / "haas_asr" / "aoti"


def _load_package_on_device(pt2_path: Path, dev: torch.device):
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sig = inspect.signature(torch._inductor.aoti_load_package)
    with torch.cuda.device(dev):
        if "device_index" in sig.parameters:
            return torch._inductor.aoti_load_package(str(pt2_path), device_index=dev_idx)
        return torch._inductor.aoti_load_package(str(pt2_path))


class AOTIStackRunner:
    """Wrapper around an AOTInductor ``.pt2`` Conformer stack runner."""

    def __init__(
        self,
        runner,
        *,
        pt2_path: Path,
        precision: str,
        max_batch: int,
        max_time: int,
        device: torch.device,
    ):
        self.runner = runner
        self.pt2_path = pt2_path
        self.precision = precision
        self.max_batch = max_batch
        self.max_time = max_time
        self.device = device

    def can_run(self, x: torch.Tensor, pos_emb: torch.Tensor) -> bool:
        B, T, _ = x.shape
        return (
            x.is_cuda
            and x.device == self.device
            and x.dtype == torch.bfloat16
            and 1 <= B <= self.max_batch
            and 2 <= T <= self.max_time
            and pos_emb.shape[0] == 1
            and pos_emb.shape[1] == 2 * T - 1
        )

    def __call__(
        self, x: torch.Tensor, pos_emb: torch.Tensor, valid_lens: torch.Tensor
    ) -> torch.Tensor:
        return self.runner(x.contiguous(), pos_emb.contiguous(), valid_lens.contiguous())


def _compile_package(
    encoder,
    *,
    precision: str,
    fast_accum_max_k: int,
    pt2_path: Path,
    max_batch: int,
    max_time: int,
) -> None:
    pt2_path.parent.mkdir(parents=True, exist_ok=True)
    dev = next(encoder.layers[0].parameters()).device
    was_training = encoder.layers.training
    mod = (
        _FP8ExportStack(encoder, fast_accum_max_k=fast_accum_max_k)
        if precision == "fp8"
        else _BF16ExportStack(encoder)
    )
    d_model = int(encoder.layers[0].feed_forward1.linear1.in_features)
    B_ex, T_ex = min(8, max_batch), min(64, max_time)
    x_ex = torch.randn(B_ex, T_ex, d_model, device=dev, dtype=torch.bfloat16)
    pos_ex = torch.randn(1, 2 * T_ex - 1, d_model, device=dev, dtype=torch.bfloat16)
    vlen_ex = torch.full((B_ex,), T_ex, device=dev, dtype=torch.int32)
    b_dim = torch.export.Dim("B", min=1, max=max_batch)
    t_dim = torch.export.Dim("T", min=2, max=max_time)
    p_dim = 2 * t_dim - 1
    tmp_path = pt2_path.parent / f"{pt2_path.stem}.{os.getpid()}.tmp.pt2"
    try:
        mod.eval()
        with torch.inference_mode():
            ep = torch.export.export(
                mod,
                (x_ex, pos_ex, vlen_ex),
                dynamic_shapes={
                    "x": {0: b_dim, 1: t_dim},
                    "pos_emb": {1: p_dim},
                    "valid_lens": {0: b_dim},
                },
            )
            torch._inductor.aoti_compile_and_package(ep, package_path=str(tmp_path))
        os.replace(tmp_path, pt2_path)
        del ep, mod
        torch.cuda.empty_cache()
    finally:
        encoder.layers.train(was_training)
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def build_or_load(
    encoder,
    *,
    precision: str = "bf16",
    cache_dir: str | Path | None = None,
    max_batch: int = 2048,
    max_time: int = 4096,
) -> AOTIStackRunner:
    """Compile (or load from ``cache_dir``) an AOTInductor ``.pt2`` runner for ``encoder``."""
    why = check(encoder, precision=precision)
    if why:
        raise ValueError(f"AOTInductor encoder: {why}")
    p0 = next(encoder.layers[0].parameters())
    dev = p0.device
    fast_accum_max_k = fp8.probe_rowwise_fp8(dev)[1] if precision == "fp8" else 0
    key = _cache_key(
        encoder,
        precision=precision,
        fast_accum_max_k=fast_accum_max_k,
        max_batch=max_batch,
        max_time=max_time,
    )
    cdir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    pt2_path = cdir / f"{key}.pt2"
    if pt2_path.is_file():
        try:
            runner = _load_package_on_device(pt2_path, dev)
            return AOTIStackRunner(
                runner,
                pt2_path=pt2_path,
                precision=precision,
                max_batch=max_batch,
                max_time=max_time,
                device=dev,
            )
        except Exception:  # noqa: BLE001 - corrupt or ABI-mismatched cache file: rebuild once
            pt2_path.unlink(missing_ok=True)
    _compile_package(
        encoder,
        precision=precision,
        fast_accum_max_k=fast_accum_max_k,
        pt2_path=pt2_path,
        max_batch=max_batch,
        max_time=max_time,
    )
    runner = _load_package_on_device(pt2_path, dev)
    return AOTIStackRunner(
        runner,
        pt2_path=pt2_path,
        precision=precision,
        max_batch=max_batch,
        max_time=max_time,
        device=dev,
    )
