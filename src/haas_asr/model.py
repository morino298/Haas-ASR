"""Load the model for inference."""

from __future__ import annotations

from pathlib import Path

import torch
from nemo.collections.asr.models import ASRModel

from haas_asr._kda import KDABackend, resolve_kda_backend, use_kda_backend

# Sentinel for load_model's default precision (None already means "as restored").
AUTO = "auto"
_MPS_BF16_OK: bool | None = None


def mps_supports_bf16() -> bool:
    """Whether Apple Silicon MPS supports bfloat16 linear ops on this macOS / PyTorch."""
    global _MPS_BF16_OK
    if _MPS_BF16_OK is not None:
        return _MPS_BF16_OK
    ok = False
    if torch.backends.mps.is_available():
        try:
            with torch.inference_mode():
                a = torch.zeros(4, 16, dtype=torch.bfloat16, device="mps")
                w = torch.zeros(16, 16, dtype=torch.bfloat16, device="mps")
                torch.nn.functional.linear(a, w)
                ok = True
        except Exception:  # noqa: BLE001
            ok = False
    _MPS_BF16_OK = ok
    return ok


def resolve_device(device: str | torch.device) -> str | torch.device:
    """``"auto"``: ``"cuda"`` when an NVIDIA GPU is available, else ``"mps"`` on Apple
    Silicon, else ``"cpu"``. Other values pass through."""
    if device != AUTO:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(
    dtype: torch.dtype | str | None, device: str | torch.device
) -> torch.dtype | None:
    """``"auto"``: bfloat16 on CUDA (and MPS when supported), float32 on CPU."""
    if dtype != AUTO:
        return dtype
    dev_type = torch.device(device).type
    if dev_type == "cuda":
        return torch.bfloat16
    if dev_type == "mps":
        return torch.bfloat16 if mps_supports_bf16() else torch.float32
    return torch.float32


def load_model(
    model: str | Path,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype | str | None = AUTO,
    kda_backend: KDABackend | None = None,
) -> ASRModel:
    """Load a ``.nemo`` file or a Hugging Face model id, in eval mode.

    `device` can be ``"cuda"`` (default), ``"mps"``, ``"cpu"``, any other PyTorch device,
    or ``"auto"``: CUDA when available, else Apple Silicon MPS, else the CPU.

    `dtype` casts the whole model. The default, ``"auto"``, is bfloat16 on a
    GPU and float32 on the CPU: the published accuracy and speed were measured
    in bfloat16, and NeMo restores a model into float32 parameters even when
    the file holds bfloat16 weights, so without a cast the model would compute
    in float32 and give slightly different transcripts. ``None`` keeps the
    parameters as restored.

    `kda_backend` chooses the decoder's attention kernels (see ``haas_asr._kda``):
    ``"fla"`` (CUDA only), ``"torch"`` (any device) or ``"auto"``. ``None`` reads
    ``HAAS_KDA_BACKEND``, falling back to ``"auto"``.
    """
    device = resolve_device(device)
    backend = resolve_kda_backend(kda_backend, device)
    if backend == "fla" and torch.device(device).type != "cuda":
        raise ValueError(f"the fla KDA backend needs a CUDA device, got {device!r}")
    with use_kda_backend(backend):
        if Path(model).is_file():
            asr_model = ASRModel.restore_from(str(model), map_location=device)
        else:
            asr_model = ASRModel.from_pretrained(str(model), map_location=device)
    resolved = resolve_dtype(dtype, device)
    if resolved is not None:
        asr_model.to(dtype=resolved)
    return asr_model.eval()
