"""Read a Haas ``.nemo`` file without instantiating the NeMo model class.

A ``.nemo`` file is a tar archive holding ``model_config.yaml``, the weights (its one
``.ckpt`` member, a plain state dict) and the tokenizer files the config names with a
``nemo:`` prefix.
Reading it directly keeps the reference independent of NeMo's model class and of
flash-linear-attention.
"""

from __future__ import annotations

import io
import tarfile
from dataclasses import dataclass
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

CONFIG_NAME = "model_config.yaml"
WEIGHTS_SUFFIX = ".ckpt"
NEMO_PREFIX = "nemo:"


@dataclass
class NemoFile:
    config: DictConfig
    state_dict: dict[str, torch.Tensor]
    tokenizer_model: bytes  # the SentencePiece model file


def _member(tar: tarfile.TarFile, name: str) -> bytes:
    """A member's bytes; archives store names with or without a leading ``./``."""
    for candidate in (name, f"./{name}"):
        try:
            return tar.extractfile(tar.getmember(candidate)).read()
        except KeyError:
            continue
    raise KeyError(f"{name} is not in the archive")


def _weights_member(tar: tarfile.TarFile) -> str:
    names = [n for n in tar.getnames() if n.endswith(WEIGHTS_SUFFIX)]
    if len(names) != 1:
        raise ValueError(f"expected one {WEIGHTS_SUFFIX} member in the archive, found {names}")
    return names[0].removeprefix("./")


def read_nemo(path: str | Path) -> NemoFile:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path}: no such .nemo file")
    with tarfile.open(path) as tar:
        config = OmegaConf.create(_member(tar, CONFIG_NAME).decode("utf-8"))
        state_dict = torch.load(
            io.BytesIO(_member(tar, _weights_member(tar))), map_location="cpu", weights_only=True
        )
        model_path = str(config.tokenizer.model_path)
        tokenizer_model = _member(tar, model_path.removeprefix(NEMO_PREFIX))
    return NemoFile(config=config, state_dict=state_dict, tokenizer_model=tokenizer_model)


def take(state_dict: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    """Remove and return the entries under `prefix`, with the prefix stripped."""
    keys = [k for k in state_dict if k.startswith(prefix)]
    return {k.removeprefix(prefix): state_dict.pop(k) for k in keys}


def take_suffix(state_dict: dict[str, torch.Tensor], suffix: str) -> torch.Tensor | None:
    """Remove and return the one entry whose name ends with `suffix` (None if absent).

    For parameters added in later models whose module path is not fixed by NeMo."""
    keys = [k for k in state_dict if k == suffix or k.endswith("." + suffix)]
    if len(keys) > 1:
        raise ValueError(f"several parameters end with {suffix}: {keys}")
    return state_dict.pop(keys[0]) if keys else None
