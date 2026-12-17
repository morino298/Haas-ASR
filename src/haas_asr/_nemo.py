"""What importing this package changes in NeMo: it may instantiate this package's
classes from a model config, and its CUDA-graph transducer decoders keep the memory
they use."""

from __future__ import annotations

import functools
import importlib
import warnings

import torch
from nemo.core.classes import common

PACKAGE_PREFIX = f"{__package__}."

# NeMo's transducer decoders that capture their loops in one CUDA graph (the greedy_batch
# and malsd_batch strategies, ``cuda_graphs_mode="full_graph"``, their default on a GPU):
# (module, class). NeMo's frame-looping RNNT and CTC decoders, which Haas models do not
# use, are not covered.
GRAPH_LOOP_DECODERS = (
    (
        "nemo.collections.asr.parts.submodules.transducer_decoding.tdt_label_looping",
        "GreedyBatchedTDTLabelLoopingComputer",
    ),
    (
        "nemo.collections.asr.parts.submodules.transducer_decoding.rnnt_label_looping",
        "GreedyBatchedRNNTLabelLoopingComputer",
    ),
    (
        "nemo.collections.asr.parts.submodules.tdt_malsd_batched_computer",
        "ModifiedALSDBatchedTDTComputer",
    ),
    (
        "nemo.collections.asr.parts.submodules.rnnt_malsd_batched_computer",
        "ModifiedALSDBatchedRNNTComputer",
    ),
)
_KEEPS_MEMORY = "_haas_asr_keeps_graph_memory"


def allow_package_targets() -> None:
    """Add this package to NeMo's ``_target_`` allowlist.

    NeMo refuses to instantiate a config ``_target_`` unless its import path
    starts with an allowlisted prefix (``nemo.``, ``torch.nn.``, ...), and
    then also requires the class to be an ``nn.Module`` or ``ModelPT``. This
    adds our prefix; the class check still applies. Idempotent.
    """
    prefixes = getattr(common, "ALLOWED_TARGET_PREFIXES", None)
    if not isinstance(prefixes, list):
        raise ImportError(
            "nemo.core.classes.common.ALLOWED_TARGET_PREFIXES is missing; "
            "this NeMo version is not supported."
        )
    if PACKAGE_PREFIX not in prefixes:
        prefixes.append(PACKAGE_PREFIX)


def keep_graph_memory() -> None:
    """Capture each of NeMo's full-graph decoders (``GRAPH_LOOP_DECODERS``) inside a
    memory pool of its own, held by the graph.

    The memory the graph uses then lives as long as the graph, so it is not freed and
    reused while the graph still runs, which can end in an illegal memory access on the
    GPU. The decoding and its results are unchanged. It applies to these NeMo classes
    in the whole process, other models' decoders included; ``import haas_asr`` calls
    it, so models loaded with NeMo's own functions are covered too. Idempotent.
    """
    if not (hasattr(torch.cuda, "MemPool") and hasattr(torch.cuda, "use_mem_pool")):
        warnings.warn(
            f"torch {torch.__version__} has no torch.cuda.MemPool: NeMo's CUDA-graph "
            "transducer decoders are left as they are, and a decode on a GPU can fail with an "
            "illegal memory access. Install a newer torch (the locked version works).",
            stacklevel=2,
        )
        return
    for module_name, class_name in GRAPH_LOOP_DECODERS:
        cls = getattr(importlib.import_module(module_name), class_name)
        if not getattr(cls._full_graph_compile, _KEEPS_MEMORY, False):
            cls._full_graph_compile = _in_own_pool(cls._full_graph_compile)


def _in_own_pool(compile_full_graph):
    """`compile_full_graph` (a decoder's ``_full_graph_compile``) run inside a new
    memory pool, which the captured graph then holds."""

    @functools.wraps(compile_full_graph)
    def compile_in_own_pool(self):
        device = self.state.device
        with torch.cuda.device(device):  # a pool belongs to the device it is made on
            pool = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(pool, device):
            compile_full_graph(self)
        # Freed with the graph: NeMo drops a graph (and its state) to capture again.
        self.full_graph.haas_asr_memory_pool = pool

    setattr(compile_in_own_pool, _KEEPS_MEMORY, True)
    return compile_in_own_pool
