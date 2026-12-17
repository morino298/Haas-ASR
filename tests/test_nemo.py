import contextlib
import importlib
from types import SimpleNamespace

import pytest
import torch
from nemo.core.classes import common
from nemo.core.classes.common import _is_target_allowed

import haas_asr  # noqa: F401  (importing registers the package)
from haas_asr._nemo import (
    _KEEPS_MEMORY,
    GRAPH_LOOP_DECODERS,
    PACKAGE_PREFIX,
    _in_own_pool,
    allow_package_targets,
    keep_graph_memory,
)

# What exported .nemo configs name as the decoder's _target_. Must never change.
DECODER_TARGET = "haas_asr.prednet.KDATransducerDecoder"
# What exported .nemo configs of models with modes name as the model's target. Must never change.
MODE_MODEL_TARGET = "haas_asr.modes.ModeTransducerModel"


def test_allowing_twice_adds_one_entry():
    allow_package_targets()
    assert common.ALLOWED_TARGET_PREFIXES.count(PACKAGE_PREFIX) == 1


def test_nemo_allows_the_decoder_target():
    assert _is_target_allowed(DECODER_TARGET)


def test_the_mode_model_target_imports_the_mode_model():
    # NeMo builds a model from its config's `target` by import path (no allowlist).
    from nemo.utils.model_utils import import_class_by_path

    from haas_asr.modes import ModeTransducerModel

    assert import_class_by_path(MODE_MODEL_TARGET) is ModeTransducerModel


def _graph_loop_decoders():
    return [getattr(importlib.import_module(m), c) for m, c in GRAPH_LOOP_DECODERS]


def test_importing_gives_every_graph_loop_decoder_its_own_pool_once():
    compiles = [cls._full_graph_compile for cls in _graph_loop_decoders()]
    assert all(getattr(f, _KEEPS_MEMORY, False) for f in compiles)
    keep_graph_memory()  # again: nothing is wrapped twice
    assert [cls._full_graph_compile for cls in _graph_loop_decoders()] == compiles


def test_a_capture_allocates_in_a_new_pool_that_its_graph_holds(monkeypatch):
    routed = []  # the pools allocations go to, innermost last

    @contextlib.contextmanager
    def use_mem_pool(pool, device):
        routed.append((pool, device))
        yield
        routed.pop()

    current_device, pools_made_on = [], []  # a pool belongs to the device current then

    def mem_pool():
        pools_made_on.append(current_device[-1] if current_device else None)
        return object()

    @contextlib.contextmanager
    def on_device(device):
        current_device.append(device)
        yield
        current_device.pop()

    monkeypatch.setattr(torch.cuda, "MemPool", mem_pool)
    monkeypatch.setattr(torch.cuda, "use_mem_pool", use_mem_pool)

    monkeypatch.setattr(torch.cuda, "device", on_device)

    def compile_full_graph(decoder):  # NeMo's: captures a new graph
        decoder.routed_during_capture = list(routed)
        decoder.full_graph = SimpleNamespace()

    compile_ = _in_own_pool(compile_full_graph)
    decoder = SimpleNamespace(state=SimpleNamespace(device=torch.device("cuda", 1)))
    compile_(decoder)
    first = decoder.full_graph.haas_asr_memory_pool
    assert decoder.routed_during_capture == [(first, torch.device("cuda", 1))]
    assert pools_made_on == [torch.device("cuda", 1)]
    assert routed == []  # only the capture: allocations after it go where they did
    compile_(decoder)  # a capture again (a larger batch): a new graph, a new pool
    assert decoder.full_graph.haas_asr_memory_pool is not first


def test_without_memory_pools_the_decoders_are_left_with_a_warning(monkeypatch):
    for cls in _graph_loop_decoders():  # NeMo's own, as before the import wrapped them
        monkeypatch.setattr(cls, "_full_graph_compile", cls._full_graph_compile.__wrapped__)
    monkeypatch.delattr(torch.cuda, "MemPool")
    with pytest.warns(UserWarning, match="MemPool"):
        keep_graph_memory()
    compiles = [cls._full_graph_compile for cls in _graph_loop_decoders()]
    assert not any(getattr(f, _KEEPS_MEMORY, False) for f in compiles)
