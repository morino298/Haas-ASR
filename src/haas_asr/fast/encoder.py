"""The conformer layers of a NeMo ``ConformerEncoder`` under ``torch.compile``.

Each layer is NeMo's ``ConformerLayer.forward`` for inference, with
``attention.forward`` and ``conv.forward``, compiled with ``dynamic=True`` (one graph for
every batch size and frame count). When no layer has forward hooks of its own, all
layers run as one graph; otherwise each layer runs its own graph inside its
``__call__``, so its hooks run as in NeMo. Weights changed since install are noticed on
the next encoder call.

Hooks inside a layer run where ``_layer`` calls the module (norms, feed-forwards,
``linear_pos``, ``linear_out``); a hook added later recompiles the graph. The compiled
layers would skip hooks on the attention's q/k/v projections or on the convolution
module, so ``install`` refuses them, and one added later makes the encoder run NeMo's own
forward. Buffered streaming's window (``haas_asr.streaming``) and layer-0 speaker
conditioning (``haas_asr.speaker``) are applied by the compiled stack itself so focus
mode stays on the fused fast path.

Installing raises dynamo's recompile cache limits and sets
``torch.fx.experimental._config.use_duck_shape = False`` (so incidental ``B == T`` shapes
do not trigger mid-run recompiles) for the whole process.
"""

from __future__ import annotations

import types

import torch

from haas_asr.fast import aoti, attention, conv, fp8, mxfp8
from haas_asr.fast.weights import Sources
from haas_asr.speaker import apply_speaker, is_speaker_hook, speaker_of
from haas_asr.streaming import allowed_attention, is_window_hook, visible_end, window_of

try:
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton
except ImportError:  # no CUDA build of PyTorch / Triton (e.g. macOS)
    triton = tl = triton_op = wrap_triton = None


if triton is not None:

    @triton.jit
    def _silu_bf16_kernel(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
        off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = off < N
        x = tl.load(x_ptr + off, mask=m, other=0.0).to(tl.float32)
        y = x * tl.sigmoid(x)
        tl.store(y_ptr + off, y.to(tl.bfloat16), mask=m)

    @triton_op("haas_asr_fast::silu_bf16", mutates_args={})
    def _silu_bf16(x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n = x.numel()
        block = 4096
        wrap_triton(_silu_bf16_kernel)[(triton.cdiv(n, block),)](x, y, n, BLOCK=block, num_warps=8)
        return y


def _is_silu_ff(ff) -> bool:
    act = getattr(ff, "activation", None)
    return (
        hasattr(ff, "linear1")
        and hasattr(ff, "linear2")
        and (isinstance(act, torch.nn.SiLU) or type(act).__name__ == "Swish")
    )


def _ff(ff, x: torch.Tensor, use_fast_silu: bool) -> torch.Tensor:
    if use_fast_silu and triton is not None and x.is_cuda and x.dtype == torch.bfloat16:
        return ff.linear2(_silu_bf16(ff.linear1(x)))
    return ff(x)


def _layer(
    layer,
    x,
    att_mask,
    pos_emb,
    pad_mask,
    backend,
    blocked=None,
    reach=None,
    att_lens=None,
    pad_lens=None,
    fast_ff=False,
    win_spec=None,
):
    """One layer; ``blocked``, ``reach``: a streaming window's attention mask and conv
    reach (``_FastStack.window_for``), None offline. ``att_lens`` and ``pad_lens`` are
    prefix valid lengths passed only by ``_stack`` (where NeMo builds prefix masks from
    utterance lengths), so standalone layer calls with arbitrary masks use the masked paths."""
    r = x + _ff(layer.feed_forward1, layer.norm_feed_forward1(x), fast_ff) * layer.fc_factor
    r = r + attention.forward(
        layer.self_attn,
        layer.norm_self_att(r),
        att_mask,
        pos_emb,
        backend,
        blocked,
        att_lens,
        win_spec,
    )
    r = r + conv.forward(layer.conv, layer.norm_conv(r), pad_mask, reach, pad_lens, win_spec)
    r = r + _ff(layer.feed_forward2, layer.norm_feed_forward2(r), fast_ff) * layer.fc_factor
    return layer.norm_out(r)


def _stack(
    layers, x, att_mask, pos_emb, pad_mask, backend, blocked=None, reach=None, fast_ff=False
):
    pad_lens = (~pad_mask).sum(dim=-1, dtype=torch.int32) if pad_mask is not None else None
    att_lens = (~att_mask[:, 0, :]).sum(dim=-1, dtype=torch.int32) if att_mask is not None else None
    for layer in layers:
        x = _layer(
            layer,
            x,
            att_mask,
            pos_emb,
            pad_mask,
            backend,
            blocked,
            reach,
            att_lens,
            pad_lens,
            fast_ff,
        )
    return x


def _valid_lens(
    x: torch.Tensor, att_mask: torch.Tensor | None, pad_mask: torch.Tensor | None
) -> tuple[torch.Tensor, bool]:
    """Prefix valid lengths ``(B,) int32`` from ``pad_mask`` or ``att_mask``."""
    if pad_mask is not None:
        return (~pad_mask).sum(dim=-1, dtype=torch.int32), True
    if att_mask is not None:
        return (~att_mask[:, 0, :]).sum(dim=-1, dtype=torch.int32), True
    return x.new_empty((0,), dtype=torch.int32), False


def _fp8_stack(layers, x, att_mask, pos_emb, pad_mask, fast_accum_max_k: int):
    vlen, has_vlen = _valid_lens(x, att_mask, pad_mask)
    return fp8.stack_forward(layers, x, pos_emb, vlen, has_vlen, fast_accum_max_k)


def _fp8_stack_vlen(layers, x, pos_emb, vlen, fast_accum_max_k: int):
    return fp8.stack_forward(layers, x, pos_emb, vlen, True, fast_accum_max_k)


def _fp8_stack_stream(layers, x, pos_emb, vlen, win_spec, fast_accum_max_k: int):
    return fp8.stack_forward(layers, x, pos_emb, vlen, True, fast_accum_max_k, win_spec=win_spec)


def _mxfp8_stack(layers, x, att_mask, pos_emb, pad_mask):
    vlen, has_vlen = _valid_lens(x, att_mask, pad_mask)
    return mxfp8.stack_forward(layers, x, pos_emb, vlen, has_vlen)


def _mxfp8_stack_vlen(layers, x, pos_emb, vlen):
    return mxfp8.stack_forward(layers, x, pos_emb, vlen, True)


def _mxfp8_stack_stream(layers, x, pos_emb, vlen, win_spec):
    return mxfp8.stack_forward(layers, x, pos_emb, vlen, True, win_spec=win_spec)


def _stack_vlen(layers, x, pos_emb, vlen, backend, fast_ff: bool):
    for layer in layers:
        x = _layer(
            layer,
            x,
            None,
            pos_emb,
            None,
            backend,
            None,
            None,
            vlen,
            vlen,
            fast_ff,
        )
    return x


def _stack_stream(layers, x, pos_emb, vlen, win_spec, backend, fast_ff: bool):
    for layer in layers:
        x = _layer(
            layer,
            x,
            None,
            pos_emb,
            None,
            backend,
            None,
            None,
            vlen,
            vlen,
            fast_ff,
            win_spec,
        )
    return x


def _foreign_hooks(module) -> int:
    """How many forward hooks ``module`` has besides streaming's window hooks and
    layer-0 speaker conditioning hooks."""
    if not (module._forward_hooks or module._forward_pre_hooks):
        return 0  # most modules: checked on every encoder call
    hooks = (*module._forward_hooks.values(), *module._forward_pre_hooks.values())
    return sum(not (is_window_hook(h) or is_speaker_hook(h)) for h in hooks)


def _hooked(module) -> bool:
    return _foreign_hooks(module) > 0


def _bypassed(layer):
    """Modules of ``layer`` that ``_layer`` does not call (their weights are read directly)."""
    called = {layer.self_attn.linear_pos, layer.self_attn.linear_out}
    out = [m for m in layer.self_attn.modules() if m not in called]
    return out + list(layer.conv.modules())


def check(encoder) -> str | None:
    """Why ``encoder`` cannot run its layers compiled, or None if it can."""
    from nemo.collections.asr.modules.conformer_encoder import ConformerEncoder
    from nemo.collections.asr.parts.submodules.conformer_modules import ConformerLayer
    from nemo.collections.asr.parts.submodules.multi_head_attention import (
        RelPositionMultiHeadAttention,
    )

    if type(encoder).forward_internal is not ConformerEncoder.forward_internal:
        return f"{type(encoder).__name__} has its own forward_internal"
    layers = list(getattr(encoder, "layers", ()))
    if not layers:
        return "no conformer layers"
    if getattr(encoder, "reduction_position", None) is not None:
        return "frame-rate reduction inside the stack"
    for i, layer in enumerate(layers):
        if type(layer) is not ConformerLayer:
            return f"layer {i} is {type(layer).__name__}"
        attn = layer.self_attn
        if (
            layer.self_attention_model != "rel_pos"
            or type(attn) is not RelPositionMultiHeadAttention
        ):
            return f"layer {i} attention {layer.self_attention_model}"
        if layer.is_adapter_available():
            return f"layer {i} has adapters"
        why = conv.check(layer.conv)
        if why:
            return f"layer {i} conv: {why}"
        for mod in _bypassed(layer):
            if _hooked(mod):
                return (
                    f"layer {i} {type(mod).__name__} has forward hooks, which the compiled "
                    "layers would skip"
                )
    return None


def _sources(layer) -> list[tuple]:
    """(module, name) of the tensors the derived weights are made from."""
    a, c = layer.self_attn, layer.conv
    mods = (
        a.linear_q,
        a.linear_k,
        a.linear_v,
        c.depthwise_conv,
        c.pointwise_conv1,
        c.pointwise_conv2,
    )
    bn = c.batch_norm
    return [(m, k) for m in mods for k in ("weight", "bias")] + [
        (bn, k) for k in ("weight", "bias", "running_mean", "running_var")
    ]


def _hook_guarded(fn):
    """``fn`` compiled with guards on module hooks, so a hook added later recompiles it."""
    return torch._dynamo.config.patch(skip_nnmodule_hook_guards=False)(
        torch.compile(fn, dynamic=True)
    )


class _FastStack:
    def __init__(
        self,
        encoder,
        backend,
        precision: str = "bf16",
        aoti_runner: aoti.AOTIStackRunner | None = None,
        use_compile: bool = True,
    ):
        self.encoder = encoder
        self.layers = list(encoder.layers)
        self.backend = backend
        self.precision = precision
        self.aoti_runner = aoti_runner
        wrap = _hook_guarded if use_compile else (lambda fn: fn)
        self.compiled_stack = wrap(_stack)
        self.compiled_stack_vlen = wrap(_stack_vlen)
        self.compiled_stack_stream = wrap(_stack_stream)
        self.compiled_layer = wrap(_layer)
        self.compiled_fp8_stack = wrap(_fp8_stack) if precision == "fp8" else None
        self.compiled_fp8_stack_vlen = wrap(_fp8_stack_vlen) if precision == "fp8" else None
        self.compiled_fp8_stack_stream = wrap(_fp8_stack_stream) if precision == "fp8" else None
        self.compiled_mxfp8_stack = wrap(_mxfp8_stack) if precision == "mxfp8" else None
        self.compiled_mxfp8_stack_vlen = wrap(_mxfp8_stack_vlen) if precision == "mxfp8" else None
        self.compiled_mxfp8_stack_stream = (
            wrap(_mxfp8_stack_stream) if precision == "mxfp8" else None
        )
        self._win_cache: dict[tuple, torch.Tensor] = {}
        self.triton_layers_ok = (
            attention.triton is not None and fp8.check_triton_layers(self.layers) is None
        )
        self.modules = [m for layer in self.layers for m in layer.modules()]
        src = [p for layer in self.layers for p in _sources(layer)]
        if precision in ("fp8", "mxfp8") or aoti_runner is not None:
            src.extend(p for layer in self.layers for p in fp8.layer_sources(layer))
        if aoti_runner is not None:
            for layer in self.layers:
                for norm in (
                    layer.norm_feed_forward1,
                    layer.norm_self_att,
                    layer.norm_conv,
                    layer.norm_feed_forward2,
                    layer.norm_out,
                ):
                    src.extend([(norm, "weight"), (norm, "bias")])
                src.extend(
                    [
                        (layer.self_attn, "pos_bias_u"),
                        (layer.self_attn, "pos_bias_v"),
                        (layer.self_attn.linear_pos, "weight"),
                    ]
                )
        self.sources = Sources(src)
        self.in_encoder = 0  # > 0 while the encoder's forward_internal runs
        self.mode = None  # this encoder call's mode, set by the first layer
        self.window = (None, None)  # this encoder call's streaming window (see window_for)
        self.next = 0  # index of the layer the encoder loop calls next
        self.hooks = None
        self.weights = None
        self.aoti_weights = None
        self.disabled = None
        self.layer_hooks = False
        self.fast_ff = False
        self.fp8_ready = False
        self.mxfp8_ready = False
        self.fast_accum_max_k = 0
        self._revalidate()
        self._derive()
        if self.aoti_runner is not None:
            self.aoti_weights = self.weights

    def _hook_counts(self) -> tuple:
        return tuple(_foreign_hooks(m) for m in self.modules)

    def _compute_fp8_ready(self) -> bool:
        return (
            self.precision == "fp8"
            and self.disabled is None
            and self.fast_ff
            and not any(_hooked(m) for m in self.modules)
            and fp8.check(self.encoder) is None
        )

    def _compute_mxfp8_ready(self) -> bool:
        return (
            self.precision == "mxfp8"
            and self.disabled is None
            and self.fast_ff
            and not any(_hooked(m) for m in self.modules)
            and mxfp8.check(self.encoder) is None
        )

    def _revalidate(self):
        self.hooks = self._hook_counts()
        self.disabled = check(self.encoder)
        self.layer_hooks = any(_hooked(layer) for layer in self.layers)
        self.fast_ff = all(
            _is_silu_ff(ff) and not any(_hooked(m) for m in ff.modules())
            for layer in self.layers
            for ff in (layer.feed_forward1, layer.feed_forward2)
        )
        self.fp8_ready = self._compute_fp8_ready()
        self.mxfp8_ready = self._compute_mxfp8_ready()

    @torch.no_grad()
    def _derive(self):
        for layer in self.layers:
            attention.derive(layer.self_attn)
            conv.fold(layer.conv)
        if self.precision == "fp8":
            # Derive FP8 weights whenever the encoder supports FP8, even if a transient
            # forward hook is attached, so removing the hook never resumes stale weights.
            if fp8.check(self.encoder) is None:
                for layer in self.layers:
                    fp8.derive(layer)
                dev = next(self.layers[0].parameters()).device
                _, self.fast_accum_max_k = fp8.probe_rowwise_fp8(dev)
            self.fp8_ready = self._compute_fp8_ready()
        elif self.precision == "mxfp8":
            if mxfp8.check(self.encoder) is None:
                for layer in self.layers:
                    mxfp8.derive(layer)
            self.mxfp8_ready = self._compute_mxfp8_ready()
        self.weights = self.sources.signature()

    def refresh(self):
        """Re-check the encoder and remake the derived weights now."""
        self._revalidate()
        self._derive()
        if self.aoti_runner is not None:
            # Invalidate the baked .pt2 weights after explicit refresh() so the
            # dynamic compiled path reflects any mutated weights immediately.
            self.aoti_weights = None

    def decide(self, cache_last_channel, cache_last_time) -> str | None:
        """'stack', 'layers', or None (NeMo's own forward) for this encoder call."""
        enc = self.encoder
        if (
            enc.training
            or torch.is_grad_enabled()
            or torch.is_autocast_enabled("cuda")
            or cache_last_channel is not None
            or cache_last_time is not None
            or list(enc.att_context_size) != [-1, -1]
            or enc.is_access_enabled(getattr(enc, "model_guid", None))
        ):
            return None
        if self._hook_counts() != self.hooks:
            self._revalidate()
        if self.disabled:
            return None
        if self.sources.signature() != self.weights:
            self._derive()
        return "layers" if self.layer_hooks else "stack"

    def window_for(self, n_frames: int, device) -> tuple:
        """This encoder call's streaming window for ``n_frames`` frames, as ``blocked`` and
        ``reach`` of ``attention.forward`` and ``conv.forward``; (None, None) outside a
        stream."""
        ctx = window_of(self.encoder)
        if ctx is None:
            return None, None
        blocked = ~allowed_attention(n_frames, ctx, device)
        reach = visible_end(n_frames, ctx, device) - torch.arange(n_frames, device=device)
        return blocked, reach

    def window_tensor(self, ctx, device: torch.device) -> torch.Tensor:
        """Cached 4-element int32 tensor ``[left, chunk, right, offset % chunk]`` on ``device``."""
        key = (device, ctx.left, ctx.chunk, ctx.right, ctx.offset % ctx.chunk)
        t = self._win_cache.get(key)
        if t is None:
            if len(self._win_cache) >= 64:
                self._win_cache.clear()
            t = torch.tensor(key[1:], dtype=torch.int32, device=device)
            self._win_cache[key] = t
        return t


def _nemo(layer, *args):
    return type(layer).forward(layer, *args)


def _forward(
    layer,
    x,
    att_mask=None,
    pos_emb=None,
    pad_mask=None,
    cache_last_channel=None,
    cache_last_time=None,
):
    fast = layer._fast_stack
    args = (x, att_mask, pos_emb, pad_mask, cache_last_channel, cache_last_time)
    if fast.in_encoder and layer is fast.layers[0]:
        fast.mode, fast.next = fast.decide(cache_last_channel, cache_last_time), 1
        fast.window = (None, None)
        if fast.mode is not None:
            fast.window = fast.window_for(x.shape[1], x.device)
        if fast.mode == "stack":
            if (
                fast.aoti_runner is not None
                and fast.weights == fast.aoti_weights
                and fast.window == (None, None)
                and not any(_hooked(m) for m in fast.modules)
                and attention._use_triton_flash(fast.backend)
                and fast.aoti_runner.can_run(x, pos_emb)
            ):
                vlen, has_vlen = _valid_lens(x, att_mask, pad_mask)
                if not has_vlen:
                    vlen = torch.full((x.shape[0],), x.shape[1], device=x.device, dtype=torch.int32)
                return fast.aoti_runner(x, pos_emb, vlen)
            if (
                fast.mxfp8_ready
                and fast.compiled_mxfp8_stack is not None
                and fast.window == (None, None)
                and x.is_cuda
                and x.dtype == torch.bfloat16
                and attention._use_triton_flash(fast.backend)
            ):
                return fast.compiled_mxfp8_stack(fast.layers, x, att_mask, pos_emb, pad_mask)
            if (
                fast.fp8_ready
                and fast.compiled_fp8_stack is not None
                and fast.window == (None, None)
                and x.is_cuda
                and x.dtype == torch.bfloat16
                and attention._use_triton_flash(fast.backend)
            ):
                return fast.compiled_fp8_stack(
                    fast.layers, x, att_mask, pos_emb, pad_mask, fast.fast_accum_max_k
                )
            return fast.compiled_stack(
                fast.layers,
                x,
                att_mask,
                pos_emb,
                pad_mask,
                fast.backend,
                *fast.window,
                fast_ff=fast.fast_ff,
            )
    elif fast.in_encoder and fast.next < len(fast.layers) and layer is fast.layers[fast.next]:
        fast.next += 1  # the encoder loop's next layer: the first layer's decision holds
    else:  # called outside the encoder loop: decide for this call alone
        fast.next = len(fast.layers)
        mode = fast.decide(cache_last_channel, cache_last_time)
        if mode is None:
            return _nemo(layer, *args)
        window = fast.window_for(x.shape[1], x.device)
        return fast.compiled_layer(
            layer, x, att_mask, pos_emb, pad_mask, fast.backend, *window, fast_ff=fast.fast_ff
        )
    if fast.mode is None:
        return _nemo(layer, *args)
    if fast.mode == "stack":
        return x  # the first layer already ran this one inside the stack
    return fast.compiled_layer(
        layer, x, att_mask, pos_emb, pad_mask, fast.backend, *fast.window, fast_ff=fast.fast_ff
    )


def install(
    encoder,
    backend=None,
    *,
    precision: str = "bf16",
    aoti_runner: aoti.AOTIStackRunner | None = None,
    use_compile: bool = True,
) -> int:
    """Install the fast encoder stack on ``encoder``'s layers (``check`` first). ``backend``:
    the ``SDPBackend`` to force in the attention (None: PyTorch's choice). ``precision``:
    ``"fp8"`` (dynamic rowwise FP8) or ``"mxfp8"`` (Blackwell SM100+ BlockWise1x32 MXFP8)
    add the quantized stack; any other value (``"bf16"``, ``"fp32"``) runs the layers in
    the weights' own dtype. ``aoti_runner``: optional pre-built AOTInductor ``.pt2`` runner
    for offline calls. ``use_compile``: compile with ``torch.compile(dynamic=True)`` (True)
    or run the folded eager stack directly (False, useful on macOS/Windows CPUs and MPS).
    Returns the number of layers."""
    why = check(encoder)
    if why:
        raise ValueError(f"compiled encoder layers: {why}")
    if use_compile:
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        torch._dynamo.config.accumulated_cache_size_limit = max(
            torch._dynamo.config.accumulated_cache_size_limit, 512
        )
        # Prevent symbolic B == T coincidences from triggering a mid-run recompile.
        torch.fx.experimental._config.use_duck_shape = False
    fast = _FastStack(
        encoder, backend, precision=precision, aoti_runner=aoti_runner, use_compile=use_compile
    )
    for layer in fast.layers:
        layer._fast_stack = fast  # a plain attribute: registers no submodule
        layer.forward = types.MethodType(_forward, layer)

    def forward_internal(
        self,
        audio_signal,
        length,
        cache_last_channel=None,
        cache_last_time=None,
        cache_last_channel_len=None,
        bypass_pre_encode=False,
    ):
        # Mask-free fast path (offline and buffered streaming): when the Triton stack
        # that works from valid lengths applies, the (B, T, T) att_mask, (B, T) pad_mask,
        # (T, T) blocked and (T,) reach are never built, and NeMo's per-layer loop (whose
        # later layers would only return the first layer's result) is not entered.
        ctx = window_of(self)
        if (
            cache_last_channel is None
            and cache_last_time is None
            and not bypass_pre_encode
            and fast.triton_layers_ok
            and self.out_proj is None
            and self.reduction_position is None
            and not isinstance(self.pre_encode, torch.nn.Linear)
            and audio_signal.is_cuda
            and audio_signal.dtype == torch.bfloat16
            and attention._use_triton_flash(fast.backend)
            and not _hooked(self.pre_encode)
            and not _hooked(self.pos_enc)
            and fast.decide(None, None) == "stack"
            and not any(_hooked(m) for m in fast.modules)
        ):
            fast.mode = "stack"
            if length is None:
                length = audio_signal.new_full(
                    (audio_signal.size(0),),
                    audio_signal.size(-1),
                    dtype=torch.int64,
                )
            x, length = self.pre_encode(x=audio_signal.transpose(1, 2), lengths=length)
            length = length.to(torch.int64)
            x, pos_emb = self.pos_enc(x=x, cache_len=0)
            speaker_cond = speaker_of(self)
            if speaker_cond is not None:
                x = apply_speaker(speaker_cond, x)
            vlen = length.clamp(0, x.shape[1]).to(torch.int32)
            if ctx is None:
                if (
                    fast.aoti_runner is not None
                    and fast.weights == fast.aoti_weights
                    and fast.aoti_runner.can_run(x, pos_emb)
                ):
                    x = fast.aoti_runner(x, pos_emb, vlen)
                elif fast.mxfp8_ready and fast.compiled_mxfp8_stack_vlen is not None:
                    x = fast.compiled_mxfp8_stack_vlen(fast.layers, x, pos_emb, vlen)
                elif fast.fp8_ready and fast.compiled_fp8_stack_vlen is not None:
                    x = fast.compiled_fp8_stack_vlen(
                        fast.layers, x, pos_emb, vlen, fast.fast_accum_max_k
                    )
                else:
                    x = fast.compiled_stack_vlen(
                        fast.layers, x, pos_emb, vlen, fast.backend, fast.fast_ff
                    )
            else:
                win_spec = fast.window_tensor(ctx, x.device)
                if fast.mxfp8_ready and fast.compiled_mxfp8_stack_stream is not None:
                    x = fast.compiled_mxfp8_stack_stream(fast.layers, x, pos_emb, vlen, win_spec)
                elif fast.fp8_ready and fast.compiled_fp8_stack_stream is not None:
                    x = fast.compiled_fp8_stack_stream(
                        fast.layers, x, pos_emb, vlen, win_spec, fast.fast_accum_max_k
                    )
                else:
                    x = fast.compiled_stack_stream(
                        fast.layers, x, pos_emb, vlen, win_spec, fast.backend, fast.fast_ff
                    )
            return x.transpose(1, 2), length

        fast.in_encoder += 1
        try:
            return type(self).forward_internal(
                self,
                audio_signal,
                length,
                cache_last_channel=cache_last_channel,
                cache_last_time=cache_last_time,
                cache_last_channel_len=cache_last_channel_len,
                bypass_pre_encode=bypass_pre_encode,
            )
        finally:
            fast.in_encoder -= 1

    encoder.forward_internal = types.MethodType(forward_internal, encoder)
    encoder._fast_stack = fast
    return len(fast.layers)
