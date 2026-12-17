"""NeMo's ``dw_striding`` subsampling (non-causal, three stride-2 stages) as custom Triton
kernels in NHWC layout.

Kernel A computes conv1 (via BF16 Tensor Cores) -> bias -> mask -> ReLU -> depthwise conv
-> mask and writes coalesced NHWC ``(B, T2, F2, C)``; Kernel B does the same for stage 2
with coalesced channel loads; the two 1x1 convs run as coalesced NHWC Triton GEMMs with
fused bias + ReLU; Kernel C masks and lays out ``(B, T3, C*F3)``; and the output linear's
rows are rounded up to a multiple of ``out_bucket`` so cuBLAS sees a few pre-warmed shapes.

Inference in bfloat16 only. Importing this module does not require Triton: without it,
``check`` says why the kernels cannot run.
"""

from __future__ import annotations

import torch

from haas_asr.fast._util import NO_TRITON, has_hooks
from haas_asr.fast.weights import Sources

try:
    import triton
    import triton.language as tl
except ImportError:  # no CUDA build of PyTorch (e.g. macOS): ``check`` says why
    triton = tl = None

if triton is not None:

    @triton.jit(do_not_specialize=("sxb", "sxt", "T2"))
    def _stage_a_tc_nhwc(
        x_ptr,
        sxb,
        sxt,
        sxf,
        len_ptr,
        w1_pad_ptr,
        b1_ptr,
        wd_ptr,
        bd_ptr,
        y_ptr,
        T2,
        C: tl.constexpr,
        F0: tl.constexpr,
        F1: tl.constexpr,
        F2: tl.constexpr,
        BT: tl.constexpr,
        BC: tl.constexpr,
    ):
        """x (B, T0, F0) -> y = mask2(dw1(mask1(relu(mask1(conv1(mask0(x)) + b1)))) + bd)
        as coalesced NHWC (B, T2, F2, C)."""
        P: tl.constexpr = BT * F2
        n_tb = tl.cdiv(T2, BT)
        b = tl.program_id(0) // n_tb
        tb = tl.program_id(0) % n_tb
        len0 = tl.load(len_ptr + b)
        len1 = tl.where(len0 > 0, (len0 - 1) // 2 + 1, 0)
        len2 = tl.where(len1 > 0, (len1 - 1) // 2 + 1, 0)
        p = tl.arange(0, P)
        t2 = tb * BT + p // F2
        f2 = p % F2
        c = tl.program_id(1) * BC + tl.arange(0, BC)
        k = tl.arange(0, 16)
        w1_pad = tl.load(w1_pad_ptr + k[:, None] * C + c[None, :])  # (16, BC) bf16
        b1 = tl.load(b1_ptr + c).to(tl.float32)[None, :]
        acc2 = tl.zeros([P, BC], tl.float32) + tl.load(bd_ptr + c).to(tl.float32)[None, :]
        xb = x_ptr + b.to(tl.int64) * sxb
        kh1_off = k // 3
        kw1_off = k % 3
        k_valid = k < 9
        for kh2 in tl.static_range(3):
            t1 = 2 * t2 - 1 + kh2
            for kw2 in tl.static_range(3):
                f1 = 2 * f2 - 1 + kw2
                valid1 = (t1 >= 0) & (t1 < len1) & (f1 >= 0) & (f1 < F1)
                t0 = (2 * t1 - 1)[:, None] + kh1_off[None, :]
                f0 = (2 * f1 - 1)[:, None] + kw1_off[None, :]
                m0 = k_valid[None, :] & (t0 >= 0) & (t0 < len0) & (f0 >= 0) & (f0 < F0)
                x_patch = tl.load(xb + t0 * sxt + f0 * sxf, mask=m0, other=0.0).to(tl.bfloat16)
                acc1 = tl.dot(x_patch, w1_pad, out_dtype=tl.float32)
                v = acc1.to(tl.bfloat16).to(tl.float32) + b1
                v = tl.maximum(v.to(tl.bfloat16).to(tl.float32), 0.0)
                v = tl.where(valid1[:, None], v, 0.0)
                wd = tl.load(wd_ptr + (kh2 * 3 + kw2) * C + c).to(tl.float32)
                acc2 = tl.fma(v, wd[None, :], acc2)
        out = tl.where((t2 < len2)[:, None], acc2, 0.0).to(tl.bfloat16)
        off = b.to(tl.int64) * (T2 * F2 * C) + (t2 * F2 + f2).to(tl.int64)[:, None] * C + c[None, :]
        tl.store(y_ptr + off, out, mask=(t2 < T2)[:, None])

    @triton.jit(do_not_specialize=("M",))
    def _pw_relu_nhwc(
        x_ptr,
        w_ptr,
        b_ptr,
        y_ptr,
        M,
        C: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        """Coalesced NHWC 1x1 conv + bias + ReLU: (M, C) @ (C, C) + b -> relu -> (M, C)."""
        m = tl.program_id(0) * BM + tl.arange(0, BM)
        n = tl.program_id(1) * BN + tl.arange(0, BN)
        mm = m < M
        acc = tl.zeros([BM, BN], tl.float32)
        for k0 in range(0, C, BK):
            k = k0 + tl.arange(0, BK)
            a = tl.load(
                x_ptr + m.to(tl.int64)[:, None] * C + k[None, :], mask=mm[:, None], other=0.0
            )
            b = tl.load(w_ptr + k[:, None] * C + n[None, :])
            acc = tl.dot(a, b, acc)
        bias = tl.load(b_ptr + n).to(tl.float32)[None, :]
        out = tl.maximum((acc.to(tl.bfloat16).to(tl.float32) + bias).to(tl.bfloat16), 0.0)
        tl.store(y_ptr + m.to(tl.int64)[:, None] * C + n[None, :], out, mask=mm[:, None])

    @triton.jit(do_not_specialize=("Tin", "Tout"))
    def _stage_b_nhwc(
        u_ptr,
        len_ptr,
        wd_ptr,
        bd_ptr,
        z_ptr,
        Tin,
        Tout,
        shift: tl.constexpr,
        C: tl.constexpr,
        Fin: tl.constexpr,
        Fout: tl.constexpr,
        BC: tl.constexpr,
    ):
        """u = relu(pw1(y) + bp1) as (B, Tin, Fin, C) ->
        z = mask_out(dw2(mask_in(u)) + bd2) as (B, Tout, Fout, C).

        Processes 1 output frame x Fout x BC per block to keep register pressure low."""
        b = tl.program_id(0) // Tout
        to = tl.program_id(0) % Tout
        c = tl.program_id(1) * BC + tl.arange(0, BC)
        lin = tl.load(len_ptr + b)
        for _ in tl.static_range(shift):
            lin = tl.where(lin > 0, (lin - 1) // 2 + 1, 0)
        lout = tl.where(lin > 0, (lin - 1) // 2 + 1, 0)
        fo = tl.arange(0, Fout)
        out_off = (
            b.to(tl.int64) * (Tout * Fout * C)
            + (to * Fout + fo).to(tl.int64)[:, None] * C
            + c[None, :]
        )
        if to >= lout:
            tl.store(z_ptr + out_off, tl.zeros([Fout, BC], dtype=tl.bfloat16))
            return
        acc = tl.zeros([Fout, BC], tl.float32) + tl.load(bd_ptr + c).to(tl.float32)[None, :]
        ub = u_ptr + b.to(tl.int64) * (Tin * Fin * C)
        for kh in tl.static_range(3):
            ti = 2 * to - 1 + kh
            if (ti >= 0) & (ti < lin):
                row_base = ub + (ti * Fin).to(tl.int64) * C
                for kw in tl.static_range(3):
                    fi = 2 * fo - 1 + kw
                    valid = (fi >= 0) & (fi < Fin)
                    v = tl.load(
                        row_base + fi.to(tl.int64)[:, None] * C + c[None, :],
                        mask=valid[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    wd = tl.load(wd_ptr + (kh * 3 + kw) * C + c).to(tl.float32)
                    acc = tl.fma(v, wd[None, :], acc)
        tl.store(z_ptr + out_off, acc.to(tl.bfloat16))

    @triton.jit(do_not_specialize=("T",))
    def _stage_c_nhwc(
        u_ptr,
        len_ptr,
        o_ptr,
        T,
        shift: tl.constexpr,
        C: tl.constexpr,
        F: tl.constexpr,
        BT: tl.constexpr,
        BC: tl.constexpr,
    ):
        """u = relu(pw2(z) + bp2) as (B, T, F, C) -> mask(u) laid out as (B, T, C*F),
        matching NeMo's x.transpose(1, 2).reshape(b, t, -1)."""
        P: tl.constexpr = BT * F
        n_tb = tl.cdiv(T, BT)
        b = tl.program_id(0) // n_tb
        tb = tl.program_id(0) % n_tb
        ln = tl.load(len_ptr + b)
        for _ in tl.static_range(shift):
            ln = tl.where(ln > 0, (ln - 1) // 2 + 1, 0)
        p = tl.arange(0, P)
        t = tb * BT + p // F
        f = p % F
        c = tl.program_id(1) * BC + tl.arange(0, BC)
        inb = (t < T)[:, None]
        ubase = u_ptr + b.to(tl.int64) * (T * F * C)
        v = tl.load(ubase + (t * F + f).to(tl.int64)[:, None] * C + c[None, :], mask=inb, other=0.0)
        v = tl.where((t < ln)[:, None], v, 0.0).to(tl.bfloat16)
        off = b.to(tl.int64) * (T * C * F) + (t * (C * F) + f)[:, None] + (c * F)[None, :]
        tl.store(o_ptr + off, v, mask=inb)


# kernel tiles (rows of output frames x channels)
BT_A, BC_A, NW_A = 1, 128, 4
BC_B = 128
BT_C, BC_C = 8, 128
PW_TILE = 128  # _pw_relu_nhwc: rows and output channels per program; C must be a multiple


def _out_len(n: int) -> int:
    return (n - 1) // 2 + 1  # kernel 3, stride 2, padding 1


def check(pre) -> str | None:
    """Why ``pre`` (an encoder's ``pre_encode``) cannot run as these kernels, or None."""
    if triton is None:
        return NO_TRITON
    if getattr(pre, "_subsampling", None) != "dw_striding" or getattr(pre, "is_causal", True):
        kind = getattr(pre, "_subsampling", type(pre).__name__)
        return f"subsampling {kind} (non-causal dw_striding only)"
    conv = pre.conv
    if not pre.conv2d_subsampling or len(conv) != 8:
        return "not three stride-2 stages (8x)"
    mods = list(conv)
    if not all(isinstance(mods[i], torch.nn.ReLU) for i in (1, 4, 7)):
        return "activation is not ReLU"
    for i in (3, 6):
        m = mods[i]
        if not (
            m.kernel_size == (1, 1) and m.stride == (1, 1) and m.groups == 1 and m.bias is not None
        ):
            return f"conv {i} is not a 1x1 conv with bias"
    for i in (0, 2, 5):
        m = mods[i]
        if not (
            m.kernel_size == (3, 3)
            and m.stride == (2, 2)
            and m.padding == (1, 1)
            and m.bias is not None
        ):
            return f"conv {i} is not 3x3 stride 2 padding 1 with bias"
    if mods[0].in_channels != 1 or not (mods[2].groups == mods[2].in_channels == mods[5].groups):
        return "unexpected channel layout"
    C = mods[0].out_channels
    if C % PW_TILE or C % max(BC_A, BC_B, BC_C):
        return f"{C} channels (a multiple of {PW_TILE} needed)"
    # stage A needs bt_a * f2 >= 16 power of two for tl.dot; stage B needs power-of-two f3;
    # stage C needs BT_C * f3 power of two >= 16
    f2 = _out_len(_out_len(pre._feat_in))
    f3 = _out_len(f2)
    bt_a = max(BT_A, 16 // f2) if f2 > 0 else BT_A
    blocks = (bt_a * f2, BT_C * f3)
    if f3 < 1 or (f3 & (f3 - 1)) or any(b < 16 or (b & (b - 1)) for b in blocks):
        return (
            f"{pre._feat_in} input features (the kernels' frame x frequency blocks {blocks} "
            f"must be powers of two >= 16 and f3={f3} a power of two)"
        )
    if has_hooks(pre.modules()):
        return "forward hooks on the subsampling, which the kernels would skip"
    return None


class FusedDwStriding:
    """``ConvSubsampling.forward`` as NHWC Triton kernels; holds derived weight layouts."""

    def __init__(self, pre, out_bucket: int = 1024):
        why = check(pre)
        if why:
            raise ValueError(f"fused subsampling: {why}")
        self.pre = pre
        self.C = pre.conv[0].out_channels
        self.out_bucket = out_bucket
        convs = [m for m in pre.conv if isinstance(m, torch.nn.Conv2d)]
        self.sources = Sources(
            [(m, k) for m in convs for k in ("weight", "bias")]
            + [(pre.out, "weight"), (pre.out, "bias")]
        )
        self._derive()

    @torch.no_grad()
    def _derive(self):
        """The weights in the kernels' layouts, remade when the module's weights change."""
        mods = list(self.pre.conv)
        C = self.C
        w1 = mods[0].weight.reshape(C, 9).t().contiguous()
        self.w1_pad = torch.zeros(16, C, dtype=w1.dtype, device=w1.device)
        self.w1_pad[:9] = w1
        self.b1 = mods[0].bias.contiguous()
        self.wd1_t = mods[2].weight.reshape(C, 9).t().contiguous()
        self.bd1 = mods[2].bias.contiguous()
        self.pw1_wt = mods[3].weight.reshape(C, C).t().contiguous()
        self.pw1_b = mods[3].bias.contiguous()
        self.wd2_t = mods[5].weight.reshape(C, 9).t().contiguous()
        self.bd2 = mods[5].bias.contiguous()
        self.pw2_wt = mods[6].weight.reshape(C, C).t().contiguous()
        self.pw2_b = mods[6].bias.contiguous()
        self.signature = self.sources.signature()

    def refresh(self):
        """Remake the derived weights now."""
        self._derive()

    def applies(self, x: torch.Tensor) -> bool:
        if (
            self.pre.training
            or torch.is_grad_enabled()
            or not x.is_cuda
            or x.dtype != torch.bfloat16
        ):
            return False
        B, T0, F0 = x.shape
        # guard against huge intermediate tensors
        if B * self.C * _out_len(_out_len(T0)) * _out_len(_out_len(F0)) >= 2**31:
            return False
        if has_hooks(self.pre.conv):
            return False  # a hook added since install: the kernels would skip it
        if self.sources.signature() != self.signature:
            self._derive()
        return self.w1_pad.dtype == torch.bfloat16 and self.w1_pad.device == x.device

    def _pw_relu(self, x: torch.Tensor, wt: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        M = x.numel() // self.C
        u = torch.empty_like(x)
        _pw_relu_nhwc[(triton.cdiv(M, PW_TILE), self.C // PW_TILE)](
            x, wt, b, u, M, C=self.C, BM=PW_TILE, BN=PW_TILE, BK=64, num_warps=8, num_stages=3
        )
        return u

    def warm(self, max_rows: int) -> int:
        """Run the output linear once per row bucket up to ``max_rows`` (cuBLAS's
        per-shape setup, done now); returns how many shapes."""
        if not self.out_bucket:
            return 0
        lin = self.pre.out
        n = 0
        with torch.inference_mode():
            for r in range(self.out_bucket, max_rows + self.out_bucket, self.out_bucket):
                lin(
                    torch.zeros(
                        r, lin.in_features, dtype=lin.weight.dtype, device=lin.weight.device
                    )
                )
                n += 1
        return n

    def __call__(self, x: torch.Tensor, lengths: torch.Tensor):
        B, T0, F0 = x.shape
        C = self.C
        x = x.contiguous()
        ln = lengths.to(torch.int64).contiguous()
        T1, F1 = _out_len(T0), _out_len(F0)
        T2, F2 = _out_len(T1), _out_len(F1)
        T3, F3 = _out_len(T2), _out_len(F2)
        bt_a = max(BT_A, 16 // F2)
        y = torch.empty(B, T2, F2, C, dtype=x.dtype, device=x.device)
        _stage_a_tc_nhwc[(B * triton.cdiv(T2, bt_a), C // BC_A)](
            x,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            ln,
            self.w1_pad,
            self.b1,
            self.wd1_t,
            self.bd1,
            y,
            T2,
            C=C,
            F0=F0,
            F1=F1,
            F2=F2,
            BT=bt_a,
            BC=BC_A,
            num_warps=NW_A,
            num_stages=1,
        )
        u = self._pw_relu(y, self.pw1_wt, self.pw1_b)
        z = torch.empty(B, T3, F3, C, dtype=x.dtype, device=x.device)
        _stage_b_nhwc[(B * T3, C // BC_B)](
            u,
            ln,
            self.wd2_t,
            self.bd2,
            z,
            T2,
            T3,
            shift=2,
            C=C,
            Fin=F2,
            Fout=F3,
            BC=BC_B,
            num_warps=4,
        )
        u = self._pw_relu(z, self.pw2_wt, self.pw2_b)
        rows = B * T3
        padded = -(-rows // self.out_bucket) * self.out_bucket if self.out_bucket else rows
        obuf = torch.empty(padded, C * F3, dtype=x.dtype, device=x.device)
        if padded > rows:
            obuf[rows:].zero_()
        o = obuf[:rows].view(B, T3, C * F3)
        _stage_c_nhwc[(B * triton.cdiv(T3, BT_C), C // BC_C)](
            u, ln, o, T3, shift=3, C=C, F=F3, BT=BT_C, BC=BC_C, num_warps=4
        )
        out_len = ln
        for _ in range(3):
            out_len = (out_len - 1) // 2 + 1
        if padded > rows:
            return self.pre.out(obuf)[:rows].view(B, T3, -1), out_len
        return self.pre.out(o), out_len


def install(pre, out_bucket: int = 1024) -> FusedDwStriding:
    """Route ``pre.forward`` (the encoder calls ``pre_encode(x=..., lengths=...)``) through
    the kernels whenever ``FusedDwStriding.applies``; NeMo's forward otherwise."""
    fused = FusedDwStriding(pre, out_bucket)

    def forward(x, lengths):
        if fused.applies(x):
            return fused(x, lengths)
        return type(pre).forward(pre, x, lengths)

    pre.forward = forward
    pre._fused = fused
    return fused
