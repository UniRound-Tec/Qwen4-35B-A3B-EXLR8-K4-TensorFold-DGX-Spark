"""The NVFP4 / EXLR8 checkpoint's bf16 linears on a row-invariant Triton matmul, TP2-sharded HC readout, cuBLAS prefill, and 4-bit draft quantizer."""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

HAS_TRITON = True
try:
    import triton
    import triton.language as tl
except ModuleNotFoundError:
    HAS_TRITON = False

BN = 64
BK = 64                     # the K block a program reads a step (the split keeps slices whole blocks)
GS = 32                     # the MLX group size this module's quantize4 emits

ACTIVE_B16: dict[str, bool] = {
    "hcfuse": os.environ.get("TF_QWEN_B16_HCFUSE", "1") != "0",
    "hc_fp8": os.environ.get("TF_QWEN_HC_FP8", "1") != "0",
    "hc_tp_shard": os.environ.get("TF_QWEN_HC_TP_SHARD", "0") != "0",
    "cublas_prefill": os.environ.get("TF_QWEN_B16_CUBLAS_PREFILL", "1") != "0",
}


@dataclass
class HC_FP8:
    """Group-64 BF16-scaled FP8 E4M3 copy of an HC matrix [npad, k] (NRMSE ~2.3%, 2x lower DRAM reads)."""

    w8: torch.Tensor          # [npad, k] float8_e4m3fn
    ws: torch.Tensor          # [npad, k // 64] bfloat16
    n: int
    npad: int
    k: int

    def nbytes(self) -> int:
        return self.w8.numel() + self.ws.numel() * 2


def make_hc_fp8(src: "B16 | _Routed") -> HC_FP8:
    w = src.weight
    n, k = int(w.shape[0]), int(w.shape[1])
    npad = -(-n // BN) * BN
    padded = torch.zeros((npad, k), dtype=torch.float32, device=w.device)
    padded[:n] = w.float()
    wf = padded.view(npad, k // BK, BK)
    top = wf.abs().amax(dim=-1)
    s_f32 = torch.where(top > 0, top / 448.0, torch.ones_like(top))
    ws = s_f32.to(torch.bfloat16)
    low = ws.float() < s_f32
    ws = torch.where(low, (ws.view(torch.int16) + 1).view(torch.bfloat16), ws).contiguous()
    w8 = (wf / ws.float().unsqueeze(-1)).reshape(npad, k).to(torch.float8_e4m3fn).contiguous()
    return HC_FP8(w8=w8, ws=ws, n=n, npad=npad, k=k)


@dataclass
class B16:
    """A BF16 matrix [n, k] as the checkpoint stores it."""

    weight: torch.Tensor      # [n, k] bf16, contiguous
    n: int
    k: int

    def nbytes(self) -> int:
        return self.weight.numel() * self.weight.element_size()


def make_b16(weight: torch.Tensor) -> B16:
    w = weight.to(torch.bfloat16).contiguous()
    return B16(w, int(w.shape[0]), int(w.shape[1]))


def split_k(n: int, k: int, target: int = 160, bk: int = BK) -> int:
    """K slices by the weight's shape alone: a power of two with whole BK blocks a slice."""

    tiles = -(-n // BN)
    blocks = k // bk
    sk = 1
    while sk < 32 and tiles * sk < target and blocks % (sk * 2) == 0 and blocks // (sk * 2) >= 1:
        sk *= 2
    return sk


if HAS_TRITON:
    @triton.jit
    def _bsig(x):
        return (1.0 / (1.0 + tl.exp(-x))).to(tl.bfloat16).to(tl.float32)

    @triton.jit
    def _bsilu_hc(x):
        return (x / (1.0 + tl.exp(-x))).to(tl.bfloat16).to(tl.float32)

    @triton.jit
    def _b16mm(X, W, OUT, PART, M, x_stride,
               N: tl.constexpr, K: tl.constexpr, SK: tl.constexpr, BM: tl.constexpr,
               BLOCK_N: tl.constexpr, BK: tl.constexpr, F32: tl.constexpr):
        """x [M, K] @ W.T -> [M, N]: K in BK steps in order, a tensor-core dot each, fp32 accumulators."""

        pid_n = tl.program_id(1)
        pid_s = tl.program_id(2)
        rm = tl.program_id(0) * BM + tl.arange(0, BM)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BK)
        m_ok = rm < M
        n_ok = rn < N
        KS: tl.constexpr = K // SK
        NB: tl.constexpr = KS // BK               # whole BK blocks a slice (split_k picks SK for that)
        acc = tl.zeros((BM, BLOCK_N), dtype=tl.float32)
        for i in range(NB):
            k0 = (pid_s * NB + i) * BK
            x = tl.load(X + rm[:, None] * x_stride + (k0 + rk)[None, :], mask=m_ok[:, None], other=0.0)
            w = tl.load(W + rn[:, None] * K + (k0 + rk)[None, :], mask=n_ok[:, None], other=0.0)
            acc = tl.dot(x, tl.trans(w), acc)
        out_mask = m_ok[:, None] & n_ok[None, :]
        if SK == 1:
            tl.store(OUT + rm[:, None] * N + rn[None, :], acc if F32 else acc.to(tl.bfloat16), mask=out_mask)
        else:
            tl.store(PART + (pid_s * M + rm[:, None]) * N + rn[None, :], acc, mask=out_mask)

    @triton.jit
    def _reduce(PART, OUT, total, SK: tl.constexpr, BLOCK: tl.constexpr, F32: tl.constexpr):
        """The K slices summed in slice order, one fp32 add a slice, in one launch for either output face."""

        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ok = offs < total
        acc = tl.load(PART + offs, mask=ok, other=0.0)
        for s in tl.static_range(1, SK):
            acc = acc + tl.load(PART + s * total + offs, mask=ok, other=0.0)
        tl.store(OUT + offs, acc if F32 else acc.to(tl.bfloat16), mask=ok)

    @triton.jit
    def _b16_hcdown(H, PSS, SCALE, NORMED, W, PART, M, h_stride, eps,
                    N: tl.constexpr, K: tl.constexpr, D: tl.constexpr, S: tl.constexpr,
                    NC: tl.constexpr, SK: tl.constexpr, BM: tl.constexpr,
                    BLOCK_N: tl.constexpr, BK: tl.constexpr):
        """Fused hc_normed + split-K down matmul (KS = K // SK divides D, so each slice sits inside one stream).
        pid_n == 0 also stores normed [M, K] bf16 for the up+mix kernel; bit-identical to hc_normed + _b16mm."""

        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_s = tl.program_id(2)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BK)
        m_ok = rm < M
        n_ok = rn < N
        KS: tl.constexpr = K // SK
        NB: tl.constexpr = KS // BK
        SLICE_PER_STREAM: tl.constexpr = D // KS
        stream = pid_s // SLICE_PER_STREAM

        total = tl.zeros((BM,), dtype=tl.float32)
        for c in range(NC):
            total += tl.load(PSS + (rm * NC + c) * S + stream, mask=m_ok, other=0.0)
        rinv = 1.0 / tl.sqrt(total / D + eps)

        acc = tl.zeros((BM, BLOCK_N), dtype=tl.float32)
        for i in range(NB):
            k0 = (pid_s * NB + i) * BK
            hv = tl.load(H + rm[:, None] * h_stride + (k0 + rk)[None, :], mask=m_ok[:, None], other=0.0).to(tl.float32)
            sc = tl.load(SCALE + (k0 + rk)).to(tl.float32)
            x = (hv * rinv[:, None] * sc[None, :]).to(tl.bfloat16)
            if pid_n == 0:
                tl.store(NORMED + rm[:, None] * K + (k0 + rk)[None, :], x, mask=m_ok[:, None])
            w = tl.load(W + rn[:, None] * K + (k0 + rk)[None, :], mask=n_ok[:, None], other=0.0)
            acc = tl.dot(x, tl.trans(w), acc)
        tl.store(PART + (pid_s * M + rm[:, None]) * N + rn[None, :], acc, mask=m_ok[:, None] & n_ok[None, :])

    @triton.jit
    def _b16_hcdown_tp(H, PSS, SCALE_TP, NORMED_TP, W_TP, PART, M, h_stride, h_col_off, stream_base, eps,
                       N: tl.constexpr, K_LOC: tl.constexpr, D: tl.constexpr, S_TOT: tl.constexpr,
                       NC: tl.constexpr, SK_LOC: tl.constexpr, BM: tl.constexpr,
                       BLOCK_N: tl.constexpr, BK: tl.constexpr):
        """TP2-sharded fused hc_normed + split-K down matmul on this rank's 2 streams (K_LOC = 5120)."""

        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_s = tl.program_id(2)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BK)
        m_ok = rm < M
        n_ok = rn < N
        KS: tl.constexpr = K_LOC // SK_LOC
        NB: tl.constexpr = KS // BK
        SLICE_PER_STREAM: tl.constexpr = D // KS
        ls = pid_s // SLICE_PER_STREAM
        gs = stream_base + ls

        total = tl.zeros((BM,), dtype=tl.float32)
        for c in range(NC):
            total += tl.load(PSS + (rm * NC + c) * S_TOT + gs, mask=m_ok, other=0.0)
        rinv = 1.0 / tl.sqrt(total / D + eps)

        acc = tl.zeros((BM, BLOCK_N), dtype=tl.float32)
        for i in range(NB):
            k0 = (pid_s * NB + i) * BK
            hv = tl.load(H + rm[:, None] * h_stride + h_col_off + (k0 + rk)[None, :], mask=m_ok[:, None], other=0.0).to(tl.float32)
            sc = tl.load(SCALE_TP + (k0 + rk)).to(tl.float32)
            x = (hv * rinv[:, None] * sc[None, :]).to(tl.bfloat16)
            if pid_n == 0:
                tl.store(NORMED_TP + rm[:, None] * K_LOC + (k0 + rk)[None, :], x, mask=m_ok[:, None])
            w = tl.load(W_TP + rn[:, None] * K_LOC + (k0 + rk)[None, :], mask=n_ok[:, None], other=0.0)
            acc = tl.dot(x, tl.trans(w), acc)
        tl.store(PART + (pid_s * M + rm[:, None]) * N + rn[None, :], acc, mask=m_ok[:, None] & n_ok[None, :])

    @triton.jit
    def _b16_hcup_tp(ACT, W_TP, NORMED_TP, UP_PART, M, act_stride,
                     D: tl.constexpr, K: tl.constexpr, S_LOC: tl.constexpr,
                     BM: tl.constexpr, DB: tl.constexpr, BK: tl.constexpr):
        """TP2-sharded hc.up [S_LOC * D, K] + gate multiply on this rank's 2 streams (DB=32 -> 80 CTAs across 48 SMs)."""

        pid_m = tl.program_id(0)
        pid_d = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        m_ok = rm < M
        rk = tl.arange(0, BK)
        d_off = pid_d * DB + tl.arange(0, DB)

        for ls in tl.static_range(S_LOC):
            rn = ls * D + d_off
            acc = tl.zeros((BM, DB), dtype=tl.float32)
            for k0 in range(0, K, BK):
                a = tl.load(ACT + rm[:, None] * act_stride + (k0 + rk)[None, :], mask=m_ok[:, None], other=0.0)
                w = tl.load(W_TP + rn[:, None] * K + (k0 + rk)[None, :])
                acc = tl.dot(a, tl.trans(w), acc)
            u = acc.to(tl.bfloat16).to(tl.float32)
            n = tl.load(NORMED_TP + rm[:, None] * (S_LOC * D) + ls * D + d_off[None, :], mask=m_ok[:, None], other=0.0).to(tl.float32)
            term = (_bsig(u) * n).to(tl.bfloat16)
            tl.store(UP_PART + (rm[:, None] * S_LOC + ls) * D + d_off[None, :], term, mask=m_ok[:, None])

    @triton.jit
    def _b16_hcmix_tp(UP_ALL, MIXED, XS, M, D: tl.constexpr, BLOCK: tl.constexpr):
        """Exact bit-identical 4-stream average + 32-group sums from gathered UP_ALL [2, M, 2, D] bf16."""

        r = tl.program_id(0)
        cb = tl.program_id(1)
        d = cb * BLOCK + tl.arange(0, BLOCK)
        rank_stride = M * 2 * D
        row_stride = 2 * D
        t0 = tl.load(UP_ALL + 0 * rank_stride + r * row_stride + 0 * D + d).to(tl.float32)
        t1 = tl.load(UP_ALL + 0 * rank_stride + r * row_stride + 1 * D + d).to(tl.float32)
        t2 = tl.load(UP_ALL + 1 * rank_stride + r * row_stride + 0 * D + d).to(tl.float32)
        t3 = tl.load(UP_ALL + 1 * rank_stride + r * row_stride + 1 * D + d).to(tl.float32)
        total = ((t0 + t1) + t2) + t3
        m_val = (total * 0.25).to(tl.bfloat16)
        tl.store(MIXED + r * D + d, m_val)
        sums = tl.sum(tl.reshape(m_val.to(tl.float32), (BLOCK // 32, 32)), axis=1)
        gi = tl.arange(0, BLOCK // 32)
        tl.store(XS + r * (D // 32) + cb * (BLOCK // 32) + gi, sums)

    @triton.jit
    def _b16_hcupmix(ACT, W, NORMED, MIXED, XS, M, act_stride,
                     D: tl.constexpr, K: tl.constexpr, S: tl.constexpr,
                     BM: tl.constexpr, DB: tl.constexpr, BK: tl.constexpr):
        """Fused hc.up [S*D, K] + hc_mix [M, D] + 32-group sums in one launch (DB=64).
        Bit-identical to _b16mm(SK=1, bf16) + glue._hc_mix."""

        pid_m = tl.program_id(0)
        pid_d = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        m_ok = rm < M
        rk = tl.arange(0, BK)
        d_off = pid_d * DB + tl.arange(0, DB)

        total = tl.zeros((BM, DB), dtype=tl.float32)
        for s in tl.static_range(S):
            rn = s * D + d_off
            acc = tl.zeros((BM, DB), dtype=tl.float32)
            for k0 in range(0, K, BK):
                a = tl.load(ACT + rm[:, None] * act_stride + (k0 + rk)[None, :], mask=m_ok[:, None], other=0.0)
                w = tl.load(W + rn[:, None] * K + (k0 + rk)[None, :])
                acc = tl.dot(a, tl.trans(w), acc)
            u = acc.to(tl.bfloat16).to(tl.float32)
            n = tl.load(NORMED + rm[:, None] * (S * D) + s * D + d_off[None, :], mask=m_ok[:, None], other=0.0).to(tl.float32)
            total += (_bsig(u) * n).to(tl.bfloat16).to(tl.float32)

        m_val = (total / S).to(tl.bfloat16)
        tl.store(MIXED + rm[:, None] * D + d_off[None, :], m_val, mask=m_ok[:, None])
        mf = tl.where(m_ok[:, None], m_val.to(tl.float32), 0.0)
        sums = tl.sum(tl.reshape(mf, (BM, DB // 32, 32)), axis=2)
        gi = tl.arange(0, DB // 32)
        tl.store(XS + rm[:, None] * (D // 32) + pid_d * (DB // 32) + gi[None, :], sums, mask=m_ok[:, None])

    @triton.jit
    def _fp8_hcdown(H, PSS, SCALE, NORMED, W8, WS, PART, M, h_stride, eps,
                    N: tl.constexpr, K: tl.constexpr, D: tl.constexpr, S: tl.constexpr,
                    NC: tl.constexpr, SK: tl.constexpr, BM: tl.constexpr,
                    BLOCK_N: tl.constexpr, BK: tl.constexpr):
        """Fused hc_normed + split-K FP8-g64 down matmul (W8 padded to BLOCK_N, zero mask needed on W8/WS)."""

        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_s = tl.program_id(2)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BK)
        m_ok = rm < M
        n_ok = rn < N
        KS: tl.constexpr = K // SK
        NB: tl.constexpr = KS // BK
        KG: tl.constexpr = K // BK
        SLICE_PER_STREAM: tl.constexpr = D // KS
        stream = pid_s // SLICE_PER_STREAM

        total = tl.zeros((BM,), dtype=tl.float32)
        for c in range(NC):
            total += tl.load(PSS + (rm * NC + c) * S + stream, mask=m_ok, other=0.0)
        rinv = 1.0 / tl.sqrt(total / D + eps)

        acc = tl.zeros((BM, BLOCK_N), dtype=tl.float32)
        for i in range(NB):
            g_idx = pid_s * NB + i
            k0 = g_idx * BK
            hv = tl.load(H + rm[:, None] * h_stride + (k0 + rk)[None, :], mask=m_ok[:, None], other=0.0).to(tl.float32)
            sc = tl.load(SCALE + (k0 + rk)).to(tl.float32)
            x = (hv * rinv[:, None] * sc[None, :]).to(tl.bfloat16)
            if pid_n == 0:
                tl.store(NORMED + rm[:, None] * K + (k0 + rk)[None, :], x, mask=m_ok[:, None])
            w8 = tl.load(W8 + rn[:, None] * K + (k0 + rk)[None, :])
            ws = tl.load(WS + rn * KG + g_idx)
            w = w8.to(tl.bfloat16) * ws[:, None]
            acc = tl.dot(x, tl.trans(w), acc)
        tl.store(PART + (pid_s * M + rm[:, None]) * N + rn[None, :], acc, mask=m_ok[:, None] & n_ok[None, :])

    @triton.jit
    def _fp8_hcupmix(ACT, W8, WS, NORMED, MIXED, XS, M, act_stride,
                     D: tl.constexpr, K: tl.constexpr, S: tl.constexpr,
                     BM: tl.constexpr, DB: tl.constexpr, BK: tl.constexpr):
        """Fused 4-stream FP8-g64 hc.up + hc_mix + 32-group sums in one [BM, S*DB] TensorCore pass (80 CTAs, 50% DRAM bytes)."""

        pid_m = tl.program_id(0)
        pid_d = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        m_ok = rm < M
        rk = tl.arange(0, BK)
        KG: tl.constexpr = K // BK
        SDB: tl.constexpr = S * DB
        r_sdb = tl.arange(0, SDB)
        s_idx = r_sdb // DB
        d_col = pid_d * DB + (r_sdb % DB)
        rn = s_idx * D + d_col

        acc = tl.zeros((BM, SDB), dtype=tl.float32)
        for g_idx in range(KG):
            k0 = g_idx * BK
            a = tl.load(ACT + rm[:, None] * act_stride + (k0 + rk)[None, :], mask=m_ok[:, None], other=0.0)
            w8 = tl.load(W8 + rn[:, None] * K + (k0 + rk)[None, :])
            ws = tl.load(WS + rn * KG + g_idx)
            w = w8.to(tl.bfloat16) * ws[:, None]
            acc = tl.dot(a, tl.trans(w), acc)

        u = acc.to(tl.bfloat16).to(tl.float32)
        n = tl.load(NORMED + rm[:, None] * (S * D) + rn[None, :], mask=m_ok[:, None], other=0.0).to(tl.float32)
        terms = (_bsig(u) * n).to(tl.bfloat16).to(tl.float32)
        total = tl.sum(tl.reshape(terms, (BM, S, DB)), axis=1)
        m_val = (total / S).to(tl.bfloat16)
        d_off = pid_d * DB + tl.arange(0, DB)
        tl.store(MIXED + rm[:, None] * D + d_off[None, :], m_val, mask=m_ok[:, None])
        mf = tl.where(m_ok[:, None], m_val.to(tl.float32), 0.0)
        sums = tl.sum(tl.reshape(mf, (BM, DB // 32, 32)), axis=2)
        gi = tl.arange(0, DB // 32)
        tl.store(XS + rm[:, None] * (D // 32) + pid_d * (DB // 32) + gi[None, :], sums, mask=m_ok[:, None])


def matmul(x: torch.Tensor, b: B16 | "_Routed", *, out: torch.Tensor | None = None, f32: bool = False,
           sk: int | None = None, part: torch.Tensor | None = None, reduce: bool = True,
           num_warps: int = 4, num_stages: int = 3,
           block_n: int = BN, bk: int = BK) -> torch.Tensor:
    """x [M, K] bf16 @ b.T -> [M, N] bf16 (or fp32 sums), K slices summed in slice order."""

    if isinstance(b, _Routed):
        b = b.b
    m, k = x.shape
    if k != b.k or x.stride(1) != 1:
        raise ValueError(f"b16 matmul: x {tuple(x.shape)} does not match K={b.k}")
    if m >= 128 and ACTIVE_B16["cublas_prefill"]:
        xb = x if (x.dtype == torch.bfloat16 and x.is_contiguous()) else x.to(torch.bfloat16).contiguous()
        if not f32 and reduce and out is not None and out.dtype == torch.bfloat16 and out.is_contiguous() and out.shape == (m, b.n):
            torch.matmul(xb, b.weight.T, out=out)
            return out
        res = torch.matmul(xb, b.weight.T)
        if f32 or not reduce:
            res_f = res.float()
            if out is not None and reduce and out.dtype == torch.float32 and out.shape == (m, b.n):
                out.copy_(res_f)
                return out
            return res_f
        if out is not None:
            out.copy_(res)
            return out
        return res

    if not HAS_TRITON:
        raise RuntimeError("the BF16 matmul needs Triton (the CUDA engine's environment)")
    if k % bk:
        raise ValueError(f"b16 matmul: K {k} is not a multiple of the K block {bk}")
    sk = int(sk) if sk else split_k(b.n, b.k, bk=bk)
    bm = 128 if m > 128 else 16
    grid = (triton.cdiv(m, bm), -(-b.n // block_n), sk)

    if sk > 1 and not reduce:
        need = sk * m * b.n
        pbuf = (part[:need].view(sk, m, b.n)
                if part is not None and part.numel() >= need
                else torch.empty((sk, m, b.n), dtype=torch.float32, device=x.device))
        _b16mm[grid](x, b.weight, pbuf, pbuf, m, x.stride(0), N=b.n, K=k, SK=sk, BM=bm,
                     BLOCK_N=block_n, BK=bk, F32=True, num_warps=num_warps, num_stages=num_stages)
        return pbuf

    if out is None:
        out = torch.empty((m, b.n), dtype=torch.float32 if f32 else torch.bfloat16, device=x.device)
    elif out.shape != (m, b.n) or not out.is_contiguous() or (out.dtype == torch.float32) != f32:
        raise ValueError(f"b16 matmul: out {tuple(out.shape)} {out.dtype} must be a contiguous ({m}, {b.n}), "
                         f"dtype matching f32={f32}")
    if sk > 1:
        need = sk * m * b.n
        pbuf = (part[:need].view(sk, m, b.n)
                if part is not None and part.numel() >= need
                else torch.empty((sk, m, b.n), dtype=torch.float32, device=x.device))
    else:
        pbuf = out
    _b16mm[grid](x, b.weight, out, pbuf, m, x.stride(0), N=b.n, K=k, SK=sk, BM=bm,
                 BLOCK_N=block_n, BK=bk, F32=f32, num_warps=num_warps, num_stages=num_stages)
    if sk > 1:
        total = m * b.n
        _reduce[(triton.cdiv(total, 1024),)](pbuf, out, total, SK=sk, BLOCK=1024, F32=f32, num_warps=4)
    return out


def hc_readout_tp2(hc, b, h: torch.Tensor, R: int, eps: float, streams: int, low: int, inject, comm) -> None:
    """Lossless TP2-sharded HC readout: cuts 1.28 GB/step BF16 reads in half to 0.64 GB/step with bit-exact mixing."""
    from . import glue

    r = int(hc.tp_rank)
    d = h.shape[1] // streams
    k_loc = 2 * d
    n_down = hc.down_tp.n
    sk_loc = 16
    need = sk_loc * R * n_down
    pbuf = b.part[:need].view(sk_loc, R, n_down)
    bm = 16
    _b16_hcdown_tp[(triton.cdiv(R, bm), -(-n_down // BN), sk_loc)](
        h, b.pss[:R], hc.scale_tp, b.hc_normed_tp[:R], hc.down_tp.weight, pbuf,
        R, h.stride(0), r * k_loc, 2 * r, eps,
        N=n_down, K_LOC=k_loc, D=d, S_TOT=streams, NC=b.pss.shape[1],
        SK_LOC=sk_loc, BM=bm, BLOCK_N=BN, BK=BK, num_warps=4, num_stages=3,
    )
    d_part = b.hc_down_part.view(-1)[:R * n_down].view(R, n_down)
    _reduce[(triton.cdiv(R * n_down, 1024),)](pbuf, d_part, R * n_down, SK=sk_loc, BLOCK=1024, F32=True, num_warps=4)
    d_all = b.hc_down_all[:2 * R * n_down]
    comm.all_gather(d_part.view(-1), d_all)
    glue.hc_reduce_act(d_all.view(2, R, n_down), b.act[:R], b.xs_act[:R], inject, streams, low)

    up_part = b.hc_up_part[:R]
    _b16_hcup_tp[(triton.cdiv(R, bm), d // 32)](
        b.act[:R], hc.up_tp.weight, b.hc_normed_tp[:R], up_part,
        R, b.act.stride(0), D=d, K=low, S_LOC=2, BM=bm, DB=32, BK=BK,
        num_warps=4, num_stages=3,
    )
    u_all = b.hc_up_all[:2 * R * 2 * d]
    comm.all_gather(up_part.reshape(-1), u_all)
    _b16_hcmix_tp[(R, d // 256)](u_all, b.mixed[:R], b.xs_mixed[:R], R, D=d, BLOCK=256, num_warps=2)


def hc_down_b16(h: torch.Tensor, pss: torch.Tensor, scale: torch.Tensor, normed: torch.Tensor,
                down: "_Routed | B16", eps: float, streams: int, *, part: torch.Tensor) -> torch.Tensor:
    """Fused hc_normed + split-K down matmul returning [SK, R, N] fp32 slices in `part`."""

    b = down.b if isinstance(down, _Routed) else down
    m, k = h.shape
    d = k // streams
    sk = split_k(b.n, k, bk=BK)
    ks = k // sk
    if sk <= 1 or d % ks != 0:
        raise ValueError(f"hc_down_b16 requires sk > 1 and D divisible by K/sk (got D={d}, K={k}, sk={sk})")
    need = sk * m * b.n
    pbuf = part[:need].view(sk, m, b.n) if part.numel() >= need else torch.empty((sk, m, b.n), dtype=torch.float32, device=h.device)
    bm = 128 if m > 128 else 16
    grid = (triton.cdiv(m, bm), -(-b.n // BN), sk)
    _b16_hcdown[grid](
        h, pss, scale, normed, b.weight, pbuf, m, h.stride(0), eps,
        N=b.n, K=k, D=d, S=streams, NC=pss.shape[1], SK=sk, BM=bm, BLOCK_N=BN, BK=BK,
        num_warps=4, num_stages=3,
    )
    return pbuf


def hc_upmix_b16(act: torch.Tensor, up: "_Routed | B16", normed: torch.Tensor, mixed: torch.Tensor,
                 xs_mixed: torch.Tensor, streams: int) -> None:
    """Fused hc.up + hc_mix + 32-group sums in one launch."""

    b = up.b if isinstance(up, _Routed) else up
    m, k = act.shape
    d = b.n // streams
    bm = 64 if m > 128 else 16
    grid = (triton.cdiv(m, bm), d // BN)
    _b16_hcupmix[grid](
        act, b.weight, normed, mixed, xs_mixed, m, act.stride(0),
        D=d, K=k, S=streams, BM=bm, DB=BN, BK=BK,
        num_warps=4, num_stages=3,
    )


if HAS_TRITON:
    @triton.jit
    def _fp8_hcdown_fused(H, PSS, SCALE, NORMED, W8, WS, PART, DONE, ACT, XS, INJ, M, h_stride, eps,
                          N: tl.constexpr, K: tl.constexpr, D: tl.constexpr, S: tl.constexpr,
                          NC: tl.constexpr, SK: tl.constexpr, BM: tl.constexpr,
                          BLOCK_N: tl.constexpr, BK: tl.constexpr, GN: tl.constexpr,
                          LOW: tl.constexpr, HAS_INJ: tl.constexpr):
        """Fused hc_normed + split-K FP8-g64 down + ordered slice reduction + SiLU/inject in one launch (bit-exact)."""

        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_s = tl.program_id(2)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BK)
        m_ok = rm < M
        n_ok = rn < N
        KS: tl.constexpr = K // SK
        NB: tl.constexpr = KS // BK
        KG: tl.constexpr = K // BK
        SLICE_PER_STREAM: tl.constexpr = D // KS
        stream = pid_s // SLICE_PER_STREAM

        total = tl.zeros((BM,), dtype=tl.float32)
        for c in range(NC):
            total += tl.load(PSS + (rm * NC + c) * S + stream, mask=m_ok, other=0.0)
        rinv = 1.0 / tl.sqrt(total / D + eps)

        acc = tl.zeros((BM, BLOCK_N), dtype=tl.float32)
        for i in range(NB):
            g_idx = pid_s * NB + i
            k0 = g_idx * BK
            hv = tl.load(H + rm[:, None] * h_stride + (k0 + rk)[None, :], mask=m_ok[:, None], other=0.0).to(tl.float32)
            sc = tl.load(SCALE + (k0 + rk)).to(tl.float32)
            x = (hv * rinv[:, None] * sc[None, :]).to(tl.bfloat16)
            if pid_n == 0:
                tl.store(NORMED + rm[:, None] * K + (k0 + rk)[None, :], x, mask=m_ok[:, None])
            w8 = tl.load(W8 + rn[:, None] * K + (k0 + rk)[None, :])
            ws = tl.load(WS + rn * KG + g_idx)
            w = w8.to(tl.bfloat16) * ws[:, None]
            acc = tl.dot(x, tl.trans(w), acc)
        tl.store(PART + (pid_s * M + rm[:, None]) * N + rn[None, :], acc, mask=m_ok[:, None] & n_ok[None, :], cache_modifier=".cg")

        tl.debug_barrier()
        one_lane = tl.arange(0, 1)
        cnt_ptr = DONE + pid_m * GN + pid_n + one_lane
        prev = tl.sum(tl.atomic_add(cnt_ptr, 1, sem="acq_rel"), axis=0)
        if prev == SK - 1:
            tl.store(cnt_ptr, 0)
            v = tl.load(PART + rm[:, None] * N + rn[None, :], mask=m_ok[:, None] & n_ok[None, :], other=0.0, cache_modifier=".cg")
            for s_ in tl.static_range(1, SK):
                v = v + tl.load(PART + (s_ * M + rm[:, None]) * N + rn[None, :], mask=m_ok[:, None] & n_ok[None, :], other=0.0, cache_modifier=".cg")
            vb = (v.to(tl.bfloat16).to(tl.float32) / S).to(tl.bfloat16).to(tl.float32)
            is_low = rn < LOW
            a = _bsilu_hc(vb)
            tl.store(ACT + rm[:, None] * LOW + rn[None, :], a.to(tl.bfloat16), mask=m_ok[:, None] & is_low[None, :])
            a_clean = tl.where(m_ok[:, None] & is_low[None, :], a, 0.0)
            sums = tl.sum(tl.reshape(a_clean, (BM, BLOCK_N // 32, 32)), axis=2)
            gi = pid_n * (BLOCK_N // 32) + tl.arange(0, BLOCK_N // 32)
            tl.store(XS + rm[:, None] * (LOW // 32) + gi[None, :], sums, mask=m_ok[:, None] & (gi[None, :] < (LOW // 32)))
            if HAS_INJ:
                if pid_n == LOW // BLOCK_N:
                    is_inj = (rn >= LOW) & (rn < N)
                    inj_col = rn - LOW
                    tl.store(INJ + rm[:, None] * S + inj_col[None, :], (2.0 * _bsig(vb)).to(tl.bfloat16), mask=m_ok[:, None] & is_inj[None, :])


def hc_down_act_fp8(h: torch.Tensor, pss: torch.Tensor, scale: torch.Tensor, normed: torch.Tensor,
                    down_fp8: HC_FP8, act: torch.Tensor, xs_act: torch.Tensor, inj: torch.Tensor | None,
                    eps: float, streams: int, low: int, *, part: torch.Tensor, done: torch.Tensor) -> None:
    """Single-launch fused hc_down_fp8 + hc_reduce_act (eliminates 81 launches/step, 100% bit-exact)."""

    m, k = h.shape
    d = k // streams
    sk = split_k(down_fp8.n, k, bk=BK)
    need = sk * m * down_fp8.n
    pbuf = part[:need] if part.numel() >= need else torch.empty((need,), dtype=torch.float32, device=h.device)
    bm = 128 if m > 128 else 16
    gn = down_fp8.npad // BN
    grid = (triton.cdiv(m, bm), gn, sk)
    _fp8_hcdown_fused[grid](
        h, pss, scale, normed, down_fp8.w8, down_fp8.ws, pbuf, done, act, xs_act, inj if inj is not None else act,
        m, h.stride(0), eps, N=down_fp8.n, K=k, D=d, S=streams, NC=pss.shape[1], SK=sk, BM=bm, BLOCK_N=BN, BK=BK,
        GN=gn, LOW=low, HAS_INJ=inj is not None, num_warps=2, num_stages=2,
    )


def hc_down_fp8(h: torch.Tensor, pss: torch.Tensor, scale: torch.Tensor, normed: torch.Tensor,
                down_fp8: HC_FP8, eps: float, streams: int, *, part: torch.Tensor) -> torch.Tensor:
    """Fused hc_normed + split-K FP8-g64 down matmul returning [SK, R, N] fp32 slices in `part`."""

    m, k = h.shape
    d = k // streams
    sk = split_k(down_fp8.n, k, bk=BK)
    need = sk * m * down_fp8.n
    pbuf = part[:need].view(sk, m, down_fp8.n) if part.numel() >= need else torch.empty((sk, m, down_fp8.n), dtype=torch.float32, device=h.device)
    bm = 128 if m > 128 else 16
    grid = (triton.cdiv(m, bm), down_fp8.npad // BN, sk)
    _fp8_hcdown[grid](
        h, pss, scale, normed, down_fp8.w8, down_fp8.ws, pbuf, m, h.stride(0), eps,
        N=down_fp8.n, K=k, D=d, S=streams, NC=pss.shape[1], SK=sk, BM=bm, BLOCK_N=BN, BK=BK,
        num_warps=2, num_stages=2,
    )
    return pbuf


def hc_upmix_fp8(act: torch.Tensor, up_fp8: HC_FP8, normed: torch.Tensor, mixed: torch.Tensor,
                 xs_mixed: torch.Tensor, streams: int) -> None:
    """Fused 4-stream FP8-g64 hc.up + hc_mix + 32-group sums (DB=32 -> 80 CTAs across 48 SMs)."""

    m, k = act.shape
    d = up_fp8.n // streams
    bm = 64 if m > 128 else 16
    db = 32
    grid = (triton.cdiv(m, bm), d // db)
    _fp8_hcupmix[grid](
        act, up_fp8.w8, up_fp8.ws, normed, mixed, xs_mixed, m, act.stride(0),
        D=d, K=k, S=streams, BM=bm, DB=db, BK=BK,
        num_warps=4, num_stages=2,
    )


def quantize4(w: torch.Tensor, chunk: int = 8192, out: str = "q4"):
    """bf16 (N, K) -> MLX affine 4-bit in groups of 32, for weights that only draft."""

    from . import qmm

    n, k = w.shape
    words, scales, biases = [], [], []
    for lo in range(0, n, chunk):
        part = w[lo:lo + chunk].float()
        g = part.reshape(-1, k // GS, GS)
        mn = g.min(dim=-1, keepdim=True).values
        mx = g.max(dim=-1, keepdim=True).values
        s = ((mx - mn) / 15.0).clamp(min=1e-8)
        q = ((g - mn) / s).round().clamp(0, 15).to(torch.uint8).reshape(-1, k)
        packed = (q[:, 1::2] << 4 | q[:, 0::2]).view(torch.uint32)          # (rows, K/8)
        words.append(packed)
        scales.append(s.reshape(-1, k // GS).to(torch.bfloat16))
        biases.append(mn.reshape(-1, k // GS).to(torch.bfloat16))
    return qmm.make_q4(torch.cat(words), torch.cat(scales), torch.cat(biases))


def b16_from_rows(rows: torch.Tensor) -> "_Routed":
    """A [n, k] bf16 matrix with the ``qmm.matmul`` face (a ``kernel`` tag)."""

    b = make_b16(rows)
    return _Routed(b)


class _Routed:
    """A bf16 matrix tagged ``kernel == 'b16'`` so ``forward._mm`` routes it here; ``stack`` joins rows."""

    kernel = "b16"

    def __init__(self, b: B16) -> None:
        self.b = b
        self.n, self.k = b.n, b.k

    @property
    def weight(self) -> torch.Tensor:
        return self.b.weight

    def nbytes(self) -> int:
        return self.b.nbytes()


def stack_b16(parts: list) -> _Routed:
    """Rows of several _Routed of the same K stacked in order (the hyper-connection's down + inject)."""

    rows = [p.b.weight if isinstance(p, _Routed) else p.weight for p in parts]
    return b16_from_rows(torch.cat(rows, dim=0))
