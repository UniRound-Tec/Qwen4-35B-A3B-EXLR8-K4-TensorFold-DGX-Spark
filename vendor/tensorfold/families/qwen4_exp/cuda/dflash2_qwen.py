"""Qwen3.8-Flash-Next DFlash2 speculative drafter (solo & multi-stream, TP1/TP2, ring KV, CUDA graphs, hot-reloadable knobs)."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from tensorfold.cuda.geometry import draft_ring_rows
from tensorfold.engine.exact_sampling import Sampling, uniform_rows

from . import bf16, exl3_mm, exl3_qwen_moe, exlr8_v2, glue, qmm
from .exlr8_v2 import SafePreadv
from .weights import Weights

DEFAULT_POLICY_STR = os.environ.get("TF_QWEN_DRAFT_POLICY", "fnc7:0.3")
NOISY_BETA = float(os.environ.get("TF_QWEN_DRAFT_BETA", "2.0"))

ACTIVE_DFLASH: dict[str, Any] = {
    "policy": DEFAULT_POLICY_STR,
    "conc_slope": float(os.environ.get("TF_QWEN_DRAFT_CONC_SLOPE", "0.0")),
    "edge": float(os.environ.get("TF_QWEN_DRAFT_EDGE", "0.6")),
    "noise": float(os.environ.get("TF_QWEN_DRAFT_NOISE", "0.7")),
    "beta": NOISY_BETA,
    "fnc_zero": float(os.environ.get("TF_QWEN_FNC_ZERO", "0.0")),
    "decay": float(os.environ.get("TF_QWEN_DRAFT_DECAY", "1.0")),
    "k1_floor": float(os.environ.get("TF_QWEN_DRAFT_K1_FLOOR", "0.0")),
}


@dataclass(frozen=True)
class DFlashPolicy:
    max_depth: int
    confidence: float = 0.3
    beta: float = 2.0
    cost_slope: float = 0.0

    @classmethod
    def parse(cls, spec: str | None, block_limit: int = 7) -> "DFlashPolicy":
        s = (spec or DEFAULT_POLICY_STR).strip().lower()
        if s in ("0", "none", "off", "serial"):
            return cls(0, 0.0, 0.0, 0.0)
        if s.isdigit():
            return cls(min(int(s), block_limit), 0.0, 0.0, 0.0)
        if s.startswith("fixed:"):
            return cls(min(int(s.split(":", 1)[1]), block_limit), 0.0, 0.0, 0.0)
        if s.startswith("fcost"):
            head, _, tail = s[5:].partition(":")
            d = min(int(head or block_limit), block_limit)
            slope = float(tail) if tail and tail != "noisy" else 0.065
            return cls(d, 0.0, float(ACTIVE_DFLASH["beta"]), slope)
        if s.startswith("fnc"):
            head, _, tail = s[3:].partition(":")
            d = min(int(head or block_limit), block_limit)
            c = float(tail) if tail else 0.3
            return cls(d, c, float(ACTIVE_DFLASH["beta"]), 0.0)
        if s.startswith("fc"):
            head, _, tail = s[2:].partition(":")
            d = min(int(head or block_limit), block_limit)
            c = float(tail) if tail else 0.3
            return cls(d, c, 0.0, 0.0)
        raise ValueError(f"unknown DFlash2 policy {spec!r} (expected e.g. 'fcost7:0.065', 'fnc7:0.3', 'fc7:0.3', 'fixed:3', '0')")


def best_depth(q: Sequence[float], slope: float, *, decay: float = 1.0, k1_floor: float = 0.0) -> int:
    """Maximize E[accepted + 1 | k drafts] / (1 + k * slope) with optional block-diffusion position decay & sunk-drafter k>=1 floor."""
    arr = np.asarray(q, dtype=np.float64)
    if arr.size == 0:
        return 0
    if decay != 1.0 and arr.size > 1:
        arr = np.clip(arr * (decay ** np.arange(arr.size, dtype=np.float64)), 0.0, 1.0)
    alive = np.concatenate([[1.0], np.cumprod(arr)])
    expect = np.cumsum(alive)
    ms = 1.0 + slope * np.arange(arr.size + 1, dtype=np.float64)
    scores = expect / ms
    if k1_floor > 0.0 and arr[0] >= k1_floor:
        return int(1 + np.argmax(scores[1:]))
    return int(np.argmax(scores))


def current_knobs() -> dict[str, Any]:
    """Read optional JSON file at TF_QWEN_DEFAULTS_FILE (per-request hot reload on rank 0) merged onto active knobs."""

    from tensorfold.cuda import prompt_precision

    out: dict[str, Any] = {
        "draft_policy": str(ACTIVE_DFLASH["policy"]),
        "draft_conc_slope": float(ACTIVE_DFLASH["conc_slope"]),
        "draft_edge": float(ACTIVE_DFLASH["edge"]),
        "draft_noise": float(ACTIVE_DFLASH["noise"]),
        "draft_beta": float(ACTIVE_DFLASH["beta"]),
        "fnc_zero": float(ACTIVE_DFLASH["fnc_zero"]),
        "draft_decay": float(ACTIVE_DFLASH["decay"]),
        "draft_k1_floor": float(ACTIVE_DFLASH["k1_floor"]),
        "b16_hcfuse": bool(bf16.ACTIVE_B16["hcfuse"]),
        "hc_fp8": bool(bf16.ACTIVE_B16["hc_fp8"]),
        "hc_tp_shard": bool(bf16.ACTIVE_B16["hc_tp_shard"]),
        "b16_cublas_prefill": bool(bf16.ACTIVE_B16["cublas_prefill"]),
        "prefill_fp8": bool(prompt_precision.fp8()),
        "exl3_dec": bool(exl3_qwen_moe.ACTIVE_KNOBS["dec"]),
        "exl3_fuse": int(exl3_qwen_moe.ACTIVE_KNOBS["fuse"]),
        "exl3_loads": int(exl3_qwen_moe.ACTIVE_KNOBS["loads"]),
        "exl3_order": bool(exl3_qwen_moe.ACTIVE_KNOBS["order"]),
        "dense_k4_fast": bool(exlr8_v2.ACTIVE_DENSE["k4_fast"]),
        "dense_bf16_prefill": bool(exlr8_v2.ACTIVE_DENSE["bf16_prefill"]),
    }
    path = os.environ.get("TF_QWEN_DEFAULTS_FILE", "").strip()
    if path and os.path.isfile(path):
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k in ("draft_policy", "draft_conc_slope", "draft_edge", "draft_noise", "draft_beta", "fnc_zero",
                          "draft_decay", "draft_k1_floor",
                          "b16_hcfuse", "hc_fp8", "hc_tp_shard", "b16_cublas_prefill", "prefill_fp8",
                          "exl3_dec", "exl3_fuse", "exl3_loads", "exl3_order",
                          "dense_k4_fast", "dense_bf16_prefill"):
                    if k in raw:
                        val = raw[k]
                        if k == "exl3_loads" and isinstance(val, str):
                            val = {"0": 0, "ldg": 0, "1": 1, "nc": 1, "nc1": 1, "nc2": 2, "nc4": 3}[val.strip().lower()]
                        out[k] = val
        except Exception as exc:  # noqa: BLE001
            print(f"[tensorfold] warning: failed reading TF_QWEN_DEFAULTS_FILE={path}: {exc}", file=sys.stderr, flush=True)
    return out


def apply_knobs(knobs: dict[str, Any] | None) -> DFlashPolicy:
    """Apply resolved request knobs identically on rank 0 and rank 1, returning the active DFlashPolicy."""

    if knobs:
        if "draft_policy" in knobs:
            ACTIVE_DFLASH["policy"] = str(knobs["draft_policy"])
        if "draft_conc_slope" in knobs:
            ACTIVE_DFLASH["conc_slope"] = float(knobs["draft_conc_slope"])
        if "draft_edge" in knobs:
            ACTIVE_DFLASH["edge"] = float(knobs["draft_edge"])
        if "draft_noise" in knobs:
            ACTIVE_DFLASH["noise"] = float(knobs["draft_noise"])
        if "draft_beta" in knobs:
            ACTIVE_DFLASH["beta"] = float(knobs["draft_beta"])
        if "fnc_zero" in knobs:
            ACTIVE_DFLASH["fnc_zero"] = float(knobs["fnc_zero"])
        if "draft_decay" in knobs:
            ACTIVE_DFLASH["decay"] = float(knobs["draft_decay"])
        if "draft_k1_floor" in knobs:
            ACTIVE_DFLASH["k1_floor"] = float(knobs["draft_k1_floor"])
        if "b16_hcfuse" in knobs:
            bf16.ACTIVE_B16["hcfuse"] = bool(knobs["b16_hcfuse"])
        if "hc_fp8" in knobs:
            bf16.ACTIVE_B16["hc_fp8"] = bool(knobs["hc_fp8"])
        if "hc_tp_shard" in knobs:
            bf16.ACTIVE_B16["hc_tp_shard"] = bool(knobs["hc_tp_shard"])
        if "b16_cublas_prefill" in knobs:
            bf16.ACTIVE_B16["cublas_prefill"] = bool(knobs["b16_cublas_prefill"])
        if "prefill_fp8" in knobs:
            from tensorfold.cuda import prompt_precision

            prompt_precision.set_fp8(bool(knobs["prefill_fp8"]))
        if "exl3_dec" in knobs:
            exl3_qwen_moe.ACTIVE_KNOBS["dec"] = bool(knobs["exl3_dec"])
        if "exl3_fuse" in knobs:
            exl3_qwen_moe.ACTIVE_KNOBS["fuse"] = int(knobs["exl3_fuse"])
        if "exl3_loads" in knobs:
            exl3_qwen_moe.ACTIVE_KNOBS["loads"] = int(knobs["exl3_loads"])
        if "exl3_order" in knobs:
            exl3_qwen_moe.ACTIVE_KNOBS["order"] = bool(knobs["exl3_order"])
        if "dense_k4_fast" in knobs:
            exlr8_v2.ACTIVE_DENSE["k4_fast"] = bool(knobs["dense_k4_fast"])
        if "dense_bf16_prefill" in knobs:
            exlr8_v2.ACTIVE_DENSE["bf16_prefill"] = bool(knobs["dense_bf16_prefill"])
    return DFlashPolicy.parse(str(ACTIVE_DFLASH["policy"]))


def noisy_confidence(score: np.ndarray, noise: np.ndarray | None, j: int, beta: float) -> float:
    z = score + noise if noise is not None else score
    z = z / beta
    e = np.exp(z - z.max())
    return float(e[j] / e.sum())


# -- Triton kernels ---------------------------------------------------------------------------------------------------

@triton.jit
def _stream_mean_into(H, TAPS, slot, D: tl.constexpr, S: tl.constexpr, TOTAL_D: tl.constexpr, BLOCK: tl.constexpr):
    """Mean of S=4 HC streams [R, S * D] bf16 written directly into TAPS[:, slot * D : (slot + 1) * D] bf16."""

    r = tl.program_id(0)
    c = tl.program_id(1)
    d = c * BLOCK + tl.arange(0, BLOCK)
    ok = d < D
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(S):
        acc += tl.load(H + r * (S * D) + s * D + d, mask=ok, other=0.0).to(tl.float32)
    mean = (acc * (1.0 / S)).to(tl.bfloat16)
    tl.store(TAPS + r * TOTAL_D + slot * D + d, mean, mask=ok)


def record_tap(h: torch.Tensor, taps_buf: torch.Tensor, slot: int, streams: int = 4) -> None:
    """Write mean over `streams` of `h` [R, streams * D] into `taps_buf[:R, slot * D : (slot + 1) * D]`."""

    rows, wide = h.shape
    d = wide // streams
    total_d = taps_buf.shape[1]
    block = 256
    _stream_mean_into[(rows, triton.cdiv(d, block))](
        h, taps_buf, int(slot), D=d, S=streams, TOTAL_D=total_d, BLOCK=block, num_warps=2
    )


@triton.jit
def _swiglu32_kernel(GU, ACT, AXS, N: tl.constexpr, BLOCK: tl.constexpr):
    """Unclamped SwiGLU on [rows, 2 * N] bf16 -> ACT [rows, N] bf16 and 32-group sums AXS [rows, N // 32] fp32."""

    r = tl.program_id(0)
    cb = tl.program_id(1)
    c = cb * BLOCK + tl.arange(0, BLOCK)
    ok = c < N
    g = tl.load(GU + r * (2 * N) + c, mask=ok, other=0.0).to(tl.float32)
    u = tl.load(GU + r * (2 * N) + N + c, mask=ok, other=0.0).to(tl.float32)
    silu = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
    y = (silu * u).to(tl.bfloat16)
    tl.store(ACT + r * N + c, y, mask=ok)
    yf = tl.where(ok, y.to(tl.float32), 0.0)
    sums = tl.sum(tl.reshape(yf, (BLOCK // 32, 32)), axis=1)
    gi = tl.arange(0, BLOCK // 32)
    tl.store(AXS + r * (N // 32) + cb * (BLOCK // 32) + gi, sums, mask=(cb * (BLOCK // 32) + gi) < (N // 32))


def _swiglu32(gu: torch.Tensor, act: torch.Tensor, axs: torch.Tensor) -> None:
    rows, two_n = gu.shape
    n = two_n // 2
    block = 256
    _swiglu32_kernel[(rows, triton.cdiv(n, block))](gu, act, axs, N=n, BLOCK=block, num_warps=4)


@triton.jit
def _dconv_kernel(X, DYN, BASE, RES, OUT, D: tl.constexpr, G: tl.constexpr, GS: tl.constexpr,
                  BRANCH: tl.constexpr, HAS_RES: tl.constexpr, BLOCK: tl.constexpr, SEG: tl.constexpr = 0):
    """Two-tap grouped dynamic convolution over the block (row r mixes rows r and r - 1), plus optional residual."""

    row = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = c < D
    x = tl.load(X + row * D + c, mask=ok, other=0.0).to(tl.float32)
    if SEG > 0:
        has_prev = row % SEG != 0
    else:
        has_prev = row > 0
    prev = tl.load(X + (row - 1) * D + c, mask=ok & has_prev, other=0.0).to(tl.float32)
    grp = c // GS
    d0 = tl.load(DYN + ((row * 2 + BRANCH) * 2) * G + grp, mask=ok, other=0.0).to(tl.float32)
    d1 = tl.load(DYN + ((row * 2 + BRANCH) * 2 + 1) * G + grp, mask=ok, other=0.0).to(tl.float32)
    b0 = tl.load(BASE + (BRANCH * 2) * D + c, mask=ok, other=0.0).to(tl.float32)
    b1 = tl.load(BASE + (BRANCH * 2 + 1) * D + c, mask=ok, other=0.0).to(tl.float32)
    k0 = (b0 + d0).to(tl.bfloat16).to(tl.float32)
    k1 = (b1 + d1).to(tl.bfloat16).to(tl.float32)
    y = (x * k0 + prev * k1).to(tl.bfloat16)
    if HAS_RES:
        r = tl.load(RES + row * D + c, mask=ok, other=0.0).to(tl.float32)
        y = (r + y.to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT + row * D + c, y, mask=ok)


@triton.jit
def _prep_kernel(QKV, QN, KN, COS, SIN, QO, KO, VO, L, stride, eps,
                 H: tl.constexpr, HKV: tl.constexpr, HALF: tl.constexpr):
    """Normalize and rotate q and k in [q heads | k heads | v heads], copy v -> [heads, L, head_dim]."""

    row = tl.program_id(0)
    head = tl.program_id(1)
    d = tl.arange(0, HALF)
    D: tl.constexpr = 2 * HALF
    src = QKV + row * stride + head * D
    if head < H + HKV:
        a = tl.load(src + d).to(tl.float32)
        b = tl.load(src + HALF + d).to(tl.float32)
        rstd = tl.rsqrt((tl.sum(a * a, axis=0) + tl.sum(b * b, axis=0)) / D + eps)
        if head < H:
            wa = tl.load(QN + d).to(tl.float32)
            wb = tl.load(QN + HALF + d).to(tl.float32)
        else:
            wa = tl.load(KN + d).to(tl.float32)
            wb = tl.load(KN + HALF + d).to(tl.float32)
        a = (a * rstd * wa).to(tl.bfloat16).to(tl.float32)
        b = (b * rstd * wb).to(tl.bfloat16).to(tl.float32)
        cos = tl.load(COS + row * HALF + d)
        sin = tl.load(SIN + row * HALF + d)
        ra = (a * cos - b * sin).to(tl.bfloat16)
        rb = (b * cos + a * sin).to(tl.bfloat16)
        if head < H:
            dst = QO + (head * L + row) * D
        else:
            dst = KO + ((head - H) * L + row) * D
        tl.store(dst + d, ra)
        tl.store(dst + HALF + d, rb)
    else:
        dst = VO + ((head - H - HKV) * L + row) * D
        tl.store(dst + d, tl.load(src + d))
        tl.store(dst + HALF + d, tl.load(src + HALF + d))


@triton.jit
def _dattn_kernel(Q, K, V, OUT, POS, window, scale, N: tl.constexpr, G: tl.constexpr, NH: tl.constexpr,
                  HD: tl.constexpr, CAP: tl.constexpr, BK: tl.constexpr, CAUSAL: tl.constexpr,
                  RING: tl.constexpr = False, SKIP: tl.constexpr = True):
    kvh = tl.program_id(0)
    M: tl.constexpr = G * N
    m = tl.arange(0, M)
    qh = kvh * G + m // N
    qr = m % N
    d = tl.arange(0, HD)
    q = tl.load(Q + (qh[:, None] * N + qr[:, None]) * HD + d[None, :])
    s = tl.load(POS).to(tl.int32)
    klen = s + N
    qpos = s + qr
    m_i = tl.full([M], -1e30, tl.float32)
    l_i = tl.zeros([M], tl.float32)
    acc = tl.zeros([M, HD], tl.float32)
    lo = 0
    if SKIP:
        lo = tl.maximum(s - window, 0) // BK * BK
    for start in range(lo, klen, BK):
        kk = start + tl.arange(0, BK)
        kin = kk < klen
        row = kk % CAP if RING else kk
        k = tl.load(K + (kvh * CAP + row[:, None]) * HD + d[None, :], mask=kin[:, None], other=0.0)
        v = tl.load(V + (kvh * CAP + row[:, None]) * HD + d[None, :], mask=kin[:, None], other=0.0)
        sc = tl.dot(q, tl.trans(k)) * scale
        ok = kin[None, :] & (((kk[None, :] < s) & (qpos[:, None] - kk[None, :] <= window)) | (kk[None, :] >= s))
        if CAUSAL:
            ok = ok & (kk[None, :] <= qpos[:, None])
        sc = tl.where(ok, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(OUT + qr[:, None] * (NH * HD) + qh[:, None] * HD + d[None, :], out.to(tl.bfloat16))


@triton.jit
def _dattn_seg_kernel(Q, K, V, OUT, POS, SLOT, window, scale, L, SLOT_ROWS,
                      N: tl.constexpr, G: tl.constexpr, NH: tl.constexpr, HD: tl.constexpr, CAP: tl.constexpr,
                      BK: tl.constexpr, CAUSAL: tl.constexpr, RING: tl.constexpr):
    kvh = tl.program_id(0)
    seg = tl.program_id(1)
    M: tl.constexpr = G * N
    m = tl.arange(0, M)
    qh = kvh * G + m // N
    qr = m % N
    d = tl.arange(0, HD)
    q = tl.load(Q + (qh[:, None] * L + seg * N + qr[:, None]) * HD + d[None, :])
    s = tl.load(POS + seg).to(tl.int32)
    base = kvh.to(tl.int64) * SLOT_ROWS + tl.load(SLOT + seg).to(tl.int64) * CAP
    klen = s + N
    qpos = s + qr
    m_i = tl.full([M], -1e30, tl.float32)
    l_i = tl.zeros([M], tl.float32)
    acc = tl.zeros([M, HD], tl.float32)
    lo = 0
    if RING:
        lo = tl.maximum(s - window, 0) // BK * BK
    for start in range(lo, klen, BK):
        kk = start + tl.arange(0, BK)
        kin = kk < klen
        row = kk % CAP if RING else kk
        k = tl.load(K + (base + row[:, None]) * HD + d[None, :], mask=kin[:, None], other=0.0)
        v = tl.load(V + (base + row[:, None]) * HD + d[None, :], mask=kin[:, None], other=0.0)
        sc = tl.dot(q, tl.trans(k)) * scale
        ok = kin[None, :] & (((kk[None, :] < s) & (qpos[:, None] - kk[None, :] <= window)) | (kk[None, :] >= s))
        if CAUSAL:
            ok = ok & (kk[None, :] <= qpos[:, None])
        sc = tl.where(ok, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(OUT + (seg * N + qr[:, None]) * (NH * HD) + qh[:, None] * HD + d[None, :], out.to(tl.bfloat16))


@triton.jit
def _dconv_gather2_kernel(GOT, DYN, BASE, RES, OUT, rows, D: tl.constexpr, G: tl.constexpr, GS: tl.constexpr,
                          BRANCH: tl.constexpr, HAS_RES: tl.constexpr, BLOCK: tl.constexpr, SEG: tl.constexpr = 0):
    """Fused TP2 all-gather FP32 sum + bf16 rounding + two-tap grouped dynamic conv + residual in 1 launch."""

    row = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = c < D
    r_stride = rows * D
    x0 = tl.load(GOT + row * D + c, mask=ok, other=0.0)
    x1 = tl.load(GOT + r_stride + row * D + c, mask=ok, other=0.0)
    x = (x0 + x1).to(tl.bfloat16).to(tl.float32)
    if SEG > 0:
        has_prev = row % SEG != 0
    else:
        has_prev = row > 0
    p0 = tl.load(GOT + (row - 1) * D + c, mask=ok & has_prev, other=0.0)
    p1 = tl.load(GOT + r_stride + (row - 1) * D + c, mask=ok & has_prev, other=0.0)
    prev = (p0 + p1).to(tl.bfloat16).to(tl.float32)
    grp = c // GS
    d0 = tl.load(DYN + ((row * 2 + BRANCH) * 2) * G + grp, mask=ok, other=0.0).to(tl.float32)
    d1 = tl.load(DYN + ((row * 2 + BRANCH) * 2 + 1) * G + grp, mask=ok, other=0.0).to(tl.float32)
    b0 = tl.load(BASE + (BRANCH * 2) * D + c, mask=ok, other=0.0).to(tl.float32)
    b1 = tl.load(BASE + (BRANCH * 2 + 1) * D + c, mask=ok, other=0.0).to(tl.float32)
    k0 = (b0 + d0).to(tl.bfloat16).to(tl.float32)
    k1 = (b1 + d1).to(tl.bfloat16).to(tl.float32)
    y = (x * k0 + prev * k1).to(tl.bfloat16)
    if HAS_RES:
        r = tl.load(RES + row * D + c, mask=ok, other=0.0).to(tl.float32)
        y = (r + y.to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT + row * D + c, y, mask=ok)


def _dconv(x: torch.Tensor, dyn: torch.Tensor, base: torch.Tensor, branch: int, group_size: int,
           residual: torch.Tensor | None = None, seg: int = 0) -> torch.Tensor:
    rows, d = x.shape
    x = x if x.is_contiguous() else x.contiguous()
    out = torch.empty_like(x)
    block = 1024
    _dconv_kernel[(rows, triton.cdiv(d, block))](
        x, dyn if dyn.is_contiguous() else dyn.contiguous(), base, residual if residual is not None else x,
        out, D=d, G=d // group_size, GS=group_size, BRANCH=branch,
        HAS_RES=residual is not None, BLOCK=block, SEG=seg, num_warps=4,
    )
    return out


def _quantize4_mse(w: torch.Tensor, chunk: int = 8192) -> qmm.Q4:
    """MSE-searched affine 4-bit quantization in groups of 32 along K for the 5-layer DFlash2 drafter weights."""

    mode = os.environ.get("TF_QWEN_DRAFT_QUANT", "mse").strip().lower()
    if mode != "mse":
        return bf16.quantize4(w, chunk=chunk)
    n, k = w.shape
    gs = 32
    words, scales, biases = [], [], []
    clips = torch.linspace(0.84, 1.00, 9, device=w.device)
    for lo in range(0, n, chunk):
        part = w[lo:lo + chunk].float().reshape(-1, k // gs, gs)
        mn0 = part.amin(dim=-1, keepdim=True)
        mx0 = part.amax(dim=-1, keepdim=True)
        mid = 0.5 * (mn0 + mx0)
        half = 0.5 * (mx0 - mn0)
        best_err = torch.full((part.shape[0], part.shape[1]), float("inf"), device=w.device)
        best_s = ((mx0 - mn0) / 15.0).clamp_min(1e-8).squeeze(-1)
        best_b = mn0.squeeze(-1)
        for c in clips:
            mn = mid - c * half
            mx = mid + c * half
            s = ((mx - mn) / 15.0).clamp_min(1e-8).to(torch.bfloat16).float()
            b = mn.to(torch.bfloat16).float()
            q = ((part - b) / s).round().clamp(0, 15)
            err = ((q * s + b) - part).square().sum(dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, s.squeeze(-1), best_s)
            best_b = torch.where(better, b.squeeze(-1), best_b)
        sb = best_s.to(torch.bfloat16)
        bb = best_b.to(torch.bfloat16)
        q = ((part - bb.float().unsqueeze(-1)) / sb.float().unsqueeze(-1)).round().clamp(0, 15).to(torch.uint8).reshape(-1, k)
        packed = (q[:, 1::2] << 4 | q[:, 0::2]).view(torch.uint32)
        words.append(packed)
        scales.append(sb)
        biases.append(bb)
    return qmm.make_q4(torch.cat(words), torch.cat(scales), torch.cat(biases))


def _to_fp8_g64(w_bf16: torch.Tensor):
    from dataclasses import replace
    from tensorfold.cuda.nvfp4.linear import Fp8BlockLinear

    n, k = w_bf16.shape
    wf = w_bf16.float().reshape(n, k // 64, 64)
    sc = (wf.abs().amax(dim=-1) / 448.0).clamp_min(1e-12)
    q = (wf / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(n, k)
    return replace(Fp8BlockLinear.from_rows(q, sc), lane=True)


@triton.jit
def _topk16_stage1_kernel(LOGITS, PART_V, PART_I, V_SIZE, stride_l, BLOCK: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    cols = blk * BLOCK + tl.arange(0, BLOCK)
    ok = cols < V_SIZE
    x = tl.load(LOGITS + row * stride_l + cols, mask=ok, other=float("-inf")).to(tl.float32)
    out_base = (row * tl.num_programs(1) + blk) * K
    for k in tl.static_range(K):
        m = tl.max(x, axis=0)
        idx = tl.min(tl.where(x == m, cols, V_SIZE), axis=0)
        tl.store(PART_V + out_base + k, m)
        tl.store(PART_I + out_base + k, idx)
        x = tl.where(cols == idx, float("-inf"), x)


@triton.jit
def _topk16_stage2_kernel(PART_V, PART_I, CAND_OUT, vocab_offset, N_CAND: tl.constexpr, PAD_CAND: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, PAD_CAND)
    ok = offs < N_CAND
    v = tl.load(PART_V + row * N_CAND + offs, mask=ok, other=float("-inf"))
    idx = tl.load(PART_I + row * N_CAND + offs, mask=ok, other=2147483647)
    for k in tl.static_range(K):
        m = tl.max(v, axis=0)
        best_pos = tl.min(tl.where(v == m, offs, PAD_CAND), axis=0)
        best_id = tl.min(tl.where(offs == best_pos, idx, 2147483647), axis=0)
        tl.store(CAND_OUT + row * (2 * K) + k, m)
        tl.store(CAND_OUT + row * (2 * K) + K + k, (best_id + vocab_offset).to(tl.int32).to(tl.float32, bitcast=True))
        v = tl.where(offs == best_pos, float("-inf"), v)


def _topk16_pack(logits: torch.Tensor, cand_dst: torch.Tensor, vocab_offset: int,
                 part_v: torch.Tensor, part_i: torch.Tensor, k: int = 16) -> None:
    rows, v_size = logits.shape
    blk = 4096
    nb = triton.cdiv(v_size, blk)
    n_cand = nb * k
    pad_cand = triton.next_power_of_2(n_cand)
    _topk16_stage1_kernel[(rows, nb)](logits, part_v, part_i, v_size, logits.stride(0), BLOCK=blk, K=k, num_warps=8)
    _topk16_stage2_kernel[(rows,)](part_v, part_i, cand_dst, int(vocab_offset), N_CAND=n_cand, PAD_CAND=pad_cand, K=k, num_warps=4)


@triton.jit
def _topk16_mapped_stage2_kernel(PART_V, PART_I, VMAP, CAND_OUT, vocab_offset,
                                 N_CAND: tl.constexpr, PAD_CAND: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, PAD_CAND)
    ok = offs < N_CAND
    v = tl.load(PART_V + row * N_CAND + offs, mask=ok, other=float("-inf"))
    idx = tl.load(PART_I + row * N_CAND + offs, mask=ok, other=2147483647)
    for k in tl.static_range(K):
        m = tl.max(v, axis=0)
        best_pos = tl.min(tl.where(v == m, offs, PAD_CAND), axis=0)
        sub_id = tl.min(tl.where(offs == best_pos, idx, 2147483647), axis=0)
        real_id = tl.load(VMAP + sub_id, mask=sub_id < 2147483647, other=0)
        tl.store(CAND_OUT + row * (2 * K) + k, m)
        tl.store(CAND_OUT + row * (2 * K) + K + k, (real_id + vocab_offset).to(tl.int32).to(tl.float32, bitcast=True))
        v = tl.where(offs == best_pos, float("-inf"), v)


@dataclass
class _ActiveVocabBufs:
    lsub: torch.Tensor
    pv: torch.Tensor
    pi: torch.Tensor


class _ActiveVocabHead:
    """Exact 8-bit Fp8BlockLinear over active vocabulary subset (K=147456 = 36*4096) ranked by BPE merge order + DFlash2 codebook activity."""

    def __init__(self, hbf: torch.Tensor, succ: np.ndarray, pred: np.ndarray, dev: torch.device, kvoc: int = 147456) -> None:
        from dataclasses import replace
        from tensorfold.cuda.nvfp4.linear import Fp8BlockLinear

        n_full, k = int(hbf.shape[0]), int(hbf.shape[1])
        kvoc = min(n_full, max(4096, (int(kvoc) // 4096) * 4096))
        self.kvoc, self.k = kvoc, k
        self.blk_sz = 4096
        self.nb = triton.cdiv(kvoc, self.blk_sz)
        self.nc = self.nb * 16
        self.padc = triton.next_power_of_2(self.nc)

        snorm = np.linalg.norm(succ.astype(np.float32), axis=1)
        pnorm = np.linalg.norm(pred.astype(np.float32), axis=1)
        bpe_prior = 3.5 * np.exp(-np.arange(n_full, dtype=np.float32) / 95000.0)
        score = snorm + pnorm + bpe_prior
        if n_full > 248044:
            score[248044:] = 100.0
        keep_ids = np.sort(np.argpartition(score, -kvoc)[-kvoc:]).astype(np.int64)
        keep_dev = torch.from_numpy(keep_ids).to(dev)
        self.vmap = keep_dev.to(torch.int32).contiguous()

        w_sub = hbf.index_select(0, keep_dev)
        wf = w_sub.float().reshape(kvoc, k // 64, 64)
        sc = (wf.abs().amax(dim=-1) / 448.0).clamp_min(1e-12)
        q = (wf / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(kvoc, k)
        self.lin = replace(Fp8BlockLinear.from_rows(q, sc), lane=True)

    def make_bufs(self, max_rows: int, dev: torch.device) -> _ActiveVocabBufs:
        return _ActiveVocabBufs(
            lsub=torch.empty((max_rows, self.kvoc), dtype=torch.bfloat16, device=dev),
            pv=torch.empty((max_rows * self.nc,), dtype=torch.float32, device=dev),
            pi=torch.empty((max_rows * self.nc,), dtype=torch.int32, device=dev),
        )

    def forward_pack(self, h: torch.Tensor, cand_dst: torch.Tensor, vocab_offset: int, bufs: _ActiveVocabBufs) -> None:
        m = h.shape[0]
        self.lin(h, bufs.lsub[:m])
        _topk16_stage1_kernel[(m, self.nb)](
            bufs.lsub[:m], bufs.pv, bufs.pi, self.kvoc, bufs.lsub.stride(0),
            BLOCK=self.blk_sz, K=16, num_warps=8,
        )
        _topk16_mapped_stage2_kernel[(m,)](
            bufs.pv, bufs.pi, self.vmap, cand_dst, int(vocab_offset),
            N_CAND=self.nc, PAD_CAND=self.padc, K=16, num_warps=4,
        )


def _mm(x: torch.Tensor, w: Any, xs: torch.Tensor | None = None, *, f32: bool = False) -> torch.Tensor:
    if isinstance(w, qmm.Q4):
        return qmm.matmul(x, w, xs, f32=f32)
    y = w(x)
    return y.float() if f32 else y


def _prefill_mm(x: torch.Tensor, w: Any) -> torch.Tensor:
    if isinstance(w, qmm.Q4):
        return qmm.prefill_matmul(x, w)
    return w.prefill(x)


def _embed_1(w: Weights, ids: torch.Tensor, out: torch.Tensor) -> None:
    if len(w.embed) == 1:
        exl3_mm.embed(ids, w.embed[0], w.cfg.hidden, 1, out)
    else:
        glue.embed(ids, *w.embed, w.cfg.hidden, copies=1, out=out)


def _draft_parts(heads: int, kv_heads: int, inter: int, world: int) -> tuple[list[int], list[int], list[int]]:
    if world == 1:
        return [heads], [kv_heads], [inter]
    g = heads // kv_heads
    kvs = [kv_heads // world + (1 if r < kv_heads % world else 0) for r in range(world)]
    qs = [k * g for k in kvs]
    u = inter // 128
    us = [u // world + (1 if r < u % world else 0) for r in range(world)]
    mlps = [x * 128 for x in us]
    return qs, kvs, mlps


class BadCandidates(RuntimeError):
    pass


def merge_candidates(g: torch.Tensor, proj: torch.Tensor, k: int,
                     vocab: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = torch.cat([g[r, :, :k] for r in range(g.shape[0])], dim=1).numpy().astype(np.float64)
    tokens = torch.cat([g[r, :, k:].contiguous().view(torch.int32) for r in range(g.shape[0])],
                       dim=1).numpy().astype(np.int64)
    if vocab is not None and tokens.size and (int(tokens.min()) < 0 or int(tokens.max()) >= vocab):
        bad = tokens[(tokens < 0) | (tokens >= vocab)]
        raise BadCandidates(f"{bad.size} of {tokens.size} candidate ids outside vocab {vocab}: first={int(bad[0])}")
    if g.shape[0] > 1:
        order = np.lexsort((tokens, -values), axis=-1)[:, :k]
        values = np.take_along_axis(values, order, axis=1)
        tokens = np.take_along_axis(tokens, order, axis=1)
    return tokens, values, proj.numpy().astype(np.float64)


def _ring_slots(drafter, n: int) -> torch.Tensor:
    lo = max(0, n - drafter.window - 1)
    idx = torch.arange(lo, n, device=drafter.kc[0].device)
    return idx % drafter.ring if drafter.ring else idx


def snapshot_context(ctx, n: int | None = None) -> dict[str, Any]:
    end = ctx.context_end if n is None else int(n)
    if end <= 0:
        return {"end": 0, "rows": None}
    idx = _ring_slots(ctx, end)
    rows = [c.index_select(1, idx).clone() for c in ctx.kc] + [c.index_select(1, idx).clone() for c in ctx.vc]
    return {"end": end, "rows": rows}


def restore_context(ctx, snap: dict[str, Any] | None) -> None:
    if not snap or int(snap.get("end", 0)) <= 0:
        ctx.reset()
        return
    end = int(snap["end"])
    rows = snap.get("rows")
    if rows:
        idx = _ring_slots(ctx, end)
        caches = list(ctx.kc) + list(ctx.vc)
        for c, r in zip(caches, rows):
            c.index_copy_(1, idx, r)
    ctx.context_end = end
    ctx.pos_dev.fill_(end)


@dataclass
class DraftLayer:
    in_norm: torch.Tensor
    post_norm: torch.Tensor
    a_base: torch.Tensor
    a_kp: qmm.Q4
    m_base: torch.Tensor
    m_kp: qmm.Q4
    qkv: qmm.Q4
    kv: qmm.Q4
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    o: qmm.Q4
    gu: qmm.Q4
    down: qmm.Q4


class Drafter:
    """Solo DFlash2 drafter (also holds shared weights for MultiDrafter)."""

    def __init__(self, draft_dir: str | Path, w: Weights, *, block: int | None = None, capacity: int = 2560,
                 tap_rows: int = 8, ring: bool = True, alloc_kv: bool = True) -> None:
        path = Path(draft_dir)
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        dc = cfg["dflash_config"]
        self.w = w
        self.dev = w.device
        self.rank = int(w.meta.get("rank", 0))
        self.world = int(w.meta.get("world", 1))
        self.vocab_offset = int(w.meta.get("vocab_offset", 0))
        self.D = int(cfg["hidden_size"])
        self.hd = int(cfg["head_dim"])
        heads, kv_heads = int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"])
        qs, kvs, mlps = _draft_parts(heads, kv_heads, int(cfg["intermediate_size"]), self.world)
        self.heads, self.kvh = qs[self.rank], kvs[self.rank]
        q0, kv0 = sum(qs[:self.rank]), sum(kvs[:self.rank])
        self.eps = float(cfg["rms_norm_eps"])
        theta = float(cfg["rope_parameters"]["rope_theta"])
        self.mask_id = int(dc["mask_token_id"])
        self.gs = int(dc["conv_group_size"])
        if int(dc["conv_kernel_size"]) != 2:
            raise ValueError("only two-tap DFlash2 convolutions are supported")
        self.block = int(block or dc["block_size"])
        self.top_k = int(dc["selector_top_k"])
        self.tap_layers = tuple(int(i) for i in dc["target_layer_ids"])
        self.window = int(cfg["sliding_window"]) - 1
        self.causal = bool(cfg.get("is_causal", False))
        self.inter = mlps[self.rank]
        m0 = sum(mlps[:self.rank])
        H, KV, hd = self.heads, self.kvh, self.hd
        dev = self.dev

        def gpu(t: torch.Tensor) -> torch.Tensor:
            return t.to(dev, torch.bfloat16).contiguous()

        use_fp8_draft = self.world == 1 and os.environ.get("TF_QWEN_DRAFT_FP8", "1").strip().lower() not in ("0", "off", "false", "no")
        qfn = _to_fp8_g64 if use_fp8_draft else _quantize4_mse
        sf = SafePreadv(path / "model.safetensors")
        try:
            self.fc = qfn(gpu(sf.get("fc.weight")))
            self.hidden_norm = gpu(sf.get("hidden_norm.weight"))
            self.norm = gpu(sf.get("norm.weight"))
            self.hproj = gpu(sf.get("candidate_selector.hidden_projection.weight"))
            self.pred = sf.get("candidate_selector.predecessor_codebook").float().numpy().copy()
            self.succ = sf.get("candidate_selector.successor_codebook").float().numpy().copy()
            self.layers: list[DraftLayer] = []
            for i in range(int(cfg["num_hidden_layers"])):
                p = f"layers.{i}."
                q = sf.get(p + "self_attn.q_proj.weight")[q0 * hd:(q0 + H) * hd]
                k = sf.get(p + "self_attn.k_proj.weight")[kv0 * hd:(kv0 + KV) * hd]
                v = sf.get(p + "self_attn.v_proj.weight")[kv0 * hd:(kv0 + KV) * hd]
                o = sf.get(p + "self_attn.o_proj.weight")[:, q0 * hd:(q0 + H) * hd]
                g = sf.get(p + "mlp.gate_proj.weight")[m0:m0 + self.inter]
                u = sf.get(p + "mlp.up_proj.weight")[m0:m0 + self.inter]
                dn = sf.get(p + "mlp.down_proj.weight")[:, m0:m0 + self.inter]
                self.layers.append(DraftLayer(
                    in_norm=gpu(sf.get(p + "input_layernorm.weight")),
                    post_norm=gpu(sf.get(p + "post_attention_layernorm.weight")),
                    a_base=gpu(sf.get(p + "attention_conv.base_kernel")),
                    a_kp=qfn(gpu(sf.get(p + "attention_conv.kernel_projection.weight"))),
                    m_base=gpu(sf.get(p + "mlp_conv.base_kernel")),
                    m_kp=qfn(gpu(sf.get(p + "mlp_conv.kernel_projection.weight"))),
                    qkv=qfn(gpu(torch.cat((q, k, v)))),
                    kv=qfn(gpu(torch.cat((k, v)))),
                    q_norm=gpu(sf.get(p + "self_attn.q_norm.weight")),
                    k_norm=gpu(sf.get(p + "self_attn.k_norm.weight")),
                    o=qfn(gpu(o)),
                    gu=qfn(gpu(torch.cat((g, u)))),
                    down=qfn(gpu(dn)),
                ))
        finally:
            sf.close(drop_cache=True)
        torch.cuda.empty_cache()

        self.inv_freq = 1.0 / theta ** (torch.arange(hd // 2, device=dev, dtype=torch.float32) * 2 / hd)
        self.capacity = capacity
        rows = draft_ring_rows(self.window, self.block) if ring and self.window >= 0 else 0
        self.ring = rows if 0 < rows < capacity + self.block else 0
        self.cap = self.ring or capacity + self.block
        if alloc_kv:
            self.kc = [torch.zeros((KV, self.cap, hd), dtype=torch.bfloat16, device=dev) for _ in self.layers]
            self.vc = [torch.zeros((KV, self.cap, hd), dtype=torch.bfloat16, device=dev) for _ in self.layers]
        else:
            self.kc, self.vc = [], []
        self.pos_dev = torch.zeros((1,), dtype=torch.int64, device=dev)
        self.context_end = 0
        n = self.block
        self.ids = torch.full((n,), self.mask_id, dtype=torch.int32, device=dev)
        self.ids_host = torch.zeros((1,), dtype=torch.int32, pin_memory=torch.cuda.is_available())
        self.ar = torch.arange(max(64, n), device=dev)
        self.tap_in = torch.zeros((64, len(self.tap_layers) * self.D), dtype=torch.bfloat16, device=dev)
        self.gathered = self.world if self.world > 1 and w.comm is not None else 1
        self.cand_n = self.gathered * (n - 1) * 2 * self.top_k
        cuda = torch.cuda.is_available()
        self.cand = torch.zeros((self.cand_n + (n - 1) * self.hproj.shape[0],), dtype=torch.float32, device=dev)
        self.cand_host = torch.zeros(self.cand.shape, dtype=torch.float32, pin_memory=cuda)
        self.cand_ready = torch.cuda.Event() if cuda else None
        self.packed = self.cand[:self.cand_n].view(self.gathered, n - 1, 2 * self.top_k)
        self.proj = self.cand[self.cand_n:].view(n - 1, self.hproj.shape[0])
        self.pool = None
        self.block_graph = None
        self.tap_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.tap_rows = min(max(self.block, int(tap_rows)), self.tap_in.shape[0])
        max_r = max(self.block * 24, self.tap_rows)
        self.row_part = torch.empty((max_r, self.D), dtype=torch.float32, device=dev)
        self.row_got = torch.empty((self.world * max_r * self.D,), dtype=torch.float32, device=dev)
        nb_tk = triton.cdiv(self.succ.shape[0], 4096)
        self._tk_pv = torch.empty(((n - 1) * nb_tk * self.top_k,), dtype=torch.float32, device=dev)
        self._tk_pi = torch.empty(((n - 1) * nb_tk * self.top_k,), dtype=torch.int32, device=dev)
        self.svd_head: _ActiveVocabHead | None = None
        self._svd_bufs: _ActiveVocabBufs | None = None
        _av_k = int(os.environ.get("TF_QWEN_ACTIVE_VOCAB", "147456"))
        use_av_dhead = (
            self.world == 1 and self.gathered == 1 and self.top_k == 16 and dev.type == "cuda"
            and w.draft_head is None and 0 < _av_k < self.succ.shape[0]
        )
        mdir_str = w.meta.get("model_dir", "") if isinstance(getattr(w, "meta", None), dict) else ""
        if use_av_dhead and mdir_str:
            vocab_st = Path(mdir_str) / "dense" / "exlr8-vocab.safetensors"
            if vocab_st.is_file():
                _vf = SafePreadv(vocab_st)
                try:
                    _hbf = _vf.get("lm_head.weight").to(dev, dtype=torch.bfloat16).contiguous()
                    self.svd_head = _ActiveVocabHead(_hbf, self.succ, self.pred, dev, kvoc=_av_k)
                    self._svd_bufs = self.svd_head.make_bufs(n - 1, dev)
                    del _hbf
                finally:
                    _vf.close(drop_cache=True)
                torch.cuda.empty_cache()

    def nbytes(self) -> int:
        total = sum(q.nbytes() for L in self.layers for q in (L.a_kp, L.m_kp, L.qkv, L.kv, L.o, L.gu, L.down))
        return total + self.fc.nbytes() + 2 * sum(t.numel() * 2 for t in self.kc)

    def reset(self) -> None:
        self.context_end = 0
        self.pos_dev.zero_()

    def snapshot(self, n: int | None = None) -> dict[str, Any]:
        return snapshot_context(self, n)

    def restore(self, snap: dict[str, Any] | None) -> None:
        restore_context(self, snap)

    def _slots(self, n: int) -> torch.Tensor:
        idx = self.pos_dev + self.ar[:n]
        return idx % self.ring if self.ring else idx

    def _rotary(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        pos = (self.pos_dev + self.ar[:rows]).to(torch.float32)
        phase = pos[:, None] * self.inv_freq[None, :]
        return phase.cos().contiguous(), phase.sin().contiguous()

    def _prep(self, qkv: torch.Tensor, L: DraftLayer, cos: torch.Tensor, sin: torch.Tensor, heads: int):
        rows = qkv.shape[0]
        hd = self.hd
        q = torch.empty((heads, rows, hd), dtype=torch.bfloat16, device=self.dev) if heads else qkv
        k = torch.empty((self.kvh, rows, hd), dtype=torch.bfloat16, device=self.dev)
        v = torch.empty_like(k)
        _prep_kernel[(rows, heads + 2 * self.kvh)](
            qkv, L.q_norm, L.k_norm, cos, sin, q, k, v, rows, qkv.stride(0),
            self.eps, H=heads, HKV=self.kvh, HALF=hd // 2, num_warps=1,
        )
        return q, k, v

    def _norm(self, x: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rows = x.shape[0]
        out = torch.empty((rows, self.D), dtype=torch.bfloat16, device=self.dev)
        xs = torch.empty((rows, self.D // 32), dtype=torch.float32, device=self.dev)
        glue.rmsnorm(x, weight, self.eps, out=out, xs=xs)
        return out, xs

    def _row(self, x: torch.Tensor, q: Any, xs: torch.Tensor | None = None) -> torch.Tensor:
        xb = x if x.is_contiguous() else x.contiguous()
        if self.world == 1 or self.w.comm is None:
            if isinstance(q, qmm.Q4):
                return _mm(xb, q, xs, f32=True).to(torch.bfloat16)
            return _mm(xb, q, xs, f32=False)
        part = _mm(xb, q, xs, f32=True)
        got = torch.empty((self.world * part.numel(),), dtype=torch.float32, device=self.dev)
        self.w.comm.all_gather(part.reshape(-1), got)
        g = got.view(self.world, *part.shape)
        acc = g[0].clone()
        for i in range(1, self.world):
            acc += g[i]
        return acc.to(torch.bfloat16)

    def _row_dconv(self, x: torch.Tensor, q: qmm.Q4, xs: torch.Tensor | None, dyn: torch.Tensor, base: torch.Tensor,
                   branch: int, residual: torch.Tensor | None = None, seg: int = 0) -> torch.Tensor:
        rows = x.shape[0]
        if self.world == 2 and self.w.comm is not None and rows <= self.row_part.shape[0]:
            xb = x if x.is_contiguous() else x.contiguous()
            part = self.row_part[:rows]
            qmm.matmul(xb, q, xs, out=part, f32=True)
            got = self.row_got[:2 * rows * self.D]
            self.w.comm.all_gather(part.view(-1), got)
            out = torch.empty((rows, self.D), dtype=torch.bfloat16, device=self.dev)
            _dconv_gather2_kernel[(rows, triton.cdiv(self.D, 1024))](
                got, dyn if dyn.is_contiguous() else dyn.contiguous(), base,
                residual if residual is not None else out, out, rows,
                D=self.D, G=self.D // self.gs, GS=self.gs, BRANCH=branch,
                HAS_RES=residual is not None, BLOCK=1024, SEG=seg, num_warps=4,
            )
            return out
        return _dconv(self._row(x, q, xs), dyn, base, branch, self.gs, residual, seg=seg)

    def _layer(self, i: int, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        L = self.layers[i]
        rows = x.shape[0]
        normed, xs = self._norm(x, L.in_norm)
        dyn = _mm(normed, L.a_kp, xs)
        q, k, v = self._prep(_mm(_dconv(normed, dyn, L.a_base, 0, self.gs), L.qkv), L, cos, sin, self.heads)
        self.kc[i].index_copy_(1, idx, k)
        self.vc[i].index_copy_(1, idx, v)
        out = torch.empty((rows, self.heads * self.hd), dtype=torch.bfloat16, device=self.dev)
        _dattn_kernel[(self.kvh,)](
            q, self.kc[i], self.vc[i], out, self.pos_dev, self.window, self.hd ** -0.5,
            N=rows, G=self.heads // self.kvh, NH=self.heads, HD=self.hd, CAP=self.cap, BK=64,
            CAUSAL=self.causal, RING=bool(self.ring), num_warps=4,
        )
        x = self._row_dconv(out, L.o, None, dyn, L.a_base, 1, x)
        normed, xs = self._norm(x, L.post_norm)
        dyn = _mm(normed, L.m_kp, xs)
        gu = _mm(_dconv(normed, dyn, L.m_base, 0, self.gs), L.gu)
        act = torch.empty((rows, self.inter), dtype=torch.bfloat16, device=self.dev)
        axs = torch.empty((rows, self.inter // 32), dtype=torch.float32, device=self.dev)
        _swiglu32(gu, act, axs)
        return self._row_dconv(act, L.down, axs, dyn, L.m_base, 1, x)

    def _taps_compute(self, n: int) -> None:
        ctx, _ = self._norm(_mm(self.tap_in[:n], self.fc), self.hidden_norm)
        cos, sin = self._rotary(n)
        idx = self._slots(n)
        for i, L in enumerate(self.layers):
            _, k, v = self._prep(_mm(ctx, L.kv), L, cos, sin, 0)
            self.kc[i].index_copy_(1, idx, k)
            self.vc[i].index_copy_(1, idx, v)
        self.pos_dev += n

    def advance_empty(self, n: int) -> None:
        """Advance DFlash2 position past `n` prompt rows that will be overwritten by the sliding ring buffer."""
        if n <= 0:
            return
        if self.context_end + n > self.capacity:
            raise ValueError("drafter context past its capacity")
        self.context_end += n
        self.pos_dev += n

    def _taps_prefill(self, part: torch.Tensor) -> None:
        """Batched prefill tap absorption for `n <= ring` rows in a single pass."""
        n = part.shape[0]
        if self.context_end + n > self.capacity:
            raise ValueError("drafter context past its capacity")
        xb = part if part.is_contiguous() else part.contiguous()
        ctx, _ = self._norm(_prefill_mm(xb, self.fc), self.hidden_norm)
        pos = torch.arange(self.context_end, self.context_end + n, device=self.dev, dtype=torch.int64)
        phase = pos.to(torch.float32)[:, None] * self.inv_freq[None, :]
        cos, sin = phase.cos().contiguous(), phase.sin().contiguous()
        idx = pos % self.ring if self.ring else pos
        for i, L in enumerate(self.layers):
            _, k, v = self._prep(_prefill_mm(ctx, L.kv), L, cos, sin, 0)
            self.kc[i].index_copy_(1, idx, k)
            self.vc[i].index_copy_(1, idx, v)
        self.context_end += n
        self.pos_dev.fill_(self.context_end)

    @torch.no_grad()
    def add_taps(self, taps: torch.Tensor) -> None:
        total = taps.shape[0]
        if total == 0:
            return
        if self.ring > 0 and total > self.ring:
            skip = total - self.ring
            self.advance_empty(skip)
            taps = taps[skip:]
            total = taps.shape[0]
        if total > self.tap_rows:
            step = self.ring if self.ring > 0 else 2048
            for start in range(0, total, step):
                self._taps_prefill(taps[start:start + step])
            return
        for start in range(0, total, self.tap_in.shape[0]):
            part = taps[start:start + self.tap_in.shape[0]]
            n = part.shape[0]
            if self.context_end + n > self.capacity:
                raise ValueError("drafter context past its capacity")
            self.tap_in[:n].copy_(part)
            g = self.tap_graphs.get(n)
            if g is not None:
                g.replay()
            else:
                self._taps_compute(n)
            self.context_end += n

    def _block_compute(self) -> None:
        n = self.block
        x = torch.empty((n, self.D), dtype=torch.bfloat16, device=self.dev)
        _embed_1(self.w, self.ids, x)
        cos, sin = self._rotary(n)
        idx = self._slots(n)
        for i in range(len(self.layers)):
            x = self._layer(i, x, cos, sin, idx)
        h, hs = self._norm(x[1:], self.norm)
        if self.svd_head is not None and self._svd_bufs is not None and self.gathered == 1 and self.top_k == 16:
            self.svd_head.forward_pack(h, self.cand[:self.cand_n], self.vocab_offset, self._svd_bufs)
        else:
            dhead = self.w.draft_head if self.w.draft_head is not None else self.w.head
            logits = _mm(h, dhead, hs) if isinstance(dhead, qmm.Q4) else dhead(h)
            if self.gathered == 1 and self.top_k == 16 and logits.shape[1] <= 1048576:
                _topk16_pack(logits, self.cand[:self.cand_n], self.vocab_offset, self._tk_pv, self._tk_pi, 16)
            else:
                vals, local = torch.topk(logits.float(), self.top_k, dim=-1)
                gids = (local + self.vocab_offset).to(torch.int32)
                packed = torch.cat([vals, gids.view(torch.float32)], dim=1).contiguous()
                if self.gathered > 1:
                    self.w.comm.all_gather(packed.view(-1), self.cand[:self.cand_n])
                else:
                    self.cand[:self.cand_n].copy_(packed.view(-1))
        self.proj.copy_(F.linear(h, self.hproj).float())

    @torch.no_grad()
    def capture(self, pool=None) -> int:
        if not self.kc:
            return 0
        self.pool = pool or torch.cuda.graph_pool_handle()
        self.reset()
        self.tap_in.zero_()
        self.ids[0] = 0
        count = 0

        def cap_one(fn):
            nonlocal count
            torch.cuda.synchronize()
            gc.collect()
            g = torch.cuda.CUDAGraph()
            en = gc.isenabled()
            gc.disable()
            try:
                with torch.cuda.graph(g, pool=self.pool, capture_error_mode="thread_local"):
                    fn()
            finally:
                if en:
                    gc.enable()
            torch.cuda.synchronize()
            count += 1
            return g

        for n in range(1, self.tap_rows + 1):
            for _ in range(2):
                self._taps_compute(n)
            self.tap_graphs[n] = cap_one(lambda n=n: self._taps_compute(n))
            self.reset()
        for _ in range(2):
            self._block_compute()
        self.block_graph = cap_one(self._block_compute)
        self.reset()
        return count

    @torch.no_grad()
    def candidates(self, pending: int, depth: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.ids_host[0] = pending
        self.ids[:1].copy_(self.ids_host, non_blocking=True)
        if self.block_graph is not None:
            self.block_graph.replay()
        else:
            self._block_compute()
        vocab = self.succ.shape[0]
        for attempt in (0, 1):
            if self.cand_ready is not None:
                self.cand_host.copy_(self.cand, non_blocking=True)
                self.cand_ready.record()
                self.cand_ready.synchronize()
            else:
                self.cand_host.copy_(self.cand)
            g = self.cand_host[:self.cand_n].view(self.gathered, self.block - 1, 2 * self.top_k)[:, :depth]
            proj = self.cand_host[self.cand_n:].view(self.block - 1, -1)[:depth]
            try:
                return merge_candidates(g, proj, self.top_k, vocab)
            except BadCandidates as e:
                if attempt:
                    raise
                print(f"[tensorfold] drafter: {e}; retrying sync copy", file=sys.stderr, flush=True)
                torch.cuda.synchronize()
        raise AssertionError("unreachable")

    def chain(self, tokens: np.ndarray, values: np.ndarray, proj: np.ndarray, anchor: int, first: int,
              sampling: Sampling | None, confidence: float = 0.0, *, beta: float = 0.0,
              cost_slope: float = 0.0) -> list[int]:
        depth = tokens.shape[0]
        sampled = sampling is not None and sampling.temperature > 0
        temp = float(sampling.temperature) if sampled else 1.0
        noise = None
        if sampled:
            noise = -np.log(-np.log(uniform_rows(sampling.seed, first + np.arange(depth), tokens)))
        noisy = beta > 0
        edge_w = float(ACTIVE_DFLASH["edge"])
        noise_w = float(ACTIVE_DFLASH["noise"])
        fnc_zero = float(ACTIVE_DFLASH["fnc_zero"])
        out: list[int] = []
        confs: list[float] = []
        prev, cum = anchor, 1.0
        for d in range(depth):
            edge = self.succ[tokens[d]].astype(np.float64) @ (self.pred[prev].astype(np.float64) * proj[d])
            score = (values[d] + edge_w * edge) / temp
            pick = score + noise_w * noise[d] if noise is not None else score
            j = int(np.argmax(pick))
            if cost_slope > 0.0:
                if noisy:
                    c = noisy_confidence(score, noise[d] if noise is not None else None, j, beta)
                else:
                    p = np.exp(score - score.max())
                    c = float(p[j] / p.sum())
                confs.append(c)
            elif noisy:
                c = noisy_confidence(score, noise[d] if noise is not None else None, j, beta)
                if d == 0 and fnc_zero > 0.0 and c < fnc_zero:
                    return []
                cum *= c
                if d > 0 and cum < confidence:
                    break
            elif confidence > 0:
                p = np.exp(score - score.max())
                cum *= float(p[j] / p.sum())
                if d > 0 and cum < confidence:
                    break
            prev = int(tokens[d, j])
            out.append(prev)
        if cost_slope > 0.0:
            k_best = best_depth(
                confs, cost_slope,
                decay=float(ACTIVE_DFLASH.get("decay", 1.0)),
                k1_floor=float(ACTIVE_DFLASH.get("k1_floor", 0.0)),
            )
            return out[:k_best]
        return out

    def propose(self, pending: int, room: int, sampling: Sampling | None,
                policy: DFlashPolicy | None = None) -> list[int]:
        pol = policy or DFlashPolicy.parse(str(ACTIVE_DFLASH["policy"]), self.block - 1)
        depth = min(room, pol.max_depth, self.block - 1)
        if depth < 1 or self.context_end == 0:
            return []
        tokens, values, proj = self.candidates(pending, depth)
        return self.chain(tokens, values, proj, pending, self.context_end + 1, sampling,
                          pol.confidence, beta=pol.beta, cost_slope=pol.cost_slope)


# -- Multi-stream DFlash2 ---------------------------------------------------------------------------------------------

@dataclass
class DraftRequest:
    ctx: "DraftContext"
    pending: int
    room: int
    sampling: Sampling | None = None
    policy: DFlashPolicy | None = None


class DraftContext:
    """One stream's ring KV slice inside MultiDrafter."""

    def __init__(self, owner: "MultiDrafter", slot: int) -> None:
        d = owner.d
        self.owner, self.slot = owner, slot
        self.ring, self.window, self.block, self.capacity = d.ring, d.window, d.block, d.capacity
        self.tap_layers = d.tap_layers
        cap = owner.cap
        self.kc = [c[:, slot * cap:(slot + 1) * cap] for c in owner.kc]
        self.vc = [c[:, slot * cap:(slot + 1) * cap] for c in owner.vc]
        self.pos_dev = owner.pos[slot:slot + 1]
        self.context_end = 0

    def reset(self) -> None:
        self.context_end = 0
        self.pos_dev.zero_()

    def snapshot(self, n: int | None = None) -> dict[str, Any]:
        return snapshot_context(self, n)

    def restore(self, snap: dict[str, Any] | None) -> None:
        restore_context(self, snap)

    def copy_from(self, other: "DraftContext") -> None:
        if self is other:
            return
        for a, b in zip(self.kc, other.kc):
            a.copy_(b)
        for a, b in zip(self.vc, other.vc):
            a.copy_(b)
        self.context_end = other.context_end
        self.pos_dev.fill_(other.context_end)

    def copy_prefix(self, other: "DraftContext", pos: int) -> None:
        if pos <= 0 or other.context_end < pos:
            self.reset()
            return
        snap = snapshot_context(other, pos)
        restore_context(self, snap)

    def add_taps(self, taps: torch.Tensor) -> None:
        if taps.shape[0] > 0:
            self.owner.commit([(self, taps)])

    def advance_empty(self, n: int) -> None:
        if n <= 0:
            return
        if self.context_end + n > self.capacity:
            raise ValueError("drafter context past its capacity")
        self.context_end += n
        self.pos_dev.fill_(self.context_end)

    def propose(self, pending: int, room: int, sampling: Sampling | None,
                policy: DFlashPolicy | None = None) -> list[int]:
        return self.owner.propose([DraftRequest(self, pending, room, sampling, policy)])[0]


class MultiDrafter:
    """Batched multi-stream DFlash2 drafter sharing one Drafter's weights with CUDA graphs."""

    def __init__(self, drafter: Drafter, streams: int = 4, *, tap_rows: int | None = None) -> None:
        d = self.d = drafter
        self.streams = streams
        self.dev = d.dev
        self.block = d.block
        self.cap = d.cap
        n = self.block
        rows = max(64, streams * (tap_rows or d.tap_rows))
        self.t_max = -(-rows // n) * n
        self.trash = self.t_max
        self.slot_rows = streams * self.cap + self.trash
        KV, hd = d.kvh, d.hd
        self.kc = [torch.zeros((KV, self.slot_rows, hd), dtype=torch.bfloat16, device=self.dev) for _ in d.layers]
        self.vc = [torch.zeros((KV, self.slot_rows, hd), dtype=torch.bfloat16, device=self.dev) for _ in d.layers]
        self.pos = torch.zeros((streams + 1,), dtype=torch.int64, device=self.dev)
        self.contexts = [DraftContext(self, i) for i in range(streams)]
        pinned = torch.cuda.is_available()
        self.b_meta = torch.zeros((3 * streams,), dtype=torch.int64, device=self.dev)
        self.b_host = torch.zeros((3 * streams,), dtype=torch.int64, pin_memory=pinned)
        self.ids = torch.full((streams * n,), d.mask_id, dtype=torch.int32, device=self.dev)
        self.ar = torch.arange(max(64, n), device=self.dev)
        T = self.t_max
        self.t_meta = torch.zeros((2 * T + 2 * streams,), dtype=torch.int64, device=self.dev)
        self.t_host = torch.zeros((2 * T + 2 * streams,), dtype=torch.int64, pin_memory=pinned)
        self.t_ready = torch.cuda.Event() if pinned else None
        self.tap_in = torch.zeros((T, d.tap_in.shape[1]), dtype=torch.bfloat16, device=self.dev)
        m = n - 1
        self.cand_n = d.gathered * streams * m * 2 * d.top_k
        self.cand = torch.zeros((self.cand_n + streams * m * d.hproj.shape[0],), dtype=torch.float32, device=self.dev)
        self.cand_host = torch.zeros(self.cand.shape, dtype=torch.float32, pin_memory=pinned)
        self.cand_ready = torch.cuda.Event() if pinned else None
        self.proj = self.cand[self.cand_n:].view(streams * m, d.hproj.shape[0])
        self.pool = None
        self.block_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.tap_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.buckets = list(range(n, T + 1, n))
        nb_tk = triton.cdiv(d.succ.shape[0], 4096)
        self._tk_pv = torch.empty((streams * m * nb_tk * d.top_k,), dtype=torch.float32, device=self.dev)
        self._tk_pi = torch.empty((streams * m * nb_tk * d.top_k,), dtype=torch.int32, device=self.dev)
        self._svd_bufs = d.svd_head.make_bufs(streams * m, self.dev) if getattr(d, "svd_head", None) is not None else None

    def nbytes(self) -> int:
        return 2 * sum(t.numel() * 2 for t in self.kc)

    def reset(self) -> None:
        for c in self.contexts:
            c.reset()

    def _rotary(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        phase = pos.to(torch.float32)[:, None] * self.d.inv_freq[None, :]
        return phase.cos().contiguous(), phase.sin().contiguous()

    def _local(self, pos: torch.Tensor) -> torch.Tensor:
        return pos % self.d.ring if self.d.ring else pos

    def _layer(self, i: int, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, idx: torch.Tensor, S: int,
               pos: torch.Tensor, slot: torch.Tensor) -> torch.Tensor:
        d = self.d
        L = d.layers[i]
        n = self.block
        rows = x.shape[0]
        normed, xs = d._norm(x, L.in_norm)
        dyn = _mm(normed, L.a_kp, xs)
        q, k, v = d._prep(_mm(_dconv(normed, dyn, L.a_base, 0, d.gs, seg=n), L.qkv), L, cos, sin, d.heads)
        self.kc[i].index_copy_(1, idx, k)
        self.vc[i].index_copy_(1, idx, v)
        out = torch.empty((rows, d.heads * d.hd), dtype=torch.bfloat16, device=self.dev)
        _dattn_seg_kernel[(d.kvh, S)](
            q, self.kc[i], self.vc[i], out, pos, slot, d.window, d.hd ** -0.5, rows,
            self.slot_rows, N=n, G=d.heads // d.kvh, NH=d.heads, HD=d.hd, CAP=self.cap,
            BK=64, CAUSAL=d.causal, RING=bool(d.ring), num_warps=4,
        )
        x = d._row_dconv(out, L.o, None, dyn, L.a_base, 1, x, seg=n)
        normed, xs = d._norm(x, L.post_norm)
        dyn = _mm(normed, L.m_kp, xs)
        gu = _mm(_dconv(normed, dyn, L.m_base, 0, d.gs, seg=n), L.gu)
        act = torch.empty((rows, d.inter), dtype=torch.bfloat16, device=self.dev)
        axs = torch.empty((rows, d.inter // 32), dtype=torch.float32, device=self.dev)
        _swiglu32(gu, act, axs)
        return d._row_dconv(act, L.down, axs, dyn, L.m_base, 1, x, seg=n)

    def _block_compute(self, S: int) -> None:
        d, w = self.d, self.d.w
        n, St = self.block, self.streams
        pend, slot, pos = self.b_meta[:S], self.b_meta[St:St + S], self.b_meta[2 * St:2 * St + S]
        self.ids.view(St, n)[:S, 0].copy_(pend)
        rowpos = (pos[:, None] + self.ar[:n][None, :]).reshape(-1)
        idx = (slot[:, None] * self.cap + self._local(rowpos).view(S, n)).reshape(-1)
        R = S * n
        x = torch.empty((R, d.D), dtype=torch.bfloat16, device=self.dev)
        _embed_1(w, self.ids[:R], x)
        cos, sin = self._rotary(rowpos)
        for i in range(len(d.layers)):
            x = self._layer(i, x, cos, sin, idx, S, pos, slot)
        m, k = n - 1, d.top_k
        h, hs = d._norm(x.view(S, n, d.D)[:, 1:].reshape(S * m, d.D), d.norm)
        size = d.gathered * S * m * 2 * k
        if getattr(d, "svd_head", None) is not None and self._svd_bufs is not None and d.gathered == 1 and k == 16:
            d.svd_head.forward_pack(h, self.cand[:size], d.vocab_offset, self._svd_bufs)
        else:
            dhead = w.draft_head if w.draft_head is not None else w.head
            raw_logits = _mm(h, dhead, hs) if isinstance(dhead, qmm.Q4) else dhead(h)
            if d.gathered == 1 and k == 16 and raw_logits.shape[1] <= 1048576:
                _topk16_pack(raw_logits, self.cand[:size], d.vocab_offset, self._tk_pv, self._tk_pi, 16)
            else:
                logits = raw_logits.float()
                vals, local = torch.topk(logits, k, dim=-1)
                gids = (local + d.vocab_offset).to(torch.int32)
                packed = torch.cat([vals, gids.view(torch.float32)], dim=1)
                if d.gathered > 1:
                    w.comm.all_gather(packed.view(-1), self.cand[:size])
                else:
                    self.cand[:size].copy_(packed.view(-1))
        self.proj[:S * m].copy_(F.linear(h, d.hproj).float())

    def _taps_compute(self, T: int) -> None:
        d, St, Tm = self.d, self.streams, self.t_max
        pos, idx = self.t_meta[:T], self.t_meta[Tm:Tm + T]
        ctx, _ = d._norm(_mm(self.tap_in[:T], d.fc), d.hidden_norm)
        cos, sin = self._rotary(pos)
        for i, L in enumerate(d.layers):
            _, k, v = d._prep(_mm(ctx, L.kv), L, cos, sin, 0)
            self.kc[i].index_copy_(1, idx, k)
            self.vc[i].index_copy_(1, idx, v)
        self.pos.index_copy_(0, self.t_meta[2 * Tm:2 * Tm + St], self.t_meta[2 * Tm + St:2 * Tm + 2 * St])

    def _trash_tables(self) -> None:
        St, Tm = self.streams, self.t_max
        self.b_meta.zero_()
        self.b_meta[St:2 * St].fill_(St)
        self.t_meta.zero_()
        self.t_meta[Tm:2 * Tm].copy_(St * self.cap + torch.arange(Tm, device=self.dev))
        self.t_meta[2 * Tm:2 * Tm + St].fill_(St)

    @torch.no_grad()
    def capture(self, pool=None) -> int:
        ends = [c.context_end for c in self.contexts]
        self.pool = pool or torch.cuda.graph_pool_handle()
        self._trash_tables()
        self.tap_in.zero_()
        count = 0

        def cap_one(fn):
            nonlocal count
            torch.cuda.synchronize()
            gc.collect()
            g = torch.cuda.CUDAGraph()
            en = gc.isenabled()
            gc.disable()
            try:
                with torch.cuda.graph(g, pool=self.pool, capture_error_mode="thread_local"):
                    fn()
            finally:
                if en:
                    gc.enable()
            torch.cuda.synchronize()
            count += 1
            return g

        for T in self.buckets:
            for _ in range(2):
                self._taps_compute(T)
            self.tap_graphs[T] = cap_one(lambda T=T: self._taps_compute(T))
        for S in range(1, self.streams + 1):
            for _ in range(2):
                self._block_compute(S)
            self.block_graphs[S] = cap_one(lambda S=S: self._block_compute(S))
        for c, e in zip(self.contexts, ends):
            c.context_end = e
            c.pos_dev.fill_(e)
        return count

    def _launch_taps(self, pieces: list[tuple[DraftContext, torch.Tensor, int]]) -> None:
        St, Tm = self.streams, self.t_max
        used = sum(t.shape[0] for _, t, _ in pieces)
        T = next((b for b in self.buckets if b >= used), used)
        if self.t_ready is not None:
            self.t_ready.synchronize()
        h = self.t_host
        h.zero_()
        h[Tm:2 * Tm].copy_(St * self.cap + torch.arange(Tm))
        h[2 * Tm:2 * Tm + St].fill_(St)
        row = 0
        slot_ends: dict[int, int] = {}
        for c, part, p0 in pieces:
            n = part.shape[0]
            self.tap_in[row:row + n].copy_(part)
            pos = torch.arange(p0, p0 + n, dtype=torch.int64)
            loc = pos % self.d.ring if self.d.ring else pos
            h[row:row + n] = pos
            h[Tm + row:Tm + row + n] = c.slot * self.cap + loc
            row += n
            slot_ends[c.slot] = p0 + n
            c.context_end = p0 + n
        for k, (sl, end) in enumerate(slot_ends.items()):
            h[2 * Tm + k] = sl
            h[2 * Tm + St + k] = end
        self.t_meta.copy_(h, non_blocking=True)
        if self.t_ready is not None:
            self.t_ready.record()
        g = self.tap_graphs.get(T)
        if g is not None:
            g.replay()
        else:
            self._taps_compute(T)

    def _taps_bulk(self, c: DraftContext, taps: torch.Tensor) -> None:
        """A prompt's taps in batched passes: the same per-row fc/norm/kv/rope as _taps_compute, no graph slicing."""
        d = self.d
        n, p0 = int(taps.shape[0]), c.context_end
        if d.ring and n > d.ring:                    # only the last ring rows survive in a sliding ring
            skip = n - d.ring
            taps, p0, n = taps[skip:], p0 + skip, d.ring
        for s0 in range(0, n, 4096):
            part = taps[s0:s0 + 4096]
            m = int(part.shape[0])
            xb = part if part.is_contiguous() else part.contiguous()
            ctx, _ = d._norm(_prefill_mm(xb, d.fc), d.hidden_norm)
            pos = torch.arange(p0 + s0, p0 + s0 + m, device=self.dev, dtype=torch.int64)
            cos, sin = self._rotary(pos)
            idx = c.slot * self.cap + self._local(pos)
            for i, L in enumerate(d.layers):
                _, k, v = d._prep(_prefill_mm(ctx, L.kv), L, cos, sin, 0)
                self.kc[i].index_copy_(1, idx, k)
                self.vc[i].index_copy_(1, idx, v)
        c.context_end = p0 + n
        self.pos[c.slot:c.slot + 1].fill_(c.context_end)

    @torch.no_grad()
    def commit(self, items: Sequence[tuple[DraftContext, torch.Tensor]]) -> None:
        live = [(c, taps) for c, taps in items if taps.shape[0] > 0]
        if not live:
            return
        seen: set[int] = set()
        for c, taps in live:
            if c.owner is not self or c.slot in seen:
                raise ValueError("commit takes each stream at most once")
            seen.add(c.slot)
            if c.context_end + taps.shape[0] > c.capacity:
                raise ValueError("drafter context past its capacity")
        pieces: list[tuple[DraftContext, torch.Tensor, int]] = []
        used = 0
        bulk = os.environ.get("TF_QWEN_DRAFT_BULK_TAPS", "0") != "0"
        for c, taps in live:
            if bulk and taps.shape[0] > self.t_max:
                if pieces:
                    self._launch_taps(pieces)
                    pieces, used = [], 0
                self._taps_bulk(c, taps)
                continue
            start, end = 0, c.context_end
            while start < taps.shape[0]:
                take = min(taps.shape[0] - start, self.t_max - used)
                pieces.append((c, taps[start:start + take], end))
                start, end, used = start + take, end + take, used + take
                if used == self.t_max:
                    self._launch_taps(pieces)
                    pieces, used = [], 0
        if pieces:
            self._launch_taps(pieces)

    @torch.no_grad()
    def candidates(self, reqs: Sequence[tuple[DraftContext, int, int]]) -> list[tuple[np.ndarray, ...]]:
        S, St = len(reqs), self.streams
        h = self.b_host
        for s, (c, pending, _) in enumerate(reqs):
            h[s], h[St + s], h[2 * St + s] = int(pending), c.slot, c.context_end
        self.b_meta.copy_(h, non_blocking=True)
        g = self.block_graphs.get(S)
        if g is not None:
            g.replay()
        else:
            self._block_compute(S)
        d = self.d
        m, k = self.block - 1, d.top_k
        vocab = d.succ.shape[0]
        for attempt in (0, 1):
            if self.cand_ready is not None:
                self.cand_host.copy_(self.cand, non_blocking=True)
                self.cand_ready.record()
                self.cand_ready.synchronize()
            else:
                self.cand_host.copy_(self.cand)
            g_all = self.cand_host[:d.gathered * S * m * 2 * k].view(d.gathered, S * m, 2 * k)
            p_all = self.cand_host[self.cand_n:].view(St * m, -1)
            try:
                return [merge_candidates(g_all[:, s * m:s * m + depth], p_all[s * m:s * m + depth], k, vocab)
                        for s, (_, _, depth) in enumerate(reqs)]
            except BadCandidates as e:
                if attempt:
                    raise
                print(f"[tensorfold] drafter ({S} streams): {e}; retrying sync copy", file=sys.stderr, flush=True)
                torch.cuda.synchronize()
        raise AssertionError("unreachable")

    def propose(self, reqs: Sequence[DraftRequest]) -> list[list[int]]:
        out: list[list[int]] = [[] for _ in reqs]
        default_pol = DFlashPolicy.parse(str(ACTIVE_DFLASH["policy"]), self.block - 1)
        live: list[tuple[int, int, DFlashPolicy]] = []
        for i, r in enumerate(reqs):
            pol = r.policy or default_pol
            depth = min(r.room, pol.max_depth, self.block - 1)
            if depth >= 1 and r.ctx.context_end > 0:
                live.append((i, depth, pol))
        if not live:
            return out
        got = self.candidates([(reqs[i].ctx, reqs[i].pending, depth) for i, depth, _ in live])
        conc_slope = float(ACTIVE_DFLASH.get("conc_slope", 0.0))
        extra_streams = max(0, len(live) - 1)
        for (i, _, pol), (tokens, values, proj) in zip(live, got):
            r = reqs[i]
            eff_slope = pol.cost_slope + conc_slope * extra_streams if pol.cost_slope > 0.0 and conc_slope > 0.0 else pol.cost_slope
            out[i] = self.d.chain(tokens, values, proj, r.pending, r.ctx.context_end + 1, r.sampling,
                                  pol.confidence, beta=pol.beta, cost_slope=eff_slope)
        return out
