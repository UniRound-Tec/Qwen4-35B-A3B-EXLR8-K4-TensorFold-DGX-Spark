"""A concurrent step's attention in one launch a kernel: rows find their caches by table and run the one-stream code."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Sequence

import numpy as np
import torch
import triton
import triton.language as tl

from tensorfold.cuda.kernels import gdn as shared

from . import attention as attn_mod, glue
from .attention import CHUNK, _chunk, _merge_row, _pool_block

PTRS = 6                 # a stream's pointers a layer: keys, values, key scales, value scales, index keys, pooled
_ATTN_STAGE: dict[tuple, list] = {}
_ATTN_PTR_COL: dict[int, tuple] = {}


def _get_attn_stage(dev, mtp: bool, i32_min: int, i64_min: int):
    key = (str(dev), bool(mtp))
    st = _ATTN_STAGE.get(key)
    i32_cap = max(4096, i32_min * 2)
    i64_cap = max(4096, i64_min * 2)
    if st is None or st[1][0].numel() < i32_min or st[3][0].numel() < i64_min:
        pin = torch.cuda.is_available() and str(dev).startswith("cuda")
        st = [
            0,
            [torch.empty((i32_cap,), dtype=torch.int32, pin_memory=pin) for _ in range(2)],
            [torch.empty((i32_cap,), dtype=torch.int32, device=dev) for _ in range(2)],
            [torch.empty((i64_cap,), dtype=torch.int64, pin_memory=pin) for _ in range(2)],
            [torch.empty((i64_cap,), dtype=torch.int64, device=dev) for _ in range(2)],
        ]
        _ATTN_STAGE[key] = st
    sl = st[0]
    st[0] = 1 - sl
    return st[1][sl], st[2][sl], st[3][sl], st[4][sl]


@triton.jit
def _ptr(TABLE, s, T: tl.constexpr):
    return tl.multiple_of(tl.load(TABLE + s).to(tl.pointer_type(T)), 16)


@triton.jit
def _prep_multi(P, POSR, SID, CP, VP, QW, KW, IW, INV, Q, IQ, eps, N, PW: tl.constexpr, NQ: tl.constexpr,
                NKV: tl.constexpr, HD: tl.constexpr, NI: tl.constexpr, IHD: tl.constexpr, HALF: tl.constexpr,
                BITS: tl.constexpr, KT: tl.constexpr, VISION: tl.constexpr,
                S1: tl.constexpr = 11, S2: tl.constexpr = 10):
    r = tl.program_id(0)
    s = tl.load(SID + r)
    rope, delta, length = CP, CP, 0
    if VISION:
        rope, delta = _ptr(VP, s, tl.int32), _ptr(VP + N, s, tl.int32)
        length = tl.load(VP + 2 * N + s).to(tl.int32)
    glue._prep_row(P, tl.load(POSR + r), r, tl.program_id(1), QW, KW, IW, INV, Q, _ptr(CP, s, KT),
                   _ptr(CP + N, s, KT), _ptr(CP + 2 * N, s, tl.float16), _ptr(CP + 3 * N, s, tl.float16), IQ,
                   _ptr(CP + 4 * N, s, tl.bfloat16), eps, PW, NQ, NKV, HD, NI, IHD, HALF, BITS,
                   ROPE=rope, DELTA=delta, length=length, MODE=2 if VISION else 0, S1=S1, S2=S2)


@triton.jit
def _pool_multi(CP, VP, P0, RS, W, INV, eps, N, DI: tl.constexpr, HALF: tl.constexpr, RATIO: tl.constexpr,
                VISION: tl.constexpr, S1: tl.constexpr = 11, S2: tl.constexpr = 10):
    s = tl.program_id(0)
    rope, delta, length = CP, CP, 0
    if VISION:
        rope, delta = _ptr(VP, s, tl.int32), _ptr(VP + N, s, tl.int32)
        length = tl.load(VP + 2 * N + s).to(tl.int32)
    _pool_block(_ptr(CP + 4 * N, s, tl.bfloat16), _ptr(CP + 5 * N, s, tl.bfloat16), tl.load(P0 + s),
                tl.program_id(1), W, INV, eps, tl.load(RS + s), DI, HALF, RATIO,
                ROPE=rope, DELTA=delta, length=length, MODE=2 if VISION else 0, S1=S1, S2=S2)


@triton.jit
def _chunks_multi(Q, CP, POSR, SID, PO, PM, PL, IDS, NKR, N, H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr,
                  G: tl.constexpr, CH: tl.constexpr, NCH: tl.constexpr, SCALE: tl.constexpr, IDW: tl.constexpr,
                  QSA: tl.constexpr, BITS: tl.constexpr, KT: tl.constexpr, RATIO: tl.constexpr, TOP: tl.constexpr):
    r = tl.program_id(0)
    s = tl.load(SID + r)
    n = tl.load(POSR + r) + 1
    sparse = False
    if QSA:                                          # a row is sparse when its select would mark it (end past TOP)
        sparse = n // RATIO > TOP
        n = tl.where(sparse, tl.load(NKR + r), n)
    _chunk(Q, _ptr(CP, s, KT), _ptr(CP + N, s, KT), _ptr(CP + 2 * N, s, tl.float16), _ptr(CP + 3 * N, s, tl.float16),
           n, sparse, r, tl.program_id(1), tl.program_id(2), PO, PM, PL, IDS, H, HK, D, G, CH, NCH, SCALE, IDW, QSA,
           BITS)


@triton.jit
def _merge_multi(PO, PM, PL, POSR, OUT, NKR, H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, G: tl.constexpr,
                 CH: tl.constexpr, NCH: tl.constexpr, QSA: tl.constexpr, BITS: tl.constexpr, RATIO: tl.constexpr,
                 TOP: tl.constexpr):
    r = tl.program_id(0)
    n = tl.load(POSR + r) + 1
    if QSA:
        n = tl.where(n // RATIO > TOP, tl.load(NKR + r), n)
    _merge_row(PO, PM, PL, OUT, n, r, tl.program_id(1), H, HK, D, G, CH, NCH, BITS)


class Step:
    """A step's row, stream and cache-pointer tables (the MTP head's with ``mtp``), read now: caches may move."""

    def __init__(self, w, segs: Sequence, mtp: bool) -> None:
        n, rows = len(segs), segs[-1][2]
        layers = [l for l in w.layers if not l.linear] if not mtp else [w.mtp.layer]
        self.index = {layer.index: i for i, layer in enumerate(layers)}
        first = [st.mtp_len if mtp else st.pos for st, _, _ in segs]
        posr, sid = np.empty((rows,), np.int32), np.empty((rows,), np.int32)
        for s, ((_, a0, a1), p0) in enumerate(zip(segs, first)):
            posr[a0:a1] = p0 + np.arange(a1 - a0)
            sid[a0:a1] = s
        counts = [a1 - a0 for _, a0, a1 in segs]
        ptrs = np.empty((len(layers), PTRS, n), dtype=np.int64)
        tails = np.empty((n,), dtype=np.int64)
        seg_a0 = np.empty((n,), dtype=np.int32)
        for s, (st, a0, _) in enumerate(segs):
            seg_a0[s] = a0
            tails[s] = st.ple_tail.data_ptr()
            if not mtp and layers:
                ckey = (st.version, id(st.kc[0].k))
                cached_col = _ATTN_PTR_COL.get(id(st))
                if cached_col is None or cached_col[0] != ckey:
                    if len(_ATTN_PTR_COL) > 128:
                        _ATTN_PTR_COL.clear()
                    col = np.empty((len(layers), PTRS), dtype=np.int64)
                    for i, layer in enumerate(layers):
                        a = st.att_index[layer.index]
                        kc, ikc, pooled = st.kc[a], st.ikc[a], st.pooled[a]
                        col[i] = (kc.k.data_ptr(), kc.v.data_ptr(), kc.ks.data_ptr(), kc.vs.data_ptr(),
                                  ikc.data_ptr(), pooled.data_ptr())
                    cached_col = (ckey, col)
                    _ATTN_PTR_COL[id(st)] = cached_col
                ptrs[:, :, s] = cached_col[1]
            else:
                for i, layer in enumerate(layers):
                    if mtp:
                        kc, ikc, pooled = st.mtp_kc, st.mtp_ikc, st.mtp_pooled
                    else:
                        a = st.att_index[layer.index]
                        kc, ikc, pooled = st.kc[a], st.ikc[a], st.pooled[a]
                    ptrs[i, :, s] = [kc.k.data_ptr(), kc.v.data_ptr(), kc.ks.data_ptr(), kc.vs.data_ptr(),
                                     ikc.data_ptr(), pooled.data_ptr()]
        dev = w.device
        ints_c = np.ascontiguousarray(np.concatenate([posr, sid, first, counts, seg_a0]), dtype=np.int32)
        i64_c = np.ascontiguousarray(np.concatenate([ptrs.ravel(), tails]), dtype=np.int64)
        hi32, di32, hi64, di64 = _get_attn_stage(dev, mtp, ints_c.size, i64_c.size)
        hi32[:ints_c.size].numpy()[:] = ints_c
        ints = di32[:ints_c.size]
        ints.copy_(hi32[:ints_c.size], non_blocking=True)
        hi64[:i64_c.size].numpy()[:] = i64_c
        i64 = di64[:i64_c.size]
        i64.copy_(hi64[:i64_c.size], non_blocking=True)
        self.posr, self.sid = ints[:rows], ints[rows:2 * rows]
        self.first, self.counts = ints[2 * rows:2 * rows + n], ints[2 * rows + n:2 * rows + 2 * n]
        self.seg_a0 = ints[2 * rows + 2 * n:2 * rows + 3 * n]
        n_ptrs = len(layers) * PTRS * n
        self.ptrs = i64[:n_ptrs].view(len(layers), PTRS * n)
        self.ple_tails = i64[n_ptrs:n_ptrs + n]
        self.n, self.rows, self.segs = n, rows, list(segs)
        self.ends = [p0 + c for p0, c in zip(first, counts)]
        self.most = max(counts)
        self.vision = any(st.image_positions is not None or st.rope_delta != 0 for st, _, _ in segs)
        self.vision_ptrs = self.ptrs[0]
        if self.vision:
            vp = [[st.image_positions.data_ptr() if st.image_positions is not None else st.pos_dev.data_ptr(),
                   st.rope_delta_dev.data_ptr(), 0 if st.image_positions is None else st.image_positions.shape[0]]
                  for st, _, _ in segs]
            self.vision_ptrs = shared.to_device(np.asarray(vp, dtype=np.int64).T.ravel().tolist(), torch.int64, dev)


def layer(layer, w, b, step: Step, mtp: bool, scale: float) -> torch.Tensor:
    """Every stream's ``layer`` attention: prep, pool, sparse streams' own selects, chunks, merge -> b.attn_o[:R]."""

    c, a, sc = w.cfg, layer.attn, b.attn
    n, rows, cp = step.n, step.rows, step.ptrs[step.index[layer.index]]
    st0 = step.segs[0][0]
    cache0 = st0.mtp_kc if mtp else st0.kc[0]
    bits = 0 if not cache0.quantized else cache0.bits
    kt = {0: tl.bfloat16, 8: tl.int8, 4: tl.uint8}[bits]
    heads = c.heads + c.kv_heads + c.index_heads + 1
    sections = w.cfg.mrope_section
    _prep_multi[(rows, heads)](b.pa[:rows], step.posr, step.sid, cp, step.vision_ptrs,
                               a.q_scale, a.k_scale, a.iq_scale, w.inv_freq,
                               b.q, b.iq, c.eps, n, PW=b.pa.shape[1], NQ=c.heads, NKV=c.kv_heads, HD=c.head_dim,
                               NI=c.index_heads, IHD=c.index_dim, HALF=w.inv_freq.numel(), BITS=bits, KT=kt,
                               VISION=step.vision, S1=sections[1], S2=sections[2],
                               num_warps=2)
    top = sc.budget // sc.ratio
    if sc.qsa:
        _pool_multi[(n, step.most // sc.ratio + 2)](cp, step.vision_ptrs, step.first, step.counts,
                                                    a.ik_scale, w.inv_freq, c.eps, n,
                                                    DI=c.index_dim, HALF=w.inv_freq.numel(), RATIO=sc.ratio,
                                                    VISION=step.vision, S1=sections[1], S2=sections[2],
                                                    num_warps=1)
        for (st, a0, a1), end in zip(step.segs, step.ends):
            if end // sc.ratio > top:                # this stream has sparse rows: its own select
                _, _, pooled, pos, _ = _caches(layer, st, mtp)
                attn_mod.qsa_rows(b.iq[a0:a1], pooled, pos, _rows_from(sc, a0), a1 - a0, context=end)
    keys = max(step.ends)
    if sc.qsa:
        keys = min(keys, (top + 1) * sc.ratio - 1)
    chunks = min(sc.nch, triton.cdiv(keys, CHUNK))
    hk = c.kv_heads
    g = c.heads // hk
    _chunks_multi[(rows, hk, chunks)](b.q, cp, step.posr, step.sid, sc.po, sc.pm, sc.pl, sc.ids, sc.nk, n, H=c.heads,
                                      HK=hk, D=c.head_dim, G=g, CH=CHUNK, NCH=sc.nch, SCALE=scale, IDW=sc.idw,
                                      QSA=sc.qsa, BITS=bits, KT=kt, RATIO=sc.ratio, TOP=top, num_warps=4,
                                      num_stages=1)
    _merge_multi[(rows, hk)](sc.po, sc.pm, sc.pl, step.posr, b.attn_o, sc.nk, H=c.heads, HK=hk, D=c.head_dim, G=g,
                             CH=CHUNK, NCH=sc.nch, QSA=sc.qsa, BITS=bits, RATIO=sc.ratio, TOP=top, num_warps=4)
    return b.attn_o[:rows]


def _caches(layer, st, mtp: bool) -> tuple:
    if mtp:
        return st.mtp_kc, st.mtp_ikc, st.mtp_pooled, st.mtp_pos, st.mtp_len
    ai = st.att_index[layer.index]
    return st.kc[ai], st.ikc[ai], st.pooled[ai], st.pos_dev, st.pos


def _rows_from(sc, a0: int) -> SimpleNamespace:
    """The scratch as seen by a launch whose row 0 is window row ``a0``."""

    return SimpleNamespace(ratio=sc.ratio, budget=sc.budget, nb=sc.nb, idw=sc.idw, scores=sc.scores[a0:],
                           ids=sc.ids[a0:], nk=sc.nk[a0:], sparse=sc.sparse[a0:])
