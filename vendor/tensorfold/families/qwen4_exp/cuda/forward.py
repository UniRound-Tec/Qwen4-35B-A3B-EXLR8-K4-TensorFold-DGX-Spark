"""Flash Next forward on CUDA: every kernel treats each row alone, so a window row equals the serial step."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import triton
import triton.language as tl

from tensorfold.cuda import moe as moe_mod
from tensorfold.cuda.kernels import gdn as shared_gdn

from . import attention as attn_mod
from . import gdn as gdn_mod
from . import attn_multi, bf16, gdn_io, gdn_multi, glue, kv8, nvfp4_moe, qmm
from . import image_rows
from .hc_check import fuser as _hc_fuser
from .state import ATT_ROWS, CAND, Buffers, State, _MoECfg
from .weights import HC, LayerW, Weights


def _gather(w: Weights, b: Buffers, part: torch.Tensor, flat: torch.Tensor, R: int) -> torch.Tensor:
    """All ranks' fp32 partials [R, D] in rank order: [world, R, D] (summed rank 0 first by the consumer)."""

    d = part.shape[1]
    out = flat[:b.world * R * d]
    w.comm.all_gather(part[:R], out)
    return out.view(b.world, R, d)


def _mm(x: torch.Tensor, q: qmm.Q4, xs: torch.Tensor, out: torch.Tensor, b: Buffers, **kw) -> torch.Tensor:
    if getattr(q, "kernel", "qmm") == "b16":      # an NVFP4 checkpoint's BF16 linear (non-experts)
        return bf16.matmul(x, q, out=out, part=b.part)
    if not isinstance(q, qmm.Q4):                 # an EXL3 pack's matrix (``exl3_mm``): prompts on its prompt path
        return q.prefill(x, out) if b.prefill else q(x, out)
    mm = qmm.prefill_matmul if b.prefill else qmm.matmul
    return mm(x, q, xs, out=out, part=b.part, **kw)


def _embed(w: Weights, ids: torch.Tensor, copies: int, out: torch.Tensor) -> torch.Tensor:
    if len(w.embed) == 1:     # an unquantized embedding: an EXL3 pack's, or an NVFP4 checkpoint's BF16 table
        from .exl3_mm import embed

        return embed(ids, w.embed[0], w.cfg.hidden, copies, out)
    return glue.embed(ids, *w.embed, w.cfg.hidden, copies=copies, out=out)


def hc_block(hc: HC, b: Buffers, R: int, eps: float, streams: int, low: int, mode: int, inject_prev,
             inject_out, h: torch.Tensor, branch=None, y=None, wts=None) -> None:
    """Write the pending branch back into the streams h (in place), then the hyper-connection's read-out: b.mixed [R, D] (+ group sums), and its inject gates into ``inject_out``."""

    if (b.prefill and R > FUSED_ROWS and getattr(hc.down, "kernel", "") == "b16"
            and getattr(hc.up, "kernel", "") == "b16" and h.shape[1] % (streams * 64) == 0
            and os.environ.get("TF_QWEN4_PREFILL_HC_FUSE", "1") != "0"):
        fused = _hc_fuser(h.device)
        if fused is not None:
            fused(h[:R], b.pss[:R], hc.scale, b.normed[:R], b.xs_normed[:R], streams, eps, mode,
                  branch=branch, inject=inject_prev, y=y, wts=wts)
            inj = inject_out[:R] if hc.inject else None
            got = bf16.matmul(b.normed[:R], hc.down.b, part=b.part, reduce=False, f32=True)
            if got.dim() == 3:
                glue.hc_reduce_act(got, b.act[:R], b.xs_act[:R], inj, streams, low)
            else:
                glue.hc_act(got, b.act[:R], b.xs_act[:R], inj, streams, low)
            bf16.hc_upmix_b16(b.act[:R], hc.up, b.normed[:R], b.mixed[:R], b.xs_mixed[:R], streams)
            return
    if b.prefill and R > FUSED_ROWS and isinstance(hc.down, qmm.Q4):
        fused = _hc_fuser(h.device)
        if fused is not None:
            fused(h[:R], b.pss[:R], hc.scale, b.normed[:R], b.xs_normed[:R], streams, eps, mode,
                  branch=branch, inject=inject_prev, y=y, wts=wts)
            _readout_plain(hc, b, h, R, eps, streams, low, inject_out[:R] if hc.inject else None, normed=True)
            return
    glue.hc_writeback(h[:R], h[:R], b.pss[:R], streams, mode, branch=branch, inject=inject_prev, y=y, wts=wts)
    _readout(hc, b, h, R, eps, streams, low, inject_out[:R] if hc.inject else None)


FUSED_ROWS = 16      # decode windows: the read-out in 3 kernels; wider windows (prefill) in 5, the same bits


def _readout(hc: HC, b: Buffers, h: torch.Tensor, R: int, eps: float, streams: int, low: int, inject) -> None:
    """normed streams -> down -> SiLU / inject -> up -> mix: b.mixed [R, D] and its group sums."""

    if getattr(hc.down, "kernel", "qmm") == "b16":     # an NVFP4 checkpoint: the same steps, bf16 kernels
        _readout_b16(hc, b, h, R, eps, streams, low, inject)
    elif R <= FUSED_ROWS and not b.prefill and isinstance(hc.down, qmm.Q4):
        _readout_fused(hc, b, h, R, eps, streams, low, inject)
    else:
        _readout_plain(hc, b, h, R, eps, streams, low, inject)


def _readout_b16(hc: HC, b: Buffers, h: torch.Tensor, R: int, eps: float, streams: int, low: int, inject) -> None:
    """The read-out on the bf16 kernels: fused norm+down and up+mix when enabled, same bits per row."""

    if (not b.prefill and bf16.ACTIVE_B16.get("hc_fp8", False)
            and getattr(hc, "down_fp8", None) is not None and h.shape[1] % (streams * 64) == 0):
        bf16.hc_down_act_fp8(
            h[:R], b.pss[:R], hc.scale, b.normed[:R], hc.down_fp8,
            b.act[:R], b.xs_act[:R], inject, eps, streams, low, part=b.part, done=b.hc_done,
        )
        bf16.hc_upmix_fp8(b.act[:R], hc.up_fp8, b.normed[:R], b.mixed[:R], b.xs_mixed[:R], streams)
        return
    if (not b.prefill and bf16.ACTIVE_B16.get("hc_tp_shard", False)
            and getattr(hc, "down_tp", None) is not None and getattr(b, "comm", None) is not None
            and h.shape[1] % (streams * 64) == 0):
        bf16.hc_readout_tp2(hc, b, h[:R], R, eps, streams, low, inject, b.comm)
        return
    if not b.prefill and bf16.ACTIVE_B16["hcfuse"] and h.shape[1] % (streams * 64) == 0:
        got = bf16.hc_down_b16(h[:R], b.pss[:R], hc.scale, b.normed[:R], hc.down, eps, streams, part=b.part)
        glue.hc_reduce_act(got, b.act[:R], b.xs_act[:R], inject, streams, low)
        bf16.hc_upmix_b16(b.act[:R], hc.up, b.normed[:R], b.mixed[:R], b.xs_mixed[:R], streams)
        return
    glue.hc_normed(h[:R], b.pss[:R], hc.scale, b.normed[:R], b.xs_normed[:R], streams, eps)
    got = bf16.matmul(b.normed[:R], hc.down.b, part=b.part, reduce=False, f32=True)
    if got.dim() == 3:
        glue.hc_reduce_act(got, b.act[:R], b.xs_act[:R], inject, streams, low)
    else:
        glue.hc_act(got, b.act[:R], b.xs_act[:R], inject, streams, low)
    _mm(b.act[:R], hc.up, b.xs_act[:R], b.up[:R], b)
    glue.hc_mix(b.up[:R], b.normed[:R], b.mixed[:R], b.xs_mixed[:R], streams)


def _readout_fused(hc: HC, b: Buffers, h: torch.Tensor, R: int, eps: float, streams: int, low: int, inject) -> None:
    """The norm inside the down projection, the mix inside the up projection."""

    out = b.dn[:R] if hc.down.n == b.dn.shape[1] else b.dn_mix[:R]
    got = qmm.hc_down(h[:R], b.pss[:R], hc.scale, b.normed[:R], hc.down, eps, streams, out=out, part=b.part)
    if got.dim() == 3:
        glue.hc_reduce_act(got, b.act[:R], b.xs_act[:R], inject, streams, low)
    else:
        glue.hc_act(got, b.act[:R], b.xs_act[:R], inject, streams, low)
    qmm.hc_upmix(b.act[:R], b.xs_act[:R], hc.up, b.normed[:R], b.mixed[:R], b.xs_mixed[:R], streams)


def _readout_plain(hc: HC, b: Buffers, h: torch.Tensor, R: int, eps: float, streams: int, low: int, inject,
                   normed: bool = False) -> None:
    """The norm, the down projection with SiLU and the inject gates, the up projection, the mix: separate kernels."""

    if not normed:
        glue.hc_normed(h[:R], b.pss[:R], hc.scale, b.normed[:R], b.xs_normed[:R], streams, eps)
    _down_act(hc, b, R, streams, low, inject)
    if b.prefill and R >= 512 and streams == 4 and low == 320 and isinstance(hc.up, qmm.Q4) and hc.up.n == 10240:
        upmix = _hc_fuser(h.device, upmix=True)
        if upmix is not None:
            upmix(b.act[:R], hc.up, b.normed[:R], b.mixed[:R], b.xs_mixed[:R], streams)
            return
    _mm(b.act[:R], hc.prefill_up if b.prefill else hc.up, b.xs_act[:R], b.up[:R], b)
    glue.hc_mix(b.up[:R], b.normed[:R], b.mixed[:R], b.xs_mixed[:R], streams)


def _down_act(hc: HC, b: Buffers, R: int, streams: int, low: int, inject) -> None:
    """A hyper-connection's down projection, then SiLU and the inject gates: b.act, b.xs_act (and ``inject``). With a split K the slice sum is fused into the activation kernel (the same bits as reduce, then act)."""

    out = b.dn[:R] if hc.down.n == b.dn.shape[1] else b.dn_mix[:R]
    if isinstance(hc.down, qmm.Q4):
        got = _mm(b.normed[:R], hc.prefill_down if b.prefill else hc.down, b.xs_normed[:R], out, b, reduce=False)
    elif b.prefill:                                   # an EXL3 pack's fp16 matrix: summed slices, any row count
        got = hc.down(b.normed[:R], out)
    else:
        got = hc.down.partials(b.normed[:R])          # fp32 slices [SK, R, N] that the activation sums in order
    if got.dim() == 3:
        glue.hc_reduce_act(got, b.act[:R], b.xs_act[:R], inject, streams, low)
    else:
        glue.hc_act(got, b.act[:R], b.xs_act[:R], inject, streams, low)


Seg = tuple[State, int, int]     # a stream's committed state and its rows [a0, a1) of the window


@dataclass
class Cut:
    """A kept point ``row`` rows into the prompt piece at buffer row ``at``: its DeltaNet states and conv windows."""

    row: int
    at: int = 0
    rec: torch.Tensor | None = None          # [linear layers, heads, dv, dk], filled layer by layer
    conv: torch.Tensor | None = None         # [linear layers, taps, channels]


def gdn_block(layer: LayerW, w: Weights, segs: Sequence[Seg], b: Buffers, R: int, cuts: Sequence[Cut] = ()) -> None:
    c = w.cfg
    g = layer.gdn
    li = segs[0][0].lin_index[layer.index]
    if b.prefill:
        _mm(b.mixed[:R], g.proj, b.xs_mixed[:R], b.proj[0, :R], b)
        at = {cut.at: cut for cut in cuts}
        for st, a0, a1 in segs:
            _prefill_chain(g, st, li, b, a0, a1, c, at.get(a0))
        return _out_proj(w, b, b.gout[:R], g.out, b.gxs[:R], R)
    _mm(b.mixed[:R], g.proj, b.xs_mixed[:R], b.proj[li, :R], b)
    tables = getattr(b, "gdn_tables", None)           # a concurrent round: every stream in one launch a step
    if tables is not None:
        gdn_multi.block(g, li, tables, b.proj[li, :R], c.eps, b.gout[:R], b.gxs[:R], c.nk)
        return _out_proj(w, b, b.gout[:R], g.out, b.gxs[:R], R)
    for st, a0, a1 in segs:
        cur = st.cur[li]
        gdn_mod.chain(b.proj[li, a0:a1], st.conv[li], g.conv, st.rec[cur, li], g.a_log, g.dt_bias, g.norm, c.eps,
                      a1 - a0, st.scratch[li], st.rec[1 - cur, li], b.gout[a0:a1], b.gxs[a0:a1])
    return _out_proj(w, b, b.gout[:R], g.out, b.gxs[:R], R)


def _prefill_chain(g, st: State, li: int, b: Buffers, a0: int, a1: int, c, cut: Cut | None = None) -> None:
    """A prompt chunk's DeltaNet; the layer commits at once (a chunk keeps every row)."""

    n, p, cur = a1 - a0, b.proj[0, a0:a1], st.cur[li]
    b.conv_ptr.fill_(st.conv[li].data_ptr())
    q, k, v, gt, beta = gdn_io.front(p, b.conv_ptr, b.sid[:n], b.windows[:n], g.conv, g.a_log, g.dt_bias, c.nk)
    if cut is None:
        y = shared_gdn.chain(q, k, v, gt, beta, st.rec[cur, li], st.rec[1 - cur, li])
        gdn_io.back(y, p, g.norm, c.eps, b.gout[a0:a1], b.gxs[a0:a1])
    else:                                        # the rows before the kept point, its state, then the rest from it
        m, mid = cut.row, st.rec[1 - cur, li]
        y = shared_gdn.chain(q[:m], k[:m], v[:m], gt[:m], beta[:m], st.rec[cur, li], mid)
        gdn_io.back(y, p[:m], g.norm, c.eps, b.gout[a0:a0 + m], b.gxs[a0:a0 + m])
        if cut.rec is None:
            cut.rec, cut.conv = torch.empty_like(st.rec[0]), torch.empty_like(st.conv)
        cut.rec[li].copy_(mid)
        cut.conv[li].copy_(st.conv[li])
        shift_windows(cut.conv[li:li + 1], b.proj[0:1, a0:a0 + m], m, c.conv_dim)
        y = shared_gdn.chain(q[m:], k[m:], v[m:], gt[m:], beta[m:], mid, st.rec[cur, li])
        gdn_io.back(y, p[m:], g.norm, c.eps, b.gout[a0 + m:a1], b.gxs[a0 + m:a1])
        cur = 1 - cur                            # the second launch wrote the state back where the first read it
    st.cur[li] = 1 - cur
    shift_windows(st.conv[li:li + 1], b.proj[0:1, a0:a1], n, c.conv_dim)


def _out_proj(w: Weights, b: Buffers, x: torch.Tensor, q: qmm.Q4, xs: torch.Tensor, R: int):
    """A block's output projection: (1, bf16 branch) on one GPU; (3, gathered fp32 partials) across ranks."""

    if not isinstance(q, qmm.Q4):
        if w.comm is None:
            return 1, _mm(x, q, xs, b.branch[:R], b)
        _mm(x, q, xs, b.part_branch[:R], b)
        return 3, _gather(w, b, b.part_branch, b.g_branch, R)
    if w.comm is None:
        got = _mm(x, q, xs, b.branch[:R], b, reduce=False)
        if got.dim() == 3:
            return 4, got            # K slices: the write-back sums them in order (the bits of reduce, then round)
        return 1, got
    _mm(x, q, xs, b.part_branch[:R], b, f32=True)
    return 3, _gather(w, b, b.part_branch, b.g_branch, R)


def _caches(layer: LayerW, st: State, mtp: bool) -> tuple:
    """The layer's caches and committed length (on the device and on the host)."""

    if mtp:
        return st.mtp_kc, st.mtp_ikc, st.mtp_pooled, st.mtp_pos, st.mtp_len
    ai = st.att_index[layer.index]
    return st.kc[ai], st.ikc[ai], st.pooled[ai], st.pos_dev, st.pos


def attn_block(layer: LayerW, w: Weights, segs: Sequence[Seg], b: Buffers, R: int, mtp: bool,
               context: int | None = None):
    """Attention over each stream's own caches; ``context`` bounds the launches (a graph's bucket)."""

    c = w.cfg
    a = layer.attn
    _mm(b.mixed[:R], a.proj, b.xs_mixed[:R], b.pa[:R], b)
    scale = c.head_dim ** -0.5
    sections = getattr(c, "mrope_section", (11, 11, 10))
    step = None if b.prefill else getattr(b, "attn_step", None)     # a concurrent step: every stream at once
    if step is not None:
        o = kv8.multi_layer(layer, w, b, step, mtp, scale)
        glue.attn_gate(o[:R], b.pa[:R], b.gated[:R], b.xs_gated[:R], q_heads=c.heads, head_dim=c.head_dim)
        return _out_proj(w, b, b.gated[:R], a.o, b.xs_gated[:R], R)
    for st, a0, a1 in segs:
        cache, ikc, pooled, pos, host_pos = _caches(layer, st, mtp)
        bits = 0 if not cache.quantized else cache.bits
        keys = context if context is not None else host_pos + a1 - a0
        rope = st.image_positions
        length = 0 if rope is None else rope.shape[0]
        delta = st.rope_delta_dev if (not b.prefill or rope is not None or st.rope_delta) else None
        kv8.attn_prep(b.pa[a0:a1], pos, a.q_scale, a.k_scale, a.iq_scale, w.inv_freq, b.q[a0:], cache.k, cache.v,
                      b.iq[a0:], ikc, c.eps, q_heads=c.heads, kv_heads=c.kv_heads, head_dim=c.head_dim,
                      index_heads=c.index_heads, index_dim=c.index_dim, ks=cache.ks, vs=cache.vs, bits=bits,
                      rope=rope, delta=delta, length=length, sections=sections)
        if b.prefill:
            if b.attn.qsa:
                attn_mod.qsa_pool(ikc, pooled, pos, a.ik_scale, w.inv_freq, c.eps, b.attn, a1 - a0, rope=rope,
                                  delta=delta, length=length, sections=sections)
            for r0 in range(a0, a1, ATT_ROWS):
                n = min(ATT_ROWS, a1 - r0)
                b.pos_blk.fill_(host_pos + r0 - a0)
                ends = host_pos + r0 - a0 + n
                if b.attn.qsa:
                    attn_mod.qsa_rows(b.iq[r0:r0 + n], pooled, b.pos_blk, b.attn, n, context=ends)
                kv8.attention(b.q[r0:r0 + n], cache.k, cache.v, b.pos_blk, b.attn, n, scale,
                                   out=b.attn_o[r0:r0 + n], context=ends, ks=cache.ks, vs=cache.vs, bits=bits)
            continue
        if b.attn.qsa:
            attn_mod.qsa_select(b.iq[a0:a1], ikc, pooled, pos, a.ik_scale, w.inv_freq, c.eps, b.attn, a1 - a0,
                                context=keys, rope=rope, delta=delta, length=length, sections=sections)
        o = kv8.attention(b.q[a0:a1], cache.k, cache.v, pos, b.attn, a1 - a0, scale, context=keys,
                               ks=cache.ks, vs=cache.vs, bits=bits)
        if len(segs) > 1:                       # the scratch output is the next stream's too
            b.attn_o[a0:a1].copy_(o[:a1 - a0])
    o = b.attn_o if b.prefill or len(segs) > 1 else o
    glue.attn_gate(o[:R], b.pa[:R], b.gated[:R], b.xs_gated[:R], q_heads=c.heads, head_dim=c.head_dim)
    return _out_proj(w, b, b.gated[:R], a.o, b.xs_gated[:R], R)


def ple_block(layer: LayerW, w: Weights, segs: Sequence[Seg], b: Buffers, R: int) -> None:
    """h += the n-gram embedding branch, each stream through its own conv tail (rows staged by ``stage``)."""

    c = w.cfg
    p = layer.ple
    assert p is not None                             # ple_block only runs on a layer that carries one
    if w.x3 is not None:                              # an EXL3 pack: the rows' codec, fp16 key/value weights
        from .exl3_mm import ple_rows

        emb = ple_rows(R, w.x3.ple_dev, p.table.head_bias, p.ngram.heads, p.ngram.dims, p.table.bits,
                       w.x3.ple_emb[:R])
        _mm(emb, p.key, None, b.ple_keys[:R], b)
        _mm(emb, p.value, None, b.ple_vals[:R], b)
    elif getattr(p.table, "bits", 4) == 16:           # the published revision's rows: bf16, nothing to unpack
        glue.ple_embed_bf16(R, b.ple_v, p.ngram.heads, p.ngram.dims, b.ple_emb[:R], b.xs_ple[:R],
                            scale=getattr(p.table, "weight_scale", 1.0))
        if getattr(p, "kv_sharded", None) is not None and w.comm is not None:
            _mm(b.ple_emb[:R], p.kv_sharded, b.xs_ple[:R], b.ple_part[:R], b)
            kv_cols = b.ple_part.shape[1]
            w.comm.all_gather(b.ple_part[:R], b.ple_all[:b.world * R * kv_cols])
            glue.ple_gate_tp2(b.ple_all[:b.world * R * kv_cols], b.h[:R], p.norm_key, p.norm_query,
                              b.ple_gated[:R], b.ple_pss[:R], c.eps, c.streams)
            step = getattr(b, "attn_step", None)
            if not b.prefill and len(segs) > 1 and step is not None and hasattr(step, "ple_tails"):
                glue.ple_conv_multi(b.ple_gated[:R], b.ple_pss[:R], p.norm_conv, step.ple_tails, step.sid, step.seg_a0,
                                    p.conv, b.h[:R], b.h[:R], b.ple_nrow[:R], c.eps, c.streams, c.ngram_size)
                return
            for st, a0, a1 in segs:
                glue.ple_conv(b.ple_gated[a0:a1], b.ple_pss[a0:a1], p.norm_conv, st.ple_tail, p.conv, b.h[a0:a1],
                              b.h[a0:a1], b.ple_nrow[a0:a1], c.eps, c.streams, c.ngram_size)
            return
        _mm(b.ple_emb[:R], p.key, b.xs_ple[:R], b.ple_keys[:R], b)
        _mm(b.ple_emb[:R], p.value, b.xs_ple[:R], b.ple_vals[:R], b)
    else:
        glue.ple_embed(R, b.ple_w, b.ple_s, b.ple_b, p.ngram.heads, p.ngram.dims, b.ple_emb[:R], b.xs_ple[:R],
                       scale=getattr(p.table, "weight_scale", 1.0))
        _mm(b.ple_emb[:R], p.key, b.xs_ple[:R], b.ple_keys[:R], b)
        _mm(b.ple_emb[:R], p.value, b.xs_ple[:R], b.ple_vals[:R], b)
    glue.ple_gate(b.ple_keys[:R], b.ple_vals[:R], b.h[:R], p.norm_key, p.norm_query, b.ple_gated[:R],
                  b.ple_pss[:R], c.eps, c.streams)
    step = getattr(b, "attn_step", None)
    if not b.prefill and len(segs) > 1 and step is not None and hasattr(step, "ple_tails"):
        glue.ple_conv_multi(b.ple_gated[:R], b.ple_pss[:R], p.norm_conv, step.ple_tails, step.sid, step.seg_a0,
                            p.conv, b.h[:R], b.h[:R], b.ple_nrow[:R], c.eps, c.streams, c.ngram_size)
        return
    for st, a0, a1 in segs:
        glue.ple_conv(b.ple_gated[a0:a1], b.ple_pss[a0:a1], p.norm_conv, st.ple_tail, p.conv, b.h[a0:a1],
                      b.h[a0:a1], b.ple_nrow[a0:a1], c.eps, c.streams, c.ngram_size)


def stage_ple_rows(p, b: Buffers, ids: np.ndarray, at: int = 0, got=None) -> None:
    """Copy the rows' n-gram table entries (``got``: already gathered) to the GPU buffers, from staging row ``at``."""

    got = p.table.gather(ids) if got is None else got
    if getattr(p.table, "bits", 4) == 16:                  # a bf16 table: the rows go over as they are
        values = got
        rows = slice(at, at + values.shape[0])
        b.ple_hv[rows].view(torch.int16).numpy()[:] = values.view(np.int16)
        b.ple_v[rows].copy_(b.ple_hv[rows], non_blocking=True)
        return
    words, scales, biases = got
    n = words.shape[0]
    rows = slice(at, at + n)
    b.ple_hw[rows].numpy()[:] = words.view(np.int32)
    b.ple_hs[rows].numpy()[:] = scales.view(np.int16)
    b.ple_hb[rows].numpy()[:] = biases.view(np.int16)
    b.ple_w[rows].copy_(b.ple_hw[rows], non_blocking=True)
    b.ple_s[rows].copy_(b.ple_hs[rows].view(torch.bfloat16), non_blocking=True)
    b.ple_b[rows].copy_(b.ple_hb[rows].view(torch.bfloat16), non_blocking=True)


def moe_block(layer: LayerW, w: Weights, b: Buffers, R: int) -> tuple:
    """Routed experts + the shared expert. Returns the pending write-back: (2, slots y, weights) on one GPU, (3, gathered fp32 partials, None) across ranks."""

    m = layer.moe
    if getattr(m.experts, "kernel", "qmm") == "exlr8_qwen":
        from . import exl3_qwen_moe

        y, wts = exl3_qwen_moe.routed_moe(b.mixed[:R], m.router, m.experts, b.moe, w.exlr8.moe, R, prefill=b.prefill)
        if w.comm is None:
            return 2, y, wts
        glue.moe_partial(y, wts, b.part_moe, R)
        return 3, _gather(w, b, b.part_moe, b.g_moe, R), None
    if getattr(m.experts, "kernel", "qmm") == "nvfp4":      # an NVFP4 checkpoint: the FP4 experts
        buf = b.moe
        nvfp4_moe.moe(b.mixed[:R], b.xs_mixed[:R], m.router, m.experts, buf, _MoECfg(w.cfg))
    elif w.x3 is not None:                              # an EXL3 pack: each expert at its own width, one GPU
        return _exl3_moe(m, w, b, R)
    else:
        buf = moe_mod.moe(b.mixed[:R], m.router, m.experts, b.moe, w.cfg.top_k, w.cfg.experts)
    if w.comm is None:
        return 2, buf.y[:R], buf.wts[:R]
    glue.moe_partial(buf.y[:R], buf.wts[:R], b.part_moe, R)
    return 3, _gather(w, b, b.part_moe, b.g_moe, R), None


def _exl3_moe(m, w: Weights, b: Buffers, R: int) -> tuple:
    """Routed and shared experts on the grouped EXL3 kernel in windows (rows are independent); prompts keep bf16 slots."""

    from tensorfold.cuda.exl3.experts import routed

    from .exl3_pack import MOE_WINDOW

    buf = b.moe
    moe_mod.router(b.mixed[:R], m.router, buf.logits[:R])
    moe_mod.select_rows(buf.logits[:R], buf, w.cfg.top_k, w.cfg.experts)
    if not b.prefill and R <= MOE_WINDOW:
        y = routed(b.mixed[:R], buf.pick[:R], None, m.experts, w.x3.moe, None, R)
        return 2, y.view(R, buf.slots, -1), buf.wts[:R]
    for r0 in range(0, R, MOE_WINDOW):
        n = min(MOE_WINDOW, R - r0)
        y = routed(b.mixed[r0:r0 + n], buf.pick[r0:r0 + n], None, m.experts, w.x3.moe, None, n)
        buf.y[r0:r0 + n].copy_(y.view(n, buf.slots, -1))
    return 2, buf.y[:R], buf.wts[:R]


def _writeback(h: torch.Tensor, b: Buffers, R: int, c, pending) -> None:
    """Apply a pending branch to the streams (in place), no read-out."""

    mode, a, wts, inj = pending
    if mode == 2:
        glue.hc_writeback(h[:R], h[:R], b.pss[:R], c.streams, 2, inject=inj[:R], y=a, wts=wts)
    else:
        glue.hc_writeback(h[:R], h[:R], b.pss[:R], c.streams, mode, branch=a, inject=inj[:R])


def _pre_moe(layer: LayerW, w: Weights, segs: Sequence[Seg], b: Buffers, R: int, pending, *, mtp: bool = False,
             context: int | None = None, cuts: Sequence[Cut] = ()) -> None:
    """A decoder layer up to its experts' input b.mixed[:R]: the n-gram branch, the mixer and both hyper-connections."""

    c = w.cfg
    h = b.h
    if layer.ple is not None:
        if pending is not None:
            _writeback(h, b, R, c, pending)
            pending = None
        ple_block(layer, w, segs, b, R)
    if pending is None:
        hc_block(layer.attn_hc, b, R, c.eps, c.streams, c.low, 0, None, b.inj_a, h)
    else:
        mode, a, wts, inj = pending
        if mode == 2:
            hc_block(layer.attn_hc, b, R, c.eps, c.streams, c.low, 2, inj[:R], b.inj_a, h, y=a, wts=wts)
        else:
            hc_block(layer.attn_hc, b, R, c.eps, c.streams, c.low, mode, inj[:R], b.inj_a, h, branch=a)
    if b.taps is not None and not getattr(b, 'taps_skip', False) and layer.index in b.tap_after:
        _slot = b.tap_after[layer.index]
        if getattr(b, "tap_source", "stream_mean") == "attn_mixed":
            _d = b.mixed.shape[1]
            b.taps[:R, _slot * _d:(_slot + 1) * _d].copy_(b.mixed[:R])
        else:
            from .dflash2_qwen import record_tap

            record_tap(h[:R], b.taps[:R], _slot, c.streams)
    if layer.linear:
        mode, branch = gdn_block(layer, w, segs, b, R, cuts)
    else:
        mode, branch = attn_block(layer, w, segs, b, R, mtp, context)
    hc_block(layer.mlp_hc, b, R, c.eps, c.streams, c.low, mode, b.inj_a[:R], b.inj_m, h, branch=branch)


def layer_forward(layer: LayerW, w: Weights, segs: Sequence[Seg], b: Buffers, R: int, pending, *,
                  mtp: bool = False, context: int | None = None, cuts: Sequence[Cut] = ()):
    """One decoder layer on b.h[:R]; ``pending`` = the previous MoE's (mode, branch, weights, inject) or None. Returns the new pending write-back."""

    _pre_moe(layer, w, segs, b, R, pending, mtp=mtp, context=context, cuts=cuts)
    moe_mode, a, wts = moe_block(layer, w, b, R)
    return (moe_mode, a, wts, b.inj_m)


def finish(w: Weights, mixer: HC, b: Buffers, R: int, pending, logits: bool = True,
           ends: Sequence[int] = ()) -> torch.Tensor | None:
    """The last write-back, mixer and head; a prompt pass heads only its ``ends`` rows."""

    c = w.cfg
    b.streams[:R].copy_(b.h[:R])
    _writeback(b.streams, b, R, c, pending)
    if b.taps is not None and not getattr(b, 'taps_skip', False) and len(w.layers) in b.tap_after:
        from .dflash2_qwen import record_tap

        record_tap(b.streams[:R], b.taps[:R], b.tap_after[len(w.layers)], c.streams)
    if b.prefill:
        if len(ends) > 1:
            at = torch.tensor(list(ends), dtype=torch.long, device=b.pss.device)
            b.pss[:len(ends)].copy_(b.pss.index_select(0, at))
            rows = b.streams.index_select(0, at)
        else:
            last = ends[0] if ends else R - 1
            b.pss[0].copy_(b.pss[last])
            rows = b.streams[last:last + 1]
        R = max(1, len(ends))
        _readout(mixer, b, rows, R, c.eps, c.streams, c.low, None)
    else:
        _readout(mixer, b, b.streams, R, c.eps, c.streams, c.low, None)
    if not logits:
        return None
    out = _mm(b.mixed[:R], w.head, b.xs_mixed[:R], b.logits[:R], b)
    if w.comm is not None:
        candidates(w, b, out, R, offset=int(w.meta["vocab_offset"]))
    return out


def candidates(w: Weights, b: Buffers, logits: torch.Tensor, R: int, *, id_map: torch.Tensor | None = None,
               offset: int = 0) -> None:
    """Gather each rank's top CAND values, global ids as int32 bits and log-sum-exp into b.cand_all [world, R, 2 CAND + 1] inside the step graph, avoiding a sampling collective."""

    lf = logits.float()
    vals, idx = torch.topk(lf, CAND, dim=-1, sorted=False)
    ids = (id_map[idx] if id_map is not None else idx + offset).to(torch.int32)
    c = b.cand[:R]
    c[:, :CAND] = vals
    c[:, CAND:2 * CAND] = ids.view(torch.float32)
    c[:, 2 * CAND:] = torch.logsumexp(lf, dim=-1, keepdim=True)
    w.comm.all_gather(c, b.cand_all[:b.world * R * (2 * CAND + 1)])


STAGE_AHEAD = "TF_FLASH_STAGE_AHEAD"


def stage_ahead() -> bool:
    """Whether ``stage`` reads the n-gram rows before its wait (TF_FLASH_STAGE_AHEAD=0: after it, as before)."""

    return os.environ.get(STAGE_AHEAD, "1").strip().lower() not in ("0", "off", "false", "no")


def stage(w: Weights, b: Buffers, windows: Sequence[tuple[State, Sequence[int]]]) -> list[Seg]:
    """Host work before a forward (token ids, n-gram rows into static buffers); returns each stream's segment."""

    segs: list[Seg] = []
    for st, tokens in windows:
        a0 = segs[-1][2] if segs else 0
        if st.pos + len(tokens) > st.capacity:
            raise ValueError("context past the cache capacity")
        segs.append((st, a0, a0 + len(tokens)))
    R = segs[-1][2]
    if R > b.rows:
        raise ValueError(f"window of {R} rows, buffers hold {b.rows}")
    lookups = []                         # (layer's PLE, row ids [rows, heads], first staging row)
    for layer in w.layers:
        if layer.ple is not None:
            p = layer.ple
            for (st, tokens), (_, a0, _) in zip(windows, segs):
                toks = np.asarray(tokens, dtype=np.int64)
                ids = p.ngram.ids(st.ple_history, toks)
                st.ple_last = (st.ple_history, toks)
                lookups.append((p, ids, a0 * (ids.size // len(toks))))
    # the table reads before the wait, which ends once the GPU has run the previous step: their faults overlap it
    ahead = [p.table.gather(ids) for p, ids, _ in lookups] if w.x3 is None and stage_ahead() else None
    b.staged.synchronize()               # the previous step's copies out of the pinned buffers are done
    b.ids_host[:R].numpy()[:] = np.asarray([t for _, tokens in windows for t in tokens], dtype=np.int32)
    b.ids[:R].copy_(b.ids_host[:R], non_blocking=True)
    for i, (p, ids, at) in enumerate(lookups):
        if w.x3 is not None:
            from .exl3_pack import stage_ple

            stage_ple(p.table, w.x3, ids, at=at)
        else:
            stage_ple_rows(p, b, ids, at=at, got=None if ahead is None else ahead[i])
    b.staged.record()
    return segs


def compute(w: Weights, segs: Sequence[Seg], b: Buffers, *, logits: bool = True, context: int | None = None,
            ends: Sequence[int] = (), cuts: Sequence[Cut] = (), features=None):
    """The forward's GPU work on staged rows (capturable); ``context`` bounds attention, ``ends`` get the head, ``cuts`` keep states."""

    c = w.cfg
    R = segs[-1][2]
    _embed(w, b.ids[:R], c.streams, b.h[:R])
    if b.prefill:
        image_rows.embed(segs, b, c.streams)
    if features is not None:
        target, source = features
        b.h.index_copy_(0, target, source.to(b.h.dtype).repeat(1, c.streams))
    pending = None
    for layer in w.layers:
        pending = layer_forward(layer, w, segs, b, R, pending, context=context, cuts=cuts)
    return finish(w, w.mixer, b, R, pending, logits=logits, ends=ends)


def converges(w: Weights) -> bool:
    """Whether a decode window and a prompt pass can share each layer's expert launch (grouped 4-bit experts, one GPU)."""

    return w.comm is None and getattr(w, "x3", None) is None and all(
        getattr(getattr(getattr(layer, "moe", None), "experts", None), "kernel", "qmm") == "qmm" for layer in w.layers)


def compute_mixed(w: Weights, dsegs: Sequence[Seg], db: Buffers, psegs: Sequence[Seg], pb: Buffers, *,
                  ends: Sequence[int] = (), cuts: Sequence[Cut] = ()) -> tuple:
    """A decode window and a prompt pass in one forward, each on its own kernels and bits, experts read once."""

    c = w.cfg
    Rd, Rp = dsegs[-1][2], psegs[-1][2]
    if Rp + Rd > pb.rows:
        raise ValueError(f"a pass of {Rp} rows and a window of {Rd} exceed the prompt buffers' {pb.rows}")
    _embed(w, db.ids[:Rd], c.streams, db.h[:Rd])
    _embed(w, pb.ids[:Rp], c.streams, pb.h[:Rp])
    image_rows.embed(psegs, pb, c.streams)
    dp = pp = None
    for layer in w.layers:
        _pre_moe(layer, w, dsegs, db, Rd, dp)
        _pre_moe(layer, w, psegs, pb, Rp, pp, cuts=cuts)
        pb.mixed[Rp:Rp + Rd].copy_(db.mixed[:Rd])
        mode, y, wts = moe_block(layer, w, pb, Rp + Rd)
        dp, pp = (mode, y[Rp:], wts[Rp:], db.inj_m), (mode, y[:Rp], wts[:Rp], pb.inj_m)
    return finish(w, w.mixer, db, Rd, dp), finish(w, w.mixer, pb, Rp, pp, logits=bool(ends), ends=ends)


@torch.no_grad()
def forward(w: Weights, st: State, b: Buffers, tokens: Sequence[int], *, logits: bool = True,
            cut: Cut | None = None, features=None):
    """Rows for ``tokens`` at positions st.pos .. st.pos + R - 1: logits [R, V] bf16 (a view of b.logits) and the residual streams b.streams[:R]. The committed state is unchanged until ``commit``; ``cut`` (a prompt chunk): keeps each DeltaNet layer's state at its row."""

    if cut is not None and not (b.prefill and cut.at == 0 and 0 < cut.row < len(tokens)):
        raise ValueError(f"a prompt chunk of {len(tokens)} rows has no kept point at row {cut.row}")
    return compute(w, stage(w, b, [(st, tokens)]), b, logits=logits,
                   cuts=() if cut is None else (cut,), features=features)


@triton.jit
def _shift_windows(OLD, NEW, keep, OLD_L, NEW_L, NEW_ROW, C: tl.constexpr, T: tl.constexpr, TP: tl.constexpr,
                   BLOCK: tl.constexpr):
    """Program (layer, channel block): window rows j < T become rows keep + j of [old (T rows); new rows]."""

    li = tl.program_id(0).to(tl.int64)
    cb = tl.program_id(1)
    ch = cb * BLOCK + tl.arange(0, BLOCK)
    j = tl.arange(0, TP)
    src = keep + j
    from_old = src < T
    ok = j < T
    old = tl.load(OLD + li * OLD_L + tl.where(from_old, src, 0)[:, None] * C + ch[None, :],
                  mask=(ok & from_old)[:, None], other=0.0)
    new = tl.load(NEW + li * NEW_L + tl.where(from_old, 0, src - T)[:, None] * NEW_ROW + ch[None, :],
                  mask=(ok & ~from_old)[:, None], other=0.0)
    rows = tl.where(from_old[:, None], old, new)
    tl.debug_barrier()
    tl.store(OLD + li * OLD_L + j[:, None] * C + ch[None, :], rows, mask=ok[:, None])


def shift_windows(old: torch.Tensor, new: torch.Tensor, keep: int, channels: int) -> None:
    """old [L, T, C] (in place), new [L, R, W >= C] (the first C columns of each row are the window's)."""

    layers, taps, _ = old.shape
    block = 256
    _shift_windows[(layers, triton.cdiv(channels, block))](
        old, new, keep, old.stride(0), new.stride(0), new.stride(1), C=channels, T=taps,
        TP=triton.next_power_of_2(taps), BLOCK=block, num_warps=4)


@torch.no_grad()
def commit(w: Weights, st: State, b: Buffers, R: int, keep: int, at: int = 0, states: bool = True) -> None:
    """Keep the first ``keep`` of R rows ``st`` ran from row ``at``; ``states=False``: gdn_multi committed them."""

    c = w.cfg
    if not 1 <= keep <= R or (b.prefill and keep != R):
        raise ValueError("keep must be in 1..R, and all of a prompt chunk")
    n = 0 if b.prefill else len(st.cur)          # a prompt chunk's DeltaNet layers committed during the forward
    if n:
        if states and keep < R and hasattr(st, "gdn_k") and len(set(st.cur)) == 1:
            cur0 = st.cur[0]
            gdn_mod.replay_all(st.rec[cur0], st.gdn_k, st.gdn_v, st.gdn_g, st.gdn_b, keep, st.rec[1 - cur0])
            st.cur = [1 - cur0] * n
        else:
            for li in range(n if states else 0):
                cur = st.cur[li]
                if keep < R:
                    gdn_mod.replay(st.rec[cur, li], st.scratch[li], keep, st.rec[1 - cur, li])
                st.cur[li] = 1 - cur
        shift_windows(st.conv, b.proj[:, at:at + R], keep, c.conv_dim)
    if st.ple_last is not None:
        history, tokens = st.ple_last
        st.ple_history = np.concatenate([history, tokens[:keep]])[-(c.ngram_size - 1):]
        st.ple_last = None
        tail = st.ple_tail
        shift_windows(tail[None], b.ple_nrow[None, at:at + R], keep, tail.shape[1])
    st.set_pos(st.pos + keep)


def cut_snapshot(w: Weights, st: State, b: Buffers, cut: Cut, mtp_len: int) -> dict:
    """``State.snapshot`` at a kept point inside a prompt piece, before ``commit``: the n-gram windows after its rows."""

    c = w.cfg
    tail, history = st.ple_tail.clone(), st.ple_history
    if st.ple_last is not None:
        before, tokens = st.ple_last
        history = np.concatenate([before, tokens[:cut.row]])[-(c.ngram_size - 1):]
        shift_windows(tail[None], b.ple_nrow[None, cut.at:cut.at + cut.row], cut.row, tail.shape[1])
    return {"pos": st.pos + cut.row, "rec": cut.rec, "conv": cut.conv, "ple_tail": tail,
            "ple_history": None if history is None else history.copy(), "mtp_len": mtp_len}


@triton.jit
def _shift_windows_multi(OLD_PTRS, NEW, SEG_A0, KEEPS, POS_PTRS, NEW_POS, OLD_L, NEW_L, NEW_ROW,
                         L: tl.constexpr, C: tl.constexpr, T: tl.constexpr, TP: tl.constexpr,
                         BLOCK: tl.constexpr, WRITE_POS: tl.constexpr):
    """Batched shift_windows across all streams (and optional pos_dev update) in one launch."""

    p0 = tl.program_id(0).to(tl.int64)
    cb = tl.program_id(1)
    s_id = p0 // L
    li = p0 % L
    if WRITE_POS and li == 0 and cb == 0:
        p_ptr = tl.load(POS_PTRS + s_id).to(tl.pointer_type(tl.int32))
        tl.store(p_ptr, tl.load(NEW_POS + s_id))
    old_base = tl.multiple_of(tl.load(OLD_PTRS + s_id).to(tl.pointer_type(tl.bfloat16)), 16)
    a0 = tl.load(SEG_A0 + s_id).to(tl.int64)
    keep = tl.load(KEEPS + s_id)
    ch = cb * BLOCK + tl.arange(0, BLOCK)
    j = tl.arange(0, TP)
    src = keep + j
    from_old = src < T
    ok = j < T
    old = tl.load(old_base + li * OLD_L + tl.where(from_old, src, 0)[:, None] * C + ch[None, :],
                  mask=(ok & from_old)[:, None], other=0.0)
    new = tl.load(NEW + li * NEW_L + (a0 + tl.where(from_old, 0, src - T))[:, None] * NEW_ROW + ch[None, :],
                  mask=(ok & ~from_old)[:, None], other=0.0)
    rows = tl.where(from_old[:, None], old, new)
    tl.debug_barrier()
    tl.store(old_base + li * OLD_L + j[:, None] * C + ch[None, :], rows, mask=ok[:, None])


_COMMIT_STAGE: dict[str, list] = {}


def commit_multi_windows(w: Weights, segs: Sequence[Seg], keeps: Sequence[int], b: Buffers) -> None:
    """Batched equivalent of per-stream `commit(w, st, b, a1 - a0, keep, at=a0, states=False)` for len(segs) > 1."""

    ns = len(segs)
    ple_flags = [st.ple_last is not None for st, _, _ in segs]
    if (ns <= 1
            or (any(ple_flags) and not all(ple_flags))
            or any(not st.conv.is_contiguous() or not st.ple_tail.is_contiguous() for st, _, _ in segs)):
        for (st, a0, a1), kp in zip(segs, keeps):
            commit(w, st, b, a1 - a0, kp, at=a0, states=False)
        return
    c = w.cfg
    dev = w.device
    dkey = str(dev)
    st_buf = _COMMIT_STAGE.get(dkey)
    if st_buf is None or st_buf[1][0].shape[0] < 3 * ns:
        cap = max(64, ns * 2)
        pin = torch.cuda.is_available() and dkey.startswith("cuda")
        st_buf = [
            0,
            [torch.empty((3 * cap,), dtype=torch.int32, pin_memory=pin) for _ in range(2)],
            [torch.empty((3 * cap,), dtype=torch.int32, device=dev) for _ in range(2)],
            [torch.empty((3 * cap,), dtype=torch.int64, pin_memory=pin) for _ in range(2)],
            [torch.empty((3 * cap,), dtype=torch.int64, device=dev) for _ in range(2)],
        ]
        _COMMIT_STAGE[dkey] = st_buf
    sl = st_buf[0]
    st_buf[0] = 1 - sl
    hi32, di32, hi64, di64 = st_buf[1][sl], st_buf[2][sl], st_buf[3][sl], st_buf[4][sl]

    i32_np = np.empty((3 * ns,), dtype=np.int32)
    i64_np = np.empty((3 * ns,), dtype=np.int64)
    any_ple = False
    for i, ((st, a0, a1), kp) in enumerate(zip(segs, keeps)):
        if not 1 <= kp <= (a1 - a0):
            raise ValueError("keep must be in 1..R")
        new_p = st.pos + kp
        st.pos = new_p
        i32_np[i] = a0
        i32_np[ns + i] = kp
        i32_np[2 * ns + i] = new_p
        i64_np[i] = st.conv.data_ptr()
        i64_np[ns + i] = st.ple_tail.data_ptr()
        i64_np[2 * ns + i] = st.pos_dev.data_ptr()
        if st.ple_last is not None:
            any_ple = True
            history, tokens = st.ple_last
            st.ple_history = np.concatenate([history, tokens[:kp]])[-(c.ngram_size - 1):]
            st.ple_last = None

    hi32[:3 * ns].numpy()[:] = i32_np
    di32[:3 * ns].copy_(hi32[:3 * ns], non_blocking=True)
    hi64[:3 * ns].numpy()[:] = i64_np
    di64[:3 * ns].copy_(hi64[:3 * ns], non_blocking=True)

    seg_a0 = di32[:ns]
    keeps_d = di32[ns:2 * ns]
    new_pos_d = di32[2 * ns:3 * ns]
    conv_ptrs = di64[:ns]
    ple_ptrs = di64[ns:2 * ns]
    pos_ptrs = di64[2 * ns:3 * ns]

    st0 = segs[0][0]
    n_lin = len(st0.cur)
    block = 256
    if n_lin:
        _, taps, _ = st0.conv.shape
        _shift_windows_multi[(ns * n_lin, triton.cdiv(c.conv_dim, block))](
            conv_ptrs, b.proj, seg_a0, keeps_d, pos_ptrs, new_pos_d,
            st0.conv.stride(0), b.proj.stride(0), b.proj.stride(1),
            L=n_lin, C=c.conv_dim, T=taps, TP=triton.next_power_of_2(taps),
            BLOCK=block, WRITE_POS=not any_ple, num_warps=4,
        )
    if any_ple:
        taps_p, wide_p = st0.ple_tail.shape
        _shift_windows_multi[(ns, triton.cdiv(wide_p, block))](
            ple_ptrs, b.ple_nrow[None], seg_a0, keeps_d, pos_ptrs, new_pos_d,
            0, b.ple_nrow[None].stride(0), b.ple_nrow.stride(0),
            L=1, C=wide_p, T=taps_p, TP=triton.next_power_of_2(taps_p),
            BLOCK=block, WRITE_POS=True, num_warps=4,
        )
    elif not n_lin:
        for st, _, _ in segs:
            st.pos_dev.fill_(st.pos)
