"""A concurrent round's DeltaNet one launch a step; each tree first folds in last round's kept rows. Bit-equal."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from tensorfold.cuda.kernels import gdn as shared

from . import gdn_io
from .gdn import DK, DV


class Scratch:
    """Two rounds' replay inputs a DeltaNet layer (this round's rows, last round's pending ones), and the queries."""

    def __init__(self, w, rows: int) -> None:
        c, dev = w.cfg, w.device
        lin = sum(1 for layer in w.layers if layer.linear)
        self.q = torch.empty((rows, c.nk, DK), dtype=torch.float32, device=dev)
        self.k = torch.empty((2, lin, rows, c.nk, DK), dtype=torch.float32, device=dev)
        self.v = torch.empty((2, lin, rows, c.nv, DV), dtype=torch.bfloat16, device=dev)
        self.g = torch.empty((2, lin, rows, c.nv), dtype=torch.float32, device=dev)
        self.beta = torch.empty((2, lin, rows, c.nv), dtype=torch.float32, device=dev)
        self.lin, self.parity = lin, 0
        self._stage_slot = 0
        pin = torch.cuda.is_available() and str(dev).startswith("cuda")
        i32_cap = max(4096, 32 * rows + 512)
        i64_cap = max(4096, 2 * lin * max(32, rows))
        self._h_i32 = [torch.empty((i32_cap,), dtype=torch.int32, pin_memory=pin) for _ in range(2)]
        self._d_i32 = [torch.empty((i32_cap,), dtype=torch.int32, device=dev) for _ in range(2)]
        self._h_i64 = [torch.empty((i64_cap,), dtype=torch.int64, pin_memory=pin) for _ in range(2)]
        self._d_i64 = [torch.empty((i64_cap,), dtype=torch.int64, device=dev) for _ in range(2)]
        self._lin_idx = np.arange(lin, dtype=np.int64)


class Tables:
    """A round's device tables: rows' streams and conv taps, layers' conv and state pointers, chains, pending rows."""

    def __init__(self, w, scratch: Scratch, segs: Sequence, pending: Sequence[Sequence[int]]) -> None:
        n, rows = len(segs), segs[-1][2]
        lin = scratch.lin
        taps = np.arange(4)[None, :]
        win = np.empty((rows, 4), dtype=np.int32)
        sid = np.empty((rows,), dtype=np.int32)
        for s, (_, a0, a1) in enumerate(segs):
            j = np.arange(a1 - a0)[:, None] + taps
            win[a0:a1] = np.where(j < 3, j, a0 + j)            # < 3: a conv state row, else window row tap - 3
            sid[a0:a1] = s
        entries, starts, slots, most = shared.plan_host([list(range(-1, a1 - a0 - 1)) for _, a0, a1 in segs])
        width = max([len(rows_) for rows_ in pending] + [1])
        held = np.zeros((n, width), dtype=np.int32)             # each stream's last-round kept rows, not yet folded
        for s, rows_ in enumerate(pending):
            held[s, :len(rows_)] = rows_
        counts = np.asarray([len(rows_) for rows_ in pending], dtype=np.int32)
        ints = np.concatenate([sid, win.ravel(), np.asarray(entries + starts, dtype=np.int32), held.ravel(), counts])
        ptrs = np.empty((2, lin, n), dtype=np.int64)
        lin_idx = scratch._lin_idx
        for s, (st, _, _) in enumerate(segs):
            if lin and st.conv.is_contiguous():
                ptrs[0, :, s] = st.conv.data_ptr() + lin_idx * (st.conv.stride(0) * st.conv.element_size())
            else:
                for li in range(lin):
                    ptrs[0, li, s] = st.conv[li].data_ptr()
            cur0 = st.cur[0] if lin else 0
            if lin and st.rec.is_contiguous() and all(c == cur0 for c in st.cur):
                ptrs[1, :, s] = st.rec[cur0].data_ptr() + lin_idx * (st.rec.stride(1) * st.rec.element_size())
            else:
                for li in range(lin):
                    ptrs[1, li, s] = st.rec[st.cur[li], li].data_ptr()
        dev = w.device
        ints_c = np.ascontiguousarray(ints, dtype=np.int32)
        ptrs_c = np.ascontiguousarray(ptrs.ravel(), dtype=np.int64)
        sl = scratch._stage_slot
        scratch._stage_slot = 1 - sl
        if ints_c.size <= scratch._h_i32[sl].numel() and ptrs_c.size <= scratch._h_i64[sl].numel():
            hi32 = scratch._h_i32[sl][:ints_c.size]
            hi32.numpy()[:] = ints_c
            i32 = scratch._d_i32[sl][:ints_c.size]
            i32.copy_(hi32, non_blocking=True)
            hi64 = scratch._h_i64[sl][:ptrs_c.size]
            hi64.numpy()[:] = ptrs_c
            i64 = scratch._d_i64[sl][:ptrs_c.size]
            i64.copy_(hi64, non_blocking=True)
        else:
            i32 = shared.to_device(ints_c.tolist(), torch.int32, dev)
            i64 = shared.to_device(ptrs_c.tolist(), torch.int64, dev)
        self.sid, self.win = i32[:rows], i32[rows:5 * rows].view(rows, 4)
        at = 8 * rows + n + 1
        self.plan = shared.Plan(i32[5 * rows:8 * rows].view(rows, 3), i32[8 * rows:at], slots, most)
        self.held, self.held_counts = i32[at:at + n * width].view(n, width), i32[at + n * width:]
        self.folds = bool(counts.any())
        self.conv, self.state = i64[:lin * n].view(lin, n), i64[lin * n:].view(lin, n)
        self.scratch, self.segs, self.cur = scratch, list(segs), scratch.parity


def block(g, li: int, t: Tables, p: torch.Tensor, eps: float, out: torch.Tensor, xs: torch.Tensor, nk: int) -> None:
    """Layer ``li``'s DeltaNet over the round's rows: projections ``p`` [R, W] -> ``out`` [R, NV*DV] and group sums."""

    sc, rows, cur = t.scratch, p.shape[0], t.cur
    q, k, v, gt, beta = (sc.q[:rows], sc.k[cur, li, :rows], sc.v[cur, li, :rows], sc.g[cur, li, :rows],
                         sc.beta[cur, li, :rows])
    gdn_io.front(p, t.conv[li], t.sid, t.win, g.conv, g.a_log, g.dt_bias, nk, out=(q, k, v, gt, beta))
    last = 1 - cur
    pending = ([sc.k[last, li], sc.v[last, li], sc.g[last, li], sc.beta[last, li], t.held, t.held_counts]
               if t.folds else None)
    y = shared.tree(q, k, v, gt, beta, t.plan, table=t.state[li], pending=pending)
    gdn_io.back(y, p, g.norm, eps, out, xs)


def keep(t: Tables, kept: Sequence[int]) -> list[list[int]]:
    """This round's kept window rows a stream, for the next round's trees to fold in (which writes the other set)."""

    t.scratch.parity = 1 - t.cur
    return [list(range(a0, a0 + n)) for (_, a0, _), n in zip(t.segs, kept)]
