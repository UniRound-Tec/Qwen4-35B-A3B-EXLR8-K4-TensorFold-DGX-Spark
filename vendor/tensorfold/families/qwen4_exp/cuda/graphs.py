"""Capture static-buffer forwards by window size, context bucket and DeltaNet buffer parity, staging new inputs before replay with the eager path's kernels and launch parameters."""

from __future__ import annotations

import torch

from .forward import compute, stage
from .mtp import mtp_compute, mtp_stage


class Graphs:
    def __init__(self, e, *, max_rows: int = 8) -> None:
        self.e = e
        self.max_rows = max_rows
        self.main: dict[tuple[int, int, int], torch.cuda.CUDAGraph] = {}
        self.mtp: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self.mtp_out: dict[tuple[int, int], torch.Tensor] = {}
        self.pool = torch.cuda.graph_pool_handle()
        self.captures = 0

    def _capture(self, fn) -> torch.cuda.CUDAGraph:
        import gc

        torch.cuda.synchronize()
        gc.collect()
        g = torch.cuda.CUDAGraph()
        # Collecting old graphs calls cuGraphExecDestroy and invalidates an active capture.
        enabled = gc.isenabled()
        gc.disable()
        try:
            # thread-local: NCCL's helper threads (tensor parallel) may call CUDA while this thread captures
            with torch.cuda.graph(g, pool=self.pool, capture_error_mode="thread_local"):
                fn()
        finally:
            if enabled:
                gc.enable()
        torch.cuda.synchronize()
        self.captures += 1
        return g

    def _bucket(self, end: int) -> int:
        return min(self.e.st.capacity, max(8192, 1 << (end - 1).bit_length()))

    @torch.no_grad()
    def forward(self, tokens) -> torch.Tensor:
        e = self.e
        w, st, b = e.w, e.st, e.buf
        segs = stage(w, b, [(st, tokens)])
        R = segs[-1][2]
        if R > self.max_rows or st.image_positions is not None:
            return compute(w, segs, b)
        context = self._bucket(st.pos + R)
        key = (R, st.cur[0] if st.cur else 0, context)
        g = self.main.get(key)
        if g is None:
            compute(w, segs, b, context=context)     # eager warm-up: compiles this launch shape
            g = self._capture(lambda: compute(w, segs, b, context=context))
            self.main[key] = g
        g.replay()
        return b.logits[:R]

    @torch.no_grad()
    def mtp_forward(self, next_tokens, streams: torch.Tensor) -> torch.Tensor:
        e = self.e
        w, st, b = e.w, e.st, e.mbuf
        segs = mtp_stage(w, b, [(st, next_tokens, streams)])
        n = segs[-1][2]
        if n > self.max_rows:
            return mtp_compute(w, segs, b)
        context = self._bucket(st.mtp_len + n)
        key = (n, context)
        g = self.mtp.get(key)
        if g is None:
            out = mtp_compute(w, segs, b, context=context)     # eager warm-up; its result is the view replays fill
            g = self._capture(lambda: mtp_compute(w, segs, b, context=context))
            self.mtp[key] = g
            self.mtp_out[key] = out
        g.replay()
        return self.mtp_out[key]

    @torch.no_grad()
    def warm(self, rows: int | None = None) -> int:
        """Capture all decode windows at both DeltaNet parities and all MTP step sizes before decoding; this dirties sequence state, so prefill afterward."""

        e = self.e
        st = e.st
        rows = rows or self.max_rows
        saved = list(st.cur)
        before = self.captures
        ctx_buckets = sorted({min(st.capacity, 8192), min(st.capacity, 32768), min(st.capacity, 131072)})
        for ctx_b in ctx_buckets:
            for parity in (0, 1):
                st.cur = [parity] * len(st.cur)
                for R in range(1, rows + 1):
                    st.set_pos(max(0, ctx_b - R))
                    self.forward([0] * R)
            lo_r = max(0, ctx_b - rows - 16)
            hi_r = min(st.capacity, ctx_b + 16)
            for ik, pl in zip(st.ikc, st.pooled):
                ik[lo_r:hi_r].zero_()
                pl[lo_r // st.ratio:min(pl.shape[0], hi_r // st.ratio + 2)].zero_()
        st.set_pos(0)
        st.cur = saved
        if e.mbuf is not None:
            for n in range(1, rows + 1):
                self.mtp_forward([0] * n, e.buf.streams[:n])
        if e.st.dflash is not None and hasattr(e.st.dflash, "capture"):
            self.captures += e.st.dflash.capture(pool=self.pool)
        torch.cuda.synchronize()
        return self.captures - before

