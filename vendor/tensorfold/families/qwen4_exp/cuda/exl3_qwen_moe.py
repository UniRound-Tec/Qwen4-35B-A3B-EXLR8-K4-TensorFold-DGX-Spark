"""Qwen3.8-Flash-Next EXLR8 v2 K4 MoE runtime wrapper (unified 512 routed + 1 shared expert, TP1/TP2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import os
from pathlib import Path

import torch

from tensorfold.cuda import experts as grouped
from tensorfold.cuda import moe as moe_mod

# Supported per-rank intermediate widths for the warp-pipelined decode kernel:
# TP1: 640 (10 steps); TP2 parity-sharded: 384 (6 steps) and 256 (4 steps).
DEC_WIDTHS = (640, 512, 384, 256)
GATEUP_CFG = (8, 4, 4)   # NT=8 (128 cols), W=4 warps, SK=4 splits -> 2560 / (16*4*4) = 10 steps
DOWN_CFG = (8, 4, 1)     # NT=8 (128 cols), W=4 warps, SK=1 split  -> NI / 64 in {10, 6, 4} steps
PROMPT_ROWS = 128        # keep all --parallel 12 verify windows (up to 12 * 8 = 96 rows) on TILE=16 ext.dec

# Runtime-mutable knob dictionary (can be updated per-request without reloading weights).
ACTIVE_KNOBS: dict[str, int | bool] = {
    "dec": os.environ.get("TF_QWEN_EXL3_DEC", "1") != "0",
    "fuse": int(os.environ.get("TF_QWEN_EXL3_FUSE", "1")),   # 1 = fuse down epilogue (fastest), 3 = both, 0 = neither
    "loads": {"0": 0, "ldg": 0, "1": 1, "nc": 1, "nc1": 1, "nc2": 2, "nc4": 3}[
        (os.environ.get("TF_QWEN_EXL3_LOADS", "0") or "0").strip().lower()
    ],
    "order": os.environ.get("TF_QWEN_EXL3_ORDER", "1") != "0",
}


@lru_cache(maxsize=4)
def _ext(codebook: str = "mcg"):
    from tensorfold.cuda.build import load

    here = Path(__file__).parent
    if codebook == "pmcgx":
        return load(
            name="tensorfold_qwen4_exlr8_pmcgx_k4_v1",
            sources=[str(here / "exl3_qwen.cpp"), str(here / "exl3_qwen.cu")],
            extra_cuda_cflags=["-O3", "-DEXLR8_PMCGX=1"],
            verbose=False,
        )
    return load(
        name="tensorfold_qwen38_exlr8_k4_v1",
        sources=[str(here / "exl3_qwen.cpp"), str(here / "exl3_qwen.cu")],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


def shared_suh(suh_g: torch.Tensor, suh_u: torch.Tensor) -> torch.Tensor | None:
    if suh_g.dim() != 2 or suh_g.shape != suh_u.shape or suh_g.dtype != torch.float16 or suh_u.dtype != suh_g.dtype:
        return None
    g, u = suh_g.view(torch.int16), suh_u.view(torch.int16)
    if not (bool(torch.equal(g, g[:1].expand_as(g))) and bool(torch.equal(u, g))):
        return None
    return suh_g[0].clone().contiguous()


def words(trellis: torch.Tensor) -> torch.Tensor:
    """int16 [..., 64] (4-bit trellis tiles) -> int32 [..., 32], zero-copy view when contiguous."""
    if trellis.dtype != torch.int16 or trellis.shape[-1] != 64:
        raise ValueError(f"expected 4-bit EXLR8 trellis int16 [..., 64], got {trellis.dtype} {tuple(trellis.shape)}")
    return trellis.contiguous().view(torch.int32)


@dataclass
class Exl3Experts:
    """One MoE layer's 513 experts (512 routed + 1 shared expert at index 512) on this rank."""

    gt: torch.Tensor          # [E, D/16, NI/16, 32] int32
    ut: torch.Tensor          # [E, D/16, NI/16, 32] int32
    dt: torch.Tensor          # [E, NI/16, D/16, 32] int32
    suh_g: torch.Tensor       # [E, D] fp16
    suh_u: torch.Tensor       # [E, D] fp16
    svh_g: torch.Tensor       # [E, NI] fp16
    svh_u: torch.Tensor       # [E, NI] fp16
    suh_d: torch.Tensor       # [E, NI] fp16
    svh_d: torch.Tensor       # [E, D] fp16
    count: int                # E = 513 (512 routed + 1 shared)
    width: int                # NI on this rank (384 or 256 on TP2, 640 on TP1)
    dims: int                 # D = 2560
    kernel: str = "exlr8_qwen"
    codebook: str = "mcg"
    capturable: bool = True
    shared_suh: torch.Tensor | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.shared_suh = shared_suh(self.suh_g, self.suh_u)

    def nbytes(self) -> int:
        extra = () if self.shared_suh is None else (self.shared_suh,)
        return sum(
            t.numel() * t.element_size()
            for t in (self.gt, self.ut, self.dt, self.suh_g, self.suh_u,
                      self.svh_g, self.svh_u, self.suh_d, self.svh_d, *extra)
        )


class Exl3QwenScratch:
    """Shared static MoE workspace across all 48 layers (supports alternating 384/256 widths on TP2)."""

    def __init__(
        self,
        *,
        max_dec_rows: int,
        max_prefill_rows: int,
        slots: int,
        experts: int,
        dims: int,
        max_width: int,
        device: torch.device | str = "cuda",
    ) -> None:
        self.max_dec_rows = max(int(max_dec_rows), PROMPT_ROWS)
        self.max_prefill_rows = max(int(max_prefill_rows), self.max_dec_rows)
        self.slots = int(slots)
        self.experts = int(experts)
        self.dims = int(dims)
        self.max_width = int(max_width)
        self.device = torch.device(device)

        self.plan_dec = grouped.Plan(self.max_dec_rows, self.slots, self.experts, self.device, prefill=False)
        self.plan_prompt = grouped.Plan(self.max_prefill_rows, self.slots, self.experts, self.device, prefill=True)

        p_dec = self.max_dec_rows * self.slots
        p_pre = self.max_prefill_rows * self.slots
        p_max = max(p_dec, p_pre)

        self.xg = torch.empty((p_max, self.dims), dtype=torch.float16, device=self.device)
        self.xu = torch.empty((p_max, self.dims), dtype=torch.float16, device=self.device)
        self.xd = torch.empty((p_max * self.max_width,), dtype=torch.float16, device=self.device)
        # Split-K partials Z only used in decode / grouped fallback (up to max_dec_rows)
        z_elems = max(2 * GATEUP_CFG[2] * self.max_width, DOWN_CFG[2] * self.dims) * p_dec
        self.z = torch.empty((z_elems,), dtype=torch.float32, device=self.device)
        self.y = torch.empty((p_max, self.dims), dtype=torch.float32, device=self.device)
        max_dec_items = grouped.max_items(p_dec, self.experts, grouped.TILE)
        self.done = torch.zeros((max_dec_items * max(1, self.max_width // 128),), dtype=torch.int32, device=self.device)
        max_pre_items = grouped.max_items(p_pre, self.experts, grouped.PREFILL_TILE)
        self.order = torch.empty((max_pre_items,), dtype=torch.int32, device=self.device)

    def nbytes(self) -> int:
        tensors = [
            self.xg, self.xu, self.xd, self.z, self.y, self.done, self.order,
            self.plan_dec.members, self.plan_dec.items, self.plan_dec.counts,
            self.plan_dec.rank, self.plan_dec.hist,
            self.plan_prompt.members, self.plan_prompt.items, self.plan_prompt.counts,
            self.plan_prompt.rank, self.plan_prompt.hist,
        ]
        return sum(t.numel() * t.element_size() for t in tensors)


def _run_chunk(
    x: torch.Tensor,
    pick: torch.Tensor,
    ex: Exl3Experts,
    sc: Exl3QwenScratch,
    out_y: torch.Tensor,
    R: int,
    prefill: bool,
) -> None:
    ext = _ext(ex.codebook)
    slots = sc.slots
    P = R * slots
    D, NI = ex.dims, ex.width
    xg = sc.xg[:P]
    xu = sc.xu[:P]
    xd = sc.xd[:P * NI].view(P, NI)

    if not prefill and R < PROMPT_ROWS:
        grouped.route(pick, sc.plan_dec, grouped.TILE)
        items = grouped.max_items(P, sc.experts, grouped.TILE)
        use_dec = bool(ACTIVE_KNOBS["dec"]) and D in (2560, 2048) and NI in DEC_WIDTHS
        fuse = int(ACTIVE_KNOBS["fuse"])
        ld = int(ACTIVE_KNOBS["loads"])
        if use_dec:
            xrow = ex.shared_suh is not None
            if xrow:
                ext.rot_rows(x, x.stride(0), ex.shared_suh, xg[:R], R, D)
                x0 = x1 = xg[:R]
            else:
                ext.rot_in(x, x.stride(0), pick, ex.suh_g, ex.suh_u, xg, xu, R, D, slots)
                x0, x1 = xg, xu
            _sk_gu = 2 if D == 2048 else 4
            ext.dec(
                x0, x1, ex.gt, ex.ut, sc.plan_dec.items, sc.plan_dec.counts, sc.plan_dec.members,
                sc.z, 2, D, NI, P, _sk_gu, items, slots, 2 if (fuse & 2) else 0, xrow,
                ex.svh_g, ex.svh_u, ex.suh_d, xd, 0.0, sc.done, ld,
            )
            if not (fuse & 2):
                ext.gateup_epilogue(sc.z, pick, ex.svh_g, ex.svh_u, ex.suh_d, xd, R, P, NI, _sk_gu, slots, 0.0)
            ext.dec(
                xd, xd, ex.dt, ex.dt, sc.plan_dec.items, sc.plan_dec.counts, sc.plan_dec.members,
                sc.z, 1, NI, D, P, 1, items, slots, 1 if (fuse & 1) else 0, False,
                ex.svh_d, ex.svh_d, ex.svh_d, out_y, 0.0, sc.done, ld,
            )
            if not (fuse & 1):
                ext.down_epilogue(sc.z, pick, ex.svh_d, out_y, R, P, D, 1, slots)
            return

        ext.rot_in(x, x.stride(0), pick, ex.suh_g, ex.suh_u, xg, xu, R, D, slots)
        nt, w, sk = GATEUP_CFG
        ext.grouped(xg, xu, ex.gt, ex.ut, sc.plan_dec.items, sc.plan_dec.counts, sc.plan_dec.members,
                    sc.z, 2, D, NI, P, sk, items, nt, w, False, True, False)
        ext.gateup_epilogue(sc.z, pick, ex.svh_g, ex.svh_u, ex.suh_d, xd, R, P, NI, sk, slots, 0.0)
        nt, w, sk = DOWN_CFG
        ext.grouped(xd, xd, ex.dt, ex.dt, sc.plan_dec.items, sc.plan_dec.counts, sc.plan_dec.members,
                    sc.z, 1, NI, D, P, sk, items, nt, w, False, True, False)
        ext.down_epilogue(sc.z, pick, ex.svh_d, out_y, R, P, D, sk, slots)
        return

    grouped.route(pick, sc.plan_prompt, grouped.PREFILL_TILE)
    items = grouped.max_items(P, sc.experts, sc.plan_prompt.tile)
    shx = ex.shared_suh is not None
    if shx:
        ext.rot_rows(x, x.stride(0), ex.shared_suh, xg[:R], R, D)
        x0 = x1 = xg[:R]
    else:
        ext.rot_in(x, x.stride(0), pick, ex.suh_g, ex.suh_u, xg, xu, R, D, slots)
        x0, x1 = xg, xu
    order = sc.order if ACTIVE_KNOBS["order"] else None
    ext.prompt(
        x0, x1, ex.gt, ex.ut, ex.dt, sc.plan_prompt.items, sc.plan_prompt.counts, sc.plan_prompt.members,
        ex.svh_g, ex.svh_u, ex.suh_d, ex.svh_d, xd, out_y, D, NI, ex.count, items, 0.0,
        sc.plan_prompt.tile, slots, shx, order,
    )


def routed_moe(
    x: torch.Tensor,
    router_rows: torch.Tensor,
    ex: Exl3Experts,
    buf_moe: moe_mod.MoEBuffers,
    sc: Exl3QwenScratch,
    R: int,
    *,
    prefill: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Route x [R, D] across 512 routed + 1 shared expert and return (y [R, slots, D] fp32, wts [R, slots] fp32)."""
    slots = sc.slots
    routed_count = ex.count - 1
    top_k = slots - 1
    moe_mod.router(x, router_rows, buf_moe.logits[:R])
    moe_mod.select_rows(buf_moe.logits[:R], buf_moe, top_k, routed_count)
    if R <= sc.max_prefill_rows:
        y = sc.y[:R * slots]
        _run_chunk(x, buf_moe.pick[:R], ex, sc, y, R, prefill)
        return y.view(R, slots, ex.dims), buf_moe.wts[:R]

    out = torch.empty((R, slots, ex.dims), dtype=torch.float32, device=x.device)
    step = sc.max_prefill_rows
    for r0 in range(0, R, step):
        n = min(step, R - r0)
        ychunk = sc.y[:n * slots]
        _run_chunk(x[r0:r0 + n], buf_moe.pick[r0:r0 + n], ex, sc, ychunk, n, True)
        out[r0:r0 + n].copy_(ychunk.view(n, slots, ex.dims))
    return out, buf_moe.wts[:R]
