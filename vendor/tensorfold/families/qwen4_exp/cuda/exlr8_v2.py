"""Load Qwen3.8-Flash-Next EXLR8 v2 K4 checkpoints on TP1 or TP2 (64KiB/UVM safe preadv, exact tile layouts)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import math
import os
from pathlib import Path
import struct
import time
from typing import Any

import numpy as np
import torch

from tensorfold.cuda.exl3.linear import Exl3Linear
from tensorfold.cuda.nvfp4.linear import Fp8BlockLinear, Mx8Linear

from ..host_table import open_g6ple, open_table
from . import exl3_mm, exl3_qwen_moe, yarn
from .bf16 import b16_from_rows, make_hc_fp8, quantize4, stack_b16
from .exl3_qwen_moe import PROMPT_ROWS, Exl3Experts, Exl3QwenScratch
from .weight_types import AttnW, Config, GDNW, HC, LayerW, MoEW, PLEW, Weights

ACTIVE_DENSE: dict[str, bool] = {
    "k4_fast": os.environ.get("TF_QWEN_DENSE_K4_FAST", "0") != "0",
    "bf16_prefill": os.environ.get("TF_QWEN_DENSE_BF16_PREFILL", "1") != "0",
}
FAST_DENSE_SHAPES: dict[tuple[int, int], int] = {
    (2560, 3072): 6,  # TP2 GDN out_proj -> STEPS = 3072 / (64 * 6) = 8
    (2560, 2048): 8,  # TP2 QSA o_proj   -> STEPS = 2048 / (64 * 8) = 4
    (2560, 6144): 6,  # TP1 GDN out_proj -> STEPS = 6144 / (64 * 6) = 16
    (2560, 4096): 4,  # TP1 QSA o_proj   -> STEPS = 4096 / (64 * 4) = 16
}
FAST_DENSE_MAX_M = 32
_HAD128_CACHE: dict[torch.device, torch.Tensor] = {}


def _had128(device: torch.device) -> torch.Tensor:
    dev = torch.device(device)
    got = _HAD128_CACHE.get(dev)
    if got is None:
        h2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32, device=dev)
        h = h2
        for _ in range(6):
            h = torch.kron(h, h2)
        got = (h * (128.0 ** -0.5)).contiguous()
        _HAD128_CACHE[dev] = got
    return got


class FastDenseScratch:
    """Static pre-allocated workspace for unrolled SM121 `ext.dec` dense K4 projections (CUDA-graph safe)."""

    def __init__(self, max_k: int, max_n: int, max_sk: int, device: torch.device) -> None:
        dev = torch.device(device)
        m_cap = FAST_DENSE_MAX_M
        self.xh = torch.empty((m_cap * max_k,), dtype=torch.float16, device=dev)
        self.z = torch.empty((max_sk * m_cap * max_n,), dtype=torch.float32, device=dev)
        self.out_f32 = torch.empty((m_cap * max_n,), dtype=torch.float32, device=dev)
        self.done = torch.zeros((8,), dtype=torch.int32, device=dev)
        self.pick_zero = torch.zeros((m_cap,), dtype=torch.int32, device=dev)
        self.members = torch.arange(m_cap, dtype=torch.int32, device=dev)
        self.plans: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for m in range(1, m_cap + 1):
            cnt = math.ceil(m / 16)
            items = torch.tensor(
                [[0, j * 16, min(16, m - j * 16)] for j in range(cnt)],
                dtype=torch.int32,
                device=dev,
            )
            counts = torch.tensor([cnt], dtype=torch.int32, device=dev)
            self.plans[m] = (items, counts)

    def nbytes(self) -> int:
        base = sum(t.numel() * t.element_size() for t in (self.xh, self.z, self.out_f32, self.done, self.pick_zero, self.members))
        return base + sum(a.numel() * 4 + b.numel() * 4 for a, b in self.plans.values())


@dataclass
class FastDenseX3(exl3_mm.X3):
    """Dense K4 projection using unrolled 16-byte-prefetched `ext.dec` in decode and cuBLAS BF16 TensorCores in prefill."""

    tw: torch.Tensor | None = field(default=None, repr=False)
    sk: int = 0
    w_bf16: torch.Tensor | None = field(default=None, repr=False)
    fsc: FastDenseScratch | None = field(default=None, repr=False)

    def nbytes(self) -> int:
        extra = (0 if self.tw is None else self.tw.numel() * 4) + (0 if self.w_bf16 is None else self.w_bf16.numel() * 2)
        return super().nbytes() + extra

    def __call__(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        m = x.shape[0]
        if ACTIVE_DENSE["k4_fast"] and self.tw is not None and self.fsc is not None and 1 <= m <= FAST_DENSE_MAX_M:
            fsc = self.fsc
            items, counts = fsc.plans[m]
            xh = fsc.xh[:m * self.k].view(m, self.k)
            z = fsc.z[:self.sk * m * self.n]
            direct = out.dtype == torch.float32 and out.is_contiguous() and out.shape == (m, self.n)
            y_f32 = out if direct else fsc.out_f32[:m * self.n].view(m, self.n)
            xb = x if (x.dtype == torch.bfloat16 and x.stride(-1) == 1) else x.to(torch.bfloat16).contiguous()
            ext = exl3_qwen_moe._ext()
            ext.rot_rows(xb, xb.stride(0), self.lin.suh, xh, m, self.k)
            ld = int(exl3_qwen_moe.ACTIVE_KNOBS["loads"]) or 3
            ext.dec(
                xh, xh, self.tw, self.tw, items, counts, fsc.members[:m],
                z, 1, self.k, self.n, m, self.sk, items.shape[0], 1, 0, False,
                self.lin.svh, self.lin.svh, self.lin.svh, y_f32, 0.0, fsc.done, ld,
            )
            ext.down_epilogue(z, fsc.pick_zero[:m], self.lin.svh, y_f32, m, m, self.n, self.sk, 1)
            if not direct:
                out.copy_(y_f32)
            return out
        return super().__call__(x, out)

    def prefill(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        if not self.head and ACTIVE_DENSE["bf16_prefill"] and self.w_bf16 is not None:
            xb = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
            if out.dtype == torch.bfloat16 and out.is_contiguous() and out.shape == (x.shape[0], self.n):
                torch.matmul(xb, self.w_bf16.T, out=out)
            else:
                out.copy_(torch.nn.functional.linear(xb, self.w_bf16))
            return out
        return super().prefill(x, out)

TRELLIS, INT4, MXFP8, FP8_BLOCK, FP8_ROW, BF16, FP32 = 1, 2, 3, 4, 5, 6, 7
REPL, OUT_SIDE, IN_SIDE = 0, 1, 2
PROJS = ("gate", "up", "down")

_DT = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "U16": torch.int16,
    "U32": torch.int32,
    "U64": torch.int64,
    "F8_E4M3": torch.float8_e4m3fn,
}


def is_exlr8_v2(model_dir: str | Path) -> bool:
    p = Path(model_dir)
    return (p / "manifests" / "exlr8-manifest-k4.json").is_file() or (p / "dense" / "exlr8-vocab.safetensors").is_file()


class SafePreadv:
    """64KiB/UVM-safe safetensors reader using os.preadv into anonymous RAM (never mmap) + POSIX_FADV_DONTNEED."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.fd = os.open(self.path, os.O_RDONLY)
        head = os.pread(self.fd, 8, 0)
        if len(head) != 8:
            os.close(self.fd)
            raise ValueError(f"{self.path}: truncated safetensors header")
        n = struct.unpack("<Q", head)[0]
        raw_hdr = os.pread(self.fd, n, 8)
        self.header: dict[str, Any] = json.loads(raw_hdr)
        self.meta: dict[str, Any] = self.header.pop("__metadata__", None) or {}
        self.start = 8 + n

    def has(self, name: str) -> bool:
        return name in self.header

    def names(self) -> list[str]:
        return [k for k in self.header if not k.startswith("__pad.")]

    def read_abs(self, offset: int, length: int) -> torch.Tensor:
        buf = bytearray(length)
        view = memoryview(buf)
        got = 0
        while got < length:
            n = os.preadv(self.fd, [view[got:got + (1 << 29)]], offset + got)
            if n <= 0:
                raise IOError(f"{self.path}: short preadv at {offset + got}")
            got += n
        return torch.frombuffer(buf, dtype=torch.uint8)

    def get(self, name: str) -> torch.Tensor:
        info = self.header[name]
        a, b = info["data_offsets"]
        raw = self.read_abs(self.start + a, b - a)
        dt = info["dtype"]
        if dt == "F8_E4M3":
            return raw.reshape(info["shape"]).view(torch.float8_e4m3fn)
        return raw.view(_DT[dt]).reshape(info["shape"])

    def close(self, drop_cache: bool = True) -> None:
        if self.fd >= 0:
            if drop_cache:
                try:
                    os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_DONTNEED)
                except (OSError, AttributeError):
                    pass
            os.close(self.fd)
            self.fd = -1


@dataclass
class Exlr8Scratch:
    """Shared runtime scratch for Qwen3.8 EXLR8 v2 K4 experts and K4 output projections."""

    moe: Exl3QwenScratch
    x3: exl3_mm.Scratch

    def nbytes(self) -> int:
        x3_own = [self.x3.xh, self.x3.z, self.x3.tmp, self.x3.part]
        x3_bytes = sum(t.numel() * t.element_size() for t in x3_own if t is not None) + self.x3.prefill.nbytes()
        return self.moe.nbytes() + x3_bytes


def allocate_x3_linear_only(sc: exl3_mm.Scratch, device: torch.device) -> None:
    """Allocate Exl3Linear decode/prefill scratch plus shared FastDenseScratch on `sc`."""

    rows = exl3_mm.ROWS
    xh = z = tmp = part = 1
    max_fk = max_fn = max_fsk = 0
    for u in sc.users:
        if isinstance(u, exl3_mm.X3):
            xh = max(xh, rows * u.lin.k)
            if u.lin.split[0] > 1:
                z = max(z, u.lin.split[0] * rows * u.lin.n)
        if isinstance(u, FastDenseX3) and u.tw is not None:
            max_fk = max(max_fk, u.k)
            max_fn = max(max_fn, u.n)
            max_fsk = max(max_fsk, u.sk)
    sc.xh = torch.empty((xh,), dtype=torch.float16, device=device)
    sc.z = torch.empty((z,), dtype=torch.float32, device=device)
    sc.tmp = torch.empty((tmp,), dtype=torch.bfloat16, device=device)
    sc.part = torch.empty((part,), dtype=torch.float32, device=device)
    if max_fk > 0 and torch.device(device).type == "cuda":
        fsc = FastDenseScratch(max_fk, max_fn, max_fsk, device)
        sc.fast_dense = fsc
        for u in sc.users:
            if isinstance(u, FastDenseX3) and u.tw is not None:
                u.fsc = fsc


def expert_unit_slice(layer_id: int, rank: int, world: int, total_units: int = 5) -> tuple[int, int]:
    """Return [u0, u1) 128-channel units owned by `rank` on layer `layer_id`.
    TP1 owns [0, 5) (640); TP2 parity-alternates [0, 3) (384) and [3, 5) (256) so both ranks hold equal VRAM/compute."""

    if world == 1:
        return 0, total_units
    if world == 2 and total_units == 5:
        return (0, 3) if ((rank + layer_id) % 2 == 0) else (3, 5)
    per = total_units // world
    rem = total_units % world
    # Rotate remainder by layer_id
    widths = [per + (1 if ((r + layer_id) % world) < rem else 0) for r in range(world)]
    u0 = sum(widths[:rank])
    return u0, u0 + widths[rank]


def unpack_expert_units(
    idx_file: SafePreadv,
    k4_file: SafePreadv,
    layer_id: int,
    rank: int,
    world: int,
    device: torch.device | str,
    *,
    codebook: str | None = None,
    dims: int | None = None,
    inter: int | None = None,
    n_routed: int | None = None,
) -> Exl3Experts:
    """Unpack this rank's share of 512 routed + 1 shared expert (E = 513) into Exl3Experts."""

    dev = torch.device(device)
    meta = idx_file.meta
    D = int(dims if dims is not None else meta.get("hidden_size", 2560))
    I = int(inter if inter is not None else meta.get("moe_intermediate_size", 640))
    E_routed = int(n_routed if n_routed is not None else meta.get("n_routed_experts", 512))
    cb = codebook or ("pmcgx" if "pmcgx" in str(meta.get("codebook", "")).lower() else "mcg")
    U = I // 128
    u0, u1 = expert_unit_slice(layer_id, rank, world, U)
    nu = u1 - u0
    NI = nu * 128
    lo, hi = u0 * 128, u1 * 128
    unit_bytes = D * 64  # K=4: (D/16) * 8 * 128 bytes = D * 64 = 163,840 bytes

    signs_in = idx_file.get("signs.in").to(torch.float16)     # [D]
    signs_out = idx_file.get("signs.out").to(torch.float16)   # [D]
    r_idx = idx_file.get("k4.index")                          # [512, 3, U, 2]
    s_idx = idx_file.get("shared.k4.index")                   # [1, 3, U, 2]

    def load_proj_words(proj_idx: int, is_down: bool) -> torch.Tensor:
        # Read routed contiguous span + shared contiguous span in 2 large sequential preadv calls
        r_offs = r_idx[:, proj_idx, u0:u1, 0]
        r_lens = r_idx[:, proj_idx, u0:u1, 1]
        if not bool((r_lens == unit_bytes).all()):
            raise ValueError(f"layer {layer_id} proj {proj_idx}: unexpected unit byte length")
        r_min = int(r_offs.min())
        r_max = int((r_offs + r_lens).max())
        r_blob = k4_file.read_abs(r_min, r_max - r_min)

        s_offs = s_idx[0, proj_idx, u0:u1, 0]
        s_min = int(s_offs.min())
        s_max = int((s_offs + unit_bytes).max())
        s_blob = k4_file.read_abs(s_min, s_max - s_min)

        # Assemble [E_routed + 1, nu, unit_bytes // 4] int32 on CPU, then permute & move to GPU
        out_units = torch.empty((E_routed + 1, nu, unit_bytes // 4), dtype=torch.int32)
        for e in range(E_routed):
            for ui, u in enumerate(range(u0, u1)):
                rel = int(r_idx[e, proj_idx, u, 0]) - r_min
                out_units[e, ui] = r_blob[rel:rel + unit_bytes].view(torch.int32)
        for ui, u in enumerate(range(u0, u1)):
            rel = int(s_idx[0, proj_idx, u, 0]) - s_min
            out_units[E_routed, ui] = s_blob[rel:rel + unit_bytes].view(torch.int32)

        del r_blob, s_blob
        if not is_down:
            # Each unit is [D/16, 8, 32] -> concat units along dim=1 (N tiles) -> [E, D/16, nu*8, 32]
            t_cpu = out_units.view(E_routed + 1, nu, D // 16, 8, 32).permute(0, 2, 1, 3, 4).reshape(
                E_routed + 1, D // 16, NI // 16, 32
            ).contiguous()
        else:
            # Each down unit is stored tiles_in_major: [D/128, 8 (k16), 8 (col16), 32]
            # Reorder to [8 (k16), D/128, 8 (col16), 32] = [8, D/16, 32], then concat units along dim=0 (K tiles) -> [E, NI/16, D/16, 32]
            t_cpu = out_units.view(E_routed + 1, nu, D // 128, 8, 8, 32).permute(0, 1, 3, 2, 4, 5).reshape(
                E_routed + 1, NI // 16, D // 16, 32
            ).contiguous()
        del out_units
        return t_cpu.to(dev)

    gt = load_proj_words(0, is_down=False)
    ut = load_proj_words(1, is_down=False)
    dt = load_proj_words(2, is_down=True)

    def cat_block_scale(r_name: str, s_name: str, signs: torch.Tensor) -> torch.Tensor:
        blk = torch.cat([idx_file.get(r_name), idx_file.get(s_name)], dim=0)  # [513, D/128] fp16
        return (blk.repeat_interleave(128, dim=1) * signs[None, :]).to(dev, dtype=torch.float16).contiguous()

    def cat_chan_scale(r_name: str, s_name: str) -> torch.Tensor:
        ch = torch.cat([idx_file.get(r_name)[:, lo:hi], idx_file.get(s_name)[:, lo:hi]], dim=0)  # [513, NI] fp16
        return ch.to(dev, dtype=torch.float16).contiguous()

    suh_g = cat_block_scale("k4.gate.su_block", "shared.k4.gate.su_block", signs_in)
    suh_u = cat_block_scale("k4.up.su_block", "shared.k4.up.su_block", signs_in)
    svh_g = cat_chan_scale("k4.gate.svh", "shared.k4.gate.svh")
    svh_u = cat_chan_scale("k4.up.svh", "shared.k4.up.svh")
    suh_d = cat_chan_scale("k4.down.suh", "shared.k4.down.suh")
    svh_d = cat_block_scale("k4.down.sv_block", "shared.k4.down.sv_block", signs_out)

    return Exl3Experts(
        gt=gt, ut=ut, dt=dt,
        suh_g=suh_g, suh_u=suh_u, svh_g=svh_g, svh_u=svh_u, suh_d=suh_d, svh_d=svh_d,
        count=E_routed + 1, width=NI, dims=D, codebook=cb,
    )


def unpack_dense_trellis(
    f: SafePreadv,
    key: str,
    sc: exl3_mm.Scratch,
    device: torch.device,
    *,
    col_slice: slice | None = None,
    row_slice: slice | None = None,
    head: bool = False,
) -> exl3_mm.X3:
    """Decode an EXLR8 v2 TRELLIS dense matrix (`out_proj` / `o_proj`) into `exl3_mm.X3` (`codebook='mcg2'`)."""

    rec = f.get(key + ".record")
    fmt, out_dim, in_dim, k_bits, side = (int(x) for x in rec[:5])
    if fmt != TRELLIS or k_bits != 4:
        raise ValueError(f"{key}: expected K4 TRELLIS record, got fmt={fmt} K={k_bits}")
    ent = f.get(key + ".trellis")     # uint8 [blocks, bytes_per_128_block]
    suh = f.get(key + ".suh")         # fp16 [in_dim]
    svh = f.get(key + ".svh")         # fp16 [out_dim]

    if side == IN_SIDE:
        if row_slice is not None:
            raise ValueError(f"{key}: IN_SIDE trellis cannot slice output rows")
        k0, k1 = (0, in_dim) if col_slice is None else (int(col_slice.start), int(col_slice.stop))
        if k0 % 128 or k1 % 128:
            raise ValueError(f"{key}: col_slice [{k0}, {k1}) must be 128-aligned")
        b0, b1 = k0 // 128, k1 // 128
        k_loc = k1 - k0
        # Stored tiles_in_major per 128-input block: [nb_k, out_dim // 128, 8 (k16), 8 (n16), 128 bytes]
        tr_i16 = (
            ent[b0:b1]
            .contiguous()
            .view(torch.int16)
            .view(k_loc // 128, out_dim // 128, 8, 8, 64)
            .permute(0, 2, 1, 3, 4)
            .reshape(k_loc // 16, out_dim // 16, 64)
            .contiguous()
        )
        suh_loc = suh[k0:k1].contiguous()
        svh_loc = svh.contiguous()
    else:
        if col_slice is not None:
            raise ValueError(f"{key}: OUT_SIDE trellis cannot slice input cols")
        n0, n1 = (0, out_dim) if row_slice is None else (int(row_slice.start), int(row_slice.stop))
        if n0 % 128 or n1 % 128:
            raise ValueError(f"{key}: row_slice [{n0}, {n1}) must be 128-aligned")
        b0, b1 = n0 // 128, n1 // 128
        n_loc = n1 - n0
        # Stored tiles_out_major per 128-output block: [nb_n, in_dim // 16, 8 (n16), 128 bytes]
        tr_i16 = (
            ent[b0:b1]
            .contiguous()
            .view(torch.int16)
            .view(n_loc // 128, in_dim // 16, 8, 64)
            .permute(1, 0, 2, 3)
            .reshape(in_dim // 16, n_loc // 16, 64)
            .contiguous()
        )
        suh_loc = suh.contiguous()
        svh_loc = svh[n0:n1].contiguous()

    lin = Exl3Linear.from_tensors(tr_i16, suh_loc, svh_loc, "mcg2", None, device=device)
    dev = torch.device(device)
    sk_fast = FAST_DENSE_SHAPES.get((lin.n, lin.k), 0)
    if dev.type == "cuda" and sk_fast > 0 and not head:
        tw = tr_i16.to(dev).contiguous().view(torch.int32).unsqueeze(0)
        wq = lin.unpack().float()  # [K, N]
        had = _had128(dev)
        xk = (had @ wq.view(-1, 128, lin.n)).view(lin.k, lin.n) * lin.suh.float().unsqueeze(1)
        yk = (xk.view(lin.k, -1, 128) @ had).view(lin.k, lin.n) * lin.svh.float().unsqueeze(0)
        w_bf16 = yk.T.to(torch.bfloat16).contiguous()  # [N, K]
        del wq, xk, yk
        got: exl3_mm.X3 = FastDenseX3(lin, sc, head=head, tw=tw, sk=sk_fast, w_bf16=w_bf16)
    else:
        got = exl3_mm.X3(lin, sc, head=head)
    sc.users.append(got)
    return got


def _mxfp8_pair(f: SafePreadv, key: str, rows=None) -> tuple[torch.Tensor, torch.Tensor]:
    rec = f.get(key + ".record")
    if int(rec[0]) != MXFP8:
        raise ValueError(f"{key}: expected MXFP8 record, got {int(rec[0])}")
    w = f.get(key + ".fp8").view(torch.float8_e4m3fn)
    s = f.get(key + ".e8m0")
    if rows is not None:
        if torch.is_tensor(rows):
            idx = rows.cpu()
            w, s = w.index_select(0, idx), s.index_select(0, idx)
        else:
            w, s = w[rows], s[rows]
    return w.contiguous(), s.contiguous()


def load(
    model_dir: str | Path,
    device: str = "cuda",
    *,
    mtp: bool = False,
    tp: tuple[int, int] | None = None,
    draft_vocab: int | str | None = None,
    ple_on_ssd: bool = False,
    table_reads: list | None = None,
    max_dec_rows: int = 32,
    max_prefill_rows: int = 2048,
) -> Weights:
    """Load rank `tp` of a Qwen3.8-Flash-Next EXLR8 v2 K4 release directory."""

    t0 = time.time()
    env_pr = int((os.environ.get("TENSORFOLD_PREFILL_ROWS", "") or "0").strip() or "0")
    max_prefill_rows = max(int(max_prefill_rows), env_pr)
    model_dir = Path(model_dir)
    dev = torch.device(device)
    full = Config.read(model_dir)
    rank, world = tp if tp is not None else (0, 1)
    cfg = full if world == 1 else replace(
        full,
        heads=full.heads // world,
        kv_heads=full.kv_heads // world,
        nk=full.nk // world,
        nv=full.nv // world,
        moe_width=full.moe_width // world,
        shared_width=full.shared_width // world,
    )
    cfg.quant = "exlr8"

    if (model_dir / "dense" / "exlr8-dense.safetensors").is_file():
        return _load_v4_bf16_dense(
            model_dir, dev, full=full, cfg=cfg, rank=rank, world=world,
            ple_on_ssd=ple_on_ssd, table_reads=table_reads,
            max_dec_rows=max_dec_rows, max_prefill_rows=max_prefill_rows, t0=t0,
        )

    # Check norm centering on layer 0's attn_hyper_connection.hc_norm.weight
    f0 = SafePreadv(model_dir / "dense" / "exlr8-dense-000.safetensors")
    try:
        m0 = float(f0.get("attn_hyper_connection.hc_norm.weight").float().mean())
    finally:
        f0.close(drop_cache=False)
    around_one = m0 > 0.5

    def cscale(f: SafePreadv, name: str) -> torch.Tensor:
        w = f.get(name).float()
        return (w if around_one else 1.0 + w).to(dev).contiguous()

    def b16(f: SafePreadv, key: str):
        rec = f.get(key + ".record")
        if int(rec[0]) != BF16:
            raise ValueError(f"{key}: expected BF16 record, got {int(rec[0])}")
        return b16_from_rows(f.get(key + ".bf16").to(dev, dtype=torch.bfloat16))

    def hc_load(f: SafePreadv, base: str, inject: bool) -> HC:
        parts = [b16(f, base + ".input_mix_weight_down")]
        if inject:
            parts.append(b16(f, base + ".block_inject_weight"))
        hc = HC(stack_b16(parts), b16(f, base + ".input_mix_weight_up"), cscale(f, base + ".hc_norm.weight"), inject)
        if dev.type == "cuda":
            hc.down_fp8 = make_hc_fp8(hc.down)
            hc.up_fp8 = make_hc_fp8(hc.up)
        if world == 2:
            k_loc = 2 * full.hidden
            hc.down_tp = b16_from_rows(hc.down.weight[:, rank * k_loc:(rank + 1) * k_loc].contiguous())
            hc.up_tp = b16_from_rows(hc.up.weight[rank * k_loc:(rank + 1) * k_loc])
            hc.scale_tp = hc.scale[rank * k_loc:(rank + 1) * k_loc].contiguous()
            hc.tp_rank = rank
        return hc

    x3_sc = exl3_mm.Scratch(slots=cfg.top_k + 1)

    # 1. Load vocab + final mixer
    vf = SafePreadv(model_dir / "dense" / "exlr8-vocab.safetensors")
    try:
        emb_rec = vf.get("embed_tokens.record")
        if int(emb_rec[0]) == FP8_ROW:
            efp8 = vf.get("embed_tokens.fp8").to(dev).view(torch.float8_e4m3fn)
            esc = vf.get("embed_tokens.scale").to(dev, dtype=torch.float32)
            embed_bf16 = torch.empty(efp8.shape, dtype=torch.bfloat16, device=dev)
            for r0 in range(0, efp8.shape[0], 32768):
                r1 = min(efp8.shape[0], r0 + 32768)
                embed_bf16[r0:r1] = (efp8[r0:r1].float() * esc[r0:r1, None]).to(torch.bfloat16)
            del efp8, esc
        else:
            embed_bf16 = vf.get("embed_tokens.bf16").to(dev, dtype=torch.bfloat16).contiguous()
        embed = (embed_bf16,)

        mixer = hc_load(vf, "hyper_connection_mixer", inject=False)

        vl = full.vocab // world
        vlo, vhi = rank * vl, (rank + 1) * vl
        h_rec = vf.get("lm_head.record")
        if int(h_rec[0]) == FP8_ROW:
            hfp8 = vf.get("lm_head.fp8")[vlo:vhi].to(dev).view(torch.float8_e4m3fn).contiguous()
            hsc = vf.get("lm_head.scale")[vlo:vhi].to(dev, dtype=torch.float32)
            cols = hsc[:, None].expand(vl, full.hidden // 64).contiguous()
            head = replace(Fp8BlockLinear.from_rows(hfp8, cols), lane=True)
            # Full-shard Q4 draft head (158 MiB/rank on TP2) so DFlash2 never drops CJK/tool tokens
            head_bf16_chunk = torch.empty((vl, full.hidden), dtype=torch.bfloat16, device=dev)
            for r0 in range(0, vl, 16384):
                r1 = min(vl, r0 + 16384)
                head_bf16_chunk[r0:r1] = (hfp8[r0:r1].float() * hsc[r0:r1, None]).to(torch.bfloat16)
            draft_head = quantize4(head_bf16_chunk)
            del hfp8, hsc, cols, head_bf16_chunk
        else:
            hbf = vf.get("lm_head.bf16")[vlo:vhi].to(dev, dtype=torch.bfloat16).contiguous()
            head = b16_from_rows(hbf)
            draft_head = quantize4(hbf)
            del hbf
    finally:
        vf.close(drop_cache=True)
    torch.cuda.empty_cache()

    # 2. Load all 48 decoder layers
    loaded: list[LayerW] = []
    max_ni = 0
    one = world == 1
    for i in range(cfg.layers):
        df = SafePreadv(model_dir / "dense" / f"exlr8-dense-{i:03d}.safetensors")
        idx_f = SafePreadv(model_dir / "experts" / f"exlr8-layer-{i:03d}.index.safetensors")
        k4_f = SafePreadv(model_dir / "experts" / f"exlr8-layer-{i:03d}.k4.safetensors")
        try:
            attn_hc = hc_load(df, "attn_hyper_connection", inject=True)
            mlp_hc = hc_load(df, "mlp_hyper_connection", inject=True)
            is_lin = cfg.layer_types[i] == "linear"
            if is_lin:
                kl, vl_g = full.nk // world, full.nv // world
                dk, dv = full.dk, full.dv
                q_rows = torch.arange(rank * kl * dk, (rank + 1) * kl * dk)
                v_rows = 2 * full.nk * dk + torch.arange(rank * vl_g * dv, (rank + 1) * vl_g * dv)
                channels = torch.cat([q_rows, full.nk * dk + q_rows, v_rows])
                p_parts = [
                    _mxfp8_pair(df, "linear_attn.in_proj_qkv", None if one else channels),
                    _mxfp8_pair(df, "linear_attn.in_proj_z", None if one else slice(rank * vl_g * dv, (rank + 1) * vl_g * dv)),
                    _mxfp8_pair(df, "linear_attn.in_proj_b", None if one else slice(rank * vl_g, (rank + 1) * vl_g)),
                    _mxfp8_pair(df, "linear_attn.in_proj_a", None if one else slice(rank * vl_g, (rank + 1) * vl_g)),
                ]
                proj = Mx8Linear.from_checkpoint(
                    torch.cat([w for w, _ in p_parts]).to(dev),
                    torch.cat([s for _, s in p_parts]).to(dev),
                )
                del p_parts
                conv = df.get("linear_attn.conv1d.weight").reshape(full.conv_dim, full.conv_kernel).to(torch.bfloat16)
                conv = conv.index_select(0, channels).to(dev).contiguous()
                a_log = df.get("linear_attn.A_log").float()[rank * vl_g:(rank + 1) * vl_g].to(dev).contiguous()
                dt_bias = df.get("linear_attn.dt_bias").float()[rank * vl_g:(rank + 1) * vl_g].to(dev).contiguous()
                gnorm = df.get("linear_attn.norm.weight").to(dev, dtype=torch.bfloat16).contiguous()
                gout = unpack_dense_trellis(
                    df, "linear_attn.out_proj", x3_sc, dev,
                    col_slice=None if one else slice(rank * vl_g * dv, (rank + 1) * vl_g * dv),
                )
                gdn_w, attn_w = GDNW(proj, conv, a_log, dt_bias, gnorm, gout), None
            else:
                hd = full.head_dim
                hl, kl_a = full.heads // world, full.kv_heads // world
                p_parts = [
                    _mxfp8_pair(df, "self_attn.q_proj", None if one else slice(rank * hl * 2 * hd, (rank + 1) * hl * 2 * hd)),
                    _mxfp8_pair(df, "self_attn.k_proj", None if one else slice(rank * kl_a * hd, (rank + 1) * kl_a * hd)),
                    _mxfp8_pair(df, "self_attn.v_proj", None if one else slice(rank * kl_a * hd, (rank + 1) * kl_a * hd)),
                    _mxfp8_pair(df, "self_attn.indexer.index_qk_proj", None),
                ]
                proj = Mx8Linear.from_checkpoint(
                    torch.cat([w for w, _ in p_parts]).to(dev),
                    torch.cat([s for _, s in p_parts]).to(dev),
                )
                del p_parts
                ao = unpack_dense_trellis(
                    df, "self_attn.o_proj", x3_sc, dev,
                    col_slice=None if one else slice(rank * hl * hd, (rank + 1) * hl * hd),
                )
                gdn_w = None
                attn_w = AttnW(
                    proj,
                    cscale(df, "self_attn.q_norm.weight"),
                    cscale(df, "self_attn.k_norm.weight"),
                    cscale(df, "self_attn.indexer.q_layernorm.weight"),
                    cscale(df, "self_attn.indexer.k_layernorm.weight"),
                    ao,
                )

            router_rows = df.get("mlp.gate.bf16").to(dev, dtype=torch.bfloat16)
            sgate = df.get("mlp.shared_expert_gate.bf16").to(dev, dtype=torch.bfloat16).reshape(1, full.hidden)
            router = torch.cat([router_rows, sgate], dim=0).contiguous()
            experts = unpack_expert_units(idx_f, k4_f, i, rank, world, dev)
            max_ni = max(max_ni, experts.width)
            moe_w = MoEW(router, experts)

            ple_w = None
            if i in cfg.ple_layers:
                ple_index = cfg.ple_layers.index(i)
                ngram = cfg.ngram(ple_index)
                pbase = "ple.ple_embedding."
                ngram.check(
                    df.get(pbase + "layer_multipliers").numpy(),
                    df.get(pbase + "ngram_heads_offsets").numpy(),
                    df.get(pbase + "ngram_heads_vocab_sizes").numpy(),
                )
                hf_pbase = f"model.language_model.layers.{i}.ple.ple_embedding.ngram_embedding"
                shards_list = [
                    (f"dense/exlr8-extra-ple-{s // 16:02d}.safetensors", f"{hf_pbase}.shard_{s}")
                    for s in range(cfg.ngram_shards)
                ]

                def _ple_scale(field: str) -> float:
                    pf0 = SafePreadv(model_dir / "dense" / "exlr8-extra-ple-00.safetensors")
                    try:
                        val = pf0.get(f"{hf_pbase}.{field}").float().reshape(-1)[0]
                        return float(val)
                    finally:
                        pf0.close(drop_cache=False)

                table = open_table(model_dir, shards_list, _ple_scale, ssd=ple_on_ssd)
                if getattr(table, "width", ngram.dims) != ngram.dims or table.rows != ngram.rows:
                    raise ValueError(f"layer {i} PLE table mismatch: {table.rows}x{getattr(table, 'width', -1)}")
                if table_reads is not None and not ple_on_ssd:
                    from tensorfold.cuda.direct_read import in_background

                    in_background(table.prefetch, table_reads)
                kp_w, kp_s = _mxfp8_pair(df, "ple.key_proj")
                vp_w, vp_s = _mxfp8_pair(df, "ple.value_proj")
                key_proj = Mx8Linear.from_checkpoint(kp_w.to(dev), kp_s.to(dev))
                val_proj = Mx8Linear.from_checkpoint(vp_w.to(dev), vp_s.to(dev))
                kv_sharded = None
                del kp_w, kp_s, vp_w, vp_s
                pconv = df.get("ple.conv1d.weight").reshape(cfg.streams * cfg.hidden, cfg.ple_kernel).to(dev, dtype=torch.bfloat16).contiguous()
                ple_w = PLEW(
                    table,
                    key_proj,
                    val_proj,
                    cscale(df, "ple.norm_key.weight"),
                    cscale(df, "ple.norm_query.weight"),
                    cscale(df, "ple.norm_conv.weight"),
                    pconv,
                    ngram,
                )
                ple_w.kv_sharded = kv_sharded

            loaded.append(LayerW(i, is_lin, attn_hc, mlp_hc, gdn_w, attn_w, moe_w, ple_w))
        finally:
            df.close(drop_cache=True)
            idx_f.close(drop_cache=True)
            k4_f.close(drop_cache=True)
        if i % 8 == 7:
            torch.cuda.empty_cache()

    allocate_x3_linear_only(x3_sc, dev)
    moe_sc = Exl3QwenScratch(
        max_dec_rows=max(max_dec_rows, PROMPT_ROWS),
        max_prefill_rows=max_prefill_rows,
        slots=cfg.top_k + 1,
        experts=full.experts + 1,
        dims=full.hidden,
        max_width=max_ni,
        device=dev,
    )

    inv = torch.tensor(cfg.rope_theta, dtype=torch.float64) ** (
        -torch.arange(0, cfg.rotary_dim // 2, dtype=torch.float64) / (cfg.rotary_dim // 2)
    )
    w = Weights(cfg, embed, loaded, mixer, head, inv.to(torch.float32).to(dev), around_one=around_one)
    w.meta.update(rank=rank, world=world, vocab_offset=rank * (full.vocab // world), full=full)
    w.draft_head = draft_head
    w.draft_ids = None
    w.exlr8 = Exlr8Scratch(moe=moe_sc, x3=x3_sc)
    torch.cuda.empty_cache()
    w.meta["load_seconds"] = time.time() - t0
    return yarn.apply(w)


def _load_v4_bf16_dense(
    model_dir: Path,
    dev: torch.device,
    *,
    full: Config,
    cfg: Config,
    rank: int,
    world: int,
    ple_on_ssd: bool,
    table_reads: list | None,
    max_dec_rows: int,
    max_prefill_rows: int,
    t0: float,
) -> Weights:
    """Load an EXLR8-v4 release with single BF16 dense/vocab safetensors, pmcgx K4 experts, and g6ple-v1 BF16 PLE."""

    if world != 1:
        raise ValueError("EXLR8-v4 BF16-dense loader currently supports TP1 (single GPU); pass --tp 1")

    use_fp8_dense = os.environ.get("TF_QWEN4_DENSE_FP8", "1").strip().lower() not in ("0", "off", "false", "no")

    def to_mx8(w_bf16: torch.Tensor) -> Mx8Linear:
        n, k = w_bf16.shape
        # Chunk along rows to keep staging VRAM small; exact OCP MXFP8 (32-elem E8M0 + E4M3, zero clipping)
        q_out = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=dev)
        s_out = torch.empty((n, k // 32), dtype=torch.uint8, device=dev)
        for r0 in range(0, n, 4096):
            r1 = min(n, r0 + 4096)
            wf = w_bf16[r0:r1].float().reshape(-1, k // 32, 32)
            amax = wf.abs().amax(dim=-1).clamp_min(1e-12)
            exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-127, 127).to(torch.int32)
            s_out[r0:r1] = (exp + 127).to(torch.uint8)
            sc = torch.ldexp(torch.ones_like(amax), exp)
            q_out[r0:r1] = (wf / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(-1, k)
        return Mx8Linear.from_checkpoint(q_out, s_out)

    def to_fp8_g64_head(w_bf16: torch.Tensor) -> Fp8BlockLinear:
        n, k = w_bf16.shape
        q_out = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=dev)
        cols = torch.empty((n, k // 64), dtype=torch.float32, device=dev)
        for r0 in range(0, n, 16384):
            r1 = min(n, r0 + 16384)
            wf = w_bf16[r0:r1].float().reshape(-1, k // 64, 64)
            sc = (wf.abs().amax(dim=-1) / 448.0).clamp_min(1e-12)
            cols[r0:r1] = sc
            q_out[r0:r1] = (wf / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(-1, k)
        return replace(Fp8BlockLinear.from_rows(q_out, cols), lane=True)

    pre = "model.language_model."
    df = SafePreadv(model_dir / "dense" / "exlr8-dense.safetensors")
    try:
        m0 = float(df.get(f"{pre}layers.0.attn_hyper_connection.hc_norm.weight").float().mean())
        around_one = m0 > 0.5

        def cscale(f: SafePreadv, name: str) -> torch.Tensor:
            w = f.get(name).float()
            return (w if around_one else 1.0 + w).to(dev).contiguous()

        def b16_raw(f: SafePreadv, name: str):
            return b16_from_rows(f.get(name).to(dev, dtype=torch.bfloat16).contiguous())

        def dense_lin(w_bf16: torch.Tensor):
            return to_mx8(w_bf16) if use_fp8_dense else b16_from_rows(w_bf16)

        def hc_load(f: SafePreadv, base: str, inject: bool) -> HC:
            parts = [b16_raw(f, base + ".input_mix_weight_down.weight")]
            if inject:
                parts.append(b16_raw(f, base + ".block_inject_weight.weight"))
            hc = HC(stack_b16(parts), b16_raw(f, base + ".input_mix_weight_up.weight"),
                    cscale(f, base + ".hc_norm.weight"), inject)
            if dev.type == "cuda":
                hc.down_fp8 = make_hc_fp8(hc.down)
                hc.up_fp8 = make_hc_fp8(hc.up)
            return hc

        vf = SafePreadv(model_dir / "dense" / "exlr8-vocab.safetensors")
        try:
            embed_bf16 = vf.get(f"{pre}embed_tokens.weight").to(dev, dtype=torch.bfloat16).contiguous()
            embed = (embed_bf16,)
            mixer = hc_load(vf, f"{pre}hyper_connection_mixer", inject=False)
            hbf = vf.get("lm_head.weight").to(dev, dtype=torch.bfloat16).contiguous()
            head = to_fp8_g64_head(hbf) if use_fp8_dense else b16_from_rows(hbf)
            use_q4_dhead = os.environ.get("TF_QWEN4_Q4_DRAFT_HEAD", "0").strip().lower() in ("1", "true", "yes")
            draft_head = quantize4(hbf) if use_q4_dhead else None
            del hbf
        finally:
            vf.close(drop_cache=True)
        torch.cuda.empty_cache()

        loaded: list[LayerW] = []
        max_ni = 0
        for i in range(cfg.layers):
            lp = f"{pre}layers.{i}."
            idx_f = SafePreadv(model_dir / "experts" / f"exlr8-layer-{i:03d}.index.safetensors")
            k4_f = SafePreadv(model_dir / "experts" / f"exlr8-layer-{i:03d}.k4.safetensors")
            try:
                attn_hc = hc_load(df, lp + "attn_hyper_connection", inject=True)
                mlp_hc = hc_load(df, lp + "mlp_hyper_connection", inject=True)
                is_lin = cfg.layer_types[i] == "linear"
                if is_lin:
                    proj_bf16 = torch.cat([
                        df.get(lp + "linear_attn.in_proj_qkv.weight"),
                        df.get(lp + "linear_attn.in_proj_z.weight"),
                        df.get(lp + "linear_attn.in_proj_b.weight"),
                        df.get(lp + "linear_attn.in_proj_a.weight"),
                    ], dim=0).to(dev, dtype=torch.bfloat16).contiguous()
                    proj = dense_lin(proj_bf16)
                    del proj_bf16
                    conv = df.get(lp + "linear_attn.conv1d.weight").reshape(
                        full.conv_dim, full.conv_kernel
                    ).to(dev, dtype=torch.bfloat16).contiguous()
                    a_log = df.get(lp + "linear_attn.A_log").float().to(dev).contiguous()
                    dt_bias = df.get(lp + "linear_attn.dt_bias").float().to(dev).contiguous()
                    gnorm = df.get(lp + "linear_attn.norm.weight").to(dev, dtype=torch.bfloat16).contiguous()
                    gout_bf16 = df.get(lp + "linear_attn.out_proj.weight").to(dev, dtype=torch.bfloat16).contiguous()
                    gout = dense_lin(gout_bf16)
                    del gout_bf16
                    gdn_w, attn_w = GDNW(proj, conv, a_log, dt_bias, gnorm, gout), None
                else:
                    proj_bf16 = torch.cat([
                        df.get(lp + "self_attn.q_proj.weight"),
                        df.get(lp + "self_attn.k_proj.weight"),
                        df.get(lp + "self_attn.v_proj.weight"),
                        df.get(lp + "self_attn.indexer.index_qk_proj.weight"),
                    ], dim=0).to(dev, dtype=torch.bfloat16).contiguous()
                    proj = dense_lin(proj_bf16)
                    del proj_bf16
                    ao_bf16 = df.get(lp + "self_attn.o_proj.weight").to(dev, dtype=torch.bfloat16).contiguous()
                    ao = dense_lin(ao_bf16)
                    del ao_bf16
                    gdn_w = None
                    attn_w = AttnW(
                        proj,
                        cscale(df, lp + "self_attn.q_norm.weight"),
                        cscale(df, lp + "self_attn.k_norm.weight"),
                        cscale(df, lp + "self_attn.indexer.q_layernorm.weight"),
                        cscale(df, lp + "self_attn.indexer.k_layernorm.weight"),
                        ao,
                    )

                router_rows = df.get(lp + "mlp.gate.weight").to(dev, dtype=torch.bfloat16)
                sgate = df.get(lp + "mlp.shared_expert_gate.weight").to(dev, dtype=torch.bfloat16).reshape(1, full.hidden)
                router = torch.cat([router_rows, sgate], dim=0).contiguous()
                experts = unpack_expert_units(
                    idx_f, k4_f, i, rank, world, dev,
                    dims=full.hidden, inter=full.moe_width, n_routed=full.experts,
                )
                max_ni = max(max_ni, experts.width)
                moe_w = MoEW(router, experts)

                ple_w = None
                if i in cfg.ple_layers:
                    ple_index = cfg.ple_layers.index(i)
                    ngram = cfg.ngram(ple_index)
                    pbase = lp + "ple.ple_embedding."
                    ngram.check(
                        df.get(pbase + "layer_multipliers").numpy(),
                        df.get(pbase + "ngram_heads_offsets").numpy(),
                        df.get(pbase + "ngram_heads_vocab_sizes").numpy(),
                    )
                    table = open_g6ple(model_dir, i)
                    if getattr(table, "width", ngram.dims) != ngram.dims or table.rows != ngram.rows:
                        raise ValueError(f"layer {i} PLE table mismatch: {table.rows}x{getattr(table, 'width', -1)}")
                    if table_reads is not None and not ple_on_ssd:
                        from tensorfold.cuda.direct_read import in_background

                        in_background(table.prefetch, table_reads)
                    kp_bf16 = df.get(lp + "ple.key_proj.weight").to(dev, dtype=torch.bfloat16).contiguous()
                    vp_bf16 = df.get(lp + "ple.value_proj.weight").to(dev, dtype=torch.bfloat16).contiguous()
                    key_proj = dense_lin(kp_bf16)
                    val_proj = dense_lin(vp_bf16)
                    del kp_bf16, vp_bf16
                    pconv = df.get(lp + "ple.conv1d.weight").reshape(
                        cfg.streams * cfg.hidden, cfg.ple_kernel
                    ).to(dev, dtype=torch.bfloat16).contiguous()
                    ple_w = PLEW(
                        table,
                        key_proj,
                        val_proj,
                        cscale(df, lp + "ple.norm_key.weight"),
                        cscale(df, lp + "ple.norm_query.weight"),
                        cscale(df, lp + "ple.norm_conv.weight"),
                        pconv,
                        ngram,
                    )
                    ple_w.kv_sharded = None

                loaded.append(LayerW(i, is_lin, attn_hc, mlp_hc, gdn_w, attn_w, moe_w, ple_w))
            finally:
                idx_f.close(drop_cache=True)
                k4_f.close(drop_cache=True)
            if i % 8 == 7:
                torch.cuda.empty_cache()
    finally:
        df.close(drop_cache=True)

    x3_sc = exl3_mm.Scratch(slots=cfg.top_k + 1)
    allocate_x3_linear_only(x3_sc, dev)
    moe_sc = Exl3QwenScratch(
        max_dec_rows=max(max_dec_rows, PROMPT_ROWS),
        max_prefill_rows=max_prefill_rows,
        slots=cfg.top_k + 1,
        experts=full.experts + 1,
        dims=full.hidden,
        max_width=max_ni,
        device=dev,
    )
    inv = torch.tensor(cfg.rope_theta, dtype=torch.float64) ** (
        -torch.arange(0, cfg.rotary_dim // 2, dtype=torch.float64) / (cfg.rotary_dim // 2)
    )
    w = Weights(cfg, embed, loaded, mixer, head, inv.to(torch.float32).to(dev), around_one=around_one)
    w.meta.update(rank=rank, world=world, vocab_offset=0, full=full, model_dir=str(model_dir))
    w.draft_head = draft_head
    w.draft_ids = None
    w.exlr8 = Exlr8Scratch(moe=moe_sc, x3=x3_sc)
    torch.cuda.empty_cache()
    w.meta["load_seconds"] = time.time() - t0
    return yarn.apply(w)


def exlr8_admit(
    model_dir: str | Path,
    requested: int | None,
    explicit: bool | None,
    torch_mod,
    geometry,
    *,
    rank: int = 0,
    world: int = 1,
    gather=None,
    draft_dir: Path | None = None,
    ple_on_ssd: bool = False,
) -> dict[str, Any]:
    """Header-accurate startup capacity admission for Qwen3.8 EXLR8 v2 K4 checkpoints on TP1 or TP2."""

    from tensorfold.cuda import build
    from tensorfold.cuda import capacity as cap
    from tensorfold.families.qwen4_exp.cuda.yarn import window as yarn_window

    model_dir = Path(model_dir)
    build.refuse_old_gpu(cap.floor(model_dir))
    error = None
    plan = None
    try:
        text = cap.config(model_dir)
        geom = geometry(text) if callable(geometry) else geometry

        # Compute exact resident GPU bytes, staging bytes, and host-mapped PLE bytes for this rank
        k4_exp = list((model_dir / "experts").glob("*.k4.safetensors")) + list((model_dir / "experts").glob("*.index.safetensors"))
        expert_bytes = sum(p.stat().st_size for p in (k4_exp or list((model_dir / "experts").glob("*.safetensors")))) // max(1, world)
        single_dense = model_dir / "dense" / "exlr8-dense.safetensors"
        dense_layer_bytes = (
            single_dense.stat().st_size if single_dense.is_file()
            else sum(p.stat().st_size for p in (model_dir / "dense").glob("exlr8-dense-*.safetensors"))
        )
        vocab_bytes = (model_dir / "dense" / "exlr8-vocab.safetensors").stat().st_size
        ple_files = sorted((model_dir / "dense").glob("exlr8-extra-ple-*.safetensors")) + sorted((model_dir / "ple").glob("exlr8-ple-*.bin"))
        mapped_bytes = 0 if ple_on_ssd else sum(p.stat().st_size for p in ple_files)

        # Embed expanded to BF16 (+636 MiB), lm_head sharded + Q4 draft_head, dense sharded ~60% on TP2, + ~320 MiB Exlr8Scratch
        resident = (
            expert_bytes
            + int(dense_layer_bytes * (1.0 if world == 1 else 0.62))
            + int(vocab_bytes * (1.5 if world == 1 else 1.15))
            + (384 << 20)
        )
        staging = 2 << 30  # at most one layer (~1.3 GiB) staged on CPU/GPU at a time
        if draft_dir is not None:
            d_bytes = sum(p.stat().st_size for p in Path(draft_dir).glob("*.safetensors"))
            # Q4 drafter weights on GPU (~0.45 GiB) + ~0.8 GiB CPU/GPU codebook & ring buffers
            resident += int(d_bytes * 0.65) + (512 << 20)
            staging = max(staging, d_bytes)

        weights_est = cap.Weights(resident=resident, staging=staging, mapped=mapped_bytes)
        native = yarn_window(text, int(text.get("max_position_embeddings") or 0))
        plan = cap.make_plan(
            native,
            requested,
            requested is not None if explicit is None else explicit,
            cap.available_bytes(torch_mod),
            weights_est,
            geom,
            room=cap.page_room(torch_mod),
        )
    except (OSError, ValueError, KeyError, TypeError, struct.error) as exc:
        error = f"{type(exc).__name__}: {exc}"

    status = [1 if error else 0, *(plan.settings + [plan.fitting, plan.largest] if plan else [0, -1, 0, 0, 0])]
    both = gather(status) if (world > 1 and gather is not None) else [status]
    if any(row[0] for row in both):
        raise ValueError(
            "CUDA startup memory geometry could not be established on every rank: "
            + (error or "another rank could not read its checkpoint; check both folders/configs")
        )
    win = cap.choose(plan, [row[1:] for row in both])
    receipt = {**plan.receipt(win), "largest_window": min(row[5] for row in both)}
    print(
        f"[tensorfold] CUDA rank {rank} EXLR8 v2 startup estimate {receipt['total_bytes_estimate'] / cap.GIB:.2f} GiB "
        f"within {plan.budget / cap.GIB:.2f} GiB; native {plan.native}, allocated prompt/reply window {win}, "
        f"cache slots {receipt['cache_slots']}",
        flush=True,
    )
    return receipt
