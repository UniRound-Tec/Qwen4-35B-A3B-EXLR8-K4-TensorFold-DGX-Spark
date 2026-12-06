"""Opt-in TP3 HC peer exchange over the existing rank-major RoCE all-gather.

This is a copy-only transport adapter, not an all-to-all or full model SP kernel.
Callers must agree on item sizes/order and use disjoint input/output byte ranges.
The HC row-return call explicitly declares that its input is identical for peers.
"""
from __future__ import annotations

import torch

PACK = 16


def _bytes(t):
    return t.view(torch.uint8).reshape(-1)


def _span(t):
    p = t.data_ptr()
    return p, p + t.numel() * t.element_size()


class PeerExchange:
    def __init__(self, owner):
        self.owner = owner
        self.rank, self.world = owner.rank, owner.world
        if self.world != 3:
            raise ValueError("TF_ROCE_PREFILL_EXCHANGE=1 currently requires TP3")
        self.peers = tuple(p for p in range(self.world) if p != self.rank)
        self.send = self.recv = None
        self.capacity = 0
        self.captured_buffers = []
        self.startup_sequence = 0
        self.calls = self.gathers = self.payload_bytes = 0

    def _buffers(self, size, device):
        if self.capacity < size or self.send is None or self.send.device != device:
            if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("warm RoCE prefill exchange buffers before CUDA graph capture")
            # Separate scratch protects HC normed views sharing a parent allocation.
            self.send = torch.empty(size, dtype=torch.uint8, device=device)
            self.recv = torch.empty(size * self.world, dtype=torch.uint8, device=device)
            self.capacity = size
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            # A later eager prefill may grow scratch. Captured graphs still use
            # these old addresses, so retain only allocations actually captured.
            if not any(pair[0] is self.send for pair in self.captured_buffers):
                self.captured_buffers.append((self.send, self.recv))
        return self.send[:size], self.recv[:size * self.world]

    def run(self, sends, recvs, *, replicated=False):
        if set(sends) != set(self.peers) or set(recvs) != set(self.peers):
            raise ValueError("RoCE prefill exchange requires every TP3 peer")
        count = len(sends[self.peers[0]])
        if any(len(sends[p]) != count or len(recvs[p]) != count for p in self.peers):
            raise ValueError("RoCE peer exchange item count mismatch")
        inputs, outputs = [], []
        for i in range(count):
            first = sends[self.peers[0]][i]
            for p in self.peers:
                s, r = sends[p][i], recvs[p][i]
                if (not s.is_contiguous() or not r.is_contiguous() or
                        s.dtype != first.dtype or r.dtype != first.dtype or
                        s.numel() != first.numel() or r.numel() != first.numel() or
                        s.device != first.device or r.device != first.device):
                    raise ValueError("RoCE peer exchange requires equal contiguous peer items")
                if replicated and _span(s) != _span(first):
                    raise ValueError("replicated HC exchange requires identical source views")
                inputs.append(s)
                outputs.append(r)
        # HC has disjoint row ranges, including normed input/output views of one
        # allocation. Arbitrary alias across chunks/items is deliberately rejected.
        for s in inputs:
            a, b = _span(s)
            for r in outputs:
                c, d = _span(r)
                if s.device == r.device and max(a, c) < min(b, d):
                    raise ValueError("RoCE exchange source and destination byte ranges overlap")
        if not count:
            return
        device = sends[self.peers[0]][0].device
        capture = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        if not self.owner.settled and not capture:
            # CPU rendezvous during JIT-skewed startup; never data via NCCL/TCP.
            if device.type == "cuda":
                torch.cuda.synchronize()
            self.owner.nccl.ready(f"roce_prefill_exchange/{self.startup_sequence}")
            self.startup_sequence += 1
        blocks = 1 if replicated else len(self.peers)
        direct = not replicated and getattr(self.owner.roce, "direct_peer_enabled", False)
        chunk_limit = self.owner.roce.max_bytes // (blocks * PACK) * PACK
        if chunk_limit < PACK:
            raise ValueError("RoCE payload capacity is too small for peer exchange")
        self.calls += 1
        for i in range(count):
            nbytes = sends[self.peers[0]][i].numel() * sends[self.peers[0]][i].element_size()
            src = {p: _bytes(sends[p][i]) for p in self.peers}
            dst = {p: _bytes(recvs[p][i]) for p in self.peers}
            for off in range(0, nbytes, chunk_limit):
                size = min(chunk_limit, nbytes - off)
                stride = (size + PACK - 1) // PACK * PACK
                payload = blocks * stride
                if not self.owner.roce.fits_bytes(payload):
                    raise RuntimeError("RoCE exchange chunk exceeds capacity; TCP fallback is forbidden")
                send, recv = self._buffers(payload, device)
                for slot in range(blocks):
                    p = self.peers[0] if replicated else self.peers[slot]
                    send[slot * stride:slot * stride + size].copy_(src[p][off:off + size])
                    if stride != size:
                        send[slot * stride + size:(slot + 1) * stride].zero_()
                # Both are out of place and 16-byte aligned. Raw bytes preserve
                # BF16/FP32 exactly; no new scaling, summation, or quantization.
                if direct:
                    self.owner.roce.peer_gather(send, recv)
                else:
                    self.owner.roce.all_gather(send, recv)
                self.gathers += 1
                self.payload_bytes += payload
                for p in self.peers:
                    slot = 0 if replicated else self.rank - int(self.rank > p)
                    start = p * stride if direct else p * payload + slot * stride
                    dst[p][off:off + size].copy_(recv[start:start + size])
