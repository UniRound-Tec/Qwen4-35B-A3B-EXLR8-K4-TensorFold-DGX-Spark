#!/usr/bin/env python3
"""Manual decode + vision benchmark & greedy exactness harness for Qwen4-35B-A3B-EXLR8-K4.

Generates real requests only when invoked manually by the operator.
"""
from __future__ import annotations

import argparse
import base64
import json
import struct
import time
import urllib.request
import zlib
from pathlib import Path


def make_test_png_b64(w: int = 256, h: int = 256) -> str:
    """Deterministic 256x256 RGB PNG (four colored quadrants + grid lines) using stdlib only."""
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            if x % 32 == 0 or y % 32 == 0:
                r, g, b = 240, 240, 240
            elif x < w // 2 and y < h // 2:
                r, g, b = 220, 50, 50
            elif x >= w // 2 and y < h // 2:
                r, g, b = 50, 180, 70
            elif x < w // 2 and y >= h // 2:
                r, g, b = 50, 90, 220
            else:
                r, g, b = 230, 190, 40
            raw.extend((r, g, b))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


PNG_B64 = make_test_png_b64(256, 256)


def build_cases(nonce: str, model: str) -> list[tuple[str, dict]]:
    sys_msg = {"role": "system", "content": f"Session {nonce}. Answer accurately and concisely."}
    return [
        (
            "BARE_K0",
            {
                "model": model,
                "messages": [
                    sys_msg,
                    {
                        "role": "user",
                        "content": "Explain the memory hierarchy, warp scheduling, Tensor Core MMA pipelines, and shared-memory bank conflict avoidance on modern NVIDIA GPUs in clear technical prose.",
                    },
                ],
                "temperature": 0.0,
                "max_tokens": 192,
                "draft": False,
                "return_token_ids": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        ),
        (
            "EN_TECH",
            {
                "model": model,
                "messages": [
                    sys_msg,
                    {
                        "role": "user",
                        "content": "Explain the memory hierarchy, warp scheduling, Tensor Core MMA pipelines, and shared-memory bank conflict avoidance on modern NVIDIA GPUs in clear technical prose.",
                    },
                ],
                "temperature": 0.0,
                "max_tokens": 192,
                "draft": True,
                "return_token_ids": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        ),
        (
            "ZH_TECH",
            {
                "model": model,
                "messages": [
                    sys_msg,
                    {
                        "role": "user",
                        "content": "请详细分析现代大语言模型推理中的 KV Cache 量化、稀疏注意力选择（QSA）、Gated DeltaNet 线性状态更新以及投机解码验证轮的带宽瓶颈与优化策略。",
                    },
                ],
                "temperature": 0.0,
                "max_tokens": 192,
                "draft": True,
                "return_token_ids": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        ),
        (
            "CODE",
            {
                "model": model,
                "messages": [
                    sys_msg,
                    {
                        "role": "user",
                        "content": "Write a clean, well-typed Python implementation of an LRU cache with O(1) get/put using a doubly linked list and dictionary, including thread-safety via RLock and unit tests.",
                    },
                ],
                "temperature": 0.0,
                "max_tokens": 192,
                "draft": True,
                "return_token_ids": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        ),
        (
            "GSM8K",
            {
                "model": model,
                "messages": [
                    sys_msg,
                    {
                        "role": "user",
                        "content": "A bakery makes 240 croissants every morning. It sells 3/8 of them before 9 AM at $4 each, 2/3 of the remaining croissants between 9 AM and noon at $3.50 each, and the rest in the afternoon at $2 each. If ingredients cost $185 total, what is the bakery's net profit?",
                    },
                ],
                "temperature": 0.0,
                "max_tokens": 512,
                "draft": True,
                "return_token_ids": True,
                "chat_template_kwargs": {"enable_thinking": True},
            },
        ),
        (
            "VISION_PNG",
            {
                "model": model,
                "messages": [
                    sys_msg,
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG_B64}"}},
                            {
                                "type": "text",
                                "text": "Identify the colors of the four quadrants and the grid overlay in this image, then explain how a 2D image is tokenized into patches and rotary position embeddings in a vision-language transformer.",
                            },
                        ],
                    },
                ],
                "temperature": 0.0,
                "max_tokens": 192,
                "draft": True,
                "return_token_ids": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        ),
        (
            "VISION_PNG_SHORT",
            {
                "model": model,
                "messages": [
                    sys_msg,
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG_B64}"}},
                            {"type": "text", "text": "What colors are in the four quadrants of this image?"},
                        ],
                    },
                ],
                "temperature": 0.0,
                "max_tokens": 128,
                "draft": True,
                "return_token_ids": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        ),
    ]


def call_chat(opener: urllib.request.OpenerDirector, url: str, api_key: str, payload: dict) -> tuple[dict, float]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    t0 = time.perf_counter()
    with opener.open(req, timeout=180) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    return raw, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description="Manual decode + vision benchmark for Qwen4-35B-A3B-EXLR8-K4")
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    ap.add_argument("--model", default="local")
    ap.add_argument("--key-file", default="", help="Path to API key file (optional if auth disabled)")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    api_key = Path(args.key_file).expanduser().read_text(encoding="utf-8").strip() if args.key_file else ""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    nonce = f"{args.tag}-{int(time.time())}"

    call_chat(
        opener,
        args.url,
        api_key,
        {
            "model": args.model,
            "messages": [{"role": "user", "content": f"Warmup {nonce}"}],
            "temperature": 0.0,
            "max_tokens": 8,
            "draft": True,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )

    results = []
    for name, body in build_cases(nonce, args.model):
        raw, wall_s = call_chat(opener, args.url, api_key, body)
        tf = raw.get("tensorfold") or raw.get("stats") or {}
        usage = raw.get("usage") or {}
        comp = int(usage.get("completion_tokens", 0))
        prompt_toks = int(usage.get("prompt_tokens", 0))
        cached = int(tf.get("cached", (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)))
        prefill_s = float(tf.get("prefill_s", 0.0))
        decode_s = float(tf.get("decode_s", max(1e-6, wall_s - prefill_s)))
        srv_tps = float(tf.get("decode_tps", (comp - 1) / decode_s if comp > 1 else 0.0))
        e2e_dec_tps = (comp - 1) / max(1e-6, wall_s - prefill_s) if comp > 1 else 0.0
        rounds = int(tf.get("rounds", max(1, comp - 1)))
        accepted = int(tf.get("accepted", 0))
        drafted = int(tf.get("drafted", 0))
        al = (comp - 1) / rounds if rounds > 0 else 1.0
        ms_round = decode_s * 1000.0 / rounds if rounds > 0 else 0.0
        rec = {
            "name": name,
            "prompt_tokens": prompt_toks,
            "cached": cached,
            "completion_tokens": comp,
            "wall_s": round(wall_s, 4),
            "prefill_s": round(prefill_s, 4),
            "decode_s": round(decode_s, 4),
            "server_decode_tps": round(srv_tps, 2),
            "client_decode_tps": round(e2e_dec_tps, 2),
            "rounds": rounds,
            "drafted": drafted,
            "accepted": accepted,
            "tok_per_round": round(al, 3),
            "ms_per_round": round(ms_round, 2),
            "token_sha": tf.get("token_sha", ""),
            "token_ids": tf.get("token_ids", []),
        }
        results.append(rec)
        print(
            f"{name:17s} | srv={srv_tps:6.2f} tok/s | cli={e2e_dec_tps:6.2f} tok/s | "
            f"AL={al:5.3f} tok/rnd | {ms_round:5.2f} ms/rnd | "
            f"acc={accepted}/{drafted} r={rounds} tok={comp} c={cached}",
            flush=True,
        )

    b0 = next(r for r in results if r["name"] == "BARE_K0")
    en = next(r for r in results if r["name"] == "EN_TECH")
    match_len = sum(1 for a, b in zip(b0["token_ids"], en["token_ids"]) if a == b)
    print(f"Greedy exact match (BARE_K0 vs EN_TECH): {match_len}/{len(b0['token_ids'])} (sha_eq={b0['token_sha'] == en['token_sha']})")

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"tag": args.tag, "results": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
