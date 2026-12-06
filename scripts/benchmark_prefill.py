#!/usr/bin/env python3
"""Manual cold-prefill benchmark (1K / 4K / 8K / 32K, cached=0, max_tokens=1, draft=False & True)."""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path


def post_chat(opener: urllib.request.OpenerDirector, url: str, api_key: str, body: dict, timeout: float = 300.0) -> tuple[dict, float]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
    )
    t0 = time.perf_counter()
    with opener.open(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    return raw, time.perf_counter() - t0


def build_prompt_text(nonce: str, target_tokens: int) -> str:
    unit = (
        "Distributed storage node {i} processes asynchronous consensus heartbeats, "
        "verifies Reed-Solomon erasure stripes, updates MVCC snapshot watermarks, "
        "and compacts LSM-tree sorted string tables across NVMe namespaces. "
    )
    n_units = max(1, (target_tokens - 60) // 57)
    return "".join(unit.format(i=f"{nonce}-{i}") for i in range(n_units)) + "\nReply with OK."


def main() -> None:
    ap = argparse.ArgumentParser(description="Manual cold-prefill benchmark for Qwen4-35B-A3B-EXLR8-K4")
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    ap.add_argument("--model", default="local")
    ap.add_argument("--key-file", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    api_key = Path(args.key_file).expanduser().read_text(encoding="utf-8").strip() if args.key_file else ""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    ts = int(time.time())

    for dflag in (False, True):
        post_chat(
            opener,
            args.url,
            api_key,
            {
                "model": args.model,
                "messages": [
                    {"role": "system", "content": f"PrefillWarm {ts}-{dflag}"},
                    {"role": "user", "content": build_prompt_text(f"w{ts}{int(dflag)}", 512)},
                ],
                "temperature": 0.0,
                "max_tokens": 1,
                "draft": dflag,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )

    results = []
    for target in (1024, 4096, 8192, 32768):
        for draft in (False, True):
            nonce = f"{ts}-{target}-{int(draft)}"
            raw, wall_s = post_chat(
                opener,
                args.url,
                api_key,
                {
                    "model": args.model,
                    "messages": [
                        {"role": "system", "content": f"ColdPrefill {nonce}. Do not reuse cache."},
                        {"role": "user", "content": build_prompt_text(nonce, target)},
                    ],
                    "temperature": 0.0,
                    "max_tokens": 1,
                    "draft": draft,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            tf = raw.get("tensorfold") or raw.get("stats") or {}
            usage = raw.get("usage") or {}
            ptoks = int(usage.get("prompt_tokens", 0))
            cached = int(tf.get("cached", (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)))
            prefill_s = float(tf.get("prefill_s", wall_s))
            srv_tps = ptoks / max(1e-6, prefill_s)
            cli_tps = ptoks / max(1e-6, wall_s)
            rec = {
                "target_tokens": target,
                "draft": draft,
                "prompt_tokens": ptoks,
                "cached": cached,
                "prefill_s": round(prefill_s, 4),
                "wall_s": round(wall_s, 4),
                "server_prefill_tps": round(srv_tps, 1),
                "client_ttft_tps": round(cli_tps, 1),
            }
            results.append(rec)
            print(
                f"len={target:5d} (actual={ptoks:5d}, c={cached}) draft={str(draft):5s} | "
                f"prefill={prefill_s:6.3f}s ({srv_tps:7.1f} tok/s) | wall={wall_s:6.3f}s ({cli_tps:7.1f} tok/s)",
                flush=True,
            )

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
