# Benchmarks & Quantization Quality Evidence

All performance figures below were measured on **1× NVIDIA DGX Spark (GB10, 128 GiB unified memory)** with an explicit GPU clock cap of **`2200 MHz`** (`nvidia-smi -lgc 0,2200`), single-node `--tp 1`, `--kv-dtype fp8`, `--vision`, and `RadixArk/Qwen4-35B-A3B-Dflash2` (`fcost7:0.065`, `draft_k1_floor=0.08`). Raw JSON records are preserved under [`evidence/`](../evidence/).

## 1. Quantization Fidelity (`ZOFAR-LAB/Qwen4-35B-A3B-EXLR8-K4-V4`)

Full-vocabulary **FP64 `KL(BF16 ‖ Quant)`** (`V = 248,320`) vs. native BF16 `Qwen/Qwen4-35B-A3B`, verified across all 122,880 K4 expert units (`xxhash64 verify=True`, 0 failures). Source records: [`evidence/eval_official_summary.json`](../evidence/eval_official_summary.json), [`evidence/eval_kl_k4.json`](../evidence/eval_kl_k4.json).

| Split / Metric | Upstream Official `mul1 k4` (`kindlingai`) | This Release `pmcgx k4` (`ZOFAR-LAB`) | Delta (`Ours − Official`) |
|---|---:|---:|---:|
| **`heldout-asst`**\* Top-1 Agreement ↑ | `96.17%` | **`96.29%`** | **`+0.12 pp`** ↑ |
| **`heldout-asst`**\* Mean KL ↓ | `0.0173` | `0.0204` | `+0.0031`\* |
| **`heldout-asst`**\* Median KL ↓ / Top-5 ↑ | — | **`0.00125`** / **`99.81%`** | — |
| **`WikiText-2`** (`16×2048`) Mean KL ↓ | `0.0430` | `0.0465` | `+0.0035` |
| **`WikiText-2`** Median KL ↓ | `0.01404` | `0.01544` | `+0.00140` |
| **`WikiText-2`** Top-1 Agreement ↑ | `92.15%` | `91.55%` | `-0.60 pp` |
| **`WikiText-2`** PPL Δ vs. BF16 ↓ | `+0.10%` | `+0.35%` | `+0.25 pp` |
| **`public40`** (`40×2048`) Mean KL ↓ / Top-1 ↑ | — | `0.0297` / `92.64%` | — |

*\*Each release evaluates `heldout-asst` on its own disjoint held-out conversation split under the same full-vocab FP64 protocol. Our calibration corpus allocates 37.4% (`360/962` rows) to long Agent / Tool-Calling traces (`Open-SWE-Traces`, `GATC`, `Nemotron`), yielding the lowest public domain KL on Reasoning (`0.0161`) and Code (`0.0165`) (FP32 `public40` overall `0.0274`).*

## 2. Single-Stream Decode Throughput (`2200 MHz` Cap, `cached=0`, 2026-12-05)

Source records: [`evidence/bench_before_boost.json`](../evidence/bench_before_boost.json), [`evidence/bench_final_boost.json`](../evidence/bench_final_boost.json), [`evidence/bench_decode_after_prefill_nobulk.json`](../evidence/bench_decode_after_prefill_nobulk.json), [`evidence/verify_final_boost.json`](../evidence/verify_final_boost.json).

### Greedy (`T=0.0`)

| Workload | Before Boost (`tok/s`) | After Boost (`tok/s`) | Final Guardrail (Post-Prefill Opt) | Acceptance Length `AL` | Round Latency |
|---|---:|---:|---:|---:|---:|
| `BARE_K0` (`draft=False`) | `51.34` | **`61.93–62.22`** | **`62.25`** | `1.000` | `16.07 ms` |
| `EN_TECH` (single nonce) | `75.71` | `90.00–95.16` | **`96.30`** | `2.17–2.33` | `23.6–25.0 ms` |
| `EN_TECH` (4-topic mean: GPU/Raft/VM/SSA) | — | **`104.03`** (`97.05–113.35`) | — | `2.42–2.94` | `24.3–25.9 ms` |
| `ZH_TECH` (Chinese technical prose) | `99.00` | **`109.65–141.46`** | **`132.90`** | `2.69–3.67` | `24.5–26.9 ms` |
| `CODE` (Python LRU + tests) | `120.60` | **`181.71–183.06`** | **`181.50`** | `4.90–5.03` | `26.8–27.7 ms` |
| `GSM8K` (Math reasoning w/ `<think>`) | `165.85` | **`233.06–253.38`** | **`244.00`** | `6.87–7.16` | `28.3–29.5 ms` |
| `VISION_PNG` (256×256 PNG long analysis) | `83.37` | `144.58–158.56` | `117–128`* | `3.75–4.37` | `25.9–27.6 ms` |
| `VISION_PNG_SHORT` (256×256 PNG short QA) | `95.99` | **`167.12–215.46`** | **`207.70`** | `4.56–5.75` | `26.7–27.3 ms` |

*\*Long vision output length varies with per-run nonce phrasing; `VISION_PNG_SHORT` is byte-identical across runs.*

### Sampled (`T=1.0, top_p=0.95, top_k=20`, 2026-12-05)

| Workload | Decode Throughput (`tok/s`) | `AL` (`tok/round`) |
|---|---:|---:|
| `SAMPLED_EN` (2 seeds) | `85.04 – 99.45` | `1.99 – 2.36` |
| `SAMPLED_ZH` | **`125.88`** | `3.18` |
| `SAMPLED_CODE` | **`123.90`** | `3.13` |
| `SAMPLED_GSM` | **`198.40`** | `5.39` |
| `SAMPLED_VISION` | **`138.44`** | `3.46` |

## 3. Cold Prefill Throughput (`cached=0`, `max_tokens=1`, 2026-12-05)

Source records: [`evidence/bench_prefill_before.json`](../evidence/bench_prefill_before.json) → [`evidence/bench_prefill_after.json`](../evidence/bench_prefill_after.json) (after B16 HC prefill fusion, bulk taps off).

| Target Length | Actual Tokens | Before (`draft=True` / `False`) | After (`draft=True` / `False`) | Speedup |
|---|---:|---:|---:|---:|
| **1K** | `1,011` | `3,335` / — | **`3,360`** / — | `+1%` |
| **4K** | `4,251` | `3,831` / `4,272` | **`4,047` / `4,632 tok/s`** | `+6% / +8%` |
| **8K** | `8,613` | `3,947` / `4,187` | **`4,184` / `4,598 tok/s`** | `+6% / +10%` |
| **32K** | `35,478` | `3,853` / `3,759` | **`4,086` / `4,405 tok/s`** | `+6% / +17%` |

## 4. Concurrency & Prefix Cache Hit Rates (2026-12-05 ~ 12-06)

- **Multi-stream concurrency (`1M` context, `12` slots, `256` output tokens/stream)**:
  - `C=4`: **`249.6 tok/s`** aggregate (`126.58 tok/s` earlier on `C=4` 160-tok mixed prompts)
  - `C=12`: **`517.0 tok/s`** aggregate (12/12 HTTP 200, 0 OOM)
- **Prefix cache verification (2026-12-06, `TENSORFOLD_KEEP_PREFIXES=64`)**:
  - Multi-turn `<think>` + `tool_calls` + tool responses: **`99.56% / 99.71% / 99.68%`** hit rate across turns T2–T4 (`prefill = 0.048–0.053 s` vs. `1.21 s` cold)
  - New session after background title request: **`99.61%`** shared system root hit (`5921 / 5944`, `prefill = 0.052 s`); returning to original session: **`99.73%`** (`7020 / 7039`, `prefill = 0.046 s`)
  - Multimodal text → Image A → follow-up text: **`99.73%`** hit (`6316 / 6333`, `prefill = 0.046 s`, ViT skipped); same-resolution Image B swap accurately reuses only pre-image text (`98.51%`, zero cross-image cache poisoning)
  - Concurrent dual streams: both streams hit `99.70%` shared root on turn 1 and `99.70%` on their own committed decode states on turn 2 (`prefill = 0.044–0.046 s`)
