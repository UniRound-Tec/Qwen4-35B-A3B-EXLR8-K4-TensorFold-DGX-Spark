# Qwen4-35B-A3B EXLR8-K4-V4 · TensorFold · Single DGX Spark

**Single NVIDIA DGX Spark (GB10, TP=1, 2200 MHz cap). Up to 253 tok/s math / 183 tok/s code / 104 tok/s English prose / 215 tok/s vision decode with lossless DFlash2 speculation, 4,184 tok/s cold prefill, 1M context (12 slots, ~80.8 GiB FP8 KV pool), and ~99.7% multi-turn multimodal prefix cache hit rate.**

A pure-source, reproducible deployment recipe for [`ZOFAR-LAB/Qwen4-35B-A3B-EXLR8-K4-V4`](https://huggingface.co/ZOFAR-LAB/Qwen4-35B-A3B-EXLR8-K4-V4) paired with [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) on a single **NVIDIA DGX Spark (GB10, 128 GiB unified memory)**. Built on [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) (`v0.6.5`, Apache-2.0) and the [`kindlingai/exlr8`](https://github.com/kindlingai/exlr8) (`exlr8-v4` / `pmcgx`) specification — **zero prebuilt binary `.so` blobs, zero target Q4 requantization, and zero model weights or secrets included.**

![Qwen4-35B-A3B EXLR8-K4-V4 on One DGX Spark — Decode, Prefill & Agent-Trace Calibration](assets/promo-banner.jpg)

[Performance](#performance) · [What's Included](#whats-included) · [Quick Start](#quick-start) · [Architecture](docs/ARCHITECTURE.md) · [Benchmarks](docs/BENCHMARKS.md) · [Validation](docs/VALIDATION.md) · [Attribution & Licenses](#attribution-and-licenses)

---

## Performance

**Measured hardware:** 1× NVIDIA DGX Spark (GB10, `sm_121`, 128 GiB unified memory, 64 KiB page kernel `7.0.0-1019-nvidia-64k`) with an explicit **`2200 MHz` GPU clock cap** (`nvidia-smi -lgc 0,2200`), `--tp 1`, `--kv-dtype fp8`, `--vision`, and `RadixArk/Qwen4-35B-A3B-Dflash2` (`fcost7:0.065`).

### Single-Stream Decode (`cached=0`, `T=0.0`, 2026-12-05)

| Workload | Bare `K=0` (`draft=False`) | With DFlash2 (`draft=True`) | Acceptance Length `AL` | Round Latency |
|---|---:|---:|---:|---:|
| **Bare Decode (`BARE_K0`)** | **`61.9 – 62.3 tok/s`** | — | `1.00 tok/round` | `16.1 ms` |
| **English Technical Prose** *(4-topic mean)* | — | **`104.0 tok/s`** *(97.1–113.4)* | `2.42 – 2.94` | `24.3 – 25.9 ms` |
| **Chinese Technical Prose** | — | **`109.7 – 141.5 tok/s`** | `2.69 – 3.67` | `24.5 – 26.9 ms` |
| **Python Code + Unit Tests** | — | **`181.5 – 183.1 tok/s`** | `4.90 – 5.03` | `26.8 – 27.7 ms` |
| **GSM8K Math Reasoning (`<think>`)** | — | **`233.1 – 253.4 tok/s`** | `6.87 – 7.16` | `28.3 – 29.5 ms` |
| **Vision PNG (256×256, short / long)** | — | **`215.5` / `144.6–158.6 tok/s`** | `3.75 – 5.75` | `25.9 – 27.6 ms` |

- **Random sampling (`T=1.0, top_p=0.95, top_k=20`)**: `85.0–99.5` EN prose · **`125.9`** ZH prose · **`123.9`** Code · **`198.4`** GSM8K · **`138.4 tok/s`** Vision.
- **Lossless speculative verification**: `192/192` exact greedy text match, `96/96` exact seeded (`seed=777, T=1.0`) match, and 100% exact vision match across all `prompt_tokens % 4 in {0,1,2,3}`.

### Cold Prefill, Concurrency & Prefix Cache (2026-12-05 ~ 12-06)

| Metric | Result | Notes |
|---|---|---|
| **Cold Prefill (`draft=True` / `False`)** | **4K:** `4,047 / 4,632` · **8K:** `4,184 / 4,598` · **32K:** `4,086 / 4,405 tok/s` | `cached=0`, B16 HC prefill fusion (`TF_QWEN4_PREFILL_HC_FUSE=1`) |
| **Concurrency (`C=4` / `C=12`)** | **`249.6`** / **`517.0 tok/s`** aggregate | 1M context, 12 parallel slots, `~80.8 GiB` cache pool (`~6.5M` FP8 KV tokens) |
| **Multi-Turn & Vision Prefix Cache** | **`99.56% – 99.73%`** hit rate (`prefill ≈ 0.044–0.053 s`) | Includes `<think>`, `tool_calls`, images (ViT skipped on hit), concurrent streams, and zero cross-image collision |

Full tables, raw JSON evidence, and quantization KL evaluations are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and [`evidence/`](evidence/).

### Quantization Fidelity (`pmcgx k4` vs. Upstream Official `mul1 k4`)

![Qwen4-35B-A3B EXLR8-K4-V4 Agent-Trace Calibration & KL Comparison](assets/kl_comparison_k4.png)

---

## What's Included

- **Pure-source TensorFold snapshot (`vendor/tensorfold/`, 478 files, 0 `.so` binaries)** verified 1:1 by SHA-256 against the live deployment ([`vendor/MODIFICATIONS.md`](vendor/MODIFICATIONS.md)):
  - Native `exlr8-v4` `pmcgx` 20-bit pair trellis K4 CUDA kernels (`exl3_qwen.cu`) + GDN `(nk=16, nv=32)` templates (`gdn.cu`/`gdn.cpp`) + host-resident `mlock` Layer-1 PLE (`g6ple-v1`).
  - Online load-time 8-bit linear projections (`Mx8Linear` dense + group-64 `Fp8BlockLinear` `lm_head` & drafter) — reads native BF16 shards read-only without secondary Q4 target quantization.
  - Aligned Qwen4 DFlash2 feature taps (`b.mixed` post-`attn_hc`) + `ActiveVocabHead` (`K=147,456`) + two-stage Triton Top-16 + adaptive `fcost7:0.065` depth policy.
  - CUDA Graph coverage for both `Bare K=0` and multimodal (`rope_delta != 0`) requests + single-launch `_fp8_hcdown_fused` + B16 HC prefill fusion.
  - Content-hashed multimodal prefix cache + incremental ViT encoding + decode-end/mid-decode caching + multi-granularity markers + true LRU with shared-root protection + 64-entry CPU image decode/patchify LRU.
- **Single-Spark Docker & Bare-Metal Tooling**: `Dockerfile`, `quickstart.sh`, `scripts/recipe.py`, `scripts/serve_direct.sh`, hot-reloadable `config/defaults.json`, manual decode/prefill benchmark harnesses, and CPU-only unit tests.

---

## Quick Start

### 1. Download Weights Separately

Model weights are **not included** in this repository:

```bash
huggingface-cli download ZOFAR-LAB/Qwen4-35B-A3B-EXLR8-K4-V4 --local-dir /models/Qwen4-35B-A3B-EXLR8-K4-V4
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21 --local-dir /models/Qwen4-35B-A3B-Dflash2
```

### 2. Docker Deployment (Single DGX Spark)

```bash
git clone https://github.com/UniRound-Tec/Qwen4-35B-A3B-EXLR8-K4-TensorFold-DGX-Spark.git
cd Qwen4-35B-A3B-EXLR8-K4-TensorFold-DGX-Spark

bash quickstart.sh init
# Edit config/local.json to point `model_dir` and `draft_dir` to your local weight folders.
# Set `api_key_file` to reuse an existing key, or leave empty to generate a 0600 key automatically.

# Offline build on top of an existing local PyTorch >= 2.13 (CUDA 13.0) image:
bash quickstart.sh build --base-image <your-local-pytorch-cu130-image>

# Or build on top of a public NVIDIA NGC PyTorch base (requires network for pip deps):
# bash quickstart.sh build --base-image nvcr.io/nvidia/pytorch:26.07-py3 --install-deps

bash quickstart.sh prepare
bash quickstart.sh start
bash quickstart.sh status
```

First launch JIT-compiles the CUDA extensions into `<data_dir>/torch_ext` (cached for subsequent starts). `bash quickstart.sh stop` stops only containers labeled as owned by this recipe.

### 3. Direct Bare-Metal Launch (No Docker)

```bash
MODEL_DIR=/models/Qwen4-35B-A3B-EXLR8-K4-V4 \
DRAFT_DIR=/models/Qwen4-35B-A3B-Dflash2 \
API_KEY_FILE=/path/to/api-key \
bash scripts/serve_direct.sh
```

### 4. Manual Benchmarking & CPU Validation

```bash
# Offline CPU-only syntax, contract & hygiene checks (zero GPU usage):
python3 -m unittest discover -s tests -v

# Manual live endpoint benchmarks (only run when desired):
python3 scripts/benchmark_decode.py --url http://127.0.0.1:8888 --key-file ~/.local/share/qwen4-exlr8-tp1/private/api-key --out decode.json
python3 scripts/benchmark_prefill.py --url http://127.0.0.1:8888 --key-file ~/.local/share/qwen4-exlr8-tp1/private/api-key --out prefill.json
```

See [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) for full configuration, `IPC_LOCK`/64 KiB page notes, and rollback switches.

---

## Attribution and Licenses

**EXLR8 and TensorFold are NOT our inventions.** Full credit belongs to the upstream projects:

- **Serving Engine Base**: [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) (`v0.6.5`, **Apache-2.0**)
- **EXLR8 Format, Spec (`exlr8-v4`), Reference Decoder & Writer**: [`kindlingai/exlr8`](https://github.com/kindlingai/exlr8) (`4376bd61`) and [`kindlingai/gr8`](https://github.com/kindlingai/gr8) (**MIT**)
- **DFlash2 Reference & Weights**: [`z-lab/dflash`](https://github.com/z-lab/dflash) (**MIT**) and [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **Base & Quantized Models**: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (**Apache-2.0**) and [`ZOFAR-LAB/Qwen4-35B-A3B-EXLR8-K4-V4`](https://huggingface.co/ZOFAR-LAB/Qwen4-35B-A3B-EXLR8-K4-V4) (**Apache-2.0**)

This repository is distributed under the **Apache License 2.0** ([`LICENSE`](LICENSE)), retaining all original upstream notices in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and pinned revisions in [`sources.lock.json`](sources.lock.json). See [`docs/VALIDATION.md`](docs/VALIDATION.md) for exact verification boundaries.
