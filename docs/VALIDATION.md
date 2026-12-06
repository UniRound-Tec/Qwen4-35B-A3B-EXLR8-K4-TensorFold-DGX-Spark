# Validation Scope & Known Boundaries

This document distinguishes explicitly between what was **measured and verified** versus what was **not revalidated** during packaging.

## 1. Verified in Live Deployment (2026-12-05 ~ 2026-12-06)

- **Hardware & OS**: 1× NVIDIA DGX Spark (GB10, `sm_121`, 128 GiB unified memory), Ubuntu 24.04.5 / Linux `7.0.0-1019-nvidia-64k` (64 KiB pages), NVIDIA driver `580.178.04`, GPU clock cap `2200 MHz` (`nvidia-smi -lgc 0,2200`), Python `3.12.3`, PyTorch `2.13.0+cu130`, CUDA `13.0`, Triton `3.7.1`.
- **Lossless Speculative Equivalence** (`evidence/verify_final_boost.json`):
  - Greedy text (`T=0`, 192 tokens): `draft=True` vs. `draft=False` **192 / 192 exact token match**.
  - Seeded stochastic text (`T=1.0, seed=777`, 96 tokens): `draft=True` vs. `draft=False` **96 / 96 exact token match**.
  - Vision greedy (`T=0`) across all `prompt_tokens % 4 in {0, 1, 2, 3}`: `draft=True` vs. `draft=False` **100% exact match**.
- **API & Protocol Checks**:
  - `json_schema` structured decoding (HTTP 200, valid JSON).
  - Tool calling (`tool_calls`, HTTP 200).
  - `max_tokens=1` on both text and vision (HTTP 200).
  - Malformed request rejection (HTTP 400).
  - API key enforcement: missing/invalid key → HTTP 401; valid key → HTTP 200; `/health` unauthenticated → HTTP 200.
- **Multimodal & Multi-Turn Prefix Caching**:
  - BF16-regime exactness check (`<128` tokens): text→image, image→follow-up×2, same-resolution swapped image, and forked concurrency all **0.000000 bit-exact** in token IDs and first-token top-5 logprobs vs. cold `draft=False`.
  - Multi-turn `<think>` + `tool_calls` + vision + concurrent dual-stream verification: **`99.56% – 99.73%`** cache hit rate (`prefill 0.044–0.053 s`), zero cross-image poisoning.
- **Concurrency**: `C=12` concurrent streams (256 output tokens each) completed 12/12 at **`517.0 tok/s`** aggregate with 0 OOM and 0 container restarts.

## 2. Verified During Repository Packaging (2026-12-06)

Recorded in [`evidence/validation.json`](../evidence/validation.json) and [`evidence/package-sha256.json`](../evidence/package-sha256.json):
- **1:1 Live Source Parity**: All **478** files under `vendor/tensorfold/` verified byte-identical (SHA-256) against the live running DGX Spark deployment (`0` mismatches, `0` prebuilt `.so` binaries).
- **Syntax & CPU Unit Tests (`tests/test_recipe_cpu.py`)**: All Python sources parse cleanly via `ast.parse`; config, `defaults.json`, `runtime/serve.py`, `scripts/recipe.py`, and `cuda/markers.py` pure-Python tests pass with zero CUDA initialization.
- **Shell Syntax Check**: `bash -n` check on `quickstart.sh` and `scripts/serve_direct.sh` (when `bash` available) and LF line-ending check.
- **Privacy & Credential Hygiene**: Full repository scan confirms zero private LAN/VPS IPs, zero host usernames/home paths, zero API/HF tokens, zero passwords, and zero model weights.

## 3. Not Revalidated (Explicit Boundaries)

- **Fresh Public NGC Base Image Build**: `Dockerfile` provides a public `nvcr.io/nvidia/pytorch:26.07-py3` (`INSTALL_DEPS=1`) path, but this package was validated against our existing local PyTorch `2.13.0+cu130` container stack (`nex-fp8dense-tp3:20261115-dflash2ft`) rather than a fresh public base download.
- **Non-GB10 GPUs**: Consumer Blackwell GPUs (e.g., RTX 5090 32 GiB `sm_120`) or Hopper/Ada GPUs have not been benchmarked with this repository.
- **Full 1M Single-Stream Stress Test**: `--context 1048576` is configured and reports `~80.8 GiB` cache capacity (`~6.5M` FP8 KV tokens across 12 slots), while cold prefill benchmarks in this repo cover `1K – 32K`.
- **End-to-End Task Quality Benchmarks**: Quantization quality is characterized via full-vocab FP64 KL divergence, Top-1/Top-5 token agreement, and PPL delta (`evidence/eval_official_summary.json`, `evidence/eval_kl_k4.json`); downstream benchmark suites (e.g., SWE-bench, MMLU-Pro) were not re-run.
