# Deployment Guide

## 1. Prerequisites

- **Hardware**: 1× NVIDIA DGX Spark (GB10, 128 GiB unified memory). Because all CUDA kernels are pure `.cu`/`.cpp` JIT-compiled by PyTorch, other Linux CUDA 13.0 Blackwell GPUs with sufficient VRAM/host RAM (e.g., 32 GiB GPU + ≥64 GiB host RAM for host-streamed PLE) can test the bare-metal or Docker path, though **only single-node DGX Spark (GB10, `sm_121`) has been validated**.
- **Software**:
  - Docker + NVIDIA Container Toolkit (for Docker deployment), OR a Python 3.12 environment with PyTorch `>= 2.13` (CUDA 13.0) + Triton `>= 3.7` (for direct bare-metal launch).
  - Linux `IPC_LOCK` capability and unlimited `memlock` (`--ulimit memlock=-1 --cap-add IPC_LOCK`) so the 38.15 GiB Layer-1 PLE table can be locked in host RAM without page-fault jitter.
- **Model Weights (Download Separately — Not Included in This Repo)**:
  1. **Target EXLR8 K4 Weights (`~59.6 GiB`)**: [`ZOFAR-LAB/Qwen4-35B-A3B-EXLR8-K4-V4`](https://huggingface.co/ZOFAR-LAB/Qwen4-35B-A3B-EXLR8-K4-V4)
  2. **Speculative Drafter (`~790 MB`, optional but strongly recommended)**: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (tested at revision `cb9d9b21`)

Example download with Hugging Face CLI:

```bash
huggingface-cli download ZOFAR-LAB/Qwen4-35B-A3B-EXLR8-K4-V4 --local-dir /models/Qwen4-35B-A3B-EXLR8-K4-V4
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21 --local-dir /models/Qwen4-35B-A3B-Dflash2
```

> This repository never downloads weights, modifies proxies, or touches unrelated containers.

## 2. Option A — Docker Quickstart (Recommended)

```bash
bash quickstart.sh init
```

Edit `config/local.json` (git-ignored) and set:
- `model_dir`: absolute path to `Qwen4-35B-A3B-EXLR8-K4-V4`
- `draft_dir`: absolute path to `Qwen4-35B-A3B-Dflash2` (or set `"enable_drafter": false` to run bare K=0)
- `api_key_file`: path to an existing API key file, or leave `""` to auto-generate a `0600` key under `<data_dir>/private/api-key`
- `port`, `context`, `parallel`, `vision`: adjust if desired

### Build the Image

- **Using an existing local PyTorch 2.13+ CUDA 13.0 image (offline, zero network)**:
  ```bash
  bash quickstart.sh build --base-image <your-local-pytorch-cu130-image>
  ```
- **Using a public NVIDIA NGC PyTorch image (installs Python deps from `requirements-runtime.txt`)**:
  ```bash
  bash quickstart.sh build --base-image nvcr.io/nvidia/pytorch:26.07-py3 --install-deps
  ```

### Prepare & Start

```bash
bash quickstart.sh prepare   # Validates 40 K4/index layers, PLE, vision, drafter, and prepares 0600 API key
bash quickstart.sh start     # Launches container and waits for /health (first start JIT-compiles CUDA kernels)
bash quickstart.sh status    # Shows container status
bash quickstart.sh logs      # Tails last 80 log lines
bash quickstart.sh stop      # Gracefully stops ONLY this recipe's labeled container
```

## 3. Option B — Direct Launch Without Docker

If you already have a Python 3.12 environment with PyTorch `>= 2.13+cu130`, Triton `>= 3.7`, and the packages in `requirements-runtime.txt`:

```bash
MODEL_DIR=/models/Qwen4-35B-A3B-EXLR8-K4-V4 \
DRAFT_DIR=/models/Qwen4-35B-A3B-Dflash2 \
API_KEY_FILE=/path/to/api-key \
bash scripts/serve_direct.sh
```

## 4. API Usage & Health Check

- **Health (unauthenticated)**: `curl -s http://127.0.0.1:8888/health` → `{"status": "ok"}`
- **OpenAI-compatible endpoint**: `http://127.0.0.1:8888/v1/chat/completions`
- **Model IDs**: `Qwen4-35B-A3B-EXLR8-K4` (aliases: `local`, `Qwen4-35B-A3B`)
- **Authentication**: `Authorization: Bearer $(cat ~/.local/share/qwen4-exlr8-tp1/private/api-key)`

## 5. Runtime Tuning & Safe Rollback Switches

- **Hot-reload speculative policy**: Edit `<data_dir>/defaults.json` (`draft_policy`, `draft_k1_floor`, etc.) — picked up per request via `TF_QWEN_DEFAULTS_FILE` without restarting.
- **Disable B16 HC prefill fusion** (instant bit-exact fallback): set `TF_QWEN4_PREFILL_HC_FUSE=0`.
- **Keep DFlash2 bulk prefill taps off** (recommended default): `TF_QWEN_DRAFT_BULK_TAPS=0` (enabling bulk taps reduced code `AL` in A/B tests).
- **Prefix cache capacity**: `TENSORFOLD_KEEP_PREFIXES=64` (default). Lower to `32` if sharing unified memory with other large processes.
- **64 KiB page Linux kernels (DGX Spark)**: The loader uses safe preadv chunked reads rather than direct CUDA `mmap` to avoid UVM page faults, and locks PLE in host RAM via `IPC_LOCK`.
