# Local Modifications to Upstream TensorFold

Base upstream source: [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) (`v0.6.5`, Apache-2.0).

All modifications live directly inside `vendor/tensorfold/` as pure Python and JIT-compiled CUDA C++ sources (zero prebuilt `.so` binaries). Every file in `vendor/tensorfold/` is verified 1:1 by SHA-256 against the live single-DGX-Spark deployment in [`evidence/live-source-manifest.json`](../evidence/live-source-manifest.json).

## Summary of Modifications

### 1. Native `qwen4_moe` EXLR8 v4 (`pmcgx`) & GDN Support
- **`families/qwen4_exp/cuda/exl3_qwen.cu` & `exl3_qwen_moe.py`**: Added `STEPS=8` (`D=2048, NI=512`) CUDA decoding kernels for 20-bit `pmcgx` FP8-E4M3 pair trellis K4 weights (`exlr8-v4` format) and tuned GB10 SM121 `Split-K` (`_sk_gu=2`).
- **`families/qwen4_exp/cuda/gdn.cpp` / `gdn.cu`**: Added Gated DeltaNet `(nk=16, nv=32)` template instantiations (fixing hardcoded `nk = nv / 3` assumption).
- **`families/qwen4_exp/cuda/exlr8_v2.py` & `host_table.py`**: Added `exlr8-v4` manifest/slice loader, `G6PleBF16Table` (`ple/exlr8-ple-L001.bin` 4 KiB aligned host-resident `mlock` PLE table with contiguous fast-path indexing for decode batches), native BF16 vision loading (`dense/vision-bf16.safetensors`), and online load-time 8-bit linear conversion (`Mx8Linear` for GDN/QSA/PLE dense projections and `Fp8BlockLinear` group-64 for `lm_head`, with zero disk modification and zero target Q4 requantization).

### 2. DFlash2 Feature-Tap Alignment & 8-Bit Speculative Decoding
- **`families/qwen4_exp/cuda/dflash2_qwen.py` & `forward.py`**:
  - Fixed Qwen4 DFlash2 target-layer tap semantics: Qwen4 DFlash2 aligns to post-`attn_hc` single-stream outputs (`b.mixed` at layer entrance `offset=1 -> [20, 24, 28, 32, 36]`) rather than 4-stream averages (`stream_mean`).
  - Replaced Q4 drafter quantization with group-64 `Fp8BlockLinear` across draft layers and `ActiveVocabHead` (`K=147,456` active vocabulary), paired with two-stage Triton Top-16 selection (`_topk16_stage1_kernel` + `_topk16_mapped_stage2_kernel`). All candidate tokens remain strictly verified against the full `248,320`-token target model (bit-exact greedy and fixed-seed stochastic equivalence verified).
  - Hot-reloadable speculative policy via `TF_QWEN_DEFAULTS_FILE` (`fcost7:0.065`, `draft_k1_floor=0.08`).

### 3. CUDA Graph Coverage & GB10 SM121 Kernel Fusion
- **`families/qwen4_exp/cuda/image_rows.py`, `graphs.py`, `multi.py`**:
  - Released `image_positions` once image tokens no longer overlap the active tail KV block and passed device-side `st.rope_delta_dev` (`MODE=1`) so multimodal requests with `rope_delta != 0` hit pre-captured CUDA Graphs.
  - Pre-allocated `solo.st` to `STEP=8192` on startup so initial requests do not invalidate warm CUDA Graphs; enabled solo graph capture for `draft=False` (`Bare K=0`).
- **`families/qwen4_exp/cuda/bf16.py`**: Added single-launch fused `_fp8_hcdown_fused` (`hc_down_act_fp8`), eliminating 81 `hc_reduce_act` launches per decode step (bit-exact match).
- **`cuda/nvfp4/linear.py`**: Tuned non-cluster `Split-K` and static partial buffers for 48-SM GB10 (`sm_121`).

### 4. B16 Hyper-Connection Prefill Fusion
- **`families/qwen4_exp/cuda/bf16.py` & `forward.py`**: Added fused `hc_fused.write_norm` (startup byte-exact self-test) + `hc_upmix_b16` single-kernel prefill path (`+6%` to `+17%` cold prefill throughput across 4K–32K; toggleable via `TF_QWEN4_PREFILL_HC_FUSE=0`). Kept optional bulk DFlash2 taps gated off by default (`TF_QWEN_DRAFT_BULK_TAPS=0`) to preserve full speculative acceptance length.

### 5. Multimodal Prefix Cache Fix
- **`families/qwen4_exp/cuda/image_rows.py`, `prefixes.py`, `multi.py`, `multi_fill.py`, `multi_plan.py`, `state.py`, `attn_multi.py`, `vision/qwen_cuda.py`**:
  - Keyed prefix snapshots by both token IDs and lightweight `media_sig` (`(span, content_hash, grid_thw)`) with exact cumulative `delta_at` / `rope_delta` preservation and span-boundary protection.
  - Added incremental ViT encoding (`encode(..., start=begin)`), completely skipping ViT execution when all media tokens fall inside the cached prefix while guaranteeing zero cross-image cache poisoning for same-resolution swapped images.
  - Fixed concurrent `Step.vision` check (`st.rope_delta != 0`) in `attn_multi.py` and safe tensor cloning in `state.py::copy_from`.

### 6. High-Hit-Rate Prefix Caching (~99.7%)
- **`families/qwen4_exp/cuda/multi.py` & `multi_solo.py`**: Flush deferred concurrent GDN state (`_flush(s)`) and commit finished decode replies (`prompt + committed`) into the prefix cache (plus mid-decode checkpoints at `</think>`, `<tool_call>`, and every 4,096 generated tokens). Migrated kept snapshot references inside `_move_to_solo` to immediately release duplicate solo KV slots.
- **`cuda/markers.py`**: Retained shared root (`starts[1]`), adaptive message boundaries (1K spacing under 32K, 4K beyond 32K), last two message starts, and 4096/8192 prefill-aligned grid checkpoints inside large messages.
- **`families/qwen4_exp/cuda/prefixes.py` & `multi_fill.py`**: Upgraded eviction from FIFO to hit-tracked true LRU with shared-root protection, per-slot stratified thinning (`MAX_PER_SLOT=16`), and background title-request bypass.
- **`vision/images.py` & `vision/qwen_processing.py`**: Added thread-safe 64-entry CPU LRU caches for repeated `data:` URL image decoding and `QwenImageProcessor` patchify outputs.

### 7. Literal Vision Marker Isolation in Multimodal Prompts
- **`server/prompts.py`, `vision/qwen_processing.py`, `cuda/server.py`**:
  - Escaped literal `<|image_pad|>` / `<|video_pad|>` substrings inside message text, `reasoning_content`, `tool_calls` arguments, tool outputs, and tool schemas into per-request pure-ASCII sentinels before Jinja chat-template rendering (zero-copy no-op when absent).
  - After real image/video marker count validation and expansion, restored sentinels and encoded those literal strings with `allow_special=False` (ordinary BPE tokens via `tokenize_segment` or split-char fallback), preventing false HTTP 400 marker-count errors and stray media token IDs in `media_positions()` while preserving deterministic multi-turn prefix token IDs.
