# Architecture & Runtime Design

## 1. Model & Memory Footprint (Single DGX Spark, 128 GiB Unified Memory)

`Qwen4-35B-A3B` is a 40-layer hybrid multimodal MoE architecture (30 Gated DeltaNet linear-attention layers + 10 QSA sparse-attention layers, 4-way Hyper-Connections, `hidden=2048`, `inter=512`, 256 routed + 1 shared expert per layer, Layer-1 160M×128 BF16 PLE table, plus native vision tower).

| Component | Storage Format | Runtime Placement | Footprint |
|---|---|---|---:|
| Routed & shared experts (`40` layers) | `exlr8-v4` `pmcgx` (`4.00 bpw`, 20-bit pair trellis) | GPU resident (compressed, on-the-fly CUDA decode) | `15.10 GiB` |
| Dense projections (`GDN` / `QSA` / `PLE` / `HC`) | Source native BF16 → load-time `Mx8Linear` / BF16 | GPU resident (no disk modification, no Q4 requant) | `~3.38 GiB` |
| Embeddings & `lm_head` | Source native BF16 → load-time group-64 `Fp8BlockLinear` | GPU resident | `~1.90 GiB` |
| Vision tower (`dense/vision-bf16.safetensors`) | Native BF16 | GPU / managed workspace (`2 GiB` cap) | `0.85 GiB` |
| Layer-1 PLE n-gram table (`ple/exlr8-ple-L001.bin`) | `g6ple-v1` BF16 (4 KiB aligned) | Host RAM (`mlock` resident, contiguous direct index) | `38.15 GiB` |
| Optional DFlash2 drafter (`RadixArk`) | Source BF16 → load-time group-64 `Fp8BlockLinear` | GPU resident (`ActiveVocabHead` `K=147,456`) | `~0.45 GiB` |
| Shared FP8 KV & Prefix Cache Pool | Dynamic per-slot growth (`--kv-dtype fp8`, `12` slots, `1M` max ctx) | Unified memory (`~80.8 GiB` reported available ≈ `~6.5M` tokens) | Dynamic (`~13.4 KB/tok`) |

At idle after startup on a 128 GiB DGX Spark (with `1M` context, `12` parallel slots, vision, DFlash2, and `mlock` PLE), observed `MemAvailable` is `~47–50 GiB`.

## 2. Online 8-Bit Linear Path (Zero Target Q4 Requantization)

Instead of requantizing target dense layers or `lm_head` down to 4-bit (which measurably degrades `WikiText-2` KL), the loader reads the native BF16 `dense/` shards read-only and converts bandwidth-heavy decode projections online at load time:
- GDN / QSA / PLE dense projections → `Mx8Linear` (MXFP8 block-scaled MMA)
- `lm_head` & DFlash2 draft projections → `Fp8BlockLinear` (group-64 E4M3)
- 4-way Hyper-Connections → `hc_fp8=true` with fused `_fp8_hcdown_fused` (decode) and `b16_hcfuse=true` (prefill)
- Expert weights → native `exlr8-v4` `pmcgx` K4 (`4.00 bpw`) decoded directly by `exl3_qwen.cu`

## 3. Lossless DFlash2 Speculative Decoding

1. **Tap alignment**: Captures single-stream post-`attn_hc` representations (`b.mixed`) entering layers `[20, 24, 28, 32, 36]`, matching the `[19, 23, 27, 31, 35]` target-layer training convention of `RadixArk/Qwen4-35B-A3B-Dflash2`.
2. **Fast draft verification**: Two-stage Triton Top-16 selection over `ActiveVocabHead` (`K=147,456`) feeds block verification (`block_size=8`, up to 7 proposed tokens/round) against the full `248,320`-token target logits.
3. **Adaptive depth (`fcost7:0.065`, `draft_k1_floor=0.08`)**: Dynamically shortens or skips draft proposals on low-confidence tokens so worst-case entropy prompts never lose speed while code/math/reasoning chains reach `AL = 4.9–7.2 tok/round`.

## 4. Multimodal & Multi-Turn Prefix Caching (`~99.7%` Hit Rate)

Real multi-turn coding/agent sessions (thinking + tool calls + images + background title requests) rely on four coordinated mechanisms:
1. **Decode-state commit & mid-decode checkpoints**: When a generation completes, deferred concurrent GDN state is flushed (`_flush(s)`) and the entire `prompt + generated_reply` state is retained in the prefix pool; long generations also snapshot at `</think>`, `<tool_call>`, and 4,096-token intervals.
2. **Multi-granularity prompt markers**: Preserves the shared system+tools root (`starts[1]`), adaptive message boundaries (1K spacing under 32K, 4K beyond 32K), final two message turns, and 4K/8K prefill-aligned grid points inside long tool outputs.
3. **True LRU + root protection + stratified thinning**: Hit-tracked LRU prevents long sessions from evicting the shared system root; per-slot thinning (`MAX_PER_SLOT=16`) keeps root + hot hits + latest 3 checkpoints + evenly spaced intermediate anchors; background title requests bypass cache insertion.
4. **Content-hashed multimodal prefix matching + CPU image LRU**: Snapshots validate `(span, content_hash, grid_thw)` alongside token IDs and restore exact cumulative `rope_delta`. Cached images skip ViT completely, same-resolution swapped images never collide, and a 64-entry CPU LRU avoids repeated base64 decode / `QwenImageProcessor` patchification across turns.
