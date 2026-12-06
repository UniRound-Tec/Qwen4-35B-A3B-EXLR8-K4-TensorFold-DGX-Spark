# Third-Party Notices & Upstream Attribution

This deployment recipe and its local TensorFold modifications are distributed under the **Apache License 2.0** (`LICENSE`), preserving all original upstream Apache-2.0 and MIT notices. **No claim of sole authorship is made.** Model weights are not included in this repository and remain governed by their own upstream licenses.

## Upstream Code & Format Projects

| Component | Upstream Repository | License | Role in This Recipe |
|---|---|---|---|
| **TensorFold** (`v0.6.5` base) | [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) | Apache-2.0 ([copy](licenses/Apache-2.0.txt)) | Base Python/CUDA serving engine, OpenAI API server, prefix cache, vision pipeline, and `qwen4_exp` scaffolding |
| **EXLR8 Format, Spec (`exlr8-v4`), Decoder & Writer** | [`kindlingai/exlr8`](https://github.com/kindlingai/exlr8) (`4376bd61`) | Upstream Kindling AI terms | Format specification (`exlr8-v4`, `pmcgx` 20-bit pair trellis, `g6ple-v1`), reference verifier, and manifest contract |
| **EXLR8 / Trellis Kernel References** | [`kindlingai/gr8`](https://github.com/kindlingai/gr8) / `kindlingai/tessera` | MIT ([copy](licenses/gr8-MIT.txt)) | Reference EXLR8 trellis codebook constants and native-kernel conventions |
| **EXL3 / QTIP Trellis Lineage** | [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3) | MIT | Foundational trellis quantization / MMA decoding lineage referenced by TensorFold CUDA kernels |
| **DFlash2 Reference Implementation** | [`z-lab/dflash`](https://github.com/z-lab/dflash) | MIT ([copy](licenses/z-lab-dflash-MIT.txt)) | Vendored verbatim at `vendor/tensorfold/drafters/vendor/z_lab_dflash/` (inherited from TensorFold) |
| **RoCE Proxy Helper** | [`local-inference-lab/b12x`](https://github.com/local-inference-lab/b12x) | Apache-2.0 | `vendor/tensorfold/cuda/roce_proxy.c` adapted from `b12x` (inherited from TensorFold; unused in TP=1 mode) |

## External Model Checkpoints (Not Included)

| Model | Repository / Revision | License | Notes |
|---|---|---|---|
| **Base Model** | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`04cbdb17f3178938b2528c7056c7115056fa285c`) | Apache-2.0 | Original BF16 target weights |
| **Quantized EXLR8 K4 Target** | [`ZOFAR-LAB/Qwen4-35B-A3B-EXLR8-K4-V4`](https://huggingface.co/ZOFAR-LAB/Qwen4-35B-A3B-EXLR8-K4-V4) (`set_id 156a166c…5af03`) | Apache-2.0 | Community `exlr8-v4` `pmcgx` K4 quantization with 37.4% Agent/Tool-Calling trace calibration; includes native BF16 dense, vocab, vision, and Layer-1 PLE |
| **Upstream Official EXLR8 Reference** | [`kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4`](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) | Upstream HF card terms | Official Kindling AI `mul1` reference used for KL comparison |
| **Speculative Drafter (Optional, Recommended)** | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`cb9d9b21`) | See upstream HF repository | 5-layer BF16 `DFlash2DraftModel` (`790 MB`); served read-only alongside target |

## Container Base Image Notice

NVIDIA PyTorch / CUDA / NGC container base images retain their own licenses, including the [NVIDIA Deep Learning Container License](https://developer.download.nvidia.com/licenses/NVIDIA_Deep_Learning_Container_License.pdf). This repository distributes pure Python and CUDA C++ source only — no prebuilt `.so` binaries, no container images, and no model weights are redistributed.
