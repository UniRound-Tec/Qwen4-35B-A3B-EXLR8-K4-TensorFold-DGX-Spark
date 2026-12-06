#!/usr/bin/env bash
# Bare-metal / existing-venv launcher (no Docker required if PyTorch >= 2.13 + CUDA 13.0 is installed).
# Usage:
#   MODEL_DIR=/path/to/Qwen4-35B-A3B-EXLR8-K4-V4 \
#   DRAFT_DIR=/path/to/Qwen4-35B-A3B-Dflash2 \
#   API_KEY_FILE=/path/to/api-key \
#   bash scripts/serve_direct.sh
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to your local Qwen4-35B-A3B-EXLR8-K4-V4 directory}"
DRAFT_DIR="${DRAFT_DIR:-}"
API_KEY_FILE="${API_KEY_FILE:-}"
CACHE_ROOT="${CACHE_ROOT:-${HOME}/.cache/qwen4-exlr8-tp1}"
API_HOST="${API_HOST:-0.0.0.0}"
API_PORT="${API_PORT:-8888}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-1048576}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
PARALLEL_SLOTS="${PARALLEL_SLOTS:-12}"

mkdir -p "$CACHE_ROOT/cuda_cache" "$CACHE_ROOT/triton_cache" "$CACHE_ROOT/torch_ext"

export PYTHONPATH="$ROOT/vendor${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_EXTENSIONS_DIR="$CACHE_ROOT/torch_ext"
export CUDA_CACHE_PATH="$CACHE_ROOT/cuda_cache"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton_cache"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TENSORFOLD_NO_UPDATE_CHECK=1
export TENSORFOLD_ENGINE=python
export TENSORFOLD_MEMORY_RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-8}"
export TENSORFOLD_VISION_WORKSPACE_MIB="${TENSORFOLD_VISION_WORKSPACE_MIB:-2048}"
export TENSORFOLD_PREFILL_ROWS="${TENSORFOLD_PREFILL_ROWS:-4096}"
export TENSORFOLD_KEEP_PREFIXES="${TENSORFOLD_KEEP_PREFIXES:-64}"
export TF_QWEN_DEFAULTS_FILE="${TF_QWEN_DEFAULTS_FILE:-$ROOT/config/defaults.json}"
export TF_QWEN4_PREFILL_HC_FUSE="${TF_QWEN4_PREFILL_HC_FUSE:-1}"
export TF_QWEN_DRAFT_BULK_TAPS="${TF_QWEN_DRAFT_BULK_TAPS:-0}"

EXTRA_ARGS=()
if [ -n "$DRAFT_DIR" ]; then
  EXTRA_ARGS+=(--drafter "$DRAFT_DIR")
fi
if [ "${ENABLE_VISION:-1}" = "1" ]; then
  EXTRA_ARGS+=(--vision --vision-max-images "${VISION_MAX_IMAGES:-50}" --vision-image-tokens "${VISION_IMAGE_TOKENS:-16384}")
fi
if [ -n "$API_KEY_FILE" ]; then
  if [ ! -s "$API_KEY_FILE" ]; then
    echo "FATAL: API_KEY_FILE is missing or empty: $API_KEY_FILE" >&2
    exit 1
  fi
  EXTRA_ARGS+=(--api-key-file "$API_KEY_FILE")
fi

exec python3 -m tensorfold serve "$MODEL_DIR" \
  --engine python \
  --name "${MODEL_NAME:-Qwen4-35B-A3B-EXLR8-K4}" \
  --alias local \
  --alias Qwen4-35B-A3B \
  --host "$API_HOST" \
  --port "$API_PORT" \
  --context "$CONTEXT_LENGTH" \
  --max-tokens "$MAX_TOKENS" \
  --kv-dtype "${KV_DTYPE:-fp8}" \
  --parallel "$PARALLEL_SLOTS" \
  --decode-share "${DECODE_SHARE:-0.25}" \
  --tp 1 \
  --rank 0 \
  --no-update-check \
  "${EXTRA_ARGS[@]}"
