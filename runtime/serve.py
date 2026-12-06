#!/usr/bin/env python3
"""Container entrypoint for Qwen4-35B-A3B-EXLR8-K4-V4 single-node TP=1 serving."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def build_argv() -> list[str]:
    model_path = os.environ.get("MODEL_PATH", "/models/Qwen4-35B-A3B-EXLR8-K4-V4")
    if not Path(model_path).is_dir():
        raise SystemExit(f"FATAL: MODEL_PATH directory not found: {model_path}")

    cmd: list[str] = [
        sys.executable,
        "-m",
        "tensorfold",
        "serve",
        model_path,
        "--engine",
        "python",
        "--name",
        os.environ.get("MODEL_NAME", "Qwen4-35B-A3B-EXLR8-K4"),
    ]

    aliases = [a.strip() for a in os.environ.get("MODEL_ALIASES", "local,Qwen4-35B-A3B").split(",") if a.strip()]
    for alias in aliases:
        cmd.extend(["--alias", alias])

    cmd.extend([
        "--host",
        os.environ.get("API_HOST", "0.0.0.0"),
        "--port",
        os.environ.get("API_PORT", "8888"),
        "--context",
        os.environ.get("CONTEXT_LENGTH", "1048576"),
        "--max-tokens",
        os.environ.get("MAX_TOKENS", "32768"),
        "--kv-dtype",
        os.environ.get("KV_DTYPE", "fp8"),
        "--parallel",
        os.environ.get("PARALLEL_SLOTS", "12"),
        "--decode-share",
        os.environ.get("DECODE_SHARE", "0.25"),
        "--tp",
        "1",
        "--rank",
        "0",
        "--no-update-check",
    ])

    if _env_bool("ENABLE_DRAFTER", True):
        drafter_path = os.environ.get("DRAFTER_PATH", "/models/Qwen4-35B-A3B-Dflash2")
        if not Path(drafter_path).is_dir():
            raise SystemExit(f"FATAL: ENABLE_DRAFTER=1 but DRAFTER_PATH not found: {drafter_path}")
        cmd.extend(["--drafter", drafter_path])

    if _env_bool("ENABLE_VISION", True):
        cmd.extend([
            "--vision",
            "--vision-max-images",
            os.environ.get("VISION_MAX_IMAGES", "50"),
            "--vision-image-tokens",
            os.environ.get("VISION_IMAGE_TOKENS", "16384"),
        ])

    key_file = os.environ.get("API_KEY_FILE", "/run/secrets/api-key")
    if key_file:
        kp = Path(key_file)
        if not kp.is_file() or kp.stat().st_size == 0:
            raise SystemExit(f"FATAL: API_KEY_FILE is missing or empty: {key_file}")
        cmd.extend(["--api-key-file", str(kp)])

    return cmd


def main() -> None:
    argv = build_argv()
    os.execv(argv[0], argv)


if __name__ == "__main__":
    main()
