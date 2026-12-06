#!/usr/bin/env python3
"""CPU-only package and source syntax contract check (never initializes CUDA)."""
from __future__ import annotations

import argparse
import ast
import json
import pathlib
import sys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(pathlib.Path(__file__).resolve().parents[1] / "vendor"))
    args = ap.parse_args()

    src_root = pathlib.Path(args.src).resolve()
    tf_root = src_root / "tensorfold"
    assert tf_root.is_dir(), f"Missing tensorfold package under {src_root}"

    py_files = sorted(tf_root.rglob("*.py"))
    assert len(py_files) >= 400, f"Unexpectedly few Python files: {len(py_files)}"
    for p in py_files:
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

    cu_files = sorted(list(tf_root.rglob("*.cu")) + list(tf_root.rglob("*.cpp")) + list(tf_root.rglob("*.cuh")))
    required_kernels = [
        "families/qwen4_exp/cuda/exl3_qwen.cu",
        "families/qwen4_exp/cuda/gdn.cu",
        "families/qwen4_exp/cuda/gdn.cpp",
        "families/qwen4_exp/cuda/gdn_io.cu",
        "families/qwen4_exp/cuda/dflash2_qwen.py",
        "families/qwen4_exp/cuda/prefixes.py",
        "families/qwen4_exp/cuda/image_rows.py",
        "cuda/markers.py",
        "vision/qwen_cuda.py",
    ]
    for rel in required_kernels:
        assert (tf_root / rel).is_file(), f"Missing required runtime source: {rel}"

    so_files = list(tf_root.rglob("*.so"))
    assert not so_files, f"Unexpected prebuilt binaries inside pure-source vendor tree: {so_files}"

    gpu_initialized = False
    try:
        import torch  # type: ignore
        gpu_initialized = bool(torch.cuda.is_initialized())
        assert not gpu_initialized, "CPU contract check must not initialize CUDA"
    except ImportError:
        pass

    print(json.dumps({
        "cpu_runtime_contract": True,
        "python_version": sys.version.split()[0],
        "python_files_parsed": len(py_files),
        "cuda_cpp_sources": len(cu_files),
        "prebuilt_so_count": len(so_files),
        "gpu_initialized": gpu_initialized,
    }, indent=2))


if __name__ == "__main__":
    main()
