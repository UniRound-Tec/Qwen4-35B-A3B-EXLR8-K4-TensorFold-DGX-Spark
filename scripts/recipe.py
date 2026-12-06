#!/usr/bin/env python3
"""Single-node DGX Spark lifecycle manager for Qwen4-35B-A3B-EXLR8-K4-V4.

Safety contracts:
- Never stops, removes, or alters containers not labeled as owned by this recipe.
- Never downloads weights or modifies host networking / proxies.
- Never prints API keys or writes credentials into the repository.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import secrets
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
OWNER = "qwen4.exlr8.tp1.recipe"


def run(argv: list[str], capture: bool = False, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(list(map(str, argv)), text=True, capture_output=capture, check=check)


def load_config(path: pathlib.Path) -> dict:
    c = json.loads(path.read_text(encoding="utf-8"))
    for key in ("image", "container", "model_name"):
        if not isinstance(c.get(key), str) or not c[key] or c[key].startswith("-"):
            raise ValueError(f"Invalid config field: {key}")
    port = c.get("port")
    if type(port) is not int or not (1 <= port <= 65535):
        raise ValueError("Invalid port (must be integer 1..65535)")
    for key in ("context", "max_tokens", "parallel", "keep_prefixes", "prefill_rows"):
        v = c.get(key)
        if type(v) is not int or v <= 0:
            raise ValueError(f"Invalid positive integer field: {key}")
    return c


def config_fingerprint(c: dict) -> str:
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode("utf-8")).hexdigest()


def expand_path(raw: str) -> pathlib.Path:
    return pathlib.Path(raw).expanduser().resolve()


def inspect_owned(c: dict) -> dict | None:
    fmt = (
        '{"labels":{{json .Config.Labels}},"image":{{json .Image}},'
        '"running":{{.State.Running}},"status":{{json .State.Status}},'
        '"oom":{{.State.OOMKilled}},"restarts":{{.RestartCount}}}'
    )
    r = run(["docker", "inspect", "--format", fmt, c["container"]], capture=True, check=False)
    if r.returncode != 0:
        run(["docker", "info", "--format", "{{.OSType}}"], capture=True, check=True)
        return None
    d = json.loads(r.stdout)
    if (d.get("labels") or {}).get(OWNER) != "1":
        raise RuntimeError(
            f"Container {c['container']!r} belongs to another deployment; "
            "pick a different container name in config/local.json."
        )
    return d


def validate_model_layout(model_dir: pathlib.Path, vision: bool) -> dict:
    if not model_dir.is_dir():
        raise FileNotFoundError(f"model_dir not found: {model_dir}")
    required = [
        "config.json",
        "manifests/exlr8-manifest-k4.json",
        "dense/exlr8-dense.safetensors",
        "dense/exlr8-vocab.safetensors",
        "ple/exlr8-ple-L001.bin",
    ]
    if vision:
        required.append("dense/vision-bf16.safetensors")
    missing = [rel for rel in required if not (model_dir / rel).is_file()]
    k4_layers = sorted((model_dir / "experts").glob("exlr8-layer-*.k4.safetensors")) if (model_dir / "experts").is_dir() else []
    idx_layers = sorted((model_dir / "experts").glob("exlr8-layer-*.index.safetensors")) if (model_dir / "experts").is_dir() else []
    if len(k4_layers) != 40:
        missing.append(f"experts/exlr8-layer-*.k4.safetensors (found {len(k4_layers)}, expected 40)")
    if len(idx_layers) != 40:
        missing.append(f"experts/exlr8-layer-*.index.safetensors (found {len(idx_layers)}, expected 40)")
    if missing:
        raise FileNotFoundError("Incomplete EXLR8 K4 model directory; missing: " + ", ".join(missing))
    return {"k4_layers": len(k4_layers), "index_layers": len(idx_layers), "vision_present": (model_dir / "dense/vision-bf16.safetensors").is_file()}


def validate_draft_layout(draft_dir: pathlib.Path) -> dict:
    if not draft_dir.is_dir():
        raise FileNotFoundError(f"draft_dir not found: {draft_dir}")
    for rel in ("config.json", "model.safetensors"):
        if not (draft_dir / rel).is_file():
            raise FileNotFoundError(f"Incomplete DFlash2 draft directory; missing {rel} in {draft_dir}")
    return {"draft_model_bytes": (draft_dir / "model.safetensors").stat().st_size}


def cmd_prepare(c: dict) -> None:
    state = inspect_owned(c)
    if state and state["running"]:
        raise RuntimeError("Stop this recipe container before rewriting prepared runtime files.")

    data_dir = expand_path(c["data_dir"])
    if data_dir == pathlib.Path("/"):
        raise ValueError("Refusing to use root filesystem as data_dir")
    for sub in ("cuda_cache", "triton_cache", "torch_ext", "logs", "private"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)
    (data_dir / "private").chmod(0o700)

    model_dir = expand_path(c["model_dir"])
    model_info = validate_model_layout(model_dir, vision=bool(c.get("vision", True)))

    draft_info = None
    if c.get("enable_drafter", True):
        draft_dir = expand_path(c["draft_dir"])
        draft_info = validate_draft_layout(draft_dir)

    shutil.copy2(ROOT / "config" / "defaults.json", data_dir / "defaults.json")
    shutil.copy2(ROOT / "config" / "runtime.env", data_dir / "runtime.env")

    key_dest = data_dir / "private" / "api-key"
    if not key_dest.exists():
        ext_key = c.get("api_key_file") or ""
        if ext_key:
            text = expand_path(ext_key).read_text(encoding="utf-8").strip()
            if not text:
                raise ValueError(f"Empty api_key_file: {ext_key}")
        else:
            text = secrets.token_urlsafe(32)
        fd = os.open(key_dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    key_dest.chmod(0o600)

    print(json.dumps({
        "prepared": True,
        "data_dir": str(data_dir),
        "model": model_info,
        "drafter": draft_info,
        "api_key_ready": key_dest.is_file() and key_dest.stat().st_size > 0,
    }, indent=2))


def build_docker_run_cmd(c: dict) -> list[str]:
    data_dir = expand_path(c["data_dir"])
    model_dir = expand_path(c["model_dir"])
    key_file = data_dir / "private" / "api-key"
    if not key_file.is_file() or key_file.stat().st_size == 0:
        raise FileNotFoundError(f"Prepared API key missing; run `bash quickstart.sh prepare` first ({key_file})")

    cmd = [
        "docker", "run", "-d",
        "--name", c["container"],
        "--label", f"{OWNER}=1",
        "--label", f"{OWNER}.config={config_fingerprint(c)}",
        "--restart=no",
        "--gpus", "all",
        "--network", "host",
        "--ipc", "host",
        "--shm-size", "16g",
        "--ulimit", "memlock=-1:-1",
        "--ulimit", "stack=67108864:67108864",
        "--cap-add", "IPC_LOCK",
        "--env-file", str(data_dir / "runtime.env"),
        "--mount", f"type=bind,src={model_dir},dst=/models/Qwen4-35B-A3B-EXLR8-K4-V4,readonly",
        "--mount", f"type=bind,src={data_dir}/defaults.json,dst=/run/config/defaults.json,readonly",
        "--mount", f"type=bind,src={key_file},dst=/run/secrets/api-key,readonly",
        "--mount", f"type=bind,src={data_dir}/cuda_cache,dst=/cache/cuda",
        "--mount", f"type=bind,src={data_dir}/triton_cache,dst=/cache/triton",
        "--mount", f"type=bind,src={data_dir}/torch_ext,dst=/cache/torch_ext",
    ]
    if c.get("enable_drafter", True):
        draft_dir = expand_path(c["draft_dir"])
        cmd += ["--mount", f"type=bind,src={draft_dir},dst=/models/Qwen4-35B-A3B-Dflash2,readonly"]

    env = {
        "TORCH_EXTENSIONS_DIR": "/cache/torch_ext",
        "CUDA_CACHE_PATH": "/cache/cuda",
        "TRITON_CACHE_DIR": "/cache/triton",
        "TF_QWEN_DEFAULTS_FILE": "/run/config/defaults.json",
        "MODEL_PATH": "/models/Qwen4-35B-A3B-EXLR8-K4-V4",
        "DRAFTER_PATH": "/models/Qwen4-35B-A3B-Dflash2",
        "API_KEY_FILE": "/run/secrets/api-key",
        "MODEL_NAME": c["model_name"],
        "MODEL_ALIASES": ",".join(c.get("aliases", [])),
        "API_HOST": c.get("host", "0.0.0.0"),
        "API_PORT": str(c["port"]),
        "CONTEXT_LENGTH": str(c["context"]),
        "MAX_TOKENS": str(c["max_tokens"]),
        "PARALLEL_SLOTS": str(c["parallel"]),
        "DECODE_SHARE": str(c.get("decode_share", 0.25)),
        "KV_DTYPE": str(c.get("kv_dtype", "fp8")),
        "ENABLE_VISION": "1" if c.get("vision", True) else "0",
        "VISION_MAX_IMAGES": str(c.get("vision_max_images", 50)),
        "VISION_IMAGE_TOKENS": str(c.get("vision_image_tokens", 16384)),
        "ENABLE_DRAFTER": "1" if c.get("enable_drafter", True) else "0",
        "TENSORFOLD_KEEP_PREFIXES": str(c.get("keep_prefixes", 64)),
        "TENSORFOLD_MEMORY_RESERVE_GIB": str(c.get("memory_reserve_gib", 8)),
        "TENSORFOLD_VISION_WORKSPACE_MIB": str(c.get("vision_workspace_mib", 2048)),
        "TENSORFOLD_PREFILL_ROWS": str(c.get("prefill_rows", 4096)),
    }
    for k, v in env.items():
        cmd += ["-e", f"{k}={v}"]

    cmd.append(c["image"])
    return cmd


def check_port_free(port: int) -> None:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("0.0.0.0", port))
    except OSError as exc:
        raise RuntimeError(f"Port {port} is already in use; stop the existing listener or change port in config/local.json.") from exc
    finally:
        s.close()


def cmd_start(c: dict, wait_seconds: int) -> None:
    state = inspect_owned(c)
    image_id = run(["docker", "image", "inspect", "--format", "{{.Id}}", c["image"]], capture=True).stdout.strip()
    if state:
        if state["running"]:
            raise RuntimeError("Container is already running; nothing was restarted.")
        if state["labels"].get(f"{OWNER}.config") != config_fingerprint(c) or state["image"] != image_id:
            raise RuntimeError(
                "Stopped container has stale config or image. Remove it manually "
                f"(`docker rm {c['container']}`) after inspecting logs, then run start again."
            )

    check_port_free(c["port"])
    if state:
        run(["docker", "start", c["container"]])
    else:
        run(build_docker_run_cmd(c))

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        s = inspect_owned(c)
        if not s or not s["running"] or s["oom"]:
            raise RuntimeError(
                f"Container exited during startup (state={s}). Container retained for diagnosis: "
                f"`docker logs {c['container']}`."
            )
        try:
            with opener.open(f"http://127.0.0.1:{c['port']}/health", timeout=5) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                if body.get("status") == "ok" or body.get("ok"):
                    print(json.dumps({
                        "ready": True,
                        "port": c["port"],
                        "model": c["model_name"],
                        "health": body,
                    }, indent=2))
                    return
        except OSError:
            pass
        time.sleep(3)

    raise RuntimeError(
        f"Timed out after {wait_seconds}s waiting for /health (first launch compiles CUDA kernels). "
        f"Check `docker logs -f {c['container']}`."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Single-node DGX Spark recipe manager for Qwen4-35B-A3B-EXLR8-K4-V4")
    ap.add_argument("action", choices=["init", "build", "prepare", "start", "stop", "status", "logs"])
    ap.add_argument("--config", default=str(ROOT / "config" / "local.json"))
    ap.add_argument("--base-image", default=os.environ.get("BASE_IMAGE"))
    ap.add_argument("--install-deps", action="store_true", help="Run pip install requirements-runtime.txt during docker build (requires network)")
    ap.add_argument("--wait-seconds", type=int, default=900, help="Health-check timeout on start (default 900s for first-run CUDA JIT)")
    args = ap.parse_args()

    cfg_path = pathlib.Path(args.config)
    if args.action == "init":
        if cfg_path.exists():
            raise FileExistsError(f"Config already exists: {cfg_path}")
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "config" / "example.json", cfg_path)
        print(f"Created {cfg_path}. Edit model_dir / draft_dir, then run build, prepare, and start.")
        return

    c = load_config(cfg_path)
    if args.action == "build":
        lock = json.loads((ROOT / "sources.lock.json").read_text(encoding="utf-8"))
        base = args.base_image or lock["default_public_base_image"]
        cmd = [
            "docker", "build",
            "--build-arg", f"BASE_IMAGE={base}",
            "--build-arg", f"INSTALL_DEPS={'1' if args.install_deps else '0'}",
            "-t", c["image"],
        ]
        if not args.install_deps:
            run(["docker", "image", "inspect", base], capture=True)
            cmd += ["--network", "none", "--pull=false"]
        cmd.append(str(ROOT))
        run(cmd)
    elif args.action == "prepare":
        cmd_prepare(c)
    elif args.action == "start":
        cmd_start(c, args.wait_seconds)
    elif args.action == "stop":
        s = inspect_owned(c)
        if s and s["running"]:
            run(["docker", "stop", "--time", "30", c["container"]])
            print(json.dumps({"stopped": True, "container": c["container"]}))
        else:
            print(json.dumps({"stopped": False, "state": s}))
    elif args.action == "status":
        print(json.dumps({"container": c["container"], "state": inspect_owned(c)}, indent=2))
    elif args.action == "logs":
        inspect_owned(c)
        run(["docker", "logs", "--tail", "80", c["container"]])


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, FileNotFoundError, FileExistsError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc))
