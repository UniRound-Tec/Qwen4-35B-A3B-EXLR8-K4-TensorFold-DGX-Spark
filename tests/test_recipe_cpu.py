"""CPU-only validation tests for Qwen4-35B-A3B-EXLR8-K4-TensorFold-DGX-Spark.

Runs completely offline with zero CUDA initialization.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import sys
sys.dont_write_bytecode = True
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
VENDOR = REPO / "vendor"


def _load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RecipeCPUValidationTests(unittest.TestCase):
    def test_all_python_files_parse(self) -> None:
        py_files = [
            p for p in REPO.rglob("*.py")
            if "__pycache__" not in p.parts and ".git" not in p.parts
        ]
        self.assertGreaterEqual(len(py_files), 410)
        for p in py_files:
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

    def test_no_prebuilt_binaries(self) -> None:
        bad = [
            p for p in VENDOR.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".so", ".dll", ".dylib")
        ]
        self.assertEqual(bad, [])

    def test_defaults_and_configs_valid(self) -> None:
        defaults = json.loads((REPO / "config" / "defaults.json").read_text(encoding="utf-8"))
        self.assertEqual(defaults["draft_policy"], "fcost7:0.065")
        self.assertEqual(defaults["draft_k1_floor"], 0.08)
        self.assertTrue(defaults["hc_fp8"])
        self.assertTrue(defaults["prefill_fp8"])
        self.assertTrue(defaults["b16_hcfuse"])

        recipe = _load_module("recipe_mod", REPO / "scripts" / "recipe.py")
        example = recipe.load_config(REPO / "config" / "example.json")
        self.assertEqual(example["context"], 1048576)
        self.assertEqual(example["parallel"], 12)
        self.assertEqual(example["keep_prefixes"], 64)
        self.assertEqual(len(recipe.config_fingerprint(example)), 64)

    def test_live_source_manifest_matches_vendor(self) -> None:
        manifest = json.loads((REPO / "evidence" / "live-source-manifest.json").read_text(encoding="utf-8"))
        files = manifest["files"]
        self.assertEqual(len(files), manifest["file_count"])
        tf_root = VENDOR / "tensorfold"
        actual = {
            p.relative_to(tf_root).as_posix(): {
                "size": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
            for p in sorted(tf_root.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo")
        }
        self.assertEqual(actual, files)

    def test_serve_entrypoint_argv(self) -> None:
        serve = _load_module("serve_mod", REPO / "runtime" / "serve.py")
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            mdir = tdp / "model"
            ddir = tdp / "draft"
            mdir.mkdir()
            ddir.mkdir()
            kf = tdp / "key"
            kf.write_text("dummy-test-key\n", encoding="utf-8")
            old = dict(os.environ)
            try:
                os.environ.update({
                    "MODEL_PATH": str(mdir),
                    "DRAFTER_PATH": str(ddir),
                    "API_KEY_FILE": str(kf),
                    "ENABLE_DRAFTER": "1",
                    "ENABLE_VISION": "1",
                    "PARALLEL_SLOTS": "12",
                    "CONTEXT_LENGTH": "1048576",
                })
                argv = serve.build_argv()
            finally:
                os.environ.clear()
                os.environ.update(old)
            self.assertIn("--drafter", argv)
            self.assertIn("--vision", argv)
            self.assertIn("--api-key-file", argv)
            self.assertIn("1048576", argv)
            self.assertIn("12", argv)

    def test_prefix_markers_grid_and_root(self) -> None:
        sys.path.insert(0, str(VENDOR))
        try:
            markers = _load_module("markers_mod", VENDOR / "tensorfold" / "cuda" / "markers.py")
            opener = 151644
            asst_tag = 77091
            pts_fn = markers.snapshot_points([opener], [opener, asst_tag])
            # System (4000 tok) + giant user msg (10000 tok) + assistant turn (500 tok)
            ids = [opener] + [10] * 3999 + [opener] + [20] * 9999 + [opener, asst_tag] + [30] * 498
            pts = pts_fn(ids)
            self.assertEqual(pts_fn.root_of(ids), 4000)
            self.assertIn(4000, pts)
            self.assertTrue(any(p % 4096 == 0 and 4000 < p < 14000 for p in pts), f"Expected 4K grid point in {pts}")
            self.assertIn(14000, pts)
        finally:
            if str(VENDOR) in sys.path:
                sys.path.remove(str(VENDOR))

    def test_shell_scripts_lf_only(self) -> None:
        for rel in ("quickstart.sh", "scripts/serve_direct.sh"):
            raw = (REPO / rel).read_bytes()
            self.assertNotIn(b"\r\n", raw, f"CRLF detected in {rel}; Linux shell scripts must use LF")

    def test_privacy_and_credential_hygiene(self) -> None:
        # Strict check: zero private LAN/VPS IPs, zero host home paths, zero live tokens/passwords/keys
        pat = re.compile(
            r"(192\.168\.\d+\.\d+|38\.76\.\d+\.\d+|/home/jesse|/home/nvidia|"
            r"BEGIN (?:OPENSSH|RSA|EC) PRIVATE KEY|"
            r"hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|260424)"
        )
        hits = []
        for p in sorted(REPO.rglob("*")):
            if not p.is_file() or ".git" in p.parts or "__pycache__" in p.parts:
                continue
            if p.suffix in (".png", ".jpg", ".jpeg", ".bin", ".safetensors"):
                continue
            # Exclude this test file's own regex pattern definition
            if p.resolve() == pathlib.Path(__file__).resolve():
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for m in pat.finditer(txt):
                hits.append((p.relative_to(REPO).as_posix(), m.group(0)))
        self.assertEqual(hits, [], f"Privacy/credential hygiene violations found: {hits}")


if __name__ == "__main__":
    unittest.main()
