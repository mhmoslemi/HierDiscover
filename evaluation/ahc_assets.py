"""Pinned AHC inputs, provenance, and Linux toolchain preflight (no Ray import)."""

import hashlib
import importlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "examples" / "ahc"
REVISION = "6c40e82dab9d5de7416ac873ad5cd3106084aaed"
# Exact CPP20/V202301 command in the vendored lib/code_language.py.
COMPILE_COMMAND = (
    "g++-12 -std=gnu++20 -O2 -DONLINE_JUDGE -DATCODER -Wall -Wextra -mtune=native "
    "-march=native -fconstexpr-depth=2147483647 -fconstexpr-loop-limit=2147483647 "
    "-fconstexpr-ops-limit=2147483647 -I/opt/ac-library -I/opt/boost/gcc/include "
    "-L/opt/boost/gcc/lib -o a.out Main.cpp -lgmpxx -lgmp -I/usr/include/eigen3"
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cache_directory():
    return Path(os.environ.get("ALE_BENCH_CACHE", ROOT / ".runtime" / "ahc" / "cache")).expanduser().resolve()


def verify_sources():
    manifest = json.loads((SOURCE / "sources.json").read_text())
    if manifest["commit"] != REVISION:
        raise RuntimeError("AHC source revision differs from the pinned benchmark")
    for relative, expected in manifest["files"].items():
        expected = manifest.get("local_patches", {}).get(relative, {}).get("sha256", expected)
        if sha256(SOURCE / relative) != expected:
            raise RuntimeError(f"Vendored AHC source changed: {relative}")
    return sha256(SOURCE / "sources.json")


def _verified_cache_assets(problem, directory):
    manifest = json.loads((SOURCE / "cache_manifest.json").read_text())["problems"][problem]
    files = manifest["files"]
    expected_inputs = [name for name in files if name.startswith("public_inputs_150/")]
    actual_inputs = list((directory / "public_inputs_150").glob(f"{problem}_*.json"))
    if sorted(path.name for path in actual_inputs) != sorted(Path(name).name for name in expected_inputs):
        raise RuntimeError(f"{problem}: missing or ambiguous 150-case cache; run run-commands/ahc/setup.sh")
    for relative, expected in files.items():
        path = directory / relative
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"AHC cache checksum mismatch or missing file: {path}")
    data = json.loads((directory / expected_inputs[0]).read_text())
    if (data.get("problem_id") != problem or data.get("lite_version") is not False
            or data.get("public_seeds") != list(range(150)) or len(data.get("inputs", [])) != 150
            or not all(isinstance(item, str) and item for item in data["inputs"])):
        raise RuntimeError(f"{problem}: expected the full ordered seeds 0–149")
    tester = directory / "tester_binaries" / f"{problem}_tester"
    if not os.access(tester, os.X_OK):
        raise RuntimeError(f"AHC tester is not executable: {tester}")
    return {"seeds": list(range(150)), "files": files}, data["inputs"]


def prepare_case_inputs(problem, directory=None):
    """Materialize the exact per-case files consumed by upstream's runner."""
    directory = Path(directory) if directory is not None else cache_directory()
    _, inputs = _verified_cache_assets(problem, directory)
    target = directory / "public_inputs_150" / f"{problem}_inputs"
    target.mkdir(parents=True, exist_ok=True)
    for index, input_str in enumerate(inputs):
        path = target / f"{problem}_{index:06d}_input.txt"
        content = input_str.encode("utf-8")
        if path.is_file() and path.read_bytes() == content:
            continue
        # A concurrent preflight must never see a partially written input.
        with tempfile.NamedTemporaryFile(dir=target, prefix=f".{path.name}.", delete=False) as output:
            temporary = Path(output.name)
            output.write(content)
        try:
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def verify_cache(problem, directory=None):
    directory = Path(directory) if directory is not None else cache_directory()
    identity, inputs = _verified_cache_assets(problem, directory)
    for index, input_str in enumerate(inputs):
        path = directory / "public_inputs_150" / f"{problem}_inputs" / f"{problem}_{index:06d}_input.txt"
        if not path.is_file() or path.read_bytes() != input_str.encode("utf-8"):
            raise RuntimeError(
                f"AHC case input missing or differs from the pinned cache: {path}; "
                "run ../env_cpp/bin/python3 -m evaluation.ahc_setup --cached")
    return identity


def require_environment(problem):
    if sys.platform != "linux" or platform.machine() not in {"x86_64", "amd64"}:
        raise RuntimeError("The pinned AHC tester binaries require Linux x86_64; use the official ALE C++20 container")
    if not hasattr(os, "sched_setaffinity"):
        raise RuntimeError("AHC needs Linux CPU affinity")
    sources_hash = verify_sources()
    cache = verify_cache(problem)
    dependencies = {}
    for line in (ROOT / "requirements" / "requirements-ahc-eval.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        package, expected = line.split("==")
        actual = version(package)
        if actual != expected:
            raise RuntimeError(f"env_cpp requires {package}=={expected}, found {actual}")
        dependencies[package] = actual
    for module in ("ray", "cairosvg", "polars", "PIL", "ahocorapy", "docker", "modal",
                   "huggingface_hub", "pydantic", "requests", "numpy"):
        importlib.import_module(module)
    tools = {}
    for name in ("g++-12", "/usr/bin/time", "timeout", "prlimit"):
        executable = shutil.which(name)
        if not executable:
            raise RuntimeError(f"Missing AHC tool: {name}; use the ALE C++20 image")
        result = subprocess.run([executable, "--version"], text=True, capture_output=True, check=True, timeout=10)
        tools[name] = result.stdout.splitlines()[0]
    with tempfile.TemporaryDirectory(prefix="ahc-preflight-") as directory:
        Path(directory, "Main.cpp").write_text(
            "#include <bits/stdc++.h>\n#include <atcoder/all>\n#include <boost/version.hpp>\n"
            "#include <gmpxx.h>\n#include <Eigen/Dense>\nint main(){return 0;}\n")
        result = subprocess.run(shlex.split(COMPILE_COMMAND), cwd=directory,
                                text=True, capture_output=True, timeout=60)
        if result.returncode:
            raise RuntimeError(f"AHC C++20 toolchain check failed:\n{result.stderr[-4000:]}")
        subprocess.run([str(Path(directory, "a.out"))], check=True, timeout=5)
        input_relative = next(name for name in cache["files"] if name.startswith("public_inputs_150/"))
        inputs = json.loads((cache_directory() / input_relative).read_text())["inputs"]
        input_path, output_path = Path(directory, "input.txt"), Path(directory, "output.txt")
        input_path.write_text(inputs[0])
        output_path.write_text("4\n0 0\n100000 0\n100000 100000\n0 100000\n"
                               if problem == "ahc039" else "-1\n" * 500)
        tester = cache_directory() / "tester_binaries" / f"{problem}_tester"
        result = subprocess.run([str(tester), str(input_path), str(output_path)],
                                text=True, capture_output=True, timeout=10)
        if result.returncode or "Score = " not in result.stderr:
            raise RuntimeError(f"AHC cached tester smoke check failed:\n{result.stderr[-4000:]}")
    return {"python": sys.executable, "prefix": sys.prefix,
            "machine": platform.machine(), "tools": tools, "dependencies": dependencies,
            "benchmark": {"problem": problem, "revision": REVISION,
                          "sources_sha256": sources_hash, "cache": cache,
                          "compile_command": COMPILE_COMMAND}}
