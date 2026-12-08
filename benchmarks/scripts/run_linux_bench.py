"""Cross-runtime Linux GPU & CPU benchmark harness (`GERu`, `llama.cpp`, `TEI`, `vLLM`, `ONNX Runtime`).

Supports both Docker containers (local smoke-testing/dev) and native bare-metal
Linux execution (bare-metal or headless Linux servers), plus `--docker-dry-run` (`reps=1`)
and offline `--validate-args` self-tests without launching Docker or requiring
network/GPU access.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import glob
import http.client
import json
import math
import os
import platform
import re
import shlex
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    BENCHMARKS_DIR,
    CACHE_DIR,
    REPO_ROOT,
    child_env,
    detect_geru_version,
    display_repo_relative,
    exe_name,
    load_manifest,
    load_versions_manifest,
    release_bin,
    resolve_llamacpp_cuda_dir,
    resolve_llamacpp_dir,
    resolve_logs_dir,
    resolve_models_dir,
    resolve_oracle_dir,
    scrub_payload,
    scrub_text,
)

def _load_default_container_images() -> tuple[str, str, str]:
    fallback_gpu = "ghcr.io/huggingface/text-embeddings-inference:89-1.10.1"
    fallback_cpu = "ghcr.io/huggingface/text-embeddings-inference:cpu-1.10.1"
    fallback_vllm = "vllm/vllm-openai:v0.34.0"
    try:
        versions = load_versions_manifest()
    except Exception:
        return fallback_gpu, fallback_cpu, fallback_vllm
    tei_cfg = versions.get("tei", {})
    vllm_cfg = versions.get("vllm", {})
    return (
        str(tei_cfg.get("default_gpu_image", fallback_gpu)),
        str(tei_cfg.get("cpu_image", fallback_cpu)),
        str(vllm_cfg.get("docker_image", fallback_vllm)),
    )


DEFAULT_TEI_GPU_IMAGE, DEFAULT_TEI_CPU_IMAGE, DEFAULT_VLLM_IMAGE = _load_default_container_images()
DEFAULT_VLLM_MAX_MODEL_LEN = 8192

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")
_VLLM_OFFLINE_RESULT_PREFIX = "__VLLM_OFFLINE_RESULT_JSON__:"


@dataclass(frozen=True)
class RuntimeSpec:
    runtime_id: str
    display_name: str
    precision_label: str
    comparison_tier: str
    layout_mode: str = ""
    backend: str = ""
    interface_label: str = ""
    is_docker: bool = False


@dataclass
class CellMetrics:
    model_key: str
    model_display: str
    runtime_id: str
    display_name: str
    precision_label: str
    comparison_tier: str
    layout_mode: str
    interface_label: str = ""
    lat_32t_b1_ms: float | None = None
    lat_32t_b1_std_ms: float | None = None
    lat_32t_b1_p50_ms: float | None = None
    lat_32t_b1_min_ms: float | None = None
    lat_32t_b1_max_ms: float | None = None
    lat_512t_b1_ms: float | None = None
    lat_512t_b1_std_ms: float | None = None
    lat_512t_b1_p50_ms: float | None = None
    lat_512t_b1_min_ms: float | None = None
    lat_512t_b1_max_ms: float | None = None
    lat_packed_b16_512t_ms: float | None = None
    cold_ttfe_ms: float | None = None
    cold_ttfe_std_ms: float | None = None
    peak_host_ram_mib: float | None = None
    peak_process_vram_mib: float | None = None
    cosine_parity: float | None = None
    cosine_reference_label: str = "BF16 Oracle"
    prompt_tokens_32t: int | None = None
    prompt_tokens_512t: int | None = None
    server_infer_32t_p50_ms: float | None = None
    server_infer_512t_p50_ms: float | None = None
    status: str = "planned"
    commands: list[list[str]] = field(default_factory=list)


def _normalize_tei_dtype(dtype: str) -> str:
    # TEI CLI `--dtype` only accepts `float16` | `float32` (no `bfloat16`;
    # omitting `--dtype` also selects `float16` on FlashQwen3/Candle CUDA).
    return "float16" if dtype in ("half", "bfloat16") else dtype


def _normalize_vllm_dtype(dtype: str) -> str:
    return dtype


def _precision_label_for_dtype(dtype: str) -> str:
    return "BF16" if dtype == "bfloat16" else "FP16"


def _resolve_execution_mode(
    requested: str,
    *,
    tei_bin: Path | None = None,
    vllm_python: Path | None = None,
) -> str:
    """Resolve `auto` execution mode cleanly between `docker` and `native`."""
    if requested in ("docker", "native"):
        return requested
    if tei_bin is not None or vllm_python is not None:
        return "native"
    if sys.platform.startswith("linux"):
        in_container = Path("/.dockerenv").is_file() or Path("/run/.containerenv").is_file()
        has_docker = shutil.which("docker") is not None
        has_native_runtime = (
            resolve_tei_bin(None) is not None or resolve_vllm_python(None) is not None
        )
        if in_container or (not has_docker and has_native_runtime):
            return "native"
    return "docker"


def resolve_tei_bin(explicit_bin: Path | None) -> Path | None:
    """Locate native `text-embeddings-router` binary when running without Docker."""
    if explicit_bin is not None:
        return explicit_bin
    env_bin = os.environ.get("GERU_TEI_BIN", "").strip()
    if env_bin:
        return Path(env_bin)
    candidates: list[Path] = []
    which_tei = shutil.which("text-embeddings-router")
    if which_tei:
        candidates.append(Path(which_tei))
    candidates.extend(
        Path(p)
        for p in sorted(glob.glob("/opt/tei*/usr/local/bin/text-embeddings-router"), reverse=True)
    )
    candidates.append(Path("/usr/local/bin/text-embeddings-router"))
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def resolve_vllm_python(explicit_python: Path | None) -> Path | None:
    """Locate Python interpreter inside native vLLM environment."""
    if explicit_python is not None:
        return explicit_python
    env_py = os.environ.get("GERU_VLLM_PYTHON", "").strip()
    if env_py:
        return Path(env_py)
    candidates: list[Path] = [Path("/opt/vllm-venv/bin/python")]
    which_vllm = shutil.which("vllm")
    if which_vllm:
        vllm_path = Path(which_vllm).resolve()
        for name in ("python3", "python"):
            py = vllm_path.parent / name
            if py.is_file():
                candidates.append(py)
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _vllm_fp8_offline_spec(is_docker: bool) -> RuntimeSpec:
    return RuntimeSpec(
        runtime_id="vllm_fp8_offline_gpu",
        display_name="vLLM FP8 Offline (LLM.embed)",
        precision_label="FP8 (8-bit)",
        comparison_tier="8-bit vs 8-bit",
        layout_mode="FP8 (8-bit)",
        backend="docker-gpu" if is_docker else "cuda",
        interface_label="Offline Python",
        is_docker=is_docker,
    )


def _gpu_runtime_specs(
    no_fast_per_row: bool,
    dtype: str = "bfloat16",
    vllm_quantization: str = "none",
    include_vllm_fp8: bool = False,
    execution_mode: str = "docker",
) -> list[RuntimeSpec]:
    layout = "group128_strict" if no_fast_per_row else "unified_fast_row"
    prec = _precision_label_for_dtype(dtype)
    tei_prec = _precision_label_for_dtype(_normalize_tei_dtype(dtype))
    vllm_prec = "FP8 (8-bit)" if vllm_quantization == "fp8" else prec
    vllm_tier = "8-bit vs 8-bit" if vllm_quantization == "fp8" else f"8-bit GERu vs {prec} Baseline"
    use_docker = execution_mode != "native"
    runtime_backend = "docker-gpu" if use_docker else "cuda"

    specs = [
        RuntimeSpec(
            runtime_id="geru_cuda",
            display_name="GERu INT8",
            precision_label="8-bit",
            comparison_tier=f"8-bit vs 8-bit / vs {prec}",
            layout_mode=layout,
            backend="cuda",
            interface_label="CLI",
            is_docker=False,
        ),
        RuntimeSpec(
            runtime_id="llamacpp_cuda",
            display_name="llama.cpp Q8_0",
            precision_label="8-bit",
            comparison_tier="8-bit vs 8-bit",
            layout_mode="Q8_0",
            backend="cuda",
            interface_label="CLI + HTTP probe",
            is_docker=False,
        ),
        RuntimeSpec(
            runtime_id="tei_gpu",
            display_name=f"TEI {tei_prec}",
            precision_label=tei_prec,
            comparison_tier=f"8-bit GERu vs {tei_prec} Baseline",
            layout_mode=tei_prec,
            backend=runtime_backend,
            interface_label="HTTP Keep-Alive",
            is_docker=use_docker,
        ),
        RuntimeSpec(
            runtime_id="vllm_offline_gpu",
            display_name=f"vLLM {vllm_prec} (Offline)",
            precision_label=vllm_prec,
            comparison_tier=vllm_tier,
            layout_mode=vllm_prec,
            backend=runtime_backend,
            interface_label="Offline Python",
            is_docker=use_docker,
        ),
        RuntimeSpec(
            runtime_id="vllm_gpu",
            display_name=f"vLLM {vllm_prec}",
            precision_label=vllm_prec,
            comparison_tier=vllm_tier,
            layout_mode=vllm_prec,
            backend=runtime_backend,
            interface_label="HTTP Keep-Alive",
            is_docker=use_docker,
        ),
    ]
    if include_vllm_fp8 and vllm_quantization == "none":
        specs.append(_vllm_fp8_offline_spec(is_docker=use_docker))
    return specs


def _cpu_runtime_specs(
    no_fast_per_row: bool,
    include_tei_cpu: bool,
    include_onnx_cpu: bool,
    dtype: str = "bfloat16",
    execution_mode: str = "docker",
) -> list[RuntimeSpec]:
    layout = "group128_strict" if no_fast_per_row else "unified_fast_row"
    prec = _precision_label_for_dtype(dtype)
    use_docker = execution_mode != "native"
    specs = [
        RuntimeSpec(
            runtime_id="geru_cpu",
            display_name="GERu (CPU)",
            precision_label="8-bit",
            comparison_tier="8-bit vs 8-bit",
            layout_mode=layout,
            backend="cpu",
            interface_label="CLI",
            is_docker=False,
        ),
        RuntimeSpec(
            runtime_id="llamacpp_cpu",
            display_name="llama.cpp Q8_0 (CPU)",
            precision_label="8-bit",
            comparison_tier="8-bit vs 8-bit",
            layout_mode="Q8_0",
            backend="cpu",
            interface_label="CLI + HTTP probe",
            is_docker=False,
        ),
    ]
    if include_tei_cpu:
        specs.append(
            RuntimeSpec(
                runtime_id="tei_cpu",
                display_name=f"TEI CPU ({prec}/FP32)",
                precision_label=prec,
                comparison_tier=f"8-bit GERu vs {prec} Baseline",
                layout_mode=prec,
                backend="docker-cpu" if use_docker else "cpu",
                interface_label="HTTP Keep-Alive",
                is_docker=use_docker,
            )
        )
    if include_onnx_cpu:
        specs.append(
            RuntimeSpec(
                runtime_id="onnx_cpu",
                display_name="ONNX Runtime CPU (INT8/FP32)",
                precision_label="INT8/FP32",
                comparison_tier="8-bit GERu vs ORT CPU",
                layout_mode="ORT",
                backend="cpu",
                interface_label="Python ORT",
                is_docker=False,
            )
        )
    return specs


def resolve_llamacpp_bin(stem: str, explicit_dir: Path | None, mode: str) -> str:
    if explicit_dir is not None:
        return str(explicit_dir / exe_name(stem))
    if mode == "gpu":
        cand = resolve_llamacpp_cuda_dir() or resolve_llamacpp_dir()
    else:
        cand = resolve_llamacpp_dir()
    if cand is not None:
        return str(cand / exe_name(stem))
    return str(BENCHMARKS_DIR / "runtimes" / "llama-cpp" / exe_name(stem))


def _resolve_geru_bin(stem: str, geru_bin_dir: Path | None) -> str:
    if geru_bin_dir is not None:
        return str(geru_bin_dir / exe_name(stem))
    return str(release_bin(stem))


def build_geru_commands(
    *,
    geru_path: Path,
    mode: str,
    threads: int,
    warmup: int,
    reps: int,
    batch_docs: int,
    no_fast_per_row: bool,
    model_key: str,
    geru_bin_dir: Path | None = None,
    quick_parity: bool = False,
) -> list[list[str]]:
    geru_bench_bin = _resolve_geru_bin("geru-benchmark", geru_bin_dir)
    geru_parity_bin = _resolve_geru_bin("geru-parity", geru_bin_dir)
    dev_flag = "cuda" if mode == "gpu" else "cpu"
    layout_flag = "--no-fast-per-row" if no_fast_per_row else "--fast-per-row"

    def _base_bench(bench_mode: str, tokens: str, w: int, r: int, b: int = 1) -> list[str]:
        cmd = [
            geru_bench_bin,
            "--mode",
            bench_mode,
            "--runtimes",
            "geru",
            "--model",
            str(geru_path),
            "--device",
            dev_flag,
            "--threads",
            str(threads),
            "--tokens",
            tokens,
            "--warmup",
            str(w),
            "--reps",
            str(r),
            layout_flag,
        ]
        if mode == "gpu":
            cmd.append("--strict-cuda")
        if b > 1:
            cmd.extend(["--batch-docs", str(b)])
        return cmd

    parity_cmd = [
        geru_parity_bin,
        "--standalone",
        "--only",
        model_key,
        "--device",
        dev_flag,
        "--threads",
        str(threads),
        "--strict-gates",
        layout_flag,
    ]
    if quick_parity:
        parity_cmd.append("--quick")
    if mode == "gpu":
        parity_cmd.append("--strict-cuda")

    cmds = [
        _base_bench("compare", "32,512", warmup, reps, 1),
    ]
    if batch_docs > 1:
        cmds.append(_base_bench("compare", "512", warmup, reps, batch_docs))
    cmds.extend(
        [
            _base_bench("cold", "32", 0, max(1, min(reps, 5)), 1),
            parity_cmd,
        ]
    )
    return cmds


def build_llamacpp_server_cmd(
    *,
    gguf_path: Path,
    server_bin: str,
    mode: str,
    threads: int,
    batch_docs: int,
    port: int = 18080,
) -> list[str]:
    ngl = "99" if mode == "gpu" else "0"
    total_ctx = max(2048, 512 * max(1, batch_docs))
    ubatch = max(2048, 512 * max(1, batch_docs))
    cmd = [
        server_bin,
        "-m",
        str(gguf_path),
        "-ngl",
        ngl,
        "-fa",
        "on",
        "-t",
        str(threads),
        "--embedding",
        "--pooling",
        "last",
        "-c",
        str(total_ctx),
        "-b",
        str(ubatch),
        "-ub",
        str(ubatch),
        "--no-cache-prompt",
        "--cache-ram",
        "0",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if batch_docs > 1:
        cmd.extend(["-np", str(batch_docs), "-cb", "-kvu"])
    return cmd


def build_llamacpp_commands(
    *,
    gguf_path: Path,
    llamacpp_dir: Path | None,
    mode: str,
    threads: int,
    warmup: int,
    reps: int,
    batch_docs: int,
) -> list[list[str]]:
    ngl = "99" if mode == "gpu" else "0"
    bench_bin = resolve_llamacpp_bin("llama-bench", llamacpp_dir, mode)
    server_bin = resolve_llamacpp_bin("llama-server", llamacpp_dir, mode)

    bench_32 = [
        bench_bin,
        "-m",
        str(gguf_path),
        "-ngl",
        ngl,
        "-fa",
        "on",
        "-t",
        str(threads),
        "-p",
        "32",
        "-n",
        "0",
        "-embd",
        "1",
        "-r",
        str(reps),
        "-o",
        "json",
    ]
    bench_512 = [
        bench_bin,
        "-m",
        str(gguf_path),
        "-ngl",
        ngl,
        "-fa",
        "on",
        "-t",
        str(threads),
        "-p",
        "512",
        "-n",
        "0",
        "-embd",
        "1",
        "-r",
        str(reps),
        "-o",
        "json",
    ]
    cmds = [bench_32, bench_512]
    if batch_docs > 1:
        # Note: llama-bench reports pp only; server handles packed multi-doc B>1 cleanly.
        cmds.append(
            build_llamacpp_server_cmd(
                gguf_path=gguf_path,
                server_bin=server_bin,
                mode=mode,
                threads=threads,
                batch_docs=batch_docs,
                port=18080,
            )
        )
    _ = warmup
    return cmds


def build_tei_docker_cmd(
    *,
    hf_subdir: str,
    models_dir: Path,
    cache_dir: Path,
    image: str,
    mode: str,
    dtype: str = "bfloat16",
    max_batch_tokens: int = 8192,
    port: int = 18081,
    container_name: str = "geru-bench-tei",
) -> list[str]:
    models_abs = models_dir.resolve()
    cache_abs = cache_dir.resolve()
    cmd = [
        "docker",
        "run",
        "--rm",
        "--name",
        container_name,
        "-p",
        f"127.0.0.1:{port}:80",
        "-v",
        f"{models_abs.as_posix()}:/models:ro",
        "-v",
        f"{cache_abs.as_posix()}:/cache:ro",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "TRANSFORMERS_OFFLINE=1",
        "-e",
        "HF_HOME=/cache/hf",
    ]
    if mode == "gpu":
        cmd.extend(["--gpus", "all"])
    cmd.extend(
        [
            image,
            "--model-id",
            f"/models/hf_official/{hf_subdir}",
            "--dtype",
            _normalize_tei_dtype(dtype),
            "--pooling",
            "last-token",
            "--max-client-batch-size",
            "32",
            "--max-batch-tokens",
            str(max_batch_tokens),
        ]
    )
    return cmd


def build_tei_native_cmd(
    *,
    hf_dir: Path,
    tei_bin: Path,
    dtype: str = "bfloat16",
    max_batch_tokens: int = 8192,
    port: int = 18081,
) -> list[str]:
    return [
        str(tei_bin),
        "--model-id",
        str(hf_dir),
        "--dtype",
        _normalize_tei_dtype(dtype),
        "--pooling",
        "last-token",
        "--max-client-batch-size",
        "32",
        "--max-batch-tokens",
        str(max_batch_tokens),
        "--hostname",
        "127.0.0.1",
        "--port",
        str(port),
    ]


def build_vllm_docker_cmd(
    *,
    hf_subdir: str,
    models_dir: Path,
    cache_dir: Path,
    image: str,
    dtype: str = "bfloat16",
    vllm_quantization: str = "none",
    max_model_len: int | None = DEFAULT_VLLM_MAX_MODEL_LEN,
    gpu_memory_utilization: float | None = None,
    port: int = 18082,
    container_name: str = "geru-bench-vllm",
) -> list[str]:
    models_abs = models_dir.resolve()
    cache_abs = cache_dir.resolve()
    cmd = [
        "docker",
        "run",
        "--rm",
        "--name",
        container_name,
        "--gpus",
        "all",
        "--ipc=host",
        "-p",
        f"127.0.0.1:{port}:8000",
        "-v",
        f"{models_abs.as_posix()}:/models:ro",
        "-v",
        f"{cache_abs.as_posix()}:/cache:ro",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "TRANSFORMERS_OFFLINE=1",
        "-e",
        "HF_HOME=/cache/hf",
        image,
        "--model",
        f"/models/hf_official/{hf_subdir}",
        "--runner",
        "pooling",
        "--convert",
        "embed",
        "--dtype",
        _normalize_vllm_dtype(dtype),
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--no-enable-prefix-caching",
    ]
    if vllm_quantization != "none":
        cmd.extend(["--quantization", vllm_quantization])
    if max_model_len is not None:
        cmd.extend(["--max-model-len", str(max_model_len)])
    if gpu_memory_utilization is not None:
        cmd.extend(["--gpu-memory-utilization", str(gpu_memory_utilization)])
    return cmd


def build_vllm_native_serve_cmd(
    *,
    hf_dir: Path,
    vllm_python: Path,
    dtype: str = "bfloat16",
    vllm_quantization: str = "none",
    max_model_len: int | None = DEFAULT_VLLM_MAX_MODEL_LEN,
    gpu_memory_utilization: float | None = None,
    port: int = 18082,
) -> list[str]:
    cmd = [
        str(vllm_python),
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(hf_dir),
        "--runner",
        "pooling",
        "--convert",
        "embed",
        "--dtype",
        _normalize_vllm_dtype(dtype),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-enable-prefix-caching",
    ]
    if vllm_quantization != "none":
        cmd.extend(["--quantization", vllm_quantization])
    if max_model_len is not None:
        cmd.extend(["--max-model-len", str(max_model_len)])
    if gpu_memory_utilization is not None:
        cmd.extend(["--gpu-memory-utilization", str(gpu_memory_utilization)])
    return cmd


def build_vllm_offline_cmd(
    *,
    hf_subdir: str,
    model_key: str,
    expected_dim: int,
    models_dir: Path,
    cache_dir: Path,
    oracle_dir: Path,
    image: str,
    vllm_python: Path | None,
    use_docker: bool,
    dtype: str = "bfloat16",
    vllm_quantization: str = "none",
    max_model_len: int | None = DEFAULT_VLLM_MAX_MODEL_LEN,
    gpu_memory_utilization: float | None = None,
    warmup: int = 1,
    reps: int = 7,
    batch_docs: int = 1,
    container_name: str = "geru-bench-vllm-offline",
) -> list[str]:
    worker_args = [
        "--internal-vllm-offline-worker",
        "--worker-model-dir",
        f"/models/hf_official/{hf_subdir}" if use_docker else str(models_dir / "hf_official" / hf_subdir),
        "--worker-model-key",
        model_key,
        "--worker-oracle-dir",
        "/cache/oracle" if use_docker else str(oracle_dir),
        "--worker-dtype",
        _normalize_vllm_dtype(dtype),
        "--worker-quantization",
        vllm_quantization,
        "--worker-expected-dim",
        str(expected_dim),
        "--worker-warmup",
        str(warmup),
        "--worker-reps",
        str(reps),
        "--worker-batch-docs",
        str(batch_docs),
        "--no-enable-prefix-caching",
    ]
    if max_model_len is not None:
        worker_args.extend(["--worker-max-model-len", str(max_model_len)])
    if gpu_memory_utilization is not None:
        worker_args.extend(["--worker-gpu-memory-utilization", str(gpu_memory_utilization)])

    if use_docker:
        repo_abs = REPO_ROOT.resolve()
        models_abs = models_dir.resolve()
        cache_abs = cache_dir.resolve()
        return [
            "docker",
            "run",
            "--rm",
            "--name",
            container_name,
            "--gpus",
            "all",
            "--ipc=host",
            "--entrypoint",
            "python3",
            "-v",
            f"{repo_abs.as_posix()}:/workspace:ro",
            "-v",
            f"{models_abs.as_posix()}:/models:ro",
            "-v",
            f"{cache_abs.as_posix()}:/cache:ro",
            "-e",
            "HF_HUB_OFFLINE=1",
            "-e",
            "TRANSFORMERS_OFFLINE=1",
            "-e",
            "HF_HOME=/cache/hf",
            image,
            "/workspace/benchmarks/scripts/run_linux_bench.py",
            *worker_args,
        ]

    py_exe = str(vllm_python) if vllm_python is not None else sys.executable
    return [py_exe, str(Path(__file__).resolve()), *worker_args]


def build_onnx_cpu_plan(
    *,
    hf_dir: Path,
    threads: int,
    reps: int,
) -> list[str]:
    return [
        sys.executable,
        str(Path(__file__).resolve()),
        "--internal-ort-worker",
        "--hf-dir",
        str(hf_dir),
        "--threads",
        str(threads),
        "--reps",
        str(reps),
    ]


def _has_flag_pair(cmd: list[str], flag: str, expected_val: str) -> bool:
    for idx in range(len(cmd) - 1):
        if cmd[idx] == flag and cmd[idx + 1] == expected_val:
            return True
    return False


def validate_command_invariants(
    cmds: list[list[str]],
    *,
    models_dir: Path,
    cache_dir: Path,
) -> list[str]:
    """Verify strict protocol invariants on generated Linux benchmark commands."""
    errors: list[str] = []
    models_ro_suffix = ":/models:ro"
    cache_ro_suffix = ":/cache:ro"

    for cmd in cmds:
        if not cmd:
            errors.append("empty command generated")
            continue
        exe_base = Path(cmd[0]).name
        if exe_base in ("llama-bench", "llama-server", "llama-bench.exe", "llama-server.exe"):
            if not _has_flag_pair(cmd, "-fa", "on"):
                errors.append(f"missing '-fa on' on llama.cpp command: {shlex.join(cmd)}")
        if exe_base in ("llama-bench", "llama-bench.exe"):
            if not _has_flag_pair(cmd, "-embd", "1"):
                errors.append(f"missing '-embd 1' on llama-bench command: {shlex.join(cmd)}")
        if exe_base in ("llama-server", "llama-server.exe"):
            if not any(cmd[i] == "-ub" for i in range(len(cmd) - 1)):
                errors.append(f"missing '-ub <n>' on llama-server command: {shlex.join(cmd)}")
        if exe_base == "docker":
            has_models_ro = any(
                cmd[i] == "-v" and cmd[i + 1].endswith(models_ro_suffix)
                for i in range(len(cmd) - 1)
            )
            has_cache_ro = any(
                cmd[i] == "-v" and cmd[i + 1].endswith(cache_ro_suffix)
                for i in range(len(cmd) - 1)
            )
            has_offline = any(
                cmd[i] == "-e" and cmd[i + 1] == "HF_HUB_OFFLINE=1"
                for i in range(len(cmd) - 1)
            )
            if not has_models_ro:
                errors.append(
                    f"docker command missing read-only models mount ({models_dir}:/models:ro): {shlex.join(cmd)}"
                )
            if not has_cache_ro:
                errors.append(
                    f"docker command missing read-only cache mount ({cache_dir}:/cache:ro): {shlex.join(cmd)}"
                )
            if not has_offline:
                errors.append(f"docker command missing HF_HUB_OFFLINE=1: {shlex.join(cmd)}")
        is_vllm_cmd = (
            exe_base in ("vllm", "vllm.exe")
            or "vllm.entrypoints.openai.api_server" in cmd
            or "--internal-vllm-offline-worker" in cmd
            or (_has_flag_pair(cmd, "--runner", "pooling") and any("vllm" in tok.lower() for tok in cmd))
        )
        if is_vllm_cmd and "--no-enable-prefix-caching" not in cmd:
            errors.append(f"vLLM command missing '--no-enable-prefix-caching': {shlex.join(cmd)}")
        if "--fast-per-row" in cmd and "--no-fast-per-row" in cmd:
            errors.append(f"conflicting --fast-per-row and --no-fast-per-row in: {shlex.join(cmd)}")
    return errors


def assemble_commands_for_cell(
    *,
    spec: RuntimeSpec,
    model_key: str,
    model_meta: dict[str, Any],
    models_dir: Path,
    cache_dir: Path,
    llamacpp_dir: Path | None,
    mode: str,
    threads: int,
    warmup: int,
    reps: int,
    batch_docs: int,
    no_fast_per_row: bool,
    tei_gpu_image: str,
    tei_cpu_image: str,
    vllm_image: str,
    dtype: str = "bfloat16",
    vllm_quantization: str = "none",
    tei_max_batch_tokens: int = 8192,
    vllm_max_model_len: int | None = DEFAULT_VLLM_MAX_MODEL_LEN,
    vllm_gpu_memory_utilization: float | None = None,
    geru_bin_dir: Path | None = None,
    quick_parity: bool = False,
    execution_mode: str = "docker",
    tei_bin: Path | None = None,
    vllm_python: Path | None = None,
    oracle_dir: Path | None = None,
) -> list[list[str]]:
    geru_path = models_dir / model_meta["geru_filename"]
    gguf_path = models_dir / model_meta["q8_0_gguf_filename"]
    hf_subdir = model_meta["hf_subdir"]
    hf_dir = models_dir / "hf_official" / hf_subdir
    expected_dim = int(model_meta["hidden_size"])
    resolved_oracle_dir = oracle_dir or resolve_oracle_dir()
    use_docker = spec.is_docker and execution_mode != "native"

    if spec.runtime_id in ("geru_cuda", "geru_cpu"):
        return build_geru_commands(
            geru_path=geru_path,
            mode=mode,
            threads=threads,
            warmup=warmup,
            reps=reps,
            batch_docs=batch_docs,
            no_fast_per_row=no_fast_per_row,
            model_key=model_key,
            geru_bin_dir=geru_bin_dir,
            quick_parity=quick_parity,
        )
    if spec.runtime_id in ("llamacpp_cuda", "llamacpp_cpu"):
        return build_llamacpp_commands(
            gguf_path=gguf_path,
            llamacpp_dir=llamacpp_dir,
            mode=mode,
            threads=threads,
            warmup=warmup,
            reps=reps,
            batch_docs=batch_docs,
        )
    if spec.runtime_id in ("tei_gpu", "tei_cpu"):
        if not use_docker:
            resolved_tei = resolve_tei_bin(tei_bin) or Path("/usr/local/bin/text-embeddings-router")
            return [
                build_tei_native_cmd(
                    hf_dir=hf_dir,
                    tei_bin=resolved_tei,
                    dtype=dtype,
                    max_batch_tokens=tei_max_batch_tokens,
                )
            ]
        img = tei_gpu_image if spec.runtime_id == "tei_gpu" else tei_cpu_image
        return [
            build_tei_docker_cmd(
                hf_subdir=hf_subdir,
                models_dir=models_dir,
                cache_dir=cache_dir,
                image=img,
                mode=mode,
                dtype=dtype,
                max_batch_tokens=tei_max_batch_tokens,
            )
        ]
    if spec.runtime_id == "vllm_gpu":
        if not use_docker:
            resolved_vllm_py = resolve_vllm_python(vllm_python) or Path("/opt/vllm-venv/bin/python")
            return [
                build_vllm_native_serve_cmd(
                    hf_dir=hf_dir,
                    vllm_python=resolved_vllm_py,
                    dtype=dtype,
                    vllm_quantization=vllm_quantization,
                    max_model_len=vllm_max_model_len,
                    gpu_memory_utilization=vllm_gpu_memory_utilization,
                )
            ]
        return [
            build_vllm_docker_cmd(
                hf_subdir=hf_subdir,
                models_dir=models_dir,
                cache_dir=cache_dir,
                image=vllm_image,
                dtype=dtype,
                vllm_quantization=vllm_quantization,
                max_model_len=vllm_max_model_len,
                gpu_memory_utilization=vllm_gpu_memory_utilization,
            )
        ]
    if spec.runtime_id in ("vllm_offline_gpu", "vllm_fp8_offline_gpu"):
        effective_quant = "fp8" if spec.runtime_id == "vllm_fp8_offline_gpu" else vllm_quantization
        resolved_vllm_py = resolve_vllm_python(vllm_python) or Path("/opt/vllm-venv/bin/python")
        return [
            build_vllm_offline_cmd(
                hf_subdir=hf_subdir,
                model_key=model_key,
                expected_dim=expected_dim,
                models_dir=models_dir,
                cache_dir=cache_dir,
                oracle_dir=resolved_oracle_dir,
                image=vllm_image,
                vllm_python=resolved_vllm_py,
                use_docker=use_docker,
                dtype=dtype,
                vllm_quantization=effective_quant,
                max_model_len=vllm_max_model_len,
                gpu_memory_utilization=vllm_gpu_memory_utilization,
                warmup=warmup,
                reps=reps,
                batch_docs=batch_docs,
                container_name=f"geru-bench-{spec.runtime_id.replace('_', '-')}",
            )
        ]
    if spec.runtime_id == "onnx_cpu":
        return [build_onnx_cpu_plan(hf_dir=hf_dir, threads=threads, reps=reps)]
    raise ValueError(f"Unsupported runtime spec: {spec.runtime_id}")


def _fmt_metric(val: float | None, fmt: str = "{:.2f}") -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    return fmt.format(val)


def _detect_linux_cpu_brand() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine() or "Unknown CPU"


def _detect_cuda_gpu_label() -> str | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def build_json_report(
    *,
    mode: str,
    dry_run: bool,
    reps: int,
    warmup: int,
    threads: int,
    batch_docs: int,
    no_fast_per_row: bool,
    host_info: dict[str, Any],
    cells: list[CellMetrics],
    timestamp_utc: str | None = None,
    geru_version: str | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "suite": "geru_linux_benchmark",
        "geru_version": geru_version or detect_geru_version(),
        "timestamp_utc": timestamp_utc or time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "mode": mode,
        "dry_run": dry_run,
        "reps": reps,
        "warmup": warmup,
        "threads": threads,
        "packed_batch_docs": batch_docs,
        "geru_layout": "group128_strict" if no_fast_per_row else "unified_fast_row",
        "host": host_info,
        "cells": [asdict(c) for c in cells],
    }


def _fmt_lat_stats(mean: float | None, std: float | None, p50: float | None) -> str:
    if mean is None or not math.isfinite(mean):
        return "N/A"
    s = f"{mean:.2f}"
    if std is not None and math.isfinite(std):
        s += f" ± {std:.2f}"
    if p50 is not None and math.isfinite(p50):
        s += f" ({p50:.2f})"
    return s


def _fmt_server_infer_pair(inf32: float | None, inf512: float | None) -> str:
    if inf32 is None and inf512 is None:
        return "N/A"
    return f"{_fmt_metric(inf32)} / {_fmt_metric(inf512)}"


def render_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    mode_str = str(report["mode"]).lower()
    mode_upper = mode_str.upper()
    batch_docs = int(report.get("packed_batch_docs", 1))
    batch_label = (
        f"`B={batch_docs} (512t / packed)`"
        if batch_docs > 1
        else "`B=1 only (packed batching deferred)`"
    )
    host = report.get("host") or {}
    exec_mode = host.get("execution_mode", "auto")
    utc_ts = report.get("timestamp_utc") or time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    os_label = host.get("os_label") or f"{platform.system()} {platform.release()} ({host.get('os_machine') or platform.machine()})"
    cpu_label = host.get("cpu_brand") or _detect_linux_cpu_brand()
    gpu_label = host.get("gpu_name")
    dev_label = "CUDA GPU" if mode_str == "gpu" else "CPU"
    quant_label = "INT8 group-128" if report.get("geru_layout") == "group128_strict" else "INT8 per-row"

    lines.append(f"# GERu Linux Benchmark Report ({mode_upper})")
    lines.append("")
    lines.append(f"- **Timestamp:** {utc_ts} | **OS:** {os_label} | **Device:** {dev_label}")
    lines.append(f"- **GERu version:** `{report.get('geru_version', 'unknown')}`")
    hw_line = f"- **CPU:** {cpu_label}"
    if gpu_label:
        hw_line += f" | **GPU:** {gpu_label}"
    lines.append(hw_line)
    meta_parts = [
        f"**GERu Quantization:** {quant_label}",
        f"**Execution:** `{exec_mode}`",
        f"**Reps:** `{report['reps']}`",
        f"**Warmup:** `{report['warmup']}`",
        f"**Threads:** `{report['threads']}`",
        f"**Scope:** {batch_label}",
    ]
    if report.get("dry_run"):
        meta_parts.append("**Dry-Run:** `True`")
    lines.append("- " + " | ".join(meta_parts))
    lines.append("")

    has_vllm = any("vllm" in str(c.get("runtime_id", "")) for c in report.get("cells", [])) or mode_str == "gpu"
    vllm_util = host.get("vllm_gpu_memory_utilization")
    vllm_pool_clause = (
        f"vLLM Peak VRAM reflects its pre-allocated `--gpu-memory-utilization` ({vllm_util}) pool reservation rather than model weights alone. "
        if vllm_util is not None
        else "vLLM Peak VRAM reflects its pre-allocated `--gpu-memory-utilization` pool reservation rather than model weights alone. "
    )
    lines.append(
        "*Methodology notes: 8-bit weights (GERu INT8, llama.cpp Q8_0) are roughly half the size of 16-bit baselines "
        "(TEI FP16, vLLM BF16/FP16). GERu runs in-process via CLI whereas llama-server, TEI, and vLLM Serve run over "
        "local HTTP/1.1 (native or Docker as configured). "
        + (vllm_pool_clause if has_vllm else "")
        + "Native Peak RAM reads Linux `/proc/<pid>/status` `VmHWM` (fallback `VmRSS`) and native Peak VRAM uses "
        "`nvidia-smi` per-PID compute memory; Docker runs use `docker stats` memory usage and GPU memory delta.*"
    )
    lines.append("")

    if batch_docs > 1:
        lines.append(
            f"| Model | Runtime | Interface | Precision | Comparison Tier | `32t` B=1 Mean ± SD (p50 ms) | `512t` B=1 Mean ± SD (p50 ms) | Packed `B={batch_docs}` (ms) | Server GPU Inf p50 (32t / 512t ms) | Cold TTFE (ms) | Peak RAM (MiB) | Peak VRAM (MiB) | Probe Cosine (1 prompt vs BF16) | Status |"
        )
        lines.append(
            "| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
        )
    else:
        lines.append(
            "| Model | Runtime | Interface | Precision | Comparison Tier | `32t` B=1 Mean ± SD (p50 ms) | `512t` B=1 Mean ± SD (p50 ms) | Server GPU Inf p50 (32t / 512t ms) | Cold TTFE (ms) | Peak RAM (MiB) | Peak VRAM (MiB) | Probe Cosine (1 prompt vs BF16) | Status |"
        )
        lines.append(
            "| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
        )
    for cell in report["cells"]:
        s32 = _fmt_lat_stats(
            cell.get("lat_32t_b1_ms"), cell.get("lat_32t_b1_std_ms"), cell.get("lat_32t_b1_p50_ms")
        )
        s512 = _fmt_lat_stats(
            cell.get("lat_512t_b1_ms"), cell.get("lat_512t_b1_std_ms"), cell.get("lat_512t_b1_p50_ms")
        )
        srv_inf = _fmt_server_infer_pair(
            cell.get("server_infer_32t_p50_ms"), cell.get("server_infer_512t_p50_ms")
        )
        ttfe = _fmt_lat_stats(cell.get("cold_ttfe_ms"), cell.get("cold_ttfe_std_ms"), None)
        iface = cell.get("interface_label") or "N/A"
        if batch_docs > 1:
            lines.append(
                f"| {cell['model_display']} | {cell['display_name']} | {iface} | {cell['precision_label']} | "
                f"{cell['comparison_tier']} | {s32} | {s512} | "
                f"{_fmt_metric(cell.get('lat_packed_b16_512t_ms'))} | {srv_inf} | "
                f"{ttfe} | {_fmt_metric(cell.get('peak_host_ram_mib'), '{:.1f}')} | "
                f"{_fmt_metric(cell.get('peak_process_vram_mib'), '{:.1f}')} | "
                f"{_fmt_metric(cell.get('cosine_parity'), '{:.6f}')} | {cell['status']} |"
            )
        else:
            lines.append(
                f"| {cell['model_display']} | {cell['display_name']} | {iface} | {cell['precision_label']} | "
                f"{cell['comparison_tier']} | {s32} | {s512} | {srv_inf} | "
                f"{ttfe} | {_fmt_metric(cell.get('peak_host_ram_mib'), '{:.1f}')} | "
                f"{_fmt_metric(cell.get('peak_process_vram_mib'), '{:.1f}')} | "
                f"{_fmt_metric(cell.get('cosine_parity'), '{:.6f}')} | {cell['status']} |"
            )
    lines.append("")
    lines.append(
        "*Probe Cosine measures 1 probe prompt against the PyTorch BF16 reference as a single-prompt sanity check (not full corpus parity).*"
    )
    lines.append("")
    if batch_docs <= 1:
        lines.append(
            "*Scope note: Evaluated at single-request `B=1` (`32t` & `512t`) matching the current `B=1` pre-release scope; multi-client packed/continuous batching (`B > 1`) is deferred pending CPU/GPU parity implementation.*"
        )
        lines.append("")
    return "\n".join(lines)


def _cosine_f32(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _validate_finite_vector(vec: list[float], source: str) -> list[float]:
    """Ensure every embedding component is finite (catches FP16 NaN/Inf overflows)."""
    for idx, val in enumerate(vec):
        if not math.isfinite(val):
            raise RuntimeError(
                f"Non-finite embedding value ({val!r}) at index {idx} from {source}"
            )
    return vec


def _extract_http_embedding(raw_body: bytes, endpoint: str, expected_dim: int) -> list[float]:
    parsed = json.loads(raw_body.decode("utf-8"))
    if endpoint.endswith("/v1/embeddings"):
        vec = parsed["data"][0]["embedding"]
    else:
        vec = parsed[0]
    if not isinstance(vec, list) or len(vec) != expected_dim:
        actual = len(vec) if isinstance(vec, list) else type(vec).__name__
        raise RuntimeError(
            f"Unexpected embedding payload from {endpoint}: expected {expected_dim}-dim list, got {actual}"
        )
    return _validate_finite_vector([float(x) for x in vec], endpoint)


def _load_probe_and_oracle_ref(
    oracle_dir: Path,
    model_key: str,
    hidden_size: int,
) -> tuple[str, list[float] | None]:
    fallback_text = (
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
        "Query: how much protein should a female eat"
    )
    spec_path = oracle_dir / model_key / "suite_spec.json"
    probe_text = fallback_text
    if spec_path.is_file():
        spec_data = json.loads(spec_path.read_text(encoding="utf-8"))
        texts = spec_data.get("texts") or []
        if texts:
            probe_text = str(texts[0])
    oracle_f32_path = oracle_dir / model_key / "oracle_bf16.f32"
    oracle_vec: list[float] | None = None
    if oracle_f32_path.is_file() and oracle_f32_path.stat().st_size >= hidden_size * 4:
        with open(oracle_f32_path, "rb") as f:
            raw = f.read(hidden_size * 4)
        oracle_vec = list(struct.unpack(f"<{hidden_size}f", raw))
    return probe_text, oracle_vec


def _parse_mem_mib(text: str) -> float | None:
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*([KMG]i?B)", text.strip(), re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit.startswith("k"):
        return val / 1024.0
    if unit.startswith("m"):
        return val
    if unit.startswith("g"):
        return val * 1024.0
    return None


def _collect_descendant_pids(root_pid: int) -> set[int]:
    """Collect `root_pid` and all recursive descendants via `/proc` on Linux."""
    pids: set[int] = {root_pid}
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return pids
    children_by_ppid: dict[int, list[int]] = {}
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            stat_text = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
            rparen = stat_text.rfind(")")
            if rparen < 0:
                continue
            fields = stat_text[rparen + 2 :].split()
            if len(fields) >= 2:
                ppid = int(fields[1])
                children_by_ppid.setdefault(ppid, []).append(pid)
        except Exception:
            continue
    stack = [root_pid]
    while stack:
        cur = stack.pop()
        for child in children_by_ppid.get(cur, []):
            if child not in pids:
                pids.add(child)
                stack.append(child)
    return pids


def _read_proc_status_mib(pid: int) -> float | None:
    """Read peak RSS (`VmHWM`, fallback `VmRSS`) in MiB from `/proc/<pid>/status`."""
    status_path = Path(f"/proc/{pid}/status")
    if not status_path.is_file():
        return None
    try:
        text = status_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None
    vm_hwm: float | None = None
    vm_rss: float | None = None
    for line in text.splitlines():
        if line.startswith("VmHWM:"):
            parts = line.split()
            if len(parts) >= 2:
                vm_hwm = float(parts[1]) / 1024.0
        elif line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2:
                vm_rss = float(parts[1]) / 1024.0
    return vm_hwm if vm_hwm is not None else vm_rss


def _resolve_nvidia_smi_target(gpu_uuid: str | int | None = None) -> str:
    if gpu_uuid is not None and str(gpu_uuid).strip():
        return str(gpu_uuid).strip()
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd and cvd.lower() not in ("all", "void", "none") and "," not in cvd:
        return cvd
    return "0"


def _query_nvidia_smi_compute_apps(gpu_uuid: str | int | None = None) -> list[tuple[int, float]]:
    """Return `(pid, used_memory_mib)` pairs reported by `nvidia-smi` compute-apps for target GPU."""
    target = _resolve_nvidia_smi_target(gpu_uuid)
    try:
        nv = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                target,
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if nv.returncode != 0:
            return []
        apps: list[tuple[int, float]] = []
        for line in nv.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit():
                try:
                    apps.append((int(parts[0]), float(parts[1])))
                except ValueError:
                    continue
        return apps
    except Exception:
        return []


def _sample_process_tree_stats(root_pid: int) -> tuple[float | None, float | None]:
    """Sample host peak RAM (MiB) and GPU VRAM (MiB) for a native Linux process tree."""
    tree_pids = _collect_descendant_pids(root_pid)
    ram_total = 0.0
    ram_seen = False
    for pid in tree_pids:
        mib = _read_proc_status_mib(pid)
        if mib is not None:
            ram_total += mib
            ram_seen = True
    ram_mib: float | None = ram_total if ram_seen else None

    vram_mib: float | None = None
    apps = _query_nvidia_smi_compute_apps()
    if apps:
        matching = [mem for pid, mem in apps if pid in tree_pids]
        if matching:
            vram_mib = sum(matching)
        else:
            vram_mib = max(mem for _, mem in apps)
    return ram_mib, vram_mib


def _sample_docker_stats(container_name: str) -> tuple[float | None, float | None]:
    ram_mib: float | None = None
    vram_mib: float | None = None
    try:
        st = subprocess.run(
            ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", container_name],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if st.returncode == 0 and st.stdout.strip():
            ram_mib = _parse_mem_mib(st.stdout.split("/")[0])
    except Exception:
        pass
    apps = _query_nvidia_smi_compute_apps()
    if apps:
        vram_mib = max(mem for _, mem in apps)
    return ram_mib, vram_mib


def _wait_for_gpu_idle(
    timeout_s: float = 15.0,
    baseline_pids: set[int] | None = None,
    gpu_uuid: str | int | None = None,
) -> None:
    """Wait briefly between live GPU cells so previous compute apps release VRAM cleanly."""
    if shutil.which("nvidia-smi") is None:
        return
    ignore = baseline_pids or set()
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        active = [
            pid
            for pid, _ in _query_nvidia_smi_compute_apps(gpu_uuid=gpu_uuid)
            if pid not in ignore
        ]
        if not active:
            return
        time.sleep(0.5)


def _summarize_samples(samples: list[float]) -> tuple[float, float, float, float, float]:
    mean = statistics.mean(samples)
    std = statistics.stdev(samples) if len(samples) >= 2 else 0.0
    p50 = statistics.median(samples)
    return mean, std, p50, min(samples), max(samples)


_PROMPT_VOCAB = (
    "retrieval",
    "benchmark",
    "vector",
    "embedding",
    "latency",
    "throughput",
    "accuracy",
    "kernel",
    "memory",
    "compute",
    "matrix",
    "tensor",
    "attention",
    "context",
    "passage",
    "query",
    "index",
    "rank",
    "score",
    "document",
    "token",
    "sequence",
    "quantized",
    "layer",
    "norm",
    "cache",
    "bandwidth",
    "warp",
    "scheduler",
    "dispatch",
    "profile",
    "cosine",
)


def _load_prompt_tokenizer(hf_dir: Path | None) -> tuple[Any, Any] | None:
    if hf_dir is None:
        return None
    tok_json = hf_dir / "tokenizer.json"
    if not tok_json.is_file() and not hf_dir.is_dir():
        return None
    if tok_json.is_file():
        try:
            from tokenizers import Tokenizer  # type: ignore

            tok = Tokenizer.from_file(str(tok_json))
            return (
                lambda s: list(tok.encode(s).ids),
                lambda ids: tok.decode(ids, skip_special_tokens=True),
            )
        except Exception:
            pass
    try:
        from transformers import AutoTokenizer  # type: ignore

        tok = AutoTokenizer.from_pretrained(str(hf_dir), local_files_only=True)
        return (
            lambda s: list(tok.encode(s, add_special_tokens=True)),
            lambda ids: tok.decode(ids, skip_special_tokens=True),
        )
    except Exception:
        return None


def _build_exact_token_prompts(
    hf_dir: Path | None,
    target_tokens: int,
    count: int,
) -> tuple[list[str], int | None]:
    """Build `count` unique prompts so every request avoids prefix-cache hits.

    When `tokenizers` or `transformers` can load `hf_dir`, each prompt is tuned
    and verified to tokenize to exact `target_tokens` IDs; otherwise falls back to
    deterministic `target_tokens`-word unique strings (`measured_tokens = None`).
    """
    n_prompts = max(1, count)
    codec = _load_prompt_tokenizer(hf_dir)
    if codec is None:
        prompts: list[str] = []
        seen_fallback: set[str] = set()
        for i in range(n_prompts):
            words = [f"req{i:04d}", f"doc{i * 37 + 11}"]
            for j in range(max(0, target_tokens - len(words))):
                words.append(_PROMPT_VOCAB[(i * 7 + j) % len(_PROMPT_VOCAB)])
            text = " ".join(words)
            if text in seen_fallback:
                text = f"req{i:04d} doc{i * 37 + len(seen_fallback) + 11} " + " ".join(words[2:])
            seen_fallback.add(text)
            prompts.append(text)
        return prompts, None

    encode_fn, decode_fn = codec
    filler_pool: list[int] = []
    for k in range(4):
        filler_pool.extend(encode_fn(" " + " ".join(_PROMPT_VOCAB) + f" s{k}"))
    if not filler_pool:
        filler_pool = [1]

    prompts = []
    seen_texts: set[str] = set()
    seen_ids: set[tuple[int, ...]] = set()
    verified_len: int | None = None
    for i in range(n_prompts):
        calibrated: str | None = None
        last_len = -1
        for attempt in range(32):
            head = f"req{i:04d} doc{i * 37 + attempt * 101 + 11}: "
            body_words = [
                _PROMPT_VOCAB[(i * 13 + j * 3 + attempt) % len(_PROMPT_VOCAB)]
                for j in range(target_tokens * 2 + 16)
            ]
            raw = head + " ".join(body_words)
            ids = encode_fn(raw)
            while len(ids) < target_tokens:
                raw += " " + " ".join(_PROMPT_VOCAB)
                ids = encode_fn(raw)
            cur_ids = ids[:target_tokens]
            text = decode_fn(cur_ids)
            re_ids = encode_fn(text)
            filler_cursor = (i + attempt) % len(filler_pool)
            for _ in range(64):
                if len(re_ids) == target_tokens:
                    break
                if len(re_ids) > target_tokens:
                    cut = max(1, len(re_ids) - target_tokens)
                    cur_ids = cur_ids[:-cut] if len(cur_ids) > cut else cur_ids[:-1]
                else:
                    need = target_tokens - len(re_ids)
                    extra = [filler_pool[(filler_cursor + m) % len(filler_pool)] for m in range(need)]
                    filler_cursor += need
                    cur_ids = re_ids + extra
                text = decode_fn(cur_ids)
                re_ids = encode_fn(text)
            last_len = len(re_ids)
            if last_len == target_tokens and text not in seen_texts and tuple(re_ids) not in seen_ids:
                seen_texts.add(text)
                seen_ids.add(tuple(re_ids))
                calibrated = text
                verified_len = last_len if verified_len is None else verified_len
                break
        if calibrated is None:
            raise RuntimeError(
                f"Failed to build unique exact-{target_tokens}-token prompt at index {i} (last_len={last_len})"
            )
        prompts.append(calibrated)
    return prompts, verified_len


def _parse_tei_infer_times(logs_text: str) -> list[float]:
    """Parse TEI structured `inference_time=\"...\"` spans after stripping ANSI escapes (ms)."""
    clean_text = _ANSI_ESCAPE_RE.sub("", logs_text)
    out_ms: list[float] = []
    for val_str, unit in re.findall(r'inference_time\s*=\s*"([0-9]+(?:\.[0-9]+)?)(µs|us|ms|s)"', clean_text):
        val = float(val_str)
        if unit in ("µs", "us"):
            out_ms.append(val / 1000.0)
        elif unit == "s":
            out_ms.append(val * 1000.0)
        else:
            out_ms.append(val)
    return out_ms


def _measure_http_embeddings_bench(
    *,
    base_url: str,
    endpoint: str,
    model_name: str,
    expected_dim: int,
    t_container_start: float,
    probe_text: str,
    texts_32t: list[str],
    texts_512t: list[str],
    batch_docs: int,
    batch_batches: list[list[str]] | None,
    warmup: int,
    reps: int,
    existing_conn: http.client.HTTPConnection | None = None,
    pre_probe_result: tuple[bytes, float] | None = None,
) -> tuple[
    tuple[float, float, float, float, float],
    tuple[float, float, float, float, float],
    float | None,
    float,
    list[float],
]:
    parsed_url = urlparse(base_url)
    host = parsed_url.hostname or "127.0.0.1"
    port = parsed_url.port or 80
    path_prefix = parsed_url.path.rstrip("/")
    full_path = f"{path_prefix}{endpoint}"

    conn = existing_conn if existing_conn is not None else http.client.HTTPConnection(host, port, timeout=180)
    headers = {
        "Content-Type": "application/json",
        "Connection": "keep-alive",
    }

    def _post(inputs: list[str]) -> tuple[float, bytes]:
        nonlocal conn
        if endpoint.endswith("/v1/embeddings"):
            payload: dict[str, Any] = {"input": inputs, "model": model_name}
        else:
            payload = {"inputs": inputs}
        data = json.dumps(payload).encode("utf-8")

        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                t0 = time.perf_counter()
                conn.request("POST", full_path, body=data, headers=headers)
                resp = conn.getresponse()
                body = resp.read()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status < 200 or resp.status >= 300:
                    raise RuntimeError(
                        f"HTTP {resp.status} from {full_path}: {body.decode('utf-8', errors='replace')[:400]}"
                    )
                return dt_ms, body
            except (http.client.HTTPException, OSError, BrokenPipeError) as exc:
                last_exc = exc
                conn.close()
                conn = http.client.HTTPConnection(host, port, timeout=180)
        raise RuntimeError(f"Persistent HTTP request to {full_path} failed: {last_exc}") from last_exc

    try:
        if pre_probe_result is not None:
            probe_body, cold_ttfe_ms = pre_probe_result
        else:
            _, probe_body = _post([probe_text])
            cold_ttfe_ms = (time.perf_counter() - t_container_start) * 1000.0
        probe_vec = _extract_http_embedding(probe_body, endpoint, expected_dim)

        for w in range(warmup):
            _post([texts_32t[w % len(texts_32t)]])
            _post([texts_512t[w % len(texts_512t)]])

        samples_32: list[float] = []
        for r in range(reps):
            dt, body = _post([texts_32t[(warmup + r) % len(texts_32t)]])
            _extract_http_embedding(body, endpoint, expected_dim)
            samples_32.append(dt)

        samples_512: list[float] = []
        for r in range(reps):
            dt, body = _post([texts_512t[(warmup + r) % len(texts_512t)]])
            _extract_http_embedding(body, endpoint, expected_dim)
            samples_512.append(dt)

        lat_batch: float | None = None
        if batch_docs > 1 and batch_batches:
            for w in range(warmup):
                _post(batch_batches[w % len(batch_batches)])
            batch_samples: list[float] = []
            for r in range(reps):
                dt, _ = _post(batch_batches[(warmup + r) % len(batch_batches)])
                batch_samples.append(dt)
            lat_batch = statistics.mean(batch_samples)

        return (
            _summarize_samples(samples_32),
            _summarize_samples(samples_512),
            lat_batch,
            cold_ttfe_ms,
            probe_vec,
        )
    finally:
        conn.close()


def _build_distinct_batch_sets(
    hf_dir: Path | None,
    batch_docs: int,
    warmup: int,
    reps: int,
) -> list[list[str]] | None:
    """Create distinct per-rep document batches of `batch_docs` x `32t` prompts."""
    if batch_docs <= 1:
        return None
    n_sets = max(1, warmup + reps)
    all_prompts, _ = _build_exact_token_prompts(hf_dir, 32, n_sets * batch_docs)
    return [all_prompts[i * batch_docs : (i + 1) * batch_docs] for i in range(n_sets)]


def _measure_llamacpp_bench_row(
    cmd: list[str], env: dict[str, str]
) -> tuple[float, float | None, float | None, float | None, float | None]:
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=True)
    rows = json.loads(res.stdout)
    if not rows:
        raise RuntimeError(f"llama-bench emitted empty JSON: {res.stderr}")
    row0 = rows[0]
    if "flash_attn" in row0 and not bool(row0["flash_attn"]):
        raise RuntimeError(f"llama-bench reported flash_attn={row0['flash_attn']!r} despite '-fa on': {cmd}")
    if "embeddings" in row0 and not bool(row0["embeddings"]):
        raise RuntimeError(f"llama-bench reported embeddings={row0['embeddings']!r} despite '-embd 1': {cmd}")
    samples_ns = row0.get("samples_ns")
    if isinstance(samples_ns, list) and samples_ns:
        samples_ms = [float(s) / 1e6 for s in samples_ns]
        return _summarize_samples(samples_ms)
    mean_ms = float(row0["avg_ns"]) / 1e6
    std_ms = float(row0["stddev_ns"]) / 1e6 if "stddev_ns" in row0 else None
    return mean_ms, std_ms, None, None, None


def _wrap_geru_cmd_for_container(
    cmd: list[str],
    *,
    geru_docker_image: str | None,
    mode: str,
) -> list[str]:
    if geru_docker_image is None:
        return cmd
    repo_posix = REPO_ROOT.resolve().as_posix()
    repo_cmp = repo_posix.lower() if os.name == "nt" else repo_posix
    mapped_args: list[str] = []
    for tok in cmd:
        tok_posix = tok.replace("\\", "/")
        tok_cmp = tok_posix.lower() if os.name == "nt" else tok_posix
        if tok_cmp == repo_cmp:
            mapped_args.append("/workspace")
        elif tok_cmp.startswith(repo_cmp + "/"):
            mapped_args.append("/workspace/" + tok_posix[len(repo_posix) + 1 :])
        else:
            mapped_args.append(tok_posix if tok_posix.startswith("/workspace/") else tok)
    wrapped = [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{repo_posix}:/workspace",
        "-w",
        "/workspace",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "TRANSFORMERS_OFFLINE=1",
        "-e",
        "GERU_MODELS_DIR=/workspace/benchmarks/models",
        "-e",
        "GERU_ORACLE_DIR=/workspace/benchmarks/.cache/oracle",
        "-e",
        "GERU_LOGS_DIR=/workspace/benchmarks/logs",
    ]
    if mode == "gpu":
        wrapped.extend(["--gpus", "all"])
    wrapped.append(geru_docker_image)
    wrapped.extend(mapped_args)
    return wrapped


def _parse_geru_bench_json_from_stdout(stdout: str) -> dict[str, Any] | None:
    m = re.search(r"JSON Report\s*:\s*(\S+)", stdout)
    if not m:
        return None
    rel = m.group(1).strip()
    p = Path(rel)
    if not p.is_absolute():
        p = REPO_ROOT / rel
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


@contextlib.contextmanager
def _windows_timer_1ms() -> Any:
    """Raise Windows timer resolution to 1 ms around short readiness polling loops."""
    winmm = None
    period_set = False
    if sys.platform == "win32":
        try:
            winmm = ctypes.WinDLL("winmm.dll")
            if winmm.timeBeginPeriod(1) == 0:
                period_set = True
        except Exception:
            winmm = None
    try:
        yield
    finally:
        if period_set and winmm is not None:
            try:
                winmm.timeEndPeriod(1)
            except Exception:
                pass


def _probe_http_server_ready(
    *,
    proc: subprocess.Popen[Any],
    health_url: str,
    timeout_s: int = 300,
    log_path: Path | None = None,
    probe_endpoint: str | None = None,
    probe_body: bytes | None = None,
    return_conn: bool = False,
) -> Any:
    """Poll HTTP server readiness at 1 ms using a persistent keep-alive connection.

    When `probe_endpoint` and `probe_body` are given, sends the embedding POST directly
    once the TCP port accepts connections (skipping an extra `/health` RTT) and returns
    `(conn, body, t_resp_ns, headers)`. Otherwise checks `health_url` on a persistent
    connection and returns `conn` when `return_conn=True` (or `None` after closing).
    """
    parsed = urlparse(health_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    health_path = parsed.path or "/health"
    if parsed.query:
        health_path = f"{health_path}?{parsed.query}"

    conn: http.client.HTTPConnection | None = None
    deadline = time.perf_counter() + timeout_s

    def _close_conn() -> None:
        nonlocal conn
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            conn = None

    with _windows_timer_1ms():
        try:
            while time.perf_counter() < deadline:
                if proc.poll() is not None:
                    tail = ""
                    if log_path is not None and log_path.is_file():
                        tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                    elif proc.stdout is not None:
                        tail = proc.stdout.read()[-1200:]
                    raise RuntimeError(f"Server exited early ({proc.returncode}): {tail}")

                if conn is None:
                    try:
                        cand = http.client.HTTPConnection(host, port, timeout=180.0 if probe_endpoint else 1.0)
                        cand.connect()
                        conn = cand
                    except OSError:
                        try:
                            cand.close()
                        except Exception:
                            pass
                        time.sleep(0.001)
                        continue

                try:
                    if probe_endpoint is not None and probe_body is not None:
                        conn.request(
                            "POST",
                            probe_endpoint,
                            body=probe_body,
                            headers={"Content-Type": "application/json", "Connection": "keep-alive"},
                        )
                        resp = conn.getresponse()
                        body = resp.read()
                        t_resp_ns = time.perf_counter_ns()
                        if 200 <= resp.status < 300:
                            hdrs = {k.lower(): v for k, v in resp.getheaders()}
                            out_conn = conn
                            if not return_conn:
                                _close_conn()
                                out_conn = None
                            else:
                                conn = None
                            return out_conn, body, t_resp_ns, hdrs
                        if resp.status != 503:
                            msg = body.decode("utf-8", errors="replace")[:400]
                            if "out of memory" in msg.lower() or "outofmemory" in msg.lower():
                                raise MemoryError(msg)
                        _close_conn()
                        time.sleep(0.001)
                    else:
                        conn.request("GET", health_path, headers={"Connection": "keep-alive"})
                        resp = conn.getresponse()
                        _ = resp.read()
                        if resp.status == 200:
                            out_conn = conn
                            if not return_conn:
                                _close_conn()
                                return None
                            conn = None
                            return out_conn
                        _close_conn()
                        time.sleep(0.001)
                except MemoryError:
                    _close_conn()
                    raise
                except Exception:
                    _close_conn()
                    time.sleep(0.001)
        except Exception:
            _close_conn()
            raise
    _close_conn()
    raise TimeoutError(f"Timed out waiting for server readiness at {health_url}")


def _run_llamacpp_server_telemetry_probe(
    *,
    server_cmd: list[str],
    env: dict[str, str],
    probe_text: str,
    expected_dim: int,
    hf_dir: Path | None,
    batch_docs: int,
    warmup: int,
    reps: int,
) -> tuple[float, list[float], float | None, float | None, float | None]:
    """Run a clean `llama-server` telemetry probe for TTFE, RAM/VRAM, cosine, and optional B>1 batching."""
    port = server_cmd[server_cmd.index("--port") + 1]
    model_id = server_cmd[server_cmd.index("-m") + 1]
    probe_bytes = json.dumps({"input": [probe_text], "model": model_id}).encode("utf-8")
    batches = _build_distinct_batch_sets(hf_dir, batch_docs, warmup, reps) or [] if batch_docs > 1 else []
    with tempfile.NamedTemporaryFile(mode="w+", encoding="utf-8", delete=False) as tf:
        log_path = Path(tf.name)
    proc: subprocess.Popen[Any] | None = None
    conn: http.client.HTTPConnection | None = None
    try:
        with open(log_path, "w", encoding="utf-8") as log_f:
            t_start_ns = time.perf_counter_ns()
            proc = subprocess.Popen(
                server_cmd,
                cwd=str(REPO_ROOT),
                env=env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                text=True,
            )
            conn, probe_body, t_resp_ns, _hdrs = _probe_http_server_ready(
                proc=proc,
                health_url=f"http://127.0.0.1:{port}/health",
                timeout_s=180,
                log_path=log_path,
                probe_endpoint="/v1/embeddings",
                probe_body=probe_bytes,
                return_conn=(batch_docs > 1),
            )
            cold_ttfe_ms = (t_resp_ns - t_start_ns) / 1_000_000.0
            probe_vec = _extract_http_embedding(probe_body, "/v1/embeddings", expected_dim)

            headers = {"Content-Type": "application/json", "Connection": "keep-alive"}

            def _post(inputs: list[str]) -> tuple[float, bytes]:
                assert conn is not None
                data = json.dumps({"input": inputs, "model": model_id}).encode("utf-8")
                t0 = time.perf_counter()
                conn.request("POST", "/v1/embeddings", body=data, headers=headers)
                resp = conn.getresponse()
                body = resp.read()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status < 200 or resp.status >= 300:
                    raise RuntimeError(
                        f"llama-server HTTP {resp.status}: {body.decode('utf-8', errors='replace')[:400]}"
                    )
                return dt_ms, body

            lat_batch: float | None = None
            if batch_docs > 1 and conn is not None and batches:
                for w in range(warmup):
                    _post(batches[w % len(batches)])
                lat_batch = statistics.mean(
                    _post(batches[(warmup + r) % len(batches)])[0] for r in range(reps)
                )
            ram_mib, vram_mib = _sample_process_tree_stats(proc.pid)
            return cold_ttfe_ms, probe_vec, ram_mib, vram_mib, lat_batch
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        log_path.unlink(missing_ok=True)


def _encode_exact_token_ids(
    texts: list[str],
    target_len: int,
    hf_tok: Any,
    pad_seed_offset: int = 0,
) -> list[list[int]]:
    """Encode unique strings into exact `target_len`-token ID lists preserving trailing EOS if present."""
    if hf_tok is None or not hasattr(hf_tok, "encode"):
        raise RuntimeError("Tokenizer does not expose .encode()")
    special_ids = set(getattr(hf_tok, "all_special_ids", []) or [])
    filler_pool: list[int] = []
    for k in range(8):
        toks = [tid for tid in hf_tok.encode(f" { _PROMPT_VOCAB[k % len(_PROMPT_VOCAB)] } {k}") if tid not in special_ids]
        filler_pool.extend(toks)
    if not filler_pool:
        filler_pool = [1]

    out: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for idx, text in enumerate(texts):
        ids = list(hf_tok.encode(text))
        trailing = ids[-1] if (ids and ids[-1] in special_ids) else None
        if len(ids) > target_len:
            if trailing is not None and target_len >= 2:
                ids = ids[: target_len - 1] + [trailing]
            else:
                ids = ids[:target_len]
        elif len(ids) < target_len:
            body = ids[:-1] if trailing is not None else list(ids)
            need = target_len - len(ids)
            cursor = (idx + pad_seed_offset) % len(filler_pool)
            extra = [filler_pool[(cursor + m) % len(filler_pool)] for m in range(need)]
            body.extend(extra)
            if trailing is not None:
                body.append(trailing)
            ids = body

        # Guarantee strict uniqueness per repetition to eliminate prefix/batch collisions.
        if tuple(ids) in seen and target_len >= 2:
            alt_pos = 1 if (ids[0] in special_ids and target_len >= 3) else 0
            ids[alt_pos] = filler_pool[(idx + pad_seed_offset + len(seen)) % len(filler_pool)]
        assert len(ids) == target_len, f"Expected {target_len} tokens, got {len(ids)}"
        seen.add(tuple(ids))
        out.append(ids)
    return out


def run_vllm_offline_worker(args: argparse.Namespace) -> int:
    """Self-contained vLLM offline `LLM.embed()` benchmark executed inside Docker or native Python."""
    if args.no_enable_prefix_caching is not True:
        raise RuntimeError("--internal-vllm-offline-worker requires --no-enable-prefix-caching")

    t_start = time.perf_counter()
    model_dir = Path(args.worker_model_dir)
    oracle_dir = Path(args.worker_oracle_dir)
    probe_text, _ = _load_probe_and_oracle_ref(
        oracle_dir, args.worker_model_key, int(args.worker_expected_dim)
    )

    from vllm import LLM  # type: ignore
    import vllm as vllm_pkg  # type: ignore

    llm_kwargs: dict[str, Any] = {
        "model": str(model_dir),
        "dtype": args.worker_dtype,
        "enable_prefix_caching": False,
    }
    if args.worker_quantization and args.worker_quantization != "none":
        llm_kwargs["quantization"] = args.worker_quantization
    if args.worker_max_model_len is not None:
        llm_kwargs["max_model_len"] = int(args.worker_max_model_len)
    if args.worker_gpu_memory_utilization is not None:
        llm_kwargs["gpu_memory_utilization"] = float(args.worker_gpu_memory_utilization)

    try:
        llm = LLM(runner="pooling", convert="embed", **llm_kwargs)
    except TypeError:
        llm = LLM(task="embed", **llm_kwargs)

    probe_out = llm.embed([probe_text], use_tqdm=False)
    cold_ttfe_ms = (time.perf_counter() - t_start) * 1000.0
    probe_vec = _validate_finite_vector(
        [float(x) for x in probe_out[0].outputs.embedding],
        f"vLLM offline ({args.worker_model_key})",
    )
    if len(probe_vec) != int(args.worker_expected_dim):
        raise RuntimeError(
            f"Expected {args.worker_expected_dim}-dim embedding from vLLM offline, got {len(probe_vec)}"
        )

    n_single = max(1, args.worker_warmup + args.worker_reps)
    t32, tok32 = _build_exact_token_prompts(model_dir, 32, n_single)
    t512, tok512 = _build_exact_token_prompts(model_dir, 512, n_single)

    hf_tok = None
    try:
        hf_tok = llm.get_tokenizer()
    except Exception:
        hf_tok = None

    ids_32: list[list[int]] | None = None
    ids_512: list[list[int]] | None = None
    prompt_mode = "text"
    if hf_tok is not None:
        try:
            cand_32 = _encode_exact_token_ids(t32, 32, hf_tok, pad_seed_offset=1)
            cand_512 = _encode_exact_token_ids(t512, 512, hf_tok, pad_seed_offset=17)
            _ = llm.embed([{"prompt_token_ids": cand_32[0]}], use_tqdm=False)
            ids_32 = cand_32
            ids_512 = cand_512
            tok32 = 32
            tok512 = 512
            prompt_mode = "token_ids"
        except (TypeError, ValueError, Exception):
            ids_32 = None
            ids_512 = None
            prompt_mode = "text"

    def _item32(idx: int) -> Any:
        if ids_32 is not None:
            return {"prompt_token_ids": ids_32[idx % len(ids_32)]}
        return t32[idx % len(t32)]

    def _item512(idx: int) -> Any:
        if ids_512 is not None:
            return {"prompt_token_ids": ids_512[idx % len(ids_512)]}
        return t512[idx % len(t512)]

    for w in range(args.worker_warmup):
        llm.embed([_item32(w)], use_tqdm=False)
        llm.embed([_item512(w)], use_tqdm=False)

    samples_32: list[float] = []
    for r in range(args.worker_reps):
        t0 = time.perf_counter()
        out = llm.embed([_item32(args.worker_warmup + r)], use_tqdm=False)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        _validate_finite_vector([float(x) for x in out[0].outputs.embedding], "vLLM offline 32t")
        samples_32.append(dt_ms)

    samples_512: list[float] = []
    for r in range(args.worker_reps):
        t0 = time.perf_counter()
        out = llm.embed([_item512(args.worker_warmup + r)], use_tqdm=False)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        _validate_finite_vector([float(x) for x in out[0].outputs.embedding], "vLLM offline 512t")
        samples_512.append(dt_ms)

    lat_batch: float | None = None
    if args.worker_batch_docs > 1:
        batches = _build_distinct_batch_sets(
            model_dir, args.worker_batch_docs, args.worker_warmup, args.worker_reps
        ) or []
        batch_inputs: list[list[Any]] = []
        if prompt_mode == "token_ids" and hf_tok is not None:
            flat_texts = [doc for grp in batches for doc in grp]
            flat_ids = _encode_exact_token_ids(flat_texts, 32, hf_tok, pad_seed_offset=97)
            k = 0
            for grp in batches:
                batch_inputs.append(
                    [{"prompt_token_ids": flat_ids[k + j]} for j in range(len(grp))]
                )
                k += len(grp)
        else:
            batch_inputs = [list(grp) for grp in batches]

        for w in range(args.worker_warmup):
            llm.embed(batch_inputs[w % len(batch_inputs)], use_tqdm=False)
        b_samples: list[float] = []
        for r in range(args.worker_reps):
            t0 = time.perf_counter()
            llm.embed(batch_inputs[(args.worker_warmup + r) % len(batch_inputs)], use_tqdm=False)
            b_samples.append((time.perf_counter() - t0) * 1000.0)
        lat_batch = statistics.mean(b_samples)

    ram_mib, vram_mib = _sample_process_tree_stats(os.getpid())
    if vram_mib is None:
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                res_bytes = int(torch.cuda.max_memory_reserved())
                if res_bytes > 0:
                    vram_mib = res_bytes / (1024.0 * 1024.0)
        except Exception:
            pass
    payload = {
        "stat32": list(_summarize_samples(samples_32)),
        "stat512": list(_summarize_samples(samples_512)),
        "lat_batch": lat_batch,
        "cold_ttfe_ms": cold_ttfe_ms,
        "probe_vec": probe_vec,
        "peak_host_ram_mib": ram_mib,
        "peak_process_vram_mib": vram_mib,
        "prompt_tokens_32t": tok32,
        "prompt_tokens_512t": tok512,
        "prompt_mode": prompt_mode,
        "vllm_version": getattr(vllm_pkg, "__version__", "unknown"),
    }
    print(f"{_VLLM_OFFLINE_RESULT_PREFIX}{json.dumps(payload)}", flush=True)
    return 0


def _execute_cell_live(
    *,
    spec: RuntimeSpec,
    model_key: str,
    model_meta: dict[str, Any],
    cell: CellMetrics,
    env: dict[str, str],
    reps: int,
    warmup: int,
    batch_docs: int,
    mode: str,
    oracle_dir: Path,
    geru_docker_image: str | None,
    geru_probe_vecs: dict[str, list[float]],
    llamacpp_dir: Path | None,
) -> None:
    if (
        spec.runtime_id in ("geru_cuda", "geru_cpu", "llamacpp_cuda", "llamacpp_cpu")
        and sys.platform != "linux"
        and geru_docker_image is None
        and not Path(cell.commands[0][0]).is_file()
    ):
        raise RuntimeError(
            "Live execution of native Linux binaries requires Linux or --geru-docker-image; "
            "use --validate-args or --docker-dry-run on non-Linux hosts."
        )
    if not spec.is_docker and spec.runtime_id in ("tei_gpu", "tei_cpu", "vllm_gpu", "vllm_offline_gpu", "vllm_fp8_offline_gpu") and sys.platform != "linux":
        raise RuntimeError(
            f"Native execution mode for '{spec.runtime_id}' requires Linux; use --execution-mode docker on {sys.platform}."
        )

    hidden_size = int(model_meta["hidden_size"])
    probe_text, oracle_vec = _load_probe_and_oracle_ref(oracle_dir, model_key, hidden_size)

    if spec.runtime_id in ("geru_cuda", "geru_cpu"):
        ram_samples: list[float] = []
        vram_samples: list[float] = []
        bench_cmds = [c for c in cell.commands if not Path(c[0]).name.startswith("geru-parity")]
        parity_cmds = [c for c in cell.commands if Path(c[0]).name.startswith("geru-parity")]
        for cmd in bench_cmds:
            run_cmd = _wrap_geru_cmd_for_container(cmd, geru_docker_image=geru_docker_image, mode=mode)
            res = subprocess.run(
                run_cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=True
            )
            is_cold = _has_flag_pair(cmd, "--mode", "cold")
            is_batch = "--batch-docs" in cmd
            rep = _parse_geru_bench_json_from_stdout(res.stdout)
            if rep:
                for row in rep.get("matrix_results", []):
                    tok = int(row.get("tokens", 0))
                    mean_ms = float(row.get("latency_mean_ms", 0.0))
                    std_ms = float(row["latency_std_ms"]) if "latency_std_ms" in row else None
                    p50_ms = float(row["latency_p50_ms"]) if "latency_p50_ms" in row else None
                    min_ms = float(row["latency_min_ms"]) if "latency_min_ms" in row else None
                    max_ms = float(row["latency_max_ms"]) if "latency_max_ms" in row else None
                    ws = float(row.get("peak_working_set_mib", 0.0))
                    vr = float(row.get("peak_vram_mib", 0.0))
                    if ws > 0.0:
                        ram_samples.append(ws)
                    if vr > 0.0:
                        vram_samples.append(vr)
                    if is_cold:
                        cell.cold_ttfe_ms = float(row.get("ttfe_ms", mean_ms))
                        cell.cold_ttfe_std_ms = float(row["ttfe_std_ms"]) if "ttfe_std_ms" in row else None
                    elif is_batch and tok == 512:
                        cell.lat_packed_b16_512t_ms = mean_ms
                    elif not is_batch and tok == 32:
                        cell.lat_32t_b1_ms = mean_ms
                        cell.lat_32t_b1_std_ms = std_ms
                        cell.lat_32t_b1_p50_ms = p50_ms
                        cell.lat_32t_b1_min_ms = min_ms
                        cell.lat_32t_b1_max_ms = max_ms
                    elif not is_batch and tok == 512:
                        cell.lat_512t_b1_ms = mean_ms
                        cell.lat_512t_b1_std_ms = std_ms
                        cell.lat_512t_b1_p50_ms = p50_ms
                        cell.lat_512t_b1_min_ms = min_ms
                        cell.lat_512t_b1_max_ms = max_ms

        if ram_samples:
            cell.peak_host_ram_mib = max(ram_samples)
        if vram_samples:
            cell.peak_process_vram_mib = max(vram_samples)

        dump_root = REPO_ROOT / "target" / f"linux_bench_dump_{os.getpid()}"
        try:
            parity_cmd = list(parity_cmds[0]) + ["--dump-dir", str(dump_root)]
            run_parity_cmd = _wrap_geru_cmd_for_container(
                parity_cmd, geru_docker_image=geru_docker_image, mode=mode
            )
            parity_res = subprocess.run(
                run_parity_cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True
            )
            m_cos = re.search(r"Cosine \(End-to-End\)\s*:\s*Mean=([0-9.]+)", parity_res.stdout) or re.search(
                r"Cosine \(Locked,[^)]*\)\s*:\s*Mean=([0-9.]+)", parity_res.stdout
            )
            if m_cos:
                cell.cosine_parity = float(m_cos.group(1))
            f32_files = list((dump_root / model_key).glob("*_e2e.f32")) if (dump_root / model_key).is_dir() else []
            if f32_files and f32_files[0].stat().st_size >= hidden_size * 4:
                with open(f32_files[0], "rb") as f:
                    raw = f.read(hidden_size * 4)
                geru_probe_vecs[model_key] = list(struct.unpack(f"<{hidden_size}f", raw))
            cell.status = "executed" if parity_res.returncode == 0 else "parity_failed"
        finally:
            if dump_root.exists():
                shutil.rmtree(dump_root, ignore_errors=True)
        return

    if spec.runtime_id in ("llamacpp_cuda", "llamacpp_cpu"):
        bench_32_cmd, bench_512_cmd = cell.commands[0], cell.commands[1]
        if Path(bench_32_cmd[0]).is_file():
            m32, s32, p32, min32, max32 = _measure_llamacpp_bench_row(bench_32_cmd, env)
            m512, s512, p512, min512, max512 = _measure_llamacpp_bench_row(bench_512_cmd, env)
            cell.lat_32t_b1_ms = m32
            cell.lat_32t_b1_std_ms = s32
            cell.lat_32t_b1_p50_ms = p32
            cell.lat_32t_b1_min_ms = min32
            cell.lat_32t_b1_max_ms = max32
            cell.lat_512t_b1_ms = m512
            cell.lat_512t_b1_std_ms = s512
            cell.lat_512t_b1_p50_ms = p512
            cell.lat_512t_b1_min_ms = min512
            cell.lat_512t_b1_max_ms = max512

            server_bin = resolve_llamacpp_bin("llama-server", llamacpp_dir, mode)
            if len(cell.commands) >= 3:
                srv_cmd = cell.commands[2]
            else:
                gguf_path = Path(bench_32_cmd[bench_32_cmd.index("-m") + 1])
                threads_val = int(bench_32_cmd[bench_32_cmd.index("-t") + 1])
                srv_cmd = build_llamacpp_server_cmd(
                    gguf_path=gguf_path,
                    server_bin=server_bin,
                    mode=mode,
                    threads=threads_val,
                    batch_docs=batch_docs,
                    port=18080,
                )
            if Path(srv_cmd[0]).is_file():
                hf_dir = resolve_models_dir() / "hf_official" / model_meta["hf_subdir"]
                cold_ttfe_ms, probe_vec, ram_mib, vram_mib, lat_batch = _run_llamacpp_server_telemetry_probe(
                    server_cmd=srv_cmd,
                    env=env,
                    probe_text=probe_text,
                    expected_dim=hidden_size,
                    hf_dir=hf_dir,
                    batch_docs=batch_docs,
                    warmup=warmup,
                    reps=reps,
                )
                cell.cold_ttfe_ms = cold_ttfe_ms
                cell.peak_host_ram_mib = ram_mib
                cell.peak_process_vram_mib = vram_mib
                if lat_batch is not None:
                    cell.lat_packed_b16_512t_ms = lat_batch
                ref_vec = oracle_vec if oracle_vec is not None else geru_probe_vecs.get(model_key)
                if ref_vec is not None:
                    cell.cosine_parity = _cosine_f32(probe_vec, ref_vec)
                    cell.cosine_reference_label = "BF16 Oracle" if oracle_vec is not None else "GERu"
            cell.status = "executed"
        else:
            cell.status = "skipped_missing_binary"
        return

    if spec.runtime_id in ("vllm_offline_gpu", "vllm_fp8_offline_gpu"):
        offline_cmd = cell.commands[0]
        container_name: str | None = None
        if spec.is_docker:
            container_name = offline_cmd[offline_cmd.index("--name") + 1]
            subprocess.run(["docker", "rm", "-f", container_name], capture_output=True)
        try:
            res = subprocess.run(
                offline_cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=True
            )
            payload: dict[str, Any] | None = None
            for line in res.stdout.splitlines():
                if line.startswith(_VLLM_OFFLINE_RESULT_PREFIX):
                    payload = json.loads(line[len(_VLLM_OFFLINE_RESULT_PREFIX) :])
                    break
            if payload is None:
                raise RuntimeError(
                    f"Offline vLLM worker produced no result line.\nSTDOUT:\n{res.stdout[-1000:]}\nSTDERR:\n{res.stderr[-1000:]}"
                )
            stat32 = tuple(float(x) for x in payload["stat32"])
            stat512 = tuple(float(x) for x in payload["stat512"])
            cell.lat_32t_b1_ms, cell.lat_32t_b1_std_ms, cell.lat_32t_b1_p50_ms, cell.lat_32t_b1_min_ms, cell.lat_32t_b1_max_ms = stat32
            cell.lat_512t_b1_ms, cell.lat_512t_b1_std_ms, cell.lat_512t_b1_p50_ms, cell.lat_512t_b1_min_ms, cell.lat_512t_b1_max_ms = stat512
            cell.lat_packed_b16_512t_ms = payload.get("lat_batch")
            cell.cold_ttfe_ms = float(payload["cold_ttfe_ms"])
            cell.peak_host_ram_mib = payload.get("peak_host_ram_mib")
            cell.peak_process_vram_mib = payload.get("peak_process_vram_mib")
            cell.prompt_tokens_32t = payload.get("prompt_tokens_32t")
            cell.prompt_tokens_512t = payload.get("prompt_tokens_512t")
            probe_vec = _validate_finite_vector(
                [float(x) for x in payload["probe_vec"]],
                spec.runtime_id,
            )
            ref_vec = oracle_vec if oracle_vec is not None else geru_probe_vecs.get(model_key)
            if ref_vec is not None:
                cell.cosine_parity = _cosine_f32(probe_vec, ref_vec)
                cell.cosine_reference_label = "BF16 Oracle" if oracle_vec is not None else "GERu"
            cell.status = "executed"
        finally:
            if container_name is not None:
                subprocess.run(["docker", "rm", "-f", container_name], capture_output=True)
        return

    if spec.runtime_id in ("tei_gpu", "tei_cpu", "vllm_gpu"):
        srv_cmd = cell.commands[0]
        container_name: str | None = None
        if spec.is_docker:
            container_name = srv_cmd[srv_cmd.index("--name") + 1]
            subprocess.run(["docker", "rm", "-f", container_name], capture_output=True)
        port = "18081" if "tei" in spec.runtime_id else "18082"
        endpoint = "/embed" if "tei" in spec.runtime_id else "/v1/embeddings"
        model_id = (
            f"/models/hf_official/{model_meta['hf_subdir']}"
            if spec.is_docker
            else str(resolve_models_dir() / "hf_official" / model_meta["hf_subdir"])
        )
        models_dir = resolve_models_dir()
        hf_dir = models_dir / "hf_official" / model_meta["hf_subdir"]
        n_prompts = max(1, warmup + reps)
        t32, tok32 = _build_exact_token_prompts(hf_dir, 32, n_prompts)
        t512, tok512 = _build_exact_token_prompts(hf_dir, 512, n_prompts)
        cell.prompt_tokens_32t = tok32
        cell.prompt_tokens_512t = tok512
        b_batches = _build_distinct_batch_sets(hf_dir, batch_docs, warmup, reps)
        probe_payload = (
            {"input": [probe_text], "model": model_id}
            if endpoint.endswith("/v1/embeddings")
            else {"inputs": [probe_text]}
        )
        probe_bytes = json.dumps(probe_payload).encode("utf-8")
        with tempfile.NamedTemporaryFile(mode="w+", encoding="utf-8", delete=False) as tf:
            log_path = Path(tf.name)
        proc: subprocess.Popen[Any] | None = None
        try:
            with open(log_path, "w", encoding="utf-8") as log_f:
                t_start_ns = time.perf_counter_ns()
                proc = subprocess.Popen(
                    srv_cmd,
                    cwd=str(REPO_ROOT),
                    env=env,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                ready_conn, probe_body, t_resp_ns, _hdrs = _probe_http_server_ready(
                    proc=proc,
                    health_url=f"http://127.0.0.1:{port}/health",
                    timeout_s=300,
                    log_path=log_path,
                    probe_endpoint=endpoint,
                    probe_body=probe_bytes,
                    return_conn=True,
                )
                cold_ttfe_ms_pre = (t_resp_ns - t_start_ns) / 1_000_000.0
                stat32, stat512, lat_batch, cold_ttfe_ms, probe_vec = _measure_http_embeddings_bench(
                    base_url=f"http://127.0.0.1:{port}",
                    endpoint=endpoint,
                    model_name=model_id,
                    expected_dim=hidden_size,
                    t_container_start=t_start_ns / 1_000_000_000.0,
                    probe_text=probe_text,
                    texts_32t=t32,
                    texts_512t=t512,
                    batch_docs=batch_docs,
                    batch_batches=b_batches,
                    warmup=warmup,
                    reps=reps,
                    existing_conn=ready_conn,
                    pre_probe_result=(probe_body, cold_ttfe_ms_pre),
                )
                cell.cold_ttfe_ms = cold_ttfe_ms
                cell.lat_32t_b1_ms, cell.lat_32t_b1_std_ms, cell.lat_32t_b1_p50_ms, cell.lat_32t_b1_min_ms, cell.lat_32t_b1_max_ms = stat32
                cell.lat_512t_b1_ms, cell.lat_512t_b1_std_ms, cell.lat_512t_b1_p50_ms, cell.lat_512t_b1_min_ms, cell.lat_512t_b1_max_ms = stat512
                cell.lat_packed_b16_512t_ms = lat_batch
                if "tei" in spec.runtime_id:
                    log_f.flush()
                    time.sleep(0.1)
                    log_text = log_path.read_text(encoding="utf-8", errors="replace")
                    if not log_text.strip() and container_name is not None:
                        logs_res = subprocess.run(
                            ["docker", "logs", container_name], capture_output=True, text=True, timeout=15
                        )
                        log_text = (logs_res.stdout or "") + "\n" + (logs_res.stderr or "")
                    inf_ms = _parse_tei_infer_times(log_text)
                    if len(inf_ms) >= 1 + (2 * warmup) + (2 * reps):
                        start_idx = 1 + (2 * warmup)
                        inf_32 = inf_ms[start_idx : start_idx + reps]
                        inf_512 = inf_ms[start_idx + reps : start_idx + 2 * reps]
                        if inf_32:
                            cell.server_infer_32t_p50_ms = statistics.median(inf_32)
                        if inf_512:
                            cell.server_infer_512t_p50_ms = statistics.median(inf_512)
                if container_name is not None:
                    ram_mib, vram_mib = _sample_docker_stats(container_name)
                else:
                    ram_mib, vram_mib = _sample_process_tree_stats(proc.pid)
                cell.peak_host_ram_mib = ram_mib
                cell.peak_process_vram_mib = vram_mib
                ref_vec = oracle_vec if oracle_vec is not None else geru_probe_vecs.get(model_key)
                if ref_vec is not None:
                    cell.cosine_parity = _cosine_f32(probe_vec, ref_vec)
                    cell.cosine_reference_label = "BF16 Oracle" if oracle_vec is not None else "GERu"
                cell.status = "executed"
        finally:
            if container_name is not None:
                subprocess.run(["docker", "rm", "-f", container_name], capture_output=True)
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            log_path.unlink(missing_ok=True)
        return

    cell.status = "skipped"


def _filter_runtime_specs(
    specs: list[RuntimeSpec],
    runtimes_arg: str,
    *,
    mode: str,
    execution_mode: str,
) -> list[RuntimeSpec]:
    known_map = {s.runtime_id: s for s in specs}
    if mode == "gpu" and "vllm_fp8_offline_gpu" not in known_map:
        known_map["vllm_fp8_offline_gpu"] = _vllm_fp8_offline_spec(
            is_docker=(execution_mode != "native")
        )
    if runtimes_arg.strip().lower() == "all":
        return specs
    wanted = [r.strip() for r in runtimes_arg.split(",") if r.strip()]
    unknown = [r for r in wanted if r not in known_map]
    if unknown:
        raise ValueError(f"Unknown runtime(s) {unknown}; valid for this mode: {sorted(known_map.keys())}")
    return [known_map[r] for r in wanted]


def _run_keepalive_mock_http_self_test() -> None:
    """Exercise `_measure_http_embeddings_bench` end-to-end with HTTP/1.1 Keep-Alive."""
    conn_count = 0
    conn_lock = threading.Lock()

    class KeepAliveHTTPServer(ThreadingHTTPServer):
        def process_request(self, request: Any, client_address: Any) -> None:
            nonlocal conn_count
            with conn_lock:
                conn_count += 1
            super().process_request(request, client_address)

    class MockEmbeddingHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            _ = (format, args)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            if self.path == "/embed":
                n = len(body["inputs"])
                resp_obj: Any = [[0.25, 0.5, 0.75, 0.5] for _ in range(n)]
            elif self.path == "/v1/embeddings":
                n = len(body["input"])
                resp_obj = {
                    "data": [
                        {"index": idx, "embedding": [0.25, 0.5, 0.75, 0.5]}
                        for idx in range(n)
                    ]
                }
            else:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            out = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(out)

    server = KeepAliveHTTPServer(("127.0.0.1", 0), MockEmbeddingHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for endpoint in ("/embed", "/v1/embeddings"):
            conn_count = 0
            stat32, stat512, lat_batch, cold_ms, probe_vec = _measure_http_embeddings_bench(
                base_url=f"http://127.0.0.1:{port}",
                endpoint=endpoint,
                model_name="mock-model",
                expected_dim=4,
                t_container_start=time.perf_counter(),
                probe_text="probe text",
                texts_32t=["a", "b", "c"],
                texts_512t=["x", "y", "z"],
                batch_docs=2,
                batch_batches=[["b0", "b1"], ["b2", "b3"], ["b4", "b5"]],
                warmup=1,
                reps=2,
            )
            assert conn_count == 1, f"Expected persistent Keep-Alive reuse (1 TCP conn), got {conn_count}"
            assert stat32[0] >= 0.0 and stat512[0] >= 0.0 and lat_batch is not None and cold_ms >= 0.0
            assert abs(_cosine_f32(probe_vec, [0.25, 0.5, 0.75, 0.5]) - 1.0) < 1e-6

        # Also verify direct POST probe + connection reuse skips /health RTT and keeps 1 TCP connection
        conn_count = 0
        t_start_ns = time.perf_counter_ns()
        dummy_proc = type("_DummyProc", (), {"poll": lambda self: None})()
        p_body = json.dumps({"inputs": ["probe text"]}).encode("utf-8")
        r_conn, r_body, t_resp_ns, _ = _probe_http_server_ready(
            proc=dummy_proc,  # type: ignore[arg-type]
            health_url=f"http://127.0.0.1:{port}/health",
            timeout_s=5,
            probe_endpoint="/embed",
            probe_body=p_body,
            return_conn=True,
        )
        stat32, stat512, lat_batch, cold_ms, probe_vec = _measure_http_embeddings_bench(
            base_url=f"http://127.0.0.1:{port}",
            endpoint="/embed",
            model_name="mock-model",
            expected_dim=4,
            t_container_start=t_start_ns / 1_000_000_000.0,
            probe_text="probe text",
            texts_32t=["a", "b", "c"],
            texts_512t=["x", "y", "z"],
            batch_docs=2,
            batch_batches=[["b0", "b1"], ["b2", "b3"], ["b4", "b5"]],
            warmup=1,
            reps=2,
            existing_conn=r_conn,
            pre_probe_result=(r_body, (t_resp_ns - t_start_ns) / 1_000_000.0),
        )
        assert conn_count == 1, f"Expected 1 TCP conn for direct probe+reuse, got {conn_count}"
        assert cold_ms >= 0.0 and stat32[0] >= 0.0 and stat512[0] >= 0.0 and lat_batch is not None
        assert abs(_cosine_f32(probe_vec, [0.25, 0.5, 0.75, 0.5]) - 1.0) < 1e-6
    finally:
        server.shutdown()
        server.server_close()


def run_validate_args_self_test() -> int:
    """Offline self-test verifying 3-model Docker/Native CLI parsing, Keep-Alive, ANSI parsing, and schemas."""
    with tempfile.TemporaryDirectory(prefix="geru_linux_bench_validate_") as tmp:
        tmp_path = Path(tmp)
        models_dir = resolve_models_dir()
        cache_dir = CACHE_DIR
        oracle_dir = resolve_oracle_dir()
        manifest = load_manifest()

        assert parse_args([]).models == "all", "default --models must be 'all'"
        assert DEFAULT_TEI_GPU_IMAGE.endswith("89-1.10.1"), f"unexpected TEI GPU image: {DEFAULT_TEI_GPU_IMAGE}"
        assert DEFAULT_TEI_CPU_IMAGE.endswith("cpu-1.10.1"), f"unexpected TEI CPU image: {DEFAULT_TEI_CPU_IMAGE}"
        assert DEFAULT_VLLM_IMAGE == "vllm/vllm-openai:v0.34.0", f"unexpected vLLM image: {DEFAULT_VLLM_IMAGE}"

        lcpp_srv_cmd = build_llamacpp_server_cmd(
            gguf_path=models_dir / "dummy.gguf",
            server_bin="llama-server",
            mode="cpu",
            threads=8,
            batch_docs=1,
            port=18080,
        )
        assert "--no-cache-prompt" in lcpp_srv_cmd
        assert _has_flag_pair(lcpp_srv_cmd, "--cache-ram", "0")

        for exec_mode in ("docker", "native"):
            for mode_name in ("gpu", "cpu"):
                argv = [
                    "--mode",
                    mode_name,
                    "--models",
                    "all",
                    "--execution-mode",
                    exec_mode,
                    "--include-vllm-fp8",
                    "--include-tei-cpu",
                    "--include-onnx-cpu",
                    "--tei-bin",
                    "/opt/tei-89-1.10/usr/local/bin/text-embeddings-router",
                    "--vllm-python",
                    "/opt/vllm-venv/bin/python",
                    "--docker-dry-run",
                    "--threads",
                    "8",
                    "--reps",
                    "5",
                    "--warmup",
                    "1",
                ]
                ns = parse_args(argv)
                assert ns.batch_docs == 1, f"default --batch-docs must be 1, got {ns.batch_docs}"
                effective_reps = 1 if ns.docker_dry_run else ns.reps
                assert effective_reps == 1

                specs = (
                    _gpu_runtime_specs(
                        ns.no_fast_per_row,
                        ns.dtype,
                        ns.vllm_quantization,
                        include_vllm_fp8=ns.include_vllm_fp8,
                        execution_mode=exec_mode,
                    )
                    if mode_name == "gpu"
                    else _cpu_runtime_specs(
                        ns.no_fast_per_row,
                        ns.include_tei_cpu,
                        ns.include_onnx_cpu,
                        ns.dtype,
                        execution_mode=exec_mode,
                    )
                )
                selected_models = list(manifest["models"].keys())
                assert selected_models == ["harrier", "qwen3_4b", "qwen3_8b"]

                cells: list[CellMetrics] = []
                for mkey in selected_models:
                    mmeta = manifest["models"][mkey]
                    for spec in specs:
                        cmds = assemble_commands_for_cell(
                            spec=spec,
                            model_key=mkey,
                            model_meta=mmeta,
                            models_dir=models_dir,
                            cache_dir=cache_dir,
                            llamacpp_dir=None,
                            mode=mode_name,
                            threads=ns.threads,
                            warmup=ns.warmup,
                            reps=effective_reps,
                            batch_docs=ns.batch_docs,
                            no_fast_per_row=ns.no_fast_per_row,
                            tei_gpu_image=ns.tei_gpu_image,
                            tei_cpu_image=ns.tei_cpu_image,
                            vllm_image=ns.vllm_image,
                            dtype=ns.dtype,
                            vllm_quantization=ns.vllm_quantization,
                            tei_max_batch_tokens=ns.tei_max_batch_tokens,
                            vllm_max_model_len=ns.vllm_max_model_len,
                            vllm_gpu_memory_utilization=ns.vllm_gpu_memory_utilization,
                            execution_mode=exec_mode,
                            tei_bin=ns.tei_bin,
                            vllm_python=ns.vllm_python,
                            oracle_dir=oracle_dir,
                        )
                        errs = validate_command_invariants(cmds, models_dir=models_dir, cache_dir=cache_dir)
                        assert not errs, f"Command invariant failed ({exec_mode}/{mode_name}/{mkey}/{spec.runtime_id}): {errs}"

                        if spec.runtime_id.startswith("geru"):
                            assert len(cmds) == 3
                            assert all("--batch-docs" not in c for c in cmds)
                        if spec.runtime_id.startswith("llamacpp"):
                            ngl_expected = "99" if mode_name == "gpu" else "0"
                            assert len(cmds) == 2
                            for c in cmds:
                                assert _has_flag_pair(c, "-fa", "on")
                                assert _has_flag_pair(c, "-embd", "1")
                                assert _has_flag_pair(c, "-ngl", ngl_expected)
                        if spec.runtime_id == "vllm_gpu":
                            assert _has_flag_pair(cmds[0], "--runner", "pooling")
                            assert _has_flag_pair(cmds[0], "--convert", "embed")
                            assert _has_flag_pair(cmds[0], "--dtype", "bfloat16")
                            assert _has_flag_pair(cmds[0], "--max-model-len", str(DEFAULT_VLLM_MAX_MODEL_LEN))
                            assert "--no-enable-prefix-caching" in cmds[0]
                            assert (cmds[0][0] == "docker") == (exec_mode == "docker")
                        if spec.runtime_id in ("vllm_offline_gpu", "vllm_fp8_offline_gpu"):
                            assert "--internal-vllm-offline-worker" in cmds[0]
                            assert "--no-enable-prefix-caching" in cmds[0]
                            if spec.runtime_id == "vllm_fp8_offline_gpu":
                                assert _has_flag_pair(cmds[0], "--worker-quantization", "fp8")
                            assert (cmds[0][0] == "docker") == (exec_mode == "docker")
                        if spec.runtime_id.startswith("tei"):
                            assert _has_flag_pair(cmds[0], "--dtype", "float16")
                            assert (cmds[0][0] == "docker") == (exec_mode == "docker")

                        cells.append(
                            CellMetrics(
                                model_key=mkey,
                                model_display=mmeta["display_name"],
                                runtime_id=spec.runtime_id,
                                display_name=spec.display_name,
                                precision_label=spec.precision_label,
                                comparison_tier=spec.comparison_tier,
                                layout_mode=spec.layout_mode,
                                interface_label=spec.interface_label,
                                lat_32t_b1_ms=1.0,
                                lat_32t_b1_std_ms=0.05,
                                lat_32t_b1_p50_ms=0.98,
                                lat_512t_b1_ms=2.0,
                                lat_512t_b1_std_ms=0.10,
                                lat_512t_b1_p50_ms=1.97,
                                cold_ttfe_ms=4.0,
                                peak_host_ram_mib=100.0,
                                peak_process_vram_mib=500.0 if mode_name == "gpu" else None,
                                cosine_parity=0.999 if "8-bit" in spec.precision_label else 1.0,
                                server_infer_32t_p50_ms=0.8 if spec.runtime_id == "tei_gpu" else None,
                                server_infer_512t_p50_ms=1.7 if spec.runtime_id == "tei_gpu" else None,
                                status="dry_run_validated",
                                commands=cmds,
                            )
                        )

                rep = build_json_report(
                    mode=mode_name,
                    dry_run=True,
                    reps=effective_reps,
                    warmup=ns.warmup,
                    threads=ns.threads,
                    batch_docs=ns.batch_docs,
                    no_fast_per_row=ns.no_fast_per_row,
                    host_info={"platform": sys.platform, "execution_mode": exec_mode, "validated_offline": True},
                    cells=cells,
                )
                json_path = tmp_path / f"validate_{exec_mode}_{mode_name}.json"
                md_path = tmp_path / f"validate_{exec_mode}_{mode_name}.md"
                json_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
                md_text = render_markdown_report(rep)
                md_path.write_text(md_text, encoding="utf-8")
                parsed = json.loads(json_path.read_text(encoding="utf-8"))
                assert parsed["geru_layout"] == "unified_fast_row"
                assert len(parsed["cells"]) == len(selected_models) * len(specs)
                assert "| Model | Runtime | Interface | Precision |" in md_text
                assert "Server GPU Inf p50 (32t / 512t ms)" in md_text
                assert "Offline Python" in md_text or mode_name == "cpu"
                assert "\u2014" not in md_text and "\u2013" not in md_text
                assert "GERu CPU AVX-512" not in md_text and "GERu CUDA PTX" not in md_text
                assert "unified_fast_row" not in md_text
                assert "INT8 per-row" in md_text
                assert "Probe Cosine (1 prompt vs BF16)" in md_text
                assert "single-prompt sanity check" in md_text
                assert "VmHWM" in md_text
                assert "Dry-Run" in md_text

                real_rep = build_json_report(
                    mode=mode_name,
                    dry_run=False,
                    reps=effective_reps,
                    warmup=ns.warmup,
                    threads=ns.threads,
                    batch_docs=ns.batch_docs,
                    no_fast_per_row=True,
                    host_info={"platform": sys.platform, "execution_mode": exec_mode},
                    cells=cells,
                    timestamp_utc="2026-12-06 00:00 UTC",
                )
                assert parsed.get("geru_version")
                assert "- **GERu version:**" in md_text
                real_md = render_markdown_report(real_rep)
                assert "Dry-Run" not in real_md
                assert "INT8 group-128" in real_md and "group128_strict" not in real_md

        # Turing float16 override and vllm_fp8_offline_gpu selection
        ns_turing = parse_args(
            [
                "--mode",
                "gpu",
                "--models",
                "harrier",
                "--runtimes",
                "tei_gpu,vllm_gpu,vllm_fp8_offline_gpu",
                "--dtype",
                "half",
                "--execution-mode",
                "docker",
                "--vllm-max-model-len",
                "1024",
                "--vllm-gpu-memory-utilization",
                "0.85",
                "--docker-dry-run",
            ]
        )
        turing_specs = _filter_runtime_specs(
            _gpu_runtime_specs(False, ns_turing.dtype, execution_mode="docker"),
            ns_turing.runtimes,
            mode="gpu",
            execution_mode="docker",
        )
        assert [s.runtime_id for s in turing_specs] == ["tei_gpu", "vllm_gpu", "vllm_fp8_offline_gpu"]
        tei_turing_cmds = assemble_commands_for_cell(
            spec=turing_specs[0],
            model_key="harrier",
            model_meta=manifest["models"]["harrier"],
            models_dir=models_dir,
            cache_dir=cache_dir,
            llamacpp_dir=None,
            mode="gpu",
            threads=8,
            warmup=0,
            reps=1,
            batch_docs=1,
            no_fast_per_row=False,
            tei_gpu_image="ghcr.io/huggingface/text-embeddings-inference:turing-1.9",
            tei_cpu_image=DEFAULT_TEI_CPU_IMAGE,
            vllm_image=DEFAULT_VLLM_IMAGE,
            dtype=ns_turing.dtype,
            execution_mode="docker",
        )
        assert _has_flag_pair(tei_turing_cmds[0], "--dtype", "float16")

        # vLLM prefix-caching invariant across docker, native serve, and offline worker
        for spec_obj in turing_specs[1:]:
            cmds_chk = assemble_commands_for_cell(
                spec=spec_obj,
                model_key="harrier",
                model_meta=manifest["models"]["harrier"],
                models_dir=models_dir,
                cache_dir=cache_dir,
                llamacpp_dir=None,
                mode="gpu",
                threads=8,
                warmup=0,
                reps=1,
                batch_docs=1,
                no_fast_per_row=False,
                tei_gpu_image=DEFAULT_TEI_GPU_IMAGE,
                tei_cpu_image=DEFAULT_TEI_CPU_IMAGE,
                vllm_image=DEFAULT_VLLM_IMAGE,
                dtype=ns_turing.dtype,
                execution_mode="docker",
            )
            bad_cmd = [tok for tok in cmds_chk[0] if tok != "--no-enable-prefix-caching"]
            guard_errs = validate_command_invariants([bad_cmd], models_dir=models_dir, cache_dir=cache_dir)
            assert any("--no-enable-prefix-caching" in e for e in guard_errs)

        # ANSI escape stripping in TEI router logs
        tei_ansi_sample = (
            '\x1b[2m2026-11-26T09:57:01.192794Z\x1b[0m \x1b[32m INFO\x1b[0m '
            '\x1b[1membed\x1b[0m\x1b[1m{\x1b[0m\x1b[3mtotal_time\x1b[0m\x1b[2m=\x1b[0m"5.848894ms" '
            '\x1b[3minference_time\x1b[0m\x1b[2m=\x1b[0m"5.36839ms"\x1b[1m}\x1b[0m\n'
            'inference_time="721.242µs" inference_time="23.905262ms" inference_time="0.011s"'
        )
        parsed_tei = _parse_tei_infer_times(tei_ansi_sample)
        assert len(parsed_tei) == 4, f"expected 4 TEI spans, got {parsed_tei}"
        assert abs(parsed_tei[0] - 5.36839) < 1e-5 and abs(parsed_tei[1] - 0.721242) < 1e-6

        # Finite-vector check catches NaN and Inf
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            try:
                _validate_finite_vector([0.1, bad_val, 0.2], "self-test")
                raise AssertionError(f"Expected finite check to reject {bad_val!r}")
            except RuntimeError:
                pass

        # Persistent HTTP Keep-Alive client against mock HTTP/1.1 server
        _run_keepalive_mock_http_self_test()

        # Distinct batch prompt generation when B > reps
        batches = _build_distinct_batch_sets(None, batch_docs=16, warmup=1, reps=2)
        assert batches is not None and len(batches) == 3
        flat_batches = [p for b in batches for p in b]
        assert len(set(flat_batches)) == 48

    print(
        "[VALIDATE-ARGS PASS] Verified 3-model defaults (harrier,qwen3_4b,qwen3_8b), "
        "TEI 89-1.10.1 & vLLM v0.34.0 from versions.json, llama-server --no-cache-prompt --cache-ram 0, "
        "vLLM Offline LLM.embed + Serve --runner pooling --convert embed --no-enable-prefix-caching, "
        "Docker+Native modes, finite NaN/Inf guard, persistent HTTP Keep-Alive reuse, and JSON/Markdown schemas.",
        flush=True,
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GERu cross-runtime Linux GPU & CPU benchmark suite (GERu, llama.cpp, TEI, vLLM, ONNX Runtime)."
    )
    parser.add_argument(
        "--mode",
        choices=("gpu", "cpu"),
        default="gpu",
        help="Benchmark suite target mode: gpu or cpu (default: gpu).",
    )
    parser.add_argument(
        "--models",
        default="all",
        help="Comma-separated model keys from benchmarks/manifests/models.json or 'all' (default: all).",
    )
    parser.add_argument(
        "--runtimes",
        default="all",
        help="Comma-separated runtime IDs (e.g. geru_cuda,llamacpp_cuda,tei_gpu,vllm_offline_gpu,vllm_gpu,vllm_fp8_offline_gpu) or 'all' (default: all).",
    )
    parser.add_argument(
        "--execution-mode",
        choices=("auto", "docker", "native"),
        default="auto",
        help="How TEI/vLLM are launched: auto (Docker on dev hosts, native when inside a Linux container), docker, or native (default: auto).",
    )
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "half"),
        default="bfloat16",
        help="Reference container dtype for TEI/vLLM (default: bfloat16 for SM 8.0+; use float16/half on SM 7.5 Turing).",
    )
    parser.add_argument("--threads", type=int, default=8, help="Worker thread count (default: 8).")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup passes (default: 1).")
    parser.add_argument(
        "--reps",
        type=int,
        default=7,
        help="Timed repetitions (default: 7; forced to 1 with --docker-dry-run).",
    )
    parser.add_argument(
        "--batch-docs",
        type=int,
        default=1,
        help="Packed multi-doc batch size (default: 1 = single-request B=1 only; >1 enables packed batching).",
    )
    parser.add_argument("--llamacpp-dir", type=Path, default=None, help="Override llama.cpp binary directory.")
    parser.add_argument(
        "--geru-bin-dir",
        type=Path,
        default=None,
        help="Override directory containing Linux geru-benchmark/geru-parity binaries.",
    )
    parser.add_argument("--tei-bin", type=Path, default=None, help="Path to native text-embeddings-router binary.")
    parser.add_argument(
        "--vllm-python",
        type=Path,
        default=None,
        help="Path to native Python binary in the vLLM environment.",
    )
    parser.add_argument(
        "--geru-docker-image",
        default=None,
        help="Optional Linux container image (e.g. rust:1-bookworm) for executing Linux GERu binaries from non-Linux hosts.",
    )
    parser.add_argument(
        "--quick-parity",
        action="store_true",
        help="Pass --quick to geru-parity (useful for reps=1 dry-runs).",
    )
    parser.add_argument(
        "--no-fast-per-row",
        action="store_true",
        help="Opt out of unified_fast_row and benchmark group128_strict instead.",
    )
    parser.add_argument("--include-tei-cpu", action="store_true", help="Include optional TEI CPU arm in --mode cpu.")
    parser.add_argument(
        "--include-onnx-cpu",
        action="store_true",
        help="Include optional ONNX Runtime CPU arm in --mode cpu.",
    )
    parser.add_argument(
        "--include-vllm-fp8",
        action="store_true",
        help="Include dedicated 8-bit `vllm_fp8_offline_gpu` arm alongside BF16/FP16 baselines.",
    )
    parser.add_argument("--tei-gpu-image", default=DEFAULT_TEI_GPU_IMAGE, help="Docker image for TEI GPU.")
    parser.add_argument("--tei-cpu-image", default=DEFAULT_TEI_CPU_IMAGE, help="Docker image for TEI CPU.")
    parser.add_argument(
        "--tei-max-batch-tokens",
        type=int,
        default=8192,
        help="TEI --max-batch-tokens (default: 8192; use 2048 for 8 GiB Turing).",
    )
    parser.add_argument("--vllm-image", default=DEFAULT_VLLM_IMAGE, help="Docker image for vLLM.")
    parser.add_argument(
        "--vllm-quantization",
        choices=("none", "fp8"),
        default="none",
        help="Optional vLLM quantization on main vLLM arms (default: none = BF16/FP16).",
    )
    parser.add_argument(
        "--vllm-max-model-len",
        type=int,
        default=DEFAULT_VLLM_MAX_MODEL_LEN,
        help=f"Optional --max-model-len for vLLM (default: {DEFAULT_VLLM_MAX_MODEL_LEN}).",
    )
    parser.add_argument(
        "--vllm-gpu-memory-utilization",
        type=float,
        default=None,
        help="Optional --gpu-memory-utilization for vLLM.",
    )
    parser.add_argument(
        "--docker-dry-run",
        action="store_true",
        help="Force reps=1, validate and emit exact commands & report schema without launching Docker or GPU binaries.",
    )
    parser.add_argument(
        "--validate-args",
        action="store_true",
        help="Run offline self-test asserting 3-model CLI parsing, Keep-Alive, ANSI parsing, NaN guard, and schemas.",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output file path.")
    parser.add_argument("--md-out", type=Path, default=None, help="Optional Markdown output file path.")

    # Internal offline vLLM worker flags
    parser.add_argument("--internal-vllm-offline-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-model-dir", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--worker-model-key", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--worker-oracle-dir", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--worker-dtype", type=str, default="bfloat16", help=argparse.SUPPRESS)
    parser.add_argument("--worker-quantization", type=str, default="none", help=argparse.SUPPRESS)
    parser.add_argument("--worker-max-model-len", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-gpu-memory-utilization", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-expected-dim", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--worker-warmup", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--worker-reps", type=int, default=7, help=argparse.SUPPRESS)
    parser.add_argument("--worker-batch-docs", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--no-enable-prefix-caching", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.internal_vllm_offline_worker:
        return run_vllm_offline_worker(args)
    if args.validate_args:
        return run_validate_args_self_test()

    manifest = load_manifest()
    models_dir = resolve_models_dir()
    cache_dir = CACHE_DIR
    logs_dir = resolve_logs_dir()
    logs_dir.mkdir(parents=True, exist_ok=True)
    oracle_dir = resolve_oracle_dir()

    model_keys = (
        list(manifest["models"].keys())
        if args.models.strip().lower() == "all"
        else [m.strip() for m in args.models.split(",") if m.strip()]
    )
    for mkey in model_keys:
        if mkey not in manifest["models"]:
            print(
                f"[ERROR] Unknown model key '{mkey}' (valid: {', '.join(manifest['models'].keys())})",
                file=sys.stderr,
            )
            return 3

    resolved_exec_mode = _resolve_execution_mode(
        args.execution_mode, tei_bin=args.tei_bin, vllm_python=args.vllm_python
    )
    effective_reps = 1 if args.docker_dry_run else max(1, args.reps)
    effective_warmup = 0 if args.docker_dry_run else max(0, args.warmup)
    base_specs = (
        _gpu_runtime_specs(
            args.no_fast_per_row,
            args.dtype,
            args.vllm_quantization,
            include_vllm_fp8=args.include_vllm_fp8,
            execution_mode=resolved_exec_mode,
        )
        if args.mode == "gpu"
        else _cpu_runtime_specs(
            args.no_fast_per_row,
            args.include_tei_cpu,
            args.include_onnx_cpu,
            args.dtype,
            execution_mode=resolved_exec_mode,
        )
    )
    try:
        specs = _filter_runtime_specs(
            base_specs, args.runtimes, mode=args.mode, execution_mode=resolved_exec_mode
        )
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 3

    env = child_env()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"

    geru_probe_vecs: dict[str, list[float]] = {}
    baseline_gpu_pids = (
        {pid for pid, _ in _query_nvidia_smi_compute_apps()}
        if (not args.docker_dry_run and args.mode == "gpu")
        else set()
    )
    cells: list[CellMetrics] = []
    for mkey in model_keys:
        mmeta = manifest["models"][mkey]
        for spec in specs:
            cmds = assemble_commands_for_cell(
                spec=spec,
                model_key=mkey,
                model_meta=mmeta,
                models_dir=models_dir,
                cache_dir=cache_dir,
                llamacpp_dir=args.llamacpp_dir,
                mode=args.mode,
                threads=args.threads,
                warmup=effective_warmup,
                reps=effective_reps,
                batch_docs=args.batch_docs,
                no_fast_per_row=args.no_fast_per_row,
                tei_gpu_image=args.tei_gpu_image,
                tei_cpu_image=args.tei_cpu_image,
                vllm_image=args.vllm_image,
                dtype=args.dtype,
                vllm_quantization=args.vllm_quantization,
                tei_max_batch_tokens=args.tei_max_batch_tokens,
                vllm_max_model_len=args.vllm_max_model_len,
                vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
                geru_bin_dir=args.geru_bin_dir,
                quick_parity=args.quick_parity,
                execution_mode=resolved_exec_mode,
                tei_bin=args.tei_bin,
                vllm_python=args.vllm_python,
                oracle_dir=oracle_dir,
            )
            errs = validate_command_invariants(cmds, models_dir=models_dir, cache_dir=cache_dir)
            if errs:
                print(f"[ERROR] Protocol guard failed: {'; '.join(errs)}", file=sys.stderr)
                return 3

            cell = CellMetrics(
                model_key=mkey,
                model_display=mmeta["display_name"],
                runtime_id=spec.runtime_id,
                display_name=spec.display_name,
                precision_label=spec.precision_label,
                comparison_tier=spec.comparison_tier,
                layout_mode=spec.layout_mode,
                interface_label=spec.interface_label,
                status="dry_run" if args.docker_dry_run else "pending",
                commands=cmds,
            )
            if args.docker_dry_run:
                for c in cmds:
                    print(f"[DRY-RUN {mkey}/{spec.runtime_id}] {' '.join(c)}", flush=True)
            else:
                if args.mode == "gpu":
                    _wait_for_gpu_idle(timeout_s=15.0, baseline_pids=baseline_gpu_pids)
                _execute_cell_live(
                    spec=spec,
                    model_key=mkey,
                    model_meta=mmeta,
                    cell=cell,
                    env=env,
                    reps=effective_reps,
                    warmup=effective_warmup,
                    batch_docs=args.batch_docs,
                    mode=args.mode,
                    oracle_dir=oracle_dir,
                    geru_docker_image=args.geru_docker_image,
                    geru_probe_vecs=geru_probe_vecs,
                    llamacpp_dir=args.llamacpp_dir,
                )
            cells.append(cell)

    report = build_json_report(
        mode=args.mode,
        dry_run=args.docker_dry_run,
        reps=effective_reps,
        warmup=effective_warmup,
        threads=args.threads,
        batch_docs=args.batch_docs,
        no_fast_per_row=args.no_fast_per_row,
        geru_version=detect_geru_version(geru_bin_dir=args.geru_bin_dir),
        host_info={
            "platform": sys.platform,
            "os_label": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "os_machine": os.uname().machine
            if hasattr(os, "uname")
            else os.environ.get("PROCESSOR_ARCHITECTURE", ""),
            "cpu_brand": _detect_linux_cpu_brand(),
            "gpu_name": _detect_cuda_gpu_label() if args.mode == "gpu" else None,
            "execution_mode": resolved_exec_mode,
            "vllm_gpu_memory_utilization": args.vllm_gpu_memory_utilization,
        },
        cells=cells,
    )
    ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    json_out = args.json_out or (logs_dir / f"linux_bench_{args.mode}_{ts}.json")
    md_out = args.md_out or (logs_dir / f"linux_bench_{args.mode}_{ts}.md")
    json_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    clean_report = scrub_payload(report)
    json_out.write_text(json.dumps(clean_report, indent=2), encoding="utf-8")
    md_text = scrub_text(render_markdown_report(clean_report))
    md_out.write_text(md_text, encoding="utf-8")

    print(f"[REPORT JSON] {display_repo_relative(json_out)}")
    print(f"[REPORT MD]   {display_repo_relative(md_out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
