"""Unified cross-platform (Windows + Linux) GERu benchmark orchestrator."""

from __future__ import annotations

import argparse
import ctypes
import getpass
import hashlib
import http.client
import json
import math
import mmap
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
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlparse

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    BENCHMARKS_DIR,
    CACHE_DIR,
    REPO_ROOT,
    build_privacy_blocklist as _build_privacy_blocklist,
    child_env,
    detect_geru_version,
    display_repo_relative,
    ensure_release_binaries,
    exe_name,
    load_manifest,
    load_suites_manifest,
    load_versions_manifest,
    release_bin,
    resolve_hf_model_dir,
    resolve_llamacpp_cuda_dir,
    resolve_llamacpp_dir,
    resolve_llamacpp_vulkan_dir,
    resolve_logs_dir,
    resolve_models_dir,
    resolve_oracle_dir,
    scrub_payload,
    scrub_text,
    sha256_file,
)
from prepare_models import ensure_geru_container, ensure_hf_checkpoint, ensure_q8_gguf  # noqa: E402
from provision_llamacpp import ensure_llamacpp  # noqa: E402
from run_linux_bench import (  # noqa: E402
    _build_exact_token_prompts,
    _cosine_f32,
    _extract_http_embedding,
    _load_probe_and_oracle_ref,
    _parse_tei_infer_times,
    _probe_http_server_ready,
    _query_nvidia_smi_compute_apps,
    _validate_finite_vector,
    _wait_for_gpu_idle,
    build_llamacpp_server_cmd,
    resolve_tei_bin,
    resolve_vllm_python,
)
from telemetry_monitor import NvmlSampler  # noqa: E402

try:
    import psutil  # type: ignore
except ImportError:
    psutil = None  # type: ignore


_TELEMETRY_MONITOR_PY = SCRIPT_DIR / "telemetry_monitor.py"
_CROSS_PARITY_PY = SCRIPT_DIR / "run_cross_runtime_parity.py"
_MTEB_PARITY_PY = SCRIPT_DIR / "run_mteb_parity.py"
_OOM_PATTERN = re.compile(
    r"(cuda out of memory|outofmemoryerror|out of memory|std::bad_alloc|kv cache|insufficient memory|oom)",
    re.IGNORECASE,
)

DEFAULT_BOUNDED_CAPS: dict[str, int] = {
    "harrier": 384,
    "qwen3_4b": 2048,
    "qwen3_8b": 4096,
}

DEFAULT_MEMORY_SWEEP_CAPS: dict[str, list[int | str]] = {
    "harrier": ["auto", 384, 256],
    "qwen3_4b": ["auto", 2048, 1024],
    "qwen3_8b": ["auto", 4096, 2048, 1024],
}

MTEB_11_ORDER: list[tuple[str, str, str]] = [
    ("SciFact", "Retrieval", "ndcg_at_10"),
    ("NFCorpus", "Retrieval", "ndcg_at_10"),
    ("ArguAna", "Retrieval", "ndcg_at_10"),
    ("CosQA", "Retrieval", "ndcg_at_10"),
    ("STSBenchmark", "STS", "cosine_spearman"),
    ("STS17", "STS", "cosine_spearman"),
    ("AskUbuntuDupQuestions", "Reranking", "map_at_1000"),
    ("Banking77Classification", "Classification", "accuracy"),
    ("BiorxivClusteringS2S.v2", "Clustering", "v_measure"),
    ("TwitterURLCorpus", "PairClassification", "max_ap"),
    ("BUCC.v2", "BitextMining", "f1"),
]

RETRIEVAL_TASKS = ["SciFact", "NFCorpus", "ArguAna", "CosQA"]

_PATH_VALUE_FLAGS = (
    "--geru-bin-dir",
    "--llamacpp-dir",
    "--tei-bin",
    "--vllm-python",
)

_FORBIDDEN_PROSE_WORDS = (
    "crucially",
    "notably",
    "seamlessly",
    "comprehensive",
    "revolutionary",
    "groundbreaking",
    "effortlessly",
    "blazingly",
    "unmatched",
    "game-changing",
    "robust",
    "delivers",
    "leverages",
    "ensures",
    "rigorous",
    "cutting-edge",
    "blazing",
    "dominates",
    "beats",
    "wins",
    "zero-trust",
)


# Cross-OS Thread, Affinity, Cgroup, Compiler, and Doctor Helpers


def _detect_linux_cgroup_quota() -> int | None:
    """Read Linux cgroup v2 (`cpu.max`) or v1 (`cpu.cfs_quota_us`) core cap."""
    if not sys.platform.startswith("linux"):
        return None
    v2_path = Path("/sys/fs/cgroup/cpu.max")
    if v2_path.is_file():
        try:
            parts = v2_path.read_text(encoding="utf-8").strip().split()
            if len(parts) == 2 and parts[0] != "max":
                quota = int(parts[0])
                period = max(1, int(parts[1]))
                if quota > 0:
                    return max(1, quota // period)
        except (OSError, ValueError):
            pass
    v1_q = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    v1_p = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if v1_q.is_file() and v1_p.is_file():
        try:
            quota = int(v1_q.read_text(encoding="utf-8").strip())
            period = max(1, int(v1_p.read_text(encoding="utf-8").strip()))
            if quota > 0:
                return max(1, quota // period)
        except (OSError, ValueError):
            pass
    return None


def compute_default_threads(physical_cores_hint: int | None = None) -> int:
    """Compute default worker threads: `max(1, min(physical_cores, affinity_count, cgroup_quota))`."""
    phys = physical_cores_hint
    if phys is None or phys <= 0:
        if psutil is not None:
            phys = psutil.cpu_count(logical=False) or os.cpu_count() or 1
        else:
            phys = os.cpu_count() or 1

    affinity_cnt = phys
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity_cnt = len(os.sched_getaffinity(0))
        except OSError:
            pass

    cg_quota = _detect_linux_cgroup_quota()
    candidates = [int(phys), int(affinity_cnt)]
    if cg_quota is not None:
        candidates.append(int(cg_quota))
    return max(1, min(candidates))


def _check_windows_msvc_linker() -> str | None:
    cl = shutil.which("cl.exe")
    if cl:
        return cl
    prog_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    vswhere = Path(prog_x86) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vswhere.is_file():
        try:
            res = subprocess.run(
                [
                    str(vswhere),
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if res.returncode == 0 and res.stdout.strip():
                inst = Path(res.stdout.strip().splitlines()[0])
                matches = sorted(inst.glob("VC/Tools/MSVC/*/bin/Hostx64/x64/cl.exe"), reverse=True)
                if matches:
                    return str(matches[0])
        except Exception:
            pass
    return None


def check_build_toolchain() -> tuple[bool, str]:
    """Verify `cargo` and host C linker (`cl.exe` on Windows, `gcc`/`cc` on Linux)."""
    cargo = shutil.which("cargo")
    if not cargo:
        return False, "cargo not found on PATH (install Rust or run via Pixi)"
    if sys.platform == "win32":
        linker = _check_windows_msvc_linker()
        if not linker:
            return False, "MSVC C linker (cl.exe) not found via PATH or vswhere.exe"
        return True, f"cargo={cargo}, linker={linker}"
    linker = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if not linker:
        return False, "C linker (gcc/cc/clang) not found on PATH"
    return True, f"cargo={cargo}, linker={linker}"


def _resolve_geru_exe(stem: str, geru_bin_dir: Path | None) -> Path:
    if geru_bin_dir is not None:
        return geru_bin_dir / exe_name(stem)
    return release_bin(stem)


def run_geru_doctor_json(geru_bin_dir: Path | None) -> dict[str, Any]:
    """Invoke `geru --doctor --json` and return parsed JSON (handling exit codes 0/2/3)."""
    geru_bin = _resolve_geru_exe("geru", geru_bin_dir)
    if not geru_bin.is_file():
        raise FileNotFoundError(f"geru binary not found at {geru_bin}")
    res = subprocess.run(
        [str(geru_bin), "--doctor", "--json"],
        cwd=str(REPO_ROOT),
        env=child_env(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    raw = (res.stdout or "").strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        err_tail = (res.stderr or raw)[-600:]
        raise RuntimeError(f"geru --doctor --json returned invalid output (rc={res.returncode}): {err_tail}")
    return json.loads(raw[start : end + 1])


def _check_docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        res = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return res.returncode == 0
    except Exception:
        return False


def _parse_sm_int(sm_version: str | None) -> int:
    if not sm_version:
        return 80
    m = re.search(r"(\d+)", str(sm_version))
    return int(m.group(1)) if m else 80


def select_tei_image_and_dtype(
    sm_version: str | None,
    versions: dict[str, Any],
) -> tuple[str, str, str]:
    """Return `(tei_gpu_image, tei_cpu_image, vllm_gpu_dtype)` for detected CUDA SM."""
    tei_cfg = versions.get("tei", {})
    sm_num = _parse_sm_int(sm_version)
    by_sm = tei_cfg.get("gpu_images_by_sm", {})
    gpu_img = str(by_sm.get(str(sm_num), tei_cfg.get("default_gpu_image", "ghcr.io/huggingface/text-embeddings-inference:89-1.10.1")))
    cpu_img = str(tei_cfg.get("cpu_image", "ghcr.io/huggingface/text-embeddings-inference:cpu-1.10.1"))
    dtype = "float16" if sm_num < 80 else "bfloat16"
    return gpu_img, cpu_img, dtype


def _detect_storage_class() -> str:
    """Return generic storage class (`NVMe SSD`, `SATA SSD`, `HDD`, or `SSD`) with zero OEM/serial IDs."""
    if sys.platform == "win32":
        try:
            res = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-PhysicalDisk | Select-Object -First 1 MediaType,BusType | ConvertTo-Json -Compress)",
                ],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if res.returncode == 0 and res.stdout.strip():
                obj = json.loads(res.stdout.strip())
                bus = str(obj.get("BusType") or "").upper()
                media = str(obj.get("MediaType") or "").upper()
                if "NVME" in bus:
                    return "NVMe SSD"
                if "HDD" in media:
                    return "HDD"
                if "SSD" in media:
                    return "SATA SSD" if "SATA" in bus else "SSD"
        except Exception:
            pass
        return "SSD"

    if sys.platform.startswith("linux"):
        try:
            block_dir = Path("/sys/block")
            if block_dir.is_dir():
                devs = sorted(p.name for p in block_dir.iterdir() if not p.name.startswith(("loop", "ram", "dm-", "sr")))
                for dev in devs:
                    if dev.startswith("nvme"):
                        return "NVMe SSD"
                for dev in devs:
                    rot_p = block_dir / dev / "queue" / "rotational"
                    if rot_p.is_file():
                        val = rot_p.read_text(encoding="utf-8", errors="ignore").strip()
                        if val == "0":
                            return "SATA SSD"
                        if val == "1":
                            return "HDD"
        except Exception:
            pass
    return "SSD"


def _detect_rustc_version() -> str:
    try:
        res = subprocess.run(["rustc", "--version"], capture_output=True, text=True, timeout=3)
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().replace("rustc ", "")
    except Exception:
        pass
    return "unknown"


def _detect_python_stack_versions() -> dict[str, str]:
    info = {
        "python": platform.python_version(),
        "torch": "N/A",
        "transformers": "N/A",
        "mteb": "N/A",
    }
    for mod_name in ("torch", "transformers", "mteb"):
        try:
            mod = __import__(mod_name)
            info[mod_name] = str(getattr(mod, "__version__", "unknown"))
            if mod_name == "torch":
                tver = getattr(mod, "version", None)
                cuda_rt = getattr(tver, "cuda", None) if tver is not None else None
                if cuda_rt:
                    info["cuda_runtime"] = str(cuda_rt)
        except Exception:
            pass
    return info


def scrub_reproduce_cmd(argv: list[str], *, blocklist: dict[str, Any] | None = None) -> str:
    """Build copy-pasteable repo-relative command redacting path-valued flags and PII."""
    cmd_parts = ["pixi", "run", "--manifest-path", "benchmarks/pixi.toml", "bench"]
    if len(argv) <= 1:
        return " ".join(cmd_parts)
    scrubbed_args: list[str] = []
    skip_next = False
    raw_args = argv[1:]
    for idx, arg in enumerate(raw_args):
        if skip_next:
            skip_next = False
            continue
        if arg in _PATH_VALUE_FLAGS:
            scrubbed_args.append(arg)
            if idx + 1 < len(raw_args):
                scrubbed_args.append("<redacted-path>")
                skip_next = True
            continue
        matched_eq = next((f for f in _PATH_VALUE_FLAGS if arg.startswith(f + "=")), None)
        if matched_eq is not None:
            scrubbed_args.append(f"{matched_eq}=<redacted-path>")
            continue
        scrubbed_args.append(scrub_text(arg, blocklist=blocklist))
    rendered_args = [
        a if a == "<redacted-path>" or a.endswith("=<redacted-path>") else shlex.quote(a)
        for a in scrubbed_args
    ]
    return " ".join(cmd_parts) + " -- " + " ".join(rendered_args)


def _prepend_lib_path(env: dict[str, str], lib_dir: Path) -> dict[str, str]:
    out = env.copy()
    lib_str = str(lib_dir)
    if sys.platform.startswith("linux"):
        var = "LD_LIBRARY_PATH"
    elif sys.platform == "darwin":
        var = "DYLD_LIBRARY_PATH"
    else:
        var = "PATH"
    cur = out.get(var, "")
    out[var] = f"{lib_str}{os.pathsep}{cur}" if cur else lib_str
    return out


def _resolve_cuda_target(gpu_index: int) -> tuple[int, str | None]:
    """Resolve `(nvml_pci_idx, gpu_uuid)` honoring inherited `CUDA_VISIBLE_DEVICES`."""
    inherited = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    selector: str | int = gpu_index
    if inherited and inherited.lower() not in ("all", "void", "none"):
        tokens = [t.strip() for t in inherited.split(",") if t.strip()]
        if 0 <= gpu_index < len(tokens):
            tok = tokens[gpu_index]
            selector = int(tok) if tok.isdigit() else tok

    # Prefer pynvml (always PCI-bus-ordered via nvmlDeviceGetHandleByIndex)
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        if isinstance(selector, str) and selector.startswith("GPU-"):
            h = pynvml.nvmlDeviceGetHandleByUUID(selector)
            return int(pynvml.nvmlDeviceGetIndex(h)), str(selector)
        idx = int(selector)
        cnt = pynvml.nvmlDeviceGetCount()
        if 0 <= idx < cnt:
            h = pynvml.nvmlDeviceGetHandleByIndex(idx)
            raw_uuid = pynvml.nvmlDeviceGetUUID(h)
            uuid_str = raw_uuid.decode("utf-8") if isinstance(raw_uuid, bytes) else str(raw_uuid)
            return idx, uuid_str
    except Exception:
        pass

    if shutil.which("nvidia-smi") is not None:
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if res.returncode == 0:
                rows: list[tuple[int, str]] = []
                for line in res.stdout.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) == 2 and parts[0].isdigit():
                        rows.append((int(parts[0]), parts[1]))
                if isinstance(selector, str) and selector.startswith("GPU-"):
                    for idx, uid in rows:
                        if uid == selector:
                            return idx, uid
                else:
                    idx = int(selector)
                    for r_idx, uid in rows:
                        if r_idx == idx:
                            return r_idx, uid
        except Exception:
            pass
    return (int(selector) if isinstance(selector, int) or str(selector).isdigit() else gpu_index), None


def _resolve_gpu_uuid(gpu_index: int) -> str | None:
    _, uid = _resolve_cuda_target(gpu_index)
    return uid


def _estimate_model_disk_needed_bytes(spec: dict[str, Any], models_dir: Path) -> int:
    """Estimate additional bytes needed on disk to stage HF + .geru + Q8_0.gguf."""
    hf_dir = resolve_hf_model_dir(spec["hf_subdir"], models_dir=models_dir)
    hf_total = sum(int(f["size_bytes"]) for f in spec.get("files", []))
    missing_hf = 0
    for f in spec.get("files", []):
        p = hf_dir / f["path"]
        if not p.is_file() or p.stat().st_size != int(f["size_bytes"]):
            missing_hf += int(f["size_bytes"])
    geru_path = models_dir / spec["geru_filename"]
    q8_path = models_dir / spec["q8_0_gguf_filename"]
    # Estimate ~1.0x safetensors size if .geru / Q8_0.gguf not yet built (+ temp BF16 peak).
    est_packed = 0 if (geru_path.is_file() and q8_path.is_file()) else int(hf_total * 1.15)
    return missing_hf + est_packed


# Preflight Plan Data Structure


@dataclass
class PreflightPlan:
    os_label: str
    cpu_brand: str
    isa_label: str
    physical_cores: int
    logical_threads: int
    threads: int
    host_total_ram_mib: float
    host_avail_ram_mib: float
    free_disk_gib: float
    docker_available: bool
    cuda_gpus: list[dict[str, Any]]
    vulkan_gpus: list[dict[str, Any]]
    nvml_pci_idx: int
    gpu_uuid: str | None
    devices: list[str]
    runtimes: list[str]
    exec_mode: str
    tei_gpu_image: str
    tei_cpu_image: str
    vllm_image: str
    gpu_dtype: str
    selected_models: list[str]
    skipped_models: list[tuple[str, str]]
    versions: dict[str, Any]
    doctor_report: dict[str, Any]
    tei_dtype: str = "float16"
    gpu_device_idx: int = 0
    storage_class: str = "SSD"
    geru_version: str = "0.1.0"
    rustc_version: str = "unknown"
    python_stack: dict[str, str] = field(default_factory=dict)


def build_preflight_plan(
    args: argparse.Namespace,
    *,
    doctor_report: dict[str, Any] | None = None,
    docker_available: bool | None = None,
    free_disk_gib: float | None = None,
) -> PreflightPlan:
    manifest = load_manifest()
    suites = load_suites_manifest()
    versions = load_versions_manifest()

    if doctor_report is None:
        if args.geru_bin_dir is None:
            ok, detail = check_build_toolchain()
            if not ok:
                missing_bins = [
                    b for b in ("geru", "geru-pack", "geru-benchmark", "geru-parity")
                    if not release_bin(b).is_file()
                ]
                if missing_bins:
                    raise RuntimeError(f"Build toolchain check failed ({detail}); missing {missing_bins}")
            ensure_release_binaries(
                ["geru", "geru-pack", "geru-benchmark", "geru-parity"],
                force_build=ok,
            )
        doctor_report = run_geru_doctor_json(args.geru_bin_dir)

    if docker_available is None:
        docker_available = _check_docker_available()

    if free_disk_gib is None:
        BENCHMARKS_DIR.mkdir(parents=True, exist_ok=True)
        du = shutil.disk_usage(BENCHMARKS_DIR)
        free_disk_gib = du.free / (1024.0 ** 3)

    os_info = doctor_report.get("os", {})
    cpu_info = doctor_report.get("cpu", {})
    mem_info = doctor_report.get("memory", {})
    gpu_info = doctor_report.get("gpu", {})

    os_label = f"{os_info.get('os_name', platform.system())} {os_info.get('os_version', '')} ({os_info.get('arch', platform.machine())})".strip()
    cpu_brand = str(cpu_info.get("brand") or platform.processor() or "Unknown CPU")
    if cpu_info.get("avx512vnni") or cpu_info.get("avx512f"):
        isa_label = "AVX-512" + ("+VNNI" if cpu_info.get("avx512vnni") else "")
    elif cpu_info.get("avx2"):
        isa_label = "AVX2+FMA" + ("+VNNI" if cpu_info.get("avx_vnni") else "")
    else:
        isa_label = str(cpu_info.get("isa_tier") or "Unknown ISA")

    phys_cores = int(cpu_info.get("physical_cores") or (psutil.cpu_count(logical=False) if psutil else 1) or 1)
    logical_threads = int(cpu_info.get("logical_threads") or os.cpu_count() or phys_cores)
    threads = args.threads if args.threads is not None else compute_default_threads(phys_cores)

    host_total_ram_mib = float(mem_info.get("total_phys_gib") or 0.0) * 1024.0
    if host_total_ram_mib <= 0.0 and psutil is not None:
        host_total_ram_mib = psutil.virtual_memory().total / (1024.0 * 1024.0)
    host_avail_ram_mib = float(mem_info.get("avail_phys_gib") or 0.0) * 1024.0
    if host_avail_ram_mib <= 0.0 and psutil is not None:
        host_avail_ram_mib = psutil.virtual_memory().available / (1024.0 * 1024.0)

    cuda_gpus = [g for g in (gpu_info.get("cuda_gpus") or []) if g.get("sm_supported", True)]
    vulkan_gpus = [
        g for g in (gpu_info.get("vulkan_gpus") or [])
        if g.get("ready") and float(g.get("dedicated_vram_mib") or 0.0) >= 1024.0
    ]

    # Resolve devices strictly (no auto fallback for actual runs; one standalone report per run)
    if args.device is None:
        if not getattr(args, "preflight_only", False):
            raise ValueError(
                "Target device is required for benchmark runs (--device cpu, --device cuda, or --device vulkan). "
                "Run `pixi run preflight` to inspect hardware, or use `pixi run bench-cpu` / `pixi run bench-gpu`."
            )
        devices = (["cuda"] if cuda_gpus else []) + (["vulkan"] if vulkan_gpus else []) + ["cpu"]
    elif args.device.strip().lower() == "auto":
        raise ValueError(
            "--device auto is not supported for deterministic benchmark runs. "
            "Specify --device cpu, --device cuda, or --device vulkan (or use `pixi run bench-cpu` / `pixi run bench-gpu`)."
        )
    else:
        devices = list(dict.fromkeys(d.strip().lower() for d in args.device.split(",") if d.strip()))
        if not devices:
            raise ValueError("No devices specified in --device; expected cpu, cuda, or vulkan")
        for d in devices:
            if d not in ("cpu", "cuda", "vulkan"):
                raise ValueError(f"Unsupported device '{d}'; expected cpu, cuda, or vulkan")
        if len(devices) > 1:
            raise ValueError(
                f"Multiple devices (--device {args.device}) are not supported in a single run "
                "because each run writes one standalone report (cpu_report.md or gpu_report.md). "
                "Run `pixi run bench-cpu` and `pixi run bench-gpu` separately."
            )
        if "cuda" in devices:
            if not cuda_gpus:
                raise ValueError(
                    "Requested --device cuda, but no supported NVIDIA CUDA GPU was detected. "
                    "Run `pixi run preflight` to inspect hardware, or use `pixi run bench-cpu` for CPU benchmarks."
                )
            if args.gpu_device < 0 or args.gpu_device >= len(cuda_gpus):
                raise ValueError(
                    f"Requested --gpu-device {args.gpu_device}, but only {len(cuda_gpus)} supported CUDA GPU(s) "
                    f"were detected (valid indices: 0..{len(cuda_gpus) - 1})."
                )
        if "vulkan" in devices:
            if not vulkan_gpus:
                raise ValueError(
                    "Requested --device vulkan, but no ready Vulkan GPU (>= 1024 MiB VRAM) was detected. "
                    "Run `pixi run preflight` to inspect hardware, or use `pixi run bench-cpu` for CPU benchmarks."
                )
            if args.gpu_device < 0 or args.gpu_device >= len(vulkan_gpus):
                raise ValueError(
                    f"Requested --gpu-device {args.gpu_device}, but only {len(vulkan_gpus)} ready Vulkan GPU(s) "
                    f"were detected (valid indices: 0..{len(vulkan_gpus) - 1})."
                )

    # Resolve exec_mode
    tei_bin = resolve_tei_bin(None)
    vllm_py = resolve_vllm_python(None)
    if args.exec_mode == "docker" and not docker_available:
        raise ValueError("Requested --exec-mode docker, but Docker is unavailable on this host.")
    if args.exec_mode in ("native", "docker"):
        exec_mode = args.exec_mode
    else:
        if sys.platform.startswith("linux"):
            in_ctr = Path("/.dockerenv").is_file() or Path("/run/.containerenv").is_file()
            if in_ctr or (not docker_available and (tei_bin is not None or vllm_py is not None)):
                exec_mode = "native"
            elif docker_available:
                exec_mode = "docker"
            else:
                exec_mode = "native"
        else:
            exec_mode = "native"

    # Resolve runtimes (place baselines before geru in `auto` so baseline = 1.00x and GERu > 1.00x)
    if args.runtimes == "auto":
        runtimes = ["llamacpp"]
        if sys.platform.startswith("linux"):
            has_tei_runtime = (exec_mode == "docker" and docker_available) or (tei_bin is not None)
            has_vllm_runtime = (exec_mode == "docker" and docker_available) or (vllm_py is not None)
            if has_tei_runtime and any(d in ("cuda", "cpu") for d in devices):
                runtimes.append("tei")
            if has_vllm_runtime and "cuda" in devices:
                runtimes.append("vllm")
        runtimes.append("geru")
    else:
        runtimes = list(dict.fromkeys(r.strip().lower() for r in args.runtimes.split(",") if r.strip()))
        if not runtimes:
            raise ValueError("No runtimes specified in --runtimes; expected geru, llamacpp, tei, vllm, or auto")
        for r in runtimes:
            if r not in ("geru", "llamacpp", "tei", "vllm"):
                raise ValueError(f"Unsupported runtime '{r}'; expected geru, llamacpp, tei, vllm, or auto")
        if "tei" in runtimes:
            if not any(d in ("cuda", "cpu") for d in devices):
                raise ValueError(f"Requested runtime 'tei' with --device {','.join(devices)}, which is not supported by TEI.")
            if not sys.platform.startswith("linux"):
                raise ValueError("Requested runtime 'tei', which is only supported on Linux.")
            if not ((exec_mode == "docker" and docker_available) or (tei_bin is not None)):
                raise ValueError(
                    "Requested runtime 'tei', but neither Docker nor a native text-embeddings-router binary is available."
                )
        if "vllm" in runtimes:
            if "cuda" not in devices:
                raise ValueError(f"Requested runtime 'vllm' with --device {','.join(devices)}, but vLLM requires --device cuda.")
            if not sys.platform.startswith("linux"):
                raise ValueError("Requested runtime 'vllm', which is only supported on Linux.")
            if not ((exec_mode == "docker" and docker_available) or (vllm_py is not None)):
                raise ValueError(
                    "Requested runtime 'vllm', but neither Docker nor a native vLLM Python environment is available."
                )

    sm_ver = cuda_gpus[args.gpu_device]["sm_version"] if args.gpu_device < len(cuda_gpus) else (cuda_gpus[0]["sm_version"] if cuda_gpus else None)
    tei_gpu_img, tei_cpu_img, gpu_dtype = select_tei_image_and_dtype(sm_ver, versions)
    tei_dtype = "float16" if gpu_dtype in ("half", "bfloat16") else gpu_dtype
    vllm_img = str(versions.get("vllm", {}).get("docker_image", "vllm/vllm-openai:v0.34.0"))

    # Resolve models & check RAM / disk headroom
    models_spec = manifest["models"]
    model_caps = suites.get("model_capabilities", {})
    raw_models_arg = args.models if args.models is not None else ("harrier" if args.quick else "all")
    requested_models = (
        list(models_spec.keys())
        if raw_models_arg.strip().lower() == "all"
        else [m.strip() for m in raw_models_arg.split(",") if m.strip()]
    )
    for m in requested_models:
        if m not in models_spec:
            raise ValueError(f"Unknown model '{m}'; valid: {list(models_spec.keys())}")

    models_dir = resolve_models_dir()
    selected_models: list[str] = []
    skipped_models: list[tuple[str, str]] = []
    free_disk_bytes = free_disk_gib * (1024.0 ** 3)
    cumulative_disk_need = 0
    for m in requested_models:
        req_ram = int(model_caps.get(m, {}).get("min_host_ram_mib", 0))
        if req_ram > 0 and host_total_ram_mib > 0 and host_total_ram_mib < req_ram:
            skipped_models.append((m, f"SKIP: host RAM {host_total_ram_mib:.0f} MiB < required {req_ram} MiB"))
            continue
        need_bytes = _estimate_model_disk_needed_bytes(models_spec[m], models_dir)
        if cumulative_disk_need + need_bytes > free_disk_bytes * 0.95 and need_bytes > 0:
            need_gib = need_bytes / (1024.0 ** 3)
            skipped_models.append((m, f"SKIP: insufficient disk space (need ~{need_gib:.1f} GiB, free {free_disk_gib:.1f} GiB)"))
            continue
        cumulative_disk_need += need_bytes
        selected_models.append(m)

    if "cuda" in devices or "vulkan" in devices:
        nvml_pci_idx, gpu_uuid = _resolve_cuda_target(args.gpu_device)
    else:
        nvml_pci_idx, gpu_uuid = args.gpu_device, None

    return PreflightPlan(
        os_label=os_label,
        cpu_brand=cpu_brand,
        isa_label=isa_label,
        physical_cores=phys_cores,
        logical_threads=logical_threads,
        threads=threads,
        host_total_ram_mib=host_total_ram_mib,
        host_avail_ram_mib=host_avail_ram_mib,
        free_disk_gib=free_disk_gib,
        docker_available=docker_available,
        cuda_gpus=cuda_gpus,
        vulkan_gpus=vulkan_gpus,
        nvml_pci_idx=nvml_pci_idx,
        gpu_uuid=gpu_uuid,
        devices=devices,
        runtimes=runtimes,
        exec_mode=exec_mode,
        tei_gpu_image=tei_gpu_img,
        tei_cpu_image=tei_cpu_img,
        vllm_image=vllm_img,
        gpu_dtype=gpu_dtype,
        tei_dtype=tei_dtype,
        gpu_device_idx=args.gpu_device,
        selected_models=selected_models,
        skipped_models=skipped_models,
        versions=versions,
        doctor_report=doctor_report,
        storage_class=_detect_storage_class(),
        geru_version=detect_geru_version(geru_bin_dir=args.geru_bin_dir, doctor_report=doctor_report),
        rustc_version=_detect_rustc_version(),
        python_stack=_detect_python_stack_versions(),
    )


def format_preflight_summary(plan: PreflightPlan, args: argparse.Namespace) -> str:
    lines = [
        "=== Preflight Compatibility & Execution Plan ===",
        f"OS / Arch        : {plan.os_label}",
        f"CPU              : {plan.cpu_brand} | ISA={plan.isa_label} | Cores={plan.physical_cores}C/{plan.logical_threads}T | Threads={plan.threads}",
        f"Memory & Disk    : RAM {plan.host_avail_ram_mib / 1024.0:.1f}/{plan.host_total_ram_mib / 1024.0:.1f} GiB free | Disk {plan.free_disk_gib:.1f} GiB free",
    ]
    if plan.cuda_gpus:
        g = plan.cuda_gpus[min(args.gpu_device, len(plan.cuda_gpus) - 1)]
        lines.append(
            f"CUDA GPU         : [{g.get('ordinal', 0)}] {g.get('name')} ({g.get('sm_version')}, {float(g.get('total_vram_mib', 0.0)):.0f} MiB, driver={g.get('driver_model', 'N/A')})"
        )
    else:
        lines.append("CUDA GPU         : None detected")
    if plan.vulkan_gpus:
        g = plan.vulkan_gpus[min(args.gpu_device, len(plan.vulkan_gpus) - 1)]
        lines.append(
            f"Vulkan GPU       : {g.get('name')} (API {g.get('api_version')}, {float(g.get('dedicated_vram_mib', 0.0)):.0f} MiB)"
        )
    lines.append(f"Docker           : {'Available' if plan.docker_available else 'Unavailable'} | Exec Mode={plan.exec_mode}")
    if getattr(args, "preflight_only", False) and args.device is None:
        lines.append(
            f"Detected Devices : {', '.join(plan.devices)} (pass --device cpu|cuda|vulkan, or run pixi run bench-cpu / pixi run bench-gpu)"
        )
    else:
        lines.append(f"Devices          : {', '.join(plan.devices)}")
    lines.append(f"Runtimes         : {', '.join(plan.runtimes)}")
    lines.append(f"TEI GPU / CPU    : {plan.tei_gpu_image} (dtype={plan.tei_dtype}) / {plan.tei_cpu_image}")
    lines.append(f"vLLM Image       : {plan.vllm_image} (dtype={plan.gpu_dtype}, gpu_mem_util={args.vllm_gpu_memory_utilization})")
    lines.append(f"Models Selected  : {', '.join(plan.selected_models) if plan.selected_models else 'NONE'}")
    for m, reason in plan.skipped_models:
        lines.append(f"  [SKIP] {m}: {reason}")
    eff_reps = args.reps if args.reps is not None else (2 if args.quick else 5)
    eff_cold = args.cold_reps if args.cold_reps is not None else (2 if args.quick else 5)
    lines.append(
        f"Schedule         : warmup={args.warmup} | reps={eff_reps} ({'fixed' if args.fixed_reps else 'adaptive >=250 ms up to 200'}) | cold_reps={eff_cold}"
    )
    return "\n".join(lines)


# Prompt Pool Caching, OS Cache Eviction (3 Regimes), and JIT Cache Env


def get_or_build_prompt_pool(
    model_key: str,
    model_meta: dict[str, Any],
    hf_dir: Path | None,
    seq_len: int,
    pool_size: int,
) -> Path:
    """Build or reuse cached unique exact-token JSONL prompt pool."""
    tok_json = (hf_dir / "tokenizer.json") if hf_dir is not None else None
    if tok_json is not None and tok_json.is_file():
        digest = sha256_file(tok_json)[:12]
    else:
        digest = hashlib.sha256(f"{model_key}:{model_meta.get('commit_sha', 'none')}".encode("utf-8")).hexdigest()[:12]

    cache_dir = CACHE_DIR / "prompts"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pool_path = cache_dir / f"{model_key}_{digest}_{seq_len}.jsonl"

    if pool_path.is_file():
        existing: list[str] = []
        for ln in pool_path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln:
                existing.append(json.loads(ln)["text"])
        if len(existing) >= pool_size and len(set(existing)) == len(existing):
            return pool_path

    prompts, verified_len = _build_exact_token_prompts(hf_dir, seq_len, pool_size)
    if len(set(prompts)) != len(prompts):
        raise RuntimeError(f"Prompt pool collision for {model_key} {seq_len}t")
    if verified_len is not None and verified_len != seq_len:
        raise RuntimeError(f"Expected {seq_len} tokens, verified {verified_len}")

    tmp = pool_path.with_suffix(".jsonl.part")
    tmp.write_text("".join(json.dumps({"text": p}) + "\n" for p in prompts), encoding="utf-8")
    tmp.replace(pool_path)
    return pool_path


def read_prompts_jsonl(path: Path) -> list[str]:
    out: list[str] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln:
            out.append(json.loads(ln)["text"])
    return out


def _linux_is_owned_or_writable(path: Path) -> bool:
    """CVE-2019-5489 guard: verify file is owned by euid or writable before trusting `mincore()`."""
    try:
        st = path.stat()
        return (st.st_uid == os.geteuid()) or os.access(path, os.W_OK)
    except OSError:
        return False


def _linux_mincore_resident_bytes(path: Path) -> tuple[int, int] | None:
    """Return `(resident_bytes, total_bytes)` in Linux page cache via `mincore()`."""
    if not sys.platform.startswith("linux") or not path.is_file():
        return None
    if not _linux_is_owned_or_writable(path):
        return None
    size = path.stat().st_size
    if size == 0:
        return 0, 0
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        page_size = os.sysconf("SC_PAGE_SIZE")
        n_pages = (size + page_size - 1) // page_size
        vec = (ctypes.c_ubyte * n_pages)()

        mmap_fn = libc.mmap
        mmap_fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_longlong,
        ]
        mmap_fn.restype = ctypes.c_void_p

        munmap_fn = libc.munmap
        munmap_fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        munmap_fn.restype = ctypes.c_int

        mincore_fn = libc.mincore
        mincore_fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
        mincore_fn.restype = ctypes.c_int

        prot_read = getattr(mmap, "PROT_READ", 1)
        map_shared = getattr(mmap, "MAP_SHARED", 1)
        map_failed = ctypes.c_void_p(-1).value

        with open(path, "rb") as f:
            addr = mmap_fn(None, ctypes.c_size_t(size), prot_read, map_shared, f.fileno(), 0)
            if not addr or addr == map_failed:
                return None
            try:
                rc = mincore_fn(ctypes.c_void_p(addr), ctypes.c_size_t(size), vec)
                if rc != 0:
                    return None
            finally:
                munmap_fn(ctypes.c_void_p(addr), ctypes.c_size_t(size))
        resident_pages = sum(1 for b in vec if (b & 1) != 0)
        resident_bytes = min(size, resident_pages * page_size)
        return resident_bytes, size
    except Exception:
        return None


def _linux_fadvise_dontneed(path: Path) -> bool:
    if not sys.platform.startswith("linux") or not path.is_file():
        return False
    if not _linux_is_owned_or_writable(path):
        return False
    try:
        with open(path, "rb") as f:
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                return True
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            posix_fadvise = getattr(libc, "posix_fadvise", None)
            if posix_fadvise is None:
                return False
            posix_fadvise.argtypes = [ctypes.c_int, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_int]
            posix_fadvise.restype = ctypes.c_int
            rc = posix_fadvise(f.fileno(), 0, 0, 4)  # POSIX_FADV_DONTNEED = 4
            return rc == 0
    except Exception:
        return False


class _Luid(ctypes.Structure):
    _fields_ = [("LowPart", ctypes.c_uint32), ("HighPart", ctypes.c_int32)]


class _LuidAndAttributes(ctypes.Structure):
    _fields_ = [("Luid", _Luid), ("Attributes", ctypes.c_uint32)]


class _TokenPrivileges(ctypes.Structure):
    _fields_ = [("PrivilegeCount", ctypes.c_uint32), ("Privileges", _LuidAndAttributes * 1)]


def _windows_purge_standby_list() -> bool:
    """Attempt global Windows standby list purge after enabling `SeProfileSingleProcessPrivilege`."""
    if sys.platform != "win32":
        return False
    kernel32 = ctypes.WinDLL("kernel32.dll", use_errno=True)
    advapi32 = ctypes.WinDLL("advapi32.dll", use_last_error=True)
    ntdll = ctypes.WinDLL("ntdll.dll")

    token_adjust_privileges = 0x0020
    token_query = 0x0008
    se_privilege_enabled = 0x00000002
    error_not_all_assigned = 1300

    h_token = ctypes.c_void_p()
    opened = False
    try:
        get_cur_proc = kernel32.GetCurrentProcess
        get_cur_proc.restype = ctypes.c_void_p

        open_token = advapi32.OpenProcessToken
        open_token.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
        open_token.restype = ctypes.c_int
        if not open_token(get_cur_proc(), token_adjust_privileges | token_query, ctypes.byref(h_token)):
            return False
        opened = True

        luid = _Luid()
        lookup_priv = advapi32.LookupPrivilegeValueW
        lookup_priv.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.POINTER(_Luid)]
        lookup_priv.restype = ctypes.c_int
        if not lookup_priv(None, "SeProfileSingleProcessPrivilege", ctypes.byref(luid)):
            return False

        tp = _TokenPrivileges()
        tp.PrivilegeCount = 1
        tp.Privileges[0].Luid = luid
        tp.Privileges[0].Attributes = se_privilege_enabled

        adjust_priv = advapi32.AdjustTokenPrivileges
        adjust_priv.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(_TokenPrivileges),
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        adjust_priv.restype = ctypes.c_int
        ctypes.set_last_error(0)
        ok_adj = adjust_priv(h_token, 0, ctypes.byref(tp), ctypes.sizeof(tp), None, None)
        last_err = ctypes.get_last_error()
        if not ok_adj or last_err == error_not_all_assigned:
            return False

        nt_set = ntdll.NtSetSystemInformation
        nt_set.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
        nt_set.restype = ctypes.c_int32
        cmd = ctypes.c_int32(4)  # MemoryPurgeStandbyList = 4
        # SystemMemoryListInformation = 80
        status = nt_set(80, ctypes.byref(cmd), ctypes.sizeof(cmd))
        return status == 0
    except Exception:
        return False
    finally:
        if opened and h_token.value:
            close_handle = kernel32.CloseHandle
            close_handle.argtypes = [ctypes.c_void_p]
            close_handle.restype = ctypes.c_int
            close_handle(h_token)


def evict_model_files_and_label_regime(paths: list[Path], evict_requested: bool) -> tuple[str, float | None]:
    """Evict OS page cache if requested and return `(cold_regime, mincore_resident_pct)`."""
    if not evict_requested:
        return "process_cold_warm_cache", None

    existing = [p for p in paths if p.is_file()]
    if sys.platform.startswith("linux"):
        if not existing:
            return "process_cold_warm_cache", None
        all_ok = True
        total_res = 0
        total_bytes = 0
        for p in existing:
            if not _linux_fadvise_dontneed(p):
                all_ok = False
                continue
            mc = _linux_mincore_resident_bytes(p)
            if mc is None:
                all_ok = False
                continue
            total_res += mc[0]
            total_bytes += mc[1]
        if not all_ok or total_bytes == 0:
            return "process_cold_warm_cache", None
        pct = round((total_res / total_bytes) * 100.0, 4)
        if pct < 1.0:
            return "disk_cold_verified", pct
        return "process_cold_warm_cache", pct

    if sys.platform == "win32":
        if _windows_purge_standby_list():
            return "system_cold_global_purge", None
        return "process_cold_warm_cache", None

    return "process_cold_warm_cache", None


def _warm_os_page_cache(paths: list[Path]) -> None:
    """Sequentially read `paths` into OS page cache so Run 1 does not mix cold disk with warm Runs 2..N."""
    for p in paths:
        if not p.is_file():
            continue
        try:
            with open(p, "rb") as f:
                while f.read(8 * 1024 * 1024):
                    pass
        except OSError:
            pass


def apply_cold_no_jit_env(env: dict[str, str], jit_tmp_dir: Path) -> None:
    """Isolate empty per-rep compiler/shader cache dirs on a cold-start environment copy."""
    env["CUDA_CACHE_DISABLE"] = "1"
    env["CUDA_CACHE_PATH"] = str(jit_tmp_dir / "nv")
    env["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "0"
    env["TORCHINDUCTOR_CACHE_DIR"] = str(jit_tmp_dir / "inductor")
    env["TRITON_CACHE_DIR"] = str(jit_tmp_dir / "triton")
    env["VLLM_CACHE_ROOT"] = str(jit_tmp_dir / "vllm")
    env["MESA_SHADER_CACHE_DISABLE"] = "true"
    env["MESA_SHADER_CACHE_DIR"] = str(jit_tmp_dir / "mesa")
    env["AMD_VK_PIPELINE_CACHE_PATH"] = str(jit_tmp_dir / "vk")
    env["__GL_SHADER_DISK_CACHE"] = "0"
    env["__GL_SHADER_DISK_CACHE_PATH"] = str(jit_tmp_dir / "gl")


def _ensure_host_jit_cache_dirs(runtime: str) -> Path:
    root = CACHE_DIR / "jit_cache" / runtime
    for sub in ("nv", "triton", "inductor", "vllm", "mesa", "gl"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


# Telemetry Monitor Context & GPU Thermal Cooldown


class MonitorSession:
    """Manages an out-of-process `telemetry_monitor.py` child via stdin protocol."""

    def __init__(
        self,
        *,
        out_json: Path,
        interval_ms: float = 10.0,
        docker_cid: str | None = None,
        gpu_uuid: str | None = None,
        is_vulkan: bool = False,
        no_gpu: bool = False,
    ) -> None:
        self.out_json = out_json
        cmd = [
            sys.executable,
            str(_TELEMETRY_MONITOR_PY),
            "--interval-ms",
            str(interval_ms),
            "--out",
            str(out_json),
        ]
        if docker_cid:
            cmd.extend(["--docker-cid", docker_cid])
        if gpu_uuid and not no_gpu:
            cmd.extend(["--gpu-device-uuid", gpu_uuid])
        if is_vulkan and not no_gpu:
            cmd.append("--is-vulkan")
        if no_gpu:
            cmd.append("--no-gpu")
        self._cmd = cmd
        self._proc: subprocess.Popen[Any] | None = None

    def start(self) -> None:
        self._proc = subprocess.Popen(
            self._cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self._proc.stdout is not None
        ready = self._proc.stdout.readline().strip()
        if ready != "MONITOR_READY":
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"telemetry_monitor failed to start (got {ready!r}): {err}")

    def send(self, line: str) -> None:
        if self._proc is not None and self._proc.stdin is not None and self._proc.poll() is None:
            self._proc.stdin.write(line.rstrip() + "\n")
            self._proc.stdin.flush()

    def attach_pid(self, pid: int) -> None:
        self.send(f"ATTACH_PID {pid}")

    def start_window(self) -> None:
        self.send("START_WINDOW")

    def end_window(self) -> None:
        self.send("END_WINDOW")

    def stop_and_read(self) -> dict[str, Any]:
        if self._proc is None:
            return {}
        try:
            self.send("STOP")
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            self._proc.wait(timeout=15)
        except Exception:
            if self._proc.poll() is None:
                self._proc.kill()
                self._proc.wait(timeout=5)
        if self.out_json.is_file():
            return json.loads(self.out_json.read_text(encoding="utf-8"))
        return {}


def cooldown_gpu_thermal_and_idle(
    *,
    baseline_pids: set[int],
    nvml: NvmlSampler | None,
    idle_temp_c: float | None,
    gpu_uuid: str | int | None = None,
    max_wait_s: float = 90.0,
    settle_s: float = 0.0,
) -> bool:
    """Wait for previous GPU PIDs to drain and GPU temperature to cool; returns `True` if timed out."""
    if settle_s > 0.0:
        time.sleep(settle_s)
    _wait_for_gpu_idle(timeout_s=15.0, baseline_pids=baseline_pids, gpu_uuid=gpu_uuid)
    if nvml is None or not nvml.available:
        return False
    base_temp = idle_temp_c if idle_temp_c is not None else nvml.read_telemetry_tick().get("temp_c")
    target_temp = min(58.0, base_temp + 3.0) if base_temp is not None else 55.0
    deadline = time.perf_counter() + max_wait_s
    while time.perf_counter() < deadline:
        t = nvml.read_telemetry_tick().get("temp_c")
        if t is None or t <= target_temp:
            return False
        time.sleep(1.0)
    return True


# Stats, Speedup, Footnotes, and Report Rendering


def summarize_latencies(samples_ms: list[float]) -> dict[str, Any]:
    if not samples_ms:
        return {
            "n": 0,
            "mean_ms": None,
            "std_ms": None,
            "p50_ms": None,
            "min_ms": None,
            "max_ms": None,
            "cv_pct": None,
        }
    mean_v = statistics.mean(samples_ms)
    std_v = statistics.stdev(samples_ms) if len(samples_ms) >= 2 else None
    p50_v = statistics.median(samples_ms)
    cv_v = (std_v / mean_v * 100.0) if (std_v is not None and mean_v > 0.0) else None
    return {
        "n": len(samples_ms),
        "mean_ms": mean_v,
        "std_ms": std_v,
        "p50_ms": p50_v,
        "min_ms": min(samples_ms),
        "max_ms": max(samples_ms),
        "cv_pct": cv_v,
    }


@dataclass
class BenchCellResult:
    table: str  # "e2e" | "compute"
    model_key: str
    model_display: str
    runtime: str  # geru | llamacpp | tei | vllm
    runtime_display: str
    device: str  # cpu | cuda | vulkan
    track: str  # "8-bit" | "BF16" | "FP16" | "FP32"
    exec_mode: str  # native | docker
    lat_32t_mean_ms: float | None = None
    lat_32t_std_ms: float | None = None
    lat_32t_p50_ms: float | None = None
    lat_32t_min_ms: float | None = None
    lat_32t_max_ms: float | None = None
    lat_32t_cv_pct: float | None = None
    lat_32t_n_measured: int | None = None
    lat_512t_mean_ms: float | None = None
    lat_512t_std_ms: float | None = None
    lat_512t_p50_ms: float | None = None
    lat_512t_min_ms: float | None = None
    lat_512t_max_ms: float | None = None
    lat_512t_cv_pct: float | None = None
    lat_512t_n_measured: int | None = None
    cold_ttfe_ms: float | None = None
    cold_ttfe_std_ms: float | None = None
    cold_ttfe_p50_ms: float | None = None
    cold_ttfe_min_ms: float | None = None
    cold_ttfe_max_ms: float | None = None
    cold_ttfe_cv_pct: float | None = None
    cold_ttfe_n_measured: int | None = None
    cold_regime: str = "N/A"
    mincore_resident_pct: float | None = None
    jit_cache_mode: str = "warm_preflight"
    container_start_ms: float | None = None
    peak_ram_mib: float | None = None
    window_peak_ram_mib: float | None = None
    ram_metric: str = "N/A"
    peak_vram_mib: float | None = None
    window_peak_vram_mib: float | None = None
    vram_attribution: str = "N/A"
    start_temp_c: float | None = None
    end_temp_c: float | None = None
    cooldown_timed_out: bool = False
    active_sm_clock_mhz: float | None = None
    steal_pct: float | None = None
    cosine_parity: float | None = None
    cosine_ref_label: str = "N/A"
    sts_spearman: float | None = None
    scifact_ndcg10: float | None = None
    parity_gate: str = "NOT RUN"  # PASS | FAIL | NOT RUN
    pack_flags: str = ""
    artifact_origin: str = "local_convert_from_hf_safetensors"
    artifact_sha256: str | None = None
    max_ram_mb: int | None = None
    peak_ram_32t_mib: float | None = None
    peak_ram_512t_mib: float | None = None
    peak_vram_32t_mib: float | None = None
    peak_vram_512t_mib: float | None = None
    samples_32t_ms: list[float] = field(default_factory=list)
    samples_512t_ms: list[float] = field(default_factory=list)
    samples_cold_ms: list[float] = field(default_factory=list)
    server_timing_source: str = "none"
    server_timing_32t_ms: list[float] = field(default_factory=list)
    server_timing_512t_ms: list[float] = field(default_factory=list)
    status: str = "OK"  # OK | OOM | SKIP | ERROR
    notes: str = ""
    speedup_32t: float | None = None
    speedup_32t_p50: float | None = None
    speedup_512t: float | None = None
    speedup_512t_p50: float | None = None
    cold_speedup: float | None = None
    cold_speedup_p50: float | None = None
    isoclk_delta_pct: float | None = None


@dataclass
class MemorySweepRow:
    model_key: str
    model_display: str
    model_size_mib: float
    ram_cap: str  # "auto" or integer MiB string
    peak_ram_mib: float | None = None
    ram_metric: str = "N/A"
    lat_512t_mean_ms: float | None = None
    lat_512t_std_ms: float | None = None
    lat_512t_n_measured: int | None = None
    status: str = "OK"
    notes: str = ""


def _fmt(val: float | None, fmt: str = "{:.2f}") -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    return fmt.format(val)


def _fmt_mean_sd(mean: float | None, sd: float | None) -> str:
    if mean is None or not math.isfinite(mean):
        return "N/A"
    if sd is None or not math.isfinite(sd):
        return f"{mean:.2f} +/- N/A"
    return f"{mean:.2f} +/- {sd:.2f}"


def _is_skewed(mean: float | None, p50: float | None) -> bool:
    return bool(
        mean is not None
        and p50 is not None
        and mean > 0.0
        and abs(mean - p50) / mean > 0.05
    )


def _fmt_speedup(mean_sp: float | None, p50_sp: float | None, show_p50: bool) -> str:
    if mean_sp is None or not math.isfinite(mean_sp):
        return "N/A"
    if show_p50 and p50_sp is not None and math.isfinite(p50_sp):
        return f"{mean_sp:.2f}x (p50: {p50_sp:.2f}x)"
    return f"{mean_sp:.2f}x"


def compute_speedups_and_isoclk(
    cells: list[BenchCellResult],
    runtime_order: list[str] | None = None,
) -> None:
    """Compute intra-track warm speedups, intra-track+intra-exec cold speedups, and IsoClk drift."""
    order_rank = {rt: i for i, rt in enumerate(runtime_order or [])}

    def _sort_key(c: BenchCellResult) -> int:
        return order_rank.get(c.runtime, 999)

    # Warm Speedup: strictly per (table, model_key, device, track) in CLI --runtimes declaration order
    track_groups: dict[tuple[str, str, str, str], list[BenchCellResult]] = {}
    for c in cells:
        track_groups.setdefault((c.table, c.model_key, c.device, c.track), []).append(c)

    for _key, grp in track_groups.items():
        ordered = sorted(grp, key=_sort_key)
        runnable_32 = [x for x in ordered if x.status in ("OK", "OOM") and x.lat_32t_mean_ms and x.lat_32t_mean_ms > 0.0]
        if len(runnable_32) >= 2:
            base32 = runnable_32[0]
            for c in runnable_32:
                assert base32.lat_32t_mean_ms and c.lat_32t_mean_ms
                c.speedup_32t = base32.lat_32t_mean_ms / c.lat_32t_mean_ms
                if base32.lat_32t_p50_ms and c.lat_32t_p50_ms and c.lat_32t_p50_ms > 0.0:
                    c.speedup_32t_p50 = base32.lat_32t_p50_ms / c.lat_32t_p50_ms

        runnable_512 = [x for x in ordered if x.status in ("OK", "OOM") and x.lat_512t_mean_ms and x.lat_512t_mean_ms > 0.0]
        if len(runnable_512) >= 2:
            base512 = runnable_512[0]
            for c in runnable_512:
                assert base512.lat_512t_mean_ms and c.lat_512t_mean_ms
                c.speedup_512t = base512.lat_512t_mean_ms / c.lat_512t_mean_ms
                if base512.lat_512t_p50_ms and c.lat_512t_p50_ms and c.lat_512t_p50_ms > 0.0:
                    c.speedup_512t_p50 = base512.lat_512t_p50_ms / c.lat_512t_p50_ms

    # Cold Speedup: strictly intra-track + intra-exec per (table, model_key, device, track, exec_mode)
    cold_groups: dict[tuple[str, str, str, str, str], list[BenchCellResult]] = {}
    for c in cells:
        cold_groups.setdefault((c.table, c.model_key, c.device, c.track, c.exec_mode), []).append(c)

    for _key, grp in cold_groups.items():
        ordered = sorted(grp, key=_sort_key)
        runnable_cold = [x for x in ordered if x.status in ("OK", "OOM") and x.cold_ttfe_ms and x.cold_ttfe_ms > 0.0]
        if len(runnable_cold) >= 2:
            base_cold = runnable_cold[0]
            for c in runnable_cold:
                assert base_cold.cold_ttfe_ms and c.cold_ttfe_ms
                c.cold_speedup = base_cold.cold_ttfe_ms / c.cold_ttfe_ms
                if base_cold.cold_ttfe_p50_ms and c.cold_ttfe_p50_ms and c.cold_ttfe_p50_ms > 0.0:
                    c.cold_speedup_p50 = base_cold.cold_ttfe_p50_ms / c.cold_ttfe_p50_ms

    # IsoClk: within each (table, model_key, device) cell using first runnable GPU clock in CLI order
    dev_groups: dict[tuple[str, str, str], list[BenchCellResult]] = {}
    for c in cells:
        dev_groups.setdefault((c.table, c.model_key, c.device), []).append(c)

    for (_tbl, _mkey, dev), grp in dev_groups.items():
        if dev not in ("cuda", "vulkan"):
            continue
        ordered = sorted(grp, key=_sort_key)
        ref_cell = next(
            (x for x in ordered if x.status == "OK" and x.active_sm_clock_mhz and x.active_sm_clock_mhz > 0.0),
            None,
        )
        if ref_cell and ref_cell.active_sm_clock_mhz:
            ref_clk = ref_cell.active_sm_clock_mhz
            for c in ordered:
                if c.active_sm_clock_mhz and c.active_sm_clock_mhz > 0.0:
                    c.isoclk_delta_pct = abs(c.active_sm_clock_mhz - ref_clk) / ref_clk * 100.0


def _cell_tags(c: BenchCellResult) -> list[str]:
    tags: list[str] = []
    if c.status in ("OOM", "SKIP", "ERROR"):
        tags.append(c.status)
    if c.track != "8-bit":
        tags.append("[CROSS-TRACK]")
    if c.exec_mode == "docker":
        tags.append("[CROSS-EXEC]")
    if c.lat_32t_cv_pct is not None and c.lat_32t_cv_pct > 10.0:
        tags.append("CV_32t>10%")
    if c.lat_512t_cv_pct is not None and c.lat_512t_cv_pct > 10.0:
        tags.append("CV_512t>10%")
    if c.cold_ttfe_cv_pct is not None and c.cold_ttfe_cv_pct > 10.0:
        tags.append("CV_cold>10%")
    if _is_skewed(c.lat_32t_mean_ms, c.lat_32t_p50_ms):
        tags.append("|Mean-p50|_32t>5%")
    if _is_skewed(c.lat_512t_mean_ms, c.lat_512t_p50_ms):
        tags.append("|Mean-p50|_512t>5%")
    if _is_skewed(c.cold_ttfe_ms, c.cold_ttfe_p50_ms):
        tags.append("|Mean-p50|_cold>5%")
    if c.isoclk_delta_pct is not None and c.isoclk_delta_pct > 2.0:
        tags.append(f"IsoClk>{c.isoclk_delta_pct:.1f}%")
    if c.steal_pct is not None and c.steal_pct > 1.0:
        tags.append(f"Steal={c.steal_pct:.1f}%")
    if c.cooldown_timed_out:
        tags.append("CooldownTimeout")
    return tags


def _fmt_lat(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return f"{val:.2f}" if val < 10.0 else f"{val:.1f}"


def _fmt_lat_mean_sd(mean: float | None, sd: float | None) -> str:
    if mean is None or not math.isfinite(mean):
        return "-"
    dec = 2 if mean < 10.0 else 1
    m_s = f"{mean:.{dec}f}"
    if sd is None or not math.isfinite(sd):
        return f"{m_s} \u00b1 N/A"
    return f"{m_s} \u00b1 {sd:.{dec}f}"


def _fmt_cos_mean_sd(mean: float | None, sd: float | None) -> str:
    if mean is None or not math.isfinite(mean):
        return "-"
    if sd is None or not math.isfinite(sd):
        return f"{mean:.6f} \u00b1 N/A"
    return f"{mean:.6f} \u00b1 {sd:.6f}"


def _fmt_cos_val(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return f"{val:.6f}"


def _fmt_ram_val(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return f"{val:.1f}"


def _fmt_signed_pct(cand: float | None, base: float | None) -> str:
    if cand is None or base is None or not math.isfinite(cand) or not math.isfinite(base) or base <= 0.0:
        return "-"
    pct = (cand - base) / base * 100.0
    return f"{pct:+.1f}%"


def _fmt_ratio(base_val: float | None, target_val: float | None) -> str:
    if (
        base_val is None
        or target_val is None
        or not math.isfinite(base_val)
        or not math.isfinite(target_val)
        or target_val <= 0.0
    ):
        return "-"
    return f"{base_val / target_val:.2f}x"


def _fmt_mteb_val(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return f"{val:.2f}"


def _fmt_mteb_delta(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return f"{val:+.2f}"


def _fmt_mteb_with_delta(score: float | None, delta: float | None) -> str:
    if score is None or not math.isfinite(score):
        return "-"
    if delta is None or not math.isfinite(delta):
        return f"{score:.2f}"
    return f"{score:.2f} ({delta:+.2f})"


def _ram_metric_label(raw: str) -> str:
    mapping = {
        "working_set": "Windows WorkingSet",
        "pss": "Linux PSS",
        "status_vmrss": "Linux VmRSS",
        "cgroup_memstat_first_touch_caveat": "cgroup anon+file_mapped",
        "uss": "macOS USS",
        "rss": "macOS RSS",
    }
    return mapping.get(raw, raw)


def _vram_metric_label(raw: str) -> str:
    mapping = {
        "d3dkmt_dedicated": "Windows D3DKMT dedicated VRAM",
        "nvml_pid_tree": "NVML per-PID",
        "nvml_exclusive_gpu_delta": "NVML exclusive GPU delta",
    }
    return mapping.get(raw, raw)


def _cold_regime_label(raw: str, *, concise: bool = False) -> str:
    if concise:
        mapping = {
            "process_cold_warm_cache": "warm OS cache",
            "disk_cold_verified": "evicted OS cache (verified)",
            "system_cold_global_purge": "system standby purge",
            "mixed": "mixed per-runtime OS cache state",
            "disabled": "disabled",
        }
        return mapping.get(raw, raw)
    mapping = {
        "process_cold_warm_cache": "fresh process, warm OS cache",
        "disk_cold_verified": "fresh process, evicted OS cache (verified)",
        "system_cold_global_purge": "fresh process, system standby purge",
        "mixed": "mixed per-runtime OS cache state",
        "disabled": "disabled",
    }
    return mapping.get(raw, raw)


def _aggregate_cold_regimes(regimes: Sequence[str]) -> str:
    """Return a verified cold regime only when every repetition achieved it."""
    if not regimes:
        return "process_cold_warm_cache"
    unique = set(regimes)
    if unique == {"disk_cold_verified"}:
        return "disk_cold_verified"
    if unique == {"system_cold_global_purge"}:
        return "system_cold_global_purge"
    return "process_cold_warm_cache"


def _summarize_cold_regime_label(
    cells: Sequence[BenchCellResult],
    fallback_cold_regime: str,
    *,
    concise: bool = False,
) -> str:
    """Summarize cold-start OS cache state across active runtimes without silent overwrites."""
    by_rt_raw: dict[str, list[str]] = {}
    for c in cells:
        raw = c.cold_regime
        if not raw or raw in ("N/A", "disabled"):
            continue
        by_rt_raw.setdefault(c.runtime, []).append(raw)
    if not by_rt_raw:
        return _cold_regime_label(fallback_cold_regime, concise=concise)
    by_rt = {rt: _aggregate_cold_regimes(regs) for rt, regs in by_rt_raw.items()}
    unique_vals = list(dict.fromkeys(by_rt.values()))
    if len(unique_vals) == 1:
        return _cold_regime_label(unique_vals[0], concise=concise)
    return "; ".join(
        f"{_RUNTIME_LABEL_DISPLAY.get(rt, rt)}: {_cold_regime_label(reg, concise=concise)}"
        for rt, reg in by_rt.items()
    )


def _summarize_cold_regime_for_payload(
    cells: Sequence[BenchCellResult],
    eff_cold_reps: int,
) -> tuple[str, dict[str, str]]:
    """Aggregate per-runtime cold regimes for results.json without last-writer overwrite."""
    if eff_cold_reps <= 0:
        return "disabled", {}
    by_rt_raw: dict[str, list[str]] = {}
    for c in cells:
        if c.table != "e2e" or not c.cold_regime or c.cold_regime in ("N/A", "disabled"):
            continue
        by_rt_raw.setdefault(c.runtime, []).append(c.cold_regime)
    if not by_rt_raw:
        return "process_cold_warm_cache", {}
    by_rt = {rt: _aggregate_cold_regimes(regs) for rt, regs in by_rt_raw.items()}
    unique_vals = list(dict.fromkeys(by_rt.values()))
    if len(unique_vals) == 1:
        return unique_vals[0], by_rt
    return "mixed", by_rt


def _jit_cache_label(raw: str) -> str:
    mapping = {
        "warm_preflight": "warm GPU kernel cache",
        "disabled_isolated": "isolated empty JIT cache",
    }
    return mapping.get(raw, raw)


_RUNTIME_LABEL_DISPLAY: dict[str, str] = {
    "llamacpp": "llama.cpp",
    "tei": "TEI",
    "vllm": "vLLM",
    "geru": "GERu",
}


_SHORT_MODEL_LABELS: dict[str, str] = {
    "harrier": "0.6B",
    "qwen3_4b": "4B",
    "qwen3_8b": "8B",
}


def _short_model_label(model_key: str, manifest_models: dict[str, Any]) -> str:
    if model_key in _SHORT_MODEL_LABELS:
        return _SHORT_MODEL_LABELS[model_key]
    meta = manifest_models.get(model_key) or {}
    return str(meta.get("display_name") or model_key)


def _fmt_count(val: Any) -> str:
    if val is None:
        return "-"
    try:
        return f"{int(val):,}"
    except (TypeError, ValueError):
        return str(val)


def _summarize_metric_labels(cells: list[BenchCellResult], *, kind: str) -> str:
    by_rt: dict[str, str] = {}
    for c in cells:
        raw = c.ram_metric if kind == "ram" else c.vram_attribution
        if not raw or raw in ("N/A", "none"):
            continue
        lbl = _ram_metric_label(raw) if kind == "ram" else _vram_metric_label(raw)
        by_rt[c.runtime] = lbl
    if not by_rt:
        return "Windows WorkingSet / Linux PSS" if kind == "ram" else "Windows D3DKMT / NVML"
    unique_vals = list(dict.fromkeys(by_rt.values()))
    if len(unique_vals) == 1:
        return unique_vals[0]
    return "; ".join(f"{_RUNTIME_LABEL_DISPLAY.get(rt, rt)}: {lbl}" for rt, lbl in by_rt.items())


def _format_e2e_n_label(cells: Sequence[Any], fallback_reps: int) -> str:
    """Format exact measured sample count or adaptive range across e2e or sweep rows."""
    n_vals = [
        int(v)
        for c in cells
        if getattr(c, "status", "OK") == "OK"
        for v in (getattr(c, "lat_32t_n_measured", None), getattr(c, "lat_512t_n_measured", None))
        if v and v > 0
    ]
    if not n_vals:
        return f"n={fallback_reps}"
    lo, hi = min(n_vals), max(n_vals)
    if lo == hi:
        return f"n={lo}"
    return f"n={lo}-{hi} (adaptive >=250 ms)"


def _format_compute_n_label(cells: Sequence[BenchCellResult], fallback_reps: int) -> str:
    """Format fixed sample count for compute-only tables."""
    n_vals = [
        int(v)
        for c in cells
        if c.status == "OK"
        for v in (c.lat_32t_n_measured, c.lat_512t_n_measured)
        if v and v > 0
    ]
    if not n_vals:
        return f"n={fallback_reps} fixed"
    lo, hi = min(n_vals), max(n_vals)
    if lo == hi:
        return f"n={lo} fixed"
    return f"n={lo}-{hi} fixed"


def _canonical_runtime_from_parity_id(rt_id: str) -> str:
    if rt_id.startswith("geru"):
        return "geru"
    if rt_id.startswith("llamacpp"):
        return "llamacpp"
    if rt_id.startswith("tei"):
        return "tei"
    if rt_id.startswith("vllm"):
        return "vllm"
    return rt_id


def _resolve_mteb_backend_key(mteb_backends: list[str], rt: str) -> str | None:
    candidates = {
        "pytorch": ("pytorch_bf16", "pytorch_fp32"),
        "tei": ("tei_fp16", "tei"),
        "vllm": ("vllm_bf16", "vllm_fp16", "vllm"),
        "llamacpp": ("llamacpp_q8_0", "llamacpp"),
        "geru": ("geru",),
    }.get(rt, (rt,))
    for cand in candidates:
        if cand in mteb_backends:
            return cand
    return None


def _build_env_header_lines(
    *,
    plan: PreflightPlan,
    device_mode: str,
    reproduce_cmd: str,
    comment: str,
    warmup: int,
    reps: int,
    cold_reps: int,
    cold_regime: str,
    bounded_caps_str: str | None,
    jit_cache_mode: str,
    vllm_util: float,
    oracle_device: str,
    mteb_version: str | None,
    has_tei: bool,
    has_vllm: bool,
    utc_now_str: str,
    has_geru: bool = True,
    has_lcpp: bool = True,
    geru_pack_flags: str = "",
    fixed_reps: bool = False,
    cold_regime_label_override: str | None = None,
) -> list[str]:
    title = "# GERu CPU Benchmarks" if device_mode == "cpu" else "# GERu GPU Benchmarks"
    lines: list[str] = [title, ""]
    if comment.strip():
        lines.append(scrub_text(comment.strip()))
        lines.append("")

    build_info = (plan.doctor_report or {}).get("build") or {}
    geru_ver = plan.geru_version or str(build_info.get("version") or "0.1.0")
    lcpp_v = plan.versions.get("llamacpp", {})
    lcpp_tag = f"{lcpp_v.get('release_tag', 'v1.1.1')} / {lcpp_v.get('build_tag', 'b12977')}"
    tei_v = plan.versions.get("tei", {})
    vllm_v = plan.versions.get("vllm", {})
    py_ver = plan.python_stack.get("python") or platform.python_version()
    torch_ver = plan.python_stack.get("torch") or "N/A"
    tf_ver = plan.python_stack.get("transformers") or "N/A"
    vllm_dtype_label = "FP16" if plan.gpu_dtype == "float16" else "BF16"

    lines.append("## Environment & Run Details")
    lines.append("")
    lines.append(f"- **Timestamp:** {utc_now_str}")
    lines.append(f"- **OS & Kernel:** {scrub_text(plan.os_label)}")
    lines.append(
        f"- **CPU & Threads:** {scrub_text(plan.cpu_brand)} ({plan.isa_label}, "
        f"{plan.physical_cores}C/{plan.logical_threads}T, {plan.threads} worker threads)"
    )
    lines.append(
        f"- **System RAM & Storage:** {plan.host_total_ram_mib / 1024.0:.1f} GiB RAM, {plan.storage_class}"
    )

    if device_mode == "cuda" and plan.cuda_gpus:
        g = next((item for item in plan.cuda_gpus if item.get("ordinal") == plan.nvml_pci_idx), None)
        if g is None:
            g = plan.cuda_gpus[min(plan.gpu_device_idx, len(plan.cuda_gpus) - 1)]
        gpu_meta = (plan.doctor_report or {}).get("gpu") or {}
        drv_ver = str(gpu_meta.get("nvml_driver_version") or g.get("driver_model") or "N/A")
        cuda_drv = gpu_meta.get("cuda_driver_api_version")
        cuda_drv_s = f"{int(cuda_drv) // 1000}.{(int(cuda_drv) % 1000) // 10}" if isinstance(cuda_drv, (int, float)) and cuda_drv else "N/A"
        cuda_rt = plan.python_stack.get("cuda_runtime")
        cuda_rt_clause = f", CUDA Runtime {cuda_rt}" if cuda_rt else ""
        lines.append(
            f"- **CUDA GPU:** {g.get('name')} ({g.get('sm_version')}, "
            f"{float(g.get('total_vram_mib', 0.0)):.0f} MiB VRAM, NVIDIA Driver {drv_ver}, "
            f"CUDA Driver API {cuda_drv_s}{cuda_rt_clause})"
        )
    elif device_mode == "vulkan" and plan.vulkan_gpus:
        g = plan.vulkan_gpus[min(plan.gpu_device_idx, len(plan.vulkan_gpus) - 1)]
        lines.append(
            f"- **Vulkan GPU:** {g.get('name')} ({g.get('vendor')}, "
            f"{float(g.get('dedicated_vram_mib', 0.0)):.0f} MiB VRAM, Vulkan {g.get('api_version')}, wgpu Vulkan)"
        )

    rt_parts: list[str] = []
    if has_geru:
        quant_layout = "INT8 group-128" if "--no-fast-per-row" in (geru_pack_flags or "").split() else "INT8 per-row"
        rt_parts.append(f"GERu {geru_ver} (rustc {plan.rustc_version}, release, {quant_layout})")
    if has_lcpp:
        rt_parts.append(f"llama.cpp {lcpp_tag}")
    if device_mode == "cuda":
        if has_tei:
            rt_parts.append(
                f"TEI (HuggingFace Text Embeddings Inference) {tei_v.get('version', '1.10.1')} (--dtype {plan.tei_dtype}, {plan.tei_gpu_image})"
            )
        if has_vllm:
            rt_parts.append(f"vLLM v{vllm_v.get('version', '0.34.0')} ({vllm_dtype_label})")
    rt_parts.append(f"PyTorch {torch_ver} / transformers {tf_ver} (oracle device: {oracle_device})")
    if mteb_version:
        rt_parts.append(f"mteb {mteb_version}")
    rt_parts.append(f"Python {py_ver}")
    rt_line = ", ".join(rt_parts)
    lines.append(f"- **Runtimes & Toolchain:** {rt_line}")

    iface_parts: list[str] = []
    if has_geru:
        iface_parts.append("GERu end-to-end text and cold-start runs execute in-process via CLI")
    if has_lcpp:
        iface_parts.append("llama.cpp end-to-end text and cold-start runs execute via llama-server over local HTTP/1.1")
    if has_tei or has_vllm:
        http_extra: list[str] = []
        if has_tei:
            http_extra.append(f"TEI ({plan.exec_mode})")
        if has_vllm:
            http_extra.append(f"vLLM OpenAI HTTP server ({plan.exec_mode})")
        http_verb = "runs" if len(http_extra) == 1 else "run"
        iface_parts.append(f"{' and '.join(http_extra)} {http_verb} over local HTTP/1.1")
    cmp_tools: list[str] = []
    if has_lcpp:
        cmp_tools.append("llama-bench")
    if has_geru:
        cmp_tools.append("geru-benchmark --mode compare")
    if cmp_tools:
        cmp_verb = "runs" if len(cmp_tools) == 1 else "run"
        iface_parts.append(f"{' and '.join(cmp_tools)} {cmp_verb} compute-only without HTTP or tokenization")
    if device_mode == "cuda" and not has_tei and not has_vllm and "windows" in plan.os_label.lower():
        if has_lcpp and has_geru:
            win_nat_desc = "llama.cpp and GERu"
        elif has_geru:
            win_nat_desc = "GERu"
        else:
            win_nat_desc = "llama.cpp"
        iface_parts.append(
            f"Windows CUDA evaluates native {win_nat_desc} only (Linux-only HTTP serving baselines require Linux)"
        )
    lines.append(f"- **Execution Interface:** {'; '.join(iface_parts)}.")

    cold_regime_label = cold_regime_label_override or _cold_regime_label(cold_regime)
    jit_cache_label = _jit_cache_label(jit_cache_mode)
    warmup_label = (
        f"{warmup} warmup iterations (200 ms settle on end-to-end text; 0 ms on compute-only)"
        if warmup >= 2
        else f"{warmup} warmup iteration{'s' if warmup != 1 else ''} (0 ms settle)"
    )
    reps_label = (
        f"at least {reps} measured repetitions (adaptive >=250 ms up to 200 for end-to-end text), {reps} fixed for compute-only"
        if (warmup >= 2 and not fixed_reps)
        else f"{reps} fixed measured repetition{'s' if reps != 1 else ''}"
    )
    sched_parts = [
        warmup_label,
        reps_label,
        f"{cold_reps} cold-start runs ({cold_regime_label})",
    ]
    if device_mode == "cpu" and bounded_caps_str:
        sched_parts.append(f"bounded --max-ram-mb: {bounded_caps_str}")
    if device_mode != "cpu":
        sched_parts.append(f"GPU JIT cache: {jit_cache_label}")
        if has_vllm:
            sched_parts.append(f"vLLM --gpu-memory-utilization={vllm_util}")
    lines.append(f"- **Run Settings:** {', '.join(sched_parts)}")
    lines.append("")
    lines.append("```bash")
    lines.append(reproduce_cmd)
    lines.append("```")
    lines.append("")
    return lines


def _ordered_model_entries(
    plan: PreflightPlan,
    manifest_models: dict[str, Any],
    *,
    blocklist: dict[str, Any] | None = None,
) -> list[tuple[str, str, str | None]]:
    """Return `[(model_key, display_name, skip_reason_or_None)]` covering selected + skipped models."""
    skipped_map = {
        mk: scrub_text(reason, blocklist=blocklist)
        for mk, reason in plan.skipped_models
    }
    selected_set = set(plan.selected_models)
    out: list[tuple[str, str, str | None]] = []
    for mk, meta in manifest_models.items():
        if mk in selected_set or mk in skipped_map:
            out.append((mk, str(meta["display_name"]), skipped_map.get(mk)))
    for mk in plan.selected_models:
        if mk not in manifest_models:
            out.append((mk, mk, None))
    return out


def _render_parity_tables_common(
    *,
    device_mode: str,
    model_entries: list[tuple[str, str, str | None]],
    e2e_cells: list[BenchCellResult],
    parity_rows: list[dict[str, Any]],
    mteb_data: dict[str, Any] | None,
    active_runtimes: list[str],
    vllm_dtype_label: str,
    oracle_device: str,
    summary_only: bool,
) -> list[str]:
    """Render Parity Highlight or Detailed Tail + MTEB + Cross-Index tables."""
    lines: list[str] = []
    parity_map: dict[tuple[str, str], dict[str, Any]] = {}
    for row in parity_rows:
        rt_canon = _canonical_runtime_from_parity_id(str(row.get("runtime_id", "")))
        parity_map[(str(row.get("model_key", "")), rt_canon)] = row

    mteb_models = (mteb_data or {}).get("models") or {}
    mteb_backends = list((mteb_data or {}).get("backends") or [])
    mteb_oracle = str((mteb_data or {}).get("oracle_backend") or "pytorch_bf16")
    mteb_ver = str((mteb_data or {}).get("mteb_version") or "N/A")
    mteb_tasks = list((mteb_data or {}).get("tasks") or [t for t, _, _ in MTEB_11_ORDER])

    n_prompts_vals = [int(r.get("n_prompts") or r.get("expected_count") or 0) for r in parity_rows if r.get("n_prompts") or r.get("expected_count")]
    n_prompts = max(n_prompts_vals) if n_prompts_vals else 451
    n_long_vals = [int(r.get("n_long") or (r.get("pillar2_long_context") or {}).get("expected_count") or 0) for r in parity_rows]
    n_long = max(n_long_vals) if n_long_vals and max(n_long_vals) > 0 else 9
    total_n_uniq_vals = [int(m.get("total_n_unique") or 0) for m in mteb_models.values()]
    total_n_unique = max(total_n_uniq_vals) if total_n_uniq_vals and max(total_n_uniq_vals) > 0 else 0
    total_uniq_str = f"{total_n_unique:,}" if total_n_unique > 0 else "all evaluated"

    rt_specs: list[tuple[str, str, str]] = [("pytorch", "PyTorch", "BF16")]
    if device_mode == "cpu":
        if "llamacpp" in active_runtimes:
            rt_specs.append(("llamacpp", "llama.cpp", "Q8_0"))
        if "geru" in active_runtimes:
            rt_specs.append(("geru", "GERu", "INT8"))
    else:
        if "tei" in active_runtimes:
            rt_specs.append(("tei", "TEI", "FP16"))
        if "vllm" in active_runtimes:
            rt_specs.append(("vllm", "vLLM", vllm_dtype_label))
        if "llamacpp" in active_runtimes:
            rt_specs.append(("llamacpp", "llama.cpp", "Q8_0"))
        if "geru" in active_runtimes:
            rt_specs.append(("geru", "GERu", "INT8"))

    if summary_only:
        heading = "### CPU Parity" if device_mode == "cpu" else "### GPU Parity"
        lines.append(heading)
        lines.append("")
        oracle_ctx = f" (oracle execution device: {oracle_device})" if device_mode != "cpu" else ""
        if parity_rows and mteb_data:
            parity_scope = (
                f"across a custom mixed-length and adversarial corpus ({n_prompts} prompts, cosine Mean \u00b1 SD) "
                f"and a custom unweighted {len(mteb_tasks)}-task MTEB subset across 7 categories "
                "(mixed task metrics; not a full MTEB leaderboard score)"
            )
        elif parity_rows:
            parity_scope = (
                f"across a custom mixed-length and adversarial corpus ({n_prompts} prompts, cosine Mean \u00b1 SD); "
                "MTEB-11 was not run (pass --with-mteb to evaluate)"
            )
        elif mteb_data:
            parity_scope = (
                f"across 1 probe prompt (pass --with-parity for the full 451-prompt suite) "
                f"and a custom unweighted {len(mteb_tasks)}-task MTEB subset across 7 categories "
                "(mixed task metrics; not a full MTEB leaderboard score)"
            )
        else:
            parity_scope = "across 1 probe prompt (pass --with-parity for the 451-prompt suite and --with-mteb for MTEB-11)"
        lines.append(
            f"*Checked against upstream HuggingFace PyTorch BF16 checkpoints{oracle_ctx} {parity_scope}.*"
        )
        lines.append("")
        lines.append("| Model | Runtime | Precision | Cosine vs. BF16 | MTEB-11 (7 cat.) | Delta |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")

        issue_notes: list[str] = []
        geru_cos_vals: list[float] = []
        geru_cos_min_vals: list[float] = []
        geru_tok_vals: list[float] = []
        geru_sr_vals: list[float] = []
        geru_drifts: list[float] = []

        for mk, mdisp, skip_reason in model_entries:
            m_mteb = mteb_models.get(mk, {})
            suite_mean = m_mteb.get("suite_mean") or {}
            suite_delta = m_mteb.get("suite_mean_delta") or {}
            bstatus = m_mteb.get("backend_status") or {}

            for idx_r, (rt_key, rt_disp, prec_lbl) in enumerate(rt_specs):
                m_cell = mdisp if idx_r == 0 else ""
                if skip_reason is not None:
                    issue_notes.append(f"{mdisp}: {skip_reason}")
                    lines.append(f"| {m_cell} | {rt_disp} | {prec_lbl} | SKIP | SKIP | SKIP |")
                    continue

                if rt_key == "pytorch":
                    o_score = suite_mean.get(mteb_oracle)
                    lines.append(f"| {m_cell} | {rt_disp} | {prec_lbl} | 1.000000 | {_fmt_mteb_val(o_score)} | - |")
                    continue

                prow = parity_map.get((mk, rt_key))
                e2e_match = next((c for c in e2e_cells if c.model_key == mk and c.runtime == rt_key and c.max_ram_mb is None), None)
                mteb_bk = _resolve_mteb_backend_key(mteb_backends, rt_key)
                mteb_st = bstatus.get(mteb_bk, "OK") if mteb_bk else "OK"

                if prow is not None and prow.get("status") == "crashed":
                    c_err = str(prow.get("crash_error") or "")
                    lbl = "OOM" if _OOM_PATTERN.search(c_err) else "ERROR"
                    issue_notes.append(f"{mdisp} ({rt_disp}): {scrub_text(c_err[:120]) or lbl}")
                    lines.append(f"| {m_cell} | {rt_disp} | {prec_lbl} | {lbl} | {lbl} | {lbl} |")
                    continue

                if prow is not None and prow.get("cosine_mean") is not None:
                    cos_str = _fmt_cos_mean_sd(prow.get("cosine_mean"), prow.get("cosine_sd") if prow.get("cosine_sd") is not None else prow.get("cosine_std"))
                elif e2e_match is not None and e2e_match.cosine_ref_label == "BF16 Oracle" and e2e_match.cosine_parity is not None:
                    cos_str = _fmt_cos_mean_sd(e2e_match.cosine_parity, None)
                elif e2e_match is not None and e2e_match.status == "OOM":
                    cos_str = "OOM"
                    issue_notes.append(f"{mdisp} ({rt_disp}): {e2e_match.notes or 'OOM'}")
                else:
                    cos_str = "-"

                if mteb_st == "OOM":
                    mteb_s, delta_s = "OOM", "OOM"
                    issue_notes.append(f"{mdisp} ({rt_disp} MTEB): OOM")
                elif mteb_bk and mteb_bk in suite_mean:
                    mteb_s = _fmt_mteb_val(suite_mean.get(mteb_bk))
                    delta_s = _fmt_mteb_delta(suite_delta.get(mteb_bk))
                elif mteb_data is None and prow is None and e2e_match is not None and e2e_match.status == "OOM" and cos_str == "OOM":
                    mteb_s, delta_s = "OOM", "OOM"
                else:
                    mteb_s, delta_s = "-", "-"

                if rt_key == "geru" and prow is not None and prow.get("status", "ok") == "ok":
                    if prow.get("cosine_mean") is not None:
                        geru_cos_vals.append(float(prow["cosine_mean"]))
                    if prow.get("cosine_min") is not None:
                        geru_cos_min_vals.append(float(prow["cosine_min"]))
                    if prow.get("tokenizer_match_pct") is not None:
                        geru_tok_vals.append(float(prow["tokenizer_match_pct"]))
                    if prow.get("self_retrieval_at_1_pct") is not None:
                        geru_sr_vals.append(float(prow["self_retrieval_at_1_pct"]))
                    if prow.get("max_bounded_drift") is not None:
                        geru_drifts.append(float(prow["max_bounded_drift"]))

                lines.append(f"| {m_cell} | {rt_disp} | {prec_lbl} | {cos_str} | {mteb_s} | {delta_s} |")

        lines.append("")
        if issue_notes:
            lines.append("*Skipped / OOM cells excluded from aggregates: " + "; ".join(dict.fromkeys(issue_notes)) + ".*")
            lines.append("")

        if geru_cos_vals or geru_cos_min_vals or geru_tok_vals or geru_sr_vals or geru_drifts:
            min_cos_s = f"{min(geru_cos_vals):.6f}" if geru_cos_vals else "N/A"
            min_prompt_cos_clause = (
                f", min prompt cosine {min(geru_cos_min_vals):.6f}"
                if geru_cos_min_vals
                else ""
            )
            min_tok_s = f"{min(geru_tok_vals):.2f}%" if geru_tok_vals else "N/A"
            min_sr_s = f"{min(geru_sr_vals):.2f}%" if geru_sr_vals else "N/A"
            if device_mode == "cpu":
                drift_clause = f", max bounded-RAM cosine drift {max(geru_drifts):.6f}" if geru_drifts else ""
                if "llamacpp" in active_runtimes and mteb_data:
                    extra_cpu = f" (llama.cpp Q8_0 MTEB-11 is omitted on CPU due to wall-clock cost across {total_uniq_str} texts; per-runtime cosine and Self-Retrieval@1 tails are under Detailed Verification Tables below.)"
                else:
                    extra_cpu = " (Per-runtime cosine and Self-Retrieval@1 tails are under Detailed Verification Tables below.)"
                lines.append(
                    f"*GERu INT8 summary checks across evaluated models: lowest model mean cosine vs. BF16 {min_cos_s}{min_prompt_cos_clause}, "
                    f"min tokenizer match {min_tok_s}, min Self-Retrieval@1 {min_sr_s}{drift_clause}.{extra_cpu}*"
                )
            else:
                lines.append(
                    f"*GERu INT8 summary checks across evaluated models: lowest model mean cosine vs. BF16 {min_cos_s}{min_prompt_cos_clause}, "
                    f"min tokenizer match {min_tok_s}, min Self-Retrieval@1 {min_sr_s}. Per-runtime cosine and Self-Retrieval@1 tails are under Detailed Verification Tables below.*"
                )
            lines.append("")
        return lines

    # Detailed Parity Tail, Per-Task MTEB-11, Cross-Index Retrieval
    cand_rt_specs = [x for x in rt_specs if x[0] != "pytorch"]
    if parity_rows:
        lines.append("### Tail & Long-Context Cosine")
        lines.append("")
        lines.append(
            f"*Measured across {n_prompts} verification prompts (n={n_long} long inputs at 1024-4096 tokens) against upstream PyTorch BF16.*"
        )
        lines.append("")
        lines.append("| Model | Runtime | Precision | Cosine (Mean \u00b1 SD) | Cosine p01 | Cosine Min | Long Inputs (1024-4096t) | Self-Retrieval@1 |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        tail_notes: list[str] = []
        for mk, mdisp, skip_reason in model_entries:
            for idx_r, (rt_key, rt_disp, prec_lbl) in enumerate(cand_rt_specs):
                m_cell = mdisp if idx_r == 0 else ""
                if skip_reason is not None:
                    tail_notes.append(f"{mdisp}: {skip_reason}")
                    lines.append(f"| {m_cell} | {rt_disp} | {prec_lbl} | SKIP | SKIP | SKIP | SKIP | SKIP |")
                    continue
                prow = parity_map.get((mk, rt_key))
                if prow is None:
                    lines.append(f"| {m_cell} | {rt_disp} | {prec_lbl} | - | - | - | - | - |")
                    continue
                if prow.get("status") == "crashed":
                    c_err = str(prow.get("crash_error") or "")
                    lbl = "OOM" if _OOM_PATTERN.search(c_err) else "ERROR"
                    tail_notes.append(f"{mdisp} ({rt_disp}): {lbl}")
                    lines.append(f"| {m_cell} | {rt_disp} | {prec_lbl} | {lbl} | {lbl} | {lbl} | {lbl} | {lbl} |")
                    continue
                lc = prow.get("pillar2_long_context") or {}
                sr = prow.get("self_retrieval_at_1_pct")
                if sr is None:
                    sr = (prow.get("pillar4_beir") or {}).get("self_ret_at_1_pct")
                sr_s = f"{float(sr):.2f}%" if sr is not None else "-"
                lines.append(
                    f"| {m_cell} | {rt_disp} | {prec_lbl} | "
                    f"{_fmt_cos_mean_sd(prow.get('cosine_mean'), prow.get('cosine_sd') if prow.get('cosine_sd') is not None else prow.get('cosine_std'))} | "
                    f"{_fmt_cos_val(prow.get('cosine_p01'))} | {_fmt_cos_val(prow.get('cosine_min'))} | "
                    f"{_fmt_cos_mean_sd(prow.get('long_cosine_mean') if prow.get('long_cosine_mean') is not None else lc.get('mean'), prow.get('long_cosine_sd') if prow.get('long_cosine_sd') is not None else lc.get('std'))} | "
                    f"{sr_s} |"
                )
        lines.append("")
        if tail_notes:
            lines.append("*Excluded cells: " + "; ".join(dict.fromkeys(tail_notes)) + ".*")
            lines.append("")

    if mteb_data and mteb_models:
        lines.append("### Per-Task MTEB-11")
        lines.append("")
        if device_mode == "cpu":
            geru_mteb_bk = _resolve_mteb_backend_key(mteb_backends, "geru")
            extra_lcpp = (
                f"; llama.cpp Q8_0 is omitted from CPU MTEB-11 due to CPU wall-clock cost across {total_uniq_str} texts"
                if "llamacpp" in active_runtimes
                else ""
            )
            lines.append(
                f"*Evaluated on identical model-card prompts against HuggingFace PyTorch BF16 (mteb {mteb_ver}, 0-100 scale). "
                f"Paired bootstrap 95% confidence intervals (2,000 bootstrap resamples) are computed on Retrieval and STS (- where task metrics are not query/pair decomposable){extra_lcpp}.*"
            )
            lines.append("")
            for mk, mdisp, skip_reason in model_entries:
                lines.append(f"#### {mdisp}")
                lines.append("")
                if skip_reason is not None:
                    lines.append(f"*Skipped: {skip_reason}.*")
                    lines.append("")
                    continue
                m_mteb = mteb_models.get(mk, {})
                tasks_map = m_mteb.get("tasks") or {}
                bstatus = m_mteb.get("backend_status") or {}
                lines.append("| Task | Category | Metric | Texts | PyTorch BF16 | GERu INT8 (Delta) | 95% CI |")
                lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: |")
                for tname, tcat, tmet in MTEB_11_ORDER:
                    if tname not in tasks_map and tname not in mteb_tasks:
                        continue
                    tinfo = tasks_map.get(tname, {})
                    scores = tinfo.get("scores") or {}
                    deltas = tinfo.get("deltas_vs_oracle") or {}
                    cis = tinfo.get("bootstrap_ci_95") or {}
                    n_u = tinfo.get("task_n_unique")
                    n_u_s = _fmt_count(n_u)
                    o_sc = scores.get(mteb_oracle)
                    if geru_mteb_bk and bstatus.get(geru_mteb_bk) == "OOM":
                        g_cell, ci_s = "OOM", "-"
                    elif geru_mteb_bk:
                        g_cell = _fmt_mteb_with_delta(scores.get(geru_mteb_bk), deltas.get(geru_mteb_bk))
                        ci = cis.get(geru_mteb_bk)
                        ci_s = f"[{ci['ci95_lo']:+.2f}, {ci['ci95_hi']:+.2f}]" if ci is not None else "-"
                    else:
                        g_cell, ci_s = "-", "-"
                    lines.append(f"| {tname} | {tcat} | {tmet} | {n_u_s} | {_fmt_mteb_val(o_sc)} | {g_cell} | {ci_s} |")
                sm = m_mteb.get("suite_mean") or {}
                smd = m_mteb.get("suite_mean_delta") or {}
                tot_u = m_mteb.get("total_n_unique")
                g_mean_s = _fmt_mteb_with_delta(sm.get(geru_mteb_bk), smd.get(geru_mteb_bk)) if geru_mteb_bk else "-"
                lines.append(
                    f"| Mean ({len(mteb_tasks)} tasks) | All (unweighted) | - | {_fmt_count(tot_u)} | "
                    f"{_fmt_mteb_val(sm.get(mteb_oracle))} | {g_mean_s} | - |"
                )
                lines.append("")
                if geru_mteb_bk:
                    cfid = ((m_mteb.get("cosine_fidelity") or {}).get(geru_mteb_bk) or {}).get("overall") or {}
                    if cfid.get("count"):
                        sd_v = cfid.get("cosine_sd") if cfid.get("cosine_sd") is not None else cfid.get("cosine_std")
                        nerr = cfid.get("max_unit_norm_error") if cfid.get("max_unit_norm_error") is not None else cfid.get("raw_norm_max_err", 0.0)
                        nan_c = cfid.get("nan_inf_count") if cfid.get("nan_inf_count") is not None else cfid.get("non_finite_count", 0)
                        lines.append(
                            f"*Vector cosine vs. PyTorch BF16 across {_fmt_count(cfid['count'])} unique texts: "
                            f"{_fmt_cos_mean_sd(cfid.get('cosine_mean'), sd_v)} "
                            f"(p01 {_fmt_cos_val(cfid.get('cosine_p01'))}, Min {_fmt_cos_val(cfid.get('cosine_min'))}, "
                            f"max unit-norm error {nerr:.2e}, {nan_c} NaN/Inf).*"
                        )
                        lines.append("")
        else:
            # GPU Per-Task MTEB-11 (up to 8 columns)
            lines.append(
                f"*Evaluated on identical model-card prompts against HuggingFace PyTorch BF16 (mteb {mteb_ver}, 0-100 scale). "
                f"Metrics by category: Retrieval = ndcg_at_10; STS = cosine_spearman; Reranking = map_at_1000; "
                f"Classification = accuracy; Clustering = v_measure; PairClassification = max_ap; BitextMining = f1. "
                f"Parentheses show delta vs. PyTorch BF16; paired bootstrap 95% confidence intervals (2,000 bootstrap resamples) are stored in results.json.*"
            )
            lines.append("")
            active_mteb_cands: list[tuple[str, str, str]] = []
            for rt_key, rt_disp, prec_lbl in cand_rt_specs:
                bk = _resolve_mteb_backend_key(mteb_backends, rt_key)
                if bk is not None:
                    active_mteb_cands.append((rt_key, f"{rt_disp} {prec_lbl}", bk))

            for mk, mdisp, skip_reason in model_entries:
                lines.append(f"#### {mdisp}")
                lines.append("")
                if skip_reason is not None:
                    lines.append(f"*Skipped: {skip_reason}.*")
                    lines.append("")
                    continue
                m_mteb = mteb_models.get(mk, {})
                tasks_map = m_mteb.get("tasks") or {}
                bstatus = m_mteb.get("backend_status") or {}
                mteb_oom_notes: list[str] = []
                hdr = ["Task", "Category", "Texts", "PyTorch BF16"] + [f"{lbl} (Delta)" for _, lbl, _ in active_mteb_cands]
                align = [":---", ":---", ":---:", ":---:"] + [":---:"] * len(active_mteb_cands)
                lines.append("| " + " | ".join(hdr) + " |")
                lines.append("| " + " | ".join(align) + " |")
                for tname, tcat, _tmet in MTEB_11_ORDER:
                    if tname not in tasks_map and tname not in mteb_tasks:
                        continue
                    tinfo = tasks_map.get(tname, {})
                    scores = tinfo.get("scores") or {}
                    deltas = tinfo.get("deltas_vs_oracle") or {}
                    n_u = tinfo.get("task_n_unique")
                    row_cells = [tname, tcat, _fmt_count(n_u), _fmt_mteb_val(scores.get(mteb_oracle))]
                    for _rk, lbl, bk in active_mteb_cands:
                        if bstatus.get(bk) == "OOM":
                            mteb_oom_notes.append(f"{mdisp} ({lbl}): OOM")
                            row_cells.append("OOM")
                        else:
                            row_cells.append(_fmt_mteb_with_delta(scores.get(bk), deltas.get(bk)))
                    lines.append("| " + " | ".join(row_cells) + " |")
                sm = m_mteb.get("suite_mean") or {}
                smd = m_mteb.get("suite_mean_delta") or {}
                tot_u = m_mteb.get("total_n_unique")
                mean_cells = [f"Mean ({len(mteb_tasks)} tasks)", "All (unweighted)", _fmt_count(tot_u), _fmt_mteb_val(sm.get(mteb_oracle))]
                for _rk, _lbl, bk in active_mteb_cands:
                    if bstatus.get(bk) == "OOM":
                        mean_cells.append("OOM")
                    else:
                        mean_cells.append(_fmt_mteb_with_delta(sm.get(bk), smd.get(bk)))
                lines.append("| " + " | ".join(mean_cells) + " |")
                lines.append("")
                if mteb_oom_notes:
                    lines.append("*Excluded OOM / SKIP cells: " + "; ".join(dict.fromkeys(mteb_oom_notes)) + ".*")
                    lines.append("")

                cos_clauses: list[str] = []
                for _rk, lbl, bk in active_mteb_cands:
                    if bstatus.get(bk) == "OOM":
                        continue
                    cfid = ((m_mteb.get("cosine_fidelity") or {}).get(bk) or {}).get("overall") or {}
                    if cfid.get("count"):
                        sd_v = cfid.get("cosine_sd") if cfid.get("cosine_sd") is not None else cfid.get("cosine_std")
                        nerr = cfid.get("max_unit_norm_error") if cfid.get("max_unit_norm_error") is not None else cfid.get("raw_norm_max_err", 0.0)
                        nan_c = cfid.get("nan_inf_count") if cfid.get("nan_inf_count") is not None else cfid.get("non_finite_count", 0)
                        cos_clauses.append(
                            f"{lbl} {_fmt_cos_mean_sd(cfid.get('cosine_mean'), sd_v)} "
                            f"(p01 {_fmt_cos_val(cfid.get('cosine_p01'))}, Min {_fmt_cos_val(cfid.get('cosine_min'))}, "
                            f"max unit-norm error {nerr:.2e}, {nan_c} NaN/Inf)"
                        )
                if cos_clauses:
                    lines.append(
                        f"*Vector cosine vs. PyTorch BF16 across {_fmt_count(tot_u) if tot_u is not None else total_uniq_str} unique texts: "
                        + "; ".join(cos_clauses)
                        + ".*"
                    )
                    lines.append("")

        # Cross-Index Retrieval
        lines.append("### Cross-Index Retrieval")
        lines.append("")
        if device_mode == "cpu":
            geru_mteb_bk = _resolve_mteb_backend_key(mteb_backends, "geru")
            lines.append(
                "*Measures querying a stored PyTorch BF16 document index using GERu INT8 query vectors "
                "(0-100 scale; Self-Retrieval@1 checks bidirectional top-1 identity agreement).*"
            )
            lines.append("")
            lines.append("| Model | Task | Self-Retrieval@1 | Symmetric BF16 nDCG@10 | GERu INT8 -> BF16 (Delta) |")
            lines.append("| :--- | :--- | :---: | :---: | :---: |")
            for mk, mdisp, skip_reason in model_entries:
                m_mteb = mteb_models.get(mk, {})
                cir_map = ((m_mteb.get("cross_index_retrieval") or {}).get(geru_mteb_bk)) if geru_mteb_bk else {}
                cir_map = cir_map or {}
                tasks_map = m_mteb.get("tasks") or {}
                bstatus = m_mteb.get("backend_status") or {}
                for idx_t, tname in enumerate(RETRIEVAL_TASKS):
                    m_cell = mdisp if idx_t == 0 else ""
                    if skip_reason is not None:
                        lines.append(f"| {m_cell} | {tname} | SKIP | SKIP | SKIP |")
                        continue
                    if geru_mteb_bk and bstatus.get(geru_mteb_bk) == "OOM":
                        lines.append(f"| {m_cell} | {tname} | OOM | OOM | OOM |")
                        continue
                    rvals = cir_map.get(tname) or {}
                    sym = (tasks_map.get(tname) or {}).get("scores", {}).get(mteb_oracle)
                    asym = rvals.get("asymmetric_q_cand_c_oracle_ndcg10")
                    asym_d = (asym - sym) if (asym is not None and sym is not None) else None
                    sr_c2o = rvals.get("self_retrieval_at_1_cand_to_oracle_pct")
                    sr_o2c = rvals.get("self_retrieval_at_1_oracle_to_cand_pct")
                    sr_min = min(sr_c2o, sr_o2c) if (sr_c2o is not None and sr_o2c is not None) else (sr_c2o or sr_o2c)
                    sr_s = f"{sr_min:.2f}%" if sr_min is not None else "-"
                    lines.append(
                        f"| {m_cell} | {tname} | {sr_s} | {_fmt_mteb_val(sym)} | {_fmt_mteb_with_delta(asym, asym_d)} |"
                    )
            lines.append("")
        else:
            active_cir_cands: list[tuple[str, str, str]] = []
            for rt_key, rt_disp, prec_lbl in cand_rt_specs:
                bk = _resolve_mteb_backend_key(mteb_backends, rt_key)
                if bk is not None:
                    active_cir_cands.append((rt_key, f"{rt_disp} {prec_lbl}", bk))
            lines.append(
                "*Measures querying a stored PyTorch BF16 document index using candidate GPU query vectors (0-100 scale, nDCG@10).*"
            )
            lines.append("")
            hdr = ["Model", "Task", "Symmetric BF16 nDCG@10"] + [f"{lbl} -> BF16 (Delta)" for _, lbl, _ in active_cir_cands]
            align = [":---", ":---", ":---:"] + [":---:"] * len(active_cir_cands)
            lines.append("| " + " | ".join(hdr) + " |")
            lines.append("| " + " | ".join(align) + " |")
            sr_worst_by_lbl: dict[str, list[float]] = {lbl: [] for _, lbl, _ in active_cir_cands}
            cir_notes: list[str] = []
            for mk, mdisp, skip_reason in model_entries:
                m_mteb = mteb_models.get(mk, {})
                tasks_map = m_mteb.get("tasks") or {}
                bstatus = m_mteb.get("backend_status") or {}
                cir_all = m_mteb.get("cross_index_retrieval") or {}
                for idx_t, tname in enumerate(RETRIEVAL_TASKS):
                    m_cell = mdisp if idx_t == 0 else ""
                    if skip_reason is not None:
                        cir_notes.append(f"{mdisp}: {skip_reason}")
                        lines.append("| " + " | ".join([m_cell, tname, "SKIP"] + ["SKIP"] * len(active_cir_cands)) + " |")
                        continue
                    sym = (tasks_map.get(tname) or {}).get("scores", {}).get(mteb_oracle)
                    row_cells = [m_cell, tname, _fmt_mteb_val(sym)]
                    for _rk, lbl, bk in active_cir_cands:
                        if bstatus.get(bk) == "OOM":
                            cir_notes.append(f"{mdisp} ({lbl}): OOM")
                            row_cells.append("OOM")
                            continue
                        rvals = (cir_all.get(bk) or {}).get(tname) or {}
                        asym = rvals.get("asymmetric_q_cand_c_oracle_ndcg10")
                        asym_d = (asym - sym) if (asym is not None and sym is not None) else None
                        row_cells.append(_fmt_mteb_with_delta(asym, asym_d))
                        for sr_k in ("self_retrieval_at_1_cand_to_oracle_pct", "self_retrieval_at_1_oracle_to_cand_pct"):
                            if rvals.get(sr_k) is not None:
                                sr_worst_by_lbl[lbl].append(float(rvals[sr_k]))
                    lines.append("| " + " | ".join(row_cells) + " |")
            lines.append("")
            if cir_notes:
                lines.append("*Excluded OOM / SKIP cells: " + "; ".join(dict.fromkeys(cir_notes)) + ".*")
                lines.append("")
            sr_parts = [
                f"{lbl} {min(vals):.2f}%"
                for lbl, vals in sr_worst_by_lbl.items()
                if vals
            ]
            if sr_parts:
                lines.append(
                    "*Worst-case Self-Retrieval@1 across evaluated retrieval tasks: " + ", ".join(sr_parts) + ".*"
                )
                lines.append("")

    return lines


def _assert_report_clean(md_text: str) -> None:
    """Enforce zero em-dashes, zero en-dashes, zero HTML, and zero promotional adjectives."""
    assert "\u2014" not in md_text, "Generated report contains forbidden em-dash"
    assert "\u2013" not in md_text, "Generated report contains forbidden en-dash"
    assert "<table" not in md_text.lower() and "<div" not in md_text.lower(), "Generated report contains HTML"
    lowered = md_text.lower()
    for w in _FORBIDDEN_PROSE_WORDS:
        assert not re.search(r"\b" + re.escape(w) + r"\b", lowered), f"Generated report contains promotional/AI-tell word: {w}"


def render_cpu_report(
    *,
    plan: PreflightPlan,
    cells: list[BenchCellResult],
    memory_sweep: list[MemorySweepRow],
    reproduce_cmd: str,
    comment: str,
    warmup: int,
    reps: int,
    cold_reps: int,
    cold_regime: str,
    bounded_caps: dict[str, int],
    geru_pack_flags: str = "",
    parity_rows: list[dict[str, Any]] | None = None,
    mteb_data: dict[str, Any] | None = None,
    utc_now_str: str | None = None,
    fixed_reps: bool = False,
    blocklist: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Render standalone `cpu_report.md` and return `(full_report_md, summary_md)`."""
    bl = blocklist or _build_privacy_blocklist()
    manifest_models = load_manifest()["models"]
    model_entries = _ordered_model_entries(plan, manifest_models, blocklist=bl)
    cpu_e2e = [c for c in cells if c.table == "e2e" and c.device == "cpu"]
    cpu_cmp = [c for c in cells if c.table == "compute" and c.device == "cpu"]
    has_lcpp = "llamacpp" in plan.runtimes
    has_geru = "geru" in plan.runtimes
    has_bounded = any(c.runtime == "geru" and c.max_ram_mb is not None for c in cpu_e2e)
    bounded_caps_str = (
        ", ".join(
            f"{_short_model_label(k, manifest_models)}: {bounded_caps[k]} MiB"
            for k in plan.selected_models
            if k in bounded_caps
        )
        if has_bounded
        else None
    )
    ram_metric = _summarize_metric_labels(cpu_e2e, kind="ram")
    cold_regime_header = _summarize_cold_regime_label(cpu_e2e, cold_regime, concise=False)
    cold_regime_concise = _summarize_cold_regime_label(cpu_e2e, cold_regime, concise=True)
    lcpp_v = plan.versions.get("llamacpp", {})
    lcpp_ver = f"llama.cpp {lcpp_v.get('release_tag', 'v1.1.1')} ({lcpp_v.get('build_tag', 'b12977')})"
    oracle_device = next((str(r.get("oracle_device")) for r in (parity_rows or []) if r.get("oracle_device")), "cpu")
    mteb_ver = str((mteb_data or {}).get("mteb_version")) if mteb_data else None
    utc_str = utc_now_str or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    header_lines = _build_env_header_lines(
        plan=plan,
        device_mode="cpu",
        reproduce_cmd=reproduce_cmd,
        comment=comment,
        warmup=warmup,
        reps=reps,
        cold_reps=cold_reps,
        cold_regime=cold_regime,
        bounded_caps_str=bounded_caps_str,
        jit_cache_mode="warm_preflight",
        vllm_util=0.85,
        oracle_device=oracle_device,
        mteb_version=mteb_ver,
        has_tei=False,
        has_vllm=False,
        utc_now_str=utc_str,
        has_geru=has_geru,
        has_lcpp=has_lcpp,
        geru_pack_flags=geru_pack_flags,
        fixed_reps=fixed_reps,
        cold_regime_label_override=cold_regime_header,
    )

    summary_lines: list[str] = ["## Summary Tables", ""]
    summary_lines.extend(
        _render_parity_tables_common(
            device_mode="cpu",
            model_entries=model_entries,
            e2e_cells=cpu_e2e,
            parity_rows=parity_rows or [],
            mteb_data=mteb_data,
            active_runtimes=plan.runtimes,
            vllm_dtype_label="BF16",
            oracle_device=oracle_device,
            summary_only=True,
        )
    )

    def _find_e2e(mk: str, rt: str, bounded: bool = False) -> BenchCellResult | None:
        return next(
            (
                c
                for c in cpu_e2e
                if c.model_key == mk and c.runtime == rt and ((c.max_ram_mb is not None) if bounded else (c.max_ram_mb is None))
            ),
            None,
        )

    # CPU Latency
    summary_lines.append("### CPU Latency (Single-Request, End-to-End Text)")
    summary_lines.append("")
    cap_note = f", bounded --max-ram-mb: {bounded_caps_str}" if has_bounded and bounded_caps_str else ""
    ratio_note = ", ratio = llama.cpp / GERu" if (has_lcpp and has_geru) else ""
    exec_notes: list[str] = []
    if has_geru:
        exec_notes.append("GERu runs in-process via CLI")
    if has_lcpp:
        exec_notes.append(
            f"{lcpp_ver} Q8_0 runs via llama-server over local HTTP/1.1 because official llama.cpp release archives ship no standalone embedding CLI (server-side slot inference timings are logged in results.json)"
        )
    exec_sentence = f" {'; '.join(exec_notes)}." if exec_notes else ""
    cpu_n_label = _format_e2e_n_label(cpu_e2e, reps)
    summary_lines.append(
        f"*Single-request (batch size 1) end-to-end text (raw text -> tokenize -> forward -> pool -> L2 norm, Mean \u00b1 SD, {cpu_n_label}{ratio_note}{cap_note}) "
        f"on {scrub_text(plan.cpu_brand)} ({plan.isa_label}, {plan.threads} threads).{exec_sentence}*"
    )
    summary_lines.append("")
    lat_hdr = ["Model", "Tokens"]
    if has_lcpp:
        lat_hdr.append("llama.cpp Q8_0 (ms)")
    if has_geru:
        lat_hdr.append("GERu INT8 (ms)")
    if has_geru and has_bounded:
        lat_hdr.append("GERu INT8 (Bounded, ms)")
    if has_lcpp and has_geru:
        lat_hdr.append("Speed vs. llama.cpp")
        if has_bounded:
            lat_hdr.append("Speed (Bounded)")
    summary_lines.append("| " + " | ".join(lat_hdr) + " |")
    summary_lines.append("| " + " | ".join([":---"] + [":---:"] * (len(lat_hdr) - 1)) + " |")
    lat_notes: list[str] = []
    for mk, mdisp, skip_reason in model_entries:
        c_l = _find_e2e(mk, "llamacpp", False)
        c_g = _find_e2e(mk, "geru", False)
        c_b = _find_e2e(mk, "geru", True)
        for idx_s, seq_len in enumerate((32, 512)):
            m_cell = mdisp if idx_s == 0 else ""
            if skip_reason is not None:
                lat_notes.append(f"{mdisp}: {skip_reason}")
                summary_lines.append("| " + " | ".join([m_cell, str(seq_len)] + ["SKIP"] * (len(lat_hdr) - 2)) + " |")
                continue
            row_c = [m_cell, str(seq_len)]
            l_m = (c_l.lat_32t_mean_ms if seq_len == 32 else c_l.lat_512t_mean_ms) if (c_l and c_l.status in ("OK", "OOM")) else None
            l_s = (c_l.lat_32t_std_ms if seq_len == 32 else c_l.lat_512t_std_ms) if (c_l and c_l.status in ("OK", "OOM")) else None
            g_m = (c_g.lat_32t_mean_ms if seq_len == 32 else c_g.lat_512t_mean_ms) if (c_g and c_g.status in ("OK", "OOM")) else None
            g_s = (c_g.lat_32t_std_ms if seq_len == 32 else c_g.lat_512t_std_ms) if (c_g and c_g.status in ("OK", "OOM")) else None
            b_m = (c_b.lat_32t_mean_ms if seq_len == 32 else c_b.lat_512t_mean_ms) if (c_b and c_b.status in ("OK", "OOM")) else None
            b_s = (c_b.lat_32t_std_ms if seq_len == 32 else c_b.lat_512t_std_ms) if (c_b and c_b.status in ("OK", "OOM")) else None
            if has_lcpp:
                if c_l and c_l.status == "OOM" and l_m is None:
                    lat_notes.append(f"{mdisp} (llama.cpp): {c_l.notes or 'OOM'}")
                    row_c.append("OOM")
                elif c_l and c_l.status not in ("OK", "OOM"):
                    row_c.append(c_l.status)
                else:
                    row_c.append(_fmt_lat_mean_sd(l_m, l_s))
            if has_geru:
                if c_g and c_g.status == "OOM" and g_m is None:
                    lat_notes.append(f"{mdisp} (GERu): {c_g.notes or 'OOM'}")
                    row_c.append("OOM")
                elif c_g and c_g.status not in ("OK", "OOM"):
                    row_c.append(c_g.status)
                else:
                    row_c.append(_fmt_lat_mean_sd(g_m, g_s))
            if has_geru and has_bounded:
                if c_b and c_b.status == "OOM" and b_m is None:
                    lat_notes.append(f"{mdisp} (GERu Bounded): {c_b.notes or 'OOM'}")
                    row_c.append("OOM")
                elif c_b and c_b.status not in ("OK", "OOM"):
                    row_c.append(c_b.status)
                else:
                    row_c.append(_fmt_lat_mean_sd(b_m, b_s))
            if has_lcpp and has_geru:
                row_c.append(_fmt_ratio(l_m, g_m))
                if has_bounded:
                    row_c.append(_fmt_ratio(l_m, b_m))
            summary_lines.append("| " + " | ".join(row_c) + " |")
    summary_lines.append("")
    if lat_notes:
        summary_lines.append("*Excluded OOM / SKIP cells: " + "; ".join(dict.fromkeys(lat_notes)) + ".*")
        summary_lines.append("")

    # CPU Peak RAM
    summary_lines.append("### CPU Peak RAM (Single-Request, End-to-End Text)")
    summary_lines.append("")
    bnd_clause = f" (default and --max-ram-mb bounded: {bounded_caps_str})" if (has_geru and has_bounded and bounded_caps_str) else ""
    if has_geru and has_lcpp:
        ram_cap_tail = f"comparing GERu INT8{bnd_clause} against {lcpp_ver} Q8_0 (llama-server --no-cache-prompt --cache-ram 0)"
    elif has_geru:
        ram_cap_tail = f"for GERu INT8{bnd_clause}"
    elif has_lcpp:
        ram_cap_tail = f"for {lcpp_ver} Q8_0 (llama-server --no-cache-prompt --cache-ram 0)"
    else:
        ram_cap_tail = "across evaluated runtimes"
    summary_lines.append(
        f"*100 Hz process-tree peak memory ({ram_metric}) across separate worker spawns for 32 and 512 tokens, {ram_cap_tail}.*"
    )
    summary_lines.append("")
    ram_hdr = ["Model", "Tokens"]
    if has_lcpp:
        ram_hdr.append("llama.cpp Q8_0 (MiB)")
    if has_geru:
        ram_hdr.append("GERu INT8 (MiB)")
    if has_geru and has_bounded:
        ram_hdr.append("GERu INT8 (Bounded, MiB)")
    if has_lcpp and has_geru:
        ram_hdr.append("Change")
        if has_bounded:
            ram_hdr.append("Change (Bounded)")
    summary_lines.append("| " + " | ".join(ram_hdr) + " |")
    summary_lines.append("| " + " | ".join([":---"] + [":---:"] * (len(ram_hdr) - 1)) + " |")
    ram_notes: list[str] = []
    for mk, mdisp, skip_reason in model_entries:
        c_l = _find_e2e(mk, "llamacpp", False)
        c_g = _find_e2e(mk, "geru", False)
        c_b = _find_e2e(mk, "geru", True)
        for idx_s, seq_len in enumerate((32, 512)):
            m_cell = mdisp if idx_s == 0 else ""
            if skip_reason is not None:
                ram_notes.append(f"{mdisp}: {skip_reason}")
                summary_lines.append("| " + " | ".join([m_cell, str(seq_len)] + ["SKIP"] * (len(ram_hdr) - 2)) + " |")
                continue
            row_c = [m_cell, str(seq_len)]
            l_r = (c_l.peak_ram_32t_mib if seq_len == 32 else c_l.peak_ram_512t_mib) if (c_l and c_l.status in ("OK", "OOM")) else None
            if l_r is None and c_l and c_l.status == "OK":
                l_r = c_l.peak_ram_mib
            g_r = (c_g.peak_ram_32t_mib if seq_len == 32 else c_g.peak_ram_512t_mib) if (c_g and c_g.status in ("OK", "OOM")) else None
            if g_r is None and c_g and c_g.status == "OK":
                g_r = c_g.peak_ram_mib
            b_r = (c_b.peak_ram_32t_mib if seq_len == 32 else c_b.peak_ram_512t_mib) if (c_b and c_b.status in ("OK", "OOM")) else None
            if b_r is None and c_b and c_b.status == "OK":
                b_r = c_b.peak_ram_mib
            if has_lcpp:
                if c_l and c_l.status == "OOM" and l_r is None:
                    ram_notes.append(f"{mdisp} (llama.cpp): {c_l.notes or 'OOM'}")
                    row_c.append("OOM")
                elif c_l and c_l.status not in ("OK", "OOM"):
                    row_c.append(c_l.status)
                else:
                    row_c.append(_fmt_ram_val(l_r))
            if has_geru:
                if c_g and c_g.status == "OOM" and g_r is None:
                    ram_notes.append(f"{mdisp} (GERu): {c_g.notes or 'OOM'}")
                    row_c.append("OOM")
                elif c_g and c_g.status not in ("OK", "OOM"):
                    row_c.append(c_g.status)
                else:
                    row_c.append(_fmt_ram_val(g_r))
            if has_geru and has_bounded:
                if c_b and c_b.status == "OOM" and b_r is None:
                    ram_notes.append(f"{mdisp} (GERu Bounded): {c_b.notes or 'OOM'}")
                    row_c.append("OOM")
                elif c_b and c_b.status not in ("OK", "OOM"):
                    row_c.append(c_b.status)
                else:
                    row_c.append(_fmt_ram_val(b_r))
            if has_lcpp and has_geru:
                row_c.append(_fmt_signed_pct(g_r, l_r))
                if has_bounded:
                    row_c.append(_fmt_signed_pct(b_r, l_r))
            summary_lines.append("| " + " | ".join(row_c) + " |")
    summary_lines.append("")
    if ram_notes:
        summary_lines.append("*Excluded OOM / SKIP cells: " + "; ".join(dict.fromkeys(ram_notes)) + ".*")
        summary_lines.append("")

    # CPU Cold-Start TTFE
    if cold_reps > 0:
        summary_lines.append("### CPU Cold-Start Time to First Embedding (TTFE, 32 Tokens)")
        summary_lines.append("")
        cold_lcpp_clause = "; GERu spawns as a CLI binary while llama.cpp launches llama-server and serves one local HTTP/1.1 request" if (has_lcpp and has_geru) else ("; llama.cpp launches llama-server and serves one local HTTP/1.1 request" if has_lcpp else "")
        summary_lines.append(
            f"*Fresh process spawn to first returned embedding (32 tokens, Mean \u00b1 SD, n={cold_reps}, "
            f"{cold_regime_concise}{ratio_note}{cap_note}{cold_lcpp_clause}).*"
        )
        summary_lines.append("")
        cold_hdr = ["Model"]
        if has_lcpp:
            cold_hdr.append("llama.cpp Q8_0 (ms)")
        if has_geru:
            cold_hdr.append("GERu INT8 (ms)")
        if has_geru and has_bounded:
            cold_hdr.append("GERu INT8 (Bounded, ms)")
        if has_lcpp and has_geru:
            cold_hdr.append("Speed vs. llama.cpp")
            if has_bounded:
                cold_hdr.append("Speed (Bounded)")
        summary_lines.append("| " + " | ".join(cold_hdr) + " |")
        summary_lines.append("| " + " | ".join([":---"] + [":---:"] * (len(cold_hdr) - 1)) + " |")
        cold_notes: list[str] = []
        for mk, mdisp, skip_reason in model_entries:
            if skip_reason is not None:
                cold_notes.append(f"{mdisp}: {skip_reason}")
                summary_lines.append("| " + " | ".join([mdisp] + ["SKIP"] * (len(cold_hdr) - 1)) + " |")
                continue
            c_l = _find_e2e(mk, "llamacpp", False)
            c_g = _find_e2e(mk, "geru", False)
            c_b = _find_e2e(mk, "geru", True)
            l_c = c_l.cold_ttfe_ms if (c_l and c_l.status in ("OK", "OOM")) else None
            l_cs = c_l.cold_ttfe_std_ms if (c_l and c_l.status in ("OK", "OOM")) else None
            g_c = c_g.cold_ttfe_ms if (c_g and c_g.status in ("OK", "OOM")) else None
            g_cs = c_g.cold_ttfe_std_ms if (c_g and c_g.status in ("OK", "OOM")) else None
            b_c = c_b.cold_ttfe_ms if (c_b and c_b.status in ("OK", "OOM")) else None
            b_cs = c_b.cold_ttfe_std_ms if (c_b and c_b.status in ("OK", "OOM")) else None
            row_c = [mdisp]
            if has_lcpp:
                if c_l and c_l.status == "OOM" and l_c is None:
                    if c_l.lat_32t_mean_ms is not None:
                        cold_notes.append(f"{mdisp} (llama.cpp): cold-start skipped after 512t OOM")
                        row_c.append("SKIP")
                    else:
                        cold_notes.append(f"{mdisp} (llama.cpp): {c_l.notes or 'OOM'}")
                        row_c.append("OOM")
                elif c_l and c_l.status not in ("OK", "OOM"):
                    row_c.append(c_l.status)
                else:
                    row_c.append(_fmt_lat_mean_sd(l_c, l_cs))
            if has_geru:
                if c_g and c_g.status == "OOM" and g_c is None:
                    if c_g.lat_32t_mean_ms is not None:
                        cold_notes.append(f"{mdisp} (GERu): cold-start skipped after 512t OOM")
                        row_c.append("SKIP")
                    else:
                        cold_notes.append(f"{mdisp} (GERu): {c_g.notes or 'OOM'}")
                        row_c.append("OOM")
                elif c_g and c_g.status not in ("OK", "OOM"):
                    row_c.append(c_g.status)
                else:
                    row_c.append(_fmt_lat_mean_sd(g_c, g_cs))
            if has_geru and has_bounded:
                if c_b and c_b.status == "OOM" and b_c is None:
                    if c_b.lat_32t_mean_ms is not None:
                        cold_notes.append(f"{mdisp} (GERu Bounded): cold-start skipped after 512t OOM")
                        row_c.append("SKIP")
                    else:
                        cold_notes.append(f"{mdisp} (GERu Bounded): {c_b.notes or 'OOM'}")
                        row_c.append("OOM")
                elif c_b and c_b.status not in ("OK", "OOM"):
                    row_c.append(c_b.status)
                else:
                    row_c.append(_fmt_lat_mean_sd(b_c, b_cs))
            if has_lcpp and has_geru:
                row_c.append(_fmt_ratio(l_c, g_c))
                if has_bounded:
                    row_c.append(_fmt_ratio(l_c, b_c))
            summary_lines.append("| " + " | ".join(row_c) + " |")
        summary_lines.append("")
        if cold_notes:
            summary_lines.append("*Excluded OOM / SKIP cells: " + "; ".join(dict.fromkeys(cold_notes)) + ".*")
            summary_lines.append("")

    # Detailed Verification Tables
    detail_lines: list[str] = ["## Detailed Verification Tables", ""]

    # CPU Compute-Only
    if cpu_cmp:
        detail_lines.append("### CPU Compute-Only (Single-Request)")
        detail_lines.append("")
        cmp_parts: list[str] = []
        if has_lcpp:
            cmp_parts.append("llama-bench -embd 1 omits pooling/L2 normalization")
        if has_geru:
            cmp_parts.append("geru-benchmark includes pooling/L2 normalization" if not has_lcpp else "geru-benchmark includes both")
        if has_lcpp:
            cmp_parts.append("llama-server internal slot timings from the CPU Latency runs above are also recorded in results.json")
        cmp_paren = f" ({'; '.join(cmp_parts)})" if cmp_parts else ""
        cmp_n_label = _format_compute_n_label(cpu_cmp, reps)
        detail_lines.append(
            f"*Single-request (batch size 1) compute-only latency (Mean \u00b1 SD, {cmp_n_label}, {warmup} warmup, 0 ms settle{ratio_note}), excluding tokenization and HTTP transport{cmp_paren}.*"
        )
        detail_lines.append("")
        cmp_hdr = ["Model", "Tokens"]
        if has_lcpp:
            cmp_hdr.append("llama-bench Q8_0 (ms)")
        if has_geru:
            cmp_hdr.append("GERu INT8 (ms)")
        if has_lcpp and has_geru:
            cmp_hdr.append("Speed vs. llama.cpp")
        detail_lines.append("| " + " | ".join(cmp_hdr) + " |")
        detail_lines.append("| " + " | ".join([":---"] + [":---:"] * (len(cmp_hdr) - 1)) + " |")
        cmp_notes: list[str] = []
        for mk, mdisp, skip_reason in model_entries:
            c_l = next((c for c in cpu_cmp if c.model_key == mk and c.runtime == "llamacpp"), None)
            c_g = next((c for c in cpu_cmp if c.model_key == mk and c.runtime == "geru"), None)
            for idx_s, seq_len in enumerate((32, 512)):
                m_cell = mdisp if idx_s == 0 else ""
                if skip_reason is not None:
                    cmp_notes.append(f"{mdisp}: {skip_reason}")
                    detail_lines.append("| " + " | ".join([m_cell, str(seq_len)] + ["SKIP"] * (len(cmp_hdr) - 2)) + " |")
                    continue
                l_m = (c_l.lat_32t_mean_ms if seq_len == 32 else c_l.lat_512t_mean_ms) if (c_l and c_l.status == "OK") else None
                l_s = (c_l.lat_32t_std_ms if seq_len == 32 else c_l.lat_512t_std_ms) if (c_l and c_l.status == "OK") else None
                g_m = (c_g.lat_32t_mean_ms if seq_len == 32 else c_g.lat_512t_mean_ms) if (c_g and c_g.status == "OK") else None
                g_s = (c_g.lat_32t_std_ms if seq_len == 32 else c_g.lat_512t_std_ms) if (c_g and c_g.status == "OK") else None
                row_c = [m_cell, str(seq_len)]
                if has_lcpp:
                    if c_l and c_l.status == "OOM":
                        cmp_notes.append(f"{mdisp} (llama.cpp): {c_l.notes or 'OOM'}")
                        row_c.append("OOM")
                    else:
                        row_c.append(_fmt_lat_mean_sd(l_m, l_s))
                if has_geru:
                    if c_g and c_g.status == "OOM":
                        cmp_notes.append(f"{mdisp} (GERu): {c_g.notes or 'OOM'}")
                        row_c.append("OOM")
                    else:
                        row_c.append(_fmt_lat_mean_sd(g_m, g_s))
                if has_lcpp and has_geru:
                    row_c.append(_fmt_ratio(l_m, g_m))
                detail_lines.append("| " + " | ".join(row_c) + " |")
        detail_lines.append("")
        if cmp_notes:
            detail_lines.append("*Excluded OOM / SKIP cells: " + "; ".join(dict.fromkeys(cmp_notes)) + ".*")
            detail_lines.append("")

    # CPU Memory-Cap Sweep
    if memory_sweep:
        detail_lines.append("### CPU Memory-Cap Sweep (End-to-End Text, 512 Tokens)")
        detail_lines.append("")
        sweep_ram_metric = next((_ram_metric_label(r.ram_metric) for r in memory_sweep if r.ram_metric not in ("N/A", "none")), ram_metric)
        sweep_n_label = _format_e2e_n_label(memory_sweep, reps)
        detail_lines.append(
            f"*End-to-end text (512 tokens, Mean \u00b1 SD, {sweep_n_label}) and full-process peak memory "
            f"({sweep_ram_metric}, {plan.storage_class}, steady-state warmed in-process runs, warm OS page cache) as --max-ram-mb lowers "
            f"the model buffer budget below full in-memory loading (auto = unbounded in-memory load; "
            f"Peak RAM reflects full OS process memory).*"
        )
        detail_lines.append("")
        detail_lines.append("| Model | Model Size (MiB) | RAM Cap (MiB) | Peak RAM (MiB) | Latency (ms) | Latency Change |")
        detail_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        by_model_sw: dict[str, list[MemorySweepRow]] = {}
        for r in memory_sweep:
            by_model_sw.setdefault(r.model_key, []).append(r)
        sw_notes: list[str] = []
        for mk, mdisp, skip_reason in model_entries:
            if skip_reason is not None:
                sw_notes.append(f"{mdisp}: {skip_reason}")
                detail_lines.append(f"| {mdisp} | - | auto | SKIP | SKIP | SKIP |")
                continue
            rows_m = by_model_sw.get(mk, [])
            auto_row = next((r for r in rows_m if r.ram_cap == "auto" and r.status == "OK"), None)
            auto_lat = auto_row.lat_512t_mean_ms if auto_row else None
            for idx_r, r in enumerate(rows_m):
                m_cell = mdisp if idx_r == 0 else ""
                sz_cell = f"{r.model_size_mib:.1f}" if idx_r == 0 else ""
                if r.status != "OK":
                    sw_notes.append(f"{mdisp} ({r.ram_cap}): {r.notes or r.status}")
                    detail_lines.append(f"| {m_cell} | {sz_cell} | {r.ram_cap} | {r.status} | {r.status} | {r.status} |")
                    continue
                chg_s = "-" if r.ram_cap == "auto" else _fmt_signed_pct(r.lat_512t_mean_ms, auto_lat)
                detail_lines.append(
                    f"| {m_cell} | {sz_cell} | {r.ram_cap} | {_fmt_ram_val(r.peak_ram_mib)} | "
                    f"{_fmt_lat_mean_sd(r.lat_512t_mean_ms, r.lat_512t_std_ms)} | {chg_s} |"
                )
        detail_lines.append("")
        if sw_notes:
            detail_lines.append("*Excluded OOM / SKIP cells: " + "; ".join(dict.fromkeys(sw_notes)) + ".*")
            detail_lines.append("")

    # Tail, MTEB-11, Cross-Index
    detail_lines.extend(
        _render_parity_tables_common(
            device_mode="cpu",
            model_entries=model_entries,
            e2e_cells=cpu_e2e,
            parity_rows=parity_rows or [],
            mteb_data=mteb_data,
            active_runtimes=plan.runtimes,
            vllm_dtype_label="BF16",
            oracle_device=oracle_device,
            summary_only=False,
        )
    )

    slot_clause = ", llama-server internal slot timings," if has_lcpp else ""
    footer = [
        f"> Full per-repetition latency timings (p50/min/max/CV%){slot_clause} and 100 Hz host RAM ({ram_metric}) telemetry samples are stored locally in results.json and logs/ when you run the command above.",
        "",
    ]

    full_lines = header_lines + summary_lines + detail_lines + footer
    full_md = scrub_text("\n".join(full_lines), blocklist=bl)
    summary_md = scrub_text("\n".join(summary_lines), blocklist=bl)
    _assert_report_clean(full_md)
    return full_md, summary_md


def render_gpu_report(
    *,
    plan: PreflightPlan,
    cells: list[BenchCellResult],
    reproduce_cmd: str,
    comment: str,
    warmup: int,
    reps: int,
    cold_reps: int,
    cold_regime: str,
    jit_cache_mode: str,
    vllm_util: float,
    geru_pack_flags: str = "",
    parity_rows: list[dict[str, Any]] | None = None,
    mteb_data: dict[str, Any] | None = None,
    utc_now_str: str | None = None,
    fixed_reps: bool = False,
    blocklist: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Render standalone `gpu_report.md` and return `(full_report_md, summary_md)`."""
    bl = blocklist or _build_privacy_blocklist()
    manifest_models = load_manifest()["models"]
    model_entries = _ordered_model_entries(plan, manifest_models, blocklist=bl)
    device_mode = "cuda" if ("cuda" in plan.devices or any(c.device == "cuda" for c in cells)) else "vulkan"
    gpu_e2e = [c for c in cells if c.table == "e2e" and c.device == device_mode]
    gpu_cmp = [c for c in cells if c.table == "compute" and c.device == device_mode]

    # Filter runtimes strictly to selected AND platform-supported runtimes
    avail_rts: list[str] = []
    for rt in ("llamacpp", "tei", "vllm", "geru"):
        if rt not in plan.runtimes:
            continue
        if device_mode == "vulkan" and rt in ("tei", "vllm"):
            continue
        if device_mode == "cuda" and rt in ("tei", "vllm") and not any(c.runtime == rt for c in gpu_e2e) and sys.platform != "linux":
            continue
        avail_rts.append(rt)

    has_lcpp = "llamacpp" in avail_rts
    has_tei = "tei" in avail_rts
    has_vllm = "vllm" in avail_rts
    has_geru = "geru" in avail_rts
    has_16bit = has_tei or has_vllm

    vllm_dtype_label = "FP16" if plan.gpu_dtype == "float16" else "BF16"
    bit8_parts = (["GERu INT8"] if has_geru else []) + (["llama.cpp Q8_0"] if has_lcpp else [])
    bit16_parts = (["TEI FP16"] if has_tei else []) + ([f"vLLM {vllm_dtype_label}"] if has_vllm else [])
    bit8_joined = " and ".join(bit8_parts)
    bit16_joined = " and ".join(bit16_parts)
    vram_metric_summary = _summarize_metric_labels(gpu_e2e, kind="vram")
    ram_metric_summary = _summarize_metric_labels(gpu_e2e, kind="ram")
    cold_regime_header = _summarize_cold_regime_label(gpu_e2e, cold_regime, concise=False)
    cold_regime_concise = _summarize_cold_regime_label(gpu_e2e, cold_regime, concise=True)
    oracle_device = next((str(r.get("oracle_device")) for r in (parity_rows or []) if r.get("oracle_device")), device_mode)
    mteb_ver = str((mteb_data or {}).get("mteb_version")) if mteb_data else None
    utc_str = utc_now_str or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    if device_mode == "cuda" and plan.cuda_gpus:
        g = next((item for item in plan.cuda_gpus if item.get("ordinal") == plan.nvml_pci_idx), None)
        if g is None:
            g = plan.cuda_gpus[min(plan.gpu_device_idx, len(plan.cuda_gpus) - 1)]
        gpu_name = str(g.get("name") or "CUDA GPU")
        sm_arch = str(g.get("sm_version") or "sm_80")
    elif plan.vulkan_gpus:
        g = plan.vulkan_gpus[min(plan.gpu_device_idx, len(plan.vulkan_gpus) - 1)]
        gpu_name = str(g.get("name") or "Vulkan GPU")
        sm_arch = f"Vulkan {g.get('api_version', '')}".strip()
    else:
        gpu_name, sm_arch = "GPU", device_mode.upper()

    rt_col_defs: list[tuple[str, str]] = []
    for rt in avail_rts:
        if rt == "llamacpp":
            rt_col_defs.append(("llamacpp", "llama.cpp Q8_0"))
        elif rt == "tei":
            rt_col_defs.append(("tei", "TEI FP16"))
        elif rt == "vllm":
            rt_col_defs.append(("vllm", f"vLLM {vllm_dtype_label}"))
        elif rt == "geru":
            rt_col_defs.append(("geru", "GERu INT8"))

    def _find_e2e(mk: str, rt: str) -> BenchCellResult | None:
        return next((c for c in gpu_e2e if c.model_key == mk and c.runtime == rt), None)

    header_lines = _build_env_header_lines(
        plan=plan,
        device_mode=device_mode,
        reproduce_cmd=reproduce_cmd,
        comment=comment,
        warmup=warmup,
        reps=reps,
        cold_reps=cold_reps,
        cold_regime=cold_regime,
        bounded_caps_str=None,
        jit_cache_mode=jit_cache_mode,
        vllm_util=vllm_util,
        oracle_device=oracle_device,
        mteb_version=mteb_ver,
        has_tei=has_tei,
        has_vllm=has_vllm,
        utc_now_str=utc_str,
        has_geru=has_geru,
        has_lcpp=has_lcpp,
        geru_pack_flags=geru_pack_flags,
        fixed_reps=fixed_reps,
        cold_regime_label_override=cold_regime_header,
    )

    summary_lines: list[str] = ["## Summary Tables", ""]
    batched_note: str | None = None
    if has_tei or has_vllm:
        srv_names: list[str] = []
        if has_tei:
            srv_names.append("TEI")
        if has_vllm:
            srv_names.append("vLLM")
        srv_verb = "is" if len(srv_names) == 1 else "are"
        batched_note = (
            f"{' and '.join(srv_names)} {srv_verb} built for concurrent batched serving; "
            "this report measures single-request latency only."
        )
    if has_16bit and bit8_parts:
        prec_reasons: list[str] = []
        if has_geru:
            prec_reasons.append("GERu runs in its native 8-bit INT8 format")
        if has_lcpp:
            prec_reasons.append("llama.cpp runs 8-bit Q8_0 GGUF weights")
        if has_tei:
            prec_reasons.append("TEI runs native FP16 because it has no 8-bit weight mode for these models")
        if has_vllm:
            vllm_prec_why = (
                "native BF16 (compute capability SM 8.0+)"
                if vllm_dtype_label == "BF16"
                else "native FP16 (compute capability below SM 8.0)"
            )
            prec_reasons.append(f"vLLM runs {vllm_prec_why} as its default serving baseline")
        transfer_verb = "transfers" if len(bit8_parts) == 1 else "transfer"
        batched_tail = f" {batched_note}" if batched_note else ""
        summary_lines.append(
            f"Precision note: {'; '.join(prec_reasons)}. "
            f"Because 8-bit weights are roughly half the size of 16-bit weights, {bit8_joined} {transfer_verb} less weight data "
            f"than 16-bit {bit16_joined} during inference, VRAM loading, and cold-start disk I/O. "
            f"Each table column header labels the exact runtime precision.{batched_tail}"
        )
        summary_lines.append("")
    elif has_16bit and batched_note:
        summary_lines.append(batched_note)
        summary_lines.append("")
    summary_lines.extend(
        _render_parity_tables_common(
            device_mode=device_mode,
            model_entries=model_entries,
            e2e_cells=gpu_e2e,
            parity_rows=parity_rows or [],
            mteb_data=mteb_data,
            active_runtimes=avail_rts,
            vllm_dtype_label=vllm_dtype_label,
            oracle_device=oracle_device,
            summary_only=True,
        )
    )

    # GPU Latency
    summary_lines.append("### GPU Latency (Single-Request, End-to-End Text)")
    summary_lines.append("")
    gpu_n_label = _format_e2e_n_label(gpu_e2e, reps)
    cap_parts = [
        f"Single-request (batch size 1) end-to-end text (raw text -> tokenize -> forward -> pool -> L2 norm, Mean \u00b1 SD, {gpu_n_label}) on {gpu_name} ({sm_arch})."
    ]
    http_desc: list[str] = []
    if has_lcpp:
        http_desc.append("llama.cpp Q8_0 (llama-server)")
    if has_tei:
        http_desc.append(f"TEI FP16 ({plan.exec_mode})")
    if has_vllm:
        http_desc.append(f"vLLM {vllm_dtype_label} (OpenAI HTTP server, {plan.exec_mode})")
    if http_desc:
        timing_note_parts: list[str] = []
        if has_lcpp:
            timing_note_parts.append("llama-server slot logs")
        if has_tei:
            timing_note_parts.append("TEI x-compute-time headers")
        srv_note = f"server timings from {' and '.join(timing_note_parts)} are in results.json" if timing_note_parts else ""
        vllm_note = "vLLM records client HTTP round-trip time only" if has_vllm else ""
        tail_notes = "; ".join(x for x in (srv_note, vllm_note) if x)
        tail_paren = f" ({tail_notes})" if tail_notes else ""
        http_verb = "runs" if len(http_desc) == 1 else "run"
        if has_geru:
            cap_parts.append(f"GERu runs in-process via CLI; {', '.join(http_desc)} {http_verb} over local HTTP/1.1{tail_paren}.")
        else:
            cap_parts.append(f"{', '.join(http_desc)} {http_verb} over local HTTP/1.1{tail_paren}.")
    summary_lines.append("*" + " ".join(cap_parts) + "*")
    summary_lines.append("")
    lat_hdr = ["Model", "Tokens"] + [f"{lbl} (ms)" for _, lbl in rt_col_defs]
    summary_lines.append("| " + " | ".join(lat_hdr) + " |")
    summary_lines.append("| " + " | ".join([":---"] + [":---:"] * (len(lat_hdr) - 1)) + " |")
    lat_notes: list[str] = []
    for mk, mdisp, skip_reason in model_entries:
        for idx_s, seq_len in enumerate((32, 512)):
            m_cell = mdisp if idx_s == 0 else ""
            if skip_reason is not None:
                lat_notes.append(f"{mdisp}: {skip_reason}")
                summary_lines.append("| " + " | ".join([m_cell, str(seq_len)] + ["SKIP"] * len(rt_col_defs)) + " |")
                continue
            row_c = [m_cell, str(seq_len)]
            for rt, lbl in rt_col_defs:
                c = _find_e2e(mk, rt)
                if c is None:
                    row_c.append("-")
                elif c.status == "OOM":
                    m_v = c.lat_32t_mean_ms if seq_len == 32 else c.lat_512t_mean_ms
                    s_v = c.lat_32t_std_ms if seq_len == 32 else c.lat_512t_std_ms
                    if m_v is None:
                        lat_notes.append(f"{mdisp} ({lbl}): {c.notes or 'OOM'}")
                        row_c.append("OOM")
                    else:
                        row_c.append(_fmt_lat_mean_sd(m_v, s_v))
                elif c.status != "OK":
                    row_c.append(c.status)
                else:
                    m_v = c.lat_32t_mean_ms if seq_len == 32 else c.lat_512t_mean_ms
                    s_v = c.lat_32t_std_ms if seq_len == 32 else c.lat_512t_std_ms
                    row_c.append(_fmt_lat_mean_sd(m_v, s_v))
            summary_lines.append("| " + " | ".join(row_c) + " |")
    summary_lines.append("")
    if lat_notes:
        summary_lines.append("*Excluded OOM / SKIP cells: " + "; ".join(dict.fromkeys(lat_notes)) + ".*")
        summary_lines.append("")

    # GPU Peak VRAM
    summary_lines.append("### GPU Peak VRAM (Single-Request, End-to-End Text)")
    summary_lines.append("")
    exec_mode_clauses = []
    if has_tei:
        exec_mode_clauses.append(f"TEI {plan.exec_mode}")
    if has_vllm:
        exec_mode_clauses.append(f"vLLM {plan.exec_mode}")
    exec_paren = f" ({', '.join(exec_mode_clauses)})" if exec_mode_clauses else ""
    vram_cap = [f"100 Hz process-tree peak GPU memory ({vram_metric_summary}) across separate worker spawns for 32 and 512 tokens{exec_paren}."]
    extra_vram_clauses: list[str] = []
    if has_vllm:
        extra_vram_clauses.append(f"vLLM pre-allocates a memory pool via --gpu-memory-utilization {vllm_util} (pool reservation rather than weights alone)")
    if has_lcpp:
        extra_vram_clauses.append("llama.cpp uses --no-cache-prompt --cache-ram 0")
    if extra_vram_clauses:
        vram_cap.append("; ".join(extra_vram_clauses) + ".")
    summary_lines.append("*" + " ".join(vram_cap) + "*")
    summary_lines.append("")
    vram_hdr = ["Model", "Tokens"] + [f"{lbl} (MiB)" for _, lbl in rt_col_defs]
    summary_lines.append("| " + " | ".join(vram_hdr) + " |")
    summary_lines.append("| " + " | ".join([":---"] + [":---:"] * (len(vram_hdr) - 1)) + " |")
    vram_notes: list[str] = []
    for mk, mdisp, skip_reason in model_entries:
        for idx_s, seq_len in enumerate((32, 512)):
            m_cell = mdisp if idx_s == 0 else ""
            if skip_reason is not None:
                vram_notes.append(f"{mdisp}: {skip_reason}")
                summary_lines.append("| " + " | ".join([m_cell, str(seq_len)] + ["SKIP"] * len(rt_col_defs)) + " |")
                continue
            row_c = [m_cell, str(seq_len)]
            for rt, lbl in rt_col_defs:
                c = _find_e2e(mk, rt)
                if c is None:
                    row_c.append("-")
                elif c.status == "OOM":
                    vr = c.peak_vram_32t_mib if seq_len == 32 else c.peak_vram_512t_mib
                    if vr is None:
                        vram_notes.append(f"{mdisp} ({lbl}): {c.notes or 'OOM'}")
                        row_c.append("OOM")
                    else:
                        row_c.append(_fmt_ram_val(vr))
                elif c.status != "OK":
                    row_c.append(c.status)
                else:
                    vr = (c.peak_vram_32t_mib if seq_len == 32 else c.peak_vram_512t_mib)
                    if vr is None:
                        vr = c.peak_vram_mib
                    row_c.append(_fmt_ram_val(vr))
            summary_lines.append("| " + " | ".join(row_c) + " |")
    summary_lines.append("")
    if vram_notes:
        summary_lines.append("*Excluded OOM / SKIP cells: " + "; ".join(dict.fromkeys(vram_notes)) + ".*")
        summary_lines.append("")

    # GPU Cold-Start TTFE
    if cold_reps > 0:
        summary_lines.append("### GPU Cold-Start Time to First Embedding (TTFE, 32 Tokens)")
        summary_lines.append("")
        cold_cap = [
            f"Fresh worker launch to first returned embedding (32 tokens, Mean \u00b1 SD, n={cold_reps}, {cold_regime_concise}, {_jit_cache_label(jit_cache_mode)})."
        ]
        srv_cold_bits: list[str] = []
        if has_lcpp:
            srv_cold_bits.append("llama-server")
        if has_tei:
            srv_cold_bits.append(f"TEI via {plan.exec_mode}")
        if has_vllm:
            srv_cold_bits.append(f"vLLM via {plan.exec_mode}, including Python/PyTorch startup")
        if plan.exec_mode == "docker" and (has_tei or has_vllm):
            srv_cold_bits.append("includes docker start and container startup, excludes docker create")
        if srv_cold_bits:
            if has_geru:
                cold_cap.append(f"GERu runs as a CLI binary; HTTP runtimes include full server startup ({'; '.join(srv_cold_bits)}).")
            else:
                cold_cap.append(f"HTTP runtimes include full server startup ({'; '.join(srv_cold_bits)}).")
        summary_lines.append("*" + " ".join(cold_cap) + "*")
        summary_lines.append("")
        cold_hdr = ["Model"] + [f"{lbl} (ms)" for _, lbl in rt_col_defs]
        summary_lines.append("| " + " | ".join(cold_hdr) + " |")
        summary_lines.append("| " + " | ".join([":---"] + [":---:"] * (len(cold_hdr) - 1)) + " |")
        cold_notes: list[str] = []
        for mk, mdisp, skip_reason in model_entries:
            if skip_reason is not None:
                cold_notes.append(f"{mdisp}: {skip_reason}")
                summary_lines.append("| " + " | ".join([mdisp] + ["SKIP"] * len(rt_col_defs)) + " |")
                continue
            row_c = [mdisp]
            for rt, lbl in rt_col_defs:
                c = _find_e2e(mk, rt)
                if c is None:
                    row_c.append("-")
                elif c.status == "OOM":
                    if c.cold_ttfe_ms is not None:
                        row_c.append(_fmt_lat_mean_sd(c.cold_ttfe_ms, c.cold_ttfe_std_ms))
                    elif c.lat_32t_mean_ms is not None:
                        cold_notes.append(f"{mdisp} ({lbl}): cold-start skipped after 512t OOM")
                        row_c.append("SKIP")
                    else:
                        cold_notes.append(f"{mdisp} ({lbl}): {c.notes or 'OOM'}")
                        row_c.append("OOM")
                elif c.status != "OK":
                    row_c.append(c.status)
                else:
                    row_c.append(_fmt_lat_mean_sd(c.cold_ttfe_ms, c.cold_ttfe_std_ms))
            summary_lines.append("| " + " | ".join(row_c) + " |")
        summary_lines.append("")
        if cold_notes:
            summary_lines.append("*Excluded OOM / SKIP cells: " + "; ".join(dict.fromkeys(cold_notes)) + ".*")
            summary_lines.append("")

    # Detailed Verification Tables
    detail_lines: list[str] = ["## Detailed Verification Tables", ""]

    # GPU Compute-Only
    if gpu_cmp:
        detail_lines.append("### GPU Compute-Only (Single-Request)")
        detail_lines.append("")
        ratio_clause = ", ratio = llama-bench / GERu" if (has_lcpp and has_geru) else ""
        gcmp_parts: list[str] = []
        if has_lcpp:
            gcmp_parts.append("llama-bench -embd 1 omits pooling/L2 normalization")
        if has_geru:
            gcmp_parts.append("geru-benchmark includes pooling/L2 normalization" if not has_lcpp else "geru-benchmark includes both")
        if has_16bit:
            gcmp_parts.append("TEI and vLLM are omitted because they run as HTTP servers without a standalone compute-only CLI")
        gcmp_paren = f" ({'; '.join(gcmp_parts)})" if gcmp_parts else ""
        gcmp_n_label = _format_compute_n_label(gpu_cmp, reps)
        detail_lines.append(
            f"*Single-request (batch size 1) compute-only latency (Mean \u00b1 SD, {gcmp_n_label}, {warmup} warmup, 0 ms settle{ratio_clause}), excluding tokenization and HTTP transport{gcmp_paren}.*"
        )
        detail_lines.append("")
        cmp_hdr = ["Model", "Tokens"]
        if has_lcpp:
            cmp_hdr.append("llama-bench Q8_0 (ms)")
        if has_geru:
            cmp_hdr.append("GERu INT8 (ms)")
        if has_lcpp and has_geru:
            cmp_hdr.append("Speed vs. llama.cpp")
        detail_lines.append("| " + " | ".join(cmp_hdr) + " |")
        detail_lines.append("| " + " | ".join([":---"] + [":---:"] * (len(cmp_hdr) - 1)) + " |")
        cmp_notes: list[str] = []
        for mk, mdisp, skip_reason in model_entries:
            c_l = next((c for c in gpu_cmp if c.model_key == mk and c.runtime == "llamacpp"), None)
            c_g = next((c for c in gpu_cmp if c.model_key == mk and c.runtime == "geru"), None)
            for idx_s, seq_len in enumerate((32, 512)):
                m_cell = mdisp if idx_s == 0 else ""
                if skip_reason is not None:
                    cmp_notes.append(f"{mdisp}: {skip_reason}")
                    detail_lines.append("| " + " | ".join([m_cell, str(seq_len)] + ["SKIP"] * (len(cmp_hdr) - 2)) + " |")
                    continue
                l_m = (c_l.lat_32t_mean_ms if seq_len == 32 else c_l.lat_512t_mean_ms) if (c_l and c_l.status == "OK") else None
                l_s = (c_l.lat_32t_std_ms if seq_len == 32 else c_l.lat_512t_std_ms) if (c_l and c_l.status == "OK") else None
                g_m = (c_g.lat_32t_mean_ms if seq_len == 32 else c_g.lat_512t_mean_ms) if (c_g and c_g.status == "OK") else None
                g_s = (c_g.lat_32t_std_ms if seq_len == 32 else c_g.lat_512t_std_ms) if (c_g and c_g.status == "OK") else None
                row_c = [m_cell, str(seq_len)]
                if has_lcpp:
                    if c_l and c_l.status == "OOM":
                        cmp_notes.append(f"{mdisp} (llama.cpp): {c_l.notes or 'OOM'}")
                        row_c.append("OOM")
                    else:
                        row_c.append(_fmt_lat_mean_sd(l_m, l_s))
                if has_geru:
                    if c_g and c_g.status == "OOM":
                        cmp_notes.append(f"{mdisp} (GERu): {c_g.notes or 'OOM'}")
                        row_c.append("OOM")
                    else:
                        row_c.append(_fmt_lat_mean_sd(g_m, g_s))
                if has_lcpp and has_geru:
                    row_c.append(_fmt_ratio(l_m, g_m))
                detail_lines.append("| " + " | ".join(row_c) + " |")
        detail_lines.append("")
        if cmp_notes:
            detail_lines.append("*Excluded OOM / SKIP cells: " + "; ".join(dict.fromkeys(cmp_notes)) + ".*")
            detail_lines.append("")

    # GPU Peak Host RAM
    detail_lines.append("### GPU Peak Host RAM (Single-Request, End-to-End Text)")
    detail_lines.append("")
    bit8_list = ", ".join(bit8_parts)
    bit16_list = ", ".join(bit16_parts)
    if has_16bit and bit8_list:
        host_ram_desc = f"comparing host-side RAM overhead across 8-bit ({bit8_list}) and 16-bit ({bit16_list}) GPU runs"
    elif has_16bit and not bit8_list:
        host_ram_desc = f"comparing host-side RAM overhead across 16-bit ({bit16_list}) GPU runs"
    else:
        host_ram_desc = f"comparing host-side RAM overhead across {bit8_joined or 'evaluated'} GPU runs"
    detail_lines.append(
        f"*100 Hz process-tree peak host memory ({ram_metric_summary}) across separate worker spawns for 32 and 512 tokens{exec_paren}, {host_ram_desc}.*"
    )
    detail_lines.append("")
    hram_hdr = ["Model", "Tokens"] + [f"{lbl} (MiB)" for _, lbl in rt_col_defs]
    detail_lines.append("| " + " | ".join(hram_hdr) + " |")
    detail_lines.append("| " + " | ".join([":---"] + [":---:"] * (len(hram_hdr) - 1)) + " |")
    hram_notes: list[str] = []
    for mk, mdisp, skip_reason in model_entries:
        for idx_s, seq_len in enumerate((32, 512)):
            m_cell = mdisp if idx_s == 0 else ""
            if skip_reason is not None:
                hram_notes.append(f"{mdisp}: {skip_reason}")
                detail_lines.append("| " + " | ".join([m_cell, str(seq_len)] + ["SKIP"] * len(rt_col_defs)) + " |")
                continue
            row_c = [m_cell, str(seq_len)]
            for rt, lbl in rt_col_defs:
                c = _find_e2e(mk, rt)
                if c is None:
                    row_c.append("-")
                elif c.status == "OOM":
                    rr = c.peak_ram_32t_mib if seq_len == 32 else c.peak_ram_512t_mib
                    if rr is None:
                        hram_notes.append(f"{mdisp} ({lbl}): {c.notes or 'OOM'}")
                        row_c.append("OOM")
                    else:
                        row_c.append(_fmt_ram_val(rr))
                elif c.status != "OK":
                    row_c.append(c.status)
                else:
                    rr = (c.peak_ram_32t_mib if seq_len == 32 else c.peak_ram_512t_mib)
                    if rr is None:
                        rr = c.peak_ram_mib
                    row_c.append(_fmt_ram_val(rr))
            detail_lines.append("| " + " | ".join(row_c) + " |")
    detail_lines.append("")
    if hram_notes:
        detail_lines.append("*Excluded OOM / SKIP cells: " + "; ".join(dict.fromkeys(hram_notes)) + ".*")
        detail_lines.append("")

    # GPU Tail, MTEB-11, Cross-Index
    detail_lines.extend(
        _render_parity_tables_common(
            device_mode=device_mode,
            model_entries=model_entries,
            e2e_cells=gpu_e2e,
            parity_rows=parity_rows or [],
            mteb_data=mteb_data,
            active_runtimes=avail_rts,
            vllm_dtype_label=vllm_dtype_label,
            oracle_device=oracle_device,
            summary_only=False,
        )
    )

    srv_footer_bits: list[str] = []
    if has_lcpp:
        srv_footer_bits.append("llama-server slot timings")
    if has_tei:
        srv_footer_bits.append("TEI x-compute-time headers")
    footer_items = ["Full per-repetition latency timings (p50/min/max/CV%)"]
    if srv_footer_bits:
        footer_items.append(f"available server-side timings ({'; '.join(srv_footer_bits)})")
    footer_items.append("100 Hz host RAM and VRAM telemetry samples")
    if mteb_data:
        footer_items.append("MTEB-11 paired bootstrap 95% CIs")
    if len(footer_items) == 2:
        footer_summary = f"{footer_items[0]} and {footer_items[1]}"
    else:
        footer_summary = ", ".join(footer_items[:-1]) + f", and {footer_items[-1]}"
    footer = [
        f"> {footer_summary} are stored locally in results.json and logs/ when you run the command above.",
        "",
    ]

    full_md = scrub_text("\n".join(header_lines + summary_lines + detail_lines + footer), blocklist=bl)
    summary_md = scrub_text("\n".join(summary_lines), blocklist=bl)
    _assert_report_clean(full_md)
    return full_md, summary_md


def render_summary_markdown(
    *,
    plan: PreflightPlan,
    cells: list[BenchCellResult],
    reproduce_cmd: str,
    warmup: int,
    reps: int,
    cold_reps: int,
    cold_regime: str,
    geru_pack_flags: str,
    memory_sweep: list[MemorySweepRow] | None = None,
    comment: str = "",
    bounded_caps: dict[str, int] | None = None,
    jit_cache_mode: str = "warm_preflight",
    vllm_util: float = 0.85,
    parity_rows: list[dict[str, Any]] | None = None,
    mteb_data: dict[str, Any] | None = None,
    utc_now_str: str | None = None,
    fixed_reps: bool = False,
    blocklist: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Render `(standalone_report_md, summary_highlight_md)` for CPU or GPU runs."""
    compute_speedups_and_isoclk(cells, runtime_order=plan.runtimes)
    is_gpu = any(d in ("cuda", "vulkan") for d in plan.devices) or any(c.device in ("cuda", "vulkan") for c in cells)
    if is_gpu:
        return render_gpu_report(
            plan=plan,
            cells=cells,
            reproduce_cmd=reproduce_cmd,
            comment=comment,
            warmup=warmup,
            reps=reps,
            cold_reps=cold_reps,
            cold_regime=cold_regime,
            jit_cache_mode=jit_cache_mode,
            vllm_util=vllm_util,
            geru_pack_flags=geru_pack_flags,
            parity_rows=parity_rows,
            mteb_data=mteb_data,
            utc_now_str=utc_now_str,
            fixed_reps=fixed_reps,
            blocklist=blocklist,
        )
    return render_cpu_report(
        plan=plan,
        cells=cells,
        memory_sweep=memory_sweep or [],
        reproduce_cmd=reproduce_cmd,
        comment=comment,
        warmup=warmup,
        reps=reps,
        cold_reps=cold_reps,
        cold_regime=cold_regime,
        bounded_caps=bounded_caps or DEFAULT_BOUNDED_CAPS,
        geru_pack_flags=geru_pack_flags,
        parity_rows=parity_rows,
        mteb_data=mteb_data,
        utc_now_str=utc_now_str,
        fixed_reps=fixed_reps,
        blocklist=blocklist,
    )


# Live Execution Runners


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _parse_geru_e2e_json(stdout: str) -> dict[str, Any]:
    for line in stdout.splitlines():
        if line.startswith("GERU_E2E_JSON:"):
            return json.loads(line[len("GERU_E2E_JSON:") :])
    raise RuntimeError(f"GERU_E2E_JSON not found in geru-benchmark output:\n{stdout[-800:]}")


def _parse_geru_bench_json_report(stdout: str) -> dict[str, Any] | None:
    m = re.search(r"JSON Report\s*:\s*(\S+)", stdout)
    if not m:
        return None
    p = Path(m.group(1).strip())
    if not p.is_absolute():
        p = REPO_ROOT / p
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _read_f32_vector(path: Path, expected_dim: int) -> list[float] | None:
    if not path.is_file() or path.stat().st_size < expected_dim * 4:
        return None
    raw = path.read_bytes()[: expected_dim * 4]
    return list(struct.unpack(f"<{expected_dim}f", raw))


def _parse_llamacpp_log_ts_ms(ts: str) -> float | None:
    """Parse `llama-server` log timestamp `M.SS.mmm.uuu` into milliseconds."""
    m = re.match(r"^(\d+)\.(\d{2})\.(\d{3})\.(\d{3})$", ts.strip())
    if not m:
        return None
    mins, secs, ms, us = (int(m.group(i)) for i in (1, 2, 3, 4))
    return ((mins * 60 + secs) * 1000.0) + ms + (us / 1000.0)


def _parse_llamacpp_slot_timings(
    log_text: str,
    warmup_calls: int,
    n_measured: int | None = None,
) -> list[float]:
    """Parse server-side `llama-server` slot timings (ms) from log output."""
    slot_starts: dict[int, float] = {}
    slot_timings: list[float] = []
    total_timings: list[float] = []
    for line in log_text.splitlines():
        m_launch = re.search(r"^(\d+\.\d{2}\.\d{3}\.\d{3})\s+.*?\blaunch_slot_:\s+id\s+\d+\s+\|\s+task\s+(\d+)", line)
        if m_launch:
            t_ms = _parse_llamacpp_log_ts_ms(m_launch.group(1))
            if t_ms is not None:
                slot_starts[int(m_launch.group(2))] = t_ms
            continue
        m_rel = re.search(r"^(\d+\.\d{2}\.\d{3}\.\d{3})\s+.*?\brelease:\s+id\s+\d+\s+\|\s+task\s+(\d+)", line)
        if m_rel:
            t_ms = _parse_llamacpp_log_ts_ms(m_rel.group(1))
            tid = int(m_rel.group(2))
            t_start = slot_starts.pop(tid, None)
            if t_ms is not None and t_start is not None and t_ms >= t_start:
                slot_timings.append(round(t_ms - t_start, 3))
            continue
        m_tot = re.search(r"total time\s*=\s*([0-9.]+)\s*ms", line)
        if m_tot:
            try:
                total_timings.append(float(m_tot.group(1)))
            except ValueError:
                pass
    timings = slot_timings if slot_timings else total_timings
    if warmup_calls > 0 and len(timings) <= warmup_calls:
        return []
    start = warmup_calls if warmup_calls > 0 else 0
    end = (start + n_measured) if (n_measured is not None and n_measured > 0) else None
    return timings[start:end]


def _parse_duration_header_ms(raw: str | None) -> float | None:
    """Parse HTTP timing header (`ns`, `us`/`µs`, `ms`, `s`, or bare ms) into milliseconds."""
    if raw is None:
        return None
    m = re.match(
        r"^\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s*(ns|us|\u00b5s|\u03bcs|ms|s)?\s*$",
        str(raw),
        flags=re.IGNORECASE,
    )
    if not m:
        return None
    try:
        val = float(m.group(1))
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    unit = (m.group(2) or "ms").lower()
    if unit == "ns":
        return val / 1_000_000.0
    if unit in ("us", "\u00b5s", "\u03bcs"):
        return val / 1_000.0
    if unit == "s":
        return val * 1000.0
    return val


def _drive_http_e2e(
    *,
    host: str,
    port: int,
    endpoint: str,
    model_name: str,
    expected_dim: int,
    prompts: list[str],
    warmup: int,
    reps: int,
    fixed_reps: bool,
    existing_conn: http.client.HTTPConnection | None = None,
    on_warmup_done: Any = None,
    on_measured_done: Any = None,
) -> tuple[list[float], list[float], list[float], int]:
    """Run two-phase warmup + adaptive measured loop over persistent HTTP/1.1 Keep-Alive.

    Returns `(samples_ms, first_vec, server_timings_ms, warmup_calls)`.
    """
    conn = existing_conn if existing_conn is not None else http.client.HTTPConnection(host, port, timeout=180)
    headers = {"Content-Type": "application/json", "Connection": "keep-alive"}

    def _post(text: str) -> tuple[float, list[float], float | None]:
        nonlocal conn
        payload = {"input": [text], "model": model_name} if endpoint == "/v1/embeddings" else {"inputs": [text]}
        data = json.dumps(payload).encode("utf-8")
        last_exc: Exception | None = None
        for _ in range(2):
            try:
                t0 = time.perf_counter_ns()
                conn.request("POST", endpoint, body=data, headers=headers)
                resp = conn.getresponse()
                body = resp.read()
                dt_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                if resp.status < 200 or resp.status >= 300:
                    msg = body.decode("utf-8", errors="replace")[:400]
                    if _OOM_PATTERN.search(msg):
                        raise MemoryError(msg)
                    raise RuntimeError(f"HTTP {resp.status} {endpoint}: {msg}")
                srv_ms = _parse_duration_header_ms(resp.getheader("x-compute-time"))
                vec = _extract_http_embedding(body, endpoint, expected_dim)
                return dt_ms, vec, srv_ms
            except (http.client.HTTPException, OSError, BrokenPipeError) as exc:
                last_exc = exc
                try:
                    conn.close()
                except Exception:
                    pass
                conn = http.client.HTTPConnection(host, port, timeout=180)
        raise RuntimeError(f"HTTP Keep-Alive request failed: {last_exc}") from last_exc

    try:
        warmup_calls = 0
        settle_median_ms = 0.0
        if warmup == 1:
            settle_median_ms, _, _ = _post(prompts[0])
            warmup_calls = 1
        elif warmup >= 2:
            first_lat, _, _ = _post(prompts[0])
            t_settle0 = time.perf_counter()
            extra = 0
            settle_lats: list[float] = []
            while extra < (warmup - 1) or ((time.perf_counter() - t_settle0) * 1000.0 < 200.0 and extra < 199):
                idx = (1 + extra) % len(prompts)
                lat_w, _, _ = _post(prompts[idx])
                settle_lats.append(lat_w)
                extra += 1
            settle_median_ms = statistics.median(settle_lats) if settle_lats else first_lat
            warmup_calls = 1 + extra

        if warmup >= 2 and not fixed_reps and settle_median_ms > 0.0:
            n_measured = max(reps, min(200, math.ceil(250.0 / settle_median_ms)))
        else:
            n_measured = max(1, reps)

        if on_warmup_done is not None:
            on_warmup_done()

        samples_ms: list[float] = []
        server_timings_ms: list[float] = []
        first_vec: list[float] = []
        for k in range(n_measured):
            prompt = prompts[(warmup_calls + k) % len(prompts)]
            dt_ms, vec, srv_ms = _post(prompt)
            samples_ms.append(dt_ms)
            if srv_ms is not None:
                server_timings_ms.append(srv_ms)
            if k == 0:
                first_vec = vec

        if on_measured_done is not None:
            on_measured_done()

        return samples_ms, first_vec, server_timings_ms, warmup_calls
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _run_geru_prompts_jsonl_spawn(
    *,
    bench_bin: str,
    geru_path: Path,
    pool_path: Path,
    device: str,
    threads: int,
    gpu_device: int,
    warmup: int,
    reps: int,
    fixed_reps: bool,
    max_ram_mb: int | None,
    f32_out: Path | None,
    mon_json: Path,
    log_path: Path,
    plan_gpu_uuid: str | None,
    env: dict[str, str],
) -> tuple[int, str, dict[str, Any]]:
    """Run one `geru-benchmark --prompts-jsonl` worker gated by MEASURED_WINDOW sentinels."""
    cmd = [
        bench_bin,
        "--prompts-jsonl",
        str(pool_path),
        "--model",
        str(geru_path),
        "--device",
        device,
        "--threads",
        str(threads),
        "--warmup",
        str(warmup),
        "--reps",
        str(reps),
        "--warmup-settle-ms",
        "200" if warmup >= 2 else "0",
        "--min-window-ms",
        "250" if warmup >= 2 else "0",
    ]
    if max_ram_mb is not None:
        cmd.extend(["--max-ram-mb", str(max_ram_mb)])
    if f32_out is not None:
        cmd.extend(["--out-f32", str(f32_out)])
    if fixed_reps:
        cmd.append("--fixed-reps")
    if device == "cuda":
        cmd.append("--strict-cuda")
    elif device == "vulkan":
        cmd.extend(["--gpu-device", str(gpu_device)])

    mon = MonitorSession(
        out_json=mon_json,
        gpu_uuid=plan_gpu_uuid if device in ("cuda", "vulkan") else None,
        is_vulkan=(device == "vulkan"),
        no_gpu=(device == "cpu"),
    )
    proc: subprocess.Popen[Any] | None = None
    out_lines: list[str] = []
    window_started = False
    window_ended = False
    mon.start()
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        mon.attach_pid(proc.pid)
        assert proc.stdout is not None
        for ln in proc.stdout:
            out_lines.append(ln)
            stripped = ln.strip()
            if stripped == "MEASURED_WINDOW_START" and not window_started:
                mon.start_window()
                window_started = True
            elif stripped == "MEASURED_WINDOW_END" and not window_ended:
                mon.end_window()
                window_ended = True
        proc.wait(timeout=300)
        if window_started and not window_ended:
            mon.end_window()
    except Exception:
        if proc is not None and proc.poll() is None:
            proc.kill()
            try:
                proc.communicate(timeout=5)
            except Exception:
                pass
        raise
    finally:
        telem = mon.stop_and_read()

    stdout_txt = "".join(out_lines)
    log_path.write_text(stdout_txt, encoding="utf-8")
    rc = proc.returncode if proc is not None and proc.returncode is not None else 1
    return rc, stdout_txt, telem


def _finalize_e2e_telemetry(
    cell: BenchCellResult,
    *,
    ram_peaks: list[float],
    win_ram_peaks: list[float],
    vram_peaks: list[float],
    win_vram_peaks: list[float],
    sm_clocks: list[float],
    steal_vals: list[float],
    start_temps: list[float],
    end_temps: list[float],
) -> None:
    if ram_peaks:
        cell.peak_ram_mib = max(ram_peaks)
    if win_ram_peaks:
        cell.window_peak_ram_mib = max(win_ram_peaks)
    if vram_peaks:
        cell.peak_vram_mib = max(vram_peaks)
    if win_vram_peaks:
        cell.window_peak_vram_mib = max(win_vram_peaks)
    if sm_clocks:
        cell.active_sm_clock_mhz = statistics.median(sm_clocks)
    if steal_vals:
        cell.steal_pct = max(steal_vals)
    if start_temps:
        cell.start_temp_c = start_temps[0]
    if end_temps:
        cell.end_temp_c = end_temps[-1]


def _run_geru_e2e_and_cold(
    *,
    plan: PreflightPlan,
    args: argparse.Namespace,
    model_key: str,
    model_meta: dict[str, Any],
    device: str,
    pool_32: Path,
    pool_512: Path,
    env: dict[str, str],
    run_logs_dir: Path,
    oracle_vec: list[float] | None,
    probe_text: str,
    eff_reps: int,
    eff_cold_reps: int,
    nvml: NvmlSampler | None,
    idle_temp_c: float | None,
    baseline_gpu_pids: set[int],
    artifact_sha256: str | None = None,
    initial_cooldown_timed_out: bool = False,
    max_ram_mb: int | None = None,
    run_parity_checks: bool = True,
    cpu_cooldown_s: float = 0.0,
) -> tuple[BenchCellResult, list[float] | None, str]:
    models_dir = resolve_models_dir()
    geru_path = models_dir / model_meta["geru_filename"]
    hidden_size = int(model_meta["hidden_size"])
    bench_bin = str(_resolve_geru_exe("geru-benchmark", args.geru_bin_dir))
    geru_bin = str(_resolve_geru_exe("geru", args.geru_bin_dir))
    jit_mode = "disabled_isolated" if args.cold_no_jit_cache else "warm_preflight"
    cap_tag = f"_ram{max_ram_mb}m" if max_ram_mb is not None else ""
    disp = (
        f"GERu ({device.upper()}, <= {max_ram_mb} MiB)"
        if max_ram_mb is not None
        else f"GERu ({device.upper()})"
    )

    cell = BenchCellResult(
        table="e2e",
        model_key=model_key,
        model_display=model_meta["display_name"],
        runtime="geru",
        runtime_display=disp,
        device=device,
        track="8-bit",
        exec_mode="native",
        jit_cache_mode=jit_mode,
        pack_flags=args.geru_pack_flags,
        artifact_origin="local_convert_from_hf_safetensors",
        artifact_sha256=artifact_sha256,
        max_ram_mb=max_ram_mb,
        cooldown_timed_out=initial_cooldown_timed_out,
        server_timing_source="in_process_cli",
    )

    ram_peaks: list[float] = []
    win_ram_peaks: list[float] = []
    vram_peaks: list[float] = []
    win_vram_peaks: list[float] = []
    sm_clocks: list[float] = []
    steal_vals: list[float] = []
    start_temps: list[float] = []
    end_temps: list[float] = []
    first_32_vec: list[float] | None = None

    for idx_seq, (seq_len, pool_path) in enumerate(((32, pool_32), (512, pool_512))):
        if idx_seq > 0 and device in ("cuda", "vulkan"):
            if cooldown_gpu_thermal_and_idle(
                baseline_pids=baseline_gpu_pids,
                nvml=nvml,
                idle_temp_c=idle_temp_c,
                gpu_uuid=plan.gpu_uuid,
            ):
                cell.cooldown_timed_out = True

        tag = f"e2e_geru_{model_key}_{device}{cap_tag}_{seq_len}t"
        f32_out = (run_logs_dir / f"{tag}_first.f32") if seq_len == 32 else None
        mon_json = run_logs_dir / f"{tag}_telemetry.json"
        log_path = run_logs_dir / f"{tag}.log"

        rc, stdout_txt, telem = _run_geru_prompts_jsonl_spawn(
            bench_bin=bench_bin,
            geru_path=geru_path,
            pool_path=pool_path,
            device=device,
            threads=plan.threads,
            gpu_device=args.gpu_device,
            warmup=args.warmup,
            reps=eff_reps,
            fixed_reps=args.fixed_reps,
            max_ram_mb=max_ram_mb,
            f32_out=f32_out,
            mon_json=mon_json,
            log_path=log_path,
            plan_gpu_uuid=plan.gpu_uuid,
            env=env,
        )
        if rc != 0:
            if _OOM_PATTERN.search(stdout_txt):
                cell.status = "OOM"
                cell.notes = f"OOM at {seq_len}t"
                _finalize_e2e_telemetry(
                    cell,
                    ram_peaks=ram_peaks,
                    win_ram_peaks=win_ram_peaks,
                    vram_peaks=vram_peaks,
                    win_vram_peaks=win_vram_peaks,
                    sm_clocks=sm_clocks,
                    steal_vals=steal_vals,
                    start_temps=start_temps,
                    end_temps=end_temps,
                )
                return cell, first_32_vec, "process_cold_warm_cache"
            raise RuntimeError(f"geru-benchmark failed ({rc}): {stdout_txt[-600:]}")

        parsed = _parse_geru_e2e_json(stdout_txt)
        samples_list = [float(x) for x in parsed.get("samples_ms", [])]
        st = summarize_latencies(samples_list)
        if seq_len == 32:
            cell.samples_32t_ms = samples_list
            cell.lat_32t_mean_ms = st["mean_ms"] if st["mean_ms"] is not None else parsed.get("mean_ms")
            cell.lat_32t_std_ms = st["std_ms"]
            cell.lat_32t_p50_ms = st["p50_ms"] if st["p50_ms"] is not None else parsed.get("p50_ms")
            cell.lat_32t_min_ms = st["min_ms"] if st["min_ms"] is not None else parsed.get("min_ms")
            cell.lat_32t_max_ms = st["max_ms"] if st["max_ms"] is not None else parsed.get("max_ms")
            cell.lat_32t_cv_pct = st["cv_pct"]
            cell.lat_32t_n_measured = st["n"] or parsed.get("n_measured")
            if f32_out is not None:
                first_32_vec = _read_f32_vector(f32_out, hidden_size)
                f32_out.unlink(missing_ok=True)
        else:
            cell.samples_512t_ms = samples_list
            cell.lat_512t_mean_ms = st["mean_ms"] if st["mean_ms"] is not None else parsed.get("mean_ms")
            cell.lat_512t_std_ms = st["std_ms"]
            cell.lat_512t_p50_ms = st["p50_ms"] if st["p50_ms"] is not None else parsed.get("p50_ms")
            cell.lat_512t_min_ms = st["min_ms"] if st["min_ms"] is not None else parsed.get("min_ms")
            cell.lat_512t_max_ms = st["max_ms"] if st["max_ms"] is not None else parsed.get("max_ms")
            cell.lat_512t_cv_pct = st["cv_pct"]
            cell.lat_512t_n_measured = st["n"] or parsed.get("n_measured")

        if telem.get("ram_metric") and telem["ram_metric"] != "none":
            cell.ram_metric = telem["ram_metric"]
        ram_val = telem.get("peak_ram_mib")
        if ram_val is not None:
            ram_f = float(ram_val)
            ram_peaks.append(ram_f)
            if seq_len == 32:
                cell.peak_ram_32t_mib = ram_f
            else:
                cell.peak_ram_512t_mib = ram_f
        win_ram_val = telem.get("window_peak_ram_mib")
        if win_ram_val is not None:
            win_ram_peaks.append(float(win_ram_val))

        if device in ("cuda", "vulkan"):
            if telem.get("vram_attribution") and telem["vram_attribution"] != "none":
                cell.vram_attribution = telem["vram_attribution"]
            vram_val = telem.get("peak_vram_mib")
            if vram_val is not None:
                vram_f = float(vram_val)
                vram_peaks.append(vram_f)
                if seq_len == 32:
                    cell.peak_vram_32t_mib = vram_f
                else:
                    cell.peak_vram_512t_mib = vram_f
            win_vram_val = telem.get("window_peak_vram_mib")
            if win_vram_val is not None:
                win_vram_peaks.append(float(win_vram_val))
            if telem.get("active_sm_clock_mhz") is not None:
                sm_clocks.append(float(telem["active_sm_clock_mhz"]))
            if telem.get("start_temp_c") is not None:
                start_temps.append(float(telem["start_temp_c"]))
            if telem.get("end_temp_c") is not None:
                end_temps.append(float(telem["end_temp_c"]))
        if telem.get("steal_pct") is not None:
            steal_vals.append(float(telem["steal_pct"]))

    _finalize_e2e_telemetry(
        cell,
        ram_peaks=ram_peaks,
        win_ram_peaks=win_ram_peaks,
        vram_peaks=vram_peaks,
        win_vram_peaks=win_vram_peaks,
        sm_clocks=sm_clocks,
        steal_vals=steal_vals,
        start_temps=start_temps,
        end_temps=end_temps,
    )

    # Cold-Start TTFE (B=1, 32t)
    cold_regime = "process_cold_warm_cache"
    if eff_cold_reps > 0:
        prompts_32 = read_prompts_jsonl(pool_32)
        single_32 = run_logs_dir / f"cold_single_{model_key}{cap_tag}_32t.jsonl"
        single_32.write_text(json.dumps({"text": prompts_32[0]}) + "\n", encoding="utf-8")

        def _spawn_geru_cold(idx: int) -> float:
            c_env = env.copy()
            tmp_jit = run_logs_dir / f"jit_geru_{model_key}_{device}{cap_tag}_{idx}"
            if args.cold_no_jit_cache:
                tmp_jit.mkdir(parents=True, exist_ok=True)
                apply_cold_no_jit_env(c_env, tmp_jit)
            c_cmd = [
                bench_bin,
                "--prompts-jsonl",
                str(single_32),
                "--model",
                str(geru_path),
                "--device",
                device,
                "--threads",
                str(plan.threads),
                "--warmup",
                "0",
                "--reps",
                "1",
                "--fixed-reps",
                "--ready-sentinel",
            ]
            if max_ram_mb is not None:
                c_cmd.extend(["--max-ram-mb", str(max_ram_mb)])
            if device == "cuda":
                c_cmd.append("--strict-cuda")
            elif device == "vulkan":
                c_cmd.extend(["--gpu-device", str(args.gpu_device)])

            t0 = time.perf_counter_ns()
            p = subprocess.Popen(
                c_cmd,
                cwd=str(REPO_ROOT),
                env=c_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            t1: int | None = None
            raw_vec_json: str | None = None
            stderr_txt = ""
            try:
                assert p.stdout is not None
                for ln in p.stdout:
                    s = ln.strip()
                    if s.startswith("FIRST_VECTOR_JSON:"):
                        raw_vec_json = s[len("FIRST_VECTOR_JSON:") :]
                    elif s == "FIRST_VECTOR_READY":
                        t1 = time.perf_counter_ns()
                        break
                _, stderr_txt = p.communicate(timeout=180)
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait(timeout=5)
                if tmp_jit.exists():
                    shutil.rmtree(tmp_jit, ignore_errors=True)
            if p.returncode != 0 or t1 is None:
                if _OOM_PATTERN.search(stderr_txt):
                    raise MemoryError(stderr_txt[-500:])
                raise RuntimeError(f"GERu cold spawn failed (rc={p.returncode}): {stderr_txt[-500:]}")
            if raw_vec_json is not None:
                first_vec_json = json.loads(raw_vec_json)
                if len(first_vec_json) != hidden_size:
                    raise RuntimeError(
                        f"GERu cold spawn embedding dim mismatch: got {len(first_vec_json)}, expected {hidden_size}"
                    )
                _validate_finite_vector([float(x) for x in first_vec_json], "geru cold")
            return (t1 - t0) / 1_000_000.0

        try:
            # Step 0: Untimed JIT pre-flight unless --cold-no-jit-cache
            if not args.cold_no_jit_cache:
                _ = _spawn_geru_cold(-1)
            elif not args.evict_os_cache:
                _warm_os_page_cache([geru_path])

            cold_samples: list[float] = []
            mincore_vals: list[float] = []
            rep_regimes: list[str] = []
            for rep_idx in range(eff_cold_reps):
                if device in ("cuda", "vulkan"):
                    timed_out = cooldown_gpu_thermal_and_idle(
                        baseline_pids=baseline_gpu_pids,
                        nvml=nvml,
                        idle_temp_c=idle_temp_c,
                        gpu_uuid=plan.gpu_uuid,
                        settle_s=2.0,
                    )
                    if timed_out:
                        cell.cooldown_timed_out = True
                else:
                    time.sleep(max(0.2, cpu_cooldown_s))
                rep_regime, mc_pct = evict_model_files_and_label_regime([geru_path], args.evict_os_cache)
                rep_regimes.append(rep_regime)
                if mc_pct is not None:
                    mincore_vals.append(mc_pct)
                cold_samples.append(_spawn_geru_cold(rep_idx))
            cold_regime = _aggregate_cold_regimes(rep_regimes)
            cs = summarize_latencies(cold_samples)
            cell.samples_cold_ms = cold_samples
            cell.cold_ttfe_ms = cs["mean_ms"]
            cell.cold_ttfe_std_ms = cs["std_ms"]
            cell.cold_ttfe_p50_ms = cs["p50_ms"]
            cell.cold_ttfe_min_ms = cs["min_ms"]
            cell.cold_ttfe_max_ms = cs["max_ms"]
            cell.cold_ttfe_cv_pct = cs["cv_pct"]
            cell.cold_ttfe_n_measured = cs["n"]
            cell.cold_regime = cold_regime
            if mincore_vals:
                cell.mincore_resident_pct = max(mincore_vals)
        except (MemoryError, RuntimeError) as exc:
            if isinstance(exc, MemoryError) or _OOM_PATTERN.search(str(exc)):
                cell.status = "OOM"
                cell.notes = (cell.notes + "; " if cell.notes else "") + "OOM during cold-start spawn"
            else:
                raise
        finally:
            single_32.unlink(missing_ok=True)

    # Single-probe BF16 oracle check (when oracle exists and parity checks are enabled)
    if run_parity_checks and oracle_vec is not None:
        probe_cmd = [
            geru_bin,
            "--model",
            str(geru_path),
            "--prompt",
            probe_text,
            "--device",
            device,
            "--threads",
            str(plan.threads),
            "--json",
        ]
        if max_ram_mb is not None:
            probe_cmd.extend(["--max-ram-mb", str(max_ram_mb)])
        if device == "vulkan":
            probe_cmd.extend(["--gpu-device", str(args.gpu_device)])
        pr = subprocess.run(probe_cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=180)
        if pr.returncode == 0 and pr.stdout.strip():
            obj = json.loads(pr.stdout)
            vec = [float(x) for x in obj["embedding"]]
            cell.cosine_parity = _cosine_f32(vec, oracle_vec)
            cell.cosine_ref_label = "BF16 Oracle"

    return cell, first_32_vec, cold_regime


def _run_geru_memory_sweep_point(
    *,
    plan: PreflightPlan,
    args: argparse.Namespace,
    model_key: str,
    model_meta: dict[str, Any],
    pool_512: Path,
    env: dict[str, str],
    run_logs_dir: Path,
    eff_reps: int,
    ram_cap_mb: int,
) -> MemorySweepRow:
    models_dir = resolve_models_dir()
    geru_path = models_dir / model_meta["geru_filename"]
    model_size_mib = geru_path.stat().st_size / (1024.0 * 1024.0) if geru_path.is_file() else 0.0
    bench_bin = str(_resolve_geru_exe("geru-benchmark", args.geru_bin_dir))
    tag = f"sweep_geru_{model_key}_cpu_ram{ram_cap_mb}m_512t"
    mon_json = run_logs_dir / f"{tag}_telemetry.json"
    log_path = run_logs_dir / f"{tag}.log"

    rc, stdout_txt, telem = _run_geru_prompts_jsonl_spawn(
        bench_bin=bench_bin,
        geru_path=geru_path,
        pool_path=pool_512,
        device="cpu",
        threads=plan.threads,
        gpu_device=args.gpu_device,
        warmup=args.warmup,
        reps=eff_reps,
        fixed_reps=args.fixed_reps,
        max_ram_mb=ram_cap_mb,
        f32_out=None,
        mon_json=mon_json,
        log_path=log_path,
        plan_gpu_uuid=None,
        env=env,
    )
    row = MemorySweepRow(
        model_key=model_key,
        model_display=model_meta["display_name"],
        model_size_mib=model_size_mib,
        ram_cap=str(ram_cap_mb),
    )
    if rc != 0:
        row.status = "OOM" if _OOM_PATTERN.search(stdout_txt) else "ERROR"
        row.notes = f"Exit {rc} at --max-ram-mb {ram_cap_mb}"
        return row
    parsed = _parse_geru_e2e_json(stdout_txt)
    samples = [float(x) for x in parsed.get("samples_ms", [])]
    st = summarize_latencies(samples)
    row.lat_512t_mean_ms = st["mean_ms"] if st["mean_ms"] is not None else parsed.get("mean_ms")
    row.lat_512t_std_ms = st["std_ms"]
    row.lat_512t_n_measured = st["n"] or parsed.get("n_measured")
    if telem.get("ram_metric") and telem["ram_metric"] != "none":
        row.ram_metric = telem["ram_metric"]
    if telem.get("peak_ram_mib") is not None:
        row.peak_ram_mib = float(telem["peak_ram_mib"])
    return row


def _resolve_llamacpp_dir_for_device(device: str) -> Path:
    if device == "cuda":
        d = resolve_llamacpp_cuda_dir() or resolve_llamacpp_dir()
    elif device == "vulkan":
        d = resolve_llamacpp_vulkan_dir() or resolve_llamacpp_dir()
    else:
        d = resolve_llamacpp_dir()
    if d is None:
        raise FileNotFoundError(f"llama.cpp binaries not found for device '{device}'")
    return d


def _collect_hf_evict_files(hf_dir: Path, model_meta: dict[str, Any]) -> list[Path]:
    """Collect `.safetensors` plus tokenizer and config files for OS page-cache eviction."""
    out: list[Path] = []
    seen: set[Path] = set()
    for f in model_meta.get("files", []):
        rel = str(f["path"])
        if rel.endswith(".safetensors"):
            p = hf_dir / rel
            if p not in seen:
                seen.add(p)
                out.append(p)
    for extra in (
        "tokenizer.json",
        "tokenizer_config.json",
        "config.json",
        "vocab.json",
        "merges.txt",
        "1_Pooling/config.json",
        "modules.json",
    ):
        p = hf_dir / extra
        if p.is_file() and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _docker_jit_args(runtime: str, cold_no_jit_cache: bool, idx: int | None = None) -> list[str]:
    if cold_no_jit_cache:
        suffix = f"_{idx}" if idx is not None else ""
        base = f"/tmp/jit_cache_{runtime}{suffix}"
        return [
            "-e", "CUDA_CACHE_DISABLE=1",
            "-e", f"CUDA_CACHE_PATH={base}/nv",
            "-e", "TORCHINDUCTOR_FX_GRAPH_CACHE=0",
            "-e", f"TORCHINDUCTOR_CACHE_DIR={base}/inductor",
            "-e", f"TRITON_CACHE_DIR={base}/triton",
            "-e", f"VLLM_CACHE_ROOT={base}/vllm",
            "-e", "MESA_SHADER_CACHE_DISABLE=true",
            "-e", f"MESA_SHADER_CACHE_DIR={base}/mesa",
            "-e", f"AMD_VK_PIPELINE_CACHE_PATH={base}/vk",
            "-e", "__GL_SHADER_DISK_CACHE=0",
            "-e", f"__GL_SHADER_DISK_CACHE_PATH={base}/gl",
        ]
    host_jit = _ensure_host_jit_cache_dirs(runtime)
    return [
        "-v", f"{host_jit.resolve().as_posix()}:/jit_cache:rw",
        "-e", "CUDA_CACHE_PATH=/jit_cache/nv",
        "-e", "TRITON_CACHE_DIR=/jit_cache/triton",
        "-e", "TORCHINDUCTOR_CACHE_DIR=/jit_cache/inductor",
        "-e", "VLLM_CACHE_ROOT=/jit_cache/vllm",
        "-e", "MESA_SHADER_CACHE_DIR=/jit_cache/mesa",
        "-e", "__GL_SHADER_DISK_CACHE_PATH=/jit_cache/gl",
    ]


def _build_http_server_cmd_and_env(
    *,
    runtime: str,
    device: str,
    plan: PreflightPlan,
    args: argparse.Namespace,
    model_meta: dict[str, Any],
    port: int,
    base_env: dict[str, str],
    docker_create_mode: bool = False,
    cold_no_jit_cache: bool = False,
    cold_idx: int | None = None,
) -> tuple[list[str], dict[str, str], str, str, str | None, list[Path]]:
    """Build `(cmd, env, endpoint, model_id_arg, docker_cid, model_files_to_evict)`."""
    models_dir = resolve_models_dir()
    hf_subdir = model_meta["hf_subdir"]
    hf_dir = models_dir / "hf_official" / hf_subdir
    q8_path = models_dir / model_meta["q8_0_gguf_filename"]
    env = base_env.copy()

    if runtime == "llamacpp":
        lcpp_dir = _resolve_llamacpp_dir_for_device(device)
        env = _prepend_lib_path(env, lcpp_dir)
        srv_bin = str(lcpp_dir / exe_name("llama-server"))
        ngl = "99" if device in ("cuda", "vulkan") else "0"
        cmd = [
            srv_bin,
            "-m",
            str(q8_path),
            "-ngl",
            ngl,
            "-fa",
            "on",
            "-t",
            str(plan.threads),
            "--embedding",
            "--pooling",
            "last",
            "-np",
            "1",
            "-c",
            "528",
            "-b",
            "528",
            "-ub",
            "528",
            "--no-cache-prompt",
            "--cache-ram",
            "0",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        if device == "vulkan":
            cmd.extend(["-dev", f"Vulkan{args.gpu_device}"])
        return cmd, env, "/v1/embeddings", str(q8_path), None, [q8_path]

    if runtime == "tei":
        tei_dtype = "float32" if device == "cpu" else plan.tei_dtype
        img = plan.tei_cpu_image if device == "cpu" else plan.tei_gpu_image
        hf_files = _collect_hf_evict_files(hf_dir, model_meta)
        if plan.exec_mode == "docker":
            cid = f"geru-bench-tei-{os.getpid()}-{port}"
            subcmd = ["create"] if docker_create_mode else ["run", "--rm"]
            cmd = [
                "docker",
                *subcmd,
                "--name",
                cid,
                "--network",
                "host",
                "--cpus",
                str(plan.threads),
                "-v",
                f"{models_dir.resolve().as_posix()}:/models:ro",
                "-v",
                f"{CACHE_DIR.resolve().as_posix()}:/cache:ro",
                "-e",
                "HOME=/tmp",
                "-e",
                "HF_HUB_OFFLINE=1",
                "-e",
                "TRANSFORMERS_OFFLINE=1",
                "-e",
                "HF_HOME=/cache/hf",
                "-e",
                f"OMP_NUM_THREADS={plan.threads}",
                "-e",
                f"RAYON_NUM_THREADS={plan.threads}",
                "-e",
                f"MKL_NUM_THREADS={plan.threads}",
                "-e",
                f"OPENBLAS_NUM_THREADS={plan.threads}",
            ]
            if hasattr(os, "getuid") and hasattr(os, "getgid"):
                cmd.extend(["--user", f"{os.getuid()}:{os.getgid()}", "-e", "USER=geru"])
            if device == "cuda":
                gpu_arg = f"device={plan.gpu_uuid}" if plan.gpu_uuid else "all"
                cmd.extend(["--gpus", gpu_arg, "-e", "CUDA_VISIBLE_DEVICES=0"])
            cmd.extend(_docker_jit_args("tei", cold_no_jit_cache, cold_idx))
            cmd.extend(
                [
                    img,
                    "--model-id",
                    f"/models/hf_official/{hf_subdir}",
                    "--dtype",
                    tei_dtype,
                    "--pooling",
                    "last-token",
                    "--max-client-batch-size",
                    "1",
                    "--max-batch-tokens",
                    "528",
                    "--hostname",
                    "127.0.0.1",
                    "--port",
                    str(port),
                ]
            )
            return cmd, env, "/embed", f"/models/hf_official/{hf_subdir}", cid, hf_files

        tei_bin = resolve_tei_bin(None)
        if tei_bin is None:
            raise FileNotFoundError("text-embeddings-router binary not found for native TEI")
        env = _prepend_lib_path(env, tei_bin.parent)
        cmd = [
            str(tei_bin),
            "--model-id",
            str(hf_dir),
            "--dtype",
            tei_dtype,
            "--pooling",
            "last-token",
            "--max-client-batch-size",
            "1",
            "--max-batch-tokens",
            "528",
            "--hostname",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        return cmd, env, "/embed", str(hf_dir), None, hf_files

    if runtime == "vllm":
        hf_files = _collect_hf_evict_files(hf_dir, model_meta)
        if plan.exec_mode == "docker":
            cid = f"geru-bench-vllm-{os.getpid()}-{port}"
            gpu_arg = f"device={plan.gpu_uuid}" if plan.gpu_uuid else "all"
            subcmd = ["create"] if docker_create_mode else ["run", "--rm"]
            cmd = [
                "docker",
                *subcmd,
                "--name",
                cid,
                "--network",
                "host",
                "--ipc=host",
                "--cpus",
                str(plan.threads),
                "--gpus",
                gpu_arg,
                "-v",
                f"{models_dir.resolve().as_posix()}:/models:ro",
                "-v",
                f"{CACHE_DIR.resolve().as_posix()}:/cache:ro",
                "-e",
                "HOME=/tmp",
                "-e",
                "CUDA_VISIBLE_DEVICES=0",
                "-e",
                "HF_HUB_OFFLINE=1",
                "-e",
                "TRANSFORMERS_OFFLINE=1",
                "-e",
                "HF_HOME=/cache/hf",
                "-e",
                f"OMP_NUM_THREADS={plan.threads}",
                "-e",
                f"RAYON_NUM_THREADS={plan.threads}",
                "-e",
                f"MKL_NUM_THREADS={plan.threads}",
                "-e",
                f"OPENBLAS_NUM_THREADS={plan.threads}",
            ]
            if hasattr(os, "getuid") and hasattr(os, "getgid"):
                cmd.extend(["--user", f"{os.getuid()}:{os.getgid()}", "-e", "USER=geru"])
            cmd.extend(_docker_jit_args("vllm", cold_no_jit_cache, cold_idx))
            cmd.extend(
                [
                    plan.vllm_image,
                    "--model",
                    f"/models/hf_official/{hf_subdir}",
                    "--runner",
                    "pooling",
                    "--convert",
                    "embed",
                    "--dtype",
                    plan.gpu_dtype,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--max-model-len",
                    "528",
                    "--gpu-memory-utilization",
                    str(args.vllm_gpu_memory_utilization),
                    "--no-enable-prefix-caching",
                ]
            )
            return cmd, env, "/v1/embeddings", f"/models/hf_official/{hf_subdir}", cid, hf_files

        vllm_py = resolve_vllm_python(None)
        if vllm_py is None:
            raise FileNotFoundError("vLLM Python interpreter not found for native vLLM")
        cmd = [
            str(vllm_py),
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            str(hf_dir),
            "--runner",
            "pooling",
            "--convert",
            "embed",
            "--dtype",
            plan.gpu_dtype,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--max-model-len",
            "528",
            "--gpu-memory-utilization",
            str(args.vllm_gpu_memory_utilization),
            "--no-enable-prefix-caching",
        ]
        return cmd, env, "/v1/embeddings", str(hf_dir), None, hf_files

    raise ValueError(f"Unsupported HTTP runtime: {runtime}")


def _single_http_embed(host: str, port: int, endpoint: str, model_id: str, text: str, expected_dim: int) -> list[float]:
    conn = http.client.HTTPConnection(host, port, timeout=180)
    try:
        payload = {"input": [text], "model": model_id} if endpoint == "/v1/embeddings" else {"inputs": [text]}
        conn.request(
            "POST",
            endpoint,
            body=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        body = resp.read()
        if resp.status < 200 or resp.status >= 300:
            msg = body.decode("utf-8", errors="replace")[:400]
            if _OOM_PATTERN.search(msg):
                raise MemoryError(msg)
            raise RuntimeError(f"HTTP {resp.status}: {msg}")
        return _extract_http_embedding(body, endpoint, expected_dim)
    finally:
        conn.close()


def _terminate_server_and_docker(proc: subprocess.Popen[Any] | None, cid: str | None) -> None:
    if cid:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True, timeout=15)
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _run_http_e2e_and_cold(
    *,
    runtime: str,
    plan: PreflightPlan,
    args: argparse.Namespace,
    model_key: str,
    model_meta: dict[str, Any],
    device: str,
    pool_32: Path,
    pool_512: Path,
    base_env: dict[str, str],
    run_logs_dir: Path,
    oracle_vec: list[float] | None,
    geru_first_32_vec: list[float] | None,
    probe_text: str,
    eff_reps: int,
    eff_cold_reps: int,
    nvml: NvmlSampler | None,
    idle_temp_c: float | None,
    baseline_gpu_pids: set[int],
    artifact_sha256: str | None = None,
    initial_cooldown_timed_out: bool = False,
    cpu_cooldown_s: float = 0.0,
) -> tuple[BenchCellResult, list[float] | None, str]:
    hidden_size = int(model_meta["hidden_size"])
    if runtime == "llamacpp":
        track = "8-bit"
        exec_mode = "native"
        disp = f"llama.cpp ({device.upper()} Q8_0)"
        srv_source = "llama_server_slot_log"
    elif runtime == "tei":
        track = "FP32" if device == "cpu" else "FP16"
        exec_mode = plan.exec_mode
        disp = f"TEI ({device.upper()} {track})"
        srv_source = "tei_x_compute_time"
    else:
        track = "FP16" if plan.gpu_dtype == "float16" else "BF16"
        exec_mode = plan.exec_mode
        disp = f"vLLM ({device.upper()} {track})"
        srv_source = "client_rtt_only"

    jit_mode = "disabled_isolated" if args.cold_no_jit_cache else "warm_preflight"
    cell = BenchCellResult(
        table="e2e",
        model_key=model_key,
        model_display=model_meta["display_name"],
        runtime=runtime,
        runtime_display=disp,
        device=device,
        track=track,
        exec_mode=exec_mode,
        jit_cache_mode=jit_mode,
        artifact_origin="local_convert_from_hf_safetensors",
        artifact_sha256=artifact_sha256,
        cooldown_timed_out=initial_cooldown_timed_out,
        server_timing_source=srv_source,
    )

    prompts_32 = read_prompts_jsonl(pool_32)
    prompts_512 = read_prompts_jsonl(pool_512)

    ram_peaks: list[float] = []
    win_ram_peaks: list[float] = []
    vram_peaks: list[float] = []
    win_vram_peaks: list[float] = []
    sm_clocks: list[float] = []
    steal_vals: list[float] = []
    start_temps: list[float] = []
    end_temps: list[float] = []
    first_32_vec: list[float] | None = None
    probe_vec: list[float] | None = None
    evict_files: list[Path] = []

    for idx_seq, (seq_len, prompts_seq) in enumerate(((32, prompts_32), (512, prompts_512))):
        if idx_seq > 0 and device in ("cuda", "vulkan"):
            if cooldown_gpu_thermal_and_idle(
                baseline_pids=baseline_gpu_pids,
                nvml=nvml,
                idle_temp_c=idle_temp_c,
                gpu_uuid=plan.gpu_uuid,
            ):
                cell.cooldown_timed_out = True

        port = _find_free_port()
        srv_cmd, srv_env, endpoint, model_id, cid, evict_files = _build_http_server_cmd_and_env(
            runtime=runtime,
            device=device,
            plan=plan,
            args=args,
            model_meta=model_meta,
            port=port,
            base_env=base_env,
            docker_create_mode=(exec_mode == "docker"),
            cold_no_jit_cache=False,
        )
        if cid:
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True)
            subprocess.run(srv_cmd, check=True, capture_output=True, text=True)
            launch_cmd = ["docker", "start", "-a", cid]
        else:
            launch_cmd = srv_cmd

        log_path = run_logs_dir / f"e2e_{runtime}_{model_key}_{device}_{seq_len}t.log"
        mon_json = run_logs_dir / f"e2e_{runtime}_{model_key}_{device}_{seq_len}t_telemetry.json"

        mon = MonitorSession(
            out_json=mon_json,
            docker_cid=cid,
            gpu_uuid=plan.gpu_uuid if device in ("cuda", "vulkan") else None,
            is_vulkan=(device == "vulkan"),
            no_gpu=(device == "cpu"),
        )
        mon.start()
        proc: subprocess.Popen[Any] | None = None
        t_launch_ns = 0
        warmup_calls = 0
        telem: dict[str, Any] = {}
        mon_stopped = False

        try:
            with open(log_path, "w", encoding="utf-8") as log_f:
                t_launch_ns = time.perf_counter_ns()
                proc = subprocess.Popen(
                    launch_cmd,
                    cwd=str(REPO_ROOT),
                    env=srv_env,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                if not cid:
                    mon.attach_pid(proc.pid)
                ready_conn = _probe_http_server_ready(
                    proc=proc,
                    health_url=f"http://127.0.0.1:{port}/health",
                    timeout_s=300,
                    log_path=log_path,
                    return_conn=True,
                )

                samples_seq, first_vec_seq, srv_hdr_timings, warmup_calls = _drive_http_e2e(
                    host="127.0.0.1",
                    port=port,
                    endpoint=endpoint,
                    model_name=model_id,
                    expected_dim=hidden_size,
                    prompts=prompts_seq,
                    warmup=args.warmup,
                    reps=eff_reps,
                    fixed_reps=args.fixed_reps,
                    existing_conn=ready_conn,
                    on_warmup_done=mon.start_window,
                    on_measured_done=mon.end_window,
                )
                # Stop telemetry before the 32t parity probe request so probe_text cannot skew 32t peak RAM/VRAM.
                telem = mon.stop_and_read()
                mon_stopped = True
                if seq_len == 32:
                    first_32_vec = first_vec_seq
                    if oracle_vec is not None:
                        probe_vec = _single_http_embed(
                            "127.0.0.1", port, endpoint, model_id, probe_text, hidden_size
                        )

                st = summarize_latencies(samples_seq)
                if seq_len == 32:
                    cell.samples_32t_ms = samples_seq
                    cell.lat_32t_mean_ms = st["mean_ms"]
                    cell.lat_32t_std_ms = st["std_ms"]
                    cell.lat_32t_p50_ms = st["p50_ms"]
                    cell.lat_32t_min_ms = st["min_ms"]
                    cell.lat_32t_max_ms = st["max_ms"]
                    cell.lat_32t_cv_pct = st["cv_pct"]
                    cell.lat_32t_n_measured = st["n"]
                    if srv_hdr_timings:
                        cell.server_timing_32t_ms = srv_hdr_timings
                else:
                    cell.samples_512t_ms = samples_seq
                    cell.lat_512t_mean_ms = st["mean_ms"]
                    cell.lat_512t_std_ms = st["std_ms"]
                    cell.lat_512t_p50_ms = st["p50_ms"]
                    cell.lat_512t_min_ms = st["min_ms"]
                    cell.lat_512t_max_ms = st["max_ms"]
                    cell.lat_512t_cv_pct = st["cv_pct"]
                    cell.lat_512t_n_measured = st["n"]
                    if srv_hdr_timings:
                        cell.server_timing_512t_ms = srv_hdr_timings
        except (MemoryError, ValueError, RuntimeError) as exc:
            err_msg = str(exc)
            log_tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:] if log_path.is_file() else ""
            if isinstance(exc, MemoryError) or _OOM_PATTERN.search(err_msg + "\n" + log_tail):
                cell.status = "OOM"
                cell.notes = f"OOM at {seq_len}t during server init or inference"
                _finalize_e2e_telemetry(
                    cell,
                    ram_peaks=ram_peaks,
                    win_ram_peaks=win_ram_peaks,
                    vram_peaks=vram_peaks,
                    win_vram_peaks=win_vram_peaks,
                    sm_clocks=sm_clocks,
                    steal_vals=steal_vals,
                    start_temps=start_temps,
                    end_temps=end_temps,
                )
                if oracle_vec is not None and probe_vec is not None:
                    cell.cosine_parity = _cosine_f32(probe_vec, oracle_vec)
                    cell.cosine_ref_label = "BF16 Oracle"
                elif geru_first_32_vec is not None and first_32_vec is not None:
                    cell.cosine_parity = _cosine_f32(first_32_vec, geru_first_32_vec)
                    cell.cosine_ref_label = "GERu"
                return cell, first_32_vec, "process_cold_warm_cache"
            raise
        finally:
            _terminate_server_and_docker(proc, cid)
            if not mon_stopped:
                telem = mon.stop_and_read()

        if runtime == "llamacpp" and log_path.is_file():
            n_meas = len(cell.samples_32t_ms) if seq_len == 32 else len(cell.samples_512t_ms)
            slot_ms = _parse_llamacpp_slot_timings(
                log_path.read_text(encoding="utf-8", errors="replace"),
                warmup_calls=warmup_calls,
                n_measured=n_meas or None,
            )
            if seq_len == 32:
                cell.server_timing_32t_ms = slot_ms
            else:
                cell.server_timing_512t_ms = slot_ms
        elif runtime == "tei" and log_path.is_file():
            cur_timings = cell.server_timing_32t_ms if seq_len == 32 else cell.server_timing_512t_ms
            if not cur_timings:
                n_meas = len(cell.samples_32t_ms) if seq_len == 32 else len(cell.samples_512t_ms)
                tei_inf = _parse_tei_infer_times(log_path.read_text(encoding="utf-8", errors="replace"))
                if warmup_calls > 0 and len(tei_inf) <= warmup_calls:
                    sliced = []
                else:
                    start_i = warmup_calls if warmup_calls > 0 else 0
                    end_i = (start_i + n_meas) if n_meas > 0 else None
                    sliced = tei_inf[start_i:end_i]
                if seq_len == 32:
                    cell.server_timing_32t_ms = sliced
                else:
                    cell.server_timing_512t_ms = sliced

        if telem.get("ram_metric") and telem["ram_metric"] != "none":
            cell.ram_metric = telem["ram_metric"]
        ram_val = telem.get("peak_ram_mib")
        if ram_val is not None:
            ram_f = float(ram_val)
            ram_peaks.append(ram_f)
            if seq_len == 32:
                cell.peak_ram_32t_mib = ram_f
            else:
                cell.peak_ram_512t_mib = ram_f
        win_ram_val = telem.get("window_peak_ram_mib")
        if win_ram_val is not None:
            win_ram_peaks.append(float(win_ram_val))
        if cid and telem.get("t_container_pid_running_ns") is not None and t_launch_ns > 0:
            c_ms = round((int(telem["t_container_pid_running_ns"]) - t_launch_ns) / 1_000_000.0, 3)
            cell.container_start_ms = max(cell.container_start_ms or 0.0, c_ms)

        if device in ("cuda", "vulkan"):
            if telem.get("vram_attribution") and telem["vram_attribution"] != "none":
                cell.vram_attribution = telem["vram_attribution"]
            vram_val = telem.get("peak_vram_mib")
            if vram_val is not None:
                vram_f = float(vram_val)
                vram_peaks.append(vram_f)
                if seq_len == 32:
                    cell.peak_vram_32t_mib = vram_f
                else:
                    cell.peak_vram_512t_mib = vram_f
            win_vram_val = telem.get("window_peak_vram_mib")
            if win_vram_val is not None:
                win_vram_peaks.append(float(win_vram_val))
            if telem.get("active_sm_clock_mhz") is not None:
                sm_clocks.append(float(telem["active_sm_clock_mhz"]))
            if telem.get("start_temp_c") is not None:
                start_temps.append(float(telem["start_temp_c"]))
            if telem.get("end_temp_c") is not None:
                end_temps.append(float(telem["end_temp_c"]))
        if telem.get("steal_pct") is not None:
            steal_vals.append(float(telem["steal_pct"]))

    _finalize_e2e_telemetry(
        cell,
        ram_peaks=ram_peaks,
        win_ram_peaks=win_ram_peaks,
        vram_peaks=vram_peaks,
        win_vram_peaks=win_vram_peaks,
        sm_clocks=sm_clocks,
        steal_vals=steal_vals,
        start_temps=start_temps,
        end_temps=end_temps,
    )

    if oracle_vec is not None and probe_vec is not None:
        cell.cosine_parity = _cosine_f32(probe_vec, oracle_vec)
        cell.cosine_ref_label = "BF16 Oracle"
    elif geru_first_32_vec is not None and first_32_vec is not None:
        cell.cosine_parity = _cosine_f32(first_32_vec, geru_first_32_vec)
        cell.cosine_ref_label = "GERu"

    # Cold-Start TTFE (B=1, 32t)
    cold_regime = "process_cold_warm_cache"
    if eff_cold_reps > 0:
        def _spawn_http_cold(idx: int) -> float:
            c_port = _find_free_port()
            c_cmd, c_env, c_ep, c_mid, c_cid, _ = _build_http_server_cmd_and_env(
                runtime=runtime,
                device=device,
                plan=plan,
                args=args,
                model_meta=model_meta,
                port=c_port,
                base_env=base_env,
                docker_create_mode=(exec_mode == "docker"),
                cold_no_jit_cache=args.cold_no_jit_cache,
                cold_idx=idx,
            )
            tmp_jit = run_logs_dir / f"jit_{runtime}_{model_key}_{device}_{idx}"
            if args.cold_no_jit_cache and not c_cid:
                tmp_jit.mkdir(parents=True, exist_ok=True)
                apply_cold_no_jit_env(c_env, tmp_jit)
            if c_cid:
                subprocess.run(["docker", "rm", "-f", c_cid], capture_output=True)
                subprocess.run(c_cmd, check=True, capture_output=True, text=True)
                c_launch = ["docker", "start", "-a", c_cid]
            else:
                c_launch = c_cmd
            c_log = run_logs_dir / f"cold_{runtime}_{model_key}_{device}_{idx}.log"
            c_proc: subprocess.Popen[Any] | None = None
            probe_payload = (
                {"input": [prompts_32[0]], "model": c_mid}
                if c_ep == "/v1/embeddings"
                else {"inputs": [prompts_32[0]]}
            )
            probe_bytes = json.dumps(probe_payload).encode("utf-8")
            try:
                with open(c_log, "w", encoding="utf-8") as clf:
                    t0 = time.perf_counter_ns()
                    c_proc = subprocess.Popen(
                        c_launch,
                        cwd=str(REPO_ROOT),
                        env=c_env,
                        stdout=clf,
                        stderr=subprocess.STDOUT,
                        text=True,
                    )
                    _conn, body, t1, _hdrs = _probe_http_server_ready(
                        proc=c_proc,
                        health_url=f"http://127.0.0.1:{c_port}/health",
                        timeout_s=300,
                        log_path=c_log,
                        probe_endpoint=c_ep,
                        probe_body=probe_bytes,
                        return_conn=False,
                    )
                _ = _extract_http_embedding(body, c_ep, hidden_size)
                return (t1 - t0) / 1_000_000.0
            finally:
                _terminate_server_and_docker(c_proc, c_cid)
                if tmp_jit.exists():
                    shutil.rmtree(tmp_jit, ignore_errors=True)

        try:
            # Step 0: Untimed JIT pre-flight unless --cold-no-jit-cache
            if not args.cold_no_jit_cache:
                _ = _spawn_http_cold(-1)
            elif not args.evict_os_cache:
                _warm_os_page_cache(evict_files)

            cold_samples: list[float] = []
            mincore_vals: list[float] = []
            rep_regimes: list[str] = []
            for rep_idx in range(eff_cold_reps):
                if device in ("cuda", "vulkan"):
                    timed_out = cooldown_gpu_thermal_and_idle(
                        baseline_pids=baseline_gpu_pids,
                        nvml=nvml,
                        idle_temp_c=idle_temp_c,
                        gpu_uuid=plan.gpu_uuid,
                        settle_s=2.0,
                    )
                    if timed_out:
                        cell.cooldown_timed_out = True
                else:
                    time.sleep(max(0.2, cpu_cooldown_s))
                rep_regime, mc_pct = evict_model_files_and_label_regime(evict_files, args.evict_os_cache)
                rep_regimes.append(rep_regime)
                if mc_pct is not None:
                    mincore_vals.append(mc_pct)
                cold_samples.append(_spawn_http_cold(rep_idx))
            cold_regime = _aggregate_cold_regimes(rep_regimes)
            cs = summarize_latencies(cold_samples)
            cell.samples_cold_ms = cold_samples
            cell.cold_ttfe_ms = cs["mean_ms"]
            cell.cold_ttfe_std_ms = cs["std_ms"]
            cell.cold_ttfe_p50_ms = cs["p50_ms"]
            cell.cold_ttfe_min_ms = cs["min_ms"]
            cell.cold_ttfe_max_ms = cs["max_ms"]
            cell.cold_ttfe_cv_pct = cs["cv_pct"]
            cell.cold_ttfe_n_measured = cs["n"]
            cell.cold_regime = cold_regime
            if mincore_vals:
                cell.mincore_resident_pct = max(mincore_vals)
        except (MemoryError, RuntimeError) as exc:
            if isinstance(exc, MemoryError) or _OOM_PATTERN.search(str(exc)):
                cell.status = "OOM"
                cell.notes = (cell.notes + "; " if cell.notes else "") + "OOM during cold-start spawn"
            else:
                raise

    return cell, first_32_vec, cold_regime


def _summarize_llamabench_compute_samples(
    row: dict[str, Any],
    *,
    n_slice: int,
    n_measured: int,
    seq_len: int,
) -> tuple[dict[str, Any] | None, str | None]:
    """Slice warmup iterations off llama-bench `samples_ns` without warmup-polluted fallback."""
    samples_ns = row.get("samples_ns")
    if isinstance(samples_ns, list) and len(samples_ns) > 0:
        required = n_slice + n_measured
        if len(samples_ns) < required:
            return (
                None,
                f"llama-bench short samples_ns for {seq_len}t (got {len(samples_ns)}, expected >= {required})",
            )
        sliced_ms = [float(s) / 1e6 for s in samples_ns[n_slice : n_slice + n_measured]]
        return summarize_latencies(sliced_ms), None

    if n_slice > 0:
        return (
            None,
            f"llama-bench missing samples_ns for {seq_len}t with n_slice={n_slice}; refusing warmup-polluted avg_ns",
        )

    mean_ms = float(row["avg_ns"]) / 1e6
    std_val = float(row.get("stddev_ns", 0.0)) / 1e6
    std_ms = std_val if n_measured >= 2 else None
    cv_pct = (std_ms / mean_ms * 100.0) if (std_ms is not None and mean_ms > 0.0) else None
    return (
        {
            "n": n_measured,
            "mean_ms": mean_ms,
            "std_ms": std_ms,
            "p50_ms": mean_ms,
            "min_ms": mean_ms,
            "max_ms": mean_ms,
            "cv_pct": cv_pct,
        },
        None,
    )


def _run_compute_only(
    *,
    plan: PreflightPlan,
    args: argparse.Namespace,
    model_key: str,
    model_meta: dict[str, Any],
    device: str,
    base_env: dict[str, str],
    run_logs_dir: Path,
    eff_reps: int,
    geru_sha256: str | None = None,
    gguf_sha256: str | None = None,
    nvml: NvmlSampler | None = None,
    idle_temp_c: float | None = None,
    baseline_gpu_pids: set[int] | None = None,
    cpu_cooldown_s: float = 0.0,
) -> list[BenchCellResult]:
    """Run compute-only (`B=1`) pass for GERu and llama.cpp (`llama-bench`) in `--runtimes` order."""
    out: list[BenchCellResult] = []
    models_dir = resolve_models_dir()

    for rt in plan.runtimes:
        if rt not in ("geru", "llamacpp"):
            continue
        if out:
            if device == "cpu" and cpu_cooldown_s > 0.0:
                time.sleep(cpu_cooldown_s)
            elif device in ("cuda", "vulkan"):
                cooldown_gpu_thermal_and_idle(
                    baseline_pids=baseline_gpu_pids or set(),
                    nvml=nvml,
                    idle_temp_c=idle_temp_c,
                    gpu_uuid=plan.gpu_uuid,
                )

        if rt == "geru":
            geru_path = models_dir / model_meta["geru_filename"]
            bench_bin = str(_resolve_geru_exe("geru-benchmark", args.geru_bin_dir))
            c = BenchCellResult(
                table="compute",
                model_key=model_key,
                model_display=model_meta["display_name"],
                runtime="geru",
                runtime_display=f"GERu ({device.upper()})",
                device=device,
                track="8-bit",
                exec_mode="native",
                pack_flags=args.geru_pack_flags,
                artifact_origin="local_convert_from_hf_safetensors",
                artifact_sha256=geru_sha256,
                notes="Excludes tokenizer (synthetic token IDs -> forward + pool + L2 norm); internal warm loop (--no-telemetry)",
            )
            for idx_seq, seq_len in enumerate((32, 512)):
                if idx_seq > 0 and device in ("cuda", "vulkan"):
                    if cooldown_gpu_thermal_and_idle(
                        baseline_pids=baseline_gpu_pids or set(),
                        nvml=nvml,
                        idle_temp_c=idle_temp_c,
                        gpu_uuid=plan.gpu_uuid,
                    ):
                        c.cooldown_timed_out = True
                geru_raw_dir = run_logs_dir / f"compute_geru_{model_key}_{device}_{seq_len}t"
                geru_raw_dir.mkdir(parents=True, exist_ok=True)
                g_env = base_env.copy()
                g_env["GERU_LOGS_DIR"] = str(geru_raw_dir)

                cmd = [
                    bench_bin,
                    "--mode",
                    "compare",
                    "--runtimes",
                    "geru",
                    "--model",
                    str(geru_path),
                    "--device",
                    device,
                    "--tokens",
                    str(seq_len),
                    "--threads",
                    str(plan.threads),
                    "--warmup",
                    str(args.warmup),
                    "--reps",
                    str(eff_reps),
                    "--warmup-settle-ms",
                    "0",
                    "--min-window-ms",
                    "0",
                    "--cooldown",
                    "0",
                    "--fixed-reps",
                    "--no-telemetry",
                ]
                if device == "cuda":
                    cmd.append("--strict-cuda")
                elif device == "vulkan":
                    cmd.extend(["--gpu-device", str(args.gpu_device)])

                res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=g_env, capture_output=True, text=True, timeout=300)
                (run_logs_dir / f"compute_geru_{model_key}_{device}_{seq_len}t.log").write_text(
                    (res.stdout or "") + "\n" + (res.stderr or ""), encoding="utf-8"
                )
                for extra_pat in ("*.md", "*.html", "*.csv"):
                    for extra_f in geru_raw_dir.rglob(extra_pat):
                        extra_f.unlink(missing_ok=True)
                if res.returncode != 0:
                    c.status = "OOM" if _OOM_PATTERN.search((res.stdout or "") + (res.stderr or "")) else "ERROR"
                    break
                rep = _parse_geru_bench_json_report(res.stdout or "")
                matched_row = False
                if rep:
                    for row in rep.get("matrix_results", []):
                        tok = int(row.get("tokens", 0))
                        if tok != seq_len:
                            continue
                        matched_row = True
                        reps_row = int(row.get("repetitions", eff_reps))
                        mean_ms = float(row.get("latency_mean_ms", 0.0))
                        std_ms = float(row.get("latency_std_ms", 0.0)) if reps_row >= 2 else None
                        p50_ms = float(row.get("latency_p50_ms", mean_ms))
                        min_ms = float(row.get("latency_min_ms", mean_ms))
                        max_ms = float(row.get("latency_max_ms", mean_ms))
                        cv_pct = float(row.get("cv_pct", 0.0)) if reps_row >= 2 else None
                        if seq_len == 32:
                            c.lat_32t_mean_ms, c.lat_32t_std_ms, c.lat_32t_p50_ms, c.lat_32t_min_ms, c.lat_32t_max_ms, c.lat_32t_cv_pct, c.lat_32t_n_measured = (
                                mean_ms, std_ms, p50_ms, min_ms, max_ms, cv_pct, reps_row
                            )
                        else:
                            c.lat_512t_mean_ms, c.lat_512t_std_ms, c.lat_512t_p50_ms, c.lat_512t_min_ms, c.lat_512t_max_ms, c.lat_512t_cv_pct, c.lat_512t_n_measured = (
                                mean_ms, std_ms, p50_ms, min_ms, max_ms, cv_pct, reps_row
                            )
                if not matched_row:
                    c.status = "ERROR"
                    c.notes = f"Missing geru-benchmark compute-only JSON results for {seq_len}t"
                    break
            out.append(c)

        elif rt == "llamacpp":
            q8_path = models_dir / model_meta["q8_0_gguf_filename"]
            lcpp_dir = _resolve_llamacpp_dir_for_device(device)
            lcpp_env = _prepend_lib_path(base_env, lcpp_dir)
            bench_bin = str(lcpp_dir / exe_name("llama-bench"))
            ngl = "99" if device in ("cuda", "vulkan") else "0"

            c = BenchCellResult(
                table="compute",
                model_key=model_key,
                model_display=model_meta["display_name"],
                runtime="llamacpp",
                runtime_display=f"llama.cpp llama-bench ({device.upper()} Q8_0)",
                device=device,
                track="8-bit",
                exec_mode="native",
                artifact_origin="local_convert_from_hf_safetensors",
                artifact_sha256=gguf_sha256,
                notes="Pure tensor compute (llama-bench -embd 1); excludes tokenizer",
            )
            for idx_seq, seq_len in enumerate((32, 512)):
                if idx_seq > 0 and device in ("cuda", "vulkan"):
                    if cooldown_gpu_thermal_and_idle(
                        baseline_pids=baseline_gpu_pids or set(),
                        nvml=nvml,
                        idle_temp_c=idle_temp_c,
                        gpu_uuid=plan.gpu_uuid,
                    ):
                        c.cooldown_timed_out = True
                base_cmd = [
                    bench_bin,
                    "-m",
                    str(q8_path),
                    "-ngl",
                    ngl,
                    "-fa",
                    "on",
                    "-t",
                    str(plan.threads),
                    "-embd",
                    "1",
                    "-n",
                    "0",
                    "-p",
                    str(seq_len),
                    "-o",
                    "json",
                ]
                if device == "vulkan":
                    base_cmd.extend(["-dev", f"Vulkan{args.gpu_device}"])
                if args.warmup == 0:
                    run_cmd = [*base_cmd, "--no-warmup", "-r", str(eff_reps)]
                    n_slice = 0
                    n_measured = eff_reps
                else:
                    n_extra_warmup = max(0, args.warmup - 1)
                    n_measured = eff_reps
                    run_cmd = [*base_cmd, "-r", str(n_extra_warmup + n_measured)]
                    n_slice = n_extra_warmup

                res = subprocess.run(run_cmd, cwd=str(REPO_ROOT), env=lcpp_env, capture_output=True, text=True, timeout=300)
                (run_logs_dir / f"compute_llamacpp_{model_key}_{device}_{seq_len}t.log").write_text(
                    (res.stdout or "") + "\n" + (res.stderr or ""), encoding="utf-8"
                )
                if res.returncode != 0:
                    c.status = "OOM" if _OOM_PATTERN.search((res.stdout or "") + (res.stderr or "")) else "ERROR"
                    break
                rows = json.loads(res.stdout)
                if not rows:
                    c.status = "ERROR"
                    break
                st, err_msg = _summarize_llamabench_compute_samples(
                    rows[0],
                    n_slice=n_slice,
                    n_measured=n_measured,
                    seq_len=seq_len,
                )
                if err_msg is not None or st is None:
                    c.status = "ERROR"
                    c.notes = err_msg or f"Invalid llama-bench JSON output for {seq_len}t"
                    break

                if seq_len == 32:
                    c.lat_32t_mean_ms, c.lat_32t_std_ms, c.lat_32t_p50_ms, c.lat_32t_min_ms, c.lat_32t_max_ms, c.lat_32t_cv_pct, c.lat_32t_n_measured = (
                        st["mean_ms"], st["std_ms"], st["p50_ms"], st["min_ms"], st["max_ms"], st["cv_pct"], st["n"]
                    )
                else:
                    c.lat_512t_mean_ms, c.lat_512t_std_ms, c.lat_512t_p50_ms, c.lat_512t_min_ms, c.lat_512t_max_ms, c.lat_512t_cv_pct, c.lat_512t_n_measured = (
                        st["mean_ms"], st["std_ms"], st["p50_ms"], st["min_ms"], st["max_ms"], st["cv_pct"], st["n"]
                    )
            out.append(c)

    return out


# Offline Self-Test (--validate-self-test)


def _parse_bounded_caps(raw: str | None) -> dict[str, int]:
    caps = dict(DEFAULT_BOUNDED_CAPS)
    if not raw:
        return caps
    if raw.strip().lower() == "none":
        return {}
    for item in raw.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        k, v = item.split("=", 1)
        try:
            val = int(v.strip())
            if val > 0:
                caps[k.strip()] = val
        except ValueError:
            continue
    return caps


def _build_cross_parity_cmd(
    *,
    plan: PreflightPlan,
    args: argparse.Namespace,
    device_mode: str,
    eligible_models: list[str],
    bounded_caps: dict[str, int],
    out_json: Path,
    tei_bin: Path | None,
    vllm_py: Path | None,
    geru_bin_dir: Path,
    lcpp_cpu_dir: Path,
    lcpp_gpu_dir: Path,
) -> list[str]:
    """Build `run_cross_runtime_parity.py` invocation including Docker TEI/vLLM forwarding."""
    if device_mode == "cpu":
        rt_map = {"geru": "geru_cpu", "llamacpp": "llamacpp_cpu"}
    else:
        rt_map = {"geru": "geru_cuda", "llamacpp": "llamacpp_cuda"}
        if tei_bin is not None or plan.exec_mode == "docker":
            rt_map["tei"] = "tei_gpu"
        if vllm_py is not None or plan.exec_mode == "docker":
            rt_map["vllm"] = "vllm_gpu"
    parity_rts = [rt_map[r] for r in plan.runtimes if r in rt_map]
    if not parity_rts:
        return []

    cmd = [
        sys.executable,
        str(_CROSS_PARITY_PY),
        "--models",
        ",".join(eligible_models),
        "--device",
        "cpu" if device_mode == "cpu" else "cuda",
        "--runtimes",
        ",".join(parity_rts),
        "--dtype",
        plan.gpu_dtype,
        "--exec-mode",
        plan.exec_mode,
        "--vllm-gpu-memory-utilization",
        str(args.vllm_gpu_memory_utilization),
        "--threads",
        str(plan.threads),
        "--geru-bin-dir",
        str(geru_bin_dir),
        "--llamacpp-dir",
        str(lcpp_gpu_dir),
        "--llamacpp-cpu-dir",
        str(lcpp_cpu_dir),
        "--no-markdown",
        "--json-out",
        str(out_json),
    ]
    if device_mode == "cuda":
        cmd.extend(["--tei-image", plan.tei_gpu_image, "--vllm-image", plan.vllm_image])
    if device_mode == "cpu" and bounded_caps:
        cmd.extend(["--bounded-caps", ",".join(f"{k}={v}" for k, v in bounded_caps.items())])
    if tei_bin is not None:
        cmd.extend(["--tei-bin", str(tei_bin)])
    if vllm_py is not None:
        cmd.extend(["--vllm-python", str(vllm_py)])
    return cmd


def _run_cross_parity_step(
    *,
    plan: PreflightPlan,
    args: argparse.Namespace,
    device_mode: str,
    bounded_caps: dict[str, int],
    run_logs_dir: Path,
    base_env: dict[str, str],
) -> list[dict[str, Any]]:
    if device_mode == "vulkan":
        print("[PARITY] Skipping cross-runtime parity: run_cross_runtime_parity.py supports cpu/cuda only.", flush=True)
        return []
    oracle_dir = resolve_oracle_dir()
    eligible_models = [
        m for m in plan.selected_models if (oracle_dir / m / "manifest.json").is_file()
    ]
    if not eligible_models:
        print("[PARITY] Skipping cross-runtime parity: no local BF16 oracle manifests found.", flush=True)
        return []

    tei_bin = resolve_tei_bin(None)
    vllm_py = resolve_vllm_python(None)
    out_json = run_logs_dir / "cross_parity.json"
    log_path = run_logs_dir / "cross_runtime_parity.log"
    geru_bin_dir = args.geru_bin_dir if args.geru_bin_dir is not None else (REPO_ROOT / "target" / "release")
    lcpp_cpu_dir = resolve_llamacpp_dir() or (REPO_ROOT / "benchmarks" / "runtimes" / "llama-cpp")
    lcpp_gpu_dir = resolve_llamacpp_cuda_dir() or lcpp_cpu_dir

    cmd = _build_cross_parity_cmd(
        plan=plan,
        args=args,
        device_mode=device_mode,
        eligible_models=eligible_models,
        bounded_caps=bounded_caps,
        out_json=out_json,
        tei_bin=tei_bin,
        vllm_py=vllm_py,
        geru_bin_dir=geru_bin_dir,
        lcpp_cpu_dir=lcpp_cpu_dir,
        lcpp_gpu_dir=lcpp_gpu_dir,
    )
    if not cmd:
        return []
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=base_env, capture_output=True, text=True, timeout=3600)
    log_path.write_text((res.stdout or "") + "\n" + (res.stderr or ""), encoding="utf-8")
    if res.returncode != 0 or not out_json.is_file():
        print(f"[PARITY WARN] run_cross_runtime_parity exited {res.returncode}; see {display_repo_relative(log_path)}", flush=True)
        return []
    data = json.loads(out_json.read_text(encoding="utf-8"))
    out_json.unlink(missing_ok=True)
    return list(data.get("results") or [])


def _run_mteb_parity_step(
    *,
    plan: PreflightPlan,
    args: argparse.Namespace,
    device_mode: str,
    run_logs_dir: Path,
    base_env: dict[str, str],
) -> dict[str, Any] | None:
    if not plan.selected_models:
        return None
    mteb_backends = ["pytorch_bf16"]
    if device_mode == "cpu":
        if "geru" in plan.runtimes:
            mteb_backends.append("geru")
    else:
        for rt in plan.runtimes:
            if rt == "tei" and device_mode == "cuda" and (sys.platform.startswith("linux") or resolve_tei_bin(None) is not None):
                mteb_backends.append("tei_fp16")
            elif rt == "vllm" and device_mode == "cuda" and (sys.platform.startswith("linux") or resolve_vllm_python(None) is not None):
                mteb_backends.append("vllm_fp16" if plan.gpu_dtype == "float16" else "vllm_bf16")
            elif rt == "llamacpp":
                mteb_backends.append("llamacpp_q8_0")
            elif rt == "geru":
                mteb_backends.append("geru")

    work_dir = run_logs_dir / "mteb_work"
    out_json = run_logs_dir / "mteb_parity.json"
    log_path = run_logs_dir / "mteb_parity.log"
    geru_parity_bin = _resolve_geru_exe("geru-parity", args.geru_bin_dir)

    cmd = [
        sys.executable,
        str(_MTEB_PARITY_PY),
        "--models",
        ",".join(plan.selected_models),
        "--backends",
        ",".join(mteb_backends),
        "--geru-device",
        device_mode,
        "--geru-threads",
        str(plan.threads),
        "--geru-bin",
        str(geru_parity_bin),
        "--exec-mode",
        plan.exec_mode,
        "--vllm-gpu-memory-utilization",
        str(args.vllm_gpu_memory_utilization),
        "--output-dir",
        str(work_dir),
        "--json-out",
        str(out_json),
        "--no-markdown",
    ]
    if device_mode == "cuda":
        cmd.extend(["--tei-image", plan.tei_gpu_image, "--vllm-image", plan.vllm_image])
    try:
        lcpp_dir = _resolve_llamacpp_dir_for_device(device_mode)
        cmd.extend(["--llamacpp-dir", str(lcpp_dir)])
    except FileNotFoundError:
        pass
    tei_bin = resolve_tei_bin(None)
    if tei_bin is not None:
        cmd.extend(["--tei-bin", str(tei_bin)])
    vllm_py = resolve_vllm_python(None)
    if vllm_py is not None:
        cmd.extend(["--vllm-python", str(vllm_py)])
    if args.quick:
        cmd.append("--smoke")
    if device_mode == "cuda":
        cmd.append("--geru-strict-cuda")
    if device_mode in ("cuda", "vulkan"):
        cmd.extend(["--geru-gpu-device", str(args.gpu_device)])

    res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=base_env, capture_output=True, text=True, timeout=7200)
    log_path.write_text((res.stdout or "") + "\n" + (res.stderr or ""), encoding="utf-8")
    if res.returncode != 0 or not out_json.is_file():
        print(f"[MTEB WARN] run_mteb_parity exited {res.returncode}; see {display_repo_relative(log_path)}", flush=True)
        return None
    data = json.loads(out_json.read_text(encoding="utf-8"))
    out_json.unlink(missing_ok=True)
    return data


def run_validate_self_test() -> int:
    """100% offline self-test verifying preflight, O(1) prompts, privacy scrubber, and CPU/GPU report schemas."""
    with tempfile.TemporaryDirectory(prefix="geru_run_bench_selftest_") as tmp:
        tmp_path = Path(tmp)
        mock_doctor = {
            "build": {"version": "0.1.0", "git_sha": "deadbeef1234", "target": "x86_64", "profile": "release"},
            "os": {"os_name": "Linux", "os_version": "6.8", "arch": "x86_64"},
            "cpu": {
                "brand": "AMD EPYC Test (16 Logical Threads)",
                "physical_cores": 8,
                "logical_threads": 16,
                "avx2": True,
                "avx512f": True,
                "avx512vnni": True,
            },
            "memory": {"total_phys_gib": 32.0, "avail_phys_gib": 24.0},
            "gpu": {
                "cuda_driver_api_version": 12080,
                "nvml_driver_version": "570.124",
                "cuda_gpus": [
                    {
                        "ordinal": 0,
                        "name": "NVIDIA RTX 4090",
                        "sm_version": "sm_89",
                        "sm_supported": True,
                        "total_vram_mib": 24564.0,
                        "driver_model": "Linux Native",
                    }
                ],
                "vulkan_gpus": [],
            },
        }
        ns = parse_args(["--preflight-only", "--threads", "8"])
        plan = build_preflight_plan(ns, doctor_report=mock_doctor, docker_available=True, free_disk_gib=200.0)
        preflight_txt = format_preflight_summary(plan, ns)
        assert "Preflight Compatibility & Execution Plan" in preflight_txt
        assert plan.devices == ["cuda", "cpu"], plan.devices
        assert "Detected Devices : cuda, cpu (pass --device cpu|cuda|vulkan, or run pixi run bench-cpu / pixi run bench-gpu)" in preflight_txt
        assert "89-1.10.1" in plan.tei_gpu_image
        assert "dtype=float16" in preflight_txt
        assert plan.gpu_dtype == "bfloat16"
        assert "\u2014" not in preflight_txt

        # Preflight device detection and strict validation
        mock_vk_doctor = json.loads(json.dumps(mock_doctor))
        mock_vk_doctor["gpu"]["cuda_gpus"] = []
        mock_vk_doctor["gpu"]["vulkan_gpus"] = [{"name": "AMD Radeon RX", "ready": True, "dedicated_vram_mib": 8192.0, "api_version": "1.3"}]
        vk_plan = build_preflight_plan(ns, doctor_report=mock_vk_doctor, docker_available=False, free_disk_gib=200.0)
        assert vk_plan.devices == ["vulkan", "cpu"], vk_plan.devices
        mock_cpu_doctor = json.loads(json.dumps(mock_doctor))
        mock_cpu_doctor["gpu"]["cuda_gpus"] = []
        mock_cpu_doctor["gpu"]["vulkan_gpus"] = []
        cpu_auto_plan = build_preflight_plan(ns, doctor_report=mock_cpu_doctor, docker_available=False, free_disk_gib=200.0)
        assert cpu_auto_plan.devices == ["cpu"], cpu_auto_plan.devices

        for bad_argv, expected_substr in (
            (["--threads", "8"], "Target device is required"),
            (["--device", "auto", "--preflight-only"], "--device auto is not supported"),
            (["--device", "cpu,cuda", "--preflight-only"], "bench-cpu"),
            (["--device", "cuda,vulkan", "--preflight-only"], "Multiple devices"),
            (["--device", "cuda", "--gpu-device", "1", "--preflight-only"], "valid indices: 0..0"),
            (["--device", "vulkan", "--preflight-only"], "no ready Vulkan GPU"),
            (["--device", "cpu", "--runtimes", "vllm", "--preflight-only"], "vLLM requires --device cuda"),
            (["--device", "cpu", "--exec-mode", "docker", "--preflight-only"], "Docker is unavailable"),
        ):
            failed_msg = ""
            try:
                build_preflight_plan(parse_args(bad_argv), doctor_report=mock_doctor, docker_available=False, free_disk_gib=200.0)
            except ValueError as exc:
                failed_msg = str(exc)
            assert expected_substr in failed_msg, f"Expected {expected_substr!r} for {bad_argv}, got {failed_msg!r}"

        no_cuda_msg = ""
        try:
            build_preflight_plan(parse_args(["--device", "cuda"]), doctor_report=mock_cpu_doctor, docker_available=False, free_disk_gib=200.0)
        except ValueError as exc:
            no_cuda_msg = str(exc)
        assert "no supported NVIDIA CUDA GPU was detected" in no_cuda_msg, no_cuda_msg

        from unittest import mock as _mock_pre
        _this_mod = sys.modules[__name__]
        with _mock_pre.patch.object(_this_mod, "check_build_toolchain", return_value=(True, "ok")), \
             _mock_pre.patch.object(_this_mod, "ensure_release_binaries"), \
             _mock_pre.patch.object(_this_mod, "run_geru_doctor_json", return_value=mock_cpu_doctor), \
             _mock_pre.patch.object(_this_mod, "_check_docker_available", return_value=False):
            assert main(["--preflight-only"]) == 0
            assert main([]) == 2
            assert main(["--device", "auto"]) == 2
            assert main(["--device", "cuda"]) == 2
            assert main(["--device", "cpu,cuda", "--preflight-only"]) == 2

        # Turing SM < 80 TEI image and float16 selection
        turing_img, _, turing_dtype = select_tei_image_and_dtype("sm_75", load_versions_manifest())
        assert "turing-1.10.1" in turing_img and turing_dtype == "float16"

        # Prompt calibration uniqueness and exact token count
        hf_harrier = resolve_hf_model_dir("harrier-oss-v1-0.6b")
        hf_arg = hf_harrier if (hf_harrier / "tokenizer.json").is_file() else None
        p32, len32 = _build_exact_token_prompts(hf_arg, 32, 30)
        assert len(p32) == 30 and len(set(p32)) == 30
        if len32 is not None:
            assert len32 == 32

        # Cold-regime labels, n<2 SD=N/A, and thread helper
        assert compute_default_threads(4) >= 1
        s1 = summarize_latencies([12.3])
        assert s1["std_ms"] is None and s1["cv_pct"] is None
        assert _fmt_lat_mean_sd(12.3, None) == "12.3 \u00b1 N/A"
        assert _fmt_lat_mean_sd(4.123, 0.054) == "4.12 \u00b1 0.05"
        reg0, mc0 = evict_model_files_and_label_regime([], False)
        assert reg0 == "process_cold_warm_cache" and mc0 is None
        allowed_regimes = {"disk_cold_verified", "system_cold_global_purge", "process_cold_warm_cache"}
        reg1, _ = evict_model_files_and_label_regime([tmp_path / "missing.bin"], True)
        assert reg1 in allowed_regimes

        # Privacy scrubber (paths, PII, --geru-bin-dir, non-public SHA)
        fake_win_home = "C:" + "\\Us" + "ers\\AliceUser"
        fake_unix_home = "/ho" + "me/alice"
        bl = {
            "home_paths": [fake_win_home, fake_unix_home],
            "repo_paths": [r"C:\work\geru"],
            "tokens": ["AliceUser", "MYWORKSTATION"],
        }
        raw_cmd = [
            "run_bench.py",
            "--device",
            "cpu",
            "--geru-bin-dir",
            fake_win_home + "\\bin",
            "--comment",
            f"Run on MYWORKSTATION by AliceUser at 192.168.1.50 {fake_unix_home}/secret",
        ]
        scrubbed_cmd = scrub_reproduce_cmd(raw_cmd, blocklist=bl)
        assert "AliceUser" not in scrubbed_cmd and "MYWORKSTATION" not in scrubbed_cmd
        assert "--geru-bin-dir <redacted-path>" in scrubbed_cmd
        assert "192.168.1.50" not in scrubbed_cmd
        assert "<redacted-path>" in scrub_text("D:/OtherWorkspace/foo/bar.geru", blocklist=bl)

        # llama-server slot timestamp delta and fallback parsers
        sample_slot_log = "\n".join(
            [
                "0.01.163.623 I slot launch_slot_: id  0 | task 0 | processing task, is_child = 0",
                "0.01.223.283 I slot      release: id  0 | task 0 | stop processing: n_tokens = 32, truncated = 0",
                "0.01.379.109 I slot launch_slot_: id  0 | task 28 | processing task, is_child = 0",
                "0.01.386.415 I slot      release: id  0 | task 28 | stop processing: n_tokens = 32, truncated = 0",
                "0.01.388.018 I slot launch_slot_: id  0 | task 30 | processing task, is_child = 0",
                "0.01.395.120 I slot      release: id  0 | task 30 | stop processing: n_tokens = 32, truncated = 0",
            ]
        )
        parsed_slots = _parse_llamacpp_slot_timings(sample_slot_log, warmup_calls=1, n_measured=1)
        assert parsed_slots == [7.306], parsed_slots
        sample_tot_log = "\n".join(
            [
                "slot print_timing: prompt eval time = 12.00 ms / 32 tokens",
                "slot print_timing: total time = 12.50 ms / 32 tokens",
                "slot print_timing: prompt eval time = 7.00 ms / 32 tokens",
                "slot print_timing: total time = 7.25 ms / 32 tokens",
            ]
        )
        parsed_tot = _parse_llamacpp_slot_timings(sample_tot_log, warmup_calls=1, n_measured=1)
        assert parsed_tot == [7.25], parsed_tot
        assert _parse_llamacpp_slot_timings(sample_tot_log, warmup_calls=2, n_measured=1) == []

        scrubbed_json = scrub_payload(
            {
                "environment": {
                    "gpu_uuid": "GPU-12345678-1234-1234-1234-1234567890ab",
                    "cuda_gpus": [{"name": "RTX 4090", "uuid": "GPU-abc"}],
                    "note": f"host MYWORKSTATION path {fake_win_home}\\x.geru",
                }
            },
            blocklist=bl,
        )
        assert "gpu_uuid" not in scrubbed_json["environment"]
        assert "uuid" not in scrubbed_json["environment"]["cuda_gpus"][0]
        assert "AliceUser" not in scrubbed_json["environment"]["note"]
        assert "MYWORKSTATION" not in scrubbed_json["environment"]["note"]

        # CPU standalone report, memory sweep, parity, and MTEB rendering
        cpu_plan = PreflightPlan(
            os_label="Ubuntu 24.04, Linux 6.8 (x86_64)",
            cpu_brand="AMD EPYC Test",
            isa_label="AVX-512+VNNI",
            physical_cores=8,
            logical_threads=16,
            threads=8,
            host_total_ram_mib=65536.0,
            host_avail_ram_mib=48000.0,
            free_disk_gib=200.0,
            docker_available=False,
            cuda_gpus=[],
            vulkan_gpus=[],
            nvml_pci_idx=0,
            gpu_uuid=None,
            devices=["cpu"],
            runtimes=["llamacpp", "geru"],
            exec_mode="native",
            tei_gpu_image=plan.tei_gpu_image,
            tei_cpu_image=plan.tei_cpu_image,
            vllm_image=plan.vllm_image,
            gpu_dtype="bfloat16",
            selected_models=["harrier"],
            skipped_models=[("qwen3_8b", "SKIP: host RAM 8192 MiB < required 12288 MiB")],
            versions=load_versions_manifest(),
            doctor_report=mock_doctor,
            storage_class="NVMe SSD",
            geru_version="0.1.0",
            rustc_version="1.85.0",
            python_stack={"python": "3.11.9", "torch": "2.6.0", "transformers": "4.51.0", "mteb": "2.1.0"},
        )
        cpu_cells = [
            BenchCellResult(
                table="e2e", model_key="harrier", model_display="Harrier-OSS-v1-0.6B",
                runtime="llamacpp", runtime_display="llama.cpp (CPU Q8_0)", device="cpu", track="8-bit", exec_mode="native",
                lat_32t_mean_ms=42.5, lat_32t_std_ms=1.2, lat_512t_mean_ms=310.4, lat_512t_std_ms=5.1,
                cold_ttfe_ms=610.0, cold_ttfe_std_ms=None, peak_ram_mib=920.5, peak_ram_32t_mib=910.2, peak_ram_512t_mib=920.5,
                ram_metric="pss", status="OK",
            ),
            BenchCellResult(
                table="e2e", model_key="harrier", model_display="Harrier-OSS-v1-0.6B",
                runtime="geru", runtime_display="GERu (CPU)", device="cpu", track="8-bit", exec_mode="native",
                lat_32t_mean_ms=21.2, lat_32t_std_ms=0.4, lat_512t_mean_ms=155.2, lat_512t_std_ms=2.0,
                cold_ttfe_ms=205.0, cold_ttfe_std_ms=3.5, peak_ram_mib=610.4, peak_ram_32t_mib=605.0, peak_ram_512t_mib=610.4,
                ram_metric="pss", status="OK",
            ),
            BenchCellResult(
                table="e2e", model_key="harrier", model_display="Harrier-OSS-v1-0.6B",
                runtime="geru", runtime_display="GERu (CPU, <= 384 MiB)", device="cpu", track="8-bit", exec_mode="native",
                max_ram_mb=384, lat_32t_mean_ms=25.0, lat_32t_std_ms=0.5, lat_512t_mean_ms=180.0, lat_512t_std_ms=2.5,
                cold_ttfe_ms=225.0, cold_ttfe_std_ms=4.0, peak_ram_mib=392.1, peak_ram_32t_mib=388.0, peak_ram_512t_mib=392.1,
                ram_metric="pss", status="OK",
            ),
            BenchCellResult(
                table="compute", model_key="harrier", model_display="Harrier-OSS-v1-0.6B",
                runtime="llamacpp", runtime_display="llama.cpp llama-bench (CPU Q8_0)", device="cpu", track="8-bit", exec_mode="native",
                lat_32t_mean_ms=40.0, lat_32t_std_ms=0.8, lat_512t_mean_ms=300.0, lat_512t_std_ms=4.0, status="OK",
            ),
            BenchCellResult(
                table="compute", model_key="harrier", model_display="Harrier-OSS-v1-0.6B",
                runtime="geru", runtime_display="GERu (CPU)", device="cpu", track="8-bit", exec_mode="native",
                lat_32t_mean_ms=19.8, lat_32t_std_ms=0.3, lat_512t_mean_ms=150.0, lat_512t_std_ms=1.8, status="OK",
            ),
        ]
        cpu_sweep = [
            MemorySweepRow(model_key="harrier", model_display="Harrier-OSS-v1-0.6B", model_size_mib=568.4, ram_cap="auto", peak_ram_mib=610.4, ram_metric="pss", lat_512t_mean_ms=155.2, lat_512t_std_ms=2.0, lat_512t_n_measured=5),
            MemorySweepRow(model_key="harrier", model_display="Harrier-OSS-v1-0.6B", model_size_mib=568.4, ram_cap="384", peak_ram_mib=392.1, ram_metric="pss", lat_512t_mean_ms=180.0, lat_512t_std_ms=2.5, lat_512t_n_measured=5),
        ]
        fake_parity = [
            {
                "model_key": "harrier", "runtime_id": "geru_cpu", "status": "ok", "n_prompts": 451, "n_long": 9,
                "cosine_mean": 0.999712, "cosine_sd": 0.000105, "cosine_p01": 0.999100, "cosine_min": 0.998500,
                "long_cosine_mean": 0.999600, "long_cosine_sd": 0.000110, "self_retrieval_at_1_pct": 100.0,
                "tokenizer_match_pct": 100.0, "max_bounded_drift": 0.0, "oracle_device": "cpu",
            },
            {
                "model_key": "harrier", "runtime_id": "llamacpp_cpu", "status": "ok", "n_prompts": 451, "n_long": 9,
                "cosine_mean": 0.999500, "cosine_sd": 0.000180, "cosine_p01": 0.998900, "cosine_min": 0.998100,
                "long_cosine_mean": 0.999400, "long_cosine_sd": 0.000150, "self_retrieval_at_1_pct": 100.0,
                "tokenizer_match_pct": 100.0, "max_bounded_drift": None, "oracle_device": "cpu",
            },
        ]
        fake_mteb = {
            "mteb_version": "2.1.0",
            "tasks": ["SciFact", "STSBenchmark"],
            "backends": ["pytorch_bf16", "geru"],
            "oracle_backend": "pytorch_bf16",
            "models": {
                "harrier": {
                    "total_n_unique": 5500,
                    "backend_status": {"pytorch_bf16": "OK", "geru": "OK"},
                    "suite_mean": {"pytorch_bf16": 70.00, "geru": 70.02},
                    "suite_mean_delta": {"geru": 0.02},
                    "tasks": {
                        "SciFact": {
                            "category": "Retrieval", "main_score_name": "ndcg_at_10", "task_n_unique": 5000,
                            "scores": {"pytorch_bf16": 75.00, "geru": 75.04},
                            "deltas_vs_oracle": {"geru": 0.04},
                            "bootstrap_ci_95": {"geru": {"ci95_lo": -0.05, "ci95_hi": 0.12}},
                        },
                        "STSBenchmark": {
                            "category": "STS", "main_score_name": "cosine_spearman", "task_n_unique": 500,
                            "scores": {"pytorch_bf16": 65.00, "geru": 65.00},
                            "deltas_vs_oracle": {"geru": 0.00},
                            "bootstrap_ci_95": {"geru": {"ci95_lo": -0.02, "ci95_hi": 0.02}},
                        },
                    },
                    "cosine_fidelity": {
                        "geru": {
                            "overall": {
                                "count": 5500, "cosine_mean": 0.999650, "cosine_sd": 0.000120,
                                "cosine_p01": 0.999000, "cosine_min": 0.998200,
                                "max_unit_norm_error": 1.2e-5, "nan_inf_count": 0,
                            }
                        }
                    },
                    "cross_index_retrieval": {
                        "geru": {
                            "SciFact": {
                                "self_retrieval_at_1_cand_to_oracle_pct": 100.0,
                                "self_retrieval_at_1_oracle_to_cand_pct": 100.0,
                                "asymmetric_q_cand_c_oracle_ndcg10": 75.01,
                            }
                        }
                    },
                }
            },
        }
        cpu_md, cpu_hl = render_summary_markdown(
            plan=cpu_plan, cells=cpu_cells, memory_sweep=cpu_sweep,
            reproduce_cmd="pixi run --manifest-path benchmarks/pixi.toml bench-cpu",
            comment="Self-test CPU comment", warmup=2, reps=5, cold_reps=5,
            cold_regime="disk_cold_verified", geru_pack_flags="",
            bounded_caps={"harrier": 384}, parity_rows=fake_parity, mteb_data=fake_mteb,
            utc_now_str="2026-12-06 00:00 UTC",
        )
        assert "# GERu CPU Benchmarks" in cpu_md
        assert "Self-test CPU comment" in cpu_md
        assert "## Environment & Run Details" in cpu_md
        assert cpu_md.index("## Environment & Run Details") < cpu_md.index("## Summary Tables")
        assert "### CPU Parity" in cpu_hl and "### CPU Latency" in cpu_hl
        assert "### CPU Memory-Cap Sweep" in cpu_md
        assert "### Per-Task MTEB-11" in cpu_md and "### Cross-Index Retrieval" in cpu_md
        assert "610.0 \u00b1 N/A" in cpu_md
        assert "SKIP" in cpu_md
        assert (
            "GERu INT8 summary checks across evaluated models: lowest model mean cosine vs. BF16 0.999712, "
            "min prompt cosine 0.998500"
        ) in cpu_md
        assert "worst-case checks" not in cpu_md
        assert "min cosine vs. BF16" not in cpu_md
        assert "INT8 per-row" in cpu_md and "INT8 unified_fast_row" not in cpu_md
        assert "0.6B: 384 MiB" in cpu_md and "harrier: 384 MiB" not in cpu_md
        assert "5,000" in cpu_md and "5,500" in cpu_md
        assert "GERu 0.1.0 (rustc " in cpu_md
        assert "Fresh process spawn to first returned embedding (32 tokens, Mean \u00b1 SD, n=5, evicted OS cache (verified)" in cpu_md

        # GPU Linux full report (TEI, vLLM, and OOM handling)
        gpu_linux_plan = PreflightPlan(
            os_label="Ubuntu 24.04, Linux 6.8 (x86_64)",
            cpu_brand="AMD EPYC Test", isa_label="AVX-512+VNNI",
            physical_cores=8, logical_threads=16, threads=8,
            host_total_ram_mib=65536.0, host_avail_ram_mib=48000.0, free_disk_gib=200.0,
            docker_available=True, cuda_gpus=mock_doctor["gpu"]["cuda_gpus"], vulkan_gpus=[],
            nvml_pci_idx=0, gpu_uuid="GPU-test", devices=["cuda"],
            runtimes=["llamacpp", "tei", "vllm", "geru"], exec_mode="docker",
            tei_gpu_image=plan.tei_gpu_image, tei_cpu_image=plan.tei_cpu_image,
            vllm_image=plan.vllm_image, gpu_dtype="bfloat16", tei_dtype="float16",
            selected_models=["harrier"], skipped_models=[], versions=load_versions_manifest(),
            doctor_report=mock_doctor, storage_class="NVMe SSD",
            geru_version="0.1.0", rustc_version="1.85.0",
            python_stack={"python": "3.11.9", "torch": "2.6.0", "transformers": "4.51.0", "mteb": "2.1.0"},
        )
        gpu_cells = [
            BenchCellResult(table="e2e", model_key="harrier", model_display="Harrier-OSS-v1-0.6B", runtime="llamacpp", runtime_display="llama.cpp (CUDA Q8_0)", device="cuda", track="8-bit", exec_mode="native", lat_32t_mean_ms=8.12, lat_32t_std_ms=0.11, lat_512t_mean_ms=14.2, lat_512t_std_ms=0.2, cold_ttfe_ms=1050.0, cold_ttfe_std_ms=12.0, peak_ram_mib=1085.3, peak_vram_mib=1100.0, ram_metric="pss", vram_attribution="nvml_pid_tree", status="OK"),
            BenchCellResult(table="e2e", model_key="harrier", model_display="Harrier-OSS-v1-0.6B", runtime="tei", runtime_display="TEI (CUDA FP16)", device="cuda", track="FP16", exec_mode="docker", status="OOM", notes="CUDA out of memory"),
            BenchCellResult(table="e2e", model_key="harrier", model_display="Harrier-OSS-v1-0.6B", runtime="vllm", runtime_display="vLLM (CUDA BF16)", device="cuda", track="BF16", exec_mode="docker", lat_32t_mean_ms=6.50, lat_32t_std_ms=0.09, lat_512t_mean_ms=11.4, lat_512t_std_ms=0.1, cold_ttfe_ms=9200.0, cold_ttfe_std_ms=80.0, peak_ram_mib=1400.0, peak_vram_mib=18000.0, ram_metric="cgroup_memstat_first_touch_caveat", vram_attribution="nvml_exclusive_gpu_delta", status="OK"),
            BenchCellResult(table="e2e", model_key="harrier", model_display="Harrier-OSS-v1-0.6B", runtime="geru", runtime_display="GERu (CUDA)", device="cuda", track="8-bit", exec_mode="native", lat_32t_mean_ms=3.10, lat_32t_std_ms=0.04, lat_512t_mean_ms=6.40, lat_512t_std_ms=0.08, cold_ttfe_ms=320.0, cold_ttfe_std_ms=5.0, peak_ram_mib=162.0, peak_vram_mib=780.0, ram_metric="pss", vram_attribution="nvml_pid_tree", status="OK"),
            BenchCellResult(table="compute", model_key="harrier", model_display="Harrier-OSS-v1-0.6B", runtime="llamacpp", runtime_display="llama.cpp llama-bench (CUDA Q8_0)", device="cuda", track="8-bit", exec_mode="native", lat_32t_mean_ms=7.10, lat_32t_std_ms=0.08, lat_512t_mean_ms=13.0, lat_512t_std_ms=0.1, status="OK"),
            BenchCellResult(table="compute", model_key="harrier", model_display="Harrier-OSS-v1-0.6B", runtime="geru", runtime_display="GERu (CUDA)", device="cuda", track="8-bit", exec_mode="native", lat_32t_mean_ms=2.95, lat_32t_std_ms=0.03, lat_512t_mean_ms=6.10, lat_512t_std_ms=0.06, status="OK"),
        ]
        gpu_md, _ = render_summary_markdown(
            plan=gpu_linux_plan, cells=gpu_cells,
            reproduce_cmd="pixi run --manifest-path benchmarks/pixi.toml bench-gpu",
            warmup=2, reps=5, cold_reps=3, cold_regime="disk_cold_verified",
            geru_pack_flags="", jit_cache_mode="warm_preflight", vllm_util=0.85,
            utc_now_str="2026-12-06 00:00 UTC",
        )
        assert "# GERu GPU Benchmarks" in gpu_md
        assert "TEI x-compute-time headers" in gpu_md
        assert gpu_md.count("Precision note:") == 1
        assert "GERu runs in its native 8-bit INT8 format" in gpu_md
        assert "TEI runs native FP16 because it has no 8-bit weight mode for these models" in gpu_md
        assert "TEI and vLLM are built for concurrent batched serving; this report measures single-request latency only." in gpu_md
        assert "llama.cpp: NVML per-PID" in gpu_md
        assert "llama-server; TEI via docker; vLLM via docker, including Python/PyTorch startup" in gpu_md
        assert "Cross-precision comparison:" not in gpu_md
        assert "OOM" in gpu_md
        assert "INT8 per-row" in gpu_md and "INT8 unified_fast_row" not in gpu_md
        assert (
            "> Full per-repetition latency timings (p50/min/max/CV%), "
            "available server-side timings (llama-server slot timings; TEI x-compute-time headers), "
            "and 100 Hz host RAM and VRAM telemetry samples are stored locally in results.json and logs/ when you run the command above."
        ) in gpu_md

        # Windows CUDA-only dynamic column/caption omission
        gpu_win_plan = PreflightPlan(
            os_label="Windows 11 Build 26100 (x86_64)",
            cpu_brand="AMD Ryzen Test", isa_label="AVX-512+VNNI",
            physical_cores=8, logical_threads=16, threads=8,
            host_total_ram_mib=32768.0, host_avail_ram_mib=24000.0, free_disk_gib=200.0,
            docker_available=False, cuda_gpus=mock_doctor["gpu"]["cuda_gpus"], vulkan_gpus=[],
            nvml_pci_idx=0, gpu_uuid="GPU-test", devices=["cuda"],
            runtimes=["llamacpp", "geru"], exec_mode="native",
            tei_gpu_image=plan.tei_gpu_image, tei_cpu_image=plan.tei_cpu_image,
            vllm_image=plan.vllm_image, gpu_dtype="float16", tei_dtype="float16",
            selected_models=["harrier"], skipped_models=[], versions=load_versions_manifest(),
            doctor_report=mock_doctor, storage_class="NVMe SSD",
            geru_version="0.1.0", rustc_version="1.85.0",
            python_stack={"python": "3.11.9", "torch": "2.6.0", "transformers": "4.51.0", "mteb": "2.1.0"},
        )
        win_cells = [c for c in gpu_cells if c.runtime in ("llamacpp", "geru")]
        win_md, _ = render_summary_markdown(
            plan=gpu_win_plan, cells=win_cells,
            reproduce_cmd="pixi run --manifest-path benchmarks/pixi.toml bench-gpu",
            warmup=2, reps=5, cold_reps=3, cold_regime="process_cold_warm_cache",
            geru_pack_flags="", jit_cache_mode="warm_preflight", vllm_util=0.85,
            utc_now_str="2026-12-06 00:00 UTC",
        )
        assert "TEI FP16" not in win_md
        assert "vLLM" not in win_md
        assert "x-compute-time" not in win_md
        assert "Precision note:" not in win_md
        assert "Cross-precision comparison" not in win_md
        assert "gpu-memory-utilization" not in win_md
        assert "Windows CUDA evaluates native llama.cpp and GERu only" in win_md
        assert list(tmp_path.glob("*.html")) == []

        # Generated Markdown prose cleanliness and label checks
        for label_md, txt_md in (("cpu_md", cpu_md), ("gpu_md", gpu_md), ("win_md", win_md)):
            _assert_report_clean(txt_md)
            for forbidden_frag in (
                "Section 1",
                "Section 2",
                "process_cold_warm_cache",
                "disk_cold_verified",
                "system_cold_global_purge",
                "warm_preflight",
                "disabled_isolated",
                "worker threads=",
                "B=1",
                "B=2000",
                "docker start +",
            ):
                assert forbidden_frag not in txt_md, f"{label_md} contains forbidden fragment: {forbidden_frag}"
        assert "fresh process, evicted OS cache (verified)" in cpu_md
        assert "8 worker threads" in cpu_md
        assert "2,000 bootstrap resamples" in cpu_md
        assert "warm GPU kernel cache" in gpu_md
        assert "includes docker start and container startup, excludes docker create" in gpu_md
        assert "fresh process, warm OS cache" in win_md

        # GERu-only report omission of baseline-specific text
        geru_only_plan = PreflightPlan(
            os_label=cpu_plan.os_label, cpu_brand=cpu_plan.cpu_brand, isa_label=cpu_plan.isa_label,
            physical_cores=8, logical_threads=16, threads=8,
            host_total_ram_mib=65536.0, host_avail_ram_mib=48000.0, free_disk_gib=200.0,
            docker_available=False, cuda_gpus=[], vulkan_gpus=[], nvml_pci_idx=0, gpu_uuid=None,
            devices=["cpu"], runtimes=["geru"], exec_mode="native",
            tei_gpu_image=plan.tei_gpu_image, tei_cpu_image=plan.tei_cpu_image, vllm_image=plan.vllm_image,
            gpu_dtype="bfloat16", selected_models=["harrier"], skipped_models=[],
            versions=load_versions_manifest(), doctor_report=mock_doctor, storage_class="NVMe SSD",
            geru_version="0.1.0", rustc_version="1.85.0",
            python_stack={"python": "3.11.9", "torch": "2.6.0", "transformers": "4.51.0", "mteb": "2.1.0"},
        )
        geru_only_cells = [c for c in cpu_cells if c.runtime == "geru"]
        geru_only_md, _ = render_summary_markdown(
            plan=geru_only_plan, cells=geru_only_cells, memory_sweep=cpu_sweep,
            reproduce_cmd="pixi run --manifest-path benchmarks/pixi.toml bench-cpu -- --runtimes geru",
            warmup=2, reps=5, cold_reps=5, cold_regime="process_cold_warm_cache",
            geru_pack_flags="", bounded_caps={"harrier": 384},
            utc_now_str="2026-12-06 00:00 UTC",
        )
        assert "llama.cpp" not in geru_only_md
        assert "llama-server" not in geru_only_md
        assert "llama-bench" not in geru_only_md
        assert "comparing GERu INT8" not in geru_only_md
        assert "for GERu INT8 (default and --max-ram-mb bounded:" in geru_only_md
        assert "geru-benchmark --mode compare runs compute-only" in geru_only_md
        assert "pass --with-parity for the 451-prompt suite and --with-mteb for MTEB-11" in geru_only_md
        assert "| GERu INT8 -> BF16 (Delta) |" in cpu_md and "Asymmetric (Q=GERu" not in cpu_md

        # Solo-llamacpp CPU Peak RAM caption and GPU subset precision notes
        lcpp_only_plan = PreflightPlan(
            os_label=cpu_plan.os_label, cpu_brand=cpu_plan.cpu_brand, isa_label=cpu_plan.isa_label,
            physical_cores=8, logical_threads=16, threads=8,
            host_total_ram_mib=65536.0, host_avail_ram_mib=48000.0, free_disk_gib=200.0,
            docker_available=False, cuda_gpus=[], vulkan_gpus=[], nvml_pci_idx=0, gpu_uuid=None,
            devices=["cpu"], runtimes=["llamacpp"], exec_mode="native",
            tei_gpu_image=plan.tei_gpu_image, tei_cpu_image=plan.tei_cpu_image, vllm_image=plan.vllm_image,
            gpu_dtype="bfloat16", selected_models=["harrier"], skipped_models=[],
            versions=load_versions_manifest(), doctor_report=mock_doctor, storage_class="NVMe SSD",
            geru_version="0.1.0", rustc_version="1.85.0",
            python_stack={"python": "3.11.9", "torch": "2.6.0", "transformers": "4.51.0", "mteb": "2.1.0"},
        )
        lcpp_only_md, _ = render_summary_markdown(
            plan=lcpp_only_plan, cells=[c for c in cpu_cells if c.runtime == "llamacpp"],
            reproduce_cmd="pixi run --manifest-path benchmarks/pixi.toml bench-cpu -- --runtimes llamacpp",
            warmup=2, reps=5, cold_reps=5, cold_regime="process_cold_warm_cache",
            geru_pack_flags="", utc_now_str="2026-12-06 00:00 UTC",
        )
        assert "comparing GERu INT8" not in lcpp_only_md
        assert "for llama.cpp" in lcpp_only_md and "Q8_0 (llama-server --no-cache-prompt --cache-ram 0)." in lcpp_only_md

        geru_16_plan = PreflightPlan(
            os_label=gpu_linux_plan.os_label, cpu_brand=gpu_linux_plan.cpu_brand, isa_label=gpu_linux_plan.isa_label,
            physical_cores=16, logical_threads=32, threads=16,
            host_total_ram_mib=65536.0, host_avail_ram_mib=48000.0, free_disk_gib=200.0,
            docker_available=True, cuda_gpus=mock_doctor["gpu"]["cuda_gpus"], vulkan_gpus=[],
            nvml_pci_idx=0, gpu_uuid="GPU-test", devices=["cuda"],
            runtimes=["geru", "tei", "vllm"], exec_mode="docker",
            tei_gpu_image=plan.tei_gpu_image, tei_cpu_image=plan.tei_cpu_image, vllm_image=plan.vllm_image,
            gpu_dtype="bfloat16", tei_dtype="float16", selected_models=["harrier"], skipped_models=[],
            versions=load_versions_manifest(), doctor_report=mock_doctor, storage_class="NVMe SSD",
            geru_version="0.1.0", rustc_version="1.85.0",
            python_stack={"python": "3.11.9", "torch": "2.6.0", "transformers": "4.51.0", "mteb": "2.1.0"},
        )
        geru_16_md, _ = render_summary_markdown(
            plan=geru_16_plan, cells=[c for c in gpu_cells if c.runtime in ("geru", "tei", "vllm")],
            reproduce_cmd="pixi run --manifest-path benchmarks/pixi.toml bench-gpu -- --runtimes geru,tei,vllm",
            warmup=2, reps=5, cold_reps=3, cold_regime="process_cold_warm_cache",
            geru_pack_flags="", jit_cache_mode="warm_preflight", vllm_util=0.85,
            utc_now_str="2026-12-06 00:00 UTC",
        )
        assert geru_16_md.count("Precision note:") == 1
        assert "GERu runs in its native 8-bit INT8 format" in geru_16_md
        assert "TEI runs native FP16" in geru_16_md
        assert "vLLM runs native BF16" in geru_16_md
        assert "llama.cpp runs 8-bit Q8_0 GGUF weights" not in geru_16_md
        assert "transfers less weight data than 16-bit TEI FP16 and vLLM BF16" in geru_16_md
        assert "Cross-precision comparison:" not in geru_16_md

        only_16_plan = PreflightPlan(
            os_label=gpu_linux_plan.os_label, cpu_brand=gpu_linux_plan.cpu_brand, isa_label=gpu_linux_plan.isa_label,
            physical_cores=16, logical_threads=32, threads=16,
            host_total_ram_mib=65536.0, host_avail_ram_mib=48000.0, free_disk_gib=200.0,
            docker_available=True, cuda_gpus=mock_doctor["gpu"]["cuda_gpus"], vulkan_gpus=[],
            nvml_pci_idx=0, gpu_uuid="GPU-test", devices=["cuda"],
            runtimes=["tei", "vllm"], exec_mode="docker",
            tei_gpu_image=plan.tei_gpu_image, tei_cpu_image=plan.tei_cpu_image, vllm_image=plan.vllm_image,
            gpu_dtype="bfloat16", tei_dtype="float16", selected_models=["harrier"], skipped_models=[],
            versions=load_versions_manifest(), doctor_report=mock_doctor, storage_class="NVMe SSD",
            geru_version="0.1.0", rustc_version="1.85.0",
            python_stack={"python": "3.11.9", "torch": "2.6.0", "transformers": "4.51.0", "mteb": "2.1.0"},
        )
        only_16_md, _ = render_summary_markdown(
            plan=only_16_plan, cells=[c for c in gpu_cells if c.runtime in ("tei", "vllm")],
            reproduce_cmd="pixi run --manifest-path benchmarks/pixi.toml bench-gpu -- --runtimes tei,vllm",
            warmup=2, reps=5, cold_reps=3, cold_regime="process_cold_warm_cache",
            geru_pack_flags="", jit_cache_mode="warm_preflight", vllm_util=0.85,
            utc_now_str="2026-12-06 00:00 UTC",
        )
        assert "Precision note:" not in only_16_md
        assert "Cross-precision comparison:" not in only_16_md
        assert "TEI and vLLM are built for concurrent batched serving; this report measures single-request latency only." in only_16_md
        assert "across 16-bit (TEI FP16, vLLM BF16) GPU runs" in only_16_md

        # --no-fast-per-row INT8 group-128 labels and GERu-only footer
        cpu_strict_md, _ = render_summary_markdown(
            plan=cpu_plan, cells=cpu_cells, memory_sweep=cpu_sweep,
            reproduce_cmd="pixi run --manifest-path benchmarks/pixi.toml bench-cpu -- --geru-pack-flags=--no-fast-per-row",
            warmup=2, reps=5, cold_reps=5, cold_regime="disk_cold_verified",
            geru_pack_flags="--no-fast-per-row", bounded_caps={"harrier": 384},
            parity_rows=fake_parity, mteb_data=fake_mteb, utc_now_str="2026-12-06 00:00 UTC",
        )
        assert "INT8 group-128" in cpu_strict_md and "INT8 group128_strict" not in cpu_strict_md and "INT8 per-row" not in cpu_strict_md

        gpu_strict_plan = PreflightPlan(
            os_label=gpu_win_plan.os_label, cpu_brand=gpu_win_plan.cpu_brand, isa_label=gpu_win_plan.isa_label,
            physical_cores=8, logical_threads=16, threads=8,
            host_total_ram_mib=32768.0, host_avail_ram_mib=24000.0, free_disk_gib=200.0,
            docker_available=False, cuda_gpus=mock_doctor["gpu"]["cuda_gpus"], vulkan_gpus=[],
            nvml_pci_idx=0, gpu_uuid="GPU-test", devices=["cuda"],
            runtimes=["geru"], exec_mode="native",
            tei_gpu_image=plan.tei_gpu_image, tei_cpu_image=plan.tei_cpu_image, vllm_image=plan.vllm_image,
            gpu_dtype="float16", tei_dtype="float16", selected_models=["harrier"], skipped_models=[],
            versions=load_versions_manifest(), doctor_report=mock_doctor, storage_class="NVMe SSD",
            geru_version="0.1.0", rustc_version="1.85.0",
            python_stack={"python": "3.11.9", "torch": "2.6.0", "transformers": "4.51.0", "mteb": "2.1.0"},
        )
        gpu_strict_cells = [c for c in gpu_cells if c.runtime == "geru"]
        gpu_strict_md, _ = render_summary_markdown(
            plan=gpu_strict_plan, cells=gpu_strict_cells,
            reproduce_cmd="pixi run --manifest-path benchmarks/pixi.toml bench-gpu -- --runtimes geru --geru-pack-flags=--no-fast-per-row",
            warmup=2, reps=5, cold_reps=3, cold_regime="process_cold_warm_cache",
            geru_pack_flags="--no-fast-per-row", jit_cache_mode="warm_preflight", vllm_util=0.85,
            utc_now_str="2026-12-06 00:00 UTC",
        )
        assert "INT8 group-128" in gpu_strict_md and "INT8 group128_strict" not in gpu_strict_md and "INT8 per-row" not in gpu_strict_md
        assert (
            "> Full per-repetition latency timings (p50/min/max/CV%) and "
            "100 Hz host RAM and VRAM telemetry samples are stored locally in results.json and logs/ when you run the command above."
        ) in gpu_strict_md

        # Generic OS/vendor names preserved when matching USER
        from unittest import mock as _mock
        with _mock.patch.dict(os.environ, {"USER": "ubuntu", "USERNAME": "nvidia", "COMPUTERNAME": "linux"}):
            sys_bl = _build_privacy_blocklist()
        fake_ubuntu_path = "/ho" + "me/ubuntu/secret.geru"
        safe_res = scrub_text(f"Ubuntu 24.04 NVIDIA RTX 4090 {fake_ubuntu_path}", blocklist=sys_bl)
        assert "Ubuntu 24.04 NVIDIA RTX 4090" in safe_res and fake_ubuntu_path not in safe_res, safe_res

        # Adaptive sweep n-range, reps phrasing, duration parser, and parity args
        adapt_sweep = [
            MemorySweepRow(model_key="harrier", model_display="Harrier-OSS-v1-0.6B", model_size_mib=568.4, ram_cap="auto", peak_ram_mib=610.4, ram_metric="pss", lat_512t_mean_ms=155.2, lat_512t_std_ms=2.0, lat_512t_n_measured=5),
            MemorySweepRow(model_key="harrier", model_display="Harrier-OSS-v1-0.6B", model_size_mib=568.4, ram_cap="384", peak_ram_mib=392.1, ram_metric="pss", lat_512t_mean_ms=180.0, lat_512t_std_ms=2.5, lat_512t_n_measured=12),
        ]
        adapt_cpu_md, _ = render_summary_markdown(
            plan=cpu_plan, cells=cpu_cells, memory_sweep=adapt_sweep,
            reproduce_cmd="pixi run --manifest-path benchmarks/pixi.toml bench-cpu",
            warmup=2, reps=5, cold_reps=5, cold_regime="disk_cold_verified",
            geru_pack_flags="", bounded_caps={"harrier": 384}, utc_now_str="2026-12-06 00:00 UTC",
            fixed_reps=False,
        )
        assert "at least 5 measured repetitions (adaptive >=250 ms up to 200 for end-to-end text)" in adapt_cpu_md
        assert "n=5-12 (adaptive >=250 ms)" in adapt_cpu_md
        assert "steady-state warmed in-process runs, warm OS page cache" in adapt_cpu_md
        assert "512 tokens, Mean \u00b1 SD, n=5-12 (adaptive >=250 ms)) and full-process peak memory (Linux PSS, NVMe SSD, steady-state warmed in-process runs, warm OS page cache)" in adapt_cpu_md

        for forbidden_word in ("robust", "delivers", "leverages", "ensures", "rigorous", "cutting-edge", "blazing", "dominates", "beats", "wins", "zero-trust"):
            try:
                _assert_report_clean(f"This {forbidden_word} runtime works.")
            except AssertionError:
                pass
            else:
                raise AssertionError(f"_assert_report_clean failed to reject {forbidden_word!r}")

        fixed_cpu_md, _ = render_summary_markdown(
            plan=cpu_plan, cells=cpu_cells, memory_sweep=cpu_sweep,
            reproduce_cmd="pixi run --manifest-path benchmarks/pixi.toml bench-cpu -- --fixed-reps",
            warmup=2, reps=5, cold_reps=5, cold_regime="process_cold_warm_cache",
            geru_pack_flags="", bounded_caps={"harrier": 384}, utc_now_str="2026-12-06 00:00 UTC",
            fixed_reps=True,
        )
        assert "5 fixed measured repetitions" in fixed_cpu_md

        assert abs((_parse_duration_header_ms("500000ns") or 0.0) - 0.5) < 1e-9
        assert abs((_parse_duration_header_ms("1250us") or 0.0) - 1.25) < 1e-9
        assert abs((_parse_duration_header_ms("1250\u00b5s") or 0.0) - 1.25) < 1e-9
        assert abs((_parse_duration_header_ms("1250\u03bcs") or 0.0) - 1.25) < 1e-9
        assert abs((_parse_duration_header_ms("4.25ms") or 0.0) - 4.25) < 1e-9
        assert abs((_parse_duration_header_ms("0.012s") or 0.0) - 12.0) < 1e-9
        assert abs((_parse_duration_header_ms("7.5") or 0.0) - 7.5) < 1e-9
        assert _parse_duration_header_ms("invalid") is None
        assert _parse_duration_header_ms(None) is None

        dkr_parity_cmd = _build_cross_parity_cmd(
            plan=gpu_linux_plan,
            args=parse_args(["--device", "cuda", "--exec-mode", "docker", "--vllm-gpu-memory-utilization", "0.75"]),
            device_mode="cuda",
            eligible_models=["harrier"],
            bounded_caps={},
            out_json=tmp_path / "parity.json",
            tei_bin=None,
            vllm_py=None,
            geru_bin_dir=tmp_path / "bin",
            lcpp_cpu_dir=tmp_path / "lcpp_cpu",
            lcpp_gpu_dir=tmp_path / "lcpp_gpu",
        )
        rt_arg = dkr_parity_cmd[dkr_parity_cmd.index("--runtimes") + 1]
        assert "tei_gpu" in rt_arg and "vllm_gpu" in rt_arg, rt_arg
        assert "--exec-mode" in dkr_parity_cmd and "docker" in dkr_parity_cmd
        assert "--tei-image" in dkr_parity_cmd and gpu_linux_plan.tei_gpu_image in dkr_parity_cmd
        assert "--vllm-image" in dkr_parity_cmd and gpu_linux_plan.vllm_image in dkr_parity_cmd
        assert "--vllm-gpu-memory-utilization" in dkr_parity_cmd and "0.75" in dkr_parity_cmd
        assert "--threads" in dkr_parity_cmd and str(gpu_linux_plan.threads) in dkr_parity_cmd

        # Defense-in-depth scrubbing across notes and skipped models
        pii_plan = PreflightPlan(
            os_label=cpu_plan.os_label, cpu_brand=cpu_plan.cpu_brand, isa_label=cpu_plan.isa_label,
            physical_cores=8, logical_threads=16, threads=8,
            host_total_ram_mib=65536.0, host_avail_ram_mib=48000.0, free_disk_gib=200.0,
            docker_available=False, cuda_gpus=[], vulkan_gpus=[], nvml_pci_idx=0, gpu_uuid=None,
            devices=["cpu"], runtimes=["geru"], exec_mode="native",
            tei_gpu_image=plan.tei_gpu_image, tei_cpu_image=plan.tei_cpu_image, vllm_image=plan.vllm_image,
            gpu_dtype="bfloat16", selected_models=["harrier"],
            skipped_models=[("qwen3_8b", f"SKIP on MYWORKSTATION for {fake_win_home}\\qwen.geru")],
            versions=load_versions_manifest(), doctor_report=mock_doctor, storage_class="NVMe SSD",
            geru_version="0.1.0", rustc_version="1.85.0",
            python_stack={"python": "3.11.9", "torch": "2.6.0", "transformers": "4.51.0", "mteb": "2.1.0"},
        )
        pii_cells = [
            BenchCellResult(
                table="e2e", model_key="harrier", model_display="Harrier-OSS-v1-0.6B",
                runtime="geru", runtime_display="GERu (CPU)", device="cpu", track="8-bit", exec_mode="native",
                status="OOM", notes=f"OOM on MYWORKSTATION by AliceUser at {fake_unix_home}/model.geru",
            ),
        ]
        pii_md, pii_hl = render_summary_markdown(
            plan=pii_plan, cells=pii_cells,
            reproduce_cmd="pixi run --manifest-path benchmarks/pixi.toml bench-cpu",
            warmup=2, reps=5, cold_reps=2, cold_regime="process_cold_warm_cache",
            geru_pack_flags="", utc_now_str="2026-12-06 00:00 UTC", blocklist=bl,
        )
        for pii_tok in ("AliceUser", "MYWORKSTATION", fake_win_home, fake_unix_home):
            assert pii_tok not in pii_md and pii_tok not in pii_hl, f"Leaked PII token {pii_tok}"

        # Cold-regime aggregation and compute-only samples_ns validation
        assert _aggregate_cold_regimes(["disk_cold_verified", "disk_cold_verified"]) == "disk_cold_verified"
        assert _aggregate_cold_regimes(["disk_cold_verified", "process_cold_warm_cache"]) == "process_cold_warm_cache"
        assert _aggregate_cold_regimes(["system_cold_global_purge", "system_cold_global_purge"]) == "system_cold_global_purge"
        assert _aggregate_cold_regimes(["system_cold_global_purge", "process_cold_warm_cache"]) == "process_cold_warm_cache"

        mixed_cpu_cells = [
            BenchCellResult(
                table="e2e", model_key="harrier", model_display="Harrier-OSS-v1-0.6B",
                runtime="llamacpp", runtime_display="llama.cpp (CPU Q8_0)", device="cpu", track="8-bit", exec_mode="native",
                lat_32t_mean_ms=10.0, lat_32t_std_ms=0.2, lat_512t_mean_ms=120.0, lat_512t_std_ms=1.5,
                cold_ttfe_ms=420.0, cold_ttfe_std_ms=5.0, cold_regime="process_cold_warm_cache",
                peak_ram_mib=900.0, ram_metric="pss", status="OK",
            ),
            BenchCellResult(
                table="e2e", model_key="harrier", model_display="Harrier-OSS-v1-0.6B",
                runtime="geru", runtime_display="GERu (CPU)", device="cpu", track="8-bit", exec_mode="native",
                lat_32t_mean_ms=5.0, lat_32t_std_ms=0.1, lat_512t_mean_ms=60.0, lat_512t_std_ms=0.8,
                cold_ttfe_ms=110.0, cold_ttfe_std_ms=2.0, cold_regime="disk_cold_verified",
                peak_ram_mib=600.0, ram_metric="pss", status="OK",
            ),
        ]
        agg_mixed_regime, by_rt_regime = _summarize_cold_regime_for_payload(mixed_cpu_cells, eff_cold_reps=5)
        assert agg_mixed_regime == "mixed", agg_mixed_regime
        assert by_rt_regime == {"llamacpp": "process_cold_warm_cache", "geru": "disk_cold_verified"}, by_rt_regime
        mixed_cpu_md, mixed_cpu_hl = render_summary_markdown(
            plan=cpu_plan, cells=mixed_cpu_cells, memory_sweep=cpu_sweep,
            reproduce_cmd="pixi run --manifest-path benchmarks/pixi.toml bench-cpu -- --evict-os-cache",
            warmup=2, reps=5, cold_reps=5, cold_regime=agg_mixed_regime,
            geru_pack_flags="", bounded_caps={"harrier": 384}, utc_now_str="2026-12-06 00:00 UTC",
        )
        assert "llama.cpp: fresh process, warm OS cache; GERu: fresh process, evicted OS cache (verified)" in mixed_cpu_md
        assert "llama.cpp: warm OS cache; GERu: evicted OS cache (verified)" in mixed_cpu_hl

        mixed_gpu_cells = [
            BenchCellResult(
                table="e2e", model_key="harrier", model_display="Harrier-OSS-v1-0.6B",
                runtime="llamacpp", runtime_display="llama.cpp (CUDA Q8_0)", device="cuda", track="8-bit", exec_mode="native",
                lat_32t_mean_ms=8.0, lat_32t_std_ms=0.1, lat_512t_mean_ms=14.0, lat_512t_std_ms=0.2,
                cold_ttfe_ms=1000.0, cold_ttfe_std_ms=10.0, cold_regime="disk_cold_verified",
                peak_ram_mib=1000.0, peak_vram_mib=1100.0, ram_metric="pss", vram_attribution="nvml_pid_tree", status="OK",
            ),
            BenchCellResult(
                table="e2e", model_key="harrier", model_display="Harrier-OSS-v1-0.6B",
                runtime="geru", runtime_display="GERu (CUDA)", device="cuda", track="8-bit", exec_mode="native",
                lat_32t_mean_ms=3.0, lat_32t_std_ms=0.05, lat_512t_mean_ms=6.0, lat_512t_std_ms=0.08,
                cold_ttfe_ms=300.0, cold_ttfe_std_ms=4.0, cold_regime="process_cold_warm_cache",
                peak_ram_mib=160.0, peak_vram_mib=780.0, ram_metric="pss", vram_attribution="nvml_pid_tree", status="OK",
            ),
        ]
        mixed_gpu_md, mixed_gpu_hl = render_summary_markdown(
            plan=gpu_win_plan, cells=mixed_gpu_cells,
            reproduce_cmd="pixi run --manifest-path benchmarks/pixi.toml bench-gpu -- --evict-os-cache",
            warmup=2, reps=5, cold_reps=3, cold_regime="mixed",
            geru_pack_flags="", jit_cache_mode="warm_preflight", vllm_util=0.85,
            utc_now_str="2026-12-06 00:00 UTC",
        )
        assert "llama.cpp: fresh process, evicted OS cache (verified); GERu: fresh process, warm OS cache" in mixed_gpu_md
        assert "llama.cpp: evicted OS cache (verified); GERu: warm OS cache" in mixed_gpu_hl

        st_ok, err_ok = _summarize_llamabench_compute_samples(
            {"samples_ns": [9_000_000, 2_000_000, 4_000_000], "avg_ns": 5_000_000},
            n_slice=1, n_measured=2, seq_len=32,
        )
        assert err_ok is None and st_ok is not None and abs(st_ok["mean_ms"] - 3.0) < 1e-9 and st_ok["n"] == 2
        st_miss, err_miss = _summarize_llamabench_compute_samples({"avg_ns": 5_000_000}, n_slice=1, n_measured=5, seq_len=32)
        assert st_miss is None and err_miss is not None and "missing samples_ns" in err_miss
        st_short, err_short = _summarize_llamabench_compute_samples(
            {"samples_ns": [9_000_000, 2_000_000], "avg_ns": 5_500_000},
            n_slice=1, n_measured=5, seq_len=512,
        )
        assert st_short is None and err_short is not None and "short samples_ns" in err_short
        st_noslice, err_noslice = _summarize_llamabench_compute_samples(
            {"avg_ns": 4_000_000, "stddev_ns": 200_000},
            n_slice=0, n_measured=5, seq_len=32,
        )
        assert err_noslice is None and st_noslice is not None and abs(st_noslice["mean_ms"] - 4.0) < 1e-9

        # Partial OOM handling (32t OK, 512t OOM)
        partial_cpu_cells = [
            BenchCellResult(
                table="e2e", model_key="harrier", model_display="Harrier-OSS-v1-0.6B",
                runtime="llamacpp", runtime_display="llama.cpp (CPU Q8_0)", device="cpu", track="8-bit", exec_mode="native",
                lat_32t_mean_ms=42.5, lat_32t_std_ms=1.2, lat_512t_mean_ms=310.4, lat_512t_std_ms=5.1,
                cold_ttfe_ms=610.0, cold_ttfe_std_ms=10.0, peak_ram_mib=920.5, peak_ram_32t_mib=910.2, peak_ram_512t_mib=920.5,
                ram_metric="pss", status="OK",
            ),
            BenchCellResult(
                table="e2e", model_key="harrier", model_display="Harrier-OSS-v1-0.6B",
                runtime="geru", runtime_display="GERu (CPU)", device="cpu", track="8-bit", exec_mode="native",
                lat_32t_mean_ms=21.2, lat_32t_std_ms=0.4, lat_512t_mean_ms=None, lat_512t_std_ms=None,
                cold_ttfe_ms=None, peak_ram_mib=605.0, peak_ram_32t_mib=605.0, peak_ram_512t_mib=None,
                ram_metric="pss", status="OOM", notes="OOM at 512t",
            ),
        ]
        partial_parity = [
            {
                "model_key": "harrier", "runtime_id": "geru_cpu", "status": "ok", "n_prompts": 451, "n_long": 9,
                "cosine_mean": 0.999712, "cosine_sd": 0.000105, "cosine_p01": 0.999100, "cosine_min": 0.998500,
                "long_cosine_mean": 0.999600, "long_cosine_sd": 0.000110, "self_retrieval_at_1_pct": 100.0,
                "tokenizer_match_pct": 100.0, "max_bounded_drift": None, "oracle_device": "cpu",
            },
        ]
        partial_cpu_md, _ = render_summary_markdown(
            plan=cpu_plan, cells=partial_cpu_cells,
            reproduce_cmd="pixi run --manifest-path benchmarks/pixi.toml bench-cpu",
            warmup=1, reps=5, cold_reps=5, cold_regime="process_cold_warm_cache",
            geru_pack_flags="", bounded_caps={}, parity_rows=partial_parity,
            utc_now_str="2026-12-06 00:00 UTC",
        )
        assert "1 warmup iteration (0 ms settle)" in partial_cpu_md
        assert "max bounded-RAM cosine drift" not in partial_cpu_md
        assert "| Harrier-OSS-v1-0.6B | 32 | 42.5 \u00b1 1.2 | 21.2 \u00b1 0.4 | 2.00x |" in partial_cpu_md
        assert "|  | 512 | 310.4 \u00b1 5.1 | OOM | - |" in partial_cpu_md
        assert "| Harrier-OSS-v1-0.6B | 32 | 910.2 | 605.0 | -33.5% |" in partial_cpu_md
        assert "|  | 512 | 920.5 | OOM | - |" in partial_cpu_md
        assert "| Harrier-OSS-v1-0.6B | 610.0 \u00b1 10.0 | SKIP | - |" in partial_cpu_md
        assert "cold-start skipped after 512t OOM" in partial_cpu_md
        assert "0.999712 \u00b1 0.000105" in partial_cpu_md

        partial_gpu_cells = [
            BenchCellResult(table="e2e", model_key="harrier", model_display="Harrier-OSS-v1-0.6B", runtime="llamacpp", runtime_display="llama.cpp (CUDA Q8_0)", device="cuda", track="8-bit", exec_mode="native", lat_32t_mean_ms=8.12, lat_32t_std_ms=0.11, lat_512t_mean_ms=14.2, lat_512t_std_ms=0.2, cold_ttfe_ms=1050.0, cold_ttfe_std_ms=12.0, peak_ram_mib=1085.3, peak_ram_32t_mib=1070.0, peak_ram_512t_mib=1085.3, peak_vram_mib=1100.0, peak_vram_32t_mib=1090.0, peak_vram_512t_mib=1100.0, ram_metric="pss", vram_attribution="nvml_pid_tree", status="OK"),
            BenchCellResult(table="e2e", model_key="harrier", model_display="Harrier-OSS-v1-0.6B", runtime="tei", runtime_display="TEI (CUDA FP16)", device="cuda", track="FP16", exec_mode="docker", lat_32t_mean_ms=4.50, lat_32t_std_ms=0.08, lat_512t_mean_ms=None, cold_ttfe_ms=None, peak_ram_mib=970.0, peak_ram_32t_mib=970.0, peak_ram_512t_mib=None, peak_vram_mib=2050.0, peak_vram_32t_mib=2050.0, peak_vram_512t_mib=None, ram_metric="pss", vram_attribution="nvml_pid_tree", status="OOM", notes="OOM at 512t during server init or inference"),
            BenchCellResult(table="e2e", model_key="harrier", model_display="Harrier-OSS-v1-0.6B", runtime="vllm", runtime_display="vLLM (CUDA BF16)", device="cuda", track="BF16", exec_mode="docker", lat_32t_mean_ms=6.50, lat_32t_std_ms=0.09, lat_512t_mean_ms=11.4, lat_512t_std_ms=0.1, cold_ttfe_ms=9200.0, cold_ttfe_std_ms=80.0, peak_ram_mib=1400.0, peak_ram_32t_mib=1380.0, peak_ram_512t_mib=1400.0, peak_vram_mib=18000.0, peak_vram_32t_mib=18000.0, peak_vram_512t_mib=18000.0, ram_metric="pss", vram_attribution="nvml_exclusive_gpu_delta", status="OK"),
            BenchCellResult(table="e2e", model_key="harrier", model_display="Harrier-OSS-v1-0.6B", runtime="geru", runtime_display="GERu (CUDA)", device="cuda", track="8-bit", exec_mode="native", lat_32t_mean_ms=3.10, lat_32t_std_ms=0.04, lat_512t_mean_ms=6.40, lat_512t_std_ms=0.08, cold_ttfe_ms=320.0, cold_ttfe_std_ms=5.0, peak_ram_mib=162.0, peak_ram_32t_mib=160.0, peak_ram_512t_mib=162.0, peak_vram_mib=780.0, peak_vram_32t_mib=770.0, peak_vram_512t_mib=780.0, ram_metric="pss", vram_attribution="nvml_pid_tree", status="OK"),
        ]
        partial_gpu_md, _ = render_summary_markdown(
            plan=gpu_linux_plan, cells=partial_gpu_cells,
            reproduce_cmd="pixi run --manifest-path benchmarks/pixi.toml bench-gpu",
            warmup=2, reps=5, cold_reps=3, cold_regime="process_cold_warm_cache",
            geru_pack_flags="", jit_cache_mode="warm_preflight", vllm_util=0.85,
            utc_now_str="2026-12-06 00:00 UTC",
        )
        assert "| Harrier-OSS-v1-0.6B | 32 | 8.12 \u00b1 0.11 | 4.50 \u00b1 0.08 | 6.50 \u00b1 0.09 | 3.10 \u00b1 0.04 |" in partial_gpu_md
        assert "|  | 512 | 14.2 \u00b1 0.2 | OOM | 11.4 \u00b1 0.1 | 6.40 \u00b1 0.08 |" in partial_gpu_md
        assert "| Harrier-OSS-v1-0.6B | 1050.0 \u00b1 12.0 | SKIP | 9200.0 \u00b1 80.0 | 320.0 \u00b1 5.0 |" in partial_gpu_md
        assert "Harrier-OSS-v1-0.6B (TEI FP16): cold-start skipped after 512t OOM" in partial_gpu_md

    print(
        "[VALIDATE-SELF-TEST PASS] Verified preflight plan, SM->TEI image/dtype selection, "
        "O(1) prompt calibration, privacy scrubber (gpu_uuid/PII/path redaction), CPU report + memory sweep, "
        "GPU Linux & Windows dynamic omission, OOM/SKIP rendering, zero em/en-dashes, and zero .html outputs.",
        flush=True,
    )
    return 0


# CLI Parsing & Entrypoint


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified Windows + Linux GERu benchmark orchestrator."
    )
    parser.add_argument(
        "--models",
        default=None,
        help="Comma-separated models from harrier,qwen3_4b,qwen3_8b or 'all' (default: all; harrier under --quick).",
    )
    parser.add_argument(
        "--runtimes",
        default="auto",
        help="Comma-separated runtimes (geru,llamacpp,tei,vllm) or 'auto' (default: auto).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Target device (cpu, cuda, or vulkan). Required for benchmark runs; optional for --preflight-only.",
    )
    parser.add_argument(
        "--exec-mode",
        choices=("auto", "native", "docker"),
        default="auto",
        help="Execution mode for TEI/vLLM on Linux (default: auto).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Worker threads (default: min(physical_cores, affinity_count, cgroup_quota)).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Warmup iterations (default: 2; >=2 enables 200ms two-phase settle).",
    )
    parser.add_argument(
        "--reps",
        type=int,
        default=None,
        help="Measured repetitions (default: 5; 2 under --quick).",
    )
    parser.add_argument(
        "--fixed-reps",
        action="store_true",
        help="Disable >=250 ms adaptive repetition scaling.",
    )
    parser.add_argument(
        "--cold-reps",
        type=int,
        default=None,
        help="Cold-start TTFE spawns (default: 5; 2 under --quick; 0 skips cold TTFE).",
    )
    parser.add_argument(
        "--cpu-cooldown-sec",
        type=float,
        default=None,
        help="Thermal settle pause in seconds between CPU runtimes (default: 2.0; 0.0 under --quick).",
    )
    parser.add_argument(
        "--evict-os-cache",
        action="store_true",
        help="Evict OS page/standby cache before each cold-start spawn.",
    )
    parser.add_argument(
        "--cold-no-jit-cache",
        action="store_true",
        help="Disable GPU/PyTorch/Triton JIT caches during cold-start spawns.",
    )
    parser.add_argument(
        "--memory-sweep",
        action="store_true",
        help="Enable CPU memory-cap sweep (default on CPU runs unless --skip-memory-sweep).",
    )
    parser.add_argument(
        "--skip-memory-sweep",
        action="store_true",
        help="Skip extra CPU memory-cap sweep points beyond bounded highlight cap.",
    )
    parser.add_argument(
        "--bounded-caps",
        default=None,
        help="Per-model highlight --max-ram-mb caps (e.g. harrier=384,qwen3_4b=2048,qwen3_8b=4096) or 'none'.",
    )
    parser.add_argument(
        "--with-parity",
        action="store_true",
        help="Run direct cross-runtime parity checks into the report and results.json.",
    )
    parser.add_argument(
        "--with-mteb",
        action="store_true",
        help="Run the custom 11-task MTEB (MTEB-11) evaluation into the report and results.json.",
    )
    parser.add_argument(
        "--comment",
        default="",
        help="Optional run comment (scrubbed for PII before writing report and results.json).",
    )
    parser.add_argument(
        "--geru-bin-dir",
        type=Path,
        default=None,
        help="Directory with prebuilt geru/geru-pack/geru-benchmark/geru-parity binaries.",
    )
    parser.add_argument(
        "--geru-pack-flags",
        default="",
        help="Extra flags forwarded to `geru-pack convert` via prepare_models.py.",
    )
    parser.add_argument(
        "--gpu-device",
        type=int,
        default=0,
        help="Integer PCI GPU index (default: 0).",
    )
    parser.add_argument(
        "--vllm-gpu-memory-utilization",
        type=float,
        default=0.85,
        help="vLLM --gpu-memory-utilization (default: 0.85).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick sanity profile: reps=2, cold_reps=2, models=harrier unless overridden.",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Run preflight compatibility and plan check and exit 0.",
    )
    parser.add_argument(
        "--validate-self-test",
        action="store_true",
        help="Run 100%% offline self-test and exit 0.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.validate_self_test:
        return run_validate_self_test()

    try:
        plan = build_preflight_plan(args)
    except (ValueError, RuntimeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    print(format_preflight_summary(plan, args), flush=True)
    if args.preflight_only:
        return 0
    if not plan.selected_models:
        print("[ERROR] No models eligible after preflight checks.", file=sys.stderr)
        return 2

    eff_reps = args.reps if args.reps is not None else (2 if args.quick else 5)
    eff_cold_reps = args.cold_reps if args.cold_reps is not None else (2 if args.quick else 5)
    cpu_cooldown_s = (
        args.cpu_cooldown_sec
        if args.cpu_cooldown_sec is not None
        else (0.0 if args.quick else 2.0)
    )
    bounded_caps = _parse_bounded_caps(args.bounded_caps)

    # Provision & Prepare
    needed_backends = {"cpu"}
    if "llamacpp" in plan.runtimes:
        if "cuda" in plan.devices:
            needed_backends.add("cuda")
        if "vulkan" in plan.devices:
            needed_backends.add("vulkan")
    lcpp_dir, convert_script = ensure_llamacpp(backends=sorted(needed_backends))

    models_dir = resolve_models_dir()
    manifest = load_manifest()["models"]
    for mkey in plan.selected_models:
        spec = manifest[mkey]
        hf_dir = ensure_hf_checkpoint(mkey, spec, models_dir, verify_only=False, force=False)
        ensure_geru_container(
            mkey,
            spec,
            hf_dir,
            models_dir,
            verify_only=False,
            force=False,
            geru_pack_flags=args.geru_pack_flags,
        )
        ensure_q8_gguf(
            mkey,
            spec,
            hf_dir,
            models_dir,
            lcpp_dir,
            convert_script,
            verify_only=False,
            force=False,
            keep_bf16=False,
        )

    # Benchmark Execution
    ts = time.strftime("%Y%m%d_%H%M%S")
    utc_now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    run_dir = resolve_logs_dir() / f"run_{ts}"
    run_logs_dir = run_dir / "logs"
    run_logs_dir.mkdir(parents=True, exist_ok=True)

    base_env = child_env()
    base_env["HF_HUB_OFFLINE"] = "1"
    base_env["TRANSFORMERS_OFFLINE"] = "1"
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "RAYON_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        base_env[var] = str(plan.threads)

    cuda_env = base_env.copy()
    cuda_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    cuda_env["CUDA_VISIBLE_DEVICES"] = str(plan.nvml_pci_idx)

    if args.warmup >= 2:
        pool_size = max(eff_reps, 200) + max(args.warmup, 200)
    else:
        pool_size = max(eff_reps + max(args.warmup, 0), 1)

    has_gpu_dev = any(d in ("cuda", "vulkan") for d in plan.devices)
    nvml = NvmlSampler(gpu_uuid=plan.gpu_uuid) if has_gpu_dev else None
    idle_temp_c = nvml.read_telemetry_tick().get("temp_c") if (nvml is not None and nvml.available) else None
    baseline_gpu_pids = (
        {pid for pid, _ in _query_nvidia_smi_compute_apps(gpu_uuid=plan.gpu_uuid)}
        if has_gpu_dev
        else set()
    )

    oracle_dir = resolve_oracle_dir()
    cells: list[BenchCellResult] = []
    memory_sweep: list[MemorySweepRow] = []

    for mkey in plan.selected_models:
        mmeta = manifest[mkey]
        hf_dir = resolve_hf_model_dir(mmeta["hf_subdir"], models_dir=models_dir)
        pool_32 = get_or_build_prompt_pool(mkey, mmeta, hf_dir, 32, pool_size)
        pool_512 = get_or_build_prompt_pool(mkey, mmeta, hf_dir, 512, pool_size)
        probe_text, oracle_vec = _load_probe_and_oracle_ref(oracle_dir, mkey, int(mmeta["hidden_size"]))

        geru_file = models_dir / mmeta["geru_filename"]
        gguf_file = models_dir / mmeta["q8_0_gguf_filename"]
        geru_sha256 = sha256_file(geru_file) if geru_file.is_file() else None
        gguf_sha256 = sha256_file(gguf_file) if gguf_file.is_file() else None
        geru_size_mib = geru_file.stat().st_size / (1024.0 * 1024.0) if geru_file.is_file() else 0.0

        for device in plan.devices:
            dev_env = cuda_env if device == "cuda" else base_env
            geru_first_vec: list[float] | None = None
            dev_http_vecs: list[tuple[BenchCellResult, list[float]]] = []
            ran_any_rt = False

            # Honor --runtimes declaration order strictly
            for rt in plan.runtimes:
                if rt == "vllm" and device != "cuda":
                    continue
                if rt == "tei" and device == "vulkan":
                    continue

                if ran_any_rt and device == "cpu" and cpu_cooldown_s > 0.0:
                    time.sleep(cpu_cooldown_s)

                cd_to = False
                if device in ("cuda", "vulkan"):
                    cd_to = cooldown_gpu_thermal_and_idle(
                        baseline_pids=baseline_gpu_pids,
                        nvml=nvml,
                        idle_temp_c=idle_temp_c,
                        gpu_uuid=plan.gpu_uuid,
                    )

                if rt == "geru":
                    g_cell, geru_first_vec, _reg = _run_geru_e2e_and_cold(
                        plan=plan,
                        args=args,
                        model_key=mkey,
                        model_meta=mmeta,
                        device=device,
                        pool_32=pool_32,
                        pool_512=pool_512,
                        env=dev_env,
                        run_logs_dir=run_logs_dir,
                        oracle_vec=oracle_vec,
                        probe_text=probe_text,
                        eff_reps=eff_reps,
                        eff_cold_reps=eff_cold_reps,
                        nvml=nvml,
                        idle_temp_c=idle_temp_c,
                        baseline_gpu_pids=baseline_gpu_pids,
                        artifact_sha256=geru_sha256,
                        initial_cooldown_timed_out=cd_to,
                        max_ram_mb=None,
                        cpu_cooldown_s=cpu_cooldown_s,
                    )
                    cells.append(g_cell)
                    ran_any_rt = True

                    # On CPU, also run bounded GERu e2e-text + cold-start at highlight cap
                    hl_cap = bounded_caps.get(mkey)
                    if device == "cpu" and hl_cap is not None and hl_cap > 0:
                        if cpu_cooldown_s > 0.0:
                            time.sleep(cpu_cooldown_s)
                        b_cell, _b_vec, _b_reg = _run_geru_e2e_and_cold(
                            plan=plan,
                            args=args,
                            model_key=mkey,
                            model_meta=mmeta,
                            device="cpu",
                            pool_32=pool_32,
                            pool_512=pool_512,
                            env=dev_env,
                            run_logs_dir=run_logs_dir,
                            oracle_vec=None,
                            probe_text=probe_text,
                            eff_reps=eff_reps,
                            eff_cold_reps=eff_cold_reps,
                            nvml=nvml,
                            idle_temp_c=idle_temp_c,
                            baseline_gpu_pids=baseline_gpu_pids,
                            artifact_sha256=geru_sha256,
                            initial_cooldown_timed_out=False,
                            max_ram_mb=hl_cap,
                            run_parity_checks=False,
                            cpu_cooldown_s=cpu_cooldown_s,
                        )
                        cells.append(b_cell)
                else:
                    art_sha = gguf_sha256 if rt == "llamacpp" else None
                    h_cell, h_first_vec, _reg = _run_http_e2e_and_cold(
                        runtime=rt,
                        plan=plan,
                        args=args,
                        model_key=mkey,
                        model_meta=mmeta,
                        device=device,
                        pool_32=pool_32,
                        pool_512=pool_512,
                        base_env=dev_env,
                        run_logs_dir=run_logs_dir,
                        oracle_vec=oracle_vec,
                        geru_first_32_vec=geru_first_vec,
                        probe_text=probe_text,
                        eff_reps=eff_reps,
                        eff_cold_reps=eff_cold_reps,
                        nvml=nvml,
                        idle_temp_c=idle_temp_c,
                        baseline_gpu_pids=baseline_gpu_pids,
                        artifact_sha256=art_sha,
                        initial_cooldown_timed_out=cd_to,
                        cpu_cooldown_s=cpu_cooldown_s,
                    )
                    if h_first_vec is not None:
                        dev_http_vecs.append((h_cell, h_first_vec))
                    cells.append(h_cell)
                    ran_any_rt = True

            # Post-hoc fallback cosine if oracle_vec was unavailable and GERu ran after HTTP runtimes
            if oracle_vec is None and geru_first_vec is not None:
                for h_cell, h_vec in dev_http_vecs:
                    if h_cell.cosine_parity is None:
                        h_cell.cosine_parity = _cosine_f32(h_vec, geru_first_vec)
                        h_cell.cosine_ref_label = "GERu"

            # CPU Memory-Cap Sweep (512 tokens, reusing auto & highlight cap runs)
            if device == "cpu" and "geru" in plan.runtimes and not args.skip_memory_sweep:
                hl_cap = bounded_caps.get(mkey)
                preset_caps = list(DEFAULT_MEMORY_SWEEP_CAPS.get(mkey, ["auto"]))
                if hl_cap is not None and hl_cap not in preset_caps:
                    preset_caps.insert(1, hl_cap)
                if args.quick and not args.memory_sweep:
                    sweep_caps = ["auto"] + ([hl_cap] if hl_cap is not None else [])
                else:
                    sweep_caps = preset_caps

                auto_c = next((c for c in cells if c.table == "e2e" and c.device == "cpu" and c.model_key == mkey and c.runtime == "geru" and c.max_ram_mb is None), None)
                hl_c = next((c for c in cells if c.table == "e2e" and c.device == "cpu" and c.model_key == mkey and c.runtime == "geru" and c.max_ram_mb == hl_cap), None) if hl_cap is not None else None

                for cap_item in sweep_caps:
                    if cap_item == "auto" and auto_c is not None:
                        memory_sweep.append(
                            MemorySweepRow(
                                model_key=mkey,
                                model_display=mmeta["display_name"],
                                model_size_mib=geru_size_mib,
                                ram_cap="auto",
                                peak_ram_mib=auto_c.peak_ram_512t_mib if auto_c.peak_ram_512t_mib is not None else auto_c.peak_ram_mib,
                                ram_metric=auto_c.ram_metric,
                                lat_512t_mean_ms=auto_c.lat_512t_mean_ms,
                                lat_512t_std_ms=auto_c.lat_512t_std_ms,
                                lat_512t_n_measured=auto_c.lat_512t_n_measured,
                                status=auto_c.status,
                                notes=auto_c.notes,
                            )
                        )
                    elif hl_c is not None and cap_item == hl_cap:
                        memory_sweep.append(
                            MemorySweepRow(
                                model_key=mkey,
                                model_display=mmeta["display_name"],
                                model_size_mib=geru_size_mib,
                                ram_cap=str(hl_cap),
                                peak_ram_mib=hl_c.peak_ram_512t_mib if hl_c.peak_ram_512t_mib is not None else hl_c.peak_ram_mib,
                                ram_metric=hl_c.ram_metric,
                                lat_512t_mean_ms=hl_c.lat_512t_mean_ms,
                                lat_512t_std_ms=hl_c.lat_512t_std_ms,
                                lat_512t_n_measured=hl_c.lat_512t_n_measured,
                                status=hl_c.status,
                                notes=hl_c.notes,
                            )
                        )
                    elif isinstance(cap_item, int):
                        if cpu_cooldown_s > 0.0:
                            time.sleep(cpu_cooldown_s)
                        memory_sweep.append(
                            _run_geru_memory_sweep_point(
                                plan=plan,
                                args=args,
                                model_key=mkey,
                                model_meta=mmeta,
                                pool_512=pool_512,
                                env=dev_env,
                                run_logs_dir=run_logs_dir,
                                eff_reps=eff_reps,
                                ram_cap_mb=cap_item,
                            )
                        )

            # Compute-only comparison
            if device == "cpu" and cpu_cooldown_s > 0.0:
                time.sleep(cpu_cooldown_s)
            elif device in ("cuda", "vulkan"):
                cooldown_gpu_thermal_and_idle(
                    baseline_pids=baseline_gpu_pids,
                    nvml=nvml,
                    idle_temp_c=idle_temp_c,
                    gpu_uuid=plan.gpu_uuid,
                )
            cells.extend(
                _run_compute_only(
                    plan=plan,
                    args=args,
                    model_key=mkey,
                    model_meta=mmeta,
                    device=device,
                    base_env=dev_env,
                    run_logs_dir=run_logs_dir,
                    eff_reps=eff_reps,
                    geru_sha256=geru_sha256,
                    gguf_sha256=gguf_sha256,
                    nvml=nvml,
                    idle_temp_c=idle_temp_c,
                    baseline_gpu_pids=baseline_gpu_pids,
                    cpu_cooldown_s=cpu_cooldown_s,
                )
            )

    # Optional Parity & MTEB sub-steps (--no-markdown -> structured results.json + logs/ only)
    primary_device_mode = "cuda" if "cuda" in plan.devices else ("vulkan" if "vulkan" in plan.devices else "cpu")
    parity_rows: list[dict[str, Any]] = []
    mteb_data: dict[str, Any] | None = None
    if args.with_parity:
        parity_rows = _run_cross_parity_step(
            plan=plan,
            args=args,
            device_mode=primary_device_mode,
            bounded_caps=bounded_caps,
            run_logs_dir=run_logs_dir,
            base_env=cuda_env if primary_device_mode == "cuda" else base_env,
        )
    if args.with_mteb:
        mteb_data = _run_mteb_parity_step(
            plan=plan,
            args=args,
            device_mode=primary_device_mode,
            run_logs_dir=run_logs_dir,
            base_env=base_env,
        )

    # Report Generation (privacy-scrubbed standalone report + results.json)
    bl = _build_privacy_blocklist()
    repro_cmd = scrub_reproduce_cmd(sys.argv, blocklist=bl)
    scrubbed_comment = scrub_text(args.comment or "", blocklist=bl)
    for c in cells:
        if c.notes:
            c.notes = scrub_text(c.notes, blocklist=bl)
    for r in memory_sweep:
        if r.notes:
            r.notes = scrub_text(r.notes, blocklist=bl)
    if plan.skipped_models:
        plan.skipped_models = [(m, scrub_text(reason, blocklist=bl)) for m, reason in plan.skipped_models]
    jit_mode = "disabled_isolated" if args.cold_no_jit_cache else "warm_preflight"
    observed_cold_regime, cold_regime_by_rt = _summarize_cold_regime_for_payload(cells, eff_cold_reps)

    report_md, highlight_md = render_summary_markdown(
        plan=plan,
        cells=cells,
        reproduce_cmd=repro_cmd,
        warmup=args.warmup,
        reps=eff_reps,
        cold_reps=eff_cold_reps,
        cold_regime=observed_cold_regime,
        geru_pack_flags=args.geru_pack_flags,
        memory_sweep=memory_sweep,
        comment=scrubbed_comment,
        bounded_caps=bounded_caps,
        jit_cache_mode=jit_mode,
        vllm_util=args.vllm_gpu_memory_utilization,
        parity_rows=parity_rows,
        mteb_data=mteb_data,
        utc_now_str=utc_now_str,
        fixed_reps=args.fixed_reps,
        blocklist=bl,
    )
    report_md = scrub_text(report_md, blocklist=bl)
    highlight_md = scrub_text(highlight_md, blocklist=bl)
    _assert_report_clean(report_md)

    is_gpu_report = any(d in ("cuda", "vulkan") for d in plan.devices)
    report_filename = "gpu_report.md" if is_gpu_report else "cpu_report.md"
    report_path = run_dir / report_filename
    results_path = run_dir / "results.json"
    report_path.write_text(report_md, encoding="utf-8")

    aff_cnt = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    cg_quota = _detect_linux_cgroup_quota()
    raw_payload = {
        "schema_version": 2,
        "timestamp_utc": utc_now_str,
        "command": repro_cmd,
        "comment": scrubbed_comment,
        "warmup": args.warmup,
        "reps": eff_reps,
        "cold_reps": eff_cold_reps,
        "cold_regime": observed_cold_regime,
        "cold_regime_by_runtime": cold_regime_by_rt,
        "jit_cache_mode": jit_mode,
        "pack_flags": args.geru_pack_flags,
        "geru_pack_flags": args.geru_pack_flags,
        "artifact_origin": "local_convert_from_hf_safetensors",
        "vllm_gpu_memory_utilization": args.vllm_gpu_memory_utilization,
        "bounded_caps": bounded_caps,
        "environment": {
            "os": plan.os_label,
            "cpu": plan.cpu_brand,
            "isa": plan.isa_label,
            "physical_cores": plan.physical_cores,
            "logical_threads": plan.logical_threads,
            "threads": plan.threads,
            "storage_class": plan.storage_class,
            "geru_version": plan.geru_version,
            "rustc_version": plan.rustc_version,
            "python_stack": plan.python_stack,
            "cpu_affinity_count": aff_cnt,
            "cgroup_cpu_quota": cg_quota,
            "nvml_pci_idx": plan.nvml_pci_idx,
            "cuda_gpus": plan.cuda_gpus,
            "vulkan_gpus": plan.vulkan_gpus,
            "versions": plan.versions,
        },
        "skipped_models": [{"model": m, "reason": r} for m, r in plan.skipped_models],
        "cells": [asdict(c) for c in cells],
        "memory_sweep": [asdict(r) for r in memory_sweep],
        "parity_results": parity_rows,
        "mteb_results": mteb_data,
    }
    clean_payload = scrub_payload(raw_payload, blocklist=bl)
    results_path.write_text(json.dumps(clean_payload, indent=2), encoding="utf-8")

    print("\n" + highlight_md, flush=True)
    print(f"[REPORT] {display_repo_relative(report_path)}", flush=True)
    print(f"[RESULTS] {display_repo_relative(results_path)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
