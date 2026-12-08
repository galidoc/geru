"""Shared path resolution, manifest loading, SHA-256 verification, and Rust build helpers."""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Iterable

BENCHMARKS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCHMARKS_DIR.parent
MANIFEST_PATH = BENCHMARKS_DIR / "manifests" / "models.json"
SUITES_MANIFEST_PATH = BENCHMARKS_DIR / "manifests" / "suites.json"
VERSIONS_MANIFEST_PATH = BENCHMARKS_DIR / "manifests" / "versions.json"
CACHE_DIR = BENCHMARKS_DIR / ".cache"


def resolve_hf_cache_dir() -> Path:
    """Resolve HuggingFace cache root strictly inside the repository (`benchmarks/.cache/hf`)."""
    env = os.environ.get("HF_HOME", "").strip()
    if env:
        return Path(env)
    return CACHE_DIR / "hf"


def configure_hf_cache(env: dict[str, str] | None = None) -> None:
    """Route HuggingFace Hub and Datasets caches into `benchmarks/.cache/hf` instead of user home (`C:`)."""
    target = os.environ if env is None else env
    hf_home = resolve_hf_cache_dir()
    target.setdefault("HF_HOME", str(hf_home))
    target.setdefault("HF_DATASETS_CACHE", str(hf_home / "datasets"))
    target.setdefault("HF_HUB_CACHE", str(hf_home / "hub"))


configure_hf_cache()


def exe_name(stem: str) -> str:
    """Return platform executable filename (`stem.exe` on Windows)."""
    return f"{stem}.exe" if os.name == "nt" else stem


def collect_anchor_dirs() -> list[Path]:
    """Return in-repo roots only (`REPO_ROOT` / `BENCHMARKS_DIR`, never escaping outside the repo)."""
    return [REPO_ROOT, BENCHMARKS_DIR]


def load_manifest() -> dict:
    """Load `benchmarks/manifests/models.json`."""
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def load_suites_manifest() -> dict:
    """Load `benchmarks/manifests/suites.json`."""
    return json.loads(SUITES_MANIFEST_PATH.read_text(encoding="utf-8"))


def load_versions_manifest() -> dict:
    """Load `benchmarks/manifests/versions.json`."""
    return json.loads(VERSIONS_MANIFEST_PATH.read_text(encoding="utf-8"))


def display_repo_relative(path: Path) -> str:
    """Format `path` relative to `REPO_ROOT` using POSIX slashes when inside the repo."""
    p = Path(path)
    if not p.is_absolute():
        return p.as_posix().lstrip("./") or "."
    try:
        rel = p.resolve().relative_to(REPO_ROOT.resolve())
        return "." if str(rel) in ("", ".") else rel.as_posix()
    except ValueError:
        return p.as_posix()


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    """Compute streaming FIPS 180-4 SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_bytes):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest of an in-memory buffer."""
    return hashlib.sha256(data).hexdigest()


def resolve_models_dir() -> Path:
    """Resolve models directory strictly inside the repository (`<repo>/benchmarks/models`)."""
    env = os.environ.get("GERU_MODELS_DIR", "").strip()
    if env:
        return Path(env)
    return BENCHMARKS_DIR / "models"


def resolve_oracle_dir() -> Path:
    """Resolve PyTorch Golden Oracle directory strictly inside the repository."""
    env = os.environ.get("GERU_ORACLE_DIR", "").strip()
    if env:
        return Path(env)
    return CACHE_DIR / "oracle"


def resolve_datasets_dir() -> Path:
    """Resolve raw MTEB/BEIR JSONL dataset cache directory strictly inside the repository."""
    env = os.environ.get("GERU_DATASETS_DIR", "").strip()
    if env:
        return Path(env)
    return BENCHMARKS_DIR / "datasets_raw"


def resolve_llamacpp_dir() -> Path | None:
    """Locate in-repo `llama.cpp` runtime directory (`<repo>/benchmarks/runtimes/llama-cpp`) or `PATH`."""
    env = os.environ.get("GERU_LLAMACPP_DIR", "").strip()
    if env:
        return Path(env)
    bench = exe_name("llama-bench")
    for cand in (
        BENCHMARKS_DIR / "runtimes" / "llama-cpp",
        BENCHMARKS_DIR / "runtimes" / "llama-cpp" / "build" / "bin",
        CACHE_DIR / "llama-cpp",
    ):
        if (cand / bench).is_file():
            return cand
    which_bench = shutil.which(bench)
    if which_bench:
        return Path(which_bench).resolve().parent
    return None


def resolve_llamacpp_vulkan_dir() -> Path | None:
    """Locate in-repo `llama.cpp` Vulkan runtime directory (`<repo>/benchmarks/runtimes/llama-cpp-vulkan`)."""
    env = os.environ.get("GERU_LLAMACPP_VULKAN_DIR", "").strip()
    if env:
        return Path(env)
    bench = exe_name("llama-bench")
    for cand in (
        BENCHMARKS_DIR / "runtimes" / "llama-cpp-vulkan",
        BENCHMARKS_DIR / "runtimes" / "llama-cpp-vulkan" / "build" / "bin",
    ):
        if (cand / bench).is_file():
            return cand
    return None


def resolve_llamacpp_cuda_dir() -> Path | None:
    """Locate in-repo `llama.cpp` CUDA runtime directory (`<repo>/benchmarks/runtimes/llama-cpp-cuda`)."""
    env = os.environ.get("GERU_LLAMACPP_CUDA_DIR", "").strip()
    if env:
        return Path(env)
    bench = exe_name("llama-bench")
    for cand in (
        BENCHMARKS_DIR / "runtimes" / "llama-cpp-cuda",
        BENCHMARKS_DIR / "runtimes" / "llama-cpp-cuda" / "build" / "bin",
    ):
        if (cand / bench).is_file():
            return cand
    return None


def resolve_hf_model_dir(hf_subdir: str, models_dir: Path | None = None) -> Path:
    """Locate or target HuggingFace Safetensors directory inside `models_dir/hf_official`."""
    mdir = models_dir or resolve_models_dir()
    return mdir / "hf_official" / hf_subdir


def resolve_logs_dir() -> Path:
    """Resolve benchmark results/log directory matching `src/fs_util.rs::resolve_logs_dir()`."""
    env = os.environ.get("GERU_LOGS_DIR", "").strip()
    if env:
        return Path(env)
    return BENCHMARKS_DIR / "logs"


def release_bin(name: str) -> Path:
    """Return path to a Cargo `--release` binary under `CARGO_TARGET_DIR/release` or `target/release`."""
    target_dir = os.environ.get("CARGO_TARGET_DIR", "").strip()
    base = Path(target_dir) if target_dir else (REPO_ROOT / "target")
    return base / "release" / exe_name(name)


def detect_geru_version(
    geru_bin_dir: Path | None = None,
    doctor_report: dict[str, Any] | None = None,
) -> str:
    """Resolve GERu runtime SemVer from doctor JSON, `geru --version`, or Cargo.toml."""
    build_ver = ((doctor_report or {}).get("build") or {}).get("version")
    if isinstance(build_ver, str) and build_ver.strip() and build_ver.strip().lower() != "unknown":
        return build_ver.strip()

    geru_bin = (geru_bin_dir / exe_name("geru")) if geru_bin_dir is not None else release_bin("geru")
    if geru_bin.is_file():
        try:
            res = subprocess.run(
                [str(geru_bin), "--version"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if res.returncode == 0 and res.stdout.strip():
                m = re.search(r"\b(\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?)\b", res.stdout.strip())
                if m:
                    return m.group(1)
        except Exception:
            pass

    cargo_toml = REPO_ROOT / "Cargo.toml"
    if cargo_toml.is_file():
        try:
            text = cargo_toml.read_text(encoding="utf-8")
            in_pkg = False
            for raw_line in text.splitlines():
                line = raw_line.strip()
                if line.startswith("[") and line.endswith("]"):
                    in_pkg = (line == "[package]")
                    continue
                if in_pkg:
                    m = re.match(r'^version\s*=\s*"([^"]+)"', line)
                    if m:
                        return m.group(1).strip()
        except Exception:
            pass

    return "unknown"


def ensure_release_binaries(required: Iterable[str], force_build: bool = False) -> None:
    """Build workspace release binaries via Cargo if missing or `force_build` is requested."""
    missing = [b for b in required if not release_bin(b).is_file()]
    if missing or force_build:
        cmd = ["cargo", "build", "--workspace", "--release"]
        print(f"[CARGO] Building release binaries ({', '.join(cmd)})...", flush=True)
        subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def platform_asset_key() -> str:
    """Map host OS/CPU to a `models.json` -> `llamacpp.assets` key."""
    sys_name = platform.system().lower()
    arch = platform.machine().lower()
    is_arm64 = arch in ("arm64", "aarch64")
    if sys_name == "windows":
        if is_arm64:
            raise RuntimeError("Automated llama.cpp archive mapping for windows-arm64 is not configured; set GERU_LLAMACPP_DIR.")
        return "win-x64"
    if sys_name == "linux":
        if is_arm64:
            raise RuntimeError("Automated llama.cpp archive mapping for linux-arm64 is not configured; set GERU_LLAMACPP_DIR.")
        return "linux-x64"
    if sys_name == "darwin":
        return "macos-arm64" if is_arm64 else "macos-x64"
    raise RuntimeError(f"Unsupported OS '{platform.system()}'; set GERU_LLAMACPP_DIR manually.")


def download_url_to_file(url: str, dest: Path) -> None:
    """Stream download `url` atomically via `.part` temp file."""
    configure_hf_cache()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "geru-benchmarks/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp.replace(dest)


def child_env() -> dict[str, str]:
    """Build subprocess environment propagating resolved directories to Rust binaries."""
    env = os.environ.copy()
    configure_hf_cache(env)
    env["GERU_MODELS_DIR"] = str(resolve_models_dir())
    env["GERU_ORACLE_DIR"] = str(resolve_oracle_dir())
    env["GERU_LOGS_DIR"] = str(resolve_logs_dir())
    env["GERU_DATASETS_DIR"] = str(resolve_datasets_dir())
    lcpp = resolve_llamacpp_dir()
    if lcpp is not None:
        env["GERU_LLAMACPP_DIR"] = str(lcpp)
    lcpp_vk = resolve_llamacpp_vulkan_dir()
    if lcpp_vk is not None:
        env["GERU_LLAMACPP_VULKAN_DIR"] = str(lcpp_vk)
    lcpp_cuda = resolve_llamacpp_cuda_dir()
    if lcpp_cuda is not None:
        env["GERU_LLAMACPP_CUDA_DIR"] = str(lcpp_cuda)
    return env


_SAFE_SYSTEM_WORDS = frozenset({
    "ubuntu", "linux", "windows", "darwin", "macos", "debian", "fedora", "arch",
    "nvidia", "intel", "amd", "ryzen", "epyc", "core", "geforce", "rtx", "gtx",
    "cuda", "vulkan", "docker", "python", "pytorch", "geru", "tei", "vllm",
    "llamacpp", "harrier", "qwen", "root", "user", "admin", "runner", "localhost",
})


def build_privacy_blocklist() -> dict[str, Any]:
    tokens: set[str] = set()
    for env_key in ("USERNAME", "USER", "LOGNAME", "COMPUTERNAME", "HOSTNAME"):
        val = os.environ.get(env_key, "").strip()
        if len(val) >= 3 and val.lower() not in _SAFE_SYSTEM_WORDS:
            tokens.add(val)
    try:
        u = getpass.getuser().strip()
        if len(u) >= 3 and u.lower() not in _SAFE_SYSTEM_WORDS:
            tokens.add(u)
    except Exception:
        pass
    for h in (socket.gethostname(), platform.node()):
        if h and len(h.strip()) >= 3 and h.strip().lower() not in _SAFE_SYSTEM_WORDS:
            tokens.add(h.strip())
    # On non-public origin remotes, redact HEAD commit SHAs from comments/commands.
    try:
        rem = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "remote", "get-url", "origin"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        remote_url = (rem.stdout or "").strip().lower().rstrip("/")
        is_public_origin = remote_url.endswith(("/galidoc/geru", "/galidoc/geru.git", ":galidoc/geru", ":galidoc/geru.git"))
        is_private = bool(remote_url) and not is_public_origin
        if is_private:
            for flag in (["rev-parse", "HEAD"], ["rev-parse", "--short", "HEAD"]):
                rev = subprocess.run(
                    ["git", "-C", str(REPO_ROOT), *flag],
                    capture_output=True,
                    text=True,
                    timeout=2,
                )
                sha_tok = (rev.stdout or "").strip()
                if len(sha_tok) >= 7:
                    tokens.add(sha_tok)
                if len(sha_tok) >= 12:
                    tokens.add(sha_tok[:12])
                    tokens.add(sha_tok[:8])
    except Exception:
        pass
    home_str = str(Path.home())
    home_name = Path.home().name
    if len(home_name) >= 3 and home_name.lower() not in _SAFE_SYSTEM_WORDS:
        tokens.add(home_name)
    return {
        "home_paths": sorted({home_str, home_str.replace("\\", "/")}, key=len, reverse=True),
        "repo_paths": sorted({str(REPO_ROOT.resolve()), str(REPO_ROOT.resolve()).replace("\\", "/")}, key=len, reverse=True),
        "tokens": sorted(tokens, key=len, reverse=True),
    }


def scrub_text(text: str, *, blocklist: dict[str, Any] | None = None, extra_tokens: list[str] | None = None) -> str:
    """Scrub PII, local absolute paths, hostnames, IPs, MACs, and non-public repo commit SHAs."""
    if not text:
        return text
    bl = blocklist or build_privacy_blocklist()
    out = text

    for rpath in bl.get("repo_paths", []):
        if rpath:
            out = out.replace(rpath + "\\", "").replace(rpath + "/", "").replace(rpath, ".")
    for hpath in bl.get("home_paths", []):
        if hpath:
            out = out.replace(hpath, "<redacted-path>")

    # Redact remaining Windows/Unix absolute paths outside repo
    out = re.sub(r"[A-Za-z]:[\\/][^\s\"'`<>|,;]+", "<redacted-path>", out)
    out = re.sub(r"/(?:home|Users|root|tmp|var|private/tmp|private/var|mnt/[a-zA-Z0-9_-]+|workspace)/[^\s\"'`<>|,;]+", "<redacted-path>", out)

    # Redact IPv4 (except loopback/wildcard) and MAC addresses
    def _ip_repl(m: re.Match[str]) -> str:
        ip = m.group(0)
        if ip in ("127.0.0.1", "0.0.0.0") or ip.startswith("127."):
            return ip
        return "<redacted-ip>"

    out = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", _ip_repl, out)
    out = re.sub(r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b", "<redacted-mac>", out)

    # Redact GPU / MIG UUIDs if ever embedded in error/log strings
    out = re.sub(r"\b(?:GPU|MIG)-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b", "<redacted-gpu-uuid>", out)

    all_tokens = list(bl.get("tokens", [])) + [t for t in (extra_tokens or []) if t and len(t) >= 3]
    for tok in sorted(set(all_tokens), key=len, reverse=True):
        # Avoid matching common words/paths unless delimited cleanly
        pat = re.compile(r"(?<![A-Za-z0-9_-])" + re.escape(tok) + r"(?![A-Za-z0-9_-])", re.IGNORECASE)
        out = pat.sub("<redacted>", out)

    return out


def scrub_payload(obj: Any, *, blocklist: dict[str, Any] | None = None) -> Any:
    """Recursively strip UUID keys and scrub strings across JSON payloads."""
    bl = blocklist or build_privacy_blocklist()
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in ("gpu_uuid", "device_uuid", "deviceuuid", "uuid", "adapter_luid", "luid"):
                continue
            cleaned[k] = scrub_payload(v, blocklist=bl)
        return cleaned
    if isinstance(obj, list):
        return [scrub_payload(item, blocklist=bl) for item in obj]
    if isinstance(obj, str):
        return scrub_text(obj, blocklist=bl)
    return obj
