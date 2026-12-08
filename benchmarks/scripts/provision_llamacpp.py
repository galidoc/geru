"""Provision official `ggml-org/llama.cpp` binaries (`llama-bench`, `llama-quantize`) and `convert_hf_to_gguf.py`."""

from __future__ import annotations

import argparse
import os
import shutil
import stat
import tarfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Iterable

from common import (
    BENCHMARKS_DIR,
    CACHE_DIR,
    display_repo_relative,
    download_url_to_file,
    exe_name,
    load_manifest,
    platform_asset_key,
    resolve_llamacpp_cuda_dir,
    resolve_llamacpp_dir,
    resolve_llamacpp_vulkan_dir,
    sha256_file,
)

_LLAMA_TAG_FILENAME = ".llama_tag"


def _find_binary_recursive(root: Path, filename: str) -> Path | None:
    direct = root / filename
    if direct.is_file():
        return direct
    for cand in root.rglob(filename):
        if cand.is_file():
            return cand
    return None


def _ensure_executable(path: Path) -> None:
    if os.name != "nt" and path.is_file() and not path.is_symlink():
        mode = path.stat().st_mode
        path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _ensure_executables_in_dir(bin_dir: Path) -> None:
    for stem in ("llama-bench", "llama-quantize", "llama-server"):
        _ensure_executable(bin_dir / exe_name(stem))


def _read_llama_tag(directory: Path) -> str | None:
    marker = directory / _LLAMA_TAG_FILENAME
    if not marker.is_file():
        return None
    return marker.read_text(encoding="utf-8").strip() or None


def _write_llama_tag(directory: Path, tag: str) -> None:
    marker = directory / _LLAMA_TAG_FILENAME
    marker.write_text(f"{tag}\n", encoding="utf-8")


def _tag_matches_or_override(directory: Path | None, expected_tag: str, env_var: str) -> bool:
    if directory is None:
        return False
    if os.environ.get(env_var, "").strip():
        return True
    return _read_llama_tag(directory) == expected_tag


def _normalize_rel_parts(raw_name: str) -> tuple[str, ...]:
    posix = PurePosixPath(raw_name.replace("\\", "/"))
    parts = tuple(p for p in posix.parts if p not in ("", "."))
    if any(p == ".." or p.startswith("/") or ":" in p for p in parts):
        raise ValueError(f"Unsafe archive member path: {raw_name!r}")
    return parts


def _detect_single_root_prefix(member_parts: list[tuple[str, ...]]) -> str | None:
    non_empty = [p for p in member_parts if p]
    if not non_empty:
        return None
    roots = {p[0] for p in non_empty}
    if len(roots) == 1 and any(len(p) > 1 for p in non_empty):
        return next(iter(roots))
    return None


def _safe_extract_tar_gz(archive_path: Path, dest_dir: Path) -> None:
    """Safely extract a `.tar.gz` archive into `dest_dir`, flattening a single top-level directory."""
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive_path, "r:gz") as tf:
        members = tf.getmembers()
        parsed_parts = [_normalize_rel_parts(m.name) for m in members]
        strip_root = _detect_single_root_prefix(parsed_parts)

        symlinks: list[tuple[tarfile.TarInfo, Path]] = []
        for member, parts in zip(members, parsed_parts):
            if strip_root and parts and parts[0] == strip_root:
                parts = parts[1:]
            if not parts:
                continue
            target = dest_dir.joinpath(*parts)
            target_resolved = target.resolve() if target.exists() else (dest_resolved.joinpath(*parts))
            try:
                target_resolved.relative_to(dest_resolved)
            except ValueError as exc:
                raise ValueError(f"Archive path escapes destination: {member.name!r}") from exc

            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.issym():
                symlinks.append((member, target))
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() or target.is_symlink():
                    target.unlink()
                src = tf.extractfile(member)
                if src is None:
                    continue
                with src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                if os.name != "nt":
                    target.chmod(stat.S_IMODE(member.mode) or 0o644)

        for member, target in symlinks:
            link_parts = PurePosixPath(member.linkname.replace("\\", "/")).parts
            if not member.linkname or member.linkname.startswith("/") or ".." in link_parts:
                raise ValueError(f"Unsafe symlink target in archive: {member.name!r} -> {member.linkname!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() or target.is_symlink():
                target.unlink()
            try:
                os.symlink(member.linkname, target)
            except OSError:
                if os.name != "nt":
                    raise


def _extract_archive(archive_path: Path, dest_dir: Path) -> None:
    if archive_path.name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(dest_dir)
    else:
        _safe_extract_tar_gz(archive_path, dest_dir)


def _download_verify_and_extract_archive(
    asset: dict,
    tag: str,
    log_prefix: str,
    dest_dir: Path,
    force: bool,
    wipe_dest: bool = True,
) -> None:
    """Download/reuse a cached archive, verify size + SHA-256, and extract into `dest_dir`."""
    archive_path = CACHE_DIR / "downloads" / asset["filename"]
    exp_size = int(asset["size_bytes"])
    exp_sha = asset["sha256"]
    need_dl = (
        force
        or not archive_path.is_file()
        or archive_path.stat().st_size != exp_size
        or sha256_file(archive_path) != exp_sha
    )
    if need_dl:
        print(
            f"{log_prefix} Downloading official release {tag} ({asset['filename']})...",
            flush=True,
        )
        download_url_to_file(asset["url"], archive_path)
    else:
        print(
            f"{log_prefix} Reusing cached archive {asset['filename']}...",
            flush=True,
        )

    got_size = archive_path.stat().st_size
    if got_size != exp_size:
        archive_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Size mismatch on {asset['filename']}: got {got_size}, expected {exp_size}"
        )
    got_sha = sha256_file(archive_path)
    if got_sha != exp_sha:
        archive_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 mismatch on {asset['filename']}: got {got_sha}, expected {exp_sha}"
        )
    print(f"{log_prefix} SHA-256 verified ({got_sha[:16]}...). Extracting...", flush=True)

    if wipe_dest and dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    _extract_archive(archive_path, dest_dir)


def _extract_converter_tree(archive_path: Path, dest_dir: Path) -> Path:
    """Safely extract `convert_hf_to_gguf.py`, `conversion/`, and `gguf-py/` from source tarball."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            posix = PurePosixPath(member.name)
            if len(posix.parts) < 2:
                continue
            rel_parts = posix.parts[1:]
            if any(part in ("..", ".", "") or part.startswith("/") for part in rel_parts):
                continue
            is_wanted = (
                (len(rel_parts) == 1 and rel_parts[0] == "convert_hf_to_gguf.py")
                or (rel_parts[0] in ("conversion", "gguf-py"))
            )
            if not is_wanted:
                continue
            target = dest_dir.joinpath(*rel_parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            with src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    convert_script = dest_dir / "convert_hf_to_gguf.py"
    if not (convert_script.is_file() and (dest_dir / "conversion" / "__init__.py").is_file() and (dest_dir / "gguf-py" / "gguf" / "__init__.py").is_file()):
        raise FileNotFoundError(f"Source archive {archive_path} missing convert_hf_to_gguf.py converter tree")
    return convert_script


def _converter_ready(script_path: Path | None) -> bool:
    if script_path is None or not script_path.is_file():
        return False
    root = script_path.parent
    return (root / "conversion" / "__init__.py").is_file() and (root / "gguf-py" / "gguf" / "__init__.py").is_file()


def _normalize_backends(backends: Iterable[str] | str) -> set[str]:
    if isinstance(backends, str):
        tokens = {b.strip().lower() for b in backends.split(",") if b.strip()}
    else:
        tokens = {str(b).strip().lower() for b in backends if str(b).strip()}
    if not tokens:
        return {"cpu"}
    if "all" in tokens:
        return {"cpu", "cuda", "vulkan"}
    valid = {"cpu", "cuda", "vulkan"}
    unknown = tokens - valid
    if unknown:
        raise ValueError(f"Unsupported llama.cpp backend(s): {sorted(unknown)}")
    return tokens


def ensure_llamacpp(
    force: bool = False,
    verify_only: bool = False,
    backends: Iterable[str] | str = ("cpu",),
) -> tuple[Path, Path]:
    """Locate or download official `llama.cpp` binaries and `convert_hf_to_gguf.py`.

    Returns `(llamacpp_bin_dir, convert_script_path)`.
    """
    backend_set = _normalize_backends(backends)
    manifest = load_manifest()["llamacpp"]
    tag = manifest["tag"]
    cache_lcpp = BENCHMARKS_DIR / "runtimes" / "llama-cpp"
    existing_dir = None if force else resolve_llamacpp_dir()

    bench_name = exe_name("llama-bench")
    quant_name = exe_name("llama-quantize")

    has_existing_bins = (
        existing_dir is not None
        and (existing_dir / quant_name).is_file()
        and (existing_dir / bench_name).is_file()
    )
    tag_ok = _tag_matches_or_override(existing_dir, tag, "GERU_LLAMACPP_DIR")

    if has_existing_bins and tag_ok:
        lcpp_dir = existing_dir
        print(f"[LLAMA.CPP] Using existing binaries ({tag}) in {display_repo_relative(lcpp_dir)}", flush=True)
    elif verify_only:
        if has_existing_bins and not tag_ok:
            got_tag = _read_llama_tag(existing_dir) or "untagged"
            raise FileNotFoundError(
                f"Stale llama.cpp binaries in {display_repo_relative(existing_dir)} "
                f"(found {got_tag}, expected {tag}). Run `pixi run setup`."
            )
        raise FileNotFoundError(
            f"Missing {bench_name}/{quant_name}. Run `pixi run setup` or set GERU_LLAMACPP_DIR."
        )
    else:
        asset_key = platform_asset_key()
        asset = manifest["assets"][asset_key]
        _download_verify_and_extract_archive(asset, tag, "[LLAMA.CPP]", cache_lcpp, force, wipe_dest=True)

        bench_found = _find_binary_recursive(cache_lcpp, bench_name)
        quant_found = _find_binary_recursive(cache_lcpp, quant_name)
        if bench_found is None or quant_found is None:
            raise FileNotFoundError(
                f"Extracted archive did not contain {bench_name} and {quant_name} under {cache_lcpp}"
            )
        lcpp_dir = bench_found.parent
        _ensure_executables_in_dir(lcpp_dir)
        _write_llama_tag(cache_lcpp, tag)
        if lcpp_dir != cache_lcpp:
            _write_llama_tag(lcpp_dir, tag)
        print(f"[LLAMA.CPP] Installed binaries ({tag}) in {display_repo_relative(lcpp_dir)}", flush=True)

    convert_candidates = [
        lcpp_dir / "convert_hf_to_gguf.py",
        cache_lcpp / "convert_hf_to_gguf.py",
    ]
    convert_script = next((p for p in convert_candidates if _converter_ready(p)), None)
    if convert_script is None or force:
        if verify_only:
            print(
                "[LLAMA.CPP] Note: complete converter tree (convert_hf_to_gguf.py + conversion/ + gguf-py/) "
                "not cached locally yet (will download automatically during `pixi run setup` / `prepare-models`).",
                flush=True,
            )
            convert_script = cache_lcpp / "convert_hf_to_gguf.py"
        else:
            src_info = manifest["source_archive"]
            src_archive = CACHE_DIR / "downloads" / src_info["filename"]
            need_download = (
                force
                or not src_archive.is_file()
                or src_archive.stat().st_size != int(src_info["size_bytes"])
                or sha256_file(src_archive) != src_info["sha256"]
            )
            if need_download:
                print(
                    f"[LLAMA.CPP] Downloading official converter source {tag} ({src_info['filename']})...",
                    flush=True,
                )
                download_url_to_file(src_info["url"], src_archive)
                got_size = src_archive.stat().st_size
                if got_size != int(src_info["size_bytes"]):
                    src_archive.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"Size mismatch on {src_info['filename']}: got {got_size}, expected {src_info['size_bytes']}"
                    )
                got_sha = sha256_file(src_archive)
                if got_sha != src_info["sha256"]:
                    src_archive.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"SHA-256 mismatch on {src_info['filename']}: got {got_sha}, expected {src_info['sha256']}"
                    )
                print(f"[LLAMA.CPP] Source archive SHA-256 verified ({got_sha[:16]}...).", flush=True)
            print(
                f"[LLAMA.CPP] Extracting convert_hf_to_gguf.py + conversion/ + gguf-py/ -> "
                f"{display_repo_relative(cache_lcpp)}...",
                flush=True,
            )
            convert_script = _extract_converter_tree(src_archive, cache_lcpp)

    if "vulkan" in backend_set:
        ensure_llamacpp_vulkan(force=force, verify_only=verify_only)
    if "cuda" in backend_set:
        ensure_llamacpp_cuda(force=force, verify_only=verify_only)

    return lcpp_dir, convert_script


def _vulkan_asset_key() -> str | None:
    plat = platform_asset_key()
    if plat == "win-x64":
        return "win-vulkan-x64"
    if plat == "linux-x64":
        return "linux-vulkan-x64"
    return None


def _cuda_asset_keys() -> tuple[str, str] | None:
    plat = platform_asset_key()
    if plat == "win-x64":
        return ("win-cuda-x64", "win-cuda-cudart-x64")
    if plat == "linux-x64":
        return ("linux-cuda-x64", "linux-cuda-cudart-x64")
    return None


def _cuda_libs_present(cuda_dir: Path, plat_key: str) -> bool:
    if plat_key == "win-x64":
        return (cuda_dir / "ggml-cuda.dll").is_file() and any(
            p.is_file() for p in cuda_dir.glob("cudart64_*.dll")
        )
    if plat_key == "linux-x64":
        return any(p.is_file() for p in cuda_dir.glob("libggml-cuda.so*")) and any(
            p.is_file() for p in cuda_dir.glob("libcudart.so*")
        )
    return False


def ensure_llamacpp_vulkan(force: bool = False, verify_only: bool = False) -> Path | None:
    """Locate or download official `llama.cpp` Vulkan binaries (`runtimes/llama-cpp-vulkan`)."""
    manifest = load_manifest()["llamacpp"]
    tag = manifest["tag"]
    vk_key = _vulkan_asset_key()
    asset = manifest.get("assets", {}).get(vk_key) if vk_key else None
    if asset is None:
        return None

    cache_vk = BENCHMARKS_DIR / "runtimes" / "llama-cpp-vulkan"
    existing_vk = None if force else resolve_llamacpp_vulkan_dir()
    bench_name = exe_name("llama-bench")

    has_existing = existing_vk is not None and (existing_vk / bench_name).is_file()
    tag_ok = _tag_matches_or_override(existing_vk, tag, "GERU_LLAMACPP_VULKAN_DIR")

    if has_existing and tag_ok:
        print(
            f"[LLAMA.CPP-VULKAN] Using existing binaries ({tag}) in {display_repo_relative(existing_vk)}",
            flush=True,
        )
        return existing_vk

    if verify_only:
        if has_existing and not tag_ok:
            got_tag = _read_llama_tag(existing_vk) or "untagged"
            raise FileNotFoundError(
                f"Stale Vulkan binaries in {display_repo_relative(existing_vk)} "
                f"(found {got_tag}, expected {tag}). Run `pixi run setup -- --backend vulkan`."
            )
        raise FileNotFoundError(
            f"Missing Vulkan {bench_name} in {display_repo_relative(cache_vk)}. "
            "Run `pixi run setup -- --backend vulkan`."
        )

    _download_verify_and_extract_archive(asset, tag, "[LLAMA.CPP-VULKAN]", cache_vk, force, wipe_dest=True)

    bench_found = _find_binary_recursive(cache_vk, bench_name)
    if bench_found is None:
        raise FileNotFoundError(
            f"Extracted Vulkan archive did not contain {bench_name} under {cache_vk}"
        )
    vk_dir = bench_found.parent
    _ensure_executables_in_dir(vk_dir)
    _write_llama_tag(cache_vk, tag)
    if vk_dir != cache_vk:
        _write_llama_tag(vk_dir, tag)
    print(f"[LLAMA.CPP-VULKAN] Installed binaries ({tag}) in {display_repo_relative(vk_dir)}", flush=True)
    return vk_dir


def ensure_llamacpp_cuda(force: bool = False, verify_only: bool = False) -> Path | None:
    """Locate or download official `llama.cpp` CUDA binaries (`runtimes/llama-cpp-cuda`)."""
    manifest = load_manifest()["llamacpp"]
    tag = manifest["tag"]
    plat_key = platform_asset_key()
    keys = _cuda_asset_keys()
    if keys is None:
        return None
    assets = manifest.get("assets", {})
    cuda_asset = assets.get(keys[0])
    cudart_asset = assets.get(keys[1])
    if cuda_asset is None or cudart_asset is None:
        return None

    cache_cuda = BENCHMARKS_DIR / "runtimes" / "llama-cpp-cuda"
    existing_cuda = None if force else resolve_llamacpp_cuda_dir()
    bench_name = exe_name("llama-bench")

    has_existing = (
        existing_cuda is not None
        and (existing_cuda / bench_name).is_file()
        and _cuda_libs_present(existing_cuda, plat_key)
    )
    tag_ok = _tag_matches_or_override(existing_cuda, tag, "GERU_LLAMACPP_CUDA_DIR")

    if has_existing and tag_ok:
        print(
            f"[LLAMA.CPP-CUDA] Using existing binaries ({tag}) in {display_repo_relative(existing_cuda)}",
            flush=True,
        )
        return existing_cuda

    if verify_only:
        if has_existing and not tag_ok:
            got_tag = _read_llama_tag(existing_cuda) or "untagged"
            raise FileNotFoundError(
                f"Stale CUDA binaries in {display_repo_relative(existing_cuda)} "
                f"(found {got_tag}, expected {tag}). Run `pixi run setup -- --backend cuda`."
            )
        expected_libs = "ggml-cuda.dll/cudart64_*.dll" if plat_key == "win-x64" else "libggml-cuda.so*/libcudart.so*"
        raise FileNotFoundError(
            f"Missing CUDA {bench_name}/{expected_libs} in "
            f"{display_repo_relative(cache_cuda)}. Run `pixi run setup -- --backend cuda`."
        )

    _download_verify_and_extract_archive(cuda_asset, tag, "[LLAMA.CPP-CUDA]", cache_cuda, force, wipe_dest=True)
    _download_verify_and_extract_archive(cudart_asset, tag, "[LLAMA.CPP-CUDA]", cache_cuda, force, wipe_dest=False)

    bench_found = _find_binary_recursive(cache_cuda, bench_name)
    if bench_found is None:
        raise FileNotFoundError(
            f"Extracted CUDA archives did not contain {bench_name} under {cache_cuda}"
        )
    cuda_dir = bench_found.parent
    if not _cuda_libs_present(cuda_dir, plat_key):
        expected_libs = "ggml-cuda.dll or cudart64_*.dll" if plat_key == "win-x64" else "libggml-cuda.so* or libcudart.so*"
        raise FileNotFoundError(
            f"Extracted CUDA archives missing {expected_libs} in {cuda_dir}"
        )
    _ensure_executables_in_dir(cuda_dir)
    _write_llama_tag(cache_cuda, tag)
    if cuda_dir != cache_cuda:
        _write_llama_tag(cuda_dir, tag)
    print(f"[LLAMA.CPP-CUDA] Installed binaries ({tag}) in {display_repo_relative(cuda_dir)}", flush=True)
    return cuda_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Provision official llama.cpp binaries and converter script.")
    parser.add_argument(
        "--backend",
        choices=["cpu", "cuda", "vulkan", "all"],
        default="cpu",
        help="Target llama.cpp runtime backend(s) to provision/verify (default: cpu).",
    )
    parser.add_argument("--force", action="store_true", help="Re-download official llama.cpp release archive.")
    parser.add_argument("--verify-only", action="store_true", help="Verify existing binaries without downloading.")
    args = parser.parse_args()

    lcpp_dir: Path | None = None
    convert_script: Path | None = None
    vk_dir: Path | None = None
    cuda_dir: Path | None = None

    if args.backend in ("cpu", "all"):
        backends = ("cpu", "cuda", "vulkan") if args.backend == "all" else ("cpu",)
        lcpp_dir, convert_script = ensure_llamacpp(
            force=args.force,
            verify_only=args.verify_only,
            backends=backends,
        )
    elif args.backend == "vulkan":
        vk_dir = ensure_llamacpp_vulkan(force=args.force, verify_only=args.verify_only)
    elif args.backend == "cuda":
        cuda_dir = ensure_llamacpp_cuda(force=args.force, verify_only=args.verify_only)

    if lcpp_dir is not None:
        print(f"[OK] llama.cpp dir        : {display_repo_relative(lcpp_dir)}", flush=True)
    if args.backend in ("vulkan", "all"):
        vk_dir = vk_dir or resolve_llamacpp_vulkan_dir()
        if vk_dir is not None:
            print(f"[OK] llama.cpp vulkan dir : {display_repo_relative(vk_dir)}", flush=True)
        elif args.backend == "vulkan":
            print("[SKIP] No Vulkan release asset configured for this platform.", flush=True)
    if args.backend in ("cuda", "all"):
        cuda_dir = cuda_dir or resolve_llamacpp_cuda_dir()
        if cuda_dir is not None:
            print(f"[OK] llama.cpp cuda dir   : {display_repo_relative(cuda_dir)}", flush=True)
        elif args.backend == "cuda":
            print("[SKIP] No CUDA release asset configured for this platform.", flush=True)
    if convert_script is not None:
        print(f"[OK] converter            : {display_repo_relative(convert_script)}", flush=True)


if __name__ == "__main__":
    main()
