"""Download & SHA-256 verify HF Safetensors, convert `.geru` via `geru-pack`, and quantize `Q8_0.gguf`."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import struct
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from common import (
    display_repo_relative,
    download_url_to_file,
    ensure_release_binaries,
    exe_name,
    load_manifest,
    release_bin,
    resolve_hf_model_dir,
    resolve_models_dir,
    sha256_file,
)
from provision_llamacpp import ensure_llamacpp


def _fsync_file(path: Path) -> None:
    """Flush OS dirty pages for `path` to durable storage."""
    mode = "r+b" if os.name == "nt" else "rb"
    with open(path, mode) as f:
        os.fsync(f.fileno())


def _pack_meta_path(geru_path: Path) -> Path:
    return geru_path.with_name(f"{geru_path.name}.pack_meta.json")


def _verify_gguf_q8_header(path: Path) -> None:
    rel = display_repo_relative(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing GGUF file: {rel}")
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF magic {magic!r} in {rel}")
        version = struct.unpack("<I", f.read(4))[0]
        if version < 2 or version > 3:
            raise ValueError(f"Unsupported GGUF version {version} in {rel}")


def ensure_hf_checkpoint(model_key: str, spec: dict, models_dir: Path, verify_only: bool, force: bool) -> Path:
    """Download missing files and verify pinned SHA-256 digests for `spec`."""
    hf_dir = resolve_hf_model_dir(spec["hf_subdir"], models_dir=models_dir)
    repo_id = spec["repo_id"]
    commit_sha = spec["commit_sha"]
    print(f"\n=== [{model_key}] HF Safetensors ({repo_id} @ {commit_sha[:12]}) ===", flush=True)

    for entry in spec["files"]:
        rel = entry["path"]
        exp_size = entry["size_bytes"]
        exp_sha = entry["sha256"]
        dest = hf_dir / rel

        needs_download = force or not dest.is_file() or dest.stat().st_size != exp_size
        if needs_download:
            if verify_only:
                raise FileNotFoundError(
                    f"Missing or size-mismatched HF file {display_repo_relative(dest)} (expected {exp_size} bytes). "
                    f"Run `pixi run prepare-models --only {model_key}`."
                )
            url = f"https://huggingface.co/{repo_id}/resolve/{commit_sha}/{rel}"
            print(f"  [FETCH] {rel} ({exp_size / (1024 * 1024):.2f} MiB)...", flush=True)
            t0 = time.perf_counter()
            download_url_to_file(url, dest)
            dt = time.perf_counter() - t0
            actual_size = dest.stat().st_size
            if actual_size != exp_size:
                raise RuntimeError(f"Size mismatch for {rel}: got {actual_size}, expected {exp_size}")
            print(f"  [DONE]  {rel} in {dt:.1f}s", flush=True)

        actual_sha = sha256_file(dest)
        if actual_sha != exp_sha:
            raise RuntimeError(
                f"SHA-256 mismatch on {display_repo_relative(dest)}: got {actual_sha}, expected {exp_sha}"
            )
    print(
        f"  [SHA-256 OK] All {len(spec['files'])} upstream files verified in {display_repo_relative(hf_dir)}",
        flush=True,
    )
    return hf_dir


def ensure_geru_container(
    model_key: str,
    spec: dict,
    hf_dir: Path,
    models_dir: Path,
    verify_only: bool,
    force: bool,
    geru_pack_flags: str = "",
) -> Path:
    """Convert and/or verify standalone `.geru` container using `geru-pack`."""
    geru_path = models_dir / spec["geru_filename"]
    meta_path = _pack_meta_path(geru_path)
    geru_pack = release_bin("geru-pack")
    parsed_flags = shlex.split(geru_pack_flags)
    commit_sha = spec["commit_sha"]

    need_repack = force or not geru_path.is_file()
    repack_reason = ""
    if not need_repack:
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                meta = {}
            if meta.get("hf_commit_sha") != commit_sha:
                need_repack = True
                repack_reason = "hf_commit_sha changed"
            elif meta.get("pack_flags") != geru_pack_flags:
                need_repack = True
                repack_reason = f"pack_flags changed ({meta.get('pack_flags')!r} -> {geru_pack_flags!r})"
            elif meta.get("geru_sha256") != sha256_file(geru_path):
                need_repack = True
                repack_reason = "geru_sha256 mismatch"
        elif geru_pack_flags != "":
            need_repack = True
            repack_reason = f"missing pack_meta.json for non-default flags ({geru_pack_flags!r})"

    if need_repack:
        if verify_only:
            detail = f" ({repack_reason})" if repack_reason else ""
            raise FileNotFoundError(
                f"Missing or stale standalone container {display_repo_relative(geru_path)}{detail}. "
                f"Run `pixi run prepare-models --only {model_key}`."
            )
        models_dir.mkdir(parents=True, exist_ok=True)
        use_force = force or geru_path.is_file()
        cmd = [str(geru_pack), "convert", str(hf_dir), "-o", str(geru_path), *parsed_flags]
        if use_force and "--force" not in parsed_flags:
            cmd.append("--force")
        extra = f" {' '.join(parsed_flags)}" if parsed_flags else ""
        reason_tag = f" [{repack_reason}]" if repack_reason else ""
        print(
            f"  [GERU-PACK] convert {display_repo_relative(hf_dir)} -o {display_repo_relative(geru_path)}"
            + extra
            + (" --force" if (use_force and "--force" not in parsed_flags) else "")
            + reason_tag,
            flush=True,
        )
        subprocess.run(cmd, check=True)
        _fsync_file(geru_path)

    verify_cmd = [str(geru_pack), "verify", str(geru_path), "--source", str(hf_dir)]
    print(
        f"  [VERIFY]    verify {display_repo_relative(geru_path)} --source {display_repo_relative(hf_dir)}",
        flush=True,
    )
    subprocess.run(verify_cmd, check=True)

    if not verify_only and (need_repack or not meta_path.is_file()):
        meta_payload = {
            "hf_commit_sha": commit_sha,
            "geru_sha256": sha256_file(geru_path),
            "pack_flags": geru_pack_flags,
        }
        meta_path.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")
        _fsync_file(meta_path)

    return geru_path


def _runtime_lib_env(lib_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    lib_str = str(lib_dir)
    if sys.platform.startswith("linux"):
        var = "LD_LIBRARY_PATH"
    elif sys.platform == "darwin":
        var = "DYLD_LIBRARY_PATH"
    else:
        var = "PATH"
    cur = env.get(var, "")
    env[var] = f"{lib_str}{os.pathsep}{cur}" if cur else lib_str
    return env


def ensure_q8_gguf(
    model_key: str,
    spec: dict,
    hf_dir: Path,
    models_dir: Path,
    lcpp_dir: Path,
    convert_script: Path,
    verify_only: bool,
    force: bool,
    keep_bf16: bool,
) -> Path:
    """Convert HF Safetensors -> official BF16.gguf -> Q8_0.gguf via `llama.cpp`."""
    q8_path = models_dir / spec["q8_0_gguf_filename"]
    bf16_path = models_dir / spec["bf16_gguf_filename"]

    if force or not q8_path.is_file():
        if verify_only:
            raise FileNotFoundError(
                f"Missing Q8_0 GGUF reference {display_repo_relative(q8_path)}. "
                f"Run `pixi run prepare-models --only {model_key}`."
            )
        models_dir.mkdir(parents=True, exist_ok=True)
        created_bf16 = False
        if force or not bf16_path.is_file():
            conv_env = os.environ.copy()
            gguf_py_dir = convert_script.parent / "gguf-py"
            if gguf_py_dir.is_dir():
                cur_pp = conv_env.get("PYTHONPATH", "")
                conv_env["PYTHONPATH"] = f"{gguf_py_dir}{os.pathsep}{cur_pp}" if cur_pp else str(gguf_py_dir)
            conv_cmd = [
                sys.executable,
                str(convert_script),
                str(hf_dir),
                "--outfile",
                str(bf16_path),
                "--outtype",
                "bf16",
            ]
            print(
                f"  [GGUF-BF16] convert {display_repo_relative(hf_dir)} -> {display_repo_relative(bf16_path)}",
                flush=True,
            )
            subprocess.run(conv_cmd, env=conv_env, check=True)
            if keep_bf16:
                _fsync_file(bf16_path)
            created_bf16 = True

        quant_bin = lcpp_dir / exe_name("llama-quantize")
        quant_cmd = [str(quant_bin), str(bf16_path), str(q8_path), "Q8_0"]
        print(
            f"  [GGUF-Q8_0] llama-quantize {display_repo_relative(bf16_path)} {display_repo_relative(q8_path)} Q8_0",
            flush=True,
        )
        subprocess.run(quant_cmd, env=_runtime_lib_env(lcpp_dir), check=True)
        _fsync_file(q8_path)

        if created_bf16 and not keep_bf16:
            bf16_path.unlink(missing_ok=True)

    _verify_gguf_q8_header(q8_path)
    size_mib = q8_path.stat().st_size / (1024 * 1024)
    print(f"  [Q8_0 GGUF OK] {display_repo_relative(q8_path)} ({size_mib:.1f} MiB)", flush=True)
    return q8_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download/verify HF Safetensors, pack `.geru`, and quantize `Q8_0.gguf`."
    )
    parser.add_argument(
        "--only",
        choices=["harrier", "qwen3_4b", "qwen3_8b", "all"],
        default="all",
        help="Target model subset (default: all).",
    )
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing files.")
    parser.add_argument("--force", action="store_true", help="Force re-download / re-conversion.")
    parser.add_argument("--keep-bf16", action="store_true", help="Retain intermediate BF16.gguf files.")
    parser.add_argument(
        "--geru-pack-flags",
        default="",
        help="Optional extra flags passed verbatim to `geru-pack convert` and stamped into `.pack_meta.json`.",
    )
    args = parser.parse_args()

    ensure_release_binaries(["geru-pack"])
    lcpp_dir, convert_script = ensure_llamacpp(verify_only=args.verify_only, backends=("cpu",))
    models_dir = resolve_models_dir()
    manifest = load_manifest()["models"]
    targets = list(manifest.keys()) if args.only == "all" else [args.only]

    print(f"[MODELS DIR] {display_repo_relative(models_dir)}", flush=True)
    for key in targets:
        spec = manifest[key]
        hf_dir = ensure_hf_checkpoint(key, spec, models_dir, args.verify_only, args.force)
        ensure_geru_container(
            key,
            spec,
            hf_dir,
            models_dir,
            args.verify_only,
            args.force,
            geru_pack_flags=args.geru_pack_flags,
        )
        ensure_q8_gguf(
            key,
            spec,
            hf_dir,
            models_dir,
            lcpp_dir,
            convert_script,
            args.verify_only,
            args.force,
            args.keep_bf16,
        )

    print("\n[ALL MODEL ARTIFACTS VERIFIED/PREPARED SUCCESSFULLY]", flush=True)


if __name__ == "__main__":
    main()
