#!/usr/bin/env python3
"""Portable release build helper with host-path remapping and binary hygiene verification."""

from __future__ import annotations

import argparse
import getpass
import os
import platform
import shutil
import struct
import subprocess
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_C_ABI_SYMBOLS = [
    "geru_version",
    "geru_error_message",
    "geru_last_error_message",
    "geru_compute_rerank_score",
    "geru_cosine_similarity",
    "geru_hamming_similarity",
    "geru_hamming_distance",
    "geru_dot_similarity_int8",
    "geru_open_options_default",
    "geru_engine_open",
    "geru_engine_active_backend",
    "geru_engine_get_gpu_memory_stats",
    "geru_engine_embed",
    "geru_engine_rerank",
    "geru_engine_free",
]


def detect_host_triple() -> str:
    """Best-effort rustc host triple detection."""
    try:
        res = subprocess.run(
            ["rustc", "-vV"],
            check=True,
            capture_output=True,
            text=True,
        )
        for line in res.stdout.splitlines():
            if line.startswith("host:"):
                return line.split(":", 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    machine = platform.machine().lower()
    if sys.platform == "win32":
        return "x86_64-pc-windows-msvc" if "64" in machine or "amd64" in machine else "i686-pc-windows-msvc"
    if sys.platform == "darwin":
        return "aarch64-apple-darwin" if "arm" in machine or "aarch64" in machine else "x86_64-apple-darwin"
    return "aarch64-unknown-linux-gnu" if "aarch64" in machine else "x86_64-unknown-linux-gnu"


def load_config_rustflags(host_triple: str) -> list[str]:
    """Reads matching `[target.'...'] rustflags` from `.cargo/config.toml`."""
    cfg_path = REPO_ROOT / ".cargo" / "config.toml"
    if not cfg_path.is_file():
        return []
    with cfg_path.open("rb") as fh:
        data = tomllib.load(fh)
    targets = data.get("target", {})
    if not isinstance(targets, dict):
        return []

    is_x86_64 = host_triple.startswith("x86_64-")
    is_msvc = host_triple.endswith("-msvc")

    flags: list[str] = []
    for key, val in targets.items():
        if not isinstance(val, dict):
            continue
        raw_flags = val.get("rustflags")
        if not isinstance(raw_flags, list):
            continue
        matched = False
        if key == host_triple:
            matched = True
        elif 'target_arch = "x86_64"' in key and is_x86_64:
            if 'not(target_env = "msvc")' in key:
                matched = not is_msvc
            elif 'target_env = "msvc"' in key:
                matched = is_msvc
            else:
                matched = True
        if matched:
            flags.extend(str(f) for f in raw_flags)
    return flags


def build_remap_flags() -> list[str]:
    """Constructs deterministic `--remap-path-prefix` flags for host paths."""
    mappings: list[tuple[Path, str]] = []

    home = Path.home()
    mappings.append((home, "/user"))

    for env_key in ("USERPROFILE", "HOME"):
        val = os.environ.get(env_key, "").strip()
        if val:
            mappings.append((Path(val), "/user"))

    cargo_home = os.environ.get("CARGO_HOME", "").strip()
    mappings.append((Path(cargo_home) if cargo_home else home / ".cargo", "/cargo"))

    rustup_home = os.environ.get("RUSTUP_HOME", "").strip()
    mappings.append((Path(rustup_home) if rustup_home else home / ".rustup", "/rustup"))

    mappings.append((REPO_ROOT, "/geru"))

    seen: set[str] = set()
    flags: list[str] = []
    for src_path, dst_prefix in mappings:
        resolved = src_path.resolve()
        variants = [str(resolved), resolved.as_posix()]
        if sys.platform == "win32":
            # Also handle lowercase drive letters emitted by some tools/crates.
            for v in list(variants):
                if len(v) >= 2 and v[1] == ":" and v[0].isalpha():
                    variants.append(v[0].lower() + v[1:])
        for v in variants:
            if v in seen:
                continue
            seen.add(v)
            flags.extend(["--remap-path-prefix", f"{v}={dst_prefix}"])
    return flags


def read_pe_exports(dll_path: Path) -> set[str]:
    """Parses exported symbol names from a Windows PE32/PE32+ DLL."""
    data = dll_path.read_bytes()
    n = len(data)
    if n < 0x40 or data[:2] != b"MZ":
        raise RuntimeError(f"Not a valid PE binary: {dll_path}")
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if pe_off + 24 > n or data[pe_off : pe_off + 4] != b"PE\x00\x00":
        raise RuntimeError(f"Invalid PE signature in: {dll_path}")

    coff_off = pe_off + 4
    num_sections = struct.unpack_from("<H", data, coff_off + 2)[0]
    opt_size = struct.unpack_from("<H", data, coff_off + 16)[0]
    opt_off = coff_off + 20
    if opt_off + 2 > n or opt_off + opt_size > n:
        raise RuntimeError(f"Truncated PE optional header in: {dll_path}")
    magic = struct.unpack_from("<H", data, opt_off)[0]
    if magic == 0x20B:  # PE32+
        export_dir_off = opt_off + 112
    elif magic == 0x10B:  # PE32
        export_dir_off = opt_off + 96
    else:
        raise RuntimeError(f"Unsupported PE optional header magic 0x{magic:x} in {dll_path}")

    if export_dir_off + 8 > opt_off + opt_size:
        raise RuntimeError(f"Export directory outside PE optional header in: {dll_path}")
    export_rva, export_size = struct.unpack_from("<II", data, export_dir_off)
    if export_rva == 0 or export_size == 0:
        return set()

    sec_table_off = opt_off + opt_size
    if sec_table_off + num_sections * 40 > n:
        raise RuntimeError(f"Truncated PE section table in: {dll_path}")
    sections: list[tuple[int, int, int]] = []
    for idx in range(num_sections):
        s_off = sec_table_off + idx * 40
        _v_size, v_addr, raw_size, raw_ptr = struct.unpack_from("<IIII", data, s_off + 8)
        sections.append((v_addr, raw_ptr, raw_size))

    def rva_to_off(rva: int, min_bytes: int = 1) -> int:
        for v_addr, raw_ptr, raw_size in sections:
            if v_addr <= rva and (rva - v_addr) < raw_size:
                rel = rva - v_addr
                off = raw_ptr + rel
                if rel + min_bytes > raw_size or off + min_bytes > n:
                    raise RuntimeError(
                        f"RVA 0x{rva:x} (+{min_bytes} B) exceeds PE section/file bounds in {dll_path}"
                    )
                return off
        raise RuntimeError(f"RVA 0x{rva:x} outside PE sections in {dll_path}")

    exp_file_off = rva_to_off(export_rva, 40)
    num_names = struct.unpack_from("<I", data, exp_file_off + 24)[0]
    addr_of_names_rva = struct.unpack_from("<I", data, exp_file_off + 32)[0]
    names_off = rva_to_off(addr_of_names_rva, num_names * 4)

    exports: set[str] = set()
    for idx in range(num_names):
        name_rva = struct.unpack_from("<I", data, names_off + idx * 4)[0]
        name_off = rva_to_off(name_rva, 1)
        try:
            end = data.index(b"\x00", name_off)
        except ValueError as exc:
            raise RuntimeError(f"Unterminated PE export name at 0x{name_off:x} in {dll_path}") from exc
        exports.add(data[name_off:end].decode("utf-8", errors="replace"))
    return exports


def verify_exports(lib_path: Path) -> None:
    """Asserts that all public `geru_*` C-ABI functions remain exported."""
    if sys.platform == "win32":
        exports = read_pe_exports(lib_path)
    else:
        nm_bin = shutil.which("nm")
        if not nm_bin:
            raise RuntimeError("`nm` not found in PATH to inspect shared library exports")
        args = [nm_bin, "-gU" if sys.platform == "darwin" else "-D", "--defined-only", str(lib_path)]
        if sys.platform == "darwin":
            args = [nm_bin, "-gU", str(lib_path)]
        res = subprocess.run(args, check=True, capture_output=True, text=True)
        exports = set()
        for line in res.stdout.splitlines():
            parts = line.split()
            if parts:
                sym = parts[-1]
                if sys.platform == "darwin" and sym.startswith("_"):
                    sym = sym[1:]
                exports.add(sym)

    missing = [sym for sym in EXPECTED_C_ABI_SYMBOLS if sym not in exports]
    if missing:
        raise RuntimeError(f"{lib_path.name} missing C-ABI exports: {missing}")
    print(f"[ABI OK] {lib_path.name}: {len(EXPECTED_C_ABI_SYMBOLS)}/{len(EXPECTED_C_ABI_SYMBOLS)} geru_* exports present")


def verify_no_path_leaks(artifacts: list[Path]) -> None:
    """Asserts release binaries contain no workstation paths or OS usernames."""
    forbidden_text: list[str] = [
        "C:" + "\\" + "Users" + "\\",
        "c:" + "\\" + "Users" + "\\",
        "C:/" + "Users/",
        "c:/" + "Users/",
        "/Users/",
        "/home/",
    ]
    path_candidates: list[Path] = [REPO_ROOT]
    for env_key in ("CARGO_HOME", "RUSTUP_HOME", "USERPROFILE", "HOME"):
        val = os.environ.get(env_key, "").strip()
        if val:
            path_candidates.append(Path(val))
    for cand in path_candidates:
        resolved = cand.resolve()
        for raw_s in (str(cand), cand.as_posix(), str(resolved), resolved.as_posix()):
            if len(raw_s) < 3:
                continue
            forbidden_text.append(raw_s)
            if len(raw_s) >= 2 and raw_s[1] == ":" and raw_s[0].isalpha():
                forbidden_text.append(raw_s[0].lower() + raw_s[1:])
                forbidden_text.append(raw_s[0].upper() + raw_s[1:])
    user = getpass.getuser().strip()
    if len(user) >= 3:
        forbidden_text.extend(
            [
                f"\\{user}\\",
                f"/{user}/",
                f"\\{user.lower()}\\",
                f"/{user.lower()}/",
            ]
        )

    needles: list[tuple[str, bytes]] = []
    seen_bytes: set[bytes] = set()
    for text in forbidden_text:
        if not text:
            continue
        for enc in ("utf-8", "utf-16le"):
            raw = text.encode(enc)
            if raw not in seen_bytes:
                seen_bytes.add(raw)
                needles.append((f"{text} ({enc})", raw))

    for art in artifacts:
        if not art.is_file():
            raise RuntimeError(f"Expected release artifact missing: {art}")
        blob = art.read_bytes()
        for label, raw in needles:
            idx = blob.find(raw)
            if idx != -1:
                snippet = blob[max(0, idx - 16) : min(len(blob), idx + len(raw) + 48)]
                raise RuntimeError(
                    f"Host path leak detected in {art.name}: matched {label!r} around {snippet!r}"
                )
        print(f"[CLEAN] {art.name} ({art.stat().st_size} B): zero host-path or username leaks")


def target_release_artifacts() -> tuple[list[Path], Path]:
    rel_dir = REPO_ROOT / "target" / "release"
    if sys.platform == "win32":
        dll = rel_dir / "geru_rt.dll"
        return [rel_dir / "geru.exe", dll, rel_dir / "geru-pack.exe"], dll
    if sys.platform == "darwin":
        dylib = rel_dir / "libgeru_rt.dylib"
        return [rel_dir / "geru", dylib, rel_dir / "geru-pack"], dylib
    so = rel_dir / "libgeru_rt.so"
    return [rel_dir / "geru", so, rel_dir / "geru-pack"], so


def collect_detached_symbols(artifacts: list[Path]) -> None:
    """Collects detached debug symbol files into target/release/symbols/."""
    rel_dir = REPO_ROOT / "target" / "release"
    sym_dir = rel_dir / "symbols"
    sym_dir.mkdir(parents=True, exist_ok=True)

    if sys.platform == "win32":
        pdb_specs = [
            ("geru.pdb", ["geru.pdb"]),
            ("geru_rt.pdb", ["geru_rt.pdb"]),
            ("geru-pack.pdb", ["geru-pack.pdb", "geru_pack.pdb"]),
        ]
        copied = 0
        for dst_name, candidates in pdb_specs:
            src = next((rel_dir / c for c in candidates if (rel_dir / c).is_file()), None)
            if src is None:
                raise RuntimeError(f"Expected MSVC PDB missing for --emit-symbols: {candidates}")
            dst = sym_dir / dst_name
            shutil.copy2(src, dst)
            copied += 1
            print(f"[SYMBOLS] Copied {src.name} -> target/release/symbols/{dst_name} ({dst.stat().st_size} B)")
        if copied == 0:
            raise RuntimeError("No PDB symbol files collected")
        return

    if sys.platform.startswith("linux"):
        objcopy_bin = shutil.which("objcopy")
        if not objcopy_bin:
            raise RuntimeError(
                "`--emit-symbols` on Linux requires `objcopy` in PATH to extract detached `.debug` symbols "
                "and strip distributed binaries"
            )
        for art in artifacts:
            if not art.is_file():
                raise RuntimeError(f"Expected release artifact missing: {art}")
            dbg_name = f"{art.name}.debug"
            dbg_path = sym_dir / dbg_name
            subprocess.run([objcopy_bin, "--only-keep-debug", str(art), str(dbg_path)], check=True)
            subprocess.run([objcopy_bin, "--strip-debug", str(art)], check=True)
            subprocess.run(
                [objcopy_bin, f"--add-gnu-debuglink={dbg_name}", str(art)],
                cwd=sym_dir,
                check=True,
            )
            print(f"[SYMBOLS] Extracted target/release/symbols/{dbg_name} and stripped {art.name}")
        return

    print(f"[SYMBOLS] Detached symbol extraction not required/configured for platform={sys.platform}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build path-remapped release binaries and verify path hygiene + C-ABI exports."
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Skip Cargo build and verify existing target/release artifacts.",
    )
    parser.add_argument(
        "--emit-symbols",
        action="store_true",
        help="Emit detached debug symbols into target/release/symbols/ via env overrides.",
    )
    args = parser.parse_args()

    if not args.check_only:
        if args.emit_symbols and sys.platform.startswith("linux") and not shutil.which("objcopy"):
            raise RuntimeError(
                "`--emit-symbols` on Linux requires `objcopy` in PATH to extract detached `.debug` symbols "
                "and strip distributed binaries"
            )
        host_triple = detect_host_triple()
        rustflags = load_config_rustflags(host_triple) + build_remap_flags()
        env = os.environ.copy()
        env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(rustflags)
        env.pop("RUSTFLAGS", None)
        if args.emit_symbols:
            env["CARGO_PROFILE_RELEASE_DEBUG"] = "line-tables-only"
            env["CARGO_PROFILE_RELEASE_STRIP"] = "none"

        cmd = [
            "cargo",
            "build",
            "--release",
            "-p",
            "geru",
            "-p",
            "geru-pack",
            "--bin",
            "geru",
            "--lib",
            "--bin",
            "geru-pack",
        ]
        print(f"[BUILD] {' '.join(cmd)} (host={host_triple}, {len(rustflags)} rustflag tokens, emit_symbols={args.emit_symbols})")
        subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)

    artifacts, shared_lib = target_release_artifacts()
    if args.emit_symbols and not args.check_only:
        collect_detached_symbols(artifacts)
    verify_no_path_leaks(artifacts)
    verify_exports(shared_lib)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
