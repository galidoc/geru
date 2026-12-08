"""Download and cryptographically verify (SHA-256) pinned MTEB / BEIR benchmark datasets."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from common import (
    display_repo_relative,
    load_manifest,
    resolve_datasets_dir,
    sha256_file,
)


def _normalize_lf_in_place(path: Path) -> None:
    """Normalize CRLF line endings to LF so exported JSONL matches pinned cross-platform SHA-256."""
    raw = path.read_bytes()
    if b"\r\n" in raw:
        path.write_bytes(raw.replace(b"\r\n", b"\n"))


def ensure_datasets(
    data_dir: Path | None = None,
    verify_only: bool = False,
    force: bool = False,
) -> Path:
    """Download missing MTEB/BEIR JSONL splits and verify pinned byte size and SHA-256 digests."""
    target_dir = Path(data_dir) if data_dir is not None else resolve_datasets_dir()
    datasets_spec = load_manifest().get("datasets", {})
    if not datasets_spec:
        raise KeyError("`datasets` section is missing or empty in benchmarks/manifests/models.json")

    print(
        f"\n=== MTEB / BEIR Benchmark Datasets ({len(datasets_spec)} splits -> {display_repo_relative(target_dir)}) ===",
        flush=True,
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    for key, entry in datasets_spec.items():
        filename = entry["filename"]
        exp_size = int(entry["size_bytes"])
        exp_sha = entry["sha256"]
        hf_repo = entry["hf_repo"]
        hf_config = entry.get("hf_config")
        split = entry["split"]
        dest = target_dir / filename

        needs_download = force or not dest.is_file() or dest.stat().st_size != exp_size
        if needs_download:
            if verify_only:
                raise FileNotFoundError(
                    f"Missing or size-mismatched dataset file {display_repo_relative(dest)} (expected {exp_size} bytes). "
                    "Run `pixi run prepare-datasets`."
                )

            from datasets import load_dataset

            cfg_label = f" config={hf_config}" if hf_config else ""
            print(f"  [FETCH] {key}: {hf_repo}{cfg_label} (split={split}) -> {filename}...", flush=True)
            t0 = time.perf_counter()
            ds = (
                load_dataset(hf_repo, hf_config, split=split)
                if hf_config is not None
                else load_dataset(hf_repo, split=split)
            )
            tmp = dest.with_suffix(dest.suffix + ".part")
            ds.to_json(str(tmp), orient="records", lines=True, force_ascii=False)
            _normalize_lf_in_place(tmp)
            tmp.replace(dest)
            dt = time.perf_counter() - t0
            actual_size = dest.stat().st_size
            if actual_size != exp_size:
                raise RuntimeError(
                    f"Dataset size mismatch for {display_repo_relative(dest)}: got {actual_size}, expected {exp_size}"
                )
            print(f"  [DONE]  {filename} ({actual_size / 1024.0:.1f} KiB) in {dt:.1f}s", flush=True)

        actual_sha = sha256_file(dest)
        if actual_sha != exp_sha:
            raise RuntimeError(
                f"SHA-256 mismatch on dataset {display_repo_relative(dest)}: got {actual_sha}, expected {exp_sha}"
            )

    print(
        f"  [SHA-256 OK] All {len(datasets_spec)} dataset files verified in {display_repo_relative(target_dir)}",
        flush=True,
    )
    return target_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and SHA-256 verify pinned MTEB STSBenchmark & BEIR SciFact datasets."
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify local dataset files without downloading; exit non-zero if missing or mismatched.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download of all dataset splits even if present locally.",
    )
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        default=None,
        help="Override target directory (defaults to benchmarks/datasets_raw).",
    )
    args = parser.parse_args()
    ensure_datasets(data_dir=args.datasets_dir, verify_only=args.verify_only, force=args.force)


if __name__ == "__main__":
    main()
