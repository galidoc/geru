"""End-to-end dataset/model provenance, Golden Oracle parity, and structured benchmark orchestrator."""

from __future__ import annotations

import argparse
import subprocess
import sys

from pathlib import Path

import psutil

from common import (
    REPO_ROOT,
    child_env,
    display_repo_relative,
    ensure_release_binaries,
    load_manifest,
    load_suites_manifest,
    release_bin,
    resolve_datasets_dir,
    resolve_models_dir,
    resolve_oracle_dir,
)
from generate_oracle import generate_for_model, oracle_is_valid
from prepare_datasets import ensure_datasets
from prepare_models import ensure_geru_container, ensure_hf_checkpoint, ensure_q8_gguf
from provision_llamacpp import ensure_llamacpp


def _run_cmd(cmd: list[str], env: dict[str, str]) -> None:
    shown = [display_repo_relative(Path(cmd[0])), *cmd[1:]]
    print(f"\n[EXEC] {' '.join(shown)}", flush=True)
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)


def _host_total_ram_mib() -> int:
    return int(psutil.virtual_memory().total // (1024 * 1024))


def _filter_targets_by_ram(
    targets: list[str],
    capabilities: dict[str, dict],
    force: bool,
) -> list[str]:
    host_ram_mib = _host_total_ram_mib()
    kept: list[str] = []
    for key in targets:
        req_mib = int(capabilities.get(key, {}).get("min_host_ram_mib", 0))
        if req_mib > 0 and host_ram_mib < req_mib and not force:
            print(
                f"[CAPABILITY GUARD] Skipping '{key}': host RAM {host_ram_mib} MiB < "
                f"required {req_mib} MiB (pass --force to override).",
                flush=True,
            )
            continue
        kept.append(key)
    return kept


def _build_bench_cmd(
    *,
    mode: str,
    study: str | None,
    runtimes: list[str],
    geru_path: str,
    q8_gguf_path: str,
    lcpp_dir: str,
    max_vram_mb: str | None,
    max_ram_mb: str | None,
    stream_slots: int,
    tokens: str,
    warmup: int,
    reps: int,
    threads: int | None,
    cooldown: int | None,
    stage_profile: bool,
    no_telemetry: bool,
    no_evict_os_cache: bool,
) -> list[str]:
    cmd = [
        str(release_bin("geru-benchmark")),
        "--mode",
        mode,
        "--runtimes",
        ",".join(runtimes),
        "--model",
        geru_path,
    ]
    if mode == "ablation":
        cmd.extend(["--study", study or "all"])
    if "llamacpp" in runtimes or mode == "ablation":
        cmd.extend(["--llama-model", q8_gguf_path, "--llamacpp-dir", lcpp_dir])
    cmd.extend(["--max-vram-mb", max_vram_mb or "auto"])
    if max_ram_mb:
        cmd.extend(["--max-ram-mb", max_ram_mb])
    cmd.extend(
        [
            "--stream-slots",
            str(stream_slots),
            "--tokens",
            tokens,
            "--warmup",
            str(warmup),
            "--reps",
            str(reps),
        ]
    )
    if threads is not None:
        cmd.extend(["--threads", str(threads)])
    if cooldown is not None:
        cmd.extend(["--cooldown", str(cooldown)])
    if stage_profile or mode == "profile":
        cmd.append("--stage-profile")
    if no_telemetry:
        cmd.append("--no-telemetry")
    if no_evict_os_cache:
        cmd.append("--no-evict-os-cache")
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce datasets, models, PyTorch Golden Oracles, strict parity gates, and structured benchmarks."
    )
    parser.add_argument(
        "--stage",
        choices=["all", "setup", "datasets", "models", "oracle", "parity", "bench", "bench-memory"],
        default="all",
        help="Run full pipeline or a single stage (default: all).",
    )
    parser.add_argument(
        "--suite",
        choices=["smoke", "profile", "ablation", "compare", "cold", "report"],
        default=None,
        help="Load a declarative benchmark suite from benchmarks/manifests/suites.json.",
    )
    parser.add_argument(
        "--mode",
        choices=["smoke", "profile", "ablation", "compare", "cold"],
        default=None,
        help="Override `geru-benchmark --mode` (default comes from --suite, or 'compare').",
    )
    parser.add_argument(
        "--study",
        choices=["kernels", "format", "streaming", "all"],
        default=None,
        help="Ablation factor study when mode=ablation (default: all).",
    )
    parser.add_argument(
        "--only",
        choices=["harrier", "qwen3_4b", "qwen3_8b", "all"],
        default=None,
        help="Model selection (default: suite models, or 'all').",
    )
    parser.add_argument("--quick", action="store_true", help="Fast verification profile (32t, reduced reps).")
    parser.add_argument("--skip-oracle", action="store_true", help="Verify existing oracles without regenerating.")
    parser.add_argument("--bench-memory", action="store_true", help="Also run --bench-memory residency calibration.")
    parser.add_argument("--max-vram-mb", default=None, help="Override --max-vram-mb list for geru-benchmark (e.g. auto or 3072).")
    parser.add_argument("--max-ram-mb", default=None, help="Override --max-ram-mb list for geru-benchmark (e.g. auto or 1024).")
    parser.add_argument("--stream-slots", type=int, default=2, help="Ring-buffer slot count 2..=8 (default: 2).")
    parser.add_argument("--tokens", default=None, help="Override comma-separated prompt lengths.")
    parser.add_argument("--warmup", type=int, default=None, help="Override warmup passes per cell.")
    parser.add_argument("--reps", type=int, default=None, help="Override timed repetitions per cell.")
    parser.add_argument("--threads", type=int, default=None, help="Explicit worker thread count.")
    parser.add_argument("--cooldown", type=int, default=None, help="Override cooldown seconds between benchmark cells.")
    parser.add_argument("--stage-profile", action="store_true", help="Enable 11-stage RDTSC post-window profiler.")
    parser.add_argument("--no-telemetry", action="store_true", help="Disable external 100 Hz AsyncProfiler telemetry.")
    parser.add_argument(
        "--no-evict-os-cache",
        action="store_true",
        help="Disable per-spawn OS page-cache eviction in cold mode (warm cache control).",
    )
    parser.add_argument("--force", action="store_true", help="Force re-download / re-conversion / bypass RAM guard.")
    args = parser.parse_args()

    models_manifest = load_manifest()["models"]
    suites_manifest = load_suites_manifest()
    suite_cfg = suites_manifest["suites"][args.suite] if args.suite else None

    if args.only in ("harrier", "qwen3_4b", "qwen3_8b"):
        raw_targets = [args.only]
    elif args.only == "all":
        raw_targets = ["harrier", "qwen3_4b", "qwen3_8b"]
    elif suite_cfg is not None:
        raw_targets = list(suite_cfg.get("models", ["harrier", "qwen3_4b"]))
    else:
        raw_targets = ["harrier", "qwen3_4b"]

    targets = _filter_targets_by_ram(
        raw_targets,
        suites_manifest.get("model_capabilities", {}),
        force=args.force,
    )
    if not targets:
        print("[ABORT] No target models satisfied host capability requirements.", file=sys.stderr, flush=True)
        sys.exit(2)

    all_stages = ["setup", "datasets", "models", "oracle", "parity", "bench"]
    stages = list(all_stages) if args.stage == "all" else [args.stage]
    if args.bench_memory and "bench-memory" not in stages:
        stages.append("bench-memory")

    ensure_release_binaries(["geru-pack", "geru-parity", "geru-benchmark"])
    lcpp_dir, convert_script = ensure_llamacpp(force=args.force)
    models_dir = resolve_models_dir()
    oracle_root = resolve_oracle_dir()
    datasets_dir = resolve_datasets_dir()
    env = child_env()
    env["GERU_LLAMACPP_DIR"] = str(lcpp_dir)

    if "datasets" in stages:
        ensure_datasets(data_dir=datasets_dir, verify_only=False, force=args.force)

    if "models" in stages:
        for key in targets:
            spec = models_manifest[key]
            hf_dir = ensure_hf_checkpoint(key, spec, models_dir, verify_only=False, force=args.force)
            ensure_geru_container(key, spec, hf_dir, models_dir, verify_only=False, force=args.force)
            ensure_q8_gguf(
                key,
                spec,
                hf_dir,
                models_dir,
                lcpp_dir,
                convert_script,
                verify_only=False,
                force=args.force,
                keep_bf16=False,
            )

    if "oracle" in stages:
        for key in targets:
            if args.skip_oracle:
                if not oracle_is_valid(oracle_root / key):
                    raise FileNotFoundError(
                        f"Oracle missing/invalid at {display_repo_relative(oracle_root / key)} with --skip-oracle."
                    )
                print(
                    f"[ORACLE] Verified existing oracle pack for {key} ({display_repo_relative(oracle_root / key)})",
                    flush=True,
                )
            else:
                generate_for_model(key, models_manifest[key], oracle_root, models_dir, force=args.force)

    if "parity" in stages:
        cmd = [
            str(release_bin("geru-parity")),
            "--standalone",
            "--strict-gates",
            "--models-dir",
            display_repo_relative(models_dir),
            "--oracle-root",
            display_repo_relative(oracle_root),
        ]
        if args.quick:
            cmd.append("--quick")
        if len(targets) == 1:
            cmd.extend(["--only", targets[0]])
        if args.threads is not None:
            cmd.extend(["--threads", str(args.threads)])
        _run_cmd(cmd, env)

    if "bench" in stages:
        deferred = [
            f"{name} ({meta.get('reason', 'deferred')})"
            for name, meta in suites_manifest.get("runtimes", {}).items()
            if meta.get("status") == "deferred"
        ]
        if deferred:
            print(f"[RUNTIMES] Active: geru, llamacpp | Deferred: {'; '.join(deferred)}", flush=True)

        if args.mode is not None:
            modes = [args.mode]
        elif args.study is not None:
            modes = ["ablation"]
        elif suite_cfg is not None:
            modes = list(suite_cfg.get("modes") or [suite_cfg["mode"]])
        else:
            modes = ["compare"]

        for mode in modes:
            study = args.study or (suite_cfg.get("study") if suite_cfg else None)
            if args.quick:
                reps = args.reps if args.reps is not None else (1 if mode == "smoke" else 2)
                warmup = args.warmup if args.warmup is not None else (0 if mode in ("smoke", "cold") else 1)
                tokens = args.tokens or "32"
            elif suite_cfg is not None:
                reps = args.reps if args.reps is not None else int(suite_cfg.get("reps", 5))
                warmup = (
                    args.warmup
                    if args.warmup is not None
                    else (0 if mode in ("smoke", "cold") else int(suite_cfg.get("warmup", 1)))
                )
                tokens = args.tokens or str(suite_cfg.get("tokens", "32,512"))
            else:
                reps = args.reps if args.reps is not None else (1 if mode == "smoke" else 5)
                warmup = args.warmup if args.warmup is not None else (0 if mode in ("smoke", "cold") else 1)
                tokens = args.tokens or ("32" if mode == "smoke" else "32,512")

            max_vram_mb = args.max_vram_mb or (
                str(suite_cfg.get("max_vram_mb", "auto")) if suite_cfg is not None else "auto"
            )
            max_ram_mb = args.max_ram_mb or (
                str(suite_cfg["max_ram_mb"]) if suite_cfg is not None and "max_ram_mb" in suite_cfg else None
            )

            cooldown = (
                args.cooldown
                if args.cooldown is not None
                else (int(suite_cfg["cooldown_secs"]) if suite_cfg and "cooldown_secs" in suite_cfg else None)
            )

            if mode == "profile":
                runtimes = ["geru"]
            elif suite_cfg is not None and "runtimes" in suite_cfg and "modes" not in suite_cfg:
                runtimes = list(suite_cfg["runtimes"])
            else:
                runtimes = ["geru", "llamacpp"]

            for key in targets:
                spec = models_manifest[key]
                cap = suites_manifest.get("model_capabilities", {}).get(key, {})
                supported = set(cap.get("supports_runtimes", ["geru", "llamacpp"]))
                active_runtimes = [rt for rt in runtimes if rt in supported]
                geru_path = models_dir / spec["geru_filename"]
                q8_gguf_path = models_dir / spec["q8_0_gguf_filename"]
                cmd = _build_bench_cmd(
                    mode=mode,
                    study=study,
                    runtimes=active_runtimes,
                    geru_path=display_repo_relative(geru_path),
                    q8_gguf_path=display_repo_relative(q8_gguf_path),
                    lcpp_dir=display_repo_relative(lcpp_dir),
                    max_vram_mb=max_vram_mb,
                    max_ram_mb=max_ram_mb,
                    stream_slots=args.stream_slots,
                    tokens=tokens,
                    warmup=warmup,
                    reps=reps,
                    threads=args.threads,
                    cooldown=cooldown,
                    stage_profile=args.stage_profile or bool(suite_cfg and suite_cfg.get("stage_profile")),
                    no_telemetry=args.no_telemetry,
                    no_evict_os_cache=args.no_evict_os_cache,
                )
                _run_cmd(cmd, env)

    if "bench-memory" in stages:
        reps = str(args.reps) if args.reps is not None else ("2" if args.quick else "5")
        tokens = args.tokens or ("128" if args.quick else "512")
        for key in targets:
            geru_path = models_dir / models_manifest[key]["geru_filename"]
            cmd = [
                str(release_bin("geru-benchmark")),
                "--bench-memory",
                "--model",
                display_repo_relative(geru_path),
                "--stream-slots",
                str(args.stream_slots),
                "--tokens",
                tokens,
                "--warmup",
                "1",
                "--reps",
                reps,
            ]
            if args.threads is not None:
                cmd.extend(["--threads", str(args.threads)])
            if args.cooldown is not None:
                cmd.extend(["--cooldown", str(args.cooldown)])
            _run_cmd(cmd, env)


if __name__ == "__main__":
    main()
