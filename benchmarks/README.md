# GERu Benchmark & Parity Harness

This directory contains the reproducible setup, parity, and benchmarking harness for GERu, managed through [Pixi](https://prefix.dev/) so Python dependencies, evaluation datasets, PyTorch reference outputs, and baseline runtimes can be set up cleanly without manual virtual environments. See [Parity Methodology & Verification](../docs/PARITY.md) for details on the direct output checks (tokenizer match, vector health and similarity, and small similarity/retrieval sanity checks) and the custom 11-task `mteb` evaluation.

---

## 1. Prerequisites

Running the benchmark suite requires:

- [Pixi](https://prefix.dev/) (`pixi install`), which installs Python dependencies and the Rust toolchain (`cargo`) automatically.
- A host C linker (`cl.exe` via Visual Studio Build Tools on Windows, or `gcc` / `cc` on Linux) when building GERu from source, unless you pass `--geru-bin-dir <dir>` to `pixi run bench` to point at prebuilt binaries.
- Optional: Docker (with NVIDIA Container Toolkit for GPU containers) if you want to run HuggingFace Text Embeddings Inference (`TEI`) and `vLLM` in containers on Linux instead of native installs.

---

## 2. Quick Start with Pixi

Run from `benchmarks/` (or pass `--manifest-path benchmarks/pixi.toml` from the repo root):

```bash
pixi install

# 1. Check host compatibility, GPUs, RAM, disk headroom, and execution plan before downloading
pixi run preflight

# 2. Run CPU or GPU benchmarks (provisions missing models/runtimes, executes, and writes a report and results.json)
pixi run bench-cpu
pixi run bench-gpu

# Or call bench directly with an explicit --device (cpu, cuda, or vulkan)
pixi run bench -- --device cpu --quick
pixi run bench -- --device cuda --quick
```

Common options for `pixi run bench` (and `bench-cpu` / `bench-gpu`):

- `--models`: Select models (`harrier,qwen3_4b,qwen3_8b` or `all`).
- `--device`: Target device (`cpu`, `cuda`, or `vulkan`) when calling `pixi run bench` directly (already pre-set by `bench-cpu` and `bench-gpu`). Fails fast if the requested GPU is not detected instead of silently falling back to CPU. Optional for `pixi run preflight`; `vulkan` is experimental and outside current pre-release validation.
- `--runtimes`: Choose runtimes to compare (`geru,llamacpp,tei,vllm`).
- `--with-parity` / `--with-mteb`: Include direct cross-runtime parity checks or the 11-task `mteb` evaluation in the run.
- `--threads`: Pin CPU worker thread count.
- `--comment`: Attach a short note to the generated report header.

Run `pixi run bench -- --help` for advanced options such as memory-cap sweeps, OS page-cache eviction, and cooldown intervals.

Each run creates a timestamped output folder (its path is printed at the end of the run; override the base output directory with the `GERU_LOGS_DIR` environment variable) containing:

- `cpu_report.md` (CPU runs) or `gpu_report.md` (GPU runs): Standalone report covering latency, cold-start time to first embedding (`TTFE`), memory usage, parity, and hardware/runtime details.
- `results.json`: Machine-readable structured results for every model, device, and runtime cell.
- `logs/`: Raw runtime output and 100 Hz telemetry logs.

### Parity and Individual Stage Tasks

While `pixi run bench` handles end-to-end setup, execution, and reporting automatically, the individual tasks below let you run single setup, parity, or benchmark stages on their own:

```bash
# Stage baseline runtime, datasets, models, and PyTorch BF16 reference vectors manually
pixi run setup             # CPU llama.cpp (add -- --backend cuda for CUDA)
pixi run prepare-datasets
pixi run prepare-models
pixi run oracle

# Parity checks
pixi run parity-quick      # Fast stratified tokenizer & cosine check
pixi run parity            # Full direct parity checks (GERu vs. PyTorch BF16)

# Individual geru-benchmark suites
pixi run smoke             # Quick single-run sanity check
pixi run compare           # Head-to-head latency and memory comparison
pixi run cold              # Cold-start time to first embedding (TTFE)
pixi run bench-memory      # RAM/VRAM budget sweep
```

---

## 3. Running the Rust Tools Directly

After staging the models, datasets, and PyTorch BF16 reference embeddings with Pixi above, you can also invoke `geru-benchmark` and `geru-parity` directly with Cargo from the repo root:

```bash
# Quick smoke sanity check
cargo run --release --bin geru-benchmark -- --mode smoke --model benchmarks/models/harrier-oss-v1-0.6b.geru

# Head-to-head comparison on CPU or GPU
cargo run --release --bin geru-benchmark -- --mode compare --device cpu --model benchmarks/models/harrier-oss-v1-0.6b.geru
cargo run --release --bin geru-benchmark -- --mode compare --device cuda --model benchmarks/models/harrier-oss-v1-0.6b.geru

# Sweep memory limits (in MiB) on your hardware
cargo run --release --bin geru-benchmark -- --bench-memory --model benchmarks/models/Qwen3-Embedding-4B.geru --tokens 512

# Parity checks
cargo run --release --bin geru-parity -- --quick --strict-gates
cargo run --release --bin geru-parity -- --standalone --strict-gates --device cpu
cargo run --release --bin geru-parity -- --standalone --strict-gates --device cuda
```

Pass `--help` to `geru-benchmark` or `geru-parity` to see all available flags.

---

## 4. Clean Measurement Checklist

When recording numbers for comparison:

- Run on an idle machine without competing CPU or GPU workloads.
- Use explicit warmup iterations before timed repetitions for steady-state latency, and cold OS cache or fresh process spawns for cold-start TTFE.
- Compare runtimes using identical prompts, token counts, and device targets.
- Pin thread counts (`--threads`) and compute devices (`--device`) explicitly so runs remain comparable.
- For final comparison runs, pass `--reps 10 --cold-reps 10` (and add `--fixed-reps` to disable adaptive 250 ms repetition scaling and use an exact fixed repetition count).

---

## 5. Directory Layout

- `pixi.toml` / `pixi.lock`: Reproducible Python, Rust, and shader toolchain environment.
- `manifests/`: Declarative model (`models.json`), pinned container/runtime versions (`versions.json`), and suite (`suites.json`) definitions.
- `scripts/`: Automation scripts:
  - `run_bench.py`: Unified cross-platform (Windows and Linux) benchmark runner for compatibility checks, end-to-end and compute-only latency, cold-start TTFE, and 100 Hz memory telemetry.
  - `telemetry_monitor.py`: Out-of-process 100 Hz host RAM and GPU VRAM/clock/thermal monitor.
  - `provision_llamacpp.py`: Downloads the pinned `llama.cpp` baseline binaries.
  - `prepare_datasets.py` & `build_corpus.py`: Prepares evaluation datasets and builds parity inputs.
  - `prepare_models.py`: Downloads official HuggingFace checkpoints and packs `.geru` files and `Q8_0` `.gguf` files for the `llama.cpp` baseline.
  - `generate_oracle.py`: Generates PyTorch `BF16` reference embeddings.
  - `run_mteb_parity.py`: Runs the 11-task `mteb` evaluation against PyTorch `BF16`.
  - `run_cross_runtime_parity.py`: Runs the 451-prompt direct parity checks across `GERu`, `llama.cpp`, `TEI`, and `vLLM`.
  - `run_linux_bench.py`: Helper for running Linux benchmarks in Docker containers or on native bare-metal hosts (pass `--help` for options).
  - `run_repro.py`: Stage runner backing the individual `pixi run` tasks above.
