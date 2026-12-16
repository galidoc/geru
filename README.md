# GERu

**Galidoc Embedding Runtime (GERu)** is a standalone, local-first runtime built specifically for modern open embedding models. It focuses on making these models faster and more practical without needing dedicated GPUs, while also supporting GPUs when available and letting you set memory limits so models larger than your available RAM or VRAM can still run.

## Why GERu?

Open embedding models have grown to 4B-8B parameters or larger, which makes them slow and memory-heavy to run on local machines or CPU-only VPS servers. Most existing runtimes either focus on GPU inference or are designed for text generation first, carrying extra overhead that embeddings do not need. Without dedicated GPUs or enough memory, you are usually forced to drop down to smaller models or rely on third-party APIs.

GERu is designed around embedding workloads. The goal is to speed up inference and keep memory usage under control so people on local machines, CPU-only servers, or tight memory budgets can still run larger models. Making these models more practical to run locally helps developers build private semantic search that goes beyond simple keyword matching without sending documents to third-party AI services.

## Current Status

GERu is currently in pre-release, focused on single-request inference. Right now, the priority is keeping the scope narrow so the runtime stays stable and reliable on its supported setups before expanding to broader hardware and workloads.

So far, GERu has been officially validated on Windows and Linux (x86-64) with AMD AVX-512 CPUs and NVIDIA CUDA (on an RTX 4090), across three leading open embedding models spanning small (0.6B), medium (4B), and large (8B) sizes on the Massive Text Embedding Benchmark (MTEB v2) leaderboard:

- [`microsoft/harrier-oss-v1-0.6b`](https://huggingface.co/microsoft/harrier-oss-v1-0.6b)
- [`Qwen/Qwen3-Embedding-4B`](https://huggingface.co/Qwen/Qwen3-Embedding-4B)
- [`Qwen/Qwen3-Embedding-8B`](https://huggingface.co/Qwen/Qwen3-Embedding-8B)

If you are using one of these setups and want to run these models, GERu is ready to build and use today. Other platforms, CPUs, GPUs, and workloads are not officially supported at this stage. Before 1.0, CLI flags, library APIs, and the [`.geru` container format](docs/geru-format.md) may still change as development continues, and we will do our best to document any breaking changes clearly in the [changelog](CHANGELOG.md).

The parity and benchmark tables below were measured on Linux server hosts (AMD EPYC AVX-512 and an NVIDIA RTX 4090), while Windows (x86-64) is verified with the same test and parity suite. We started on these high-end setups for repeatable timings and fair comparisons against `llama.cpp`, `TEI`, and `vLLM`. Everyday machines without AVX-512 or fast NVMe storage will see higher latencies, and tuned support for broader consumer CPUs and smaller GPUs is on the [roadmap](#roadmap).

## Parity

GERu is not trying to trade away accuracy or aggressively compress models just to make them easier to compute. The goal is to run models faster and more efficiently while staying as close as possible to the original released models, both in embedding similarity and real-world retrieval quality.

The table below checks GERu `0.1.0` on CPU (AMD AVX-512) against the original PyTorch `BF16` models across 451 direct verification prompts (showing mean ± SD cosine similarity) and a custom unweighted 11-task MTEB subset (`MTEB-11`) across 7 categories (not a full leaderboard score).

| Model | Runtime | Precision | Cosine vs. BF16 | MTEB-11 | Delta vs. BF16 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Harrier-OSS-v1-0.6B | PyTorch | BF16 | 1.000000 | 70.43 | - |
|  | GERu | INT8 | 0.999572 ± 0.000147 | 70.31 | -0.12 |
| Qwen3-Embedding-4B | PyTorch | BF16 | 1.000000 | 73.42 | - |
|  | GERu | INT8 | 0.998853 ± 0.000460 | 73.45 | +0.03 |
| Qwen3-Embedding-8B | PyTorch | BF16 | 1.000000 | 73.74 | - |
|  | GERu | INT8 | 0.999381 ± 0.000259 | 73.99 | +0.25 |

Across all three models, GERu matched HuggingFace tokenization 100%, retrieved every text as its own top match against the PyTorch reference index, and produced identical vectors across 6 fixed reference texts when streaming layers under a memory limit (`--max-ram-mb`). See the full [Parity Methodology & Verification](docs/PARITY.md) report for per-task MTEB breakdowns, GPU multi-runtime parity (HuggingFace Text Embeddings Inference `TEI`, `vLLM`, and `llama.cpp`), and cross-index retrieval.

## Benchmarks

The tables below measure single-request, compute-only CPU performance (forward pass only) for GERu `0.1.0` (`INT8`) against `llama.cpp` (`b12977`, `Q8_0`) on 16 dedicated AMD EPYC Zen 5 cores (AVX-512). Latencies are reported as mean ± SD, and relative speed multipliers above 1x are faster than full-RAM `llama.cpp`. Bounded columns cap GERu's RAM via `--max-ram-mb` (`256 MiB` for 0.6B, `1024 MiB` for 4B and 8B) and stream overflow layers from an NVMe SSD (5.3 GB/s sequential direct read; slower disks will see higher streaming latency).

### CPU Latency

| Model | Tokens | llama.cpp Q8_0 (ms) | GERu INT8 Full RAM (ms) | GERu INT8 Bounded (ms) | Full RAM vs. llama.cpp | Bounded vs. llama.cpp |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Harrier-OSS-v1-0.6B | 32 | 32.5 ± 2.2 | 10.6 ± 0.3 | 85.5 ± 17.6 | 3.06x | 0.38x |
|  | 512 | 415.9 ± 12.5 | 98.3 ± 1.2 | 301.5 ± 57.5 | 4.23x | 1.38x |
| Qwen3-Embedding-4B | 32 | 180.3 ± 15.1 | 44.5 ± 0.5 | 543.3 ± 55.6 | 4.06x | 0.33x |
|  | 512 | 2,486.4 ± 80.2 | 536.0 ± 9.2 | 1,025.1 ± 43.7 | 4.64x | 2.43x |
| Qwen3-Embedding-8B | 32 | 350.2 ± 37.8 | 92.8 ± 1.1 | 1,002.9 ± 35.1 | 3.77x | 0.35x |
|  | 512 | 4,565.7 ± 106.0 | 936.0 ± 10.3 | 1,549.3 ± 40.6 | 4.88x | 2.95x |

With full RAM, GERu runs 3x to nearly 5x faster than `llama.cpp` across all three models. Under those tight memory caps, streaming from NVMe stays faster on 512-token documents where compute amortizes disk reads, while very short 32-token inputs become disk-bound.

### CPU Peak RAM

| Model | Tokens | llama.cpp Q8_0 (MiB) | GERu INT8 Full RAM (MiB) | GERu INT8 Bounded (MiB) | Full RAM vs. llama.cpp | Bounded vs. llama.cpp |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Harrier-OSS-v1-0.6B | 32 | 701.8 | 524.9 | 207.0 | -25.2% | -70.5% |
|  | 512 | 757.2 | 555.0 | 237.1 | -26.7% | -68.7% |
| Qwen3-Embedding-4B | 32 | 4,185.0 | 3,589.4 | 780.6 | -14.2% | -81.3% |
|  | 512 | 4,298.8 | 3,653.7 | 845.4 | -15.0% | -80.3% |
| Qwen3-Embedding-8B | 32 | 7,779.5 | 6,764.2 | 658.2 | -13.1% | -91.5% |
|  | 512 | 7,920.0 | 6,834.9 | 729.2 | -13.7% | -90.8% |

GERu uses less memory than `llama.cpp` by default and cuts peak RAM by 69% to 92% under the bounded caps above. Under the shared 1024 MiB cap, the 8B model peaks slightly below the 4B model because the residency planner pins whole layers under the ceiling, leaving slightly more unused headroom for larger layers.

See the full [CPU Benchmarks](docs/BENCHMARKS_CPU.md) report for the complete memory sweep and reproduction commands, and the full [GPU Benchmarks](docs/BENCHMARKS_GPU.md) report for NVIDIA RTX 4090 results against `llama.cpp`, `TEI`, and `vLLM`.

## Quick Start

Pre-built archives for Windows and Linux (x86-64) are available on [GitHub Releases](https://github.com/galidoc/geru/releases), containing `geru`, `geru-pack`, the `geru_rt` shared library, and `SHA256SUMS.txt`.

Pre-built x86-64 binaries require a CPU with AVX2, FMA, and F16C support, and running on an NVIDIA GPU only requires a standard NVIDIA driver. Windows binaries are currently unsigned (so Windows SmartScreen may show a warning on first run) and use the standard Microsoft Visual C++ runtime.

After extracting an archive (on Windows, use `geru.exe` and `geru-pack.exe`), you can verify your machine immediately with `--doctor --self-test`. Running embeddings requires a locally downloaded HuggingFace model directory for one of the supported models listed above.

```bash
# Check your system and run a quick built-in self-test
./geru --doctor --self-test

# Convert a locally downloaded HuggingFace model directory into a standalone .geru file
./geru-pack convert <hf-model-dir> -o model.geru

# Run an embedding and print the full vector as JSON
./geru --model model.geru --prompt "Hello world" --json

# Run on CPU with an explicit RAM limit (in MiB)
./geru --model model.geru --prompt "Hello world" --device cpu --max-ram-mb 2048 --json

# Run on GPU with an explicit VRAM limit (in MiB)
./geru --model model.geru --prompt "Hello world" --device gpu --max-vram-mb 4096 --json
```

Run `./geru --help` (or `geru.exe --help` on Windows) to see all available CLI options.

### Building from source

Building from source requires a Rust toolchain (`cargo`); no CUDA Toolkit is needed to build GPU support.

```bash
# Build the workspace (CLI, converter, Rust library, and C-compatible shared library)
cargo build --workspace --release
```

This writes `geru`, `geru-pack`, and `geru_rt` (as both a Rust library and a C-compatible shared library `cdylib`) to `target/release/`.

## Roadmap

These are the main areas planned beyond the current pre-release, with no fixed timeline yet:

- **Multi-document batching:** Batched embedding for both CPU and GPU backends that loads each model layer once across multiple documents of different lengths, balancing layer streaming and batch memory so throughput under tight `--max-ram-mb` or `--max-vram-mb` limits stays close to unbounded runs.
- **Broader CPU support:** Implement, tune, and validate support for Intel CPUs, x86-64 CPUs with AVX2 or AVX-VNNI, and ARM64 / Apple Silicon.
- **Broader GPU support:** Wider CUDA support alongside Vulkan and Apple Metal backends, with per-architecture compute kernel tuning and validation across real GPUs and drivers.
- **Native language bindings:** In-process bindings for Python, Node.js, and Go built on `geru_rt`, so applications can call GERu directly in memory instead of spawning CLI processes or running a separate server.
- **Local HTTP server:** An OpenAI-compatible `/v1/embeddings` endpoint for drop-in use with existing tools and apps.

## License

Copyright © 2026 Irsyad Aminuddin.

GERu is licensed under the [Mozilla Public License 2.0](LICENSE).
