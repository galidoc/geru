# GERu CPU Benchmarks

This page summarizes single-request CPU speed and memory benchmarks for GERu `0.1.0` on AMD AVX-512, compared against `llama.cpp` (`Q8_0`). For accuracy and retrieval verification on the same CPU build and host, see [Parity Methodology & Verification](PARITY.md).

## 1. Test Setup

- **Date:** 2026-12-07
- **GERu:** `0.1.0` (`rustc 1.100.0`, `--release`, native 8-bit `INT8` `.geru` containers)
- **Baseline:** `llama.cpp` `v1.1.1` / `b12977` (`linux-x64`, 8-bit `Q8_0` `.gguf` weights, native AVX-512 backend, Flash Attention enabled, strict CPU pinning)
- **Machine:** Ubuntu 24.04.5 LTS (`x86_64`), 16 dedicated AMD EPYC Zen 5 cores (no SMT, 0.00% CPU steal), 30.6 GiB RAM (swap disabled), NVMe SSD (`5.3 GB/s` sequential direct read)
- **Models:** [`microsoft/harrier-oss-v1-0.6b`](https://huggingface.co/microsoft/harrier-oss-v1-0.6b) (0.6B), [`Qwen/Qwen3-Embedding-4B`](https://huggingface.co/Qwen/Qwen3-Embedding-4B) (4B), and [`Qwen/Qwen3-Embedding-8B`](https://huggingface.co/Qwen/Qwen3-Embedding-8B) (8B)

All timings below measure single-request, compute-only inference (one input at a time, without HTTP or tokenization overhead), comparing `geru-benchmark` against `llama-bench` directly to isolate the forward pass. We compare against `llama.cpp` because it is the closest standalone native 8-bit AVX-512 CPU runtime that supports all three embedding architectures. Each cell uses 16 threads, 2 warmup passes, and 10 fixed timed repetitions (reported as mean ± SD), with the OS page cache cleared before each model run. Both runtimes use 8-bit weights. One detail to keep in mind is that `llama-bench -embd 1` omits final pooling and L2 normalization, whereas `geru-benchmark` includes both.

## 2. Full-RAM Speed & Memory

| Model | Tokens | llama.cpp Q8_0 (ms) | GERu INT8 (ms) | Speedup vs. llama.cpp | Peak RAM (MiB): llama.cpp / GERu (Change) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Harrier-OSS-v1-0.6B | 32 | 32.5 ± 2.2 | 10.6 ± 0.3 | 3.06x | 701.8 / 524.9 (-25.2%) |
|  | 512 | 415.9 ± 12.5 | 98.3 ± 1.2 | 4.23x | 757.2 / 555.0 (-26.7%) |
| Qwen3-Embedding-4B | 32 | 180.3 ± 15.1 | 44.5 ± 0.5 | 4.06x | 4,185.0 / 3,589.4 (-14.2%) |
|  | 512 | 2,486.4 ± 80.2 | 536.0 ± 9.2 | 4.64x | 4,298.8 / 3,653.7 (-15.0%) |
| Qwen3-Embedding-8B | 32 | 350.2 ± 37.8 | 92.8 ± 1.1 | 3.77x | 7,779.5 / 6,764.2 (-13.1%) |
|  | 512 | 4,565.7 ± 106.0 | 936.0 ± 10.3 | 4.88x | 7,920.0 / 6,834.9 (-13.7%) |

Across all three models, GERu ran faster with lower peak memory and steadier timings than `llama.cpp`, especially on 512-token inputs.

<details>
<summary>Additional timing details (p50 and throughput)</summary>

| Model | Tokens | Runtime | Warm p50 (ms) | Throughput (tok/s) |
| :--- | :---: | :--- | :---: | :---: |
| Harrier-OSS-v1-0.6B | 32 | GERu INT8 | 10.6 | 3,012.8 |
|  | 32 | llama.cpp Q8_0 | 32.1 | 984.3 |
|  | 512 | GERu INT8 | 98.0 | 5,208.5 |
|  | 512 | llama.cpp Q8_0 | 416.8 | 1,231.0 |
| Qwen3-Embedding-4B | 32 | GERu INT8 | 44.3 | 719.7 |
|  | 32 | llama.cpp Q8_0 | 177.0 | 177.4 |
|  | 512 | GERu INT8 | 535.7 | 955.2 |
|  | 512 | llama.cpp Q8_0 | 2,501.7 | 205.9 |
| Qwen3-Embedding-8B | 32 | GERu INT8 | 92.7 | 344.7 |
|  | 32 | llama.cpp Q8_0 | 345.4 | 91.4 |
|  | 512 | GERu INT8 | 939.8 | 547.0 |
|  | 512 | llama.cpp Q8_0 | 4,512.5 | 112.1 |

</details>

## 3. Bounded-RAM Streaming (`--max-ram-mb`)

When a model is larger than available RAM, GERu accepts an explicit `--max-ram-mb` ceiling and streams overflow layers from disk while keeping the remaining layers resident in memory. Caps larger than a model's resident RAM footprint (such as 1024 MiB for 0.6B and 4096 MiB for 4B) keep all layers resident without disk streaming. Each budget below ran after dropping the OS page cache, with latencies reported as mean ± SD and speedups and memory savings compared against the full-RAM `llama.cpp` baseline from Section 2.

| Model | RAM Cap (MiB) | Peak RAM: 32 / 512 Tokens (MiB) | 32-Token Latency (ms, Speedup vs. llama.cpp) | 512-Token Latency (ms, Speedup vs. llama.cpp) |
| :--- | :---: | :---: | :---: | :---: |
| Harrier-OSS-v1-0.6B | 256 | 207.0 / 237.1 | 85.5 ± 17.6 (0.38x) | 301.5 ± 57.5 (1.38x) |
|  | 384 | 328.2 / 358.0 | 64.7 ± 26.0 (0.50x) | 249.3 ± 39.2 (1.67x) |
|  | 1024 | 524.8 / 554.7 | 10.2 ± 0.2 (3.20x) | 96.4 ± 0.9 (4.32x) |
| Qwen3-Embedding-4B | 1024 | 780.6 / 845.4 | 543.3 ± 55.6 (0.33x) | 1,025.1 ± 43.7 (2.43x) |
|  | 2048 | 1,845.9 / 1,910.7 | 385.3 ± 50.3 (0.47x) | 870.2 ± 24.4 (2.86x) |
|  | 4096 | 3,588.9 / 3,653.6 | 47.4 ± 0.4 (3.81x) | 536.4 ± 4.5 (4.64x) |
| Qwen3-Embedding-8B | 1024 | 658.2 / 729.2 | 1,002.9 ± 35.1 (0.35x) | 1,549.3 ± 40.6 (2.95x) |
|  | 2048 | 1,768.5 / 1,839.4 | 835.2 ± 14.3 (0.42x) | 1,410.6 ± 21.3 (3.24x) |
|  | 4096 | 3,803.8 / 3,874.7 | 567.2 ± 24.7 (0.62x) | 1,266.3 ± 22.7 (3.61x) |

Streaming trades extra disk reads for a much smaller memory footprint, and the balance depends heavily on input length and storage speed. On 512-token documents, compute work amortizes NVMe reads well enough that `Qwen3-Embedding-8B` under a 1 GiB (`--max-ram-mb 1024`) limit still finishes nearly three times faster than full-RAM `llama.cpp` while using less than a tenth of the memory. Under the same 1024 MiB or 2048 MiB cap, the 8B model peaks slightly below the 4B model because the residency planner pins whole layers under the ceiling, leaving slightly more unused headroom for larger layers. On very short 32-token inputs, however, reading gigabytes of weights from storage for a brief forward pass is I/O-bound and slower than keeping the model in RAM. Slower SATA or network-attached disks will also see longer streaming latencies than the NVMe drive tested here. As noted in [PARITY.md](PARITY.md), bounded streaming produced identical vectors to full-memory execution across 6 fixed reference texts under an 8-resident-layer limit.

## 4. How to Reproduce

All datasets, models, and `llama.cpp` baselines can be staged with [Pixi](https://prefix.dev/) from the [benchmark harness](../benchmarks/README.md):

```bash
pixi install --manifest-path benchmarks/pixi.toml
pixi run --manifest-path benchmarks/pixi.toml setup
pixi run --manifest-path benchmarks/pixi.toml prepare-models

cargo build --workspace --release
./target/release/geru --doctor --self-test --device cpu

# Full-RAM comparison (clear OS page cache before each model run on Linux)
sync && echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null
./target/release/geru-benchmark --mode compare --device cpu \
  --runtimes geru,llamacpp --llamacpp-backend cpu \
  --model benchmarks/models/Qwen3-Embedding-8B.geru \
  --threads 16 --tokens 32,512 --warmup 2 --reps 10 --fixed-reps --cooldown 2

# Bounded-RAM sweep (clear OS page cache on Linux before each memory cap so streaming reads from disk)
for cap in 1024 2048 4096; do
  sync && echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null
  ./target/release/geru-benchmark --mode compare --device cpu \
    --runtimes geru --model benchmarks/models/Qwen3-Embedding-8B.geru \
    --max-ram-mb "$cap" \
    --threads 16 --tokens 32,512 --warmup 2 --reps 10 --fixed-reps --cooldown 2
done
```

To run the full end-to-end text and multi-repetition cold-start CPU harness instead, use `pixi run --manifest-path benchmarks/pixi.toml bench-cpu`.
