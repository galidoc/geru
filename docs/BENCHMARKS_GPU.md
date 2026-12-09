# GERu GPU Benchmarks

This page summarizes single-request GPU latency and memory benchmarks for GERu `0.1.0` on an NVIDIA RTX 4090, compared against `llama.cpp` (`Q8_0`), HuggingFace Text Embeddings Inference (`TEI`, `FP16`), and `vLLM` (`BF16`). For accuracy and multi-runtime retrieval parity on the same machine, see [Parity Methodology & Verification](PARITY.md).

## 1. Test Setup

- **Date:** 2026-12-07
- **GERu:** `0.1.0` (`rustc 1.100.0`, `--release`, native 8-bit `INT8` `.geru` containers)
- **Baselines:** `llama.cpp` `v1.1.1` / `b12977` (`Q8_0`), `TEI 1.10.1` (`FP16`), and `vLLM v0.34.0` (`BF16`, `--gpu-memory-utilization 0.85`), all running natively on Linux
- **Machine:** Ubuntu 24.04.5 LTS (`x86_64`), NVIDIA GeForce RTX 4090 (`sm_89`, 24 GiB VRAM, Driver `595.112.07`, CUDA `12.8`), 17 vCPU AMD EPYC 7B13 host CPU, 251.5 GiB RAM, NVMe SSD
- **Models:** [`microsoft/harrier-oss-v1-0.6b`](https://huggingface.co/microsoft/harrier-oss-v1-0.6b) (0.6B), [`Qwen/Qwen3-Embedding-4B`](https://huggingface.co/Qwen/Qwen3-Embedding-4B) (4B), and [`Qwen/Qwen3-Embedding-8B`](https://huggingface.co/Qwen/Qwen3-Embedding-8B) (8B)

A few differences sit behind these numbers. GERu (`INT8`) and `llama.cpp` (`Q8_0`) use 8-bit weights, which transfer roughly half as much data as 16-bit `TEI` (`FP16`) and `vLLM` (`BF16`) during inference and model loading. `TEI` and `vLLM` are also designed for concurrent batched serving, whereas every test below sends one input at a time. One more difference is that GERu runs in-process (without an HTTP server) while the other three runtimes serve requests over local HTTP/1.1.

## 2. Latency

This table measures full single-request text embedding (raw text through tokenization, forward pass, pooling, and L2 normalization) reported as mean ± SD after 2 warmup passes across at least 10 timed repetitions (scaling adaptively over a 250 ms window for fast runs). Values displayed as `± 0.0` or `± 0.00` indicate standard deviations below `0.05 ms` or `0.005 ms` before rounding.

| Model | Tokens | llama.cpp Q8_0 (ms) | TEI FP16 (ms) | vLLM BF16 (ms) | GERu INT8 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Harrier-OSS-v1-0.6B | 32 | 4.19 ± 0.14 | 4.80 ± 1.34 | 10.2 ± 0.5 | 1.17 ± 0.12 |
|  | 512 | 10.1 ± 0.2 | 16.3 ± 5.5 | 11.5 ± 1.6 | 3.25 ± 0.22 |
| Qwen3-Embedding-4B | 32 | 10.6 ± 0.2 | 12.8 ± 1.5 | 37.9 ± 20.2 | 4.90 ± 0.02 |
|  | 512 | 27.2 ± 1.9 | 44.2 ± 4.0 | 69.1 ± 1.1 | 14.0 ± 0.0 |
| Qwen3-Embedding-8B | 32 | 17.2 ± 0.2 | 20.5 ± 1.9 | 70.2 ± 20.3 | 8.64 ± 0.02 |
|  | 512 | 42.5 ± 0.4 | 61.5 ± 5.9 | 87.9 ± 1.9 | 22.9 ± 0.4 |

Because `llama.cpp` (`llama-server`), `TEI`, and `vLLM` run over local HTTP/1.1, transport overhead accounts for part of the gap on short prompts. Removing HTTP and tokenization by comparing `geru-benchmark` directly against `llama-bench` (both 8-bit) narrows that gap on small inputs, though GERu remains faster across all three models.

For an 8-bit comparison against `vLLM`, we also ran a separate same-host probe with `--quantization fp8` (full numbers below). That made `vLLM` roughly 2x to 3.6x faster on the 4B and 8B models, while making `Harrier-OSS-v1-0.6B` more than 3x slower with high jitter.

<details>
<summary>Compute-only GPU latency (geru-benchmark vs. llama-bench, no HTTP or tokenization)</summary>

Measured with 2 warmup passes and 10 fixed timed repetitions (small sub-millisecond differences against Section 2 reflect separate runs with 10 fixed reps rather than adaptive 250 ms warm scaling). `geru-benchmark` includes pooling and L2 normalization, while `llama-bench -embd 1` omits them. `TEI` and `vLLM` do not ship a standalone compute-only CLI.

| Model | Tokens | llama-bench Q8_0 (ms) | GERu INT8 (ms) | Speedup vs. llama-bench |
| :--- | :---: | :---: | :---: | :---: |
| Harrier-OSS-v1-0.6B | 32 | 3.30 ± 0.02 | 1.15 ± 0.00 | 2.87x |
|  | 512 | 8.18 ± 0.05 | 3.43 ± 0.00 | 2.38x |
| Qwen3-Embedding-4B | 32 | 8.19 ± 0.03 | 4.96 ± 0.00 | 1.65x |
|  | 512 | 23.2 ± 0.1 | 14.5 ± 0.4 | 1.59x |
| Qwen3-Embedding-8B | 32 | 12.3 ± 0.0 | 8.67 ± 0.00 | 1.42x |
|  | 512 | 36.6 ± 0.3 | 23.3 ± 0.4 | 1.57x |

</details>

<details>
<summary>Cold-start time to first embedding (TTFE, 32 tokens, 10 runs, evicted OS cache)</summary>

Measured from fresh process launch to the first returned 32-token embedding (mean ± SD) with verified OS page-cache eviction and a warm GPU kernel cache. Because GERu launches as a standalone native CLI while the other runtimes start HTTP servers (and `vLLM` initializes Python and PyTorch), these timings reflect startup architecture as well as 8-bit versus 16-bit disk reads.

| Model | llama.cpp Q8_0 (ms) | TEI FP16 (ms) | vLLM BF16 (ms) | GERu INT8 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| Harrier-OSS-v1-0.6B | 1,026 ± 68 | 2,185 ± 98 | 37,811 ± 2,517 | 1,000 ± 22 |
| Qwen3-Embedding-4B | 2,610 ± 40 | 4,972 ± 61 | 39,958 ± 469 | 1,964 ± 35 |
| Qwen3-Embedding-8B | 4,346 ± 95 | 8,408 ± 292 | 43,167 ± 1,504 | 4,148 ± 93 |

</details>

<details>
<summary>Separate same-host vLLM FP8 probe (--quantization fp8)</summary>

Measured on the same RTX 4090 host with `vLLM v0.34.0 --quantization fp8 --gpu-memory-utilization 0.85` using the same end-to-end and 10-run 32-token cold-start TTFE protocol as above (mean ± SD; cold-start TTFE is measured at 32 tokens only, and parity results are in [PARITY.md](PARITY.md)).

| Model | Tokens | vLLM FP8 End-to-End (ms) | Peak VRAM (MiB) | Cold-Start TTFE (ms) |
| :--- | :---: | :---: | :---: | :---: |
| Harrier-OSS-v1-0.6B | 32 | 37.9 ± 28.6 | 20,642 | 44,934 ± 2,567 |
|  | 512 | 38.9 ± 31.2 | 20,866 | - |
| Qwen3-Embedding-4B | 32 | 16.5 ± 6.0 | 20,180 | 41,491 ± 2,009 |
|  | 512 | 34.5 ± 4.4 | 20,684 | - |
| Qwen3-Embedding-8B | 32 | 19.4 ± 3.1 | 19,692 | 46,151 ± 1,065 |
|  | 512 | 39.7 ± 2.2 | 20,628 | - |

</details>

## 3. Peak Memory (VRAM & Host RAM)

Values below show `Peak VRAM / Peak Host RAM` in MiB, sampled at 100 Hz during the end-to-end runs above.

| Model | Tokens | llama.cpp Q8_0 (MiB) | TEI FP16 (MiB) | vLLM BF16 (MiB) | GERu INT8 (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Harrier-OSS-v1-0.6B | 32 | 1,156 / 929 | 1,590 / 1,938 | 20,598 / 3,605 | 866 / 246 |
|  | 512 | 1,164 / 930 | 1,620 / 1,730 | 20,878 / 3,519 | 874 / 245 |
| Qwen3-Embedding-4B | 32 | 4,708 / 4,402 | 8,308 / 8,634 | 20,152 / 9,398 | 3,982 / 417 |
|  | 512 | 4,716 / 4,402 | 8,308 / 8,288 | 20,800 / 9,417 | 3,982 / 421 |
| Qwen3-Embedding-8B | 32 | 8,330 / 7,995 | 15,060 / 14,433 | 19,736 / 11,652 | 7,134 / 600 |
|  | 512 | 8,336 / 7,994 | 15,060 / 15,402 | 20,744 / 11,628 | 7,176 / 602 |

All three models fit inside the RTX 4090's 24 GiB VRAM without layer streaming, so this report covers full-VRAM runs only. Bounded `--max-vram-mb` numerical parity is verified in [PARITY.md](PARITY.md), and constrained-VRAM latency sweeps are planned for smaller-VRAM GPUs. Note that `vLLM` intentionally reserves most of the GPU up front via `--gpu-memory-utilization 0.85` as a serving pool, so its VRAM figure reflects pool reservation rather than model weights alone. On the host side, GERu avoids keeping a duplicate copy of model weights in system memory, keeping host RAM under 1 GiB even for the 8B model.

## 4. How to Reproduce

All datasets, models, and baseline runtimes can be provisioned and run through the [Pixi benchmark harness](../benchmarks/README.md):

```bash
pixi install --manifest-path benchmarks/pixi.toml
pixi run --manifest-path benchmarks/pixi.toml bench -- \
  --device cuda --models all --runtimes llamacpp,tei,vllm,geru \
  --reps 10 --cold-reps 10 --evict-os-cache --with-parity
```

Add `--with-mteb` to also run the custom 11-task MTEB evaluation from [PARITY.md](PARITY.md). `TEI` and `vLLM` can run either natively (as measured above) or via Docker containers.
