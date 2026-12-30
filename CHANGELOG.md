# Changelog

Notable changes to GERu are recorded here. This project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html), and published parity and benchmark reports reference the runtime version they were measured on.

## [Unreleased]

## [0.2.0] - 2026-12-30

### Added

- Added the `geru-server` OpenAI-compatible HTTP/1.1 embeddings server (`/v1/embeddings`, `/v1/models`, `/health`) with bearer token auth, bounded worker queue, Matryoshka dimension support, and loopback integration tests.

## [0.1.20] - 2026-12-30

### Added

- Wired the TCP listener, graceful connection draining, signal shutdown handling, and the `geru-server` binary entrypoint.

## [0.1.19] - 2026-12-30

### Added

- Added the OpenAI-compatible HTTP/1.1 request router and JSON/base64 handlers for `/v1/embeddings`, `/v1/models`, and `/health` to `geru-server`.

## [0.1.18] - 2026-12-28

### Added

- Added the dedicated background inference worker thread and bounded request queue to `geru-server`, forwarding Matryoshka dimension overrides and sanitizing engine errors.

## [0.1.17] - 2026-12-27

### Added

- Scaffolded the `geru-server` workspace crate with CLI argument parsing, bind-address warnings, and constant-time bearer token validation.

## [0.1.16] - 2026-12-26

### Added

- Added Matryoshka (`--mrl-dims`) packing audit tests in `geru-pack` covering CLI roundtrips, `inspect` output, GGUF metadata fallback, and validation errors.

## [0.1.15] - 2026-12-25

### Added

- Expanded unit and integration tests for Matryoshka (`--mrl`) output dimension bounds, sub-64 hidden sizes, C API parity, and GPU backend validation.

## [0.1.14] - 2026-12-24

### Added

- Added `--mrl-dims` support and `FLAG_MRL_SUPPORTED` / `text.mrl_dims` metadata handling to `geru-pack` across GGUF conversion, HuggingFace `.safetensors` conversion, and `inspect` output.

## [0.1.13] - 2026-12-23

### Changed

- Updated `geru` CLI output and diagnostic logging to report the actual output embedding dimension and `effective_embedding_length` fallback for Matryoshka (`--mrl`) inference.

## [0.1.12] - 2026-12-22

### Changed

- Refined Matryoshka (`--mrl`) output dimension validation against model hidden size and carried `effective_embedding_length` consistently across CPU and GPU execution paths.

## [0.1.11] - 2026-12-21

### Changed

- Added opt-in two-pass Hadamard (`--hadamard-2pass`) support for HuggingFace `.safetensors` conversion in `geru-pack`, tightened fast-per-row prerequisite checks for both GGUF and HuggingFace paths, and cleaned up CLI comparison output.

## [0.1.10] - 2026-12-20

### Changed

- Aligned CUDA FFN staging buffer sizing, preserved F32 intermediates for two-pass output projections, and tightened CPU fallback validation for two-pass Hadamard containers.

## [0.1.9] - 2026-12-19

### Changed

- Required verified subgroup-32 execution on fused SwiGLU Vulkan paths and wired the two-pass RMSNorm quantization pipeline for wider hidden dimensions.

## [0.1.8] - 2026-12-18

### Added

- Added the `rmsnorm_quant_q8_1_h2p` two-pass RMSNorm quantization shader variant for wider hidden sizes, along with updated precompiled SPIR-V binaries and `SHA256SUMS`.

## [0.1.7] - 2026-12-17

No compute or accuracy changes; published `0.1.0` parity and benchmark results still apply.

### Changed

- Tightened `geru-format` GPU transform role-list metadata validation against duplicate, empty, or disallowed entries and sanitized role names in error messages.
- Synced clippy cleanups across Vulkan, CUDA, runtime diagnostics, benchmark and parity binaries, and integration tests, and clarified benchmark host context in the README.

## [0.1.6] - 2026-12-15

No compute or accuracy changes; published `0.1.0` parity and benchmark results still apply.

### Changed

- Resolved clippy warnings and added safety documentation across the CPU SIMD kernel modules.

## [0.1.5] - 2026-12-14

No compute or accuracy changes; published `0.1.0` parity and benchmark results still apply.

### Changed

- Resolved clippy warnings and added safety documentation across the RoPE and GQA attention modules.

## [0.1.4] - 2026-12-13

No compute or accuracy changes; published `0.1.0` parity and benchmark results still apply.

### Changed

- Enabled `[workspace.lints.clippy]` inheritance across workspace crates and resolved clippy warnings in `geru-format` and `geru-pack`.

## [0.1.3] - 2026-12-12

No compute or accuracy changes; published `0.1.0` parity and benchmark results still apply.

### Changed

- Hardened the release workflow to build with path remapping and C-ABI export checks, run a `--doctor --self-test` smoke test, attach Sigstore build provenance attestations, and mark `v0.*` tags as GitHub pre-releases.
- Updated the Quick Start documentation for pre-built Windows and Linux release archives.

## [0.1.2] - 2026-12-12

### Added

- Tagged release workflow that builds Linux and Windows binaries (`geru`, `geru-pack`, and `geru_rt`) and publishes `SHA256SUMS.txt` checksums.

### Changed

- Updated CI matrix to target Linux and Windows with kernel tests and aligned VNNI pack audit checks.

## [0.1.1] - 2026-12-11

### Added

- GitHub Actions CI workflow running workspace checks, unit and integration tests, clippy, and formatting checks across Linux and Windows.

## [0.1.0] - 2026-12-07

Initial public pre-release.

### Added

- Standalone pure-Rust embedding runtime (`geru_rt`), built as both a Rust library and a C-compatible shared library (`cdylib`).
- `geru` CLI for single-request text embedding with plain and JSON output, thread selection, Matryoshka dimension truncation (`--mrl`), and `-V` / `--version`.
- Bounded memory streaming (`--max-ram-mb` and `--max-vram-mb`) so models larger than available RAM or VRAM can run within an explicit memory limit.
- Built-in pure-Rust tokenizer matching upstream HuggingFace tokenization without Python or external runtime dependencies.
- Hardware and environment diagnostics via `geru --doctor`, including a built-in `--self-test` numerical check and diagnostic log output (`--log-file`).
- Standalone `.geru` v0.1 container format with checksummed headers and structural validation before loading ([format specification](docs/geru-format.md)).
- `geru-pack` offline tool for converting local HuggingFace model directories into `.geru` files, along with `inspect`, `verify`, and `compare` commands.
- Validated support on Windows and Linux (x86-64) with AMD AVX-512 CPUs and NVIDIA CUDA (RTX 4090, using a standard NVIDIA driver with no CUDA Toolkit needed to build) across `microsoft/harrier-oss-v1-0.6b`, `Qwen/Qwen3-Embedding-4B`, and `Qwen/Qwen3-Embedding-8B`.

[Unreleased]: https://github.com/galidoc/geru/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/galidoc/geru/releases/tag/v0.2.0
[0.1.20]: https://github.com/galidoc/geru/releases/tag/v0.1.20
[0.1.19]: https://github.com/galidoc/geru/releases/tag/v0.1.19
[0.1.18]: https://github.com/galidoc/geru/releases/tag/v0.1.18
[0.1.17]: https://github.com/galidoc/geru/releases/tag/v0.1.17
[0.1.16]: https://github.com/galidoc/geru/releases/tag/v0.1.16
[0.1.15]: https://github.com/galidoc/geru/releases/tag/v0.1.15
[0.1.14]: https://github.com/galidoc/geru/releases/tag/v0.1.14
[0.1.13]: https://github.com/galidoc/geru/releases/tag/v0.1.13
[0.1.12]: https://github.com/galidoc/geru/releases/tag/v0.1.12
[0.1.11]: https://github.com/galidoc/geru/releases/tag/v0.1.11
[0.1.10]: https://github.com/galidoc/geru/releases/tag/v0.1.10
[0.1.9]: https://github.com/galidoc/geru/releases/tag/v0.1.9
[0.1.8]: https://github.com/galidoc/geru/releases/tag/v0.1.8
[0.1.7]: https://github.com/galidoc/geru/releases/tag/v0.1.7
[0.1.6]: https://github.com/galidoc/geru/releases/tag/v0.1.6
[0.1.5]: https://github.com/galidoc/geru/releases/tag/v0.1.5
[0.1.4]: https://github.com/galidoc/geru/releases/tag/v0.1.4
[0.1.3]: https://github.com/galidoc/geru/releases/tag/v0.1.3
[0.1.2]: https://github.com/galidoc/geru/releases/tag/v0.1.2
[0.1.1]: https://github.com/galidoc/geru/releases/tag/v0.1.1
[0.1.0]: https://github.com/galidoc/geru/releases/tag/v0.1.0
