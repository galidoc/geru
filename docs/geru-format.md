# `.geru` Container Format Specification (`v0.1`)

**Status:** Pre-release specification (`v0.1`, may still change before `v1.0`)  
**Endianness:** Little-Endian (`LE`) across all scalar fields, array elements, weight panels, and checksums  
**Specification Crate:** `crates/geru-format` (pure Rust `std`, zero external dependencies)  
**Offline Tooling:** `tools/geru-pack` (`convert`, `inspect`, `verify`, `compare`)

A `.geru` file is a single, read-only, memory-mappable model container that packages metadata, tokenizer tables, and pre-packed weights for fast CPU and GPU inference. Pre-packing offline lets the runtime open models directly without JSON parsing or disk cache writes.

---

## 1. Workspace Layout

GERu separates the container specification, runtime inference, and offline model conversion into three workspace crates so the runtime never needs JSON parsers or HuggingFace checkpoint loaders:

```text
geru/
├── crates/geru-format/    # Container wire format, validation, and checksums (0 dependencies)
├── src/ (geru_rt)         # Read-only CPU and GPU inference runtime
└── tools/geru-pack/       # Offline converter, inspector, verifier, and format comparator
```

`geru_rt` never writes disk caches when opening models (optional `.gguf` inputs are repacked in memory only), and building with `--no-default-features` additionally drops the optional `serde_json` dependency used by the CLI tools.

---

## 2. Binary File Layout

A `.geru` file stores metadata, embedded tokenizer tables, global weights, pre-packed layer weights, and a 64-byte trailing footer in a single memory-mappable container:

| Offset Range | Section |
| :--- | :--- |
| `[0 .. 256)` | `GeruHeader` (256 B preamble, `HEADER_MAGIC`) |
| `[kv_offset .. kv_offset + kv_byte_len)` | Typed Binary KV Metadata Table (sorted) |
| `[toc_offset .. toc_offset + toc_byte_len)` | Tensor Table of Contents (`tensor_count` entries) |
| `[toc_offset + toc_byte_len .. data_section_offset)` | Zero-filled padding up to `page_align` (4096 B) |
| `[data_section_offset .. layers_region_offset)` | Global Tensor Region (`layer_index == -1`, 4096 B aligned), e.g., `token_embd.weight` (BF16), `output_norm.weight` (F32) |
| `[layers_region_offset .. footer_offset)` | Contiguous Layer Region (`layer_index >= 0`, 4096 B aligned), monotonic by `(modality, layer_index)` |
| `[footer_offset .. total_file_byte_len)` | `GeruFooter` (64 B trailer, `FOOTER_MAGIC`) |

### Why Global and Layer Regions Are Separated

Separating global tensors (`token_embd.weight`, `output_norm.weight`, and 1D per-layer norm weights) from `[layers_region_offset .. +layers_region_byte_len)` lets the runtime manage memory cleanly in both full-resident and streaming modes:

- **Full-resident execution:** Layer weights are kept resident (via `VirtualLock` on Windows or `MADV_WILLNEED` prefetching on Linux) while embedding tables demand-page only the token rows used by the prompt.
- **Bounded-memory streaming:** When `--max-ram-mb` or `--max-vram-mb` is set below full model size, a prefix of layers stays resident while remaining layers stream through a bounded ring buffer and cold vocabulary pages are trimmed as needed.

---

### 2.1 `GeruHeader` (256 Bytes)

| Offset | Size | Type | Field | Validation Rule |
|---:|---:|:---|:---|:---|
| `0..8` | `8 B` | `[u8; 8]` | `magic` | Exact `HEADER_MAGIC`: `*b"GERU\x00\r\n\x1a"` |
| `8..10` | `2 B` | `u16` | `version_major` | Must equal `0` |
| `10..12` | `2 B` | `u16` | `version_minor` | Must equal `1` in `v0.1` |
| `12..16` | `4 B` | `u32` | `header_size` | Must equal `256` |
| `16..20` | `4 B` | `u32` | `flags` | Bitmask (`FLAG_TEXT_BACKBONE`..`FLAG_GPU_DMA_READY`) |
| `20..24` | `4 B` | `u32` | `modality_mask` | Active modalities (`0x01` Text; bits `0x02`, `0x04`, `0x08`, `0x10` reserved for future use) |
| `24..28` | `4 B` | `u32` | `page_align` | Power of two in `[4096, 16_777_216]` (default `4096`) |
| `28..32` | `4 B` | `u32` | `kv_count` | Number of KV records (`<= 4,096`) |
| `32..40` | `8 B` | `u64` | `kv_offset` | Byte offset of KV table (`== 256`) |
| `40..48` | `8 B` | `u64` | `kv_byte_len` | Byte length of KV table (`<= 64 MiB`) |
| `48..56` | `8 B` | `u64` | `toc_offset` | Byte offset of Tensor TOC (`== kv_offset + kv_byte_len`) |
| `56..64` | `8 B` | `u64` | `toc_byte_len` | Byte length of Tensor TOC (`<= 16 MiB`) |
| `64..68` | `4 B` | `u32` | `tensor_count` | Number of TOC entries (`1..=16,384`) |
| `68..72` | `4 B` | `u32` | `meta_crc32c` | Castagnoli CRC32C over canonical header + KV + TOC |
| `72..80` | `8 B` | `u64` | `data_section_offset` | First payload offset (`toc_end` rounded up to `page_align`) |
| `80..88` | `8 B` | `u64` | `layers_region_offset` | Start of `layer_index >= 0` region (`% page_align == 0`) |
| `88..96` | `8 B` | `u64` | `layers_region_byte_len` | Byte length of layer region + inter-tensor padding (`% page_align == 0`; `layers_region_offset == 0` when empty) |
| `96..104` | `8 B` | `u64` | `total_file_byte_len` | Exact file byte length (`footer_offset + 64`) |
| `104..108` | `4 B` | `u32` | `_reserved0` | Must be `0` in `v0.1` |
| `108..140` | `32 B` | `[u8; 32]` | `meta_sha256` | SHA-256 over canonical header + KV + TOC |
| `140..172` | `32 B` | `[u8; 32]` | `source_manifest_sha256` | Provenance digest of source config and weight inventory |
| `172..188` | `16 B` | `[u8; 16]` | `signer_key_id` | Reserved for future Ed25519 key ID (zero if unsigned) |
| `188..252` | `64 B` | `[u8; 64]` | `signature_ed25519` | Reserved for future Ed25519 signature (`FLAG_HAS_SIGNATURE`) |
| `252..256` | `4 B` | `[u8; 4]` | `_reserved_tail` | Must be `[0; 4]` in `v0.1` |

Active `flags` bits include `0x01` (`FLAG_TEXT_BACKBONE`), `0x10` (`FLAG_MRL_SUPPORTED`), `0x40` (`FLAG_LAYER_GROUPED_4K`), and `0x80` (`FLAG_GPU_DMA_READY`). Bits `0x02` (`FLAG_VISION_ENCODER`), `0x04` (`FLAG_AUDIO_ENCODER`), `0x08` (`FLAG_MULTIMODAL_PROJECTOR`), and `0x20` (`FLAG_HAS_SIGNATURE`) are reserved for future extensions. In `v0.1`, Ed25519 signature verification is not yet implemented (`geru-pack verify` rejects files with `FLAG_HAS_SIGNATURE` set, while `v0.1` runtime open ignores the reserved signature bytes).

---

### 2.2 Typed Binary KV Metadata

Canonical writers emit entries in `[kv_offset .. kv_offset + kv_byte_len)` sorted lexicographically by key with no JSON (parsers reject duplicate keys):

```text
[key_len: u16 LE] [key_utf8: key_len B] [type_tag: u8] [value_payload ...]
```

- **Key Rules:** Non-empty ASCII (`1..=256 B`), restricted to `[A-Za-z0-9._-]`, no leading `.`/`-`, no trailing `.`, no `..`, and no duplicates.
- **Type Tags:** `1` (`U32`), `2` (`I32`), `3` (`U64`), `4` (`I64`), `5` (`F32`), `6` (`F64`), `7` (`Bool`, strictly `0` or `1`), `8` (`String`), `9` (`Bytes`), `10` (`ArrayString`), `11` (`ArrayI32`), `12` (`ArrayU32`), `13` (`ArrayF32`), `14` (`ArrayU64`).

| Namespace | Purpose |
|:---|:---|
| `general.*` | Model family, task, name, and source format metadata |
| `text.*` | Layer dimensions, RoPE/norm hyperparameters, pooling mode, `mrl_dims` (supported Matryoshka truncated output dimensions) |
| `tokenizer.*` | Embedded BPE, WordPiece, or SentencePiece Unigram vocabularies and special tokens |
| `geru.*` / `gpu.*` | Quantization layout (`"unified_fast_row"` default shared CPU/GPU row-wise layout, or `"group128_strict"` 128-element group layout via `--no-fast-per-row`), alignment, and transform metadata |
| `vision.*` / `audio.*` | Reserved metadata schemas for future non-text modalities |

---

### 2.3 Tensor TOC (`GeruTensorEntry`) & Encodings

Each TOC entry is a `u16` length-prefixed ASCII name (`1..=256 B`) followed by a fixed **100-byte** descriptor (`>= 103 B` per entry):

| Tail Offset | Size | Type | Field | Description |
|---:|---:|:---|:---|:---|
| `0` | `1 B` | `u8` | `modality` | `0=SharedGlobal`, `1=TextBackbone` (`2..=6` reserved) |
| `1` | `1 B` | `u8` | `encoding` | `StorageEncoding` code (see below) |
| `2..4` | `2 B` | `u16` | `role` | Tensor role (`TokenEmbd`, `AttnQ/K/V/Out`, `FfnGate/Up/Down`, norms, `FfnGateUpTwin` paired feed-forward gate/up projection, etc.) |
| `4..8` | `4 B` | `i32` | `layer_index` | `-1` for global tensors; `0..layer_count-1` for layer tensors (`<= 4,096`) |
| `8` | `1 B` | `u8` | `n_dims` | Active rank in `1..=6` |
| `9..12` | `3 B` | `[u8; 3]` | `_pad` | Zero in `v0.1` |
| `12..60` | `48 B` | `[u64; 6]` | `dims` | Tensor shape (`dims[0] = in_dim` for 2D weights); trailing entries must be `0` |
| `60..68` | `8 B` | `u64` | `payload_offset` | Absolute file offset (`>= data_section_offset`, `% page_align == 0`) |
| `68..76` | `8 B` | `u64` | `payload_byte_len` | Exact byte count matching expected encoding geometry |
| `76..84` | `8 B` | `u64` | `scales_rel_offset` | Relative offset of trailing scale/sum stream (`0` if none) |
| `84..92` | `8 B` | `u64` | `scales_byte_len` | Byte length of trailing scale/sum stream (`0` if none) |
| `92..96` | `4 B` | `u32` | `payload_crc32c` | Castagnoli CRC32C of `[payload_offset .. +payload_byte_len)` |
| `96..100` | `4 B` | `u32` | `_pad2` | Zero in `v0.1` |

#### `StorageEncoding` Codes

| Code | Variant | Usage |
|---:|:---|:---|
| `0..=3` | `F32`, `F16`, `BF16`, `Q8_0` | Norms/biases (`F32`), lossless token embeddings (`BF16`), and standard float/Q8 tensors |
| `4`, `5` | `Rowq8TetradU8F32`, `Blockq8TetradU8F16` | 4-row packed CPU panels (used for unaligned fallback cases) |
| `6..=7` | *(unassigned)* | Reserved; rejected in `v0.1` |
| `8` | `GpuTcI8Row` | GPU 16-row row-wise tiles (also the GPU-facing prefix of `UnifiedI8Row`) |
| `9` | `GpuTcI8Group128` | GPU 16-row 128-element group tiles used in `"group128_strict"` (`--no-fast-per-row`) |
| `10` | `UnifiedI8Row` | **Default** (`"unified_fast_row"`): shared CPU+GPU layout for Q/K/V, output, gate, and up projections |
| `11` | `UnifiedI8RowG128Aux` | **Default** (`"unified_fast_row"`): shared CPU+GPU layout with per-128 group sums for FFN down projections |

---

### 2.4 `GeruFooter` (64 Bytes)

Placed at `[total_file_byte_len - 64 .. total_file_byte_len)`:

| Offset | Size | Type | Field | Validation Rule |
|---:|---:|:---|:---|:---|
| `0..4` | `4 B` | `u32` | `footer_size` | Must equal `64` |
| `4..8` | `4 B` | `u32` | `_reserved0` | Must be `0` in `v0.1` |
| `8..16` | `8 B` | `u64` | `footer_offset` | Must equal `total_file_byte_len - 64` (`% page_align == 0`) |
| `16..48` | `32 B` | `[u8; 32]` | `meta_sha256` | Copy of `GeruHeader::meta_sha256` checked in constant time |
| `48..52` | `4 B` | `u32` | `footer_crc32c` | Castagnoli CRC32C over footer slices `0..48` and `52..64` |
| `52..56` | `4 B` | `[u8; 4]` | `_reserved1` | Must be `[0; 4]` in `v0.1` |
| `56..64` | `8 B` | `[u8; 8]` | `magic` | Exact `FOOTER_MAGIC`: `*b"\x1a\n\r\x00UREG"` (byte-inverted `HEADER_MAGIC`) |

---

## 3. Validation & Security Model

Every `.geru` file is parsed as untrusted input:

- **Overflow & Allocation Guards:** Offsets, lengths, and dimension products use checked arithmetic (`checked_add`, `checked_mul`, `usize::try_from`), hard metadata caps, and bounds checks against the file length before allocating vectors.
- **Structural & Alignment Checks:** Verifies exact section ordering, zero metadata padding, pairwise disjoint `[payload_offset, +payload_byte_len)` spans, and `page_align` alignment (default `4096 B`) on all tensor payloads and the footer.
- **Finite-Scale Sanitization:** Rejects `NaN` and `±Inf` 1D norms/biases at open across all backends, and validates quantized GEMM weight scales offline during `geru-pack convert`/`verify` and at runtime on CPU and Vulkan (at open when fully resident, or on first load of each layer when streaming; runtime GEMM scale validation on the CUDA upload path is not yet enforced in `v0.1`).
- **Dual-End Integrity:** Runtime open validates `meta_crc32c`, constant-time `meta_sha256`, and `GeruFooter`; `geru-pack verify` additionally checks every tensor's `payload_crc32c` and (with `--source`) `source_manifest_sha256`.
- **Safe File Handling:** `geru-pack` refuses symlinks/reparse points and writes atomically via exclusive temporary files in the target directory, flushing them to disk before renaming. On Windows, runtime readers open weight files with `FILE_SHARE_READ` only.

### Security Scope & Limitations

- **Checksums detect corruption, not tampering:** Because a local writer can recompute unauthenticated hashes, trust requires verifying downloaded files via out-of-band checksums (or comparing `source_manifest_sha256` against the upstream model) or future `Ed25519` signatures (`FLAG_HAS_SIGNATURE`).
- **Inert padding:** Unindexed alignment bytes outside declared tensor ranges are never executed or parsed.
- **OS host boundary:** On POSIX hosts (which lack Windows share locks), memory-mapped zero-copy loading relies on standard OS file permissions to prevent external file modification before or during execution.

---

## 4. `geru-pack` CLI Reference

```bash
# Convert a local HuggingFace Safetensors directory (default unified layout)
cargo run --release -p geru-pack -- convert <hf-model-dir> -o model.geru

# Optional: disable default unified row packing and use strict group-128 layout
cargo run --release -p geru-pack -- convert <hf-model-dir> --no-fast-per-row -o model-strict.geru

# Inspect header, regions, KV metadata, and tensor table
cargo run --release -p geru-pack -- inspect model.geru

# Full integrity verification (header/footer SHA-256 + every tensor CRC32C)
cargo run --release -p geru-pack -- verify model.geru --source <hf-model-dir>

# Compare quantized tensor fidelity against a reference GGUF file
cargo run --release -p geru-pack -- compare model.geru <reference.gguf>
```
