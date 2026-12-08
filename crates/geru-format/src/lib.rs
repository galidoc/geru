// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! # `geru-format`: Standalone Multimodal `.geru` Binary Container Specification (v0.1)
//!
//! Pure-`std` Rust specification crate with **zero external dependencies**:
//! - **Container (`.geru` v0.1)**: 256-byte preamble (`GeruHeader`, `HEADER_MAGIC`), typed KV metadata
//!   (`GeruKvValue` + `GeneralMetadataSpec` / `TextModalitySpec` / `TokenizerMetadataSpec` /
//!   `VisionModalitySpec` / `AudioModalitySpec`), multimodal tensor TOC (`GeruTensorEntry`),
//!   and 64-byte authenticated footer (`GeruFooter`, inverse `FOOTER_MAGIC`).
//! - **Integrity (`checksum`)**: Castagnoli CRC32C (software slice-by-8 + SSE4.2 hardware) and
//!   FIPS 180-4 SHA-256.
//! - **Scale Sanitization (`sanitize`)**: AVX2/scalar finite-scale guards (`NaN`/`±Inf` defense)
//!   for `Rowq8` `f32`, `Blockq8` `f16`, and `Q8_0` `f16` block scales.
//! - **Filesystem Guards (`fs_guard`)**: Symlink/reparse-point refusal and `CREATE_NEW` staging.

#![deny(unsafe_op_in_unsafe_fn)]

pub mod checksum;
pub mod container;
pub mod error;
pub mod fs_guard;
pub mod metadata;
pub mod sanitize;

pub use checksum::{
    crc32c, crc32c_append, crc32c_append_software, crc32c_slices, ct_eq_32, sha256,
    sha256_slices, Sha256Hasher,
};
pub use container::{
    plan_layers_region_vram_stats, reseal_container_metadata, serialize_toc, GeruContainerView,
    GeruContainerWriter, GeruFooter, GeruHeader, GeruStreamingWriter, GeruTensorEntry,
    GeruTensorPlan, ModalityDomain, StorageEncoding, TensorRole, DEFAULT_PAGE_ALIGN,
    FLAG_AUDIO_ENCODER, FLAG_GPU_DMA_READY, FLAG_HAS_SIGNATURE, FLAG_LAYER_GROUPED_4K,
    FLAG_MRL_SUPPORTED, FLAG_MULTIMODAL_PROJECTOR, FLAG_TEXT_BACKBONE, FLAG_VISION_ENCODER,
    FOOTER_MAGIC, FOOTER_SIZE, FORMAT_VERSION_MAJOR, FORMAT_VERSION_MINOR, HEADER_MAGIC,
    HEADER_SIZE, MAX_LAYER_INDEX, MAX_NAME_LEN, MAX_PAGE_ALIGN, MAX_TENSORS,
    MAX_TOC_SECTION_BYTES, MIN_TOC_ENTRY_WIRE_BYTES, MODALITY_AUDIO, MODALITY_FUSION,
    MODALITY_IMAGE, MODALITY_TEXT, MODALITY_VIDEO,
};
pub use error::GeruFormatError;
pub use fs_guard::{
    commit_tmp_atomic, commit_tmp_no_clobber, create_dir_all_checked, create_exclusive_tmp_file,
    create_unique_tmp_file, reject_ancestor_symlinks, reject_if_symlink,
};
pub use metadata::{
    keys, parse_kv_table, serialize_kv_table, validate_identifier, validate_tensor_name,
    AudioModalitySpec, GeneralMetadataSpec, GeruKvValue, GpuModalitySpec, GpuTransformSpec,
    TextModalitySpec, TokenizerMetadataSpec, VisionModalitySpec, LAYOUT_GPU_FAST_ROW,
    LAYOUT_GPU_FAST_ROW_SMOOTH, LAYOUT_GROUP128_STRICT, LAYOUT_UNIFIED_FAST_ROW, MAX_KV_ARRAY_LEN,
    MAX_KV_COUNT, MAX_KV_KEY_LEN, MAX_KV_SECTION_BYTES, MIN_KV_ENTRY_WIRE_BYTES,
};
pub use sanitize::{
    sanitize_for_terminal, validate_bf16_scales_bytes, validate_f16_scales_bytes,
    validate_f32_scales_bytes, validate_f32_scales_slice, validate_q8_0_blocks_scales,
    ScaleSanitizeViolation,
};
