// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Structured error types for strictly validated `.geru` container parsing, serialization,
//! scale sanitization, and filesystem trust-boundary checks.

use std::fmt;

/// Error returned when parsing, validating, or building a standalone `.geru` container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GeruFormatError {
    /// File is smaller than the mandatory 256-byte preamble or declared `total_file_byte_len`.
    TruncatedFile {
        actual_len: u64,
        expected_len: u64,
    },
    /// File has trailing unauthenticated bytes beyond `header.total_file_byte_len`.
    FileLengthMismatch {
        actual_len: u64,
        declared_len: u64,
    },
    /// File preamble does not start with `HEADER_MAGIC` (`GERU\x00\r\n\x1a`).
    InvalidMagic([u8; 8]),
    /// Trailing 64-byte footer does not end with `FOOTER_MAGIC` (`\x1a\n\r\x00UREG`).
    InvalidFooterMagic([u8; 8]),
    /// Trailing 64-byte footer structural/offset invariant failed.
    InvalidFooter(&'static str),
    /// Trailing 64-byte footer Castagnoli CRC32C check failed.
    FooterCrcMismatch {
        expected: u32,
        computed: u32,
    },
    /// Trailing 64-byte footer metadata SHA-256 echo does not match header `meta_sha256`.
    FooterDigestMismatch,
    /// Format version is unsupported (`version_major != 0 || version_minor != 1`).
    UnsupportedVersion {
        major: u16,
        minor: u16,
    },
    /// Declared `header_size` is invalid (`!= 256` for v0.1).
    InvalidHeaderSize(u32),
    /// Declared `page_align` is not a power of two in `[4096, 16_777_216]`.
    InvalidPageAlign(u32),
    /// Non-zero bytes found in reserved header fields or zero-padded inter-section slack.
    NonZeroReservedOrPadding(&'static str),
    /// Unsigned container (`FLAG_HAS_SIGNATURE == 0`) carries non-zero signature fields.
    UnexpectedSignatureBytes,
    /// Metadata Castagnoli CRC32C check failed.
    MetadataCrcMismatch {
        expected: u32,
        computed: u32,
    },
    /// Metadata FIPS 180-4 SHA-256 check failed.
    MetadataSha256Mismatch {
        expected: [u8; 32],
        computed: [u8; 32],
    },
    /// Tensor payload Castagnoli CRC32C check failed during full integrity verification.
    PayloadCrcMismatch {
        tensor_name: String,
        expected: u32,
        computed: u32,
    },
    /// Checked integer arithmetic overflow or `u64 -> usize` conversion failure.
    ArithmeticOverflow(&'static str),
    /// Section or count exceeds untrusted-input DoS resource limits before allocation.
    DosLimitExceeded {
        context: &'static str,
        value: u64,
        limit: u64,
    },
    /// Section ordering or boundary invariant violated (`header < kv < toc <= data <= file_end`).
    InvalidSectionBounds(&'static str),
    /// Invalid or non-UTF-8 identifier in KV key or tensor name (e.g., `..`, `/`, `\`, NUL).
    InvalidIdentifier {
        kind: &'static str,
        reason: String,
    },
    /// Duplicate KV metadata key encountered.
    DuplicateKvKey(String),
    /// Duplicate tensor name encountered in TOC.
    DuplicateTensorName(String),
    /// Malformed or truncated KV value stream.
    InvalidKvStream(String),
    /// Required or typed KV metadata field missing or has unexpected value type.
    MetadataSchemaError(String),
    /// Unrecognized `ModalityDomain` wire code.
    InvalidModalityDomain(u8),
    /// Unrecognized `TensorRole` wire code.
    InvalidTensorRole(u16),
    /// Unrecognized or reserved `StorageEncoding` wire code.
    UnsupportedEncoding(u8),
    /// Invalid tensor rank, zero/trailing dimensions, or negative layer index (`< -1`).
    InvalidTensorGeometry {
        tensor_name: String,
        reason: String,
    },
    /// Tensor `payload_offset` or section offset violates unconditional `page_align` (`4096 B`) rule.
    UnalignedPayload {
        tensor_name: String,
        offset: u64,
        required_align: u32,
    },
    /// Tensor `payload_byte_len` or scale sub-slice does not match exact shape/encoding geometry.
    PayloadSizeMismatch {
        tensor_name: String,
        declared: u64,
        expected: u64,
    },
    /// Invalid `scales_rel_offset` or `scales_byte_len` for quantized panel encoding.
    InvalidScaleBounds {
        tensor_name: String,
        scales_rel_offset: u64,
        scales_byte_len: u64,
        expected_rel_offset: u64,
        expected_byte_len: u64,
    },
    /// Two tensors share overlapping or duplicate `[payload_offset, payload_end)` byte intervals.
    OverlappingTensorPayloads {
        first_tensor: String,
        first_range: (u64, u64),
        second_tensor: String,
        second_range: (u64, u64),
    },
    /// `layers_region` alignment, bounds, or global-vs-layer separation violated.
    InvalidLayersRegion(String),
    /// Non-finite (`NaN` or `±Inf`) quantization scale detected (`PoisonedScale`).
    NonFiniteScale {
        tensor_name: String,
        element_index: usize,
        raw_bits: u32,
    },
    /// Out-of-bounds auxiliary integer weight sum detected in a unified tensor payload.
    InvalidAuxSum {
        tensor_name: String,
        element_index: usize,
        value: i64,
        max_abs: i64,
    },
    /// I/O or filesystem security guard error (stringified for `Clone + Eq` portability).
    IoError(String),
}

impl fmt::Display for GeruFormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedFile { actual_len, expected_len } => write!(
                f,
                "[GERU-SECURITY] truncated container: file is {} B, expected >= {} B",
                actual_len, expected_len
            ),
            Self::FileLengthMismatch { actual_len, declared_len } => write!(
                f,
                "[GERU-SECURITY] container size mismatch: actual {} B != declared {} B",
                actual_len, declared_len
            ),
            Self::InvalidMagic(m) => write!(
                f,
                "[GERU-SECURITY] invalid container header magic: {:02x?} (expected GERU\\x00\\r\\n\\x1a)",
                m
            ),
            Self::InvalidFooterMagic(m) => write!(
                f,
                "[GERU-SECURITY] invalid container footer magic: {:02x?} (expected \\x1a\\n\\r\\x00UREG)",
                m
            ),
            Self::InvalidFooter(ctx) => write!(f, "[GERU-SECURITY] invalid .geru footer: {}", ctx),
            Self::FooterCrcMismatch { expected, computed } => write!(
                f,
                "[GERU-SECURITY] footer CRC32C mismatch: footer={:#010x}, computed={:#010x}",
                expected, computed
            ),
            Self::FooterDigestMismatch => write!(
                f,
                "[GERU-SECURITY] footer metadata SHA-256 echo does not match header meta_sha256"
            ),
            Self::UnsupportedVersion { major, minor } => write!(
                f,
                "[GERU-SECURITY] unsupported container version {}.{} (expected major == 0, minor >= 1)",
                major, minor
            ),
            Self::InvalidHeaderSize(sz) => {
                write!(f, "[GERU-SECURITY] invalid header_size {} (expected 256)", sz)
            }
            Self::InvalidPageAlign(align) => write!(
                f,
                "[GERU-SECURITY] invalid page_align {} (must be power of two >= 4096)",
                align
            ),
            Self::NonZeroReservedOrPadding(ctx) => {
                write!(f, "[GERU-SECURITY] non-zero reserved/padding bytes in {}", ctx)
            }
            Self::UnexpectedSignatureBytes => write!(
                f,
                "[GERU-SECURITY] FLAG_HAS_SIGNATURE is unset but signer/signature fields are non-zero"
            ),
            Self::MetadataCrcMismatch { expected, computed } => write!(
                f,
                "[GERU-SECURITY] metadata CRC32C mismatch: header {:#010x} != computed {:#010x}",
                expected, computed
            ),
            Self::MetadataSha256Mismatch { .. } => {
                write!(f, "[GERU-SECURITY] metadata SHA-256 digest mismatch")
            }
            Self::PayloadCrcMismatch {
                tensor_name,
                expected,
                computed,
            } => write!(
                f,
                "[GERU-SECURITY] payload CRC32C mismatch in '{}': expected {:#010x}, computed {:#010x}",
                crate::sanitize::sanitize_for_terminal(tensor_name),
                expected,
                computed
            ),
            Self::ArithmeticOverflow(ctx) => {
                write!(f, "[GERU-SECURITY] checked arithmetic overflow in {}", ctx)
            }
            Self::DosLimitExceeded { context, value, limit } => write!(
                f,
                "[GERU-SECURITY] DoS cap exceeded in {}: {} > limit {}",
                context, value, limit
            ),
            Self::InvalidSectionBounds(ctx) => {
                write!(f, "[GERU-SECURITY] invalid section bounds: {}", ctx)
            }
            Self::InvalidIdentifier { kind, reason } => {
                write!(
                    f,
                    "[GERU-SECURITY] invalid {} identifier: {}",
                    kind,
                    crate::sanitize::sanitize_for_terminal(reason)
                )
            }
            Self::DuplicateKvKey(k) => write!(
                f,
                "[GERU-SECURITY] duplicate KV key '{}'",
                crate::sanitize::sanitize_for_terminal(k)
            ),
            Self::DuplicateTensorName(n) => {
                write!(
                    f,
                    "[GERU-SECURITY] duplicate tensor name '{}'",
                    crate::sanitize::sanitize_for_terminal(n)
                )
            }
            Self::InvalidKvStream(msg) => write!(
                f,
                "[GERU-SECURITY] invalid KV stream: {}",
                crate::sanitize::sanitize_for_terminal(msg)
            ),
            Self::MetadataSchemaError(msg) => {
                write!(
                    f,
                    "[GERU-FORMAT] metadata schema error: {}",
                    crate::sanitize::sanitize_for_terminal(msg)
                )
            }
            Self::InvalidModalityDomain(v) => {
                write!(f, "[GERU-SECURITY] invalid ModalityDomain wire tag {}", v)
            }
            Self::InvalidTensorRole(v) => {
                write!(f, "[GERU-SECURITY] invalid TensorRole wire tag {}", v)
            }
            Self::UnsupportedEncoding(v) => {
                write!(f, "[GERU-SECURITY] unsupported StorageEncoding wire tag {}", v)
            }
            Self::InvalidTensorGeometry { tensor_name, reason } => write!(
                f,
                "[GERU-SECURITY] invalid geometry for tensor '{}': {}",
                crate::sanitize::sanitize_for_terminal(tensor_name),
                crate::sanitize::sanitize_for_terminal(reason)
            ),
            Self::UnalignedPayload {
                tensor_name,
                offset,
                required_align,
            } => write!(
                f,
                "[GERU-SECURITY] unaligned tensor '{}': offset {:#x} is not {}-byte aligned",
                crate::sanitize::sanitize_for_terminal(tensor_name),
                offset,
                required_align
            ),
            Self::PayloadSizeMismatch {
                tensor_name,
                declared,
                expected,
            } => write!(
                f,
                "[GERU-SECURITY] payload size mismatch for '{}': declared {} B != expected {} B",
                crate::sanitize::sanitize_for_terminal(tensor_name),
                declared,
                expected
            ),
            Self::InvalidScaleBounds {
                tensor_name,
                scales_rel_offset,
                scales_byte_len,
                expected_rel_offset,
                expected_byte_len,
            } => write!(
                f,
                "[GERU-SECURITY] invalid scale sub-range for '{}': got ({}, {}), expected ({}, {})",
                crate::sanitize::sanitize_for_terminal(tensor_name),
                scales_rel_offset,
                scales_byte_len,
                expected_rel_offset,
                expected_byte_len
            ),
            Self::OverlappingTensorPayloads {
                first_tensor,
                first_range,
                second_tensor,
                second_range,
            } => write!(
                f,
                "[GERU-SECURITY] overlapping tensor payloads: '{}' [{:#x}..{:#x}) overlaps '{}' [{:#x}..{:#x})",
                crate::sanitize::sanitize_for_terminal(first_tensor),
                first_range.0,
                first_range.1,
                crate::sanitize::sanitize_for_terminal(second_tensor),
                second_range.0,
                second_range.1
            ),
            Self::InvalidLayersRegion(msg) => {
                write!(
                    f,
                    "[GERU-SECURITY] invalid layers_region: {}",
                    crate::sanitize::sanitize_for_terminal(msg)
                )
            }
            Self::NonFiniteScale {
                tensor_name,
                element_index,
                raw_bits,
            } => write!(
                f,
                "[GERU-SECURITY] poisoned non-finite scale in '{}' at index {} (bits={:#010x})",
                crate::sanitize::sanitize_for_terminal(tensor_name),
                element_index,
                raw_bits
            ),
            Self::InvalidAuxSum {
                tensor_name,
                element_index,
                value,
                max_abs,
            } => write!(
                f,
                "[GERU-SECURITY] out-of-range aux sum in '{}' at index {} (value={}, max_abs={})",
                crate::sanitize::sanitize_for_terminal(tensor_name),
                element_index,
                value,
                max_abs
            ),
            Self::IoError(msg) => write!(
                f,
                "[GERU-IO] {}",
                crate::sanitize::sanitize_for_terminal(msg)
            ),
        }
    }
}

impl std::error::Error for GeruFormatError {}

impl From<std::io::Error> for GeruFormatError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError(err.to_string())
    }
}
