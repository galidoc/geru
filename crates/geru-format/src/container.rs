// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Standalone `.geru` v0.1 multimodal binary container preamble (`GeruHeader`, exact 256 B),
//! tensor table-of-contents (`GeruTensorEntry`), builder (`GeruContainerWriter`),
//! trailing authenticated footer (`GeruFooter`, exact 64 B), and strictly validated reader/validator
//! (`GeruContainerView`).
//!
//! ## Wire Layout (`.geru` v0.1, Little-Endian)
//!
//! ```text
//! [0 .. 256)                             : GeruHeader (256 B fixed preamble, magic = GERU\x00\r\n\x1a)
//! [kv_offset .. kv_offset + kv_byte_len) : Typed Binary KV Table (kv_count entries)
//! [toc_offset .. toc_offset + toc_len)   : Multimodal Tensor TOC (tensor_count entries)
//! [toc_end .. data_section_offset)       : Zero-filled pad up to page_align (4096 B)
//! [data_section_offset .. footer_offset) : 4096 B page-aligned tensor payloads (zero-padded to page_align)
//!   |- global tensors (layer_index == -1, e.g. token_embd, output_norm, projectors)
//!   |- [layers_region_offset .. +layers_region_byte_len) : contiguous 4096 B aligned layer blocks
//! [footer_offset .. total_file_byte_len) : GeruFooter (64 B, ends with inverse magic = \x1a\n\r\x00UREG)
//! ```

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::Path;

use crate::checksum::{crc32c, crc32c_slices, ct_eq_32, sha256_slices};
use crate::error::GeruFormatError;
use crate::fs_guard::{
    commit_tmp_atomic, commit_tmp_no_clobber, create_unique_tmp_file, reject_if_symlink,
};
use crate::metadata::{parse_kv_table, serialize_kv_table, validate_tensor_name, GeruKvValue};
use crate::sanitize::{
    validate_bf16_scales_bytes, validate_f16_scales_bytes, validate_f32_scales_bytes,
    validate_q8_0_blocks_scales,
};

/// 8-byte generic magic identifier at the start of every `.geru` container (`b"GERU\x00\r\n\x1a"`).
/// Decoupled from version numbers (`version_major`/`version_minor` live in `GeruHeader`), while
/// `\x00\r\n\x1a` immediately detects accidental ASCII text/CRLF mangling or truncation.
pub const HEADER_MAGIC: [u8; 8] = *b"GERU\x00\r\n\x1a";

/// 8-byte inverse magic identifier at the very end (`[total_len - 8 .. total_len)`) of every
/// `.geru` container (`b"\x1a\n\r\x00UREG"`, exact byte-for-byte inverse of `HEADER_MAGIC`).
pub const FOOTER_MAGIC: [u8; 8] = *b"\x1a\n\r\x00UREG";

/// Format major version (`0` for pre-release -- readers MUST reject `version_major != 0`).
pub const FORMAT_VERSION_MAJOR: u16 = 0;

/// Format minor version (`1` -- pre-release readers enforce exact `0.1`).
pub const FORMAT_VERSION_MINOR: u16 = 1;

/// Exact byte length of `GeruHeader` in v0.1.
pub const HEADER_SIZE: u32 = 256;

/// Exact byte length of `GeruFooter` in v0.1 (single 64-byte CPU cacheline).
pub const FOOTER_SIZE: u32 = 64;

/// Default OS virtual-memory page alignment (`4096` bytes).
pub const DEFAULT_PAGE_ALIGN: u32 = 4096;

/// Maximum permitted `page_align` (`16 MiB`).
pub const MAX_PAGE_ALIGN: u32 = 16 * 1024 * 1024;

/// Maximum number of tensors permitted in a single `.geru` container (`16,384`).
pub const MAX_TENSORS: usize = 16_384;

/// Maximum non-negative `layer_index` permitted in a `.geru` container (`4,096`).
pub const MAX_LAYER_INDEX: i32 = 4_096;

/// Maximum UTF-8 byte length of a tensor name (`256`).
pub const MAX_NAME_LEN: usize = 256;

/// Maximum byte size of the serialized Tensor TOC section (`16 MiB`).
pub const MAX_TOC_SECTION_BYTES: u64 = 16 * 1024 * 1024;

/// Minimum wire byte size of a single `GeruTensorEntry` (`u16` name_len + `1 B` name + `100 B` body).
pub const MIN_TOC_ENTRY_WIRE_BYTES: u64 = 103;

// Container bitflags (`GeruHeader::flags`)
pub const FLAG_TEXT_BACKBONE: u32 = 1 << 0;
pub const FLAG_VISION_ENCODER: u32 = 1 << 1;
pub const FLAG_AUDIO_ENCODER: u32 = 1 << 2;
pub const FLAG_MULTIMODAL_PROJECTOR: u32 = 1 << 3;
pub const FLAG_MRL_SUPPORTED: u32 = 1 << 4;
pub const FLAG_HAS_SIGNATURE: u32 = 1 << 5;
pub const FLAG_LAYER_GROUPED_4K: u32 = 1 << 6;
/// Layers region tensors are page-aligned (`4096 B`) and panel/scale-aligned for zero-copy GPU DMA upload.
pub const FLAG_GPU_DMA_READY: u32 = 1 << 7;

// Active modality bitmask (`GeruHeader::modality_mask`)
pub const MODALITY_TEXT: u32 = 1 << 0;
pub const MODALITY_IMAGE: u32 = 1 << 1;
pub const MODALITY_AUDIO: u32 = 1 << 2;
pub const MODALITY_VIDEO: u32 = 1 << 3;
pub const MODALITY_FUSION: u32 = 1 << 4;

const KNOWN_FLAGS_MASK: u32 = FLAG_TEXT_BACKBONE
    | FLAG_VISION_ENCODER
    | FLAG_AUDIO_ENCODER
    | FLAG_MULTIMODAL_PROJECTOR
    | FLAG_MRL_SUPPORTED
    | FLAG_HAS_SIGNATURE
    | FLAG_LAYER_GROUPED_4K
    | FLAG_GPU_DMA_READY;
const KNOWN_MODALITY_MASK: u32 =
    MODALITY_TEXT | MODALITY_IMAGE | MODALITY_AUDIO | MODALITY_VIDEO | MODALITY_FUSION;

// Header field byte offsets for canonical hashing / resealing
const OFF_META_CRC32C: usize = 68;
const OFF_META_SHA256: usize = 108;
const OFF_SIGNATURE_ED25519: usize = 188;

/// 256-byte little-endian container preamble (`GeruHeader`).
///
/// Byte layout:
/// - `0..8`    : `magic` (`*b"GERU\x00\r\n\x1a"`)
/// - `8..10`   : `version_major` (`u16`, `0`)
/// - `10..12`  : `version_minor` (`u16`, `1`)
/// - `12..16`  : `header_size` (`u32`, `256`)
/// - `16..20`  : `flags` (`u32`)
/// - `20..24`  : `modality_mask` (`u32`)
/// - `24..28`  : `page_align` (`u32`, power of two `>= 4096`)
/// - `28..32`  : `kv_count` (`u32`)
/// - `32..40`  : `kv_offset` (`u64`)
/// - `40..48`  : `kv_byte_len` (`u64`)
/// - `48..56`  : `toc_offset` (`u64`)
/// - `56..64`  : `toc_byte_len` (`u64`)
/// - `64..68`  : `tensor_count` (`u32`)
/// - `68..72`  : `meta_crc32c` (`u32`)
/// - `72..80`  : `data_section_offset` (`u64`)
/// - `80..88`  : `layers_region_offset` (`u64`)
/// - `88..96`  : `layers_region_byte_len` (`u64`)
/// - `96..104` : `total_file_byte_len` (`u64`, equals `footer_offset + FOOTER_SIZE`)
/// - `104..108`: `_reserved0` (`u32`, zero in v0.1)
/// - `108..140`: `meta_sha256` (`[u8; 32]`)
/// - `140..172`: `source_manifest_sha256` (`[u8; 32]`)
/// - `172..188`: `signer_key_id` (`[u8; 16]`)
/// - `188..252`: `signature_ed25519` (`[u8; 64]`)
/// - `252..256`: `_reserved_tail` (`[u8; 4]`, zero in v0.1)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeruHeader {
    pub magic: [u8; 8],
    pub version_major: u16,
    pub version_minor: u16,
    pub header_size: u32,
    pub flags: u32,
    pub modality_mask: u32,
    pub page_align: u32,
    pub kv_count: u32,
    pub kv_offset: u64,
    pub kv_byte_len: u64,
    pub toc_offset: u64,
    pub toc_byte_len: u64,
    pub tensor_count: u32,
    pub meta_crc32c: u32,
    pub data_section_offset: u64,
    pub layers_region_offset: u64,
    pub layers_region_byte_len: u64,
    pub total_file_byte_len: u64,
    pub _reserved0: u32,
    pub meta_sha256: [u8; 32],
    pub source_manifest_sha256: [u8; 32],
    pub signer_key_id: [u8; 16],
    pub signature_ed25519: [u8; 64],
    pub _reserved_tail: [u8; 4],
}

impl GeruHeader {
    /// Encodes `GeruHeader` into its exact 256-byte little-endian wire representation.
    pub fn to_bytes(&self) -> [u8; 256] {
        let mut b = [0u8; 256];
        b[0..8].copy_from_slice(&self.magic);
        b[8..10].copy_from_slice(&self.version_major.to_le_bytes());
        b[10..12].copy_from_slice(&self.version_minor.to_le_bytes());
        b[12..16].copy_from_slice(&self.header_size.to_le_bytes());
        b[16..20].copy_from_slice(&self.flags.to_le_bytes());
        b[20..24].copy_from_slice(&self.modality_mask.to_le_bytes());
        b[24..28].copy_from_slice(&self.page_align.to_le_bytes());
        b[28..32].copy_from_slice(&self.kv_count.to_le_bytes());
        b[32..40].copy_from_slice(&self.kv_offset.to_le_bytes());
        b[40..48].copy_from_slice(&self.kv_byte_len.to_le_bytes());
        b[48..56].copy_from_slice(&self.toc_offset.to_le_bytes());
        b[56..64].copy_from_slice(&self.toc_byte_len.to_le_bytes());
        b[64..68].copy_from_slice(&self.tensor_count.to_le_bytes());
        b[68..72].copy_from_slice(&self.meta_crc32c.to_le_bytes());
        b[72..80].copy_from_slice(&self.data_section_offset.to_le_bytes());
        b[80..88].copy_from_slice(&self.layers_region_offset.to_le_bytes());
        b[88..96].copy_from_slice(&self.layers_region_byte_len.to_le_bytes());
        b[96..104].copy_from_slice(&self.total_file_byte_len.to_le_bytes());
        b[104..108].copy_from_slice(&self._reserved0.to_le_bytes());
        b[108..140].copy_from_slice(&self.meta_sha256);
        b[140..172].copy_from_slice(&self.source_manifest_sha256);
        b[172..188].copy_from_slice(&self.signer_key_id);
        b[188..252].copy_from_slice(&self.signature_ed25519);
        b[252..256].copy_from_slice(&self._reserved_tail);
        b
    }

    /// Returns the canonicalized 256-byte header image used for `meta_crc32c` and `meta_sha256`
    /// (`meta_crc32c`, `meta_sha256`, and `signature_ed25519` zeroed; `signer_key_id` retained
    /// inside the hash so key-substitution attacks cannot swap key IDs under an existing digest).
    pub fn canonical_bytes_for_hash(raw_header: &[u8; 256]) -> [u8; 256] {
        let mut c = *raw_header;
        c[OFF_META_CRC32C..OFF_META_CRC32C + 4].fill(0);
        c[OFF_META_SHA256..OFF_META_SHA256 + 32].fill(0);
        c[OFF_SIGNATURE_ED25519..OFF_SIGNATURE_ED25519 + 64].fill(0);
        c
    }

    /// Decodes and validates the 256-byte preamble invariants.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, GeruFormatError> {
        if bytes.len() < HEADER_SIZE as usize {
            return Err(GeruFormatError::TruncatedFile {
                actual_len: bytes.len() as u64,
                expected_len: HEADER_SIZE as u64,
            });
        }
        let b: &[u8; 256] = bytes[0..256].try_into().unwrap();
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&b[0..8]);
        if magic != HEADER_MAGIC {
            return Err(GeruFormatError::InvalidMagic(magic));
        }

        let version_major = u16::from_le_bytes([b[8], b[9]]);
        let version_minor = u16::from_le_bytes([b[10], b[11]]);
        if version_major != FORMAT_VERSION_MAJOR || version_minor != FORMAT_VERSION_MINOR {
            return Err(GeruFormatError::UnsupportedVersion {
                major: version_major,
                minor: version_minor,
            });
        }

        let header_size = u32::from_le_bytes([b[12], b[13], b[14], b[15]]);
        if header_size != HEADER_SIZE {
            return Err(GeruFormatError::InvalidHeaderSize(header_size));
        }

        let flags = u32::from_le_bytes([b[16], b[17], b[18], b[19]]);
        let modality_mask = u32::from_le_bytes([b[20], b[21], b[22], b[23]]);
        if (flags & !KNOWN_FLAGS_MASK) != 0 || (modality_mask & !KNOWN_MODALITY_MASK) != 0 {
            return Err(GeruFormatError::NonZeroReservedOrPadding(
                "GeruHeader v0.1 reserved flags/modality_mask bits",
            ));
        }
        let page_align = u32::from_le_bytes([b[24], b[25], b[26], b[27]]);
        if !page_align.is_power_of_two() || !(DEFAULT_PAGE_ALIGN..=MAX_PAGE_ALIGN).contains(&page_align) {
            return Err(GeruFormatError::InvalidPageAlign(page_align));
        }

        let kv_count = u32::from_le_bytes([b[28], b[29], b[30], b[31]]);
        let kv_offset = u64::from_le_bytes(b[32..40].try_into().unwrap());
        let kv_byte_len = u64::from_le_bytes(b[40..48].try_into().unwrap());
        let toc_offset = u64::from_le_bytes(b[48..56].try_into().unwrap());
        let toc_byte_len = u64::from_le_bytes(b[56..64].try_into().unwrap());
        let tensor_count = u32::from_le_bytes([b[64], b[65], b[66], b[67]]);
        let meta_crc32c = u32::from_le_bytes([b[68], b[69], b[70], b[71]]);
        let data_section_offset = u64::from_le_bytes(b[72..80].try_into().unwrap());
        let layers_region_offset = u64::from_le_bytes(b[80..88].try_into().unwrap());
        let layers_region_byte_len = u64::from_le_bytes(b[88..96].try_into().unwrap());
        let total_file_byte_len = u64::from_le_bytes(b[96..104].try_into().unwrap());
        let _reserved0 = u32::from_le_bytes([b[104], b[105], b[106], b[107]]);

        let mut meta_sha256 = [0u8; 32];
        meta_sha256.copy_from_slice(&b[108..140]);
        let mut source_manifest_sha256 = [0u8; 32];
        source_manifest_sha256.copy_from_slice(&b[140..172]);
        let mut signer_key_id = [0u8; 16];
        signer_key_id.copy_from_slice(&b[172..188]);
        let mut signature_ed25519 = [0u8; 64];
        signature_ed25519.copy_from_slice(&b[188..252]);
        let mut _reserved_tail = [0u8; 4];
        _reserved_tail.copy_from_slice(&b[252..256]);

        if _reserved0 != 0 || _reserved_tail != [0u8; 4] {
            return Err(GeruFormatError::NonZeroReservedOrPadding(
                "GeruHeader v0.1 reserved bytes",
            ));
        }

        if (flags & FLAG_HAS_SIGNATURE) == 0
            && (signer_key_id != [0u8; 16] || signature_ed25519 != [0u8; 64])
        {
            return Err(GeruFormatError::UnexpectedSignatureBytes);
        }

        Ok(Self {
            magic,
            version_major,
            version_minor,
            header_size,
            flags,
            modality_mask,
            page_align,
            kv_count,
            kv_offset,
            kv_byte_len,
            toc_offset,
            toc_byte_len,
            tensor_count,
            meta_crc32c,
            data_section_offset,
            layers_region_offset,
            layers_region_byte_len,
            total_file_byte_len,
            _reserved0,
            meta_sha256,
            source_manifest_sha256,
            signer_key_id,
            signature_ed25519,
            _reserved_tail,
        })
    }
}

/// 64-byte (1-cacheline) little-endian container trailer (`GeruFooter`) placed at `[footer_offset .. total_file_byte_len)`.
///
/// Sits immediately after the `page_align`-padded payload data region (`footer_offset % page_align == 0`,
/// `total_file_byte_len == footer_offset + FOOTER_SIZE`) so OS `VirtualLock` / `DiscardVirtualMemory`
/// over `[layers_region_offset .. +layers_region_byte_len)` never locks or evicts the trailer.
///
/// Byte layout:
/// - `0..4`   : `footer_size` (`u32`, `64`)
/// - `4..8`   : `_reserved0` (`u32`, zero in v0.1)
/// - `8..16`  : `footer_offset` (`u64`, equals `total_file_byte_len - 64`, `page_align`-aligned)
/// - `16..48` : `meta_sha256` (`[u8; 32]`, cryptographic echo of `GeruHeader::meta_sha256`)
/// - `48..52` : `footer_crc32c` (`u32`, Castagnoli CRC32C over `0..48` and `52..64`)
/// - `52..56` : `_reserved1` (`[u8; 4]`, zero in v0.1)
/// - `56..64` : `magic` (`*b"\x1a\n\r\x00UREG"`, exact byte-for-byte inverse of `HEADER_MAGIC`)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeruFooter {
    pub footer_size: u32,
    pub _reserved0: u32,
    pub footer_offset: u64,
    pub meta_sha256: [u8; 32],
    pub footer_crc32c: u32,
    pub _reserved1: [u8; 4],
    pub magic: [u8; 8],
}

impl GeruFooter {
    /// Builds and seals a valid 64-byte `GeruFooter` bound to `(footer_offset, meta_sha256)`.
    pub fn new_sealed(footer_offset: u64, meta_sha256: [u8; 32]) -> Self {
        let mut f = Self {
            footer_size: FOOTER_SIZE,
            _reserved0: 0,
            footer_offset,
            meta_sha256,
            footer_crc32c: 0,
            _reserved1: [0u8; 4],
            magic: FOOTER_MAGIC,
        };
        let raw = f.to_bytes();
        f.footer_crc32c = crc32c_slices(&[&raw[0..48], &raw[52..64]]);
        f
    }

    /// Encodes `GeruFooter` into its exact 64-byte little-endian wire representation.
    pub fn to_bytes(&self) -> [u8; 64] {
        let mut b = [0u8; 64];
        b[0..4].copy_from_slice(&self.footer_size.to_le_bytes());
        b[4..8].copy_from_slice(&self._reserved0.to_le_bytes());
        b[8..16].copy_from_slice(&self.footer_offset.to_le_bytes());
        b[16..48].copy_from_slice(&self.meta_sha256);
        b[48..52].copy_from_slice(&self.footer_crc32c.to_le_bytes());
        b[52..56].copy_from_slice(&self._reserved1);
        b[56..64].copy_from_slice(&self.magic);
        b
    }

    /// Parses and cryptographically validates the trailing 64-byte `GeruFooter`.
    pub fn from_bytes_and_validate(
        raw: &[u8],
        expected_footer_offset: u64,
        page_align: u64,
        expected_meta_sha256: &[u8; 32],
    ) -> Result<Self, GeruFormatError> {
        if raw.len() < FOOTER_SIZE as usize {
            return Err(GeruFormatError::TruncatedFile {
                actual_len: raw.len() as u64,
                expected_len: FOOTER_SIZE as u64,
            });
        }
        let b: &[u8; 64] = raw[0..64].try_into().unwrap();
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&b[56..64]);
        if magic != FOOTER_MAGIC {
            return Err(GeruFormatError::InvalidFooterMagic(magic));
        }

        let footer_size = u32::from_le_bytes(b[0..4].try_into().unwrap());
        if footer_size != FOOTER_SIZE {
            return Err(GeruFormatError::InvalidFooter("footer_size != 64"));
        }
        let _reserved0 = u32::from_le_bytes(b[4..8].try_into().unwrap());
        let footer_offset = u64::from_le_bytes(b[8..16].try_into().unwrap());
        let mut meta_sha256 = [0u8; 32];
        meta_sha256.copy_from_slice(&b[16..48]);
        let footer_crc32c = u32::from_le_bytes(b[48..52].try_into().unwrap());
        let mut _reserved1 = [0u8; 4];
        _reserved1.copy_from_slice(&b[52..56]);

        let computed_crc = crc32c_slices(&[&b[0..48], &b[52..64]]);
        if computed_crc != footer_crc32c {
            return Err(GeruFormatError::FooterCrcMismatch {
                expected: footer_crc32c,
                computed: computed_crc,
            });
        }
        if _reserved0 != 0 || _reserved1 != [0u8; 4] {
            return Err(GeruFormatError::NonZeroReservedOrPadding(
                "GeruFooter v0.1 reserved bytes",
            ));
        }
        if footer_offset != expected_footer_offset {
            return Err(GeruFormatError::InvalidFooter(
                "footer_offset does not match expected data section end",
            ));
        }
        if footer_offset % page_align != 0 {
            return Err(GeruFormatError::InvalidFooter(
                "footer_offset is not page_align aligned",
            ));
        }
        if !ct_eq_32(&meta_sha256, expected_meta_sha256) {
            return Err(GeruFormatError::FooterDigestMismatch);
        }

        Ok(Self {
            footer_size,
            _reserved0,
            footer_offset,
            meta_sha256,
            footer_crc32c,
            _reserved1,
            magic,
        })
    }
}

/// Functional subsystem / modality domain owning a tensor in a multimodal `.geru` model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum ModalityDomain {
    SharedGlobal = 0,
    TextBackbone = 1,
    VisionEncoder = 2,
    VisionProjector = 3,
    AudioEncoder = 4,
    AudioProjector = 5,
    PoolingOrHead = 6,
}

impl ModalityDomain {
    pub fn from_u8(v: u8) -> Result<Self, GeruFormatError> {
        match v {
            0 => Ok(Self::SharedGlobal),
            1 => Ok(Self::TextBackbone),
            2 => Ok(Self::VisionEncoder),
            3 => Ok(Self::VisionProjector),
            4 => Ok(Self::AudioEncoder),
            5 => Ok(Self::AudioProjector),
            6 => Ok(Self::PoolingOrHead),
            other => Err(GeruFormatError::InvalidModalityDomain(other)),
        }
    }
}

/// Architectural operator role of a tensor within its `ModalityDomain`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum TensorRole {
    TokenEmbd = 0,
    OutputNorm = 1,
    AttnNorm = 2,
    AttnQ = 3,
    AttnK = 4,
    AttnV = 5,
    AttnQNorm = 6,
    AttnKNorm = 7,
    AttnOut = 8,
    FfnNorm = 9,
    FfnGate = 10,
    FfnUp = 11,
    FfnDown = 12,
    VisionPatchConv2d = 13,
    VisionPatchConv3d = 14,
    VisionPosEmbd = 15,
    VisionProjectorLinear = 16,
    AudioConv1d = 17,
    AudioPosEmbd = 18,
    AudioProjectorLinear = 19,
    MrlLinear = 20,
    AttnQBias = 21,
    AttnKBias = 22,
    AttnVBias = 23,
    AttnPostNorm = 24,
    FfnPostNorm = 25,
    /// Interleaved FFN Gate+Up twin projection (`blk.{l}.ffn_gate_up.weight`).
    FfnGateUpTwin = 26,
    Custom = 255,
}

impl TensorRole {
    pub fn from_u16(v: u16) -> Result<Self, GeruFormatError> {
        match v {
            0 => Ok(Self::TokenEmbd),
            1 => Ok(Self::OutputNorm),
            2 => Ok(Self::AttnNorm),
            3 => Ok(Self::AttnQ),
            4 => Ok(Self::AttnK),
            5 => Ok(Self::AttnV),
            6 => Ok(Self::AttnQNorm),
            7 => Ok(Self::AttnKNorm),
            8 => Ok(Self::AttnOut),
            9 => Ok(Self::FfnNorm),
            10 => Ok(Self::FfnGate),
            11 => Ok(Self::FfnUp),
            12 => Ok(Self::FfnDown),
            13 => Ok(Self::VisionPatchConv2d),
            14 => Ok(Self::VisionPatchConv3d),
            15 => Ok(Self::VisionPosEmbd),
            16 => Ok(Self::VisionProjectorLinear),
            17 => Ok(Self::AudioConv1d),
            18 => Ok(Self::AudioPosEmbd),
            19 => Ok(Self::AudioProjectorLinear),
            20 => Ok(Self::MrlLinear),
            21 => Ok(Self::AttnQBias),
            22 => Ok(Self::AttnKBias),
            23 => Ok(Self::AttnVBias),
            24 => Ok(Self::AttnPostNorm),
            25 => Ok(Self::FfnPostNorm),
            26 => Ok(Self::FfnGateUpTwin),
            255 => Ok(Self::Custom),
            other => Err(GeruFormatError::InvalidTensorRole(other)),
        }
    }
}

/// On-disk physical storage encoding of a tensor payload inside `.geru`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum StorageEncoding {
    /// IEEE-754 32-bit float (`4 B / elem`).
    F32 = 0,
    /// IEEE-754 16-bit half float (`2 B / elem`).
    F16 = 1,
    /// Brain float 16 (`2 B / elem`).
    BF16 = 2,
    /// Canonical GGML `Q8_0` (`34 B` per 32-element block: `f16` scale + `32 x i8`).
    Q8_0 = 3,
    /// GERu `Rowq8` 128-byte pre-biased (`u8 + 128`) 4-row tetrad panel + contiguous `f32` `row_scales`.
    Rowq8TetradU8F32 = 4,
    /// GERu `Blockq8` 128-byte pre-biased (`u8 + 128`) 4-row tetrad panel + `[u16; 4]` `f16` `block_scales`.
    Blockq8TetradU8F16 = 5,
    /// GPU Tensor-Core row-wise signed `i8` tiles: `n_tile16` blocks of `64 B` inline `[f32; 16]` scales + `(in_dim / 32) x [16 x 32] i8`.
    GpuTcI8Row = 8,
    /// GPU Tensor-Core K-group128 signed `i8` super-tiles: `2080 B` (`32 B` inline `[f16; 16]` scales + `4 x [16 x 32] i8`).
    GpuTcI8Group128 = 9,
    /// Unified CPU+GPU Tensor-Core row-wise `i8` tiles: `[0..scales_rel_offset)` is bit-identical to `GpuTcI8Row` (`% 64 == 0`),
    /// followed by `[i32; out_dim]` LE per-row integer sums for zero-copy CPU AVX2/AVX-512 (`vpdpbusd`) execution.
    UnifiedI8Row = 10,
    /// Unified CPU+GPU Tensor-Core row-wise `i8` tiles (`GpuTcI8Row` prefix `% 64 == 0`) with trailing
    /// `[i16; out_dim * (in_dim / 128)]` LE per-group128 sums for grouped `vpdpbusd` execution (e.g. `W_down`).
    UnifiedI8RowG128Aux = 11,
}

impl StorageEncoding {
    pub fn from_u8(v: u8) -> Result<Self, GeruFormatError> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::BF16),
            3 => Ok(Self::Q8_0),
            4 => Ok(Self::Rowq8TetradU8F32),
            5 => Ok(Self::Blockq8TetradU8F16),
            8 => Ok(Self::GpuTcI8Row),
            9 => Ok(Self::GpuTcI8Group128),
            10 => Ok(Self::UnifiedI8Row),
            11 => Ok(Self::UnifiedI8RowG128Aux),
            other => Err(GeruFormatError::UnsupportedEncoding(other)),
        }
    }
}

/// Multimodal Tensor Table-of-Contents descriptor (`GeruTensorEntry`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeruTensorEntry {
    pub name: String,
    pub modality: ModalityDomain,
    pub role: TensorRole,
    pub layer_index: i32,
    pub encoding: StorageEncoding,
    pub n_dims: u8,
    pub dims: [u64; 6],
    pub payload_offset: u64,
    pub payload_byte_len: u64,
    pub scales_rel_offset: u64,
    pub scales_byte_len: u64,
    pub payload_crc32c: u32,
}

impl GeruTensorEntry {
    /// Returns the active shape slice `&dims[..n_dims]`.
    #[inline]
    pub fn active_dims(&self) -> &[u64] {
        let n = (self.n_dims as usize).min(6);
        &self.dims[..n]
    }

    /// Computes `(expected_payload_byte_len, expected_scales_rel_offset, expected_scales_byte_len)`
    /// using strictly checked `u64` arithmetic.
    pub fn expected_geometry(&self) -> Result<(u64, u64, u64), GeruFormatError> {
        if self.n_dims == 0 || self.n_dims > 6 {
            return Err(GeruFormatError::InvalidTensorGeometry {
                tensor_name: self.name.clone(),
                reason: format!("n_dims={} outside 1..=6", self.n_dims),
            });
        }
        if self.layer_index < -1 || self.layer_index > MAX_LAYER_INDEX {
            return Err(GeruFormatError::InvalidTensorGeometry {
                tensor_name: self.name.clone(),
                reason: format!(
                    "layer_index={} outside valid range -1..={}",
                    self.layer_index, MAX_LAYER_INDEX
                ),
            });
        }
        let rank = self.n_dims as usize;
        let mut total_elems = 1u64;
        for d in 0..rank {
            let dim = self.dims[d];
            if dim == 0 {
                return Err(GeruFormatError::InvalidTensorGeometry {
                    tensor_name: self.name.clone(),
                    reason: format!("dims[{}] == 0", d),
                });
            }
            total_elems = total_elems
                .checked_mul(dim)
                .ok_or(GeruFormatError::ArithmeticOverflow("tensor element count"))?;
        }
        for d in rank..6 {
            if self.dims[d] != 0 {
                return Err(GeruFormatError::InvalidTensorGeometry {
                    tensor_name: self.name.clone(),
                    reason: format!(
                        "unused trailing dims[{}] must be 0 for n_dims={}, got {}",
                        d, rank, self.dims[d]
                    ),
                });
            }
        }

        match self.encoding {
            StorageEncoding::F32 => {
                let bytes = total_elems
                    .checked_mul(4)
                    .ok_or(GeruFormatError::ArithmeticOverflow("F32 payload_byte_len"))?;
                Ok((bytes, 0, 0))
            }
            StorageEncoding::F16 | StorageEncoding::BF16 => {
                let bytes = total_elems
                    .checked_mul(2)
                    .ok_or(GeruFormatError::ArithmeticOverflow("16-bit payload_byte_len"))?;
                Ok((bytes, 0, 0))
            }
            StorageEncoding::Q8_0 => {
                if self.dims[0] % 32 != 0 {
                    return Err(GeruFormatError::InvalidTensorGeometry {
                        tensor_name: self.name.clone(),
                        reason: format!("Q8_0 requires dims[0] % 32 == 0, got {}", self.dims[0]),
                    });
                }
                let blocks = total_elems / 32;
                let bytes = blocks
                    .checked_mul(34)
                    .ok_or(GeruFormatError::ArithmeticOverflow("Q8_0 payload_byte_len"))?;
                Ok((bytes, 0, 0))
            }
            StorageEncoding::Rowq8TetradU8F32 => {
                if rank != 2 || self.dims[0] % 32 != 0 || self.dims[1] % 4 != 0 {
                    return Err(GeruFormatError::InvalidTensorGeometry {
                        tensor_name: self.name.clone(),
                        reason: format!(
                            "Rowq8TetradU8F32 requires 2D [in_dim%32==0, out_dim%4==0], got n_dims={}, dims={:?}",
                            rank,
                            &self.dims[..rank]
                        ),
                    });
                }
                let in_dim = self.dims[0];
                let out_dim = self.dims[1];
                let n_blocks = in_dim / 32;
                let panel_len = out_dim
                    .checked_mul(n_blocks)
                    .and_then(|v| v.checked_mul(32))
                    .ok_or(GeruFormatError::ArithmeticOverflow("Rowq8 panel_len"))?;
                let scales_len = out_dim
                    .checked_mul(4)
                    .ok_or(GeruFormatError::ArithmeticOverflow("Rowq8 scales_len"))?;
                let total = panel_len
                    .checked_add(scales_len)
                    .ok_or(GeruFormatError::ArithmeticOverflow("Rowq8 payload_byte_len"))?;
                Ok((total, panel_len, scales_len))
            }
            StorageEncoding::Blockq8TetradU8F16 => {
                if rank != 2 || self.dims[0] % 32 != 0 || self.dims[1] % 4 != 0 {
                    return Err(GeruFormatError::InvalidTensorGeometry {
                        tensor_name: self.name.clone(),
                        reason: format!(
                            "Blockq8TetradU8F16 requires 2D [in_dim%32==0, out_dim%4==0], got n_dims={}, dims={:?}",
                            rank,
                            &self.dims[..rank]
                        ),
                    });
                }
                let in_dim = self.dims[0];
                let out_dim = self.dims[1];
                let n_blocks = in_dim / 32;
                let panel_len = out_dim
                    .checked_mul(n_blocks)
                    .and_then(|v| v.checked_mul(32))
                    .ok_or(GeruFormatError::ArithmeticOverflow("Blockq8 panel_len"))?;
                let scales_len = out_dim
                    .checked_mul(n_blocks)
                    .and_then(|v| v.checked_mul(2))
                    .ok_or(GeruFormatError::ArithmeticOverflow("Blockq8 scales_len"))?;
                let total = panel_len
                    .checked_add(scales_len)
                    .ok_or(GeruFormatError::ArithmeticOverflow("Blockq8 payload_byte_len"))?;
                Ok((total, panel_len, scales_len))
            }
            StorageEncoding::GpuTcI8Row => {
                if rank != 2 || self.dims[0] % 32 != 0 || self.dims[1] % 16 != 0 {
                    return Err(GeruFormatError::InvalidTensorGeometry {
                        tensor_name: self.name.clone(),
                        reason: format!(
                            "GpuTcI8Row requires 2D [in_dim%32==0, out_dim%16==0], got n_dims={}, dims={:?}",
                            rank,
                            &self.dims[..rank]
                        ),
                    });
                }
                let in_dim = self.dims[0];
                let out_dim = self.dims[1];
                let n_tiles = out_dim / 16;
                let block_stride = in_dim
                    .checked_mul(16)
                    .and_then(|v| v.checked_add(64))
                    .ok_or(GeruFormatError::ArithmeticOverflow("GpuTcI8Row block_stride"))?;
                let total = n_tiles
                    .checked_mul(block_stride)
                    .ok_or(GeruFormatError::ArithmeticOverflow("GpuTcI8Row payload_byte_len"))?;
                Ok((total, 0, 0))
            }
            StorageEncoding::GpuTcI8Group128 => {
                if rank != 2 || self.dims[0] % 128 != 0 || self.dims[1] % 16 != 0 {
                    return Err(GeruFormatError::InvalidTensorGeometry {
                        tensor_name: self.name.clone(),
                        reason: format!(
                            "GpuTcI8Group128 requires 2D [in_dim%128==0, out_dim%16==0], got n_dims={}, dims={:?}",
                            rank,
                            &self.dims[..rank]
                        ),
                    });
                }
                let in_dim = self.dims[0];
                let out_dim = self.dims[1];
                let n_tiles = out_dim / 16;
                let k_groups = in_dim / 128;
                let total = n_tiles
                    .checked_mul(k_groups)
                    .and_then(|v| v.checked_mul(2080))
                    .ok_or(GeruFormatError::ArithmeticOverflow(
                        "GpuTcI8Group128 payload_byte_len",
                    ))?;
                Ok((total, 0, 0))
            }
            StorageEncoding::UnifiedI8Row => {
                if rank != 2 || self.dims[0] % 32 != 0 || self.dims[1] % 16 != 0 {
                    return Err(GeruFormatError::InvalidTensorGeometry {
                        tensor_name: self.name.clone(),
                        reason: format!(
                            "UnifiedI8Row requires 2D [in_dim%32==0, out_dim%16==0], got n_dims={}, dims={:?}",
                            rank,
                            &self.dims[..rank]
                        ),
                    });
                }
                let in_dim = self.dims[0];
                let out_dim = self.dims[1];
                let n_tiles = out_dim / 16;
                let block_stride = in_dim
                    .checked_mul(16)
                    .and_then(|v| v.checked_add(64))
                    .ok_or(GeruFormatError::ArithmeticOverflow("UnifiedI8Row block_stride"))?;
                let panel_len = n_tiles
                    .checked_mul(block_stride)
                    .ok_or(GeruFormatError::ArithmeticOverflow("UnifiedI8Row panel_len"))?;
                let aux_len = out_dim
                    .checked_mul(4)
                    .ok_or(GeruFormatError::ArithmeticOverflow("UnifiedI8Row aux_len"))?;
                let total = panel_len
                    .checked_add(aux_len)
                    .ok_or(GeruFormatError::ArithmeticOverflow("UnifiedI8Row payload_byte_len"))?;
                Ok((total, panel_len, aux_len))
            }
            StorageEncoding::UnifiedI8RowG128Aux => {
                if rank != 2 || self.dims[0] % 128 != 0 || self.dims[1] % 16 != 0 {
                    return Err(GeruFormatError::InvalidTensorGeometry {
                        tensor_name: self.name.clone(),
                        reason: format!(
                            "UnifiedI8RowG128Aux requires 2D [in_dim%128==0, out_dim%16==0], got n_dims={}, dims={:?}",
                            rank,
                            &self.dims[..rank]
                        ),
                    });
                }
                let in_dim = self.dims[0];
                let out_dim = self.dims[1];
                let n_tiles = out_dim / 16;
                let block_stride = in_dim
                    .checked_mul(16)
                    .and_then(|v| v.checked_add(64))
                    .ok_or(GeruFormatError::ArithmeticOverflow(
                        "UnifiedI8RowG128Aux block_stride",
                    ))?;
                let panel_len = n_tiles
                    .checked_mul(block_stride)
                    .ok_or(GeruFormatError::ArithmeticOverflow(
                        "UnifiedI8RowG128Aux panel_len",
                    ))?;
                let k_groups = in_dim / 128;
                let aux_len = out_dim
                    .checked_mul(k_groups)
                    .and_then(|v| v.checked_mul(2))
                    .ok_or(GeruFormatError::ArithmeticOverflow(
                        "UnifiedI8RowG128Aux aux_len",
                    ))?;
                let total = panel_len
                    .checked_add(aux_len)
                    .ok_or(GeruFormatError::ArithmeticOverflow(
                        "UnifiedI8RowG128Aux payload_byte_len",
                    ))?;
                Ok((total, panel_len, aux_len))
            }
        }
    }

    /// Returns the overflow-checked expected byte length of this tensor's payload.
    #[inline]
    pub fn expected_byte_len(&self) -> Result<u64, GeruFormatError> {
        self.expected_geometry().map(|(len, _, _)| len)
    }

    /// Validates finite quantization scales and dense float values on `payload_slice`.
    pub fn validate_payload_scales(&self, payload_slice: &[u8]) -> Result<(), GeruFormatError> {
        match self.encoding {
            StorageEncoding::Rowq8TetradU8F32 => {
                let (expected_len, expected_s_off, expected_s_len) = self.expected_geometry()?;
                if self.scales_rel_offset != expected_s_off || self.scales_byte_len != expected_s_len
                {
                    return Err(GeruFormatError::InvalidScaleBounds {
                        tensor_name: self.name.clone(),
                        scales_rel_offset: self.scales_rel_offset,
                        scales_byte_len: self.scales_byte_len,
                        expected_rel_offset: expected_s_off,
                        expected_byte_len: expected_s_len,
                    });
                }
                let expected_usize = usize::try_from(expected_len)
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("Rowq8 len usize"))?;
                if payload_slice.len() < expected_usize {
                    return Err(GeruFormatError::PayloadSizeMismatch {
                        tensor_name: self.name.clone(),
                        declared: payload_slice.len() as u64,
                        expected: expected_len,
                    });
                }
                let s_off = usize::try_from(self.scales_rel_offset)
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("scales_rel_offset usize"))?;
                let s_len = usize::try_from(self.scales_byte_len)
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("scales_byte_len usize"))?;
                let s_end = s_off
                    .checked_add(s_len)
                    .ok_or(GeruFormatError::ArithmeticOverflow("scales_end usize"))?;
                let scales = payload_slice.get(s_off..s_end).ok_or(
                    GeruFormatError::PayloadSizeMismatch {
                        tensor_name: self.name.clone(),
                        declared: payload_slice.len() as u64,
                        expected: s_end as u64,
                    },
                )?;
                validate_f32_scales_bytes(scales).map_err(|v| GeruFormatError::NonFiniteScale {
                    tensor_name: self.name.clone(),
                    element_index: v.element_index,
                    raw_bits: v.raw_bits,
                })
            }
            StorageEncoding::Blockq8TetradU8F16 => {
                let (expected_len, expected_s_off, expected_s_len) = self.expected_geometry()?;
                if self.scales_rel_offset != expected_s_off || self.scales_byte_len != expected_s_len
                {
                    return Err(GeruFormatError::InvalidScaleBounds {
                        tensor_name: self.name.clone(),
                        scales_rel_offset: self.scales_rel_offset,
                        scales_byte_len: self.scales_byte_len,
                        expected_rel_offset: expected_s_off,
                        expected_byte_len: expected_s_len,
                    });
                }
                let expected_usize = usize::try_from(expected_len)
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("Blockq8 len usize"))?;
                if payload_slice.len() < expected_usize {
                    return Err(GeruFormatError::PayloadSizeMismatch {
                        tensor_name: self.name.clone(),
                        declared: payload_slice.len() as u64,
                        expected: expected_len,
                    });
                }
                let s_off = usize::try_from(self.scales_rel_offset)
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("scales_rel_offset usize"))?;
                let s_len = usize::try_from(self.scales_byte_len)
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("scales_byte_len usize"))?;
                let s_end = s_off
                    .checked_add(s_len)
                    .ok_or(GeruFormatError::ArithmeticOverflow("scales_end usize"))?;
                let scales = payload_slice.get(s_off..s_end).ok_or(
                    GeruFormatError::PayloadSizeMismatch {
                        tensor_name: self.name.clone(),
                        declared: payload_slice.len() as u64,
                        expected: s_end as u64,
                    },
                )?;
                validate_f16_scales_bytes(scales).map_err(|v| GeruFormatError::NonFiniteScale {
                    tensor_name: self.name.clone(),
                    element_index: v.element_index,
                    raw_bits: v.raw_bits,
                })
            }
            StorageEncoding::Q8_0 => {
                let (expected_len, _, _) = self.expected_geometry()?;
                let expected_usize = usize::try_from(expected_len)
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("Q8_0 len usize"))?;
                let slice = payload_slice.get(..expected_usize).ok_or(
                    GeruFormatError::PayloadSizeMismatch {
                        tensor_name: self.name.clone(),
                        declared: payload_slice.len() as u64,
                        expected: expected_len,
                    },
                )?;
                validate_q8_0_blocks_scales(slice).map_err(|v| {
                    GeruFormatError::NonFiniteScale {
                        tensor_name: self.name.clone(),
                        element_index: v.element_index,
                        raw_bits: v.raw_bits,
                    }
                })
            }
            StorageEncoding::GpuTcI8Row => {
                let (expected_len, _, _) = self.expected_geometry()?;
                let expected_usize = usize::try_from(expected_len)
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("GpuTcI8Row len usize"))?;
                if payload_slice.len() < expected_usize {
                    return Err(GeruFormatError::PayloadSizeMismatch {
                        tensor_name: self.name.clone(),
                        declared: payload_slice.len() as u64,
                        expected: expected_len,
                    });
                }
                let in_dim = usize::try_from(self.dims[0])
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("GpuTcI8Row in_dim usize"))?;
                let out_dim = usize::try_from(self.dims[1])
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("GpuTcI8Row out_dim usize"))?;
                let n_tiles = out_dim / 16;
                let block_stride = in_dim
                    .checked_mul(16)
                    .and_then(|v| v.checked_add(64))
                    .ok_or(GeruFormatError::ArithmeticOverflow("GpuTcI8Row block_stride"))?;
                for t in 0..n_tiles {
                    let off = t * block_stride;
                    validate_f32_scales_bytes(&payload_slice[off..off + 64]).map_err(|v| {
                        GeruFormatError::NonFiniteScale {
                            tensor_name: self.name.clone(),
                            element_index: t * 16 + v.element_index,
                            raw_bits: v.raw_bits,
                        }
                    })?;
                }
                Ok(())
            }
            StorageEncoding::GpuTcI8Group128 => {
                let (expected_len, _, _) = self.expected_geometry()?;
                let expected_usize = usize::try_from(expected_len).map_err(|_| {
                    GeruFormatError::ArithmeticOverflow("GpuTcI8Group128 len usize")
                })?;
                if payload_slice.len() < expected_usize {
                    return Err(GeruFormatError::PayloadSizeMismatch {
                        tensor_name: self.name.clone(),
                        declared: payload_slice.len() as u64,
                        expected: expected_len,
                    });
                }
                let in_dim = usize::try_from(self.dims[0]).map_err(|_| {
                    GeruFormatError::ArithmeticOverflow("GpuTcI8Group128 in_dim usize")
                })?;
                let out_dim = usize::try_from(self.dims[1]).map_err(|_| {
                    GeruFormatError::ArithmeticOverflow("GpuTcI8Group128 out_dim usize")
                })?;
                let n_super_tiles = (out_dim / 16)
                    .checked_mul(in_dim / 128)
                    .ok_or(GeruFormatError::ArithmeticOverflow(
                        "GpuTcI8Group128 super_tiles",
                    ))?;
                for st in 0..n_super_tiles {
                    let off = st * 2080;
                    validate_f16_scales_bytes(&payload_slice[off..off + 32]).map_err(|v| {
                        GeruFormatError::NonFiniteScale {
                            tensor_name: self.name.clone(),
                            element_index: st * 16 + v.element_index,
                            raw_bits: v.raw_bits,
                        }
                    })?;
                }
                Ok(())
            }
            StorageEncoding::UnifiedI8Row | StorageEncoding::UnifiedI8RowG128Aux => {
                let (expected_len, expected_s_off, expected_s_len) = self.expected_geometry()?;
                if self.scales_rel_offset != expected_s_off || self.scales_byte_len != expected_s_len
                {
                    return Err(GeruFormatError::InvalidScaleBounds {
                        tensor_name: self.name.clone(),
                        scales_rel_offset: self.scales_rel_offset,
                        scales_byte_len: self.scales_byte_len,
                        expected_rel_offset: expected_s_off,
                        expected_byte_len: expected_s_len,
                    });
                }
                let expected_usize = usize::try_from(expected_len).map_err(|_| {
                    GeruFormatError::ArithmeticOverflow("UnifiedI8Row len usize")
                })?;
                if payload_slice.len() < expected_usize {
                    return Err(GeruFormatError::PayloadSizeMismatch {
                        tensor_name: self.name.clone(),
                        declared: payload_slice.len() as u64,
                        expected: expected_len,
                    });
                }
                let in_dim = usize::try_from(self.dims[0]).map_err(|_| {
                    GeruFormatError::ArithmeticOverflow("UnifiedI8Row in_dim usize")
                })?;
                let out_dim = usize::try_from(self.dims[1]).map_err(|_| {
                    GeruFormatError::ArithmeticOverflow("UnifiedI8Row out_dim usize")
                })?;
                let n_tiles = out_dim / 16;
                let block_stride = in_dim
                    .checked_mul(16)
                    .and_then(|v| v.checked_add(64))
                    .ok_or(GeruFormatError::ArithmeticOverflow("UnifiedI8Row block_stride"))?;
                for t in 0..n_tiles {
                    let off = t * block_stride;
                    validate_f32_scales_bytes(&payload_slice[off..off + 64]).map_err(|v| {
                        GeruFormatError::NonFiniteScale {
                            tensor_name: self.name.clone(),
                            element_index: t * 16 + v.element_index,
                            raw_bits: v.raw_bits,
                        }
                    })?;
                }
                let s_off = usize::try_from(self.scales_rel_offset)
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("scales_rel_offset usize"))?;
                let s_len = usize::try_from(self.scales_byte_len)
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("scales_byte_len usize"))?;
                let s_end = s_off
                    .checked_add(s_len)
                    .ok_or(GeruFormatError::ArithmeticOverflow("scales_end usize"))?;
                let aux = payload_slice.get(s_off..s_end).ok_or(
                    GeruFormatError::PayloadSizeMismatch {
                        tensor_name: self.name.clone(),
                        declared: payload_slice.len() as u64,
                        expected: s_end as u64,
                    },
                )?;
                match self.encoding {
                    StorageEncoding::UnifiedI8Row => {
                        let max_abs = i64::try_from(in_dim)
                            .ok()
                            .and_then(|d| d.checked_mul(127))
                            .ok_or(GeruFormatError::ArithmeticOverflow("UnifiedI8Row max_abs"))?;
                        for (idx, chunk) in aux.chunks_exact(4).enumerate() {
                            let val =
                                i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as i64;
                            if val.unsigned_abs() > max_abs as u64 {
                                return Err(GeruFormatError::InvalidAuxSum {
                                    tensor_name: self.name.clone(),
                                    element_index: idx,
                                    value: val,
                                    max_abs,
                                });
                            }
                        }
                    }
                    StorageEncoding::UnifiedI8RowG128Aux => {
                        const MAX_ABS: i64 = 16_256;
                        for (idx, chunk) in aux.chunks_exact(2).enumerate() {
                            let val = i16::from_le_bytes([chunk[0], chunk[1]]) as i64;
                            if val.unsigned_abs() > MAX_ABS as u64 {
                                return Err(GeruFormatError::InvalidAuxSum {
                                    tensor_name: self.name.clone(),
                                    element_index: idx,
                                    value: val,
                                    max_abs: MAX_ABS,
                                });
                            }
                        }
                    }
                    _ => unreachable!(),
                }
                Ok(())
            }
            StorageEncoding::F32 | StorageEncoding::F16 | StorageEncoding::BF16 => {
                let (expected_len, _, _) = self.expected_geometry()?;
                let expected_usize = usize::try_from(expected_len)
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("dense payload len usize"))?;
                let slice = payload_slice.get(..expected_usize).ok_or(
                    GeruFormatError::PayloadSizeMismatch {
                        tensor_name: self.name.clone(),
                        declared: payload_slice.len() as u64,
                        expected: expected_len,
                    },
                )?;
                let res = match self.encoding {
                    StorageEncoding::F32 => validate_f32_scales_bytes(slice),
                    StorageEncoding::F16 => validate_f16_scales_bytes(slice),
                    StorageEncoding::BF16 => validate_bf16_scales_bytes(slice),
                    _ => unreachable!(),
                };
                res.map_err(|v| GeruFormatError::NonFiniteScale {
                    tensor_name: self.name.clone(),
                    element_index: v.element_index,
                    raw_bits: v.raw_bits,
                })
            }
        }
    }

    fn write_into(&self, out: &mut Vec<u8>) -> Result<(), GeruFormatError> {
        validate_tensor_name(&self.name)?;
        let nlen = u16::try_from(self.name.len())
            .map_err(|_| GeruFormatError::ArithmeticOverflow("tensor name u16"))?;
        out.extend_from_slice(&nlen.to_le_bytes());
        out.extend_from_slice(self.name.as_bytes());
        out.push(self.modality as u8);
        out.push(self.encoding as u8);
        out.extend_from_slice(&(self.role as u16).to_le_bytes());
        out.extend_from_slice(&self.layer_index.to_le_bytes());
        out.push(self.n_dims);
        out.extend_from_slice(&[0u8; 3]); // _pad
        for &d in &self.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&self.payload_offset.to_le_bytes());
        out.extend_from_slice(&self.payload_byte_len.to_le_bytes());
        out.extend_from_slice(&self.scales_rel_offset.to_le_bytes());
        out.extend_from_slice(&self.scales_byte_len.to_le_bytes());
        out.extend_from_slice(&self.payload_crc32c.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // _pad2
        Ok(())
    }

    fn read_from(
        buf: &[u8],
        cursor: &mut usize,
    ) -> Result<Self, GeruFormatError> {
        let take = |cur: &mut usize, n: usize| -> Result<&[u8], GeruFormatError> {
            let end = cur
                .checked_add(n)
                .ok_or(GeruFormatError::ArithmeticOverflow("toc cursor"))?;
            if end > buf.len() {
                return Err(GeruFormatError::InvalidSectionBounds(
                    "truncated tensor TOC record",
                ));
            }
            let s = &buf[*cur..end];
            *cur = end;
            Ok(s)
        };

        let nlb = take(cursor, 2)?;
        let name_len = u16::from_le_bytes([nlb[0], nlb[1]]) as usize;
        let nb = take(cursor, name_len)?;
        let name_str = std::str::from_utf8(nb).map_err(|e| GeruFormatError::InvalidIdentifier {
            kind: "tensor_name",
            reason: format!("invalid UTF-8: {}", e),
        })?;
        validate_tensor_name(name_str)?;

        let tail = take(cursor, 100)?;
        let modality = ModalityDomain::from_u8(tail[0])?;
        let encoding = StorageEncoding::from_u8(tail[1])?;
        let role = TensorRole::from_u16(u16::from_le_bytes([tail[2], tail[3]]))?;
        let layer_index = i32::from_le_bytes([tail[4], tail[5], tail[6], tail[7]]);
        let n_dims = tail[8];
        let pad1 = [tail[9], tail[10], tail[11]];
        if pad1 != [0u8; 3] {
            return Err(GeruFormatError::NonZeroReservedOrPadding(
                "GeruTensorEntry _pad",
            ));
        }

        let mut dims = [0u64; 6];
        for i in 0..6 {
            let o = 12 + i * 8;
            dims[i] = u64::from_le_bytes(tail[o..o + 8].try_into().unwrap());
        }
        let payload_offset = u64::from_le_bytes(tail[60..68].try_into().unwrap());
        let payload_byte_len = u64::from_le_bytes(tail[68..76].try_into().unwrap());
        let scales_rel_offset = u64::from_le_bytes(tail[76..84].try_into().unwrap());
        let scales_byte_len = u64::from_le_bytes(tail[84..92].try_into().unwrap());
        let payload_crc32c = u32::from_le_bytes([tail[92], tail[93], tail[94], tail[95]]);
        let pad2 = u32::from_le_bytes([tail[96], tail[97], tail[98], tail[99]]);
        if pad2 != 0 {
            return Err(GeruFormatError::NonZeroReservedOrPadding(
                "GeruTensorEntry _pad2",
            ));
        }

        Ok(Self {
            name: name_str.to_owned(),
            modality,
            role,
            layer_index,
            encoding,
            n_dims,
            dims,
            payload_offset,
            payload_byte_len,
            scales_rel_offset,
            scales_byte_len,
            payload_crc32c,
        })
    }
}

/// Serializes a slice of `GeruTensorEntry` items into wire TOC bytes.
pub fn serialize_toc(entries: &[GeruTensorEntry]) -> Result<Vec<u8>, GeruFormatError> {
    if entries.len() > MAX_TENSORS {
        return Err(GeruFormatError::DosLimitExceeded {
            context: "tensor_count",
            value: entries.len() as u64,
            limit: MAX_TENSORS as u64,
        });
    }
    let mut out = Vec::with_capacity(entries.len() * 140);
    for entry in entries {
        entry.write_into(&mut out)?;
        if (out.len() as u64) > MAX_TOC_SECTION_BYTES {
            return Err(GeruFormatError::DosLimitExceeded {
                context: "toc_byte_len",
                value: out.len() as u64,
                limit: MAX_TOC_SECTION_BYTES,
            });
        }
    }
    Ok(out)
}

/// Recomputes and writes `meta_crc32c` and `meta_sha256` in-place on a serialized container buffer
/// whose `[0..256]` header offsets (`kv_offset`, `kv_byte_len`, `toc_offset`, `toc_byte_len`) are valid.
/// When called on a full container buffer (`len == total_file_byte_len >= HEADER_SIZE + FOOTER_SIZE`),
/// also updates and seals the trailing 64-byte [`GeruFooter`] with the new `meta_sha256` echo.
pub fn reseal_container_metadata(container_bytes: &mut [u8]) -> Result<(), GeruFormatError> {
    if container_bytes.len() < HEADER_SIZE as usize {
        return Err(GeruFormatError::TruncatedFile {
            actual_len: container_bytes.len() as u64,
            expected_len: HEADER_SIZE as u64,
        });
    }
    let raw_hdr: [u8; 256] = container_bytes[0..256].try_into().unwrap();
    let kv_off = usize::try_from(u64::from_le_bytes(raw_hdr[32..40].try_into().unwrap()))
        .map_err(|_| GeruFormatError::ArithmeticOverflow("reseal kv_offset"))?;
    let kv_len = usize::try_from(u64::from_le_bytes(raw_hdr[40..48].try_into().unwrap()))
        .map_err(|_| GeruFormatError::ArithmeticOverflow("reseal kv_byte_len"))?;
    let toc_off = usize::try_from(u64::from_le_bytes(raw_hdr[48..56].try_into().unwrap()))
        .map_err(|_| GeruFormatError::ArithmeticOverflow("reseal toc_offset"))?;
    let toc_len = usize::try_from(u64::from_le_bytes(raw_hdr[56..64].try_into().unwrap()))
        .map_err(|_| GeruFormatError::ArithmeticOverflow("reseal toc_byte_len"))?;
    let total_file_byte_len = u64::from_le_bytes(raw_hdr[96..104].try_into().unwrap());

    let kv_end = kv_off
        .checked_add(kv_len)
        .ok_or(GeruFormatError::ArithmeticOverflow("reseal kv_end"))?;
    let toc_end = toc_off
        .checked_add(toc_len)
        .ok_or(GeruFormatError::ArithmeticOverflow("reseal toc_end"))?;
    if kv_off < 256 || kv_end > toc_off || toc_end > container_bytes.len() {
        return Err(GeruFormatError::InvalidSectionBounds("reseal metadata slices"));
    }

    let canonical_hdr = GeruHeader::canonical_bytes_for_hash(&raw_hdr);
    let crc = crc32c_slices(&[
        &canonical_hdr,
        &container_bytes[kv_off..kv_end],
        &container_bytes[toc_off..toc_end],
    ]);
    let digest = sha256_slices(&[
        &canonical_hdr,
        &container_bytes[kv_off..kv_end],
        &container_bytes[toc_off..toc_end],
    ]);
    container_bytes[OFF_META_CRC32C..OFF_META_CRC32C + 4].copy_from_slice(&crc.to_le_bytes());
    container_bytes[OFF_META_SHA256..OFF_META_SHA256 + 32].copy_from_slice(&digest);

    if container_bytes.len() >= (HEADER_SIZE + FOOTER_SIZE) as usize
        && (container_bytes.len() as u64) == total_file_byte_len
    {
        let footer_off_u64 = total_file_byte_len - FOOTER_SIZE as u64;
        let footer_off = usize::try_from(footer_off_u64)
            .map_err(|_| GeruFormatError::ArithmeticOverflow("reseal footer_offset"))?;
        if footer_off >= toc_end && footer_off >= HEADER_SIZE as usize {
            let footer_bytes = GeruFooter::new_sealed(footer_off_u64, digest).to_bytes();
            container_bytes[footer_off..footer_off + FOOTER_SIZE as usize]
                .copy_from_slice(&footer_bytes);
        }
    }
    Ok(())
}

/// Strictly validated parsed view over an immutable `.geru` byte slice (e.g., `memmap2::Mmap`).
#[derive(Debug)]
pub struct GeruContainerView<'a> {
    bytes: &'a [u8],
    pub header: GeruHeader,
    pub footer: GeruFooter,
    pub kv: BTreeMap<String, GeruKvValue>,
    pub tensors: Vec<GeruTensorEntry>,
    tensors_by_name: HashMap<String, usize>,
}

impl<'a> GeruContainerView<'a> {
    /// Parses and validates header, KV metadata, TOC invariants, `CRC32C`, `SHA-256`, trailing
    /// 64-byte [`GeruFooter`], `4096 B` alignments, `layers_region` separation, and O(N log N)
    /// pairwise disjoint intervals in `< 1 ms` WITHOUT faulting tensor payload pages (safe for `W > 0` streaming).
    pub fn parse_and_validate(bytes: &'a [u8]) -> Result<Self, GeruFormatError> {
        let min_container_bytes = (HEADER_SIZE + FOOTER_SIZE) as u64;
        if (bytes.len() as u64) < min_container_bytes {
            return Err(GeruFormatError::TruncatedFile {
                actual_len: bytes.len() as u64,
                expected_len: min_container_bytes,
            });
        }
        let header = GeruHeader::from_bytes(bytes)?;
        let actual_len = bytes.len() as u64;
        if actual_len < header.total_file_byte_len {
            return Err(GeruFormatError::TruncatedFile {
                actual_len,
                expected_len: header.total_file_byte_len,
            });
        }
        if actual_len != header.total_file_byte_len {
            return Err(GeruFormatError::FileLengthMismatch {
                actual_len,
                declared_len: header.total_file_byte_len,
            });
        }

        let align64 = header.page_align as u64;
        let hdr_end = header.header_size as u64;
        let footer_offset = header
            .total_file_byte_len
            .checked_sub(FOOTER_SIZE as u64)
            .ok_or(GeruFormatError::InvalidFooter("total_file_byte_len < FOOTER_SIZE"))?;
        if footer_offset % align64 != 0 {
            return Err(GeruFormatError::InvalidFooter(
                "footer_offset is not a page_align multiple",
            ));
        }

        // 1. Canonical section ordering & overflow-checked bounds:
        //    kv_offset == 256, toc_offset == kv_end, data_section_offset == round_up(toc_end.max(align), align)
        if header.kv_byte_len > crate::metadata::MAX_KV_SECTION_BYTES {
            return Err(GeruFormatError::DosLimitExceeded {
                context: "kv_byte_len",
                value: header.kv_byte_len,
                limit: crate::metadata::MAX_KV_SECTION_BYTES,
            });
        }
        let kv_end = header
            .kv_offset
            .checked_add(header.kv_byte_len)
            .ok_or(GeruFormatError::ArithmeticOverflow("kv_offset + kv_byte_len"))?;
        if header.kv_offset != hdr_end {
            return Err(GeruFormatError::InvalidSectionBounds(
                "kv_offset != header_size (256)",
            ));
        }
        if header.toc_byte_len > MAX_TOC_SECTION_BYTES {
            return Err(GeruFormatError::DosLimitExceeded {
                context: "toc_byte_len",
                value: header.toc_byte_len,
                limit: MAX_TOC_SECTION_BYTES,
            });
        }
        let toc_end = header
            .toc_offset
            .checked_add(header.toc_byte_len)
            .ok_or(GeruFormatError::ArithmeticOverflow("toc_offset + toc_byte_len"))?;
        if header.toc_offset != kv_end {
            return Err(GeruFormatError::InvalidSectionBounds("toc_offset != kv_end"));
        }
        let expected_data_offset = round_up_u64(toc_end.max(align64), align64)?;
        if header.data_section_offset != expected_data_offset {
            return Err(GeruFormatError::InvalidSectionBounds(
                "data_section_offset != aligned(toc_end)",
            ));
        }
        if header.data_section_offset % align64 != 0 {
            return Err(GeruFormatError::UnalignedPayload {
                tensor_name: "<data_section_offset>".into(),
                offset: header.data_section_offset,
                required_align: header.page_align,
            });
        }
        if header.data_section_offset > footer_offset {
            return Err(GeruFormatError::InvalidSectionBounds(
                "data_section_offset > footer_offset",
            ));
        }

        let kv_off_usize = usize::try_from(header.kv_offset)
            .map_err(|_| GeruFormatError::ArithmeticOverflow("kv_offset usize"))?;
        let kv_end_usize = usize::try_from(kv_end)
            .map_err(|_| GeruFormatError::ArithmeticOverflow("kv_end usize"))?;
        let toc_off_usize = usize::try_from(header.toc_offset)
            .map_err(|_| GeruFormatError::ArithmeticOverflow("toc_offset usize"))?;
        let toc_end_usize = usize::try_from(toc_end)
            .map_err(|_| GeruFormatError::ArithmeticOverflow("toc_end usize"))?;
        let data_off_usize = usize::try_from(header.data_section_offset)
            .map_err(|_| GeruFormatError::ArithmeticOverflow("data_section_offset usize"))?;

        // 2. Verify zero-filled slack between metadata subsections (`[256..kv_off]`, `[kv_end..toc_off]`, `[toc_end..data_off]`)
        if bytes[256..kv_off_usize].iter().any(|&b| b != 0)
            || bytes[kv_end_usize..toc_off_usize].iter().any(|&b| b != 0)
            || bytes[toc_end_usize..data_off_usize].iter().any(|&b| b != 0)
        {
            return Err(GeruFormatError::NonZeroReservedOrPadding(
                "metadata inter-section alignment padding",
            ));
        }

        // 3. Authenticate canonicalized header + KV + TOC via Castagnoli CRC32C AND FIPS 180-4 SHA-256
        //    BEFORE allocating or parsing KV/TOC structures!
        let raw_hdr: &[u8; 256] = bytes[0..256].try_into().unwrap();
        let canonical_hdr = GeruHeader::canonical_bytes_for_hash(raw_hdr);
        let kv_slice = &bytes[kv_off_usize..kv_end_usize];
        let toc_slice = &bytes[toc_off_usize..toc_end_usize];

        let computed_crc = crc32c_slices(&[&canonical_hdr, kv_slice, toc_slice]);
        if computed_crc != header.meta_crc32c {
            return Err(GeruFormatError::MetadataCrcMismatch {
                expected: header.meta_crc32c,
                computed: computed_crc,
            });
        }
        let computed_sha = sha256_slices(&[&canonical_hdr, kv_slice, toc_slice]);
        if !ct_eq_32(&computed_sha, &header.meta_sha256) {
            return Err(GeruFormatError::MetadataSha256Mismatch {
                expected: header.meta_sha256,
                computed: computed_sha,
            });
        }

        // 3b. Authenticate trailing 64-byte GeruFooter (inverse magic + CRC32C + meta_sha256 echo)
        let footer_off_usize = usize::try_from(footer_offset)
            .map_err(|_| GeruFormatError::ArithmeticOverflow("footer_offset usize"))?;
        let footer_end_usize = footer_off_usize
            .checked_add(FOOTER_SIZE as usize)
            .ok_or(GeruFormatError::ArithmeticOverflow("footer_end usize"))?;
        let footer = GeruFooter::from_bytes_and_validate(
            &bytes[footer_off_usize..footer_end_usize],
            footer_offset,
            align64,
            &header.meta_sha256,
        )?;

        // 4. Parse KV table with pre-allocation DoS caps
        let kv = parse_kv_table(kv_slice, header.kv_count)?;

        // 5. Parse Tensor TOC with pre-allocation DoS caps
        if header.tensor_count == 0 {
            return Err(GeruFormatError::InvalidSectionBounds("tensor_count == 0"));
        }
        if (header.tensor_count as usize) > MAX_TENSORS {
            return Err(GeruFormatError::DosLimitExceeded {
                context: "tensor_count",
                value: header.tensor_count as u64,
                limit: MAX_TENSORS as u64,
            });
        }
        let min_toc_bytes = (header.tensor_count as u64)
            .checked_mul(MIN_TOC_ENTRY_WIRE_BYTES)
            .ok_or(GeruFormatError::ArithmeticOverflow(
                "tensor_count * MIN_TOC_ENTRY_WIRE_BYTES",
            ))?;
        if min_toc_bytes > header.toc_byte_len {
            return Err(GeruFormatError::DosLimitExceeded {
                context: "unfunded tensor_count",
                value: min_toc_bytes,
                limit: header.toc_byte_len,
            });
        }

        let tcount = header.tensor_count as usize;
        let mut toc_cursor = 0usize;
        let mut tensors = Vec::with_capacity(tcount);
        let mut tensors_by_name = HashMap::with_capacity(tcount);
        let mut intervals: Vec<(u64, u64, usize)> = Vec::with_capacity(tcount);

        // Validate `layers_region` header geometry
        let layers_end = if header.layers_region_byte_len > 0 {
            if header.layers_region_offset < header.data_section_offset {
                return Err(GeruFormatError::InvalidLayersRegion(
                    "layers_region_offset < data_section_offset".into(),
                ));
            }
            if header.layers_region_offset % align64 != 0
                || header.layers_region_byte_len % align64 != 0
            {
                return Err(GeruFormatError::InvalidLayersRegion(
                    "layers_region offset/len must be page_align multiples".into(),
                ));
            }
            let end = header
                .layers_region_offset
                .checked_add(header.layers_region_byte_len)
                .ok_or(GeruFormatError::ArithmeticOverflow("layers_region_end"))?;
            if end > footer_offset {
                return Err(GeruFormatError::InvalidLayersRegion(
                    "layers_region extends past footer_offset".into(),
                ));
            }
            Some((header.layers_region_offset, end))
        } else {
            if header.layers_region_offset != 0 {
                return Err(GeruFormatError::InvalidLayersRegion(
                    "layers_region_offset must be 0 when layers_region_byte_len == 0".into(),
                ));
            }
            None
        };

        let mut saw_layer_tensor = false;

        for idx in 0..tcount {
            let entry = GeruTensorEntry::read_from(toc_slice, &mut toc_cursor)?;
            if tensors_by_name.contains_key(&entry.name) {
                return Err(GeruFormatError::DuplicateTensorName(entry.name));
            }

            let (expected_len, expected_s_off, expected_s_len) = entry.expected_geometry()?;
            if entry.payload_byte_len != expected_len {
                return Err(GeruFormatError::PayloadSizeMismatch {
                    tensor_name: entry.name,
                    declared: entry.payload_byte_len,
                    expected: expected_len,
                });
            }
            if entry.scales_rel_offset != expected_s_off || entry.scales_byte_len != expected_s_len {
                return Err(GeruFormatError::InvalidScaleBounds {
                    tensor_name: entry.name,
                    scales_rel_offset: entry.scales_rel_offset,
                    scales_byte_len: entry.scales_byte_len,
                    expected_rel_offset: expected_s_off,
                    expected_byte_len: expected_s_len,
                });
            }

            // Unconditional page_align (4096 B) enforcement + strict data_section separation
            if entry.payload_offset < header.data_section_offset {
                return Err(GeruFormatError::InvalidSectionBounds(
                    "tensor payload_offset < data_section_offset (header/metadata aliasing)",
                ));
            }
            if entry.payload_offset % align64 != 0 {
                return Err(GeruFormatError::UnalignedPayload {
                    tensor_name: entry.name,
                    offset: entry.payload_offset,
                    required_align: header.page_align,
                });
            }

            let p_end = entry
                .payload_offset
                .checked_add(entry.payload_byte_len)
                .ok_or(GeruFormatError::ArithmeticOverflow("payload_offset + payload_byte_len"))?;
            if p_end > footer_offset {
                return Err(GeruFormatError::InvalidSectionBounds(
                    "tensor payload extends beyond footer_offset (footer aliasing)",
                ));
            }

            // Ensure usize sliceability on current target pointer width
            let _ = usize::try_from(entry.payload_offset)
                .and_then(|_| usize::try_from(p_end))
                .map_err(|_| GeruFormatError::ArithmeticOverflow("payload range > usize::MAX"))?;

            if entry.layer_index >= 0 {
                saw_layer_tensor = true;
                if let Some((lr_start, lr_end)) = layers_end {
                    if entry.payload_offset < lr_start || p_end > lr_end {
                        return Err(GeruFormatError::InvalidLayersRegion(format!(
                            "layer tensor '{}' (layer {}) [{:#x}..{:#x}) lies outside layers_region [{:#x}..{:#x})",
                            entry.name, entry.layer_index, entry.payload_offset, p_end, lr_start, lr_end
                        )));
                    }
                }
            } else if let Some((lr_start, lr_end)) = layers_end {
                if !(p_end <= lr_start || entry.payload_offset >= lr_end) {
                    return Err(GeruFormatError::InvalidLayersRegion(format!(
                        "global tensor '{}' (layer -1) [{:#x}..{:#x}) intrudes into layers_region [{:#x}..{:#x})",
                        entry.name, entry.payload_offset, p_end, lr_start, lr_end
                    )));
                }
            }

            intervals.push((entry.payload_offset, p_end, idx));
            tensors_by_name.insert(entry.name.clone(), idx);
            tensors.push(entry);
        }

        if toc_cursor != toc_slice.len() {
            return Err(GeruFormatError::InvalidSectionBounds(
                "trailing unparsed bytes in TOC section",
            ));
        }

        if (header.flags & FLAG_LAYER_GROUPED_4K) != 0 && saw_layer_tensor && layers_end.is_none() {
            return Err(GeruFormatError::InvalidLayersRegion(
                "FLAG_LAYER_GROUPED_4K is set with layer tensors, but layers_region_byte_len == 0".into(),
            ));
        }

        // 6. O(N log N) pairwise disjoint interval check
        intervals.sort_unstable_by_key(|&(start, end, _)| (start, end));
        for pair in intervals.windows(2) {
            let (s0, e0, i0) = pair[0];
            let (s1, e1, i1) = pair[1];
            if e0 > s1 {
                return Err(GeruFormatError::OverlappingTensorPayloads {
                    first_tensor: tensors[i0].name.clone(),
                    first_range: (s0, e0),
                    second_tensor: tensors[i1].name.clone(),
                    second_range: (s1, e1),
                });
            }
        }

        Ok(Self {
            bytes,
            header,
            footer,
            kv,
            tensors,
            tensors_by_name,
        })
    }

    /// Convenience strictly validated loader for full-resident (`W == 0`) memory buffers: runs
    /// `parse_and_validate` AND immediately sanitizes finite scales across all tensors.
    pub fn parse_and_validate_resident(bytes: &'a [u8]) -> Result<Self, GeruFormatError> {
        let view = Self::parse_and_validate(bytes)?;
        view.validate_all_scales()?;
        Ok(view)
    }

    /// Returns a reference to the validated 256-byte preamble.
    #[inline]
    pub fn header(&self) -> &GeruHeader {
        &self.header
    }

    /// Returns a reference to the validated 64-byte trailer.
    #[inline]
    pub fn footer(&self) -> &GeruFooter {
        &self.footer
    }

    /// Returns a reference to the validated KV metadata table.
    #[inline]
    pub fn kv(&self) -> &BTreeMap<String, GeruKvValue> {
        &self.kv
    }

    /// Returns the slice of validated tensor TOC entries.
    #[inline]
    pub fn tensors(&self) -> &[GeruTensorEntry] {
        &self.tensors
    }

    /// Looks up a validated tensor descriptor by name in O(1).
    #[inline]
    pub fn tensor(&self, name: &str) -> Option<&GeruTensorEntry> {
        let &idx = self.tensors_by_name.get(name)?;
        self.tensors.get(idx)
    }

    /// Returns the zero-copy byte slice of `entry`'s payload.
    #[inline]
    pub fn tensor_bytes(&self, entry: &GeruTensorEntry) -> Result<&'a [u8], GeruFormatError> {
        let start = usize::try_from(entry.payload_offset)
            .map_err(|_| GeruFormatError::ArithmeticOverflow("payload_offset usize"))?;
        let len = usize::try_from(entry.payload_byte_len)
            .map_err(|_| GeruFormatError::ArithmeticOverflow("payload_byte_len usize"))?;
        let end = start
            .checked_add(len)
            .ok_or(GeruFormatError::ArithmeticOverflow("payload_end usize"))?;
        self.bytes
            .get(start..end)
            .ok_or(GeruFormatError::TruncatedFile {
                actual_len: self.bytes.len() as u64,
                expected_len: end as u64,
            })
    }

    /// Validates finite quantization scales (`NaN`/`+/-Inf` poisoning defense) for all tensors
    /// belonging to `(modality, layer_index)` (used on first slot bring-in during `W > 0` streaming).
    pub fn validate_layer_scales(
        &self,
        modality: ModalityDomain,
        layer_index: i32,
    ) -> Result<(), GeruFormatError> {
        for entry in &self.tensors {
            if entry.modality == modality && entry.layer_index == layer_index {
                let slice = self.tensor_bytes(entry)?;
                entry.validate_payload_scales(slice)?;
            }
        }
        Ok(())
    }

    /// Validates finite quantization scales across 100% of tensors in the container (`W == 0` resident).
    pub fn validate_all_scales(&self) -> Result<(), GeruFormatError> {
        for entry in &self.tensors {
            let slice = self.tensor_bytes(entry)?;
            entry.validate_payload_scales(slice)?;
        }
        Ok(())
    }

    /// Deep offline integrity audit (`geru-pack verify`): verifies every tensor's `payload_crc32c`,
    /// validates finite scales and dense float payloads across 100% of tensors, and verifies
    /// all inter-tensor and trailing padding bytes in `[data_section_offset..footer_offset)` are zero.
    pub fn verify_full_integrity(&self) -> Result<(), GeruFormatError> {
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(self.tensors.len());
        for entry in &self.tensors {
            let slice = self.tensor_bytes(entry)?;
            let actual_crc = crc32c(slice);
            if actual_crc != entry.payload_crc32c {
                return Err(GeruFormatError::PayloadCrcMismatch {
                    tensor_name: entry.name.clone(),
                    expected: entry.payload_crc32c,
                    computed: actual_crc,
                });
            }
            entry.validate_payload_scales(slice)?;
            let start = entry.payload_offset as usize;
            let end = start + (entry.payload_byte_len as usize);
            spans.push((start, end));
        }
        spans.sort_unstable();
        let mut cursor = self.header.data_section_offset as usize;
        for (start, end) in spans {
            if start > cursor && self.bytes[cursor..start].iter().any(|&b| b != 0) {
                return Err(GeruFormatError::NonZeroReservedOrPadding(
                    "inter-tensor padding in data section",
                ));
            }
            cursor = end;
        }
        let footer_off = (self.header.total_file_byte_len - FOOTER_SIZE as u64) as usize;
        if footer_off > cursor && self.bytes[cursor..footer_off].iter().any(|&b| b != 0) {
            return Err(GeruFormatError::NonZeroReservedOrPadding(
                "trailing padding before footer",
            ));
        }
        Ok(())
    }

    /// Returns `true` if the container header advertises `FLAG_GPU_DMA_READY` (`1 << 7`).
    #[inline]
    pub fn is_gpu_dma_ready(&self) -> bool {
        (self.header.flags & FLAG_GPU_DMA_READY) != 0
    }

    /// Returns a zero-copy byte slice over the entire page-aligned `layers_region`.
    #[inline]
    pub fn layers_region_slice(&self) -> &[u8] {
        if self.header.layers_region_byte_len == 0 {
            return &[];
        }
        let start = self.header.layers_region_offset as usize;
        let len = self.header.layers_region_byte_len as usize;
        &self.bytes[start..start + len]
    }

    /// Returns the exact page-aligned byte span `[start..end)` inside `layers_region` for `layer_index`.
    ///
    /// Both `start` and `end` are zero-based relative to [`Self::layers_region_slice`].
    pub fn layer_byte_range(&self, layer_index: u32) -> Option<(u64, u64)> {
        if self.header.layers_region_byte_len == 0 {
            return None;
        }
        let target_layer = i32::try_from(layer_index).ok()?;
        let align64 = u64::from(self.header.page_align);
        let lr_base = self.header.layers_region_offset;
        let lr_end = lr_base.checked_add(self.header.layers_region_byte_len)?;

        let has_text = self
            .tensors
            .iter()
            .any(|t| t.layer_index == target_layer && t.modality == ModalityDomain::TextBackbone);

        let mut min_abs = u64::MAX;
        let mut max_abs = 0u64;
        for t in &self.tensors {
            if t.layer_index != target_layer {
                continue;
            }
            if has_text && t.modality != ModalityDomain::TextBackbone {
                continue;
            }
            let end = t.payload_offset.checked_add(t.payload_byte_len)?;
            min_abs = min_abs.min(t.payload_offset);
            max_abs = max_abs.max(end);
        }
        if min_abs == u64::MAX || min_abs < lr_base {
            return None;
        }
        let aligned_end = round_up_u64(max_abs, align64).ok()?.min(lr_end);
        if aligned_end <= min_abs {
            return None;
        }
        Some((min_abs - lr_base, aligned_end - lr_base))
    }
}

// Standalone Container Builder / Writer (`GeruContainerWriter`)

#[derive(Debug)]
struct PendingTensor {
    name: String,
    modality: ModalityDomain,
    role: TensorRole,
    layer_index: i32,
    encoding: StorageEncoding,
    n_dims: u8,
    dims: [u64; 6],
    payload: Vec<u8>,
}

/// Deterministic builder and atomic writer for standalone `.geru` v0.1 containers.
#[derive(Debug)]
pub struct GeruContainerWriter {
    flags: u32,
    modality_mask: u32,
    page_align: u32,
    source_manifest_sha256: [u8; 32],
    signer_key_id: [u8; 16],
    signature_ed25519: [u8; 64],
    kv: BTreeMap<String, GeruKvValue>,
    tensors: Vec<PendingTensor>,
    seen_names: HashSet<String>,
}

impl Default for GeruContainerWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl GeruContainerWriter {
    pub fn new() -> Self {
        Self {
            flags: FLAG_LAYER_GROUPED_4K,
            modality_mask: MODALITY_TEXT,
            page_align: DEFAULT_PAGE_ALIGN,
            source_manifest_sha256: [0u8; 32],
            signer_key_id: [0u8; 16],
            signature_ed25519: [0u8; 64],
            kv: BTreeMap::new(),
            tensors: Vec::new(),
            seen_names: HashSet::new(),
        }
    }

    pub fn set_flags(&mut self, flags: u32) -> &mut Self {
        self.flags = flags;
        self
    }

    pub fn add_flags(&mut self, flags: u32) -> &mut Self {
        self.flags |= flags;
        self
    }

    pub fn set_modality_mask(&mut self, mask: u32) -> &mut Self {
        self.modality_mask = mask;
        self
    }

    pub fn set_source_manifest_sha256(&mut self, digest: [u8; 32]) -> &mut Self {
        self.source_manifest_sha256 = digest;
        self
    }

    pub fn set_signature(&mut self, key_id: [u8; 16], sig: [u8; 64]) -> &mut Self {
        self.flags |= FLAG_HAS_SIGNATURE;
        self.signer_key_id = key_id;
        self.signature_ed25519 = sig;
        self
    }

    pub fn insert_kv(
        &mut self,
        key: impl Into<String>,
        val: GeruKvValue,
    ) -> Result<&mut Self, GeruFormatError> {
        let key = key.into();
        crate::metadata::validate_identifier("kv_key", &key, crate::metadata::MAX_KV_KEY_LEN)?;
        self.kv.insert(key, val);
        Ok(self)
    }

    pub fn insert_kv_entries(
        &mut self,
        entries: Vec<(String, GeruKvValue)>,
    ) -> Result<&mut Self, GeruFormatError> {
        for (k, v) in entries {
            self.insert_kv(k, v)?;
        }
        Ok(self)
    }

    /// Validates and stages a tensor for inclusion in the container.
    /// Rejects non-finite scales (`NaN`/`+/-Inf`) at pack time before any file is written.
    pub fn add_tensor(
        &mut self,
        name: impl Into<String>,
        modality: ModalityDomain,
        role: TensorRole,
        layer_index: i32,
        encoding: StorageEncoding,
        shape: &[u64],
        payload: Vec<u8>,
    ) -> Result<&mut Self, GeruFormatError> {
        let name = name.into();
        validate_tensor_name(&name)?;
        if self.seen_names.contains(&name) {
            return Err(GeruFormatError::DuplicateTensorName(name));
        }
        if self.tensors.len() >= MAX_TENSORS {
            return Err(GeruFormatError::DosLimitExceeded {
                context: "tensor_count",
                value: (self.tensors.len() + 1) as u64,
                limit: MAX_TENSORS as u64,
            });
        }
        if shape.is_empty() || shape.len() > 6 {
            return Err(GeruFormatError::InvalidTensorGeometry {
                tensor_name: name,
                reason: format!("shape rank {} outside 1..=6", shape.len()),
            });
        }
        let mut dims = [0u64; 6];
        for (i, &d) in shape.iter().enumerate() {
            dims[i] = d;
        }
        let probe = GeruTensorEntry {
            name: name.clone(),
            modality,
            role,
            layer_index,
            encoding,
            n_dims: shape.len() as u8,
            dims,
            payload_offset: 0,
            payload_byte_len: payload.len() as u64,
            scales_rel_offset: 0,
            scales_byte_len: 0,
            payload_crc32c: 0,
        };
        let (expected_len, s_off, s_len) = probe.expected_geometry()?;
        if (payload.len() as u64) != expected_len {
            return Err(GeruFormatError::PayloadSizeMismatch {
                tensor_name: name,
                declared: payload.len() as u64,
                expected: expected_len,
            });
        }
        let check_entry = GeruTensorEntry {
            scales_rel_offset: s_off,
            scales_byte_len: s_len,
            ..probe
        };
        check_entry.validate_payload_scales(&payload)?;

        self.seen_names.insert(name.clone());
        self.tensors.push(PendingTensor {
            name,
            modality,
            role,
            layer_index,
            encoding,
            n_dims: shape.len() as u8,
            dims,
            payload,
        });
        Ok(self)
    }

    /// Computes the canonical metadata prefix (`[0 .. data_section_offset)`), sorted tensor order,
    /// finalized TOC entries, and `total_file_byte_len` without copying any tensor payloads.
    fn plan_sealed_prefix(
        &self,
    ) -> Result<(Vec<u8>, Vec<usize>, Vec<GeruTensorEntry>, u64), GeruFormatError> {
        if self.tensors.is_empty() {
            return Err(GeruFormatError::InvalidSectionBounds(
                "container must contain at least one tensor",
            ));
        }
        let align64 = self.page_align as u64;

        let kv_bytes = serialize_kv_table(&self.kv)?;
        let kv_offset = HEADER_SIZE as u64;
        let kv_byte_len = kv_bytes.len() as u64;
        let toc_offset = kv_offset
            .checked_add(kv_byte_len)
            .ok_or(GeruFormatError::ArithmeticOverflow("toc_offset"))?;

        // Order global tensors (`layer_index == -1`) first, then layer blocks grouped by `(modality, layer_index, orig_idx)`
        let mut order: Vec<usize> = (0..self.tensors.len()).collect();
        order.sort_by_key(|&idx| {
            let t = &self.tensors[idx];
            let is_layer = t.layer_index >= 0;
            (is_layer, t.modality, t.layer_index, idx)
        });

        // First pass with dummy offsets to measure exact TOC byte length -> exact `data_section_offset`
        let mut toc_entries: Vec<GeruTensorEntry> = Vec::with_capacity(order.len());
        for &idx in &order {
            let t = &self.tensors[idx];
            let probe = GeruTensorEntry {
                name: t.name.clone(),
                modality: t.modality,
                role: t.role,
                layer_index: t.layer_index,
                encoding: t.encoding,
                n_dims: t.n_dims,
                dims: t.dims,
                payload_offset: 0,
                payload_byte_len: t.payload.len() as u64,
                scales_rel_offset: 0,
                scales_byte_len: 0,
                payload_crc32c: 0,
            };
            let (_, s_off, s_len) = probe.expected_geometry()?;
            toc_entries.push(GeruTensorEntry {
                scales_rel_offset: s_off,
                scales_byte_len: s_len,
                payload_crc32c: crc32c(&t.payload),
                ..probe
            });
        }

        let dummy_toc = serialize_toc(&toc_entries)?;
        let toc_byte_len = dummy_toc.len() as u64;
        let meta_end = toc_offset
            .checked_add(toc_byte_len)
            .ok_or(GeruFormatError::ArithmeticOverflow("meta_end"))?;
        let data_section_offset = round_up_u64(meta_end.max(align64), align64)?;

        // Assign 4096 B page-aligned offsets to every tensor and compute `layers_region`
        let mut cur_off = data_section_offset;
        let mut layers_start: Option<u64> = None;
        let mut layers_last_end: u64 = 0;

        for entry in &mut toc_entries {
            cur_off = round_up_u64(cur_off, align64)?;
            entry.payload_offset = cur_off;
            if entry.layer_index >= 0 && layers_start.is_none() {
                layers_start = Some(cur_off);
            }
            cur_off = cur_off
                .checked_add(entry.payload_byte_len)
                .ok_or(GeruFormatError::ArithmeticOverflow("cur_off + payload_byte_len"))?;
            if entry.layer_index >= 0 {
                layers_last_end = cur_off;
            }
        }

        let aligned_data_end = round_up_u64(cur_off, align64)?;
        let total_file_byte_len = aligned_data_end
            .checked_add(FOOTER_SIZE as u64)
            .ok_or(GeruFormatError::ArithmeticOverflow("total_file_byte_len"))?;
        let (layers_region_offset, layers_region_byte_len) = match layers_start {
            Some(ls) => {
                let lr_end = round_up_u64(layers_last_end, align64)?;
                (ls, lr_end - ls)
            }
            None => (0, 0),
        };

        let toc_bytes = serialize_toc(&toc_entries)?;
        debug_assert_eq!(toc_bytes.len() as u64, toc_byte_len);

        let prefix_usize = usize::try_from(data_section_offset)
            .map_err(|_| GeruFormatError::ArithmeticOverflow("data_section_offset usize"))?;
        let mut prefix = vec![0u8; prefix_usize];

        let hdr = GeruHeader {
            magic: HEADER_MAGIC,
            version_major: FORMAT_VERSION_MAJOR,
            version_minor: FORMAT_VERSION_MINOR,
            header_size: HEADER_SIZE,
            flags: self.flags,
            modality_mask: self.modality_mask,
            page_align: self.page_align,
            kv_count: self.kv.len() as u32,
            kv_offset,
            kv_byte_len,
            toc_offset,
            toc_byte_len,
            tensor_count: toc_entries.len() as u32,
            meta_crc32c: 0,
            data_section_offset,
            layers_region_offset,
            layers_region_byte_len,
            total_file_byte_len,
            _reserved0: 0,
            meta_sha256: [0u8; 32],
            source_manifest_sha256: self.source_manifest_sha256,
            signer_key_id: self.signer_key_id,
            signature_ed25519: self.signature_ed25519,
            _reserved_tail: [0u8; 4],
        };
        prefix[0..256].copy_from_slice(&hdr.to_bytes());
        let kv_start = kv_offset as usize;
        prefix[kv_start..kv_start + kv_bytes.len()].copy_from_slice(&kv_bytes);
        let toc_start = toc_offset as usize;
        prefix[toc_start..toc_start + toc_bytes.len()].copy_from_slice(&toc_bytes);

        reseal_container_metadata(&mut prefix)?;
        Ok((prefix, order, toc_entries, total_file_byte_len))
    }

    /// Builds the complete standalone `.geru` container in memory, placing global tensors
    /// (`layer_index == -1`) before the contiguous `4096 B`-aligned `layers_region` (`layer_index >= 0`),
    /// and appending the 64-byte [`GeruFooter`] ending with `FOOTER_MAGIC`.
    pub fn build_bytes(&self) -> Result<Vec<u8>, GeruFormatError> {
        let align = self.page_align as usize;
        let (prefix, order, toc_entries, total_file_byte_len) = self.plan_sealed_prefix()?;
        let final_hdr = GeruHeader::from_bytes(&prefix[0..256])?;
        let footer_offset = total_file_byte_len - FOOTER_SIZE as u64;
        let footer_bytes = GeruFooter::new_sealed(footer_offset, final_hdr.meta_sha256).to_bytes();

        let total_usize = usize::try_from(total_file_byte_len)
            .map_err(|_| GeruFormatError::ArithmeticOverflow("total_file_byte_len usize"))?;
        let mut out = vec![0u8; total_usize];
        out[..prefix.len()].copy_from_slice(&prefix);

        for (entry, &orig_idx) in toc_entries.iter().zip(order.iter()) {
            let p_start = entry.payload_offset as usize;
            let payload = &self.tensors[orig_idx].payload;
            debug_assert_eq!(p_start % align, 0);
            out[p_start..p_start + payload.len()].copy_from_slice(payload);
        }
        let footer_start = footer_offset as usize;
        out[footer_start..footer_start + FOOTER_SIZE as usize].copy_from_slice(&footer_bytes);

        Ok(out)
    }

    /// Writes the container atomically to `dest` using symlink/reparse rejection, exclusive
    /// `CREATE_NEW` `.tmp` creation, buffered streaming (zero duplicate whole-file heap allocation),
    /// `sync_all()`, and atomic rename commit.
    pub fn write_atomic(&self, dest: &Path) -> Result<(), GeruFormatError> {
        self.write_atomic_with_overwrite(dest, true)
    }

    pub fn write_atomic_with_overwrite(
        &self,
        dest: &Path,
        overwrite: bool,
    ) -> Result<(), GeruFormatError> {
        reject_if_symlink(dest)?;
        let (prefix, order, toc_entries, total_file_byte_len) = self.plan_sealed_prefix()?;
        let final_hdr = GeruHeader::from_bytes(&prefix[0..256])?;
        let footer_offset = total_file_byte_len - FOOTER_SIZE as u64;
        let footer_bytes = GeruFooter::new_sealed(footer_offset, final_hdr.meta_sha256).to_bytes();

        let (tmp_path, file) = create_unique_tmp_file(dest)?;
        let write_res = (|| -> std::io::Result<()> {
            let mut w = std::io::BufWriter::with_capacity(8 * 1024 * 1024, &file);
            let zero_page = [0u8; 4096];
            w.write_all(&prefix)?;
            let mut cursor = prefix.len() as u64;
            for (entry, &orig_idx) in toc_entries.iter().zip(order.iter()) {
                while cursor < entry.payload_offset {
                    let step = ((entry.payload_offset - cursor) as usize).min(zero_page.len());
                    w.write_all(&zero_page[..step])?;
                    cursor += step as u64;
                }
                let payload = &self.tensors[orig_idx].payload;
                w.write_all(payload)?;
                cursor += payload.len() as u64;
            }
            while cursor < footer_offset {
                let step = ((footer_offset - cursor) as usize).min(zero_page.len());
                w.write_all(&zero_page[..step])?;
                cursor += step as u64;
            }
            w.write_all(&footer_bytes)?;
            w.flush()?;
            drop(w);
            file.sync_all()?;
            Ok(())
        })();
        drop(file);
        if let Err(e) = write_res {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(GeruFormatError::IoError(e.to_string()));
        }
        if overwrite {
            commit_tmp_atomic(&tmp_path, dest)?;
        } else {
            commit_tmp_no_clobber(&tmp_path, dest)?;
        }
        Ok(())
    }
}

/// Pre-declared tensor specification for [`GeruStreamingWriter`], allowing multi-GiB models
/// to stream tensor payloads one-by-one directly to disk with `< 128 MiB` peak heap usage.
#[derive(Debug, Clone)]
pub struct GeruTensorPlan {
    pub name: String,
    pub modality: ModalityDomain,
    pub role: TensorRole,
    pub layer_index: i32,
    pub encoding: StorageEncoding,
    pub shape: Vec<u64>,
}

/// Streaming two-phase atomic `.geru` container writer for multi-GiB model packing:
/// 1. Validates all KV metadata and tensor geometries upfront, computing exact `4096 B` offsets.
/// 2. Reserves `[0 .. data_section_offset)` in an exclusive `.tmp` file and streams tensor payloads
///    sequentially in canonical order (`global` tensors first, then `0 .. L-1` layers), validating
///    finite scales and computing `payload_crc32c` on the fly.
/// 3. Seeks back to `0`, writes the sealed `GeruHeader` + `KV` + `TOC` (`CRC32C` + `SHA-256`),
///    flushes `sync_all()`, and atomically renames `.tmp -> dest`.
pub struct GeruStreamingWriter {
    dest: std::path::PathBuf,
    tmp_path: std::path::PathBuf,
    file: Option<std::fs::File>,
    writer: Option<std::io::BufWriter<std::fs::File>>,
    flags: u32,
    modality_mask: u32,
    page_align: u32,
    source_manifest_sha256: [u8; 32],
    kv_bytes: Vec<u8>,
    kv_count: u32,
    kv_offset: u64,
    toc_offset: u64,
    toc_byte_len: u64,
    data_section_offset: u64,
    layers_region_offset: u64,
    layers_region_byte_len: u64,
    total_file_byte_len: u64,
    toc_entries: Vec<GeruTensorEntry>,
    next_idx: usize,
    cursor: u64,
    committed: bool,
}

impl GeruStreamingWriter {
    pub fn begin(
        dest: &Path,
        flags: u32,
        modality_mask: u32,
        source_manifest_sha256: [u8; 32],
        kv: &BTreeMap<String, GeruKvValue>,
        plans: &[GeruTensorPlan],
    ) -> Result<Self, GeruFormatError> {
        reject_if_symlink(dest)?;
        if (flags & !KNOWN_FLAGS_MASK) != 0 || (modality_mask & !KNOWN_MODALITY_MASK) != 0 {
            return Err(GeruFormatError::NonZeroReservedOrPadding(
                "GeruStreamingWriter::begin unknown flags/modality_mask bits",
            ));
        }
        if (flags & FLAG_HAS_SIGNATURE) != 0 {
            return Err(GeruFormatError::InvalidSectionBounds(
                "FLAG_HAS_SIGNATURE is not supported by GeruStreamingWriter",
            ));
        }
        if plans.is_empty() {
            return Err(GeruFormatError::InvalidSectionBounds(
                "GeruStreamingWriter requires at least one tensor",
            ));
        }
        if plans.len() > MAX_TENSORS {
            return Err(GeruFormatError::DosLimitExceeded {
                context: "tensor_count",
                value: plans.len() as u64,
                limit: MAX_TENSORS as u64,
            });
        }
        let page_align = DEFAULT_PAGE_ALIGN;
        let align64 = page_align as u64;
        let kv_bytes = serialize_kv_table(kv)?;
        let kv_offset = HEADER_SIZE as u64;
        let kv_byte_len = kv_bytes.len() as u64;
        let toc_offset = kv_offset
            .checked_add(kv_byte_len)
            .ok_or(GeruFormatError::ArithmeticOverflow("toc_offset"))?;

        let mut seen = HashSet::with_capacity(plans.len());
        let mut order: Vec<usize> = (0..plans.len()).collect();
        order.sort_by_key(|&idx| {
            let p = &plans[idx];
            let is_layer = p.layer_index >= 0;
            (is_layer, p.modality, p.layer_index, idx)
        });
        // Require caller plans to already match canonical physical order (`layer_index == -1` first,
        // then ascending `(modality, layer_index)`) so sequential `write_next_tensor` writes without seeking!
        for (pos, &orig) in order.iter().enumerate() {
            if pos != orig {
                return Err(GeruFormatError::InvalidLayersRegion(format!(
                    "GeruStreamingWriter plans must be supplied in canonical order (global layer_index==-1 first, then ascending (modality, layer_index)); mismatch at index {}",
                    pos
                )));
            }
        }

        let mut toc_entries = Vec::with_capacity(plans.len());
        for p in plans {
            validate_tensor_name(&p.name)?;
            if !seen.insert(p.name.clone()) {
                return Err(GeruFormatError::DuplicateTensorName(p.name.clone()));
            }
            if p.shape.is_empty() || p.shape.len() > 6 {
                return Err(GeruFormatError::InvalidTensorGeometry {
                    tensor_name: p.name.clone(),
                    reason: format!("shape rank {} outside 1..=6", p.shape.len()),
                });
            }
            let mut dims = [0u64; 6];
            for (i, &d) in p.shape.iter().enumerate() {
                dims[i] = d;
            }
            let probe = GeruTensorEntry {
                name: p.name.clone(),
                modality: p.modality,
                role: p.role,
                layer_index: p.layer_index,
                encoding: p.encoding,
                n_dims: p.shape.len() as u8,
                dims,
                payload_offset: 0,
                payload_byte_len: 0,
                scales_rel_offset: 0,
                scales_byte_len: 0,
                payload_crc32c: 0,
            };
            let (expected_len, s_off, s_len) = probe.expected_geometry()?;
            toc_entries.push(GeruTensorEntry {
                payload_byte_len: expected_len,
                scales_rel_offset: s_off,
                scales_byte_len: s_len,
                ..probe
            });
        }

        let dummy_toc = serialize_toc(&toc_entries)?;
        let toc_byte_len = dummy_toc.len() as u64;
        let meta_end = toc_offset
            .checked_add(toc_byte_len)
            .ok_or(GeruFormatError::ArithmeticOverflow("meta_end"))?;
        let data_section_offset = round_up_u64(meta_end.max(align64), align64)?;

        let mut cur_off = data_section_offset;
        let mut layers_start: Option<u64> = None;
        let mut layers_last_end: u64 = 0;
        for entry in &mut toc_entries {
            cur_off = round_up_u64(cur_off, align64)?;
            entry.payload_offset = cur_off;
            if entry.layer_index >= 0 && layers_start.is_none() {
                layers_start = Some(cur_off);
            }
            cur_off = cur_off
                .checked_add(entry.payload_byte_len)
                .ok_or(GeruFormatError::ArithmeticOverflow("cur_off + payload_byte_len"))?;
            if entry.layer_index >= 0 {
                layers_last_end = cur_off;
            }
        }
        let aligned_data_end = round_up_u64(cur_off, align64)?;
        let total_file_byte_len = aligned_data_end
            .checked_add(FOOTER_SIZE as u64)
            .ok_or(GeruFormatError::ArithmeticOverflow("total_file_byte_len"))?;
        let (layers_region_offset, layers_region_byte_len) = match layers_start {
            Some(ls) => {
                let lr_end = round_up_u64(layers_last_end, align64)?;
                (ls, lr_end - ls)
            }
            None => (0, 0),
        };

        let (tmp_path, file) = create_unique_tmp_file(dest)?;
        let writer_file = match file.try_clone() {
            Ok(wf) => wf,
            Err(e) => {
                drop(file);
                let _ = std::fs::remove_file(&tmp_path);
                return Err(GeruFormatError::IoError(e.to_string()));
            }
        };
        let mut writer = std::io::BufWriter::with_capacity(16 * 1024 * 1024, writer_file);
        let zero_page = [0u8; 4096];
        let mut cur = 0u64;
        while cur < data_section_offset {
            let step = ((data_section_offset - cur) as usize).min(zero_page.len());
            if let Err(e) = writer.write_all(&zero_page[..step]) {
                drop(writer);
                drop(file);
                let _ = std::fs::remove_file(&tmp_path);
                return Err(GeruFormatError::IoError(e.to_string()));
            }
            cur += step as u64;
        }

        Ok(Self {
            dest: dest.to_path_buf(),
            tmp_path,
            file: Some(file),
            writer: Some(writer),
            flags,
            modality_mask,
            page_align,
            source_manifest_sha256,
            kv_bytes,
            kv_count: kv.len() as u32,
            kv_offset,
            toc_offset,
            toc_byte_len,
            data_section_offset,
            layers_region_offset,
            layers_region_byte_len,
            total_file_byte_len,
            toc_entries,
            next_idx: 0,
            cursor: data_section_offset,
            committed: false,
        })
    }

    #[inline]
    pub fn total_file_byte_len(&self) -> u64 {
        self.total_file_byte_len
    }

    #[inline]
    pub fn layers_region_byte_len(&self) -> u64 {
        self.layers_region_byte_len
    }

    #[inline]
    pub fn data_section_offset(&self) -> u64 {
        self.data_section_offset
    }

    /// Streams the next planned tensor's payload to disk, enforcing exact expected name, byte length,
    /// finite scale sanitization, `4096 B` alignment zero-padding, and `CRC32C` recording.
    pub fn write_next_tensor(&mut self, expected_name: &str, payload: &[u8]) -> Result<(), GeruFormatError> {
        if self.next_idx >= self.toc_entries.len() {
            return Err(GeruFormatError::InvalidSectionBounds(
                "write_next_tensor called after all planned tensors were written",
            ));
        }
        let entry = &mut self.toc_entries[self.next_idx];
        if entry.name != expected_name {
            return Err(GeruFormatError::InvalidTensorGeometry {
                tensor_name: expected_name.to_owned(),
                reason: format!("expected next planned tensor '{}' at index {}", entry.name, self.next_idx),
            });
        }
        if (payload.len() as u64) != entry.payload_byte_len {
            return Err(GeruFormatError::PayloadSizeMismatch {
                tensor_name: entry.name.clone(),
                declared: payload.len() as u64,
                expected: entry.payload_byte_len,
            });
        }
        entry.validate_payload_scales(payload)?;
        entry.payload_crc32c = crc32c(payload);

        let w = self
            .writer
            .as_mut()
            .ok_or_else(|| GeruFormatError::IoError("writer already finalized".into()))?;
        let zero_page = [0u8; 4096];
        while self.cursor < entry.payload_offset {
            let step = ((entry.payload_offset - self.cursor) as usize).min(zero_page.len());
            w.write_all(&zero_page[..step])
                .map_err(|e| GeruFormatError::IoError(e.to_string()))?;
            self.cursor += step as u64;
        }
        w.write_all(payload)
            .map_err(|e| GeruFormatError::IoError(e.to_string()))?;
        self.cursor += payload.len() as u64;
        self.next_idx += 1;
        Ok(())
    }

    /// Finalizes the trailing page pad, writes the 64-byte [`GeruFooter`], seeks to `0` to write
    /// the sealed `[0 .. data_section_offset)` metadata preamble (`CRC32C` + `SHA-256`), calls
    /// `sync_all()`, and atomically commits `.tmp -> dest`.
    pub fn finish(self) -> Result<GeruHeader, GeruFormatError> {
        self.finish_with_overwrite(true)
    }

    pub fn finish_with_overwrite(mut self, overwrite: bool) -> Result<GeruHeader, GeruFormatError> {
        use std::io::{Seek, SeekFrom};
        if self.next_idx != self.toc_entries.len() {
            return Err(GeruFormatError::InvalidSectionBounds(
                "GeruStreamingWriter::finish called before all planned tensors were written",
            ));
        }

        let toc_bytes = serialize_toc(&self.toc_entries)?;
        debug_assert_eq!(toc_bytes.len() as u64, self.toc_byte_len);

        let prefix_usize = usize::try_from(self.data_section_offset)
            .map_err(|_| GeruFormatError::ArithmeticOverflow("data_section_offset usize"))?;
        let mut prefix = vec![0u8; prefix_usize];
        let hdr = GeruHeader {
            magic: HEADER_MAGIC,
            version_major: FORMAT_VERSION_MAJOR,
            version_minor: FORMAT_VERSION_MINOR,
            header_size: HEADER_SIZE,
            flags: self.flags,
            modality_mask: self.modality_mask,
            page_align: self.page_align,
            kv_count: self.kv_count,
            kv_offset: self.kv_offset,
            kv_byte_len: self.kv_bytes.len() as u64,
            toc_offset: self.toc_offset,
            toc_byte_len: self.toc_byte_len,
            tensor_count: self.toc_entries.len() as u32,
            meta_crc32c: 0,
            data_section_offset: self.data_section_offset,
            layers_region_offset: self.layers_region_offset,
            layers_region_byte_len: self.layers_region_byte_len,
            total_file_byte_len: self.total_file_byte_len,
            _reserved0: 0,
            meta_sha256: [0u8; 32],
            source_manifest_sha256: self.source_manifest_sha256,
            signer_key_id: [0u8; 16],
            signature_ed25519: [0u8; 64],
            _reserved_tail: [0u8; 4],
        };
        prefix[0..256].copy_from_slice(&hdr.to_bytes());
        let kv_start = self.kv_offset as usize;
        prefix[kv_start..kv_start + self.kv_bytes.len()].copy_from_slice(&self.kv_bytes);
        let toc_start = self.toc_offset as usize;
        prefix[toc_start..toc_start + toc_bytes.len()].copy_from_slice(&toc_bytes);
        reseal_container_metadata(&mut prefix)?;
        let final_hdr = GeruHeader::from_bytes(&prefix[0..256])?;

        let footer_offset = self
            .total_file_byte_len
            .checked_sub(FOOTER_SIZE as u64)
            .ok_or(GeruFormatError::ArithmeticOverflow("footer_offset"))?;
        let footer_bytes = GeruFooter::new_sealed(footer_offset, final_hdr.meta_sha256).to_bytes();

        let mut w = self
            .writer
            .take()
            .ok_or_else(|| GeruFormatError::IoError("writer missing".into()))?;
        let zero_page = [0u8; 4096];
        while self.cursor < footer_offset {
            let step = ((footer_offset - self.cursor) as usize).min(zero_page.len());
            w.write_all(&zero_page[..step])
                .map_err(|e| GeruFormatError::IoError(e.to_string()))?;
            self.cursor += step as u64;
        }
        w.write_all(&footer_bytes)
            .map_err(|e| GeruFormatError::IoError(e.to_string()))?;
        self.cursor += FOOTER_SIZE as u64;
        debug_assert_eq!(self.cursor, self.total_file_byte_len);
        w.flush()
            .map_err(|e| GeruFormatError::IoError(e.to_string()))?;
        drop(w);

        let mut file = self
            .file
            .take()
            .ok_or_else(|| GeruFormatError::IoError("file handle missing".into()))?;
        file.seek(SeekFrom::Start(0))
            .map_err(|e| GeruFormatError::IoError(e.to_string()))?;
        file.write_all(&prefix)
            .map_err(|e| GeruFormatError::IoError(e.to_string()))?;
        file.sync_all()
            .map_err(|e| GeruFormatError::IoError(e.to_string()))?;
        drop(file);

        let commit_res = if overwrite {
            commit_tmp_atomic(&self.tmp_path, &self.dest)
        } else {
            commit_tmp_no_clobber(&self.tmp_path, &self.dest)
        };
        commit_res.map_err(|e| {
            if e.kind() == std::io::ErrorKind::PermissionDenied {
                GeruFormatError::IoError(format!("PermissionDenied: {}", e))
            } else {
                GeruFormatError::from(e)
            }
        })?;
        self.committed = true;
        Ok(final_hdr)
    }
}

impl Drop for GeruStreamingWriter {
    fn drop(&mut self) {
        // Close open handles before unlinking `.tmp` (required on Windows); remove orphan `.tmp`
        // whenever `finish()` did not commit atomically.
        let _ = self.writer.take();
        let _ = self.file.take();
        if !self.committed {
            let _ = std::fs::remove_file(&self.tmp_path);
        }
    }
}

#[inline]
fn round_up_u64(val: u64, align: u64) -> Result<u64, GeruFormatError> {
    let rem = val % align;
    if rem == 0 {
        Ok(val)
    } else {
        val.checked_add(align - rem)
            .ok_or(GeruFormatError::ArithmeticOverflow("round_up_u64"))
    }
}

/// Computes exact `(layers_vram_bytes, max_layer_vram_bytes)` across page-aligned layer plans.
///
/// For `UnifiedI8Row` (`10`) and `UnifiedI8RowG128Aux` (`11`) layer tensors, GPU VRAM footprint
/// excludes trailing CPU integer sum bytes (`scales_rel_offset` only, not `payload_byte_len`),
/// tightly packed at `256 B` sub-allocation alignment matching `LayerPlanGpu`.
pub fn plan_layers_region_vram_stats(
    plans: &[GeruTensorPlan],
    page_align: u64,
) -> Result<(u64, u64), GeruFormatError> {
    const VRAM_SUBALLOC_ALIGN: u64 = 256;
    if page_align < u64::from(DEFAULT_PAGE_ALIGN)
        || page_align > u64::from(MAX_PAGE_ALIGN)
        || !page_align.is_power_of_two()
    {
        return Err(GeruFormatError::InvalidPageAlign(
            u32::try_from(page_align).unwrap_or(u32::MAX),
        ));
    }
    let mut layer_entries: Vec<(ModalityDomain, i32, usize, u64, bool)> = Vec::new();
    for (idx, p) in plans.iter().enumerate() {
        if p.layer_index < 0 {
            continue;
        }
        if p.shape.is_empty() || p.shape.len() > 6 {
            return Err(GeruFormatError::InvalidTensorGeometry {
                tensor_name: p.name.clone(),
                reason: format!("shape rank {} outside 1..=6", p.shape.len()),
            });
        }
        let mut dims = [0u64; 6];
        for (i, &d) in p.shape.iter().enumerate() {
            dims[i] = d;
        }
        let probe = GeruTensorEntry {
            name: p.name.clone(),
            modality: p.modality,
            role: p.role,
            layer_index: p.layer_index,
            encoding: p.encoding,
            n_dims: p.shape.len() as u8,
            dims,
            payload_offset: 0,
            payload_byte_len: 0,
            scales_rel_offset: 0,
            scales_byte_len: 0,
            payload_crc32c: 0,
        };
        let (expected_len, expected_s_off, _) = probe.expected_geometry()?;
        let is_unified = matches!(
            p.encoding,
            StorageEncoding::UnifiedI8Row | StorageEncoding::UnifiedI8RowG128Aux
        );
        let gpu_len = if is_unified {
            expected_s_off
        } else {
            expected_len
        };
        layer_entries.push((p.modality, p.layer_index, idx, gpu_len, is_unified));
    }
    if layer_entries.is_empty() {
        return Ok((0, 0));
    }
    layer_entries.sort_by_key(|&(modality, layer_index, idx, _, _)| (modality, layer_index, idx));

    let mut total_layers_bytes = 0u64;
    let mut max_layer_bytes = 0u64;
    let mut start = 0usize;
    while start < layer_entries.len() {
        let key = (layer_entries[start].0, layer_entries[start].1);
        let mut end = start + 1;
        while end < layer_entries.len()
            && (layer_entries[end].0, layer_entries[end].1) == key
        {
            end += 1;
        }
        let group = &layer_entries[start..end];
        let any_unified = group.iter().any(|e| e.4);
        let tensor_align = if any_unified {
            VRAM_SUBALLOC_ALIGN.min(page_align)
        } else {
            page_align
        };
        let mut layer_cur = 0u64;
        for &(_, _, _, gpu_len, _) in group {
            layer_cur = round_up_u64(layer_cur, tensor_align)?;
            layer_cur = layer_cur
                .checked_add(gpu_len)
                .ok_or(GeruFormatError::ArithmeticOverflow("layers_vram_bytes"))?;
        }
        let span_len = round_up_u64(layer_cur, page_align)?;
        max_layer_bytes = max_layer_bytes.max(span_len);
        total_layers_bytes = total_layers_bytes
            .checked_add(span_len)
            .ok_or(GeruFormatError::ArithmeticOverflow("layers_vram_bytes"))?;
        start = end;
    }
    Ok((total_layers_bytes, max_layer_bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metadata::GpuModalitySpec;
    use std::collections::BTreeMap;

    #[test]
    fn gpu_dma_helpers_and_metadata_roundtrip() {
        let mut legacy_kv = BTreeMap::new();
        legacy_kv.insert("general.name".into(), GeruKvValue::String("legacy".into()));
        assert_eq!(GpuModalitySpec::from_kv_map(&legacy_kv).unwrap(), None);

        let plans = vec![
            GeruTensorPlan {
                name: "token_embd.weight".into(),
                modality: ModalityDomain::SharedGlobal,
                role: TensorRole::TokenEmbd,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![4, 8],
            },
            GeruTensorPlan {
                name: "blk.0.attn_norm.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnNorm,
                layer_index: 0,
                encoding: StorageEncoding::F32,
                shape: vec![64],
            },
            GeruTensorPlan {
                name: "blk.0.attn_q.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnQ,
                layer_index: 0,
                encoding: StorageEncoding::Rowq8TetradU8F32,
                shape: vec![32, 4],
            },
            GeruTensorPlan {
                name: "blk.1.ffn_gate.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnGate,
                layer_index: 1,
                encoding: StorageEncoding::Blockq8TetradU8F16,
                shape: vec![32, 4],
            },
        ];

        let (layers_vram, max_layer_vram) =
            plan_layers_region_vram_stats(&plans, u64::from(DEFAULT_PAGE_ALIGN)).unwrap();
        assert_eq!(layers_vram % u64::from(DEFAULT_PAGE_ALIGN), 0);
        assert!(max_layer_vram > 0 && max_layer_vram <= layers_vram);

        let spec = GpuModalitySpec {
            min_payload_align: DEFAULT_PAGE_ALIGN,
            min_scale_align: 128,
            layers_vram_bytes: layers_vram,
            max_layer_vram_bytes: max_layer_vram,
            panel_encoding: "rowq8_tetrad_u8_f32+blockq8_tetrad_u8_f16".into(),
        };

        let tmp = std::env::temp_dir().join(format!(
            "geru_gpu_meta_unit_{}.geru",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp);
        let mut kv = BTreeMap::new();
        for (k, v) in spec.to_kv_entries() {
            kv.insert(k, v);
        }
        let mut sw = GeruStreamingWriter::begin(
            &tmp,
            FLAG_TEXT_BACKBONE | FLAG_LAYER_GROUPED_4K | FLAG_GPU_DMA_READY,
            MODALITY_TEXT,
            [0x11u8; 32],
            &kv,
            &plans,
        )
        .unwrap();
        // Zero-initialized valid payloads (`0` scales are finite!)
        sw.write_next_tensor("token_embd.weight", &[0u8; 4 * 8 * 4])
            .unwrap();
        sw.write_next_tensor("blk.0.attn_norm.weight", &vec![0u8; 64 * 4])
            .unwrap();
        sw.write_next_tensor("blk.0.attn_q.weight", &[0u8; 128 + 4 * 4])
            .unwrap();
        sw.write_next_tensor("blk.1.ffn_gate.weight", &[0u8; 128 + 8])
            .unwrap();
        sw.finish().unwrap();

        let data = std::fs::read(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        let view = GeruContainerView::parse_and_validate(&data).unwrap();
        assert!(view.is_gpu_dma_ready());
        assert_eq!(view.layers_region_slice().len() as u64, layers_vram);
        let r0 = view.layer_byte_range(0).unwrap();
        let r1 = view.layer_byte_range(1).unwrap();
        assert_eq!(r0.0, 0);
        assert_eq!(r0.1, r1.0);
        assert_eq!(r1.1, layers_vram);
        assert_eq!(
            GpuModalitySpec::from_kv_map(view.kv()).unwrap().as_ref(),
            Some(&spec)
        );
    }

    #[test]
    fn gpu_tc_i8_encodings_and_twin_role_roundtrip_and_scale_validation() {
        let plans = vec![
            GeruTensorPlan {
                name: "blk.0.attn_norm.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnNorm,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![128],
            },
            GeruTensorPlan {
                name: "blk.0.attn_q.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnQ,
                layer_index: 0,
                encoding: StorageEncoding::GpuTcI8Row,
                shape: vec![128, 32],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_gate_up.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnGateUpTwin,
                layer_index: 0,
                encoding: StorageEncoding::GpuTcI8Group128,
                shape: vec![128, 64],
            },
        ];

        // AttnQ: 2 n_tile16 blocks * (64 + 16*128) = 2 * 2112 = 4224 B.
        // FfnGateUpTwin: (64/16) * (128/128) * 2080 = 4 * 2080 = 8320 B.
        let mut w_writer = GeruContainerWriter::new();
        w_writer
            .set_flags(FLAG_TEXT_BACKBONE | FLAG_LAYER_GROUPED_4K | FLAG_GPU_DMA_READY)
            .set_modality_mask(MODALITY_TEXT)
            .set_source_manifest_sha256([0x22u8; 32])
            .add_tensor(
                "blk.0.attn_norm.weight",
                ModalityDomain::TextBackbone,
                TensorRole::AttnNorm,
                -1,
                StorageEncoding::F32,
                &[128],
                vec![0u8; 128 * 4],
            )
            .unwrap()
            .add_tensor(
                "blk.0.attn_q.weight",
                ModalityDomain::TextBackbone,
                TensorRole::AttnQ,
                0,
                StorageEncoding::GpuTcI8Row,
                &[128, 32],
                vec![0u8; 2 * (64 + 16 * 128)],
            )
            .unwrap()
            .add_tensor(
                "blk.0.ffn_gate_up.weight",
                ModalityDomain::TextBackbone,
                TensorRole::FfnGateUpTwin,
                0,
                StorageEncoding::GpuTcI8Group128,
                &[128, 64],
                vec![0u8; 4 * 2080],
            )
            .unwrap();
        let bytes = w_writer.build_bytes().unwrap();
        let view = GeruContainerView::parse_and_validate(&bytes).unwrap();
        let norm_entry = view.tensor("blk.0.attn_norm.weight").unwrap();
        assert_eq!(norm_entry.layer_index, -1);
        let q_entry = view.tensor("blk.0.attn_q.weight").unwrap();
        assert_eq!(q_entry.encoding, StorageEncoding::GpuTcI8Row);
        assert_eq!(q_entry.scales_rel_offset, 0);
        assert_eq!(q_entry.scales_byte_len, 0);
        let twin_entry = view.tensor("blk.0.ffn_gate_up.weight").unwrap();
        assert_eq!(twin_entry.role, TensorRole::FfnGateUpTwin);
        assert_eq!(twin_entry.encoding, StorageEncoding::GpuTcI8Group128);
        assert_eq!(twin_entry.payload_byte_len, 8320);

        let (layers_vram, max_vram) =
            plan_layers_region_vram_stats(&plans, u64::from(DEFAULT_PAGE_ALIGN)).unwrap();
        assert_eq!(layers_vram, view.layers_region_slice().len() as u64);
        assert_eq!(max_vram, layers_vram);

        // NaN inside second tile of GpuTcI8Row must fail scale validation.
        let mut bad_row = vec![0u8; 2 * (64 + 16 * 128)];
        let bad_off = (64 + 16 * 128) + 8;
        bad_row[bad_off..bad_off + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(matches!(
            q_entry.validate_payload_scales(&bad_row),
            Err(GeruFormatError::NonFiniteScale {
                element_index: 18,
                ..
            })
        ));

        // Inf inside 3rd super-tile f16 scale header of GpuTcI8Group128 must fail.
        let mut bad_g128 = vec![0u8; 4 * 2080];
        let bad_g_off = 2 * 2080 + 6;
        bad_g128[bad_g_off..bad_g_off + 2].copy_from_slice(&0x7C00u16.to_le_bytes());
        assert!(matches!(
            twin_entry.validate_payload_scales(&bad_g128),
            Err(GeruFormatError::NonFiniteScale {
                element_index: 35,
                ..
            })
        ));
    }

    #[test]
    fn gpu_transform_spec_roundtrip_and_invalid_metadata_rejection() {
        use crate::metadata::GpuTransformSpec;

        let default_kv = BTreeMap::new();
        let parsed_empty = GpuTransformSpec::from_kv_map(&default_kv).unwrap();
        assert_eq!(parsed_empty, GpuTransformSpec::default());
        assert!(!parsed_empty.gamma_folded);
        assert_eq!(parsed_empty.hadamard_block, 0);
        assert!(!parsed_empty.tensor_has_hadamard(TensorRole::AttnQ));
        assert!(!parsed_empty.tensor_has_gamma_folded(TensorRole::AttnQ));

        let xform = GpuTransformSpec {
            gamma_folded: true,
            gamma_folded_roles: "ffn".into(),
            hadamard_block: 128,
            hadamard_roles: "qkv,wo,gate_up,wdown".into(),
            hadamard_2pass_roles: String::new(),
        };
        let mut kv = BTreeMap::new();
        xform.write_kv_map(&mut kv);
        assert!(!kv.contains_key(crate::metadata::keys::GPU_HADAMARD_2PASS_ROLES));
        let roundtrip = GpuTransformSpec::from_kv_map(&kv).unwrap();
        assert_eq!(roundtrip, xform);
        assert!(roundtrip.tensor_has_hadamard(TensorRole::AttnQ));
        assert!(roundtrip.tensor_has_hadamard(TensorRole::AttnOut));
        assert!(roundtrip.tensor_has_hadamard(TensorRole::FfnGateUpTwin));
        assert!(roundtrip.tensor_has_hadamard(TensorRole::FfnDown));
        assert!(!roundtrip.tensor_has_hadamard_2pass(TensorRole::AttnQ));
        assert!(!roundtrip.tensor_has_gamma_folded(TensorRole::AttnK));
        assert!(roundtrip.tensor_has_gamma_folded(TensorRole::FfnUp));
        assert!(roundtrip.tensor_has_gamma_folded(TensorRole::FfnGateUpTwin));
        assert!(!roundtrip.tensor_has_gamma_folded(TensorRole::AttnOut));
        assert!(!roundtrip.tensor_has_gamma_folded(TensorRole::FfnDown));

        let xform_2pass = GpuTransformSpec {
            gamma_folded: false,
            gamma_folded_roles: String::new(),
            hadamard_block: 128,
            hadamard_roles: "qkv,wo,gate_up,wdown".into(),
            hadamard_2pass_roles: "qkv,wo,gate_up".into(),
        };
        let mut kv_2p = BTreeMap::new();
        xform_2pass.write_kv_map(&mut kv_2p);
        let rt_2p = GpuTransformSpec::from_kv_map(&kv_2p).unwrap();
        assert_eq!(rt_2p, xform_2pass);
        assert!(rt_2p.tensor_has_hadamard_2pass(TensorRole::AttnQ));
        assert!(rt_2p.tensor_has_hadamard_2pass(TensorRole::AttnOut));
        assert!(rt_2p.tensor_has_hadamard_2pass(TensorRole::FfnGate));
        assert!(!rt_2p.tensor_has_hadamard_2pass(TensorRole::FfnDown));

        let xform_2pass_wdown = GpuTransformSpec {
            gamma_folded: false,
            gamma_folded_roles: String::new(),
            hadamard_block: 128,
            hadamard_roles: "qkv,wo,gate_up,wdown".into(),
            hadamard_2pass_roles: "qkv,wo,gate_up,wdown".into(),
        };
        let mut kv_2p_wdown = BTreeMap::new();
        xform_2pass_wdown.write_kv_map(&mut kv_2p_wdown);
        let rt_2p_wdown = GpuTransformSpec::from_kv_map(&kv_2p_wdown).unwrap();
        assert_eq!(rt_2p_wdown, xform_2pass_wdown);
        assert!(rt_2p_wdown.tensor_has_hadamard_2pass(TensorRole::FfnDown));

        let mut bad_2p_role = kv_2p.clone();
        bad_2p_role.insert(
            crate::metadata::keys::GPU_HADAMARD_2PASS_ROLES.into(),
            GeruKvValue::String("qkv,unknown".into()),
        );
        assert!(GpuTransformSpec::from_kv_map(&bad_2p_role).is_err());

        let mut missing_2p_base = BTreeMap::new();
        missing_2p_base.insert(
            crate::metadata::keys::GPU_HADAMARD_BLOCK.into(),
            GeruKvValue::U32(128),
        );
        missing_2p_base.insert(
            crate::metadata::keys::GPU_HADAMARD_ROLES.into(),
            GeruKvValue::String("wo".into()),
        );
        missing_2p_base.insert(
            crate::metadata::keys::GPU_HADAMARD_2PASS_ROLES.into(),
            GeruKvValue::String("qkv,wo".into()),
        );
        assert!(GpuTransformSpec::from_kv_map(&missing_2p_base).is_err());

        for bad_roles in [",", "qkv,", "qkv,,wo", "qkv,qkv"] {
            let mut dup_or_empty = kv_2p.clone();
            dup_or_empty.insert(
                crate::metadata::keys::GPU_HADAMARD_2PASS_ROLES.into(),
                GeruKvValue::String(bad_roles.into()),
            );
            assert!(
                GpuTransformSpec::from_kv_map(&dup_or_empty).is_err(),
                "expected rejection for malformed role list {bad_roles:?}"
            );
        }
        let mut ansi_role = kv_2p.clone();
        ansi_role.insert(
            crate::metadata::keys::GPU_HADAMARD_2PASS_ROLES.into(),
            GeruKvValue::String("\x1b[31mFAKE\x1b[0m".into()),
        );
        let ansi_err = GpuTransformSpec::from_kv_map(&ansi_role)
            .unwrap_err()
            .to_string();
        assert!(!ansi_err.contains('\x1b'), "ANSI escape leaked into error: {ansi_err:?}");

        let xform_all_gamma = GpuTransformSpec {
            gamma_folded: true,
            gamma_folded_roles: String::new(),
            hadamard_block: 128,
            hadamard_roles: "qkv,wo,gate_up,wdown".into(),
            hadamard_2pass_roles: String::new(),
        };
        assert!(xform_all_gamma.tensor_has_gamma_folded(TensorRole::AttnK));
        assert!(xform_all_gamma.tensor_has_gamma_folded(TensorRole::FfnUp));

        let mut bad_gamma_role = kv.clone();
        bad_gamma_role.insert(
            crate::metadata::keys::GPU_GAMMA_FOLDED_ROLES.into(),
            GeruKvValue::String("bogus".into()),
        );
        assert!(GpuTransformSpec::from_kv_map(&bad_gamma_role).is_err());

        let mut bad_block = kv.clone();
        bad_block.insert(
            crate::metadata::keys::GPU_HADAMARD_BLOCK.into(),
            GeruKvValue::U32(64),
        );
        assert!(GpuTransformSpec::from_kv_map(&bad_block).is_err());

        let mut bad_role = kv.clone();
        bad_role.insert(
            crate::metadata::keys::GPU_HADAMARD_ROLES.into(),
            GeruKvValue::String("qkv,bogus".into()),
        );
        assert!(GpuTransformSpec::from_kv_map(&bad_role).is_err());

        let mut missing_block = BTreeMap::new();
        missing_block.insert(
            crate::metadata::keys::GPU_HADAMARD_ROLES.into(),
            GeruKvValue::String("qkv".into()),
        );
        assert!(GpuTransformSpec::from_kv_map(&missing_block).is_err());

        assert_eq!(crate::metadata::keys::GPU_FAST_PER_ROW, "gpu.fast_per_row");
        assert_eq!(crate::metadata::keys::GPU_SMOOTH_WDOWN, "gpu.smooth_wdown");
        crate::metadata::validate_identifier(
            "kv_key",
            crate::metadata::keys::GPU_SMOOTH_WDOWN,
            crate::metadata::MAX_KV_KEY_LEN,
        )
        .unwrap();
        let mut gpu_mode_kv = BTreeMap::new();
        gpu_mode_kv.insert(
            crate::metadata::keys::GPU_FAST_PER_ROW.into(),
            GeruKvValue::Bool(true),
        );
        gpu_mode_kv.insert(
            crate::metadata::keys::GPU_SMOOTH_WDOWN.into(),
            GeruKvValue::Bool(false),
        );
        let wire = crate::metadata::serialize_kv_table(&gpu_mode_kv).unwrap();
        let parsed_kv =
            crate::metadata::parse_kv_table(&wire, gpu_mode_kv.len() as u32).unwrap();
        assert_eq!(parsed_kv.len(), 2);
        assert_eq!(
            parsed_kv
                .get(crate::metadata::keys::GPU_FAST_PER_ROW)
                .and_then(GeruKvValue::as_bool),
            Some(true)
        );
        assert_eq!(
            parsed_kv
                .get(crate::metadata::keys::GPU_SMOOTH_WDOWN)
                .and_then(GeruKvValue::as_bool),
            Some(false)
        );
    }

    #[test]
    fn streaming_writer_drop_and_finish_error_unlink_tmp() {
        let dir = std::env::temp_dir().join(format!("geru_streaming_tmp_cleanup_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let plans = vec![GeruTensorPlan {
            name: "token_embd.weight".into(),
            modality: ModalityDomain::SharedGlobal,
            role: TensorRole::TokenEmbd,
            layer_index: -1,
            encoding: StorageEncoding::F32,
            shape: vec![4],
        }];
        let kv = BTreeMap::new();
        let count_tmps = || -> usize {
            std::fs::read_dir(&dir)
                .unwrap()
                .filter_map(|e| e.ok())
                .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
                .count()
        };

        // 1. Drop before writing tensors must unlink `.tmp`.
        let dest_abort = dir.join("abort.geru");
        {
            let w = GeruStreamingWriter::begin(
                &dest_abort,
                FLAG_TEXT_BACKBONE,
                MODALITY_TEXT,
                [0u8; 32],
                &kv,
                &plans,
            )
            .unwrap();
            assert_eq!(count_tmps(), 1);
            drop(w);
        }
        assert_eq!(count_tmps(), 0, "aborted drop must not leak .tmp");
        assert!(!dest_abort.exists());

        // 2. Finish error after taking handles (e.g., commit fails because dest is a non-empty dir) must unlink `.tmp`.
        let dest_dir = dir.join("blocked.geru");
        std::fs::create_dir_all(&dest_dir).unwrap();
        std::fs::write(dest_dir.join("sentinel.txt"), b"keep").unwrap();
        let payload = [0u8; 16];
        {
            let mut w = GeruStreamingWriter::begin(
                &dest_dir,
                FLAG_TEXT_BACKBONE,
                MODALITY_TEXT,
                [0u8; 32],
                &kv,
                &plans,
            )
            .unwrap();
            w.write_next_tensor("token_embd.weight", &payload).unwrap();
            let err = w.finish().unwrap_err();
            assert!(matches!(err, GeruFormatError::IoError(_)), "expected IoError, got {:?}", err);
        }
        assert_eq!(count_tmps(), 0, "finish failure must not leak .tmp");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unified_i8_row_geometry_roundtrip_and_validation() {
        assert_eq!(
            StorageEncoding::from_u8(10).unwrap(),
            StorageEncoding::UnifiedI8Row
        );
        assert_eq!(
            StorageEncoding::from_u8(11).unwrap(),
            StorageEncoding::UnifiedI8RowG128Aux
        );

        let dir = std::env::temp_dir().join(format!(
            "geru_unified_container_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let in_dim = 256u64;
        let out_dim = 64u64;
        let n_tiles = out_dim / 16;
        let stride = 64 + 16 * in_dim; // 4160 B (% 64 == 0)
        let panel_len = n_tiles * stride; // 16640 B

        // Build UnifiedI8Row payload: [0..panel_len) GPU TC tiles + [i32; out_dim] LE sums
        let mut p10 = vec![0u8; (panel_len + out_dim * 4) as usize];
        for t in 0..(n_tiles as usize) {
            let off = t * (stride as usize);
            for r in 0..16 {
                p10[off + r * 4..off + r * 4 + 4].copy_from_slice(&0.25f32.to_le_bytes());
            }
        }
        let max_row_sum = (in_dim as i32) * 127;
        for r in 0..(out_dim as usize) {
            let s = if r % 2 == 0 { max_row_sum } else { -max_row_sum };
            let off = panel_len as usize + r * 4;
            p10[off..off + 4].copy_from_slice(&s.to_le_bytes());
        }

        // Build UnifiedI8RowG128Aux payload: [0..panel_len) GPU TC tiles + [i16; out_dim * (in_dim/128)] LE sums
        let k_groups = in_dim / 128; // 2
        let mut p11 = vec![0u8; (panel_len + out_dim * k_groups * 2) as usize];
        p11[..panel_len as usize].copy_from_slice(&p10[..panel_len as usize]);
        for idx in 0..((out_dim * k_groups) as usize) {
            let s: i16 = if idx % 2 == 0 { 16_256 } else { -16_256 };
            let off = panel_len as usize + idx * 2;
            p11[off..off + 2].copy_from_slice(&s.to_le_bytes());
        }

        let path = dir.join("unified.geru");
        let mut w = GeruContainerWriter::new();
        w.set_flags(FLAG_TEXT_BACKBONE);
        w.set_modality_mask(MODALITY_TEXT);
        w.insert_kv(
            crate::metadata::keys::GENERAL_NAME,
            GeruKvValue::String("unified-test".into()),
        )
        .unwrap();
        w.insert_kv(
            crate::metadata::keys::GERU_LAYOUT,
            GeruKvValue::String(crate::metadata::LAYOUT_UNIFIED_FAST_ROW.into()),
        )
        .unwrap();
        w.add_tensor(
            "blk.0.attn_q.weight",
            ModalityDomain::TextBackbone,
            TensorRole::AttnQ,
            0,
            StorageEncoding::UnifiedI8Row,
            &[in_dim, out_dim],
            p10.clone(),
        )
        .unwrap();
        w.add_tensor(
            "blk.0.ffn_down.weight",
            ModalityDomain::TextBackbone,
            TensorRole::FfnDown,
            0,
            StorageEncoding::UnifiedI8RowG128Aux,
            &[in_dim, out_dim],
            p11.clone(),
        )
        .unwrap();
        w.write_atomic(&path).unwrap();

        let raw_bytes = std::fs::read(&path).unwrap();
        let view = GeruContainerView::parse_and_validate(&raw_bytes).unwrap();
        view.verify_full_integrity().unwrap();
        let t_q = view.tensor("blk.0.attn_q.weight").unwrap();
        assert_eq!(t_q.encoding, StorageEncoding::UnifiedI8Row);
        assert_eq!(t_q.scales_rel_offset, panel_len);
        assert_eq!(t_q.scales_byte_len, out_dim * 4);
        assert_eq!(t_q.payload_byte_len, panel_len + out_dim * 4);
        let t_d = view.tensor("blk.0.ffn_down.weight").unwrap();
        assert_eq!(t_d.encoding, StorageEncoding::UnifiedI8RowG128Aux);
        assert_eq!(t_d.scales_rel_offset, panel_len);
        assert_eq!(t_d.scales_byte_len, out_dim * k_groups * 2);
        assert_eq!(t_d.payload_byte_len, panel_len + out_dim * k_groups * 2);

        // GPU VRAM stats exclude trailing aux sums and suballoc-align at 256 B
        let plans = vec![
            GeruTensorPlan {
                name: "blk.0.attn_q.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::AttnQ,
                layer_index: 0,
                encoding: StorageEncoding::UnifiedI8Row,
                shape: vec![in_dim, out_dim],
            },
            GeruTensorPlan {
                name: "blk.0.ffn_down.weight".into(),
                modality: ModalityDomain::TextBackbone,
                role: TensorRole::FfnDown,
                layer_index: 0,
                encoding: StorageEncoding::UnifiedI8RowG128Aux,
                shape: vec![in_dim, out_dim],
            },
        ];
        let (vram_total, vram_max) =
            plan_layers_region_vram_stats(&plans, DEFAULT_PAGE_ALIGN as u64).unwrap();
        let expected_cur = round_up_u64(panel_len, 256).unwrap() + panel_len;
        let expected_span = round_up_u64(expected_cur, 4096).unwrap();
        assert_eq!(vram_total, expected_span);
        assert_eq!(vram_max, expected_span);
        assert!(vram_total < view.layers_region_slice().len() as u64);

        // NaN scale rejection
        let mut p10_nan = p10.clone();
        p10_nan[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(matches!(
            t_q.validate_payload_scales(&p10_nan),
            Err(GeruFormatError::NonFiniteScale { .. })
        ));

        // Out-of-range row sum rejection (UnifiedI8Row: |sum| > 127 * in_dim)
        let mut p10_bad_sum = p10.clone();
        let bad_i32 = max_row_sum + 1;
        p10_bad_sum[panel_len as usize..panel_len as usize + 4]
            .copy_from_slice(&bad_i32.to_le_bytes());
        assert!(matches!(
            t_q.validate_payload_scales(&p10_bad_sum),
            Err(GeruFormatError::InvalidAuxSum {
                element_index: 0,
                ..
            })
        ));

        // Out-of-range group128 sum rejection (UnifiedI8RowG128Aux: |sum| > 16256)
        let mut p11_bad_sum = p11.clone();
        let bad_i16: i16 = -16_257;
        p11_bad_sum[panel_len as usize + 2..panel_len as usize + 4]
            .copy_from_slice(&bad_i16.to_le_bytes());
        assert!(matches!(
            t_d.validate_payload_scales(&p11_bad_sum),
            Err(GeruFormatError::InvalidAuxSum {
                element_index: 1,
                ..
            })
        ));

        // Geometry alignment rejections
        let bad_geom = GeruTensorEntry {
            dims: [96, 64, 0, 0, 0, 0],
            ..t_d.clone()
        };
        assert!(matches!(
            bad_geom.expected_geometry(),
            Err(GeruFormatError::InvalidTensorGeometry { .. })
        ));

        drop(view);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
