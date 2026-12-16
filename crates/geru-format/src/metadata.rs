// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Typed binary KV metadata table (`GeruKvValue`), canonical key constants, and typed
//! multimodal configuration specifications (`general.*`, `text.*`, `tokenizer.*`, `vision.*`, `audio.*`).

use std::collections::BTreeMap;

use crate::error::GeruFormatError;

/// Maximum number of KV entries permitted in a standalone `.geru` container.
pub const MAX_KV_COUNT: usize = 4_096;

/// Maximum UTF-8 byte length of a KV key identifier.
pub const MAX_KV_KEY_LEN: usize = 256;

/// Maximum number of elements permitted in a KV `ArrayString` / numeric array entry.
pub const MAX_KV_ARRAY_LEN: usize = 2_000_000;

/// Maximum byte size of the entire serialized KV section (`64 MiB`).
pub const MAX_KV_SECTION_BYTES: u64 = 64 * 1024 * 1024;

/// Minimum wire byte length of a valid KV entry (`u16` key_len + 1B key + `u8` tag + 1B Bool).
pub const MIN_KV_ENTRY_WIRE_BYTES: u64 = 5;

/// Validates a strict ASCII identifier (`KV key` or `tensor name`):
/// - Non-empty, `<= max_len` bytes
/// - Contains only `[A-Za-z0-9._-]`
/// - Does NOT contain `..` (path traversal), `/`, `\`, NUL, or control/whitespace chars
/// - Does NOT start with `.` or `-`, and does NOT end with `.`
pub fn validate_identifier(
    kind: &'static str,
    ident: &str,
    max_len: usize,
) -> Result<(), GeruFormatError> {
    let bytes = ident.as_bytes();
    if bytes.is_empty() {
        return Err(GeruFormatError::InvalidIdentifier {
            kind,
            reason: "identifier must not be empty".into(),
        });
    }
    if bytes.len() > max_len {
        return Err(GeruFormatError::InvalidIdentifier {
            kind,
            reason: format!("length {} exceeds limit {}", bytes.len(), max_len),
        });
    }
    if ident.contains("..") {
        return Err(GeruFormatError::InvalidIdentifier {
            kind,
            reason: format!(
                "forbidden '..' sequence in '{}'",
                crate::sanitize::sanitize_for_terminal(ident)
            ),
        });
    }
    if bytes[0] == b'.' || bytes[0] == b'-' || bytes[bytes.len() - 1] == b'.' {
        return Err(GeruFormatError::InvalidIdentifier {
            kind,
            reason: format!(
                "forbidden leading/trailing delimiter in '{}'",
                crate::sanitize::sanitize_for_terminal(ident)
            ),
        });
    }
    for &b in bytes {
        let ok = b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-';
        if !ok {
            return Err(GeruFormatError::InvalidIdentifier {
                kind,
                reason: format!(
                    "forbidden byte {:#04x} in '{}'",
                    b,
                    crate::sanitize::sanitize_for_terminal(ident)
                ),
            });
        }
    }
    Ok(())
}

/// Validates a tensor TOC name (`<= 256` bytes, strict ASCII identifier, zero path traversal).
#[inline]
pub fn validate_tensor_name(name: &str) -> Result<(), GeruFormatError> {
    validate_identifier("tensor_name", name, crate::container::MAX_NAME_LEN)
}

/// Canonical KV metadata key constants for standalone `.geru` v0.1 containers.
pub mod keys {
    // General container & provenance keys
    pub const GENERAL_ARCHITECTURE: &str = "general.architecture";
    pub const GENERAL_NAME: &str = "general.name";
    pub const GENERAL_TASK: &str = "general.task";
    pub const GENERAL_SOURCE_FORMAT: &str = "general.source_format";

    // Text backbone keys
    pub const TEXT_HIDDEN_SIZE: &str = "text.hidden_size";
    pub const TEXT_LAYER_COUNT: &str = "text.layer_count";
    pub const TEXT_HEAD_COUNT: &str = "text.head_count";
    pub const TEXT_KV_HEAD_COUNT: &str = "text.kv_head_count";
    pub const TEXT_HEAD_DIM: &str = "text.head_dim";
    pub const TEXT_FFN_SIZE: &str = "text.ffn_size";
    pub const TEXT_RMS_NORM_EPS: &str = "text.rms_norm_eps";
    pub const TEXT_ROPE_THETA: &str = "text.rope_theta";
    pub const TEXT_CONTEXT_LENGTH: &str = "text.context_length";
    pub const TEXT_POOLING_TYPE: &str = "text.pooling_type";
    pub const TEXT_MRL_DIMS: &str = "text.mrl_dims";
    pub const TEXT_NORM_PLUS_ONE: &str = "text.norm_plus_one";
    pub const TEXT_ROPE_NEOX: &str = "text.rope_neox";
    pub const TEXT_EMBED_SCALE: &str = "text.embed_scale";
    pub const TEXT_FFN_GLU_TANH: &str = "text.ffn_glu_tanh";
    pub const TEXT_USE_LAYER_NORM: &str = "text.use_layer_norm";
    pub const TEXT_POST_NORM: &str = "text.post_norm";
    pub const TEXT_HAS_POSITION_EMBD: &str = "text.has_position_embd";
    pub const TEXT_ATTENTION_CAUSAL: &str = "text.attention_causal";

    // Embedded tokenizer keys
    pub const TOKENIZER_MODEL: &str = "tokenizer.model";
    pub const TOKENIZER_PRE_TOKENIZER: &str = "tokenizer.pre_tokenizer";
    pub const TOKENIZER_TOKENS: &str = "tokenizer.tokens";
    pub const TOKENIZER_MERGES: &str = "tokenizer.merges";
    pub const TOKENIZER_SCORES: &str = "tokenizer.scores";
    pub const TOKENIZER_TOKEN_TYPES: &str = "tokenizer.token_types";
    pub const TOKENIZER_BOS_TOKEN_ID: &str = "tokenizer.bos_token_id";
    pub const TOKENIZER_EOS_TOKEN_ID: &str = "tokenizer.eos_token_id";
    pub const TOKENIZER_UNK_TOKEN_ID: &str = "tokenizer.unk_token_id";
    pub const TOKENIZER_PAD_TOKEN_ID: &str = "tokenizer.pad_token_id";
    pub const TOKENIZER_ADD_BOS: &str = "tokenizer.add_bos";
    pub const TOKENIZER_ADD_EOS: &str = "tokenizer.add_eos";

    // Vision modality encoder & projector keys
    pub const VISION_ENCODER_TYPE: &str = "vision.encoder_type";
    pub const VISION_IMAGE_SIZE: &str = "vision.image_size";
    pub const VISION_PATCH_SIZE: &str = "vision.patch_size";
    pub const VISION_TEMPORAL_PATCH_SIZE: &str = "vision.temporal_patch_size";
    pub const VISION_IN_CHANNELS: &str = "vision.in_channels";
    pub const VISION_HIDDEN_SIZE: &str = "vision.hidden_size";
    pub const VISION_LAYER_COUNT: &str = "vision.layer_count";
    pub const VISION_HEAD_COUNT: &str = "vision.head_count";
    pub const VISION_SPATIAL_MERGE_SIZE: &str = "vision.spatial_merge_size";
    pub const VISION_IMAGE_MEAN: &str = "vision.image_mean";
    pub const VISION_IMAGE_STD: &str = "vision.image_std";
    pub const VISION_PROJECTOR_TYPE: &str = "vision.projector_type";
    pub const VISION_IMAGE_TOKEN_ID: &str = "vision.image_token_id";

    // Audio modality encoder & projector keys
    pub const AUDIO_ENCODER_TYPE: &str = "audio.encoder_type";
    pub const AUDIO_SAMPLE_RATE: &str = "audio.sample_rate";
    pub const AUDIO_N_MELS: &str = "audio.n_mels";
    pub const AUDIO_N_FFT: &str = "audio.n_fft";
    pub const AUDIO_HOP_LENGTH: &str = "audio.hop_length";
    pub const AUDIO_CHUNK_SECONDS: &str = "audio.chunk_seconds";
    pub const AUDIO_CONV_STRIDES: &str = "audio.conv_strides";
    pub const AUDIO_HIDDEN_SIZE: &str = "audio.hidden_size";
    pub const AUDIO_LAYER_COUNT: &str = "audio.layer_count";
    pub const AUDIO_HEAD_COUNT: &str = "audio.head_count";
    pub const AUDIO_PROJECTOR_TYPE: &str = "audio.projector_type";
    pub const AUDIO_AUDIO_TOKEN_ID: &str = "audio.audio_token_id";

    // GPU runtime / DMA metadata keys (`gpu.*`)
    pub const GPU_MIN_PAYLOAD_ALIGN: &str = "gpu.min_payload_align";
    pub const GPU_MIN_SCALE_ALIGN: &str = "gpu.min_scale_align";
    pub const GPU_LAYERS_VRAM_BYTES: &str = "gpu.layers_vram_bytes";
    pub const GPU_MAX_LAYER_VRAM_BYTES: &str = "gpu.max_layer_vram_bytes";
    pub const GPU_PANEL_ENCODING: &str = "gpu.panel_encoding";
    pub const GPU_GAMMA_FOLDED: &str = "gpu.gamma_folded";
    pub const GPU_GAMMA_FOLDED_ROLES: &str = "gpu.gamma_folded_roles";
    pub const GPU_HADAMARD_BLOCK: &str = "gpu.hadamard_block";
    pub const GPU_HADAMARD_ROLES: &str = "gpu.hadamard_roles";
    pub const GPU_HADAMARD_2PASS_ROLES: &str = "gpu.hadamard_2pass_roles";
    pub const GPU_FAST_PER_ROW: &str = "gpu.fast_per_row";
    pub const GPU_SMOOTH_WDOWN: &str = "gpu.smooth_wdown";
    /// Canonical layout tag (`"unified_fast_row"`, `"group128_strict"`, `"gpu_fast_row"`, or `"gpu_fast_row_smooth"`).
    pub const GERU_LAYOUT: &str = "geru.layout";
}

/// Canonical `.geru` container layout identifiers (`geru.layout`).
pub const LAYOUT_UNIFIED_FAST_ROW: &str = "unified_fast_row";
pub const LAYOUT_GROUP128_STRICT: &str = "group128_strict";
pub const LAYOUT_GPU_FAST_ROW: &str = "gpu_fast_row";
pub const LAYOUT_GPU_FAST_ROW_SMOOTH: &str = "gpu_fast_row_smooth";

/// Typed binary value stored in the `.geru` KV metadata section.
#[derive(Debug, Clone, PartialEq)]
pub enum GeruKvValue {
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Bytes(Vec<u8>),
    ArrayString(Vec<String>),
    ArrayI32(Vec<i32>),
    ArrayU32(Vec<u32>),
    ArrayF32(Vec<f32>),
    ArrayU64(Vec<u64>),
}

const TAG_U32: u8 = 1;
const TAG_I32: u8 = 2;
const TAG_U64: u8 = 3;
const TAG_I64: u8 = 4;
const TAG_F32: u8 = 5;
const TAG_F64: u8 = 6;
const TAG_BOOL: u8 = 7;
const TAG_STRING: u8 = 8;
const TAG_BYTES: u8 = 9;
const TAG_ARRAY_STRING: u8 = 10;
const TAG_ARRAY_I32: u8 = 11;
const TAG_ARRAY_U32: u8 = 12;
const TAG_ARRAY_F32: u8 = 13;
const TAG_ARRAY_U64: u8 = 14;

impl GeruKvValue {
    #[inline]
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            Self::U32(v) => Some(*v),
            _ => None,
        }
    }

    #[inline]
    pub fn as_i32(&self) -> Option<i32> {
        match self {
            Self::I32(v) => Some(*v),
            _ => None,
        }
    }

    #[inline]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U64(v) => Some(*v),
            _ => None,
        }
    }

    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::I64(v) => Some(*v),
            _ => None,
        }
    }

    #[inline]
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            _ => None,
        }
    }

    #[inline]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::F64(v) => Some(*v),
            _ => None,
        }
    }

    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }

    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Bytes(b) => Some(b.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_str_slice(&self) -> Option<&[String]> {
        match self {
            Self::ArrayString(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_i32_slice(&self) -> Option<&[i32]> {
        match self {
            Self::ArrayI32(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_u32_slice(&self) -> Option<&[u32]> {
        match self {
            Self::ArrayU32(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        match self {
            Self::ArrayF32(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_u64_slice(&self) -> Option<&[u64]> {
        match self {
            Self::ArrayU64(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn write_into(&self, out: &mut Vec<u8>) -> Result<(), GeruFormatError> {
        match self {
            Self::U32(v) => {
                out.push(TAG_U32);
                out.extend_from_slice(&v.to_le_bytes());
            }
            Self::I32(v) => {
                out.push(TAG_I32);
                out.extend_from_slice(&v.to_le_bytes());
            }
            Self::U64(v) => {
                out.push(TAG_U64);
                out.extend_from_slice(&v.to_le_bytes());
            }
            Self::I64(v) => {
                out.push(TAG_I64);
                out.extend_from_slice(&v.to_le_bytes());
            }
            Self::F32(v) => {
                if !v.is_finite() {
                    return Err(GeruFormatError::InvalidKvStream(format!(
                        "cannot serialize non-finite F32 KV value: {}",
                        v
                    )));
                }
                out.push(TAG_F32);
                out.extend_from_slice(&v.to_le_bytes());
            }
            Self::F64(v) => {
                if !v.is_finite() {
                    return Err(GeruFormatError::InvalidKvStream(format!(
                        "cannot serialize non-finite F64 KV value: {}",
                        v
                    )));
                }
                out.push(TAG_F64);
                out.extend_from_slice(&v.to_le_bytes());
            }
            Self::Bool(v) => {
                out.push(TAG_BOOL);
                out.push(if *v { 1 } else { 0 });
            }
            Self::String(s) => {
                let len = u32::try_from(s.len())
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("kv string len > u32::MAX"))?;
                out.push(TAG_STRING);
                out.extend_from_slice(&len.to_le_bytes());
                out.extend_from_slice(s.as_bytes());
            }
            Self::Bytes(b) => {
                let len = u32::try_from(b.len())
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("kv bytes len > u32::MAX"))?;
                out.push(TAG_BYTES);
                out.extend_from_slice(&len.to_le_bytes());
                out.extend_from_slice(b);
            }
            Self::ArrayString(items) => {
                if items.len() > MAX_KV_ARRAY_LEN {
                    return Err(GeruFormatError::DosLimitExceeded {
                        context: "kv ArrayString write len",
                        value: items.len() as u64,
                        limit: MAX_KV_ARRAY_LEN as u64,
                    });
                }
                let count = u32::try_from(items.len())
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("kv array len > u32::MAX"))?;
                out.push(TAG_ARRAY_STRING);
                out.extend_from_slice(&count.to_le_bytes());
                for s in items {
                    let len = u32::try_from(s.len()).map_err(|_| {
                        GeruFormatError::ArithmeticOverflow("kv array string len > u32::MAX")
                    })?;
                    out.extend_from_slice(&len.to_le_bytes());
                    out.extend_from_slice(s.as_bytes());
                }
            }
            Self::ArrayI32(items) => {
                if items.len() > MAX_KV_ARRAY_LEN {
                    return Err(GeruFormatError::DosLimitExceeded {
                        context: "kv ArrayI32 write len",
                        value: items.len() as u64,
                        limit: MAX_KV_ARRAY_LEN as u64,
                    });
                }
                let count = u32::try_from(items.len())
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("kv array len > u32::MAX"))?;
                out.push(TAG_ARRAY_I32);
                out.extend_from_slice(&count.to_le_bytes());
                for &v in items {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Self::ArrayU32(items) => {
                if items.len() > MAX_KV_ARRAY_LEN {
                    return Err(GeruFormatError::DosLimitExceeded {
                        context: "kv ArrayU32 write len",
                        value: items.len() as u64,
                        limit: MAX_KV_ARRAY_LEN as u64,
                    });
                }
                let count = u32::try_from(items.len())
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("kv array len > u32::MAX"))?;
                out.push(TAG_ARRAY_U32);
                out.extend_from_slice(&count.to_le_bytes());
                for &v in items {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Self::ArrayF32(items) => {
                if items.len() > MAX_KV_ARRAY_LEN {
                    return Err(GeruFormatError::DosLimitExceeded {
                        context: "kv ArrayF32 write len",
                        value: items.len() as u64,
                        limit: MAX_KV_ARRAY_LEN as u64,
                    });
                }
                for (idx, &v) in items.iter().enumerate() {
                    if !v.is_finite() {
                        return Err(GeruFormatError::InvalidKvStream(format!(
                            "cannot serialize non-finite ArrayF32 KV element[{}]: {}",
                            idx, v
                        )));
                    }
                }
                let count = u32::try_from(items.len())
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("kv array len > u32::MAX"))?;
                out.push(TAG_ARRAY_F32);
                out.extend_from_slice(&count.to_le_bytes());
                for &v in items {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Self::ArrayU64(items) => {
                if items.len() > MAX_KV_ARRAY_LEN {
                    return Err(GeruFormatError::DosLimitExceeded {
                        context: "kv ArrayU64 write len",
                        value: items.len() as u64,
                        limit: MAX_KV_ARRAY_LEN as u64,
                    });
                }
                let count = u32::try_from(items.len())
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("kv array len > u32::MAX"))?;
                out.push(TAG_ARRAY_U64);
                out.extend_from_slice(&count.to_le_bytes());
                for &v in items {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        Ok(())
    }

    fn read_from(buf: &[u8], cursor: &mut usize) -> Result<Self, GeruFormatError> {
        let take = |cur: &mut usize, n: usize| -> Result<&[u8], GeruFormatError> {
            let end = cur
                .checked_add(n)
                .ok_or(GeruFormatError::ArithmeticOverflow("kv stream cursor"))?;
            if end > buf.len() {
                return Err(GeruFormatError::InvalidKvStream(format!(
                    "unexpected EOF reading {} B at offset {} (section len {})",
                    n,
                    *cur,
                    buf.len()
                )));
            }
            let s = &buf[*cur..end];
            *cur = end;
            Ok(s)
        };

        let tag = take(cursor, 1)?[0];
        match tag {
            TAG_U32 => {
                let b = take(cursor, 4)?;
                Ok(Self::U32(u32::from_le_bytes([b[0], b[1], b[2], b[3]])))
            }
            TAG_I32 => {
                let b = take(cursor, 4)?;
                Ok(Self::I32(i32::from_le_bytes([b[0], b[1], b[2], b[3]])))
            }
            TAG_U64 => {
                let b = take(cursor, 8)?;
                Ok(Self::U64(u64::from_le_bytes(b.try_into().unwrap())))
            }
            TAG_I64 => {
                let b = take(cursor, 8)?;
                Ok(Self::I64(i64::from_le_bytes(b.try_into().unwrap())))
            }
            TAG_F32 => {
                let b = take(cursor, 4)?;
                let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                if !v.is_finite() {
                    return Err(GeruFormatError::InvalidKvStream(format!(
                        "non-finite F32 KV value: {}",
                        v
                    )));
                }
                Ok(Self::F32(v))
            }
            TAG_F64 => {
                let b = take(cursor, 8)?;
                let v = f64::from_le_bytes(b.try_into().unwrap());
                if !v.is_finite() {
                    return Err(GeruFormatError::InvalidKvStream(format!(
                        "non-finite F64 KV value: {}",
                        v
                    )));
                }
                Ok(Self::F64(v))
            }
            TAG_BOOL => {
                let v = take(cursor, 1)?[0];
                match v {
                    0 => Ok(Self::Bool(false)),
                    1 => Ok(Self::Bool(true)),
                    _ => Err(GeruFormatError::InvalidKvStream(format!(
                        "invalid Bool byte {:#04x} (must be 0 or 1)",
                        v
                    ))),
                }
            }
            TAG_STRING => {
                let lb = take(cursor, 4)?;
                let len = usize::try_from(u32::from_le_bytes([lb[0], lb[1], lb[2], lb[3]]))
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("kv string len"))?;
                let sb = take(cursor, len)?;
                let s = std::str::from_utf8(sb)
                    .map_err(|e| GeruFormatError::InvalidKvStream(format!("invalid UTF-8 string: {}", e)))?;
                Ok(Self::String(s.to_owned()))
            }
            TAG_BYTES => {
                let lb = take(cursor, 4)?;
                let len = usize::try_from(u32::from_le_bytes([lb[0], lb[1], lb[2], lb[3]]))
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("kv bytes len"))?;
                let bb = take(cursor, len)?;
                Ok(Self::Bytes(bb.to_vec()))
            }
            TAG_ARRAY_STRING => {
                let cb = take(cursor, 4)?;
                let count = usize::try_from(u32::from_le_bytes([cb[0], cb[1], cb[2], cb[3]]))
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("kv array string count"))?;
                if count > MAX_KV_ARRAY_LEN {
                    return Err(GeruFormatError::DosLimitExceeded {
                        context: "kv ArrayString len",
                        value: count as u64,
                        limit: MAX_KV_ARRAY_LEN as u64,
                    });
                }
                let min_bytes = count
                    .checked_mul(4)
                    .ok_or(GeruFormatError::ArithmeticOverflow("kv array string min bytes"))?;
                if buf.len().saturating_sub(*cursor) < min_bytes {
                    return Err(GeruFormatError::DosLimitExceeded {
                        context: "kv ArrayString unfunded count",
                        value: min_bytes as u64,
                        limit: buf.len().saturating_sub(*cursor) as u64,
                    });
                }
                let mut items = Vec::with_capacity(count);
                for _ in 0..count {
                    let lb = take(cursor, 4)?;
                    let len = usize::try_from(u32::from_le_bytes([lb[0], lb[1], lb[2], lb[3]]))
                        .map_err(|_| GeruFormatError::ArithmeticOverflow("kv item string len"))?;
                    let sb = take(cursor, len)?;
                    let s = std::str::from_utf8(sb).map_err(|e| {
                        GeruFormatError::InvalidKvStream(format!("invalid UTF-8 array string: {}", e))
                    })?;
                    items.push(s.to_owned());
                }
                Ok(Self::ArrayString(items))
            }
            TAG_ARRAY_I32 => {
                let cb = take(cursor, 4)?;
                let count = usize::try_from(u32::from_le_bytes([cb[0], cb[1], cb[2], cb[3]]))
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("kv array i32 count"))?;
                if count > MAX_KV_ARRAY_LEN {
                    return Err(GeruFormatError::DosLimitExceeded {
                        context: "kv ArrayI32 len",
                        value: count as u64,
                        limit: MAX_KV_ARRAY_LEN as u64,
                    });
                }
                let byte_len = count
                    .checked_mul(4)
                    .ok_or(GeruFormatError::ArithmeticOverflow("kv array i32 byte_len"))?;
                let raw = take(cursor, byte_len)?;
                let mut out = Vec::with_capacity(count);
                for c in raw.chunks_exact(4) {
                    out.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                Ok(Self::ArrayI32(out))
            }
            TAG_ARRAY_U32 => {
                let cb = take(cursor, 4)?;
                let count = usize::try_from(u32::from_le_bytes([cb[0], cb[1], cb[2], cb[3]]))
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("kv array u32 count"))?;
                if count > MAX_KV_ARRAY_LEN {
                    return Err(GeruFormatError::DosLimitExceeded {
                        context: "kv ArrayU32 len",
                        value: count as u64,
                        limit: MAX_KV_ARRAY_LEN as u64,
                    });
                }
                let byte_len = count
                    .checked_mul(4)
                    .ok_or(GeruFormatError::ArithmeticOverflow("kv array u32 byte_len"))?;
                let raw = take(cursor, byte_len)?;
                let mut out = Vec::with_capacity(count);
                for c in raw.chunks_exact(4) {
                    out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                Ok(Self::ArrayU32(out))
            }
            TAG_ARRAY_F32 => {
                let cb = take(cursor, 4)?;
                let count = usize::try_from(u32::from_le_bytes([cb[0], cb[1], cb[2], cb[3]]))
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("kv array f32 count"))?;
                if count > MAX_KV_ARRAY_LEN {
                    return Err(GeruFormatError::DosLimitExceeded {
                        context: "kv ArrayF32 len",
                        value: count as u64,
                        limit: MAX_KV_ARRAY_LEN as u64,
                    });
                }
                let byte_len = count
                    .checked_mul(4)
                    .ok_or(GeruFormatError::ArithmeticOverflow("kv array f32 byte_len"))?;
                let raw = take(cursor, byte_len)?;
                let mut out = Vec::with_capacity(count);
                for c in raw.chunks_exact(4) {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    if !v.is_finite() {
                        return Err(GeruFormatError::InvalidKvStream(format!(
                            "non-finite F32 element in ArrayF32: {}",
                            v
                        )));
                    }
                    out.push(v);
                }
                Ok(Self::ArrayF32(out))
            }
            TAG_ARRAY_U64 => {
                let cb = take(cursor, 4)?;
                let count = usize::try_from(u32::from_le_bytes([cb[0], cb[1], cb[2], cb[3]]))
                    .map_err(|_| GeruFormatError::ArithmeticOverflow("kv array u64 count"))?;
                if count > MAX_KV_ARRAY_LEN {
                    return Err(GeruFormatError::DosLimitExceeded {
                        context: "kv ArrayU64 len",
                        value: count as u64,
                        limit: MAX_KV_ARRAY_LEN as u64,
                    });
                }
                let byte_len = count
                    .checked_mul(8)
                    .ok_or(GeruFormatError::ArithmeticOverflow("kv array u64 byte_len"))?;
                let raw = take(cursor, byte_len)?;
                let mut out = Vec::with_capacity(count);
                for c in raw.chunks_exact(8) {
                    out.push(u64::from_le_bytes(c.try_into().unwrap()));
                }
                Ok(Self::ArrayU64(out))
            }
            other => Err(GeruFormatError::InvalidKvStream(format!(
                "unknown KV type tag {}",
                other
            ))),
        }
    }
}

/// Serializes a deterministic sorted `BTreeMap<String, GeruKvValue>` into canonical KV wire bytes.
pub fn serialize_kv_table(map: &BTreeMap<String, GeruKvValue>) -> Result<Vec<u8>, GeruFormatError> {
    if map.len() > MAX_KV_COUNT {
        return Err(GeruFormatError::DosLimitExceeded {
            context: "kv_count",
            value: map.len() as u64,
            limit: MAX_KV_COUNT as u64,
        });
    }
    let mut out = Vec::with_capacity(map.len() * 32);
    for (k, v) in map {
        validate_identifier("kv_key", k, MAX_KV_KEY_LEN)?;
        validate_kv_string_allowlist(k, v)?;
        let klen = u16::try_from(k.len())
            .map_err(|_| GeruFormatError::ArithmeticOverflow("kv key u16"))?;
        out.extend_from_slice(&klen.to_le_bytes());
        out.extend_from_slice(k.as_bytes());
        v.write_into(&mut out)?;
        if (out.len() as u64) > MAX_KV_SECTION_BYTES {
            return Err(GeruFormatError::DosLimitExceeded {
                context: "kv_byte_len",
                value: out.len() as u64,
                limit: MAX_KV_SECTION_BYTES,
            });
        }
    }
    Ok(out)
}

/// Parses and validates a KV metadata slice with strict DoS caps and duplicate-key rejection.
pub fn parse_kv_table(
    kv_bytes: &[u8],
    kv_count: u32,
) -> Result<BTreeMap<String, GeruKvValue>, GeruFormatError> {
    if (kv_count as usize) > MAX_KV_COUNT {
        return Err(GeruFormatError::DosLimitExceeded {
            context: "kv_count",
            value: kv_count as u64,
            limit: MAX_KV_COUNT as u64,
        });
    }
    if (kv_bytes.len() as u64) > MAX_KV_SECTION_BYTES {
        return Err(GeruFormatError::DosLimitExceeded {
            context: "kv_byte_len",
            value: kv_bytes.len() as u64,
            limit: MAX_KV_SECTION_BYTES,
        });
    }
    let min_needed = (kv_count as u64)
        .checked_mul(MIN_KV_ENTRY_WIRE_BYTES)
        .ok_or(GeruFormatError::ArithmeticOverflow("kv_count * min_entry"))?;
    if min_needed > (kv_bytes.len() as u64) {
        return Err(GeruFormatError::DosLimitExceeded {
            context: "unfunded kv_count",
            value: min_needed,
            limit: kv_bytes.len() as u64,
        });
    }

    let mut cursor = 0usize;
    let mut map = BTreeMap::new();
    for _ in 0..kv_count {
        let key_end_hdr = cursor
            .checked_add(2)
            .ok_or(GeruFormatError::ArithmeticOverflow("kv key header"))?;
        if key_end_hdr > kv_bytes.len() {
            return Err(GeruFormatError::InvalidKvStream(
                "truncated KV key length".into(),
            ));
        }
        let klen = u16::from_le_bytes([kv_bytes[cursor], kv_bytes[cursor + 1]]) as usize;
        cursor = key_end_hdr;
        let key_end = cursor
            .checked_add(klen)
            .ok_or(GeruFormatError::ArithmeticOverflow("kv key slice"))?;
        if key_end > kv_bytes.len() {
            return Err(GeruFormatError::InvalidKvStream(
                "truncated KV key bytes".into(),
            ));
        }
        let key_str = std::str::from_utf8(&kv_bytes[cursor..key_end])
            .map_err(|e| GeruFormatError::InvalidKvStream(format!("non-UTF-8 KV key: {}", e)))?;
        validate_identifier("kv_key", key_str, MAX_KV_KEY_LEN)?;
        cursor = key_end;

        let val = GeruKvValue::read_from(kv_bytes, &mut cursor)?;
        validate_kv_string_allowlist(key_str, &val)?;
        if map.contains_key(key_str) {
            return Err(GeruFormatError::DuplicateKvKey(key_str.to_owned()));
        }
        map.insert(key_str.to_owned(), val);
    }

    if cursor != kv_bytes.len() {
        return Err(GeruFormatError::InvalidKvStream(format!(
            "trailing unparsed bytes in KV section: consumed {} of {} B",
            cursor,
            kv_bytes.len()
        )));
    }
    Ok(map)
}

// Typed Multimodal Metadata Specs (General, Text, Tokenizer, Vision, Audio)

fn validate_ascii_token(key: &str, val: &str, allow_spaces_punct: bool) -> Result<(), GeruFormatError> {
    if val.is_empty() || val.len() > MAX_KV_KEY_LEN {
        return Err(GeruFormatError::MetadataSchemaError(format!(
            "key '{}' string length {} outside 1..={}",
            key,
            val.len(),
            MAX_KV_KEY_LEN
        )));
    }
    let ok = val.bytes().all(|b| {
        if allow_spaces_punct {
            (0x20..=0x7E).contains(&b)
        } else {
            b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'+')
        }
    });
    if !ok {
        return Err(GeruFormatError::MetadataSchemaError(format!(
            "key '{}' contains disallowed non-ASCII or control characters",
            key
        )));
    }
    Ok(())
}

fn validate_display_name(key: &str, val: &str) -> Result<(), GeruFormatError> {
    if val.is_empty() || val.len() > MAX_KV_KEY_LEN {
        return Err(GeruFormatError::MetadataSchemaError(format!(
            "key '{}' string length {} outside 1..={}",
            key,
            val.len(),
            MAX_KV_KEY_LEN
        )));
    }
    let has_unsafe = val.chars().any(|c| {
        let code = c as u32;
        c.is_control()
            || matches!(
                code,
                0x202A..=0x202E | 0x2066..=0x2069 | 0x200E..=0x200F | 0x061C
            )
    });
    if has_unsafe {
        return Err(GeruFormatError::MetadataSchemaError(format!(
            "key '{}' contains disallowed control or BiDi override characters",
            key
        )));
    }
    Ok(())
}

fn validate_kv_string_allowlist(key: &str, val: &GeruKvValue) -> Result<(), GeruFormatError> {
    let s = match val {
        GeruKvValue::String(s) => s.as_str(),
        _ => return Ok(()),
    };
    match key {
        keys::GENERAL_NAME => validate_display_name(key, s),
        keys::GENERAL_ARCHITECTURE
        | keys::GENERAL_TASK
        | keys::GENERAL_SOURCE_FORMAT
        | keys::TEXT_POOLING_TYPE
        | keys::GERU_LAYOUT
        | keys::GPU_PANEL_ENCODING => validate_ascii_token(key, s, false),
        keys::GPU_GAMMA_FOLDED_ROLES
        | keys::GPU_HADAMARD_ROLES
        | keys::GPU_HADAMARD_2PASS_ROLES => {
            if s.len() > MAX_KV_KEY_LEN
                || !s
                    .bytes()
                    .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'_' | b','))
            {
                return Err(GeruFormatError::MetadataSchemaError(format!(
                    "key '{}' contains disallowed characters or exceeds length cap",
                    key
                )));
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn req_str<'a>(map: &'a BTreeMap<String, GeruKvValue>, key: &str) -> Result<&'a str, GeruFormatError> {
    map.get(key)
        .and_then(GeruKvValue::as_str)
        .ok_or_else(|| GeruFormatError::MetadataSchemaError(format!("missing/invalid String key '{}'", key)))
}

fn req_u32(map: &BTreeMap<String, GeruKvValue>, key: &str) -> Result<u32, GeruFormatError> {
    map.get(key)
        .and_then(GeruKvValue::as_u32)
        .ok_or_else(|| GeruFormatError::MetadataSchemaError(format!("missing/invalid U32 key '{}'", key)))
}

fn req_u64(map: &BTreeMap<String, GeruKvValue>, key: &str) -> Result<u64, GeruFormatError> {
    map.get(key)
        .and_then(GeruKvValue::as_u64)
        .ok_or_else(|| GeruFormatError::MetadataSchemaError(format!("missing/invalid U64 key '{}'", key)))
}

fn req_f32(map: &BTreeMap<String, GeruKvValue>, key: &str) -> Result<f32, GeruFormatError> {
    map.get(key)
        .and_then(GeruKvValue::as_f32)
        .ok_or_else(|| GeruFormatError::MetadataSchemaError(format!("missing/invalid F32 key '{}'", key)))
}

fn req_bool(map: &BTreeMap<String, GeruKvValue>, key: &str) -> Result<bool, GeruFormatError> {
    map.get(key)
        .and_then(GeruKvValue::as_bool)
        .ok_or_else(|| GeruFormatError::MetadataSchemaError(format!("missing/invalid Bool key '{}'", key)))
}

/// Top-level `general.*` model identity and task metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneralMetadataSpec {
    pub architecture: String,
    pub name: String,
    pub task: String,
    pub source_format: String,
}

impl GeneralMetadataSpec {
    pub fn to_kv_entries(&self) -> Vec<(String, GeruKvValue)> {
        vec![
            (keys::GENERAL_ARCHITECTURE.into(), GeruKvValue::String(self.architecture.clone())),
            (keys::GENERAL_NAME.into(), GeruKvValue::String(self.name.clone())),
            (keys::GENERAL_TASK.into(), GeruKvValue::String(self.task.clone())),
            (keys::GENERAL_SOURCE_FORMAT.into(), GeruKvValue::String(self.source_format.clone())),
        ]
    }

    pub fn from_kv_map(map: &BTreeMap<String, GeruKvValue>) -> Result<Self, GeruFormatError> {
        let architecture = req_str(map, keys::GENERAL_ARCHITECTURE)?;
        let name = req_str(map, keys::GENERAL_NAME)?;
        let task = req_str(map, keys::GENERAL_TASK)?;
        let source_format = req_str(map, keys::GENERAL_SOURCE_FORMAT)?;
        validate_ascii_token(keys::GENERAL_ARCHITECTURE, architecture, false)?;
        validate_display_name(keys::GENERAL_NAME, name)?;
        validate_ascii_token(keys::GENERAL_TASK, task, false)?;
        validate_ascii_token(keys::GENERAL_SOURCE_FORMAT, source_format, false)?;
        Ok(Self {
            architecture: architecture.to_owned(),
            name: name.to_owned(),
            task: task.to_owned(),
            source_format: source_format.to_owned(),
        })
    }
}

/// `text.*` transformer backbone hyperparameters and embedding pooling configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct TextModalitySpec {
    pub hidden_size: u32,
    pub layer_count: u32,
    pub head_count: u32,
    pub kv_head_count: u32,
    pub head_dim: u32,
    pub ffn_size: u32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub context_length: u32,
    pub pooling_type: String,
    pub mrl_dims: Vec<u32>,
    pub norm_plus_one: bool,
}

impl TextModalitySpec {
    pub fn to_kv_entries(&self) -> Vec<(String, GeruKvValue)> {
        vec![
            (keys::TEXT_HIDDEN_SIZE.into(), GeruKvValue::U32(self.hidden_size)),
            (keys::TEXT_LAYER_COUNT.into(), GeruKvValue::U32(self.layer_count)),
            (keys::TEXT_HEAD_COUNT.into(), GeruKvValue::U32(self.head_count)),
            (keys::TEXT_KV_HEAD_COUNT.into(), GeruKvValue::U32(self.kv_head_count)),
            (keys::TEXT_HEAD_DIM.into(), GeruKvValue::U32(self.head_dim)),
            (keys::TEXT_FFN_SIZE.into(), GeruKvValue::U32(self.ffn_size)),
            (keys::TEXT_RMS_NORM_EPS.into(), GeruKvValue::F32(self.rms_norm_eps)),
            (keys::TEXT_ROPE_THETA.into(), GeruKvValue::F32(self.rope_theta)),
            (keys::TEXT_CONTEXT_LENGTH.into(), GeruKvValue::U32(self.context_length)),
            (keys::TEXT_POOLING_TYPE.into(), GeruKvValue::String(self.pooling_type.clone())),
            (keys::TEXT_MRL_DIMS.into(), GeruKvValue::ArrayU32(self.mrl_dims.clone())),
            (keys::TEXT_NORM_PLUS_ONE.into(), GeruKvValue::Bool(self.norm_plus_one)),
        ]
    }

    pub fn from_kv_map(map: &BTreeMap<String, GeruKvValue>) -> Result<Self, GeruFormatError> {
        let rms_norm_eps = req_f32(map, keys::TEXT_RMS_NORM_EPS)?;
        if !rms_norm_eps.is_finite() || rms_norm_eps <= 0.0 {
            return Err(GeruFormatError::MetadataSchemaError(format!(
                "key '{}' must be finite and > 0.0 (got {})",
                keys::TEXT_RMS_NORM_EPS,
                rms_norm_eps
            )));
        }
        let rope_theta = req_f32(map, keys::TEXT_ROPE_THETA)?;
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(GeruFormatError::MetadataSchemaError(format!(
                "key '{}' must be finite and > 0.0 (got {})",
                keys::TEXT_ROPE_THETA,
                rope_theta
            )));
        }
        let pooling_type = req_str(map, keys::TEXT_POOLING_TYPE)?;
        validate_ascii_token(keys::TEXT_POOLING_TYPE, pooling_type, false)?;
        let mrl_dims = map
            .get(keys::TEXT_MRL_DIMS)
            .and_then(GeruKvValue::as_u32_slice)
            .map(|s| s.to_vec())
            .unwrap_or_default();
        if mrl_dims.len() > 64 {
            return Err(GeruFormatError::DosLimitExceeded {
                context: "text.mrl_dims len",
                value: mrl_dims.len() as u64,
                limit: 64,
            });
        }
        Ok(Self {
            hidden_size: req_u32(map, keys::TEXT_HIDDEN_SIZE)?,
            layer_count: req_u32(map, keys::TEXT_LAYER_COUNT)?,
            head_count: req_u32(map, keys::TEXT_HEAD_COUNT)?,
            kv_head_count: req_u32(map, keys::TEXT_KV_HEAD_COUNT)?,
            head_dim: req_u32(map, keys::TEXT_HEAD_DIM)?,
            ffn_size: req_u32(map, keys::TEXT_FFN_SIZE)?,
            rms_norm_eps,
            rope_theta,
            context_length: req_u32(map, keys::TEXT_CONTEXT_LENGTH)?,
            pooling_type: pooling_type.to_owned(),
            mrl_dims,
            norm_plus_one: req_bool(map, keys::TEXT_NORM_PLUS_ONE)?,
        })
    }
}

/// `tokenizer.*` embedded vocabulary, merges, scores, and special token rules.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenizerMetadataSpec {
    pub model: String,
    pub pre_tokenizer: String,
    pub tokens: Vec<String>,
    pub merges: Vec<String>,
    pub scores: Vec<f32>,
    pub token_types: Vec<i32>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub unk_token_id: Option<u32>,
    pub pad_token_id: Option<u32>,
    pub add_bos: bool,
    pub add_eos: bool,
}

impl TokenizerMetadataSpec {
    pub fn to_kv_entries(&self) -> Vec<(String, GeruKvValue)> {
        let mut out = vec![
            (keys::TOKENIZER_MODEL.into(), GeruKvValue::String(self.model.clone())),
            (keys::TOKENIZER_PRE_TOKENIZER.into(), GeruKvValue::String(self.pre_tokenizer.clone())),
            (keys::TOKENIZER_TOKENS.into(), GeruKvValue::ArrayString(self.tokens.clone())),
            (keys::TOKENIZER_MERGES.into(), GeruKvValue::ArrayString(self.merges.clone())),
            (keys::TOKENIZER_SCORES.into(), GeruKvValue::ArrayF32(self.scores.clone())),
            (keys::TOKENIZER_TOKEN_TYPES.into(), GeruKvValue::ArrayI32(self.token_types.clone())),
            (keys::TOKENIZER_ADD_BOS.into(), GeruKvValue::Bool(self.add_bos)),
            (keys::TOKENIZER_ADD_EOS.into(), GeruKvValue::Bool(self.add_eos)),
        ];
        if let Some(id) = self.bos_token_id {
            out.push((keys::TOKENIZER_BOS_TOKEN_ID.into(), GeruKvValue::U32(id)));
        }
        if let Some(id) = self.eos_token_id {
            out.push((keys::TOKENIZER_EOS_TOKEN_ID.into(), GeruKvValue::U32(id)));
        }
        if let Some(id) = self.unk_token_id {
            out.push((keys::TOKENIZER_UNK_TOKEN_ID.into(), GeruKvValue::U32(id)));
        }
        if let Some(id) = self.pad_token_id {
            out.push((keys::TOKENIZER_PAD_TOKEN_ID.into(), GeruKvValue::U32(id)));
        }
        out
    }

    pub fn from_kv_map(map: &BTreeMap<String, GeruKvValue>) -> Result<Self, GeruFormatError> {
        let tokens = map
            .get(keys::TOKENIZER_TOKENS)
            .and_then(GeruKvValue::as_str_slice)
            .ok_or_else(|| {
                GeruFormatError::MetadataSchemaError(format!(
                    "missing/invalid ArrayString key '{}'",
                    keys::TOKENIZER_TOKENS
                ))
            })?
            .to_vec();
        let merges = map
            .get(keys::TOKENIZER_MERGES)
            .and_then(GeruKvValue::as_str_slice)
            .map(|s| s.to_vec())
            .unwrap_or_default();
        let scores = map
            .get(keys::TOKENIZER_SCORES)
            .and_then(GeruKvValue::as_f32_slice)
            .map(|s| s.to_vec())
            .unwrap_or_default();
        let token_types = map
            .get(keys::TOKENIZER_TOKEN_TYPES)
            .and_then(GeruKvValue::as_i32_slice)
            .map(|s| s.to_vec())
            .unwrap_or_default();
        Ok(Self {
            model: req_str(map, keys::TOKENIZER_MODEL)?.to_owned(),
            pre_tokenizer: req_str(map, keys::TOKENIZER_PRE_TOKENIZER)?.to_owned(),
            tokens,
            merges,
            scores,
            token_types,
            bos_token_id: map.get(keys::TOKENIZER_BOS_TOKEN_ID).and_then(GeruKvValue::as_u32),
            eos_token_id: map.get(keys::TOKENIZER_EOS_TOKEN_ID).and_then(GeruKvValue::as_u32),
            unk_token_id: map.get(keys::TOKENIZER_UNK_TOKEN_ID).and_then(GeruKvValue::as_u32),
            pad_token_id: map.get(keys::TOKENIZER_PAD_TOKEN_ID).and_then(GeruKvValue::as_u32),
            add_bos: req_bool(map, keys::TOKENIZER_ADD_BOS)?,
            add_eos: req_bool(map, keys::TOKENIZER_ADD_EOS)?,
        })
    }
}

/// `vision.*` multimodal image/video encoder (`vit` / `siglip` / `qwen2_vl`) specification.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionModalitySpec {
    pub encoder_type: String,
    pub image_size: [u32; 2],
    pub patch_size: [u32; 2],
    pub temporal_patch_size: u32,
    pub in_channels: u32,
    pub hidden_size: u32,
    pub layer_count: u32,
    pub head_count: u32,
    pub spatial_merge_size: u32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub projector_type: String,
    pub image_token_id: u32,
}

impl VisionModalitySpec {
    pub fn to_kv_entries(&self) -> Vec<(String, GeruKvValue)> {
        vec![
            (keys::VISION_ENCODER_TYPE.into(), GeruKvValue::String(self.encoder_type.clone())),
            (keys::VISION_IMAGE_SIZE.into(), GeruKvValue::ArrayU32(self.image_size.to_vec())),
            (keys::VISION_PATCH_SIZE.into(), GeruKvValue::ArrayU32(self.patch_size.to_vec())),
            (keys::VISION_TEMPORAL_PATCH_SIZE.into(), GeruKvValue::U32(self.temporal_patch_size)),
            (keys::VISION_IN_CHANNELS.into(), GeruKvValue::U32(self.in_channels)),
            (keys::VISION_HIDDEN_SIZE.into(), GeruKvValue::U32(self.hidden_size)),
            (keys::VISION_LAYER_COUNT.into(), GeruKvValue::U32(self.layer_count)),
            (keys::VISION_HEAD_COUNT.into(), GeruKvValue::U32(self.head_count)),
            (keys::VISION_SPATIAL_MERGE_SIZE.into(), GeruKvValue::U32(self.spatial_merge_size)),
            (keys::VISION_IMAGE_MEAN.into(), GeruKvValue::ArrayF32(self.image_mean.to_vec())),
            (keys::VISION_IMAGE_STD.into(), GeruKvValue::ArrayF32(self.image_std.to_vec())),
            (keys::VISION_PROJECTOR_TYPE.into(), GeruKvValue::String(self.projector_type.clone())),
            (keys::VISION_IMAGE_TOKEN_ID.into(), GeruKvValue::U32(self.image_token_id)),
        ]
    }

    pub fn from_kv_map(map: &BTreeMap<String, GeruKvValue>) -> Result<Self, GeruFormatError> {
        let img_sz = map
            .get(keys::VISION_IMAGE_SIZE)
            .and_then(GeruKvValue::as_u32_slice)
            .filter(|s| s.len() == 2)
            .ok_or_else(|| {
                GeruFormatError::MetadataSchemaError(format!(
                    "key '{}' must be ArrayU32 of len 2",
                    keys::VISION_IMAGE_SIZE
                ))
            })?;
        let patch_sz = map
            .get(keys::VISION_PATCH_SIZE)
            .and_then(GeruKvValue::as_u32_slice)
            .filter(|s| s.len() == 2)
            .ok_or_else(|| {
                GeruFormatError::MetadataSchemaError(format!(
                    "key '{}' must be ArrayU32 of len 2",
                    keys::VISION_PATCH_SIZE
                ))
            })?;
        let mean = map
            .get(keys::VISION_IMAGE_MEAN)
            .and_then(GeruKvValue::as_f32_slice)
            .filter(|s| s.len() == 3)
            .ok_or_else(|| {
                GeruFormatError::MetadataSchemaError(format!(
                    "key '{}' must be ArrayF32 of len 3",
                    keys::VISION_IMAGE_MEAN
                ))
            })?;
        let std_dev = map
            .get(keys::VISION_IMAGE_STD)
            .and_then(GeruKvValue::as_f32_slice)
            .filter(|s| s.len() == 3)
            .ok_or_else(|| {
                GeruFormatError::MetadataSchemaError(format!(
                    "key '{}' must be ArrayF32 of len 3",
                    keys::VISION_IMAGE_STD
                ))
            })?;
        if mean.iter().any(|v| !v.is_finite()) {
            return Err(GeruFormatError::MetadataSchemaError(format!(
                "key '{}' contains non-finite float",
                keys::VISION_IMAGE_MEAN
            )));
        }
        if std_dev.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(GeruFormatError::MetadataSchemaError(format!(
                "key '{}' must contain finite floats > 0.0",
                keys::VISION_IMAGE_STD
            )));
        }
        Ok(Self {
            encoder_type: req_str(map, keys::VISION_ENCODER_TYPE)?.to_owned(),
            image_size: [img_sz[0], img_sz[1]],
            patch_size: [patch_sz[0], patch_sz[1]],
            temporal_patch_size: req_u32(map, keys::VISION_TEMPORAL_PATCH_SIZE)?,
            in_channels: req_u32(map, keys::VISION_IN_CHANNELS)?,
            hidden_size: req_u32(map, keys::VISION_HIDDEN_SIZE)?,
            layer_count: req_u32(map, keys::VISION_LAYER_COUNT)?,
            head_count: req_u32(map, keys::VISION_HEAD_COUNT)?,
            spatial_merge_size: req_u32(map, keys::VISION_SPATIAL_MERGE_SIZE)?,
            image_mean: [mean[0], mean[1], mean[2]],
            image_std: [std_dev[0], std_dev[1], std_dev[2]],
            projector_type: req_str(map, keys::VISION_PROJECTOR_TYPE)?.to_owned(),
            image_token_id: req_u32(map, keys::VISION_IMAGE_TOKEN_ID)?,
        })
    }
}

/// `audio.*` multimodal audio encoder (`whisper` / `conformer` / `clap`) specification.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioModalitySpec {
    pub encoder_type: String,
    pub sample_rate: u32,
    pub n_mels: u32,
    pub n_fft: u32,
    pub hop_length: u32,
    pub chunk_seconds: f32,
    pub conv_strides: Vec<u32>,
    pub hidden_size: u32,
    pub layer_count: u32,
    pub head_count: u32,
    pub projector_type: String,
    pub audio_token_id: u32,
}

impl AudioModalitySpec {
    pub fn to_kv_entries(&self) -> Vec<(String, GeruKvValue)> {
        vec![
            (keys::AUDIO_ENCODER_TYPE.into(), GeruKvValue::String(self.encoder_type.clone())),
            (keys::AUDIO_SAMPLE_RATE.into(), GeruKvValue::U32(self.sample_rate)),
            (keys::AUDIO_N_MELS.into(), GeruKvValue::U32(self.n_mels)),
            (keys::AUDIO_N_FFT.into(), GeruKvValue::U32(self.n_fft)),
            (keys::AUDIO_HOP_LENGTH.into(), GeruKvValue::U32(self.hop_length)),
            (keys::AUDIO_CHUNK_SECONDS.into(), GeruKvValue::F32(self.chunk_seconds)),
            (keys::AUDIO_CONV_STRIDES.into(), GeruKvValue::ArrayU32(self.conv_strides.clone())),
            (keys::AUDIO_HIDDEN_SIZE.into(), GeruKvValue::U32(self.hidden_size)),
            (keys::AUDIO_LAYER_COUNT.into(), GeruKvValue::U32(self.layer_count)),
            (keys::AUDIO_HEAD_COUNT.into(), GeruKvValue::U32(self.head_count)),
            (keys::AUDIO_PROJECTOR_TYPE.into(), GeruKvValue::String(self.projector_type.clone())),
            (keys::AUDIO_AUDIO_TOKEN_ID.into(), GeruKvValue::U32(self.audio_token_id)),
        ]
    }

    pub fn from_kv_map(map: &BTreeMap<String, GeruKvValue>) -> Result<Self, GeruFormatError> {
        let conv_strides = map
            .get(keys::AUDIO_CONV_STRIDES)
            .and_then(GeruKvValue::as_u32_slice)
            .ok_or_else(|| {
                GeruFormatError::MetadataSchemaError(format!(
                    "missing/invalid ArrayU32 key '{}'",
                    keys::AUDIO_CONV_STRIDES
                ))
            })?
            .to_vec();
        let chunk_seconds = req_f32(map, keys::AUDIO_CHUNK_SECONDS)?;
        if !chunk_seconds.is_finite() || chunk_seconds <= 0.0 {
            return Err(GeruFormatError::MetadataSchemaError(format!(
                "key '{}' must be finite and > 0.0 (got {})",
                keys::AUDIO_CHUNK_SECONDS,
                chunk_seconds
            )));
        }
        Ok(Self {
            encoder_type: req_str(map, keys::AUDIO_ENCODER_TYPE)?.to_owned(),
            sample_rate: req_u32(map, keys::AUDIO_SAMPLE_RATE)?,
            n_mels: req_u32(map, keys::AUDIO_N_MELS)?,
            n_fft: req_u32(map, keys::AUDIO_N_FFT)?,
            hop_length: req_u32(map, keys::AUDIO_HOP_LENGTH)?,
            chunk_seconds,
            conv_strides,
            hidden_size: req_u32(map, keys::AUDIO_HIDDEN_SIZE)?,
            layer_count: req_u32(map, keys::AUDIO_LAYER_COUNT)?,
            head_count: req_u32(map, keys::AUDIO_HEAD_COUNT)?,
            projector_type: req_str(map, keys::AUDIO_PROJECTOR_TYPE)?.to_owned(),
            audio_token_id: req_u32(map, keys::AUDIO_AUDIO_TOKEN_ID)?,
        })
    }
}

/// Optional GPU DMA readiness and VRAM sizing metadata (`gpu.*`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuModalitySpec {
    pub min_payload_align: u32,
    pub min_scale_align: u32,
    pub layers_vram_bytes: u64,
    pub max_layer_vram_bytes: u64,
    pub panel_encoding: String,
}

impl GpuModalitySpec {
    /// Emits `gpu.*` key-value entries for `.geru` container headers.
    pub fn to_kv_entries(&self) -> Vec<(String, GeruKvValue)> {
        vec![
            (
                keys::GPU_MIN_PAYLOAD_ALIGN.into(),
                GeruKvValue::U32(self.min_payload_align),
            ),
            (
                keys::GPU_MIN_SCALE_ALIGN.into(),
                GeruKvValue::U32(self.min_scale_align),
            ),
            (
                keys::GPU_LAYERS_VRAM_BYTES.into(),
                GeruKvValue::U64(self.layers_vram_bytes),
            ),
            (
                keys::GPU_MAX_LAYER_VRAM_BYTES.into(),
                GeruKvValue::U64(self.max_layer_vram_bytes),
            ),
            (
                keys::GPU_PANEL_ENCODING.into(),
                GeruKvValue::String(self.panel_encoding.clone()),
            ),
        ]
    }

    /// Parses optional `gpu.*` metadata; returns `Ok(None)` gracefully for older `.geru` v0.1 files.
    pub fn from_kv_map(
        map: &BTreeMap<String, GeruKvValue>,
    ) -> Result<Option<Self>, GeruFormatError> {
        let has_any = [
            keys::GPU_MIN_PAYLOAD_ALIGN,
            keys::GPU_MIN_SCALE_ALIGN,
            keys::GPU_LAYERS_VRAM_BYTES,
            keys::GPU_MAX_LAYER_VRAM_BYTES,
            keys::GPU_PANEL_ENCODING,
        ]
        .iter()
        .any(|k| map.contains_key(*k));
        if !has_any {
            return Ok(None);
        }
        let panel_encoding = req_str(map, keys::GPU_PANEL_ENCODING)?;
        validate_ascii_token(keys::GPU_PANEL_ENCODING, panel_encoding, false)?;
        Ok(Some(Self {
            min_payload_align: req_u32(map, keys::GPU_MIN_PAYLOAD_ALIGN)?,
            min_scale_align: req_u32(map, keys::GPU_MIN_SCALE_ALIGN)?,
            layers_vram_bytes: req_u64(map, keys::GPU_LAYERS_VRAM_BYTES)?,
            max_layer_vram_bytes: req_u64(map, keys::GPU_MAX_LAYER_VRAM_BYTES)?,
            panel_encoding: panel_encoding.to_owned(),
        }))
    }
}

/// Optional offline GPU equivalence transform metadata (`gpu.gamma_folded`,
/// `gpu.hadamard_block`, `gpu.hadamard_roles`, `gpu.hadamard_2pass_roles`)
/// describing pre-folded RMSNorm gammas and orthogonal Sylvester Hadamard
/// block rotations on projection inputs.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GpuTransformSpec {
    pub gamma_folded: bool,
    pub gamma_folded_roles: String,
    pub hadamard_block: u32,
    pub hadamard_roles: String,
    pub hadamard_2pass_roles: String,
}

impl GpuTransformSpec {
    /// Emits non-default GPU Hadamard/gamma-fold transform KV entries for `.geru` headers.
    pub fn write_kv_map(&self, map: &mut BTreeMap<String, GeruKvValue>) {
        if self.gamma_folded
            || !self.gamma_folded_roles.is_empty()
            || self.hadamard_block > 0
            || !self.hadamard_roles.is_empty()
            || !self.hadamard_2pass_roles.is_empty()
        {
            map.insert(
                keys::GPU_GAMMA_FOLDED.into(),
                GeruKvValue::Bool(self.gamma_folded),
            );
            if !self.gamma_folded_roles.is_empty() {
                map.insert(
                    keys::GPU_GAMMA_FOLDED_ROLES.into(),
                    GeruKvValue::String(self.gamma_folded_roles.clone()),
                );
            }
            map.insert(
                keys::GPU_HADAMARD_BLOCK.into(),
                GeruKvValue::U32(self.hadamard_block),
            );
            map.insert(
                keys::GPU_HADAMARD_ROLES.into(),
                GeruKvValue::String(self.hadamard_roles.clone()),
            );
            if !self.hadamard_2pass_roles.is_empty() {
                map.insert(
                    keys::GPU_HADAMARD_2PASS_ROLES.into(),
                    GeruKvValue::String(self.hadamard_2pass_roles.clone()),
                );
            }
        }
    }

    /// Parses optional GPU Hadamard/gamma-fold transform metadata; returns `Default` (`false / "" / 0 / ""`)
    /// gracefully for older `.geru` containers without transform metadata.
    pub fn from_kv_map(map: &BTreeMap<String, GeruKvValue>) -> Result<Self, GeruFormatError> {
        let gamma_folded = match map.get(keys::GPU_GAMMA_FOLDED) {
            Some(GeruKvValue::Bool(b)) => *b,
            Some(_) => {
                return Err(GeruFormatError::MetadataSchemaError(format!(
                    "expected Bool for '{}'",
                    keys::GPU_GAMMA_FOLDED
                )));
            }
            None => false,
        };
        let gamma_folded_roles = match map.get(keys::GPU_GAMMA_FOLDED_ROLES) {
            Some(GeruKvValue::String(s)) => s.clone(),
            Some(_) => {
                return Err(GeruFormatError::MetadataSchemaError(format!(
                    "expected String for '{}'",
                    keys::GPU_GAMMA_FOLDED_ROLES
                )));
            }
            None => String::new(),
        };
        if !gamma_folded_roles.is_empty() && !gamma_folded {
            return Err(GeruFormatError::MetadataSchemaError(format!(
                "'{}' set while '{}' is false",
                keys::GPU_GAMMA_FOLDED_ROLES,
                keys::GPU_GAMMA_FOLDED
            )));
        }
        fn validate_unique_role_list<const N: usize>(
            key: &str,
            raw: &str,
            allowed: &[&str],
        ) -> Result<(), GeruFormatError> {
            debug_assert!(allowed.len() <= N);
            if raw.is_empty() {
                return Ok(());
            }
            let mut seen: [&str; N] = [""; N];
            for (seen_len, role) in raw.split(',').enumerate() {
                if !allowed.contains(&role) {
                    return Err(GeruFormatError::MetadataSchemaError(format!(
                        "unsupported {} entry '{}'",
                        key,
                        crate::sanitize_for_terminal(role)
                    )));
                }
                if seen[..seen_len].contains(&role) {
                    return Err(GeruFormatError::MetadataSchemaError(format!(
                        "duplicate {} entry '{}'",
                        key, role
                    )));
                }
                if seen_len >= N {
                    return Err(GeruFormatError::MetadataSchemaError(format!(
                        "too many {} entries",
                        key
                    )));
                }
                seen[seen_len] = role;
            }
            Ok(())
        }

        validate_unique_role_list::<2>(
            keys::GPU_GAMMA_FOLDED_ROLES,
            &gamma_folded_roles,
            &["attn", "ffn"],
        )?;
        let hadamard_block = match map.get(keys::GPU_HADAMARD_BLOCK) {
            Some(GeruKvValue::U32(n)) => *n,
            Some(_) => {
                return Err(GeruFormatError::MetadataSchemaError(format!(
                    "expected U32 for '{}'",
                    keys::GPU_HADAMARD_BLOCK
                )));
            }
            None => 0,
        };
        if hadamard_block != 0 && hadamard_block != 128 {
            return Err(GeruFormatError::MetadataSchemaError(format!(
                "unsupported {}={} (expected 0 or 128)",
                keys::GPU_HADAMARD_BLOCK, hadamard_block
            )));
        }
        let hadamard_roles = match map.get(keys::GPU_HADAMARD_ROLES) {
            Some(GeruKvValue::String(s)) => s.clone(),
            Some(_) => {
                return Err(GeruFormatError::MetadataSchemaError(format!(
                    "expected String for '{}'",
                    keys::GPU_HADAMARD_ROLES
                )));
            }
            None => String::new(),
        };
        if !hadamard_roles.is_empty() && hadamard_block == 0 {
            return Err(GeruFormatError::MetadataSchemaError(format!(
                "'{}' set without nonzero '{}'",
                keys::GPU_HADAMARD_ROLES,
                keys::GPU_HADAMARD_BLOCK
            )));
        }
        validate_unique_role_list::<4>(
            keys::GPU_HADAMARD_ROLES,
            &hadamard_roles,
            &["qkv", "wo", "gate_up", "wdown"],
        )?;
        let hadamard_2pass_roles = match map.get(keys::GPU_HADAMARD_2PASS_ROLES) {
            Some(GeruKvValue::String(s)) => s.clone(),
            Some(_) => {
                return Err(GeruFormatError::MetadataSchemaError(format!(
                    "expected String for '{}'",
                    keys::GPU_HADAMARD_2PASS_ROLES
                )));
            }
            None => String::new(),
        };
        if !hadamard_2pass_roles.is_empty() && hadamard_block != 128 {
            return Err(GeruFormatError::MetadataSchemaError(format!(
                "'{}' set without {} == 128",
                keys::GPU_HADAMARD_2PASS_ROLES,
                keys::GPU_HADAMARD_BLOCK
            )));
        }
        validate_unique_role_list::<4>(
            keys::GPU_HADAMARD_2PASS_ROLES,
            &hadamard_2pass_roles,
            &["qkv", "wo", "gate_up", "wdown"],
        )?;
        if !hadamard_2pass_roles.is_empty() {
            for role in hadamard_2pass_roles.split(',') {
                if !hadamard_roles.split(',').any(|r| r == role) {
                    return Err(GeruFormatError::MetadataSchemaError(format!(
                        "{} entry '{}' missing from {}",
                        keys::GPU_HADAMARD_2PASS_ROLES,
                        role,
                        keys::GPU_HADAMARD_ROLES
                    )));
                }
            }
        }
        Ok(Self {
            gamma_folded,
            gamma_folded_roles,
            hadamard_block,
            hadamard_roles,
            hadamard_2pass_roles,
        })
    }

    /// Returns true if `norm_role` (`"attn"` or `"ffn"`) had its pre-projection gamma folded offline.
    /// When `gamma_folded` is `true` and `gamma_folded_roles` is empty, both `"attn"` and `"ffn"`
    /// are treated as folded for backward compatibility.
    #[inline]
    pub fn has_gamma_folded_role(&self, norm_role: &str) -> bool {
        if !self.gamma_folded {
            return false;
        }
        if self.gamma_folded_roles.is_empty() {
            return matches!(norm_role, "attn" | "ffn");
        }
        self.gamma_folded_roles.split(',').any(|r| r == norm_role)
    }

    /// Returns true if `role` (`"qkv"`, `"wo"`, `"gate_up"`, `"wdown"`) is rotated with H_128.
    #[inline]
    pub fn has_hadamard_role(&self, role: &str) -> bool {
        self.hadamard_block == 128 && self.hadamard_roles.split(',').any(|r| r == role)
    }

    /// Returns true if `role` (`"qkv"`, `"wo"`, `"gate_up"`, `"wdown"`) uses 2-pass transposed `H_128` (`H P H`).
    #[inline]
    pub fn has_hadamard_2pass_role(&self, role: &str) -> bool {
        self.has_hadamard_role(role)
            && self.hadamard_2pass_roles.split(',').any(|r| r == role)
    }

    /// Returns true when the given `TensorRole` was packed with 2-pass transposed `H_128` (`H P H`).
    #[inline]
    pub fn tensor_has_hadamard_2pass(&self, role: crate::container::TensorRole) -> bool {
        use crate::container::TensorRole;
        match role {
            TensorRole::AttnQ | TensorRole::AttnK | TensorRole::AttnV => {
                self.has_hadamard_2pass_role("qkv")
            }
            TensorRole::AttnOut => self.has_hadamard_2pass_role("wo"),
            TensorRole::FfnGate | TensorRole::FfnUp | TensorRole::FfnGateUpTwin => {
                self.has_hadamard_2pass_role("gate_up")
            }
            TensorRole::FfnDown => self.has_hadamard_2pass_role("wdown"),
            _ => false,
        }
    }

    /// Returns true when the given `TensorRole` was packed with orthogonal H_128 rotation.
    #[inline]
    pub fn tensor_has_hadamard(&self, role: crate::container::TensorRole) -> bool {
        use crate::container::TensorRole;
        match role {
            TensorRole::AttnQ | TensorRole::AttnK | TensorRole::AttnV => {
                self.has_hadamard_role("qkv")
            }
            TensorRole::AttnOut => self.has_hadamard_role("wo"),
            TensorRole::FfnGate | TensorRole::FfnUp | TensorRole::FfnGateUpTwin => {
                self.has_hadamard_role("gate_up")
            }
            TensorRole::FfnDown => self.has_hadamard_role("wdown"),
            _ => false,
        }
    }

    /// Returns true when the given `TensorRole` absorbed its pre-norm `gamma` vector.
    #[inline]
    pub fn tensor_has_gamma_folded(&self, role: crate::container::TensorRole) -> bool {
        use crate::container::TensorRole;
        match role {
            TensorRole::AttnQ | TensorRole::AttnK | TensorRole::AttnV => {
                self.has_gamma_folded_role("attn")
            }
            TensorRole::FfnGate | TensorRole::FfnUp | TensorRole::FfnGateUpTwin => {
                self.has_gamma_folded_role("ffn")
            }
            _ => false,
        }
    }
}
