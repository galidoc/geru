//! # Multi-Precision Quantization Formats & Block Dequantizers
//!
//! Provides IEEE-754 half-precision float conversions and exact GGML block-level dequantizers
//! for standard GGUF weight formats: `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q4_K`, and `Q6_K`.

#![forbid(unsafe_code)]

use crate::error::GeruError;
use crate::types::GgmlType;

/// Converts a 16-bit IEEE-754 half-precision float (`f16`) to 32-bit single-precision float (`f32`).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;

    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign << 31)
        } else {
            // Subnormal number: re-normalize
            let mut m = mant;
            let mut shift = 0;
            while (m & 0x400) == 0 {
                m <<= 1;
                shift += 1;
            }
            m &= 0x3ff;
            let exp_f = (127 - 15 - shift + 1) << 23;
            let mant_f = m << 13;
            f32::from_bits((sign << 31) | exp_f | mant_f)
        }
    } else if exp == 31 {
        // Infinity or NaN
        if mant == 0 {
            f32::from_bits((sign << 31) | (0xff << 23))
        } else {
            f32::from_bits((sign << 31) | (0xff << 23) | (mant << 13))
        }
    } else {
        // Normalized number
        let exp_f = (exp + (127 - 15)) << 23;
        let mant_f = mant << 13;
        f32::from_bits((sign << 31) | exp_f | mant_f)
    }
}

/// Converts a 32-bit float (`f32`) to a 16-bit IEEE-754 half-precision float (`f16`).
///
/// Implements round-to-nearest-even (RTNE) instead of raw truncation.
#[inline]
pub fn f32_to_f16(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 31) & 1) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7fffff;

    if exp == 255 {
        // NaN or Inf
        let mant_16 = (mant >> 13) as u16;
        (sign << 15) | 0x7c00 | if mant != 0 && mant_16 == 0 { 1 } else { mant_16 }
    } else {
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            // Overflow to Inf
            (sign << 15) | 0x7c00
        } else if new_exp <= 0 {
            // Subnormal or Zero
            let m = mant | 0x800000;
            let shift = 14 - new_exp;
            if shift > 25 {
                sign << 15
            } else {
                let half = 1 << (shift - 1);
                let round_bit = m & half;
                let sticky_bits = m & (half - 1);
                let mut unrounded = m >> shift;
                if round_bit != 0 && (sticky_bits != 0 || (unrounded & 1) != 0) {
                    unrounded += 1;
                }
                (sign << 15) | (unrounded as u16)
            }
        } else {
            // Normalized: round-to-nearest-even on the 13 discarded bits
            let round_bit = mant & (1 << 12);
            let sticky_bits = mant & ((1 << 12) - 1);
            let mut m = (mant >> 13) as u16;
            let mut final_exp = new_exp as u16;
            if round_bit != 0 && (sticky_bits != 0 || (m & 1) != 0) {
                m += 1;
                if m >= 0x400 {
                    m = 0;
                    final_exp += 1;
                    if final_exp >= 31 {
                        return (sign << 15) | 0x7c00;
                    }
                }
            }
            (sign << 15) | (final_exp << 10) | m
        }
    }
}

/// Converts a 16-bit Brain Floating Point (`bfloat16`) to 32-bit float (`f32`).
#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Converts a 32-bit float (`f32`) to 16-bit Brain Floating Point (`bfloat16`).
#[inline]
pub fn f32_to_bf16(f: f32) -> u16 {
    if f.is_nan() {
        return 0x7fc0;
    }
    let bits = f.to_bits();
    // Round to nearest even
    let lsb = (bits >> 16) & 1;
    let rounding = 0x7fff + lsb;
    ((bits.wrapping_add(rounding)) >> 16) as u16
}

// GGML Block-Level Quantization Memory Layouts (#[repr(C, packed)])

/// GGML Q8_0 Quantization Block: 32 elements per 34 bytes (2-byte f16 scale + 32 i8 values).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockQ8_0 {
    /// Delta scaling factor stored in IEEE-754 half-precision float (f16).
    pub d: u16,
    /// 32 quantized 8-bit signed integer values.
    pub qs: [i8; 32],
}

impl BlockQ8_0 {
    /// Safely parses a `BlockQ8_0` from a 34-byte slice without unsafe pointer casting.
    #[inline]
    pub fn from_slice(bytes: &[u8]) -> Self {
        assert!(bytes.len() >= 34, "BlockQ8_0 requires at least 34 bytes");
        let d = u16::from_le_bytes([bytes[0], bytes[1]]);
        let mut qs = [0i8; 32];
        for (dst, &src) in qs.iter_mut().zip(&bytes[2..34]) {
            *dst = src as i8;
        }
        Self { d, qs }
    }
}

/// GGML Q4_0 Quantization Block: 32 elements per 18 bytes (2-byte f16 scale + 16 bytes packed nibbles).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockQ4_0 {
    /// Delta scaling factor stored in IEEE-754 half-precision float (f16).
    pub d: u16,
    /// 32 4-bit nibbles packed into 16 bytes: low nibble = index i, high nibble = index i + 16.
    pub qs: [u8; 16],
}

impl BlockQ4_0 {
    /// Safely parses a `BlockQ4_0` from an 18-byte slice without unsafe pointer casting.
    #[inline]
    pub fn from_slice(bytes: &[u8]) -> Self {
        assert!(bytes.len() >= 18, "BlockQ4_0 requires at least 18 bytes");
        let d = u16::from_le_bytes([bytes[0], bytes[1]]);
        let mut qs = [0u8; 16];
        qs.copy_from_slice(&bytes[2..18]);
        Self { d, qs }
    }
}

/// GGML Q4_1 Quantization Block: 32 elements per 20 bytes (2-byte f16 delta + 2-byte f16 min + 16 bytes nibbles).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockQ4_1 {
    /// Delta scaling factor stored in IEEE-754 half-precision float (f16).
    pub d: u16,
    /// Minimum value offset stored in IEEE-754 half-precision float (f16).
    pub m: u16,
    /// 32 4-bit unsigned nibbles packed into 16 bytes.
    pub qs: [u8; 16],
}

impl BlockQ4_1 {
    /// Safely parses a `BlockQ4_1` from a 20-byte slice without unsafe pointer casting.
    #[inline]
    pub fn from_slice(bytes: &[u8]) -> Self {
        assert!(bytes.len() >= 20, "BlockQ4_1 requires at least 20 bytes");
        let d = u16::from_le_bytes([bytes[0], bytes[1]]);
        let m = u16::from_le_bytes([bytes[2], bytes[3]]);
        let mut qs = [0u8; 16];
        qs.copy_from_slice(&bytes[4..20]);
        Self { d, m, qs }
    }
}

/// GGML Q4_K k-quant Block: 256 elements per 144 bytes (scales, mins, and 4-bit quantized values).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockQ4K {
    /// Super-block scale for quantized scales (f16).
    pub d: u16,
    /// Super-block scale for quantized mins (f16).
    pub dmin: u16,
    /// 12 bytes packing 8 6-bit scales and 8 6-bit minimums.
    pub scales: [u8; 12],
    /// 256 4-bit quantized values packed into 128 bytes.
    pub qs: [u8; 128],
}

impl BlockQ4K {
    /// Safely parses a `BlockQ4K` from a 144-byte slice without unsafe pointer casting.
    #[inline]
    pub fn from_slice(bytes: &[u8]) -> Self {
        assert!(bytes.len() >= 144, "BlockQ4K requires at least 144 bytes");
        let d = u16::from_le_bytes([bytes[0], bytes[1]]);
        let dmin = u16::from_le_bytes([bytes[2], bytes[3]]);
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&bytes[4..16]);
        let mut qs = [0u8; 128];
        qs.copy_from_slice(&bytes[16..144]);
        Self { d, dmin, scales, qs }
    }
}

/// GGML Q6_K k-quant Block: 256 elements per 210 bytes (128 bytes ql + 64 bytes qh + 16 bytes scales + 2 bytes d).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockQ6K {
    /// Lower 4 bits of quantized values (128 bytes for 256 elements).
    pub ql: [u8; 128],
    /// Upper 2 bits of quantized values (64 bytes for 256 elements).
    pub qh: [u8; 64],
    /// 16 8-bit signed sub-block scales.
    pub scales: [i8; 16],
    /// Super-block scale factor (f16).
    pub d: u16,
}

impl BlockQ6K {
    /// Safely parses a `BlockQ6K` from a 210-byte slice without unsafe pointer casting.
    #[inline]
    pub fn from_slice(bytes: &[u8]) -> Self {
        assert!(bytes.len() >= 210, "BlockQ6K requires at least 210 bytes");
        let mut ql = [0u8; 128];
        ql.copy_from_slice(&bytes[0..128]);
        let mut qh = [0u8; 64];
        qh.copy_from_slice(&bytes[128..192]);
        let mut scales = [0i8; 16];
        for (dst, &src) in scales.iter_mut().zip(&bytes[192..208]) {
            *dst = src as i8;
        }
        let d = u16::from_le_bytes([bytes[208], bytes[209]]);
        Self { ql, qh, scales, d }
    }
}

// Block Dequantization Helpers

#[inline]
pub(crate) fn get_scale_min_k4(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        let d = q[j] & 63;
        let m = q[j + 4] & 63;
        (d, m)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

/// Dequantizes a single 256-element Q4_K block into `out[0..256]`.
pub fn dequantize_block_q4_k(block: &BlockQ4K, out: &mut [f32]) {
    crate::kernels::dequantize_q4_k_fields(
        block.d,
        block.dmin,
        &block.scales,
        &block.qs,
        out,
    );
}

/// Dequantizes a single 256-element Q6_K block into `out[0..256]`.
pub fn dequantize_block_q6_k(block: &BlockQ6K, out: &mut [f32]) {
    crate::kernels::dequantize_q6_k_fields(
        block.d,
        &block.ql,
        &block.qh,
        &block.scales,
        out,
    );
}

// High-Level Row Dequantization & Vector Dot Products

/// Dequantizes an arbitrary weight row into destination buffer `out` as `f32`.
///
/// Supports `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q4_K`, `Q6_K`, `I8`, `I16`, `I32`.
pub fn dequantize_row_to_f32(
    bytes: &[u8],
    ggml_type: GgmlType,
    row_idx: usize,
    cols: usize,
    out: &mut [f32],
) -> Result<(), GeruError> {
    if out.len() < cols {
        return Err(GeruError::DimensionMismatch {
            expected: vec![cols as u64],
            actual: vec![out.len() as u64],
            context: "dequantize_row_to_f32 destination buffer too small".to_string(),
        });
    }

    let row_byte_len = ggml_type
        .checked_byte_size_for_elements(cols)
        .ok_or_else(|| {
            GeruError::Custom("dequantize_row_to_f32 row_byte_len overflow".to_string())
        })?;
    let row_offset = row_idx
        .checked_mul(row_byte_len)
        .ok_or_else(|| GeruError::Custom("dequantize_row_to_f32 row_offset overflow".into()))?;
    let row_end = row_offset
        .checked_add(row_byte_len)
        .ok_or_else(|| GeruError::Custom("dequantize_row_to_f32 row_end overflow".into()))?;
    if row_end > bytes.len() {
        return Err(GeruError::InvalidTensorBounds {
            name: format!("row_{}", row_idx),
            offset: row_offset as u64,
            size: row_byte_len as u64,
            file_size: bytes.len() as u64,
        });
    }

    let row_bytes = &bytes[row_offset..row_offset + row_byte_len];

    match ggml_type {
        GgmlType::F32 => {
            for i in 0..cols {
                let chunk: [u8; 4] = row_bytes[i * 4..(i + 1) * 4].try_into().unwrap();
                out[i] = f32::from_le_bytes(chunk);
            }
        }
        GgmlType::F16 => {
            crate::kernels::decode_f16_bytes_to_f32(row_bytes, &mut out[..cols]);
        }
        GgmlType::BF16 => {
            for i in 0..cols {
                let b = u16::from_le_bytes([row_bytes[i * 2], row_bytes[i * 2 + 1]]);
                out[i] = bf16_to_f32(b);
            }
        }
        GgmlType::Q8_0 => {
            crate::kernels::dequantize_q8_0_row_to_f32(row_bytes, cols, &mut out[..cols]);
        }
        GgmlType::Q4_0 => {
            crate::kernels::dequantize_q4_0_row_to_f32(row_bytes, cols, &mut out[..cols]);
        }
        GgmlType::Q4_1 => {
            crate::kernels::dequantize_q4_1_row_to_f32(row_bytes, cols, &mut out[..cols]);
        }
        GgmlType::Q4_K => {
            crate::kernels::dequantize_q4_k_row_to_f32(row_bytes, cols, &mut out[..cols]);
        }
        GgmlType::Q6_K => {
            crate::kernels::dequantize_q6_k_row_to_f32(row_bytes, cols, &mut out[..cols]);
        }
        GgmlType::I8 => {
            for i in 0..cols {
                out[i] = row_bytes[i] as i8 as f32;
            }
        }
        GgmlType::I16 => {
            for i in 0..cols {
                let val = i16::from_le_bytes([row_bytes[i * 2], row_bytes[i * 2 + 1]]);
                out[i] = val as f32;
            }
        }
        GgmlType::I32 => {
            for i in 0..cols {
                let chunk: [u8; 4] = row_bytes[i * 4..(i + 1) * 4].try_into().unwrap();
                out[i] = i32::from_le_bytes(chunk) as f32;
            }
        }
    }

    Ok(())
}

/// Scalar fallback for computing vector dot-product between a quantized weight row and an `f32` activation vector.
pub fn vec_dot_quant_f32(
    w_bytes: &[u8],
    ggml_type: GgmlType,
    x_f32: &[f32],
) -> Result<f32, GeruError> {
    let cols = x_f32.len();
    let expected_bytes = ggml_type
        .checked_byte_size_for_elements(cols)
        .ok_or_else(|| {
            GeruError::Custom("vec_dot_quant_f32 expected_bytes overflow".to_string())
        })?;
    if w_bytes.len() < expected_bytes {
        return Err(GeruError::InvalidTensorBounds {
            name: "vec_dot_w".to_string(),
            offset: 0,
            size: expected_bytes as u64,
            file_size: w_bytes.len() as u64,
        });
    }

    let mut sum = 0.0f32;
    match ggml_type {
        GgmlType::F32 => {
            for (i, &x) in x_f32.iter().enumerate() {
                let chunk: [u8; 4] = w_bytes[i * 4..(i + 1) * 4].try_into().unwrap();
                sum += f32::from_le_bytes(chunk) * x;
            }
        }
        GgmlType::F16 => {
            for (i, &x) in x_f32.iter().enumerate() {
                let h = u16::from_le_bytes([w_bytes[i * 2], w_bytes[i * 2 + 1]]);
                sum += f16_to_f32(h) * x;
            }
        }
        GgmlType::BF16 => {
            for (i, &x) in x_f32.iter().enumerate() {
                let b = u16::from_le_bytes([w_bytes[i * 2], w_bytes[i * 2 + 1]]);
                sum += bf16_to_f32(b) * x;
            }
        }
        GgmlType::Q8_0 => {
            let n_blocks = cols / 32;
            for b in 0..n_blocks {
                let b_bytes = &w_bytes[b * 34..(b + 1) * 34];
                let d = f16_to_f32(u16::from_le_bytes([b_bytes[0], b_bytes[1]]));
                let qs = &b_bytes[2..34];
                let x_sub = &x_f32[b * 32..(b + 1) * 32];
                let mut block_sum = 0.0f32;
                for i in 0..32 {
                    block_sum += (qs[i] as i8 as f32) * x_sub[i];
                }
                sum += d * block_sum;
            }
            let rem = cols % 32;
            if rem > 0 {
                let b_bytes = &w_bytes[n_blocks * 34..(n_blocks + 1) * 34];
                let d = f16_to_f32(u16::from_le_bytes([b_bytes[0], b_bytes[1]]));
                let qs = &b_bytes[2..34];
                let x_sub = &x_f32[n_blocks * 32..cols];
                let mut block_sum = 0.0f32;
                for i in 0..rem {
                    block_sum += (qs[i] as i8 as f32) * x_sub[i];
                }
                sum += d * block_sum;
            }
        }
        GgmlType::Q4_0 => {
            let n_blocks = cols / 32;
            for b in 0..n_blocks {
                let b_bytes = &w_bytes[b * 18..(b + 1) * 18];
                let d = f16_to_f32(u16::from_le_bytes([b_bytes[0], b_bytes[1]]));
                let qs = &b_bytes[2..18];
                let x_sub = &x_f32[b * 32..(b + 1) * 32];
                let mut block_sum = 0.0f32;
                for i in 0..16 {
                    let v = qs[i];
                    let x0 = (v & 0x0F) as i8 - 8;
                    let x1 = (v >> 4) as i8 - 8;
                    block_sum += (x0 as f32) * x_sub[i] + (x1 as f32) * x_sub[i + 16];
                }
                sum += d * block_sum;
            }
            let rem = cols % 32;
            if rem > 0 {
                let b_bytes = &w_bytes[n_blocks * 18..(n_blocks + 1) * 18];
                let d = f16_to_f32(u16::from_le_bytes([b_bytes[0], b_bytes[1]]));
                let qs = &b_bytes[2..18];
                let x_sub = &x_f32[n_blocks * 32..cols];
                let mut block_sum = 0.0f32;
                for i in 0..rem {
                    let v = if i < 16 {
                        (qs[i] & 0x0F) as i8 - 8
                    } else {
                        (qs[i - 16] >> 4) as i8 - 8
                    };
                    block_sum += (v as f32) * x_sub[i];
                }
                sum += d * block_sum;
            }
        }
        GgmlType::Q4_1 => {
            let n_blocks = cols / 32;
            for b in 0..n_blocks {
                let b_bytes = &w_bytes[b * 20..(b + 1) * 20];
                let d = f16_to_f32(u16::from_le_bytes([b_bytes[0], b_bytes[1]]));
                let m = f16_to_f32(u16::from_le_bytes([b_bytes[2], b_bytes[3]]));
                let qs = &b_bytes[4..20];
                let x_sub = &x_f32[b * 32..(b + 1) * 32];
                let mut block_sum = 0.0f32;
                for i in 0..16 {
                    let v = qs[i];
                    let x0 = (v & 0x0F) as f32;
                    let x1 = (v >> 4) as f32;
                    block_sum += (x0 * d + m) * x_sub[i] + (x1 * d + m) * x_sub[i + 16];
                }
                sum += block_sum;
            }
            let rem = cols % 32;
            if rem > 0 {
                let b_bytes = &w_bytes[n_blocks * 20..(n_blocks + 1) * 20];
                let d = f16_to_f32(u16::from_le_bytes([b_bytes[0], b_bytes[1]]));
                let m = f16_to_f32(u16::from_le_bytes([b_bytes[2], b_bytes[3]]));
                let qs = &b_bytes[4..20];
                let x_sub = &x_f32[n_blocks * 32..cols];
                let mut block_sum = 0.0f32;
                for i in 0..rem {
                    let v = if i < 16 {
                        (qs[i] & 0x0F) as f32
                    } else {
                        (qs[i - 16] >> 4) as f32
                    };
                    block_sum += (v * d + m) * x_sub[i];
                }
                sum += block_sum;
            }
        }
        GgmlType::Q4_K | GgmlType::Q6_K => {
            // Buffer-based dequantize and dot
            let mut dequant = vec![0.0f32; cols];
            dequantize_row_to_f32(w_bytes, ggml_type, 0, cols, &mut dequant)?;
            for (w, &x) in dequant.iter().zip(x_f32.iter()) {
                sum += *w * x;
            }
        }
        _ => {
            let mut dequant = vec![0.0f32; cols];
            dequantize_row_to_f32(w_bytes, ggml_type, 0, cols, &mut dequant)?;
            for (w, &x) in dequant.iter().zip(x_f32.iter()) {
                sum += *w * x;
            }
        }
    }

    Ok(sum)
}
