// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Fast SIMD/scalar finite-scale sanitizers (`NaN` / `±Inf` poisoning defense) for
//! `Rowq8` `f32` row scales, `Blockq8` `f16` block scales, and `Q8_0` 34-byte blocks.

/// Details of a detected non-finite quantization scale (`NaN` or `±Inf`) or misaligned byte length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScaleSanitizeViolation {
    /// Element or block index where the first offending scale was observed.
    pub element_index: usize,
    /// Raw IEEE-754 bit pattern (`u32` for `f32`, zero-extended `u16` for `f16`, or `0xFFFF_FFFF` on misaligned length).
    pub raw_bits: u32,
}

#[inline]
fn find_non_finite_f32_scalar(bytes: &[u8], base_elem_idx: usize) -> Result<(), ScaleSanitizeViolation> {
    let count = bytes.len() / 4;
    for i in 0..count {
        let o = i * 4;
        let bits = u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        if (bits & 0x7F80_0000) == 0x7F80_0000 {
            return Err(ScaleSanitizeViolation {
                element_index: base_elem_idx + i,
                raw_bits: bits,
            });
        }
    }
    Ok(())
}

/// # Safety
/// Caller must verify AVX2 support (`is_x86_feature_detected!("avx2")`) before calling.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn validate_f32_scales_avx2(bytes: &[u8]) -> Result<(), ScaleSanitizeViolation> {
    use core::arch::x86_64::{
        _mm256_and_si256, _mm256_cmpeq_epi32, _mm256_loadu_si256, _mm256_movemask_epi8,
        _mm256_set1_epi32, __m256i,
    };
    let exp_mask = _mm256_set1_epi32(0x7F80_0000u32 as i32);
    let mut offset = 0usize;
    while offset + 32 <= bytes.len() {
        // SAFETY: Loop condition `offset + 32 <= bytes.len()` keeps the 32-byte unaligned load in bounds.
        let ptr = unsafe { bytes.as_ptr().add(offset) as *const __m256i };
        // SAFETY: `ptr` points to 32 valid bytes within `bytes` and `_mm256_loadu_si256` permits unaligned loads.
        let v = unsafe { _mm256_loadu_si256(ptr) };
        let masked = _mm256_and_si256(v, exp_mask);
        let eq = _mm256_cmpeq_epi32(masked, exp_mask);
        if _mm256_movemask_epi8(eq) != 0 {
            return find_non_finite_f32_scalar(&bytes[offset..offset + 32], offset / 4);
        }
        offset += 32;
    }
    if offset < bytes.len() {
        find_non_finite_f32_scalar(&bytes[offset..], offset / 4)?;
    }
    Ok(())
}

/// Validates that `bytes` is a multiple of 4 bytes and every LE `f32` has finite exponent
/// (`(bits & 0x7F80_0000) != 0x7F80_0000`, rejecting `NaN`, `+Inf`, and `-Inf`).
#[inline]
pub fn validate_f32_scales_bytes(bytes: &[u8]) -> Result<(), ScaleSanitizeViolation> {
    if bytes.len() % 4 != 0 {
        return Err(ScaleSanitizeViolation {
            element_index: bytes.len() / 4,
            raw_bits: 0xFFFF_FFFF,
        });
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified via runtime feature detection; `bytes.len() % 4 == 0`.
            return unsafe { validate_f32_scales_avx2(bytes) };
        }
    }
    find_non_finite_f32_scalar(bytes, 0)
}

/// Validates that every `f32` in `scales` is finite (`!is_nan() && !is_infinite()`).
#[inline]
pub fn validate_f32_scales_slice(scales: &[f32]) -> Result<(), ScaleSanitizeViolation> {
    // SAFETY: `f32` is plain-old-data with identical size/layout to 4 native-endian bytes;
    // on little-endian targets we reuse the AVX2 byte scanner directly.
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `scales` is valid for `scales.len() * 4` little-endian bytes (`u8` has alignment 1).
        let byte_slice = unsafe {
            core::slice::from_raw_parts(scales.as_ptr() as *const u8, scales.len() * 4)
        };
        validate_f32_scales_bytes(byte_slice)
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (idx, &s) in scales.iter().enumerate() {
            let bits = s.to_bits();
            if (bits & 0x7F80_0000) == 0x7F80_0000 {
                return Err(ScaleSanitizeViolation {
                    element_index: idx,
                    raw_bits: bits,
                });
            }
        }
        Ok(())
    }
}

#[inline]
fn find_non_finite_16_scalar(
    bytes: &[u8],
    base_elem_idx: usize,
    exp_mask: u16,
) -> Result<(), ScaleSanitizeViolation> {
    let count = bytes.len() / 2;
    for i in 0..count {
        let o = i * 2;
        let bits = u16::from_le_bytes([bytes[o], bytes[o + 1]]);
        if (bits & exp_mask) == exp_mask {
            return Err(ScaleSanitizeViolation {
                element_index: base_elem_idx + i,
                raw_bits: bits as u32,
            });
        }
    }
    Ok(())
}

/// # Safety
/// Caller must verify AVX2 support (`is_x86_feature_detected!("avx2")`) before calling.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn validate_16_scales_avx2(
    bytes: &[u8],
    exp_mask_val: u16,
) -> Result<(), ScaleSanitizeViolation> {
    use core::arch::x86_64::{
        _mm256_and_si256, _mm256_cmpeq_epi16, _mm256_loadu_si256, _mm256_movemask_epi8,
        _mm256_set1_epi16, __m256i,
    };
    let exp_mask = _mm256_set1_epi16(exp_mask_val as i16);
    let mut offset = 0usize;
    while offset + 32 <= bytes.len() {
        // SAFETY: Loop condition `offset + 32 <= bytes.len()` keeps the 32-byte unaligned load in bounds.
        let ptr = unsafe { bytes.as_ptr().add(offset) as *const __m256i };
        // SAFETY: `ptr` points to 32 valid bytes within `bytes` and `_mm256_loadu_si256` permits unaligned loads.
        let v = unsafe { _mm256_loadu_si256(ptr) };
        let masked = _mm256_and_si256(v, exp_mask);
        let eq = _mm256_cmpeq_epi16(masked, exp_mask);
        if _mm256_movemask_epi8(eq) != 0 {
            return find_non_finite_16_scalar(&bytes[offset..offset + 32], offset / 2, exp_mask_val);
        }
        offset += 32;
    }
    if offset < bytes.len() {
        find_non_finite_16_scalar(&bytes[offset..], offset / 2, exp_mask_val)?;
    }
    Ok(())
}

#[inline]
fn validate_16_scales_bytes(
    bytes: &[u8],
    exp_mask: u16,
) -> Result<(), ScaleSanitizeViolation> {
    if bytes.len() % 2 != 0 {
        return Err(ScaleSanitizeViolation {
            element_index: bytes.len() / 2,
            raw_bits: 0xFFFF_FFFF,
        });
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified via runtime feature detection; `bytes.len() % 2 == 0`.
            return unsafe { validate_16_scales_avx2(bytes, exp_mask) };
        }
    }
    find_non_finite_16_scalar(bytes, 0, exp_mask)
}

/// Validates that `bytes` is a multiple of 2 bytes and every LE IEEE-754 `f16` has finite
/// exponent (`(bits & 0x7C00) != 0x7C00`, rejecting `NaN`, `+Inf`, and `-Inf`).
#[inline]
pub fn validate_f16_scales_bytes(bytes: &[u8]) -> Result<(), ScaleSanitizeViolation> {
    validate_16_scales_bytes(bytes, 0x7C00)
}

/// Validates that `bytes` is a multiple of 2 bytes and every LE `bf16` has finite
/// exponent (`(bits & 0x7F80) != 0x7F80`, rejecting `NaN`, `+Inf`, and `-Inf`).
#[inline]
pub fn validate_bf16_scales_bytes(bytes: &[u8]) -> Result<(), ScaleSanitizeViolation> {
    validate_16_scales_bytes(bytes, 0x7F80)
}

/// Escapes ASCII/Unicode control characters (C0/C1/DEL) and Unicode BiDi override/isolate
/// codepoints (`U+202A..=U+202E`, `U+2066..=U+2069`, `U+200E..=U+200F`, `U+061C`) before
/// printing untrusted strings to a terminal or error log.
pub fn sanitize_for_terminal(input: &str) -> String {
    use core::fmt::Write;
    let mut out = String::with_capacity(input.len());
    for c in input.chars() {
        let code = c as u32;
        let is_bidi = matches!(
            code,
            0x202A..=0x202E | 0x2066..=0x2069 | 0x200E..=0x200F | 0x061C
        );
        if c.is_control() || is_bidi {
            let _ = write!(out, "\\u{{{:04x}}}", code);
        } else {
            out.push(c);
        }
    }
    out
}

/// Validates the leading 2-byte LE `f16` block scale inside every 34-byte `Q8_0` block.
#[inline]
pub fn validate_q8_0_blocks_scales(bytes: &[u8]) -> Result<(), ScaleSanitizeViolation> {
    if bytes.len() % 34 != 0 {
        return Err(ScaleSanitizeViolation {
            element_index: bytes.len() / 34,
            raw_bits: 0xFFFF_FFFF,
        });
    }
    let blocks = bytes.len() / 34;
    for blk in 0..blocks {
        let o = blk * 34;
        let bits = u16::from_le_bytes([bytes[o], bytes[o + 1]]);
        if (bits & 0x7C00) == 0x7C00 {
            return Err(ScaleSanitizeViolation {
                element_index: blk,
                raw_bits: bits as u32,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_scale_sanitizer_catches_nan_and_inf_at_exact_index() {
        let mut buf = Vec::with_capacity(64 * 4);
        for i in 0..64 {
            buf.extend_from_slice(&((i as f32) * 0.01 - 0.5).to_le_bytes());
        }
        assert!(validate_f32_scales_bytes(&buf).is_ok());

        for (idx, bad) in [
            (0usize, f32::NAN.to_bits()),
            (7, f32::INFINITY.to_bits()),
            (31, f32::NEG_INFINITY.to_bits()),
            (63, 0x7FC0_1234u32),
        ] {
            let mut poisoned = buf.clone();
            poisoned[idx * 4..idx * 4 + 4].copy_from_slice(&bad.to_le_bytes());
            let err = validate_f32_scales_bytes(&poisoned).unwrap_err();
            assert_eq!(err.element_index, idx);
            assert_eq!(err.raw_bits, bad);
        }
    }

    #[test]
    fn f16_scale_sanitizer_catches_nan_and_inf_at_exact_index() {
        let mut buf = Vec::with_capacity(70 * 2);
        for i in 0..70u16 {
            // Finite f16 values (exponent < 0x1F)
            let bits = 0x3C00u16.wrapping_add(i & 0x00FF);
            buf.extend_from_slice(&bits.to_le_bytes());
        }
        assert!(validate_f16_scales_bytes(&buf).is_ok());

        for (idx, bad) in [
            (0usize, 0x7C00u16), // +Inf
            (15, 0xFC00u16),     // -Inf
            (32, 0x7E00u16),     // qNaN
            (69, 0xFFFFu16),     // -NaN
        ] {
            let mut poisoned = buf.clone();
            poisoned[idx * 2..idx * 2 + 2].copy_from_slice(&bad.to_le_bytes());
            let err = validate_f16_scales_bytes(&poisoned).unwrap_err();
            assert_eq!(err.element_index, idx);
            assert_eq!(err.raw_bits, bad as u32);
        }
    }
}
