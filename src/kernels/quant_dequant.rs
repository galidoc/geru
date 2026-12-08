// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! F16C and AVX2 bulk FP16 conversion, GGML row dequantization, and F16-to-Q8 requantization kernels.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use super::isa::{has_avx2, has_f16c};
use crate::quant::{f16_to_f32, f32_to_f16, get_scale_min_k4};

#[inline]
fn decode_f16_slice_scalar(src: &[u16], dst: &mut [f32]) {
    for (d, &h) in dst.iter_mut().zip(src.iter()) {
        *d = f16_to_f32(h);
    }
}

#[inline]
fn decode_f16_bytes_scalar(src: &[u8], dst: &mut [f32]) {
    for (i, d) in dst.iter_mut().enumerate() {
        let h = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
        *d = f16_to_f32(h);
    }
}

/// Converts a slice of IEEE-754 `f16` bit patterns (`u16`) into `f32`.
///
/// Uses hardware F16C (`vcvtph2ps`) when AVX2+F16C is supported and `dst.len() >= 8`.
#[inline]
pub fn decode_f16_slice_to_f32(src: &[u16], dst: &mut [f32]) {
    let n = dst.len();
    assert!(
        src.len() >= n,
        "decode_f16_slice_to_f32 src length {} smaller than dst length {}",
        src.len(),
        n
    );
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && has_f16c() && n >= 8 {
            // SAFETY: `src.len() >= n`, `dst.len() == n`, x86_64 is little-endian, and AVX2+F16C verified.
            unsafe {
                decode_f16_ptr_to_f32_avx2_f16c(src.as_ptr() as *const u8, dst.as_mut_ptr(), n);
            }
            return;
        }
    }
    decode_f16_slice_scalar(&src[..n], dst);
}

/// Converts a little-endian byte slice of IEEE-754 `f16` values into `f32`.
///
/// Uses hardware F16C (`vcvtph2ps`) when AVX2+F16C is supported and `dst.len() >= 8`.
#[inline]
pub fn decode_f16_bytes_to_f32(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    assert!(
        src.len() >= n * 2,
        "decode_f16_bytes_to_f32 src length {} smaller than required {}",
        src.len(),
        n * 2
    );
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && has_f16c() && n >= 8 {
            // SAFETY: `src.len() >= n * 2`, `dst.len() == n`, and AVX2+F16C verified.
            unsafe {
                decode_f16_ptr_to_f32_avx2_f16c(src.as_ptr(), dst.as_mut_ptr(), n);
            }
            return;
        }
    }
    decode_f16_bytes_scalar(src, dst);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
// SAFETY: Caller guarantees AVX2+F16C, `src_ptr` readable for `2 * n` bytes, `dst_ptr` writable for `n` floats.
unsafe fn decode_f16_ptr_to_f32_avx2_f16c(src_ptr: *const u8, dst_ptr: *mut f32, n: usize) {
    // SAFETY: Caller guarantees bounds (`2 * n` source bytes, `n` destination floats) and AVX2+F16C.
    unsafe {
        let mut i = 0usize;
        while i + 32 <= n {
            let h0 = _mm_loadu_si128(src_ptr.add(i * 2) as *const __m128i);
            let h1 = _mm_loadu_si128(src_ptr.add((i + 8) * 2) as *const __m128i);
            let h2 = _mm_loadu_si128(src_ptr.add((i + 16) * 2) as *const __m128i);
            let h3 = _mm_loadu_si128(src_ptr.add((i + 24) * 2) as *const __m128i);

            let f0 = _mm256_cvtph_ps(h0);
            let f1 = _mm256_cvtph_ps(h1);
            let f2 = _mm256_cvtph_ps(h2);
            let f3 = _mm256_cvtph_ps(h3);

            _mm256_storeu_ps(dst_ptr.add(i), f0);
            _mm256_storeu_ps(dst_ptr.add(i + 8), f1);
            _mm256_storeu_ps(dst_ptr.add(i + 16), f2);
            _mm256_storeu_ps(dst_ptr.add(i + 24), f3);
            i += 32;
        }
        while i + 8 <= n {
            let h = _mm_loadu_si128(src_ptr.add(i * 2) as *const __m128i);
            let f = _mm256_cvtph_ps(h);
            _mm256_storeu_ps(dst_ptr.add(i), f);
            i += 8;
        }
        while i < n {
            let h = u16::from_le_bytes([*src_ptr.add(i * 2), *src_ptr.add(i * 2 + 1)]);
            let v = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)));
            *dst_ptr.add(i) = v;
            i += 1;
        }
    }
}

/// Dequantizes a `Q8_0` row (`cols` elements, 34 bytes per 32-element block) into `out`.
pub fn dequantize_q8_0_row_to_f32(row_bytes: &[u8], cols: usize, out: &mut [f32]) {
    if cols == 0 {
        return;
    }
    assert!(
        out.len() >= cols,
        "dequantize_q8_0_row_to_f32 out {} < cols {}",
        out.len(),
        cols
    );
    let total_blocks = cols.div_ceil(32);
    let req_bytes = total_blocks.checked_mul(34).expect("cols overflow");
    assert!(
        row_bytes.len() >= req_bytes,
        "dequantize_q8_0_row_to_f32 row_bytes {} < required {}",
        row_bytes.len(),
        req_bytes
    );

    let n_blocks = cols / 32;
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && has_f16c() && n_blocks >= 1 {
            // SAFETY: Bounds validated above (`total_blocks * 34` bytes, `cols` floats) and AVX2+F16C verified.
            unsafe {
                dequantize_q8_0_row_avx2_f16c(row_bytes.as_ptr(), out.as_mut_ptr(), cols);
            }
            return;
        }
    }
    for b in 0..n_blocks {
        let b_bytes = &row_bytes[b * 34..(b + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([b_bytes[0], b_bytes[1]]));
        let qs = &b_bytes[2..34];
        let out_sub = &mut out[b * 32..(b + 1) * 32];
        for i in 0..32 {
            out_sub[i] = (qs[i] as i8 as f32) * d;
        }
    }
    let rem = cols % 32;
    if rem > 0 {
        let b_bytes = &row_bytes[n_blocks * 34..(n_blocks + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([b_bytes[0], b_bytes[1]]));
        let qs = &b_bytes[2..34];
        let out_sub = &mut out[n_blocks * 32..cols];
        for i in 0..rem {
            out_sub[i] = (qs[i] as i8 as f32) * d;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[inline]
// SAFETY: Caller guarantees AVX2+F16C, `qs_ptr` readable for 32 bytes, `out_ptr` writable for 32 floats.
unsafe fn dequant_q8_0_block_with_scale(qs_ptr: *const u8, out_ptr: *mut f32, vd: __m256) {
    // SAFETY: Caller guarantees bounds and AVX2+F16C.
    unsafe {
        let v01 = _mm_loadu_si128(qs_ptr as *const __m128i);
        let v23 = _mm_loadu_si128(qs_ptr.add(16) as *const __m128i);

        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v01));
        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v01)));
        let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v23));
        let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v23)));

        _mm256_storeu_ps(out_ptr, _mm256_mul_ps(f0, vd));
        _mm256_storeu_ps(out_ptr.add(8), _mm256_mul_ps(f1, vd));
        _mm256_storeu_ps(out_ptr.add(16), _mm256_mul_ps(f2, vd));
        _mm256_storeu_ps(out_ptr.add(24), _mm256_mul_ps(f3, vd));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
// SAFETY: Caller guarantees AVX2+F16C, `row_ptr` readable for `cols.div_ceil(32) * 34` bytes, `out_ptr` writable for `cols` floats.
unsafe fn dequantize_q8_0_row_avx2_f16c(row_ptr: *const u8, out_ptr: *mut f32, cols: usize) {
    // SAFETY: Caller guarantees bounds and AVX2+F16C.
    unsafe {
        let n_blocks = cols / 32;
        let mut b = 0usize;

        while b + 8 <= n_blocks {
            let bp = row_ptr.add(b * 34);
            let s0 = u16::from_le_bytes([*bp, *bp.add(1)]) as u64;
            let s1 = u16::from_le_bytes([*bp.add(34), *bp.add(35)]) as u64;
            let s2 = u16::from_le_bytes([*bp.add(68), *bp.add(69)]) as u64;
            let s3 = u16::from_le_bytes([*bp.add(102), *bp.add(103)]) as u64;
            let lo64 = s0 | (s1 << 16) | (s2 << 32) | (s3 << 48);

            let s4 = u16::from_le_bytes([*bp.add(136), *bp.add(137)]) as u64;
            let s5 = u16::from_le_bytes([*bp.add(170), *bp.add(171)]) as u64;
            let s6 = u16::from_le_bytes([*bp.add(204), *bp.add(205)]) as u64;
            let s7 = u16::from_le_bytes([*bp.add(238), *bp.add(239)]) as u64;
            let hi64 = s4 | (s5 << 16) | (s6 << 32) | (s7 << 48);

            let vd8 = _mm256_cvtph_ps(_mm_set_epi64x(hi64 as i64, lo64 as i64));
            let vd_lo = _mm256_permute2f128_ps(vd8, vd8, 0x00);
            let vd_hi = _mm256_permute2f128_ps(vd8, vd8, 0x11);

            let op = out_ptr.add(b * 32);
            dequant_q8_0_block_with_scale(bp.add(2), op, _mm256_permute_ps(vd_lo, 0x00));
            dequant_q8_0_block_with_scale(bp.add(36), op.add(32), _mm256_permute_ps(vd_lo, 0x55));
            dequant_q8_0_block_with_scale(bp.add(70), op.add(64), _mm256_permute_ps(vd_lo, 0xAA));
            dequant_q8_0_block_with_scale(bp.add(104), op.add(96), _mm256_permute_ps(vd_lo, 0xFF));

            dequant_q8_0_block_with_scale(bp.add(138), op.add(128), _mm256_permute_ps(vd_hi, 0x00));
            dequant_q8_0_block_with_scale(bp.add(172), op.add(160), _mm256_permute_ps(vd_hi, 0x55));
            dequant_q8_0_block_with_scale(bp.add(206), op.add(192), _mm256_permute_ps(vd_hi, 0xAA));
            dequant_q8_0_block_with_scale(bp.add(240), op.add(224), _mm256_permute_ps(vd_hi, 0xFF));

            b += 8;
        }

        while b < n_blocks {
            let bp = row_ptr.add(b * 34);
            let d_u16 = u16::from_le_bytes([*bp, *bp.add(1)]);
            let vd_xmm = _mm_cvtph_ps(_mm_cvtsi32_si128(d_u16 as i32));
            let vd = _mm256_broadcastss_ps(vd_xmm);
            dequant_q8_0_block_with_scale(bp.add(2), out_ptr.add(b * 32), vd);
            b += 1;
        }

        let rem = cols % 32;
        if rem > 0 {
            let bp = row_ptr.add(n_blocks * 34);
            let d_u16 = u16::from_le_bytes([*bp, *bp.add(1)]);
            let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_u16 as i32)));
            let qs_ptr = bp.add(2);
            let op = out_ptr.add(n_blocks * 32);
            for i in 0..rem {
                *op.add(i) = (*qs_ptr.add(i) as i8 as f32) * d;
            }
        }
    }
}

/// Dequantizes a `Q4_0` row (`cols` elements, 18 bytes per 32-element block) into `out`.
pub fn dequantize_q4_0_row_to_f32(row_bytes: &[u8], cols: usize, out: &mut [f32]) {
    if cols == 0 {
        return;
    }
    assert!(
        out.len() >= cols,
        "dequantize_q4_0_row_to_f32 out {} < cols {}",
        out.len(),
        cols
    );
    let total_blocks = cols.div_ceil(32);
    let req_bytes = total_blocks.checked_mul(18).expect("cols overflow");
    assert!(
        row_bytes.len() >= req_bytes,
        "dequantize_q4_0_row_to_f32 row_bytes {} < required {}",
        row_bytes.len(),
        req_bytes
    );

    let n_blocks = cols / 32;
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && has_f16c() && n_blocks >= 1 {
            // SAFETY: Bounds validated above (`total_blocks * 18` bytes, `cols` floats) and AVX2+F16C verified.
            unsafe {
                dequantize_q4_0_row_avx2_f16c(row_bytes.as_ptr(), out.as_mut_ptr(), cols);
            }
            return;
        }
    }
    for b in 0..n_blocks {
        let b_bytes = &row_bytes[b * 18..(b + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([b_bytes[0], b_bytes[1]]));
        let qs = &b_bytes[2..18];
        let out_sub = &mut out[b * 32..(b + 1) * 32];
        for i in 0..16 {
            let v = qs[i];
            let x0 = (v & 0x0F) as i8 - 8;
            let x1 = (v >> 4) as i8 - 8;
            out_sub[i] = (x0 as f32) * d;
            out_sub[i + 16] = (x1 as f32) * d;
        }
    }
    let rem = cols % 32;
    if rem > 0 {
        let b_bytes = &row_bytes[n_blocks * 18..(n_blocks + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([b_bytes[0], b_bytes[1]]));
        let qs = &b_bytes[2..18];
        let mut temp = [0.0f32; 32];
        for i in 0..16 {
            let v = qs[i];
            let x0 = (v & 0x0F) as i8 - 8;
            let x1 = (v >> 4) as i8 - 8;
            temp[i] = (x0 as f32) * d;
            temp[i + 16] = (x1 as f32) * d;
        }
        out[n_blocks * 32..cols].copy_from_slice(&temp[..rem]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[inline]
// SAFETY: Caller guarantees AVX2+F16C, `qs_ptr` readable for 16 bytes, `out_ptr` writable for 32 floats.
unsafe fn dequant_q4_0_block_with_scale(
    qs_ptr: *const u8,
    out_ptr: *mut f32,
    vd: __m256,
    mask_0f: __m128i,
    bias_8: __m128i,
) {
    // SAFETY: Caller guarantees bounds and AVX2+F16C.
    unsafe {
        let q_bytes = _mm_loadu_si128(qs_ptr as *const __m128i);
        let lo_i8 = _mm_sub_epi8(_mm_and_si128(q_bytes, mask_0f), bias_8);
        let hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q_bytes, 4), mask_0f), bias_8);

        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo_i8)));
        let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
        let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi_i8)));

        _mm256_storeu_ps(out_ptr, _mm256_mul_ps(f0, vd));
        _mm256_storeu_ps(out_ptr.add(8), _mm256_mul_ps(f1, vd));
        _mm256_storeu_ps(out_ptr.add(16), _mm256_mul_ps(f2, vd));
        _mm256_storeu_ps(out_ptr.add(24), _mm256_mul_ps(f3, vd));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
// SAFETY: Caller guarantees AVX2+F16C, `row_ptr` readable for `cols.div_ceil(32) * 18` bytes, `out_ptr` writable for `cols` floats.
unsafe fn dequantize_q4_0_row_avx2_f16c(row_ptr: *const u8, out_ptr: *mut f32, cols: usize) {
    // SAFETY: Caller guarantees bounds and AVX2+F16C.
    unsafe {
        let n_blocks = cols / 32;
        let mask_0f = _mm_set1_epi8(0x0F);
        let bias_8 = _mm_set1_epi8(8);
        let mut b = 0usize;

        while b + 8 <= n_blocks {
            let bp = row_ptr.add(b * 18);
            let s0 = u16::from_le_bytes([*bp, *bp.add(1)]) as u64;
            let s1 = u16::from_le_bytes([*bp.add(18), *bp.add(19)]) as u64;
            let s2 = u16::from_le_bytes([*bp.add(36), *bp.add(37)]) as u64;
            let s3 = u16::from_le_bytes([*bp.add(54), *bp.add(55)]) as u64;
            let lo64 = s0 | (s1 << 16) | (s2 << 32) | (s3 << 48);

            let s4 = u16::from_le_bytes([*bp.add(72), *bp.add(73)]) as u64;
            let s5 = u16::from_le_bytes([*bp.add(90), *bp.add(91)]) as u64;
            let s6 = u16::from_le_bytes([*bp.add(108), *bp.add(109)]) as u64;
            let s7 = u16::from_le_bytes([*bp.add(126), *bp.add(127)]) as u64;
            let hi64 = s4 | (s5 << 16) | (s6 << 32) | (s7 << 48);

            let vd8 = _mm256_cvtph_ps(_mm_set_epi64x(hi64 as i64, lo64 as i64));
            let vd_lo = _mm256_permute2f128_ps(vd8, vd8, 0x00);
            let vd_hi = _mm256_permute2f128_ps(vd8, vd8, 0x11);

            let op = out_ptr.add(b * 32);
            dequant_q4_0_block_with_scale(bp.add(2), op, _mm256_permute_ps(vd_lo, 0x00), mask_0f, bias_8);
            dequant_q4_0_block_with_scale(bp.add(20), op.add(32), _mm256_permute_ps(vd_lo, 0x55), mask_0f, bias_8);
            dequant_q4_0_block_with_scale(bp.add(38), op.add(64), _mm256_permute_ps(vd_lo, 0xAA), mask_0f, bias_8);
            dequant_q4_0_block_with_scale(bp.add(56), op.add(96), _mm256_permute_ps(vd_lo, 0xFF), mask_0f, bias_8);

            dequant_q4_0_block_with_scale(bp.add(74), op.add(128), _mm256_permute_ps(vd_hi, 0x00), mask_0f, bias_8);
            dequant_q4_0_block_with_scale(bp.add(92), op.add(160), _mm256_permute_ps(vd_hi, 0x55), mask_0f, bias_8);
            dequant_q4_0_block_with_scale(bp.add(110), op.add(192), _mm256_permute_ps(vd_hi, 0xAA), mask_0f, bias_8);
            dequant_q4_0_block_with_scale(bp.add(128), op.add(224), _mm256_permute_ps(vd_hi, 0xFF), mask_0f, bias_8);

            b += 8;
        }

        while b < n_blocks {
            let bp = row_ptr.add(b * 18);
            let d_u16 = u16::from_le_bytes([*bp, *bp.add(1)]);
            let vd_xmm = _mm_cvtph_ps(_mm_cvtsi32_si128(d_u16 as i32));
            let vd = _mm256_broadcastss_ps(vd_xmm);
            dequant_q4_0_block_with_scale(bp.add(2), out_ptr.add(b * 32), vd, mask_0f, bias_8);
            b += 1;
        }

        let rem = cols % 32;
        if rem > 0 {
            let bp = row_ptr.add(n_blocks * 18);
            let d_u16 = u16::from_le_bytes([*bp, *bp.add(1)]);
            let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_u16 as i32)));
            let qs_ptr = bp.add(2);
            let op = out_ptr.add(n_blocks * 32);
            for i in 0..rem {
                let q = if i < 16 {
                    (*qs_ptr.add(i) & 0x0F) as i8 - 8
                } else {
                    (*qs_ptr.add(i - 16) >> 4) as i8 - 8
                };
                *op.add(i) = (q as f32) * d;
            }
        }
    }
}

/// Dequantizes a `Q4_1` row (`cols` elements, 20 bytes per 32-element block) into `out`.
pub fn dequantize_q4_1_row_to_f32(row_bytes: &[u8], cols: usize, out: &mut [f32]) {
    if cols == 0 {
        return;
    }
    assert!(
        out.len() >= cols,
        "dequantize_q4_1_row_to_f32 out {} < cols {}",
        out.len(),
        cols
    );
    let total_blocks = cols.div_ceil(32);
    let req_bytes = total_blocks.checked_mul(20).expect("cols overflow");
    assert!(
        row_bytes.len() >= req_bytes,
        "dequantize_q4_1_row_to_f32 row_bytes {} < required {}",
        row_bytes.len(),
        req_bytes
    );

    let n_blocks = cols / 32;
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && has_f16c() && n_blocks >= 1 {
            // SAFETY: Bounds validated above (`total_blocks * 20` bytes, `cols` floats) and AVX2+F16C verified.
            unsafe {
                dequantize_q4_1_row_avx2_f16c(row_bytes.as_ptr(), out.as_mut_ptr(), cols);
            }
            return;
        }
    }
    for b in 0..n_blocks {
        let b_bytes = &row_bytes[b * 20..(b + 1) * 20];
        let d = f16_to_f32(u16::from_le_bytes([b_bytes[0], b_bytes[1]]));
        let m = f16_to_f32(u16::from_le_bytes([b_bytes[2], b_bytes[3]]));
        let qs = &b_bytes[4..20];
        let out_sub = &mut out[b * 32..(b + 1) * 32];
        for i in 0..16 {
            let v = qs[i];
            let x0 = (v & 0x0F) as f32;
            let x1 = (v >> 4) as f32;
            out_sub[i] = x0 * d + m;
            out_sub[i + 16] = x1 * d + m;
        }
    }
    let rem = cols % 32;
    if rem > 0 {
        let b_bytes = &row_bytes[n_blocks * 20..(n_blocks + 1) * 20];
        let d = f16_to_f32(u16::from_le_bytes([b_bytes[0], b_bytes[1]]));
        let m = f16_to_f32(u16::from_le_bytes([b_bytes[2], b_bytes[3]]));
        let qs = &b_bytes[4..20];
        let mut temp = [0.0f32; 32];
        for i in 0..16 {
            let v = qs[i];
            let x0 = (v & 0x0F) as f32;
            let x1 = (v >> 4) as f32;
            temp[i] = x0 * d + m;
            temp[i + 16] = x1 * d + m;
        }
        out[n_blocks * 32..cols].copy_from_slice(&temp[..rem]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[inline]
// SAFETY: Caller guarantees AVX2+F16C, `qs_ptr` readable for 16 bytes, `out_ptr` writable for 32 floats.
unsafe fn dequant_q4_1_block_with_scale_min(
    qs_ptr: *const u8,
    out_ptr: *mut f32,
    vd: __m256,
    vm: __m256,
    mask_0f: __m128i,
) {
    // SAFETY: Caller guarantees bounds and AVX2+F16C. Separate mul + add preserves 0-ULP scalar equivalence.
    unsafe {
        let q_bytes = _mm_loadu_si128(qs_ptr as *const __m128i);
        let lo_u8 = _mm_and_si128(q_bytes, mask_0f);
        let hi_u8 = _mm_and_si128(_mm_srli_epi16(q_bytes, 4), mask_0f);

        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_u8));
        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo_u8)));
        let f2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_u8));
        let f3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi_u8)));

        _mm256_storeu_ps(out_ptr, _mm256_add_ps(_mm256_mul_ps(f0, vd), vm));
        _mm256_storeu_ps(out_ptr.add(8), _mm256_add_ps(_mm256_mul_ps(f1, vd), vm));
        _mm256_storeu_ps(out_ptr.add(16), _mm256_add_ps(_mm256_mul_ps(f2, vd), vm));
        _mm256_storeu_ps(out_ptr.add(24), _mm256_add_ps(_mm256_mul_ps(f3, vd), vm));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
// SAFETY: Caller guarantees AVX2+F16C, `row_ptr` readable for `cols.div_ceil(32) * 20` bytes, `out_ptr` writable for `cols` floats.
unsafe fn dequantize_q4_1_row_avx2_f16c(row_ptr: *const u8, out_ptr: *mut f32, cols: usize) {
    // SAFETY: Caller guarantees bounds and AVX2+F16C.
    unsafe {
        let n_blocks = cols / 32;
        let mask_0f = _mm_set1_epi8(0x0F);
        let mut b = 0usize;

        while b + 4 <= n_blocks {
            let bp = row_ptr.add(b * 20);
            let dm0 = std::ptr::read_unaligned(bp as *const u32) as i32;
            let dm1 = std::ptr::read_unaligned(bp.add(20) as *const u32) as i32;
            let dm2 = std::ptr::read_unaligned(bp.add(40) as *const u32) as i32;
            let dm3 = std::ptr::read_unaligned(bp.add(60) as *const u32) as i32;

            let dm8 = _mm256_cvtph_ps(_mm_set_epi32(dm3, dm2, dm1, dm0));
            let dm_lo = _mm256_permute2f128_ps(dm8, dm8, 0x00);
            let dm_hi = _mm256_permute2f128_ps(dm8, dm8, 0x11);

            let op = out_ptr.add(b * 32);
            dequant_q4_1_block_with_scale_min(
                bp.add(4),
                op,
                _mm256_permute_ps(dm_lo, 0x00),
                _mm256_permute_ps(dm_lo, 0x55),
                mask_0f,
            );
            dequant_q4_1_block_with_scale_min(
                bp.add(24),
                op.add(32),
                _mm256_permute_ps(dm_lo, 0xAA),
                _mm256_permute_ps(dm_lo, 0xFF),
                mask_0f,
            );
            dequant_q4_1_block_with_scale_min(
                bp.add(44),
                op.add(64),
                _mm256_permute_ps(dm_hi, 0x00),
                _mm256_permute_ps(dm_hi, 0x55),
                mask_0f,
            );
            dequant_q4_1_block_with_scale_min(
                bp.add(64),
                op.add(96),
                _mm256_permute_ps(dm_hi, 0xAA),
                _mm256_permute_ps(dm_hi, 0xFF),
                mask_0f,
            );

            b += 4;
        }

        while b < n_blocks {
            let bp = row_ptr.add(b * 20);
            let dm_u32 = std::ptr::read_unaligned(bp as *const u32) as i32;
            let dm8 = _mm256_cvtph_ps(_mm_cvtsi32_si128(dm_u32));
            let dm_lo = _mm256_permute2f128_ps(dm8, dm8, 0x00);
            dequant_q4_1_block_with_scale_min(
                bp.add(4),
                out_ptr.add(b * 32),
                _mm256_permute_ps(dm_lo, 0x00),
                _mm256_permute_ps(dm_lo, 0x55),
                mask_0f,
            );
            b += 1;
        }

        let rem = cols % 32;
        if rem > 0 {
            let bp = row_ptr.add(n_blocks * 20);
            let dm_u32 = std::ptr::read_unaligned(bp as *const u32) as i32;
            let dm = _mm_cvtph_ps(_mm_cvtsi32_si128(dm_u32));
            let d = _mm_cvtss_f32(dm);
            let m = _mm_cvtss_f32(_mm_shuffle_ps(dm, dm, 1));
            let qs_ptr = bp.add(4);
            let op = out_ptr.add(n_blocks * 32);
            for i in 0..rem {
                let q = if i < 16 {
                    (*qs_ptr.add(i) & 0x0F) as f32
                } else {
                    (*qs_ptr.add(i - 16) >> 4) as f32
                };
                *op.add(i) = q * d + m;
            }
        }
    }
}

/// Dequantizes a single 256-element `Q4_K` block from unpacked field references into `out[0..256]`.
pub fn dequantize_q4_k_fields(
    d_u16: u16,
    dmin_u16: u16,
    scales: &[u8; 12],
    qs: &[u8; 128],
    out: &mut [f32],
) {
    let out = &mut out[..256];
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && has_f16c() {
            // SAFETY: `scales` is 12 bytes, `qs` is 128 bytes, `out` is 256 floats, and AVX2+F16C verified.
            unsafe {
                dequantize_q4_k_block_avx2_f16c(
                    d_u16,
                    dmin_u16,
                    scales.as_ptr(),
                    qs.as_ptr(),
                    out.as_mut_ptr(),
                );
            }
            return;
        }
    }
    dequantize_q4_k_fields_scalar(d_u16, dmin_u16, scales, qs, out);
}

#[inline]
fn dequantize_q4_k_fields_scalar(
    d_u16: u16,
    dmin_u16: u16,
    scales: &[u8; 12],
    qs: &[u8; 128],
    out: &mut [f32],
) {
    let d = f16_to_f32(d_u16);
    let min = f16_to_f32(dmin_u16);
    let mut is = 0;
    for g in 0..4 {
        let (sc0, m0) = get_scale_min_k4(is, scales);
        let (sc1, m1) = get_scale_min_k4(is + 1, scales);
        let d0 = d * (sc0 as f32);
        let min0 = min * (m0 as f32);
        let d1 = d * (sc1 as f32);
        let min1 = min * (m1 as f32);

        let q_sub = &qs[g * 32..(g + 1) * 32];
        let out_base = g * 64;
        for l in 0..32 {
            let q = q_sub[l];
            let q0 = (q & 0x0F) as f32;
            let q1 = (q >> 4) as f32;
            out[out_base + l] = d0 * q0 - min0;
            out[out_base + 32 + l] = d1 * q1 - min1;
        }
        is += 2;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
// SAFETY: Caller guarantees AVX2+F16C, `scales_ptr` readable for 12 bytes, `qs_ptr` readable for 128 bytes, `out_ptr` writable for 256 floats.
unsafe fn dequantize_q4_k_block_avx2_f16c(
    d_u16: u16,
    dmin_u16: u16,
    scales_ptr: *const u8,
    qs_ptr: *const u8,
    out_ptr: *mut f32,
) {
    // SAFETY: Caller guarantees bounds and AVX2+F16C. Separate mul + sub preserves 0-ULP scalar equivalence.
    unsafe {
        let dm_u32 = (d_u16 as u32) | ((dmin_u16 as u32) << 16);
        let dm = _mm_cvtph_ps(_mm_cvtsi32_si128(dm_u32 as i32));
        let d = _mm_cvtss_f32(dm);
        let min = _mm_cvtss_f32(_mm_shuffle_ps(dm, dm, 1));
        let scales = &*(scales_ptr as *const [u8; 12]);
        let mask_0f = _mm_set1_epi8(0x0F);

        let mut is = 0usize;
        for g in 0..4 {
            let (sc0, m0) = get_scale_min_k4(is, scales);
            let (sc1, m1) = get_scale_min_k4(is + 1, scales);
            let d0 = _mm256_set1_ps(d * (sc0 as f32));
            let min0 = _mm256_set1_ps(min * (m0 as f32));
            let d1 = _mm256_set1_ps(d * (sc1 as f32));
            let min1 = _mm256_set1_ps(min * (m1 as f32));

            let qp = qs_ptr.add(g * 32);
            let q01 = _mm_loadu_si128(qp as *const __m128i);
            let q23 = _mm_loadu_si128(qp.add(16) as *const __m128i);

            let lo01 = _mm_and_si128(q01, mask_0f);
            let lo23 = _mm_and_si128(q23, mask_0f);
            let hi01 = _mm_and_si128(_mm_srli_epi16(q01, 4), mask_0f);
            let hi23 = _mm_and_si128(_mm_srli_epi16(q23, 4), mask_0f);

            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo01));
            let f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo01)));
            let f2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo23));
            let f3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo23)));

            let op = out_ptr.add(g * 64);
            _mm256_storeu_ps(op, _mm256_sub_ps(_mm256_mul_ps(f0, d0), min0));
            _mm256_storeu_ps(op.add(8), _mm256_sub_ps(_mm256_mul_ps(f1, d0), min0));
            _mm256_storeu_ps(op.add(16), _mm256_sub_ps(_mm256_mul_ps(f2, d0), min0));
            _mm256_storeu_ps(op.add(24), _mm256_sub_ps(_mm256_mul_ps(f3, d0), min0));

            let g0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi01));
            let g1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi01)));
            let g2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi23));
            let g3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi23)));

            _mm256_storeu_ps(op.add(32), _mm256_sub_ps(_mm256_mul_ps(g0, d1), min1));
            _mm256_storeu_ps(op.add(40), _mm256_sub_ps(_mm256_mul_ps(g1, d1), min1));
            _mm256_storeu_ps(op.add(48), _mm256_sub_ps(_mm256_mul_ps(g2, d1), min1));
            _mm256_storeu_ps(op.add(56), _mm256_sub_ps(_mm256_mul_ps(g3, d1), min1));

            is += 2;
        }
    }
}

/// Dequantizes a `Q4_K` row (`cols` elements, 144 bytes per 256-element block) into `out`.
pub fn dequantize_q4_k_row_to_f32(row_bytes: &[u8], cols: usize, out: &mut [f32]) {
    if cols == 0 {
        return;
    }
    assert!(
        out.len() >= cols,
        "dequantize_q4_k_row_to_f32 out {} < cols {}",
        out.len(),
        cols
    );
    let total_blocks = cols.div_ceil(256);
    let req_bytes = total_blocks.checked_mul(144).expect("cols overflow");
    assert!(
        row_bytes.len() >= req_bytes,
        "dequantize_q4_k_row_to_f32 row_bytes {} < required {}",
        row_bytes.len(),
        req_bytes
    );

    let n_blocks = cols / 256;
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && has_f16c() {
            // SAFETY: Bounds validated above (`total_blocks * 144` bytes, `cols` floats) and AVX2+F16C verified.
            unsafe {
                dequantize_q4_k_row_avx2_f16c(row_bytes.as_ptr(), out.as_mut_ptr(), cols);
            }
            return;
        }
    }
    for b in 0..n_blocks {
        let bp = &row_bytes[b * 144..(b + 1) * 144];
        let d_u16 = u16::from_le_bytes([bp[0], bp[1]]);
        let dmin_u16 = u16::from_le_bytes([bp[2], bp[3]]);
        let scales: &[u8; 12] = bp[4..16].try_into().unwrap();
        let qs: &[u8; 128] = bp[16..144].try_into().unwrap();
        dequantize_q4_k_fields_scalar(d_u16, dmin_u16, scales, qs, &mut out[b * 256..(b + 1) * 256]);
    }
    let rem = cols % 256;
    if rem > 0 {
        let bp = &row_bytes[n_blocks * 144..(n_blocks + 1) * 144];
        let d_u16 = u16::from_le_bytes([bp[0], bp[1]]);
        let dmin_u16 = u16::from_le_bytes([bp[2], bp[3]]);
        let scales: &[u8; 12] = bp[4..16].try_into().unwrap();
        let qs: &[u8; 128] = bp[16..144].try_into().unwrap();
        let mut temp = [0.0f32; 256];
        dequantize_q4_k_fields_scalar(d_u16, dmin_u16, scales, qs, &mut temp);
        out[n_blocks * 256..cols].copy_from_slice(&temp[..rem]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
// SAFETY: Caller guarantees AVX2+F16C, `row_ptr` readable for `cols.div_ceil(256) * 144` bytes, `out_ptr` writable for `cols` floats.
unsafe fn dequantize_q4_k_row_avx2_f16c(row_ptr: *const u8, out_ptr: *mut f32, cols: usize) {
    // SAFETY: Caller guarantees bounds and AVX2+F16C.
    unsafe {
        let n_blocks = cols / 256;
        for b in 0..n_blocks {
            let bp = row_ptr.add(b * 144);
            let d_u16 = u16::from_le_bytes([*bp, *bp.add(1)]);
            let dmin_u16 = u16::from_le_bytes([*bp.add(2), *bp.add(3)]);
            dequantize_q4_k_block_avx2_f16c(
                d_u16,
                dmin_u16,
                bp.add(4),
                bp.add(16),
                out_ptr.add(b * 256),
            );
        }
        let rem = cols % 256;
        if rem > 0 {
            let bp = row_ptr.add(n_blocks * 144);
            let d_u16 = u16::from_le_bytes([*bp, *bp.add(1)]);
            let dmin_u16 = u16::from_le_bytes([*bp.add(2), *bp.add(3)]);
            let mut temp = [0.0f32; 256];
            dequantize_q4_k_block_avx2_f16c(
                d_u16,
                dmin_u16,
                bp.add(4),
                bp.add(16),
                temp.as_mut_ptr(),
            );
            std::ptr::copy_nonoverlapping(temp.as_ptr(), out_ptr.add(n_blocks * 256), rem);
        }
    }
}

/// Dequantizes a single 256-element `Q6_K` block from unpacked field references into `out[0..256]`.
pub fn dequantize_q6_k_fields(
    d_u16: u16,
    ql: &[u8; 128],
    qh: &[u8; 64],
    scales: &[i8; 16],
    out: &mut [f32],
) {
    let out = &mut out[..256];
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && has_f16c() {
            // SAFETY: `ql` is 128 bytes, `qh` is 64 bytes, `scales` is 16 bytes, `out` is 256 floats, and AVX2+F16C verified.
            unsafe {
                dequantize_q6_k_block_avx2_f16c(
                    d_u16,
                    ql.as_ptr(),
                    qh.as_ptr(),
                    scales.as_ptr(),
                    out.as_mut_ptr(),
                );
            }
            return;
        }
    }
    dequantize_q6_k_fields_scalar(d_u16, ql, qh, scales, out);
}

#[inline]
fn dequantize_q6_k_fields_scalar(
    d_u16: u16,
    ql: &[u8; 128],
    qh: &[u8; 64],
    scales: &[i8; 16],
    out: &mut [f32],
) {
    let d = f16_to_f32(d_u16);
    for n in 0..2 {
        let ql_offset = n * 64;
        let qh_offset = n * 32;
        let sc_offset = n * 8;
        let out_offset = n * 128;

        for l in 0..32 {
            let is = l / 16;
            let ql_val0 = ql[ql_offset + l];
            let ql_val1 = ql[ql_offset + 32 + l];
            let qh_val = qh[qh_offset + l];

            let q1 = ((ql_val0 & 0x0F) | ((qh_val & 3) << 4)) as i8 - 32;
            let q2 = ((ql_val1 & 0x0F) | (((qh_val >> 2) & 3) << 4)) as i8 - 32;
            let q3 = ((ql_val0 >> 4) | (((qh_val >> 4) & 3) << 4)) as i8 - 32;
            let q4 = ((ql_val1 >> 4) | (((qh_val >> 6) & 3) << 4)) as i8 - 32;

            let sc1 = scales[sc_offset + is] as f32;
            let sc2 = scales[sc_offset + is + 2] as f32;
            let sc3 = scales[sc_offset + is + 4] as f32;
            let sc4 = scales[sc_offset + is + 6] as f32;

            out[out_offset + l] = d * sc1 * (q1 as f32);
            out[out_offset + l + 32] = d * sc2 * (q2 as f32);
            out[out_offset + l + 64] = d * sc3 * (q3 as f32);
            out[out_offset + l + 96] = d * sc4 * (q4 as f32);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[inline]
// SAFETY: Caller guarantees AVX2+F16C, `q16` holds 16 signed bytes, `out_ptr` writable for 16 floats.
unsafe fn store_q6_16_scaled(q16: __m128i, scale: __m256, out_ptr: *mut f32) {
    // SAFETY: Caller guarantees bounds and AVX2+F16C.
    unsafe {
        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q16));
        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(q16)));
        _mm256_storeu_ps(out_ptr, _mm256_mul_ps(scale, f0));
        _mm256_storeu_ps(out_ptr.add(8), _mm256_mul_ps(scale, f1));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
// SAFETY: Caller guarantees AVX2+F16C, `ql_ptr` readable for 128B, `qh_ptr` for 64B, `scales_ptr` for 16B, `out_ptr` writable for 256 floats.
unsafe fn dequantize_q6_k_block_avx2_f16c(
    d_u16: u16,
    ql_ptr: *const u8,
    qh_ptr: *const u8,
    scales_ptr: *const i8,
    out_ptr: *mut f32,
) {
    // SAFETY: Caller guarantees bounds and AVX2+F16C. Evaluation order `(d * sc) * q` preserves 0-ULP scalar equivalence.
    unsafe {
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_u16 as i32)));
        let m_0f = _mm_set1_epi8(0x0F);
        let m_30 = _mm_set1_epi8(0x30);
        let bias_32 = _mm_set1_epi8(32);

        for n in 0..2 {
            let ql_offset = n * 64;
            let qh_offset = n * 32;
            let sc_offset = n * 8;
            let out_offset = n * 128;

            for is in 0..2 {
                let l_base = is * 16;
                let ql0 = _mm_loadu_si128(ql_ptr.add(ql_offset + l_base) as *const __m128i);
                let ql1 = _mm_loadu_si128(ql_ptr.add(ql_offset + 32 + l_base) as *const __m128i);
                let qh_v = _mm_loadu_si128(qh_ptr.add(qh_offset + l_base) as *const __m128i);

                let h1 = _mm_and_si128(_mm_slli_epi16(qh_v, 4), m_30);
                let h2 = _mm_and_si128(_mm_slli_epi16(qh_v, 2), m_30);
                let h3 = _mm_and_si128(qh_v, m_30);
                let h4 = _mm_and_si128(_mm_srli_epi16(qh_v, 2), m_30);

                let q1 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql0, m_0f), h1), bias_32);
                let q2 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql1, m_0f), h2), bias_32);
                let q3 = _mm_sub_epi8(
                    _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), m_0f), h3),
                    bias_32,
                );
                let q4 = _mm_sub_epi8(
                    _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), m_0f), h4),
                    bias_32,
                );

                let ds1 = _mm256_set1_ps(d * (*scales_ptr.add(sc_offset + is) as f32));
                let ds2 = _mm256_set1_ps(d * (*scales_ptr.add(sc_offset + is + 2) as f32));
                let ds3 = _mm256_set1_ps(d * (*scales_ptr.add(sc_offset + is + 4) as f32));
                let ds4 = _mm256_set1_ps(d * (*scales_ptr.add(sc_offset + is + 6) as f32));

                let op = out_ptr.add(out_offset + l_base);
                store_q6_16_scaled(q1, ds1, op);
                store_q6_16_scaled(q2, ds2, op.add(32));
                store_q6_16_scaled(q3, ds3, op.add(64));
                store_q6_16_scaled(q4, ds4, op.add(96));
            }
        }
    }
}

/// Dequantizes a `Q6_K` row (`cols` elements, 210 bytes per 256-element block) into `out`.
pub fn dequantize_q6_k_row_to_f32(row_bytes: &[u8], cols: usize, out: &mut [f32]) {
    if cols == 0 {
        return;
    }
    assert!(
        out.len() >= cols,
        "dequantize_q6_k_row_to_f32 out {} < cols {}",
        out.len(),
        cols
    );
    let total_blocks = cols.div_ceil(256);
    let req_bytes = total_blocks.checked_mul(210).expect("cols overflow");
    assert!(
        row_bytes.len() >= req_bytes,
        "dequantize_q6_k_row_to_f32 row_bytes {} < required {}",
        row_bytes.len(),
        req_bytes
    );

    let n_blocks = cols / 256;
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && has_f16c() {
            // SAFETY: Bounds validated above (`total_blocks * 210` bytes, `cols` floats) and AVX2+F16C verified.
            unsafe {
                dequantize_q6_k_row_avx2_f16c(row_bytes.as_ptr(), out.as_mut_ptr(), cols);
            }
            return;
        }
    }
    for b in 0..n_blocks {
        let bp = &row_bytes[b * 210..(b + 1) * 210];
        let ql: &[u8; 128] = bp[0..128].try_into().unwrap();
        let qh: &[u8; 64] = bp[128..192].try_into().unwrap();
        let mut scales = [0i8; 16];
        for (dst, &src) in scales.iter_mut().zip(&bp[192..208]) {
            *dst = src as i8;
        }
        let d_u16 = u16::from_le_bytes([bp[208], bp[209]]);
        dequantize_q6_k_fields_scalar(d_u16, ql, qh, &scales, &mut out[b * 256..(b + 1) * 256]);
    }
    let rem = cols % 256;
    if rem > 0 {
        let bp = &row_bytes[n_blocks * 210..(n_blocks + 1) * 210];
        let ql: &[u8; 128] = bp[0..128].try_into().unwrap();
        let qh: &[u8; 64] = bp[128..192].try_into().unwrap();
        let mut scales = [0i8; 16];
        for (dst, &src) in scales.iter_mut().zip(&bp[192..208]) {
            *dst = src as i8;
        }
        let d_u16 = u16::from_le_bytes([bp[208], bp[209]]);
        let mut temp = [0.0f32; 256];
        dequantize_q6_k_fields_scalar(d_u16, ql, qh, &scales, &mut temp);
        out[n_blocks * 256..cols].copy_from_slice(&temp[..rem]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
// SAFETY: Caller guarantees AVX2+F16C, `row_ptr` readable for `cols.div_ceil(256) * 210` bytes, `out_ptr` writable for `cols` floats.
unsafe fn dequantize_q6_k_row_avx2_f16c(row_ptr: *const u8, out_ptr: *mut f32, cols: usize) {
    // SAFETY: Caller guarantees bounds and AVX2+F16C.
    unsafe {
        let n_blocks = cols / 256;
        for b in 0..n_blocks {
            let bp = row_ptr.add(b * 210);
            let d_u16 = u16::from_le_bytes([*bp.add(208), *bp.add(209)]);
            dequantize_q6_k_block_avx2_f16c(
                d_u16,
                bp,
                bp.add(128),
                bp.add(192) as *const i8,
                out_ptr.add(b * 256),
            );
        }
        let rem = cols % 256;
        if rem > 0 {
            let bp = row_ptr.add(n_blocks * 210);
            let d_u16 = u16::from_le_bytes([*bp.add(208), *bp.add(209)]);
            let mut temp = [0.0f32; 256];
            dequantize_q6_k_block_avx2_f16c(
                d_u16,
                bp,
                bp.add(128),
                bp.add(192) as *const i8,
                temp.as_mut_ptr(),
            );
            std::ptr::copy_nonoverlapping(temp.as_ptr(), out_ptr.add(n_blocks * 256), rem);
        }
    }
}

// Requantization & Amax Helpers

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[inline]
// SAFETY: Caller guarantees AVX2+F16C.
unsafe fn hmax_ps_avx2(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let m128 = _mm_max_ps(lo, hi);
    let shuf = _mm_movehl_ps(m128, m128);
    let m64 = _mm_max_ps(m128, shuf);
    let shuf2 = _mm_shuffle_ps(m64, m64, 1);
    _mm_cvtss_f32(_mm_max_ss(m64, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[inline]
// SAFETY: Caller guarantees AVX2+F16C and `|y|` bounded or finite. Matches `y.round().clamp(-127.0, 127.0)` as `i8`.
unsafe fn round_clamp_127_i8_avx2(
    v0: __m256,
    v1: __m256,
    v2: __m256,
    v3: __m256,
    vid: __m256,
    sign_mask: __m256,
    half_pred: __m256,
    vmin: __m256,
    vmax: __m256,
) -> (__m128i, __m128i) {
    let s0 = _mm256_mul_ps(v0, vid);
    let s1 = _mm256_mul_ps(v1, vid);
    let s2 = _mm256_mul_ps(v2, vid);
    let s3 = _mm256_mul_ps(v3, vid);
    let s0 = _mm256_and_ps(s0, _mm256_cmp_ps::<_CMP_ORD_Q>(s0, s0));
    let s1 = _mm256_and_ps(s1, _mm256_cmp_ps::<_CMP_ORD_Q>(s1, s1));
    let s2 = _mm256_and_ps(s2, _mm256_cmp_ps::<_CMP_ORD_Q>(s2, s2));
    let s3 = _mm256_and_ps(s3, _mm256_cmp_ps::<_CMP_ORD_Q>(s3, s3));
    let y0 = _mm256_min_ps(_mm256_max_ps(s0, vmin), vmax);
    let y1 = _mm256_min_ps(_mm256_max_ps(s1, vmin), vmax);
    let y2 = _mm256_min_ps(_mm256_max_ps(s2, vmin), vmax);
    let y3 = _mm256_min_ps(_mm256_max_ps(s3, vmin), vmax);

    let r0 = _mm256_add_ps(y0, _mm256_or_ps(_mm256_and_ps(y0, sign_mask), half_pred));
    let r1 = _mm256_add_ps(y1, _mm256_or_ps(_mm256_and_ps(y1, sign_mask), half_pred));
    let r2 = _mm256_add_ps(y2, _mm256_or_ps(_mm256_and_ps(y2, sign_mask), half_pred));
    let r3 = _mm256_add_ps(y3, _mm256_or_ps(_mm256_and_ps(y3, sign_mask), half_pred));

    let i0 = _mm256_cvttps_epi32(r0);
    let i1 = _mm256_cvttps_epi32(r1);
    let i2 = _mm256_cvttps_epi32(r2);
    let i3 = _mm256_cvttps_epi32(r3);

    let p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
    let p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
    let p2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
    let p3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));

    (_mm_packs_epi16(p0, p1), _mm_packs_epi16(p2, p3))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[inline]
// SAFETY: Caller guarantees AVX2+F16C, `src_ptr` readable for 64 bytes, `dst_qs_ptr` writable for 32 bytes.
// Returns the quantized `f16` scale bits (`0` if the block was zero/non-finite).
unsafe fn quantize_f16_block32_core(
    src_ptr: *const u8,
    dst_qs_ptr: *mut u8,
    xor_mask: __m128i,
    sign_mask: __m256,
    half_pred: __m256,
    vmin: __m256,
    vmax: __m256,
) -> u16 {
    // SAFETY: Caller guarantees 64 readable source bytes, 32 writable destination bytes, and AVX2+F16C.
    unsafe {
        let v0 = _mm256_cvtph_ps(_mm_loadu_si128(src_ptr as *const __m128i));
        let v1 = _mm256_cvtph_ps(_mm_loadu_si128(src_ptr.add(16) as *const __m128i));
        let v2 = _mm256_cvtph_ps(_mm_loadu_si128(src_ptr.add(32) as *const __m128i));
        let v3 = _mm256_cvtph_ps(_mm_loadu_si128(src_ptr.add(48) as *const __m128i));

        let unord = _mm256_or_ps(
            _mm256_or_ps(
                _mm256_cmp_ps::<_CMP_UNORD_Q>(v0, v0),
                _mm256_cmp_ps::<_CMP_UNORD_Q>(v1, v1),
            ),
            _mm256_or_ps(
                _mm256_cmp_ps::<_CMP_UNORD_Q>(v2, v2),
                _mm256_cmp_ps::<_CMP_UNORD_Q>(v3, v3),
            ),
        );
        let a0 = _mm256_andnot_ps(sign_mask, v0);
        let a1 = _mm256_andnot_ps(sign_mask, v1);
        let a2 = _mm256_andnot_ps(sign_mask, v2);
        let a3 = _mm256_andnot_ps(sign_mask, v3);
        let max_all = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
        let amax = hmax_ps_avx2(max_all);

        if _mm256_movemask_ps(unord) != 0 || amax == 0.0f32 || !amax.is_finite() {
            let zero_or_bias = xor_mask;
            _mm_storeu_si128(dst_qs_ptr as *mut __m128i, zero_or_bias);
            _mm_storeu_si128(dst_qs_ptr.add(16) as *mut __m128i, zero_or_bias);
            return 0;
        }

        let d = amax / 127.0f32;
        let id = 1.0f32 / d;
        let d_bits = f32_to_f16(d);
        let vid = _mm256_set1_ps(id);
        let (q01, q23) = round_clamp_127_i8_avx2(v0, v1, v2, v3, vid, sign_mask, half_pred, vmin, vmax);
        _mm_storeu_si128(dst_qs_ptr as *mut __m128i, _mm_xor_si128(q01, xor_mask));
        _mm_storeu_si128(dst_qs_ptr.add(16) as *mut __m128i, _mm_xor_si128(q23, xor_mask));
        d_bits
    }
}

/// Quantizes one 32-element `f16` block (`[u16; 32]`) into canonical 34-byte `Q8_0`.
#[inline]
pub fn quantize_f16_u16_block_to_q8_0(src_u16: &[u16; 32], dst34: &mut [u8; 34]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && has_f16c() {
            // SAFETY: `src_u16` is 64 bytes on LE x86_64, `dst34` is 34 bytes, and AVX2+F16C verified.
            unsafe {
                quantize_f16_block_q8_0_avx2_f16c(src_u16.as_ptr() as *const u8, dst34.as_mut_ptr());
            }
            return;
        }
    }
    quantize_f16_u16_block_to_q8_0_scalar(src_u16, dst34);
}

#[inline]
fn quantize_f16_u16_block_to_q8_0_scalar(src_u16: &[u16; 32], dst34: &mut [u8; 34]) {
    let mut amax = 0.0f32;
    let mut has_non_finite = false;
    let mut vals = [0.0f32; 32];
    for (i, &h) in src_u16.iter().enumerate() {
        let v = f16_to_f32(h);
        vals[i] = v;
        if !v.is_finite() {
            has_non_finite = true;
        }
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0f32 || !amax.is_finite() || has_non_finite {
        *dst34 = [0u8; 34];
        return;
    }
    let d = amax / 127.0f32;
    let id = 1.0f32 / d;
    let d_bits = f32_to_f16(d);
    dst34[0] = (d_bits & 0xFF) as u8;
    dst34[1] = (d_bits >> 8) as u8;
    for i in 0..32 {
        let q = (vals[i] * id).round().clamp(-127.0f32, 127.0f32) as i8;
        dst34[2 + i] = q as u8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
// SAFETY: Caller guarantees AVX2+F16C, `src_ptr` readable for 64 bytes, `dst34_ptr` writable for 34 bytes.
unsafe fn quantize_f16_block_q8_0_avx2_f16c(src_ptr: *const u8, dst34_ptr: *mut u8) {
    // SAFETY: Caller guarantees bounds and AVX2+F16C.
    unsafe {
        let sign_mask = _mm256_set1_ps(-0.0);
        let half_pred = _mm256_set1_ps(f32::from_bits(0x3eff_ffff));
        let vmin = _mm256_set1_ps(-127.0f32);
        let vmax = _mm256_set1_ps(127.0f32);
        let d_bits = quantize_f16_block32_core(
            src_ptr,
            dst34_ptr.add(2),
            _mm_setzero_si128(),
            sign_mask,
            half_pred,
            vmin,
            vmax,
        );
        *dst34_ptr = (d_bits & 0xFF) as u8;
        *dst34_ptr.add(1) = (d_bits >> 8) as u8;
    }
}

/// Requantizes one `f16` row (`n_blocks * 64` bytes) into `Q8_0` (`n_blocks * 34` bytes).
pub fn requant_f16_row_to_q8_0(src: &[u8], dst: &mut [u8], n_blocks: usize) {
    let req_src = n_blocks.checked_mul(64).expect("n_blocks overflow");
    let req_dst = n_blocks.checked_mul(34).expect("n_blocks overflow");
    assert!(src.len() >= req_src);
    assert!(dst.len() >= req_dst);
    if n_blocks == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && has_f16c() {
            // SAFETY: Bounds validated above and AVX2+F16C verified.
            unsafe {
                requant_f16_row_to_q8_0_avx2_f16c(src.as_ptr(), dst.as_mut_ptr(), n_blocks);
            }
            return;
        }
    }
    let mut src_u16 = [0u16; 32];
    let mut dst34 = [0u8; 34];
    for blk in 0..n_blocks {
        let s = &src[blk * 64..(blk + 1) * 64];
        for e in 0..32 {
            src_u16[e] = u16::from_le_bytes([s[e * 2], s[e * 2 + 1]]);
        }
        quantize_f16_u16_block_to_q8_0_scalar(&src_u16, &mut dst34);
        dst[blk * 34..(blk + 1) * 34].copy_from_slice(&dst34);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
// SAFETY: Caller guarantees AVX2+F16C, `src_ptr` readable for `n_blocks * 64` bytes, `dst_ptr` writable for `n_blocks * 34` bytes.
unsafe fn requant_f16_row_to_q8_0_avx2_f16c(src_ptr: *const u8, dst_ptr: *mut u8, n_blocks: usize) {
    // SAFETY: Caller guarantees bounds and AVX2+F16C.
    unsafe {
        let xor_zero = _mm_setzero_si128();
        let sign_mask = _mm256_set1_ps(-0.0);
        let half_pred = _mm256_set1_ps(f32::from_bits(0x3eff_ffff));
        let vmin = _mm256_set1_ps(-127.0f32);
        let vmax = _mm256_set1_ps(127.0f32);

        for blk in 0..n_blocks {
            let sp = src_ptr.add(blk * 64);
            let dp = dst_ptr.add(blk * 34);
            let d_bits = quantize_f16_block32_core(
                sp,
                dp.add(2),
                xor_zero,
                sign_mask,
                half_pred,
                vmin,
                vmax,
            );
            *dp = (d_bits & 0xFF) as u8;
            *dp.add(1) = (d_bits >> 8) as u8;
        }
    }
}

/// Requantizes one 4-row `f16` tetrad (`4 * n_blocks * 64` bytes) into a `Blockq8` panel tetrad
/// (`n_blocks * 128` bytes of `u8+128`) and scale tetrad (`n_blocks * 8` bytes of `f16` scales).
pub fn requant_f16_tetrad_to_blockq8(
    src_tetrad: &[u8],
    n_blocks: usize,
    panel_tetrad: &mut [u8],
    scales_tetrad: &mut [u8],
) {
    let row_f16_bytes = n_blocks.checked_mul(64).expect("n_blocks overflow");
    let req_src = row_f16_bytes.checked_mul(4).expect("n_blocks overflow");
    let req_panel = n_blocks.checked_mul(128).expect("n_blocks overflow");
    let req_scales = n_blocks.checked_mul(8).expect("n_blocks overflow");
    assert!(src_tetrad.len() >= req_src);
    assert!(panel_tetrad.len() >= req_panel);
    assert!(scales_tetrad.len() >= req_scales);
    if n_blocks == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && has_f16c() {
            // SAFETY: Bounds validated above and AVX2+F16C verified.
            unsafe {
                requant_f16_tetrad_to_blockq8_avx2_f16c(
                    src_tetrad.as_ptr(),
                    n_blocks,
                    panel_tetrad.as_mut_ptr(),
                    scales_tetrad.as_mut_ptr(),
                );
            }
            return;
        }
    }
    let mut src_u16 = [0u16; 32];
    let mut dst34 = [0u8; 34];
    for lane in 0..4 {
        let src = &src_tetrad[lane * row_f16_bytes..(lane + 1) * row_f16_bytes];
        for blk in 0..n_blocks {
            let s = &src[blk * 64..(blk + 1) * 64];
            for e in 0..32 {
                src_u16[e] = u16::from_le_bytes([s[e * 2], s[e * 2 + 1]]);
            }
            quantize_f16_u16_block_to_q8_0_scalar(&src_u16, &mut dst34);
            let p_off = blk * 128 + lane * 32;
            let s_off = blk * 8 + lane * 2;
            scales_tetrad[s_off] = dst34[0];
            scales_tetrad[s_off + 1] = dst34[1];
            for k in 0..32 {
                panel_tetrad[p_off + k] = dst34[2 + k] ^ 0x80;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
// SAFETY: Caller guarantees AVX2+F16C and valid tetrad slice lengths.
unsafe fn requant_f16_tetrad_to_blockq8_avx2_f16c(
    src_tetrad_ptr: *const u8,
    n_blocks: usize,
    panel_tetrad_ptr: *mut u8,
    scales_tetrad_ptr: *mut u8,
) {
    // SAFETY: Caller guarantees bounds and AVX2+F16C.
    unsafe {
        let xor_80 = _mm_set1_epi8(-128i8);
        let sign_mask = _mm256_set1_ps(-0.0);
        let half_pred = _mm256_set1_ps(f32::from_bits(0x3eff_ffff));
        let vmin = _mm256_set1_ps(-127.0f32);
        let vmax = _mm256_set1_ps(127.0f32);
        let row_f16_bytes = n_blocks * 64;

        for lane in 0..4 {
            let row_src = src_tetrad_ptr.add(lane * row_f16_bytes);
            for blk in 0..n_blocks {
                let sp = row_src.add(blk * 64);
                let p_dst = panel_tetrad_ptr.add(blk * 128 + lane * 32);
                let s_dst = scales_tetrad_ptr.add(blk * 8 + lane * 2);
                let d_bits = quantize_f16_block32_core(
                    sp,
                    p_dst,
                    xor_80,
                    sign_mask,
                    half_pred,
                    vmin,
                    vmax,
                );
                *s_dst = (d_bits & 0xFF) as u8;
                *s_dst.add(1) = (d_bits >> 8) as u8;
            }
        }
    }
}

/// Computes the maximum absolute value across a little-endian `f16` byte slice (`len % 64 == 0`).
pub fn amax_f16_bytes(src: &[u8]) -> f32 {
    let n = src.len() / 2;
    if n == 0 {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && has_f16c() && n >= 8 {
            // SAFETY: `src.len() >= n * 2` and AVX2+F16C verified.
            return unsafe { amax_f16_bytes_avx2_f16c(src.as_ptr(), n) };
        }
    }
    let mut amax = 0.0f32;
    for i in 0..n {
        let u = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
        let v = f16_to_f32(u).abs();
        if v > amax {
            amax = v;
        }
    }
    amax
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
// SAFETY: Caller guarantees AVX2+F16C and `src_ptr` readable for `2 * n` bytes.
unsafe fn amax_f16_bytes_avx2_f16c(src_ptr: *const u8, n: usize) -> f32 {
    // SAFETY: Caller guarantees bounds and AVX2+F16C.
    unsafe {
        let sign_mask = _mm256_set1_ps(-0.0);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;

        while i + 32 <= n {
            let v0 = _mm256_cvtph_ps(_mm_loadu_si128(src_ptr.add(i * 2) as *const __m128i));
            let v1 = _mm256_cvtph_ps(_mm_loadu_si128(src_ptr.add((i + 8) * 2) as *const __m128i));
            let v2 = _mm256_cvtph_ps(_mm_loadu_si128(src_ptr.add((i + 16) * 2) as *const __m128i));
            let v3 = _mm256_cvtph_ps(_mm_loadu_si128(src_ptr.add((i + 24) * 2) as *const __m128i));

            let a0 = _mm256_andnot_ps(sign_mask, v0);
            let a1 = _mm256_andnot_ps(sign_mask, v1);
            let a2 = _mm256_andnot_ps(sign_mask, v2);
            let a3 = _mm256_andnot_ps(sign_mask, v3);
            let a0 = _mm256_and_ps(a0, _mm256_cmp_ps::<_CMP_ORD_Q>(a0, a0));
            let a1 = _mm256_and_ps(a1, _mm256_cmp_ps::<_CMP_ORD_Q>(a1, a1));
            let a2 = _mm256_and_ps(a2, _mm256_cmp_ps::<_CMP_ORD_Q>(a2, a2));
            let a3 = _mm256_and_ps(a3, _mm256_cmp_ps::<_CMP_ORD_Q>(a3, a3));

            acc0 = _mm256_max_ps(acc0, a0);
            acc1 = _mm256_max_ps(acc1, a1);
            acc2 = _mm256_max_ps(acc2, a2);
            acc3 = _mm256_max_ps(acc3, a3);
            i += 32;
        }
        while i + 8 <= n {
            let v0 = _mm256_cvtph_ps(_mm_loadu_si128(src_ptr.add(i * 2) as *const __m128i));
            let a0 = _mm256_andnot_ps(sign_mask, v0);
            let a0 = _mm256_and_ps(a0, _mm256_cmp_ps::<_CMP_ORD_Q>(a0, a0));
            acc0 = _mm256_max_ps(acc0, a0);
            i += 8;
        }
        let max_all = _mm256_max_ps(_mm256_max_ps(acc0, acc1), _mm256_max_ps(acc2, acc3));
        let mut amax = hmax_ps_avx2(max_all);
        while i < n {
            let h = u16::from_le_bytes([*src_ptr.add(i * 2), *src_ptr.add(i * 2 + 1)]);
            let v = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32))).abs();
            if v > amax {
                amax = v;
            }
            i += 1;
        }
        amax
    }
}

/// Requantizes one `f16` row (`n_blocks * 64` bytes) with inverse row scale `idr` into one lane
/// of a `Rowq8` tetrad panel (`panel_tetrad[b * 128 + lane * 32 .. +32]`), biased by `+128`.
pub fn requant_f16_row_to_rowq8_panel_lane(
    src: &[u8],
    n_blocks: usize,
    idr: f32,
    panel_tetrad: &mut [u8],
    lane: usize,
) {
    assert!(lane < 4);
    let req_src = n_blocks.checked_mul(64).expect("n_blocks overflow");
    let req_panel = n_blocks.checked_mul(128).expect("n_blocks overflow");
    assert!(src.len() >= req_src);
    assert!(panel_tetrad.len() >= req_panel);
    if n_blocks == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && has_f16c() {
            // SAFETY: Bounds validated above and AVX2+F16C verified.
            unsafe {
                requant_f16_row_to_rowq8_panel_lane_avx2_f16c(
                    src.as_ptr(),
                    n_blocks,
                    idr,
                    panel_tetrad.as_mut_ptr(),
                    lane,
                );
            }
            return;
        }
    }
    let mut blk32 = [0u8; 32];
    for b in 0..n_blocks {
        let s = &src[b * 64..(b + 1) * 64];
        for e in 0..32 {
            let u = u16::from_le_bytes([s[e * 2], s[e * 2 + 1]]);
            let v = f16_to_f32(u);
            let qi = (v * idr).round() as i32;
            blk32[e] = (qi.clamp(-127, 127) + 128) as u8;
        }
        let dst_off = b * 128 + lane * 32;
        panel_tetrad[dst_off..dst_off + 32].copy_from_slice(&blk32);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
// SAFETY: Caller guarantees AVX2+F16C and valid `src_ptr` / `panel_tetrad_ptr` bounds.
unsafe fn requant_f16_row_to_rowq8_panel_lane_avx2_f16c(
    src_ptr: *const u8,
    n_blocks: usize,
    idr: f32,
    panel_tetrad_ptr: *mut u8,
    lane: usize,
) {
    // SAFETY: Caller guarantees bounds and AVX2+F16C.
    unsafe {
        let vid = _mm256_set1_ps(idr);
        let sign_mask = _mm256_set1_ps(-0.0);
        let half_pred = _mm256_set1_ps(f32::from_bits(0x3eff_ffff));
        let vmin = _mm256_set1_ps(-127.0f32);
        let vmax = _mm256_set1_ps(127.0f32);
        let xor_80 = _mm_set1_epi8(-128i8);

        for b in 0..n_blocks {
            let sp = src_ptr.add(b * 64);
            let v0 = _mm256_cvtph_ps(_mm_loadu_si128(sp as *const __m128i));
            let v1 = _mm256_cvtph_ps(_mm_loadu_si128(sp.add(16) as *const __m128i));
            let v2 = _mm256_cvtph_ps(_mm_loadu_si128(sp.add(32) as *const __m128i));
            let v3 = _mm256_cvtph_ps(_mm_loadu_si128(sp.add(48) as *const __m128i));

            let (q01, q23) = round_clamp_127_i8_avx2(v0, v1, v2, v3, vid, sign_mask, half_pred, vmin, vmax);
            let dp = panel_tetrad_ptr.add(b * 128 + lane * 32);
            _mm_storeu_si128(dp as *mut __m128i, _mm_xor_si128(q01, xor_80));
            _mm_storeu_si128(dp.add(16) as *mut __m128i, _mm_xor_si128(q23, xor_80));
        }
    }
}

/// Computes `amax` across a `Q8_0` row (`n_blocks * 34` bytes).
pub fn amax_q8_0_row(row_in: &[u8], n_blocks: usize) -> f32 {
    let req_bytes = n_blocks.checked_mul(34).expect("n_blocks overflow");
    assert!(row_in.len() >= req_bytes);
    if n_blocks == 0 {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && has_f16c() {
            // SAFETY: Bounds validated above and AVX2+F16C verified.
            return unsafe { amax_q8_0_row_avx2_f16c(row_in.as_ptr(), n_blocks) };
        }
    }
    let mut amax_row = 0.0f32;
    for b in 0..n_blocks {
        let blk = &row_in[b * 34..(b + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for &q in &blk[2..34] {
            let w = (d * q as i8 as f32).abs();
            if w > amax_row {
                amax_row = w;
            }
        }
    }
    amax_row
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[inline]
// SAFETY: Caller guarantees AVX2+F16C and `qs_ptr` readable for 32 bytes.
unsafe fn block_q8_0_amax_vec(qs_ptr: *const u8, vd: __m256, sign_mask: __m256) -> __m256 {
    // SAFETY: Caller guarantees bounds and AVX2+F16C.
    unsafe {
        let v01 = _mm_loadu_si128(qs_ptr as *const __m128i);
        let v23 = _mm_loadu_si128(qs_ptr.add(16) as *const __m128i);

        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v01));
        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v01)));
        let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v23));
        let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v23)));

        let a0 = _mm256_andnot_ps(sign_mask, _mm256_mul_ps(f0, vd));
        let a1 = _mm256_andnot_ps(sign_mask, _mm256_mul_ps(f1, vd));
        let a2 = _mm256_andnot_ps(sign_mask, _mm256_mul_ps(f2, vd));
        let a3 = _mm256_andnot_ps(sign_mask, _mm256_mul_ps(f3, vd));
        let a0 = _mm256_and_ps(a0, _mm256_cmp_ps::<_CMP_ORD_Q>(a0, a0));
        let a1 = _mm256_and_ps(a1, _mm256_cmp_ps::<_CMP_ORD_Q>(a1, a1));
        let a2 = _mm256_and_ps(a2, _mm256_cmp_ps::<_CMP_ORD_Q>(a2, a2));
        let a3 = _mm256_and_ps(a3, _mm256_cmp_ps::<_CMP_ORD_Q>(a3, a3));
        _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
// SAFETY: Caller guarantees AVX2+F16C and `row_ptr` readable for `n_blocks * 34` bytes.
unsafe fn amax_q8_0_row_avx2_f16c(row_ptr: *const u8, n_blocks: usize) -> f32 {
    // SAFETY: Caller guarantees bounds and AVX2+F16C.
    unsafe {
        let sign_mask = _mm256_set1_ps(-0.0);
        let mut acc = _mm256_setzero_ps();
        let mut b = 0usize;

        while b + 8 <= n_blocks {
            let bp = row_ptr.add(b * 34);
            let s0 = u16::from_le_bytes([*bp, *bp.add(1)]) as u64;
            let s1 = u16::from_le_bytes([*bp.add(34), *bp.add(35)]) as u64;
            let s2 = u16::from_le_bytes([*bp.add(68), *bp.add(69)]) as u64;
            let s3 = u16::from_le_bytes([*bp.add(102), *bp.add(103)]) as u64;
            let lo64 = s0 | (s1 << 16) | (s2 << 32) | (s3 << 48);

            let s4 = u16::from_le_bytes([*bp.add(136), *bp.add(137)]) as u64;
            let s5 = u16::from_le_bytes([*bp.add(170), *bp.add(171)]) as u64;
            let s6 = u16::from_le_bytes([*bp.add(204), *bp.add(205)]) as u64;
            let s7 = u16::from_le_bytes([*bp.add(238), *bp.add(239)]) as u64;
            let hi64 = s4 | (s5 << 16) | (s6 << 32) | (s7 << 48);

            let vd8 = _mm256_cvtph_ps(_mm_set_epi64x(hi64 as i64, lo64 as i64));
            let vd_lo = _mm256_permute2f128_ps(vd8, vd8, 0x00);
            let vd_hi = _mm256_permute2f128_ps(vd8, vd8, 0x11);

            let m0 = block_q8_0_amax_vec(bp.add(2), _mm256_permute_ps(vd_lo, 0x00), sign_mask);
            let m1 = block_q8_0_amax_vec(bp.add(36), _mm256_permute_ps(vd_lo, 0x55), sign_mask);
            let m2 = block_q8_0_amax_vec(bp.add(70), _mm256_permute_ps(vd_lo, 0xAA), sign_mask);
            let m3 = block_q8_0_amax_vec(bp.add(104), _mm256_permute_ps(vd_lo, 0xFF), sign_mask);
            let m4 = block_q8_0_amax_vec(bp.add(138), _mm256_permute_ps(vd_hi, 0x00), sign_mask);
            let m5 = block_q8_0_amax_vec(bp.add(172), _mm256_permute_ps(vd_hi, 0x55), sign_mask);
            let m6 = block_q8_0_amax_vec(bp.add(206), _mm256_permute_ps(vd_hi, 0xAA), sign_mask);
            let m7 = block_q8_0_amax_vec(bp.add(240), _mm256_permute_ps(vd_hi, 0xFF), sign_mask);

            let m03 = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
            let m47 = _mm256_max_ps(_mm256_max_ps(m4, m5), _mm256_max_ps(m6, m7));
            acc = _mm256_max_ps(acc, _mm256_max_ps(m03, m47));
            b += 8;
        }

        while b < n_blocks {
            let bp = row_ptr.add(b * 34);
            let d_u16 = u16::from_le_bytes([*bp, *bp.add(1)]);
            let vd = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(d_u16 as i32)));
            acc = _mm256_max_ps(acc, block_q8_0_amax_vec(bp.add(2), vd, sign_mask));
            b += 1;
        }
        hmax_ps_avx2(acc)
    }
}

/// Requantizes one `Q8_0` row (`n_blocks * 34` bytes) into `u8+128` `Rowq8` format in `row_out`
/// (preserving the 2-byte `f16` scale slots verbatim).
pub fn requant_q8_0_row_with_inv_scale(
    row_in: &[u8],
    row_out: &mut [u8],
    n_blocks: usize,
    idr: f32,
) {
    let row_len = n_blocks.checked_mul(34).expect("n_blocks overflow");
    assert!(row_in.len() >= row_len && row_out.len() >= row_len);
    row_out[..row_len].copy_from_slice(&row_in[..row_len]);
    if n_blocks == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && has_f16c() {
            // SAFETY: Bounds validated above and AVX2+F16C verified.
            unsafe {
                requant_q8_0_row_with_inv_scale_avx2_f16c(
                    row_in.as_ptr(),
                    row_out.as_mut_ptr(),
                    n_blocks,
                    idr,
                );
            }
            return;
        }
    }
    for b in 0..n_blocks {
        let blk = &row_in[b * 34..(b + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for (k, &q) in blk[2..34].iter().enumerate() {
            let v = d * q as i8 as f32;
            let qi = (v * idr).round() as i32;
            row_out[b * 34 + 2 + k] = (qi.clamp(-127, 127) + 128) as u8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[inline]
// SAFETY: Caller guarantees AVX2+F16C, `qs_in` readable for 32 bytes, `qs_out` writable for 32 bytes.
unsafe fn requant_q8_0_block_to_u8128(
    qs_in: *const u8,
    qs_out: *mut u8,
    vd: __m256,
    vid: __m256,
    sign_mask: __m256,
    half_pred: __m256,
    vmin: __m256,
    vmax: __m256,
    xor_80: __m128i,
) {
    // SAFETY: Caller guarantees bounds and AVX2+F16C.
    unsafe {
        let v01 = _mm_loadu_si128(qs_in as *const __m128i);
        let v23 = _mm_loadu_si128(qs_in.add(16) as *const __m128i);

        let f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v01)), vd);
        let f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v01))), vd);
        let f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v23)), vd);
        let f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v23))), vd);

        let (q01, q23) = round_clamp_127_i8_avx2(f0, f1, f2, f3, vid, sign_mask, half_pred, vmin, vmax);
        _mm_storeu_si128(qs_out as *mut __m128i, _mm_xor_si128(q01, xor_80));
        _mm_storeu_si128(qs_out.add(16) as *mut __m128i, _mm_xor_si128(q23, xor_80));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
// SAFETY: Caller guarantees AVX2+F16C and `row_in_ptr` / `row_out_ptr` valid for `n_blocks * 34` bytes.
unsafe fn requant_q8_0_row_with_inv_scale_avx2_f16c(
    row_in_ptr: *const u8,
    row_out_ptr: *mut u8,
    n_blocks: usize,
    idr: f32,
) {
    // SAFETY: Caller guarantees bounds and AVX2+F16C.
    unsafe {
        let vid = _mm256_set1_ps(idr);
        let sign_mask = _mm256_set1_ps(-0.0);
        let half_pred = _mm256_set1_ps(f32::from_bits(0x3eff_ffff));
        let vmin = _mm256_set1_ps(-127.0f32);
        let vmax = _mm256_set1_ps(127.0f32);
        let xor_80 = _mm_set1_epi8(-128i8);

        for b in 0..n_blocks {
            let bp_in = row_in_ptr.add(b * 34);
            let bp_out = row_out_ptr.add(b * 34);
            let d_u16 = u16::from_le_bytes([*bp_in, *bp_in.add(1)]);
            let vd = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(d_u16 as i32)));
            requant_q8_0_block_to_u8128(
                bp_in.add(2),
                bp_out.add(2),
                vd,
                vid,
                sign_mask,
                half_pred,
                vmin,
                vmax,
                xor_80,
            );
        }
    }
}

/// Requantizes one `Q8_0` row (`n_blocks * 34` bytes) directly into one lane of a `Rowq8`
/// tetrad panel (`panel_tetrad[b * 128 + lane * 32 .. +32]`).
pub fn requant_q8_0_row_to_panel_lane(
    row_in: &[u8],
    n_blocks: usize,
    idr: f32,
    panel_tetrad: &mut [u8],
    lane: usize,
) {
    assert!(lane < 4);
    let req_in = n_blocks.checked_mul(34).expect("n_blocks overflow");
    let req_panel = n_blocks.checked_mul(128).expect("n_blocks overflow");
    assert!(row_in.len() >= req_in);
    assert!(panel_tetrad.len() >= req_panel);
    if n_blocks == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && has_f16c() {
            // SAFETY: Bounds validated above and AVX2+F16C verified.
            unsafe {
                requant_q8_0_row_to_panel_lane_avx2_f16c(
                    row_in.as_ptr(),
                    n_blocks,
                    idr,
                    panel_tetrad.as_mut_ptr(),
                    lane,
                );
            }
            return;
        }
    }
    let mut tmp = [0u8; 32];
    for b in 0..n_blocks {
        let blk = &row_in[b * 34..(b + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for (k, &q) in blk[2..34].iter().enumerate() {
            let v = d * q as i8 as f32;
            let qi = (v * idr).round() as i32;
            tmp[k] = (qi.clamp(-127, 127) + 128) as u8;
        }
        let dst_off = b * 128 + lane * 32;
        panel_tetrad[dst_off..dst_off + 32].copy_from_slice(&tmp);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
// SAFETY: Caller guarantees AVX2+F16C and valid `row_in_ptr` / `panel_tetrad_ptr` bounds.
unsafe fn requant_q8_0_row_to_panel_lane_avx2_f16c(
    row_in_ptr: *const u8,
    n_blocks: usize,
    idr: f32,
    panel_tetrad_ptr: *mut u8,
    lane: usize,
) {
    // SAFETY: Caller guarantees bounds and AVX2+F16C.
    unsafe {
        let vid = _mm256_set1_ps(idr);
        let sign_mask = _mm256_set1_ps(-0.0);
        let half_pred = _mm256_set1_ps(f32::from_bits(0x3eff_ffff));
        let vmin = _mm256_set1_ps(-127.0f32);
        let vmax = _mm256_set1_ps(127.0f32);
        let xor_80 = _mm_set1_epi8(-128i8);

        for b in 0..n_blocks {
            let bp = row_in_ptr.add(b * 34);
            let d_u16 = u16::from_le_bytes([*bp, *bp.add(1)]);
            let vd = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(d_u16 as i32)));
            requant_q8_0_block_to_u8128(
                bp.add(2),
                panel_tetrad_ptr.add(b * 128 + lane * 32),
                vd,
                vid,
                sign_mask,
                half_pred,
                vmin,
                vmax,
                xor_80,
            );
        }
    }
}
