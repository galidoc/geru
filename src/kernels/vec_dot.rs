// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Single-token, 4-token, and 3x4 register-tiled microkernels for float and legacy quant types.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use crate::error::GeruError;
use crate::quant::f16_to_f32;
use crate::quant::bf16_to_f32;
use crate::quant::BlockQ4K;
use crate::quant::BlockQ6K;
use crate::types::GgmlType;

use super::isa::{has_avx2, has_avx512f, has_f16c, has_fma};
#[cfg(target_arch = "x86_64")]
use super::isa::{hsum256_ps};

// Hardware Accelerated Vector Dot-Product Kernels

/// Computes dot-product between 16-bit half-precision weights (`F16`) and 32-bit float activations (`f32`).
pub fn vec_dot_f16(w_bytes: &[u8], x_f32: &[f32]) -> f32 {
    let n = x_f32.len();
    assert!(
        w_bytes.len() >= n * 2,
        "w_bytes length {} smaller than required {}",
        w_bytes.len(),
        n * 2
    );
    crate::simd_dispatch!(has_avx2() && has_f16c() && has_fma() && n >= 32, vec_dot_f16_avx2_fma(w_bytes, x_f32));
    vec_dot_f16_scalar(w_bytes, x_f32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
// SAFETY: dot-product kernel. Inputs are the same logical length (the caller truncates both slices to `n`); `w_bytes` carries a whole run of records of the given type (byte layout enforced by the record type); CPU features for this variant are pinned by the dispatch chain above (and by rustflags +avx2,+fma baseline). Loads stay inside the passed slices; the only mutability is none (read-only).
unsafe fn vec_dot_f16_avx2_fma(w_bytes: &[u8], x_f32: &[f32]) -> f32 { unsafe {
    let n = x_f32.len();
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let mut sum2 = _mm256_setzero_ps();
    let mut sum3 = _mm256_setzero_ps();

    let mut i = 0;
    let w_ptr = w_bytes.as_ptr() as *const u16;
    let x_ptr = x_f32.as_ptr();

    while i + 32 <= n {
        let h0 = _mm_loadu_si128(w_ptr.add(i) as *const __m128i);
        let h1 = _mm_loadu_si128(w_ptr.add(i + 8) as *const __m128i);
        let h2 = _mm_loadu_si128(w_ptr.add(i + 16) as *const __m128i);
        let h3 = _mm_loadu_si128(w_ptr.add(i + 24) as *const __m128i);

        let w0 = _mm256_cvtph_ps(h0);
        let w1 = _mm256_cvtph_ps(h1);
        let w2 = _mm256_cvtph_ps(h2);
        let w3 = _mm256_cvtph_ps(h3);

        let x0 = _mm256_loadu_ps(x_ptr.add(i));
        let x1 = _mm256_loadu_ps(x_ptr.add(i + 8));
        let x2 = _mm256_loadu_ps(x_ptr.add(i + 16));
        let x3 = _mm256_loadu_ps(x_ptr.add(i + 24));

        sum0 = _mm256_fmadd_ps(w0, x0, sum0);
        sum1 = _mm256_fmadd_ps(w1, x1, sum1);
        sum2 = _mm256_fmadd_ps(w2, x2, sum2);
        sum3 = _mm256_fmadd_ps(w3, x3, sum3);

        i += 32;
    }

    let acc0 = _mm256_add_ps(sum0, sum1);
    let acc1 = _mm256_add_ps(sum2, sum3);
    let acc = _mm256_add_ps(acc0, acc1);

    let mut total = hsum256_ps(acc);

    while i < n {
        let h = u16::from_le_bytes([*w_bytes.get_unchecked(i * 2), *w_bytes.get_unchecked(i * 2 + 1)]);
        total += f16_to_f32(h) * (*x_ptr.add(i));
        i += 1;
    }

    total
}}

fn vec_dot_f16_scalar(w_bytes: &[u8], x_f32: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (i, &x) in x_f32.iter().enumerate() {
        let h = u16::from_le_bytes([w_bytes[i * 2], w_bytes[i * 2 + 1]]);
        sum += f16_to_f32(h) * x;
    }
    sum
}

/// Computes simultaneous dot-products of 1 weight row (`F16`) against 4 activation vectors (`f32`).
///
/// Loads and converts each 8-element F16 chunk to YMM once, multiplying against all 4 activation
/// tokens simultaneously in registers to reduce memory bandwidth by 4x.
pub fn vec_dot_f16_4tok(
    w_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [f32; 4] {
    let n = x0.len();
    assert!(
        w_bytes.len() >= n * 2,
        "w_bytes length {} smaller than required {}",
        w_bytes.len(),
        n * 2
    );
    assert!(x1.len() >= n && x2.len() >= n && x3.len() >= n, "Activation vector dimension mismatch");
    crate::simd_dispatch!(has_avx2() && has_f16c() && has_fma() && n >= 16, vec_dot_f16_4tok_avx2_fma(w_bytes, x0, x1, x2, x3));
    vec_dot_f16_4tok_scalar(w_bytes, x0, x1, x2, x3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
// SAFETY: dot-product kernel. Inputs are the same logical length (the caller truncates both slices to `n`); `w_bytes` carries a whole run of records of the given type (byte layout enforced by the record type); CPU features for this variant are pinned by the dispatch chain above (and by rustflags +avx2,+fma baseline). Loads stay inside the passed slices; the only mutability is none (read-only).
unsafe fn vec_dot_f16_4tok_avx2_fma(
    w_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [f32; 4] {
    // SAFETY: Caller guarantees AVX2+F16C+FMA and matching `x0..x3` / F16 `w_bytes` lengths.
    unsafe {
    let n = x0.len();
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let mut sum2 = _mm256_setzero_ps();
    let mut sum3 = _mm256_setzero_ps();

    let mut i = 0;
    let w_raw = w_bytes.as_ptr();
    let x0_ptr = x0.as_ptr();
    let x1_ptr = x1.as_ptr();
    let x2_ptr = x2.as_ptr();
    let x3_ptr = x3.as_ptr();

    while i + 16 <= n {
        let h0 = _mm_loadu_si128(w_raw.add(i * 2) as *const __m128i);
        let h1 = _mm_loadu_si128(w_raw.add((i + 8) * 2) as *const __m128i);
        let w0 = _mm256_cvtph_ps(h0);
        let w1 = _mm256_cvtph_ps(h1);

        sum0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x0_ptr.add(i)), sum0);
        sum0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x0_ptr.add(i + 8)), sum0);

        sum1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x1_ptr.add(i)), sum1);
        sum1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x1_ptr.add(i + 8)), sum1);

        sum2 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x2_ptr.add(i)), sum2);
        sum2 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x2_ptr.add(i + 8)), sum2);

        sum3 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x3_ptr.add(i)), sum3);
        sum3 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x3_ptr.add(i + 8)), sum3);

        i += 16;
    }

    while i + 8 <= n {
        let h = _mm_loadu_si128(w_raw.add(i * 2) as *const __m128i);
        let w = _mm256_cvtph_ps(h);

        sum0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x0_ptr.add(i)), sum0);
        sum1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x1_ptr.add(i)), sum1);
        sum2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x2_ptr.add(i)), sum2);
        sum3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x3_ptr.add(i)), sum3);

        i += 8;
    }

    let mut total0 = hsum256_ps(sum0);
    let mut total1 = hsum256_ps(sum1);
    let mut total2 = hsum256_ps(sum2);
    let mut total3 = hsum256_ps(sum3);

    while i < n {
        let h = u16::from_le_bytes([*w_bytes.get_unchecked(i * 2), *w_bytes.get_unchecked(i * 2 + 1)]);
        let wf = f16_to_f32(h);
        total0 += wf * (*x0_ptr.add(i));
        total1 += wf * (*x1_ptr.add(i));
        total2 += wf * (*x2_ptr.add(i));
        total3 += wf * (*x3_ptr.add(i));
        i += 1;
    }

    [total0, total1, total2, total3]
}}

fn vec_dot_f16_4tok_scalar(
    w_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [f32; 4] {
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;
    let n = x0.len();

    for i in 0..n {
        let h = u16::from_le_bytes([w_bytes[i * 2], w_bytes[i * 2 + 1]]);
        let wf = f16_to_f32(h);
        sum0 += wf * x0[i];
        sum1 += wf * x1[i];
        sum2 += wf * x2[i];
        sum3 += wf * x3[i];
    }

    [sum0, sum1, sum2, sum3]
}

/// 2D Register-tiled micro-kernel (MR=3 rows, NR=4 tokens) for F16 weights against FP32 activations.
/// Uses 12 YMM accumulators to saturate AVX2 FMA pipelines with zero register spills.
pub fn gemm_ukernel_f16_3r_4t(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [[f32; 4]; 3] {
    let n = x0.len();
    assert!(
        w0_bytes.len() >= n * 2 && w1_bytes.len() >= n * 2 && w2_bytes.len() >= n * 2,
        "w_bytes length smaller than required for F16 ukernel"
    );
    assert!(
        x1.len() >= n && x2.len() >= n && x3.len() >= n,
        "Activation dimension mismatch for F16 ukernel"
    );
    crate::simd_dispatch!(has_avx2() && has_f16c() && has_fma() && n >= 8, gemm_ukernel_f16_3r_4t_avx2(w0_bytes, w1_bytes, w2_bytes, x0, x1, x2, x3));
    gemm_ukernel_f16_3r_4t_scalar(w0_bytes, w1_bytes, w2_bytes, x0, x1, x2, x3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
// SAFETY: Caller ensures AVX2, F16C, and FMA are available, F16 weight rows and F32 input slices cover the requested columns, and output storage is valid and non-aliasing.
unsafe fn gemm_ukernel_f16_3r_4t_avx2(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [[f32; 4]; 3] {
    // SAFETY: Caller guarantees AVX2+F16C+FMA and aligned row/activation lengths matching `x0.len()`.
    unsafe {
    let n = x0.len();
    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c02 = _mm256_setzero_ps();
    let mut c03 = _mm256_setzero_ps();

    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c12 = _mm256_setzero_ps();
    let mut c13 = _mm256_setzero_ps();

    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c22 = _mm256_setzero_ps();
    let mut c23 = _mm256_setzero_ps();

    let mut i = 0;
    let w0_ptr = w0_bytes.as_ptr();
    let w1_ptr = w1_bytes.as_ptr();
    let w2_ptr = w2_bytes.as_ptr();

    let x0_ptr = x0.as_ptr();
    let x1_ptr = x1.as_ptr();
    let x2_ptr = x2.as_ptr();
    let x3_ptr = x3.as_ptr();

    while i + 8 <= n {
        let w0 = _mm256_cvtph_ps(_mm_loadu_si128(w0_ptr.add(i * 2) as *const __m128i));
        let w1 = _mm256_cvtph_ps(_mm_loadu_si128(w1_ptr.add(i * 2) as *const __m128i));
        let w2 = _mm256_cvtph_ps(_mm_loadu_si128(w2_ptr.add(i * 2) as *const __m128i));

        let vx0 = _mm256_loadu_ps(x0_ptr.add(i));
        c00 = _mm256_fmadd_ps(w0, vx0, c00);
        c10 = _mm256_fmadd_ps(w1, vx0, c10);
        c20 = _mm256_fmadd_ps(w2, vx0, c20);

        let vx1 = _mm256_loadu_ps(x1_ptr.add(i));
        c01 = _mm256_fmadd_ps(w0, vx1, c01);
        c11 = _mm256_fmadd_ps(w1, vx1, c11);
        c21 = _mm256_fmadd_ps(w2, vx1, c21);

        let vx2 = _mm256_loadu_ps(x2_ptr.add(i));
        c02 = _mm256_fmadd_ps(w0, vx2, c02);
        c12 = _mm256_fmadd_ps(w1, vx2, c12);
        c22 = _mm256_fmadd_ps(w2, vx2, c22);

        let vx3 = _mm256_loadu_ps(x3_ptr.add(i));
        c03 = _mm256_fmadd_ps(w0, vx3, c03);
        c13 = _mm256_fmadd_ps(w1, vx3, c13);
        c23 = _mm256_fmadd_ps(w2, vx3, c23);

        i += 8;
    }

    let mut res = [
        [hsum256_ps(c00), hsum256_ps(c01), hsum256_ps(c02), hsum256_ps(c03)],
        [hsum256_ps(c10), hsum256_ps(c11), hsum256_ps(c12), hsum256_ps(c13)],
        [hsum256_ps(c20), hsum256_ps(c21), hsum256_ps(c22), hsum256_ps(c23)],
    ];

    while i < n {
        let h0 = u16::from_le_bytes([*w0_bytes.get_unchecked(i * 2), *w0_bytes.get_unchecked(i * 2 + 1)]);
        let h1 = u16::from_le_bytes([*w1_bytes.get_unchecked(i * 2), *w1_bytes.get_unchecked(i * 2 + 1)]);
        let h2 = u16::from_le_bytes([*w2_bytes.get_unchecked(i * 2), *w2_bytes.get_unchecked(i * 2 + 1)]);
        let wf0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h0 as i32)));
        let wf1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h1 as i32)));
        let wf2 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h2 as i32)));
        let v0 = *x0.get_unchecked(i);
        let v1 = *x1.get_unchecked(i);
        let v2 = *x2.get_unchecked(i);
        let v3 = *x3.get_unchecked(i);

        res[0][0] += wf0 * v0;
        res[0][1] += wf0 * v1;
        res[0][2] += wf0 * v2;
        res[0][3] += wf0 * v3;

        res[1][0] += wf1 * v0;
        res[1][1] += wf1 * v1;
        res[1][2] += wf1 * v2;
        res[1][3] += wf1 * v3;

        res[2][0] += wf2 * v0;
        res[2][1] += wf2 * v1;
        res[2][2] += wf2 * v2;
        res[2][3] += wf2 * v3;

        i += 1;
    }

    res
}}

fn gemm_ukernel_f16_3r_4t_scalar(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [[f32; 4]; 3] {
    [
        vec_dot_f16_4tok_scalar(w0_bytes, x0, x1, x2, x3),
        vec_dot_f16_4tok_scalar(w1_bytes, x0, x1, x2, x3),
        vec_dot_f16_4tok_scalar(w2_bytes, x0, x1, x2, x3),
    ]
}

/// Computes dot-product between 32-bit float weights (`F32`) and 32-bit float activations (`f32`).
pub fn vec_dot_f32(w_f32: &[f32], x_f32: &[f32]) -> f32 {
    let n = x_f32.len();
    assert!(
        w_f32.len() >= n,
        "w_f32 length {} smaller than required {}",
        w_f32.len(),
        n
    );
    crate::simd_dispatch!(has_avx2() && has_fma() && n >= 32, vec_dot_f32_avx2_fma(w_f32, x_f32));
    vec_dot_f32_scalar(w_f32, x_f32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller ensures AVX2 and FMA are available; loads stay within the shorter of w_f32 and x_f32.
unsafe fn vec_dot_f32_avx2_fma(w_f32: &[f32], x_f32: &[f32]) -> f32 { unsafe {
    let n = x_f32.len();
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let mut sum2 = _mm256_setzero_ps();
    let mut sum3 = _mm256_setzero_ps();

    let mut i = 0;
    let w_ptr = w_f32.as_ptr();
    let x_ptr = x_f32.as_ptr();

    while i + 32 <= n {
        let w0 = _mm256_loadu_ps(w_ptr.add(i));
        let w1 = _mm256_loadu_ps(w_ptr.add(i + 8));
        let w2 = _mm256_loadu_ps(w_ptr.add(i + 16));
        let w3 = _mm256_loadu_ps(w_ptr.add(i + 24));

        let x0 = _mm256_loadu_ps(x_ptr.add(i));
        let x1 = _mm256_loadu_ps(x_ptr.add(i + 8));
        let x2 = _mm256_loadu_ps(x_ptr.add(i + 16));
        let x3 = _mm256_loadu_ps(x_ptr.add(i + 24));

        sum0 = _mm256_fmadd_ps(w0, x0, sum0);
        sum1 = _mm256_fmadd_ps(w1, x1, sum1);
        sum2 = _mm256_fmadd_ps(w2, x2, sum2);
        sum3 = _mm256_fmadd_ps(w3, x3, sum3);

        i += 32;
    }

    let acc = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
    let mut total = hsum256_ps(acc);

    while i < n {
        total += (*w_ptr.add(i)) * (*x_ptr.add(i));
        i += 1;
    }

    total
}}

fn vec_dot_f32_scalar(w_f32: &[f32], x_f32: &[f32]) -> f32 {
    w_f32.iter().zip(x_f32.iter()).map(|(&w, &x)| w * x).sum()
}

/// Computes dot-product between Brain-Float16 weights (`BF16`) and 32-bit float activations (`f32`).
pub fn vec_dot_bf16(w_bytes: &[u8], x_f32: &[f32]) -> f32 {
    let n = x_f32.len();
    assert!(
        w_bytes.len() >= n * 2,
        "w_bytes length {} smaller than required {}",
        w_bytes.len(),
        n * 2
    );
    crate::simd_dispatch!(has_avx2() && has_fma() && n >= 32, vec_dot_bf16_avx2_fma(w_bytes, x_f32));
    vec_dot_bf16_scalar(w_bytes, x_f32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: dot-product kernel. Inputs are the same logical length (the caller truncates both slices to `n`); `w_bytes` carries a whole run of records of the given type (byte layout enforced by the record type); CPU features for this variant are pinned by the dispatch chain above (and by rustflags +avx2,+fma baseline). Loads stay inside the passed slices; the only mutability is none (read-only).
unsafe fn vec_dot_bf16_avx2_fma(w_bytes: &[u8], x_f32: &[f32]) -> f32 { unsafe {
    let n = x_f32.len();
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();

    let mut i = 0;
    let w_ptr = w_bytes.as_ptr() as *const u16;
    let x_ptr = x_f32.as_ptr();

    while i + 16 <= n {
        let b0 = _mm_loadu_si128(w_ptr.add(i) as *const __m128i);
        let b1 = _mm_loadu_si128(w_ptr.add(i + 8) as *const __m128i);

        let u0 = _mm256_cvtepu16_epi32(b0);
        let u1 = _mm256_cvtepu16_epi32(b1);

        let w0 = _mm256_castsi256_ps(_mm256_slli_epi32(u0, 16));
        let w1 = _mm256_castsi256_ps(_mm256_slli_epi32(u1, 16));

        let x0 = _mm256_loadu_ps(x_ptr.add(i));
        let x1 = _mm256_loadu_ps(x_ptr.add(i + 8));

        sum0 = _mm256_fmadd_ps(w0, x0, sum0);
        sum1 = _mm256_fmadd_ps(w1, x1, sum1);

        i += 16;
    }

    let acc = _mm256_add_ps(sum0, sum1);
    let mut total = hsum256_ps(acc);

    while i < n {
        let b = u16::from_le_bytes([*w_bytes.get_unchecked(i * 2), *w_bytes.get_unchecked(i * 2 + 1)]);
        total += bf16_to_f32(b) * (*x_ptr.add(i));
        i += 1;
    }

    total
}}

fn vec_dot_bf16_scalar(w_bytes: &[u8], x_f32: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (i, &x) in x_f32.iter().enumerate() {
        let b = u16::from_le_bytes([w_bytes[i * 2], w_bytes[i * 2 + 1]]);
        sum += bf16_to_f32(b) * x;
    }
    sum
}

/// Vectorized zero-loss `BF16` (`u16` little-endian) -> `f32` row gather/decoder for
/// `VocabEmbedder` (`token_embd.weight` in standalone `.geru`).
/// Bit-for-bit identical to `(b as u32) << 16` across all 65,536 `u16` values.
#[inline]
pub fn decode_bf16_row_to_f32(row_bytes: &[u8], out: &mut [f32]) {
    let n = out.len();
    assert!(
        row_bytes.len() >= n * 2,
        "row_bytes length {} smaller than required {}",
        row_bytes.len(),
        n * 2
    );
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512f() && n >= 16 {
            // SAFETY: `row_bytes.len() >= n * 2`, `out.len() == n`, and `avx512f` is verified.
            unsafe { decode_bf16_row_to_f32_avx512(row_bytes.as_ptr(), out.as_mut_ptr(), n) };
            return;
        }
        if has_avx2() && n >= 8 {
            // SAFETY: `row_bytes.len() >= n * 2`, `out.len() == n`, and `avx2` is verified.
            unsafe { decode_bf16_row_to_f32_avx2(row_bytes.as_ptr(), out.as_mut_ptr(), n) };
            return;
        }
    }
    decode_bf16_row_to_f32_scalar(row_bytes, out);
}

/// Pure leaf AVX-512 `BF16 -> f32` row decoder (`4` volatile ZMMs, `0` stack alloc, `0` ZMM spills).
///
/// # Safety
///
/// Caller must verify `avx512f`, `w_bytes` readable for `2 * n` bytes, and `out_ptr` writable for `n` floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn decode_bf16_row_to_f32_avx512(w_bytes: *const u8, out_ptr: *mut f32, n: usize) {
    // SAFETY: caller verified `avx512f`, `w_bytes` readable for `2 * n` bytes, `out_ptr` writable for `n` floats.
    unsafe {
        let w_u16 = w_bytes as *const u16;
        let mut i = 0usize;
        while i + 64 <= n {
            let b0 = _mm256_loadu_si256(w_u16.add(i) as *const __m256i);
            let b1 = _mm256_loadu_si256(w_u16.add(i + 16) as *const __m256i);
            let b2 = _mm256_loadu_si256(w_u16.add(i + 32) as *const __m256i);
            let b3 = _mm256_loadu_si256(w_u16.add(i + 48) as *const __m256i);

            let f0 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(b0)));
            let f1 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(b1)));
            let f2 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(b2)));
            let f3 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(b3)));

            _mm512_storeu_ps(out_ptr.add(i), f0);
            _mm512_storeu_ps(out_ptr.add(i + 16), f1);
            _mm512_storeu_ps(out_ptr.add(i + 32), f2);
            _mm512_storeu_ps(out_ptr.add(i + 48), f3);
            i += 64;
        }
        while i + 16 <= n {
            let b0 = _mm256_loadu_si256(w_u16.add(i) as *const __m256i);
            let f0 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(b0)));
            _mm512_storeu_ps(out_ptr.add(i), f0);
            i += 16;
        }
        while i < n {
            let lo = *w_bytes.add(i * 2);
            let hi = *w_bytes.add(i * 2 + 1);
            let bits = (u16::from_le_bytes([lo, hi]) as u32) << 16;
            *out_ptr.add(i) = f32::from_bits(bits);
            i += 1;
        }
    }
}

/// Pure leaf AVX2 `BF16 -> f32` row decoder.
///
/// # Safety
///
/// Caller must verify `avx2`, `w_bytes` readable for `2 * n` bytes, and `out_ptr` writable for `n` floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_bf16_row_to_f32_avx2(w_bytes: *const u8, out_ptr: *mut f32, n: usize) {
    // SAFETY: caller verified `avx2`, `w_bytes` readable for `2 * n` bytes, `out_ptr` writable for `n` floats.
    unsafe {
        let w_u16 = w_bytes as *const u16;
        let mut i = 0usize;
        while i + 32 <= n {
            let b0 = _mm_loadu_si128(w_u16.add(i) as *const __m128i);
            let b1 = _mm_loadu_si128(w_u16.add(i + 8) as *const __m128i);
            let b2 = _mm_loadu_si128(w_u16.add(i + 16) as *const __m128i);
            let b3 = _mm_loadu_si128(w_u16.add(i + 24) as *const __m128i);

            let f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
            let f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
            let f2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b2), 16));
            let f3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b3), 16));

            _mm256_storeu_ps(out_ptr.add(i), f0);
            _mm256_storeu_ps(out_ptr.add(i + 8), f1);
            _mm256_storeu_ps(out_ptr.add(i + 16), f2);
            _mm256_storeu_ps(out_ptr.add(i + 24), f3);
            i += 32;
        }
        while i + 8 <= n {
            let b0 = _mm_loadu_si128(w_u16.add(i) as *const __m128i);
            let f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
            _mm256_storeu_ps(out_ptr.add(i), f0);
            i += 8;
        }
        while i < n {
            let lo = *w_bytes.add(i * 2);
            let hi = *w_bytes.add(i * 2 + 1);
            let bits = (u16::from_le_bytes([lo, hi]) as u32) << 16;
            *out_ptr.add(i) = f32::from_bits(bits);
            i += 1;
        }
    }
}

#[inline]
pub fn decode_bf16_row_to_f32_scalar(row_bytes: &[u8], out: &mut [f32]) {
    for (i, dst) in out.iter_mut().enumerate() {
        let b = u16::from_le_bytes([row_bytes[i * 2], row_bytes[i * 2 + 1]]);
        *dst = bf16_to_f32(b);
    }
}

/// 2D Register-tiled micro-kernel (MR=3 rows, NR=4 tokens) for BF16 weights against FP32 activations.
pub fn gemm_ukernel_bf16_3r_4t(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [[f32; 4]; 3] {
    let n = x0.len();
    assert!(
        w0_bytes.len() >= n * 2 && w1_bytes.len() >= n * 2 && w2_bytes.len() >= n * 2,
        "w_bytes length smaller than required for BF16 ukernel"
    );
    assert!(
        x1.len() >= n && x2.len() >= n && x3.len() >= n,
        "Activation dimension mismatch for BF16 ukernel"
    );
    crate::simd_dispatch!(has_avx2() && has_fma() && n >= 8, gemm_ukernel_bf16_3r_4t_avx2(w0_bytes, w1_bytes, w2_bytes, x0, x1, x2, x3));
    gemm_ukernel_bf16_3r_4t_scalar(w0_bytes, w1_bytes, w2_bytes, x0, x1, x2, x3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller ensures AVX2 and FMA are available, BF16 weight rows and F32 input slices cover the requested columns, and output storage is valid and non-aliasing.
unsafe fn gemm_ukernel_bf16_3r_4t_avx2(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [[f32; 4]; 3] {
    // SAFETY: Caller guarantees AVX2+FMA and matching BF16 row / `x0..x3` slice lengths.
    unsafe {
    let n = x0.len();
    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c02 = _mm256_setzero_ps();
    let mut c03 = _mm256_setzero_ps();

    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c12 = _mm256_setzero_ps();
    let mut c13 = _mm256_setzero_ps();

    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c22 = _mm256_setzero_ps();
    let mut c23 = _mm256_setzero_ps();

    let mut i = 0;
    let w0_ptr = w0_bytes.as_ptr() as *const u16;
    let w1_ptr = w1_bytes.as_ptr() as *const u16;
    let w2_ptr = w2_bytes.as_ptr() as *const u16;

    let x0_ptr = x0.as_ptr();
    let x1_ptr = x1.as_ptr();
    let x2_ptr = x2.as_ptr();
    let x3_ptr = x3.as_ptr();

    while i + 8 <= n {
        let b0 = _mm_loadu_si128(w0_ptr.add(i) as *const __m128i);
        let b1 = _mm_loadu_si128(w1_ptr.add(i) as *const __m128i);
        let b2 = _mm_loadu_si128(w2_ptr.add(i) as *const __m128i);

        let u0 = _mm256_cvtepu16_epi32(b0);
        let u1 = _mm256_cvtepu16_epi32(b1);
        let u2 = _mm256_cvtepu16_epi32(b2);

        let w0 = _mm256_castsi256_ps(_mm256_slli_epi32(u0, 16));
        let w1 = _mm256_castsi256_ps(_mm256_slli_epi32(u1, 16));
        let w2 = _mm256_castsi256_ps(_mm256_slli_epi32(u2, 16));

        let vx0 = _mm256_loadu_ps(x0_ptr.add(i));
        c00 = _mm256_fmadd_ps(w0, vx0, c00);
        c10 = _mm256_fmadd_ps(w1, vx0, c10);
        c20 = _mm256_fmadd_ps(w2, vx0, c20);

        let vx1 = _mm256_loadu_ps(x1_ptr.add(i));
        c01 = _mm256_fmadd_ps(w0, vx1, c01);
        c11 = _mm256_fmadd_ps(w1, vx1, c11);
        c21 = _mm256_fmadd_ps(w2, vx1, c21);

        let vx2 = _mm256_loadu_ps(x2_ptr.add(i));
        c02 = _mm256_fmadd_ps(w0, vx2, c02);
        c12 = _mm256_fmadd_ps(w1, vx2, c12);
        c22 = _mm256_fmadd_ps(w2, vx2, c22);

        let vx3 = _mm256_loadu_ps(x3_ptr.add(i));
        c03 = _mm256_fmadd_ps(w0, vx3, c03);
        c13 = _mm256_fmadd_ps(w1, vx3, c13);
        c23 = _mm256_fmadd_ps(w2, vx3, c23);

        i += 8;
    }

    let mut res = [
        [hsum256_ps(c00), hsum256_ps(c01), hsum256_ps(c02), hsum256_ps(c03)],
        [hsum256_ps(c10), hsum256_ps(c11), hsum256_ps(c12), hsum256_ps(c13)],
        [hsum256_ps(c20), hsum256_ps(c21), hsum256_ps(c22), hsum256_ps(c23)],
    ];

    while i < n {
        let b0 = u16::from_le_bytes([*w0_bytes.get_unchecked(i * 2), *w0_bytes.get_unchecked(i * 2 + 1)]);
        let b1 = u16::from_le_bytes([*w1_bytes.get_unchecked(i * 2), *w1_bytes.get_unchecked(i * 2 + 1)]);
        let b2 = u16::from_le_bytes([*w2_bytes.get_unchecked(i * 2), *w2_bytes.get_unchecked(i * 2 + 1)]);
        let wf0 = bf16_to_f32(b0);
        let wf1 = bf16_to_f32(b1);
        let wf2 = bf16_to_f32(b2);
        let v0 = *x0.get_unchecked(i);
        let v1 = *x1.get_unchecked(i);
        let v2 = *x2.get_unchecked(i);
        let v3 = *x3.get_unchecked(i);

        res[0][0] += wf0 * v0;
        res[0][1] += wf0 * v1;
        res[0][2] += wf0 * v2;
        res[0][3] += wf0 * v3;

        res[1][0] += wf1 * v0;
        res[1][1] += wf1 * v1;
        res[1][2] += wf1 * v2;
        res[1][3] += wf1 * v3;

        res[2][0] += wf2 * v0;
        res[2][1] += wf2 * v1;
        res[2][2] += wf2 * v2;
        res[2][3] += wf2 * v3;

        i += 1;
    }

    res
}}

fn gemm_ukernel_bf16_3r_4t_scalar(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [[f32; 4]; 3] {
    [
        [
            vec_dot_bf16_scalar(w0_bytes, x0),
            vec_dot_bf16_scalar(w0_bytes, x1),
            vec_dot_bf16_scalar(w0_bytes, x2),
            vec_dot_bf16_scalar(w0_bytes, x3),
        ],
        [
            vec_dot_bf16_scalar(w1_bytes, x0),
            vec_dot_bf16_scalar(w1_bytes, x1),
            vec_dot_bf16_scalar(w1_bytes, x2),
            vec_dot_bf16_scalar(w1_bytes, x3),
        ],
        [
            vec_dot_bf16_scalar(w2_bytes, x0),
            vec_dot_bf16_scalar(w2_bytes, x1),
            vec_dot_bf16_scalar(w2_bytes, x2),
            vec_dot_bf16_scalar(w2_bytes, x3),
        ],
    ]
}

/// Computes dot-product for `Q8_0` quantized blocks (34 bytes per 32 elements).
pub fn vec_dot_q8_0(w_bytes: &[u8], x_f32: &[f32]) -> f32 {
    let cols = x_f32.len();
    assert!(
        w_bytes.len() >= cols.div_ceil(32) * 34,
        "w_bytes length {} smaller than required {}",
        w_bytes.len(),
        cols.div_ceil(32) * 34
    );
    crate::simd_dispatch!(has_avx2() && has_fma() && has_f16c() && cols >= 32, vec_dot_q8_0_avx2_fma(w_bytes, x_f32));
    vec_dot_q8_0_scalar(w_bytes, x_f32)
}

fn vec_dot_q8_0_scalar(w_bytes: &[u8], x_f32: &[f32]) -> f32 {
    let cols = x_f32.len();
    let n_blocks = cols / 32;
    let mut total_sum = 0.0f32;

    for b in 0..n_blocks {
        let b_bytes = &w_bytes[b * 34..(b + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([b_bytes[0], b_bytes[1]]));
        let qs = &b_bytes[2..34];
        let x_sub = &x_f32[b * 32..(b + 1) * 32];

        let mut block_sum = 0.0f32;
        for i in 0..32 {
            block_sum += (qs[i] as i8 as f32) * x_sub[i];
        }
        total_sum += d * block_sum;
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
        total_sum += d * block_sum;
    }

    total_sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
// SAFETY: dot-product kernel. Inputs are the same logical length (the caller truncates both slices to `n`); `w_bytes` carries a whole run of records of the given type (byte layout enforced by the record type); CPU features for this variant are pinned by the dispatch chain above (and by rustflags +avx2,+fma baseline). Loads stay inside the passed slices; the only mutability is none (read-only).
unsafe fn vec_dot_q8_0_avx2_fma(w_bytes: &[u8], x_f32: &[f32]) -> f32 { unsafe {
    let cols = x_f32.len();
    let n_blocks = cols / 32;
    let mut total_acc = _mm256_setzero_ps();

    let w_ptr = w_bytes.as_ptr();
    let x_ptr = x_f32.as_ptr();

    for b in 0..n_blocks {
        let b_offset = b * 34;
        let d_f16 = u16::from_le_bytes([*w_ptr.add(b_offset), *w_ptr.add(b_offset + 1)]);
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_f16 as i32)));
        let d_vec = _mm256_set1_ps(d);

        let qs_ptr = w_ptr.add(b_offset + 2);
        let x_b_ptr = x_ptr.add(b * 32);

        let q_lo = _mm_loadu_si128(qs_ptr as *const __m128i);
        let q_hi = _mm_loadu_si128(qs_ptr.add(16) as *const __m128i);

        let q0_i32 = _mm256_cvtepi8_epi32(q_lo);
        let q0_f32 = _mm256_cvtepi32_ps(q0_i32);
        let x0 = _mm256_loadu_ps(x_b_ptr);
        let mut blk_acc = _mm256_mul_ps(q0_f32, x0);

        let q1_i32 = _mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8));
        let q1_f32 = _mm256_cvtepi32_ps(q1_i32);
        let x1 = _mm256_loadu_ps(x_b_ptr.add(8));
        blk_acc = _mm256_fmadd_ps(q1_f32, x1, blk_acc);

        let q2_i32 = _mm256_cvtepi8_epi32(q_hi);
        let q2_f32 = _mm256_cvtepi32_ps(q2_i32);
        let x2 = _mm256_loadu_ps(x_b_ptr.add(16));
        blk_acc = _mm256_fmadd_ps(q2_f32, x2, blk_acc);

        let q3_i32 = _mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8));
        let q3_f32 = _mm256_cvtepi32_ps(q3_i32);
        let x3 = _mm256_loadu_ps(x_b_ptr.add(24));
        blk_acc = _mm256_fmadd_ps(q3_f32, x3, blk_acc);

        total_acc = _mm256_fmadd_ps(blk_acc, d_vec, total_acc);
    }

    let mut total = hsum256_ps(total_acc);
    let rem = cols % 32;
    if rem > 0 {
        let b_offset = n_blocks * 34;
        let d_f16 = u16::from_le_bytes([*w_ptr.add(b_offset), *w_ptr.add(b_offset + 1)]);
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_f16 as i32)));
        let qs_ptr = w_ptr.add(b_offset + 2);
        let x_b_ptr = x_ptr.add(n_blocks * 32);

        let mut rem_sum = 0.0f32;
        for i in 0..rem {
            rem_sum += (*qs_ptr.add(i) as i8 as f32) * (*x_b_ptr.add(i));
        }
        total += d * rem_sum;
    }

    total
}}

/// Computes simultaneous dot-products of 1 weight row (`Q8_0`) against 4 activation vectors (`f32`).
///
/// Dequantizes the 32-element Q8_0 blocks once into registers and multiplies against all 4 token
/// activation streams in parallel, cutting weight stream decompression overhead by 4x.
pub fn vec_dot_q8_0_4tok(
    w_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [f32; 4] {
    let cols = x0.len();
    assert!(
        w_bytes.len() >= cols.div_ceil(32) * 34,
        "w_bytes length {} smaller than required {}",
        w_bytes.len(),
        cols.div_ceil(32) * 34
    );
    assert!(x1.len() >= cols && x2.len() >= cols && x3.len() >= cols, "Activation vector dimension mismatch");
    crate::simd_dispatch!(has_avx2() && has_fma() && has_f16c() && cols >= 32, vec_dot_q8_0_4tok_avx2_fma(w_bytes, x0, x1, x2, x3));
    vec_dot_q8_0_4tok_scalar(w_bytes, x0, x1, x2, x3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
// SAFETY: dot-product kernel. Inputs are the same logical length (the caller truncates both slices to `n`); `w_bytes` carries a whole run of records of the given type (byte layout enforced by the record type); CPU features for this variant are pinned by the dispatch chain above (and by rustflags +avx2,+fma baseline). Loads stay inside the passed slices; the only mutability is none (read-only).
unsafe fn vec_dot_q8_0_4tok_avx2_fma(
    w_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [f32; 4] {
    // SAFETY: Caller guarantees AVX2+FMA+F16C and matching Q8_0 row / `x0..x3` lengths.
    unsafe {
    let cols = x0.len();
    let n_blocks = cols / 32;
    let mut total_acc0 = _mm256_setzero_ps();
    let mut total_acc1 = _mm256_setzero_ps();
    let mut total_acc2 = _mm256_setzero_ps();
    let mut total_acc3 = _mm256_setzero_ps();

    let w_ptr = w_bytes.as_ptr();
    let x0_ptr = x0.as_ptr();
    let x1_ptr = x1.as_ptr();
    let x2_ptr = x2.as_ptr();
    let x3_ptr = x3.as_ptr();

    for b in 0..n_blocks {
        let b_offset = b * 34;
        let d_f16 = u16::from_le_bytes([*w_ptr.add(b_offset), *w_ptr.add(b_offset + 1)]);
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_f16 as i32)));
        let d_vec = _mm256_set1_ps(d);

        let qs_ptr = w_ptr.add(b_offset + 2);
        let x_offset = b * 32;

        let q_lo = _mm_loadu_si128(qs_ptr as *const __m128i);
        let q_hi = _mm_loadu_si128(qs_ptr.add(16) as *const __m128i);

        let q0_i32 = _mm256_cvtepi8_epi32(q_lo);
        let q0_f32 = _mm256_cvtepi32_ps(q0_i32);

        let q1_i32 = _mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8));
        let q1_f32 = _mm256_cvtepi32_ps(q1_i32);

        let q2_i32 = _mm256_cvtepi8_epi32(q_hi);
        let q2_f32 = _mm256_cvtepi32_ps(q2_i32);

        let q3_i32 = _mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8));
        let q3_f32 = _mm256_cvtepi32_ps(q3_i32);

        // Token 0
        let b0 = _mm256_add_ps(
            _mm256_fmadd_ps(q0_f32, _mm256_loadu_ps(x0_ptr.add(x_offset)), _mm256_mul_ps(q1_f32, _mm256_loadu_ps(x0_ptr.add(x_offset + 8)))),
            _mm256_fmadd_ps(q2_f32, _mm256_loadu_ps(x0_ptr.add(x_offset + 16)), _mm256_mul_ps(q3_f32, _mm256_loadu_ps(x0_ptr.add(x_offset + 24)))),
        );
        total_acc0 = _mm256_fmadd_ps(b0, d_vec, total_acc0);

        // Token 1
        let b1 = _mm256_add_ps(
            _mm256_fmadd_ps(q0_f32, _mm256_loadu_ps(x1_ptr.add(x_offset)), _mm256_mul_ps(q1_f32, _mm256_loadu_ps(x1_ptr.add(x_offset + 8)))),
            _mm256_fmadd_ps(q2_f32, _mm256_loadu_ps(x1_ptr.add(x_offset + 16)), _mm256_mul_ps(q3_f32, _mm256_loadu_ps(x1_ptr.add(x_offset + 24)))),
        );
        total_acc1 = _mm256_fmadd_ps(b1, d_vec, total_acc1);

        // Token 2
        let b2 = _mm256_add_ps(
            _mm256_fmadd_ps(q0_f32, _mm256_loadu_ps(x2_ptr.add(x_offset)), _mm256_mul_ps(q1_f32, _mm256_loadu_ps(x2_ptr.add(x_offset + 8)))),
            _mm256_fmadd_ps(q2_f32, _mm256_loadu_ps(x2_ptr.add(x_offset + 16)), _mm256_mul_ps(q3_f32, _mm256_loadu_ps(x2_ptr.add(x_offset + 24)))),
        );
        total_acc2 = _mm256_fmadd_ps(b2, d_vec, total_acc2);

        // Token 3
        let b3 = _mm256_add_ps(
            _mm256_fmadd_ps(q0_f32, _mm256_loadu_ps(x3_ptr.add(x_offset)), _mm256_mul_ps(q1_f32, _mm256_loadu_ps(x3_ptr.add(x_offset + 8)))),
            _mm256_fmadd_ps(q2_f32, _mm256_loadu_ps(x3_ptr.add(x_offset + 16)), _mm256_mul_ps(q3_f32, _mm256_loadu_ps(x3_ptr.add(x_offset + 24)))),
        );
        total_acc3 = _mm256_fmadd_ps(b3, d_vec, total_acc3);
    }

    let mut s0 = hsum256_ps(total_acc0);
    let mut s1 = hsum256_ps(total_acc1);
    let mut s2 = hsum256_ps(total_acc2);
    let mut s3 = hsum256_ps(total_acc3);

    let rem = cols % 32;
    if rem > 0 {
        let b_offset = n_blocks * 34;
        let d_f16 = u16::from_le_bytes([*w_ptr.add(b_offset), *w_ptr.add(b_offset + 1)]);
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_f16 as i32)));
        let qs_ptr = w_ptr.add(b_offset + 2);
        let x_offset = n_blocks * 32;

        let mut b0 = 0.0f32;
        let mut b1 = 0.0f32;
        let mut b2 = 0.0f32;
        let mut b3 = 0.0f32;
        for i in 0..rem {
            let q = *qs_ptr.add(i) as i8 as f32;
            b0 += q * *x0_ptr.add(x_offset + i);
            b1 += q * *x1_ptr.add(x_offset + i);
            b2 += q * *x2_ptr.add(x_offset + i);
            b3 += q * *x3_ptr.add(x_offset + i);
        }
        s0 += d * b0;
        s1 += d * b1;
        s2 += d * b2;
        s3 += d * b3;
    }

    [s0, s1, s2, s3]
}}

fn vec_dot_q8_0_4tok_scalar(
    w_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [f32; 4] {
    let cols = x0.len();
    let n_blocks = cols / 32;
    let mut total_sum0 = 0.0f32;
    let mut total_sum1 = 0.0f32;
    let mut total_sum2 = 0.0f32;
    let mut total_sum3 = 0.0f32;

    for b in 0..n_blocks {
        let b_bytes = &w_bytes[b * 34..(b + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([b_bytes[0], b_bytes[1]]));
        let qs = &b_bytes[2..34];
        let x0_sub = &x0[b * 32..(b + 1) * 32];
        let x1_sub = &x1[b * 32..(b + 1) * 32];
        let x2_sub = &x2[b * 32..(b + 1) * 32];
        let x3_sub = &x3[b * 32..(b + 1) * 32];

        let mut b0 = 0.0f32;
        let mut b1 = 0.0f32;
        let mut b2 = 0.0f32;
        let mut b3 = 0.0f32;
        for i in 0..32 {
            let q = qs[i] as i8 as f32;
            b0 += q * x0_sub[i];
            b1 += q * x1_sub[i];
            b2 += q * x2_sub[i];
            b3 += q * x3_sub[i];
        }
        total_sum0 += d * b0;
        total_sum1 += d * b1;
        total_sum2 += d * b2;
        total_sum3 += d * b3;
    }

    let rem = cols % 32;
    if rem > 0 {
        let b_bytes = &w_bytes[n_blocks * 34..(n_blocks + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([b_bytes[0], b_bytes[1]]));
        let qs = &b_bytes[2..34];
        let x0_sub = &x0[n_blocks * 32..cols];
        let x1_sub = &x1[n_blocks * 32..cols];
        let x2_sub = &x2[n_blocks * 32..cols];
        let x3_sub = &x3[n_blocks * 32..cols];

        let mut b0 = 0.0f32;
        let mut b1 = 0.0f32;
        let mut b2 = 0.0f32;
        let mut b3 = 0.0f32;
        for i in 0..rem {
            let q = qs[i] as i8 as f32;
            b0 += q * x0_sub[i];
            b1 += q * x1_sub[i];
            b2 += q * x2_sub[i];
            b3 += q * x3_sub[i];
        }
        total_sum0 += d * b0;
        total_sum1 += d * b1;
        total_sum2 += d * b2;
        total_sum3 += d * b3;
    }

    [total_sum0, total_sum1, total_sum2, total_sum3]
}

/// 2D Register-tiled micro-kernel (MR=3 rows, NR=4 tokens) for Q8_0 weights against FP32 activations.
/// Employs parallel tree FMA across 4 token streams to halve critical-path latency.
pub fn gemm_ukernel_q8_0_3r_4t(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [[f32; 4]; 3] {
    let cols = x0.len();
    assert!(
        w0_bytes.len() >= cols.div_ceil(32) * 34
            && w1_bytes.len() >= cols.div_ceil(32) * 34
            && w2_bytes.len() >= cols.div_ceil(32) * 34,
        "w_bytes length smaller than required for Q8_0 ukernel"
    );
    assert!(
        x1.len() >= cols && x2.len() >= cols && x3.len() >= cols,
        "Activation dimension mismatch for Q8_0 ukernel"
    );
    crate::simd_dispatch!(has_avx2() && has_fma() && has_f16c() && cols >= 32, gemm_ukernel_q8_0_3r_4t_avx2(w0_bytes, w1_bytes, w2_bytes, x0, x1, x2, x3));
    gemm_ukernel_q8_0_3r_4t_scalar(w0_bytes, w1_bytes, w2_bytes, x0, x1, x2, x3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
// SAFETY: Caller ensures AVX2, FMA, and F16C are available, Q8_0 weight rows and input data cover the requested columns, and output storage is valid and non-aliasing.
unsafe fn gemm_ukernel_q8_0_3r_4t_avx2(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [[f32; 4]; 3] {
    // SAFETY: Caller guarantees AVX2+FMA+F16C and matching Q8_0 row / `x0..x3` lengths.
    unsafe {
    let cols = x0.len();
    let n_blocks = cols / 32;

    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c02 = _mm256_setzero_ps();
    let mut c03 = _mm256_setzero_ps();

    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c12 = _mm256_setzero_ps();
    let mut c13 = _mm256_setzero_ps();

    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c22 = _mm256_setzero_ps();
    let mut c23 = _mm256_setzero_ps();

    let w0_ptr = w0_bytes.as_ptr();
    let w1_ptr = w1_bytes.as_ptr();
    let w2_ptr = w2_bytes.as_ptr();

    let x0_ptr = x0.as_ptr();
    let x1_ptr = x1.as_ptr();
    let x2_ptr = x2.as_ptr();
    let x3_ptr = x3.as_ptr();

    for b in 0..n_blocks {
        let b_offset = b * 34;
        let x_offset = b * 32;

        let d0_f16 = u16::from_le_bytes([*w0_ptr.add(b_offset), *w0_ptr.add(b_offset + 1)]);
        let d1_f16 = u16::from_le_bytes([*w1_ptr.add(b_offset), *w1_ptr.add(b_offset + 1)]);
        let d2_f16 = u16::from_le_bytes([*w2_ptr.add(b_offset), *w2_ptr.add(b_offset + 1)]);

        let d0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d0_f16 as i32)));
        let d1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d1_f16 as i32)));
        let d2 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d2_f16 as i32)));

        let d0_vec = _mm256_set1_ps(d0);
        let d1_vec = _mm256_set1_ps(d1);
        let d2_vec = _mm256_set1_ps(d2);

        let x0_0 = _mm256_loadu_ps(x0_ptr.add(x_offset));
        let x0_1 = _mm256_loadu_ps(x0_ptr.add(x_offset + 8));
        let x0_2 = _mm256_loadu_ps(x0_ptr.add(x_offset + 16));
        let x0_3 = _mm256_loadu_ps(x0_ptr.add(x_offset + 24));

        let x1_0 = _mm256_loadu_ps(x1_ptr.add(x_offset));
        let x1_1 = _mm256_loadu_ps(x1_ptr.add(x_offset + 8));
        let x1_2 = _mm256_loadu_ps(x1_ptr.add(x_offset + 16));
        let x1_3 = _mm256_loadu_ps(x1_ptr.add(x_offset + 24));

        let x2_0 = _mm256_loadu_ps(x2_ptr.add(x_offset));
        let x2_1 = _mm256_loadu_ps(x2_ptr.add(x_offset + 8));
        let x2_2 = _mm256_loadu_ps(x2_ptr.add(x_offset + 16));
        let x2_3 = _mm256_loadu_ps(x2_ptr.add(x_offset + 24));

        let x3_0 = _mm256_loadu_ps(x3_ptr.add(x_offset));
        let x3_1 = _mm256_loadu_ps(x3_ptr.add(x_offset + 8));
        let x3_2 = _mm256_loadu_ps(x3_ptr.add(x_offset + 16));
        let x3_3 = _mm256_loadu_ps(x3_ptr.add(x_offset + 24));

        let qs0_ptr = w0_ptr.add(b_offset + 2);
        let q_lo0 = _mm_loadu_si128(qs0_ptr as *const __m128i);
        let q_hi0 = _mm_loadu_si128(qs0_ptr.add(16) as *const __m128i);
        let q0_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo0));
        let q0_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo0, 8)));
        let q0_2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi0));
        let q0_3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi0, 8)));

        let b0_0 = _mm256_add_ps(_mm256_fmadd_ps(q0_0, x0_0, _mm256_mul_ps(q0_1, x0_1)), _mm256_fmadd_ps(q0_2, x0_2, _mm256_mul_ps(q0_3, x0_3)));
        let b0_1 = _mm256_add_ps(_mm256_fmadd_ps(q0_0, x1_0, _mm256_mul_ps(q0_1, x1_1)), _mm256_fmadd_ps(q0_2, x1_2, _mm256_mul_ps(q0_3, x1_3)));
        let b0_2 = _mm256_add_ps(_mm256_fmadd_ps(q0_0, x2_0, _mm256_mul_ps(q0_1, x2_1)), _mm256_fmadd_ps(q0_2, x2_2, _mm256_mul_ps(q0_3, x2_3)));
        let b0_3 = _mm256_add_ps(_mm256_fmadd_ps(q0_0, x3_0, _mm256_mul_ps(q0_1, x3_1)), _mm256_fmadd_ps(q0_2, x3_2, _mm256_mul_ps(q0_3, x3_3)));

        c00 = _mm256_fmadd_ps(b0_0, d0_vec, c00);
        c01 = _mm256_fmadd_ps(b0_1, d0_vec, c01);
        c02 = _mm256_fmadd_ps(b0_2, d0_vec, c02);
        c03 = _mm256_fmadd_ps(b0_3, d0_vec, c03);

        let qs1_ptr = w1_ptr.add(b_offset + 2);
        let q_lo1 = _mm_loadu_si128(qs1_ptr as *const __m128i);
        let q_hi1 = _mm_loadu_si128(qs1_ptr.add(16) as *const __m128i);
        let q1_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo1));
        let q1_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo1, 8)));
        let q1_2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi1));
        let q1_3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi1, 8)));

        let b1_0 = _mm256_add_ps(_mm256_fmadd_ps(q1_0, x0_0, _mm256_mul_ps(q1_1, x0_1)), _mm256_fmadd_ps(q1_2, x0_2, _mm256_mul_ps(q1_3, x0_3)));
        let b1_1 = _mm256_add_ps(_mm256_fmadd_ps(q1_0, x1_0, _mm256_mul_ps(q1_1, x1_1)), _mm256_fmadd_ps(q1_2, x1_2, _mm256_mul_ps(q1_3, x1_3)));
        let b1_2 = _mm256_add_ps(_mm256_fmadd_ps(q1_0, x2_0, _mm256_mul_ps(q1_1, x2_1)), _mm256_fmadd_ps(q1_2, x2_2, _mm256_mul_ps(q1_3, x2_3)));
        let b1_3 = _mm256_add_ps(_mm256_fmadd_ps(q1_0, x3_0, _mm256_mul_ps(q1_1, x3_1)), _mm256_fmadd_ps(q1_2, x3_2, _mm256_mul_ps(q1_3, x3_3)));

        c10 = _mm256_fmadd_ps(b1_0, d1_vec, c10);
        c11 = _mm256_fmadd_ps(b1_1, d1_vec, c11);
        c12 = _mm256_fmadd_ps(b1_2, d1_vec, c12);
        c13 = _mm256_fmadd_ps(b1_3, d1_vec, c13);

        let qs2_ptr = w2_ptr.add(b_offset + 2);
        let q_lo2 = _mm_loadu_si128(qs2_ptr as *const __m128i);
        let q_hi2 = _mm_loadu_si128(qs2_ptr.add(16) as *const __m128i);
        let q2_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo2));
        let q2_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo2, 8)));
        let q2_2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi2));
        let q2_3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi2, 8)));

        let b2_0 = _mm256_add_ps(_mm256_fmadd_ps(q2_0, x0_0, _mm256_mul_ps(q2_1, x0_1)), _mm256_fmadd_ps(q2_2, x0_2, _mm256_mul_ps(q2_3, x0_3)));
        let b2_1 = _mm256_add_ps(_mm256_fmadd_ps(q2_0, x1_0, _mm256_mul_ps(q2_1, x1_1)), _mm256_fmadd_ps(q2_2, x1_2, _mm256_mul_ps(q2_3, x1_3)));
        let b2_2 = _mm256_add_ps(_mm256_fmadd_ps(q2_0, x2_0, _mm256_mul_ps(q2_1, x2_1)), _mm256_fmadd_ps(q2_2, x2_2, _mm256_mul_ps(q2_3, x2_3)));
        let b2_3 = _mm256_add_ps(_mm256_fmadd_ps(q2_0, x3_0, _mm256_mul_ps(q2_1, x3_1)), _mm256_fmadd_ps(q2_2, x3_2, _mm256_mul_ps(q2_3, x3_3)));

        c20 = _mm256_fmadd_ps(b2_0, d2_vec, c20);
        c21 = _mm256_fmadd_ps(b2_1, d2_vec, c21);
        c22 = _mm256_fmadd_ps(b2_2, d2_vec, c22);
        c23 = _mm256_fmadd_ps(b2_3, d2_vec, c23);
    }

    let mut res = [
        [hsum256_ps(c00), hsum256_ps(c01), hsum256_ps(c02), hsum256_ps(c03)],
        [hsum256_ps(c10), hsum256_ps(c11), hsum256_ps(c12), hsum256_ps(c13)],
        [hsum256_ps(c20), hsum256_ps(c21), hsum256_ps(c22), hsum256_ps(c23)],
    ];

    let rem = cols % 32;
    if rem > 0 {
        let b_offset = n_blocks * 34;
        let x_offset = n_blocks * 32;

        let d0_f16 = u16::from_le_bytes([*w0_ptr.add(b_offset), *w0_ptr.add(b_offset + 1)]);
        let d1_f16 = u16::from_le_bytes([*w1_ptr.add(b_offset), *w1_ptr.add(b_offset + 1)]);
        let d2_f16 = u16::from_le_bytes([*w2_ptr.add(b_offset), *w2_ptr.add(b_offset + 1)]);

        let d0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d0_f16 as i32)));
        let d1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d1_f16 as i32)));
        let d2 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d2_f16 as i32)));

        let qs0_ptr = w0_ptr.add(b_offset + 2);
        let qs1_ptr = w1_ptr.add(b_offset + 2);
        let qs2_ptr = w2_ptr.add(b_offset + 2);

        let mut r0 = [0.0f32; 4];
        let mut r1 = [0.0f32; 4];
        let mut r2 = [0.0f32; 4];

        for i in 0..rem {
            let q0 = *qs0_ptr.add(i) as i8 as f32;
            let q1 = *qs1_ptr.add(i) as i8 as f32;
            let q2 = *qs2_ptr.add(i) as i8 as f32;

            let v0 = *x0_ptr.add(x_offset + i);
            let v1 = *x1_ptr.add(x_offset + i);
            let v2 = *x2_ptr.add(x_offset + i);
            let v3 = *x3_ptr.add(x_offset + i);

            r0[0] += q0 * v0;
            r0[1] += q0 * v1;
            r0[2] += q0 * v2;
            r0[3] += q0 * v3;

            r1[0] += q1 * v0;
            r1[1] += q1 * v1;
            r1[2] += q1 * v2;
            r1[3] += q1 * v3;

            r2[0] += q2 * v0;
            r2[1] += q2 * v1;
            r2[2] += q2 * v2;
            r2[3] += q2 * v3;
        }

        res[0][0] += d0 * r0[0];
        res[0][1] += d0 * r0[1];
        res[0][2] += d0 * r0[2];
        res[0][3] += d0 * r0[3];

        res[1][0] += d1 * r1[0];
        res[1][1] += d1 * r1[1];
        res[1][2] += d1 * r1[2];
        res[1][3] += d1 * r1[3];

        res[2][0] += d2 * r2[0];
        res[2][1] += d2 * r2[1];
        res[2][2] += d2 * r2[2];
        res[2][3] += d2 * r2[3];
    }

    res
}}

fn gemm_ukernel_q8_0_3r_4t_scalar(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [[f32; 4]; 3] {
    [
        vec_dot_q8_0_4tok_scalar(w0_bytes, x0, x1, x2, x3),
        vec_dot_q8_0_4tok_scalar(w1_bytes, x0, x1, x2, x3),
        vec_dot_q8_0_4tok_scalar(w2_bytes, x0, x1, x2, x3),
    ]
}

pub fn vec_dot_q4_0(w_bytes: &[u8], x_f32: &[f32]) -> f32 {
    let cols = x_f32.len();
    assert!(
        w_bytes.len() >= cols.div_ceil(32) * 18,
        "w_bytes length {} smaller than required {}",
        w_bytes.len(),
        cols.div_ceil(32) * 18
    );
    crate::simd_dispatch!(has_avx2() && has_fma() && has_f16c() && cols >= 32, vec_dot_q4_0_avx2_fma(w_bytes, x_f32));
    vec_dot_q4_0_scalar(w_bytes, x_f32)
}

fn vec_dot_q4_0_scalar(w_bytes: &[u8], x_f32: &[f32]) -> f32 {
    let cols = x_f32.len();
    let n_blocks = cols / 32;
    let mut total_sum = 0.0f32;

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
        total_sum += d * block_sum;
    }

    let rem = cols % 32;
    if rem > 0 {
        let b_bytes = &w_bytes[n_blocks * 18..(n_blocks + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([b_bytes[0], b_bytes[1]]));
        let qs = &b_bytes[2..18];
        let x_sub = &x_f32[n_blocks * 32..cols];

        let mut rem_sum = 0.0f32;
        for k in 0..rem {
            let q = if k < 16 {
                (qs[k] & 0x0F) as i8 - 8
            } else {
                (qs[k - 16] >> 4) as i8 - 8
            };
            rem_sum += (q as f32) * x_sub[k];
        }
        total_sum += d * rem_sum;
    }

    total_sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
// SAFETY: dot-product kernel. Inputs are the same logical length (the caller truncates both slices to `n`); `w_bytes` carries a whole run of records of the given type (byte layout enforced by the record type); CPU features for this variant are pinned by the dispatch chain above (and by rustflags +avx2,+fma baseline). Loads stay inside the passed slices; the only mutability is none (read-only).
unsafe fn vec_dot_q4_0_avx2_fma(w_bytes: &[u8], x_f32: &[f32]) -> f32 { unsafe {
    let cols = x_f32.len();
    let n_blocks = cols / 32;
    let mut total_acc = _mm256_setzero_ps();

    let mask_0f = _mm_set1_epi8(0x0F);
    let offset_8 = _mm_set1_epi8(8);

    let w_ptr = w_bytes.as_ptr();
    let x_ptr = x_f32.as_ptr();

    for b in 0..n_blocks {
        let b_offset = b * 18;
        let d_f16 = u16::from_le_bytes([*w_ptr.add(b_offset), *w_ptr.add(b_offset + 1)]);
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_f16 as i32)));
        let d_vec = _mm256_set1_ps(d);

        let qs_ptr = w_ptr.add(b_offset + 2);
        let x_b_ptr = x_ptr.add(b * 32);

        let raw_qs = _mm_loadu_si128(qs_ptr as *const __m128i);

        let lo_nib = _mm_and_si128(raw_qs, mask_0f);
        let lo_signed = _mm_sub_epi8(lo_nib, offset_8);

        let hi_shifted = _mm_srli_epi16(raw_qs, 4);
        let hi_nib = _mm_and_si128(hi_shifted, mask_0f);
        let hi_signed = _mm_sub_epi8(hi_nib, offset_8);

        let q0_i32 = _mm256_cvtepi8_epi32(lo_signed);
        let q0_f32 = _mm256_cvtepi32_ps(q0_i32);
        let x0 = _mm256_loadu_ps(x_b_ptr);
        let mut blk_acc = _mm256_mul_ps(q0_f32, x0);

        let q1_i32 = _mm256_cvtepi8_epi32(_mm_srli_si128(lo_signed, 8));
        let q1_f32 = _mm256_cvtepi32_ps(q1_i32);
        let x1 = _mm256_loadu_ps(x_b_ptr.add(8));
        blk_acc = _mm256_fmadd_ps(q1_f32, x1, blk_acc);

        let q2_i32 = _mm256_cvtepi8_epi32(hi_signed);
        let q2_f32 = _mm256_cvtepi32_ps(q2_i32);
        let x2 = _mm256_loadu_ps(x_b_ptr.add(16));
        blk_acc = _mm256_fmadd_ps(q2_f32, x2, blk_acc);

        let q3_i32 = _mm256_cvtepi8_epi32(_mm_srli_si128(hi_signed, 8));
        let q3_f32 = _mm256_cvtepi32_ps(q3_i32);
        let x3 = _mm256_loadu_ps(x_b_ptr.add(24));
        blk_acc = _mm256_fmadd_ps(q3_f32, x3, blk_acc);

        total_acc = _mm256_fmadd_ps(blk_acc, d_vec, total_acc);
    }

    let mut total = hsum256_ps(total_acc);
    let rem = cols % 32;
    if rem > 0 {
        let b_offset = n_blocks * 18;
        let d_f16 = u16::from_le_bytes([*w_ptr.add(b_offset), *w_ptr.add(b_offset + 1)]);
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_f16 as i32)));
        let qs_ptr = w_ptr.add(b_offset + 2);
        let x_b_ptr = x_ptr.add(n_blocks * 32);

        let mut rem_sum = 0.0f32;
        for k in 0..rem {
            let q = if k < 16 {
                (*qs_ptr.add(k) & 0x0F) as i8 - 8
            } else {
                (*qs_ptr.add(k - 16) >> 4) as i8 - 8
            };
            rem_sum += (q as f32) * (*x_b_ptr.add(k));
        }
        total += d * rem_sum;
    }

    total
}}

/// Computes simultaneous dot-products of 1 weight row (`Q4_0`) against 4 activation vectors (`f32`).
pub fn vec_dot_q4_0_4tok(
    w_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [f32; 4] {
    let cols = x0.len();
    assert!(
        w_bytes.len() >= cols.div_ceil(32) * 18,
        "w_bytes length {} smaller than required {}",
        w_bytes.len(),
        cols.div_ceil(32) * 18
    );
    assert!(
        x1.len() >= cols && x2.len() >= cols && x3.len() >= cols,
        "Activation vector dimension mismatch"
    );
    crate::simd_dispatch!(has_avx2() && has_fma() && has_f16c() && cols >= 32, vec_dot_q4_0_4tok_avx2_fma(w_bytes, x0, x1, x2, x3));
    vec_dot_q4_0_4tok_scalar(w_bytes, x0, x1, x2, x3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
// SAFETY: dot-product kernel. Inputs are the same logical length (the caller truncates both slices to `n`); `w_bytes` carries a whole run of records of the given type (byte layout enforced by the record type); CPU features for this variant are pinned by the dispatch chain above (and by rustflags +avx2,+fma baseline). Loads stay inside the passed slices; the only mutability is none (read-only).
unsafe fn vec_dot_q4_0_4tok_avx2_fma(
    w_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [f32; 4] {
    // SAFETY: Caller guarantees AVX2+FMA+F16C and matching Q4_0 / `x0..x3` lengths.
    unsafe {
    let cols = x0.len();
    let n_blocks = cols / 32;
    let mut total_acc0 = _mm256_setzero_ps();
    let mut total_acc1 = _mm256_setzero_ps();
    let mut total_acc2 = _mm256_setzero_ps();
    let mut total_acc3 = _mm256_setzero_ps();

    let mask_0f = _mm_set1_epi8(0x0F);
    let offset_8 = _mm_set1_epi8(8);

    let w_ptr = w_bytes.as_ptr();
    let x0_ptr = x0.as_ptr();
    let x1_ptr = x1.as_ptr();
    let x2_ptr = x2.as_ptr();
    let x3_ptr = x3.as_ptr();

    for b in 0..n_blocks {
        let b_offset = b * 18;
        let d_f16 = u16::from_le_bytes([*w_ptr.add(b_offset), *w_ptr.add(b_offset + 1)]);
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_f16 as i32)));
        let d_vec = _mm256_set1_ps(d);

        let qs_ptr = w_ptr.add(b_offset + 2);
        let x_offset = b * 32;

        let raw_qs = _mm_loadu_si128(qs_ptr as *const __m128i);

        let lo_nib = _mm_and_si128(raw_qs, mask_0f);
        let lo_signed = _mm_sub_epi8(lo_nib, offset_8);

        let hi_shifted = _mm_srli_epi16(raw_qs, 4);
        let hi_nib = _mm_and_si128(hi_shifted, mask_0f);
        let hi_signed = _mm_sub_epi8(hi_nib, offset_8);

        let q0_i32 = _mm256_cvtepi8_epi32(lo_signed);
        let q0_f32 = _mm256_cvtepi32_ps(q0_i32);

        let q1_i32 = _mm256_cvtepi8_epi32(_mm_srli_si128(lo_signed, 8));
        let q1_f32 = _mm256_cvtepi32_ps(q1_i32);

        let q2_i32 = _mm256_cvtepi8_epi32(hi_signed);
        let q2_f32 = _mm256_cvtepi32_ps(q2_i32);

        let q3_i32 = _mm256_cvtepi8_epi32(_mm_srli_si128(hi_signed, 8));
        let q3_f32 = _mm256_cvtepi32_ps(q3_i32);

        // Token 0
        let b0 = _mm256_add_ps(
            _mm256_fmadd_ps(q0_f32, _mm256_loadu_ps(x0_ptr.add(x_offset)), _mm256_mul_ps(q1_f32, _mm256_loadu_ps(x0_ptr.add(x_offset + 8)))),
            _mm256_fmadd_ps(q2_f32, _mm256_loadu_ps(x0_ptr.add(x_offset + 16)), _mm256_mul_ps(q3_f32, _mm256_loadu_ps(x0_ptr.add(x_offset + 24)))),
        );
        total_acc0 = _mm256_fmadd_ps(b0, d_vec, total_acc0);

        // Token 1
        let b1 = _mm256_add_ps(
            _mm256_fmadd_ps(q0_f32, _mm256_loadu_ps(x1_ptr.add(x_offset)), _mm256_mul_ps(q1_f32, _mm256_loadu_ps(x1_ptr.add(x_offset + 8)))),
            _mm256_fmadd_ps(q2_f32, _mm256_loadu_ps(x1_ptr.add(x_offset + 16)), _mm256_mul_ps(q3_f32, _mm256_loadu_ps(x1_ptr.add(x_offset + 24)))),
        );
        total_acc1 = _mm256_fmadd_ps(b1, d_vec, total_acc1);

        // Token 2
        let b2 = _mm256_add_ps(
            _mm256_fmadd_ps(q0_f32, _mm256_loadu_ps(x2_ptr.add(x_offset)), _mm256_mul_ps(q1_f32, _mm256_loadu_ps(x2_ptr.add(x_offset + 8)))),
            _mm256_fmadd_ps(q2_f32, _mm256_loadu_ps(x2_ptr.add(x_offset + 16)), _mm256_mul_ps(q3_f32, _mm256_loadu_ps(x2_ptr.add(x_offset + 24)))),
        );
        total_acc2 = _mm256_fmadd_ps(b2, d_vec, total_acc2);

        // Token 3
        let b3 = _mm256_add_ps(
            _mm256_fmadd_ps(q0_f32, _mm256_loadu_ps(x3_ptr.add(x_offset)), _mm256_mul_ps(q1_f32, _mm256_loadu_ps(x3_ptr.add(x_offset + 8)))),
            _mm256_fmadd_ps(q2_f32, _mm256_loadu_ps(x3_ptr.add(x_offset + 16)), _mm256_mul_ps(q3_f32, _mm256_loadu_ps(x3_ptr.add(x_offset + 24)))),
        );
        total_acc3 = _mm256_fmadd_ps(b3, d_vec, total_acc3);
    }

    let mut s0 = hsum256_ps(total_acc0);
    let mut s1 = hsum256_ps(total_acc1);
    let mut s2 = hsum256_ps(total_acc2);
    let mut s3 = hsum256_ps(total_acc3);

    let rem = cols % 32;
    if rem > 0 {
        let b_offset = n_blocks * 18;
        let d_f16 = u16::from_le_bytes([*w_ptr.add(b_offset), *w_ptr.add(b_offset + 1)]);
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_f16 as i32)));
        let qs_ptr = w_ptr.add(b_offset + 2);
        let x_offset = n_blocks * 32;

        let mut b0 = 0.0f32;
        let mut b1 = 0.0f32;
        let mut b2 = 0.0f32;
        let mut b3 = 0.0f32;
        for k in 0..rem {
            let q = if k < 16 {
                (*qs_ptr.add(k) & 0x0F) as i8 - 8
            } else {
                (*qs_ptr.add(k - 16) >> 4) as i8 - 8
            } as f32;
            b0 += q * *x0_ptr.add(x_offset + k);
            b1 += q * *x1_ptr.add(x_offset + k);
            b2 += q * *x2_ptr.add(x_offset + k);
            b3 += q * *x3_ptr.add(x_offset + k);
        }
        s0 += d * b0;
        s1 += d * b1;
        s2 += d * b2;
        s3 += d * b3;
    }

    [s0, s1, s2, s3]
}}

fn vec_dot_q4_0_4tok_scalar(
    w_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [f32; 4] {
    let cols = x0.len();
    let n_blocks = cols / 32;
    let mut total_sum0 = 0.0f32;
    let mut total_sum1 = 0.0f32;
    let mut total_sum2 = 0.0f32;
    let mut total_sum3 = 0.0f32;

    for b in 0..n_blocks {
        let b_bytes = &w_bytes[b * 18..(b + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([b_bytes[0], b_bytes[1]]));
        let qs = &b_bytes[2..18];
        let x0_sub = &x0[b * 32..(b + 1) * 32];
        let x1_sub = &x1[b * 32..(b + 1) * 32];
        let x2_sub = &x2[b * 32..(b + 1) * 32];
        let x3_sub = &x3[b * 32..(b + 1) * 32];

        let mut b0 = 0.0f32;
        let mut b1 = 0.0f32;
        let mut b2 = 0.0f32;
        let mut b3 = 0.0f32;
        for i in 0..16 {
            let v = qs[i];
            let q0 = ((v & 0x0F) as i8 - 8) as f32;
            let q1 = ((v >> 4) as i8 - 8) as f32;

            b0 += q0 * x0_sub[i] + q1 * x0_sub[i + 16];
            b1 += q0 * x1_sub[i] + q1 * x1_sub[i + 16];
            b2 += q0 * x2_sub[i] + q1 * x2_sub[i + 16];
            b3 += q0 * x3_sub[i] + q1 * x3_sub[i + 16];
        }
        total_sum0 += d * b0;
        total_sum1 += d * b1;
        total_sum2 += d * b2;
        total_sum3 += d * b3;
    }

    let rem = cols % 32;
    if rem > 0 {
        let b_bytes = &w_bytes[n_blocks * 18..(n_blocks + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([b_bytes[0], b_bytes[1]]));
        let qs = &b_bytes[2..18];
        let x0_sub = &x0[n_blocks * 32..cols];
        let x1_sub = &x1[n_blocks * 32..cols];
        let x2_sub = &x2[n_blocks * 32..cols];
        let x3_sub = &x3[n_blocks * 32..cols];

        let mut b0 = 0.0f32;
        let mut b1 = 0.0f32;
        let mut b2 = 0.0f32;
        let mut b3 = 0.0f32;
        for k in 0..rem {
            let q = if k < 16 {
                (qs[k] & 0x0F) as i8 - 8
            } else {
                (qs[k - 16] >> 4) as i8 - 8
            } as f32;
            b0 += q * x0_sub[k];
            b1 += q * x1_sub[k];
            b2 += q * x2_sub[k];
            b3 += q * x3_sub[k];
        }
        total_sum0 += d * b0;
        total_sum1 += d * b1;
        total_sum2 += d * b2;
        total_sum3 += d * b3;
    }

    [total_sum0, total_sum1, total_sum2, total_sum3]
}

/// 2D Register-tiled micro-kernel (MR=3 rows, NR=4 tokens) for Q4_0 weights against FP32 activations.
/// Employs parallel tree FMA across 4 token streams to halve critical-path latency.
pub fn gemm_ukernel_q4_0_3r_4t(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [[f32; 4]; 3] {
    let cols = x0.len();
    assert!(
        w0_bytes.len() >= cols.div_ceil(32) * 18
            && w1_bytes.len() >= cols.div_ceil(32) * 18
            && w2_bytes.len() >= cols.div_ceil(32) * 18,
        "w_bytes length smaller than required for Q4_0 ukernel"
    );
    assert!(
        x1.len() >= cols && x2.len() >= cols && x3.len() >= cols,
        "Activation dimension mismatch for Q4_0 ukernel"
    );
    crate::simd_dispatch!(has_avx2() && has_fma() && has_f16c() && cols >= 32, gemm_ukernel_q4_0_3r_4t_avx2(w0_bytes, w1_bytes, w2_bytes, x0, x1, x2, x3));
    gemm_ukernel_q4_0_3r_4t_scalar(w0_bytes, w1_bytes, w2_bytes, x0, x1, x2, x3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
// SAFETY: Caller ensures AVX2, FMA, and F16C are available, Q4_0 weight rows and input data cover the requested columns, and output storage is valid and non-aliasing.
unsafe fn gemm_ukernel_q4_0_3r_4t_avx2(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [[f32; 4]; 3] {
    // SAFETY: Caller guarantees AVX2+FMA+F16C and matching Q4_0 / `x0..x3` lengths.
    unsafe {
    let cols = x0.len();
    let n_blocks = cols / 32;

    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c02 = _mm256_setzero_ps();
    let mut c03 = _mm256_setzero_ps();

    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c12 = _mm256_setzero_ps();
    let mut c13 = _mm256_setzero_ps();

    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c22 = _mm256_setzero_ps();
    let mut c23 = _mm256_setzero_ps();

    let mask_0f = _mm_set1_epi8(0x0F);
    let offset_8 = _mm_set1_epi8(8);

    let w0_ptr = w0_bytes.as_ptr();
    let w1_ptr = w1_bytes.as_ptr();
    let w2_ptr = w2_bytes.as_ptr();

    let x0_ptr = x0.as_ptr();
    let x1_ptr = x1.as_ptr();
    let x2_ptr = x2.as_ptr();
    let x3_ptr = x3.as_ptr();

    for b in 0..n_blocks {
        let b_offset = b * 18;
        let x_offset = b * 32;

        let d0_f16 = u16::from_le_bytes([*w0_ptr.add(b_offset), *w0_ptr.add(b_offset + 1)]);
        let d1_f16 = u16::from_le_bytes([*w1_ptr.add(b_offset), *w1_ptr.add(b_offset + 1)]);
        let d2_f16 = u16::from_le_bytes([*w2_ptr.add(b_offset), *w2_ptr.add(b_offset + 1)]);

        let d0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d0_f16 as i32)));
        let d1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d1_f16 as i32)));
        let d2 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d2_f16 as i32)));

        let d0_vec = _mm256_set1_ps(d0);
        let d1_vec = _mm256_set1_ps(d1);
        let d2_vec = _mm256_set1_ps(d2);

        let x0_0 = _mm256_loadu_ps(x0_ptr.add(x_offset));
        let x0_1 = _mm256_loadu_ps(x0_ptr.add(x_offset + 8));
        let x0_2 = _mm256_loadu_ps(x0_ptr.add(x_offset + 16));
        let x0_3 = _mm256_loadu_ps(x0_ptr.add(x_offset + 24));

        let x1_0 = _mm256_loadu_ps(x1_ptr.add(x_offset));
        let x1_1 = _mm256_loadu_ps(x1_ptr.add(x_offset + 8));
        let x1_2 = _mm256_loadu_ps(x1_ptr.add(x_offset + 16));
        let x1_3 = _mm256_loadu_ps(x1_ptr.add(x_offset + 24));

        let x2_0 = _mm256_loadu_ps(x2_ptr.add(x_offset));
        let x2_1 = _mm256_loadu_ps(x2_ptr.add(x_offset + 8));
        let x2_2 = _mm256_loadu_ps(x2_ptr.add(x_offset + 16));
        let x2_3 = _mm256_loadu_ps(x2_ptr.add(x_offset + 24));

        let x3_0 = _mm256_loadu_ps(x3_ptr.add(x_offset));
        let x3_1 = _mm256_loadu_ps(x3_ptr.add(x_offset + 8));
        let x3_2 = _mm256_loadu_ps(x3_ptr.add(x_offset + 16));
        let x3_3 = _mm256_loadu_ps(x3_ptr.add(x_offset + 24));

        // Row 0 quants
        let qs0_ptr = w0_ptr.add(b_offset + 2);
        let raw0 = _mm_loadu_si128(qs0_ptr as *const __m128i);
        let lo0 = _mm_sub_epi8(_mm_and_si128(raw0, mask_0f), offset_8);
        let hi0 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw0, 4), mask_0f), offset_8);
        let q0_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0));
        let q0_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8)));
        let q0_2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0));
        let q0_3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8)));

        let b0_0 = _mm256_add_ps(_mm256_fmadd_ps(q0_0, x0_0, _mm256_mul_ps(q0_1, x0_1)), _mm256_fmadd_ps(q0_2, x0_2, _mm256_mul_ps(q0_3, x0_3)));
        let b0_1 = _mm256_add_ps(_mm256_fmadd_ps(q0_0, x1_0, _mm256_mul_ps(q0_1, x1_1)), _mm256_fmadd_ps(q0_2, x1_2, _mm256_mul_ps(q0_3, x1_3)));
        let b0_2 = _mm256_add_ps(_mm256_fmadd_ps(q0_0, x2_0, _mm256_mul_ps(q0_1, x2_1)), _mm256_fmadd_ps(q0_2, x2_2, _mm256_mul_ps(q0_3, x2_3)));
        let b0_3 = _mm256_add_ps(_mm256_fmadd_ps(q0_0, x3_0, _mm256_mul_ps(q0_1, x3_1)), _mm256_fmadd_ps(q0_2, x3_2, _mm256_mul_ps(q0_3, x3_3)));

        c00 = _mm256_fmadd_ps(b0_0, d0_vec, c00);
        c01 = _mm256_fmadd_ps(b0_1, d0_vec, c01);
        c02 = _mm256_fmadd_ps(b0_2, d0_vec, c02);
        c03 = _mm256_fmadd_ps(b0_3, d0_vec, c03);

        // Row 1 quants
        let qs1_ptr = w1_ptr.add(b_offset + 2);
        let raw1 = _mm_loadu_si128(qs1_ptr as *const __m128i);
        let lo1 = _mm_sub_epi8(_mm_and_si128(raw1, mask_0f), offset_8);
        let hi1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw1, 4), mask_0f), offset_8);
        let q1_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1));
        let q1_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo1, 8)));
        let q1_2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1));
        let q1_3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi1, 8)));

        let b1_0 = _mm256_add_ps(_mm256_fmadd_ps(q1_0, x0_0, _mm256_mul_ps(q1_1, x0_1)), _mm256_fmadd_ps(q1_2, x0_2, _mm256_mul_ps(q1_3, x0_3)));
        let b1_1 = _mm256_add_ps(_mm256_fmadd_ps(q1_0, x1_0, _mm256_mul_ps(q1_1, x1_1)), _mm256_fmadd_ps(q1_2, x1_2, _mm256_mul_ps(q1_3, x1_3)));
        let b1_2 = _mm256_add_ps(_mm256_fmadd_ps(q1_0, x2_0, _mm256_mul_ps(q1_1, x2_1)), _mm256_fmadd_ps(q1_2, x2_2, _mm256_mul_ps(q1_3, x2_3)));
        let b1_3 = _mm256_add_ps(_mm256_fmadd_ps(q1_0, x3_0, _mm256_mul_ps(q1_1, x3_1)), _mm256_fmadd_ps(q1_2, x3_2, _mm256_mul_ps(q1_3, x3_3)));

        c10 = _mm256_fmadd_ps(b1_0, d1_vec, c10);
        c11 = _mm256_fmadd_ps(b1_1, d1_vec, c11);
        c12 = _mm256_fmadd_ps(b1_2, d1_vec, c12);
        c13 = _mm256_fmadd_ps(b1_3, d1_vec, c13);

        // Row 2 quants
        let qs2_ptr = w2_ptr.add(b_offset + 2);
        let raw2 = _mm_loadu_si128(qs2_ptr as *const __m128i);
        let lo2 = _mm_sub_epi8(_mm_and_si128(raw2, mask_0f), offset_8);
        let hi2 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw2, 4), mask_0f), offset_8);
        let q2_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo2));
        let q2_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo2, 8)));
        let q2_2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi2));
        let q2_3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi2, 8)));

        let b2_0 = _mm256_add_ps(_mm256_fmadd_ps(q2_0, x0_0, _mm256_mul_ps(q2_1, x0_1)), _mm256_fmadd_ps(q2_2, x0_2, _mm256_mul_ps(q2_3, x0_3)));
        let b2_1 = _mm256_add_ps(_mm256_fmadd_ps(q2_0, x1_0, _mm256_mul_ps(q2_1, x1_1)), _mm256_fmadd_ps(q2_2, x1_2, _mm256_mul_ps(q2_3, x1_3)));
        let b2_2 = _mm256_add_ps(_mm256_fmadd_ps(q2_0, x2_0, _mm256_mul_ps(q2_1, x2_1)), _mm256_fmadd_ps(q2_2, x2_2, _mm256_mul_ps(q2_3, x2_3)));
        let b2_3 = _mm256_add_ps(_mm256_fmadd_ps(q2_0, x3_0, _mm256_mul_ps(q2_1, x3_1)), _mm256_fmadd_ps(q2_2, x3_2, _mm256_mul_ps(q2_3, x3_3)));

        c20 = _mm256_fmadd_ps(b2_0, d2_vec, c20);
        c21 = _mm256_fmadd_ps(b2_1, d2_vec, c21);
        c22 = _mm256_fmadd_ps(b2_2, d2_vec, c22);
        c23 = _mm256_fmadd_ps(b2_3, d2_vec, c23);
    }

    let mut res = [
        [hsum256_ps(c00), hsum256_ps(c01), hsum256_ps(c02), hsum256_ps(c03)],
        [hsum256_ps(c10), hsum256_ps(c11), hsum256_ps(c12), hsum256_ps(c13)],
        [hsum256_ps(c20), hsum256_ps(c21), hsum256_ps(c22), hsum256_ps(c23)],
    ];

    let rem = cols % 32;
    if rem > 0 {
        let b_offset = n_blocks * 18;
        let x_offset = n_blocks * 32;

        let d0_f16 = u16::from_le_bytes([*w0_ptr.add(b_offset), *w0_ptr.add(b_offset + 1)]);
        let d1_f16 = u16::from_le_bytes([*w1_ptr.add(b_offset), *w1_ptr.add(b_offset + 1)]);
        let d2_f16 = u16::from_le_bytes([*w2_ptr.add(b_offset), *w2_ptr.add(b_offset + 1)]);

        let d0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d0_f16 as i32)));
        let d1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d1_f16 as i32)));
        let d2 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d2_f16 as i32)));

        let qs0_ptr = w0_ptr.add(b_offset + 2);
        let qs1_ptr = w1_ptr.add(b_offset + 2);
        let qs2_ptr = w2_ptr.add(b_offset + 2);

        let mut r0 = [0.0f32; 4];
        let mut r1 = [0.0f32; 4];
        let mut r2 = [0.0f32; 4];

        for k in 0..rem {
            let q0 = if k < 16 { (*qs0_ptr.add(k) & 0x0F) as i8 - 8 } else { (*qs0_ptr.add(k - 16) >> 4) as i8 - 8 } as f32;
            let q1 = if k < 16 { (*qs1_ptr.add(k) & 0x0F) as i8 - 8 } else { (*qs1_ptr.add(k - 16) >> 4) as i8 - 8 } as f32;
            let q2 = if k < 16 { (*qs2_ptr.add(k) & 0x0F) as i8 - 8 } else { (*qs2_ptr.add(k - 16) >> 4) as i8 - 8 } as f32;

            let v0 = *x0_ptr.add(x_offset + k);
            let v1 = *x1_ptr.add(x_offset + k);
            let v2 = *x2_ptr.add(x_offset + k);
            let v3 = *x3_ptr.add(x_offset + k);

            r0[0] += q0 * v0;
            r0[1] += q0 * v1;
            r0[2] += q0 * v2;
            r0[3] += q0 * v3;

            r1[0] += q1 * v0;
            r1[1] += q1 * v1;
            r1[2] += q1 * v2;
            r1[3] += q1 * v3;

            r2[0] += q2 * v0;
            r2[1] += q2 * v1;
            r2[2] += q2 * v2;
            r2[3] += q2 * v3;
        }

        res[0][0] += d0 * r0[0];
        res[0][1] += d0 * r0[1];
        res[0][2] += d0 * r0[2];
        res[0][3] += d0 * r0[3];

        res[1][0] += d1 * r1[0];
        res[1][1] += d1 * r1[1];
        res[1][2] += d1 * r1[2];
        res[1][3] += d1 * r1[3];

        res[2][0] += d2 * r2[0];
        res[2][1] += d2 * r2[1];
        res[2][2] += d2 * r2[2];
        res[2][3] += d2 * r2[3];
    }

    res
}}

fn gemm_ukernel_q4_0_3r_4t_scalar(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [[f32; 4]; 3] {
    [
        vec_dot_q4_0_4tok_scalar(w0_bytes, x0, x1, x2, x3),
        vec_dot_q4_0_4tok_scalar(w1_bytes, x0, x1, x2, x3),
        vec_dot_q4_0_4tok_scalar(w2_bytes, x0, x1, x2, x3),
    ]
}

/// Computes dot-product for `Q4_K` quantized blocks (144 bytes per 256 elements).
pub fn vec_dot_q4_k(w_bytes: &[u8], x_f32: &[f32]) -> f32 {
    let cols = x_f32.len();
    assert!(
        w_bytes.len() >= cols.div_ceil(256) * 144,
        "w_bytes length {} smaller than required {}",
        w_bytes.len(),
        cols.div_ceil(256) * 144
    );
    let n_blocks = cols / 256;
    let mut total_sum = 0.0f32;
    let mut dequant = [0.0f32; 256];

    for b in 0..n_blocks {
        let b_bytes = &w_bytes[b * 144..(b + 1) * 144];
        // SAFETY: b_bytes spans 144 bytes matching size_of::<BlockQ4K>(), and BlockQ4K is #[repr(C, packed)] with 1-byte alignment.
        let block: &BlockQ4K = unsafe { &*(b_bytes.as_ptr() as *const BlockQ4K) };
        crate::quant::dequantize_block_q4_k(block, &mut dequant);

        let x_sub = &x_f32[b * 256..(b + 1) * 256];
        total_sum += vec_dot_f32(&dequant, x_sub);
    }

    let rem = cols % 256;
    if rem > 0 {
        let b_bytes = &w_bytes[n_blocks * 144..(n_blocks + 1) * 144];
        // SAFETY: b_bytes spans 144 bytes matching size_of::<BlockQ4K>(), and BlockQ4K is #[repr(C, packed)] with 1-byte alignment.
        let block: &BlockQ4K = unsafe { &*(b_bytes.as_ptr() as *const BlockQ4K) };
        crate::quant::dequantize_block_q4_k(block, &mut dequant);
        let x_sub = &x_f32[n_blocks * 256..cols];
        total_sum += vec_dot_f32(&dequant[..rem], x_sub);
    }

    total_sum
}

/// Computes dot-product for `Q6_K` quantized blocks (210 bytes per 256 elements).
pub fn vec_dot_q6_k(w_bytes: &[u8], x_f32: &[f32]) -> f32 {
    let cols = x_f32.len();
    assert!(
        w_bytes.len() >= cols.div_ceil(256) * 210,
        "w_bytes length {} smaller than required {}",
        w_bytes.len(),
        cols.div_ceil(256) * 210
    );
    let n_blocks = cols / 256;
    let mut total_sum = 0.0f32;
    let mut dequant = [0.0f32; 256];

    for b in 0..n_blocks {
        let b_bytes = &w_bytes[b * 210..(b + 1) * 210];
        // SAFETY: b_bytes spans 210 bytes matching size_of::<BlockQ6K>(), and BlockQ6K is #[repr(C, packed)] with 1-byte alignment.
        let block: &BlockQ6K = unsafe { &*(b_bytes.as_ptr() as *const BlockQ6K) };
        crate::quant::dequantize_block_q6_k(block, &mut dequant);

        let x_sub = &x_f32[b * 256..(b + 1) * 256];
        total_sum += vec_dot_f32(&dequant, x_sub);
    }

    let rem = cols % 256;
    if rem > 0 {
        let b_bytes = &w_bytes[n_blocks * 210..(n_blocks + 1) * 210];
        // SAFETY: b_bytes spans 210 bytes matching size_of::<BlockQ6K>(), and BlockQ6K is #[repr(C, packed)] with 1-byte alignment.
        let block: &BlockQ6K = unsafe { &*(b_bytes.as_ptr() as *const BlockQ6K) };
        crate::quant::dequantize_block_q6_k(block, &mut dequant);
        let x_sub = &x_f32[n_blocks * 256..cols];
        total_sum += vec_dot_f32(&dequant[..rem], x_sub);
    }

    total_sum
}

/// Computes dot-product between 32-bit float weights (`F32` stored as raw bytes) and `x_f32`.
///
/// Uses `_mm256_loadu_ps` directly on the byte pointer and `f32::from_le_bytes` for remainder elements,
/// guaranteeing zero UB on unaligned weight byte slices.
pub fn vec_dot_f32_bytes(w_bytes: &[u8], x_f32: &[f32]) -> f32 {
    let n = x_f32.len();
    assert!(
        w_bytes.len() >= n * 4,
        "w_bytes length {} smaller than required {}",
        w_bytes.len(),
        n * 4
    );
    crate::simd_dispatch!(has_avx2() && has_fma() && n >= 32, vec_dot_f32_bytes_avx2_fma(w_bytes, x_f32));
    vec_dot_f32_bytes_scalar(w_bytes, x_f32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: dot-product kernel. Inputs are the same logical length (the caller truncates both slices to `n`); `w_bytes` carries a whole run of records of the given type (byte layout enforced by the record type); CPU features for this variant are pinned by the dispatch chain above (and by rustflags +avx2,+fma baseline). Loads stay inside the passed slices; the only mutability is none (read-only).
unsafe fn vec_dot_f32_bytes_avx2_fma(w_bytes: &[u8], x_f32: &[f32]) -> f32 { unsafe {
    let n = x_f32.len();
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let mut sum2 = _mm256_setzero_ps();
    let mut sum3 = _mm256_setzero_ps();

    let mut i = 0;
    let w_raw = w_bytes.as_ptr();
    let x_ptr = x_f32.as_ptr();

    while i + 32 <= n {
        let w0 = _mm256_loadu_ps(w_raw.add(i * 4) as *const f32);
        let w1 = _mm256_loadu_ps(w_raw.add((i + 8) * 4) as *const f32);
        let w2 = _mm256_loadu_ps(w_raw.add((i + 16) * 4) as *const f32);
        let w3 = _mm256_loadu_ps(w_raw.add((i + 24) * 4) as *const f32);

        let x0 = _mm256_loadu_ps(x_ptr.add(i));
        let x1 = _mm256_loadu_ps(x_ptr.add(i + 8));
        let x2 = _mm256_loadu_ps(x_ptr.add(i + 16));
        let x3 = _mm256_loadu_ps(x_ptr.add(i + 24));

        sum0 = _mm256_fmadd_ps(w0, x0, sum0);
        sum1 = _mm256_fmadd_ps(w1, x1, sum1);
        sum2 = _mm256_fmadd_ps(w2, x2, sum2);
        sum3 = _mm256_fmadd_ps(w3, x3, sum3);

        i += 32;
    }

    let acc = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
    let mut total = hsum256_ps(acc);

    while i < n {
        let chunk: [u8; 4] = [
            *w_raw.add(i * 4),
            *w_raw.add(i * 4 + 1),
            *w_raw.add(i * 4 + 2),
            *w_raw.add(i * 4 + 3),
        ];
        total += f32::from_le_bytes(chunk) * (*x_ptr.add(i));
        i += 1;
    }

    total
}}

fn vec_dot_f32_bytes_scalar(w_bytes: &[u8], x_f32: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (i, &x) in x_f32.iter().enumerate() {
        let chunk: [u8; 4] = [
            w_bytes[i * 4],
            w_bytes[i * 4 + 1],
            w_bytes[i * 4 + 2],
            w_bytes[i * 4 + 3],
        ];
        sum += f32::from_le_bytes(chunk) * x;
    }
    sum
}

/// 2D Register-tiled micro-kernel (MR=3 rows, NR=4 tokens) for F32 weights against FP32 activations.
pub fn gemm_ukernel_f32_3r_4t(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [[f32; 4]; 3] {
    let n = x0.len();
    assert!(
        w0_bytes.len() >= n * 4 && w1_bytes.len() >= n * 4 && w2_bytes.len() >= n * 4,
        "w_bytes length smaller than required for F32 ukernel"
    );
    assert!(
        x1.len() >= n && x2.len() >= n && x3.len() >= n,
        "Activation dimension mismatch for F32 ukernel"
    );
    crate::simd_dispatch!(has_avx2() && has_fma() && n >= 8, gemm_ukernel_f32_3r_4t_avx2(w0_bytes, w1_bytes, w2_bytes, x0, x1, x2, x3));
    gemm_ukernel_f32_3r_4t_scalar(w0_bytes, w1_bytes, w2_bytes, x0, x1, x2, x3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller ensures AVX2 and FMA are available, F32 weight rows and input slices cover the requested columns, and output storage is valid and non-aliasing.
unsafe fn gemm_ukernel_f32_3r_4t_avx2(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [[f32; 4]; 3] {
    // SAFETY: Caller guarantees AVX2+FMA and matching `f32` row / `x0..x3` slice lengths.
    unsafe {
    let n = x0.len();
    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c02 = _mm256_setzero_ps();
    let mut c03 = _mm256_setzero_ps();

    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c12 = _mm256_setzero_ps();
    let mut c13 = _mm256_setzero_ps();

    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c22 = _mm256_setzero_ps();
    let mut c23 = _mm256_setzero_ps();

    let mut i = 0;
    let w0_ptr = w0_bytes.as_ptr() as *const f32;
    let w1_ptr = w1_bytes.as_ptr() as *const f32;
    let w2_ptr = w2_bytes.as_ptr() as *const f32;

    let x0_ptr = x0.as_ptr();
    let x1_ptr = x1.as_ptr();
    let x2_ptr = x2.as_ptr();
    let x3_ptr = x3.as_ptr();

    while i + 8 <= n {
        let w0 = _mm256_loadu_ps(w0_ptr.add(i));
        let w1 = _mm256_loadu_ps(w1_ptr.add(i));
        let w2 = _mm256_loadu_ps(w2_ptr.add(i));

        let vx0 = _mm256_loadu_ps(x0_ptr.add(i));
        c00 = _mm256_fmadd_ps(w0, vx0, c00);
        c10 = _mm256_fmadd_ps(w1, vx0, c10);
        c20 = _mm256_fmadd_ps(w2, vx0, c20);

        let vx1 = _mm256_loadu_ps(x1_ptr.add(i));
        c01 = _mm256_fmadd_ps(w0, vx1, c01);
        c11 = _mm256_fmadd_ps(w1, vx1, c11);
        c21 = _mm256_fmadd_ps(w2, vx1, c21);

        let vx2 = _mm256_loadu_ps(x2_ptr.add(i));
        c02 = _mm256_fmadd_ps(w0, vx2, c02);
        c12 = _mm256_fmadd_ps(w1, vx2, c12);
        c22 = _mm256_fmadd_ps(w2, vx2, c22);

        let vx3 = _mm256_loadu_ps(x3_ptr.add(i));
        c03 = _mm256_fmadd_ps(w0, vx3, c03);
        c13 = _mm256_fmadd_ps(w1, vx3, c13);
        c23 = _mm256_fmadd_ps(w2, vx3, c23);

        i += 8;
    }

    let mut res = [
        [hsum256_ps(c00), hsum256_ps(c01), hsum256_ps(c02), hsum256_ps(c03)],
        [hsum256_ps(c10), hsum256_ps(c11), hsum256_ps(c12), hsum256_ps(c13)],
        [hsum256_ps(c20), hsum256_ps(c21), hsum256_ps(c22), hsum256_ps(c23)],
    ];

    while i < n {
        let wf0 = f32::from_le_bytes([*w0_bytes.get_unchecked(i * 4), *w0_bytes.get_unchecked(i * 4 + 1), *w0_bytes.get_unchecked(i * 4 + 2), *w0_bytes.get_unchecked(i * 4 + 3)]);
        let wf1 = f32::from_le_bytes([*w1_bytes.get_unchecked(i * 4), *w1_bytes.get_unchecked(i * 4 + 1), *w1_bytes.get_unchecked(i * 4 + 2), *w1_bytes.get_unchecked(i * 4 + 3)]);
        let wf2 = f32::from_le_bytes([*w2_bytes.get_unchecked(i * 4), *w2_bytes.get_unchecked(i * 4 + 1), *w2_bytes.get_unchecked(i * 4 + 2), *w2_bytes.get_unchecked(i * 4 + 3)]);
        let v0 = *x0.get_unchecked(i);
        let v1 = *x1.get_unchecked(i);
        let v2 = *x2.get_unchecked(i);
        let v3 = *x3.get_unchecked(i);

        res[0][0] += wf0 * v0;
        res[0][1] += wf0 * v1;
        res[0][2] += wf0 * v2;
        res[0][3] += wf0 * v3;

        res[1][0] += wf1 * v0;
        res[1][1] += wf1 * v1;
        res[1][2] += wf1 * v2;
        res[1][3] += wf1 * v3;

        res[2][0] += wf2 * v0;
        res[2][1] += wf2 * v1;
        res[2][2] += wf2 * v2;
        res[2][3] += wf2 * v3;

        i += 1;
    }

    res
}}

fn gemm_ukernel_f32_3r_4t_scalar(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [[f32; 4]; 3] {
    [
        [
            vec_dot_f32_bytes_scalar(w0_bytes, x0),
            vec_dot_f32_bytes_scalar(w0_bytes, x1),
            vec_dot_f32_bytes_scalar(w0_bytes, x2),
            vec_dot_f32_bytes_scalar(w0_bytes, x3),
        ],
        [
            vec_dot_f32_bytes_scalar(w1_bytes, x0),
            vec_dot_f32_bytes_scalar(w1_bytes, x1),
            vec_dot_f32_bytes_scalar(w1_bytes, x2),
            vec_dot_f32_bytes_scalar(w1_bytes, x3),
        ],
        [
            vec_dot_f32_bytes_scalar(w2_bytes, x0),
            vec_dot_f32_bytes_scalar(w2_bytes, x1),
            vec_dot_f32_bytes_scalar(w2_bytes, x2),
            vec_dot_f32_bytes_scalar(w2_bytes, x3),
        ],
    ]
}

/// Universal vector dot-product dispatcher with bounds validation.
pub fn vec_dot(w_bytes: &[u8], ggml_type: GgmlType, x_f32: &[f32]) -> Result<f32, GeruError> {
    let cols = x_f32.len();
    let expected_bytes = ggml_type
        .checked_byte_size_for_elements(cols)
        .ok_or_else(|| GeruError::Custom("vec_dot: byte size overflow".to_string()))?;
    if w_bytes.len() < expected_bytes {
        return Err(GeruError::InvalidTensorBounds {
            name: "vec_dot".to_string(),
            offset: 0,
            size: expected_bytes as u64,
            file_size: w_bytes.len() as u64,
        });
    }

    Ok(match ggml_type {
        GgmlType::F16 => vec_dot_f16(w_bytes, x_f32),
        GgmlType::F32 => vec_dot_f32_bytes(w_bytes, x_f32),
        GgmlType::BF16 => vec_dot_bf16(w_bytes, x_f32),
        GgmlType::Q8_0 => vec_dot_q8_0(w_bytes, x_f32),
        GgmlType::Q4_0 => vec_dot_q4_0(w_bytes, x_f32),
        GgmlType::Q4_K => vec_dot_q4_k(w_bytes, x_f32),
        GgmlType::Q6_K => vec_dot_q6_k(w_bytes, x_f32),
        _ => crate::quant::vec_dot_quant_f32(w_bytes, ggml_type, x_f32)?,
    })
}
