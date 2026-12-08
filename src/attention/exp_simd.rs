// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Fast SIMD exponential softmax scoring and value accumulation helpers.

#[cfg(target_arch = "x86_64")]
use crate::kernels::hsum256_ps;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
#[inline]
// SAFETY: intrinsic helper. Extracts low and high halves using baseline AVX-512F `vextractf64x4`
// (avoiding AVX-512DQ `_mm512_extractf32x8_ps` target-feature mismatch / outline calls), adds
// 256-bit vectors and horizontally sums them.
pub(super) unsafe fn hsum512_ps(v: __m512) -> f32 { unsafe {
    let lo = _mm512_castps512_ps256(v);
    let hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1));
    hsum256_ps(_mm256_add_ps(lo, hi))
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: `scores` must be readable for `n` `f32` elements, `out_p` must be writable for `n` disjoint `f32` elements, and the caller must guarantee AVX2+FMA support.
unsafe fn batch_exp_scores_avx2(scores: *const f32, max_val: f32, out_p: *mut f32, n: usize) { unsafe {
    let m_vec = _mm256_set1_ps(max_val);
    let mut i = 0;
    while i + 8 <= n {
        let s = _mm256_loadu_ps(scores.add(i));
        let diff = _mm256_sub_ps(s, m_vec);
        let exp_v = crate::kernels::_mm256_exp_ps_fast(diff);
        _mm256_storeu_ps(out_p.add(i), exp_v);
        i += 8;
    }
    while i < n {
        let s = *scores.add(i);
        *out_p.add(i) = if s == f32::NEG_INFINITY {
            0.0
        } else {
            (s - max_val).exp()
        };
        i += 1;
    }
}}

/// Computes vectorized exponential of scores relative to max_val: `out_p[i] = exp(scores[i] - max_val)`.
///
/// Uses AVX2 + FMA with fast degree-5 Cephes polynomial approximation when supported.
pub fn batch_exp_scores(scores: &[f32], max_val: f32, out_p: &mut [f32]) {
    let n = scores.len().min(out_p.len());
    #[cfg(target_arch = "x86_64")]
    {
        if crate::kernels::has_avx2() && crate::kernels::has_fma() && n >= 8 {
            // SAFETY: AVX2+FMA is checked above and `n = scores.len().min(out_p.len()) >= 8`, so both slice pointers cover at least `n` elements.
            unsafe {
                batch_exp_scores_avx2(scores.as_ptr(), max_val, out_p.as_mut_ptr(), n);
                return;
            }
        }
    }
    for i in 0..n {
        let s = scores[i];
        out_p[i] = if s == f32::NEG_INFINITY {
            0.0
        } else {
            (s - max_val).exp()
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller guarantees AVX2+FMA support and `block_len <= 32`; `scores`, `allowed`, and `p_out` are fixed 32-element arrays.
pub(super) unsafe fn compute_block_exp_scores_avx2(
    scores: &mut [f32; 32],
    allowed: &[bool; 32],
    block_len: usize,
    m_running: f32,
    p_out: &mut [f32; 32],
) -> f32 {
    // SAFETY: Caller guarantees AVX2/FMA and `block_len <= 32`; vector loads/stores stay within 32-element arrays.
    unsafe {
    let m_vec = _mm256_set1_ps(m_running);
    let mut sum_vec = _mm256_setzero_ps();

    let mut j = 0;
    while j + 8 <= block_len {
        let s = _mm256_loadu_ps(scores.as_ptr().add(j));
        let diff = _mm256_sub_ps(s, m_vec);
        let exp_v = crate::kernels::_mm256_exp_ps_fast(diff);

        // SAFETY: `allowed` has length 32 and `j + 8 <= block_len <= 32`; `bool` is 1 byte (`0` or `1`).
        let bytes8 = _mm_loadl_epi64(allowed.as_ptr().add(j) as *const __m128i);
        let i32_8 = _mm256_cvtepu8_epi32(bytes8);
        let mask_int = _mm256_sub_epi32(_mm256_setzero_si256(), i32_8);
        let mask_ps = _mm256_castsi256_ps(mask_int);
        let masked_exp = _mm256_and_ps(exp_v, mask_ps);

        _mm256_storeu_ps(p_out.as_mut_ptr().add(j), masked_exp);
        sum_vec = _mm256_add_ps(sum_vec, masked_exp);
        j += 8;
    }

    let mut d_block = crate::kernels::hsum256_ps(sum_vec);

    while j < block_len {
        if allowed[j] {
            let p = (scores[j] - m_running).exp();
            p_out[j] = p;
            d_block += p;
        } else {
            p_out[j] = 0.0;
        }
        j += 1;
    }

    d_block
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller guarantees AVX2+FMA support and `block_len <= 32`; `scores` and `p_out` are fixed 32-element arrays.
pub(super) unsafe fn compute_block_exp_scores_all_allowed_avx2(
    scores: &mut [f32; 32],
    block_len: usize,
    m_running: f32,
    p_out: &mut [f32; 32],
) -> f32 {
    // SAFETY: Caller guarantees AVX2/FMA and `block_len <= 32`; vector loads/stores stay within 32-element arrays.
    unsafe {
    let m_vec = _mm256_set1_ps(m_running);
    let mut sum_vec = _mm256_setzero_ps();

    let mut j = 0;
    while j + 8 <= block_len {
        let s = _mm256_loadu_ps(scores.as_ptr().add(j));
        let diff = _mm256_sub_ps(s, m_vec);
        let exp_v = crate::kernels::_mm256_exp_ps_fast(diff);
        _mm256_storeu_ps(p_out.as_mut_ptr().add(j), exp_v);
        sum_vec = _mm256_add_ps(sum_vec, exp_v);
        j += 8;
    }

    let mut d_block = crate::kernels::hsum256_ps(sum_vec);

    while j < block_len {
        let p = (scores[j] - m_running).exp();
        p_out[j] = p;
        d_block += p;
        j += 1;
    }

    d_block
}}

#[allow(dead_code)]
#[inline]
fn compute_block_exp_scores_all_allowed(
    scores: &mut [f32; 32],
    block_len: usize,
    m_running: f32,
    p_out: &mut [f32; 32],
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::kernels::has_avx2() && crate::kernels::has_fma() && block_len >= 8 {
            // SAFETY: AVX2+FMA is checked above, `scores` and `p_out` are 32-element arrays, and callers pass `block_len <= 32`.
            unsafe {
                return compute_block_exp_scores_all_allowed_avx2(scores, block_len, m_running, p_out);
            }
        }
    }
    let mut d_block = 0.0f32;
    for j in 0..block_len {
        let p = (scores[j] - m_running).exp();
        p_out[j] = p;
        d_block += p;
    }
    d_block
}

#[allow(dead_code)]
#[inline]
fn compute_block_exp_scores(
    scores: &mut [f32; 32],
    allowed: &[bool; 32],
    block_len: usize,
    m_running: f32,
    p_out: &mut [f32; 32],
) -> f32 {
    let mut d_block = 0.0f32;
    #[cfg(target_arch = "x86_64")]
    {
        if crate::kernels::has_avx2() && crate::kernels::has_fma() && block_len >= 8 {
            // SAFETY: AVX2+FMA is checked above, `scores`, `allowed`, and `p_out` are 32-element arrays, and callers pass `block_len <= 32`.
            unsafe {
                return compute_block_exp_scores_avx2(scores, allowed, block_len, m_running, p_out);
            }
        }
    }
    for j in 0..block_len {
        if allowed[j] {
            let p = (scores[j] - m_running).exp();
            p_out[j] = p;
            d_block += p;
        } else {
            p_out[j] = 0.0;
        }
    }
    d_block
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller guarantees AVX2/FMA support, `v` points to `n` readable `f32` values, and `out` points to `n` non-aliasing mutable `f32` values.
pub(super) unsafe fn vec_accumulate_add_mul_avx2(out: *mut f32, v: *const f32, n: usize, beta: f32) { unsafe {
    let beta_vec = _mm256_set1_ps(beta);
    let mut i = 0;
    while i + 16 <= n {
        let o0 = _mm256_loadu_ps(out.add(i));
        let v0 = _mm256_loadu_ps(v.add(i));
        _mm256_storeu_ps(out.add(i), _mm256_fmadd_ps(beta_vec, v0, o0));

        let o1 = _mm256_loadu_ps(out.add(i + 8));
        let v1 = _mm256_loadu_ps(v.add(i + 8));
        _mm256_storeu_ps(out.add(i + 8), _mm256_fmadd_ps(beta_vec, v1, o1));
        i += 16;
    }
    while i + 8 <= n {
        let o0 = _mm256_loadu_ps(out.add(i));
        let v0 = _mm256_loadu_ps(v.add(i));
        _mm256_storeu_ps(out.add(i), _mm256_fmadd_ps(beta_vec, v0, o0));
        i += 8;
    }
    while i < n {
        *out.add(i) += beta * (*v.add(i));
        i += 1;
    }
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
// SAFETY: Caller guarantees AVX2 support and `out` points to `n` mutable `f32` values.
pub(super) unsafe fn vec_scale_inplace_avx2(out: *mut f32, n: usize, scale: f32) { unsafe {
    let s_vec = _mm256_set1_ps(scale);
    let mut i = 0;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(out.add(i));
        _mm256_storeu_ps(out.add(i), _mm256_mul_ps(v, s_vec));
        i += 8;
    }
    while i < n {
        *out.add(i) *= scale;
        i += 1;
    }
}}
