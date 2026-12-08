// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Multi-query SIMD dot-product and value accumulation kernels for GQA.

use crate::kernels::vec_dot_f32;
#[cfg(target_arch = "x86_64")]
use crate::kernels::hsum256_ps;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use super::exp_simd::{hsum512_ps, vec_accumulate_add_mul_avx2, vec_scale_inplace_avx2};

#[allow(dead_code)]
#[inline]
pub(super) fn accumulate_value_fma(out: &mut [f32], v: &[f32], beta: f32) {
    let n = out.len();
    #[cfg(target_arch = "x86_64")]
    {
        if crate::kernels::has_avx2() && crate::kernels::has_fma() && n >= 8 {
            // SAFETY: AVX2+FMA is checked above, and `out` and `v` are valid `f32` slices of length `n >= 8`.
            unsafe { vec_accumulate_add_mul_avx2(out.as_mut_ptr(), v.as_ptr(), n, beta) };
            return;
        }
    }
    for i in 0..n {
        out[i] += beta * v[i];
    }
}

#[allow(dead_code)]
#[inline]
fn scale_head_inplace(out: &mut [f32], scale: f32) {
    let n = out.len();
    #[cfg(target_arch = "x86_64")]
    {
        if crate::kernels::has_avx2() && n >= 8 {
            // SAFETY: AVX2 is checked above and `out` is a valid mutable `f32` slice of length `n >= 8`.
            unsafe { vec_scale_inplace_avx2(out.as_mut_ptr(), n, scale) };
            return;
        }
    }
    for item in out.iter_mut() {
        *item *= scale;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bf16")]
// SAFETY: Caller guarantees AVX-512F/VL/BF16 support and that `q[0..8]` and `k` point to `n` readable `f32` values.
pub(super) unsafe fn vec_dot_f32_8q_1k_avx512bf16(
    q: [*const f32; 8],
    k: *const f32,
    n: usize,
    scale: f32,
) -> [f32; 8] {
    // SAFETY: Caller guarantees AVX-512F/VL/BF16 and valid `q[0..8]`/`k` pointers for `n` floats.
    unsafe {
    let mut sum0 = _mm512_setzero_ps();
    let mut sum1 = _mm512_setzero_ps();
    let mut sum2 = _mm512_setzero_ps();
    let mut sum3 = _mm512_setzero_ps();
    let mut sum4 = _mm512_setzero_ps();
    let mut sum5 = _mm512_setzero_ps();
    let mut sum6 = _mm512_setzero_ps();
    let mut sum7 = _mm512_setzero_ps();

    let mut i = 0;
    while i + 32 <= n {
        let k_lo = _mm512_loadu_ps(k.add(i));
        let k_hi = _mm512_loadu_ps(k.add(i + 16));
        let k_bf16 = _mm512_cvtne2ps_pbh(k_hi, k_lo);

        let q0_lo = _mm512_loadu_ps(q[0].add(i));
        let q0_hi = _mm512_loadu_ps(q[0].add(i + 16));
        let q0_bf16 = _mm512_cvtne2ps_pbh(q0_hi, q0_lo);
        sum0 = _mm512_dpbf16_ps(sum0, q0_bf16, k_bf16);

        let q1_lo = _mm512_loadu_ps(q[1].add(i));
        let q1_hi = _mm512_loadu_ps(q[1].add(i + 16));
        let q1_bf16 = _mm512_cvtne2ps_pbh(q1_hi, q1_lo);
        sum1 = _mm512_dpbf16_ps(sum1, q1_bf16, k_bf16);

        let q2_lo = _mm512_loadu_ps(q[2].add(i));
        let q2_hi = _mm512_loadu_ps(q[2].add(i + 16));
        let q2_bf16 = _mm512_cvtne2ps_pbh(q2_hi, q2_lo);
        sum2 = _mm512_dpbf16_ps(sum2, q2_bf16, k_bf16);

        let q3_lo = _mm512_loadu_ps(q[3].add(i));
        let q3_hi = _mm512_loadu_ps(q[3].add(i + 16));
        let q3_bf16 = _mm512_cvtne2ps_pbh(q3_hi, q3_lo);
        sum3 = _mm512_dpbf16_ps(sum3, q3_bf16, k_bf16);

        let q4_lo = _mm512_loadu_ps(q[4].add(i));
        let q4_hi = _mm512_loadu_ps(q[4].add(i + 16));
        let q4_bf16 = _mm512_cvtne2ps_pbh(q4_hi, q4_lo);
        sum4 = _mm512_dpbf16_ps(sum4, q4_bf16, k_bf16);

        let q5_lo = _mm512_loadu_ps(q[5].add(i));
        let q5_hi = _mm512_loadu_ps(q[5].add(i + 16));
        let q5_bf16 = _mm512_cvtne2ps_pbh(q5_hi, q5_lo);
        sum5 = _mm512_dpbf16_ps(sum5, q5_bf16, k_bf16);

        let q6_lo = _mm512_loadu_ps(q[6].add(i));
        let q6_hi = _mm512_loadu_ps(q[6].add(i + 16));
        let q6_bf16 = _mm512_cvtne2ps_pbh(q6_hi, q6_lo);
        sum6 = _mm512_dpbf16_ps(sum6, q6_bf16, k_bf16);

        let q7_lo = _mm512_loadu_ps(q[7].add(i));
        let q7_hi = _mm512_loadu_ps(q[7].add(i + 16));
        let q7_bf16 = _mm512_cvtne2ps_pbh(q7_hi, q7_lo);
        sum7 = _mm512_dpbf16_ps(sum7, q7_bf16, k_bf16);

        i += 32;
    }

    while i + 16 <= n {
        let zero = _mm512_setzero_ps();
        let k_lo = _mm512_loadu_ps(k.add(i));
        let k_bf16 = _mm512_cvtne2ps_pbh(zero, k_lo);

        let q0_lo = _mm512_loadu_ps(q[0].add(i));
        let q0_bf16 = _mm512_cvtne2ps_pbh(zero, q0_lo);
        sum0 = _mm512_dpbf16_ps(sum0, q0_bf16, k_bf16);

        let q1_lo = _mm512_loadu_ps(q[1].add(i));
        let q1_bf16 = _mm512_cvtne2ps_pbh(zero, q1_lo);
        sum1 = _mm512_dpbf16_ps(sum1, q1_bf16, k_bf16);

        let q2_lo = _mm512_loadu_ps(q[2].add(i));
        let q2_bf16 = _mm512_cvtne2ps_pbh(zero, q2_lo);
        sum2 = _mm512_dpbf16_ps(sum2, q2_bf16, k_bf16);

        let q3_lo = _mm512_loadu_ps(q[3].add(i));
        let q3_bf16 = _mm512_cvtne2ps_pbh(zero, q3_lo);
        sum3 = _mm512_dpbf16_ps(sum3, q3_bf16, k_bf16);

        let q4_lo = _mm512_loadu_ps(q[4].add(i));
        let q4_bf16 = _mm512_cvtne2ps_pbh(zero, q4_lo);
        sum4 = _mm512_dpbf16_ps(sum4, q4_bf16, k_bf16);

        let q5_lo = _mm512_loadu_ps(q[5].add(i));
        let q5_bf16 = _mm512_cvtne2ps_pbh(zero, q5_lo);
        sum5 = _mm512_dpbf16_ps(sum5, q5_bf16, k_bf16);

        let q6_lo = _mm512_loadu_ps(q[6].add(i));
        let q6_bf16 = _mm512_cvtne2ps_pbh(zero, q6_lo);
        sum6 = _mm512_dpbf16_ps(sum6, q6_bf16, k_bf16);

        let q7_lo = _mm512_loadu_ps(q[7].add(i));
        let q7_bf16 = _mm512_cvtne2ps_pbh(zero, q7_lo);
        sum7 = _mm512_dpbf16_ps(sum7, q7_bf16, k_bf16);

        i += 16;
    }

    let mut s0 = hsum512_ps(sum0);
    let mut s1 = hsum512_ps(sum1);
    let mut s2 = hsum512_ps(sum2);
    let mut s3 = hsum512_ps(sum3);
    let mut s4 = hsum512_ps(sum4);
    let mut s5 = hsum512_ps(sum5);
    let mut s6 = hsum512_ps(sum6);
    let mut s7 = hsum512_ps(sum7);

    while i < n {
        let kv = *k.add(i);
        s0 += *q[0].add(i) * kv;
        s1 += *q[1].add(i) * kv;
        s2 += *q[2].add(i) * kv;
        s3 += *q[3].add(i) * kv;
        s4 += *q[4].add(i) * kv;
        s5 += *q[5].add(i) * kv;
        s6 += *q[6].add(i) * kv;
        s7 += *q[7].add(i) * kv;
        i += 1;
    }

    [
        s0 * scale,
        s1 * scale,
        s2 * scale,
        s3 * scale,
        s4 * scale,
        s5 * scale,
        s6 * scale,
        s7 * scale,
    ]
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bf16")]
// SAFETY: Caller guarantees AVX-512F/VL/BF16 support and that `q0..q3` and `k` point to `n` readable `f32` values.
pub(super) unsafe fn vec_dot_f32_4q_1k_avx512bf16(
    q0: *const f32,
    q1: *const f32,
    q2: *const f32,
    q3: *const f32,
    k: *const f32,
    n: usize,
    scale: f32,
) -> [f32; 4] {
    // SAFETY: Caller guarantees AVX-512F/VL/BF16 and valid `q0..q3`/`k` pointers for `n` floats.
    unsafe {
    let mut sum0 = _mm512_setzero_ps();
    let mut sum1 = _mm512_setzero_ps();
    let mut sum2 = _mm512_setzero_ps();
    let mut sum3 = _mm512_setzero_ps();

    let mut i = 0;
    while i + 32 <= n {
        let k_lo = _mm512_loadu_ps(k.add(i));
        let k_hi = _mm512_loadu_ps(k.add(i + 16));
        let k_bf16 = _mm512_cvtne2ps_pbh(k_hi, k_lo);

        let q0_lo = _mm512_loadu_ps(q0.add(i));
        let q0_hi = _mm512_loadu_ps(q0.add(i + 16));
        let q0_bf16 = _mm512_cvtne2ps_pbh(q0_hi, q0_lo);
        sum0 = _mm512_dpbf16_ps(sum0, q0_bf16, k_bf16);

        let q1_lo = _mm512_loadu_ps(q1.add(i));
        let q1_hi = _mm512_loadu_ps(q1.add(i + 16));
        let q1_bf16 = _mm512_cvtne2ps_pbh(q1_hi, q1_lo);
        sum1 = _mm512_dpbf16_ps(sum1, q1_bf16, k_bf16);

        let q2_lo = _mm512_loadu_ps(q2.add(i));
        let q2_hi = _mm512_loadu_ps(q2.add(i + 16));
        let q2_bf16 = _mm512_cvtne2ps_pbh(q2_hi, q2_lo);
        sum2 = _mm512_dpbf16_ps(sum2, q2_bf16, k_bf16);

        let q3_lo = _mm512_loadu_ps(q3.add(i));
        let q3_hi = _mm512_loadu_ps(q3.add(i + 16));
        let q3_bf16 = _mm512_cvtne2ps_pbh(q3_hi, q3_lo);
        sum3 = _mm512_dpbf16_ps(sum3, q3_bf16, k_bf16);

        i += 32;
    }

    while i + 16 <= n {
        let zero = _mm512_setzero_ps();
        let k_lo = _mm512_loadu_ps(k.add(i));
        let k_bf16 = _mm512_cvtne2ps_pbh(zero, k_lo);

        let q0_lo = _mm512_loadu_ps(q0.add(i));
        let q0_bf16 = _mm512_cvtne2ps_pbh(zero, q0_lo);
        sum0 = _mm512_dpbf16_ps(sum0, q0_bf16, k_bf16);

        let q1_lo = _mm512_loadu_ps(q1.add(i));
        let q1_bf16 = _mm512_cvtne2ps_pbh(zero, q1_lo);
        sum1 = _mm512_dpbf16_ps(sum1, q1_bf16, k_bf16);

        let q2_lo = _mm512_loadu_ps(q2.add(i));
        let q2_bf16 = _mm512_cvtne2ps_pbh(zero, q2_lo);
        sum2 = _mm512_dpbf16_ps(sum2, q2_bf16, k_bf16);

        let q3_lo = _mm512_loadu_ps(q3.add(i));
        let q3_bf16 = _mm512_cvtne2ps_pbh(zero, q3_lo);
        sum3 = _mm512_dpbf16_ps(sum3, q3_bf16, k_bf16);

        i += 16;
    }

    let mut s0 = hsum512_ps(sum0);
    let mut s1 = hsum512_ps(sum1);
    let mut s2 = hsum512_ps(sum2);
    let mut s3 = hsum512_ps(sum3);

    while i < n {
        let kv = *k.add(i);
        s0 += *q0.add(i) * kv;
        s1 += *q1.add(i) * kv;
        s2 += *q2.add(i) * kv;
        s3 += *q3.add(i) * kv;
        i += 1;
    }

    [s0 * scale, s1 * scale, s2 * scale, s3 * scale]
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bf16")]
// SAFETY: Caller guarantees AVX-512F/VL/BF16 support and that `q0`, `q1`, and `k` point to `n` readable `f32` values.
pub(super) unsafe fn vec_dot_f32_2q_1k_avx512bf16(
    q0: *const f32,
    q1: *const f32,
    k: *const f32,
    n: usize,
    scale: f32,
) -> [f32; 2] {
    // SAFETY: Caller guarantees AVX-512F/VL/BF16 and valid `q0`/`q1`/`k` pointers for `n` floats.
    unsafe {
    let mut sum0 = _mm512_setzero_ps();
    let mut sum1 = _mm512_setzero_ps();

    let mut i = 0;
    while i + 32 <= n {
        let k_lo = _mm512_loadu_ps(k.add(i));
        let k_hi = _mm512_loadu_ps(k.add(i + 16));
        let k_bf16 = _mm512_cvtne2ps_pbh(k_hi, k_lo);

        let q0_lo = _mm512_loadu_ps(q0.add(i));
        let q0_hi = _mm512_loadu_ps(q0.add(i + 16));
        let q0_bf16 = _mm512_cvtne2ps_pbh(q0_hi, q0_lo);
        sum0 = _mm512_dpbf16_ps(sum0, q0_bf16, k_bf16);

        let q1_lo = _mm512_loadu_ps(q1.add(i));
        let q1_hi = _mm512_loadu_ps(q1.add(i + 16));
        let q1_bf16 = _mm512_cvtne2ps_pbh(q1_hi, q1_lo);
        sum1 = _mm512_dpbf16_ps(sum1, q1_bf16, k_bf16);

        i += 32;
    }

    while i + 16 <= n {
        let zero = _mm512_setzero_ps();
        let k_lo = _mm512_loadu_ps(k.add(i));
        let k_bf16 = _mm512_cvtne2ps_pbh(zero, k_lo);

        let q0_lo = _mm512_loadu_ps(q0.add(i));
        let q0_bf16 = _mm512_cvtne2ps_pbh(zero, q0_lo);
        sum0 = _mm512_dpbf16_ps(sum0, q0_bf16, k_bf16);

        let q1_lo = _mm512_loadu_ps(q1.add(i));
        let q1_bf16 = _mm512_cvtne2ps_pbh(zero, q1_lo);
        sum1 = _mm512_dpbf16_ps(sum1, q1_bf16, k_bf16);

        i += 16;
    }

    let mut s0 = hsum512_ps(sum0);
    let mut s1 = hsum512_ps(sum1);

    while i < n {
        let kv = *k.add(i);
        s0 += *q0.add(i) * kv;
        s1 += *q1.add(i) * kv;
        i += 1;
    }

    [s0 * scale, s1 * scale]
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bf16")]
// SAFETY: Caller guarantees AVX-512F/VL/BF16 support and that `q0` and `k` point to `n` readable `f32` values.
pub(super) unsafe fn vec_dot_f32_1q_1k_avx512bf16(
    q0: *const f32,
    k: *const f32,
    n: usize,
    scale: f32,
) -> f32 {
    // SAFETY: Caller guarantees AVX-512F/VL/BF16 and valid `q0`/`k` pointers for `n` floats.
    unsafe {
    let mut sum0 = _mm512_setzero_ps();

    let mut i = 0;
    while i + 32 <= n {
        let k_lo = _mm512_loadu_ps(k.add(i));
        let k_hi = _mm512_loadu_ps(k.add(i + 16));
        let k_bf16 = _mm512_cvtne2ps_pbh(k_hi, k_lo);

        let q0_lo = _mm512_loadu_ps(q0.add(i));
        let q0_hi = _mm512_loadu_ps(q0.add(i + 16));
        let q0_bf16 = _mm512_cvtne2ps_pbh(q0_hi, q0_lo);
        sum0 = _mm512_dpbf16_ps(sum0, q0_bf16, k_bf16);

        i += 32;
    }

    while i + 16 <= n {
        let zero = _mm512_setzero_ps();
        let k_lo = _mm512_loadu_ps(k.add(i));
        let k_bf16 = _mm512_cvtne2ps_pbh(zero, k_lo);

        let q0_lo = _mm512_loadu_ps(q0.add(i));
        let q0_bf16 = _mm512_cvtne2ps_pbh(zero, q0_lo);
        sum0 = _mm512_dpbf16_ps(sum0, q0_bf16, k_bf16);

        i += 16;
    }

    let mut s0 = hsum512_ps(sum0);

    while i < n {
        let kv = *k.add(i);
        s0 += *q0.add(i) * kv;
        i += 1;
    }

    s0 * scale
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,fma")]
// SAFETY: Caller guarantees AVX-512F/VL/FMA support and that `q[0..8]` and `k` point to `n` readable `f32` values.
pub(super) unsafe fn vec_dot_f32_8q_1k_avx512(
    q: [*const f32; 8],
    k: *const f32,
    n: usize,
    scale: f32,
) -> [f32; 8] {
    // SAFETY: Caller guarantees AVX-512F/VL/FMA and valid `q[0..8]`/`k` pointers for `n` floats.
    unsafe {
    let mut sum0 = _mm512_setzero_ps();
    let mut sum1 = _mm512_setzero_ps();
    let mut sum2 = _mm512_setzero_ps();
    let mut sum3 = _mm512_setzero_ps();
    let mut sum4 = _mm512_setzero_ps();
    let mut sum5 = _mm512_setzero_ps();
    let mut sum6 = _mm512_setzero_ps();
    let mut sum7 = _mm512_setzero_ps();

    let mut i = 0;
    while i + 16 <= n {
        let kv = _mm512_loadu_ps(k.add(i));

        sum0 = _mm512_fmadd_ps(_mm512_loadu_ps(q[0].add(i)), kv, sum0);
        sum1 = _mm512_fmadd_ps(_mm512_loadu_ps(q[1].add(i)), kv, sum1);
        sum2 = _mm512_fmadd_ps(_mm512_loadu_ps(q[2].add(i)), kv, sum2);
        sum3 = _mm512_fmadd_ps(_mm512_loadu_ps(q[3].add(i)), kv, sum3);
        sum4 = _mm512_fmadd_ps(_mm512_loadu_ps(q[4].add(i)), kv, sum4);
        sum5 = _mm512_fmadd_ps(_mm512_loadu_ps(q[5].add(i)), kv, sum5);
        sum6 = _mm512_fmadd_ps(_mm512_loadu_ps(q[6].add(i)), kv, sum6);
        sum7 = _mm512_fmadd_ps(_mm512_loadu_ps(q[7].add(i)), kv, sum7);

        i += 16;
    }

    let mut s0 = hsum512_ps(sum0);
    let mut s1 = hsum512_ps(sum1);
    let mut s2 = hsum512_ps(sum2);
    let mut s3 = hsum512_ps(sum3);
    let mut s4 = hsum512_ps(sum4);
    let mut s5 = hsum512_ps(sum5);
    let mut s6 = hsum512_ps(sum6);
    let mut s7 = hsum512_ps(sum7);

    while i < n {
        let kv = *k.add(i);
        s0 += *q[0].add(i) * kv;
        s1 += *q[1].add(i) * kv;
        s2 += *q[2].add(i) * kv;
        s3 += *q[3].add(i) * kv;
        s4 += *q[4].add(i) * kv;
        s5 += *q[5].add(i) * kv;
        s6 += *q[6].add(i) * kv;
        s7 += *q[7].add(i) * kv;
        i += 1;
    }

    [
        s0 * scale,
        s1 * scale,
        s2 * scale,
        s3 * scale,
        s4 * scale,
        s5 * scale,
        s6 * scale,
        s7 * scale,
    ]
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,fma")]
// SAFETY: Caller guarantees AVX-512F/VL/FMA support and that `q0..q3` and `k` point to `n` readable `f32` values.
pub(super) unsafe fn vec_dot_f32_4q_1k_avx512(
    q0: *const f32,
    q1: *const f32,
    q2: *const f32,
    q3: *const f32,
    k: *const f32,
    n: usize,
    scale: f32,
) -> [f32; 4] {
    // SAFETY: Caller guarantees AVX-512F/VL/FMA and valid `q0..q3`/`k` pointers for `n` floats.
    unsafe {
    let mut sum0 = _mm512_setzero_ps();
    let mut sum1 = _mm512_setzero_ps();
    let mut sum2 = _mm512_setzero_ps();
    let mut sum3 = _mm512_setzero_ps();

    let mut i = 0;
    while i + 16 <= n {
        let kv = _mm512_loadu_ps(k.add(i));

        sum0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0.add(i)), kv, sum0);
        sum1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1.add(i)), kv, sum1);
        sum2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2.add(i)), kv, sum2);
        sum3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3.add(i)), kv, sum3);

        i += 16;
    }

    let mut s0 = hsum512_ps(sum0);
    let mut s1 = hsum512_ps(sum1);
    let mut s2 = hsum512_ps(sum2);
    let mut s3 = hsum512_ps(sum3);

    while i < n {
        let kv = *k.add(i);
        s0 += *q0.add(i) * kv;
        s1 += *q1.add(i) * kv;
        s2 += *q2.add(i) * kv;
        s3 += *q3.add(i) * kv;
        i += 1;
    }

    [s0 * scale, s1 * scale, s2 * scale, s3 * scale]
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,fma")]
// SAFETY: Caller guarantees AVX-512F/VL/FMA support and that `q0`, `q1`, and `k` point to `n` readable `f32` values.
pub(super) unsafe fn vec_dot_f32_2q_1k_avx512(
    q0: *const f32,
    q1: *const f32,
    k: *const f32,
    n: usize,
    scale: f32,
) -> [f32; 2] {
    // SAFETY: Caller guarantees AVX-512F/VL/FMA and valid `q0`/`q1`/`k` pointers for `n` floats.
    unsafe {
    let mut sum0 = _mm512_setzero_ps();
    let mut sum1 = _mm512_setzero_ps();

    let mut i = 0;
    while i + 16 <= n {
        let kv = _mm512_loadu_ps(k.add(i));

        sum0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0.add(i)), kv, sum0);
        sum1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1.add(i)), kv, sum1);

        i += 16;
    }

    let mut s0 = hsum512_ps(sum0);
    let mut s1 = hsum512_ps(sum1);

    while i < n {
        let kv = *k.add(i);
        s0 += *q0.add(i) * kv;
        s1 += *q1.add(i) * kv;
        i += 1;
    }

    [s0 * scale, s1 * scale]
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,fma")]
// SAFETY: Caller guarantees AVX-512F/VL/FMA support and that `q0` and `k` point to `n` readable `f32` values.
pub(super) unsafe fn vec_dot_f32_1q_1k_avx512(
    q0: *const f32,
    k: *const f32,
    n: usize,
    scale: f32,
) -> f32 {
    // SAFETY: Caller guarantees AVX-512F/VL/FMA and valid `q0`/`k` pointers for `n` floats.
    unsafe {
    let mut sum0 = _mm512_setzero_ps();

    let mut i = 0;
    while i + 16 <= n {
        let kv = _mm512_loadu_ps(k.add(i));
        sum0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0.add(i)), kv, sum0);
        i += 16;
    }

    let mut s0 = hsum512_ps(sum0);

    while i < n {
        let kv = *k.add(i);
        s0 += *q0.add(i) * kv;
        i += 1;
    }

    s0 * scale
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller guarantees AVX2/FMA support and that `q0..q3` and `k` point to `n` readable `f32` values.
pub(super) unsafe fn vec_dot_f32_4q_1k_avx2(
    q0: *const f32,
    q1: *const f32,
    q2: *const f32,
    q3: *const f32,
    k: *const f32,
    n: usize,
    scale: f32,
) -> [f32; 4] {
    // SAFETY: Caller guarantees AVX2/FMA and valid `q0..q3`/`k` pointers for `n` floats.
    unsafe {
    let mut sum0_a = _mm256_setzero_ps();
    let mut sum0_b = _mm256_setzero_ps();
    let mut sum1_a = _mm256_setzero_ps();
    let mut sum1_b = _mm256_setzero_ps();
    let mut sum2_a = _mm256_setzero_ps();
    let mut sum2_b = _mm256_setzero_ps();
    let mut sum3_a = _mm256_setzero_ps();
    let mut sum3_b = _mm256_setzero_ps();

    let mut i = 0;
    while i + 16 <= n {
        let kv0 = _mm256_loadu_ps(k.add(i));
        let kv1 = _mm256_loadu_ps(k.add(i + 8));

        sum0_a = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(i)), kv0, sum0_a);
        sum1_a = _mm256_fmadd_ps(_mm256_loadu_ps(q1.add(i)), kv0, sum1_a);
        sum2_a = _mm256_fmadd_ps(_mm256_loadu_ps(q2.add(i)), kv0, sum2_a);
        sum3_a = _mm256_fmadd_ps(_mm256_loadu_ps(q3.add(i)), kv0, sum3_a);

        sum0_b = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(i + 8)), kv1, sum0_b);
        sum1_b = _mm256_fmadd_ps(_mm256_loadu_ps(q1.add(i + 8)), kv1, sum1_b);
        sum2_b = _mm256_fmadd_ps(_mm256_loadu_ps(q2.add(i + 8)), kv1, sum2_b);
        sum3_b = _mm256_fmadd_ps(_mm256_loadu_ps(q3.add(i + 8)), kv1, sum3_b);

        i += 16;
    }

    if i + 8 <= n {
        let kv = _mm256_loadu_ps(k.add(i));
        sum0_a = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(i)), kv, sum0_a);
        sum1_a = _mm256_fmadd_ps(_mm256_loadu_ps(q1.add(i)), kv, sum1_a);
        sum2_a = _mm256_fmadd_ps(_mm256_loadu_ps(q2.add(i)), kv, sum2_a);
        sum3_a = _mm256_fmadd_ps(_mm256_loadu_ps(q3.add(i)), kv, sum3_a);
        i += 8;
    }

    let mut s0 = hsum256_ps(_mm256_add_ps(sum0_a, sum0_b));
    let mut s1 = hsum256_ps(_mm256_add_ps(sum1_a, sum1_b));
    let mut s2 = hsum256_ps(_mm256_add_ps(sum2_a, sum2_b));
    let mut s3 = hsum256_ps(_mm256_add_ps(sum3_a, sum3_b));

    while i < n {
        let kv = *k.add(i);
        s0 += *q0.add(i) * kv;
        s1 += *q1.add(i) * kv;
        s2 += *q2.add(i) * kv;
        s3 += *q3.add(i) * kv;
        i += 1;
    }

    [s0 * scale, s1 * scale, s2 * scale, s3 * scale]
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller guarantees AVX2/FMA support and that `q0`, `q1`, and `k` point to `n` readable `f32` values.
pub(super) unsafe fn vec_dot_f32_2q_1k_avx2(
    q0: *const f32,
    q1: *const f32,
    k: *const f32,
    n: usize,
    scale: f32,
) -> [f32; 2] {
    // SAFETY: Caller guarantees AVX2/FMA and valid `q0`/`q1`/`k` pointers for `n` floats.
    unsafe {
    let mut sum0_a = _mm256_setzero_ps();
    let mut sum0_b = _mm256_setzero_ps();
    let mut sum1_a = _mm256_setzero_ps();
    let mut sum1_b = _mm256_setzero_ps();

    let mut i = 0;
    while i + 16 <= n {
        let kv0 = _mm256_loadu_ps(k.add(i));
        let kv1 = _mm256_loadu_ps(k.add(i + 8));

        sum0_a = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(i)), kv0, sum0_a);
        sum1_a = _mm256_fmadd_ps(_mm256_loadu_ps(q1.add(i)), kv0, sum1_a);

        sum0_b = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(i + 8)), kv1, sum0_b);
        sum1_b = _mm256_fmadd_ps(_mm256_loadu_ps(q1.add(i + 8)), kv1, sum1_b);

        i += 16;
    }

    if i + 8 <= n {
        let kv = _mm256_loadu_ps(k.add(i));
        sum0_a = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(i)), kv, sum0_a);
        sum1_a = _mm256_fmadd_ps(_mm256_loadu_ps(q1.add(i)), kv, sum1_a);
        i += 8;
    }

    let mut s0 = hsum256_ps(_mm256_add_ps(sum0_a, sum0_b));
    let mut s1 = hsum256_ps(_mm256_add_ps(sum1_a, sum1_b));

    while i < n {
        let kv = *k.add(i);
        s0 += *q0.add(i) * kv;
        s1 += *q1.add(i) * kv;
        i += 1;
    }

    [s0 * scale, s1 * scale]
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
// SAFETY: Caller guarantees AVX2/FMA support and that `q0` and `k` point to `n` readable `f32` values.
pub(super) unsafe fn vec_dot_f32_1q_1k_avx2(
    q0: *const f32,
    k: *const f32,
    n: usize,
    scale: f32,
) -> f32 {
    // SAFETY: Caller guarantees AVX2/FMA and valid `q0`/`k` pointers for `n` floats.
    unsafe {
    let mut sum0_a = _mm256_setzero_ps();
    let mut sum0_b = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        let kv0 = _mm256_loadu_ps(k.add(i));
        let kv1 = _mm256_loadu_ps(k.add(i + 8));
        sum0_a = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(i)), kv0, sum0_a);
        sum0_b = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(i + 8)), kv1, sum0_b);
        i += 16;
    }
    if i + 8 <= n {
        let kv = _mm256_loadu_ps(k.add(i));
        sum0_a = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(i)), kv, sum0_a);
        i += 8;
    }
    let mut s0 = hsum256_ps(_mm256_add_ps(sum0_a, sum0_b));
    while i < n {
        s0 += *q0.add(i) * *k.add(i);
        i += 1;
    }
    s0 * scale
}}

#[allow(dead_code)]
#[inline]
// SAFETY: Multi-Q / single-K score dot-product dispatcher; caller guarantees `actual_br <= q_ptrs.len().min(out_scores.len())` and that `q_ptrs[..actual_br]` and `k_ptr` point to `head_dim` readable `f32` values.
unsafe fn compute_multi_q_1k_scores(
    q_ptrs: &[*const f32],
    actual_br: usize,
    k_ptr: *const f32,
    head_dim: usize,
    scale: f32,
    use_bf16: bool,
    out_scores: &mut [f32],
) {
    // SAFETY: Caller guarantees CPU features and valid `q_ptrs[..actual_br]`/`k_ptr` pointers for `head_dim` floats.
    unsafe {
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_bf16;
    #[cfg(target_arch = "x86_64")]
    {
        if use_bf16 {
            if actual_br == 8 {
                let dots = vec_dot_f32_8q_1k_avx512bf16(
                    [
                        q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3],
                        q_ptrs[4], q_ptrs[5], q_ptrs[6], q_ptrs[7],
                    ],
                    k_ptr,
                    head_dim,
                    scale,
                );
                out_scores[..8].copy_from_slice(&dots);
                return;
            } else if actual_br == 7 {
                let dots0 = vec_dot_f32_4q_1k_avx512bf16(
                    q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3],
                    k_ptr, head_dim, scale,
                );
                let dots1 = vec_dot_f32_2q_1k_avx512bf16(
                    q_ptrs[4], q_ptrs[5],
                    k_ptr, head_dim, scale,
                );
                let dot2 = vec_dot_f32_1q_1k_avx512bf16(q_ptrs[6], k_ptr, head_dim, scale);
                out_scores[..4].copy_from_slice(&dots0);
                out_scores[4..6].copy_from_slice(&dots1);
                out_scores[6] = dot2;
                return;
            } else if actual_br == 6 {
                let dots0 = vec_dot_f32_4q_1k_avx512bf16(
                    q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3],
                    k_ptr, head_dim, scale,
                );
                let dots1 = vec_dot_f32_2q_1k_avx512bf16(
                    q_ptrs[4], q_ptrs[5],
                    k_ptr, head_dim, scale,
                );
                out_scores[..4].copy_from_slice(&dots0);
                out_scores[4..6].copy_from_slice(&dots1);
                return;
            } else if actual_br == 5 {
                let dots0 = vec_dot_f32_4q_1k_avx512bf16(
                    q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3],
                    k_ptr, head_dim, scale,
                );
                let dot1 = vec_dot_f32_1q_1k_avx512bf16(q_ptrs[4], k_ptr, head_dim, scale);
                out_scores[..4].copy_from_slice(&dots0);
                out_scores[4] = dot1;
                return;
            } else if actual_br == 4 {
                let dots = vec_dot_f32_4q_1k_avx512bf16(
                    q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3],
                    k_ptr,
                    head_dim,
                    scale,
                );
                out_scores[..4].copy_from_slice(&dots);
                return;
            } else if actual_br == 3 {
                let dots0 = vec_dot_f32_2q_1k_avx512bf16(
                    q_ptrs[0], q_ptrs[1],
                    k_ptr, head_dim, scale,
                );
                let dot1 = vec_dot_f32_1q_1k_avx512bf16(q_ptrs[2], k_ptr, head_dim, scale);
                out_scores[..2].copy_from_slice(&dots0);
                out_scores[2] = dot1;
                return;
            } else if actual_br == 2 {
                let dots = vec_dot_f32_2q_1k_avx512bf16(
                    q_ptrs[0], q_ptrs[1],
                    k_ptr,
                    head_dim,
                    scale,
                );
                out_scores[..2].copy_from_slice(&dots);
                return;
            } else if actual_br == 1 {
                out_scores[0] = vec_dot_f32_1q_1k_avx512bf16(q_ptrs[0], k_ptr, head_dim, scale);
                return;
            }
        }

        if crate::kernels::has_avx512f() && crate::kernels::has_avx512vl() && crate::kernels::has_fma() && head_dim >= 16 {
            if actual_br == 8 {
                let dots = vec_dot_f32_8q_1k_avx512(
                    [
                        q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3],
                        q_ptrs[4], q_ptrs[5], q_ptrs[6], q_ptrs[7],
                    ],
                    k_ptr,
                    head_dim,
                    scale,
                );
                out_scores[..8].copy_from_slice(&dots);
                return;
            } else if actual_br == 7 {
                let dots0 = vec_dot_f32_4q_1k_avx512(
                    q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3],
                    k_ptr, head_dim, scale,
                );
                let dots1 = vec_dot_f32_2q_1k_avx512(
                    q_ptrs[4], q_ptrs[5],
                    k_ptr, head_dim, scale,
                );
                let dot2 = vec_dot_f32_1q_1k_avx512(q_ptrs[6], k_ptr, head_dim, scale);
                out_scores[..4].copy_from_slice(&dots0);
                out_scores[4..6].copy_from_slice(&dots1);
                out_scores[6] = dot2;
                return;
            } else if actual_br == 6 {
                let dots0 = vec_dot_f32_4q_1k_avx512(
                    q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3],
                    k_ptr, head_dim, scale,
                );
                let dots1 = vec_dot_f32_2q_1k_avx512(
                    q_ptrs[4], q_ptrs[5],
                    k_ptr, head_dim, scale,
                );
                out_scores[..4].copy_from_slice(&dots0);
                out_scores[4..6].copy_from_slice(&dots1);
                return;
            } else if actual_br == 5 {
                let dots0 = vec_dot_f32_4q_1k_avx512(
                    q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3],
                    k_ptr, head_dim, scale,
                );
                let dot1 = vec_dot_f32_1q_1k_avx512(q_ptrs[4], k_ptr, head_dim, scale);
                out_scores[..4].copy_from_slice(&dots0);
                out_scores[4] = dot1;
                return;
            } else if actual_br == 4 {
                let dots = vec_dot_f32_4q_1k_avx512(
                    q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3],
                    k_ptr,
                    head_dim,
                    scale,
                );
                out_scores[..4].copy_from_slice(&dots);
                return;
            } else if actual_br == 3 {
                let dots0 = vec_dot_f32_2q_1k_avx512(
                    q_ptrs[0], q_ptrs[1],
                    k_ptr, head_dim, scale,
                );
                let dot1 = vec_dot_f32_1q_1k_avx512(q_ptrs[2], k_ptr, head_dim, scale);
                out_scores[..2].copy_from_slice(&dots0);
                out_scores[2] = dot1;
                return;
            } else if actual_br == 2 {
                let dots = vec_dot_f32_2q_1k_avx512(
                    q_ptrs[0], q_ptrs[1],
                    k_ptr,
                    head_dim,
                    scale,
                );
                out_scores[..2].copy_from_slice(&dots);
                return;
            } else if actual_br == 1 {
                out_scores[0] = vec_dot_f32_1q_1k_avx512(q_ptrs[0], k_ptr, head_dim, scale);
                return;
            }
        }

        if crate::kernels::has_avx2() && crate::kernels::has_fma() && head_dim >= 8 {
            if actual_br == 8 {
                let dots0 = vec_dot_f32_4q_1k_avx2(
                    q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3],
                    k_ptr, head_dim, scale,
                );
                let dots1 = vec_dot_f32_4q_1k_avx2(
                    q_ptrs[4], q_ptrs[5], q_ptrs[6], q_ptrs[7],
                    k_ptr, head_dim, scale,
                );
                out_scores[..4].copy_from_slice(&dots0);
                out_scores[4..8].copy_from_slice(&dots1);
                return;
            } else if actual_br == 4 {
                let dots = vec_dot_f32_4q_1k_avx2(
                    q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3],
                    k_ptr, head_dim, scale,
                );
                out_scores[..4].copy_from_slice(&dots);
                return;
            } else if actual_br == 2 {
                let dots = vec_dot_f32_2q_1k_avx2(
                    q_ptrs[0], q_ptrs[1],
                    k_ptr, head_dim, scale,
                );
                out_scores[0] = dots[0];
                out_scores[1] = dots[1];
                return;
            } else if actual_br == 6 {
                let dots0 = vec_dot_f32_4q_1k_avx2(
                    q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3],
                    k_ptr, head_dim, scale,
                );
                let dots1 = vec_dot_f32_2q_1k_avx2(
                    q_ptrs[4], q_ptrs[5],
                    k_ptr, head_dim, scale,
                );
                out_scores[..4].copy_from_slice(&dots0);
                out_scores[4] = dots1[0];
                out_scores[5] = dots1[1];
                return;
            } else if actual_br == 3 {
                let dots = vec_dot_f32_2q_1k_avx2(
                    q_ptrs[0], q_ptrs[1],
                    k_ptr, head_dim, scale,
                );
                out_scores[0] = dots[0];
                out_scores[1] = dots[1];
                let q2 = std::slice::from_raw_parts(q_ptrs[2], head_dim);
                let k_slice = std::slice::from_raw_parts(k_ptr, head_dim);
                out_scores[2] = vec_dot_f32(q2, k_slice) * scale;
                return;
            } else if actual_br == 1 {
                let q0 = std::slice::from_raw_parts(q_ptrs[0], head_dim);
                let k_slice = std::slice::from_raw_parts(k_ptr, head_dim);
                out_scores[0] = vec_dot_f32(q0, k_slice) * scale;
                return;
            }
        }
    }
    let k_slice = std::slice::from_raw_parts(k_ptr, head_dim);
    for i in 0..actual_br {
        let q_slice = std::slice::from_raw_parts(q_ptrs[i], head_dim);
        out_scores[i] = vec_dot_f32(q_slice, k_slice) * scale;
    }
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,fma")]
// SAFETY: Caller guarantees AVX-512F/VL/FMA support, `v` points to `n` readable `f32` values, and `out[0..8]` point to `n` non-aliasing mutable `f32` values.
pub(super) unsafe fn vec_accumulate_value_8q_1v_avx512(
    out: [*mut f32; 8],
    v: *const f32,
    n: usize,
    p: [f32; 8],
) {
    // SAFETY: Caller guarantees AVX-512F/VL/FMA and valid non-aliasing `out[0..8]`/`v` pointers for `n` floats.
    unsafe {
    let p0_vec = _mm512_set1_ps(p[0]);
    let p1_vec = _mm512_set1_ps(p[1]);
    let p2_vec = _mm512_set1_ps(p[2]);
    let p3_vec = _mm512_set1_ps(p[3]);
    let p4_vec = _mm512_set1_ps(p[4]);
    let p5_vec = _mm512_set1_ps(p[5]);
    let p6_vec = _mm512_set1_ps(p[6]);
    let p7_vec = _mm512_set1_ps(p[7]);

    let mut i = 0;
    while i + 16 <= n {
        let v_vec = _mm512_loadu_ps(v.add(i));

        let o0 = _mm512_loadu_ps(out[0].add(i));
        _mm512_storeu_ps(out[0].add(i), _mm512_fmadd_ps(p0_vec, v_vec, o0));

        let o1 = _mm512_loadu_ps(out[1].add(i));
        _mm512_storeu_ps(out[1].add(i), _mm512_fmadd_ps(p1_vec, v_vec, o1));

        let o2 = _mm512_loadu_ps(out[2].add(i));
        _mm512_storeu_ps(out[2].add(i), _mm512_fmadd_ps(p2_vec, v_vec, o2));

        let o3 = _mm512_loadu_ps(out[3].add(i));
        _mm512_storeu_ps(out[3].add(i), _mm512_fmadd_ps(p3_vec, v_vec, o3));

        let o4 = _mm512_loadu_ps(out[4].add(i));
        _mm512_storeu_ps(out[4].add(i), _mm512_fmadd_ps(p4_vec, v_vec, o4));

        let o5 = _mm512_loadu_ps(out[5].add(i));
        _mm512_storeu_ps(out[5].add(i), _mm512_fmadd_ps(p5_vec, v_vec, o5));

        let o6 = _mm512_loadu_ps(out[6].add(i));
        _mm512_storeu_ps(out[6].add(i), _mm512_fmadd_ps(p6_vec, v_vec, o6));

        let o7 = _mm512_loadu_ps(out[7].add(i));
        _mm512_storeu_ps(out[7].add(i), _mm512_fmadd_ps(p7_vec, v_vec, o7));

        i += 16;
    }
    while i < n {
        let val = *v.add(i);
        *out[0].add(i) += p[0] * val;
        *out[1].add(i) += p[1] * val;
        *out[2].add(i) += p[2] * val;
        *out[3].add(i) += p[3] * val;
        *out[4].add(i) += p[4] * val;
        *out[5].add(i) += p[5] * val;
        *out[6].add(i) += p[6] * val;
        *out[7].add(i) += p[7] * val;
        i += 1;
    }
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,fma")]
// SAFETY: Caller guarantees AVX-512F/VL/FMA support, `v` points to `n` readable `f32` values, and `out0..out3` point to `n` non-aliasing mutable `f32` values.
pub(super) unsafe fn vec_accumulate_value_4q_1v_avx512(
    out0: *mut f32,
    out1: *mut f32,
    out2: *mut f32,
    out3: *mut f32,
    v: *const f32,
    n: usize,
    p0: f32,
    p1: f32,
    p2: f32,
    p3: f32,
) {
    // SAFETY: Caller guarantees AVX-512F/VL/FMA and valid `out0..out3`/`v` pointers for `n` floats.
    unsafe {
    let p0_vec = _mm512_set1_ps(p0);
    let p1_vec = _mm512_set1_ps(p1);
    let p2_vec = _mm512_set1_ps(p2);
    let p3_vec = _mm512_set1_ps(p3);

    let mut i = 0;
    while i + 16 <= n {
        let v_vec = _mm512_loadu_ps(v.add(i));

        let o0 = _mm512_loadu_ps(out0.add(i));
        _mm512_storeu_ps(out0.add(i), _mm512_fmadd_ps(p0_vec, v_vec, o0));

        let o1 = _mm512_loadu_ps(out1.add(i));
        _mm512_storeu_ps(out1.add(i), _mm512_fmadd_ps(p1_vec, v_vec, o1));

        let o2 = _mm512_loadu_ps(out2.add(i));
        _mm512_storeu_ps(out2.add(i), _mm512_fmadd_ps(p2_vec, v_vec, o2));

        let o3 = _mm512_loadu_ps(out3.add(i));
        _mm512_storeu_ps(out3.add(i), _mm512_fmadd_ps(p3_vec, v_vec, o3));

        i += 16;
    }
    while i < n {
        let val = *v.add(i);
        *out0.add(i) += p0 * val;
        *out1.add(i) += p1 * val;
        *out2.add(i) += p2 * val;
        *out3.add(i) += p3 * val;
        i += 1;
    }
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,fma")]
// SAFETY: Caller guarantees AVX-512F/VL/FMA support, `v` points to `n` readable `f32` values, and `out0` and `out1` point to `n` non-aliasing mutable `f32` values.
pub(super) unsafe fn vec_accumulate_value_2q_1v_avx512(
    out0: *mut f32,
    out1: *mut f32,
    v: *const f32,
    n: usize,
    p0: f32,
    p1: f32,
) {
    // SAFETY: Caller guarantees AVX-512F/VL/FMA and valid `out0`/`out1`/`v` pointers for `n` floats.
    unsafe {
    let p0_vec = _mm512_set1_ps(p0);
    let p1_vec = _mm512_set1_ps(p1);

    let mut i = 0;
    while i + 16 <= n {
        let v_vec = _mm512_loadu_ps(v.add(i));

        let o0 = _mm512_loadu_ps(out0.add(i));
        _mm512_storeu_ps(out0.add(i), _mm512_fmadd_ps(p0_vec, v_vec, o0));

        let o1 = _mm512_loadu_ps(out1.add(i));
        _mm512_storeu_ps(out1.add(i), _mm512_fmadd_ps(p1_vec, v_vec, o1));

        i += 16;
    }
    while i < n {
        let val = *v.add(i);
        *out0.add(i) += p0 * val;
        *out1.add(i) += p1 * val;
        i += 1;
    }
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,fma")]
// SAFETY: Caller guarantees AVX-512F/VL/FMA support, `v` points to `n` readable `f32` values, and `out0` points to `n` non-aliasing mutable `f32` values.
pub(super) unsafe fn vec_accumulate_value_1q_1v_avx512(
    out0: *mut f32,
    v: *const f32,
    n: usize,
    p0: f32,
) {
    // SAFETY: Caller guarantees AVX-512F/VL/FMA and valid `out0`/`v` pointers for `n` floats.
    unsafe {
    let p0_vec = _mm512_set1_ps(p0);

    let mut i = 0;
    while i + 16 <= n {
        let v_vec = _mm512_loadu_ps(v.add(i));
        let o0 = _mm512_loadu_ps(out0.add(i));
        _mm512_storeu_ps(out0.add(i), _mm512_fmadd_ps(p0_vec, v_vec, o0));
        i += 16;
    }
    while i < n {
        let val = *v.add(i);
        *out0.add(i) += p0 * val;
        i += 1;
    }
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller guarantees AVX2/FMA support, `v` points to `n` readable `f32` values, and `out0..out3` point to `n` non-aliasing mutable `f32` values.
pub(super) unsafe fn vec_accumulate_value_4q_1v_avx2(
    out0: *mut f32,
    out1: *mut f32,
    out2: *mut f32,
    out3: *mut f32,
    v: *const f32,
    n: usize,
    p0: f32,
    p1: f32,
    p2: f32,
    p3: f32,
) {
    // SAFETY: Caller guarantees AVX2/FMA and valid `out0..out3`/`v` pointers for `n` floats.
    unsafe {
    let p0_vec = _mm256_set1_ps(p0);
    let p1_vec = _mm256_set1_ps(p1);
    let p2_vec = _mm256_set1_ps(p2);
    let p3_vec = _mm256_set1_ps(p3);

    let mut i = 0;
    while i + 8 <= n {
        let v_vec = _mm256_loadu_ps(v.add(i));

        let o0 = _mm256_loadu_ps(out0.add(i));
        _mm256_storeu_ps(out0.add(i), _mm256_fmadd_ps(p0_vec, v_vec, o0));

        let o1 = _mm256_loadu_ps(out1.add(i));
        _mm256_storeu_ps(out1.add(i), _mm256_fmadd_ps(p1_vec, v_vec, o1));

        let o2 = _mm256_loadu_ps(out2.add(i));
        _mm256_storeu_ps(out2.add(i), _mm256_fmadd_ps(p2_vec, v_vec, o2));

        let o3 = _mm256_loadu_ps(out3.add(i));
        _mm256_storeu_ps(out3.add(i), _mm256_fmadd_ps(p3_vec, v_vec, o3));

        i += 8;
    }
    while i < n {
        let val = *v.add(i);
        *out0.add(i) += p0 * val;
        *out1.add(i) += p1 * val;
        *out2.add(i) += p2 * val;
        *out3.add(i) += p3 * val;
        i += 1;
    }
}}
