// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Fused RMSNorm, residual addition, bias addition, and pair-quantization pipelines.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use crate::error::GeruError;

#[cfg(target_arch = "x86_64")]
use super::isa::{has_avx2, has_avx512bw, has_avx512f, has_avx512vl, has_fma};
#[cfg(target_arch = "x86_64")]
use super::isa::{hsum256_ps};
use super::quant_q8_1::{BlockQ8_1Pair, quantize_pair_block_q8_1_scalar};
#[cfg(target_arch = "x86_64")]
use super::quant_q8_1::{quantize_pair_row_blocks_avx2, quantize_pair_row_blocks_avx512, quantize_pair_vecs_q8_1_avx512};
use super::thread_pool::{global_thread_pool};

// Fused Register-Resident Operators

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller ensures AVX2 and FMA are available; loads read only within x via bounded chunks and scalar tail.
unsafe fn sum_sq_avx2_fma(x: &[f32]) -> f32 { unsafe {
    let n = x.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;
    let ptr = x.as_ptr();

    while i + 16 <= n {
        let v0 = _mm256_loadu_ps(ptr.add(i));
        let v1 = _mm256_loadu_ps(ptr.add(i + 8));
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        acc1 = _mm256_fmadd_ps(v1, v1, acc1);
        i += 16;
    }
    if i + 8 <= n {
        let v0 = _mm256_loadu_ps(ptr.add(i));
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        i += 8;
    }
    let mut total = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        let v = *ptr.add(i);
        total += v * v;
        i += 1;
    }
    total
}}

/// # Safety
///
/// Requires AVX-512F + FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
pub(super) unsafe fn sum_sq_avx512_fma(x: &[f32]) -> f32 {
    // SAFETY: Caller guarantees AVX-512F + FMA; pointer loads stay within `x[..x.len()]`.
    unsafe {
    let n = x.len();
    let ptr = x.as_ptr();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0;

    while i + 32 <= n {
        let v0 = _mm512_loadu_ps(ptr.add(i));
        let v1 = _mm512_loadu_ps(ptr.add(i + 16));
        acc0 = _mm512_fmadd_ps(v0, v0, acc0);
        acc1 = _mm512_fmadd_ps(v1, v1, acc1);
        i += 32;
    }
    if i + 16 <= n {
        let v0 = _mm512_loadu_ps(ptr.add(i));
        acc0 = _mm512_fmadd_ps(v0, v0, acc0);
        i += 16;
    }
    let sum512 = _mm512_add_ps(acc0, acc1);
    let sum256 = _mm256_add_ps(
        _mm512_castps512_ps256(sum512),
        _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(sum512))),
    );
    let mut total = hsum256_ps(sum256);
    while i < n {
        let v = *ptr.add(i);
        total += v * v;
        i += 1;
    }
    total
}}

#[derive(Clone, Copy)]
pub(crate) enum RmsnormIsa {
    #[cfg(target_arch = "x86_64")]
    Avx512Fma { has_avx2: bool },
    #[cfg(target_arch = "x86_64")]
    Avx512Only { has_avx2: bool },
    #[cfg(target_arch = "x86_64")]
    Avx2Fma,
    #[cfg(target_arch = "x86_64")]
    Avx2Only,
    Scalar,
}

impl RmsnormIsa {
    #[inline(always)]
    pub(crate) fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let avx512f = has_avx512f();
            let avx2 = has_avx2();
            let fma = has_fma();
            if avx512f && fma {
                Self::Avx512Fma { has_avx2: avx2 }
            } else if avx512f {
                Self::Avx512Only { has_avx2: avx2 }
            } else if avx2 && fma {
                Self::Avx2Fma
            } else if avx2 {
                Self::Avx2Only
            } else {
                Self::Scalar
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self::Scalar
        }
    }
}

#[inline]
fn sum_sq_f32_with_isa(x: &[f32], isa: RmsnormIsa) -> f32 {
    #[cfg(target_arch = "x86_64")]
    match isa {
        RmsnormIsa::Avx512Fma { has_avx2 } => {
            if x.len() >= 32 {
                // SAFETY: `Avx512Fma` verified `has_avx512f() && has_fma()`.
                return unsafe { sum_sq_avx512_fma(x) };
            }
            if has_avx2 && x.len() >= 16 {
                // SAFETY: `has_avx2` and `has_fma()` verified at dispatch.
                return unsafe { sum_sq_avx2_fma(x) };
            }
        }
        RmsnormIsa::Avx2Fma => {
            if x.len() >= 16 {
                // SAFETY: `Avx2Fma` verified `has_avx2() && has_fma()`.
                return unsafe { sum_sq_avx2_fma(x) };
            }
        }
        RmsnormIsa::Avx512Only { .. } | RmsnormIsa::Avx2Only | RmsnormIsa::Scalar => {}
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = isa;
    x.iter().map(|&v| v * v).sum()
}

/// Computes the sum of squared elements `sum(x_i^2)` with AVX-512 / AVX2 FMA acceleration.
pub fn sum_sq_f32(x: &[f32]) -> f32 {
    sum_sq_f32_with_isa(x, RmsnormIsa::detect())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
// SAFETY: fused norm/activation kernel. Pointers derive from live Rust slices; AVX-512F pinned by dispatch chain above. Writes confined to designated output slices.
unsafe fn rmsnorm_scale_avx512(x: &[f32], gamma: &[f32], rms: f32, out: &mut [f32]) { unsafe {
    let d = x.len();
    let rms_vec = _mm512_set1_ps(rms);
    let mut i = 0;
    let x_ptr = x.as_ptr();
    let g_ptr = gamma.as_ptr();
    let o_ptr = out.as_mut_ptr();

    while i + 32 <= d {
        let vx0 = _mm512_loadu_ps(x_ptr.add(i));
        let vx1 = _mm512_loadu_ps(x_ptr.add(i + 16));
        let vg0 = _mm512_loadu_ps(g_ptr.add(i));
        let vg1 = _mm512_loadu_ps(g_ptr.add(i + 16));
        let res0 = _mm512_mul_ps(_mm512_mul_ps(vx0, rms_vec), vg0);
        let res1 = _mm512_mul_ps(_mm512_mul_ps(vx1, rms_vec), vg1);
        _mm512_storeu_ps(o_ptr.add(i), res0);
        _mm512_storeu_ps(o_ptr.add(i + 16), res1);
        i += 32;
    }
    while i + 16 <= d {
        let vx = _mm512_loadu_ps(x_ptr.add(i));
        let vg = _mm512_loadu_ps(g_ptr.add(i));
        let res = _mm512_mul_ps(_mm512_mul_ps(vx, rms_vec), vg);
        _mm512_storeu_ps(o_ptr.add(i), res);
        i += 16;
    }
    while i < d {
        *o_ptr.add(i) = (*x_ptr.add(i)) * rms * (*g_ptr.add(i));
        i += 1;
    }
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
// SAFETY: fused norm kernel. Pointers derive from live Rust slices whose element counts equal `x.len()`; AVX2 is pinned by the dispatch chain above. Writes are confined to `out`.
unsafe fn rmsnorm_scale_avx2(x: &[f32], gamma: &[f32], rms: f32, out: &mut [f32]) { unsafe {
    let d = x.len();
    let rms_vec = _mm256_set1_ps(rms);
    let mut i = 0;
    let x_ptr = x.as_ptr();
    let g_ptr = gamma.as_ptr();
    let o_ptr = out.as_mut_ptr();

    while i + 8 <= d {
        let vx = _mm256_loadu_ps(x_ptr.add(i));
        let vg = _mm256_loadu_ps(g_ptr.add(i));
        let res = _mm256_mul_ps(_mm256_mul_ps(vx, rms_vec), vg);
        _mm256_storeu_ps(o_ptr.add(i), res);
        i += 8;
    }
    while i < d {
        *o_ptr.add(i) = (*x_ptr.add(i)) * rms * (*g_ptr.add(i));
        i += 1;
    }
}}

/// Compute `1 / sqrt(sum_sq / d + eps)` safely, returning `0.0` when variance underflows to 0 or is non-finite.
#[inline(always)]
fn inv_rms_from_sum_sq(sum_sq: f32, d: usize, eps: f32) -> f32 {
    let rms_arg = (sum_sq / (d as f32)) + eps;
    if rms_arg > 0.0 && rms_arg.is_finite() {
        1.0 / rms_arg.sqrt()
    } else {
        0.0
    }
}

#[inline]
pub(crate) fn fused_rmsnorm_with_isa(x: &[f32], gamma: &[f32], eps: f32, out: &mut [f32], isa: RmsnormIsa) {
    let d = x.len();
    if d == 0 {
        return;
    }
    let sum_sq = sum_sq_f32_with_isa(x, isa);
    let rms = inv_rms_from_sum_sq(sum_sq, d, eps);

    #[cfg(target_arch = "x86_64")]
    if gamma.len() >= d && out.len() >= d {
        match isa {
            RmsnormIsa::Avx512Fma { has_avx2 } | RmsnormIsa::Avx512Only { has_avx2 } => {
                if d >= 16 {
                    // SAFETY: AVX-512F verified at dispatch; `gamma.len() >= d && out.len() >= d`.
                    unsafe { rmsnorm_scale_avx512(x, gamma, rms, out); }
                    return;
                }
                if has_avx2 && d >= 8 {
                    // SAFETY: AVX2 verified at dispatch; `gamma.len() >= d && out.len() >= d`.
                    unsafe { rmsnorm_scale_avx2(x, gamma, rms, out); }
                    return;
                }
            }
            RmsnormIsa::Avx2Fma | RmsnormIsa::Avx2Only => {
                if d >= 8 {
                    // SAFETY: AVX2 verified at dispatch; `gamma.len() >= d && out.len() >= d`.
                    unsafe { rmsnorm_scale_avx2(x, gamma, rms, out); }
                    return;
                }
            }
            RmsnormIsa::Scalar => {}
        }
    }

    for i in 0..d {
        out[i] = x[i] * rms * *gamma.get(i).unwrap_or(&1.0);
    }
}

/// ### 1. Fused RMSNorm
/// Computes RMSNorm(x, gamma, eps).
pub fn fused_rmsnorm(x: &[f32], gamma: &[f32], eps: f32, out: &mut [f32]) {
    fused_rmsnorm_with_isa(x, gamma, eps, out, RmsnormIsa::detect());
}

/// # Safety
///
/// Requires AVX2 support; `gamma.len()` must be `>= head.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn in_place_rms_norm_avx2(head: &mut [f32], gamma: &[f32], rms: f32) {
    let d = head.len();
    let rms_vec = _mm256_set1_ps(rms);
    let mut i = 0;
    let h_ptr = head.as_mut_ptr();
    let g_ptr = gamma.as_ptr();
    // SAFETY: Caller guarantees AVX2 support and `gamma.len() >= head.len()`.
    unsafe {
        while i + 8 <= d {
            let vh = _mm256_loadu_ps(h_ptr.add(i));
            let vg = _mm256_loadu_ps(g_ptr.add(i));
            let res = _mm256_mul_ps(_mm256_mul_ps(vh, rms_vec), vg);
            _mm256_storeu_ps(h_ptr.add(i), res);
            i += 8;
        }
        while i < d {
            *h_ptr.add(i) = (*h_ptr.add(i)) * rms * (*g_ptr.add(i));
            i += 1;
        }
    }
}

/// Computes in-place RMSNorm on a head slice: `head[i] = head[i] * rms * gamma[i]`.
pub fn in_place_rms_norm(head: &mut [f32], gamma: &[f32], eps: f32) {
    let d = head.len();
    if d == 0 {
        return;
    }
    let sum_sq = sum_sq_f32(head);
    let rms = inv_rms_from_sum_sq(sum_sq, d, eps);

    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && d >= 8 && gamma.len() >= d {
            // SAFETY: AVX2 verified via `has_avx2()`, `gamma.len() >= d`.
            unsafe { in_place_rms_norm_avx2(head, gamma, rms) };
            return;
        }
    }

    for (i, x) in head.iter_mut().enumerate() {
        let g = gamma.get(i).copied().unwrap_or(1.0);
        *x = *x * rms * g;
    }
}

#[derive(Clone, Copy)]
pub(crate) enum ResidualRmsnormIsa {
    #[cfg(target_arch = "x86_64")]
    Avx512Fma,
    #[cfg(target_arch = "x86_64")]
    Avx2Fma,
    Scalar,
}

impl ResidualRmsnormIsa {
    #[inline(always)]
    pub(crate) fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let avx2 = has_avx2();
            let fma = has_fma();
            if avx2 && fma && has_avx512f() {
                Self::Avx512Fma
            } else if avx2 && fma {
                Self::Avx2Fma
            } else {
                Self::Scalar
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self::Scalar
        }
    }
}

#[inline]
pub(crate) fn fused_residual_add_rmsnorm_with_isa(
    h: &mut [f32],
    delta: &[f32],
    gamma: &[f32],
    eps: f32,
    out_normed: &mut [f32],
    isa: ResidualRmsnormIsa,
) {
    let d = h.len();

    #[cfg(target_arch = "x86_64")]
    if delta.len() >= d && gamma.len() >= d && out_normed.len() >= d {
        match isa {
            ResidualRmsnormIsa::Avx512Fma if d >= 16 => {
                let sum_sq = if d >= 32 {
                    // SAFETY: `Avx512Fma` verified `avx512f && fma` and `d >= 32`.
                    unsafe { residual_add_sum_sq_avx512(h, delta) }
                } else {
                    // SAFETY: `Avx512Fma` verified `avx2 && fma`.
                    unsafe { residual_add_sum_sq_avx2(h, delta) }
                };
                let rms = inv_rms_from_sum_sq(sum_sq, d, eps);
                // SAFETY: `Avx512Fma` verified `avx512f` and slice lengths >= `d`.
                unsafe {
                    rmsnorm_scale_avx512(h, gamma, rms, out_normed);
                }
                return;
            }
            ResidualRmsnormIsa::Avx512Fma | ResidualRmsnormIsa::Avx2Fma if d >= 8 => {
                // SAFETY: Both `Avx512Fma` and `Avx2Fma` verify `avx2 && fma` and slice lengths >= `d`.
                let sum_sq = unsafe { residual_add_sum_sq_avx2(h, delta) };
                let rms = inv_rms_from_sum_sq(sum_sq, d, eps);
                // SAFETY: `Avx2Fma` verified `avx2` and slice lengths >= `d`.
                unsafe {
                    rmsnorm_scale_avx2(h, gamma, rms, out_normed);
                }
                return;
            }
            _ => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = isa;

    let mut sum_sq = 0.0f32;
    for i in 0..d {
        let val = h[i] + delta.get(i).copied().unwrap_or(0.0);
        h[i] = val;
        sum_sq += val * val;
    }

    let rms = inv_rms_from_sum_sq(sum_sq, d, eps);
    for i in 0..d {
        out_normed[i] = h[i] * rms * gamma.get(i).copied().unwrap_or(1.0);
    }
}

/// ### 3. Fused Residual Addition & RMSNorm
///
/// Adds residual `h[i] += delta[i]` while simultaneously accumulating `sum(h[i]^2)`,
/// computing normalized values for Pre-FFN RMSNorm in a single memory sweep.
///
/// Both passes are AVX2-vectorized (replacing an earlier scalar loop over `0..d`).
pub fn fused_residual_add_rmsnorm(
    h: &mut [f32],
    delta: &[f32],
    gamma: &[f32],
    eps: f32,
    out_normed: &mut [f32],
) {
    fused_residual_add_rmsnorm_with_isa(h, delta, gamma, eps, out_normed, ResidualRmsnormIsa::detect());
}

/// Computes `sum((h[i] + delta[i])^2)` while updating `h[i] += delta[i]` in place via AVX-512 FMA.
///
/// # Safety
///
/// Caller guarantees AVX-512F+FMA and `delta.len() >= h.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
pub(super) unsafe fn residual_add_sum_sq_avx512(h: &mut [f32], delta: &[f32]) -> f32 {
    // SAFETY: Loop bounds guard 32- and 16-lane vector offsets within `h.len() <= delta.len()`.
    unsafe {
    let d = h.len();
    let h_ptr = h.as_mut_ptr();
    let d_ptr = delta.as_ptr();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0;

    while i + 32 <= d {
        let v0 = _mm512_loadu_ps(h_ptr.add(i));
        let v1 = _mm512_loadu_ps(h_ptr.add(i + 16));
        let g0 = _mm512_loadu_ps(d_ptr.add(i));
        let g1 = _mm512_loadu_ps(d_ptr.add(i + 16));
        let s0 = _mm512_add_ps(v0, g0);
        let s1 = _mm512_add_ps(v1, g1);
        _mm512_storeu_ps(h_ptr.add(i), s0);
        _mm512_storeu_ps(h_ptr.add(i + 16), s1);
        acc0 = _mm512_fmadd_ps(s0, s0, acc0);
        acc1 = _mm512_fmadd_ps(s1, s1, acc1);
        i += 32;
    }
    if i + 16 <= d {
        let v0 = _mm512_loadu_ps(h_ptr.add(i));
        let g0 = _mm512_loadu_ps(d_ptr.add(i));
        let s0 = _mm512_add_ps(v0, g0);
        _mm512_storeu_ps(h_ptr.add(i), s0);
        acc0 = _mm512_fmadd_ps(s0, s0, acc0);
        i += 16;
    }
    let sum512 = _mm512_add_ps(acc0, acc1);
    let sum256 = _mm256_add_ps(
        _mm512_castps512_ps256(sum512),
        _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(sum512))),
    );
    let mut total = hsum256_ps(sum256);
    while i < d {
        let val = *h_ptr.add(i) + *d_ptr.add(i);
        *h_ptr.add(i) = val;
        total += val * val;
        i += 1;
    }
    total
}}

/// AVX2+FMA pass 1 of the fused residual add + RMSNorm: `h[i] += delta[i]`
/// while accumulating `sum(h[i]^2)` in two FMA chains.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller ensures AVX2 and FMA are available and h.len() <= delta.len(); reads from delta and updates to h stay within h.len().
unsafe fn residual_add_sum_sq_avx2(h: &mut [f32], delta: &[f32]) -> f32 { unsafe {
    let d = h.len();
    let h_ptr = h.as_mut_ptr();
    let d_ptr = delta.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;

    while i + 16 <= d {
        let v0 = _mm256_loadu_ps(h_ptr.add(i));
        let v1 = _mm256_loadu_ps(h_ptr.add(i + 8));
        let g0 = _mm256_loadu_ps(d_ptr.add(i));
        let g1 = _mm256_loadu_ps(d_ptr.add(i + 8));
        let s0 = _mm256_add_ps(v0, g0);
        let s1 = _mm256_add_ps(v1, g1);
        _mm256_storeu_ps(h_ptr.add(i), s0);
        _mm256_storeu_ps(h_ptr.add(i + 8), s1);
        acc0 = _mm256_fmadd_ps(s0, s0, acc0);
        acc1 = _mm256_fmadd_ps(s1, s1, acc1);
        i += 16;
    }
    if i + 8 <= d {
        let v0 = _mm256_loadu_ps(h_ptr.add(i));
        let g0 = _mm256_loadu_ps(d_ptr.add(i));
        let s0 = _mm256_add_ps(v0, g0);
        _mm256_storeu_ps(h_ptr.add(i), s0);
        acc0 = _mm256_fmadd_ps(s0, s0, acc0);
        i += 8;
    }
    let mut total = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < d {
        let val = *h_ptr.add(i) + *d_ptr.add(i);
        *h_ptr.add(i) = val;
        total += val * val;
        i += 1;
    }
    total
}}

// Parallel Per-Token Batch Operators

/// Minimum row count before a per-token batch operator is worth a pool dispatch
/// (a dispatch costs tens of microseconds; a 2560-element row op is ~1 us).
pub(super) const TOKEN_PARALLEL_MIN_ROWS: usize = 16;

/// Upper bound on pool workers for the stack-backed task array.
const MAX_ROW_TASKS: usize = 32;

/// Upper bound on pool workers for the stack-backed task arrays at
/// `execute_batch_scoped_slice` call sites (avoids per-pass
/// `Vec::with_capacity(num_threads)` heap allocations). Partitioners clamp their task counts with
/// `.min(MAX_STACK_TASKS)`; the array itself lives on the caller's stack, so
/// dispatching costs zero heap traffic.
pub const MAX_STACK_TASKS: usize = 32;

/// Row-claim step size for the work-stealing loop (keeps tails balanced on
/// hybrid cores without atomically claiming every single row).
const ROW_CLAIM_CHUNK: usize = 4;

/// Runs `op(start_row, end_row)` over `0..rows`, splitting the row range across
/// the global pool. Small row counts and single-threaded configs execute inline.
///
/// `op` must be safe to run concurrently on disjoint row ranges. The task array
/// lives on the caller's stack (no per-dispatch heap allocation).
pub(super) fn parallel_row_ranges(op: &(dyn Fn(usize, usize) + Sync), rows: usize, num_threads: usize) -> Result<(), GeruError> {
    if rows == 0 {
        return Ok(());
    }
    if num_threads <= 1 || rows < TOKEN_PARALLEL_MIN_ROWS {
        op(0, rows);
        return Ok(());
    }
    let workers = global_thread_pool().effective_worker_count(num_threads).min(MAX_ROW_TASKS);
    if workers <= 1 {
        op(0, rows);
        return Ok(());
    }

    let next = AtomicUsize::new(0);
    let mut tasks: [Option<_>; MAX_ROW_TASKS] = std::array::from_fn(|_| None);
    for slot in tasks.iter_mut().take(workers) {
        let next = &next;
        *slot = Some(move || {
            loop {
                let start = next.fetch_add(ROW_CLAIM_CHUNK, Ordering::Relaxed);
                if start >= rows {
                    break;
                }
                let end = (start + ROW_CLAIM_CHUNK).min(rows);
                op(start, end);
            }
        });
    }
    global_thread_pool().execute_batch_scoped_slice(&mut tasks[..workers])
}

/// Runs `op(start_row, end_row)` over `0..rows` along even-row (`2`-row)
/// boundaries so adjacent rows `(2p, 2p+1)` sharing a 64-byte
/// `UnifiedU8PairBlock` cacheline are never written by different threads.
pub(super) fn parallel_even_row_ranges(op: &(dyn Fn(usize, usize) + Sync), rows: usize, num_threads: usize) -> Result<(), GeruError> {
    if rows == 0 {
        return Ok(());
    }
    if num_threads <= 1 || rows < TOKEN_PARALLEL_MIN_ROWS {
        op(0, rows);
        return Ok(());
    }
    let n_pairs = rows.div_ceil(2);
    let workers = global_thread_pool()
        .effective_worker_count(num_threads)
        .min(MAX_ROW_TASKS)
        .min(n_pairs);
    if workers <= 1 {
        op(0, rows);
        return Ok(());
    }

    let base_pairs = n_pairs / workers;
    let rem_pairs = n_pairs % workers;
    let mut tasks: [Option<_>; MAX_ROW_TASKS] = std::array::from_fn(|_| None);
    let mut cur_pair = 0usize;
    for (w, slot) in tasks.iter_mut().take(workers).enumerate() {
        let take = base_pairs + usize::from(w < rem_pairs);
        let r0 = cur_pair * 2;
        let r1 = ((cur_pair + take) * 2).min(rows);
        cur_pair += take;
        *slot = Some(move || {
            if r0 < r1 {
                op(r0, r1);
            }
        });
    }
    global_thread_pool().execute_batch_scoped_slice(&mut tasks[..workers])
}

/// Batch pre-attention RMSNorm over `[rows, d_model]`.
/// `hidden` is read, `normed` is written; rows are split across the pool.
pub fn fused_rmsnorm_batch(
    hidden: &[f32],
    gamma: &[f32],
    eps: f32,
    normed: &mut [f32],
    d_model: usize,
    num_threads: usize,
) -> Result<(), GeruError> {
    if d_model == 0 {
        return Ok(());
    }
    let rows = hidden.len() / d_model;
    if rows == 0 {
        return Ok(());
    }
    if gamma.len() < d_model {
        return Err(GeruError::DimensionMismatch {
            expected: vec![d_model as u64],
            actual: vec![gamma.len() as u64],
            context: "fused_rmsnorm_batch gamma too small".to_string(),
        });
    }
    let needed = rows
        .checked_mul(d_model)
        .ok_or_else(|| GeruError::Custom("fused_rmsnorm_batch size overflow".into()))?;
    if normed.len() < needed {
        return Err(GeruError::DimensionMismatch {
            expected: vec![needed as u64],
            actual: vec![normed.len() as u64],
            context: "fused_rmsnorm_batch normed too small".to_string(),
        });
    }
    let x_ptr = hidden.as_ptr() as usize;
    let o_ptr = normed.as_mut_ptr() as usize;
    let g_ptr = gamma.as_ptr() as usize;
    let g_len = gamma.len();
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = has_avx512f() && has_fma() && d_model >= 32;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = !use_avx512 && has_avx2() && has_fma() && d_model >= 16;
    let op = move |r0: usize, r1: usize| {
        let x_base = x_ptr as *const f32;
        let o_base = o_ptr as *mut f32;
        // SAFETY: raw intrinsic ops on slice-derived pointers; bounds follow the kernel contract documented at the enclosing safe function.
        let g = unsafe { std::slice::from_raw_parts(g_ptr as *const f32, g_len) };
        #[cfg(target_arch = "x86_64")]
        if use_avx512 {
            // SAFETY: AVX-512F+FMA verified outside worker loop; `r0..r1` disjoint and within validated bounds.
            unsafe { rmsnorm_rows_avx512(x_base, g, eps, o_base, d_model, r0, r1) };
            return;
        } else if use_avx2 {
            // SAFETY: AVX2+FMA verified outside worker loop; `r0..r1` disjoint and within validated bounds.
            unsafe { rmsnorm_rows_avx2(x_base, g, eps, o_base, d_model, r0, r1) };
            return;
        }
        for r in r0..r1 {
            // SAFETY: `r < r1 <= rows`, so `x_base` covers `[r * d_model .. (r + 1) * d_model)` disjointly across workers.
            let x_row = unsafe { std::slice::from_raw_parts(x_base.add(r * d_model), d_model) };
            // SAFETY: `r < r1 <= rows`, so `o_base` covers `[r * d_model .. (r + 1) * d_model)` disjointly across workers.
            let o_row = unsafe { std::slice::from_raw_parts_mut(o_base.add(r * d_model), d_model) };
            fused_rmsnorm(x_row, g, eps, o_row);
        }
    };
    parallel_row_ranges(&op, rows, num_threads)
}

/// Applies RMSNorm across `[r0..r1)` rows using AVX-512F+FMA.
///
/// # Safety
///
/// Caller guarantees AVX-512F+FMA, `g.len() >= d_model`, and `x_base`/`o_base` valid for `r1 * d_model` floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn rmsnorm_rows_avx512(
    x_base: *const f32,
    g: &[f32],
    eps: f32,
    o_base: *mut f32,
    d_model: usize,
    r0: usize,
    r1: usize,
) {
    // SAFETY: Caller guarantees `r0..r1` rows cover `d_model` floats, `g.len() >= d_model`, and AVX-512F+FMA.
    unsafe {
        for r in r0..r1 {
            let x_row = std::slice::from_raw_parts(x_base.add(r * d_model), d_model);
            let o_row = std::slice::from_raw_parts_mut(o_base.add(r * d_model), d_model);
            let rms = inv_rms_from_sum_sq(sum_sq_avx512_fma(x_row), d_model, eps);
            rmsnorm_scale_avx512(x_row, g, rms, o_row);
        }
    }
}

/// Applies RMSNorm across `[r0..r1)` rows using AVX2+FMA.
///
/// # Safety
///
/// Caller guarantees AVX2+FMA, `g.len() >= d_model`, and `x_base`/`o_base` valid for `r1 * d_model` floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rmsnorm_rows_avx2(
    x_base: *const f32,
    g: &[f32],
    eps: f32,
    o_base: *mut f32,
    d_model: usize,
    r0: usize,
    r1: usize,
) {
    // SAFETY: Caller guarantees `r0..r1` rows cover `d_model` floats, `g.len() >= d_model`, and AVX2+FMA.
    unsafe {
        for r in r0..r1 {
            let x_row = std::slice::from_raw_parts(x_base.add(r * d_model), d_model);
            let o_row = std::slice::from_raw_parts_mut(o_base.add(r * d_model), d_model);
            let rms = inv_rms_from_sum_sq(sum_sq_avx2_fma(x_row), d_model, eps);
            rmsnorm_scale_avx2(x_row, g, rms, o_row);
        }
    }
}

/// Adds residual `d_base` into `h_base` and writes RMSNorm output to `o_base` across `[r0..r1)` rows (AVX-512F+FMA).
///
/// # Safety
///
/// Caller guarantees AVX-512F+FMA, `g.len() >= d_model`, and `h_base`/`d_base`/`o_base` valid for `r1 * d_model` floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn residual_add_rmsnorm_rows_avx512(
    h_base: *mut f32,
    d_base: *const f32,
    g: &[f32],
    eps: f32,
    o_base: *mut f32,
    d_model: usize,
    r0: usize,
    r1: usize,
) {
    // SAFETY: Caller guarantees `r0..r1` rows cover `d_model` floats in `h`/`d`/`o`, `g.len() >= d_model`, and AVX-512F+FMA.
    unsafe {
        for r in r0..r1 {
            let h_row = std::slice::from_raw_parts_mut(h_base.add(r * d_model), d_model);
            let d_row = std::slice::from_raw_parts(d_base.add(r * d_model), d_model);
            let o_row = std::slice::from_raw_parts_mut(o_base.add(r * d_model), d_model);
            let rms = inv_rms_from_sum_sq(residual_add_sum_sq_avx512(h_row, d_row), d_model, eps);
            rmsnorm_scale_avx512(h_row, g, rms, o_row);
        }
    }
}

/// Adds residual `d_base` into `h_base` and writes RMSNorm output to `o_base` across `[r0..r1)` rows (AVX2+FMA).
///
/// # Safety
///
/// Caller guarantees AVX2+FMA, `g.len() >= d_model`, and `h_base`/`d_base`/`o_base` valid for `r1 * d_model` floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn residual_add_rmsnorm_rows_avx2(
    h_base: *mut f32,
    d_base: *const f32,
    g: &[f32],
    eps: f32,
    o_base: *mut f32,
    d_model: usize,
    r0: usize,
    r1: usize,
) {
    // SAFETY: Caller guarantees `r0..r1` rows cover `d_model` floats in `h`/`d`/`o`, `g.len() >= d_model`, and AVX2+FMA.
    unsafe {
        for r in r0..r1 {
            let h_row = std::slice::from_raw_parts_mut(h_base.add(r * d_model), d_model);
            let d_row = std::slice::from_raw_parts(d_base.add(r * d_model), d_model);
            let o_row = std::slice::from_raw_parts_mut(o_base.add(r * d_model), d_model);
            let rms = inv_rms_from_sum_sq(residual_add_sum_sq_avx2(h_row, d_row), d_model, eps);
            rmsnorm_scale_avx2(h_row, g, rms, o_row);
        }
    }
}

/// Batch fused residual-add + RMSNorm over `[rows, d_model]`:
/// `h[p] += delta[p]` then RMSNorm into `normed`, AVX2-vectorized per row and
/// split across the pool.
pub fn fused_residual_add_rmsnorm_batch(
    h: &mut [f32],
    delta: &[f32],
    gamma: &[f32],
    eps: f32,
    normed: &mut [f32],
    d_model: usize,
    num_threads: usize,
) -> Result<(), GeruError> {
    if d_model == 0 {
        return Ok(());
    }
    let rows = h.len() / d_model;
    if rows == 0 {
        return Ok(());
    }
    if gamma.len() < d_model {
        return Err(GeruError::DimensionMismatch {
            expected: vec![d_model as u64],
            actual: vec![gamma.len() as u64],
            context: "fused_residual_add_rmsnorm_batch gamma too small".to_string(),
        });
    }
    let needed = rows
        .checked_mul(d_model)
        .ok_or_else(|| GeruError::Custom("fused_residual_add_rmsnorm_batch size overflow".into()))?;
    if delta.len() < needed {
        return Err(GeruError::DimensionMismatch {
            expected: vec![needed as u64],
            actual: vec![delta.len() as u64],
            context: "fused_residual_add_rmsnorm_batch delta too small".to_string(),
        });
    }
    if normed.len() < needed {
        return Err(GeruError::DimensionMismatch {
            expected: vec![needed as u64],
            actual: vec![normed.len() as u64],
            context: "fused_residual_add_rmsnorm_batch normed too small".to_string(),
        });
    }
    let h_ptr = h.as_mut_ptr() as usize;
    let d_ptr = delta.as_ptr() as usize;
    let d_len = delta.len();
    let o_ptr = normed.as_mut_ptr() as usize;
    let g_ptr = gamma.as_ptr() as usize;
    let g_len = gamma.len();
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = has_avx512f() && has_avx2() && has_fma() && d_model >= 32;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = !use_avx512 && has_avx2() && has_fma() && d_model >= 8;
    let op = move |r0: usize, r1: usize| {
        let h_base = h_ptr as *mut f32;
        let d_base = d_ptr as *const f32;
        let o_base = o_ptr as *mut f32;
        // SAFETY: raw intrinsic ops on slice-derived pointers; bounds follow the kernel contract documented at the enclosing safe function.
        let g = unsafe { std::slice::from_raw_parts(g_ptr as *const f32, g_len) };
        #[cfg(target_arch = "x86_64")]
        if use_avx512 {
            // SAFETY: AVX-512F+FMA verified outside worker loop; `r0..r1` disjoint and within validated bounds.
            unsafe { residual_add_rmsnorm_rows_avx512(h_base, d_base, g, eps, o_base, d_model, r0, r1) };
            return;
        } else if use_avx2 {
            // SAFETY: AVX2+FMA verified outside worker loop; `r0..r1` disjoint and within validated bounds.
            unsafe { residual_add_rmsnorm_rows_avx2(h_base, d_base, g, eps, o_base, d_model, r0, r1) };
            return;
        }
        for r in r0..r1 {
            // SAFETY: `r < r1 <= rows`, disjoint mutable row slice in `h_base`.
            let h_row = unsafe { std::slice::from_raw_parts_mut(h_base.add(r * d_model), d_model) };
            // SAFETY: `r < r1 <= rows` and length clamped to remaining `d_len`.
            let d_row = unsafe { std::slice::from_raw_parts(d_base.add(r * d_model), d_model.min(d_len.saturating_sub(r * d_model))) };
            // SAFETY: `r < r1 <= rows`, disjoint mutable row slice in `o_base`.
            let o_row = unsafe { std::slice::from_raw_parts_mut(o_base.add(r * d_model), d_model) };
            fused_residual_add_rmsnorm(h_row, d_row, g, eps, o_row);
        }
    };
    parallel_row_ranges(&op, rows, num_threads)
}

/// Fuses RMSNorm and `BlockQ8_1Pair` quantization for a single pair of rows using AVX-512.
///
/// # Safety
///
/// Caller guarantees AVX-512F/VL/BW+FMA, `x0_row`/`x1_row`/`g` have `>= n_blocks_per_row * 32` floats, and `out_row_pairs` covers `n_blocks_per_row` slots.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn rmsnorm_and_quantize_pair_row_avx512_inner<const NEED_CORR: bool>(
    x0_row: &[f32],
    x1_row: &[f32],
    g: &[f32],
    eps: f32,
    out_row_pairs: *mut BlockQ8_1Pair,
    n_blocks_per_row: usize,
) -> (f32, f32) {
    // SAFETY: `out_row_pairs` covers `n_blocks_per_row` writable slots and `x0_row`/`x1_row`/`g` cover `n_blocks_per_row * 32` floats.
    unsafe {
    let d_f32 = (n_blocks_per_row * 32) as f32;
    let sum_sq0 = sum_sq_avx512_fma(x0_row);
    let sum_sq1 = sum_sq_avx512_fma(x1_row);
    let v_rms0 = _mm512_set1_ps(1.0 / ((sum_sq0 / d_f32) + eps).sqrt());
    let v_rms1 = _mm512_set1_ps(1.0 / ((sum_sq1 / d_f32) + eps).sqrt());

    let p0 = x0_row.as_ptr();
    let p1 = x1_row.as_ptr();
    let gp = g.as_ptr();
    let mut corr0 = 0.0f32;
    let mut corr1 = 0.0f32;

    for b in 0..n_blocks_per_row {
        let off = b * 32;
        let vg0 = _mm512_loadu_ps(gp.add(off));
        let vg1 = _mm512_loadu_ps(gp.add(off + 16));
        let vx0_0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(p0.add(off)), v_rms0), vg0);
        let vx0_1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(p0.add(off + 16)), v_rms0), vg1);
        let vx1_0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(p1.add(off)), v_rms1), vg0);
        let vx1_1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(p1.add(off + 16)), v_rms1), vg1);
        let (c0, c1) = quantize_pair_vecs_q8_1_avx512::<NEED_CORR>(
            vx0_0,
            vx0_1,
            vx1_0,
            vx1_1,
            &mut *out_row_pairs.add(b),
        );
        if NEED_CORR {
            corr0 += c0;
            corr1 += c1;
        }
    }
    (corr0, corr1)
}}

/// Computes RMSNorm and quantizes a token pair into `BlockQ8_1Pair` slots (AVX-512).
///
/// # Safety
///
/// Caller guarantees AVX-512F, AVX-512VL, AVX-512BW, and FMA target features are enabled,
/// `x0_row`, `x1_row`, and `g` each have at least `n_blocks_per_row * 32` elements, and
/// `out_row_pairs` points to at least `n_blocks_per_row` writable `BlockQ8_1Pair` slots.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,fma")]
pub unsafe fn rmsnorm_and_quantize_pair_row_avx512(
    x0_row: &[f32],
    x1_row: &[f32],
    g: &[f32],
    eps: f32,
    out_row_pairs: *mut BlockQ8_1Pair,
    n_blocks_per_row: usize,
    has_corr: bool,
) -> (f32, f32) {
    // SAFETY: Caller guarantees `x0_row`, `x1_row`, `g` cover `n_blocks_per_row * 32` floats and `out_row_pairs` covers `n_blocks_per_row` slots.
    unsafe {
    if has_corr {
        rmsnorm_and_quantize_pair_row_avx512_inner::<true>(
            x0_row,
            x1_row,
            g,
            eps,
            out_row_pairs,
            n_blocks_per_row,
        )
    } else {
        rmsnorm_and_quantize_pair_row_avx512_inner::<false>(
            x0_row,
            x1_row,
            g,
            eps,
            out_row_pairs,
            n_blocks_per_row,
        )
    }
}}

/// Fuses residual add, RMSNorm, and `BlockQ8_1Pair` quantization (plus optional per-block correlation) for one row pair.
///
/// # Safety
///
/// Caller guarantees AVX-512F/VL/BW+FMA, input/gamma slices cover `n_blocks_per_row * 32` floats, and `out_row_pairs` (and `bcorr_pair_base` if `NEED_BCORR`) are valid writable targets.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn residual_add_rmsnorm_and_quantize_pair_row_avx512_inner<
    const NEED_CORR: bool,
    const NEED_BCORR: bool,
>(
    h0_row: &mut [f32],
    h1_row: &mut [f32],
    d0_row: &[f32],
    d1_row: &[f32],
    g: &[f32],
    eps: f32,
    out_row_pairs: *mut BlockQ8_1Pair,
    bcorr_pair_base: *mut f32,
    n_blocks_per_row: usize,
) -> (f32, f32) {
    // SAFETY: Upheld by caller (`h*`/`d*`/`g` span `n_blocks_per_row * 32` floats and output pointers cover `n_blocks_per_row` blocks).
    unsafe {
    let d_f32 = (n_blocks_per_row * 32) as f32;
    let sum_sq0 = residual_add_sum_sq_avx512(h0_row, d0_row);
    let sum_sq1 = residual_add_sum_sq_avx512(h1_row, d1_row);
    let v_rms0 = _mm512_set1_ps(1.0 / ((sum_sq0 / d_f32) + eps).sqrt());
    let v_rms1 = _mm512_set1_ps(1.0 / ((sum_sq1 / d_f32) + eps).sqrt());

    let p0 = h0_row.as_ptr();
    let p1 = h1_row.as_ptr();
    let gp = g.as_ptr();
    let mut corr0 = 0.0f32;
    let mut corr1 = 0.0f32;

    for b in 0..n_blocks_per_row {
        let off = b * 32;
        let vg0 = _mm512_loadu_ps(gp.add(off));
        let vg1 = _mm512_loadu_ps(gp.add(off + 16));
        let vx0_0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(p0.add(off)), v_rms0), vg0);
        let vx0_1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(p0.add(off + 16)), v_rms0), vg1);
        let vx1_0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(p1.add(off)), v_rms1), vg0);
        let vx1_1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(p1.add(off + 16)), v_rms1), vg1);
        if NEED_BCORR {
            let (c0, c1) = quantize_pair_vecs_q8_1_avx512::<true>(
                vx0_0,
                vx0_1,
                vx1_0,
                vx1_1,
                &mut *out_row_pairs.add(b),
            );
            let bc_dst = bcorr_pair_base.add(b * 8);
            *bc_dst = c0;
            *bc_dst.add(1) = c1;
            if NEED_CORR {
                corr0 += c0;
                corr1 += c1;
            }
        } else {
            let (c0, c1) = quantize_pair_vecs_q8_1_avx512::<NEED_CORR>(
                vx0_0,
                vx0_1,
                vx1_0,
                vx1_1,
                &mut *out_row_pairs.add(b),
            );
            if NEED_CORR {
                corr0 += c0;
                corr1 += c1;
            }
        }
    }
    (corr0, corr1)
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,fma")]
/// # Safety
///
/// Caller guarantees `h0_row`, `h1_row`, `d0_row`, `d1_row`, `g` have at least
/// `n_blocks_per_row * 32` elements and `out_row_pairs` points to `n_blocks_per_row` writable slots.
pub unsafe fn residual_add_rmsnorm_and_quantize_pair_row_avx512(
    h0_row: &mut [f32],
    h1_row: &mut [f32],
    d0_row: &[f32],
    d1_row: &[f32],
    g: &[f32],
    eps: f32,
    out_row_pairs: *mut BlockQ8_1Pair,
    n_blocks_per_row: usize,
    has_corr: bool,
) -> (f32, f32) {
    // SAFETY: Caller upholds the slice and output pointer bounds; AVX-512 features enabled via `#[target_feature]`.
    unsafe {
    if has_corr {
        residual_add_rmsnorm_and_quantize_pair_row_avx512_inner::<true, false>(
            h0_row,
            h1_row,
            d0_row,
            d1_row,
            g,
            eps,
            out_row_pairs,
            std::ptr::null_mut(),
            n_blocks_per_row,
        )
    } else {
        residual_add_rmsnorm_and_quantize_pair_row_avx512_inner::<false, false>(
            h0_row,
            h1_row,
            d0_row,
            d1_row,
            g,
            eps,
            out_row_pairs,
            std::ptr::null_mut(),
            n_blocks_per_row,
        )
    }
}}

/// Fused residual add, RMSNorm, and `BlockQ8_1Pair` quantization with block-wise correction (AVX-512).
///
/// # Safety
///
/// Caller guarantees AVX-512F, AVX-512VL, AVX-512BW, and FMA target features are enabled,
/// `h0_row`, `h1_row`, `d0_row`, `d1_row`, and `g` each have at least `n_blocks_per_row * 32`
/// elements, `out_row_pairs` points to at least `n_blocks_per_row` writable `BlockQ8_1Pair`
/// slots, and `bcorr_pair_base` points to `b * 8 + 2` writable floats for `b in 0..n_blocks_per_row`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,fma")]
pub unsafe fn residual_add_rmsnorm_and_quantize_pair_row_bcorr_avx512(
    h0_row: &mut [f32],
    h1_row: &mut [f32],
    d0_row: &[f32],
    d1_row: &[f32],
    g: &[f32],
    eps: f32,
    out_row_pairs: *mut BlockQ8_1Pair,
    bcorr_pair_base: *mut f32,
    n_blocks_per_row: usize,
    has_corr: bool,
) -> (f32, f32) {
    // SAFETY: Caller guarantees `h0_row`/`h1_row`/`d0_row`/`d1_row`/`g`, `out_row_pairs`, and `bcorr_pair_base` bounds.
    unsafe {
    if has_corr {
        residual_add_rmsnorm_and_quantize_pair_row_avx512_inner::<true, true>(
            h0_row,
            h1_row,
            d0_row,
            d1_row,
            g,
            eps,
            out_row_pairs,
            bcorr_pair_base,
            n_blocks_per_row,
        )
    } else {
        residual_add_rmsnorm_and_quantize_pair_row_avx512_inner::<false, true>(
            h0_row,
            h1_row,
            d0_row,
            d1_row,
            g,
            eps,
            out_row_pairs,
            bcorr_pair_base,
            n_blocks_per_row,
        )
    }
}}

#[cfg(target_arch = "x86_64")]
const PAIR_QUANT_ISA_AVX512: u8 = 0;

#[cfg(target_arch = "x86_64")]
const PAIR_QUANT_ISA_AVX2: u8 = 1;

const PAIR_QUANT_ISA_SCALAR: u8 = 2;

#[allow(clippy::too_many_arguments)]
// SAFETY: caller guarantees pointer validity, non-overlapping thread partitions, and full pairs (`2*p + 1 < rows`) for `p_start..full_p_end`.
unsafe fn process_rmsnorm_full_pairs_impl<const HAS_NORMED: bool, const HAS_CORR: bool, const QUANT_ISA: u8>(
    p_start: usize,
    full_p_end: usize,
    d_model: usize,
    n_blocks_per_row: usize,
    x_base: *const f32,
    g: &[f32],
    eps: f32,
    o_base: *mut f32,
    out_base: *mut BlockQ8_1Pair,
    c_base: *mut f32,
    buf0: &mut [f32],
    buf1: &mut [f32],
    rmsnorm_isa: RmsnormIsa,
) {
    // SAFETY: Caller guarantees pointer validity, disjoint pair partitions, and full pairs (`2 * p + 1 < rows`).
    unsafe {
    for p in p_start..full_p_end {
        let r0 = 2 * p;
        let r1 = r0 + 1;
        let x0_row = std::slice::from_raw_parts(x_base.add(r0 * d_model), d_model);
        let x1_row = std::slice::from_raw_parts(x_base.add(r1 * d_model), d_model);

        let (norm0_slice, norm1_slice): (&[f32], &[f32]) = if HAS_NORMED {
            let o0_row = std::slice::from_raw_parts_mut(o_base.add(r0 * d_model), d_model);
            let o1_row = std::slice::from_raw_parts_mut(o_base.add(r1 * d_model), d_model);
            fused_rmsnorm_with_isa(x0_row, g, eps, o0_row, rmsnorm_isa);
            fused_rmsnorm_with_isa(x1_row, g, eps, o1_row, rmsnorm_isa);
            (o0_row, o1_row)
        } else {
            fused_rmsnorm_with_isa(x0_row, g, eps, buf0, rmsnorm_isa);
            fused_rmsnorm_with_isa(x1_row, g, eps, buf1, rmsnorm_isa);
            (&*buf0, &*buf1)
        };

        let pair_out = out_base.add(p * n_blocks_per_row);
        let (mut corr0, mut corr1) = (0.0f32, 0.0f32);
        #[cfg(target_arch = "x86_64")]
        if QUANT_ISA == PAIR_QUANT_ISA_AVX512 {
            if HAS_CORR {
                (corr0, corr1) = quantize_pair_row_blocks_avx512::<true, true, false>(
                    norm0_slice.as_ptr(), norm1_slice.as_ptr(), pair_out, std::ptr::null_mut(), n_blocks_per_row,
                );
            } else {
                let _ = quantize_pair_row_blocks_avx512::<false, false, false>(
                    norm0_slice.as_ptr(), norm1_slice.as_ptr(), pair_out, std::ptr::null_mut(), n_blocks_per_row,
                );
            }
        } else if QUANT_ISA == PAIR_QUANT_ISA_AVX2 {
            if HAS_CORR {
                (corr0, corr1) = quantize_pair_row_blocks_avx2::<true, true, false>(
                    norm0_slice.as_ptr(), norm1_slice.as_ptr(), pair_out, std::ptr::null_mut(), n_blocks_per_row,
                );
            } else {
                let _ = quantize_pair_row_blocks_avx2::<false, false, false>(
                    norm0_slice.as_ptr(), norm1_slice.as_ptr(), pair_out, std::ptr::null_mut(), n_blocks_per_row,
                );
            }
        } else if HAS_CORR {
            for b in 0..n_blocks_per_row {
                let b_out = &mut *pair_out.add(b);
                let (c0, c1) = quantize_pair_block_q8_1_scalar(
                    &norm0_slice[b * 32..(b + 1) * 32],
                    &norm1_slice[b * 32..(b + 1) * 32],
                    b_out,
                );
                corr0 += c0;
                corr1 += c1;
            }
        } else {
            for b in 0..n_blocks_per_row {
                let b_out = &mut *pair_out.add(b);
                let _ = quantize_pair_block_q8_1_scalar(
                    &norm0_slice[b * 32..(b + 1) * 32],
                    &norm1_slice[b * 32..(b + 1) * 32],
                    b_out,
                );
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = QUANT_ISA;
            if HAS_CORR {
                for b in 0..n_blocks_per_row {
                    let b_out = &mut *pair_out.add(b);
                    let (c0, c1) = quantize_pair_block_q8_1_scalar(
                        &norm0_slice[b * 32..(b + 1) * 32],
                        &norm1_slice[b * 32..(b + 1) * 32],
                        b_out,
                    );
                    corr0 += c0;
                    corr1 += c1;
                }
            } else {
                for b in 0..n_blocks_per_row {
                    let b_out = &mut *pair_out.add(b);
                    let _ = quantize_pair_block_q8_1_scalar(
                        &norm0_slice[b * 32..(b + 1) * 32],
                        &norm1_slice[b * 32..(b + 1) * 32],
                        b_out,
                    );
                }
            }
        }

        if HAS_CORR {
            *c_base.add(r0) = corr0;
            *c_base.add(r1) = corr1;
        }
    }
}}

#[inline(always)]
// SAFETY: caller guarantees pointer validity, non-overlapping thread partitions, and proper element bounds.
unsafe fn process_rmsnorm_pair_chunk(
    p_start: usize,
    p_end: usize,
    rows: usize,
    d_model: usize,
    n_blocks_per_row: usize,
    x_base: *const f32,
    g: &[f32],
    eps: f32,
    o_base: *mut f32,
    out_base: *mut BlockQ8_1Pair,
    c_base: *mut f32,
    has_normed: bool,
    has_corr: bool,
    can_fuse_avx512: bool,
    rmsnorm_isa: RmsnormIsa,
    quant_isa: u8,
    buf0: &mut [f32],
    buf1: &mut [f32],
) {
    // SAFETY: Caller guarantees valid pointer bounds and disjoint pair range `[p_start..p_end)` for `rows`.
    unsafe {
    #[cfg(not(target_arch = "x86_64"))]
    let _ = quant_isa;

    let full_p_end = if p_start < p_end && rows % 2 == 1 && p_end * 2 > rows {
        p_end - 1
    } else {
        p_end
    };

    #[cfg(target_arch = "x86_64")]
    if can_fuse_avx512 {
        if has_corr {
            for p in p_start..full_p_end {
                let r0 = 2 * p;
                let r1 = r0 + 1;
                let x0_row = std::slice::from_raw_parts(x_base.add(r0 * d_model), d_model);
                let x1_row = std::slice::from_raw_parts(x_base.add(r1 * d_model), d_model);
                let (c0, c1) = rmsnorm_and_quantize_pair_row_avx512(
                    x0_row,
                    x1_row,
                    g,
                    eps,
                    out_base.add(p * n_blocks_per_row),
                    n_blocks_per_row,
                    true,
                );
                *c_base.add(r0) = c0;
                *c_base.add(r1) = c1;
            }
        } else {
            for p in p_start..full_p_end {
                let r0 = 2 * p;
                let r1 = r0 + 1;
                let x0_row = std::slice::from_raw_parts(x_base.add(r0 * d_model), d_model);
                let x1_row = std::slice::from_raw_parts(x_base.add(r1 * d_model), d_model);
                let _ = rmsnorm_and_quantize_pair_row_avx512(
                    x0_row,
                    x1_row,
                    g,
                    eps,
                    out_base.add(p * n_blocks_per_row),
                    n_blocks_per_row,
                    false,
                );
            }
        }
    } else {
        macro_rules! dispatch_rmsnorm_full_pairs {
            ($hn:expr, $hc:expr, $qi:expr) => {
                process_rmsnorm_full_pairs_impl::<$hn, $hc, $qi>(
                    p_start, full_p_end, d_model, n_blocks_per_row, x_base, g, eps,
                    o_base, out_base, c_base, buf0, buf1, rmsnorm_isa,
                )
            };
        }
        match (has_normed, has_corr, quant_isa) {
            (true, true, PAIR_QUANT_ISA_AVX512) => dispatch_rmsnorm_full_pairs!(true, true, PAIR_QUANT_ISA_AVX512),
            (true, false, PAIR_QUANT_ISA_AVX512) => dispatch_rmsnorm_full_pairs!(true, false, PAIR_QUANT_ISA_AVX512),
            (false, true, PAIR_QUANT_ISA_AVX512) => dispatch_rmsnorm_full_pairs!(false, true, PAIR_QUANT_ISA_AVX512),
            (false, false, PAIR_QUANT_ISA_AVX512) => dispatch_rmsnorm_full_pairs!(false, false, PAIR_QUANT_ISA_AVX512),
            (true, true, PAIR_QUANT_ISA_AVX2) => dispatch_rmsnorm_full_pairs!(true, true, PAIR_QUANT_ISA_AVX2),
            (true, false, PAIR_QUANT_ISA_AVX2) => dispatch_rmsnorm_full_pairs!(true, false, PAIR_QUANT_ISA_AVX2),
            (false, true, PAIR_QUANT_ISA_AVX2) => dispatch_rmsnorm_full_pairs!(false, true, PAIR_QUANT_ISA_AVX2),
            (false, false, PAIR_QUANT_ISA_AVX2) => dispatch_rmsnorm_full_pairs!(false, false, PAIR_QUANT_ISA_AVX2),
            (true, true, _) => dispatch_rmsnorm_full_pairs!(true, true, PAIR_QUANT_ISA_SCALAR),
            (true, false, _) => dispatch_rmsnorm_full_pairs!(true, false, PAIR_QUANT_ISA_SCALAR),
            (false, true, _) => dispatch_rmsnorm_full_pairs!(false, true, PAIR_QUANT_ISA_SCALAR),
            (false, false, _) => dispatch_rmsnorm_full_pairs!(false, false, PAIR_QUANT_ISA_SCALAR),
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = can_fuse_avx512;
        match (has_normed, has_corr) {
            (true, true) => process_rmsnorm_full_pairs_impl::<true, true, PAIR_QUANT_ISA_SCALAR>(
                p_start, full_p_end, d_model, n_blocks_per_row, x_base, g, eps,
                o_base, out_base, c_base, buf0, buf1, rmsnorm_isa,
            ),
            (true, false) => process_rmsnorm_full_pairs_impl::<true, false, PAIR_QUANT_ISA_SCALAR>(
                p_start, full_p_end, d_model, n_blocks_per_row, x_base, g, eps,
                o_base, out_base, c_base, buf0, buf1, rmsnorm_isa,
            ),
            (false, true) => process_rmsnorm_full_pairs_impl::<false, true, PAIR_QUANT_ISA_SCALAR>(
                p_start, full_p_end, d_model, n_blocks_per_row, x_base, g, eps,
                o_base, out_base, c_base, buf0, buf1, rmsnorm_isa,
            ),
            (false, false) => process_rmsnorm_full_pairs_impl::<false, false, PAIR_QUANT_ISA_SCALAR>(
                p_start, full_p_end, d_model, n_blocks_per_row, x_base, g, eps,
                o_base, out_base, c_base, buf0, buf1, rmsnorm_isa,
            ),
        }
    }

    if full_p_end < p_end {
        let p = full_p_end;
        let r0 = 2 * p;
        let r1 = r0 + 1;
        let mut corr0 = 0.0f32;
        let mut corr1 = 0.0f32;
        let x0_row = std::slice::from_raw_parts(x_base.add(r0 * d_model), d_model);
        let norm0_slice: &[f32] = if has_normed {
            let o0_row = std::slice::from_raw_parts_mut(o_base.add(r0 * d_model), d_model);
            fused_rmsnorm_with_isa(x0_row, g, eps, o0_row, rmsnorm_isa);
            o0_row
        } else {
            fused_rmsnorm_with_isa(x0_row, g, eps, buf0, rmsnorm_isa);
            &*buf0
        };
        buf1.fill(0.0);

        let pair_out = out_base.add(p * n_blocks_per_row);
        #[cfg(target_arch = "x86_64")]
        if quant_isa == PAIR_QUANT_ISA_AVX512 {
            if has_corr {
                (corr0, corr1) = quantize_pair_row_blocks_avx512::<true, true, false>(
                    norm0_slice.as_ptr(), buf1.as_ptr(), pair_out, std::ptr::null_mut(), n_blocks_per_row,
                );
            } else {
                let _ = quantize_pair_row_blocks_avx512::<false, false, false>(
                    norm0_slice.as_ptr(), buf1.as_ptr(), pair_out, std::ptr::null_mut(), n_blocks_per_row,
                );
            }
        } else if quant_isa == PAIR_QUANT_ISA_AVX2 {
            if has_corr {
                (corr0, corr1) = quantize_pair_row_blocks_avx2::<true, true, false>(
                    norm0_slice.as_ptr(), buf1.as_ptr(), pair_out, std::ptr::null_mut(), n_blocks_per_row,
                );
            } else {
                let _ = quantize_pair_row_blocks_avx2::<false, false, false>(
                    norm0_slice.as_ptr(), buf1.as_ptr(), pair_out, std::ptr::null_mut(), n_blocks_per_row,
                );
            }
        } else if has_corr {
            for b in 0..n_blocks_per_row {
                let b_out = &mut *pair_out.add(b);
                let (c0, c1) = quantize_pair_block_q8_1_scalar(
                    &norm0_slice[b * 32..(b + 1) * 32],
                    &buf1[b * 32..(b + 1) * 32],
                    b_out,
                );
                corr0 += c0;
                corr1 += c1;
            }
        } else {
            for b in 0..n_blocks_per_row {
                let b_out = &mut *pair_out.add(b);
                let _ = quantize_pair_block_q8_1_scalar(
                    &norm0_slice[b * 32..(b + 1) * 32],
                    &buf1[b * 32..(b + 1) * 32],
                    b_out,
                );
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        if has_corr {
            for b in 0..n_blocks_per_row {
                let b_out = &mut *pair_out.add(b);
                let (c0, c1) = quantize_pair_block_q8_1_scalar(
                    &norm0_slice[b * 32..(b + 1) * 32],
                    &buf1[b * 32..(b + 1) * 32],
                    b_out,
                );
                corr0 += c0;
                corr1 += c1;
            }
        } else {
            for b in 0..n_blocks_per_row {
                let b_out = &mut *pair_out.add(b);
                let _ = quantize_pair_block_q8_1_scalar(
                    &norm0_slice[b * 32..(b + 1) * 32],
                    &buf1[b * 32..(b + 1) * 32],
                    b_out,
                );
            }
        }

        if has_corr {
            *c_base.add(r0) = corr0;
            *c_base.add(r1) = corr1;
        }
    }
}}

/// Barrier Fusion 1 & 2: Batch RMSNorm + immediate pair-quantization.
///
/// Computes RMSNorm for token rows in chunks of 4 rows (2 token pairs: rows 2p, 2p+1),
/// immediately quantizes each 32-element block with `quantize_pair_block_q8_1` into `out_pairs`,
/// and accumulates zero-point correction directly into `corr_scratch[2p]` and `corr_scratch[2p+1]`.
/// If `normed` is `Some`, writes the normalized floats to `normed`.
/// Zero-fills any padding pairs up to `padded_rows = rows.div_ceil(8) * 8`.
pub fn fused_rmsnorm_and_quantize_pairs_batch(
    hidden: &[f32],
    gamma: &[f32],
    eps: f32,
    normed: Option<&mut [f32]>,
    out_pairs: &mut [BlockQ8_1Pair],
    mut corr_scratch: Option<&mut [f32]>,
    d_model: usize,
    num_threads: usize,
) -> Result<usize, GeruError> {
    if d_model == 0 {
        return Ok(0);
    }
    let rows = hidden.len() / d_model;
    if rows == 0 {
        return Ok(0);
    }
    if d_model % 32 != 0 {
        return Err(GeruError::Custom(format!(
            "fused_rmsnorm_and_quantize_pairs_batch requires d_model % 32 == 0 (got d_model={d_model})"
        )));
    }
    if gamma.len() < d_model {
        return Err(GeruError::DimensionMismatch {
            expected: vec![d_model as u64],
            actual: vec![gamma.len() as u64],
            context: "fused_rmsnorm_and_quantize_pairs_batch gamma too small".to_string(),
        });
    }
    let padded_rows = rows
        .div_ceil(8)
        .checked_mul(8)
        .ok_or_else(|| GeruError::Custom("fused_rmsnorm_and_quantize_pairs_batch padded_rows overflow".into()))?;
    let n_blocks_per_row = d_model / 32;
    let padded_pairs = padded_rows / 2;
    let needed_pairs = padded_pairs
        .checked_mul(n_blocks_per_row)
        .ok_or_else(|| GeruError::Custom("fused_rmsnorm_and_quantize_pairs_batch needed_pairs overflow".into()))?;
    if out_pairs.len() < needed_pairs {
        return Err(GeruError::Custom(format!(
            "fused_rmsnorm_and_quantize_pairs_batch: out_pairs buffer too small (have {}, need {needed_pairs})",
            out_pairs.len()
        )));
    }
    if let Some(ref n) = normed {
        let n_needed = rows
            .checked_mul(d_model)
            .ok_or_else(|| GeruError::Custom("fused_rmsnorm_and_quantize_pairs_batch normed overflow".into()))?;
        if n.len() < n_needed {
            return Err(GeruError::Custom(format!(
                "fused_rmsnorm_and_quantize_pairs_batch: normed buffer too small (have {}, need {})",
                n.len(),
                n_needed
            )));
        }
    }
    if let Some(ref c) = corr_scratch {
        if c.len() < padded_rows {
            return Err(GeruError::Custom(format!(
                "fused_rmsnorm_and_quantize_pairs_batch: corr_scratch buffer too small (have {}, need {padded_rows})",
                c.len()
            )));
        }
    }

    let real_pairs = (rows + 1) / 2;
    let x_ptr = hidden.as_ptr() as usize;
    let g_ptr = gamma.as_ptr() as usize;
    let g_len = gamma.len();
    let has_normed = normed.is_some();
    let has_corr = corr_scratch.is_some();
    let o_ptr = normed.map_or(0, |n| n.as_mut_ptr() as usize);
    let out_ptr = out_pairs.as_mut_ptr() as usize;
    let corr_ptr = corr_scratch.as_deref_mut().map_or(0, |c| c.as_mut_ptr() as usize);
    let can_fuse_avx512 = {
        #[cfg(target_arch = "x86_64")]
        {
            !has_normed
                && g_len >= d_model
                && has_avx512f()
                && has_avx512vl()
                && has_avx512bw()
                && has_fma()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };
    let rmsnorm_isa = RmsnormIsa::detect();
    let quant_isa = {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx512f() && has_avx512vl() && has_avx512bw() {
                PAIR_QUANT_ISA_AVX512
            } else if has_avx2() && has_fma() {
                PAIR_QUANT_ISA_AVX2
            } else {
                PAIR_QUANT_ISA_SCALAR
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            PAIR_QUANT_ISA_SCALAR
        }
    };
    let need_buf0 = !has_normed && (!can_fuse_avx512 || rows % 2 == 1);
    let need_buf1 = (!has_normed && !can_fuse_avx512) || rows % 2 == 1;

    const PAIRS_CHUNK: usize = 2; // 2 pairs = 4 rows
    if num_threads <= 1 || rows < TOKEN_PARALLEL_MIN_ROWS {
        let mut buf0 = if need_buf0 { vec![0.0f32; d_model] } else { Vec::new() };
        let mut buf1 = if need_buf1 { vec![0.0f32; d_model] } else { Vec::new() };
        // SAFETY: `g_ptr` originates from live `gamma: &[f32]` slice of length `g_len`.
        let g = unsafe { std::slice::from_raw_parts(g_ptr as *const f32, g_len) };
        // SAFETY: Single-threaded execution over valid input/output/gamma buffers of length `rows`.
        unsafe {
            process_rmsnorm_pair_chunk(
                0,
                real_pairs,
                rows,
                d_model,
                n_blocks_per_row,
                x_ptr as *const f32,
                g,
                eps,
                o_ptr as *mut f32,
                out_ptr as *mut BlockQ8_1Pair,
                corr_ptr as *mut f32,
                has_normed,
                has_corr,
                can_fuse_avx512,
                rmsnorm_isa,
                quant_isa,
                &mut buf0,
                &mut buf1,
            );
        }
    } else {
        let workers = global_thread_pool()
            .effective_worker_count(num_threads)
            .min(MAX_STACK_TASKS);
        if workers <= 1 {
            let mut buf0 = if need_buf0 { vec![0.0f32; d_model] } else { Vec::new() };
            let mut buf1 = if need_buf1 { vec![0.0f32; d_model] } else { Vec::new() };
            // SAFETY: `g_ptr` originates from live `gamma: &[f32]` slice of length `g_len`.
            let g = unsafe { std::slice::from_raw_parts(g_ptr as *const f32, g_len) };
            // SAFETY: Single-worker fallback over valid input/output/gamma buffers of length `rows`.
            unsafe {
                process_rmsnorm_pair_chunk(
                    0,
                    real_pairs,
                    rows,
                    d_model,
                    n_blocks_per_row,
                    x_ptr as *const f32,
                    g,
                    eps,
                    o_ptr as *mut f32,
                    out_ptr as *mut BlockQ8_1Pair,
                    corr_ptr as *mut f32,
                    has_normed,
                    has_corr,
                    can_fuse_avx512,
                    rmsnorm_isa,
                    quant_isa,
                    &mut buf0,
                    &mut buf1,
                );
            }
        } else {
            let next_pair = AtomicUsize::new(0);
            let mut tasks: [Option<_>; MAX_STACK_TASKS] = std::array::from_fn(|_| None);
            for slot in tasks.iter_mut().take(workers) {
                let next_pair = &next_pair;
                *slot = Some(move || {
                    let mut buf0 = if need_buf0 { vec![0.0f32; d_model] } else { Vec::new() };
                    let mut buf1 = if need_buf1 { vec![0.0f32; d_model] } else { Vec::new() };
                    // SAFETY: `g_ptr` originates from live read-only `gamma: &[f32]` slice of length `g_len`.
                    let g = unsafe { std::slice::from_raw_parts(g_ptr as *const f32, g_len) };
                    loop {
                        let p_start = next_pair.fetch_add(PAIRS_CHUNK, Ordering::Relaxed);
                        if p_start >= real_pairs {
                            break;
                        }
                        let p_end = (p_start + PAIRS_CHUNK).min(real_pairs);
                        // SAFETY: Atomic work-stealing assigns disjoint `[p_start..p_end)` pair ranges across worker threads.
                        unsafe {
                            process_rmsnorm_pair_chunk(
                                p_start,
                                p_end,
                                rows,
                                d_model,
                                n_blocks_per_row,
                                x_ptr as *const f32,
                                g,
                                eps,
                                o_ptr as *mut f32,
                                out_ptr as *mut BlockQ8_1Pair,
                                corr_ptr as *mut f32,
                                has_normed,
                                has_corr,
                                can_fuse_avx512,
                                rmsnorm_isa,
                                quant_isa,
                                &mut buf0,
                                &mut buf1,
                            );
                        }
                    }
                });
            }
            global_thread_pool().execute_batch_scoped_slice(&mut tasks[..workers])?;
        }
    }

    // Zero-fill padding pairs (real_pairs .. padded_pairs)
    let real_pair_blocks = real_pairs * n_blocks_per_row;
    for blk in &mut out_pairs[real_pair_blocks..needed_pairs] {
        *blk = BlockQ8_1Pair::default();
    }
    if let Some(ref mut corr) = corr_scratch {
        for tok in rows..padded_rows {
            corr[tok] = 0.0;
        }
    }

    Ok(padded_rows)
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
// SAFETY: caller guarantees pointer validity, non-overlapping thread partitions, AVX-512F+VL+BW+FMA, and full pairs (`2*p + 1 < rows`).
unsafe fn process_res_rmsnorm_fused_avx512_pairs<const HAS_CORR: bool, const HAS_BCORR: bool>(
    p_start: usize,
    full_p_end: usize,
    d_model: usize,
    n_blocks_per_row: usize,
    h_base: *mut f32,
    d_base: *const f32,
    d_len: usize,
    g: &[f32],
    eps: f32,
    out_base: *mut BlockQ8_1Pair,
    c_base: *mut f32,
    bc_base: *mut f32,
) {
    // SAFETY: Caller guarantees valid pointer bounds, disjoint `[p_start..full_p_end)` partitions, and AVX-512F/VL/BW+FMA.
    unsafe {
    for p in p_start..full_p_end {
        let r0 = 2 * p;
        let r1 = r0 + 1;
        let h0_row = std::slice::from_raw_parts_mut(h_base.add(r0 * d_model), d_model);
        let h1_row = std::slice::from_raw_parts_mut(h_base.add(r1 * d_model), d_model);
        let d0_row = std::slice::from_raw_parts(d_base.add(r0 * d_model), d_model.min(d_len.saturating_sub(r0 * d_model)));
        let d1_row = std::slice::from_raw_parts(d_base.add(r1 * d_model), d_model.min(d_len.saturating_sub(r1 * d_model)));
        let (c0, c1) = if HAS_BCORR {
            let bc_pair_ptr = bc_base.add((p / 4) * n_blocks_per_row * 8 + (p % 4) * 2);
            residual_add_rmsnorm_and_quantize_pair_row_bcorr_avx512(
                h0_row, h1_row, d0_row, d1_row, g, eps,
                out_base.add(p * n_blocks_per_row), bc_pair_ptr, n_blocks_per_row, HAS_CORR,
            )
        } else {
            residual_add_rmsnorm_and_quantize_pair_row_avx512(
                h0_row, h1_row, d0_row, d1_row, g, eps,
                out_base.add(p * n_blocks_per_row), n_blocks_per_row, HAS_CORR,
            )
        };
        if HAS_CORR {
            *c_base.add(r0) = c0;
            *c_base.add(r1) = c1;
        }
    }
}}

#[allow(clippy::too_many_arguments)]
// SAFETY: caller guarantees pointer validity, non-overlapping thread partitions, and full pairs (`2*p + 1 < rows`) for `p_start..full_p_end`.
unsafe fn process_res_rmsnorm_full_pairs_impl<const HAS_NORMED: bool, const HAS_CORR: bool, const HAS_BCORR: bool, const QUANT_ISA: u8>(
    p_start: usize,
    full_p_end: usize,
    d_model: usize,
    n_blocks_per_row: usize,
    h_base: *mut f32,
    d_base: *const f32,
    d_len: usize,
    g: &[f32],
    eps: f32,
    o_base: *mut f32,
    out_base: *mut BlockQ8_1Pair,
    c_base: *mut f32,
    bc_base: *mut f32,
    buf0: &mut [f32],
    buf1: &mut [f32],
    res_isa: ResidualRmsnormIsa,
) {
    // SAFETY: Caller guarantees pointer validity, non-overlapping thread partitions, and full pairs (`2 * p + 1 < rows`).
    unsafe {
    for p in p_start..full_p_end {
        let r0 = 2 * p;
        let r1 = r0 + 1;
        let bc_pair_ptr = if HAS_BCORR {
            bc_base.add((p / 4) * n_blocks_per_row * 8 + (p % 4) * 2)
        } else {
            std::ptr::null_mut()
        };

        let h0_row = std::slice::from_raw_parts_mut(h_base.add(r0 * d_model), d_model);
        let h1_row = std::slice::from_raw_parts_mut(h_base.add(r1 * d_model), d_model);
        let d0_row = std::slice::from_raw_parts(d_base.add(r0 * d_model), d_model.min(d_len.saturating_sub(r0 * d_model)));
        let d1_row = std::slice::from_raw_parts(d_base.add(r1 * d_model), d_model.min(d_len.saturating_sub(r1 * d_model)));

        let (norm0_slice, norm1_slice): (&[f32], &[f32]) = if HAS_NORMED {
            let o0_row = std::slice::from_raw_parts_mut(o_base.add(r0 * d_model), d_model);
            let o1_row = std::slice::from_raw_parts_mut(o_base.add(r1 * d_model), d_model);
            fused_residual_add_rmsnorm_with_isa(h0_row, d0_row, g, eps, o0_row, res_isa);
            fused_residual_add_rmsnorm_with_isa(h1_row, d1_row, g, eps, o1_row, res_isa);
            (o0_row, o1_row)
        } else {
            fused_residual_add_rmsnorm_with_isa(h0_row, d0_row, g, eps, buf0, res_isa);
            fused_residual_add_rmsnorm_with_isa(h1_row, d1_row, g, eps, buf1, res_isa);
            (&*buf0, &*buf1)
        };

        let pair_out = out_base.add(p * n_blocks_per_row);
        let (mut corr0, mut corr1) = (0.0f32, 0.0f32);
        #[cfg(target_arch = "x86_64")]
        if QUANT_ISA == PAIR_QUANT_ISA_AVX512 {
            match (HAS_CORR, HAS_BCORR) {
                (true, true)   => { (corr0, corr1) = quantize_pair_row_blocks_avx512::<true, true, true>(norm0_slice.as_ptr(), norm1_slice.as_ptr(), pair_out, bc_pair_ptr, n_blocks_per_row); }
                (true, false)  => { (corr0, corr1) = quantize_pair_row_blocks_avx512::<true, true, false>(norm0_slice.as_ptr(), norm1_slice.as_ptr(), pair_out, bc_pair_ptr, n_blocks_per_row); }
                (false, true)  => { let _ = quantize_pair_row_blocks_avx512::<true, false, true>(norm0_slice.as_ptr(), norm1_slice.as_ptr(), pair_out, bc_pair_ptr, n_blocks_per_row); }
                (false, false) => { let _ = quantize_pair_row_blocks_avx512::<false, false, false>(norm0_slice.as_ptr(), norm1_slice.as_ptr(), pair_out, bc_pair_ptr, n_blocks_per_row); }
            }
        } else if QUANT_ISA == PAIR_QUANT_ISA_AVX2 {
            match (HAS_CORR, HAS_BCORR) {
                (true, true)   => { (corr0, corr1) = quantize_pair_row_blocks_avx2::<true, true, true>(norm0_slice.as_ptr(), norm1_slice.as_ptr(), pair_out, bc_pair_ptr, n_blocks_per_row); }
                (true, false)  => { (corr0, corr1) = quantize_pair_row_blocks_avx2::<true, true, false>(norm0_slice.as_ptr(), norm1_slice.as_ptr(), pair_out, bc_pair_ptr, n_blocks_per_row); }
                (false, true)  => { let _ = quantize_pair_row_blocks_avx2::<true, false, true>(norm0_slice.as_ptr(), norm1_slice.as_ptr(), pair_out, bc_pair_ptr, n_blocks_per_row); }
                (false, false) => { let _ = quantize_pair_row_blocks_avx2::<false, false, false>(norm0_slice.as_ptr(), norm1_slice.as_ptr(), pair_out, bc_pair_ptr, n_blocks_per_row); }
            }
        } else if HAS_CORR || HAS_BCORR {
            for b in 0..n_blocks_per_row {
                let b_out = &mut *pair_out.add(b);
                let (c0, c1) = quantize_pair_block_q8_1_scalar(
                    &norm0_slice[b * 32..(b + 1) * 32],
                    &norm1_slice[b * 32..(b + 1) * 32],
                    b_out,
                );
                if HAS_BCORR {
                    let bc_dst = bc_pair_ptr.add(b * 8);
                    *bc_dst = c0;
                    *bc_dst.add(1) = c1;
                }
                if HAS_CORR {
                    corr0 += c0;
                    corr1 += c1;
                }
            }
        } else {
            for b in 0..n_blocks_per_row {
                let b_out = &mut *pair_out.add(b);
                let _ = quantize_pair_block_q8_1_scalar(
                    &norm0_slice[b * 32..(b + 1) * 32],
                    &norm1_slice[b * 32..(b + 1) * 32],
                    b_out,
                );
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = QUANT_ISA;
            if HAS_CORR || HAS_BCORR {
                for b in 0..n_blocks_per_row {
                    let b_out = &mut *pair_out.add(b);
                    let (c0, c1) = quantize_pair_block_q8_1_scalar(
                        &norm0_slice[b * 32..(b + 1) * 32],
                        &norm1_slice[b * 32..(b + 1) * 32],
                        b_out,
                    );
                    if HAS_BCORR {
                        let bc_dst = bc_pair_ptr.add(b * 8);
                        *bc_dst = c0;
                        *bc_dst.add(1) = c1;
                    }
                    if HAS_CORR {
                        corr0 += c0;
                        corr1 += c1;
                    }
                }
            } else {
                for b in 0..n_blocks_per_row {
                    let b_out = &mut *pair_out.add(b);
                    let _ = quantize_pair_block_q8_1_scalar(
                        &norm0_slice[b * 32..(b + 1) * 32],
                        &norm1_slice[b * 32..(b + 1) * 32],
                        b_out,
                    );
                }
            }
        }

        if HAS_CORR {
            *c_base.add(r0) = corr0;
            *c_base.add(r1) = corr1;
        }
    }
}}

#[inline(always)]
// SAFETY: caller guarantees pointer validity, non-overlapping thread partitions, and proper element bounds.
unsafe fn process_residual_add_rmsnorm_pair_chunk(
    p_start: usize,
    p_end: usize,
    rows: usize,
    d_model: usize,
    n_blocks_per_row: usize,
    h_base: *mut f32,
    d_base: *const f32,
    d_len: usize,
    g: &[f32],
    eps: f32,
    o_base: *mut f32,
    out_base: *mut BlockQ8_1Pair,
    c_base: *mut f32,
    bc_base: *mut f32,
    has_normed: bool,
    has_corr: bool,
    has_bcorr: bool,
    can_fuse_avx512: bool,
    res_isa: ResidualRmsnormIsa,
    quant_isa: u8,
    buf0: &mut [f32],
    buf1: &mut [f32],
) {
    // SAFETY: Caller guarantees valid pointer bounds and disjoint pair range `[p_start..p_end)` for `rows`.
    unsafe {
    #[cfg(not(target_arch = "x86_64"))]
    let _ = quant_isa;

    let full_p_end = if p_start < p_end && rows % 2 == 1 && p_end * 2 > rows {
        p_end - 1
    } else {
        p_end
    };

    #[cfg(target_arch = "x86_64")]
    if can_fuse_avx512 {
        match (has_corr, has_bcorr) {
            (true, true) => process_res_rmsnorm_fused_avx512_pairs::<true, true>(
                p_start, full_p_end, d_model, n_blocks_per_row, h_base, d_base, d_len, g, eps, out_base, c_base, bc_base,
            ),
            (true, false) => process_res_rmsnorm_fused_avx512_pairs::<true, false>(
                p_start, full_p_end, d_model, n_blocks_per_row, h_base, d_base, d_len, g, eps, out_base, c_base, bc_base,
            ),
            (false, true) => process_res_rmsnorm_fused_avx512_pairs::<false, true>(
                p_start, full_p_end, d_model, n_blocks_per_row, h_base, d_base, d_len, g, eps, out_base, c_base, bc_base,
            ),
            (false, false) => process_res_rmsnorm_fused_avx512_pairs::<false, false>(
                p_start, full_p_end, d_model, n_blocks_per_row, h_base, d_base, d_len, g, eps, out_base, c_base, bc_base,
            ),
        }
    } else {
        macro_rules! dispatch_res_full_pairs {
            ($hn:expr, $hc:expr, $hb:expr, $qi:expr) => {
                process_res_rmsnorm_full_pairs_impl::<$hn, $hc, $hb, $qi>(
                    p_start, full_p_end, d_model, n_blocks_per_row, h_base, d_base, d_len, g, eps,
                    o_base, out_base, c_base, bc_base, buf0, buf1, res_isa,
                )
            };
        }
        match (has_normed, has_corr, has_bcorr, quant_isa) {
            (true, true, true, PAIR_QUANT_ISA_AVX512) => dispatch_res_full_pairs!(true, true, true, PAIR_QUANT_ISA_AVX512),
            (true, true, false, PAIR_QUANT_ISA_AVX512) => dispatch_res_full_pairs!(true, true, false, PAIR_QUANT_ISA_AVX512),
            (true, false, true, PAIR_QUANT_ISA_AVX512) => dispatch_res_full_pairs!(true, false, true, PAIR_QUANT_ISA_AVX512),
            (true, false, false, PAIR_QUANT_ISA_AVX512) => dispatch_res_full_pairs!(true, false, false, PAIR_QUANT_ISA_AVX512),
            (false, true, true, PAIR_QUANT_ISA_AVX512) => dispatch_res_full_pairs!(false, true, true, PAIR_QUANT_ISA_AVX512),
            (false, true, false, PAIR_QUANT_ISA_AVX512) => dispatch_res_full_pairs!(false, true, false, PAIR_QUANT_ISA_AVX512),
            (false, false, true, PAIR_QUANT_ISA_AVX512) => dispatch_res_full_pairs!(false, false, true, PAIR_QUANT_ISA_AVX512),
            (false, false, false, PAIR_QUANT_ISA_AVX512) => dispatch_res_full_pairs!(false, false, false, PAIR_QUANT_ISA_AVX512),
            (true, true, true, PAIR_QUANT_ISA_AVX2) => dispatch_res_full_pairs!(true, true, true, PAIR_QUANT_ISA_AVX2),
            (true, true, false, PAIR_QUANT_ISA_AVX2) => dispatch_res_full_pairs!(true, true, false, PAIR_QUANT_ISA_AVX2),
            (true, false, true, PAIR_QUANT_ISA_AVX2) => dispatch_res_full_pairs!(true, false, true, PAIR_QUANT_ISA_AVX2),
            (true, false, false, PAIR_QUANT_ISA_AVX2) => dispatch_res_full_pairs!(true, false, false, PAIR_QUANT_ISA_AVX2),
            (false, true, true, PAIR_QUANT_ISA_AVX2) => dispatch_res_full_pairs!(false, true, true, PAIR_QUANT_ISA_AVX2),
            (false, true, false, PAIR_QUANT_ISA_AVX2) => dispatch_res_full_pairs!(false, true, false, PAIR_QUANT_ISA_AVX2),
            (false, false, true, PAIR_QUANT_ISA_AVX2) => dispatch_res_full_pairs!(false, false, true, PAIR_QUANT_ISA_AVX2),
            (false, false, false, PAIR_QUANT_ISA_AVX2) => dispatch_res_full_pairs!(false, false, false, PAIR_QUANT_ISA_AVX2),
            (true, true, true, _) => dispatch_res_full_pairs!(true, true, true, PAIR_QUANT_ISA_SCALAR),
            (true, true, false, _) => dispatch_res_full_pairs!(true, true, false, PAIR_QUANT_ISA_SCALAR),
            (true, false, true, _) => dispatch_res_full_pairs!(true, false, true, PAIR_QUANT_ISA_SCALAR),
            (true, false, false, _) => dispatch_res_full_pairs!(true, false, false, PAIR_QUANT_ISA_SCALAR),
            (false, true, true, _) => dispatch_res_full_pairs!(false, true, true, PAIR_QUANT_ISA_SCALAR),
            (false, true, false, _) => dispatch_res_full_pairs!(false, true, false, PAIR_QUANT_ISA_SCALAR),
            (false, false, true, _) => dispatch_res_full_pairs!(false, false, true, PAIR_QUANT_ISA_SCALAR),
            (false, false, false, _) => dispatch_res_full_pairs!(false, false, false, PAIR_QUANT_ISA_SCALAR),
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = can_fuse_avx512;
        macro_rules! dispatch_res_full_pairs_scalar {
            ($hn:expr, $hc:expr, $hb:expr) => {
                process_res_rmsnorm_full_pairs_impl::<$hn, $hc, $hb, PAIR_QUANT_ISA_SCALAR>(
                    p_start, full_p_end, d_model, n_blocks_per_row, h_base, d_base, d_len, g, eps,
                    o_base, out_base, c_base, bc_base, buf0, buf1, res_isa,
                )
            };
        }
        match (has_normed, has_corr, has_bcorr) {
            (true, true, true) => dispatch_res_full_pairs_scalar!(true, true, true),
            (true, true, false) => dispatch_res_full_pairs_scalar!(true, true, false),
            (true, false, true) => dispatch_res_full_pairs_scalar!(true, false, true),
            (true, false, false) => dispatch_res_full_pairs_scalar!(true, false, false),
            (false, true, true) => dispatch_res_full_pairs_scalar!(false, true, true),
            (false, true, false) => dispatch_res_full_pairs_scalar!(false, true, false),
            (false, false, true) => dispatch_res_full_pairs_scalar!(false, false, true),
            (false, false, false) => dispatch_res_full_pairs_scalar!(false, false, false),
        }
    }

    if full_p_end < p_end {
        let p = full_p_end;
        let r0 = 2 * p;
        let r1 = r0 + 1;
        let mut corr0 = 0.0f32;
        let mut corr1 = 0.0f32;
        let bc_pair_ptr = if has_bcorr {
            bc_base.add((p / 4) * n_blocks_per_row * 8 + (p % 4) * 2)
        } else {
            std::ptr::null_mut()
        };

        let h0_row = std::slice::from_raw_parts_mut(h_base.add(r0 * d_model), d_model);
        let d0_row = std::slice::from_raw_parts(d_base.add(r0 * d_model), d_model.min(d_len.saturating_sub(r0 * d_model)));
        let norm0_slice: &[f32] = if has_normed {
            let o0_row = std::slice::from_raw_parts_mut(o_base.add(r0 * d_model), d_model);
            fused_residual_add_rmsnorm_with_isa(h0_row, d0_row, g, eps, o0_row, res_isa);
            o0_row
        } else {
            fused_residual_add_rmsnorm_with_isa(h0_row, d0_row, g, eps, buf0, res_isa);
            &*buf0
        };
        buf1.fill(0.0);

        let pair_out = out_base.add(p * n_blocks_per_row);
        #[cfg(target_arch = "x86_64")]
        if quant_isa == PAIR_QUANT_ISA_AVX512 {
            match (has_corr, has_bcorr) {
                (true, true)   => { (corr0, corr1) = quantize_pair_row_blocks_avx512::<true, true, true>(norm0_slice.as_ptr(), buf1.as_ptr(), pair_out, bc_pair_ptr, n_blocks_per_row); }
                (true, false)  => { (corr0, corr1) = quantize_pair_row_blocks_avx512::<true, true, false>(norm0_slice.as_ptr(), buf1.as_ptr(), pair_out, bc_pair_ptr, n_blocks_per_row); }
                (false, true)  => { let _ = quantize_pair_row_blocks_avx512::<true, false, true>(norm0_slice.as_ptr(), buf1.as_ptr(), pair_out, bc_pair_ptr, n_blocks_per_row); }
                (false, false) => { let _ = quantize_pair_row_blocks_avx512::<false, false, false>(norm0_slice.as_ptr(), buf1.as_ptr(), pair_out, bc_pair_ptr, n_blocks_per_row); }
            }
        } else if quant_isa == PAIR_QUANT_ISA_AVX2 {
            match (has_corr, has_bcorr) {
                (true, true)   => { (corr0, corr1) = quantize_pair_row_blocks_avx2::<true, true, true>(norm0_slice.as_ptr(), buf1.as_ptr(), pair_out, bc_pair_ptr, n_blocks_per_row); }
                (true, false)  => { (corr0, corr1) = quantize_pair_row_blocks_avx2::<true, true, false>(norm0_slice.as_ptr(), buf1.as_ptr(), pair_out, bc_pair_ptr, n_blocks_per_row); }
                (false, true)  => { let _ = quantize_pair_row_blocks_avx2::<true, false, true>(norm0_slice.as_ptr(), buf1.as_ptr(), pair_out, bc_pair_ptr, n_blocks_per_row); }
                (false, false) => { let _ = quantize_pair_row_blocks_avx2::<false, false, false>(norm0_slice.as_ptr(), buf1.as_ptr(), pair_out, bc_pair_ptr, n_blocks_per_row); }
            }
        } else if has_corr || has_bcorr {
            for b in 0..n_blocks_per_row {
                let b_out = &mut *pair_out.add(b);
                let (c0, c1) = quantize_pair_block_q8_1_scalar(
                    &norm0_slice[b * 32..(b + 1) * 32],
                    &buf1[b * 32..(b + 1) * 32],
                    b_out,
                );
                if has_bcorr {
                    let bc_dst = bc_pair_ptr.add(b * 8);
                    *bc_dst = c0;
                    *bc_dst.add(1) = c1;
                }
                if has_corr {
                    corr0 += c0;
                    corr1 += c1;
                }
            }
        } else {
            for b in 0..n_blocks_per_row {
                let b_out = &mut *pair_out.add(b);
                let _ = quantize_pair_block_q8_1_scalar(
                    &norm0_slice[b * 32..(b + 1) * 32],
                    &buf1[b * 32..(b + 1) * 32],
                    b_out,
                );
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        if has_corr || has_bcorr {
            for b in 0..n_blocks_per_row {
                let b_out = &mut *pair_out.add(b);
                let (c0, c1) = quantize_pair_block_q8_1_scalar(
                    &norm0_slice[b * 32..(b + 1) * 32],
                    &buf1[b * 32..(b + 1) * 32],
                    b_out,
                );
                if has_bcorr {
                    let bc_dst = bc_pair_ptr.add(b * 8);
                    *bc_dst = c0;
                    *bc_dst.add(1) = c1;
                }
                if has_corr {
                    corr0 += c0;
                    corr1 += c1;
                }
            }
        } else {
            for b in 0..n_blocks_per_row {
                let b_out = &mut *pair_out.add(b);
                let _ = quantize_pair_block_q8_1_scalar(
                    &norm0_slice[b * 32..(b + 1) * 32],
                    &buf1[b * 32..(b + 1) * 32],
                    b_out,
                );
            }
        }

        if has_corr {
            *c_base.add(r0) = corr0;
            *c_base.add(r1) = corr1;
        }
    }
}}

/// Barrier Fusion 7, 8 & 9: Batch in-place residual addition + RMSNorm + immediate pair-quantization.
pub fn fused_residual_add_rmsnorm_and_quantize_pairs_batch(
    h: &mut [f32],
    delta: &[f32],
    gamma: &[f32],
    eps: f32,
    normed: Option<&mut [f32]>,
    out_pairs: &mut [BlockQ8_1Pair],
    corr_scratch: Option<&mut [f32]>,
    d_model: usize,
    num_threads: usize,
) -> Result<usize, GeruError> {
    fused_residual_add_rmsnorm_and_quantize_pairs_and_bcorr_batch(
        h,
        delta,
        gamma,
        eps,
        normed,
        out_pairs,
        corr_scratch,
        None,
        d_model,
        num_threads,
    )
}

/// Fused in-place residual addition + RMSNorm + pair-quantization + optional per-block
/// zero-point correction `block_corr_scratch` (`Blockq8` Gate/Up).
#[allow(clippy::too_many_arguments)]
pub fn fused_residual_add_rmsnorm_and_quantize_pairs_and_bcorr_batch(
    h: &mut [f32],
    delta: &[f32],
    gamma: &[f32],
    eps: f32,
    normed: Option<&mut [f32]>,
    out_pairs: &mut [BlockQ8_1Pair],
    mut corr_scratch: Option<&mut [f32]>,
    mut block_corr_scratch: Option<&mut [f32]>,
    d_model: usize,
    num_threads: usize,
) -> Result<usize, GeruError> {
    if d_model == 0 {
        return Ok(0);
    }
    let rows = h.len() / d_model;
    if rows == 0 {
        return Ok(0);
    }
    if d_model % 32 != 0 {
        return Err(GeruError::Custom(format!(
            "fused_residual_add_rmsnorm_and_quantize_pairs_batch requires d_model % 32 == 0 (got d_model={d_model})"
        )));
    }
    let row_elems = rows
        .checked_mul(d_model)
        .ok_or_else(|| GeruError::Custom("fused_residual_add_rmsnorm_and_quantize_pairs_batch size overflow".into()))?;
    if delta.len() < row_elems {
        return Err(GeruError::DimensionMismatch {
            expected: vec![row_elems as u64],
            actual: vec![delta.len() as u64],
            context: "fused_residual_add_rmsnorm_and_quantize_pairs_batch: delta buffer too small".to_string(),
        });
    }
    if gamma.len() < d_model {
        return Err(GeruError::DimensionMismatch {
            expected: vec![d_model as u64],
            actual: vec![gamma.len() as u64],
            context: "fused_residual_add_rmsnorm_and_quantize_pairs_batch: gamma buffer too small".to_string(),
        });
    }
    let padded_rows = rows
        .div_ceil(8)
        .checked_mul(8)
        .ok_or_else(|| GeruError::Custom("fused_residual_add_rmsnorm_and_quantize_pairs_batch padded_rows overflow".into()))?;
    let n_blocks_per_row = d_model / 32;
    let padded_pairs = padded_rows / 2;
    let needed_pairs = padded_pairs
        .checked_mul(n_blocks_per_row)
        .ok_or_else(|| GeruError::Custom("fused_residual_add_rmsnorm_and_quantize_pairs_batch needed_pairs overflow".into()))?;
    if out_pairs.len() < needed_pairs {
        return Err(GeruError::Custom(format!(
            "fused_residual_add_rmsnorm_and_quantize_pairs_batch: out_pairs buffer too small (have {}, need {needed_pairs})",
            out_pairs.len()
        )));
    }
    if let Some(ref n) = normed {
        if n.len() < row_elems {
            return Err(GeruError::Custom(format!(
                "fused_residual_add_rmsnorm_and_quantize_pairs_batch: normed buffer too small (have {}, need {})",
                n.len(),
                row_elems
            )));
        }
    }
    if let Some(ref c) = corr_scratch {
        if c.len() < padded_rows {
            return Err(GeruError::Custom(format!(
                "fused_residual_add_rmsnorm_and_quantize_pairs_batch: corr_scratch buffer too small (have {}, need {padded_rows})",
                c.len()
            )));
        }
    }
    let needed_bcorr = (padded_rows / 8)
        .checked_mul(n_blocks_per_row)
        .and_then(|v| v.checked_mul(8))
        .ok_or_else(|| GeruError::Custom("fused_residual_add_rmsnorm_and_quantize_pairs_and_bcorr_batch needed_bcorr overflow".into()))?;
    if let Some(ref bc) = block_corr_scratch {
        if bc.len() < needed_bcorr {
            return Err(GeruError::Custom(format!(
                "fused_residual_add_rmsnorm_and_quantize_pairs_and_bcorr_batch: block_corr_scratch buffer too small (have {}, need {needed_bcorr})",
                bc.len()
            )));
        }
    }

    let real_pairs = (rows + 1) / 2;
    let h_ptr = h.as_mut_ptr() as usize;
    let d_ptr = delta.as_ptr() as usize;
    let d_len = delta.len();
    let g_ptr = gamma.as_ptr() as usize;
    let g_len = gamma.len();
    let has_normed = normed.is_some();
    let has_corr = corr_scratch.is_some();
    let has_bcorr = block_corr_scratch.is_some();
    let o_ptr = normed.map_or(0, |n| n.as_mut_ptr() as usize);
    let out_ptr = out_pairs.as_mut_ptr() as usize;
    let corr_ptr = corr_scratch.as_deref_mut().map_or(0, |c| c.as_mut_ptr() as usize);
    let bcorr_ptr = block_corr_scratch
        .as_deref_mut()
        .map_or(0, |bc| bc.as_mut_ptr() as usize);
    let can_fuse_avx512 = {
        #[cfg(target_arch = "x86_64")]
        {
            !has_normed
                && d_len >= rows * d_model
                && g_len >= d_model
                && has_avx512f()
                && has_avx512vl()
                && has_avx512bw()
                && has_fma()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };
    let res_isa = ResidualRmsnormIsa::detect();
    let quant_isa = {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx512f() && has_avx512vl() && has_avx512bw() {
                PAIR_QUANT_ISA_AVX512
            } else if has_avx2() && has_fma() {
                PAIR_QUANT_ISA_AVX2
            } else {
                PAIR_QUANT_ISA_SCALAR
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            PAIR_QUANT_ISA_SCALAR
        }
    };
    let need_buf0 = !has_normed && (!can_fuse_avx512 || rows % 2 == 1);
    let need_buf1 = (!has_normed && !can_fuse_avx512) || rows % 2 == 1;

    // When `has_bcorr && real_pairs >= 32` (`rows >= 64`), steal 4 pairs (1 full 8-token group)
    // so each worker owns whole `n_blocks_per_row * 32 B` slices of `block_corr_scratch` with 0 false sharing.
    let pairs_chunk: usize = if has_bcorr && real_pairs >= 32 { 4 } else { 2 };
    if num_threads <= 1 || rows < TOKEN_PARALLEL_MIN_ROWS {
        let mut buf0 = if need_buf0 { vec![0.0f32; d_model] } else { Vec::new() };
        let mut buf1 = if need_buf1 { vec![0.0f32; d_model] } else { Vec::new() };
        // SAFETY: `g_ptr` came from `g[..g_len]`, immutable across this sequential call.
        let g = unsafe { std::slice::from_raw_parts(g_ptr as *const f32, g_len) };
        // SAFETY: Single-threaded execution over all `0..real_pairs` with prevalidated buffer bounds.
        unsafe {
            process_residual_add_rmsnorm_pair_chunk(
                0,
                real_pairs,
                rows,
                d_model,
                n_blocks_per_row,
                h_ptr as *mut f32,
                d_ptr as *const f32,
                d_len,
                g,
                eps,
                o_ptr as *mut f32,
                out_ptr as *mut BlockQ8_1Pair,
                corr_ptr as *mut f32,
                bcorr_ptr as *mut f32,
                has_normed,
                has_corr,
                has_bcorr,
                can_fuse_avx512,
                res_isa,
                quant_isa,
                &mut buf0,
                &mut buf1,
            );
        }
    } else {
        let workers = global_thread_pool()
            .effective_worker_count(num_threads)
            .min(MAX_STACK_TASKS);
        if workers <= 1 {
            let mut buf0 = if need_buf0 { vec![0.0f32; d_model] } else { Vec::new() };
            let mut buf1 = if need_buf1 { vec![0.0f32; d_model] } else { Vec::new() };
            // SAFETY: `g_ptr` originates from live read-only `gamma: &[f32]` of length `g_len`.
            let g = unsafe { std::slice::from_raw_parts(g_ptr as *const f32, g_len) };
            // SAFETY: Single-worker fallback over valid `h`/`delta`/`gamma`/`out_pairs` buffers.
            unsafe {
                process_residual_add_rmsnorm_pair_chunk(
                    0,
                    real_pairs,
                    rows,
                    d_model,
                    n_blocks_per_row,
                    h_ptr as *mut f32,
                    d_ptr as *const f32,
                    d_len,
                    g,
                    eps,
                    o_ptr as *mut f32,
                    out_ptr as *mut BlockQ8_1Pair,
                    corr_ptr as *mut f32,
                    bcorr_ptr as *mut f32,
                    has_normed,
                    has_corr,
                    has_bcorr,
                    can_fuse_avx512,
                    res_isa,
                    quant_isa,
                    &mut buf0,
                    &mut buf1,
                );
            }
        } else {
            let next_pair = AtomicUsize::new(0);
            let mut tasks: [Option<_>; MAX_STACK_TASKS] = std::array::from_fn(|_| None);
            for slot in tasks.iter_mut().take(workers) {
                let next_pair = &next_pair;
                *slot = Some(move || {
                    let mut buf0 = if need_buf0 { vec![0.0f32; d_model] } else { Vec::new() };
                    let mut buf1 = if need_buf1 { vec![0.0f32; d_model] } else { Vec::new() };
                    // SAFETY: `g_ptr` originates from live read-only `gamma: &[f32]` of length `g_len`.
                    let g = unsafe { std::slice::from_raw_parts(g_ptr as *const f32, g_len) };
                    loop {
                        let p_start = next_pair.fetch_add(pairs_chunk, Ordering::Relaxed);
                        if p_start >= real_pairs {
                            break;
                        }
                        let p_end = (p_start + pairs_chunk).min(real_pairs);
                        // SAFETY: Atomic work-stealing assigns disjoint `[p_start..p_end)` pair ranges across worker threads.
                        unsafe {
                            process_residual_add_rmsnorm_pair_chunk(
                                p_start,
                                p_end,
                                rows,
                                d_model,
                                n_blocks_per_row,
                                h_ptr as *mut f32,
                                d_ptr as *const f32,
                                d_len,
                                g,
                                eps,
                                o_ptr as *mut f32,
                                out_ptr as *mut BlockQ8_1Pair,
                                corr_ptr as *mut f32,
                                bcorr_ptr as *mut f32,
                                has_normed,
                                has_corr,
                                has_bcorr,
                                can_fuse_avx512,
                                res_isa,
                                quant_isa,
                                &mut buf0,
                                &mut buf1,
                            );
                        }
                    }
                });
            }
            global_thread_pool().execute_batch_scoped_slice(&mut tasks[..workers])?;
        }
    }

    // Zero-fill padding pairs (real_pairs .. padded_pairs)
    let real_pair_blocks = real_pairs * n_blocks_per_row;
    for blk in &mut out_pairs[real_pair_blocks..needed_pairs] {
        *blk = BlockQ8_1Pair::default();
    }
    if let Some(ref mut corr) = corr_scratch {
        for tok in rows..padded_rows {
            corr[tok] = 0.0;
        }
    }
    if let Some(ref mut bc) = block_corr_scratch {
        for p in real_pairs..padded_pairs {
            let g_off = (p / 4) * n_blocks_per_row * 8 + (p % 4) * 2;
            for b in 0..n_blocks_per_row {
                bc[g_off + b * 8] = 0.0;
                bc[g_off + b * 8 + 1] = 0.0;
            }
        }
    }

    Ok(padded_rows)
}

/// Batch in-place residual add `dst[p] += src[p]` over `[rows, d_model]`.
pub fn residual_add_batch(
    dst: &mut [f32],
    src: &[f32],
    d_model: usize,
    num_threads: usize,
) -> Result<(), GeruError> {
    if d_model == 0 {
        return Ok(());
    }
    let rows = dst.len() / d_model;
    if rows == 0 {
        return Ok(());
    }
    let needed = rows
        .checked_mul(d_model)
        .ok_or_else(|| GeruError::Custom("residual_add_batch size overflow".into()))?;
    if src.len() < needed {
        return Err(GeruError::DimensionMismatch {
            expected: vec![needed as u64],
            actual: vec![src.len() as u64],
            context: "residual_add_batch src too small".to_string(),
        });
    }
    let dst_ptr = dst.as_mut_ptr() as usize;
    let src_ptr = src.as_ptr() as usize;
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = has_avx512f() && d_model >= 16;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = !use_avx512 && has_avx2() && d_model >= 8;
    let op = move |r0: usize, r1: usize| {
        let dst_base = dst_ptr as *mut f32;
        let src_base = src_ptr as *const f32;
        #[cfg(target_arch = "x86_64")]
        if use_avx512 {
            for r in r0..r1 {
                // SAFETY: AVX-512F verified outside worker loop; `r0..r1` disjoint and within validated bounds.
                unsafe {
                    let d_row = std::slice::from_raw_parts_mut(dst_base.add(r * d_model), d_model);
                    let s_row = std::slice::from_raw_parts(src_base.add(r * d_model), d_model);
                    add_row_avx512(d_row, s_row, d_model);
                }
            }
            return;
        } else if use_avx2 {
            for r in r0..r1 {
                // SAFETY: AVX2 verified outside worker loop; `r0..r1` disjoint and within validated bounds.
                unsafe {
                    let d_row = std::slice::from_raw_parts_mut(dst_base.add(r * d_model), d_model);
                    let s_row = std::slice::from_raw_parts(src_base.add(r * d_model), d_model);
                    add_row_avx2(d_row, s_row, d_model);
                }
            }
            return;
        }
        for r in r0..r1 {
            // SAFETY: `r < rows` and `dst_base` exclusively covers `r * d_model..(r + 1) * d_model`.
            let d_row = unsafe { std::slice::from_raw_parts_mut(dst_base.add(r * d_model), d_model) };
            // SAFETY: `r < rows` and `src_base` immutably covers `r * d_model..(r + 1) * d_model`.
            let s_row = unsafe { std::slice::from_raw_parts(src_base.add(r * d_model), d_model) };
            for i in 0..d_model {
                d_row[i] += s_row[i];
            }
        }
    };
    parallel_row_ranges(&op, rows, num_threads)
}

/// Elementwise `dst[..n] += src[..n]` using AVX-512F.
///
/// # Safety
///
/// Caller guarantees `avx512f` support and `n <= dst.len().min(src.len())`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn add_row_avx512(dst: &mut [f32], src: &[f32], n: usize) {
    // SAFETY: Loop bounds keep 32- and 16-float SIMD accesses within `n <= dst.len().min(src.len())`.
    unsafe {
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();
    let mut i = 0;
    while i + 32 <= n {
        let v0 = _mm512_loadu_ps(d_ptr.add(i));
        let v1 = _mm512_loadu_ps(d_ptr.add(i + 16));
        let s0 = _mm512_loadu_ps(s_ptr.add(i));
        let s1 = _mm512_loadu_ps(s_ptr.add(i + 16));
        _mm512_storeu_ps(d_ptr.add(i), _mm512_add_ps(v0, s0));
        _mm512_storeu_ps(d_ptr.add(i + 16), _mm512_add_ps(v1, s1));
        i += 32;
    }
    while i + 16 <= n {
        let v0 = _mm512_loadu_ps(d_ptr.add(i));
        let s0 = _mm512_loadu_ps(s_ptr.add(i));
        _mm512_storeu_ps(d_ptr.add(i), _mm512_add_ps(v0, s0));
        i += 16;
    }
    while i < n {
        *d_ptr.add(i) += *s_ptr.add(i);
        i += 1;
    }
}}

/// Elementwise `dst[..n] += src[..n]` using AVX2.
///
/// # Safety
///
/// Caller guarantees `avx2` support and `n <= dst.len().min(src.len())`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_row_avx2(dst: &mut [f32], src: &[f32], n: usize) {
    // SAFETY: Loop bounds keep 8-float SIMD accesses within `n <= dst.len().min(src.len())`.
    unsafe {
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();
    let mut i = 0;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(d_ptr.add(i));
        let s = _mm256_loadu_ps(s_ptr.add(i));
        _mm256_storeu_ps(d_ptr.add(i), _mm256_add_ps(v, s));
        i += 8;
    }
    while i < n {
        *d_ptr.add(i) += *s_ptr.add(i);
        i += 1;
    }
}}

/// Adds `src` into `dst` element-wise with AVX-512 / AVX2 acceleration and scalar tail.
#[allow(dead_code)]
fn add_row_avx2_or_scalar(dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512f() && n >= 16 {
            // SAFETY: AVX-512F verified above; `n <= dst.len()` and `n <= src.len()`.
            unsafe { add_row_avx512(dst, src, n) };
            return;
        }
        if has_avx2() && n >= 8 {
            // SAFETY: AVX2 verified above; `n <= dst.len()` and `n <= src.len()`.
            unsafe { add_row_avx2(dst, src, n) };
            return;
        }
    }
    for i in 0..n {
        dst[i] += src[i];
    }
}

/// Batch in-place bias add `buf[p] += bias` over `[rows, dim]`
/// (fallback for matmul paths without a fused bias epilogue).
pub fn add_bias_batch(
    buf: &mut [f32],
    bias: &[f32],
    dim: usize,
    num_threads: usize,
) -> Result<(), GeruError> {
    if dim == 0 || bias.is_empty() {
        return Ok(());
    }
    let rows = buf.len() / dim;
    if rows == 0 {
        return Ok(());
    }
    let buf_ptr = buf.as_mut_ptr() as usize;
    let b_ptr = bias.as_ptr() as usize;
    let b_len = bias.len();
    let n_elem = dim.min(b_len);
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = has_avx512f() && n_elem >= 16;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = !use_avx512 && has_avx2() && n_elem >= 8;
    let op = move |r0: usize, r1: usize| {
        let buf_base = buf_ptr as *mut f32;
        // SAFETY: raw intrinsic ops on slice-derived pointers; bounds follow the kernel contract documented at the enclosing safe function.
        let b = unsafe { std::slice::from_raw_parts(b_ptr as *const f32, n_elem) };
        #[cfg(target_arch = "x86_64")]
        if use_avx512 {
            for r in r0..r1 {
                // SAFETY: AVX-512F verified outside worker loop; `r0..r1` disjoint and within validated bounds.
                unsafe {
                    let row = std::slice::from_raw_parts_mut(buf_base.add(r * dim), dim);
                    add_row_avx512(row, b, n_elem);
                }
            }
            return;
        } else if use_avx2 {
            for r in r0..r1 {
                // SAFETY: AVX2 verified outside worker loop; `r0..r1` disjoint and within validated bounds.
                unsafe {
                    let row = std::slice::from_raw_parts_mut(buf_base.add(r * dim), dim);
                    add_row_avx2(row, b, n_elem);
                }
            }
            return;
        }
        for r in r0..r1 {
            // SAFETY: `r < r1 <= rows`, disjoint mutable row slice in `buf`.
            let row = unsafe { std::slice::from_raw_parts_mut(buf_base.add(r * dim), dim) };
            for i in 0..n_elem {
                row[i] += b[i];
            }
        }
    };
    parallel_row_ranges(&op, rows, num_threads)
}
