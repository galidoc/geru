// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Fast Walsh-Hadamard Transform (H_128) in-place SIMD kernels.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::fused_norm::{parallel_row_ranges};
#[cfg(target_arch = "x86_64")]
use super::isa::{has_avx2, has_avx512f};
use super::unified_quant::{with_fwht_row_tmp};

// 8-ZMM In-Register FWHT-128 & Zero-Copy UnifiedI8Row* CPU Kernels

/// Normalization factor `1 / sqrt(128)` for orthogonal 128-point Sylvester FWHT.
pub const INV_SQRT_128_F32: f32 = 0.08838834764831845_f32;

/// In-register 8-ZMM 128-point orthogonal Sylvester Walsh-Hadamard transform (`x <- H_128 x / sqrt(128)`).
///
/// # Safety
/// Caller MUST have `avx512f` enabled.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub unsafe fn fwht_128_vecs_avx512(v: &mut [__m512; 8]) {
    // SAFETY: Caller guarantees `avx512f` support; all indices stay inside `v: &mut [__m512; 8]`.
    unsafe {
        // Stages 1-4: intra-ZMM butterflies (h = 1, 2, 4, 8)
        for x in v.iter_mut() {
            // h = 1: swap adjacent pairs (2j, 2j+1)
            let sw1 = _mm512_permute_ps::<0xB1>(*x);
            *x = _mm512_mask_blend_ps(0xAAAA, _mm512_add_ps(*x, sw1), _mm512_sub_ps(sw1, *x));
            // h = 2: swap 2-float pairs
            let sw2 = _mm512_permute_ps::<0x4E>(*x);
            *x = _mm512_mask_blend_ps(0xCCCC, _mm512_add_ps(*x, sw2), _mm512_sub_ps(sw2, *x));
            // h = 4: swap 4-float 128-bit lanes within each 256-bit half
            let sw4 = _mm512_shuffle_f32x4::<0xB1>(*x, *x);
            *x = _mm512_mask_blend_ps(0xF0F0, _mm512_add_ps(*x, sw4), _mm512_sub_ps(sw4, *x));
            // h = 8: swap 8-float 256-bit halves
            let sw8 = _mm512_shuffle_f32x4::<0x4E>(*x, *x);
            *x = _mm512_mask_blend_ps(0xFF00, _mm512_add_ps(*x, sw8), _mm512_sub_ps(sw8, *x));
        }

        // Stage 5: h = 16 (inter-ZMM pairs (0,1), (2,3), (4,5), (6,7))
        for p in (0..8).step_by(2) {
            let a = v[p];
            let b = v[p + 1];
            v[p] = _mm512_add_ps(a, b);
            v[p + 1] = _mm512_sub_ps(a, b);
        }

        // Stage 6: h = 32 (inter-ZMM pairs (0,2), (1,3), (4,6), (5,7))
        for base in [0usize, 4] {
            for off in 0..2 {
                let a = v[base + off];
                let b = v[base + off + 2];
                v[base + off] = _mm512_add_ps(a, b);
                v[base + off + 2] = _mm512_sub_ps(a, b);
            }
        }

        // Stage 7: h = 64 + fused 1/sqrt(128) scale (inter-ZMM pairs (0,4)..(3,7))
        let v_inv = _mm512_set1_ps(INV_SQRT_128_F32);
        for i in 0..4 {
            let a = v[i];
            let b = v[i + 4];
            v[i] = _mm512_mul_ps(_mm512_add_ps(a, b), v_inv);
            v[i + 4] = _mm512_mul_ps(_mm512_sub_ps(a, b), v_inv);
        }
    }
}

/// Applies in-place 128-point orthogonal `FWHT-128` on `[ptr..ptr+128)` using 8 ZMM registers (`0` spills).
///
/// # Safety
/// `ptr` must be valid for 128 contiguous readable/writable `f32` elements and host must support `avx512f`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn fwht_128_block_avx512(ptr: *mut f32) {
    // SAFETY: Caller guarantees `avx512f` support and `ptr` valid for 128 readable/writable `f32` elements.
    unsafe {
        let mut v = [
            _mm512_loadu_ps(ptr),
            _mm512_loadu_ps(ptr.add(16)),
            _mm512_loadu_ps(ptr.add(32)),
            _mm512_loadu_ps(ptr.add(48)),
            _mm512_loadu_ps(ptr.add(64)),
            _mm512_loadu_ps(ptr.add(80)),
            _mm512_loadu_ps(ptr.add(96)),
            _mm512_loadu_ps(ptr.add(112)),
        ];
        fwht_128_vecs_avx512(&mut v);
        _mm512_storeu_ps(ptr, v[0]);
        _mm512_storeu_ps(ptr.add(16), v[1]);
        _mm512_storeu_ps(ptr.add(32), v[2]);
        _mm512_storeu_ps(ptr.add(48), v[3]);
        _mm512_storeu_ps(ptr.add(64), v[4]);
        _mm512_storeu_ps(ptr.add(80), v[5]);
        _mm512_storeu_ps(ptr.add(96), v[6]);
        _mm512_storeu_ps(ptr.add(112), v[7]);
    }
}

/// Executes stages 1..6 (64-element half) of the AVX2 128-point FWHT in 8 YMM registers.
///
/// # Safety
///
/// Caller guarantees `avx2` CPU support.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn fwht_64_half_avx2(y: &mut [__m256; 8]) {
    // SAFETY: Caller guarantees `avx2` support; all indices stay inside `y: &mut [__m256; 8]`.
    unsafe {
        // Stages 1-3: intra-YMM butterflies (h = 1, 2, 4)
        for x in y.iter_mut() {
            let sw1 = _mm256_permute_ps::<0xB1>(*x);
            *x = _mm256_blend_ps::<0xAA>(_mm256_add_ps(*x, sw1), _mm256_sub_ps(sw1, *x));
            let sw2 = _mm256_permute_ps::<0x4E>(*x);
            *x = _mm256_blend_ps::<0xCC>(_mm256_add_ps(*x, sw2), _mm256_sub_ps(sw2, *x));
            let sw4 = _mm256_permute2f128_ps::<0x01>(*x, *x);
            *x = _mm256_blend_ps::<0xF0>(_mm256_add_ps(*x, sw4), _mm256_sub_ps(sw4, *x));
        }
        // Stage 4: h = 8
        for p in (0..8).step_by(2) {
            let a = y[p];
            let b = y[p + 1];
            y[p] = _mm256_add_ps(a, b);
            y[p + 1] = _mm256_sub_ps(a, b);
        }
        // Stage 5: h = 16
        for base in [0usize, 4] {
            for off in 0..2 {
                let a = y[base + off];
                let b = y[base + off + 2];
                y[base + off] = _mm256_add_ps(a, b);
                y[base + off + 2] = _mm256_sub_ps(a, b);
            }
        }
        // Stage 6: h = 32
        for i in 0..4 {
            let a = y[i];
            let b = y[i + 4];
            y[i] = _mm256_add_ps(a, b);
            y[i + 4] = _mm256_sub_ps(a, b);
        }
    }
}

/// Applies in-place 128-point orthogonal `FWHT-128` on `[ptr..ptr+128)` using two 8-YMM 64-float passes (`0` spills).
///
/// # Safety
/// `ptr` must be valid for 128 contiguous readable/writable `f32` elements and host must support `avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn fwht_128_block_avx2(ptr: *mut f32) {
    // SAFETY: Caller guarantees `avx2` support and `ptr` valid for 128 readable/writable `f32` elements.
    unsafe {
        // Half 0 (stages 1..6) -> L1D scratch in ptr[0..64]
        let mut h0 = [
            _mm256_loadu_ps(ptr),
            _mm256_loadu_ps(ptr.add(8)),
            _mm256_loadu_ps(ptr.add(16)),
            _mm256_loadu_ps(ptr.add(24)),
            _mm256_loadu_ps(ptr.add(32)),
            _mm256_loadu_ps(ptr.add(40)),
            _mm256_loadu_ps(ptr.add(48)),
            _mm256_loadu_ps(ptr.add(56)),
        ];
        fwht_64_half_avx2(&mut h0);
        for (i, &v) in h0.iter().enumerate() {
            _mm256_storeu_ps(ptr.add(i * 8), v);
        }

        // Half 1 (stages 1..6) in 8 YMMs, then Stage 7 + 1/sqrt(128) fused against ptr[0..64]
        let mut h1 = [
            _mm256_loadu_ps(ptr.add(64)),
            _mm256_loadu_ps(ptr.add(72)),
            _mm256_loadu_ps(ptr.add(80)),
            _mm256_loadu_ps(ptr.add(88)),
            _mm256_loadu_ps(ptr.add(96)),
            _mm256_loadu_ps(ptr.add(104)),
            _mm256_loadu_ps(ptr.add(112)),
            _mm256_loadu_ps(ptr.add(120)),
        ];
        fwht_64_half_avx2(&mut h1);

        let v_inv = _mm256_set1_ps(INV_SQRT_128_F32);
        for (i, &b) in h1.iter().enumerate() {
            let a = _mm256_loadu_ps(ptr.add(i * 8));
            _mm256_storeu_ps(ptr.add(i * 8), _mm256_mul_ps(_mm256_add_ps(a, b), v_inv));
            _mm256_storeu_ps(ptr.add(64 + i * 8), _mm256_mul_ps(_mm256_sub_ps(a, b), v_inv));
        }
    }
}

/// Applies in-place `FWHT-128` across `[rows, cols]` (`cols % 128 == 0`), dispatching AVX-512 -> AVX2 -> scalar
/// and parallelizing across rows via `global_thread_pool()` when `num_threads > 1 && rows >= TOKEN_PARALLEL_MIN_ROWS`.
pub fn fwht_128_f32_rows_in_place_parallel(buf: &mut [f32], cols: usize, num_threads: usize) {
    if cols == 0 || cols % 128 != 0 {
        return;
    }
    let rows = buf.len() / cols;
    if rows == 0 {
        return;
    }
    let n_blk = cols / 128;
    let base_ptr = buf.as_mut_ptr() as usize;

    #[cfg(target_arch = "x86_64")]
    if has_avx512f() {
        let op = move |r0: usize, r1: usize| {
            let p = base_ptr as *mut f32;
            for r in r0..r1 {
                // SAFETY: disjoint row `[r * cols .. (r + 1) * cols)` inside `buf`, `avx512f` checked above.
                unsafe {
                    let row_p = p.add(r * cols);
                    for b in 0..n_blk {
                        fwht_128_block_avx512(row_p.add(b * 128));
                    }
                }
            }
        };
        let _ = parallel_row_ranges(&op, rows, num_threads);
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        let op = move |r0: usize, r1: usize| {
            let p = base_ptr as *mut f32;
            for r in r0..r1 {
                // SAFETY: disjoint row `[r * cols .. (r + 1) * cols)` inside `buf`, `avx2` checked above.
                unsafe {
                    let row_p = p.add(r * cols);
                    for b in 0..n_blk {
                        fwht_128_block_avx2(row_p.add(b * 128));
                    }
                }
            }
        };
        let _ = parallel_row_ranges(&op, rows, num_threads);
        return;
    }

    let op = move |r0: usize, r1: usize| {
        let p = base_ptr as *mut f32;
        for r in r0..r1 {
            // SAFETY: disjoint row `[r * cols .. (r + 1) * cols)` inside `buf`.
            let row = unsafe { std::slice::from_raw_parts_mut(p.add(r * cols), cols) };
            for blk_slice in row.chunks_exact_mut(128) {
                let mut blk = [0.0f64; 128];
                for (dst, &src) in blk.iter_mut().zip(blk_slice.iter()) {
                    *dst = f64::from(src);
                }
                crate::requant::fwht_128_f64_in_place(&mut blk);
                for (dst, &src) in blk_slice.iter_mut().zip(blk.iter()) {
                    *dst = src as f32;
                }
            }
        }
    };
    let _ = parallel_row_ranges(&op, rows, num_threads);
}

/// Applies exact orthogonal 2-pass transposed `H_128` (`Q = (I_B (x) H_128) * P_[B,128->128,B] * (I_B (x) H_128)`)
/// across `[rows, cols]` (`cols >= 256 && cols % 128 == 0`) in place.
pub fn fwht_128_2pass_f32_rows_in_place_parallel(
    buf: &mut [f32],
    cols: usize,
    num_threads: usize,
) {
    if cols < 256 || !cols.is_multiple_of(128) {
        return;
    }
    let rows = buf.len() / cols;
    if rows == 0 {
        return;
    }
    // Pass 1: block-diagonal H_128.
    fwht_128_f32_rows_in_place_parallel(buf, cols, num_threads);
    // Rowwise [B, 128] -> [128, B] transpose across parallel row ranges.
    let n_blk = cols / 128;
    let base_ptr = buf.as_mut_ptr() as usize;
    let op = move |r0: usize, r1: usize| {
        let p = base_ptr as *mut f32;
        with_fwht_row_tmp(cols, |tmp| {
            for r in r0..r1 {
                // SAFETY: `r < r1 <= rows`; each worker owns disjoint `[r * cols .. (r + 1) * cols)` row slice.
                let row = unsafe { std::slice::from_raw_parts_mut(p.add(r * cols), cols) };
                for b in 0..n_blk {
                    let sb = b * 128;
                    for j in 0..128 {
                        tmp[j * n_blk + b] = row[sb + j];
                    }
                }
                row.copy_from_slice(tmp);
            }
        });
    };
    let _ = parallel_row_ranges(&op, rows, num_threads);
    // Pass 2: block-diagonal H_128 on transposed layout.
    fwht_128_f32_rows_in_place_parallel(buf, cols, num_threads);
}

/// Applies either 2-pass transposed `H_128` (`two_pass == true`) or single-pass `H_128` (`one_pass == true`).
#[inline]
pub fn fwht_128_rows_with_mode_parallel(
    buf: &mut [f32],
    cols: usize,
    num_threads: usize,
    one_pass: bool,
    two_pass: bool,
) {
    if two_pass {
        fwht_128_2pass_f32_rows_in_place_parallel(buf, cols, num_threads);
    } else if one_pass {
        fwht_128_f32_rows_in_place_parallel(buf, cols, num_threads);
    }
}
