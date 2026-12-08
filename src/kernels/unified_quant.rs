// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Fused RMSNorm, FWHT-128, and unified INT8 row activation quantizers.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use crate::error::GeruError;

use super::fused_norm::{fused_residual_add_rmsnorm_batch, fused_rmsnorm_batch, parallel_even_row_ranges, parallel_row_ranges};
#[cfg(target_arch = "x86_64")]
use super::fused_norm::{residual_add_sum_sq_avx512, sum_sq_avx512_fma};
use super::fwht::{fwht_128_2pass_f32_rows_in_place_parallel, fwht_128_f32_rows_in_place_parallel};
#[cfg(target_arch = "x86_64")]
use super::fwht::{fwht_128_block_avx2, fwht_128_vecs_avx512};
use super::gemm_unified_row::{UnifiedActScratch, UnifiedU8PairBlock, unified_pair_supported, unified_vnni_u8_mode};
#[cfg(target_arch = "x86_64")]
use super::isa::{has_avx2, has_avx512vnni_vl, has_fma};
#[cfg(target_arch = "x86_64")]
use super::isa::{hsum256_ps};
#[cfg(target_arch = "x86_64")]
use super::quant_q8_1::{hmax512_ps_avx512f};

// Fused Producers for UnifiedI8Row (10)

thread_local! {
    static FWHT_ROW_TLS_TMP: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Provides a temporary `[f32; dim]` scratch buffer on the stack for `dim <= 4096`
/// (zero heap allocation) or via thread-local storage for `dim > 4096`.
#[inline(never)]
pub(super) fn with_fwht_row_tmp<R>(dim: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
    if dim <= 4096 {
        let mut stack_buf = [0.0f32; 4096];
        f(&mut stack_buf[..dim])
    } else {
        FWHT_ROW_TLS_TMP.with(|cell| {
            let mut buf = cell.borrow_mut();
            if buf.len() < dim {
                buf.resize(dim, 0.0f32);
            }
            f(&mut buf[..dim])
        })
    }
}

/// # Safety
///
/// Caller must ensure AVX-512F support.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum512_ps_avx512f(v: __m512) -> f32 {
    // SAFETY: Caller guarantees AVX-512F support.
    unsafe {
    let sum256 = _mm256_add_ps(
        _mm512_castps512_ps256(v),
        _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(v))),
    );
    hsum256_ps(sum256)
}}

/// # Safety
///
/// Requires AVX-512F/BW/VL + FMA; `dst_ptr` must be writable for `n_blocks` blocks at stride 64 or 32 bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
unsafe fn fill_zero_unified_row_avx512(
    n_blocks: usize,
    dst_ptr: *mut u8,
    pair_stride_blocks: bool,
) {
    // SAFETY: Caller guarantees AVX-512 features and writable capacity at `dst_ptr` for `n_blocks` blocks.
    unsafe {
        let v_zero_bias = _mm_set1_epi8(-128i8);
        if pair_stride_blocks {
            for b in 0..n_blocks {
                let out_off = b * std::mem::size_of::<UnifiedU8PairBlock>();
                _mm_storeu_si128(dst_ptr.add(out_off) as *mut __m128i, v_zero_bias);
                _mm_storeu_si128(dst_ptr.add(out_off + 16) as *mut __m128i, v_zero_bias);
            }
        } else {
            for b in 0..n_blocks {
                let out_off = b * 32;
                _mm_storeu_si128(dst_ptr.add(out_off) as *mut __m128i, v_zero_bias);
                _mm_storeu_si128(dst_ptr.add(out_off + 16) as *mut __m128i, v_zero_bias);
            }
        }
    }
}

/// # Safety
///
/// `src.len()` must be `>= d_model` (`d_model % 32 == 0`) and `dst_ptr` must be writable for `d_model / 32` blocks at stride 64 or 32 bytes.
#[cold]
#[inline(never)]
pub(super) unsafe fn quantize_f32_row_to_unified_f64_fallback_impl<const U8_BIAS: bool>(
    src: &[f32],
    d_model: usize,
    dst_ptr: *mut u8,
    pair_stride_blocks: bool,
) -> f32 {
    // SAFETY: Caller guarantees `src.len() >= d_model` (`d_model % 32 == 0`) and `dst_ptr` has capacity for `n_blocks` blocks at stride `64` or `32`.
    unsafe {
        let bias_mask: u8 = if U8_BIAS { 0x80 } else { 0x00 };
        let n_blocks = d_model / 32;
        let mut amax = 0.0f64;
        for &v in &src[..d_model] {
            if !v.is_finite() {
                for b in 0..n_blocks {
                    let out_off = if pair_stride_blocks { b * 64 } else { b * 32 };
                    std::ptr::write_bytes(dst_ptr.add(out_off), bias_mask, 32);
                }
                return 0.0;
            }
            let a = f64::from(v).abs();
            if a > amax {
                amax = a;
            }
        }
        if amax == 0.0 || !amax.is_finite() {
            for b in 0..n_blocks {
                let out_off = if pair_stride_blocks { b * 64 } else { b * 32 };
                std::ptr::write_bytes(dst_ptr.add(out_off), bias_mask, 32);
            }
            return 0.0;
        }
        let inv_dx = 127.0f64 / amax;
        for b in 0..n_blocks {
            let out_off = if pair_stride_blocks { b * 64 } else { b * 32 };
            for j in 0..32 {
                let q = (f64::from(src[b * 32 + j]) * inv_dx).round().clamp(-127.0, 127.0) as i8;
                *dst_ptr.add(out_off + j) = (q as u8) ^ bias_mask;
            }
        }
        (amax / 127.0f64) as f32
    }
}

/// # Safety
///
/// `src.len()` must be `>= d_model` (`d_model % 32 == 0`) and `dst_ptr` must be writable for `d_model / 32` blocks at stride 64 or 32 bytes.
#[inline(never)]
unsafe fn quantize_f32_row_to_unified_f64_fallback(
    src: &[f32],
    d_model: usize,
    dst_ptr: *mut u8,
    pair_stride_blocks: bool,
) -> f32 {
    // SAFETY: Delegates to `quantize_f32_row_to_unified_f64_fallback_impl::<true>` with the same contract.
    unsafe { quantize_f32_row_to_unified_f64_fallback_impl::<true>(src, d_model, dst_ptr, pair_stride_blocks) }
}

/// # Safety
///
/// `x_row.len() >= d_model`, `gamma.len() >= d_model` (`d_model % 32 == 0`), and `dst_ptr` must be writable for `d_model / 32` blocks at stride 64 or 32 bytes.
#[inline(never)]
unsafe fn norm_quantize_row_f64_fallback(
    x_row: &[f32],
    gamma: &[f32],
    eps: f32,
    d_model: usize,
    dst_ptr: *mut u8,
    pair_stride_blocks: bool,
) -> f32 {
    // SAFETY: Caller guarantees slice lengths `>= d_model` and writable `dst_ptr` capacity for `d_model / 32` blocks.
    unsafe {
        let n_blocks = d_model / 32;
        let zero_out = || {
            for b in 0..n_blocks {
                let out_off = if pair_stride_blocks { b * 64 } else { b * 32 };
                std::ptr::write_bytes(dst_ptr.add(out_off), 0x80u8, 32);
            }
        };
        let mut sum_sq = 0.0f64;
        for &v in &x_row[..d_model] {
            if !v.is_finite() {
                zero_out();
                return 0.0;
            }
            let vf = f64::from(v);
            sum_sq += vf * vf;
        }
        let rms_arg = sum_sq / (d_model as f64) + f64::from(eps);
        if rms_arg <= 0.0 || !rms_arg.is_finite() {
            zero_out();
            return 0.0;
        }
        let inv_rms = 1.0f64 / rms_arg.sqrt();
        let mut amax = 0.0f64;
        for i in 0..d_model {
            let g = f64::from(gamma[i]);
            if !g.is_finite() {
                zero_out();
                return 0.0;
            }
            let v = (f64::from(x_row[i]) * inv_rms * g).abs();
            if v > amax {
                amax = v;
            }
        }
        if amax == 0.0 || !amax.is_finite() {
            zero_out();
            return 0.0;
        }
        let inv_dx = 127.0f64 / amax;
        for b in 0..n_blocks {
            let out_off = if pair_stride_blocks { b * 64 } else { b * 32 };
            for j in 0..32 {
                let i = b * 32 + j;
                let val = f64::from(x_row[i]) * inv_rms * f64::from(gamma[i]);
                let q = (val * inv_dx).round().clamp(-127.0, 127.0) as i8;
                *dst_ptr.add(out_off + j) = (q as u8) ^ 0x80;
            }
        }
        (amax / 127.0f64) as f32
    }
}

/// # Safety
///
/// Requires AVX-512F/BW/VL + FMA; `tmp.len() >= d_model` (`d_model % 32 == 0`) and `dst_ptr` must be writable for `d_model / 32` blocks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
unsafe fn quantize_f32_row_to_unified_avx512<const PAIR_STRIDE: bool>(
    tmp: &[f32],
    d_model: usize,
    amax: f32,
    dst_ptr: *mut u8,
) -> f32 {
    // SAFETY: Caller guarantees AVX-512 features, `tmp.len() >= d_model`, and writable `dst_ptr` capacity.
    unsafe {
        let n_blocks = d_model / 32;
        if amax == 0.0 {
            fill_zero_unified_row_avx512(n_blocks, dst_ptr, PAIR_STRIDE);
            return 0.0;
        }
        let inv_dx = 127.0 / amax;
        if !amax.is_finite() || !inv_dx.is_finite() {
            return quantize_f32_row_to_unified_f64_fallback(tmp, d_model, dst_ptr, PAIR_STRIDE);
        }
        let dx = amax / 127.0;
        let vid = _mm512_set1_ps(inv_dx);
        let v_bias80 = _mm_set1_epi8(-128i8);
        let tp = tmp.as_ptr();
        for b in 0..n_blocks {
            let v0 = _mm512_loadu_ps(tp.add(b * 32));
            let v1 = _mm512_loadu_ps(tp.add(b * 32 + 16));
            let q0 = _mm_xor_si128(_mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(v0, vid))), v_bias80);
            let q1 = _mm_xor_si128(_mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(v1, vid))), v_bias80);
            let out_off = if PAIR_STRIDE {
                b * std::mem::size_of::<UnifiedU8PairBlock>()
            } else {
                b * 32
            };
            _mm_storeu_si128(dst_ptr.add(out_off) as *mut __m128i, q0);
            _mm_storeu_si128(dst_ptr.add(out_off + 16) as *mut __m128i, q1);
        }
        dx
    }
}

/// # Safety
///
/// Caller must ensure AVX-512F/BW/VL support, readable spans of `n_blocks * 32` `f32` elements at `xp` and `gp`, and writable `dst_ptr`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn quantize_xg_pass2_avx512<const PAIR_STRIDE: bool>(
    xp: *const f32,
    gp: *const f32,
    n_blocks: usize,
    inv_scale: f32,
    dst_ptr: *mut u8,
) {
    // SAFETY: Caller guarantees AVX-512 support and readable/writable spans of `n_blocks * 32` elements.
    unsafe {
        let v_inv_scale = _mm512_set1_ps(inv_scale);
        let v_bias80 = _mm_set1_epi8(-128i8);
        for b in 0..n_blocks {
            let off = b * 32;
            let xg0 = _mm512_mul_ps(_mm512_loadu_ps(xp.add(off)), _mm512_loadu_ps(gp.add(off)));
            let xg1 = _mm512_mul_ps(_mm512_loadu_ps(xp.add(off + 16)), _mm512_loadu_ps(gp.add(off + 16)));
            let q0 = _mm_xor_si128(
                _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(xg0, v_inv_scale))),
                v_bias80,
            );
            let q1 = _mm_xor_si128(
                _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(xg1, v_inv_scale))),
                v_bias80,
            );
            let out_off = if PAIR_STRIDE {
                b * std::mem::size_of::<UnifiedU8PairBlock>()
            } else {
                off
            };
            _mm_storeu_si128(dst_ptr.add(out_off) as *mut __m128i, q0);
            _mm_storeu_si128(dst_ptr.add(out_off + 16) as *mut __m128i, q1);
        }
    }
}

/// Zero-alloc 2-pass AVX-512 RMSNorm + `u8` quantize (`apply_fwht == false`).
///
/// # Safety
///
/// Requires AVX-512F/BW/VL + FMA; `x_row.len() >= d_model`, `gamma.len() >= d_model` (`d_model % 32 == 0`),
/// and `dst_ptr` must be writable for `d_model / 32` blocks at pair or packed stride.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
unsafe fn norm_quantize_row_2pass_avx512<const PAIR_STRIDE: bool>(
    x_row: &[f32],
    gamma: &[f32],
    eps: f32,
    d_model: usize,
    dst_ptr: *mut u8,
) -> f32 {
    // SAFETY: Caller guarantees AVX-512 features, slice lengths `>= d_model`, and writable `dst_ptr` capacity.
    unsafe {
        let xp = x_row.as_ptr();
        let gp = gamma.as_ptr();
        let n_blocks = d_model / 32;

        let mut sq0 = _mm512_setzero_ps();
        let mut sq1 = _mm512_setzero_ps();
        let mut amax0 = _mm512_setzero_ps();
        let mut amax1 = _mm512_setzero_ps();
        for b in 0..n_blocks {
            let off = b * 32;
            let x0 = _mm512_loadu_ps(xp.add(off));
            let x1 = _mm512_loadu_ps(xp.add(off + 16));
            let g0 = _mm512_loadu_ps(gp.add(off));
            let g1 = _mm512_loadu_ps(gp.add(off + 16));
            sq0 = _mm512_fmadd_ps(x0, x0, sq0);
            sq1 = _mm512_fmadd_ps(x1, x1, sq1);
            amax0 = _mm512_max_ps(amax0, _mm512_abs_ps(_mm512_mul_ps(x0, g0)));
            amax1 = _mm512_max_ps(amax1, _mm512_abs_ps(_mm512_mul_ps(x1, g1)));
        }

        let sum_sq = hsum512_ps_avx512f(_mm512_add_ps(sq0, sq1));
        let amax_xg = hmax512_ps_avx512f(_mm512_max_ps(amax0, amax1));
        if !sum_sq.is_finite() || !amax_xg.is_finite() {
            return norm_quantize_row_f64_fallback(x_row, gamma, eps, d_model, dst_ptr, PAIR_STRIDE);
        }
        if amax_xg == 0.0 {
            fill_zero_unified_row_avx512(n_blocks, dst_ptr, PAIR_STRIDE);
            return 0.0;
        }
        let rms_arg = sum_sq / (d_model as f32) + eps;
        if rms_arg <= 0.0 || !rms_arg.is_finite() {
            fill_zero_unified_row_avx512(n_blocks, dst_ptr, PAIR_STRIDE);
            return 0.0;
        }
        let inv_rms = 1.0f32 / rms_arg.sqrt();
        let inv_scale = 127.0f32 / amax_xg;
        if !inv_rms.is_finite() || !inv_scale.is_finite() {
            return norm_quantize_row_f64_fallback(x_row, gamma, eps, d_model, dst_ptr, PAIR_STRIDE);
        }

        quantize_xg_pass2_avx512::<PAIR_STRIDE>(xp, gp, n_blocks, inv_scale, dst_ptr);
        inv_rms * (amax_xg / 127.0f32)
    }
}

/// Zero-alloc 2-pass AVX-512 residual-add (`h += d`) + RMSNorm + `u8` quantize (`apply_fwht == false`).
///
/// # Safety
///
/// Requires AVX-512F/BW/VL + FMA; `h_row`, `d_row`, and `gamma` must have length `>= d_model` (`d_model % 32 == 0`),
/// and `dst_ptr` must be writable for `d_model / 32` blocks at pair or packed stride.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
unsafe fn res_norm_quantize_row_2pass_avx512<const PAIR_STRIDE: bool>(
    h_row: &mut [f32],
    d_row: &[f32],
    gamma: &[f32],
    eps: f32,
    d_model: usize,
    dst_ptr: *mut u8,
) -> f32 {
    // SAFETY: Caller guarantees AVX-512 features, slice lengths `>= d_model`, and writable `dst_ptr` capacity.
    unsafe {
        let hp = h_row.as_mut_ptr();
        let dp = d_row.as_ptr();
        let gp = gamma.as_ptr();
        let n_blocks = d_model / 32;

        let mut sq0 = _mm512_setzero_ps();
        let mut sq1 = _mm512_setzero_ps();
        let mut amax0 = _mm512_setzero_ps();
        let mut amax1 = _mm512_setzero_ps();
        for b in 0..n_blocks {
            let off = b * 32;
            let s0 = _mm512_add_ps(_mm512_loadu_ps(hp.add(off)), _mm512_loadu_ps(dp.add(off)));
            let s1 = _mm512_add_ps(_mm512_loadu_ps(hp.add(off + 16)), _mm512_loadu_ps(dp.add(off + 16)));
            _mm512_storeu_ps(hp.add(off), s0);
            _mm512_storeu_ps(hp.add(off + 16), s1);
            sq0 = _mm512_fmadd_ps(s0, s0, sq0);
            sq1 = _mm512_fmadd_ps(s1, s1, sq1);
            let g0 = _mm512_loadu_ps(gp.add(off));
            let g1 = _mm512_loadu_ps(gp.add(off + 16));
            amax0 = _mm512_max_ps(amax0, _mm512_abs_ps(_mm512_mul_ps(s0, g0)));
            amax1 = _mm512_max_ps(amax1, _mm512_abs_ps(_mm512_mul_ps(s1, g1)));
        }

        let sum_sq = hsum512_ps_avx512f(_mm512_add_ps(sq0, sq1));
        let amax_xg = hmax512_ps_avx512f(_mm512_max_ps(amax0, amax1));
        if !sum_sq.is_finite() || !amax_xg.is_finite() {
            return norm_quantize_row_f64_fallback(h_row, gamma, eps, d_model, dst_ptr, PAIR_STRIDE);
        }
        if amax_xg == 0.0 {
            fill_zero_unified_row_avx512(n_blocks, dst_ptr, PAIR_STRIDE);
            return 0.0;
        }
        let rms_arg = sum_sq / (d_model as f32) + eps;
        if rms_arg <= 0.0 || !rms_arg.is_finite() {
            fill_zero_unified_row_avx512(n_blocks, dst_ptr, PAIR_STRIDE);
            return 0.0;
        }
        let inv_rms = 1.0f32 / rms_arg.sqrt();
        let inv_scale = 127.0f32 / amax_xg;
        if !inv_rms.is_finite() || !inv_scale.is_finite() {
            return norm_quantize_row_f64_fallback(h_row, gamma, eps, d_model, dst_ptr, PAIR_STRIDE);
        }

        quantize_xg_pass2_avx512::<PAIR_STRIDE>(hp, gp, n_blocks, inv_scale, dst_ptr);
        inv_rms * (amax_xg / 127.0f32)
    }
}

/// # Safety
///
/// Requires AVX-512F/BW/VL + FMA; `x_row`, `gamma`, and `tmp` must have length `>= d_model` (`d_model % 128 == 0`
/// when `apply_fwht`), and `dst_ptr` must be writable for `d_model / 32` blocks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
unsafe fn norm_fwht_quantize_row_avx512(
    x_row: &[f32],
    gamma: &[f32],
    eps: f32,
    apply_fwht: bool,
    d_model: usize,
    tmp: &mut [f32],
    dst_ptr: *mut u8,
    pair_stride_blocks: bool,
) -> f32 {
    // SAFETY: Caller guarantees AVX-512 features, slice lengths `>= d_model`, and writable `dst_ptr` capacity.
    unsafe {
        if !apply_fwht {
            return if pair_stride_blocks {
                norm_quantize_row_2pass_avx512::<true>(x_row, gamma, eps, d_model, dst_ptr)
            } else {
                norm_quantize_row_2pass_avx512::<false>(x_row, gamma, eps, d_model, dst_ptr)
            };
        }
        let sum_sq = sum_sq_avx512_fma(x_row);
        let rms_arg = (sum_sq / (d_model as f32)) + eps;
        let inv_rms = if rms_arg > 0.0 { 1.0 / rms_arg.sqrt() } else { 0.0 };
        let v_inv_rms = _mm512_set1_ps(inv_rms);
        let xp = x_row.as_ptr();
        let gp = gamma.as_ptr();
        let tp = tmp.as_mut_ptr();
        let mut v_amax = _mm512_setzero_ps();

        for c in 0..(d_model / 128) {
            let off = c * 128;
            let mut v = [
                _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(off)), v_inv_rms), _mm512_loadu_ps(gp.add(off))),
                _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(off + 16)), v_inv_rms), _mm512_loadu_ps(gp.add(off + 16))),
                _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(off + 32)), v_inv_rms), _mm512_loadu_ps(gp.add(off + 32))),
                _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(off + 48)), v_inv_rms), _mm512_loadu_ps(gp.add(off + 48))),
                _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(off + 64)), v_inv_rms), _mm512_loadu_ps(gp.add(off + 64))),
                _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(off + 80)), v_inv_rms), _mm512_loadu_ps(gp.add(off + 80))),
                _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(off + 96)), v_inv_rms), _mm512_loadu_ps(gp.add(off + 96))),
                _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(off + 112)), v_inv_rms), _mm512_loadu_ps(gp.add(off + 112))),
            ];
            fwht_128_vecs_avx512(&mut v);
            for (i, &vi) in v.iter().enumerate() {
                v_amax = _mm512_max_ps(v_amax, _mm512_abs_ps(vi));
                _mm512_storeu_ps(tp.add(off + i * 16), vi);
            }
        }

        let amax = hmax512_ps_avx512f(v_amax);
        if pair_stride_blocks {
            quantize_f32_row_to_unified_avx512::<true>(tmp, d_model, amax, dst_ptr)
        } else {
            quantize_f32_row_to_unified_avx512::<false>(tmp, d_model, amax, dst_ptr)
        }
    }
}

/// # Safety
///
/// Requires AVX-512F/BW/VL + FMA; `h_row`, `d_row`, `gamma`, and `tmp` must have length `>= d_model`
/// (`d_model % 128 == 0` when `apply_fwht`), and `dst_ptr` must be writable for `d_model / 32` blocks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
unsafe fn res_norm_fwht_quantize_row_avx512(
    h_row: &mut [f32],
    d_row: &[f32],
    gamma: &[f32],
    eps: f32,
    apply_fwht: bool,
    d_model: usize,
    tmp: &mut [f32],
    dst_ptr: *mut u8,
    pair_stride_blocks: bool,
) -> f32 {
    // SAFETY: Caller guarantees AVX-512 features, slice lengths `>= d_model`, and writable `dst_ptr` capacity.
    unsafe {
        if !apply_fwht {
            return if pair_stride_blocks {
                res_norm_quantize_row_2pass_avx512::<true>(h_row, d_row, gamma, eps, d_model, dst_ptr)
            } else {
                res_norm_quantize_row_2pass_avx512::<false>(h_row, d_row, gamma, eps, d_model, dst_ptr)
            };
        }
        let sum_sq = residual_add_sum_sq_avx512(h_row, d_row);
        let rms_arg = (sum_sq / (d_model as f32)) + eps;
        let inv_rms = if rms_arg > 0.0 { 1.0 / rms_arg.sqrt() } else { 0.0 };
        let v_inv_rms = _mm512_set1_ps(inv_rms);
        let hp = h_row.as_ptr();
        let gp = gamma.as_ptr();
        let tp = tmp.as_mut_ptr();
        let mut v_amax = _mm512_setzero_ps();

        for c in 0..(d_model / 128) {
            let off = c * 128;
            let mut v = [
                _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(hp.add(off)), v_inv_rms), _mm512_loadu_ps(gp.add(off))),
                _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(hp.add(off + 16)), v_inv_rms), _mm512_loadu_ps(gp.add(off + 16))),
                _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(hp.add(off + 32)), v_inv_rms), _mm512_loadu_ps(gp.add(off + 32))),
                _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(hp.add(off + 48)), v_inv_rms), _mm512_loadu_ps(gp.add(off + 48))),
                _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(hp.add(off + 64)), v_inv_rms), _mm512_loadu_ps(gp.add(off + 64))),
                _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(hp.add(off + 80)), v_inv_rms), _mm512_loadu_ps(gp.add(off + 80))),
                _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(hp.add(off + 96)), v_inv_rms), _mm512_loadu_ps(gp.add(off + 96))),
                _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(hp.add(off + 112)), v_inv_rms), _mm512_loadu_ps(gp.add(off + 112))),
            ];
            fwht_128_vecs_avx512(&mut v);
            for (i, &vi) in v.iter().enumerate() {
                v_amax = _mm512_max_ps(v_amax, _mm512_abs_ps(vi));
                _mm512_storeu_ps(tp.add(off + i * 16), vi);
            }
        }

        let amax = hmax512_ps_avx512f(v_amax);
        if pair_stride_blocks {
            quantize_f32_row_to_unified_avx512::<true>(tmp, d_model, amax, dst_ptr)
        } else {
            quantize_f32_row_to_unified_avx512::<false>(tmp, d_model, amax, dst_ptr)
        }
    }
}

/// # Safety
///
/// Requires AVX-512F/BW/VL + FMA; `src_row` and `tmp` must have length `>= in_dim` (`in_dim % 128 == 0`
/// when `apply_fwht`), and `dst_ptr` must be writable for `in_dim / 32` blocks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
unsafe fn fwht_quantize_row_avx512(
    src_row: &[f32],
    apply_fwht: bool,
    in_dim: usize,
    tmp: &mut [f32],
    dst_ptr: *mut u8,
    pair_stride_blocks: bool,
) -> f32 {
    // SAFETY: Caller guarantees AVX-512 features, slice lengths `>= in_dim`, and writable `dst_ptr` capacity.
    unsafe {
        let sp = src_row.as_ptr();
        let tp = tmp.as_mut_ptr();
        let mut v_amax = _mm512_setzero_ps();

        if apply_fwht {
            for c in 0..(in_dim / 128) {
                let off = c * 128;
                let mut v = [
                    _mm512_loadu_ps(sp.add(off)),
                    _mm512_loadu_ps(sp.add(off + 16)),
                    _mm512_loadu_ps(sp.add(off + 32)),
                    _mm512_loadu_ps(sp.add(off + 48)),
                    _mm512_loadu_ps(sp.add(off + 64)),
                    _mm512_loadu_ps(sp.add(off + 80)),
                    _mm512_loadu_ps(sp.add(off + 96)),
                    _mm512_loadu_ps(sp.add(off + 112)),
                ];
                fwht_128_vecs_avx512(&mut v);
                for (i, &vi) in v.iter().enumerate() {
                    v_amax = _mm512_max_ps(v_amax, _mm512_abs_ps(vi));
                    _mm512_storeu_ps(tp.add(off + i * 16), vi);
                }
            }
            let amax = hmax512_ps_avx512f(v_amax);
            if pair_stride_blocks {
                quantize_f32_row_to_unified_avx512::<true>(tmp, in_dim, amax, dst_ptr)
            } else {
                quantize_f32_row_to_unified_avx512::<false>(tmp, in_dim, amax, dst_ptr)
            }
        } else {
            for b in 0..(in_dim / 32) {
                let off = b * 32;
                let v0 = _mm512_loadu_ps(sp.add(off));
                let v1 = _mm512_loadu_ps(sp.add(off + 16));
                v_amax = _mm512_max_ps(v_amax, _mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1)));
            }
            let amax = hmax512_ps_avx512f(v_amax);
            if pair_stride_blocks {
                quantize_f32_row_to_unified_avx512::<true>(src_row, in_dim, amax, dst_ptr)
            } else {
                quantize_f32_row_to_unified_avx512::<false>(src_row, in_dim, amax, dst_ptr)
            }
        }
    }
}

/// # Safety
///
/// Requires AVX2 + FMA; `src.len() >= in_dim` and `dst_q.len() >= in_dim` with `in_dim % 32 == 0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn quantize_f32_row_to_unified_avx2_impl<const U8_BIAS: bool>(
    src: &[f32],
    in_dim: usize,
    dst_q: &mut [u8],
) -> f32 {
    // SAFETY: Caller guarantees AVX2 + FMA and slice lengths `>= in_dim` (`in_dim % 32 == 0`).
    unsafe {
        let sign_mask = _mm256_set1_ps(-0.0);
        let mut v_max = _mm256_setzero_ps();
        let sp = src.as_ptr();
        let mut i = 0usize;
        while i + 8 <= in_dim {
            let v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(sp.add(i)));
            v_max = _mm256_max_ps(v_max, v);
            i += 8;
        }
        let lo = _mm256_castps256_ps128(v_max);
        let hi = _mm256_extractf128_ps(v_max, 1);
        let m128 = _mm_max_ps(lo, hi);
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let mut amax = _mm_cvtss_f32(_mm_max_ss(m64, _mm_shuffle_ps::<1>(m64, m64)));
        while i < in_dim {
            amax = amax.max(src[i].abs());
            i += 1;
        }
        if amax == 0.0 {
            let fill = if U8_BIAS { 0x80u8 } else { 0x00u8 };
            dst_q[..in_dim].fill(fill);
            return 0.0;
        }
        let inv_dx = 127.0 / amax;
        if !amax.is_finite() || !inv_dx.is_finite() {
            // SAFETY: `src.len() >= in_dim`, `dst_q.len() >= in_dim`, `in_dim % 32 == 0`.
            return quantize_f32_row_to_unified_f64_fallback_impl::<U8_BIAS>(
                src,
                in_dim,
                dst_q.as_mut_ptr(),
                false,
            );
        }
        let dx = amax / 127.0;
        let vid = _mm256_set1_ps(inv_dx);
        let bias80 = _mm_set1_epi8(-128i8);
        let dp = dst_q.as_mut_ptr();
        let n_blocks = in_dim / 32;
        for b in 0..n_blocks {
            let off = b * 32;
            let r0 = _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(sp.add(off)), vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            let r1 = _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(sp.add(off + 8)), vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            let r2 = _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(sp.add(off + 16)), vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            let r3 = _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(sp.add(off + 24)), vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            let i0 = _mm256_cvtps_epi32(r0);
            let i1 = _mm256_cvtps_epi32(r1);
            let i2 = _mm256_cvtps_epi32(r2);
            let i3 = _mm256_cvtps_epi32(r3);
            let p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            let p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            let p2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
            let p3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
            let mut q01 = _mm_packs_epi16(p0, p1);
            let mut q23 = _mm_packs_epi16(p2, p3);
            if U8_BIAS {
                q01 = _mm_xor_si128(q01, bias80);
                q23 = _mm_xor_si128(q23, bias80);
            }
            _mm_storeu_si128(dp.add(off) as *mut __m128i, q01);
            _mm_storeu_si128(dp.add(off + 16) as *mut __m128i, q23);
        }
        dx
    }
}

/// # Safety
///
/// Requires AVX2 + FMA; `src.len() >= in_dim` and `dst_q.len() >= in_dim` with `in_dim % 32 == 0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn quantize_f32_row_to_unified_avx2(
    src: &[f32],
    in_dim: usize,
    dst_q: &mut [u8],
    u8_bias: bool,
) -> f32 {
    // SAFETY: Caller guarantees AVX2 + FMA and slice lengths `>= in_dim` (`in_dim % 32 == 0`).
    unsafe {
        if u8_bias {
            quantize_f32_row_to_unified_avx2_impl::<true>(src, in_dim, dst_q)
        } else {
            quantize_f32_row_to_unified_avx2_impl::<false>(src, in_dim, dst_q)
        }
    }
}

#[inline]
pub(super) fn quantize_f32_row_to_unified_scalar(src: &[f32], dst_q: &mut [u8], u8_bias: bool) -> f32 {
    let mut amax = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let bias_mask: u8 = if u8_bias { 0x80 } else { 0x00 };
    if amax == 0.0 {
        dst_q.fill(bias_mask);
        return 0.0;
    }
    let inv_dx = 127.0 / amax;
    if !amax.is_finite() || !inv_dx.is_finite() {
        let d_model = src.len().min(dst_q.len());
        if u8_bias {
            // SAFETY: `d_model <= src.len().min(dst_q.len())`, `d_model % 32 == 0` for unified rows/groups.
            return unsafe {
                quantize_f32_row_to_unified_f64_fallback_impl::<true>(src, d_model, dst_q.as_mut_ptr(), false)
            };
        } else {
            // SAFETY: `d_model <= src.len().min(dst_q.len())`, `d_model % 32 == 0` for unified rows/groups.
            return unsafe {
                quantize_f32_row_to_unified_f64_fallback_impl::<false>(src, d_model, dst_q.as_mut_ptr(), false)
            };
        }
    }
    let dx = amax / 127.0;
    for (&v, dst) in src.iter().zip(dst_q.iter_mut()) {
        let q = (v * inv_dx).round().clamp(-127.0, 127.0) as i8;
        *dst = (q as u8) ^ bias_mask;
    }
    dx
}

/// Fused Pre-Attention RMSNorm + optional `FWHT-128` + per-row quantize directly into `UnifiedActScratch`
/// (`0` writes to `normed`). Uses `UnifiedU8PairBlock` when `seq_len >= 8 && unified_pair_supported()`,
/// else contiguous token-major `q_bytes + row_scales`.
pub fn fused_rmsnorm_fwht128_quantize_unified_row(
    hidden: &[f32],
    gamma: &[f32],
    eps: f32,
    apply_fwht: bool,
    scratch: &mut UnifiedActScratch,
    seq_len: usize,
    d_model: usize,
    num_threads: usize,
) -> Result<(), GeruError> {
    if seq_len == 0 || d_model == 0 {
        return Ok(());
    }
    if d_model % 32 != 0 || (apply_fwht && d_model % 128 != 0) {
        return Err(GeruError::Custom(format!(
            "fused_rmsnorm_fwht128_quantize_unified_row: invalid d_model={d_model} (fwht={apply_fwht})"
        )));
    }
    let h_needed = seq_len
        .checked_mul(d_model)
        .ok_or_else(|| GeruError::Custom("fused_rmsnorm_fwht128_quantize_unified_row: size overflow".into()))?;
    if hidden.len() < h_needed || gamma.len() < d_model {
        return Err(GeruError::Custom("fused_rmsnorm_fwht128_quantize_unified_row: slice too short".into()));
    }

    let use_pair = seq_len >= 8 && unified_pair_supported();
    let u8_bias = if use_pair { true } else { unified_vnni_u8_mode() };
    let n_blocks = d_model / 32;
    let padded_len = if use_pair {
        scratch.ensure_row_pairs(seq_len, d_model)
    } else {
        scratch.ensure_row_tokens(seq_len, d_model);
        seq_len
    };

    let h_addr = hidden.as_ptr() as usize;
    let g_addr = gamma.as_ptr() as usize;
    let pairs_addr = scratch.u8_pairs.as_mut_ptr() as usize;
    let q_addr = scratch.q_bytes.as_mut_ptr() as usize;
    let scales_addr = scratch.row_scales.as_mut_ptr() as usize;

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = has_avx512vnni_vl() && has_fma();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = !use_avx512 && has_avx2() && has_fma();
    let norm_isa = super::fused_norm::RmsnormIsa::detect();
    let op = move |r0: usize, r1: usize| {
        let hp = h_addr as *const f32;
        // SAFETY: `g_addr` comes from `gamma[..d_model]`, immutable for the parallel call.
        let g = unsafe { std::slice::from_raw_parts(g_addr as *const f32, d_model) };
        let sp = scales_addr as *mut f32;
        let run_rows = |tmp: &mut [f32]| {
            if use_pair {
                for r in r0..r1 {
                    // SAFETY: `r < seq_len` and `hidden.len() >= seq_len * d_model`.
                    let x_row = unsafe { std::slice::from_raw_parts(hp.add(r * d_model), d_model) };
                    let pair_ptr = (pairs_addr as *mut UnifiedU8PairBlock).wrapping_add((r / 2) * n_blocks);
                    // SAFETY: `(pairs_addr)` spans `padded_len / 2 * n_blocks` `UnifiedU8PairBlock`s (64B each); `r % 2 * 32` stays within the block.
                    let dst_ptr = unsafe { (pair_ptr as *mut u8).add((r % 2) * 32) };
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: `use_pair` guarantees `has_avx512vnni_vl() && has_fma()`.
                    let dx = unsafe { norm_fwht_quantize_row_avx512(x_row, g, eps, apply_fwht, d_model, tmp, dst_ptr, true) };
                    #[cfg(not(target_arch = "x86_64"))]
                    let dx = { let _ = (x_row, dst_ptr); 0.0 };
                    // SAFETY: Row `r` is exclusively owned by this worker range `r0..r1`.
                    unsafe { *sp.add(r) = dx };
                }
            } else {
                #[cfg(target_arch = "x86_64")]
                if use_avx512 {
                    for r in r0..r1 {
                        // SAFETY: `r < seq_len` and `hidden.len() >= seq_len * d_model`.
                        let x_row = unsafe { std::slice::from_raw_parts(hp.add(r * d_model), d_model) };
                        // SAFETY: Row `r` in `q_bytes` is disjointly owned by `r0..r1` within `seq_len * d_model`.
                        let dst_q = unsafe { std::slice::from_raw_parts_mut((q_addr as *mut u8).add(r * d_model), d_model) };
                        // SAFETY: AVX-512VNNI+FMA checked above.
                        let dx = unsafe { norm_fwht_quantize_row_avx512(x_row, g, eps, apply_fwht, d_model, tmp, dst_q.as_mut_ptr(), false) };
                        // SAFETY: Row `r` scale slot is disjointly owned by `r0..r1`.
                        unsafe { *sp.add(r) = dx };
                    }
                    return;
                } else if use_avx2 {
                    for r in r0..r1 {
                        // SAFETY: `r < seq_len` and `hidden.len() >= seq_len * d_model`.
                        let x_row = unsafe { std::slice::from_raw_parts(hp.add(r * d_model), d_model) };
                        // SAFETY: Row `r` in `q_bytes` is disjointly owned by `r0..r1` within `seq_len * d_model`.
                        let dst_q = unsafe { std::slice::from_raw_parts_mut((q_addr as *mut u8).add(r * d_model), d_model) };
                        super::fused_norm::fused_rmsnorm_with_isa(
                            x_row,
                            g,
                            eps,
                            tmp,
                            norm_isa,
                        );
                        if apply_fwht {
                            for b in 0..(d_model / 128) {
                                // SAFETY: `use_avx2` ensures AVX2+FMA and `tmp.len() >= d_model`.
                                unsafe { fwht_128_block_avx2(tmp.as_mut_ptr().add(b * 128)) };
                            }
                        }
                        // SAFETY: `use_avx2` ensures AVX2+FMA and `tmp`/`dst_q` have length `>= d_model`.
                        let dx = unsafe { quantize_f32_row_to_unified_avx2(tmp, d_model, dst_q, u8_bias) };
                        // SAFETY: Row `r` scale slot is disjointly owned by `r0..r1`.
                        unsafe { *sp.add(r) = dx };
                    }
                    return;
                }
                for r in r0..r1 {
                    // SAFETY: `r < seq_len` and `hidden.len() >= seq_len * d_model`.
                    let x_row = unsafe { std::slice::from_raw_parts(hp.add(r * d_model), d_model) };
                    // SAFETY: Row `r` in `q_bytes` is disjointly owned by `r0..r1` within `seq_len * d_model`.
                    let dst_q = unsafe { std::slice::from_raw_parts_mut((q_addr as *mut u8).add(r * d_model), d_model) };
                    super::fused_norm::fused_rmsnorm_with_isa(
                        x_row,
                        g,
                        eps,
                        tmp,
                        super::fused_norm::RmsnormIsa::Scalar,
                    );
                    if apply_fwht {
                        fwht_128_f32_rows_in_place_parallel(tmp, d_model, 1);
                    }
                    let dx = quantize_f32_row_to_unified_scalar(tmp, dst_q, u8_bias);
                    // SAFETY: Row `r` scale slot is disjointly owned by `r0..r1`.
                    unsafe { *sp.add(r) = dx };
                }
            }
        };
        #[cfg(target_arch = "x86_64")]
        let need_tmp = apply_fwht || (!use_pair && !use_avx512);
        #[cfg(not(target_arch = "x86_64"))]
        let need_tmp = true;
        if need_tmp {
            with_fwht_row_tmp(d_model, |tmp| run_rows(tmp));
        } else {
            run_rows(&mut []);
        }
    };
    if use_pair {
        parallel_even_row_ranges(&op, seq_len, num_threads)?;
    } else {
        parallel_row_ranges(&op, seq_len, num_threads)?;
    }

    if use_pair {
        if seq_len % 2 == 1 {
            let pair_base = (seq_len / 2) * n_blocks;
            for b in 0..n_blocks {
                scratch.u8_pairs[pair_base + b].u_pair[32..64].fill(0x80u8);
            }
        }
        let real_pairs = (seq_len + 1) / 2;
        let padded_pairs = padded_len / 2;
        for p in real_pairs..padded_pairs {
            let base = p * n_blocks;
            for b in 0..n_blocks {
                scratch.u8_pairs[base + b] = UnifiedU8PairBlock::default();
            }
        }
        for r in seq_len..padded_len {
            scratch.row_scales[r] = 0.0f32;
        }
    }
    Ok(())
}

/// Fused optional `FWHT-128` + per-row quantize for `W_o` on read-only `attn_out` into `UnifiedActScratch`.
pub fn fused_fwht128_quantize_unified_row(
    src: &[f32],
    apply_fwht: bool,
    scratch: &mut UnifiedActScratch,
    seq_len: usize,
    in_dim: usize,
    num_threads: usize,
) -> Result<(), GeruError> {
    if seq_len == 0 || in_dim == 0 {
        return Ok(());
    }
    if in_dim % 32 != 0 || (apply_fwht && in_dim % 128 != 0) {
        return Err(GeruError::Custom(format!(
            "fused_fwht128_quantize_unified_row: invalid in_dim={in_dim} (fwht={apply_fwht})"
        )));
    }
    let src_needed = seq_len
        .checked_mul(in_dim)
        .ok_or_else(|| GeruError::Custom("fused_fwht128_quantize_unified_row: size overflow".into()))?;
    if src.len() < src_needed {
        return Err(GeruError::Custom("fused_fwht128_quantize_unified_row: src too short".into()));
    }

    let use_pair = seq_len >= 8 && unified_pair_supported();
    let u8_bias = if use_pair { true } else { unified_vnni_u8_mode() };
    let n_blocks = in_dim / 32;
    let padded_len = if use_pair {
        scratch.ensure_row_pairs(seq_len, in_dim)
    } else {
        scratch.ensure_row_tokens(seq_len, in_dim);
        seq_len
    };

    let s_addr = src.as_ptr() as usize;
    let pairs_addr = scratch.u8_pairs.as_mut_ptr() as usize;
    let q_addr = scratch.q_bytes.as_mut_ptr() as usize;
    let scales_addr = scratch.row_scales.as_mut_ptr() as usize;

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = has_avx512vnni_vl() && has_fma();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = !use_avx512 && has_avx2() && has_fma();
    let op = move |r0: usize, r1: usize| {
        let sp_base = s_addr as *const f32;
        let sc_ptr = scales_addr as *mut f32;
        let run_rows = |tmp: &mut [f32]| {
            if use_pair {
                for r in r0..r1 {
                    // SAFETY: `r < seq_len` and `src.len() >= seq_len * in_dim`.
                    let src_row = unsafe { std::slice::from_raw_parts(sp_base.add(r * in_dim), in_dim) };
                    let pair_ptr = (pairs_addr as *mut UnifiedU8PairBlock).wrapping_add((r / 2) * n_blocks);
                    // SAFETY: `pairs_addr` covers `padded_len / 2 * n_blocks` blocks; `(r % 2) * 32` is within the block.
                    let dst_ptr = unsafe { (pair_ptr as *mut u8).add((r % 2) * 32) };
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: `use_pair` ensures AVX-512VNNI+FMA and slice/pointer bounds across `in_dim`.
                    let dx = unsafe { fwht_quantize_row_avx512(src_row, apply_fwht, in_dim, tmp, dst_ptr, true) };
                    #[cfg(not(target_arch = "x86_64"))]
                    let dx = { let _ = (src_row, dst_ptr); 0.0 };
                    // SAFETY: Row `r` scale slot is disjointly owned by `r0..r1`.
                    unsafe { *sc_ptr.add(r) = dx };
                }
            } else {
                #[cfg(target_arch = "x86_64")]
                if use_avx512 {
                    for r in r0..r1 {
                        // SAFETY: `r < seq_len` and `src.len() >= seq_len * in_dim`.
                        let src_row = unsafe { std::slice::from_raw_parts(sp_base.add(r * in_dim), in_dim) };
                        // SAFETY: Row `r` in `q_bytes` is disjointly owned by `r0..r1` within `seq_len * in_dim`.
                        let dst_q = unsafe { std::slice::from_raw_parts_mut((q_addr as *mut u8).add(r * in_dim), in_dim) };
                        // SAFETY: `use_avx512` ensures AVX-512VNNI+FMA and slice/pointer bounds across `in_dim`.
                        let dx = unsafe { fwht_quantize_row_avx512(src_row, apply_fwht, in_dim, tmp, dst_q.as_mut_ptr(), false) };
                        // SAFETY: Row `r` scale slot is disjointly owned by `r0..r1`.
                        unsafe { *sc_ptr.add(r) = dx };
                    }
                    return;
                } else if use_avx2 {
                    for r in r0..r1 {
                        // SAFETY: `r < seq_len` and `src.len() >= seq_len * in_dim`.
                        let src_row = unsafe { std::slice::from_raw_parts(sp_base.add(r * in_dim), in_dim) };
                        // SAFETY: Row `r` in `q_bytes` is disjointly owned by `r0..r1` within `seq_len * in_dim`.
                        let dst_q = unsafe { std::slice::from_raw_parts_mut((q_addr as *mut u8).add(r * in_dim), in_dim) };
                        let dx = if apply_fwht {
                            tmp.copy_from_slice(src_row);
                            for b in 0..(in_dim / 128) {
                                // SAFETY: `use_avx2` ensures AVX2+FMA and `tmp.len() >= in_dim`.
                                unsafe { fwht_128_block_avx2(tmp.as_mut_ptr().add(b * 128)) };
                            }
                            // SAFETY: `use_avx2` ensures AVX2+FMA and `tmp`/`dst_q` have length `>= in_dim`.
                            unsafe { quantize_f32_row_to_unified_avx2(tmp, in_dim, dst_q, u8_bias) }
                        } else {
                            // SAFETY: `use_avx2` ensures AVX2+FMA and `src_row`/`dst_q` have length `>= in_dim`.
                            unsafe { quantize_f32_row_to_unified_avx2(src_row, in_dim, dst_q, u8_bias) }
                        };
                        // SAFETY: Row `r` scale slot is disjointly owned by `r0..r1`.
                        unsafe { *sc_ptr.add(r) = dx };
                    }
                    return;
                }
                for r in r0..r1 {
                    // SAFETY: `r < seq_len` and `src.len() >= seq_len * in_dim`.
                    let src_row = unsafe { std::slice::from_raw_parts(sp_base.add(r * in_dim), in_dim) };
                    // SAFETY: Row `r` in `q_bytes` is disjointly owned by `r0..r1` within `seq_len * in_dim`.
                    let dst_q = unsafe { std::slice::from_raw_parts_mut((q_addr as *mut u8).add(r * in_dim), in_dim) };
                    let dx = if apply_fwht {
                        tmp.copy_from_slice(src_row);
                        fwht_128_f32_rows_in_place_parallel(tmp, in_dim, 1);
                        quantize_f32_row_to_unified_scalar(tmp, dst_q, u8_bias)
                    } else {
                        quantize_f32_row_to_unified_scalar(src_row, dst_q, u8_bias)
                    };
                    // SAFETY: Row `r` scale slot is disjointly owned by `r0..r1`.
                    unsafe { *sc_ptr.add(r) = dx };
                }
            }
        };
        if apply_fwht {
            with_fwht_row_tmp(in_dim, |tmp| run_rows(tmp));
        } else {
            run_rows(&mut []);
        }
    };
    if use_pair {
        parallel_even_row_ranges(&op, seq_len, num_threads)?;
    } else {
        parallel_row_ranges(&op, seq_len, num_threads)?;
    }

    if use_pair {
        if seq_len % 2 == 1 {
            let pair_base = (seq_len / 2) * n_blocks;
            for b in 0..n_blocks {
                scratch.u8_pairs[pair_base + b].u_pair[32..64].fill(0x80u8);
            }
        }
        let real_pairs = (seq_len + 1) / 2;
        let padded_pairs = padded_len / 2;
        for p in real_pairs..padded_pairs {
            let base = p * n_blocks;
            for b in 0..n_blocks {
                scratch.u8_pairs[base + b] = UnifiedU8PairBlock::default();
            }
        }
        for r in seq_len..padded_len {
            scratch.row_scales[r] = 0.0f32;
        }
    }
    Ok(())
}

/// Fused in-place Residual Add (`hidden += delta`) + Pre-FFN RMSNorm + optional `FWHT-128` + per-row quantize
/// directly into `UnifiedActScratch` (`0` writes to `normed`).
pub fn fused_residual_add_rmsnorm_fwht128_quantize_unified_row(
    hidden: &mut [f32],
    delta: &[f32],
    gamma: &[f32],
    eps: f32,
    apply_fwht: bool,
    scratch: &mut UnifiedActScratch,
    seq_len: usize,
    d_model: usize,
    num_threads: usize,
) -> Result<(), GeruError> {
    if seq_len == 0 || d_model == 0 {
        return Ok(());
    }
    if d_model % 32 != 0 || (apply_fwht && d_model % 128 != 0) {
        return Err(GeruError::Custom(format!(
            "fused_residual_add_rmsnorm_fwht128_quantize_unified_row: invalid d_model={d_model} (fwht={apply_fwht})"
        )));
    }
    let h_needed = seq_len
        .checked_mul(d_model)
        .ok_or_else(|| GeruError::Custom("fused_residual_add_rmsnorm_fwht128_quantize_unified_row: size overflow".into()))?;
    if hidden.len() < h_needed || delta.len() < h_needed || gamma.len() < d_model {
        return Err(GeruError::Custom("fused_residual_add_rmsnorm_fwht128_quantize_unified_row: slice too short".into()));
    }

    let use_pair = seq_len >= 8 && unified_pair_supported();
    let u8_bias = if use_pair { true } else { unified_vnni_u8_mode() };
    let n_blocks = d_model / 32;
    let padded_len = if use_pair {
        scratch.ensure_row_pairs(seq_len, d_model)
    } else {
        scratch.ensure_row_tokens(seq_len, d_model);
        seq_len
    };

    let h_addr = hidden.as_mut_ptr() as usize;
    let d_addr = delta.as_ptr() as usize;
    let g_addr = gamma.as_ptr() as usize;
    let pairs_addr = scratch.u8_pairs.as_mut_ptr() as usize;
    let q_addr = scratch.q_bytes.as_mut_ptr() as usize;
    let scales_addr = scratch.row_scales.as_mut_ptr() as usize;

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = has_avx512vnni_vl() && has_fma();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = !use_avx512 && has_avx2() && has_fma();
    let res_norm_isa = super::fused_norm::ResidualRmsnormIsa::detect();
    let op = move |r0: usize, r1: usize| {
        let hp = h_addr as *mut f32;
        let dp = d_addr as *const f32;
        // SAFETY: `g_addr` comes from `gamma[..d_model]`, immutable for the parallel call.
        let g = unsafe { std::slice::from_raw_parts(g_addr as *const f32, d_model) };
        let sp = scales_addr as *mut f32;
        let run_rows = |tmp: &mut [f32]| {
            if use_pair {
                for r in r0..r1 {
                    // SAFETY: Row `r` in `hidden` is disjointly owned by `r0..r1` within `seq_len * d_model`.
                    let h_row = unsafe { std::slice::from_raw_parts_mut(hp.add(r * d_model), d_model) };
                    // SAFETY: `r < seq_len` and `delta.len() >= seq_len * d_model`.
                    let d_row = unsafe { std::slice::from_raw_parts(dp.add(r * d_model), d_model) };
                    let pair_ptr = (pairs_addr as *mut UnifiedU8PairBlock).wrapping_add((r / 2) * n_blocks);
                    // SAFETY: `pairs_addr` covers `padded_len / 2 * n_blocks` blocks; `(r % 2) * 32` is within the block.
                    let dst_ptr = unsafe { (pair_ptr as *mut u8).add((r % 2) * 32) };
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: `use_pair` ensures AVX-512VNNI+FMA and slice/pointer bounds across `d_model`.
                    let dx = unsafe { res_norm_fwht_quantize_row_avx512(h_row, d_row, g, eps, apply_fwht, d_model, tmp, dst_ptr, true) };
                    #[cfg(not(target_arch = "x86_64"))]
                    let dx = { let _ = (h_row, d_row, dst_ptr); 0.0 };
                    // SAFETY: Row `r` scale slot is disjointly owned by `r0..r1`.
                    unsafe { *sp.add(r) = dx };
                }
            } else {
                #[cfg(target_arch = "x86_64")]
                if use_avx512 {
                    for r in r0..r1 {
                        // SAFETY: Row `r` in `hidden` is disjointly owned by `r0..r1` within `seq_len * d_model`.
                        let h_row = unsafe { std::slice::from_raw_parts_mut(hp.add(r * d_model), d_model) };
                        // SAFETY: `r < seq_len` and `delta.len() >= seq_len * d_model`.
                        let d_row = unsafe { std::slice::from_raw_parts(dp.add(r * d_model), d_model) };
                        // SAFETY: Row `r` in `q_bytes` is disjointly owned by `r0..r1` within `seq_len * d_model`.
                        let dst_q = unsafe { std::slice::from_raw_parts_mut((q_addr as *mut u8).add(r * d_model), d_model) };
                        // SAFETY: `use_avx512` ensures AVX-512VNNI+FMA and slice/pointer bounds across `d_model`.
                        let dx = unsafe { res_norm_fwht_quantize_row_avx512(h_row, d_row, g, eps, apply_fwht, d_model, tmp, dst_q.as_mut_ptr(), false) };
                        // SAFETY: Row `r` scale slot is disjointly owned by `r0..r1`.
                        unsafe { *sp.add(r) = dx };
                    }
                    return;
                } else if use_avx2 {
                    for r in r0..r1 {
                        // SAFETY: Row `r` in `hidden` is disjointly owned by `r0..r1` within `seq_len * d_model`.
                        let h_row = unsafe { std::slice::from_raw_parts_mut(hp.add(r * d_model), d_model) };
                        // SAFETY: `r < seq_len` and `delta.len() >= seq_len * d_model`.
                        let d_row = unsafe { std::slice::from_raw_parts(dp.add(r * d_model), d_model) };
                        // SAFETY: Row `r` in `q_bytes` is disjointly owned by `r0..r1` within `seq_len * d_model`.
                        let dst_q = unsafe { std::slice::from_raw_parts_mut((q_addr as *mut u8).add(r * d_model), d_model) };
                        super::fused_norm::fused_residual_add_rmsnorm_with_isa(h_row, d_row, g, eps, tmp, res_norm_isa);
                        if apply_fwht {
                            for b in 0..(d_model / 128) {
                                // SAFETY: `use_avx2` ensures AVX2+FMA and `tmp.len() >= d_model`.
                                unsafe { fwht_128_block_avx2(tmp.as_mut_ptr().add(b * 128)) };
                            }
                        }
                        // SAFETY: `use_avx2` ensures AVX2+FMA and `tmp`/`dst_q` have length `>= d_model`.
                        let dx = unsafe { quantize_f32_row_to_unified_avx2(tmp, d_model, dst_q, u8_bias) };
                        // SAFETY: Row `r` scale slot is disjointly owned by `r0..r1`.
                        unsafe { *sp.add(r) = dx };
                    }
                    return;
                }
                for r in r0..r1 {
                    // SAFETY: Row `r` in `hidden` is disjointly owned by `r0..r1` within `seq_len * d_model`.
                    let h_row = unsafe { std::slice::from_raw_parts_mut(hp.add(r * d_model), d_model) };
                    // SAFETY: `r < seq_len` and `delta.len() >= seq_len * d_model`.
                    let d_row = unsafe { std::slice::from_raw_parts(dp.add(r * d_model), d_model) };
                    // SAFETY: Row `r` in `q_bytes` is disjointly owned by `r0..r1` within `seq_len * d_model`.
                    let dst_q = unsafe { std::slice::from_raw_parts_mut((q_addr as *mut u8).add(r * d_model), d_model) };
                    super::fused_norm::fused_residual_add_rmsnorm_with_isa(h_row, d_row, g, eps, tmp, res_norm_isa);
                    if apply_fwht {
                        fwht_128_f32_rows_in_place_parallel(tmp, d_model, 1);
                    }
                    let dx = quantize_f32_row_to_unified_scalar(tmp, dst_q, u8_bias);
                    // SAFETY: Row `r` scale slot is disjointly owned by `r0..r1`.
                    unsafe { *sp.add(r) = dx };
                }
            }
        };
        #[cfg(target_arch = "x86_64")]
        let need_tmp = apply_fwht || (!use_pair && !use_avx512);
        #[cfg(not(target_arch = "x86_64"))]
        let need_tmp = true;
        if need_tmp {
            with_fwht_row_tmp(d_model, |tmp| run_rows(tmp));
        } else {
            run_rows(&mut []);
        }
    };
    if use_pair {
        parallel_even_row_ranges(&op, seq_len, num_threads)?;
    } else {
        parallel_row_ranges(&op, seq_len, num_threads)?;
    }

    if use_pair {
        if seq_len % 2 == 1 {
            let pair_base = (seq_len / 2) * n_blocks;
            for b in 0..n_blocks {
                scratch.u8_pairs[pair_base + b].u_pair[32..64].fill(0x80u8);
            }
        }
        let real_pairs = (seq_len + 1) / 2;
        let padded_pairs = padded_len / 2;
        for p in real_pairs..padded_pairs {
            let base = p * n_blocks;
            for b in 0..n_blocks {
                scratch.u8_pairs[base + b] = UnifiedU8PairBlock::default();
            }
        }
        for r in seq_len..padded_len {
            scratch.row_scales[r] = 0.0f32;
        }
    }
    Ok(())
}

/// Wrapper around [`fused_rmsnorm_fwht128_quantize_unified_row`] supporting optional 2-pass transposed `H_128`.
#[allow(clippy::too_many_arguments)]
pub fn fused_rmsnorm_fwht_quantize_unified_row(
    hidden: &[f32],
    gamma: &[f32],
    eps: f32,
    apply_fwht: bool,
    fwht_2pass: bool,
    scratch: &mut UnifiedActScratch,
    seq_len: usize,
    d_model: usize,
    num_threads: usize,
) -> Result<(), GeruError> {
    if !fwht_2pass {
        return fused_rmsnorm_fwht128_quantize_unified_row(
            hidden, gamma, eps, apply_fwht, scratch, seq_len, d_model, num_threads,
        );
    }
    if seq_len == 0 || d_model == 0 {
        return Ok(());
    }
    let needed = seq_len
        .checked_mul(d_model)
        .ok_or_else(|| GeruError::Custom("fused_rmsnorm_fwht_quantize_unified_row: size overflow".into()))?;
    if hidden.len() < needed {
        return Err(GeruError::DimensionMismatch {
            expected: vec![needed as u64],
            actual: vec![hidden.len() as u64],
            context: "fused_rmsnorm_fwht_quantize_unified_row: hidden too small".to_string(),
        });
    }
    let mut tmp = vec![0.0f32; needed];
    fused_rmsnorm_batch(
        &hidden[..needed],
        gamma,
        eps,
        &mut tmp,
        d_model,
        num_threads,
    )?;
    fwht_128_2pass_f32_rows_in_place_parallel(&mut tmp, d_model, num_threads);
    fused_fwht128_quantize_unified_row(&tmp, false, scratch, seq_len, d_model, num_threads)
}

/// Wrapper around [`fused_fwht128_quantize_unified_row`] supporting optional 2-pass transposed `H_128`.
pub fn fused_fwht_quantize_unified_row(
    src: &[f32],
    apply_fwht: bool,
    fwht_2pass: bool,
    scratch: &mut UnifiedActScratch,
    seq_len: usize,
    in_dim: usize,
    num_threads: usize,
) -> Result<(), GeruError> {
    if !fwht_2pass {
        return fused_fwht128_quantize_unified_row(
            src, apply_fwht, scratch, seq_len, in_dim, num_threads,
        );
    }
    if seq_len == 0 || in_dim == 0 {
        return Ok(());
    }
    let needed = seq_len
        .checked_mul(in_dim)
        .ok_or_else(|| GeruError::Custom("fused_fwht_quantize_unified_row: size overflow".into()))?;
    if src.len() < needed {
        return Err(GeruError::DimensionMismatch {
            expected: vec![needed as u64],
            actual: vec![src.len() as u64],
            context: "fused_fwht_quantize_unified_row: src too small".to_string(),
        });
    }
    let mut tmp = src[..needed].to_vec();
    fwht_128_2pass_f32_rows_in_place_parallel(&mut tmp, in_dim, num_threads);
    fused_fwht128_quantize_unified_row(&tmp, false, scratch, seq_len, in_dim, num_threads)
}

/// Wrapper around [`fused_residual_add_rmsnorm_fwht128_quantize_unified_row`] supporting optional 2-pass transposed `H_128`.
#[allow(clippy::too_many_arguments)]
pub fn fused_residual_add_rmsnorm_fwht_quantize_unified_row(
    hidden: &mut [f32],
    delta: &[f32],
    gamma: &[f32],
    eps: f32,
    apply_fwht: bool,
    fwht_2pass: bool,
    scratch: &mut UnifiedActScratch,
    seq_len: usize,
    d_model: usize,
    num_threads: usize,
) -> Result<(), GeruError> {
    if !fwht_2pass {
        return fused_residual_add_rmsnorm_fwht128_quantize_unified_row(
            hidden, delta, gamma, eps, apply_fwht, scratch, seq_len, d_model, num_threads,
        );
    }
    if seq_len == 0 || d_model == 0 {
        return Ok(());
    }
    let needed = seq_len
        .checked_mul(d_model)
        .ok_or_else(|| GeruError::Custom("fused_residual_add_rmsnorm_fwht_quantize_unified_row: size overflow".into()))?;
    if hidden.len() < needed {
        return Err(GeruError::DimensionMismatch {
            expected: vec![needed as u64],
            actual: vec![hidden.len() as u64],
            context: "fused_residual_add_rmsnorm_fwht_quantize_unified_row: hidden too small".to_string(),
        });
    }
    if delta.len() < needed {
        return Err(GeruError::DimensionMismatch {
            expected: vec![needed as u64],
            actual: vec![delta.len() as u64],
            context: "fused_residual_add_rmsnorm_fwht_quantize_unified_row: delta too small".to_string(),
        });
    }
    let mut tmp = vec![0.0f32; needed];
    fused_residual_add_rmsnorm_batch(
        &mut hidden[..needed],
        &delta[..needed],
        gamma,
        eps,
        &mut tmp,
        d_model,
        num_threads,
    )?;
    fwht_128_2pass_f32_rows_in_place_parallel(&mut tmp, d_model, num_threads);
    fused_fwht128_quantize_unified_row(&tmp, false, scratch, seq_len, d_model, num_threads)
}
