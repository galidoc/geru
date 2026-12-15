// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Fused SwiGLU, GELU, LayerNorm, and fast SIMD exponential kernels.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use crate::error::GeruError;

use super::fused_norm::{MAX_STACK_TASKS};
#[cfg(target_arch = "x86_64")]
use super::isa::{has_avx2, has_avx512bw, has_avx512f, has_avx512vl, has_fma};
use super::quant_q8_1::{BlockQ8_1, BlockQ8_1Pair};
use super::thread_pool::{global_thread_pool};

#[cfg(doc)]
use super::quant_q8_1::quantize_pair_block_q8_1;

/// Fast 8-lane AVX2 `exp(x)` approximation.
///
/// # Safety
///
/// Caller ensures AVX2 and FMA target features are available; operates solely on SIMD register
/// values with no memory access.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn _mm256_exp_ps_fast(x: __m256) -> __m256 {
    let min_x = _mm256_set1_ps(-88.0);
    let max_x = _mm256_set1_ps(87.3);
    let x_clamped = _mm256_max_ps(min_x, _mm256_min_ps(max_x, x));

    // Range reduction: x = k * ln(2) + r
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let k_float = _mm256_round_ps(
        _mm256_mul_ps(x_clamped, log2e),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
    );

    let c1 = _mm256_set1_ps(0.693359375);
    let c2 = _mm256_set1_ps(-0.00021219444);

    let r1 = _mm256_fnmadd_ps(k_float, c1, x_clamped);
    let r = _mm256_fnmadd_ps(k_float, c2, r1);

    // Cephes minimax polynomial degree 5 for e^r on [-ln2/2, ln2/2]
    let p5 = _mm256_set1_ps(1.0 / 120.0);
    let p4 = _mm256_set1_ps(1.0 / 24.0);
    let p3 = _mm256_set1_ps(1.0 / 6.0);
    let p2 = _mm256_set1_ps(0.5);
    let p1 = _mm256_set1_ps(1.0);
    let p0 = _mm256_set1_ps(1.0);

    let mut poly = _mm256_fmadd_ps(p5, r, p4);
    poly = _mm256_fmadd_ps(poly, r, p3);
    poly = _mm256_fmadd_ps(poly, r, p2);
    poly = _mm256_fmadd_ps(poly, r, p1);
    poly = _mm256_fmadd_ps(poly, r, p0);

    let k_int = _mm256_cvtps_epi32(k_float);
    let exp_bias = _mm256_add_epi32(k_int, _mm256_set1_epi32(127));
    let scale = _mm256_castsi256_ps(_mm256_slli_epi32(exp_bias, 23));

    _mm256_mul_ps(poly, scale)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
// SAFETY: Caller MUST have `avx512f` and `fma` target features enabled.
pub(crate) unsafe fn mm512_exp_ps_fast_inline(x: __m512) -> __m512 { unsafe {
    let min_x = _mm512_set1_ps(-88.0);
    let max_x = _mm512_set1_ps(87.3);
    let x_clamped = _mm512_max_ps(min_x, _mm512_min_ps(max_x, x));

    // Range reduction: x = k * ln(2) + r (round-to-nearest-even via vcvtps2dq + vcvtdq2ps)
    let log2e = _mm512_set1_ps(std::f32::consts::LOG2_E);
    let k_int = _mm512_cvtps_epi32(_mm512_mul_ps(x_clamped, log2e));
    let k_float = _mm512_cvtepi32_ps(k_int);

    let c1 = _mm512_set1_ps(0.693359375);
    let c2 = _mm512_set1_ps(-0.00021219444);

    let r1 = _mm512_fnmadd_ps(k_float, c1, x_clamped);
    let r = _mm512_fnmadd_ps(k_float, c2, r1);

    // Cephes minimax polynomial degree 5 for e^r on [-ln2/2, ln2/2]
    let p5 = _mm512_set1_ps(1.0 / 120.0);
    let p4 = _mm512_set1_ps(1.0 / 24.0);
    let p3 = _mm512_set1_ps(1.0 / 6.0);
    let p2 = _mm512_set1_ps(0.5);
    let p1 = _mm512_set1_ps(1.0);
    let p0 = _mm512_set1_ps(1.0);

    let mut poly = _mm512_fmadd_ps(p5, r, p4);
    poly = _mm512_fmadd_ps(poly, r, p3);
    poly = _mm512_fmadd_ps(poly, r, p2);
    poly = _mm512_fmadd_ps(poly, r, p1);
    poly = _mm512_fmadd_ps(poly, r, p0);

    let exp_bias = _mm512_add_epi32(k_int, _mm512_set1_epi32(127));
    let scale = _mm512_castsi512_ps(_mm512_slli_epi32(exp_bias, 23));

    _mm512_mul_ps(poly, scale)
}}

/// Fast 16-lane AVX-512 `exp(x)` approximation (`_mm512_exp_ps_fast`).
///
/// # Safety
///
/// Caller guarantees `avx512f` and `fma` support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
pub unsafe fn _mm512_exp_ps_fast(x: __m512) -> __m512 {
    // SAFETY: Caller guarantees `avx512f` and `fma` CPU features.
    unsafe { mm512_exp_ps_fast_inline(x) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller ensures AVX2 and FMA are available; loads and stores stay within the bounded prefix of gate, up, and out.
unsafe fn fused_swiglu_avx2_fma(gate: &[f32], up: &[f32], out: &mut [f32]) {
    // SAFETY: Upheld by caller contract (`AVX2+FMA`, equal/bounded `gate`/`up`/`out` lengths).
    unsafe {
    let n = gate.len().min(up.len()).min(out.len());
    let mut i = 0;
    let g_ptr = gate.as_ptr();
    let u_ptr = up.as_ptr();
    let o_ptr = out.as_mut_ptr();
    let ones = _mm256_set1_ps(1.0);
    let zeros = _mm256_setzero_ps();

    while i + 8 <= n {
        let g = _mm256_loadu_ps(g_ptr.add(i));
        let u = _mm256_loadu_ps(u_ptr.add(i));

        let neg_g = _mm256_sub_ps(zeros, g);
        let exp_neg_g = _mm256_exp_ps_fast(neg_g);
        let denom = _mm256_add_ps(ones, exp_neg_g);
        let silu_g = _mm256_div_ps(g, denom);

        let res = _mm256_mul_ps(silu_g, u);
        _mm256_storeu_ps(o_ptr.add(i), res);
        i += 8;
    }

    while i < n {
        let g = *g_ptr.add(i);
        let silu_g = g / (1.0 + (-g).exp());
        *o_ptr.add(i) = silu_g * (*u_ptr.add(i));
        i += 1;
    }
}}

/// Fused `SiLU(gate) * up` epilogue for a 16-row tile across `seq_len` tokens (AVX2+FMA).
///
/// # Safety
///
/// Caller ensures AVX2 and FMA target features are available, `gate` and `up` contain at least
/// `seq_len * 16` floats, and `out` points to writable non-overlapping rows at
/// `r_base..r_base + 16` across `seq_len` tokens of stride `out_dim`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn fused_swiglu_16_rows_batch(
    gate: &[f32],
    up: &[f32],
    out: *mut f32,
    out_dim: usize,
    r_base: usize,
    seq_len: usize,
) {
    // SAFETY: Caller guarantees AVX2+FMA, `gate`/`up` cover `seq_len * 16` floats, and `out` is disjointly writable at `r_base..r_base + 16`.
    unsafe {
    let ones = _mm256_set1_ps(1.0);
    let zeros = _mm256_setzero_ps();
    let g_ptr = gate.as_ptr();
    let u_ptr = up.as_ptr();

    for p in 0..seq_len {
        let p16 = p * 16;
        let o_ptr = out.add(p * out_dim + r_base);

        let g0 = _mm256_loadu_ps(g_ptr.add(p16));
        let u0 = _mm256_loadu_ps(u_ptr.add(p16));
        let neg_g0 = _mm256_sub_ps(zeros, g0);
        let exp_neg_g0 = _mm256_exp_ps_fast(neg_g0);
        let denom0 = _mm256_add_ps(ones, exp_neg_g0);
        let silu_g0 = _mm256_div_ps(g0, denom0);
        let res0 = _mm256_mul_ps(silu_g0, u0);
        _mm256_storeu_ps(o_ptr, res0);

        let g1 = _mm256_loadu_ps(g_ptr.add(p16 + 8));
        let u1 = _mm256_loadu_ps(u_ptr.add(p16 + 8));
        let neg_g1 = _mm256_sub_ps(zeros, g1);
        let exp_neg_g1 = _mm256_exp_ps_fast(neg_g1);
        let denom1 = _mm256_add_ps(ones, exp_neg_g1);
        let silu_g1 = _mm256_div_ps(g1, denom1);
        let res1 = _mm256_mul_ps(silu_g1, u1);
        _mm256_storeu_ps(o_ptr.add(8), res1);
    }
}}

/// Gemma-family fused `tanh-GELU(gate) * up` (arch-gated by the caller)
/// epilogue for a 16-row tile -- AVX2 twin of [`fused_swiglu_16_rows_batch`] with
/// `SiLU(g)` replaced by `0.5*g*(1+tanh(0.7978845608028654*g))`.
/// tanh is evaluated as `(e-1)/(e+1)` with `e = exp(2x)`, matching the linear
/// Li* epsilon-band semantics of the shared `exp` helper.
///
/// # Safety
///
/// Caller ensures AVX2 and FMA target features are available, `gate` and `up` contain at least
/// `seq_len * 16` floats, and `out` points to writable non-overlapping rows at
/// `r_base..r_base + 16` across `seq_len` tokens of stride `out_dim`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn fused_glu_tanh_16_rows_batch(
    gate: &[f32],
    up: &[f32],
    out: *mut f32,
    out_dim: usize,
    r_base: usize,
    seq_len: usize,
) {
    // SAFETY: Caller guarantees AVX2+FMA, `gate`/`up` cover `seq_len * 16` floats, and `out` is disjointly writable at `r_base..r_base + 16`.
    unsafe {
    let half = _mm256_set1_ps(0.5);
    let coeff = _mm256_set1_ps(0.7978845608028654);
    let ones = _mm256_set1_ps(1.0);
    let g_ptr = gate.as_ptr();
    let u_ptr = up.as_ptr();

    for p in 0..seq_len {
        let p16 = p * 16;
        let o_ptr = out.add(p * out_dim + r_base);

        let g0 = _mm256_loadu_ps(g_ptr.add(p16));
        let u0 = _mm256_loadu_ps(u_ptr.add(p16));
        // tanh-GELU with cubic: v = A*(x + B*x^3), e = exp(2v), t = (e-1)/(e+1)
        let x2_0 = _mm256_mul_ps(g0, g0);
        let inner0 = _mm256_fmadd_ps(_mm256_mul_ps(g0, x2_0), _mm256_set1_ps(0.044715), g0);
        let v0 = _mm256_mul_ps(coeff, inner0);
        // tanh(v) = (e - 1) / (e + 1), e = exp(2v)
        let e0 = _mm256_exp_ps_fast(_mm256_add_ps(v0, v0));
        let t0 = _mm256_div_ps(_mm256_sub_ps(e0, ones), _mm256_add_ps(e0, ones));
        let act0 = _mm256_mul_ps(half, _mm256_mul_ps(g0, _mm256_add_ps(ones, t0)));
        _mm256_storeu_ps(o_ptr, _mm256_mul_ps(act0, u0));

        let g1 = _mm256_loadu_ps(g_ptr.add(p16 + 8));
        let u1 = _mm256_loadu_ps(u_ptr.add(p16 + 8));
        let x2_1 = _mm256_mul_ps(g1, g1);
        let inner1 = _mm256_fmadd_ps(_mm256_mul_ps(g1, x2_1), _mm256_set1_ps(0.044715), g1);
        let v1 = _mm256_mul_ps(coeff, inner1);
        let e1 = _mm256_exp_ps_fast(_mm256_add_ps(v1, v1));
        let t1 = _mm256_div_ps(_mm256_sub_ps(e1, ones), _mm256_add_ps(e1, ones));
        let act1 = _mm256_mul_ps(half, _mm256_mul_ps(g1, _mm256_add_ps(ones, t1)));
        _mm256_storeu_ps(o_ptr.add(8), _mm256_mul_ps(act1, u1));
    }
}}

/// Scalar fallback twin of [`fused_swiglu_activation`] for the Gemma-family FFN gate:
/// `out[i] = tanh-GELU(gate[i]) * up[i]` (exact libm `tanh`).
pub fn fused_glu_tanh_activation(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = gate.len().min(up.len()).min(out.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && has_fma() && n >= 8 {
            // SAFETY: the dispatch chain above pinned the CPU features required by this variant; `fused_glu_tanh_avx2_fma` bounds `n = gate.len().min(up.len()).min(out.len())`.
            unsafe { fused_glu_tanh_avx2_fma(gate, up, out) };
            return;
        }
    }
    for i in 0..n {
        out[i] = gelu_glu_tanh_exact(gate[i]) * up[i];
    }
}

/// AVX2 body of [`fused_glu_tanh_activation`] (vector-length-generic).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: equal-length caller slices; lane math mirrors `fused_swiglu_avx2_fma` with the tanh-GELU gate activation.
unsafe fn fused_glu_tanh_avx2_fma(gate: &[f32], up: &[f32], out: &mut [f32]) { unsafe {
    let half = _mm256_set1_ps(0.5);
    let coeff = _mm256_set1_ps(0.7978845608028654);
    let ones = _mm256_set1_ps(1.0);
    let g_ptr = gate.as_ptr();
    let u_ptr = up.as_ptr();
    let o_ptr = out.as_mut_ptr();
    let n = gate.len().min(up.len()).min(out.len());
    let mut i = 0usize;
    while i + 8 <= n {
        let g = _mm256_loadu_ps(g_ptr.add(i));
        let u = _mm256_loadu_ps(u_ptr.add(i));
        let x2 = _mm256_mul_ps(g, g);
        let inner = _mm256_fmadd_ps(_mm256_mul_ps(g, x2), _mm256_set1_ps(0.044715), g);
        let v = _mm256_mul_ps(coeff, inner);
        let e = _mm256_exp_ps_fast(_mm256_add_ps(v, v));
        let t = _mm256_div_ps(_mm256_sub_ps(e, ones), _mm256_add_ps(e, ones));
        let act = _mm256_mul_ps(half, _mm256_mul_ps(g, _mm256_add_ps(ones, t)));
        _mm256_storeu_ps(o_ptr.add(i), _mm256_mul_ps(act, u));
        i += 8;
    }
    while i < n {
        *o_ptr.add(i) = gelu_glu_tanh_exact(*g_ptr.add(i)) * *u_ptr.add(i);
        i += 1;
    }
}}

/// Adapted to the compact 40-byte `BlockQ8_1`:
/// computes the 32 `SiLU(gate) * up` outputs for each of `seq_len` tokens in
/// AVX2 registers and quantizes them immediately into
/// `q8_1_out[p * n_blocks_per_tok + tile_idx]` -- the register-fused SwiGLU +
/// `BlockQ8_1` epilogue of stage 1.
///
/// * `gate` / `up`: `[seq_len * 32]` tile slices (`local_gate` / `local_up`).
/// * Quantization rounds with `_mm256_round_ps` (round-to-nearest-even, the
///   same semantics as `quantize_row_q8_1_avx2`) and writes the compact block
///   sum `s = sum(qs)` -- NO `neg_corr` vector; the `-128 * s` correction lives
///   in the GEMM ukernels' horizontal reduction.
/// * `d = amax / 127` over the tile's 32 outputs; `d == 0` blocks keep the
///   `1/d = 0` convention (all-integer zeros).
///
/// AVX-512F+BW+VL+FMA variant of [`fused_swiglu_32_rows_to_q8_1_batch`]: evaluates
/// 32 `SiLU(gate) * up` elements in TWO 512-bit `__m512` vectors (`_mm512_exp_ps_fast` +
/// `_mm512_div_ps`), rounds via single-instruction `_mm512_cvt_roundps_epi32`, and packs
/// 32 `i32`s -> 32 `i8`s via `_mm512_cvtsepi32_epi8`, halving `exp`/`div`/`round` vector ops.
///
/// # Safety
///
/// Caller ensures AVX-512F, AVX-512BW, AVX-512VL, and FMA target features are enabled,
/// `gate` and `up` cover `seq_len * 32` floats, and `q8_1_out` points to at least
/// `seq_len * n_blocks_per_tok` writable `BlockQ8_1` elements (with `tile_idx < n_blocks_per_tok`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
pub unsafe fn fused_swiglu_32_rows_to_q8_1_batch_avx512(
    gate: &[f32],
    up: &[f32],
    q8_1_out: *mut BlockQ8_1,
    n_blocks_per_tok: usize,
    tile_idx: usize,
    seq_len: usize,
) {
    // SAFETY: Caller guarantees `gate`/`up` cover `seq_len * 32` floats, `q8_1_out` covers `seq_len * n_blocks_per_tok` blocks, and AVX-512F+BW+VL+FMA are enabled.
    unsafe {
    let ones = _mm512_set1_ps(1.0);
    let zeros = _mm512_setzero_ps();
    let g_ptr = gate.as_ptr();
    let u_ptr = up.as_ptr();

    for p in 0..seq_len {
        let off = p * 32;

        let g0 = _mm512_loadu_ps(g_ptr.add(off));
        let g1 = _mm512_loadu_ps(g_ptr.add(off + 16));
        let e0 = mm512_exp_ps_fast_inline(_mm512_sub_ps(zeros, g0));
        let e1 = mm512_exp_ps_fast_inline(_mm512_sub_ps(zeros, g1));
        let res0 = _mm512_mul_ps(_mm512_div_ps(g0, _mm512_add_ps(ones, e0)), _mm512_loadu_ps(u_ptr.add(off)));
        let res1 = _mm512_mul_ps(_mm512_div_ps(g1, _mm512_add_ps(ones, e1)), _mm512_loadu_ps(u_ptr.add(off + 16)));

        let max512 = _mm512_max_ps(_mm512_abs_ps(res0), _mm512_abs_ps(res1));
        let max_hi = _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(max512)));
        let max256 = _mm256_max_ps(_mm512_castps512_ps256(max512), max_hi);
        let max128 = _mm_max_ps(_mm256_castps256_ps128(max256), _mm256_extractf128_ps::<1>(max256));
        let shuf = _mm_movehl_ps(max128, max128);
        let m64 = _mm_max_ps(max128, shuf);
        let amax = _mm_cvtss_f32(_mm_max_ss(m64, _mm_shuffle_ps::<1>(m64, m64)));

        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let vid = _mm512_set1_ps(id);

        let i0 = _mm512_cvt_roundps_epi32::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm512_mul_ps(res0, vid));
        let i1 = _mm512_cvt_roundps_epi32::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm512_mul_ps(res1, vid));

        let q0 = _mm512_cvtsepi32_epi8(i0);
        let q1 = _mm512_cvtsepi32_epi8(i1);

        let out_block = &mut *q8_1_out.add(p * n_blocks_per_tok + tile_idx);
        out_block.d = d;
        let dst_ptr = out_block.qs.as_mut_ptr() as *mut __m128i;
        _mm_storeu_si128(dst_ptr, q0);
        _mm_storeu_si128(dst_ptr.add(1), q1);
        let sum512 = _mm512_add_epi32(_mm512_cvtepi8_epi32(q0), _mm512_cvtepi8_epi32(q1));
        let sum256 = _mm256_add_epi32(_mm512_castsi512_si256(sum512), _mm512_extracti64x4_epi64::<1>(sum512));
        let sum128 = _mm_add_epi32(_mm256_castsi256_si128(sum256), _mm256_extracti128_si256::<1>(sum256));
        let sum64 = _mm_add_epi32(sum128, _mm_srli_si128::<8>(sum128));
        let sum32 = _mm_add_epi32(sum64, _mm_srli_si128::<4>(sum64));
        out_block.s = _mm_cvtsi128_si32(sum32);
    }
}}

/// AVX-512F+BW+VL+FMA variant of [`fused_swiglu_32_rows_to_q8_1_pair_batch`]: evaluates
/// 32 `SiLU(gate) * up` elements per token in TWO 512-bit `__m512` vectors (`_mm512_exp_ps_fast` +
/// `_mm512_div_ps`), rounds via `_mm512_cvt_roundps_epi32`, packs via `_mm512_cvtsepi32_epi8`,
/// and writes the 64-byte-aligned `BlockQ8_1Pair` (`qs_pair` + `[d0; 8, d1; 8]` `dx_pair`).
///
/// # Safety
///
/// Caller ensures AVX-512F, AVX-512BW, AVX-512VL, and FMA target features are enabled,
/// `gate` and `up` cover `n_pairs * 64` floats, and `pair_out` points to at least
/// `n_pairs * n_blocks_per_pair` writable `BlockQ8_1Pair` elements (with `tile_idx < n_blocks_per_pair`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
pub unsafe fn fused_swiglu_32_rows_to_q8_1_pair_batch_avx512(
    gate: &[f32],
    up: &[f32],
    pair_out: *mut BlockQ8_1Pair,
    n_pairs: usize,
    n_blocks_per_pair: usize,
    tile_idx: usize,
) {
    // SAFETY: Caller guarantees `gate`/`up` cover `n_pairs * 64` floats, `pair_out` covers `n_pairs * n_blocks_per_pair`, and AVX-512F+BW+VL+FMA.
    unsafe {
    let ones = _mm512_set1_ps(1.0);
    let zeros = _mm512_setzero_ps();
    let g_ptr = gate.as_ptr();
    let u_ptr = up.as_ptr();

    for pair in 0..n_pairs {
        let out_pair = &mut *pair_out.add(pair * n_blocks_per_pair + tile_idx);
        let dst_qs = out_pair.qs_pair.as_mut_ptr() as *mut __m128i;
        let mut d_pair = [0.0f32; 2];

        for tok in 0..2usize {
            let off = (pair * 2 + tok) * 32;

            let g0 = _mm512_loadu_ps(g_ptr.add(off));
            let g1 = _mm512_loadu_ps(g_ptr.add(off + 16));
            let e0 = mm512_exp_ps_fast_inline(_mm512_sub_ps(zeros, g0));
            let e1 = mm512_exp_ps_fast_inline(_mm512_sub_ps(zeros, g1));
            let res0 = _mm512_mul_ps(_mm512_div_ps(g0, _mm512_add_ps(ones, e0)), _mm512_loadu_ps(u_ptr.add(off)));
            let res1 = _mm512_mul_ps(_mm512_div_ps(g1, _mm512_add_ps(ones, e1)), _mm512_loadu_ps(u_ptr.add(off + 16)));

            let max512 = _mm512_max_ps(_mm512_abs_ps(res0), _mm512_abs_ps(res1));
            let max_hi = _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(max512)));
            let max256 = _mm256_max_ps(_mm512_castps512_ps256(max512), max_hi);
            let max128 = _mm_max_ps(_mm256_castps256_ps128(max256), _mm256_extractf128_ps::<1>(max256));
            let shuf = _mm_movehl_ps(max128, max128);
            let m64 = _mm_max_ps(max128, shuf);
            let amax = _mm_cvtss_f32(_mm_max_ss(m64, _mm_shuffle_ps::<1>(m64, m64)));

            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let vid = _mm512_set1_ps(id);

            let i0 = _mm512_cvt_roundps_epi32::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm512_mul_ps(res0, vid));
            let i1 = _mm512_cvt_roundps_epi32::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm512_mul_ps(res1, vid));

            let q0 = _mm512_cvtsepi32_epi8(i0);
            let q1 = _mm512_cvtsepi32_epi8(i1);

            _mm_storeu_si128(dst_qs.add(tok * 2), q0);
            _mm_storeu_si128(dst_qs.add(tok * 2 + 1), q1);
            d_pair[tok] = d;
        }

        _mm512_store_ps(
            out_pair.dx_pair.as_mut_ptr(),
            _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(d_pair[0]), _mm512_set1_ps(d_pair[1])),
        );
    }
}}

/// Fused 32-row SwiGLU and `BlockQ8_1` quantization epilogue across `seq_len` tokens.
///
/// # Safety
///
/// Caller ensures AVX2 and FMA target features are available, `gate` and `up` cover
/// `seq_len * 32` floats, and `q8_1_out` points to at least `seq_len * n_blocks_per_tok`
/// writable `BlockQ8_1` elements (with `tile_idx < n_blocks_per_tok`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn fused_swiglu_32_rows_to_q8_1_batch(
    gate: &[f32],
    up: &[f32],
    q8_1_out: *mut BlockQ8_1,
    n_blocks_per_tok: usize,
    tile_idx: usize,
    seq_len: usize,
) {
    // SAFETY: Caller guarantees `gate`/`up` cover `seq_len * 32` floats, `q8_1_out` covers `seq_len * n_blocks_per_tok` blocks, and AVX2+FMA are enabled.
    unsafe {
        if has_avx512f() && has_avx512bw() && has_avx512vl() && has_fma() {
            fused_swiglu_32_rows_to_q8_1_batch_avx512(gate, up, q8_1_out, n_blocks_per_tok, tile_idx, seq_len);
        } else {
            fused_swiglu_32_rows_to_q8_1_batch_avx2(gate, up, q8_1_out, n_blocks_per_tok, tile_idx, seq_len);
        }
    }
}

/// AVX2+FMA variant of [`fused_swiglu_32_rows_to_q8_1_batch`] without inner AVX-512 re-dispatch.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller guarantees `gate`/`up` cover `seq_len * 32` floats, `q8_1_out` covers `seq_len * n_blocks_per_tok` blocks, and AVX2+FMA are enabled.
pub(crate) unsafe fn fused_swiglu_32_rows_to_q8_1_batch_avx2(
    gate: &[f32],
    up: &[f32],
    q8_1_out: *mut BlockQ8_1,
    n_blocks_per_tok: usize,
    tile_idx: usize,
    seq_len: usize,
) {
    // SAFETY: Caller guarantees `gate`/`up` cover `seq_len * 32` floats, `q8_1_out` covers `seq_len * n_blocks_per_tok` blocks, and AVX2+FMA are enabled.
    unsafe {
    // env-gated `GERU_F16_LUT=1` dispatch (default OFF -> this body runs
    let ones = _mm256_set1_ps(1.0);
    let zeros = _mm256_setzero_ps();
    let sign_mask = _mm256_set1_ps(-0.0);
    let ones_u8 = _mm256_set1_epi8(1);
    let ones_i16 = _mm256_set1_epi16(1);

    let g_ptr = gate.as_ptr();
    let u_ptr = up.as_ptr();

    for p in 0..seq_len {
        let off = p * 32;

        let g0 = _mm256_loadu_ps(g_ptr.add(off));
        let u0 = _mm256_loadu_ps(u_ptr.add(off));
        let res0 = _mm256_mul_ps(
            _mm256_div_ps(g0, _mm256_add_ps(ones, _mm256_exp_ps_fast(_mm256_sub_ps(zeros, g0)))),
            u0,
        );

        let g1 = _mm256_loadu_ps(g_ptr.add(off + 8));
        let u1 = _mm256_loadu_ps(u_ptr.add(off + 8));
        let res1 = _mm256_mul_ps(
            _mm256_div_ps(g1, _mm256_add_ps(ones, _mm256_exp_ps_fast(_mm256_sub_ps(zeros, g1)))),
            u1,
        );

        let g2 = _mm256_loadu_ps(g_ptr.add(off + 16));
        let u2 = _mm256_loadu_ps(u_ptr.add(off + 16));
        let res2 = _mm256_mul_ps(
            _mm256_div_ps(g2, _mm256_add_ps(ones, _mm256_exp_ps_fast(_mm256_sub_ps(zeros, g2)))),
            u2,
        );

        let g3 = _mm256_loadu_ps(g_ptr.add(off + 24));
        let u3 = _mm256_loadu_ps(u_ptr.add(off + 24));
        let res3 = _mm256_mul_ps(
            _mm256_div_ps(g3, _mm256_add_ps(ones, _mm256_exp_ps_fast(_mm256_sub_ps(zeros, g3)))),
            u3,
        );

        let a0 = _mm256_andnot_ps(sign_mask, res0);
        let a1 = _mm256_andnot_ps(sign_mask, res1);
        let a2 = _mm256_andnot_ps(sign_mask, res2);
        let a3 = _mm256_andnot_ps(sign_mask, res3);

        let max_all = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
        let lo = _mm256_castps256_ps128(max_all);
        let hi = _mm256_extractf128_ps(max_all, 1);
        let m128 = _mm_max_ps(lo, hi);
        let shuf = _mm_movehl_ps(m128, m128);
        let m64 = _mm_max_ps(m128, shuf);
        let shuf2 = _mm_shuffle_ps(m64, m64, 1);
        let amax = _mm_cvtss_f32(_mm_max_ss(m64, shuf2));

        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let vid = _mm256_set1_ps(id);

        let r0 = _mm256_round_ps(_mm256_mul_ps(res0, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        let r1 = _mm256_round_ps(_mm256_mul_ps(res1, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        let r2 = _mm256_round_ps(_mm256_mul_ps(res2, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        let r3 = _mm256_round_ps(_mm256_mul_ps(res3, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);

        let i0 = _mm256_cvtps_epi32(r0);
        let i1 = _mm256_cvtps_epi32(r1);
        let i2 = _mm256_cvtps_epi32(r2);
        let i3 = _mm256_cvtps_epi32(r3);

        let p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
        let p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
        let p2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
        let p3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));

        let q01 = _mm_packs_epi16(p0, p1);
        let q23 = _mm_packs_epi16(p2, p3);

        let out_block = &mut *q8_1_out.add(p * n_blocks_per_tok + tile_idx);
        out_block.d = d;
        let dst_ptr = out_block.qs.as_mut_ptr() as *mut __m128i;
        _mm_storeu_si128(dst_ptr, q01);
        _mm_storeu_si128(dst_ptr.add(1), q23);

        // Compact 40-byte block epilogue: store the scalar block sum
        // `s = sum(qs)` in place of the old 32-byte per-lane `neg_corr` vector.
        // sum16 lanes hold the per-4-element sums (signed), sum32 lanes the
        // per-8-element sums; horizontally reduce sum32's 8 lanes to one i32.
        let qs_vec = _mm256_set_m128i(q23, q01);
        let sum16 = _mm256_maddubs_epi16(ones_u8, qs_vec);
        let sum32 = _mm256_madd_epi16(sum16, ones_i16);
        let mut s128 = _mm_add_epi32(
            _mm256_castsi256_si128(sum32),
            _mm256_extracti128_si256(sum32, 1),
        );
        s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0x0E));
        s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0x01));
        out_block.s = _mm_cvtsi128_si32(s128);
    }
}}

/// Pair variant of [`fused_swiglu_32_rows_to_q8_1_batch`]: identical
/// SwiGLU + quantization math (round-to-nearest-even, `d = amax / 127` per
/// 32-wide tile, write-only qs -- no block-sum `s`), but each token-pair's
/// `(2j, 2j+1)` K-block lands in ONE 64-byte-aligned [`BlockQ8_1Pair`] at
/// `pair_out[pair * n_blocks_per_pair + tile_idx]`, with the two block scales
/// pre-broadcast into `dx_pair[0..8]` / `dx_pair[8..16]` (lanes 1 / 9 carry
/// the exact f32 block sum `s = sum(qs)`; the other lanes are `d`).
///
/// `s_layout` selects the dx lane contract (see
/// [`quantize_pair_block_q8_1`]): `false` = rowq4/rowq8-free W_down buffer -->
/// plain all-`d` broadcast semantics (lane 1 / 9 keep `d`). The quantize
/// math and `qs_pair` are bit-identical either way.
///
/// `gate` / `up` are the `[seq_len * 32]` tile slices; `n_pairs = seq_len / 2`
/// (pair mode only runs on whole 8-token sequences).
///
/// # Safety
///
/// Caller ensures AVX2 and FMA target features are available, `gate` and `up` cover
/// `n_pairs * 64` floats, and `pair_out` points to at least `n_pairs * n_blocks_per_pair`
/// writable `BlockQ8_1Pair` elements (with `tile_idx < n_blocks_per_pair`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn fused_swiglu_32_rows_to_q8_1_pair_batch(
    gate: &[f32],
    up: &[f32],
    pair_out: *mut BlockQ8_1Pair,
    n_pairs: usize,
    n_blocks_per_pair: usize,
    tile_idx: usize,
) {
    // SAFETY: Caller guarantees `gate`/`up` cover `n_pairs * 64` floats, `pair_out` covers `n_pairs * n_blocks_per_pair`, and AVX2+FMA.
    unsafe {
        if has_avx512f() && has_avx512bw() && has_avx512vl() && has_fma() {
            fused_swiglu_32_rows_to_q8_1_pair_batch_avx512(gate, up, pair_out, n_pairs, n_blocks_per_pair, tile_idx);
        } else {
            fused_swiglu_32_rows_to_q8_1_pair_batch_avx2(gate, up, pair_out, n_pairs, n_blocks_per_pair, tile_idx);
        }
    }
}

/// AVX2+FMA variant of [`fused_swiglu_32_rows_to_q8_1_pair_batch`] without inner AVX-512 re-dispatch.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller guarantees `gate`/`up` cover `n_pairs * 64` floats, `pair_out` covers `n_pairs * n_blocks_per_pair`, and AVX2+FMA are enabled.
pub(crate) unsafe fn fused_swiglu_32_rows_to_q8_1_pair_batch_avx2(
    gate: &[f32],
    up: &[f32],
    pair_out: *mut BlockQ8_1Pair,
    n_pairs: usize,
    n_blocks_per_pair: usize,
    tile_idx: usize,
) {
    // SAFETY: Caller guarantees `gate`/`up` cover `n_pairs * 64` floats, `pair_out` covers `n_pairs * n_blocks_per_pair`, and AVX2+FMA.
    unsafe {
    let ones = _mm256_set1_ps(1.0);
    let zeros = _mm256_setzero_ps();
    let sign_mask = _mm256_set1_ps(-0.0);

    let g_ptr = gate.as_ptr();
    let u_ptr = up.as_ptr();

    for pair in 0..n_pairs {
        let out_pair = &mut *pair_out.add(pair * n_blocks_per_pair + tile_idx);
        let (qs_a, qs_b) = out_pair.qs_pair.split_at_mut(32);
        for tok in 0..2usize {
            let off = (pair * 2 + tok) * 32;

            let g0 = _mm256_loadu_ps(g_ptr.add(off));
            let u0 = _mm256_loadu_ps(u_ptr.add(off));
            let res0 = _mm256_mul_ps(
                _mm256_div_ps(g0, _mm256_add_ps(ones, _mm256_exp_ps_fast(_mm256_sub_ps(zeros, g0)))),
                u0,
            );

            let g1 = _mm256_loadu_ps(g_ptr.add(off + 8));
            let u1 = _mm256_loadu_ps(u_ptr.add(off + 8));
            let res1 = _mm256_mul_ps(
                _mm256_div_ps(g1, _mm256_add_ps(ones, _mm256_exp_ps_fast(_mm256_sub_ps(zeros, g1)))),
                u1,
            );

            let g2 = _mm256_loadu_ps(g_ptr.add(off + 16));
            let u2 = _mm256_loadu_ps(u_ptr.add(off + 16));
            let res2 = _mm256_mul_ps(
                _mm256_div_ps(g2, _mm256_add_ps(ones, _mm256_exp_ps_fast(_mm256_sub_ps(zeros, g2)))),
                u2,
            );

            let g3 = _mm256_loadu_ps(g_ptr.add(off + 24));
            let u3 = _mm256_loadu_ps(u_ptr.add(off + 24));
            let res3 = _mm256_mul_ps(
                _mm256_div_ps(g3, _mm256_add_ps(ones, _mm256_exp_ps_fast(_mm256_sub_ps(zeros, g3)))),
                u3,
            );

            let a0 = _mm256_andnot_ps(sign_mask, res0);
            let a1 = _mm256_andnot_ps(sign_mask, res1);
            let a2 = _mm256_andnot_ps(sign_mask, res2);
            let a3 = _mm256_andnot_ps(sign_mask, res3);

            let max_all = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
            let lo = _mm256_castps256_ps128(max_all);
            let hi = _mm256_extractf128_ps(max_all, 1);
            let m128 = _mm_max_ps(lo, hi);
            let shuf = _mm_movehl_ps(m128, m128);
            let m64 = _mm_max_ps(m128, shuf);
            let shuf2 = _mm_shuffle_ps(m64, m64, 1);
            let amax = _mm_cvtss_f32(_mm_max_ss(m64, shuf2));

            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let vid = _mm256_set1_ps(id);

            let r0 = _mm256_round_ps(_mm256_mul_ps(res0, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            let r1 = _mm256_round_ps(_mm256_mul_ps(res1, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            let r2 = _mm256_round_ps(_mm256_mul_ps(res2, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            let r3 = _mm256_round_ps(_mm256_mul_ps(res3, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);

            let i0 = _mm256_cvtps_epi32(r0);
            let i1 = _mm256_cvtps_epi32(r1);
            let i2 = _mm256_cvtps_epi32(r2);
            let i3 = _mm256_cvtps_epi32(r3);

            let p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            let p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            let p2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
            let p3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));

            let q01 = _mm_packs_epi16(p0, p1);
            let q23 = _mm_packs_epi16(p2, p3);

            let qs: &mut [i8] = if tok == 0 { &mut qs_a[..] } else { &mut qs_b[..] };
            let dst_ptr = qs.as_mut_ptr() as *mut __m128i;
            _mm_storeu_si128(dst_ptr, q01);
            _mm_storeu_si128(dst_ptr.add(1), q23);

            // Zero-point sum: s = sum(qs) of this token's 32 ints, exact f32, rides
            // in dx_lane 1 (token A) / 9 (token B) for the ROWQ8 hoist.
            // Applies only for s_layout buffers; legacy-layout W_down
            // buffers keep the plain broadcast (all 8 lanes = d).
            let dx_half = &mut out_pair.dx_pair[tok * 8..tok * 8 + 8];
            dx_half.copy_from_slice(&[d; 8]);
        }
    }
}}

// silu ~ 1 cvt + 1 widen + 1 gather + 1 mul vs exp-poly + div.
//





/// Gemma-family FFN gate activation -- tanh-approximate GELU
/// (ggml `GGML_GELU`: `0.5 * x * (1 + tanh(0.7978845608028654 * (x + 0.044715 * x^3)))`,
/// the `LLM_FFN_GELU` route llama.cpp takes for gemma3). Scalar reference form;
/// the AVX2 16-row batch variant lives next to `fused_swiglu_16_rows_batch`.
#[inline]
pub fn gelu_glu_tanh_exact(glu_gate_x: f32) -> f32 {
    let x = glu_gate_x;
    let inner = x + 0.044715f32 * x * x * x;
    0.5 * x * (1.0 + (0.7978845608028654f32 * inner).tanh())
}

/// Scalar `erf(x)` approximation (Abramowitz & Stegun 7.1.26, max error < 1.5e-7).
#[inline]
pub fn erf_approx_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0f32 / (1.0f32 + 0.3275911f32 * ax);
    let poly = t
        * (0.254829592f32
            + t * (-0.284496736f32
                + t * (1.421413741f32 + t * (-1.453152027f32 + t * 1.061405429f32))));
    let y = 1.0f32 - poly * (-ax * ax).exp();
    sign * y
}

/// Exact Gaussian Error Linear Unit: `0.5 * x * (1 + erf(x / sqrt(2)))`.
#[inline]
pub fn gelu_exact_f32(x: f32) -> f32 {
    0.5f32 * x * (1.0f32 + erf_approx_f32(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// In-place vectorized GELU (`exact` erf or `tanh` approximation) using AVX-512F+FMA.
///
/// # Safety
///
/// Caller must verify `avx512f` and `fma` CPU features.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn in_place_gelu_avx512<const TANH_APPROX: bool>(xs: &mut [f32]) {
    // SAFETY: Caller verified `avx512f,fma`; `xp` is valid for `xs.len()` elements and all loops stay in bounds.
    unsafe {
        let n = xs.len();
        let xp = xs.as_mut_ptr();
        let half = _mm512_set1_ps(0.5f32);
        let ones = _mm512_set1_ps(1.0f32);
        let sign_mask = _mm512_set1_ps(-0.0f32);
        let mut i = 0usize;
        if TANH_APPROX {
            let c_sqrt_2_over_pi = _mm512_set1_ps(0.7978845608028654f32);
            let c_044715 = _mm512_set1_ps(0.044715f32);
            let neg_two = _mm512_set1_ps(-2.0f32);
            while i + 16 <= n {
                let x = _mm512_loadu_ps(xp.add(i));
                let x2 = _mm512_mul_ps(x, x);
                let inner = _mm512_fmadd_ps(_mm512_mul_ps(c_044715, x), x2, x);
                let z = _mm512_mul_ps(c_sqrt_2_over_pi, inner);
                let abs_z = _mm512_andnot_ps(sign_mask, z);
                let e = mm512_exp_ps_fast_inline(_mm512_mul_ps(neg_two, abs_z));
                let tanh_abs = _mm512_div_ps(_mm512_sub_ps(ones, e), _mm512_add_ps(ones, e));
                let tanh_z = _mm512_xor_ps(tanh_abs, _mm512_and_ps(sign_mask, z));
                let res = _mm512_mul_ps(_mm512_mul_ps(half, x), _mm512_add_ps(ones, tanh_z));
                _mm512_storeu_ps(xp.add(i), res);
                i += 16;
            }
            while i < n {
                let v = *xp.add(i);
                *xp.add(i) = gelu_glu_tanh_exact(v);
                i += 1;
            }
        } else {
            let zeros = _mm512_setzero_ps();
            let inv_sqrt2 = _mm512_set1_ps(std::f32::consts::FRAC_1_SQRT_2);
            let c_p = _mm512_set1_ps(0.3275911f32);
            let c_a1 = _mm512_set1_ps(0.254829592f32);
            let c_a2 = _mm512_set1_ps(-0.284496736f32);
            let c_a3 = _mm512_set1_ps(1.421413741f32);
            let c_a4 = _mm512_set1_ps(-1.453152027f32);
            let c_a5 = _mm512_set1_ps(1.061405429f32);
            while i + 16 <= n {
                let x = _mm512_loadu_ps(xp.add(i));
                let u = _mm512_mul_ps(x, inv_sqrt2);
                let ax = _mm512_andnot_ps(sign_mask, u);
                let t = _mm512_div_ps(ones, _mm512_fmadd_ps(c_p, ax, ones));
                let mut poly = _mm512_fmadd_ps(c_a5, t, c_a4);
                poly = _mm512_fmadd_ps(poly, t, c_a3);
                poly = _mm512_fmadd_ps(poly, t, c_a2);
                poly = _mm512_fmadd_ps(poly, t, c_a1);
                poly = _mm512_mul_ps(poly, t);
                let e = mm512_exp_ps_fast_inline(_mm512_fnmadd_ps(ax, ax, zeros));
                let y = _mm512_fnmadd_ps(poly, e, ones);
                let signed_y = _mm512_xor_ps(y, _mm512_and_ps(sign_mask, x));
                let res = _mm512_mul_ps(_mm512_mul_ps(half, x), _mm512_add_ps(ones, signed_y));
                _mm512_storeu_ps(xp.add(i), res);
                i += 16;
            }
            while i < n {
                let v = *xp.add(i);
                *xp.add(i) = gelu_exact_f32(v);
                i += 1;
            }
        }
    }
}

/// In-place vectorized GELU (`exact` erf or `tanh` approximation) using AVX2+FMA.
///
/// # Safety
///
/// Caller must verify `avx2` and `fma` CPU features.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn in_place_gelu_avx2<const TANH_APPROX: bool>(xs: &mut [f32]) {
    // SAFETY: Caller verified `avx2,fma`; `xp` is valid for `xs.len()` elements and all loops stay in bounds.
    unsafe {
        let n = xs.len();
        let xp = xs.as_mut_ptr();
        let half = _mm256_set1_ps(0.5f32);
        let ones = _mm256_set1_ps(1.0f32);
        let sign_mask = _mm256_set1_ps(-0.0f32);
        let mut i = 0usize;
        if TANH_APPROX {
            let c_sqrt_2_over_pi = _mm256_set1_ps(0.7978845608028654f32);
            let c_044715 = _mm256_set1_ps(0.044715f32);
            let neg_two = _mm256_set1_ps(-2.0f32);
            while i + 8 <= n {
                let x = _mm256_loadu_ps(xp.add(i));
                let x2 = _mm256_mul_ps(x, x);
                let inner = _mm256_fmadd_ps(_mm256_mul_ps(c_044715, x), x2, x);
                let z = _mm256_mul_ps(c_sqrt_2_over_pi, inner);
                let abs_z = _mm256_andnot_ps(sign_mask, z);
                let e = _mm256_exp_ps_fast(_mm256_mul_ps(neg_two, abs_z));
                let tanh_abs = _mm256_div_ps(_mm256_sub_ps(ones, e), _mm256_add_ps(ones, e));
                let tanh_z = _mm256_xor_ps(tanh_abs, _mm256_and_ps(sign_mask, z));
                let res = _mm256_mul_ps(_mm256_mul_ps(half, x), _mm256_add_ps(ones, tanh_z));
                _mm256_storeu_ps(xp.add(i), res);
                i += 8;
            }
            while i < n {
                let v = *xp.add(i);
                *xp.add(i) = gelu_glu_tanh_exact(v);
                i += 1;
            }
        } else {
            let zeros = _mm256_setzero_ps();
            let inv_sqrt2 = _mm256_set1_ps(std::f32::consts::FRAC_1_SQRT_2);
            let c_p = _mm256_set1_ps(0.3275911f32);
            let c_a1 = _mm256_set1_ps(0.254829592f32);
            let c_a2 = _mm256_set1_ps(-0.284496736f32);
            let c_a3 = _mm256_set1_ps(1.421413741f32);
            let c_a4 = _mm256_set1_ps(-1.453152027f32);
            let c_a5 = _mm256_set1_ps(1.061405429f32);
            while i + 8 <= n {
                let x = _mm256_loadu_ps(xp.add(i));
                let u = _mm256_mul_ps(x, inv_sqrt2);
                let ax = _mm256_andnot_ps(sign_mask, u);
                let t = _mm256_div_ps(ones, _mm256_fmadd_ps(c_p, ax, ones));
                let mut poly = _mm256_fmadd_ps(c_a5, t, c_a4);
                poly = _mm256_fmadd_ps(poly, t, c_a3);
                poly = _mm256_fmadd_ps(poly, t, c_a2);
                poly = _mm256_fmadd_ps(poly, t, c_a1);
                poly = _mm256_mul_ps(poly, t);
                let e = _mm256_exp_ps_fast(_mm256_fnmadd_ps(ax, ax, zeros));
                let y = _mm256_fnmadd_ps(poly, e, ones);
                let signed_y = _mm256_xor_ps(y, _mm256_and_ps(sign_mask, x));
                let res = _mm256_mul_ps(_mm256_mul_ps(half, x), _mm256_add_ps(ones, signed_y));
                _mm256_storeu_ps(xp.add(i), res);
                i += 8;
            }
            while i < n {
                let v = *xp.add(i);
                *xp.add(i) = gelu_exact_f32(v);
                i += 1;
            }
        }
    }
}

/// Applies elementwise non-gated GeLU in-place over `xs` (`tanh` approx when `tanh_approx == true`,
/// else exact `erf` GeLU).
pub fn in_place_gelu_f32(xs: &mut [f32], tanh_approx: bool) {
    let n = xs.len();
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 16 && has_avx512f() && has_fma() {
            if tanh_approx {
                // SAFETY: `has_avx512f() && has_fma()` verified above.
                unsafe { in_place_gelu_avx512::<true>(xs) };
            } else {
                // SAFETY: `has_avx512f() && has_fma()` verified above.
                unsafe { in_place_gelu_avx512::<false>(xs) };
            }
            return;
        }
        if n >= 8 && has_avx2() && has_fma() {
            if tanh_approx {
                // SAFETY: `has_avx2() && has_fma()` verified above.
                unsafe { in_place_gelu_avx2::<true>(xs) };
            } else {
                // SAFETY: `has_avx2() && has_fma()` verified above.
                unsafe { in_place_gelu_avx2::<false>(xs) };
            }
            return;
        }
    }
    if tanh_approx {
        for v in xs.iter_mut() {
            *v = gelu_glu_tanh_exact(*v);
        }
    } else {
        for v in xs.iter_mut() {
            *v = gelu_exact_f32(*v);
        }
    }
}

/// Parallelizes `in_place_gelu_f32` across thread pool workers when `xs.len() >= 32768 && num_threads > 1`.
pub fn in_place_gelu_f32_parallel(
    xs: &mut [f32],
    tanh_approx: bool,
    num_threads: usize,
) -> Result<(), GeruError> {
    let n = xs.len();
    if n >= 32768 && num_threads > 1 {
        let num_threads = global_thread_pool().effective_worker_count(num_threads).min(MAX_STACK_TASKS);
        if num_threads <= 1 {
            in_place_gelu_f32(xs, tanh_approx);
            return Ok(());
        }
        let chunk_size = ((n.div_ceil(num_threads) + 15) / 16) * 16;
        let mut tasks: [Option<_>; MAX_STACK_TASKS] = std::array::from_fn(|_| None);
        let mut task_count = 0usize;
        let x_ptr = xs.as_mut_ptr() as usize;
        for t in 0..num_threads {
            let start = t * chunk_size;
            let end = (start + chunk_size).min(n);
            if start >= n {
                break;
            }
            tasks[task_count] = Some(move || {
                // SAFETY: `start < end <= n`; each worker gets a disjoint subslice of `xs`.
                let sub = unsafe { std::slice::from_raw_parts_mut((x_ptr as *mut f32).add(start), end - start) };
                in_place_gelu_f32(sub, tanh_approx);
            });
            task_count += 1;
        }
        global_thread_pool().execute_batch_scoped_slice(&mut tasks[..task_count])?;
        return Ok(());
    }
    in_place_gelu_f32(xs, tanh_approx);
    Ok(())
}

/// Computes mean-subtracted LayerNorm in-place:
/// `y[i] = ((x[i] - mean) / sqrt(var + eps)) * gamma[i] + beta[i]`.
pub fn in_place_layer_norm(x: &mut [f32], gamma: &[f32], beta: Option<&[f32]>, eps: f32) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let mut sum = 0.0f64;
    for &v in x.iter() {
        sum += v as f64;
    }
    let mean = (sum / (n as f64)) as f32;
    let mut var_sum = 0.0f64;
    for &v in x.iter() {
        let d = (v - mean) as f64;
        var_sum += d * d;
    }
    let inv_std = (1.0f64 / ((var_sum / (n as f64)) + eps as f64).sqrt()) as f32;
    assert!(gamma.len() >= n);
    let gamma_s = &gamma[..n];
    match beta {
        Some(b) => {
            assert!(b.len() >= n);
            for ((v, &g), &bi) in x.iter_mut().zip(gamma_s.iter()).zip(b[..n].iter()) {
                *v = (*v - mean) * inv_std * g + bi;
            }
        }
        None => {
            for (v, &g) in x.iter_mut().zip(gamma_s.iter()) {
                *v = (*v - mean) * inv_std * g;
            }
        }
    }
}

/// Fuses residual add (`res[i] += delta[i]`) and mean-subtracted LayerNorm (`out[i] = ln(res[i])`),
/// matching `fused_residual_add_rmsnorm`'s signature contract.
pub fn fused_residual_add_layer_norm(
    out: &mut [f32],
    res: &mut [f32],
    delta: &[f32],
    gamma: &[f32],
    beta: Option<&[f32]>,
    eps: f32,
) {
    let n = out.len().min(res.len()).min(delta.len()).min(gamma.len());
    if n == 0 {
        return;
    }
    let mut sum = 0.0f64;
    for (r, &d) in res[..n].iter_mut().zip(delta[..n].iter()) {
        let v = *r + d;
        *r = v;
        sum += v as f64;
    }
    let mean = (sum / (n as f64)) as f32;
    let mut var_sum = 0.0f64;
    for &v in &res[..n] {
        let d = (v - mean) as f64;
        var_sum += d * d;
    }
    let inv_std = (1.0f64 / ((var_sum / (n as f64)) + eps as f64).sqrt()) as f32;
    match beta {
        Some(b) => {
            assert!(b.len() >= n);
            for (((o, &r), &g), &bi) in out[..n].iter_mut().zip(res[..n].iter()).zip(gamma[..n].iter()).zip(b[..n].iter()) {
                *o = (r - mean) * inv_std * g + bi;
            }
        }
        None => {
            for ((o, &r), &g) in out[..n].iter_mut().zip(res[..n].iter()).zip(gamma[..n].iter()) {
                *o = (r - mean) * inv_std * g;
            }
        }
    }
}

/// ### 4. Fused SwiGLU Activation
///
/// Fuses SwiGLU non-linearity `out[i] = SiLU(gate[i]) * up[i]` in a single pass.
/// Uses AVX2 FMA with fast degree-5 Cephes polynomial vectorized exponential.
pub fn fused_swiglu_activation(gate: &[f32], up: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && has_fma() && gate.len() >= 8 {
            // SAFETY: the dispatch chain above pinned the CPU features required by this variant; the call only touches the equal-length caller slices.
            unsafe { fused_swiglu_avx2_fma(gate, up, out) };
            return;
        }
    }
    let n = gate.len().min(up.len()).min(out.len());
    for i in 0..n {
        let g = gate[i];
        let silu_g = g / (1.0 + (-g).exp());
        out[i] = silu_g * up[i];
    }
}

/// In-place fused SwiGLU (`act[i] *= SiLU(gate[i])`) over `[0..n)` using AVX2+FMA.
///
/// # Safety
///
/// Caller must verify `avx2` and `fma` and ensure `n <= gate.len().min(act.len())`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fused_swiglu_activation_in_place_avx2(gate: &[f32], act: &mut [f32], n: usize) {
    // SAFETY: Caller guarantees `avx2,fma` and `n <= gate.len().min(act.len())`.
    unsafe {
        let g_ptr = gate.as_ptr();
        let o_ptr = act.as_mut_ptr();
        let ones = _mm256_set1_ps(1.0);
        let zeros = _mm256_setzero_ps();
        let mut i = 0;
        while i + 8 <= n {
            let g = _mm256_loadu_ps(g_ptr.add(i));
            let u = _mm256_loadu_ps(o_ptr.add(i));
            let neg_g = _mm256_sub_ps(zeros, g);
            let exp_neg_g = _mm256_exp_ps_fast(neg_g);
            let denom = _mm256_add_ps(ones, exp_neg_g);
            let silu_g = _mm256_div_ps(g, denom);
            let res = _mm256_mul_ps(silu_g, u);
            _mm256_storeu_ps(o_ptr.add(i), res);
            i += 8;
        }
        while i < n {
            let g = *g_ptr.add(i);
            let silu_g = g / (1.0 + (-g).exp());
            *o_ptr.add(i) *= silu_g;
            i += 1;
        }
    }
}

fn fused_swiglu_activation_in_place_serial(gate: &[f32], act: &mut [f32]) {
    let n = gate.len().min(act.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && has_fma() && n >= 8 {
            // SAFETY: AVX2+FMA verified via runtime detection; `n <= gate.len().min(act.len())`.
            unsafe { fused_swiglu_activation_in_place_avx2(gate, act, n) };
            return;
        }
    }
    for i in 0..n {
        let g = gate[i];
        let silu_g = g / (1.0 + (-g).exp());
        act[i] *= silu_g;
    }
}

/// In-place fused SwiGLU activation: `act[i] = SiLU(gate[i]) * act[i]`.
/// Enables direct evaluation into `ffn_act` buffer without allocating `ffn_up`.
pub fn fused_swiglu_activation_in_place(gate: &[f32], act: &mut [f32]) -> Result<(), GeruError> {
    let pool_size = global_thread_pool().size();
    fused_swiglu_activation_in_place_parallel(gate, act, pool_size)
}

pub fn fused_swiglu_activation_in_place_parallel(
    gate: &[f32],
    act: &mut [f32],
    num_threads: usize,
) -> Result<(), GeruError> {
    let n = gate.len().min(act.len());
    if n >= 32768 && num_threads > 1 {
        // Align task count with the actual pool size.
        let num_threads = global_thread_pool().effective_worker_count(num_threads).min(MAX_STACK_TASKS);
        let chunk_size = ((n.div_ceil(num_threads) + 7) / 8) * 8;
        // Stack-backed task array (avoids per-call `Vec::with_capacity(num_threads)` allocation).
        let mut tasks: [Option<_>; MAX_STACK_TASKS] = std::array::from_fn(|_| None);
        let mut task_count = 0usize;
        let g_ptr = gate.as_ptr() as usize;
        let a_ptr = act.as_mut_ptr() as usize;

        for t in 0..num_threads {
            let start = t * chunk_size;
            let end = (start + chunk_size).min(n);
            if start >= n {
                break;
            }
            tasks[task_count] = Some(move || {
                // SAFETY: raw intrinsic ops on slice-derived pointers; bounds follow the kernel contract documented at the enclosing safe function.
                let sub_gate = unsafe { std::slice::from_raw_parts((g_ptr as *const f32).add(start), end - start) };
                // SAFETY: `[start..end)` partitions `act` disjointly across worker tasks.
                let sub_act = unsafe { std::slice::from_raw_parts_mut((a_ptr as *mut f32).add(start), end - start) };
                fused_swiglu_activation_in_place_serial(sub_gate, sub_act);
            });
            task_count += 1;
        }
        global_thread_pool().execute_batch_scoped_slice(&mut tasks[..task_count])?;
        return Ok(());
    }
    fused_swiglu_activation_in_place_serial(gate, act);
    Ok(())
}

/// Plain elementwise add `dst[i] += src[i]` over equal-length slices
/// (no normalization) -- the residual add of the Gemma-family sandwich-norm
/// architecture where the delta has ALREADY been normalized+scaled upstream.
/// Qwen/LLaMA/BERT pipelines never call this (their fused residual is unchanged).
pub fn add_rows_inplace(dst: &mut [f32], src: &[f32], num_threads: usize) -> Result<(), GeruError> {
    let n = dst.len().min(src.len());
    if n == 0 {
        return Ok(());
    }
    /// Adds `src` into `dst` element-wise over equal-length slices using AVX2.
    ///
    /// # Safety
    ///
    /// Caller must verify `avx2` CPU support.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn add_chunk_avx2(dst: &mut [f32], src: &[f32]) {
        // SAFETY: `n = dst.len().min(src.len())` bounds all 8-float vector and scalar accesses.
        unsafe {
            use std::arch::x86_64::*;
            let n = dst.len().min(src.len());
            let dst_ptr = dst.as_mut_ptr();
            let src_ptr = src.as_ptr();
            let mut i = 0usize;
            while i + 8 <= n {
                let d = _mm256_loadu_ps(dst_ptr.add(i));
                let s = _mm256_loadu_ps(src_ptr.add(i));
                _mm256_storeu_ps(dst_ptr.add(i), _mm256_add_ps(d, s));
                i += 8;
            }
            while i < n {
                *dst_ptr.add(i) += *src_ptr.add(i);
                i += 1;
            }
        }
    }
    #[inline]
    fn add_chunk_bus(dst: &mut [f32], src: &[f32]) {
        #[cfg(target_arch = "x86_64")]
        {
            if crate::kernels::has_avx2() {
                // SAFETY: caller-tracked slices; `has_avx2()` confirmed above and `add_chunk_avx2` bounds `n = dst.len().min(src.len())`.
                unsafe { add_chunk_avx2(dst, src) };
                return;
            }
        }
        let n = dst.len().min(src.len());
        for i in 0..n {
            dst[i] += src[i];
        }
    }
    if n >= 32768 && num_threads > 1 {
        let num_threads = global_thread_pool().effective_worker_count(num_threads).min(MAX_STACK_TASKS);
        let chunk_size = n.div_ceil(num_threads);
        let mut tasks: [Option<_>; MAX_STACK_TASKS] = std::array::from_fn(|_| None);
        let mut task_count = 0usize;
        let dst_ptr = dst.as_mut_ptr() as usize;
        let src_ptr = src.as_ptr() as usize;
        for t in 0..num_threads {
            let start = t * chunk_size;
            let end = (start + chunk_size).min(n);
            if start >= n {
                break;
            }
            tasks[task_count] = Some(move || {
                // SAFETY: disjoint [start,end) ranges picked by the task loop over the two slice-derived pointers.
                unsafe {
                    let d = std::slice::from_raw_parts_mut((dst_ptr as *mut f32).add(start), end - start);
                    let s = std::slice::from_raw_parts((src_ptr as *const f32).add(start), end - start);
                    add_chunk_bus(d, s);
                }
            });
            task_count += 1;
        }
        global_thread_pool().execute_batch_scoped_slice(&mut tasks[..task_count])?;
        return Ok(());
    }
    add_chunk_bus(&mut dst[..n], &src[..n]);
    Ok(())
}
