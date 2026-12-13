// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Precomputed Rotary Position Embedding (RoPE) tables and fused QK-norm packing kernels.

#[cfg(target_arch = "x86_64")]
use crate::kernels::hsum256_ps;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use super::exp_simd::{hsum512_ps};
use super::head_major_bf16::{kv_hm_stride_toks};
use super::layout::{KvLayout};

pub const DEFAULT_ROPE_THETA: f32 = 1_000_000.0;

// Layer-0 Pre-computed RoPE Tape

/// Pre-computed Rotary Position Embedding (RoPE) table.
///
/// Stores `cos(p * freq_i)` and `sin(p * freq_i)` for all sequence positions
/// `p in 0..max_seq_len` and frequency indices `i in 0..(head_dim / 2)`.
///
/// Rotation follows the NeoX half-split convention:
/// `[x_i, x_{i + d/2}] -> [x_i * cos(alpha) - x_{i+d/2} * sin(alpha), x_i * sin(alpha) + x_{i+d/2} * cos(alpha)]`
/// which preserves the Euclidean L2 norm: `||RoPE(x)||_2 == ||x||_2`.
#[derive(Debug, Clone)]
pub struct RopeTable {
    pub max_seq_len: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    /// Rotary Position Embedding NeoX half-split convention flag.
    /// If true: [x_i, x_{i + d/2}]
    /// If false: interleaved [x_{2i}, x_{2i+1}]
    pub rope_neox: bool,
    /// Pre-computed cosine values, flat buffer of shape `[max_seq_len, head_dim / 2]`.
    pub cos_table: Vec<f32>,
    /// Pre-computed sine values, flat buffer of shape `[max_seq_len, head_dim / 2]`.
    pub sin_table: Vec<f32>,
}

/// Applies optional RMSNorm (`gamma`) and NeoX RoPE rotation in-place to one `128`-element head vector.
///
/// # Safety
///
/// Caller guarantees AVX-512F/VL/BW/DQ+FMA, `x_head` valid for 128 mutable `f32`s, `gamma` (if `Some`) valid for 128 `f32`s, and `cos_s`/`sin_s` valid for 64 `f32`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,fma")]
pub unsafe fn apply_fused_qk_norm_and_rope_neox_128_avx512(
    x_head: *mut f32,
    gamma: Option<*const f32>,
    eps: f32,
    cos_s: *const f32,
    sin_s: *const f32,
) {
    // SAFETY: Upheld by caller contract (`x_head` spans 128 floats, `gamma` 128 floats, `cos_s`/`sin_s` 64 floats).
    unsafe {
    let mut x0_0 = _mm512_loadu_ps(x_head.add(0));
    let mut x0_1 = _mm512_loadu_ps(x_head.add(16));
    let mut x0_2 = _mm512_loadu_ps(x_head.add(32));
    let mut x0_3 = _mm512_loadu_ps(x_head.add(48));

    let mut x1_0 = _mm512_loadu_ps(x_head.add(64));
    let mut x1_1 = _mm512_loadu_ps(x_head.add(80));
    let mut x1_2 = _mm512_loadu_ps(x_head.add(96));
    let mut x1_3 = _mm512_loadu_ps(x_head.add(112));

    if let Some(g_ptr) = gamma {
        let mut sq0 = _mm512_mul_ps(x0_0, x0_0);
        sq0 = _mm512_fmadd_ps(x0_1, x0_1, sq0);
        sq0 = _mm512_fmadd_ps(x0_2, x0_2, sq0);
        sq0 = _mm512_fmadd_ps(x0_3, x0_3, sq0);

        let mut sq1 = _mm512_mul_ps(x1_0, x1_0);
        sq1 = _mm512_fmadd_ps(x1_1, x1_1, sq1);
        sq1 = _mm512_fmadd_ps(x1_2, x1_2, sq1);
        sq1 = _mm512_fmadd_ps(x1_3, x1_3, sq1);

        let sum_sq = hsum512_ps(_mm512_add_ps(sq0, sq1));
        let inv_rms = 1.0 / (sum_sq * (1.0 / 128.0) + eps).sqrt();
        let v_inv_rms = _mm512_set1_ps(inv_rms);

        let g0_0 = _mm512_loadu_ps(g_ptr.add(0));
        let g0_1 = _mm512_loadu_ps(g_ptr.add(16));
        let g0_2 = _mm512_loadu_ps(g_ptr.add(32));
        let g0_3 = _mm512_loadu_ps(g_ptr.add(48));

        let g1_0 = _mm512_loadu_ps(g_ptr.add(64));
        let g1_1 = _mm512_loadu_ps(g_ptr.add(80));
        let g1_2 = _mm512_loadu_ps(g_ptr.add(96));
        let g1_3 = _mm512_loadu_ps(g_ptr.add(112));

        x0_0 = _mm512_mul_ps(x0_0, _mm512_mul_ps(v_inv_rms, g0_0));
        x0_1 = _mm512_mul_ps(x0_1, _mm512_mul_ps(v_inv_rms, g0_1));
        x0_2 = _mm512_mul_ps(x0_2, _mm512_mul_ps(v_inv_rms, g0_2));
        x0_3 = _mm512_mul_ps(x0_3, _mm512_mul_ps(v_inv_rms, g0_3));

        x1_0 = _mm512_mul_ps(x1_0, _mm512_mul_ps(v_inv_rms, g1_0));
        x1_1 = _mm512_mul_ps(x1_1, _mm512_mul_ps(v_inv_rms, g1_1));
        x1_2 = _mm512_mul_ps(x1_2, _mm512_mul_ps(v_inv_rms, g1_2));
        x1_3 = _mm512_mul_ps(x1_3, _mm512_mul_ps(v_inv_rms, g1_3));
    }

    let c0 = _mm512_loadu_ps(cos_s.add(0));
    let c1 = _mm512_loadu_ps(cos_s.add(16));
    let c2 = _mm512_loadu_ps(cos_s.add(32));
    let c3 = _mm512_loadu_ps(cos_s.add(48));

    let s0 = _mm512_loadu_ps(sin_s.add(0));
    let s1 = _mm512_loadu_ps(sin_s.add(16));
    let s2 = _mm512_loadu_ps(sin_s.add(32));
    let s3 = _mm512_loadu_ps(sin_s.add(48));

    let r0_0 = _mm512_fmsub_ps(x0_0, c0, _mm512_mul_ps(x1_0, s0));
    let r0_1 = _mm512_fmsub_ps(x0_1, c1, _mm512_mul_ps(x1_1, s1));
    let r0_2 = _mm512_fmsub_ps(x0_2, c2, _mm512_mul_ps(x1_2, s2));
    let r0_3 = _mm512_fmsub_ps(x0_3, c3, _mm512_mul_ps(x1_3, s3));

    let r1_0 = _mm512_fmadd_ps(x0_0, s0, _mm512_mul_ps(x1_0, c0));
    let r1_1 = _mm512_fmadd_ps(x0_1, s1, _mm512_mul_ps(x1_1, c1));
    let r1_2 = _mm512_fmadd_ps(x0_2, s2, _mm512_mul_ps(x1_2, c2));
    let r1_3 = _mm512_fmadd_ps(x0_3, s3, _mm512_mul_ps(x1_3, c3));

    _mm512_storeu_ps(x_head.add(0), r0_0);
    _mm512_storeu_ps(x_head.add(16), r0_1);
    _mm512_storeu_ps(x_head.add(32), r0_2);
    _mm512_storeu_ps(x_head.add(48), r0_3);

    _mm512_storeu_ps(x_head.add(64), r1_0);
    _mm512_storeu_ps(x_head.add(80), r1_1);
    _mm512_storeu_ps(x_head.add(96), r1_2);
    _mm512_storeu_ps(x_head.add(112), r1_3);
}}

/// Applies optional RMSNorm (`gamma`) and NeoX RoPE rotation in-place to one `128`-element head vector using AVX2+FMA.
///
/// # Safety
///
/// Caller guarantees AVX2+FMA, `x_head` valid for 128 mutable `f32`s, `gamma` (if `Some`) valid for 128 `f32`s, and `cos_s`/`sin_s` valid for 64 `f32`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller guarantees AVX2+FMA, `x_head` valid for 128 floats, `gamma` (if `Some`) valid for 128 floats, and `cos_s`/`sin_s` valid for 64 floats.
pub unsafe fn apply_fused_qk_norm_and_rope_neox_128_avx2(
    x_head: *mut f32,
    gamma: Option<*const f32>,
    eps: f32,
    cos_s: *const f32,
    sin_s: *const f32,
) {
    // SAFETY: Upheld by caller contract (`x_head` spans 128 floats, `gamma` 128 floats, `cos_s`/`sin_s` 64 floats).
    unsafe {
        if let Some(g_ptr) = gamma {
            let mut sq0 = _mm256_setzero_ps();
            let mut sq1 = _mm256_setzero_ps();
            let mut sq2 = _mm256_setzero_ps();
            let mut sq3 = _mm256_setzero_ps();
            let mut k = 0usize;
            while k < 128 {
                let v0 = _mm256_loadu_ps(x_head.add(k));
                let v1 = _mm256_loadu_ps(x_head.add(k + 8));
                let v2 = _mm256_loadu_ps(x_head.add(k + 16));
                let v3 = _mm256_loadu_ps(x_head.add(k + 24));
                sq0 = _mm256_fmadd_ps(v0, v0, sq0);
                sq1 = _mm256_fmadd_ps(v1, v1, sq1);
                sq2 = _mm256_fmadd_ps(v2, v2, sq2);
                sq3 = _mm256_fmadd_ps(v3, v3, sq3);
                k += 32;
            }
            let sum_sq = hsum256_ps(_mm256_add_ps(_mm256_add_ps(sq0, sq1), _mm256_add_ps(sq2, sq3)));
            let inv_rms = 1.0f32 / (sum_sq * (1.0f32 / 128.0f32) + eps).sqrt();
            let v_inv_rms = _mm256_set1_ps(inv_rms);

            let mut i = 0usize;
            while i < 64 {
                let x0 = _mm256_mul_ps(
                    _mm256_mul_ps(_mm256_loadu_ps(x_head.add(i)), v_inv_rms),
                    _mm256_loadu_ps(g_ptr.add(i)),
                );
                let x1 = _mm256_mul_ps(
                    _mm256_mul_ps(_mm256_loadu_ps(x_head.add(i + 64)), v_inv_rms),
                    _mm256_loadu_ps(g_ptr.add(i + 64)),
                );
                let c = _mm256_loadu_ps(cos_s.add(i));
                let s = _mm256_loadu_ps(sin_s.add(i));
                let r0 = _mm256_fmsub_ps(x0, c, _mm256_mul_ps(x1, s));
                let r1 = _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c));
                _mm256_storeu_ps(x_head.add(i), r0);
                _mm256_storeu_ps(x_head.add(i + 64), r1);
                i += 8;
            }
        } else {
            let mut i = 0usize;
            while i < 64 {
                let x0 = _mm256_loadu_ps(x_head.add(i));
                let x1 = _mm256_loadu_ps(x_head.add(i + 64));
                let c = _mm256_loadu_ps(cos_s.add(i));
                let s = _mm256_loadu_ps(sin_s.add(i));
                let r0 = _mm256_fmsub_ps(x0, c, _mm256_mul_ps(x1, s));
                let r1 = _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c));
                _mm256_storeu_ps(x_head.add(i), r0);
                _mm256_storeu_ps(x_head.add(i + 64), r1);
                i += 8;
            }
        }
    }
}

/// Register-hoisted AVX-512 NeoX Q/K-RMSNorm + RoPE over a contiguous token span `[p_start, p_end)`
/// for `head_dim == 128` in token-major layout (`[seq_len, n_heads * 128]`).
///
/// Hoists `gamma` (`8` ZMMs) across the entire token span and `cos[p]/sin[p]` (`8` ZMMs) across all
/// `n_heads` of each token `p`, keeping peak ZMM occupancy at `26 / 32` registers (`0` stack spills).
///
/// # Safety
///
/// Caller guarantees AVX-512F/VL/BW/DQ+FMA, `buf_ptr` valid for `p_end * n_heads * 128` mutable floats, `gamma` (if `Some`) valid for 128 floats, and `cos_table_ptr`/`sin_table_ptr` valid through `(position_offset + p_end) * 64`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,fma")]
pub unsafe fn apply_norm_and_rope_neox_128_token_major_span_avx512(
    buf_ptr: *mut f32,
    p_start: usize,
    p_end: usize,
    position_offset: usize,
    n_heads: usize,
    gamma: Option<*const f32>,
    eps: f32,
    cos_table_ptr: *const f32,
    sin_table_ptr: *const f32,
) {
    // SAFETY: Upheld by caller contract (`buf_ptr` covers `[p_start..p_end]`, `gamma` 128 floats, RoPE tables cover `position_offset + p_end`).
    unsafe {
    let row_stride = n_heads * 128;
    if let Some(g_ptr) = gamma {
        let g0_0 = _mm512_loadu_ps(g_ptr.add(0));
        let g0_1 = _mm512_loadu_ps(g_ptr.add(16));
        let g0_2 = _mm512_loadu_ps(g_ptr.add(32));
        let g0_3 = _mm512_loadu_ps(g_ptr.add(48));
        let g1_0 = _mm512_loadu_ps(g_ptr.add(64));
        let g1_1 = _mm512_loadu_ps(g_ptr.add(80));
        let g1_2 = _mm512_loadu_ps(g_ptr.add(96));
        let g1_3 = _mm512_loadu_ps(g_ptr.add(112));

        for p in p_start..p_end {
            let p_pos = position_offset + p;
            let cs_off = p_pos * 64;
            let c0 = _mm512_loadu_ps(cos_table_ptr.add(cs_off));
            let c1 = _mm512_loadu_ps(cos_table_ptr.add(cs_off + 16));
            let c2 = _mm512_loadu_ps(cos_table_ptr.add(cs_off + 32));
            let c3 = _mm512_loadu_ps(cos_table_ptr.add(cs_off + 48));
            let s0 = _mm512_loadu_ps(sin_table_ptr.add(cs_off));
            let s1 = _mm512_loadu_ps(sin_table_ptr.add(cs_off + 16));
            let s2 = _mm512_loadu_ps(sin_table_ptr.add(cs_off + 32));
            let s3 = _mm512_loadu_ps(sin_table_ptr.add(cs_off + 48));

            let row_base = buf_ptr.add(p * row_stride);
            for h in 0..n_heads {
                let x_head = row_base.add(h * 128);
                let mut x0_0 = _mm512_loadu_ps(x_head.add(0));
                let mut x0_1 = _mm512_loadu_ps(x_head.add(16));
                let mut x0_2 = _mm512_loadu_ps(x_head.add(32));
                let mut x0_3 = _mm512_loadu_ps(x_head.add(48));
                let mut x1_0 = _mm512_loadu_ps(x_head.add(64));
                let mut x1_1 = _mm512_loadu_ps(x_head.add(80));
                let mut x1_2 = _mm512_loadu_ps(x_head.add(96));
                let mut x1_3 = _mm512_loadu_ps(x_head.add(112));

                let mut sq0 = _mm512_mul_ps(x0_0, x0_0);
                sq0 = _mm512_fmadd_ps(x0_1, x0_1, sq0);
                sq0 = _mm512_fmadd_ps(x0_2, x0_2, sq0);
                sq0 = _mm512_fmadd_ps(x0_3, x0_3, sq0);

                let mut sq1 = _mm512_mul_ps(x1_0, x1_0);
                sq1 = _mm512_fmadd_ps(x1_1, x1_1, sq1);
                sq1 = _mm512_fmadd_ps(x1_2, x1_2, sq1);
                sq1 = _mm512_fmadd_ps(x1_3, x1_3, sq1);

                let sum_sq = hsum512_ps(_mm512_add_ps(sq0, sq1));
                let inv_rms = 1.0 / (sum_sq * (1.0 / 128.0) + eps).sqrt();
                let v_inv_rms = _mm512_set1_ps(inv_rms);

                x0_0 = _mm512_mul_ps(_mm512_mul_ps(x0_0, v_inv_rms), g0_0);
                x0_1 = _mm512_mul_ps(_mm512_mul_ps(x0_1, v_inv_rms), g0_1);
                x0_2 = _mm512_mul_ps(_mm512_mul_ps(x0_2, v_inv_rms), g0_2);
                x0_3 = _mm512_mul_ps(_mm512_mul_ps(x0_3, v_inv_rms), g0_3);
                x1_0 = _mm512_mul_ps(_mm512_mul_ps(x1_0, v_inv_rms), g1_0);
                x1_1 = _mm512_mul_ps(_mm512_mul_ps(x1_1, v_inv_rms), g1_1);
                x1_2 = _mm512_mul_ps(_mm512_mul_ps(x1_2, v_inv_rms), g1_2);
                x1_3 = _mm512_mul_ps(_mm512_mul_ps(x1_3, v_inv_rms), g1_3);

                let r0_0 = _mm512_fmsub_ps(x0_0, c0, _mm512_mul_ps(x1_0, s0));
                let r0_1 = _mm512_fmsub_ps(x0_1, c1, _mm512_mul_ps(x1_1, s1));
                let r0_2 = _mm512_fmsub_ps(x0_2, c2, _mm512_mul_ps(x1_2, s2));
                let r0_3 = _mm512_fmsub_ps(x0_3, c3, _mm512_mul_ps(x1_3, s3));

                let r1_0 = _mm512_fmadd_ps(x0_0, s0, _mm512_mul_ps(x1_0, c0));
                let r1_1 = _mm512_fmadd_ps(x0_1, s1, _mm512_mul_ps(x1_1, c1));
                let r1_2 = _mm512_fmadd_ps(x0_2, s2, _mm512_mul_ps(x1_2, c2));
                let r1_3 = _mm512_fmadd_ps(x0_3, s3, _mm512_mul_ps(x1_3, c3));

                _mm512_storeu_ps(x_head.add(0), r0_0);
                _mm512_storeu_ps(x_head.add(16), r0_1);
                _mm512_storeu_ps(x_head.add(32), r0_2);
                _mm512_storeu_ps(x_head.add(48), r0_3);
                _mm512_storeu_ps(x_head.add(64), r1_0);
                _mm512_storeu_ps(x_head.add(80), r1_1);
                _mm512_storeu_ps(x_head.add(96), r1_2);
                _mm512_storeu_ps(x_head.add(112), r1_3);
            }
        }
    } else {
        for p in p_start..p_end {
            let p_pos = position_offset + p;
            let cs_off = p_pos * 64;
            let c0 = _mm512_loadu_ps(cos_table_ptr.add(cs_off));
            let c1 = _mm512_loadu_ps(cos_table_ptr.add(cs_off + 16));
            let c2 = _mm512_loadu_ps(cos_table_ptr.add(cs_off + 32));
            let c3 = _mm512_loadu_ps(cos_table_ptr.add(cs_off + 48));
            let s0 = _mm512_loadu_ps(sin_table_ptr.add(cs_off));
            let s1 = _mm512_loadu_ps(sin_table_ptr.add(cs_off + 16));
            let s2 = _mm512_loadu_ps(sin_table_ptr.add(cs_off + 32));
            let s3 = _mm512_loadu_ps(sin_table_ptr.add(cs_off + 48));

            let row_base = buf_ptr.add(p * row_stride);
            for h in 0..n_heads {
                let x_head = row_base.add(h * 128);
                let x0_0 = _mm512_loadu_ps(x_head.add(0));
                let x0_1 = _mm512_loadu_ps(x_head.add(16));
                let x0_2 = _mm512_loadu_ps(x_head.add(32));
                let x0_3 = _mm512_loadu_ps(x_head.add(48));
                let x1_0 = _mm512_loadu_ps(x_head.add(64));
                let x1_1 = _mm512_loadu_ps(x_head.add(80));
                let x1_2 = _mm512_loadu_ps(x_head.add(96));
                let x1_3 = _mm512_loadu_ps(x_head.add(112));

                let r0_0 = _mm512_fmsub_ps(x0_0, c0, _mm512_mul_ps(x1_0, s0));
                let r0_1 = _mm512_fmsub_ps(x0_1, c1, _mm512_mul_ps(x1_1, s1));
                let r0_2 = _mm512_fmsub_ps(x0_2, c2, _mm512_mul_ps(x1_2, s2));
                let r0_3 = _mm512_fmsub_ps(x0_3, c3, _mm512_mul_ps(x1_3, s3));

                let r1_0 = _mm512_fmadd_ps(x0_0, s0, _mm512_mul_ps(x1_0, c0));
                let r1_1 = _mm512_fmadd_ps(x0_1, s1, _mm512_mul_ps(x1_1, c1));
                let r1_2 = _mm512_fmadd_ps(x0_2, s2, _mm512_mul_ps(x1_2, c2));
                let r1_3 = _mm512_fmadd_ps(x0_3, s3, _mm512_mul_ps(x1_3, c3));

                _mm512_storeu_ps(x_head.add(0), r0_0);
                _mm512_storeu_ps(x_head.add(16), r0_1);
                _mm512_storeu_ps(x_head.add(32), r0_2);
                _mm512_storeu_ps(x_head.add(48), r0_3);
                _mm512_storeu_ps(x_head.add(64), r1_0);
                _mm512_storeu_ps(x_head.add(80), r1_1);
                _mm512_storeu_ps(x_head.add(96), r1_2);
                _mm512_storeu_ps(x_head.add(112), r1_3);
            }
        }
    }
}}

/// Applies in-place NeoX half-split RoPE rotation using AVX2+FMA.
///
/// # Safety
///
/// Caller guarantees AVX2+FMA, `x_head` valid for `2 * half_dim` mutable `f32`s, and `cos_s`/`sin_s` valid for `half_dim` `f32`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn apply_rope_neox_avx2(
    x_head: *mut f32,
    cos_s: *const f32,
    sin_s: *const f32,
    half_dim: usize,
) {
    // SAFETY: Upheld by caller contract (`x_head` spans `2 * half_dim`, `cos_s`/`sin_s` span `half_dim`).
    unsafe {
    let mut i = 0;
    while i + 8 <= half_dim {
        let x0 = _mm256_loadu_ps(x_head.add(i));
        let x1 = _mm256_loadu_ps(x_head.add(i + half_dim));
        let c = _mm256_loadu_ps(cos_s.add(i));
        let s = _mm256_loadu_ps(sin_s.add(i));

        // out0 = x0 * c - x1 * s
        let prod0 = _mm256_mul_ps(x1, s);
        let out0 = _mm256_fmsub_ps(x0, c, prod0);

        // out1 = x0 * s + x1 * c
        let prod1 = _mm256_mul_ps(x1, c);
        let out1 = _mm256_fmadd_ps(x0, s, prod1);

        _mm256_storeu_ps(x_head.add(i), out0);
        _mm256_storeu_ps(x_head.add(i + half_dim), out1);
        i += 8;
    }
    while i < half_dim {
        let x0 = *x_head.add(i);
        let x1 = *x_head.add(i + half_dim);
        let c = *cos_s.add(i);
        let s = *sin_s.add(i);
        *x_head.add(i) = x0 * c - x1 * s;
        *x_head.add(i + half_dim) = x0 * s + x1 * c;
        i += 1;
    }
}}

impl RopeTable {
    /// Pre-computes the RoPE cosine and sine tables for the specified geometry (defaults to NeoX style).
    ///
    /// Frequency formula:
    /// `freq_i = theta^(-2 * i / head_dim)`
    /// `alpha_{p, i} = p * freq_i`
    pub fn new(max_seq_len: usize, head_dim: usize, rope_theta: f32) -> Self {
        Self::new_with_neox(max_seq_len, head_dim, rope_theta, true)
    }

    /// Pre-computes the RoPE cosine and sine tables with explicit `rope_neox` mode.
    pub fn new_with_neox(max_seq_len: usize, head_dim: usize, rope_theta: f32, rope_neox: bool) -> Self {
        Self::try_new_with_neox(max_seq_len, head_dim, rope_theta, rope_neox)
            .expect("RopeTable::new_with_neox invalid geometry or overflow")
    }

    /// Checked constructor for RoPE cosine and sine tables.
    pub fn try_new_with_neox(
        max_seq_len: usize,
        head_dim: usize,
        rope_theta: f32,
        rope_neox: bool,
    ) -> Result<Self, crate::error::GeruError> {
        if head_dim % 2 != 0 {
            return Err(crate::error::GeruError::InvalidConfig(format!(
                "head_dim must be even for RoPE, got {}",
                head_dim
            )));
        }
        let half_dim = head_dim / 2;
        let total_elements = max_seq_len.checked_mul(half_dim).ok_or_else(|| {
            crate::error::GeruError::InvalidConfig(format!(
                "RopeTable size overflow: max_seq_len={} * half_dim={}",
                max_seq_len, half_dim
            ))
        })?;
        let byte_size = total_elements.checked_mul(8).ok_or_else(|| {
            crate::error::GeruError::InvalidConfig("RopeTable byte size overflow".into())
        })?;
        let _ = byte_size;

        let mut cos_table = Vec::with_capacity(total_elements);
        let mut sin_table = Vec::with_capacity(total_elements);

        for p in 0..max_seq_len {
            for i in 0..half_dim {
                let exponent = (2 * i) as f32 / (head_dim as f32);
                let freq = rope_theta.powf(-exponent);
                let alpha = (p as f32) * freq;
                cos_table.push(alpha.cos());
                sin_table.push(alpha.sin());
            }
        }

        Ok(Self {
            max_seq_len,
            head_dim,
            rope_theta,
            rope_neox,
            cos_table,
            sin_table,
        })
    }

    /// Approximate RAM footprint in bytes of `cos_table` + `sin_table`.
    #[inline]
    pub fn ram_bytes(&self) -> u64 {
        (self.cos_table.len().saturating_add(self.sin_table.len()) as u64).saturating_mul(4)
    }

    /// Validates that public `cos_table` / `sin_table` buffers still match `(max_seq_len, head_dim)` before raw-pointer SIMD use.
    fn validate_rope_tables(&self) -> Result<(), crate::error::GeruError> {
        if self.head_dim % 2 != 0 {
            return Err(crate::error::GeruError::Custom(format!(
                "RopeTable head_dim={} must be even",
                self.head_dim
            )));
        }
        let half_dim = self.head_dim / 2;
        let needed = self
            .max_seq_len
            .checked_mul(half_dim)
            .ok_or_else(|| crate::error::GeruError::Custom("RopeTable size overflow".into()))?;
        if self.cos_table.len() < needed || self.sin_table.len() < needed {
            return Err(crate::error::GeruError::DimensionMismatch {
                expected: vec![needed as u64],
                actual: vec![self.cos_table.len().min(self.sin_table.len()) as u64],
                context: "RopeTable cos_table/sin_table buffer too small".into(),
            });
        }
        Ok(())
    }

    /// Returns the pre-computed cosine slice for position `pos` of length `head_dim / 2`.
    #[inline]
    pub fn cos_slice(&self, pos: usize) -> &[f32] {
        let half_dim = self.head_dim / 2;
        let start = pos * half_dim;
        &self.cos_table[start..start + half_dim]
    }

    /// Returns the pre-computed sine slice for position `pos` of length `head_dim / 2`.
    #[inline]
    pub fn sin_slice(&self, pos: usize) -> &[f32] {
        let half_dim = self.head_dim / 2;
        let start = pos * half_dim;
        &self.sin_table[start..start + half_dim]
    }

    /// Applies RoPE rotation in-place to a single head slice of length `head_dim`.
    ///
    /// When `rope_neox == true`: NeoX half-split convention:
    /// `[x_i, x_{i + d/2}] -> [x_i * cos - x_{i+d/2} * sin, x_i * sin + x_{i+d/2} * cos]`
    ///
    /// When `rope_neox == false`: Interleaved convention:
    /// `[x_{2i}, x_{2i+1}] -> [x_{2i} * cos - x_{2i+1} * sin, x_{2i} * sin + x_{2i+1} * cos]`
    ///
    /// Preserves the Euclidean L2 norm within floating-point accuracy.
    pub fn apply_rope(&self, x_head: &mut [f32], pos: usize, head_dim: usize) {
        assert_eq!(x_head.len(), head_dim, "x_head length must equal head_dim");
        let half_dim = head_dim / 2;

        if pos < self.max_seq_len && head_dim == self.head_dim {
            let offset = pos * half_dim;
            let cos_s = &self.cos_table[offset..offset + half_dim];
            let sin_s = &self.sin_table[offset..offset + half_dim];

            if self.rope_neox {
                #[cfg(target_arch = "x86_64")]
                {
                    if crate::kernels::has_avx2() && crate::kernels::has_fma() && half_dim >= 8 {
                        // SAFETY: AVX2+FMA is checked above, `x_head` has length `2 * half_dim`, and `cos_s` / `sin_s` each have length `half_dim >= 8`.
                        unsafe {
                            apply_rope_neox_avx2(
                                x_head.as_mut_ptr(),
                                cos_s.as_ptr(),
                                sin_s.as_ptr(),
                                half_dim,
                            );
                            return;
                        }
                    }
                }
                for i in 0..half_dim {
                    let x0 = x_head[i];
                    let x1 = x_head[i + half_dim];
                    let c = cos_s[i];
                    let s = sin_s[i];
                    x_head[i] = x0 * c - x1 * s;
                    x_head[i + half_dim] = x0 * s + x1 * c;
                }
            } else {
                for i in 0..half_dim {
                    let x0 = x_head[2 * i];
                    let x1 = x_head[2 * i + 1];
                    let c = cos_s[i];
                    let s = sin_s[i];
                    x_head[2 * i] = x0 * c - x1 * s;
                    x_head[2 * i + 1] = x0 * s + x1 * c;
                }
            }
        } else {
            // Dynamic on-the-fly calculation if pos exceeds pre-computed table
            for i in 0..half_dim {
                let exponent = (2 * i) as f32 / (head_dim as f32);
                let freq = self.rope_theta.powf(-exponent);
                let alpha = (pos as f32) * freq;
                let c = alpha.cos();
                let s = alpha.sin();
                if self.rope_neox {
                    let x0 = x_head[i];
                    let x1 = x_head[i + half_dim];
                    x_head[i] = x0 * c - x1 * s;
                    x_head[i + half_dim] = x0 * s + x1 * c;
                } else {
                    let x0 = x_head[2 * i];
                    let x1 = x_head[2 * i + 1];
                    x_head[2 * i] = x0 * c - x1 * s;
                    x_head[2 * i + 1] = x0 * s + x1 * c;
                }
            }
        }
    }

    /// Optimization #10: Executes vectorized QK-Norm (if gammas present) and RoPE rotations across tokens in parallel using thread pool.
    pub fn apply_qk_norm_and_rope_batch(
        &self,
        q_buf: &mut [f32],
        k_cache: &mut [f32],
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_norm_gamma: Option<&[f32]>,
        k_norm_gamma: Option<&[f32]>,
        eps: f32,
        num_threads: usize,
    ) -> Result<(), crate::error::GeruError> {
        self.apply_qk_norm_and_rope_batch_with_layout_and_offset(
            q_buf,
            k_cache,
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            q_norm_gamma,
            k_norm_gamma,
            eps,
            num_threads,
            KvLayout::TokenMajor,
            0,
        )
    }

    /// Executes vectorized QK-Norm and RoPE rotations across tokens in parallel with a position offset.
    pub fn apply_qk_norm_and_rope_batch_with_offset(
        &self,
        q_buf: &mut [f32],
        k_cache: &mut [f32],
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_norm_gamma: Option<&[f32]>,
        k_norm_gamma: Option<&[f32]>,
        eps: f32,
        position_offset: usize,
        num_threads: usize,
    ) -> Result<(), crate::error::GeruError> {
        self.apply_qk_norm_and_rope_batch_with_layout_and_offset(
            q_buf,
            k_cache,
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            q_norm_gamma,
            k_norm_gamma,
            eps,
            num_threads,
            KvLayout::TokenMajor,
            position_offset,
        )
    }

    /// Executes vectorized QK-Norm and RoPE rotations with explicit KV cache layout contract.
    pub fn apply_qk_norm_and_rope_batch_with_layout(
        &self,
        q_buf: &mut [f32],
        k_cache: &mut [f32],
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_norm_gamma: Option<&[f32]>,
        k_norm_gamma: Option<&[f32]>,
        eps: f32,
        num_threads: usize,
        layout: KvLayout,
    ) -> Result<(), crate::error::GeruError> {
        self.apply_qk_norm_and_rope_batch_with_layout_and_offset(
            q_buf,
            k_cache,
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            q_norm_gamma,
            k_norm_gamma,
            eps,
            num_threads,
            layout,
            0,
        )
    }

    /// Validates shared Q/K buffer lengths and head geometry for batched QK-Norm + RoPE entrypoints.
    fn validate_rope_batch_buffers(
        q_buf: Option<&[f32]>,
        k_cache: &[f32],
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_norm_gamma: Option<&[f32]>,
        k_norm_gamma: Option<&[f32]>,
        layout: KvLayout,
    ) -> Result<(), crate::error::GeruError> {
        if head_dim == 0 || head_dim % 2 != 0 {
            return Err(crate::error::GeruError::DimensionMismatch {
                expected: vec![2],
                actual: vec![head_dim as u64],
                context: format!("RoPE head_dim ({}) must be non-zero and even", head_dim),
            });
        }
        if let Some(qb) = q_buf {
            let q_needed = seq_len
                .checked_mul(n_heads)
                .and_then(|v| v.checked_mul(head_dim))
                .ok_or_else(|| crate::error::GeruError::Custom("RoPE q_buf size overflow".into()))?;
            if qb.len() < q_needed {
                return Err(crate::error::GeruError::DimensionMismatch {
                    expected: vec![q_needed as u64],
                    actual: vec![qb.len() as u64],
                    context: "RoPE q_buf too small".to_string(),
                });
            }
        }
        let k_needed = match layout {
            KvLayout::TokenMajor => seq_len
                .checked_mul(n_kv_heads)
                .and_then(|v| v.checked_mul(head_dim)),
            KvLayout::HeadMajor { max_seq_len } => {
                if seq_len > max_seq_len {
                    return Err(crate::error::GeruError::DimensionMismatch {
                        expected: vec![max_seq_len as u64],
                        actual: vec![seq_len as u64],
                        context: "RoPE HeadMajor seq_len exceeds max_seq_len".to_string(),
                    });
                }
                n_kv_heads
                    .checked_mul(max_seq_len)
                    .and_then(|v| v.checked_mul(head_dim))
            }
        }
        .ok_or_else(|| crate::error::GeruError::Custom("RoPE k_cache size overflow".into()))?;
        if k_cache.len() < k_needed {
            return Err(crate::error::GeruError::DimensionMismatch {
                expected: vec![k_needed as u64],
                actual: vec![k_cache.len() as u64],
                context: "RoPE k_cache too small".to_string(),
            });
        }
        if let Some(qg) = q_norm_gamma {
            if qg.len() < head_dim {
                return Err(crate::error::GeruError::DimensionMismatch {
                    expected: vec![head_dim as u64],
                    actual: vec![qg.len() as u64],
                    context: "RoPE q_norm_gamma too small".to_string(),
                });
            }
        }
        if let Some(kg) = k_norm_gamma {
            if kg.len() < head_dim {
                return Err(crate::error::GeruError::DimensionMismatch {
                    expected: vec![head_dim as u64],
                    actual: vec![kg.len() as u64],
                    context: "RoPE k_norm_gamma too small".to_string(),
                });
            }
        }
        Ok(())
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    // SAFETY: caller guarantees AVX2+FMA, `head_dim >= 8`, `gamma` has >= `head_dim` elements,
    // and `base_ptr.add(h * head_stride)` covers `head_dim` mutable floats for `h in 0..n_heads`.
    unsafe fn in_place_rms_norm_heads_avx2(
        base_ptr: *mut f32,
        head_stride: usize,
        n_heads: usize,
        head_dim: usize,
        gamma: *const f32,
        eps: f32,
    ) {
        // SAFETY: Caller guarantees AVX2+FMA, `head_dim >= 8`, `gamma` >= `head_dim`, and `base_ptr` valid for `n_heads * head_stride`.
        unsafe {
        let inv_d = 1.0f32 / (head_dim as f32);
        for h in 0..n_heads {
            let h_ptr = base_ptr.add(h * head_stride);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= head_dim {
                let v0 = _mm256_loadu_ps(h_ptr.add(i));
                let v1 = _mm256_loadu_ps(h_ptr.add(i + 8));
                acc0 = _mm256_fmadd_ps(v0, v0, acc0);
                acc1 = _mm256_fmadd_ps(v1, v1, acc1);
                i += 16;
            }
            while i + 8 <= head_dim {
                let v0 = _mm256_loadu_ps(h_ptr.add(i));
                acc0 = _mm256_fmadd_ps(v0, v0, acc0);
                i += 8;
            }
            let mut sum_sq = hsum256_ps(_mm256_add_ps(acc0, acc1));
            while i < head_dim {
                let v = *h_ptr.add(i);
                sum_sq += v * v;
                i += 1;
            }
            let rms = 1.0f32 / (sum_sq * inv_d + eps).sqrt();
            let rms_vec = _mm256_set1_ps(rms);
            let mut j = 0usize;
            while j + 8 <= head_dim {
                let vh = _mm256_loadu_ps(h_ptr.add(j));
                let vg = _mm256_loadu_ps(gamma.add(j));
                _mm256_storeu_ps(h_ptr.add(j), _mm256_mul_ps(_mm256_mul_ps(vh, rms_vec), vg));
                j += 8;
            }
            while j < head_dim {
                *h_ptr.add(j) = (*h_ptr.add(j)) * rms * (*gamma.add(j));
                j += 1;
            }
        }
    }}

    #[inline]
    // SAFETY: caller guarantees `gamma` has >= `head_dim` elements and `base_ptr.add(h * head_stride)`
    // covers `head_dim` mutable floats for `h in 0..n_heads`.
    unsafe fn in_place_rms_norm_heads_scalar(
        base_ptr: *mut f32,
        head_stride: usize,
        n_heads: usize,
        head_dim: usize,
        gamma: &[f32],
        eps: f32,
    ) {
        // SAFETY: Caller guarantees `gamma.len() >= head_dim` and `base_ptr` valid for `n_heads * head_stride`.
        unsafe {
        for h in 0..n_heads {
            let head = std::slice::from_raw_parts_mut(base_ptr.add(h * head_stride), head_dim);
            crate::kernels::in_place_rms_norm(head, gamma, eps);
        }
    }}

    /// Executes vectorized QK-Norm and RoPE rotations with explicit KV cache layout contract and position offset.
    pub fn apply_qk_norm_and_rope_batch_with_layout_and_offset(
        &self,
        q_buf: &mut [f32],
        k_cache: &mut [f32],
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_norm_gamma: Option<&[f32]>,
        k_norm_gamma: Option<&[f32]>,
        eps: f32,
        num_threads: usize,
        layout: KvLayout,
        position_offset: usize,
    ) -> Result<(), crate::error::GeruError> {
        if seq_len == 0 {
            return Ok(());
        }
        self.validate_rope_tables()?;
        Self::validate_rope_batch_buffers(
            Some(q_buf),
            k_cache,
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            q_norm_gamma,
            k_norm_gamma,
            layout,
        )?;

        let q_dim = n_heads * head_dim;
        #[cfg(target_arch = "x86_64")]
        let half_dim = head_dim / 2;
        #[cfg(target_arch = "x86_64")]
        let is_avx2 = crate::kernels::has_avx2() && crate::kernels::has_fma();
        #[cfg(target_arch = "x86_64")]
        let rope_neox = self.rope_neox;

        let q_buf_ptr = q_buf.as_mut_ptr() as usize;
        let k_cache_ptr = k_cache.as_mut_ptr() as usize;

        #[cfg(target_arch = "x86_64")]
        let is_avx512 = crate::kernels::has_avx512f()
            && crate::kernels::has_avx512vl()
            && crate::kernels::has_avx512bw()
            && crate::kernels::has_avx512dq()
            && crate::kernels::has_fma();

        let k_head_stride = match layout {
            KvLayout::TokenMajor => head_dim,
            KvLayout::HeadMajor { max_seq_len } => max_seq_len * head_dim,
        };
        let k_p_stride = match layout {
            KvLayout::TokenMajor => n_kv_heads * head_dim,
            KvLayout::HeadMajor { .. } => head_dim,
        };
        #[cfg(target_arch = "x86_64")]
        let can_fused_128 = is_avx512 && head_dim == 128 && head_dim == self.head_dim && rope_neox;
        #[cfg(target_arch = "x86_64")]
        let can_avx2_rope = rope_neox && is_avx2 && head_dim == self.head_dim && half_dim >= 8;
        #[cfg(target_arch = "x86_64")]
        let can_avx2_norm = is_avx2 && head_dim >= 8;
        #[cfg(target_arch = "x86_64")]
        let max_p_in_table = self.max_seq_len.saturating_sub(position_offset);

        let process_tokens = |p_start: usize, p_end: usize| {
            let q_ptr = q_buf_ptr as *mut f32;
            let k_ptr = k_cache_ptr as *mut f32;

            #[cfg(target_arch = "x86_64")]
            if can_fused_128
                && layout == KvLayout::TokenMajor
                && p_end <= max_p_in_table
            {
                let cos_table_ptr = self.cos_table.as_ptr();
                let sin_table_ptr = self.sin_table.as_ptr();
                let q_gamma_ptr = q_norm_gamma.map(|g| g.as_ptr());
                let k_gamma_ptr = k_norm_gamma.map(|g| g.as_ptr());
                // SAFETY: `q_ptr`/`k_ptr` cover `[0..seq_len)` token-major rows of `n_heads * 128`
                // and `n_kv_heads * 128`, `position_offset + p_end <= max_seq_len` bounds `cos/sin`,
                // and AVX-512F/VL/BW/DQ + FMA are verified above.
                unsafe {
                    apply_norm_and_rope_neox_128_token_major_span_avx512(
                        q_ptr,
                        p_start,
                        p_end,
                        position_offset,
                        n_heads,
                        q_gamma_ptr,
                        eps,
                        cos_table_ptr,
                        sin_table_ptr,
                    );
                    apply_norm_and_rope_neox_128_token_major_span_avx512(
                        k_ptr,
                        p_start,
                        p_end,
                        position_offset,
                        n_kv_heads,
                        k_gamma_ptr,
                        eps,
                        cos_table_ptr,
                        sin_table_ptr,
                    );
                }
                return;
            }

            #[cfg(target_arch = "x86_64")]
            let table_end = p_end.min(max_p_in_table);
            let k_base_off = layout.offset(p_start, 0, n_kv_heads, head_dim);
            #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
            let mut p_iter = p_start;

            #[cfg(target_arch = "x86_64")]
            if can_fused_128 && p_iter < table_end {
                let q_gamma_ptr = q_norm_gamma.map(|g| g.as_ptr());
                let k_gamma_ptr = k_norm_gamma.map(|g| g.as_ptr());
                let mut k_tok_ptr = k_ptr.wrapping_add(k_base_off);
                for p in p_iter..table_end {
                    let offset = (position_offset + p) * half_dim;
                    let cos_ptr = self.cos_table[offset..].as_ptr();
                    let sin_ptr = self.sin_table[offset..].as_ptr();
                    // SAFETY: `q_ptr`/`k_tok_ptr` cover `n_heads`/`n_kv_heads` heads of `128`, `offset + 64 <= cos/sin.len()`, AVX-512 verified.
                    unsafe {
                        let mut q_h = q_ptr.add(p * q_dim);
                        for _ in 0..n_heads {
                            apply_fused_qk_norm_and_rope_neox_128_avx512(q_h, q_gamma_ptr, eps, cos_ptr, sin_ptr);
                            q_h = q_h.add(128);
                        }
                        let mut k_h = k_tok_ptr;
                        for _ in 0..n_kv_heads {
                            apply_fused_qk_norm_and_rope_neox_128_avx512(k_h, k_gamma_ptr, eps, cos_ptr, sin_ptr);
                            k_h = k_h.add(k_head_stride);
                        }
                    }
                    k_tok_ptr = k_tok_ptr.wrapping_add(k_p_stride);
                }
                p_iter = table_end;
            }

            if p_iter >= p_end {
                return;
            }

            // Norm Q & K for remaining `[p_iter..p_end)`
            let mut k_tok_off = k_base_off + (p_iter - p_start) * k_p_stride;
            for p in p_iter..p_end {
                if let Some(q_g) = q_norm_gamma {
                    // SAFETY: `q_ptr.add(p * q_dim)` covers `n_heads * head_dim` floats; `q_g.len() >= head_dim`.
                    unsafe {
                        #[cfg(target_arch = "x86_64")]
                        if can_avx2_norm {
                            Self::in_place_rms_norm_heads_avx2(q_ptr.add(p * q_dim), head_dim, n_heads, head_dim, q_g.as_ptr(), eps);
                        } else {
                            Self::in_place_rms_norm_heads_scalar(q_ptr.add(p * q_dim), head_dim, n_heads, head_dim, q_g, eps);
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        Self::in_place_rms_norm_heads_scalar(q_ptr.add(p * q_dim), head_dim, n_heads, head_dim, q_g, eps);
                    }
                }
                if let Some(k_g) = k_norm_gamma {
                    // SAFETY: `k_ptr.add(k_tok_off)` + `kv * k_head_stride` covers `n_kv_heads` heads of `head_dim`; `k_g.len() >= head_dim`.
                    unsafe {
                        #[cfg(target_arch = "x86_64")]
                        if can_avx2_norm {
                            Self::in_place_rms_norm_heads_avx2(k_ptr.add(k_tok_off), k_head_stride, n_kv_heads, head_dim, k_g.as_ptr(), eps);
                        } else {
                            Self::in_place_rms_norm_heads_scalar(k_ptr.add(k_tok_off), k_head_stride, n_kv_heads, head_dim, k_g, eps);
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        Self::in_place_rms_norm_heads_scalar(k_ptr.add(k_tok_off), k_head_stride, n_kv_heads, head_dim, k_g, eps);
                    }
                }
                k_tok_off += k_p_stride;
            }

            // RoPE for `[p_iter..table_end)` (precomputed AVX2 NeoX path) and `[table_end..p_end)` (fallback)
            #[cfg(target_arch = "x86_64")]
            if can_avx2_rope && p_iter < table_end {
                let mut k_tok_ptr = k_ptr.wrapping_add(k_base_off + (p_iter - p_start) * k_p_stride);
                for p in p_iter..table_end {
                    let offset = (position_offset + p) * half_dim;
                    let cos_ptr = self.cos_table[offset..].as_ptr();
                    let sin_ptr = self.sin_table[offset..].as_ptr();
                    // SAFETY: `q_ptr`/`k_tok_ptr` bounds verified; `offset + half_dim <= cos/sin.len()`; AVX2+FMA verified.
                    unsafe {
                        let mut q_h = q_ptr.add(p * q_dim);
                        for _ in 0..n_heads {
                            apply_rope_neox_avx2(q_h, cos_ptr, sin_ptr, half_dim);
                            q_h = q_h.add(head_dim);
                        }
                        let mut k_h = k_tok_ptr;
                        for _ in 0..n_kv_heads {
                            apply_rope_neox_avx2(k_h, cos_ptr, sin_ptr, half_dim);
                            k_h = k_h.add(k_head_stride);
                        }
                    }
                    k_tok_ptr = k_tok_ptr.wrapping_add(k_p_stride);
                }
                p_iter = table_end;
            }

            let mut k_tok_off_tail = k_base_off + (p_iter - p_start) * k_p_stride;
            for p in p_iter..p_end {
                let p_pos = position_offset + p;
                for h in 0..n_heads {
                    // SAFETY: raw pointers are slice-derived; `validate_rope_batch_buffers` verified lengths.
                    let head = unsafe { std::slice::from_raw_parts_mut(q_ptr.add(p * q_dim + h * head_dim), head_dim) };
                    self.apply_rope(head, p_pos, head_dim);
                }
                for kv in 0..n_kv_heads {
                    // SAFETY: raw pointers are slice-derived; `validate_rope_batch_buffers` verified lengths.
                    let head = unsafe { std::slice::from_raw_parts_mut(k_ptr.add(k_tok_off_tail + kv * k_head_stride), head_dim) };
                    self.apply_rope(head, p_pos, head_dim);
                }
                k_tok_off_tail += k_p_stride;
            }
        };

        if num_threads <= 1 || seq_len <= 1 {
            process_tokens(0, seq_len);
            return Ok(());
        }

        let tile = if seq_len >= 16 { 4 } else { 1 };
        let num_tiles = seq_len.div_ceil(tile);
        let n_workers = num_threads
            .min(num_tiles)
            .min(crate::kernels::global_thread_pool().size())
            .min(crate::kernels::MAX_STACK_TASKS)
            .max(1);
        let next_tile = std::sync::atomic::AtomicUsize::new(0);
        let next_tile_ref = &next_tile;
        let process_tokens_ref = &process_tokens;
        let mut tasks: [Option<_>; crate::kernels::MAX_STACK_TASKS] = std::array::from_fn(|_| None);
        let mut task_count = 0usize;

        for _ in 0..n_workers {
            tasks[task_count] = Some(move || {
                loop {
                    let t_idx = next_tile_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if t_idx >= num_tiles {
                        break;
                    }
                    let p_start = t_idx * tile;
                    let p_end = (p_start + tile).min(seq_len);
                    process_tokens_ref(p_start, p_end);
                }
            });
            task_count += 1;
        }

        crate::kernels::global_thread_pool().execute_batch_scoped_slice(&mut tasks[..task_count])?;
        Ok(())
    }

    /// Optimization #10: Executes vectorized K-Norm (if gamma present) and RoPE rotations across tokens in parallel.
    pub fn apply_k_norm_and_rope_batch(
        &self,
        k_cache: &mut [f32],
        seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        k_norm_gamma: Option<&[f32]>,
        eps: f32,
        num_threads: usize,
    ) -> Result<(), crate::error::GeruError> {
        self.apply_k_norm_and_rope_batch_with_layout(
            k_cache,
            seq_len,
            n_kv_heads,
            head_dim,
            k_norm_gamma,
            eps,
            num_threads,
            KvLayout::TokenMajor,
        )
    }

    /// Executes vectorized K-Norm and RoPE rotations across tokens in parallel with explicit KV cache layout contract.
    pub fn apply_k_norm_and_rope_batch_with_layout(
        &self,
        k_cache: &mut [f32],
        seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        k_norm_gamma: Option<&[f32]>,
        eps: f32,
        num_threads: usize,
        layout: KvLayout,
    ) -> Result<(), crate::error::GeruError> {
        if seq_len == 0 {
            return Ok(());
        }
        self.validate_rope_tables()?;
        Self::validate_rope_batch_buffers(
            None,
            k_cache,
            seq_len,
            0,
            n_kv_heads,
            head_dim,
            None,
            k_norm_gamma,
            layout,
        )?;

        #[cfg(target_arch = "x86_64")]
        let half_dim = head_dim / 2;
        #[cfg(target_arch = "x86_64")]
        let is_avx2 = crate::kernels::has_avx2() && crate::kernels::has_fma();
        #[cfg(target_arch = "x86_64")]
        let rope_neox = self.rope_neox;

        let k_cache_ptr = k_cache.as_mut_ptr() as usize;

        #[cfg(target_arch = "x86_64")]
        let is_avx512 = crate::kernels::has_avx512f()
            && crate::kernels::has_avx512vl()
            && crate::kernels::has_avx512bw()
            && crate::kernels::has_avx512dq()
            && crate::kernels::has_fma();

        let k_head_stride = match layout {
            KvLayout::TokenMajor => head_dim,
            KvLayout::HeadMajor { max_seq_len } => max_seq_len * head_dim,
        };
        let k_p_stride = match layout {
            KvLayout::TokenMajor => n_kv_heads * head_dim,
            KvLayout::HeadMajor { .. } => head_dim,
        };
        #[cfg(target_arch = "x86_64")]
        let can_fused_128 = is_avx512 && head_dim == 128 && head_dim == self.head_dim && rope_neox;
        #[cfg(target_arch = "x86_64")]
        let can_avx2_rope = rope_neox && is_avx2 && head_dim == self.head_dim && half_dim >= 8;
        #[cfg(target_arch = "x86_64")]
        let can_avx2_norm = is_avx2 && head_dim >= 8;
        #[cfg(target_arch = "x86_64")]
        let max_p_in_table = self.max_seq_len;

        let process_tokens = |p_start: usize, p_end: usize| {
            let k_ptr = k_cache_ptr as *mut f32;

            #[cfg(target_arch = "x86_64")]
            if can_fused_128
                && layout == KvLayout::TokenMajor
                && p_end <= max_p_in_table
            {
                let cos_table_ptr = self.cos_table.as_ptr();
                let sin_table_ptr = self.sin_table.as_ptr();
                let k_gamma_ptr = k_norm_gamma.map(|g| g.as_ptr());
                // SAFETY: AVX-512BF16/FMA verified (`can_fused_128`); `k_ptr`, `k_gamma_ptr`, and `cos/sin` tables cover `[p_start..p_end]`.
                unsafe {
                    apply_norm_and_rope_neox_128_token_major_span_avx512(
                        k_ptr,
                        p_start,
                        p_end,
                        0,
                        n_kv_heads,
                        k_gamma_ptr,
                        eps,
                        cos_table_ptr,
                        sin_table_ptr,
                    );
                }
                return;
            }

            #[cfg(target_arch = "x86_64")]
            let table_end = p_end.min(max_p_in_table);
            let k_base_off = layout.offset(p_start, 0, n_kv_heads, head_dim);
            #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
            let mut p_iter = p_start;

            #[cfg(target_arch = "x86_64")]
            if can_fused_128 && p_iter < table_end {
                let k_gamma_ptr = k_norm_gamma.map(|g| g.as_ptr());
                let mut k_tok_ptr = k_ptr.wrapping_add(k_base_off);
                for p in p_iter..table_end {
                    let offset = p * half_dim;
                    let cos_ptr = self.cos_table[offset..].as_ptr();
                    let sin_ptr = self.sin_table[offset..].as_ptr();
                    // SAFETY: `k_tok_ptr` covers `n_kv_heads` heads of `128`, `offset + 64 <= cos/sin.len()`, AVX-512 verified.
                    unsafe {
                        let mut k_h = k_tok_ptr;
                        for _ in 0..n_kv_heads {
                            apply_fused_qk_norm_and_rope_neox_128_avx512(k_h, k_gamma_ptr, eps, cos_ptr, sin_ptr);
                            k_h = k_h.add(k_head_stride);
                        }
                    }
                    k_tok_ptr = k_tok_ptr.wrapping_add(k_p_stride);
                }
                p_iter = table_end;
            }

            if p_iter >= p_end {
                return;
            }

            // 1. K-Norm across remaining `[p_iter..p_end)`
            if let Some(k_g) = k_norm_gamma {
                let mut k_tok_off = k_base_off + (p_iter - p_start) * k_p_stride;
                for _p in p_iter..p_end {
                    // SAFETY: `k_ptr.add(k_tok_off)` + `kv * k_head_stride` covers `n_kv_heads` heads of `head_dim`; `k_g.len() >= head_dim`.
                    unsafe {
                        #[cfg(target_arch = "x86_64")]
                        if can_avx2_norm {
                            Self::in_place_rms_norm_heads_avx2(k_ptr.add(k_tok_off), k_head_stride, n_kv_heads, head_dim, k_g.as_ptr(), eps);
                        } else {
                            Self::in_place_rms_norm_heads_scalar(k_ptr.add(k_tok_off), k_head_stride, n_kv_heads, head_dim, k_g, eps);
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        Self::in_place_rms_norm_heads_scalar(k_ptr.add(k_tok_off), k_head_stride, n_kv_heads, head_dim, k_g, eps);
                    }
                    k_tok_off += k_p_stride;
                }
            }

            // 2. RoPE
            #[cfg(target_arch = "x86_64")]
            if can_avx2_rope && p_iter < table_end {
                let mut k_tok_ptr = k_ptr.wrapping_add(k_base_off + (p_iter - p_start) * k_p_stride);
                for p in p_iter..table_end {
                    let offset = p * half_dim;
                    let cos_ptr = self.cos_table[offset..].as_ptr();
                    let sin_ptr = self.sin_table[offset..].as_ptr();
                    // SAFETY: `k_tok_ptr` bounds verified; `offset + half_dim <= cos/sin.len()`; AVX2+FMA verified.
                    unsafe {
                        let mut k_h = k_tok_ptr;
                        for _ in 0..n_kv_heads {
                            apply_rope_neox_avx2(k_h, cos_ptr, sin_ptr, half_dim);
                            k_h = k_h.add(k_head_stride);
                        }
                    }
                    k_tok_ptr = k_tok_ptr.wrapping_add(k_p_stride);
                }
                p_iter = table_end;
            }

            let mut k_tok_off_tail = k_base_off + (p_iter - p_start) * k_p_stride;
            for p in p_iter..p_end {
                for kv in 0..n_kv_heads {
                    // SAFETY: raw pointers are slice-derived; `validate_rope_batch_buffers` verified lengths.
                    let head = unsafe { std::slice::from_raw_parts_mut(k_ptr.add(k_tok_off_tail + kv * k_head_stride), head_dim) };
                    self.apply_rope(head, p, head_dim);
                }
                k_tok_off_tail += k_p_stride;
            }
        };

        if num_threads <= 1 || seq_len <= 1 {
            process_tokens(0, seq_len);
            return Ok(());
        }

        let tile = if seq_len >= 16 { 4 } else { 1 };
        let num_tiles = seq_len.div_ceil(tile);
        let n_workers = num_threads
            .min(num_tiles)
            .min(crate::kernels::global_thread_pool().size())
            .min(crate::kernels::MAX_STACK_TASKS)
            .max(1);
        let next_tile = std::sync::atomic::AtomicUsize::new(0);
        let next_tile_ref = &next_tile;
        let process_tokens_ref = &process_tokens;
        let mut tasks: [Option<_>; crate::kernels::MAX_STACK_TASKS] = std::array::from_fn(|_| None);
        let mut task_count = 0usize;

        for _ in 0..n_workers {
            tasks[task_count] = Some(move || {
                loop {
                    let t_idx = next_tile_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if t_idx >= num_tiles {
                        break;
                    }
                    let p_start = t_idx * tile;
                    let p_end = (p_start + tile).min(seq_len);
                    process_tokens_ref(p_start, p_end);
                }
            });
            task_count += 1;
        }

        crate::kernels::global_thread_pool().execute_batch_scoped_slice(&mut tasks[..task_count])?;
        Ok(())
    }

    /// Fused zero-barrier QK-RMSNorm + NeoX RoPE + BF16/Head-Major KV packer (`head_dim = 128`).
    ///
    /// In a single parallel dynamic-tile pass (`0` extra barriers):
    /// 1. Reads `q_buf` (`[seq_len, n_heads * 128]` `f32`), applies Q-Norm + RoPE in ZMM registers,
    ///    and writes BF16 directly to `q_bf16_out` (`[seq_len, n_heads * 128]` `u16`, skipping `f32` writeback).
    /// 2. Reads `k_cache` (`[seq_len, n_kv_heads * 128]` `f32`), applies K-Norm + RoPE in ZMM registers,
    ///    and writes BF16 directly into Head-Major `k_hm_bf16_out` (`[n_kv_heads, seq_len, 128]` `u16`).
    /// 3. Transposes `v_cache` (`[seq_len, n_kv_heads * 128]` `f32`) into Head-Major `v_hm_f32_out`
    ///    (`[n_kv_heads, seq_len, 128]` `f32`) eliminating `4 KiB` L1D set-conflict thrashing.
    #[cfg(target_arch = "x86_64")]
    pub fn prepare_qkv_rope_and_pack_head_major_bf16(
        &self,
        q_buf: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        q_bf16_out: &mut [u16],
        k_hm_bf16_out: &mut [u16],
        v_hm_f32_out: &mut [f32],
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        q_norm_gamma: Option<&[f32]>,
        k_norm_gamma: Option<&[f32]>,
        eps: f32,
        position_offset: usize,
        num_threads: usize,
    ) -> Result<(), crate::error::GeruError> {
        if seq_len == 0 {
            return Ok(());
        }
        if !(crate::kernels::has_avx512bf16()
            && crate::kernels::has_avx512f()
            && crate::kernels::has_avx512vl()
            && crate::kernels::has_avx512bw()
            && crate::kernels::has_avx512dq()
            && crate::kernels::has_fma())
        {
            return Err(crate::error::GeruError::Custom(
                "prepare_qkv_rope_and_pack_head_major_bf16 requires AVX-512BF16 + AVX-512F/VL/BW/DQ + FMA".into(),
            ));
        }
        if self.head_dim != 128 || !self.rope_neox {
            return Err(crate::error::GeruError::Custom(
                "prepare_qkv_rope_and_pack_head_major_bf16 requires head_dim=128 and rope_neox=true".into(),
            ));
        }
        self.validate_rope_tables()?;
        let pos_end = position_offset.checked_add(seq_len).ok_or_else(|| {
            crate::error::GeruError::Custom("RoPE position_offset + seq_len overflow".into())
        })?;
        if pos_end > self.max_seq_len {
            return Err(crate::error::GeruError::DimensionMismatch {
                expected: vec![self.max_seq_len as u64],
                actual: vec![pos_end as u64],
                context: "prepare_qkv_rope_and_pack_head_major_bf16 exceeds max_seq_len".into(),
            });
        }
        let q_needed = seq_len
            .checked_mul(n_heads)
            .and_then(|v| v.checked_mul(128))
            .ok_or_else(|| crate::error::GeruError::Custom("HM-BF16 q_buf size overflow".into()))?;
        let kv_src_needed = seq_len
            .checked_mul(n_kv_heads)
            .and_then(|v| v.checked_mul(128))
            .ok_or_else(|| crate::error::GeruError::Custom("HM-BF16 kv_cache size overflow".into()))?;
        let kv_stride = kv_hm_stride_toks(seq_len);
        let kv_hm_needed = n_kv_heads
            .checked_mul(kv_stride)
            .and_then(|v| v.checked_mul(128))
            .ok_or_else(|| crate::error::GeruError::Custom("HM-BF16 kv_hm_out size overflow".into()))?;
        if q_buf.len() < q_needed
            || q_bf16_out.len() < q_needed
            || k_cache.len() < kv_src_needed
            || v_cache.len() < kv_src_needed
            || k_hm_bf16_out.len() < kv_hm_needed
            || v_hm_f32_out.len() < kv_hm_needed
        {
            return Err(crate::error::GeruError::DimensionMismatch {
                expected: vec![q_needed as u64, kv_src_needed as u64, kv_hm_needed as u64],
                actual: vec![
                    q_buf.len().min(q_bf16_out.len()) as u64,
                    k_cache.len().min(v_cache.len()) as u64,
                    k_hm_bf16_out.len().min(v_hm_f32_out.len()) as u64,
                ],
                context: "prepare_qkv_rope_and_pack_head_major_bf16 buffer too small".into(),
            });
        }
        if q_norm_gamma.is_some_and(|g| g.len() < 128) || k_norm_gamma.is_some_and(|g| g.len() < 128) {
            return Err(crate::error::GeruError::Custom(
                "prepare_qkv_rope_and_pack_head_major_bf16 norm gamma shorter than 128".into(),
            ));
        }

        let q_src_addr = q_buf.as_ptr() as usize;
        let k_src_addr = k_cache.as_ptr() as usize;
        let v_src_addr = v_cache.as_ptr() as usize;
        let q_dst_addr = q_bf16_out.as_mut_ptr() as usize;
        let k_dst_addr = k_hm_bf16_out.as_mut_ptr() as usize;
        let v_dst_addr = v_hm_f32_out.as_mut_ptr() as usize;
        let cos_addr = self.cos_table.as_ptr() as usize;
        let sin_addr = self.sin_table.as_ptr() as usize;
        let qg_addr = q_norm_gamma.map_or(0usize, |g| g.as_ptr() as usize);
        let kg_addr = k_norm_gamma.map_or(0usize, |g| g.as_ptr() as usize);

        let run_span = |p_start: usize, p_end: usize| {
            let qg_ptr = if qg_addr == 0 { None } else { Some(qg_addr as *const f32) };
            let kg_ptr = if kg_addr == 0 { None } else { Some(kg_addr as *const f32) };
            // SAFETY: caller validated buffer lengths, disjointness, and AVX-512BF16 support;
            // each worker processes disjoint token spans `[p_start, p_end)`.
            unsafe {
                rope_norm_pack_q_bf16_128_span_avx512(
                    q_src_addr as *const f32,
                    q_dst_addr as *mut u16,
                    p_start,
                    p_end,
                    position_offset,
                    n_heads,
                    qg_ptr,
                    eps,
                    cos_addr as *const f32,
                    sin_addr as *const f32,
                );
                rope_norm_pack_kv_hm_bf16_f32_128_span_avx512(
                    k_src_addr as *const f32,
                    v_src_addr as *const f32,
                    k_dst_addr as *mut u16,
                    v_dst_addr as *mut f32,
                    p_start,
                    p_end,
                    position_offset,
                    kv_stride,
                    n_kv_heads,
                    kg_ptr,
                    eps,
                    cos_addr as *const f32,
                    sin_addr as *const f32,
                );
            }
        };

        run_contiguous_token_spans(seq_len, num_threads, &run_span)
    }

    /// Fused KV-only K-RMSNorm + NeoX RoPE + Head-Major BF16/FP32 packer (`head_dim = 128`)
    /// plus sliced `q_count` query tokens (`N=1` or `N=M` final-layer slicing).
    #[cfg(target_arch = "x86_64")]
    pub fn prepare_kv_and_sliced_q_rope_pack_head_major_bf16(
        &self,
        q_buf: &[f32],
        q_positions: &[usize],
        k_cache: &[f32],
        v_cache: &[f32],
        q_bf16_out: &mut [u16],
        k_hm_bf16_out: &mut [u16],
        v_hm_f32_out: &mut [f32],
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        q_norm_gamma: Option<&[f32]>,
        k_norm_gamma: Option<&[f32]>,
        eps: f32,
        num_threads: usize,
    ) -> Result<(), crate::error::GeruError> {
        if kv_len == 0 {
            return Ok(());
        }
        if !(crate::kernels::has_avx512bf16()
            && crate::kernels::has_avx512f()
            && crate::kernels::has_avx512vl()
            && crate::kernels::has_avx512bw()
            && crate::kernels::has_avx512dq()
            && crate::kernels::has_fma())
        {
            return Err(crate::error::GeruError::Custom(
                "prepare_kv_and_sliced_q_rope_pack_head_major_bf16 requires AVX-512BF16 + AVX-512F/VL/BW/DQ + FMA".into(),
            ));
        }
        if self.head_dim != 128 || !self.rope_neox {
            return Err(crate::error::GeruError::Custom(
                "prepare_kv_and_sliced_q_rope_pack_head_major_bf16 requires head_dim=128 and rope_neox=true".into(),
            ));
        }
        self.validate_rope_tables()?;
        if kv_len > self.max_seq_len {
            return Err(crate::error::GeruError::DimensionMismatch {
                expected: vec![self.max_seq_len as u64],
                actual: vec![kv_len as u64],
                context: "prepare_kv_and_sliced_q_rope_pack_head_major_bf16 kv_len exceeds max_seq_len".into(),
            });
        }
        let q_count = q_positions.len();
        for &p_pos in q_positions {
            if p_pos >= self.max_seq_len {
                return Err(crate::error::GeruError::DimensionMismatch {
                    expected: vec![self.max_seq_len as u64],
                    actual: vec![p_pos as u64],
                    context: "prepare_kv_and_sliced_q_rope_pack_head_major_bf16 q_pos >= max_seq_len".into(),
                });
            }
        }
        let q_needed = q_count
            .checked_mul(n_heads)
            .and_then(|v| v.checked_mul(128))
            .ok_or_else(|| crate::error::GeruError::Custom("HM-BF16 sliced q_buf size overflow".into()))?;
        let kv_src_needed = kv_len
            .checked_mul(n_kv_heads)
            .and_then(|v| v.checked_mul(128))
            .ok_or_else(|| crate::error::GeruError::Custom("HM-BF16 kv_cache size overflow".into()))?;
        let kv_stride = kv_hm_stride_toks(kv_len);
        let kv_hm_needed = n_kv_heads
            .checked_mul(kv_stride)
            .and_then(|v| v.checked_mul(128))
            .ok_or_else(|| crate::error::GeruError::Custom("HM-BF16 kv_hm_out size overflow".into()))?;
        if q_buf.len() < q_needed
            || q_bf16_out.len() < q_needed
            || k_cache.len() < kv_src_needed
            || v_cache.len() < kv_src_needed
            || k_hm_bf16_out.len() < kv_hm_needed
            || v_hm_f32_out.len() < kv_hm_needed
        {
            return Err(crate::error::GeruError::DimensionMismatch {
                expected: vec![q_needed as u64, kv_src_needed as u64, kv_hm_needed as u64],
                actual: vec![
                    q_buf.len().min(q_bf16_out.len()) as u64,
                    k_cache.len().min(v_cache.len()) as u64,
                    k_hm_bf16_out.len().min(v_hm_f32_out.len()) as u64,
                ],
                context: "prepare_kv_and_sliced_q_rope_pack_head_major_bf16 buffer too small".into(),
            });
        }
        if q_norm_gamma.is_some_and(|g| g.len() < 128) || k_norm_gamma.is_some_and(|g| g.len() < 128) {
            return Err(crate::error::GeruError::Custom(
                "prepare_kv_and_sliced_q_rope_pack_head_major_bf16 norm gamma shorter than 128".into(),
            ));
        }

        let cos_ptr = self.cos_table.as_ptr();
        let sin_ptr = self.sin_table.as_ptr();
        let qg_ptr = q_norm_gamma.map(|g| g.as_ptr());

        // Pack the M sliced query tokens (typically M = 1) directly into `q_bf16_out`.
        for m in 0..q_count {
            let p_pos = q_positions[m];
            // SAFETY: `q_buf` has `q_count * n_heads * 128` f32s, `q_bf16_out` has matching u16s,
            // `p_pos < self.max_seq_len`, and AVX-512BF16 features were checked above.
            unsafe {
                rope_norm_pack_q_bf16_128_span_avx512(
                    q_buf.as_ptr().add(m * n_heads * 128),
                    q_bf16_out.as_mut_ptr().add(m * n_heads * 128),
                    0,
                    1,
                    p_pos,
                    n_heads,
                    qg_ptr,
                    eps,
                    cos_ptr,
                    sin_ptr,
                );
            }
        }

        let k_src_addr = k_cache.as_ptr() as usize;
        let v_src_addr = v_cache.as_ptr() as usize;
        let k_dst_addr = k_hm_bf16_out.as_mut_ptr() as usize;
        let v_dst_addr = v_hm_f32_out.as_mut_ptr() as usize;
        let cos_addr = cos_ptr as usize;
        let sin_addr = sin_ptr as usize;
        let kg_addr = k_norm_gamma.map_or(0usize, |g| g.as_ptr() as usize);

        let run_kv_span = |p_start: usize, p_end: usize| {
            let kg_ptr = if kg_addr == 0 { None } else { Some(kg_addr as *const f32) };
            // SAFETY: AVX-512BF16/FMA verified at entry; disjoint token spans `[p_start..p_end)` stay within `k_cache`/`v_cache` and output buffers.
            unsafe {
                rope_norm_pack_kv_hm_bf16_f32_128_span_avx512(
                    k_src_addr as *const f32,
                    v_src_addr as *const f32,
                    k_dst_addr as *mut u16,
                    v_dst_addr as *mut f32,
                    p_start,
                    p_end,
                    0,
                    kv_stride,
                    n_kv_heads,
                    kg_ptr,
                    eps,
                    cos_addr as *const f32,
                    sin_addr as *const f32,
                );
            }
        };

        run_contiguous_token_spans(kv_len, num_threads, &run_kv_span)
    }

    /// Fused zero-barrier QK-RMSNorm + NeoX RoPE + Head-Major KV packer (`head_dim = 128`).
    #[cfg(target_arch = "x86_64")]
    fn prepare_q_rope_and_pack_kv_head_major_generic<K: Copy, F>(
        &self,
        q_buf: &mut [f32],
        k_cache: &[f32],
        v_cache: &[f32],
        k_hm_out: &mut [K],
        v_hm_f32_out: &mut [f32],
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        q_norm_gamma: Option<&[f32]>,
        k_norm_gamma: Option<&[f32]>,
        eps: f32,
        position_offset: usize,
        num_threads: usize,
        label: &str,
        pack_kv: F,
    ) -> Result<(), crate::error::GeruError>
    where
        F: Fn(*const f32, *const f32, *mut K, *mut f32, usize, usize, usize, usize, usize, Option<*const f32>, f32, *const f32, *const f32) + Sync,
    {
        if self.head_dim != 128 || !self.rope_neox {
            return Err(crate::error::GeruError::Custom(format!(
                "{} requires head_dim=128 and rope_neox=true",
                label
            )));
        }
        self.validate_rope_tables()?;
        let pos_end = position_offset.checked_add(seq_len).ok_or_else(|| {
            crate::error::GeruError::Custom("RoPE position_offset + seq_len overflow".into())
        })?;
        if pos_end > self.max_seq_len {
            return Err(crate::error::GeruError::DimensionMismatch {
                expected: vec![self.max_seq_len as u64],
                actual: vec![pos_end as u64],
                context: format!("{} exceeds max_seq_len", label),
            });
        }
        let q_needed = seq_len
            .checked_mul(n_heads)
            .and_then(|v| v.checked_mul(128))
            .ok_or_else(|| crate::error::GeruError::Custom(format!("{} q_buf size overflow", label)))?;
        let kv_src_needed = seq_len
            .checked_mul(n_kv_heads)
            .and_then(|v| v.checked_mul(128))
            .ok_or_else(|| crate::error::GeruError::Custom(format!("{} kv_cache size overflow", label)))?;
        let kv_stride = kv_hm_stride_toks(seq_len);
        let kv_hm_needed = n_kv_heads
            .checked_mul(kv_stride)
            .and_then(|v| v.checked_mul(128))
            .ok_or_else(|| crate::error::GeruError::Custom(format!("{} kv_hm_out size overflow", label)))?;
        if q_buf.len() < q_needed
            || k_cache.len() < kv_src_needed
            || v_cache.len() < kv_src_needed
            || k_hm_out.len() < kv_hm_needed
            || v_hm_f32_out.len() < kv_hm_needed
        {
            return Err(crate::error::GeruError::DimensionMismatch {
                expected: vec![q_needed as u64, kv_src_needed as u64, kv_hm_needed as u64],
                actual: vec![
                    q_buf.len() as u64,
                    k_cache.len().min(v_cache.len()) as u64,
                    k_hm_out.len().min(v_hm_f32_out.len()) as u64,
                ],
                context: format!("{} buffer too small", label),
            });
        }
        if q_norm_gamma.is_some_and(|g| g.len() < 128) || k_norm_gamma.is_some_and(|g| g.len() < 128) {
            return Err(crate::error::GeruError::Custom(format!(
                "{} norm gamma shorter than 128",
                label
            )));
        }

        let q_addr = q_buf.as_mut_ptr() as usize;
        let k_src_addr = k_cache.as_ptr() as usize;
        let v_src_addr = v_cache.as_ptr() as usize;
        let k_dst_addr = k_hm_out.as_mut_ptr() as usize;
        let v_dst_addr = v_hm_f32_out.as_mut_ptr() as usize;
        let cos_addr = self.cos_table.as_ptr() as usize;
        let sin_addr = self.sin_table.as_ptr() as usize;
        let qg_addr = q_norm_gamma.map_or(0usize, |g| g.as_ptr() as usize);
        let kg_addr = k_norm_gamma.map_or(0usize, |g| g.as_ptr() as usize);
        let pack_kv_ref = &pack_kv;

        let run_span = |p_start: usize, p_end: usize| {
            let qg_ptr = if qg_addr == 0 { None } else { Some(qg_addr as *const f32) };
            let kg_ptr = if kg_addr == 0 { None } else { Some(kg_addr as *const f32) };
            // SAFETY: caller validated buffer lengths, disjointness, and CPU ISA support;
            // each worker processes disjoint token spans `[p_start, p_end)`.
            unsafe {
                rope_norm_q_inplace_128_span_avx2(
                    q_addr as *mut f32,
                    p_start,
                    p_end,
                    position_offset,
                    n_heads,
                    qg_ptr,
                    eps,
                    cos_addr as *const f32,
                    sin_addr as *const f32,
                );
            }
            pack_kv_ref(
                k_src_addr as *const f32,
                v_src_addr as *const f32,
                k_dst_addr as *mut K,
                v_dst_addr as *mut f32,
                p_start,
                p_end,
                position_offset,
                kv_stride,
                n_kv_heads,
                kg_ptr,
                eps,
                cos_addr as *const f32,
                sin_addr as *const f32,
            );
        };

        run_contiguous_token_spans(seq_len, num_threads, &run_span)
    }

    /// Fused KV-only K-RMSNorm + NeoX RoPE + Head-Major packer (`head_dim = 128`)
    /// plus sliced `q_positions.len()` query tokens in-place inside `q_buf`.
    #[cfg(target_arch = "x86_64")]
    fn prepare_kv_and_sliced_q_rope_pack_head_major_generic<K: Copy, F>(
        &self,
        q_buf: &mut [f32],
        q_positions: &[usize],
        k_cache: &[f32],
        v_cache: &[f32],
        k_hm_out: &mut [K],
        v_hm_f32_out: &mut [f32],
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        q_norm_gamma: Option<&[f32]>,
        k_norm_gamma: Option<&[f32]>,
        eps: f32,
        num_threads: usize,
        label: &str,
        pack_kv: F,
    ) -> Result<(), crate::error::GeruError>
    where
        F: Fn(*const f32, *const f32, *mut K, *mut f32, usize, usize, usize, usize, usize, Option<*const f32>, f32, *const f32, *const f32) + Sync,
    {
        if self.head_dim != 128 || !self.rope_neox {
            return Err(crate::error::GeruError::Custom(format!(
                "{} requires head_dim=128 and rope_neox=true",
                label
            )));
        }
        self.validate_rope_tables()?;
        if kv_len > self.max_seq_len {
            return Err(crate::error::GeruError::DimensionMismatch {
                expected: vec![self.max_seq_len as u64],
                actual: vec![kv_len as u64],
                context: format!("{} kv_len exceeds max_seq_len", label),
            });
        }
        let q_count = q_positions.len();
        for &p_pos in q_positions {
            if p_pos >= self.max_seq_len {
                return Err(crate::error::GeruError::DimensionMismatch {
                    expected: vec![self.max_seq_len as u64],
                    actual: vec![p_pos as u64],
                    context: format!("{} q_pos >= max_seq_len", label),
                });
            }
        }
        let q_needed = q_count
            .checked_mul(n_heads)
            .and_then(|v| v.checked_mul(128))
            .ok_or_else(|| crate::error::GeruError::Custom(format!("{} sliced q_buf size overflow", label)))?;
        let kv_src_needed = kv_len
            .checked_mul(n_kv_heads)
            .and_then(|v| v.checked_mul(128))
            .ok_or_else(|| crate::error::GeruError::Custom(format!("{} kv_cache size overflow", label)))?;
        let kv_stride = kv_hm_stride_toks(kv_len);
        let kv_hm_needed = n_kv_heads
            .checked_mul(kv_stride)
            .and_then(|v| v.checked_mul(128))
            .ok_or_else(|| crate::error::GeruError::Custom(format!("{} kv_hm_out size overflow", label)))?;
        if q_buf.len() < q_needed
            || k_cache.len() < kv_src_needed
            || v_cache.len() < kv_src_needed
            || k_hm_out.len() < kv_hm_needed
            || v_hm_f32_out.len() < kv_hm_needed
        {
            return Err(crate::error::GeruError::DimensionMismatch {
                expected: vec![q_needed as u64, kv_src_needed as u64, kv_hm_needed as u64],
                actual: vec![
                    q_buf.len() as u64,
                    k_cache.len().min(v_cache.len()) as u64,
                    k_hm_out.len().min(v_hm_f32_out.len()) as u64,
                ],
                context: format!("{} buffer too small", label),
            });
        }
        if q_norm_gamma.is_some_and(|g| g.len() < 128) || k_norm_gamma.is_some_and(|g| g.len() < 128) {
            return Err(crate::error::GeruError::Custom(format!(
                "{} norm gamma shorter than 128",
                label
            )));
        }

        let cos_ptr = self.cos_table.as_ptr();
        let sin_ptr = self.sin_table.as_ptr();
        let qg_ptr = q_norm_gamma.map(|g| g.as_ptr());

        for (m, &p_pos) in q_positions.iter().enumerate() {
            // SAFETY: `q_buf` has `q_count * n_heads * 128` floats, `p_pos < self.max_seq_len`, and AVX2+FMA were checked above.
            unsafe {
                rope_norm_q_inplace_128_span_avx2(
                    q_buf.as_mut_ptr().add(m * n_heads * 128),
                    0,
                    1,
                    p_pos,
                    n_heads,
                    qg_ptr,
                    eps,
                    cos_ptr,
                    sin_ptr,
                );
            }
        }

        let k_src_addr = k_cache.as_ptr() as usize;
        let v_src_addr = v_cache.as_ptr() as usize;
        let k_dst_addr = k_hm_out.as_mut_ptr() as usize;
        let v_dst_addr = v_hm_f32_out.as_mut_ptr() as usize;
        let cos_addr = cos_ptr as usize;
        let sin_addr = sin_ptr as usize;
        let kg_addr = k_norm_gamma.map_or(0usize, |g| g.as_ptr() as usize);
        let pack_kv_ref = &pack_kv;

        let run_kv_span = |p_start: usize, p_end: usize| {
            let kg_ptr = if kg_addr == 0 { None } else { Some(kg_addr as *const f32) };
            pack_kv_ref(
                k_src_addr as *const f32,
                v_src_addr as *const f32,
                k_dst_addr as *mut K,
                v_dst_addr as *mut f32,
                p_start,
                p_end,
                0,
                kv_stride,
                n_kv_heads,
                kg_ptr,
                eps,
                cos_addr as *const f32,
                sin_addr as *const f32,
            );
        };

        run_contiguous_token_spans(kv_len, num_threads, &run_kv_span)
    }

    /// Fused zero-barrier QK-RMSNorm + NeoX RoPE + Head-Major FP32 KV packer (`head_dim = 128`, AVX2+FMA).
    ///
    /// Keeps `q_buf` in-place FP32, writes normalized + rotated `K` into Head-Major `k_hm_f32_out`
    /// (`[n_kv_heads, kv_hm_stride_toks(seq_len), 128]`), and transposes `v_cache` into Head-Major
    /// `v_hm_f32_out` (`[n_kv_heads, kv_hm_stride_toks(seq_len), 128]`).
    #[cfg(target_arch = "x86_64")]
    pub fn prepare_q_rope_and_pack_kv_head_major_f32(
        &self,
        q_buf: &mut [f32],
        k_cache: &[f32],
        v_cache: &[f32],
        k_hm_f32_out: &mut [f32],
        v_hm_f32_out: &mut [f32],
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        q_norm_gamma: Option<&[f32]>,
        k_norm_gamma: Option<&[f32]>,
        eps: f32,
        position_offset: usize,
        num_threads: usize,
    ) -> Result<(), crate::error::GeruError> {
        if seq_len == 0 {
            return Ok(());
        }
        if !(crate::kernels::has_avx2() && crate::kernels::has_fma()) {
            return Err(crate::error::GeruError::Custom(
                "prepare_q_rope_and_pack_kv_head_major_f32 requires AVX2 + FMA".into(),
            ));
        }
        self.prepare_q_rope_and_pack_kv_head_major_generic(
            q_buf,
            k_cache,
            v_cache,
            k_hm_f32_out,
            v_hm_f32_out,
            seq_len,
            n_heads,
            n_kv_heads,
            q_norm_gamma,
            k_norm_gamma,
            eps,
            position_offset,
            num_threads,
            "prepare_q_rope_and_pack_kv_head_major_f32",
            |k_src, v_src, k_dst, v_dst, p_start, p_end, pos_off, kv_stride, n_kv_heads, kg_ptr, eps, cos_p, sin_p| {
                // SAFETY: AVX2+FMA verified at entry; buffers and spans validated by generic helper.
                unsafe {
                    rope_norm_pack_kv_hm_f32_128_span_avx2(
                        k_src, v_src, k_dst, v_dst, p_start, p_end, pos_off, kv_stride, n_kv_heads, kg_ptr, eps, cos_p, sin_p,
                    );
                }
            },
        )
    }

    /// Fused KV-only K-RMSNorm + NeoX RoPE + Head-Major FP32 packer (`head_dim = 128`, AVX2+FMA)
    /// plus sliced `q_positions.len()` query tokens in-place inside `q_buf`.
    #[cfg(target_arch = "x86_64")]
    pub fn prepare_kv_and_sliced_q_rope_pack_head_major_f32(
        &self,
        q_buf: &mut [f32],
        q_positions: &[usize],
        k_cache: &[f32],
        v_cache: &[f32],
        k_hm_f32_out: &mut [f32],
        v_hm_f32_out: &mut [f32],
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        q_norm_gamma: Option<&[f32]>,
        k_norm_gamma: Option<&[f32]>,
        eps: f32,
        num_threads: usize,
    ) -> Result<(), crate::error::GeruError> {
        if kv_len == 0 {
            return Ok(());
        }
        if !(crate::kernels::has_avx2() && crate::kernels::has_fma()) {
            return Err(crate::error::GeruError::Custom(
                "prepare_kv_and_sliced_q_rope_pack_head_major_f32 requires AVX2 + FMA".into(),
            ));
        }
        self.prepare_kv_and_sliced_q_rope_pack_head_major_generic(
            q_buf,
            q_positions,
            k_cache,
            v_cache,
            k_hm_f32_out,
            v_hm_f32_out,
            kv_len,
            n_heads,
            n_kv_heads,
            q_norm_gamma,
            k_norm_gamma,
            eps,
            num_threads,
            "prepare_kv_and_sliced_q_rope_pack_head_major_f32",
            |k_src, v_src, k_dst, v_dst, p_start, p_end, pos_off, kv_stride, n_kv_heads, kg_ptr, eps, cos_p, sin_p| {
                // SAFETY: AVX2+FMA verified at entry; buffers and spans validated by generic helper.
                unsafe {
                    rope_norm_pack_kv_hm_f32_128_span_avx2(
                        k_src, v_src, k_dst, v_dst, p_start, p_end, pos_off, kv_stride, n_kv_heads, kg_ptr, eps, cos_p, sin_p,
                    );
                }
            },
        )
    }

    /// Fused zero-barrier QK-RMSNorm + NeoX RoPE + Head-Major F16-key / FP32-value packer (`head_dim = 128`, AVX2+FMA+F16C).
    #[cfg(target_arch = "x86_64")]
    pub fn prepare_q_rope_and_pack_kv_head_major_f16_k(
        &self,
        q_buf: &mut [f32],
        k_cache: &[f32],
        v_cache: &[f32],
        k_hm_f16_out: &mut [u16],
        v_hm_f32_out: &mut [f32],
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        q_norm_gamma: Option<&[f32]>,
        k_norm_gamma: Option<&[f32]>,
        eps: f32,
        position_offset: usize,
        num_threads: usize,
    ) -> Result<(), crate::error::GeruError> {
        if seq_len == 0 {
            return Ok(());
        }
        if !(crate::kernels::has_avx2() && crate::kernels::has_fma() && crate::kernels::has_f16c()) {
            return Err(crate::error::GeruError::Custom(
                "prepare_q_rope_and_pack_kv_head_major_f16_k requires AVX2 + FMA + F16C".into(),
            ));
        }
        self.prepare_q_rope_and_pack_kv_head_major_generic(
            q_buf,
            k_cache,
            v_cache,
            k_hm_f16_out,
            v_hm_f32_out,
            seq_len,
            n_heads,
            n_kv_heads,
            q_norm_gamma,
            k_norm_gamma,
            eps,
            position_offset,
            num_threads,
            "prepare_q_rope_and_pack_kv_head_major_f16_k",
            |k_src, v_src, k_dst, v_dst, p_start, p_end, pos_off, kv_stride, n_kv_heads, kg_ptr, eps, cos_p, sin_p| {
                // SAFETY: AVX2+FMA+F16C verified at entry; buffers and spans validated by generic helper.
                unsafe {
                    rope_norm_pack_kv_hm_f16_f32_128_span_avx2(
                        k_src, v_src, k_dst, v_dst, p_start, p_end, pos_off, kv_stride, n_kv_heads, kg_ptr, eps, cos_p, sin_p,
                    );
                }
            },
        )
    }

    /// Fused KV-only K-RMSNorm + NeoX RoPE + Head-Major F16-key / FP32-value packer (`head_dim = 128`, AVX2+FMA+F16C)
    /// plus sliced `q_positions.len()` query tokens in-place inside `q_buf`.
    #[cfg(target_arch = "x86_64")]
    pub fn prepare_kv_and_sliced_q_rope_pack_head_major_f16_k(
        &self,
        q_buf: &mut [f32],
        q_positions: &[usize],
        k_cache: &[f32],
        v_cache: &[f32],
        k_hm_f16_out: &mut [u16],
        v_hm_f32_out: &mut [f32],
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        q_norm_gamma: Option<&[f32]>,
        k_norm_gamma: Option<&[f32]>,
        eps: f32,
        num_threads: usize,
    ) -> Result<(), crate::error::GeruError> {
        if kv_len == 0 {
            return Ok(());
        }
        if !(crate::kernels::has_avx2() && crate::kernels::has_fma() && crate::kernels::has_f16c()) {
            return Err(crate::error::GeruError::Custom(
                "prepare_kv_and_sliced_q_rope_pack_head_major_f16_k requires AVX2 + FMA + F16C".into(),
            ));
        }
        self.prepare_kv_and_sliced_q_rope_pack_head_major_generic(
            q_buf,
            q_positions,
            k_cache,
            v_cache,
            k_hm_f16_out,
            v_hm_f32_out,
            kv_len,
            n_heads,
            n_kv_heads,
            q_norm_gamma,
            k_norm_gamma,
            eps,
            num_threads,
            "prepare_kv_and_sliced_q_rope_pack_head_major_f16_k",
            |k_src, v_src, k_dst, v_dst, p_start, p_end, pos_off, kv_stride, n_kv_heads, kg_ptr, eps, cos_p, sin_p| {
                // SAFETY: AVX2+FMA+F16C verified at entry; buffers and spans validated by generic helper.
                unsafe {
                    rope_norm_pack_kv_hm_f16_f32_128_span_avx2(
                        k_src, v_src, k_dst, v_dst, p_start, p_end, pos_off, kv_stride, n_kv_heads, kg_ptr, eps, cos_p, sin_p,
                    );
                }
            },
        )
    }
}

/// Splits `0..total_tokens` into contiguous per-worker spans across up to `num_threads`
/// pool workers (zero atomic chunk-claiming contention, contiguous cacheline writes).
#[cfg(target_arch = "x86_64")]
fn run_contiguous_token_spans(
    total_tokens: usize,
    num_threads: usize,
    op: &(dyn Fn(usize, usize) + Sync),
) -> Result<(), crate::error::GeruError> {
    if total_tokens == 0 {
        return Ok(());
    }
    if num_threads <= 1 || total_tokens <= 1 {
        op(0, total_tokens);
        return Ok(());
    }
    let n_workers = num_threads
        .min(total_tokens)
        .min(crate::kernels::global_thread_pool().size())
        .min(crate::kernels::MAX_STACK_TASKS)
        .max(1);
    if n_workers <= 1 {
        op(0, total_tokens);
        return Ok(());
    }
    let base = total_tokens / n_workers;
    let rem = total_tokens % n_workers;
    let mut tasks: [Option<_>; crate::kernels::MAX_STACK_TASKS] = std::array::from_fn(|_| None);
    let mut cur = 0usize;
    for (w, slot) in tasks.iter_mut().take(n_workers).enumerate() {
        let take = base + usize::from(w < rem);
        let p_start = cur;
        let p_end = cur + take;
        cur = p_end;
        *slot = Some(move || {
            op(p_start, p_end);
        });
    }
    crate::kernels::global_thread_pool().execute_batch_scoped_slice(&mut tasks[..n_workers])
}

/// Fast `1.0 / sqrt(sum_sq / 128 + eps)` via AVX-512 `_mm_rsqrt14_ss` + 1 FMA Newton-Raphson step
/// (full 24-bit `f32` mantissa precision; returns `0.0` cleanly if `a == 0.0`).
///
/// # Safety
///
/// Caller guarantees `avx512f` and `fma` CPU support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline]
unsafe fn fast_inv_rms_128_rsqrt14(sum_sq: f32, eps: f32) -> f32 {
    let a = sum_sq * (1.0f32 / 128.0f32) + eps;
    if a > 0.0 && a.is_finite() {
        let va = _mm_set_ss(a);
        let y = _mm_cvtss_f32(_mm_rsqrt14_ss(va, va));
        let r = (-a).mul_add(y * y, 1.0f32);
        (0.5f32 * y).mul_add(r, y)
    } else if a == 0.0 {
        0.0f32
    } else {
        1.0f32 / a.sqrt()
    }
}

/// Register-hoisted AVX-512BF16 Q-RMSNorm + NeoX RoPE + BF16 packer (`head_dim = 128`).
///
/// Peak ZMM usage: `8` (`gamma`) + `8` (`cos/sin`) + `8` (`x`) + `2` (`r` pair) + `1` (`tmp`) = `27 / 32` ZMMs (`0` spills).
///
/// # Safety
///
/// Caller guarantees AVX-512F/VL/BW/DQ/BF16+FMA, `q_src`/`q_bf16_dst` valid for `p_end * n_heads * 128` elements, `gamma` (if `Some`) valid for 128 floats, and `cos_table_ptr`/`sin_table_ptr` valid through `(position_offset + p_end) * 64`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512bf16,fma")]
pub unsafe fn rope_norm_pack_q_bf16_128_span_avx512(
    q_src: *const f32,
    q_bf16_dst: *mut u16,
    p_start: usize,
    p_end: usize,
    position_offset: usize,
    n_heads: usize,
    gamma: Option<*const f32>,
    eps: f32,
    cos_table_ptr: *const f32,
    sin_table_ptr: *const f32,
) {
    // SAFETY: Upheld by caller contract (`q_src`/`q_bf16_dst` cover `[p_start..p_end]`, `gamma` 128 floats, RoPE tables cover `position_offset + p_end`).
    unsafe {
    let row_stride = n_heads * 128;
    if let Some(g_ptr) = gamma {
        let g0_0 = _mm512_loadu_ps(g_ptr.add(0));
        let g0_1 = _mm512_loadu_ps(g_ptr.add(16));
        let g0_2 = _mm512_loadu_ps(g_ptr.add(32));
        let g0_3 = _mm512_loadu_ps(g_ptr.add(48));
        let g1_0 = _mm512_loadu_ps(g_ptr.add(64));
        let g1_1 = _mm512_loadu_ps(g_ptr.add(80));
        let g1_2 = _mm512_loadu_ps(g_ptr.add(96));
        let g1_3 = _mm512_loadu_ps(g_ptr.add(112));

        for p in p_start..p_end {
            let cs_off = (position_offset + p) * 64;
            let c0 = _mm512_loadu_ps(cos_table_ptr.add(cs_off));
            let c1 = _mm512_loadu_ps(cos_table_ptr.add(cs_off + 16));
            let c2 = _mm512_loadu_ps(cos_table_ptr.add(cs_off + 32));
            let c3 = _mm512_loadu_ps(cos_table_ptr.add(cs_off + 48));
            let s0 = _mm512_loadu_ps(sin_table_ptr.add(cs_off));
            let s1 = _mm512_loadu_ps(sin_table_ptr.add(cs_off + 16));
            let s2 = _mm512_loadu_ps(sin_table_ptr.add(cs_off + 32));
            let s3 = _mm512_loadu_ps(sin_table_ptr.add(cs_off + 48));

            let src_row = q_src.add(p * row_stride);
            let dst_row = q_bf16_dst.add(p * row_stride);
            for h in 0..n_heads {
                let x_head = src_row.add(h * 128);
                let dst = dst_row.add(h * 128);
                let mut x0_0 = _mm512_loadu_ps(x_head.add(0));
                let mut x0_1 = _mm512_loadu_ps(x_head.add(16));
                let mut x0_2 = _mm512_loadu_ps(x_head.add(32));
                let mut x0_3 = _mm512_loadu_ps(x_head.add(48));
                let mut x1_0 = _mm512_loadu_ps(x_head.add(64));
                let mut x1_1 = _mm512_loadu_ps(x_head.add(80));
                let mut x1_2 = _mm512_loadu_ps(x_head.add(96));
                let mut x1_3 = _mm512_loadu_ps(x_head.add(112));

                let mut sq0 = _mm512_mul_ps(x0_0, x0_0);
                sq0 = _mm512_fmadd_ps(x0_1, x0_1, sq0);
                sq0 = _mm512_fmadd_ps(x0_2, x0_2, sq0);
                sq0 = _mm512_fmadd_ps(x0_3, x0_3, sq0);
                let mut sq1 = _mm512_mul_ps(x1_0, x1_0);
                sq1 = _mm512_fmadd_ps(x1_1, x1_1, sq1);
                sq1 = _mm512_fmadd_ps(x1_2, x1_2, sq1);
                sq1 = _mm512_fmadd_ps(x1_3, x1_3, sq1);

                let sum_sq = hsum512_ps(_mm512_add_ps(sq0, sq1));
                let v_inv_rms = _mm512_set1_ps(fast_inv_rms_128_rsqrt14(sum_sq, eps));

                x0_0 = _mm512_mul_ps(_mm512_mul_ps(x0_0, v_inv_rms), g0_0);
                x0_1 = _mm512_mul_ps(_mm512_mul_ps(x0_1, v_inv_rms), g0_1);
                x0_2 = _mm512_mul_ps(_mm512_mul_ps(x0_2, v_inv_rms), g0_2);
                x0_3 = _mm512_mul_ps(_mm512_mul_ps(x0_3, v_inv_rms), g0_3);
                x1_0 = _mm512_mul_ps(_mm512_mul_ps(x1_0, v_inv_rms), g1_0);
                x1_1 = _mm512_mul_ps(_mm512_mul_ps(x1_1, v_inv_rms), g1_1);
                x1_2 = _mm512_mul_ps(_mm512_mul_ps(x1_2, v_inv_rms), g1_2);
                x1_3 = _mm512_mul_ps(_mm512_mul_ps(x1_3, v_inv_rms), g1_3);

                // Rotate & pack pair (0, 1) first so x0_0/x1_0/x0_1/x1_1 die before pair (2, 3) -> 0 ZMM spills.
                let r0_0 = _mm512_fmsub_ps(x0_0, c0, _mm512_mul_ps(x1_0, s0));
                let r1_0 = _mm512_fmadd_ps(x0_0, s0, _mm512_mul_ps(x1_0, c0));
                let r0_1 = _mm512_fmsub_ps(x0_1, c1, _mm512_mul_ps(x1_1, s1));
                let r1_1 = _mm512_fmadd_ps(x0_1, s1, _mm512_mul_ps(x1_1, c1));
                _mm512_storeu_si512(dst.add(0) as *mut __m512i, std::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(r0_1, r0_0)));
                _mm512_storeu_si512(dst.add(64) as *mut __m512i, std::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(r1_1, r1_0)));

                let r0_2 = _mm512_fmsub_ps(x0_2, c2, _mm512_mul_ps(x1_2, s2));
                let r1_2 = _mm512_fmadd_ps(x0_2, s2, _mm512_mul_ps(x1_2, c2));
                let r0_3 = _mm512_fmsub_ps(x0_3, c3, _mm512_mul_ps(x1_3, s3));
                let r1_3 = _mm512_fmadd_ps(x0_3, s3, _mm512_mul_ps(x1_3, c3));
                _mm512_storeu_si512(dst.add(32) as *mut __m512i, std::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(r0_3, r0_2)));
                _mm512_storeu_si512(dst.add(96) as *mut __m512i, std::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(r1_3, r1_2)));
            }
        }
    } else {
        for p in p_start..p_end {
            let cs_off = (position_offset + p) * 64;
            let c0 = _mm512_loadu_ps(cos_table_ptr.add(cs_off));
            let c1 = _mm512_loadu_ps(cos_table_ptr.add(cs_off + 16));
            let c2 = _mm512_loadu_ps(cos_table_ptr.add(cs_off + 32));
            let c3 = _mm512_loadu_ps(cos_table_ptr.add(cs_off + 48));
            let s0 = _mm512_loadu_ps(sin_table_ptr.add(cs_off));
            let s1 = _mm512_loadu_ps(sin_table_ptr.add(cs_off + 16));
            let s2 = _mm512_loadu_ps(sin_table_ptr.add(cs_off + 32));
            let s3 = _mm512_loadu_ps(sin_table_ptr.add(cs_off + 48));

            let src_row = q_src.add(p * row_stride);
            let dst_row = q_bf16_dst.add(p * row_stride);
            for h in 0..n_heads {
                let x_head = src_row.add(h * 128);
                let dst = dst_row.add(h * 128);
                let x0_0 = _mm512_loadu_ps(x_head.add(0));
                let x0_1 = _mm512_loadu_ps(x_head.add(16));
                let x0_2 = _mm512_loadu_ps(x_head.add(32));
                let x0_3 = _mm512_loadu_ps(x_head.add(48));
                let x1_0 = _mm512_loadu_ps(x_head.add(64));
                let x1_1 = _mm512_loadu_ps(x_head.add(80));
                let x1_2 = _mm512_loadu_ps(x_head.add(96));
                let x1_3 = _mm512_loadu_ps(x_head.add(112));

                let r0_0 = _mm512_fmsub_ps(x0_0, c0, _mm512_mul_ps(x1_0, s0));
                let r1_0 = _mm512_fmadd_ps(x0_0, s0, _mm512_mul_ps(x1_0, c0));
                let r0_1 = _mm512_fmsub_ps(x0_1, c1, _mm512_mul_ps(x1_1, s1));
                let r1_1 = _mm512_fmadd_ps(x0_1, s1, _mm512_mul_ps(x1_1, c1));
                _mm512_storeu_si512(dst.add(0) as *mut __m512i, std::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(r0_1, r0_0)));
                _mm512_storeu_si512(dst.add(64) as *mut __m512i, std::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(r1_1, r1_0)));

                let r0_2 = _mm512_fmsub_ps(x0_2, c2, _mm512_mul_ps(x1_2, s2));
                let r1_2 = _mm512_fmadd_ps(x0_2, s2, _mm512_mul_ps(x1_2, c2));
                let r0_3 = _mm512_fmsub_ps(x0_3, c3, _mm512_mul_ps(x1_3, s3));
                let r1_3 = _mm512_fmadd_ps(x0_3, s3, _mm512_mul_ps(x1_3, c3));
                _mm512_storeu_si512(dst.add(32) as *mut __m512i, std::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(r0_3, r0_2)));
                _mm512_storeu_si512(dst.add(96) as *mut __m512i, std::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(r1_3, r1_2)));
            }
        }
    }
}}

/// Register-hoisted AVX-512BF16 K-RMSNorm + NeoX RoPE + Head-Major BF16 K & Head-Major FP32 V packer (`head_dim = 128`).
///
/// Peak ZMM usage: `8` (`gamma`) + `8` (`cos/sin`) + `8` (`k` or `v`) + `2` (`r` pair) + `1` (`tmp`) = `27 / 32` ZMMs (`0` spills).
///
/// # Safety
///
/// Caller guarantees AVX-512F/VL/BW/DQ/BF16+FMA, `k_src`/`v_src` valid for `p_end * n_kv_heads * 128` floats, `k_hm_bf16_dst`/`v_hm_f32_dst` valid for `n_kv_heads * kv_stride_toks * 128` elements, `gamma` (if `Some`) valid for 128 floats, and `cos_table_ptr`/`sin_table_ptr` valid through `(position_offset + p_end) * 64`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512bf16,fma")]
pub unsafe fn rope_norm_pack_kv_hm_bf16_f32_128_span_avx512(
    k_src: *const f32,
    v_src: *const f32,
    k_hm_bf16_dst: *mut u16,
    v_hm_f32_dst: *mut f32,
    p_start: usize,
    p_end: usize,
    position_offset: usize,
    kv_stride_toks: usize,
    n_kv_heads: usize,
    gamma: Option<*const f32>,
    eps: f32,
    cos_table_ptr: *const f32,
    sin_table_ptr: *const f32,
) {
    // SAFETY: Upheld by caller contract (`k_src`/`v_src` and head-major destinations cover `[p_start..p_end]`, `gamma` 128 floats).
    unsafe {
    let row_stride = n_kv_heads * 128;
    if let Some(g_ptr) = gamma {
        // p-outer: loads cos/sin 1x per token and reads k_src sequentially across kv_heads;
        // L1-pinned gamma (512 B) folds directly into memory operands to keep ZMMs <= 24/32 (0 spills).
        for p in p_start..p_end {
            let cs_off = (position_offset + p) * 64;
            let c0 = _mm512_loadu_ps(cos_table_ptr.add(cs_off));
            let c1 = _mm512_loadu_ps(cos_table_ptr.add(cs_off + 16));
            let c2 = _mm512_loadu_ps(cos_table_ptr.add(cs_off + 32));
            let c3 = _mm512_loadu_ps(cos_table_ptr.add(cs_off + 48));
            let s0 = _mm512_loadu_ps(sin_table_ptr.add(cs_off));
            let s1 = _mm512_loadu_ps(sin_table_ptr.add(cs_off + 16));
            let s2 = _mm512_loadu_ps(sin_table_ptr.add(cs_off + 32));
            let s3 = _mm512_loadu_ps(sin_table_ptr.add(cs_off + 48));

            let src_row = k_src.add(p * row_stride);
            for kv_h in 0..n_kv_heads {
                let x_head = src_row.add(kv_h * 128);
                let k_dst = k_hm_bf16_dst.add((kv_h * kv_stride_toks + p) * 128);

                let mut x0_0 = _mm512_loadu_ps(x_head.add(0));
                let mut x0_1 = _mm512_loadu_ps(x_head.add(16));
                let mut x0_2 = _mm512_loadu_ps(x_head.add(32));
                let mut x0_3 = _mm512_loadu_ps(x_head.add(48));
                let mut x1_0 = _mm512_loadu_ps(x_head.add(64));
                let mut x1_1 = _mm512_loadu_ps(x_head.add(80));
                let mut x1_2 = _mm512_loadu_ps(x_head.add(96));
                let mut x1_3 = _mm512_loadu_ps(x_head.add(112));

                let mut sq0 = _mm512_mul_ps(x0_0, x0_0);
                sq0 = _mm512_fmadd_ps(x0_1, x0_1, sq0);
                sq0 = _mm512_fmadd_ps(x0_2, x0_2, sq0);
                sq0 = _mm512_fmadd_ps(x0_3, x0_3, sq0);
                let mut sq1 = _mm512_mul_ps(x1_0, x1_0);
                sq1 = _mm512_fmadd_ps(x1_1, x1_1, sq1);
                sq1 = _mm512_fmadd_ps(x1_2, x1_2, sq1);
                sq1 = _mm512_fmadd_ps(x1_3, x1_3, sq1);

                let sum_sq = hsum512_ps(_mm512_add_ps(sq0, sq1));
                let v_inv_rms = _mm512_set1_ps(fast_inv_rms_128_rsqrt14(sum_sq, eps));

                x0_0 = _mm512_mul_ps(_mm512_mul_ps(x0_0, v_inv_rms), _mm512_loadu_ps(g_ptr.add(0)));
                x0_1 = _mm512_mul_ps(_mm512_mul_ps(x0_1, v_inv_rms), _mm512_loadu_ps(g_ptr.add(16)));
                x0_2 = _mm512_mul_ps(_mm512_mul_ps(x0_2, v_inv_rms), _mm512_loadu_ps(g_ptr.add(32)));
                x0_3 = _mm512_mul_ps(_mm512_mul_ps(x0_3, v_inv_rms), _mm512_loadu_ps(g_ptr.add(48)));
                x1_0 = _mm512_mul_ps(_mm512_mul_ps(x1_0, v_inv_rms), _mm512_loadu_ps(g_ptr.add(64)));
                x1_1 = _mm512_mul_ps(_mm512_mul_ps(x1_1, v_inv_rms), _mm512_loadu_ps(g_ptr.add(80)));
                x1_2 = _mm512_mul_ps(_mm512_mul_ps(x1_2, v_inv_rms), _mm512_loadu_ps(g_ptr.add(96)));
                x1_3 = _mm512_mul_ps(_mm512_mul_ps(x1_3, v_inv_rms), _mm512_loadu_ps(g_ptr.add(112)));

                let r0_0 = _mm512_fmsub_ps(x0_0, c0, _mm512_mul_ps(x1_0, s0));
                let r1_0 = _mm512_fmadd_ps(x0_0, s0, _mm512_mul_ps(x1_0, c0));
                let r0_1 = _mm512_fmsub_ps(x0_1, c1, _mm512_mul_ps(x1_1, s1));
                let r1_1 = _mm512_fmadd_ps(x0_1, s1, _mm512_mul_ps(x1_1, c1));
                _mm512_storeu_si512(k_dst.add(0) as *mut __m512i, std::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(r0_1, r0_0)));
                _mm512_storeu_si512(k_dst.add(64) as *mut __m512i, std::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(r1_1, r1_0)));

                let r0_2 = _mm512_fmsub_ps(x0_2, c2, _mm512_mul_ps(x1_2, s2));
                let r1_2 = _mm512_fmadd_ps(x0_2, s2, _mm512_mul_ps(x1_2, c2));
                let r0_3 = _mm512_fmsub_ps(x0_3, c3, _mm512_mul_ps(x1_3, s3));
                let r1_3 = _mm512_fmadd_ps(x0_3, s3, _mm512_mul_ps(x1_3, c3));
                _mm512_storeu_si512(k_dst.add(32) as *mut __m512i, std::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(r0_3, r0_2)));
                _mm512_storeu_si512(k_dst.add(96) as *mut __m512i, std::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(r1_3, r1_2)));
            }
        }
    } else {
        for p in p_start..p_end {
            let cs_off = (position_offset + p) * 64;
            let c0 = _mm512_loadu_ps(cos_table_ptr.add(cs_off));
            let c1 = _mm512_loadu_ps(cos_table_ptr.add(cs_off + 16));
            let c2 = _mm512_loadu_ps(cos_table_ptr.add(cs_off + 32));
            let c3 = _mm512_loadu_ps(cos_table_ptr.add(cs_off + 48));
            let s0 = _mm512_loadu_ps(sin_table_ptr.add(cs_off));
            let s1 = _mm512_loadu_ps(sin_table_ptr.add(cs_off + 16));
            let s2 = _mm512_loadu_ps(sin_table_ptr.add(cs_off + 32));
            let s3 = _mm512_loadu_ps(sin_table_ptr.add(cs_off + 48));

            let src_row = k_src.add(p * row_stride);
            for kv_h in 0..n_kv_heads {
                let x_head = src_row.add(kv_h * 128);
                let k_dst = k_hm_bf16_dst.add((kv_h * kv_stride_toks + p) * 128);

                let x0_0 = _mm512_loadu_ps(x_head.add(0));
                let x0_1 = _mm512_loadu_ps(x_head.add(16));
                let x0_2 = _mm512_loadu_ps(x_head.add(32));
                let x0_3 = _mm512_loadu_ps(x_head.add(48));
                let x1_0 = _mm512_loadu_ps(x_head.add(64));
                let x1_1 = _mm512_loadu_ps(x_head.add(80));
                let x1_2 = _mm512_loadu_ps(x_head.add(96));
                let x1_3 = _mm512_loadu_ps(x_head.add(112));

                let r0_0 = _mm512_fmsub_ps(x0_0, c0, _mm512_mul_ps(x1_0, s0));
                let r1_0 = _mm512_fmadd_ps(x0_0, s0, _mm512_mul_ps(x1_0, c0));
                let r0_1 = _mm512_fmsub_ps(x0_1, c1, _mm512_mul_ps(x1_1, s1));
                let r1_1 = _mm512_fmadd_ps(x0_1, s1, _mm512_mul_ps(x1_1, c1));
                _mm512_storeu_si512(k_dst.add(0) as *mut __m512i, std::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(r0_1, r0_0)));
                _mm512_storeu_si512(k_dst.add(64) as *mut __m512i, std::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(r1_1, r1_0)));

                let r0_2 = _mm512_fmsub_ps(x0_2, c2, _mm512_mul_ps(x1_2, s2));
                let r1_2 = _mm512_fmadd_ps(x0_2, s2, _mm512_mul_ps(x1_2, c2));
                let r0_3 = _mm512_fmsub_ps(x0_3, c3, _mm512_mul_ps(x1_3, s3));
                let r1_3 = _mm512_fmadd_ps(x0_3, s3, _mm512_mul_ps(x1_3, c3));
                _mm512_storeu_si512(k_dst.add(32) as *mut __m512i, std::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(r0_3, r0_2)));
                _mm512_storeu_si512(k_dst.add(96) as *mut __m512i, std::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(r1_3, r1_2)));
            }
        }
    }

    // Transpose V (`[p_start..p_end, n_kv_heads, 128]`) with `kv_h` outer and `p` inner so each
    // worker writes 100% contiguous 4 KiB streams per KV head while reading L2-hot `v_src`.
    for kv_h in 0..n_kv_heads {
        let mut v_dst = v_hm_f32_dst.add((kv_h * kv_stride_toks + p_start) * 128);
        for p in p_start..p_end {
            let v_head = v_src.add(p * row_stride + kv_h * 128);
            let v0 = _mm512_loadu_ps(v_head.add(0));
            let v1 = _mm512_loadu_ps(v_head.add(16));
            let v2 = _mm512_loadu_ps(v_head.add(32));
            let v3 = _mm512_loadu_ps(v_head.add(48));
            let v4 = _mm512_loadu_ps(v_head.add(64));
            let v5 = _mm512_loadu_ps(v_head.add(80));
            let v6 = _mm512_loadu_ps(v_head.add(96));
            let v7 = _mm512_loadu_ps(v_head.add(112));
            _mm512_storeu_ps(v_dst.add(0), v0);
            _mm512_storeu_ps(v_dst.add(16), v1);
            _mm512_storeu_ps(v_dst.add(32), v2);
            _mm512_storeu_ps(v_dst.add(48), v3);
            _mm512_storeu_ps(v_dst.add(64), v4);
            _mm512_storeu_ps(v_dst.add(80), v5);
            _mm512_storeu_ps(v_dst.add(96), v6);
            _mm512_storeu_ps(v_dst.add(112), v7);
            v_dst = v_dst.add(128);
        }
    }
}}

/// In-place AVX2+FMA Q-RMSNorm + NeoX RoPE over `[p_start, p_end)` for `head_dim = 128` (`0` YMM spills).
///
/// # Safety
///
/// Caller guarantees AVX2+FMA, `q_buf` valid for `p_end * n_heads * 128` mutable floats,
/// `gamma` (if `Some`) valid for 128 floats, and `cos_table_ptr`/`sin_table_ptr` valid through `(position_offset + p_end) * 64`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller guarantees AVX2+FMA, valid `q_buf`, `gamma` (if `Some`), and RoPE tables through `(position_offset + p_end) * 64`.
pub unsafe fn rope_norm_q_inplace_128_span_avx2(
    q_buf: *mut f32,
    p_start: usize,
    p_end: usize,
    position_offset: usize,
    n_heads: usize,
    gamma: Option<*const f32>,
    eps: f32,
    cos_table_ptr: *const f32,
    sin_table_ptr: *const f32,
) {
    // SAFETY: Upheld by caller contract.
    unsafe {
        let row_stride = n_heads * 128;
        if let Some(g_ptr) = gamma {
            for p in p_start..p_end {
                let cs_off = (position_offset + p) * 64;
                let cos_s = cos_table_ptr.add(cs_off);
                let sin_s = sin_table_ptr.add(cs_off);
                let row = q_buf.add(p * row_stride);
                for h in 0..n_heads {
                    let x_head = row.add(h * 128);
                    let mut sq0 = _mm256_setzero_ps();
                    let mut sq1 = _mm256_setzero_ps();
                    let mut sq2 = _mm256_setzero_ps();
                    let mut sq3 = _mm256_setzero_ps();
                    let mut k = 0usize;
                    while k < 128 {
                        let v0 = _mm256_loadu_ps(x_head.add(k));
                        let v1 = _mm256_loadu_ps(x_head.add(k + 8));
                        let v2 = _mm256_loadu_ps(x_head.add(k + 16));
                        let v3 = _mm256_loadu_ps(x_head.add(k + 24));
                        sq0 = _mm256_fmadd_ps(v0, v0, sq0);
                        sq1 = _mm256_fmadd_ps(v1, v1, sq1);
                        sq2 = _mm256_fmadd_ps(v2, v2, sq2);
                        sq3 = _mm256_fmadd_ps(v3, v3, sq3);
                        k += 32;
                    }
                    let sum_sq = hsum256_ps(_mm256_add_ps(_mm256_add_ps(sq0, sq1), _mm256_add_ps(sq2, sq3)));
                    let v_inv_rms = _mm256_set1_ps(1.0f32 / (sum_sq * (1.0f32 / 128.0f32) + eps).sqrt());

                    let mut i = 0usize;
                    while i < 64 {
                        let x0 = _mm256_mul_ps(
                            _mm256_mul_ps(_mm256_loadu_ps(x_head.add(i)), v_inv_rms),
                            _mm256_loadu_ps(g_ptr.add(i)),
                        );
                        let x1 = _mm256_mul_ps(
                            _mm256_mul_ps(_mm256_loadu_ps(x_head.add(i + 64)), v_inv_rms),
                            _mm256_loadu_ps(g_ptr.add(i + 64)),
                        );
                        let c = _mm256_loadu_ps(cos_s.add(i));
                        let s = _mm256_loadu_ps(sin_s.add(i));
                        let r0 = _mm256_fmsub_ps(x0, c, _mm256_mul_ps(x1, s));
                        let r1 = _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c));
                        _mm256_storeu_ps(x_head.add(i), r0);
                        _mm256_storeu_ps(x_head.add(i + 64), r1);
                        i += 8;
                    }
                }
            }
        } else {
            for p in p_start..p_end {
                let cs_off = (position_offset + p) * 64;
                let cos_s = cos_table_ptr.add(cs_off);
                let sin_s = sin_table_ptr.add(cs_off);
                let row = q_buf.add(p * row_stride);
                for h in 0..n_heads {
                    let x_head = row.add(h * 128);
                    let mut i = 0usize;
                    while i < 64 {
                        let x0 = _mm256_loadu_ps(x_head.add(i));
                        let x1 = _mm256_loadu_ps(x_head.add(i + 64));
                        let c = _mm256_loadu_ps(cos_s.add(i));
                        let s = _mm256_loadu_ps(sin_s.add(i));
                        let r0 = _mm256_fmsub_ps(x0, c, _mm256_mul_ps(x1, s));
                        let r1 = _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c));
                        _mm256_storeu_ps(x_head.add(i), r0);
                        _mm256_storeu_ps(x_head.add(i + 64), r1);
                        i += 8;
                    }
                }
            }
        }
    }
}

/// Fused AVX2+FMA K-RMSNorm + NeoX RoPE + Head-Major FP32 K & Head-Major FP32 V packer (`head_dim = 128`, `0` YMM spills).
///
/// # Safety
///
/// Caller guarantees AVX2+FMA, `k_src`/`v_src` valid for `p_end * n_kv_heads * 128` floats,
/// `k_hm_f32_dst`/`v_hm_f32_dst` valid for `n_kv_heads * kv_stride_toks * 128` floats,
/// `gamma` (if `Some`) valid for 128 floats, and `cos_table_ptr`/`sin_table_ptr` valid through `(position_offset + p_end) * 64`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller guarantees AVX2+FMA, valid `k_src`/`v_src`, valid Head-Major output buffers, `gamma` (if `Some`), and RoPE tables.
pub unsafe fn rope_norm_pack_kv_hm_f32_128_span_avx2(
    k_src: *const f32,
    v_src: *const f32,
    k_hm_f32_dst: *mut f32,
    v_hm_f32_dst: *mut f32,
    p_start: usize,
    p_end: usize,
    position_offset: usize,
    kv_stride_toks: usize,
    n_kv_heads: usize,
    gamma: Option<*const f32>,
    eps: f32,
    cos_table_ptr: *const f32,
    sin_table_ptr: *const f32,
) {
    // SAFETY: Upheld by caller contract.
    unsafe {
        let row_stride = n_kv_heads * 128;
        if let Some(g_ptr) = gamma {
            for p in p_start..p_end {
                let cs_off = (position_offset + p) * 64;
                let cos_s = cos_table_ptr.add(cs_off);
                let sin_s = sin_table_ptr.add(cs_off);
                let src_row = k_src.add(p * row_stride);

                for kv_h in 0..n_kv_heads {
                    let x_head = src_row.add(kv_h * 128);
                    let k_dst = k_hm_f32_dst.add((kv_h * kv_stride_toks + p) * 128);

                    let mut sq0 = _mm256_setzero_ps();
                    let mut sq1 = _mm256_setzero_ps();
                    let mut sq2 = _mm256_setzero_ps();
                    let mut sq3 = _mm256_setzero_ps();
                    let mut k = 0usize;
                    while k < 128 {
                        let v0 = _mm256_loadu_ps(x_head.add(k));
                        let v1 = _mm256_loadu_ps(x_head.add(k + 8));
                        let v2 = _mm256_loadu_ps(x_head.add(k + 16));
                        let v3 = _mm256_loadu_ps(x_head.add(k + 24));
                        sq0 = _mm256_fmadd_ps(v0, v0, sq0);
                        sq1 = _mm256_fmadd_ps(v1, v1, sq1);
                        sq2 = _mm256_fmadd_ps(v2, v2, sq2);
                        sq3 = _mm256_fmadd_ps(v3, v3, sq3);
                        k += 32;
                    }
                    let sum_sq = hsum256_ps(_mm256_add_ps(_mm256_add_ps(sq0, sq1), _mm256_add_ps(sq2, sq3)));
                    let v_inv_rms = _mm256_set1_ps(1.0f32 / (sum_sq * (1.0f32 / 128.0f32) + eps).sqrt());

                    let mut i = 0usize;
                    while i < 64 {
                        let x0 = _mm256_mul_ps(
                            _mm256_mul_ps(_mm256_loadu_ps(x_head.add(i)), v_inv_rms),
                            _mm256_loadu_ps(g_ptr.add(i)),
                        );
                        let x1 = _mm256_mul_ps(
                            _mm256_mul_ps(_mm256_loadu_ps(x_head.add(i + 64)), v_inv_rms),
                            _mm256_loadu_ps(g_ptr.add(i + 64)),
                        );
                        let c = _mm256_loadu_ps(cos_s.add(i));
                        let s = _mm256_loadu_ps(sin_s.add(i));
                        let r0 = _mm256_fmsub_ps(x0, c, _mm256_mul_ps(x1, s));
                        let r1 = _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c));
                        _mm256_storeu_ps(k_dst.add(i), r0);
                        _mm256_storeu_ps(k_dst.add(i + 64), r1);
                        i += 8;
                    }
                }
            }
        } else {
            for p in p_start..p_end {
                let cs_off = (position_offset + p) * 64;
                let cos_s = cos_table_ptr.add(cs_off);
                let sin_s = sin_table_ptr.add(cs_off);
                let src_row = k_src.add(p * row_stride);

                for kv_h in 0..n_kv_heads {
                    let x_head = src_row.add(kv_h * 128);
                    let k_dst = k_hm_f32_dst.add((kv_h * kv_stride_toks + p) * 128);
                    let mut i = 0usize;
                    while i < 64 {
                        let x0 = _mm256_loadu_ps(x_head.add(i));
                        let x1 = _mm256_loadu_ps(x_head.add(i + 64));
                        let c = _mm256_loadu_ps(cos_s.add(i));
                        let s = _mm256_loadu_ps(sin_s.add(i));
                        let r0 = _mm256_fmsub_ps(x0, c, _mm256_mul_ps(x1, s));
                        let r1 = _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c));
                        _mm256_storeu_ps(k_dst.add(i), r0);
                        _mm256_storeu_ps(k_dst.add(i + 64), r1);
                        i += 8;
                    }
                }
            }
        }

        // Transpose V with `p` outer and `kv_h` inner so `v_src` is read sequentially without
        // 4 KiB L1D set conflicts while writing 512 B cache-line bursts per KV head.
        for p in p_start..p_end {
            let v_row = v_src.add(p * row_stride);
            for kv_h in 0..n_kv_heads {
                let v_head = v_row.add(kv_h * 128);
                let v_dst = v_hm_f32_dst.add((kv_h * kv_stride_toks + p) * 128);
                let mut d = 0usize;
                while d < 128 {
                    let v0 = _mm256_loadu_ps(v_head.add(d));
                    let v1 = _mm256_loadu_ps(v_head.add(d + 8));
                    let v2 = _mm256_loadu_ps(v_head.add(d + 16));
                    let v3 = _mm256_loadu_ps(v_head.add(d + 24));
                    _mm256_storeu_ps(v_dst.add(d), v0);
                    _mm256_storeu_ps(v_dst.add(d + 8), v1);
                    _mm256_storeu_ps(v_dst.add(d + 16), v2);
                    _mm256_storeu_ps(v_dst.add(d + 24), v3);
                    d += 32;
                }
            }
        }
    }
}

/// Fused AVX2+FMA+F16C K-RMSNorm + NeoX RoPE + Head-Major F16 K & Head-Major FP32 V packer (`head_dim = 128`, `0` YMM spills).
///
/// # Safety
///
/// Caller guarantees AVX2+FMA+F16C, `k_src`/`v_src` valid for `p_end * n_kv_heads * 128` floats,
/// `k_hm_f16_dst` valid for `n_kv_heads * kv_stride_toks * 128` `u16`s,
/// `v_hm_f32_dst` valid for `n_kv_heads * kv_stride_toks * 128` `f32`s,
/// `gamma` (if `Some`) valid for 128 floats, and `cos_table_ptr`/`sin_table_ptr` valid through `(position_offset + p_end) * 64`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
// SAFETY: Caller guarantees AVX2+FMA+F16C, valid `k_src`/`v_src`, valid Head-Major output buffers, `gamma` (if `Some`), and RoPE tables.
pub unsafe fn rope_norm_pack_kv_hm_f16_f32_128_span_avx2(
    k_src: *const f32,
    v_src: *const f32,
    k_hm_f16_dst: *mut u16,
    v_hm_f32_dst: *mut f32,
    p_start: usize,
    p_end: usize,
    position_offset: usize,
    kv_stride_toks: usize,
    n_kv_heads: usize,
    gamma: Option<*const f32>,
    eps: f32,
    cos_table_ptr: *const f32,
    sin_table_ptr: *const f32,
) {
    // SAFETY: Upheld by caller contract.
    unsafe {
        let row_stride = n_kv_heads * 128;
        let v_min_f16 = _mm256_set1_ps(-65504.0f32);
        let v_max_f16 = _mm256_set1_ps(65504.0f32);
        if let Some(g_ptr) = gamma {
            for p in p_start..p_end {
                let cs_off = (position_offset + p) * 64;
                let cos_s = cos_table_ptr.add(cs_off);
                let sin_s = sin_table_ptr.add(cs_off);
                let src_row = k_src.add(p * row_stride);

                for kv_h in 0..n_kv_heads {
                    let x_head = src_row.add(kv_h * 128);
                    let k_dst = k_hm_f16_dst.add((kv_h * kv_stride_toks + p) * 128);

                    let mut sq0 = _mm256_setzero_ps();
                    let mut sq1 = _mm256_setzero_ps();
                    let mut sq2 = _mm256_setzero_ps();
                    let mut sq3 = _mm256_setzero_ps();
                    let mut k = 0usize;
                    while k < 128 {
                        let v0 = _mm256_loadu_ps(x_head.add(k));
                        let v1 = _mm256_loadu_ps(x_head.add(k + 8));
                        let v2 = _mm256_loadu_ps(x_head.add(k + 16));
                        let v3 = _mm256_loadu_ps(x_head.add(k + 24));
                        sq0 = _mm256_fmadd_ps(v0, v0, sq0);
                        sq1 = _mm256_fmadd_ps(v1, v1, sq1);
                        sq2 = _mm256_fmadd_ps(v2, v2, sq2);
                        sq3 = _mm256_fmadd_ps(v3, v3, sq3);
                        k += 32;
                    }
                    let sum_sq = hsum256_ps(_mm256_add_ps(_mm256_add_ps(sq0, sq1), _mm256_add_ps(sq2, sq3)));
                    let v_inv_rms = _mm256_set1_ps(1.0f32 / (sum_sq * (1.0f32 / 128.0f32) + eps).sqrt());

                    let mut i = 0usize;
                    while i < 64 {
                        let x0 = _mm256_mul_ps(
                            _mm256_mul_ps(_mm256_loadu_ps(x_head.add(i)), v_inv_rms),
                            _mm256_loadu_ps(g_ptr.add(i)),
                        );
                        let x1 = _mm256_mul_ps(
                            _mm256_mul_ps(_mm256_loadu_ps(x_head.add(i + 64)), v_inv_rms),
                            _mm256_loadu_ps(g_ptr.add(i + 64)),
                        );
                        let c = _mm256_loadu_ps(cos_s.add(i));
                        let s = _mm256_loadu_ps(sin_s.add(i));
                        let r0 = _mm256_max_ps(
                            v_min_f16,
                            _mm256_min_ps(v_max_f16, _mm256_fmsub_ps(x0, c, _mm256_mul_ps(x1, s))),
                        );
                        let r1 = _mm256_max_ps(
                            v_min_f16,
                            _mm256_min_ps(v_max_f16, _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c))),
                        );
                        let h0 = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(r0);
                        let h1 = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(r1);
                        _mm_storeu_si128(k_dst.add(i) as *mut __m128i, h0);
                        _mm_storeu_si128(k_dst.add(i + 64) as *mut __m128i, h1);
                        i += 8;
                    }
                }
            }
        } else {
            for p in p_start..p_end {
                let cs_off = (position_offset + p) * 64;
                let cos_s = cos_table_ptr.add(cs_off);
                let sin_s = sin_table_ptr.add(cs_off);
                let src_row = k_src.add(p * row_stride);

                for kv_h in 0..n_kv_heads {
                    let x_head = src_row.add(kv_h * 128);
                    let k_dst = k_hm_f16_dst.add((kv_h * kv_stride_toks + p) * 128);
                    let mut i = 0usize;
                    while i < 64 {
                        let x0 = _mm256_loadu_ps(x_head.add(i));
                        let x1 = _mm256_loadu_ps(x_head.add(i + 64));
                        let c = _mm256_loadu_ps(cos_s.add(i));
                        let s = _mm256_loadu_ps(sin_s.add(i));
                        let r0 = _mm256_max_ps(
                            v_min_f16,
                            _mm256_min_ps(v_max_f16, _mm256_fmsub_ps(x0, c, _mm256_mul_ps(x1, s))),
                        );
                        let r1 = _mm256_max_ps(
                            v_min_f16,
                            _mm256_min_ps(v_max_f16, _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c))),
                        );
                        let h0 = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(r0);
                        let h1 = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(r1);
                        _mm_storeu_si128(k_dst.add(i) as *mut __m128i, h0);
                        _mm_storeu_si128(k_dst.add(i + 64) as *mut __m128i, h1);
                        i += 8;
                    }
                }
            }
        }

        for p in p_start..p_end {
            let v_row = v_src.add(p * row_stride);
            for kv_h in 0..n_kv_heads {
                let v_head = v_row.add(kv_h * 128);
                let v_dst = v_hm_f32_dst.add((kv_h * kv_stride_toks + p) * 128);
                let mut d = 0usize;
                while d < 128 {
                    let v0 = _mm256_loadu_ps(v_head.add(d));
                    let v1 = _mm256_loadu_ps(v_head.add(d + 8));
                    let v2 = _mm256_loadu_ps(v_head.add(d + 16));
                    let v3 = _mm256_loadu_ps(v_head.add(d + 24));
                    _mm256_storeu_ps(v_dst.add(d), v0);
                    _mm256_storeu_ps(v_dst.add(d + 8), v1);
                    _mm256_storeu_ps(v_dst.add(d + 16), v2);
                    _mm256_storeu_ps(v_dst.add(d + 24), v3);
                    d += 32;
                }
            }
        }
    }
}

/// Standalone function helper forwarding to `RopeTable::apply_rope`.
pub fn apply_rope(table: &RopeTable, x_head: &mut [f32], pos: usize, head_dim: usize) {
    table.apply_rope(x_head, pos, head_dim);
}
