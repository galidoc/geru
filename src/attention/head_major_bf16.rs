// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Head-major BF16 flash-attention kernels specialized for head_dim = 128.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use super::exp_simd::{hsum512_ps};
use super::gqa::{AttentionMask};

// Head-Major BF16/FP32 Register-Tiled FlashAttention-2 Microkernels (hd = 128)

/// Computes the Head-Major token stride for `k_hm_bf16` and `v_hm_f32`.
///
/// Pads multiples of 8 (`kv_len >= 64`, e.g. `512 -> 513`) by `+1` token (`+512 B` FP32 / `+256 B` BF16)
/// so adjacent KV heads (`kv_h = 0..8`) do not alias onto the exact same Zen 4 8-way L1D (`4 KiB`)
/// and 8-way L2 (`128 KiB`) cache sets (`512 * 512 B = 256 KiB`).
#[inline]
pub fn kv_hm_stride_toks(kv_len: usize) -> usize {
    if kv_len >= 64 && (kv_len & 7) == 0 {
        kv_len + 1
    } else {
        kv_len
    }
}

/// Disjoint buffer lengths needed inside `normed` for Head-Major BF16/FP32 attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HmBf16NormedLayout {
    pub v_f32_len: usize,
    pub k_u16_len: usize,
    pub q_u16_len: usize,
    pub k_f32_len: usize,
    pub q_f32_len: usize,
    pub total_f32: usize,
}

/// Computes the exact `f32` capacity and slice lengths needed by `split_normed_for_hm_bf16`.
#[inline]
pub fn hm_bf16_normed_layout(
    q_rows: usize,
    kv_len: usize,
    q_dim: usize,
    kv_dim: usize,
) -> Option<HmBf16NormedLayout> {
    let kv_stride = kv_hm_stride_toks(kv_len);
    let v_f32_len = kv_stride.checked_mul(kv_dim)?;
    let k_u16_len = kv_stride.checked_mul(kv_dim)?;
    let q_u16_len = q_rows.checked_mul(q_dim)?;
    let k_f32_len = k_u16_len.div_ceil(2);
    let q_f32_len = q_u16_len.div_ceil(2);
    let total_f32 = v_f32_len.checked_add(k_f32_len)?.checked_add(q_f32_len)?;
    Some(HmBf16NormedLayout {
        v_f32_len,
        k_u16_len,
        q_u16_len,
        k_f32_len,
        q_f32_len,
        total_f32,
    })
}

/// Returns the `f32` capacity required in `normed` for the Head-Major BF16/FP32 attention fast path.
#[inline]
pub fn hm_bf16_required_f32(q_rows: usize, kv_len: usize, q_dim: usize, kv_dim: usize) -> usize {
    hm_bf16_normed_layout(q_rows, kv_len, q_dim, kv_dim).map_or(0, |l| l.total_f32)
}

/// Returns `true` when the fused Head-Major BF16/FP32 `head_dim == 128` RoPE + FlashAttention-2
/// fast path is supported on the current CPU and attention configuration.
#[inline]
pub fn hm_bf16_hd128_supported(
    head_dim: usize,
    rope_head_dim: usize,
    rope_neox: bool,
    kv_len: usize,
    rope_max_seq_len: usize,
    mask: &AttentionMask,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        head_dim == 128
            && rope_head_dim == 128
            && rope_neox
            && kv_len > 0
            && kv_len <= rope_max_seq_len
            && matches!(mask, AttentionMask::Causal | AttentionMask::Bidirectional)
            && crate::geru_env::bf16_attn_enabled()
            && crate::kernels::has_avx512f()
            && crate::kernels::has_avx512vl()
            && crate::kernels::has_avx512bw()
            && crate::kernels::has_avx512dq()
            && crate::kernels::has_avx512bf16()
            && crate::kernels::has_fma()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (head_dim, rope_head_dim, rope_neox, kv_len, rope_max_seq_len, mask);
        false
    }
}

/// Register-pinned 4-Query x `block_len`-Key (`head_dim = 128`) BF16 `QK^T` microkernel.
///
/// Pins 4 preconverted BF16 query rows (`16` ZMM registers) across the entire `block_len <= 32`
/// key tile from contiguous Head-Major `k_hm_bf16` (`[block_len, 128]` `u16`), stepping 2 keys
/// at a time (`8` ZMM accumulators + `2` K ZMMs = `26 / 32` ZMMs, `0` stack spills) and reducing
/// 2x2 dot products simultaneously via `vhaddps` directly into row-major `scores_out[0..4][0..block_len]`.
///
/// # Safety
///
/// Caller guarantees AVX-512F/VL/BW/DQ/BF16+FMA, each `q0..q3` points to `128` BF16 values, `k_hm_ptr` points to `block_len * 128` BF16 values, and `scores_out` points to `4` `[f32; 32]` rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512bf16,fma")]
pub unsafe fn qkt_dot_4q_bc_hd128_bf16_avx512(
    q0: *const u16,
    q1: *const u16,
    q2: *const u16,
    q3: *const u16,
    k_hm_ptr: *const u16,
    block_len: usize,
    scale: f32,
    scores_out: *mut [f32; 32],
) {
    // SAFETY: Upheld by caller contract; `block_len <= 32` bounds writes into `scores_out[0..4]`.
    unsafe {
    let q0_0: __m512bh = std::mem::transmute(_mm512_loadu_si512(q0.add(0) as *const __m512i));
    let q0_1: __m512bh = std::mem::transmute(_mm512_loadu_si512(q0.add(32) as *const __m512i));
    let q0_2: __m512bh = std::mem::transmute(_mm512_loadu_si512(q0.add(64) as *const __m512i));
    let q0_3: __m512bh = std::mem::transmute(_mm512_loadu_si512(q0.add(96) as *const __m512i));

    let q1_0: __m512bh = std::mem::transmute(_mm512_loadu_si512(q1.add(0) as *const __m512i));
    let q1_1: __m512bh = std::mem::transmute(_mm512_loadu_si512(q1.add(32) as *const __m512i));
    let q1_2: __m512bh = std::mem::transmute(_mm512_loadu_si512(q1.add(64) as *const __m512i));
    let q1_3: __m512bh = std::mem::transmute(_mm512_loadu_si512(q1.add(96) as *const __m512i));

    let q2_0: __m512bh = std::mem::transmute(_mm512_loadu_si512(q2.add(0) as *const __m512i));
    let q2_1: __m512bh = std::mem::transmute(_mm512_loadu_si512(q2.add(32) as *const __m512i));
    let q2_2: __m512bh = std::mem::transmute(_mm512_loadu_si512(q2.add(64) as *const __m512i));
    let q2_3: __m512bh = std::mem::transmute(_mm512_loadu_si512(q2.add(96) as *const __m512i));

    let q3_0: __m512bh = std::mem::transmute(_mm512_loadu_si512(q3.add(0) as *const __m512i));
    let q3_1: __m512bh = std::mem::transmute(_mm512_loadu_si512(q3.add(32) as *const __m512i));
    let q3_2: __m512bh = std::mem::transmute(_mm512_loadu_si512(q3.add(64) as *const __m512i));
    let q3_3: __m512bh = std::mem::transmute(_mm512_loadu_si512(q3.add(96) as *const __m512i));

    let row0 = (*scores_out.add(0)).as_mut_ptr();
    let row1 = (*scores_out.add(1)).as_mut_ptr();
    let row2 = (*scores_out.add(2)).as_mut_ptr();
    let row3 = (*scores_out.add(3)).as_mut_ptr();
    let v_scale4 = _mm_set1_ps(scale);

    let mut j = 0usize;
    while j + 2 <= block_len {
        let kp0 = k_hm_ptr.add(j * 128);
        let kp1 = kp0.add(128);

        let k0_0: __m512bh = std::mem::transmute(_mm512_loadu_si512(kp0.add(0) as *const __m512i));
        let k1_0: __m512bh = std::mem::transmute(_mm512_loadu_si512(kp1.add(0) as *const __m512i));
        let mut a0 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q0_0, k0_0);
        let mut b0 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q0_0, k1_0);
        let mut a1 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q1_0, k0_0);
        let mut b1 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q1_0, k1_0);
        let mut a2 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q2_0, k0_0);
        let mut b2 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q2_0, k1_0);
        let mut a3 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q3_0, k0_0);
        let mut b3 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q3_0, k1_0);

        let k0_1: __m512bh = std::mem::transmute(_mm512_loadu_si512(kp0.add(32) as *const __m512i));
        let k1_1: __m512bh = std::mem::transmute(_mm512_loadu_si512(kp1.add(32) as *const __m512i));
        a0 = _mm512_dpbf16_ps(a0, q0_1, k0_1);
        b0 = _mm512_dpbf16_ps(b0, q0_1, k1_1);
        a1 = _mm512_dpbf16_ps(a1, q1_1, k0_1);
        b1 = _mm512_dpbf16_ps(b1, q1_1, k1_1);
        a2 = _mm512_dpbf16_ps(a2, q2_1, k0_1);
        b2 = _mm512_dpbf16_ps(b2, q2_1, k1_1);
        a3 = _mm512_dpbf16_ps(a3, q3_1, k0_1);
        b3 = _mm512_dpbf16_ps(b3, q3_1, k1_1);

        let k0_2: __m512bh = std::mem::transmute(_mm512_loadu_si512(kp0.add(64) as *const __m512i));
        let k1_2: __m512bh = std::mem::transmute(_mm512_loadu_si512(kp1.add(64) as *const __m512i));
        a0 = _mm512_dpbf16_ps(a0, q0_2, k0_2);
        b0 = _mm512_dpbf16_ps(b0, q0_2, k1_2);
        a1 = _mm512_dpbf16_ps(a1, q1_2, k0_2);
        b1 = _mm512_dpbf16_ps(b1, q1_2, k1_2);
        a2 = _mm512_dpbf16_ps(a2, q2_2, k0_2);
        b2 = _mm512_dpbf16_ps(b2, q2_2, k1_2);
        a3 = _mm512_dpbf16_ps(a3, q3_2, k0_2);
        b3 = _mm512_dpbf16_ps(b3, q3_2, k1_2);

        let k0_3: __m512bh = std::mem::transmute(_mm512_loadu_si512(kp0.add(96) as *const __m512i));
        let k1_3: __m512bh = std::mem::transmute(_mm512_loadu_si512(kp1.add(96) as *const __m512i));
        a0 = _mm512_dpbf16_ps(a0, q0_3, k0_3);
        b0 = _mm512_dpbf16_ps(b0, q0_3, k1_3);
        a1 = _mm512_dpbf16_ps(a1, q1_3, k0_3);
        b1 = _mm512_dpbf16_ps(b1, q1_3, k1_3);
        a2 = _mm512_dpbf16_ps(a2, q2_3, k0_3);
        b2 = _mm512_dpbf16_ps(b2, q2_3, k1_3);
        a3 = _mm512_dpbf16_ps(a3, q3_3, k0_3);
        b3 = _mm512_dpbf16_ps(b3, q3_3, k1_3);

        let ya0 = _mm256_add_ps(_mm512_castps512_ps256(a0), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a0), 1)));
        let yb0 = _mm256_add_ps(_mm512_castps512_ps256(b0), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(b0), 1)));
        let h0 = _mm256_hadd_ps(ya0, yb0);
        let s4_0 = _mm_add_ps(_mm256_castps256_ps128(h0), _mm256_extractf128_ps(h0, 1));

        let ya1 = _mm256_add_ps(_mm512_castps512_ps256(a1), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a1), 1)));
        let yb1 = _mm256_add_ps(_mm512_castps512_ps256(b1), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(b1), 1)));
        let h1 = _mm256_hadd_ps(ya1, yb1);
        let s4_1 = _mm_add_ps(_mm256_castps256_ps128(h1), _mm256_extractf128_ps(h1, 1));

        let p01 = _mm_castps_si128(_mm_mul_ps(_mm_hadd_ps(s4_0, s4_1), v_scale4));
        std::ptr::write_unaligned(row0.add(j) as *mut i64, _mm_cvtsi128_si64(p01));
        std::ptr::write_unaligned(row1.add(j) as *mut i64, _mm_extract_epi64::<1>(p01));

        let ya2 = _mm256_add_ps(_mm512_castps512_ps256(a2), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a2), 1)));
        let yb2 = _mm256_add_ps(_mm512_castps512_ps256(b2), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(b2), 1)));
        let h2 = _mm256_hadd_ps(ya2, yb2);
        let s4_2 = _mm_add_ps(_mm256_castps256_ps128(h2), _mm256_extractf128_ps(h2, 1));

        let ya3 = _mm256_add_ps(_mm512_castps512_ps256(a3), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a3), 1)));
        let yb3 = _mm256_add_ps(_mm512_castps512_ps256(b3), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(b3), 1)));
        let h3 = _mm256_hadd_ps(ya3, yb3);
        let s4_3 = _mm_add_ps(_mm256_castps256_ps128(h3), _mm256_extractf128_ps(h3, 1));

        let p23 = _mm_castps_si128(_mm_mul_ps(_mm_hadd_ps(s4_2, s4_3), v_scale4));
        std::ptr::write_unaligned(row2.add(j) as *mut i64, _mm_cvtsi128_si64(p23));
        std::ptr::write_unaligned(row3.add(j) as *mut i64, _mm_extract_epi64::<1>(p23));

        j += 2;
    }

    if j < block_len {
        let kp0 = k_hm_ptr.add(j * 128);
        let k0_0: __m512bh = std::mem::transmute(_mm512_loadu_si512(kp0.add(0) as *const __m512i));
        let k0_1: __m512bh = std::mem::transmute(_mm512_loadu_si512(kp0.add(32) as *const __m512i));
        let k0_2: __m512bh = std::mem::transmute(_mm512_loadu_si512(kp0.add(64) as *const __m512i));
        let k0_3: __m512bh = std::mem::transmute(_mm512_loadu_si512(kp0.add(96) as *const __m512i));

        let mut a0 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q0_0, k0_0);
        let mut a1 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q1_0, k0_0);
        let mut a2 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q2_0, k0_0);
        let mut a3 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q3_0, k0_0);

        a0 = _mm512_dpbf16_ps(a0, q0_1, k0_1);
        a1 = _mm512_dpbf16_ps(a1, q1_1, k0_1);
        a2 = _mm512_dpbf16_ps(a2, q2_1, k0_1);
        a3 = _mm512_dpbf16_ps(a3, q3_1, k0_1);

        a0 = _mm512_dpbf16_ps(a0, q0_2, k0_2);
        a1 = _mm512_dpbf16_ps(a1, q1_2, k0_2);
        a2 = _mm512_dpbf16_ps(a2, q2_2, k0_2);
        a3 = _mm512_dpbf16_ps(a3, q3_2, k0_2);

        a0 = _mm512_dpbf16_ps(a0, q0_3, k0_3);
        a1 = _mm512_dpbf16_ps(a1, q1_3, k0_3);
        a2 = _mm512_dpbf16_ps(a2, q2_3, k0_3);
        a3 = _mm512_dpbf16_ps(a3, q3_3, k0_3);

        *row0.add(j) = hsum512_ps(a0) * scale;
        *row1.add(j) = hsum512_ps(a1) * scale;
        *row2.add(j) = hsum512_ps(a2) * scale;
        *row3.add(j) = hsum512_ps(a3) * scale;
    }
}}

/// Register-pinned 2-Query x `block_len`-Key (`head_dim = 128`) BF16 `QK^T` microkernel
/// (used for `actual_br <= 2`, e.g. final-layer `N=1` on `G=2` models).
///
/// # Safety
///
/// Caller guarantees AVX-512F/VL/BW/DQ/BF16+FMA, `q0`/`q1` valid for `128` `u16`s, `k_hm_ptr` valid for `block_len * 128` `u16`s, and `scores_out` valid for `2` `[f32; 32]` rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512bf16,fma")]
unsafe fn qkt_dot_2q_bc_hd128_bf16_avx512(
    q0: *const u16,
    q1: *const u16,
    k_hm_ptr: *const u16,
    block_len: usize,
    scale: f32,
    scores_out: *mut [f32; 32],
) {
    // SAFETY: Upheld by caller contract; `block_len <= 32` bounds writes into `scores_out[0..2]`.
    unsafe {
    let q0_0: __m512bh = std::mem::transmute(_mm512_loadu_si512(q0.add(0) as *const __m512i));
    let q0_1: __m512bh = std::mem::transmute(_mm512_loadu_si512(q0.add(32) as *const __m512i));
    let q0_2: __m512bh = std::mem::transmute(_mm512_loadu_si512(q0.add(64) as *const __m512i));
    let q0_3: __m512bh = std::mem::transmute(_mm512_loadu_si512(q0.add(96) as *const __m512i));

    let q1_0: __m512bh = std::mem::transmute(_mm512_loadu_si512(q1.add(0) as *const __m512i));
    let q1_1: __m512bh = std::mem::transmute(_mm512_loadu_si512(q1.add(32) as *const __m512i));
    let q1_2: __m512bh = std::mem::transmute(_mm512_loadu_si512(q1.add(64) as *const __m512i));
    let q1_3: __m512bh = std::mem::transmute(_mm512_loadu_si512(q1.add(96) as *const __m512i));

    let row0 = (*scores_out.add(0)).as_mut_ptr();
    let row1 = (*scores_out.add(1)).as_mut_ptr();
    let v_scale4 = _mm_set1_ps(scale);

    let mut j = 0usize;
    while j + 2 <= block_len {
        let kp0 = k_hm_ptr.add(j * 128);
        let kp1 = kp0.add(128);

        let k0_0: __m512bh = std::mem::transmute(_mm512_loadu_si512(kp0.add(0) as *const __m512i));
        let k1_0: __m512bh = std::mem::transmute(_mm512_loadu_si512(kp1.add(0) as *const __m512i));
        let mut a0 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q0_0, k0_0);
        let mut b0 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q0_0, k1_0);
        let mut a1 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q1_0, k0_0);
        let mut b1 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q1_0, k1_0);

        let k0_1: __m512bh = std::mem::transmute(_mm512_loadu_si512(kp0.add(32) as *const __m512i));
        let k1_1: __m512bh = std::mem::transmute(_mm512_loadu_si512(kp1.add(32) as *const __m512i));
        a0 = _mm512_dpbf16_ps(a0, q0_1, k0_1);
        b0 = _mm512_dpbf16_ps(b0, q0_1, k1_1);
        a1 = _mm512_dpbf16_ps(a1, q1_1, k0_1);
        b1 = _mm512_dpbf16_ps(b1, q1_1, k1_1);

        let k0_2: __m512bh = std::mem::transmute(_mm512_loadu_si512(kp0.add(64) as *const __m512i));
        let k1_2: __m512bh = std::mem::transmute(_mm512_loadu_si512(kp1.add(64) as *const __m512i));
        a0 = _mm512_dpbf16_ps(a0, q0_2, k0_2);
        b0 = _mm512_dpbf16_ps(b0, q0_2, k1_2);
        a1 = _mm512_dpbf16_ps(a1, q1_2, k0_2);
        b1 = _mm512_dpbf16_ps(b1, q1_2, k1_2);

        let k0_3: __m512bh = std::mem::transmute(_mm512_loadu_si512(kp0.add(96) as *const __m512i));
        let k1_3: __m512bh = std::mem::transmute(_mm512_loadu_si512(kp1.add(96) as *const __m512i));
        a0 = _mm512_dpbf16_ps(a0, q0_3, k0_3);
        b0 = _mm512_dpbf16_ps(b0, q0_3, k1_3);
        a1 = _mm512_dpbf16_ps(a1, q1_3, k0_3);
        b1 = _mm512_dpbf16_ps(b1, q1_3, k1_3);

        let ya0 = _mm256_add_ps(_mm512_castps512_ps256(a0), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a0), 1)));
        let yb0 = _mm256_add_ps(_mm512_castps512_ps256(b0), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(b0), 1)));
        let h0 = _mm256_hadd_ps(ya0, yb0);
        let s4_0 = _mm_add_ps(_mm256_castps256_ps128(h0), _mm256_extractf128_ps(h0, 1));

        let ya1 = _mm256_add_ps(_mm512_castps512_ps256(a1), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a1), 1)));
        let yb1 = _mm256_add_ps(_mm512_castps512_ps256(b1), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(b1), 1)));
        let h1 = _mm256_hadd_ps(ya1, yb1);
        let s4_1 = _mm_add_ps(_mm256_castps256_ps128(h1), _mm256_extractf128_ps(h1, 1));

        let p01 = _mm_castps_si128(_mm_mul_ps(_mm_hadd_ps(s4_0, s4_1), v_scale4));
        std::ptr::write_unaligned(row0.add(j) as *mut i64, _mm_cvtsi128_si64(p01));
        std::ptr::write_unaligned(row1.add(j) as *mut i64, _mm_extract_epi64::<1>(p01));

        j += 2;
    }

    if j < block_len {
        let kp0 = k_hm_ptr.add(j * 128);
        let k0_0: __m512bh = std::mem::transmute(_mm512_loadu_si512(kp0.add(0) as *const __m512i));
        let k0_1: __m512bh = std::mem::transmute(_mm512_loadu_si512(kp0.add(32) as *const __m512i));
        let k0_2: __m512bh = std::mem::transmute(_mm512_loadu_si512(kp0.add(64) as *const __m512i));
        let k0_3: __m512bh = std::mem::transmute(_mm512_loadu_si512(kp0.add(96) as *const __m512i));

        let mut a0 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q0_0, k0_0);
        let mut a1 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q1_0, k0_0);
        a0 = _mm512_dpbf16_ps(a0, q0_1, k0_1);
        a1 = _mm512_dpbf16_ps(a1, q1_1, k0_1);
        a0 = _mm512_dpbf16_ps(a0, q0_2, k0_2);
        a1 = _mm512_dpbf16_ps(a1, q1_2, k0_2);
        a0 = _mm512_dpbf16_ps(a0, q0_3, k0_3);
        a1 = _mm512_dpbf16_ps(a1, q1_3, k0_3);

        *row0.add(j) = hsum512_ps(a0) * scale;
        *row1.add(j) = hsum512_ps(a1) * scale;
    }
}}

/// Horizontal maximum across all 16 lanes of an AVX-512 `__m512` vector.
///
/// # Safety
///
/// Caller guarantees `avx512f` and `avx2` CPU support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
#[inline]
unsafe fn hmax512_ps(v: __m512) -> f32 {
    let lo = _mm512_castps512_ps256(v);
    let hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1));
    let m256 = _mm256_max_ps(lo, hi);
    let m128 = _mm_max_ps(_mm256_castps256_ps128(m256), _mm256_extractf128_ps(m256, 1));
    let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    let m32 = _mm_max_ss(m64, _mm_shuffle_ps::<0x55>(m64, m64));
    _mm_cvtss_f32(m32)
}

/// Branchlessly updates up to `actual_br <= 8` online-softmax rows in a single 8-lane AVX2 YMM vector.
///
/// Preserves exact per-row edge semantics:
/// - `m_block[i] == NEG_INFINITY`: `m_prev[i]` unchanged, `alpha_out[i] = 1.0`, `d_running[i]` unchanged.
/// - `m_prev[i] == NEG_INFINITY`: `m_prev[i] = m_block[i]`, `alpha_out[i] = 0.0`, `d_running[i]` unchanged.
/// - `m_block[i] > m_prev[i]`: `diff = m_prev[i] - m_block[i]`; `alpha = if diff <= -88.0 { 0.0 } else { exp_avx2(diff) }`;
///   `d_running[i] *= alpha`, `m_prev[i] = m_block[i]`, `alpha_out[i] = alpha`.
/// - `m_block[i] <= m_prev[i]`: `alpha_out[i] = 1.0`, `m_prev[i]` unchanged, `d_running[i]` unchanged.
///
/// # Safety
///
/// Caller ensures AVX2 and FMA target features are enabled at runtime; all `[f32; 8]`
/// references point to valid 8-element buffers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn compute_online_softmax_alpha_8_avx2(
    m_prev: &mut [f32; 8],
    m_block: &[f32; 8],
    d_running: &mut [f32; 8],
    alpha_out: &mut [f32; 8],
    actual_br: usize,
) {
    // SAFETY: Caller guarantees AVX2+FMA; all `[f32; 8]` references are valid 8-element arrays.
    unsafe {
    let mp = _mm256_loadu_ps(m_prev.as_ptr());
    let mb = _mm256_loadu_ps(m_block.as_ptr());
    let dr = _mm256_loadu_ps(d_running.as_ptr());
    let a_old = _mm256_loadu_ps(alpha_out.as_ptr());

    let neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
    let ones = _mm256_set1_ps(1.0);
    let cutoff = _mm256_set1_ps(-88.0);

    let mp_is_neginf = _mm256_cmp_ps::<_CMP_EQ_OQ>(mp, neg_inf);
    let mb_is_neginf = _mm256_cmp_ps::<_CMP_EQ_OQ>(mb, neg_inf);
    let mb_gt_mp = _mm256_cmp_ps::<_CMP_GT_OQ>(mb, mp);

    // Match scalar `if mb == -inf {} else if mp == -inf { update } else if mb > mp { update }`
    // exactly across NaNs and signed zeroes (`vmaxps` overwrites with `NaN` / `-0.0`).
    let update_m = _mm256_andnot_ps(mb_is_neginf, _mm256_or_ps(mp_is_neginf, mb_gt_mp));
    let m_new = _mm256_blendv_ps(mp, mb, update_m);
    let diff = _mm256_sub_ps(mp, m_new);

    let le_neg88 = _mm256_cmp_ps::<_CMP_LE_OQ>(diff, cutoff);
    let exp_diff = crate::kernels::_mm256_exp_ps_fast(diff);
    let a_clamped = _mm256_andnot_ps(le_neg88, exp_diff);
    let a_no_prev_inf = _mm256_andnot_ps(mp_is_neginf, a_clamped);
    let alpha_raw = _mm256_blendv_ps(ones, a_no_prev_inf, update_m);

    let scale_d = _mm256_andnot_ps(_mm256_or_ps(mb_is_neginf, mp_is_neginf), mb_gt_mp);
    let d_scaled = _mm256_mul_ps(dr, alpha_raw);
    let d_new = _mm256_blendv_ps(dr, d_scaled, scale_d);

    let lane_idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let br_vec = _mm256_set1_epi32(actual_br.min(8) as i32);
    let active_mask = _mm256_castsi256_ps(_mm256_cmpgt_epi32(br_vec, lane_idx));

    _mm256_storeu_ps(m_prev.as_mut_ptr(), _mm256_blendv_ps(mp, m_new, active_mask));
    _mm256_storeu_ps(d_running.as_mut_ptr(), _mm256_blendv_ps(dr, d_new, active_mask));
    _mm256_storeu_ps(alpha_out.as_mut_ptr(), _mm256_blendv_ps(a_old, alpha_raw, active_mask));
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,fma")]
#[inline]
// SAFETY: caller guarantees AVX-512F/VL/BW/DQ+FMA and valid 8-row score/output slices with `actual_br <= 8`.
unsafe fn online_softmax_update_br_bc32_avx512_impl<const INTERIOR: bool, const FIRST_TILE: bool>(
    scores: &[[f32; 32]; 8],
    valid_lens: &[usize; 8],
    actual_br: usize,
    m_running: &mut [f32; 8],
    d_running: &mut [f32; 8],
    p_out: &mut [[f32; 32]; 8],
    alpha_out: &mut [f32; 8],
) {
    // SAFETY: Caller guarantees AVX-512F/VL/BW/DQ+FMA and valid 8-row score/output slices with `actual_br <= 8`.
    unsafe {
    let neg_inf = _mm512_set1_ps(f32::NEG_INFINITY);
    let mut m_block = [f32::NEG_INFINITY; 8];

    if INTERIOR {
        for i in 0..actual_br {
            let s_ptr = scores[i].as_ptr();
            let s0 = _mm512_loadu_ps(s_ptr);
            let s1 = _mm512_loadu_ps(s_ptr.add(16));
            let mb = hmax512_ps(_mm512_max_ps(s0, s1));
            m_block[i] = mb;
            if mb == f32::NEG_INFINITY {
                p_out[i].fill(0.0);
            }
        }
    } else {
        for i in 0..actual_br {
            let vl = valid_lens[i];
            if vl == 0 {
                p_out[i].fill(0.0);
                continue;
            }
            let s_ptr = scores[i].as_ptr();
            let (s0, s1) = if vl >= 32 {
                (_mm512_loadu_ps(s_ptr), _mm512_loadu_ps(s_ptr.add(16)))
            } else {
                let mask32: u32 = (1u32 << vl) - 1;
                let m0 = (mask32 & 0xFFFF) as u16;
                let m1 = (mask32 >> 16) as u16;
                (
                    _mm512_mask_loadu_ps(neg_inf, m0, s_ptr),
                    _mm512_mask_loadu_ps(neg_inf, m1, s_ptr.add(16)),
                )
            };
            let mb = hmax512_ps(_mm512_max_ps(s0, s1));
            m_block[i] = mb;
            if mb == f32::NEG_INFINITY {
                p_out[i].fill(0.0);
            }
        }
    }

    if FIRST_TILE {
        for i in 0..actual_br {
            let mb = m_block[i];
            if mb == f32::NEG_INFINITY {
                alpha_out[i] = 1.0;
            } else {
                m_running[i] = mb;
                alpha_out[i] = 0.0;
            }
        }
    } else {
        compute_online_softmax_alpha_8_avx2(m_running, &m_block, d_running, alpha_out, actual_br);
    }

    for i in 0..actual_br {
        if m_block[i] == f32::NEG_INFINITY || (!INTERIOR && valid_lens[i] == 0) {
            continue;
        }
        let s_ptr = scores[i].as_ptr();
        let m_vec = _mm512_set1_ps(m_running[i]);
        let (e0, e1) = if INTERIOR || valid_lens[i] >= 32 {
            let s0 = _mm512_loadu_ps(s_ptr);
            let s1 = _mm512_loadu_ps(s_ptr.add(16));
            (
                crate::kernels::mm512_exp_ps_fast_inline(_mm512_sub_ps(s0, m_vec)),
                crate::kernels::mm512_exp_ps_fast_inline(_mm512_sub_ps(s1, m_vec)),
            )
        } else {
            let vl = valid_lens[i];
            let mask32: u32 = (1u32 << vl) - 1;
            let k0 = (mask32 & 0xFFFF) as u16;
            let k1 = (mask32 >> 16) as u16;
            let s0 = _mm512_mask_loadu_ps(neg_inf, k0, s_ptr);
            let s1 = _mm512_mask_loadu_ps(neg_inf, k1, s_ptr.add(16));
            (
                _mm512_maskz_mov_ps(k0, crate::kernels::mm512_exp_ps_fast_inline(_mm512_sub_ps(s0, m_vec))),
                _mm512_maskz_mov_ps(k1, crate::kernels::mm512_exp_ps_fast_inline(_mm512_sub_ps(s1, m_vec))),
            )
        };

        let p_ptr = p_out[i].as_mut_ptr();
        _mm512_storeu_ps(p_ptr, e0);
        _mm512_storeu_ps(p_ptr.add(16), e1);
        d_running[i] += hsum512_ps(_mm512_add_ps(e0, e1));
    }
}}

/// Register-resident AVX-512 online softmax row-group update for `Bc = 32` (`actual_br <= 8`),
/// returning deferred accumulator rescale factors `alpha[0..actual_br]` (`0` `expf@PLT` calls, `0` ZMM spills).
///
/// # Safety
///
/// Caller guarantees AVX-512F/VL/BW/DQ+FMA and `actual_br <= 8`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,fma")]
pub unsafe fn online_softmax_update_br_bc32_avx512(
    scores: &[[f32; 32]; 8],
    valid_lens: &[usize; 8],
    actual_br: usize,
    m_running: &mut [f32; 8],
    d_running: &mut [f32; 8],
    p_out: &mut [[f32; 32]; 8],
    alpha_out: &mut [f32; 8],
) {
    // SAFETY: Upheld by caller contract (`AVX-512F/VL/BW/DQ+FMA` and `actual_br <= 8`).
    unsafe {
    online_softmax_update_br_bc32_avx512_impl::<false, false>(
        scores,
        valid_lens,
        actual_br,
        m_running,
        d_running,
        p_out,
        alpha_out,
    );
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,fma")]
#[inline]
// SAFETY: caller guarantees AVX-512F/VL/BW/DQ+FMA, `BR_TIER <= 2`, and valid `o_buf`/`alpha`/`p_block`/`v_hm_ptr` buffers for `active_len <= 32`.
unsafe fn pv_accum_br8_bc32_hd128_f32_avx512_impl<const BR_TIER: u8, const FIRST_TILE: bool>(
    o_buf: *mut f32,
    alpha: *const f32,
    p_block: *const [f32; 32],
    v_hm_ptr: *const f32,
    active_len: usize,
) {
    // SAFETY: Caller guarantees AVX-512F/VL/BW/DQ+FMA, `BR_TIER <= 2`, and valid `o_buf`/`alpha`/`p_block`/`v_hm_ptr` buffers for `active_len <= 32`.
    unsafe {
    if BR_TIER == 0 {
        // 1-pass 2 rows x 128 floats = 16 ZMM accumulators!
        let (mut o0_0, mut o0_1, mut o0_2, mut o0_3, mut o0_4, mut o0_5, mut o0_6, mut o0_7);
        let (mut o1_0, mut o1_1, mut o1_2, mut o1_3, mut o1_4, mut o1_5, mut o1_6, mut o1_7);
        let r0 = o_buf;
        let r1 = o_buf.add(128);
        if FIRST_TILE {
            o0_0 = _mm512_setzero_ps(); o0_1 = _mm512_setzero_ps(); o0_2 = _mm512_setzero_ps(); o0_3 = _mm512_setzero_ps();
            o0_4 = _mm512_setzero_ps(); o0_5 = _mm512_setzero_ps(); o0_6 = _mm512_setzero_ps(); o0_7 = _mm512_setzero_ps();
            o1_0 = _mm512_setzero_ps(); o1_1 = _mm512_setzero_ps(); o1_2 = _mm512_setzero_ps(); o1_3 = _mm512_setzero_ps();
            o1_4 = _mm512_setzero_ps(); o1_5 = _mm512_setzero_ps(); o1_6 = _mm512_setzero_ps(); o1_7 = _mm512_setzero_ps();
        } else {
            let a0 = _mm512_set1_ps(*alpha.add(0));
            let a1 = _mm512_set1_ps(*alpha.add(1));
            o0_0 = _mm512_mul_ps(_mm512_loadu_ps(r0.add(0)), a0);
            o0_1 = _mm512_mul_ps(_mm512_loadu_ps(r0.add(16)), a0);
            o0_2 = _mm512_mul_ps(_mm512_loadu_ps(r0.add(32)), a0);
            o0_3 = _mm512_mul_ps(_mm512_loadu_ps(r0.add(48)), a0);
            o0_4 = _mm512_mul_ps(_mm512_loadu_ps(r0.add(64)), a0);
            o0_5 = _mm512_mul_ps(_mm512_loadu_ps(r0.add(80)), a0);
            o0_6 = _mm512_mul_ps(_mm512_loadu_ps(r0.add(96)), a0);
            o0_7 = _mm512_mul_ps(_mm512_loadu_ps(r0.add(112)), a0);

            o1_0 = _mm512_mul_ps(_mm512_loadu_ps(r1.add(0)), a1);
            o1_1 = _mm512_mul_ps(_mm512_loadu_ps(r1.add(16)), a1);
            o1_2 = _mm512_mul_ps(_mm512_loadu_ps(r1.add(32)), a1);
            o1_3 = _mm512_mul_ps(_mm512_loadu_ps(r1.add(48)), a1);
            o1_4 = _mm512_mul_ps(_mm512_loadu_ps(r1.add(64)), a1);
            o1_5 = _mm512_mul_ps(_mm512_loadu_ps(r1.add(80)), a1);
            o1_6 = _mm512_mul_ps(_mm512_loadu_ps(r1.add(96)), a1);
            o1_7 = _mm512_mul_ps(_mm512_loadu_ps(r1.add(112)), a1);
        }

        let pb0 = (*p_block.add(0)).as_ptr();
        let pb1 = (*p_block.add(1)).as_ptr();
        for j in 0..active_len {
            let vp = v_hm_ptr.add(j * 128);
            let p0 = _mm512_set1_ps(*pb0.add(j));
            let p1 = _mm512_set1_ps(*pb1.add(j));

            let v0 = _mm512_loadu_ps(vp.add(0));
            let v1 = _mm512_loadu_ps(vp.add(16));
            o0_0 = _mm512_fmadd_ps(p0, v0, o0_0);
            o0_1 = _mm512_fmadd_ps(p0, v1, o0_1);
            o1_0 = _mm512_fmadd_ps(p1, v0, o1_0);
            o1_1 = _mm512_fmadd_ps(p1, v1, o1_1);

            let v2 = _mm512_loadu_ps(vp.add(32));
            let v3 = _mm512_loadu_ps(vp.add(48));
            o0_2 = _mm512_fmadd_ps(p0, v2, o0_2);
            o0_3 = _mm512_fmadd_ps(p0, v3, o0_3);
            o1_2 = _mm512_fmadd_ps(p1, v2, o1_2);
            o1_3 = _mm512_fmadd_ps(p1, v3, o1_3);

            let v4 = _mm512_loadu_ps(vp.add(64));
            let v5 = _mm512_loadu_ps(vp.add(80));
            o0_4 = _mm512_fmadd_ps(p0, v4, o0_4);
            o0_5 = _mm512_fmadd_ps(p0, v5, o0_5);
            o1_4 = _mm512_fmadd_ps(p1, v4, o1_4);
            o1_5 = _mm512_fmadd_ps(p1, v5, o1_5);

            let v6 = _mm512_loadu_ps(vp.add(96));
            let v7 = _mm512_loadu_ps(vp.add(112));
            o0_6 = _mm512_fmadd_ps(p0, v6, o0_6);
            o0_7 = _mm512_fmadd_ps(p0, v7, o0_7);
            o1_6 = _mm512_fmadd_ps(p1, v6, o1_6);
            o1_7 = _mm512_fmadd_ps(p1, v7, o1_7);
        }

        _mm512_storeu_ps(r0.add(0), o0_0);
        _mm512_storeu_ps(r0.add(16), o0_1);
        _mm512_storeu_ps(r0.add(32), o0_2);
        _mm512_storeu_ps(r0.add(48), o0_3);
        _mm512_storeu_ps(r0.add(64), o0_4);
        _mm512_storeu_ps(r0.add(80), o0_5);
        _mm512_storeu_ps(r0.add(96), o0_6);
        _mm512_storeu_ps(r0.add(112), o0_7);

        _mm512_storeu_ps(r1.add(0), o1_0);
        _mm512_storeu_ps(r1.add(16), o1_1);
        _mm512_storeu_ps(r1.add(32), o1_2);
        _mm512_storeu_ps(r1.add(48), o1_3);
        _mm512_storeu_ps(r1.add(64), o1_4);
        _mm512_storeu_ps(r1.add(80), o1_5);
        _mm512_storeu_ps(r1.add(96), o1_6);
        _mm512_storeu_ps(r1.add(112), o1_7);
        return;
    }

    if BR_TIER == 1 {
        // 2-pass 4 rows x 64 floats = 16 ZMM accumulators!
        let mut d_off = 0usize;
        while d_off < 128 {
            let r0 = o_buf.add(d_off);
            let r1 = o_buf.add(1 * 128 + d_off);
            let r2 = o_buf.add(2 * 128 + d_off);
            let r3 = o_buf.add(3 * 128 + d_off);

            let (mut o0_0, mut o0_1, mut o0_2, mut o0_3);
            let (mut o1_0, mut o1_1, mut o1_2, mut o1_3);
            let (mut o2_0, mut o2_1, mut o2_2, mut o2_3);
            let (mut o3_0, mut o3_1, mut o3_2, mut o3_3);

            if FIRST_TILE {
                o0_0 = _mm512_setzero_ps(); o0_1 = _mm512_setzero_ps(); o0_2 = _mm512_setzero_ps(); o0_3 = _mm512_setzero_ps();
                o1_0 = _mm512_setzero_ps(); o1_1 = _mm512_setzero_ps(); o1_2 = _mm512_setzero_ps(); o1_3 = _mm512_setzero_ps();
                o2_0 = _mm512_setzero_ps(); o2_1 = _mm512_setzero_ps(); o2_2 = _mm512_setzero_ps(); o2_3 = _mm512_setzero_ps();
                o3_0 = _mm512_setzero_ps(); o3_1 = _mm512_setzero_ps(); o3_2 = _mm512_setzero_ps(); o3_3 = _mm512_setzero_ps();
            } else {
                let a0 = _mm512_set1_ps(*alpha.add(0));
                let a1 = _mm512_set1_ps(*alpha.add(1));
                let a2 = _mm512_set1_ps(*alpha.add(2));
                let a3 = _mm512_set1_ps(*alpha.add(3));

                o0_0 = _mm512_mul_ps(_mm512_loadu_ps(r0.add(0)), a0);
                o0_1 = _mm512_mul_ps(_mm512_loadu_ps(r0.add(16)), a0);
                o0_2 = _mm512_mul_ps(_mm512_loadu_ps(r0.add(32)), a0);
                o0_3 = _mm512_mul_ps(_mm512_loadu_ps(r0.add(48)), a0);

                o1_0 = _mm512_mul_ps(_mm512_loadu_ps(r1.add(0)), a1);
                o1_1 = _mm512_mul_ps(_mm512_loadu_ps(r1.add(16)), a1);
                o1_2 = _mm512_mul_ps(_mm512_loadu_ps(r1.add(32)), a1);
                o1_3 = _mm512_mul_ps(_mm512_loadu_ps(r1.add(48)), a1);

                o2_0 = _mm512_mul_ps(_mm512_loadu_ps(r2.add(0)), a2);
                o2_1 = _mm512_mul_ps(_mm512_loadu_ps(r2.add(16)), a2);
                o2_2 = _mm512_mul_ps(_mm512_loadu_ps(r2.add(32)), a2);
                o2_3 = _mm512_mul_ps(_mm512_loadu_ps(r2.add(48)), a2);

                o3_0 = _mm512_mul_ps(_mm512_loadu_ps(r3.add(0)), a3);
                o3_1 = _mm512_mul_ps(_mm512_loadu_ps(r3.add(16)), a3);
                o3_2 = _mm512_mul_ps(_mm512_loadu_ps(r3.add(32)), a3);
                o3_3 = _mm512_mul_ps(_mm512_loadu_ps(r3.add(48)), a3);
            }

            let pb0 = (*p_block.add(0)).as_ptr();
            let pb1 = (*p_block.add(1)).as_ptr();
            let pb2 = (*p_block.add(2)).as_ptr();
            let pb3 = (*p_block.add(3)).as_ptr();

            for j in 0..active_len {
                let vp = v_hm_ptr.add(j * 128 + d_off);
                let v0 = _mm512_loadu_ps(vp.add(0));
                let v1 = _mm512_loadu_ps(vp.add(16));
                let p0 = _mm512_set1_ps(*pb0.add(j));
                let p1 = _mm512_set1_ps(*pb1.add(j));
                let p2 = _mm512_set1_ps(*pb2.add(j));
                let p3 = _mm512_set1_ps(*pb3.add(j));

                o0_0 = _mm512_fmadd_ps(p0, v0, o0_0); o0_1 = _mm512_fmadd_ps(p0, v1, o0_1);
                o1_0 = _mm512_fmadd_ps(p1, v0, o1_0); o1_1 = _mm512_fmadd_ps(p1, v1, o1_1);
                o2_0 = _mm512_fmadd_ps(p2, v0, o2_0); o2_1 = _mm512_fmadd_ps(p2, v1, o2_1);
                o3_0 = _mm512_fmadd_ps(p3, v0, o3_0); o3_1 = _mm512_fmadd_ps(p3, v1, o3_1);

                let v2 = _mm512_loadu_ps(vp.add(32));
                let v3 = _mm512_loadu_ps(vp.add(48));
                o0_2 = _mm512_fmadd_ps(p0, v2, o0_2); o0_3 = _mm512_fmadd_ps(p0, v3, o0_3);
                o1_2 = _mm512_fmadd_ps(p1, v2, o1_2); o1_3 = _mm512_fmadd_ps(p1, v3, o1_3);
                o2_2 = _mm512_fmadd_ps(p2, v2, o2_2); o2_3 = _mm512_fmadd_ps(p2, v3, o2_3);
                o3_2 = _mm512_fmadd_ps(p3, v2, o3_2); o3_3 = _mm512_fmadd_ps(p3, v3, o3_3);
            }

            _mm512_storeu_ps(r0.add(0), o0_0); _mm512_storeu_ps(r0.add(16), o0_1);
            _mm512_storeu_ps(r0.add(32), o0_2); _mm512_storeu_ps(r0.add(48), o0_3);
            _mm512_storeu_ps(r1.add(0), o1_0); _mm512_storeu_ps(r1.add(16), o1_1);
            _mm512_storeu_ps(r1.add(32), o1_2); _mm512_storeu_ps(r1.add(48), o1_3);
            _mm512_storeu_ps(r2.add(0), o2_0); _mm512_storeu_ps(r2.add(16), o2_1);
            _mm512_storeu_ps(r2.add(32), o2_2); _mm512_storeu_ps(r2.add(48), o2_3);
            _mm512_storeu_ps(r3.add(0), o3_0); _mm512_storeu_ps(r3.add(16), o3_1);
            _mm512_storeu_ps(r3.add(32), o3_2); _mm512_storeu_ps(r3.add(48), o3_3);
            d_off += 64;
        }
        return;
    }

    // Primary path: 4-pass 8 rows x 32 floats = 16 ZMM accumulators!
    let mut d_off = 0usize;
    while d_off < 128 {
        let r0 = o_buf.add(d_off);
        let r1 = o_buf.add(1 * 128 + d_off);
        let r2 = o_buf.add(2 * 128 + d_off);
        let r3 = o_buf.add(3 * 128 + d_off);
        let r4 = o_buf.add(4 * 128 + d_off);
        let r5 = o_buf.add(5 * 128 + d_off);
        let r6 = o_buf.add(6 * 128 + d_off);
        let r7 = o_buf.add(7 * 128 + d_off);

        let (mut o0_0, mut o0_1, mut o1_0, mut o1_1, mut o2_0, mut o2_1, mut o3_0, mut o3_1);
        let (mut o4_0, mut o4_1, mut o5_0, mut o5_1, mut o6_0, mut o6_1, mut o7_0, mut o7_1);

        if FIRST_TILE {
            o0_0 = _mm512_setzero_ps(); o0_1 = _mm512_setzero_ps();
            o1_0 = _mm512_setzero_ps(); o1_1 = _mm512_setzero_ps();
            o2_0 = _mm512_setzero_ps(); o2_1 = _mm512_setzero_ps();
            o3_0 = _mm512_setzero_ps(); o3_1 = _mm512_setzero_ps();
            o4_0 = _mm512_setzero_ps(); o4_1 = _mm512_setzero_ps();
            o5_0 = _mm512_setzero_ps(); o5_1 = _mm512_setzero_ps();
            o6_0 = _mm512_setzero_ps(); o6_1 = _mm512_setzero_ps();
            o7_0 = _mm512_setzero_ps(); o7_1 = _mm512_setzero_ps();
        } else {
            let a0 = _mm512_set1_ps(*alpha.add(0));
            let a1 = _mm512_set1_ps(*alpha.add(1));
            let a2 = _mm512_set1_ps(*alpha.add(2));
            let a3 = _mm512_set1_ps(*alpha.add(3));
            let a4 = _mm512_set1_ps(*alpha.add(4));
            let a5 = _mm512_set1_ps(*alpha.add(5));
            let a6 = _mm512_set1_ps(*alpha.add(6));
            let a7 = _mm512_set1_ps(*alpha.add(7));

            o0_0 = _mm512_mul_ps(_mm512_loadu_ps(r0.add(0)), a0); o0_1 = _mm512_mul_ps(_mm512_loadu_ps(r0.add(16)), a0);
            o1_0 = _mm512_mul_ps(_mm512_loadu_ps(r1.add(0)), a1); o1_1 = _mm512_mul_ps(_mm512_loadu_ps(r1.add(16)), a1);
            o2_0 = _mm512_mul_ps(_mm512_loadu_ps(r2.add(0)), a2); o2_1 = _mm512_mul_ps(_mm512_loadu_ps(r2.add(16)), a2);
            o3_0 = _mm512_mul_ps(_mm512_loadu_ps(r3.add(0)), a3); o3_1 = _mm512_mul_ps(_mm512_loadu_ps(r3.add(16)), a3);
            o4_0 = _mm512_mul_ps(_mm512_loadu_ps(r4.add(0)), a4); o4_1 = _mm512_mul_ps(_mm512_loadu_ps(r4.add(16)), a4);
            o5_0 = _mm512_mul_ps(_mm512_loadu_ps(r5.add(0)), a5); o5_1 = _mm512_mul_ps(_mm512_loadu_ps(r5.add(16)), a5);
            o6_0 = _mm512_mul_ps(_mm512_loadu_ps(r6.add(0)), a6); o6_1 = _mm512_mul_ps(_mm512_loadu_ps(r6.add(16)), a6);
            o7_0 = _mm512_mul_ps(_mm512_loadu_ps(r7.add(0)), a7); o7_1 = _mm512_mul_ps(_mm512_loadu_ps(r7.add(16)), a7);
        }

        let pb0 = (*p_block.add(0)).as_ptr();
        let pb1 = (*p_block.add(1)).as_ptr();
        let pb2 = (*p_block.add(2)).as_ptr();
        let pb3 = (*p_block.add(3)).as_ptr();
        let pb4 = (*p_block.add(4)).as_ptr();
        let pb5 = (*p_block.add(5)).as_ptr();
        let pb6 = (*p_block.add(6)).as_ptr();
        let pb7 = (*p_block.add(7)).as_ptr();

        for j in 0..active_len {
            let vp = v_hm_ptr.add(j * 128 + d_off);
            let v0 = _mm512_loadu_ps(vp.add(0));
            let v1 = _mm512_loadu_ps(vp.add(16));

            let p0 = _mm512_set1_ps(*pb0.add(j));
            o0_0 = _mm512_fmadd_ps(p0, v0, o0_0);
            o0_1 = _mm512_fmadd_ps(p0, v1, o0_1);

            let p1 = _mm512_set1_ps(*pb1.add(j));
            o1_0 = _mm512_fmadd_ps(p1, v0, o1_0);
            o1_1 = _mm512_fmadd_ps(p1, v1, o1_1);

            let p2 = _mm512_set1_ps(*pb2.add(j));
            o2_0 = _mm512_fmadd_ps(p2, v0, o2_0);
            o2_1 = _mm512_fmadd_ps(p2, v1, o2_1);

            let p3 = _mm512_set1_ps(*pb3.add(j));
            o3_0 = _mm512_fmadd_ps(p3, v0, o3_0);
            o3_1 = _mm512_fmadd_ps(p3, v1, o3_1);

            let p4 = _mm512_set1_ps(*pb4.add(j));
            o4_0 = _mm512_fmadd_ps(p4, v0, o4_0);
            o4_1 = _mm512_fmadd_ps(p4, v1, o4_1);

            let p5 = _mm512_set1_ps(*pb5.add(j));
            o5_0 = _mm512_fmadd_ps(p5, v0, o5_0);
            o5_1 = _mm512_fmadd_ps(p5, v1, o5_1);

            let p6 = _mm512_set1_ps(*pb6.add(j));
            o6_0 = _mm512_fmadd_ps(p6, v0, o6_0);
            o6_1 = _mm512_fmadd_ps(p6, v1, o6_1);

            let p7 = _mm512_set1_ps(*pb7.add(j));
            o7_0 = _mm512_fmadd_ps(p7, v0, o7_0);
            o7_1 = _mm512_fmadd_ps(p7, v1, o7_1);
        }

        _mm512_storeu_ps(r0.add(0), o0_0); _mm512_storeu_ps(r0.add(16), o0_1);
        _mm512_storeu_ps(r1.add(0), o1_0); _mm512_storeu_ps(r1.add(16), o1_1);
        _mm512_storeu_ps(r2.add(0), o2_0); _mm512_storeu_ps(r2.add(16), o2_1);
        _mm512_storeu_ps(r3.add(0), o3_0); _mm512_storeu_ps(r3.add(16), o3_1);
        _mm512_storeu_ps(r4.add(0), o4_0); _mm512_storeu_ps(r4.add(16), o4_1);
        _mm512_storeu_ps(r5.add(0), o5_0); _mm512_storeu_ps(r5.add(16), o5_1);
        _mm512_storeu_ps(r6.add(0), o6_0); _mm512_storeu_ps(r6.add(16), o6_1);
        _mm512_storeu_ps(r7.add(0), o7_0); _mm512_storeu_ps(r7.add(16), o7_1);
        d_off += 32;
    }
}}

/// Register-tiled `P @ V` FP32 value-accumulation microkernel (`head_dim = 128`, `Bc <= 32`).
///
/// Keeps `16` ZMM accumulators (`8` rows x `32` floats, `4` rows x `64` floats, or `2` rows x `128` floats)
/// pinned in registers across the entire `active_len <= 32` value block from contiguous Head-Major
/// `v_hm_f32`, fusing the deferred online-softmax `alpha` rescale into the initial accumulator load
/// and eliminating `31/32` (`96.9%`) of intermediate output load/store traffic (`0` ZMM stack spills).
///
/// # Safety
///
/// Caller guarantees AVX-512F/VL/BW/DQ+FMA, `1 <= actual_br <= 8`, `o_buf` writable for `actual_br * 128` floats, `alpha` readable for `actual_br` floats, `p_block` readable for `actual_br` `[f32; 32]` rows, and `v_hm_ptr` readable for `active_len * 128` floats (`active_len <= 32`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,fma")]
pub unsafe fn pv_accum_br8_bc32_hd128_f32_avx512(
    o_buf: *mut f32,
    actual_br: usize,
    alpha: *const f32,
    p_block: *const [f32; 32],
    v_hm_ptr: *const f32,
    active_len: usize,
    first_tile: bool,
) {
    // SAFETY: Upheld by caller contract (`AVX-512F/VL/BW/DQ+FMA` and valid `o_buf`/`alpha`/`p_block`/`v_hm_ptr`).
    unsafe {
    if actual_br <= 2 {
        if first_tile {
            pv_accum_br8_bc32_hd128_f32_avx512_impl::<0, true>(o_buf, alpha, p_block, v_hm_ptr, active_len);
        } else {
            pv_accum_br8_bc32_hd128_f32_avx512_impl::<0, false>(o_buf, alpha, p_block, v_hm_ptr, active_len);
        }
    } else if actual_br <= 4 {
        if first_tile {
            pv_accum_br8_bc32_hd128_f32_avx512_impl::<1, true>(o_buf, alpha, p_block, v_hm_ptr, active_len);
        } else {
            pv_accum_br8_bc32_hd128_f32_avx512_impl::<1, false>(o_buf, alpha, p_block, v_hm_ptr, active_len);
        }
    } else if first_tile {
        pv_accum_br8_bc32_hd128_f32_avx512_impl::<2, true>(o_buf, alpha, p_block, v_hm_ptr, active_len);
    } else {
        pv_accum_br8_bc32_hd128_f32_avx512_impl::<2, false>(o_buf, alpha, p_block, v_hm_ptr, active_len);
    }
}}

/// Normalizes accumulated `o_buf_ptr[0..actual_br][0..128]` rows by `1.0 / d_running[i]` into `out_ptrs`.
///
/// # Safety
///
/// Caller guarantees AVX-512F/VL/BW/DQ+FMA, `actual_br <= 8`, `o_buf_ptr` readable for `actual_br * 128` floats, and each `out_ptrs[..actual_br]` writable for `128` floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,fma")]
#[inline]
unsafe fn finalize_o_buf_hd128_avx512(
    o_buf_ptr: *const f32,
    out_ptrs: &[*mut f32; 8],
    d_running: &[f32; 8],
    actual_br: usize,
) {
    // SAFETY: Upheld by caller contract (`o_buf_ptr` and `out_ptrs[..actual_br]` cover 128 floats per row).
    unsafe {
    let zero = _mm512_setzero_ps();
    for i in 0..actual_br {
        let dst = out_ptrs[i];
        if d_running[i] > 0.0 {
            let inv_d = _mm512_set1_ps(1.0 / d_running[i]);
            let src = o_buf_ptr.add(i * 128);
            _mm512_storeu_ps(dst.add(0), _mm512_mul_ps(_mm512_loadu_ps(src.add(0)), inv_d));
            _mm512_storeu_ps(dst.add(16), _mm512_mul_ps(_mm512_loadu_ps(src.add(16)), inv_d));
            _mm512_storeu_ps(dst.add(32), _mm512_mul_ps(_mm512_loadu_ps(src.add(32)), inv_d));
            _mm512_storeu_ps(dst.add(48), _mm512_mul_ps(_mm512_loadu_ps(src.add(48)), inv_d));
            _mm512_storeu_ps(dst.add(64), _mm512_mul_ps(_mm512_loadu_ps(src.add(64)), inv_d));
            _mm512_storeu_ps(dst.add(80), _mm512_mul_ps(_mm512_loadu_ps(src.add(80)), inv_d));
            _mm512_storeu_ps(dst.add(96), _mm512_mul_ps(_mm512_loadu_ps(src.add(96)), inv_d));
            _mm512_storeu_ps(dst.add(112), _mm512_mul_ps(_mm512_loadu_ps(src.add(112)), inv_d));
        } else {
            _mm512_storeu_ps(dst.add(0), zero);
            _mm512_storeu_ps(dst.add(16), zero);
            _mm512_storeu_ps(dst.add(32), zero);
            _mm512_storeu_ps(dst.add(48), zero);
            _mm512_storeu_ps(dst.add(64), zero);
            _mm512_storeu_ps(dst.add(80), zero);
            _mm512_storeu_ps(dst.add(96), zero);
            _mm512_storeu_ps(dst.add(112), zero);
        }
    }
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512bf16,fma")]
#[inline(never)]
// SAFETY: caller guarantees AVX-512BF16/F/VL/BW/DQ+FMA, `BR_TIER <= 2`, `1 <= actual_br <= 8`, and valid padded `q_bf16_ptrs`/`out_ptrs`/`k_hm_head`/`v_hm_head`.
unsafe fn evaluate_hm_bf16_flash_attention_block_hd128_tier<const BR_TIER: u8>(
    q_bf16_ptrs: [*const u16; 8],
    out_ptrs: [*mut f32; 8],
    actual_br: usize,
    k_hm_head: *const u16,
    v_hm_head: *const f32,
    max_t: usize,
    min_max_t: usize,
    max_t_arr: [usize; 8],
    scale: f32,
) {
    // SAFETY: Caller guarantees AVX-512BF16/F/VL/BW/DQ+FMA, `BR_TIER <= 2`, `1 <= actual_br <= 8`, and valid padded `q_bf16_ptrs`/`out_ptrs`/`k_hm_head`/`v_hm_head`.
    unsafe {
    let mut o_buf = [std::mem::MaybeUninit::<[f32; 128]>::uninit(); 8];
    let o_buf_ptr = o_buf.as_mut_ptr() as *mut f32;
    let mut m_running = [f32::NEG_INFINITY; 8];
    let mut d_running = [0.0f32; 8];
    if max_t == 0 {
        finalize_o_buf_hd128_avx512(o_buf_ptr, &out_ptrs, &d_running, actual_br);
        return;
    }

    let mut block_scores = [[0.0f32; 32]; 8];
    let mut p_block = [[0.0f32; 32]; 8];
    let mut alpha = [0.0f32; 8];

    macro_rules! run_qkt_dot {
        ($kp:expr, $bl:expr) => {{
            if BR_TIER == 2 {
                qkt_dot_4q_bc_hd128_bf16_avx512(
                    q_bf16_ptrs[0], q_bf16_ptrs[1], q_bf16_ptrs[2], q_bf16_ptrs[3],
                    $kp, $bl, scale, block_scores.as_mut_ptr(),
                );
                qkt_dot_4q_bc_hd128_bf16_avx512(
                    q_bf16_ptrs[4], q_bf16_ptrs[5], q_bf16_ptrs[6], q_bf16_ptrs[7],
                    $kp, $bl, scale, block_scores.as_mut_ptr().add(4),
                );
            } else if BR_TIER == 1 {
                qkt_dot_4q_bc_hd128_bf16_avx512(
                    q_bf16_ptrs[0], q_bf16_ptrs[1], q_bf16_ptrs[2], q_bf16_ptrs[3],
                    $kp, $bl, scale, block_scores.as_mut_ptr(),
                );
            } else {
                qkt_dot_2q_bc_hd128_bf16_avx512(
                    q_bf16_ptrs[0], q_bf16_ptrs[1],
                    $kp, $bl, scale, block_scores.as_mut_ptr(),
                );
            }
        }};
    }

    let mut t_start = 0usize;
    if 32 <= min_max_t {
        // Peel first interior tile (`t_start == 0` -> `FIRST_TILE = true`).
        run_qkt_dot!(k_hm_head, 32);
        online_softmax_update_br_bc32_avx512_impl::<true, true>(
            &block_scores,
            &[32; 8],
            actual_br,
            &mut m_running,
            &mut d_running,
            &mut p_block,
            &mut alpha,
        );
        pv_accum_br8_bc32_hd128_f32_avx512_impl::<BR_TIER, true>(
            o_buf_ptr,
            alpha.as_ptr(),
            p_block.as_ptr(),
            v_hm_head,
            32,
        );
        t_start = 32;

        // 1. Strictly interior unmasked tiles (`t_start + 32 <= min_max_t`): 93.75% of causal tiles at 512t!
        while t_start + 32 <= min_max_t {
            run_qkt_dot!(k_hm_head.add(t_start * 128), 32);
            online_softmax_update_br_bc32_avx512_impl::<true, false>(
                &block_scores,
                &[32; 8],
                actual_br,
                &mut m_running,
                &mut d_running,
                &mut p_block,
                &mut alpha,
            );
            pv_accum_br8_bc32_hd128_f32_avx512_impl::<BR_TIER, false>(
                o_buf_ptr,
                alpha.as_ptr(),
                p_block.as_ptr(),
                v_hm_head.add(t_start * 128),
                32,
            );
            t_start += 32;
        }
    } else if t_start < max_t {
        // Peel first boundary tile (`t_start == 0` -> `FIRST_TILE = true`).
        let block_len = max_t.min(32);
        run_qkt_dot!(k_hm_head, block_len);
        let mut v_lens = [0usize; 8];
        for i in 0..actual_br {
            v_lens[i] = max_t_arr[i].min(block_len);
        }
        online_softmax_update_br_bc32_avx512_impl::<false, true>(
            &block_scores,
            &v_lens,
            actual_br,
            &mut m_running,
            &mut d_running,
            &mut p_block,
            &mut alpha,
        );
        pv_accum_br8_bc32_hd128_f32_avx512_impl::<BR_TIER, true>(
            o_buf_ptr,
            alpha.as_ptr(),
            p_block.as_ptr(),
            v_hm_head,
            block_len,
        );
        t_start = 32;
    }

    // 2. Boundary / causal-diagonal tile (`t_start < max_t`): at most 1 tile for tok_group <= 8!
    while t_start < max_t {
        let block_len = (max_t - t_start).min(32);
        run_qkt_dot!(k_hm_head.add(t_start * 128), block_len);

        let mut v_lens = [0usize; 8];
        for i in 0..actual_br {
            v_lens[i] = max_t_arr[i].saturating_sub(t_start).min(block_len);
        }
        online_softmax_update_br_bc32_avx512_impl::<false, false>(
            &block_scores,
            &v_lens,
            actual_br,
            &mut m_running,
            &mut d_running,
            &mut p_block,
            &mut alpha,
        );
        pv_accum_br8_bc32_hd128_f32_avx512_impl::<BR_TIER, false>(
            o_buf_ptr,
            alpha.as_ptr(),
            p_block.as_ptr(),
            v_hm_head.add(t_start * 128),
            block_len,
        );
        t_start += 32;
    }

    finalize_o_buf_hd128_avx512(o_buf_ptr, &out_ptrs, &d_running, actual_br);
}}

/// Evaluates FlashAttention-2 over a Head-Major BF16-K / FP32-V block for `actual_br <= 8` queries (`head_dim = 128`).
///
/// # Safety
///
/// Caller guarantees AVX-512BF16/F/VL/BW/DQ+FMA, `actual_br <= 8`, valid `q_bf16_ptrs[..actual_br]`/`out_ptrs[..actual_br]` for `128` elements, and `k_hm_head`/`v_hm_head` valid for `kv_len * 128` elements.
#[cfg(target_arch = "x86_64")]
pub(super) unsafe fn evaluate_hm_bf16_flash_attention_block_hd128(
    mut q_bf16_ptrs: [*const u16; 8],
    out_ptrs: [*mut f32; 8],
    actual_br: usize,
    k_hm_head: *const u16,
    v_hm_head: *const f32,
    kv_len: usize,
    scale: f32,
    is_causal: bool,
    q_pos_arr: [usize; 8],
) {
    // SAFETY: Caller guarantees CPU features and valid padded Q/K/V/O pointers.
    unsafe {
    if actual_br == 0 {
        return;
    }
    // Pad unused query slots with `q_bf16_ptrs[0]` so 4-row/2-row microkernels never dereference null.
    let q_pad = q_bf16_ptrs[0];
    for i in actual_br..8 {
        q_bf16_ptrs[i] = q_pad;
    }

    let mut max_t_arr = [kv_len; 8];
    let mut max_t = 0usize;
    let mut min_max_t = kv_len;
    if is_causal {
        for i in 0..actual_br {
            let mt = q_pos_arr[i].saturating_add(1).min(kv_len);
            max_t_arr[i] = mt;
            if mt > max_t {
                max_t = mt;
            }
            if mt < min_max_t {
                min_max_t = mt;
            }
        }
    } else {
        max_t = kv_len;
        min_max_t = kv_len;
    }

    if actual_br <= 2 {
        evaluate_hm_bf16_flash_attention_block_hd128_tier::<0>(
            q_bf16_ptrs, out_ptrs, actual_br, k_hm_head, v_hm_head, max_t, min_max_t, max_t_arr, scale,
        );
    } else if actual_br <= 4 {
        evaluate_hm_bf16_flash_attention_block_hd128_tier::<1>(
            q_bf16_ptrs, out_ptrs, actual_br, k_hm_head, v_hm_head, max_t, min_max_t, max_t_arr, scale,
        );
    } else {
        evaluate_hm_bf16_flash_attention_block_hd128_tier::<2>(
            q_bf16_ptrs, out_ptrs, actual_br, k_hm_head, v_hm_head, max_t, min_max_t, max_t_arr, scale,
        );
    }
}}
