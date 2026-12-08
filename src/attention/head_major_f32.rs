// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Head-major FP32 flash-attention kernels specialized for head_dim = 128 using AVX2+FMA3.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use crate::kernels::hsum256_ps;

use super::gqa::AttentionMask;
use super::head_major_bf16::kv_hm_stride_toks;

/// Returns the `f32` capacity required in `normed` for the Head-Major FP32 attention fast path.
///
/// Queries stay FP32 in-place in `q_buf`, while `normed` holds `v_hm_f32` and `k_hm_f32`
/// (`2 * kv_hm_stride_toks(kv_len) * kv_dim` floats total).
#[inline]
pub fn hm_f32_required_f32(kv_len: usize, kv_dim: usize) -> usize {
    kv_hm_stride_toks(kv_len)
        .checked_mul(kv_dim)
        .and_then(|v| v.checked_mul(2))
        .unwrap_or(0)
}

/// Returns `true` when the fused Head-Major FP32 `head_dim == 128` RoPE + FlashAttention-2
/// AVX2+FMA3 fast path is supported on the current CPU and attention configuration.
#[inline]
pub fn hm_f32_hd128_supported(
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
            && crate::kernels::has_avx2()
            && crate::kernels::has_fma()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (head_dim, rope_head_dim, rope_neox, kv_len, rope_max_seq_len, mask);
        false
    }
}

/// Horizontally reduces 4 AVX2 vectors `[v0, v1, v2, v3]` into a single `__m128`
/// `[hsum(v0), hsum(v1), hsum(v2), hsum(v3)]` using single-uop unpack/shuffle/add ops.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
// SAFETY: Caller guarantees AVX2 CPU support.
pub(super) unsafe fn hsum4x8_ps_avx2(v0: __m256, v1: __m256, v2: __m256, v3: __m256) -> __m128 {
    let t0 = _mm256_unpacklo_ps(v0, v1);
    let t1 = _mm256_unpackhi_ps(v0, v1);
    let t2 = _mm256_unpacklo_ps(v2, v3);
    let t3 = _mm256_unpackhi_ps(v2, v3);
    let s0 = _mm256_add_ps(t0, t1);
    let s1 = _mm256_add_ps(t2, t3);
    let u0 = _mm256_shuffle_ps::<0x44>(s0, s1);
    let u1 = _mm256_shuffle_ps::<0xEE>(s0, s1);
    let sum256 = _mm256_add_ps(u0, u1);
    _mm_add_ps(
        _mm256_castps256_ps128(sum256),
        _mm256_extractf128_ps::<1>(sum256),
    )
}

/// Register-tiled 4-Query x `block_len`-Key (`head_dim = 128`) FP32 `QK^T` microkernel.
///
/// Streams `4Q x 3K` (`12` YMM accumulators + `3` K YMMs + `1` Q YMM = `16 / 16` YMMs, `0` spills)
/// from contiguous Head-Major `k_hm_f32` (`[block_len, 128]`), with `4Q x 2K` and `4Q x 1K` tails
/// and single-uop unpack/shuffle tree reductions into row-major `scores_out[0..4][0..block_len]`.
///
/// # Safety
///
/// Caller guarantees AVX2+FMA, each `q0..q3` points to `128` `f32` values, `k_hm_ptr` points to
/// `block_len * 128` `f32` values (`block_len <= 32`), and `scores_out` points to `4` `[f32; 32]` rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
// SAFETY: Caller guarantees AVX2+FMA, valid `q0..q3` (`128` f32s), `k_hm_ptr` (`block_len * 128` f32s), and `scores_out` (`4` `[f32; 32]` rows).
pub unsafe fn qkt_dot_4q_bc_hd128_f32_avx2(
    q0: *const f32,
    q1: *const f32,
    q2: *const f32,
    q3: *const f32,
    k_hm_ptr: *const f32,
    block_len: usize,
    scale: f32,
    scores_out: *mut [f32; 32],
) {
    // SAFETY: Upheld by caller contract; `block_len <= 32` bounds writes into `scores_out[0..4]`.
    unsafe {
        let row0 = (*scores_out.add(0)).as_mut_ptr();
        let row1 = (*scores_out.add(1)).as_mut_ptr();
        let row2 = (*scores_out.add(2)).as_mut_ptr();
        let row3 = (*scores_out.add(3)).as_mut_ptr();
        let scale_val = scale;

        let mut j = 0usize;
        while j + 3 <= block_len {
            let kp0 = k_hm_ptr.add(j * 128);
            let kp1 = kp0.add(128);
            let kp2 = kp0.add(256);

            let s0_y: __m256;
            let s1_y: __m256;
            let s2_y: __m256;

            // Pin 12 accumulators (ymm0..ymm11), 3 K vectors (ymm12..ymm14), and 1 Q vector (ymm15)
            // across all 128 dimensions, reducing each key's 4 query accumulators before returning.
            std::arch::asm!(
                "vmovups ymm12, ymmword ptr [{kp0}]",
                "vmovups ymm13, ymmword ptr [{kp1}]",
                "vmovups ymm14, ymmword ptr [{kp2}]",
                "vmovups ymm15, ymmword ptr [{q0}]",
                "vmulps ymm0, ymm15, ymm12",
                "vmulps ymm4, ymm15, ymm13",
                "vmulps ymm8, ymm15, ymm14",
                "vmovups ymm15, ymmword ptr [{q1}]",
                "vmulps ymm1, ymm15, ymm12",
                "vmulps ymm5, ymm15, ymm13",
                "vmulps ymm9, ymm15, ymm14",
                "vmovups ymm15, ymmword ptr [{q2}]",
                "vmulps ymm2, ymm15, ymm12",
                "vmulps ymm6, ymm15, ymm13",
                "vmulps ymm10, ymm15, ymm14",
                "vmovups ymm15, ymmword ptr [{q3}]",
                "vmulps ymm3, ymm15, ymm12",
                "vmulps ymm7, ymm15, ymm13",
                "vmulps ymm11, ymm15, ymm14",
                ".p2align 4",
                "2:",
                "vmovups ymm12, ymmword ptr [{kp0} + {off}]",
                "vmovups ymm13, ymmword ptr [{kp1} + {off}]",
                "vmovups ymm14, ymmword ptr [{kp2} + {off}]",
                "vmovups ymm15, ymmword ptr [{q0} + {off}]",
                "vfmadd231ps ymm0, ymm15, ymm12",
                "vfmadd231ps ymm4, ymm15, ymm13",
                "vfmadd231ps ymm8, ymm15, ymm14",
                "vmovups ymm15, ymmword ptr [{q1} + {off}]",
                "vfmadd231ps ymm1, ymm15, ymm12",
                "vfmadd231ps ymm5, ymm15, ymm13",
                "vfmadd231ps ymm9, ymm15, ymm14",
                "vmovups ymm15, ymmword ptr [{q2} + {off}]",
                "vfmadd231ps ymm2, ymm15, ymm12",
                "vfmadd231ps ymm6, ymm15, ymm13",
                "vfmadd231ps ymm10, ymm15, ymm14",
                "vmovups ymm15, ymmword ptr [{q3} + {off}]",
                "vfmadd231ps ymm3, ymm15, ymm12",
                "vfmadd231ps ymm7, ymm15, ymm13",
                "vfmadd231ps ymm11, ymm15, ymm14",
                "add {off}, 32",
                "cmp {off}, 512",
                "jb 2b",
                // Reduce k0 (ymm0..ymm3) -> xmm0
                "vunpcklps ymm12, ymm0, ymm1",
                "vunpckhps ymm13, ymm0, ymm1",
                "vunpcklps ymm14, ymm2, ymm3",
                "vunpckhps ymm15, ymm2, ymm3",
                "vaddps ymm12, ymm12, ymm13",
                "vaddps ymm14, ymm14, ymm15",
                "vshufps ymm0, ymm12, ymm14, 0x44",
                "vshufps ymm1, ymm12, ymm14, 0xEE",
                "vaddps ymm0, ymm0, ymm1",
                "vextractf128 xmm12, ymm0, 1",
                "vaddps xmm0, xmm0, xmm12",
                // Reduce k1 (ymm4..ymm7) -> xmm1
                "vunpcklps ymm12, ymm4, ymm5",
                "vunpckhps ymm13, ymm4, ymm5",
                "vunpcklps ymm14, ymm6, ymm7",
                "vunpckhps ymm15, ymm6, ymm7",
                "vaddps ymm12, ymm12, ymm13",
                "vaddps ymm14, ymm14, ymm15",
                "vshufps ymm1, ymm12, ymm14, 0x44",
                "vshufps ymm2, ymm12, ymm14, 0xEE",
                "vaddps ymm1, ymm1, ymm2",
                "vextractf128 xmm12, ymm1, 1",
                "vaddps xmm1, xmm1, xmm12",
                // Reduce k2 (ymm8..ymm11) -> xmm2
                "vunpcklps ymm12, ymm8, ymm9",
                "vunpckhps ymm13, ymm8, ymm9",
                "vunpcklps ymm14, ymm10, ymm11",
                "vunpckhps ymm15, ymm10, ymm11",
                "vaddps ymm12, ymm12, ymm13",
                "vaddps ymm14, ymm14, ymm15",
                "vshufps ymm2, ymm12, ymm14, 0x44",
                "vshufps ymm3, ymm12, ymm14, 0xEE",
                "vaddps ymm2, ymm2, ymm3",
                "vextractf128 xmm12, ymm2, 1",
                "vaddps xmm2, xmm2, xmm12",
                q0 = in(reg) q0,
                q1 = in(reg) q1,
                q2 = in(reg) q2,
                q3 = in(reg) q3,
                kp0 = in(reg) kp0,
                kp1 = in(reg) kp1,
                kp2 = in(reg) kp2,
                off = inout(reg) 32usize => _,
                out("ymm0") s0_y,
                out("ymm1") s1_y,
                out("ymm2") s2_y,
                out("ymm3") _,
                out("ymm4") _,
                out("ymm5") _,
                out("ymm6") _,
                out("ymm7") _,
                out("ymm8") _,
                out("ymm9") _,
                out("ymm10") _,
                out("ymm11") _,
                out("ymm12") _,
                out("ymm13") _,
                out("ymm14") _,
                out("ymm15") _,
                options(nostack, readonly),
            );

            let v_scale4 = _mm_set1_ps(scale_val);
            let s0 = _mm_mul_ps(_mm256_castps256_ps128(s0_y), v_scale4);
            let s1 = _mm_mul_ps(_mm256_castps256_ps128(s1_y), v_scale4);
            let s2 = _mm_mul_ps(_mm256_castps256_ps128(s2_y), v_scale4);
            let t0 = _mm_castps_si128(_mm_unpacklo_ps(s0, s1));
            let t1 = _mm_castps_si128(_mm_unpackhi_ps(s0, s1));
            let s2_i = _mm_castps_si128(s2);

            std::ptr::write_unaligned(row0.add(j) as *mut i64, _mm_cvtsi128_si64(t0));
            *row0.add(j + 2) = f32::from_bits(_mm_extract_epi32::<0>(s2_i) as u32);
            std::ptr::write_unaligned(row1.add(j) as *mut i64, _mm_extract_epi64::<1>(t0));
            *row1.add(j + 2) = f32::from_bits(_mm_extract_epi32::<1>(s2_i) as u32);
            std::ptr::write_unaligned(row2.add(j) as *mut i64, _mm_cvtsi128_si64(t1));
            *row2.add(j + 2) = f32::from_bits(_mm_extract_epi32::<2>(s2_i) as u32);
            std::ptr::write_unaligned(row3.add(j) as *mut i64, _mm_extract_epi64::<1>(t1));
            *row3.add(j + 2) = f32::from_bits(_mm_extract_epi32::<3>(s2_i) as u32);

            j += 3;
        }

        let v_scale4 = _mm_set1_ps(scale_val);
        if j + 2 <= block_len {
            let kp0 = k_hm_ptr.add(j * 128);
            let kp1 = kp0.add(128);

            let k0_0 = _mm256_loadu_ps(kp0);
            let k1_0 = _mm256_loadu_ps(kp1);
            let qv0 = _mm256_loadu_ps(q0);
            let mut a0 = _mm256_mul_ps(qv0, k0_0);
            let mut b0 = _mm256_mul_ps(qv0, k1_0);
            let qv1 = _mm256_loadu_ps(q1);
            let mut a1 = _mm256_mul_ps(qv1, k0_0);
            let mut b1 = _mm256_mul_ps(qv1, k1_0);
            let qv2 = _mm256_loadu_ps(q2);
            let mut a2 = _mm256_mul_ps(qv2, k0_0);
            let mut b2 = _mm256_mul_ps(qv2, k1_0);
            let qv3 = _mm256_loadu_ps(q3);
            let mut a3 = _mm256_mul_ps(qv3, k0_0);
            let mut b3 = _mm256_mul_ps(qv3, k1_0);

            let mut i = 8usize;
            while i < 128 {
                let k0 = _mm256_loadu_ps(kp0.add(i));
                let k1 = _mm256_loadu_ps(kp1.add(i));
                let qv0 = _mm256_loadu_ps(q0.add(i));
                a0 = _mm256_fmadd_ps(qv0, k0, a0);
                b0 = _mm256_fmadd_ps(qv0, k1, b0);
                let qv1 = _mm256_loadu_ps(q1.add(i));
                a1 = _mm256_fmadd_ps(qv1, k0, a1);
                b1 = _mm256_fmadd_ps(qv1, k1, b1);
                let qv2 = _mm256_loadu_ps(q2.add(i));
                a2 = _mm256_fmadd_ps(qv2, k0, a2);
                b2 = _mm256_fmadd_ps(qv2, k1, b2);
                let qv3 = _mm256_loadu_ps(q3.add(i));
                a3 = _mm256_fmadd_ps(qv3, k0, a3);
                b3 = _mm256_fmadd_ps(qv3, k1, b3);
                i += 8;
            }

            let sk0 = _mm_mul_ps(hsum4x8_ps_avx2(a0, a1, a2, a3), v_scale4);
            let sk1 = _mm_mul_ps(hsum4x8_ps_avx2(b0, b1, b2, b3), v_scale4);
            let p01 = _mm_castps_si128(_mm_unpacklo_ps(sk0, sk1));
            let p23 = _mm_castps_si128(_mm_unpackhi_ps(sk0, sk1));
            std::ptr::write_unaligned(row0.add(j) as *mut i64, _mm_cvtsi128_si64(p01));
            std::ptr::write_unaligned(row1.add(j) as *mut i64, _mm_extract_epi64::<1>(p01));
            std::ptr::write_unaligned(row2.add(j) as *mut i64, _mm_cvtsi128_si64(p23));
            std::ptr::write_unaligned(row3.add(j) as *mut i64, _mm_extract_epi64::<1>(p23));
            j += 2;
        }

        if j < block_len {
            let kp0 = k_hm_ptr.add(j * 128);
            let k_lo = _mm256_loadu_ps(kp0);
            let k_hi = _mm256_loadu_ps(kp0.add(8));
            let mut a0_0 = _mm256_mul_ps(_mm256_loadu_ps(q0), k_lo);
            let mut a0_1 = _mm256_mul_ps(_mm256_loadu_ps(q0.add(8)), k_hi);
            let mut a1_0 = _mm256_mul_ps(_mm256_loadu_ps(q1), k_lo);
            let mut a1_1 = _mm256_mul_ps(_mm256_loadu_ps(q1.add(8)), k_hi);
            let mut a2_0 = _mm256_mul_ps(_mm256_loadu_ps(q2), k_lo);
            let mut a2_1 = _mm256_mul_ps(_mm256_loadu_ps(q2.add(8)), k_hi);
            let mut a3_0 = _mm256_mul_ps(_mm256_loadu_ps(q3), k_lo);
            let mut a3_1 = _mm256_mul_ps(_mm256_loadu_ps(q3.add(8)), k_hi);

            let mut i = 16usize;
            while i < 128 {
                let k_lo = _mm256_loadu_ps(kp0.add(i));
                let k_hi = _mm256_loadu_ps(kp0.add(i + 8));
                a0_0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(i)), k_lo, a0_0);
                a0_1 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(i + 8)), k_hi, a0_1);
                a1_0 = _mm256_fmadd_ps(_mm256_loadu_ps(q1.add(i)), k_lo, a1_0);
                a1_1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1.add(i + 8)), k_hi, a1_1);
                a2_0 = _mm256_fmadd_ps(_mm256_loadu_ps(q2.add(i)), k_lo, a2_0);
                a2_1 = _mm256_fmadd_ps(_mm256_loadu_ps(q2.add(i + 8)), k_hi, a2_1);
                a3_0 = _mm256_fmadd_ps(_mm256_loadu_ps(q3.add(i)), k_lo, a3_0);
                a3_1 = _mm256_fmadd_ps(_mm256_loadu_ps(q3.add(i + 8)), k_hi, a3_1);
                i += 16;
            }

            let s4 = _mm_mul_ps(
                hsum4x8_ps_avx2(
                    _mm256_add_ps(a0_0, a0_1),
                    _mm256_add_ps(a1_0, a1_1),
                    _mm256_add_ps(a2_0, a2_1),
                    _mm256_add_ps(a3_0, a3_1),
                ),
                v_scale4,
            );
            let s4_i = _mm_castps_si128(s4);
            *row0.add(j) = f32::from_bits(_mm_extract_epi32::<0>(s4_i) as u32);
            *row1.add(j) = f32::from_bits(_mm_extract_epi32::<1>(s4_i) as u32);
            *row2.add(j) = f32::from_bits(_mm_extract_epi32::<2>(s4_i) as u32);
            *row3.add(j) = f32::from_bits(_mm_extract_epi32::<3>(s4_i) as u32);
        }
    }
}

/// Register-tiled 2-Query x `block_len`-Key (`head_dim = 128`) FP32 `QK^T` microkernel.
///
/// Uses `2Q x 4K` (`8` accumulators + `2` Q + `1` K = `11 / 16` YMMs, `0` spills), falling back to
/// `2Q x 1K` for the remaining `block_len % 4` keys.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
// SAFETY: Caller guarantees AVX2+FMA, `q0`/`q1` valid for `128` f32s, `k_hm_ptr` valid for `block_len * 128` f32s, and `scores_out` valid for `2` `[f32; 32]` rows.
unsafe fn qkt_dot_2q_bc_hd128_f32_avx2(
    q0: *const f32,
    q1: *const f32,
    k_hm_ptr: *const f32,
    block_len: usize,
    scale: f32,
    scores_out: *mut [f32; 32],
) {
    // SAFETY: Upheld by caller contract; `block_len <= 32` bounds writes into `scores_out[0..2]`.
    unsafe {
        let row0 = (*scores_out.add(0)).as_mut_ptr();
        let row1 = (*scores_out.add(1)).as_mut_ptr();
        let v_scale4 = _mm_set1_ps(scale);

        let mut j = 0usize;
        while j + 4 <= block_len {
            let kp0 = k_hm_ptr.add(j * 128);
            let kp1 = kp0.add(128);
            let kp2 = kp0.add(256);
            let kp3 = kp0.add(384);

            let qv0 = _mm256_loadu_ps(q0);
            let qv1 = _mm256_loadu_ps(q1);
            let k0 = _mm256_loadu_ps(kp0);
            let mut a0 = _mm256_mul_ps(qv0, k0);
            let mut b0 = _mm256_mul_ps(qv1, k0);
            let k1 = _mm256_loadu_ps(kp1);
            let mut a1 = _mm256_mul_ps(qv0, k1);
            let mut b1 = _mm256_mul_ps(qv1, k1);
            let k2 = _mm256_loadu_ps(kp2);
            let mut a2 = _mm256_mul_ps(qv0, k2);
            let mut b2 = _mm256_mul_ps(qv1, k2);
            let k3 = _mm256_loadu_ps(kp3);
            let mut a3 = _mm256_mul_ps(qv0, k3);
            let mut b3 = _mm256_mul_ps(qv1, k3);

            let mut i = 8usize;
            while i < 128 {
                let qv0 = _mm256_loadu_ps(q0.add(i));
                let qv1 = _mm256_loadu_ps(q1.add(i));
                let k0 = _mm256_loadu_ps(kp0.add(i));
                a0 = _mm256_fmadd_ps(qv0, k0, a0);
                b0 = _mm256_fmadd_ps(qv1, k0, b0);
                let k1 = _mm256_loadu_ps(kp1.add(i));
                a1 = _mm256_fmadd_ps(qv0, k1, a1);
                b1 = _mm256_fmadd_ps(qv1, k1, b1);
                let k2 = _mm256_loadu_ps(kp2.add(i));
                a2 = _mm256_fmadd_ps(qv0, k2, a2);
                b2 = _mm256_fmadd_ps(qv1, k2, b2);
                let k3 = _mm256_loadu_ps(kp3.add(i));
                a3 = _mm256_fmadd_ps(qv0, k3, a3);
                b3 = _mm256_fmadd_ps(qv1, k3, b3);
                i += 8;
            }

            let sum4_0 = _mm_mul_ps(hsum4x8_ps_avx2(a0, a1, a2, a3), v_scale4);
            _mm_storeu_ps(row0.add(j), sum4_0);

            let sum4_1 = _mm_mul_ps(hsum4x8_ps_avx2(b0, b1, b2, b3), v_scale4);
            _mm_storeu_ps(row1.add(j), sum4_1);

            j += 4;
        }

        while j < block_len {
            let kp0 = k_hm_ptr.add(j * 128);
            let k_lo = _mm256_loadu_ps(kp0);
            let k_hi = _mm256_loadu_ps(kp0.add(8));
            let mut a0 = _mm256_mul_ps(_mm256_loadu_ps(q0), k_lo);
            let mut a1 = _mm256_mul_ps(_mm256_loadu_ps(q0.add(8)), k_hi);
            let mut b0 = _mm256_mul_ps(_mm256_loadu_ps(q1), k_lo);
            let mut b1 = _mm256_mul_ps(_mm256_loadu_ps(q1.add(8)), k_hi);

            let mut i = 16usize;
            while i < 128 {
                let k_lo = _mm256_loadu_ps(kp0.add(i));
                let k_hi = _mm256_loadu_ps(kp0.add(i + 8));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(i)), k_lo, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(i + 8)), k_hi, a1);
                b0 = _mm256_fmadd_ps(_mm256_loadu_ps(q1.add(i)), k_lo, b0);
                b1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1.add(i + 8)), k_hi, b1);
                i += 16;
            }

            *row0.add(j) = hsum256_ps(_mm256_add_ps(a0, a1)) * scale;
            *row1.add(j) = hsum256_ps(_mm256_add_ps(b0, b1)) * scale;
            j += 1;
        }
    }
}

/// Register-tiled 1-Query x `block_len`-Key (`head_dim = 128`) FP32 `QK^T` microkernel.
///
/// Uses `1Q x 4K` (`4` accumulators + `1` Q + `1` K = `6 / 16` YMMs, `0` spills), falling back to
/// `1Q x 1K` for the remaining `block_len % 4` keys.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
// SAFETY: Caller guarantees AVX2+FMA, `q0` valid for `128` f32s, `k_hm_ptr` valid for `block_len * 128` f32s, and `scores_out` valid for `1` `[f32; 32]` row.
unsafe fn qkt_dot_1q_bc_hd128_f32_avx2(
    q0: *const f32,
    k_hm_ptr: *const f32,
    block_len: usize,
    scale: f32,
    scores_out: *mut [f32; 32],
) {
    // SAFETY: Upheld by caller contract; `block_len <= 32` bounds writes into `scores_out[0]`.
    unsafe {
        let row0 = (*scores_out.add(0)).as_mut_ptr();
        let v_scale4 = _mm_set1_ps(scale);

        let mut j = 0usize;
        while j + 4 <= block_len {
            let kp0 = k_hm_ptr.add(j * 128);
            let kp1 = kp0.add(128);
            let kp2 = kp0.add(256);
            let kp3 = kp0.add(384);

            let qv0 = _mm256_loadu_ps(q0);
            let mut a0 = _mm256_mul_ps(qv0, _mm256_loadu_ps(kp0));
            let mut a1 = _mm256_mul_ps(qv0, _mm256_loadu_ps(kp1));
            let mut a2 = _mm256_mul_ps(qv0, _mm256_loadu_ps(kp2));
            let mut a3 = _mm256_mul_ps(qv0, _mm256_loadu_ps(kp3));

            let mut i = 8usize;
            while i < 128 {
                let qv0 = _mm256_loadu_ps(q0.add(i));
                a0 = _mm256_fmadd_ps(qv0, _mm256_loadu_ps(kp0.add(i)), a0);
                a1 = _mm256_fmadd_ps(qv0, _mm256_loadu_ps(kp1.add(i)), a1);
                a2 = _mm256_fmadd_ps(qv0, _mm256_loadu_ps(kp2.add(i)), a2);
                a3 = _mm256_fmadd_ps(qv0, _mm256_loadu_ps(kp3.add(i)), a3);
                i += 8;
            }

            let sum4 = _mm_mul_ps(hsum4x8_ps_avx2(a0, a1, a2, a3), v_scale4);
            _mm_storeu_ps(row0.add(j), sum4);
            j += 4;
        }

        while j < block_len {
            let kp0 = k_hm_ptr.add(j * 128);
            let mut a0 = _mm256_mul_ps(_mm256_loadu_ps(q0), _mm256_loadu_ps(kp0));
            let mut a1 = _mm256_mul_ps(_mm256_loadu_ps(q0.add(8)), _mm256_loadu_ps(kp0.add(8)));

            let mut i = 16usize;
            while i < 128 {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(i)), _mm256_loadu_ps(kp0.add(i)), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(i + 8)), _mm256_loadu_ps(kp0.add(i + 8)), a1);
                i += 16;
            }
            *row0.add(j) = hsum256_ps(_mm256_add_ps(a0, a1)) * scale;
            j += 1;
        }
    }
}

/// Horizontal maximum across all 8 lanes of an AVX2 `__m256` vector.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
// SAFETY: Caller guarantees AVX2 CPU support.
unsafe fn hmax256_ps(v: __m256) -> f32 {
    let m128 = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    let m32 = _mm_max_ss(m64, _mm_shuffle_ps::<0x55>(m64, m64));
    _mm_cvtss_f32(m32)
}

/// Fast AVX2+FMA `exp(x)` for non-positive inputs (`x <= 0.0` or `-inf`).
///
/// Omits the upper `+87.3` clamp used in the general `_mm256_exp_ps_fast` path, freeing one YMM
/// register so online-softmax loops fit in 16 YMM registers without stack spills.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
// SAFETY: Caller guarantees AVX2+FMA and that active lanes satisfy `x <= 0.0` (or `-inf`).
unsafe fn exp256_nonpos_ps_avx2(x: __m256) -> __m256 {
    let min_x = _mm256_set1_ps(-88.0);
    let x_clamped = _mm256_max_ps(min_x, x);

    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let k_float = _mm256_round_ps(
        _mm256_mul_ps(x_clamped, log2e),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
    );

    let c1 = _mm256_set1_ps(0.693359375);
    let c2 = _mm256_set1_ps(-0.00021219444);
    let r1 = _mm256_fnmadd_ps(k_float, c1, x_clamped);
    let r = _mm256_fnmadd_ps(k_float, c2, r1);

    let p5 = _mm256_set1_ps(1.0 / 120.0);
    let p4 = _mm256_set1_ps(1.0 / 24.0);
    let p3 = _mm256_set1_ps(1.0 / 6.0);
    let p2 = _mm256_set1_ps(0.5);
    let p1 = _mm256_set1_ps(1.0);

    let mut poly = _mm256_fmadd_ps(p5, r, p4);
    poly = _mm256_fmadd_ps(poly, r, p3);
    poly = _mm256_fmadd_ps(poly, r, p2);
    poly = _mm256_fmadd_ps(poly, r, p1);
    poly = _mm256_fmadd_ps(poly, r, p1);

    let k_int = _mm256_cvtps_epi32(k_float);
    let exp_bias = _mm256_add_epi32(k_int, _mm256_set1_epi32(127));
    let scale = _mm256_castsi256_ps(_mm256_slli_epi32(exp_bias, 23));

    _mm256_mul_ps(poly, scale)
}

/// Branchlessly updates up to `actual_br <= 4` online-softmax rows in one AVX2 YMM vector.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
// SAFETY: Caller guarantees AVX2+FMA, valid `[f32; 4]` arrays, and `actual_br <= 4`.
unsafe fn compute_online_softmax_alpha_4_avx2(
    m_prev: &mut [f32; 4],
    m_block: &[f32; 4],
    d_running: &mut [f32; 4],
    alpha_out: &mut [f32; 4],
    actual_br: usize,
) {
    // SAFETY: Upheld by caller contract; upper 128 bits are zero-initialized and never stored.
    unsafe {
        let zero256 = _mm256_setzero_ps();
        let mp = _mm256_insertf128_ps::<0>(zero256, _mm_loadu_ps(m_prev.as_ptr()));
        let mb = _mm256_insertf128_ps::<0>(zero256, _mm_loadu_ps(m_block.as_ptr()));
        let dr = _mm256_insertf128_ps::<0>(zero256, _mm_loadu_ps(d_running.as_ptr()));
        let a_old = _mm256_insertf128_ps::<0>(zero256, _mm_loadu_ps(alpha_out.as_ptr()));

        let neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
        let ones = _mm256_set1_ps(1.0);
        let cutoff = _mm256_set1_ps(-88.0);

        let mp_is_neginf = _mm256_cmp_ps::<_CMP_EQ_OQ>(mp, neg_inf);
        let mb_is_neginf = _mm256_cmp_ps::<_CMP_EQ_OQ>(mb, neg_inf);
        let mb_gt_mp = _mm256_cmp_ps::<_CMP_GT_OQ>(mb, mp);

        let update_m = _mm256_andnot_ps(mb_is_neginf, _mm256_or_ps(mp_is_neginf, mb_gt_mp));
        let m_new = _mm256_blendv_ps(mp, mb, update_m);
        let diff = _mm256_sub_ps(mp, m_new);

        let le_neg88 = _mm256_cmp_ps::<_CMP_LE_OQ>(diff, cutoff);
        let exp_diff = exp256_nonpos_ps_avx2(diff);
        let a_clamped = _mm256_andnot_ps(le_neg88, exp_diff);
        let a_no_prev_inf = _mm256_andnot_ps(mp_is_neginf, a_clamped);
        let alpha_raw = _mm256_blendv_ps(ones, a_no_prev_inf, update_m);

        let scale_d = _mm256_andnot_ps(_mm256_or_ps(mb_is_neginf, mp_is_neginf), mb_gt_mp);
        let d_scaled = _mm256_mul_ps(dr, alpha_raw);
        let d_new = _mm256_blendv_ps(dr, d_scaled, scale_d);

        let lane_idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let br_vec = _mm256_set1_epi32(actual_br.min(4) as i32);
        let active_mask = _mm256_castsi256_ps(_mm256_cmpgt_epi32(br_vec, lane_idx));

        _mm_storeu_ps(
            m_prev.as_mut_ptr(),
            _mm256_castps256_ps128(_mm256_blendv_ps(mp, m_new, active_mask)),
        );
        _mm_storeu_ps(
            d_running.as_mut_ptr(),
            _mm256_castps256_ps128(_mm256_blendv_ps(dr, d_new, active_mask)),
        );
        _mm_storeu_ps(
            alpha_out.as_mut_ptr(),
            _mm256_castps256_ps128(_mm256_blendv_ps(a_old, alpha_raw, active_mask)),
        );
    }
}

#[cfg(target_arch = "x86_64")]
static MASK_LANE_INDICES: [i32; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7,
    8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23,
    24, 25, 26, 27, 28, 29, 30, 31,
];

/// Vectorized AVX2+FMA online softmax row-group update for `Bc = 32` (`actual_br <= 4`),
/// returning deferred accumulator rescale factors `alpha_out[0..actual_br]` (`0` `expf@PLT` calls, `0` YMM spills).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
// SAFETY: Caller guarantees AVX2+FMA, valid 4-row score/output buffers, and `actual_br <= 4`.
pub(super) unsafe fn online_softmax_update_br_bc32_avx2_impl<const ALL_ALLOWED: bool, const FIRST_TILE: bool>(
    scores: *const [f32; 32],
    valid_lens: &[usize; 4],
    actual_br: usize,
    m_running: &mut [f32; 4],
    d_running: &mut [f32; 4],
    p_out: *mut [f32; 32],
    alpha_out: &mut [f32; 4],
) {
    // SAFETY: Upheld by caller contract; fixed 32-element score/output rows allow full 4x8 vector loads.
    unsafe {
        let br = actual_br.min(4);
        let neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
        let idx_ptr = MASK_LANE_INDICES.as_ptr() as *const __m256i;
        let mut m_block = [f32::NEG_INFINITY; 4];

        if ALL_ALLOWED {
            for i in 0..br {
                let s_ptr = (*scores.add(i)).as_ptr();
                let m01 = _mm256_max_ps(_mm256_loadu_ps(s_ptr), _mm256_loadu_ps(s_ptr.add(8)));
                let m23 = _mm256_max_ps(_mm256_loadu_ps(s_ptr.add(16)), _mm256_loadu_ps(s_ptr.add(24)));
                let mb = hmax256_ps(_mm256_max_ps(m01, m23));
                *m_block.get_unchecked_mut(i) = mb;
                if mb == f32::NEG_INFINITY {
                    (*p_out.add(i)).fill(0.0);
                }
            }
        } else {
            for i in 0..br {
                let vl = *valid_lens.get_unchecked(i);
                if vl == 0 {
                    (*p_out.add(i)).fill(0.0);
                    continue;
                }
                let s_ptr = (*scores.add(i)).as_ptr();
                let (s0, s1, s2, s3) = if vl >= 32 {
                    (
                        _mm256_loadu_ps(s_ptr),
                        _mm256_loadu_ps(s_ptr.add(8)),
                        _mm256_loadu_ps(s_ptr.add(16)),
                        _mm256_loadu_ps(s_ptr.add(24)),
                    )
                } else {
                    let vl_vec = _mm256_set1_epi32(vl as i32);
                    let mk0 = _mm256_castsi256_ps(_mm256_cmpgt_epi32(vl_vec, _mm256_loadu_si256(idx_ptr)));
                    let mk1 = _mm256_castsi256_ps(_mm256_cmpgt_epi32(vl_vec, _mm256_loadu_si256(idx_ptr.add(1))));
                    let mk2 = _mm256_castsi256_ps(_mm256_cmpgt_epi32(vl_vec, _mm256_loadu_si256(idx_ptr.add(2))));
                    let mk3 = _mm256_castsi256_ps(_mm256_cmpgt_epi32(vl_vec, _mm256_loadu_si256(idx_ptr.add(3))));
                    (
                        _mm256_blendv_ps(neg_inf, _mm256_loadu_ps(s_ptr), mk0),
                        _mm256_blendv_ps(neg_inf, _mm256_loadu_ps(s_ptr.add(8)), mk1),
                        _mm256_blendv_ps(neg_inf, _mm256_loadu_ps(s_ptr.add(16)), mk2),
                        _mm256_blendv_ps(neg_inf, _mm256_loadu_ps(s_ptr.add(24)), mk3),
                    )
                };
                let mb = hmax256_ps(_mm256_max_ps(_mm256_max_ps(s0, s1), _mm256_max_ps(s2, s3)));
                *m_block.get_unchecked_mut(i) = mb;
                if mb == f32::NEG_INFINITY {
                    (*p_out.add(i)).fill(0.0);
                }
            }
        }

        if FIRST_TILE {
            for i in 0..br {
                let mb = *m_block.get_unchecked(i);
                if mb == f32::NEG_INFINITY {
                    *alpha_out.get_unchecked_mut(i) = 1.0;
                } else {
                    *m_running.get_unchecked_mut(i) = mb;
                    *alpha_out.get_unchecked_mut(i) = 0.0;
                }
            }
        } else {
            compute_online_softmax_alpha_4_avx2(m_running, &m_block, d_running, alpha_out, br);
        }

        for i in 0..br {
            if *m_block.get_unchecked(i) == f32::NEG_INFINITY
                || (!ALL_ALLOWED && *valid_lens.get_unchecked(i) == 0)
            {
                continue;
            }
            let s_ptr = (*scores.add(i)).as_ptr();
            let p_ptr = (*p_out.add(i)).as_mut_ptr();
            let m_val = *m_running.get_unchecked(i);
            let mut sum_vec = _mm256_setzero_ps();

            if ALL_ALLOWED || *valid_lens.get_unchecked(i) >= 32 {
                let m_vec = _mm256_set1_ps(m_val);
                for chunk in 0..4usize {
                    let off = chunk * 8;
                    let e = exp256_nonpos_ps_avx2(_mm256_sub_ps(_mm256_loadu_ps(s_ptr.add(off)), m_vec));
                    _mm256_storeu_ps(p_ptr.add(off), e);
                    sum_vec = _mm256_add_ps(sum_vec, e);
                }
            } else {
                let vl = *valid_lens.get_unchecked(i);
                let vl_i32 = vl as i32;
                let m_vec = _mm256_set1_ps(m_val);
                let vl_vec = _mm256_set1_epi32(vl_i32);
                let zero_v = _mm256_setzero_ps();
                for chunk in 0..4usize {
                    let off = chunk * 8;
                    if off >= vl {
                        _mm256_storeu_ps(p_ptr.add(off), zero_v);
                    } else if off + 8 <= vl {
                        let e = exp256_nonpos_ps_avx2(_mm256_sub_ps(_mm256_loadu_ps(s_ptr.add(off)), m_vec));
                        _mm256_storeu_ps(p_ptr.add(off), e);
                        sum_vec = _mm256_add_ps(sum_vec, e);
                    } else {
                        let mk = _mm256_castsi256_ps(_mm256_cmpgt_epi32(vl_vec, _mm256_loadu_si256(idx_ptr.add(chunk))));
                        let s = _mm256_blendv_ps(neg_inf, _mm256_loadu_ps(s_ptr.add(off)), mk);
                        let e = _mm256_and_ps(exp256_nonpos_ps_avx2(_mm256_sub_ps(s, m_vec)), mk);
                        _mm256_storeu_ps(p_ptr.add(off), e);
                        sum_vec = _mm256_add_ps(sum_vec, e);
                    }
                }
            }

            *d_running.get_unchecked_mut(i) += hsum256_ps(sum_vec);
        }
    }
}

/// Register-tiled `P @ V` FP32 value-accumulation microkernel (`head_dim = 128`, `Bc <= 32`) using AVX2+FMA3.
///
/// Pins `8` YMM accumulators (`4` rows x `16` floats, `2` rows x `32` floats, or `1` row x `64` floats)
/// across the entire `active_len <= 32` value block from contiguous Head-Major `v_hm_f32`, fusing the
/// deferred online-softmax `alpha` rescale on load when `!FIRST_TILE` (`0` YMM stack spills).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
// SAFETY: Caller guarantees AVX2+FMA, `BR_TIER <= 2`, `active_len <= 32`, and valid `o_buf`/`alpha`/`p_block`/`v_hm_ptr` buffers.
pub(super) unsafe fn pv_accum_br4_bc32_hd128_f32_avx2_impl<const BR_TIER: u8, const FIRST_TILE: bool>(
    o_buf: *mut f32,
    alpha: *const f32,
    p_block: *const [f32; 32],
    v_hm_ptr: *const f32,
    active_len: usize,
) {
    // SAFETY: Upheld by caller contract; `d_off` stays within `0..128` and `j` stays within `0..active_len <= 32`.
    unsafe {
        if BR_TIER == 0 {
            // 2-pass 1 row x 64 floats = 8 YMM accumulators.
            let pb0 = (*p_block.add(0)).as_ptr();
            let a0 = if FIRST_TILE {
                _mm256_setzero_ps()
            } else {
                _mm256_set1_ps(*alpha.add(0))
            };
            let mut d_off = 0usize;
            while d_off < 128 {
                let r0 = o_buf.add(d_off);
                let (mut o0_0, mut o0_1, mut o0_2, mut o0_3);
                let (mut o0_4, mut o0_5, mut o0_6, mut o0_7);
                if FIRST_TILE {
                    o0_0 = _mm256_setzero_ps();
                    o0_1 = _mm256_setzero_ps();
                    o0_2 = _mm256_setzero_ps();
                    o0_3 = _mm256_setzero_ps();
                    o0_4 = _mm256_setzero_ps();
                    o0_5 = _mm256_setzero_ps();
                    o0_6 = _mm256_setzero_ps();
                    o0_7 = _mm256_setzero_ps();
                } else {
                    o0_0 = _mm256_mul_ps(_mm256_loadu_ps(r0.add(0)), a0);
                    o0_1 = _mm256_mul_ps(_mm256_loadu_ps(r0.add(8)), a0);
                    o0_2 = _mm256_mul_ps(_mm256_loadu_ps(r0.add(16)), a0);
                    o0_3 = _mm256_mul_ps(_mm256_loadu_ps(r0.add(24)), a0);
                    o0_4 = _mm256_mul_ps(_mm256_loadu_ps(r0.add(32)), a0);
                    o0_5 = _mm256_mul_ps(_mm256_loadu_ps(r0.add(40)), a0);
                    o0_6 = _mm256_mul_ps(_mm256_loadu_ps(r0.add(48)), a0);
                    o0_7 = _mm256_mul_ps(_mm256_loadu_ps(r0.add(56)), a0);
                }

                for j in 0..active_len {
                    let vp = v_hm_ptr.add(j * 128 + d_off);
                    let p0 = _mm256_set1_ps(*pb0.add(j));
                    o0_0 = _mm256_fmadd_ps(p0, _mm256_loadu_ps(vp.add(0)), o0_0);
                    o0_1 = _mm256_fmadd_ps(p0, _mm256_loadu_ps(vp.add(8)), o0_1);
                    o0_2 = _mm256_fmadd_ps(p0, _mm256_loadu_ps(vp.add(16)), o0_2);
                    o0_3 = _mm256_fmadd_ps(p0, _mm256_loadu_ps(vp.add(24)), o0_3);
                    o0_4 = _mm256_fmadd_ps(p0, _mm256_loadu_ps(vp.add(32)), o0_4);
                    o0_5 = _mm256_fmadd_ps(p0, _mm256_loadu_ps(vp.add(40)), o0_5);
                    o0_6 = _mm256_fmadd_ps(p0, _mm256_loadu_ps(vp.add(48)), o0_6);
                    o0_7 = _mm256_fmadd_ps(p0, _mm256_loadu_ps(vp.add(56)), o0_7);
                }

                _mm256_storeu_ps(r0.add(0), o0_0);
                _mm256_storeu_ps(r0.add(8), o0_1);
                _mm256_storeu_ps(r0.add(16), o0_2);
                _mm256_storeu_ps(r0.add(24), o0_3);
                _mm256_storeu_ps(r0.add(32), o0_4);
                _mm256_storeu_ps(r0.add(40), o0_5);
                _mm256_storeu_ps(r0.add(48), o0_6);
                _mm256_storeu_ps(r0.add(56), o0_7);
                d_off += 64;
            }
            return;
        }

        if BR_TIER == 1 {
            // 4-pass 2 rows x 32 floats = 8 YMM accumulators.
            let pb0 = (*p_block.add(0)).as_ptr();
            let pb1 = (*p_block.add(1)).as_ptr();
            let mut d_off = 0usize;
            while d_off < 128 {
                let r0 = o_buf.add(d_off);
                let r1 = o_buf.add(128 + d_off);
                let (mut o0_0, mut o0_1, mut o0_2, mut o0_3);
                let (mut o1_0, mut o1_1, mut o1_2, mut o1_3);
                if FIRST_TILE {
                    o0_0 = _mm256_setzero_ps();
                    o0_1 = _mm256_setzero_ps();
                    o0_2 = _mm256_setzero_ps();
                    o0_3 = _mm256_setzero_ps();
                    o1_0 = _mm256_setzero_ps();
                    o1_1 = _mm256_setzero_ps();
                    o1_2 = _mm256_setzero_ps();
                    o1_3 = _mm256_setzero_ps();
                } else {
                    let a0 = _mm256_set1_ps(*alpha.add(0));
                    let a1 = _mm256_set1_ps(*alpha.add(1));
                    o0_0 = _mm256_mul_ps(_mm256_loadu_ps(r0.add(0)), a0);
                    o0_1 = _mm256_mul_ps(_mm256_loadu_ps(r0.add(8)), a0);
                    o0_2 = _mm256_mul_ps(_mm256_loadu_ps(r0.add(16)), a0);
                    o0_3 = _mm256_mul_ps(_mm256_loadu_ps(r0.add(24)), a0);
                    o1_0 = _mm256_mul_ps(_mm256_loadu_ps(r1.add(0)), a1);
                    o1_1 = _mm256_mul_ps(_mm256_loadu_ps(r1.add(8)), a1);
                    o1_2 = _mm256_mul_ps(_mm256_loadu_ps(r1.add(16)), a1);
                    o1_3 = _mm256_mul_ps(_mm256_loadu_ps(r1.add(24)), a1);
                }

                for j in 0..active_len {
                    let vp = v_hm_ptr.add(j * 128 + d_off);
                    let p0 = _mm256_set1_ps(*pb0.add(j));
                    let p1 = _mm256_set1_ps(*pb1.add(j));

                    let v0 = _mm256_loadu_ps(vp.add(0));
                    let v1 = _mm256_loadu_ps(vp.add(8));
                    o0_0 = _mm256_fmadd_ps(p0, v0, o0_0);
                    o0_1 = _mm256_fmadd_ps(p0, v1, o0_1);
                    o1_0 = _mm256_fmadd_ps(p1, v0, o1_0);
                    o1_1 = _mm256_fmadd_ps(p1, v1, o1_1);

                    let v2 = _mm256_loadu_ps(vp.add(16));
                    let v3 = _mm256_loadu_ps(vp.add(24));
                    o0_2 = _mm256_fmadd_ps(p0, v2, o0_2);
                    o0_3 = _mm256_fmadd_ps(p0, v3, o0_3);
                    o1_2 = _mm256_fmadd_ps(p1, v2, o1_2);
                    o1_3 = _mm256_fmadd_ps(p1, v3, o1_3);
                }

                _mm256_storeu_ps(r0.add(0), o0_0);
                _mm256_storeu_ps(r0.add(8), o0_1);
                _mm256_storeu_ps(r0.add(16), o0_2);
                _mm256_storeu_ps(r0.add(24), o0_3);
                _mm256_storeu_ps(r1.add(0), o1_0);
                _mm256_storeu_ps(r1.add(8), o1_1);
                _mm256_storeu_ps(r1.add(16), o1_2);
                _mm256_storeu_ps(r1.add(24), o1_3);
                d_off += 32;
            }
            return;
        }

        // Primary path: 5 passes of 4 rows x 24 floats + 1 pass of 4 rows x 8 floats = 6 passes.
        // Uses 12 YMM accumulators + 3 V loads + 1 P broadcast = 16 YMMs.
        let pb0 = (*p_block.add(0)).as_ptr();
        let pb1 = (*p_block.add(1)).as_ptr();
        let pb2 = (*p_block.add(2)).as_ptr();
        let pb3 = (*p_block.add(3)).as_ptr();

        let mut d_off = 0usize;
        while d_off < 120 {
            let r0 = o_buf.add(d_off);
            let r1 = o_buf.add(128 + d_off);
            let r2 = o_buf.add(256 + d_off);
            let r3 = o_buf.add(384 + d_off);

            let (mut o0_0, mut o0_1, mut o0_2);
            let (mut o1_0, mut o1_1, mut o1_2);
            let (mut o2_0, mut o2_1, mut o2_2);
            let (mut o3_0, mut o3_1, mut o3_2);

            if FIRST_TILE {
                o0_0 = _mm256_setzero_ps();
                o0_1 = _mm256_setzero_ps();
                o0_2 = _mm256_setzero_ps();
                o1_0 = _mm256_setzero_ps();
                o1_1 = _mm256_setzero_ps();
                o1_2 = _mm256_setzero_ps();
                o2_0 = _mm256_setzero_ps();
                o2_1 = _mm256_setzero_ps();
                o2_2 = _mm256_setzero_ps();
                o3_0 = _mm256_setzero_ps();
                o3_1 = _mm256_setzero_ps();
                o3_2 = _mm256_setzero_ps();
            } else {
                let a0 = _mm256_set1_ps(*alpha.add(0));
                o0_0 = _mm256_mul_ps(_mm256_loadu_ps(r0.add(0)), a0);
                o0_1 = _mm256_mul_ps(_mm256_loadu_ps(r0.add(8)), a0);
                o0_2 = _mm256_mul_ps(_mm256_loadu_ps(r0.add(16)), a0);
                let a1 = _mm256_set1_ps(*alpha.add(1));
                o1_0 = _mm256_mul_ps(_mm256_loadu_ps(r1.add(0)), a1);
                o1_1 = _mm256_mul_ps(_mm256_loadu_ps(r1.add(8)), a1);
                o1_2 = _mm256_mul_ps(_mm256_loadu_ps(r1.add(16)), a1);
                let a2 = _mm256_set1_ps(*alpha.add(2));
                o2_0 = _mm256_mul_ps(_mm256_loadu_ps(r2.add(0)), a2);
                o2_1 = _mm256_mul_ps(_mm256_loadu_ps(r2.add(8)), a2);
                o2_2 = _mm256_mul_ps(_mm256_loadu_ps(r2.add(16)), a2);
                let a3 = _mm256_set1_ps(*alpha.add(3));
                o3_0 = _mm256_mul_ps(_mm256_loadu_ps(r3.add(0)), a3);
                o3_1 = _mm256_mul_ps(_mm256_loadu_ps(r3.add(8)), a3);
                o3_2 = _mm256_mul_ps(_mm256_loadu_ps(r3.add(16)), a3);
            }

            if active_len > 0 {
                let end_off = active_len * 4;
                let vp_base = v_hm_ptr.add(d_off);
                // Pin 12 accumulators (ymm0..ymm11), 3 V loads (ymm12..ymm14), and 1 P broadcast
                // (ymm15) across `0..active_len` (`0` spills).
                std::arch::asm!(
                    ".p2align 4",
                    "2:",
                    "vmovups ymm12, ymmword ptr [{vp}]",
                    "vmovups ymm13, ymmword ptr [{vp} + 32]",
                    "vmovups ymm14, ymmword ptr [{vp} + 64]",
                    "vbroadcastss ymm15, dword ptr [{pb0} + {j_off}]",
                    "vfmadd231ps ymm0, ymm12, ymm15",
                    "vfmadd231ps ymm1, ymm13, ymm15",
                    "vfmadd231ps ymm2, ymm14, ymm15",
                    "vbroadcastss ymm15, dword ptr [{pb1} + {j_off}]",
                    "vfmadd231ps ymm3, ymm12, ymm15",
                    "vfmadd231ps ymm4, ymm13, ymm15",
                    "vfmadd231ps ymm5, ymm14, ymm15",
                    "vbroadcastss ymm15, dword ptr [{pb2} + {j_off}]",
                    "vfmadd231ps ymm6, ymm12, ymm15",
                    "vfmadd231ps ymm7, ymm13, ymm15",
                    "vfmadd231ps ymm8, ymm14, ymm15",
                    "vbroadcastss ymm15, dword ptr [{pb3} + {j_off}]",
                    "vfmadd231ps ymm9, ymm12, ymm15",
                    "vfmadd231ps ymm10, ymm13, ymm15",
                    "vfmadd231ps ymm11, ymm14, ymm15",
                    "add {vp}, 512",
                    "add {j_off}, 4",
                    "cmp {j_off}, {end_off}",
                    "jb 2b",
                    vp = inout(reg) vp_base => _,
                    pb0 = in(reg) pb0,
                    pb1 = in(reg) pb1,
                    pb2 = in(reg) pb2,
                    pb3 = in(reg) pb3,
                    j_off = inout(reg) 0usize => _,
                    end_off = in(reg) end_off,
                    inout("ymm0") o0_0,
                    inout("ymm1") o0_1,
                    inout("ymm2") o0_2,
                    inout("ymm3") o1_0,
                    inout("ymm4") o1_1,
                    inout("ymm5") o1_2,
                    inout("ymm6") o2_0,
                    inout("ymm7") o2_1,
                    inout("ymm8") o2_2,
                    inout("ymm9") o3_0,
                    inout("ymm10") o3_1,
                    inout("ymm11") o3_2,
                    out("ymm12") _,
                    out("ymm13") _,
                    out("ymm14") _,
                    out("ymm15") _,
                    options(nostack, readonly),
                );
            }

            _mm256_storeu_ps(r0.add(0), o0_0);
            _mm256_storeu_ps(r0.add(8), o0_1);
            _mm256_storeu_ps(r0.add(16), o0_2);
            _mm256_storeu_ps(r1.add(0), o1_0);
            _mm256_storeu_ps(r1.add(8), o1_1);
            _mm256_storeu_ps(r1.add(16), o1_2);
            _mm256_storeu_ps(r2.add(0), o2_0);
            _mm256_storeu_ps(r2.add(8), o2_1);
            _mm256_storeu_ps(r2.add(16), o2_2);
            _mm256_storeu_ps(r3.add(0), o3_0);
            _mm256_storeu_ps(r3.add(8), o3_1);
            _mm256_storeu_ps(r3.add(16), o3_2);
            d_off += 24;
        }

        // Tail 8 floats (`d_off = 120..128`).
        {
            let r0 = o_buf.add(120);
            let r1 = o_buf.add(248);
            let r2 = o_buf.add(376);
            let r3 = o_buf.add(504);

            let (mut o0, mut o1, mut o2, mut o3);
            if FIRST_TILE {
                o0 = _mm256_setzero_ps();
                o1 = _mm256_setzero_ps();
                o2 = _mm256_setzero_ps();
                o3 = _mm256_setzero_ps();
            } else {
                o0 = _mm256_mul_ps(_mm256_loadu_ps(r0), _mm256_set1_ps(*alpha.add(0)));
                o1 = _mm256_mul_ps(_mm256_loadu_ps(r1), _mm256_set1_ps(*alpha.add(1)));
                o2 = _mm256_mul_ps(_mm256_loadu_ps(r2), _mm256_set1_ps(*alpha.add(2)));
                o3 = _mm256_mul_ps(_mm256_loadu_ps(r3), _mm256_set1_ps(*alpha.add(3)));
            }

            let mut j = 0usize;
            while j + 2 <= active_len {
                let vp0 = v_hm_ptr.add(j * 128 + 120);
                let vp1 = vp0.add(128);
                let v0 = _mm256_loadu_ps(vp0);
                let v1 = _mm256_loadu_ps(vp1);

                o0 = _mm256_fmadd_ps(_mm256_set1_ps(*pb0.add(j)), v0, o0);
                o0 = _mm256_fmadd_ps(_mm256_set1_ps(*pb0.add(j + 1)), v1, o0);
                o1 = _mm256_fmadd_ps(_mm256_set1_ps(*pb1.add(j)), v0, o1);
                o1 = _mm256_fmadd_ps(_mm256_set1_ps(*pb1.add(j + 1)), v1, o1);
                o2 = _mm256_fmadd_ps(_mm256_set1_ps(*pb2.add(j)), v0, o2);
                o2 = _mm256_fmadd_ps(_mm256_set1_ps(*pb2.add(j + 1)), v1, o2);
                o3 = _mm256_fmadd_ps(_mm256_set1_ps(*pb3.add(j)), v0, o3);
                o3 = _mm256_fmadd_ps(_mm256_set1_ps(*pb3.add(j + 1)), v1, o3);
                j += 2;
            }
            if j < active_len {
                let v0 = _mm256_loadu_ps(v_hm_ptr.add(j * 128 + 120));
                o0 = _mm256_fmadd_ps(_mm256_set1_ps(*pb0.add(j)), v0, o0);
                o1 = _mm256_fmadd_ps(_mm256_set1_ps(*pb1.add(j)), v0, o1);
                o2 = _mm256_fmadd_ps(_mm256_set1_ps(*pb2.add(j)), v0, o2);
                o3 = _mm256_fmadd_ps(_mm256_set1_ps(*pb3.add(j)), v0, o3);
            }

            _mm256_storeu_ps(r0, o0);
            _mm256_storeu_ps(r1, o1);
            _mm256_storeu_ps(r2, o2);
            _mm256_storeu_ps(r3, o3);
        }
    }
}

/// Normalizes accumulated `o_buf_ptr[0..actual_br][0..128]` rows by `1.0 / d_running[i]` into `out_ptrs`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
// SAFETY: Caller guarantees AVX2+FMA, `actual_br <= 4`, `o_buf_ptr` readable for `actual_br * 128` floats, and each `out_ptrs[..actual_br]` writable for `128` floats.
pub(super) unsafe fn finalize_o_buf_hd128_avx2(
    o_buf_ptr: *const f32,
    out_ptrs: &[*mut f32; 4],
    d_running: &[f32; 4],
    actual_br: usize,
) {
    // SAFETY: Upheld by caller contract; `o_buf_ptr` and `out_ptrs[..actual_br]` span 128 floats per row.
    unsafe {
        let zero = _mm256_setzero_ps();
        for i in 0..actual_br {
            let dst = out_ptrs[i];
            if d_running[i] > 0.0 {
                let inv_d = _mm256_set1_ps(1.0 / d_running[i]);
                let src = o_buf_ptr.add(i * 128);
                let mut d = 0usize;
                while d < 128 {
                    _mm256_storeu_ps(dst.add(d), _mm256_mul_ps(_mm256_loadu_ps(src.add(d)), inv_d));
                    _mm256_storeu_ps(dst.add(d + 8), _mm256_mul_ps(_mm256_loadu_ps(src.add(d + 8)), inv_d));
                    _mm256_storeu_ps(dst.add(d + 16), _mm256_mul_ps(_mm256_loadu_ps(src.add(d + 16)), inv_d));
                    _mm256_storeu_ps(dst.add(d + 24), _mm256_mul_ps(_mm256_loadu_ps(src.add(d + 24)), inv_d));
                    d += 32;
                }
            } else {
                let mut d = 0usize;
                while d < 128 {
                    _mm256_storeu_ps(dst.add(d), zero);
                    _mm256_storeu_ps(dst.add(d + 8), zero);
                    _mm256_storeu_ps(dst.add(d + 16), zero);
                    _mm256_storeu_ps(dst.add(d + 24), zero);
                    d += 32;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
pub(super) struct Aligned4x128(pub(super) [[f32; 128]; 4]);

#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
pub(super) struct Aligned4x32(pub(super) [[f32; 32]; 4]);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
// SAFETY: Caller guarantees AVX2+FMA, `BR_TIER <= 2`, `1 <= actual_br <= 4`, and valid padded `q_f32_ptrs`/`out_ptrs`/`k_hm_head`/`v_hm_head`.
unsafe fn evaluate_hm_f32_flash_attention_block_hd128_tier<const BR_TIER: u8>(
    q_f32_ptrs: [*const f32; 4],
    out_ptrs: [*mut f32; 4],
    actual_br: usize,
    k_hm_head: *const f32,
    v_hm_head: *const f32,
    max_t: usize,
    min_max_t: usize,
    max_t_arr: [usize; 4],
    scale: f32,
) {
    // SAFETY: Upheld by caller contract (`AVX2+FMA`, `BR_TIER <= 2`, `1 <= actual_br <= 4`, valid Q/K/V/O pointers).
    unsafe {
        let mut o_buf = std::mem::MaybeUninit::<Aligned4x128>::uninit();
        let o_buf_ptr = o_buf.as_mut_ptr() as *mut f32;
        let mut m_running = [f32::NEG_INFINITY; 4];
        let mut d_running = [0.0f32; 4];
        if max_t == 0 {
            finalize_o_buf_hd128_avx2(o_buf_ptr, &out_ptrs, &d_running, actual_br);
            return;
        }

        let mut block_scores = std::mem::MaybeUninit::<Aligned4x32>::uninit();
        let mut p_block = std::mem::MaybeUninit::<Aligned4x32>::uninit();
        let scores_ptr = block_scores.as_mut_ptr() as *mut [f32; 32];
        let p_block_ptr = p_block.as_mut_ptr() as *mut [f32; 32];
        if BR_TIER == 2 && actual_br < 4 {
            // SAFETY: `p_block` reserves 4 `[f32; 32]` rows; zero row 3 once so `BR_TIER == 2` PV reads initialized floats.
            (*p_block_ptr.add(3)).fill(0.0);
        }
        let mut alpha = [0.0f32; 4];

        macro_rules! run_qkt_dot {
            ($kp:expr, $bl:expr) => {{
                if BR_TIER == 2 {
                    qkt_dot_4q_bc_hd128_f32_avx2(
                        q_f32_ptrs[0],
                        q_f32_ptrs[1],
                        q_f32_ptrs[2],
                        q_f32_ptrs[3],
                        $kp,
                        $bl,
                        scale,
                        scores_ptr,
                    );
                } else if BR_TIER == 1 {
                    qkt_dot_2q_bc_hd128_f32_avx2(
                        q_f32_ptrs[0],
                        q_f32_ptrs[1],
                        $kp,
                        $bl,
                        scale,
                        scores_ptr,
                    );
                } else {
                    qkt_dot_1q_bc_hd128_f32_avx2(
                        q_f32_ptrs[0],
                        $kp,
                        $bl,
                        scale,
                        scores_ptr,
                    );
                }
            }};
        }

        let pad_scores_tail = |block_len: usize| {
            if block_len < 32 {
                for i in 0..actual_br.min(4) {
                    let row = (*scores_ptr.add(i)).as_mut_ptr();
                    for k in block_len..32 {
                        *row.add(k) = f32::NEG_INFINITY;
                    }
                }
            }
        };

        let mut t_start = 0usize;
        if 32 <= min_max_t {
            run_qkt_dot!(k_hm_head, 32);
            online_softmax_update_br_bc32_avx2_impl::<true, true>(
                scores_ptr,
                &[32; 4],
                actual_br,
                &mut m_running,
                &mut d_running,
                p_block_ptr,
                &mut alpha,
            );
            pv_accum_br4_bc32_hd128_f32_avx2_impl::<BR_TIER, true>(
                o_buf_ptr,
                alpha.as_ptr(),
                p_block_ptr,
                v_hm_head,
                32,
            );
            t_start = 32;

            while t_start + 32 <= min_max_t {
                run_qkt_dot!(k_hm_head.add(t_start * 128), 32);
                online_softmax_update_br_bc32_avx2_impl::<true, false>(
                    scores_ptr,
                    &[32; 4],
                    actual_br,
                    &mut m_running,
                    &mut d_running,
                    p_block_ptr,
                    &mut alpha,
                );
                pv_accum_br4_bc32_hd128_f32_avx2_impl::<BR_TIER, false>(
                    o_buf_ptr,
                    alpha.as_ptr(),
                    p_block_ptr,
                    v_hm_head.add(t_start * 128),
                    32,
                );
                t_start += 32;
            }
        } else if t_start < max_t {
            let block_len = max_t.min(32);
            run_qkt_dot!(k_hm_head, block_len);
            pad_scores_tail(block_len);
            let mut v_lens = [0usize; 4];
            for i in 0..actual_br {
                v_lens[i] = max_t_arr[i].min(block_len);
            }
            online_softmax_update_br_bc32_avx2_impl::<false, true>(
                scores_ptr,
                &v_lens,
                actual_br,
                &mut m_running,
                &mut d_running,
                p_block_ptr,
                &mut alpha,
            );
            pv_accum_br4_bc32_hd128_f32_avx2_impl::<BR_TIER, true>(
                o_buf_ptr,
                alpha.as_ptr(),
                p_block_ptr,
                v_hm_head,
                block_len,
            );
            t_start = 32;
        }

        while t_start < max_t {
            let block_len = (max_t - t_start).min(32);
            run_qkt_dot!(k_hm_head.add(t_start * 128), block_len);
            pad_scores_tail(block_len);

            let mut v_lens = [0usize; 4];
            for i in 0..actual_br {
                v_lens[i] = max_t_arr[i].saturating_sub(t_start).min(block_len);
            }
            online_softmax_update_br_bc32_avx2_impl::<false, false>(
                scores_ptr,
                &v_lens,
                actual_br,
                &mut m_running,
                &mut d_running,
                p_block_ptr,
                &mut alpha,
            );
            pv_accum_br4_bc32_hd128_f32_avx2_impl::<BR_TIER, false>(
                o_buf_ptr,
                alpha.as_ptr(),
                p_block_ptr,
                v_hm_head.add(t_start * 128),
                block_len,
            );
            t_start += 32;
        }

        finalize_o_buf_hd128_avx2(o_buf_ptr, &out_ptrs, &d_running, actual_br);
    }
}

/// Evaluates FlashAttention-2 over a Head-Major FP32 K/V block for `actual_br <= 4` queries (`head_dim = 128`).
///
/// # Safety
///
/// Caller guarantees AVX2+FMA, `actual_br <= 4`, valid `q_f32_ptrs[..actual_br]`/`out_ptrs[..actual_br]`
/// for `128` elements, and `k_hm_head`/`v_hm_head` valid for `kv_len * 128` elements.
#[cfg(target_arch = "x86_64")]
// SAFETY: Caller guarantees AVX2+FMA, `actual_br <= 4`, and valid Q/K/V/O pointers.
pub(super) unsafe fn evaluate_hm_f32_flash_attention_block_hd128(
    mut q_f32_ptrs: [*const f32; 4],
    out_ptrs: [*mut f32; 4],
    actual_br: usize,
    k_hm_head: *const f32,
    v_hm_head: *const f32,
    kv_len: usize,
    scale: f32,
    is_causal: bool,
    q_pos_arr: [usize; 4],
) {
    // SAFETY: Caller guarantees CPU features and valid padded Q/K/V/O pointers.
    unsafe {
        if actual_br == 0 {
            return;
        }
        let q_pad = q_f32_ptrs[0];
        for i in actual_br..4 {
            q_f32_ptrs[i] = q_pad;
        }

        let mut max_t_arr = [kv_len; 4];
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

        if actual_br == 1 {
            evaluate_hm_f32_flash_attention_block_hd128_tier::<0>(
                q_f32_ptrs, out_ptrs, actual_br, k_hm_head, v_hm_head, max_t, min_max_t, max_t_arr, scale,
            );
        } else if actual_br == 2 {
            evaluate_hm_f32_flash_attention_block_hd128_tier::<1>(
                q_f32_ptrs, out_ptrs, actual_br, k_hm_head, v_hm_head, max_t, min_max_t, max_t_arr, scale,
            );
        } else {
            evaluate_hm_f32_flash_attention_block_hd128_tier::<2>(
                q_f32_ptrs, out_ptrs, actual_br, k_hm_head, v_hm_head, max_t, min_max_t, max_t_arr, scale,
            );
        }
    }
}
