// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Head-major F16-key / FP32-value flash-attention kernels specialized for head_dim = 128 using AVX2+FMA3+F16C.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use crate::kernels::hsum256_ps;

use super::gqa::AttentionMask;
#[cfg(target_arch = "x86_64")]
use super::head_major_f32::{
    Aligned4x128, Aligned4x32, finalize_o_buf_hd128_avx2, hsum4x8_ps_avx2,
    online_softmax_update_br_bc32_avx2_impl, pv_accum_br4_bc32_hd128_f32_avx2_impl,
};

/// Minimum KV length at which Head-Major F16 key staging engages.
pub const HM_F16_K_MIN_KV_LEN: usize = 1024;

/// Returns `true` when the long-context Head-Major F16-key / FP32-value `head_dim == 128`
/// RoPE + FlashAttention-2 AVX2+FMA3+F16C fast path is supported on the current CPU and attention configuration.
#[inline]
pub fn hm_f16_k_hd128_supported(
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
            && kv_len >= HM_F16_K_MIN_KV_LEN
            && kv_len <= rope_max_seq_len
            && matches!(mask, AttentionMask::Causal | AttentionMask::Bidirectional)
            && crate::kernels::has_avx2()
            && crate::kernels::has_fma()
            && crate::kernels::has_f16c()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (head_dim, rope_head_dim, rope_neox, kv_len, rope_max_seq_len, mask);
        false
    }
}

/// Register-tiled 4-Query x `block_len`-Key (`head_dim = 128`) F16-key `QK^T` microkernel.
///
/// Streams `4Q x 3K` (`12` YMM accumulators + `3` decoded K YMMs + `1` Q YMM = `16 / 16` YMMs, `0` spills)
/// from contiguous Head-Major `k_hm_f16` (`[block_len, 128]` `u16`), converting 8 IEEE-754 halfs per
/// step via `vcvtph2ps`, with `4Q x 2K` and `4Q x 1K` tails into `scores_out[0..4][0..block_len]`.
///
/// # Safety
///
/// Caller guarantees AVX2+FMA+F16C, each `q0..q3` points to `128` `f32` values, `k_hm_ptr` points to
/// `block_len * 128` `u16` values (`block_len <= 32`), and `scores_out` points to `4` `[f32; 32]` rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline(never)]
// SAFETY: Caller guarantees AVX2+FMA+F16C, valid `q0..q3` (`128` f32s), `k_hm_ptr` (`block_len * 128` u16s), and `scores_out` (`4` `[f32; 32]` rows).
pub unsafe fn qkt_dot_4q_bc_hd128_f16_avx2(
    q0: *const f32,
    q1: *const f32,
    q2: *const f32,
    q3: *const f32,
    k_hm_ptr: *const u16,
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

            // Pin 12 accumulators (ymm0..ymm11), 3 decoded K vectors (ymm12..ymm14), and 1 Q vector (ymm15)
            // across all 128 dimensions, reducing each key's 4 query accumulators before returning.
            std::arch::asm!(
                "vcvtph2ps ymm12, xmmword ptr [{kp0}]",
                "vcvtph2ps ymm13, xmmword ptr [{kp1}]",
                "vcvtph2ps ymm14, xmmword ptr [{kp2}]",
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
                "vcvtph2ps ymm12, xmmword ptr [{kp0} + {off}]",
                "vcvtph2ps ymm13, xmmword ptr [{kp1} + {off}]",
                "vcvtph2ps ymm14, xmmword ptr [{kp2} + {off}]",
                "vmovups ymm15, ymmword ptr [{q0} + {off}*2]",
                "vfmadd231ps ymm0, ymm15, ymm12",
                "vfmadd231ps ymm4, ymm15, ymm13",
                "vfmadd231ps ymm8, ymm15, ymm14",
                "vmovups ymm15, ymmword ptr [{q1} + {off}*2]",
                "vfmadd231ps ymm1, ymm15, ymm12",
                "vfmadd231ps ymm5, ymm15, ymm13",
                "vfmadd231ps ymm9, ymm15, ymm14",
                "vmovups ymm15, ymmword ptr [{q2} + {off}*2]",
                "vfmadd231ps ymm2, ymm15, ymm12",
                "vfmadd231ps ymm6, ymm15, ymm13",
                "vfmadd231ps ymm10, ymm15, ymm14",
                "vmovups ymm15, ymmword ptr [{q3} + {off}*2]",
                "vfmadd231ps ymm3, ymm15, ymm12",
                "vfmadd231ps ymm7, ymm15, ymm13",
                "vfmadd231ps ymm11, ymm15, ymm14",
                "add {off}, 16",
                "cmp {off}, 256",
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
                off = inout(reg) 16usize => _,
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

            let k0_0 = _mm256_cvtph_ps(_mm_loadu_si128(kp0 as *const __m128i));
            let k1_0 = _mm256_cvtph_ps(_mm_loadu_si128(kp1 as *const __m128i));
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
                let k0 = _mm256_cvtph_ps(_mm_loadu_si128(kp0.add(i) as *const __m128i));
                let k1 = _mm256_cvtph_ps(_mm_loadu_si128(kp1.add(i) as *const __m128i));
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
            let k_lo = _mm256_cvtph_ps(_mm_loadu_si128(kp0 as *const __m128i));
            let k_hi = _mm256_cvtph_ps(_mm_loadu_si128(kp0.add(8) as *const __m128i));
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
                let k_lo = _mm256_cvtph_ps(_mm_loadu_si128(kp0.add(i) as *const __m128i));
                let k_hi = _mm256_cvtph_ps(_mm_loadu_si128(kp0.add(i + 8) as *const __m128i));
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

/// Register-tiled 2-Query x `block_len`-Key (`head_dim = 128`) F16-key `QK^T` microkernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline(never)]
// SAFETY: Caller guarantees AVX2+FMA+F16C, `q0`/`q1` valid for `128` f32s, `k_hm_ptr` valid for `block_len * 128` u16s, and `scores_out` valid for `2` `[f32; 32]` rows.
unsafe fn qkt_dot_2q_bc_hd128_f16_avx2(
    q0: *const f32,
    q1: *const f32,
    k_hm_ptr: *const u16,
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
            let k0 = _mm256_cvtph_ps(_mm_loadu_si128(kp0 as *const __m128i));
            let mut a0 = _mm256_mul_ps(qv0, k0);
            let mut b0 = _mm256_mul_ps(qv1, k0);
            let k1 = _mm256_cvtph_ps(_mm_loadu_si128(kp1 as *const __m128i));
            let mut a1 = _mm256_mul_ps(qv0, k1);
            let mut b1 = _mm256_mul_ps(qv1, k1);
            let k2 = _mm256_cvtph_ps(_mm_loadu_si128(kp2 as *const __m128i));
            let mut a2 = _mm256_mul_ps(qv0, k2);
            let mut b2 = _mm256_mul_ps(qv1, k2);
            let k3 = _mm256_cvtph_ps(_mm_loadu_si128(kp3 as *const __m128i));
            let mut a3 = _mm256_mul_ps(qv0, k3);
            let mut b3 = _mm256_mul_ps(qv1, k3);

            let mut i = 8usize;
            while i < 128 {
                let qv0 = _mm256_loadu_ps(q0.add(i));
                let qv1 = _mm256_loadu_ps(q1.add(i));
                let k0 = _mm256_cvtph_ps(_mm_loadu_si128(kp0.add(i) as *const __m128i));
                a0 = _mm256_fmadd_ps(qv0, k0, a0);
                b0 = _mm256_fmadd_ps(qv1, k0, b0);
                let k1 = _mm256_cvtph_ps(_mm_loadu_si128(kp1.add(i) as *const __m128i));
                a1 = _mm256_fmadd_ps(qv0, k1, a1);
                b1 = _mm256_fmadd_ps(qv1, k1, b1);
                let k2 = _mm256_cvtph_ps(_mm_loadu_si128(kp2.add(i) as *const __m128i));
                a2 = _mm256_fmadd_ps(qv0, k2, a2);
                b2 = _mm256_fmadd_ps(qv1, k2, b2);
                let k3 = _mm256_cvtph_ps(_mm_loadu_si128(kp3.add(i) as *const __m128i));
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
            let k_lo = _mm256_cvtph_ps(_mm_loadu_si128(kp0 as *const __m128i));
            let k_hi = _mm256_cvtph_ps(_mm_loadu_si128(kp0.add(8) as *const __m128i));
            let mut a0 = _mm256_mul_ps(_mm256_loadu_ps(q0), k_lo);
            let mut a1 = _mm256_mul_ps(_mm256_loadu_ps(q0.add(8)), k_hi);
            let mut b0 = _mm256_mul_ps(_mm256_loadu_ps(q1), k_lo);
            let mut b1 = _mm256_mul_ps(_mm256_loadu_ps(q1.add(8)), k_hi);

            let mut i = 16usize;
            while i < 128 {
                let k_lo = _mm256_cvtph_ps(_mm_loadu_si128(kp0.add(i) as *const __m128i));
                let k_hi = _mm256_cvtph_ps(_mm_loadu_si128(kp0.add(i + 8) as *const __m128i));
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

/// Register-tiled 1-Query x `block_len`-Key (`head_dim = 128`) F16-key `QK^T` microkernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline(never)]
// SAFETY: Caller guarantees AVX2+FMA+F16C, `q0` valid for `128` f32s, `k_hm_ptr` valid for `block_len * 128` u16s, and `scores_out` valid for `1` `[f32; 32]` row.
unsafe fn qkt_dot_1q_bc_hd128_f16_avx2(
    q0: *const f32,
    k_hm_ptr: *const u16,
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
            let mut a0 = _mm256_mul_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128(kp0 as *const __m128i)));
            let mut a1 = _mm256_mul_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128(kp1 as *const __m128i)));
            let mut a2 = _mm256_mul_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128(kp2 as *const __m128i)));
            let mut a3 = _mm256_mul_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128(kp3 as *const __m128i)));

            let mut i = 8usize;
            while i < 128 {
                let qv0 = _mm256_loadu_ps(q0.add(i));
                a0 = _mm256_fmadd_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128(kp0.add(i) as *const __m128i)), a0);
                a1 = _mm256_fmadd_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128(kp1.add(i) as *const __m128i)), a1);
                a2 = _mm256_fmadd_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128(kp2.add(i) as *const __m128i)), a2);
                a3 = _mm256_fmadd_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128(kp3.add(i) as *const __m128i)), a3);
                i += 8;
            }

            let sum4 = _mm_mul_ps(hsum4x8_ps_avx2(a0, a1, a2, a3), v_scale4);
            _mm_storeu_ps(row0.add(j), sum4);
            j += 4;
        }

        while j < block_len {
            let kp0 = k_hm_ptr.add(j * 128);
            let mut a0 = _mm256_mul_ps(_mm256_loadu_ps(q0), _mm256_cvtph_ps(_mm_loadu_si128(kp0 as *const __m128i)));
            let mut a1 = _mm256_mul_ps(
                _mm256_loadu_ps(q0.add(8)),
                _mm256_cvtph_ps(_mm_loadu_si128(kp0.add(8) as *const __m128i)),
            );

            let mut i = 16usize;
            while i < 128 {
                a0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(q0.add(i)),
                    _mm256_cvtph_ps(_mm_loadu_si128(kp0.add(i) as *const __m128i)),
                    a0,
                );
                a1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(q0.add(i + 8)),
                    _mm256_cvtph_ps(_mm_loadu_si128(kp0.add(i + 8) as *const __m128i)),
                    a1,
                );
                i += 16;
            }
            *row0.add(j) = hsum256_ps(_mm256_add_ps(a0, a1)) * scale;
            j += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline(never)]
// SAFETY: Caller guarantees AVX2+FMA+F16C, `BR_TIER <= 2`, `1 <= actual_br <= 4`, and valid padded `q_f32_ptrs`/`out_ptrs`/`k_hm_head`/`v_hm_head`.
unsafe fn evaluate_hm_f16_k_flash_attention_block_hd128_tier<const BR_TIER: u8>(
    q_f32_ptrs: [*const f32; 4],
    out_ptrs: [*mut f32; 4],
    actual_br: usize,
    k_hm_head: *const u16,
    v_hm_head: *const f32,
    max_t: usize,
    min_max_t: usize,
    max_t_arr: [usize; 4],
    scale: f32,
) {
    // SAFETY: Upheld by caller contract (`AVX2+FMA+F16C`, `BR_TIER <= 2`, `1 <= actual_br <= 4`, valid Q/K/V/O pointers).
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
                    qkt_dot_4q_bc_hd128_f16_avx2(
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
                    qkt_dot_2q_bc_hd128_f16_avx2(
                        q_f32_ptrs[0],
                        q_f32_ptrs[1],
                        $kp,
                        $bl,
                        scale,
                        scores_ptr,
                    );
                } else {
                    qkt_dot_1q_bc_hd128_f16_avx2(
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

/// Evaluates FlashAttention-2 over a Head-Major F16-key / FP32-value block for `actual_br <= 4` queries (`head_dim = 128`).
///
/// # Safety
///
/// Caller guarantees AVX2+FMA+F16C, `actual_br <= 4`, valid `q_f32_ptrs[..actual_br]`/`out_ptrs[..actual_br]`
/// for `128` elements, `k_hm_head` valid for `kv_len * 128` `u16`s, and `v_hm_head` valid for `kv_len * 128` `f32`s.
#[cfg(target_arch = "x86_64")]
// SAFETY: Caller guarantees AVX2+FMA+F16C, `actual_br <= 4`, and valid Q/K/V/O pointers.
pub(super) unsafe fn evaluate_hm_f16_k_flash_attention_block_hd128(
    mut q_f32_ptrs: [*const f32; 4],
    out_ptrs: [*mut f32; 4],
    actual_br: usize,
    k_hm_head: *const u16,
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
            evaluate_hm_f16_k_flash_attention_block_hd128_tier::<0>(
                q_f32_ptrs, out_ptrs, actual_br, k_hm_head, v_hm_head, max_t, min_max_t, max_t_arr, scale,
            );
        } else if actual_br == 2 {
            evaluate_hm_f16_k_flash_attention_block_hd128_tier::<1>(
                q_f32_ptrs, out_ptrs, actual_br, k_hm_head, v_hm_head, max_t, min_max_t, max_t_arr, scale,
            );
        } else {
            evaluate_hm_f16_k_flash_attention_block_hd128_tier::<2>(
                q_f32_ptrs, out_ptrs, actual_br, k_hm_head, v_hm_head, max_t, min_max_t, max_t_arr, scale,
            );
        }
    }
}
