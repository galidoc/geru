// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Tiled GQA flash-attention block evaluation across AVX-512, AVX2, and scalar paths.

use crate::kernels::vec_dot_f32;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::dot_simd::{accumulate_value_fma};
#[cfg(target_arch = "x86_64")]
use super::dot_simd::{vec_accumulate_value_1q_1v_avx512, vec_accumulate_value_2q_1v_avx512, vec_accumulate_value_4q_1v_avx2, vec_accumulate_value_4q_1v_avx512, vec_accumulate_value_8q_1v_avx512, vec_dot_f32_1q_1k_avx2, vec_dot_f32_1q_1k_avx512, vec_dot_f32_1q_1k_avx512bf16, vec_dot_f32_2q_1k_avx2, vec_dot_f32_2q_1k_avx512, vec_dot_f32_2q_1k_avx512bf16, vec_dot_f32_4q_1k_avx2, vec_dot_f32_4q_1k_avx512, vec_dot_f32_4q_1k_avx512bf16, vec_dot_f32_8q_1k_avx512, vec_dot_f32_8q_1k_avx512bf16};
#[cfg(target_arch = "x86_64")]
use super::exp_simd::{compute_block_exp_scores_all_allowed_avx2, compute_block_exp_scores_avx2, hsum512_ps, vec_accumulate_add_mul_avx2, vec_scale_inplace_avx2};
use super::gqa::{AttentionMask};
use super::layout::{KvLayout};

#[derive(Clone, Copy)]
pub(super) enum TiledGqaIsa {
    #[cfg(target_arch = "x86_64")]
    Avx512Bf16Pre,
    #[cfg(target_arch = "x86_64")]
    Avx512Bf16,
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    Scalar,
}

impl TiledGqaIsa {
    #[inline]
    pub(super) fn select(head_dim: usize, use_bf16: bool) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let has_avx512 = crate::kernels::has_avx512f()
                && crate::kernels::has_avx512vl()
                && crate::kernels::has_fma()
                && head_dim >= 16;
            let has_avx2 = crate::kernels::has_avx2()
                && crate::kernels::has_fma()
                && head_dim >= 8;
            if use_bf16 && has_avx512 && has_avx2 && crate::kernels::has_avx512bf16() {
                if head_dim <= 256 {
                    return Self::Avx512Bf16Pre;
                } else {
                    return Self::Avx512Bf16;
                }
            }
            if has_avx512 && has_avx2 {
                return Self::Avx512;
            }
            if has_avx2 {
                return Self::Avx2;
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (head_dim, use_bf16);
        Self::Scalar
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
// SAFETY: `scores` is a 32-element f32 array; AVX2 availability is verified by the caller.
unsafe fn block_max_scores_32_avx2(scores: &[f32; 32]) -> f32 {
    // SAFETY: `scores.as_ptr()` is valid for 32 contiguous `f32` loads.
    unsafe {
        let p = scores.as_ptr();
        let v0 = _mm256_loadu_ps(p);
        let v1 = _mm256_loadu_ps(p.add(8));
        let v2 = _mm256_loadu_ps(p.add(16));
        let v3 = _mm256_loadu_ps(p.add(24));
        let m01 = _mm256_max_ps(v0, v1);
        let m23 = _mm256_max_ps(v2, v3);
        let m = _mm256_max_ps(m01, m23);
        let hi = _mm256_extractf128_ps::<1>(m);
        let lo = _mm256_castps256_ps128(m);
        let m128 = _mm_max_ps(lo, hi);
        let shuf = _mm_movehdup_ps(m128);
        let m64 = _mm_max_ps(m128, shuf);
        let shuf2 = _mm_movehl_ps(m64, m64);
        _mm_cvtss_f32(_mm_max_ss(m64, shuf2))
    }
}

#[inline(always)]
fn block_max_scores_32(scores: &[f32; 32], use_avx2: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: `use_avx2` certifies AVX2 support.
        return unsafe { block_max_scores_32_avx2(scores) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx2;
    let mut m0 = f32::NEG_INFINITY;
    let mut m1 = f32::NEG_INFINITY;
    let mut m2 = f32::NEG_INFINITY;
    let mut m3 = f32::NEG_INFINITY;
    for k in 0..8 {
        m0 = m0.max(scores[k * 4]);
        m1 = m1.max(scores[k * 4 + 1]);
        m2 = m2.max(scores[k * 4 + 2]);
        m3 = m3.max(scores[k * 4 + 3]);
    }
    m0.max(m1).max(m2.max(m3))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller guarantees AVX2/FMA support, `v` points to `n` readable `f32` values, and `out0` and `out1` point to `n` non-aliasing mutable `f32` values.
unsafe fn vec_accumulate_value_2q_1v_avx2(
    out0: *mut f32,
    out1: *mut f32,
    v: *const f32,
    n: usize,
    p0: f32,
    p1: f32,
) {
    // SAFETY: Caller guarantees AVX2/FMA and valid `out0`/`out1`/`v` pointers for `n` floats.
    unsafe {
    let p0_vec = _mm256_set1_ps(p0);
    let p1_vec = _mm256_set1_ps(p1);

    let mut i = 0;
    while i + 8 <= n {
        let v_vec = _mm256_loadu_ps(v.add(i));

        let o0 = _mm256_loadu_ps(out0.add(i));
        _mm256_storeu_ps(out0.add(i), _mm256_fmadd_ps(p0_vec, v_vec, o0));

        let o1 = _mm256_loadu_ps(out1.add(i));
        _mm256_storeu_ps(out1.add(i), _mm256_fmadd_ps(p1_vec, v_vec, o1));

        i += 8;
    }
    while i < n {
        let val = *v.add(i);
        *out0.add(i) += p0 * val;
        *out1.add(i) += p1 * val;
        i += 1;
    }
}}

#[allow(dead_code)]
#[inline]
// SAFETY: FMA value-accumulation dispatcher; caller guarantees `actual_br <= out_ptrs.len().min(p_vals.len())`, `v_ptr` (or `v_cache[v_offset..]`) covers `head_dim` readable `f32` values, and `out_ptrs[..actual_br]` point to `head_dim` non-aliasing mutable `f32` values.
unsafe fn dispatch_accumulate_values(
    out_ptrs: &[*mut f32],
    v_ptr: *const f32,
    v_cache: &[f32],
    v_offset: usize,
    head_dim: usize,
    p_vals: &[f32],
    actual_br: usize,
) {
    // SAFETY: Caller guarantees CPU features and valid `out_ptrs[..actual_br]`/`v_ptr` pointers for `head_dim` floats.
    unsafe {
    #[cfg(not(target_arch = "x86_64"))]
    let _ = v_ptr;
    #[cfg(target_arch = "x86_64")]
    {
        if crate::kernels::has_avx512f() && crate::kernels::has_avx512vl() && crate::kernels::has_fma() && head_dim >= 16 {
            if actual_br == 8 {
                let any_active = p_vals[..8].iter().any(|&p| p > 0.0);
                if any_active {
                    let mut p_arr = [0.0f32; 8];
                    p_arr.copy_from_slice(&p_vals[..8]);
                    let mut o_arr = [std::ptr::null_mut(); 8];
                    o_arr.copy_from_slice(&out_ptrs[..8]);
                    vec_accumulate_value_8q_1v_avx512(o_arr, v_ptr, head_dim, p_arr);
                }
                return;
            } else if actual_br == 7 {
                let (p0, p1, p2, p3) = (p_vals[0], p_vals[1], p_vals[2], p_vals[3]);
                if p0 > 0.0 || p1 > 0.0 || p2 > 0.0 || p3 > 0.0 {
                    vec_accumulate_value_4q_1v_avx512(
                        out_ptrs[0], out_ptrs[1], out_ptrs[2], out_ptrs[3],
                        v_ptr, head_dim, p0, p1, p2, p3,
                    );
                }
                let (p4, p5) = (p_vals[4], p_vals[5]);
                if p4 > 0.0 || p5 > 0.0 {
                    vec_accumulate_value_2q_1v_avx512(
                        out_ptrs[4], out_ptrs[5],
                        v_ptr, head_dim, p4, p5,
                    );
                }
                let p6 = p_vals[6];
                if p6 > 0.0 {
                    vec_accumulate_value_1q_1v_avx512(out_ptrs[6], v_ptr, head_dim, p6);
                }
                return;
            } else if actual_br == 6 {
                let (p0, p1, p2, p3) = (p_vals[0], p_vals[1], p_vals[2], p_vals[3]);
                if p0 > 0.0 || p1 > 0.0 || p2 > 0.0 || p3 > 0.0 {
                    vec_accumulate_value_4q_1v_avx512(
                        out_ptrs[0], out_ptrs[1], out_ptrs[2], out_ptrs[3],
                        v_ptr, head_dim, p0, p1, p2, p3,
                    );
                }
                let (p4, p5) = (p_vals[4], p_vals[5]);
                if p4 > 0.0 || p5 > 0.0 {
                    vec_accumulate_value_2q_1v_avx512(
                        out_ptrs[4], out_ptrs[5],
                        v_ptr, head_dim, p4, p5,
                    );
                }
                return;
            } else if actual_br == 5 {
                let (p0, p1, p2, p3) = (p_vals[0], p_vals[1], p_vals[2], p_vals[3]);
                if p0 > 0.0 || p1 > 0.0 || p2 > 0.0 || p3 > 0.0 {
                    vec_accumulate_value_4q_1v_avx512(
                        out_ptrs[0], out_ptrs[1], out_ptrs[2], out_ptrs[3],
                        v_ptr, head_dim, p0, p1, p2, p3,
                    );
                }
                let p4 = p_vals[4];
                if p4 > 0.0 {
                    vec_accumulate_value_1q_1v_avx512(out_ptrs[4], v_ptr, head_dim, p4);
                }
                return;
            } else if actual_br == 4 {
                let p0 = p_vals[0];
                let p1 = p_vals[1];
                let p2 = p_vals[2];
                let p3 = p_vals[3];
                if p0 > 0.0 || p1 > 0.0 || p2 > 0.0 || p3 > 0.0 {
                    vec_accumulate_value_4q_1v_avx512(
                        out_ptrs[0], out_ptrs[1], out_ptrs[2], out_ptrs[3],
                        v_ptr, head_dim, p0, p1, p2, p3,
                    );
                }
                return;
            } else if actual_br == 3 {
                let (p0, p1) = (p_vals[0], p_vals[1]);
                if p0 > 0.0 || p1 > 0.0 {
                    vec_accumulate_value_2q_1v_avx512(
                        out_ptrs[0], out_ptrs[1],
                        v_ptr, head_dim, p0, p1,
                    );
                }
                let p2 = p_vals[2];
                if p2 > 0.0 {
                    vec_accumulate_value_1q_1v_avx512(out_ptrs[2], v_ptr, head_dim, p2);
                }
                return;
            } else if actual_br == 2 {
                let p0 = p_vals[0];
                let p1 = p_vals[1];
                if p0 > 0.0 || p1 > 0.0 {
                    vec_accumulate_value_2q_1v_avx512(
                        out_ptrs[0], out_ptrs[1],
                        v_ptr, head_dim, p0, p1,
                    );
                }
                return;
            } else if actual_br == 1 {
                let p0 = p_vals[0];
                if p0 > 0.0 {
                    vec_accumulate_value_1q_1v_avx512(out_ptrs[0], v_ptr, head_dim, p0);
                }
                return;
            }
        }

        if crate::kernels::has_avx2() && crate::kernels::has_fma() && head_dim >= 8 {
            if actual_br == 8 {
                let p0 = p_vals[0];
                let p1 = p_vals[1];
                let p2 = p_vals[2];
                let p3 = p_vals[3];
                if p0 > 0.0 || p1 > 0.0 || p2 > 0.0 || p3 > 0.0 {
                    vec_accumulate_value_4q_1v_avx2(
                        out_ptrs[0], out_ptrs[1], out_ptrs[2], out_ptrs[3],
                        v_ptr, head_dim, p0, p1, p2, p3,
                    );
                }
                let p4 = p_vals[4];
                let p5 = p_vals[5];
                let p6 = p_vals[6];
                let p7 = p_vals[7];
                if p4 > 0.0 || p5 > 0.0 || p6 > 0.0 || p7 > 0.0 {
                    vec_accumulate_value_4q_1v_avx2(
                        out_ptrs[4], out_ptrs[5], out_ptrs[6], out_ptrs[7],
                        v_ptr, head_dim, p4, p5, p6, p7,
                    );
                }
                return;
            } else if actual_br == 4 {
                let p0 = p_vals[0];
                let p1 = p_vals[1];
                let p2 = p_vals[2];
                let p3 = p_vals[3];
                if p0 > 0.0 || p1 > 0.0 || p2 > 0.0 || p3 > 0.0 {
                    vec_accumulate_value_4q_1v_avx2(
                        out_ptrs[0], out_ptrs[1], out_ptrs[2], out_ptrs[3],
                        v_ptr, head_dim, p0, p1, p2, p3,
                    );
                }
                return;
            } else if actual_br == 2 {
                let p0 = p_vals[0];
                let p1 = p_vals[1];
                if p0 > 0.0 || p1 > 0.0 {
                    vec_accumulate_value_2q_1v_avx2(
                        out_ptrs[0], out_ptrs[1],
                        v_ptr, head_dim, p0, p1,
                    );
                }
                return;
            } else if actual_br == 6 {
                let p0 = p_vals[0];
                let p1 = p_vals[1];
                let p2 = p_vals[2];
                let p3 = p_vals[3];
                if p0 > 0.0 || p1 > 0.0 || p2 > 0.0 || p3 > 0.0 {
                    vec_accumulate_value_4q_1v_avx2(
                        out_ptrs[0], out_ptrs[1], out_ptrs[2], out_ptrs[3],
                        v_ptr, head_dim, p0, p1, p2, p3,
                    );
                }
                let p4 = p_vals[4];
                let p5 = p_vals[5];
                if p4 > 0.0 || p5 > 0.0 {
                    vec_accumulate_value_2q_1v_avx2(
                        out_ptrs[4], out_ptrs[5],
                        v_ptr, head_dim, p4, p5,
                    );
                }
                return;
            }
        }
    }

    let v_head = &v_cache[v_offset..v_offset + head_dim];
    for i in 0..actual_br {
        let p = p_vals[i];
        if p > 0.0 {
            let out_head = std::slice::from_raw_parts_mut(out_ptrs[i], head_dim);
            accumulate_value_fma(out_head, v_head, p);
        }
    }
}}

/// Converts `actual_br <= 8` query rows from `f32` into packed BF16 scratch buffers (`head_dim <= 256`).
///
/// # Safety
///
/// Caller guarantees AVX-512F/VL/BF16, `actual_br <= q_ptrs.len().min(8)`, `head_dim <= 256`, and each `q_ptrs[..actual_br]` valid for `head_dim` floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bf16")]
unsafe fn preconvert_q_bf16_avx512(
    q_ptrs: &[*const f32],
    actual_br: usize,
    head_dim: usize,
    q_bf16_buf: &mut [[u16; 256]; 8],
) {
    // SAFETY: `head_dim <= 256` fits inside `[u16; 256]` and all `q_ptrs[..actual_br]` are valid for `head_dim` floats.
    unsafe {
    let zero = _mm512_setzero_ps();
    for m in 0..actual_br {
        let q = q_ptrs[m];
        let dst = q_bf16_buf[m].as_mut_ptr();
        let mut i = 0;
        while i + 32 <= head_dim {
            let q_lo = _mm512_loadu_ps(q.add(i));
            let q_hi = _mm512_loadu_ps(q.add(i + 16));
            let q_bf16 = _mm512_cvtne2ps_pbh(q_hi, q_lo);
            _mm512_storeu_si512(dst.add(i) as *mut __m512i, std::mem::transmute::<__m512bh, __m512i>(q_bf16));
            i += 32;
        }
        while i + 16 <= head_dim {
            let q_lo = _mm512_loadu_ps(q.add(i));
            let q_bf16 = _mm512_cvtne2ps_pbh(zero, q_lo);
            _mm512_storeu_si512(dst.add(i) as *mut __m512i, std::mem::transmute::<__m512bh, __m512i>(q_bf16));
            i += 16;
        }
    }
}}

/// Computes `Q * K^T * scale` for `actual_br <= 8` preconverted BF16 queries against one `f32` key vector.
///
/// # Safety
///
/// Caller guarantees AVX-512F/VL/BF16, `actual_br <= 8`, `n <= 256`, and valid `q_ptrs`/`k` pointers for `n` floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bf16")]
unsafe fn compute_preconverted_q_bf16_1k_scores_avx512(
    q_bf16_buf: &[[u16; 256]; 8],
    q_ptrs: &[*const f32],
    actual_br: usize,
    k: *const f32,
    n: usize,
    scale: f32,
    out_scores: &mut [f32],
) {
    // SAFETY: Upheld by caller (`AVX-512BF16`, `n <= 256`, and valid `q_ptrs`/`k` for `n` floats).
    unsafe {
    let zero = _mm512_setzero_ps();
    if actual_br == 8 {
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
            sum0 = _mm512_dpbf16_ps(sum0, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[0].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum1 = _mm512_dpbf16_ps(sum1, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[1].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum2 = _mm512_dpbf16_ps(sum2, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[2].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum3 = _mm512_dpbf16_ps(sum3, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[3].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum4 = _mm512_dpbf16_ps(sum4, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[4].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum5 = _mm512_dpbf16_ps(sum5, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[5].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum6 = _mm512_dpbf16_ps(sum6, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[6].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum7 = _mm512_dpbf16_ps(sum7, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[7].as_ptr().add(i) as *const __m512i)), k_bf16);
            i += 32;
        }
        while i + 16 <= n {
            let k_lo = _mm512_loadu_ps(k.add(i));
            let k_bf16 = _mm512_cvtne2ps_pbh(zero, k_lo);
            sum0 = _mm512_dpbf16_ps(sum0, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[0].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum1 = _mm512_dpbf16_ps(sum1, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[1].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum2 = _mm512_dpbf16_ps(sum2, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[2].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum3 = _mm512_dpbf16_ps(sum3, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[3].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum4 = _mm512_dpbf16_ps(sum4, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[4].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum5 = _mm512_dpbf16_ps(sum5, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[5].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum6 = _mm512_dpbf16_ps(sum6, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[6].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum7 = _mm512_dpbf16_ps(sum7, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[7].as_ptr().add(i) as *const __m512i)), k_bf16);
            i += 16;
        }
        let mut s = [
            hsum512_ps(sum0),
            hsum512_ps(sum1),
            hsum512_ps(sum2),
            hsum512_ps(sum3),
            hsum512_ps(sum4),
            hsum512_ps(sum5),
            hsum512_ps(sum6),
            hsum512_ps(sum7),
        ];
        while i < n {
            let kv = *k.add(i);
            for m in 0..8 {
                s[m] += *q_ptrs[m].add(i) * kv;
            }
            i += 1;
        }
        for m in 0..8 {
            out_scores[m] = s[m] * scale;
        }
        return;
    }

    if actual_br == 4 {
        let mut sum0 = _mm512_setzero_ps();
        let mut sum1 = _mm512_setzero_ps();
        let mut sum2 = _mm512_setzero_ps();
        let mut sum3 = _mm512_setzero_ps();
        let mut i = 0;
        while i + 32 <= n {
            let k_lo = _mm512_loadu_ps(k.add(i));
            let k_hi = _mm512_loadu_ps(k.add(i + 16));
            let k_bf16 = _mm512_cvtne2ps_pbh(k_hi, k_lo);
            sum0 = _mm512_dpbf16_ps(sum0, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[0].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum1 = _mm512_dpbf16_ps(sum1, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[1].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum2 = _mm512_dpbf16_ps(sum2, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[2].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum3 = _mm512_dpbf16_ps(sum3, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[3].as_ptr().add(i) as *const __m512i)), k_bf16);
            i += 32;
        }
        while i + 16 <= n {
            let k_lo = _mm512_loadu_ps(k.add(i));
            let k_bf16 = _mm512_cvtne2ps_pbh(zero, k_lo);
            sum0 = _mm512_dpbf16_ps(sum0, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[0].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum1 = _mm512_dpbf16_ps(sum1, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[1].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum2 = _mm512_dpbf16_ps(sum2, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[2].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum3 = _mm512_dpbf16_ps(sum3, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[3].as_ptr().add(i) as *const __m512i)), k_bf16);
            i += 16;
        }
        let mut s = [
            hsum512_ps(sum0),
            hsum512_ps(sum1),
            hsum512_ps(sum2),
            hsum512_ps(sum3),
        ];
        while i < n {
            let kv = *k.add(i);
            for m in 0..4 {
                s[m] += *q_ptrs[m].add(i) * kv;
            }
            i += 1;
        }
        for m in 0..4 {
            out_scores[m] = s[m] * scale;
        }
        return;
    }

    if actual_br == 6 {
        let mut sum0 = _mm512_setzero_ps();
        let mut sum1 = _mm512_setzero_ps();
        let mut sum2 = _mm512_setzero_ps();
        let mut sum3 = _mm512_setzero_ps();
        let mut sum4 = _mm512_setzero_ps();
        let mut sum5 = _mm512_setzero_ps();
        let mut i = 0;
        while i + 32 <= n {
            let k_lo = _mm512_loadu_ps(k.add(i));
            let k_hi = _mm512_loadu_ps(k.add(i + 16));
            let k_bf16 = _mm512_cvtne2ps_pbh(k_hi, k_lo);
            sum0 = _mm512_dpbf16_ps(sum0, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[0].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum1 = _mm512_dpbf16_ps(sum1, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[1].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum2 = _mm512_dpbf16_ps(sum2, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[2].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum3 = _mm512_dpbf16_ps(sum3, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[3].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum4 = _mm512_dpbf16_ps(sum4, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[4].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum5 = _mm512_dpbf16_ps(sum5, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[5].as_ptr().add(i) as *const __m512i)), k_bf16);
            i += 32;
        }
        while i + 16 <= n {
            let k_lo = _mm512_loadu_ps(k.add(i));
            let k_bf16 = _mm512_cvtne2ps_pbh(zero, k_lo);
            sum0 = _mm512_dpbf16_ps(sum0, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[0].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum1 = _mm512_dpbf16_ps(sum1, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[1].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum2 = _mm512_dpbf16_ps(sum2, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[2].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum3 = _mm512_dpbf16_ps(sum3, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[3].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum4 = _mm512_dpbf16_ps(sum4, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[4].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum5 = _mm512_dpbf16_ps(sum5, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[5].as_ptr().add(i) as *const __m512i)), k_bf16);
            i += 16;
        }
        let mut s = [
            hsum512_ps(sum0),
            hsum512_ps(sum1),
            hsum512_ps(sum2),
            hsum512_ps(sum3),
            hsum512_ps(sum4),
            hsum512_ps(sum5),
        ];
        while i < n {
            let kv = *k.add(i);
            for m in 0..6 {
                s[m] += *q_ptrs[m].add(i) * kv;
            }
            i += 1;
        }
        for m in 0..6 {
            out_scores[m] = s[m] * scale;
        }
        return;
    }

    if actual_br == 2 {
        let mut sum0 = _mm512_setzero_ps();
        let mut sum1 = _mm512_setzero_ps();
        let mut i = 0;
        while i + 32 <= n {
            let k_lo = _mm512_loadu_ps(k.add(i));
            let k_hi = _mm512_loadu_ps(k.add(i + 16));
            let k_bf16 = _mm512_cvtne2ps_pbh(k_hi, k_lo);
            sum0 = _mm512_dpbf16_ps(sum0, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[0].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum1 = _mm512_dpbf16_ps(sum1, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[1].as_ptr().add(i) as *const __m512i)), k_bf16);
            i += 32;
        }
        while i + 16 <= n {
            let k_lo = _mm512_loadu_ps(k.add(i));
            let k_bf16 = _mm512_cvtne2ps_pbh(zero, k_lo);
            sum0 = _mm512_dpbf16_ps(sum0, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[0].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum1 = _mm512_dpbf16_ps(sum1, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[1].as_ptr().add(i) as *const __m512i)), k_bf16);
            i += 16;
        }
        let mut s = [
            hsum512_ps(sum0),
            hsum512_ps(sum1),
        ];
        while i < n {
            let kv = *k.add(i);
            s[0] += *q_ptrs[0].add(i) * kv;
            s[1] += *q_ptrs[1].add(i) * kv;
            i += 1;
        }
        out_scores[0] = s[0] * scale;
        out_scores[1] = s[1] * scale;
        return;
    }

    for m in 0..actual_br {
        let mut sum = _mm512_setzero_ps();
        let mut i = 0;
        while i + 32 <= n {
            let k_lo = _mm512_loadu_ps(k.add(i));
            let k_hi = _mm512_loadu_ps(k.add(i + 16));
            let k_bf16 = _mm512_cvtne2ps_pbh(k_hi, k_lo);
            sum = _mm512_dpbf16_ps(sum, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[m].as_ptr().add(i) as *const __m512i)), k_bf16);
            i += 32;
        }
        while i + 16 <= n {
            let k_lo = _mm512_loadu_ps(k.add(i));
            let k_bf16 = _mm512_cvtne2ps_pbh(zero, k_lo);
            sum = _mm512_dpbf16_ps(sum, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[m].as_ptr().add(i) as *const __m512i)), k_bf16);
            i += 16;
        }
        let mut s = hsum512_ps(sum);
        while i < n {
            s += *q_ptrs[m].add(i) * *k.add(i);
            i += 1;
        }
        out_scores[m] = s * scale;
    }
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bf16")]
#[inline]
// SAFETY: caller ensures AVX-512F/VL/BF16, `1 <= BR <= 8`, and valid `q_bf16_buf`/`q_ptrs`/`k` for `n` floats.
unsafe fn score_1k_avx512bf16_pre_br<const BR: usize>(
    q_bf16_buf: &[[u16; 256]; 8],
    q_ptrs: &[*const f32; 8],
    k: *const f32,
    n: usize,
    scale: f32,
    out_scores: &mut [f32; 8],
) {
    // SAFETY: Caller guarantees AVX-512F/VL/BF16, `1 <= BR <= 8`, and valid `q_bf16_buf`/`q_ptrs`/`k` for `n` floats.
    unsafe {
    if BR == 8 {
        let mut sum0 = _mm512_setzero_ps();
        let mut sum1 = _mm512_setzero_ps();
        let mut sum2 = _mm512_setzero_ps();
        let mut sum3 = _mm512_setzero_ps();
        let mut sum4 = _mm512_setzero_ps();
        let mut sum5 = _mm512_setzero_ps();
        let mut sum6 = _mm512_setzero_ps();
        let mut sum7 = _mm512_setzero_ps();
        let zero = _mm512_setzero_ps();
        let mut i = 0;
        while i + 32 <= n {
            let k_lo = _mm512_loadu_ps(k.add(i));
            let k_hi = _mm512_loadu_ps(k.add(i + 16));
            let k_bf16 = _mm512_cvtne2ps_pbh(k_hi, k_lo);
            sum0 = _mm512_dpbf16_ps(sum0, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[0].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum1 = _mm512_dpbf16_ps(sum1, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[1].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum2 = _mm512_dpbf16_ps(sum2, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[2].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum3 = _mm512_dpbf16_ps(sum3, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[3].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum4 = _mm512_dpbf16_ps(sum4, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[4].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum5 = _mm512_dpbf16_ps(sum5, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[5].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum6 = _mm512_dpbf16_ps(sum6, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[6].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum7 = _mm512_dpbf16_ps(sum7, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[7].as_ptr().add(i) as *const __m512i)), k_bf16);
            i += 32;
        }
        while i + 16 <= n {
            let k_lo = _mm512_loadu_ps(k.add(i));
            let k_bf16 = _mm512_cvtne2ps_pbh(zero, k_lo);
            sum0 = _mm512_dpbf16_ps(sum0, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[0].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum1 = _mm512_dpbf16_ps(sum1, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[1].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum2 = _mm512_dpbf16_ps(sum2, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[2].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum3 = _mm512_dpbf16_ps(sum3, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[3].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum4 = _mm512_dpbf16_ps(sum4, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[4].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum5 = _mm512_dpbf16_ps(sum5, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[5].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum6 = _mm512_dpbf16_ps(sum6, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[6].as_ptr().add(i) as *const __m512i)), k_bf16);
            sum7 = _mm512_dpbf16_ps(sum7, std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(q_bf16_buf[7].as_ptr().add(i) as *const __m512i)), k_bf16);
            i += 16;
        }
        let mut s = [
            hsum512_ps(sum0), hsum512_ps(sum1), hsum512_ps(sum2), hsum512_ps(sum3),
            hsum512_ps(sum4), hsum512_ps(sum5), hsum512_ps(sum6), hsum512_ps(sum7),
        ];
        while i < n {
            let kv = *k.add(i);
            for m in 0..8 {
                s[m] += *q_ptrs[m].add(i) * kv;
            }
            i += 1;
        }
        for m in 0..8 {
            out_scores[m] = s[m] * scale;
        }
    } else {
        compute_preconverted_q_bf16_1k_scores_avx512(q_bf16_buf, q_ptrs, BR, k, n, scale, &mut out_scores[..BR]);
    }
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bf16")]
#[inline]
// SAFETY: caller ensures AVX-512F/VL/BF16, `1 <= BR <= 8`, and valid `q_ptrs`/`k` for `n` floats.
unsafe fn score_1k_avx512bf16_br<const BR: usize>(
    q_ptrs: &[*const f32; 8],
    k: *const f32,
    n: usize,
    scale: f32,
    out_scores: &mut [f32; 8],
) {
    // SAFETY: Caller guarantees AVX-512F/VL/BF16, `1 <= BR <= 8`, and valid `q_ptrs`/`k` for `n` floats.
    unsafe {
    match BR {
        8 => {
            let dots = vec_dot_f32_8q_1k_avx512bf16(*q_ptrs, k, n, scale);
            out_scores[..8].copy_from_slice(&dots);
        }
        7 => {
            let dots0 = vec_dot_f32_4q_1k_avx512bf16(q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3], k, n, scale);
            let dots1 = vec_dot_f32_2q_1k_avx512bf16(q_ptrs[4], q_ptrs[5], k, n, scale);
            let dot2 = vec_dot_f32_1q_1k_avx512bf16(q_ptrs[6], k, n, scale);
            out_scores[..4].copy_from_slice(&dots0);
            out_scores[4..6].copy_from_slice(&dots1);
            out_scores[6] = dot2;
        }
        6 => {
            let dots0 = vec_dot_f32_4q_1k_avx512bf16(q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3], k, n, scale);
            let dots1 = vec_dot_f32_2q_1k_avx512bf16(q_ptrs[4], q_ptrs[5], k, n, scale);
            out_scores[..4].copy_from_slice(&dots0);
            out_scores[4..6].copy_from_slice(&dots1);
        }
        5 => {
            let dots0 = vec_dot_f32_4q_1k_avx512bf16(q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3], k, n, scale);
            let dot1 = vec_dot_f32_1q_1k_avx512bf16(q_ptrs[4], k, n, scale);
            out_scores[..4].copy_from_slice(&dots0);
            out_scores[4] = dot1;
        }
        4 => {
            let dots = vec_dot_f32_4q_1k_avx512bf16(q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3], k, n, scale);
            out_scores[..4].copy_from_slice(&dots);
        }
        3 => {
            let dots0 = vec_dot_f32_2q_1k_avx512bf16(q_ptrs[0], q_ptrs[1], k, n, scale);
            let dot1 = vec_dot_f32_1q_1k_avx512bf16(q_ptrs[2], k, n, scale);
            out_scores[..2].copy_from_slice(&dots0);
            out_scores[2] = dot1;
        }
        2 => {
            let dots = vec_dot_f32_2q_1k_avx512bf16(q_ptrs[0], q_ptrs[1], k, n, scale);
            out_scores[..2].copy_from_slice(&dots);
        }
        _ => {
            out_scores[0] = vec_dot_f32_1q_1k_avx512bf16(q_ptrs[0], k, n, scale);
        }
    }
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,fma")]
#[inline]
// SAFETY: caller ensures AVX-512F/VL+FMA, `1 <= BR <= 8`, and valid `q_ptrs`/`k` for `n` floats.
unsafe fn score_1k_avx512_br<const BR: usize>(
    q_ptrs: &[*const f32; 8],
    k: *const f32,
    n: usize,
    scale: f32,
    out_scores: &mut [f32; 8],
) {
    // SAFETY: Caller guarantees AVX-512F/VL/FMA, `1 <= BR <= 8`, and valid `q_ptrs`/`k` for `n` floats.
    unsafe {
    match BR {
        8 => {
            let dots = vec_dot_f32_8q_1k_avx512(*q_ptrs, k, n, scale);
            out_scores[..8].copy_from_slice(&dots);
        }
        7 => {
            let dots0 = vec_dot_f32_4q_1k_avx512(q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3], k, n, scale);
            let dots1 = vec_dot_f32_2q_1k_avx512(q_ptrs[4], q_ptrs[5], k, n, scale);
            let dot2 = vec_dot_f32_1q_1k_avx512(q_ptrs[6], k, n, scale);
            out_scores[..4].copy_from_slice(&dots0);
            out_scores[4..6].copy_from_slice(&dots1);
            out_scores[6] = dot2;
        }
        6 => {
            let dots0 = vec_dot_f32_4q_1k_avx512(q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3], k, n, scale);
            let dots1 = vec_dot_f32_2q_1k_avx512(q_ptrs[4], q_ptrs[5], k, n, scale);
            out_scores[..4].copy_from_slice(&dots0);
            out_scores[4..6].copy_from_slice(&dots1);
        }
        5 => {
            let dots0 = vec_dot_f32_4q_1k_avx512(q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3], k, n, scale);
            let dot1 = vec_dot_f32_1q_1k_avx512(q_ptrs[4], k, n, scale);
            out_scores[..4].copy_from_slice(&dots0);
            out_scores[4] = dot1;
        }
        4 => {
            let dots = vec_dot_f32_4q_1k_avx512(q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3], k, n, scale);
            out_scores[..4].copy_from_slice(&dots);
        }
        3 => {
            let dots0 = vec_dot_f32_2q_1k_avx512(q_ptrs[0], q_ptrs[1], k, n, scale);
            let dot1 = vec_dot_f32_1q_1k_avx512(q_ptrs[2], k, n, scale);
            out_scores[..2].copy_from_slice(&dots0);
            out_scores[2] = dot1;
        }
        2 => {
            let dots = vec_dot_f32_2q_1k_avx512(q_ptrs[0], q_ptrs[1], k, n, scale);
            out_scores[..2].copy_from_slice(&dots);
        }
        _ => {
            out_scores[0] = vec_dot_f32_1q_1k_avx512(q_ptrs[0], k, n, scale);
        }
    }
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
// SAFETY: caller ensures AVX2+FMA, `1 <= BR <= 8`, and valid `q_ptrs`/`k` for `n` floats.
unsafe fn score_1k_avx2_br<const BR: usize>(
    q_ptrs: &[*const f32; 8],
    k: *const f32,
    n: usize,
    scale: f32,
    out_scores: &mut [f32; 8],
) {
    // SAFETY: Caller guarantees AVX2/FMA, `1 <= BR <= 8`, and valid `q_ptrs`/`k` for `n` floats.
    unsafe {
    match BR {
        8 => {
            let dots0 = vec_dot_f32_4q_1k_avx2(q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3], k, n, scale);
            let dots1 = vec_dot_f32_4q_1k_avx2(q_ptrs[4], q_ptrs[5], q_ptrs[6], q_ptrs[7], k, n, scale);
            out_scores[..4].copy_from_slice(&dots0);
            out_scores[4..8].copy_from_slice(&dots1);
        }
        7 => {
            let dots0 = vec_dot_f32_4q_1k_avx2(q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3], k, n, scale);
            let dots1 = vec_dot_f32_2q_1k_avx2(q_ptrs[4], q_ptrs[5], k, n, scale);
            let dot2 = vec_dot_f32_1q_1k_avx2(q_ptrs[6], k, n, scale);
            out_scores[..4].copy_from_slice(&dots0);
            out_scores[4..6].copy_from_slice(&dots1);
            out_scores[6] = dot2;
        }
        6 => {
            let dots0 = vec_dot_f32_4q_1k_avx2(q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3], k, n, scale);
            let dots1 = vec_dot_f32_2q_1k_avx2(q_ptrs[4], q_ptrs[5], k, n, scale);
            out_scores[..4].copy_from_slice(&dots0);
            out_scores[4..6].copy_from_slice(&dots1);
        }
        5 => {
            let dots0 = vec_dot_f32_4q_1k_avx2(q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3], k, n, scale);
            let dot1 = vec_dot_f32_1q_1k_avx2(q_ptrs[4], k, n, scale);
            out_scores[..4].copy_from_slice(&dots0);
            out_scores[4] = dot1;
        }
        4 => {
            let dots = vec_dot_f32_4q_1k_avx2(q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3], k, n, scale);
            out_scores[..4].copy_from_slice(&dots);
        }
        3 => {
            let dots = vec_dot_f32_2q_1k_avx2(q_ptrs[0], q_ptrs[1], k, n, scale);
            let dot2 = vec_dot_f32_1q_1k_avx2(q_ptrs[2], k, n, scale);
            out_scores[0] = dots[0];
            out_scores[1] = dots[1];
            out_scores[2] = dot2;
        }
        2 => {
            let dots = vec_dot_f32_2q_1k_avx2(q_ptrs[0], q_ptrs[1], k, n, scale);
            out_scores[0] = dots[0];
            out_scores[1] = dots[1];
        }
        _ => {
            out_scores[0] = vec_dot_f32_1q_1k_avx2(q_ptrs[0], k, n, scale);
        }
    }
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,fma")]
#[inline]
// SAFETY: caller ensures AVX-512F/VL+FMA and valid `out_ptrs`/`v_ptr` for `n` floats.
unsafe fn accum_1v_avx512_dyn(
    out_ptrs: &[*mut f32; 8],
    v_ptr: *const f32,
    n: usize,
    p_vals: &[f32; 8],
    actual_br: usize,
) {
    // SAFETY: Caller guarantees AVX-512F/VL/FMA and valid `out_ptrs`/`v_ptr` for `n` floats.
    unsafe {
    match actual_br {
        8 => accum_1v_avx512_br::<8>(out_ptrs, v_ptr, n, p_vals),
        7 => accum_1v_avx512_br::<7>(out_ptrs, v_ptr, n, p_vals),
        6 => accum_1v_avx512_br::<6>(out_ptrs, v_ptr, n, p_vals),
        5 => accum_1v_avx512_br::<5>(out_ptrs, v_ptr, n, p_vals),
        4 => accum_1v_avx512_br::<4>(out_ptrs, v_ptr, n, p_vals),
        3 => accum_1v_avx512_br::<3>(out_ptrs, v_ptr, n, p_vals),
        2 => accum_1v_avx512_br::<2>(out_ptrs, v_ptr, n, p_vals),
        1 => accum_1v_avx512_br::<1>(out_ptrs, v_ptr, n, p_vals),
        _ => {}
    }
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,fma")]
#[inline]
// SAFETY: caller ensures AVX-512F/VL+FMA, `1 <= BR <= 8`, and valid `out_ptrs`/`v_ptr` for `n` floats.
unsafe fn accum_1v_avx512_br<const BR: usize>(
    out_ptrs: &[*mut f32; 8],
    v_ptr: *const f32,
    n: usize,
    p_vals: &[f32; 8],
) {
    // SAFETY: Caller guarantees AVX-512F/VL/FMA, `1 <= BR <= 8`, and valid `out_ptrs`/`v_ptr` for `n` floats.
    unsafe {
    match BR {
        8 => {
            if p_vals[0] > 0.0 || p_vals[1] > 0.0 || p_vals[2] > 0.0 || p_vals[3] > 0.0
                || p_vals[4] > 0.0 || p_vals[5] > 0.0 || p_vals[6] > 0.0 || p_vals[7] > 0.0
            {
                vec_accumulate_value_8q_1v_avx512(*out_ptrs, v_ptr, n, *p_vals);
            }
        }
        7 => {
            let (p0, p1, p2, p3) = (p_vals[0], p_vals[1], p_vals[2], p_vals[3]);
            if p0 > 0.0 || p1 > 0.0 || p2 > 0.0 || p3 > 0.0 {
                vec_accumulate_value_4q_1v_avx512(out_ptrs[0], out_ptrs[1], out_ptrs[2], out_ptrs[3], v_ptr, n, p0, p1, p2, p3);
            }
            let (p4, p5) = (p_vals[4], p_vals[5]);
            if p4 > 0.0 || p5 > 0.0 {
                vec_accumulate_value_2q_1v_avx512(out_ptrs[4], out_ptrs[5], v_ptr, n, p4, p5);
            }
            if p_vals[6] > 0.0 {
                vec_accumulate_value_1q_1v_avx512(out_ptrs[6], v_ptr, n, p_vals[6]);
            }
        }
        6 => {
            let (p0, p1, p2, p3) = (p_vals[0], p_vals[1], p_vals[2], p_vals[3]);
            if p0 > 0.0 || p1 > 0.0 || p2 > 0.0 || p3 > 0.0 {
                vec_accumulate_value_4q_1v_avx512(out_ptrs[0], out_ptrs[1], out_ptrs[2], out_ptrs[3], v_ptr, n, p0, p1, p2, p3);
            }
            let (p4, p5) = (p_vals[4], p_vals[5]);
            if p4 > 0.0 || p5 > 0.0 {
                vec_accumulate_value_2q_1v_avx512(out_ptrs[4], out_ptrs[5], v_ptr, n, p4, p5);
            }
        }
        5 => {
            let (p0, p1, p2, p3) = (p_vals[0], p_vals[1], p_vals[2], p_vals[3]);
            if p0 > 0.0 || p1 > 0.0 || p2 > 0.0 || p3 > 0.0 {
                vec_accumulate_value_4q_1v_avx512(out_ptrs[0], out_ptrs[1], out_ptrs[2], out_ptrs[3], v_ptr, n, p0, p1, p2, p3);
            }
            if p_vals[4] > 0.0 {
                vec_accumulate_value_1q_1v_avx512(out_ptrs[4], v_ptr, n, p_vals[4]);
            }
        }
        4 => {
            let (p0, p1, p2, p3) = (p_vals[0], p_vals[1], p_vals[2], p_vals[3]);
            if p0 > 0.0 || p1 > 0.0 || p2 > 0.0 || p3 > 0.0 {
                vec_accumulate_value_4q_1v_avx512(out_ptrs[0], out_ptrs[1], out_ptrs[2], out_ptrs[3], v_ptr, n, p0, p1, p2, p3);
            }
        }
        3 => {
            let (p0, p1) = (p_vals[0], p_vals[1]);
            if p0 > 0.0 || p1 > 0.0 {
                vec_accumulate_value_2q_1v_avx512(out_ptrs[0], out_ptrs[1], v_ptr, n, p0, p1);
            }
            if p_vals[2] > 0.0 {
                vec_accumulate_value_1q_1v_avx512(out_ptrs[2], v_ptr, n, p_vals[2]);
            }
        }
        2 => {
            let (p0, p1) = (p_vals[0], p_vals[1]);
            if p0 > 0.0 || p1 > 0.0 {
                vec_accumulate_value_2q_1v_avx512(out_ptrs[0], out_ptrs[1], v_ptr, n, p0, p1);
            }
        }
        _ => {
            if p_vals[0] > 0.0 {
                vec_accumulate_value_1q_1v_avx512(out_ptrs[0], v_ptr, n, p_vals[0]);
            }
        }
    }
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
// SAFETY: caller ensures AVX2+FMA and valid `out_ptrs`/`v_ptr` for `n` floats.
unsafe fn accum_1v_avx2_dyn(
    out_ptrs: &[*mut f32; 8],
    v_ptr: *const f32,
    n: usize,
    p_vals: &[f32; 8],
    actual_br: usize,
) {
    // SAFETY: Caller guarantees AVX2/FMA and valid `out_ptrs`/`v_ptr` for `n` floats.
    unsafe {
    match actual_br {
        8 => accum_1v_avx2_br::<8>(out_ptrs, v_ptr, n, p_vals),
        7 => accum_1v_avx2_br::<7>(out_ptrs, v_ptr, n, p_vals),
        6 => accum_1v_avx2_br::<6>(out_ptrs, v_ptr, n, p_vals),
        5 => accum_1v_avx2_br::<5>(out_ptrs, v_ptr, n, p_vals),
        4 => accum_1v_avx2_br::<4>(out_ptrs, v_ptr, n, p_vals),
        3 => accum_1v_avx2_br::<3>(out_ptrs, v_ptr, n, p_vals),
        2 => accum_1v_avx2_br::<2>(out_ptrs, v_ptr, n, p_vals),
        1 => accum_1v_avx2_br::<1>(out_ptrs, v_ptr, n, p_vals),
        _ => {}
    }
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
// SAFETY: caller ensures AVX2+FMA, `1 <= BR <= 8`, and valid `out_ptrs`/`v_ptr` for `n` floats.
unsafe fn accum_1v_avx2_br<const BR: usize>(
    out_ptrs: &[*mut f32; 8],
    v_ptr: *const f32,
    n: usize,
    p_vals: &[f32; 8],
) {
    // SAFETY: Caller guarantees AVX2/FMA, `1 <= BR <= 8`, and valid `out_ptrs`/`v_ptr` for `n` floats.
    unsafe {
    match BR {
        8 => {
            let (p0, p1, p2, p3) = (p_vals[0], p_vals[1], p_vals[2], p_vals[3]);
            if p0 > 0.0 || p1 > 0.0 || p2 > 0.0 || p3 > 0.0 {
                vec_accumulate_value_4q_1v_avx2(out_ptrs[0], out_ptrs[1], out_ptrs[2], out_ptrs[3], v_ptr, n, p0, p1, p2, p3);
            }
            let (p4, p5, p6, p7) = (p_vals[4], p_vals[5], p_vals[6], p_vals[7]);
            if p4 > 0.0 || p5 > 0.0 || p6 > 0.0 || p7 > 0.0 {
                vec_accumulate_value_4q_1v_avx2(out_ptrs[4], out_ptrs[5], out_ptrs[6], out_ptrs[7], v_ptr, n, p4, p5, p6, p7);
            }
        }
        7 => {
            let (p0, p1, p2, p3) = (p_vals[0], p_vals[1], p_vals[2], p_vals[3]);
            if p0 > 0.0 || p1 > 0.0 || p2 > 0.0 || p3 > 0.0 {
                vec_accumulate_value_4q_1v_avx2(out_ptrs[0], out_ptrs[1], out_ptrs[2], out_ptrs[3], v_ptr, n, p0, p1, p2, p3);
            }
            let (p4, p5) = (p_vals[4], p_vals[5]);
            if p4 > 0.0 || p5 > 0.0 {
                vec_accumulate_value_2q_1v_avx2(out_ptrs[4], out_ptrs[5], v_ptr, n, p4, p5);
            }
            if p_vals[6] > 0.0 {
                vec_accumulate_add_mul_avx2(out_ptrs[6], v_ptr, n, p_vals[6]);
            }
        }
        6 => {
            let (p0, p1, p2, p3) = (p_vals[0], p_vals[1], p_vals[2], p_vals[3]);
            if p0 > 0.0 || p1 > 0.0 || p2 > 0.0 || p3 > 0.0 {
                vec_accumulate_value_4q_1v_avx2(out_ptrs[0], out_ptrs[1], out_ptrs[2], out_ptrs[3], v_ptr, n, p0, p1, p2, p3);
            }
            let (p4, p5) = (p_vals[4], p_vals[5]);
            if p4 > 0.0 || p5 > 0.0 {
                vec_accumulate_value_2q_1v_avx2(out_ptrs[4], out_ptrs[5], v_ptr, n, p4, p5);
            }
        }
        5 => {
            let (p0, p1, p2, p3) = (p_vals[0], p_vals[1], p_vals[2], p_vals[3]);
            if p0 > 0.0 || p1 > 0.0 || p2 > 0.0 || p3 > 0.0 {
                vec_accumulate_value_4q_1v_avx2(out_ptrs[0], out_ptrs[1], out_ptrs[2], out_ptrs[3], v_ptr, n, p0, p1, p2, p3);
            }
            if p_vals[4] > 0.0 {
                vec_accumulate_add_mul_avx2(out_ptrs[4], v_ptr, n, p_vals[4]);
            }
        }
        4 => {
            let (p0, p1, p2, p3) = (p_vals[0], p_vals[1], p_vals[2], p_vals[3]);
            if p0 > 0.0 || p1 > 0.0 || p2 > 0.0 || p3 > 0.0 {
                vec_accumulate_value_4q_1v_avx2(out_ptrs[0], out_ptrs[1], out_ptrs[2], out_ptrs[3], v_ptr, n, p0, p1, p2, p3);
            }
        }
        3 => {
            let (p0, p1) = (p_vals[0], p_vals[1]);
            if p0 > 0.0 || p1 > 0.0 {
                vec_accumulate_value_2q_1v_avx2(out_ptrs[0], out_ptrs[1], v_ptr, n, p0, p1);
            }
            if p_vals[2] > 0.0 {
                vec_accumulate_add_mul_avx2(out_ptrs[2], v_ptr, n, p_vals[2]);
            }
        }
        2 => {
            let (p0, p1) = (p_vals[0], p_vals[1]);
            if p0 > 0.0 || p1 > 0.0 {
                vec_accumulate_value_2q_1v_avx2(out_ptrs[0], out_ptrs[1], v_ptr, n, p0, p1);
            }
        }
        _ => {
            if p_vals[0] > 0.0 {
                vec_accumulate_add_mul_avx2(out_ptrs[0], v_ptr, n, p_vals[0]);
            }
        }
    }
}}

#[inline]
// SAFETY: caller guarantees `out_ptrs[..actual_br]` and `v_ptr` are valid for `n` floats.
unsafe fn accum_1v_scalar_dyn(
    out_ptrs: &[*mut f32; 8],
    v_ptr: *const f32,
    n: usize,
    p_vals: &[f32; 8],
    actual_br: usize,
) {
    // SAFETY: Caller guarantees `out_ptrs[..actual_br]` and `v_ptr` are valid for `n` floats.
    unsafe {
    let v_head = std::slice::from_raw_parts(v_ptr, n);
    for i in 0..actual_br {
        let p = p_vals[i];
        if p > 0.0 {
            let out_head = std::slice::from_raw_parts_mut(out_ptrs[i], n);
            for d in 0..n {
                out_head[d] += p * v_head[d];
            }
        }
    }
}}

macro_rules! eval_tiled_gqa_body {
    (
        $br:expr,
        $q_ptrs:expr,
        $out_ptrs:expr,
        $k_base_ptr:expr,
        $v_base_ptr:expr,
        $kv_token_stride:expr,
        $head_dim:expr,
        $all_allowed:expr,
        $max_t:expr,
        $max_t_arr:expr,
        $mask:expr,
        $q_pos_arr:expr,
        $score_1k:expr,
        $accum_1v:expr,
        $accum_1v_sub:expr,
        $scale_head:expr,
        $exp_all:expr,
        $exp_masked:expr,
        $use_avx2_max:expr
    ) => {{
        let br: usize = $br;
        let mut m_running = [f32::NEG_INFINITY; 8];
        let mut d_running = [0.0f32; 8];
        let mut t_start = 0usize;

        if $all_allowed {
            while t_start < $max_t {
                let t_end = (t_start + 32).min($max_t);
                let block_len = t_end - t_start;
                let tile_off = t_start * $kv_token_stride;
                let k_tile_ptr = $k_base_ptr.wrapping_add(tile_off);
                let v_tile_ptr = $v_base_ptr.wrapping_add(tile_off);

                let mut block_scores = [[f32::NEG_INFINITY; 32]; 8];
                let mut valid_len_arr = [0usize; 8];
                let mut min_valid_len = block_len;
                for i in 0..br {
                    let vl = $max_t_arr[i].saturating_sub(t_start).min(block_len);
                    valid_len_arr[i] = vl;
                    if vl < min_valid_len {
                        min_valid_len = vl;
                    }
                }

                if min_valid_len == block_len {
                    for j in 0..block_len {
                        let k_ptr = k_tile_ptr.wrapping_add(j * $kv_token_stride);
                        let mut scores = [0.0f32; 8];
                        $score_1k(k_ptr, &mut scores);
                        for i in 0..br {
                            block_scores[i][j] = scores[i];
                        }
                    }
                } else {
                    for j in 0..block_len {
                        let k_ptr = k_tile_ptr.wrapping_add(j * $kv_token_stride);
                        let mut scores = [0.0f32; 8];
                        $score_1k(k_ptr, &mut scores);
                        for i in 0..br {
                            if j < valid_len_arr[i] {
                                block_scores[i][j] = scores[i];
                            }
                        }
                    }
                }

                let mut p_block = [[0.0f32; 32]; 8];
                for i in 0..br {
                    let valid_len = valid_len_arr[i];
                    if valid_len == 0 {
                        continue;
                    }
                    let m_block = block_max_scores_32(&block_scores[i], $use_avx2_max);
                    if m_block == f32::NEG_INFINITY {
                        continue;
                    }
                    let m_prev = m_running[i];
                    let m_new = if m_prev > m_block { m_prev } else { m_block };
                    if m_new > m_prev {
                        if m_prev != f32::NEG_INFINITY {
                            let alpha = (m_prev - m_new).exp();
                            $scale_head($out_ptrs[i], alpha);
                            d_running[i] *= alpha;
                        }
                        m_running[i] = m_new;
                    }
                    let d_block = $exp_all(&mut block_scores[i], valid_len, m_running[i], &mut p_block[i]);
                    d_running[i] += d_block;
                }

                for j in 0..min_valid_len {
                    let v_ptr = v_tile_ptr.wrapping_add(j * $kv_token_stride);
                    let mut p_vals = [0.0f32; 8];
                    for i in 0..br {
                        p_vals[i] = p_block[i][j];
                    }
                    $accum_1v(v_ptr, &p_vals);
                }

                for j in min_valid_len..block_len {
                    let v_ptr = v_tile_ptr.wrapping_add(j * $kv_token_stride);
                    let mut sub_out_ptrs: [*mut f32; 8] = [std::ptr::null_mut(); 8];
                    let mut sub_p_vals = [0.0f32; 8];
                    let mut sub_br = 0usize;
                    for i in 0..br {
                        if j < valid_len_arr[i] {
                            sub_out_ptrs[sub_br] = $out_ptrs[i];
                            sub_p_vals[sub_br] = p_block[i][j];
                            sub_br += 1;
                        }
                    }
                    if sub_br > 0 {
                        $accum_1v_sub(&sub_out_ptrs, v_ptr, &sub_p_vals, sub_br);
                    }
                }

                t_start += 32;
            }
        } else {
            let q_pos = $q_pos_arr[0];
            let eos_slice: &[usize] = match $mask {
                AttentionMask::BranchedCausal { chunk_eos_positions } => chunk_eos_positions.as_slice(),
                _ => &[],
            };
            let mut eos_idx = 0usize;

            while t_start < $max_t {
                let t_end = (t_start + 32).min($max_t);
                let block_len = t_end - t_start;
                let tile_off = t_start * $kv_token_stride;
                let k_tile_ptr = $k_base_ptr.wrapping_add(tile_off);
                let v_tile_ptr = $v_base_ptr.wrapping_add(tile_off);

                let mut block_allowed = [false; 32];
                block_allowed[..block_len].fill(true);
                while eos_idx < eos_slice.len() && eos_slice[eos_idx] < t_start {
                    eos_idx += 1;
                }
                while eos_idx < eos_slice.len() && eos_slice[eos_idx] < t_end {
                    let eos_pos = eos_slice[eos_idx];
                    if eos_pos != q_pos {
                        block_allowed[eos_pos - t_start] = false;
                    }
                    eos_idx += 1;
                }

                if !block_allowed[..block_len].iter().any(|&a| a) {
                    t_start += 32;
                    continue;
                }

                let mut block_scores = [[f32::NEG_INFINITY; 32]; 8];
                for j in 0..block_len {
                    if block_allowed[j] {
                        let k_ptr = k_tile_ptr.wrapping_add(j * $kv_token_stride);
                        let mut scores = [0.0f32; 8];
                        $score_1k(k_ptr, &mut scores);
                        for i in 0..br {
                            block_scores[i][j] = scores[i];
                        }
                    }
                }

                let mut p_block = [[0.0f32; 32]; 8];
                for i in 0..br {
                    let m_block = block_max_scores_32(&block_scores[i], $use_avx2_max);
                    if m_block == f32::NEG_INFINITY {
                        continue;
                    }
                    let m_prev = m_running[i];
                    let m_new = if m_prev > m_block { m_prev } else { m_block };
                    if m_new > m_prev {
                        if m_prev != f32::NEG_INFINITY {
                            let alpha = (m_prev - m_new).exp();
                            d_running[i] *= alpha;
                            $scale_head($out_ptrs[i], alpha);
                        }
                        m_running[i] = m_new;
                    }
                    for j in 0..block_len {
                        if !block_allowed[j] {
                            block_scores[i][j] = m_running[i] - 88.0;
                        }
                    }
                    let d_block = $exp_masked(&mut block_scores[i], &block_allowed, block_len, m_running[i], &mut p_block[i]);
                    d_running[i] += d_block;
                }

                for j in 0..block_len {
                    if !block_allowed[j] {
                        continue;
                    }
                    let v_ptr = v_tile_ptr.wrapping_add(j * $kv_token_stride);
                    let mut p_vals = [0.0f32; 8];
                    for i in 0..br {
                        p_vals[i] = p_block[i][j];
                    }
                    $accum_1v(v_ptr, &p_vals);
                }

                t_start += 32;
            }
        }

        for i in 0..br {
            if d_running[i] > 0.0 {
                $scale_head($out_ptrs[i], 1.0 / d_running[i]);
            } else {
                let out_head = std::slice::from_raw_parts_mut($out_ptrs[i], $head_dim);
                out_head.fill(0.0);
            }
        }
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bf16,avx2,fma")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
// SAFETY: caller ensures AVX-512F/VL/BF16 + AVX2 + FMA, `1 <= BR <= 8`, `head_dim <= 256`, and valid pointers.
unsafe fn eval_tiled_gqa_avx512bf16_pre_br<const BR: usize>(
    q_ptrs: [*const f32; 8],
    out_ptrs: [*mut f32; 8],
    k_base_ptr: *const f32,
    v_base_ptr: *const f32,
    kv_token_stride: usize,
    head_dim: usize,
    scale: f32,
    all_allowed: bool,
    max_t: usize,
    max_t_arr: [usize; 8],
    mask: &AttentionMask,
    q_pos_arr: [usize; 8],
) {
    // SAFETY: Upheld by caller (`AVX-512F/VL/BF16 + AVX2 + FMA`, `1 <= BR <= 8`, `head_dim <= 256`, and valid pointers).
    unsafe {
    let mut q_bf16_buf = [[0u16; 256]; 8];
    preconvert_q_bf16_avx512(&q_ptrs[..BR], BR, head_dim, &mut q_bf16_buf);
    eval_tiled_gqa_body!(
        BR,
        q_ptrs,
        out_ptrs,
        k_base_ptr,
        v_base_ptr,
        kv_token_stride,
        head_dim,
        all_allowed,
        max_t,
        max_t_arr,
        mask,
        q_pos_arr,
        |k_ptr, scores| score_1k_avx512bf16_pre_br::<BR>(&q_bf16_buf, &q_ptrs, k_ptr, head_dim, scale, scores),
        |v_ptr, p_vals| accum_1v_avx512_br::<BR>(&out_ptrs, v_ptr, head_dim, p_vals),
        |sub_o, v_ptr, sub_p, sub_br| accum_1v_avx512_dyn(sub_o, v_ptr, head_dim, sub_p, sub_br),
        |o_ptr, alpha| vec_scale_inplace_avx2(o_ptr, head_dim, alpha),
        |s, vl, mr, p| compute_block_exp_scores_all_allowed_avx2(s, vl, mr, p),
        |s, al, bl, mr, p| compute_block_exp_scores_avx2(s, al, bl, mr, p),
        true
    );
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bf16,avx2,fma")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
// SAFETY: caller ensures AVX-512F/VL/BF16 + AVX2 + FMA, `1 <= BR <= 8`, and valid pointers.
unsafe fn eval_tiled_gqa_avx512bf16_br<const BR: usize>(
    q_ptrs: [*const f32; 8],
    out_ptrs: [*mut f32; 8],
    k_base_ptr: *const f32,
    v_base_ptr: *const f32,
    kv_token_stride: usize,
    head_dim: usize,
    scale: f32,
    all_allowed: bool,
    max_t: usize,
    max_t_arr: [usize; 8],
    mask: &AttentionMask,
    q_pos_arr: [usize; 8],
) {
    // SAFETY: Caller ensures AVX-512BF16 + AVX2 + FMA, `1 <= BR <= 8`, and valid Q/K/V/O pointers.
    unsafe {
    eval_tiled_gqa_body!(
        BR,
        q_ptrs,
        out_ptrs,
        k_base_ptr,
        v_base_ptr,
        kv_token_stride,
        head_dim,
        all_allowed,
        max_t,
        max_t_arr,
        mask,
        q_pos_arr,
        |k_ptr, scores| score_1k_avx512bf16_br::<BR>(&q_ptrs, k_ptr, head_dim, scale, scores),
        |v_ptr, p_vals| accum_1v_avx512_br::<BR>(&out_ptrs, v_ptr, head_dim, p_vals),
        |sub_o, v_ptr, sub_p, sub_br| accum_1v_avx512_dyn(sub_o, v_ptr, head_dim, sub_p, sub_br),
        |o_ptr, alpha| vec_scale_inplace_avx2(o_ptr, head_dim, alpha),
        |s, vl, mr, p| compute_block_exp_scores_all_allowed_avx2(s, vl, mr, p),
        |s, al, bl, mr, p| compute_block_exp_scores_avx2(s, al, bl, mr, p),
        true
    );
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx2,fma")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
// SAFETY: caller ensures AVX-512F/VL + AVX2 + FMA, `1 <= BR <= 8`, and valid pointers.
unsafe fn eval_tiled_gqa_avx512_br<const BR: usize>(
    q_ptrs: [*const f32; 8],
    out_ptrs: [*mut f32; 8],
    k_base_ptr: *const f32,
    v_base_ptr: *const f32,
    kv_token_stride: usize,
    head_dim: usize,
    scale: f32,
    all_allowed: bool,
    max_t: usize,
    max_t_arr: [usize; 8],
    mask: &AttentionMask,
    q_pos_arr: [usize; 8],
) {
    // SAFETY: Caller ensures AVX-512F/VL + AVX2 + FMA, `1 <= BR <= 8`, and valid Q/K/V/O pointers.
    unsafe {
    eval_tiled_gqa_body!(
        BR,
        q_ptrs,
        out_ptrs,
        k_base_ptr,
        v_base_ptr,
        kv_token_stride,
        head_dim,
        all_allowed,
        max_t,
        max_t_arr,
        mask,
        q_pos_arr,
        |k_ptr, scores| score_1k_avx512_br::<BR>(&q_ptrs, k_ptr, head_dim, scale, scores),
        |v_ptr, p_vals| accum_1v_avx512_br::<BR>(&out_ptrs, v_ptr, head_dim, p_vals),
        |sub_o, v_ptr, sub_p, sub_br| accum_1v_avx512_dyn(sub_o, v_ptr, head_dim, sub_p, sub_br),
        |o_ptr, alpha| vec_scale_inplace_avx2(o_ptr, head_dim, alpha),
        |s, vl, mr, p| compute_block_exp_scores_all_allowed_avx2(s, vl, mr, p),
        |s, al, bl, mr, p| compute_block_exp_scores_avx2(s, al, bl, mr, p),
        true
    );
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
// SAFETY: caller ensures AVX2+FMA, `1 <= BR <= 8`, and valid pointers.
unsafe fn eval_tiled_gqa_avx2_br<const BR: usize>(
    q_ptrs: [*const f32; 8],
    out_ptrs: [*mut f32; 8],
    k_base_ptr: *const f32,
    v_base_ptr: *const f32,
    kv_token_stride: usize,
    head_dim: usize,
    scale: f32,
    all_allowed: bool,
    max_t: usize,
    max_t_arr: [usize; 8],
    mask: &AttentionMask,
    q_pos_arr: [usize; 8],
) {
    // SAFETY: Caller ensures AVX2 + FMA, `1 <= BR <= 8`, and valid Q/K/V/O pointers.
    unsafe {
    eval_tiled_gqa_body!(
        BR,
        q_ptrs,
        out_ptrs,
        k_base_ptr,
        v_base_ptr,
        kv_token_stride,
        head_dim,
        all_allowed,
        max_t,
        max_t_arr,
        mask,
        q_pos_arr,
        |k_ptr, scores| score_1k_avx2_br::<BR>(&q_ptrs, k_ptr, head_dim, scale, scores),
        |v_ptr, p_vals| accum_1v_avx2_br::<BR>(&out_ptrs, v_ptr, head_dim, p_vals),
        |sub_o, v_ptr, sub_p, sub_br| accum_1v_avx2_dyn(sub_o, v_ptr, head_dim, sub_p, sub_br),
        |o_ptr, alpha| vec_scale_inplace_avx2(o_ptr, head_dim, alpha),
        |s, vl, mr, p| compute_block_exp_scores_all_allowed_avx2(s, vl, mr, p),
        |s, al, bl, mr, p| compute_block_exp_scores_avx2(s, al, bl, mr, p),
        true
    );
}}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
// SAFETY: caller guarantees `q_ptrs`/`out_ptrs`/`k_base_ptr`/`v_base_ptr` are valid for `actual_br <= 8` and `head_dim`.
unsafe fn eval_tiled_gqa_scalar(
    q_ptrs: [*const f32; 8],
    out_ptrs: [*mut f32; 8],
    actual_br: usize,
    k_base_ptr: *const f32,
    v_base_ptr: *const f32,
    kv_token_stride: usize,
    head_dim: usize,
    scale: f32,
    all_allowed: bool,
    max_t: usize,
    max_t_arr: [usize; 8],
    mask: &AttentionMask,
    q_pos_arr: [usize; 8],
) {
    // SAFETY: Caller guarantees valid Q/K/V/O pointers for `actual_br <= 8` and `head_dim`.
    unsafe {
    eval_tiled_gqa_body!(
        actual_br,
        q_ptrs,
        out_ptrs,
        k_base_ptr,
        v_base_ptr,
        kv_token_stride,
        head_dim,
        all_allowed,
        max_t,
        max_t_arr,
        mask,
        q_pos_arr,
        |k_ptr: *const f32, scores: &mut [f32; 8]| {
            let k_slice = std::slice::from_raw_parts(k_ptr, head_dim);
            for i in 0..actual_br {
                let q_slice = std::slice::from_raw_parts(q_ptrs[i], head_dim);
                scores[i] = vec_dot_f32(q_slice, k_slice) * scale;
            }
        },
        |v_ptr: *const f32, p_vals: &[f32; 8]| accum_1v_scalar_dyn(&out_ptrs, v_ptr, head_dim, p_vals, actual_br),
        |sub_o: &[*mut f32; 8], v_ptr: *const f32, sub_p: &[f32; 8], sub_br: usize| {
            accum_1v_scalar_dyn(sub_o, v_ptr, head_dim, sub_p, sub_br)
        },
        |o_ptr: *mut f32, alpha: f32| {
            let out_head = std::slice::from_raw_parts_mut(o_ptr, head_dim);
            for item in out_head.iter_mut() {
                *item *= alpha;
            }
        },
        |s: &mut [f32; 32], vl: usize, mr: f32, p: &mut [f32; 32]| {
            let mut d_block = 0.0f32;
            for j in 0..vl {
                let pv = (s[j] - mr).exp();
                p[j] = pv;
                d_block += pv;
            }
            d_block
        },
        |s: &mut [f32; 32], al: &[bool; 32], bl: usize, mr: f32, p: &mut [f32; 32]| {
            let mut d_block = 0.0f32;
            for j in 0..bl {
                if al[j] {
                    let pv = (s[j] - mr).exp();
                    p[j] = pv;
                    d_block += pv;
                } else {
                    p[j] = 0.0;
                }
            }
            d_block
        },
        false
    );
}}

/// Block-tiled FlashAttention-2 evaluation with GQA KV-head sharing and pre-resolved ISA.
///
/// # Safety
/// Matches [`evaluate_tiled_gqa_flash_attention_block`] preconditions and requires `isa` to reflect actual CPU capabilities.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn evaluate_tiled_gqa_flash_attention_block_with_isa(
    q_ptrs: [*const f32; 8],
    out_ptrs: [*mut f32; 8],
    actual_br: usize,
    k_cache: &[f32],
    v_cache: &[f32],
    kv_len: usize,
    n_kv_heads: usize,
    kv_h: usize,
    head_dim: usize,
    scale: f32,
    mask: &AttentionMask,
    q_pos_arr: [usize; 8],
    layout: KvLayout,
    isa: TiledGqaIsa,
) {
    // SAFETY: Caller guarantees live slices, `actual_br <= 8` padded query/output pointers, and valid `isa`.
    unsafe {
    if actual_br == 0 {
        return;
    }
    for i in 0..actual_br {
        let out_head = std::slice::from_raw_parts_mut(out_ptrs[i], head_dim);
        out_head.fill(0.0);
    }

    let is_causal = matches!(mask, AttentionMask::Causal);
    let is_bidi = matches!(mask, AttentionMask::Bidirectional);
    let all_allowed = is_causal || is_bidi;

    let mut max_t_arr = [0usize; 8];
    let mut max_t = 0usize;
    for i in 0..actual_br {
        let mt = match mask {
            AttentionMask::Causal | AttentionMask::BranchedCausal { .. } => {
                q_pos_arr[i].saturating_add(1).min(kv_len)
            }
            AttentionMask::Bidirectional => kv_len,
        };
        max_t_arr[i] = mt;
        if mt > max_t {
            max_t = mt;
        }
    }

    if max_t == 0 {
        return;
    }

    let kv_base_offset = layout.offset(0, kv_h, n_kv_heads, head_dim);
    let kv_token_stride = match layout {
        KvLayout::TokenMajor => n_kv_heads * head_dim,
        KvLayout::HeadMajor { .. } => head_dim,
    };
    let k_base_ptr = k_cache.as_ptr().wrapping_add(kv_base_offset);
    let v_base_ptr = v_cache.as_ptr().wrapping_add(kv_base_offset);

    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! dispatch_br {
            ($fn_name:ident) => {
                match actual_br {
                    1 => $fn_name::<1>(q_ptrs, out_ptrs, k_base_ptr, v_base_ptr, kv_token_stride, head_dim, scale, all_allowed, max_t, max_t_arr, mask, q_pos_arr),
                    2 => $fn_name::<2>(q_ptrs, out_ptrs, k_base_ptr, v_base_ptr, kv_token_stride, head_dim, scale, all_allowed, max_t, max_t_arr, mask, q_pos_arr),
                    3 => $fn_name::<3>(q_ptrs, out_ptrs, k_base_ptr, v_base_ptr, kv_token_stride, head_dim, scale, all_allowed, max_t, max_t_arr, mask, q_pos_arr),
                    4 => $fn_name::<4>(q_ptrs, out_ptrs, k_base_ptr, v_base_ptr, kv_token_stride, head_dim, scale, all_allowed, max_t, max_t_arr, mask, q_pos_arr),
                    5 => $fn_name::<5>(q_ptrs, out_ptrs, k_base_ptr, v_base_ptr, kv_token_stride, head_dim, scale, all_allowed, max_t, max_t_arr, mask, q_pos_arr),
                    6 => $fn_name::<6>(q_ptrs, out_ptrs, k_base_ptr, v_base_ptr, kv_token_stride, head_dim, scale, all_allowed, max_t, max_t_arr, mask, q_pos_arr),
                    7 => $fn_name::<7>(q_ptrs, out_ptrs, k_base_ptr, v_base_ptr, kv_token_stride, head_dim, scale, all_allowed, max_t, max_t_arr, mask, q_pos_arr),
                    _ => $fn_name::<8>(q_ptrs, out_ptrs, k_base_ptr, v_base_ptr, kv_token_stride, head_dim, scale, all_allowed, max_t, max_t_arr, mask, q_pos_arr),
                }
            };
        }

        match isa {
            TiledGqaIsa::Avx512Bf16Pre => {
                dispatch_br!(eval_tiled_gqa_avx512bf16_pre_br);
                return;
            }
            TiledGqaIsa::Avx512Bf16 => {
                dispatch_br!(eval_tiled_gqa_avx512bf16_br);
                return;
            }
            TiledGqaIsa::Avx512 => {
                dispatch_br!(eval_tiled_gqa_avx512_br);
                return;
            }
            TiledGqaIsa::Avx2 => {
                dispatch_br!(eval_tiled_gqa_avx2_br);
                return;
            }
            TiledGqaIsa::Scalar => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = isa;

    eval_tiled_gqa_scalar(
        q_ptrs,
        out_ptrs,
        actual_br,
        k_base_ptr,
        v_base_ptr,
        kv_token_stride,
        head_dim,
        scale,
        all_allowed,
        max_t,
        max_t_arr,
        mask,
        q_pos_arr,
    );
}}

/// Block-tiled FlashAttention-2 evaluation with GQA KV-head sharing.
///
/// Evaluates up to `actual_br <= 8` query heads that share the same KV head `kv_h`
/// across keys tiled in blocks of `Bc = 32`.
#[allow(dead_code)]
// SAFETY: Caller guarantees `actual_br <= 8`, `q_ptrs[..actual_br]` point to `head_dim` readable `f32` values, `k_cache` and `v_cache` cover the `(kv_len, n_kv_heads, head_dim)` block geometry, and `out_ptrs[..actual_br]` point to `head_dim` non-aliasing mutable `f32` values (`v_cache` is read-only).
pub(super) unsafe fn evaluate_tiled_gqa_flash_attention_block(
    q_ptrs: [*const f32; 8],
    out_ptrs: [*mut f32; 8],
    actual_br: usize,
    k_cache: &[f32],
    v_cache: &[f32],
    kv_len: usize,
    n_kv_heads: usize,
    kv_h: usize,
    head_dim: usize,
    scale: f32,
    mask: &AttentionMask,
    q_pos_arr: [usize; 8],
    layout: KvLayout,
    use_bf16: bool,
) {
    let isa = TiledGqaIsa::select(head_dim, use_bf16);
    // SAFETY: Caller upholds all pointer and slice preconditions; `isa` was just resolved for `(head_dim, use_bf16)`.
    unsafe {
        evaluate_tiled_gqa_flash_attention_block_with_isa(
            q_ptrs,
            out_ptrs,
            actual_br,
            k_cache,
            v_cache,
            kv_len,
            n_kv_heads,
            kv_h,
            head_dim,
            scale,
            mask,
            q_pos_arr,
            layout,
            isa,
        );
    }
}
