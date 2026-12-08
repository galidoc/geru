// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Fused SwiGLU-FWHT-128 and residual-accum dispatch for unified group-128 INT8.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use crate::error::GeruError;

#[cfg(target_arch = "x86_64")]
use super::fused_act::{_mm256_exp_ps_fast, mm512_exp_ps_fast_inline};
use super::fused_norm::{MAX_STACK_TASKS, parallel_even_row_ranges, parallel_row_ranges};
#[cfg(target_arch = "x86_64")]
use super::fwht::{fwht_128_block_avx2, fwht_128_vecs_avx512};
use super::gemm_q8_avx512::{ROWQ8_WIDE_K_ACC_TLS, ZMM_ACC_ROWQ8_FLOATS};
use super::gemm_unified_g128::{vec_dot_unified_i8_g128_4r_1t_scalar};
#[cfg(target_arch = "x86_64")]
use super::gemm_unified_g128::{finalize_unified_i8_g128_4r_6t_acc_avx512, finalize_unified_i8_g128_4r_8t_acc_avx512, gemm_ukernel_unified_i8_g128_4r_2t_avx2, gemm_ukernel_unified_i8_g128_4r_2t_avxvnni, gemm_ukernel_unified_i8_g128_4r_3t_avx2, gemm_ukernel_unified_i8_g128_4r_6t_vnni512, gemm_ukernel_unified_i8_g128_4r_6t_vnni512_kslice_impl, gemm_ukernel_unified_i8_g128_4r_8t_vnni512, gemm_ukernel_unified_i8_g128_4r_8t_vnni512_kslice_impl, vec_dot_unified_i8_g128_4r_1t_avx2, vec_dot_unified_i8_g128_4r_1t_avxvnni, vec_dot_unified_i8_g128_4r_1t_vnni512};
use super::gemm_unified_row::{UnifiedActScratch, UnifiedG128PairBlock, UnifiedU8PairBlock, unified_pair_supported, unified_vnni_u8_mode, vec_dot_unified_i8_row_4r_1t_scalar};
#[cfg(target_arch = "x86_64")]
use super::gemm_unified_row::{finalize_unified_i8_row_4r_8t_to_chunk_avx512, finalize_unified_i8_row_gateup_4r_6t_to_chunks_avx512, gemm_ukernel_unified_i8_row_4r_2t_avx2, gemm_ukernel_unified_i8_row_4r_2t_avxvnni, gemm_ukernel_unified_i8_row_4r_3t_avx2, gemm_ukernel_unified_i8_row_4r_8t_vnni512_kslice_impl, gemm_ukernel_unified_i8_row_gateup_4r_6t_vnni512_kslice_impl, hsum_4r_i32_avx2, unified_i8_4r_2t_avx2_i32_block, unified_i8_4r_3t_avx2_i32_block, vec_dot_unified_i8_row_4r_1t_avx2, vec_dot_unified_i8_row_4r_1t_avxvnni, vec_dot_unified_i8_row_4r_1t_vnni512};
use super::isa::{VnniPath, detect_vnni_path, has_avx2, has_avx512bw, has_avx512f, has_avx512vl, has_avx512vnni_vl, has_avxvnni, has_fma};
use super::quant_blocks::{UnifiedAuxKind, UnifiedI8RowWeights};
#[cfg(target_arch = "x86_64")]
use super::quant_q8_1::{hmax512_ps_avx512f};
use super::thread_pool::{DisjointOutputBuffer, global_thread_pool};
use super::unified_quant::{fused_fwht128_quantize_unified_row, quantize_f32_row_to_unified_f64_fallback_impl, quantize_f32_row_to_unified_scalar};
#[cfg(target_arch = "x86_64")]
use super::unified_quant::{quantize_f32_row_to_unified_avx2, quantize_f32_row_to_unified_avx2_impl};
use super::unified_row_dispatch::{avx2_remainder_split, matmul_unified_i8_row, token_slice_bounds, unified_dst_row, validate_unified_i8_act_row, validate_unified_i8_weights, validate_unified_i8_weights_and_out};
#[cfg(not(target_arch = "x86_64"))]
use super::unified_row_dispatch::{store_unified_4r_scalar};
#[cfg(target_arch = "x86_64")]
use super::unified_row_dispatch::{UNIFIED_ISA_AVX2_SIGNED, UNIFIED_ISA_AVX512_VNNI, UNIFIED_ISA_AVX_VNNI, UNIFIED_ISA_SCALAR, select_unified_i8_isa_mode_from, store_unified_4r_x86};

// Fused SwiGLU + FWHT-128 + G128 Quantizer -> UnifiedG128 (0 ffn_act heap allocs)

#[cfg(target_arch = "x86_64")]
macro_rules! swiglu_fwht128_quantize_g128_tok_avx512_body {
    ($gate_128:expr, $up_128:expr, $apply_fwht:expr, $dst_ptr:expr, $pair_stride_blocks:expr, $ones:expr, $zeros:expr, $bias80:expr) => {{
        let g128 = $gate_128;
        let u128 = $up_128;
        let dp = $dst_ptr;
        let mut v = [_mm512_setzero_ps(); 8];
        for i in 0..8usize {
            let off = i * 16;
            let g = _mm512_loadu_ps(g128.add(off));
            let u = _mm512_loadu_ps(u128.add(off));
            let e = mm512_exp_ps_fast_inline(_mm512_sub_ps($zeros, g));
            v[i] = _mm512_mul_ps(_mm512_div_ps(g, _mm512_add_ps($ones, e)), u);
        }
        if $apply_fwht {
            fwht_128_vecs_avx512(&mut v);
        }
        let m0 = _mm512_max_ps(_mm512_abs_ps(v[0]), _mm512_abs_ps(v[1]));
        let m1 = _mm512_max_ps(_mm512_abs_ps(v[2]), _mm512_abs_ps(v[3]));
        let m2 = _mm512_max_ps(_mm512_abs_ps(v[4]), _mm512_abs_ps(v[5]));
        let m3 = _mm512_max_ps(_mm512_abs_ps(v[6]), _mm512_abs_ps(v[7]));
        let amax = hmax512_ps_avx512f(_mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3)));

        let dx = amax / 127.0;
        let inv_dx = if amax == 0.0 { 0.0 } else { 127.0 / amax };
        let vid = _mm512_set1_ps(inv_dx);

        for sub in 0..4usize {
            let q0 = _mm_xor_si128(
                _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(v[sub * 2], vid))),
                $bias80,
            );
            let q1 = _mm_xor_si128(
                _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(v[sub * 2 + 1], vid))),
                $bias80,
            );
            let off = if $pair_stride_blocks { sub * 64 } else { sub * 32 };
            let q01 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(q0), q1);
            _mm256_storeu_si256(dp.add(off) as *mut __m256i, q01);
        }
        dx
    }};
}

/// # Safety
///
/// Requires AVX-512F/BW/VL + FMA; `gate_128` and `up_128` must cover 128 readable `f32` elements,
/// and `dst_ptr` must be writable for 128 bytes at pair (`64B`) or contiguous (`32B`) sub-block stride.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
#[allow(dead_code)]
unsafe fn swiglu_fwht128_quantize_g128_tok_avx512(
    gate_128: *const f32,
    up_128: *const f32,
    apply_fwht: bool,
    dst_ptr: *mut u8,
    pair_stride_blocks: bool,
) -> f32 {
    // SAFETY: Caller guarantees AVX-512 features and valid 128-element spans at `gate_128`, `up_128`, and `dst_ptr`.
    unsafe {
        let ones = _mm512_set1_ps(1.0);
        let zeros = _mm512_setzero_ps();
        let bias80 = _mm_set1_epi8(-128i8);
        swiglu_fwht128_quantize_g128_tok_avx512_body!(
            gate_128, up_128, apply_fwht, dst_ptr, pair_stride_blocks, ones, zeros, bias80
        )
    }
}

/// Chunk-batched AVX-512 SwiGLU + FWHT-128 + `UnifiedG128PairBlock` quantizer (`<= 32` tokens),
/// hoisting all exp/quant constants and avoiding per-token `vzeroupper` / call prologues.
///
/// # Safety
///
/// Requires AVX-512F/BW/VL + FMA; `gate_chunk_ptr`/`up_chunk_ptr` must cover `p_chunk` rows at stride
/// `chunk_stride` (128 `f32`s per row), and `out_pairs_base` must have capacity for pair indices `(p_start + p_chunk - 1) / 2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn swiglu_fwht128_quantize_g128_chunk_pairs_avx512_impl<const APPLY_FWHT: bool>(
    gate_chunk_ptr: *const f32,
    up_chunk_ptr: *const f32,
    p_chunk: usize,
    chunk_stride: usize,
    out_pairs_base: *mut UnifiedG128PairBlock,
    p_start: usize,
    k_groups: usize,
    tile_idx: usize,
) {
    // SAFETY: Caller guarantees AVX-512 features and bounds on input chunks and disjoint output pair blocks.
    unsafe {
        let ones = _mm512_set1_ps(1.0);
        let zeros = _mm512_setzero_ps();
        let bias80 = _mm_set1_epi8(-128i8);
        let mut lp = 0usize;
        while lp < p_chunk {
            let pair_idx = (p_start + lp) / 2;
            let blk = &mut *out_pairs_base.add(pair_idx * k_groups + tile_idx);
            let u_pair_ptr = blk.u_pair.as_mut_ptr() as *mut u8;
            let d0 = swiglu_fwht128_quantize_g128_tok_avx512_body!(
                gate_chunk_ptr.add(lp * chunk_stride),
                up_chunk_ptr.add(lp * chunk_stride),
                APPLY_FWHT,
                u_pair_ptr,
                true,
                ones,
                zeros,
                bias80
            );
            let d1 = if lp + 1 < p_chunk {
                swiglu_fwht128_quantize_g128_tok_avx512_body!(
                    gate_chunk_ptr.add((lp + 1) * chunk_stride),
                    up_chunk_ptr.add((lp + 1) * chunk_stride),
                    APPLY_FWHT,
                    u_pair_ptr.add(32),
                    true,
                    ones,
                    zeros,
                    bias80
                )
            } else {
                let v80 = _mm256_set1_epi8(-128i8);
                for sub in 0..4usize {
                    _mm256_storeu_si256(u_pair_ptr.add(sub * 64 + 32) as *mut __m256i, v80);
                }
                0.0f32
            };
            _mm256_storeu_ps(blk.dx_pair.as_mut_ptr(), _mm256_set1_ps(d0));
            _mm256_storeu_ps(blk.dx_pair.as_mut_ptr().add(8), _mm256_set1_ps(d1));
            lp += 2;
        }
    }
}

/// # Safety
///
/// Matches `swiglu_fwht128_quantize_g128_chunk_pairs_avx512_impl` preconditions and requires AVX-512F/BW/VL + FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn swiglu_fwht128_quantize_g128_chunk_pairs_avx512(
    gate_chunk_ptr: *const f32,
    up_chunk_ptr: *const f32,
    p_chunk: usize,
    chunk_stride: usize,
    apply_fwht_wdown: bool,
    out_pairs_base: *mut UnifiedG128PairBlock,
    p_start: usize,
    k_groups: usize,
    tile_idx: usize,
) {
    // SAFETY: Caller guarantees `swiglu_fwht128_quantize_g128_chunk_pairs_avx512` bounds and AVX-512F/BW/VL/FMA.
    unsafe {
        if apply_fwht_wdown {
            swiglu_fwht128_quantize_g128_chunk_pairs_avx512_impl::<true>(
                gate_chunk_ptr, up_chunk_ptr, p_chunk, chunk_stride, out_pairs_base, p_start, k_groups, tile_idx,
            );
        } else {
            swiglu_fwht128_quantize_g128_chunk_pairs_avx512_impl::<false>(
                gate_chunk_ptr, up_chunk_ptr, p_chunk, chunk_stride, out_pairs_base, p_start, k_groups, tile_idx,
            );
        }
    }
}

/// Chunk-batched AVX-512 SwiGLU + FWHT-128 + token-major `g128` quantizer (`p_chunk < 8`).
///
/// # Safety
///
/// Requires AVX-512F/BW/VL + FMA; `gate_chunk_ptr`/`up_chunk_ptr` must cover `p_chunk` rows at stride
/// `chunk_stride`, and `out_q_base`/`out_scales_base` must cover rows `p_start..p_start + p_chunk` for `tile_idx`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn swiglu_fwht128_quantize_g128_chunk_tokens_avx512_impl<const APPLY_FWHT: bool>(
    gate_chunk_ptr: *const f32,
    up_chunk_ptr: *const f32,
    p_chunk: usize,
    chunk_stride: usize,
    out_q_base: *mut u8,
    out_scales_base: *mut f32,
    p_start: usize,
    d_ffn: usize,
    k_groups: usize,
    tile_idx: usize,
) {
    // SAFETY: Caller guarantees AVX-512 features and bounds on input chunks and disjoint output buffers.
    unsafe {
        let ones = _mm512_set1_ps(1.0);
        let zeros = _mm512_setzero_ps();
        let bias80 = _mm_set1_epi8(-128i8);
        for lp in 0..p_chunk {
            let p = p_start + lp;
            let dst_q = out_q_base.add(p * d_ffn + tile_idx * 128);
            let d = swiglu_fwht128_quantize_g128_tok_avx512_body!(
                gate_chunk_ptr.add(lp * chunk_stride),
                up_chunk_ptr.add(lp * chunk_stride),
                APPLY_FWHT,
                dst_q,
                false,
                ones,
                zeros,
                bias80
            );
            *out_scales_base.add(p * k_groups + tile_idx) = d;
        }
    }
}

/// # Safety
///
/// Matches `swiglu_fwht128_quantize_g128_chunk_tokens_avx512_impl` preconditions and requires AVX-512F/BW/VL + FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn swiglu_fwht128_quantize_g128_chunk_tokens_avx512(
    gate_chunk_ptr: *const f32,
    up_chunk_ptr: *const f32,
    p_chunk: usize,
    chunk_stride: usize,
    apply_fwht_wdown: bool,
    out_q_base: *mut u8,
    out_scales_base: *mut f32,
    p_start: usize,
    d_ffn: usize,
    k_groups: usize,
    tile_idx: usize,
) {
    // SAFETY: Caller guarantees `swiglu_fwht128_quantize_g128_chunk_tokens_avx512` bounds and AVX-512F/BW/VL/FMA.
    unsafe {
        if apply_fwht_wdown {
            swiglu_fwht128_quantize_g128_chunk_tokens_avx512_impl::<true>(
                gate_chunk_ptr, up_chunk_ptr, p_chunk, chunk_stride, out_q_base, out_scales_base, p_start, d_ffn, k_groups, tile_idx,
            );
        } else {
            swiglu_fwht128_quantize_g128_chunk_tokens_avx512_impl::<false>(
                gate_chunk_ptr, up_chunk_ptr, p_chunk, chunk_stride, out_q_base, out_scales_base, p_start, d_ffn, k_groups, tile_idx,
            );
        }
    }
}

/// # Safety
///
/// Requires AVX2 + FMA; `gate_128` and `up_128` must cover 128 readable `f32` elements and `dst_q_128.len() >= 128`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn swiglu_fwht128_quantize_g128_tok_avx2(
    gate_128: *const f32,
    up_128: *const f32,
    apply_fwht: bool,
    dst_q_128: &mut [u8],
    u8_bias: bool,
) -> f32 {
    // SAFETY: Caller guarantees AVX2 + FMA and 128-element spans at `gate_128`, `up_128`, and `dst_q_128`.
    unsafe {
        let ones = _mm256_set1_ps(1.0);
        let zeros = _mm256_setzero_ps();
        let mut buf = [0.0f32; 128];
        for i in 0..16usize {
            let off = i * 8;
            let g = _mm256_loadu_ps(gate_128.add(off));
            let u = _mm256_loadu_ps(up_128.add(off));
            let res = _mm256_mul_ps(
                _mm256_div_ps(g, _mm256_add_ps(ones, _mm256_exp_ps_fast(_mm256_sub_ps(zeros, g)))),
                u,
            );
            _mm256_storeu_ps(buf.as_mut_ptr().add(off), res);
        }
        if apply_fwht {
            fwht_128_block_avx2(buf.as_mut_ptr());
        }
        quantize_f32_row_to_unified_avx2(&buf, 128, dst_q_128, u8_bias)
    }
}

#[inline]
fn swiglu_fwht128_quantize_g128_tok_scalar(
    gate_128: &[f32],
    up_128: &[f32],
    apply_fwht: bool,
    dst_q_128: &mut [u8],
    u8_bias: bool,
) -> f32 {
    let mut act = [0.0f32; 128];
    for c in 0..128 {
        let g = gate_128[c];
        act[c] = (g / (1.0 + (-g).exp())) * up_128[c];
    }
    if apply_fwht {
        let mut blk = [0.0f64; 128];
        for (d, &s) in blk.iter_mut().zip(act.iter()) {
            *d = f64::from(s);
        }
        crate::requant::fwht_128_f64_in_place(&mut blk);
        for (d, &s) in act.iter_mut().zip(blk.iter()) {
            *d = s as f32;
        }
    }
    quantize_f32_row_to_unified_scalar(&act, dst_q_128, u8_bias)
}

thread_local! {
    static SWIGLU_CHUNK_SCRATCH_TLS: std::cell::UnsafeCell<Option<(Vec<f32>, Vec<f32>)>> =
        const { std::cell::UnsafeCell::new(None) };
}

/// # Safety
///
/// Requires AVX2 support. `tile16_base + 8 <= w_gate.out_dim / 16` (`w_up` matching), and input
/// slices must cover `(p_start + p_chunk) * in_dim` and `p_start + p_chunk`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn swiglu_gate_up_chunk_avx2(
    w_gate: &UnifiedI8RowWeights,
    w_up: &UnifiedI8RowWeights,
    tile16_base: usize,
    in_q_all: &[u8],
    in_scales_all: &[f32],
    in_dim: usize,
    n_blocks_in: usize,
    p_start: usize,
    p_chunk: usize,
    use_3t: bool,
    gate_chunk: &mut [f32],
    up_chunk: &mut [f32],
) {
    const MC_128: usize = 128;
    assert!(
        in_q_all.len() >= (p_start + p_chunk) * in_dim
            && in_scales_all.len() >= p_start + p_chunk
            && gate_chunk.len() >= p_chunk * MC_128
            && up_chunk.len() >= p_chunk * MC_128
    );
    let x_ptr = in_q_all.as_ptr();
    let xs_ptr = in_scales_all.as_ptr();
    let gate_ptr = gate_chunk.as_mut_ptr();
    let up_ptr = up_chunk.as_mut_ptr();
    // SAFETY: Caller guarantees exclusive mutable slices `gate_chunk`/`up_chunk` with `>= p_chunk * MC_128` elements; AVX2 verified via `#[target_feature]`.
    let run_tetrad = |tet: *const u8, scs: [f32; 4], r_off_128: usize, out_ptr: *mut f32| unsafe {
        let mut lp = 0usize;
        if use_3t {
            while lp + 3 <= p_chunk {
                let p = p_start + lp;
                let res = {
                    let x0 = std::slice::from_raw_parts(x_ptr.add(p * in_dim), in_dim);
                    let x1 = std::slice::from_raw_parts(x_ptr.add((p + 1) * in_dim), in_dim);
                    let x2 = std::slice::from_raw_parts(x_ptr.add((p + 2) * in_dim), in_dim);
                    gemm_ukernel_unified_i8_row_4r_3t_avx2(
                        tet, scs, x0, x1, x2, *xs_ptr.add(p), *xs_ptr.add(p + 1), *xs_ptr.add(p + 2), n_blocks_in,
                    )
                };
                for t in 0..3usize {
                    _mm_storeu_ps(
                        out_ptr.add((lp + t) * MC_128 + r_off_128),
                        _mm_set_ps(res[3][t], res[2][t], res[1][t], res[0][t]),
                    );
                }
                lp += 3;
            }
        }
        while lp + 2 <= p_chunk {
            let p = p_start + lp;
            let res = {
                let x0 = std::slice::from_raw_parts(x_ptr.add(p * in_dim), in_dim);
                let x1 = std::slice::from_raw_parts(x_ptr.add((p + 1) * in_dim), in_dim);
                gemm_ukernel_unified_i8_row_4r_2t_avx2(
                    tet, scs, x0, x1, *xs_ptr.add(p), *xs_ptr.add(p + 1), n_blocks_in,
                )
            };
            _mm_storeu_ps(
                out_ptr.add(lp * MC_128 + r_off_128),
                _mm_set_ps(res[3][0], res[2][0], res[1][0], res[0][0]),
            );
            _mm_storeu_ps(
                out_ptr.add((lp + 1) * MC_128 + r_off_128),
                _mm_set_ps(res[3][1], res[2][1], res[1][1], res[0][1]),
            );
            lp += 2;
        }
        if lp < p_chunk {
            let p = p_start + lp;
            let d = {
                let xp = std::slice::from_raw_parts(x_ptr.add(p * in_dim), in_dim);
                vec_dot_unified_i8_row_4r_1t_avx2(tet, scs, xp, *xs_ptr.add(p), n_blocks_in)
            };
            _mm_storeu_ps(out_ptr.add(lp * MC_128 + r_off_128), _mm_loadu_ps(d.as_ptr()));
        }
    };
    for sub16 in 0..8usize {
        let t16 = tile16_base + sub16;
        let r_in_128 = sub16 * 16;
        // SAFETY: Caller guarantees `t16` is within `w_gate`/`w_up` tile count.
        let g_body = unsafe { w_gate.tile_body_ptr(t16) };
        // SAFETY: Caller guarantees `t16` is within `w_gate`/`w_up` tile count.
        let u_body = unsafe { w_up.tile_body_ptr(t16) };
        for sub_t in 0..4usize {
            let r_off_128 = r_in_128 + sub_t * 4;
            // SAFETY: Each 16-row tile contains 4 tetrads interleaved every 128 bytes.
            let g_tet = unsafe { g_body.add(sub_t * 128) };
            // SAFETY: Each 16-row tile contains 4 tetrads interleaved every 128 bytes.
            let u_tet = unsafe { u_body.add(sub_t * 128) };
            let g_scs = w_gate.tile_row_scales_4(t16, sub_t);
            let u_scs = w_up.tile_row_scales_4(t16, sub_t);
            run_tetrad(g_tet, g_scs, r_off_128, gate_ptr);
            run_tetrad(u_tet, u_scs, r_off_128, up_ptr);
        }
    }
}

/// Fused SwiGLU + optional `FWHT-128` + group-128 quantize straight from `UnifiedI8RowWeights` (`Gate`, `Up`)
/// into `UnifiedActScratch` (`g128_pairs` or `g128_q_bytes + g128_scales`), with `0` `ffn_act` heap allocations.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn swiglu_gate_up_chunk_tok_x86<const MC_128: usize, const ISA_MODE: u8>(
    w_gate: &UnifiedI8RowWeights,
    w_up: &UnifiedI8RowWeights,
    tile16_base: usize,
    in_q_all: &[u8],
    in_scales_all: &[f32],
    in_dim: usize,
    n_blocks_in: usize,
    p_start: usize,
    p_chunk: usize,
    in_u8_biased: bool,
    gate_chunk: &mut [f32],
    up_chunk: &mut [f32],
) {
    for sub16 in 0..8usize {
        let t16 = tile16_base + sub16;
        let r_in_128 = sub16 * 16;
        // SAFETY: `t16 < w.out_dim / 16` validated at entry.
        let g_body = unsafe { w_gate.tile_body_ptr(t16) };
        // SAFETY: `t16 < w.out_dim / 16` validated at entry.
        let u_body = unsafe { w_up.tile_body_ptr(t16) };
        for sub_t in 0..4usize {
            let r0 = t16 * 16 + sub_t * 4;
            let r_off_128 = r_in_128 + sub_t * 4;
            // SAFETY: `g_body + sub_t * 128` covers `n_blocks_in * 512` bytes.
            let g_tet = unsafe { g_body.add(sub_t * 128) };
            // SAFETY: `u_body + sub_t * 128` covers `n_blocks_in * 512` bytes.
            let u_tet = unsafe { u_body.add(sub_t * 128) };
            let g_sc = w_gate.tile_row_scales_4(t16, sub_t);
            let u_sc = w_up.tile_row_scales_4(t16, sub_t);
            let g_sm = w_gate.row_sums_4(r0);
            let u_sm = w_up.row_sums_4(r0);

            if ISA_MODE == UNIFIED_ISA_AVX512_VNNI {
                for lp in 0..p_chunk {
                    let p = p_start + lp;
                    let xp = &in_q_all[p * in_dim..(p + 1) * in_dim];
                    let dx = in_scales_all[p];
                    // SAFETY: `use_avx512vnni` and `in_u8_biased` verified at dispatch; `g_tet`, `u_tet`, `xp` validated at entry.
                    let (gd, ud) = unsafe {
                        (
                            vec_dot_unified_i8_row_4r_1t_vnni512(g_tet, g_sc, g_sm, xp, dx, n_blocks_in),
                            vec_dot_unified_i8_row_4r_1t_vnni512(u_tet, u_sc, u_sm, xp, dx, n_blocks_in),
                        )
                    };
                    let dst = lp * MC_128 + r_off_128;
                    for r in 0..4usize {
                        gate_chunk[dst + r] = gd[r];
                        up_chunk[dst + r] = ud[r];
                    }
                }
            } else if ISA_MODE == UNIFIED_ISA_AVX_VNNI {
                let mut lp = 0usize;
                while lp + 2 <= p_chunk {
                    let p = p_start + lp;
                    let x0 = &in_q_all[p * in_dim..(p + 1) * in_dim];
                    let x1 = &in_q_all[(p + 1) * in_dim..(p + 2) * in_dim];
                    let (dx0, dx1) = (in_scales_all[p], in_scales_all[p + 1]);
                    // SAFETY: `use_avxvnni && use_avx2` and `in_u8_biased` verified at dispatch; inputs validated at entry.
                    let (g_res, u_res) = unsafe {
                        (
                            gemm_ukernel_unified_i8_row_4r_2t_avxvnni(g_tet, g_sc, g_sm, x0, x1, dx0, dx1, n_blocks_in),
                            gemm_ukernel_unified_i8_row_4r_2t_avxvnni(u_tet, u_sc, u_sm, x0, x1, dx0, dx1, n_blocks_in),
                        )
                    };
                    let dst0 = lp * MC_128 + r_off_128;
                    let dst1 = (lp + 1) * MC_128 + r_off_128;
                    for r in 0..4usize {
                        gate_chunk[dst0 + r] = g_res[r][0];
                        up_chunk[dst0 + r] = u_res[r][0];
                        gate_chunk[dst1 + r] = g_res[r][1];
                        up_chunk[dst1 + r] = u_res[r][1];
                    }
                    lp += 2;
                }
                if lp < p_chunk {
                    let p = p_start + lp;
                    let xp = &in_q_all[p * in_dim..(p + 1) * in_dim];
                    let dx = in_scales_all[p];
                    // SAFETY: `use_avxvnni && use_avx2` and `in_u8_biased` verified at dispatch; inputs validated at entry.
                    let (gd, ud) = unsafe {
                        (
                            vec_dot_unified_i8_row_4r_1t_avxvnni(g_tet, g_sc, g_sm, xp, dx, n_blocks_in),
                            vec_dot_unified_i8_row_4r_1t_avxvnni(u_tet, u_sc, u_sm, xp, dx, n_blocks_in),
                        )
                    };
                    let dst = lp * MC_128 + r_off_128;
                    for r in 0..4usize {
                        gate_chunk[dst + r] = gd[r];
                        up_chunk[dst + r] = ud[r];
                    }
                }
            } else if ISA_MODE == UNIFIED_ISA_AVX2_SIGNED {
                let mut lp = 0usize;
                while lp + 2 <= p_chunk {
                    let p = p_start + lp;
                    let x0 = &in_q_all[p * in_dim..(p + 1) * in_dim];
                    let x1 = &in_q_all[(p + 1) * in_dim..(p + 2) * in_dim];
                    let (dx0, dx1) = (in_scales_all[p], in_scales_all[p + 1]);
                    // SAFETY: `!in_u8_biased && use_avx2` verified at dispatch; inputs validated at entry.
                    let (g_res, u_res) = unsafe {
                        (
                            gemm_ukernel_unified_i8_row_4r_2t_avx2(g_tet, g_sc, x0, x1, dx0, dx1, n_blocks_in),
                            gemm_ukernel_unified_i8_row_4r_2t_avx2(u_tet, u_sc, x0, x1, dx0, dx1, n_blocks_in),
                        )
                    };
                    let dst0 = lp * MC_128 + r_off_128;
                    let dst1 = (lp + 1) * MC_128 + r_off_128;
                    for r in 0..4usize {
                        gate_chunk[dst0 + r] = g_res[r][0];
                        up_chunk[dst0 + r] = u_res[r][0];
                        gate_chunk[dst1 + r] = g_res[r][1];
                        up_chunk[dst1 + r] = u_res[r][1];
                    }
                    lp += 2;
                }
                if lp < p_chunk {
                    let p = p_start + lp;
                    let xp = &in_q_all[p * in_dim..(p + 1) * in_dim];
                    let dx = in_scales_all[p];
                    // SAFETY: `!in_u8_biased && use_avx2` verified at dispatch; inputs validated at entry.
                    let (gd, ud) = unsafe {
                        (
                            vec_dot_unified_i8_row_4r_1t_avx2(g_tet, g_sc, xp, dx, n_blocks_in),
                            vec_dot_unified_i8_row_4r_1t_avx2(u_tet, u_sc, xp, dx, n_blocks_in),
                        )
                    };
                    let dst = lp * MC_128 + r_off_128;
                    for r in 0..4usize {
                        gate_chunk[dst + r] = gd[r];
                        up_chunk[dst + r] = ud[r];
                    }
                }
            } else {
                for lp in 0..p_chunk {
                    let p = p_start + lp;
                    let xp = &in_q_all[p * in_dim..(p + 1) * in_dim];
                    let dx = in_scales_all[p];
                    // SAFETY: `g_tet`, `u_tet`, and `xp` were validated at entry.
                    let (gd, ud) = unsafe {
                        (
                            vec_dot_unified_i8_row_4r_1t_scalar(g_tet, g_sc, g_sm, xp, dx, n_blocks_in, in_u8_biased),
                            vec_dot_unified_i8_row_4r_1t_scalar(u_tet, u_sc, u_sm, xp, dx, n_blocks_in, in_u8_biased),
                        )
                    };
                    let dst = lp * MC_128 + r_off_128;
                    for r in 0..4usize {
                        gate_chunk[dst + r] = gd[r];
                        up_chunk[dst + r] = ud[r];
                    }
                }
            }
        }
    }
}

pub fn matmul_fused_swiglu_fwht128_unified_g128(
    w_gate: &UnifiedI8RowWeights,
    w_up: &UnifiedI8RowWeights,
    scratch: &mut UnifiedActScratch,
    n_rows: usize,
    apply_fwht_wdown: bool,
    num_threads: usize,
) -> Result<(), GeruError> {
    if n_rows == 0 {
        return Ok(());
    }
    let in_dim = w_gate.in_dim;
    let d_ffn = w_gate.out_dim;
    if d_ffn % 128 != 0 || w_up.in_dim != in_dim || w_up.out_dim != d_ffn {
        return Err(GeruError::Custom(format!(
            "matmul_fused_swiglu_fwht128_unified_g128: geometry mismatch gate=[{in_dim},{d_ffn}] up=[{},{}]",
            w_up.in_dim, w_up.out_dim
        )));
    }
    validate_unified_i8_weights(w_gate, false)?;
    validate_unified_i8_weights(w_up, false)?;

    let in_is_pair = scratch.active_is_pair && n_rows >= 8 && unified_pair_supported();
    let in_padded_len = if in_is_pair {
        n_rows
            .div_ceil(8)
            .checked_mul(8)
            .ok_or_else(|| GeruError::Custom("matmul_fused_swiglu_fwht128_unified_g128 in_padded_len overflow".into()))?
    } else {
        n_rows
    };
    let in_pairs = if in_is_pair { Some(scratch.u8_pairs.as_slice()) } else { None };
    validate_unified_i8_act_row(
        in_dim,
        n_rows,
        in_padded_len,
        in_pairs,
        &scratch.q_bytes,
        &scratch.row_scales,
    )?;

    let out_is_pair = n_rows >= 8 && unified_pair_supported();
    let in_u8_biased = if in_is_pair { true } else { unified_vnni_u8_mode() };
    let out_u8_biased = if out_is_pair { true } else { unified_vnni_u8_mode() };

    let padded_rows = if out_is_pair {
        let p = n_rows
            .div_ceil(8)
            .checked_mul(8)
            .ok_or_else(|| GeruError::Custom("matmul_fused_swiglu_fwht128_unified_g128 padded_rows overflow".into()))?;
        let _ = (p / 2)
            .checked_mul(d_ffn / 128)
            .ok_or_else(|| GeruError::Custom("matmul_fused_swiglu_fwht128_unified_g128 g128_pairs overflow".into()))?;
        scratch.ensure_g128_pairs(n_rows, d_ffn)
    } else {
        let _ = n_rows
            .checked_mul(d_ffn)
            .ok_or_else(|| GeruError::Custom("matmul_fused_swiglu_fwht128_unified_g128 g128_q overflow".into()))?;
        scratch.ensure_g128_tokens(n_rows, d_ffn);
        n_rows
    };

    const MC_128: usize = 128;
    let chunk_tokens: usize = if !in_is_pair && !out_is_pair && n_rows >= 48 { 36 } else { 32 };
    const MAX_CHUNK_SCRATCH_ELEMS: usize = MC_128 * 36; // 4608 f32 = 18 KiB (TLS heap-backed, 0 stack chkstk)
    #[cfg(target_arch = "x86_64")]
    let use_avx2_3t = n_rows >= 48;

    let total_tiles = d_ffn / MC_128;
    let k_groups = d_ffn / 128;
    let n_blocks_in = w_gate.n_blocks();

    #[cfg(target_arch = "x86_64")]
    let in_pairs_addr = scratch.u8_pairs.as_ptr() as usize;
    #[cfg(target_arch = "x86_64")]
    let in_pairs_len = scratch.u8_pairs.len();
    let in_q_addr = scratch.q_bytes.as_ptr() as usize;
    let in_q_len = scratch.q_bytes.len();
    let in_scales_addr = scratch.row_scales.as_ptr() as usize;
    let in_scales_len = scratch.row_scales.len();

    #[cfg(target_arch = "x86_64")]
    let out_pairs_addr = scratch.g128_pairs.as_mut_ptr() as usize;
    let out_q_addr = scratch.g128_q_bytes.as_mut_ptr() as usize;
    let out_scales_addr = scratch.g128_scales.as_mut_ptr() as usize;

    #[cfg(target_arch = "x86_64")]
    let vnni = detect_vnni_path();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2();
    #[cfg(target_arch = "x86_64")]
    let use_fma = has_fma();
    #[cfg(target_arch = "x86_64")]
    let use_avxvnni = has_avxvnni();
    #[cfg(target_arch = "x86_64")]
    let use_avx512vnni = has_avx512vnni_vl();
    #[cfg(target_arch = "x86_64")]
    let use_pair_supported = unified_pair_supported();
    #[cfg(target_arch = "x86_64")]
    let tok_isa_mode = select_unified_i8_isa_mode_from(
        in_u8_biased, vnni, use_avx2, use_avxvnni, use_avx512vnni, true,
    );

    let run_tile_wave = |tile_idx: usize,
                         wave_start: usize,
                         wave_end: usize,
                         local_gate: &mut [f32],
                         local_up: &mut [f32],
                         acc_base_addr: usize| {
        let tile16_base = tile_idx * 8;
        #[cfg(not(target_arch = "x86_64"))]
        let _ = acc_base_addr;
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `in_pairs_addr` points to immutable `in_scratch.u8_pairs[..in_pairs_len]`.
        let in_pairs_all = unsafe { std::slice::from_raw_parts(in_pairs_addr as *const UnifiedU8PairBlock, in_pairs_len) };
        // SAFETY: `in_q_addr` points to immutable `in_scratch.q_bytes[..in_q_len]`.
        let in_q_all = unsafe { std::slice::from_raw_parts(in_q_addr as *const u8, in_q_len) };
        // SAFETY: `in_scales_addr` points to immutable `in_scratch.row_scales[..in_scales_len]`.
        let in_scales_all = unsafe { std::slice::from_raw_parts(in_scales_addr as *const f32, in_scales_len) };

        for p_start in (wave_start..wave_end).step_by(chunk_tokens) {
            let p_chunk = (wave_end - p_start).min(chunk_tokens);
            let gate_chunk = &mut local_gate[..p_chunk * MC_128];
            let up_chunk = &mut local_up[..p_chunk * MC_128];

            #[cfg(target_arch = "x86_64")]
            if in_is_pair && use_pair_supported {
                // Keep `sub16` outer to token-groups inside `CHUNK_TOKENS` so each 16-row
                // Gate+Up pair (32..80 KiB) stays warm in L2 across all 32 tokens, and fuse
                // Gate+Up xp loads (`4r_gate+4r_up x 6t`): single-slice (`kc=n_blocks_in`) when
                // `n_blocks_in <= 32` (Harrier <= 16 KiB) and `KC=20` when `n_blocks_in > 32` (Qwen3 29.75 KiB <= 32 KiB L1D).
                let chunk_padded = p_chunk.div_ceil(8) * 8;
                let n_pairs_chunk = chunk_padded / 2;
                let pair_start = p_start / 2;
                let kc_gateup = if n_blocks_in <= 32 { n_blocks_in } else { 20usize };
                const ACC_STRIDE_GU: usize = 384; // 24 ZMM * 16 i32 (192 gate + 192 up)
                let acc_base_mut = acc_base_addr as *mut i32;
                {
                    for sub16 in 0..8usize {
                        let t16 = tile16_base + sub16;
                        let r_in_128 = sub16 * 16;
                        // SAFETY: `t16 < total_tiles * 8` is within weight tile bounds.
                        let g_body = unsafe { w_gate.tile_body_ptr(t16) };
                        // SAFETY: `t16 < total_tiles * 8` is within weight tile bounds.
                        let u_body = unsafe { w_up.tile_body_ptr(t16) };
                        // SAFETY: Each 16-row tile interleaves 4 tetrads every 128 bytes.
                        let g_ptrs: [*const u8; 4] = std::array::from_fn(|s| unsafe { g_body.add(s * 128) });
                        // SAFETY: Each 16-row tile interleaves 4 tetrads every 128 bytes.
                        let u_ptrs: [*const u8; 4] = std::array::from_fn(|s| unsafe { u_body.add(s * 128) });
                        let g_scs: [[f32; 4]; 4] = std::array::from_fn(|s| w_gate.tile_row_scales_4(t16, s));
                        let u_scs: [[f32; 4]; 4] = std::array::from_fn(|s| w_up.tile_row_scales_4(t16, s));
                        let g_sms: [[i32; 4]; 4] = std::array::from_fn(|s| w_gate.row_sums_4(t16 * 16 + s * 4));
                        let u_sms: [[i32; 4]; 4] = std::array::from_fn(|s| w_up.row_sums_4(t16 * 16 + s * 4));

                        let mut local_pair = 0usize;
                        while local_pair < n_pairs_chunk {
                            let rem_pairs = n_pairs_chunk - local_pair;
                            let local_p_base = local_pair * 2;
                            if local_p_base >= p_chunk {
                                break;
                            }
                            let p_base = p_start + local_p_base;
                            let pair_off = (pair_start + local_pair) * n_blocks_in;
                            let pf_t0 = local_pair == 0;

                            if rem_pairs == 3 || (rem_pairs >= 6 && rem_pairs != 8) {
                                macro_rules! run_gateup_kslice {
                                    ($pf_mode:expr) => {{
                                        let mut kb = 0usize;
                                        while kb < n_blocks_in {
                                            let kc = kc_gateup.min(n_blocks_in - kb);
                                            let init_zero = kb == 0;
                                            let xp_off = pair_off + kb;
                                            let xp0 = &in_pairs_all[xp_off..xp_off + kc];
                                            let xp1 = &in_pairs_all[xp_off + n_blocks_in..xp_off + n_blocks_in + kc];
                                            let xp2 = &in_pairs_all[xp_off + 2 * n_blocks_in..xp_off + 2 * n_blocks_in + kc];
                                            // SAFETY: `use_pair_supported` guarantees AVX-512 VNNI+FMA; `acc_base_mut` is thread-local with `>= 4 * ACC_STRIDE_GU` `i32`s.
                                            unsafe {
                                                gemm_ukernel_unified_i8_row_gateup_4r_6t_vnni512_kslice_impl::<$pf_mode, true>(
                                                    g_ptrs[0], u_ptrs[0], xp0, xp1, xp2,
                                                    acc_base_mut, kc, kb, init_zero,
                                                );
                                                for sub_t in 1..4usize {
                                                    gemm_ukernel_unified_i8_row_gateup_4r_6t_vnni512_kslice_impl::<$pf_mode, false>(
                                                        g_ptrs[sub_t], u_ptrs[sub_t], xp0, xp1, xp2,
                                                        acc_base_mut.add(sub_t * ACC_STRIDE_GU), kc, kb, init_zero,
                                                    );
                                                }
                                            }
                                            kb += kc;
                                        }
                                    }};
                                }
                                if pf_t0 {
                                    run_gateup_kslice!(1);
                                } else {
                                    run_gateup_kslice!(0);
                                }
                                let dx6: [f32; 6] = in_scales_all[p_base..p_base + 6].try_into().unwrap();
                                let valid_toks = p_chunk.saturating_sub(local_p_base);
                                // SAFETY: `acc_base_mut` holds 4 tetrads x `ACC_STRIDE_GU` accumulators; `gate_chunk`/`up_chunk` hold `p_chunk * MC_128` `f32`s.
                                unsafe {
                                    finalize_unified_i8_row_gateup_4r_6t_to_chunks_avx512(
                                        acc_base_mut as *const i32,
                                        ACC_STRIDE_GU,
                                        &g_scs,
                                        &g_sms,
                                        &u_scs,
                                        &u_sms,
                                        &dx6,
                                        gate_chunk.as_mut_ptr().add(local_p_base * MC_128 + r_in_128),
                                        up_chunk.as_mut_ptr().add(local_p_base * MC_128 + r_in_128),
                                        MC_128,
                                        valid_toks,
                                    );
                                }
                                local_pair += 3;
                            } else {
                                // Tail `4` pairs (`8` tokens): share `xp0..xp3` across Gate & Up via `KC`-sliced `4r x 8t`
                                macro_rules! run_row_8t_kslice {
                                    ($pf_mode:expr) => {{
                                        let mut kb = 0usize;
                                        while kb < n_blocks_in {
                                            let kc = kc_gateup.min(n_blocks_in - kb);
                                            let init_zero = kb == 0;
                                            let xp_off = pair_off + kb;
                                            let xp0 = &in_pairs_all[xp_off..xp_off + kc];
                                            let xp1 = &in_pairs_all[xp_off + n_blocks_in..xp_off + n_blocks_in + kc];
                                            let xp2 = &in_pairs_all[xp_off + 2 * n_blocks_in..xp_off + 2 * n_blocks_in + kc];
                                            let xp3 = &in_pairs_all[xp_off + 3 * n_blocks_in..xp_off + 3 * n_blocks_in + kc];
                                            // SAFETY: `use_pair_supported` guarantees AVX-512 VNNI+FMA; `acc_base_mut` covers `8 * ZMM_ACC_ROWQ8_FLOATS` `i32`s.
                                            unsafe {
                                                gemm_ukernel_unified_i8_row_4r_8t_vnni512_kslice_impl::<$pf_mode, true>(
                                                    g_ptrs[0], xp0, xp1, xp2, xp3,
                                                    acc_base_mut, kc, kb, init_zero,
                                                );
                                                gemm_ukernel_unified_i8_row_4r_8t_vnni512_kslice_impl::<$pf_mode, false>(
                                                    u_ptrs[0], xp0, xp1, xp2, xp3,
                                                    acc_base_mut.add(4 * ZMM_ACC_ROWQ8_FLOATS), kc, kb, init_zero,
                                                );
                                                for sub_t in 1..4usize {
                                                    gemm_ukernel_unified_i8_row_4r_8t_vnni512_kslice_impl::<$pf_mode, false>(
                                                        g_ptrs[sub_t], xp0, xp1, xp2, xp3,
                                                        acc_base_mut.add(sub_t * ZMM_ACC_ROWQ8_FLOATS), kc, kb, init_zero,
                                                    );
                                                    gemm_ukernel_unified_i8_row_4r_8t_vnni512_kslice_impl::<$pf_mode, false>(
                                                        u_ptrs[sub_t], xp0, xp1, xp2, xp3,
                                                        acc_base_mut.add((4 + sub_t) * ZMM_ACC_ROWQ8_FLOATS), kc, kb, init_zero,
                                                    );
                                                }
                                            }
                                            kb += kc;
                                        }
                                    }};
                                }
                                if pf_t0 {
                                    run_row_8t_kslice!(1);
                                } else {
                                    run_row_8t_kslice!(0);
                                }
                                let dx8: [f32; 8] = in_scales_all[p_base..p_base + 8].try_into().unwrap();
                                let valid_toks = p_chunk.saturating_sub(local_p_base);
                                // SAFETY: `acc_base_mut` holds 8 tetrads x `ZMM_ACC_ROWQ8_FLOATS`; `gate_chunk`/`up_chunk` hold `p_chunk * MC_128` `f32`s.
                                unsafe {
                                    finalize_unified_i8_row_4r_8t_to_chunk_avx512(
                                        acc_base_mut as *const i32,
                                        ZMM_ACC_ROWQ8_FLOATS,
                                        &g_scs,
                                        &g_sms,
                                        &dx8,
                                        gate_chunk.as_mut_ptr().add(local_p_base * MC_128 + r_in_128),
                                        MC_128,
                                        valid_toks,
                                    );
                                    finalize_unified_i8_row_4r_8t_to_chunk_avx512(
                                        (acc_base_mut as *const i32).add(4 * ZMM_ACC_ROWQ8_FLOATS),
                                        ZMM_ACC_ROWQ8_FLOATS,
                                        &u_scs,
                                        &u_sms,
                                        &dx8,
                                        up_chunk.as_mut_ptr().add(local_p_base * MC_128 + r_in_128),
                                        MC_128,
                                        valid_toks,
                                    );
                                }
                                local_pair += 4;
                            }
                        }
                    }
                }
            } else if vnni == VnniPath::None && !in_u8_biased && use_avx2 {
                // SAFETY: `use_avx2` verified above; `tile16_base`, `in_q_all`, `in_scales_all`, and chunk buffers are bounds-checked.
                unsafe {
                    swiglu_gate_up_chunk_avx2(
                        w_gate,
                        w_up,
                        tile16_base,
                        in_q_all,
                        in_scales_all,
                        in_dim,
                        n_blocks_in,
                        p_start,
                        p_chunk,
                        use_avx2_3t,
                        gate_chunk,
                        up_chunk,
                    );
                }
            } else {
                // Token-major AVX-512 VNNI 4r*1t / AVX-VNNI / AVX2 / scalar (hoisted above sub16)
                match tok_isa_mode {
                    UNIFIED_ISA_AVX512_VNNI => swiglu_gate_up_chunk_tok_x86::<MC_128, UNIFIED_ISA_AVX512_VNNI>(
                        w_gate, w_up, tile16_base, in_q_all, in_scales_all, in_dim, n_blocks_in, p_start, p_chunk, in_u8_biased, gate_chunk, up_chunk,
                    ),
                    UNIFIED_ISA_AVX_VNNI => swiglu_gate_up_chunk_tok_x86::<MC_128, UNIFIED_ISA_AVX_VNNI>(
                        w_gate, w_up, tile16_base, in_q_all, in_scales_all, in_dim, n_blocks_in, p_start, p_chunk, in_u8_biased, gate_chunk, up_chunk,
                    ),
                    UNIFIED_ISA_AVX2_SIGNED => swiglu_gate_up_chunk_tok_x86::<MC_128, UNIFIED_ISA_AVX2_SIGNED>(
                        w_gate, w_up, tile16_base, in_q_all, in_scales_all, in_dim, n_blocks_in, p_start, p_chunk, in_u8_biased, gate_chunk, up_chunk,
                    ),
                    _ => swiglu_gate_up_chunk_tok_x86::<MC_128, UNIFIED_ISA_SCALAR>(
                        w_gate, w_up, tile16_base, in_q_all, in_scales_all, in_dim, n_blocks_in, p_start, p_chunk, in_u8_biased, gate_chunk, up_chunk,
                    ),
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = in_is_pair;
                for sub16 in 0..8usize {
                    let t16 = tile16_base + sub16;
                    let r_in_128 = sub16 * 16;
                    // SAFETY: `t16 < total_tiles * 8` is within weight tile bounds.
                    let g_body = unsafe { w_gate.tile_body_ptr(t16) };
                    // SAFETY: `t16 < total_tiles * 8` is within weight tile bounds.
                    let u_body = unsafe { w_up.tile_body_ptr(t16) };
                    for sub_t in 0..4usize {
                        let r0 = t16 * 16 + sub_t * 4;
                        let r_off_128 = r_in_128 + sub_t * 4;
                        // SAFETY: Each 16-row tile interleaves 4 tetrads every 128 bytes.
                        let g_tet = unsafe { g_body.add(sub_t * 128) };
                        // SAFETY: Each 16-row tile interleaves 4 tetrads every 128 bytes.
                        let u_tet = unsafe { u_body.add(sub_t * 128) };
                        let g_sc = w_gate.tile_row_scales_4(t16, sub_t);
                        let u_sc = w_up.tile_row_scales_4(t16, sub_t);
                        let g_sm = w_gate.row_sums_4(r0);
                        let u_sm = w_up.row_sums_4(r0);
                        for lp in 0..p_chunk {
                            let p = p_start + lp;
                            let xp = &in_q_all[p * in_dim..(p + 1) * in_dim];
                            let dx = in_scales_all[p];
                            // SAFETY: `g_tet`, `u_tet`, and `xp` were validated at entry.
                            let (gd, ud) = unsafe {
                                (
                                    vec_dot_unified_i8_row_4r_1t_scalar(g_tet, g_sc, g_sm, xp, dx, n_blocks_in, in_u8_biased),
                                    vec_dot_unified_i8_row_4r_1t_scalar(u_tet, u_sc, u_sm, xp, dx, n_blocks_in, in_u8_biased),
                                )
                            };
                            let dst = lp * MC_128 + r_off_128;
                            for r in 0..4usize {
                                gate_chunk[dst + r] = gd[r];
                                up_chunk[dst + r] = ud[r];
                            }
                        }
                    }
                }
            }

            // Epilogue: in-register SiLU(gate)*up + optional FWHT-128 + group128 quantize
            if out_is_pair {
                #[cfg(target_arch = "x86_64")]
                {
                    // SAFETY: `out_is_pair` ensures AVX-512F/BW/VL+FMA and disjoint pair-block ownership for `tile_idx` over `p_start..p_start+p_chunk`.
                    unsafe {
                        swiglu_fwht128_quantize_g128_chunk_pairs_avx512(
                            gate_chunk.as_ptr(),
                            up_chunk.as_ptr(),
                            p_chunk,
                            MC_128,
                            apply_fwht_wdown,
                            out_pairs_addr as *mut UnifiedG128PairBlock,
                            p_start,
                            k_groups,
                            tile_idx,
                        );
                    }
                }
            } else {
                #[cfg(target_arch = "x86_64")]
                if use_avx512vnni && use_fma {
                    // SAFETY: AVX-512F/BW/VL+FMA checked above; `tile_idx` owns disjoint 128-elem columns across `p_start..p_start+p_chunk`.
                    unsafe {
                        swiglu_fwht128_quantize_g128_chunk_tokens_avx512(
                            gate_chunk.as_ptr(),
                            up_chunk.as_ptr(),
                            p_chunk,
                            MC_128,
                            apply_fwht_wdown,
                            out_q_addr as *mut u8,
                            out_scales_addr as *mut f32,
                            p_start,
                            d_ffn,
                            k_groups,
                            tile_idx,
                        );
                    }
                    continue;
                }
                for lp in 0..p_chunk {
                    let p = p_start + lp;
                    let g_tok = &gate_chunk[lp * MC_128..(lp + 1) * MC_128];
                    let u_tok = &up_chunk[lp * MC_128..(lp + 1) * MC_128];
                    // SAFETY: `(p, tile_idx)` exclusively owns this 128-byte block in `g128_q_bytes`.
                    let dst_q = unsafe {
                        std::slice::from_raw_parts_mut(
                            (out_q_addr as *mut u8).add(p * d_ffn + tile_idx * 128),
                            128,
                        )
                    };
                    let d = {
                        #[cfg(target_arch = "x86_64")]
                        if use_avx2 && use_fma {
                            // SAFETY: `use_avx2 && use_fma` checked above; `g_tok`, `u_tok`, and `dst_q` each cover 128 elements.
                            unsafe {
                                swiglu_fwht128_quantize_g128_tok_avx2(
                                    g_tok.as_ptr(),
                                    u_tok.as_ptr(),
                                    apply_fwht_wdown,
                                    dst_q,
                                    out_u8_biased,
                                )
                            }
                        } else {
                            swiglu_fwht128_quantize_g128_tok_scalar(
                                g_tok, u_tok, apply_fwht_wdown, dst_q, out_u8_biased,
                            )
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            swiglu_fwht128_quantize_g128_tok_scalar(
                                g_tok, u_tok, apply_fwht_wdown, dst_q, out_u8_biased,
                            )
                        }
                    };
                    // SAFETY: `(p, tile_idx)` scale slot in `g128_scales` is exclusively owned by this task.
                    unsafe { *(out_scales_addr as *mut f32).add(p * k_groups + tile_idx) = d };
                }
            }
        }
    };

    if num_threads <= 1 || (total_tiles <= 1 && n_rows < 32) {
        SWIGLU_CHUNK_SCRATCH_TLS.with(|cell| {
            // SAFETY: Single-threaded TLS cell; mutable borrow does not escape this closure.
            let opt = unsafe { &mut *cell.get() };
            let (local_gate, local_up) = opt.get_or_insert_with(|| {
                (vec![0.0f32; MAX_CHUNK_SCRATCH_ELEMS], vec![0.0f32; MAX_CHUNK_SCRATCH_ELEMS])
            });
            // SAFETY: `ROWQ8_WIDE_K_ACC_TLS` is thread-local and only accessed sequentially per task.
            let acc_addr = ROWQ8_WIDE_K_ACC_TLS.with(|acell| unsafe { (*acell.get()).0.as_mut_ptr() as usize });
            for tile_idx in 0..total_tiles {
                run_tile_wave(tile_idx, 0, n_rows, local_gate, local_up, acc_addr);
            }
        });
    } else {
        let workers = global_thread_pool().effective_worker_count(num_threads).min(MAX_STACK_TASKS);
        let total_gateup_bytes = 2usize.saturating_mul(d_ffn).saturating_mul(in_dim);
        let rem_tiles = total_tiles % workers;
        #[cfg(target_arch = "x86_64")]
        let avx2_split_ok = !out_is_pair && !in_u8_biased && detect_vnni_path() == VnniPath::None && has_avx2();
        #[cfg(not(target_arch = "x86_64"))]
        let avx2_split_ok = false;
        // If `total_tiles` leaves a small remainder (e.g. Qwen3-4B 76 tiles % 8 = 4), split ONLY
        // those remainder tiles across token waves so all workers finish in lockstep with minimal extra weight read.
        let (full_tiles, split_rem_tiles, split_mid, split_k) = if total_gateup_bytes > 12 * 1024 * 1024
            && out_is_pair
            && rem_tiles > 0
            && rem_tiles * 2 <= workers
            && n_rows >= 32
        {
            let half_tok = ((n_rows / 2) + 7) & !7;
            if half_tok > 0 && half_tok < n_rows {
                (total_tiles - rem_tiles, rem_tiles, half_tok, 2usize)
            } else {
                (total_tiles, 0, n_rows, 1usize)
            }
        } else if avx2_split_ok {
            let (full, rem, k, _) = avx2_remainder_split(workers, total_tiles, n_rows, 24);
            (full, rem, 0usize, k)
        } else {
            (total_tiles, 0, n_rows, 1usize)
        };

        let (total_work, wave_tokens) = if split_rem_tiles > 0 {
            (full_tiles + split_k * split_rem_tiles, n_rows)
        } else {
            let wt = if total_gateup_bytes <= 12 * 1024 * 1024
                && n_rows >= 32
                && (n_rows >= 128 || total_tiles < 2 * workers || rem_tiles > 0)
                && total_tiles < 4 * workers
            {
                if n_rows >= 256 { 128 } else { ((n_rows / 2).max(16) + 15) & !15 }
            } else if out_is_pair && n_rows >= 256 && total_tiles < 8 * workers {
                256
            } else {
                n_rows
            };
            let n_waves = n_rows.div_ceil(wt);
            (n_waves * total_tiles, wt)
        };
        let next = AtomicUsize::new(0);
        let workers = workers.min(total_work);
        let mut tasks: [Option<_>; MAX_STACK_TASKS] = std::array::from_fn(|_| None);
        for slot in tasks.iter_mut().take(workers) {
            let next_ref = &next;
            *slot = Some(move || {
                SWIGLU_CHUNK_SCRATCH_TLS.with(|cell| {
                    // SAFETY: Thread-local scratch cell is accessed exclusively on this worker thread without reentrancy.
                    let opt = unsafe { &mut *cell.get() };
                    let (local_gate, local_up) = opt.get_or_insert_with(|| {
                        (vec![0.0f32; MAX_CHUNK_SCRATCH_ELEMS], vec![0.0f32; MAX_CHUNK_SCRATCH_ELEMS])
                    });
                    // SAFETY: `ROWQ8_WIDE_K_ACC_TLS` is thread-local and accessed exclusively inside each `run_tile_wave` call.
                    let acc_addr = ROWQ8_WIDE_K_ACC_TLS.with(|acell| unsafe { (*acell.get()).0.as_mut_ptr() as usize });
                    loop {
                        let work_idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if work_idx >= total_work {
                            break;
                        }
                        if split_rem_tiles > 0 {
                            if work_idx < full_tiles {
                                run_tile_wave(work_idx, 0, n_rows, local_gate, local_up, acc_addr);
                            } else {
                                let rem_idx = work_idx - full_tiles;
                                let tile_idx = full_tiles + (rem_idx % split_rem_tiles);
                                let wave_idx = rem_idx / split_rem_tiles;
                                let (w_start, w_end) = if split_mid > 0 {
                                    if wave_idx == 0 { (0, split_mid) } else { (split_mid, n_rows) }
                                } else {
                                    token_slice_bounds(n_rows, split_k, wave_idx)
                                };
                                run_tile_wave(tile_idx, w_start, w_end, local_gate, local_up, acc_addr);
                            }
                        } else {
                            let wave_idx = work_idx / total_tiles;
                            let tile_idx = work_idx % total_tiles;
                            let w_start = wave_idx * wave_tokens;
                            let w_end = (w_start + wave_tokens).min(n_rows);
                            run_tile_wave(tile_idx, w_start, w_end, local_gate, local_up, acc_addr);
                        }
                    }
                });
            });
        }
        global_thread_pool().execute_batch_scoped_slice(&mut tasks[..workers])?;
    }

    if out_is_pair {
        let real_pairs = (n_rows + 1) / 2;
        let padded_pairs = padded_rows / 2;
        for p in real_pairs..padded_pairs {
            let base = p * k_groups;
            for g in 0..k_groups {
                scratch.g128_pairs[base + g] = UnifiedG128PairBlock::default();
            }
        }
    }
    Ok(())
}

// UnifiedI8RowG128Aux (11, W_down) GEMM + In-Place Residual Dispatcher

/// # Safety
///
/// Requires AVX2 support. `tet_slice_ptr` must cover `g_len * 2048` readable bytes, `p0..p2`
/// must cover `g_len * 128` bytes, and `dx0..dx2` must cover `g_len` `f32` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn accum_unified_i8_g128_4r_3t_avx2_kslice(
    tet_slice_ptr: *const u8,
    p0: *const u8,
    p1: *const u8,
    p2: *const u8,
    dx0: *const f32,
    dx1: *const f32,
    dx2: *const f32,
    g_len: usize,
    acc0_buf: &mut [f32; 4],
    acc1_buf: &mut [f32; 4],
    acc2_buf: &mut [f32; 4],
    init_zero: bool,
) {
    let (mut acc0, mut acc1, mut acc2) = if init_zero {
        (_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps())
    } else {
        // SAFETY: `acc*_buf` are `[f32; 4]` (16 readable bytes each).
        unsafe {
            (
                _mm_loadu_ps(acc0_buf.as_ptr()),
                _mm_loadu_ps(acc1_buf.as_ptr()),
                _mm_loadu_ps(acc2_buf.as_ptr()),
            )
        }
    };
    for g in 0..g_len {
        // SAFETY: Caller guarantees `g_len` bounds on `tet_slice_ptr`, `p0..p2`, and `dx0..dx2`; AVX2 enabled via `#[target_feature]`.
        let (c, sdx0, sdx1, sdx2) = unsafe {
            (
                unified_i8_4r_3t_avx2_i32_block(
                    tet_slice_ptr.add(g * 2048),
                    p0.add(g * 128),
                    p1.add(g * 128),
                    p2.add(g * 128),
                    4,
                ),
                *dx0.add(g),
                *dx1.add(g),
                *dx2.add(g),
            )
        };
        // SAFETY: AVX2 is enabled via `#[target_feature]` on this function.
        let s0 = unsafe { hsum_4r_i32_avx2(c[0][0], c[1][0], c[2][0], c[3][0]) };
        // SAFETY: AVX2 is enabled via `#[target_feature]` on this function.
        let s1 = unsafe { hsum_4r_i32_avx2(c[0][1], c[1][1], c[2][1], c[3][1]) };
        // SAFETY: AVX2 is enabled via `#[target_feature]` on this function.
        let s2 = unsafe { hsum_4r_i32_avx2(c[0][2], c[1][2], c[2][2], c[3][2]) };
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_cvtepi32_ps(s0), _mm_set1_ps(sdx0)));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_cvtepi32_ps(s1), _mm_set1_ps(sdx1)));
        acc2 = _mm_add_ps(acc2, _mm_mul_ps(_mm_cvtepi32_ps(s2), _mm_set1_ps(sdx2)));
    }
    // SAFETY: `acc*_buf` are `[f32; 4]` (16 writable bytes each).
    unsafe {
        _mm_storeu_ps(acc0_buf.as_mut_ptr(), acc0);
        _mm_storeu_ps(acc1_buf.as_mut_ptr(), acc1);
        _mm_storeu_ps(acc2_buf.as_mut_ptr(), acc2);
    }
}

/// # Safety
///
/// Requires AVX2 support. `tet_slice_ptr` must cover `g_len * 2048` readable bytes, `p0..p1`
/// must cover `g_len * 128` bytes, and `dx0..dx1` must cover `g_len` `f32` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn accum_unified_i8_g128_4r_2t_avx2_kslice(
    tet_slice_ptr: *const u8,
    p0: *const u8,
    p1: *const u8,
    dx0: *const f32,
    dx1: *const f32,
    g_len: usize,
    acc0_buf: &mut [f32; 4],
    acc1_buf: &mut [f32; 4],
    init_zero: bool,
) {
    let (mut acc0, mut acc1) = if init_zero {
        (_mm_setzero_ps(), _mm_setzero_ps())
    } else {
        // SAFETY: `acc0_buf` and `acc1_buf` are `[f32; 4]` (16 readable bytes each).
        unsafe { (_mm_loadu_ps(acc0_buf.as_ptr()), _mm_loadu_ps(acc1_buf.as_ptr())) }
    };
    for g in 0..g_len {
        // SAFETY: Caller guarantees `g_len` bounds on `tet_slice_ptr`, `p0..p1`, and `dx0..dx1`; AVX2 enabled via `#[target_feature]`.
        let (c, sdx0, sdx1) = unsafe {
            (
                unified_i8_4r_2t_avx2_i32_block(
                    tet_slice_ptr.add(g * 2048),
                    p0.add(g * 128),
                    p1.add(g * 128),
                    4,
                ),
                *dx0.add(g),
                *dx1.add(g),
            )
        };
        // SAFETY: AVX2 is enabled via `#[target_feature]` on this function.
        let s0 = unsafe { hsum_4r_i32_avx2(c[0][0], c[1][0], c[2][0], c[3][0]) };
        // SAFETY: AVX2 is enabled via `#[target_feature]` on this function.
        let s1 = unsafe { hsum_4r_i32_avx2(c[0][1], c[1][1], c[2][1], c[3][1]) };
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_cvtepi32_ps(s0), _mm_set1_ps(sdx0)));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_cvtepi32_ps(s1), _mm_set1_ps(sdx1)));
    }
    // SAFETY: `acc0_buf` and `acc1_buf` are `[f32; 4]` (16 writable bytes each).
    unsafe {
        _mm_storeu_ps(acc0_buf.as_mut_ptr(), acc0);
        _mm_storeu_ps(acc1_buf.as_mut_ptr(), acc1);
    }
}

/// # Safety
///
/// Requires AVX2 support. `tile_body` must cover 4 tetrads (`k_groups * 2048` bytes each), `x_q`/`x_scales`
/// must cover `p_end * in_dim` and `p_end * k_groups`, and `out_buf` must be writable across disjoint rows `row_base_tile..row_base_tile+16`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_unified_i8_g128_tile_avx2_impl<const ACCUMULATE: bool, const HAS_MAP: bool>(
    tile_body: *const u8,
    row_scales: [[f32; 4]; 4],
    biases: [[f32; 4]; 4],
    x_q: &[u8],
    x_scales: &[f32],
    in_dim: usize,
    k_groups: usize,
    n_rows: usize,
    p_start: usize,
    p_end: usize,
    row_base_tile: usize,
    out_dim: usize,
    out_buf: DisjointOutputBuffer,
    acc_map: Option<&[usize]>,
) {
    let p_len = p_end.saturating_sub(p_start);
    if p_len == 0 {
        return;
    }
    assert!(p_end <= n_rows && x_q.len() >= p_end * in_dim && x_scales.len() >= p_end * k_groups);
    let x_ptr = x_q.as_ptr();
    let xs_ptr = x_scales.as_ptr();
    // SAFETY: `tile_body` has 4 tetrads interleaved every 128 bytes.
    let tetrad_ptrs: [*const u8; 4] = std::array::from_fn(|sub_t| unsafe { tile_body.add(sub_t * 128) });
    const KC_GROUPS: usize = 16;

    if k_groups > KC_GROUPS {
        let use_3t = p_len >= 48;
        let chunk_t: usize = if use_3t { 36 } else { 32 };
        let mut p_base = p_start;
        while p_base < p_end {
            let p_chunk = (p_end - p_base).min(chunk_t);
            let lp_triples = if use_3t { (p_chunk / 3) * 3 } else { 0 };
            let lp_pairs = lp_triples + ((p_chunk - lp_triples) / 2) * 2;
            for sub_t in 0..4usize {
                let r0 = row_base_tile + sub_t * 4;
                let bias4 = biases[sub_t];
                let tet = tetrad_ptrs[sub_t];
                let scs = row_scales[sub_t];
                if lp_pairs > 0 {
                    let mut acc = [[0.0f32; 4]; 36];
                    let mut g_base = 0usize;
                    while g_base < k_groups {
                        let g_len = KC_GROUPS.min(k_groups - g_base);
                        let init_zero = g_base == 0;
                        // SAFETY: `g_base < k_groups` and `tet` covers `k_groups * 2048` bytes.
                        let tet_slice = unsafe { tet.add(g_base * 2048) };
                        let mut lp = 0usize;
                        if use_3t {
                            while lp + 3 <= p_chunk {
                                let p0 = p_base + lp;
                                let (a0_slice, rest) = acc[lp..lp + 3].split_at_mut(1);
                                let (a1_slice, a2_slice) = rest.split_at_mut(1);
                                // SAFETY: `p0 + 3 <= p_end` and `g_base + g_len <= k_groups` verified above; AVX2 enabled via `#[target_feature]`.
                                unsafe {
                                    accum_unified_i8_g128_4r_3t_avx2_kslice(
                                        tet_slice,
                                        x_ptr.add(p0 * in_dim + g_base * 128),
                                        x_ptr.add((p0 + 1) * in_dim + g_base * 128),
                                        x_ptr.add((p0 + 2) * in_dim + g_base * 128),
                                        xs_ptr.add(p0 * k_groups + g_base),
                                        xs_ptr.add((p0 + 1) * k_groups + g_base),
                                        xs_ptr.add((p0 + 2) * k_groups + g_base),
                                        g_len,
                                        &mut a0_slice[0],
                                        &mut a1_slice[0],
                                        &mut a2_slice[0],
                                        init_zero,
                                    );
                                }
                                lp += 3;
                            }
                        }
                        while lp + 2 <= p_chunk {
                            let p0 = p_base + lp;
                            let (a0_slice, a1_slice) = acc[lp..lp + 2].split_at_mut(1);
                            // SAFETY: `p0 + 2 <= p_end` and `g_base + g_len <= k_groups` verified above; AVX2 enabled via `#[target_feature]`.
                            unsafe {
                                accum_unified_i8_g128_4r_2t_avx2_kslice(
                                    tet_slice,
                                    x_ptr.add(p0 * in_dim + g_base * 128),
                                    x_ptr.add((p0 + 1) * in_dim + g_base * 128),
                                    xs_ptr.add(p0 * k_groups + g_base),
                                    xs_ptr.add((p0 + 1) * k_groups + g_base),
                                    g_len,
                                    &mut a0_slice[0],
                                    &mut a1_slice[0],
                                    init_zero,
                                );
                            }
                            lp += 2;
                        }
                        g_base += g_len;
                    }
                    // SAFETY: `scs` is a `[f32; 4]` array (16 readable bytes).
                    let v_sw = unsafe { _mm_loadu_ps(scs.as_ptr()) };
                    // SAFETY: `bias4` is a `[f32; 4]` array (16 readable bytes).
                    let v_bias = unsafe { _mm_loadu_ps(bias4.as_ptr()) };
                    for (lp, a_buf) in acc[..lp_pairs].iter().enumerate() {
                        let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>(p_base + lp, acc_map);
                        // SAFETY: `p_base + lp < n_rows`, tile owns disjoint rows `r0..r0+4`, AVX2 verified via `#[target_feature]`.
                        unsafe {
                            let base = dst_p * out_dim + r0;
                            debug_assert!(base + 4 <= out_buf.len);
                            let ptr = out_buf.ptr.add(base);
                            let sum = _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(a_buf.as_ptr()), v_sw), v_bias);
                            if ACCUMULATE {
                                _mm_storeu_ps(ptr, _mm_add_ps(_mm_loadu_ps(ptr), sum));
                            } else {
                                _mm_storeu_ps(ptr, sum);
                            }
                        }
                    }
                }
                if lp_pairs < p_chunk {
                    let p = p_base + lp_pairs;
                    // SAFETY: `p < p_end` verified above; AVX2 enabled via `#[target_feature]`.
                    let d = unsafe {
                        let xp = std::slice::from_raw_parts(x_ptr.add(p * in_dim), in_dim);
                        let dx = std::slice::from_raw_parts(xs_ptr.add(p * k_groups), k_groups);
                        vec_dot_unified_i8_g128_4r_1t_avx2(tet, scs, xp, dx, k_groups)
                    };
                    let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>(p, acc_map);
                    // SAFETY: `p < n_rows` and tile owns disjoint rows `r0..r0+4`.
                    unsafe {
                        store_unified_4r_x86::<ACCUMULATE>(out_buf, dst_p, out_dim, r0, d, bias4);
                    }
                }
            }
            p_base += p_chunk;
        }
    } else if p_len >= 48 {
        let mut p_base = p_start;
        while p_base < p_end {
            let chunk_end = (p_base + 36).min(p_end);
            for sub_t in 0..4usize {
                let r0 = row_base_tile + sub_t * 4;
                let bias4 = biases[sub_t];
                let tet = tetrad_ptrs[sub_t];
                let scs = row_scales[sub_t];
                let mut p = p_base;
                while p + 3 <= chunk_end {
                    // SAFETY: `p + 3 <= chunk_end <= p_end` verified above; AVX2 enabled via `#[target_feature]`.
                    let res = unsafe {
                        let x0 = std::slice::from_raw_parts(x_ptr.add(p * in_dim), in_dim);
                        let x1 = std::slice::from_raw_parts(x_ptr.add((p + 1) * in_dim), in_dim);
                        let x2 = std::slice::from_raw_parts(x_ptr.add((p + 2) * in_dim), in_dim);
                        let dx0 = std::slice::from_raw_parts(xs_ptr.add(p * k_groups), k_groups);
                        let dx1 = std::slice::from_raw_parts(xs_ptr.add((p + 1) * k_groups), k_groups);
                        let dx2 = std::slice::from_raw_parts(xs_ptr.add((p + 2) * k_groups), k_groups);
                        gemm_ukernel_unified_i8_g128_4r_3t_avx2(tet, scs, x0, x1, x2, dx0, dx1, dx2, k_groups)
                    };
                    for t in 0..3usize {
                        let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>(p + t, acc_map);
                        // SAFETY: `p + t < n_rows` and tile owns disjoint rows `r0..r0+4`.
                        unsafe {
                            store_unified_4r_x86::<ACCUMULATE>(
                                out_buf, dst_p, out_dim, r0,
                                [res[0][t], res[1][t], res[2][t], res[3][t]], bias4,
                            );
                        }
                    }
                    p += 3;
                }
                if p + 2 <= chunk_end {
                    // SAFETY: `p + 2 <= chunk_end <= p_end` verified above; AVX2 enabled via `#[target_feature]`.
                    let res = unsafe {
                        let x0 = std::slice::from_raw_parts(x_ptr.add(p * in_dim), in_dim);
                        let x1 = std::slice::from_raw_parts(x_ptr.add((p + 1) * in_dim), in_dim);
                        let dx0 = std::slice::from_raw_parts(xs_ptr.add(p * k_groups), k_groups);
                        let dx1 = std::slice::from_raw_parts(xs_ptr.add((p + 1) * k_groups), k_groups);
                        gemm_ukernel_unified_i8_g128_4r_2t_avx2(tet, scs, x0, x1, dx0, dx1, k_groups)
                    };
                    for t in 0..2usize {
                        let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>(p + t, acc_map);
                        // SAFETY: `p + t < n_rows` and tile owns disjoint rows `r0..r0+4`.
                        unsafe {
                            store_unified_4r_x86::<ACCUMULATE>(
                                out_buf, dst_p, out_dim, r0,
                                [res[0][t], res[1][t], res[2][t], res[3][t]], bias4,
                            );
                        }
                    }
                    p += 2;
                }
                if p < chunk_end {
                    // SAFETY: `p < chunk_end <= p_end` verified above; AVX2 enabled via `#[target_feature]`.
                    let d = unsafe {
                        let xp = std::slice::from_raw_parts(x_ptr.add(p * in_dim), in_dim);
                        let dx = std::slice::from_raw_parts(xs_ptr.add(p * k_groups), k_groups);
                        vec_dot_unified_i8_g128_4r_1t_avx2(tet, scs, xp, dx, k_groups)
                    };
                    let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>(p, acc_map);
                    // SAFETY: `p < n_rows` and tile owns disjoint rows `r0..r0+4`.
                    unsafe {
                        store_unified_4r_x86::<ACCUMULATE>(out_buf, dst_p, out_dim, r0, d, bias4);
                    }
                }
            }
            p_base = chunk_end;
        }
    } else {
        for sub_t in 0..4usize {
            let r0 = row_base_tile + sub_t * 4;
            let bias4 = biases[sub_t];
            let tet = tetrad_ptrs[sub_t];
            let scs = row_scales[sub_t];
            let mut p = p_start;
            while p + 2 <= p_end {
                // SAFETY: `p + 2 <= p_end` verified above; AVX2 enabled via `#[target_feature]`.
                let res = unsafe {
                    let x0 = std::slice::from_raw_parts(x_ptr.add(p * in_dim), in_dim);
                    let x1 = std::slice::from_raw_parts(x_ptr.add((p + 1) * in_dim), in_dim);
                    let dx0 = std::slice::from_raw_parts(xs_ptr.add(p * k_groups), k_groups);
                    let dx1 = std::slice::from_raw_parts(xs_ptr.add((p + 1) * k_groups), k_groups);
                    gemm_ukernel_unified_i8_g128_4r_2t_avx2(tet, scs, x0, x1, dx0, dx1, k_groups)
                };
                for t in 0..2usize {
                    let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>(p + t, acc_map);
                    // SAFETY: `p + t < n_rows` and tile owns disjoint rows `r0..r0+4`.
                    unsafe {
                        store_unified_4r_x86::<ACCUMULATE>(
                            out_buf, dst_p, out_dim, r0,
                            [res[0][t], res[1][t], res[2][t], res[3][t]], bias4,
                        );
                    }
                }
                p += 2;
            }
            if p < p_end {
                // SAFETY: `p < p_end` verified above; AVX2 enabled via `#[target_feature]`.
                let d = unsafe {
                    let xp = std::slice::from_raw_parts(x_ptr.add(p * in_dim), in_dim);
                    let dx = std::slice::from_raw_parts(xs_ptr.add(p * k_groups), k_groups);
                    vec_dot_unified_i8_g128_4r_1t_avx2(tet, scs, xp, dx, k_groups)
                };
                let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>(p, acc_map);
                // SAFETY: `p < n_rows` and tile owns disjoint rows `r0..r0+4`.
                unsafe {
                    store_unified_4r_x86::<ACCUMULATE>(out_buf, dst_p, out_dim, r0, d, bias4);
                }
            }
        }
    }
}

/// # Safety
///
/// Matches `eval_unified_i8_g128_tile_avx2_impl` preconditions and requires AVX2 support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_unified_i8_g128_tile_avx2(
    tile_body: *const u8,
    row_scales: [[f32; 4]; 4],
    biases: [[f32; 4]; 4],
    x_q: &[u8],
    x_scales: &[f32],
    in_dim: usize,
    k_groups: usize,
    n_rows: usize,
    p_start: usize,
    p_end: usize,
    row_base_tile: usize,
    out_dim: usize,
    out_buf: DisjointOutputBuffer,
    accumulate: bool,
    acc_map: Option<&[usize]>,
) {
    // SAFETY: Caller guarantees `eval_unified_i8_g128_tile_avx2` contract and AVX2.
    unsafe {
        match (accumulate, acc_map.is_some()) {
            (false, _)    => eval_unified_i8_g128_tile_avx2_impl::<false, false>(tile_body, row_scales, biases, x_q, x_scales, in_dim, k_groups, n_rows, p_start, p_end, row_base_tile, out_dim, out_buf, acc_map),
            (true, false) => eval_unified_i8_g128_tile_avx2_impl::<true, false>(tile_body, row_scales, biases, x_q, x_scales, in_dim, k_groups, n_rows, p_start, p_end, row_base_tile, out_dim, out_buf, acc_map),
            (true, true)  => eval_unified_i8_g128_tile_avx2_impl::<true, true>(tile_body, row_scales, biases, x_q, x_scales, in_dim, k_groups, n_rows, p_start, p_end, row_base_tile, out_dim, out_buf, acc_map),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_unified_i8_g128_tile_range(
    w: &UnifiedI8RowWeights,
    tile_idx: usize,
    n_rows: usize,
    p_start: usize,
    p_end: usize,
    x_q: &[u8],
    x_scales: &[f32],
    out_buf: DisjointOutputBuffer,
    bias: Option<&[f32]>,
    accumulate: bool,
    acc_map: Option<&[usize]>,
) {
    let row_base_tile = tile_idx * 16;
    // SAFETY: Caller guarantees `tile_idx < w.out_dim / 16`.
    let tile_body = unsafe { w.tile_body_ptr(tile_idx) };
    let row_scales: [[f32; 4]; 4] = std::array::from_fn(|sub_t| w.tile_row_scales_4(tile_idx, sub_t));
    let biases: [[f32; 4]; 4] = std::array::from_fn(|sub_t| {
        let r0 = row_base_tile + sub_t * 4;
        [
            bias.and_then(|b| b.get(r0).copied()).unwrap_or(0.0),
            bias.and_then(|b| b.get(r0 + 1).copied()).unwrap_or(0.0),
            bias.and_then(|b| b.get(r0 + 2).copied()).unwrap_or(0.0),
            bias.and_then(|b| b.get(r0 + 3).copied()).unwrap_or(0.0),
        ]
    });
    // SAFETY: AVX2 availability verified by caller; `tile_body` and `out_buf` bounds match `tile_idx` and `p_start..p_end`.
    unsafe {
        eval_unified_i8_g128_tile_avx2(
            tile_body, row_scales, biases, x_q, x_scales, w.in_dim, w.k_groups(),
            n_rows, p_start, p_end, row_base_tile, w.out_dim, out_buf, accumulate, acc_map,
        );
    }
}

#[inline(always)]
fn eval_unified_i8_g128_tile(
    w: &UnifiedI8RowWeights,
    tile_idx: usize,
    n_rows: usize,
    padded_len: usize,
    x_pairs: Option<&[UnifiedG128PairBlock]>,
    x_q: &[u8],
    x_scales: &[f32],
    x_is_u8_biased: bool,
    out_buf: DisjointOutputBuffer,
    bias: Option<&[f32]>,
    accumulate: bool,
    acc_map: Option<&[usize]>,
    single_pass_weights: bool,
) {
    match (accumulate, acc_map.is_some()) {
        (false, _)    => eval_unified_i8_g128_tile_impl::<false, false>(w, tile_idx, n_rows, padded_len, x_pairs, x_q, x_scales, x_is_u8_biased, out_buf, bias, acc_map, single_pass_weights),
        (true, false) => eval_unified_i8_g128_tile_impl::<true, false>(w, tile_idx, n_rows, padded_len, x_pairs, x_q, x_scales, x_is_u8_biased, out_buf, bias, acc_map, single_pass_weights),
        (true, true)  => eval_unified_i8_g128_tile_impl::<true, true>(w, tile_idx, n_rows, padded_len, x_pairs, x_q, x_scales, x_is_u8_biased, out_buf, bias, acc_map, single_pass_weights),
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_unified_i8_g128_tile_impl<const ACCUMULATE: bool, const HAS_MAP: bool>(
    w: &UnifiedI8RowWeights,
    tile_idx: usize,
    n_rows: usize,
    padded_len: usize,
    x_pairs: Option<&[UnifiedG128PairBlock]>,
    x_q: &[u8],
    x_scales: &[f32],
    x_is_u8_biased: bool,
    out_buf: DisjointOutputBuffer,
    bias: Option<&[f32]>,
    acc_map: Option<&[usize]>,
    single_pass_weights: bool,
) {
    let row_base_tile = tile_idx * 16;
    let out_dim = w.out_dim;
    let k_groups = w.k_groups();
    // SAFETY: `tile_idx < w.out_dim / 16`.
    let tile_body = unsafe { w.tile_body_ptr(tile_idx) };

    #[inline(always)]
    fn bias_at(bias: Option<&[f32]>, row: usize) -> f32 {
        bias.and_then(|b| b.get(row).copied()).unwrap_or(0.0)
    }

    macro_rules! store_g128_4r {
        ($p:expr, $r0:expr, $v4:expr, $bias4:expr) => {{
            let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>($p, acc_map);
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `$p < n_rows` and tile owns disjoint rows `$r0..$r0+4`.
            unsafe { store_unified_4r_x86::<ACCUMULATE>(out_buf, dst_p, out_dim, $r0, $v4, $bias4) };
            #[cfg(not(target_arch = "x86_64"))]
            // SAFETY: `$p < n_rows` and tile owns disjoint rows `$r0..$r0+4`.
            unsafe { store_unified_4r_scalar::<ACCUMULATE>(out_buf, dst_p, out_dim, $r0, $v4, $bias4) };
        }};
    }

    #[cfg(not(target_arch = "x86_64"))]
    let _ = (padded_len, x_pairs, single_pass_weights);

    #[cfg(target_arch = "x86_64")]
    if x_pairs.is_none() && !x_is_u8_biased && detect_vnni_path() == VnniPath::None && has_avx2() {
        eval_unified_i8_g128_tile_range(
            w, tile_idx, n_rows, 0, n_rows, x_q, x_scales, out_buf, bias, ACCUMULATE, acc_map,
        );
        return;
    }

    // Obtain group_sums_i16 zero-copy if aligned, else tiny stack/heap copy for this 16-row tile
    let mut unaligned_gs = Vec::new();
    let gs_all: &[i16] = if let Some(gs) = w.group_sums_i16() {
        &gs[row_base_tile * k_groups..(row_base_tile + 16) * k_groups]
    } else {
        unaligned_gs.reserve(16 * k_groups);
        for r in 0..16 {
            for g in 0..k_groups {
                unaligned_gs.push(w.group_sum_i16(row_base_tile + r, g));
            }
        }
        &unaligned_gs
    };

    #[cfg(target_arch = "x86_64")]
    if let Some(pairs) = x_pairs {
        if unified_pair_supported() {
            let n_pairs = padded_len / 2;
            let pf_hint: i32 = if single_pass_weights { _MM_HINT_NTA } else { _MM_HINT_T0 };
            let pf_first = if n_pairs > 4 { _MM_HINT_T0 } else { pf_hint };
            // SAFETY: `tile_body` has 4 tetrads interleaved every 128 bytes.
            let tetrad_ptrs: [*const u8; 4] = std::array::from_fn(|sub_t| unsafe { tile_body.add(sub_t * 128) });
            let row_scales: [[f32; 4]; 4] = std::array::from_fn(|sub_t| w.tile_row_scales_4(tile_idx, sub_t));
            let biases: [[f32; 4]; 4] = std::array::from_fn(|sub_t| {
                let r0 = row_base_tile + sub_t * 4;
                [bias_at(bias, r0), bias_at(bias, r0 + 1), bias_at(bias, r0 + 2), bias_at(bias, r0 + 3)]
            });

            if k_groups <= 8 {
                let mut pair_idx = 0usize;
                while pair_idx < n_pairs {
                    let rem_pairs = n_pairs - pair_idx;
                    let p_base = pair_idx * 2;
                    let valid_toks = n_rows.saturating_sub(p_base);
                    let pair_off = pair_idx * k_groups;
                    let pf = if pair_idx == 0 { pf_first } else { -1 };
                    if rem_pairs == 3 || (rem_pairs >= 6 && rem_pairs != 8) {
                        let vt = valid_toks.min(6);
                        let xp0 = &pairs[pair_off..pair_off + k_groups];
                        let xp1 = &pairs[pair_off + k_groups..pair_off + 2 * k_groups];
                        let xp2 = &pairs[pair_off + 2 * k_groups..pair_off + 3 * k_groups];
                        for sub_t in 0..4usize {
                            let r0 = row_base_tile + sub_t * 4;
                            let gs_base = sub_t * 4 * k_groups;
                            // SAFETY: `unified_pair_supported()` verifies AVX-512 VNNI+FMA; `tetrad_ptrs[sub_t]`, `gs_all`, and `xp0..xp2` cover `k_groups`.
                            let res = unsafe {
                                gemm_ukernel_unified_i8_g128_4r_6t_vnni512(
                                    tetrad_ptrs[sub_t],
                                    row_scales[sub_t],
                                    &gs_all[gs_base..gs_base + k_groups],
                                    &gs_all[gs_base + k_groups..gs_base + 2 * k_groups],
                                    &gs_all[gs_base + 2 * k_groups..gs_base + 3 * k_groups],
                                    &gs_all[gs_base + 3 * k_groups..gs_base + 4 * k_groups],
                                    xp0, xp1, xp2, k_groups, pf,
                                )
                            };
                            let bias4 = biases[sub_t];
                            for t in 0..vt {
                                store_g128_4r!(p_base + t, r0, [res[0][t], res[1][t], res[2][t], res[3][t]], bias4);
                            }
                        }
                        pair_idx += 3;
                    } else {
                        let vt = valid_toks.min(8);
                        let xp0 = &pairs[pair_off..pair_off + k_groups];
                        let xp1 = &pairs[pair_off + k_groups..pair_off + 2 * k_groups];
                        let xp2 = &pairs[pair_off + 2 * k_groups..pair_off + 3 * k_groups];
                        let xp3 = &pairs[pair_off + 3 * k_groups..pair_off + 4 * k_groups];
                        for sub_t in 0..4usize {
                            let r0 = row_base_tile + sub_t * 4;
                            let gs_base = sub_t * 4 * k_groups;
                            // SAFETY: `unified_pair_supported()` verifies AVX-512 VNNI+FMA; `tetrad_ptrs[sub_t]`, `gs_all`, and `xp0..xp3` cover `k_groups`.
                            let res = unsafe {
                                gemm_ukernel_unified_i8_g128_4r_8t_vnni512(
                                    tetrad_ptrs[sub_t],
                                    row_scales[sub_t],
                                    &gs_all[gs_base..gs_base + k_groups],
                                    &gs_all[gs_base + k_groups..gs_base + 2 * k_groups],
                                    &gs_all[gs_base + 2 * k_groups..gs_base + 3 * k_groups],
                                    &gs_all[gs_base + 3 * k_groups..gs_base + 4 * k_groups],
                                    xp0, xp1, xp2, xp3, k_groups, pf,
                                )
                            };
                            let bias4 = biases[sub_t];
                            for t in 0..vt {
                                store_g128_4r!(p_base + t, r0, [res[0][t], res[1][t], res[2][t], res[3][t]], bias4);
                            }
                        }
                        pair_idx += 4;
                    }
                }
            } else {
                // KC-sliced across 4 tetrads for ALL k_groups > 8 (Harrier k_groups=24 & Qwen3 k_groups=76):
                // 4 tetrads x 32 f32s = 512 B (64B-aligned per tetrad, covering 6t's 24 and 8t's 32 f32s).
                const KC_GROUPS: usize = 8;
                const ACC_STRIDE_G128: usize = 32;
                ROWQ8_WIDE_K_ACC_TLS.with(|cell| {
                    // SAFETY: Thread-local accumulator buffer accessed exclusively on this worker without reentrancy.
                    let acc_base_mut = unsafe { (*cell.get()).0.as_mut_ptr() as *mut f32 };
                    let mut pair_idx = 0usize;
                    while pair_idx < n_pairs {
                        let rem_pairs = n_pairs - pair_idx;
                        let p_base = pair_idx * 2;
                        let valid_toks = n_rows.saturating_sub(p_base);
                        let pair_off = pair_idx * k_groups;
                        let pf_mode: u8 = if pair_idx == 0 {
                            if pf_first == _MM_HINT_NTA { 2 } else { 1 }
                        } else {
                            0
                        };

                        if rem_pairs == 3 || (rem_pairs >= 6 && rem_pairs != 8) {
                            let vt = valid_toks.min(6);
                            macro_rules! run_g128_6t_kslice {
                                ($pf_m:expr) => {{
                                    let mut kb = 0usize;
                                    while kb < k_groups {
                                        let kc = KC_GROUPS.min(k_groups - kb);
                                        let init_zero = kb == 0;
                                        let xp_off = pair_off + kb;
                                        let xp0 = &pairs[xp_off..xp_off + kc];
                                        let xp1 = &pairs[xp_off + k_groups..xp_off + k_groups + kc];
                                        let xp2 = &pairs[xp_off + 2 * k_groups..xp_off + 2 * k_groups + kc];
                                        // SAFETY: `unified_pair_supported()` ensures AVX-512 VNNI+FMA; `acc_base_mut` holds `4 * ACC_STRIDE_G128` `f32`s and slices cover `k_groups`.
                                        unsafe {
                                            gemm_ukernel_unified_i8_g128_4r_6t_vnni512_kslice_impl::<$pf_m, true>(
                                                tetrad_ptrs[0],
                                                &gs_all[0..k_groups],
                                                &gs_all[k_groups..2 * k_groups],
                                                &gs_all[2 * k_groups..3 * k_groups],
                                                &gs_all[3 * k_groups..4 * k_groups],
                                                xp0, xp1, xp2,
                                                acc_base_mut,
                                                kc, kb, init_zero,
                                            );
                                            for sub_t in 1..4usize {
                                                let gs_base = sub_t * 4 * k_groups;
                                                gemm_ukernel_unified_i8_g128_4r_6t_vnni512_kslice_impl::<$pf_m, false>(
                                                    tetrad_ptrs[sub_t],
                                                    &gs_all[gs_base..gs_base + k_groups],
                                                    &gs_all[gs_base + k_groups..gs_base + 2 * k_groups],
                                                    &gs_all[gs_base + 2 * k_groups..gs_base + 3 * k_groups],
                                                    &gs_all[gs_base + 3 * k_groups..gs_base + 4 * k_groups],
                                                    xp0, xp1, xp2,
                                                    acc_base_mut.add(sub_t * ACC_STRIDE_G128),
                                                    kc, kb, init_zero,
                                                );
                                            }
                                        }
                                        kb += kc;
                                    }
                                }};
                            }
                            match pf_mode {
                                1 => run_g128_6t_kslice!(1),
                                2 => run_g128_6t_kslice!(2),
                                _ => run_g128_6t_kslice!(0),
                            }

                            for sub_t in 0..4usize {
                                let r0 = row_base_tile + sub_t * 4;
                                // SAFETY: `acc_base_mut + sub_t * ACC_STRIDE_G128` holds 24 initialized `f32` accumulators; AVX-512 VNNI+FMA verified.
                                let res = unsafe {
                                    finalize_unified_i8_g128_4r_6t_acc_avx512(
                                        (acc_base_mut as *const f32).add(sub_t * ACC_STRIDE_G128),
                                        row_scales[sub_t],
                                    )
                                };
                                let bias4 = biases[sub_t];
                                for t in 0..vt {
                                    store_g128_4r!(p_base + t, r0, [res[0][t], res[1][t], res[2][t], res[3][t]], bias4);
                                }
                            }
                            pair_idx += 3;
                        } else {
                            let vt = valid_toks.min(8);
                            macro_rules! run_g128_8t_kslice {
                                ($pf_m:expr) => {{
                                    let mut kb = 0usize;
                                    while kb < k_groups {
                                        let kc = KC_GROUPS.min(k_groups - kb);
                                        let init_zero = kb == 0;
                                        let xp_off = pair_off + kb;
                                        let xp0 = &pairs[xp_off..xp_off + kc];
                                        let xp1 = &pairs[xp_off + k_groups..xp_off + k_groups + kc];
                                        let xp2 = &pairs[xp_off + 2 * k_groups..xp_off + 2 * k_groups + kc];
                                        let xp3 = &pairs[xp_off + 3 * k_groups..xp_off + 3 * k_groups + kc];
                                        // SAFETY: `unified_pair_supported()` ensures AVX-512 VNNI+FMA; `acc_base_mut` holds `4 * ACC_STRIDE_G128` `f32`s and slices cover `k_groups`.
                                        unsafe {
                                            gemm_ukernel_unified_i8_g128_4r_8t_vnni512_kslice_impl::<$pf_m, true>(
                                                tetrad_ptrs[0],
                                                &gs_all[0..k_groups],
                                                &gs_all[k_groups..2 * k_groups],
                                                &gs_all[2 * k_groups..3 * k_groups],
                                                &gs_all[3 * k_groups..4 * k_groups],
                                                xp0, xp1, xp2, xp3,
                                                acc_base_mut,
                                                kc, kb, init_zero,
                                            );
                                            for sub_t in 1..4usize {
                                                let gs_base = sub_t * 4 * k_groups;
                                                gemm_ukernel_unified_i8_g128_4r_8t_vnni512_kslice_impl::<$pf_m, false>(
                                                    tetrad_ptrs[sub_t],
                                                    &gs_all[gs_base..gs_base + k_groups],
                                                    &gs_all[gs_base + k_groups..gs_base + 2 * k_groups],
                                                    &gs_all[gs_base + 2 * k_groups..gs_base + 3 * k_groups],
                                                    &gs_all[gs_base + 3 * k_groups..gs_base + 4 * k_groups],
                                                    xp0, xp1, xp2, xp3,
                                                    acc_base_mut.add(sub_t * ACC_STRIDE_G128),
                                                    kc, kb, init_zero,
                                                );
                                            }
                                        }
                                        kb += kc;
                                    }
                                }};
                            }
                            match pf_mode {
                                1 => run_g128_8t_kslice!(1),
                                2 => run_g128_8t_kslice!(2),
                                _ => run_g128_8t_kslice!(0),
                            }

                            for sub_t in 0..4usize {
                                let r0 = row_base_tile + sub_t * 4;
                                // SAFETY: `acc_base_mut + sub_t * ACC_STRIDE_G128` holds 32 initialized `f32` accumulators; AVX-512 VNNI+FMA verified.
                                let res = unsafe {
                                    finalize_unified_i8_g128_4r_8t_acc_avx512(
                                        (acc_base_mut as *const f32).add(sub_t * ACC_STRIDE_G128),
                                        row_scales[sub_t],
                                    )
                                };
                                let bias4 = biases[sub_t];
                                for t in 0..vt {
                                    store_g128_4r!(p_base + t, r0, [res[0][t], res[1][t], res[2][t], res[3][t]], bias4);
                                }
                            }
                            pair_idx += 4;
                        }
                    }
                });
            }
            return;
        }
    }

    let in_dim = w.in_dim;
    #[cfg(target_arch = "x86_64")]
    {
        let isa_mode = select_unified_i8_isa_mode_from(
            x_is_u8_biased,
            detect_vnni_path(),
            has_avx2(),
            has_avxvnni(),
            has_avx512vnni_vl(),
            has_fma(),
        );
        match isa_mode {
            UNIFIED_ISA_AVX512_VNNI => eval_unified_i8_g128_tile_tok_x86::<ACCUMULATE, HAS_MAP, UNIFIED_ISA_AVX512_VNNI>(
                w, tile_idx, row_base_tile, tile_body, in_dim, out_dim, k_groups, n_rows, gs_all, x_q, x_scales, x_is_u8_biased, out_buf, bias, acc_map,
            ),
            UNIFIED_ISA_AVX_VNNI => eval_unified_i8_g128_tile_tok_x86::<ACCUMULATE, HAS_MAP, UNIFIED_ISA_AVX_VNNI>(
                w, tile_idx, row_base_tile, tile_body, in_dim, out_dim, k_groups, n_rows, gs_all, x_q, x_scales, x_is_u8_biased, out_buf, bias, acc_map,
            ),
            UNIFIED_ISA_AVX2_SIGNED => eval_unified_i8_g128_tile_tok_x86::<ACCUMULATE, HAS_MAP, UNIFIED_ISA_AVX2_SIGNED>(
                w, tile_idx, row_base_tile, tile_body, in_dim, out_dim, k_groups, n_rows, gs_all, x_q, x_scales, x_is_u8_biased, out_buf, bias, acc_map,
            ),
            _ => eval_unified_i8_g128_tile_tok_x86::<ACCUMULATE, HAS_MAP, UNIFIED_ISA_SCALAR>(
                w, tile_idx, row_base_tile, tile_body, in_dim, out_dim, k_groups, n_rows, gs_all, x_q, x_scales, x_is_u8_biased, out_buf, bias, acc_map,
            ),
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    for sub_t in 0..4usize {
        let r0 = row_base_tile + sub_t * 4;
        let row_scales_4 = w.tile_row_scales_4(tile_idx, sub_t);
        // SAFETY: `tile_body + sub_t * 128` covers `k_groups * 4 * 512` bytes.
        let tetrad_ptr = unsafe { tile_body.add(sub_t * 128) };
        let gs_base = sub_t * 4 * k_groups;
        let gs0 = &gs_all[gs_base..gs_base + k_groups];
        let gs1 = &gs_all[gs_base + k_groups..gs_base + 2 * k_groups];
        let gs2 = &gs_all[gs_base + 2 * k_groups..gs_base + 3 * k_groups];
        let gs3 = &gs_all[gs_base + 3 * k_groups..gs_base + 4 * k_groups];
        let bias4 = [
            bias_at(bias, r0), bias_at(bias, r0 + 1), bias_at(bias, r0 + 2), bias_at(bias, r0 + 3),
        ];

        for p in 0..n_rows {
            let xp = &x_q[p * in_dim..(p + 1) * in_dim];
            let dx = &x_scales[p * k_groups..(p + 1) * k_groups];
            // SAFETY: `tetrad_ptr`, `xp`, `dx`, and `gs0..3` were validated at entry.
            let d = unsafe {
                vec_dot_unified_i8_g128_4r_1t_scalar(
                    tetrad_ptr, row_scales_4, gs0, gs1, gs2, gs3, xp, dx, k_groups, x_is_u8_biased,
                )
            };
            store_g128_4r!(p, r0, d, bias4);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn eval_unified_i8_g128_tile_tok_x86<const ACCUMULATE: bool, const HAS_MAP: bool, const ISA_MODE: u8>(
    w: &UnifiedI8RowWeights,
    tile_idx: usize,
    row_base_tile: usize,
    tile_body: *const u8,
    in_dim: usize,
    out_dim: usize,
    k_groups: usize,
    n_rows: usize,
    gs_all: &[i16],
    x_q: &[u8],
    x_scales: &[f32],
    x_is_u8_biased: bool,
    out_buf: DisjointOutputBuffer,
    bias: Option<&[f32]>,
    acc_map: Option<&[usize]>,
) {
    #[inline(always)]
    fn bias_at(bias: Option<&[f32]>, row: usize) -> f32 {
        bias.and_then(|b| b.get(row).copied()).unwrap_or(0.0)
    }

    for sub_t in 0..4usize {
        let r0 = row_base_tile + sub_t * 4;
        let row_scales_4 = w.tile_row_scales_4(tile_idx, sub_t);
        // SAFETY: `tile_body + sub_t * 128` covers `k_groups * 4 * 512` bytes.
        let tetrad_ptr = unsafe { tile_body.add(sub_t * 128) };
        let gs_base = sub_t * 4 * k_groups;
        let gs0 = &gs_all[gs_base..gs_base + k_groups];
        let gs1 = &gs_all[gs_base + k_groups..gs_base + 2 * k_groups];
        let gs2 = &gs_all[gs_base + 2 * k_groups..gs_base + 3 * k_groups];
        let gs3 = &gs_all[gs_base + 3 * k_groups..gs_base + 4 * k_groups];
        let bias4 = [
            bias_at(bias, r0), bias_at(bias, r0 + 1), bias_at(bias, r0 + 2), bias_at(bias, r0 + 3),
        ];

        if ISA_MODE == UNIFIED_ISA_AVX512_VNNI {
            for p in 0..n_rows {
                let xp = &x_q[p * in_dim..(p + 1) * in_dim];
                let dx = &x_scales[p * k_groups..(p + 1) * k_groups];
                // SAFETY: `use_avx512vnni && use_fma` and `x_is_u8_biased` verified at dispatch; inputs validated at entry.
                let d = unsafe {
                    vec_dot_unified_i8_g128_4r_1t_vnni512(
                        tetrad_ptr, row_scales_4, gs0, gs1, gs2, gs3, xp, dx, k_groups,
                    )
                };
                let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>(p, acc_map);
                // SAFETY: `p < n_rows` and tile owns disjoint rows `r0..r0+4`.
                unsafe { store_unified_4r_x86::<ACCUMULATE>(out_buf, dst_p, out_dim, r0, d, bias4) };
            }
        } else if ISA_MODE == UNIFIED_ISA_AVX_VNNI {
            let mut p = 0usize;
            while p + 2 <= n_rows {
                let x0 = &x_q[p * in_dim..(p + 1) * in_dim];
                let x1 = &x_q[(p + 1) * in_dim..(p + 2) * in_dim];
                let dx0 = &x_scales[p * k_groups..(p + 1) * k_groups];
                let dx1 = &x_scales[(p + 1) * k_groups..(p + 2) * k_groups];
                // SAFETY: `use_avxvnni && use_avx2` and `x_is_u8_biased` verified at dispatch; inputs validated at entry.
                let res = unsafe {
                    gemm_ukernel_unified_i8_g128_4r_2t_avxvnni(
                        tetrad_ptr, row_scales_4, gs0, gs1, gs2, gs3, x0, x1, dx0, dx1, k_groups,
                    )
                };
                for t in 0..2usize {
                    let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>(p + t, acc_map);
                    // SAFETY: `p + t < n_rows` and tile owns disjoint rows `r0..r0+4`.
                    unsafe {
                        store_unified_4r_x86::<ACCUMULATE>(
                            out_buf,
                            dst_p,
                            out_dim,
                            r0,
                            [res[0][t], res[1][t], res[2][t], res[3][t]],
                            bias4,
                        );
                    }
                }
                p += 2;
            }
            if p < n_rows {
                let xp = &x_q[p * in_dim..(p + 1) * in_dim];
                let dx = &x_scales[p * k_groups..(p + 1) * k_groups];
                // SAFETY: `use_avxvnni && use_avx2` and `x_is_u8_biased` verified at dispatch; inputs validated at entry.
                let d = unsafe {
                    vec_dot_unified_i8_g128_4r_1t_avxvnni(
                        tetrad_ptr, row_scales_4, gs0, gs1, gs2, gs3, xp, dx, k_groups,
                    )
                };
                let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>(p, acc_map);
                // SAFETY: `p < n_rows` and tile owns disjoint rows `r0..r0+4`.
                unsafe { store_unified_4r_x86::<ACCUMULATE>(out_buf, dst_p, out_dim, r0, d, bias4) };
            }
        } else if ISA_MODE == UNIFIED_ISA_AVX2_SIGNED {
            let mut p = 0usize;
            while p + 2 <= n_rows {
                let x0 = &x_q[p * in_dim..(p + 1) * in_dim];
                let x1 = &x_q[(p + 1) * in_dim..(p + 2) * in_dim];
                let dx0 = &x_scales[p * k_groups..(p + 1) * k_groups];
                let dx1 = &x_scales[(p + 1) * k_groups..(p + 2) * k_groups];
                // SAFETY: `!x_is_u8_biased && use_avx2` verified at dispatch; inputs validated at entry.
                let res = unsafe {
                    gemm_ukernel_unified_i8_g128_4r_2t_avx2(
                        tetrad_ptr, row_scales_4, x0, x1, dx0, dx1, k_groups,
                    )
                };
                for t in 0..2usize {
                    let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>(p + t, acc_map);
                    // SAFETY: `p + t < n_rows` and tile owns disjoint rows `r0..r0+4`.
                    unsafe {
                        store_unified_4r_x86::<ACCUMULATE>(
                            out_buf,
                            dst_p,
                            out_dim,
                            r0,
                            [res[0][t], res[1][t], res[2][t], res[3][t]],
                            bias4,
                        );
                    }
                }
                p += 2;
            }
            if p < n_rows {
                let xp = &x_q[p * in_dim..(p + 1) * in_dim];
                let dx = &x_scales[p * k_groups..(p + 1) * k_groups];
                // SAFETY: `!x_is_u8_biased && use_avx2` verified at dispatch; inputs validated at entry.
                let d = unsafe {
                    vec_dot_unified_i8_g128_4r_1t_avx2(
                        tetrad_ptr, row_scales_4, xp, dx, k_groups,
                    )
                };
                let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>(p, acc_map);
                // SAFETY: `p < n_rows` and tile owns disjoint rows `r0..r0+4`.
                unsafe { store_unified_4r_x86::<ACCUMULATE>(out_buf, dst_p, out_dim, r0, d, bias4) };
            }
        } else {
            for p in 0..n_rows {
                let xp = &x_q[p * in_dim..(p + 1) * in_dim];
                let dx = &x_scales[p * k_groups..(p + 1) * k_groups];
                // SAFETY: `tetrad_ptr`, `xp`, `dx`, and `gs0..3` were validated at entry.
                let d = unsafe {
                    vec_dot_unified_i8_g128_4r_1t_scalar(
                        tetrad_ptr, row_scales_4, gs0, gs1, gs2, gs3, xp, dx, k_groups, x_is_u8_biased,
                    )
                };
                let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>(p, acc_map);
                // SAFETY: `p < n_rows` and tile owns disjoint rows `r0..r0+4`.
                unsafe { store_unified_4r_x86::<ACCUMULATE>(out_buf, dst_p, out_dim, r0, d, bias4) };
            }
        }
    }
}

/// Evaluates `W_down` (`UnifiedI8RowG128Aux`, encoding `11`) reading group-128 activations directly
/// from `UnifiedActScratch`, with optional in-place residual accumulation into `hidden` (`dst_row_map` supported).
#[allow(clippy::too_many_arguments)]
pub fn matmul_unified_i8_g128_residual_accum(
    w: &UnifiedI8RowWeights,
    scratch: &UnifiedActScratch,
    n_rows: usize,
    out_slice: &mut [f32],
    bias: Option<&[f32]>,
    accumulate: bool,
    dst_row_map: Option<&[usize]>,
    num_threads: usize,
) -> Result<(), GeruError> {
    if n_rows == 0 || w.out_dim == 0 || w.in_dim == 0 {
        return Ok(());
    }
    if w.aux_kind != UnifiedAuxKind::Group128I16 {
        return Err(GeruError::Custom(
            "matmul_unified_i8_g128_residual_accum requires UnifiedAuxKind::Group128I16".into(),
        ));
    }
    validate_unified_i8_weights_and_out(w, n_rows, out_slice.len(), bias, dst_row_map, true)?;

    let use_pair = scratch.active_g128_is_pair && n_rows >= 8 && unified_pair_supported();
    let padded_len = if use_pair {
        n_rows
            .div_ceil(8)
            .checked_mul(8)
            .ok_or_else(|| GeruError::Custom("padded_len overflow".into()))?
    } else {
        n_rows
    };
    let x_pairs = if use_pair { Some(scratch.g128_pairs.as_slice()) } else { None };
    let x_q = scratch.g128_q_bytes.as_slice();
    let x_scales = scratch.g128_scales.as_slice();
    let k_groups = w.k_groups();
    if let Some(pairs) = x_pairs {
        let needed = (padded_len / 2)
            .checked_mul(k_groups)
            .ok_or_else(|| GeruError::Custom("UnifiedI8 G128 pair overflow".into()))?;
        if pairs.len() < needed {
            return Err(GeruError::DimensionMismatch {
                expected: vec![needed as u64],
                actual: vec![pairs.len() as u64],
                context: "UnifiedI8 G128 pair activation buffer too small".to_string(),
            });
        }
    } else {
        let q_needed = n_rows
            .checked_mul(w.in_dim)
            .ok_or_else(|| GeruError::Custom("UnifiedI8 G128 x_q overflow".into()))?;
        let s_needed = n_rows
            .checked_mul(k_groups)
            .ok_or_else(|| GeruError::Custom("UnifiedI8 G128 x_scales overflow".into()))?;
        if x_q.len() < q_needed || x_scales.len() < s_needed {
            return Err(GeruError::DimensionMismatch {
                expected: vec![q_needed as u64, s_needed as u64],
                actual: vec![x_q.len() as u64, x_scales.len() as u64],
                context: "UnifiedI8 G128 activation buffers too small".to_string(),
            });
        }
    }
    let x_is_u8_biased = if use_pair { true } else { unified_vnni_u8_mode() };

    let n_tiles = w.out_dim / 16;
    let total_weight_bytes = w.out_dim.saturating_mul(w.in_dim);
    let single_pass = total_weight_bytes > 8 * 1024 * 1024;
    let out_buf = DisjointOutputBuffer { ptr: out_slice.as_mut_ptr(), len: out_slice.len() };

    if num_threads <= 1 || n_tiles <= 1 {
        for tile_idx in 0..n_tiles {
            eval_unified_i8_g128_tile(
                w, tile_idx, n_rows, padded_len, x_pairs, x_q, x_scales, x_is_u8_biased,
                out_buf, bias, accumulate, dst_row_map, single_pass,
            );
        }
        return Ok(());
    }

    let next = AtomicUsize::new(0);
    let eff_workers = global_thread_pool().effective_worker_count(num_threads).min(MAX_STACK_TASKS);
    #[cfg(target_arch = "x86_64")]
    let avx2_split_ok = x_pairs.is_none()
        && !x_is_u8_biased
        && dst_row_map.is_none()
        && detect_vnni_path() == VnniPath::None
        && has_avx2();
    #[cfg(not(target_arch = "x86_64"))]
    let avx2_split_ok = false;
    let (full_tiles, rem_tiles, k_split, total_work) = if avx2_split_ok {
        avx2_remainder_split(eff_workers, n_tiles, n_rows, 18)
    } else {
        (n_tiles, 0, 1, n_tiles)
    };
    let workers = eff_workers.min(total_work);
    let mut tasks: [Option<_>; MAX_STACK_TASKS] = std::array::from_fn(|_| None);
    for slot in tasks.iter_mut().take(workers) {
        let next_ref = &next;
        *slot = Some(move || {
            loop {
                let work_idx = next_ref.fetch_add(1, Ordering::Relaxed);
                if work_idx >= total_work {
                    break;
                }
                if work_idx < full_tiles {
                    eval_unified_i8_g128_tile(
                        w, work_idx, n_rows, padded_len, x_pairs, x_q, x_scales, x_is_u8_biased,
                        out_buf, bias, accumulate, dst_row_map, single_pass,
                    );
                } else {
                    #[cfg(target_arch = "x86_64")]
                    {
                        let rem_idx = work_idx - full_tiles;
                        let tile_idx = full_tiles + (rem_idx % rem_tiles);
                        let wave = rem_idx / rem_tiles;
                        let (ps, pe) = token_slice_bounds(n_rows, k_split, wave);
                        eval_unified_i8_g128_tile_range(
                            w, tile_idx, n_rows, ps, pe, x_q, x_scales, out_buf, bias, accumulate, dst_row_map,
                        );
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        let _ = (rem_tiles, k_split);
                    }
                }
            }
        });
    }
    global_thread_pool().execute_batch_scoped_slice(&mut tasks[..workers])
}

/// Pure-leaf AVX-512 pair quantizer for group indices `start_g..k_groups`.
/// Returns `k_groups` when all groups finish, or the index of the first non-finite group so the
/// caller can run the cold `f64` fallback outside this leaf function without spilling ZMM registers.
///
/// # Safety
///
/// Requires AVX-512F/BW/VL + FMA; `rp` must cover `k_groups * 128` readable `f32`s and
/// `blk_ptr` must cover `k_groups` writable `UnifiedG128PairBlock`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
#[inline(never)]
unsafe fn quantize_g128_row_to_pairs_avx512_fast<const ODD: bool>(
    rp: *const f32,
    blk_ptr: *mut UnifiedG128PairBlock,
    start_g: usize,
    k_groups: usize,
) -> usize {
    // SAFETY: Caller verified AVX-512 features and `k_groups` bounds on `rp` and `blk_ptr`.
    unsafe {
        let half_off = if ODD { 32usize } else { 0usize };
        let scale_off = if ODD { 8usize } else { 0usize };
        let v_bias80 = _mm_set1_epi8(-128i8);
        let v_zeros_f = _mm256_setzero_ps();
        for g in start_g..k_groups {
            let gp = rp.add(g * 128);
            let v0 = _mm512_loadu_ps(gp);
            let v1 = _mm512_loadu_ps(gp.add(16));
            let v2 = _mm512_loadu_ps(gp.add(32));
            let v3 = _mm512_loadu_ps(gp.add(48));
            let v4 = _mm512_loadu_ps(gp.add(64));
            let v5 = _mm512_loadu_ps(gp.add(80));
            let v6 = _mm512_loadu_ps(gp.add(96));
            let v7 = _mm512_loadu_ps(gp.add(112));

            let m0 = _mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1));
            let m1 = _mm512_max_ps(_mm512_abs_ps(v2), _mm512_abs_ps(v3));
            let m2 = _mm512_max_ps(_mm512_abs_ps(v4), _mm512_abs_ps(v5));
            let m3 = _mm512_max_ps(_mm512_abs_ps(v6), _mm512_abs_ps(v7));
            let amax = hmax512_ps_avx512f(_mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3)));

            let blk = &mut *blk_ptr.add(g);
            if amax == 0.0 {
                for sub in 0..4usize {
                    let dst = blk.u_pair[sub].as_mut_ptr().add(half_off);
                    _mm_storeu_si128(dst as *mut __m128i, v_bias80);
                    _mm_storeu_si128(dst.add(16) as *mut __m128i, v_bias80);
                }
                _mm256_storeu_ps(blk.dx_pair.as_mut_ptr().add(scale_off), v_zeros_f);
                continue;
            }
            let inv_dx = 127.0f32 / amax;
            if !amax.is_finite() || !inv_dx.is_finite() {
                return g;
            }
            let dx = amax / 127.0f32;
            let vid = _mm512_set1_ps(inv_dx);
            macro_rules! store_pair_sub {
                ($va:expr, $vb:expr, $sub:expr) => {{
                    let q0 = _mm_xor_si128(
                        _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps($va, vid))),
                        v_bias80,
                    );
                    let q1 = _mm_xor_si128(
                        _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps($vb, vid))),
                        v_bias80,
                    );
                    let dst = blk.u_pair[$sub].as_mut_ptr().add(half_off);
                    _mm_storeu_si128(dst as *mut __m128i, q0);
                    _mm_storeu_si128(dst.add(16) as *mut __m128i, q1);
                }};
            }
            store_pair_sub!(v0, v1, 0);
            store_pair_sub!(v2, v3, 1);
            store_pair_sub!(v4, v5, 2);
            store_pair_sub!(v6, v7, 3);
            _mm256_storeu_ps(blk.dx_pair.as_mut_ptr().add(scale_off), _mm256_set1_ps(dx));
        }
        k_groups
    }
}

/// # Safety
///
/// Requires AVX-512F/BW/VL + FMA; `row.len() >= k_groups * 128` and `pair_row_blocks.len() >= k_groups`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
unsafe fn quantize_g128_row_to_pairs_avx512<const ODD: bool>(
    row: &[f32],
    k_groups: usize,
    pair_row_blocks: &mut [UnifiedG128PairBlock],
) {
    assert!(row.len() >= k_groups * 128 && pair_row_blocks.len() >= k_groups);
    // SAFETY: Bounds asserted above; AVX-512F/BW/VL + FMA enabled by `#[target_feature]`.
    unsafe {
        let half_off = if ODD { 32usize } else { 0usize };
        let scale_off = if ODD { 8usize } else { 0usize };
        let rp = row.as_ptr();
        let blk_ptr = pair_row_blocks.as_mut_ptr();
        let mut g = 0usize;
        while g < k_groups {
            let next = quantize_g128_row_to_pairs_avx512_fast::<ODD>(rp, blk_ptr, g, k_groups);
            if next >= k_groups {
                break;
            }
            let gp = rp.add(next * 128);
            let grp = std::slice::from_raw_parts(gp, 128);
            let blk = &mut *blk_ptr.add(next);
            let u_ptr = blk.u_pair.as_mut_ptr() as *mut u8;
            let dx = quantize_f32_row_to_unified_f64_fallback_impl::<true>(
                grp,
                128,
                u_ptr.add(half_off),
                true,
            );
            _mm256_storeu_ps(blk.dx_pair.as_mut_ptr().add(scale_off), _mm256_set1_ps(dx));
            g = next + 1;
        }
    }
}

#[inline]
fn quantize_g128_row_to_pairs_scalar<const ODD: bool>(
    row: &[f32],
    k_groups: usize,
    pair_row_blocks: &mut [UnifiedG128PairBlock],
) {
    let half_off = if ODD { 32usize } else { 0usize };
    let scale_off = if ODD { 8usize } else { 0usize };
    for g in 0..k_groups {
        let grp = &row[g * 128..(g + 1) * 128];
        let blk = &mut pair_row_blocks[g];
        let mut amax = 0.0f32;
        for &v in grp {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        if amax == 0.0 {
            for sub in 0..4usize {
                blk.u_pair[sub][half_off..half_off + 32].fill(0x80u8);
            }
            blk.dx_pair[scale_off..scale_off + 8].fill(0.0f32);
            continue;
        }
        let inv_dx = 127.0f32 / amax;
        let dx = if !amax.is_finite() || !inv_dx.is_finite() {
            let u_ptr = blk.u_pair.as_mut_ptr() as *mut u8;
            // SAFETY: `u_ptr` spans `[u8; 256]` of `blk.u_pair`; `pair_stride_blocks=true` writes `4 * 32` bytes at `b * 64 + half_off`.
            unsafe {
                quantize_f32_row_to_unified_f64_fallback_impl::<true>(
                    grp,
                    128,
                    u_ptr.add(half_off),
                    true,
                )
            }
        } else {
            for sub in 0..4usize {
                let sub_src = &grp[sub * 32..(sub + 1) * 32];
                let sub_dst = &mut blk.u_pair[sub][half_off..half_off + 32];
                for (&v, dst) in sub_src.iter().zip(sub_dst.iter_mut()) {
                    let q = (v * inv_dx).round().clamp(-127.0, 127.0) as i8;
                    *dst = (q as u8) ^ 0x80;
                }
            }
            amax / 127.0f32
        };
        blk.dx_pair[scale_off..scale_off + 8].fill(dx);
    }
}

/// Pure-leaf AVX-512 token-major quantizer over flattened group indices `start_idx..total_groups`.
/// Returns `total_groups` when all groups finish, or the index of the first non-finite group so the
/// caller can invoke the cold `f64` fallback outside this leaf function without spilling ZMM registers.
///
/// # Safety
///
/// Requires AVX-512F/BW/VL + FMA; `xp`/`dp` must cover `total_groups * 128` elements and `sp` must cover `total_groups`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
#[inline(never)]
unsafe fn quantize_g128_rows_tokens_avx512_fast<const U8_BIAS: bool>(
    xp: *const f32,
    dp: *mut u8,
    sp: *mut f32,
    start_idx: usize,
    total_groups: usize,
) -> usize {
    // SAFETY: Caller verified AVX-512 features and `total_groups` bounds on `xp`, `dp`, and `sp`.
    unsafe {
        let v_bias80 = _mm_set1_epi8(-128i8);
        let v_zero_fill = if U8_BIAS { v_bias80 } else { _mm_setzero_si128() };
        for idx in start_idx..total_groups {
            let gp = xp.add(idx * 128);
            let g_dp = dp.add(idx * 128);
            let v0 = _mm512_loadu_ps(gp);
            let v1 = _mm512_loadu_ps(gp.add(16));
            let v2 = _mm512_loadu_ps(gp.add(32));
            let v3 = _mm512_loadu_ps(gp.add(48));
            let v4 = _mm512_loadu_ps(gp.add(64));
            let v5 = _mm512_loadu_ps(gp.add(80));
            let v6 = _mm512_loadu_ps(gp.add(96));
            let v7 = _mm512_loadu_ps(gp.add(112));

            let m0 = _mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1));
            let m1 = _mm512_max_ps(_mm512_abs_ps(v2), _mm512_abs_ps(v3));
            let m2 = _mm512_max_ps(_mm512_abs_ps(v4), _mm512_abs_ps(v5));
            let m3 = _mm512_max_ps(_mm512_abs_ps(v6), _mm512_abs_ps(v7));
            let amax = hmax512_ps_avx512f(_mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3)));

            if amax == 0.0 {
                for sub in 0..4usize {
                    _mm_storeu_si128(g_dp.add(sub * 32) as *mut __m128i, v_zero_fill);
                    _mm_storeu_si128(g_dp.add(sub * 32 + 16) as *mut __m128i, v_zero_fill);
                }
                *sp.add(idx) = 0.0f32;
                continue;
            }
            let inv_dx = 127.0f32 / amax;
            if !amax.is_finite() || !inv_dx.is_finite() {
                return idx;
            }
            let dx = amax / 127.0f32;
            let vid = _mm512_set1_ps(inv_dx);
            macro_rules! store_tok_sub {
                ($va:expr, $vb:expr, $sub:expr) => {{
                    let mut q0 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps($va, vid)));
                    let mut q1 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps($vb, vid)));
                    if U8_BIAS {
                        q0 = _mm_xor_si128(q0, v_bias80);
                        q1 = _mm_xor_si128(q1, v_bias80);
                    }
                    _mm_storeu_si128(g_dp.add($sub * 32) as *mut __m128i, q0);
                    _mm_storeu_si128(g_dp.add($sub * 32 + 16) as *mut __m128i, q1);
                }};
            }
            store_tok_sub!(v0, v1, 0);
            store_tok_sub!(v2, v3, 1);
            store_tok_sub!(v4, v5, 2);
            store_tok_sub!(v6, v7, 3);
            *sp.add(idx) = dx;
        }
        total_groups
    }
}

/// # Safety
///
/// Requires AVX-512F/BW/VL + FMA; `x_rows`/`dst_q` must cover `n_rows * k_groups * 128` elements and `scales` must cover `n_rows * k_groups`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
unsafe fn quantize_g128_rows_tokens_avx512<const U8_BIAS: bool>(
    x_rows: &[f32],
    n_rows: usize,
    k_groups: usize,
    dst_q: &mut [u8],
    scales: &mut [f32],
) {
    let total_groups = n_rows * k_groups;
    assert!(x_rows.len() >= total_groups * 128 && dst_q.len() >= total_groups * 128 && scales.len() >= total_groups);
    // SAFETY: Bounds asserted above; AVX-512F/BW/VL + FMA enabled by `#[target_feature]`.
    unsafe {
        let xp = x_rows.as_ptr();
        let dp = dst_q.as_mut_ptr();
        let sp = scales.as_mut_ptr();
        let mut idx = 0usize;
        while idx < total_groups {
            let next = quantize_g128_rows_tokens_avx512_fast::<U8_BIAS>(xp, dp, sp, idx, total_groups);
            if next >= total_groups {
                break;
            }
            let grp = std::slice::from_raw_parts(xp.add(next * 128), 128);
            *sp.add(next) = quantize_f32_row_to_unified_f64_fallback_impl::<U8_BIAS>(
                grp,
                128,
                dp.add(next * 128),
                false,
            );
            idx = next + 1;
        }
    }
}

/// # Safety
///
/// Requires AVX2 + FMA; `x_rows`/`dst_q` must cover `n_rows * k_groups * 128` elements and `scales` must cover `n_rows * k_groups`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_g128_rows_tokens_avx2<const U8_BIAS: bool>(
    x_rows: &[f32],
    n_rows: usize,
    k_groups: usize,
    dst_q: &mut [u8],
    scales: &mut [f32],
) {
    // SAFETY: Caller verified `avx2,fma` and slice lengths `>= n_rows * k_groups * 128` / `n_rows * k_groups`.
    unsafe {
        let in_dim = k_groups * 128;
        for r in 0..n_rows {
            let row = &x_rows[r * in_dim..(r + 1) * in_dim];
            let q_row = &mut dst_q[r * in_dim..(r + 1) * in_dim];
            for g in 0..k_groups {
                let grp = &row[g * 128..(g + 1) * 128];
                let dq = &mut q_row[g * 128..(g + 1) * 128];
                scales[r * k_groups + g] =
                    quantize_f32_row_to_unified_avx2_impl::<U8_BIAS>(grp, 128, dq);
            }
        }
    }
}

/// Convenience wrapper for `safe_matmul` / `N=1` / fallback callers: quantizes FP32 `x_slice`
/// into `UnifiedActScratch` (or group-128 for `UnifiedAuxKind::Group128I16`) and runs `UnifiedI8Row*` GEMM.
#[allow(clippy::too_many_arguments)]
pub fn matmul_unified_i8_from_f32(
    w: &UnifiedI8RowWeights,
    x_slice: &[f32],
    n_rows: usize,
    scratch: &mut UnifiedActScratch,
    out_slice: &mut [f32],
    bias: Option<&[f32]>,
    accumulate: bool,
    dst_row_map: Option<&[usize]>,
    num_threads: usize,
) -> Result<(), GeruError> {
    if n_rows == 0 || w.out_dim == 0 || w.in_dim == 0 {
        return Ok(());
    }
    let x_needed = n_rows
        .checked_mul(w.in_dim)
        .ok_or_else(|| GeruError::Custom("matmul_unified_i8_from_f32 x_slice overflow".into()))?;
    if x_slice.len() < x_needed {
        return Err(GeruError::DimensionMismatch {
            expected: vec![x_needed as u64],
            actual: vec![x_slice.len() as u64],
            context: "matmul_unified_i8_from_f32 x_slice too small".to_string(),
        });
    }
    validate_unified_i8_weights_and_out(
        w,
        n_rows,
        out_slice.len(),
        bias,
        dst_row_map,
        w.aux_kind == UnifiedAuxKind::Group128I16,
    )?;
    match w.aux_kind {
        UnifiedAuxKind::RowI32 => {
            fused_fwht128_quantize_unified_row(x_slice, false, scratch, n_rows, w.in_dim, num_threads)?;
            matmul_unified_i8_row(w, scratch, n_rows, out_slice, bias, accumulate, dst_row_map, num_threads)
        }
        UnifiedAuxKind::Group128I16 => {
            let k_groups = w.k_groups();
            let use_pair = n_rows >= 8 && unified_pair_supported();
            let in_dim = w.in_dim;
            let x_addr = x_slice.as_ptr() as usize;
            if use_pair {
                let padded_len = scratch.ensure_g128_pairs(n_rows, in_dim);
                let p_addr = scratch.g128_pairs.as_mut_ptr() as usize;
                #[cfg(target_arch = "x86_64")]
                let use_avx512 = has_avx512f() && has_avx512bw() && has_avx512vl() && has_fma();
                let op = move |r0: usize, r1: usize| {
                    let xp = x_addr as *const f32;
                    let pp = p_addr as *mut UnifiedG128PairBlock;
                    let mut r = r0;
                    #[cfg(target_arch = "x86_64")]
                    if use_avx512 {
                        while r + 1 < r1 {
                            // SAFETY: `r` and `r + 1` are in `0..n_rows` (`r` is even per `parallel_even_row_ranges`) and own disjoint `UnifiedG128PairBlock` slice `(r / 2) * k_groups`.
                            let (row0, row1, pair_blocks) = unsafe {
                                (
                                    std::slice::from_raw_parts(xp.add(r * in_dim), in_dim),
                                    std::slice::from_raw_parts(xp.add((r + 1) * in_dim), in_dim),
                                    std::slice::from_raw_parts_mut(pp.add((r / 2) * k_groups), k_groups),
                                )
                            };
                            // SAFETY: `use_avx512` verified `avx512f,avx512bw,avx512vl,fma`.
                            unsafe {
                                quantize_g128_row_to_pairs_avx512::<false>(row0, k_groups, pair_blocks);
                                quantize_g128_row_to_pairs_avx512::<true>(row1, k_groups, pair_blocks);
                            }
                            r += 2;
                        }
                        if r < r1 {
                            // SAFETY: `r` is even and `< n_rows`; owns `pair_blocks` for `(r / 2)`.
                            let (row0, pair_blocks) = unsafe {
                                (
                                    std::slice::from_raw_parts(xp.add(r * in_dim), in_dim),
                                    std::slice::from_raw_parts_mut(pp.add((r / 2) * k_groups), k_groups),
                                )
                            };
                            // SAFETY: `use_avx512` verified `avx512f,avx512bw,avx512vl,fma`.
                            unsafe {
                                quantize_g128_row_to_pairs_avx512::<false>(row0, k_groups, pair_blocks);
                            }
                        }
                        return;
                    }
                    while r + 1 < r1 {
                        // SAFETY: `r` and `r + 1` are in `0..n_rows` (`r` is even per `parallel_even_row_ranges`) and own disjoint `UnifiedG128PairBlock` slice `(r / 2) * k_groups`.
                        let (row0, row1, pair_blocks) = unsafe {
                            (
                                std::slice::from_raw_parts(xp.add(r * in_dim), in_dim),
                                std::slice::from_raw_parts(xp.add((r + 1) * in_dim), in_dim),
                                std::slice::from_raw_parts_mut(pp.add((r / 2) * k_groups), k_groups),
                            )
                        };
                        quantize_g128_row_to_pairs_scalar::<false>(row0, k_groups, pair_blocks);
                        quantize_g128_row_to_pairs_scalar::<true>(row1, k_groups, pair_blocks);
                        r += 2;
                    }
                    if r < r1 {
                        // SAFETY: `r` is even and `< n_rows`; owns `pair_blocks` for `(r / 2)`.
                        let (row0, pair_blocks) = unsafe {
                            (
                                std::slice::from_raw_parts(xp.add(r * in_dim), in_dim),
                                std::slice::from_raw_parts_mut(pp.add((r / 2) * k_groups), k_groups),
                            )
                        };
                        quantize_g128_row_to_pairs_scalar::<false>(row0, k_groups, pair_blocks);
                    }
                };
                parallel_even_row_ranges(&op, n_rows, num_threads)?;
                if n_rows % 2 == 1 {
                    let base = (n_rows / 2) * k_groups;
                    for g in 0..k_groups {
                        for sub in 0..4 {
                            scratch.g128_pairs[base + g].u_pair[sub][32..64].fill(0x80u8);
                        }
                        scratch.g128_pairs[base + g].dx_pair[8..16].fill(0.0f32);
                    }
                }
                for p in ((n_rows + 1) / 2)..(padded_len / 2) {
                    for g in 0..k_groups {
                        scratch.g128_pairs[p * k_groups + g] = UnifiedG128PairBlock::default();
                    }
                }
            } else {
                scratch.ensure_g128_tokens(n_rows, in_dim);
                let u8_bias = unified_vnni_u8_mode();
                let q_addr = scratch.g128_q_bytes.as_mut_ptr() as usize;
                let s_addr = scratch.g128_scales.as_mut_ptr() as usize;
                #[cfg(target_arch = "x86_64")]
                let use_avx512 = has_avx512f() && has_avx512bw() && has_avx512vl() && has_fma();
                #[cfg(target_arch = "x86_64")]
                let use_avx2 = !use_avx512 && has_avx2() && has_fma();
                let op = move |r0: usize, r1: usize| {
                    let rows_count = r1 - r0;
                    // SAFETY: Disjoint worker range `r0..r1 <= n_rows`; destination slices are exclusive to this worker.
                    let (x_rows, q_rows, s_rows) = unsafe {
                        (
                            std::slice::from_raw_parts((x_addr as *const f32).add(r0 * in_dim), rows_count * in_dim),
                            std::slice::from_raw_parts_mut((q_addr as *mut u8).add(r0 * in_dim), rows_count * in_dim),
                            std::slice::from_raw_parts_mut((s_addr as *mut f32).add(r0 * k_groups), rows_count * k_groups),
                        )
                    };
                    #[cfg(target_arch = "x86_64")]
                    if use_avx512 {
                        if u8_bias {
                            // SAFETY: `use_avx512` verified `avx512f,avx512bw,avx512vl,fma`.
                            unsafe { quantize_g128_rows_tokens_avx512::<true>(x_rows, rows_count, k_groups, q_rows, s_rows) };
                        } else {
                            // SAFETY: `use_avx512` verified `avx512f,avx512bw,avx512vl,fma`.
                            unsafe { quantize_g128_rows_tokens_avx512::<false>(x_rows, rows_count, k_groups, q_rows, s_rows) };
                        }
                        return;
                    } else if use_avx2 {
                        if u8_bias {
                            // SAFETY: `use_avx2` verified `avx2,fma`.
                            unsafe { quantize_g128_rows_tokens_avx2::<true>(x_rows, rows_count, k_groups, q_rows, s_rows) };
                        } else {
                            // SAFETY: `use_avx2` verified `avx2,fma`.
                            unsafe { quantize_g128_rows_tokens_avx2::<false>(x_rows, rows_count, k_groups, q_rows, s_rows) };
                        }
                        return;
                    }
                    for r in 0..rows_count {
                        let row = &x_rows[r * in_dim..(r + 1) * in_dim];
                        let q_row = &mut q_rows[r * in_dim..(r + 1) * in_dim];
                        for g in 0..k_groups {
                            let grp = &row[g * 128..(g + 1) * 128];
                            let dst_q = &mut q_row[g * 128..(g + 1) * 128];
                            s_rows[r * k_groups + g] = quantize_f32_row_to_unified_scalar(grp, dst_q, u8_bias);
                        }
                    }
                };
                parallel_row_ranges(&op, n_rows, num_threads)?;
            }
            matmul_unified_i8_g128_residual_accum(
                w, scratch, n_rows, out_slice, bias, accumulate, dst_row_map, num_threads,
            )
        }
    }
}
