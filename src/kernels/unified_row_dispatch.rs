// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Row-tiled dispatch and ISA selection for unified per-row INT8 matrix multiplication.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use crate::error::GeruError;

use super::fused_norm::{MAX_STACK_TASKS, ResidualRmsnormIsa};
use super::gemm_unified_row::{UnifiedActScratch, UnifiedU8PairBlock, unified_pair_supported, unified_vnni_u8_mode, vec_dot_unified_i8_row_4r_1t_scalar};
#[cfg(target_arch = "x86_64")]
use super::gemm_unified_row::{gemm_ukernel_unified_i8_row_4r_2t_avx2, gemm_ukernel_unified_i8_row_4r_2t_avxvnni, gemm_ukernel_unified_i8_row_4r_3t_avx2, gemm_ukernel_unified_i8_row_4r_8t_vnni512, gemm_ukernel_unified_i8_row_4r_8t_vnni512_store, vec_dot_unified_i8_row_4r_1t_avx2, vec_dot_unified_i8_row_4r_1t_avxvnni, vec_dot_unified_i8_row_4r_1t_vnni512};
use super::isa::{VnniPath, detect_vnni_path, has_avx2, has_avx512f, has_avx512vnni_vl, has_avxvnni, has_fma};
use super::matmul_dispatch::{validate_dst_row_map};
use super::quant_blocks::{UnifiedAuxKind, UnifiedI8RowWeights};
use super::thread_pool::{DisjointOutputBuffer, global_thread_pool};

// UnifiedI8Row (10) GEMM Dispatchers (QKV, KV, General / W_o)

#[inline]
pub(super) fn avx2_remainder_split(eff_workers: usize, n_tiles: usize, n_tok: usize, min_tok: usize) -> (usize, usize, usize, usize) {
    let rem = n_tiles % eff_workers;
    if rem > 0 && rem * 2 <= eff_workers && n_tok >= min_tok {
        let k = (eff_workers / rem).min(4).min(n_tok / 6).max(1);
        if k > 1 {
            let full = n_tiles - rem;
            return (full, rem, k, full + rem * k);
        }
    }
    (n_tiles, 0, 1, n_tiles)
}

#[inline]
pub(super) fn token_slice_bounds(total_tok: usize, k_split: usize, wave: usize) -> (usize, usize) {
    let align = if total_tok >= 48 { 3 } else { 2 };
    let start = if wave == 0 { 0 } else { ((total_tok * wave / k_split) / align) * align };
    let end = if wave + 1 >= k_split {
        total_tok
    } else {
        ((total_tok * (wave + 1) / k_split) / align) * align
    };
    (start, end)
}

#[inline(always)]
pub(super) fn unified_dst_row<const ACCUMULATE: bool, const HAS_MAP: bool>(p: usize, acc_map: Option<&[usize]>) -> usize {
    if ACCUMULATE && HAS_MAP {
        acc_map.and_then(|m| m.get(p).copied()).unwrap_or(p)
    } else {
        p
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
// SAFETY: Caller guarantees `dst_p * out_dim + r0 + 4 <= out_buf.len`, non-overlapping concurrent writes, and SSE2/AVX2 support.
pub(super) unsafe fn store_unified_4r_x86<const ACCUMULATE: bool>(
    out_buf: DisjointOutputBuffer,
    dst_p: usize,
    out_dim: usize,
    r0: usize,
    v4: [f32; 4],
    bias4: [f32; 4],
) {
    // SAFETY: Caller guarantees bounds on `out_buf.ptr` across `r0..r0+4`.
    unsafe {
        let base = dst_p * out_dim + r0;
        debug_assert!(base + 4 <= out_buf.len);
        let ptr = out_buf.ptr.add(base);
        let sum = _mm_add_ps(_mm_loadu_ps(v4.as_ptr()), _mm_loadu_ps(bias4.as_ptr()));
        if ACCUMULATE {
            let cur = _mm_loadu_ps(ptr);
            _mm_storeu_ps(ptr, _mm_add_ps(cur, sum));
        } else {
            _mm_storeu_ps(ptr, sum);
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
// SAFETY: Caller guarantees `dst_p * out_dim + r0 + 4 <= out_buf.len` and non-overlapping concurrent writes.
pub(super) unsafe fn store_unified_4r_scalar<const ACCUMULATE: bool>(
    out_buf: DisjointOutputBuffer,
    dst_p: usize,
    out_dim: usize,
    r0: usize,
    v4: [f32; 4],
    bias4: [f32; 4],
) {
    // SAFETY: Caller guarantees bounds on `out_buf.ptr` across `r0..r0+4`.
    unsafe {
        let base = dst_p * out_dim + r0;
        for r in 0..4usize {
            let val = v4[r] + bias4[r];
            if ACCUMULATE {
                out_buf.write_add(base + r, val);
            } else {
                out_buf.write(base + r, val);
            }
        }
    }
}

/// Bounds-free hybrid AVX2 tile evaluator (`4r x 3t` for `p_len >= 48` over L2-resident chunks,
/// `4r x 2t` for `< 48` tokens) over `p_start..p_end`.
///
/// # Safety
///
/// Requires AVX2 support. `tile_body` must cover 4 tetrads (`n_blocks * 512` bytes), `x_q` and `x_scales`
/// must cover `p_end * in_dim` and `p_end`, and `out_buf` must be writable and disjointly owned across `row_base_tile..row_base_tile+16`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_unified_i8_row_tile_avx2_impl<const ACCUMULATE: bool, const HAS_MAP: bool>(
    tile_body: *const u8,
    row_scales: [[f32; 4]; 4],
    biases: [[f32; 4]; 4],
    x_q: &[u8],
    x_scales: &[f32],
    in_dim: usize,
    n_blocks: usize,
    seq_len: usize,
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
    assert!(p_end <= seq_len && x_q.len() >= p_end * in_dim && x_scales.len() >= p_end);
    let x_ptr = x_q.as_ptr();
    let xs_ptr = x_scales.as_ptr();
    // SAFETY: `tile_body` has 4 tetrads interleaved every 128 bytes.
    let tetrad_ptrs: [*const u8; 4] = std::array::from_fn(|sub_t| unsafe { tile_body.add(sub_t * 128) });

    if p_len >= 48 {
        let chunk_t = if in_dim > 4096 { 18 } else { 36 };
        let mut p_base = p_start;
        while p_base < p_end {
            let chunk_end = (p_base + chunk_t).min(p_end);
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
                        gemm_ukernel_unified_i8_row_4r_3t_avx2(
                            tet, scs, x0, x1, x2, *xs_ptr.add(p), *xs_ptr.add(p + 1), *xs_ptr.add(p + 2), n_blocks,
                        )
                    };
                    for t in 0..3usize {
                        let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>(p + t, acc_map);
                        // SAFETY: `p + t < seq_len` and tile owns disjoint rows `r0..r0+4`.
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
                        gemm_ukernel_unified_i8_row_4r_2t_avx2(
                            tet, scs, x0, x1, *xs_ptr.add(p), *xs_ptr.add(p + 1), n_blocks,
                        )
                    };
                    for t in 0..2usize {
                        let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>(p + t, acc_map);
                        // SAFETY: `p + t < seq_len` and tile owns disjoint rows `r0..r0+4`.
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
                        vec_dot_unified_i8_row_4r_1t_avx2(tet, scs, xp, *xs_ptr.add(p), n_blocks)
                    };
                    let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>(p, acc_map);
                    // SAFETY: `p < seq_len` and tile owns disjoint rows `r0..r0+4`.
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
                    gemm_ukernel_unified_i8_row_4r_2t_avx2(
                        tet, scs, x0, x1, *xs_ptr.add(p), *xs_ptr.add(p + 1), n_blocks,
                    )
                };
                for t in 0..2usize {
                    let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>(p + t, acc_map);
                    // SAFETY: `p + t < seq_len` and tile owns disjoint rows `r0..r0+4`.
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
                    vec_dot_unified_i8_row_4r_1t_avx2(tet, scs, xp, *xs_ptr.add(p), n_blocks)
                };
                let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>(p, acc_map);
                // SAFETY: `p < seq_len` and tile owns disjoint rows `r0..r0+4`.
                unsafe {
                    store_unified_4r_x86::<ACCUMULATE>(out_buf, dst_p, out_dim, r0, d, bias4);
                }
            }
        }
    }
}

/// # Safety
///
/// Matches `eval_unified_i8_row_tile_avx2_impl` preconditions and requires AVX2 support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_unified_i8_row_tile_avx2(
    tile_body: *const u8,
    row_scales: [[f32; 4]; 4],
    biases: [[f32; 4]; 4],
    x_q: &[u8],
    x_scales: &[f32],
    in_dim: usize,
    n_blocks: usize,
    seq_len: usize,
    p_start: usize,
    p_end: usize,
    row_base_tile: usize,
    out_dim: usize,
    out_buf: DisjointOutputBuffer,
    accumulate: bool,
    acc_map: Option<&[usize]>,
) {
    // SAFETY: Caller guarantees `eval_unified_i8_row_tile_avx2` contract and AVX2.
    unsafe {
        match (accumulate, acc_map.is_some()) {
            (false, _)    => eval_unified_i8_row_tile_avx2_impl::<false, false>(tile_body, row_scales, biases, x_q, x_scales, in_dim, n_blocks, seq_len, p_start, p_end, row_base_tile, out_dim, out_buf, acc_map),
            (true, false) => eval_unified_i8_row_tile_avx2_impl::<true, false>(tile_body, row_scales, biases, x_q, x_scales, in_dim, n_blocks, seq_len, p_start, p_end, row_base_tile, out_dim, out_buf, acc_map),
            (true, true)  => eval_unified_i8_row_tile_avx2_impl::<true, true>(tile_body, row_scales, biases, x_q, x_scales, in_dim, n_blocks, seq_len, p_start, p_end, row_base_tile, out_dim, out_buf, acc_map),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_unified_i8_row_tile_range(
    w: &UnifiedI8RowWeights,
    tile_idx: usize,
    seq_len: usize,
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
        eval_unified_i8_row_tile_avx2(
            tile_body, row_scales, biases, x_q, x_scales, w.in_dim, w.n_blocks(),
            seq_len, p_start, p_end, row_base_tile, w.out_dim, out_buf, accumulate, acc_map,
        );
    }
}

#[inline(always)]
fn eval_unified_i8_row_tile(
    w: &UnifiedI8RowWeights,
    tile_idx: usize,
    seq_len: usize,
    padded_len: usize,
    x_pairs: Option<&[UnifiedU8PairBlock]>,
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
        (false, _)    => eval_unified_i8_row_tile_impl::<false, false>(w, tile_idx, seq_len, padded_len, x_pairs, x_q, x_scales, x_is_u8_biased, out_buf, bias, acc_map, single_pass_weights),
        (true, false) => eval_unified_i8_row_tile_impl::<true, false>(w, tile_idx, seq_len, padded_len, x_pairs, x_q, x_scales, x_is_u8_biased, out_buf, bias, acc_map, single_pass_weights),
        (true, true)  => eval_unified_i8_row_tile_impl::<true, true>(w, tile_idx, seq_len, padded_len, x_pairs, x_q, x_scales, x_is_u8_biased, out_buf, bias, acc_map, single_pass_weights),
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_unified_i8_row_tile_impl<const ACCUMULATE: bool, const HAS_MAP: bool>(
    w: &UnifiedI8RowWeights,
    tile_idx: usize,
    seq_len: usize,
    padded_len: usize,
    x_pairs: Option<&[UnifiedU8PairBlock]>,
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
    let n_blocks = w.n_blocks();
    // SAFETY: `tile_idx < w.out_dim / 16` by caller tile partitioning.
    let tile_body = unsafe { w.tile_body_ptr(tile_idx) };

    #[inline(always)]
    fn bias_at(bias: Option<&[f32]>, row: usize) -> f32 {
        bias.and_then(|b| b.get(row).copied()).unwrap_or(0.0)
    }

    macro_rules! store_4r {
        ($p:expr, $r0:expr, $v4:expr, $bias4:expr) => {{
            let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>($p, acc_map);
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `$p < seq_len` and tile owns disjoint rows `$r0..$r0+4`; SSE2 baseline on x86_64.
            unsafe { store_unified_4r_x86::<ACCUMULATE>(out_buf, dst_p, out_dim, $r0, $v4, $bias4) };
            #[cfg(not(target_arch = "x86_64"))]
            // SAFETY: `$p < seq_len` and tile owns disjoint rows `$r0..$r0+4`.
            unsafe { store_unified_4r_scalar::<ACCUMULATE>(out_buf, dst_p, out_dim, $r0, $v4, $bias4) };
        }};
    }

    #[cfg(not(target_arch = "x86_64"))]
    let _ = (padded_len, x_pairs, single_pass_weights);

    #[cfg(target_arch = "x86_64")]
    if let Some(pairs) = x_pairs {
        if unified_pair_supported() {
            let n_groups = seq_len.div_ceil(8).min(padded_len / 8);
            let pf_hint: i32 = if n_groups > 1 {
                _MM_HINT_T0
            } else if single_pass_weights {
                _MM_HINT_NTA
            } else {
                _MM_HINT_T0
            };
            // Hoist per-tetrad metadata outside the `g` loop while keeping `g` outer so
            // `xp0..xp3` (8..20 KiB) stays 100% L1D-resident across all 4 tetrads and
            // the 16-row weight tile (16..64 KiB) stays warm in private 1 MiB L2.
            // SAFETY: `tile_body` has 4 tetrads interleaved every 128 bytes.
            let tetrad_ptrs: [*const u8; 4] = std::array::from_fn(|sub_t| unsafe { tile_body.add(sub_t * 128) });
            let row_scales: [[f32; 4]; 4] = std::array::from_fn(|sub_t| w.tile_row_scales_4(tile_idx, sub_t));
            let row_sums: [[i32; 4]; 4] = std::array::from_fn(|sub_t| w.row_sums_4(row_base_tile + sub_t * 4));
            let biases: [[f32; 4]; 4] = std::array::from_fn(|sub_t| {
                let r0 = row_base_tile + sub_t * 4;
                [bias_at(bias, r0), bias_at(bias, r0 + 1), bias_at(bias, r0 + 2), bias_at(bias, r0 + 3)]
            });
            for g in 0..n_groups {
                let p_base = g * 8;
                if p_base >= seq_len {
                    break;
                }
                let valid_toks = (seq_len - p_base).min(8);
                let pair_off = g * 4 * n_blocks;
                let dx8: [f32; 8] = x_scales[p_base..p_base + 8].try_into().unwrap();
                let xp0 = &pairs[pair_off..pair_off + n_blocks];
                let xp1 = &pairs[pair_off + n_blocks..pair_off + 2 * n_blocks];
                let xp2 = &pairs[pair_off + 2 * n_blocks..pair_off + 3 * n_blocks];
                let xp3 = &pairs[pair_off + 3 * n_blocks..pair_off + 4 * n_blocks];
                let pf = if g == 0 { pf_hint } else { -1 };

                for sub_t in 0..4usize {
                    let r0 = row_base_tile + sub_t * 4;
                    if !ACCUMULATE && !HAS_MAP {
                        // SAFETY: `tetrad_ptrs[sub_t]` covers `n_blocks * 512` bytes; `out_buf` is
                        // disjointly owned by this tile (`r0..r0+4`) across `0..seq_len`.
                        unsafe {
                            gemm_ukernel_unified_i8_row_4r_8t_vnni512_store(
                                tetrad_ptrs[sub_t],
                                row_scales[sub_t],
                                row_sums[sub_t],
                                biases[sub_t],
                                xp0,
                                xp1,
                                xp2,
                                xp3,
                                &dx8,
                                n_blocks,
                                pf,
                                out_buf.ptr.add(p_base * out_dim + r0),
                                out_dim,
                                valid_toks,
                            );
                        }
                    } else {
                        // SAFETY: `tetrad_ptrs[sub_t]` covers `n_blocks * 512` bytes.
                        let res = unsafe {
                            gemm_ukernel_unified_i8_row_4r_8t_vnni512(
                                tetrad_ptrs[sub_t],
                                row_scales[sub_t],
                                row_sums[sub_t],
                                xp0,
                                xp1,
                                xp2,
                                xp3,
                                &dx8,
                                n_blocks,
                                pf,
                            )
                        };
                        let bias4 = biases[sub_t];
                        for t in 0..valid_toks {
                            store_4r!(p_base + t, r0, [res[0][t], res[1][t], res[2][t], res[3][t]], bias4);
                        }
                    }
                }
            }
            return;
        }
    }

    let in_dim = w.in_dim;
    #[cfg(target_arch = "x86_64")]
    {
        let vnni = detect_vnni_path();
        let use_avx2 = has_avx2();
        let use_avxvnni = has_avxvnni();
        let use_avx512vnni = has_avx512vnni_vl();

        if vnni == VnniPath::None && !x_is_u8_biased && use_avx2 {
            eval_unified_i8_row_tile_range(
                w, tile_idx, seq_len, 0, seq_len, x_q, x_scales, out_buf, bias, ACCUMULATE, acc_map,
            );
            return;
        }

        let isa_mode = select_unified_i8_isa_mode_from(
            x_is_u8_biased, vnni, use_avx2, use_avxvnni, use_avx512vnni, true,
        );
        match isa_mode {
            UNIFIED_ISA_AVX512_VNNI => eval_unified_i8_row_tile_tok_x86::<ACCUMULATE, HAS_MAP, UNIFIED_ISA_AVX512_VNNI>(
                w, tile_idx, row_base_tile, tile_body, in_dim, out_dim, n_blocks, seq_len, x_q, x_scales, x_is_u8_biased, out_buf, bias, acc_map,
            ),
            UNIFIED_ISA_AVX_VNNI => eval_unified_i8_row_tile_tok_x86::<ACCUMULATE, HAS_MAP, UNIFIED_ISA_AVX_VNNI>(
                w, tile_idx, row_base_tile, tile_body, in_dim, out_dim, n_blocks, seq_len, x_q, x_scales, x_is_u8_biased, out_buf, bias, acc_map,
            ),
            UNIFIED_ISA_AVX2_SIGNED => eval_unified_i8_row_tile_tok_x86::<ACCUMULATE, HAS_MAP, UNIFIED_ISA_AVX2_SIGNED>(
                w, tile_idx, row_base_tile, tile_body, in_dim, out_dim, n_blocks, seq_len, x_q, x_scales, x_is_u8_biased, out_buf, bias, acc_map,
            ),
            _ => eval_unified_i8_row_tile_tok_x86::<ACCUMULATE, HAS_MAP, UNIFIED_ISA_SCALAR>(
                w, tile_idx, row_base_tile, tile_body, in_dim, out_dim, n_blocks, seq_len, x_q, x_scales, x_is_u8_biased, out_buf, bias, acc_map,
            ),
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    for sub_t in 0..4usize {
        let r0 = row_base_tile + sub_t * 4;
        let row_scales_4 = w.tile_row_scales_4(tile_idx, sub_t);
        let row_sums_4 = w.row_sums_4(r0);
        // SAFETY: `tile_body + sub_t * 128` covers `n_blocks * 512` bytes.
        let tetrad_ptr = unsafe { tile_body.add(sub_t * 128) };
        let bias4 = [
            bias_at(bias, r0),
            bias_at(bias, r0 + 1),
            bias_at(bias, r0 + 2),
            bias_at(bias, r0 + 3),
        ];
        for p in 0..seq_len {
            let xp = &x_q[p * in_dim..(p + 1) * in_dim];
            let dx = x_scales[p];
            // SAFETY: `tetrad_ptr` and `xp` were validated at entry.
            let d = unsafe {
                vec_dot_unified_i8_row_4r_1t_scalar(
                    tetrad_ptr, row_scales_4, row_sums_4, xp, dx, n_blocks, x_is_u8_biased,
                )
            };
            store_4r!(p, r0, d, bias4);
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) const UNIFIED_ISA_AVX512_VNNI: u8 = 0;

#[cfg(target_arch = "x86_64")]
pub(super) const UNIFIED_ISA_AVX_VNNI: u8 = 1;

#[cfg(target_arch = "x86_64")]
pub(super) const UNIFIED_ISA_AVX2_SIGNED: u8 = 2;

#[cfg(target_arch = "x86_64")]
pub(super) const UNIFIED_ISA_SCALAR: u8 = 3;

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) fn select_unified_i8_isa_mode_from(
    x_is_u8_biased: bool,
    vnni: VnniPath,
    use_avx2: bool,
    use_avxvnni: bool,
    use_avx512vnni: bool,
    fma_ok: bool,
) -> u8 {
    if x_is_u8_biased && vnni == VnniPath::Avx512 && use_avx512vnni && fma_ok {
        UNIFIED_ISA_AVX512_VNNI
    } else if x_is_u8_biased && vnni == VnniPath::Vex && use_avxvnni && use_avx2 {
        UNIFIED_ISA_AVX_VNNI
    } else if !x_is_u8_biased && use_avx2 {
        UNIFIED_ISA_AVX2_SIGNED
    } else {
        UNIFIED_ISA_SCALAR
    }
}

/// Returns the resolved ISA tag for `UnifiedI8Row` dispatch without modifying hot paths.
#[doc(hidden)]
#[inline]
pub fn resolved_unified_i8_isa_tag(x_is_u8_biased: bool) -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        let vnni = detect_vnni_path();
        let use_avx2 = has_avx2();
        if vnni == VnniPath::None && !x_is_u8_biased && use_avx2 {
            return "avx2";
        }
        match select_unified_i8_isa_mode_from(
            x_is_u8_biased,
            vnni,
            use_avx2,
            has_avxvnni(),
            has_avx512vnni_vl(),
            true,
        ) {
            UNIFIED_ISA_AVX512_VNNI => "avx512vnni",
            UNIFIED_ISA_AVX_VNNI => "avxvnni",
            UNIFIED_ISA_AVX2_SIGNED => "avx2",
            _ => "scalar",
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = x_is_u8_biased;
        "scalar"
    }
}

/// Returns the resolved ISA tag for `UnifiedI8RowG128Aux` dispatch without modifying hot paths.
#[doc(hidden)]
#[inline]
pub fn resolved_unified_i8_g128_isa_tag(x_is_u8_biased: bool) -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        let vnni = detect_vnni_path();
        let use_avx2 = has_avx2();
        if vnni == VnniPath::None && !x_is_u8_biased && use_avx2 {
            return "avx2";
        }
        match select_unified_i8_isa_mode_from(
            x_is_u8_biased,
            vnni,
            use_avx2,
            has_avxvnni(),
            has_avx512vnni_vl(),
            has_fma(),
        ) {
            UNIFIED_ISA_AVX512_VNNI => "avx512vnni",
            UNIFIED_ISA_AVX_VNNI => "avxvnni",
            UNIFIED_ISA_AVX2_SIGNED => "avx2",
            _ => "scalar",
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = x_is_u8_biased;
        "scalar"
    }
}

/// Returns the resolved ISA tag for `in_place_gelu_f32` dispatch (at vector lengths `>= 16`).
#[doc(hidden)]
#[inline]
pub fn resolved_gelu_isa_tag() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512f() && has_fma() {
            "avx512"
        } else if has_avx2() && has_fma() {
            "avx2"
        } else {
            "scalar"
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        "scalar"
    }
}

/// Returns the resolved ISA tag for `fused_residual_add_rmsnorm` / `fused_rmsnorm` dispatch at width `d`.
#[doc(hidden)]
#[inline]
pub fn resolved_rmsnorm_isa_tag(d: usize) -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        match ResidualRmsnormIsa::detect() {
            ResidualRmsnormIsa::Avx512Fma if d >= 16 => "avx512",
            ResidualRmsnormIsa::Avx512Fma | ResidualRmsnormIsa::Avx2Fma if d >= 8 => "avx2",
            _ => "scalar",
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = d;
        "scalar"
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn eval_unified_i8_row_tile_tok_x86<const ACCUMULATE: bool, const HAS_MAP: bool, const ISA_MODE: u8>(
    w: &UnifiedI8RowWeights,
    tile_idx: usize,
    row_base_tile: usize,
    tile_body: *const u8,
    in_dim: usize,
    out_dim: usize,
    n_blocks: usize,
    seq_len: usize,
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
        let row_sums_4 = w.row_sums_4(r0);
        // SAFETY: `tile_body + sub_t * 128` covers `n_blocks * 512` bytes.
        let tetrad_ptr = unsafe { tile_body.add(sub_t * 128) };
        let bias4 = [
            bias_at(bias, r0),
            bias_at(bias, r0 + 1),
            bias_at(bias, r0 + 2),
            bias_at(bias, r0 + 3),
        ];

        if ISA_MODE == UNIFIED_ISA_AVX512_VNNI {
            for p in 0..seq_len {
                let xp = &x_q[p * in_dim..(p + 1) * in_dim];
                let dx = x_scales[p];
                // SAFETY: `use_avx512vnni` and `x_is_u8_biased` verified at dispatch; `tetrad_ptr` and `xp` validated at entry.
                let d = unsafe {
                    vec_dot_unified_i8_row_4r_1t_vnni512(
                        tetrad_ptr, row_scales_4, row_sums_4, xp, dx, n_blocks,
                    )
                };
                let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>(p, acc_map);
                // SAFETY: `p < seq_len` and tile owns disjoint rows `r0..r0+4`; SSE2 baseline on x86_64.
                unsafe { store_unified_4r_x86::<ACCUMULATE>(out_buf, dst_p, out_dim, r0, d, bias4) };
            }
        } else if ISA_MODE == UNIFIED_ISA_AVX_VNNI {
            let mut p = 0usize;
            while p + 2 <= seq_len {
                let x0 = &x_q[p * in_dim..(p + 1) * in_dim];
                let x1 = &x_q[(p + 1) * in_dim..(p + 2) * in_dim];
                // SAFETY: `use_avxvnni && use_avx2` and `x_is_u8_biased` verified at dispatch; inputs validated at entry.
                let res = unsafe {
                    gemm_ukernel_unified_i8_row_4r_2t_avxvnni(
                        tetrad_ptr,
                        row_scales_4,
                        row_sums_4,
                        x0,
                        x1,
                        x_scales[p],
                        x_scales[p + 1],
                        n_blocks,
                    )
                };
                for t in 0..2usize {
                    let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>(p + t, acc_map);
                    // SAFETY: `p + t < seq_len` and tile owns disjoint rows `r0..r0+4`.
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
            if p < seq_len {
                let xp = &x_q[p * in_dim..(p + 1) * in_dim];
                // SAFETY: `use_avxvnni && use_avx2` and `x_is_u8_biased` verified at dispatch; inputs validated at entry.
                let d = unsafe {
                    vec_dot_unified_i8_row_4r_1t_avxvnni(
                        tetrad_ptr, row_scales_4, row_sums_4, xp, x_scales[p], n_blocks,
                    )
                };
                let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>(p, acc_map);
                // SAFETY: `p < seq_len` and tile owns disjoint rows `r0..r0+4`.
                unsafe { store_unified_4r_x86::<ACCUMULATE>(out_buf, dst_p, out_dim, r0, d, bias4) };
            }
        } else if ISA_MODE == UNIFIED_ISA_AVX2_SIGNED {
            let mut p = 0usize;
            while p + 2 <= seq_len {
                let x0 = &x_q[p * in_dim..(p + 1) * in_dim];
                let x1 = &x_q[(p + 1) * in_dim..(p + 2) * in_dim];
                // SAFETY: `!x_is_u8_biased && use_avx2` verified at dispatch; inputs validated at entry.
                let res = unsafe {
                    gemm_ukernel_unified_i8_row_4r_2t_avx2(
                        tetrad_ptr,
                        row_scales_4,
                        x0,
                        x1,
                        x_scales[p],
                        x_scales[p + 1],
                        n_blocks,
                    )
                };
                for t in 0..2usize {
                    let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>(p + t, acc_map);
                    // SAFETY: `p + t < seq_len` and tile owns disjoint rows `r0..r0+4`.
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
            if p < seq_len {
                let xp = &x_q[p * in_dim..(p + 1) * in_dim];
                // SAFETY: `!x_is_u8_biased && use_avx2` verified at dispatch; inputs validated at entry.
                let d = unsafe {
                    vec_dot_unified_i8_row_4r_1t_avx2(
                        tetrad_ptr, row_scales_4, xp, x_scales[p], n_blocks,
                    )
                };
                let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>(p, acc_map);
                // SAFETY: `p < seq_len` and tile owns disjoint rows `r0..r0+4`.
                unsafe { store_unified_4r_x86::<ACCUMULATE>(out_buf, dst_p, out_dim, r0, d, bias4) };
            }
        } else {
            for p in 0..seq_len {
                let xp = &x_q[p * in_dim..(p + 1) * in_dim];
                // SAFETY: `tetrad_ptr` and `xp` were validated at entry.
                let d = unsafe {
                    vec_dot_unified_i8_row_4r_1t_scalar(
                        tetrad_ptr, row_scales_4, row_sums_4, xp, x_scales[p], n_blocks, x_is_u8_biased,
                    )
                };
                let dst_p = unified_dst_row::<ACCUMULATE, HAS_MAP>(p, acc_map);
                // SAFETY: `p < seq_len` and tile owns disjoint rows `r0..r0+4`.
                unsafe { store_unified_4r_x86::<ACCUMULATE>(out_buf, dst_p, out_dim, r0, d, bias4) };
            }
        }
    }
}

pub(super) fn validate_unified_i8_weights(
    w: &UnifiedI8RowWeights,
    require_g128: bool,
) -> Result<(), GeruError> {
    let expected_aux_kind = if require_g128 {
        UnifiedAuxKind::Group128I16
    } else {
        UnifiedAuxKind::RowI32
    };
    if w.aux_kind != expected_aux_kind {
        return Err(GeruError::Custom(format!(
            "UnifiedI8RowWeights aux_kind mismatch: expected {:?}, got {:?}",
            expected_aux_kind, w.aux_kind
        )));
    }
    let k_align = if require_g128 { 128 } else { 32 };
    if w.in_dim == 0 || w.out_dim == 0 || w.in_dim % k_align != 0 || w.out_dim % 16 != 0 {
        return Err(GeruError::DimensionMismatch {
            expected: vec![k_align as u64, 16],
            actual: vec![w.in_dim as u64, w.out_dim as u64],
            context: "UnifiedI8RowWeights shape alignment invalid".to_string(),
        });
    }
    let n_tiles = w.out_dim / 16;
    let tile_stride = w
        .in_dim
        .checked_mul(16)
        .and_then(|v| v.checked_add(64))
        .ok_or_else(|| GeruError::Custom("UnifiedI8RowWeights tile_stride overflow".into()))?;
    let panel_needed = n_tiles
        .checked_mul(tile_stride)
        .ok_or_else(|| GeruError::Custom("UnifiedI8RowWeights panel size overflow".into()))?;
    if w.panel_bytes().len() < panel_needed {
        return Err(GeruError::DimensionMismatch {
            expected: vec![panel_needed as u64],
            actual: vec![w.panel_bytes().len() as u64],
            context: "UnifiedI8RowWeights panel buffer too small".to_string(),
        });
    }
    let aux_needed = match w.aux_kind {
        UnifiedAuxKind::RowI32 => w.out_dim.checked_mul(4),
        UnifiedAuxKind::Group128I16 => (w.out_dim)
            .checked_mul(w.in_dim / 128)
            .and_then(|v| v.checked_mul(2)),
    }
    .ok_or_else(|| GeruError::Custom("UnifiedI8RowWeights aux size overflow".into()))?;
    if w.aux_bytes().len() < aux_needed {
        return Err(GeruError::DimensionMismatch {
            expected: vec![aux_needed as u64],
            actual: vec![w.aux_bytes().len() as u64],
            context: "UnifiedI8RowWeights aux buffer too small".to_string(),
        });
    }
    Ok(())
}

pub(super) fn validate_unified_i8_weights_and_out(
    w: &UnifiedI8RowWeights,
    seq_len: usize,
    out_len: usize,
    bias: Option<&[f32]>,
    dst_row_map: Option<&[usize]>,
    require_g128: bool,
) -> Result<(), GeruError> {
    validate_unified_i8_weights(w, require_g128)?;
    if let Some(b) = bias {
        if b.len() < w.out_dim {
            return Err(GeruError::DimensionMismatch {
                expected: vec![w.out_dim as u64],
                actual: vec![b.len() as u64],
                context: "UnifiedI8 bias buffer too small".to_string(),
            });
        }
    }
    if let Some(m) = dst_row_map {
        validate_dst_row_map(m, seq_len, out_len, w.out_dim)?;
    } else {
        let out_needed = seq_len
            .checked_mul(w.out_dim)
            .ok_or_else(|| GeruError::Custom("UnifiedI8 output buffer size overflow".into()))?;
        if out_len < out_needed {
            return Err(GeruError::DimensionMismatch {
                expected: vec![out_needed as u64],
                actual: vec![out_len as u64],
                context: "UnifiedI8 output buffer too small".to_string(),
            });
        }
    }
    Ok(())
}

#[inline]
fn unified_pair_active(x_pairs: Option<&[UnifiedU8PairBlock]>) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        x_pairs.is_some() && unified_pair_supported()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = x_pairs;
        false
    }
}

pub(super) fn validate_unified_i8_act_row(
    in_dim: usize,
    seq_len: usize,
    padded_len: usize,
    x_pairs: Option<&[UnifiedU8PairBlock]>,
    x_q: &[u8],
    x_scales: &[f32],
) -> Result<(), GeruError> {
    if padded_len < seq_len {
        return Err(GeruError::Custom(format!(
            "UnifiedI8 padded_len={} < seq_len={}",
            padded_len, seq_len
        )));
    }
    if let Some(pairs) = x_pairs {
        if padded_len % 8 != 0 {
            return Err(GeruError::Custom(format!(
                "UnifiedI8 pair padded_len={} invalid for seq_len={} (must be 8-aligned)",
                padded_len, seq_len
            )));
        }
        let needed = (padded_len / 2)
            .checked_mul(in_dim / 32)
            .ok_or_else(|| GeruError::Custom("UnifiedI8 pair activation overflow".into()))?;
        if pairs.len() < needed {
            return Err(GeruError::DimensionMismatch {
                expected: vec![needed as u64],
                actual: vec![pairs.len() as u64],
                context: "UnifiedI8 pair activation buffer too small".to_string(),
            });
        }
    }
    if unified_pair_active(x_pairs) {
        if x_scales.len() < padded_len {
            return Err(GeruError::DimensionMismatch {
                expected: vec![padded_len as u64],
                actual: vec![x_scales.len() as u64],
                context: "UnifiedI8 pair x_scales buffer too small".to_string(),
            });
        }
    } else {
        let q_needed = seq_len
            .checked_mul(in_dim)
            .ok_or_else(|| GeruError::Custom("UnifiedI8 x_q overflow".into()))?;
        if x_q.len() < q_needed {
            return Err(GeruError::DimensionMismatch {
                expected: vec![q_needed as u64],
                actual: vec![x_q.len() as u64],
                context: "UnifiedI8 x_q buffer too small".to_string(),
            });
        }
        if x_scales.len() < seq_len {
            return Err(GeruError::DimensionMismatch {
                expected: vec![seq_len as u64],
                actual: vec![x_scales.len() as u64],
                context: "UnifiedI8 x_scales buffer too small".to_string(),
            });
        }
    }
    Ok(())
}

/// Evaluates `Q, K, V` projections against `UnifiedI8RowWeights` in a single work-stealing thread-pool dispatch.
#[allow(clippy::too_many_arguments)]
pub fn matmul_fused_qkv_unified_i8_row(
    w_q: &UnifiedI8RowWeights,
    w_k: &UnifiedI8RowWeights,
    w_v: &UnifiedI8RowWeights,
    scratch: &UnifiedActScratch,
    seq_len: usize,
    q_out: &mut [f32],
    k_out: &mut [f32],
    v_out: &mut [f32],
    q_bias: Option<&[f32]>,
    k_bias: Option<&[f32]>,
    v_bias: Option<&[f32]>,
    num_threads: usize,
) -> Result<(), GeruError> {
    if seq_len == 0 {
        return Ok(());
    }
    if w_q.in_dim != w_k.in_dim || w_q.in_dim != w_v.in_dim {
        return Err(GeruError::DimensionMismatch {
            expected: vec![w_q.in_dim as u64],
            actual: vec![w_k.in_dim as u64, w_v.in_dim as u64],
            context: "matmul_fused_qkv_unified_i8_row: Q/K/V in_dim mismatch".to_string(),
        });
    }
    validate_unified_i8_weights_and_out(w_q, seq_len, q_out.len(), q_bias, None, false)?;
    validate_unified_i8_weights_and_out(w_k, seq_len, k_out.len(), k_bias, None, false)?;
    validate_unified_i8_weights_and_out(w_v, seq_len, v_out.len(), v_bias, None, false)?;
    let use_pair = scratch.active_is_pair && seq_len >= 8 && unified_pair_supported();
    let padded_len = if use_pair {
        seq_len
            .div_ceil(8)
            .checked_mul(8)
            .ok_or_else(|| GeruError::Custom("padded_len overflow".into()))?
    } else {
        seq_len
    };
    let x_pairs = if use_pair { Some(scratch.u8_pairs.as_slice()) } else { None };
    let x_q = scratch.q_bytes.as_slice();
    let x_scales = scratch.row_scales.as_slice();
    validate_unified_i8_act_row(w_q.in_dim, seq_len, padded_len, x_pairs, x_q, x_scales)?;
    let x_is_u8_biased = if use_pair { true } else { unified_vnni_u8_mode() };

    let q_tiles = w_q.out_dim / 16;
    let k_tiles = w_k.out_dim / 16;
    let v_tiles = w_v.out_dim / 16;
    let total_tiles = q_tiles + k_tiles + v_tiles;
    let single_pass = total_tiles * 16 * w_q.in_dim > 8 * 1024 * 1024;

    let q_buf = DisjointOutputBuffer { ptr: q_out.as_mut_ptr(), len: q_out.len() };
    let k_buf = DisjointOutputBuffer { ptr: k_out.as_mut_ptr(), len: k_out.len() };
    let v_buf = DisjointOutputBuffer { ptr: v_out.as_mut_ptr(), len: v_out.len() };

    let run_tile = |tile_idx: usize| {
        if tile_idx < q_tiles {
            eval_unified_i8_row_tile(
                w_q, tile_idx, seq_len, padded_len, x_pairs, x_q, x_scales, x_is_u8_biased,
                q_buf, q_bias, false, None, single_pass,
            );
        } else if tile_idx < q_tiles + k_tiles {
            eval_unified_i8_row_tile(
                w_k, tile_idx - q_tiles, seq_len, padded_len, x_pairs, x_q, x_scales, x_is_u8_biased,
                k_buf, k_bias, false, None, single_pass,
            );
        } else {
            eval_unified_i8_row_tile(
                w_v, tile_idx - q_tiles - k_tiles, seq_len, padded_len, x_pairs, x_q, x_scales, x_is_u8_biased,
                v_buf, v_bias, false, None, single_pass,
            );
        }
    };

    if num_threads <= 1 || total_tiles <= 1 {
        for idx in 0..total_tiles {
            run_tile(idx);
        }
        return Ok(());
    }

    let next = AtomicUsize::new(0);
    let eff_workers = global_thread_pool().effective_worker_count(num_threads).min(MAX_STACK_TASKS);
    #[cfg(target_arch = "x86_64")]
    let avx2_split_ok = x_pairs.is_none() && !x_is_u8_biased && detect_vnni_path() == VnniPath::None && has_avx2();
    #[cfg(not(target_arch = "x86_64"))]
    let avx2_split_ok = false;
    let (full_tiles, rem_tiles, k_split, total_work) = if avx2_split_ok {
        avx2_remainder_split(eff_workers, total_tiles, seq_len, 18)
    } else {
        (total_tiles, 0, 1, total_tiles)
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
                    run_tile(work_idx);
                } else {
                    #[cfg(target_arch = "x86_64")]
                    {
                        let rem_idx = work_idx - full_tiles;
                        let tile_idx = full_tiles + (rem_idx % rem_tiles);
                        let wave = rem_idx / rem_tiles;
                        let (ps, pe) = token_slice_bounds(seq_len, k_split, wave);
                        if tile_idx < q_tiles {
                            eval_unified_i8_row_tile_range(
                                w_q, tile_idx, seq_len, ps, pe, x_q, x_scales, q_buf, q_bias, false, None,
                            );
                        } else if tile_idx < q_tiles + k_tiles {
                            eval_unified_i8_row_tile_range(
                                w_k, tile_idx - q_tiles, seq_len, ps, pe, x_q, x_scales, k_buf, k_bias, false, None,
                            );
                        } else {
                            eval_unified_i8_row_tile_range(
                                w_v, tile_idx - q_tiles - k_tiles, seq_len, ps, pe, x_q, x_scales, v_buf, v_bias, false, None,
                            );
                        }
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

/// Evaluates `K, V` projections against `UnifiedI8RowWeights` in a single thread-pool dispatch
/// (for final layer `L-1` sliced `N=1` / `N=M` passes).
#[allow(clippy::too_many_arguments)]
pub fn matmul_fused_kv_unified_i8_row(
    w_k: &UnifiedI8RowWeights,
    w_v: &UnifiedI8RowWeights,
    scratch: &UnifiedActScratch,
    seq_len: usize,
    k_out: &mut [f32],
    v_out: &mut [f32],
    k_bias: Option<&[f32]>,
    v_bias: Option<&[f32]>,
    num_threads: usize,
) -> Result<(), GeruError> {
    if seq_len == 0 {
        return Ok(());
    }
    if w_k.in_dim != w_v.in_dim {
        return Err(GeruError::DimensionMismatch {
            expected: vec![w_k.in_dim as u64],
            actual: vec![w_v.in_dim as u64],
            context: "matmul_fused_kv_unified_i8_row: K/V in_dim mismatch".to_string(),
        });
    }
    validate_unified_i8_weights_and_out(w_k, seq_len, k_out.len(), k_bias, None, false)?;
    validate_unified_i8_weights_and_out(w_v, seq_len, v_out.len(), v_bias, None, false)?;
    let use_pair = scratch.active_is_pair && seq_len >= 8 && unified_pair_supported();
    let padded_len = if use_pair {
        seq_len
            .div_ceil(8)
            .checked_mul(8)
            .ok_or_else(|| GeruError::Custom("padded_len overflow".into()))?
    } else {
        seq_len
    };
    let x_pairs = if use_pair { Some(scratch.u8_pairs.as_slice()) } else { None };
    let x_q = scratch.q_bytes.as_slice();
    let x_scales = scratch.row_scales.as_slice();
    validate_unified_i8_act_row(w_k.in_dim, seq_len, padded_len, x_pairs, x_q, x_scales)?;
    let x_is_u8_biased = if use_pair { true } else { unified_vnni_u8_mode() };

    let k_tiles = w_k.out_dim / 16;
    let v_tiles = w_v.out_dim / 16;
    let total_tiles = k_tiles + v_tiles;
    let single_pass = total_tiles * 16 * w_k.in_dim > 8 * 1024 * 1024;

    let k_buf = DisjointOutputBuffer { ptr: k_out.as_mut_ptr(), len: k_out.len() };
    let v_buf = DisjointOutputBuffer { ptr: v_out.as_mut_ptr(), len: v_out.len() };

    let run_tile = |tile_idx: usize| {
        if tile_idx < k_tiles {
            eval_unified_i8_row_tile(
                w_k, tile_idx, seq_len, padded_len, x_pairs, x_q, x_scales, x_is_u8_biased,
                k_buf, k_bias, false, None, single_pass,
            );
        } else {
            eval_unified_i8_row_tile(
                w_v, tile_idx - k_tiles, seq_len, padded_len, x_pairs, x_q, x_scales, x_is_u8_biased,
                v_buf, v_bias, false, None, single_pass,
            );
        }
    };

    if num_threads <= 1 || total_tiles <= 1 {
        for idx in 0..total_tiles {
            run_tile(idx);
        }
        return Ok(());
    }
    let next = AtomicUsize::new(0);
    let workers = global_thread_pool().effective_worker_count(num_threads).min(MAX_STACK_TASKS).min(total_tiles);
    let mut tasks: [Option<_>; MAX_STACK_TASKS] = std::array::from_fn(|_| None);
    for slot in tasks.iter_mut().take(workers) {
        let next_ref = &next;
        *slot = Some(move || {
            loop {
                let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= total_tiles {
                    break;
                }
                run_tile(idx);
            }
        });
    }
    global_thread_pool().execute_batch_scoped_slice(&mut tasks[..workers])
}

/// Evaluates a single `UnifiedI8Row` projection (e.g. `W_o` or `Q`) reading from `UnifiedActScratch`.
#[allow(clippy::too_many_arguments)]
pub fn matmul_unified_i8_row(
    w: &UnifiedI8RowWeights,
    scratch: &UnifiedActScratch,
    seq_len: usize,
    out_slice: &mut [f32],
    bias: Option<&[f32]>,
    accumulate: bool,
    dst_row_map: Option<&[usize]>,
    num_threads: usize,
) -> Result<(), GeruError> {
    if seq_len == 0 || w.out_dim == 0 || w.in_dim == 0 {
        return Ok(());
    }
    if let Some(m) = dst_row_map {
        validate_dst_row_map(m, seq_len, out_slice.len(), w.out_dim)?;
    }
    let use_pair = scratch.active_is_pair && seq_len >= 8 && unified_pair_supported();
    let padded_len = if use_pair {
        seq_len.div_ceil(8).checked_mul(8).ok_or_else(|| {
            GeruError::Custom("UnifiedI8 padded_len overflow".into())
        })?
    } else {
        seq_len
    };
    let x_pairs = if use_pair { Some(scratch.u8_pairs.as_slice()) } else { None };
    let x_q = scratch.q_bytes.as_slice();
    let x_scales = scratch.row_scales.as_slice();
    let x_is_u8_biased = if use_pair { true } else { unified_vnni_u8_mode() };

    matmul_unified_i8_row_slices(
        w,
        seq_len,
        padded_len,
        x_pairs,
        x_q,
        x_scales,
        x_is_u8_biased,
        out_slice,
        bias,
        accumulate,
        dst_row_map,
        num_threads,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_unified_i8_row_slices(
    w: &UnifiedI8RowWeights,
    seq_len: usize,
    padded_len: usize,
    x_pairs: Option<&[UnifiedU8PairBlock]>,
    x_q: &[u8],
    x_scales: &[f32],
    x_is_u8_biased: bool,
    out_slice: &mut [f32],
    bias: Option<&[f32]>,
    accumulate: bool,
    dst_row_map: Option<&[usize]>,
    num_threads: usize,
) -> Result<(), GeruError> {
    if seq_len == 0 || w.out_dim == 0 || w.in_dim == 0 {
        return Ok(());
    }
    validate_unified_i8_weights_and_out(w, seq_len, out_slice.len(), bias, dst_row_map, false)?;
    validate_unified_i8_act_row(w.in_dim, seq_len, padded_len, x_pairs, x_q, x_scales)?;
    let n_tiles = w.out_dim / 16;
    let total_weight_bytes = w.out_dim.saturating_mul(w.in_dim);
    let single_pass = total_weight_bytes > 8 * 1024 * 1024;
    let out_buf = DisjointOutputBuffer { ptr: out_slice.as_mut_ptr(), len: out_slice.len() };

    if num_threads <= 1 || n_tiles <= 1 {
        for tile_idx in 0..n_tiles {
            eval_unified_i8_row_tile(
                w, tile_idx, seq_len, padded_len, x_pairs, x_q, x_scales, x_is_u8_biased,
                out_buf, bias, accumulate, dst_row_map, single_pass,
            );
        }
        return Ok(());
    }

    let use_pair = unified_pair_active(x_pairs);

    // Wave-split on small weight matrices (<= 4 MiB) for 16-thread balance
    let wave_tokens = if dst_row_map.is_none()
        && !accumulate
        && use_pair
        && n_tiles < 128
        && total_weight_bytes <= 4 * 1024 * 1024
        && padded_len >= 128
    {
        128usize
    } else {
        padded_len
    };
    let n_waves = padded_len.div_ceil(wave_tokens);
    let total_work = n_waves * n_tiles;
    let n_blocks = w.n_blocks();
    let out_base_addr = out_buf.ptr as usize;
    let out_base_len = out_buf.len;

    let next = AtomicUsize::new(0);
    let eff_workers = global_thread_pool().effective_worker_count(num_threads).min(MAX_STACK_TASKS);
    #[cfg(target_arch = "x86_64")]
    let avx2_split_ok = !use_pair
        && !x_is_u8_biased
        && dst_row_map.is_none()
        && n_waves == 1
        && detect_vnni_path() == VnniPath::None
        && has_avx2();
    #[cfg(not(target_arch = "x86_64"))]
    let avx2_split_ok = false;
    let (full_tiles, rem_tiles, k_split, eff_total_work) = if avx2_split_ok {
        avx2_remainder_split(eff_workers, n_tiles, seq_len, 18)
    } else {
        (n_tiles, 0, 1, total_work)
    };
    let workers = eff_workers.min(eff_total_work);
    let mut tasks: [Option<_>; MAX_STACK_TASKS] = std::array::from_fn(|_| None);
    for slot in tasks.iter_mut().take(workers) {
        let next_ref = &next;
        *slot = Some(move || {
            loop {
                let work_idx = next_ref.fetch_add(1, Ordering::Relaxed);
                if work_idx >= eff_total_work {
                    break;
                }
                if rem_tiles > 0 && work_idx >= full_tiles {
                    #[cfg(target_arch = "x86_64")]
                    {
                        let rem_idx = work_idx - full_tiles;
                        let tile_idx = full_tiles + (rem_idx % rem_tiles);
                        let wave = rem_idx / rem_tiles;
                        let (ps, pe) = token_slice_bounds(seq_len, k_split, wave);
                        eval_unified_i8_row_tile_range(
                            w, tile_idx, seq_len, ps, pe, x_q, x_scales, out_buf, bias, accumulate, dst_row_map,
                        );
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        let _ = k_split;
                    }
                    continue;
                }
                let wave_idx = work_idx / n_tiles;
                let tile_idx = work_idx % n_tiles;
                let tok_start = wave_idx * wave_tokens;
                if tok_start >= seq_len {
                    continue;
                }
                let tok_chunk = (padded_len - tok_start).min(wave_tokens);
                let real_chunk = (seq_len - tok_start).min(tok_chunk);
                let wave_pairs = if use_pair {
                    x_pairs.map(|xp| {
                        let s = (tok_start / 2) * n_blocks;
                        let e = ((tok_start + tok_chunk) / 2) * n_blocks;
                        &xp[s..e]
                    })
                } else {
                    None
                };
                let wave_q = if use_pair {
                    &[]
                } else {
                    &x_q[tok_start * w.in_dim..(tok_start + real_chunk) * w.in_dim]
                };
                let wave_scales = if use_pair {
                    &x_scales[tok_start..tok_start + tok_chunk]
                } else {
                    &x_scales[tok_start..tok_start + real_chunk]
                };
                let wave_out = if n_waves == 1 {
                    out_buf
                } else {
                    DisjointOutputBuffer {
                        // SAFETY: `tok_start < seq_len` and this wave exclusively owns rows `tok_start..tok_start + real_chunk`.
                        ptr: unsafe { (out_base_addr as *mut f32).add(tok_start * w.out_dim) },
                        len: out_base_len.saturating_sub(tok_start * w.out_dim),
                    }
                };
                eval_unified_i8_row_tile(
                    w, tile_idx, real_chunk, tok_chunk, wave_pairs, wave_q, wave_scales, x_is_u8_biased,
                    wave_out, bias, accumulate, dst_row_map, single_pass,
                );
            }
        });
    }
    global_thread_pool().execute_batch_scoped_slice(&mut tasks[..workers])
}
