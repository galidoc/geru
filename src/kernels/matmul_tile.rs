// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Tile-level GEMM and paired gate/up execution kernels.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use crate::error::GeruError;
use crate::quant::f16_to_f32;
use crate::types::GgmlType;

use super::gemm_q8_4t::{gemm_ukernel_q8_0_q8_1_4r_4t_fast, vec_dot_q8_0_q8_1, vec_dot_q8_0_q8_1_4tok};
use super::gemm_q8_avx512::{ROWQ8_WIDE_K_ACC_TLS, ROWQ8_WIDE_K_MC_SUB, ZMM_ACC_ROWQ8_FLOATS, vec_dot_q8_0_q8_1_pair_scalar_row, vec_dot_q8_0_rowq8_pair_scalar_row};
#[cfg(target_arch = "x86_64")]
use super::gemm_q8_avx512::{finalize_rowq8_4r_8t_acc_avx512, gemm_ukernel_blockq8_4r_8t_vnni512_panel, gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw_bcast, gemm_ukernel_q8_0_q8_1_gateup_4r_8t_vnni512_raw_bcast_mode, gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw, gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw_panel, gemm_ukernel_rowq8_4r_8t_vnni512_panel_kslice};
use super::isa::{VnniPath, has_avx2, has_avx512vnni_vl, has_avxvnni, has_f16c, has_fma, pair_q8_1_supported};
use super::matmul_dispatch::{vec_dot_blockq8_panel_f32_row_scalar, vec_dot_blockq8_panel_q8_1_4r_1t_scalar, vec_dot_rowq8_panel_q8_1_4r_1t_scalar};
#[cfg(target_arch = "x86_64")]
use super::matmul_dispatch::{vec_dot_blockq8_panel_pair_row_scalar, vec_dot_blockq8_panel_q8_1_4r_1t_vnni512, vec_dot_rowq8_panel_q8_1_4r_1t_vnni512};
use super::quant_blocks::{BLOCKQ8_SCALES_STEP_BYTES, Blockq8PanelWeights, CanonicalFormat, ROWQ8_PANEL_LANE_STEP_BYTES, ROWQ8_PANEL_REC_BYTES, Rowq8PairWeights};
use super::quant_q8_1::{BlockQ8_1, BlockQ8_1Pair, compute_block_corr_8t_with_isa, compute_pair_corr_8t_with_isa};
use super::thread_pool::{DisjointOutputBuffer};
#[cfg(not(target_arch = "x86_64"))]
use super::unified_row_dispatch::{store_unified_4r_scalar};
#[cfg(target_arch = "x86_64")]
use super::unified_row_dispatch::{store_unified_4r_x86};
use super::vec_dot::{gemm_ukernel_bf16_3r_4t, gemm_ukernel_f16_3r_4t, gemm_ukernel_f32_3r_4t, gemm_ukernel_q4_0_3r_4t, gemm_ukernel_q8_0_3r_4t, vec_dot, vec_dot_f16_4tok, vec_dot_q4_0_4tok, vec_dot_q8_0, vec_dot_q8_0_4tok};

// Multi-Threaded Row-Tiled GEMV / GEMM

/// Computes `Y = X * W^T` where `X in R^(N x d_in)` and `W in R^(d_out x d_in)`.
///
// clippy: the `x_q8_1.unwrap()` is guarded by `x_q8_1.is_some()` in the branch above;
// restructuring the ~200-line tile body under `if let Some` would churn the hot path only
// to satisfy the lint.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn compute_gemm_tile(
    start_row: usize,
    end_row: usize,
    w_bytes: &[u8],
    row_bytes: usize,
    ggml_type: GgmlType,
    in_dim: usize,
    out_dim: usize,
    seq_len: usize,
    n_blocks_4: usize,
    x_slice: &[f32],
    x_q8_1: Option<&[BlockQ8_1]>,
    x_pairs: Option<&[BlockQ8_1Pair]>,
    out_buf: DisjointOutputBuffer,
    row_offset: usize,
    bias: Option<&[f32]>,
    accumulate: bool,
    acc_map: Option<&[usize]>,
    pair_real_len: Option<usize>,
    rowq8: Option<&Rowq8PairWeights>,
    corr: Option<&[f32]>,
) -> Result<(), GeruError> {
    compute_gemm_tile_ext(
        start_row,
        end_row,
        w_bytes,
        row_bytes,
        ggml_type,
        in_dim,
        out_dim,
        seq_len,
        n_blocks_4,
        x_slice,
        x_q8_1,
        x_pairs,
        out_buf,
        row_offset,
        bias,
        accumulate,
        acc_map,
        pair_real_len,
        rowq8,
        corr,
        None,
        None,
    )
}

#[inline(always)]
fn gemm_dst_row<const ACCUMULATE: bool, const HAS_MAP: bool>(
    p: usize,
    acc_map: Option<&[usize]>,
) -> usize {
    if ACCUMULATE && HAS_MAP {
        if let Some(m) = acc_map {
            debug_assert!(p < m.len(), "dst_row_map shorter than activation rows");
            m.get(p).copied().unwrap_or(p)
        } else {
            p
        }
    } else {
        p
    }
}

#[allow(clippy::unnecessary_unwrap, clippy::too_many_arguments)]
#[inline]
pub(super) fn compute_gemm_tile_ext(
    start_row: usize,
    end_row: usize,
    w_bytes: &[u8],
    row_bytes: usize,
    ggml_type: GgmlType,
    in_dim: usize,
    out_dim: usize,
    seq_len: usize,
    _n_blocks_4: usize,
    x_slice: &[f32],
    x_q8_1: Option<&[BlockQ8_1]>,
    x_pairs: Option<&[BlockQ8_1Pair]>,
    out_buf: DisjointOutputBuffer,
    row_offset: usize,
    bias: Option<&[f32]>,
    // In-place residual mode: when `true`, the epilogue does
    // `dst[p * out_dim + ro] += val` instead of `= val` (used only by the fused
    // W_down + residual path); every other caller stores once.
    accumulate: bool,
    // Activation row -> destination hidden row map for scatter accumulate
    // (batched / late-chunk pooling); None = identity. Only read when
    // `accumulate` is true.
    acc_map: Option<&[usize]>,
    // Zero-padded pair mode (see `matmul_row_tiled_dispatch`): when Some,
    // `seq_len` is the padded token count and this is the real row count the
    // epilogue must store; None = unpadded caller, seq_len is exact (and the
    // exact `seq_len % 8 == 0` pair condition applies).
    pair_real_len: Option<usize>,
    // Rowq8 weights: when Some, `w_bytes` IS the requantized tensor
    // (`rq.bytes`) and the tile runs the rowq8 pair ukernel with `rq.row_scales`.
    // Format-aware row stride: the fused-SwiGLU hooks pass
    // the source Q8_0 layout stride; with a requant view armed the weight row
    // stride is `rq.row_bytes()` -- byte-neutral for U8128, but U4128 rows are
    // 0.5x, so the caller stride would corrupt every tile's weight addressing.
    rowq8: Option<&Rowq8PairWeights>,
    corr: Option<&[f32]>,
    blockq8: Option<&Blockq8PanelWeights>,
    block_corr: Option<&[f32]>,
) -> Result<(), GeruError> {
    let row_bytes = rowq8
        .map(|rq| rq.row_bytes())
        .or_else(|| blockq8.map(|bq| bq.row_bytes()))
        .unwrap_or(row_bytes);
    let n_blocks_per_tok = in_dim.div_ceil(32);

    // Paired 512-bit ZMM VNNI tile (MR = 4 weight rows x NR = 8 tokens).
    // Engages only when the caller already emitted pair-layout activations AND
    // every dispatch precondition holds (contiguous layout + full 8-token groups;
    // sub-8-token calls including the final-layer N=1 sliced path keep the
    // token-major 4r_4t pipeline). The pair branch owns the whole tile
    // (weight-row remainders included), then never touches the f32/token-major
    // pathways below.
    if (ggml_type == GgmlType::Q8_0 || rowq8.is_some() || blockq8.is_some()) && x_pairs.is_some() {
        // Padded pair branch: when the caller passes `pair_real_len` (padded
        // dispatch), real_len < seq_len and the epilogue skips token stores
        // >= real_len. Unpadded callers keep the whole-8-token-group precondition.
        let eligible = {
            #[cfg(target_arch = "x86_64")]
            {
                in_dim >= 32
                    && in_dim % 32 == 0
                    && out_dim % 4 == 0
                    && seq_len >= 8
                    && seq_len % 8 == 0
                    && pair_real_len.is_none_or(|real_len| real_len <= seq_len)
                    && pair_q8_1_supported()
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                false
            }
        };
        if eligible {
            // SAFETY: the dispatch chain above pinned the CPU features required by this variant; the call only touches the equal-length caller slices.
            return unsafe {
                compute_gemm_tile_pairs(
                    start_row,
                    end_row,
                    w_bytes,
                    row_bytes,
                    in_dim,
                    out_dim,
                    seq_len,
                    pair_real_len.unwrap_or(seq_len),
                    n_blocks_per_tok,
                    x_pairs.unwrap_or(&[]),
                    out_buf,
                    row_offset,
                    bias,
                    accumulate,
                    acc_map,
                    rowq8,
                    corr,
                    blockq8,
                    block_corr,
                )
            };
        }
        // Not eligible (e.g. partially-quantized non-8-multiple sequences that
        // hand the generic dispatcher pair rows anyway): fall through to the
        // audited token-major pipeline, which requires the token-major slices.
    }

    match (accumulate, acc_map.is_some()) {
        (false, _) => compute_gemm_tile_ext_impl::<false, false>(
            start_row,
            end_row,
            w_bytes,
            row_bytes,
            ggml_type,
            in_dim,
            out_dim,
            seq_len,
            x_slice,
            x_q8_1,
            out_buf,
            row_offset,
            bias,
            acc_map,
            pair_real_len,
            rowq8,
            blockq8,
        ),
        (true, false) => compute_gemm_tile_ext_impl::<true, false>(
            start_row,
            end_row,
            w_bytes,
            row_bytes,
            ggml_type,
            in_dim,
            out_dim,
            seq_len,
            x_slice,
            x_q8_1,
            out_buf,
            row_offset,
            bias,
            acc_map,
            pair_real_len,
            rowq8,
            blockq8,
        ),
        (true, true) => compute_gemm_tile_ext_impl::<true, true>(
            start_row,
            end_row,
            w_bytes,
            row_bytes,
            ggml_type,
            in_dim,
            out_dim,
            seq_len,
            x_slice,
            x_q8_1,
            out_buf,
            row_offset,
            bias,
            acc_map,
            pair_real_len,
            rowq8,
            blockq8,
        ),
    }
}

#[allow(clippy::unnecessary_unwrap, clippy::too_many_arguments)]
fn compute_gemm_tile_ext_impl<const ACCUMULATE: bool, const HAS_MAP: bool>(
    start_row: usize,
    end_row: usize,
    w_bytes: &[u8],
    row_bytes: usize,
    ggml_type: GgmlType,
    in_dim: usize,
    out_dim: usize,
    seq_len: usize,
    x_slice: &[f32],
    x_q8_1: Option<&[BlockQ8_1]>,
    out_buf: DisjointOutputBuffer,
    row_offset: usize,
    bias: Option<&[f32]>,
    acc_map: Option<&[usize]>,
    pair_real_len: Option<usize>,
    rowq8: Option<&Rowq8PairWeights>,
    blockq8: Option<&Blockq8PanelWeights>,
) -> Result<(), GeruError> {
    let n_blocks_per_tok = in_dim.div_ceil(32);
    let seq_len = pair_real_len.unwrap_or(seq_len).min(seq_len);
    let n_blocks_4 = seq_len / 4;
    // Per-row bias added in the GEMM epilogue (fused here instead of a separate
    // single-threaded bias pass over the output buffer).
    #[inline(always)]
    fn bias_at(bias: Option<&[f32]>, row: usize) -> f32 {
        bias.and_then(|b| b.get(row).copied()).unwrap_or(0.0)
    }

    // Epilogue store: plain write or in-place residual accumulation. Kept as a
    // single choke point so the ownership invariant (each output element
    // written by exactly one thread per GEMM call) is obvious -- `+=` is safe
    // because the K reduction finishes INSIDE the ukernel call, never across
    // threads, and every thread re-derives the same exclusive destination index.
    macro_rules! gemm_store {
        ($p:expr, $ro:expr, $val:expr) => {
            // SAFETY: raw ptr ops on slice-derived pointers; bounds follow the kernel contract documented at the enclosing safe function.
            unsafe {
                let dst_p = gemm_dst_row::<ACCUMULATE, HAS_MAP>($p, acc_map);
                if ACCUMULATE {
                    out_buf.write_add(dst_p * out_dim + $ro, $val);
                } else {
                    out_buf.write(dst_p * out_dim + $ro, $val);
                }
            }
        };
    }

    macro_rules! gemm_store_4r {
        ($p:expr, $ro0:expr, $v4:expr, $bias4:expr) => {{
            let dst_p = gemm_dst_row::<ACCUMULATE, HAS_MAP>($p, acc_map);
            #[cfg(target_arch = "x86_64")]
            // SAFETY: caller guarantees `dst_p * out_dim + $ro0 + 4 <= out_buf.len` and non-overlapping tile rows.
            unsafe { store_unified_4r_x86::<ACCUMULATE>(out_buf, dst_p, out_dim, $ro0, $v4, $bias4) };
            #[cfg(not(target_arch = "x86_64"))]
            // SAFETY: caller guarantees `dst_p * out_dim + $ro0 + 4 <= out_buf.len` and non-overlapping tile rows.
            unsafe { store_unified_4r_scalar::<ACCUMULATE>(out_buf, dst_p, out_dim, $ro0, $v4, $bias4) };
        }};
    }

    // Fast-path: When Blockq8 tetrad panel weights are armed
    // (e.g. N=1 sliced final layer, sub-8-token sequences, or FP32 fallback).
    if let Some(bq) = blockq8 {
        if let Some(q_all) = x_q8_1 {
            let n_row_blocks_4 = (end_row - start_row) / 4;
            let panel = bq.panel_bytes();
            let scales = bq.scales_bytes();
            if n_row_blocks_4 > 0 && seq_len > 0 {
                let q_needed = seq_len
                    .checked_mul(n_blocks_per_tok)
                    .expect("compute_gemm_tile_ext_impl Blockq8 q_all length overflow");
                assert!(
                    q_all.len() >= q_needed,
                    "q_all too short: {} < {}",
                    q_all.len(),
                    q_needed
                );
            }
            #[cfg(target_arch = "x86_64")]
            let use_vnni512 = has_avx512vnni_vl() && has_fma() && has_f16c();

            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            fn eval_blockq8_4r_rows<const ACCUMULATE: bool, const HAS_MAP: bool, const USE_VNNI512: bool>(
                start_row: usize,
                row_offset: usize,
                n_row_blocks_4: usize,
                seq_len: usize,
                n_blocks_per_tok: usize,
                out_dim: usize,
                panel: &[u8],
                scales: &[u8],
                q_all: &[BlockQ8_1],
                bias: Option<&[f32]>,
                acc_map: Option<&[usize]>,
                out_buf: DisjointOutputBuffer,
            ) {
                for rb in 0..n_row_blocks_4 {
                    let r0 = start_row + rb * 4;
                    let ro0 = row_offset + rb * 4;
                    let bias4 = [
                        bias.and_then(|b| b.get(ro0).copied()).unwrap_or(0.0),
                        bias.and_then(|b| b.get(ro0 + 1).copied()).unwrap_or(0.0),
                        bias.and_then(|b| b.get(ro0 + 2).copied()).unwrap_or(0.0),
                        bias.and_then(|b| b.get(ro0 + 3).copied()).unwrap_or(0.0),
                    ];
                    let tetrad_idx = r0 / 4;
                    let panel_tetrad = &panel[tetrad_idx * n_blocks_per_tok * ROWQ8_PANEL_LANE_STEP_BYTES
                        ..(tetrad_idx + 1) * n_blocks_per_tok * ROWQ8_PANEL_LANE_STEP_BYTES];
                    let scales_tetrad = &scales[tetrad_idx * n_blocks_per_tok * BLOCKQ8_SCALES_STEP_BYTES
                        ..(tetrad_idx + 1) * n_blocks_per_tok * BLOCKQ8_SCALES_STEP_BYTES];
                    for p in 0..seq_len {
                        let q_tok = &q_all[p * n_blocks_per_tok..(p + 1) * n_blocks_per_tok];
                        #[cfg(target_arch = "x86_64")]
                        let v4 = if USE_VNNI512 {
                            // SAFETY: `USE_VNNI512` verified AVX-512 VNNI+FMA+F16C; `panel_tetrad`, `scales_tetrad`, and `q_tok` slice bounds checked above.
                            unsafe {
                                vec_dot_blockq8_panel_q8_1_4r_1t_vnni512(
                                    panel_tetrad,
                                    scales_tetrad,
                                    q_tok,
                                    n_blocks_per_tok,
                                )
                            }
                        } else {
                            vec_dot_blockq8_panel_q8_1_4r_1t_scalar(
                                panel_tetrad,
                                scales_tetrad,
                                q_tok,
                                n_blocks_per_tok,
                            )
                        };
                        #[cfg(not(target_arch = "x86_64"))]
                        let v4 = {
                            let _ = USE_VNNI512;
                            vec_dot_blockq8_panel_q8_1_4r_1t_scalar(
                                panel_tetrad,
                                scales_tetrad,
                                q_tok,
                                n_blocks_per_tok,
                            )
                        };
                        let dst_p = gemm_dst_row::<ACCUMULATE, HAS_MAP>(p, acc_map);
                        #[cfg(target_arch = "x86_64")]
                        // SAFETY: caller guarantees `dst_p * out_dim + ro0 + 4 <= out_buf.len` and non-overlapping tile rows.
                        unsafe { store_unified_4r_x86::<ACCUMULATE>(out_buf, dst_p, out_dim, ro0, v4, bias4) };
                        #[cfg(not(target_arch = "x86_64"))]
                        // SAFETY: caller guarantees `dst_p * out_dim + ro0 + 4 <= out_buf.len` and non-overlapping tile rows.
                        unsafe { store_unified_4r_scalar::<ACCUMULATE>(out_buf, dst_p, out_dim, ro0, v4, bias4) };
                    }
                }
            }

            #[cfg(target_arch = "x86_64")]
            if use_vnni512 {
                eval_blockq8_4r_rows::<ACCUMULATE, HAS_MAP, true>(
                    start_row, row_offset, n_row_blocks_4, seq_len, n_blocks_per_tok, out_dim,
                    panel, scales, q_all, bias, acc_map, out_buf,
                );
            } else {
                eval_blockq8_4r_rows::<ACCUMULATE, HAS_MAP, false>(
                    start_row, row_offset, n_row_blocks_4, seq_len, n_blocks_per_tok, out_dim,
                    panel, scales, q_all, bias, acc_map, out_buf,
                );
            }
            #[cfg(not(target_arch = "x86_64"))]
            eval_blockq8_4r_rows::<ACCUMULATE, HAS_MAP, false>(
                start_row, row_offset, n_row_blocks_4, seq_len, n_blocks_per_tok, out_dim,
                panel, scales, q_all, bias, acc_map, out_buf,
            );

            for r in (start_row + n_row_blocks_4 * 4)..end_row {
                let ro = row_offset + (r - start_row);
                let br = bias_at(bias, ro);
                let tetrad = r / 4;
                let lane = r % 4;
                for p in 0..seq_len {
                    let q_tok = &q_all[p * n_blocks_per_tok..(p + 1) * n_blocks_per_tok];
                    let mut sum = 0.0f32;
                    for b in 0..n_blocks_per_tok {
                        let p_off = (tetrad * n_blocks_per_tok + b) * ROWQ8_PANEL_LANE_STEP_BYTES
                            + lane * ROWQ8_PANEL_REC_BYTES;
                        let s_off =
                            (tetrad * n_blocks_per_tok + b) * BLOCKQ8_SCALES_STEP_BYTES + lane * 2;
                        let dw = f16_to_f32(u16::from_le_bytes([scales[s_off], scales[s_off + 1]]));
                        let dx = q_tok[b].d;
                        let mut s_int = 0i32;
                        for k in 0..32 {
                            s_int += (panel[p_off + k] as i32 - 128) * (q_tok[b].qs[k] as i32);
                        }
                        sum += (dw * dx) * (s_int as f32);
                    }
                    gemm_store!(p, ro, sum + br);
                }
            }
            return Ok(());
        } else {
            for r in start_row..end_row {
                let ro = row_offset + (r - start_row);
                let br = bias_at(bias, ro);
                for p in 0..seq_len {
                    let x_tok = &x_slice[p * in_dim..(p + 1) * in_dim];
                    let val = vec_dot_blockq8_panel_f32_row_scalar(bq, r, x_tok, in_dim);
                    gemm_store!(p, ro, val + br);
                }
            }
            return Ok(());
        }
    }

    // Fast-path: When Rowq8 tetrad panel weights and Q8_1 activations are available
    // (e.g. N=1 sliced final layer or sub-8-token sequences).
    if let Some(rq) = rowq8 {
        if let Some(q_all) = x_q8_1 {
            if let Some(panel) = rq.tetrad_panel_bytes() {
                let n_row_blocks_4 = (end_row - start_row) / 4;
                let scales = rq.row_scales.as_slice();
                if n_row_blocks_4 > 0 && seq_len > 0 {
                    let q_needed = seq_len
                        .checked_mul(n_blocks_per_tok)
                        .expect("compute_gemm_tile_ext_impl Rowq8 q_all length overflow");
                    assert!(
                        q_all.len() >= q_needed,
                        "q_all too short: {} < {}",
                        q_all.len(),
                        q_needed
                    );
                }
                #[cfg(target_arch = "x86_64")]
                let use_vnni512 = has_avx512vnni_vl() && has_fma() && has_f16c();

                #[inline(always)]
                #[allow(clippy::too_many_arguments)]
                fn eval_rowq8_4r_rows<const ACCUMULATE: bool, const HAS_MAP: bool, const USE_VNNI512: bool>(
                    start_row: usize,
                    row_offset: usize,
                    n_row_blocks_4: usize,
                    seq_len: usize,
                    n_blocks_per_tok: usize,
                    out_dim: usize,
                    panel: &[u8],
                    scales: &[f32],
                    q_all: &[BlockQ8_1],
                    bias: Option<&[f32]>,
                    acc_map: Option<&[usize]>,
                    out_buf: DisjointOutputBuffer,
                ) {
                    for rb in 0..n_row_blocks_4 {
                        let r0 = start_row + rb * 4;
                        let ro0 = row_offset + rb * 4;
                        let bias4 = [
                            bias.and_then(|b| b.get(ro0).copied()).unwrap_or(0.0),
                            bias.and_then(|b| b.get(ro0 + 1).copied()).unwrap_or(0.0),
                            bias.and_then(|b| b.get(ro0 + 2).copied()).unwrap_or(0.0),
                            bias.and_then(|b| b.get(ro0 + 3).copied()).unwrap_or(0.0),
                        ];
                        let tetrad_idx = r0 / 4;
                        let panel_tetrad = &panel[tetrad_idx * n_blocks_per_tok * ROWQ8_PANEL_LANE_STEP_BYTES
                            ..(tetrad_idx + 1) * n_blocks_per_tok * ROWQ8_PANEL_LANE_STEP_BYTES];
                        let scales_4 = &scales[r0..r0 + 4];
                        for p in 0..seq_len {
                            let q_tok = &q_all[p * n_blocks_per_tok..(p + 1) * n_blocks_per_tok];
                            #[cfg(target_arch = "x86_64")]
                            let v4 = if USE_VNNI512 {
                                // SAFETY: `USE_VNNI512` verified AVX-512 VNNI+FMA+F16C; `panel_tetrad`, `scales_4`, and `q_tok` slice bounds checked above.
                                unsafe {
                                    vec_dot_rowq8_panel_q8_1_4r_1t_vnni512(
                                        panel_tetrad,
                                        scales_4,
                                        q_tok,
                                        n_blocks_per_tok,
                                    )
                                }
                            } else {
                                vec_dot_rowq8_panel_q8_1_4r_1t_scalar(
                                    panel_tetrad,
                                    scales_4,
                                    q_tok,
                                    n_blocks_per_tok,
                                )
                            };
                            #[cfg(not(target_arch = "x86_64"))]
                            let v4 = {
                                let _ = USE_VNNI512;
                                vec_dot_rowq8_panel_q8_1_4r_1t_scalar(
                                    panel_tetrad,
                                    scales_4,
                                    q_tok,
                                    n_blocks_per_tok,
                                )
                            };
                            let dst_p = gemm_dst_row::<ACCUMULATE, HAS_MAP>(p, acc_map);
                            #[cfg(target_arch = "x86_64")]
                            // SAFETY: caller guarantees `dst_p * out_dim + ro0 + 4 <= out_buf.len` and non-overlapping tile rows.
                            unsafe { store_unified_4r_x86::<ACCUMULATE>(out_buf, dst_p, out_dim, ro0, v4, bias4) };
                            #[cfg(not(target_arch = "x86_64"))]
                            // SAFETY: caller guarantees `dst_p * out_dim + ro0 + 4 <= out_buf.len` and non-overlapping tile rows.
                            unsafe { store_unified_4r_scalar::<ACCUMULATE>(out_buf, dst_p, out_dim, ro0, v4, bias4) };
                        }
                    }
                }

                #[cfg(target_arch = "x86_64")]
                if use_vnni512 {
                    eval_rowq8_4r_rows::<ACCUMULATE, HAS_MAP, true>(
                        start_row, row_offset, n_row_blocks_4, seq_len, n_blocks_per_tok, out_dim,
                        panel, scales, q_all, bias, acc_map, out_buf,
                    );
                } else {
                    eval_rowq8_4r_rows::<ACCUMULATE, HAS_MAP, false>(
                        start_row, row_offset, n_row_blocks_4, seq_len, n_blocks_per_tok, out_dim,
                        panel, scales, q_all, bias, acc_map, out_buf,
                    );
                }
                #[cfg(not(target_arch = "x86_64"))]
                eval_rowq8_4r_rows::<ACCUMULATE, HAS_MAP, false>(
                    start_row, row_offset, n_row_blocks_4, seq_len, n_blocks_per_tok, out_dim,
                    panel, scales, q_all, bias, acc_map, out_buf,
                );
                return Ok(());
            }
        }
    }

    if ggml_type == GgmlType::Q8_0 && x_q8_1.is_some() {
        let q_all = x_q8_1.unwrap();
        let n_row_blocks_4 = (end_row - start_row) / 4;

        let vnni = {
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx512vnni_vl() && has_fma() && has_f16c() && in_dim >= 32 {
                    VnniPath::Avx512
                } else if has_avxvnni() && has_avx2() && has_fma() && has_f16c() && in_dim >= 32 {
                    VnniPath::Vex
                } else {
                    VnniPath::None
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                VnniPath::None
            }
        };

        let w_base = w_bytes.as_ptr();

        // NC token-chunk tiling: cap the per-chunk q_all slice so chunk
        // activations + tile weights fit the 1 MB L2. NC is a multiple of 4
        // tokens in [4, 64]: K=2560 -> 64 tokens (~205 KB), K=6912 -> 28 tokens
        // (~242 KB).
        let act_bytes_per_tok = n_blocks_per_tok * std::mem::size_of::<BlockQ8_1>();
        const ACT_L2_BUDGET: usize = 320 * 1024;
        let nc_tokens = (ACT_L2_BUDGET / act_bytes_per_tok.max(1)).clamp(4, 64) & !3;
        let blocks_per_chunk = (nc_tokens / 4).max(1);
        let n_chunks = n_blocks_4.div_ceil(blocks_per_chunk);

        // Conditional WeightPrefetch dispatch:
        // * NonTemporal (_MM_HINT_NTA): the weights of this row block are read
        //   strictly once (exactly one 4-token block and no remainder tokens,
        //   e.g. the final-layer N=1 sliced path) -- stream them past L2 so they do
        //   not displace hot activations.
        // * TemporalL1 (_MM_HINT_T0): only on the first token block each row
        //   block touches in a chunk (b == chunk start), pulling the 4 weight
        //   rows into L1D once; every later token block hits L1D.
        // * None (0): the 4 weight rows are already L1D-resident (K <= 2560) --
        //   issuing ~20k redundant prefetcht0 per 4-row panel at 512 tokens was
        //   pure overhead.
        // * Large-K exception: when the 4 weight rows alone exceed a ~24 KB L1
        //   slice (K = 6912 ffn_down), they cannot stay resident against the
        //   streaming activations, so keep T0 hints on every token block (they
        //   are then served from L2).
        #[cfg(target_arch = "x86_64")]
        let (pf_first, pf_rest): (i32, i32) = {
            let single_pass_weights = n_blocks_4 == 1 && (seq_len % 4) == 0;
            let weight_span_bytes = 4 * row_bytes;
            const L1_WEIGHT_BUDGET: usize = 24 * 1024;
            let large_k = weight_span_bytes > L1_WEIGHT_BUDGET;
            if single_pass_weights {
                (_MM_HINT_NTA, _MM_HINT_NTA)
            } else if large_k {
                (_MM_HINT_T0, _MM_HINT_T0)
            } else {
                (_MM_HINT_T0, -1)
            }
        };
        #[cfg(not(target_arch = "x86_64"))]
        let (pf_first, pf_rest): (i32, i32) = (-1, -1);

        for chunk in 0..n_chunks {
            let b_chunk_start = chunk * blocks_per_chunk;
            let b_chunk_end = (b_chunk_start + blocks_per_chunk).min(n_blocks_4);

            for rb in 0..n_row_blocks_4 {
                let r0 = start_row + rb * 4;
                let ro0 = row_offset + rb * 4;
                let bias4 = [
                    bias_at(bias, ro0),
                    bias_at(bias, ro0 + 1),
                    bias_at(bias, ro0 + 2),
                    bias_at(bias, ro0 + 3),
                ];
                // SAFETY: raw pointer offset within bounds of w_bytes
                let r_ptrs = unsafe {
                    [
                        w_base.add(r0 * row_bytes),
                        w_base.add((r0 + 1) * row_bytes),
                        w_base.add((r0 + 2) * row_bytes),
                        w_base.add((r0 + 3) * row_bytes),
                    ]
                };

                for b in b_chunk_start..b_chunk_end {
                    let p0 = b * 4;
                    let q0 = &q_all[p0 * n_blocks_per_tok..(p0 + 1) * n_blocks_per_tok];
                    let q1 = &q_all[(p0 + 1) * n_blocks_per_tok..(p0 + 2) * n_blocks_per_tok];
                    let q2 = &q_all[(p0 + 2) * n_blocks_per_tok..(p0 + 3) * n_blocks_per_tok];
                    let q3 = &q_all[(p0 + 3) * n_blocks_per_tok..(p0 + 4) * n_blocks_per_tok];

                    let pf_hint = if b == b_chunk_start { pf_first } else { pf_rest };

                    // SAFETY: raw intrinsic ops on slice-derived pointers; bounds follow the kernel contract documented at the enclosing safe function.
                    let res = unsafe {
                        gemm_ukernel_q8_0_q8_1_4r_4t_fast(
                            r_ptrs[0], r_ptrs[1], r_ptrs[2], r_ptrs[3],
                            q0, q1, q2, q3, in_dim, vnni, pf_hint,
                        )
                    };

                    gemm_store_4r!(p0, ro0, [res[0][0], res[1][0], res[2][0], res[3][0]], bias4);
                    gemm_store_4r!(p0 + 1, ro0, [res[0][1], res[1][1], res[2][1], res[3][1]], bias4);
                    gemm_store_4r!(p0 + 2, ro0, [res[0][2], res[1][2], res[2][2], res[3][2]], bias4);
                    gemm_store_4r!(p0 + 3, ro0, [res[0][3], res[1][3], res[2][3], res[3][3]], bias4);
                }
            }
        }

        // Remainder rows (tile height not a multiple of 4)
        for r in (start_row + n_row_blocks_4 * 4)..end_row {
            let w_row = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
            let ro = row_offset + (r - start_row);
            let br = bias_at(bias, ro);
            for b in 0..n_blocks_4 {
                let p0 = b * 4;
                let q0 = &q_all[p0 * n_blocks_per_tok..(p0 + 1) * n_blocks_per_tok];
                let q1 = &q_all[(p0 + 1) * n_blocks_per_tok..(p0 + 2) * n_blocks_per_tok];
                let q2 = &q_all[(p0 + 2) * n_blocks_per_tok..(p0 + 3) * n_blocks_per_tok];
                let q3 = &q_all[(p0 + 3) * n_blocks_per_tok..(p0 + 4) * n_blocks_per_tok];
                let [y0, y1, y2, y3] = vec_dot_q8_0_q8_1_4tok(w_row, q0, q1, q2, q3, in_dim);
                gemm_store!(p0, ro, y0 + br);
                gemm_store!(p0 + 1, ro, y1 + br);
                gemm_store!(p0 + 2, ro, y2 + br);
                gemm_store!(p0 + 3, ro, y3 + br);
            }
        }
    } else {
        let n_row_blocks_3 = (end_row - start_row) / 3;

        for b in 0..n_blocks_4 {
            let p0 = b * 4;
            let x0 = &x_slice[p0 * in_dim..(p0 + 1) * in_dim];
            let x1 = &x_slice[(p0 + 1) * in_dim..(p0 + 2) * in_dim];
            let x2 = &x_slice[(p0 + 2) * in_dim..(p0 + 3) * in_dim];
            let x3 = &x_slice[(p0 + 3) * in_dim..(p0 + 4) * in_dim];

            for rb in 0..n_row_blocks_3 {
                let r0 = start_row + rb * 3;
                let r1 = r0 + 1;
                let r2 = r0 + 2;

                let w0 = &w_bytes[r0 * row_bytes..(r0 + 1) * row_bytes];
                let w1 = &w_bytes[r1 * row_bytes..(r1 + 1) * row_bytes];
                let w2 = &w_bytes[r2 * row_bytes..(r2 + 1) * row_bytes];

                let res = match ggml_type {
                    GgmlType::F16 => gemm_ukernel_f16_3r_4t(w0, w1, w2, x0, x1, x2, x3),
                    GgmlType::BF16 => gemm_ukernel_bf16_3r_4t(w0, w1, w2, x0, x1, x2, x3),
                    GgmlType::F32 => gemm_ukernel_f32_3r_4t(w0, w1, w2, x0, x1, x2, x3),
                    GgmlType::Q8_0 => gemm_ukernel_q8_0_3r_4t(w0, w1, w2, x0, x1, x2, x3),
                    GgmlType::Q4_0 => gemm_ukernel_q4_0_3r_4t(w0, w1, w2, x0, x1, x2, x3),
                    _ => [
                        [
                            vec_dot(w0, ggml_type, x0)?,
                            vec_dot(w0, ggml_type, x1)?,
                            vec_dot(w0, ggml_type, x2)?,
                            vec_dot(w0, ggml_type, x3)?,
                        ],
                        [
                            vec_dot(w1, ggml_type, x0)?,
                            vec_dot(w1, ggml_type, x1)?,
                            vec_dot(w1, ggml_type, x2)?,
                            vec_dot(w1, ggml_type, x3)?,
                        ],
                        [
                            vec_dot(w2, ggml_type, x0)?,
                            vec_dot(w2, ggml_type, x1)?,
                            vec_dot(w2, ggml_type, x2)?,
                            vec_dot(w2, ggml_type, x3)?,
                        ],
                    ],
                };

                let ro0 = row_offset + rb * 3;
                let ro1 = ro0 + 1;
                let ro2 = ro0 + 2;
                let (bw0, bw1, bw2) = (
                    bias_at(bias, ro0),
                    bias_at(bias, ro1),
                    bias_at(bias, ro2),
                );

                gemm_store!(p0, ro0, res[0][0] + bw0);
                gemm_store!(p0, ro1, res[1][0] + bw1);
                gemm_store!(p0, ro2, res[2][0] + bw2);

                gemm_store!(p0 + 1, ro0, res[0][1] + bw0);
                gemm_store!(p0 + 1, ro1, res[1][1] + bw1);
                gemm_store!(p0 + 1, ro2, res[2][1] + bw2);

                gemm_store!(p0 + 2, ro0, res[0][2] + bw0);
                gemm_store!(p0 + 2, ro1, res[1][2] + bw1);
                gemm_store!(p0 + 2, ro2, res[2][2] + bw2);

                gemm_store!(p0 + 3, ro0, res[0][3] + bw0);
                gemm_store!(p0 + 3, ro1, res[1][3] + bw1);
                gemm_store!(p0 + 3, ro2, res[2][3] + bw2);
            }

            // Remainder rows for this 4-token block
            for r in (start_row + n_row_blocks_3 * 3)..end_row {
                let w_row = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
                let [y0, y1, y2, y3] = match ggml_type {
                    GgmlType::F16 => vec_dot_f16_4tok(w_row, x0, x1, x2, x3),
                    GgmlType::Q8_0 => vec_dot_q8_0_4tok(w_row, x0, x1, x2, x3),
                    GgmlType::Q4_0 => vec_dot_q4_0_4tok(w_row, x0, x1, x2, x3),
                    _ => [
                        vec_dot(w_row, ggml_type, x0)?,
                        vec_dot(w_row, ggml_type, x1)?,
                        vec_dot(w_row, ggml_type, x2)?,
                        vec_dot(w_row, ggml_type, x3)?,
                    ],
                };
                let ro = row_offset + (r - start_row);
                let br = bias_at(bias, ro);
                gemm_store!(p0, ro, y0 + br);
                gemm_store!(p0 + 1, ro, y1 + br);
                gemm_store!(p0 + 2, ro, y2 + br);
                gemm_store!(p0 + 3, ro, y3 + br);
            }
        }
    }

    // 2. Remainder tokens (seq_len % 4 != 0, including seq_len == 1).
    // The fp32 fallback token slice is computed lazily -- in the full
    // Q8_0 fast path every token row is covered by `q_tok`, so a q8_1-only
    // entry point (e.g. the two-stage fused SwiGLU -> BlockQ8_1 -> W_down GEMM)
    // may legitimately pass an empty `x_slice` stub that must never be indexed.
    // Swapped loop order: `r` outer, `p` inner so weight rows are streamed once from L2/L3.
    for r in start_row..end_row {
        let w_row = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
        let ro = row_offset + (r - start_row);
        let br = bias_at(bias, ro);

        for p in (n_blocks_4 * 4)..seq_len {
            let q_tok = x_q8_1.map(|q| &q[p * n_blocks_per_tok..(p + 1) * n_blocks_per_tok]);
            let val = if ggml_type == GgmlType::Q8_0 {
                if let Some(q) = q_tok {
                    vec_dot_q8_0_q8_1(w_row, q, in_dim)
                } else {
                    let x_tok = &x_slice[p * in_dim..(p + 1) * in_dim];
                    vec_dot_q8_0(w_row, x_tok)
                }
            } else {
                let x_tok = &x_slice[p * in_dim..(p + 1) * in_dim];
                vec_dot(w_row, ggml_type, x_tok)?
            };
            gemm_store!(p, ro, val + br);
        }
    }

    Ok(())
}

// Paired 512-bit ZMM tile driver

#[cfg(target_arch = "x86_64")]
const PAIR_KIND_BLOCKQ8: u8 = 0;

#[cfg(target_arch = "x86_64")]
const PAIR_KIND_ROWQ8_PANEL: u8 = 1;

#[cfg(target_arch = "x86_64")]
const PAIR_KIND_ROWQ8_RAW: u8 = 2;

#[cfg(target_arch = "x86_64")]
const PAIR_KIND_Q8_0_RAW: u8 = 3;

#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
// SAFETY: caller guarantees AVX-512 VNNI preconditions and valid bounds for the selected `KIND`.
unsafe fn call_pair_kernel<const KIND: u8>(
    w_base: *const u8,
    row_bytes: usize,
    rowq8: Option<&Rowq8PairWeights>,
    blockq8: Option<&Blockq8PanelWeights>,
    x_pairs: &[BlockQ8_1Pair],
    n_blocks_per_tok: usize,
    r0k: usize,
    k_off: usize,
    pair_base: usize,
    kblk_len: usize,
    pf: i32,
    group_corr: &[f32; 8],
    group_bcorr: &[f32],
) -> [[f32; 8]; 4] {
    // SAFETY: Caller guarantees AVX-512 VNNI preconditions and valid bounds for the selected `KIND`.
    unsafe {
    let xp0 = &x_pairs[pair_base..pair_base + kblk_len];
    let xp1 = &x_pairs[pair_base + n_blocks_per_tok..pair_base + n_blocks_per_tok + kblk_len];
    let xp2 = &x_pairs[pair_base + 2 * n_blocks_per_tok..pair_base + 2 * n_blocks_per_tok + kblk_len];
    let xp3 = &x_pairs[pair_base + 3 * n_blocks_per_tok..pair_base + 3 * n_blocks_per_tok + kblk_len];

    if KIND == PAIR_KIND_BLOCKQ8 {
        debug_assert!(blockq8.is_some());
        let bq = blockq8.unwrap_unchecked();
        debug_assert_eq!(
            k_off % 34,
            0,
            "BLOCKQ8 panel K-slice offset must be whole 34-byte blocks"
        );
        debug_assert!(r0k % 4 == 0, "panel row base must be tetrad-aligned");
        let nb = bq.n_blocks();
        let tetrad_idx = r0k / 4;
        let panel_tetrad = bq
            .panel_bytes()
            .as_ptr()
            .add(tetrad_idx * nb * ROWQ8_PANEL_LANE_STEP_BYTES);
        let scales_tetrad = bq
            .scales_bytes()
            .as_ptr()
            .add(tetrad_idx * nb * BLOCKQ8_SCALES_STEP_BYTES);
        gemm_ukernel_blockq8_4r_8t_vnni512_panel(
            panel_tetrad,
            scales_tetrad,
            xp0,
            xp1,
            xp2,
            xp3,
            group_bcorr,
            kblk_len * 32,
            k_off / 34,
            pf,
        )
    } else if KIND == PAIR_KIND_ROWQ8_PANEL {
        debug_assert!(rowq8.is_some());
        let rq = rowq8.unwrap_unchecked();
        debug_assert!(rq.tetrad_panel_bytes().is_some());
        let panel = rq.tetrad_panel_bytes().unwrap_unchecked();
        debug_assert_eq!(
            k_off % 34,
            0,
            "ROWQ8 panel K-slice offset must be whole 34-byte blocks"
        );
        debug_assert!(r0k % 4 == 0, "panel row base must be tetrad-aligned");
        let panel_tetrad = panel
            .as_ptr()
            .add((r0k / 4) * (rq.in_dim / 32) * ROWQ8_PANEL_LANE_STEP_BYTES);
        gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw_panel(
            panel_tetrad,
            &rq.row_scales.as_slice()[r0k..r0k + 4],
            xp0,
            xp1,
            xp2,
            xp3,
            group_corr,
            kblk_len * 32,
            k_off / 34,
            pf,
        )
    } else if KIND == PAIR_KIND_ROWQ8_RAW {
        debug_assert!(rowq8.is_some());
        let rq = rowq8.unwrap_unchecked();
        let (wp0, wp1, wp2, wp3) = (
            w_base.add(r0k * row_bytes + k_off),
            w_base.add((r0k + 1) * row_bytes + k_off),
            w_base.add((r0k + 2) * row_bytes + k_off),
            w_base.add((r0k + 3) * row_bytes + k_off),
        );
        gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw(
            wp0,
            wp1,
            wp2,
            wp3,
            &rq.row_scales.as_slice()[r0k..r0k + 4],
            xp0,
            xp1,
            xp2,
            xp3,
            group_corr,
            kblk_len * 32,
            pf,
        )
    } else {
        let (wp0, wp1, wp2, wp3) = (
            w_base.add(r0k * row_bytes + k_off),
            w_base.add((r0k + 1) * row_bytes + k_off),
            w_base.add((r0k + 2) * row_bytes + k_off),
            w_base.add((r0k + 3) * row_bytes + k_off),
        );
        gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw_bcast(
            wp0,
            wp1,
            wp2,
            wp3,
            xp0,
            xp1,
            xp2,
            xp3,
            kblk_len * 32,
            pf,
        )
    }
}}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
// SAFETY: caller guarantees valid `out_buf` bounds for `0..real_len` and `ro0..ro0+4`.
unsafe fn store_pair_group_4r<const ACCUMULATE: bool, const HAS_MAP: bool>(
    out_buf: DisjointOutputBuffer,
    out_dim: usize,
    real_len: usize,
    p_base: usize,
    ro0: usize,
    res: &[[f32; 8]; 4],
    bias4: [f32; 4],
    acc_map: Option<&[usize]>,
) {
    // SAFETY: Caller guarantees valid `out_buf` bounds for `0..real_len` and `ro0..ro0 + 4`.
    unsafe {
    if p_base + 8 <= real_len {
        for t in 0..8usize {
            let dst_p = gemm_dst_row::<ACCUMULATE, HAS_MAP>(p_base + t, acc_map);
            store_unified_4r_x86::<ACCUMULATE>(
                out_buf,
                dst_p,
                out_dim,
                ro0,
                [res[0][t], res[1][t], res[2][t], res[3][t]],
                bias4,
            );
        }
    } else {
        let valid_toks = real_len.saturating_sub(p_base);
        for t in 0..valid_toks {
            let dst_p = gemm_dst_row::<ACCUMULATE, HAS_MAP>(p_base + t, acc_map);
            store_unified_4r_x86::<ACCUMULATE>(
                out_buf,
                dst_p,
                out_dim,
                ro0,
                [res[0][t], res[1][t], res[2][t], res[3][t]],
                bias4,
            );
        }
    }
}}

/// Tile driver for the paired 512-bit ZMM ukernel (`gemm_ukernel_q8_0_q8_1_
/// 4r_8t_vnni512_raw`): the audited 2.3 rb-outer / b-inner loop order with NC
/// token-chunk tiling over 8-token group units, conditional
/// WeightPrefetch, the fused bias epilogue, and in-place
/// residual (`+=`, scatter map aware) store semantics.
///
/// Caller must satisfy the pair eligibility (see `pair_q8_1_dispatch_eligible`);
/// this is asserted defensively.
///
/// # Safety (caller obligations, x86_64 only)
/// * CPU supports avx512f+vnni+bw+vl+fma+f16c (dispatch never misroutes),
/// * `x_pairs` contains `seq_len / 2` full pair rows -- each row is
///   `n_blocks_per_tok` 64-byte-aligned [`BlockQ8_1Pair`]s: pair row p holds
///   tokens (2p, 2p+1), K-block b at index `p * n_blocks_per_tok + b`,
/// * output writes are row-exclusive (same protocol as `compute_gemm_tile`).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller guarantees AVX-512F/VNNI/BW/VL/FMA/F16C, `x_pairs` holds `seq_len / 2` pair rows, and `out_buf` writes are row-exclusive.
pub(super) unsafe fn compute_gemm_tile_pairs(
    start_row: usize,
    end_row: usize,
    w_bytes: &[u8],
    row_bytes: usize,
    in_dim: usize,
    out_dim: usize,
    seq_len: usize,
    // Zero-padded pair dispatch: tokens
    // [real_len..seq_len) are all-zero padding pair rows; their stores are
    // skipped so the caller's fp32 output stays exactly real_len rows long.
    real_len: usize,
    n_blocks_per_tok: usize,
    x_pairs: &[BlockQ8_1Pair],
    out_buf: DisjointOutputBuffer,
    row_offset: usize,
    bias: Option<&[f32]>,
    accumulate: bool,
    acc_map: Option<&[usize]>,
    // Rowq8 weights: requantized tensor; None = legacy Q8_0 pair ukernel.
    rowq8: Option<&Rowq8PairWeights>,
    corr: Option<&[f32]>,
    blockq8: Option<&Blockq8PanelWeights>,
    block_corr: Option<&[f32]>,
) -> Result<(), GeruError> {
    // SAFETY: Caller upholds `compute_gemm_tile_pairs` safety contract and CPU feature preconditions.
    unsafe {
    match (accumulate, acc_map.is_some()) {
        (false, _) => compute_gemm_tile_pairs_impl::<false, false>(
            start_row, end_row, w_bytes, row_bytes, in_dim, out_dim, seq_len, real_len,
            n_blocks_per_tok, x_pairs, out_buf, row_offset, bias, acc_map, rowq8, corr,
            blockq8, block_corr,
        ),
        (true, false) => compute_gemm_tile_pairs_impl::<true, false>(
            start_row, end_row, w_bytes, row_bytes, in_dim, out_dim, seq_len, real_len,
            n_blocks_per_tok, x_pairs, out_buf, row_offset, bias, acc_map, rowq8, corr,
            blockq8, block_corr,
        ),
        (true, true) => compute_gemm_tile_pairs_impl::<true, true>(
            start_row, end_row, w_bytes, row_bytes, in_dim, out_dim, seq_len, real_len,
            n_blocks_per_tok, x_pairs, out_buf, row_offset, bias, acc_map, rowq8, corr,
            blockq8, block_corr,
        ),
    }
}}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
// SAFETY: caller upholds `compute_gemm_tile_pairs` contract.
unsafe fn compute_gemm_tile_pairs_impl<const ACCUMULATE: bool, const HAS_MAP: bool>(
    start_row: usize,
    end_row: usize,
    w_bytes: &[u8],
    row_bytes: usize,
    in_dim: usize,
    out_dim: usize,
    seq_len: usize,
    real_len: usize,
    n_blocks_per_tok: usize,
    x_pairs: &[BlockQ8_1Pair],
    out_buf: DisjointOutputBuffer,
    row_offset: usize,
    bias: Option<&[f32]>,
    acc_map: Option<&[usize]>,
    rowq8: Option<&Rowq8PairWeights>,
    corr: Option<&[f32]>,
    blockq8: Option<&Blockq8PanelWeights>,
    block_corr: Option<&[f32]>,
) -> Result<(), GeruError> {
    // SAFETY: Caller guarantees `seq_len >= 8`, `in_dim % 32 == 0`, valid `x_pairs` bounds, and AVX-512 VNNI support.
    unsafe {
    let row_bytes = rowq8
        .map(|rq| rq.row_bytes())
        .or_else(|| blockq8.map(|bq| bq.row_bytes()))
        .unwrap_or(row_bytes);
    debug_assert!(
        seq_len % 8 == 0 && seq_len >= 8 && in_dim % 32 == 0,
        "compute_gemm_tile_pairs: pair dispatch preconditions violated"
    );
    debug_assert!(
        real_len <= seq_len,
        "compute_gemm_tile_pairs: real_len must not exceed the padded seq_len"
    );
    debug_assert_eq!(
        x_pairs.len(),
        (seq_len / 2) * n_blocks_per_tok,
        "compute_gemm_tile_pairs: pair activation buffer too short"
    );

    #[inline(always)]
    fn bias_at(bias: Option<&[f32]>, row: usize) -> f32 {
        bias.and_then(|b| b.get(row).copied()).unwrap_or(0.0)
    }

    // NC token-chunk tiling (pair geometry): chunk resolution is
    // 8-token groups; each pair row is n_blocks_per_tok * 128 B, a group holds
    // 4 pair rows.
    let act_bytes_per_group = n_blocks_per_tok * 4 * std::mem::size_of::<BlockQ8_1Pair>();
    const ACT_L2_BUDGET: usize = 320 * 1024;
    let groups_per_chunk = (ACT_L2_BUDGET / act_bytes_per_group.max(1)).clamp(1, 8);

    let total_groups = seq_len / 8;
    let valid_groups = real_len.div_ceil(8).min(total_groups);
    let chunks = valid_groups.div_ceil(groups_per_chunk);

    // Conditional WeightPrefetch dispatch.
    let weight_span_bytes = 4 * row_bytes;
    const L1_WEIGHT_BUDGET: usize = 24 * 1024;
    let large_k = weight_span_bytes > L1_WEIGHT_BUDGET;
    let single_pass_weights = chunks == 1 && !large_k;

    let n_row_blocks_4 = (end_row - start_row) / 4;
    let w_base = w_bytes.as_ptr();

    let kind = if blockq8.is_some() {
        PAIR_KIND_BLOCKQ8
    } else if let Some(rq) = rowq8 {
        if rq.tetrad_panel.is_none() {
            debug_assert_eq!(
                w_bytes.as_ptr(),
                rq.bytes.as_slice().as_ptr(),
                "ROWQ8 tile: w_bytes must be the requant tensor"
            );
        }
        match rq.format {
            CanonicalFormat::U8128 => {
                if rq.tetrad_panel_bytes().is_some() {
                    PAIR_KIND_ROWQ8_PANEL
                } else {
                    PAIR_KIND_ROWQ8_RAW
                }
            }
        }
    } else {
        PAIR_KIND_Q8_0_RAW
    };

    let k_blocking_enabled = geru_gemm_pairs_kblock_opt_in();
    let zmm_kslice_enabled = geru_gemm_pairs_zmm_kslice_opt_in();

    let use_zmm_kslice = zmm_kslice_enabled
        && !k_blocking_enabled
        && kind == PAIR_KIND_ROWQ8_PANEL
        && n_blocks_per_tok > 192
        && n_row_blocks_4 > 0;

    if use_zmm_kslice {
        compute_gemm_tile_rowq8_wide_k_avx512::<ACCUMULATE, HAS_MAP>(
            start_row,
            n_row_blocks_4,
            out_dim,
            real_len,
            n_blocks_per_tok,
            groups_per_chunk,
            valid_groups,
            chunks,
            single_pass_weights,
            x_pairs,
            out_buf,
            row_offset,
            bias,
            acc_map,
            rowq8.unwrap(),
            corr,
        );
    } else if !k_blocking_enabled || n_blocks_per_tok <= 24 {
        macro_rules! dispatch_fullk {
            ($k:expr) => {
                compute_gemm_tile_pairs_fullk_impl::<ACCUMULATE, HAS_MAP, $k>(
                    start_row, n_row_blocks_4, w_base, row_bytes, out_dim, real_len,
                    n_blocks_per_tok, groups_per_chunk, valid_groups, chunks,
                    single_pass_weights, large_k, x_pairs, out_buf, row_offset,
                    bias, acc_map, rowq8, corr, blockq8, block_corr,
                )
            };
        }
        match kind {
            PAIR_KIND_BLOCKQ8 => dispatch_fullk!(PAIR_KIND_BLOCKQ8),
            PAIR_KIND_ROWQ8_PANEL => dispatch_fullk!(PAIR_KIND_ROWQ8_PANEL),
            PAIR_KIND_ROWQ8_RAW => dispatch_fullk!(PAIR_KIND_ROWQ8_RAW),
            _ => dispatch_fullk!(PAIR_KIND_Q8_0_RAW),
        }
    } else {
        macro_rules! dispatch_kblock {
            ($k:expr) => {
                compute_gemm_tile_pairs_kblock_impl::<ACCUMULATE, HAS_MAP, $k>(
                    start_row, n_row_blocks_4, w_base, row_bytes, out_dim, real_len,
                    n_blocks_per_tok, groups_per_chunk, valid_groups, chunks,
                    single_pass_weights, large_k, x_pairs, out_buf, row_offset,
                    bias, acc_map, rowq8, corr, blockq8, block_corr,
                )
            };
        }
        match kind {
            PAIR_KIND_BLOCKQ8 => dispatch_kblock!(PAIR_KIND_BLOCKQ8),
            PAIR_KIND_ROWQ8_PANEL => dispatch_kblock!(PAIR_KIND_ROWQ8_PANEL),
            PAIR_KIND_ROWQ8_RAW => dispatch_kblock!(PAIR_KIND_ROWQ8_RAW),
            _ => dispatch_kblock!(PAIR_KIND_Q8_0_RAW),
        }
    }

    // Weight-row remainders (tile height not a multiple of 4): unreachable when
    // the dispatcher gates on `out_dim % 4 == 0`; kept correct with the scalar
    // pair-row dot so an arbitrary public-API call stays valid.
    for r in (start_row + n_row_blocks_4 * 4)..end_row {
        let dr = rowq8
            .map(|rq| match rq.format {
                CanonicalFormat::U8128 => rq.row_scales.as_slice()[r],
            })
            .unwrap_or(0.0);
        let ro = row_offset + (r - start_row);
        let br = bias_at(bias, ro);
        for p in 0..real_len {
            let pair = &x_pairs[(p / 2) * n_blocks_per_tok..((p / 2) + 1) * n_blocks_per_tok];
            let val = if let Some(bq) = blockq8 {
                vec_dot_blockq8_panel_pair_row_scalar(bq, r, pair, in_dim, p % 2) + br
            } else if rowq8.is_some() {
                let w_row = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
                vec_dot_q8_0_rowq8_pair_scalar_row(w_row, dr, pair, in_dim, p % 2) + br
            } else {
                let w_row = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
                vec_dot_q8_0_q8_1_pair_scalar_row(w_row, pair, in_dim, p % 2) + br
            };
            let dst_p = gemm_dst_row::<ACCUMULATE, HAS_MAP>(p, acc_map);
            if ACCUMULATE {
                out_buf.write_add(dst_p * out_dim + ro, val);
            } else {
                out_buf.write(dst_p * out_dim + ro, val);
            }
        }
    }

    Ok(())
}}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
// SAFETY: caller upholds `compute_gemm_tile_pairs` contract and pinned `KIND`.
unsafe fn compute_gemm_tile_pairs_fullk_impl<const ACCUMULATE: bool, const HAS_MAP: bool, const KIND: u8>(
    start_row: usize,
    n_row_blocks_4: usize,
    w_base: *const u8,
    row_bytes: usize,
    out_dim: usize,
    real_len: usize,
    n_blocks_per_tok: usize,
    groups_per_chunk: usize,
    valid_groups: usize,
    chunks: usize,
    single_pass_weights: bool,
    large_k: bool,
    x_pairs: &[BlockQ8_1Pair],
    out_buf: DisjointOutputBuffer,
    row_offset: usize,
    bias: Option<&[f32]>,
    acc_map: Option<&[usize]>,
    rowq8: Option<&Rowq8PairWeights>,
    corr: Option<&[f32]>,
    blockq8: Option<&Blockq8PanelWeights>,
    block_corr: Option<&[f32]>,
) {
    // SAFETY: Caller upholds `compute_gemm_tile_pairs` contract and pinned `KIND`.
    unsafe {
    #[inline(always)]
    fn bias_at(bias: Option<&[f32]>, row: usize) -> f32 {
        bias.and_then(|b| b.get(row).copied()).unwrap_or(0.0)
    }

    let pf_first = if single_pass_weights { _MM_HINT_NTA } else { _MM_HINT_T0 };
    let pf_rest = if single_pass_weights {
        _MM_HINT_NTA
    } else if large_k {
        _MM_HINT_T0
    } else {
        -1
    };

    let has_vnni512 = has_avx512vnni_vl();
    let mut local_bcorr = Vec::new();
    for chunk in 0..chunks {
        let group_chunk_start = chunk * groups_per_chunk;
        let group_chunk_end = (group_chunk_start + groups_per_chunk).min(valid_groups);
        let n_chunk_groups = group_chunk_end.saturating_sub(group_chunk_start);
        let mut chunk_corrs = [[0.0f32; 8]; 8];
        if KIND == PAIR_KIND_ROWQ8_PANEL || KIND == PAIR_KIND_ROWQ8_RAW {
            for g_idx in 0..n_chunk_groups.min(8) {
                let group = group_chunk_start + g_idx;
                let p_base = group * 8;
                chunk_corrs[g_idx] = match corr {
                    Some(c) => {
                        let mut g_corr = [0.0f32; 8];
                        if p_base < c.len() {
                            let slice_len = (8).min(c.len() - p_base);
                            g_corr[..slice_len].copy_from_slice(&c[p_base..p_base + slice_len]);
                        }
                        g_corr
                    }
                    None => {
                        let p_off = (group * 4) * n_blocks_per_tok;
                        compute_pair_corr_8t_with_isa(
                            &x_pairs[p_off..p_off + n_blocks_per_tok],
                            &x_pairs[p_off + n_blocks_per_tok..p_off + 2 * n_blocks_per_tok],
                            &x_pairs[p_off + 2 * n_blocks_per_tok..p_off + 3 * n_blocks_per_tok],
                            &x_pairs[p_off + 3 * n_blocks_per_tok..p_off + 4 * n_blocks_per_tok],
                            has_vnni512,
                        )
                    }
                };
            }
        }
        if KIND == PAIR_KIND_BLOCKQ8 && block_corr.is_none() {
            let need = n_chunk_groups * n_blocks_per_tok * 8;
            if local_bcorr.len() < need {
                local_bcorr.resize(need, 0.0f32);
            }
            for g_idx in 0..n_chunk_groups {
                let group = group_chunk_start + g_idx;
                let p_off = (group * 4) * n_blocks_per_tok;
                compute_block_corr_8t_with_isa(
                    &x_pairs[p_off..p_off + n_blocks_per_tok],
                    &x_pairs[p_off + n_blocks_per_tok..p_off + 2 * n_blocks_per_tok],
                    &x_pairs[p_off + 2 * n_blocks_per_tok..p_off + 3 * n_blocks_per_tok],
                    &x_pairs[p_off + 3 * n_blocks_per_tok..p_off + 4 * n_blocks_per_tok],
                    &mut local_bcorr[g_idx * n_blocks_per_tok * 8..(g_idx + 1) * n_blocks_per_tok * 8],
                    has_vnni512,
                );
            }
        }

        for rb in 0..n_row_blocks_4 {
            let r0 = start_row + rb * 4;
            let ro0 = row_offset + rb * 4;
            let bias4 = [
                bias_at(bias, ro0),
                bias_at(bias, ro0 + 1),
                bias_at(bias, ro0 + 2),
                bias_at(bias, ro0 + 3),
            ];

            for (g_idx, group) in (group_chunk_start..group_chunk_end).enumerate() {
                let p_base = group * 8;
                let pf_hint = if group == group_chunk_start { pf_first } else { pf_rest };

                let group_corr = &chunk_corrs[g_idx.min(7)];
                let group_bcorr: &[f32] = if KIND == PAIR_KIND_BLOCKQ8 {
                    match block_corr {
                        Some(bc) => {
                            &bc[group * n_blocks_per_tok * 8..(group + 1) * n_blocks_per_tok * 8]
                        }
                        None => {
                            &local_bcorr[g_idx * n_blocks_per_tok * 8..(g_idx + 1) * n_blocks_per_tok * 8]
                        }
                    }
                } else {
                    &[]
                };

                let res = call_pair_kernel::<KIND>(
                    w_base,
                    row_bytes,
                    rowq8,
                    blockq8,
                    x_pairs,
                    n_blocks_per_tok,
                    r0,
                    0,
                    (group * 4) * n_blocks_per_tok,
                    n_blocks_per_tok,
                    pf_hint,
                    group_corr,
                    group_bcorr,
                );

                store_pair_group_4r::<ACCUMULATE, HAS_MAP>(
                    out_buf,
                    out_dim,
                    real_len,
                    p_base,
                    ro0,
                    &res,
                    bias4,
                    acc_map,
                );
            }
        }
    }
}}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
// SAFETY: caller upholds `compute_gemm_tile_pairs` contract and pinned `KIND`.
unsafe fn compute_gemm_tile_pairs_kblock_impl<const ACCUMULATE: bool, const HAS_MAP: bool, const KIND: u8>(
    start_row: usize,
    n_row_blocks_4: usize,
    w_base: *const u8,
    row_bytes: usize,
    out_dim: usize,
    real_len: usize,
    n_blocks_per_tok: usize,
    groups_per_chunk: usize,
    valid_groups: usize,
    chunks: usize,
    single_pass_weights: bool,
    large_k: bool,
    x_pairs: &[BlockQ8_1Pair],
    out_buf: DisjointOutputBuffer,
    row_offset: usize,
    bias: Option<&[f32]>,
    acc_map: Option<&[usize]>,
    rowq8: Option<&Rowq8PairWeights>,
    corr: Option<&[f32]>,
    blockq8: Option<&Blockq8PanelWeights>,
    block_corr: Option<&[f32]>,
) {
    // SAFETY: Caller upholds `compute_gemm_tile_pairs` contract and pinned `KIND`.
    unsafe {
    #[inline(always)]
    fn bias_at(bias: Option<&[f32]>, row: usize) -> f32 {
        bias.and_then(|b| b.get(row).copied()).unwrap_or(0.0)
    }

    const KC_BLOCKS: usize = 16; // 16 blocks = 512 elems per K panel
    const MC_PANELS: usize = 8; // 8 x 4-row panels = the 32-row MC tile
    const NC_MAX_GROUPS: usize = 8; // groups_per_chunk clamp limit
    const K_BLOCK_BYTES: usize = 34;
    let pf_first = if single_pass_weights { _MM_HINT_NTA } else { _MM_HINT_T0 };
    let pf_rest = if single_pass_weights {
        _MM_HINT_NTA
    } else if large_k {
        _MM_HINT_T0
    } else {
        -1
    };
    let has_vnni512 = has_avx512vnni_vl();
    let mut slice_bcorr = [0.0f32; KC_BLOCKS * 8];
    let mut acc = [0.0f32; MC_PANELS * 4 * NC_MAX_GROUPS * 8];

    for chunk in 0..chunks {
        let group_chunk_start = chunk * groups_per_chunk;
        let group_chunk_end = (group_chunk_start + groups_per_chunk).min(valid_groups);
        let n_groups = group_chunk_end - group_chunk_start;
        debug_assert!(
            (1..=NC_MAX_GROUPS).contains(&n_groups),
            "compute_gemm_tile_pairs: groups_per_chunk drifted outside the clamp"
        );

        let mut rt = 0;
        while rt < n_row_blocks_4 {
            let panels = MC_PANELS.min(n_row_blocks_4 - rt);
            acc.fill(0.0);

            let mut kb = 0;
            while kb < n_blocks_per_tok {
                let kc = KC_BLOCKS.min(n_blocks_per_tok - kb);
                let k_off = kb * K_BLOCK_BYTES;

                for rr in 0..panels {
                    let r0 = start_row + (rt + rr) * 4;
                    for g in 0..n_groups {
                        let group = group_chunk_start + g;
                        let pf_hint = if group == group_chunk_start { pf_first } else { pf_rest };

                        let group_corr: [f32; 8] = if KIND == PAIR_KIND_ROWQ8_PANEL || KIND == PAIR_KIND_ROWQ8_RAW {
                            if kb == 0 && kc == n_blocks_per_tok {
                                match corr {
                                    Some(c) => {
                                        let p_base = group * 8;
                                        let mut g_corr = [0.0f32; 8];
                                        if p_base < c.len() {
                                            let slice_len = (8).min(c.len() - p_base);
                                            g_corr[..slice_len].copy_from_slice(&c[p_base..p_base + slice_len]);
                                        }
                                        g_corr
                                    }
                                    None => {
                                        let p_off = (group * 4) * n_blocks_per_tok + kb;
                                        compute_pair_corr_8t_with_isa(
                                            &x_pairs[p_off..p_off + kc],
                                            &x_pairs[p_off + n_blocks_per_tok..p_off + n_blocks_per_tok + kc],
                                            &x_pairs[p_off + 2 * n_blocks_per_tok..p_off + 2 * n_blocks_per_tok + kc],
                                            &x_pairs[p_off + 3 * n_blocks_per_tok..p_off + 3 * n_blocks_per_tok + kc],
                                            has_vnni512,
                                        )
                                    }
                                }
                            } else {
                                let p_off = (group * 4) * n_blocks_per_tok + kb;
                                compute_pair_corr_8t_with_isa(
                                    &x_pairs[p_off..p_off + kc],
                                    &x_pairs[p_off + n_blocks_per_tok..p_off + n_blocks_per_tok + kc],
                                    &x_pairs[p_off + 2 * n_blocks_per_tok..p_off + 2 * n_blocks_per_tok + kc],
                                    &x_pairs[p_off + 3 * n_blocks_per_tok..p_off + 3 * n_blocks_per_tok + kc],
                                    has_vnni512,
                                )
                            }
                        } else {
                            [0.0f32; 8]
                        };

                        let group_bcorr: &[f32] = if KIND == PAIR_KIND_BLOCKQ8 {
                            match block_corr {
                                Some(bc) => {
                                    let s = (group * n_blocks_per_tok + kb) * 8;
                                    &bc[s..s + kc * 8]
                                }
                                None => {
                                    let p_off = (group * 4) * n_blocks_per_tok + kb;
                                    compute_block_corr_8t_with_isa(
                                        &x_pairs[p_off..p_off + kc],
                                        &x_pairs[p_off + n_blocks_per_tok..p_off + n_blocks_per_tok + kc],
                                        &x_pairs[p_off + 2 * n_blocks_per_tok..p_off + 2 * n_blocks_per_tok + kc],
                                        &x_pairs[p_off + 3 * n_blocks_per_tok..p_off + 3 * n_blocks_per_tok + kc],
                                        &mut slice_bcorr[..kc * 8],
                                        has_vnni512,
                                    );
                                    &slice_bcorr[..kc * 8]
                                }
                            }
                        } else {
                            &[]
                        };

                        let res = call_pair_kernel::<KIND>(
                            w_base,
                            row_bytes,
                            rowq8,
                            blockq8,
                            x_pairs,
                            n_blocks_per_tok,
                            r0,
                            k_off,
                            (group * 4) * n_blocks_per_tok + kb,
                            kc,
                            pf_hint,
                            &group_corr,
                            group_bcorr,
                        );
                        let base = (rr * n_groups + g) * 32;
                        for r in 0..4 {
                            let row_acc = &res[r];
                            let idx = base + r * 8;
                            for t in 0..8 {
                                acc[idx + t] += row_acc[t];
                            }
                        }
                    }
                }

                kb += kc;
            }

            for rr in 0..panels {
                let ro0 = row_offset + (rt + rr) * 4;
                let bias4 = [
                    bias_at(bias, ro0),
                    bias_at(bias, ro0 + 1),
                    bias_at(bias, ro0 + 2),
                    bias_at(bias, ro0 + 3),
                ];
                for g in 0..n_groups {
                    let p_base = (group_chunk_start + g) * 8;
                    let base = (rr * n_groups + g) * 32;
                    let res: [[f32; 8]; 4] = [
                        acc[base..base + 8].try_into().unwrap(),
                        acc[base + 8..base + 16].try_into().unwrap(),
                        acc[base + 16..base + 24].try_into().unwrap(),
                        acc[base + 24..base + 32].try_into().unwrap(),
                    ];
                    store_pair_group_4r::<ACCUMULATE, HAS_MAP>(
                        out_buf,
                        out_dim,
                        real_len,
                        p_base,
                        ro0,
                        &res,
                        bias4,
                        acc_map,
                    );
                }
            }

            rt += panels;
        }
    }
}}

/// Zero-stack-overhead, `0`-ULP bit-exact `KC`-sliced wide-`K` `Rowq8` tile driver
/// (`n_blocks_per_tok > 192`, e.g. `Qwen3-4B` `W_down` `K = 9,728` = `304` blocks).
///
/// Uses heap-backed `ROWQ8_WIDE_K_ACC_TLS` (`8 KiB`, `align(64)`, `0` stack bytes / `0` `__chkstk`)
/// so a `24`-block (`12 KiB`) `BlockQ8_1Pair` slice + `8 KiB` ZMM accumulators + `3 KiB` weight slab
/// (`23 KiB <= 32 KiB` L1D) stay 100% resident in L1D across `8` tetrads (`32` rows), while
/// `rb_base` (`304 KiB` weights) + `chunk` (`304 KiB` activations) = `608 KiB` fit inside Zen 4's
/// `1 MiB` private L2 cache.
///
/// # Safety
///
/// Caller upholds `compute_gemm_tile_pairs` preconditions, AVX-512 VNNI support, and `rq.tetrad_panel_bytes().is_some()`.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn compute_gemm_tile_rowq8_wide_k_avx512<const ACCUMULATE: bool, const HAS_MAP: bool>(
    start_row: usize,
    n_row_blocks_4: usize,
    out_dim: usize,
    real_len: usize,
    n_blocks_per_tok: usize,
    groups_per_chunk: usize,
    valid_groups: usize,
    chunks: usize,
    single_pass_weights: bool,
    x_pairs: &[BlockQ8_1Pair],
    out_buf: DisjointOutputBuffer,
    row_offset: usize,
    bias: Option<&[f32]>,
    acc_map: Option<&[usize]>,
    rq: &Rowq8PairWeights,
    corr: Option<&[f32]>,
) {
    // SAFETY: Caller guarantees valid `rq.tetrad_panel_bytes()`, `x_pairs`, `corr`, and `out_buf` bounds.
    unsafe {
    #[inline(always)]
    fn bias_at(bias: Option<&[f32]>, row: usize) -> f32 {
        bias.and_then(|b| b.get(row).copied()).unwrap_or(0.0)
    }

    let panel_all = rq.tetrad_panel_bytes().unwrap().as_ptr();
    let nb = rq.in_dim / 32;
    let n_k_slabs = n_blocks_per_tok.div_ceil(24);
    let kc_blocks = n_blocks_per_tok.div_ceil(n_k_slabs);

    let has_vnni512 = has_avx512vnni_vl();
    ROWQ8_WIDE_K_ACC_TLS.with(|cell| {
        let acc_base_mut = (*cell.get()).0.as_mut_ptr() as *mut f32;

        for chunk in 0..chunks {
            let group_chunk_start = chunk * groups_per_chunk;
            let group_chunk_end = (group_chunk_start + groups_per_chunk).min(valid_groups);
            let n_chunk_groups = group_chunk_end.saturating_sub(group_chunk_start);
            let mut chunk_corrs = [[0.0f32; 8]; 8];
            for g_idx in 0..n_chunk_groups.min(8) {
                let group = group_chunk_start + g_idx;
                let p_base = group * 8;
                chunk_corrs[g_idx] = match corr {
                    Some(c) => {
                        let mut g_corr = [0.0f32; 8];
                        if p_base < c.len() {
                            let slice_len = (8).min(c.len() - p_base);
                            g_corr[..slice_len].copy_from_slice(&c[p_base..p_base + slice_len]);
                        }
                        g_corr
                    }
                    None => {
                        let p_off = (group * 4) * n_blocks_per_tok;
                        compute_pair_corr_8t_with_isa(
                            &x_pairs[p_off..p_off + n_blocks_per_tok],
                            &x_pairs[p_off + n_blocks_per_tok..p_off + 2 * n_blocks_per_tok],
                            &x_pairs[p_off + 2 * n_blocks_per_tok..p_off + 3 * n_blocks_per_tok],
                            &x_pairs[p_off + 3 * n_blocks_per_tok..p_off + 4 * n_blocks_per_tok],
                            has_vnni512,
                        )
                    }
                };
            }

            let mut rb_base = 0usize;
            while rb_base < n_row_blocks_4 {
                let sub_cnt = ROWQ8_WIDE_K_MC_SUB.min(n_row_blocks_4 - rb_base);

                for (g_idx, group) in (group_chunk_start..group_chunk_end).enumerate() {
                    let p_base = group * 8;
                    let pair_group_base = (group * 4) * n_blocks_per_tok;
                    let group_corr = &chunk_corrs[g_idx.min(7)];
                    let pf_hint: i32 = if single_pass_weights {
                        _MM_HINT_NTA
                    } else if g_idx == 0 {
                        _MM_HINT_T0
                    } else {
                        -1
                    };

                    let mut kb = 0usize;
                    while kb < n_blocks_per_tok {
                        let kc = kc_blocks.min(n_blocks_per_tok - kb);
                        let init_zero = kb == 0;
                        let xp_off = pair_group_base + kb;
                        let (xp0, xp1, xp2, xp3) = (
                            &x_pairs[xp_off..xp_off + kc],
                            &x_pairs[xp_off + n_blocks_per_tok..xp_off + n_blocks_per_tok + kc],
                            &x_pairs[xp_off + 2 * n_blocks_per_tok..xp_off + 2 * n_blocks_per_tok + kc],
                            &x_pairs[xp_off + 3 * n_blocks_per_tok..xp_off + 3 * n_blocks_per_tok + kc],
                        );
                        for sub in 0..sub_cnt {
                            let r0 = start_row + (rb_base + sub) * 4;
                            debug_assert!(r0 % 4 == 0, "panel row base must be tetrad-aligned");
                            let panel_tetrad =
                                panel_all.add((r0 / 4) * nb * ROWQ8_PANEL_LANE_STEP_BYTES);
                            let acc_ptr = acc_base_mut.add(sub * ZMM_ACC_ROWQ8_FLOATS);
                            gemm_ukernel_rowq8_4r_8t_vnni512_panel_kslice(
                                panel_tetrad,
                                xp0,
                                xp1,
                                xp2,
                                xp3,
                                acc_ptr,
                                kc,
                                kb,
                                pf_hint,
                                sub == 0,
                                init_zero,
                            );
                        }
                        kb += kc;
                    }

                    for sub in 0..sub_cnt {
                        let r0 = start_row + (rb_base + sub) * 4;
                        let ro0 = row_offset + (rb_base + sub) * 4;
                        let bias4 = [
                            bias_at(bias, ro0),
                            bias_at(bias, ro0 + 1),
                            bias_at(bias, ro0 + 2),
                            bias_at(bias, ro0 + 3),
                        ];
                        let acc_ptr = (acc_base_mut as *const f32).add(sub * ZMM_ACC_ROWQ8_FLOATS);
                        let res = finalize_rowq8_4r_8t_acc_avx512(
                            acc_ptr,
                            &rq.row_scales.as_slice()[r0..r0 + 4],
                            group_corr,
                        );
                        store_pair_group_4r::<ACCUMULATE, HAS_MAP>(
                            out_buf,
                            out_dim,
                            real_len,
                            p_base,
                            ro0,
                            &res,
                            bias4,
                            acc_map,
                        );
                    }
                }

                rb_base += sub_cnt;
            }
        }
    });
}}

// Single-pass horizontally interleaved [Gate|Up] fused pair tile:
// one sweep over the activation panel feeds both weight buffers.

/// Mirror of the pairs tile driver's `GERU_KBLOCK` opt-in read (the
/// original static stays inside `compute_gemm_tile_pairs`). The single-pass
/// interleave covers only the full-K single-call lane; with the opt-in open the
/// fused drivers keep the two-pass routing (destination unchanged).
fn geru_gemm_pairs_kblock_opt_in() -> bool {
    static KBLOCK_OPT_IN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KBLOCK_OPT_IN.get_or_init(|| {
        std::env::var_os("GERU_KBLOCK").map(|v| v == "1").unwrap_or(false)
    })
}

fn geru_gemm_pairs_zmm_kslice_opt_in() -> bool {
    static ZMM_KSLICE_OPT_IN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ZMM_KSLICE_OPT_IN.get_or_init(|| {
        std::env::var_os("GERU_ZMM_KSLICE").map(|v| v == "1").unwrap_or(false)
    })
}

/// Single-pass lane eligibility for the fused SwiGLU gate/up drivers: the
/// exact legacy-caller preconditions of [`compute_gemm_tile_pairs`] (Q8_0
/// weights, ZMM-VNNI machine, whole 8-token group, whole 32-element K blocks,
/// 4-multiple row tiles) plus the single-pass coverage boundary "`GERU_KBLOCK`
/// closed". Callers pass the PER-CHUNK token count as `seq_len` (the tile
/// driver's step size), the gate/up `in_dim`, and the row-tile stride as
/// `out_dim` (the fused drivers hand `MC=32`, so `out_dim % 4 == 0` holds by
/// the tile geometry asserted upstream).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn gateup_single_pass_lane_eligible(
    ggml_type: GgmlType,
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
) -> bool {
    ggml_type == GgmlType::Q8_0
        && !geru_gemm_pairs_kblock_opt_in()
        && in_dim >= 32
        && in_dim % 32 == 0
        && out_dim % 4 == 0
        && seq_len >= 8
        && seq_len % 8 == 0
        && pair_q8_1_supported()
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
fn gateup_single_pass_lane_eligible(
    _ggml_type: GgmlType,
    _seq_len: usize,
    _in_dim: usize,
    _out_dim: usize,
) -> bool {
    false
}

/// Single-pass horizontally interleaved `[gate|up]` fused pair tile -- ONE
/// activation-panel sweep feeds both weight buffers. Mirrors the full-K
/// single-call loop of [`compute_gemm_tile_pairs`] EXCEPT that per (4-row
/// weight block, 8-token group) the GATE and UP ukernels are invoked
/// BACK-TO-BACK over the SAME pair-activation slices, so a chunk's activation
/// panel is swept ONCE for both weight buffers: the second ukernel read of
/// each 4-pair-row act panel hits L1D right behind the first. No
/// weight/activation relocation: the rowq8 tetrad-panel / 4-pointer / rowq4 /
/// legacy-broadcast arms are all mirrored 1:1 with the identical per-call
/// arguments, so panel prefetch semantics are retained.
///
/// BIT-IDENTITY ARGUMENT (per-element op order unchanged): every ukernel
/// invocation is a pure function of its arguments (the VNNI pair kernels hold
/// no cross-call state and the rowq8 corr-hoist preamble/epilogue reduces
/// strictly within one call), every store is row-exclusive, and the callers'
/// SiLU(gate)*up quantizing epilogues read the identical staging values in
/// identical order afterwards. Interleaving the call ORDER of two weight
/// buffers cannot change any produced bit of the Q8_1Pair region (qs bytes
/// AND dx lanes incl. the 1/9 s values).
///
/// Differences from [`compute_gemm_tile_pairs`] kept deliberately minimal:
/// * no `pair_real_len` / padded-dispatch handling (fused callers always feed
///   whole-8-token groups: real_len == seq_len, so the ragged cap
///   evaluates exactly `seq_len / 8` and is never consulted by the fused
///   stage -- the ragged machinery itself is untouched),
/// * no bias / residual-accumulate / scatter-map (the gate/up rows
///   are unbiased; the plain store keeps the same `res + 0.0` epilogue add
///   the legacy bias-at-None path performs so `-0.0` results behave
///   bit-identical, and padding stores cannot be skipped because none exist),
/// * remainder weight rows are impossible (`end_row - start_row` is the
///   `MC=32` tile asserted `% 32 == 0` upstream); asserted rather than
///   mirrored as the scalar fallback,
/// * the full-K single-call lane only: drivers route here exclusively when
///   `GERU_KBLOCK` is disabled, so the blocked variant
///   keeps the two-pass path (bit-identical, just not interleaved).
///
/// # Safety (caller obligations, x86_64 only)
/// * CPU supports the ZMM-VNNI pair ukernel family (`pair_q8_1_supported()`,
///   re-checked by the routing predicate),
/// * `x_pairs_chunk` holds `(seq_len / 2) * n_blocks_per_tok` aligned
///   [`BlockQ8_1Pair`] rows (asserted),
/// * weight provenance per `rowq8_*` (`rq.bytes`) and tetrad/row strides
///   (asserted inside the mirrored arms),
/// * `gate_buf` / `up_buf` are row-exclusive sibling `[seq_len, tile_stride]`
///   staging chunks (the fused drivers hand disjoint per-worker scratch
///   halves), not concurrently written by any other thread.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
// SAFETY: caller guarantees AVX-512 VNNI preconditions and valid bounds for runtime `kind`.
unsafe fn call_pair_kernel_dyn(
    kind: u8,
    w_base: *const u8,
    row_bytes: usize,
    rowq8: Option<&Rowq8PairWeights>,
    blockq8: Option<&Blockq8PanelWeights>,
    x_pairs: &[BlockQ8_1Pair],
    n_blocks_per_tok: usize,
    r0k: usize,
    k_off: usize,
    pair_base: usize,
    kblk_len: usize,
    pf: i32,
    group_corr: &[f32; 8],
    group_bcorr: &[f32],
) -> [[f32; 8]; 4] {
    // SAFETY: Caller guarantees valid weight/activation bounds and AVX-512 VNNI support.
    unsafe {
    match kind {
        PAIR_KIND_BLOCKQ8 => call_pair_kernel::<PAIR_KIND_BLOCKQ8>(
            w_base, row_bytes, rowq8, blockq8, x_pairs, n_blocks_per_tok, r0k, k_off, pair_base, kblk_len, pf, group_corr, group_bcorr,
        ),
        PAIR_KIND_ROWQ8_PANEL => call_pair_kernel::<PAIR_KIND_ROWQ8_PANEL>(
            w_base, row_bytes, rowq8, blockq8, x_pairs, n_blocks_per_tok, r0k, k_off, pair_base, kblk_len, pf, group_corr, group_bcorr,
        ),
        PAIR_KIND_ROWQ8_RAW => call_pair_kernel::<PAIR_KIND_ROWQ8_RAW>(
            w_base, row_bytes, rowq8, blockq8, x_pairs, n_blocks_per_tok, r0k, k_off, pair_base, kblk_len, pf, group_corr, group_bcorr,
        ),
        _ => call_pair_kernel::<PAIR_KIND_Q8_0_RAW>(
            w_base, row_bytes, rowq8, blockq8, x_pairs, n_blocks_per_tok, r0k, k_off, pair_base, kblk_len, pf, group_corr, group_bcorr,
        ),
    }
}}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
// SAFETY: caller guarantees valid `wg0..3`, `wu0..3`, `x_pairs_chunk`, `gate_buf`, `up_buf` bounds and AVX-512 VNNI support.
unsafe fn eval_and_store_gateup_raw_q8_0_group<const PF_G: u8, const PF_U: u8>(
    wg0: *const u8,
    wg1: *const u8,
    wg2: *const u8,
    wg3: *const u8,
    wu0: *const u8,
    wu1: *const u8,
    wu2: *const u8,
    wu3: *const u8,
    x_pairs_chunk: &[BlockQ8_1Pair],
    n_blocks_per_tok: usize,
    cols: usize,
    group: usize,
    tile_stride: usize,
    ro0: usize,
    gate_buf: DisjointOutputBuffer,
    up_buf: DisjointOutputBuffer,
) {
    // SAFETY: Caller guarantees valid `wg0..3`, `wu0..3`, `x_pairs_chunk`, `gate_buf`, `up_buf` bounds and AVX-512 VNNI.
    unsafe {
    let pair_base = (group * 4) * n_blocks_per_tok;
    let (xp0, xp1, xp2, xp3) = (
        &x_pairs_chunk[pair_base..pair_base + n_blocks_per_tok],
        &x_pairs_chunk[pair_base + n_blocks_per_tok..pair_base + 2 * n_blocks_per_tok],
        &x_pairs_chunk[pair_base + 2 * n_blocks_per_tok..pair_base + 3 * n_blocks_per_tok],
        &x_pairs_chunk[pair_base + 3 * n_blocks_per_tok..pair_base + 4 * n_blocks_per_tok],
    );
    let (res_g, res_u) = gemm_ukernel_q8_0_q8_1_gateup_4r_8t_vnni512_raw_bcast_mode::<PF_G, PF_U>(
        wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, xp0, xp1, xp2, xp3, cols,
    );
    let p_base = group * 8;
    let zero_bias = [0.0f32; 4];
    for t in 0..8usize {
        store_unified_4r_x86::<false>(
            gate_buf,
            p_base + t,
            tile_stride,
            ro0,
            [res_g[0][t], res_g[1][t], res_g[2][t], res_g[3][t]],
            zero_bias,
        );
        store_unified_4r_x86::<false>(
            up_buf,
            p_base + t,
            tile_stride,
            ro0,
            [res_u[0][t], res_u[1][t], res_u[2][t], res_u[3][t]],
            zero_bias,
        );
    }
}}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
// SAFETY: caller upholds `compute_gemm_tile_gateup_pairs` contract for raw `Q8_0` weights.
unsafe fn compute_gemm_tile_gateup_raw_q8_0_impl<const PF_FIRST: u8, const PF_REST_G: u8, const PF_REST_U: u8>(
    w_gate_bytes: &[u8],
    w_up_bytes: &[u8],
    row_bytes_gate: usize,
    row_bytes_up: usize,
    tile_stride: usize,
    n_blocks_per_tok: usize,
    groups_per_chunk: usize,
    valid_groups: usize,
    chunks: usize,
    x_pairs_chunk: &[BlockQ8_1Pair],
    gate_buf: DisjointOutputBuffer,
    up_buf: DisjointOutputBuffer,
    start_row: usize,
    n_row_blocks_4: usize,
) {
    // SAFETY: Caller upholds `compute_gemm_tile_gateup_pairs` contract for raw `Q8_0` weights.
    unsafe {
    let cols = n_blocks_per_tok * 32;
    let wg_base = w_gate_bytes.as_ptr();
    let wu_base = w_up_bytes.as_ptr();
    for chunk in 0..chunks {
        let group_chunk_start = chunk * groups_per_chunk;
        let group_chunk_end = (group_chunk_start + groups_per_chunk).min(valid_groups);
        if group_chunk_start >= group_chunk_end {
            continue;
        }
        for rb in 0..n_row_blocks_4 {
            let r0 = start_row + rb * 4;
            let ro0 = rb * 4;
            let (wg0, wg1, wg2, wg3) = (
                wg_base.add(r0 * row_bytes_gate),
                wg_base.add((r0 + 1) * row_bytes_gate),
                wg_base.add((r0 + 2) * row_bytes_gate),
                wg_base.add((r0 + 3) * row_bytes_gate),
            );
            let (wu0, wu1, wu2, wu3) = (
                wu_base.add(r0 * row_bytes_up),
                wu_base.add((r0 + 1) * row_bytes_up),
                wu_base.add((r0 + 2) * row_bytes_up),
                wu_base.add((r0 + 3) * row_bytes_up),
            );
            eval_and_store_gateup_raw_q8_0_group::<PF_FIRST, PF_FIRST>(
                wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3,
                x_pairs_chunk, n_blocks_per_tok, cols, group_chunk_start, tile_stride, ro0, gate_buf, up_buf,
            );
            for group in (group_chunk_start + 1)..group_chunk_end {
                eval_and_store_gateup_raw_q8_0_group::<PF_REST_G, PF_REST_U>(
                    wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3,
                    x_pairs_chunk, n_blocks_per_tok, cols, group, tile_stride, ro0, gate_buf, up_buf,
                );
            }
        }
    }
}}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
// SAFETY: caller upholds `compute_gemm_tile_gateup_pairs` contract and pinned `(GATE_KIND, UP_KIND)` / `MIXED`.
unsafe fn compute_gemm_tile_gateup_pairs_kind_impl<const GATE_KIND: u8, const UP_KIND: u8, const MIXED: bool>(
    gate_kind_rt: u8,
    up_kind_rt: u8,
    w_gate_bytes: &[u8],
    w_up_bytes: &[u8],
    row_bytes_gate: usize,
    row_bytes_up: usize,
    tile_stride: usize,
    n_blocks_per_tok: usize,
    groups_per_chunk: usize,
    valid_groups: usize,
    chunks: usize,
    single_pass_weights: bool,
    large_k_gate: bool,
    large_k_up: bool,
    x_pairs_chunk: &[BlockQ8_1Pair],
    rowq8_gate: Option<&Rowq8PairWeights>,
    rowq8_up: Option<&Rowq8PairWeights>,
    corr: Option<&[f32]>,
    blockq8_gate: Option<&Blockq8PanelWeights>,
    blockq8_up: Option<&Blockq8PanelWeights>,
    block_corr: Option<&[f32]>,
    gate_buf: DisjointOutputBuffer,
    up_buf: DisjointOutputBuffer,
    start_row: usize,
    n_row_blocks_4: usize,
) {
    // SAFETY: Caller upholds `compute_gemm_tile_gateup_pairs` contract and pinned `(GATE_KIND, UP_KIND)` / `MIXED`.
    unsafe {
    let wg_base = w_gate_bytes.as_ptr();
    let wu_base = w_up_bytes.as_ptr();
    let needs_corr = if MIXED {
        gate_kind_rt == PAIR_KIND_ROWQ8_PANEL
            || gate_kind_rt == PAIR_KIND_ROWQ8_RAW
            || up_kind_rt == PAIR_KIND_ROWQ8_PANEL
            || up_kind_rt == PAIR_KIND_ROWQ8_RAW
    } else {
        GATE_KIND == PAIR_KIND_ROWQ8_PANEL
            || GATE_KIND == PAIR_KIND_ROWQ8_RAW
            || UP_KIND == PAIR_KIND_ROWQ8_PANEL
            || UP_KIND == PAIR_KIND_ROWQ8_RAW
    };
    let needs_bcorr = if MIXED {
        gate_kind_rt == PAIR_KIND_BLOCKQ8 || up_kind_rt == PAIR_KIND_BLOCKQ8
    } else {
        GATE_KIND == PAIR_KIND_BLOCKQ8 || UP_KIND == PAIR_KIND_BLOCKQ8
    };

    let pf_first = if single_pass_weights { _MM_HINT_NTA } else { _MM_HINT_T0 };
    let pf_rest_gate = if single_pass_weights {
        _MM_HINT_NTA
    } else if large_k_gate {
        _MM_HINT_T0
    } else {
        -1
    };
    let pf_rest_up = if single_pass_weights {
        _MM_HINT_NTA
    } else if large_k_up {
        _MM_HINT_T0
    } else {
        -1
    };

    let has_vnni512 = has_avx512vnni_vl();
    let mut local_bcorr = Vec::new();
    for chunk in 0..chunks {
        let group_chunk_start = chunk * groups_per_chunk;
        let group_chunk_end = (group_chunk_start + groups_per_chunk).min(valid_groups);
        let n_chunk_groups = group_chunk_end.saturating_sub(group_chunk_start);
        if n_chunk_groups == 0 {
            continue;
        }
        let mut chunk_corrs = [[0.0f32; 8]; 8];
        if needs_corr {
            for g_idx in 0..n_chunk_groups.min(8) {
                let group = group_chunk_start + g_idx;
                let p_base = group * 8;
                chunk_corrs[g_idx] = match corr {
                    Some(c) => {
                        let mut g_corr = [0.0f32; 8];
                        if p_base < c.len() {
                            let slice_len = (8).min(c.len() - p_base);
                            g_corr[..slice_len].copy_from_slice(&c[p_base..p_base + slice_len]);
                        }
                        g_corr
                    }
                    None => {
                        let p_off = (group * 4) * n_blocks_per_tok;
                        compute_pair_corr_8t_with_isa(
                            &x_pairs_chunk[p_off..p_off + n_blocks_per_tok],
                            &x_pairs_chunk[p_off + n_blocks_per_tok..p_off + 2 * n_blocks_per_tok],
                            &x_pairs_chunk[p_off + 2 * n_blocks_per_tok..p_off + 3 * n_blocks_per_tok],
                            &x_pairs_chunk[p_off + 3 * n_blocks_per_tok..p_off + 4 * n_blocks_per_tok],
                            has_vnni512,
                        )
                    }
                };
            }
        }
        let chunk_bcorr: &[f32] = if needs_bcorr {
            match block_corr {
                Some(bc) => {
                    &bc[group_chunk_start * n_blocks_per_tok * 8..group_chunk_end * n_blocks_per_tok * 8]
                }
                None => {
                    let need = n_chunk_groups * n_blocks_per_tok * 8;
                    if local_bcorr.len() < need {
                        local_bcorr.resize(need, 0.0f32);
                    }
                    for g_idx in 0..n_chunk_groups {
                        let group = group_chunk_start + g_idx;
                        let p_off = (group * 4) * n_blocks_per_tok;
                        compute_block_corr_8t_with_isa(
                            &x_pairs_chunk[p_off..p_off + n_blocks_per_tok],
                            &x_pairs_chunk[p_off + n_blocks_per_tok..p_off + 2 * n_blocks_per_tok],
                            &x_pairs_chunk[p_off + 2 * n_blocks_per_tok..p_off + 3 * n_blocks_per_tok],
                            &x_pairs_chunk[p_off + 3 * n_blocks_per_tok..p_off + 4 * n_blocks_per_tok],
                            &mut local_bcorr[g_idx * n_blocks_per_tok * 8..(g_idx + 1) * n_blocks_per_tok * 8],
                            has_vnni512,
                        );
                    }
                    &local_bcorr[..need]
                }
            }
        } else {
            &[]
        };

        let zero_bias = [0.0f32; 4];
        for rb in 0..n_row_blocks_4 {
            let r0 = start_row + rb * 4;
            let ro0 = rb * 4;

            let eval_group = |g_idx: usize, pf_g: i32, pf_u: i32| {
                let group = group_chunk_start + g_idx;
                let p_base = group * 8;
                let pair_base = (group * 4) * n_blocks_per_tok;
                let group_corr = &chunk_corrs[g_idx.min(7)];
                let group_bcorr: &[f32] = if needs_bcorr {
                    &chunk_bcorr[g_idx * n_blocks_per_tok * 8..(g_idx + 1) * n_blocks_per_tok * 8]
                } else {
                    &[]
                };

                let res_g = if MIXED {
                    call_pair_kernel_dyn(
                        gate_kind_rt, wg_base, row_bytes_gate, rowq8_gate, blockq8_gate,
                        x_pairs_chunk, n_blocks_per_tok, r0, 0, pair_base, n_blocks_per_tok, pf_g, group_corr, group_bcorr,
                    )
                } else {
                    call_pair_kernel::<GATE_KIND>(
                        wg_base, row_bytes_gate, rowq8_gate, blockq8_gate,
                        x_pairs_chunk, n_blocks_per_tok, r0, 0, pair_base, n_blocks_per_tok, pf_g, group_corr, group_bcorr,
                    )
                };
                let res_u = if MIXED {
                    call_pair_kernel_dyn(
                        up_kind_rt, wu_base, row_bytes_up, rowq8_up, blockq8_up,
                        x_pairs_chunk, n_blocks_per_tok, r0, 0, pair_base, n_blocks_per_tok, pf_u, group_corr, group_bcorr,
                    )
                } else {
                    call_pair_kernel::<UP_KIND>(
                        wu_base, row_bytes_up, rowq8_up, blockq8_up,
                        x_pairs_chunk, n_blocks_per_tok, r0, 0, pair_base, n_blocks_per_tok, pf_u, group_corr, group_bcorr,
                    )
                };

                for t in 0..8usize {
                    store_unified_4r_x86::<false>(
                        gate_buf,
                        p_base + t,
                        tile_stride,
                        ro0,
                        [res_g[0][t], res_g[1][t], res_g[2][t], res_g[3][t]],
                        zero_bias,
                    );
                    store_unified_4r_x86::<false>(
                        up_buf,
                        p_base + t,
                        tile_stride,
                        ro0,
                        [res_u[0][t], res_u[1][t], res_u[2][t], res_u[3][t]],
                        zero_bias,
                    );
                }
            };

            eval_group(0, pf_first, pf_first);
            for g_idx in 1..n_chunk_groups {
                eval_group(g_idx, pf_rest_gate, pf_rest_up);
            }
        }
    }
}}

/// Fused gate/up pair-GEMM tile driver using horizontally interleaved `[Gate | Up]` execution.
///
/// # Safety
///
/// Caller guarantees AVX-512 VNNI+BW+VL+FMA+F16C, `seq_len >= 8 && seq_len % 8 == 0`, `in_dim % 32 == 0`, `(end_row - start_row) % 4 == 0`, and valid disjoint `gate_buf`/`up_buf` slices.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
unsafe fn compute_gemm_tile_gateup_pairs(
    w_gate_bytes: &[u8],
    w_up_bytes: &[u8],
    row_bytes_gate: usize,
    row_bytes_up: usize,
    in_dim: usize,
    // fp32 staging row stride of both chunk tiles (the fused drivers hand MC)
    tile_stride: usize,
    // this chunk's token count (legacy fused dispatch: whole 8-token groups)
    seq_len: usize,
    n_blocks_per_tok: usize,
    x_pairs_chunk: &[BlockQ8_1Pair],
    rowq8_gate: Option<&Rowq8PairWeights>,
    rowq8_up: Option<&Rowq8PairWeights>,
    corr: Option<&[f32]>,
    blockq8_gate: Option<&Blockq8PanelWeights>,
    blockq8_up: Option<&Blockq8PanelWeights>,
    block_corr: Option<&[f32]>,
    gate_buf: DisjointOutputBuffer,
    up_buf: DisjointOutputBuffer,
    start_row: usize,
    end_row: usize,
) -> Result<(), GeruError> {
    // SAFETY: Upheld by caller contract (`x_pairs_chunk`, weights, and disjoint `gate_buf`/`up_buf`).
    unsafe {
    let row_bytes_gate = rowq8_gate
        .map(|rq| rq.row_bytes())
        .or_else(|| blockq8_gate.map(|bq| bq.row_bytes()))
        .unwrap_or(row_bytes_gate);
    let row_bytes_up = rowq8_up
        .map(|rq| rq.row_bytes())
        .or_else(|| blockq8_up.map(|bq| bq.row_bytes()))
        .unwrap_or(row_bytes_up);
    debug_assert!(
        seq_len >= 8 && seq_len % 8 == 0 && in_dim % 32 == 0,
        "compute_gemm_tile_gateup_pairs: legacy-caller pair preconditions violated"
    );
    debug_assert_eq!(
        x_pairs_chunk.len(),
        (seq_len / 2) * n_blocks_per_tok,
        "compute_gemm_tile_gateup_pairs: pair activation chunk too short"
    );
    debug_assert_eq!(row_bytes_gate, row_bytes_up, "fused gate/up row strides diverge");
    let n_row_blocks_4 = (end_row - start_row) / 4;
    debug_assert_eq!(
        n_row_blocks_4 * 4,
        end_row - start_row,
        "compute_gemm_tile_gateup_pairs: weight-row tile height must be a multiple of 4"
    );

    let classify_kind = |w_bytes: &[u8], rq_opt: Option<&Rowq8PairWeights>, bq_opt: Option<&Blockq8PanelWeights>| -> u8 {
        if bq_opt.is_some() {
            PAIR_KIND_BLOCKQ8
        } else if let Some(rq) = rq_opt {
            if rq.tetrad_panel.is_none() {
                debug_assert_eq!(
                    w_bytes.as_ptr(),
                    rq.bytes.as_slice().as_ptr(),
                    "B1 fused tile: weight bytes must be the requant tensor"
                );
            }
            match rq.format {
                CanonicalFormat::U8128 => {
                    if rq.tetrad_panel_bytes().is_some() {
                        PAIR_KIND_ROWQ8_PANEL
                    } else {
                        PAIR_KIND_ROWQ8_RAW
                    }
                }
            }
        } else {
            PAIR_KIND_Q8_0_RAW
        }
    };
    let gate_kind = classify_kind(w_gate_bytes, rowq8_gate, blockq8_gate);
    let up_kind = classify_kind(w_up_bytes, rowq8_up, blockq8_up);

    let act_bytes_per_group = n_blocks_per_tok * 4 * std::mem::size_of::<BlockQ8_1Pair>();
    const ACT_L2_BUDGET: usize = 320 * 1024;
    let groups_per_chunk = (ACT_L2_BUDGET / act_bytes_per_group.max(1)).clamp(1, 8);

    let total_groups = seq_len / 8;
    let valid_groups = total_groups;
    let chunks = total_groups.div_ceil(groups_per_chunk);

    const L1_WEIGHT_BUDGET: usize = 24 * 1024;
    let large_k_gate = 4 * row_bytes_gate > L1_WEIGHT_BUDGET;
    let large_k_up = 4 * row_bytes_up > L1_WEIGHT_BUDGET;
    let single_pass_weights = valid_groups <= 1 && chunks == 1 && !large_k_gate && !large_k_up;

    if n_row_blocks_4 > 0 && valid_groups > 0 {
        if gate_kind == PAIR_KIND_Q8_0_RAW && up_kind == PAIR_KIND_Q8_0_RAW {
            match (single_pass_weights, large_k_gate, large_k_up) {
                (true, _, _) => compute_gemm_tile_gateup_raw_q8_0_impl::<2, 2, 2>(
                    w_gate_bytes, w_up_bytes, row_bytes_gate, row_bytes_up, tile_stride,
                    n_blocks_per_tok, groups_per_chunk, valid_groups, chunks, x_pairs_chunk,
                    gate_buf, up_buf, start_row, n_row_blocks_4,
                ),
                (false, true, true) => compute_gemm_tile_gateup_raw_q8_0_impl::<1, 1, 1>(
                    w_gate_bytes, w_up_bytes, row_bytes_gate, row_bytes_up, tile_stride,
                    n_blocks_per_tok, groups_per_chunk, valid_groups, chunks, x_pairs_chunk,
                    gate_buf, up_buf, start_row, n_row_blocks_4,
                ),
                (false, false, false) => compute_gemm_tile_gateup_raw_q8_0_impl::<1, 0, 0>(
                    w_gate_bytes, w_up_bytes, row_bytes_gate, row_bytes_up, tile_stride,
                    n_blocks_per_tok, groups_per_chunk, valid_groups, chunks, x_pairs_chunk,
                    gate_buf, up_buf, start_row, n_row_blocks_4,
                ),
                (false, true, false) => compute_gemm_tile_gateup_raw_q8_0_impl::<1, 1, 0>(
                    w_gate_bytes, w_up_bytes, row_bytes_gate, row_bytes_up, tile_stride,
                    n_blocks_per_tok, groups_per_chunk, valid_groups, chunks, x_pairs_chunk,
                    gate_buf, up_buf, start_row, n_row_blocks_4,
                ),
                (false, false, true) => compute_gemm_tile_gateup_raw_q8_0_impl::<1, 0, 1>(
                    w_gate_bytes, w_up_bytes, row_bytes_gate, row_bytes_up, tile_stride,
                    n_blocks_per_tok, groups_per_chunk, valid_groups, chunks, x_pairs_chunk,
                    gate_buf, up_buf, start_row, n_row_blocks_4,
                ),
            }
        } else {
            macro_rules! dispatch_gateup_kind {
                ($gk:expr, $uk:expr, $mixed:expr) => {
                    compute_gemm_tile_gateup_pairs_kind_impl::<$gk, $uk, $mixed>(
                        gate_kind, up_kind, w_gate_bytes, w_up_bytes, row_bytes_gate, row_bytes_up,
                        tile_stride, n_blocks_per_tok, groups_per_chunk, valid_groups, chunks,
                        single_pass_weights, large_k_gate, large_k_up, x_pairs_chunk,
                        rowq8_gate, rowq8_up, corr, blockq8_gate, blockq8_up, block_corr,
                        gate_buf, up_buf, start_row, n_row_blocks_4,
                    )
                };
            }
            match (gate_kind, up_kind) {
                (PAIR_KIND_ROWQ8_PANEL, PAIR_KIND_ROWQ8_PANEL) => {
                    dispatch_gateup_kind!(PAIR_KIND_ROWQ8_PANEL, PAIR_KIND_ROWQ8_PANEL, false);
                }
                (PAIR_KIND_ROWQ8_RAW, PAIR_KIND_ROWQ8_RAW) => {
                    dispatch_gateup_kind!(PAIR_KIND_ROWQ8_RAW, PAIR_KIND_ROWQ8_RAW, false);
                }
                (PAIR_KIND_BLOCKQ8, PAIR_KIND_BLOCKQ8) => {
                    dispatch_gateup_kind!(PAIR_KIND_BLOCKQ8, PAIR_KIND_BLOCKQ8, false);
                }
                _ => {
                    dispatch_gateup_kind!(0, 0, true);
                }
            }
        }
    }

    debug_assert_eq!(
        n_row_blocks_4 * 4,
        end_row - start_row,
        "compute_gemm_tile_gateup_pairs: row remainders are not mirrored"
    );

    Ok(())
}}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn matmul_fused_gateup_pair_single_pass_chunk(
    w_gate_bytes: &[u8],
    w_up_bytes: &[u8],
    row_bytes_gate: usize,
    row_bytes_up: usize,
    in_dim: usize,
    tile_stride: usize,
    p_chunk: usize,
    n_blocks_per_tok: usize,
    x_pairs_chunk: &[BlockQ8_1Pair],
    rowq8_gate: Option<&Rowq8PairWeights>,
    rowq8_up: Option<&Rowq8PairWeights>,
    corr: Option<&[f32]>,
    blockq8_gate: Option<&Blockq8PanelWeights>,
    blockq8_up: Option<&Blockq8PanelWeights>,
    block_corr: Option<&[f32]>,
    gate_buf: DisjointOutputBuffer,
    up_buf: DisjointOutputBuffer,
    r_base: usize,
) -> Result<(), GeruError> {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: AVX-512 VNNI verified at entry and each worker owns a disjoint `[r_base..r_end)` slice of `gate_buf`/`up_buf`.
        unsafe {
            compute_gemm_tile_gateup_pairs(
                w_gate_bytes,
                w_up_bytes,
                row_bytes_gate,
                row_bytes_up,
                in_dim,
                tile_stride,
                p_chunk,
                n_blocks_per_tok,
                x_pairs_chunk,
                rowq8_gate,
                rowq8_up,
                corr,
                blockq8_gate,
                blockq8_up,
                block_corr,
                gate_buf,
                up_buf,
                r_base,
                r_base + tile_stride,
            )
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (
            w_gate_bytes,
            w_up_bytes,
            row_bytes_gate,
            row_bytes_up,
            in_dim,
            tile_stride,
            p_chunk,
            n_blocks_per_tok,
            x_pairs_chunk,
            rowq8_gate,
            rowq8_up,
            corr,
            blockq8_gate,
            blockq8_up,
            block_corr,
            gate_buf,
            up_buf,
            r_base,
        );
        Err(GeruError::Custom(
            "B1 single-pass pair lane requires x86_64 (routing predicate must guard)".to_string(),
        ))
    }
}
