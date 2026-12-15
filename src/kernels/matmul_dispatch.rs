// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Row-tiled GEMM validation, 1-token scalar/VNNI tails, and dispatchers.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::sync::Mutex;
use crate::error::GeruError;
use crate::quant::f16_to_f32;
use crate::types::GgmlType;

use super::fused_norm::{MAX_STACK_TASKS};
use super::isa::{has_avx512vnni_vl, has_f16c, has_fma, pair_q8_1_dispatch_eligible};
#[cfg(target_arch = "x86_64")]
use super::isa::{extract_f32x8_hi, hsum256_ps};
use super::matmul_tile::{compute_gemm_tile, compute_gemm_tile_ext};
#[cfg(target_arch = "x86_64")]
use super::matmul_tile::{compute_gemm_tile_pairs};
use super::quant_blocks::{BLOCKQ8_SCALES_STEP_BYTES, Blockq8PanelWeights, ROWQ8_PANEL_LANE_STEP_BYTES, ROWQ8_PANEL_REC_BYTES, Rowq8PairWeights};
use super::quant_q8_1::{BlockQ8_1, BlockQ8_1Pair, compute_block_corr_8t_with_isa, compute_pair_corr_8t_with_isa, quantize_matrix_q8_1};
use super::thread_pool::{DisjointOutputBuffer, global_thread_pool};

// Fallback thread-local buffer: the engine hot path (`safe_matmul`) now quantizes
// into the scratchpad's shared `q8_1_scratch`, so this thread-local only ever
// serves public API callers (`matmul_row_tiled` re-exported from lib.rs, and the
// gpu.rs lane) and the rare oversize-fallback case -- it stays a zero-capacity
// `Vec` during normal inference instead of holding a multi-MB per-thread buffer.
thread_local! {
    static Q8_1_SCRATCH: std::cell::RefCell<Vec<BlockQ8_1>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(super) fn validate_rowq8_weights(
    rq: &Rowq8PairWeights,
    in_dim: usize,
    out_dim: usize,
    fn_name: &str,
) -> Result<usize, GeruError> {
    if rq.in_dim != in_dim || rq.out_dim != out_dim {
        return Err(GeruError::DimensionMismatch {
            expected: vec![in_dim as u64, out_dim as u64],
            actual: vec![rq.in_dim as u64, rq.out_dim as u64],
            context: format!("{fn_name}: Rowq8PairWeights geometry mismatch"),
        });
    }
    if rq.row_scales.as_slice().len() < out_dim {
        return Err(GeruError::DimensionMismatch {
            expected: vec![out_dim as u64],
            actual: vec![rq.row_scales.as_slice().len() as u64],
            context: format!("{fn_name}: Rowq8PairWeights row_scales too small"),
        });
    }
    let row_bytes = in_dim
        .div_ceil(32)
        .checked_mul(34)
        .ok_or_else(|| GeruError::Custom(format!("{fn_name}: row_bytes overflow")))?;
    if let Some(panel) = rq.tetrad_panel_bytes() {
        let panel_needed = rq
            .tetrad_panel_len()
            .ok_or_else(|| GeruError::Custom(format!("{fn_name}: invalid tetrad_panel geometry")))?;
        if panel.len() < panel_needed {
            return Err(GeruError::DimensionMismatch {
                expected: vec![panel_needed as u64],
                actual: vec![panel.len() as u64],
                context: format!("{fn_name}: Rowq8PairWeights tetrad_panel too small"),
            });
        }
    } else {
        let bytes_needed = out_dim
            .checked_mul(row_bytes)
            .ok_or_else(|| GeruError::Custom(format!("{fn_name}: Rowq8PairWeights bytes overflow")))?;
        if rq.bytes.as_slice().len() < bytes_needed {
            return Err(GeruError::DimensionMismatch {
                expected: vec![bytes_needed as u64],
                actual: vec![rq.bytes.as_slice().len() as u64],
                context: format!("{fn_name}: Rowq8PairWeights bytes too small"),
            });
        }
    }
    Ok(row_bytes)
}

pub(super) fn validate_blockq8_weights(
    bq: &Blockq8PanelWeights,
    in_dim: usize,
    out_dim: usize,
    fn_name: &str,
) -> Result<usize, GeruError> {
    if bq.in_dim != in_dim || bq.out_dim != out_dim {
        return Err(GeruError::DimensionMismatch {
            expected: vec![in_dim as u64, out_dim as u64],
            actual: vec![bq.in_dim as u64, bq.out_dim as u64],
            context: format!("{fn_name}: Blockq8PanelWeights geometry mismatch"),
        });
    }
    if out_dim % 4 != 0 {
        return Err(GeruError::Custom(format!(
            "{fn_name}: Blockq8PanelWeights requires out_dim % 4 == 0 (got {out_dim})"
        )));
    }
    let n_blocks = in_dim.div_ceil(32);
    let row_bytes = n_blocks
        .checked_mul(34)
        .ok_or_else(|| GeruError::Custom(format!("{fn_name}: row_bytes overflow")))?;
    let tetrads = out_dim / 4;
    let panel_needed = tetrads
        .checked_mul(n_blocks)
        .and_then(|v| v.checked_mul(ROWQ8_PANEL_LANE_STEP_BYTES))
        .ok_or_else(|| GeruError::Custom(format!("{fn_name}: Blockq8PanelWeights panel overflow")))?;
    if bq.panel_bytes().len() < panel_needed {
        return Err(GeruError::DimensionMismatch {
            expected: vec![panel_needed as u64],
            actual: vec![bq.panel_bytes().len() as u64],
            context: format!("{fn_name}: Blockq8PanelWeights tetrad_panel too small"),
        });
    }
    let scales_needed = tetrads
        .checked_mul(n_blocks)
        .and_then(|v| v.checked_mul(BLOCKQ8_SCALES_STEP_BYTES))
        .ok_or_else(|| GeruError::Custom(format!("{fn_name}: Blockq8PanelWeights scales overflow")))?;
    if bq.scales_bytes().len() < scales_needed {
        return Err(GeruError::DimensionMismatch {
            expected: vec![scales_needed as u64],
            actual: vec![bq.scales_bytes().len() as u64],
            context: format!("{fn_name}: Blockq8PanelWeights block_scales too small"),
        });
    }
    Ok(row_bytes)
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_row_tiled_with_q8_1(
    w_bytes: &[u8],
    ggml_type: GgmlType,
    in_dim: usize,
    out_dim: usize,
    x_slice: &[f32],
    q8_1_slice: Option<&[BlockQ8_1]>,
    out_slice: &mut [f32],
    bias: Option<&[f32]>,
    num_threads: usize,
) -> Result<(), GeruError> {
    if in_dim == 0 || out_dim == 0 || x_slice.is_empty() {
        return Ok(());
    }

    // Note: the calling (host application) thread is deliberately never pinned by
    // GERu. The previous implementation permanently pinned every caller thread (e.g. Tokio
    // or Rayon workers in a host web server) to Core 0 without saving/restoring its affinity
    // mask, collapsing the entire host process onto one core. Pool-owned worker threads are
    // pinned in `ThreadPool::new` with save/restore semantics instead.

    let row_bytes = ggml_type
        .checked_byte_size_for_elements(in_dim)
        .ok_or_else(|| GeruError::Custom("matmul_row_tiled_with_q8_1 row_bytes overflow".into()))?;
    let total_expected_w = out_dim
        .checked_mul(row_bytes)
        .ok_or_else(|| GeruError::Custom("matmul_row_tiled_with_q8_1 weight size overflow".into()))?;
    if w_bytes.len() < total_expected_w {
        return Err(GeruError::InvalidTensorBounds {
            name: "matmul_weight".to_string(),
            offset: 0,
            size: total_expected_w as u64,
            file_size: w_bytes.len() as u64,
        });
    }

    let seq_len = x_slice.len() / in_dim;
    if seq_len == 0 {
        return Ok(());
    }
    let out_needed = seq_len
        .checked_mul(out_dim)
        .ok_or_else(|| GeruError::Custom("matmul_row_tiled_with_q8_1 out_slice overflow".into()))?;
    if out_slice.len() < out_needed {
        return Err(GeruError::DimensionMismatch {
            expected: vec![out_needed as u64],
            actual: vec![out_slice.len() as u64],
            context: "matmul_row_tiled out_slice too small".to_string(),
        });
    }
    if let Some(b) = bias {
        if b.len() < out_dim {
            return Err(GeruError::DimensionMismatch {
                expected: vec![out_dim as u64],
                actual: vec![b.len() as u64],
                context: "matmul_row_tiled bias too small".to_string(),
            });
        }
    }
    if let Some(q) = q8_1_slice {
        let q_needed = seq_len
            .checked_mul(in_dim.div_ceil(32))
            .ok_or_else(|| GeruError::Custom("matmul_row_tiled_with_q8_1 q8_1 overflow".into()))?;
        if q.len() < q_needed {
            return Err(GeruError::DimensionMismatch {
                expected: vec![q_needed as u64],
                actual: vec![q.len() as u64],
                context: "matmul_row_tiled_with_q8_1 q8_1_slice too small".to_string(),
            });
        }
    }

    let out_len = out_slice.len();
    let out_buf = DisjointOutputBuffer {
        ptr: out_slice.as_mut_ptr(),
        len: out_len,
    };

    let n_blocks_4 = seq_len / 4;

    if ggml_type == GgmlType::Q8_0 {
        if let Some(q) = q8_1_slice {
            return matmul_row_tiled_dispatch(
                w_bytes,
                row_bytes,
                ggml_type,
                in_dim,
                out_dim,
                seq_len,
                n_blocks_4,
                x_slice,
                Some(q),
                None,
                out_buf,
                bias,
                num_threads,
                false,
                None,
                None,
            );
        }

        let n_blocks_per_tok = in_dim.div_ceil(32);
        let needed = seq_len * n_blocks_per_tok;
        // F16 requant auto-dispatch (F16 lane 2026-11-02): callers that hand
        // an unfilled activation slice (`q8_1_slice = None`) for a Q8_0-typed
        // weight (the N=1-sliced final-token paths, and any Q8_0-presented
        // requant tensor) must NOT engage the kernels' retained thread-local
        // scratch (the process-wide byte-exact leak audit counts its
        // once-per-thread capacity as a leak). Quantize into a transient heap
        // buffer instead (negligible on the N=1 cold paths this covers).
        Q8_1_SCRATCH.with(|cell| {
            let mut buf = cell.borrow_mut();
            if buf.len() < needed {
                buf.resize(needed, BlockQ8_1::default());
            }
            let q_buf = &mut buf[..needed];
            // Propagate pool/task errors (never continue after a panicking task
            // leaves this scratch buffer corrupted).
            quantize_matrix_q8_1(x_slice, in_dim, q_buf, num_threads).map_err(|e| {
                GeruError::Custom(format!("quantize_matrix_q8_1 failed during matmul_row_tiled_with_q8_1: {}", e))
            })?;

            matmul_row_tiled_dispatch(
                w_bytes,
                row_bytes,
                ggml_type,
                in_dim,
                out_dim,
                seq_len,
                n_blocks_4,
                x_slice,
                Some(&*q_buf),
                None,
                out_buf,
                bias,
                num_threads,
                false,
                None,
                None,
            )
        })
    } else {
        matmul_row_tiled_dispatch(
            w_bytes,
            row_bytes,
            ggml_type,
            in_dim,
            out_dim,
            seq_len,
            n_blocks_4,
            x_slice,
            None,
            None,
            out_buf,
            bias,
            num_threads,
            false,
            None,
            None,
        )
    }
}

/// W_down-style GEMM entry point whose activations are *already* quantized
/// into `BlockQ8_1` blocks (produced by the fused SwiGLU stage directly into
/// the scratchpad's `q8_1_scratch` region B).
///
/// Unlike [`matmul_row_tiled_with_q8_1`] this has no fp32 input slice at all:
/// `q8_1_slice` is `[n_blocks_per_tok]` blocks per activation row, laid out
/// token-by-token contiguously exactly as the fused SwiGLU epilogue wrote it.
/// Requires `ggml_type == Q8_0` weights (the GEMM consumes Q8_1 activations).
pub fn matmul_row_tiled_q8_1_only(
    w_bytes: &[u8],
    ggml_type: GgmlType,
    in_dim: usize,
    out_dim: usize,
    q8_1_slice: &[BlockQ8_1],
    seq_len: usize,
    out_slice: &mut [f32],
    weight_name: &str,
    num_threads: usize,
) -> Result<(), GeruError> {
    matmul_q8_1_only_inner(
        w_bytes,
        ggml_type,
        in_dim,
        out_dim,
        q8_1_slice,
        seq_len,
        out_slice,
        weight_name,
        num_threads,
        false,
        None,
        "matmul_row_tiled_q8_1_only",
    )
}

/// Same GEMM as [`matmul_row_tiled_q8_1_only`], but the epilogue accumulates
/// into `out_slice` in place (`out[dst_row(p) * out_dim + r] += val`) -- the
/// fused W_down + in-place residual pass, eliminating the `[seq, d_model]` FP32
/// staging buffer and the separate post-FFN residual pass.
///
/// ## Row-ownership invariant (no atomics required)
/// The multi-threaded path is tile work-stealing over disjoint row ranges
/// (`[start_row, end_row)`), and each output element `[p, r]` receives its
/// complete K reduction INSIDE a single ukernel call (the K dimension is never
/// sliced across threads). Two threads
/// therefore never touch the same `(p, r)` slot: for a given activation row
/// `p` only one thread holds the tile that owns row `r`, so the `+=` into
/// `hidden[dst_row(p)][r]` is exclusive and no partial K sums interleaved
/// from other threads can exist (they are computed inside the ukernel).
///
/// `dst_row_map` remaps activation row `p` onto a destination hidden row for
/// scatter-pooling call sites (sequence batching / late-chunk); it must cover
/// all `seq_len` rows and produce disjoint destinations.
pub(super) fn validate_dst_row_map(
    dst_row_map: &[usize],
    seq_len: usize,
    out_slice_len: usize,
    out_dim: usize,
) -> Result<(), GeruError> {
    if dst_row_map.len() < seq_len {
        return Err(GeruError::DimensionMismatch {
            expected: vec![seq_len as u64],
            actual: vec![dst_row_map.len() as u64],
            context: format!(
                "dst_row_map length {} shorter than activation rows {}",
                dst_row_map.len(),
                seq_len
            ),
        });
    }
    let out_rows = out_slice_len / out_dim.max(1);
    let mut seen = vec![false; out_rows];
    for &d in &dst_row_map[..seq_len] {
        if d >= out_rows {
            return Err(GeruError::DimensionMismatch {
                expected: vec![out_rows as u64],
                actual: vec![d as u64],
                context: format!(
                    "dst_row_map destination {} out of range 0..{} destination rows",
                    d, out_rows
                ),
            });
        }
        if seen[d] {
            return Err(GeruError::DimensionMismatch {
                expected: vec![seq_len as u64],
                actual: vec![d as u64],
                context: format!(
                    "dst_row_map destination {} appears twice (rows must map disjointly)",
                    d
                ),
            });
        }
        seen[d] = true;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_row_tiled_q8_1_residual_accum(
    w_bytes: &[u8],
    ggml_type: GgmlType,
    in_dim: usize,
    out_dim: usize,
    q8_1_slice: &[BlockQ8_1],
    seq_len: usize,
    out_slice: &mut [f32],
    dst_row_map: Option<&[usize]>,
    weight_name: &str,
    num_threads: usize,
) -> Result<(), GeruError> {
    if let Some(m) = dst_row_map {
        validate_dst_row_map(m, seq_len, out_slice.len(), out_dim)?;
    }
    matmul_q8_1_only_inner(
        w_bytes,
        ggml_type,
        in_dim,
        out_dim,
        q8_1_slice,
        seq_len,
        out_slice,
        weight_name,
        num_threads,
        true,
        dst_row_map,
        "matmul_row_tiled_q8_1_residual_accum",
    )
}

#[allow(clippy::too_many_arguments)]
fn matmul_q8_1_only_inner(
    w_bytes: &[u8],
    ggml_type: GgmlType,
    in_dim: usize,
    out_dim: usize,
    q8_1_slice: &[BlockQ8_1],
    seq_len: usize,
    out_slice: &mut [f32],
    weight_name: &str,
    num_threads: usize,
    accumulate: bool,
    acc_map: Option<&[usize]>,
    fn_name: &str,
) -> Result<(), GeruError> {
    if in_dim == 0 || out_dim == 0 || seq_len == 0 {
        return Ok(());
    }
    if ggml_type != GgmlType::Q8_0 {
        return Err(GeruError::Custom(format!(
            "{} requires Q8_0 weights (got {:?})",
            fn_name, ggml_type
        )));
    }

    let row_bytes = ggml_type
        .checked_byte_size_for_elements(in_dim)
        .ok_or_else(|| GeruError::Custom(format!("{fn_name}: row_bytes overflow")))?;
    let total_expected_w = out_dim
        .checked_mul(row_bytes)
        .ok_or_else(|| GeruError::Custom(format!("{fn_name}: weight size overflow")))?;
    if w_bytes.len() < total_expected_w {
        return Err(GeruError::InvalidTensorBounds {
            name: weight_name.to_string(),
            offset: 0,
            size: total_expected_w as u64,
            file_size: w_bytes.len() as u64,
        });
    }

    let n_blocks_per_tok = in_dim.div_ceil(32);
    let needed = seq_len
        .checked_mul(n_blocks_per_tok)
        .ok_or_else(|| GeruError::Custom(format!("{fn_name}: q8_1 size overflow")))?;
    if q8_1_slice.len() < needed {
        return Err(GeruError::Custom(format!(
            "{}: q8_1 activations too short (have {} blocks, need {})",
            fn_name,
            q8_1_slice.len(),
            needed
        )));
    }
    let out_needed = seq_len
        .checked_mul(out_dim)
        .ok_or_else(|| GeruError::Custom(format!("{fn_name}: out_slice size overflow")))?;
    if acc_map.is_none() && out_slice.len() < out_needed {
        return Err(GeruError::DimensionMismatch {
            expected: vec![out_needed as u64],
            actual: vec![out_slice.len() as u64],
            context: format!("{} out_slice too small", fn_name),
        });
    }

    let out_buf = DisjointOutputBuffer {
        ptr: out_slice.as_mut_ptr(),
        len: out_slice.len(),
    };

    // The fp32 stub below is never indexed: every token row is covered by
    // `q8_1_slice` (see the remainder-token loop in `compute_gemm_tile`).
    matmul_row_tiled_dispatch(
        w_bytes,
        row_bytes,
        ggml_type,
        in_dim,
        out_dim,
        seq_len,
        seq_len / 4,
        &[],
        Some(q8_1_slice),
        None,
        out_buf,
        None,
        num_threads,
        accumulate,
        acc_map,
        None,
    )
}

/// Paired variant of [`matmul_row_tiled_q8_1_only`] -- W_down-style
/// GEMM consumed directly from the fused SwiGLU pair-layout activations
/// (`&[BlockQ8_1Pair]`, one 64-byte-aligned pair per `(token pair 2j/2j+1,
/// K-block)`; pair row p holds tokens (2p, 2p+1)). Requires the full
/// [`pair_q8_1_dispatch_eligible`] conditions; saturates/panics otherwise.
#[allow(clippy::too_many_arguments)]
pub fn matmul_row_tiled_q8_1_pairs(
    w_bytes: &[u8],
    ggml_type: GgmlType,
    in_dim: usize,
    out_dim: usize,
    x_pairs: &[BlockQ8_1Pair],
    seq_len: usize,
    out_slice: &mut [f32],
    bias: Option<&[f32]>,
    weight_name: &str,
    num_threads: usize,
) -> Result<(), GeruError> {
    matmul_row_tiled_q8_1_pairs_inner(
        w_bytes,
        ggml_type,
        in_dim,
        out_dim,
        x_pairs,
        seq_len,
        out_slice,
        weight_name,
        num_threads,
        false,
        None,
        "matmul_row_tiled_q8_1_pairs",
        bias,
    )
}

/// Fused W_down + in-place residual on pair-layout
/// activations (epilogue `+=`, scatter map aware; see
/// [`matmul_row_tiled_q8_1_residual_accum`] for the row-ownership invariant).
#[allow(clippy::too_many_arguments)]
pub fn matmul_row_tiled_q8_1_pairs_residual_accum(
    w_bytes: &[u8],
    ggml_type: GgmlType,
    in_dim: usize,
    out_dim: usize,
    x_pairs: &[BlockQ8_1Pair],
    seq_len: usize,
    out_slice: &mut [f32],
    dst_row_map: Option<&[usize]>,
    weight_name: &str,
    num_threads: usize,
) -> Result<(), GeruError> {
    if let Some(m) = dst_row_map {
        validate_dst_row_map(m, seq_len, out_slice.len(), out_dim)?;
    }
    matmul_row_tiled_q8_1_pairs_inner(
        w_bytes,
        ggml_type,
        in_dim,
        out_dim,
        x_pairs,
        seq_len,
        out_slice,
        weight_name,
        num_threads,
        true,
        dst_row_map,
        "matmul_row_tiled_q8_1_pairs_residual_accum",
        None,
    )
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
fn matmul_row_tiled_q8_1_pairs_inner(
    w_bytes: &[u8],
    ggml_type: GgmlType,
    in_dim: usize,
    out_dim: usize,
    x_pairs: &[BlockQ8_1Pair],
    seq_len: usize,
    out_slice: &mut [f32],
    weight_name: &str,
    num_threads: usize,
    accumulate: bool,
    acc_map: Option<&[usize]>,
    fn_name: &str,
    bias: Option<&[f32]>,
) -> Result<(), GeruError> {
    if in_dim == 0 || out_dim == 0 || seq_len == 0 {
        return Ok(());
    }
    if ggml_type != GgmlType::Q8_0 {
        return Err(GeruError::Custom(format!(
            "{} requires Q8_0 weights (got {:?})",
            fn_name, ggml_type
        )));
    }
    let padded_len = seq_len
        .div_ceil(8)
        .checked_mul(8)
        .ok_or_else(|| GeruError::Custom(format!("{fn_name}: padded_len overflow")))?;
    if !pair_q8_1_dispatch_eligible(padded_len, in_dim, out_dim) {
        return Err(GeruError::Custom(format!(
            "{}: pair-512 dispatch conditions violated (seq_len={seq_len}, in_dim={in_dim}, out_dim={out_dim})",
            fn_name
        )));
    }
    let row_bytes = ggml_type
        .checked_byte_size_for_elements(in_dim)
        .ok_or_else(|| GeruError::Custom(format!("{fn_name}: row_bytes overflow")))?;
    let total_expected_w = out_dim
        .checked_mul(row_bytes)
        .ok_or_else(|| GeruError::Custom(format!("{fn_name}: weight size overflow")))?;
    if w_bytes.len() < total_expected_w {
        return Err(GeruError::InvalidTensorBounds {
            name: weight_name.to_string(),
            offset: 0,
            size: total_expected_w as u64,
            file_size: w_bytes.len() as u64,
        });
    }

    // Zero-padded pair dispatch (kernel-exploration 2026-11-01): non-8-multiple
    // sequences reach the ZMM ukernel by padding the token count to the next
    // full 8-token group; the pair rows for tokens >= seq_len are all-zero and
    // the ukernel's store epilogue skips them (real_len threading below), so
    // the caller's fp32 output stays exactly `seq_len * out_dim` long.
    let n_blocks_per_tok = in_dim.div_ceil(32);
    let needed = (padded_len / 2)
        .checked_mul(n_blocks_per_tok)
        .ok_or_else(|| GeruError::Custom(format!("{fn_name}: pair buffer size overflow")))?;
    if x_pairs.len() < needed {
        return Err(GeruError::Custom(format!(
            "{}: pair activations too short (have {} pairs, need {needed})",
            fn_name,
            x_pairs.len()
        )));
    }
    let out_needed = seq_len
        .checked_mul(out_dim)
        .ok_or_else(|| GeruError::Custom(format!("{fn_name}: out_slice size overflow")))?;
    if acc_map.is_none() && out_slice.len() < out_needed {
        return Err(GeruError::DimensionMismatch {
            expected: vec![out_needed as u64],
            actual: vec![out_slice.len() as u64],
            context: format!("{fn_name}: out_slice too small"),
        });
    }
    if let Some(b) = bias {
        if b.len() < out_dim {
            return Err(GeruError::DimensionMismatch {
                expected: vec![out_dim as u64],
                actual: vec![b.len() as u64],
                context: format!("{fn_name}: bias too small"),
            });
        }
    }
    if let Some(m) = acc_map {
        validate_dst_row_map(m, seq_len, out_slice.len(), out_dim)?;
    }
    if out_slice.len() < seq_len * out_dim {
        return Err(GeruError::DimensionMismatch {
            expected: vec![(seq_len * out_dim) as u64],
            actual: vec![out_slice.len() as u64],
            context: format!("{} out_slice too small", fn_name),
        });
    }

    let out_buf = DisjointOutputBuffer {
        ptr: out_slice.as_mut_ptr(),
        len: out_slice.len(),
    };

    matmul_row_tiled_dispatch(
        w_bytes,
        row_bytes,
        ggml_type,
        in_dim,
        out_dim,
        padded_len,
        padded_len / 4,
        &[],
        None,
        Some(x_pairs),
        out_buf,
        bias,
        num_threads,
        accumulate,
        acc_map,
        Some(seq_len),
    )
}

// Rowq8 public entry points -- env-gated by the engine (GERU_ROWQ8=1)

#[inline]
pub(super) fn vec_dot_rowq8_panel_q8_1_4r_1t_scalar(
    panel_tetrad: &[u8],
    scales_4: &[f32],
    q_tok: &[BlockQ8_1],
    n_blocks: usize,
) -> [f32; 4] {
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;
    for b in 0..n_blocks {
        let q_blk = &q_tok[b];
        let dx = q_blk.d;
        let p_blk = &panel_tetrad[b * ROWQ8_PANEL_LANE_STEP_BYTES..(b + 1) * ROWQ8_PANEL_LANE_STEP_BYTES];
        let mut s0 = 0i32;
        let mut s1 = 0i32;
        let mut s2 = 0i32;
        let mut s3 = 0i32;
        for k in 0..32 {
            let xq = q_blk.qs[k] as i32;
            s0 += (p_blk[k] as i32 - 128) * xq;
            s1 += (p_blk[32 + k] as i32 - 128) * xq;
            s2 += (p_blk[64 + k] as i32 - 128) * xq;
            s3 += (p_blk[96 + k] as i32 - 128) * xq;
        }
        sum0 += dx * (s0 as f32);
        sum1 += dx * (s1 as f32);
        sum2 += dx * (s2 as f32);
        sum3 += dx * (s3 as f32);
    }
    [
        sum0 * scales_4[0],
        sum1 * scales_4[1],
        sum2 * scales_4[2],
        sum3 * scales_4[3],
    ]
}

#[allow(dead_code)]
#[inline]
fn vec_dot_rowq8_panel_q8_1_4r_1t(
    panel_tetrad: &[u8],
    scales_4: &[f32],
    q_tok: &[BlockQ8_1],
    n_blocks: usize,
) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512vnni_vl() && has_fma() && has_f16c() {
            // SAFETY: CPU features verified above; slice bounds checked by caller.
            return unsafe {
                vec_dot_rowq8_panel_q8_1_4r_1t_vnni512(panel_tetrad, scales_4, q_tok, n_blocks)
            };
        }
    }
    vec_dot_rowq8_panel_q8_1_4r_1t_scalar(panel_tetrad, scales_4, q_tok, n_blocks)
}

/// 4-row x 1-token Rowq8 tetrad-panel `BlockQ8_1` dot-product microkernel (AVX-512 VNNI).
///
/// # Safety
///
/// Caller guarantees AVX-512F/VNNI/BW/VL/FMA/F16C, `panel_tetrad.len() >= n_blocks * 128`, `scales_4.len() >= 4`, and `q_tok.len() >= n_blocks`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
pub(super) unsafe fn vec_dot_rowq8_panel_q8_1_4r_1t_vnni512(
    panel_tetrad: &[u8],
    scales_4: &[f32],
    q_tok: &[BlockQ8_1],
    n_blocks: usize,
) -> [f32; 4] {
    // SAFETY: Caller guarantees `q_tok` and `panel_tetrad` contain `n_blocks` blocks and `scales_4.len() >= 4`.
    unsafe {
    let mut acc01 = _mm512_setzero_ps();
    let mut acc23 = _mm512_setzero_ps();
    let v_zero = _mm512_setzero_si512();
    let v80 = _mm512_set1_epi8(0x80u8 as i8);
    let p_base = panel_tetrad.as_ptr();

    for b in 0..n_blocks {
        let q_blk = q_tok.get_unchecked(b);
        let dx = _mm512_set1_ps(q_blk.d);
        let x_256 = _mm256_loadu_si256(q_blk.qs.as_ptr() as *const __m256i);
        let x_512 = _mm512_broadcast_i64x4(x_256);
        let nc = _mm512_sub_epi32(v_zero, _mm512_dpbusd_epi32(v_zero, v80, x_512));

        let p_blk = p_base.add(b * ROWQ8_PANEL_LANE_STEP_BYTES);
        let w0 = _mm256_loadu_si256(p_blk as *const __m256i);
        let w1 = _mm256_loadu_si256(p_blk.add(32) as *const __m256i);
        let w2 = _mm256_loadu_si256(p_blk.add(64) as *const __m256i);
        let w3 = _mm256_loadu_si256(p_blk.add(96) as *const __m256i);

        let w01 = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
        let w23 = _mm512_inserti64x4(_mm512_castsi256_si512(w2), w3, 1);

        let d01 = _mm512_dpbusd_epi32(nc, w01, x_512);
        let d23 = _mm512_dpbusd_epi32(nc, w23, x_512);

        acc01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d01), dx, acc01);
        acc23 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d23), dx, acc23);
    }

    let s0 = hsum256_ps(_mm512_castps512_ps256(acc01)) * scales_4[0];
    let s1 = hsum256_ps(extract_f32x8_hi(acc01)) * scales_4[1];
    let s2 = hsum256_ps(_mm512_castps512_ps256(acc23)) * scales_4[2];
    let s3 = hsum256_ps(extract_f32x8_hi(acc23)) * scales_4[3];
    [s0, s1, s2, s3]
}}

#[inline]
pub(super) fn vec_dot_blockq8_panel_q8_1_4r_1t_scalar(
    panel_tetrad: &[u8],
    scales_tetrad: &[u8],
    q_tok: &[BlockQ8_1],
    n_blocks: usize,
) -> [f32; 4] {
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;
    for b in 0..n_blocks {
        let q_blk = &q_tok[b];
        let dx = q_blk.d;
        let p_blk = &panel_tetrad[b * ROWQ8_PANEL_LANE_STEP_BYTES..(b + 1) * ROWQ8_PANEL_LANE_STEP_BYTES];
        let s_blk = &scales_tetrad[b * BLOCKQ8_SCALES_STEP_BYTES..(b + 1) * BLOCKQ8_SCALES_STEP_BYTES];
        let dw0 = f16_to_f32(u16::from_le_bytes([s_blk[0], s_blk[1]]));
        let dw1 = f16_to_f32(u16::from_le_bytes([s_blk[2], s_blk[3]]));
        let dw2 = f16_to_f32(u16::from_le_bytes([s_blk[4], s_blk[5]]));
        let dw3 = f16_to_f32(u16::from_le_bytes([s_blk[6], s_blk[7]]));
        let mut s0 = 0i32;
        let mut s1 = 0i32;
        let mut s2 = 0i32;
        let mut s3 = 0i32;
        for k in 0..32 {
            let xq = q_blk.qs[k] as i32;
            s0 += (p_blk[k] as i32 - 128) * xq;
            s1 += (p_blk[32 + k] as i32 - 128) * xq;
            s2 += (p_blk[64 + k] as i32 - 128) * xq;
            s3 += (p_blk[96 + k] as i32 - 128) * xq;
        }
        sum0 += (dw0 * dx) * (s0 as f32);
        sum1 += (dw1 * dx) * (s1 as f32);
        sum2 += (dw2 * dx) * (s2 as f32);
        sum3 += (dw3 * dx) * (s3 as f32);
    }
    [sum0, sum1, sum2, sum3]
}

#[inline]
pub fn vec_dot_blockq8_panel_q8_1_4r_1t(
    panel_tetrad: &[u8],
    scales_tetrad: &[u8],
    q_tok: &[BlockQ8_1],
    n_blocks: usize,
) -> [f32; 4] {
    if n_blocks == 0 {
        return [0.0; 4];
    }
    let panel_needed = n_blocks
        .checked_mul(ROWQ8_PANEL_LANE_STEP_BYTES)
        .expect("vec_dot_blockq8_panel_q8_1_4r_1t panel length overflow");
    let scales_needed = n_blocks
        .checked_mul(BLOCKQ8_SCALES_STEP_BYTES)
        .expect("vec_dot_blockq8_panel_q8_1_4r_1t scales length overflow");
    assert!(
        panel_tetrad.len() >= panel_needed,
        "panel_tetrad too short: {} < {}",
        panel_tetrad.len(),
        panel_needed
    );
    assert!(
        scales_tetrad.len() >= scales_needed,
        "scales_tetrad too short: {} < {}",
        scales_tetrad.len(),
        scales_needed
    );
    assert!(
        q_tok.len() >= n_blocks,
        "q_tok too short: {} < {}",
        q_tok.len(),
        n_blocks
    );
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512vnni_vl() && has_fma() && has_f16c() {
            // SAFETY: CPU features verified above; slice bounds verified at runtime above.
            return unsafe {
                vec_dot_blockq8_panel_q8_1_4r_1t_vnni512(
                    panel_tetrad,
                    scales_tetrad,
                    q_tok,
                    n_blocks,
                )
            };
        }
    }
    vec_dot_blockq8_panel_q8_1_4r_1t_scalar(panel_tetrad, scales_tetrad, q_tok, n_blocks)
}

/// AVX-512 VNNI vector-dot microkernel for `N=1` / sub-8-token `Blockq8` tetrad panels.
///
/// # Safety
///
/// Caller guarantees AVX-512F, AVX-512VNNI, AVX-512BW, AVX-512VL, FMA, and F16C target features
/// are enabled, `panel_tetrad` has at least `n_blocks * 128` bytes, `scales_tetrad` has at
/// least `n_blocks * 8` bytes, and `q_tok` has at least `n_blocks` `BlockQ8_1` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw,avx512vl,fma,f16c")]
pub unsafe fn vec_dot_blockq8_panel_q8_1_4r_1t_vnni512(
    panel_tetrad: &[u8],
    scales_tetrad: &[u8],
    q_tok: &[BlockQ8_1],
    n_blocks: usize,
) -> [f32; 4] {
    // SAFETY: Caller guarantees AVX-512VNNI+BW+VL+FMA+F16C and `n_blocks` bounds on `panel_tetrad`, `scales_tetrad`, and `q_tok`.
    unsafe {
    let mut acc01 = _mm512_setzero_ps();
    let mut acc23 = _mm512_setzero_ps();
    let v_zero = _mm512_setzero_si512();
    let v80 = _mm512_set1_epi8(0x80u8 as i8);
    let p_base = panel_tetrad.as_ptr();
    let s_base = scales_tetrad.as_ptr();

    for b in 0..n_blocks {
        let q_blk = q_tok.get_unchecked(b);
        let dx_256 = _mm256_set1_ps(q_blk.d);
        let x_256 = _mm256_loadu_si256(q_blk.qs.as_ptr() as *const __m256i);
        let x_512 = _mm512_broadcast_i64x4(x_256);
        let nc = _mm512_sub_epi32(v_zero, _mm512_dpbusd_epi32(v_zero, v80, x_512));

        let dw_xmm = _mm_cvtph_ps(_mm_loadl_epi64(s_base.add(b * BLOCKQ8_SCALES_STEP_BYTES) as *const __m128i));
        let dw01 = _mm512_castsi512_ps(_mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_castps_si256(_mm256_mul_ps(_mm256_broadcastss_ps(dw_xmm), dx_256))),
            _mm256_castps_si256(_mm256_mul_ps(_mm256_broadcastss_ps(_mm_permute_ps(dw_xmm, 0x55)), dx_256)),
            1,
        ));
        let dw23 = _mm512_castsi512_ps(_mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_castps_si256(_mm256_mul_ps(_mm256_broadcastss_ps(_mm_permute_ps(dw_xmm, 0xAA)), dx_256))),
            _mm256_castps_si256(_mm256_mul_ps(_mm256_broadcastss_ps(_mm_permute_ps(dw_xmm, 0xFF)), dx_256)),
            1,
        ));

        let p_blk = p_base.add(b * ROWQ8_PANEL_LANE_STEP_BYTES);
        let w01 = _mm512_loadu_si512(p_blk as *const __m512i);
        let w23 = _mm512_loadu_si512(p_blk.add(64) as *const __m512i);

        let d01 = _mm512_dpbusd_epi32(nc, w01, x_512);
        let d23 = _mm512_dpbusd_epi32(nc, w23, x_512);

        acc01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d01), dw01, acc01);
        acc23 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d23), dw23, acc23);
    }

    let s0 = hsum256_ps(_mm512_castps512_ps256(acc01));
    let s1 = hsum256_ps(extract_f32x8_hi(acc01));
    let s2 = hsum256_ps(_mm512_castps512_ps256(acc23));
    let s3 = hsum256_ps(extract_f32x8_hi(acc23));
    [s0, s1, s2, s3]
}}

#[inline]
pub(super) fn vec_dot_blockq8_panel_f32_row_scalar(
    bq: &Blockq8PanelWeights,
    row: usize,
    x_tok: &[f32],
    in_dim: usize,
) -> f32 {
    let n_blocks = in_dim / 32;
    let tetrad = row / 4;
    let lane = row % 4;
    let panel = bq.panel_bytes();
    let scales = bq.scales_bytes();
    let mut sum = 0.0f32;
    for b in 0..n_blocks {
        let p_off = (tetrad * n_blocks + b) * ROWQ8_PANEL_LANE_STEP_BYTES + lane * ROWQ8_PANEL_REC_BYTES;
        let s_off = (tetrad * n_blocks + b) * BLOCKQ8_SCALES_STEP_BYTES + lane * 2;
        let dw = f16_to_f32(u16::from_le_bytes([scales[s_off], scales[s_off + 1]]));
        let mut blk_sum = 0.0f32;
        for k in 0..32 {
            let qw = (panel[p_off + k] as i32 - 128) as f32;
            blk_sum += qw * x_tok[b * 32 + k];
        }
        sum += dw * blk_sum;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn vec_dot_blockq8_panel_pair_row_scalar(
    bq: &Blockq8PanelWeights,
    row: usize,
    x_pair: &[BlockQ8_1Pair],
    in_dim: usize,
    tok: usize,
) -> f32 {
    let n_blocks = in_dim / 32;
    let tetrad = row / 4;
    let lane = row % 4;
    let panel = bq.panel_bytes();
    let scales = bq.scales_bytes();
    let mut acc = 0.0f32;
    for b in 0..n_blocks {
        let p_off = (tetrad * n_blocks + b) * ROWQ8_PANEL_LANE_STEP_BYTES + lane * ROWQ8_PANEL_REC_BYTES;
        let s_off = (tetrad * n_blocks + b) * BLOCKQ8_SCALES_STEP_BYTES + lane * 2;
        let dw = f16_to_f32(u16::from_le_bytes([scales[s_off], scales[s_off + 1]]));
        let blk = &x_pair[b];
        let dx = blk.dx_pair[tok * 8];
        let qs_base = tok * 32;
        let mut s = 0i64;
        for k in 0..32 {
            let qw = panel[p_off + k] as i32 - 128;
            let xq = blk.qs_pair[qs_base + k] as i32;
            s += (qw as i64) * (xq as i64);
        }
        acc += (s as f32) * dw * dx;
    }
    acc
}

/// Dedicated dispatch for the ROWQ8 pair path. Clone of
/// `matmul_row_tiled_dispatch`'s pair geometry (MC = 32 weight-row tiles,
/// 8-token group chunking inside the pairs tile driver, work-stealing on
/// multi-threaded sizes) calling `compute_gemm_tile_pairs` directly with
/// `rowq8 = Some(rq)`. Kept separate so the legacy 18 dispatch call sites
/// stay untouched.
#[allow(clippy::too_many_arguments)]
fn dispatch_rowq8_pairs(
    rq: &Rowq8PairWeights,
    w_bytes: &[u8],
    row_bytes: usize,
    in_dim: usize,
    out_dim: usize,
    padded_len: usize,
    real_len: usize,
    x_pairs: &[BlockQ8_1Pair],
    out_buf: DisjointOutputBuffer,
    bias: Option<&[f32]>,
    num_threads: usize,
    accumulate: bool,
    acc_map: Option<&[usize]>,
    corr: Option<&[f32]>,
) -> Result<(), GeruError> {
    let n_blocks_per_tok = in_dim / 32;

    const MC: usize = 32;
    let m_tiles = out_dim.div_ceil(MC);

    if num_threads <= 1 || out_dim < 64 {
        for tile_idx in 0..m_tiles {
            let start_row = tile_idx * MC;
            let end_row = (start_row + MC).min(out_dim);
            // SAFETY: single-threaded disjoint row slices.
            unsafe {
                compute_gemm_tile_pairs(
                    start_row,
                    end_row,
                    w_bytes,
                    row_bytes,
                    in_dim,
                    out_dim,
                    padded_len,
                    real_len,
                    n_blocks_per_tok,
                    x_pairs,
                    out_buf,
                    start_row,
                    bias,
                    accumulate,
                    acc_map,
                    Some(rq),
                    corr,
                    None,
                    None,
                )?;
            }
        }
        return Ok(());
    }

    // When `m_tiles < 64` and weights fit comfortably inside Zen 4's 16 MiB shared L3 (`<= 4 MiB`),
    // split `N` into `128`-token L2-resident waves (`256-768 KiB` activations < 1 MiB L2)
    // and dynamically steal `(wave_idx, tile_idx)` across one barrier (`4x` finer task granularity).
    let total_weight_bytes = out_dim.saturating_mul(in_dim);
    let wave_tokens = if acc_map.is_none()
        && m_tiles < 64
        && total_weight_bytes <= 4 * 1024 * 1024
        && padded_len >= 128
    {
        128
    } else {
        padded_len
    };
    let n_waves = padded_len.div_ceil(wave_tokens);
    let total_work = n_waves * m_tiles;

    let out_base_addr = out_buf.ptr as usize;
    let out_base_len = out_buf.len;
    let next_work = AtomicUsize::new(0);
    let err_slot = Mutex::new(None::<GeruError>);
    let num_threads = global_thread_pool().effective_worker_count(num_threads).min(MAX_STACK_TASKS);
    let mut tasks: [Option<_>; MAX_STACK_TASKS] = std::array::from_fn(|_| None);
    let mut task_count = 0usize;
    for _ in 0..num_threads {
        let next_work_ref = &next_work;
        let err_ref = &err_slot;
        tasks[task_count] = Some(move || {
            loop {
                let work_idx = next_work_ref.fetch_add(1, Ordering::Relaxed);
                if work_idx >= total_work {
                    break;
                }
                let wave_idx = work_idx / m_tiles;
                let tile_idx = work_idx % m_tiles;
                let tok_start = wave_idx * wave_tokens;
                if tok_start >= real_len {
                    continue;
                }
                let tok_chunk = (padded_len - tok_start).min(wave_tokens);
                let real_chunk = (real_len - tok_start).min(tok_chunk);
                let start_row = tile_idx * MC;
                let end_row = (start_row + MC).min(out_dim);
                let p_s = (tok_start / 2) * n_blocks_per_tok;
                let p_e = ((tok_start + tok_chunk) / 2) * n_blocks_per_tok;
                let wave_x_pairs = &x_pairs[p_s..p_e];
                let wave_corr = corr.map(|c| {
                    let cs = tok_start.min(c.len());
                    let ce = (tok_start + tok_chunk).min(c.len());
                    &c[cs..ce]
                });
                let wave_out_buf = DisjointOutputBuffer {
                    // SAFETY: `tok_start < real_len` keeps `tok_start * out_dim <= out_base_len` within the caller's output slice.
                    ptr: unsafe { (out_base_addr as *mut f32).add(tok_start * out_dim) },
                    len: out_base_len.saturating_sub(tok_start * out_dim),
                };
                // SAFETY: each `(wave_idx, tile_idx)` owns a disjoint `[tok_start..tok_start+real_chunk) x [start_row..end_row)` rectangle.
                let res = unsafe {
                    compute_gemm_tile_pairs(
                        start_row,
                        end_row,
                        w_bytes,
                        row_bytes,
                        in_dim,
                        out_dim,
                        tok_chunk,
                        real_chunk,
                        n_blocks_per_tok,
                        wave_x_pairs,
                        wave_out_buf,
                        start_row,
                        bias,
                        accumulate,
                        acc_map,
                        Some(rq),
                        wave_corr,
                        None,
                        None,
                    )
                };
                if let Err(e) = res {
                    *err_ref.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(e);
                    break;
                }
            }
        });
        task_count += 1;
    }
    global_thread_pool().execute_batch_scoped_slice(&mut tasks[..task_count])?;
    if let Some(err) = err_slot.into_inner().unwrap_or_else(|p| p.into_inner()) {
        return Err(err);
    }

    Ok(())
}

/// ROWQ8 pair GEMM: weights are a [`Rowq8PairWeights`] requant cache
/// (`rq.bytes` must be the `w_bytes` argument for provenance checking),
/// activations are pre-paired (`x_pairs`), zero-padded feed semantics
/// identical to [`matmul_row_tiled_q8_1_pairs`].
pub fn matmul_row_tiled_q8_1_pairs_rowq8(
    w_bytes: &[u8],
    rq: &Rowq8PairWeights,
    in_dim: usize,
    out_dim: usize,
    x_pairs: &[BlockQ8_1Pair],
    seq_len: usize,
    out_slice: &mut [f32],
    bias: Option<&[f32]>,
    weight_name: &str,
    num_threads: usize,
) -> Result<(), GeruError> {
    matmul_row_tiled_q8_1_pairs_rowq8_inner(
        w_bytes,
        rq,
        in_dim,
        out_dim,
        x_pairs,
        seq_len,
        out_slice,
        bias,
        weight_name,
        num_threads,
        false,
        None,
        None,
    )
}

/// Rowq8 pair GEMM accepting precomputed per-token zero-point `corr_in`.
#[allow(clippy::too_many_arguments)]
pub fn matmul_row_tiled_q8_1_pairs_rowq8_with_corr(
    w_bytes: &[u8],
    rq: &Rowq8PairWeights,
    in_dim: usize,
    out_dim: usize,
    x_pairs: &[BlockQ8_1Pair],
    corr_in: Option<&[f32]>,
    seq_len: usize,
    out_slice: &mut [f32],
    bias: Option<&[f32]>,
    weight_name: &str,
    num_threads: usize,
) -> Result<(), GeruError> {
    matmul_row_tiled_q8_1_pairs_rowq8_inner(
        w_bytes,
        rq,
        in_dim,
        out_dim,
        x_pairs,
        seq_len,
        out_slice,
        bias,
        weight_name,
        num_threads,
        false,
        None,
        corr_in,
    )
}

/// ROWQ8 + in-place residual accumulate variant (fused W_down epilogue),
/// mirroring [`matmul_row_tiled_q8_1_pairs_residual_accum`].
pub fn matmul_row_tiled_q8_1_pairs_rowq8_residual_accum(
    w_bytes: &[u8],
    rq: &Rowq8PairWeights,
    in_dim: usize,
    out_dim: usize,
    x_pairs: &[BlockQ8_1Pair],
    seq_len: usize,
    out_slice: &mut [f32],
    bias: Option<&[f32]>,
    dst_row_map: Option<&[usize]>,
    weight_name: &str,
    num_threads: usize,
) -> Result<(), GeruError> {
    if let Some(m) = dst_row_map {
        validate_dst_row_map(m, seq_len, out_slice.len(), out_dim)?;
    }
    matmul_row_tiled_q8_1_pairs_rowq8_inner(
        w_bytes,
        rq,
        in_dim,
        out_dim,
        x_pairs,
        seq_len,
        out_slice,
        bias,
        weight_name,
        num_threads,
        true,
        dst_row_map,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn matmul_row_tiled_q8_1_pairs_rowq8_inner(
    w_bytes: &[u8],
    rq: &Rowq8PairWeights,
    in_dim: usize,
    out_dim: usize,
    x_pairs: &[BlockQ8_1Pair],
    seq_len: usize,
    out_slice: &mut [f32],
    bias: Option<&[f32]>,
    weight_name: &str,
    num_threads: usize,
    accumulate: bool,
    acc_map: Option<&[usize]>,
    corr_in: Option<&[f32]>,
) -> Result<(), GeruError> {
    if in_dim == 0 || out_dim == 0 || seq_len == 0 {
        return Ok(());
    }
    let row_bytes = validate_rowq8_weights(rq, in_dim, out_dim, weight_name)?;
    if rq.tetrad_panel.is_none() && w_bytes.as_ptr() != rq.bytes.as_slice().as_ptr() {
        return Err(GeruError::Custom(format!(
            "{weight_name}: ROWQ8 GEMM called with a non-requantized weight slice"
        )));
    }
    let padded_len = seq_len
        .div_ceil(8)
        .checked_mul(8)
        .ok_or_else(|| GeruError::Custom(format!("{weight_name}: padded_len overflow")))?;
    if !pair_q8_1_dispatch_eligible(padded_len, in_dim, out_dim) {
        return Err(GeruError::Custom(format!(
            "{weight_name}: pair-512 dispatch conditions violated (seq_len={seq_len}, in_dim={in_dim}, out_dim={out_dim})"
        )));
    }
    let n_blocks_per_tok = in_dim.div_ceil(32);
    let needed = (padded_len / 2)
        .checked_mul(n_blocks_per_tok)
        .ok_or_else(|| GeruError::Custom(format!("{weight_name}: pair activations overflow")))?;
    if x_pairs.len() < needed {
        return Err(GeruError::Custom(format!(
            "{weight_name}: pair activations too short (have {}, need {needed})",
            x_pairs.len()
        )));
    }
    if let Some(m) = acc_map {
        validate_dst_row_map(m, seq_len, out_slice.len(), out_dim)?;
    }
    let out_needed = seq_len
        .checked_mul(out_dim)
        .ok_or_else(|| GeruError::Custom(format!("{weight_name}: out_slice overflow")))?;
    if acc_map.is_none() && out_slice.len() < out_needed {
        return Err(GeruError::DimensionMismatch {
            expected: vec![out_needed as u64],
            actual: vec![out_slice.len() as u64],
            context: format!("{weight_name}: ROWQ8 out_slice too small"),
        });
    }
    if let Some(b) = bias {
        if b.len() < out_dim {
            return Err(GeruError::DimensionMismatch {
                expected: vec![out_dim as u64],
                actual: vec![b.len() as u64],
                context: format!("{weight_name}: ROWQ8 bias too small"),
            });
        }
    }

    let out_buf = DisjointOutputBuffer {
        ptr: out_slice.as_mut_ptr(),
        len: out_slice.len(),
    };

    if let Some(c_pre) = corr_in {
        if c_pre.len() >= padded_len {
            return dispatch_rowq8_pairs(
                rq,
                w_bytes,
                row_bytes,
                in_dim,
                out_dim,
                padded_len,
                seq_len,
                x_pairs,
                out_buf,
                bias,
                num_threads,
                accumulate,
                acc_map,
                Some(&c_pre[..padded_len]),
            );
        }
    }

    // Pre-compute zero-point corrections ONCE across all 8-token groups
    // instead of recomputing them across all weight tiles.
    // Parallelize over 8-token groups when activation volume is large (`W_down`).
    let n_groups = padded_len / 8;
    let mut corr_stack = [0.0f32; 512];
    let mut corr_heap = Vec::new();
    let corr: &mut [f32] = if padded_len <= corr_stack.len() {
        &mut corr_stack[..padded_len]
    } else {
        corr_heap.resize(padded_len, 0.0);
        &mut corr_heap
    };
    let workers = if num_threads > 1 && n_groups >= 16 && n_groups * n_blocks_per_tok >= 2048 {
        global_thread_pool()
            .effective_worker_count(num_threads)
            .min(MAX_STACK_TASKS)
            .min(n_groups)
    } else {
        1
    };
    #[cfg(target_arch = "x86_64")]
    let has_vnni512 = has_avx512vnni_vl();
    #[cfg(not(target_arch = "x86_64"))]
    let has_vnni512 = false;
    if workers <= 1 {
        for g in 0..n_groups {
            let p_off = (g * 4) * n_blocks_per_tok;
            let c8 = compute_pair_corr_8t_with_isa(
                &x_pairs[p_off..p_off + n_blocks_per_tok],
                &x_pairs[p_off + n_blocks_per_tok..p_off + 2 * n_blocks_per_tok],
                &x_pairs[p_off + 2 * n_blocks_per_tok..p_off + 3 * n_blocks_per_tok],
                &x_pairs[p_off + 3 * n_blocks_per_tok..p_off + 4 * n_blocks_per_tok],
                has_vnni512,
            );
            corr[g * 8..(g + 1) * 8].copy_from_slice(&c8);
        }
    } else {
        let group_chunk = if n_groups >= 16 { 2 } else { 1 };
        let next_group = AtomicUsize::new(0);
        let corr_base = corr.as_mut_ptr() as usize;
        let mut tasks: [Option<_>; MAX_STACK_TASKS] = std::array::from_fn(|_| None);
        for slot in tasks.iter_mut().take(workers) {
            let next_group_ref = &next_group;
            *slot = Some(move || {
                let cp = corr_base as *mut f32;
                loop {
                    let g_start = next_group_ref.fetch_add(group_chunk, Ordering::Relaxed);
                    if g_start >= n_groups {
                        break;
                    }
                    let g_end = (g_start + group_chunk).min(n_groups);
                    for g in g_start..g_end {
                        let p_off = (g * 4) * n_blocks_per_tok;
                        let c8 = compute_pair_corr_8t_with_isa(
                            &x_pairs[p_off..p_off + n_blocks_per_tok],
                            &x_pairs[p_off + n_blocks_per_tok..p_off + 2 * n_blocks_per_tok],
                            &x_pairs[p_off + 2 * n_blocks_per_tok..p_off + 3 * n_blocks_per_tok],
                            &x_pairs[p_off + 3 * n_blocks_per_tok..p_off + 4 * n_blocks_per_tok],
                            has_vnni512,
                        );
                        // SAFETY: disjoint `[g * 8 .. (g + 1) * 8)` per atomic fetch_add.
                        unsafe {
                            std::ptr::copy_nonoverlapping(c8.as_ptr(), cp.add(g * 8), 8);
                        }
                    }
                }
            });
        }
        global_thread_pool().execute_batch_scoped_slice(&mut tasks[..workers])?;
    }

    dispatch_rowq8_pairs(
        rq,
        w_bytes,
        row_bytes,
        in_dim,
        out_dim,
        padded_len,
        seq_len,
        x_pairs,
        out_buf,
        bias,
        num_threads,
        accumulate,
        acc_map,
        Some(corr),
    )
}

/// Token-major `BlockQ8_1` GEMM against a `Rowq8PairWeights` tetrad panel
/// (used for `seq_len < 8`, including `seq_len = 1` on the sliced final layer `L - 1`).
#[allow(clippy::too_many_arguments)]
pub fn matmul_row_tiled_q8_1_rowq8(
    rq: &Rowq8PairWeights,
    in_dim: usize,
    out_dim: usize,
    q8_1_slice: &[BlockQ8_1],
    seq_len: usize,
    out_slice: &mut [f32],
    bias: Option<&[f32]>,
    accumulate: bool,
    dst_row_map: Option<&[usize]>,
    num_threads: usize,
) -> Result<(), GeruError> {
    if in_dim == 0 || out_dim == 0 || seq_len == 0 {
        return Ok(());
    }
    let row_bytes = validate_rowq8_weights(rq, in_dim, out_dim, "matmul_row_tiled_q8_1_rowq8")?;
    let q_needed = seq_len
        .checked_mul(in_dim.div_ceil(32))
        .ok_or_else(|| GeruError::Custom("matmul_row_tiled_q8_1_rowq8 q8_1 overflow".into()))?;
    if q8_1_slice.len() < q_needed {
        return Err(GeruError::DimensionMismatch {
            expected: vec![q_needed as u64],
            actual: vec![q8_1_slice.len() as u64],
            context: "matmul_row_tiled_q8_1_rowq8 q8_1_slice too small".to_string(),
        });
    }
    if let Some(m) = dst_row_map {
        validate_dst_row_map(m, seq_len, out_slice.len(), out_dim)?;
    } else {
        let out_needed = seq_len
            .checked_mul(out_dim)
            .ok_or_else(|| GeruError::Custom("matmul_row_tiled_q8_1_rowq8 out overflow".into()))?;
        if out_slice.len() < out_needed {
            return Err(GeruError::DimensionMismatch {
                expected: vec![out_needed as u64],
                actual: vec![out_slice.len() as u64],
                context: "matmul_row_tiled_q8_1_rowq8 out_slice too small".to_string(),
            });
        }
    }
    if let Some(b) = bias {
        if b.len() < out_dim {
            return Err(GeruError::DimensionMismatch {
                expected: vec![out_dim as u64],
                actual: vec![b.len() as u64],
                context: "matmul_row_tiled_q8_1_rowq8 bias too small".to_string(),
            });
        }
    }
    let out_buf = DisjointOutputBuffer {
        ptr: out_slice.as_mut_ptr(),
        len: out_slice.len(),
    };
    const MC: usize = 32;
    if num_threads <= 1 || out_dim < 64 {
        for r_base in (0..out_dim).step_by(MC) {
            let r_end = (r_base + MC).min(out_dim);
            compute_gemm_tile(
                r_base,
                r_end,
                rq.payload_bytes(),
                row_bytes,
                GgmlType::Q8_0,
                in_dim,
                out_dim,
                seq_len,
                seq_len / 4,
                &[],
                Some(q8_1_slice),
                None,
                out_buf,
                r_base,
                bias,
                accumulate,
                dst_row_map,
                None,
                Some(rq),
                None,
            )?;
        }
        return Ok(());
    }

    let total_tiles = out_dim.div_ceil(MC);
    let next_tile = AtomicUsize::new(0);
    let err_slot = Mutex::new(None);
    let num_threads = global_thread_pool().effective_worker_count(num_threads).min(MAX_STACK_TASKS);
    let mut tasks: [Option<_>; MAX_STACK_TASKS] = std::array::from_fn(|_| None);
    let mut task_count = 0usize;

    for _ in 0..num_threads {
        let next_tile_ref = &next_tile;
        let err_ref = &err_slot;
        tasks[task_count] = Some(move || {
            loop {
                let tile_idx = next_tile_ref.fetch_add(1, Ordering::Relaxed);
                if tile_idx >= total_tiles {
                    break;
                }
                let start_row = tile_idx * MC;
                let end_row = (start_row + MC).min(out_dim);
                if let Err(e) = compute_gemm_tile(
                    start_row,
                    end_row,
                    rq.payload_bytes(),
                    row_bytes,
                    GgmlType::Q8_0,
                    in_dim,
                    out_dim,
                    seq_len,
                    seq_len / 4,
                    &[],
                    Some(q8_1_slice),
                    None,
                    out_buf,
                    start_row,
                    bias,
                    accumulate,
                    dst_row_map,
                    None,
                    Some(rq),
                    None,
                ) {
                    *err_ref.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(e);
                    break;
                }
            }
        });
        task_count += 1;
    }

    global_thread_pool().execute_batch_scoped_slice(&mut tasks[..task_count])?;
    if let Some(err) = err_slot.into_inner().unwrap_or_else(|p| p.into_inner()) {
        return Err(err);
    }
    Ok(())
}

/// `Blockq8PanelWeights` pair GEMM: dispatches `compute_gemm_tile_ext`
/// with precomputed per-block activation zero-point sums.
#[allow(clippy::too_many_arguments)]
pub fn matmul_row_tiled_q8_1_pairs_blockq8(
    bq: &Blockq8PanelWeights,
    in_dim: usize,
    out_dim: usize,
    x_pairs: &[BlockQ8_1Pair],
    seq_len: usize,
    out_slice: &mut [f32],
    bias: Option<&[f32]>,
    weight_name: &str,
    num_threads: usize,
) -> Result<(), GeruError> {
    if in_dim == 0 || out_dim == 0 || seq_len == 0 {
        return Ok(());
    }
    let row_bytes = validate_blockq8_weights(bq, in_dim, out_dim, weight_name)?;
    let padded_len = seq_len
        .div_ceil(8)
        .checked_mul(8)
        .ok_or_else(|| GeruError::Custom(format!("{weight_name}: padded_len overflow")))?;
    if !pair_q8_1_dispatch_eligible(padded_len, in_dim, out_dim) {
        return Err(GeruError::Custom(format!(
            "{weight_name}: pair-512 dispatch conditions violated (seq_len={seq_len}, in_dim={in_dim}, out_dim={out_dim})"
        )));
    }
    let n_blocks_per_tok = in_dim.div_ceil(32);
    let needed = (padded_len / 2)
        .checked_mul(n_blocks_per_tok)
        .ok_or_else(|| GeruError::Custom(format!("{weight_name}: pair activations overflow")))?;
    if x_pairs.len() < needed {
        return Err(GeruError::Custom(format!(
            "{weight_name}: pair activations too short (have {}, need {needed})",
            x_pairs.len()
        )));
    }
    let out_needed = seq_len
        .checked_mul(out_dim)
        .ok_or_else(|| GeruError::Custom(format!("{weight_name}: BLOCKQ8 out_slice overflow")))?;
    if out_slice.len() < out_needed {
        return Err(GeruError::DimensionMismatch {
            expected: vec![out_needed as u64],
            actual: vec![out_slice.len() as u64],
            context: format!("{weight_name}: BLOCKQ8 out_slice too small"),
        });
    }
    if let Some(b) = bias {
        if b.len() < out_dim {
            return Err(GeruError::DimensionMismatch {
                expected: vec![out_dim as u64],
                actual: vec![b.len() as u64],
                context: format!("{weight_name}: BLOCKQ8 bias too small"),
            });
        }
    }
    let out_buf = DisjointOutputBuffer {
        ptr: out_slice.as_mut_ptr(),
        len: out_slice.len(),
    };
    let n_groups = padded_len / 8;
    let mut bcorr = vec![0.0f32; n_groups * n_blocks_per_tok * 8];
    #[cfg(target_arch = "x86_64")]
    let has_vnni512 = has_avx512vnni_vl();
    #[cfg(not(target_arch = "x86_64"))]
    let has_vnni512 = false;
    for g in 0..n_groups {
        let p_off = (g * 4) * n_blocks_per_tok;
        compute_block_corr_8t_with_isa(
            &x_pairs[p_off..p_off + n_blocks_per_tok],
            &x_pairs[p_off + n_blocks_per_tok..p_off + 2 * n_blocks_per_tok],
            &x_pairs[p_off + 2 * n_blocks_per_tok..p_off + 3 * n_blocks_per_tok],
            &x_pairs[p_off + 3 * n_blocks_per_tok..p_off + 4 * n_blocks_per_tok],
            &mut bcorr[g * n_blocks_per_tok * 8..(g + 1) * n_blocks_per_tok * 8],
            has_vnni512,
        );
    }

    const MC: usize = 32;
    let total_tiles = out_dim.div_ceil(MC);
    if num_threads <= 1 || out_dim < 64 {
        for tile_idx in 0..total_tiles {
            let start_row = tile_idx * MC;
            let end_row = (start_row + MC).min(out_dim);
            compute_gemm_tile_ext(
                start_row,
                end_row,
                &[],
                row_bytes,
                GgmlType::Q8_0,
                in_dim,
                out_dim,
                padded_len,
                padded_len / 4,
                &[],
                None,
                Some(x_pairs),
                out_buf,
                start_row,
                bias,
                false,
                None,
                Some(seq_len),
                None,
                None,
                Some(bq),
                Some(&bcorr),
            )?;
        }
        return Ok(());
    }

    let next_tile = AtomicUsize::new(0);
    let err_slot = Mutex::new(None::<GeruError>);
    let num_threads = global_thread_pool().effective_worker_count(num_threads).min(MAX_STACK_TASKS);
    let mut tasks: [Option<_>; MAX_STACK_TASKS] = std::array::from_fn(|_| None);
    let mut task_count = 0usize;
    let bcorr_ref = bcorr.as_slice();
    for _ in 0..num_threads {
        let next_tile_ref = &next_tile;
        let err_ref = &err_slot;
        tasks[task_count] = Some(move || {
            loop {
                let tile_idx = next_tile_ref.fetch_add(1, Ordering::Relaxed);
                if tile_idx >= total_tiles {
                    break;
                }
                let start_row = tile_idx * MC;
                let end_row = (start_row + MC).min(out_dim);
                if let Err(e) = compute_gemm_tile_ext(
                    start_row,
                    end_row,
                    &[],
                    row_bytes,
                    GgmlType::Q8_0,
                    in_dim,
                    out_dim,
                    padded_len,
                    padded_len / 4,
                    &[],
                    None,
                    Some(x_pairs),
                    out_buf,
                    start_row,
                    bias,
                    false,
                    None,
                    Some(seq_len),
                    None,
                    None,
                    Some(bq),
                    Some(bcorr_ref),
                ) {
                    *err_ref.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(e);
                    break;
                }
            }
        });
        task_count += 1;
    }
    global_thread_pool().execute_batch_scoped_slice(&mut tasks[..task_count])?;
    if let Some(err) = err_slot.into_inner().unwrap_or_else(|p| p.into_inner()) {
        return Err(err);
    }
    Ok(())
}

/// Token-major `BlockQ8_1` GEMM against a `Blockq8PanelWeights` tetrad panel (`seq_len < 8` / `N=1`).
#[allow(clippy::too_many_arguments)]
pub fn matmul_row_tiled_q8_1_blockq8(
    bq: &Blockq8PanelWeights,
    in_dim: usize,
    out_dim: usize,
    q8_1_slice: &[BlockQ8_1],
    seq_len: usize,
    out_slice: &mut [f32],
    bias: Option<&[f32]>,
    accumulate: bool,
    dst_row_map: Option<&[usize]>,
    num_threads: usize,
) -> Result<(), GeruError> {
    if in_dim == 0 || out_dim == 0 || seq_len == 0 {
        return Ok(());
    }
    let row_bytes = validate_blockq8_weights(bq, in_dim, out_dim, "matmul_row_tiled_q8_1_blockq8")?;
    let q_needed = seq_len
        .checked_mul(in_dim.div_ceil(32))
        .ok_or_else(|| GeruError::Custom("matmul_row_tiled_q8_1_blockq8 q8_1 overflow".into()))?;
    if q8_1_slice.len() < q_needed {
        return Err(GeruError::DimensionMismatch {
            expected: vec![q_needed as u64],
            actual: vec![q8_1_slice.len() as u64],
            context: "matmul_row_tiled_q8_1_blockq8 q8_1_slice too small".to_string(),
        });
    }
    if let Some(m) = dst_row_map {
        validate_dst_row_map(m, seq_len, out_slice.len(), out_dim)?;
    } else {
        let out_needed = seq_len
            .checked_mul(out_dim)
            .ok_or_else(|| GeruError::Custom("matmul_row_tiled_q8_1_blockq8 out overflow".into()))?;
        if out_slice.len() < out_needed {
            return Err(GeruError::DimensionMismatch {
                expected: vec![out_needed as u64],
                actual: vec![out_slice.len() as u64],
                context: "matmul_row_tiled_q8_1_blockq8 out_slice too small".to_string(),
            });
        }
    }
    if let Some(b) = bias {
        if b.len() < out_dim {
            return Err(GeruError::DimensionMismatch {
                expected: vec![out_dim as u64],
                actual: vec![b.len() as u64],
                context: "matmul_row_tiled_q8_1_blockq8 bias too small".to_string(),
            });
        }
    }
    let out_buf = DisjointOutputBuffer {
        ptr: out_slice.as_mut_ptr(),
        len: out_slice.len(),
    };
    const MC: usize = 32;
    if num_threads <= 1 || out_dim < 64 {
        for r_base in (0..out_dim).step_by(MC) {
            let r_end = (r_base + MC).min(out_dim);
            compute_gemm_tile_ext(
                r_base,
                r_end,
                &[],
                row_bytes,
                GgmlType::Q8_0,
                in_dim,
                out_dim,
                seq_len,
                seq_len / 4,
                &[],
                Some(q8_1_slice),
                None,
                out_buf,
                r_base,
                bias,
                accumulate,
                dst_row_map,
                None,
                None,
                None,
                Some(bq),
                None,
            )?;
        }
        return Ok(());
    }

    let total_tiles = out_dim.div_ceil(MC);
    let next_tile = AtomicUsize::new(0);
    let err_slot = Mutex::new(None);
    let num_threads = global_thread_pool().effective_worker_count(num_threads).min(MAX_STACK_TASKS);
    let mut tasks: [Option<_>; MAX_STACK_TASKS] = std::array::from_fn(|_| None);
    let mut task_count = 0usize;

    for _ in 0..num_threads {
        let next_tile_ref = &next_tile;
        let err_ref = &err_slot;
        tasks[task_count] = Some(move || {
            loop {
                let tile_idx = next_tile_ref.fetch_add(1, Ordering::Relaxed);
                if tile_idx >= total_tiles {
                    break;
                }
                let start_row = tile_idx * MC;
                let end_row = (start_row + MC).min(out_dim);
                if let Err(e) = compute_gemm_tile_ext(
                    start_row,
                    end_row,
                    &[],
                    row_bytes,
                    GgmlType::Q8_0,
                    in_dim,
                    out_dim,
                    seq_len,
                    seq_len / 4,
                    &[],
                    Some(q8_1_slice),
                    None,
                    out_buf,
                    start_row,
                    bias,
                    accumulate,
                    dst_row_map,
                    None,
                    None,
                    None,
                    Some(bq),
                    None,
                ) {
                    *err_ref.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(e);
                    break;
                }
            }
        });
        task_count += 1;
    }

    global_thread_pool().execute_batch_scoped_slice(&mut tasks[..task_count])?;
    if let Some(err) = err_slot.into_inner().unwrap_or_else(|p| p.into_inner()) {
        return Err(err);
    }
    Ok(())
}

pub fn matmul_row_tiled(
    w_bytes: &[u8],
    ggml_type: GgmlType,
    in_dim: usize,
    out_dim: usize,
    x_slice: &[f32],
    out_slice: &mut [f32],
    num_threads: usize,
) -> Result<(), GeruError> {
    matmul_row_tiled_with_q8_1(
        w_bytes,
        ggml_type,
        in_dim,
        out_dim,
        x_slice,
        None,
        out_slice,
        None,
        num_threads,
    )
}

fn matmul_row_tiled_dispatch(
    w_bytes: &[u8],
    row_bytes: usize,
    ggml_type: GgmlType,
    in_dim: usize,
    out_dim: usize,
    seq_len: usize,
    n_blocks_4: usize,
    x_slice: &[f32],
    q8_1_slice: Option<&[BlockQ8_1]>,
    // Pre-paired activations for the 512-bit ZMM ukernel (MR=4, NR=8).
    // When Some, `compute_gemm_tile` runs `compute_gemm_tile_pairs`; callers
    // that did NOT quantize into pair layout pass None (token-major 4r_4t).
    x_pairs: Option<&[BlockQ8_1Pair]>,
    out_buf: DisjointOutputBuffer,
    bias: Option<&[f32]>,
    num_threads: usize,
    // Forwarded to `compute_gemm_tile` -- `true` makes every
    // epilogue store a `+=` into the caller-preloaded residual buffer
    // (W_down + hidden in-place accumulation); must be `false` for plain GEMMs.
    accumulate: bool,
    // Activation row -> destination hidden row map for scatter accumulate
    // (batched / late-chunk pooling); None = identity.
    acc_map: Option<&[usize]>,
    // Zero-padded pair mode (kernel-exploration 2026-11-01): when Some, the
    // `seq_len` above is the token count AFTER zero-padding to a whole 8-token
    // group and this is the REAL row count the epilogue must store. None = the
    // legacy unpadded pair callers (seq_len % 8 == 0 required in
    // `compute_gemm_tile`'s pair branch).
    pair_real_len: Option<usize>,
) -> Result<(), GeruError> {
    // MC = 32 rows fits in Zen 4 L2 cache (87 KB), matching MR = 4 (8 row blocks per tile)
    // and maximizes register reuse of activation blocks across rows.
    const MC: usize = 32;

    if num_threads <= 1 || out_dim < 64 {
        // Single-threaded cache-blocked path
        for r_base in (0..out_dim).step_by(MC) {
            let r_end = (r_base + MC).min(out_dim);
            compute_gemm_tile(
                r_base,
                r_end,
                w_bytes,
                row_bytes,
                ggml_type,
                in_dim,
                out_dim,
                seq_len,
                n_blocks_4,
                x_slice,
                q8_1_slice,
                x_pairs,
                out_buf,
                r_base,
                bias,
                accumulate,
                acc_map,
                pair_real_len,
                None,
                None,
            )?;
        }
        return Ok(());
    }

    // Multi-threaded automatic work-stealing path for small token counts (seq_len < 64):
    // Threads dynamically grab 16-row tiles from atomic counter, eliminating straggler stalls on hybrid cores.
    let total_tiles = out_dim.div_ceil(MC);
    let next_tile = AtomicUsize::new(0);
    let err_slot = Mutex::new(None);
    // Align task count with the actual pool size.
    let num_threads = global_thread_pool().effective_worker_count(num_threads).min(MAX_STACK_TASKS);
    // Stack-backed task array (avoids per-call `Vec::with_capacity(num_threads)` allocation).
    let mut tasks: [Option<_>; MAX_STACK_TASKS] = std::array::from_fn(|_| None);
    let mut task_count = 0usize;

    for _ in 0..num_threads {
        let next_tile_ref = &next_tile;
        let err_ref = &err_slot;

        tasks[task_count] = Some(move || {
            loop {
                let tile_idx = next_tile_ref.fetch_add(1, Ordering::Relaxed);
                if tile_idx >= total_tiles {
                    break;
                }
                let start_row = tile_idx * MC;
                let end_row = (start_row + MC).min(out_dim);
                if let Err(e) = compute_gemm_tile(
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
                    q8_1_slice,
                    x_pairs,
                    out_buf,
                    start_row,
                    bias,
                    accumulate,
                    acc_map,
                    pair_real_len,
                    None,
                    None,
                ) {
                    *err_ref.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(e);
                    break;
                }
            }
        });
        task_count += 1;
    }

    global_thread_pool().execute_batch_scoped_slice(&mut tasks[..task_count])?;

    if let Some(err) = err_slot.into_inner().unwrap_or_else(|p| p.into_inner()) {
        return Err(err);
    }

    Ok(())
}
