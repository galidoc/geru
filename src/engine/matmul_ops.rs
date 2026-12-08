// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Quantized matmul, FFN SwiGLU, FWHT, and QKV projection dispatch helpers.

use crate::error::GeruError;
use crate::memory::LayerWeightGuard;
use crate::types::GgmlType;
use crate::types::TensorDesc;

use super::config::{FlopCounter, blockq8_for, rowq8_for, unified_for};

#[allow(clippy::too_many_arguments)]
pub(super) fn safe_matmul_with_q8_1(
    guard: &LayerWeightGuard,
    desc: &Option<TensorDesc>,
    in_dim: usize,
    out_dim: usize,
    x_slice: &[f32],
    q8_1_slice: Option<&[crate::kernels::BlockQ8_1]>,
    // Pair-layout activations (Some -> 512-bit ZMM pair ukernel).
    x_pairs: Option<&[crate::kernels::BlockQ8_1Pair]>,
    out_slice: &mut [f32],
    bias: Option<&[f32]>,
    unified_scratch: &mut crate::kernels::UnifiedActScratch,
    num_threads: usize,
) -> Result<(), GeruError> {
    safe_matmul_with_q8_1_and_corr(
        guard,
        desc,
        in_dim,
        out_dim,
        x_slice,
        q8_1_slice,
        x_pairs,
        None,
        out_slice,
        bias,
        unified_scratch,
        num_threads,
    )
}

#[allow(clippy::too_many_arguments)]
fn safe_matmul_with_q8_1_and_corr(
    guard: &LayerWeightGuard,
    desc: &Option<TensorDesc>,
    in_dim: usize,
    out_dim: usize,
    x_slice: &[f32],
    q8_1_slice: Option<&[crate::kernels::BlockQ8_1]>,
    x_pairs: Option<&[crate::kernels::BlockQ8_1Pair]>,
    corr_in: Option<&[f32]>,
    out_slice: &mut [f32],
    bias: Option<&[f32]>,
    unified_scratch: &mut crate::kernels::UnifiedActScratch,
    num_threads: usize,
) -> Result<(), GeruError> {
    if let Some(d) = desc {
        if let Some(uw) = unified_for(guard, d, in_dim, out_dim) {
            let n_rows = x_slice.len() / in_dim.max(1);
            return crate::kernels::matmul_unified_i8_from_f32(
                &uw,
                x_slice,
                n_rows,
                unified_scratch,
                out_slice,
                bias,
                false,
                None,
                num_threads,
            );
        }
        let has_q8 = d.ggml_type == GgmlType::Q8_0;
        let (pairs_v, q8_1_v): (Option<&[crate::kernels::BlockQ8_1Pair]>, Option<&[crate::kernels::BlockQ8_1]>) =
            if has_q8 {
                (x_pairs, q8_1_slice)
            } else {
                (None, None)
            };
        let rq_opt = if has_q8 {
            rowq8_for(guard, d, in_dim, out_dim, num_threads)?
        } else {
            None
        };
        let bq_opt = if has_q8 && rq_opt.is_none() {
            blockq8_for(guard, d, in_dim, out_dim)
        } else {
            None
        };
        if let Some(pairs) = pairs_v {
            // ROWQ8 dispatch: env-gated per-row requant view of the pair
            // ukernel; falls back to Blockq8 or legacy Q8_0 pair ukernel otherwise.
            if let Some(rq) = rq_opt {
                return crate::kernels::matmul_row_tiled_q8_1_pairs_rowq8_with_corr(
                    rq.bytes.as_slice(),
                    &rq,
                    in_dim,
                    out_dim,
                    pairs,
                    corr_in,
                    x_slice.len() / in_dim.max(1),
                    out_slice,
                    bias,
                    &d.name,
                    num_threads,
                );
            }
            if let Some(bq) = bq_opt {
                return crate::kernels::matmul_row_tiled_q8_1_pairs_blockq8(
                    &bq,
                    in_dim,
                    out_dim,
                    pairs,
                    x_slice.len() / in_dim.max(1),
                    out_slice,
                    bias,
                    &d.name,
                    num_threads,
                );
            }
            let bytes = guard.tensor_slice(d)?;
            let row_bytes = d.ggml_type.byte_size_for_elements(in_dim);
            let total_expected_w = out_dim.saturating_mul(row_bytes);
            if bytes.len() < total_expected_w {
                return Err(GeruError::InvalidTensorBounds {
                    name: d.name.clone(),
                    offset: d.abs_file_offset,
                    size: total_expected_w as u64,
                    file_size: guard.file_size(),
                });
            }
            return crate::kernels::matmul_row_tiled_q8_1_pairs(
                &bytes[..total_expected_w],
                d.ggml_type,
                in_dim,
                out_dim,
                pairs,
                x_slice.len() / in_dim.max(1),
                out_slice,
                bias,
                &d.name,
                num_threads,
            );
        }
        // Callers that hand an unfilled activation slice (`q8_1_slice = None`)
        // for a Q8_0-typed weight (the N=1-sliced final-token paths, and any Q8_0-presented
        // requant tensor) must NOT engage the kernels' retained thread-local
        // scratch -- the process-wide byte-exact leak audit counts its
        // once-per-thread capacity as a leak. Quantize into a transient heap
        // buffer instead (negligible on the N=1 cold paths this covers).
        if has_q8 && q8_1_v.is_none() {
            let seq_len = x_slice.len() / in_dim.max(1);
            let needed_blocks = seq_len * in_dim.div_ceil(32);
            let mut transient_q8_1 =
                vec![crate::kernels::BlockQ8_1::default(); needed_blocks];
            crate::kernels::quantize_matrix_q8_1(x_slice, in_dim, &mut transient_q8_1, num_threads)?;
            if let Some(rq) = rq_opt {
                return crate::kernels::matmul_row_tiled_q8_1_rowq8(
                    &rq,
                    in_dim,
                    out_dim,
                    &transient_q8_1,
                    seq_len,
                    out_slice,
                    bias,
                    false,
                    None,
                    num_threads,
                );
            }
            if let Some(bq) = bq_opt {
                return crate::kernels::matmul_row_tiled_q8_1_blockq8(
                    &bq,
                    in_dim,
                    out_dim,
                    &transient_q8_1,
                    seq_len,
                    out_slice,
                    bias,
                    false,
                    None,
                    num_threads,
                );
            }
            let bytes = guard.tensor_slice(d)?;
            let row_bytes = d.ggml_type.byte_size_for_elements(in_dim);
            let total_expected_w = out_dim.saturating_mul(row_bytes);
            if bytes.len() < total_expected_w {
                return Err(GeruError::InvalidTensorBounds {
                    name: d.name.clone(),
                    offset: d.abs_file_offset,
                    size: total_expected_w as u64,
                    file_size: guard.file_size(),
                });
            }
            return crate::kernels::matmul_row_tiled_with_q8_1(
                &bytes[..total_expected_w],
                GgmlType::Q8_0,
                in_dim,
                out_dim,
                x_slice,
                Some(&transient_q8_1),
                out_slice,
                bias,
                num_threads,
            );
        }
        if let (Some(rq), Some(q8_1)) = (rq_opt, q8_1_v) {
            return crate::kernels::matmul_row_tiled_q8_1_rowq8(
                &rq,
                in_dim,
                out_dim,
                q8_1,
                x_slice.len() / in_dim.max(1),
                out_slice,
                bias,
                false,
                None,
                num_threads,
            );
        }
        if let (Some(bq), Some(q8_1)) = (bq_opt, q8_1_v) {
            return crate::kernels::matmul_row_tiled_q8_1_blockq8(
                &bq,
                in_dim,
                out_dim,
                q8_1,
                x_slice.len() / in_dim.max(1),
                out_slice,
                bias,
                false,
                None,
                num_threads,
            );
        }
        let bytes = guard.tensor_slice(d)?;
        let row_bytes = d.ggml_type.byte_size_for_elements(in_dim);
        let total_expected_w = out_dim.saturating_mul(row_bytes);
        if bytes.len() < total_expected_w {
            return Err(GeruError::InvalidTensorBounds {
                name: d.name.clone(),
                offset: d.abs_file_offset,
                size: total_expected_w as u64,
                file_size: guard.file_size(),
            });
        }
        let eff_type = if has_q8 { GgmlType::Q8_0 } else { d.ggml_type };
        return crate::kernels::matmul_row_tiled_with_q8_1(
            &bytes[..total_expected_w],
            eff_type,
            in_dim,
            out_dim,
            x_slice,
            q8_1_v,
            out_slice,
            bias,
            num_threads,
        );
    }
    out_slice.fill(0.0);
    Ok(())
}

/// Quantize-once helper for sliced final-layer paths (N=1 graph slicing):
/// normalized activation is quantized ONCE into `q8_1_scratch` and reused for
/// both K and V, with optional K/V biases fused into the GEMM epilogue.
#[allow(clippy::too_many_arguments)]
pub(super) fn safe_matmul_kv_pair(
    guard: &LayerWeightGuard,
    layer: &crate::gguf::LayerBlock,
    d_model: usize,
    kv_dim: usize,
    seq_len: usize,
    normed: &[f32],
    k_out: &mut [f32],
    v_out: &mut [f32],
    k_bias: Option<&[f32]>,
    v_bias: Option<&[f32]>,
    q8_1_scratch: &mut Vec<crate::kernels::BlockQ8_1>,
    // Pair scratch Vec for the 512-bit ZMM qkv path (lazily resized
    // here; stays zero-capacity on non-eligible CPUs/sequences).
    q8_1_pair_scratch: &mut Vec<crate::kernels::BlockQ8_1Pair>,
    unified_scratch: &mut crate::kernels::UnifiedActScratch,
    num_threads: usize,
    pairs_pre_quantized: bool,
    _corr: Option<&[f32]>,
) -> Result<(), GeruError> {
    let is_q8_0 = layer
        .attn_k
        .as_ref()
        .map(|d| d.ggml_type == GgmlType::Q8_0)
        .unwrap_or(false);
    let q8_1_ref: Option<&[crate::kernels::BlockQ8_1]>;
    let x_pair_ref: Option<&[crate::kernels::BlockQ8_1Pair]>;
    let padded_len = seq_len.div_ceil(8) * 8;
    if pairs_pre_quantized {
        let n_pairs_total = (padded_len / 2) * d_model.div_ceil(32);
        x_pair_ref = Some(&q8_1_pair_scratch[..n_pairs_total]);
        q8_1_ref = None;
    } else if is_q8_0 && pair_zmm_q8_1_enabled(seq_len, d_model, kv_dim) {
        // Zero-padded pair dispatch: odd / non-8-multiple feeds quantize into
        // pair rows padded to the next 8-token group; the GEMM epilogue stores
        // only the real rows.
        let n_pairs_total = (padded_len / 2) * d_model.div_ceil(32);
        if q8_1_pair_scratch.len() < n_pairs_total {
            q8_1_pair_scratch.resize(n_pairs_total, crate::kernels::BlockQ8_1Pair::default());
        }
        let q8_1_pair_buf = &mut q8_1_pair_scratch[..n_pairs_total];
        crate::kernels::quantize_matrix_q8_1_pairs_padded(normed, d_model, q8_1_pair_buf, num_threads)?;
        x_pair_ref = Some(q8_1_pair_buf);
        q8_1_ref = None;
    } else if is_q8_0 {
        let n_blocks_per_row = d_model.div_ceil(32);
        let needed = seq_len * n_blocks_per_row;
        if q8_1_scratch.len() < needed {
            q8_1_scratch.resize(needed, crate::kernels::BlockQ8_1::default());
        }
        let q8_1_buf = &mut q8_1_scratch[..needed];
        crate::kernels::quantize_matrix_q8_1(normed, d_model, q8_1_buf, num_threads)?;
        x_pair_ref = None;
        q8_1_ref = Some(&*q8_1_buf);
    } else {
        x_pair_ref = None;
        q8_1_ref = None;
    }

    safe_matmul_with_q8_1(
        guard,
        &layer.attn_k,
        d_model,
        kv_dim,
        normed,
        q8_1_ref,
        x_pair_ref,
        k_out,
        k_bias,
        unified_scratch,
        num_threads,
    )?;
    safe_matmul_with_q8_1(
        guard,
        &layer.attn_v,
        d_model,
        kv_dim,
        normed,
        q8_1_ref,
        x_pair_ref,
        v_out,
        v_bias,
        unified_scratch,
        num_threads,
    )
}

/// Engine-side pair-dispatch gate: exact mirrored condition of
/// `kernels::pair_q8_1_dispatch_eligible` -- 8-token-padded sequences, whole
/// 32-float K-blocks, 4-multiple weight tiles and a strict
/// avx512f+avx512vnni+avx512bw+avx512vl+f16c+fma CPU. Never routes a CPU
/// lacking any of these features into the ZMM path.
#[inline]
pub(super) fn pair_zmm_q8_1_enabled(seq_len: usize, in_dim: usize, out_dim: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        crate::kernels::pair_q8_1_dispatch_eligible(seq_len, in_dim, out_dim)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (seq_len, in_dim, out_dim);
        false
    }
}

pub(super) fn safe_matmul(
    guard: &LayerWeightGuard,
    desc: &Option<TensorDesc>,
    in_dim: usize,
    out_dim: usize,
    x_slice: &[f32],
    q8_1_scratch: &mut [crate::kernels::BlockQ8_1],
    // Pair scratch Vec for the 512-bit ZMM pair ukernel (lazily
    // resized here; stays zero-capacity on non-eligible CPUs/sequences).
    q8_1_pair_scratch: &mut Vec<crate::kernels::BlockQ8_1Pair>,
    unified_scratch: &mut crate::kernels::UnifiedActScratch,
    out_slice: &mut [f32],
    num_threads: usize,
) -> Result<(), GeruError> {
    // Quantize the activations into the engine scratchpad's shared
    // `q8_1_scratch` region instead of a per-thread thread-local buffer.
    // Thread-safety: `quantize_matrix_q8_1` partitions rows across pool
    // workers, each writing a *disjoint* row-block range of `q8_1_scratch`,
    // the buffer is fully written before the GEMM dispatch reads it, and only one
    // matmul stage quantizes at a time (stages are separated by pool barriers --
    // no lock needed).
    let is_q8_0 = desc
        .as_ref()
        .map_or(false, |d| d.ggml_type == GgmlType::Q8_0);
    let rows = x_slice.len() / in_dim;
    if is_q8_0 && pair_zmm_q8_1_enabled(rows, in_dim, out_dim) {
        // Pair-layout dispatch: quantize straight into the pair layout and run
        // the 512-bit ZMM ukernel (lazy pair-scratch sizing, same single-writer
        // protocol as the token-major quantize above). Odd feeds pad to the next
        // whole 8-token group; epilogue stores are trimmed to the real rows inside
        // the tiled GEMM.
        let padded_len = rows.div_ceil(8) * 8;
        let n_pairs_total = (padded_len / 2) * in_dim.div_ceil(32);
        if q8_1_pair_scratch.len() < n_pairs_total {
            q8_1_pair_scratch.resize(n_pairs_total, crate::kernels::BlockQ8_1Pair::default());
        }
        let pair_buf = &mut q8_1_pair_scratch[..n_pairs_total];
        let mut corr_stack = [0.0f32; 512];
        let mut corr_heap = Vec::new();
        let corr_buf: &mut [f32] = if padded_len <= corr_stack.len() {
            &mut corr_stack[..padded_len]
        } else {
            corr_heap.resize(padded_len, 0.0);
            &mut corr_heap
        };
        crate::kernels::quantize_matrix_q8_1_pairs_padded_with_corr(
            x_slice,
            in_dim,
            pair_buf,
            Some(corr_buf),
            num_threads,
        )?;
        return safe_matmul_with_q8_1_and_corr(
            guard,
            desc,
            in_dim,
            out_dim,
            x_slice,
            None,
            Some(pair_buf),
            Some(corr_buf),
            out_slice,
            None,
            unified_scratch,
            num_threads,
        );
    }
    let q8_1_ref: Option<&[crate::kernels::BlockQ8_1]> = if is_q8_0 {
        let n_blocks_per_row = in_dim.div_ceil(32);
        let needed = rows * n_blocks_per_row;
        if q8_1_scratch.len() >= needed {
            let q8_1_buf = &mut q8_1_scratch[..needed];
            crate::kernels::quantize_matrix_q8_1(x_slice, in_dim, q8_1_buf, num_threads)?;
            Some(&*q8_1_buf)
        } else {
            // Defensive fallback for activations longer than the scratchpad
            // allocation (never happens on the hot paths): let the kernels'
            // internal per-thread buffer serve this call.
            None
        }
    } else {
        None
    };
    safe_matmul_with_q8_1(
        guard,
        desc,
        in_dim,
        out_dim,
        x_slice,
        q8_1_ref,
        None,
        out_slice,
        None,
        unified_scratch,
        num_threads,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn safe_matmul_biased(
    guard: &LayerWeightGuard,
    desc: &Option<TensorDesc>,
    in_dim: usize,
    out_dim: usize,
    x_slice: &[f32],
    q8_1_scratch: &mut [crate::kernels::BlockQ8_1],
    q8_1_pair_scratch: &mut Vec<crate::kernels::BlockQ8_1Pair>,
    unified_scratch: &mut crate::kernels::UnifiedActScratch,
    out_slice: &mut [f32],
    bias: Option<&[f32]>,
    num_threads: usize,
) -> Result<(), GeruError> {
    safe_matmul(
        guard,
        desc,
        in_dim,
        out_dim,
        x_slice,
        q8_1_scratch,
        q8_1_pair_scratch,
        unified_scratch,
        out_slice,
        num_threads,
    )?;
    if let Some(b) = bias {
        for row in out_slice.chunks_exact_mut(out_dim) {
            for (dst, &bv) in row.iter_mut().zip(b.iter()) {
                *dst += bv;
            }
        }
    }
    Ok(())
}

/// Two-stage register-fused SwiGLU pipeline:
/// stage 1 (`Gate`/`Up` GEMM + in-register `SiLU(gate) * up` -> `BlockQ8_1`)
/// fused into the SwiGLU tile epilogue via
/// `kernels::matmul_fused_swiglu_q8_1_row_tiled`, immediately followed by the
/// W_down-projection GEMM reading those quantized activations directly and
/// accumulating into `hidden` IN PLACE
/// (`hidden[dst_row][r] += val` inside the GEMM epilogue via
/// `matmul_row_tiled_q8_1_residual_accum`). This removes the `[seq_len, d_ffn]`
/// FP32 `ffn_act` DRAM round trip, the `[seq_len, d_model]` `ffn_down_out`
/// staging buffer, the pre-`ffn_down` quantize barrier, and the separate
/// post-FFN residual pass (its work now rides the ffn_down epilogue under the
/// stage-7 FFN telemetry window).
///
/// Region layout of `q8_1_scratch` for `n_rows` activation rows:
/// * region A `[0, n_rows * d_model/32)`: the normalized input rows, quantized
///   once and consumed (read-only) by all Gate/Up tiles,
/// * region B `[n_rows * d_model/32, n_rows * (d_model + d_ffn)/32)`: the
///   `SiLU(gate) * up` outputs written by the fused SwiGLU epilogue and read by
///   the W_down GEMM token-major (`blocks_per_tok = d_ffn / 32`).
///
/// `hidden` receives the residual accumulation: element `[dst_row * d_model + r]`
/// is modified by exactly one thread (row-exclusive GEMM tiles, see the
/// ownership invariant on `matmul_row_tiled_q8_1_residual_accum`).
///
#[inline]
pub(super) fn desc_uses_gpu_tc_row(guard: &LayerWeightGuard, desc: Option<&TensorDesc>) -> bool {
    let Some(cache) = guard.requant() else {
        return false;
    };
    if !cache.is_standalone() {
        return false;
    }
    desc.is_some_and(|d| {
        cache.lookup_rowq8(d.abs_file_offset).is_some()
            || cache.has_gpu_tc_rowq8_spec(d.abs_file_offset)
    })
}

#[inline]
pub(super) fn desc_uses_gpu_tc_group128(guard: &LayerWeightGuard, desc: Option<&TensorDesc>) -> bool {
    let Some(cache) = guard.requant() else {
        return false;
    };
    if !cache.is_standalone() {
        return false;
    }
    desc.is_some_and(|d| {
        cache.lookup_blockq8(d.abs_file_offset).is_some()
            || cache.has_gpu_tc_blockq8_spec(d.abs_file_offset)
    })
}

/// Fusable when both the Gate/Up weights and the `ffn_down` weights are `Q8_0`,
/// `d_ffn % 32 == 0`, and the scratch capacity covers both regions (the main
/// model path); otherwise the FP32 staging flow still runs with
/// local heap buffers (cold/rare paths only).
#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_fused_swiglu_ffn_down_q8_1(
    guard: &LayerWeightGuard,
    layer: &crate::gguf::LayerBlock,
    d_model: usize,
    d_ffn: usize,
    n_rows: usize,
    normed: &[f32],
    hidden: &mut [f32],
    dst_row_map: Option<&[usize]>,
    q8_1_scratch: &mut Vec<crate::kernels::BlockQ8_1>,
    // Pair scratch Vec (lazily resized here).
    q8_1_pair_scratch: &mut Vec<crate::kernels::BlockQ8_1Pair>,
    corr_scratch: &mut Vec<f32>,
    unified_scratch: &mut crate::kernels::UnifiedActScratch,
    // Gemma sandwich post-FFN gamma (already (1+w)-folded). `Some`
    // switches the post-FFN epilogue to norm(delta)*gamma then plain add; `None`
    // keeps the legacy in-place residual semantics unchanged.
    ffn_post: Option<&[f32]>,
    eps: f32,
    num_threads: usize,
    flops: &mut FlopCounter,
    region_a_pre_quantized: bool,
    fwht_wdown: bool,
) -> Result<(), GeruError> {
    if n_rows == 0 {
        return Ok(());
    }

    let up_desc = layer
        .ffn_up
        .as_ref()
        .ok_or_else(|| GeruError::MissingTensor("ffn_up".to_string()))?;
    let gate_desc = layer
        .ffn_gate
        .as_ref()
        .ok_or_else(|| GeruError::MissingTensor("ffn_gate".to_string()))?;

    if let (Some(u_gate), Some(u_up), Some(u_down)) = (
        unified_for(guard, gate_desc, d_model, d_ffn),
        unified_for(guard, up_desc, d_model, d_ffn),
        layer.ffn_down.as_ref().and_then(|d| unified_for(guard, d, d_ffn, d_model)),
    ) {
        if u_down.aux_kind == crate::kernels::UnifiedAuxKind::Group128I16
            && ffn_post.is_none()
            && !layer.ffn_glu_tanh
        {
            crate::kernels::fused_fwht128_quantize_unified_row(
                normed,
                false,
                unified_scratch,
                n_rows,
                d_model,
                num_threads,
            )?;
            crate::kernels::matmul_fused_swiglu_fwht128_unified_g128(
                &u_gate,
                &u_up,
                unified_scratch,
                n_rows,
                fwht_wdown,
                num_threads,
            )?;
            flops.ffn_flops += 4 * (n_rows as u64) * (d_ffn as u64) * (d_model as u64)
                + (n_rows as u64) * 4 * (d_ffn as u64);
            crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnDown);
            crate::kernels::matmul_unified_i8_g128_residual_accum(
                &u_down,
                unified_scratch,
                n_rows,
                hidden,
                None,
                true,
                dst_row_map,
                num_threads,
            )?;
            flops.ffn_flops += 2 * (n_rows as u64) * (d_model as u64) * (d_ffn as u64)
                + (n_rows as u64) * (d_model as u64);
            return Ok(());
        }
    }

    let nb_model = d_model.div_ceil(32);
    let nb_ffn = d_ffn.div_ceil(32);
    let padded_rows_pair = n_rows.div_ceil(8) * 8;
    let pair_mode_eligible = d_model % 32 == 0
        && d_model % 4 == 0
        && d_ffn % 4 == 0
        && pair_zmm_q8_1_enabled(padded_rows_pair, d_model, d_ffn);
    // Avoid 8x padded dummy-row FFN compute on N=1 (e.g., final layer L-1 on LastToken/Cls).
    let pair_mode = n_rows >= 2 && pair_mode_eligible;
    let base_fusable = up_desc.ggml_type == GgmlType::Q8_0
        && gate_desc.ggml_type == GgmlType::Q8_0
        && layer.ffn_down.as_ref().map_or(false, |d| d.ggml_type == GgmlType::Q8_0)
        && d_ffn % 32 == 0
        && ffn_post.is_none()
        && !fwht_wdown
        && !desc_uses_gpu_tc_row(guard, Some(gate_desc))
        && !desc_uses_gpu_tc_row(guard, Some(up_desc))
        && !desc_uses_gpu_tc_group128(guard, layer.ffn_down.as_ref());
    if base_fusable && !pair_mode && n_rows > 1 {
        let blocks_needed = n_rows * (nb_model + nb_ffn);
        if q8_1_scratch.len() < blocks_needed {
            q8_1_scratch.resize(blocks_needed, crate::kernels::BlockQ8_1::default());
        }
    }
    let fusable = base_fusable
        && (pair_mode || n_rows * (nb_model + nb_ffn) <= q8_1_scratch.len());
    if !fusable {
        // General-case fallback for odd inputs and non-Q8_0 weight layouts.
        // The `[n_rows, d_ffn]` FP32 activation staging buffer and `[n_rows, d_model]`
        // down-projection staging buffer are allocated locally on demand -- the
        // scratchpad no longer carries permanent `ffn_act`/`ffn_down_out` allocations.
        let mut ffn_act_fallback = vec![0.0f32; n_rows * d_ffn];
        evaluate_fused_swiglu_ffn(
            guard,
            layer,
            d_model,
            d_ffn,
            n_rows,
            normed,
            &mut ffn_act_fallback,
            &mut Vec::new(),
            num_threads,
            flops,
            q8_1_scratch,
            q8_1_pair_scratch,
            unified_scratch,
        )?;
        if fwht_wdown {
            fwht_128_f32_rows_in_place(&mut ffn_act_fallback, d_ffn);
        }
        if n_rows * d_model > hidden.len() {
            return Err(GeruError::DimensionMismatch {
                expected: vec![(n_rows * d_model) as u64],
                actual: vec![hidden.len() as u64],
                context: "fused SwiGLU fallback: hidden slice too short".to_string(),
            });
        }
        if let Some(map) = dst_row_map {
            if map.len() < n_rows {
                return Err(GeruError::DimensionMismatch {
                    expected: vec![map.len() as u64],
                    actual: vec![n_rows as u64],
                    context: "fused SwiGLU fallback: dst_row_map too short".to_string(),
                });
            }
        }
        let mut down_stage = vec![0.0f32; n_rows * d_model];
        crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnDown);
        safe_matmul(
            guard,
            &layer.ffn_down,
            d_ffn,
            d_model,
            &ffn_act_fallback,
            q8_1_scratch,
            q8_1_pair_scratch,
            unified_scratch,
            &mut down_stage,
            num_threads,
        )?;
        flops.ffn_flops += 2 * (n_rows as u64) * (d_model as u64) * (d_ffn as u64);
        // Post-FFN residual accumulation (scatter-aware; fallback path only).
        // With a sandwich post-FFN gamma the delta is normalized with
        // `(1+w)*rms(delta)` (in place) BEFORE the plain add -- Gemma sandwich
        // residual semantics; `None` keeps the plain add unchanged.
        for p in 0..n_rows {
            let dst = dst_row_map.map_or(p, |m| m[p]);
            if let Some(g) = ffn_post {
                let d = &mut down_stage[p * d_model..(p + 1) * d_model];
                crate::kernels::in_place_rms_norm(d, g, eps);
            }
            let h = &mut hidden[dst * d_model..(dst + 1) * d_model];
            let d = &down_stage[p * d_model..(p + 1) * d_model];
            for i in 0..d_model {
                h[i] += d[i];
            }
        }
        if ffn_post.is_some() {
            flops.rmsnorm_flops += (n_rows as u64) * 4 * (d_model as u64);
        }
        flops.ffn_flops += (n_rows as u64) * (d_model as u64);
        return Ok(());
    }

    // Stage 1: quantize normed -> region A, fused SwiGLU -> region B.
    let bq_up = blockq8_for(guard, up_desc, d_model, d_ffn);
    let bq_gate = blockq8_for(guard, gate_desc, d_model, d_ffn);
    let row_bytes = GgmlType::Q8_0.byte_size_for_elements(d_model);
    let total_expected = d_ffn.saturating_mul(row_bytes);
    let up_bytes = if bq_up.is_none() {
        let b = guard.tensor_slice(up_desc)?;
        if b.len() < total_expected {
            return Err(GeruError::InvalidTensorBounds {
                name: "ffn_gate/ffn_up".to_string(),
                offset: up_desc.abs_file_offset,
                size: total_expected as u64,
                file_size: guard.file_size(),
            });
        }
        b
    } else {
        &[]
    };
    let gate_bytes = if bq_gate.is_none() {
        let b = guard.tensor_slice(gate_desc)?;
        if b.len() < total_expected {
            return Err(GeruError::InvalidTensorBounds {
                name: "ffn_gate/ffn_up".to_string(),
                offset: gate_desc.abs_file_offset,
                size: total_expected as u64,
                file_size: guard.file_size(),
            });
        }
        b
    } else {
        &[]
    };
    let down_desc = layer.ffn_down.as_ref().unwrap();
    let rowq_down = rowq8_for(guard, down_desc, d_ffn, d_model, num_threads)?;
    let down_bytes = if rowq_down.is_none() {
        let down_row_bytes = GgmlType::Q8_0.byte_size_for_elements(d_ffn);
        let down_expected = d_model.saturating_mul(down_row_bytes);
        let b = guard.tensor_slice(down_desc)?;
        if b.len() < down_expected {
            return Err(GeruError::InvalidTensorBounds {
                name: down_desc.name.clone(),
                offset: down_desc.abs_file_offset,
                size: down_expected as u64,
                file_size: guard.file_size(),
            });
        }
        b
    } else {
        &[]
    };
    if !region_a_pre_quantized && n_rows * d_model > normed.len() {
        return Err(GeruError::DimensionMismatch {
            expected: vec![(n_rows * d_model) as u64],
            actual: vec![normed.len() as u64],
            context: "fused SwiGLU: normed slice too short".to_string(),
        });
    }

    // Pair-mode fast path: 8-token-padded sequence on a
    // ZMM-VNNI CPU -> region A pairs + fused SwiGLU pair quantizer + the
    // 512-bit ZMM W_down ukernel with the in-place residual epilogue.
    // (Bit-identical quantization and per-block dot order vs the token-major
    // path; the only numeric difference is one f32 mul rounding per quad-lane
    // in the ZMM reduction, documented on the pair kernel.)
    // Odd / non-8-multiple feeds pad both quantization regions to the next whole
    // 8-token group; padded pair rows are all-zero and the W_down epilogue
    // stores only the real rows.
    let pairs_needed = (padded_rows_pair / 2) * (nb_model + nb_ffn);
    if pair_mode {
        // ROWQ8 dispatch: env-gated per-row requant view of the fused
        // W_down + residual GEMM (d_ffn -> d_model); legacy path otherwise.
        // Resolved UP FRONT so the region-B fused-epilogue quantizer
        // selects its dx lane layout (s-hoist lanes 1/9 vs the legacy all-d
        // broadcast) with the EXACT predicate the W_down GEMM below dispatches
        // on -- 1:1 Some-ness, no second predicate.
        let rowq_down_pair = if crate::kernels::pair_q8_1_supported() {
            rowq_down.as_deref()
        } else {
            None
        };
        if q8_1_pair_scratch.len() < pairs_needed {
            q8_1_pair_scratch.resize(pairs_needed, crate::kernels::BlockQ8_1Pair::default());
        }
        let region_a_pairs_len = (padded_rows_pair / 2) * nb_model;
        let (region_a_pairs, region_b_pairs) = q8_1_pair_scratch.split_at_mut(region_a_pairs_len);

        {
            let region_b_len = (padded_rows_pair / 2) * nb_ffn;
            if !region_a_pre_quantized {
                crate::kernels::quantize_matrix_q8_1_pairs_padded(normed, d_model, region_a_pairs, num_threads)?;
            }
            crate::kernels::matmul_fused_swiglu_q8_1_row_tiled_with_blockq8_ex(
                gate_bytes,
                up_bytes,
                GgmlType::Q8_0,
                d_model,
                d_ffn,
                padded_rows_pair,
                normed,
                None,
                Some(region_a_pairs),
                &mut [],
                Some(&mut region_b_pairs[..region_b_len]),
                num_threads,
                None,
                None,
                bq_gate.as_deref(),
                bq_up.as_deref(),
                Some(corr_scratch),
                // Region-B layout matches 1:1 with the W_down ukernel.
                rowq_down_pair.is_some(),
                region_a_pre_quantized,
            )?;
        }
        flops.ffn_flops += 4 * (n_rows as u64) * (d_ffn as u64) * (d_model as u64)
            + (n_rows as u64) * 4 * (d_ffn as u64);

        if n_rows * d_model > hidden.len() {
            return Err(GeruError::DimensionMismatch {
                expected: vec![(n_rows * d_model) as u64],
                actual: vec![hidden.len() as u64],
                context: "fused SwiGLU (pair): hidden slice too short".to_string(),
            });
        }
        // ROWQ8 dispatch: env-gated per-row requant view of the fused
        // W_down + residual GEMM (d_ffn -> d_model); legacy path otherwise.
        crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnDown);
        if let Some(rq) = rowq_down_pair {
            crate::kernels::matmul_row_tiled_q8_1_pairs_rowq8_residual_accum(
                rq.bytes.as_slice(),
                rq,
                d_ffn,
                d_model,
                &region_b_pairs[..(padded_rows_pair / 2) * nb_ffn],
                n_rows,
                hidden,
                None,
                dst_row_map,
                "ffn_down.weight",
                num_threads,
            )?;
        } else {
            crate::kernels::matmul_row_tiled_q8_1_pairs_residual_accum(
                down_bytes,
                GgmlType::Q8_0,
                d_ffn,
                d_model,
                &region_b_pairs[..(padded_rows_pair / 2) * nb_ffn],
                n_rows,
                hidden,
                dst_row_map,
                "ffn_down.weight",
                num_threads,
            )?;
        }
        flops.ffn_flops += 2 * (n_rows as u64) * (d_model as u64) * (d_ffn as u64)
            + (n_rows as u64) * (d_model as u64);
        return Ok(());
    }

    let region_a = &mut q8_1_scratch[..n_rows * nb_model];
    crate::kernels::quantize_matrix_q8_1(normed, d_model, region_a, num_threads)?;

    let (region_a_read, region_b) = {
        let (head, tail) = q8_1_scratch.split_at_mut(n_rows * nb_model);
        let end = (n_rows * nb_ffn).min(tail.len());
        (&*head, &mut tail[..end])
    };

    crate::kernels::matmul_fused_swiglu_q8_1_row_tiled_with_blockq8(
        gate_bytes,
        up_bytes,
        GgmlType::Q8_0,
        d_model,
        d_ffn,
        n_rows,
        normed,
        Some(region_a_read),
        None,
        region_b,
        None,
        num_threads,
        None,
        None,
        bq_gate.as_deref(),
        bq_up.as_deref(),
        None,
        // Token-major q8_1_out path: no pair epilogue -> layout arg unused.
        false,
    )?;
    flops.ffn_flops +=
        4 * (n_rows as u64) * (d_ffn as u64) * (d_model as u64) + (n_rows as u64) * 4 * (d_ffn as u64);

    // W_down GEMM reading the fused quantized activations directly, with
    // the second residual add fused into the epilogue.
    if n_rows * d_model > hidden.len() {
        return Err(GeruError::DimensionMismatch {
            expected: vec![(n_rows * d_model) as u64],
            actual: vec![hidden.len() as u64],
            context: "fused SwiGLU: hidden slice too short".to_string(),
        });
    }
    crate::diagnostics::set_op(crate::diagnostics::ExecOp::FfnDown);
    if let Some(rq) = rowq_down {
        crate::kernels::matmul_row_tiled_q8_1_rowq8(
            &rq,
            d_ffn,
            d_model,
            region_b,
            n_rows,
            hidden,
            None,
            true,
            dst_row_map,
            num_threads,
        )?;
    } else {
        crate::kernels::matmul_row_tiled_q8_1_residual_accum(
            down_bytes,
            GgmlType::Q8_0,
            d_ffn,
            d_model,
            region_b,
            n_rows,
            hidden,
            dst_row_map,
            "ffn_down.weight",
            num_threads,
        )?;
    }
    flops.ffn_flops += 2 * (n_rows as u64) * (d_model as u64) * (d_ffn as u64)
        + (n_rows as u64) * (d_model as u64);

    Ok(())
}

/// Optimization #8: Evaluates Gate + Up + SwiGLU directly into `ffn_act` using small tiles.
///
/// Eliminates the need for full `[max_seq_len, d_ffn]` intermediate buffers for gate and up,
/// saving ~159MB RAM in `EphemeralKvScratchpad`.
pub(super) fn evaluate_fused_swiglu_ffn(
    guard: &LayerWeightGuard,
    layer: &crate::gguf::LayerBlock,
    d_model: usize,
    d_ffn: usize,
    seq_len: usize,
    normed: &[f32],
    ffn_act: &mut [f32],
    _gate_scratch: &mut [f32],
    num_threads: usize,
    flops: &mut FlopCounter,
    q8_1_scratch: &mut Vec<crate::kernels::BlockQ8_1>,
    q8_1_pair_scratch: &mut Vec<crate::kernels::BlockQ8_1Pair>,
    unified_scratch: &mut crate::kernels::UnifiedActScratch,
) -> Result<(), GeruError> {
    if seq_len == 0 {
        return Ok(());
    }

    let up_desc = layer.ffn_up.as_ref().ok_or_else(|| GeruError::MissingTensor("ffn_up".to_string()))?;
    let gate_desc = layer.ffn_gate.as_ref().ok_or_else(|| GeruError::MissingTensor("ffn_gate".to_string()))?;

    if let (Some(u_gate), Some(u_up)) = (
        unified_for(guard, gate_desc, d_model, d_ffn),
        unified_for(guard, up_desc, d_model, d_ffn),
    ) {
        let len = seq_len * d_ffn;
        let mut gate_act = vec![0.0f32; len];
        let mut up_act = vec![0.0f32; len];
        crate::kernels::fused_fwht128_quantize_unified_row(
            normed,
            false,
            unified_scratch,
            seq_len,
            d_model,
            num_threads,
        )?;
        crate::kernels::matmul_unified_i8_row(
            &u_gate,
            unified_scratch,
            seq_len,
            &mut gate_act,
            None,
            false,
            None,
            num_threads,
        )?;
        crate::kernels::matmul_unified_i8_row(
            &u_up,
            unified_scratch,
            seq_len,
            &mut up_act,
            None,
            false,
            None,
            num_threads,
        )?;
        if layer.ffn_glu_tanh {
            crate::kernels::fused_glu_tanh_activation(&gate_act, &up_act, &mut ffn_act[..len]);
        } else {
            crate::kernels::fused_swiglu_activation(&gate_act, &up_act, &mut ffn_act[..len]);
        }
        flops.ffn_flops += 4 * (seq_len as u64) * (d_ffn as u64) * (d_model as u64)
            + (seq_len as u64) * 4 * (d_ffn as u64);
        return Ok(());
    }

    let bq_up = blockq8_for(guard, up_desc, d_model, d_ffn);
    let bq_gate = blockq8_for(guard, gate_desc, d_model, d_ffn);
    if bq_up.is_none() && bq_gate.is_none() {
        let rq_gate = rowq8_for(guard, gate_desc, d_model, d_ffn, num_threads)?;
        let rq_up = rowq8_for(guard, up_desc, d_model, d_ffn, num_threads)?;
        if rq_gate.is_some() && rq_up.is_some() {
            let len = seq_len * d_ffn;
            let mut gate_act = vec![0.0f32; len];
            let mut up_act = vec![0.0f32; len];
            safe_matmul(
                guard,
                &layer.ffn_gate,
                d_model,
                d_ffn,
                normed,
                q8_1_scratch,
                q8_1_pair_scratch,
                unified_scratch,
                &mut gate_act,
                num_threads,
            )?;
            safe_matmul(
                guard,
                &layer.ffn_up,
                d_model,
                d_ffn,
                normed,
                q8_1_scratch,
                q8_1_pair_scratch,
                unified_scratch,
                &mut up_act,
                num_threads,
            )?;
            if layer.ffn_glu_tanh {
                crate::kernels::fused_glu_tanh_activation(&gate_act, &up_act, &mut ffn_act[..len]);
            } else {
                crate::kernels::fused_swiglu_activation(&gate_act, &up_act, &mut ffn_act[..len]);
            }
            flops.ffn_flops += 4 * (seq_len as u64) * (d_ffn as u64) * (d_model as u64)
                + (seq_len as u64) * 4 * (d_ffn as u64);
            return Ok(());
        }
    }
    let up_bytes = if bq_up.is_none() { guard.tensor_slice(up_desc)? } else { &[] };
    let gate_bytes = if bq_gate.is_none() { guard.tensor_slice(gate_desc)? } else { &[] };

    let is_q8_0 = up_desc.ggml_type == GgmlType::Q8_0;
    // Pair-route Gate/Up GEMMs when whole 8-token groups exist --
    // fallback (non-fusable) callers with an FP32 staging buffer keep the
    // scalar/token-major semantics otherwise. This FP32-output route is NOT
    // padded-pair aware (its `ffn_act` staging buffer has no pad rows), so the
    // whole-8-token-group precondition is preserved here explicitly.
    let x_pair_ref = if pair_zmm_q8_1_enabled(seq_len, d_model, d_ffn) && seq_len % 8 == 0 {
        let n_pairs_total = (seq_len / 2) * d_model.div_ceil(32);
        if q8_1_pair_scratch.len() < n_pairs_total {
            q8_1_pair_scratch.resize(n_pairs_total, crate::kernels::BlockQ8_1Pair::default());
        }
        let pair_buf = &mut q8_1_pair_scratch[..n_pairs_total];
        // This FP32-output fallback route never hooks rowq8 (legacy
        // pair ukernel only) -> legacy all-d broadcast buffer.
        crate::kernels::quantize_matrix_q8_1_pairs(normed, d_model, pair_buf, num_threads)?;
        Some(&*pair_buf)
    } else {
        None
    };
    let q8_1_ref = if x_pair_ref.is_none() && is_q8_0 {
        let n_blocks_per_row = d_model.div_ceil(32);
        let needed = seq_len * n_blocks_per_row;
        if q8_1_scratch.len() < needed {
            q8_1_scratch.resize(needed, crate::kernels::BlockQ8_1::default());
        }
        let q8_1_buf = &mut q8_1_scratch[..needed];
        crate::kernels::quantize_matrix_q8_1(normed, d_model, q8_1_buf, num_threads)?;
        Some(&*q8_1_buf)
    } else {
        None
    };

    crate::kernels::matmul_fused_swiglu_row_tiled_with_blockq8(
        gate_bytes,
        up_bytes,
        up_desc.ggml_type,
        d_model,
        d_ffn,
        seq_len,
        normed,
        q8_1_ref,
        x_pair_ref,
        ffn_act,
        layer.ffn_glu_tanh,
        num_threads,
        bq_gate.as_deref(),
        bq_up.as_deref(),
    )?;

    flops.ffn_flops += 4 * (seq_len as u64) * (d_ffn as u64) * (d_model as u64)
        + (seq_len as u64) * 4 * (d_ffn as u64);

    Ok(())
}

#[inline]
pub(super) fn fwht_128_f32_rows_in_place_mode(buf: &mut [f32], cols: usize, two_pass: bool) {
    let n_threads = crate::kernels::global_thread_pool().size();
    crate::kernels::fwht_128_rows_with_mode_parallel(buf, cols, n_threads, true, two_pass);
}

#[inline]
pub(super) fn fwht_128_f32_rows_in_place(buf: &mut [f32], cols: usize) {
    fwht_128_f32_rows_in_place_mode(buf, cols, false);
}

/// Computes Q, K, V projections from normalized hidden state.
///
/// The optional Q/K/V biases are fused into the projection GEMM
/// epilogue (`matmul_fused_qkv` / `matmul_row_tiled_with_q8_1`) instead of a
/// separate single-threaded bias sweep over `[seq_len, dim]` afterwards.
#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_qkv_projections(
    guard: &LayerWeightGuard,
    layer: &crate::gguf::LayerBlock,
    d_model: usize,
    q_dim: usize,
    kv_dim: usize,
    seq_len: usize,
    normed: &[f32],
    q_buf: &mut [f32],
    k_cache: &mut [f32],
    v_cache: &mut [f32],
    q_bias: Option<&[f32]>,
    k_bias: Option<&[f32]>,
    v_bias: Option<&[f32]>,
    num_threads: usize,
    flops: &mut FlopCounter,
    q8_1_scratch: &mut Vec<crate::kernels::BlockQ8_1>,
    // Pair scratch Vec for the 512-bit ZMM qkv path (lazily resized).
    q8_1_pair_scratch: &mut Vec<crate::kernels::BlockQ8_1Pair>,
    corr_scratch: &mut Vec<f32>,
    unified_scratch: &mut crate::kernels::UnifiedActScratch,
    pairs_pre_quantized: bool,
) -> Result<(), GeruError> {
    if let (Some(u_q), Some(u_k), Some(u_v)) = (
        layer.attn_q.as_ref().and_then(|d| unified_for(guard, d, d_model, q_dim)),
        layer.attn_k.as_ref().and_then(|d| unified_for(guard, d, d_model, kv_dim)),
        layer.attn_v.as_ref().and_then(|d| unified_for(guard, d, d_model, kv_dim)),
    ) {
        crate::kernels::fused_fwht128_quantize_unified_row(
            normed,
            false,
            unified_scratch,
            seq_len,
            d_model,
            num_threads,
        )?;
        crate::kernels::matmul_fused_qkv_unified_i8_row(
            &u_q,
            &u_k,
            &u_v,
            unified_scratch,
            seq_len,
            q_buf,
            k_cache,
            v_cache,
            q_bias,
            k_bias,
            v_bias,
            num_threads,
        )?;
        flops.qkv_flops += 2 * (seq_len as u64) * ((q_dim + 2 * kv_dim) as u64) * (d_model as u64);
        return Ok(());
    }
    let is_q8_0 = layer.attn_q.as_ref().map(|d| d.ggml_type == GgmlType::Q8_0).unwrap_or(false);
    let qkv_pair_eligible = q_dim % 4 == 0
        && kv_dim % 4 == 0
        && pair_zmm_q8_1_enabled(seq_len, d_model, q_dim.max(kv_dim));
    let rq_lookup = qkv_pair_eligible || (is_q8_0 && guard.requant().is_some());
    let rq_q = if rq_lookup {
        layer.attn_q.as_ref().and_then(|d| rowq8_for(guard, d, d_model, q_dim, num_threads).ok().flatten())
    } else {
        None
    };
    let rq_k = if rq_lookup {
        layer.attn_k.as_ref().and_then(|d| rowq8_for(guard, d, d_model, kv_dim, num_threads).ok().flatten())
    } else {
        None
    };
    let rq_v = if rq_lookup {
        layer.attn_v.as_ref().and_then(|d| rowq8_for(guard, d, d_model, kv_dim, num_threads).ok().flatten())
    } else {
        None
    };
    let has_requant = rq_q.is_some() || rq_k.is_some() || rq_v.is_some();
    let has_q8 = is_q8_0 || rq_q.is_some();
    let pair_mode = has_q8 && qkv_pair_eligible;
    let mut x_pair_ref: Option<&[crate::kernels::BlockQ8_1Pair]> = None;
    let q8_1_ref;
    if pair_mode {
        let padded_len = seq_len.div_ceil(8) * 8;
        let n_pairs_total = (padded_len / 2) * d_model.div_ceil(32);
        if q8_1_pair_scratch.len() < n_pairs_total {
            q8_1_pair_scratch.resize(n_pairs_total, crate::kernels::BlockQ8_1Pair::default());
        }
        let pair_buf = &mut q8_1_pair_scratch[..n_pairs_total];
        if !pairs_pre_quantized {
            crate::kernels::quantize_matrix_q8_1_pairs_padded(normed, d_model, pair_buf, num_threads)?;
            if has_requant {
                if corr_scratch.len() < padded_len {
                    corr_scratch.resize(padded_len, 0.0);
                }
                let nb = d_model.div_ceil(32);
                #[cfg(target_arch = "x86_64")]
                let use_vnni512 = crate::kernels::has_avx512vnni_vl();
                #[cfg(not(target_arch = "x86_64"))]
                let use_vnni512 = false;
                for g in 0..(padded_len / 8) {
                    let off = g * 4 * nb;
                    let c8 = crate::kernels::compute_pair_corr_8t_with_isa(
                        &pair_buf[off..off + nb],
                        &pair_buf[off + nb..off + 2 * nb],
                        &pair_buf[off + 2 * nb..off + 3 * nb],
                        &pair_buf[off + 3 * nb..off + 4 * nb],
                        use_vnni512,
                    );
                    corr_scratch[g * 8..(g + 1) * 8].copy_from_slice(&c8);
                }
            }
        }
        x_pair_ref = Some(pair_buf);
        q8_1_ref = None;
    } else if is_q8_0 {
        let n_blocks_per_row = d_model.div_ceil(32);
        let needed = seq_len * n_blocks_per_row;
        if q8_1_scratch.len() < needed {
            q8_1_scratch.resize(needed, crate::kernels::BlockQ8_1::default());
        }
        let q8_1_buf = &mut q8_1_scratch[..needed];
        crate::kernels::quantize_matrix_q8_1(normed, d_model, q8_1_buf, num_threads)?;
        q8_1_ref = Some(&*q8_1_buf);
    } else {
        q8_1_ref = None;
    }

    if let (Some(q_desc), Some(k_desc), Some(v_desc)) = (&layer.attn_q, &layer.attn_k, &layer.attn_v) {
        if q_desc.ggml_type == k_desc.ggml_type && q_desc.ggml_type == v_desc.ggml_type {
            let row_bytes = q_desc.ggml_type.byte_size_for_elements(d_model);
            let total_q = q_dim.saturating_mul(row_bytes);
            let total_k = kv_dim.saturating_mul(row_bytes);
            let total_v = kv_dim.saturating_mul(row_bytes);

            let all_rq = rq_q.is_some() && rq_k.is_some() && rq_v.is_some();
            let (bytes_q, bytes_k, bytes_v) = if all_rq {
                (&[][..], &[][..], &[][..])
            } else {
                (
                    guard.tensor_slice(q_desc)?,
                    guard.tensor_slice(k_desc)?,
                    guard.tensor_slice(v_desc)?,
                )
            };

            if all_rq || (bytes_q.len() >= total_q && bytes_k.len() >= total_k && bytes_v.len() >= total_v) {
                // Pair mode: GEMM runs over the zero-padded token count; the
                // epilogue stores only the real rows (pair_real_len threading).
                let qkv_pair_padded = if x_pair_ref.is_some() {
                    seq_len.div_ceil(8) * 8
                } else {
                    seq_len
                };
                let w_q = if all_rq { &[][..] } else { &bytes_q[..total_q] };
                let w_k = if all_rq { &[][..] } else { &bytes_k[..total_k] };
                let w_v = if all_rq { &[][..] } else { &bytes_v[..total_v] };
                crate::kernels::matmul_fused_qkv(
                    w_q,
                    w_k,
                    w_v,
                    q_desc.ggml_type,
                    d_model,
                    q_dim,
                    kv_dim,
                    qkv_pair_padded,
                    normed,
                    q8_1_ref,
                    x_pair_ref,
                    q_buf,
                    k_cache,
                    v_cache,
                    q_bias,
                    k_bias,
                    v_bias,
                    num_threads,
                    if x_pair_ref.is_some() { Some(seq_len) } else { None },
                    rq_q.as_deref(),
                    rq_k.as_deref(),
                    rq_v.as_deref(),
                    if has_requant && x_pair_ref.is_some() {
                        Some(&corr_scratch[..qkv_pair_padded])
                    } else {
                        None
                    },
                )?;
                flops.qkv_flops += 2 * (seq_len as u64) * ((q_dim + 2 * kv_dim) as u64) * (d_model as u64);
                return Ok(());
            }
        }
    }

    safe_matmul_with_q8_1(guard, &layer.attn_q, d_model, q_dim, normed, q8_1_ref, x_pair_ref, q_buf, q_bias, unified_scratch, num_threads)?;
    safe_matmul_with_q8_1(guard, &layer.attn_k, d_model, kv_dim, normed, q8_1_ref, x_pair_ref, k_cache, k_bias, unified_scratch, num_threads)?;
    safe_matmul_with_q8_1(guard, &layer.attn_v, d_model, kv_dim, normed, q8_1_ref, x_pair_ref, v_cache, v_bias, unified_scratch, num_threads)?;
    flops.qkv_flops += 2 * (seq_len as u64) * ((q_dim + 2 * kv_dim) as u64) * (d_model as u64);
    Ok(())
}
