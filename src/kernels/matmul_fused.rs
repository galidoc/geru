// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Fused QKV and SwiGLU matrix multiplication pipelines.

use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::sync::Mutex;
use crate::error::GeruError;
use crate::types::GgmlType;

use super::fused_act::{fused_glu_tanh_activation, fused_swiglu_activation};
#[cfg(target_arch = "x86_64")]
use super::fused_act::{
    fused_glu_tanh_16_rows_batch, fused_swiglu_16_rows_batch,
    fused_swiglu_32_rows_to_q8_1_batch_avx2, fused_swiglu_32_rows_to_q8_1_batch_avx512,
    fused_swiglu_32_rows_to_q8_1_pair_batch_avx2, fused_swiglu_32_rows_to_q8_1_pair_batch_avx512,
};
#[cfg(target_arch = "x86_64")]
use super::isa::{has_avx512bw, has_avx512f, has_avx512vl};
use super::fused_norm::{MAX_STACK_TASKS};
use super::isa::{has_avx2, has_fma, pair_q8_1_supported};
use super::matmul_dispatch::{validate_blockq8_weights, validate_rowq8_weights};
use super::matmul_tile::{compute_gemm_tile_ext, matmul_fused_gateup_pair_single_pass_chunk};
#[cfg(target_arch = "x86_64")]
use super::matmul_tile::{gateup_single_pass_lane_eligible};
use super::quant_blocks::{Blockq8PanelWeights, Rowq8PairWeights};
use super::quant_q8_1::{BlockQ8_1, BlockQ8_1Pair, compute_block_corr_8t_with_isa, compute_pair_corr_8t_with_isa, quantize_pair_block_q8_1_scalar, quantize_row_q8_1_scalar};
use super::thread_pool::{DisjointOutputBuffer, global_thread_pool};

/// Fused Q, K, V GEMM execution in a single thread-pool dispatch:
/// Eliminates intermediate thread synchronization barriers between Q, K, and V matrices,
/// while reusing the Q8_1 quantized activation matrix directly in CPU caches.
///
/// Q/K/V biases are fused into the GEMM epilogue (added per
/// output row inside `compute_gemm_tile`) instead of a separate single-threaded
/// bias pass over `[seq_len, dim]` after the projection.
#[allow(clippy::too_many_arguments)]
pub fn matmul_fused_qkv(
    w_q: &[u8],
    w_k: &[u8],
    w_v: &[u8],
    ggml_type: GgmlType,
    in_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    seq_len: usize,
    x_slice: &[f32],
    q8_1_slice: Option<&[BlockQ8_1]>,
    // Pair-layout activations (Some -> 512-bit ZMM ukernel path).
    x_pairs: Option<&[BlockQ8_1Pair]>,
    q_out: &mut [f32],
    k_out: &mut [f32],
    v_out: &mut [f32],
    q_bias: Option<&[f32]>,
    k_bias: Option<&[f32]>,
    v_bias: Option<&[f32]>,
    num_threads: usize,
    // Zero-padded pair dispatch (kernel-exploration 2026-11-01): when Some,
    // `seq_len` above is the zero-padded token count (whole 8-token groups)
    // and this is the REAL row count the epilogue must store. The padded pair
    // rows are all-zero; their output stores are skipped. None = legacy
    // semantics (seq_len itself must already be whole 8-token groups).
    pair_real_len: Option<usize>,
    rowq8_q: Option<&Rowq8PairWeights>,
    rowq8_k: Option<&Rowq8PairWeights>,
    rowq8_v: Option<&Rowq8PairWeights>,
    corr: Option<&[f32]>,
) -> Result<(), GeruError> {
    if in_dim == 0 || q_dim == 0 || kv_dim == 0 || seq_len == 0 {
        return Ok(());
    }

    const MC: usize = 32;
    let row_bytes = ggml_type
        .checked_byte_size_for_elements(in_dim)
        .ok_or_else(|| GeruError::Custom("matmul_fused_qkv row_bytes overflow".into()))?;
    let n_blocks_per_tok = in_dim.div_ceil(32);
    if pair_real_len.is_some() && x_pairs.is_none() {
        return Err(GeruError::Custom(
            "matmul_fused_qkv: pair_real_len requires x_pairs = Some(...)".to_string(),
        ));
    }
    let real_len = pair_real_len.unwrap_or(seq_len);
    if real_len > seq_len {
        return Err(GeruError::Custom(format!(
            "matmul_fused_qkv: pair_real_len ({real_len}) > seq_len ({seq_len})"
        )));
    }
    let use_rq = x_pairs.is_some() || q8_1_slice.is_some();
    let pair_base_ok = x_pairs.is_some()
        && pair_q8_1_supported()
        && in_dim >= 32
        && in_dim % 32 == 0
        && seq_len >= 8
        && seq_len % 8 == 0;
    let mut need_fallback_q8_1 = false;
    let mut need_fallback_x_slice = false;
    for (name, dim, w, rq, out, bias) in [
        ("q", q_dim, w_q, if use_rq { rowq8_q } else { None }, &*q_out, q_bias),
        ("k", kv_dim, w_k, if use_rq { rowq8_k } else { None }, &*k_out, k_bias),
        ("v", kv_dim, w_v, if use_rq { rowq8_v } else { None }, &*v_out, v_bias),
    ] {
        if let Some(rq) = rq {
            validate_rowq8_weights(rq, in_dim, dim, &format!("matmul_fused_qkv({name})"))?;
        } else {
            let w_needed = dim
                .checked_mul(row_bytes)
                .ok_or_else(|| GeruError::Custom(format!("matmul_fused_qkv({name}) weight overflow")))?;
            if w.len() < w_needed {
                return Err(GeruError::InvalidTensorBounds {
                    name: format!("matmul_fused_qkv_{name}"),
                    offset: 0,
                    size: w_needed as u64,
                    file_size: w.len() as u64,
                });
            }
        }
        let tile_ggml = if rq.is_some() { GgmlType::Q8_0 } else { ggml_type };
        let takes_pair = pair_base_ok
            && dim % 4 == 0
            && (tile_ggml == GgmlType::Q8_0 || rq.is_some());
        if !takes_pair {
            let uses_q8_1 = q8_1_slice.is_some()
                && (tile_ggml == GgmlType::Q8_0
                    || rq.is_some_and(|r| r.tetrad_panel_bytes().is_some()));
            if uses_q8_1 {
                need_fallback_q8_1 = true;
            } else {
                need_fallback_x_slice = true;
                if let Some(rq) = rq {
                    let w_needed = dim
                        .checked_mul(rq.row_bytes())
                        .ok_or_else(|| GeruError::Custom(format!("matmul_fused_qkv({name}) weight overflow")))?;
                    let w_backing = if rq.tetrad_panel.is_none() {
                        rq.bytes.as_slice()
                    } else {
                        w
                    };
                    if w_backing.len() < w_needed {
                        return Err(GeruError::InvalidTensorBounds {
                            name: format!("matmul_fused_qkv_{name}"),
                            offset: 0,
                            size: w_needed as u64,
                            file_size: w_backing.len() as u64,
                        });
                    }
                }
            }
        }
        let out_needed = real_len
            .checked_mul(dim)
            .ok_or_else(|| GeruError::Custom(format!("matmul_fused_qkv({name}) out overflow")))?;
        if out.len() < out_needed {
            return Err(GeruError::DimensionMismatch {
                expected: vec![out_needed as u64],
                actual: vec![out.len() as u64],
                context: format!("matmul_fused_qkv {name}_out too small"),
            });
        }
        if let Some(b) = bias {
            if b.len() < dim {
                return Err(GeruError::DimensionMismatch {
                    expected: vec![dim as u64],
                    actual: vec![b.len() as u64],
                    context: format!("matmul_fused_qkv {name}_bias too small"),
                });
            }
        }
    }
    if let Some(xp) = x_pairs {
        let xp_needed = (seq_len / 2)
            .checked_mul(n_blocks_per_tok)
            .ok_or_else(|| GeruError::Custom("matmul_fused_qkv x_pairs overflow".into()))?;
        if xp.len() < xp_needed {
            return Err(GeruError::DimensionMismatch {
                expected: vec![xp_needed as u64],
                actual: vec![xp.len() as u64],
                context: "matmul_fused_qkv x_pairs too small".to_string(),
            });
        }
    }
    if need_fallback_q8_1 {
        let q = q8_1_slice.ok_or_else(|| {
            GeruError::Custom("matmul_fused_qkv: missing q8_1_slice fallback".to_string())
        })?;
        let q_needed = real_len
            .checked_mul(n_blocks_per_tok)
            .ok_or_else(|| GeruError::Custom("matmul_fused_qkv q8_1 overflow".into()))?;
        if q.len() < q_needed {
            return Err(GeruError::DimensionMismatch {
                expected: vec![q_needed as u64],
                actual: vec![q.len() as u64],
                context: "matmul_fused_qkv q8_1_slice too small".to_string(),
            });
        }
    }
    if need_fallback_x_slice {
        let x_needed = real_len
            .checked_mul(in_dim)
            .ok_or_else(|| GeruError::Custom("matmul_fused_qkv x_slice overflow".into()))?;
        if x_slice.len() < x_needed {
            return Err(GeruError::DimensionMismatch {
                expected: vec![x_needed as u64],
                actual: vec![x_slice.len() as u64],
                context: "matmul_fused_qkv x_slice too small".to_string(),
            });
        }
    }
    if let Some(c) = corr {
        if c.len() < seq_len {
            return Err(GeruError::DimensionMismatch {
                expected: vec![seq_len as u64],
                actual: vec![c.len() as u64],
                context: "matmul_fused_qkv corr too small".to_string(),
            });
        }
    }
    let n_blocks_4 = seq_len / 4;

    let q_tiles = q_dim.div_ceil(MC);
    let k_tiles = kv_dim.div_ceil(MC);
    let v_tiles = kv_dim.div_ceil(MC);
    let total_tiles = q_tiles + k_tiles + v_tiles;

    let q_buf = DisjointOutputBuffer {
        ptr: q_out.as_mut_ptr(),
        len: q_out.len(),
    };
    let k_buf = DisjointOutputBuffer {
        ptr: k_out.as_mut_ptr(),
        len: k_out.len(),
    };
    let v_buf = DisjointOutputBuffer {
        ptr: v_out.as_mut_ptr(),
        len: v_out.len(),
    };

    let run_tile = |tile_idx: usize| -> Result<(), GeruError> {
        let use_rq = x_pairs.is_some() || q8_1_slice.is_some();
        let (w, out_buf, out_d, sub_idx, bias, rq) = if tile_idx < q_tiles {
            let rq = if use_rq { rowq8_q } else { None };
            (
                rq.and_then(|r| r.tetrad_panel.is_none().then(|| r.bytes.as_slice()))
                    .unwrap_or(w_q),
                q_buf,
                q_dim,
                tile_idx,
                q_bias,
                rq,
            )
        } else if tile_idx < q_tiles + k_tiles {
            let rq = if use_rq { rowq8_k } else { None };
            (
                rq.and_then(|r| r.tetrad_panel.is_none().then(|| r.bytes.as_slice()))
                    .unwrap_or(w_k),
                k_buf,
                kv_dim,
                tile_idx - q_tiles,
                k_bias,
                rq,
            )
        } else {
            let rq = if use_rq { rowq8_v } else { None };
            (
                rq.and_then(|r| r.tetrad_panel.is_none().then(|| r.bytes.as_slice()))
                    .unwrap_or(w_v),
                v_buf,
                kv_dim,
                tile_idx - (q_tiles + k_tiles),
                v_bias,
                rq,
            )
        };

        let start_row = sub_idx * MC;
        let end_row = (start_row + MC).min(out_d);
        let tile_ggml = if rq.is_some() {
            GgmlType::Q8_0
        } else {
            ggml_type
        };
        compute_gemm_tile_ext(
            start_row,
            end_row,
            w,
            row_bytes,
            tile_ggml,
            in_dim,
            out_d,
            seq_len,
            n_blocks_4,
            x_slice,
            q8_1_slice,
            x_pairs,
            out_buf,
            start_row,
            bias,
            false,
            None,
            pair_real_len,
            rq,
            corr,
            None,
            None,
        )
    };

    if num_threads <= 1 || total_tiles <= 1 {
        for tile_idx in 0..total_tiles {
            run_tile(tile_idx)?;
        }
        return Ok(());
    }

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
                if let Err(e) = run_tile(tile_idx) {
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

/// Fused Row-Tiled Matmul + SwiGLU activation for FFN Up and Gate projections.
///
/// Eliminates intermediate DRAM activation allocation and streaming (>80 MB DRAM traffic saved per layer)
/// by evaluating `gate` and `up` projections into tiny thread-local/L1D cache buffers and immediately
/// fusing `SiLU(gate) * up` directly into the destination `act_out` buffer.
pub fn matmul_fused_swiglu_row_tiled(
    w_gate_bytes: &[u8],
    w_up_bytes: &[u8],
    ggml_type: GgmlType,
    in_dim: usize,
    out_dim: usize,
    seq_len: usize,
    normed: &[f32],
    q8_1_slice: Option<&[BlockQ8_1]>,
    x_pairs: Option<&[BlockQ8_1Pair]>,
    act_out: &mut [f32],
    use_glu_tanh: bool,
    num_threads: usize,
) -> Result<(), GeruError> {
    matmul_fused_swiglu_row_tiled_with_blockq8(
        w_gate_bytes,
        w_up_bytes,
        ggml_type,
        in_dim,
        out_dim,
        seq_len,
        normed,
        q8_1_slice,
        x_pairs,
        act_out,
        use_glu_tanh,
        num_threads,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_fused_swiglu_row_tiled_with_blockq8(
    w_gate_bytes: &[u8],
    w_up_bytes: &[u8],
    ggml_type: GgmlType,
    in_dim: usize,
    out_dim: usize,
    seq_len: usize,
    normed: &[f32],
    q8_1_slice: Option<&[BlockQ8_1]>,
    x_pairs: Option<&[BlockQ8_1Pair]>,
    act_out: &mut [f32],
    use_glu_tanh: bool,
    num_threads: usize,
    blockq8_gate: Option<&Blockq8PanelWeights>,
    blockq8_up: Option<&Blockq8PanelWeights>,
) -> Result<(), GeruError> {
    if in_dim == 0 || out_dim == 0 || seq_len == 0 {
        return Ok(());
    }

    const MC: usize = 16;
    let total_tiles = out_dim.div_ceil(MC);
    let row_bytes_gate = ggml_type
        .checked_byte_size_for_elements(in_dim)
        .ok_or_else(|| GeruError::Custom("matmul_fused_swiglu_row_tiled row_bytes overflow".into()))?;
    let row_bytes_up = row_bytes_gate;
    if let Some(bq) = blockq8_gate {
        validate_blockq8_weights(bq, in_dim, out_dim, "matmul_fused_swiglu_row_tiled(gate)")?;
    } else {
        let w_needed = out_dim
            .checked_mul(row_bytes_gate)
            .ok_or_else(|| GeruError::Custom("matmul_fused_swiglu_row_tiled gate weight overflow".into()))?;
        if w_gate_bytes.len() < w_needed {
            return Err(GeruError::InvalidTensorBounds {
                name: "ffn_gate".to_string(),
                offset: 0,
                size: w_needed as u64,
                file_size: w_gate_bytes.len() as u64,
            });
        }
    }
    if let Some(bq) = blockq8_up {
        validate_blockq8_weights(bq, in_dim, out_dim, "matmul_fused_swiglu_row_tiled(up)")?;
    } else {
        let w_needed = out_dim
            .checked_mul(row_bytes_up)
            .ok_or_else(|| GeruError::Custom("matmul_fused_swiglu_row_tiled up weight overflow".into()))?;
        if w_up_bytes.len() < w_needed {
            return Err(GeruError::InvalidTensorBounds {
                name: "ffn_up".to_string(),
                offset: 0,
                size: w_needed as u64,
                file_size: w_up_bytes.len() as u64,
            });
        }
    }
    let n_blocks_4 = seq_len / 4;
    let n_blocks_per_tok = in_dim.div_ceil(32);
    let pair_base_ok = x_pairs.is_some()
        && pair_q8_1_supported()
        && seq_len >= 8
        && seq_len % 8 == 0
        && in_dim >= 32
        && in_dim % 32 == 0
        && out_dim % 4 == 0;
    let gate_takes_pair = pair_base_ok && (ggml_type == GgmlType::Q8_0 || blockq8_gate.is_some());
    let up_takes_pair = pair_base_ok && (ggml_type == GgmlType::Q8_0 || blockq8_up.is_some());
    if let Some(xp) = x_pairs {
        let xp_needed = (seq_len / 2)
            .checked_mul(n_blocks_per_tok)
            .ok_or_else(|| GeruError::Custom("matmul_fused_swiglu_row_tiled x_pairs overflow".into()))?;
        if xp.len() < xp_needed {
            return Err(GeruError::DimensionMismatch {
                expected: vec![xp_needed as u64],
                actual: vec![xp.len() as u64],
                context: "matmul_fused_swiglu_row_tiled x_pairs too small".to_string(),
            });
        }
    }
    let gate_needs_q8_1 = !gate_takes_pair
        && q8_1_slice.is_some()
        && (ggml_type == GgmlType::Q8_0 || blockq8_gate.is_some());
    let up_needs_q8_1 = !up_takes_pair
        && q8_1_slice.is_some()
        && (ggml_type == GgmlType::Q8_0 || blockq8_up.is_some());
    if gate_needs_q8_1 || up_needs_q8_1 {
        let q = q8_1_slice.unwrap();
        let q_needed = seq_len
            .checked_mul(n_blocks_per_tok)
            .ok_or_else(|| GeruError::Custom("matmul_fused_swiglu_row_tiled q8_1 overflow".into()))?;
        if q.len() < q_needed {
            return Err(GeruError::DimensionMismatch {
                expected: vec![q_needed as u64],
                actual: vec![q.len() as u64],
                context: "matmul_fused_swiglu_row_tiled q8_1_slice too small".to_string(),
            });
        }
    }
    let gate_needs_normed = !gate_takes_pair && !gate_needs_q8_1;
    let up_needs_normed = !up_takes_pair && !up_needs_q8_1;
    if gate_needs_normed || up_needs_normed {
        let n_needed = seq_len
            .checked_mul(in_dim)
            .ok_or_else(|| GeruError::Custom("matmul_fused_swiglu_row_tiled normed overflow".into()))?;
        if normed.len() < n_needed {
            return Err(GeruError::DimensionMismatch {
                expected: vec![n_needed as u64],
                actual: vec![normed.len() as u64],
                context: "matmul_fused_swiglu_row_tiled normed too small".to_string(),
            });
        }
    }
    let out_needed = seq_len
        .checked_mul(out_dim)
        .ok_or_else(|| GeruError::Custom("matmul_fused_swiglu_row_tiled act_out overflow".into()))?;
    if act_out.len() < out_needed {
        return Err(GeruError::DimensionMismatch {
            expected: vec![out_needed as u64],
            actual: vec![act_out.len() as u64],
            context: "matmul_fused_swiglu_row_tiled act_out too small".to_string(),
        });
    }

    #[cfg(target_arch = "x86_64")]
    let has_vnni512 = super::isa::has_avx512vnni_vl();
    #[cfg(not(target_arch = "x86_64"))]
    let has_vnni512 = false;
    let bcorr_vec: Option<Vec<f32>> = if (blockq8_gate.is_some() || blockq8_up.is_some()) && x_pairs.is_some() && seq_len % 8 == 0 && in_dim % 32 == 0 {
        x_pairs.map(|xp| {
            let n_groups = seq_len / 8;
            let mut bc = vec![0.0f32; n_groups * n_blocks_per_tok * 8];
            for g in 0..n_groups {
                let p_off = (g * 4) * n_blocks_per_tok;
                if p_off + 4 * n_blocks_per_tok <= xp.len() {
                    compute_block_corr_8t_with_isa(
                        &xp[p_off..p_off + n_blocks_per_tok],
                        &xp[p_off + n_blocks_per_tok..p_off + 2 * n_blocks_per_tok],
                        &xp[p_off + 2 * n_blocks_per_tok..p_off + 3 * n_blocks_per_tok],
                        &xp[p_off + 3 * n_blocks_per_tok..p_off + 4 * n_blocks_per_tok],
                        &mut bc[g * n_blocks_per_tok * 8..(g + 1) * n_blocks_per_tok * 8],
                        has_vnni512,
                    );
                }
            }
            bc
        })
    } else {
        None
    };
    let bcorr_ref = bcorr_vec.as_deref();

    let use_avx2_fma = has_avx2() && has_fma();
    if num_threads <= 1 || out_dim < 64 {
        let mut run_single = |local_gate: &mut [f32], local_up: &mut [f32]| -> Result<(), GeruError> {
            for tile_idx in 0..total_tiles {
                let r_base = tile_idx * MC;
                let r_end = (r_base + MC).min(out_dim);
                let delta_r = r_end - r_base;

                let gate_buf = DisjointOutputBuffer {
                    ptr: local_gate.as_mut_ptr(),
                    len: local_gate.len(),
                };
                compute_gemm_tile_ext(
                    r_base,
                    r_end,
                    w_gate_bytes,
                    row_bytes_gate,
                    ggml_type,
                    in_dim,
                    delta_r,
                    seq_len,
                    n_blocks_4,
                    normed,
                    q8_1_slice,
                    x_pairs,
                    gate_buf,
                    0,
                    None,
                    false,
                    None,
                    None,
                    None,
                    None,
                    blockq8_gate,
                    bcorr_ref,
                )?;

                let up_buf = DisjointOutputBuffer {
                    ptr: local_up.as_mut_ptr(),
                    len: local_up.len(),
                };
                compute_gemm_tile_ext(
                    r_base,
                    r_end,
                    w_up_bytes,
                    row_bytes_up,
                    ggml_type,
                    in_dim,
                    delta_r,
                    seq_len,
                    n_blocks_4,
                    normed,
                    q8_1_slice,
                    x_pairs,
                    up_buf,
                    0,
                    None,
                    false,
                    None,
                    None,
                    None,
                    None,
                    blockq8_up,
                    bcorr_ref,
                )?;

                if delta_r == 16 && use_avx2_fma {
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: raw intrinsic ops on slice-derived pointers; bounds follow the kernel contract documented at the enclosing safe function.
                    unsafe {
                        if use_glu_tanh {
                            fused_glu_tanh_16_rows_batch(
                                &local_gate[..16 * seq_len],
                                &local_up[..16 * seq_len],
                                act_out.as_mut_ptr(),
                                out_dim,
                                r_base,
                                seq_len,
                            );
                        } else {
                            fused_swiglu_16_rows_batch(
                                &local_gate[..16 * seq_len],
                                &local_up[..16 * seq_len],
                                act_out.as_mut_ptr(),
                                out_dim,
                                r_base,
                                seq_len,
                            );
                        }
                    }
                } else {
                    for p in 0..seq_len {
                        let g = &local_gate[p * delta_r..(p + 1) * delta_r];
                        let u = &local_up[p * delta_r..(p + 1) * delta_r];
                        let out_p = &mut act_out[p * out_dim + r_base..p * out_dim + r_base + delta_r];
                        if use_glu_tanh {
                            fused_glu_tanh_activation(g, u, out_p);
                        } else {
                            fused_swiglu_activation(g, u, out_p);
                        }
                    }
                }
            }
            Ok(())
        };

        if seq_len <= 512 {
            let mut local_gate_buf: [std::mem::MaybeUninit<f32>; 16 * 512] =
                [const { std::mem::MaybeUninit::<f32>::uninit() }; 16 * 512];
            let mut local_up_buf: [std::mem::MaybeUninit<f32>; 16 * 512] =
                [const { std::mem::MaybeUninit::<f32>::uninit() }; 16 * 512];
            let needed = MC * seq_len;
            debug_assert!(needed <= local_gate_buf.len());
            local_gate_buf[..needed].fill(std::mem::MaybeUninit::new(0.0));
            local_up_buf[..needed].fill(std::mem::MaybeUninit::new(0.0));
            // SAFETY: `[..needed]` elements were explicitly initialized above.
            let local_gate: &mut [f32] = unsafe {
                std::slice::from_raw_parts_mut(local_gate_buf.as_mut_ptr().cast(), needed)
            };
            // SAFETY: `[..needed]` elements were explicitly initialized above.
            let local_up: &mut [f32] = unsafe {
                std::slice::from_raw_parts_mut(local_up_buf.as_mut_ptr().cast(), needed)
            };
            return run_single(local_gate, local_up);
        } else {
            let mut local_gate = vec![0.0f32; MC * seq_len];
            let mut local_up = vec![0.0f32; MC * seq_len];
            return run_single(&mut local_gate, &mut local_up);
        }
    }

    let next_tile = AtomicUsize::new(0);
    let err_slot = Mutex::new(None);
    // Align task count with the actual pool size.
    let num_threads = global_thread_pool().effective_worker_count(num_threads).min(MAX_STACK_TASKS);
    // Stack-backed task array (avoids per-call `Vec::with_capacity(num_threads)` allocation).
    let mut tasks: [Option<_>; MAX_STACK_TASKS] = std::array::from_fn(|_| None);
    let mut task_count = 0usize;
    let act_out_ptr = act_out.as_mut_ptr() as usize;

    for _ in 0..num_threads {
        let next_tile_ref = &next_tile;
        let err_ref = &err_slot;

        tasks[task_count] = Some(move || {
            let act_ptr = act_out_ptr as *mut f32;

            let run_worker = |local_gate: &mut [f32], local_up: &mut [f32]| {
                loop {
                    let tile_idx = next_tile_ref.fetch_add(1, Ordering::Relaxed);
                    if tile_idx >= total_tiles {
                        break;
                    }
                    let r_base = tile_idx * MC;
                    let r_end = (r_base + MC).min(out_dim);
                    let delta_r = r_end - r_base;

                    let gate_buf = DisjointOutputBuffer {
                        ptr: local_gate.as_mut_ptr(),
                        len: local_gate.len(),
                    };
                    if let Err(e) = compute_gemm_tile_ext(
                        r_base,
                        r_end,
                        w_gate_bytes,
                        row_bytes_gate,
                        ggml_type,
                        in_dim,
                        delta_r,
                        seq_len,
                        n_blocks_4,
                        normed,
                        q8_1_slice,
                        x_pairs,
                        gate_buf,
                        0,
                        None,
                        false,
                        None,
                        None,
                        None,
                        None,
                        blockq8_gate,
                        bcorr_ref,
                    ) {
                        *err_ref.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(e);
                        break;
                    }

                    let up_buf = DisjointOutputBuffer {
                        ptr: local_up.as_mut_ptr(),
                        len: local_up.len(),
                    };
                    if let Err(e) = compute_gemm_tile_ext(
                        r_base,
                        r_end,
                        w_up_bytes,
                        row_bytes_up,
                        ggml_type,
                        in_dim,
                        delta_r,
                        seq_len,
                        n_blocks_4,
                        normed,
                        q8_1_slice,
                        x_pairs,
                        up_buf,
                        0,
                        None,
                        false,
                        None,
                        None,
                        None,
                        None,
                        blockq8_up,
                        bcorr_ref,
                    ) {
                        *err_ref.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(e);
                        break;
                    }

                    if delta_r == 16 && use_avx2_fma {
                        #[cfg(target_arch = "x86_64")]
                        // SAFETY: raw intrinsic ops on slice-derived pointers; bounds follow the kernel contract documented at the enclosing safe function.
                        unsafe {
                            if use_glu_tanh {
                                fused_glu_tanh_16_rows_batch(
                                    &local_gate[..16 * seq_len],
                                    &local_up[..16 * seq_len],
                                    act_ptr,
                                    out_dim,
                                    r_base,
                                    seq_len,
                                );
                            } else {
                                fused_swiglu_16_rows_batch(
                                    &local_gate[..16 * seq_len],
                                    &local_up[..16 * seq_len],
                                    act_ptr,
                                    out_dim,
                                    r_base,
                                    seq_len,
                                );
                            }
                        }
                    } else {
                        for p in 0..seq_len {
                            let g = &local_gate[p * delta_r..(p + 1) * delta_r];
                            let u = &local_up[p * delta_r..(p + 1) * delta_r];
                            // SAFETY: raw intrinsic ops on slice-derived pointers; bounds follow the kernel contract documented at the enclosing safe function.
                            let out_p = unsafe {
                                std::slice::from_raw_parts_mut(
                                    act_ptr.add(p * out_dim + r_base),
                                    delta_r,
                                )
                            };
                            if use_glu_tanh {
                                fused_glu_tanh_activation(g, u, out_p);
                            } else {
                                fused_swiglu_activation(g, u, out_p);
                            }
                        }
                    }
                }
            };

            if seq_len <= 512 {
                let mut local_gate_buf: [std::mem::MaybeUninit<f32>; 16 * 512] =
                    [const { std::mem::MaybeUninit::<f32>::uninit() }; 16 * 512];
                let mut local_up_buf: [std::mem::MaybeUninit<f32>; 16 * 512] =
                    [const { std::mem::MaybeUninit::<f32>::uninit() }; 16 * 512];
                let needed = MC * seq_len;
                debug_assert!(needed <= local_gate_buf.len());
                local_gate_buf[..needed].fill(std::mem::MaybeUninit::new(0.0));
                local_up_buf[..needed].fill(std::mem::MaybeUninit::new(0.0));
                // SAFETY: `[..needed]` elements were explicitly initialized above.
                let local_gate: &mut [f32] = unsafe {
                    std::slice::from_raw_parts_mut(local_gate_buf.as_mut_ptr().cast(), needed)
                };
                // SAFETY: `[..needed]` elements were explicitly initialized above.
                let local_up: &mut [f32] = unsafe {
                    std::slice::from_raw_parts_mut(local_up_buf.as_mut_ptr().cast(), needed)
                };
                run_worker(local_gate, local_up);
            } else {
                let mut local_gate = vec![0.0f32; MC * seq_len];
                let mut local_up = vec![0.0f32; MC * seq_len];
                run_worker(&mut local_gate, &mut local_up);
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

/// Fused Row-Tiled `Gate`/`Up` GEMM + SwiGLU activation + **register-fused `BlockQ8_1`
/// quantization** for the FFN Down projection.
///
/// Instead of staging `MC * seq_len` FP32 activation values per tile into a
/// `[seq_len, d_ffn]` DRAM buffer (the old `ffn_act` round trip) and re-reading
/// them in a separate `quantize_matrix_q8_1` worker pass behind a thread-pool
/// barrier, each tile's `SiLU(gate) * up` outputs are quantized while still in
/// AVX2 registers by `fused_swiglu_32_rows_to_q8_1_batch` and written directly
/// to `q8_1_out[p * n_blocks_per_tok + tile_idx]`:
///
/// * tile height `MC = 32` matches the 32-element `BlockQ8_1` width
///   (`d_ffn / 32` tiles per token, e.g. `6912 / 32 = 216`),
/// * the output layout (`q_all[p * n_blocks_per_tok + block]`) is token-major so
///   the W_down GEMM reads each token's K range contiguously (avoiding TLB
///   thrashing from wide outer-product strides),
/// * quantization semantics are bit-identical to `quantize_row_q8_1_avx2`
///   (round-to-nearest-even `_mm256_round_ps` plus the compact 40-byte aid `s`
///   block sum; no `neg_corr` -- consumers apply the `-128 * s` correction).
///
/// Requires `out_dim % 32 == 0` (whole `BlockQ8_1` width tiles; callers fall
/// back to the FP32 staging path otherwise). If `q8_1_in` is provided it must
/// hold `seq_len * in_dim.div_ceil(32)` quantized activation blocks (the fused
/// epilogue re-reads them across tiles instead of re-quantizing).
///
/// Pair mode: when `x_pair_in` / `pair_out` are provided (only for
/// whole 8-token sequences, see the engine dispatch gates), Stage 1 reads the
/// normed activations from pair-layout `[BlockQ8_1Pair]` rows and the SwiGLU
/// epilogue quantizes straight into pre-paired two-token blocks (token pair
/// 2j/2j+1 per pair row, K-block-inner) -- one aligned load per field per pair
/// in the W_down ZMM ukernel. The fused quantizer math is unchanged; only the
/// destination arrangement differs. `q8_1_out` may be an empty stub in pair
/// mode (it is then never indexed).
/// **Wrapper** (canonical engine entry): dispatches the single-pass
/// interleaved `[gate|up]` fused pair lane by default (see
/// `matmul_fused_swiglu_q8_1_row_tiled_impl`). Signature / semantics /
/// s_layout contract unchanged.
#[allow(clippy::too_many_arguments)]
pub fn matmul_fused_swiglu_q8_1_row_tiled(
    w_gate_bytes: &[u8],
    w_up_bytes: &[u8],
    ggml_type: GgmlType,
    in_dim: usize,
    out_dim: usize,
    seq_len: usize,
    normed: &[f32],
    q8_1_in: Option<&[BlockQ8_1]>,
    x_pair_in: Option<&[BlockQ8_1Pair]>,
    q8_1_out: &mut [BlockQ8_1],
    pair_out: Option<&mut [BlockQ8_1Pair]>,
    num_threads: usize,
    rowq8_gate: Option<&Rowq8PairWeights>,
    rowq8_up: Option<&Rowq8PairWeights>,
    pair_out_rowq8_down: bool,
) -> Result<(), GeruError> {
    matmul_fused_swiglu_q8_1_row_tiled_impl(
        w_gate_bytes,
        w_up_bytes,
        ggml_type,
        in_dim,
        out_dim,
        seq_len,
        normed,
        q8_1_in,
        x_pair_in,
        q8_1_out,
        pair_out,
        num_threads,
        rowq8_gate,
        rowq8_up,
        None,
        None,
        None,
        pair_out_rowq8_down,
        false,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_fused_swiglu_q8_1_row_tiled_with_blockq8(
    w_gate_bytes: &[u8],
    w_up_bytes: &[u8],
    ggml_type: GgmlType,
    in_dim: usize,
    out_dim: usize,
    seq_len: usize,
    normed: &[f32],
    q8_1_in: Option<&[BlockQ8_1]>,
    x_pair_in: Option<&[BlockQ8_1Pair]>,
    q8_1_out: &mut [BlockQ8_1],
    pair_out: Option<&mut [BlockQ8_1Pair]>,
    num_threads: usize,
    rowq8_gate: Option<&Rowq8PairWeights>,
    rowq8_up: Option<&Rowq8PairWeights>,
    blockq8_gate: Option<&Blockq8PanelWeights>,
    blockq8_up: Option<&Blockq8PanelWeights>,
    block_corr_scratch: Option<&mut Vec<f32>>,
    pair_out_rowq8_down: bool,
) -> Result<(), GeruError> {
    matmul_fused_swiglu_q8_1_row_tiled_impl(
        w_gate_bytes,
        w_up_bytes,
        ggml_type,
        in_dim,
        out_dim,
        seq_len,
        normed,
        q8_1_in,
        x_pair_in,
        q8_1_out,
        pair_out,
        num_threads,
        rowq8_gate,
        rowq8_up,
        blockq8_gate,
        blockq8_up,
        block_corr_scratch,
        pair_out_rowq8_down,
        false,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_fused_swiglu_q8_1_row_tiled_with_blockq8_ex(
    w_gate_bytes: &[u8],
    w_up_bytes: &[u8],
    ggml_type: GgmlType,
    in_dim: usize,
    out_dim: usize,
    seq_len: usize,
    normed: &[f32],
    q8_1_in: Option<&[BlockQ8_1]>,
    x_pair_in: Option<&[BlockQ8_1Pair]>,
    q8_1_out: &mut [BlockQ8_1],
    pair_out: Option<&mut [BlockQ8_1Pair]>,
    num_threads: usize,
    rowq8_gate: Option<&Rowq8PairWeights>,
    rowq8_up: Option<&Rowq8PairWeights>,
    blockq8_gate: Option<&Blockq8PanelWeights>,
    blockq8_up: Option<&Blockq8PanelWeights>,
    block_corr_scratch: Option<&mut Vec<f32>>,
    pair_out_rowq8_down: bool,
    bcorr_precomputed: bool,
) -> Result<(), GeruError> {
    matmul_fused_swiglu_q8_1_row_tiled_impl(
        w_gate_bytes,
        w_up_bytes,
        ggml_type,
        in_dim,
        out_dim,
        seq_len,
        normed,
        q8_1_in,
        x_pair_in,
        q8_1_out,
        pair_out,
        num_threads,
        rowq8_gate,
        rowq8_up,
        blockq8_gate,
        blockq8_up,
        block_corr_scratch,
        pair_out_rowq8_down,
        false,
        bcorr_precomputed,
    )
}

/// **TEST-ONLY wrapper** (single-pass bit-identity gate): same signature / semantics as
/// [`matmul_fused_swiglu_q8_1_row_tiled`] but FORCES the legacy two-pass
/// routing for the pair lane. Baseline for the single-pass vs two-pass
/// Q8_1Pair bit-equality test in `tests/test_kernels.rs`; not for engine use.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn test_matmul_fused_swiglu_q8_1_row_tiled_two_pass_pair_lane(
    w_gate_bytes: &[u8],
    w_up_bytes: &[u8],
    ggml_type: GgmlType,
    in_dim: usize,
    out_dim: usize,
    seq_len: usize,
    normed: &[f32],
    q8_1_in: Option<&[BlockQ8_1]>,
    x_pair_in: Option<&[BlockQ8_1Pair]>,
    q8_1_out: &mut [BlockQ8_1],
    pair_out: Option<&mut [BlockQ8_1Pair]>,
    num_threads: usize,
    rowq8_gate: Option<&Rowq8PairWeights>,
    rowq8_up: Option<&Rowq8PairWeights>,
    pair_out_rowq8_down: bool,
) -> Result<(), GeruError> {
    matmul_fused_swiglu_q8_1_row_tiled_impl(
        w_gate_bytes,
        w_up_bytes,
        ggml_type,
        in_dim,
        out_dim,
        seq_len,
        normed,
        q8_1_in,
        x_pair_in,
        q8_1_out,
        pair_out,
        num_threads,
        rowq8_gate,
        rowq8_up,
        None,
        None,
        None,
        pair_out_rowq8_down,
        true,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn matmul_fused_swiglu_q8_1_row_tiled_impl(
    w_gate_bytes: &[u8],
    w_up_bytes: &[u8],
    ggml_type: GgmlType,
    in_dim: usize,
    out_dim: usize,
    seq_len: usize,
    normed: &[f32],
    q8_1_in: Option<&[BlockQ8_1]>,
    x_pair_in: Option<&[BlockQ8_1Pair]>,
    q8_1_out: &mut [BlockQ8_1],
    mut pair_out: Option<&mut [BlockQ8_1Pair]>,
    num_threads: usize,
    rowq8_gate: Option<&Rowq8PairWeights>,
    rowq8_up: Option<&Rowq8PairWeights>,
    blockq8_gate: Option<&Blockq8PanelWeights>,
    blockq8_up: Option<&Blockq8PanelWeights>,
    block_corr_scratch: Option<&mut Vec<f32>>,
    _pair_out_rowq8_down: bool,
    force_two_pass_pair_lane: bool,
    bcorr_precomputed: bool,
) -> Result<(), GeruError> {
    if in_dim == 0 || out_dim == 0 || seq_len == 0 {
        return Ok(());
    }
    if out_dim % 32 != 0 {
        return Err(GeruError::Custom(format!(
            "matmul_fused_swiglu_q8_1_row_tiled requires out_dim % 32 == 0 (got out_dim={})",
            out_dim
        )));
    }
    if rowq8_gate.is_some() != rowq8_up.is_some() {
        return Err(GeruError::Custom(
            "matmul_fused_swiglu_q8_1_row_tiled: gate/up rowq8 must be enabled together".to_string(),
        ));
    }
    if blockq8_gate.is_some() != blockq8_up.is_some() {
        return Err(GeruError::Custom(
            "matmul_fused_swiglu_q8_1_row_tiled: gate/up blockq8 must be enabled together".to_string(),
        ));
    }
    #[cfg(debug_assertions)]
    {
        if let Some(rq) = rowq8_gate {
            if rq.tetrad_panel.is_none() {
                debug_assert_eq!(
                    w_gate_bytes.as_ptr(),
                    rq.bytes.as_slice().as_ptr(),
                    "fused swiglu rowq8: gate bytes must be the requant tensor"
                );
            }
        }
        if let Some(rq) = rowq8_up {
            if rq.tetrad_panel.is_none() {
                debug_assert_eq!(
                    w_up_bytes.as_ptr(),
                    rq.bytes.as_slice().as_ptr(),
                    "fused swiglu rowq8: up bytes must be the requant tensor"
                );
            }
        }
    }

    const MC: usize = 32;
    let total_tiles = out_dim / MC;
    if pair_out.is_some() && !seq_len.is_multiple_of(2) {
        return Err(GeruError::Custom(format!(
            "matmul_fused_swiglu_q8_1_row_tiled pair_out requires even seq_len (got seq_len={seq_len})"
        )));
    }
    if let Some(pairs) = pair_out.as_ref().map(|p| &p[..]) {
        let needed_pairs = (seq_len / 2)
            .checked_mul(total_tiles)
            .ok_or_else(|| {
                GeruError::Custom("matmul_fused_swiglu_q8_1_row_tiled: pair_out size overflow".to_string())
            })?;
        if pairs.len() < needed_pairs {
            return Err(GeruError::Custom(format!(
                "matmul_fused_swiglu_q8_1_row_tiled: pair_out too small (have {}, need {needed_pairs})",
                pairs.len()
            )));
        }
    } else {
        let needed_blocks = seq_len
            .checked_mul(total_tiles)
            .ok_or_else(|| {
                GeruError::Custom("matmul_fused_swiglu_q8_1_row_tiled: q8_1_out size overflow".to_string())
            })?;
        if q8_1_out.len() < needed_blocks {
            return Err(GeruError::Custom(format!(
                "matmul_fused_swiglu_q8_1_row_tiled: q8_1_out too small (have {}, need {})",
                q8_1_out.len(),
                needed_blocks
            )));
        }
    }
    let effective_ggml = if blockq8_gate.is_some() || rowq8_gate.is_some() {
        GgmlType::Q8_0
    } else {
        ggml_type
    };
    let needs_q8_block_alignment = x_pair_in.is_some()
        || q8_1_in.is_some()
        || rowq8_gate.is_some()
        || blockq8_gate.is_some()
        || matches!(
            effective_ggml,
            GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q4_K | GgmlType::Q6_K
        );
    if needs_q8_block_alignment && !in_dim.is_multiple_of(32) {
        return Err(GeruError::Custom(format!(
            "matmul_fused_swiglu_q8_1_row_tiled requires in_dim % 32 == 0 (got in_dim={in_dim})"
        )));
    }
    let row_bytes_gate = effective_ggml
        .checked_byte_size_for_elements(in_dim)
        .ok_or_else(|| {
            GeruError::Custom("matmul_fused_swiglu_q8_1_row_tiled: weight row_bytes overflow".to_string())
        })?;
    let row_bytes_up = row_bytes_gate;
    let needed_w_bytes = out_dim
        .checked_mul(row_bytes_gate)
        .ok_or_else(|| {
            GeruError::Custom("matmul_fused_swiglu_q8_1_row_tiled: weight byte size overflow".to_string())
        })?;
    let pair_lane_guaranteed = x_pair_in.is_some()
        && pair_q8_1_supported()
        && seq_len >= 8
        && seq_len.is_multiple_of(8)
        && in_dim >= 32
        && in_dim.is_multiple_of(32)
        && effective_ggml == GgmlType::Q8_0;
    let fallback_uses_q8_1 = !pair_lane_guaranteed
        && q8_1_in.is_some()
        && effective_ggml == GgmlType::Q8_0;
    if let (Some(rq_g), Some(rq_u)) = (rowq8_gate, rowq8_up) {
        validate_rowq8_weights(rq_g, in_dim, out_dim, "matmul_fused_swiglu_q8_1_row_tiled (gate)")?;
        validate_rowq8_weights(rq_u, in_dim, out_dim, "matmul_fused_swiglu_q8_1_row_tiled (up)")?;
        if blockq8_gate.is_none() {
            let need_raw_w = !pair_lane_guaranteed && !fallback_uses_q8_1;
            if (rq_g.tetrad_panel.is_none() || need_raw_w) && w_gate_bytes.len() < needed_w_bytes {
                return Err(GeruError::DimensionMismatch {
                    expected: vec![needed_w_bytes as u64],
                    actual: vec![w_gate_bytes.len() as u64],
                    context: "matmul_fused_swiglu_q8_1_row_tiled: w_gate_bytes too small".to_string(),
                });
            }
            if (rq_u.tetrad_panel.is_none() || need_raw_w) && w_up_bytes.len() < needed_w_bytes {
                return Err(GeruError::DimensionMismatch {
                    expected: vec![needed_w_bytes as u64],
                    actual: vec![w_up_bytes.len() as u64],
                    context: "matmul_fused_swiglu_q8_1_row_tiled: w_up_bytes too small".to_string(),
                });
            }
        }
    }
    if let (Some(bq_g), Some(bq_u)) = (blockq8_gate, blockq8_up) {
        validate_blockq8_weights(bq_g, in_dim, out_dim, "matmul_fused_swiglu_q8_1_row_tiled (gate)")?;
        validate_blockq8_weights(bq_u, in_dim, out_dim, "matmul_fused_swiglu_q8_1_row_tiled (up)")?;
    }
    if rowq8_gate.is_none() && blockq8_gate.is_none() {
        if w_gate_bytes.len() < needed_w_bytes {
            return Err(GeruError::DimensionMismatch {
                expected: vec![needed_w_bytes as u64],
                actual: vec![w_gate_bytes.len() as u64],
                context: "matmul_fused_swiglu_q8_1_row_tiled: w_gate_bytes too small".to_string(),
            });
        }
        if w_up_bytes.len() < needed_w_bytes {
            return Err(GeruError::DimensionMismatch {
                expected: vec![needed_w_bytes as u64],
                actual: vec![w_up_bytes.len() as u64],
                context: "matmul_fused_swiglu_q8_1_row_tiled: w_up_bytes too small".to_string(),
            });
        }
    }
    let n_blocks_per_tok = in_dim / 32;
    if let Some(xp) = x_pair_in {
        let needed_xp = (seq_len / 2)
            .checked_mul(n_blocks_per_tok)
            .ok_or_else(|| {
                GeruError::Custom("matmul_fused_swiglu_q8_1_row_tiled: x_pair_in size overflow".to_string())
            })?;
        if xp.len() < needed_xp {
            return Err(GeruError::DimensionMismatch {
                expected: vec![needed_xp as u64],
                actual: vec![xp.len() as u64],
                context: "matmul_fused_swiglu_q8_1_row_tiled: x_pair_in too small".to_string(),
            });
        }
    }
    if let Some(q) = q8_1_in {
        let needed_q = seq_len
            .checked_mul(n_blocks_per_tok)
            .ok_or_else(|| {
                GeruError::Custom("matmul_fused_swiglu_q8_1_row_tiled: q8_1_in size overflow".to_string())
            })?;
        if q.len() < needed_q {
            return Err(GeruError::DimensionMismatch {
                expected: vec![needed_q as u64],
                actual: vec![q.len() as u64],
                context: "matmul_fused_swiglu_q8_1_row_tiled: q8_1_in too small".to_string(),
            });
        }
    }
    let needs_normed = (!pair_lane_guaranteed && !fallback_uses_q8_1)
        || matches!(effective_ggml, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16);
    if needs_normed {
        let needed_normed = seq_len
            .checked_mul(in_dim)
            .ok_or_else(|| {
                GeruError::Custom("matmul_fused_swiglu_q8_1_row_tiled: normed size overflow".to_string())
            })?;
        if normed.len() < needed_normed {
            return Err(GeruError::DimensionMismatch {
                expected: vec![needed_normed as u64],
                actual: vec![normed.len() as u64],
                context: "matmul_fused_swiglu_q8_1_row_tiled: normed too small".to_string(),
            });
        }
    }

    const CHUNK_TOKENS: usize = 64;
    const CHUNK_SCRATCH_ELEMS: usize = MC * CHUNK_TOKENS;

    #[cfg(target_arch = "x86_64")]
    let has_vnni512 = super::isa::has_avx512vnni_vl();
    #[cfg(not(target_arch = "x86_64"))]
    let has_vnni512 = false;
    let swiglu_corr: Option<Vec<f32>> = if rowq8_gate.is_some() || rowq8_up.is_some() {
        x_pair_in.map(|xp| {
            let n_groups = seq_len.div_ceil(8);
            let mut corr = vec![0.0f32; n_groups * 8];
            for g in 0..n_groups {
                let p_off = (g * 4) * n_blocks_per_tok;
                if p_off + 4 * n_blocks_per_tok <= xp.len() {
                    let c8 = compute_pair_corr_8t_with_isa(
                        &xp[p_off..p_off + n_blocks_per_tok],
                        &xp[p_off + n_blocks_per_tok..p_off + 2 * n_blocks_per_tok],
                        &xp[p_off + 2 * n_blocks_per_tok..p_off + 3 * n_blocks_per_tok],
                        &xp[p_off + 3 * n_blocks_per_tok..p_off + 4 * n_blocks_per_tok],
                        has_vnni512,
                    );
                    corr[g * 8..(g + 1) * 8].copy_from_slice(&c8);
                }
            }
            corr
        })
    } else {
        None
    };
    let swiglu_corr_ref = swiglu_corr.as_deref();

    // Pre-compute per-block zero-point offsets (`128.0 * dx * sum(x_q)`)
    // ONCE per SwiGLU call into reusable `block_corr_scratch` (0 runtime heap allocations),
    // or skip entirely when already fused into `residual_add_pre_ffn_norm` (`bcorr_precomputed`).
    let mut owned_bcorr: Vec<f32> = Vec::new();
    let swiglu_bcorr_ref: Option<&[f32]> = if (blockq8_gate.is_some() || blockq8_up.is_some()) && x_pair_in.is_some() {
        let xp = x_pair_in.unwrap();
        let n_groups = seq_len.div_ceil(8);
        let needed_bcorr = n_groups
            .checked_mul(n_blocks_per_tok)
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(|| {
                GeruError::Custom("matmul_fused_swiglu_q8_1_row_tiled: block_corr size overflow".to_string())
            })?;
        let dst_vec = match block_corr_scratch {
            Some(s) => s,
            None => &mut owned_bcorr,
        };
        if bcorr_precomputed && dst_vec.len() >= needed_bcorr {
            Some(&dst_vec[..needed_bcorr])
        } else {
            if dst_vec.len() < needed_bcorr {
                dst_vec.resize(needed_bcorr, 0.0f32);
            }
            let dst = &mut dst_vec[..needed_bcorr];
            let workers = if num_threads > 1 && n_groups >= 16 && n_groups * n_blocks_per_tok >= 2048 {
                global_thread_pool()
                    .effective_worker_count(num_threads)
                    .min(MAX_STACK_TASKS)
                    .min(n_groups)
            } else {
                1
            };
            if workers <= 1 {
                for g in 0..n_groups {
                    let p_off = (g * 4) * n_blocks_per_tok;
                    if p_off + 4 * n_blocks_per_tok <= xp.len() {
                        compute_block_corr_8t_with_isa(
                            &xp[p_off..p_off + n_blocks_per_tok],
                            &xp[p_off + n_blocks_per_tok..p_off + 2 * n_blocks_per_tok],
                            &xp[p_off + 2 * n_blocks_per_tok..p_off + 3 * n_blocks_per_tok],
                            &xp[p_off + 3 * n_blocks_per_tok..p_off + 4 * n_blocks_per_tok],
                            &mut dst[g * n_blocks_per_tok * 8..(g + 1) * n_blocks_per_tok * 8],
                            has_vnni512,
                        );
                    }
                }
            } else {
                let next_group = AtomicUsize::new(0);
                let dst_base = dst.as_mut_ptr() as usize;
                let mut tasks: [Option<_>; MAX_STACK_TASKS] = std::array::from_fn(|_| None);
                for slot in tasks.iter_mut().take(workers) {
                    let next_group_ref = &next_group;
                    *slot = Some(move || {
                        let dp = dst_base as *mut f32;
                        loop {
                            let g = next_group_ref.fetch_add(1, Ordering::Relaxed);
                            if g >= n_groups {
                                break;
                            }
                            let p_off = (g * 4) * n_blocks_per_tok;
                            if p_off + 4 * n_blocks_per_tok <= xp.len() {
                                // SAFETY: disjoint `[g * nb * 8 .. (g + 1) * nb * 8)` (`>= 256 B`, 64 B aligned) per group `g`.
                                let g_dst = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        dp.add(g * n_blocks_per_tok * 8),
                                        n_blocks_per_tok * 8,
                                    )
                                };
                                compute_block_corr_8t_with_isa(
                                    &xp[p_off..p_off + n_blocks_per_tok],
                                    &xp[p_off + n_blocks_per_tok..p_off + 2 * n_blocks_per_tok],
                                    &xp[p_off + 2 * n_blocks_per_tok..p_off + 3 * n_blocks_per_tok],
                                    &xp[p_off + 3 * n_blocks_per_tok..p_off + 4 * n_blocks_per_tok],
                                    g_dst,
                                    has_vnni512,
                                );
                            }
                        }
                    });
                }
                global_thread_pool().execute_batch_scoped_slice(&mut tasks[..workers])?;
            }
            Some(&*dst)
        }
    } else {
        None
    };

    let use_avx2_fma = has_avx2() && has_fma();
    #[cfg(target_arch = "x86_64")]
    let use_avx512_swiglu = has_avx512f() && has_avx512bw() && has_avx512vl() && has_fma();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512_swiglu = false;
    if num_threads <= 1 || out_dim < 64 {
        let mut run_single =
            |local_gate: &mut [f32], local_up: &mut [f32]| -> Result<(), GeruError> {
            for tile_idx in 0..total_tiles {
                let r_base = tile_idx * MC;

                for p_start in (0..seq_len).step_by(CHUNK_TOKENS) {
                    let p_chunk = (seq_len - p_start).min(CHUNK_TOKENS);
                    let p_blocks_4 = p_chunk / 4;
                    let norm_start = (p_start * in_dim).min(normed.len());
                    let norm_end = ((p_start + p_chunk) * in_dim).min(normed.len());
                    let chunk_normed = &normed[norm_start..norm_end];
                    let chunk_q8_1 = q8_1_in.map(|q| {
                        let s = (p_start * n_blocks_per_tok).min(q.len());
                        let e = ((p_start + p_chunk) * n_blocks_per_tok).min(q.len());
                        &q[s..e]
                    });
                    let chunk_x_pairs = x_pair_in.map(|xp| {
                        let s = ((p_start / 2) * n_blocks_per_tok).min(xp.len());
                        let e = (((p_start + p_chunk) / 2) * n_blocks_per_tok).min(xp.len());
                        &xp[s..e]
                    });
                    let chunk_corr = swiglu_corr_ref.map(|c| {
                        let s = p_start.min(c.len());
                        let e = (p_start + p_chunk).min(c.len());
                        &c[s..e]
                    });
                    let chunk_bcorr = swiglu_bcorr_ref.map(|bc| {
                        let s = ((p_start / 8) * n_blocks_per_tok * 8).min(bc.len());
                        let e = ((p_start + p_chunk).div_ceil(8) * n_blocks_per_tok * 8).min(bc.len());
                        &bc[s..e]
                    });
                    let chunk_gate = &mut local_gate[..p_chunk * MC];
                    let chunk_up = &mut local_up[..p_chunk * MC];

                    let gate_buf = DisjointOutputBuffer {
                        ptr: chunk_gate.as_mut_ptr(),
                        len: chunk_gate.len(),
                    };
                    let up_buf = DisjointOutputBuffer {
                        ptr: chunk_up.as_mut_ptr(),
                        len: chunk_up.len(),
                    };

                    match chunk_x_pairs {
                        Some(x_pairs_chunk)
                            if !force_two_pass_pair_lane
                                && gateup_single_pass_lane_eligible(effective_ggml, p_chunk, in_dim, MC) =>
                        {
                            matmul_fused_gateup_pair_single_pass_chunk(
                                w_gate_bytes,
                                w_up_bytes,
                                row_bytes_gate,
                                row_bytes_up,
                                in_dim,
                                MC,
                                p_chunk,
                                n_blocks_per_tok,
                                x_pairs_chunk,
                                rowq8_gate,
                                rowq8_up,
                                chunk_corr,
                                blockq8_gate,
                                blockq8_up,
                                chunk_bcorr,
                                gate_buf,
                                up_buf,
                                r_base,
                            )
                        }
                        _ => {
                            compute_gemm_tile_ext(
                                r_base,
                                r_base + MC,
                                w_gate_bytes,
                                row_bytes_gate,
                                effective_ggml,
                                in_dim,
                                MC,
                                p_chunk,
                                p_blocks_4,
                                chunk_normed,
                                chunk_q8_1,
                                chunk_x_pairs,
                                gate_buf,
                                0,
                                None,
                                false,
                                None,
                                None,
                                rowq8_gate,
                                chunk_corr,
                                blockq8_gate,
                                chunk_bcorr,
                            )?;

                            compute_gemm_tile_ext(
                                r_base,
                                r_base + MC,
                                w_up_bytes,
                                row_bytes_up,
                                effective_ggml,
                                in_dim,
                                MC,
                                p_chunk,
                                p_blocks_4,
                                chunk_normed,
                                chunk_q8_1,
                                chunk_x_pairs,
                                up_buf,
                                0,
                                None,
                                false,
                                None,
                                None,
                                rowq8_up,
                                chunk_corr,
                                blockq8_up,
                                chunk_bcorr,
                            )
                        }
                    }?;
                    if let Some(pairs) = pair_out.as_mut() {
                        // Pair mode: identical quantization, pair layout.
                        // SAFETY: `(p_start / 2) * total_tiles + tile_idx < pairs.len()`, disjoint per `(p_start, tile_idx)`.
                        let chunk_pairs_ptr = unsafe { pairs.as_mut_ptr().add((p_start / 2) * total_tiles) };
                        if use_avx512_swiglu {
                            #[cfg(target_arch = "x86_64")]
                            // SAFETY: `use_avx512_swiglu` verified AVX-512F+BW+VL+FMA and slice bounds match `(p_chunk / 2) * 64`.
                            unsafe {
                                fused_swiglu_32_rows_to_q8_1_pair_batch_avx512(
                                    chunk_gate,
                                    chunk_up,
                                    chunk_pairs_ptr,
                                    p_chunk / 2,
                                    total_tiles,
                                    tile_idx,
                                );
                            }
                        } else if use_avx2_fma {
                            #[cfg(target_arch = "x86_64")]
                            // SAFETY: raw intrinsic ops on slice-derived pointers; bounds follow the kernel contract documented at the enclosing safe function.
                            unsafe {
                                fused_swiglu_32_rows_to_q8_1_pair_batch_avx2(
                                    chunk_gate,
                                    chunk_up,
                                    chunk_pairs_ptr,
                                    p_chunk / 2,
                                    total_tiles,
                                    tile_idx,
                                );
                            }
                        } else {
                            for p_idx in 0..(p_chunk / 2) {
                                let mut act_a = [0.0f32; 32];
                                let mut act_b = [0.0f32; 32];
                                for c in 0..32 {
                                    let gg_v = chunk_gate[p_idx * 2 * MC + c];
                                    let uu_v = chunk_up[p_idx * 2 * MC + c];
                                    act_a[c] = gg_v / (1.0 + (-gg_v).exp()) * uu_v;
                                    let gg_v2 = chunk_gate[(p_idx * 2 + 1) * MC + c];
                                    let uu_v2 = chunk_up[(p_idx * 2 + 1) * MC + c];
                                    act_b[c] = gg_v2 / (1.0 + (-gg_v2).exp()) * uu_v2;
                                }
                                let blk = &mut pairs[(p_start / 2 + p_idx) * total_tiles + tile_idx];
                                quantize_pair_block_q8_1_scalar(&act_a, &act_b, blk);
                            }
                        }
                    } else if use_avx512_swiglu {
                        #[cfg(target_arch = "x86_64")]
                        // SAFETY: `use_avx512_swiglu` verified AVX-512F+BW+VL+FMA and slice bounds match `p_chunk * 32`.
                        unsafe {
                            let chunk_q_out = q8_1_out.as_mut_ptr().add(p_start * total_tiles);
                            fused_swiglu_32_rows_to_q8_1_batch_avx512(
                                chunk_gate,
                                chunk_up,
                                chunk_q_out,
                                total_tiles,
                                tile_idx,
                                p_chunk,
                            );
                        }
                    } else if use_avx2_fma {
                        #[cfg(target_arch = "x86_64")]
                        // SAFETY: raw intrinsic ops on slice-derived pointers; bounds follow the kernel contract documented at the enclosing safe function.
                        unsafe {
                            let chunk_q_out = q8_1_out.as_mut_ptr().add(p_start * total_tiles);
                            fused_swiglu_32_rows_to_q8_1_batch_avx2(
                                chunk_gate,
                                chunk_up,
                                chunk_q_out,
                                total_tiles,
                                tile_idx,
                                p_chunk,
                            );
                        }
                    } else {
                        // Scalar fallback: identical math to the AVX2 kernel through
                        // `quantize_row_q8_1_scalar` semantics.
                        for p in 0..p_chunk {
                            let g = &chunk_gate[p * MC..(p + 1) * MC];
                            let u = &chunk_up[p * MC..(p + 1) * MC];
                            let mut act = [0.0f32; 32];
                            for c in 0..32 {
                                let gg = g[c];
                                act[c] = gg / (1.0 + (-gg).exp()) * u[c];
                            }
                            let blk = &mut q8_1_out[(p_start + p) * total_tiles + tile_idx];
                            quantize_row_q8_1_scalar(&act, std::slice::from_mut(blk));
                        }
                    }
                }
            }
            Ok(())
        };

        let mut local_gate = [0.0f32; CHUNK_SCRATCH_ELEMS];
        let mut local_up = [0.0f32; CHUNK_SCRATCH_ELEMS];
        return run_single(&mut local_gate, &mut local_up);
    } else {
        let total_gateup_weight_bytes = 2usize.saturating_mul(out_dim).saturating_mul(in_dim);
        let wave_tokens = if pair_out.is_some() && total_gateup_weight_bytes <= 8 * 1024 * 1024 && seq_len >= 256 {
            256
        } else {
            seq_len
        };
        let n_waves = seq_len.div_ceil(wave_tokens);
        let total_work = n_waves * total_tiles;

        let next_work = AtomicUsize::new(0);
        let err_slot = Mutex::new(None);
        // Align task count with the actual pool size.
        let num_threads =
            global_thread_pool().effective_worker_count(num_threads).min(MAX_STACK_TASKS);
        let mut tasks: [Option<_>; MAX_STACK_TASKS] = std::array::from_fn(|_| None);
        let mut task_count = 0usize;
        let q_ptr = q8_1_out.as_mut_ptr() as usize;
        let (pair_ptr, pair_ptr_null) = match pair_out.as_mut() {
            Some(p) => (p.as_mut_ptr() as usize, false),
            None => (0usize, true),
        };

        for _ in 0..num_threads {
            let next_work_ref = &next_work;
            let err_ref = &err_slot;

            tasks[task_count] = Some(move || {
                let q_out = q_ptr as *mut BlockQ8_1;

                let run_worker = |local_gate: &mut [f32], local_up: &mut [f32]| {
                    loop {
                        let work_idx = next_work_ref.fetch_add(1, Ordering::Relaxed);
                        if work_idx >= total_work {
                            break;
                        }
                        let wave_idx = work_idx / total_tiles;
                        let tile_idx = work_idx % total_tiles;
                        let wave_start = wave_idx * wave_tokens;
                        let wave_end = (wave_start + wave_tokens).min(seq_len);
                        let r_base = tile_idx * MC;

                        for p_start in (wave_start..wave_end).step_by(CHUNK_TOKENS) {
                            let p_chunk = (wave_end - p_start).min(CHUNK_TOKENS);
                            let p_blocks_4 = p_chunk / 4;
                            let norm_start = (p_start * in_dim).min(normed.len());
                            let norm_end = ((p_start + p_chunk) * in_dim).min(normed.len());
                            let chunk_normed = &normed[norm_start..norm_end];
                            let chunk_q8_1 = q8_1_in.map(|q| {
                                let s = (p_start * n_blocks_per_tok).min(q.len());
                                let e = ((p_start + p_chunk) * n_blocks_per_tok).min(q.len());
                                &q[s..e]
                            });
                            let chunk_x_pairs = x_pair_in.map(|xp| {
                                let s = ((p_start / 2) * n_blocks_per_tok).min(xp.len());
                                let e = (((p_start + p_chunk) / 2) * n_blocks_per_tok).min(xp.len());
                                &xp[s..e]
                            });
                            let chunk_corr = swiglu_corr_ref.map(|c| {
                                let s = p_start.min(c.len());
                                let e = (p_start + p_chunk).min(c.len());
                                &c[s..e]
                            });
                            let chunk_bcorr = swiglu_bcorr_ref.map(|bc| {
                                let s = ((p_start / 8) * n_blocks_per_tok * 8).min(bc.len());
                                let e = ((p_start + p_chunk).div_ceil(8) * n_blocks_per_tok * 8).min(bc.len());
                                &bc[s..e]
                            });
                            let chunk_gate = &mut local_gate[..p_chunk * MC];
                            let chunk_up = &mut local_up[..p_chunk * MC];

                            let gate_buf = DisjointOutputBuffer {
                                ptr: chunk_gate.as_mut_ptr(),
                                len: chunk_gate.len(),
                            };
                            let up_buf = DisjointOutputBuffer {
                                ptr: chunk_up.as_mut_ptr(),
                                len: chunk_up.len(),
                            };

                            let b1_err = match chunk_x_pairs {
                                Some(x_pairs_chunk)
                                    if !force_two_pass_pair_lane
                                        && gateup_single_pass_lane_eligible(effective_ggml, p_chunk, in_dim, MC) =>
                                {
                                    matmul_fused_gateup_pair_single_pass_chunk(
                                        w_gate_bytes,
                                        w_up_bytes,
                                        row_bytes_gate,
                                        row_bytes_up,
                                        in_dim,
                                        MC,
                                        p_chunk,
                                        n_blocks_per_tok,
                                        x_pairs_chunk,
                                        rowq8_gate,
                                        rowq8_up,
                                        chunk_corr,
                                        blockq8_gate,
                                        blockq8_up,
                                        chunk_bcorr,
                                        gate_buf,
                                        up_buf,
                                        r_base,
                                    )
                                }
                                _ => {
                                    let gate = compute_gemm_tile_ext(
                                    r_base,
                                    r_base + MC,
                                    w_gate_bytes,
                                    row_bytes_gate,
                                    effective_ggml,
                                    in_dim,
                                    MC,
                                    p_chunk,
                                    p_blocks_4,
                                    chunk_normed,
                                    chunk_q8_1,
                                    chunk_x_pairs,
                                    gate_buf,
                                    0,
                                    None,
                                    false,
                                    None,
                                    None,
                                    rowq8_gate,
                                    chunk_corr,
                                    blockq8_gate,
                                    chunk_bcorr,
                                );
                                if let Err(e) = gate {
                                    Err(e)
                                } else {
                                    compute_gemm_tile_ext(
                                        r_base,
                                        r_base + MC,
                                        w_up_bytes,
                                        row_bytes_up,
                                        effective_ggml,
                                        in_dim,
                                        MC,
                                        p_chunk,
                                        p_blocks_4,
                                        chunk_normed,
                                        chunk_q8_1,
                                        chunk_x_pairs,
                                        up_buf,
                                        0,
                                        None,
                                        false,
                                        None,
                                        None,
                                        rowq8_up,
                                        chunk_corr,
                                        blockq8_up,
                                        chunk_bcorr,
                                    )
                                }
                                }
                            };
                            if let Err(e) = b1_err {
                                *err_ref.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(e);
                                break;
                            }

                            if !pair_ptr_null {
                                // Pair mode: identical quantization, pair layout.
                                // SAFETY: `(p_start / 2) * total_tiles + tile_idx < pair_len`, disjoint per `(p_start, tile_idx)` worker task.
                                let chunk_pairs_ptr = unsafe { (pair_ptr as *mut BlockQ8_1Pair).add((p_start / 2) * total_tiles) };
                                if use_avx512_swiglu {
                                    #[cfg(target_arch = "x86_64")]
                                    // SAFETY: `use_avx512_swiglu` verified AVX-512F+BW+VL+FMA and slice bounds match `(p_chunk / 2) * 64`.
                                    unsafe {
                                        fused_swiglu_32_rows_to_q8_1_pair_batch_avx512(
                                            chunk_gate,
                                            chunk_up,
                                            chunk_pairs_ptr,
                                            p_chunk / 2,
                                            total_tiles,
                                            tile_idx,
                                        );
                                    }
                                } else if use_avx2_fma {
                                    #[cfg(target_arch = "x86_64")]
                                    // SAFETY: raw intrinsic ops on slice-derived pointers; bounds follow the kernel contract documented at the enclosing safe function.
                                    unsafe {
                                        fused_swiglu_32_rows_to_q8_1_pair_batch_avx2(
                                            chunk_gate,
                                            chunk_up,
                                            chunk_pairs_ptr,
                                            p_chunk / 2,
                                            total_tiles,
                                            tile_idx,
                                        );
                                    }
                                } else {
                                    for p_idx in 0..(p_chunk / 2) {
                                        let mut act_a = [0.0f32; 32];
                                        let mut act_b = [0.0f32; 32];
                                        for c in 0..32 {
                                            let gg_v = chunk_gate[p_idx * 2 * MC + c];
                                            let uu_v = chunk_up[p_idx * 2 * MC + c];
                                            act_a[c] = gg_v / (1.0 + (-gg_v).exp()) * uu_v;
                                            let gg_v2 = chunk_gate[(p_idx * 2 + 1) * MC + c];
                                            let uu_v2 = chunk_up[(p_idx * 2 + 1) * MC + c];
                                            act_b[c] = gg_v2 / (1.0 + (-gg_v2).exp()) * uu_v2;
                                        }
                                        // SAFETY: `(p_start / 2 + p_idx) * total_tiles + tile_idx` is disjoint per worker tile.
                                        let blk = unsafe {
                                            &mut *(pair_ptr as *mut BlockQ8_1Pair)
                                                .add((p_start / 2 + p_idx) * total_tiles + tile_idx)
                                        };
                                        quantize_pair_block_q8_1_scalar(&act_a, &act_b, blk);
                                    }
                                }
                            } else if use_avx512_swiglu {
                                #[cfg(target_arch = "x86_64")]
                                // SAFETY: `use_avx512_swiglu` verified AVX-512F+BW+VL+FMA and slice bounds match `p_chunk * 32`.
                                unsafe {
                                    let chunk_q_out = q_out.add(p_start * total_tiles);
                                    fused_swiglu_32_rows_to_q8_1_batch_avx512(
                                        chunk_gate,
                                        chunk_up,
                                        chunk_q_out,
                                        total_tiles,
                                        tile_idx,
                                        p_chunk,
                                    );
                                }
                            } else if use_avx2_fma {
                                #[cfg(target_arch = "x86_64")]
                                // SAFETY: raw intrinsic ops on slice-derived pointers; bounds follow the kernel contract documented at the enclosing safe function.
                                unsafe {
                                    let chunk_q_out = q_out.add(p_start * total_tiles);
                                    fused_swiglu_32_rows_to_q8_1_batch_avx2(
                                        chunk_gate,
                                        chunk_up,
                                        chunk_q_out,
                                        total_tiles,
                                        tile_idx,
                                        p_chunk,
                                    );
                                }
                            } else {
                                for p in 0..p_chunk {
                                    let g = &chunk_gate[p * MC..(p + 1) * MC];
                                    let u = &chunk_up[p * MC..(p + 1) * MC];
                                    let mut act = [0.0f32; 32];
                                    for c in 0..32 {
                                        let gg = g[c];
                                        act[c] = gg / (1.0 + (-gg).exp()) * u[c];
                                    }
                                    // SAFETY: raw intrinsic ops on slice-derived pointers; bounds follow the kernel contract documented at the enclosing safe function.
                                    let blk = unsafe { &mut *q_out.add((p_start + p) * total_tiles + tile_idx) };
                                    quantize_row_q8_1_scalar(&act, std::slice::from_mut(blk));
                                }
                            }
                        }
                    }
                };

                // Technique 8.1: Stack scratch strictly pinned in Zen 4 32 KB L1D cache.
                let mut local_gate = [0.0f32; CHUNK_SCRATCH_ELEMS];
                let mut local_up = [0.0f32; CHUNK_SCRATCH_ELEMS];
                run_worker(&mut local_gate, &mut local_up);
            });
            task_count += 1;
        }

        global_thread_pool().execute_batch_scoped_slice(&mut tasks[..task_count])?;

        if let Some(err) = err_slot.into_inner().unwrap_or_else(|p| p.into_inner()) {
            return Err(err);
        }
    }

    Ok(())
}
