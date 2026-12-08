// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! High-level Grouped-Query Attention (GQA) execution and attention masking.

use crate::error::GeruError;
use crate::kernels::vec_dot_f32;

use super::head_major_bf16::{kv_hm_stride_toks};
#[cfg(target_arch = "x86_64")]
use super::head_major_bf16::{evaluate_hm_bf16_flash_attention_block_hd128};
#[cfg(target_arch = "x86_64")]
use super::head_major_f16::{evaluate_hm_f16_k_flash_attention_block_hd128};
#[cfg(target_arch = "x86_64")]
use super::head_major_f32::{evaluate_hm_f32_flash_attention_block_hd128};
use super::layout::{KvLayout};
use super::tiled_gqa::{evaluate_tiled_gqa_flash_attention_block_with_isa, TiledGqaIsa};

// Attention Masks

/// Attention mask configuration governing token visibility.
#[derive(Debug, Clone, PartialEq)]
pub enum AttentionMask {
    /// Standard autoregressive causal mask: `t <= p`.
    Causal,
    /// Bidirectional mask: all tokens attend to all tokens (`t, p in 0..N`).
    Bidirectional,
    /// Branched Causal mask for Single-Pass Late Chunking:
    /// - Document tokens attend causally (`t <= p`) but ignore intermediate virtual EOS tokens.
    /// - Each virtual EOS attends to all preceding document tokens up to its chunk boundary.
    BranchedCausal {
        /// Sorted list of token positions designated as virtual EOS boundary markers.
        chunk_eos_positions: Vec<usize>,
    },
}

impl Default for AttentionMask {
    fn default() -> Self {
        AttentionMask::Causal
    }
}

impl AttentionMask {
    /// Returns `true` if query token at position `q_pos` is permitted to attend to
    /// key/value token at position `kv_pos`.
    #[inline]
    pub fn is_allowed(&self, q_pos: usize, kv_pos: usize) -> bool {
        match self {
            AttentionMask::Bidirectional => true,
            AttentionMask::Causal => kv_pos <= q_pos,
            AttentionMask::BranchedCausal { chunk_eos_positions } => {
                // Future tokens are never accessible
                if kv_pos > q_pos {
                    return false;
                }
                // Self-attention is always allowed
                if q_pos == kv_pos {
                    return true;
                }
                // kv_pos < q_pos:
                // Intermediate virtual EOS markers are ignored by other tokens (binary search on sorted boundaries)
                chunk_eos_positions.binary_search(&kv_pos).is_err()
            }
        }
    }
}

// Sink-Debiased Token Attribution Extraction

/// Computes sink-debiased attention weights from the raw final-token attention distribution.
///
/// In modern causal LLMs, Position 0 acts as an attention sink absorbing 30%-80% of total
/// attention mass regardless of semantic relevance. By zeroing position 0 and re-normalizing
/// the remaining document tokens `1..N` so their sum equals `1.0`, we obtain true
/// intrinsic attribution scores for Stage-2 re-ranking.
pub fn compute_sink_debiased_weights(raw_weights: &[f32]) -> Vec<f32> {
    let len = raw_weights.len();
    if len == 0 {
        return Vec::new();
    }
    if len == 1 {
        return vec![1.0];
    }

    let mut debiased = vec![0.0f32; len];
    let tail_sum: f32 = raw_weights[1..].iter().sum();

    if tail_sum > 1e-12 {
        let inv_tail = 1.0 / tail_sum;
        for t in 1..len {
            debiased[t] = raw_weights[t] * inv_tail;
        }
    } else {
        // Uniform fallback if all attention was strictly absorbed by sink
        let uniform = 1.0 / ((len - 1) as f32);
        for t in 1..len {
            debiased[t] = uniform;
        }
    }

    debiased[0] = 0.0;
    debiased
}

// Grouped-Query Attention (GQA) Engine

/// Executes Multi-Head Grouped-Query Attention (GQA) over query activations and KV cache.
///
/// Arguments:
/// - `q_buf`: Query tensor of shape `[seq_len, n_heads * head_dim]`.
/// - `k_cache`: Key cache tensor of shape `[kv_len, n_kv_heads * head_dim]`.
/// - `v_cache`: Value cache tensor of shape `[kv_len, n_kv_heads * head_dim]`.
/// - `seq_len`: Number of active query tokens.
/// - `kv_len`: Number of active key/value tokens.
/// - `n_heads`: Number of query heads `H_q`.
/// - `n_kv_heads`: Number of key/value heads `H_kv`.
/// - `head_dim`: Per-head dimensionality `d_head`.
/// - `mask`: Attention mask controlling query-to-key visibility.
/// - `out_attn`: Output activation buffer of shape `[seq_len, n_heads * head_dim]`.
/// - `record_last_layer_weights`: If `true`, extracts and returns sink-debiased attention
///   weights for the final token (`p = seq_len - 1`) across KV positions `0..kv_len`.
///
/// GQA Head Mapping:
/// Each query head `h in 0..H_q` maps to KV head `h_kv = h / (H_q / H_kv)`.
///
/// Scaled Dot Product:
/// `s_{p, t} = dot(q_{p, h}, k_{t, h_kv}) / sqrt(head_dim)`
///
/// Numerically Stable Softmax:
/// `alpha_{p, t} = exp(s_{p, t} - max_s) / sum_tau exp(s_{p, tau} - max_s)`
///
/// Value Accumulation:
/// `a_{p, h} = sum_t alpha_{p, t} * v_{t, h_kv}`
/// Executes Multi-Head Grouped-Query Attention (GQA) over query activations and KV cache
/// with optional custom sequence positions for queries (e.g. for N=K late chunking or suffix caching).
pub fn execute_gqa_attention_with_positions(
    q_buf: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    seq_len: usize,
    kv_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    mask: &AttentionMask,
    q_positions: Option<&[usize]>,
    out_attn: &mut [f32],
    record_last_layer_weights: bool,
    num_threads: usize,
) -> Result<Option<Vec<f32>>, GeruError> {
    execute_gqa_attention_with_positions_layout(
        q_buf,
        k_cache,
        v_cache,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        mask,
        q_positions,
        out_attn,
        record_last_layer_weights,
        num_threads,
        KvLayout::TokenMajor,
    )
}

/// Executes Grouped-Query Attention directly over pre-packed BF16 Queries (`[seq_len, n_heads * 128]`),
/// Head-Major BF16 Keys (`[n_kv_heads, kv_len, 128]`), and Head-Major FP32 Values (`[n_kv_heads, kv_len, 128]`).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub fn execute_gqa_attention_head_major_bf16_hd128(
    q_bf16: &[u16],
    k_hm_bf16: &[u16],
    v_hm_f32: &[f32],
    seq_len: usize,
    kv_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    mask: &AttentionMask,
    q_positions: Option<&[usize]>,
    out_attn: &mut [f32],
    num_threads: usize,
) -> Result<(), GeruError> {
    if seq_len == 0 || kv_len == 0 {
        return Ok(());
    }
    if !(crate::kernels::has_avx512bf16()
        && crate::kernels::has_avx512f()
        && crate::kernels::has_avx512vl()
        && crate::kernels::has_avx512bw()
        && crate::kernels::has_avx512dq()
        && crate::kernels::has_fma())
    {
        return Err(GeruError::Custom(
            "execute_gqa_attention_head_major_bf16_hd128 requires AVX-512BF16 + AVX-512F/VL/BW/DQ + FMA".to_string(),
        ));
    }
    const HEAD_DIM: usize = 128;
    if n_heads == 0 || n_kv_heads == 0 || n_heads % n_kv_heads != 0 {
        return Err(GeruError::Custom(
            "Invalid GQA head counts for execute_gqa_attention_head_major_bf16_hd128".to_string(),
        ));
    }
    if let Some(pos) = q_positions {
        if pos.len() < seq_len {
            return Err(GeruError::DimensionMismatch {
                expected: vec![seq_len as u64],
                actual: vec![pos.len() as u64],
                context: "q_positions length must be >= seq_len".to_string(),
            });
        }
    }

    let q_dim = n_heads
        .checked_mul(HEAD_DIM)
        .ok_or_else(|| GeruError::Custom("HM-BF16 q_dim overflow".into()))?;
    let kv_stride = kv_hm_stride_toks(kv_len);
    let expected_q_len = seq_len
        .checked_mul(q_dim)
        .ok_or_else(|| GeruError::Custom("HM-BF16 expected_q_len overflow".into()))?;
    let expected_kv_len = n_kv_heads
        .checked_mul(kv_stride)
        .and_then(|v| v.checked_mul(HEAD_DIM))
        .ok_or_else(|| GeruError::Custom("HM-BF16 expected_kv_len overflow".into()))?;
    if q_bf16.len() < expected_q_len
        || k_hm_bf16.len() < expected_kv_len
        || v_hm_f32.len() < expected_kv_len
        || out_attn.len() < expected_q_len
    {
        return Err(GeruError::DimensionMismatch {
            expected: vec![expected_q_len as u64, expected_kv_len as u64],
            actual: vec![
                q_bf16.len().min(out_attn.len()) as u64,
                k_hm_bf16.len().min(v_hm_f32.len()) as u64,
            ],
            context: "Head-Major BF16/FP32 GQA buffer too small".to_string(),
        });
    }

    let gqa_ratio = n_heads / n_kv_heads;
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let is_causal = match mask {
        AttentionMask::Causal => true,
        AttentionMask::Bidirectional => false,
        other => {
            return Err(GeruError::Custom(format!(
                "execute_gqa_attention_head_major_bf16_hd128 only supports Causal or Bidirectional masks (got {:?})",
                other
            )));
        }
    };
    let tok_group = if matches!(gqa_ratio, 1 | 2 | 4) {
        8 / gqa_ratio
    } else {
        1
    };
    let chunks_per_kv = if tok_group > 1 { 1 } else { (gqa_ratio + 7) / 8 };
    let tok_blocks = seq_len.div_ceil(tok_group);
    let total_work_items = tok_blocks * n_kv_heads * chunks_per_kv;
    let total_units = seq_len * n_heads;

    // Parallelize both multi-token passes (`total_units >= 32`) AND sliced `N=1` final-layer
    // passes (`seq_len = 1, n_kv_heads = 8`, e.g. Harrier `16 * 512 = 8,192`) across all workers
    // with unit-granularity Longest-Processing-Time-First (`chunk = 1`) dynamic work-stealing.
    if num_threads > 1
        && total_work_items >= 2
        && (total_units >= 32 || total_units.saturating_mul(kv_len) >= 1024)
    {
        let q_base_addr = q_bf16.as_ptr() as usize;
        let k_base_addr = k_hm_bf16.as_ptr() as usize;
        let v_base_addr = v_hm_f32.as_ptr() as usize;
        let out_base_addr = out_attn.as_mut_ptr() as usize;
        let threads = num_threads
            .min(total_work_items)
            .min(crate::kernels::global_thread_pool().size())
            .min(crate::kernels::MAX_STACK_TASKS)
            .max(1);
        let next_item = std::sync::atomic::AtomicUsize::new(0);
        let next_item_ref = &next_item;
        let kv_chunks = n_kv_heads * chunks_per_kv;

        let mut tasks: [Option<_>; crate::kernels::MAX_STACK_TASKS] = std::array::from_fn(|_| None);
        let mut task_count = 0usize;
        for _ in 0..threads {
            tasks[task_count] = Some(move || {
                let q_ptr_base = q_base_addr as *const u16;
                let k_ptr_base = k_base_addr as *const u16;
                let v_ptr_base = v_base_addr as *const f32;
                let out_ptr_base = out_base_addr as *mut f32;

                loop {
                    let item_idx = next_item_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if item_idx >= total_work_items {
                        break;
                    }
                    let tb_raw = item_idx / kv_chunks;
                    let tb = if is_causal { tok_blocks - 1 - tb_raw } else { tb_raw };
                    let rem = item_idx % kv_chunks;
                    let kv_h = rem / chunks_per_kv;
                    let c = rem % chunks_per_kv;

                    let p_base = tb * tok_group;
                    let n_toks = (seq_len - p_base).min(tok_group);

                    let mut q_ptrs: [*const u16; 8] = [std::ptr::null(); 8];
                    let mut out_ptrs: [*mut f32; 8] = [std::ptr::null_mut(); 8];
                    let mut q_pos_arr = [0usize; 8];
                    let actual_br;

                    if tok_group > 1 {
                        actual_br = n_toks * gqa_ratio;
                        for t_idx in 0..n_toks {
                            let p = p_base + t_idx;
                            let q_pos = q_positions.map_or(p, |pos| pos[p]);
                            for g in 0..gqa_ratio {
                                let slot = t_idx * gqa_ratio + g;
                                let h = kv_h * gqa_ratio + g;
                                let offset = p * q_dim + h * HEAD_DIM;
                                // SAFETY: `p < seq_len` and `h < n_heads` keep `offset + HEAD_DIM` within `q_bf16` and disjoint `out_attn` slices.
                                unsafe {
                                    q_ptrs[slot] = q_ptr_base.add(offset);
                                    out_ptrs[slot] = out_ptr_base.add(offset);
                                }
                                q_pos_arr[slot] = q_pos;
                            }
                        }
                    } else {
                        let p = p_base;
                        let q_pos = q_positions.map_or(p, |pos| pos[p]);
                        let g_start = c * 8;
                        actual_br = (gqa_ratio - g_start).min(8);
                        q_pos_arr = [q_pos; 8];
                        for i in 0..actual_br {
                            let h = kv_h * gqa_ratio + g_start + i;
                            let offset = p * q_dim + h * HEAD_DIM;
                            // SAFETY: `p < seq_len` and `h < n_heads` keep `offset + HEAD_DIM` within `q_bf16` and disjoint `out_attn` slices.
                            unsafe {
                                q_ptrs[i] = q_ptr_base.add(offset);
                                out_ptrs[i] = out_ptr_base.add(offset);
                            }
                        }
                    }

                    // SAFETY: AVX-512BF16+FMA verified; `k_hm_head`/`v_hm_head` cover `kv_len * HEAD_DIM` and `out_ptrs` target disjoint output rows.
                    unsafe {
                        let k_hm_head = k_ptr_base.add(kv_h * kv_stride * HEAD_DIM);
                        let v_hm_head = v_ptr_base.add(kv_h * kv_stride * HEAD_DIM);
                        evaluate_hm_bf16_flash_attention_block_hd128(
                            q_ptrs,
                            out_ptrs,
                            actual_br,
                            k_hm_head,
                            v_hm_head,
                            kv_len,
                            scale,
                            is_causal,
                            q_pos_arr,
                        );
                    }
                }
            });
            task_count += 1;
        }

        crate::kernels::global_thread_pool().execute_batch_scoped_slice(&mut tasks[..task_count])?;
        return Ok(());
    }

    let q_ptr_base = q_bf16.as_ptr();
    let k_ptr_base = k_hm_bf16.as_ptr();
    let v_ptr_base = v_hm_f32.as_ptr();
    let out_ptr_base = out_attn.as_mut_ptr();
    for tb in 0..tok_blocks {
        let p_base = tb * tok_group;
        let n_toks = (seq_len - p_base).min(tok_group);
        for kv_h in 0..n_kv_heads {
            for c in 0..chunks_per_kv {
                let mut q_ptrs: [*const u16; 8] = [std::ptr::null(); 8];
                let mut out_ptrs: [*mut f32; 8] = [std::ptr::null_mut(); 8];
                let mut q_pos_arr = [0usize; 8];
                let actual_br;

                if tok_group > 1 {
                    actual_br = n_toks * gqa_ratio;
                    for t_idx in 0..n_toks {
                        let p = p_base + t_idx;
                        let q_pos = q_positions.map_or(p, |pos| pos[p]);
                        for g in 0..gqa_ratio {
                            let slot = t_idx * gqa_ratio + g;
                            let h = kv_h * gqa_ratio + g;
                            let offset = p * q_dim + h * HEAD_DIM;
                            // SAFETY: `p < seq_len` and `h < n_heads` keep `offset + HEAD_DIM` within `q_bf16` and `out_attn`.
                            unsafe {
                                q_ptrs[slot] = q_ptr_base.add(offset);
                                out_ptrs[slot] = out_ptr_base.add(offset);
                            }
                            q_pos_arr[slot] = q_pos;
                        }
                    }
                } else {
                    let p = p_base;
                    let q_pos = q_positions.map_or(p, |pos| pos[p]);
                    let g_start = c * 8;
                    actual_br = (gqa_ratio - g_start).min(8);
                    q_pos_arr = [q_pos; 8];
                    for i in 0..actual_br {
                        let h = kv_h * gqa_ratio + g_start + i;
                        let offset = p * q_dim + h * HEAD_DIM;
                        // SAFETY: `p < seq_len` and `h < n_heads` keep `offset + HEAD_DIM` within `q_bf16` and `out_attn`.
                        unsafe {
                            q_ptrs[i] = q_ptr_base.add(offset);
                            out_ptrs[i] = out_ptr_base.add(offset);
                        }
                    }
                }

                // SAFETY: AVX-512BF16+FMA verified; `k_hm_head`/`v_hm_head` cover `kv_len * HEAD_DIM` and `out_ptrs` target disjoint output rows.
                unsafe {
                    let k_hm_head = k_ptr_base.add(kv_h * kv_stride * HEAD_DIM);
                    let v_hm_head = v_ptr_base.add(kv_h * kv_stride * HEAD_DIM);
                    evaluate_hm_bf16_flash_attention_block_hd128(
                        q_ptrs,
                        out_ptrs,
                        actual_br,
                        k_hm_head,
                        v_hm_head,
                        kv_len,
                        scale,
                        is_causal,
                        q_pos_arr,
                    );
                }
            }
        }
    }
    Ok(())
}

/// Shared Head-Major GQA dispatcher over FP32 Queries, Head-Major Keys (`K` = `f32` or `u16`),
/// and Head-Major FP32 Values (`head_dim = 128`).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn execute_gqa_attention_head_major_hd128_impl<K: Copy, F>(
    q_buf: &[f32],
    k_hm: &[K],
    v_hm_f32: &[f32],
    seq_len: usize,
    kv_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    mask: &AttentionMask,
    q_positions: Option<&[usize]>,
    out_attn: &mut [f32],
    num_threads: usize,
    label: &str,
    eval_block: F,
) -> Result<(), GeruError>
where
    F: Fn([*const f32; 4], [*mut f32; 4], usize, *const K, *const f32, usize, f32, bool, [usize; 4]) + Sync,
{
    const HEAD_DIM: usize = 128;
    if n_heads == 0 || n_kv_heads == 0 || n_heads % n_kv_heads != 0 {
        return Err(GeruError::Custom(format!(
            "Invalid GQA head counts for {}",
            label
        )));
    }
    if let Some(pos) = q_positions {
        if pos.len() < seq_len {
            return Err(GeruError::DimensionMismatch {
                expected: vec![seq_len as u64],
                actual: vec![pos.len() as u64],
                context: "q_positions length must be >= seq_len".to_string(),
            });
        }
    }

    let q_dim = n_heads
        .checked_mul(HEAD_DIM)
        .ok_or_else(|| GeruError::Custom(format!("{} q_dim overflow", label)))?;
    let kv_stride = kv_hm_stride_toks(kv_len);
    let expected_q_len = seq_len
        .checked_mul(q_dim)
        .ok_or_else(|| GeruError::Custom(format!("{} expected_q_len overflow", label)))?;
    let expected_kv_len = n_kv_heads
        .checked_mul(kv_stride)
        .and_then(|v| v.checked_mul(HEAD_DIM))
        .ok_or_else(|| GeruError::Custom(format!("{} expected_kv_len overflow", label)))?;
    if q_buf.len() < expected_q_len
        || k_hm.len() < expected_kv_len
        || v_hm_f32.len() < expected_kv_len
        || out_attn.len() < expected_q_len
    {
        return Err(GeruError::DimensionMismatch {
            expected: vec![expected_q_len as u64, expected_kv_len as u64],
            actual: vec![
                q_buf.len().min(out_attn.len()) as u64,
                k_hm.len().min(v_hm_f32.len()) as u64,
            ],
            context: format!("{} buffer too small", label),
        });
    }

    let gqa_ratio = n_heads / n_kv_heads;
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let is_causal = match mask {
        AttentionMask::Causal => true,
        AttentionMask::Bidirectional => false,
        other => {
            return Err(GeruError::Custom(format!(
                "{} only supports Causal or Bidirectional masks (got {:?})",
                label, other
            )));
        }
    };
    let tok_group = if matches!(gqa_ratio, 1 | 2 | 4) {
        4 / gqa_ratio
    } else {
        1
    };
    let chunks_per_kv = if tok_group > 1 { 1 } else { gqa_ratio.div_ceil(4) };
    let tok_blocks = seq_len.div_ceil(tok_group);
    let total_raw_items = tok_blocks * n_kv_heads * chunks_per_kv;
    let total_units = seq_len * n_heads;

    let q_base_addr = q_buf.as_ptr() as usize;
    let k_base_addr = k_hm.as_ptr() as usize;
    let v_base_addr = v_hm_f32.as_ptr() as usize;
    let out_base_addr = out_attn.as_mut_ptr() as usize;

    let eval_item = |tb: usize, kv_h: usize, c: usize| {
        let q_ptr_base = q_base_addr as *const f32;
        let k_ptr_base = k_base_addr as *const K;
        let v_ptr_base = v_base_addr as *const f32;
        let out_ptr_base = out_base_addr as *mut f32;

        let p_base = tb * tok_group;
        let n_toks = (seq_len - p_base).min(tok_group);

        let mut q_ptrs: [*const f32; 4] = [std::ptr::null(); 4];
        let mut out_ptrs: [*mut f32; 4] = [std::ptr::null_mut(); 4];
        let mut q_pos_arr = [0usize; 4];
        let actual_br;

        if tok_group > 1 {
            actual_br = n_toks * gqa_ratio;
            for t_idx in 0..n_toks {
                let p = p_base + t_idx;
                let q_pos = q_positions.map_or(p, |pos| pos[p]);
                for g in 0..gqa_ratio {
                    let slot = t_idx * gqa_ratio + g;
                    let h = kv_h * gqa_ratio + g;
                    let offset = p * q_dim + h * HEAD_DIM;
                    // SAFETY: `p < seq_len` and `h < n_heads` keep `offset + HEAD_DIM` within `q_buf` and disjoint `out_attn` slices.
                    unsafe {
                        q_ptrs[slot] = q_ptr_base.add(offset);
                        out_ptrs[slot] = out_ptr_base.add(offset);
                    }
                    q_pos_arr[slot] = q_pos;
                }
            }
        } else {
            let p = p_base;
            let q_pos = q_positions.map_or(p, |pos| pos[p]);
            let g_start = c * 4;
            actual_br = (gqa_ratio - g_start).min(4);
            q_pos_arr = [q_pos; 4];
            for i in 0..actual_br {
                let h = kv_h * gqa_ratio + g_start + i;
                let offset = p * q_dim + h * HEAD_DIM;
                // SAFETY: `p < seq_len` and `h < n_heads` keep `offset + HEAD_DIM` within `q_buf` and disjoint `out_attn` slices.
                unsafe {
                    q_ptrs[i] = q_ptr_base.add(offset);
                    out_ptrs[i] = out_ptr_base.add(offset);
                }
            }
        }

        // SAFETY: `k_hm_head`/`v_hm_head` cover `kv_len * HEAD_DIM` and `out_ptrs` target disjoint output rows.
        unsafe {
            let k_hm_head = k_ptr_base.add(kv_h * kv_stride * HEAD_DIM);
            let v_hm_head = v_ptr_base.add(kv_h * kv_stride * HEAD_DIM);
            eval_block(
                q_ptrs,
                out_ptrs,
                actual_br,
                k_hm_head,
                v_hm_head,
                kv_len,
                scale,
                is_causal,
                q_pos_arr,
            );
        }
    };

    if num_threads > 1
        && total_raw_items >= 2
        && (total_units >= 32 || total_units.saturating_mul(kv_len) >= 1024)
    {
        // Batch consecutive query-token blocks on the same KV head when plenty of work items exist
        // so `K_hm[kv_h]` / `V_hm[kv_h]` stay L2/L3-hot across the batch while preserving LPT order.
        let tb_batch = if tok_blocks >= 1024 && total_raw_items >= 8192 {
            8
        } else if tok_blocks >= 64 && total_raw_items >= 1024 {
            4
        } else {
            1
        };
        let tb_chunks = tok_blocks.div_ceil(tb_batch);
        let kv_chunks = n_kv_heads * chunks_per_kv;
        let total_work_items = tb_chunks * kv_chunks;
        let threads = num_threads
            .min(total_work_items)
            .min(crate::kernels::global_thread_pool().size())
            .min(crate::kernels::MAX_STACK_TASKS)
            .max(1);
        let next_item = std::sync::atomic::AtomicUsize::new(0);
        let next_item_ref = &next_item;
        let eval_item_ref = &eval_item;

        let mut tasks: [Option<_>; crate::kernels::MAX_STACK_TASKS] = std::array::from_fn(|_| None);
        let mut task_count = 0usize;
        for _ in 0..threads {
            tasks[task_count] = Some(move || {
                loop {
                    let item_idx = next_item_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if item_idx >= total_work_items {
                        break;
                    }
                    let tc_raw = item_idx / kv_chunks;
                    let tc = if is_causal { tb_chunks - 1 - tc_raw } else { tc_raw };
                    let rem = item_idx % kv_chunks;
                    let kv_h = rem / chunks_per_kv;
                    let c = rem % chunks_per_kv;

                    let tb_start = tc * tb_batch;
                    let tb_end = (tb_start + tb_batch).min(tok_blocks);
                    if is_causal {
                        for tb in (tb_start..tb_end).rev() {
                            eval_item_ref(tb, kv_h, c);
                        }
                    } else {
                        for tb in tb_start..tb_end {
                            eval_item_ref(tb, kv_h, c);
                        }
                    }
                }
            });
            task_count += 1;
        }

        crate::kernels::global_thread_pool().execute_batch_scoped_slice(&mut tasks[..task_count])?;
        return Ok(());
    }

    for tb in 0..tok_blocks {
        for kv_h in 0..n_kv_heads {
            for c in 0..chunks_per_kv {
                eval_item(tb, kv_h, c);
            }
        }
    }
    Ok(())
}

/// Executes Grouped-Query Attention over FP32 Queries (`[seq_len, n_heads * 128]`),
/// Head-Major FP32 Keys (`[n_kv_heads, kv_stride, 128]`), and Head-Major FP32 Values
/// (`[n_kv_heads, kv_stride, 128]`) using AVX2+FMA3.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub fn execute_gqa_attention_head_major_f32_hd128(
    q_buf: &[f32],
    k_hm_f32: &[f32],
    v_hm_f32: &[f32],
    seq_len: usize,
    kv_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    mask: &AttentionMask,
    q_positions: Option<&[usize]>,
    out_attn: &mut [f32],
    num_threads: usize,
) -> Result<(), GeruError> {
    if seq_len == 0 || kv_len == 0 {
        return Ok(());
    }
    if !(crate::kernels::has_avx2() && crate::kernels::has_fma()) {
        return Err(GeruError::Custom(
            "execute_gqa_attention_head_major_f32_hd128 requires AVX2 + FMA".to_string(),
        ));
    }
    execute_gqa_attention_head_major_hd128_impl(
        q_buf,
        k_hm_f32,
        v_hm_f32,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        mask,
        q_positions,
        out_attn,
        num_threads,
        "HM-F32",
        |q_ptrs, out_ptrs, actual_br, k_head, v_head, kv_len, scale, is_causal, q_pos_arr| {
            // SAFETY: AVX2+FMA verified at entry; bounds validated by `execute_gqa_attention_head_major_hd128_impl`.
            unsafe {
                evaluate_hm_f32_flash_attention_block_hd128(
                    q_ptrs, out_ptrs, actual_br, k_head, v_head, kv_len, scale, is_causal, q_pos_arr,
                );
            }
        },
    )
}

/// Executes Grouped-Query Attention over FP32 Queries (`[seq_len, n_heads * 128]`),
/// Head-Major F16 Keys (`[n_kv_heads, kv_stride, 128]`), and Head-Major FP32 Values
/// (`[n_kv_heads, kv_stride, 128]`) using AVX2+FMA3+F16C.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub fn execute_gqa_attention_head_major_f16_k_hd128(
    q_buf: &[f32],
    k_hm_f16: &[u16],
    v_hm_f32: &[f32],
    seq_len: usize,
    kv_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    mask: &AttentionMask,
    q_positions: Option<&[usize]>,
    out_attn: &mut [f32],
    num_threads: usize,
) -> Result<(), GeruError> {
    if seq_len == 0 || kv_len == 0 {
        return Ok(());
    }
    if !(crate::kernels::has_avx2() && crate::kernels::has_fma() && crate::kernels::has_f16c()) {
        return Err(GeruError::Custom(
            "execute_gqa_attention_head_major_f16_k_hd128 requires AVX2 + FMA + F16C".to_string(),
        ));
    }
    execute_gqa_attention_head_major_hd128_impl(
        q_buf,
        k_hm_f16,
        v_hm_f32,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        mask,
        q_positions,
        out_attn,
        num_threads,
        "HM-F16-K",
        |q_ptrs, out_ptrs, actual_br, k_head, v_head, kv_len, scale, is_causal, q_pos_arr| {
            // SAFETY: AVX2+FMA+F16C verified at entry; bounds validated by `execute_gqa_attention_head_major_hd128_impl`.
            unsafe {
                evaluate_hm_f16_k_flash_attention_block_hd128(
                    q_ptrs, out_ptrs, actual_br, k_head, v_head, kv_len, scale, is_causal, q_pos_arr,
                );
            }
        },
    )
}

/// Executes Multi-Head Grouped-Query Attention (GQA) over query activations and KV cache
/// with explicit KV cache layout contract (head-major or legacy token-major).
pub fn execute_gqa_attention_with_positions_layout(
    q_buf: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    seq_len: usize,
    kv_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    mask: &AttentionMask,
    q_positions: Option<&[usize]>,
    out_attn: &mut [f32],
    record_last_layer_weights: bool,
    num_threads: usize,
    layout: KvLayout,
) -> Result<Option<Vec<f32>>, GeruError> {
    if seq_len == 0 || kv_len == 0 {
        return Ok(None);
    }

    if n_heads == 0 || n_kv_heads == 0 {
        return Err(GeruError::Custom(
            "Attention head counts must be non-zero".to_string(),
        ));
    }

    if head_dim == 0 || head_dim % 2 != 0 {
        return Err(GeruError::DimensionMismatch {
            expected: vec![2],
            actual: vec![head_dim as u64],
            context: format!("head_dim ({}) must be non-zero and even for RoPE", head_dim),
        });
    }

    if let Some(pos) = q_positions {
        if pos.len() < seq_len {
            return Err(GeruError::DimensionMismatch {
                expected: vec![seq_len as u64],
                actual: vec![pos.len() as u64],
                context: format!(
                    "q_positions length ({}) must be >= seq_len ({})",
                    pos.len(), seq_len
                ),
            });
        }
    }

    if n_heads % n_kv_heads != 0 {
        return Err(GeruError::DimensionMismatch {
            expected: vec![(n_heads / n_kv_heads) as u64 * n_kv_heads as u64],
            actual: vec![n_heads as u64],
            context: format!(
                "n_heads ({}) must be evenly divisible by n_kv_heads ({}) for GQA",
                n_heads, n_kv_heads
            ),
        });
    }

    let q_dim = n_heads
        .checked_mul(head_dim)
        .ok_or_else(|| GeruError::Custom("GQA q_dim overflow".into()))?;
    let kv_dim = n_kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| GeruError::Custom("GQA kv_dim overflow".into()))?;
    let expected_q_len = seq_len
        .checked_mul(q_dim)
        .ok_or_else(|| GeruError::Custom("GQA expected_q_len overflow".into()))?;
    let expected_k_len = match layout {
        KvLayout::TokenMajor => kv_len
            .checked_mul(kv_dim)
            .ok_or_else(|| GeruError::Custom("GQA expected_k_len overflow".into()))?,
        KvLayout::HeadMajor { max_seq_len } => {
            if kv_len > max_seq_len {
                return Err(GeruError::DimensionMismatch {
                    expected: vec![max_seq_len as u64],
                    actual: vec![kv_len as u64],
                    context: format!(
                        "kv_len ({}) exceeds HeadMajor max_seq_len ({})",
                        kv_len, max_seq_len
                    ),
                });
            }
            n_kv_heads
                .checked_mul(max_seq_len)
                .and_then(|v| v.checked_mul(head_dim))
                .ok_or_else(|| GeruError::Custom("GQA HeadMajor expected_k_len overflow".into()))?
        }
    };

    if q_buf.len() < expected_q_len {
        return Err(GeruError::DimensionMismatch {
            expected: vec![expected_q_len as u64],
            actual: vec![q_buf.len() as u64],
            context: "q_buf is too small for [seq_len, n_heads * head_dim]".to_string(),
        });
    }
    if k_cache.len() < expected_k_len {
        return Err(GeruError::DimensionMismatch {
            expected: vec![expected_k_len as u64],
            actual: vec![k_cache.len() as u64],
            context: format!("k_cache is too small for layout {:?}", layout),
        });
    }
    if v_cache.len() < expected_k_len {
        return Err(GeruError::DimensionMismatch {
            expected: vec![expected_k_len as u64],
            actual: vec![v_cache.len() as u64],
            context: format!("v_cache is too small for layout {:?}", layout),
        });
    }
    if out_attn.len() < expected_q_len {
        return Err(GeruError::DimensionMismatch {
            expected: vec![expected_q_len as u64],
            actual: vec![out_attn.len() as u64],
            context: "out_attn is too small for [seq_len, n_heads * head_dim]".to_string(),
        });
    }

    let gqa_ratio = n_heads / n_kv_heads;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let use_bf16 = crate::kernels::has_avx512bf16() && crate::geru_env::bf16_attn_enabled() && head_dim >= 32;
    let tiled_isa = TiledGqaIsa::select(head_dim, use_bf16);

    if !record_last_layer_weights {
        let all_allowed = matches!(mask, AttentionMask::Causal | AttentionMask::Bidirectional);
        let tok_group = if all_allowed && matches!(gqa_ratio, 1 | 2 | 4) {
            8 / gqa_ratio
        } else {
            1
        };
        let chunks_per_kv = if tok_group > 1 { 1 } else { (gqa_ratio + 7) / 8 };
        let tok_blocks = seq_len.div_ceil(tok_group);
        let total_work_items = tok_blocks * n_kv_heads * chunks_per_kv;
        let total_units = seq_len * n_heads;

        // When num_threads > 1 and total query-head workload is sufficient, parallelize across work items
        // on the persistent thread pool using unit-granularity LPT work-stealing (`chunk = 1`).
        if num_threads > 1
            && total_work_items >= 2
            && (total_units >= 32 || total_units * kv_len >= 1024)
        {
            let out_base_addr = out_attn.as_mut_ptr() as usize;
            let threads = num_threads.min(total_work_items).min(16);
            let next_item = std::sync::atomic::AtomicUsize::new(0);
            let chunk = 1;
            let reverse_tb = matches!(mask, AttentionMask::Causal);
            let next_item_ref = &next_item;

            // Stack-backed task array avoids per-dispatch heap allocation.
            let mut tasks: [Option<_>; crate::kernels::MAX_STACK_TASKS] = std::array::from_fn(|_| None);
            let mut task_count = 0usize;
            for _ in 0..threads {
                tasks[task_count] = Some(move || {
                    let out_ptr = out_base_addr as *mut f32;
                    let kv_chunks = n_kv_heads * chunks_per_kv;

                    loop {
                        let start = next_item_ref.fetch_add(chunk, std::sync::atomic::Ordering::Relaxed);
                        if start >= total_work_items {
                            break;
                        }
                        let end = (start + chunk).min(total_work_items);

                        for item_idx in start..end {
                            let tb_raw = item_idx / kv_chunks;
                            let tb = if reverse_tb { tok_blocks - 1 - tb_raw } else { tb_raw };
                            let rem = item_idx % kv_chunks;
                            let kv_h = rem / chunks_per_kv;
                            let c = rem % chunks_per_kv;

                            let p_base = tb * tok_group;
                            let n_toks = (seq_len - p_base).min(tok_group);

                            let mut q_ptrs: [*const f32; 8] = [std::ptr::null(); 8];
                            let mut out_ptrs: [*mut f32; 8] = [std::ptr::null_mut(); 8];
                            let mut q_pos_arr = [0usize; 8];
                            let actual_br;

                            if tok_group > 1 {
                                actual_br = n_toks * gqa_ratio;
                                for t_idx in 0..n_toks {
                                    let p = p_base + t_idx;
                                    let q_pos = q_positions.map_or(p, |pos| pos[p]);
                                    for g in 0..gqa_ratio {
                                        let slot = t_idx * gqa_ratio + g;
                                        let h = kv_h * gqa_ratio + g;
                                        let offset = p * q_dim + h * head_dim;
                                        // SAFETY: slice-derived pointers within q_buf and out_attn.
                                        q_ptrs[slot] = unsafe { q_buf.as_ptr().add(offset) };
                                        // SAFETY: `offset + head_dim <= out_attn.len()` with disjoint slots across workers.
                                        out_ptrs[slot] = unsafe { out_ptr.add(offset) };
                                        q_pos_arr[slot] = q_pos;
                                    }
                                }
                            } else {
                                let p = p_base;
                                let q_pos = q_positions.map_or(p, |pos| pos[p]);
                                let g_start = c * 8;
                                actual_br = (gqa_ratio - g_start).min(8);
                                q_pos_arr = [q_pos; 8];
                                for i in 0..actual_br {
                                    let h = kv_h * gqa_ratio + g_start + i;
                                    let offset = p * q_dim + h * head_dim;
                                    // SAFETY: slice-derived pointers within q_buf and out_attn.
                                    q_ptrs[i] = unsafe { q_buf.as_ptr().add(offset) };
                                    // SAFETY: `offset + head_dim <= out_attn.len()` with disjoint slots across workers.
                                    out_ptrs[i] = unsafe { out_ptr.add(offset) };
                                }
                            }

                            // SAFETY: Disjoint worker output pointers and valid `q_buf`/`k_cache`/`v_cache` slices for `actual_br` heads.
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
                                    tiled_isa,
                                );
                            }
                        }
                    }
                });
                task_count += 1;
            }

            crate::kernels::global_thread_pool().execute_batch_scoped_slice(&mut tasks[..task_count])?;
            return Ok(None);
        }

        // Single-threaded path for small workloads (total_units < 32) or single-threaded runs
        let out_ptr = out_attn.as_mut_ptr();
        for tb in 0..tok_blocks {
            let p_base = tb * tok_group;
            let n_toks = (seq_len - p_base).min(tok_group);

            for kv_h in 0..n_kv_heads {
                for c in 0..chunks_per_kv {
                    let mut q_ptrs: [*const f32; 8] = [std::ptr::null(); 8];
                    let mut out_ptrs: [*mut f32; 8] = [std::ptr::null_mut(); 8];
                    let mut q_pos_arr = [0usize; 8];
                    let actual_br;

                    if tok_group > 1 {
                        actual_br = n_toks * gqa_ratio;
                        for t_idx in 0..n_toks {
                            let p = p_base + t_idx;
                            let q_pos = q_positions.map_or(p, |pos| pos[p]);
                            for g in 0..gqa_ratio {
                                let slot = t_idx * gqa_ratio + g;
                                let h = kv_h * gqa_ratio + g;
                                let offset = p * q_dim + h * head_dim;
                                // SAFETY: slice-derived pointers within q_buf and out_attn.
                                q_ptrs[slot] = unsafe { q_buf.as_ptr().add(offset) };
                                // SAFETY: `offset + head_dim <= out_attn.len()` inside `out_attn`.
                                out_ptrs[slot] = unsafe { out_ptr.add(offset) };
                                q_pos_arr[slot] = q_pos;
                            }
                        }
                    } else {
                        let p = p_base;
                        let q_pos = q_positions.map_or(p, |pos| pos[p]);
                        let g_start = c * 8;
                        actual_br = (gqa_ratio - g_start).min(8);
                        q_pos_arr = [q_pos; 8];
                        for i in 0..actual_br {
                            let h = kv_h * gqa_ratio + g_start + i;
                            let offset = p * q_dim + h * head_dim;
                            // SAFETY: slice-derived pointers within q_buf and out_attn.
                            q_ptrs[i] = unsafe { q_buf.as_ptr().add(offset) };
                            // SAFETY: `offset + head_dim <= out_attn.len()` inside `out_attn`.
                            out_ptrs[i] = unsafe { out_ptr.add(offset) };
                        }
                    }

                    // SAFETY: Disjoint `out_ptrs[..actual_br]` and valid `q_buf`/`k_cache`/`v_cache` slices.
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
                            tiled_isa,
                        );
                    }
                }
            }
        }
        return Ok(None);
    }

    // 3-pass path when sink-debiased attribution weights are requested
    let mut scores = vec![0.0f32; kv_len];
    let mut exp_scores = vec![0.0f32; kv_len];
    let mut last_token_weights = vec![0.0f32; kv_len];

    for p in 0..seq_len {
        let q_pos = q_positions.map_or(p, |pos| pos[p]);
        let q_p_offset = p * q_dim;
        let out_p_offset = p * q_dim;
        let is_last_token = p == seq_len - 1;

        for h in 0..n_heads {
            let kv_h = h / gqa_ratio;
            let q_head = &q_buf[q_p_offset + h * head_dim..q_p_offset + (h + 1) * head_dim];
            let out_head = &mut out_attn[out_p_offset + h * head_dim..out_p_offset + (h + 1) * head_dim];

            // 1. Compute scaled dot product s_{p, t} for allowed positions
            let mut max_score = f32::NEG_INFINITY;
            let mut any_allowed = false;

            for t in 0..kv_len {
                if mask.is_allowed(q_pos, t) {
                    any_allowed = true;
                    let k_off = layout.offset(t, kv_h, n_kv_heads, head_dim);
                    let k_head = &k_cache[k_off..k_off + head_dim];
                    let dot = vec_dot_f32(q_head, k_head);
                    let score = dot * scale;
                    scores[t] = score;
                    if score > max_score {
                        max_score = score;
                    }
                } else {
                    scores[t] = f32::NEG_INFINITY;
                }
            }

            if !any_allowed {
                out_head.fill(0.0);
                continue;
            }

            // 2. Numerically stable softmax
            let mut sum_exp = 0.0f32;
            for t in 0..kv_len {
                if scores[t] > f32::NEG_INFINITY {
                    let e = (scores[t] - max_score).exp();
                    exp_scores[t] = e;
                    sum_exp += e;
                } else {
                    exp_scores[t] = 0.0;
                }
            }

            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

            // 3. Accumulate weighted values: a_{p, h} = \sum_t \alpha_{p, t} v_{t, h_kv}
            out_head.fill(0.0);
            for t in 0..kv_len {
                let alpha = exp_scores[t] * inv_sum;
                if alpha > 0.0 {
                    let v_off = layout.offset(t, kv_h, n_kv_heads, head_dim);
                    let v_head = &v_cache[v_off..v_off + head_dim];
                    for d in 0..head_dim {
                        out_head[d] += alpha * v_head[d];
                    }

                    if is_last_token {
                        last_token_weights[t] += alpha / (n_heads as f32);
                    }
                }
            }
        }
    }

    Ok(Some(compute_sink_debiased_weights(&last_token_weights)))
}

/// Executes Multi-Head Grouped-Query Attention (GQA) over query activations and KV cache.
pub fn execute_gqa_attention(
    q_buf: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    seq_len: usize,
    kv_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    mask: &AttentionMask,
    out_attn: &mut [f32],
    record_last_layer_weights: bool,
) -> Result<Option<Vec<f32>>, GeruError> {
    execute_gqa_attention_with_positions(
        q_buf,
        k_cache,
        v_cache,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        mask,
        None,
        out_attn,
        record_last_layer_weights,
        1,
    )
}

/// Executes Multi-Head Grouped-Query Attention (GQA) over query activations and KV cache
/// with explicit KV cache layout contract (head-major or legacy token-major).
pub fn execute_gqa_attention_layout(
    q_buf: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    seq_len: usize,
    kv_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    mask: &AttentionMask,
    out_attn: &mut [f32],
    record_last_layer_weights: bool,
    layout: KvLayout,
) -> Result<Option<Vec<f32>>, GeruError> {
    execute_gqa_attention_with_positions_layout(
        q_buf,
        k_cache,
        v_cache,
        seq_len,
        kv_len,
        n_heads,
        n_kv_heads,
        head_dim,
        mask,
        None,
        out_attn,
        record_last_layer_weights,
        1,
        layout,
    )
}
