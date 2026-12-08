// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! KV cache memory layout contracts, transpositions, and post-attention norm helpers.

use crate::error::GeruError;

// KV Cache Layout Contract

/// KV cache memory layout contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvLayout {
    /// Legacy token-major layout: `[seq_len, n_kv_heads, head_dim]`.
    /// Stride between token `p` and `p+1` is `n_kv_heads * head_dim` floats (e.g. 4096 B / 1 page).
    /// Index: `(pos * n_kv_heads + kv_h) * head_dim`.
    #[default]
    TokenMajor,

    /// Head-major layout: `[n_kv_heads, max_seq_len, head_dim]`.
    /// Consecutive tokens `p` and `p+1` reside in adjacent cache lines (stride is `head_dim` floats = 512 B).
    /// Index: `(kv_h * max_seq_len + pos) * head_dim`.
    HeadMajor { max_seq_len: usize },
}

impl KvLayout {
    /// Returns the element offset for position `pos` and KV head `kv_h`.
    #[inline(always)]
    pub fn offset(&self, pos: usize, kv_h: usize, n_kv_heads: usize, head_dim: usize) -> usize {
        match *self {
            KvLayout::TokenMajor => (pos * n_kv_heads + kv_h) * head_dim,
            KvLayout::HeadMajor { max_seq_len } => (kv_h * max_seq_len + pos) * head_dim,
        }
    }

    /// Resolves the layout, checking `GERU_HEAD_MAJOR_KV` env flag if default.
    #[inline]
    pub fn resolve_default(default_max_len: usize) -> Self {
        if crate::geru_env::flag_set_to_1("GERU_HEAD_MAJOR_KV") {
            KvLayout::HeadMajor { max_seq_len: default_max_len }
        } else {
            KvLayout::TokenMajor
        }
    }
}

/// Transposes KV cache from legacy token-major `[seq_len, n_kv_heads, head_dim]`
/// to head-major `[n_kv_heads, max_seq_len, head_dim]`.
pub fn transpose_token_major_to_head_major(
    src: &[f32],
    dst: &mut [f32],
    seq_len: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_seq_len: usize,
) {
    let kv_dim = n_kv_heads * head_dim;
    for kv_h in 0..n_kv_heads {
        for p in 0..seq_len {
            let src_off = p * kv_dim + kv_h * head_dim;
            let dst_off = (kv_h * max_seq_len + p) * head_dim;
            dst[dst_off..dst_off + head_dim].copy_from_slice(&src[src_off..src_off + head_dim]);
        }
    }
}

/// Transposes KV cache from head-major `[n_kv_heads, max_seq_len, head_dim]`
/// to legacy token-major `[seq_len, n_kv_heads, head_dim]`.
pub fn transpose_head_major_to_token_major(
    src: &[f32],
    dst: &mut [f32],
    seq_len: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_seq_len: usize,
) {
    let kv_dim = n_kv_heads * head_dim;
    for kv_h in 0..n_kv_heads {
        for p in 0..seq_len {
            let src_off = (kv_h * max_seq_len + p) * head_dim;
            let dst_off = p * kv_dim + kv_h * head_dim;
            dst[dst_off..dst_off + head_dim].copy_from_slice(&src[src_off..src_off + head_dim]);
        }
    }
}

// Gemma2/Gemma3 Dual-Sandwich Norms

/// Applies Gemma2/Gemma3 dual-sandwich post-attention norms (`attn_post_norm`)
/// applied before residual summation and pre-FFN RMSNorm.
///
/// When `attn_post_norm` is present (non-empty gamma slice):
/// 1. RMSNorm `attn_proj` using `attn_post_norm` into `normed`
/// 2. Residual add `normed` into `hidden` in place
/// 3. Pre-FFN RMSNorm `hidden` using `ffn_norm` into `normed`
///
/// When `attn_post_norm` is empty (standard LLaMA/Qwen architectures):
/// - Fused residual add + RMSNorm (`hidden = hidden + attn_proj`, `normed = rms_norm(hidden, ffn_norm)`)
pub fn apply_post_attn_residual_and_ffn_norm(
    hidden: &mut [f32],
    attn_proj: &[f32],
    normed: &mut [f32],
    attn_post_norm: &[f32],
    ffn_norm: &[f32],
    eps: f32,
    d_model: usize,
    num_threads: usize,
) -> Result<(), GeruError> {
    if !attn_post_norm.is_empty() {
        crate::kernels::fused_rmsnorm_batch(attn_proj, attn_post_norm, eps, normed, d_model, num_threads)?;
        crate::kernels::add_rows_inplace(hidden, normed, num_threads)?;
        crate::kernels::fused_rmsnorm_batch(hidden, ffn_norm, eps, normed, d_model, num_threads)?;
    } else {
        crate::kernels::fused_residual_add_rmsnorm_batch(hidden, attn_proj, ffn_norm, eps, normed, d_model, num_threads)?;
    }
    Ok(())
}

/// Single-token variant of post-attention residual and pre-FFN norm (for single tokens or ragged EOS positions).
pub fn apply_post_attn_residual_and_ffn_norm_single(
    hidden: &mut [f32],
    attn_proj: &[f32],
    normed: &mut [f32],
    attn_post_norm: &[f32],
    ffn_norm: &[f32],
    eps: f32,
) {
    if !attn_post_norm.is_empty() {
        crate::kernels::fused_rmsnorm(attn_proj, attn_post_norm, eps, normed);
        for i in 0..hidden.len() {
            hidden[i] += normed[i];
        }
        crate::kernels::fused_rmsnorm(hidden, ffn_norm, eps, normed);
    } else {
        crate::kernels::fused_residual_add_rmsnorm(hidden, attn_proj, ffn_norm, eps, normed);
    }
}
