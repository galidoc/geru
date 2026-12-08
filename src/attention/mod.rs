// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Multi-head Grouped-Query Attention (GQA) and precomputed RoPE tables.

#[cfg(target_arch = "x86_64")]
pub use crate::kernels::_mm256_exp_ps_fast;

mod layout;
mod exp_simd;
mod dot_simd;
mod tiled_gqa;
mod head_major_bf16;
mod head_major_f16;
mod head_major_f32;
mod rope;
mod gqa;

pub use layout::{KvLayout, transpose_token_major_to_head_major, transpose_head_major_to_token_major, apply_post_attn_residual_and_ffn_norm, apply_post_attn_residual_and_ffn_norm_single};
pub use exp_simd::{batch_exp_scores};
pub use head_major_bf16::{kv_hm_stride_toks, HmBf16NormedLayout, hm_bf16_normed_layout, hm_bf16_required_f32, hm_bf16_hd128_supported};
#[cfg(target_arch = "x86_64")]
pub use head_major_bf16::{qkt_dot_4q_bc_hd128_bf16_avx512, compute_online_softmax_alpha_8_avx2, online_softmax_update_br_bc32_avx512, pv_accum_br8_bc32_hd128_f32_avx512};
pub use head_major_f16::{HM_F16_K_MIN_KV_LEN, hm_f16_k_hd128_supported};
#[cfg(target_arch = "x86_64")]
pub use head_major_f16::{qkt_dot_4q_bc_hd128_f16_avx2};
pub use head_major_f32::{hm_f32_required_f32, hm_f32_hd128_supported};
#[cfg(target_arch = "x86_64")]
pub use head_major_f32::{qkt_dot_4q_bc_hd128_f32_avx2};
pub use rope::{DEFAULT_ROPE_THETA, RopeTable, apply_rope};
#[cfg(target_arch = "x86_64")]
pub use rope::{apply_fused_qk_norm_and_rope_neox_128_avx512, apply_norm_and_rope_neox_128_token_major_span_avx512, rope_norm_pack_q_bf16_128_span_avx512, rope_norm_pack_kv_hm_bf16_f32_128_span_avx512, apply_fused_qk_norm_and_rope_neox_128_avx2, rope_norm_q_inplace_128_span_avx2, rope_norm_pack_kv_hm_f32_128_span_avx2, rope_norm_pack_kv_hm_f16_f32_128_span_avx2};
#[allow(unused_imports)]
#[cfg(target_arch = "x86_64")]
pub(crate) use rope::{apply_rope_neox_avx2};
pub use gqa::{AttentionMask, compute_sink_debiased_weights, execute_gqa_attention_with_positions, execute_gqa_attention_with_positions_layout, execute_gqa_attention, execute_gqa_attention_layout};
#[cfg(target_arch = "x86_64")]
pub use gqa::{execute_gqa_attention_head_major_bf16_hd128, execute_gqa_attention_head_major_f16_k_hd128, execute_gqa_attention_head_major_f32_hd128};

#[cfg(test)]
mod tests;
