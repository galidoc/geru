// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Hardware SIMD kernels, multi-threaded GEMM, thread pool, and fused operators.

#[macro_use]
mod macros;

mod isa;
mod vec_dot;
mod quant_q8_1;
mod gemm_q8_4t;
mod gemm_q8_avx512;
mod quant_blocks;
mod quant_dequant;
mod matmul_tile;
mod matmul_dispatch;
mod matmul_fused;
mod thread_pool;
mod fused_norm;
mod fused_act;
mod fwht;
mod gemm_unified_row;
mod gemm_unified_g128;
mod unified_quant;
mod unified_row_dispatch;
mod unified_g128_dispatch;

pub use isa::{has_avx2, has_fma, has_f16c, avx512_env_disabled, has_avx512f, has_avx512vl, has_avx512bw, has_avx512dq, has_avx512bf16, has_avx512vnni, has_avx512vnni_vl, has_avxvnni, has_vnni, VnniPath, detect_vnni_path, pair_q8_1_supported, pair_q8_1_dispatch_eligible};
#[allow(unused_imports)]
#[cfg(target_arch = "x86_64")]
pub(crate) use isa::{hsum256_ps};
pub use vec_dot::{vec_dot_f16, vec_dot_f16_4tok, gemm_ukernel_f16_3r_4t, vec_dot_f32, vec_dot_bf16, decode_bf16_row_to_f32, decode_bf16_row_to_f32_scalar, gemm_ukernel_bf16_3r_4t, vec_dot_q8_0, vec_dot_q8_0_4tok, gemm_ukernel_q8_0_3r_4t, vec_dot_q4_0, vec_dot_q4_0_4tok, gemm_ukernel_q4_0_3r_4t, vec_dot_q4_k, vec_dot_q6_k, vec_dot_f32_bytes, gemm_ukernel_f32_3r_4t, vec_dot};
#[cfg(target_arch = "x86_64")]
pub use vec_dot::{decode_bf16_row_to_f32_avx512};
pub use quant_q8_1::{BlockQ8_1, quantize_row_q8_1, quantize_row_q8_1_scalar, BlockQ8_1Pair, compute_pair_corr_8t, compute_pair_corr_8t_with_isa, compute_block_corr_8t, quantize_pair_block_q8_1, quantize_pair_block_q8_1_no_corr, quantize_pair_block_q8_1_scalar, quantize_matrix_q8_1_pairs, quantize_matrix_q8_1_pairs_padded, quantize_matrix_q8_1_pairs_padded_with_corr, quantize_matrix_q8_1};
#[cfg(target_arch = "x86_64")]
pub use quant_q8_1::{quantize_row_q8_1_avx2, quantize_pair_block_q8_1_avx512};
pub use gemm_q8_4t::{vec_dot_q8_0_q8_1, vec_dot_q8_0_q8_1_4tok, gemm_ukernel_q8_0_q8_1_3r_4t, gemm_ukernel_q8_0_q8_1_4r_4t, gemm_ukernel_q8_0_q8_1_4r_4t_fast};
#[cfg(target_arch = "x86_64")]
pub use gemm_q8_4t::{gemm_ukernel_q8_0_q8_1_3r_4t_vnni512, gemm_ukernel_q8_0_q8_1_4r_4t_vnni_raw, gemm_ukernel_q8_0_q8_1_4r_4t_vnni_vex_raw};
#[cfg(target_arch = "x86_64")]
pub use gemm_q8_avx512::{gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw, gemm_ukernel_q8_0_q8_1_4r_8t_vnni512_raw_bcast, gemm_ukernel_q8_0_q8_1_gateup_4r_8t_vnni512_raw_bcast, gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw, gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw_panel, gemm_ukernel_blockq8_4r_8t_vnni512_panel, gemm_ukernel_rowq8_4r_8t_vnni512_panel_kslice, finalize_rowq8_4r_8t_acc_avx512, gemm_ukernel_blockq8_4r_8t_vnni512_panel_kslice, finalize_blockq8_4r_8t_acc_avx512};
pub use quant_blocks::{CanonicalFormat, Rowq8PairWeights, Rowq8TetradPanel, Blockq8PanelWeights, BLOCKQ8_SCALES_STEP_BYTES, UnifiedAuxKind, UnifiedI8RowWeights, ROWQ8_PANEL_REC_BYTES, ROWQ8_PANEL_LANE_STEP_BYTES, Rowq8Backing, Rowq8Bytes, Rowq8Scales, requant_q8_0_to_rowq8, requant_q8_0_to_rowq8_panel};
pub use quant_dequant::{decode_f16_slice_to_f32, decode_f16_bytes_to_f32, dequantize_q8_0_row_to_f32, dequantize_q4_0_row_to_f32, dequantize_q4_1_row_to_f32, dequantize_q4_k_fields, dequantize_q4_k_row_to_f32, dequantize_q6_k_fields, dequantize_q6_k_row_to_f32, quantize_f16_u16_block_to_q8_0, requant_f16_row_to_q8_0, requant_f16_tetrad_to_blockq8, amax_f16_bytes, requant_f16_row_to_rowq8_panel_lane, amax_q8_0_row, requant_q8_0_row_with_inv_scale, requant_q8_0_row_to_panel_lane};
pub use matmul_dispatch::{matmul_row_tiled_with_q8_1, matmul_row_tiled_q8_1_only, matmul_row_tiled_q8_1_residual_accum, matmul_row_tiled_q8_1_pairs, matmul_row_tiled_q8_1_pairs_residual_accum, vec_dot_blockq8_panel_q8_1_4r_1t, matmul_row_tiled_q8_1_pairs_rowq8, matmul_row_tiled_q8_1_pairs_rowq8_with_corr, matmul_row_tiled_q8_1_pairs_rowq8_residual_accum, matmul_row_tiled_q8_1_rowq8, matmul_row_tiled_q8_1_pairs_blockq8, matmul_row_tiled_q8_1_blockq8, matmul_row_tiled};
#[cfg(target_arch = "x86_64")]
pub use matmul_dispatch::{vec_dot_blockq8_panel_q8_1_4r_1t_vnni512};
pub use matmul_fused::{matmul_fused_qkv, matmul_fused_swiglu_row_tiled, matmul_fused_swiglu_row_tiled_with_blockq8, matmul_fused_swiglu_q8_1_row_tiled, matmul_fused_swiglu_q8_1_row_tiled_with_blockq8, matmul_fused_swiglu_q8_1_row_tiled_with_blockq8_ex, test_matmul_fused_swiglu_q8_1_row_tiled_two_pass_pair_lane};
pub use thread_pool::{DisjointOutputBuffer, CacheAligned, ThreadPool, DeadlockWatchdog, global_thread_pool};
pub use fused_norm::{sum_sq_f32, fused_rmsnorm, in_place_rms_norm, fused_residual_add_rmsnorm, MAX_STACK_TASKS, fused_rmsnorm_batch, fused_residual_add_rmsnorm_batch, fused_rmsnorm_and_quantize_pairs_batch, fused_residual_add_rmsnorm_and_quantize_pairs_batch, fused_residual_add_rmsnorm_and_quantize_pairs_and_bcorr_batch, residual_add_batch, add_bias_batch};
#[cfg(target_arch = "x86_64")]
pub use fused_norm::{rmsnorm_and_quantize_pair_row_avx512, residual_add_rmsnorm_and_quantize_pair_row_avx512, residual_add_rmsnorm_and_quantize_pair_row_bcorr_avx512};
pub use fused_act::{fused_glu_tanh_activation, gelu_glu_tanh_exact, erf_approx_f32, gelu_exact_f32, in_place_gelu_f32, in_place_gelu_f32_parallel, in_place_layer_norm, fused_residual_add_layer_norm, fused_swiglu_activation, fused_swiglu_activation_in_place, fused_swiglu_activation_in_place_parallel, add_rows_inplace};
#[cfg(target_arch = "x86_64")]
pub use fused_act::{_mm256_exp_ps_fast, _mm512_exp_ps_fast, fused_swiglu_16_rows_batch, fused_glu_tanh_16_rows_batch, fused_swiglu_32_rows_to_q8_1_batch_avx512, fused_swiglu_32_rows_to_q8_1_pair_batch_avx512, fused_swiglu_32_rows_to_q8_1_batch, fused_swiglu_32_rows_to_q8_1_pair_batch};
#[allow(unused_imports)]
#[cfg(target_arch = "x86_64")]
pub(crate) use fused_act::{mm512_exp_ps_fast_inline};
pub use fwht::{INV_SQRT_128_F32, fwht_128_f32_rows_in_place_parallel, fwht_128_2pass_f32_rows_in_place_parallel, fwht_128_rows_with_mode_parallel};
#[cfg(target_arch = "x86_64")]
pub use fwht::{fwht_128_vecs_avx512, fwht_128_block_avx512, fwht_128_block_avx2};
pub use gemm_unified_row::{UnifiedU8PairBlock, UnifiedG128PairBlock, UnifiedActScratch, unified_pair_supported, unified_vnni_u8_mode, vec_dot_unified_i8_row_4r_1t_scalar};
#[cfg(target_arch = "x86_64")]
pub use gemm_unified_row::{gemm_ukernel_unified_i8_row_4r_8t_vnni512, gemm_ukernel_unified_i8_row_4r_8t_vnni512_kslice, finalize_unified_i8_row_4r_8t_acc_avx512, gemm_ukernel_unified_i8_row_gateup_4r_6t_vnni512_kslice, finalize_unified_i8_row_gateup_4r_6t_acc_avx512, vec_dot_unified_i8_row_4r_1t_vnni512, gemm_ukernel_unified_i8_row_4r_3t_avx2, gemm_ukernel_unified_i8_row_4r_2t_avx2, vec_dot_unified_i8_row_4r_1t_avx2, gemm_ukernel_unified_i8_row_4r_2t_avxvnni, vec_dot_unified_i8_row_4r_1t_avxvnni};
pub use gemm_unified_g128::{vec_dot_unified_i8_g128_4r_1t_scalar};
#[cfg(target_arch = "x86_64")]
pub use gemm_unified_g128::{gemm_ukernel_unified_i8_g128_4r_8t_vnni512, gemm_ukernel_unified_i8_g128_4r_8t_vnni512_kslice, finalize_unified_i8_g128_4r_8t_acc_avx512, gemm_ukernel_unified_i8_g128_4r_6t_vnni512, gemm_ukernel_unified_i8_g128_4r_6t_vnni512_kslice, finalize_unified_i8_g128_4r_6t_acc_avx512, vec_dot_unified_i8_g128_4r_1t_vnni512, gemm_ukernel_unified_i8_g128_4r_3t_avx2, gemm_ukernel_unified_i8_g128_4r_2t_avx2, vec_dot_unified_i8_g128_4r_1t_avx2, gemm_ukernel_unified_i8_g128_4r_2t_avxvnni, vec_dot_unified_i8_g128_4r_1t_avxvnni};
pub use unified_quant::{fused_rmsnorm_fwht128_quantize_unified_row, fused_fwht128_quantize_unified_row, fused_residual_add_rmsnorm_fwht128_quantize_unified_row, fused_rmsnorm_fwht_quantize_unified_row, fused_fwht_quantize_unified_row, fused_residual_add_rmsnorm_fwht_quantize_unified_row};
pub use unified_row_dispatch::{resolved_unified_i8_isa_tag, resolved_unified_i8_g128_isa_tag, resolved_gelu_isa_tag, resolved_rmsnorm_isa_tag, matmul_fused_qkv_unified_i8_row, matmul_fused_kv_unified_i8_row, matmul_unified_i8_row, matmul_unified_i8_row_slices};
pub use unified_g128_dispatch::{matmul_fused_swiglu_fwht128_unified_g128, matmul_unified_i8_g128_residual_accum, matmul_unified_i8_from_f32};
