// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Bare-metal PTX kernel generator for NVIDIA driver JIT compilation (SM75 and SM80+).

mod buf;
mod config;
mod flash_attn;
mod gemm_tc_g128;
mod gemm_tc_row;
mod gemv_dp4a;
mod misc_kernels;
mod norm_act;
mod splitk_reduce;

pub use config::*;

use buf::PtxBuf;
use flash_attn::{
    emit_flash_attn_gqa, emit_flash_attn_gqa_splitkv, emit_flash_attn_gqa_tc,
    emit_flash_attn_gqa_tc_d128_smem, emit_flash_attn_gqa_tc_fg, emit_flash_attn_splitkv_reduce,
};
use gemm_tc_g128::{
    emit_gemm_gate_up_swiglu_i8_tc, emit_gemm_gate_up_swiglu_i8_tc_streamk, emit_gemm_i8_tc,
    emit_gemm_qkv_i8_tc,
};
use gemm_tc_row::{
    emit_gemm_gate_up_swiglu_i8_tc_row_impl, emit_gemm_gate_up_swiglu_i8_tc_row_m128,
    emit_gemm_gate_up_swiglu_i8_tc_row_m32n32, emit_gemm_i8_tc_row_m128,
    emit_gemm_i8_tc_row_m128_impl, emit_gemm_qkv_i8_tc_row_m128,
};
use gemv_dp4a::{
    emit_gemv_dp4a_impl, emit_gemv_dp4a_v4_impl, emit_gemv_gate_up_swiglu_i8_dp4a,
    emit_gemv_gate_up_swiglu_i8_dp4a_v4,
};
use misc_kernels::{
    emit_add_pos_token_type_embd, emit_gelu_quant_i8, emit_layernorm_quant_i8,
    emit_pool_norm_l2, emit_prefix_kv_splice_f16, emit_vocab_gather_bf16_to_x,
};
use norm_act::{
    emit_qknorm_rope_hm_pack, emit_qkv_prep_hm_pack, emit_rmsnorm_quant_i8,
    emit_wdown_rot128_p2_quant_i8,
};
use splitk_reduce::{
    emit_splitk_reduce_pool_norm_l2, emit_splitk_reduce_rmsnorm_i8,
    emit_splitk_reduce_swiglu_i8, emit_streamk_reduce_swiglu_i8,
};

fn emit_core_kernels(p: &mut PtxBuf, arch: &CudaArchProfile, profile_clocks: bool) {
    let is_ampere_plus = arch.is_ampere_plus();
    emit_rmsnorm_quant_i8(p, profile_clocks);
    emit_gelu_quant_i8(p, profile_clocks);
    emit_gemm_i8_tc(p, GEMM_I8_TC_M16_CFG, arch, profile_clocks);
    emit_gemm_i8_tc(p, GEMM_I8_TC_M32_CFG, arch, profile_clocks);
    emit_gemm_i8_tc(p, GEMM_I8_TC_M32N64_CFG, arch, profile_clocks);
    emit_gemm_i8_tc(p, GEMM_I8_TC_M64_CFG, arch, profile_clocks);
    emit_gemm_qkv_i8_tc(p, GEMM_QKV_I8_TC_M16_CFG, arch, profile_clocks);
    emit_gemm_qkv_i8_tc(p, GEMM_QKV_I8_TC_M32_CFG, arch, profile_clocks);
    emit_gemm_qkv_i8_tc(p, GEMM_QKV_I8_TC_M32N64_CFG, arch, profile_clocks);
    emit_gemm_qkv_i8_tc(p, GEMM_QKV_I8_TC_M64_CFG, arch, profile_clocks);
    emit_gemm_gate_up_swiglu_i8_tc(p, GEMM_GATE_UP_SWIGLU_TC_M16_CFG, arch, profile_clocks);
    emit_gemm_gate_up_swiglu_i8_tc(p, GEMM_GATE_UP_SWIGLU_TC_M32N64_CFG, arch, profile_clocks);
    emit_gemm_gate_up_swiglu_i8_tc(p, GEMM_GATE_UP_SWIGLU_TC_M64N64_CFG, arch, profile_clocks);
    emit_splitk_reduce_rmsnorm_i8(p, profile_clocks);
    emit_splitk_reduce_pool_norm_l2(p, profile_clocks);
    emit_splitk_reduce_swiglu_i8(p, profile_clocks);
    emit_qkv_prep_hm_pack(p);
    emit_flash_attn_gqa(p);
    emit_flash_attn_gqa_splitkv(p);
    emit_flash_attn_splitkv_reduce(p);
    if !is_ampere_plus {
        emit_flash_attn_gqa_tc(p, 128, arch, profile_clocks);
    }
    emit_flash_attn_gqa_tc_fg(p, 1, arch, profile_clocks);
    emit_flash_attn_gqa_tc_fg(p, 2, arch, profile_clocks);
    if is_ampere_plus {
        emit_gemm_gate_up_swiglu_i8_tc_row_m32n32(p, arch, profile_clocks);
    }
    emit_pool_norm_l2(p);
    emit_vocab_gather_bf16_to_x(p);
    emit_prefix_kv_splice_f16(p);
    emit_gemv_dp4a_v4_impl(p, false, is_ampere_plus, profile_clocks);
    emit_gemv_dp4a_v4_impl(p, true, is_ampere_plus, profile_clocks);
    emit_gemv_gate_up_swiglu_i8_dp4a_v4(p, is_ampere_plus, profile_clocks);
}

fn emit_aux_kernels(p: &mut PtxBuf, arch: &CudaArchProfile, profile_clocks: bool) {
    let is_ampere_plus = arch.is_ampere_plus();
    emit_layernorm_quant_i8(p, profile_clocks);
    emit_add_pos_token_type_embd(p);
    emit_gemm_i8_tc_row_m128(p, arch, profile_clocks);
    emit_gemm_qkv_i8_tc_row_m128(p, arch, profile_clocks);
    emit_gemm_gate_up_swiglu_i8_tc_row_m128(p, arch, profile_clocks);
    emit_gemm_gate_up_swiglu_i8_tc(p, GEMM_GATE_UP_SWIGLU_TC_M64_CFG, arch, profile_clocks);
    emit_gemm_gate_up_swiglu_i8_tc_streamk(p, GEMM_GATE_UP_SWIGLU_TC_M64_SK_CFG, arch, profile_clocks);
    emit_streamk_reduce_swiglu_i8(p, arch, profile_clocks);
    emit_qknorm_rope_hm_pack(p);
    emit_flash_attn_gqa_tc(p, 64, arch, profile_clocks);
    emit_flash_attn_gqa_tc(p, 256, arch, profile_clocks);
    emit_gemv_dp4a_impl(p, false, is_ampere_plus);
    emit_gemv_dp4a_impl(p, true, is_ampere_plus);
    emit_gemv_gate_up_swiglu_i8_dp4a(p, is_ampere_plus);
    emit_gemm_i8_tc(p, GEMM_I8_TC_G128_M128_CFG, arch, profile_clocks);
    emit_flash_attn_gqa_tc_d128_smem(p, arch, profile_clocks);
    if is_ampere_plus {
        emit_flash_attn_gqa_tc(p, 128, arch, profile_clocks);
    } else {
        emit_gemm_gate_up_swiglu_i8_tc_row_m32n32(p, arch, profile_clocks);
    }
    emit_gemm_i8_tc(p, GEMM_I8_TC_G128_M128N64_CFG, arch, profile_clocks);
    emit_gemm_i8_tc_row_m128_impl(p, GEMM_I8_TC_ROW_M128N64_CFG, arch, false, profile_clocks);
    emit_wdown_rot128_p2_quant_i8(p, profile_clocks);
    if is_ampere_plus {
        emit_gemm_gate_up_swiglu_i8_tc_row_impl(
            p,
            GEMM_GATE_UP_SWIGLU_TC_ROW_M64N128_CFG,
            arch,
            profile_clocks,
        );
    }
}

/// Compiles the lean eager Core PTX module (RMSNorm, d=128 FA, TC GEMM/n64, DP4A v4, and prefix/vocab kernels).
pub fn compile_ptx_core(arch: &CudaArchProfile) -> Vec<u8> {
    let mut p = PtxBuf::new(arch);
    emit_core_kernels(&mut p, arch, false);
    let mut bytes = p.s.into_bytes();
    bytes.push(0);
    bytes
}

/// Compiles the lazy Aux PTX module (LayerNorm, BERT pos/token_type, d=64/d=256 FA, legacy DP4A, m64/Stream-K SwiGLU, pure-s32 128x128 All-Row).
pub fn compile_ptx_aux(arch: &CudaArchProfile) -> Vec<u8> {
    let mut p = PtxBuf::new(arch);
    emit_aux_kernels(&mut p, arch, false);
    let mut bytes = p.s.into_bytes();
    bytes.push(0);
    bytes
}

/// Compiles the full CUDA forward-pass PTX module containing all core and auxiliary kernels.
/// When `profile_clocks` is true, Tensor Core GEMM, FlashAttention, DP4A v4 GEMV, RMSNorm,
/// and Split-K/Stream-K reduction kernels accept an optional trailing `p_clock_prof_ptr` parameter
/// and record 5-bucket hardware `%clock64` telemetry; when false, zero clock instructions are emitted.
pub fn compile_ptx(arch: &CudaArchProfile, profile_clocks: bool) -> Vec<u8> {
    let mut p = PtxBuf::new(arch);
    emit_core_kernels(&mut p, arch, profile_clocks);
    emit_aux_kernels(&mut p, arch, profile_clocks);
    let mut bytes = p.s.into_bytes();
    bytes.push(0);
    bytes
}

/// Generates the full CUDA forward-pass PTX module containing all core and auxiliary kernels.
pub fn generate_full_ptx(arch: &CudaArchProfile) -> Vec<u8> {
    compile_ptx(arch, false)
}

