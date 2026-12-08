// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! CUDA Driver API kernel function handle tables for core, auxiliary, and clock-profiling modules.

use crate::gpu::cuda_sys::*;
use crate::gpu::pipelines::PipelineIsaStats;
use crate::gpu::ptx_kernels::{
    flash_attn_tc_dyn_smem_bytes_for_profile, gemm_tc_dyn_smem_bytes_for_profile,
    CUDA_PREFIX_SPLICE_THREADS, CUDA_QKNORM_ROPE_THREADS, CUDA_QKV_PREP_THREADS,
    CUDA_VOCAB_GATHER_THREADS, GEMM_GATE_UP_SWIGLU_ROW_M32N32_CFG,
    GEMM_GATE_UP_SWIGLU_TC_M16_CFG, GEMM_GATE_UP_SWIGLU_TC_M32N64_CFG,
    GEMM_GATE_UP_SWIGLU_TC_M64N64_CFG, GEMM_GATE_UP_SWIGLU_TC_M64_CFG,
    GEMM_GATE_UP_SWIGLU_TC_M64_SK_CFG, GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG,
    GEMM_GATE_UP_SWIGLU_TC_ROW_M64N128_CFG, GEMM_I8_TC_G128_M128N64_CFG, GEMM_I8_TC_G128_M128_CFG,
    GEMM_I8_TC_M16_CFG, GEMM_I8_TC_M32N64_CFG, GEMM_I8_TC_M32_CFG, GEMM_I8_TC_M64_CFG,
    GEMM_I8_TC_ROW_M128N64_CFG, GEMM_I8_TC_ROW_M128_CFG, GEMM_QKV_I8_TC_M16_CFG,
    GEMM_QKV_I8_TC_M32N64_CFG, GEMM_QKV_I8_TC_M32_CFG, GEMM_QKV_I8_TC_M64_CFG,
    GEMM_QKV_I8_TC_ROW_M128_CFG, CudaArchProfile,
};

pub(super) const CUDA_GRAPH_CACHE_CAP: usize = 32;
pub(super) const CUDA_WARP_SIZE: u32 = 32;
pub(super) const CUDA_UPLOAD_CHUNK_BYTES: usize = 32 * 1024 * 1024;
pub(super) const CUDA_MAPPED_OUT_BYTES: usize = 64 * 1024;
pub(super) const CUDA_CORE_KERNEL_COUNT: usize = 29;
pub(super) const CUDA_MAX_AUX_KERNEL_COUNT: usize = 21;
pub(super) const CUDA_TOTAL_KERNEL_COUNT: usize = CUDA_CORE_KERNEL_COUNT + CUDA_MAX_AUX_KERNEL_COUNT;

pub struct CudaCoreFunctions {
    pub rmsnorm_quant_i8: CUfunction,
    pub gelu_quant_i8: CUfunction,
    pub gemm_i8_tc_m16: CUfunction,
    pub gemm_i8_tc_m32: CUfunction,
    pub gemm_i8_tc_m32n64: CUfunction,
    pub gemm_i8_tc_m64: CUfunction,
    pub gemm_qkv_i8_tc_m16: CUfunction,
    pub gemm_qkv_i8_tc_m32: CUfunction,
    pub gemm_qkv_i8_tc_m32n64: CUfunction,
    pub gemm_qkv_i8_tc_m64: CUfunction,
    pub gemm_gate_up_swiglu_i8_tc_m16: CUfunction,
    pub gemm_gate_up_swiglu_i8_tc_m32n64: CUfunction,
    pub gemm_gate_up_swiglu_i8_tc_m64n64: CUfunction,
    pub splitk_reduce_rmsnorm_i8: CUfunction,
    pub splitk_reduce_pool_norm_l2: CUfunction,
    pub splitk_reduce_swiglu_i8: CUfunction,
    pub qkv_prep_hm_pack: CUfunction,
    pub flash_attn_gqa: CUfunction,
    pub flash_attn_gqa_splitkv: CUfunction,
    pub flash_attn_splitkv_reduce: CUfunction,
    pub flash_attn_gqa_tc_d128: Option<CUfunction>,
    pub pool_norm_l2: CUfunction,
    pub vocab_gather_bf16_to_x: CUfunction,
    pub prefix_kv_splice_f16: CUfunction,
    pub gemv_i8_dp4a_v4: CUfunction,
    pub gemv_qkv_i8_dp4a_v4: CUfunction,
    pub gemv_gate_up_swiglu_i8_dp4a_v4: CUfunction,
    pub flash_attn_gqa_tc_d128_1w: CUfunction,
    pub flash_attn_gqa_tc_d128_2w: CUfunction,
    pub gemm_gate_up_swiglu_i8_tc_row_m32n32: Option<CUfunction>,
}

impl CudaCoreFunctions {
    pub(super) fn specs_for_arch(arch: &CudaArchProfile) -> [(&'static str, u32, usize); CUDA_CORE_KERNEL_COUNT] {
        [
            ("rmsnorm_quant_i8", 256, 16384),
            ("gelu_quant_i8", 256, 0),
            (
                "gemm_i8_tc_m16",
                GEMM_I8_TC_M16_CFG.threads(),
                gemm_tc_dyn_smem_bytes_for_profile(&GEMM_I8_TC_M16_CFG, arch, false) as usize,
            ),
            (
                "gemm_i8_tc_m32",
                GEMM_I8_TC_M32_CFG.threads(),
                gemm_tc_dyn_smem_bytes_for_profile(&GEMM_I8_TC_M32_CFG, arch, false) as usize,
            ),
            (
                "gemm_i8_tc_m32n64",
                GEMM_I8_TC_M32N64_CFG.threads(),
                gemm_tc_dyn_smem_bytes_for_profile(&GEMM_I8_TC_M32N64_CFG, arch, false) as usize,
            ),
            (
                "gemm_i8_tc_m64",
                GEMM_I8_TC_M64_CFG.threads(),
                gemm_tc_dyn_smem_bytes_for_profile(&GEMM_I8_TC_M64_CFG, arch, false) as usize,
            ),
            (
                "gemm_qkv_i8_tc_m16",
                GEMM_QKV_I8_TC_M16_CFG.threads(),
                gemm_tc_dyn_smem_bytes_for_profile(&GEMM_QKV_I8_TC_M16_CFG, arch, false) as usize,
            ),
            (
                "gemm_qkv_i8_tc_m32",
                GEMM_QKV_I8_TC_M32_CFG.threads(),
                gemm_tc_dyn_smem_bytes_for_profile(&GEMM_QKV_I8_TC_M32_CFG, arch, false) as usize,
            ),
            (
                "gemm_qkv_i8_tc_m32n64",
                GEMM_QKV_I8_TC_M32N64_CFG.threads(),
                gemm_tc_dyn_smem_bytes_for_profile(&GEMM_QKV_I8_TC_M32N64_CFG, arch, false) as usize,
            ),
            (
                "gemm_qkv_i8_tc_m64",
                GEMM_QKV_I8_TC_M64_CFG.threads(),
                gemm_tc_dyn_smem_bytes_for_profile(&GEMM_QKV_I8_TC_M64_CFG, arch, false) as usize,
            ),
            (
                "gemm_gate_up_swiglu_i8_tc_m16",
                GEMM_GATE_UP_SWIGLU_TC_M16_CFG.threads(),
                gemm_tc_dyn_smem_bytes_for_profile(&GEMM_GATE_UP_SWIGLU_TC_M16_CFG, arch, true)
                    as usize,
            ),
            (
                "gemm_gate_up_swiglu_i8_tc_m32n64",
                GEMM_GATE_UP_SWIGLU_TC_M32N64_CFG.threads(),
                gemm_tc_dyn_smem_bytes_for_profile(&GEMM_GATE_UP_SWIGLU_TC_M32N64_CFG, arch, true)
                    as usize,
            ),
            (
                "gemm_gate_up_swiglu_i8_tc_m64n64",
                GEMM_GATE_UP_SWIGLU_TC_M64N64_CFG.threads(),
                gemm_tc_dyn_smem_bytes_for_profile(&GEMM_GATE_UP_SWIGLU_TC_M64N64_CFG, arch, true)
                    as usize,
            ),
            ("splitk_reduce_rmsnorm_i8", 256, 16384),
            ("splitk_reduce_pool_norm_l2", 256, 0),
            ("splitk_reduce_swiglu_i8", 256, 0),
            ("qkv_prep_hm_pack", CUDA_QKV_PREP_THREADS, 0),
            ("flash_attn_gqa", 128, 0),
            ("flash_attn_gqa_splitkv", 128, 0),
            ("flash_attn_splitkv_reduce", 32, 0),
            if arch.is_ampere_plus() {
                (
                    "gemm_gate_up_swiglu_i8_tc_row_m32n32",
                    GEMM_GATE_UP_SWIGLU_ROW_M32N32_CFG.threads(),
                    gemm_tc_dyn_smem_bytes_for_profile(&GEMM_GATE_UP_SWIGLU_ROW_M32N32_CFG, arch, true)
                        as usize,
                )
            } else {
                (
                    "flash_attn_gqa_tc_d128",
                    128,
                    flash_attn_tc_dyn_smem_bytes_for_profile(128, arch) as usize,
                )
            },
            ("pool_norm_l2", 256, 0),
            ("vocab_gather_bf16_to_x", CUDA_VOCAB_GATHER_THREADS, 0),
            ("prefix_kv_splice_f16", CUDA_PREFIX_SPLICE_THREADS, 0),
            ("gemv_i8_dp4a_v4", 64, 0),
            ("gemv_qkv_i8_dp4a_v4", 64, 0),
            ("gemv_gate_up_swiglu_i8_dp4a_v4", 64, 0),
            ("flash_attn_gqa_tc_d128_1w", 32, 8192),
            ("flash_attn_gqa_tc_d128_2w", 64, 8192),
        ]
    }

    pub(super) fn from_handles(arch: &CudaArchProfile, h: &[CUfunction]) -> Self {
        let is_sm80 = arch.is_ampere_plus();
        Self {
            rmsnorm_quant_i8: h[0],
            gelu_quant_i8: h[1],
            gemm_i8_tc_m16: h[2],
            gemm_i8_tc_m32: h[3],
            gemm_i8_tc_m32n64: h[4],
            gemm_i8_tc_m64: h[5],
            gemm_qkv_i8_tc_m16: h[6],
            gemm_qkv_i8_tc_m32: h[7],
            gemm_qkv_i8_tc_m32n64: h[8],
            gemm_qkv_i8_tc_m64: h[9],
            gemm_gate_up_swiglu_i8_tc_m16: h[10],
            gemm_gate_up_swiglu_i8_tc_m32n64: h[11],
            gemm_gate_up_swiglu_i8_tc_m64n64: h[12],
            splitk_reduce_rmsnorm_i8: h[13],
            splitk_reduce_pool_norm_l2: h[14],
            splitk_reduce_swiglu_i8: h[15],
            qkv_prep_hm_pack: h[16],
            flash_attn_gqa: h[17],
            flash_attn_gqa_splitkv: h[18],
            flash_attn_splitkv_reduce: h[19],
            // Core slot 20 is overloaded by SM tier to keep the Core module compact:
            // on SM 8.0+ it holds `gemm_gate_up_swiglu_i8_tc_row_m32n32` (while
            // `flash_attn_gqa_tc_d128` moves to Aux), whereas on SM 7.5 it holds
            // `flash_attn_gqa_tc_d128` (and row_m32n32 is absent).
            flash_attn_gqa_tc_d128: if is_sm80 { None } else { Some(h[20]) },
            pool_norm_l2: h[21],
            vocab_gather_bf16_to_x: h[22],
            prefix_kv_splice_f16: h[23],
            gemv_i8_dp4a_v4: h[24],
            gemv_qkv_i8_dp4a_v4: h[25],
            gemv_gate_up_swiglu_i8_dp4a_v4: h[26],
            flash_attn_gqa_tc_d128_1w: h[27],
            flash_attn_gqa_tc_d128_2w: h[28],
            gemm_gate_up_swiglu_i8_tc_row_m32n32: if is_sm80 { Some(h[20]) } else { None },
        }
    }

    pub(super) fn as_handles(&self) -> [CUfunction; CUDA_CORE_KERNEL_COUNT] {
        [
            self.rmsnorm_quant_i8,
            self.gelu_quant_i8,
            self.gemm_i8_tc_m16,
            self.gemm_i8_tc_m32,
            self.gemm_i8_tc_m32n64,
            self.gemm_i8_tc_m64,
            self.gemm_qkv_i8_tc_m16,
            self.gemm_qkv_i8_tc_m32,
            self.gemm_qkv_i8_tc_m32n64,
            self.gemm_qkv_i8_tc_m64,
            self.gemm_gate_up_swiglu_i8_tc_m16,
            self.gemm_gate_up_swiglu_i8_tc_m32n64,
            self.gemm_gate_up_swiglu_i8_tc_m64n64,
            self.splitk_reduce_rmsnorm_i8,
            self.splitk_reduce_pool_norm_l2,
            self.splitk_reduce_swiglu_i8,
            self.qkv_prep_hm_pack,
            self.flash_attn_gqa,
            self.flash_attn_gqa_splitkv,
            self.flash_attn_splitkv_reduce,
            // SM-dependent slot 20 alias (matches `from_handles` above).
            self.gemm_gate_up_swiglu_i8_tc_row_m32n32
                .or(self.flash_attn_gqa_tc_d128)
                .expect("core slot 20 populated"),
            self.pool_norm_l2,
            self.vocab_gather_bf16_to_x,
            self.prefix_kv_splice_f16,
            self.gemv_i8_dp4a_v4,
            self.gemv_qkv_i8_dp4a_v4,
            self.gemv_gate_up_swiglu_i8_dp4a_v4,
            self.flash_attn_gqa_tc_d128_1w,
            self.flash_attn_gqa_tc_d128_2w,
        ]
    }
}

pub struct CudaAuxFunctions {
    pub module: CUmodule,
    pub jit_info_log: String,
    pub layernorm_quant_i8: CUfunction,
    pub add_pos_token_type_embd: CUfunction,
    pub gemm_i8_tc_row_m128: CUfunction,
    pub gemm_qkv_i8_tc_row_m128: CUfunction,
    pub gemm_gate_up_swiglu_i8_tc_row_m128: CUfunction,
    pub gemm_gate_up_swiglu_i8_tc_m64: CUfunction,
    pub gemm_gate_up_swiglu_i8_tc_m64_sk: CUfunction,
    pub streamk_reduce_swiglu_i8: CUfunction,
    pub qknorm_rope_hm_pack: CUfunction,
    pub flash_attn_gqa_tc_d64: CUfunction,
    pub flash_attn_gqa_tc_d256: CUfunction,
    pub gemv_i8_dp4a: CUfunction,
    pub gemv_qkv_i8_dp4a: CUfunction,
    pub gemv_gate_up_swiglu_i8_dp4a: CUfunction,
    pub gemm_i8_tc_g128_m128: CUfunction,
    pub flash_attn_gqa_tc_d128_smem: CUfunction,
    pub flash_attn_gqa_tc_d128: Option<CUfunction>,
    pub gemm_gate_up_swiglu_i8_tc_row_m32n32: Option<CUfunction>,
    pub gemm_i8_tc_g128_m128n64: CUfunction,
    pub gemm_i8_tc_row_m128n64: CUfunction,
    pub wdown_rot128_p2_quant_i8: CUfunction,
    pub gemm_gate_up_swiglu_i8_tc_row_m64n128: Option<CUfunction>,
}

// SAFETY: CUDA Driver API module & function handles are thread-safe under `cuCtxSetCurrent`.
unsafe impl Send for CudaAuxFunctions {}
// SAFETY: Function handles are immutable once loaded and thread-safe under `cuCtxSetCurrent`.
unsafe impl Sync for CudaAuxFunctions {}

impl CudaAuxFunctions {
    pub(super) fn specs_for_arch(arch: &CudaArchProfile) -> Vec<(&'static str, u32, usize)> {
        let mut v = vec![
            ("layernorm_quant_i8", 256, 0),
            ("add_pos_token_type_embd", 256, 0),
            (
                "gemm_i8_tc_row_m128",
                GEMM_I8_TC_ROW_M128_CFG.threads(),
                gemm_tc_dyn_smem_bytes_for_profile(&GEMM_I8_TC_ROW_M128_CFG, arch, false) as usize,
            ),
            (
                "gemm_qkv_i8_tc_row_m128",
                GEMM_QKV_I8_TC_ROW_M128_CFG.threads(),
                gemm_tc_dyn_smem_bytes_for_profile(&GEMM_QKV_I8_TC_ROW_M128_CFG, arch, false)
                    as usize,
            ),
            (
                "gemm_gate_up_swiglu_i8_tc_row_m128",
                GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG.threads(),
                gemm_tc_dyn_smem_bytes_for_profile(&GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG, arch, true)
                    as usize,
            ),
            (
                "gemm_gate_up_swiglu_i8_tc_m64",
                GEMM_GATE_UP_SWIGLU_TC_M64_CFG.threads(),
                gemm_tc_dyn_smem_bytes_for_profile(&GEMM_GATE_UP_SWIGLU_TC_M64_CFG, arch, true)
                    as usize,
            ),
            (
                "gemm_gate_up_swiglu_i8_tc_m64_sk",
                GEMM_GATE_UP_SWIGLU_TC_M64_SK_CFG.threads(),
                gemm_tc_dyn_smem_bytes_for_profile(&GEMM_GATE_UP_SWIGLU_TC_M64_SK_CFG, arch, true)
                    as usize,
            ),
            ("streamk_reduce_swiglu_i8", 256, 0),
            ("qknorm_rope_hm_pack", CUDA_QKNORM_ROPE_THREADS, 0),
            (
                "flash_attn_gqa_tc_d64",
                128,
                flash_attn_tc_dyn_smem_bytes_for_profile(64, arch) as usize,
            ),
            (
                "flash_attn_gqa_tc_d256",
                128,
                flash_attn_tc_dyn_smem_bytes_for_profile(256, arch) as usize,
            ),
            ("gemv_i8_dp4a", 128, 0),
            ("gemv_qkv_i8_dp4a", 128, 0),
            ("gemv_gate_up_swiglu_i8_dp4a", 256, 0),
            (
                "gemm_i8_tc_g128_m128",
                GEMM_I8_TC_G128_M128_CFG.threads(),
                gemm_tc_dyn_smem_bytes_for_profile(&GEMM_I8_TC_G128_M128_CFG, arch, false) as usize,
            ),
            ("flash_attn_gqa_tc_d128_smem", 128, 0),
            if arch.is_ampere_plus() {
                (
                    "flash_attn_gqa_tc_d128",
                    128,
                    flash_attn_tc_dyn_smem_bytes_for_profile(128, arch) as usize,
                )
            } else {
                (
                    "gemm_gate_up_swiglu_i8_tc_row_m32n32",
                    GEMM_GATE_UP_SWIGLU_ROW_M32N32_CFG.threads(),
                    gemm_tc_dyn_smem_bytes_for_profile(
                        &GEMM_GATE_UP_SWIGLU_ROW_M32N32_CFG,
                        arch,
                        true,
                    ) as usize,
                )
            },
            (
                "gemm_i8_tc_g128_m128n64",
                GEMM_I8_TC_G128_M128N64_CFG.threads(),
                gemm_tc_dyn_smem_bytes_for_profile(&GEMM_I8_TC_G128_M128N64_CFG, arch, false)
                    as usize,
            ),
            (
                "gemm_i8_tc_row_m128n64",
                GEMM_I8_TC_ROW_M128N64_CFG.threads(),
                gemm_tc_dyn_smem_bytes_for_profile(&GEMM_I8_TC_ROW_M128N64_CFG, arch, false)
                    as usize,
            ),
            ("wdown_rot128_p2_quant_i8", 256, 33280),
        ];
        if arch.is_ampere_plus() {
            v.push((
                "gemm_gate_up_swiglu_i8_tc_row_m64n128",
                GEMM_GATE_UP_SWIGLU_TC_ROW_M64N128_CFG.threads(),
                gemm_tc_dyn_smem_bytes_for_profile(&GEMM_GATE_UP_SWIGLU_TC_ROW_M64N128_CFG, arch, true)
                    as usize,
            ));
        }
        v
    }

    pub(super) fn from_handles(arch: &CudaArchProfile, module: CUmodule, jit_info_log: String, h: &[CUfunction]) -> Self {
        let is_sm80 = arch.is_ampere_plus();
        Self {
            module,
            jit_info_log,
            layernorm_quant_i8: h[0],
            add_pos_token_type_embd: h[1],
            gemm_i8_tc_row_m128: h[2],
            gemm_qkv_i8_tc_row_m128: h[3],
            gemm_gate_up_swiglu_i8_tc_row_m128: h[4],
            gemm_gate_up_swiglu_i8_tc_m64: h[5],
            gemm_gate_up_swiglu_i8_tc_m64_sk: h[6],
            streamk_reduce_swiglu_i8: h[7],
            qknorm_rope_hm_pack: h[8],
            flash_attn_gqa_tc_d64: h[9],
            flash_attn_gqa_tc_d256: h[10],
            gemv_i8_dp4a: h[11],
            gemv_qkv_i8_dp4a: h[12],
            gemv_gate_up_swiglu_i8_dp4a: h[13],
            gemm_i8_tc_g128_m128: h[14],
            flash_attn_gqa_tc_d128_smem: h[15],
            flash_attn_gqa_tc_d128: if is_sm80 { Some(h[16]) } else { None },
            gemm_gate_up_swiglu_i8_tc_row_m32n32: if is_sm80 { None } else { Some(h[16]) },
            gemm_i8_tc_g128_m128n64: h[17],
            gemm_i8_tc_row_m128n64: h[18],
            wdown_rot128_p2_quant_i8: h[19],
            gemm_gate_up_swiglu_i8_tc_row_m64n128: if is_sm80 { Some(h[20]) } else { None },
        }
    }

    pub(super) fn as_handles_for_arch(&self) -> Vec<CUfunction> {
        let mut v = vec![
            self.layernorm_quant_i8,
            self.add_pos_token_type_embd,
            self.gemm_i8_tc_row_m128,
            self.gemm_qkv_i8_tc_row_m128,
            self.gemm_gate_up_swiglu_i8_tc_row_m128,
            self.gemm_gate_up_swiglu_i8_tc_m64,
            self.gemm_gate_up_swiglu_i8_tc_m64_sk,
            self.streamk_reduce_swiglu_i8,
            self.qknorm_rope_hm_pack,
            self.flash_attn_gqa_tc_d64,
            self.flash_attn_gqa_tc_d256,
            self.gemv_i8_dp4a,
            self.gemv_qkv_i8_dp4a,
            self.gemv_gate_up_swiglu_i8_dp4a,
            self.gemm_i8_tc_g128_m128,
            self.flash_attn_gqa_tc_d128_smem,
            self.flash_attn_gqa_tc_d128
                .or(self.gemm_gate_up_swiglu_i8_tc_row_m32n32)
                .expect("aux slot 16 populated"),
            self.gemm_i8_tc_g128_m128n64,
            self.gemm_i8_tc_row_m128n64,
            self.wdown_rot128_p2_quant_i8,
        ];
        if let Some(f) = self.gemm_gate_up_swiglu_i8_tc_row_m64n128 {
            v.push(f);
        }
        v
    }
}

pub struct CudaFunctions {
    pub rmsnorm_quant_i8: CUfunction,
    pub gemm_i8_tc_m16: CUfunction,
    pub gemm_i8_tc_m32: CUfunction,
    pub gemm_i8_tc_m32n64: CUfunction,
    pub gemm_i8_tc_m64: CUfunction,
    pub gemm_i8_tc_g128_m128: CUfunction,
    pub gemm_i8_tc_g128_m128n64: CUfunction,
    pub gemm_i8_tc_row_m128: CUfunction,
    pub gemm_i8_tc_row_m128n64: CUfunction,
    pub gemm_qkv_i8_tc_m16: CUfunction,
    pub gemm_qkv_i8_tc_m32: CUfunction,
    pub gemm_qkv_i8_tc_m32n64: CUfunction,
    pub gemm_qkv_i8_tc_m64: CUfunction,
    pub gemm_qkv_i8_tc_row_m128: CUfunction,
    pub gemm_gate_up_swiglu_i8_tc_m16: CUfunction,
    pub gemm_gate_up_swiglu_i8_tc_m32n64: CUfunction,
    pub gemm_gate_up_swiglu_i8_tc_m64: CUfunction,
    pub gemm_gate_up_swiglu_i8_tc_m64n64: CUfunction,
    pub gemm_gate_up_swiglu_i8_tc_m64_sk: CUfunction,
    pub gemm_gate_up_swiglu_i8_tc_row_m128: CUfunction,
    pub gemm_gate_up_swiglu_i8_tc_row_m64n128: Option<CUfunction>,
    pub splitk_reduce_rmsnorm_i8: CUfunction,
    pub splitk_reduce_pool_norm_l2: CUfunction,
    pub splitk_reduce_swiglu_i8: CUfunction,
    pub streamk_reduce_swiglu_i8: CUfunction,
    pub qknorm_rope_hm_pack: CUfunction,
    pub qkv_prep_hm_pack: CUfunction,
    pub flash_attn_gqa: CUfunction,
    pub flash_attn_gqa_splitkv: CUfunction,
    pub flash_attn_splitkv_reduce: CUfunction,
    pub flash_attn_gqa_tc_d64: CUfunction,
    pub flash_attn_gqa_tc_d128: CUfunction,
    pub flash_attn_gqa_tc_d128_1w: CUfunction,
    pub flash_attn_gqa_tc_d128_2w: CUfunction,
    pub flash_attn_gqa_tc_d128_smem: CUfunction,
    pub flash_attn_gqa_tc_d256: CUfunction,
    pub pool_norm_l2: CUfunction,
    pub vocab_gather_bf16_to_x: CUfunction,
    pub prefix_kv_splice_f16: CUfunction,
    pub gemv_i8_dp4a: CUfunction,
    pub gemv_qkv_i8_dp4a: CUfunction,
    pub gemv_gate_up_swiglu_i8_dp4a: CUfunction,
    pub gemv_i8_dp4a_v4: CUfunction,
    pub gemv_qkv_i8_dp4a_v4: CUfunction,
    pub gemv_gate_up_swiglu_i8_dp4a_v4: CUfunction,
    pub layernorm_quant_i8: CUfunction,
    pub gelu_quant_i8: CUfunction,
    pub wdown_rot128_p2_quant_i8: CUfunction,
    pub add_pos_token_type_embd: CUfunction,
    pub gemm_gate_up_swiglu_i8_tc_row_m32n32: CUfunction,
}

impl CudaFunctions {
    pub(super) fn from_core_and_aux(arch: &CudaArchProfile, c: &[CUfunction], a: &[CUfunction]) -> Self {
        let is_sm80 = arch.is_ampere_plus();
        Self {
            rmsnorm_quant_i8: c[0],
            gelu_quant_i8: c[1],
            gemm_i8_tc_m16: c[2],
            gemm_i8_tc_m32: c[3],
            gemm_i8_tc_m32n64: c[4],
            gemm_i8_tc_m64: c[5],
            gemm_qkv_i8_tc_m16: c[6],
            gemm_qkv_i8_tc_m32: c[7],
            gemm_qkv_i8_tc_m32n64: c[8],
            gemm_qkv_i8_tc_m64: c[9],
            gemm_gate_up_swiglu_i8_tc_m16: c[10],
            gemm_gate_up_swiglu_i8_tc_m32n64: c[11],
            gemm_gate_up_swiglu_i8_tc_m64n64: c[12],
            splitk_reduce_rmsnorm_i8: c[13],
            splitk_reduce_pool_norm_l2: c[14],
            splitk_reduce_swiglu_i8: c[15],
            qkv_prep_hm_pack: c[16],
            flash_attn_gqa: c[17],
            flash_attn_gqa_splitkv: c[18],
            flash_attn_splitkv_reduce: c[19],
            flash_attn_gqa_tc_d128: if is_sm80 { a[16] } else { c[20] },
            pool_norm_l2: c[21],
            vocab_gather_bf16_to_x: c[22],
            prefix_kv_splice_f16: c[23],
            gemv_i8_dp4a_v4: c[24],
            gemv_qkv_i8_dp4a_v4: c[25],
            gemv_gate_up_swiglu_i8_dp4a_v4: c[26],
            flash_attn_gqa_tc_d128_1w: c[27],
            flash_attn_gqa_tc_d128_2w: c[28],
            flash_attn_gqa_tc_d128_smem: a[15],
            gemm_gate_up_swiglu_i8_tc_row_m32n32: if is_sm80 { c[20] } else { a[16] },
            layernorm_quant_i8: a[0],
            add_pos_token_type_embd: a[1],
            gemm_i8_tc_row_m128: a[2],
            gemm_qkv_i8_tc_row_m128: a[3],
            gemm_gate_up_swiglu_i8_tc_row_m128: a[4],
            gemm_gate_up_swiglu_i8_tc_m64: a[5],
            gemm_gate_up_swiglu_i8_tc_m64_sk: a[6],
            streamk_reduce_swiglu_i8: a[7],
            qknorm_rope_hm_pack: a[8],
            flash_attn_gqa_tc_d64: a[9],
            flash_attn_gqa_tc_d256: a[10],
            gemv_i8_dp4a: a[11],
            gemv_qkv_i8_dp4a: a[12],
            gemv_gate_up_swiglu_i8_dp4a: a[13],
            gemm_i8_tc_g128_m128: a[14],
            gemm_i8_tc_g128_m128n64: a[17],
            gemm_i8_tc_row_m128n64: a[18],
            wdown_rot128_p2_quant_i8: a[19],
            gemm_gate_up_swiglu_i8_tc_row_m64n128: if is_sm80 { Some(a[20]) } else { None },
        }
    }
}

pub struct CudaClockFunctions {
    pub module: CUmodule,
    pub fns: CudaFunctions,
    pub isa_stats: Vec<PipelineIsaStats>,
}

// SAFETY: CUDA Driver API module & function handles are thread-safe under `cuCtxSetCurrent`.
unsafe impl Send for CudaClockFunctions {}
// SAFETY: Function handles are immutable once loaded and thread-safe under `cuCtxSetCurrent`.
unsafe impl Sync for CudaClockFunctions {}

