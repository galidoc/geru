//! Precompiled SPIR-V compute pipelines and typed push-constant ABIs.

use std::ptr;

use super::vk_sys::*;

const SPV_RMSNORM_QUANT_Q8_1: &[u8] = include_bytes!("shaders/spv/rmsnorm_quant_q8_1.spv");
const SPV_RMSNORM_QUANT_Q8_1_H2P: &[u8] = include_bytes!("shaders/spv/rmsnorm_quant_q8_1_h2p.spv");
const SPV_GEMV_TETRAD_DP4A: &[u8] = include_bytes!("shaders/spv/gemv_tetrad_dp4a.spv");
const SPV_GEMM_TETRAD_DP4A_TILED: &[u8] = include_bytes!("shaders/spv/gemm_tetrad_dp4a_tiled.spv");
const SPV_GEMM_QKV_TETRAD_DP4A: &[u8] = include_bytes!("shaders/spv/gemm_qkv_tetrad_dp4a.spv");
const SPV_GEMM_GATE_UP_SWIGLU_DP4A: &[u8] = include_bytes!("shaders/spv/gemm_gate_up_swiglu_dp4a.spv");
const SPV_GEMV_GATE_UP_SWIGLU_DP4A: &[u8] = include_bytes!("shaders/spv/gemv_gate_up_swiglu_dp4a.spv");
const SPV_GEMM_TETRAD_COOPMAT_M32: &[u8] = include_bytes!("shaders/spv/gemm_tetrad_coopmat_m32.spv");
const SPV_GEMM_TETRAD_COOPMAT_M64: &[u8] = include_bytes!("shaders/spv/gemm_tetrad_coopmat_m64.spv");
const SPV_GEMM_QKV_TETRAD_COOPMAT_M32: &[u8] =
    include_bytes!("shaders/spv/gemm_qkv_tetrad_coopmat_m32.spv");
const SPV_GEMM_QKV_TETRAD_COOPMAT_M64: &[u8] =
    include_bytes!("shaders/spv/gemm_qkv_tetrad_coopmat_m64.spv");
const SPV_GEMM_GATE_UP_SWIGLU_COOPMAT_M32: &[u8] =
    include_bytes!("shaders/spv/gemm_gate_up_swiglu_coopmat_m32.spv");
const SPV_GEMM_GATE_UP_SWIGLU_COOPMAT_M64: &[u8] =
    include_bytes!("shaders/spv/gemm_gate_up_swiglu_coopmat_m64.spv");
const SPV_GEMM_I8_IMMA_M32: &[u8] = include_bytes!("shaders/spv/gemm_i8_imma_m32.spv");
const SPV_GEMM_I8_IMMA_M64: &[u8] = include_bytes!("shaders/spv/gemm_i8_imma_m64.spv");
const SPV_GEMM_QKV_I8_IMMA_M32: &[u8] = include_bytes!("shaders/spv/gemm_qkv_i8_imma_m32.spv");
const SPV_GEMM_QKV_I8_IMMA_M64: &[u8] = include_bytes!("shaders/spv/gemm_qkv_i8_imma_m64.spv");
const SPV_GEMM_GATE_UP_SWIGLU_I8_IMMA_M32: &[u8] =
    include_bytes!("shaders/spv/gemm_gate_up_swiglu_i8_imma_m32.spv");
const SPV_GEMM_GATE_UP_SWIGLU_I8_IMMA_M64: &[u8] =
    include_bytes!("shaders/spv/gemm_gate_up_swiglu_i8_imma_m64.spv");
const SPV_GGUF_FALLBACK_GEMM: &[u8] = include_bytes!("shaders/spv/gguf_fallback_gemm.spv");
const SPV_GATE_UP_SWIGLU_FUSED: &[u8] = include_bytes!("shaders/spv/gate_up_swiglu_fused.spv");
const SPV_QKNORM_ROPE_HM_PACK: &[u8] = include_bytes!("shaders/spv/qknorm_rope_hm_pack.spv");
const SPV_FLASH_ATTN_GQA: &[u8] = include_bytes!("shaders/spv/flash_attn_gqa.spv");
const SPV_FLASH_ATTN_GQA_COOPMAT_D128: &[u8] =
    include_bytes!("shaders/spv/flash_attn_gqa_coopmat_d128.spv");
const SPV_FLASH_ATTN_GQA_COOPMAT_D128_W2: &[u8] =
    include_bytes!("shaders/spv/flash_attn_gqa_coopmat_d128_w2.spv");
const SPV_FLASH_ATTN_GQA_COOPMAT_D256: &[u8] =
    include_bytes!("shaders/spv/flash_attn_gqa_coopmat_d256.spv");
const SPV_GEMM_TETRAD_COOPMAT_M32_CLK: &[u8] =
    include_bytes!("shaders/spv/gemm_tetrad_coopmat_m32_clk.spv");
const SPV_GEMM_TETRAD_COOPMAT_M64_CLK: &[u8] =
    include_bytes!("shaders/spv/gemm_tetrad_coopmat_m64_clk.spv");
const SPV_GEMM_QKV_TETRAD_COOPMAT_M32_CLK: &[u8] =
    include_bytes!("shaders/spv/gemm_qkv_tetrad_coopmat_m32_clk.spv");
const SPV_GEMM_QKV_TETRAD_COOPMAT_M64_CLK: &[u8] =
    include_bytes!("shaders/spv/gemm_qkv_tetrad_coopmat_m64_clk.spv");
const SPV_GEMM_GATE_UP_SWIGLU_COOPMAT_M32_CLK: &[u8] =
    include_bytes!("shaders/spv/gemm_gate_up_swiglu_coopmat_m32_clk.spv");
const SPV_GEMM_GATE_UP_SWIGLU_COOPMAT_M64_CLK: &[u8] =
    include_bytes!("shaders/spv/gemm_gate_up_swiglu_coopmat_m64_clk.spv");
const SPV_FLASH_ATTN_GQA_COOPMAT_D128_CLK: &[u8] =
    include_bytes!("shaders/spv/flash_attn_gqa_coopmat_d128_clk.spv");
const SPV_FLASH_ATTN_GQA_COOPMAT_D128_W2_CLK: &[u8] =
    include_bytes!("shaders/spv/flash_attn_gqa_coopmat_d128_w2_clk.spv");
const SPV_FLASH_ATTN_GQA_COOPMAT_D256_CLK: &[u8] =
    include_bytes!("shaders/spv/flash_attn_gqa_coopmat_d256_clk.spv");
const SPV_GEMM_I8_IMMA_M32_CLK: &[u8] = include_bytes!("shaders/spv/gemm_i8_imma_m32_clk.spv");
const SPV_GEMM_I8_IMMA_M64_CLK: &[u8] = include_bytes!("shaders/spv/gemm_i8_imma_m64_clk.spv");
const SPV_GEMM_QKV_I8_IMMA_M32_CLK: &[u8] = include_bytes!("shaders/spv/gemm_qkv_i8_imma_m32_clk.spv");
const SPV_GEMM_QKV_I8_IMMA_M64_CLK: &[u8] = include_bytes!("shaders/spv/gemm_qkv_i8_imma_m64_clk.spv");
const SPV_GEMM_GATE_UP_SWIGLU_I8_IMMA_M32_CLK: &[u8] =
    include_bytes!("shaders/spv/gemm_gate_up_swiglu_i8_imma_m32_clk.spv");
const SPV_GEMM_GATE_UP_SWIGLU_I8_IMMA_M64_CLK: &[u8] =
    include_bytes!("shaders/spv/gemm_gate_up_swiglu_i8_imma_m64_clk.spv");
const SPV_POOL_NORM_L2: &[u8] = include_bytes!("shaders/spv/pool_norm_l2.spv");

pub const MAX_PUSH_CONSTANT_BYTES: u32 = 128;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RmsNormQuantPc {
    pub x_ptr: u64,
    pub res_ptr: u64,
    pub gamma_ptr: u64,
    pub out_f32_ptr: u64,
    pub out_q8_ptr: u64,
    pub out_f16_ptr: u64,
    pub m: u32,
    pub k: u32,
    pub eps: f32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TetradGemmPc {
    pub w_ptr: u64,
    pub x_q8_ptr: u64,
    pub bias_ptr: u64,
    pub out_ptr: u64,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QkvTetradGemmPc {
    pub wq_ptr: u64,
    pub wk_ptr: u64,
    pub wv_ptr: u64,
    pub x_q8_ptr: u64,
    pub bq_ptr: u64,
    pub bk_ptr: u64,
    pub bv_ptr: u64,
    pub oq_ptr: u64,
    pub ok_ptr: u64,
    pub ov_ptr: u64,
    pub m: u32,
    pub nq: u32,
    pub nk: u32,
    pub nv: u32,
    pub k: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GateUpSwigluGemmPc {
    pub wg_ptr: u64,
    pub wu_ptr: u64,
    pub x_q8_ptr: u64,
    pub out_f32_ptr: u64,
    pub out_q8_ptr: u64,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FallbackGemmPc {
    pub w_ptr: u64,
    pub x_f32_ptr: u64,
    pub x_q8_ptr: u64,
    pub bias_ptr: u64,
    pub out_ptr: u64,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub type_id: u32,
    pub flags: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GateUpSwigluPc {
    pub gate_ptr: u64,
    pub up_ptr: u64,
    pub out_f32_ptr: u64,
    pub out_q8_ptr: u64,
    pub m: u32,
    pub d_ffn: u32,
    pub flags: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QkNormRopePc {
    pub q_ptr: u64,
    pub k_tm_ptr: u64,
    pub v_tm_ptr: u64,
    pub k_hm_ptr: u64,
    pub v_hm_ptr: u64,
    pub q_norm_ptr: u64,
    pub k_norm_ptr: u64,
    pub cos_ptr: u64,
    pub sin_ptr: u64,
    pub q_pos_ptr: u64,
    pub m: u32,
    pub h_q: u32,
    pub h_kv: u32,
    pub head_dim: u32,
    pub kv_stride: u32,
    pub kv_write_offset: u32,
    pub pos_offset: u32,
    pub eps: f32,
    pub flags: u32,
    pub q_slice_pos: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FlashAttnGqaPc {
    pub q_ptr: u64,
    pub k_hm_ptr: u64,
    pub v_hm_ptr: u64,
    pub out_ptr: u64,
    pub q_pos_ptr: u64,
    pub kv_blocked_ptr: u64,
    pub doc_span_ptr: u64,
    pub attn_weights_ptr: u64,
    pub out_q8_ptr: u64,
    pub m: u32,
    pub kv_len: u32,
    pub kv_stride: u32,
    pub h_q: u32,
    pub h_kv: u32,
    pub head_dim: u32,
    pub pos_offset: u32,
    pub mask_type: u32,
    pub scale: f32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TetradGemmClkPc {
    pub w_ptr: u64,
    pub x_q8_ptr: u64,
    pub bias_ptr: u64,
    pub out_ptr: u64,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub flags: u32,
    pub clock_prof_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QkvTetradGemmClkPc {
    pub wq_ptr: u64,
    pub wk_ptr: u64,
    pub wv_ptr: u64,
    pub x_q8_ptr: u64,
    pub bq_ptr: u64,
    pub bk_ptr: u64,
    pub bv_ptr: u64,
    pub oq_ptr: u64,
    pub ok_ptr: u64,
    pub ov_ptr: u64,
    pub m: u32,
    pub nq: u32,
    pub nk: u32,
    pub nv: u32,
    pub k: u32,
    pub flags: u32,
    pub clock_prof_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GateUpSwigluGemmClkPc {
    pub wg_ptr: u64,
    pub wu_ptr: u64,
    pub x_q8_ptr: u64,
    pub out_f32_ptr: u64,
    pub out_q8_ptr: u64,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub flags: u32,
    pub clock_prof_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FlashAttnGqaClkPc {
    pub q_ptr: u64,
    pub k_hm_ptr: u64,
    pub v_hm_ptr: u64,
    pub out_ptr: u64,
    pub q_pos_ptr: u64,
    pub kv_blocked_ptr: u64,
    pub doc_span_ptr: u64,
    pub attn_weights_ptr: u64,
    pub out_q8_ptr: u64,
    pub m: u32,
    pub kv_len: u32,
    pub kv_stride: u32,
    pub h_q: u32,
    pub h_kv: u32,
    pub head_dim: u32,
    pub pos_offset: u32,
    pub mask_type: u32,
    pub scale: f32,
    pub flags: u32,
    pub clock_prof_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PoolNormL2Pc {
    pub x_ptr: u64,
    pub gamma_ptr: u64,
    pub out_ptr: u64,
    pub pool_indices_ptr: u64,
    pub num_items: u32,
    pub seq_len: u32,
    pub d_model: u32,
    pub d_mrl: u32,
    pub pooling_type: u32,
    pub eps: f32,
    pub flags: u32,
    pub _pad: u32,
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct PipelineIsaStatistic {
    pub name: String,
    pub description: String,
    pub value: String,
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct PipelineInternalReprSummary {
    pub name: String,
    pub description: String,
    pub is_text: bool,
    pub data_size: usize,
    pub preview: String,
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct PipelineIsaStats {
    pub pipeline_name: String,
    pub executable_name: String,
    pub executable_description: String,
    pub subgroup_size: u32,
    pub vgpr_count: Option<u64>,
    pub sgpr_count: Option<u64>,
    pub shared_mem_bytes: Option<u64>,
    pub local_spill_bytes: Option<u64>,
    pub instruction_count: Option<u64>,
    pub binary_size_bytes: Option<u64>,
    pub occupancy_pct: Option<f64>,
    /// Register count of the `_clk` `%clock64`-instrumented variant (if compiled/inspected).
    #[serde(default)]
    pub clk_vgpr_count: Option<u64>,
    /// Theoretical SM occupancy (%) of the `_clk` `%clock64`-instrumented variant.
    #[serde(default)]
    pub clk_occupancy_pct: Option<f64>,
    /// Local spill bytes of the `_clk` `%clock64`-instrumented variant (must remain 0).
    #[serde(default)]
    pub clk_local_spill_bytes: Option<u64>,
    pub raw_statistics: Vec<PipelineIsaStatistic>,
    pub internal_reprs: Vec<PipelineInternalReprSummary>,
    pub driver_notes: Vec<String>,
}

pub struct ComputePipelines {
    pub layout: VkPipelineLayout,
    pub cache: VkPipelineCache,
    pub rmsnorm_quant_q8_1: VkPipeline,
    pub rmsnorm_quant_q8_1_h2p: VkPipeline,
    pub gemv_tetrad_dp4a: VkPipeline,
    pub gemm_tetrad_dp4a_tiled: VkPipeline,
    pub gemm_qkv_tetrad_dp4a: VkPipeline,
    pub gemm_gate_up_swiglu_dp4a: VkPipeline,
    pub gemv_gate_up_swiglu_dp4a: VkPipeline,
    pub gemm_tetrad_coopmat_m32: VkPipeline,
    pub gemm_tetrad_coopmat_m64: VkPipeline,
    pub gemm_qkv_tetrad_coopmat_m32: VkPipeline,
    pub gemm_qkv_tetrad_coopmat_m64: VkPipeline,
    pub gemm_gate_up_swiglu_coopmat_m32: VkPipeline,
    pub gemm_gate_up_swiglu_coopmat_m64: VkPipeline,
    pub gemm_i8_imma_m32: VkPipeline,
    pub gemm_i8_imma_m64: VkPipeline,
    pub gemm_qkv_i8_imma_m32: VkPipeline,
    pub gemm_qkv_i8_imma_m64: VkPipeline,
    pub gemm_gate_up_swiglu_i8_imma_m32: VkPipeline,
    pub gemm_gate_up_swiglu_i8_imma_m64: VkPipeline,
    pub gguf_fallback_gemm: VkPipeline,
    pub gate_up_swiglu_fused: VkPipeline,
    pub qknorm_rope_hm_pack: VkPipeline,
    pub flash_attn_gqa: VkPipeline,
    pub flash_attn_gqa_coopmat_d128: VkPipeline,
    pub flash_attn_gqa_coopmat_d128_w2: VkPipeline,
    pub flash_attn_gqa_coopmat_d256: VkPipeline,
    pub pool_norm_l2: VkPipeline,
}

// SAFETY: Vulkan pipeline handles are immutable once created and thread-safe for binding.
unsafe impl Send for ComputePipelines {}
// SAFETY: Vulkan pipeline handles are immutable once created and thread-safe for binding.
unsafe impl Sync for ComputePipelines {}

/// Opt-in `VK_KHR_shader_clock` instrumented CoopMat compute pipelines (compiled lazily on demand).
pub struct ClockComputePipelines {
    pub gemm_tetrad_coopmat_m32: VkPipeline,
    pub gemm_tetrad_coopmat_m64: VkPipeline,
    pub gemm_qkv_tetrad_coopmat_m32: VkPipeline,
    pub gemm_qkv_tetrad_coopmat_m64: VkPipeline,
    pub gemm_gate_up_swiglu_coopmat_m32: VkPipeline,
    pub gemm_gate_up_swiglu_coopmat_m64: VkPipeline,
    pub gemm_i8_imma_m32: VkPipeline,
    pub gemm_i8_imma_m64: VkPipeline,
    pub gemm_qkv_i8_imma_m32: VkPipeline,
    pub gemm_qkv_i8_imma_m64: VkPipeline,
    pub gemm_gate_up_swiglu_i8_imma_m32: VkPipeline,
    pub gemm_gate_up_swiglu_i8_imma_m64: VkPipeline,
    pub flash_attn_gqa_coopmat_d128: VkPipeline,
    pub flash_attn_gqa_coopmat_d128_w2: VkPipeline,
    pub flash_attn_gqa_coopmat_d256: VkPipeline,
}

// SAFETY: Vulkan pipeline handles are immutable once created and thread-safe for binding.
unsafe impl Send for ClockComputePipelines {}
// SAFETY: Vulkan pipeline handles are immutable once created and thread-safe for binding.
unsafe impl Sync for ClockComputePipelines {}

impl ClockComputePipelines {
    pub fn pipeline_specs(enable_imma: bool) -> Vec<(&'static [u8], &'static str)> {
        let mut specs = vec![
            (SPV_GEMM_TETRAD_COOPMAT_M32_CLK, "gemm_tetrad_coopmat_m32_clk"),
            (SPV_GEMM_TETRAD_COOPMAT_M64_CLK, "gemm_tetrad_coopmat_m64_clk"),
            (SPV_GEMM_QKV_TETRAD_COOPMAT_M32_CLK, "gemm_qkv_tetrad_coopmat_m32_clk"),
            (SPV_GEMM_QKV_TETRAD_COOPMAT_M64_CLK, "gemm_qkv_tetrad_coopmat_m64_clk"),
            (SPV_GEMM_GATE_UP_SWIGLU_COOPMAT_M32_CLK, "gemm_gate_up_swiglu_coopmat_m32_clk"),
            (SPV_GEMM_GATE_UP_SWIGLU_COOPMAT_M64_CLK, "gemm_gate_up_swiglu_coopmat_m64_clk"),
            (SPV_FLASH_ATTN_GQA_COOPMAT_D128_CLK, "flash_attn_gqa_coopmat_d128_clk"),
            (SPV_FLASH_ATTN_GQA_COOPMAT_D128_W2_CLK, "flash_attn_gqa_coopmat_d128_w2_clk"),
            (SPV_FLASH_ATTN_GQA_COOPMAT_D256_CLK, "flash_attn_gqa_coopmat_d256_clk"),
        ];
        if enable_imma {
            specs.extend_from_slice(&[
                (SPV_GEMM_I8_IMMA_M32_CLK, "gemm_i8_imma_m32_clk"),
                (SPV_GEMM_I8_IMMA_M64_CLK, "gemm_i8_imma_m64_clk"),
                (SPV_GEMM_QKV_I8_IMMA_M32_CLK, "gemm_qkv_i8_imma_m32_clk"),
                (SPV_GEMM_QKV_I8_IMMA_M64_CLK, "gemm_qkv_i8_imma_m64_clk"),
                (SPV_GEMM_GATE_UP_SWIGLU_I8_IMMA_M32_CLK, "gemm_gate_up_swiglu_i8_imma_m32_clk"),
                (SPV_GEMM_GATE_UP_SWIGLU_I8_IMMA_M64_CLK, "gemm_gate_up_swiglu_i8_imma_m64_clk"),
            ]);
        }
        specs
    }

    /// # Safety
    /// `device` must be a valid live `VkDevice`, `fns` must provide loaded device dispatch
    /// pointers for `device`, and `base.layout` / `base.cache` must belong to `device`.
    pub unsafe fn new(
        device: VkDevice,
        fns: &DeviceFns,
        base: &ComputePipelines,
        enable_imma: bool,
        pin_subgroup_32: bool,
        require_full_subgroups: bool,
    ) -> Result<Self, String> {
        let specs = Self::pipeline_specs(enable_imma);
        // SAFETY: Caller guarantees valid `device`, `fns`, `base.layout`, and `base.cache`.
        let created = unsafe {
            create_compute_pipelines_batch_with_flags(
                device,
                fns,
                base.layout,
                base.cache,
                &specs,
                0,
                pin_subgroup_32,
                require_full_subgroups,
            )?
        };
        Ok(Self {
            gemm_tetrad_coopmat_m32: created[0],
            gemm_tetrad_coopmat_m64: created[1],
            gemm_qkv_tetrad_coopmat_m32: created[2],
            gemm_qkv_tetrad_coopmat_m64: created[3],
            gemm_gate_up_swiglu_coopmat_m32: created[4],
            gemm_gate_up_swiglu_coopmat_m64: created[5],
            gemm_i8_imma_m32: if enable_imma { created[9] } else { ptr::null_mut() },
            gemm_i8_imma_m64: if enable_imma { created[10] } else { ptr::null_mut() },
            gemm_qkv_i8_imma_m32: if enable_imma { created[11] } else { ptr::null_mut() },
            gemm_qkv_i8_imma_m64: if enable_imma { created[12] } else { ptr::null_mut() },
            gemm_gate_up_swiglu_i8_imma_m32: if enable_imma { created[13] } else { ptr::null_mut() },
            gemm_gate_up_swiglu_i8_imma_m64: if enable_imma { created[14] } else { ptr::null_mut() },
            flash_attn_gqa_coopmat_d128: created[6],
            flash_attn_gqa_coopmat_d128_w2: created[7],
            flash_attn_gqa_coopmat_d256: created[8],
        })
    }

    /// Destroys all cooperative-matrix compute pipelines created by this bundle.
    ///
    /// # Safety
    ///
    /// `device` must match the owning `VkDevice` of these pipelines, `fns` must be valid, and no in-flight command buffers may reference them.
    pub unsafe fn destroy(&mut self, device: VkDevice, fns: &DeviceFns) {
        // SAFETY: All pipelines belong to `device` and no queued command buffers still reference them.
        unsafe {
            for p in [
                &mut self.gemm_tetrad_coopmat_m32,
                &mut self.gemm_tetrad_coopmat_m64,
                &mut self.gemm_qkv_tetrad_coopmat_m32,
                &mut self.gemm_qkv_tetrad_coopmat_m64,
                &mut self.gemm_gate_up_swiglu_coopmat_m32,
                &mut self.gemm_gate_up_swiglu_coopmat_m64,
                &mut self.gemm_i8_imma_m32,
                &mut self.gemm_i8_imma_m64,
                &mut self.gemm_qkv_i8_imma_m32,
                &mut self.gemm_qkv_i8_imma_m64,
                &mut self.gemm_gate_up_swiglu_i8_imma_m32,
                &mut self.gemm_gate_up_swiglu_i8_imma_m64,
                &mut self.flash_attn_gqa_coopmat_d128,
                &mut self.flash_attn_gqa_coopmat_d128_w2,
                &mut self.flash_attn_gqa_coopmat_d256,
            ] {
                if !p.is_null() {
                    (fns.destroy_pipeline)(device, *p, ptr::null());
                    *p = ptr::null_mut();
                }
            }
        }
    }
}

fn spv_bytes_to_words(bytes: &[u8]) -> Result<Vec<u32>, String> {
    if bytes.len() % 4 != 0 || bytes.len() < 20 {
        return Err(format!("Invalid SPIR-V byte length {}", bytes.len()));
    }
    let mut words = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(words)
}

/// # Safety
/// `device`, `layout`, and `cache` (if non-null) must be valid Vulkan handles matching `fns`.
unsafe fn create_compute_pipelines_batch_with_flags(
    device: VkDevice,
    fns: &DeviceFns,
    layout: VkPipelineLayout,
    cache: VkPipelineCache,
    specs: &[(&[u8], &str)],
    pipeline_flags: VkFlags,
    pin_subgroup_32: bool,
    require_full_subgroups: bool,
) -> Result<Vec<VkPipeline>, String> {
    if specs.is_empty() {
        return Ok(Vec::new());
    }
    let mut modules: Vec<VkShaderModule> = Vec::with_capacity(specs.len());
    for &(spv_bytes, label) in specs {
        let words = match spv_bytes_to_words(spv_bytes) {
            Ok(w) => w,
            Err(e) => {
                // SAFETY: `modules` holds shader modules just created on `device` in this loop.
                unsafe {
                    for m in modules {
                        (fns.destroy_shader_module)(device, m, ptr::null());
                    }
                }
                return Err(format!("{} ({})", e, label));
            }
        };
        let mod_ci = VkShaderModuleCreateInfo {
            sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            codeSize: words.len() * 4,
            pCode: words.as_ptr(),
        };
        let mut module: VkShaderModule = ptr::null_mut();
        // SAFETY: `mod_ci` points to `words` (`words.len() * 4` bytes) for the call's duration.
        let rc = unsafe { (fns.create_shader_module)(device, &mod_ci, ptr::null(), &mut module) };
        if let Err(e) = vk_check(rc, &format!("vkCreateShaderModule({})", label)) {
            // SAFETY: Destroy any modules already created before returning the failure.
            unsafe {
                for m in modules {
                    (fns.destroy_shader_module)(device, m, ptr::null());
                }
            }
            return Err(e);
        }
        modules.push(module);
    }

    let entry = c"main";
    let req_sg = VkPipelineShaderStageRequiredSubgroupSizeCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        pNext: ptr::null(),
        requiredSubgroupSize: 32,
    };
    let stage_pnext: *const std::ffi::c_void = if pin_subgroup_32 {
        (&req_sg as *const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo) as *const _
    } else {
        ptr::null()
    };
    let stage_flags: VkFlags = if pin_subgroup_32 && require_full_subgroups {
        VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT
    } else {
        0
    };
    let infos: Vec<VkComputePipelineCreateInfo> = modules
        .iter()
        .map(|&module| VkComputePipelineCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            pNext: ptr::null(),
            flags: pipeline_flags,
            stage: VkPipelineShaderStageCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                pNext: stage_pnext,
                flags: stage_flags,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module,
                pName: entry.as_ptr(),
                pSpecializationInfo: ptr::null(),
            },
            layout,
            basePipelineHandle: ptr::null_mut(),
            basePipelineIndex: -1,
        })
        .collect();

    let mut out = vec![ptr::null_mut(); infos.len()];
    // SAFETY: `infos` references live `modules`, NUL-terminated `entry`, and stack-pinned `req_sg`; `out` has `infos.len()` slots.
    let res = unsafe {
        let r = (fns.create_compute_pipelines)(
            device,
            cache,
            infos.len() as u32,
            infos.as_ptr(),
            ptr::null(),
            out.as_mut_ptr(),
        );
        for m in modules {
            (fns.destroy_shader_module)(device, m, ptr::null());
        }
        r
    };
    if let Err(e) = vk_check(res, "vkCreateComputePipelines(batch)") {
        // SAFETY: Clean up any non-null pipelines returned on partial batch failure.
        unsafe {
            for p in out {
                if !p.is_null() {
                    (fns.destroy_pipeline)(device, p, ptr::null());
                }
            }
        }
        return Err(e);
    }
    Ok(out)
}

/// Static workgroup shared memory footprint (bytes) required by `rmsnorm_quant_q8_1_h2p.spv`.
pub const RMSNORM_H2P_SHARED_MEM_BYTES: u32 = 16_904;

impl ComputePipelines {
    pub fn pipeline_specs(
        enable_coopmat: bool,
        enable_imma: bool,
        enable_h2p: bool,
    ) -> Vec<(&'static [u8], &'static str)> {
        let mut specs: Vec<(&'static [u8], &'static str)> = vec![
            (SPV_RMSNORM_QUANT_Q8_1, "rmsnorm_quant_q8_1"),
            (SPV_GEMV_TETRAD_DP4A, "gemv_tetrad_dp4a"),
            (SPV_GEMM_TETRAD_DP4A_TILED, "gemm_tetrad_dp4a_tiled"),
            (SPV_GEMM_QKV_TETRAD_DP4A, "gemm_qkv_tetrad_dp4a"),
            (SPV_GEMM_GATE_UP_SWIGLU_DP4A, "gemm_gate_up_swiglu_dp4a"),
            (SPV_GEMV_GATE_UP_SWIGLU_DP4A, "gemv_gate_up_swiglu_dp4a"),
            (SPV_GGUF_FALLBACK_GEMM, "gguf_fallback_gemm"),
            (SPV_GATE_UP_SWIGLU_FUSED, "gate_up_swiglu_fused"),
            (SPV_QKNORM_ROPE_HM_PACK, "qknorm_rope_hm_pack"),
            (SPV_FLASH_ATTN_GQA, "flash_attn_gqa"),
            (SPV_POOL_NORM_L2, "pool_norm_l2"),
        ];
        if enable_h2p {
            specs.push((SPV_RMSNORM_QUANT_Q8_1_H2P, "rmsnorm_quant_q8_1_h2p"));
        }
        if enable_coopmat {
            specs.extend_from_slice(&[
                (SPV_GEMM_TETRAD_COOPMAT_M32, "gemm_tetrad_coopmat_m32"),
                (SPV_GEMM_TETRAD_COOPMAT_M64, "gemm_tetrad_coopmat_m64"),
                (SPV_GEMM_QKV_TETRAD_COOPMAT_M32, "gemm_qkv_tetrad_coopmat_m32"),
                (SPV_GEMM_QKV_TETRAD_COOPMAT_M64, "gemm_qkv_tetrad_coopmat_m64"),
                (SPV_GEMM_GATE_UP_SWIGLU_COOPMAT_M32, "gemm_gate_up_swiglu_coopmat_m32"),
                (SPV_GEMM_GATE_UP_SWIGLU_COOPMAT_M64, "gemm_gate_up_swiglu_coopmat_m64"),
                (SPV_FLASH_ATTN_GQA_COOPMAT_D128, "flash_attn_gqa_coopmat_d128"),
                (SPV_FLASH_ATTN_GQA_COOPMAT_D128_W2, "flash_attn_gqa_coopmat_d128_w2"),
                (SPV_FLASH_ATTN_GQA_COOPMAT_D256, "flash_attn_gqa_coopmat_d256"),
            ]);
            if enable_imma {
                specs.extend_from_slice(&[
                    (SPV_GEMM_I8_IMMA_M32, "gemm_i8_imma_m32"),
                    (SPV_GEMM_I8_IMMA_M64, "gemm_i8_imma_m64"),
                    (SPV_GEMM_QKV_I8_IMMA_M32, "gemm_qkv_i8_imma_m32"),
                    (SPV_GEMM_QKV_I8_IMMA_M64, "gemm_qkv_i8_imma_m64"),
                    (SPV_GEMM_GATE_UP_SWIGLU_I8_IMMA_M32, "gemm_gate_up_swiglu_i8_imma_m32"),
                    (SPV_GEMM_GATE_UP_SWIGLU_I8_IMMA_M64, "gemm_gate_up_swiglu_i8_imma_m64"),
                ]);
            }
        }
        specs
    }

    /// # Safety
    /// `device` must be a valid `VkDevice` matching `fns`.
    pub unsafe fn new(
        device: VkDevice,
        fns: &DeviceFns,
        enable_coopmat: bool,
        enable_imma: bool,
        enable_h2p: bool,
        pin_subgroup_32: bool,
        require_full_subgroups: bool,
    ) -> Result<Self, String> {
        // SAFETY: Caller guarantees valid `device` and loaded `fns`; all create-info structs live on stack.
        unsafe {
        let range = VkPushConstantRange {
            stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: MAX_PUSH_CONSTANT_BYTES,
        };
        let layout_ci = VkPipelineLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            setLayoutCount: 0,
            pSetLayouts: ptr::null(),
            pushConstantRangeCount: 1,
            pPushConstantRanges: &range,
        };
        let mut layout: VkPipelineLayout = ptr::null_mut();
        vk_check(
            (fns.create_pipeline_layout)(device, &layout_ci, ptr::null(), &mut layout),
            "vkCreatePipelineLayout",
        )?;

        let cache_ci = VkPipelineCacheCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            initialDataSize: 0,
            pInitialData: ptr::null(),
        };
        let mut cache: VkPipelineCache = ptr::null_mut();
        if let Err(e) = vk_check(
            (fns.create_pipeline_cache)(device, &cache_ci, ptr::null(), &mut cache),
            "vkCreatePipelineCache",
        ) {
            (fns.destroy_pipeline_layout)(device, layout, ptr::null());
            return Err(e);
        }

        let specs = Self::pipeline_specs(enable_coopmat, enable_imma, enable_h2p);

        let created = match create_compute_pipelines_batch_with_flags(
            device,
            fns,
            layout,
            cache,
            &specs,
            0,
            pin_subgroup_32,
            require_full_subgroups,
        ) {
            Ok(v) => v,
            Err(e) => {
                (fns.destroy_pipeline_cache)(device, cache, ptr::null());
                (fns.destroy_pipeline_layout)(device, layout, ptr::null());
                return Err(e);
            }
        };

        let mut idx = 0usize;
        let mut next = || {
            let p = created[idx];
            idx += 1;
            p
        };
        let rmsnorm_quant_q8_1 = next();
        let gemv_tetrad_dp4a = next();
        let gemm_tetrad_dp4a_tiled = next();
        let gemm_qkv_tetrad_dp4a = next();
        let gemm_gate_up_swiglu_dp4a = next();
        let gemv_gate_up_swiglu_dp4a = next();
        let gguf_fallback_gemm = next();
        let gate_up_swiglu_fused = next();
        let qknorm_rope_hm_pack = next();
        let flash_attn_gqa = next();
        let pool_norm_l2 = next();
        let rmsnorm_quant_q8_1_h2p = if enable_h2p { next() } else { ptr::null_mut() };

        let imma_active = enable_coopmat && enable_imma;
        let gemm_tetrad_coopmat_m32 = if enable_coopmat { next() } else { ptr::null_mut() };
        let gemm_tetrad_coopmat_m64 = if enable_coopmat { next() } else { ptr::null_mut() };
        let gemm_qkv_tetrad_coopmat_m32 = if enable_coopmat { next() } else { ptr::null_mut() };
        let gemm_qkv_tetrad_coopmat_m64 = if enable_coopmat { next() } else { ptr::null_mut() };
        let gemm_gate_up_swiglu_coopmat_m32 = if enable_coopmat { next() } else { ptr::null_mut() };
        let gemm_gate_up_swiglu_coopmat_m64 = if enable_coopmat { next() } else { ptr::null_mut() };
        let flash_attn_gqa_coopmat_d128 = if enable_coopmat { next() } else { ptr::null_mut() };
        let flash_attn_gqa_coopmat_d128_w2 = if enable_coopmat { next() } else { ptr::null_mut() };
        let flash_attn_gqa_coopmat_d256 = if enable_coopmat { next() } else { ptr::null_mut() };

        let gemm_i8_imma_m32 = if imma_active { next() } else { ptr::null_mut() };
        let gemm_i8_imma_m64 = if imma_active { next() } else { ptr::null_mut() };
        let gemm_qkv_i8_imma_m32 = if imma_active { next() } else { ptr::null_mut() };
        let gemm_qkv_i8_imma_m64 = if imma_active { next() } else { ptr::null_mut() };
        let gemm_gate_up_swiglu_i8_imma_m32 = if imma_active { next() } else { ptr::null_mut() };
        let gemm_gate_up_swiglu_i8_imma_m64 = if imma_active { next() } else { ptr::null_mut() };
        debug_assert_eq!(idx, created.len());

        Ok(Self {
            layout,
            cache,
            rmsnorm_quant_q8_1,
            rmsnorm_quant_q8_1_h2p,
            gemv_tetrad_dp4a,
            gemm_tetrad_dp4a_tiled,
            gemm_qkv_tetrad_dp4a,
            gemm_gate_up_swiglu_dp4a,
            gemv_gate_up_swiglu_dp4a,
            gguf_fallback_gemm,
            gate_up_swiglu_fused,
            qknorm_rope_hm_pack,
            flash_attn_gqa,
            pool_norm_l2,
            gemm_tetrad_coopmat_m32,
            gemm_tetrad_coopmat_m64,
            gemm_qkv_tetrad_coopmat_m32,
            gemm_qkv_tetrad_coopmat_m64,
            gemm_gate_up_swiglu_coopmat_m32,
            gemm_gate_up_swiglu_coopmat_m64,
            flash_attn_gqa_coopmat_d128,
            flash_attn_gqa_coopmat_d128_w2,
            flash_attn_gqa_coopmat_d256,
            gemm_i8_imma_m32,
            gemm_i8_imma_m64,
            gemm_qkv_i8_imma_m32,
            gemm_qkv_i8_imma_m64,
            gemm_gate_up_swiglu_i8_imma_m32,
            gemm_gate_up_swiglu_i8_imma_m64,
        })
        }
    }

    /// Creates temporary capture-flagged compute pipelines on demand (`VK_NULL_HANDLE` cache)
    /// and extracts per-executable ISA statistics and internal representations via
    /// `VK_KHR_pipeline_executable_properties`. Normal runtime pipelines remain untouched
    /// with zero compile or execution overhead.
    ///
    /// # Safety
    /// `device` must be a valid `VkDevice` matching `fns`, and `self.layout` must belong to `device`.
    pub unsafe fn inspect_executable_isa(
        &self,
        device: VkDevice,
        fns: &DeviceFns,
        enable_coopmat: bool,
        enable_imma: bool,
        enable_h2p: bool,
        pin_subgroup_32: bool,
        require_full_subgroups: bool,
    ) -> Result<Vec<PipelineIsaStats>, String> {
        let Some(get_props) = fns.get_pipeline_executable_properties_khr else {
            return Err("VK_KHR_pipeline_executable_properties: vkGetPipelineExecutablePropertiesKHR unavailable".to_string());
        };
        let Some(get_stats) = fns.get_pipeline_executable_statistics_khr else {
            return Err("VK_KHR_pipeline_executable_properties: vkGetPipelineExecutableStatisticsKHR unavailable".to_string());
        };
        let get_reprs = fns.get_pipeline_executable_internal_representations_khr;

        let specs = Self::pipeline_specs(enable_coopmat, enable_imma, enable_h2p);
        let full_flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR
            | VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
        // SAFETY: `device`, `fns`, and `self.layout` are valid per caller contract.
        let (temp_pipes, has_repr_flag) = match unsafe {
            create_compute_pipelines_batch_with_flags(
                device,
                fns,
                self.layout,
                ptr::null_mut(),
                &specs,
                full_flags,
                pin_subgroup_32,
                require_full_subgroups,
            )
        } {
            Ok(v) => (v, true),
            Err(_) => {
                // SAFETY: Fallback without internal-representation capture bit; same valid handles.
                let v = unsafe {
                    create_compute_pipelines_batch_with_flags(
                        device,
                        fns,
                        self.layout,
                        ptr::null_mut(),
                        &specs,
                        VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR,
                        pin_subgroup_32,
                        require_full_subgroups,
                    )?
                };
                (v, false)
            }
        };

        let mut results = Vec::with_capacity(specs.len());
        for (&pipe, &(_, label)) in temp_pipes.iter().zip(specs.iter()) {
            let pinfo = VkPipelineInfoKHR {
                sType: VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR,
                pNext: ptr::null(),
                pipeline: pipe,
            };
            let mut exec_count = 0u32;
            // SAFETY: Query executable count; null output pointer queries count only.
            let rc_cnt = unsafe { get_props(device, &pinfo, &mut exec_count, ptr::null_mut()) };
            if rc_cnt != VK_SUCCESS || exec_count == 0 {
                results.push(PipelineIsaStats {
                    pipeline_name: label.to_string(),
                    driver_notes: vec![format!("vkGetPipelineExecutablePropertiesKHR rc={}", rc_cnt)],
                    ..Default::default()
                });
                continue;
            }
            let mut execs = vec![VkPipelineExecutablePropertiesKHR::default(); exec_count as usize];
            // SAFETY: `execs` holds `exec_count` elements matching the count passed in `exec_count`.
            let rc_list =
                unsafe { get_props(device, &pinfo, &mut exec_count, execs.as_mut_ptr()) };
            if rc_list != VK_SUCCESS {
                results.push(PipelineIsaStats {
                    pipeline_name: label.to_string(),
                    driver_notes: vec![format!(
                        "vkGetPipelineExecutablePropertiesKHR(list) rc={}",
                        rc_list
                    )],
                    ..Default::default()
                });
                continue;
            }

            for (exec_idx, exec_prop) in execs[..(exec_count as usize).min(execs.len())].iter().enumerate() {
                let mut entry = PipelineIsaStats {
                    pipeline_name: label.to_string(),
                    executable_name: exec_prop.name_string(),
                    executable_description: exec_prop.description_string(),
                    subgroup_size: exec_prop.subgroupSize,
                    ..Default::default()
                };
                let exec_info = VkPipelineExecutableInfoKHR {
                    sType: VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,
                    pNext: ptr::null(),
                    pipeline: pipe,
                    executableIndex: exec_idx as u32,
                };

                let mut stat_count = 0u32;
                // SAFETY: Query statistic count for `exec_info` (`pStatistics == null`).
                let rc_sc =
                    unsafe { get_stats(device, &exec_info, &mut stat_count, ptr::null_mut()) };
                if rc_sc == VK_SUCCESS && stat_count > 0 {
                    let mut stats =
                        vec![VkPipelineExecutableStatisticKHR::default(); stat_count as usize];
                    // SAFETY: `stats` has capacity `stat_count` elements.
                    if unsafe { get_stats(device, &exec_info, &mut stat_count, stats.as_mut_ptr()) }
                        == VK_SUCCESS
                    {
                        for st in &stats[..(stat_count as usize).min(stats.len())] {
                            let sname = st.name_string();
                            let sdesc = st.description_string();
                            let lname = sname.to_ascii_lowercase();
                            let ldesc = sdesc.to_ascii_lowercase();

                            let (val_str, val_u64, val_f64) = match st.format {
                                VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR => {
                                    // SAFETY: `st.format == BOOL32_KHR` selects the `b32` union member.
                                    let b = unsafe { st.value.b32 } != 0;
                                    (if b { "true" } else { "false" }.to_string(), Some(u64::from(b)), None)
                                }
                                VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR => {
                                    // SAFETY: `st.format == INT64_KHR` selects the `i64` union member.
                                    let v = unsafe { st.value.i64 };
                                    let u = (v >= 0).then_some(v as u64);
                                    (v.to_string(), u, Some(v as f64))
                                }
                                VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR => {
                                    // SAFETY: `st.format == UINT64_KHR` selects the `u64` union member.
                                    let v = unsafe { st.value.u64 };
                                    (v.to_string(), Some(v), Some(v as f64))
                                }
                                VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR => {
                                    // SAFETY: `st.format == FLOAT64_KHR` selects the `f64` union member.
                                    let v = unsafe { st.value.f64 };
                                    let u = (v >= 0.0 && v.is_finite()).then_some(v.round() as u64);
                                    (format!("{:.2}", v), u, Some(v))
                                }
                                other => (format!("fmt({})", other), None, None),
                            };

                            if lname.contains("sgpr") {
                                if let Some(u) = val_u64 {
                                    entry.sgpr_count = Some(u);
                                }
                            } else if lname.contains("vgpr")
                                || (lname.contains("register")
                                    && !lname.contains("spill")
                                    && !lname.contains("scratch"))
                            {
                                if let Some(u) = val_u64 {
                                    entry.vgpr_count = Some(u);
                                }
                            } else if lname.contains("shared memory")
                                || lname.contains("shared mem")
                                || lname.contains("smem")
                                || lname.contains("lds")
                                || ldesc.contains("shared memory")
                            {
                                if let Some(u) = val_u64 {
                                    entry.shared_mem_bytes = Some(u);
                                }
                            } else if lname.contains("spill")
                                || lname.contains("local memory")
                                || lname.contains("scratch")
                                || lname.contains("stack")
                                || lname.contains("lmem")
                                || ldesc.contains("spill")
                            {
                                if let Some(u) = val_u64 {
                                    // NVIDIA's Vulkan driver writes a 32-bit local memory size
                                    // into the low dword while leaving an upper-dword artifact
                                    // (typically `0x10_0000_0000`) in the 64-bit union field.
                                    let sanitized = if u >= (1u64 << 32) {
                                        let low = u & 0xFFFF_FFFF;
                                        entry.driver_notes.push(format!(
                                            "{} masked hi-dword (raw=0x{:x} -> {} B)",
                                            sname, u, low
                                        ));
                                        low
                                    } else {
                                        u
                                    };
                                    entry.local_spill_bytes = Some(
                                        entry.local_spill_bytes.unwrap_or(0).max(sanitized),
                                    );
                                }
                            } else if lname.contains("instruction") && !lname.contains("issue") {
                                if let Some(u) = val_u64 {
                                    entry.instruction_count = Some(u);
                                }
                            } else if lname.contains("binary size") || lname.contains("code size") {
                                if let Some(u) = val_u64 {
                                    entry.binary_size_bytes = Some(u);
                                }
                            } else if lname.contains("occupancy") {
                                if let Some(f) = val_f64 {
                                    entry.occupancy_pct = Some(if f <= 1.0 { f * 100.0 } else { f });
                                }
                            }

                            entry.raw_statistics.push(PipelineIsaStatistic {
                                name: sname,
                                description: sdesc,
                                value: val_str,
                            });
                        }
                    }
                }

                if has_repr_flag {
                    if let Some(get_repr_fn) = get_reprs {
                        let mut repr_count = 0u32;
                        // SAFETY: Query number of internal representations for `exec_info`.
                        let rc_rc = unsafe {
                            get_repr_fn(device, &exec_info, &mut repr_count, ptr::null_mut())
                        };
                        if rc_rc == VK_SUCCESS && repr_count > 0 {
                            let mut reprs = vec![
                                VkPipelineExecutableInternalRepresentationKHR::default();
                                repr_count as usize
                            ];
                            // SAFETY: First pass with `pData == null` populates each entry's `dataSize`.
                            let rc_sizes = unsafe {
                                get_repr_fn(device, &exec_info, &mut repr_count, reprs.as_mut_ptr())
                            };
                            if rc_sizes == VK_SUCCESS {
                                let n_reprs = (repr_count as usize).min(reprs.len());
                                let mut buffers: Vec<Vec<u8>> = reprs[..n_reprs]
                                    .iter()
                                    .map(|r| vec![0u8; r.dataSize])
                                    .collect();
                                for (r, buf) in reprs[..n_reprs].iter_mut().zip(buffers.iter_mut()) {
                                    if !buf.is_empty() {
                                        r.pData = buf.as_mut_ptr() as *mut std::ffi::c_void;
                                    }
                                }
                                // SAFETY: Each `r.pData` points to a backing `Vec<u8>` of `r.dataSize` writable bytes.
                                let rc_data = unsafe {
                                    get_repr_fn(
                                        device,
                                        &exec_info,
                                        &mut repr_count,
                                        reprs.as_mut_ptr(),
                                    )
                                };
                                if rc_data == VK_SUCCESS {
                                    for (r, buf) in reprs[..n_reprs].iter().zip(buffers.iter()) {
                                        let rname = r.name_string();
                                        let rdesc = r.description_string();
                                        let is_text = r.isText != 0;
                                        let preview = if is_text && !buf.is_empty() {
                                            let end = buf
                                                .iter()
                                                .position(|&b| b == 0)
                                                .unwrap_or(buf.len());
                                            let text = String::from_utf8_lossy(&buf[..end]);
                                            let mut interesting = Vec::new();
                                            for line in text.lines() {
                                                let t = line.trim();
                                                if t.is_empty() {
                                                    continue;
                                                }
                                                let tl = t.to_ascii_lowercase();
                                                if tl.contains("reg")
                                                    || tl.contains("smem")
                                                    || tl.contains("shared")
                                                    || tl.contains("lmem")
                                                    || tl.contains("spill")
                                                    || tl.contains("stack")
                                                    || tl.contains("bar")
                                                    || tl.contains("occup")
                                                {
                                                    interesting.push(t.to_string());
                                                    if interesting.len() >= 6 {
                                                        break;
                                                    }
                                                }
                                            }
                                            if !interesting.is_empty() {
                                                entry.driver_notes.extend(interesting.clone());
                                                let joined = interesting.join(" | ");
                                                joined.chars().take(320).collect()
                                            } else {
                                                let head: String = text
                                                    .lines()
                                                    .map(|l| l.trim())
                                                    .filter(|l| !l.is_empty())
                                                    .take(4)
                                                    .collect::<Vec<_>>()
                                                    .join(" | ");
                                                head.chars().take(240).collect()
                                            }
                                        } else {
                                            format!("binary ({} bytes)", r.dataSize)
                                        };
                                        entry.internal_reprs.push(PipelineInternalReprSummary {
                                            name: rname,
                                            description: rdesc,
                                            is_text,
                                            data_size: r.dataSize,
                                            preview,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
                results.push(entry);
            }
        }

        for p in temp_pipes {
            if !p.is_null() {
                // SAFETY: `p` is a temporary diagnostic pipeline created above and never dispatched.
                unsafe {
                    (fns.destroy_pipeline)(device, p, ptr::null());
                }
            }
        }
        Ok(results)
    }

    /// # Safety
    /// `device` must be a valid `VkDevice` matching `fns`, and all pipelines/cache/layout owned
    /// by `self` must be idle.
    pub unsafe fn destroy(&mut self, device: VkDevice, fns: &DeviceFns) {
        // SAFETY: Caller guarantees valid `device`/`fns` and that no command buffers use these handles.
        unsafe {
            for p in [
                &mut self.rmsnorm_quant_q8_1,
                &mut self.rmsnorm_quant_q8_1_h2p,
                &mut self.gemv_tetrad_dp4a,
                &mut self.gemm_tetrad_dp4a_tiled,
                &mut self.gemm_qkv_tetrad_dp4a,
                &mut self.gemm_gate_up_swiglu_dp4a,
                &mut self.gemv_gate_up_swiglu_dp4a,
                &mut self.gemm_tetrad_coopmat_m32,
                &mut self.gemm_tetrad_coopmat_m64,
                &mut self.gemm_qkv_tetrad_coopmat_m32,
                &mut self.gemm_qkv_tetrad_coopmat_m64,
                &mut self.gemm_gate_up_swiglu_coopmat_m32,
                &mut self.gemm_gate_up_swiglu_coopmat_m64,
                &mut self.gemm_i8_imma_m32,
                &mut self.gemm_i8_imma_m64,
                &mut self.gemm_qkv_i8_imma_m32,
                &mut self.gemm_qkv_i8_imma_m64,
                &mut self.gemm_gate_up_swiglu_i8_imma_m32,
                &mut self.gemm_gate_up_swiglu_i8_imma_m64,
                &mut self.gguf_fallback_gemm,
                &mut self.gate_up_swiglu_fused,
                &mut self.qknorm_rope_hm_pack,
                &mut self.flash_attn_gqa,
                &mut self.flash_attn_gqa_coopmat_d128,
                &mut self.flash_attn_gqa_coopmat_d128_w2,
                &mut self.flash_attn_gqa_coopmat_d256,
                &mut self.pool_norm_l2,
            ] {
                if !p.is_null() {
                    (fns.destroy_pipeline)(device, *p, ptr::null());
                    *p = ptr::null_mut();
                }
            }
            if !self.cache.is_null() {
                (fns.destroy_pipeline_cache)(device, self.cache, ptr::null());
                self.cache = ptr::null_mut();
            }
            if !self.layout.is_null() {
                (fns.destroy_pipeline_layout)(device, self.layout, ptr::null());
                self.layout = ptr::null_mut();
            }
        }
    }
}
