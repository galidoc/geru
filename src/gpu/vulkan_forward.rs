// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Vulkan matrix path selection, quant/matmul dispatch, and single-layer forward command recording.

use super::memory::{GpuWeightKind, LayerMatrixSpec};
use super::pipelines::{
    ClockComputePipelines, FallbackGemmPc, FlashAttnGqaClkPc, FlashAttnGqaPc,
    GateUpSwigluGemmClkPc, GateUpSwigluGemmPc, GateUpSwigluPc, QkNormRopePc, QkvTetradGemmClkPc,
    QkvTetradGemmPc, RmsNormQuantPc, TetradGemmClkPc, TetradGemmPc,
};
use super::profiler::{DispatchCategory, GpuDispatchTelemetry, QUERIES_PER_LAYER};
use super::vk_sys::*;
use super::vulkan_backend::VulkanGpuEngine;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum VulkanMatPath {
    None,
    Imma,
    F16,
    Q8,
    F32,
}

#[inline]
pub(super) fn select_mat_path(mat: &LayerMatrixSpec, can_imma: bool, f16_ok: bool) -> VulkanMatPath {
    if mat.kind == GpuWeightKind::None {
        VulkanMatPath::None
    } else if VulkanGpuEngine::mat_can_imma_with_flag(mat, can_imma) {
        VulkanMatPath::Imma
    } else if f16_ok && mat.kind.is_tetrad() && mat.in_dim % 32 == 0 && mat.out_dim % 4 == 0 {
        VulkanMatPath::F16
    } else if mat.kind.needs_q8_1_act() {
        VulkanMatPath::Q8
    } else {
        VulkanMatPath::F32
    }
}

#[inline]
pub(crate) fn imma_act_flags_for_k(k_dim: usize, per_row: bool) -> (u32, u32, u32, u32) {
    // Returns (rmsnorm_i8_bit, gemm_i8_imma_bits, qkv_i8_imma_bits, gu_i8_imma_bits).
    // Use g128 only when k_dim >= 256 && k_dim % 128 == 0 so narrow widths (e.g. K=128, where
    // g128 collapses to a single per-row scale) still get blockwise g32 precision (>=4 groups).
    if per_row {
        (512u32, 32u32, 1u32, 256u32)
    } else if k_dim >= 256 && k_dim % 128 == 0 {
        (0u32, 64u32, 2u32, 512u32)
    } else {
        (2048u32, 128u32, 4u32, 1024u32)
    }
}

impl VulkanGpuEngine {
    #[inline]
    pub(crate) fn imma_act_flags_for_k(k_dim: usize, per_row: bool) -> (u32, u32, u32, u32) {
        imma_act_flags_for_k(k_dim, per_row)
    }

    /// Quantizes row vectors at `src_bda` into SmoothQuant i8 (`dst_i8_bda`) using `rmsnorm_quant_q8_1`.
    ///
    /// # Safety
    ///
    /// `cmd` must be a recording command buffer on `self.ctx.device`, and `src_bda`/`dst_i8_bda` must be valid BDAs sized for `m_u32 * k_u32`.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn cmd_quant_to_i8(
        &self,
        cmd: VkCommandBuffer,
        src_bda: u64,
        dst_i8_bda: u64,
        m_u32: u32,
        k_u32: u32,
        norm_i8_bit: u32,
        x_is_f16: bool,
        dispatch_tel: &mut Option<&mut GpuDispatchTelemetry>,
    ) {
        let fns = &self.ctx.fns;
        let pipes = &self.ctx.pipelines;
        let mut flags = 16u32 | 256u32 | norm_i8_bit;
        if x_is_f16 {
            flags |= 1024u32;
        }
        let pc = RmsNormQuantPc {
            x_ptr: src_bda,
            res_ptr: 0,
            gamma_ptr: 0,
            out_f32_ptr: 0,
            out_q8_ptr: 0,
            out_f16_ptr: dst_i8_bda,
            m: m_u32,
            k: k_u32,
            eps: self.eps,
            flags,
        };
        // SAFETY: `cmd` is recording, `pipes.rmsnorm_quant_q8_1` belongs to `self.ctx.device`, and `&pc` matches push-constant size.
        unsafe {
            (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.rmsnorm_quant_q8_1);
            (fns.cmd_push_constants)(
                cmd,
                pipes.layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                std::mem::size_of::<RmsNormQuantPc>() as u32,
                (&pc as *const RmsNormQuantPc) as *const _,
            );
            (fns.cmd_dispatch)(cmd, m_u32, 1, 1);
        }
        if let Some(ref mut dt) = *dispatch_tel {
            let wgs = u64::from(m_u32);
            dt.record_dispatch("rmsnorm_quant_q8_1", DispatchCategory::Utility, wgs, wgs);
        }
        // SAFETY: Synchronize quantized i8 output before downstream matmul reads it.
        unsafe {
            self.cmd_barrier_compute_only(cmd);
        }
    }

    /// Selects and records the appropriate quantized/F16/F32 matmul compute dispatch for `mat`.
    ///
    /// # Safety
    ///
    /// `cmd` must be recording on `self.ctx.device` and all buffer device addresses (`w_base_bda`, `x_*_bda`, `bias_bda`, `out_bda`, `clock_prof_bda`) must remain valid through submission.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn cmd_dispatch_matmul(
        &self,
        cmd: VkCommandBuffer,
        w_base_bda: u64,
        mat: &LayerMatrixSpec,
        m: usize,
        x_f32_bda: u64,
        x_f16_bda: u64,
        x_q8_bda: u64,
        x_i8_bda: u64,
        x_i8_act_flags: u32,
        bias_bda: u64,
        out_bda: u64,
        add_residual: bool,
        clk_pipes: Option<&ClockComputePipelines>,
        clock_prof_bda: u64,
        mut dispatch_tel: Option<&mut GpuDispatchTelemetry>,
    ) {
        if mat.kind == GpuWeightKind::None || mat.in_dim == 0 || mat.out_dim == 0 {
            return;
        }
        let fns = &self.ctx.fns;
        let pipes = &self.ctx.pipelines;
        let w_ptr = w_base_bda + mat.rel_offset_in_layer;
        let k = mat.in_dim;
        let n = mat.out_dim;

        // SAFETY: `cmd` is recording on `self.ctx.device` and all selected pipelines and BDAs are valid per caller contract.
        unsafe {
        match mat.kind {
            GpuWeightKind::Rowq8
            | GpuWeightKind::Blockq8
            | GpuWeightKind::GpuTcI8Row
            | GpuWeightKind::GpuTcI8Group128 => {
                let mut flags = match mat.kind {
                    GpuWeightKind::Blockq8 => 1u32,
                    GpuWeightKind::GpuTcI8Row => 8u32,
                    GpuWeightKind::GpuTcI8Group128 => 16u32,
                    _ => 0u32,
                };
                if add_residual {
                    flags |= 2u32;
                }
                if m <= 4 {
                    let pc = TetradGemmPc {
                        w_ptr,
                        x_q8_ptr: x_q8_bda,
                        bias_ptr: bias_bda,
                        out_ptr: out_bda,
                        m: m as u32,
                        n,
                        k,
                        flags,
                    };
                    (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.gemv_tetrad_dp4a);
                    (fns.cmd_push_constants)(
                        cmd,
                        pipes.layout,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        std::mem::size_of::<TetradGemmPc>() as u32,
                        (&pc as *const TetradGemmPc) as *const _,
                    );
                    let gx = n / 4;
                    (fns.cmd_dispatch)(cmd, gx, 1, 1);
                    if let Some(ref mut dt) = dispatch_tel {
                        let wgs = u64::from(gx);
                        dt.record_dispatch("gemv_tetrad_dp4a", DispatchCategory::Dp4a, wgs, wgs);
                    }
                } else if x_i8_bda != 0 && self.mat_can_imma(mat, m) {
                    flags |= x_i8_act_flags;
                    let use_m32 = m <= 32;
                    let (pipe_name, bm, bn) = if use_m32 {
                        ("gemm_i8_imma_m32", 32u32, 32u32)
                    } else {
                        ("gemm_i8_imma_m64", 64u32, 128u32)
                    };
                    if let (Some(cp), true) = (clk_pipes, clock_prof_bda != 0) {
                        let pipe = if use_m32 {
                            cp.gemm_i8_imma_m32
                        } else {
                            cp.gemm_i8_imma_m64
                        };
                        let pc = TetradGemmClkPc {
                            w_ptr,
                            x_q8_ptr: x_i8_bda,
                            bias_ptr: bias_bda,
                            out_ptr: out_bda,
                            m: m as u32,
                            n,
                            k,
                            flags,
                            clock_prof_ptr: clock_prof_bda,
                        };
                        (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                        (fns.cmd_push_constants)(
                            cmd,
                            pipes.layout,
                            VK_SHADER_STAGE_COMPUTE_BIT,
                            0,
                            std::mem::size_of::<TetradGemmClkPc>() as u32,
                            (&pc as *const TetradGemmClkPc) as *const _,
                        );
                    } else {
                        let pipe = if use_m32 {
                            pipes.gemm_i8_imma_m32
                        } else {
                            pipes.gemm_i8_imma_m64
                        };
                        let pc = TetradGemmPc {
                            w_ptr,
                            x_q8_ptr: x_i8_bda,
                            bias_ptr: bias_bda,
                            out_ptr: out_bda,
                            m: m as u32,
                            n,
                            k,
                            flags,
                        };
                        (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                        (fns.cmd_push_constants)(
                            cmd,
                            pipes.layout,
                            VK_SHADER_STAGE_COMPUTE_BIT,
                            0,
                            std::mem::size_of::<TetradGemmPc>() as u32,
                            (&pc as *const TetradGemmPc) as *const _,
                        );
                    }
                    let gx = n.div_ceil(bn);
                    let gy = (m as u32).div_ceil(bm);
                    (fns.cmd_dispatch)(cmd, gx, gy, 1);
                    if let Some(ref mut dt) = dispatch_tel {
                        let wgs = u64::from(gx) * u64::from(gy);
                        dt.record_dispatch(pipe_name, DispatchCategory::CoopMat, wgs, wgs);
                    }
                } else if self.can_use_coopmat(m) && k % 32 == 0 && n % 4 == 0 {
                    let use_f16 = x_f16_bda != 0;
                    if use_f16 {
                        flags |= 4u32;
                    }
                    let x_arg = if use_f16 { x_f16_bda } else { x_f32_bda };
                    let use_m32 = m <= 32;
                    let (pipe_name, bm, bn) = if use_m32 {
                        ("gemm_tetrad_coopmat_m32", 32u32, 32u32)
                    } else {
                        ("gemm_tetrad_coopmat_m64", 64u32, 128u32)
                    };
                    if let (Some(cp), true) = (clk_pipes, clock_prof_bda != 0) {
                        let pipe = if use_m32 {
                            cp.gemm_tetrad_coopmat_m32
                        } else {
                            cp.gemm_tetrad_coopmat_m64
                        };
                        let pc = TetradGemmClkPc {
                            w_ptr,
                            x_q8_ptr: x_arg,
                            bias_ptr: bias_bda,
                            out_ptr: out_bda,
                            m: m as u32,
                            n,
                            k,
                            flags,
                            clock_prof_ptr: clock_prof_bda,
                        };
                        (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                        (fns.cmd_push_constants)(
                            cmd,
                            pipes.layout,
                            VK_SHADER_STAGE_COMPUTE_BIT,
                            0,
                            std::mem::size_of::<TetradGemmClkPc>() as u32,
                            (&pc as *const TetradGemmClkPc) as *const _,
                        );
                    } else {
                        let pipe = if use_m32 {
                            pipes.gemm_tetrad_coopmat_m32
                        } else {
                            pipes.gemm_tetrad_coopmat_m64
                        };
                        let pc = TetradGemmPc {
                            w_ptr,
                            x_q8_ptr: x_arg,
                            bias_ptr: bias_bda,
                            out_ptr: out_bda,
                            m: m as u32,
                            n,
                            k,
                            flags,
                        };
                        (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                        (fns.cmd_push_constants)(
                            cmd,
                            pipes.layout,
                            VK_SHADER_STAGE_COMPUTE_BIT,
                            0,
                            std::mem::size_of::<TetradGemmPc>() as u32,
                            (&pc as *const TetradGemmPc) as *const _,
                        );
                    }
                    let gx = n.div_ceil(bn);
                    let gy = (m as u32).div_ceil(bm);
                    (fns.cmd_dispatch)(cmd, gx, gy, 1);
                    if let Some(ref mut dt) = dispatch_tel {
                        let wgs = u64::from(gx) * u64::from(gy);
                        dt.record_dispatch(pipe_name, DispatchCategory::CoopMat, wgs, wgs);
                    }
                } else {
                    let pc = TetradGemmPc {
                        w_ptr,
                        x_q8_ptr: x_q8_bda,
                        bias_ptr: bias_bda,
                        out_ptr: out_bda,
                        m: m as u32,
                        n,
                        k,
                        flags,
                    };
                    (fns.cmd_bind_pipeline)(
                        cmd,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        pipes.gemm_tetrad_dp4a_tiled,
                    );
                    (fns.cmd_push_constants)(
                        cmd,
                        pipes.layout,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        std::mem::size_of::<TetradGemmPc>() as u32,
                        (&pc as *const TetradGemmPc) as *const _,
                    );
                    let gx = n.div_ceil(32);
                    let gy = (m as u32).div_ceil(32);
                    (fns.cmd_dispatch)(cmd, gx, gy, 1);
                    if let Some(ref mut dt) = dispatch_tel {
                        let wgs = u64::from(gx) * u64::from(gy);
                        dt.record_dispatch("gemm_tetrad_dp4a_tiled", DispatchCategory::Dp4a, wgs, wgs);
                    }
                }
            }
            GpuWeightKind::F32 | GpuWeightKind::F16 | GpuWeightKind::BF16 | GpuWeightKind::Q8_0 => {
                let type_id = match mat.kind {
                    GpuWeightKind::F32 => 0u32,
                    GpuWeightKind::F16 => 1u32,
                    GpuWeightKind::BF16 => 2u32,
                    GpuWeightKind::Q8_0 => 3u32,
                    _ => 0u32,
                };
                let pc = FallbackGemmPc {
                    w_ptr,
                    x_f32_ptr: x_f32_bda,
                    x_q8_ptr: x_q8_bda,
                    bias_ptr: bias_bda,
                    out_ptr: out_bda,
                    m: m as u32,
                    n,
                    k,
                    type_id,
                    flags: if add_residual { 1u32 } else { 0u32 },
                    _pad: 0,
                };
                (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.gguf_fallback_gemm);
                (fns.cmd_push_constants)(
                    cmd,
                    pipes.layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    std::mem::size_of::<FallbackGemmPc>() as u32,
                    (&pc as *const FallbackGemmPc) as *const _,
                );
                let gx = n.div_ceil(64);
                let gy = (m as u32).div_ceil(64);
                (fns.cmd_dispatch)(cmd, gx, gy, 1);
                if let Some(ref mut dt) = dispatch_tel {
                    let wgs = u64::from(gx) * u64::from(gy);
                    dt.record_dispatch("gguf_fallback_gemm", DispatchCategory::Fallback, wgs, wgs);
                }
            }
            GpuWeightKind::None => {}
        }
        }
    }

    /// Records all compute dispatches, barriers, and optional timestamp queries for a single transformer layer.
    ///
    /// # Safety
    ///
    /// `cmd` must be recording on `self.ctx.device`, and all passed BDAs (`layer_vram_bda`, `q_pos_bda`, `kv_blocked_bda`, `doc_span_bda`, `attn_weights_bda`, `input_bf16_bda`, `clock_prof_bda`) must remain valid until submission completes.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn record_layer_forward(
        &self,
        cmd: VkCommandBuffer,
        layer_idx: usize,
        layer_vram_bda: u64,
        seq_len: usize,
        kv_len: usize,
        kv_stride: usize,
        kv_write_offset: usize,
        pos_offset: usize,
        q_pos_bda: u64,
        kv_blocked_bda: u64,
        doc_span_bda: u64,
        mask_type: u32,
        attn_weights_bda: u64,
        n1_p_target: Option<usize>,
        input_bf16_bda: u64,
        stamp_queries: bool,
        clk_pipes: Option<&ClockComputePipelines>,
        clock_prof_bda: u64,
        mut dispatch_tel: Option<&mut GpuDispatchTelemetry>,
    ) {
        // SAFETY: `cmd` is recording on `self.ctx.device`; all pipelines and layer/scratch/KV BDAs remain live until execution completes.
        unsafe {
        let fns = &self.ctx.fns;
        let pipes = &self.ctx.pipelines;
        let plan = &self.layer_plans[layer_idx];
        let nb = &self.meta.layers[layer_idx];
        let sc = &self.scratch;
        let m_u32 = seq_len as u32;
        let m_active = if n1_p_target.is_some() { 1usize } else { seq_len };
        let m_active_u32 = m_active as u32;
        let p_target = n1_p_target.unwrap_or(0);
        let x_active_bda = if n1_p_target.is_some() {
            sc.x_bda + (p_target * self.d_model * 4) as u64
        } else {
            sc.x_bda
        };
        let norm_f32_q_bda = if n1_p_target.is_some() {
            sc.norm_f32_bda + (p_target * self.d_model * 4) as u64
        } else {
            sc.norm_f32_bda
        };
        let norm_q8_q_bda = if n1_p_target.is_some() {
            sc.norm_q8_bda + (p_target * self.d_model.div_ceil(32) * 40) as u64
        } else {
            sc.norm_q8_bda
        };
        let q_base = (layer_idx as u32) * QUERIES_PER_LAYER;

        let stamp = |offset: u32| {
            if stamp_queries {
                if let Some(ref prof) = self.profiler {
                    prof.cmd_stamp(cmd, fns, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, q_base + offset);
                }
            }
        };

        let use_clk = clock_prof_bda != 0 && clk_pipes.is_some();
        let imma_per_row = self.fast_per_row || self.all_weights_i8_row || crate::geru_env::gpu_imma_per_row();
        let (dmodel_norm_i8_bit, dmodel_imma_gemm_flags, dmodel_imma_qkv_flags, dmodel_imma_gu_flags) =
            Self::imma_act_flags_for_k(self.d_model, imma_per_row);
        let can_imma_seq = self.can_use_imma(seq_len);
        let can_imma_active = if n1_p_target.is_some() {
            self.can_use_imma(m_active)
        } else {
            can_imma_seq
        };
        let can_coopmat_seq = self.can_use_coopmat(seq_len);
        let can_coopmat_active = if n1_p_target.is_some() {
            self.can_use_coopmat(m_active)
        } else {
            can_coopmat_seq
        };

        let k_path = select_mat_path(&plan.k, can_imma_seq, can_coopmat_seq);
        let v_path = select_mat_path(&plan.v, can_imma_seq, can_coopmat_seq);
        let kv_uses_imma = k_path == VulkanMatPath::Imma || v_path == VulkanMatPath::Imma;
        let kv_uses_f16 = k_path == VulkanMatPath::F16 || v_path == VulkanMatPath::F16;
        let kv_uses_q8 = k_path == VulkanMatPath::Q8 || v_path == VulkanMatPath::Q8;
        let kv_uses_f32 = k_path == VulkanMatPath::F32 || v_path == VulkanMatPath::F32;

        let q_path = select_mat_path(&plan.q, can_imma_active, can_coopmat_active);
        let q_uses_imma = q_path == VulkanMatPath::Imma;
        let q_uses_f16 = q_path == VulkanMatPath::F16;
        let q_uses_q8 = q_path == VulkanMatPath::Q8;
        let q_uses_f32 = q_path == VulkanMatPath::F32;
        let qkv_uses_coopmat = kv_uses_f16 || (n1_p_target.is_none() && q_uses_f16);
        let qkv_uses_imma = kv_uses_imma || (n1_p_target.is_none() && q_uses_imma);

        stamp(0); // 0..1: prefetch / layer entry
        stamp(1); // 1..2: attn_norm
        {
            let push_and_dispatch_norm = |pc: &RmsNormQuantPc, wgs: u32, dt_opt: &mut Option<&mut GpuDispatchTelemetry>| {
                (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.rmsnorm_quant_q8_1);
                (fns.cmd_push_constants)(
                    cmd,
                    pipes.layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    std::mem::size_of::<RmsNormQuantPc>() as u32,
                    (pc as *const RmsNormQuantPc) as *const _,
                );
                (fns.cmd_dispatch)(cmd, wgs, 1, 1);
                if let Some(ref mut dt) = *dt_opt {
                    let c = u64::from(wgs);
                    dt.record_dispatch("rmsnorm_quant_q8_1", DispatchCategory::Utility, c, c);
                }
            };

            let q_needs_separate = n1_p_target.is_some()
                && ((q_uses_q8 && !kv_uses_q8)
                    || (q_uses_f32 && !kv_uses_f32)
                    || (q_uses_f16 && !kv_uses_f16)
                    || (q_uses_imma && !kv_uses_imma));
            let (base_x_ptr, base_res_ptr, bf16_in_flags) = if input_bf16_bda != 0 {
                (input_bf16_bda, sc.x_bda, 64u32 | 128u32)
            } else {
                (sc.x_bda, 0u64, 0u32)
            };

            let qkv_norm_xform = (if self.fwht_qkv { 4096u32 } else { 0u32 })
                | (if self.fold_attn_gamma { 8192u32 } else { 0u32 });
            if let (Some(pt), true) = (n1_p_target, q_needs_separate) {
                let mut kv_flags = bf16_in_flags | qkv_norm_xform;
                if kv_uses_imma {
                    kv_flags |= 256u32 | dmodel_norm_i8_bit;
                    if kv_uses_f16 {
                        kv_flags |= 4u32;
                    }
                } else if kv_uses_f16 {
                    kv_flags |= 32u32;
                }
                if kv_uses_q8 {
                    kv_flags |= 2u32;
                }
                if kv_uses_f32 || (kv_flags & 294u32) == 0 {
                    kv_flags |= 4u32;
                }
                let kv_pc = RmsNormQuantPc {
                    x_ptr: base_x_ptr,
                    res_ptr: base_res_ptr,
                    gamma_ptr: nb.attn_norm,
                    out_f32_ptr: sc.norm_f32_bda,
                    out_q8_ptr: sc.norm_q8_bda,
                    out_f16_ptr: sc.norm_f16_bda,
                    m: m_u32,
                    k: self.d_model as u32,
                    eps: self.eps,
                    flags: kv_flags,
                };
                push_and_dispatch_norm(&kv_pc, m_u32, &mut dispatch_tel);

                let mut q_flags = (if input_bf16_bda != 0 { 64u32 } else { 0u32 }) | qkv_norm_xform;
                if q_uses_imma && !kv_uses_imma {
                    q_flags |= 256u32 | dmodel_norm_i8_bit;
                    if q_uses_f16 {
                        q_flags |= 4u32;
                    }
                } else if q_uses_f16 && !kv_uses_f16 && !kv_uses_imma {
                    q_flags |= 32u32;
                } else if q_uses_f16 && kv_uses_imma {
                    q_flags |= 4u32;
                }
                if q_uses_q8 && !kv_uses_q8 {
                    q_flags |= 2u32;
                }
                if q_uses_f32 && !kv_uses_f32 {
                    q_flags |= 4u32;
                }
                let q_x_ptr = if input_bf16_bda != 0 {
                    input_bf16_bda + (pt * self.d_model * 2) as u64
                } else {
                    x_active_bda
                };
                let q_f16_ptr = if (q_flags & (32u32 | 256u32)) != 0 {
                    sc.norm_f16_bda + (pt * self.d_model * 2) as u64
                } else {
                    0
                };
                let q_pc = RmsNormQuantPc {
                    x_ptr: q_x_ptr,
                    res_ptr: 0,
                    gamma_ptr: nb.attn_norm,
                    out_f32_ptr: norm_f32_q_bda,
                    out_q8_ptr: norm_q8_q_bda,
                    out_f16_ptr: q_f16_ptr,
                    m: 1,
                    k: self.d_model as u32,
                    eps: self.eps,
                    flags: q_flags,
                };
                push_and_dispatch_norm(&q_pc, 1, &mut dispatch_tel);
            } else {
                let mut flags = bf16_in_flags | qkv_norm_xform;
                if kv_uses_imma || q_uses_imma {
                    flags |= 256u32 | dmodel_norm_i8_bit;
                    if kv_uses_f16 || q_uses_f16 {
                        flags |= 4u32;
                    }
                } else if kv_uses_f16 || q_uses_f16 {
                    flags |= 32u32;
                }
                if kv_uses_q8 || q_uses_q8 {
                    flags |= 2u32;
                }
                if kv_uses_f32 || q_uses_f32 || (flags & 294u32) == 0 {
                    flags |= 4u32;
                }
                let pc = RmsNormQuantPc {
                    x_ptr: base_x_ptr,
                    res_ptr: base_res_ptr,
                    gamma_ptr: nb.attn_norm,
                    out_f32_ptr: sc.norm_f32_bda,
                    out_q8_ptr: sc.norm_q8_bda,
                    out_f16_ptr: sc.norm_f16_bda,
                    m: m_u32,
                    k: self.d_model as u32,
                    eps: self.eps,
                    flags,
                };
                push_and_dispatch_norm(&pc, m_u32, &mut dispatch_tel);
            }
            self.cmd_barrier_compute_only(cmd);
        }

        stamp(2); // 2..3: qkv_kv_or_fused (K/V on L-1, or full QKV on 0..L-2)
        {
            if let Some(_pt) = n1_p_target {
                if can_imma_seq
                    && plan.k.kind == GpuWeightKind::GpuTcI8Row
                    && plan.v.kind == GpuWeightKind::GpuTcI8Row
                    && self.kv_dim % 16 == 0
                    && self.d_model % 32 == 0
                {
                    let qkv_flags = dmodel_imma_qkv_flags;
                    let use_m32 = seq_len <= 32;
                    let (pipe_name, bm, bn) = if use_m32 {
                        ("gemm_qkv_i8_imma_m32", 32u32, 64u32)
                    } else {
                        ("gemm_qkv_i8_imma_m64", 64u32, 128u32)
                    };
                    if use_clk {
                        let cp = clk_pipes.unwrap();
                        let pipe = if use_m32 {
                            cp.gemm_qkv_i8_imma_m32
                        } else {
                            cp.gemm_qkv_i8_imma_m64
                        };
                        let qkv_pc = QkvTetradGemmClkPc {
                            wq_ptr: 0,
                            wk_ptr: layer_vram_bda + plan.k.rel_offset_in_layer,
                            wv_ptr: layer_vram_bda + plan.v.rel_offset_in_layer,
                            x_q8_ptr: sc.norm_f16_bda,
                            bq_ptr: 0,
                            bk_ptr: nb.k_bias,
                            bv_ptr: nb.v_bias,
                            oq_ptr: 0,
                            ok_ptr: sc.k_tm_bda,
                            ov_ptr: sc.v_tm_bda,
                            m: m_u32,
                            nq: 0,
                            nk: self.kv_dim as u32,
                            nv: self.kv_dim as u32,
                            k: self.d_model as u32,
                            flags: qkv_flags,
                            clock_prof_ptr: clock_prof_bda + 40,
                        };
                        (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                        (fns.cmd_push_constants)(
                            cmd,
                            pipes.layout,
                            VK_SHADER_STAGE_COMPUTE_BIT,
                            0,
                            std::mem::size_of::<QkvTetradGemmClkPc>() as u32,
                            (&qkv_pc as *const QkvTetradGemmClkPc) as *const _,
                        );
                    } else {
                        let pipe = if use_m32 {
                            pipes.gemm_qkv_i8_imma_m32
                        } else {
                            pipes.gemm_qkv_i8_imma_m64
                        };
                        let qkv_pc = QkvTetradGemmPc {
                            wq_ptr: 0,
                            wk_ptr: layer_vram_bda + plan.k.rel_offset_in_layer,
                            wv_ptr: layer_vram_bda + plan.v.rel_offset_in_layer,
                            x_q8_ptr: sc.norm_f16_bda,
                            bq_ptr: 0,
                            bk_ptr: nb.k_bias,
                            bv_ptr: nb.v_bias,
                            oq_ptr: 0,
                            ok_ptr: sc.k_tm_bda,
                            ov_ptr: sc.v_tm_bda,
                            m: m_u32,
                            nq: 0,
                            nk: self.kv_dim as u32,
                            nv: self.kv_dim as u32,
                            k: self.d_model as u32,
                            flags: qkv_flags,
                        };
                        (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                        (fns.cmd_push_constants)(
                            cmd,
                            pipes.layout,
                            VK_SHADER_STAGE_COMPUTE_BIT,
                            0,
                            std::mem::size_of::<QkvTetradGemmPc>() as u32,
                            (&qkv_pc as *const QkvTetradGemmPc) as *const _,
                        );
                    }
                    let kv_tiles = (self.kv_dim as u32).div_ceil(bn);
                    let gx = kv_tiles * 2;
                    let gy = m_u32.div_ceil(bm);
                    (fns.cmd_dispatch)(cmd, gx, gy, 1);
                    if let Some(ref mut dt) = dispatch_tel {
                        let wgs = u64::from(gx) * u64::from(gy);
                        dt.record_dispatch(pipe_name, DispatchCategory::CoopMat, wgs, wgs);
                    }
                } else if self.can_use_coopmat(seq_len)
                    && plan.k.kind.is_qkv_panel()
                    && plan.v.kind.is_qkv_panel()
                    && self.kv_dim % 4 == 0
                    && self.d_model % 32 == 0
                {
                    let mut qkv_flags = 8u32; // x_is_f16
                    if plan.k.kind == GpuWeightKind::Blockq8 {
                        qkv_flags |= 2u32;
                    }
                    if plan.v.kind == GpuWeightKind::Blockq8 {
                        qkv_flags |= 4u32;
                    }
                    if plan.k.kind == GpuWeightKind::GpuTcI8Row {
                        qkv_flags |= 32u32;
                    }
                    if plan.v.kind == GpuWeightKind::GpuTcI8Row {
                        qkv_flags |= 64u32;
                    }
                    let use_m32 = seq_len <= 32;
                    let (pipe_name, bm, bn) = if use_m32 {
                        ("gemm_qkv_tetrad_coopmat_m32", 32u32, 64u32)
                    } else {
                        ("gemm_qkv_tetrad_coopmat_m64", 64u32, 128u32)
                    };
                    if use_clk {
                        let cp = clk_pipes.unwrap();
                        let pipe = if use_m32 {
                            cp.gemm_qkv_tetrad_coopmat_m32
                        } else {
                            cp.gemm_qkv_tetrad_coopmat_m64
                        };
                        let qkv_pc = QkvTetradGemmClkPc {
                            wq_ptr: 0,
                            wk_ptr: layer_vram_bda + plan.k.rel_offset_in_layer,
                            wv_ptr: layer_vram_bda + plan.v.rel_offset_in_layer,
                            x_q8_ptr: sc.norm_f16_bda,
                            bq_ptr: 0,
                            bk_ptr: nb.k_bias,
                            bv_ptr: nb.v_bias,
                            oq_ptr: 0,
                            ok_ptr: sc.k_tm_bda,
                            ov_ptr: sc.v_tm_bda,
                            m: m_u32,
                            nq: 0,
                            nk: self.kv_dim as u32,
                            nv: self.kv_dim as u32,
                            k: self.d_model as u32,
                            flags: qkv_flags,
                            clock_prof_ptr: clock_prof_bda + 40,
                        };
                        (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                        (fns.cmd_push_constants)(
                            cmd,
                            pipes.layout,
                            VK_SHADER_STAGE_COMPUTE_BIT,
                            0,
                            std::mem::size_of::<QkvTetradGemmClkPc>() as u32,
                            (&qkv_pc as *const QkvTetradGemmClkPc) as *const _,
                        );
                    } else {
                        let pipe = if use_m32 {
                            pipes.gemm_qkv_tetrad_coopmat_m32
                        } else {
                            pipes.gemm_qkv_tetrad_coopmat_m64
                        };
                        let qkv_pc = QkvTetradGemmPc {
                            wq_ptr: 0,
                            wk_ptr: layer_vram_bda + plan.k.rel_offset_in_layer,
                            wv_ptr: layer_vram_bda + plan.v.rel_offset_in_layer,
                            x_q8_ptr: sc.norm_f16_bda,
                            bq_ptr: 0,
                            bk_ptr: nb.k_bias,
                            bv_ptr: nb.v_bias,
                            oq_ptr: 0,
                            ok_ptr: sc.k_tm_bda,
                            ov_ptr: sc.v_tm_bda,
                            m: m_u32,
                            nq: 0,
                            nk: self.kv_dim as u32,
                            nv: self.kv_dim as u32,
                            k: self.d_model as u32,
                            flags: qkv_flags,
                        };
                        (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                        (fns.cmd_push_constants)(
                            cmd,
                            pipes.layout,
                            VK_SHADER_STAGE_COMPUTE_BIT,
                            0,
                            std::mem::size_of::<QkvTetradGemmPc>() as u32,
                            (&qkv_pc as *const QkvTetradGemmPc) as *const _,
                        );
                    }
                    let kv_tiles = (self.kv_dim as u32).div_ceil(bn);
                    let gx = kv_tiles * 2;
                    let gy = m_u32.div_ceil(bm);
                    (fns.cmd_dispatch)(cmd, gx, gy, 1);
                    if let Some(ref mut dt) = dispatch_tel {
                        let wgs = u64::from(gx) * u64::from(gy);
                        dt.record_dispatch(pipe_name, DispatchCategory::CoopMat, wgs, wgs);
                    }
                } else if seq_len > 4
                    && plan.k.kind.is_qkv_panel()
                    && plan.v.kind.is_qkv_panel()
                    && self.kv_dim % 4 == 0
                    && self.d_model % 32 == 0
                {
                    let mut qkv_flags = 0u32;
                    if plan.k.kind == GpuWeightKind::Blockq8 {
                        qkv_flags |= 2u32;
                    }
                    if plan.v.kind == GpuWeightKind::Blockq8 {
                        qkv_flags |= 4u32;
                    }
                    if plan.k.kind == GpuWeightKind::GpuTcI8Row {
                        qkv_flags |= 32u32;
                    }
                    if plan.v.kind == GpuWeightKind::GpuTcI8Row {
                        qkv_flags |= 64u32;
                    }
                    let qkv_pc = QkvTetradGemmPc {
                        wq_ptr: 0,
                        wk_ptr: layer_vram_bda + plan.k.rel_offset_in_layer,
                        wv_ptr: layer_vram_bda + plan.v.rel_offset_in_layer,
                        x_q8_ptr: sc.norm_q8_bda,
                        bq_ptr: 0,
                        bk_ptr: nb.k_bias,
                        bv_ptr: nb.v_bias,
                        oq_ptr: 0,
                        ok_ptr: sc.k_tm_bda,
                        ov_ptr: sc.v_tm_bda,
                        m: m_u32,
                        nq: 0,
                        nk: self.kv_dim as u32,
                        nv: self.kv_dim as u32,
                        k: self.d_model as u32,
                        flags: qkv_flags,
                    };
                    (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.gemm_qkv_tetrad_dp4a);
                    (fns.cmd_push_constants)(
                        cmd,
                        pipes.layout,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        std::mem::size_of::<QkvTetradGemmPc>() as u32,
                        (&qkv_pc as *const QkvTetradGemmPc) as *const _,
                    );
                    let kv_tiles = (self.kv_dim as u32).div_ceil(32);
                    let gx = kv_tiles * 2;
                    let gy = m_u32.div_ceil(32);
                    (fns.cmd_dispatch)(cmd, gx, gy, 1);
                    if let Some(ref mut dt) = dispatch_tel {
                        let wgs = u64::from(gx) * u64::from(gy);
                        dt.record_dispatch("gemm_qkv_tetrad_dp4a", DispatchCategory::Dp4a, wgs, wgs);
                    }
                } else {
                    let kv_f16 = if kv_uses_f16 && !kv_uses_imma {
                        sc.norm_f16_bda
                    } else {
                        0
                    };
                    let kv_i8 = if kv_uses_imma { sc.norm_f16_bda } else { 0 };
                    self.cmd_dispatch_matmul(
                        cmd,
                        layer_vram_bda,
                        &plan.k,
                        seq_len,
                        sc.norm_f32_bda,
                        kv_f16,
                        sc.norm_q8_bda,
                        kv_i8,
                        dmodel_imma_gemm_flags,
                        nb.k_bias,
                        sc.k_tm_bda,
                        false,
                        clk_pipes,
                        clock_prof_bda,
                        dispatch_tel.as_deref_mut(),
                    );
                    self.cmd_dispatch_matmul(
                        cmd,
                        layer_vram_bda,
                        &plan.v,
                        seq_len,
                        sc.norm_f32_bda,
                        kv_f16,
                        sc.norm_q8_bda,
                        kv_i8,
                        dmodel_imma_gemm_flags,
                        nb.v_bias,
                        sc.v_tm_bda,
                        false,
                        clk_pipes,
                        clock_prof_bda,
                        dispatch_tel.as_deref_mut(),
                    );
                }
                if stamp_queries {
                    self.cmd_barrier_compute_only(cmd);
                }
                stamp(3); // 3..4: qkv_q_sliced (Q projects ONLY p_target, M = 1)
                self.cmd_dispatch_matmul(
                    cmd,
                    layer_vram_bda,
                    &plan.q,
                    1,
                    norm_f32_q_bda,
                    0,
                    norm_q8_q_bda,
                    0,
                    0,
                    nb.q_bias,
                    sc.q_bda,
                    false,
                    clk_pipes,
                    clock_prof_bda,
                    dispatch_tel.as_deref_mut(),
                );
                self.cmd_barrier_compute_only(cmd);
            } else {
                if can_imma_seq
                    && plan.q.kind == GpuWeightKind::GpuTcI8Row
                    && plan.k.kind == GpuWeightKind::GpuTcI8Row
                    && plan.v.kind == GpuWeightKind::GpuTcI8Row
                    && self.q_dim % 16 == 0
                    && self.kv_dim % 16 == 0
                    && self.d_model % 32 == 0
                {
                    let qkv_flags = dmodel_imma_qkv_flags;
                    let use_m32 = seq_len <= 32;
                    let (pipe_name, bm, bn) = if use_m32 {
                        ("gemm_qkv_i8_imma_m32", 32u32, 64u32)
                    } else {
                        ("gemm_qkv_i8_imma_m64", 64u32, 128u32)
                    };
                    if use_clk {
                        let cp = clk_pipes.unwrap();
                        let pipe = if use_m32 {
                            cp.gemm_qkv_i8_imma_m32
                        } else {
                            cp.gemm_qkv_i8_imma_m64
                        };
                        let qkv_pc = QkvTetradGemmClkPc {
                            wq_ptr: layer_vram_bda + plan.q.rel_offset_in_layer,
                            wk_ptr: layer_vram_bda + plan.k.rel_offset_in_layer,
                            wv_ptr: layer_vram_bda + plan.v.rel_offset_in_layer,
                            x_q8_ptr: sc.norm_f16_bda,
                            bq_ptr: nb.q_bias,
                            bk_ptr: nb.k_bias,
                            bv_ptr: nb.v_bias,
                            oq_ptr: sc.q_bda,
                            ok_ptr: sc.k_tm_bda,
                            ov_ptr: sc.v_tm_bda,
                            m: m_u32,
                            nq: self.q_dim as u32,
                            nk: self.kv_dim as u32,
                            nv: self.kv_dim as u32,
                            k: self.d_model as u32,
                            flags: qkv_flags,
                            clock_prof_ptr: clock_prof_bda + 40,
                        };
                        (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                        (fns.cmd_push_constants)(
                            cmd,
                            pipes.layout,
                            VK_SHADER_STAGE_COMPUTE_BIT,
                            0,
                            std::mem::size_of::<QkvTetradGemmClkPc>() as u32,
                            (&qkv_pc as *const QkvTetradGemmClkPc) as *const _,
                        );
                    } else {
                        let pipe = if use_m32 {
                            pipes.gemm_qkv_i8_imma_m32
                        } else {
                            pipes.gemm_qkv_i8_imma_m64
                        };
                        let qkv_pc = QkvTetradGemmPc {
                            wq_ptr: layer_vram_bda + plan.q.rel_offset_in_layer,
                            wk_ptr: layer_vram_bda + plan.k.rel_offset_in_layer,
                            wv_ptr: layer_vram_bda + plan.v.rel_offset_in_layer,
                            x_q8_ptr: sc.norm_f16_bda,
                            bq_ptr: nb.q_bias,
                            bk_ptr: nb.k_bias,
                            bv_ptr: nb.v_bias,
                            oq_ptr: sc.q_bda,
                            ok_ptr: sc.k_tm_bda,
                            ov_ptr: sc.v_tm_bda,
                            m: m_u32,
                            nq: self.q_dim as u32,
                            nk: self.kv_dim as u32,
                            nv: self.kv_dim as u32,
                            k: self.d_model as u32,
                            flags: qkv_flags,
                        };
                        (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                        (fns.cmd_push_constants)(
                            cmd,
                            pipes.layout,
                            VK_SHADER_STAGE_COMPUTE_BIT,
                            0,
                            std::mem::size_of::<QkvTetradGemmPc>() as u32,
                            (&qkv_pc as *const QkvTetradGemmPc) as *const _,
                        );
                    }
                    let total_tiles = (self.q_dim as u32).div_ceil(bn) + (self.kv_dim as u32).div_ceil(bn) * 2;
                    let gy = m_u32.div_ceil(bm);
                    (fns.cmd_dispatch)(cmd, total_tiles, gy, 1);
                    if let Some(ref mut dt) = dispatch_tel {
                        let wgs = u64::from(total_tiles) * u64::from(gy);
                        dt.record_dispatch(pipe_name, DispatchCategory::CoopMat, wgs, wgs);
                    }
                } else if self.can_use_coopmat(seq_len)
                    && plan.q.kind.is_qkv_panel()
                    && plan.k.kind.is_qkv_panel()
                    && plan.v.kind.is_qkv_panel()
                    && self.q_dim % 4 == 0
                    && self.kv_dim % 4 == 0
                    && self.d_model % 32 == 0
                {
                    let mut qkv_flags = 8u32; // x_is_f16
                    if plan.q.kind == GpuWeightKind::Blockq8 {
                        qkv_flags |= 1u32;
                    }
                    if plan.k.kind == GpuWeightKind::Blockq8 {
                        qkv_flags |= 2u32;
                    }
                    if plan.v.kind == GpuWeightKind::Blockq8 {
                        qkv_flags |= 4u32;
                    }
                    if plan.q.kind == GpuWeightKind::GpuTcI8Row {
                        qkv_flags |= 16u32;
                    }
                    if plan.k.kind == GpuWeightKind::GpuTcI8Row {
                        qkv_flags |= 32u32;
                    }
                    if plan.v.kind == GpuWeightKind::GpuTcI8Row {
                        qkv_flags |= 64u32;
                    }
                    let use_m32 = seq_len <= 32;
                    let (pipe_name, bm, bn) = if use_m32 {
                        ("gemm_qkv_tetrad_coopmat_m32", 32u32, 64u32)
                    } else {
                        ("gemm_qkv_tetrad_coopmat_m64", 64u32, 128u32)
                    };
                    if use_clk {
                        let cp = clk_pipes.unwrap();
                        let pipe = if use_m32 {
                            cp.gemm_qkv_tetrad_coopmat_m32
                        } else {
                            cp.gemm_qkv_tetrad_coopmat_m64
                        };
                        let qkv_pc = QkvTetradGemmClkPc {
                            wq_ptr: layer_vram_bda + plan.q.rel_offset_in_layer,
                            wk_ptr: layer_vram_bda + plan.k.rel_offset_in_layer,
                            wv_ptr: layer_vram_bda + plan.v.rel_offset_in_layer,
                            x_q8_ptr: sc.norm_f16_bda,
                            bq_ptr: nb.q_bias,
                            bk_ptr: nb.k_bias,
                            bv_ptr: nb.v_bias,
                            oq_ptr: sc.q_bda,
                            ok_ptr: sc.k_tm_bda,
                            ov_ptr: sc.v_tm_bda,
                            m: m_u32,
                            nq: self.q_dim as u32,
                            nk: self.kv_dim as u32,
                            nv: self.kv_dim as u32,
                            k: self.d_model as u32,
                            flags: qkv_flags,
                            clock_prof_ptr: clock_prof_bda + 40,
                        };
                        (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                        (fns.cmd_push_constants)(
                            cmd,
                            pipes.layout,
                            VK_SHADER_STAGE_COMPUTE_BIT,
                            0,
                            std::mem::size_of::<QkvTetradGemmClkPc>() as u32,
                            (&qkv_pc as *const QkvTetradGemmClkPc) as *const _,
                        );
                    } else {
                        let pipe = if use_m32 {
                            pipes.gemm_qkv_tetrad_coopmat_m32
                        } else {
                            pipes.gemm_qkv_tetrad_coopmat_m64
                        };
                        let qkv_pc = QkvTetradGemmPc {
                            wq_ptr: layer_vram_bda + plan.q.rel_offset_in_layer,
                            wk_ptr: layer_vram_bda + plan.k.rel_offset_in_layer,
                            wv_ptr: layer_vram_bda + plan.v.rel_offset_in_layer,
                            x_q8_ptr: sc.norm_f16_bda,
                            bq_ptr: nb.q_bias,
                            bk_ptr: nb.k_bias,
                            bv_ptr: nb.v_bias,
                            oq_ptr: sc.q_bda,
                            ok_ptr: sc.k_tm_bda,
                            ov_ptr: sc.v_tm_bda,
                            m: m_u32,
                            nq: self.q_dim as u32,
                            nk: self.kv_dim as u32,
                            nv: self.kv_dim as u32,
                            k: self.d_model as u32,
                            flags: qkv_flags,
                        };
                        (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                        (fns.cmd_push_constants)(
                            cmd,
                            pipes.layout,
                            VK_SHADER_STAGE_COMPUTE_BIT,
                            0,
                            std::mem::size_of::<QkvTetradGemmPc>() as u32,
                            (&qkv_pc as *const QkvTetradGemmPc) as *const _,
                        );
                    }
                    let total_tiles = (self.q_dim as u32).div_ceil(bn) + (self.kv_dim as u32).div_ceil(bn) * 2;
                    let gy = m_u32.div_ceil(bm);
                    (fns.cmd_dispatch)(cmd, total_tiles, gy, 1);
                    if let Some(ref mut dt) = dispatch_tel {
                        let wgs = u64::from(total_tiles) * u64::from(gy);
                        dt.record_dispatch(pipe_name, DispatchCategory::CoopMat, wgs, wgs);
                    }
                } else if seq_len > 4
                    && plan.q.kind.is_qkv_panel()
                    && plan.k.kind.is_qkv_panel()
                    && plan.v.kind.is_qkv_panel()
                    && self.q_dim % 4 == 0
                    && self.kv_dim % 4 == 0
                    && self.d_model % 32 == 0
                {
                    let mut qkv_flags = 0u32;
                    if plan.q.kind == GpuWeightKind::Blockq8 {
                        qkv_flags |= 1u32;
                    }
                    if plan.k.kind == GpuWeightKind::Blockq8 {
                        qkv_flags |= 2u32;
                    }
                    if plan.v.kind == GpuWeightKind::Blockq8 {
                        qkv_flags |= 4u32;
                    }
                    if plan.q.kind == GpuWeightKind::GpuTcI8Row {
                        qkv_flags |= 16u32;
                    }
                    if plan.k.kind == GpuWeightKind::GpuTcI8Row {
                        qkv_flags |= 32u32;
                    }
                    if plan.v.kind == GpuWeightKind::GpuTcI8Row {
                        qkv_flags |= 64u32;
                    }
                    let qkv_pc = QkvTetradGemmPc {
                        wq_ptr: layer_vram_bda + plan.q.rel_offset_in_layer,
                        wk_ptr: layer_vram_bda + plan.k.rel_offset_in_layer,
                        wv_ptr: layer_vram_bda + plan.v.rel_offset_in_layer,
                        x_q8_ptr: sc.norm_q8_bda,
                        bq_ptr: nb.q_bias,
                        bk_ptr: nb.k_bias,
                        bv_ptr: nb.v_bias,
                        oq_ptr: sc.q_bda,
                        ok_ptr: sc.k_tm_bda,
                        ov_ptr: sc.v_tm_bda,
                        m: m_u32,
                        nq: self.q_dim as u32,
                        nk: self.kv_dim as u32,
                        nv: self.kv_dim as u32,
                        k: self.d_model as u32,
                        flags: qkv_flags,
                    };
                    (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.gemm_qkv_tetrad_dp4a);
                    (fns.cmd_push_constants)(
                        cmd,
                        pipes.layout,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        std::mem::size_of::<QkvTetradGemmPc>() as u32,
                        (&qkv_pc as *const QkvTetradGemmPc) as *const _,
                    );
                    let total_tiles = (self.q_dim as u32).div_ceil(32) + (self.kv_dim as u32).div_ceil(32) * 2;
                    let gy = m_u32.div_ceil(32);
                    (fns.cmd_dispatch)(cmd, total_tiles, gy, 1);
                    if let Some(ref mut dt) = dispatch_tel {
                        let wgs = u64::from(total_tiles) * u64::from(gy);
                        dt.record_dispatch("gemm_qkv_tetrad_dp4a", DispatchCategory::Dp4a, wgs, wgs);
                    }
                } else {
                    let qkv_f16 = if qkv_uses_coopmat
                        && !(kv_uses_imma || (n1_p_target.is_none() && q_uses_imma))
                    {
                        sc.norm_f16_bda
                    } else {
                        0
                    };
                    let qkv_i8 = if qkv_uses_imma { sc.norm_f16_bda } else { 0 };
                    self.cmd_dispatch_matmul(
                        cmd,
                        layer_vram_bda,
                        &plan.q,
                        seq_len,
                        sc.norm_f32_bda,
                        qkv_f16,
                        sc.norm_q8_bda,
                        qkv_i8,
                        dmodel_imma_gemm_flags,
                        nb.q_bias,
                        sc.q_bda,
                        false,
                        clk_pipes,
                        clock_prof_bda,
                        dispatch_tel.as_deref_mut(),
                    );
                    self.cmd_dispatch_matmul(
                        cmd,
                        layer_vram_bda,
                        &plan.k,
                        seq_len,
                        sc.norm_f32_bda,
                        qkv_f16,
                        sc.norm_q8_bda,
                        qkv_i8,
                        dmodel_imma_gemm_flags,
                        nb.k_bias,
                        sc.k_tm_bda,
                        false,
                        clk_pipes,
                        clock_prof_bda,
                        dispatch_tel.as_deref_mut(),
                    );
                    self.cmd_dispatch_matmul(
                        cmd,
                        layer_vram_bda,
                        &plan.v,
                        seq_len,
                        sc.norm_f32_bda,
                        qkv_f16,
                        sc.norm_q8_bda,
                        qkv_i8,
                        dmodel_imma_gemm_flags,
                        nb.v_bias,
                        sc.v_tm_bda,
                        false,
                        clk_pipes,
                        clock_prof_bda,
                        dispatch_tel.as_deref_mut(),
                    );
                }
                self.cmd_barrier_compute_only(cmd);
                stamp(3); // 3..4: qkv_q_sliced (0-duration on full-sequence layers 0..L-2)
            }
        }

        stamp(4); // 4..5: qknorm_rope_q (split q_only on L-1, or fused Q+KV on full layers)
        {
            let base_r_flags = if self.rope_neox { 1u32 } else { 0u32 } | 4u32;
            (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.qknorm_rope_hm_pack);
            if n1_p_target.is_some() {
                let q_pc = QkNormRopePc {
                    q_ptr: sc.q_bda,
                    k_tm_ptr: sc.k_tm_bda,
                    v_tm_ptr: sc.v_tm_bda,
                    k_hm_ptr: sc.k_hm_bda,
                    v_hm_ptr: sc.v_hm_bda,
                    q_norm_ptr: nb.attn_q_norm,
                    k_norm_ptr: nb.attn_k_norm,
                    cos_ptr: self.cos_table_bda,
                    sin_ptr: self.sin_table_bda,
                    q_pos_ptr: q_pos_bda,
                    m: 1,
                    h_q: self.n_heads as u32,
                    h_kv: self.n_kv_heads as u32,
                    head_dim: self.head_dim as u32,
                    kv_stride: kv_stride as u32,
                    kv_write_offset: kv_write_offset as u32,
                    pos_offset: pos_offset as u32,
                    eps: self.eps,
                    flags: base_r_flags | 2u32 | 16u32, // q_single_tok | q_only
                    q_slice_pos: (pos_offset + p_target) as u32,
                };
                (fns.cmd_push_constants)(
                    cmd,
                    pipes.layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    std::mem::size_of::<QkNormRopePc>() as u32,
                    (&q_pc as *const QkNormRopePc) as *const _,
                );
                let gx_q = self.n_heads as u32;
                (fns.cmd_dispatch)(cmd, gx_q, 1, 1);
                if let Some(ref mut dt) = dispatch_tel {
                    let wgs = u64::from(gx_q);
                    dt.record_dispatch("qknorm_rope_hm_pack", DispatchCategory::Utility, wgs, wgs);
                }
                if stamp_queries {
                    self.cmd_barrier_compute_only(cmd);
                }
                stamp(5); // 5..6: qknorm_rope_kv
                let kv_pc = QkNormRopePc {
                    q_ptr: sc.q_bda,
                    k_tm_ptr: sc.k_tm_bda,
                    v_tm_ptr: sc.v_tm_bda,
                    k_hm_ptr: sc.k_hm_bda,
                    v_hm_ptr: sc.v_hm_bda,
                    q_norm_ptr: nb.attn_q_norm,
                    k_norm_ptr: nb.attn_k_norm,
                    cos_ptr: self.cos_table_bda,
                    sin_ptr: self.sin_table_bda,
                    q_pos_ptr: q_pos_bda,
                    m: m_u32,
                    h_q: self.n_heads as u32,
                    h_kv: self.n_kv_heads as u32,
                    head_dim: self.head_dim as u32,
                    kv_stride: kv_stride as u32,
                    kv_write_offset: kv_write_offset as u32,
                    pos_offset: pos_offset as u32,
                    eps: self.eps,
                    flags: base_r_flags | 8u32, // kv_only
                    q_slice_pos: 0,
                };
                (fns.cmd_push_constants)(
                    cmd,
                    pipes.layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    std::mem::size_of::<QkNormRopePc>() as u32,
                    (&kv_pc as *const QkNormRopePc) as *const _,
                );
                let gx_kv = self.n_kv_heads as u32;
                (fns.cmd_dispatch)(cmd, gx_kv, m_u32, 1);
                if let Some(ref mut dt) = dispatch_tel {
                    let wgs = u64::from(gx_kv) * u64::from(m_u32);
                    dt.record_dispatch("qknorm_rope_hm_pack", DispatchCategory::Utility, wgs, wgs);
                }
                self.cmd_barrier_compute_only(cmd);
            } else {
                let pc = QkNormRopePc {
                    q_ptr: sc.q_bda,
                    k_tm_ptr: sc.k_tm_bda,
                    v_tm_ptr: sc.v_tm_bda,
                    k_hm_ptr: sc.k_hm_bda,
                    v_hm_ptr: sc.v_hm_bda,
                    q_norm_ptr: nb.attn_q_norm,
                    k_norm_ptr: nb.attn_k_norm,
                    cos_ptr: self.cos_table_bda,
                    sin_ptr: self.sin_table_bda,
                    q_pos_ptr: q_pos_bda,
                    m: m_u32,
                    h_q: self.n_heads as u32,
                    h_kv: self.n_kv_heads as u32,
                    head_dim: self.head_dim as u32,
                    kv_stride: kv_stride as u32,
                    kv_write_offset: kv_write_offset as u32,
                    pos_offset: pos_offset as u32,
                    eps: self.eps,
                    flags: base_r_flags,
                    q_slice_pos: 0,
                };
                (fns.cmd_push_constants)(
                    cmd,
                    pipes.layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    std::mem::size_of::<QkNormRopePc>() as u32,
                    (&pc as *const QkNormRopePc) as *const _,
                );
                let gx = (self.n_heads + self.n_kv_heads) as u32;
                (fns.cmd_dispatch)(cmd, gx, m_u32, 1);
                if let Some(ref mut dt) = dispatch_tel {
                    let launched = u64::from(gx) * u64::from(m_u32);
                    dt.record_dispatch(
                        "qknorm_rope_hm_pack",
                        DispatchCategory::Utility,
                        launched,
                        launched,
                    );
                }
                self.cmd_barrier_compute_only(cmd);
                stamp(5); // 5..6: qknorm_rope_kv (0-duration on full-sequence layers 0..L-2)
            }
        }

        let o_path = select_mat_path(&plan.o, can_imma_active, can_coopmat_active);
        let o_uses_imma = o_path == VulkanMatPath::Imma;
        let o_uses_coopmat = o_path == VulkanMatPath::F16;
        let gqa_ratio = (self.n_heads / self.n_kv_heads.max(1)).max(1);
        let use_fa_w2 = self.head_dim <= 128
            && gqa_ratio <= 2
            && m_active <= 32
            && !pipes.flash_attn_gqa_coopmat_d128_w2.is_null();
        let (fa_coopmat_pipe, fa_coopmat_name) = if self.head_dim > 128 {
            (pipes.flash_attn_gqa_coopmat_d256, "flash_attn_gqa_coopmat_d256")
        } else if use_fa_w2 {
            (pipes.flash_attn_gqa_coopmat_d128_w2, "flash_attn_gqa_coopmat_d128_w2")
        } else {
            (pipes.flash_attn_gqa_coopmat_d128, "flash_attn_gqa_coopmat_d128")
        };
        let use_fa_coopmat = can_coopmat_active
            && !fa_coopmat_pipe.is_null()
            && (mask_type == 0 || mask_type == 1)
            && self.head_dim % 16 == 0
            && self.head_dim <= 256
            && attn_weights_bda == 0
            && kv_blocked_bda == 0;
        let fa_fuses_o_i8 = o_uses_imma && use_fa_coopmat && self.head_dim % 128 == 0;
        let fuse_o_q8 = !o_uses_imma
            && !o_uses_coopmat
            && !use_fa_coopmat
            && plan.o.kind.needs_q8_1_act()
            && self.head_dim % 32 == 0
            && self.ctx.device_info.subgroup_size == 32;

        stamp(6); // 6..7: gqa_attention
        {
            let mut fa_flags = 32u32; // kv_is_f16
            if self.fwht_wo {
                fa_flags |= 128u32; // apply_fwht_128 per head before output/quant
            }
            if fa_fuses_o_i8 {
                fa_flags |= 64u32; // write symmetric i8_g128 directly into attn_out_bda
            } else if o_uses_coopmat || o_uses_imma {
                fa_flags |= 16u32; // write_f16 directly into attn_out_bda
            } else if !fuse_o_q8 {
                fa_flags |= 1u32; // write_f32
            } else {
                fa_flags |= 2u32; // write_q8_1 directly
            }
            let (fa_pipe, fa_name, fa_cat, fa_gx, fa_gy) = if use_fa_coopmat {
                let warps_per_wg = if self.head_dim > 128 || use_fa_w2 { 2usize } else { 4usize };
                let q_pairs = if gqa_ratio < warps_per_wg { warps_per_wg / gqa_ratio } else { 1 };
                let head_groups = gqa_ratio.div_ceil(warps_per_wg);
                (
                    fa_coopmat_pipe,
                    fa_coopmat_name,
                    DispatchCategory::CoopMat,
                    (self.n_kv_heads * head_groups) as u32,
                    m_active_u32.div_ceil((16 * q_pairs) as u32),
                )
            } else {
                let gqa_ratio = self.n_heads / self.n_kv_heads.max(1);
                let (gx, gy) = if gqa_ratio == 4 && self.n_heads == self.n_kv_heads * 4 {
                    fa_flags |= 8u32;
                    (self.n_kv_heads as u32, m_active_u32)
                } else if gqa_ratio == 2 && self.n_heads == self.n_kv_heads * 2 {
                    fa_flags |= 4u32;
                    (self.n_kv_heads as u32, m_active_u32.div_ceil(2))
                } else {
                    (self.n_heads as u32, m_active_u32.div_ceil(4))
                };
                (pipes.flash_attn_gqa, "flash_attn_gqa", DispatchCategory::Fallback, gx, gy)
            };
            let pc = FlashAttnGqaPc {
                q_ptr: sc.q_bda,
                k_hm_ptr: sc.k_hm_bda,
                v_hm_ptr: sc.v_hm_bda,
                out_ptr: sc.attn_out_bda,
                q_pos_ptr: if n1_p_target.is_some() { 0 } else { q_pos_bda },
                kv_blocked_ptr: kv_blocked_bda,
                doc_span_ptr: if n1_p_target.is_some() { 0 } else { doc_span_bda },
                attn_weights_ptr: attn_weights_bda,
                out_q8_ptr: sc.norm_q8_bda,
                m: m_active_u32,
                kv_len: kv_len as u32,
                kv_stride: kv_stride as u32,
                h_q: self.n_heads as u32,
                h_kv: self.n_kv_heads as u32,
                head_dim: self.head_dim as u32,
                pos_offset: if n1_p_target.is_some() {
                    (pos_offset + p_target) as u32
                } else {
                    pos_offset as u32
                },
                mask_type,
                scale: 1.0f32 / (self.head_dim as f32).sqrt(),
                flags: fa_flags,
            };
            let mut fa_bind_pipe = fa_pipe;
            if use_fa_coopmat && use_clk {
                let cp = clk_pipes.unwrap();
                fa_bind_pipe = if self.head_dim > 128 {
                    cp.flash_attn_gqa_coopmat_d256
                } else if use_fa_w2 {
                    cp.flash_attn_gqa_coopmat_d128_w2
                } else {
                    cp.flash_attn_gqa_coopmat_d128
                };
                let clk_pc = FlashAttnGqaClkPc {
                    q_ptr: pc.q_ptr,
                    k_hm_ptr: pc.k_hm_ptr,
                    v_hm_ptr: pc.v_hm_ptr,
                    out_ptr: pc.out_ptr,
                    q_pos_ptr: pc.q_pos_ptr,
                    kv_blocked_ptr: pc.kv_blocked_ptr,
                    doc_span_ptr: pc.doc_span_ptr,
                    attn_weights_ptr: pc.attn_weights_ptr,
                    out_q8_ptr: pc.out_q8_ptr,
                    m: pc.m,
                    kv_len: pc.kv_len,
                    kv_stride: pc.kv_stride,
                    h_q: pc.h_q,
                    h_kv: pc.h_kv,
                    head_dim: pc.head_dim,
                    pos_offset: pc.pos_offset,
                    mask_type: pc.mask_type,
                    scale: pc.scale,
                    flags: pc.flags,
                    clock_prof_ptr: clock_prof_bda + 120,
                };
                (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fa_bind_pipe);
                (fns.cmd_push_constants)(
                    cmd,
                    pipes.layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    std::mem::size_of::<FlashAttnGqaClkPc>() as u32,
                    (&clk_pc as *const FlashAttnGqaClkPc) as *const _,
                );
            } else {
                (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fa_bind_pipe);
                (fns.cmd_push_constants)(
                    cmd,
                    pipes.layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    std::mem::size_of::<FlashAttnGqaPc>() as u32,
                    (&pc as *const FlashAttnGqaPc) as *const _,
                );
            }
            (fns.cmd_dispatch)(cmd, fa_gx, fa_gy, 1);
            if let Some(ref mut dt) = dispatch_tel {
                let wgs = u64::from(fa_gx) * u64::from(fa_gy);
                dt.record_dispatch(fa_name, fa_cat, wgs, wgs);
            }
            self.cmd_barrier_compute_only(cmd);
        }

        stamp(7); // 7..8: attn_out_quant
        {
            // When head_dim is not a multiple of 128 (e.g. 32 or 64), force g32 so i8 quantization
            // never pools multiple independent attention heads into a single shared scale.
            let (qdim_norm_i8_bit, qdim_imma_gemm_flags, _, _) = if !imma_per_row && self.head_dim % 128 != 0 {
                (2048u32, 128u32, 4u32, 1024u32)
            } else {
                Self::imma_act_flags_for_k(self.q_dim, imma_per_row)
            };
            let (o_x_i8_bda, o_i8_act_flags) = if fa_fuses_o_i8 {
                (sc.attn_out_bda, 64u32)
            } else if o_uses_imma {
                self.cmd_quant_to_i8(
                    cmd,
                    sc.attn_out_bda,
                    sc.norm_q8_bda,
                    m_active_u32,
                    self.q_dim as u32,
                    qdim_norm_i8_bit,
                    true,
                    &mut dispatch_tel,
                );
                (sc.norm_q8_bda, qdim_imma_gemm_flags)
            } else {
                if plan.o.kind.needs_q8_1_act() && !fuse_o_q8 && !o_uses_coopmat {
                    let q_pc = RmsNormQuantPc {
                        x_ptr: sc.attn_out_bda,
                        res_ptr: 0,
                        gamma_ptr: 0,
                        out_f32_ptr: 0,
                        out_q8_ptr: sc.norm_q8_bda,
                        out_f16_ptr: 0,
                        m: m_active_u32,
                        k: self.q_dim as u32,
                        eps: self.eps,
                        flags: 2u32 | 16u32, // quant_only -> BlockQ8_1
                    };
                    (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.rmsnorm_quant_q8_1);
                    (fns.cmd_push_constants)(
                        cmd,
                        pipes.layout,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        std::mem::size_of::<RmsNormQuantPc>() as u32,
                        (&q_pc as *const RmsNormQuantPc) as *const _,
                    );
                    (fns.cmd_dispatch)(cmd, m_active_u32, 1, 1);
                    if let Some(ref mut dt) = dispatch_tel {
                        let wgs = u64::from(m_active_u32);
                        dt.record_dispatch("rmsnorm_quant_q8_1", DispatchCategory::Utility, wgs, wgs);
                    }
                    self.cmd_barrier_compute_only(cmd);
                }
                (0u64, 0u32)
            };
            stamp(8); // 8..9: attn_out_gemm
            let has_attn_post = nb.attn_post_norm != 0;
            let o_out = if has_attn_post { sc.norm_f32_bda } else { x_active_bda };
            self.cmd_dispatch_matmul(
                cmd,
                layer_vram_bda,
                &plan.o,
                m_active,
                sc.attn_out_bda,
                if o_uses_coopmat { sc.attn_out_bda } else { 0 },
                sc.norm_q8_bda,
                o_x_i8_bda,
                o_i8_act_flags,
                nb.o_bias,
                o_out,
                !has_attn_post,
                clk_pipes,
                clock_prof_bda,
                dispatch_tel.as_deref_mut(),
            );
            self.cmd_barrier_compute_only(cmd);

            stamp(9); // 9..10: attn_post_norm
            if has_attn_post {
                let p_pc = RmsNormQuantPc {
                    x_ptr: sc.norm_f32_bda,
                    res_ptr: 0,
                    gamma_ptr: nb.attn_post_norm,
                    out_f32_ptr: sc.norm_f32_bda,
                    out_q8_ptr: 0,
                    out_f16_ptr: 0,
                    m: m_active_u32,
                    k: self.d_model as u32,
                    eps: self.eps,
                    flags: 4u32,
                };
                (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.rmsnorm_quant_q8_1);
                (fns.cmd_push_constants)(
                    cmd,
                    pipes.layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    std::mem::size_of::<RmsNormQuantPc>() as u32,
                    (&p_pc as *const RmsNormQuantPc) as *const _,
                );
                (fns.cmd_dispatch)(cmd, m_active_u32, 1, 1);
                if let Some(ref mut dt) = dispatch_tel {
                    let wgs = u64::from(m_active_u32);
                    dt.record_dispatch("rmsnorm_quant_q8_1", DispatchCategory::Utility, wgs, wgs);
                }
                self.cmd_barrier_compute_only(cmd);
            }
        }

        let (ffn_imma, ffn_f16, ffn_q8, ffn_f32) = if let Some(ref twin) = plan.gate_up_twin {
            let p = select_mat_path(twin, can_imma_active, can_coopmat_active);
            (
                p == VulkanMatPath::Imma,
                p == VulkanMatPath::F16,
                p == VulkanMatPath::Q8,
                p == VulkanMatPath::F32,
            )
        } else {
            let gp = select_mat_path(&plan.gate, can_imma_active, can_coopmat_active);
            let up = select_mat_path(&plan.up, can_imma_active, can_coopmat_active);
            (
                gp == VulkanMatPath::Imma || up == VulkanMatPath::Imma,
                gp == VulkanMatPath::F16 || up == VulkanMatPath::F16,
                gp == VulkanMatPath::Q8 || up == VulkanMatPath::Q8,
                gp == VulkanMatPath::F32 || up == VulkanMatPath::F32,
            )
        };
        let ffn_uses_coopmat = ffn_f16;

        stamp(10); // 10..11: attn_residual_add (0 when fused into attn_out_gemm or pre_ffn_norm)
        stamp(11); // 11..12: pre_ffn_norm (+ Gemma residual add if attn_post_norm present)
        {
            let has_attn_post = nb.attn_post_norm != 0;
            let mut flags = (if self.fwht_gate_up { 4096u32 } else { 0u32 })
                | (if self.fold_ffn_gamma { 8192u32 } else { 0u32 });
            if has_attn_post {
                flags |= 1u32;
            }
            if ffn_imma {
                flags |= 256u32 | dmodel_norm_i8_bit; // symmetric i8 -> norm_f16_bda
                if ffn_f16 {
                    flags |= 4u32; // CoopMat F16 falls back cleanly to norm_f32_bda
                }
            } else if ffn_f16 {
                flags |= 32u32; // write_f16
            }
            if ffn_q8 {
                flags |= 2u32; // write_q8_1
            }
            if ffn_f32 || (flags & 294u32) == 0 {
                flags |= 4u32; // write_f32
            }
            let pc = RmsNormQuantPc {
                x_ptr: x_active_bda,
                res_ptr: if has_attn_post { sc.norm_f32_bda } else { 0 },
                gamma_ptr: nb.ffn_norm,
                out_f32_ptr: sc.norm_f32_bda,
                out_q8_ptr: sc.norm_q8_bda,
                out_f16_ptr: sc.norm_f16_bda,
                m: m_active_u32,
                k: self.d_model as u32,
                eps: self.eps,
                flags,
            };
            (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.rmsnorm_quant_q8_1);
            (fns.cmd_push_constants)(
                cmd,
                pipes.layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                std::mem::size_of::<RmsNormQuantPc>() as u32,
                (&pc as *const RmsNormQuantPc) as *const _,
            );
            (fns.cmd_dispatch)(cmd, m_active_u32, 1, 1);
            if let Some(ref mut dt) = dispatch_tel {
                let wgs = u64::from(m_active_u32);
                dt.record_dispatch("rmsnorm_quant_q8_1", DispatchCategory::Utility, wgs, wgs);
            }
            self.cmd_barrier_compute_only(cmd);
        }

        stamp(12); // 12..13: ffn_gate_up_swiglu
        {
            let (gu_wg_ptr, gu_wu_ptr, gu_mode_flags, gu_split_g128, gu_split_i8row, gu_valid_panel) =
                if let Some(ref twin) = plan.gate_up_twin {
                    let p = layer_vram_bda + twin.rel_offset_in_layer;
                    let is_g128 = twin.kind == GpuWeightKind::GpuTcI8Group128;
                    (p, p, if is_g128 { 64u32 | 128u32 } else { 0u32 }, is_g128, false, is_g128)
                } else {
                    let mut fl = 0u32;
                    if plan.gate.kind == GpuWeightKind::Blockq8 {
                        fl |= 1u32;
                    }
                    if plan.up.kind == GpuWeightKind::Blockq8 {
                        fl |= 2u32;
                    }
                    let split_g128 = plan.gate.kind == GpuWeightKind::GpuTcI8Group128
                        && plan.up.kind == GpuWeightKind::GpuTcI8Group128;
                    if split_g128 {
                        fl |= 64u32;
                    }
                    let split_i8row = plan.gate.kind == GpuWeightKind::GpuTcI8Row
                        && plan.up.kind == GpuWeightKind::GpuTcI8Row;
                    let split_v01 = matches!(
                        plan.gate.kind,
                        GpuWeightKind::Rowq8 | GpuWeightKind::Blockq8
                    ) && matches!(
                        plan.up.kind,
                        GpuWeightKind::Rowq8 | GpuWeightKind::Blockq8
                    );
                    (
                        layer_vram_bda + plan.gate.rel_offset_in_layer,
                        layer_vram_bda + plan.up.rel_offset_in_layer,
                        fl,
                        split_g128,
                        split_i8row,
                        split_g128 || split_v01,
                    )
                };
            let gu_k_ok = if gu_split_g128 {
                self.d_model % 128 == 0 && self.d_ffn % 16 == 0
            } else {
                self.d_model % 32 == 0 && self.d_ffn % 4 == 0
            };
            let can_fuse_gate_up_imma = can_imma_active
                && (gu_split_g128 || gu_split_i8row)
                && gu_k_ok
                && self.d_ffn % 16 == 0
                && self.d_model % 32 == 0;
            let can_fuse_gate_up_coopmat = !can_fuse_gate_up_imma
                && can_coopmat_active
                && gu_valid_panel
                && gu_k_ok;
            let down_path = select_mat_path(&plan.down, can_imma_active, can_coopmat_active);
            let down_uses_imma = down_path == VulkanMatPath::Imma;
            let down_uses_coopmat = down_path == VulkanMatPath::F16;
            let can_fuse_gate_up_swiglu = gu_valid_panel
                && gu_k_ok
                && (self.d_ffn % 32 == 0 || (gu_split_g128 && self.d_ffn % 16 == 0))
                && self.ctx.device_info.subgroup_size == 32;
            let (dffn_norm_i8_bit, dffn_imma_gemm_flags, _, _) =
                Self::imma_act_flags_for_k(self.d_ffn, imma_per_row);
            let gu_out_g32 = self.d_ffn % 128 != 0;

            let mut used_fused_gu_imma_i8 = false;
            let mut used_fused_gu_coopmat_f16 = false;
            let mut used_fused_gu_dp4a = false;
            let mut used_wdown_fwht_post = false;
            let dispatch_wdown_fwht_post = |cmd: VkCommandBuffer, dt_opt: &mut Option<&mut GpuDispatchTelemetry>| {
                if down_uses_imma {
                    self.cmd_quant_to_i8(
                        cmd,
                        sc.gate_bda,
                        sc.norm_q8_bda,
                        m_active_u32,
                        self.d_ffn as u32,
                        dffn_norm_i8_bit | 4096u32,
                        false,
                        dt_opt,
                    );
                } else {
                    let q_flags = 16u32
                        | 4096u32
                        | if down_uses_coopmat {
                            32u32
                        } else if plan.down.kind.needs_q8_1_act() {
                            2u32
                        } else {
                            4u32
                        };
                    let q_pc = RmsNormQuantPc {
                        x_ptr: sc.gate_bda,
                        res_ptr: 0,
                        gamma_ptr: 0,
                        out_f32_ptr: if (q_flags & 4u32) != 0 { sc.up_bda } else { 0 },
                        out_q8_ptr: if (q_flags & 2u32) != 0 { sc.norm_q8_bda } else { 0 },
                        out_f16_ptr: if (q_flags & 32u32) != 0 { sc.up_bda } else { 0 },
                        m: m_active_u32,
                        k: self.d_ffn as u32,
                        eps: self.eps,
                        flags: q_flags,
                    };
                    (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.rmsnorm_quant_q8_1);
                    (fns.cmd_push_constants)(
                        cmd,
                        pipes.layout,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        std::mem::size_of::<RmsNormQuantPc>() as u32,
                        (&q_pc as *const RmsNormQuantPc) as *const _,
                    );
                    (fns.cmd_dispatch)(cmd, m_active_u32, 1, 1);
                    if let Some(ref mut dt) = *dt_opt {
                        let wgs = u64::from(m_active_u32);
                        dt.record_dispatch("rmsnorm_quant_q8_1", DispatchCategory::Utility, wgs, wgs);
                    }
                    self.cmd_barrier_compute_only(cmd);
                }
            };

            if can_fuse_gate_up_imma {
                let mut gu_flags = gu_mode_flags | dmodel_imma_gu_flags;
                if self.fwht_wdown {
                    gu_flags |= 4096u32;
                }
                if down_uses_imma {
                    gu_flags |= 4u32; // write dynamic symmetric i8 directly into sc.up_bda
                    if gu_out_g32 {
                        gu_flags |= 2048u32; // out_g32
                    }
                    used_fused_gu_imma_i8 = true;
                } else {
                    gu_flags |= 8u32; // write_f32 -> sc.gate_bda (with fwht_128 if active)
                }
                if self.ffn_glu_tanh {
                    gu_flags |= 16u32;
                }
                let use_m32 = m_active <= 32;
                let (pipe_name, bm, bn) = if use_m32 {
                    ("gemm_gate_up_swiglu_i8_imma_m32", 32u32, 128u32)
                } else {
                    ("gemm_gate_up_swiglu_i8_imma_m64", 64u32, 128u32)
                };
                if use_clk {
                    let cp = clk_pipes.unwrap();
                    let pipe = if use_m32 {
                        cp.gemm_gate_up_swiglu_i8_imma_m32
                    } else {
                        cp.gemm_gate_up_swiglu_i8_imma_m64
                    };
                    let gu_pc = GateUpSwigluGemmClkPc {
                        wg_ptr: gu_wg_ptr,
                        wu_ptr: gu_wu_ptr,
                        x_q8_ptr: sc.norm_f16_bda,
                        out_f32_ptr: sc.gate_bda,
                        out_q8_ptr: sc.up_bda,
                        m: m_active_u32,
                        n: self.d_ffn as u32,
                        k: self.d_model as u32,
                        flags: gu_flags,
                        clock_prof_ptr: clock_prof_bda + 80,
                    };
                    (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                    (fns.cmd_push_constants)(
                        cmd,
                        pipes.layout,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        std::mem::size_of::<GateUpSwigluGemmClkPc>() as u32,
                        (&gu_pc as *const GateUpSwigluGemmClkPc) as *const _,
                    );
                } else {
                    let pipe = if use_m32 {
                        pipes.gemm_gate_up_swiglu_i8_imma_m32
                    } else {
                        pipes.gemm_gate_up_swiglu_i8_imma_m64
                    };
                    let gu_pc = GateUpSwigluGemmPc {
                        wg_ptr: gu_wg_ptr,
                        wu_ptr: gu_wu_ptr,
                        x_q8_ptr: sc.norm_f16_bda,
                        out_f32_ptr: sc.gate_bda,
                        out_q8_ptr: sc.up_bda,
                        m: m_active_u32,
                        n: self.d_ffn as u32,
                        k: self.d_model as u32,
                        flags: gu_flags,
                    };
                    (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                    (fns.cmd_push_constants)(
                        cmd,
                        pipes.layout,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        std::mem::size_of::<GateUpSwigluGemmPc>() as u32,
                        (&gu_pc as *const GateUpSwigluGemmPc) as *const _,
                    );
                }
                let gx = (self.d_ffn as u32).div_ceil(bn);
                let gy = m_active_u32.div_ceil(bm);
                (fns.cmd_dispatch)(cmd, gx, gy, 1);
                if let Some(ref mut dt) = dispatch_tel {
                    let wgs = u64::from(gx) * u64::from(gy);
                    dt.record_dispatch(pipe_name, DispatchCategory::CoopMat, wgs, wgs);
                }
                self.cmd_barrier_compute_only(cmd);

                stamp(13); // 13..14: ffn_mid_quant (0 when write_i8 fused into IMMA kernel)
                if !down_uses_imma && !down_uses_coopmat && plan.down.kind.needs_q8_1_act() {
                    let q_pc = RmsNormQuantPc {
                        x_ptr: sc.gate_bda,
                        res_ptr: 0,
                        gamma_ptr: 0,
                        out_f32_ptr: 0,
                        out_q8_ptr: sc.norm_q8_bda,
                        out_f16_ptr: 0,
                        m: m_active_u32,
                        k: self.d_ffn as u32,
                        eps: self.eps,
                        flags: 2u32 | 16u32,
                    };
                    (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.rmsnorm_quant_q8_1);
                    (fns.cmd_push_constants)(
                        cmd,
                        pipes.layout,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        std::mem::size_of::<RmsNormQuantPc>() as u32,
                        (&q_pc as *const RmsNormQuantPc) as *const _,
                    );
                    (fns.cmd_dispatch)(cmd, m_active_u32, 1, 1);
                    if let Some(ref mut dt) = dispatch_tel {
                        let wgs = u64::from(m_active_u32);
                        dt.record_dispatch("rmsnorm_quant_q8_1", DispatchCategory::Utility, wgs, wgs);
                    }
                    self.cmd_barrier_compute_only(cmd);
                }
            } else if can_fuse_gate_up_coopmat {
                let mut gu_flags = 32u32 | gu_mode_flags; // x_is_f16 + encoding flags
                if down_uses_coopmat && !self.fwht_wdown {
                    gu_flags |= 4u32; // write_f16 -> out_q8_ptr (sc.up_bda)
                    used_fused_gu_coopmat_f16 = true;
                } else {
                    gu_flags |= 8u32; // write_f32 -> sc.gate_bda
                }
                if self.ffn_glu_tanh {
                    gu_flags |= 16u32;
                }
                let use_m32 = m_active <= 32;
                let (pipe_name, bm, bn) = if use_m32 {
                    ("gemm_gate_up_swiglu_coopmat_m32", 32u32, 32u32)
                } else {
                    ("gemm_gate_up_swiglu_coopmat_m64", 64u32, 64u32)
                };
                if use_clk {
                    let cp = clk_pipes.unwrap();
                    let pipe = if use_m32 {
                        cp.gemm_gate_up_swiglu_coopmat_m32
                    } else {
                        cp.gemm_gate_up_swiglu_coopmat_m64
                    };
                    let gu_pc = GateUpSwigluGemmClkPc {
                        wg_ptr: gu_wg_ptr,
                        wu_ptr: gu_wu_ptr,
                        x_q8_ptr: sc.norm_f16_bda,
                        out_f32_ptr: sc.gate_bda,
                        out_q8_ptr: sc.up_bda,
                        m: m_active_u32,
                        n: self.d_ffn as u32,
                        k: self.d_model as u32,
                        flags: gu_flags,
                        clock_prof_ptr: clock_prof_bda + 80,
                    };
                    (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                    (fns.cmd_push_constants)(
                        cmd,
                        pipes.layout,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        std::mem::size_of::<GateUpSwigluGemmClkPc>() as u32,
                        (&gu_pc as *const GateUpSwigluGemmClkPc) as *const _,
                    );
                } else {
                    let pipe = if use_m32 {
                        pipes.gemm_gate_up_swiglu_coopmat_m32
                    } else {
                        pipes.gemm_gate_up_swiglu_coopmat_m64
                    };
                    let gu_pc = GateUpSwigluGemmPc {
                        wg_ptr: gu_wg_ptr,
                        wu_ptr: gu_wu_ptr,
                        x_q8_ptr: sc.norm_f16_bda,
                        out_f32_ptr: sc.gate_bda,
                        out_q8_ptr: sc.up_bda,
                        m: m_active_u32,
                        n: self.d_ffn as u32,
                        k: self.d_model as u32,
                        flags: gu_flags,
                    };
                    (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                    (fns.cmd_push_constants)(
                        cmd,
                        pipes.layout,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        std::mem::size_of::<GateUpSwigluGemmPc>() as u32,
                        (&gu_pc as *const GateUpSwigluGemmPc) as *const _,
                    );
                }
                let gx = (self.d_ffn as u32).div_ceil(bn);
                let gy = m_active_u32.div_ceil(bm);
                (fns.cmd_dispatch)(cmd, gx, gy, 1);
                if let Some(ref mut dt) = dispatch_tel {
                    let wgs = u64::from(gx) * u64::from(gy);
                    dt.record_dispatch(pipe_name, DispatchCategory::CoopMat, wgs, wgs);
                }
                self.cmd_barrier_compute_only(cmd);

                stamp(13); // 13..14: ffn_mid_quant
                if self.fwht_wdown {
                    used_wdown_fwht_post = true;
                    dispatch_wdown_fwht_post(cmd, &mut dispatch_tel);
                } else if down_uses_imma {
                    self.cmd_quant_to_i8(
                        cmd,
                        sc.gate_bda,
                        sc.norm_q8_bda,
                        m_active_u32,
                        self.d_ffn as u32,
                        dffn_norm_i8_bit,
                        false,
                        &mut dispatch_tel,
                    );
                } else if !down_uses_coopmat && plan.down.kind.needs_q8_1_act() {
                    let q_pc = RmsNormQuantPc {
                        x_ptr: sc.gate_bda,
                        res_ptr: 0,
                        gamma_ptr: 0,
                        out_f32_ptr: 0,
                        out_q8_ptr: sc.norm_q8_bda,
                        out_f16_ptr: 0,
                        m: m_active_u32,
                        k: self.d_ffn as u32,
                        eps: self.eps,
                        flags: 2u32 | 16u32,
                    };
                    (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.rmsnorm_quant_q8_1);
                    (fns.cmd_push_constants)(
                        cmd,
                        pipes.layout,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        std::mem::size_of::<RmsNormQuantPc>() as u32,
                        (&q_pc as *const RmsNormQuantPc) as *const _,
                    );
                    (fns.cmd_dispatch)(cmd, m_active_u32, 1, 1);
                    if let Some(ref mut dt) = dispatch_tel {
                        let wgs = u64::from(m_active_u32);
                        dt.record_dispatch("rmsnorm_quant_q8_1", DispatchCategory::Utility, wgs, wgs);
                    }
                    self.cmd_barrier_compute_only(cmd);
                }
            } else if can_fuse_gate_up_swiglu {
                let mut gu_flags = gu_mode_flags;
                if !self.fwht_wdown && plan.needs_q8_ffn_act && !down_uses_coopmat && !down_uses_imma {
                    gu_flags |= 4u32;
                    used_fused_gu_dp4a = true;
                }
                if self.fwht_wdown || plan.needs_f32_ffn_act || down_uses_coopmat || down_uses_imma || (gu_flags & 4u32) == 0 {
                    gu_flags |= 8u32;
                }
                if self.ffn_glu_tanh {
                    gu_flags |= 16u32;
                }
                let gu_pc = GateUpSwigluGemmPc {
                    wg_ptr: gu_wg_ptr,
                    wu_ptr: gu_wu_ptr,
                    x_q8_ptr: sc.norm_q8_bda,
                    out_f32_ptr: sc.gate_bda,
                    out_q8_ptr: sc.up_bda,
                    m: m_active_u32,
                    n: self.d_ffn as u32,
                    k: self.d_model as u32,
                    flags: gu_flags,
                };
                if m_active <= 4 {
                    (fns.cmd_bind_pipeline)(
                        cmd,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        pipes.gemv_gate_up_swiglu_dp4a,
                    );
                    (fns.cmd_push_constants)(
                        cmd,
                        pipes.layout,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        std::mem::size_of::<GateUpSwigluGemmPc>() as u32,
                        (&gu_pc as *const GateUpSwigluGemmPc) as *const _,
                    );
                    let gx = (self.d_ffn as u32).div_ceil(32);
                    (fns.cmd_dispatch)(cmd, gx, 1, 1);
                    if let Some(ref mut dt) = dispatch_tel {
                        let wgs = u64::from(gx);
                        dt.record_dispatch("gemv_gate_up_swiglu_dp4a", DispatchCategory::Dp4a, wgs, wgs);
                    }
                } else {
                    (fns.cmd_bind_pipeline)(
                        cmd,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        pipes.gemm_gate_up_swiglu_dp4a,
                    );
                    (fns.cmd_push_constants)(
                        cmd,
                        pipes.layout,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        std::mem::size_of::<GateUpSwigluGemmPc>() as u32,
                        (&gu_pc as *const GateUpSwigluGemmPc) as *const _,
                    );
                    let gx = (self.d_ffn as u32).div_ceil(32);
                    let gy = m_active_u32.div_ceil(32);
                    (fns.cmd_dispatch)(cmd, gx, gy, 1);
                    if let Some(ref mut dt) = dispatch_tel {
                        let wgs = u64::from(gx) * u64::from(gy);
                        dt.record_dispatch("gemm_gate_up_swiglu_dp4a", DispatchCategory::Dp4a, wgs, wgs);
                    }
                }
                self.cmd_barrier_compute_only(cmd);
                stamp(13); // 13..14: ffn_mid_quant (0 when fused into DP4A kernel)
                if self.fwht_wdown {
                    used_wdown_fwht_post = true;
                    dispatch_wdown_fwht_post(cmd, &mut dispatch_tel);
                } else if down_uses_imma {
                    self.cmd_quant_to_i8(
                        cmd,
                        sc.gate_bda,
                        sc.norm_q8_bda,
                        m_active_u32,
                        self.d_ffn as u32,
                        dffn_norm_i8_bit,
                        false,
                        &mut dispatch_tel,
                    );
                }
            } else {
                let gu_f16 = if ffn_uses_coopmat && !ffn_imma {
                    sc.norm_f16_bda
                } else {
                    0
                };
                let gu_i8 = if ffn_imma { sc.norm_f16_bda } else { 0 };
                self.cmd_dispatch_matmul(
                    cmd,
                    layer_vram_bda,
                    &plan.gate,
                    m_active,
                    sc.norm_f32_bda,
                    gu_f16,
                    sc.norm_q8_bda,
                    gu_i8,
                    dmodel_imma_gemm_flags,
                    0,
                    sc.gate_bda,
                    false,
                    clk_pipes,
                    clock_prof_bda,
                    dispatch_tel.as_deref_mut(),
                );
                self.cmd_dispatch_matmul(
                    cmd,
                    layer_vram_bda,
                    &plan.up,
                    m_active,
                    sc.norm_f32_bda,
                    gu_f16,
                    sc.norm_q8_bda,
                    gu_i8,
                    dmodel_imma_gemm_flags,
                    0,
                    sc.up_bda,
                    false,
                    clk_pipes,
                    clock_prof_bda,
                    dispatch_tel.as_deref_mut(),
                );
                self.cmd_barrier_compute_only(cmd);

                stamp(13); // 13..14: ffn_mid_quant (unfused gate_up_swiglu_fused act + quant)
                let mut act_flags = 0u32;
                if !self.fwht_wdown && plan.needs_q8_ffn_act && !down_uses_coopmat && !down_uses_imma {
                    act_flags |= 1u32;
                }
                if self.fwht_wdown || plan.needs_f32_ffn_act || down_uses_coopmat || down_uses_imma || act_flags == 0 {
                    act_flags |= 2u32;
                }
                if self.ffn_glu_tanh {
                    act_flags |= 4u32;
                }
                let act_pc = GateUpSwigluPc {
                    gate_ptr: sc.gate_bda,
                    up_ptr: sc.up_bda,
                    out_f32_ptr: sc.gate_bda,
                    out_q8_ptr: sc.norm_q8_bda,
                    m: m_active_u32,
                    d_ffn: self.d_ffn as u32,
                    flags: act_flags,
                    _pad: 0,
                };
                (fns.cmd_bind_pipeline)(
                    cmd,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipes.gate_up_swiglu_fused,
                );
                (fns.cmd_push_constants)(
                    cmd,
                    pipes.layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    std::mem::size_of::<GateUpSwigluPc>() as u32,
                    (&act_pc as *const GateUpSwigluPc) as *const _,
                );
                let grid_y = if (act_flags & 1u32) != 0 && self.ctx.device_info.subgroup_size == 32 {
                    ((self.d_ffn / 32) as u32).div_ceil(8).max(1)
                } else {
                    (self.d_ffn as u32).div_ceil(256).max(1)
                };
                (fns.cmd_dispatch)(cmd, m_active_u32, grid_y, 1);
                if let Some(ref mut dt) = dispatch_tel {
                    let wgs = u64::from(m_active_u32) * u64::from(grid_y);
                    dt.record_dispatch("gate_up_swiglu_fused", DispatchCategory::Fallback, wgs, wgs);
                }
                self.cmd_barrier_compute_only(cmd);
                if self.fwht_wdown {
                    used_wdown_fwht_post = true;
                    dispatch_wdown_fwht_post(cmd, &mut dispatch_tel);
                } else if down_uses_imma {
                    self.cmd_quant_to_i8(
                        cmd,
                        sc.gate_bda,
                        sc.norm_q8_bda,
                        m_active_u32,
                        self.d_ffn as u32,
                        dffn_norm_i8_bit,
                        false,
                        &mut dispatch_tel,
                    );
                }
            }

            stamp(14); // 14..15: ffn_down_gemm
            let has_ffn_post = nb.ffn_post_norm != 0;
            let down_out = if has_ffn_post { sc.norm_f32_bda } else { x_active_bda };
            let down_x_q8 = if used_fused_gu_dp4a {
                sc.up_bda
            } else {
                sc.norm_q8_bda
            };
            let down_x_f16 = if used_fused_gu_coopmat_f16 || (used_wdown_fwht_post && down_uses_coopmat) {
                sc.up_bda
            } else {
                0
            };
            let down_x_f32 = if used_wdown_fwht_post && !down_uses_imma && !down_uses_coopmat && !plan.down.kind.needs_q8_1_act() {
                sc.up_bda
            } else {
                sc.gate_bda
            };
            let (down_x_i8, down_i8_act_flags) = if used_fused_gu_imma_i8 {
                (sc.up_bda, if gu_out_g32 { 128u32 } else { 64u32 })
            } else if down_uses_imma {
                (sc.norm_q8_bda, dffn_imma_gemm_flags)
            } else {
                (0u64, 0u32)
            };
            self.cmd_dispatch_matmul(
                cmd,
                layer_vram_bda,
                &plan.down,
                m_active,
                down_x_f32,
                down_x_f16,
                down_x_q8,
                down_x_i8,
                down_i8_act_flags,
                0,
                down_out,
                !has_ffn_post,
                clk_pipes,
                clock_prof_bda,
                dispatch_tel.as_deref_mut(),
            );
            self.cmd_barrier_compute_only(cmd);

            stamp(15); // 15..16: ffn_post_norm
            if has_ffn_post {
                let p_pc = RmsNormQuantPc {
                    x_ptr: sc.norm_f32_bda,
                    res_ptr: 0,
                    gamma_ptr: nb.ffn_post_norm,
                    out_f32_ptr: sc.norm_f32_bda,
                    out_q8_ptr: 0,
                    out_f16_ptr: 0,
                    m: m_active_u32,
                    k: self.d_model as u32,
                    eps: self.eps,
                    flags: 4u32,
                };
                (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.rmsnorm_quant_q8_1);
                (fns.cmd_push_constants)(
                    cmd,
                    pipes.layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    std::mem::size_of::<RmsNormQuantPc>() as u32,
                    (&p_pc as *const RmsNormQuantPc) as *const _,
                );
                (fns.cmd_dispatch)(cmd, m_active_u32, 1, 1);
                if let Some(ref mut dt) = dispatch_tel {
                    let wgs = u64::from(m_active_u32);
                    dt.record_dispatch("rmsnorm_quant_q8_1", DispatchCategory::Utility, wgs, wgs);
                }
                self.cmd_barrier_compute_only(cmd);

                stamp(16); // 16..17: ffn_residual_add
                let add_pc = RmsNormQuantPc {
                    x_ptr: x_active_bda,
                    res_ptr: sc.norm_f32_bda,
                    gamma_ptr: 0,
                    out_f32_ptr: 0,
                    out_q8_ptr: 0,
                    out_f16_ptr: 0,
                    m: m_active_u32,
                    k: self.d_model as u32,
                    eps: self.eps,
                    flags: 8u32, // only_residual_add
                };
                (fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.rmsnorm_quant_q8_1);
                (fns.cmd_push_constants)(
                    cmd,
                    pipes.layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    std::mem::size_of::<RmsNormQuantPc>() as u32,
                    (&add_pc as *const RmsNormQuantPc) as *const _,
                );
                (fns.cmd_dispatch)(cmd, m_active_u32, 1, 1);
                if let Some(ref mut dt) = dispatch_tel {
                    let wgs = u64::from(m_active_u32);
                    dt.record_dispatch("rmsnorm_quant_q8_1", DispatchCategory::Utility, wgs, wgs);
                }
                self.cmd_barrier_compute_only(cmd);
            } else {
                stamp(16); // 16..17: ffn_residual_add (0 when fused into ffn_down_gemm)
            }
        }
        stamp(17); // 17..18: evict
        stamp(18); // 18: layer-end marker
        }
    }

}
