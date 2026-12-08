// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Vulkan full-pass execution, timeline-semaphore streaming, and public embedding/rerank entrypoints.

use std::ptr;

use crate::attention::{
    transpose_head_major_to_token_major, transpose_token_major_to_head_major, AttentionMask,
};
use crate::cache::PinnedPrefixKvCache;
use crate::embedding::MultiResEmbedding;
use crate::engine::FlopCounter;
use crate::error::GeruError;
use crate::gguf::PoolingType;
use crate::memory::MemoryMappedModel;
use crate::quant::{f16_to_f32, f32_to_f16};
use crate::requant::RequantCache;
use crate::rerank::{extract_document_attributions, RerankResult, RerankerScorer};
use crate::scratchpad::VocabEmbedder;
use crate::telemetry::LayerCycleProfile;
use crate::tokenizer::GgufTokenizer;
use crate::types::TensorDesc;

use super::memory::{align_up_u64, GpuBuffer};
use super::pipelines::{ClockComputePipelines, PoolNormL2Pc};
use super::profiler;
use super::profiler::{
    DispatchCategory, GpuClockBreakdown, GpuDispatchTelemetry, GpuQueryProfiler,
    PASS_BOUNDARY_QUERIES, QUERIES_PER_LAYER,
};
use super::vk_prepare_stream_layer_staging;
use super::vk_sys::*;
use super::vulkan_backend::VulkanGpuEngine;

impl VulkanGpuEngine {
    pub(super) fn execute_transformer_pass(
        &mut self,
        mmap: &MemoryMappedModel,
        layers_meta: &[crate::gguf::LayerBlock],
        requant_cache: Option<&RequantCache>,
        seq_len: usize,
        kv_len: usize,
        kv_stride: usize,
        kv_write_offset: usize,
        pos_offset: usize,
        mask_type: u32,
        q_pos_opt: Option<&[u32]>,
        kv_blocked_opt: Option<&[u32]>,
        doc_span_opt: Option<&[u32]>,
        pool_indices_opt: Option<&[u32]>,
        pool_num_items: usize,
        pool_type_override: Option<PoolingType>,
        do_l2_norm: bool,
        capture_rerank_weights: bool,
        n1_target_opt: Option<usize>,
        prefix_cache_capture: Option<&mut PinnedPrefixKvCache>,
        prefix_cache_inject: Option<&PinnedPrefixKvCache>,
        mut profile_out: Option<&mut Vec<LayerCycleProfile>>,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), GeruError> {
        let _env_guard = crate::geru_env::PassEnvGuard::enter();
        let ctx_arc = self.ctx.clone();
        let dev = ctx_arc.device;
        let fns = &ctx_arc.fns;
        let cmd = self.compute_cmd;
        if self.mrl_dim == Some(0) {
            return Err(GeruError::InvalidConfig(
                "mrl_dim must be non-zero (got Some(0))".to_string(),
            ));
        }
        let d_mrl = self.mrl_dim.unwrap_or(self.d_model).min(self.d_model);
        let eff_pool = pool_type_override.unwrap_or(self.pooling_type);
        let pool_code = match eff_pool {
            PoolingType::LastToken => 0u32,
            PoolingType::Cls => 1u32,
            PoolingType::Mean => 2u32,
            PoolingType::None => 3u32,
        };
        if profile_out.is_some() && self.profiler.is_none() {
            // SAFETY: `dev` and `fns` are valid handles owned by `self.ctx`.
            unsafe {
                if let Ok(p) = GpuQueryProfiler::new_with_valid_bits(
                    dev,
                    fns,
                    self.num_layers,
                    self.ctx.timestamp_period_ns,
                    self.ctx.timestamp_valid_bits,
                ) {
                    self.profiler = Some(p);
                    self.vram_peak_dirty = true;
                }
            }
        }
        let stamp_queries = profile_out.is_some() && self.profiler.is_some();
        let boundary_base = (self.num_layers as u32) * QUERIES_PER_LAYER;
        let mut dispatch_tel = profile_out.is_some().then(GpuDispatchTelemetry::default);

        let want_shader_clock =
            profile_out.is_some() && (self.force_shader_clock || crate::geru_env::gpu_shader_clock());
        let mut shader_clock_note: Option<String> = None;
        let clk_pipes: Option<&ClockComputePipelines> = if want_shader_clock {
            match ctx_arc.clock_pipelines() {
                Ok(cp) => {
                    if self.clock_prof_buf.is_none() {
                        // SAFETY: `dev`, `fns`, and `self.ctx.mem_props` belong to `self.ctx`.
                        match unsafe {
                            GpuBuffer::allocate(
                                dev,
                                fns,
                                &self.ctx.mem_props,
                                256,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                                    | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                                    | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                0,
                                &[self.ctx.compute_qf],
                                true,
                                false,
                            )
                        } {
                            Ok(b) => {
                                self.clock_prof_buf = Some(b);
                                self.sync_accounted_vram();
                                self.vram_peak_dirty = true;
                            }
                            Err(e) => shader_clock_note = Some(e),
                        }
                    }
                    if self.clock_prof_buf.is_some() {
                        shader_clock_note = Some(
                            "VK_KHR_shader_clock (clockARB Subgroup scope, warp 0 lane 0 -> shaderBufferInt64Atomics)".to_string(),
                        );
                        Some(cp)
                    } else {
                        None
                    }
                }
                Err(e) => {
                    shader_clock_note = Some(e);
                    None
                }
            }
        } else {
            None
        };
        let clock_prof_bda = if clk_pipes.is_some() {
            self.clock_prof_buf.as_ref().map(|b| b.device_address).unwrap_or(0)
        } else {
            0
        };
        let x_bf16_bytes = seq_len * self.d_model * 2;

        // SAFETY: `io_buf` and `input_bar1_buf` are persistently host-mapped for the byte spans written below, and Vulkan handles belong to `self.ctx`.
        unsafe {
            // 1. Stage compact BF16 input embeddings directly into BAR1 (or `io_buf` BDA fallback)
            //    plus auxiliary index tables into `io_buf` (skipping redundant `x` `vkCmdCopyBuffer`).
            let mut io_cursor = 0usize;
            let mut f32_input_copy: Option<(u64, u64)> = None;
            let input_bf16_bda = if self.num_layers == 0 {
                let n_elems = seq_len * self.d_model;
                let off = io_cursor as u64;
                let dst = self.io_buf.mapped_ptr.add(io_cursor) as *mut f32;
                for (i, &h) in self.host_inputs_bf16[..n_elems].iter().enumerate() {
                    *dst.add(i) = f32::from_bits((h as u32) << 16);
                }
                let n_bytes = (n_elems * 4) as u64;
                io_cursor = align_up_u64((io_cursor as u64) + n_bytes, 256) as usize;
                f32_input_copy = Some((off, n_bytes));
                0u64
            } else if let Some(ref bar1) = self.input_bar1_buf {
                if (x_bf16_bytes as u64) <= bar1.size {
                    ptr::copy_nonoverlapping(
                        self.host_inputs_bf16.as_ptr() as *const u8,
                        bar1.mapped_ptr,
                        x_bf16_bytes,
                    );
                    bar1.device_address
                } else {
                    ptr::copy_nonoverlapping(
                        self.host_inputs_bf16.as_ptr() as *const u8,
                        self.io_buf.mapped_ptr.add(io_cursor),
                        x_bf16_bytes,
                    );
                    let io_x_off = io_cursor as u64;
                    io_cursor = align_up_u64((io_cursor + x_bf16_bytes) as u64, 256) as usize;
                    self.io_buf.device_address + io_x_off
                }
            } else {
                ptr::copy_nonoverlapping(
                    self.host_inputs_bf16.as_ptr() as *const u8,
                    self.io_buf.mapped_ptr.add(io_cursor),
                    x_bf16_bytes,
                );
                let io_x_off = io_cursor as u64;
                io_cursor = align_up_u64((io_cursor + x_bf16_bytes) as u64, 256) as usize;
                self.io_buf.device_address + io_x_off
            };

            let io_cap = self.io_buf.size as usize;
            let stage_u32_slice = |cursor: &mut usize, vals: &[u32]| -> Result<u64, GeruError> {
                let off = *cursor;
                let n_bytes = vals
                    .len()
                    .checked_mul(4)
                    .ok_or_else(|| GeruError::Custom("Vulkan staging u32 slice size overflow".to_string()))?;
                let next = off
                    .checked_add(n_bytes)
                    .and_then(|v| usize::try_from(align_up_u64(v as u64, 256)).ok())
                    .ok_or_else(|| GeruError::Custom("Vulkan staging u32 cursor overflow".to_string()))?;
                if off.checked_add(n_bytes).is_none_or(|end| end > io_cap) {
                    return Err(GeruError::Custom(format!(
                        "Vulkan staging io_buf overflow: off={} len={} cap={}",
                        off, n_bytes, io_cap
                    )));
                }
                ptr::copy_nonoverlapping(
                    vals.as_ptr() as *const u8,
                    self.io_buf.mapped_ptr.add(off),
                    n_bytes,
                );
                *cursor = next;
                Ok(off as u64)
            };

            let q_pos_copy = q_pos_opt
                .map(|s| Ok::<_, GeruError>((stage_u32_slice(&mut io_cursor, s)?, s.len() * 4)))
                .transpose()?;
            let kv_blk_copy = kv_blocked_opt
                .map(|s| Ok::<_, GeruError>((stage_u32_slice(&mut io_cursor, s)?, s.len() * 4)))
                .transpose()?;
            let doc_sp_copy = doc_span_opt
                .map(|s| Ok::<_, GeruError>((stage_u32_slice(&mut io_cursor, s)?, s.len() * 4)))
                .transpose()?;
            let pool_idx_copy = pool_indices_opt
                .map(|s| Ok::<_, GeruError>((stage_u32_slice(&mut io_cursor, s)?, s.len() * 4)))
                .transpose()?;
            let io_clk_off = if clock_prof_bda != 0 {
                let off = io_cursor as u64;
                ptr::write_bytes(self.io_buf.mapped_ptr.add(io_cursor), 0, 160);
                io_cursor = align_up_u64((io_cursor + 256) as u64, 256) as usize;
                off
            } else {
                0
            };
            let out_bytes = pool_num_items * d_mrl * 4;
            let io_out_off = io_cursor as u64;
            io_cursor = align_up_u64((io_cursor + out_bytes) as u64, 256) as usize;
            let weights_bytes = if capture_rerank_weights {
                self.n_heads * kv_len * 4
            } else {
                0
            };
            let io_weights_off = io_cursor as u64;

            let q_pos_bda = if q_pos_copy.is_some() {
                self.scratch.aux_q_pos_bda
            } else {
                0
            };
            let kv_blocked_bda = if kv_blk_copy.is_some() {
                self.scratch.aux_kv_blocked_bda
            } else {
                0
            };
            let doc_span_bda = if doc_sp_copy.is_some() {
                self.scratch.aux_doc_span_bda
            } else {
                0
            };
            let pool_idx_bda = if pool_idx_copy.is_some() {
                self.scratch.aux_pool_indices_bda
            } else {
                0
            };

            let upload_inputs = |this: &Self, c: VkCommandBuffer| {
                if stamp_queries {
                    if let Some(ref prof) = this.profiler {
                        prof.cmd_reset(c, fns, boundary_base + PASS_BOUNDARY_QUERIES);
                        prof.cmd_stamp(c, fns, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, boundary_base);
                    }
                }
                let mut reg;
                if let Some((soff, slen)) = q_pos_copy {
                    if slen > 0 {
                        reg = VkBufferCopy {
                            srcOffset: soff,
                            dstOffset: this.scratch.aux_q_pos_off,
                            size: slen as u64,
                        };
                        (fns.cmd_copy_buffer)(c, this.io_buf.buffer, this.scratch_buf.buffer, 1, &reg);
                    }
                }
                if let Some((soff, slen)) = kv_blk_copy {
                    if slen > 0 {
                        reg = VkBufferCopy {
                            srcOffset: soff,
                            dstOffset: this.scratch.aux_kv_blocked_off,
                            size: slen as u64,
                        };
                        (fns.cmd_copy_buffer)(c, this.io_buf.buffer, this.scratch_buf.buffer, 1, &reg);
                    }
                }
                if let Some((soff, slen)) = doc_sp_copy {
                    if slen > 0 {
                        reg = VkBufferCopy {
                            srcOffset: soff,
                            dstOffset: this.scratch.aux_doc_span_off,
                            size: slen as u64,
                        };
                        (fns.cmd_copy_buffer)(c, this.io_buf.buffer, this.scratch_buf.buffer, 1, &reg);
                    }
                }
                if let Some((soff, slen)) = pool_idx_copy {
                    if slen > 0 {
                        reg = VkBufferCopy {
                            srcOffset: soff,
                            dstOffset: this.scratch.aux_pool_indices_off,
                            size: slen as u64,
                        };
                        (fns.cmd_copy_buffer)(c, this.io_buf.buffer, this.scratch_buf.buffer, 1, &reg);
                    }
                }
                if clock_prof_bda != 0 {
                    if let Some(ref clk_buf) = this.clock_prof_buf {
                        reg = VkBufferCopy {
                            srcOffset: io_clk_off,
                            dstOffset: 0,
                            size: 160,
                        };
                        (fns.cmd_copy_buffer)(c, this.io_buf.buffer, clk_buf.buffer, 1, &reg);
                    }
                }
                this.cmd_barrier_transfer_to_compute(c);
                if stamp_queries {
                    if let Some(ref prof) = this.profiler {
                        prof.cmd_stamp(
                            c,
                            fns,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            boundary_base + 1,
                        );
                    }
                }
            };

            let run_pool_and_readback = |this: &Self,
                                         c: VkCommandBuffer,
                                         mut dt_opt: Option<&mut GpuDispatchTelemetry>| {
                let pc = PoolNormL2Pc {
                    x_ptr: this.scratch.x_bda,
                    gamma_ptr: this.meta.output_norm_bda,
                    out_ptr: this.scratch.pooled_bda,
                    pool_indices_ptr: pool_idx_bda,
                    num_items: pool_num_items as u32,
                    seq_len: seq_len as u32,
                    d_model: this.d_model as u32,
                    d_mrl: d_mrl as u32,
                    pooling_type: pool_code,
                    eps: this.eps,
                    flags: (if this.has_output_norm { 1u32 } else { 0u32 })
                        | (if do_l2_norm { 2u32 } else { 0u32 }),
                    _pad: 0,
                };
                (fns.cmd_bind_pipeline)(
                    c,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    this.ctx.pipelines.pool_norm_l2,
                );
                (fns.cmd_push_constants)(
                    c,
                    this.ctx.pipelines.layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    std::mem::size_of::<PoolNormL2Pc>() as u32,
                    (&pc as *const PoolNormL2Pc) as *const _,
                );
                (fns.cmd_dispatch)(c, pool_num_items as u32, 1, 1);
                if let Some(ref mut dt) = dt_opt {
                    let wgs = pool_num_items as u64;
                    dt.record_dispatch("pool_norm_l2", DispatchCategory::Utility, wgs, wgs);
                }

                let mb = VkMemoryBarrier {
                    sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    pNext: ptr::null(),
                    srcAccessMask: VK_ACCESS_SHADER_WRITE_BIT,
                    dstAccessMask: VK_ACCESS_TRANSFER_READ_BIT,
                };
                (fns.cmd_pipeline_barrier)(
                    c,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0,
                    1,
                    &mb,
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                );
                if stamp_queries {
                    if let Some(ref prof) = this.profiler {
                        prof.cmd_stamp(c, fns, VK_PIPELINE_STAGE_TRANSFER_BIT, boundary_base + 2);
                    }
                }
                if out_bytes > 0 {
                    let copy_out = VkBufferCopy {
                        srcOffset: this.scratch.pooled_off,
                        dstOffset: io_out_off,
                        size: out_bytes as u64,
                    };
                    (fns.cmd_copy_buffer)(c, this.scratch_buf.buffer, this.io_buf.buffer, 1, &copy_out);
                }
                if capture_rerank_weights && weights_bytes > 0 {
                    let copy_w = VkBufferCopy {
                        srcOffset: this.scratch.aux_attn_weights_off,
                        dstOffset: io_weights_off,
                        size: weights_bytes as u64,
                    };
                    (fns.cmd_copy_buffer)(
                        c,
                        this.scratch_buf.buffer,
                        this.io_buf.buffer,
                        1,
                        &copy_w,
                    );
                }
                if clock_prof_bda != 0 {
                    if let Some(ref clk_buf) = this.clock_prof_buf {
                        let copy_clk = VkBufferCopy {
                            srcOffset: 0,
                            dstOffset: io_clk_off,
                            size: 160,
                        };
                        (fns.cmd_copy_buffer)(c, clk_buf.buffer, this.io_buf.buffer, 1, &copy_clk);
                    }
                }
                this.cmd_barrier_transfer_to_host(c);
                if stamp_queries {
                    if let Some(ref prof) = this.profiler {
                        prof.cmd_stamp(c, fns, VK_PIPELINE_STAGE_TRANSFER_BIT, boundary_base + 3);
                    }
                }
            };

            let needs_per_layer_io =
                prefix_cache_capture.is_some() || prefix_cache_inject.is_some();

            let pass_res: Result<(), GeruError> = (|| -> Result<(), GeruError> {
            if self.num_layers == 0 || (self.is_resident && !needs_per_layer_io) {
                if self.num_layers == 0 {
                    vk_check((fns.reset_command_buffer)(cmd, 0), "vkResetCommandBuffer")
                        .map_err(GeruError::Custom)?;
                    let bi = VkCommandBufferBeginInfo {
                        sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                        pNext: ptr::null(),
                        flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                        pInheritanceInfo: ptr::null(),
                    };
                    vk_check((fns.begin_command_buffer)(cmd, &bi), "vkBeginCommandBuffer")
                        .map_err(GeruError::Custom)?;
                    upload_inputs(self, cmd);
                    if let Some((f32_off, f32_bytes)) = f32_input_copy {
                        if f32_bytes > 0 {
                            let reg = VkBufferCopy {
                                srcOffset: f32_off,
                                dstOffset: self.scratch.x_bda - self.scratch_buf.device_address,
                                size: f32_bytes,
                            };
                            (fns.cmd_copy_buffer)(
                                cmd,
                                self.io_buf.buffer,
                                self.scratch_buf.buffer,
                                1,
                                &reg,
                            );
                            self.cmd_barrier_transfer_to_compute(cmd);
                        }
                    }
                    run_pool_and_readback(self, cmd, dispatch_tel.as_mut());
                    vk_check((fns.end_command_buffer)(cmd), "vkEndCommandBuffer")
                        .map_err(GeruError::Custom)?;
                    let si = VkSubmitInfo {
                        sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                        pNext: ptr::null(),
                        waitSemaphoreCount: 0,
                        pWaitSemaphores: ptr::null(),
                        pWaitDstStageMask: ptr::null(),
                        commandBufferCount: 1,
                        pCommandBuffers: &cmd,
                        signalSemaphoreCount: 0,
                        pSignalSemaphores: ptr::null(),
                    };
                    vk_check(
                        self.ctx.submit_compute_queue(1, &si, self.compute_fence),
                        "vkQueueSubmit(l0)",
                    )
                    .map_err(GeruError::Custom)?;
                    vk_check(
                        (fns.wait_for_fences)(dev, 1, &self.compute_fence, VK_TRUE, 10_000_000_000),
                        "vkWaitForFences(l0)",
                    )
                    .map_err(GeruError::Custom)?;
                    vk_check((fns.reset_fences)(dev, 1, &self.compute_fence), "vkResetFences(l0)")
                        .map_err(GeruError::Custom)?;
                } else {
                // Keep per-submit compute below Windows WDDM TDR (~2s) using
                // dimension- and sequence-aware FLOP budgeting (4.5 TFLOP/submit),
                // recording all layers + pooling + readback into ONE command buffer & submit
                // for models up to 512t+, while still splitting huge multi-TFLOP passes safely.
                let s_f = seq_len as f64;
                let kvl_f = kv_len as f64;
                let dm_f = self.d_model as f64;
                let df_f = self.d_ffn as f64;
                let qd_f = self.q_dim as f64;
                let kvd_f = self.kv_dim as f64;
                let nh_f = self.n_heads as f64;
                let hd_f = self.head_dim as f64;
                let attn_pairs = if mask_type == 1 {
                    s_f * kvl_f
                } else {
                    let min_s = s_f.min(kvl_f);
                    min_s * (min_s + 1.0) * 0.5 + s_f * (kvl_f - min_s).max(0.0)
                };
                let layer_flops_est = (2.0 * s_f * (qd_f + 2.0 * kvd_f + qd_f) * dm_f
                    + 6.0 * s_f * df_f * dm_f
                    + attn_pairs * (4.0 * hd_f + 3.0) * nh_f)
                    .max(1.0);
                let target_max_submit_flops = 4_500_000_000_000.0f64;
                let max_layers_by_tdr =
                    ((target_max_submit_flops / layer_flops_est).floor() as usize).max(1);
                let chunk_layers = max_layers_by_tdr.min(self.num_layers.max(1));
                let mut l_start = 0usize;
                while l_start < self.num_layers {
                    let l_end = (l_start + chunk_layers).min(self.num_layers);
                    vk_check((fns.reset_command_buffer)(cmd, 0), "vkResetCommandBuffer")
                        .map_err(GeruError::Custom)?;
                    let bi = VkCommandBufferBeginInfo {
                        sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                        pNext: ptr::null(),
                        flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                        pInheritanceInfo: ptr::null(),
                    };
                    vk_check((fns.begin_command_buffer)(cmd, &bi), "vkBeginCommandBuffer")
                        .map_err(GeruError::Custom)?;
                    if l_start == 0 {
                        upload_inputs(self, cmd);
                    }
                    for l_idx in l_start..l_end {
                        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::LayerForward);
                        crate::diagnostics::set_layer(l_idx.min(u16::MAX as usize) as u16);
                        crate::diagnostics::set_op(crate::diagnostics::ExecOp::GpuSubmit);
                        let w_bda = self.layers_buf.device_address
                            + self.layer_plans[l_idx].pinned_vram_offset.unwrap_or(0);
                        let is_final = l_idx + 1 == self.num_layers;
                        let aw_bda = if capture_rerank_weights && is_final {
                            self.scratch.aux_attn_weights_bda
                        } else {
                            0
                        };
                        self.record_layer_forward(
                            cmd,
                            l_idx,
                            w_bda,
                            seq_len,
                            kv_len,
                            kv_stride,
                            kv_write_offset,
                            pos_offset,
                            q_pos_bda,
                            kv_blocked_bda,
                            doc_span_bda,
                            mask_type,
                            aw_bda,
                            if is_final { n1_target_opt } else { None },
                            if l_idx == 0 { input_bf16_bda } else { 0 },
                            stamp_queries,
                            clk_pipes,
                            clock_prof_bda,
                            dispatch_tel.as_mut(),
                        );
                    }
                    if l_end == self.num_layers {
                        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Pool);
                        crate::diagnostics::set_op(crate::diagnostics::ExecOp::Pool);
                        run_pool_and_readback(self, cmd, dispatch_tel.as_mut());
                    }
                    vk_check((fns.end_command_buffer)(cmd), "vkEndCommandBuffer")
                        .map_err(|e| GeruError::Custom(format!("{e} (layers={l_start}..{l_end})")))?;
                    let si = VkSubmitInfo {
                        sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                        pNext: ptr::null(),
                        waitSemaphoreCount: 0,
                        pWaitSemaphores: ptr::null(),
                        pWaitDstStageMask: ptr::null(),
                        commandBufferCount: 1,
                        pCommandBuffers: &cmd,
                        signalSemaphoreCount: 0,
                        pSignalSemaphores: ptr::null(),
                    };
                    vk_check(
                        self.ctx.submit_compute_queue(1, &si, self.compute_fence),
                        "vkQueueSubmit",
                    )
                    .map_err(|e| GeruError::Custom(format!("{e} (layers={l_start}..{l_end})")))?;
                    vk_check(
                        (fns.wait_for_fences)(dev, 1, &self.compute_fence, VK_TRUE, 10_000_000_000),
                        "vkWaitForFences",
                    )
                    .map_err(|e| GeruError::Custom(format!("{e} (layers={l_start}..{l_end})")))?;
                    vk_check((fns.reset_fences)(dev, 1, &self.compute_fence), "vkResetFences")
                        .map_err(|e| GeruError::Custom(format!("{e} (layers={l_start}..{l_end})")))?;
                    l_start = l_end;
                }
                }
            } else if !self.is_resident && !needs_per_layer_io {
                // Fully pipelined bounded-VRAM async layer streaming:
                // 1) Submit `upload_inputs` + all `0..pinned` layers in ONE command buffer without stalling CPU.
                // 2) Preload first `slots` streamed layers on `transfer_queue` while GPU computes `0..pinned`.
                // 3) Pipeline compute submissions (`ring.compute_cmds[slot]`, `ring.compute_fences[slot]`)
                //    across slots with ZERO per-layer fence stalls; wait only before reusing a slot `slots` layers ahead.
                let slots = self.stream_slots.max(1);
                let pinned = self.pinned_layers.min(self.num_layers);
                let mut layer_vram_off = vec![0u64; self.num_layers];
                let mut layer_wait_val = vec![0u64; self.num_layers];

                let bi = VkCommandBufferBeginInfo {
                    sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    pNext: ptr::null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    pInheritanceInfo: ptr::null(),
                };
                vk_check((fns.reset_command_buffer)(cmd, 0), "vkResetCommandBuffer(pinned)")
                    .map_err(GeruError::Custom)?;
                vk_check((fns.begin_command_buffer)(cmd, &bi), "vkBeginCommandBuffer(pinned)")
                    .map_err(GeruError::Custom)?;
                upload_inputs(self, cmd);
                for l_idx in 0..pinned {
                    crate::diagnostics::set_stage(crate::diagnostics::ExecStage::LayerForward);
                    crate::diagnostics::set_layer(l_idx.min(u16::MAX as usize) as u16);
                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::GpuSubmit);
                    let w_bda = self.layers_buf.device_address
                        + self.layer_plans[l_idx].pinned_vram_offset.unwrap_or(0);
                    let is_final = l_idx + 1 == self.num_layers;
                    let aw_bda = if capture_rerank_weights && is_final {
                        self.scratch.aux_attn_weights_bda
                    } else {
                        0
                    };
                    self.record_layer_forward(
                        cmd,
                        l_idx,
                        w_bda,
                        seq_len,
                        kv_len,
                        kv_stride,
                        kv_write_offset,
                        pos_offset,
                        q_pos_bda,
                        kv_blocked_bda,
                        doc_span_bda,
                        mask_type,
                        aw_bda,
                        if is_final { n1_target_opt } else { None },
                        if l_idx == 0 { input_bf16_bda } else { 0 },
                        stamp_queries,
                        clk_pipes,
                        clock_prof_bda,
                        dispatch_tel.as_mut(),
                    );
                }
                if pinned == self.num_layers {
                    crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Pool);
                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::Pool);
                    run_pool_and_readback(self, cmd, dispatch_tel.as_mut());
                }
                vk_check((fns.end_command_buffer)(cmd), "vkEndCommandBuffer(pinned)")
                    .map_err(GeruError::Custom)?;
                let mut prev_compute_val = 0u64;
                if let Some(ref mut ring) = self.transfer_ring {
                    ring.compute_seq += 1;
                    prev_compute_val = ring.compute_seq;
                    let compute_sem = ring.compute_sem;
                    let si0_tl = VkTimelineSemaphoreSubmitInfo {
                        sType: VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
                        pNext: ptr::null(),
                        waitSemaphoreValueCount: 0,
                        pWaitSemaphoreValues: ptr::null(),
                        signalSemaphoreValueCount: 1,
                        pSignalSemaphoreValues: &prev_compute_val,
                    };
                    let si0 = VkSubmitInfo {
                        sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                        pNext: (&si0_tl as *const VkTimelineSemaphoreSubmitInfo) as *const _,
                        waitSemaphoreCount: 0,
                        pWaitSemaphores: ptr::null(),
                        pWaitDstStageMask: ptr::null(),
                        commandBufferCount: 1,
                        pCommandBuffers: &cmd,
                        signalSemaphoreCount: 1,
                        pSignalSemaphores: &compute_sem,
                    };
                    vk_check(
                        self.ctx.submit_compute_queue(1, &si0, self.compute_fence),
                        "vkQueueSubmit(pinned)",
                    )
                    .map_err(GeruError::Custom)?;
                } else {
                    let si0 = VkSubmitInfo {
                        sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                        pNext: ptr::null(),
                        waitSemaphoreCount: 0,
                        pWaitSemaphores: ptr::null(),
                        pWaitDstStageMask: ptr::null(),
                        commandBufferCount: 1,
                        pCommandBuffers: &cmd,
                        signalSemaphoreCount: 0,
                        pSignalSemaphores: ptr::null(),
                    };
                    vk_check(
                        self.ctx.submit_compute_queue(1, &si0, self.compute_fence),
                        "vkQueueSubmit(pinned)",
                    )
                    .map_err(GeruError::Custom)?;
                }

                if let Some(ref mut ring) = self.transfer_ring {
                    ring.last_pass_dma_ns.fill(0.0);
                    let pre = (self.num_layers.saturating_sub(pinned)).min(slots);
                    let nvme_start = pinned + self.pinned_overflow_layers.len();
                    if let Some(ref mut nr) = self.nvme_reader {
                        for s in 0..self.nvme_in_flight.len() {
                            if self.nvme_in_flight[s] {
                                let _ = nr.wait_read_async(&mut self.nvme_slots[s]);
                                self.nvme_in_flight[s] = false;
                            }
                        }
                        for s in 0..pre {
                            let l_idx = pinned + s;
                            if l_idx < nvme_start {
                                continue;
                            }
                            let plan = &self.layer_plans[l_idx];
                            if plan.contiguous_from_layers_region && s < self.nvme_host_slots.len() {
                                // SAFETY: `self.nvme_host_slots[s]` and `self.nvme_slots[s]` are owned by `self` and drained in `Drop` / `wait_read_async`.
                                nr.start_read_async(
                                    plan.layers_region_start,
                                    plan.byte_len as usize,
                                    &mut self.nvme_host_slots[s],
                                    &mut self.nvme_slots[s],
                                )
                                .map_err(GeruError::Custom)?;
                                self.nvme_in_flight[s] = true;
                            }
                        }
                    }
                    for s in 0..pre {
                        let l_idx = pinned + s;
                        if let Some(rq) = requant_cache {
                            if let Some(lm) = layers_meta.get(l_idx) {
                                rq.validate_layer_scales_once(lm)?;
                            }
                        }
                        vk_prepare_stream_layer_staging(
                            dev,
                            fns,
                            ring,
                            s,
                            l_idx,
                            pinned,
                            slots,
                            &self.layer_plans,
                            &self.pinned_overflow_layers,
                            &mut self.nvme_reader,
                            &mut self.nvme_host_slots,
                            &mut self.nvme_slots,
                            &mut self.nvme_in_flight,
                            mmap,
                            requant_cache,
                            stamp_queries,
                            true,
                        )
                        .map_err(GeruError::Custom)?;
                        let (vo, xv) = ring
                            .submit_layer_dma(
                                dev,
                                fns,
                                &self.ctx.transfer_queue,
                                self.layers_buf.buffer,
                                s,
                                &self.layer_plans[l_idx],
                                stamp_queries,
                            )
                            .map_err(GeruError::Custom)?;
                        layer_vram_off[l_idx] = vo;
                        layer_wait_val[l_idx] = xv;
                    }
                }

                for l_idx in pinned..self.num_layers {
                    crate::diagnostics::set_stage(crate::diagnostics::ExecStage::LayerForward);
                    crate::diagnostics::set_layer(l_idx.min(u16::MAX as usize) as u16);
                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::GpuSubmit);
                    let stream_idx = l_idx - pinned;
                    let slot = stream_idx % slots;

                    if stream_idx >= slots {
                        if let Some(rq) = requant_cache {
                            if let Some(lm) = layers_meta.get(l_idx) {
                                rq.validate_layer_scales_once(lm)?;
                            }
                        }
                        // Overlap host/NVMe staging into `staging_buf[slot]` ahead of the slot
                        // compute fence wait so NVMe+PCIe preparation runs concurrently with GPU compute.
                        {
                            let ring = self.transfer_ring.as_mut().unwrap();
                            vk_prepare_stream_layer_staging(
                                dev,
                                fns,
                                ring,
                                slot,
                                l_idx,
                                pinned,
                                slots,
                                &self.layer_plans,
                                &self.pinned_overflow_layers,
                                &mut self.nvme_reader,
                                &mut self.nvme_host_slots,
                                &mut self.nvme_slots,
                                &mut self.nvme_in_flight,
                                mmap,
                                requant_cache,
                                stamp_queries,
                                true,
                            )
                            .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                        }
                        // Wait only for the slot from `slots` layers ago before overwriting its VRAM/cmd
                        let slot_fence = {
                            let ring = self.transfer_ring.as_ref().unwrap();
                            if ring.compute_pending[slot] {
                                Some(ring.compute_fences[slot])
                            } else {
                                None
                            }
                        };
                        if let Some(f) = slot_fence {
                            vk_check(
                                (fns.wait_for_fences)(dev, 1, &f, VK_TRUE, 10_000_000_000),
                                "vkWaitForFences(slot)",
                            )
                            .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                            vk_check((fns.reset_fences)(dev, 1, &f), "vkResetFences(slot)")
                                .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                            let ring = self.transfer_ring.as_mut().unwrap();
                            ring.compute_pending[slot] = false;
                            ring.slot_last_compute_val[slot] = 0;
                        }
                        let ring = self.transfer_ring.as_mut().unwrap();
                        let (vo, xv) = ring
                            .submit_layer_dma(
                                dev,
                                fns,
                                &self.ctx.transfer_queue,
                                self.layers_buf.buffer,
                                slot,
                                &self.layer_plans[l_idx],
                                stamp_queries,
                            )
                            .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                        layer_vram_off[l_idx] = vo;
                        layer_wait_val[l_idx] = xv;
                    }

                    let scmd = self.transfer_ring.as_ref().unwrap().compute_cmds[slot];
                    let sfence = self.transfer_ring.as_ref().unwrap().compute_fences[slot];
                    vk_check((fns.reset_command_buffer)(scmd, 0), "vkResetCommandBuffer(stream)")
                        .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                    vk_check((fns.begin_command_buffer)(scmd, &bi), "vkBeginCommandBuffer(stream)")
                        .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                    self.cmd_barrier_compute_only(scmd);

                    let is_final = l_idx + 1 == self.num_layers;
                    let aw_bda = if capture_rerank_weights && is_final {
                        self.scratch.aux_attn_weights_bda
                    } else {
                        0
                    };
                    self.record_layer_forward(
                        scmd,
                        l_idx,
                        self.layers_buf.device_address + layer_vram_off[l_idx],
                        seq_len,
                        kv_len,
                        kv_stride,
                        kv_write_offset,
                        pos_offset,
                        q_pos_bda,
                        kv_blocked_bda,
                        doc_span_bda,
                        mask_type,
                        aw_bda,
                        if is_final { n1_target_opt } else { None },
                        if l_idx == 0 { input_bf16_bda } else { 0 },
                        stamp_queries,
                        clk_pipes,
                        clock_prof_bda,
                        dispatch_tel.as_mut(),
                    );
                    if is_final {
                        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Pool);
                        crate::diagnostics::set_op(crate::diagnostics::ExecOp::Pool);
                        run_pool_and_readback(self, scmd, dispatch_tel.as_mut());
                    }
                    vk_check((fns.end_command_buffer)(scmd), "vkEndCommandBuffer(stream)")
                        .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;

                    let ring = self.transfer_ring.as_mut().unwrap();
                    let wait_v = layer_wait_val[l_idx];
                    ring.compute_seq += 1;
                    let sig_v = ring.compute_seq;
                    ring.slot_last_compute_val[slot] = sig_v;
                    let wait_sems = [ring.xfer_sem, ring.compute_sem];
                    let wait_vals = [wait_v, prev_compute_val];
                    let wait_stages = [
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    ];
                    let tl = VkTimelineSemaphoreSubmitInfo {
                        sType: VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
                        pNext: ptr::null(),
                        waitSemaphoreValueCount: 2,
                        pWaitSemaphoreValues: wait_vals.as_ptr(),
                        signalSemaphoreValueCount: 1,
                        pSignalSemaphoreValues: &sig_v,
                    };
                    let si = VkSubmitInfo {
                        sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                        pNext: (&tl as *const VkTimelineSemaphoreSubmitInfo) as *const _,
                        waitSemaphoreCount: 2,
                        pWaitSemaphores: wait_sems.as_ptr(),
                        pWaitDstStageMask: wait_stages.as_ptr(),
                        commandBufferCount: 1,
                        pCommandBuffers: &scmd,
                        signalSemaphoreCount: 1,
                        pSignalSemaphores: &ring.compute_sem,
                    };
                    vk_check(
                        self.ctx.submit_compute_queue(1, &si, sfence),
                        "vkQueueSubmit(stream)",
                    )
                    .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                    ring.compute_pending[slot] = true;
                    prev_compute_val = sig_v;
                }

                // Wait once at pass end for pinned batch + all active streaming slots
                vk_check(
                    (fns.wait_for_fences)(dev, 1, &self.compute_fence, VK_TRUE, 10_000_000_000),
                    "vkWaitForFences(pinned)",
                )
                .map_err(GeruError::Custom)?;
                vk_check((fns.reset_fences)(dev, 1, &self.compute_fence), "vkResetFences(pinned)")
                    .map_err(GeruError::Custom)?;

                if let Some(ref mut ring) = self.transfer_ring {
                    for s in 0..ring.slots {
                        if ring.compute_pending[s] {
                            let f = ring.compute_fences[s];
                            vk_check(
                                (fns.wait_for_fences)(dev, 1, &f, VK_TRUE, 10_000_000_000),
                                "vkWaitForFences(stream_end)",
                            )
                            .map_err(GeruError::Custom)?;
                            vk_check((fns.reset_fences)(dev, 1, &f), "vkResetFences(stream_end)")
                                .map_err(GeruError::Custom)?;
                            ring.compute_pending[s] = false;
                            ring.slot_last_compute_val[s] = 0;
                        }
                    }
                }
            } else {
                // Per-layer prefix-cache capture/inject path (or resident + prefix-cache).
                let mut prefix_capture = prefix_cache_capture;
                let slots = self.stream_slots.max(1);
                let pinned = self.pinned_layers;

                let mut layer_vram_off = vec![0u64; self.num_layers];
                let mut layer_wait_val = vec![0u64; self.num_layers];

                if !self.is_resident {
                    if let Some(ref nr) = self.nvme_reader {
                        for s in 0..self.nvme_in_flight.len() {
                            if self.nvme_in_flight[s] || self.nvme_slots[s].is_pending() {
                                let _ = nr.wait_read_async(&mut self.nvme_slots[s]);
                                self.nvme_in_flight[s] = false;
                            }
                        }
                    }
                    if let Some(ref mut ring) = self.transfer_ring {
                        ring.last_pass_dma_ns.fill(0.0);
                        ring.compute_pending.fill(false);
                        ring.slot_last_compute_val.fill(0);
                        let pre = (self.num_layers.saturating_sub(pinned)).min(slots);
                        for s in 0..pre {
                            let l_idx = pinned + s;
                            if let Some(rq) = requant_cache {
                                if let Some(lm) = layers_meta.get(l_idx) {
                                    rq.validate_layer_scales_once(lm)?;
                                }
                            }
                            vk_prepare_stream_layer_staging(
                                dev,
                                fns,
                                ring,
                                s,
                                l_idx,
                                pinned,
                                slots,
                                &self.layer_plans,
                                &self.pinned_overflow_layers,
                                &mut self.nvme_reader,
                                &mut self.nvme_host_slots,
                                &mut self.nvme_slots,
                                &mut self.nvme_in_flight,
                                mmap,
                                requant_cache,
                                stamp_queries,
                                false,
                            )
                            .map_err(GeruError::Custom)?;
                            let (vo, xv) = ring
                                .submit_layer_dma(
                                    dev,
                                    fns,
                                    &self.ctx.transfer_queue,
                                    self.layers_buf.buffer,
                                    s,
                                    &self.layer_plans[l_idx],
                                    stamp_queries,
                                )
                                .map_err(GeruError::Custom)?;
                            layer_vram_off[l_idx] = vo;
                            layer_wait_val[l_idx] = xv;
                        }
                    }
                }

                // Upload initial inputs first
                vk_check((fns.reset_command_buffer)(cmd, 0), "vkResetCommandBuffer")
                    .map_err(GeruError::Custom)?;
                let bi = VkCommandBufferBeginInfo {
                    sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    pNext: ptr::null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    pInheritanceInfo: ptr::null(),
                };
                vk_check((fns.begin_command_buffer)(cmd, &bi), "vkBeginCommandBuffer")
                    .map_err(GeruError::Custom)?;
                upload_inputs(self, cmd);
                vk_check((fns.end_command_buffer)(cmd), "vkEndCommandBuffer")
                    .map_err(GeruError::Custom)?;
                let si0 = VkSubmitInfo {
                    sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    pNext: ptr::null(),
                    waitSemaphoreCount: 0,
                    pWaitSemaphores: ptr::null(),
                    pWaitDstStageMask: ptr::null(),
                    commandBufferCount: 1,
                    pCommandBuffers: &cmd,
                    signalSemaphoreCount: 0,
                    pSignalSemaphores: ptr::null(),
                };
                vk_check(
                    self.ctx.submit_compute_queue(1, &si0, self.compute_fence),
                    "vkQueueSubmit(inputs)",
                )
                .map_err(GeruError::Custom)?;
                vk_check(
                    (fns.wait_for_fences)(dev, 1, &self.compute_fence, VK_TRUE, 5_000_000_000),
                    "vkWaitForFences(inputs)",
                )
                .map_err(GeruError::Custom)?;
                vk_check((fns.reset_fences)(dev, 1, &self.compute_fence), "vkResetFences(inputs)")
                    .map_err(GeruError::Custom)?;

                for l_idx in 0..self.num_layers {
                    crate::diagnostics::set_stage(crate::diagnostics::ExecStage::LayerForward);
                    crate::diagnostics::set_layer(l_idx.min(u16::MAX as usize) as u16);
                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::GpuSubmit);
                    let is_pinned = l_idx < pinned || self.is_resident;
                    let w_off = if is_pinned {
                        self.layer_plans[l_idx].pinned_vram_offset.unwrap_or(0)
                    } else {
                        layer_vram_off[l_idx]
                    };

                    // Inject pinned prefix K/V into [0..prefix_len) if requested
                    if let Some(cache) = prefix_cache_inject {
                        let p_len = cache.prefix_len;
                        let elems = self.n_kv_heads * kv_stride * self.head_dim;
                        if self.host_kv_scratch.len() < elems * 2 {
                            self.host_kv_scratch.resize(elems * 2, 0.0);
                        }
                        let (hk, hv) = self.host_kv_scratch.split_at_mut(elems);
                        transpose_token_major_to_head_major(
                            &cache.per_layer_k[l_idx],
                            hk,
                            p_len,
                            self.n_kv_heads,
                            self.head_dim,
                            kv_stride,
                        );
                        transpose_token_major_to_head_major(
                            &cache.per_layer_v[l_idx],
                            hv,
                            p_len,
                            self.n_kv_heads,
                            self.head_dim,
                            kv_stride,
                        );
                        let copy_bytes = elems * 2;
                        let k_io_off = align_up_u64(io_out_off + out_bytes as u64 + weights_bytes as u64 + 256, 256);
                        let v_io_off = align_up_u64(k_io_off + copy_bytes as u64, 256);
                        let k_io_u16 = std::slice::from_raw_parts_mut(
                            self.io_buf.mapped_ptr.add(k_io_off as usize) as *mut u16,
                            elems,
                        );
                        let v_io_u16 = std::slice::from_raw_parts_mut(
                            self.io_buf.mapped_ptr.add(v_io_off as usize) as *mut u16,
                            elems,
                        );
                        for idx in 0..elems {
                            k_io_u16[idx] = f32_to_f16(hk[idx]);
                            v_io_u16[idx] = f32_to_f16(hv[idx]);
                        }
                        vk_check((fns.reset_command_buffer)(cmd, 0), "vkReset(pfx)")
                            .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                        vk_check((fns.begin_command_buffer)(cmd, &bi), "vkBegin(pfx)")
                            .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                        let reg_k = VkBufferCopy {
                            srcOffset: k_io_off,
                            dstOffset: self.scratch.k_hm_bda - self.scratch_buf.device_address,
                            size: copy_bytes as u64,
                        };
                        let reg_v = VkBufferCopy {
                            srcOffset: v_io_off,
                            dstOffset: self.scratch.v_hm_bda - self.scratch_buf.device_address,
                            size: copy_bytes as u64,
                        };
                        (fns.cmd_copy_buffer)(cmd, self.io_buf.buffer, self.scratch_buf.buffer, 1, &reg_k);
                        (fns.cmd_copy_buffer)(cmd, self.io_buf.buffer, self.scratch_buf.buffer, 1, &reg_v);
                        self.cmd_barrier_transfer_to_compute(cmd);
                    } else {
                        vk_check((fns.reset_command_buffer)(cmd, 0), "vkReset(layer)")
                            .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                        vk_check((fns.begin_command_buffer)(cmd, &bi), "vkBegin(layer)")
                            .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                    }

                    let is_final = l_idx + 1 == self.num_layers;
                    let aw_bda = if capture_rerank_weights && is_final {
                        self.scratch.aux_attn_weights_bda
                    } else {
                        0
                    };
                    self.record_layer_forward(
                        cmd,
                        l_idx,
                        self.layers_buf.device_address + w_off,
                        seq_len,
                        kv_len,
                        kv_stride,
                        kv_write_offset,
                        pos_offset,
                        q_pos_bda,
                        kv_blocked_bda,
                        doc_span_bda,
                        mask_type,
                        aw_bda,
                        if is_final { n1_target_opt } else { None },
                        if l_idx == 0 { input_bf16_bda } else { 0 },
                        stamp_queries,
                        clk_pipes,
                        clock_prof_bda,
                        dispatch_tel.as_mut(),
                    );

                    // If capturing prefix KV cache, read back FP16 k_hm/v_hm after layer runs
                    let pfx_readback_offs = if prefix_capture.is_some() {
                        let kv_bytes = self.n_kv_heads * kv_stride * self.head_dim * 2;
                        let k_io_off = align_up_u64(io_out_off + out_bytes as u64 + 256, 256);
                        let v_io_off = align_up_u64(k_io_off + kv_bytes as u64, 256);
                        let mb = VkMemoryBarrier {
                            sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                            pNext: ptr::null(),
                            srcAccessMask: VK_ACCESS_SHADER_WRITE_BIT,
                            dstAccessMask: VK_ACCESS_TRANSFER_READ_BIT,
                        };
                        (fns.cmd_pipeline_barrier)(
                            cmd,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0,
                            1,
                            &mb,
                            0,
                            ptr::null(),
                            0,
                            ptr::null(),
                        );
                        let rk = VkBufferCopy {
                            srcOffset: self.scratch.k_hm_bda - self.scratch_buf.device_address,
                            dstOffset: k_io_off,
                            size: kv_bytes as u64,
                        };
                        let rv = VkBufferCopy {
                            srcOffset: self.scratch.v_hm_bda - self.scratch_buf.device_address,
                            dstOffset: v_io_off,
                            size: kv_bytes as u64,
                        };
                        (fns.cmd_copy_buffer)(cmd, self.scratch_buf.buffer, self.io_buf.buffer, 1, &rk);
                        (fns.cmd_copy_buffer)(cmd, self.scratch_buf.buffer, self.io_buf.buffer, 1, &rv);
                        if !is_final {
                            self.cmd_barrier_transfer_to_host(cmd);
                        }
                        Some((k_io_off as usize, v_io_off as usize, kv_bytes))
                    } else {
                        None
                    };

                    if is_final {
                        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Pool);
                        crate::diagnostics::set_op(crate::diagnostics::ExecOp::Pool);
                        run_pool_and_readback(self, cmd, dispatch_tel.as_mut());
                    }
                    vk_check((fns.end_command_buffer)(cmd), "vkEndCommandBuffer")
                        .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;

                    let next_dma_prep: Result<Option<(usize, usize)>, GeruError> = if !is_pinned {
                        let slot = (l_idx - pinned) % slots;
                        let ring = self.transfer_ring.as_mut().unwrap();
                        let wait_v = layer_wait_val[l_idx];
                        ring.compute_seq += 1;
                        let sig_v = ring.compute_seq;
                        ring.slot_last_compute_val[slot] = sig_v;
                        let wait_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                        let tl = VkTimelineSemaphoreSubmitInfo {
                            sType: VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
                            pNext: ptr::null(),
                            waitSemaphoreValueCount: 1,
                            pWaitSemaphoreValues: &wait_v,
                            signalSemaphoreValueCount: 1,
                            pSignalSemaphoreValues: &sig_v,
                        };
                        let si = VkSubmitInfo {
                            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                            pNext: (&tl as *const VkTimelineSemaphoreSubmitInfo) as *const _,
                            waitSemaphoreCount: 1,
                            pWaitSemaphores: &ring.xfer_sem,
                            pWaitDstStageMask: &wait_stage,
                            commandBufferCount: 1,
                            pCommandBuffers: &cmd,
                            signalSemaphoreCount: 1,
                            pSignalSemaphores: &ring.compute_sem,
                        };
                        vk_check(
                            self.ctx.submit_compute_queue(1, &si, self.compute_fence),
                            "vkQueueSubmit(stream)",
                        )
                        .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;

                        let next_l = l_idx + slots;
                        if next_l < self.num_layers {
                            let scale_res = if let (Some(rq), Some(lm)) =
                                (requant_cache, layers_meta.get(next_l))
                            {
                                rq.validate_layer_scales_once(lm)
                            } else {
                                Ok(())
                            };
                            if let Err(e) = scale_res {
                                Err(e)
                            } else {
                                let next_slot = (next_l - pinned) % slots;
                                match vk_prepare_stream_layer_staging(
                                    dev,
                                    fns,
                                    ring,
                                    next_slot,
                                    next_l,
                                    pinned,
                                    slots,
                                    &self.layer_plans,
                                    &self.pinned_overflow_layers,
                                    &mut self.nvme_reader,
                                    &mut self.nvme_host_slots,
                                    &mut self.nvme_slots,
                                    &mut self.nvme_in_flight,
                                    mmap,
                                    requant_cache,
                                    stamp_queries,
                                    false,
                                ) {
                                    Ok(()) => Ok(Some((next_l, next_slot))),
                                    Err(e) => Err(GeruError::Custom(format!("{e} (layer={next_l})"))),
                                }
                            }
                        } else {
                            Ok(None)
                        }
                    } else {
                        let si = VkSubmitInfo {
                            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                            pNext: ptr::null(),
                            waitSemaphoreCount: 0,
                            pWaitSemaphores: ptr::null(),
                            pWaitDstStageMask: ptr::null(),
                            commandBufferCount: 1,
                            pCommandBuffers: &cmd,
                            signalSemaphoreCount: 0,
                            pSignalSemaphores: ptr::null(),
                        };
                        vk_check(
                            self.ctx.submit_compute_queue(1, &si, self.compute_fence),
                            "vkQueueSubmit(layer)",
                        )
                        .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                        Ok(None)
                    };

                    vk_check(
                        (fns.wait_for_fences)(dev, 1, &self.compute_fence, VK_TRUE, 10_000_000_000),
                        "vkWaitForFences(layer)",
                    )
                    .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                    vk_check((fns.reset_fences)(dev, 1, &self.compute_fence), "vkResetFences(layer)")
                        .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;

                    if let Some((next_l, next_slot)) = next_dma_prep? {
                        let ring = self.transfer_ring.as_mut().unwrap();
                        ring.slot_last_compute_val[next_slot] = 0;
                        let (vo, xv) = ring
                            .submit_layer_dma(
                                dev,
                                fns,
                                &self.ctx.transfer_queue,
                                self.layers_buf.buffer,
                                next_slot,
                                &self.layer_plans[next_l],
                                stamp_queries,
                            )
                            .map_err(|e| GeruError::Custom(format!("{e} (layer={next_l})")))?;
                        layer_vram_off[next_l] = vo;
                        layer_wait_val[next_l] = xv;
                    }

                    if let (Some(cache), Some((ko, vo, kb))) =
                        (prefix_capture.as_deref_mut(), pfx_readback_offs)
                    {
                        let n_elems = kb / 2;
                        let k_hm_f16 = std::slice::from_raw_parts(
                            self.io_buf.mapped_ptr.add(ko) as *const u16,
                            n_elems,
                        );
                        let v_hm_f16 = std::slice::from_raw_parts(
                            self.io_buf.mapped_ptr.add(vo) as *const u16,
                            n_elems,
                        );
                        if self.host_kv_scratch.len() < n_elems * 4 {
                            self.host_kv_scratch.resize(n_elems * 4, 0.0);
                        }
                        let (hm_f32, tm_f32) = self.host_kv_scratch.split_at_mut(n_elems * 2);
                        let (k_hm, v_hm) = hm_f32.split_at_mut(n_elems);
                        for idx in 0..n_elems {
                            k_hm[idx] = f16_to_f32(k_hm_f16[idx]);
                            v_hm[idx] = f16_to_f32(v_hm_f16[idx]);
                        }
                        let (tk, tv) = tm_f32.split_at_mut(n_elems);
                        transpose_head_major_to_token_major(
                            k_hm,
                            tk,
                            cache.prefix_len,
                            self.n_kv_heads,
                            self.head_dim,
                            kv_stride,
                        );
                        transpose_head_major_to_token_major(
                            v_hm,
                            tv,
                            cache.prefix_len,
                            self.n_kv_heads,
                            self.head_dim,
                            kv_stride,
                        );
                        cache.store_layer_kv(l_idx, tk, tv)?;
                    }
                }
                if let Some(ref mut ring) = self.transfer_ring {
                    ring.compute_pending.fill(false);
                    ring.slot_last_compute_val.fill(0);
                }
            }
            Ok(())
            })();
            if let Err(err) = pass_res {
                if let Some(ref nr) = self.nvme_reader {
                    nr.cancel_and_drain_slots(&mut self.nvme_slots, Some(&mut self.nvme_in_flight));
                }
                self.nvme_in_flight.fill(false);
                let _ = self.ctx.device_wait_idle();
                let _ = (fns.reset_fences)(dev, 1, &self.compute_fence);
                if let Some(ref mut ring) = self.transfer_ring {
                    if !ring.compute_fences.is_empty() {
                        let _ = (fns.reset_fences)(
                            dev,
                            ring.compute_fences.len() as u32,
                            ring.compute_fences.as_ptr(),
                        );
                    }
                    ring.compute_pending.fill(false);
                    ring.slot_last_compute_val.fill(0);
                    ring.slot_last_xfer_val.fill(0);
                }
                return Err(err);
            }

            // Read back pooled outputs (`pool_num_items * d_mrl` floats)
            let mut pooled = vec![0.0f32; pool_num_items * d_mrl];
            ptr::copy_nonoverlapping(
                self.io_buf.mapped_ptr.add(io_out_off as usize) as *const f32,
                pooled.as_mut_ptr(),
                pooled.len(),
            );

            let rerank_weights = if capture_rerank_weights && weights_bytes > 0 {
                let raw_hw = std::slice::from_raw_parts(
                    self.io_buf.mapped_ptr.add(io_weights_off as usize) as *const f32,
                    self.n_heads * kv_len,
                );
                let mut avg = vec![0.0f32; kv_len];
                let inv_h = 1.0f32 / (self.n_heads as f32);
                for h in 0..self.n_heads {
                    let row = &raw_hw[h * kv_len..(h + 1) * kv_len];
                    for t in 0..kv_len {
                        avg[t] += row[t] * inv_h;
                    }
                }
                Some(crate::attention::compute_sink_debiased_weights(&avg))
            } else {
                None
            };

            if let (Some(prof_dst), Some(ref mut gpu_prof)) =
                (profile_out.as_deref_mut(), self.profiler.as_mut())
            {
                let tsc_ghz = crate::telemetry::estimate_cpu_freq_ghz();
                let dma_ns = self
                    .transfer_ring
                    .as_ref()
                    .map(|r| r.last_pass_dma_ns.as_slice())
                    .unwrap_or(&[]);
                let (isa_stats, isa_note) = match self.ctx.inspect_pipeline_isa() {
                    Ok(s) => (s.to_vec(), None),
                    Err(e) => (Vec::new(), Some(e)),
                };
                let (clock_breakdown, clock_note) = if clock_prof_bda != 0 {
                    let mut raw_clk = [0u64; 20];
                    ptr::copy_nonoverlapping(
                        self.io_buf.mapped_ptr.add(io_clk_off as usize) as *const u64,
                        raw_clk.as_mut_ptr(),
                        20,
                    );
                    let f0 = [raw_clk[0], raw_clk[1], raw_clk[2], raw_clk[3], raw_clk[4]];
                    let f1 = [raw_clk[5], raw_clk[6], raw_clk[7], raw_clk[8], raw_clk[9]];
                    let f2 = [raw_clk[10], raw_clk[11], raw_clk[12], raw_clk[13], raw_clk[14]];
                    let f3 = [raw_clk[15], raw_clk[16], raw_clk[17], raw_clk[18], raw_clk[19]];
                    let fam_name = |imma_pat: &str,
                                    imma_lbl: &'static str,
                                    coop_pat: &str,
                                    coop_lbl: &'static str,
                                    both_lbl: &'static str|
                     -> &'static str {
                        let has_imma = dispatch_tel.as_ref().is_some_and(|dt| {
                            dt.per_pipeline
                                .iter()
                                .any(|p| p.pipeline_name.contains(imma_pat))
                        });
                        let has_coop = dispatch_tel.as_ref().is_some_and(|dt| {
                            dt.per_pipeline
                                .iter()
                                .any(|p| p.pipeline_name.contains(coop_pat))
                        });
                        match (has_imma, has_coop) {
                            (true, true) => both_lbl,
                            (true, false) => imma_lbl,
                            _ => coop_lbl,
                        }
                    };
                    let fam_names = [
                        fam_name(
                            "gemm_i8_imma_",
                            "gemm_i8_imma",
                            "gemm_tetrad_coopmat_",
                            "gemm_tetrad_coopmat",
                            "gemm_i8_imma+coopmat",
                        ),
                        fam_name(
                            "gemm_qkv_i8_imma_",
                            "gemm_qkv_i8_imma",
                            "gemm_qkv_tetrad_coopmat_",
                            "gemm_qkv_tetrad_coopmat",
                            "gemm_qkv_i8_imma+coopmat",
                        ),
                        fam_name(
                            "gemm_gate_up_swiglu_i8_imma_",
                            "gemm_gate_up_swiglu_i8_imma",
                            "gemm_gate_up_swiglu_coopmat_",
                            "gemm_gate_up_swiglu_coopmat",
                            "gemm_gate_up_swiglu_i8_imma+coopmat",
                        ),
                        "flash_attn_gqa_coopmat",
                    ];
                    let bd = GpuClockBreakdown::from_raw_families(&[
                        (fam_names[0], f0),
                        (fam_names[1], f1),
                        (fam_names[2], f2),
                        (fam_names[3], f3),
                    ]);
                    let note = if bd.total_cycles == 0 {
                        Some("VK_KHR_shader_clock active, 0 CoopMat cycles (DP4A M<=4 pass)".to_string())
                    } else {
                        shader_clock_note.take()
                    };
                    (Some(bd), note)
                } else {
                    (None, shader_clock_note.take())
                };
                let (profiles, detailed) = gpu_prof.collect_per_layer_and_detailed(
                    dev,
                    fns,
                    &self.ctx.device_info.name,
                    self.num_layers,
                    seq_len,
                    tsc_ghz,
                    dma_ns,
                    dispatch_tel.unwrap_or_default(),
                    isa_stats,
                    isa_note,
                    clock_breakdown,
                    clock_note,
                );
                *prof_dst = profiles;
                let ms = self.memory_stats();
                let mib = 1024.0 * 1024.0;
                let mut detailed = detailed;
                detailed.allocated_vram_mib = ms.allocated_vram_bytes as f64 / mib;
                detailed.resident_layers_vram_mib = ms.resident_layers_vram_bytes as f64 / mib;
                detailed.scratch_vram_mib =
                    ms.allocated_vram_bytes.saturating_sub(ms.resident_layers_vram_bytes) as f64 / mib;
                detailed.peak_vram_mib = ms.peak_vram_mib;
                detailed.total_vram_mib = ms.total_vram_mib;
                let nvml_snap = self
                    .ctx
                    .nvml
                    .as_ref()
                    .map(|n| n.query_telemetry_snapshot());
                let sm_clk_mhz = nvml_snap
                    .as_ref()
                    .and_then(|s| s.sm_clock_mhz)
                    .map(|m| m as f64)
                    .unwrap_or_else(|| self.ctx.device_info.sm_clock_khz as f64 / 1000.0);
                detailed.roofline = profiler::GpuRooflineSpec::from_hw(
                    self.ctx.device_info.cc_major,
                    self.ctx.device_info.cc_minor,
                    self.ctx.device_info.sm_count,
                    sm_clk_mhz,
                    self.ctx.device_info.mem_clock_khz,
                    self.ctx.device_info.mem_bus_width_bits,
                    Some(&self.ctx.device_info.name),
                );
                detailed.nvml_telemetry = nvml_snap;
                self.last_detailed_profile = Some(detailed);
            } else if self.vram_peak_dirty {
                self.sample_peak_vram();
            }
            Ok((pooled, rerank_weights))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn compute_dense_flops_dims(
        d_model: usize,
        d_ffn: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        num_layers: usize,
        has_q_norm: bool,
        has_k_norm: bool,
        seq_len: usize,
        kv_len: usize,
        causal: bool,
        final_layer_n1: bool,
    ) -> FlopCounter {
        let mut fc = FlopCounter::default();
        let s = seq_len as u64;
        let l = num_layers as u64;
        let std_layers = if final_layer_n1 {
            l.saturating_sub(1)
        } else {
            l
        };
        let dm = d_model as u64;
        let df = d_ffn as u64;
        let qd = (n_heads * head_dim) as u64;
        let kvd = (n_kv_heads * head_dim) as u64;
        let hd = head_dim as u64;
        let nh = n_heads as u64;
        let nkv = n_kv_heads as u64;

        let pairs = if causal && seq_len == kv_len {
            s * (s + 1) / 2
        } else {
            s * (kv_len as u64)
        };
        let std_rope_per_tok = (if has_q_norm { nh * 4 * hd } else { 0 })
            + (if has_k_norm { nkv * 4 * hd } else { 0 })
            + (nh + nkv) * 3 * hd;

        fc.rmsnorm_flops = std_layers * s * 9 * dm;
        fc.qkv_flops = std_layers * 2 * s * (qd + 2 * kvd) * dm;
        fc.rope_flops = std_layers * s * std_rope_per_tok;
        fc.gqa_flops = std_layers * pairs * (4 * hd + 3) * nh;
        fc.attn_out_flops = std_layers * 2 * s * dm * qd;
        fc.ffn_flops = std_layers * (4 * s * df * dm + s * 4 * df + 2 * s * dm * df + s * dm);

        if final_layer_n1 && l > 0 {
            fc.rmsnorm_flops += s * 4 * dm + 5 * dm;
            fc.qkv_flops += 2 * s * (2 * kvd) * dm + 2 * qd * dm;
            fc.rope_flops += (if has_k_norm { s * nkv * 4 * hd } else { 0 })
                + s * nkv * 3 * hd
                + (if has_q_norm { nh * 4 * hd } else { 0 })
                + nh * 3 * hd;
            fc.gqa_flops += (kv_len as u64) * (4 * hd + 3) * nh;
            fc.attn_out_flops += 2 * dm * qd;
            fc.ffn_flops += 4 * df * dm + 4 * df + 2 * dm * df + dm;
        }
        fc.output_norm_flops = 4 * dm;
        fc
    }

    pub(super) fn compute_dense_flops(
        &self,
        seq_len: usize,
        kv_len: usize,
        causal: bool,
        final_layer_n1: bool,
    ) -> FlopCounter {
        Self::compute_dense_flops_dims(
            self.d_model,
            self.d_ffn,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            self.num_layers,
            self.has_q_norm,
            self.has_k_norm,
            seq_len,
            kv_len,
            causal,
            final_layer_n1,
        )
    }

    pub fn embed_tokens_with_profile(
        &mut self,
        token_ids: &[u32],
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
        layers_meta: &[crate::gguf::LayerBlock],
        requant_cache: Option<&RequantCache>,
        attention_mask: &AttentionMask,
        force_full_final_layer: bool,
        collect_profile: bool,
    ) -> Result<(MultiResEmbedding, FlopCounter, Vec<LayerCycleProfile>), GeruError> {
        let _env_guard = crate::geru_env::PassEnvGuard::enter();
        let seq_len = token_ids.len();
        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::EmbedForward);
        crate::diagnostics::set_pass_dims(seq_len, 1);
        if seq_len == 0 {
            return Err(GeruError::Custom("Cannot embed empty token sequence".to_string()));
        }
        self.ensure_scratch_and_io_capacity(seq_len, seq_len)?;

        self.stage_tokens_bf16(token_ids, 0, vocab_embedder, mmap)?;

        let (mask_type, mut kv_blocked_buf) = match attention_mask {
            AttentionMask::Causal => (0u32, Vec::new()),
            AttentionMask::Bidirectional => (1u32, Vec::new()),
            AttentionMask::BranchedCausal { chunk_eos_positions } => {
                let mut v = std::mem::take(&mut self.host_aux_u32);
                v.resize(seq_len, 0);
                v.fill(0);
                for &p in chunk_eos_positions {
                    if p < seq_len {
                        v[p] = 1;
                    }
                }
                (2u32, v)
            }
        };

        let is_slicable = matches!(self.pooling_type, PoolingType::LastToken | PoolingType::Cls);
        let apply_n1_slicing =
            self.num_layers > 0 && is_slicable && !force_full_final_layer && seq_len > 1;
        let n1_target_opt = if apply_n1_slicing {
            Some(if self.pooling_type == PoolingType::Cls {
                0
            } else {
                seq_len - 1
            })
        } else {
            None
        };

        if collect_profile {
            self.last_detailed_profile = None;
        }
        let mut layer_profiles: Vec<LayerCycleProfile> = Vec::new();
        let pass_res = self.execute_transformer_pass(
            mmap,
            layers_meta,
            requant_cache,
            seq_len,
            seq_len,
            seq_len,
            0,
            0,
            mask_type,
            None,
            if mask_type == 2 {
                Some(kv_blocked_buf.as_slice())
            } else {
                None
            },
            None,
            None,
            1,
            None,
            true,
            false,
            n1_target_opt,
            None,
            None,
            if collect_profile {
                Some(&mut layer_profiles)
            } else {
                None
            },
        );
        if mask_type == 2 {
            kv_blocked_buf.clear();
            self.host_aux_u32 = kv_blocked_buf;
        }
        let (pooled, _) = pass_res?;
        if !collect_profile {
            layer_profiles = vec![LayerCycleProfile::default(); self.num_layers];
        }
        let emb = MultiResEmbedding::from_normalized_slice(&pooled);
        let flops = self.compute_dense_flops(seq_len, seq_len, mask_type != 1, apply_n1_slicing);
        Ok((emb, flops, layer_profiles))
    }

    pub fn embed_batch_fused(
        &mut self,
        seqs: &[Vec<u32>],
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
        layers_meta: &[crate::gguf::LayerBlock],
        requant_cache: Option<&RequantCache>,
        attention_mask: &AttentionMask,
    ) -> Result<(Vec<MultiResEmbedding>, FlopCounter), GeruError> {
        let _env_guard = crate::geru_env::PassEnvGuard::enter();
        let total_tokens: usize = seqs.iter().map(|s| s.len()).sum();
        if seqs.is_empty() || total_tokens == 0 {
            return Ok((Vec::new(), FlopCounter::default()));
        }
        // Keep per-dispatch GPU scratch bounded and below WDDM TDR by micro-batching
        // independent documents (`doc_spans` isolates each document's attention).
        let gpu_token_cap = if self.d_model >= 2048 { 512usize } else { 1024usize };
        if seqs.len() > 1 && total_tokens > gpu_token_cap {
            let seq_lens: Vec<usize> = seqs.iter().map(|s| s.len()).collect();
            let mut embeddings = Vec::with_capacity(seqs.len());
            let mut flops = FlopCounter::default();
            for chunk in crate::batch::plan_token_budget_chunks(&seq_lens, gpu_token_cap) {
                let sub = &seqs[chunk.start_doc..chunk.end_doc()];
                let (sub_embs, sub_flops) = self.embed_batch_fused_chunk(
                    sub,
                    vocab_embedder,
                    mmap,
                    layers_meta,
                    requant_cache,
                    attention_mask,
                )?;
                embeddings.extend(sub_embs);
                flops.rmsnorm_flops += sub_flops.rmsnorm_flops;
                flops.qkv_flops += sub_flops.qkv_flops;
                flops.rope_flops += sub_flops.rope_flops;
                flops.gqa_flops += sub_flops.gqa_flops;
                flops.attn_out_flops += sub_flops.attn_out_flops;
                flops.ffn_flops += sub_flops.ffn_flops;
                flops.output_norm_flops += sub_flops.output_norm_flops;
            }
            return Ok((embeddings, flops));
        }
        self.embed_batch_fused_chunk(
            seqs,
            vocab_embedder,
            mmap,
            layers_meta,
            requant_cache,
            attention_mask,
        )
    }

    pub(super) fn embed_batch_fused_chunk(
        &mut self,
        seqs: &[Vec<u32>],
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
        layers_meta: &[crate::gguf::LayerBlock],
        requant_cache: Option<&RequantCache>,
        attention_mask: &AttentionMask,
    ) -> Result<(Vec<MultiResEmbedding>, FlopCounter), GeruError> {
        let total_tokens: usize = seqs.iter().map(|s| s.len()).sum();
        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::BatchForward);
        crate::diagnostics::set_pass_dims(total_tokens, seqs.len());
        if seqs.is_empty() || total_tokens == 0 {
            if self.mrl_dim == Some(0) {
                return Err(GeruError::InvalidConfig(
                    "mrl_dim must be non-zero (got Some(0))".to_string(),
                ));
            }
            let d_mrl = self.mrl_dim.unwrap_or(self.d_model).min(self.d_model);
            let zeros = vec![0.0f32; d_mrl];
            return Ok((
                vec![MultiResEmbedding::from_normalized_slice(&zeros); seqs.len()],
                FlopCounter::default(),
            ));
        }
        self.ensure_scratch_and_io_capacity(total_tokens.max(seqs.len()), total_tokens)?;

        let x_elems = total_tokens * self.d_model;
        if self.host_inputs_bf16.len() < x_elems {
            self.host_inputs_bf16.resize(x_elems, 0);
        }

        let mut q_positions = Vec::with_capacity(total_tokens);
        let mut doc_spans = Vec::with_capacity(total_tokens * 2);
        let mut pool_indices = Vec::with_capacity(seqs.len() * 2);
        let mut tok_cursor = 0usize;
        for doc in seqs {
            let start = tok_cursor;
            let len = doc.len();
            let elem_off = start * self.d_model;
            self.stage_tokens_bf16(doc, elem_off, vocab_embedder, mmap)?;
            let end = start + len;
            for local_p in 0..len {
                q_positions.push(local_p as u32);
                doc_spans.push(start as u32);
                doc_spans.push(end as u32);
            }
            pool_indices.push(start as u32);
            pool_indices.push(end as u32);
            tok_cursor = end;
        }

        let mask_type = match attention_mask {
            AttentionMask::Bidirectional => 1u32,
            _ => 0u32,
        };
        if self.mrl_dim == Some(0) {
            return Err(GeruError::InvalidConfig(
                "mrl_dim must be non-zero (got Some(0))".to_string(),
            ));
        }
        let d_mrl = self.mrl_dim.unwrap_or(self.d_model).min(self.d_model);
        // Keep `n1_target_opt = None` uniformly on Vulkan ragged-batch calls until multi-doc
        // `L1SliceTarget::Multi` shader support lands: collapsing only `seqs.len() == 1` breaks
        // solo-vs-in-batch bitwise equality (`test_batch_boundary_inclusive_doc_at_context_passes`).
        let (pooled_flat, _) = self.execute_transformer_pass(
            mmap,
            layers_meta,
            requant_cache,
            total_tokens,
            total_tokens,
            total_tokens,
            0,
            0,
            mask_type,
            Some(&q_positions),
            None,
            Some(&doc_spans),
            Some(&pool_indices),
            seqs.len(),
            None,
            true,
            false,
            None,
            None,
            None,
            None,
        )?;

        let mut results = Vec::with_capacity(seqs.len());
        for i in 0..seqs.len() {
            results.push(MultiResEmbedding::from_normalized_slice(
                &pooled_flat[i * d_mrl..(i + 1) * d_mrl],
            ));
        }
        let mut flops = FlopCounter::default();
        for doc in seqs {
            let df = self.compute_dense_flops(doc.len(), doc.len(), mask_type != 1, false);
            flops.rmsnorm_flops += df.rmsnorm_flops;
            flops.qkv_flops += df.qkv_flops;
            flops.rope_flops += df.rope_flops;
            flops.gqa_flops += df.gqa_flops;
            flops.attn_out_flops += df.attn_out_flops;
            flops.ffn_flops += df.ffn_flops;
            flops.output_norm_flops += df.output_norm_flops;
        }
        Ok((results, flops))
    }

    pub fn build_prefix_cache(
        &mut self,
        prefix_text: &str,
        token_ids: &[u32],
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
        layers_meta: &[crate::gguf::LayerBlock],
        requant_cache: Option<&RequantCache>,
    ) -> Result<PinnedPrefixKvCache, GeruError> {
        let prefix_len = token_ids.len();
        if prefix_len == 0 {
            return Err(GeruError::Custom("Empty prefix text".to_string()));
        }
        self.ensure_scratch_and_io_capacity(prefix_len, prefix_len)?;
        self.stage_tokens_bf16(token_ids, 0, vocab_embedder, mmap)?;

        let mut cache = PinnedPrefixKvCache::new(
            prefix_text,
            token_ids,
            self.num_layers,
            self.n_kv_heads,
            self.head_dim,
        );
        let _ = self.execute_transformer_pass(
            mmap,
            layers_meta,
            requant_cache,
            prefix_len,
            prefix_len,
            prefix_len,
            0,
            0,
            0,
            None,
            None,
            None,
            None,
            1,
            None,
            true,
            false,
            None,
            Some(&mut cache),
            None,
            None,
        )?;
        Ok(cache)
    }

    pub fn embed_with_prefix_cache(
        &mut self,
        cache: &PinnedPrefixKvCache,
        suffix_tokens: &[u32],
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
        layers_meta: &[crate::gguf::LayerBlock],
        requant_cache: Option<&RequantCache>,
    ) -> Result<(MultiResEmbedding, FlopCounter), GeruError> {
        let suffix_len = suffix_tokens.len();
        let prefix_len = cache.prefix_len;
        let total_seq_len = prefix_len.checked_add(suffix_len).ok_or_else(|| {
            GeruError::InvalidConfig("Prefix + suffix token count overflow".to_string())
        })?;
        if suffix_len == 0 {
            return Err(GeruError::Custom("Empty suffix text".to_string()));
        }
        if cache.n_layers != self.num_layers
            || cache.n_kv_heads != self.n_kv_heads
            || cache.head_dim != self.head_dim
        {
            return Err(GeruError::Custom(format!(
                "Prefix cache geometry mismatch: cache=({}, {}, {}), engine=({}, {}, {})",
                cache.n_layers,
                cache.n_kv_heads,
                cache.head_dim,
                self.num_layers,
                self.n_kv_heads,
                self.head_dim
            )));
        }
        if cache.per_layer_k.len() != self.num_layers || cache.per_layer_v.len() != self.num_layers {
            return Err(GeruError::Custom(format!(
                "Prefix cache layer count mismatch: k={}, v={}, expected={}",
                cache.per_layer_k.len(),
                cache.per_layer_v.len(),
                self.num_layers
            )));
        }
        let expected_layer_elems = prefix_len
            .checked_mul(self.kv_dim)
            .ok_or_else(|| GeruError::InvalidConfig("Prefix cache layer size overflow".to_string()))?;
        for l_idx in 0..self.num_layers {
            if cache.per_layer_k[l_idx].len() < expected_layer_elems
                || cache.per_layer_v[l_idx].len() < expected_layer_elems
            {
                return Err(GeruError::DimensionMismatch {
                    expected: vec![expected_layer_elems as u64],
                    actual: vec![
                        cache.per_layer_k[l_idx].len() as u64,
                        cache.per_layer_v[l_idx].len() as u64,
                    ],
                    context: format!("Vulkan prefix cache layer {l_idx} K/V slice too small"),
                });
            }
        }
        self.ensure_scratch_and_io_capacity(suffix_len, total_seq_len)?;
        self.stage_tokens_bf16(suffix_tokens, 0, vocab_embedder, mmap)?;

        let (pooled, _) = self.execute_transformer_pass(
            mmap,
            layers_meta,
            requant_cache,
            suffix_len,
            total_seq_len,
            total_seq_len,
            prefix_len,
            prefix_len,
            0,
            None,
            None,
            None,
            None,
            1,
            None,
            true,
            false,
            None,
            None,
            Some(cache),
            None,
        )?;
        let emb = MultiResEmbedding::from_normalized_slice(&pooled);
        let flops = self.compute_dense_flops(suffix_len, total_seq_len, true, false);
        Ok((emb, flops))
    }

    pub fn embed_late_chunks(
        &mut self,
        chunks: &[&str],
        tokenizer: &GgufTokenizer,
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
        layers_meta: &[crate::gguf::LayerBlock],
        requant_cache: Option<&RequantCache>,
    ) -> Result<(Vec<MultiResEmbedding>, FlopCounter), GeruError> {
        let _env_guard = crate::geru_env::PassEnvGuard::enter();
        if chunks.is_empty() {
            return Ok((Vec::new(), FlopCounter::default()));
        }
        let plan = crate::batch::LateChunkPlan::plan_late_chunking(chunks, tokenizer);
        let seq_len = plan.total_tokens();
        let k_chunks = plan.num_chunks;
        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::LateChunkForward);
        crate::diagnostics::set_pass_dims(seq_len, k_chunks);
        if seq_len == 0 || k_chunks == 0 {
            return Ok((Vec::new(), FlopCounter::default()));
        }
        self.ensure_scratch_and_io_capacity(seq_len, seq_len)?;

        self.stage_tokens_bf16(&plan.packed_tokens, 0, vocab_embedder, mmap)?;

        self.host_aux_u32.resize(seq_len, 0);
        self.host_aux_u32.fill(0);
        let mut pool_indices = Vec::with_capacity(k_chunks * 2);
        for &eos_pos in &plan.chunk_eos_positions {
            if eos_pos < seq_len {
                self.host_aux_u32[eos_pos] = 1;
            }
            pool_indices.push(eos_pos as u32);
            pool_indices.push((eos_pos + 1) as u32);
        }

        let kv_blocked_copy = self.host_aux_u32.clone();
        if self.mrl_dim == Some(0) {
            return Err(GeruError::InvalidConfig(
                "mrl_dim must be non-zero (got Some(0))".to_string(),
            ));
        }
        let d_mrl = self.mrl_dim.unwrap_or(self.d_model).min(self.d_model);
        let (pooled_flat, _) = self.execute_transformer_pass(
            mmap,
            layers_meta,
            requant_cache,
            seq_len,
            seq_len,
            seq_len,
            0,
            0,
            2, // BranchedCausal
            None,
            Some(&kv_blocked_copy),
            None,
            Some(&pool_indices),
            k_chunks,
            Some(PoolingType::LastToken),
            true,
            false,
            None,
            None,
            None,
            None,
        )?;

        let mut embeddings = Vec::with_capacity(k_chunks);
        for i in 0..k_chunks {
            embeddings.push(MultiResEmbedding::from_normalized_slice(
                &pooled_flat[i * d_mrl..(i + 1) * d_mrl],
            ));
        }
        let mut flops = self.compute_dense_flops(seq_len, seq_len, true, false);
        flops.output_norm_flops = (k_chunks as u64) * 4 * (self.d_model as u64);
        Ok((embeddings, flops))
    }

    pub fn rerank_tokenized(
        &mut self,
        candidates: &[(usize, Vec<u32>, std::ops::Range<usize>)],
        tokenizer: &GgufTokenizer,
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
        layers_meta: &[crate::gguf::LayerBlock],
        requant_cache: Option<&RequantCache>,
        output_desc_opt: &Option<TensorDesc>,
    ) -> Result<(Vec<RerankResult>, FlopCounter), GeruError> {
        let _env_guard = crate::geru_env::PassEnvGuard::enter();
        if candidates.is_empty() {
            return Ok((Vec::new(), FlopCounter::default()));
        }
        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::RerankForward);
        let max_seq_len = candidates.iter().map(|c| c.1.len()).max().unwrap_or(0);
        crate::diagnostics::set_pass_dims(max_seq_len, candidates.len());
        let scorer = RerankerScorer::from_tokenizer(tokenizer);
        let mut total_flops = FlopCounter::default();
        let mut results = Vec::with_capacity(candidates.len());
        let saved_mrl = self.mrl_dim;
        self.mrl_dim = None;

        let loop_res: Result<(), GeruError> = (|| {
            for (candidate_idx, token_ids, doc_range) in candidates {
                let seq_len = token_ids.len();
                if seq_len == 0 {
                    return Err(GeruError::Custom(format!(
                        "Cannot rerank empty token sequence for candidate {}",
                        candidate_idx
                    )));
                }
                self.ensure_scratch_and_io_capacity(seq_len, seq_len)?;
                self.stage_tokens_bf16(token_ids, 0, vocab_embedder, mmap)?;

                let (final_normed, last_weights) = self.execute_transformer_pass(
                    mmap,
                    layers_meta,
                    requant_cache,
                    seq_len,
                    seq_len,
                    seq_len,
                    0,
                    0,
                    0,
                    None,
                    None,
                    None,
                    None,
                    1,
                    Some(PoolingType::LastToken),
                    false, // reranker operates on un-L2-normalized hidden state before lm_head
                    true,
                    None,
                    None,
                    None,
                    None,
                )?;

                let score = if let Some(ref out_desc) = output_desc_opt {
                    let slice = mmap.global_tensor_slice(out_desc)?;
                    scorer.score_candidate(&final_normed, slice, out_desc.ggml_type, self.d_model)?
                } else {
                    let sum_h: f32 = final_normed.iter().sum();
                    (1.0 / (1.0 + (-sum_h * 0.05).exp())).clamp(0.001, 0.999)
                };

                let mut result = RerankResult::new(*candidate_idx, score);
                if let Some(ref weights) = last_weights {
                    let all_tokens: Vec<String> =
                        token_ids.iter().map(|&tid| tokenizer.decode(&[tid])).collect();
                    let doc_attribs =
                        extract_document_attributions(&all_tokens, weights, doc_range.clone());
                    if !doc_attribs.is_empty() {
                        result = result.with_attributions(doc_attribs);
                    }
                }
                results.push(result);
                let f = self.compute_dense_flops(seq_len, seq_len, true, false);
                total_flops.rmsnorm_flops += f.rmsnorm_flops;
                total_flops.qkv_flops += f.qkv_flops;
                total_flops.rope_flops += f.rope_flops;
                total_flops.gqa_flops += f.gqa_flops;
                total_flops.attn_out_flops += f.attn_out_flops;
                total_flops.ffn_flops += f.ffn_flops;
                total_flops.output_norm_flops += f.output_norm_flops;
            }
            Ok(())
        })();
        self.mrl_dim = saved_mrl;
        loop_res?;

        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        Ok((results, total_flops))
    }
}
