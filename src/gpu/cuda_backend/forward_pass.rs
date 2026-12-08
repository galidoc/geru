// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Full transformer forward pass orchestration, async streaming, CUDA graph capture, and chunked prefill.

use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

use crate::attention::transpose_token_major_to_head_major;
use crate::cache::PinnedPrefixKvCache;
use crate::error::GeruError;
use crate::gguf::PoolingType;
use crate::memory::MemoryMappedModel;
use crate::quant::f32_to_f16;
use crate::scratchpad::VocabEmbedder;
use crate::telemetry::LayerCycleProfile;
use crate::types::GgmlType;

use crate::gpu::cuda_sys::*;
use crate::gpu::memory::{align_up_u64, FactorL0Plan, L1SliceTarget};
use crate::gpu::profiler::{
    build_detailed_profile_from_ns, GpuClockBreakdown, GpuDispatchTelemetry, QUERIES_PER_LAYER,
    SUB_STAGES_PER_LAYER,
};
use crate::gpu::ptx_kernels::{ptx_arch_target_for_cc, CUDA_VOCAB_GATHER_THREADS};
use crate::gpu::update_active_engine_vram_bytes;

use super::buffers::{
    CudaCachedGraph, CudaDeviceBuf, CudaGraphKey, CudaTailGraphSegment, VramPrefixCaptureDest,
};
use super::engine::CudaGpuEngine;
use super::functions::CUDA_GRAPH_CACHE_CAP;
use super::staging::stage_layer_into_host_ptr;
use super::CUDA_CAUSAL_CHUNK_TOKENS;
#[cfg(test)]
use super::tests;

impl CudaGpuEngine {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_layer_or_chunks(
        &self,
        stream: CUstream,
        layer_idx: usize,
        layer_vram_ptr: u64,
        seq_len: usize,
        kv_len: usize,
        kv_stride: usize,
        kv_write_offset: usize,
        pos_offset: usize,
        q_pos_ptr: u64,
        kv_blocked_ptr: u64,
        doc_span_ptr: u64,
        mask_type: u32,
        capture_rerank_weights: bool,
        l1_target: L1SliceTarget,
        factor_l0_layer0: Option<(usize, u64)>,
        bf16_staging_dev_ptr: u64,
        attn_norm_fused: &mut bool,
        allow_next_norm_fuse: bool,
        is_chunked_causal: bool,
        final_pool_opt: Option<(usize, bool, u64)>,
        collect_profile: bool,
        clock_prof_ptr: u64,
        dispatch_tel: &mut Option<&mut GpuDispatchTelemetry>,
        wddm_last_sync: &mut std::time::Instant,
    ) -> Result<bool, GeruError> {
        let is_final = layer_idx + 1 == self.num_layers;
        let aw_ptr = if capture_rerank_weights && is_final {
            self.scratch.aux_attn_weights_bda
        } else {
            0
        };
        if !is_chunked_causal {
            let next_cls_m1 = layer_idx + 2 == self.num_layers
                && matches!(l1_target, L1SliceTarget::Single(0))
                && mask_type == 0
                && doc_span_ptr == 0
                && q_pos_ptr == 0
                && !capture_rerank_weights;
            let next_needs_f32 = layer_idx + 2 == self.num_layers
                && matches!(l1_target, L1SliceTarget::Single(_))
                && !next_cls_m1
                && !(self.d_model % 128 == 0 && self.q_dim % 16 == 0);
            let (next_fused, p_fused) = self.record_layer_forward_impl(
                stream,
                layer_idx,
                layer_vram_ptr,
                self.scratch.x_bda,
                seq_len,
                kv_len,
                kv_stride,
                kv_write_offset,
                pos_offset,
                q_pos_ptr,
                kv_blocked_ptr,
                doc_span_ptr,
                mask_type,
                aw_ptr,
                if is_final { l1_target } else { L1SliceTarget::None },
                false,
                if layer_idx == 0 { factor_l0_layer0 } else { None },
                if layer_idx == 0 { bf16_staging_dev_ptr } else { 0 },
                *attn_norm_fused,
                allow_next_norm_fuse && !next_cls_m1,
                next_needs_f32,
                if is_final { final_pool_opt } else { None },
                collect_profile,
                clock_prof_ptr,
                dispatch_tel.as_deref_mut(),
            );
            *attn_norm_fused = next_fused;
            return Ok(is_final && p_fused);
        }

        // Layer-Outer, Chunk-Inner 512t causal prefill (`seq_len > 512`):
        // - Reads/updates `[chunk_start..chunk_end)` slice of full-seq `x_bda`
        // - Appends KV into full-seq `k_hm`/`v_hm` at `kv_write_offset + chunk_start`
        // - Keeps all transient norm/Q/KV_tm/attn_out/up buffers capped at `<= 512t`
        // - Disables cross-layer next-norm fusing (chunk 1 would overwrite chunk 0's norm buffer).
        let mut pool_fused = false;
        let final_single_target = if is_final { l1_target.single_target() } else { None };
        for chunk_start in (0..seq_len).step_by(CUDA_CAUSAL_CHUNK_TOKENS) {
            let chunk_end = (chunk_start + CUDA_CAUSAL_CHUNK_TOKENS).min(seq_len);
            let chunk_len = chunk_end - chunk_start;
            let x_chunk_ptr = self.scratch.x_bda + (chunk_start * self.d_model * 4) as u64;
            let chunk_kv_len = (kv_write_offset + chunk_end).min(kv_len);
            let (chunk_l1_target, kv_only_populate, chunk_final_pool, stop_after_chunk) =
                if let Some(p_t) = final_single_target {
                    if p_t < chunk_start {
                        break;
                    } else if p_t >= chunk_end {
                        (L1SliceTarget::None, true, None, false)
                    } else {
                        (
                            L1SliceTarget::Single(p_t - chunk_start),
                            false,
                            final_pool_opt,
                            true,
                        )
                    }
                } else {
                    (L1SliceTarget::None, false, None, false)
                };
            let (_, p_fused) = self.record_layer_forward_impl(
                stream,
                layer_idx,
                layer_vram_ptr,
                x_chunk_ptr,
                chunk_len,
                chunk_kv_len,
                kv_stride,
                kv_write_offset + chunk_start,
                pos_offset + chunk_start,
                q_pos_ptr,
                kv_blocked_ptr,
                doc_span_ptr,
                mask_type,
                aw_ptr,
                chunk_l1_target,
                kv_only_populate,
                None,
                0,
                false,
                false,
                false,
                chunk_final_pool,
                false,
                clock_prof_ptr,
                dispatch_tel.as_deref_mut(),
            );
            if stop_after_chunk {
                pool_fused = p_fused;
                break;
            }
            if chunk_end < seq_len {
                self.flush_wddm_stream_nonblocking(stream)?;
                #[cfg(windows)]
                if wddm_last_sync.elapsed() >= std::time::Duration::from_millis(500) {
                    self.wddm_pacing_checkpoint(stream, "cuStreamSynchronize(wddm_chunk)")?;
                    *wddm_last_sync = std::time::Instant::now();
                }
                #[cfg(not(windows))]
                {
                    let _ = &mut *wddm_last_sync;
                }
            }
        }
        *attn_norm_fused = false;
        Ok(is_final && pool_fused)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_transformer_pass(
        &mut self,
        mmap: &MemoryMappedModel,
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
        l1_targets_opt: Option<(&[u32], &[u32])>,
        factor_l0_opt: Option<&FactorL0Plan>,
        token_ids_u32_opt: Option<&[u32]>,
        prefix_cache_capture: Option<&mut PinnedPrefixKvCache>,
        prefix_cache_inject: Option<&PinnedPrefixKvCache>,
        profile_out: Option<&mut Vec<LayerCycleProfile>>,
        allow_causal_chunking: bool,
        x_preloaded_to_x_bda: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), GeruError> {
        self.execute_transformer_pass_inner(
            mmap,
            seq_len,
            kv_len,
            kv_stride,
            kv_write_offset,
            pos_offset,
            mask_type,
            q_pos_opt,
            kv_blocked_opt,
            doc_span_opt,
            pool_indices_opt,
            pool_num_items,
            pool_type_override,
            do_l2_norm,
            capture_rerank_weights,
            l1_targets_opt,
            factor_l0_opt,
            token_ids_u32_opt,
            None,
            prefix_cache_capture,
            prefix_cache_inject,
            None,
            profile_out,
            allow_causal_chunking,
            x_preloaded_to_x_bda,
        )
    }

    pub(super) fn cleanup_streaming_pass_on_error(&mut self) {
        if let Some(ref nr) = self.nvme_reader {
            nr.cancel_and_drain_slots(&mut self.nvme_slots, Some(&mut self.nvme_in_flight));
        }
        self.nvme_in_flight.fill(false);
        let api = &self.ctx.api;
        // Drain both compute and DMA streams before returning on pass failure so ring/staging buffers are idle.
        // SAFETY: Both stream handles remain valid until `Drop`.
        unsafe {
            if !self.stream_compute.is_null() {
                let _ = (api.cu_stream_synchronize)(self.stream_compute);
            }
            if !self.is_resident && !self.stream_dma.is_null() {
                let _ = (api.cu_stream_synchronize)(self.stream_dma);
            }
        }
        if let Some(ref mut ring) = self.transfer_ring {
            ring.slot_pending.fill(false);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_transformer_pass_inner(
        &mut self,
        mmap: &MemoryMappedModel,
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
        l1_targets_opt: Option<(&[u32], &[u32])>,
        factor_l0_opt: Option<&FactorL0Plan>,
        token_ids_u32_opt: Option<&[u32]>,
        token_type_ids_opt: Option<&[u32]>,
        prefix_cache_capture: Option<&mut PinnedPrefixKvCache>,
        prefix_cache_inject: Option<&PinnedPrefixKvCache>,
        vram_prefix_capture: Option<VramPrefixCaptureDest>,
        profile_out: Option<&mut Vec<LayerCycleProfile>>,
        allow_causal_chunking: bool,
        x_preloaded_to_x_bda: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), GeruError> {
        let res = self.execute_transformer_pass_body(
            mmap,
            seq_len,
            kv_len,
            kv_stride,
            kv_write_offset,
            pos_offset,
            mask_type,
            q_pos_opt,
            kv_blocked_opt,
            doc_span_opt,
            pool_indices_opt,
            pool_num_items,
            pool_type_override,
            do_l2_norm,
            capture_rerank_weights,
            l1_targets_opt,
            factor_l0_opt,
            token_ids_u32_opt,
            token_type_ids_opt,
            prefix_cache_capture,
            prefix_cache_inject,
            vram_prefix_capture,
            profile_out,
            allow_causal_chunking,
            x_preloaded_to_x_bda,
        );
        if res.is_err() {
            self.cleanup_streaming_pass_on_error();
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_transformer_pass_body(
        &mut self,
        mmap: &MemoryMappedModel,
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
        l1_targets_opt: Option<(&[u32], &[u32])>,
        factor_l0_opt: Option<&FactorL0Plan>,
        token_ids_u32_opt: Option<&[u32]>,
        token_type_ids_opt: Option<&[u32]>,
        prefix_cache_capture: Option<&mut PinnedPrefixKvCache>,
        prefix_cache_inject: Option<&PinnedPrefixKvCache>,
        vram_prefix_capture: Option<VramPrefixCaptureDest>,
        mut profile_out: Option<&mut Vec<LayerCycleProfile>>,
        allow_causal_chunking: bool,
        x_preloaded_to_x_bda: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), GeruError> {
        let _env_guard = crate::geru_env::PassEnvGuard::enter();
        self.ctx.make_current().map_err(GeruError::Custom)?;
        let ctx_keep = Arc::clone(&self.ctx);
        let api = &ctx_keep.api;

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
        let collect_profile = profile_out.is_some();
        let boundary_base = self.num_layers * (QUERIES_PER_LAYER as usize);
        if collect_profile {
            if self
                .prof_events
                .ensure_events(&self.ctx, boundary_base + 4)
                .map_err(GeruError::Custom)?
            {
                self.vram_peak_dirty = true;
            }
            if !self.is_resident
                && self.num_layers > 0
                && self
                    .dma_prof_events
                    .ensure_events(&self.ctx, self.num_layers * 2)
                    .map_err(GeruError::Custom)?
            {
                self.vram_peak_dirty = true;
            }
        }
        let want_shader_clock =
            collect_profile && (self.force_shader_clock || crate::geru_env::gpu_shader_clock());
        let mut shader_clock_note: Option<String> = None;
        let mut clock_prof_ptr: u64 = 0;
        if want_shader_clock {
            match self.ctx.clock_fns() {
                Ok(_) => {
                    if self.clock_prof_buf.is_none() {
                        match CudaDeviceBuf::alloc(&self.ctx, 14 * 5 * 8) {
                            Ok(b) => {
                                let cbuf_bytes = b.bytes;
                                self.clock_prof_buf = Some(b);
                                self.vram_peak_dirty = true;
                                let next_vram = self.accounted_vram_bytes.saturating_add(cbuf_bytes);
                                update_active_engine_vram_bytes(
                                    &mut self.accounted_vram_bytes,
                                    next_vram,
                                );
                            }
                            Err(e) => {
                                shader_clock_note = Some(format!(
                                    "CUDA %clock64 buffer alloc failed: {}",
                                    e
                                ));
                            }
                        }
                    }
                    if let Some(ref cbuf) = self.clock_prof_buf {
                        cbuf.zero(&self.ctx, self.stream_compute)
                            .map_err(GeruError::Custom)?;
                        clock_prof_ptr = cbuf.ptr;
                        shader_clock_note = Some(
                            "CUDA PTX %clock64 (thread-0 per CTA -> atom.global.add.u64 across 14 kernel families, zero overhead in default PTX)"
                                .to_string(),
                        );
                    }
                }
                Err(e) => {
                    shader_clock_note = Some(format!("CUDA %clock64 module unavailable: {}", e));
                }
            }
        }
        let mut dispatch_tel = collect_profile.then(GpuDispatchTelemetry::default);

        // Stage auxiliary arrays inside `io_in_pinned` after BF16/F32 input span (or at offset 0 for VRAM-vocab `u32` token IDs)
        let f32_in = self.needs_f32_input();
        let in_elem_bytes = if f32_in { 4 } else { 2 };
        let in_bf16_tokens = factor_l0_opt.map_or(seq_len, |p| p.unique_ids.len());
        let use_gpu_vocab_gather = token_ids_u32_opt.is_some() && self.vocab_vram_buf.is_some();
        let x_in_bytes = if use_gpu_vocab_gather || x_preloaded_to_x_bda {
            0u64
        } else {
            align_up_u64((in_bf16_tokens * self.d_model * in_elem_bytes) as u64, 256)
        };
        let mut in_cur = x_in_bytes as usize;
        let in_base_ptr = self.io_in_pinned.ptr;
        let in_cap = self.io_in_pinned.bytes;

        let mut push_in_u32 = |data: &[u32]| -> Result<(usize, usize), GeruError> {
            let off = in_cur;
            let len_b = data
                .len()
                .checked_mul(4)
                .ok_or_else(|| GeruError::Custom("CUDA staging u32 slice size overflow".to_string()))?;
            let next = off
                .checked_add(len_b)
                .and_then(|v| usize::try_from(align_up_u64(v as u64, 256)).ok())
                .ok_or_else(|| GeruError::Custom("CUDA staging u32 cursor overflow".to_string()))?;
            if off.checked_add(len_b).is_none_or(|end| end > in_cap) {
                return Err(GeruError::Custom(format!(
                    "CUDA staging io_in_pinned overflow: off={} len={} cap={}",
                    off, len_b, in_cap
                )));
            }
            // SAFETY: Bounds `off + len_b <= in_cap` checked above; `data` covers `len_b` bytes and does not overlap `io_in_pinned`.
            unsafe {
                ptr::copy_nonoverlapping(
                    data.as_ptr() as *const u8,
                    in_base_ptr.add(off),
                    len_b,
                );
            }
            in_cur = next;
            Ok((off, len_b))
        };

        let tok_ids_copy = if use_gpu_vocab_gather {
            token_ids_u32_opt.map(&mut push_in_u32).transpose()?
        } else {
            None
        };
        let tt_ids_copy = if f32_in {
            token_type_ids_opt.map(&mut push_in_u32).transpose()?
        } else {
            None
        };
        let tt_ids_ptr = if tt_ids_copy.is_some() {
            self.scratch.aux_tok_to_unique_bda
        } else {
            0
        };
        let q_pos_copy = q_pos_opt
            .map(|s| {
                self.host_aux_u32.clear();
                self.host_aux_u32.extend_from_slice(s);
                push_in_u32(s)
            })
            .transpose()?;
        let kv_blk_copy = kv_blocked_opt.map(&mut push_in_u32).transpose()?;
        let doc_sp_copy = doc_span_opt.map(&mut push_in_u32).transpose()?;
        let pool_idx_copy = pool_indices_opt.map(&mut push_in_u32).transpose()?;

        let q_pos_ptr = if q_pos_copy.is_some() { self.scratch.aux_q_pos_bda } else { 0 };
        let kv_blk_ptr = if kv_blk_copy.is_some() { self.scratch.aux_kv_blocked_bda } else { 0 };
        let doc_sp_ptr = if doc_sp_copy.is_some() { self.scratch.aux_doc_span_bda } else { 0 };
        let pool_idx_ptr = if pool_idx_copy.is_some() { self.scratch.aux_pool_indices_bda } else { 0 };

        let (l1_target, target_idx_copy, q_slice_pos_copy) = if self.num_layers == 0 {
            (L1SliceTarget::None, None, None)
        } else {
            match l1_targets_opt {
                Some((tidx, qsp)) if tidx.len() == 1 && tidx.len() == qsp.len() => {
                    (L1SliceTarget::Single(tidx[0] as usize), None, None)
                }
                Some((tidx, qsp))
                    if tidx.len() >= 2
                        && tidx.len() == qsp.len()
                        && tidx.len() < seq_len
                        && pool_idx_ptr != 0 =>
                {
                    let ti_c = push_in_u32(tidx)?;
                    let qsp_c = push_in_u32(qsp)?;
                    (
                        L1SliceTarget::Multi {
                            count: tidx.len(),
                            target_idx_bda: self.scratch.aux_target_idx_bda,
                            q_slice_pos_bda: self.scratch.aux_q_slice_pos_bda,
                            doc_span_bda: pool_idx_ptr,
                        },
                        Some(ti_c),
                        Some(qsp_c),
                    )
                }
                _ => (L1SliceTarget::None, None, None),
            }
        };
        let l1_collapsed_multi = matches!(l1_target, L1SliceTarget::Multi { .. });
        let can_fuse_final_pool = !self.use_layer_norm
            && !self.post_norm
            && pool_idx_ptr == 0
            && pool_num_items == 1
            && match (l1_target, pool_code) {
                (L1SliceTarget::Single(0), 1) => true,
                (L1SliceTarget::Single(p), 0) if p + 1 == seq_len => true,
                (L1SliceTarget::None, 0 | 1 | 2) if seq_len == 1 => true,
                _ => false,
            };
        let out_elems = pool_num_items * d_mrl;
        let out_bytes = out_elems * 4;
        let use_mapped_out = self
            .mapped_out_pinned
            .as_ref()
            .is_some_and(|m| m.dev_ptr != 0 && out_bytes <= m.bytes);
        let pool_out_dev_ptr = if use_mapped_out {
            self.mapped_out_pinned.as_ref().unwrap().dev_ptr
        } else {
            self.scratch.pooled_bda
        };
        let final_pool_opt = can_fuse_final_pool.then_some((d_mrl, do_l2_norm, pool_out_dev_ptr));
        let tok_to_unique_copy = if self.num_layers > 0 {
            factor_l0_opt.map(|p| push_in_u32(&p.tok_to_unique)).transpose()?
        } else {
            None
        };
        let factor_l0_layer0 = factor_l0_opt
            .filter(|_| self.num_layers > 0)
            .map(|p| (p.unique_ids.len(), self.scratch.aux_tok_to_unique_bda));

        let weights_elems = if capture_rerank_weights {
            self.n_heads * kv_len
        } else {
            0
        };
        let weights_bytes = weights_elems * 4;
        let out_weights_host_off = align_up_u64(out_bytes as u64, 256) as usize;
        let vram_prefix_meta = if prefix_cache_inject.is_some() {
            self.vram_prefix_cache.as_ref().map(|p| {
                (
                    p.id,
                    p.prefix_len,
                    p.buf.ptr,
                    p.v_offset_in_layer,
                    p.layer_stride_bytes,
                )
            })
        } else {
            None
        };
        let needs_per_layer_io = prefix_cache_capture.is_some()
            || (prefix_cache_inject.is_some() && vram_prefix_meta.is_none());
        let is_chunked_causal = allow_causal_chunking
            && !f32_in
            && self.num_layers > 0
            && seq_len > CUDA_CAUSAL_CHUNK_TOKENS
            && mask_type == 0
            && !collect_profile
            && !needs_per_layer_io
            && !capture_rerank_weights
            && q_pos_opt.is_none()
            && kv_blocked_opt.is_none()
            && doc_span_opt.is_none()
            && pool_indices_opt.is_none()
            && factor_l0_opt.is_none()
            && !l1_collapsed_multi;
        let bf16_staging_dev_ptr = if is_chunked_causal || f32_in {
            0
        } else {
            self.scratch.pooled_bda
        };
        let input_f32_dev_ptr = self.scratch.x_bda;

        let issue_h2d = |stream: CUstream| -> Result<(), GeruError> {
            // SAFETY: All `io_in_pinned` offsets were bounds-checked at staging time and corresponding device scratch buffers cover `len_b` bytes.
            unsafe {
                let dst = if self.num_layers == 0 || is_chunked_causal || f32_in {
                    self.scratch.x_bda
                } else {
                    bf16_staging_dev_ptr
                };
                if !x_preloaded_to_x_bda {
                    if let Some((off, len_b)) = tok_ids_copy {
                        self.ctx.check_driver_rc(
                            (api.cu_memcpy_htod_async)(
                                self.scratch.aux_token_ids_bda,
                                self.io_in_pinned.ptr.add(off) as *const c_void,
                                len_b,
                                stream,
                            ),
                            "cuMemcpyHtoDAsync(token_ids)",
                        )
                        .map_err(GeruError::Custom)?;
                        if let Some(ref vbuf) = self.vocab_vram_buf {
                            let m_in_u32 = in_bf16_tokens as u32;
                            let d_u32 = self.d_model as u32;
                            let vrows_u32 = self.vocab_rows as u32;
                            let gather_flags =
                                if self.num_layers == 0 || is_chunked_causal || f32_in {
                                    1u32
                                } else {
                                    0u32
                                };
                            let mut gp = (
                                vbuf.ptr,
                                self.scratch.aux_token_ids_bda,
                                dst,
                                m_in_u32,
                                d_u32,
                                vrows_u32,
                                gather_flags,
                            );
                            let mut gprm: [*mut c_void; 7] = [
                                &mut gp.0 as *mut _ as *mut c_void,
                                &mut gp.1 as *mut _ as *mut c_void,
                                &mut gp.2 as *mut _ as *mut c_void,
                                &mut gp.3 as *mut _ as *mut c_void,
                                &mut gp.4 as *mut _ as *mut c_void,
                                &mut gp.5 as *mut _ as *mut c_void,
                                &mut gp.6 as *mut _ as *mut c_void,
                            ];
                            Self::launch_kernel_with_err(
                                &self.last_launch_err,
                                api,
                                self.ctx.fns.vocab_gather_bf16_to_x,
                                m_in_u32,
                                1,
                                CUDA_VOCAB_GATHER_THREADS,
                                stream,
                                &mut gprm,
                            );
                        }
                    } else if self.num_layers > 0 || f32_in {
                        self.ctx.check_driver_rc(
                            (api.cu_memcpy_htod_async)(
                                dst,
                                self.io_in_pinned.ptr as *const c_void,
                                in_bf16_tokens * self.d_model * in_elem_bytes,
                                stream,
                            ),
                            if f32_in {
                                "cuMemcpyHtoDAsync(f32)"
                            } else {
                                "cuMemcpyHtoDAsync(bf16)"
                            },
                        )
                        .map_err(GeruError::Custom)?;
                    }
                }
                if f32_in {
                    if let Some((off, len_b)) = tt_ids_copy {
                        self.ctx.check_driver_rc(
                            (api.cu_memcpy_htod_async)(
                                self.scratch.aux_tok_to_unique_bda,
                                self.io_in_pinned.ptr.add(off) as *const c_void,
                                len_b,
                                stream,
                            ),
                            "cuMemcpyHtoDAsync(tt_ids)",
                        )
                        .map_err(GeruError::Custom)?;
                    }
                    if self.meta.position_embd_bda != 0 || self.meta.token_types_bda != 0 {
                        let aux = self.ctx.aux_fns().map_err(GeruError::Custom)?;
                        Self::launch_add_pos_token_type_embd_raw(
                            &self.last_launch_err,
                            api,
                            aux.add_pos_token_type_embd,
                            &self.meta,
                            self.d_model,
                            stream,
                            self.scratch.x_bda,
                            tt_ids_ptr,
                            seq_len as u32,
                            pos_offset as u32,
                        );
                    }
                    if self.has_token_embd_norm {
                        let aux = self.ctx.aux_fns().map_err(GeruError::Custom)?;
                        let mut lnp = (
                            self.scratch.x_bda,
                            0u64,
                            self.meta.token_embd_norm_bda,
                            self.meta.token_embd_norm_bias_bda,
                            self.scratch.x_bda,
                            0u64,
                            seq_len as u32,
                            self.d_model as u32,
                            self.eps,
                            4u32,
                        );
                        let mut ln_prm: [*mut c_void; 10] = [
                            &mut lnp.0 as *mut _ as *mut c_void,
                            &mut lnp.1 as *mut _ as *mut c_void,
                            &mut lnp.2 as *mut _ as *mut c_void,
                            &mut lnp.3 as *mut _ as *mut c_void,
                            &mut lnp.4 as *mut _ as *mut c_void,
                            &mut lnp.5 as *mut _ as *mut c_void,
                            &mut lnp.6 as *mut _ as *mut c_void,
                            &mut lnp.7 as *mut _ as *mut c_void,
                            &mut lnp.8 as *mut _ as *mut c_void,
                            &mut lnp.9 as *mut _ as *mut c_void,
                        ];
                        Self::launch_kernel_with_err(
                            &self.last_launch_err,
                            api,
                            aux.layernorm_quant_i8,
                            seq_len as u32,
                            1,
                            256,
                            stream,
                            &mut ln_prm,
                        );
                    }
                }
                if let Some((off, len_b)) = q_pos_copy {
                    self.ctx.check_driver_rc(
                        (api.cu_memcpy_htod_async)(
                            self.scratch.aux_q_pos_bda,
                            self.io_in_pinned.ptr.add(off) as *const c_void,
                            len_b,
                            stream,
                        ),
                        "cuMemcpyHtoDAsync(q_pos)",
                    )
                    .map_err(GeruError::Custom)?;
                }
                if let Some((off, len_b)) = kv_blk_copy {
                    self.ctx.check_driver_rc(
                        (api.cu_memcpy_htod_async)(
                            self.scratch.aux_kv_blocked_bda,
                            self.io_in_pinned.ptr.add(off) as *const c_void,
                            len_b,
                            stream,
                        ),
                        "cuMemcpyHtoDAsync(kv_blk)",
                    )
                    .map_err(GeruError::Custom)?;
                }
                if let Some((off, len_b)) = doc_sp_copy {
                    self.ctx.check_driver_rc(
                        (api.cu_memcpy_htod_async)(
                            self.scratch.aux_doc_span_bda,
                            self.io_in_pinned.ptr.add(off) as *const c_void,
                            len_b,
                            stream,
                        ),
                        "cuMemcpyHtoDAsync(doc_span)",
                    )
                    .map_err(GeruError::Custom)?;
                }
                if let Some((off, len_b)) = pool_idx_copy {
                    self.ctx.check_driver_rc(
                        (api.cu_memcpy_htod_async)(
                            self.scratch.aux_pool_indices_bda,
                            self.io_in_pinned.ptr.add(off) as *const c_void,
                            len_b,
                            stream,
                        ),
                        "cuMemcpyHtoDAsync(pool_idx)",
                    )
                    .map_err(GeruError::Custom)?;
                }
                if let Some((off, len_b)) = target_idx_copy {
                    self.ctx.check_driver_rc(
                        (api.cu_memcpy_htod_async)(
                            self.scratch.aux_target_idx_bda,
                            self.io_in_pinned.ptr.add(off) as *const c_void,
                            len_b,
                            stream,
                        ),
                        "cuMemcpyHtoDAsync(target_idx)",
                    )
                    .map_err(GeruError::Custom)?;
                }
                if let Some((off, len_b)) = q_slice_pos_copy {
                    self.ctx.check_driver_rc(
                        (api.cu_memcpy_htod_async)(
                            self.scratch.aux_q_slice_pos_bda,
                            self.io_in_pinned.ptr.add(off) as *const c_void,
                            len_b,
                            stream,
                        ),
                        "cuMemcpyHtoDAsync(q_slice_pos)",
                    )
                    .map_err(GeruError::Custom)?;
                }
                if let Some((off, len_b)) = tok_to_unique_copy {
                    self.ctx.check_driver_rc(
                        (api.cu_memcpy_htod_async)(
                            self.scratch.aux_tok_to_unique_bda,
                            self.io_in_pinned.ptr.add(off) as *const c_void,
                            len_b,
                            stream,
                        ),
                        "cuMemcpyHtoDAsync(tok_to_unique)",
                    )
                    .map_err(GeruError::Custom)?;
                }
            }
            Ok(())
        };

        let d2h_out_ptr = self.io_out_pinned.ptr;
        let d2h_pooled_bda = self.scratch.pooled_bda;
        let d2h_weights_bda = self.scratch.aux_attn_weights_bda;
        let d2h_ctx = &ctx_keep;
        let issue_d2h = |stream: CUstream| -> Result<(), GeruError> {
            // SAFETY: `io_out_pinned` covers `out_bytes` (+ `weights_bytes` at `out_weights_host_off`) and stays pinned through stream sync.
            unsafe {
                if !use_mapped_out {
                    d2h_ctx
                        .check_driver_rc(
                            (api.cu_memcpy_dtoh_async)(
                                d2h_out_ptr as *mut c_void,
                                d2h_pooled_bda,
                                out_bytes,
                                stream,
                            ),
                            "cuMemcpyDtoHAsync(pooled)",
                        )
                        .map_err(GeruError::Custom)?;
                }
                if capture_rerank_weights && weights_bytes > 0 {
                    d2h_ctx
                        .check_driver_rc(
                            (api.cu_memcpy_dtoh_async)(
                                d2h_out_ptr.add(out_weights_host_off) as *mut c_void,
                                d2h_weights_bda,
                                weights_bytes,
                                stream,
                            ),
                            "cuMemcpyDtoHAsync(attn_weights)",
                        )
                        .map_err(GeruError::Custom)?;
                }
            }
            Ok(())
        };

        let is_autohybrid_graphable = !self.is_resident
            && self.nvme_stream_layers == 0
            && !self.pinned_overflow_layers.is_empty()
            && self.transfer_ring.is_some()
            && self.pinned_layers < self.num_layers
            && self.pinned_overflow_layers.len() >= self.overflow_layer_indices.len()
            && seq_len <= CUDA_CAUSAL_CHUNK_TOKENS
            && (self.pinned_layers > 0
                || self.overflow_layer_indices.len() <= self.stream_slots.max(1));
        let can_graph = (self.is_resident || is_autohybrid_graphable)
            && !collect_profile
            && !needs_per_layer_io
            && !is_chunked_causal
            && self.num_layers > 0;
        let mut dma_ns_per_layer = std::mem::take(&mut self.host_dma_ns_scratch);
        dma_ns_per_layer.resize(self.num_layers, 0.0);
        dma_ns_per_layer.fill(0.0);
        let mut nvme_wait_ns_per_layer = std::mem::take(&mut self.host_nvme_ns_scratch);
        nvme_wait_ns_per_layer.resize(self.num_layers, 0.0);
        nvme_wait_ns_per_layer.fill(0.0);
        let mut ungraphed_wall_us: Option<f64> = None;
        let mut ungraphed_nvml_snap: Option<crate::gpu::vk_sys::NvmlTelemetrySnapshot> = None;
        let mut ungraphed_sm_clk: Option<u32> = None;
        self.last_pass_per_layer_syncs = 0;
        self.clear_launch_error();
        if self.needs_aux_for_pass(seq_len) {
            let _ = self.ctx.aux_fns().map_err(GeruError::Custom)?;
        }

        if self.num_layers == 0 {
            if tok_ids_copy.is_some() || f32_in {
                issue_h2d(self.stream_compute)?;
            } else {
                let n_bf16 = seq_len * self.d_model;
                // SAFETY: `io_in_pinned` was staged with `n_bf16` initialized `u16` BF16 elements (aligned and in bounds).
                let bf16_s = unsafe { self.io_in_pinned.as_slice::<u16>(n_bf16) };
                let mut f32_tmp = vec![0.0f32; n_bf16];
                for (i, &h) in bf16_s.iter().enumerate() {
                    f32_tmp[i] = f32::from_bits((h as u32) << 16);
                }
                self.ctx.check_driver_rc(
                    // SAFETY: `f32_tmp` covers `n_bf16 * 4` bytes and `stream_compute` syncs right below before `f32_tmp` drops.
                    unsafe {
                        (api.cu_memcpy_htod_async)(
                            input_f32_dev_ptr,
                            f32_tmp.as_ptr() as *const c_void,
                            n_bf16 * 4,
                            self.stream_compute,
                        )
                    },
                    "cuMemcpyHtoDAsync(l0)",
                )
                .and_then(|()| {
                    self.ctx.check_driver_rc(
                        // SAFETY: Synchronize before dropping `f32_tmp`.
                        unsafe { (api.cu_stream_synchronize)(self.stream_compute) },
                        "cuStreamSynchronize(l0_h2d)",
                    )
                })
                .map_err(|e| {
                    // SAFETY: Drain `stream_compute` on error so `f32_tmp` is not read after drop.
                    unsafe {
                        let _ = (api.cu_stream_synchronize)(self.stream_compute);
                    }
                    GeruError::Custom(e)
                })?;
                if let Some((off, len_b)) = pool_idx_copy {
                    self.ctx.check_driver_rc(
                        // SAFETY: `off + len_b <= io_in_pinned.bytes` and `aux_pool_indices_bda` is sized for `len_b`.
                        unsafe {
                            (api.cu_memcpy_htod_async)(
                                self.scratch.aux_pool_indices_bda,
                                self.io_in_pinned.ptr.add(off) as *const c_void,
                                len_b,
                                self.stream_compute,
                            )
                        },
                        "cuMemcpyHtoDAsync(pool_idx_l0)",
                    )
                    .map_err(GeruError::Custom)?;
                }
            }
            self.dispatch_pool_norm_l2(
                self.stream_compute,
                seq_len,
                pool_idx_ptr,
                pool_out_dev_ptr,
                pool_num_items,
                pool_code,
                d_mrl,
                do_l2_norm,
                false,
                &mut dispatch_tel.as_mut(),
            );
            self.take_launch_error()?;
            issue_d2h(self.stream_compute)?;
            self.ctx
                .check_driver_rc(
                    // SAFETY: Drain L0 pool/D2H copy before reading `io_out_pinned`.
                    unsafe { (api.cu_stream_synchronize)(self.stream_compute) },
                    "cuStreamSynchronize(l0)",
                )
                .map_err(GeruError::Custom)?;
        } else if can_graph {
            let pinned = if self.is_resident {
                self.num_layers
            } else {
                self.pinned_layers.min(self.num_layers)
            };
            let slots = self.stream_slots.max(1);
            let ram_layers = if self.is_resident {
                0
            } else {
                self.pinned_overflow_layers
                    .len()
                    .min(self.overflow_layer_indices.len())
            };
            let autohybrid_dma_bytes: u64 = if !self.is_resident {
                self.overflow_layer_indices
                    .iter()
                    .map(|&l| self.layer_plans[l].byte_len)
                    .sum()
            } else {
                0
            };
            let eff_p_target = l1_target.single_target().map(|p_t| {
                self.host_aux_u32
                    .get(p_t)
                    .filter(|_| q_pos_ptr != 0)
                    .copied()
                    .unwrap_or(p_t as u32)
            });
            let gkey = CudaGraphKey {
                seq_len,
                kv_len,
                kv_stride,
                kv_write_offset,
                pos_offset,
                mask_type,
                pool_code,
                pool_num_items,
                mrl_dim: self.mrl_dim,
                has_output_norm: self.has_output_norm,
                do_l2_norm,
                capture_rerank_weights,
                n1_target_opt: l1_target.single_target(),
                eff_p_target,
                l1_multi_count: if l1_collapsed_multi { pool_num_items } else { 0 },
                factor_l0_u: factor_l0_layer0.map(|(u, _)| u),
                aux_q_pos_len: q_pos_opt.map_or(0, |s| s.len()),
                aux_kv_blocked_len: kv_blocked_opt.map_or(0, |s| s.len()),
                aux_doc_span_len: doc_span_opt.map_or(0, |s| s.len()),
                aux_pool_idx_len: pool_indices_opt.map_or(0, |s| s.len()),
                imma_per_row: self.effective_imma_per_row(),
                use_gpu_vocab_gather,
                x_preloaded_to_x_bda,
                disable_streamk: {
                    #[cfg(test)]
                    {
                        tests::DISABLE_STREAMK.load(std::sync::atomic::Ordering::Relaxed)
                    }
                    #[cfg(not(test))]
                    {
                        false
                    }
                },
                is_resident: self.is_resident,
                pinned_layers: pinned,
                pinned_ram_layers: ram_layers,
                stream_slots: self.stream_slots,
                prefix_cache_id: vram_prefix_meta.map_or(0, |m| m.0),
                prefix_len: vram_prefix_meta.map_or(0, |m| m.1),
                has_token_type_ids: tt_ids_copy.is_some(),
            };
            let split_autohybrid = !self.is_resident && ram_layers > slots;
            let first_stream_idx = if self.is_resident {
                self.num_layers
            } else {
                self.overflow_layer_indices
                    .first()
                    .copied()
                    .unwrap_or(self.num_layers)
            };
            let hit_pos = self.graph_cache.iter().position(|(k, _)| *k == gkey);
            let (cached_exec, cached_tail_fused, cached_covers_full_pass, did_capture) =
                if let Some(pos) = hit_pos {
                    let entry = self.graph_cache.remove(pos).unwrap();
                    let meta = (
                        entry.1.exec,
                        entry.1.tail_attn_norm_fused,
                        entry.1.covers_full_pass,
                        false,
                    );
                    self.graph_cache.push_back(entry);
                    self.graph_cache_hits += 1;
                    meta
                } else {
                self.ctx.check_driver_rc(
                    // SAFETY: Begin thread-local graph capture on idle `self.stream_compute`.
                    unsafe {
                        (api.cu_stream_begin_capture)(
                            self.stream_compute,
                            CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                        )
                    },
                    "cuStreamBeginCapture_v2",
                )
                .map_err(GeruError::Custom)?;

                let mut dma_forked = false;
                let mut dma_joined = false;
                let mut captured_tail_fused = false;
                let cap_res = (|| -> Result<(), GeruError> {
                    if !split_autohybrid {
                        issue_h2d(self.stream_compute)?;
                    }
                    if !self.is_resident && !split_autohybrid {
                        let ring = self.transfer_ring.as_ref().unwrap();
                        // Graph capture invariant: fork `stream_dma` from `stream_compute` via `fork_event`
                        // and re-join via `join_event` before `cuStreamEndCapture`, keeping multi-stream nodes inside one graph.
                        self.ctx.check_driver_rc(
                            // SAFETY: `ring.fork_event` and `self.stream_compute` are valid handles in capture mode.
                            unsafe { (api.cu_event_record)(ring.fork_event, self.stream_compute) },
                            "cuEventRecord(autohybrid_fork)",
                        )
                        .map_err(GeruError::Custom)?;
                        self.ctx.check_driver_rc(
                            // SAFETY: `self.stream_dma` waits on `fork_event` so both streams belong to the same capture graph.
                            unsafe {
                                (api.cu_stream_wait_event)(self.stream_dma, ring.fork_event, 0)
                            },
                            "cuStreamWaitEvent(fork->dma)",
                        )
                        .map_err(GeruError::Custom)?;
                        dma_forked = true;
                        let pre_k = slots.min(ram_layers);
                        for s in 0..pre_k {
                            let l_idx = self.overflow_layer_indices[s];
                            let voff = ring.ring_vram_offset + (s as u64) * ring.slot_stride;
                            let len = self.layer_plans[l_idx].byte_len as usize;
                            self.ctx.check_driver_rc(
                                // SAFETY: `pinned_overflow_layers[s]` covers `len` pinned bytes; `voff + len` is inside `layers_buf`.
                                unsafe {
                                    (api.cu_memcpy_htod_async)(
                                        self.layers_buf.ptr + voff,
                                        self.pinned_overflow_layers[s].ptr as *const c_void,
                                        len,
                                        self.stream_dma,
                                    )
                                },
                                "cuMemcpyHtoDAsync(autohybrid_preupload)",
                            )
                            .map_err(GeruError::Custom)?;
                            self.ctx.check_driver_rc(
                                // SAFETY: `vram_dma_done_events[s]` and `self.stream_dma` are live handles in the capture graph.
                                unsafe {
                                    (api.cu_event_record)(
                                        ring.vram_dma_done_events[s],
                                        self.stream_dma,
                                    )
                                },
                                "cuEventRecord(vram_dma_done_pre)",
                            )
                            .map_err(GeruError::Custom)?;
                        }
                    }

                    let mut attn_norm_fused = false;
                    let mut pool_fused = false;
                    let cap_layers_end = if split_autohybrid {
                        first_stream_idx
                    } else {
                        self.num_layers
                    };
                    for l_idx in 0..cap_layers_end {
                        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::LayerForward);
                        crate::diagnostics::set_layer(l_idx.min(u16::MAX as usize) as u16);
                        crate::diagnostics::set_op(crate::diagnostics::ExecOp::GpuSubmit);
                        let is_pinned_l = self.is_resident || self.layer_is_pinned[l_idx];
                        let w_ptr = if is_pinned_l {
                            self.layers_buf.ptr
                                + self.layer_plans[l_idx].pinned_vram_offset.unwrap_or(0)
                        } else {
                            let stream_idx = self.layer_stream_idx[l_idx]
                                .expect("overflow layer must have stream_idx");
                            let v_slot = stream_idx % slots;
                            let ring = self.transfer_ring.as_ref().unwrap();
                            self.ctx.check_driver_rc(
                                // SAFETY: Wait for DMA completion of `v_slot` before compute reads its weights.
                                unsafe {
                                    (api.cu_stream_wait_event)(
                                        self.stream_compute,
                                        ring.vram_dma_done_events[v_slot],
                                        0,
                                    )
                                },
                                "cuStreamWaitEvent(vram_dma_done->compute)",
                            )
                            .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                            self.layers_buf.ptr
                                + ring.ring_vram_offset
                                + (v_slot as u64) * ring.slot_stride
                        };
                        let is_final = l_idx + 1 == self.num_layers;
                        let (next_fused, p_fused) = self.record_graphed_layer_step(
                            l_idx,
                            w_ptr,
                            seq_len,
                            kv_len,
                            kv_stride,
                            kv_write_offset,
                            pos_offset,
                            q_pos_ptr,
                            kv_blk_ptr,
                            doc_sp_ptr,
                            mask_type,
                            l1_target,
                            capture_rerank_weights,
                            factor_l0_layer0,
                            bf16_staging_dev_ptr,
                            attn_norm_fused,
                            final_pool_opt,
                            vram_prefix_meta,
                        );
                        attn_norm_fused = next_fused;
                        if is_final {
                            pool_fused = p_fused;
                        }
                        if !is_pinned_l {
                            let stream_idx = self.layer_stream_idx[l_idx]
                                .expect("overflow layer must have stream_idx");
                            let v_slot = stream_idx % slots;
                            if let Some(next_s) = stream_idx
                                .checked_add(slots)
                                .filter(|&ns| ns < ram_layers)
                            {
                                let ring = self.transfer_ring.as_ref().unwrap();
                                self.ctx.check_driver_rc(
                                    // SAFETY: Signal DMA stream that `v_slot` weights are done on `stream_compute`.
                                    unsafe {
                                        (api.cu_event_record)(
                                            ring.compute_done_events[v_slot],
                                            self.stream_compute,
                                        )
                                    },
                                    "cuEventRecord(compute_done)",
                                )
                                .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                                let next_l = self.overflow_layer_indices[next_s];
                                let next_len = self.layer_plans[next_l].byte_len as usize;
                                let voff =
                                    ring.ring_vram_offset + (v_slot as u64) * ring.slot_stride;
                                self.ctx.check_driver_rc(
                                    // SAFETY: Ensure DMA waits for `compute_done_events[v_slot]` before overwriting `v_slot`.
                                    unsafe {
                                        (api.cu_stream_wait_event)(
                                            self.stream_dma,
                                            ring.compute_done_events[v_slot],
                                            0,
                                        )
                                    },
                                    "cuStreamWaitEvent(compute_done->dma)",
                                )
                                .map_err(|e| GeruError::Custom(format!("{e} (layer={next_l})")))?;
                                self.ctx.check_driver_rc(
                                    // SAFETY: `pinned_overflow_layers[next_s]` covers `next_len` pinned bytes; `voff + next_len` fits in `layers_buf`.
                                    unsafe {
                                        (api.cu_memcpy_htod_async)(
                                            self.layers_buf.ptr + voff,
                                            self.pinned_overflow_layers[next_s].ptr as *const c_void,
                                            next_len,
                                            self.stream_dma,
                                        )
                                    },
                                    "cuMemcpyHtoDAsync(autohybrid_next)",
                                )
                                .map_err(|e| GeruError::Custom(format!("{e} (layer={next_l})")))?;
                                self.ctx.check_driver_rc(
                                    // SAFETY: Record DMA completion on `v_slot` for the compute stream.
                                    unsafe {
                                        (api.cu_event_record)(
                                            ring.vram_dma_done_events[v_slot],
                                            self.stream_dma,
                                        )
                                    },
                                    "cuEventRecord(vram_dma_done_next)",
                                )
                                .map_err(|e| GeruError::Custom(format!("{e} (layer={next_l})")))?;
                            }
                        }
                    }
                    captured_tail_fused = attn_norm_fused;
                    if !split_autohybrid {
                        if !pool_fused {
                            self.dispatch_pool_norm_l2(
                                self.stream_compute,
                                seq_len,
                                pool_idx_ptr,
                                pool_out_dev_ptr,
                                pool_num_items,
                                pool_code,
                                d_mrl,
                                do_l2_norm,
                                l1_collapsed_multi,
                                &mut None,
                            );
                        }
                        issue_d2h(self.stream_compute)?;
                    }
                    if dma_forked {
                        let ring = self.transfer_ring.as_ref().unwrap();
                        self.ctx.check_driver_rc(
                            // SAFETY: Record `join_event` on `stream_dma` so capture converges onto `stream_compute`.
                            unsafe { (api.cu_event_record)(ring.join_event, self.stream_dma) },
                            "cuEventRecord(autohybrid_join)",
                        )
                        .map_err(GeruError::Custom)?;
                        self.ctx.check_driver_rc(
                            // SAFETY: Join forked `stream_dma` back into `stream_compute` before ending capture.
                            unsafe {
                                (api.cu_stream_wait_event)(self.stream_compute, ring.join_event, 0)
                            },
                            "cuStreamWaitEvent(join->compute)",
                        )
                        .map_err(GeruError::Custom)?;
                        dma_joined = true;
                    }
                    self.take_launch_error()?;
                    Ok(())
                })();

                if dma_forked && !dma_joined {
                    if let Some(ref ring) = self.transfer_ring {
                        // SAFETY: Must join `stream_dma` back into `stream_compute` even on error so `cuStreamEndCapture` can tear down cleanly.
                        unsafe {
                            let _ = (api.cu_event_record)(ring.join_event, self.stream_dma);
                            let _ =
                                (api.cu_stream_wait_event)(self.stream_compute, ring.join_event, 0);
                        }
                    }
                }
                let mut graph: CUgraph = ptr::null_mut();
                // SAFETY: Always end thread-local capture started above (`graph` receives valid handle or null).
                let end_rc =
                    unsafe { (api.cu_stream_end_capture)(self.stream_compute, &mut graph) };
                if let Err(e) = cap_res {
                    if !graph.is_null() {
                        // SAFETY: Destroy partial captured `graph` before returning error.
                        unsafe {
                            let _ = (api.cu_graph_destroy)(graph);
                        }
                    }
                    return Err(e);
                }
                self.ctx.check_driver_rc(end_rc, "cuStreamEndCapture")
                    .map_err(GeruError::Custom)?;
                let exec = match api.graph_instantiate(graph) {
                    Ok(ex) => {
                        // SAFETY: `graph` is no longer needed once instantiated.
                        unsafe {
                            let _ = (api.cu_graph_destroy)(graph);
                        }
                        self.vram_peak_dirty = true;
                        ex
                    }
                    Err(e) => {
                        // SAFETY: Destroy `graph` if instantiation fails.
                        unsafe {
                            let _ = (api.cu_graph_destroy)(graph);
                        }
                        return Err(GeruError::Custom(e));
                    }
                };
                let mut prefetched_tail_segments: Vec<CudaTailGraphSegment> = Vec::new();
                if split_autohybrid {
                    let tail_cap_res: Result<(), GeruError> = (|| {
                        let mut seg_walk_fused = captured_tail_fused;
                        let mut seg_l = first_stream_idx;
                        while seg_l < self.num_layers {
                            if self.layer_is_pinned[seg_l] {
                                let mut seg_end = seg_l + 1;
                                while seg_end < self.num_layers && self.layer_is_pinned[seg_end] {
                                    seg_end += 1;
                                }
                                let seg = self.capture_tail_segment(
                                    seg_l,
                                    seg_end,
                                    seq_len,
                                    kv_len,
                                    kv_stride,
                                    kv_write_offset,
                                    pos_offset,
                                    q_pos_ptr,
                                    kv_blk_ptr,
                                    doc_sp_ptr,
                                    mask_type,
                                    l1_target,
                                    capture_rerank_weights,
                                    factor_l0_layer0,
                                    bf16_staging_dev_ptr,
                                    seg_walk_fused,
                                    final_pool_opt,
                                    vram_prefix_meta,
                                )?;
                                seg_walk_fused = seg.out_attn_norm_fused;
                                prefetched_tail_segments.push(seg);
                                seg_l = seg_end;
                            } else {
                                seg_walk_fused = self.predict_step_next_norm_fused(
                                    seg_l,
                                    seq_len,
                                    mask_type,
                                    doc_sp_ptr,
                                    q_pos_ptr,
                                    capture_rerank_weights,
                                    l1_target,
                                );
                                seg_l += 1;
                            }
                        }
                        Ok(())
                    })();
                    if let Err(e) = tail_cap_res {
                        for seg in prefetched_tail_segments.drain(..) {
                            if !seg.exec.is_null() {
                                // SAFETY: Destroy tail segment graph handles on partial capture error.
                                unsafe {
                                    let _ = (api.cu_graph_exec_destroy)(seg.exec);
                                }
                            }
                        }
                        if !exec.is_null() {
                            // SAFETY: Destroy primary `exec` handle before propagating tail-capture failure.
                            unsafe {
                                let _ = (api.cu_graph_exec_destroy)(exec);
                            }
                        }
                        return Err(e);
                    }
                }
                if self.graph_cache.len() >= CUDA_GRAPH_CACHE_CAP {
                    if let Some((_, mut old_cached)) = self.graph_cache.pop_front() {
                        old_cached.destroy(api);
                    }
                }
                let meta = (exec, captured_tail_fused, !split_autohybrid, true);
                self.graph_cache.push_back((
                    gkey,
                    CudaCachedGraph {
                        exec,
                        tail_attn_norm_fused: captured_tail_fused,
                        covers_full_pass: !split_autohybrid,
                        tail_segments: prefetched_tail_segments,
                        sm_clock_mhz: None,
                        sm_clock_warm_sampled: false,
                    },
                ));
                self.graph_cache_captures += 1;
                self.vram_peak_dirty = true;
                meta
            };

            let t_graph = std::time::Instant::now();
            if split_autohybrid {
                // Include H2D staging inside `t_graph` so `last_graphed_pass_us` matches `t_ungraph`.
                issue_h2d(self.stream_compute)?;
            }
            if cached_covers_full_pass {
                crate::diagnostics::set_stage(crate::diagnostics::ExecStage::LayerForward);
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::GpuSubmit);
            }
            self.ctx
                .check_driver_rc(
                    // SAFETY: `cached_exec` was captured for the exact current buffer pointers/shapes and `stream_compute` is idle/ordered.
                    unsafe { (api.cu_graph_launch)(cached_exec, self.stream_compute) },
                    "cuGraphLaunch",
                )
                .map_err(GeruError::Custom)?;
            if cached_covers_full_pass {
                self.ctx
                    .check_driver_rc(
                        // SAFETY: Wait for graph replay + D2H completion before reading `io_out_pinned`.
                        unsafe { (api.cu_stream_synchronize)(self.stream_compute) },
                        "cuStreamSynchronize(graph)",
                    )
                    .map_err(GeruError::Custom)?;
                crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Pool);
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::Pool);
            } else {
                self.flush_wddm_stream_nonblocking(self.stream_compute)?;
                {
                    let ring = self.transfer_ring.as_ref().unwrap();
                    let pre_k = slots.min(ram_layers);
                    for s in 0..pre_k {
                        let l_idx = self.overflow_layer_indices[s];
                        let voff = ring.ring_vram_offset + (s as u64) * ring.slot_stride;
                        let len = self.layer_plans[l_idx].byte_len as usize;
                        self.ctx.check_driver_rc(
                            // SAFETY: `pinned_overflow_layers[s]` covers `len` pinned bytes and `voff + len` fits in `layers_buf`.
                            unsafe {
                                (api.cu_memcpy_htod_async)(
                                    self.layers_buf.ptr + voff,
                                    self.pinned_overflow_layers[s].ptr as *const c_void,
                                    len,
                                    self.stream_dma,
                                )
                            },
                            "cuMemcpyHtoDAsync(autohybrid_split_pre)",
                        )
                        .map_err(GeruError::Custom)?;
                        self.ctx.check_driver_rc(
                            // SAFETY: Signal `vram_dma_done_events[s]` after split preupload completes on `stream_dma`.
                            unsafe {
                                (api.cu_event_record)(ring.vram_dma_done_events[s], self.stream_dma)
                            },
                            "cuEventRecord(vram_dma_done_split_pre)",
                        )
                        .map_err(GeruError::Custom)?;
                    }
                    self.flush_wddm_stream_nonblocking(self.stream_dma)?;
                }
                let mut attn_norm_fused = cached_tail_fused;
                let mut pool_fused = false;
                let mut l_idx = first_stream_idx;
                while l_idx < self.num_layers {
                    crate::diagnostics::set_stage(crate::diagnostics::ExecStage::LayerForward);
                    crate::diagnostics::set_layer(l_idx.min(u16::MAX as usize) as u16);
                    crate::diagnostics::set_op(crate::diagnostics::ExecOp::GpuSubmit);
                    if self.layer_is_pinned[l_idx] {
                        let cached_seg = self.graph_cache.back().and_then(|(_, e)| {
                            e.tail_segments
                                .iter()
                                .find(|s| s.start_layer == l_idx && s.in_attn_norm_fused == attn_norm_fused)
                                .map(|s| {
                                    (s.end_layer, s.exec, s.out_attn_norm_fused, s.out_pool_fused)
                                })
                        });
                        let (seg_end, seg_exec, seg_out_fused, seg_out_pool) =
                            if let Some(hit) = cached_seg {
                                hit
                            } else {
                                let mut seg_end = l_idx + 1;
                                while seg_end < self.num_layers && self.layer_is_pinned[seg_end] {
                                    seg_end += 1;
                                }
                                let seg = self.capture_tail_segment(
                                    l_idx,
                                    seg_end,
                                    seq_len,
                                    kv_len,
                                    kv_stride,
                                    kv_write_offset,
                                    pos_offset,
                                    q_pos_ptr,
                                    kv_blk_ptr,
                                    doc_sp_ptr,
                                    mask_type,
                                    l1_target,
                                    capture_rerank_weights,
                                    factor_l0_layer0,
                                    bf16_staging_dev_ptr,
                                    attn_norm_fused,
                                    final_pool_opt,
                                    vram_prefix_meta,
                                )?;
                                self.vram_peak_dirty = true;
                                let hit = (
                                    seg.end_layer,
                                    seg.exec,
                                    seg.out_attn_norm_fused,
                                    seg.out_pool_fused,
                                );
                                if let Some((_, active_cached)) = self.graph_cache.back_mut() {
                                    active_cached.tail_segments.push(seg);
                                } else {
                                    // SAFETY: Destroy unattached `seg.exec` before returning error.
                                    unsafe {
                                        let _ = (api.cu_graph_exec_destroy)(seg.exec);
                                    }
                                    return Err(GeruError::Custom(
                                        "active graph cache entry missing for tail segment".to_string(),
                                    ));
                                }
                                hit
                            };
                        self.ctx
                            .check_driver_rc(
                                // SAFETY: `seg_exec` is an instantiated graph for this tail segment on `stream_compute`.
                                unsafe { (api.cu_graph_launch)(seg_exec, self.stream_compute) },
                                "cuGraphLaunch(tail_seg)",
                            )
                            .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                        self.flush_wddm_stream_nonblocking(self.stream_compute)?;
                        attn_norm_fused = seg_out_fused;
                        if seg_end == self.num_layers {
                            pool_fused = seg_out_pool;
                        }
                        l_idx = seg_end;
                        continue;
                    }
                    let stream_idx = self.layer_stream_idx[l_idx]
                        .expect("overflow layer must have stream_idx");
                    let v_slot = stream_idx % slots;
                    let w_ptr = {
                        let ring = self.transfer_ring.as_ref().unwrap();
                        self.ctx.check_driver_rc(
                            // SAFETY: Wait for DMA completion of `v_slot` before compute consumes it.
                            unsafe {
                                (api.cu_stream_wait_event)(
                                    self.stream_compute,
                                    ring.vram_dma_done_events[v_slot],
                                    0,
                                )
                            },
                            "cuStreamWaitEvent(vram_dma_done->compute_split)",
                        )
                        .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                        self.layers_buf.ptr
                            + ring.ring_vram_offset
                            + (v_slot as u64) * ring.slot_stride
                    };
                    let is_final = l_idx + 1 == self.num_layers;
                    let (next_fused, p_fused) = self.record_graphed_layer_step(
                        l_idx,
                        w_ptr,
                        seq_len,
                        kv_len,
                        kv_stride,
                        kv_write_offset,
                        pos_offset,
                        q_pos_ptr,
                        kv_blk_ptr,
                        doc_sp_ptr,
                        mask_type,
                        l1_target,
                        capture_rerank_weights,
                        factor_l0_layer0,
                        bf16_staging_dev_ptr,
                        attn_norm_fused,
                        final_pool_opt,
                        vram_prefix_meta,
                    );
                    attn_norm_fused = next_fused;
                    if is_final {
                        pool_fused = p_fused;
                    }
                    if let Some(next_s) = stream_idx
                        .checked_add(slots)
                        .filter(|&ns| ns < ram_layers)
                    {
                        let ring = self.transfer_ring.as_ref().unwrap();
                        self.ctx.check_driver_rc(
                            // SAFETY: Signal `stream_dma` that compute finished consuming `v_slot`.
                            unsafe {
                                (api.cu_event_record)(
                                    ring.compute_done_events[v_slot],
                                    self.stream_compute,
                                )
                            },
                            "cuEventRecord(compute_done_split)",
                        )
                        .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                        self.flush_wddm_stream_nonblocking(self.stream_compute)?;
                        let next_l = self.overflow_layer_indices[next_s];
                        let next_len = self.layer_plans[next_l].byte_len as usize;
                        let voff = ring.ring_vram_offset + (v_slot as u64) * ring.slot_stride;
                        self.ctx.check_driver_rc(
                            // SAFETY: Wait on `compute_done_events[v_slot]` before overwriting `v_slot`.
                            unsafe {
                                (api.cu_stream_wait_event)(
                                    self.stream_dma,
                                    ring.compute_done_events[v_slot],
                                    0,
                                )
                            },
                            "cuStreamWaitEvent(compute_done->dma_split)",
                        )
                        .map_err(|e| GeruError::Custom(format!("{e} (layer={next_l})")))?;
                        self.ctx.check_driver_rc(
                            // SAFETY: `pinned_overflow_layers[next_s]` covers `next_len` pinned bytes and `voff + next_len` fits in `layers_buf`.
                            unsafe {
                                (api.cu_memcpy_htod_async)(
                                    self.layers_buf.ptr + voff,
                                    self.pinned_overflow_layers[next_s].ptr as *const c_void,
                                    next_len,
                                    self.stream_dma,
                                )
                            },
                            "cuMemcpyHtoDAsync(autohybrid_split_next)",
                        )
                        .map_err(|e| GeruError::Custom(format!("{e} (layer={next_l})")))?;
                        self.ctx.check_driver_rc(
                            // SAFETY: Record DMA completion on `v_slot` for downstream `stream_compute` waits.
                            unsafe {
                                (api.cu_event_record)(
                                    ring.vram_dma_done_events[v_slot],
                                    self.stream_dma,
                                )
                            },
                            "cuEventRecord(vram_dma_done_split_next)",
                        )
                        .map_err(|e| GeruError::Custom(format!("{e} (layer={next_l})")))?;
                        self.flush_wddm_stream_nonblocking(self.stream_dma)?;
                    }
                    l_idx += 1;
                }
                crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Pool);
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::Pool);
                if !pool_fused {
                    self.dispatch_pool_norm_l2(
                        self.stream_compute,
                        seq_len,
                        pool_idx_ptr,
                        pool_out_dev_ptr,
                        pool_num_items,
                        pool_code,
                        d_mrl,
                        do_l2_norm,
                        l1_collapsed_multi,
                        &mut None,
                    );
                }
                issue_d2h(self.stream_compute)?;
                self.take_launch_error()?;
                self.ctx
                    .check_driver_rc(
                        // SAFETY: Synchronize split-graph compute and D2H output copies before returning host slice.
                        unsafe { (api.cu_stream_synchronize)(self.stream_compute) },
                        "cuStreamSynchronize(graph_split)",
                    )
                    .map_err(GeruError::Custom)?;
            }
            if !self.is_resident {
                self.dma_bytes_transferred += autohybrid_dma_bytes;
            }
            let graphed_us = t_graph.elapsed().as_secs_f64() * 1e6;
            let graphed_sm_clk = if let Some((_, active_cached)) = self.graph_cache.back_mut() {
                if did_capture {
                    let sampled = self
                        .ctx
                        .nvml
                        .as_ref()
                        .and_then(|n| n.query_sm_clock_mhz())
                        .filter(|&m| m >= 100);
                    active_cached.sm_clock_mhz = sampled;
                    sampled
                } else if !active_cached.sm_clock_warm_sampled {
                    let sampled = self
                        .ctx
                        .nvml
                        .as_ref()
                        .and_then(|n| n.query_sm_clock_mhz())
                        .filter(|&m| m >= 100);
                    active_cached.sm_clock_mhz = sampled.or(active_cached.sm_clock_mhz);
                    active_cached.sm_clock_warm_sampled = true;
                    active_cached.sm_clock_mhz
                } else if crate::telemetry::is_telemetry_enabled() || self.force_shader_clock {
                    let sampled = self
                        .ctx
                        .nvml
                        .as_ref()
                        .and_then(|n| n.query_sm_clock_mhz())
                        .filter(|&m| m >= 100);
                    active_cached.sm_clock_mhz = sampled.or(active_cached.sm_clock_mhz);
                    active_cached.sm_clock_mhz
                } else {
                    active_cached.sm_clock_mhz
                }
            } else {
                None
            };
            self.last_graphed_pass_us = Some((seq_len, graphed_us, graphed_sm_clk));
        } else if !needs_per_layer_io {
            // Unified ungraphed execution for:
            // - resident profiled passes
            // - 512t chunked causal prefill (2048t-32768t)
            // - 3-tier AutoHybrid / bounded-VRAM layer streaming (`stream_dma` || `stream_compute`)
            let pre_ungraph_sm_clk = if collect_profile {
                self.ctx
                    .nvml
                    .as_ref()
                    .and_then(|n| n.query_sm_clock_mhz())
                    .filter(|&m| m >= 100)
            } else {
                None
            };
            let t_ungraph = if (self.is_resident || is_autohybrid_graphable) && collect_profile {
                Some(std::time::Instant::now())
            } else {
                None
            };
            let slots = self.stream_slots.max(1);
            let total_overflow = self.overflow_layer_indices.len();
            let nvme_stream_start = self.pinned_overflow_layers.len();

            if !self.is_resident && nvme_stream_start < total_overflow {
                if let Some(ref mut ring) = self.transfer_ring {
                    let h_slots = ring.host_slots.len();
                    if h_slots > 0 {
                        if let Some(ref mut nr) = self.nvme_reader {
                            for s in 0..self.nvme_in_flight.len() {
                                if self.nvme_in_flight[s] {
                                    let _ = nr.wait_read_async(&mut self.nvme_slots[s]);
                                    self.nvme_in_flight[s] = false;
                                }
                            }
                        }
                        let init_nvme = total_overflow.min(nvme_stream_start + h_slots);
                        for s_idx in nvme_stream_start..init_nvme {
                            let i = self.overflow_layer_indices[s_idx];
                            let h_idx = (s_idx - nvme_stream_start) % h_slots;
                            let plan = &self.layer_plans[i];
                            let len = plan.byte_len as usize;
                            if plan.contiguous_from_layers_region {
                                if let Some(ref mut nr) = self.nvme_reader {
                                    // SAFETY: `ring.host_slots[h_idx]` is pinned and not in flight at pass start.
                                    unsafe {
                                        nr.start_read_raw_async(
                                            plan.layers_region_start,
                                            len,
                                            ring.host_slots[h_idx].ptr,
                                            ring.host_slots[h_idx].bytes,
                                            &mut self.nvme_slots[h_idx],
                                        )
                                    }
                                    .map_err(GeruError::Custom)?;
                                    self.nvme_in_flight[h_idx] = true;
                                    continue;
                                }
                            }
                            // SAFETY: `ring.host_slots[h_idx]` covers `plan.byte_len` pinned bytes.
                            unsafe {
                                stage_layer_into_host_ptr(
                                    self.onload_repack_plans.as_deref(),
                                    &self.onload_ffn_norms,
                                    self.onload_threads,
                                    i,
                                    ring.host_slots[h_idx].ptr,
                                    plan,
                                    mmap,
                                )
                            }
                            .map_err(GeruError::Custom)?;
                            ring.host_head_pad[h_idx] = 0;
                        }
                    }
                }
            }

            if collect_profile {
                self.prof_events.record(api, self.stream_compute, boundary_base);
            }
            issue_h2d(self.stream_compute)?;
            if collect_profile {
                self.prof_events
                    .record(api, self.stream_compute, boundary_base + 1);
            }

            let h_slots = self
                .transfer_ring
                .as_ref()
                .map_or(0, |r| r.host_slots.len());
            let pure_autohybrid_ungraphed = !self.is_resident
                && self.nvme_stream_layers == 0
                && !self.pinned_overflow_layers.is_empty()
                && self.transfer_ring.is_some()
                && self.pinned_overflow_layers.len() >= total_overflow
                && total_overflow > 0;
            let ram_layers_ungraphed = if pure_autohybrid_ungraphed {
                self.pinned_overflow_layers.len().min(total_overflow)
            } else {
                0
            };
            if pure_autohybrid_ungraphed {
                self.flush_wddm_stream_nonblocking(self.stream_compute)?;
                let ring = self.transfer_ring.as_ref().unwrap();
                let pre_k = slots.min(ram_layers_ungraphed);
                for s in 0..pre_k {
                    let l_idx = self.overflow_layer_indices[s];
                    let voff = ring.ring_vram_offset + (s as u64) * ring.slot_stride;
                    let len = self.layer_plans[l_idx].byte_len as usize;
                    if collect_profile {
                        self.dma_prof_events
                            .record(api, self.stream_dma, l_idx * 2);
                    }
                    self.ctx.check_driver_rc(
                        // SAFETY: `pinned_overflow_layers[s]` covers `len` pinned bytes; `voff + len` fits in `layers_buf`.
                        unsafe {
                            (api.cu_memcpy_htod_async)(
                                self.layers_buf.ptr + voff,
                                self.pinned_overflow_layers[s].ptr as *const c_void,
                                len,
                                self.stream_dma,
                            )
                        },
                        "cuMemcpyHtoDAsync(autohybrid_ungraph_pre)",
                    )
                    .map_err(GeruError::Custom)?;
                    if collect_profile {
                        self.dma_prof_events
                            .record(api, self.stream_dma, l_idx * 2 + 1);
                    }
                    self.ctx.check_driver_rc(
                        // SAFETY: Mark preuploaded `s` slot ready on `stream_dma` for `stream_compute`.
                        unsafe {
                            (api.cu_event_record)(ring.vram_dma_done_events[s], self.stream_dma)
                        },
                        "cuEventRecord(vram_dma_done_ungraph_pre)",
                    )
                    .map_err(GeruError::Custom)?;
                    self.dma_bytes_transferred += len as u64;
                }
                self.flush_wddm_stream_nonblocking(self.stream_dma)?;
            }
            let mut next_nvme_s = total_overflow.min(nvme_stream_start + h_slots);
            if let Some(ref mut ring) = self.transfer_ring {
                ring.slot_pending.fill(false);
            }
            let mut h2d_launched = vec![false; total_overflow];
            if !self.is_resident && !pure_autohybrid_ungraphed && total_overflow > 0 {
                let pre_tier2 = slots.min(nvme_stream_start);
                for s in 0..pre_tier2 {
                    let v_slot = s % slots;
                    self.promote_overflow_layer_to_vram(
                        s,
                        v_slot,
                        nvme_stream_start,
                        h_slots,
                        collect_profile,
                        &mut nvme_wait_ns_per_layer,
                    )?;
                    h2d_launched[s] = true;
                }
            }
            let mut attn_norm_fused = false;
            let mut pool_fused = false;
            let mut wddm_last_sync = std::time::Instant::now();

            for l_idx in 0..self.num_layers {
                crate::diagnostics::set_stage(crate::diagnostics::ExecStage::LayerForward);
                crate::diagnostics::set_layer(l_idx.min(u16::MAX as usize) as u16);
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::GpuSubmit);
                if let Some((_, pfx_len, pfx_ptr, v_off, l_stride)) = vram_prefix_meta {
                    let src_k = pfx_ptr + (l_idx as u64) * l_stride;
                    self.dispatch_prefix_kv_splice(
                        self.stream_compute,
                        src_k,
                        src_k + v_off,
                        pfx_len,
                        kv_stride,
                        &mut dispatch_tel.as_mut(),
                    );
                }
                let is_pinned_l = self.is_resident || self.layer_is_pinned[l_idx];
                let w_ptr = if is_pinned_l {
                    self.layers_buf.ptr + self.layer_plans[l_idx].pinned_vram_offset.unwrap_or(0)
                } else if pure_autohybrid_ungraphed {
                    let stream_idx = self.layer_stream_idx[l_idx]
                        .expect("overflow layer must have stream_idx");
                    let v_slot = stream_idx % slots;
                    let ring = self.transfer_ring.as_ref().unwrap();
                    self.ctx.check_driver_rc(
                        // SAFETY: Ensure `v_slot` DMA upload finished before compute reads it.
                        unsafe {
                            (api.cu_stream_wait_event)(
                                self.stream_compute,
                                ring.vram_dma_done_events[v_slot],
                                0,
                            )
                        },
                        "cuStreamWaitEvent(vram_dma_done->compute)",
                    )
                    .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                    self.layers_buf.ptr
                        + ring.ring_vram_offset
                        + (v_slot as u64) * ring.slot_stride
                } else {
                    let stream_idx = self.layer_stream_idx[l_idx]
                        .expect("overflow layer must have stream_idx");
                    let v_slot = stream_idx % slots;
                    if !h2d_launched[stream_idx] {
                        self.promote_overflow_layer_to_vram(
                            stream_idx,
                            v_slot,
                            nvme_stream_start,
                            h_slots,
                            collect_profile,
                            &mut nvme_wait_ns_per_layer,
                        )
                        .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                        h2d_launched[stream_idx] = true;
                    }
                    let ring = self.transfer_ring.as_ref().unwrap();
                    self.ctx.check_driver_rc(
                        // SAFETY: Ensure NVMe/RAM DMA promotion into `v_slot` finished before compute reads it.
                        unsafe {
                            (api.cu_stream_wait_event)(
                                self.stream_compute,
                                ring.vram_dma_done_events[v_slot],
                                0,
                            )
                        },
                        "cuStreamWaitEvent(vram_dma_done->compute)",
                    )
                    .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                    self.layers_buf.ptr
                        + ring.ring_vram_offset
                        + (v_slot as u64) * ring.slot_stride
                };

                if self.record_layer_or_chunks(
                    self.stream_compute,
                    l_idx,
                    w_ptr,
                    seq_len,
                    kv_len,
                    kv_stride,
                    kv_write_offset,
                    pos_offset,
                    q_pos_ptr,
                    kv_blk_ptr,
                    doc_sp_ptr,
                    mask_type,
                    capture_rerank_weights,
                    l1_target,
                    factor_l0_layer0,
                    bf16_staging_dev_ptr,
                    &mut attn_norm_fused,
                    true,
                    is_chunked_causal,
                    final_pool_opt,
                    collect_profile,
                    clock_prof_ptr,
                    &mut dispatch_tel.as_mut(),
                    &mut wddm_last_sync,
                )? {
                    pool_fused = true;
                }

                if !is_pinned_l {
                    let stream_idx = self.layer_stream_idx[l_idx]
                        .expect("overflow layer must have stream_idx");
                    let v_slot = stream_idx % slots;
                    if pure_autohybrid_ungraphed {
                        let ring = self.transfer_ring.as_ref().unwrap();
                        if let Some(next_s) = stream_idx
                            .checked_add(slots)
                            .filter(|&ns| ns < ram_layers_ungraphed)
                        {
                            self.ctx.check_driver_rc(
                                // SAFETY: Record compute completion on `v_slot` before DMA overwrites it.
                                unsafe {
                                    (api.cu_event_record)(
                                        ring.compute_done_events[v_slot],
                                        self.stream_compute,
                                    )
                                },
                                "cuEventRecord(compute_done)",
                            )
                            .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                            self.flush_wddm_stream_nonblocking(self.stream_compute)?;
                            let next_l = self.overflow_layer_indices[next_s];
                            let next_len = self.layer_plans[next_l].byte_len as usize;
                            let voff = ring.ring_vram_offset + (v_slot as u64) * ring.slot_stride;
                            self.ctx.check_driver_rc(
                                // SAFETY: Wait for compute to finish reading `v_slot` before queueing `next_l` H2D.
                                unsafe {
                                    (api.cu_stream_wait_event)(
                                        self.stream_dma,
                                        ring.compute_done_events[v_slot],
                                        0,
                                    )
                                },
                                "cuStreamWaitEvent(compute_done->dma)",
                            )
                            .map_err(|e| GeruError::Custom(format!("{e} (layer={next_l})")))?;
                            if collect_profile {
                                self.dma_prof_events
                                    .record(api, self.stream_dma, next_l * 2);
                            }
                            self.ctx.check_driver_rc(
                                // SAFETY: `pinned_overflow_layers[next_s]` covers `next_len` pinned bytes; `voff + next_len` fits in `layers_buf`.
                                unsafe {
                                    (api.cu_memcpy_htod_async)(
                                        self.layers_buf.ptr + voff,
                                        self.pinned_overflow_layers[next_s].ptr as *const c_void,
                                        next_len,
                                        self.stream_dma,
                                    )
                                },
                                "cuMemcpyHtoDAsync(autohybrid_ungraph_next)",
                            )
                            .map_err(|e| GeruError::Custom(format!("{e} (layer={next_l})")))?;
                            if collect_profile {
                                self.dma_prof_events
                                    .record(api, self.stream_dma, next_l * 2 + 1);
                            }
                            self.ctx.check_driver_rc(
                                // SAFETY: Record DMA completion on `v_slot` for downstream `stream_compute` waits.
                                unsafe {
                                    (api.cu_event_record)(
                                        ring.vram_dma_done_events[v_slot],
                                        self.stream_dma,
                                    )
                                },
                                "cuEventRecord(vram_dma_done_ungraph_next)",
                            )
                            .map_err(|e| GeruError::Custom(format!("{e} (layer={next_l})")))?;
                            self.flush_wddm_stream_nonblocking(self.stream_dma)?;
                            self.dma_bytes_transferred += next_len as u64;
                        }
                    } else {
                        if let Some(ref mut ring) = self.transfer_ring {
                            self.ctx.check_driver_rc(
                                // SAFETY: Record compute completion on `v_slot` so future DMA reuse waits safely.
                                unsafe {
                                    (api.cu_event_record)(
                                        ring.compute_done_events[v_slot],
                                        self.stream_compute,
                                    )
                                },
                                "cuEventRecord(compute_done)",
                            )
                            .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                            ring.slot_pending[v_slot] = true;
                        }
                        self.flush_wddm_stream_nonblocking(self.stream_compute)?;

                        let is_tier2_ram = stream_idx < nvme_stream_start;
                        let max_ahead = (stream_idx + slots).min(total_overflow - 1);
                        if h_slots > slots {
                            for s_f in (stream_idx + 1)..=max_ahead {
                                if !h2d_launched[s_f] {
                                    let target_l = self.overflow_layer_indices[s_f];
                                    self.promote_overflow_layer_to_vram(
                                        s_f,
                                        s_f % slots,
                                        nvme_stream_start,
                                        h_slots,
                                        collect_profile,
                                        &mut nvme_wait_ns_per_layer,
                                    )
                                    .map_err(|e| GeruError::Custom(format!("{e} (layer={target_l})")))?;
                                    h2d_launched[s_f] = true;
                                }
                            }
                            if !is_tier2_ram && h_slots > 0 && next_nvme_s < total_overflow {
                                let cur_h = (stream_idx - nvme_stream_start) % h_slots;
                                let target_l = self.overflow_layer_indices[next_nvme_s];
                                self.recycle_nvme_host_slot(cur_h, next_nvme_s, mmap)
                                    .map_err(|e| GeruError::Custom(format!("{e} (layer={target_l})")))?;
                                next_nvme_s += 1;
                            }
                        } else {
                            let pre_end = (stream_idx + slots).min(total_overflow);
                            for s_f in (stream_idx + 1)..pre_end {
                                if !h2d_launched[s_f] {
                                    let target_l = self.overflow_layer_indices[s_f];
                                    self.promote_overflow_layer_to_vram(
                                        s_f,
                                        s_f % slots,
                                        nvme_stream_start,
                                        h_slots,
                                        collect_profile,
                                        &mut nvme_wait_ns_per_layer,
                                    )
                                    .map_err(|e| GeruError::Custom(format!("{e} (layer={target_l})")))?;
                                    h2d_launched[s_f] = true;
                                }
                            }
                            if !is_tier2_ram && h_slots > 0 && next_nvme_s < total_overflow {
                                let cur_h = (stream_idx - nvme_stream_start) % h_slots;
                                let target_l = self.overflow_layer_indices[next_nvme_s];
                                self.recycle_nvme_host_slot(cur_h, next_nvme_s, mmap)
                                    .map_err(|e| GeruError::Custom(format!("{e} (layer={target_l})")))?;
                                next_nvme_s += 1;
                            }
                            if stream_idx + slots < total_overflow && !h2d_launched[stream_idx + slots] {
                                let s_f = stream_idx + slots;
                                let target_l = self.overflow_layer_indices[s_f];
                                self.promote_overflow_layer_to_vram(
                                    s_f,
                                    s_f % slots,
                                    nvme_stream_start,
                                    h_slots,
                                    collect_profile,
                                    &mut nvme_wait_ns_per_layer,
                                )
                                .map_err(|e| GeruError::Custom(format!("{e} (layer={target_l})")))?;
                                h2d_launched[s_f] = true;
                            }
                        }
                    }
                    if !is_pinned_l && stream_idx >= nvme_stream_start && l_idx + 1 < self.num_layers {
                        #[cfg(windows)]
                        if wddm_last_sync.elapsed() >= std::time::Duration::from_millis(500) {
                            self.wddm_pacing_checkpoint(
                                self.stream_compute,
                                "cuStreamSynchronize(wddm_nvme_layer)",
                            )
                            .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                            wddm_last_sync = std::time::Instant::now();
                        }
                    }
                }
            }

            crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Pool);
            crate::diagnostics::set_op(crate::diagnostics::ExecOp::Pool);

            if !pool_fused {
                self.dispatch_pool_norm_l2(
                    self.stream_compute,
                    seq_len,
                    pool_idx_ptr,
                    pool_out_dev_ptr,
                    pool_num_items,
                    pool_code,
                    d_mrl,
                    do_l2_norm,
                    l1_collapsed_multi,
                    &mut dispatch_tel.as_mut(),
                );
            }
            if collect_profile {
                self.prof_events
                    .record(api, self.stream_compute, boundary_base + 2);
            }
            issue_d2h(self.stream_compute)?;
            if collect_profile {
                self.prof_events
                    .record(api, self.stream_compute, boundary_base + 3);
            }
            self.ctx
                .check_driver_rc(
                    // SAFETY: Synchronize compute stream + D2H copy before reading `io_out_pinned`.
                    unsafe { (api.cu_stream_synchronize)(self.stream_compute) },
                    "cuStreamSynchronize(stream_end)",
                )
            .map_err(GeruError::Custom)?;
            if !self.is_resident {
                self.ctx.check_driver_rc(
                    // SAFETY: Drain DMA stream before collecting `dma_prof_events` timings and returning.
                    unsafe { (api.cu_stream_synchronize)(self.stream_dma) },
                    "cuStreamSynchronize(stream_dma_end)",
                )
                .map_err(GeruError::Custom)?;
                if collect_profile {
                    for &l_idx in &self.overflow_layer_indices {
                        dma_ns_per_layer[l_idx] = self
                            .dma_prof_events
                            .elapsed_ns(api, l_idx * 2, l_idx * 2 + 1);
                    }
                }
            }
            if let Some(ref mut ring) = self.transfer_ring {
                ring.slot_pending.fill(false);
            }
            self.take_launch_error()?;
            if let Some(t) = t_ungraph {
                ungraphed_wall_us = Some(t.elapsed().as_secs_f64() * 1e6);
            }
            if collect_profile {
                if let Some(ref nvml) = self.ctx.nvml {
                    let snap = nvml.query_telemetry_snapshot();
                    ungraphed_sm_clk = snap.sm_clock_mhz.filter(|&m| m >= 100).or(pre_ungraph_sm_clk);
                    ungraphed_nvml_snap = Some(snap);
                }
            }
        } else {
            // Prefix cache capture / inject per-layer path (resident OR streamed)
            let mut prefix_capture = prefix_cache_capture;
            let slots = self.stream_slots.max(1);
            issue_h2d(self.stream_compute)?;
            self.ctx.check_driver_rc(
                // SAFETY: Ensure initial H2D staging completes before prefix layer loop.
                unsafe { (api.cu_stream_synchronize)(self.stream_compute) },
                "cuStreamSynchronize(pfx_h2d)",
            )
            .map_err(GeruError::Custom)?;

            for l_idx in 0..self.num_layers {
                crate::diagnostics::set_stage(crate::diagnostics::ExecStage::LayerForward);
                crate::diagnostics::set_layer(l_idx.min(u16::MAX as usize) as u16);
                crate::diagnostics::set_op(crate::diagnostics::ExecOp::GpuSubmit);
                let is_pinned = self.is_resident || self.layer_is_pinned[l_idx];
                let w_off = if is_pinned {
                    self.layer_plans[l_idx].pinned_vram_offset.unwrap_or(0)
                } else {
                    let stream_idx = self.layer_stream_idx[l_idx]
                        .expect("overflow layer must have stream_idx");
                    if stream_idx < self.pinned_overflow_layers.len() {
                        let ring = self.transfer_ring.as_ref().unwrap();
                        let slot = stream_idx % slots;
                        let voff = ring.ring_vram_offset + (slot as u64) * ring.slot_stride;
                        let len = self.layer_plans[l_idx].byte_len as usize;
                        self.ctx.check_driver_rc(
                            // SAFETY: `pinned_overflow_layers[stream_idx]` covers `len` pinned bytes; `voff + len` fits in `layers_buf`.
                            unsafe {
                                (api.cu_memcpy_htod_async)(
                                    self.layers_buf.ptr + voff,
                                    self.pinned_overflow_layers[stream_idx].ptr as *const c_void,
                                    len,
                                    self.stream_compute,
                                )
                            },
                            "cuMemcpyHtoDAsync(pfx_auto_hybrid)",
                        )
                        .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                        self.dma_bytes_transferred += len as u64;
                        voff
                    } else if let Some(ref mut ring) = self.transfer_ring {
                        let nvme_idx = stream_idx.saturating_sub(self.pinned_overflow_layers.len());
                        let vram_slot = stream_idx % slots;
                        let h_slot = nvme_idx % ring.host_slots.len();
                        let voff = ring.ring_vram_offset + (vram_slot as u64) * ring.slot_stride;
                        let plan = &self.layer_plans[l_idx];
                        let len = plan.byte_len as usize;
                        let mut pad = 0usize;
                        if self.nvme_in_flight.get(h_slot).copied().unwrap_or(false)
                            || self.nvme_slots.get(h_slot).is_some_and(|s| s.is_pending())
                        {
                            if let Some(ref nr) = self.nvme_reader {
                                let wait_res = nr.wait_read_async(&mut self.nvme_slots[h_slot]);
                                if let Some(flag) = self.nvme_in_flight.get_mut(h_slot) {
                                    *flag = false;
                                }
                                let _ = wait_res.map_err(GeruError::Custom)?;
                            }
                        }
                        self.ctx.check_driver_rc(
                            // SAFETY: Wait for any prior H2D copy from `host_slots[h_slot]` before staging the next layer.
                            unsafe { (api.cu_event_synchronize)(ring.host_dma_done_events[h_slot]) },
                            "cuEventSynchronize(pfx_host_dma_done)",
                        )
                        .map_err(GeruError::Custom)?;
                        if plan.contiguous_from_layers_region {
                            if let Some(ref mut nr) = self.nvme_reader {
                                // SAFETY: `host_slots[h_slot]` was synchronized above and stays live across `wait_read_async`.
                                unsafe {
                                    nr.start_read_raw_async(
                                        plan.layers_region_start,
                                        len,
                                        ring.host_slots[h_slot].ptr,
                                        ring.host_slots[h_slot].bytes,
                                        &mut self.nvme_slots[h_slot],
                                    )
                                }
                                .map_err(GeruError::Custom)?;
                                if let Some(flag) = self.nvme_in_flight.get_mut(h_slot) {
                                    *flag = true;
                                }
                                let wait_res = nr.wait_read_async(&mut self.nvme_slots[h_slot]);
                                if let Some(flag) = self.nvme_in_flight.get_mut(h_slot) {
                                    *flag = false;
                                }
                                let (p, _) = wait_res.map_err(GeruError::Custom)?;
                                pad = p;
                            } else {
                                // SAFETY: `host_slots[h_slot]` covers `len` writable `u8`s and is exclusively held.
                                let stg = unsafe { ring.host_slots[h_slot].as_mut_slice::<u8>(len) };
                                // SAFETY: `stg` covers `plan.byte_len` bytes.
                                unsafe {
                                    stage_layer_into_host_ptr(
                                        self.onload_repack_plans.as_deref(),
                                        &self.onload_ffn_norms,
                                        self.onload_threads,
                                        l_idx,
                                        stg.as_mut_ptr(),
                                        plan,
                                        mmap,
                                    )
                                }
                                .map_err(GeruError::Custom)?;
                            }
                        } else {
                            // SAFETY: `host_slots[h_slot]` covers `len` writable `u8`s and is exclusively held.
                            let stg = unsafe { ring.host_slots[h_slot].as_mut_slice::<u8>(len) };
                            // SAFETY: `stg` covers `plan.byte_len` bytes.
                            unsafe {
                                stage_layer_into_host_ptr(
                                    self.onload_repack_plans.as_deref(),
                                    &self.onload_ffn_norms,
                                    self.onload_threads,
                                    l_idx,
                                    stg.as_mut_ptr(),
                                    plan,
                                    mmap,
                                )
                            }
                            .map_err(GeruError::Custom)?;
                        }
                        self.ctx.check_driver_rc(
                            // SAFETY: `pad + len <= host_slots[h_slot].bytes` and `voff + len` fits in `layers_buf`.
                            unsafe {
                                (api.cu_memcpy_htod_async)(
                                    self.layers_buf.ptr + voff,
                                    ring.host_slots[h_slot].ptr.add(pad) as *const c_void,
                                    len,
                                    self.stream_compute,
                                )
                            },
                            "cuMemcpyHtoDAsync(pfx_layer)",
                        )
                        .map_err(|e| GeruError::Custom(format!("{e} (layer={l_idx})")))?;
                        self.dma_bytes_transferred += len as u64;
                        voff
                    } else {
                        0
                    }
                };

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
                    let hk_u16: Vec<u16> = hk.iter().map(|&f| f32_to_f16(f)).collect();
                    let hv_u16: Vec<u16> = hv.iter().map(|&f| f32_to_f16(f)).collect();
                    let inj_res: Result<(), String> = (|| {
                        self.ctx.check_driver_rc(
                            // SAFETY: `hk_u16` covers `elems * 2` bytes and `stream_compute` syncs before `hk_u16` drops.
                            unsafe {
                                (api.cu_memcpy_htod_async)(
                                    self.scratch.k_hm_bda,
                                    hk_u16.as_ptr() as *const c_void,
                                    elems * 2,
                                    self.stream_compute,
                                )
                            },
                            "cuMemcpyHtoDAsync(pfx_k)",
                        )?;
                        self.ctx.check_driver_rc(
                            // SAFETY: `hv_u16` covers `elems * 2` bytes and `stream_compute` syncs before `hv_u16` drops.
                            unsafe {
                                (api.cu_memcpy_htod_async)(
                                    self.scratch.v_hm_bda,
                                    hv_u16.as_ptr() as *const c_void,
                                    elems * 2,
                                    self.stream_compute,
                                )
                            },
                            "cuMemcpyHtoDAsync(pfx_v)",
                        )?;
                        self.ctx.check_driver_rc(
                            // SAFETY: Synchronize prefix KV uploads before dropping `hk_u16`/`hv_u16`.
                            unsafe { (api.cu_stream_synchronize)(self.stream_compute) },
                            "cuStreamSynchronize(pfx_inj)",
                        )
                    })();
                    if let Err(e) = inj_res {
                        // SAFETY: Drain `stream_compute` on error so stack vecs are not freed while DMA reads them.
                        unsafe {
                            let _ = (api.cu_stream_synchronize)(self.stream_compute);
                        }
                        return Err(GeruError::Custom(format!("{e} (layer={l_idx})")));
                    }
                    self.last_pass_per_layer_syncs += 1;
                }

                let is_final = l_idx + 1 == self.num_layers;
                let aw_ptr = if capture_rerank_weights && is_final {
                    self.scratch.aux_attn_weights_bda
                } else {
                    0
                };
                let (_, pool_fused) = self.record_layer_forward(
                    self.stream_compute,
                    l_idx,
                    self.layers_buf.ptr + w_off,
                    seq_len,
                    kv_len,
                    kv_stride,
                    kv_write_offset,
                    pos_offset,
                    q_pos_ptr,
                    kv_blk_ptr,
                    doc_sp_ptr,
                    mask_type,
                    aw_ptr,
                    if is_final { l1_target } else { L1SliceTarget::None },
                    if l_idx == 0 { factor_l0_layer0 } else { None },
                    if l_idx == 0 { bf16_staging_dev_ptr } else { 0 },
                    false,
                    false,
                    false,
                    if is_final { final_pool_opt } else { None },
                    false,
                    0,
                    None,
                );
                if is_final && !pool_fused {
                    self.dispatch_pool_norm_l2(
                        self.stream_compute,
                        seq_len,
                        pool_idx_ptr,
                        pool_out_dev_ptr,
                        pool_num_items,
                        pool_code,
                        d_mrl,
                        do_l2_norm,
                        l1_collapsed_multi,
                        &mut None,
                    );
                }
                self.ctx.check_driver_rc(
                    // SAFETY: Ensure layer execution finishes before reading back or overwriting prefix KV.
                    unsafe { (api.cu_stream_synchronize)(self.stream_compute) },
                    "cuStreamSynchronize(pfx_layer)",
                )
                .map_err(GeruError::Custom)?;
                self.last_pass_per_layer_syncs += 1;

                if let Some(ref mut cache) = prefix_capture {
                    let elems = self.n_kv_heads * kv_stride * self.head_dim;
                    if let Some(dest) = vram_prefix_capture {
                        if kv_stride == cache.prefix_len && elems * 2 == dest.layer_kv_bytes {
                            let layer_base = dest.base_ptr + (l_idx as u64) * dest.layer_stride_bytes;
                            self.ctx.check_driver_rc(
                                // SAFETY: `k_hm_bda` and `layer_base` each cover `dest.layer_kv_bytes` device bytes.
                                unsafe {
                                    (api.cu_memcpy_dtod_async)(
                                        layer_base,
                                        self.scratch.k_hm_bda,
                                        dest.layer_kv_bytes,
                                        self.stream_compute,
                                    )
                                },
                                "cuMemcpyDtoDAsync(vram_pfx_cap_k)",
                            )
                            .map_err(GeruError::Custom)?;
                            self.ctx.check_driver_rc(
                                // SAFETY: `v_hm_bda` and `layer_base + v_offset_in_layer` each cover `dest.layer_kv_bytes` device bytes.
                                unsafe {
                                    (api.cu_memcpy_dtod_async)(
                                        layer_base + dest.v_offset_in_layer,
                                        self.scratch.v_hm_bda,
                                        dest.layer_kv_bytes,
                                        self.stream_compute,
                                    )
                                },
                                "cuMemcpyDtoDAsync(vram_pfx_cap_v)",
                            )
                            .map_err(GeruError::Custom)?;
                        }
                    }
                    let mut hk_u16 = vec![0u16; elems];
                    let mut hv_u16 = vec![0u16; elems];
                    let cap_res: Result<(), String> = (|| {
                        self.ctx.check_driver_rc(
                            // SAFETY: `hk_u16` covers `elems * 2` writable bytes; synchronized below before reading/dropping.
                            unsafe {
                                (api.cu_memcpy_dtoh_async)(
                                    hk_u16.as_mut_ptr() as *mut c_void,
                                    self.scratch.k_hm_bda,
                                    elems * 2,
                                    self.stream_compute,
                                )
                            },
                            "cuMemcpyDtoHAsync(pfx_k)",
                        )?;
                        self.ctx.check_driver_rc(
                            // SAFETY: `hv_u16` covers `elems * 2` writable bytes; synchronized below before reading/dropping.
                            unsafe {
                                (api.cu_memcpy_dtoh_async)(
                                    hv_u16.as_mut_ptr() as *mut c_void,
                                    self.scratch.v_hm_bda,
                                    elems * 2,
                                    self.stream_compute,
                                )
                            },
                            "cuMemcpyDtoHAsync(pfx_v)",
                        )?;
                        self.ctx.check_driver_rc(
                            // SAFETY: Wait for D2H prefix KV readbacks before decoding `hk_u16`/`hv_u16`.
                            unsafe { (api.cu_stream_synchronize)(self.stream_compute) },
                            "cuStreamSynchronize(pfx_cap)",
                        )
                    })();
                    if let Err(e) = cap_res {
                        // SAFETY: Drain `stream_compute` before freeing `hk_u16`/`hv_u16` on error.
                        unsafe {
                            let _ = (api.cu_stream_synchronize)(self.stream_compute);
                        }
                        return Err(GeruError::Custom(format!("{e} (layer={l_idx})")));
                    }
                    if self.host_kv_scratch.len() < elems * 2 {
                        self.host_kv_scratch.resize(elems * 2, 0.0);
                    }
                    let (hk, hv) = self.host_kv_scratch.split_at_mut(elems);
                    for i in 0..elems {
                        hk[i] = crate::quant::f16_to_f32(hk_u16[i]);
                        hv[i] = crate::quant::f16_to_f32(hv_u16[i]);
                    }
                    crate::attention::transpose_head_major_to_token_major(
                        hk,
                        &mut cache.per_layer_k[l_idx],
                        cache.prefix_len,
                        self.n_kv_heads,
                        self.head_dim,
                        kv_stride,
                    );
                    crate::attention::transpose_head_major_to_token_major(
                        hv,
                        &mut cache.per_layer_v[l_idx],
                        cache.prefix_len,
                        self.n_kv_heads,
                        self.head_dim,
                        kv_stride,
                    );
                }
            }
            crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Pool);
            crate::diagnostics::set_op(crate::diagnostics::ExecOp::Pool);
            issue_d2h(self.stream_compute)?;
            self.ctx.check_driver_rc(
                // SAFETY: Drain D2H output copy before reading `io_out_pinned`.
                unsafe { (api.cu_stream_synchronize)(self.stream_compute) },
                "cuStreamSynchronize(pfx_end)",
            )
            .map_err(GeruError::Custom)?;
            self.take_launch_error()?;
        }

        let pooled = if use_mapped_out {
            // SAFETY: `mapped_out_pinned` is initialized with `out_elems` `f32` outputs and stream is synchronized.
            unsafe { self.mapped_out_pinned.as_ref().unwrap().as_slice::<f32>(out_elems) }.to_vec()
        } else {
            // SAFETY: `io_out_pinned` is initialized with `out_elems` `f32` outputs and stream is synchronized.
            unsafe { self.io_out_pinned.as_slice::<f32>(out_elems) }.to_vec()
        };
        let weights = if capture_rerank_weights && weights_elems > 0 && self.num_layers > 0 {
            // SAFETY: `out_weights_host_off + weights_elems * 4 <= io_out_pinned.bytes` and stream synced above.
            let raw_hw = unsafe {
                std::slice::from_raw_parts(
                    self.io_out_pinned.ptr.add(out_weights_host_off) as *const f32,
                    weights_elems,
                )
            };
            let mut avg = vec![0.0f32; kv_len];
            let inv_h = 1.0f32 / (self.n_heads.max(1) as f32);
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

        if let Some(pout) = profile_out.as_deref_mut() {
            let nvml_snap = ungraphed_nvml_snap.or_else(|| {
                self.ctx
                    .nvml
                    .as_ref()
                    .map(|n| n.query_telemetry_snapshot())
            });
            let mut sub_ns = Vec::with_capacity(self.num_layers);
            let mut layer_ns = Vec::with_capacity(self.num_layers);
            for l in 0..self.num_layers {
                let b = l * (QUERIES_PER_LAYER as usize);
                let mut arr = [0.0f64; SUB_STAGES_PER_LAYER];
                for s in 0..SUB_STAGES_PER_LAYER {
                    arr[s] = self.prof_events.elapsed_ns(api, b + s, b + s + 1);
                }
                sub_ns.push(arr);
                layer_ns.push(
                    self.prof_events
                        .elapsed_ns(api, b, b + SUB_STAGES_PER_LAYER),
                );
            }
            let h2d_ns = self
                .prof_events
                .elapsed_ns(api, boundary_base, boundary_base + 1);
            let pool_start = if self.num_layers > 0 {
                (self.num_layers - 1) * (QUERIES_PER_LAYER as usize) + SUB_STAGES_PER_LAYER
            } else {
                boundary_base + 1
            };
            let pool_ns = self
                .prof_events
                .elapsed_ns(api, pool_start, boundary_base + 2);
            let d2h_ns = self
                .prof_events
                .elapsed_ns(api, boundary_base + 2, boundary_base + 3);
            let tsc_ghz = crate::telemetry::estimate_cpu_freq_ghz();
            let dev_label = format!(
                "{} (CUDA PTX SM {}.{}{})",
                self.ctx.device_info.name,
                self.ctx.cc_major,
                self.ctx.cc_minor,
                if !self.graph_cache.is_empty() {
                    ", cuGraph ready"
                } else {
                    ""
                }
            );
            let clock_breakdown = if clock_prof_ptr != 0 {
                const CUDA_CLK_FAMILIES: [&str; 14] = [
                    "gemm_i8_tc",
                    "gemm_qkv_i8_tc",
                    "gemm_gate_up_swiglu_i8_tc",
                    "flash_attn_gqa_tc",
                    "gemv_i8_dp4a_v4",
                    "gemv_qkv_i8_dp4a_v4",
                    "gemv_gate_up_swiglu_i8_dp4a_v4",
                    "rmsnorm_quant_i8",
                    "splitk_reduce_rmsnorm_i8",
                    "streamk_reduce_swiglu_i8",
                    "splitk_reduce_swiglu_i8",
                    "splitk_reduce_pool_norm_l2",
                    "layernorm_quant_i8",
                    "gelu_quant_i8",
                ];
                let mut raw_clk = [0u64; CUDA_CLK_FAMILIES.len() * 5];
                // SAFETY: `raw_clk` covers `CUDA_CLK_FAMILIES.len() * 5 * 8` writable bytes; synchronized immediately if copy succeeds.
                unsafe {
                    let rc_cp = (api.cu_memcpy_dtoh_async)(
                        raw_clk.as_mut_ptr() as *mut c_void,
                        clock_prof_ptr,
                        CUDA_CLK_FAMILIES.len() * 5 * 8,
                        self.stream_compute,
                    );
                    if rc_cp == CUDA_SUCCESS {
                        let _ = (api.cu_stream_synchronize)(self.stream_compute);
                    }
                }
                let mut fam_rows: Vec<(&'static str, [u64; 5])> = Vec::with_capacity(CUDA_CLK_FAMILIES.len());
                for (fi, &fname) in CUDA_CLK_FAMILIES.iter().enumerate() {
                    let base = fi * 5;
                    let arr = [
                        raw_clk[base],
                        raw_clk[base + 1],
                        raw_clk[base + 2],
                        raw_clk[base + 3],
                        raw_clk[base + 4],
                    ];
                    let sum: u64 = arr.iter().sum();
                    if sum > 0 {
                        fam_rows.push((fname, arr));
                    }
                }
                if fam_rows.is_empty() {
                    for fi in 0..4 {
                        let base = fi * 5;
                        fam_rows.push((
                            CUDA_CLK_FAMILIES[fi],
                            [
                                raw_clk[base],
                                raw_clk[base + 1],
                                raw_clk[base + 2],
                                raw_clk[base + 3],
                                raw_clk[base + 4],
                            ],
                        ));
                    }
                }
                Some(GpuClockBreakdown::from_raw_families(&fam_rows))
            } else {
                None
            };
            let (profiles, detailed) = build_detailed_profile_from_ns(
                &dev_label,
                1.0,
                self.num_layers,
                seq_len,
                tsc_ghz,
                &sub_ns,
                &layer_ns,
                &dma_ns_per_layer,
                &nvme_wait_ns_per_layer,
                h2d_ns,
                pool_ns,
                d2h_ns,
                dispatch_tel.unwrap_or_default(),
                self.ctx.isa_stats().to_vec(),
                Some(format!(
                    "CUDA Driver API cuFuncGetAttribute + cuOccupancyMaxActiveBlocksPerMultiprocessor (`{}` PTX JIT; {})",
                    ptx_arch_target_for_cc(self.ctx.cc_major, self.ctx.cc_minor).0,
                    ptx_arch_target_for_cc(self.ctx.cc_major, self.ctx.cc_minor).1,
                )),
                clock_breakdown,
                shader_clock_note,
            );
            *pout = profiles;
            let ms = self.memory_stats();
            let mib = 1024.0 * 1024.0;
            let mut detailed = detailed;
            detailed.allocated_vram_mib = ms.allocated_vram_bytes as f64 / mib;
            detailed.resident_layers_vram_mib = ms.resident_layers_vram_bytes as f64 / mib;
            detailed.scratch_vram_mib =
                ms.allocated_vram_bytes.saturating_sub(ms.resident_layers_vram_bytes) as f64 / mib;
            detailed.peak_vram_mib = ms.peak_vram_mib;
            detailed.total_vram_mib = ms.total_vram_mib;
            let sm_clk_mhz = ungraphed_sm_clk
                .map(|m| m as f64)
                .or_else(|| {
                    nvml_snap
                        .as_ref()
                        .and_then(|s| s.sm_clock_mhz)
                        .filter(|&m| m >= 100)
                        .map(|m| m as f64)
                })
                .unwrap_or_else(|| self.ctx.clock_khz as f64 / 1000.0);
            detailed.roofline = super::profiler::GpuRooflineSpec::from_hw(
                self.ctx.cc_major.max(0) as u32,
                self.ctx.cc_minor.max(0) as u32,
                self.ctx.sm_count.max(0) as u32,
                sm_clk_mhz,
                self.ctx.mem_clock_khz.max(0) as u32,
                self.ctx.mem_bus_width_bits.max(0) as u32,
                Some(&self.ctx.device_info.name),
            );
            detailed.nvml_telemetry = nvml_snap;
            if let Some(Ok(cf)) = self.ctx.clock_module.get() {
                detailed.merge_clk_isa_stats(cf.isa_stats.clone());
            }
            if let (Some((g_seq, g_us, g_clk)), Some(ug_us)) =
                (self.last_graphed_pass_us, ungraphed_wall_us)
            {
                if g_seq == seq_len && g_us > 0.0 {
                    let g_ms = g_us / 1000.0;
                    let ug_ms = ug_us / 1000.0;
                    let delta_ms = ug_ms - g_ms;
                    let ug_clk = ungraphed_sm_clk.or_else(|| {
                        detailed
                            .nvml_telemetry
                            .as_ref()
                            .and_then(|s| s.sm_clock_mhz)
                            .filter(|&m| m >= 100)
                    });
                    let (iso_delta_ms, iso_overhead_pct) = match (g_clk, ug_clk) {
                        (Some(gc), Some(ugc)) if gc > 0 && ugc > 0 => {
                            let ug_iso_ms = ug_ms * (f64::from(ugc) / f64::from(gc));
                            let idelta = ug_iso_ms - g_ms;
                            (Some(idelta), Some((idelta / g_ms) * 100.0))
                        }
                        _ => (None, None),
                    };
                    detailed.graph_vs_ungraphed = Some(super::profiler::GpuGraphPassDelta {
                        seq_len,
                        graphed_pass_ms: g_ms,
                        ungraphed_profiled_pass_ms: ug_ms,
                        ungraphed_vs_graphed_delta_ms: delta_ms,
                        ungraphed_vs_graphed_overhead_pct: (delta_ms / g_ms) * 100.0,
                        graphed_sm_clock_mhz: g_clk,
                        ungraphed_sm_clock_mhz: ug_clk,
                        iso_clock_delta_ms: iso_delta_ms,
                        iso_clock_overhead_pct: iso_overhead_pct,
                    });
                }
            }
            self.last_detailed_profile = Some(detailed);
        } else if self.vram_peak_dirty || self.ctx.take_vram_dirty() {
            self.sample_peak_vram();
        }
        self.host_dma_ns_scratch = dma_ns_per_layer;
        self.host_nvme_ns_scratch = nvme_wait_ns_per_layer;
        Ok((pooled, weights))
    }

    pub(super) fn stage_chunked_tokens_to_x_bda(
        &mut self,
        token_ids: &[u32],
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
    ) -> Result<(), GeruError> {
        let d_model = self.d_model;
        let bf16_direct = vocab_embedder.token_embd.ggml_type == GgmlType::BF16
            && vocab_embedder.embed_scale == 1.0
            && !vocab_embedder.hot_cache_enabled;
        for chunk_start in (0..token_ids.len()).step_by(CUDA_CAUSAL_CHUNK_TOKENS) {
            let chunk_end = (chunk_start + CUDA_CAUSAL_CHUNK_TOKENS).min(token_ids.len());
            let chunk_toks = &token_ids[chunk_start..chunk_end];
            let elems = chunk_toks.len() * d_model;
            let bytes = elems * 4;
            if bytes > self.io_out_pinned.bytes {
                return Err(GeruError::Custom(
                    "CUDA pinned output staging buffer too small for chunked BF16->FP32 unpack"
                        .to_string(),
                ));
            }
            if bf16_direct {
                let out_ptr = self.io_out_pinned.ptr as *mut u32;
                self.gather_bf16_token_rows_raw(chunk_toks, vocab_embedder, mmap, |p, row_slice| {
                    // SAFETY: `io_out_pinned` is normal cached pinned host memory (`>= elems * 4` bytes)
                    // and `row_slice` has `d_model * 2` bytes for token `p`.
                    let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.add(p * d_model), d_model) };
                    for (d_slot, pair) in dst.iter_mut().zip(row_slice.chunks_exact(2)) {
                        let h = u16::from_le_bytes([pair[0], pair[1]]);
                        *d_slot = (h as u32) << 16;
                    }
                })?;
            } else {
                // SAFETY: `io_out_pinned` holds `>= bytes` bytes and is exclusively borrowed by `&mut self`.
                let dst_f32 = unsafe { self.io_out_pinned.as_mut_slice::<f32>(elems) };
                vocab_embedder.gather_embeddings(chunk_toks, mmap, dst_f32, d_model)?;
            }
            let api = &self.ctx.api;
            let dst_ptr = self.scratch.x_bda + (chunk_start * d_model * 4) as u64;
            self.ctx.check_driver_rc(
                // SAFETY: `io_out_pinned` holds `bytes` staged F32 inputs and `dst_ptr + bytes` fits in `x_bda`.
                unsafe {
                    (api.cu_memcpy_htod_async)(
                        dst_ptr,
                        self.io_out_pinned.ptr as *const c_void,
                        bytes,
                        self.stream_compute,
                    )
                },
                "cuMemcpyHtoDAsync(chunk_x_f32)",
            )
            .map_err(GeruError::Custom)?;
            self.ctx.check_driver_rc(
                // SAFETY: Synchronize before reusing `io_out_pinned` on the next chunk.
                unsafe { (api.cu_stream_synchronize)(self.stream_compute) },
                "cuStreamSynchronize(chunk_x_f32)",
            )
            .map_err(GeruError::Custom)?;
        }
        Ok(())
    }
}
