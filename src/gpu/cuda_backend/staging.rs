// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! CUDA host-to-device staging, L2 cache pinning, VRAM prefix cache, and memory budget accounting.

use std::ffi::c_void;
use std::ptr;

use crate::attention::RopeTable;
use crate::cache::PinnedPrefixKvCache;
use crate::error::GeruError;
use crate::memory::MemoryMappedModel;
use crate::quant::{f32_to_bf16, f32_to_f16};
use crate::scratchpad::VocabEmbedder;
use crate::types::{GgmlType, TensorDesc};

use crate::gpu::cuda_sys::*;
use crate::gpu::memory::{
    align_up_u64, copy_mmap_span_to_staging, copy_mmap_span_to_staging_and_evict,
    evict_layer_plan_mmap, GpuWeightKind, L1SliceTarget, LayerPlanGpu, ScratchLayoutFlags,
    ScratchVramLayout, VRAM_SUBALLOC_ALIGN,
};
use crate::gpu::nvme_dma::{
    align_up_usize, NvmeAsyncSlot, NvmeDirectReader, NvmeSlotsDrainGuard, NVME_SECTOR_BYTES,
};
use crate::gpu::profiler::{DispatchCategory, GpuDetailedProfile, GpuDispatchTelemetry};
use crate::gpu::ptx_kernels::{
    CUDA_PREFIX_SPLICE_THREADS, GEMM_I8_TC_G128_M128N64_CFG, GEMM_I8_TC_G128_M128_CFG,
    GEMM_I8_TC_M16_CFG, GEMM_I8_TC_M32N64_CFG, GEMM_I8_TC_M32_CFG, GEMM_I8_TC_M64_CFG,
    GEMM_I8_TC_ROW_M128N64_CFG, GEMM_I8_TC_ROW_M128_CFG,
};
use crate::gpu::{
    active_engine_vram_bytes, extract_1d_f32_from_mmap, imma_act_flags_for_k,
    update_active_engine_vram_bytes, ActiveVramReservation, GpuDeviceInfo, GpuMemoryStats,
};

use super::buffers::{
    compute_prefix_cache_digest, CudaDeviceBuf, CudaPinnedHostBuf, CudaTailGraphSegment,
    CudaVramPrefixCache,
};
use super::context::CudaContext;
use super::engine::{plan_l2_access_policy, prefer_m128n64_tile, CudaGpuEngine};
use super::functions::CUDA_UPLOAD_CHUNK_BYTES;
use super::CUDA_CAUSAL_CHUNK_TOKENS;

/// # Safety
/// `dst_ptr` must be valid for writes of at least `plan.byte_len` bytes (or each matrix's
/// `rel_offset_in_layer + byte_len` within the layer).
#[inline]
pub(super) unsafe fn copy_layer_plan_to_staging(
    dst_ptr: *mut u8,
    plan: &LayerPlanGpu,
    mmap: &MemoryMappedModel,
) -> Result<(), String> {
    if plan.contiguous_from_layers_region {
        // SAFETY: Caller guarantees `dst_ptr` covers `plan.byte_len` writable bytes.
        unsafe {
            copy_mmap_span_to_staging(
                dst_ptr,
                mmap,
                plan.layers_region_start as usize,
                plan.byte_len as usize,
            )?;
        }
    } else {
        for matrix in plan.matrices_all() {
            if matrix.byte_len == 0 || matrix.kind == GpuWeightKind::None {
                continue;
            }
            let dst_offset = matrix.rel_offset_in_layer as usize;
            let len = matrix.byte_len as usize;
            // SAFETY: `dst_offset + len <= plan.byte_len`, which caller ensures `dst_ptr` covers.
            unsafe {
                copy_mmap_span_to_staging(dst_ptr.add(dst_offset), mmap, matrix.src_file_offset as usize, len)?;
            }
        }
    }
    Ok(())
}

/// # Safety
/// `dst_ptr` must be valid for writes of `plan.byte_len` bytes and properly aligned for staging.
#[inline]
pub(super) unsafe fn stage_layer_into_host_ptr(
    onload_plans: Option<&[super::repack::GpuOnloadLayerPlan]>,
    onload_ffn_norms: &[Vec<f32>],
    onload_threads: usize,
    l_idx: usize,
    dst_ptr: *mut u8,
    plan: &LayerPlanGpu,
    mmap: &MemoryMappedModel,
) -> Result<(), String> {
    if let Some(layer_plan) = onload_plans.and_then(|v| v.get(l_idx)) {
        let len = plan.byte_len as usize;
        // SAFETY: Caller guarantees `dst_ptr` covers `plan.byte_len` uniquely writable bytes.
        let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst_ptr, len) };
        let ffn_gamma = onload_ffn_norms.get(l_idx).map(|g| g.as_slice());
        super::repack::repack_layer_into_slice(layer_plan, mmap, ffn_gamma, onload_threads, dst_slice)?;
        // Trim processed source pages from the OS working set immediately after repacking so
        // cold GGUF on-load streaming does not pin redundant page-cache RAM alongside pinned host slots.
        for matrix in &layer_plan.matrices {
            if matrix.src_byte_len > 0 {
                mmap.trim_mapped_file_span(matrix.src_abs_offset as usize, matrix.src_byte_len);
            }
            if matrix.src2_byte_len > 0 {
                mmap.trim_mapped_file_span(matrix.src2_abs_offset as usize, matrix.src2_byte_len);
            }
        }
        return Ok(());
    }
    if plan.contiguous_from_layers_region {
        // SAFETY: `dst_ptr` covers `plan.byte_len` writable bytes; source pages are trimmed after copy.
        unsafe {
            copy_mmap_span_to_staging_and_evict(
                dst_ptr,
                mmap,
                plan.layers_region_start as usize,
                plan.byte_len as usize,
            )?;
        }
    } else {
        // SAFETY: `dst_ptr` covers `plan.byte_len` writable bytes across all layer matrices.
        unsafe {
            copy_layer_plan_to_staging(dst_ptr, plan, mmap)?;
        }
        evict_layer_plan_mmap(plan, mmap, None);
    }
    Ok(())
}

pub(super) fn extract_f32_tensor_from_mmap(
    mmap_bytes: &[u8],
    desc_opt: &Option<TensorDesc>,
    expected_len: usize,
) -> Result<Option<Vec<f32>>, String> {
    let Some(d) = desc_opt.as_ref() else {
        return Ok(None);
    };
    let safe_name = || geru_format::sanitize_for_terminal(&d.name);
    let start = usize::try_from(d.abs_file_offset)
        .map_err(|_| format!("Tensor '{}' offset overflow", safe_name()))?;
    let blen = usize::try_from(d.byte_len)
        .map_err(|_| format!("Tensor '{}' byte_len overflow", safe_name()))?;
    let end = start
        .checked_add(blen)
        .filter(|&e| e <= mmap_bytes.len())
        .ok_or_else(|| format!("Tensor '{}' out of mmap bounds", safe_name()))?;
    let slice = &mmap_bytes[start..end];
    if d.ggml_type == GgmlType::Q8_0 {
        let mut out = vec![0.0f32; expected_len];
        let n_blocks = expected_len / 32;
        if slice.len() < n_blocks * 34 {
            return Err(format!("Q8_0 tensor '{}' truncated", safe_name()));
        }
        for b in 0..n_blocks {
            let blk = &slice[b * 34..(b + 1) * 34];
            let scale = crate::quant::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for j in 0..32 {
                out[b * 32 + j] = (blk[2 + j] as i8 as f32) * scale;
            }
        }
        return Ok(Some(out));
    }
    Ok(extract_1d_f32_from_mmap(mmap_bytes, desc_opt, expected_len))
}

#[inline]
pub(super) fn identity_rope_table(max_seq_len: usize, head_dim: usize) -> RopeTable {
    let len = max_seq_len.saturating_mul(head_dim / 2);
    RopeTable {
        max_seq_len,
        head_dim,
        rope_theta: 0.0,
        rope_neox: false,
        cos_table: vec![1.0f32; len],
        sin_table: vec![0.0f32; len],
    }
}

impl CudaGpuEngine {
    /// Streams `[abs_offset .. abs_offset + total_bytes)` to VRAM `dst_ptr` using bounded `CUDA_UPLOAD_CHUNK_BYTES`
    /// ping-pong buffers (`NvmeDirectReader` when available, otherwise chunked mmap copy + immediate page eviction).
    pub(super) fn upload_file_span_chunked(
        ctx: &CudaContext,
        nvme_reader: Option<&mut NvmeDirectReader>,
        mmap: &MemoryMappedModel,
        abs_offset: u64,
        total_bytes: usize,
        dst_ptr: CUdeviceptr,
        stream_dma: CUstream,
    ) -> Result<(), String> {
        let api = &ctx.api;
        if total_bytes == 0 {
            return Ok(());
        }
        let chunk_cap = CUDA_UPLOAD_CHUNK_BYTES
            .min(align_up_usize(total_bytes, NVME_SECTOR_BYTES))
            .max(NVME_SECTOR_BYTES);
        if let Some(nr) = nvme_reader {
            let num_chunks = total_bytes.div_ceil(chunk_cap);
            let n_bufs = if num_chunks > 1 { 2 } else { 1 };
            let buf_bytes = align_up_usize(chunk_cap + NVME_SECTOR_BYTES, NVME_SECTOR_BYTES);
            let mut bufs = Vec::with_capacity(n_bufs);
            let mut nv_slots = Vec::with_capacity(n_bufs);
            let mut dma_evs: Vec<CUevent> = Vec::with_capacity(n_bufs);
            let mut init_err = None;
            for _ in 0..n_bufs {
                let mut b = match CudaPinnedHostBuf::alloc(ctx, buf_bytes, CU_MEMHOSTALLOC_PORTABLE) {
                    Ok(b) => b,
                    Err(e) => {
                        init_err = Some(e);
                        break;
                    }
                };
                let sl = match NvmeAsyncSlot::new() {
                    Ok(sl) => sl,
                    Err(e) => {
                        b.destroy(api);
                        init_err = Some(e);
                        break;
                    }
                };
                let mut ev: CUevent = ptr::null_mut();
                if let Err(e) = ctx.check_driver_rc(
                    // SAFETY: Active context is bound and `ev` is writable stack storage.
                    unsafe { (api.cu_event_create)(&mut ev, CU_EVENT_DISABLE_TIMING) },
                    "cuEventCreate(span_upload)",
                ) {
                    b.destroy(api);
                    init_err = Some(e);
                    break;
                }
                bufs.push(b);
                nv_slots.push(sl);
                dma_evs.push(ev);
            }
            if let Some(e) = init_err {
                // SAFETY: Destroy unrecorded events created in the partial loop above.
                unsafe {
                    for ev in dma_evs {
                        let _ = (api.cu_event_destroy)(ev);
                    }
                }
                for mut b in bufs {
                    b.destroy(api);
                }
                return Err(e);
            }
            let mut nv_guard = NvmeSlotsDrainGuard::new(nr, nv_slots);
            let first_len = total_bytes.min(chunk_cap);
            let mut run_res = {
                let (nr_mut, slots_mut) = nv_guard.parts();
                // SAFETY: `bufs[0]` is pinned and outlives `nv_guard`.
                unsafe {
                    nr_mut.start_read_raw_async(
                        abs_offset,
                        first_len,
                        bufs[0].ptr,
                        bufs[0].bytes,
                        &mut slots_mut[0],
                    )
                }
            };
            if run_res.is_ok() {
                for c in 0..num_chunks {
                    let s = c % n_bufs;
                    let (pad, got) = {
                        let (nr_mut, slots_mut) = nv_guard.parts();
                        match nr_mut.wait_read_async(&mut slots_mut[s]) {
                            Ok(v) => v,
                            Err(e) => {
                                run_res = Err(e);
                                break;
                            }
                        }
                    };
                    if let Err(e) = ctx.check_driver_rc(
                        // SAFETY: `bufs[s]` finished NVMe read and `pad + got <= bufs[s].bytes`; `dst_ptr` covers `total_bytes`.
                        unsafe {
                            (api.cu_memcpy_htod_async)(
                                dst_ptr + (c * chunk_cap) as u64,
                                bufs[s].ptr.add(pad) as *const c_void,
                                got,
                                stream_dma,
                            )
                        },
                        "cuMemcpyHtoDAsync(span_nvme)",
                    ) {
                        run_res = Err(e);
                        break;
                    }
                    if let Err(e) = ctx.check_driver_rc(
                        // SAFETY: `dma_evs[s]` and `stream_dma` are live handles in the current context.
                        unsafe { (api.cu_event_record)(dma_evs[s], stream_dma) },
                        "cuEventRecord(span_nvme)",
                    ) {
                        run_res = Err(e);
                        break;
                    }
                    if c + 1 < num_chunks {
                        let ns = (c + 1) % n_bufs;
                        if c + 1 >= n_bufs {
                            if let Err(e) = ctx.check_driver_rc(
                                // SAFETY: Wait for prior H2D on `bufs[ns]` before queueing next NVMe read into `bufs[ns]`.
                                unsafe { (api.cu_event_synchronize)(dma_evs[ns]) },
                                "cuEventSynchronize(span_nvme)",
                            ) {
                                run_res = Err(e);
                                break;
                            }
                        }
                        let next_off = (c + 1) * chunk_cap;
                        let next_len = (total_bytes - next_off).min(chunk_cap);
                        let (nr_mut, slots_mut) = nv_guard.parts();
                        // SAFETY: Previous H2D using `bufs[ns]` has completed above and `bufs[ns]` outlives `nv_guard`.
                        if let Err(e) = unsafe {
                            nr_mut.start_read_raw_async(
                                abs_offset + next_off as u64,
                                next_len,
                                bufs[ns].ptr,
                                bufs[ns].bytes,
                                &mut slots_mut[ns],
                            )
                        } {
                            run_res = Err(e);
                            break;
                        }
                    }
                }
            }
            let sync_res = ctx.check_driver_rc(
                // SAFETY: Drain `stream_dma` so all `cuMemcpyHtoDAsync` reads from `bufs` finish before freeing `bufs`.
                unsafe { (api.cu_stream_synchronize)(stream_dma) },
                "cuStreamSynchronize(span_nvme)",
            );
            drop(nv_guard);
            // SAFETY: `stream_dma` was synchronized above.
            unsafe {
                for ev in dma_evs {
                    let _ = (api.cu_event_destroy)(ev);
                }
            }
            for mut b in bufs {
                b.destroy(api);
            }
            run_res?;
            return sync_res;
        }

        let buf_len = chunk_cap.min(total_bytes).max(4096);
        let mut stg = CudaPinnedHostBuf::alloc(ctx, buf_len, CU_MEMHOSTALLOC_PORTABLE)?;
        let mut off = 0usize;
        let mut res = Ok(());
        while off < total_bytes {
            let len = (total_bytes - off).min(buf_len);
            // SAFETY: `stg.ptr` covers `buf_len >= len` writable bytes; source pages are evicted after copy.
            if let Err(e) = unsafe {
                copy_mmap_span_to_staging_and_evict(
                    stg.ptr,
                    mmap,
                    (abs_offset as usize).saturating_add(off),
                    len,
                )
            } {
                res = Err(e);
                break;
            }
            if let Err(e) = ctx.check_driver_rc(
                // SAFETY: `stg.ptr` covers `len` staged bytes and `dst_ptr + off` is within the allocated device buffer.
                unsafe {
                    (api.cu_memcpy_htod_async)(
                        dst_ptr + off as u64,
                        stg.ptr as *const c_void,
                        len,
                        stream_dma,
                    )
                },
                "cuMemcpyHtoDAsync(span_mmap)",
            ) {
                res = Err(e);
                break;
            }
            if let Err(e) = ctx.check_driver_rc(
                // SAFETY: Synchronize before reusing `stg` for the next chunk or destroying it.
                unsafe { (api.cu_stream_synchronize)(stream_dma) },
                "cuStreamSynchronize(span_mmap)",
            ) {
                res = Err(e);
                break;
            }
            off += len;
        }
        stg.destroy(api);
        res
    }

    /// On `SM 8.0+` GPUs with persisting L2 cache support, dynamically scale persisting
    /// L2 reservation & window sizes for hot `scratch_buf` activations (plus prefix-KV/meta/rope budget)
    /// and apply streaming eviction for cold `layers_buf` transfers. Graceful no-op on `SM 7.5`.
    pub(super) fn configure_l2_pinning(&mut self) {
        self.l2_pin_configured = false;
        let plan = plan_l2_access_policy(
            &self.ctx.arch_profile,
            self.scratch.aux_q_pos_off as usize,
            self.vram_prefix_cache_bytes() as usize,
            self.meta_buf.bytes as usize,
            self.rope_buf.bytes as usize,
            self.layers_buf.bytes as usize,
        );
        if !plan.supported {
            return;
        }
        let api = &self.ctx.api;
        if api
            .ctx_set_limit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, plan.reserve_bytes)
            .is_err()
        {
            return;
        }
        if plan.compute_win_bytes > 0 {
            let win = CUaccessPolicyWindow {
                base_ptr: self.scratch_buf.ptr as *mut c_void,
                num_bytes: plan.compute_win_bytes,
                hit_ratio: 1.0,
                hit_prop: CU_ACCESS_PROPERTY_PERSISTING,
                miss_prop: CU_ACCESS_PROPERTY_STREAMING,
            };
            if api
                .stream_set_access_policy_window(self.stream_compute, win)
                .is_ok()
            {
                self.l2_pin_configured = true;
            }
        }
        if plan.dma_stream_win_bytes > 0 && !self.stream_dma.is_null() {
            let dma_win = CUaccessPolicyWindow {
                base_ptr: self.layers_buf.ptr as *mut c_void,
                num_bytes: plan.dma_stream_win_bytes,
                hit_ratio: 1.0,
                hit_prop: CU_ACCESS_PROPERTY_STREAMING,
                miss_prop: CU_ACCESS_PROPERTY_STREAMING,
            };
            let _ = api.stream_set_access_policy_window(self.stream_dma, dma_win);
        }
    }

    #[inline]
    pub(super) fn verify_tokens_in_vocab(&self, token_ids: &[u32]) -> Result<(), GeruError> {
        if self.vocab_rows == 0 {
            return Ok(());
        }
        for &tid in token_ids {
            if (tid as usize) >= self.vocab_rows {
                return Err(GeruError::TokenOutOfVocabulary {
                    token_id: tid,
                    vocab_size: self.vocab_rows as u64,
                });
            }
        }
        Ok(())
    }

    #[inline]
    pub(super) fn needs_f32_input(&self) -> bool {
        self.use_layer_norm
            || self.post_norm
            || self.has_position_embd
            || self.has_token_embd_norm
            || self.has_token_types
    }

    #[inline]
    pub(super) fn default_cuda_scratch_flags(
        head_dim: usize,
        ffn_needs_f32: bool,
        need_x_collapse: bool,
    ) -> ScratchLayoutFlags {
        let q_is_f16 = head_dim == 64 || head_dim == 128 || head_dim == 256;
        ScratchLayoutFlags {
            max_transient_tokens: Some(CUDA_CAUSAL_CHUNK_TOKENS),
            ffn_needs_f32,
            cuda_i8_norm_only: true,
            q_is_f16,
            need_x_collapse,
            need_q_u: q_is_f16,
            need_attn_weights: false,
        }
    }

    #[inline]
    pub(super) fn io_bytes_for_cap(
        cap_x_tokens: usize,
        cap_transient_tokens: usize,
        cap_kv_stride: usize,
        d_model: usize,
        n_heads: usize,
        need_attn_weights: bool,
        f32_input: bool,
    ) -> (usize, usize) {
        let elem_bytes = if f32_input { 4 } else { 2 };
        let in_b = (align_up_u64((cap_transient_tokens * d_model * elem_bytes) as u64, 256)
            + align_up_u64((cap_x_tokens * 4) as u64, 256)
            + align_up_u64((cap_x_tokens * 4) as u64, 256)
            + align_up_u64((cap_kv_stride * 4) as u64, 256)
            + align_up_u64((cap_transient_tokens * 8) as u64, 256)
            + align_up_u64((cap_transient_tokens * 8) as u64, 256)
            + 3 * align_up_u64((cap_transient_tokens * 4) as u64, 256)) as usize;
        let attn_w_b = if need_attn_weights {
            align_up_u64((n_heads * cap_kv_stride * 4) as u64, 256)
        } else {
            0
        };
        let out_b = (align_up_u64((cap_transient_tokens * d_model * 4) as u64, 256) + attn_w_b)
            as usize;
        (in_b.max(4096), out_b.max(4096))
    }

    pub fn format_residency_banner(&self) -> String {
        let (_total, used, _free) = self.ctx.query_vram_usage();
        let mode = if self.use_layer_norm {
            "GpuTcI8(LayerNorm)"
        } else {
            "GpuTcI8(IMMA)"
        };
        let kv_vram_bytes = self
            .vram_prefix_cache
            .as_ref()
            .map_or(0, |p| p.buf.bytes);
        let weights_vram_bytes = self.layers_buf.bytes
            + self.meta_buf.bytes
            + self.rope_buf.bytes
            + self.vocab_vram_buf.as_ref().map_or(0, |b| b.bytes);
        let scratch_bytes = self.scratch_buf.bytes + self.splitk_partial_buf.bytes;
        super::format_startup_residency_banner(
            "CUDA",
            &self.ctx.device_info,
            mode,
            self.pinned_layers,
            self.pinned_ram_layers,
            self.nvme_stream_layers,
            self.num_layers,
            weights_vram_bytes,
            kv_vram_bytes,
            scratch_bytes,
            used,
            Some(self.is_resident || !self.pinned_overflow_layers.is_empty()),
        )
    }

    #[cfg(windows)]
    #[inline]
    pub(super) fn wddm_pacing_checkpoint(&self, stream: CUstream, op: &str) -> Result<(), GeruError> {
        // SAFETY: `stream` is a valid non-null stream owned by `self` in the active context.
        let rc = unsafe { (self.ctx.api.cu_stream_synchronize)(stream) };
        self.ctx
            .check_driver_rc(rc, op)
            .map_err(GeruError::Custom)?;
        Ok(())
    }

    /// Queries a CUDA stream non-blockingly (`CUDA_SUCCESS` / `CUDA_ERROR_NOT_READY`) to flush the
    /// Windows WDDM UMD command queue without draining async compute/DMA overlap, surfacing fatal faults.
    #[inline]
    pub(super) fn flush_wddm_stream_nonblocking(&self, stream: CUstream) -> Result<(), GeruError> {
        if let Some(sq) = self.ctx.api.cu_stream_query {
            // SAFETY: `stream` is a live `CUstream` handle; `cuStreamQuery` does not mutate host pointers.
            let rc = unsafe { sq(stream) };
            if rc != CUDA_SUCCESS && rc != CUDA_ERROR_NOT_READY {
                return self
                    .ctx
                    .check_driver_rc(rc, "cuStreamQuery(wddm_flush)")
                    .map_err(GeruError::Custom);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_graphed_layer_step(
        &self,
        l_idx: usize,
        w_ptr: u64,
        seq_len: usize,
        kv_len: usize,
        kv_stride: usize,
        kv_write_offset: usize,
        pos_offset: usize,
        q_pos_ptr: u64,
        kv_blk_ptr: u64,
        doc_sp_ptr: u64,
        mask_type: u32,
        l1_target: L1SliceTarget,
        capture_rerank_weights: bool,
        factor_l0_layer0: Option<(usize, u64)>,
        bf16_staging_dev_ptr: u64,
        attn_norm_fused: bool,
        final_pool_opt: Option<(usize, bool, u64)>,
        vram_prefix_meta: Option<(u64, usize, u64, u64, u64)>,
    ) -> (bool, bool) {
        if let Some((_, pfx_len, pfx_ptr, v_off, l_stride)) = vram_prefix_meta {
            let src_k = pfx_ptr + (l_idx as u64) * l_stride;
            self.dispatch_prefix_kv_splice(
                self.stream_compute,
                src_k,
                src_k + v_off,
                pfx_len,
                kv_stride,
                &mut None,
            );
        }
        let is_final = l_idx + 1 == self.num_layers;
        let next_cls_m1 = l_idx + 2 == self.num_layers
            && matches!(l1_target, L1SliceTarget::Single(0))
            && mask_type == 0
            && doc_sp_ptr == 0
            && q_pos_ptr == 0
            && !capture_rerank_weights;
        let next_needs_f32 = l_idx + 2 == self.num_layers
            && matches!(l1_target, L1SliceTarget::Single(_))
            && !next_cls_m1
            && !(self.d_model % 128 == 0 && self.q_dim % 16 == 0);
        let aw_ptr = if capture_rerank_weights && is_final {
            self.scratch.aux_attn_weights_bda
        } else {
            0
        };
        self.record_layer_forward(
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
            aw_ptr,
            if is_final { l1_target } else { L1SliceTarget::None },
            if l_idx == 0 { factor_l0_layer0 } else { None },
            if l_idx == 0 { bf16_staging_dev_ptr } else { 0 },
            attn_norm_fused,
            !next_cls_m1,
            next_needs_f32,
            if is_final { final_pool_opt } else { None },
            false,
            0,
            None,
        )
    }

    #[inline]
    pub fn layer_plans(&self) -> &[LayerPlanGpu] {
        &self.layer_plans
    }

    #[inline]
    pub(super) fn effective_imma_per_row(&self) -> bool {
        self.fast_per_row || self.all_weights_i8_row || crate::geru_env::gpu_imma_per_row()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn predict_step_next_norm_fused(
        &self,
        l_idx: usize,
        seq_len: usize,
        mask_type: u32,
        doc_sp_ptr: u64,
        q_pos_ptr: u64,
        capture_rerank_weights: bool,
        l1_target: L1SliceTarget,
    ) -> bool {
        if self.post_norm || self.use_layer_norm || l_idx + 1 >= self.num_layers {
            return false;
        }
        let nb = &self.meta.layers[l_idx];
        let next_nb = &self.meta.layers[l_idx + 1];
        if nb.ffn_post_norm != 0 || next_nb.attn_post_norm != 0 {
            return false;
        }
        let next_cls_m1 = l_idx + 2 == self.num_layers
            && matches!(l1_target, L1SliceTarget::Single(0))
            && mask_type == 0
            && doc_sp_ptr == 0
            && q_pos_ptr == 0
            && !capture_rerank_weights;
        if next_cls_m1 {
            return false;
        }
        let next_needs_f32 = l_idx + 2 == self.num_layers
            && matches!(l1_target, L1SliceTarget::Single(_))
            && !(self.d_model % 128 == 0 && self.q_dim % 16 == 0);
        let imma_per_row = self.effective_imma_per_row();
        let (dmodel_norm_i8_bit, _, _, _) = imma_act_flags_for_k(self.d_model, imma_per_row);
        let qkv_norm_xform = (if self.fwht_qkv { 4096u32 } else { 0 })
            | (if self.fwht_qkv_2pass { 65536u32 } else { 0 })
            | (if self.fold_attn_gamma { 8192u32 } else { 0 });
        let mut nf = 256u32 | dmodel_norm_i8_bit | qkv_norm_xform;
        if next_needs_f32 {
            nf |= 4u32;
        }
        let m_active = seq_len;
        let plan = &self.layer_plans[l_idx];
        if plan.down.kind == GpuWeightKind::None {
            return false;
        }
        let n_dim = plan.down.out_dim;
        let k_dim = plan.down.in_dim;
        let can_next_gamma = next_nb.attn_norm != 0 || (nf & 8192) != 0;
        let can_nf = can_next_gamma
            && n_dim <= 4096
            && n_dim.is_multiple_of(32)
            && (nf & 256) != 0;
        if !can_nf {
            return false;
        }
        if m_active <= 4 {
            let use_v4 = k_dim.is_multiple_of(128) && n_dim.is_multiple_of(16);
            if !use_v4 {
                return false;
            }
            let gx = n_dim / 16;
            let sm_count = (self.ctx.sm_count.max(1)) as u32;
            let n_kg = k_dim / 128;
            let slice_bytes = (m_active as u64) * u64::from(n_dim) * 4u64;
            let max_budget = if slice_bytes > 0 {
                (self.splitk_partial_buf.bytes / slice_bytes) as u32
            } else {
                1
            };
            let target = sm_count.saturating_mul(14);
            let split_k = if gx < target && n_kg >= 4 && max_budget >= 2 {
                target.div_ceil(gx.max(1)).min(n_kg / 2).min(max_budget).min(8).max(1)
            } else if n_kg >= 2 && max_budget >= 2 {
                2.min(max_budget)
            } else {
                1
            };
            split_k > 1
        } else {
            let is_non_gated = plan.gate_up_twin.is_none() && plan.gate.kind == GpuWeightKind::None;
            let down_uses_row_m128 = if m_active >= 64
                && !is_non_gated
                && plan.down.kind == GpuWeightKind::GpuTcI8Row
            {
                let use_row_m128_gu = imma_per_row
                    && plan.gate_up_twin.is_none()
                    && plan.gate.kind == GpuWeightKind::GpuTcI8Row
                    && plan.up.kind == GpuWeightKind::GpuTcI8Row
                    && self.d_ffn > 64;
                let f32_need_bytes = (m_active as u64) * (self.d_ffn as u64) * 4u64;
                let has_f32_out =
                    self.scratch.gate_bda != 0 || f32_need_bytes <= self.splitk_partial_buf.bytes;
                let f16_data_bytes = (m_active as u64) * (self.d_ffn as u64) * 2u64;
                let f16_amax_off = (f16_data_bytes + 255u64) & !255u64;
                let f16_amax_need_bytes = f16_amax_off + (m_active as u64) * 4u64;
                let has_f16_amax_out = (self.scratch.gate_bda != 0
                    && f16_amax_need_bytes <= f32_need_bytes)
                    || f16_amax_need_bytes <= self.splitk_partial_buf.bytes;
                let (_, _, _, d_ffn_act_flags) = imma_act_flags_for_k(self.d_ffn, imma_per_row);
                let use_2p_wdown = self.fwht_wdown_2pass && (has_f16_amax_out || has_f32_out);
                let use_legacy_smooth = self.smooth_wdown
                    && !self.fwht_wdown_2pass
                    && use_row_m128_gu
                    && (((d_ffn_act_flags & 4096) != 0
                        && self.d_ffn.is_multiple_of(128)
                        && has_f16_amax_out)
                        || has_f32_out);
                use_2p_wdown || use_legacy_smooth
            } else {
                false
            };
            let is_ampere_plus = self.ctx.arch_profile.is_ampere_plus();
            let small_32t_n32 = is_ampere_plus && n_dim.div_ceil(64) < (self.ctx.sm_count.max(1) as u32);
            let cfg = if m_active <= 16 {
                GEMM_I8_TC_M16_CFG
            } else if m_active <= 32 {
                if !small_32t_n32 && n_dim >= 2048 && n_dim.is_multiple_of(64) {
                    GEMM_I8_TC_M32N64_CFG
                } else {
                    GEMM_I8_TC_M32_CFG
                }
            } else if n_dim <= 64 {
                GEMM_I8_TC_M32_CFG
            } else if down_uses_row_m128 {
                if prefer_m128n64_tile(&self.ctx.arch_profile, m_active, n_dim, true) {
                    GEMM_I8_TC_ROW_M128N64_CFG
                } else {
                    GEMM_I8_TC_ROW_M128_CFG
                }
            } else if m_active >= 128 {
                if prefer_m128n64_tile(&self.ctx.arch_profile, m_active, n_dim, false) {
                    GEMM_I8_TC_G128_M128N64_CFG
                } else if is_ampere_plus {
                    GEMM_I8_TC_G128_M128_CFG
                } else {
                    GEMM_I8_TC_M64_CFG
                }
            } else {
                GEMM_I8_TC_M64_CFG
            };
            let gx = n_dim.div_ceil(cfg.bn);
            let gy = (m_active as u32).div_ceil(cfg.bm);
            let base_wgs = gx * gy;
            self.choose_split_k(base_wgs, m_active, n_dim as usize, k_dim, true, 512) > 1
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn capture_tail_segment(
        &self,
        start_layer: usize,
        end_layer: usize,
        seq_len: usize,
        kv_len: usize,
        kv_stride: usize,
        kv_write_offset: usize,
        pos_offset: usize,
        q_pos_ptr: u64,
        kv_blk_ptr: u64,
        doc_sp_ptr: u64,
        mask_type: u32,
        l1_target: L1SliceTarget,
        capture_rerank_weights: bool,
        factor_l0_layer0: Option<(usize, u64)>,
        bf16_staging_dev_ptr: u64,
        in_attn_norm_fused: bool,
        final_pool_opt: Option<(usize, bool, u64)>,
        vram_prefix_meta: Option<(u64, usize, u64, u64, u64)>,
    ) -> Result<CudaTailGraphSegment, GeruError> {
        let api = &self.ctx.api;
        self.ctx
            .check_driver_rc(
                // SAFETY: `self.stream_compute` is idle/valid in thread-local capture mode.
                unsafe {
                    (api.cu_stream_begin_capture)(
                        self.stream_compute,
                        CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                    )
                },
                "cuStreamBeginCapture_v2(tail_seg)",
            )
            .map_err(GeruError::Custom)?;
        let mut seg_attn_fused = in_attn_norm_fused;
        let mut seg_pool_fused = false;
        let seg_cap_res = (|| -> Result<(), GeruError> {
            for seg_l in start_layer..end_layer {
                let w_ptr = self.layers_buf.ptr
                    + self.layer_plans[seg_l].pinned_vram_offset.unwrap_or(0);
                let (next_fused, p_fused) = self.record_graphed_layer_step(
                    seg_l,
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
                    seg_attn_fused,
                    final_pool_opt,
                    vram_prefix_meta,
                );
                seg_attn_fused = next_fused;
                if seg_l + 1 == self.num_layers {
                    seg_pool_fused = p_fused;
                }
            }
            self.take_launch_error()?;
            Ok(())
        })();
        let mut seg_graph: CUgraph = ptr::null_mut();
        // SAFETY: Always pair `cuStreamBeginCapture_v2` with `cuStreamEndCapture` before returning.
        let end_rc = unsafe { (api.cu_stream_end_capture)(self.stream_compute, &mut seg_graph) };
        if let Err(e) = seg_cap_res {
            if !seg_graph.is_null() {
                // SAFETY: Destroy aborted capture graph cleanly before propagating `e`.
                unsafe {
                    let _ = (api.cu_graph_destroy)(seg_graph);
                }
            }
            return Err(e);
        }
        self.ctx
            .check_driver_rc(end_rc, "cuStreamEndCapture(tail_seg)")
            .map_err(GeruError::Custom)?;
        let exec = match api.graph_instantiate(seg_graph) {
            Ok(ex) => {
                // SAFETY: `seg_graph` is no longer needed once instantiated into `ex`.
                unsafe {
                    let _ = (api.cu_graph_destroy)(seg_graph);
                }
                ex
            }
            Err(e) => {
                // SAFETY: Destroy `seg_graph` on instantiation error.
                unsafe {
                    let _ = (api.cu_graph_destroy)(seg_graph);
                }
                return Err(GeruError::Custom(e));
            }
        };
        Ok(CudaTailGraphSegment {
            in_attn_norm_fused,
            start_layer,
            end_layer,
            exec,
            out_attn_norm_fused: seg_attn_fused,
            out_pool_fused: seg_pool_fused,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn promote_overflow_layer_to_vram(
        &mut self,
        stream_idx: usize,
        v_slot: usize,
        nvme_stream_start: usize,
        h_slots: usize,
        collect_profile: bool,
        nvme_wait_ns_per_layer: &mut [f64],
    ) -> Result<u64, GeruError> {
        let ov_l = self.overflow_layer_indices[stream_idx];
        let len = self.layer_plans[ov_l].byte_len as usize;
        let is_tier2_ram = stream_idx < self.pinned_overflow_layers.len();
        let api = &self.ctx.api;
        let (voff, src_host_ptr) = {
            let ring = self.transfer_ring.as_mut().unwrap();
            let voff = ring.ring_vram_offset + (v_slot as u64) * ring.slot_stride;
            if is_tier2_ram {
                (voff, self.pinned_overflow_layers[stream_idx].ptr as *const c_void)
            } else {
                let nvme_idx = stream_idx - nvme_stream_start;
                let h_slot = nvme_idx % h_slots;
                if self.nvme_in_flight.get(h_slot).copied().unwrap_or(false) {
                    let nr = self.nvme_reader.as_ref().unwrap();
                    let t_nvme = collect_profile.then(std::time::Instant::now);
                    let wait_res = nr.wait_read_async(&mut self.nvme_slots[h_slot]);
                    if let Some(st) = t_nvme {
                        nvme_wait_ns_per_layer[ov_l] = st.elapsed().as_nanos() as f64;
                    }
                    self.nvme_in_flight[h_slot] = false;
                    let (pad, _) = wait_res.map_err(GeruError::Custom)?;
                    ring.host_head_pad[h_slot] = pad;
                }
                let pad = ring.host_head_pad[h_slot];
                // SAFETY: `pad + len <= ring.host_slots[h_slot].bytes` after NVMe sector alignment.
                (voff, unsafe {
                    ring.host_slots[h_slot].ptr.add(pad) as *const c_void
                })
            }
        };
        if let Some(ref ring) = self.transfer_ring {
            if ring.slot_pending[v_slot] {
                self.ctx
                    .check_driver_rc(
                        // SAFETY: Ensure compute finished reading `v_slot` before DMA overwrites it.
                        unsafe {
                            (api.cu_stream_wait_event)(
                                self.stream_dma,
                                ring.compute_done_events[v_slot],
                                0,
                            )
                        },
                        "cuStreamWaitEvent(compute_done->dma)",
                    )
                    .map_err(GeruError::Custom)?;
            }
            if collect_profile {
                self.dma_prof_events.record(api, self.stream_dma, ov_l * 2);
            }
            self.ctx
                .check_driver_rc(
                    // SAFETY: `src_host_ptr` is pinned and synchronized (`host_slots` or `pinned_overflow_layers`) and covers `len` bytes.
                    unsafe {
                        (api.cu_memcpy_htod_async)(
                            self.layers_buf.ptr + voff,
                            src_host_ptr,
                            len,
                            self.stream_dma,
                        )
                    },
                    "cuMemcpyHtoDAsync(stream_slot)",
                )
                .map_err(GeruError::Custom)?;
            if collect_profile {
                self.dma_prof_events
                    .record(api, self.stream_dma, ov_l * 2 + 1);
            }
            if !is_tier2_ram && h_slots > 0 {
                let nvme_idx = stream_idx - nvme_stream_start;
                let h_slot = nvme_idx % h_slots;
                self.ctx
                    .check_driver_rc(
                        // SAFETY: Record completion of H2D copy from `host_slots[h_slot]` before recycling `h_slot`.
                        unsafe {
                            (api.cu_event_record)(ring.host_dma_done_events[h_slot], self.stream_dma)
                        },
                        "cuEventRecord(host_dma_done)",
                    )
                    .map_err(GeruError::Custom)?;
            }
            self.ctx
                .check_driver_rc(
                    // SAFETY: Record completion of `v_slot` upload on `stream_dma` for `stream_compute` to wait on.
                    unsafe {
                        (api.cu_event_record)(ring.vram_dma_done_events[v_slot], self.stream_dma)
                    },
                    "cuEventRecord(vram_dma_done)",
                )
                .map_err(GeruError::Custom)?;
        }
        self.flush_wddm_stream_nonblocking(self.stream_dma)?;
        self.dma_bytes_transferred += len as u64;
        Ok(voff)
    }

    pub(super) fn recycle_nvme_host_slot(
        &mut self,
        h_slot: usize,
        next_nvme_s: usize,
        mmap: &MemoryMappedModel,
    ) -> Result<(), GeruError> {
        let api = &self.ctx.api;
        let ring = self.transfer_ring.as_mut().unwrap();
        self.ctx
            .check_driver_rc(
                // SAFETY: Wait for prior H2D copy out of `host_slots[h_slot]` before reusing it.
                unsafe { (api.cu_event_synchronize)(ring.host_dma_done_events[h_slot]) },
                "cuEventSynchronize(host_dma_done)",
            )
            .map_err(GeruError::Custom)?;
        let next_nvme = self.overflow_layer_indices[next_nvme_s];
        let next_plan = &self.layer_plans[next_nvme];
        let next_len = next_plan.byte_len as usize;
        let mut queued_nvme = false;
        if next_plan.contiguous_from_layers_region {
            if let Some(ref mut nr) = self.nvme_reader {
                // SAFETY: `host_slots[h_slot]` was synchronized above and stays live for the engine lifetime.
                unsafe {
                    nr.start_read_raw_async(
                        next_plan.layers_region_start,
                        next_len,
                        ring.host_slots[h_slot].ptr,
                        ring.host_slots[h_slot].bytes,
                        &mut self.nvme_slots[h_slot],
                    )
                }
                .map_err(GeruError::Custom)?;
                self.nvme_in_flight[h_slot] = true;
                queued_nvme = true;
            }
        }
        if !queued_nvme {
            // SAFETY: `host_slots[h_slot]` was synchronized above and covers `next_plan.byte_len` bytes.
            unsafe {
                stage_layer_into_host_ptr(
                    self.onload_repack_plans.as_deref(),
                    &self.onload_ffn_norms,
                    self.onload_threads,
                    next_nvme,
                    ring.host_slots[h_slot].ptr,
                    next_plan,
                    mmap,
                )
            }
            .map_err(GeruError::Custom)?;
            ring.host_head_pad[h_slot] = 0;
        }
        Ok(())
    }

    pub fn clear_graph_cache(&mut self) {
        self.ctx.bind_for_teardown();
        let api = &self.ctx.api;
        for (_, mut cached) in self.graph_cache.drain(..) {
            cached.destroy(api);
        }
    }

    pub fn clear_prefix_cache(&mut self) {
        self.ctx.bind_for_teardown();
        if let Some(mut pfx) = self.vram_prefix_cache.take() {
            // SAFETY: Ensure GPU work referencing `pfx.buf` completes before destroying it.
            unsafe {
                let _ = (self.ctx.api.cu_stream_synchronize)(self.stream_compute);
            }
            pfx.buf.destroy(&self.ctx.api);
            self.clear_graph_cache();
        }
        self.sync_accounted_vram();
    }

    #[inline]
    pub fn graph_cache_len(&self) -> usize {
        self.graph_cache.len()
    }

    #[inline]
    pub fn graph_cache_hits(&self) -> u64 {
        self.graph_cache_hits
    }

    #[inline]
    pub fn graph_cache_captures(&self) -> u64 {
        self.graph_cache_captures
    }

    #[inline]
    pub fn vram_prefix_cache_id(&self) -> Option<u64> {
        self.vram_prefix_cache.as_ref().map(|p| p.id)
    }

    #[inline]
    pub fn vram_prefix_cache_bytes(&self) -> u64 {
        self.vram_prefix_cache.as_ref().map_or(0, |p| p.buf.bytes)
    }

    #[inline]
    pub fn last_pass_per_layer_syncs(&self) -> usize {
        self.last_pass_per_layer_syncs
    }

    pub fn set_mrl_dim(&mut self, mrl_dim: Option<usize>) -> Result<(), GeruError> {
        if mrl_dim == Some(0) {
            return Err(GeruError::InvalidConfig(
                "--mrl-dim must be a positive integer (got 0)".to_string(),
            ));
        }
        let _ = self.ctx.make_current();
        if self.mrl_dim != mrl_dim {
            self.mrl_dim = mrl_dim;
            self.clear_graph_cache();
        }
        Ok(())
    }

    #[inline]
    pub(super) fn sync_accounted_vram(&mut self) {
        let alloc = self.current_allocated_vram_bytes();
        update_active_engine_vram_bytes(&mut self.accounted_vram_bytes, alloc);
    }

    pub(super) fn check_vram_growth_budget(&self, new_self_peak_vram: u64, what: &str) -> Result<(), GeruError> {
        if let Some(cap_mb) = self.max_vram_mb {
            let cap_bytes = cap_mb.saturating_mul(1024 * 1024);
            let other_engines_vram =
                active_engine_vram_bytes().saturating_sub(self.accounted_vram_bytes);
            let projected = other_engines_vram
                .saturating_add(new_self_peak_vram)
                .saturating_add(self.ctx.driver_ctx_vram_bytes);
            if projected > cap_bytes {
                let mib = 1024.0 * 1024.0;
                return Err(GeruError::Custom(format!(
                    "[GERU-CUDA] Runtime {} growth would require {:.1} MiB total VRAM (self={:.1} MiB + other_engines={:.1} MiB + ctx={:.1} MiB), exceeding --max-vram-mb {} MiB",
                    what,
                    projected as f64 / mib,
                    new_self_peak_vram as f64 / mib,
                    other_engines_vram as f64 / mib,
                    self.ctx.driver_ctx_vram_bytes as f64 / mib,
                    cap_mb,
                )));
            }
        }
        Ok(())
    }

    #[inline]
    pub(super) fn current_allocated_vram_bytes(&self) -> u64 {
        self.meta_buf.bytes
            + self.rope_buf.bytes
            + self.layers_buf.bytes
            + self.vocab_vram_buf.as_ref().map_or(0, |b| b.bytes)
            + self.scratch_buf.bytes
            + self.splitk_partial_buf.bytes
            + self.clock_prof_buf.as_ref().map_or(0, |b| b.bytes)
            + self.vram_prefix_cache.as_ref().map_or(0, |p| p.buf.bytes)
    }

    #[inline]
    pub(super) fn alloc_prefix_cache_id(&mut self) -> u64 {
        let id = self.next_prefix_cache_id;
        self.next_prefix_cache_id = self.next_prefix_cache_id.saturating_add(1).max(1);
        id
    }

    pub(super) fn try_alloc_vram_prefix_cache_buf(
        &self,
        prefix_len: usize,
    ) -> Option<(CudaDeviceBuf, usize, u64, u64)> {
        if self.num_layers == 0 || prefix_len == 0 || self.n_kv_heads == 0 || self.head_dim == 0 {
            return None;
        }
        let layer_kv_elems = self
            .n_kv_heads
            .checked_mul(prefix_len)?
            .checked_mul(self.head_dim)?;
        let layer_kv_bytes = layer_kv_elems.checked_mul(2)?;
        let v_offset_in_layer = align_up_u64(layer_kv_bytes as u64, VRAM_SUBALLOC_ALIGN);
        let layer_stride_bytes = v_offset_in_layer.checked_mul(2)?;
        let total_bytes = (self.num_layers as u64).checked_mul(layer_stride_bytes)?;

        if let Some(cap_mb) = self.max_vram_mb {
            let cap_bytes = cap_mb.saturating_mul(1024 * 1024);
            let other_engines_vram =
                active_engine_vram_bytes().saturating_sub(self.accounted_vram_bytes);
            let used_by_engine = self
                .current_allocated_vram_bytes()
                .saturating_add(other_engines_vram)
                .saturating_add(self.ctx.driver_ctx_vram_bytes);
            const MIB: u64 = 1024 * 1024;
            let graph_reserve = (cap_bytes / 64)
                .clamp(16 * MIB, 32 * MIB)
                .min(cap_bytes / 8);
            let headroom = graph_reserve
                .saturating_add((cap_bytes / 16).min(32 * MIB));
            if used_by_engine
                .saturating_add(total_bytes)
                .saturating_add(headroom)
                > cap_bytes
            {
                return None;
            }
        }
        let (_, _, free_vram) = self.ctx.query_vram_usage();
        const PREFIX_VRAM_HEADROOM_BYTES: u64 = 32 * 1024 * 1024;
        if free_vram > 0
            && total_bytes.saturating_add(PREFIX_VRAM_HEADROOM_BYTES) > free_vram
        {
            return None;
        }
        let buf = CudaDeviceBuf::alloc(&self.ctx, total_bytes).ok()?;
        Some((buf, layer_kv_bytes, v_offset_in_layer, layer_stride_bytes))
    }

    pub(super) fn ensure_vram_prefix_cache_for(
        &mut self,
        cache: &PinnedPrefixKvCache,
    ) -> Result<bool, GeruError> {
        if self.num_layers == 0 || cache.prefix_len == 0 {
            return Ok(false);
        }
        if cache.n_layers != self.num_layers
            || cache.n_kv_heads != self.n_kv_heads
            || cache.head_dim != self.head_dim
            || cache.per_layer_k.len() != self.num_layers
            || cache.per_layer_v.len() != self.num_layers
        {
            return Err(GeruError::Custom(format!(
                "CUDA prefix cache geometry mismatch: cache=({}, {}, {}, k={}, v={}), engine=({}, {}, {})",
                cache.n_layers,
                cache.n_kv_heads,
                cache.head_dim,
                cache.per_layer_k.len(),
                cache.per_layer_v.len(),
                self.num_layers,
                self.n_kv_heads,
                self.head_dim
            )));
        }
        let expected_layer_elems = cache
            .prefix_len
            .checked_mul(self.n_kv_heads)
            .and_then(|v| v.checked_mul(self.head_dim))
            .ok_or_else(|| GeruError::InvalidConfig("CUDA prefix cache layer size overflow".to_string()))?;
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
                    context: format!("CUDA prefix cache layer {l_idx} K/V slice too small"),
                });
            }
        }
        let kv_digest = compute_prefix_cache_digest(cache);
        if let Some(ref v) = self.vram_prefix_cache {
            if v.prefix_len == cache.prefix_len
                && v.n_layers == cache.n_layers
                && v.n_kv_heads == cache.n_kv_heads
                && v.head_dim == cache.head_dim
                && v.prefix_token_ids == cache.prefix_token_ids
                && v.kv_digest == kv_digest
            {
                return Ok(true);
            }
        }

        self.clear_prefix_cache();
        let Some((mut vram_buf, _layer_kv_bytes, v_offset_in_layer, layer_stride_bytes)) =
            self.try_alloc_vram_prefix_cache_buf(cache.prefix_len)
        else {
            return Ok(false);
        };
        self.vram_peak_dirty = true;
        let mut pfx_res = ActiveVramReservation::default();
        pfx_res.update(vram_buf.bytes);

        let total_bytes = vram_buf.bytes as usize;
        let api = &self.ctx.api;
        let Ok(mut stg) = CudaPinnedHostBuf::alloc(
            &self.ctx,
            total_bytes,
            CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_WRITECOMBINED,
        ) else {
            vram_buf.destroy(api);
            return Ok(false);
        };

        let p_len = cache.prefix_len;
        let n_kv = self.n_kv_heads;
        let hd = self.head_dim;
        let kv_dim = n_kv * hd;
        // SAFETY: `stg` holds `total_bytes >= num_layers * layer_stride_bytes` page-locked bytes.
        let stg_bytes = unsafe { stg.as_mut_slice::<u8>(total_bytes) };
        stg_bytes.fill(0);
        for l_idx in 0..self.num_layers {
            let k_base = (l_idx as u64 * layer_stride_bytes) as usize;
            let v_base = k_base + v_offset_in_layer as usize;
            let src_k = &cache.per_layer_k[l_idx];
            let src_v = &cache.per_layer_v[l_idx];
            for kv_h in 0..n_kv {
                for p in 0..p_len {
                    let src_off = p * kv_dim + kv_h * hd;
                    let dst_off = (kv_h * p_len + p) * hd * 2;
                    for d in 0..hd {
                        let k_f16 = f32_to_f16(src_k[src_off + d]).to_le_bytes();
                        let v_f16 = f32_to_f16(src_v[src_off + d]).to_le_bytes();
                        stg_bytes[k_base + dst_off + d * 2] = k_f16[0];
                        stg_bytes[k_base + dst_off + d * 2 + 1] = k_f16[1];
                        stg_bytes[v_base + dst_off + d * 2] = v_f16[0];
                        stg_bytes[v_base + dst_off + d * 2 + 1] = v_f16[1];
                    }
                }
            }
        }

        let up_res = self
            .ctx
            .check_driver_rc(
                // SAFETY: `stg.ptr` holds `total_bytes` of staged F16 KV data and `vram_buf` covers `total_bytes`.
                unsafe {
                    (api.cu_memcpy_htod_async)(
                        vram_buf.ptr,
                        stg.ptr as *const c_void,
                        total_bytes,
                        self.stream_compute,
                    )
                },
                "cuMemcpyHtoDAsync(vram_prefix_cache)",
            )
            .and_then(|()| {
                self.ctx.check_driver_rc(
                    // SAFETY: Synchronize before destroying staging buffer `stg`.
                    unsafe { (api.cu_stream_synchronize)(self.stream_compute) },
                    "cuStreamSynchronize(vram_prefix_cache)",
                )
            });
        stg.destroy(api);
        if let Err(e) = up_res {
            vram_buf.destroy(api);
            return Err(GeruError::Custom(e));
        }

        let id = self.alloc_prefix_cache_id();
        self.vram_prefix_cache = Some(CudaVramPrefixCache {
            id,
            prefix_token_ids: cache.prefix_token_ids.clone(),
            prefix_len: cache.prefix_len,
            n_layers: cache.n_layers,
            n_kv_heads: cache.n_kv_heads,
            head_dim: cache.head_dim,
            kv_digest,
            buf: vram_buf,
            v_offset_in_layer,
            layer_stride_bytes,
        });
        self.sync_accounted_vram();
        drop(pfx_res);
        self.configure_l2_pinning();
        Ok(true)
    }

    #[inline]
    pub(super) fn dispatch_prefix_kv_splice(
        &self,
        stream: CUstream,
        src_k_ptr: u64,
        src_v_ptr: u64,
        prefix_len: usize,
        kv_stride: usize,
        dispatch_tel: &mut Option<&mut GpuDispatchTelemetry>,
    ) {
        if prefix_len == 0 || self.n_kv_heads == 0 || self.head_dim == 0 {
            return;
        }
        let row_u32 = (prefix_len * (self.head_dim / 2)) as u32;
        if row_u32 == 0 {
            return;
        }
        let gx = row_u32.div_ceil(CUDA_PREFIX_SPLICE_THREADS * 4).max(1);
        let gy = (self.n_kv_heads * 2) as u32;
        let mut p = (
            src_k_ptr,
            src_v_ptr,
            self.scratch.k_hm_bda,
            self.scratch.v_hm_bda,
            self.n_kv_heads as u32,
            prefix_len as u32,
            kv_stride as u32,
            self.head_dim as u32,
        );
        let mut prm: [*mut c_void; 8] = [
            &mut p.0 as *mut _ as *mut c_void,
            &mut p.1 as *mut _ as *mut c_void,
            &mut p.2 as *mut _ as *mut c_void,
            &mut p.3 as *mut _ as *mut c_void,
            &mut p.4 as *mut _ as *mut c_void,
            &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void,
            &mut p.7 as *mut _ as *mut c_void,
        ];
        self.launch_kernel(
            &self.ctx.api,
            self.ctx.fns.prefix_kv_splice_f16,
            gx,
            gy,
            CUDA_PREFIX_SPLICE_THREADS,
            stream,
            &mut prm,
        );
        if let Some(dt) = dispatch_tel.as_deref_mut() {
            let wgs = u64::from(gx) * u64::from(gy);
            dt.record_dispatch("prefix_kv_splice_f16", DispatchCategory::Utility, wgs, wgs);
        }
    }

    #[inline]
    pub fn device_info(&self) -> &GpuDeviceInfo {
        &self.ctx.device_info
    }

    #[inline]
    pub fn last_detailed_profile(&self) -> Option<&GpuDetailedProfile> {
        self.last_detailed_profile.as_ref()
    }

    #[inline]
    pub fn set_shader_clock(&mut self, enabled: bool) {
        self.force_shader_clock = enabled;
    }

    #[inline]
    pub fn sample_peak_vram(&mut self) {
        self.vram_peak_dirty = false;
        let _ = self.ctx.take_vram_dirty();
        let _ = self.ctx.make_current();
        let (tot, board_used, _) = self.ctx.query_vram_usage();
        self.total_vram_bytes = self.total_vram_bytes.max(tot);
        let alloc = self.current_allocated_vram_bytes();
        let proc_used = self
            .vram_tracker
            .sample_bytes_with_nvml(self.ctx.nvml.as_ref())
            .unwrap_or_else(|| board_used.saturating_sub(self.baseline_board_vram_bytes))
            .max(alloc);
        self.peak_vram_bytes = self.peak_vram_bytes.max(proc_used);
    }

    pub fn memory_stats(&mut self) -> GpuMemoryStats {
        let _ = self.ctx.make_current();
        self.sample_peak_vram();
        let alloc_vram = self.current_allocated_vram_bytes();
        let ring_host_bytes: u64 = self
            .transfer_ring
            .as_ref()
            .map(|r| r.host_slots.iter().map(|s| s.bytes as u64).sum())
            .unwrap_or(0);
        let overflow_host_bytes: u64 = self
            .pinned_overflow_layers
            .iter()
            .map(|s| s.bytes as u64)
            .sum();
        let staging_bytes =
            (self.io_in_pinned.bytes
                + self.io_out_pinned.bytes
                + self.mapped_out_pinned.as_ref().map_or(0, |b| b.bytes)) as u64
                + ring_host_bytes
                + overflow_host_bytes;
        let mib = 1024.0 * 1024.0;
        GpuMemoryStats {
            resident_layers_vram_bytes: self.resident_layers_vram_bytes,
            allocated_vram_bytes: alloc_vram,
            meta_vram_bytes: self.meta_buf.bytes + self.rope_buf.bytes,
            scratch_vram_bytes: self.scratch_buf.bytes,
            staging_host_bytes: staging_bytes,
            peak_vram_mib: self.peak_vram_bytes as f64 / mib,
            total_vram_mib: self.total_vram_bytes as f64 / mib,
            pinned_layer_count: self.pinned_layers,
            stream_slot_count: self.stream_slots,
            is_resident: self.is_resident,
            dma_bytes_transferred: self.dma_bytes_transferred,
            pinned_ram_layer_count: self.pinned_ram_layers,
            nvme_stream_layer_count: self.nvme_stream_layers,
            pinned_ram_cache_bytes: overflow_host_bytes,
            non_layer_vram_bytes: self.non_layer_vram_bytes,
        }
    }

    pub(super) fn ensure_scratch_and_io_capacity(
        &mut self,
        req_x_tokens: usize,
        req_transient_tokens: usize,
        req_kv_stride: usize,
        need_x_collapse: bool,
        need_q_u: bool,
        need_attn_weights: bool,
    ) -> Result<(), GeruError> {
        self.ctx.make_current().map_err(GeruError::Custom)?;

        if req_kv_stride > self.rope_max_seq {
            let new_max = req_kv_stride.next_power_of_two().max(req_kv_stride);
            let new_rope = if self.has_position_embd {
                identity_rope_table(new_max, self.head_dim)
            } else {
                RopeTable::new_with_neox(new_max, self.head_dim, self.rope_theta, self.rope_neox)
            };
            let mut rope_bytes =
                Vec::with_capacity((new_rope.cos_table.len() + new_rope.sin_table.len()) * 4 + 512);
            let cos_off = 0u64;
            for &x in &new_rope.cos_table {
                rope_bytes.extend_from_slice(&x.to_le_bytes());
            }
            let sin_off = align_up_u64(rope_bytes.len() as u64, VRAM_SUBALLOC_ALIGN);
            rope_bytes.resize(sin_off as usize, 0);
            for &x in &new_rope.sin_table {
                rope_bytes.extend_from_slice(&x.to_le_bytes());
            }
            let projected_rope = self
                .current_allocated_vram_bytes()
                .saturating_sub(self.rope_buf.bytes)
                .saturating_add(rope_bytes.len() as u64);
            self.check_vram_growth_budget(projected_rope, "RoPE table")?;
            self.ctx
                .check_driver_rc(
                    // SAFETY: Wait for prior work using `self.rope_buf` before replacing and freeing it.
                    unsafe { (self.ctx.api.cu_stream_synchronize)(self.stream_compute) },
                    "cuStreamSynchronize(rope_grow)",
                )
                .map_err(GeruError::Custom)?;
            let mut new_rope_buf =
                CudaDeviceBuf::alloc(&self.ctx, rope_bytes.len() as u64).map_err(GeruError::Custom)?;
            self.vram_peak_dirty = true;
            let api = &self.ctx.api;
            if let Err(e) = self
                .ctx
                .check_driver_rc(
                    // SAFETY: `new_rope_buf` covers `rope_bytes.len()` bytes; synchronized below before `rope_bytes` drops.
                    unsafe {
                        (api.cu_memcpy_htod_async)(
                            new_rope_buf.ptr,
                            rope_bytes.as_ptr() as *const c_void,
                            rope_bytes.len(),
                            self.stream_compute,
                        )
                    },
                    "cuMemcpyHtoDAsync(rope_grow)",
                )
                .and_then(|()| {
                    self.ctx.check_driver_rc(
                        // SAFETY: Synchronize upload before replacing `self.rope_buf` and dropping `rope_bytes`.
                        unsafe { (api.cu_stream_synchronize)(self.stream_compute) },
                        "cuStreamSynchronize(rope_grow)",
                    )
                })
            {
                new_rope_buf.destroy(api);
                return Err(GeruError::Custom(e));
            }
            self.clear_graph_cache();
            let mut old_rope_buf = std::mem::replace(&mut self.rope_buf, new_rope_buf);
            old_rope_buf.destroy(&self.ctx.api);
            self.cos_table_ptr = self.rope_buf.ptr + cos_off;
            self.sin_table_ptr = self.rope_buf.ptr + sin_off;
            self.rope_max_seq = new_rope.max_seq_len;
            self.sync_accounted_vram();
        }

        let cur_transient = self.scratch.capacity_transient_tokens;
        let imma_per_row = self.effective_imma_per_row();
        let all_row_m128_gu = imma_per_row
            && req_transient_tokens >= 64
            && self.d_ffn > 64
            && (self.d_ffn % 128 == 0)
            && !self.layer_plans.is_empty()
            && self.layer_plans.iter().all(|p| {
                p.gate_up_twin.is_none()
                    && p.gate.kind == GpuWeightKind::GpuTcI8Row
                    && p.up.kind == GpuWeightKind::GpuTcI8Row
            });
        let wdown_p2_need_bytes = if all_row_m128_gu {
            (req_transient_tokens as u64)
                .saturating_mul(self.d_ffn as u64)
                .saturating_mul(2)
                .saturating_add((req_transient_tokens as u64).saturating_mul(4))
                .saturating_add(256)
        } else {
            (req_transient_tokens as u64)
                .saturating_mul(self.d_ffn as u64)
                .saturating_mul(4)
        };
        let need_ffn_f32 =
            self.fwht_wdown_2pass && wdown_p2_need_bytes > self.splitk_partial_buf.bytes;
        let need_flag_upgrade = (need_x_collapse && !self.scratch_flags.need_x_collapse)
            || (need_q_u && !self.scratch_flags.need_q_u)
            || (need_attn_weights && !self.scratch_flags.need_attn_weights)
            || (need_ffn_f32 && !self.scratch_flags.ffn_needs_f32);
        if req_x_tokens > self.scratch.capacity_tokens
            || req_transient_tokens > cur_transient
            || req_kv_stride > self.scratch.capacity_kv_stride
            || need_flag_upgrade
            || self.scratch_buf.ptr == 0
        {
            let new_tok = req_x_tokens
                .max(self.scratch.capacity_tokens)
                .next_power_of_two();
            let new_transient = req_transient_tokens
                .max(cur_transient)
                .next_power_of_two()
                .min(new_tok);
            let new_kv = req_kv_stride
                .max(self.scratch.capacity_kv_stride)
                .next_power_of_two();
            let mut new_flags = self.scratch_flags;
            new_flags.max_transient_tokens = Some(new_transient);
            new_flags.need_x_collapse |= need_x_collapse;
            new_flags.need_q_u |= need_q_u;
            new_flags.need_attn_weights |= need_attn_weights;
            new_flags.ffn_needs_f32 |= need_ffn_f32;
            let probe = ScratchVramLayout::build_with_flags(
                0,
                new_tok,
                new_kv,
                self.d_model,
                self.d_ffn,
                self.n_heads,
                self.head_dim,
                self.n_kv_heads,
                new_flags,
            );
            let cur_alloc = self.current_allocated_vram_bytes();
            let projected_scratch = cur_alloc
                .saturating_sub(self.scratch_buf.bytes)
                .saturating_add(probe.total_bytes);
            self.check_vram_growth_budget(projected_scratch, "scratch")?;
            self.ctx
                .check_driver_rc(
                    // SAFETY: Wait for any in-flight passes on `self.scratch_buf` before reallocation.
                    unsafe { (self.ctx.api.cu_stream_synchronize)(self.stream_compute) },
                    "cuStreamSynchronize(scratch_grow)",
                )
                .map_err(GeruError::Custom)?;
            // If transient old+new overlap would exceed --max-vram-mb while steady-state fits,
            // release old scratch first (after syncing compute stream) so WDDM/NVML peak never spikes over cap.
            let transient_exceeds_cap = self.max_vram_mb.is_some_and(|cap_mb| {
                let cap_bytes = cap_mb.saturating_mul(1024 * 1024);
                let other = active_engine_vram_bytes().saturating_sub(self.accounted_vram_bytes);
                other
                    .saturating_add(cur_alloc)
                    .saturating_add(probe.total_bytes)
                    .saturating_add(self.ctx.driver_ctx_vram_bytes)
                    > cap_bytes
            });
            if transient_exceeds_cap && self.scratch_buf.ptr != 0 {
                self.clear_graph_cache();
                self.scratch_buf.destroy(&self.ctx.api);
                self.scratch.capacity_tokens = 0;
                self.scratch.capacity_transient_tokens = 0;
                self.scratch.capacity_kv_stride = 0;
                self.sync_accounted_vram();
            }
            // Atomic alloc-before-destroy when transient fits so VRAM growth failure preserves previous buffers intact.
            let new_scratch_buf =
                CudaDeviceBuf::alloc(&self.ctx, probe.total_bytes).map_err(GeruError::Custom)?;
            self.vram_peak_dirty = true;
            self.clear_graph_cache();
            let mut old_scratch_buf = std::mem::replace(&mut self.scratch_buf, new_scratch_buf);
            old_scratch_buf.destroy(&self.ctx.api);
            self.scratch_flags = new_flags;
            self.scratch = ScratchVramLayout::build_with_flags(
                self.scratch_buf.ptr,
                new_tok,
                new_kv,
                self.d_model,
                self.d_ffn,
                self.n_heads,
                self.head_dim,
                self.n_kv_heads,
                new_flags,
            );
            self.sync_accounted_vram();
            self.configure_l2_pinning();
        }

        if req_x_tokens > self.io_cap_tokens
            || req_transient_tokens > self.io_cap_transient_tokens
            || req_kv_stride > self.io_cap_kv_stride
            || (need_attn_weights && !self.io_cap_attn_weights)
        {
            let new_tok = req_x_tokens.max(self.io_cap_tokens).next_power_of_two();
            let new_transient = req_transient_tokens
                .max(self.io_cap_transient_tokens)
                .next_power_of_two()
                .min(new_tok);
            let new_kv = req_kv_stride.max(self.io_cap_kv_stride).next_power_of_two();
            let new_attn_w = self.io_cap_attn_weights || need_attn_weights;
            self.ctx
                .check_driver_rc(
                    // SAFETY: Synchronize before reallocating `io_in_pinned` / `io_out_pinned`.
                    unsafe { (self.ctx.api.cu_stream_synchronize)(self.stream_compute) },
                    "cuStreamSynchronize(io_grow)",
                )
                .map_err(GeruError::Custom)?;
            let (in_b, out_b) = Self::io_bytes_for_cap(
                new_tok,
                new_transient,
                new_kv,
                self.d_model,
                self.n_heads,
                new_attn_w,
                self.needs_f32_input(),
            );
            let mut new_in = CudaPinnedHostBuf::alloc(
                &self.ctx,
                in_b,
                CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_WRITECOMBINED,
            )
            .map_err(GeruError::Custom)?;
            self.vram_peak_dirty = true;
            let new_out = match CudaPinnedHostBuf::alloc(&self.ctx, out_b, CU_MEMHOSTALLOC_PORTABLE) {
                Ok(b) => b,
                Err(e) => {
                    new_in.destroy(&self.ctx.api);
                    return Err(GeruError::Custom(e));
                }
            };
            self.clear_graph_cache();
            let mut old_in = std::mem::replace(&mut self.io_in_pinned, new_in);
            let mut old_out = std::mem::replace(&mut self.io_out_pinned, new_out);
            old_in.destroy(&self.ctx.api);
            old_out.destroy(&self.ctx.api);
            self.io_cap_tokens = new_tok;
            self.io_cap_transient_tokens = new_transient;
            self.io_cap_kv_stride = new_kv;
            self.io_cap_attn_weights = new_attn_w;
        }
        Ok(())
    }

    pub(super) fn gather_bf16_token_rows_raw(
        &mut self,
        token_ids: &[u32],
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
        mut on_row: impl FnMut(usize, &[u8]),
    ) -> Result<(), GeruError> {
        let raw_weights = mmap.global_tensor_slice(&vocab_embedder.token_embd)?;
        let row_bytes = self.d_model * 2;
        let num_rows = vocab_embedder.token_embd.dims.get(1).copied().unwrap_or(0) as usize;
        let track_strict = vocab_embedder.trim_cold_pages;

        for (p, &token_id) in token_ids.iter().enumerate() {
            let row_id = token_id as usize;
            if num_rows > 0 && row_id >= num_rows {
                return Err(GeruError::TokenOutOfVocabulary {
                    token_id,
                    vocab_size: num_rows as u64,
                });
            }
            let row_off = row_id.checked_mul(row_bytes).ok_or_else(|| {
                GeruError::InvalidTensorBounds {
                    name: format!("row_{}", row_id),
                    offset: u64::MAX,
                    size: row_bytes as u64,
                    file_size: raw_weights.len() as u64,
                }
            })?;
            let row_end = row_off.saturating_add(row_bytes);
            let row_slice = raw_weights.get(row_off..row_end).ok_or_else(|| {
                GeruError::InvalidTensorBounds {
                    name: format!("row_{}", row_id),
                    offset: row_off as u64,
                    size: row_bytes as u64,
                    file_size: raw_weights.len() as u64,
                }
            })?;
            on_row(p, row_slice);
            if track_strict {
                let abs_off = (vocab_embedder.token_embd.abs_file_offset as usize)
                    .saturating_add(row_off);
                self.vocab_strict_min_off = self.vocab_strict_min_off.min(abs_off);
                self.vocab_strict_max_off =
                    self.vocab_strict_max_off.max(abs_off.saturating_add(row_bytes));
                self.vocab_strict_touched_bytes =
                    self.vocab_strict_touched_bytes.saturating_add(row_bytes);
            }
        }
        if track_strict
            && self.vocab_strict_touched_bytes >= 8 * 1024 * 1024
            && self.vocab_strict_max_off > self.vocab_strict_min_off
        {
            mmap.trim_mapped_file_span(
                self.vocab_strict_min_off,
                self.vocab_strict_max_off - self.vocab_strict_min_off,
            );
            self.vocab_strict_touched_bytes = 0;
            self.vocab_strict_min_off = usize::MAX;
            self.vocab_strict_max_off = 0;
        }
        Ok(())
    }

    pub(super) fn stage_tokens_bf16(
        &mut self,
        token_ids: &[u32],
        elem_off: usize,
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
    ) -> Result<(), GeruError> {
        let count = token_ids.len();
        let needed_elems = elem_off + count * self.d_model;
        let needed_bytes = needed_elems * 2;
        if needed_bytes > self.io_in_pinned.bytes {
            return Err(GeruError::Custom("CUDA input pinned buffer too small".to_string()));
        }

        if vocab_embedder.token_embd.ggml_type == GgmlType::BF16
            && vocab_embedder.embed_scale == 1.0
            && !vocab_embedder.hot_cache_enabled
        {
            let d_model = self.d_model;
            let row_bytes = d_model * 2;
            // SAFETY: `elem_off * 2 <= self.io_in_pinned.bytes` was checked when staging offsets.
            let dst_base = unsafe { self.io_in_pinned.ptr.add(elem_off * 2) };
            return self.gather_bf16_token_rows_raw(token_ids, vocab_embedder, mmap, |p, row_slice| {
                // SAFETY: `io_in_pinned` holds >= `needed_bytes`, and `row_slice` is `row_bytes` long.
                unsafe {
                    ptr::copy_nonoverlapping(row_slice.as_ptr(), dst_base.add(p * row_bytes), row_bytes);
                }
            });
        }

        let elems = count * self.d_model;
        if self.host_inputs_f32.len() < elems {
            self.host_inputs_f32.resize(elems, 0.0);
        }
        vocab_embedder.gather_embeddings(token_ids, mmap, &mut self.host_inputs_f32[..elems], self.d_model)?;
        // SAFETY: `io_in_pinned` holds >= `needed_bytes` page-locked host memory exclusively borrowed by `&mut self`.
        let dst_all = unsafe { self.io_in_pinned.as_mut_slice::<u16>(needed_elems) };
        let dst = &mut dst_all[elem_off..needed_elems];
        for (i, &v) in self.host_inputs_f32[..elems].iter().enumerate() {
            dst[i] = f32_to_bf16(v);
        }
        Ok(())
    }

    pub(super) fn stage_tokens_f32(
        &mut self,
        token_ids: &[u32],
        elem_off: usize,
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
    ) -> Result<(), GeruError> {
        let count = token_ids.len();
        let needed_elems = elem_off + count * self.d_model;
        let needed_bytes = needed_elems * 4;
        if needed_bytes > self.io_in_pinned.bytes {
            return Err(GeruError::Custom(
                "CUDA input F32 pinned buffer too small".to_string(),
            ));
        }
        // SAFETY: `io_in_pinned` holds >= `needed_bytes` page-locked host memory exclusively borrowed by `&mut self`.
        let dst_all = unsafe { self.io_in_pinned.as_mut_slice::<f32>(needed_elems) };
        let dst = &mut dst_all[elem_off..needed_elems];
        vocab_embedder.gather_embeddings(token_ids, mmap, dst, self.d_model)
    }

    pub(super) fn stage_tokens_for_pass(
        &mut self,
        token_ids: &[u32],
        elem_off: usize,
        vocab_embedder: &mut VocabEmbedder,
        mmap: &MemoryMappedModel,
    ) -> Result<(), GeruError> {
        if self.needs_f32_input() {
            self.stage_tokens_f32(token_ids, elem_off, vocab_embedder, mmap)
        } else {
            self.stage_tokens_bf16(token_ids, elem_off, vocab_embedder, mmap)
        }
    }
}
