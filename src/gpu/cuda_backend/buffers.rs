// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! CUDA device buffers, pinned host staging, streaming transfer ring, graph cache, and profiling events.

use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

use crate::cache::PinnedPrefixKvCache;
use crate::gpu::cuda_sys::*;
use crate::gpu::nvme_dma::{align_up_usize, NVME_SECTOR_BYTES};

use super::context::CudaContext;

pub(super) struct CudaDeviceBuf {
    pub(super) ptr: CUdeviceptr,
    pub(super) bytes: u64,
}

impl CudaDeviceBuf {
    pub(super) fn alloc(ctx: &CudaContext, bytes: u64) -> Result<Self, String> {
        let size = bytes.max(256) as usize;
        let mut ptr: CUdeviceptr = 0;
        ctx.check_driver_rc(
            // SAFETY: Current CUDA context is bound; `ptr` receives the allocated device pointer.
            unsafe { (ctx.api.cu_mem_alloc)(&mut ptr, size) },
            "cuMemAlloc_v2",
        )?;
        Ok(Self {
            ptr,
            bytes: size as u64,
        })
    }

    #[allow(dead_code)]
    pub(super) fn zero(&self, ctx: &CudaContext, stream: CUstream) -> Result<(), String> {
        let words = (self.bytes as usize).div_ceil(4);
        ctx.check_driver_rc(
            // SAFETY: `self.ptr` covers `words * 4` bytes (allocated >= `bytes.max(256)` rounded up) on live `stream`.
            unsafe { (ctx.api.cu_memset_d32_async)(self.ptr, 0, words, stream) },
            "cuMemsetD32Async",
        )
    }

    pub(super) fn destroy(&mut self, api: &CudaApi) {
        if self.ptr != 0 {
            // SAFETY: `self.ptr` was allocated by `cuMemAlloc_v2` and is cleared to 0 after freeing.
            unsafe {
                let _ = (api.cu_mem_free)(self.ptr);
            }
            self.ptr = 0;
            self.bytes = 0;
        }
    }
}

pub(super) struct CudaPinnedHostBuf {
    pub(super) ptr: *mut u8,
    pub(super) bytes: usize,
    pub(super) dev_ptr: CUdeviceptr,
}

// SAFETY: Page-locked pinned host memory allocated via `cuMemHostAlloc(..., PORTABLE)` is thread-safe under synchronized GPU engine calls.
unsafe impl Send for CudaPinnedHostBuf {}

impl CudaPinnedHostBuf {
    pub(super) fn alloc(ctx: &CudaContext, bytes: usize, flags: u32) -> Result<Self, String> {
        let size = bytes.max(4096);
        let mut ptr: *mut c_void = ptr::null_mut();
        ctx.check_driver_rc(
            // SAFETY: Context is active and `ptr` receives `size` bytes of page-locked host memory.
            unsafe { (ctx.api.cu_mem_host_alloc)(&mut ptr, size, flags) },
            "cuMemHostAlloc",
        )?;
        Ok(Self {
            ptr: ptr as *mut u8,
            bytes: size,
            dev_ptr: 0,
        })
    }

    pub(super) fn alloc_mapped(ctx: &CudaContext, bytes: usize) -> Result<Self, String> {
        let mut buf = Self::alloc(
            ctx,
            bytes,
            CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP,
        )?;
        let mut dev_ptr: CUdeviceptr = 0;
        if let Err(e) = ctx.check_driver_rc(
            // SAFETY: `buf.ptr` was allocated with `CU_MEMHOSTALLOC_DEVICEMAP` in the active context.
            unsafe {
                (ctx.api.cu_mem_host_get_device_pointer)(&mut dev_ptr, buf.ptr as *mut c_void, 0)
            },
            "cuMemHostGetDevicePointer_v2",
        ) {
            buf.destroy(&ctx.api);
            return Err(e);
        }
        if dev_ptr == 0 {
            buf.destroy(&ctx.api);
            return Err("cuMemHostGetDevicePointer_v2 returned null device pointer".to_string());
        }
        buf.dev_ptr = dev_ptr;
        Ok(buf)
    }

    /// # Safety
    /// `self.ptr` must be non-null, aligned for `T`, and cover `count` initialized (or writable)
    /// `T` elements with no concurrent GPU/host aliases for the returned borrow's lifetime.
    #[inline]
    pub(super) unsafe fn as_mut_slice<T>(&mut self, count: usize) -> &mut [T] {
        let needed = count
            .checked_mul(std::mem::size_of::<T>())
            .expect("CudaPinnedHostBuf::as_mut_slice size overflow");
        assert!(needed <= self.bytes, "CudaPinnedHostBuf::as_mut_slice out of bounds");
        // SAFETY: `needed <= self.bytes` is asserted and caller guarantees `T` alignment and exclusivity.
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, count) }
    }

    /// # Safety
    /// `self.ptr` must be non-null, aligned for `T`, and cover `count` initialized `T` elements
    /// with no concurrent writes during the returned borrow.
    #[inline]
    pub(super) unsafe fn as_slice<T>(&self, count: usize) -> &[T] {
        let needed = count
            .checked_mul(std::mem::size_of::<T>())
            .expect("CudaPinnedHostBuf::as_slice size overflow");
        assert!(needed <= self.bytes, "CudaPinnedHostBuf::as_slice out of bounds");
        // SAFETY: `needed <= self.bytes` is asserted and caller guarantees `T` alignment and no concurrent writers.
        unsafe { std::slice::from_raw_parts(self.ptr as *const T, count) }
    }

    pub(super) fn destroy(&mut self, api: &CudaApi) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated via `cuMemHostAlloc` and all streams using it were synchronized.
            unsafe {
                let _ = (api.cu_mem_free_host)(self.ptr as *mut c_void);
            }
            self.ptr = ptr::null_mut();
            self.bytes = 0;
            self.dev_ptr = 0;
        }
    }
}

pub(super) struct PinnedOverflowSlab {
    pub(super) buf: CudaPinnedHostBuf,
    pub(super) ctx: Arc<CudaContext>,
}

impl Drop for PinnedOverflowSlab {
    fn drop(&mut self) {
        self.ctx.bind_for_teardown();
        self.buf.destroy(&self.ctx.api);
    }
}

pub(super) struct PinnedOverflowSlot {
    pub(super) ptr: *mut u8,
    pub(super) bytes: usize,
    pub(super) _slab: Arc<PinnedOverflowSlab>,
}

// SAFETY: `PinnedOverflowSlot` points into a dedicated non-overlapping page-locked host slice
// guarded by `Arc<PinnedOverflowSlab>` under exclusive `&mut self` engine ownership.
unsafe impl Send for PinnedOverflowSlot {}

pub(super) struct CudaStreamingRing {
    pub(super) slot_stride: u64,
    pub(super) ring_vram_offset: u64,
    pub(super) host_slots: Vec<CudaPinnedHostBuf>,
    pub(super) host_dma_done_events: Vec<CUevent>,
    pub(super) host_head_pad: Vec<usize>,
    pub(super) vram_dma_done_events: Vec<CUevent>,
    pub(super) compute_done_events: Vec<CUevent>,
    pub(super) fork_event: CUevent,
    pub(super) join_event: CUevent,
    pub(super) slot_pending: Vec<bool>,
}

impl CudaStreamingRing {
    pub(super) fn new(
        ctx: &CudaContext,
        vram_slots: usize,
        host_slots_count: usize,
        slot_stride: u64,
        ring_vram_offset: u64,
    ) -> Result<Self, String> {
        let api = &ctx.api;
        let mut ring = Self {
            slot_stride,
            ring_vram_offset,
            host_slots: Vec::with_capacity(host_slots_count),
            host_dma_done_events: Vec::with_capacity(host_slots_count),
            host_head_pad: vec![0; host_slots_count],
            vram_dma_done_events: Vec::with_capacity(vram_slots),
            compute_done_events: Vec::with_capacity(vram_slots),
            fork_event: ptr::null_mut(),
            join_event: ptr::null_mut(),
            slot_pending: vec![false; vram_slots],
        };
        let host_alloc_bytes = align_up_usize(
            (slot_stride as usize).saturating_add(NVME_SECTOR_BYTES),
            NVME_SECTOR_BYTES,
        );
        let init_res: Result<(), String> = (|| {
            for _ in 0..host_slots_count {
                ring.host_slots.push(CudaPinnedHostBuf::alloc(
                    ctx,
                    host_alloc_bytes,
                    CU_MEMHOSTALLOC_PORTABLE,
                )?);
                let mut e_hdma: CUevent = ptr::null_mut();
                ctx.check_driver_rc(
                    // SAFETY: Context is bound and `e_hdma` receives a non-timed CUDA event handle.
                    unsafe { (api.cu_event_create)(&mut e_hdma, CU_EVENT_DISABLE_TIMING) },
                    "cuEventCreate(host_dma)",
                )?;
                ring.host_dma_done_events.push(e_hdma);
            }
            for _ in 0..vram_slots {
                let mut e_dma: CUevent = ptr::null_mut();
                let mut e_cmp: CUevent = ptr::null_mut();
                ctx.check_driver_rc(
                    // SAFETY: Context is bound and `e_dma` is writable stack storage.
                    unsafe { (api.cu_event_create)(&mut e_dma, CU_EVENT_DISABLE_TIMING) },
                    "cuEventCreate(vram_dma)",
                )?;
                ring.vram_dma_done_events.push(e_dma);
                ctx.check_driver_rc(
                    // SAFETY: Context is bound and `e_cmp` is writable stack storage.
                    unsafe { (api.cu_event_create)(&mut e_cmp, CU_EVENT_DISABLE_TIMING) },
                    "cuEventCreate(compute)",
                )?;
                ring.compute_done_events.push(e_cmp);
            }
            ctx.check_driver_rc(
                // SAFETY: Context is bound and `ring.fork_event` is writable.
                unsafe { (api.cu_event_create)(&mut ring.fork_event, CU_EVENT_DISABLE_TIMING) },
                "cuEventCreate(autohybrid_fork)",
            )?;
            ctx.check_driver_rc(
                // SAFETY: Context is bound and `ring.join_event` is writable.
                unsafe { (api.cu_event_create)(&mut ring.join_event, CU_EVENT_DISABLE_TIMING) },
                "cuEventCreate(autohybrid_join)",
            )?;
            Ok(())
        })();
        if let Err(e) = init_res {
            ring.destroy(api);
            return Err(e);
        }
        Ok(ring)
    }

    pub(super) fn destroy(&mut self, api: &CudaApi) {
        // SAFETY: All streams referencing these events are idle/synchronized before ring teardown.
        unsafe {
            if !self.fork_event.is_null() {
                let _ = (api.cu_event_destroy)(self.fork_event);
                self.fork_event = ptr::null_mut();
            }
            if !self.join_event.is_null() {
                let _ = (api.cu_event_destroy)(self.join_event);
                self.join_event = ptr::null_mut();
            }
            for e in self.host_dma_done_events.drain(..) {
                if !e.is_null() {
                    let _ = (api.cu_event_destroy)(e);
                }
            }
            for e in self.vram_dma_done_events.drain(..) {
                if !e.is_null() {
                    let _ = (api.cu_event_destroy)(e);
                }
            }
            for e in self.compute_done_events.drain(..) {
                if !e.is_null() {
                    let _ = (api.cu_event_destroy)(e);
                }
            }
        }
        for s in &mut self.host_slots {
            s.destroy(api);
        }
        self.host_slots.clear();
    }
}

pub(super) struct CudaVramPrefixCache {
    pub(super) id: u64,
    pub(super) prefix_token_ids: Vec<u32>,
    pub(super) prefix_len: usize,
    pub(super) n_layers: usize,
    pub(super) n_kv_heads: usize,
    pub(super) head_dim: usize,
    pub(super) kv_digest: u64,
    pub(super) buf: CudaDeviceBuf,
    pub(super) v_offset_in_layer: u64,
    pub(super) layer_stride_bytes: u64,
}

#[derive(Clone, Copy)]
pub(super) struct VramPrefixCaptureDest {
    pub(super) base_ptr: CUdeviceptr,
    pub(super) layer_kv_bytes: usize,
    pub(super) v_offset_in_layer: u64,
    pub(super) layer_stride_bytes: u64,
}

pub(super) fn compute_prefix_cache_digest(cache: &PinnedPrefixKvCache) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    #[inline]
    fn mix(h: &mut u64, v: u64) {
        *h ^= v;
        *h = h.wrapping_mul(0x1000_0000_01b3);
    }
    #[inline]
    fn hash_f32_slice(h: &mut u64, slice: &[f32]) {
        mix(h, slice.len() as u64);
        let mut h0 = *h ^ 0x9e37_79b9_7f4a_7c15u64;
        let mut h1 = *h ^ 0xbf58_476d_1ce4_e5b9u64;
        let mut h2 = *h ^ 0x94d0_49bb_1331_11ebu64;
        let mut h3 = *h ^ 0xd6e8_feb8_6659_fd93u64;
        let mut chunks = slice.chunks_exact(8);
        for c in &mut chunks {
            let w0 = (c[0].to_bits() as u64) | ((c[1].to_bits() as u64) << 32);
            let w1 = (c[2].to_bits() as u64) | ((c[3].to_bits() as u64) << 32);
            let w2 = (c[4].to_bits() as u64) | ((c[5].to_bits() as u64) << 32);
            let w3 = (c[6].to_bits() as u64) | ((c[7].to_bits() as u64) << 32);
            h0 = (h0 ^ w0).wrapping_mul(0x1000_0000_01b3);
            h1 = (h1 ^ w1).wrapping_mul(0x1000_0000_01b3);
            h2 = (h2 ^ w2).wrapping_mul(0x1000_0000_01b3);
            h3 = (h3 ^ w3).wrapping_mul(0x1000_0000_01b3);
        }
        mix(h, h0);
        mix(h, h1);
        mix(h, h2);
        mix(h, h3);
        for &x in chunks.remainder() {
            mix(h, x.to_bits() as u64);
        }
    }
    mix(&mut h, cache.prefix_len as u64);
    mix(&mut h, cache.n_layers as u64);
    mix(&mut h, cache.n_kv_heads as u64);
    mix(&mut h, cache.head_dim as u64);
    for &tid in &cache.prefix_token_ids {
        mix(&mut h, tid as u64);
    }
    for (lk, lv) in cache.per_layer_k.iter().zip(cache.per_layer_v.iter()) {
        hash_f32_slice(&mut h, lk);
        hash_f32_slice(&mut h, lv);
    }
    h
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct CudaGraphKey {
    pub(super) seq_len: usize,
    pub(super) kv_len: usize,
    pub(super) kv_stride: usize,
    pub(super) kv_write_offset: usize,
    pub(super) pos_offset: usize,
    pub(super) mask_type: u32,
    pub(super) pool_code: u32,
    pub(super) pool_num_items: usize,
    pub(super) mrl_dim: Option<usize>,
    pub(super) has_output_norm: bool,
    pub(super) do_l2_norm: bool,
    pub(super) capture_rerank_weights: bool,
    pub(super) n1_target_opt: Option<usize>,
    pub(super) eff_p_target: Option<u32>,
    pub(super) l1_multi_count: usize,
    pub(super) factor_l0_u: Option<usize>,
    pub(super) aux_q_pos_len: usize,
    pub(super) aux_kv_blocked_len: usize,
    pub(super) aux_doc_span_len: usize,
    pub(super) aux_pool_idx_len: usize,
    pub(super) imma_per_row: bool,
    pub(super) use_gpu_vocab_gather: bool,
    pub(super) x_preloaded_to_x_bda: bool,
    pub(super) disable_streamk: bool,
    pub(super) is_resident: bool,
    pub(super) pinned_layers: usize,
    pub(super) pinned_ram_layers: usize,
    pub(super) stream_slots: usize,
    pub(super) prefix_cache_id: u64,
    pub(super) prefix_len: usize,
    pub(super) has_token_type_ids: bool,
}

pub(super) struct CudaTailGraphSegment {
    pub(super) in_attn_norm_fused: bool,
    pub(super) start_layer: usize,
    pub(super) end_layer: usize,
    pub(super) exec: CUgraphExec,
    pub(super) out_attn_norm_fused: bool,
    pub(super) out_pool_fused: bool,
}

pub(super) struct CudaCachedGraph {
    pub(super) exec: CUgraphExec,
    pub(super) tail_attn_norm_fused: bool,
    pub(super) covers_full_pass: bool,
    pub(super) tail_segments: Vec<CudaTailGraphSegment>,
    pub(super) sm_clock_mhz: Option<u32>,
    pub(super) sm_clock_warm_sampled: bool,
}

impl CudaCachedGraph {
    pub(super) fn destroy(&mut self, api: &CudaApi) {
        for seg in self.tail_segments.drain(..) {
            if !seg.exec.is_null() {
                // SAFETY: `seg.exec` is a valid instantiated graph handle and streams using it are synchronized.
                unsafe {
                    let _ = (api.cu_graph_exec_destroy)(seg.exec);
                }
            }
        }
        if !self.exec.is_null() {
            // SAFETY: `self.exec` is a valid instantiated graph handle owned by `self`.
            unsafe {
                let _ = (api.cu_graph_exec_destroy)(self.exec);
            }
            self.exec = ptr::null_mut();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CudaLaunchError {
    pub(super) rc: i32,
    pub(super) gx: u32,
    pub(super) gy: u32,
    pub(super) gz: u32,
    pub(super) threads: u32,
    pub(super) shared_mem_bytes: u32,
}

impl std::fmt::Display for CudaLaunchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "cuLaunchKernel failed rc={} (grid={}x{}x{}, thr={}, smem={})",
            self.rc, self.gx, self.gy, self.gz, self.threads, self.shared_mem_bytes
        )
    }
}

pub(super) struct CudaStreamsCleanup<'a> {
    pub(super) api: &'a CudaApi,
    pub(super) stream_compute: CUstream,
    pub(super) stream_dma: CUstream,
    pub(super) armed: bool,
}

impl Drop for CudaStreamsCleanup<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        // SAFETY: Synchronize before destroying any non-null stream handles allocated during engine setup.
        unsafe {
            if !self.stream_dma.is_null() {
                let _ = (self.api.cu_stream_synchronize)(self.stream_dma);
                let _ = (self.api.cu_stream_destroy)(self.stream_dma);
            }
            if !self.stream_compute.is_null() {
                let _ = (self.api.cu_stream_synchronize)(self.stream_compute);
                let _ = (self.api.cu_stream_destroy)(self.stream_compute);
            }
        }
    }
}

pub(super) struct CudaProfileEvents {
    pub(super) events: Vec<CUevent>,
}

impl CudaProfileEvents {
    pub(super) fn ensure_events(&mut self, ctx: &CudaContext, needed: usize) -> Result<bool, String> {
        let mut created = false;
        while self.events.len() < needed {
            let mut ev: CUevent = ptr::null_mut();
            ctx.check_driver_rc(
                // SAFETY: Context is active and `ev` receives a default timing-enabled CUDA event.
                unsafe { (ctx.api.cu_event_create)(&mut ev, CU_EVENT_DEFAULT) },
                "cuEventCreate(profile)",
            )?;
            self.events.push(ev);
            created = true;
        }
        Ok(created)
    }

    #[inline]
    pub(super) fn record(&self, api: &CudaApi, stream: CUstream, idx: usize) {
        if let Some(&ev) = self.events.get(idx) {
            // SAFETY: `ev` and `stream` are valid CUDA handles belonging to the active context.
            unsafe {
                let _ = (api.cu_event_record)(ev, stream);
            }
        }
    }

    #[inline]
    pub(super) fn elapsed_ns(&self, api: &CudaApi, start_idx: usize, end_idx: usize) -> f64 {
        let (Some(&e0), Some(&e1)) = (self.events.get(start_idx), self.events.get(end_idx)) else {
            return 0.0;
        };
        let mut ms = 0.0f32;
        // SAFETY: Both `e0` and `e1` are valid timing-enabled events and `ms` is stack-allocated.
        let rc = unsafe { (api.cu_event_elapsed_time)(&mut ms, e0, e1) };
        if rc == CUDA_SUCCESS && ms.is_finite() && ms >= 0.0 {
            f64::from(ms) * 1_000_000.0
        } else {
            0.0
        }
    }

    pub(super) fn destroy(&mut self, api: &CudaApi) {
        // SAFETY: Events are destroyed after stream synchronization in engine teardown.
        unsafe {
            for ev in self.events.drain(..) {
                if !ev.is_null() {
                    let _ = (api.cu_event_destroy)(ev);
                }
            }
        }
    }
}

