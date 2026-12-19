//! Vulkan VRAM allocator, zero-copy `.geru` layer layout, scratchpad, and async PCIe streaming ring.

use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(windows)]
use std::sync::OnceLock;
use std::time::Instant;

use super::vk_sys::*;

const STREAM_COPY_CHUNK_BYTES: usize = 128 * 1024 * 1024;
const PARALLEL_COPY_THRESHOLD_BYTES: usize = 1024 * 1024;

#[cfg(windows)]
#[repr(C)]
struct Win32MemoryRangeEntry {
    virtual_address: *const std::ffi::c_void,
    number_of_bytes: usize,
}

#[cfg(windows)]
type PfnPrefetchVirtualMemory = unsafe extern "system" fn(
    h_process: windows_sys::Win32::Foundation::HANDLE,
    number_of_entries: usize,
    virtual_addresses: *const Win32MemoryRangeEntry,
    flags: u32,
) -> i32;

#[cfg(windows)]
fn resolve_prefetch_virtual_memory() -> Option<PfnPrefetchVirtualMemory> {
    static PFN: OnceLock<Option<usize>> = OnceLock::new();
    // SAFETY: `kernel32.dll` stays loaded for the process lifetime and string literals are NUL-terminated.
    let addr = *PFN.get_or_init(|| unsafe {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        let h = GetModuleHandleA(c"kernel32.dll".as_ptr().cast::<u8>());
        if h.is_null() {
            return None;
        }
        GetProcAddress(h, c"PrefetchVirtualMemory".as_ptr().cast::<u8>()).map(|f| f as usize)
    });
    // SAFETY: resolved directly from `kernel32.dll!PrefetchVirtualMemory` matching Win32 ABI.
    addr.map(|p| unsafe { std::mem::transmute::<usize, PfnPrefetchVirtualMemory>(p) })
}

#[inline]
fn os_page_size() -> usize {
    static PAGE_SIZE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        #[cfg(unix)]
        {
            // SAFETY: POSIX `sysconf(_SC_PAGESIZE)` returns the OS VM page size.
            let sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            if sz > 0 && (sz as usize).is_power_of_two() {
                return sz as usize;
            }
        }
        4096
    })
}

/// Issues a non-blocking OS sequential read-ahead hint for `[abs_offset .. abs_offset + byte_len)`.
pub(crate) fn hint_mmap_sequential(
    mmap: &crate::memory::MemoryMappedModel,
    abs_offset: usize,
    byte_len: usize,
) {
    let data = mmap.data();
    if abs_offset >= data.len() || byte_len == 0 {
        return;
    }
    let page_size = os_page_size();
    let aligned_offset = (abs_offset / page_size) * page_size;
    let end_offset = abs_offset.saturating_add(byte_len).min(data.len());
    let aligned_end = end_offset.div_ceil(page_size).min(data.len() / page_size) * page_size;
    let aligned_len = aligned_end.saturating_sub(aligned_offset);
    if aligned_len == 0 {
        return;
    }
    #[cfg(unix)]
    // SAFETY: `aligned_offset..aligned_offset+aligned_len` is clamped within `data`, passing a valid non-null span to `madvise`.
    unsafe {
        let ptr = data.as_ptr().add(aligned_offset) as *mut std::ffi::c_void;
        let _ = libc::madvise(ptr, aligned_len, libc::MADV_SEQUENTIAL);
    }
    #[cfg(not(unix))]
    {
        let _ = aligned_len;
    }
}

/// Issues a bounded OS page-in prefetch hint for `[abs_offset .. abs_offset + byte_len)`.
pub(crate) fn prefetch_mmap_range(
    mmap: &crate::memory::MemoryMappedModel,
    abs_offset: usize,
    byte_len: usize,
) {
    let data = mmap.data();
    if abs_offset >= data.len() || byte_len == 0 {
        return;
    }
    let page_size = os_page_size();
    let aligned_offset = (abs_offset / page_size) * page_size;
    let end_offset = abs_offset.saturating_add(byte_len).min(data.len());
    let aligned_len = end_offset.saturating_sub(aligned_offset);
    if aligned_len == 0 {
        return;
    }
    #[cfg(windows)]
    if let Some(pfn) = resolve_prefetch_virtual_memory() {
        let entry = Win32MemoryRangeEntry {
            // SAFETY: `aligned_offset..aligned_offset + aligned_len` lies strictly inside `mmap.data()`.
            virtual_address: unsafe { data.as_ptr().add(aligned_offset) as *const std::ffi::c_void },
            number_of_bytes: aligned_len,
        };
        // SAFETY: Win32 `PrefetchVirtualMemory` ABI verified at resolution; `entry` describes a valid slice inside `data`.
        unsafe {
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let _ = pfn(GetCurrentProcess(), 1, &entry, 0);
        }
    }
    #[cfg(unix)]
    // SAFETY: `aligned_offset..aligned_offset+aligned_len` lies within `data` for read-ahead `madvise`.
    unsafe {
        let ptr = data.as_ptr().add(aligned_offset) as *mut std::ffi::c_void;
        let _ = libc::madvise(ptr, aligned_len, libc::MADV_WILLNEED);
    }
}

/// Immediately evicts read-only mmap pages in `[abs_offset .. abs_offset + byte_len)`
/// from the host process working set without requiring prior `VirtualLock` registration.
pub(crate) fn evict_unpinned_mmap_range(
    mmap: &crate::memory::MemoryMappedModel,
    abs_offset: usize,
    byte_len: usize,
) {
    let data = mmap.data();
    if abs_offset >= data.len() || byte_len == 0 {
        return;
    }
    let page_size = os_page_size();
    let aligned_offset = abs_offset.div_ceil(page_size) * page_size;
    let end_offset = abs_offset.saturating_add(byte_len).min(data.len());
    let aligned_end = (end_offset / page_size) * page_size;
    let aligned_len = aligned_end.saturating_sub(aligned_offset);
    if aligned_len == 0 {
        return;
    }
    // SAFETY: `aligned_offset..aligned_offset + aligned_len` lies strictly inside the live `mmap` view.
    let ptr = unsafe { data.as_ptr().add(aligned_offset) as *mut std::ffi::c_void };

    #[cfg(windows)]
    // SAFETY: On Windows, `VirtualUnlock` on unlocked file-mapped pages returns FALSE
    // (`ERROR_NOT_LOCKED`) while immediately trimming those PTEs from the process working set.
    unsafe {
        use windows_sys::Win32::System::Memory::VirtualUnlock;
        let _ = VirtualUnlock(ptr, aligned_len);
    }

    #[cfg(unix)]
    // SAFETY: `ptr..ptr + aligned_len` is page-aligned inside the live read-only mmap.
    unsafe {
        let _ = libc::madvise(ptr, aligned_len, libc::MADV_DONTNEED);
    }

    #[cfg(not(any(windows, unix)))]
    {
        let _ = ptr;
    }
}

/// Fast non-overlapping copy, using worker threads from `global_thread_pool()` for `> 1 MiB` spans.
///
/// # Safety
///
/// `src` must be valid for reads of `len` bytes, `dst` must be valid for writes of `len` bytes,
/// and the `[src, src + len)` and `[dst, dst + len)` byte ranges must not overlap.
pub(crate) unsafe fn parallel_copy_nonoverlapping(dst: *mut u8, src: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    if len <= PARALLEL_COPY_THRESHOLD_BYTES {
        // SAFETY: Upheld by caller (`src`/`dst` valid for `len` non-overlapping bytes).
        unsafe {
            ptr::copy_nonoverlapping(src, dst, len);
        }
        return;
    }
    let pool = crate::kernels::global_thread_pool();
    let n_workers = pool.effective_worker_count(8).clamp(1, 8);
    if n_workers <= 1 {
        // SAFETY: Single-worker fallback over caller-guaranteed non-overlapping `src`/`dst` of `len` bytes.
        unsafe {
            ptr::copy_nonoverlapping(src, dst, len);
        }
        return;
    }

    let chunk_size = (len.div_ceil(n_workers)).max(1024 * 1024);
    let total_chunks = len.div_ceil(chunk_size);
    let actual_workers = n_workers.min(total_chunks);
    let dst_base = dst as usize;
    let src_base = src as usize;
    let cursor = AtomicUsize::new(0);
    let cursor_ref = &cursor;

    let mut tasks: [Option<_>; 8] = [None, None, None, None, None, None, None, None];
    for slot in tasks.iter_mut().take(actual_workers) {
        *slot = Some(move || loop {
            let c = cursor_ref.fetch_add(1, Ordering::Relaxed);
            if c >= total_chunks {
                break;
            }
            let off = c * chunk_size;
            let n = (len - off).min(chunk_size);
            // SAFETY: Disjoint `[off..off+n)` slice within caller-guaranteed non-overlapping `src`/`dst`.
            unsafe {
                ptr::copy_nonoverlapping((src_base + off) as *const u8, (dst_base + off) as *mut u8, n);
            }
        });
    }
    if pool.execute_batch_scoped_slice(&mut tasks[..actual_workers]).is_err() {
        // SAFETY: Scoped dispatch failed; sequential fallback copies caller-guaranteed non-overlapping `len` bytes.
        unsafe {
            ptr::copy_nonoverlapping(src, dst, len);
        }
    }
}

/// Copies `[abs_offset .. abs_offset + byte_len)` from `mmap` into `dst` in `STREAM_COPY_CHUNK_BYTES` chunks
/// without evicting yet (so caller can launch GPU DMA first and overlap `evict_unpinned_mmap_range`).
///
/// # Safety
///
/// `dst` must be valid for writes of `byte_len` bytes and must not overlap `mmap.data()`.
pub(crate) unsafe fn copy_mmap_span_to_staging(
    dst: *mut u8,
    mmap: &crate::memory::MemoryMappedModel,
    abs_offset: usize,
    byte_len: usize,
) -> Result<(), String> {
    if byte_len == 0 {
        return Ok(());
    }
    let data = mmap.data();
    let end = abs_offset
        .checked_add(byte_len)
        .ok_or_else(|| format!("copy_mmap_span_to_staging overflow: {} + {}", abs_offset, byte_len))?;
    if end > data.len() {
        return Err(format!(
            "copy_mmap_span_to_staging out of bounds: {} + {} > {}",
            abs_offset,
            byte_len,
            data.len()
        ));
    }
    let mut pos = 0usize;
    while pos < byte_len {
        let n = (byte_len - pos).min(STREAM_COPY_CHUNK_BYTES);
        // SAFETY: Bounds checked above (`abs_offset + pos + n <= data.len()`); `dst` valid for `byte_len` bytes.
        unsafe {
            parallel_copy_nonoverlapping(dst.add(pos), data.as_ptr().add(abs_offset + pos), n);
        }
        pos += n;
    }
    Ok(())
}

/// Immediately evicts all unpinned mmap ranges backing `plan` after staging copy + DMA submit.
pub(crate) fn evict_layer_plan_mmap(
    plan: &LayerPlanGpu,
    mmap: &crate::memory::MemoryMappedModel,
    requant_cache: Option<&crate::requant::RequantCache>,
) {
    if plan.contiguous_from_layers_region {
        evict_unpinned_mmap_range(mmap, plan.layers_region_start as usize, plan.byte_len as usize);
    } else {
        for m in plan.matrices_all() {
            if m.byte_len == 0 || m.kind == GpuWeightKind::None {
                continue;
            }
            if requant_cache.is_some_and(|rq| rq.lookup(m.src_file_offset).is_some()) {
                continue;
            }
            evict_unpinned_mmap_range(mmap, m.src_file_offset as usize, m.byte_len as usize);
        }
    }
}

/// Copies `[abs_offset .. abs_offset + byte_len)` from `mmap` into `dst` in `STREAM_COPY_CHUNK_BYTES` chunks,
/// immediately evicting each chunk's mapped host PTEs so Peak RAM stays bounded.
///
/// # Safety
///
/// `dst` must be valid for writes of `byte_len` bytes and must not overlap `mmap.data()`.
pub(crate) unsafe fn copy_mmap_span_to_staging_and_evict(
    dst: *mut u8,
    mmap: &crate::memory::MemoryMappedModel,
    abs_offset: usize,
    byte_len: usize,
) -> Result<(), String> {
    if byte_len == 0 {
        return Ok(());
    }
    let data = mmap.data();
    let end = abs_offset.checked_add(byte_len).ok_or_else(|| {
        format!(
            "copy_mmap_span_to_staging_and_evict overflow: {} + {}",
            abs_offset, byte_len
        )
    })?;
    if end > data.len() {
        return Err(format!(
            "copy_mmap_span_to_staging_and_evict out of bounds: {} + {} > {}",
            abs_offset,
            byte_len,
            data.len()
        ));
    }
    let mut pos = 0usize;
    while pos < byte_len {
        let n = (byte_len - pos).min(STREAM_COPY_CHUNK_BYTES);
        // SAFETY: Bounds checked above (`abs_offset + pos + n <= data.len()`); `dst` valid for `byte_len` bytes.
        unsafe {
            parallel_copy_nonoverlapping(dst.add(pos), data.as_ptr().add(abs_offset + pos), n);
        }
        evict_unpinned_mmap_range(mmap, abs_offset + pos, n);
        pos += n;
    }
    Ok(())
}

/// Minimum byte alignment for packed sub-buffers inside VRAM slabs.
pub const VRAM_SUBALLOC_ALIGN: u64 = 256;

#[inline]
pub fn align_up_u64(val: u64, align: u64) -> u64 {
    assert!(align.is_power_of_two(), "align_up_u64 alignment must be power of two");
    val.checked_add(align - 1)
        .expect("align_up_u64 overflow")
        & !(align - 1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuWeightKind {
    None,
    Rowq8,
    Blockq8,
    GpuTcI8Row,
    GpuTcI8Group128,
    Q8_0,
    F32,
    F16,
    BF16,
}

impl GpuWeightKind {
    #[inline]
    pub fn is_tetrad(self) -> bool {
        matches!(
            self,
            Self::Rowq8 | Self::Blockq8 | Self::GpuTcI8Row | Self::GpuTcI8Group128
        )
    }

    #[inline]
    pub fn is_qkv_panel(self) -> bool {
        matches!(self, Self::Rowq8 | Self::Blockq8 | Self::GpuTcI8Row)
    }

    #[inline]
    pub fn is_imma_panel(self) -> bool {
        matches!(self, Self::GpuTcI8Row | Self::GpuTcI8Group128)
    }

    #[inline]
    pub fn needs_q8_1_act(self) -> bool {
        matches!(
            self,
            Self::Rowq8 | Self::Blockq8 | Self::GpuTcI8Row | Self::GpuTcI8Group128 | Self::Q8_0
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LayerMatrixSpec {
    pub kind: GpuWeightKind,
    pub rel_offset_in_layer: u64,
    pub byte_len: u64,
    pub in_dim: u32,
    pub out_dim: u32,
    pub src_file_offset: u64,
}

impl Default for LayerMatrixSpec {
    fn default() -> Self {
        Self {
            kind: GpuWeightKind::None,
            rel_offset_in_layer: 0,
            byte_len: 0,
            in_dim: 0,
            out_dim: 0,
            src_file_offset: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LayerPlanGpu {
    pub layer_idx: usize,
    /// Absolute file byte offset of this layer's span when `contiguous_from_layers_region` is true; else 0.
    pub layers_region_start: u64,
    pub byte_len: u64,
    /// Offset inside `layers_vram_buf` when this layer is pinned in VRAM (`None` when streamed).
    pub pinned_vram_offset: Option<u64>,
    pub contiguous_from_layers_region: bool,
    pub q: LayerMatrixSpec,
    pub k: LayerMatrixSpec,
    pub v: LayerMatrixSpec,
    pub o: LayerMatrixSpec,
    pub gate: LayerMatrixSpec,
    pub up: LayerMatrixSpec,
    pub down: LayerMatrixSpec,
    pub gate_up_twin: Option<LayerMatrixSpec>,
    pub needs_f32_ffn_act: bool,
    pub needs_q8_ffn_act: bool,
}

impl LayerPlanGpu {
    pub fn matrices(&self) -> [&LayerMatrixSpec; 7] {
        [
            &self.q, &self.k, &self.v, &self.o, &self.gate, &self.up, &self.down,
        ]
    }

    pub fn matrices_all(&self) -> impl Iterator<Item = &LayerMatrixSpec> {
        self.matrices().into_iter().chain(self.gate_up_twin.iter())
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LayerNormBdas {
    pub attn_norm: u64,
    pub attn_norm_bias: u64,
    pub ffn_norm: u64,
    pub ffn_norm_bias: u64,
    pub attn_q_norm: u64,
    pub attn_k_norm: u64,
    pub attn_post_norm: u64,
    pub attn_post_norm_bias: u64,
    pub ffn_post_norm: u64,
    pub ffn_post_norm_bias: u64,
    pub q_bias: u64,
    pub k_bias: u64,
    pub v_bias: u64,
    pub o_bias: u64,
    pub ffn_up_bias: u64,
    pub ffn_down_bias: u64,
}

#[derive(Clone, Debug, Default)]
pub struct MetaVramLayout {
    pub output_norm_bda: u64,
    pub output_norm_bias_bda: u64,
    pub token_embd_norm_bda: u64,
    pub token_embd_norm_bias_bda: u64,
    pub position_embd_bda: u64,
    pub position_embd_rows: usize,
    pub token_types_bda: u64,
    pub token_types_rows: usize,
    pub layers: Vec<LayerNormBdas>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchLayoutFlags {
    /// Optional cap for transient per-chunk buffers (`norm_*`, `q`, `q_u`, `k_tm`, `v_tm`,
    /// `attn_out`, `gate`, `up`, `pooled`, `aux_doc_span`, `aux_pool_indices`,
    /// `aux_target_idx`, `aux_q_slice_pos`, `aux_tok_to_unique`).
    /// When `None`, transient buffers are sized to `max_tokens`.
    pub max_transient_tokens: Option<usize>,
    /// Allocate FP32 `gate` and FP32 `up` (required for Vulkan / FP32 FFN fallback).
    /// When `false` (CUDA SwiGLU->i8), `gate` is omitted (`gate_bda = 0`) and `up` is sized
    /// strictly to `i8_act_bytes(transient_tokens, d_ffn)`.
    pub ffn_needs_f32: bool,
    /// Size `norm_f16` and `norm_q8` strictly for CUDA `i8_act_bytes` (`false` keeps Vulkan
    /// FP16/Q8_1 minimums).
    pub cuda_i8_norm_only: bool,
    /// Size `q` buffer as FP16 (`2 B/elem`) rather than FP32 (`4 B/elem`).
    pub q_is_f16: bool,
    /// Allocate `x_collapse` (`transient_tokens * d_model * 4` bytes). Needed for `L1SliceTarget::Multi`
    /// or `factor_l0`; omitted on standard CUDA `B=1` passes until lazily requested.
    pub need_x_collapse: bool,
    /// Allocate `q_u` (`transient_tokens * q_dim * 4` bytes). Needed when `q_is_f16` (`head_dim == 64 || 128 || 256`)
    /// or `factor_l0` is active; omitted otherwise until lazily requested.
    pub need_q_u: bool,
    /// Allocate `aux_attn_weights` (`n_heads * max_kv_stride * 4` bytes). Needed when
    /// `rerank_tokenized` / attention-weight capture runs; omitted otherwise until lazily requested.
    pub need_attn_weights: bool,
}

impl Default for ScratchLayoutFlags {
    fn default() -> Self {
        Self {
            max_transient_tokens: None,
            ffn_needs_f32: true,
            cuda_i8_norm_only: false,
            q_is_f16: false,
            need_x_collapse: true,
            need_q_u: true,
            need_attn_weights: true,
        }
    }
}

pub struct ScratchVramLayout {
    pub capacity_tokens: usize,
    pub capacity_transient_tokens: usize,
    pub capacity_kv_stride: usize,
    pub total_bytes: u64,
    pub x_bda: u64,
    pub x_collapse_bda: u64,
    pub norm_f32_bda: u64,
    pub norm_f16_bda: u64,
    pub norm_q8_bda: u64,
    pub q_bda: u64,
    pub q_u_bda: u64,
    pub k_tm_bda: u64,
    pub v_tm_bda: u64,
    pub k_hm_bda: u64,
    pub v_hm_bda: u64,
    pub attn_out_bda: u64,
    pub gate_bda: u64,
    pub up_bda: u64,
    pub pooled_bda: u64,
    pub aux_q_pos_bda: u64,
    pub aux_kv_blocked_bda: u64,
    pub aux_doc_span_bda: u64,
    pub aux_pool_indices_bda: u64,
    pub aux_attn_weights_bda: u64,
    pub aux_target_idx_bda: u64,
    pub aux_q_slice_pos_bda: u64,
    pub aux_tok_to_unique_bda: u64,
    pub aux_token_ids_bda: u64,
    pub aux_q_pos_off: u64,
    pub aux_kv_blocked_off: u64,
    pub aux_doc_span_off: u64,
    pub aux_pool_indices_off: u64,
    pub aux_attn_weights_off: u64,
    pub pooled_off: u64,
}

impl ScratchVramLayout {
    pub fn build(
        base_bda: u64,
        max_tokens: usize,
        max_kv_stride: usize,
        d_model: usize,
        d_ffn: usize,
        n_heads: usize,
        head_dim: usize,
        n_kv_heads: usize,
    ) -> Self {
        Self::build_with_flags(
            base_bda,
            max_tokens,
            max_kv_stride,
            d_model,
            d_ffn,
            n_heads,
            head_dim,
            n_kv_heads,
            ScratchLayoutFlags::default(),
        )
    }

    pub fn build_with_flags(
        base_bda: u64,
        max_tokens: usize,
        max_kv_stride: usize,
        d_model: usize,
        d_ffn: usize,
        n_heads: usize,
        head_dim: usize,
        n_kv_heads: usize,
        flags: ScratchLayoutFlags,
    ) -> Self {
        let transient_tokens = flags
            .max_transient_tokens
            .map(|t| t.max(1).min(max_tokens))
            .unwrap_or(max_tokens);
        let q_dim = n_heads
            .checked_mul(head_dim)
            .expect("GpuActivationScratch q_dim overflow");
        let kv_dim = n_kv_heads
            .checked_mul(head_dim)
            .expect("GpuActivationScratch kv_dim overflow");
        let max_dim = d_model.max(d_ffn).max(q_dim);
        let max_q8_blocks = max_dim.div_ceil(32);
        fn mul_u64(a: usize, b: usize, c: usize) -> u64 {
            (a as u64)
                .checked_mul(b as u64)
                .and_then(|v| v.checked_mul(c as u64))
                .expect("GpuActivationScratch byte calculation overflow")
        }
        fn i8_act_bytes(tokens: usize, dim: usize) -> u64 {
            let b0 = align_up_u64(mul_u64(tokens, dim, 1), 256);
            let b1 = mul_u64(tokens, dim.div_ceil(32), 4);
            b0.checked_add(b1).expect("GpuActivationScratch i8_act_bytes overflow")
        }

        let mut off = 0u64;
        fn alloc_off(off: &mut u64, bytes: u64) -> u64 {
            let cur = *off;
            let next = cur
                .checked_add(bytes.max(256))
                .expect("GpuActivationScratch offset overflow");
            *off = align_up_u64(next, VRAM_SUBALLOC_ALIGN);
            cur
        }

        let x_off = alloc_off(&mut off, mul_u64(max_tokens, d_model, 4));
        let x_collapse_bda = if flags.need_x_collapse {
            let o = alloc_off(&mut off, mul_u64(transient_tokens, d_model, 4));
            base_bda + o
        } else {
            0
        };
        let norm_f32_off = alloc_off(&mut off, mul_u64(transient_tokens, d_model, 4));
        let norm_f16_dim = d_model.max(q_dim);
        let norm_f16_off = alloc_off(
            &mut off,
            if flags.cuda_i8_norm_only {
                i8_act_bytes(transient_tokens, d_model)
            } else {
                mul_u64(transient_tokens, norm_f16_dim, 2)
                    .max(i8_act_bytes(transient_tokens, norm_f16_dim))
            },
        );
        let norm_q8_off = alloc_off(
            &mut off,
            if flags.cuda_i8_norm_only {
                i8_act_bytes(transient_tokens, d_model.max(q_dim))
            } else {
                mul_u64(transient_tokens, max_q8_blocks, 40)
                    .max(i8_act_bytes(transient_tokens, max_dim))
            },
        );
        // FP16 Head-Major KV cache (`2 B/elem`, 50% VRAM savings & 2x KV memory bandwidth).
        let k_hm_off = alloc_off(&mut off, mul_u64(max_kv_stride, kv_dim, 2));
        let v_hm_off = alloc_off(&mut off, mul_u64(max_kv_stride, kv_dim, 2));

        // Lifetime-aliased work pool:
        // - Attention phase: `q` stays live through FlashAttention while `k_tm + v_tm`
        //   (used by QKV -> RoPE) and `attn_out` (used by FlashAttention -> W_o) are disjoint.
        // - FFN phase (strictly after Attention W_o): `gate` and `up` share the work pool.
        // - Pooling phase (strictly after final layer): `pooled` shares the work pool.
        let work_pool_off = off;
        let q_elem_bytes = if flags.q_is_f16 { 2 } else { 4 };
        let q_bytes = mul_u64(transient_tokens, q_dim, q_elem_bytes).max(256);
        let q_u_bytes = mul_u64(transient_tokens, q_dim, 4).max(256);
        let kv_tm_bytes = mul_u64(transient_tokens, kv_dim, 4).max(256);
        let attn_out_bytes = mul_u64(transient_tokens, q_dim, 4)
            .max(i8_act_bytes(transient_tokens, q_dim))
            .max(256);
        let pooled_bytes = mul_u64(transient_tokens, d_model, 4).max(256);

        let q_off = work_pool_off;
        let q_end = align_up_u64(
            q_off.checked_add(q_bytes).expect("q_end overflow"),
            VRAM_SUBALLOC_ALIGN,
        );
        let k_tm_off = q_end;
        let v_tm_off = align_up_u64(
            k_tm_off.checked_add(kv_tm_bytes).expect("v_tm_off overflow"),
            VRAM_SUBALLOC_ALIGN,
        );
        let kv_tm_end = align_up_u64(
            v_tm_off.checked_add(kv_tm_bytes).expect("kv_tm_end overflow"),
            VRAM_SUBALLOC_ALIGN,
        );
        // Unique-vocab Layer-0 Q staging / FP16-Q intermediate staging (`q_u`) is non-overlapping
        // with `q`, `k_tm`, `v_tm` during QKV -> QKNorm/RoPE, then dead before FlashAttention writes `attn_out`.
        let (q_u_bda, q_u_end) = if flags.need_q_u || flags.q_is_f16 {
            let o = kv_tm_end;
            (
                base_bda + o,
                align_up_u64(
                    o.checked_add(q_u_bytes).expect("q_u_end overflow"),
                    VRAM_SUBALLOC_ALIGN,
                ),
            )
        } else {
            (0, kv_tm_end)
        };
        let attn_out_off = q_end;
        let attn_end = q_u_end.max(align_up_u64(
            attn_out_off
                .checked_add(attn_out_bytes)
                .expect("attn_end overflow"),
            VRAM_SUBALLOC_ALIGN,
        ));

        let (gate_bda, up_off, ffn_end) = if flags.ffn_needs_f32 {
            let ffn_bytes = mul_u64(transient_tokens, d_ffn, 4)
                .max(i8_act_bytes(transient_tokens, d_ffn))
                .max(256);
            let g_off = work_pool_off;
            let u_off = align_up_u64(
                g_off.checked_add(ffn_bytes).expect("u_off overflow"),
                VRAM_SUBALLOC_ALIGN,
            );
            let end = align_up_u64(
                u_off.checked_add(ffn_bytes).expect("ffn_end overflow"),
                VRAM_SUBALLOC_ALIGN,
            );
            (base_bda + g_off, u_off, end)
        } else {
            let up_i8_bytes = i8_act_bytes(transient_tokens, d_ffn).max(256);
            let u_off = work_pool_off;
            let end = align_up_u64(
                u_off.checked_add(up_i8_bytes).expect("ffn_end overflow"),
                VRAM_SUBALLOC_ALIGN,
            );
            (0, u_off, end)
        };

        let pooled_off = work_pool_off;
        let pooled_end = align_up_u64(
            pooled_off
                .checked_add(pooled_bytes)
                .expect("pooled_end overflow"),
            VRAM_SUBALLOC_ALIGN,
        );

        off = attn_end.max(ffn_end).max(pooled_end);

        let aux_q_pos_off = alloc_off(&mut off, mul_u64(max_tokens, 4, 1));
        let aux_kv_blocked_off = alloc_off(&mut off, mul_u64(max_kv_stride, 4, 1));
        let aux_doc_span_off = alloc_off(&mut off, mul_u64(transient_tokens, 8, 1));
        let aux_pool_indices_off = alloc_off(&mut off, mul_u64(transient_tokens, 8, 1));
        let (aux_attn_weights_off, aux_attn_weights_bda) = if flags.need_attn_weights {
            let o = alloc_off(&mut off, mul_u64(n_heads, max_kv_stride, 4));
            (o, base_bda + o)
        } else {
            (0, 0)
        };
        let aux_target_idx_off = alloc_off(&mut off, mul_u64(transient_tokens, 4, 1));
        let aux_q_slice_pos_off = alloc_off(&mut off, mul_u64(transient_tokens, 4, 1));
        let aux_tok_to_unique_off = alloc_off(&mut off, mul_u64(transient_tokens, 4, 1));
        let aux_token_ids_off = alloc_off(&mut off, mul_u64(max_tokens, 4, 1));

        Self {
            capacity_tokens: max_tokens,
            capacity_transient_tokens: transient_tokens,
            capacity_kv_stride: max_kv_stride,
            total_bytes: off,
            x_bda: base_bda + x_off,
            x_collapse_bda,
            norm_f32_bda: base_bda + norm_f32_off,
            norm_f16_bda: base_bda + norm_f16_off,
            norm_q8_bda: base_bda + norm_q8_off,
            q_bda: base_bda + q_off,
            q_u_bda,
            k_tm_bda: base_bda + k_tm_off,
            v_tm_bda: base_bda + v_tm_off,
            k_hm_bda: base_bda + k_hm_off,
            v_hm_bda: base_bda + v_hm_off,
            attn_out_bda: base_bda + attn_out_off,
            gate_bda,
            up_bda: base_bda + up_off,
            pooled_bda: base_bda + pooled_off,
            aux_q_pos_bda: base_bda + aux_q_pos_off,
            aux_kv_blocked_bda: base_bda + aux_kv_blocked_off,
            aux_doc_span_bda: base_bda + aux_doc_span_off,
            aux_pool_indices_bda: base_bda + aux_pool_indices_off,
            aux_attn_weights_bda,
            aux_target_idx_bda: base_bda + aux_target_idx_off,
            aux_q_slice_pos_bda: base_bda + aux_q_slice_pos_off,
            aux_tok_to_unique_bda: base_bda + aux_tok_to_unique_off,
            aux_token_ids_bda: base_bda + aux_token_ids_off,
            aux_q_pos_off,
            aux_kv_blocked_off,
            aux_doc_span_off,
            aux_pool_indices_off,
            aux_attn_weights_off,
            pooled_off,
        }
    }
}

/// Layer `L-1` gather-slicing strategy passed into backend layer execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum L1SliceTarget {
    /// Execute full `[N_total, D]` Layer `L-1` (required for `PoolingType::Mean` / `None`, or `B >= N_total`).
    None,
    /// Single-document zero-copy in-place target row `p_target` (`M_active = 1`).
    Single(usize),
    /// Multi-document collapsed target rows (`M_active = count >= 2`).
    Multi {
        count: usize,
        target_idx_bda: u64,
        q_slice_pos_bda: u64,
        doc_span_bda: u64,
    },
}

impl L1SliceTarget {
    #[inline]
    pub fn is_active(self) -> bool {
        !matches!(self, Self::None)
    }

    #[inline]
    pub fn single_target(self) -> Option<usize> {
        match self {
            Self::Single(p) => Some(p),
            _ => Option::None,
        }
    }
}

/// CPU deduplication plan for Layer-0 unique vocabulary token factoring (`[0..U) -> [0..N)`).
pub struct FactorL0Plan {
    pub unique_ids: Vec<u32>,
    pub tok_to_unique: Vec<u32>,
}

/// Deduplicates `seqs` into `[0..U)` unique vocabulary IDs and `[0..N) -> [0..U)` mapping when
/// `U <= (N * 9) / 10` (`N >= 8`, `num_layers > 0`, and `GERU_GPU_FACTOR_L0` enabled).
pub fn try_plan_factor_l0_seqs<T: AsRef<[u32]>>(
    seqs: &[T],
    total_tokens: usize,
    num_layers: usize,
) -> Option<FactorL0Plan> {
    use std::cell::RefCell;

    if num_layers == 0 || total_tokens < 8 || !crate::geru_env::gpu_factor_l0_enabled() {
        return None;
    }
    let max_unique = (total_tokens * 9) / 10;
    if max_unique == 0 {
        return None;
    }
    let cap = (total_tokens * 2).next_power_of_two().max(16);
    let mask = cap - 1;

    thread_local! {
        // Epoch-stamped scratch hash table `(epoch_tag << 33 | (tid + 1), uid)` + index staging
        // eliminates per-call heap alloc/zeroing when unique ratio exceeds Factor-L0 threshold.
        static FACTOR_L0_SCRATCH: RefCell<(Vec<(u64, u32)>, Vec<u32>, Vec<u32>, u32)> =
            const { RefCell::new((Vec::new(), Vec::new(), Vec::new(), 0)) };
    }

    FACTOR_L0_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (table, unique_ids, tok_to_unique, epoch) = &mut *guard;
        *epoch = epoch.wrapping_add(1);
        if *epoch == 0 || *epoch >= (1u32 << 30) {
            table.fill((0u64, 0u32));
            *epoch = 1;
        }
        if table.len() < cap {
            table.resize(cap, (0u64, 0u32));
            table.fill((0u64, 0u32));
            *epoch = 1;
        }
        let epoch_hi = u64::from(*epoch) << 33;
        unique_ids.clear();
        tok_to_unique.clear();

        for seq in seqs {
            for &tid in seq.as_ref() {
                let key = epoch_hi | (u64::from(tid) + 1);
                let mut idx = (tid.wrapping_mul(0x9E37_79B9) as usize) & mask;
                loop {
                    let (k, uid) = table[idx];
                    if (k >> 33) != u64::from(*epoch) {
                        if unique_ids.len() >= max_unique {
                            return None;
                        }
                        let new_uid = unique_ids.len() as u32;
                        unique_ids.push(tid);
                        table[idx] = (key, new_uid);
                        tok_to_unique.push(new_uid);
                        break;
                    } else if k == key {
                        tok_to_unique.push(uid);
                        break;
                    }
                    idx = (idx + 1) & mask;
                }
            }
        }
        if unique_ids.is_empty() || unique_ids.len() > max_unique {
            return None;
        }
        Some(FactorL0Plan {
            unique_ids: unique_ids.clone(),
            tok_to_unique: tok_to_unique.clone(),
        })
    })
}

pub struct GpuBuffer {
    pub buffer: VkBuffer,
    pub memory: VkDeviceMemory,
    pub size: u64,
    pub device_address: u64,
    pub mapped_ptr: *mut u8,
}

// SAFETY: `GpuBuffer` handles and persistent coherent mapped pointers are explicitly synchronized before host/GPU reads.
unsafe impl Send for GpuBuffer {}
// SAFETY: Shared references never unsafely mutate device memory without external GPU/fence synchronization.
unsafe impl Sync for GpuBuffer {}

impl GpuBuffer {
    fn find_memory_type(
        mem_props: &VkPhysicalDeviceMemoryProperties,
        type_filter: u32,
        required_flags: VkFlags,
        preferred_flags: VkFlags,
    ) -> Option<u32> {
        // First pass: look for exact preferred + required match
        for i in 0..mem_props.memoryTypeCount.min(32) {
            if (type_filter & (1u32 << i)) != 0 {
                let flags = mem_props.memoryTypes[i as usize].propertyFlags;
                if (flags & (required_flags | preferred_flags)) == (required_flags | preferred_flags) {
                    return Some(i);
                }
            }
        }
        // Fallback: required only
        for i in 0..mem_props.memoryTypeCount.min(32) {
            if (type_filter & (1u32 << i)) != 0 {
                let flags = mem_props.memoryTypes[i as usize].propertyFlags;
                if (flags & required_flags) == required_flags {
                    return Some(i);
                }
            }
        }
        None
    }

    /// Allocates and binds a Vulkan buffer with optional BDA and persistent host mapping.
    ///
    /// # Safety
    ///
    /// `device` must be a valid `VkDevice` matching `fns` and `mem_props`.
    pub unsafe fn allocate(
        device: VkDevice,
        fns: &DeviceFns,
        mem_props: &VkPhysicalDeviceMemoryProperties,
        size: u64,
        usage: VkFlags,
        required_mem_flags: VkFlags,
        preferred_mem_flags: VkFlags,
        queue_families: &[u32],
        need_bda: bool,
        map_host: bool,
    ) -> Result<Self, String> {
        let alloc_size = size.max(256);
        let concurrent = queue_families.len() >= 2;
        let buf_ci = VkBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            size: alloc_size,
            usage,
            sharingMode: if concurrent {
                VK_SHARING_MODE_CONCURRENT
            } else {
                VK_SHARING_MODE_EXCLUSIVE
            },
            queueFamilyIndexCount: if concurrent {
                queue_families.len() as u32
            } else {
                0
            },
            pQueueFamilyIndices: if concurrent {
                queue_families.as_ptr()
            } else {
                ptr::null()
            },
        };
        let mut buffer: VkBuffer = ptr::null_mut();
        // SAFETY: `device` and `fns` are valid per caller contract; handles allocated here are rolled back on error.
        unsafe {
        vk_check(
            (fns.create_buffer)(device, &buf_ci, ptr::null(), &mut buffer),
            "vkCreateBuffer",
        )?;

        let mut req = VkMemoryRequirements::default();
        (fns.get_buffer_memory_requirements)(device, buffer, &mut req);

        let Some(mem_type_idx) = Self::find_memory_type(
            mem_props,
            req.memoryTypeBits,
            required_mem_flags,
            preferred_mem_flags,
        ) else {
            (fns.destroy_buffer)(device, buffer, ptr::null());
            return Err(format!(
                "No Vulkan memory type satisfies required={:#x}, typeBits={:#x}",
                required_mem_flags, req.memoryTypeBits
            ));
        };

        let flags_info = VkMemoryAllocateFlagsInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            pNext: ptr::null(),
            flags: VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
            deviceMask: 0,
        };
        let alloc_info = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: if need_bda {
                (&flags_info as *const VkMemoryAllocateFlagsInfo) as *const _
            } else {
                ptr::null()
            },
            allocationSize: req.size,
            memoryTypeIndex: mem_type_idx,
        };
        let mut memory: VkDeviceMemory = ptr::null_mut();
        if let Err(e) = vk_check(
            (fns.allocate_memory)(device, &alloc_info, ptr::null(), &mut memory),
            &format!("vkAllocateMemory({} bytes)", req.size),
        ) {
            (fns.destroy_buffer)(device, buffer, ptr::null());
            return Err(e);
        }

        if let Err(e) = vk_check(
            (fns.bind_buffer_memory)(device, buffer, memory, 0),
            "vkBindBufferMemory",
        ) {
            (fns.free_memory)(device, memory, ptr::null());
            (fns.destroy_buffer)(device, buffer, ptr::null());
            return Err(e);
        }

        let mut mapped_ptr = ptr::null_mut();
        if map_host {
            let mut ptr_raw: *mut std::ffi::c_void = ptr::null_mut();
            if let Err(e) = vk_check(
                (fns.map_memory)(device, memory, 0, VK_WHOLE_SIZE, 0, &mut ptr_raw),
                "vkMapMemory",
            ) {
                (fns.free_memory)(device, memory, ptr::null());
                (fns.destroy_buffer)(device, buffer, ptr::null());
                return Err(e);
            }
            mapped_ptr = ptr_raw as *mut u8;
        }

        let device_address = if need_bda {
            let bda_info = VkBufferDeviceAddressInfo {
                sType: VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
                pNext: ptr::null(),
                buffer,
            };
            (fns.get_buffer_device_address)(device, &bda_info)
        } else {
            0
        };

        Ok(Self {
            buffer,
            memory,
            size: alloc_size,
            device_address,
            mapped_ptr,
        })
        }
    }

    /// Unmaps (if mapped) and frees the Vulkan buffer and its backing device memory.
    ///
    /// # Safety
    ///
    /// `device` must match the allocating `VkDevice` of `self`, `fns` must be valid, and no GPU work may still reference this buffer.
    pub unsafe fn destroy(&mut self, device: VkDevice, fns: &DeviceFns) {
        // SAFETY: No active GPU commands reference `self` and handles belong to `device`.
        unsafe {
        if !self.mapped_ptr.is_null() && !self.memory.is_null() {
            (fns.unmap_memory)(device, self.memory);
            self.mapped_ptr = ptr::null_mut();
        }
        if !self.buffer.is_null() {
            (fns.destroy_buffer)(device, self.buffer, ptr::null());
            self.buffer = ptr::null_mut();
        }
        if !self.memory.is_null() {
            (fns.free_memory)(device, self.memory, ptr::null());
            self.memory = ptr::null_mut();
        }
        }
    }
}

/// Asynchronous `S`-slot (`2 <= S <= 8`) PCIe DMA ring using `VK_QUEUE_TRANSFER_BIT`
/// and `VK_SEMAPHORE_TYPE_TIMELINE` with per-slot compute command buffers/fences.
pub struct StreamingTransferRing {
    pub slots: usize,
    pub slot_stride_bytes: u64,
    pub ring_vram_offset: u64,
    pub staging_buf: GpuBuffer,
    pub xfer_pool: VkCommandPool,
    pub xfer_cmds: Vec<VkCommandBuffer>,
    pub compute_pool: VkCommandPool,
    pub compute_cmds: Vec<VkCommandBuffer>,
    pub compute_fences: Vec<VkFence>,
    pub compute_pending: Vec<bool>,
    pub xfer_sem: VkSemaphore,
    pub compute_sem: VkSemaphore,
    pub xfer_seq: u64,
    pub compute_seq: u64,
    pub slot_last_xfer_val: Vec<u64>,
    pub slot_last_compute_val: Vec<u64>,
    pub total_dma_bytes: u64,
    pub last_pass_dma_ns: Vec<f64>,
}

// SAFETY: Synchronized externally via `&mut GpuEngine` and timeline semaphores.
unsafe impl Send for StreamingTransferRing {}
// SAFETY: Transfer ring slots are synchronized via timeline semaphores and external engine borrowing.
unsafe impl Sync for StreamingTransferRing {}

impl StreamingTransferRing {
    /// Creates a multi-slot pinned staging ring with per-slot transfer/compute pools and timeline semaphores.
    ///
    /// # Safety
    ///
    /// `device` must be a valid `VkDevice` matching `fns`, `mem_props`, and queue family indices.
    pub unsafe fn new(
        device: VkDevice,
        fns: &DeviceFns,
        mem_props: &VkPhysicalDeviceMemoryProperties,
        compute_qf: u32,
        transfer_qf: u32,
        shared_qfs: &[u32],
        slots: usize,
        max_layer_bytes: u64,
        ring_vram_offset: u64,
        num_layers: usize,
    ) -> Result<Self, String> {
        let slots = slots.clamp(1, 8);
        let slot_stride = align_up_u64(max_layer_bytes.max(4096), 4096);
        let total_staging = (slots as u64) * slot_stride;

        // SAFETY: Caller guarantees valid `device`, `fns`, `mem_props`, and queue family indices.
        unsafe {
        let staging_buf = GpuBuffer::allocate(
            device,
            fns,
            mem_props,
            total_staging,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            shared_qfs,
            false,
            true,
        )?;

        let pool_ci = VkCommandPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            pNext: ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queueFamilyIndex: transfer_qf,
        };
        let mut xfer_pool: VkCommandPool = ptr::null_mut();
        if let Err(e) = vk_check(
            (fns.create_command_pool)(device, &pool_ci, ptr::null(), &mut xfer_pool),
            "vkCreateCommandPool(transfer)",
        ) {
            let mut sb = staging_buf;
            sb.destroy(device, fns);
            return Err(e);
        }

        let alloc_ci = VkCommandBufferAllocateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: ptr::null(),
            commandPool: xfer_pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: slots as u32,
        };
        let mut xfer_cmds = vec![ptr::null_mut(); slots];
        if let Err(e) = vk_check(
            (fns.allocate_command_buffers)(device, &alloc_ci, xfer_cmds.as_mut_ptr()),
            "vkAllocateCommandBuffers(transfer)",
        ) {
            (fns.destroy_command_pool)(device, xfer_pool, ptr::null());
            let mut sb = staging_buf;
            sb.destroy(device, fns);
            return Err(e);
        }

        let cpool_ci = VkCommandPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            pNext: ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queueFamilyIndex: compute_qf,
        };
        let mut compute_pool: VkCommandPool = ptr::null_mut();
        if let Err(e) = vk_check(
            (fns.create_command_pool)(device, &cpool_ci, ptr::null(), &mut compute_pool),
            "vkCreateCommandPool(ring_compute)",
        ) {
            (fns.destroy_command_pool)(device, xfer_pool, ptr::null());
            let mut sb = staging_buf;
            sb.destroy(device, fns);
            return Err(e);
        }

        let calloc_ci = VkCommandBufferAllocateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: ptr::null(),
            commandPool: compute_pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: slots as u32,
        };
        let mut compute_cmds = vec![ptr::null_mut(); slots];
        if let Err(e) = vk_check(
            (fns.allocate_command_buffers)(device, &calloc_ci, compute_cmds.as_mut_ptr()),
            "vkAllocateCommandBuffers(ring_compute)",
        ) {
            (fns.destroy_command_pool)(device, compute_pool, ptr::null());
            (fns.destroy_command_pool)(device, xfer_pool, ptr::null());
            let mut sb = staging_buf;
            sb.destroy(device, fns);
            return Err(e);
        }

        let fence_ci = VkFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
        };
        let mut compute_fences: Vec<VkFence> = Vec::with_capacity(slots);
        for _ in 0..slots {
            let mut f: VkFence = ptr::null_mut();
            if let Err(e) = vk_check(
                (fns.create_fence)(device, &fence_ci, ptr::null(), &mut f),
                "vkCreateFence(ring_compute)",
            ) {
                for df in compute_fences {
                    (fns.destroy_fence)(device, df, ptr::null());
                }
                (fns.destroy_command_pool)(device, compute_pool, ptr::null());
                (fns.destroy_command_pool)(device, xfer_pool, ptr::null());
                let mut sb = staging_buf;
                sb.destroy(device, fns);
                return Err(e);
            }
            compute_fences.push(f);
        }

        let create_timeline = || -> Result<VkSemaphore, String> {
            let st_ci = VkSemaphoreTypeCreateInfo {
                sType: VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
                pNext: ptr::null(),
                semaphoreType: VK_SEMAPHORE_TYPE_TIMELINE,
                initialValue: 0,
            };
            let s_ci = VkSemaphoreCreateInfo {
                sType: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
                pNext: (&st_ci as *const VkSemaphoreTypeCreateInfo) as *const _,
                flags: 0,
            };
            let mut sem: VkSemaphore = ptr::null_mut();
            vk_check(
                (fns.create_semaphore)(device, &s_ci, ptr::null(), &mut sem),
                "vkCreateSemaphore(timeline)",
            )?;
            Ok(sem)
        };

        let xfer_sem = match create_timeline() {
            Ok(s) => s,
            Err(e) => {
                for df in compute_fences {
                    (fns.destroy_fence)(device, df, ptr::null());
                }
                (fns.destroy_command_pool)(device, compute_pool, ptr::null());
                (fns.destroy_command_pool)(device, xfer_pool, ptr::null());
                let mut sb = staging_buf;
                sb.destroy(device, fns);
                return Err(e);
            }
        };
        let compute_sem = match create_timeline() {
            Ok(s) => s,
            Err(e) => {
                (fns.destroy_semaphore)(device, xfer_sem, ptr::null());
                for df in compute_fences {
                    (fns.destroy_fence)(device, df, ptr::null());
                }
                (fns.destroy_command_pool)(device, compute_pool, ptr::null());
                (fns.destroy_command_pool)(device, xfer_pool, ptr::null());
                let mut sb = staging_buf;
                sb.destroy(device, fns);
                return Err(e);
            }
        };

        Ok(Self {
            slots,
            slot_stride_bytes: slot_stride,
            ring_vram_offset,
            staging_buf,
            xfer_pool,
            xfer_cmds,
            compute_pool,
            compute_cmds,
            compute_fences,
            compute_pending: vec![false; slots],
            xfer_sem,
            compute_sem,
            xfer_seq: 0,
            compute_seq: 0,
            slot_last_xfer_val: vec![0; slots],
            slot_last_compute_val: vec![0; slots],
            total_dma_bytes: 0,
            last_pass_dma_ns: vec![0.0; num_layers],
        })
        }
    }

    /// Destroys timeline semaphores, command pools, and the host staging buffer owned by the ring.
    ///
    /// # Safety
    ///
    /// `device` must match the owning `VkDevice` of `self`, `fns` must be valid, and all queued DMA/compute work must have completed.
    pub unsafe fn destroy(&mut self, device: VkDevice, fns: &DeviceFns) {
        // SAFETY: All ring transfers and compute consumers are idle and handles belong to `device`.
        unsafe {
        if !self.compute_sem.is_null() {
            (fns.destroy_semaphore)(device, self.compute_sem, ptr::null());
            self.compute_sem = ptr::null_mut();
        }
        if !self.xfer_sem.is_null() {
            (fns.destroy_semaphore)(device, self.xfer_sem, ptr::null());
            self.xfer_sem = ptr::null_mut();
        }
        for f in self.compute_fences.drain(..) {
            if !f.is_null() {
                (fns.destroy_fence)(device, f, ptr::null());
            }
        }
        if !self.compute_pool.is_null() {
            (fns.destroy_command_pool)(device, self.compute_pool, ptr::null());
            self.compute_pool = ptr::null_mut();
        }
        if !self.xfer_pool.is_null() {
            (fns.destroy_command_pool)(device, self.xfer_pool, ptr::null());
            self.xfer_pool = ptr::null_mut();
        }
        self.staging_buf.destroy(device, fns);
        }
    }

    /// Waits ONLY for any prior `transfer_queue` read of `staging_buf[slot]` to finish (`xfer_sem`),
    /// then copies layer bytes from `mmap` / `requant_cache` into `staging_buf[slot]` (caller evicts mmap PTEs separately after DMA submit).
    /// Can execute concurrently while `compute_queue` is still using `layers_vram_buf[slot]`.
    ///
    /// # Safety
    ///
    /// `device` and `fns` must match `self`, `slot < self.slots`, and `self.staging_buf.mapped_ptr` must be valid for `self.staging_buf.size` bytes.
    pub unsafe fn prepare_layer_staging(
        &mut self,
        device: VkDevice,
        fns: &DeviceFns,
        slot: usize,
        plan: &LayerPlanGpu,
        mmap: &crate::memory::MemoryMappedModel,
        requant_cache: Option<&crate::requant::RequantCache>,
        measure_dma: bool,
    ) -> Result<(), String> {
        // SAFETY: `wait_slot_xfer_ready` synchronizes host writes against prior DMA reads; all destination pointers stay within `staging_buf`.
        unsafe {
        self.wait_slot_xfer_ready(device, fns, slot)?;

        let t0 = if measure_dma { Some(Instant::now()) } else { None };
        let staging_off = (slot as u64)
            .checked_mul(self.slot_stride_bytes)
            .ok_or_else(|| "prepare_layer_staging offset overflow".to_string())?;
        if plan.byte_len > self.slot_stride_bytes
            || staging_off.checked_add(plan.byte_len).is_none_or(|e| e > self.staging_buf.size)
        {
            return Err(format!(
                "prepare_layer_staging bounds violation: slot={} off={} len={} stride={} buf_size={}",
                slot, staging_off, plan.byte_len, self.slot_stride_bytes, self.staging_buf.size
            ));
        }
        let dst_ptr = self.staging_buf.mapped_ptr.add(staging_off as usize);

        if plan.contiguous_from_layers_region {
            copy_mmap_span_to_staging(
                dst_ptr,
                mmap,
                plan.layers_region_start as usize,
                plan.byte_len as usize,
            )?;
        } else {
            for m in plan.matrices_all() {
                if m.byte_len == 0 || m.kind == GpuWeightKind::None {
                    continue;
                }
                let end_in_layer = m
                    .rel_offset_in_layer
                    .checked_add(m.byte_len)
                    .ok_or_else(|| "prepare_layer_staging matrix offset overflow".to_string())?;
                if end_in_layer > plan.byte_len || end_in_layer > self.slot_stride_bytes {
                    return Err(format!(
                        "prepare_layer_staging matrix out of layer bounds: rel={} len={} layer_len={} stride={}",
                        m.rel_offset_in_layer, m.byte_len, plan.byte_len, self.slot_stride_bytes
                    ));
                }
                let d0 = m.rel_offset_in_layer as usize;
                let len = m.byte_len as usize;
                if let Some(rq_bytes) = requant_cache.and_then(|rq| rq.lookup(m.src_file_offset)) {
                    if rq_bytes.len() < len {
                        return Err(format!(
                            "prepare_layer_staging requant_cache short buffer: {} < {}",
                            rq_bytes.len(),
                            len
                        ));
                    }
                    parallel_copy_nonoverlapping(dst_ptr.add(d0), rq_bytes.as_ptr(), len);
                } else {
                    copy_mmap_span_to_staging(
                        dst_ptr.add(d0),
                        mmap,
                        m.src_file_offset as usize,
                        len,
                    )?;
                }
            }
        }
        if let Some(st) = t0 {
            if plan.layer_idx < self.last_pass_dma_ns.len() {
                self.last_pass_dma_ns[plan.layer_idx] += st.elapsed().as_nanos() as f64;
            }
        }
        Ok(())
        }
    }

    /// Waits on the timeline semaphore for any pending GPU transfer out of `staging_buf[slot]`.
    ///
    /// # Safety
    ///
    /// `device` and `fns` must be valid for `self.xfer_sem`, and `slot < self.slot_last_xfer_val.len()`.
    pub unsafe fn wait_slot_xfer_ready(
        &self,
        device: VkDevice,
        fns: &DeviceFns,
        slot: usize,
    ) -> Result<(), String> {
        let xfer_wait = self.slot_last_xfer_val[slot];
        if xfer_wait > 0 {
            let wi = VkSemaphoreWaitInfo {
                sType: VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
                pNext: ptr::null(),
                flags: 0,
                semaphoreCount: 1,
                pSemaphores: &self.xfer_sem,
                pValues: &xfer_wait,
            };
            // SAFETY: Caller guarantees `device`, `fns`, and `self.xfer_sem` remain valid.
            unsafe {
                vk_check(
                    (fns.wait_semaphores)(device, &wi, 5_000_000_000),
                    "vkWaitSemaphores(xfer_sem)",
                )?;
            }
        }
        Ok(())
    }

    /// Prepares `staging_buf[slot]` directly from an in-memory locked/resident host slice (host-RAM overflow cache
    /// or `NvmeDirectReader` bounce buffer) without touching mmap PTEs.
    ///
    /// # Safety
    ///
    /// `device` and `fns` must be valid for `self`, `slot < self.slots`, and `self.staging_buf.mapped_ptr` must be mapped for `self.staging_buf.size` bytes.
    pub unsafe fn prepare_layer_staging_bytes(
        &mut self,
        device: VkDevice,
        fns: &DeviceFns,
        slot: usize,
        layer_idx: usize,
        src_bytes: &[u8],
        measure_dma: bool,
    ) -> Result<(), String> {
        // SAFETY: `wait_slot_xfer_ready` ensures prior DMA finished and bounds check caps writes within `staging_buf`.
        unsafe {
            self.wait_slot_xfer_ready(device, fns, slot)?;
            let t0 = if measure_dma { Some(Instant::now()) } else { None };
            let staging_off = (slot as u64)
                .checked_mul(self.slot_stride_bytes)
                .ok_or_else(|| "prepare_layer_staging_bytes offset overflow".to_string())?;
            if src_bytes.len() as u64 <= self.slot_stride_bytes
                && staging_off
                    .checked_add(src_bytes.len() as u64)
                    .is_some_and(|e| e <= self.staging_buf.size)
            {
                let dst_ptr = self.staging_buf.mapped_ptr.add(staging_off as usize);
                parallel_copy_nonoverlapping(dst_ptr, src_bytes.as_ptr(), src_bytes.len());
            } else {
                return Err(format!(
                    "prepare_layer_staging_bytes overflow: len={} stride={} off={} buf_size={}",
                    src_bytes.len(),
                    self.slot_stride_bytes,
                    staging_off,
                    self.staging_buf.size
                ));
            }
            if let Some(st) = t0 {
                if layer_idx < self.last_pass_dma_ns.len() {
                    self.last_pass_dma_ns[layer_idx] += st.elapsed().as_nanos() as f64;
                }
            }
            Ok(())
        }
    }

    /// Waits for any previous compute work using `slot` in `layers_vram_buf`, submits async
    /// `vkCmdCopyBuffer` from `staging_buf[slot]` on `transfer_queue`, and returns `(vram_offset, xfer_signal_val)`.
    ///
    /// # Safety
    ///
    /// `device`, `fns`, `transfer_queue`, and `layers_vram_buf` must be valid and belong to the same device; `slot < self.slots`.
    pub unsafe fn submit_layer_dma(
        &mut self,
        device: VkDevice,
        fns: &DeviceFns,
        transfer_queue: &std::sync::Mutex<VkQueue>,
        layers_vram_buf: VkBuffer,
        slot: usize,
        plan: &LayerPlanGpu,
        measure_dma: bool,
    ) -> Result<(u64, u64), String> {
        // SAFETY: `device`, `fns`, `transfer_queue`, and `layers_vram_buf` are valid per caller contract; timeline wait protects `layers_vram_buf[slot]`.
        unsafe {
        let wait_val = self.slot_last_compute_val[slot];
        if wait_val > 0 {
            let wi = VkSemaphoreWaitInfo {
                sType: VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
                pNext: ptr::null(),
                flags: 0,
                semaphoreCount: 1,
                pSemaphores: &self.compute_sem,
                pValues: &wait_val,
            };
            vk_check((fns.wait_semaphores)(device, &wi, 5_000_000_000), "vkWaitSemaphores(compute_sem)")?;
        }

        let t0 = if measure_dma { Some(Instant::now()) } else { None };
        let staging_off = (slot as u64)
            .checked_mul(self.slot_stride_bytes)
            .ok_or_else(|| "submit_layer_dma staging offset overflow".to_string())?;
        if plan.byte_len > self.slot_stride_bytes
            || staging_off.checked_add(plan.byte_len).is_none_or(|e| e > self.staging_buf.size)
        {
            return Err(format!(
                "submit_layer_dma staging out of bounds: slot={} off={} len={} stride={} buf_size={}",
                slot, staging_off, plan.byte_len, self.slot_stride_bytes, self.staging_buf.size
            ));
        }
        let vram_off = self
            .ring_vram_offset
            .checked_add(staging_off)
            .ok_or_else(|| "submit_layer_dma vram_off overflow".to_string())?;
        let cmd = self.xfer_cmds[slot];
        vk_check((fns.reset_command_buffer)(cmd, 0), "vkResetCommandBuffer(xfer)")?;
        let begin_ci = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            pInheritanceInfo: ptr::null(),
        };
        vk_check((fns.begin_command_buffer)(cmd, &begin_ci), "vkBeginCommandBuffer(xfer)")?;
        let region = VkBufferCopy {
            srcOffset: staging_off,
            dstOffset: vram_off,
            size: plan.byte_len,
        };
        if plan.byte_len > 0 {
            (fns.cmd_copy_buffer)(cmd, self.staging_buf.buffer, layers_vram_buf, 1, &region);
        }
        vk_check((fns.end_command_buffer)(cmd), "vkEndCommandBuffer(xfer)")?;

        let sig_val = self.xfer_seq + 1;
        let tl_info = VkTimelineSemaphoreSubmitInfo {
            sType: VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreValueCount: 0,
            pWaitSemaphoreValues: ptr::null(),
            signalSemaphoreValueCount: 1,
            pSignalSemaphoreValues: &sig_val,
        };
        let submit = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: (&tl_info as *const VkTimelineSemaphoreSubmitInfo) as *const _,
            waitSemaphoreCount: 0,
            pWaitSemaphores: ptr::null(),
            pWaitDstStageMask: ptr::null(),
            commandBufferCount: 1,
            pCommandBuffers: &cmd,
            signalSemaphoreCount: 1,
            pSignalSemaphores: &self.xfer_sem,
        };
        let submit_rc = {
            let q = transfer_queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (fns.queue_submit)(*q, 1, &submit, ptr::null_mut())
        };
        vk_check(submit_rc, "vkQueueSubmit(xfer)")?;
        self.xfer_seq = sig_val;
        self.slot_last_xfer_val[slot] = sig_val;
        self.total_dma_bytes += plan.byte_len;
        if let Some(st) = t0 {
            if plan.layer_idx < self.last_pass_dma_ns.len() {
                self.last_pass_dma_ns[plan.layer_idx] += st.elapsed().as_nanos() as f64;
            }
        }
        Ok((vram_off, sig_val))
        }
    }
}

#[cfg(test)]
mod scratch_layout_tests {
    use super::{ScratchLayoutFlags, ScratchVramLayout};

    #[test]
    fn scratch_build_preserves_legacy_vulkan_layout() {
        let base = 0x1_0000_0000u64;
        let legacy = ScratchVramLayout::build(base, 512, 512, 2560, 9728, 32, 128, 8);
        let explicit = ScratchVramLayout::build_with_flags(
            base,
            512,
            512,
            2560,
            9728,
            32,
            128,
            8,
            ScratchLayoutFlags::default(),
        );
        assert_eq!(legacy.total_bytes, explicit.total_bytes);
        assert_eq!(legacy.capacity_tokens, explicit.capacity_tokens);
        assert_eq!(legacy.capacity_transient_tokens, explicit.capacity_transient_tokens);
        assert_eq!(legacy.gate_bda, explicit.gate_bda);
        assert_eq!(legacy.up_bda, explicit.up_bda);
        assert_eq!(legacy.x_collapse_bda, explicit.x_collapse_bda);
        assert_eq!(legacy.aux_attn_weights_bda, explicit.aux_attn_weights_bda);
        assert!(legacy.gate_bda >= base);
        assert!(legacy.x_collapse_bda >= base);
        assert!(legacy.aux_attn_weights_bda >= base);
    }

    #[test]
    fn cuda_scratch_diet_and_512t_chunking_slashes_8192t_vram() {
        let base = 0x2_0000_0000u64;
        let cuda_flags = ScratchLayoutFlags {
            max_transient_tokens: Some(512),
            ffn_needs_f32: false,
            cuda_i8_norm_only: true,
            q_is_f16: true,
            need_x_collapse: false,
            need_q_u: true,
            need_attn_weights: false,
        };

        // Qwen3-4B (d_model=2560, d_ffn=9728, n_heads=32, head_dim=128, n_kv_heads=8)
        let qwen_legacy_512 = ScratchVramLayout::build(base, 512, 512, 2560, 9728, 32, 128, 8);
        let qwen_cuda_512 = ScratchVramLayout::build_with_flags(
            base, 512, 512, 2560, 9728, 32, 128, 8, cuda_flags,
        );
        assert!(
            qwen_cuda_512.total_bytes * 2 < qwen_legacy_512.total_bytes,
            "expected CUDA 512t diet < 50% of legacy ({} vs {})",
            qwen_cuda_512.total_bytes,
            qwen_legacy_512.total_bytes
        );
        assert_eq!(qwen_cuda_512.gate_bda, 0);
        assert_eq!(qwen_cuda_512.x_collapse_bda, 0);
        assert_eq!(qwen_cuda_512.aux_attn_weights_bda, 0);
        assert!(qwen_cuda_512.q_u_bda > 0);

        let qwen_legacy_8192 = ScratchVramLayout::build(base, 8192, 8192, 2560, 9728, 32, 128, 8);
        let qwen_cuda_8192 = ScratchVramLayout::build_with_flags(
            base, 8192, 8192, 2560, 9728, 32, 128, 8, cuda_flags,
        );
        assert!(
            qwen_legacy_8192.total_bytes > 900 * 1024 * 1024,
            "legacy 8192t baseline should exceed 900 MiB (got {})",
            qwen_legacy_8192.total_bytes
        );
        assert!(
            qwen_cuda_8192.total_bytes < 160 * 1024 * 1024,
            "chunked CUDA 8192t Qwen3-4B scratch must stay < 160 MiB (got {} MiB)",
            qwen_cuda_8192.total_bytes / (1024 * 1024)
        );

        // Harrier-0.6B (d_model=1024, d_ffn=3072, n_heads=16, head_dim=128, n_kv_heads=8)
        let harrier_cuda_8192 = ScratchVramLayout::build_with_flags(
            base, 8192, 8192, 1024, 3072, 16, 128, 8, cuda_flags,
        );
        assert!(
            harrier_cuda_8192.total_bytes < 90 * 1024 * 1024,
            "chunked CUDA 8192t Harrier-0.6B scratch must stay < 90 MiB (got {} MiB)",
            harrier_cuda_8192.total_bytes / (1024 * 1024)
        );

        // head_dim=80 / non-f16-Q omits q_u unless need_q_u is requested.
        let minimal_no_qu = ScratchVramLayout::build_with_flags(
            base,
            512,
            512,
            1024,
            3072,
            16,
            64,
            8,
            ScratchLayoutFlags {
                q_is_f16: false,
                need_q_u: false,
                ..cuda_flags
            },
        );
        assert_eq!(minimal_no_qu.q_u_bda, 0);
    }

    #[test]
    fn vulkan_norm_f16_covers_wide_q_dim_without_aliasing() {
        let base = 0x3_0000_0000u64;
        for (d_model, n_heads, head_dim) in [(2560usize, 32usize, 128usize), (1024, 32, 128)] {
            let q_dim = n_heads * head_dim;
            let tokens = 64usize;
            let layout = ScratchVramLayout::build(
                base, tokens, tokens, d_model, d_model * 4, n_heads, head_dim, 8,
            );
            let req_f16_bytes = (tokens as u64) * (q_dim as u64) * 2;
            assert!(
                layout.norm_q8_bda >= layout.norm_f16_bda + req_f16_bytes,
                "norm_f16_bda would overlap norm_q8_bda when q_dim={q_dim} > d_model={d_model} (gap={}, need={req_f16_bytes})",
                layout.norm_q8_bda.saturating_sub(layout.norm_f16_bda)
            );
        }
    }

    #[test]
    fn os_page_size_and_copy_mmap_span_bounds_checks() {
        let ps = super::os_page_size();
        assert!(ps >= 4096 && ps.is_power_of_two(), "unexpected page size {ps}");

        let path = std::env::temp_dir().join(format!(
            "geru_mmap_span_bounds_{}_{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let payload: Vec<u8> = (0u8..64).collect();
        std::fs::write(&path, &payload).unwrap();
        let file = crate::fs_util::exclusive_read_open(&path).unwrap();
        let mmap = crate::memory::MemoryMappedModel::from_file(&file).unwrap();

        let mut dst = vec![0u8; 32];
        // Valid non-empty copy
        unsafe {
            super::copy_mmap_span_to_staging(dst.as_mut_ptr(), &mmap, 8, 16).unwrap();
        }
        assert_eq!(&dst[..16], &payload[8..24]);

        // Zero-length copy succeeds cleanly
        unsafe {
            super::copy_mmap_span_to_staging(dst.as_mut_ptr(), &mmap, 64, 0).unwrap();
            super::copy_mmap_span_to_staging_and_evict(dst.as_mut_ptr(), &mmap, 64, 0).unwrap();
        }

        // Checked addition overflow returns Err
        let err_ovf = unsafe {
            super::copy_mmap_span_to_staging(dst.as_mut_ptr(), &mmap, usize::MAX - 8, 16)
        }
        .unwrap_err();
        assert!(err_ovf.contains("overflow"), "unexpected err: {err_ovf}");

        let err_ovf2 = unsafe {
            super::copy_mmap_span_to_staging_and_evict(dst.as_mut_ptr(), &mmap, usize::MAX - 8, 16)
        }
        .unwrap_err();
        assert!(err_ovf2.contains("overflow"), "unexpected err: {err_ovf2}");

        // Out-of-bounds span returns Err
        let err_oob = unsafe {
            super::copy_mmap_span_to_staging(dst.as_mut_ptr(), &mmap, 48, 32)
        }
        .unwrap_err();
        assert!(err_oob.contains("out of bounds"), "unexpected err: {err_oob}");

        let err_oob2 = unsafe {
            super::copy_mmap_span_to_staging_and_evict(dst.as_mut_ptr(), &mmap, 48, 32)
        }
        .unwrap_err();
        assert!(err_oob2.contains("out of bounds"), "unexpected err: {err_oob2}");

        drop(mmap);
        drop(file);
        let _ = std::fs::remove_file(&path);
    }
}
