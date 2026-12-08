//! # Memory-Mapped Model Management & Deterministic Ring-Buffered Residency
//!
//! Provides zero-copy memory-mapped file access, RAII layer lifetime guards (`LayerWeightGuard`),
//! and active OS virtual memory page purging (`DiscardVirtualMemory` / `VirtualUnlock` / `MADV_DONTNEED`)
//! governed by [`crate::budget::CpuResidencyPlan`]:
//! 1. **Full Resident (`resident_layer_cap == 0`)**: Keeps all layers resident in physical DRAM.
//! 2. **Ring-Buffered (`2..L`)**: Pins the prefix `(cap - slots)` layers and streams remaining layers
//!    through `slots` asynchronous ping-pong slots with immediate OS page eviction.
//! 3. **Single-Slot (`1`)**: Synchronous 1-layer window under ultra-tight Host RAM ceilings.

use std::fs::File;
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use memmap2::{Mmap, MmapOptions};

use crate::error::GeruError;
use crate::gguf::LayerBlock;
use crate::types::TensorDesc;

/// Granularity (`32 KiB` = `8` `4 KiB` pages, ~10 µs/chunk) for cooperative/async page
/// pre-touching so background workers yield to foreground pool completion within <10 µs.
const TOUCH_CHUNK_BYTES: usize = 32 * 1024;

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn SetProcessWorkingSetSizeEx(
        hProcess: windows_sys::Win32::Foundation::HANDLE,
        dwMinimumWorkingSetSize: usize,
        dwMaximumWorkingSetSize: usize,
        Flags: u32,
    ) -> i32;
}

/// Raises the soft process working-set minimum so `VirtualLock` can pin `lock_bytes`
/// without failing with `ERROR_WORKING_SET_QUOTA` (`1453`). Never sets hard enforcement
/// flags (`Flags = 0`), and is ONLY used when `layers == 0`.
#[cfg(windows)]
fn raise_working_set_quota_for_lock(lock_bytes: usize) -> bool {
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let min_ws = lock_bytes.saturating_add(64 * 1024 * 1024);
    let max_ws = lock_bytes.saturating_add(512 * 1024 * 1024);
    // SAFETY: soft working-set hint (`Flags = 0`) on the current process handle.
    unsafe { SetProcessWorkingSetSizeEx(GetCurrentProcess(), min_ws, max_ws, 0) != 0 }
}

/// Restores a small soft `MinimumWorkingSetSize` before unlocking full-model pages so
/// Windows NT's `NtUnlockVirtualMemory` can immediately trim unlocked mapped PTEs.
#[cfg(windows)]
fn reset_working_set_quota() {
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: soft working-set reset (`Flags = 0`) on the current process handle.
    unsafe {
        let _ = SetProcessWorkingSetSizeEx(
            GetCurrentProcess(),
            4 * 1024 * 1024,
            64 * 1024 * 1024,
            0,
        );
    }
}

/// Touches one `TOUCH_CHUNK_BYTES` slice of `[base_ptr .. base_ptr + total_len)` at `4 KiB`
/// page stride so the OS installs hardware PTEs before compute kernels read the weights.
#[inline]
fn touch_chunk_pages(base_ptr: usize, total_len: usize, chunk_idx: usize) {
    let chunk_start = chunk_idx.saturating_mul(TOUCH_CHUNK_BYTES);
    if chunk_start >= total_len || base_ptr == 0 {
        return;
    }
    let chunk_end = chunk_start.saturating_add(TOUCH_CHUNK_BYTES).min(total_len);
    let mut off = chunk_start;
    while off < chunk_end {
        // SAFETY: `[base_ptr .. base_ptr + total_len)` lies strictly within a live read-only
        // `.geru` or `.gguf` memory mapping owned by `MemoryMappedModel`.
        unsafe {
            let _ = std::ptr::read_volatile((base_ptr + off) as *const u8);
        }
        off += 4096;
    }
    if chunk_end > chunk_start && (chunk_end & 4095) != 0 {
        let last = chunk_end - 1;
        if last >= off.saturating_sub(4096) {
            // SAFETY: `last < total_len` within the live read-only memory mapping.
            unsafe {
                let _ = std::ptr::read_volatile((base_ptr + last) as *const u8);
            }
        }
    }
}

/// Cooperatively faults `[base_ptr .. base_ptr + total_len)` across up to `num_threads`
/// workers of `global_thread_pool()` with zero heap allocations. Returns the RDTSC cycles
/// spent inside `execute_batch_scoped_slice` (when telemetry is enabled) so caller-serial
/// telemetry does not double-count pool execution cycles.
fn parallel_touch_span(base_ptr: usize, total_len: usize, num_threads: usize) -> u64 {
    if base_ptr == 0 || total_len == 0 {
        return 0;
    }
    let total_chunks = total_len.div_ceil(TOUCH_CHUNK_BYTES);
    let n_workers = num_threads.clamp(1, 16).min(total_chunks);
    if n_workers <= 1 {
        for c in 0..total_chunks {
            touch_chunk_pages(base_ptr, total_len, c);
        }
        return 0;
    }
    let cursor = AtomicUsize::new(0);
    let cursor_ref = &cursor;
    let prof = crate::telemetry::is_telemetry_enabled();
    let t0 = if prof { crate::telemetry::rdtsc_start() } else { 0 };
    let mut tasks: [Option<_>; 16] = [
        None, None, None, None, None, None, None, None,
        None, None, None, None, None, None, None, None,
    ];
    for slot in tasks.iter_mut().take(n_workers) {
        *slot = Some(move || loop {
            let c = cursor_ref.fetch_add(1, Ordering::Relaxed);
            if c >= total_chunks {
                break;
            }
            touch_chunk_pages(base_ptr, total_len, c);
        });
    }
    let _ = crate::kernels::global_thread_pool().execute_batch_scoped_slice(&mut tasks[..n_workers]);
    if prof {
        crate::telemetry::rdtsc_end().saturating_sub(t0)
    } else {
        0
    }
}

/// Evicts an interior page-aligned mapped range `[aligned_ptr .. aligned_ptr + aligned_len)`
/// and updates `evictions` counters identically to `evict_raw_ptr_range`.
fn evict_aligned_mapped_span(aligned_ptr: usize, aligned_len: usize, evictions: &EvictionStats) {
    if aligned_ptr == 0 || aligned_len == 0 {
        return;
    }
    evictions.evict_calls.fetch_add(1, Ordering::Relaxed);
    let ptr = aligned_ptr as *mut std::ffi::c_void;

    #[cfg(windows)]
    // SAFETY: `aligned_ptr .. +aligned_len` is an interior page-aligned sub-range of a live
    // read-only file-backed mapping (`SEC_FILE`) owned by `MemoryMappedModel`. Skip
    // `DiscardVirtualMemory` (which unconditionally fails on read-only file views) and
    // invoke `VirtualUnlock` directly so Windows NT trims mapped PTEs in a single syscall.
    unsafe {
        use windows_sys::Win32::System::Memory::VirtualUnlock;
        if VirtualUnlock(ptr, aligned_len) != 0 {
            evictions
                .unlock_success_bytes
                .fetch_add(aligned_len as u64, Ordering::Relaxed);
        } else {
            evictions
                .unlock_not_locked_bytes
                .fetch_add(aligned_len as u64, Ordering::Relaxed);
        }
    }

    #[cfg(unix)]
    // SAFETY: page-aligned `madvise(MADV_DONTNEED)` over engine-owned read-only mapping.
    unsafe {
        libc::madvise(ptr, aligned_len, libc::MADV_DONTNEED);
        evictions
            .unlock_success_bytes
            .fetch_add(aligned_len as u64, Ordering::Relaxed);
    }

    #[cfg(not(any(windows, unix)))]
    {
        let _ = ptr;
    }
}

/// Raw layer layout captured at `configure_layer_streaming` so `set_layers` or
/// `set_requant_cache` can rebuild the streaming state at any time.
#[derive(Clone, Copy, Debug)]
struct LayerLayoutMeta {
    gguf_offset: usize,
    gguf_bytes: usize,
    /// Subset of 2D GEMM tensors in this layer (`attn_q/k/v/output`, `ffn_gate/up/down`)
    /// recorded by absolute GGUF file offset for `.geru` span resolution.
    gemm_offsets: [u64; 7],
    gemm_count: u8,
}

/// Precomputed page-aligned touch and interior-evict spans for a single Transformer layer.
#[derive(Clone, Copy, Debug, Default)]
struct LayerSpanSpec {
    touch_ptr: usize,
    touch_len: usize,
    total_chunks: usize,
    geru_evict_ptr: usize,
    geru_evict_len: usize,
    gguf_evict_ptr: usize,
    gguf_evict_len: usize,
}

impl LayerSpanSpec {
    #[inline]
    fn evict(&self, evictions: &EvictionStats) {
        if self.geru_evict_len > 0 {
            evict_aligned_mapped_span(self.geru_evict_ptr, self.geru_evict_len, evictions);
        }
        if self.gguf_evict_len > 0 {
            evict_aligned_mapped_span(self.gguf_evict_ptr, self.gguf_evict_len, evictions);
        }
    }
}

#[derive(Clone, Copy)]
struct SlotPlan {
    generation: u64,
    order: u64,
    target_layer: usize,
}

impl Default for SlotPlan {
    fn default() -> Self {
        Self {
            generation: 0,
            order: 0,
            target_layer: usize::MAX,
        }
    }
}

/// Default async ring-buffer slot count (`S = 2` ping-pong, configurable via
/// `--stream-slots` / `GERU_STREAM_SLOTS`).
pub const DEFAULT_STREAM_SLOTS: usize = 2;
/// Maximum supported ring-buffer slots.
pub const MAX_STREAM_SLOTS: usize = 8;

struct PrefetchCtrl {
    stop: bool,
    wake_epoch: u64,
    next_order: u64,
    slots: [SlotPlan; MAX_STREAM_SLOTS],
}

#[repr(align(64))]
struct SlotRuntime {
    published_gen: AtomicU64,
    target_layer: AtomicUsize,
    /// `0` = eviction pending, `1` = eviction in progress, `2` = eviction finished.
    evict_state: AtomicU8,
    /// Set `true` once foreground pool workers take over finishing this slot's chunks.
    fg_active: AtomicBool,
    evict_layer: AtomicUsize,
    total_chunks: AtomicUsize,
    cursor: AtomicUsize,
    active_touchers: AtomicUsize,
}

impl Default for SlotRuntime {
    fn default() -> Self {
        Self {
            published_gen: AtomicU64::new(0),
            target_layer: AtomicUsize::new(usize::MAX),
            evict_state: AtomicU8::new(2),
            fg_active: AtomicBool::new(false),
            evict_layer: AtomicUsize::new(usize::MAX),
            total_chunks: AtomicUsize::new(0),
            cursor: AtomicUsize::new(0),
            active_touchers: AtomicUsize::new(0),
        }
    }
}

struct ActiveToucherGuard<'a>(&'a AtomicUsize);

impl<'a> ActiveToucherGuard<'a> {
    #[inline(always)]
    fn enter(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::SeqCst);
        Self(counter)
    }
}

impl Drop for ActiveToucherGuard<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct RingBufferShared {
    spans: Box<[LayerSpanSpec]>,
    evictions: Arc<EvictionStats>,
    /// Retains reference count on `.geru` backing for the lifetime of background threads.
    _requant_keepalive: Option<Arc<crate::requant::RequantCache>>,
    /// Non-zero while physical-core pool workers are executing foreground page touches,
    /// signaling background SMT threads to step aside and avoid kernel `WorkingSetMutex` contention.
    fg_busy: AtomicUsize,
    ctrl: Mutex<PrefetchCtrl>,
    cv: Condvar,
    slot_count: usize,
    slot_rt: Box<[SlotRuntime]>,
}

impl RingBufferShared {
    /// Ensures `slot_rt[slot_idx]`'s pending eviction for `expected_gen` is finished before
    /// any page of the new layer is touched, strictly preserving the `<= layers` working-set cap.
    #[inline]
    fn ensure_evicted(&self, slot_idx: usize, expected_gen: u64) -> bool {
        let rt = &self.slot_rt[slot_idx];
        if rt.published_gen.load(Ordering::Acquire) != expected_gen {
            return false;
        }
        if rt.evict_state.load(Ordering::Acquire) == 2 {
            return rt.published_gen.load(Ordering::Acquire) == expected_gen;
        }
        let _guard = ActiveToucherGuard::enter(&rt.active_touchers);
        if rt.published_gen.load(Ordering::SeqCst) != expected_gen {
            return false;
        }
        let st = rt.evict_state.load(Ordering::Acquire);
        if st == 2 {
            return true;
        }
        if st == 0
            && rt
                .evict_state
                .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            let ev_layer = rt.evict_layer.load(Ordering::Relaxed);
            if ev_layer < self.spans.len() {
                self.spans[ev_layer].evict(&self.evictions);
            }
            rt.evict_state.store(2, Ordering::Release);
            return true;
        }
        while rt.evict_state.load(Ordering::Acquire) != 2 {
            if rt.published_gen.load(Ordering::Acquire) != expected_gen {
                return false;
            }
            std::hint::spin_loop();
        }
        rt.published_gen.load(Ordering::Acquire) == expected_gen
    }

    /// Steals and faults `TOUCH_CHUNK_BYTES` chunks on `slot_idx` for `expected_gen`.
    /// Returns `true` if at least one chunk or eviction action was performed.
    fn drain_slot_bg(&self, slot_idx: usize, expected_gen: u64) -> bool {
        if !self.ensure_evicted(slot_idx, expected_gen) {
            return false;
        }
        let rt = &self.slot_rt[slot_idx];
        if rt.fg_active.load(Ordering::Acquire) || self.fg_busy.load(Ordering::Acquire) != 0 {
            return false;
        }
        if rt.cursor.load(Ordering::Acquire) >= rt.total_chunks.load(Ordering::Relaxed)
            && rt.published_gen.load(Ordering::Acquire) == expected_gen
        {
            return false;
        }
        let mut did_work = false;
        let _guard = ActiveToucherGuard::enter(&rt.active_touchers);
        if rt.published_gen.load(Ordering::SeqCst) == expected_gen
            && rt.evict_state.load(Ordering::Acquire) == 2
            && !rt.fg_active.load(Ordering::Acquire)
            && self.fg_busy.load(Ordering::Acquire) == 0
        {
            let layer_idx = rt.target_layer.load(Ordering::Relaxed);
            if let Some(&span) = self.spans.get(layer_idx) {
                let base = span.touch_ptr;
                let len = span.touch_len;
                let total = span.total_chunks;
                loop {
                    if rt.published_gen.load(Ordering::Relaxed) != expected_gen
                        || rt.fg_active.load(Ordering::Relaxed)
                        || self.fg_busy.load(Ordering::Relaxed) != 0
                    {
                        break;
                    }
                    let c = rt.cursor.fetch_add(1, Ordering::Relaxed);
                    if c >= total {
                        break;
                    }
                    touch_chunk_pages(base, len, c);
                    did_work = true;
                }
            }
        }
        did_work
    }

    /// Retargets `slot_idx` to `(evict_override_or_prev, target_layer)` if it is not already
    /// targeting `target_layer`. Returns `(generation, total_chunks)`.
    fn schedule_slot(
        &self,
        slot_idx: usize,
        explicit_evict: Option<usize>,
        target_layer: usize,
    ) -> (u64, usize) {
        let mut ctrl = self
            .ctrl
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if ctrl.slots[slot_idx].target_layer == target_layer
            && ctrl.slots[slot_idx].generation != 0
        {
            let g = ctrl.slots[slot_idx].generation;
            let total = self.slot_rt[slot_idx].total_chunks.load(Ordering::Relaxed);
            return (g, total);
        }

        let prev_target = ctrl.slots[slot_idx].target_layer;
        let rt = &self.slot_rt[slot_idx];

        // Invalidate old generation via Dekker SeqCst handshake and wait for any in-flight
        // touchers/evicters (~<=150 µs) before mutating slot atomics or evicting.
        if ctrl.slots[slot_idx].generation != 0 {
            rt.published_gen.store(0, Ordering::SeqCst);
            rt.target_layer.store(usize::MAX, Ordering::Release);
            let total_old = rt.total_chunks.load(Ordering::Relaxed);
            rt.cursor.store(total_old, Ordering::Release);
            while rt.active_touchers.load(Ordering::SeqCst) != 0 {
                std::hint::spin_loop();
            }
            // Complete any unexecuted eviction from the superseded generation so no layer leaks.
            let old_st = rt.evict_state.load(Ordering::Acquire);
            if old_st != 2 {
                if old_st == 0
                    && rt
                        .evict_state
                        .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                {
                    let old_ev = rt.evict_layer.load(Ordering::Relaxed);
                    if old_ev < self.spans.len() {
                        self.spans[old_ev].evict(&self.evictions);
                    }
                    rt.evict_state.store(2, Ordering::Release);
                } else {
                    while rt.evict_state.load(Ordering::Acquire) != 2 {
                        std::hint::spin_loop();
                    }
                }
            }
        }

        let evict_layer = match explicit_evict {
            Some(ev) => ev,
            None => {
                if prev_target != usize::MAX && prev_target != target_layer {
                    prev_target
                } else {
                    usize::MAX
                }
            }
        };

        let span = self.spans.get(target_layer).copied().unwrap_or_default();
        let new_gen = ctrl.slots[slot_idx].generation.wrapping_add(1).max(1);
        ctrl.next_order = ctrl.next_order.wrapping_add(1);
        let order = ctrl.next_order;

        rt.evict_layer.store(evict_layer, Ordering::Relaxed);
        rt.total_chunks.store(span.total_chunks, Ordering::Relaxed);
        rt.cursor.store(0, Ordering::Relaxed);
        rt.fg_active.store(false, Ordering::Relaxed);
        rt.evict_state.store(
            if evict_layer == usize::MAX { 2 } else { 0 },
            Ordering::Release,
        );
        rt.target_layer.store(target_layer, Ordering::Release);
        rt.published_gen.store(new_gen, Ordering::Release);

        ctrl.slots[slot_idx] = SlotPlan {
            generation: new_gen,
            order,
            target_layer,
        };
        ctrl.wake_epoch = ctrl.wake_epoch.wrapping_add(1);
        drop(ctrl);
        self.cv.notify_all();
        (new_gen, span.total_chunks)
    }
}

/// Pins a background prefetcher thread onto the odd SMT sibling logical processors
/// (`0xAAAA...`) when SMT is present and permitted by the process affinity mask, so
/// background kernel PTE walks never preempt the physical-core compute workers (`0x5555...`).
#[cfg(windows)]
fn pin_bg_prefetcher_to_smt_siblings() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThread, GetProcessAffinityMask, SetThreadAffinityMask,
    };
    // SAFETY: queries current process mask and restricts only this owned background thread
    // when at least 4 logical cores are allowed and odd sibling bits intersect `process_mask`.
    unsafe {
        let mut process_mask: usize = 0;
        let mut system_mask: usize = 0;
        if GetProcessAffinityMask(GetCurrentProcess(), &mut process_mask, &mut system_mask) != 0
            && process_mask.count_ones() >= 4
        {
            let odd_mask = process_mask & (0xAAAA_AAAA_AAAA_AAAAu64 as usize);
            if odd_mask != 0 && odd_mask != process_mask {
                let _ = SetThreadAffinityMask(GetCurrentThread(), odd_mask);
            }
        }
    }
}

enum LayerStreamingEngine {
    /// `layers >= num_layers`: all layers fit inside `layers`; fault once and keep resident.
    AllFit {
        spans: Box<[LayerSpanSpec]>,
        resident: Box<[AtomicBool]>,
        num_threads: usize,
    },
    /// `layers == 1` (`num_layers > 1`): strict 1-layer resident cap; evict-before-touch.
    SingleSlot {
        spans: Box<[LayerSpanSpec]>,
        current_layer: Mutex<usize>,
        num_threads: usize,
    },
    /// `2 <= layers < num_layers`: `(layers - slot_count)` permanently resident prefix layers plus
    /// `slot_count` async ring-buffered lookahead slots (`<= layers` resident layers at every instant).
    RingBuffered {
        pinned_count: usize,
        slot_count: usize,
        num_layers: usize,
        num_threads: usize,
        pinned_resident: Box<[AtomicBool]>,
        shared: Arc<RingBufferShared>,
        workers: Vec<std::thread::JoinHandle<()>>,
    },
}

impl LayerStreamingEngine {
    fn new(
        layers: usize,
        requested_slots: usize,
        spans: Vec<LayerSpanSpec>,
        num_threads: usize,
        evictions: Arc<EvictionStats>,
        requant_keepalive: Option<Arc<crate::requant::RequantCache>>,
    ) -> Option<Self> {
        let num_layers = spans.len();
        if layers == 0 || num_layers == 0 {
            return None;
        }
        if layers >= num_layers {
            let resident = (0..num_layers)
                .map(|_| AtomicBool::new(false))
                .collect::<Vec<_>>()
                .into_boxed_slice();
            return Some(Self::AllFit {
                spans: spans.into_boxed_slice(),
                resident,
                num_threads,
            });
        }
        if layers == 1 {
            return Some(Self::SingleSlot {
                spans: spans.into_boxed_slice(),
                current_layer: Mutex::new(usize::MAX),
                num_threads,
            });
        }

        let slot_count = requested_slots.clamp(2, MAX_STREAM_SLOTS).min(layers);
        let pinned_count = layers - slot_count;
        let pinned_resident = (0..pinned_count)
            .map(|_| AtomicBool::new(false))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let slot_rt = (0..slot_count)
            .map(|_| SlotRuntime::default())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let shared = Arc::new(RingBufferShared {
            spans: spans.into_boxed_slice(),
            evictions,
            _requant_keepalive: requant_keepalive,
            fg_busy: AtomicUsize::new(0),
            ctrl: Mutex::new(PrefetchCtrl {
                stop: false,
                wake_epoch: 0,
                next_order: 0,
                slots: [SlotPlan::default(); MAX_STREAM_SLOTS],
            }),
            cv: Condvar::new(),
            slot_count,
            slot_rt,
        });

        let n_bg = if crate::budget::stream_env_enabled() {
            2usize
        } else {
            0usize
        };
        let mut workers = Vec::with_capacity(n_bg);
        for idx in 0..n_bg {
            let st = Arc::clone(&shared);
            if let Ok(handle) = std::thread::Builder::new()
                .name(format!("geru-stream-bg-{}", idx))
                .spawn(move || {
                    #[cfg(windows)]
                    pin_bg_prefetcher_to_smt_siblings();

                    let mut seen_epoch = 0u64;
                    let n_slots = st.slot_count;
                    loop {
                        let mut tasks: [(usize, u64, u64); MAX_STREAM_SLOTS] =
                            [(0, 0, 0); MAX_STREAM_SLOTS];
                        {
                            let mut ctrl = st
                                .ctrl
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            loop {
                                if ctrl.stop {
                                    return;
                                }
                                let fg_paused = st.fg_busy.load(Ordering::Acquire) != 0;
                                let mut has_work = false;
                                for si in 0..n_slots {
                                    let p = ctrl.slots[si];
                                    tasks[si] = (si, p.generation, p.order);
                                    let gen = p.generation;
                                    if gen == 0 {
                                        continue;
                                    }
                                    let rt = &st.slot_rt[si];
                                    if rt.published_gen.load(Ordering::Acquire) != gen {
                                        continue;
                                    }
                                    if rt.evict_state.load(Ordering::Acquire) != 2 {
                                        has_work = true;
                                    } else if !fg_paused
                                        && !rt.fg_active.load(Ordering::Acquire)
                                        && rt.cursor.load(Ordering::Acquire)
                                            < rt.total_chunks.load(Ordering::Relaxed)
                                    {
                                        has_work = true;
                                    }
                                }
                                if has_work || ctrl.wake_epoch != seen_epoch {
                                    seen_epoch = ctrl.wake_epoch;
                                    // Earliest-deadline-first: service lower `order` slots first.
                                    tasks[..n_slots].sort_unstable_by_key(|&(_, _, order)| order);
                                    break;
                                }
                                ctrl = st
                                    .cv
                                    .wait(ctrl)
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                            }
                        }

                        // Execute pending evictions across all ring slots first so total resident
                        // layers never exceed `layers`, then drain chunks in deadline order.
                        for &(si, gen, _) in &tasks[..n_slots] {
                            if gen != 0 {
                                let _ = st.ensure_evicted(si, gen);
                            }
                        }
                        for &(si, gen, _) in &tasks[..n_slots] {
                            if gen != 0 {
                                let _ = st.drain_slot_bg(si, gen);
                            }
                        }
                    }
                })
            {
                workers.push(handle);
            }
        }

        Some(Self::RingBuffered {
            pinned_count,
            slot_count,
            num_layers,
            num_threads,
            pinned_resident,
            shared,
            workers,
        })
    }

    /// Brings `layer_idx` into hardware PTEs while enforcing the `<= layers` cap.
    /// Returns `(pool_cycles, recycle_on_drop)`.
    fn acquire_layer(&self, layer_idx: usize, evictions: &EvictionStats) -> (u64, bool) {
        match self {
            Self::AllFit {
                spans,
                resident,
                num_threads,
            } => {
                if layer_idx < spans.len() && !resident[layer_idx].load(Ordering::Acquire) {
                    let sp = spans[layer_idx];
                    let cyc = parallel_touch_span(sp.touch_ptr, sp.touch_len, *num_threads);
                    resident[layer_idx].store(true, Ordering::Release);
                    return (cyc, false);
                }
                (0, false)
            }
            Self::SingleSlot {
                spans,
                current_layer,
                num_threads,
            } => {
                if layer_idx >= spans.len() {
                    return (0, false);
                }
                let mut cur = current_layer
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if *cur == layer_idx {
                    return (0, false);
                }
                if *cur < spans.len() {
                    spans[*cur].evict(evictions);
                }
                let sp = spans[layer_idx];
                let cyc = parallel_touch_span(sp.touch_ptr, sp.touch_len, *num_threads);
                *cur = layer_idx;
                (cyc, false)
            }
            Self::RingBuffered {
                pinned_count,
                slot_count,
                num_layers,
                num_threads,
                pinned_resident,
                shared,
                ..
            } => {
                if layer_idx >= *num_layers {
                    return (0, false);
                }

                if layer_idx < *pinned_count {
                    // Kick off async background staging of all ring-buffer slots
                    // (`pinned_count .. pinned_count + slot_count`) as soon as layer 0 begins.
                    if layer_idx == 0 {
                        for s in 0..*slot_count {
                            let target = *pinned_count + s;
                            if target < *num_layers
                                && shared.slot_rt[s].target_layer.load(Ordering::Acquire) != target
                            {
                                let _ = shared.schedule_slot(s, None, target);
                            }
                        }
                    }
                    if !pinned_resident[layer_idx].load(Ordering::Acquire) {
                        let sp = shared.spans[layer_idx];
                        let cyc = parallel_touch_span(sp.touch_ptr, sp.touch_len, *num_threads);
                        pinned_resident[layer_idx].store(true, Ordering::Release);
                        return (cyc, false);
                    }
                    return (0, false);
                }

                let slot_idx = (layer_idx - *pinned_count) % *slot_count;
                let rt = &shared.slot_rt[slot_idx];
                let stage_zero_pinned_cold_start = || {
                    if *pinned_count == 0 && layer_idx == 0 {
                        for s in 1..*slot_count {
                            if s < *num_layers
                                && shared.slot_rt[s].target_layer.load(Ordering::Acquire)
                                    == usize::MAX
                            {
                                let _ = shared.schedule_slot(s, None, s);
                            }
                        }
                    }
                };

                // Fast lock-free check when background lookahead already completed.
                let cur_gen = rt.published_gen.load(Ordering::Acquire);
                if cur_gen != 0
                    && rt.target_layer.load(Ordering::Acquire) == layer_idx
                    && rt.evict_state.load(Ordering::Acquire) == 2
                    && rt.cursor.load(Ordering::Acquire) >= rt.total_chunks.load(Ordering::Relaxed)
                    && rt.active_touchers.load(Ordering::Acquire) == 0
                {
                    stage_zero_pinned_cold_start();
                    return (0, true);
                }

                let (expected_gen, total_chunks) = shared.schedule_slot(slot_idx, None, layer_idx);
                stage_zero_pinned_cold_start();

                let _ = shared.ensure_evicted(slot_idx, expected_gen);

                let mut pool_cycles = 0u64;
                let mut claimed_fg = false;
                if rt.cursor.load(Ordering::Acquire) < total_chunks {
                    rt.fg_active.store(true, Ordering::Release);
                    shared.fg_busy.fetch_add(1, Ordering::AcqRel);
                    claimed_fg = true;

                    let span = shared.spans[layer_idx];
                    let base = span.touch_ptr;
                    let len = span.touch_len;
                    let total_chunks = span.total_chunks;
                    let remaining = total_chunks.saturating_sub(rt.cursor.load(Ordering::Relaxed));
                    let n_workers = (*num_threads).clamp(1, 16).min(remaining.max(1));
                    if n_workers <= 1 {
                        let _guard = ActiveToucherGuard::enter(&rt.active_touchers);
                        if rt.published_gen.load(Ordering::SeqCst) == expected_gen {
                            loop {
                                let c = rt.cursor.fetch_add(1, Ordering::Relaxed);
                                if c >= total_chunks {
                                    break;
                                }
                                touch_chunk_pages(base, len, c);
                            }
                        }
                    } else {
                        let prof = crate::telemetry::is_telemetry_enabled();
                        let t0 = if prof { crate::telemetry::rdtsc_start() } else { 0 };
                        let mut tasks: [Option<_>; 16] = [
                            None, None, None, None, None, None, None, None,
                            None, None, None, None, None, None, None, None,
                        ];
                        for slot in tasks.iter_mut().take(n_workers) {
                            *slot = Some(move || {
                                let _guard = ActiveToucherGuard::enter(&rt.active_touchers);
                                if rt.published_gen.load(Ordering::SeqCst) == expected_gen {
                                    loop {
                                        let c = rt.cursor.fetch_add(1, Ordering::Relaxed);
                                        if c >= total_chunks {
                                            break;
                                        }
                                        touch_chunk_pages(base, len, c);
                                    }
                                }
                            });
                        }
                        let _ = crate::kernels::global_thread_pool()
                            .execute_batch_scoped_slice(&mut tasks[..n_workers]);
                        if prof {
                            pool_cycles = crate::telemetry::rdtsc_end().saturating_sub(t0);
                        }
                    }
                }

                // Wait for any background thread finishing its final 32 KiB (~10 µs) chunk.
                while rt.active_touchers.load(Ordering::Acquire) != 0 {
                    std::hint::spin_loop();
                }

                if claimed_fg && shared.fg_busy.fetch_sub(1, Ordering::AcqRel) == 1 {
                    let has_bg_work = shared.slot_rt.iter().enumerate().any(|(i, ort)| {
                        i != slot_idx
                            && ort.published_gen.load(Ordering::Acquire) != 0
                            && (ort.evict_state.load(Ordering::Acquire) != 2
                                || (!ort.fg_active.load(Ordering::Acquire)
                                    && ort.cursor.load(Ordering::Acquire)
                                        < ort.total_chunks.load(Ordering::Relaxed)))
                    });
                    if has_bg_work {
                        let mut ctrl = shared
                            .ctrl
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        ctrl.wake_epoch = ctrl.wake_epoch.wrapping_add(1);
                        drop(ctrl);
                        shared.cv.notify_all();
                    }
                }

                (pool_cycles, true)
            }
        }
    }

    /// Recycles `layer_idx`'s ring slot immediately upon `LayerWeightGuard` drop so
    /// eviction of `layer_idx` and prefetch of `layer_idx + slot_count` (or wrap-around `pinned_count + slot`)
    /// overlap with the next layer's compute.
    #[inline]
    fn on_guard_drop(&self, layer_idx: usize) {
        if let Self::RingBuffered {
            pinned_count,
            slot_count,
            num_layers,
            shared,
            ..
        } = self
        {
            if layer_idx >= *pinned_count && layer_idx < *num_layers {
                let slot_idx = (layer_idx - *pinned_count) % *slot_count;
                if shared.slot_rt[slot_idx].target_layer.load(Ordering::Acquire) == layer_idx {
                    let next_layer = if layer_idx + *slot_count < *num_layers {
                        layer_idx + *slot_count
                    } else {
                        *pinned_count + slot_idx
                    };
                    if next_layer < *num_layers && next_layer != layer_idx {
                        let _ = shared.schedule_slot(slot_idx, Some(layer_idx), next_layer);
                    }
                }
            }
        }
    }

    /// Stops background threads synchronously and evicts all resident layer spans.
    fn shutdown_and_evict(&mut self, evictions: &EvictionStats) {
        match self {
            Self::AllFit {
                spans, resident, ..
            } => {
                for (i, res) in resident.iter().enumerate() {
                    if res.swap(false, Ordering::AcqRel) {
                        spans[i].evict(evictions);
                    }
                }
            }
            Self::SingleSlot {
                spans,
                current_layer,
                ..
            } => {
                let mut cur = current_layer
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if *cur < spans.len() {
                    spans[*cur].evict(evictions);
                    *cur = usize::MAX;
                }
            }
            Self::RingBuffered {
                pinned_resident,
                shared,
                workers,
                ..
            } => {
                {
                    let mut ctrl = shared
                        .ctrl
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    ctrl.stop = true;
                    ctrl.wake_epoch = ctrl.wake_epoch.wrapping_add(1);
                }
                shared.cv.notify_all();
                for handle in workers.drain(..) {
                    let _ = handle.join();
                }
                for (i, res) in pinned_resident.iter().enumerate() {
                    if res.swap(false, Ordering::AcqRel) {
                        shared.spans[i].evict(evictions);
                    }
                }
                for rt in shared.slot_rt.iter() {
                    let ev = rt.evict_layer.swap(usize::MAX, Ordering::AcqRel);
                    if rt.evict_state.swap(2, Ordering::AcqRel) != 2 && ev < shared.spans.len() {
                        shared.spans[ev].evict(evictions);
                    }
                    let tgt = rt.target_layer.swap(usize::MAX, Ordering::AcqRel);
                    if tgt < shared.spans.len() {
                        shared.spans[tgt].evict(evictions);
                    }
                }
            }
        }
    }
}

/// OS-kernel eviction statistics counters. All values in bytes (counts in pages).
#[derive(Debug, Default)]
pub struct EvictionStats {
    /// Number of `evict_range` calls.
    pub evict_calls: AtomicU64,
    /// Bytes actually discarded via `DiscardVirtualMemory` (private/pagefile-backed pages only).
    pub discard_success_bytes: AtomicU64,
    /// Bytes for which `DiscardVirtualMemory` failed (e.g. file mappings: ERROR_INVALID_PARAMETER).
    pub discard_fail_bytes: AtomicU64,
    /// Bytes released from the working set via `VirtualUnlock` on ranges previously
    /// registered as locked by `prefetch_range`.
    pub unlock_success_bytes: AtomicU64,
    /// Bytes for which `VirtualUnlock` returned `ERROR_NOT_LOCKED` because the pages were
    /// never registered for locking (Windows has no per-range trim for such mapped pages).
    pub unlock_not_locked_bytes: AtomicU64,
    /// Bytes successfully `VirtualLock`-ed and registered for later unlock-based eviction.
    pub prefetch_lock_success_bytes: AtomicU64,
    /// Bytes for which `VirtualLock` failed (e.g. working set quota) inside `prefetch_range`;
    /// such ranges degrade to best-effort and cannot be unlock-evicted later.
    pub prefetch_lock_fail_bytes: AtomicU64,
    /// Bytes skipped because the range was already registered as locked.
    pub prefetch_lock_skipped_bytes: AtomicU64,
}

impl EvictionStats {
    /// Reads a consistent snapshot of all counters.
    pub fn snapshot(&self) -> EvictionStatsSnapshot {
        EvictionStatsSnapshot {
            evict_calls: self.evict_calls.load(Ordering::Relaxed),
            discard_success_bytes: self.discard_success_bytes.load(Ordering::Relaxed),
            discard_fail_bytes: self.discard_fail_bytes.load(Ordering::Relaxed),
            unlock_success_bytes: self.unlock_success_bytes.load(Ordering::Relaxed),
            unlock_not_locked_bytes: self.unlock_not_locked_bytes.load(Ordering::Relaxed),
            prefetch_lock_success_bytes: self.prefetch_lock_success_bytes.load(Ordering::Relaxed),
            prefetch_lock_fail_bytes: self.prefetch_lock_fail_bytes.load(Ordering::Relaxed),
            prefetch_lock_skipped_bytes: self.prefetch_lock_skipped_bytes.load(Ordering::Relaxed),
        }
    }
}

/// Point-in-time copy of [`EvictionStats`].
#[derive(Debug, Clone, Copy, Default)]
pub struct EvictionStatsSnapshot {
    pub evict_calls: u64,
    pub discard_success_bytes: u64,
    pub discard_fail_bytes: u64,
    pub unlock_success_bytes: u64,
    pub unlock_not_locked_bytes: u64,
    pub prefetch_lock_success_bytes: u64,
    pub prefetch_lock_fail_bytes: u64,
    pub prefetch_lock_skipped_bytes: u64,
}

/// Resident layer record in the engine's rolling layer cache.
#[derive(Debug)]
pub struct ResidentLayerEntry {
    pub layer_idx: usize,
    pub gguf_offset: usize,
    pub gguf_bytes: usize,
    /// `(base_ptr_addr, start_offset, byte_len)` inside the `.geru` backing.
    pub requant_span: Option<(usize, usize, usize)>,
    /// Monotonic `requant_generation` captured when this entry was inserted.
    pub requant_gen: u64,
    /// Packed `Rowq8PairWeights` tetrad panels for this layer, keyed by `(abs_file_offset, byte_len, in_dim, out_dim)`.
    pub rowq8_tensors: std::collections::HashMap<
        (u64, u64, u64, u64),
        std::sync::Arc<crate::kernels::Rowq8PairWeights>,
    >,
    /// Lazily repacked `Blockq8PanelWeights` panels for bounded CPU streaming execution on GPU `.geru`,
    /// keyed by `(abs_file_offset, in_dim, out_dim, 0)`.
    pub blockq8_tensors: std::collections::HashMap<
        (u64, u64, u64, u64),
        std::sync::Arc<crate::kernels::Blockq8PanelWeights>,
    >,
}

/// Instance-scoped cache of `Rowq8PairWeights` tetrad panels and active layer spans.
/// When `layers == 0`, retains all layers for the lifetime of `GeruEngine`.
/// When `layers > 0`, retains at most `layers` layers in a rolling FIFO queue.
#[derive(Debug, Default)]
pub struct Rowq8LayerCache {
    pub entries: std::collections::VecDeque<ResidentLayerEntry>,
}

/// A memory-mapped GGUF or standalone `.geru` model file handle providing low-level virtual memory controls.
pub struct MemoryMappedModel {
    pub mmap: Arc<Mmap>,
    pub file_size: u64,
    /// OS-kernel eviction statistics.
    pub evictions: Arc<EvictionStats>,
    /// Internal resident layer cap (`0` = full in-RAM residency, `N > 0` = rolling `N`-layer cap).
    layers: std::sync::atomic::AtomicUsize,
    /// Configurable ring-buffer slot count (`S`, default [`DEFAULT_STREAM_SLOTS`]).
    stream_slots: std::sync::atomic::AtomicUsize,
    /// Instance-scoped `Rowq8PairWeights` panel cache and rolling layer residency queue.
    rowq8_cache: std::sync::Arc<Mutex<Rowq8LayerCache>>,
    /// Page-aligned ranges registered as `VirtualLock`-ed by `prefetch_range`. Only pages
    /// previously locked this way can be really released by `evict_range` via `VirtualUnlock`
    /// (Windows offers no user-mode per-range working-set trim for unlocked mapped-file pages).
    #[cfg(windows)]
    locked_ranges: Mutex<Vec<(usize, usize)>>,
    /// F16 requant auto-dispatch (F16 lane 2026-11-02): engine-owned cache of
    /// Q8_0-requantized F16 GEMM weight tensors, keyed by absolute file
    /// offset (None = the model keeps its parsed formats untouched).
    requant: Option<std::sync::Arc<crate::requant::RequantCache>>,
    requant_generation: std::sync::atomic::AtomicU64,
    #[cfg(windows)]
    locked_requant: Option<(usize, usize)>,
    #[cfg(windows)]
    ws_quota_raised: bool,
    /// Cached model layer layout + compute thread count for bounded `layers > 0` streaming.
    configured_layers: Option<(Vec<LayerLayoutMeta>, usize)>,
    /// Active `(layers - slot_count)` prefix-pinned + `slot_count`-slot async ring-buffered streaming engine (`layers > 0`).
    stream_engine: Option<LayerStreamingEngine>,
}

impl MemoryMappedModel {
    /// Maps the target model file into the process's 64-bit virtual address space in read-only mode.
    ///
    /// Note: `mmap` only reserves virtual address space; zero physical DRAM is allocated until
    /// specific pages are touched or prefetched.
    pub fn from_file(file: &File) -> std::io::Result<Self> {
        let file_size = file.metadata()?.len();
        // SAFETY: read-only mapping of an immutable file via memmap2; the offset/len used are file-bounds-checked (and aligned) by the caller before this call.
        let mmap = Arc::new(unsafe { MmapOptions::new().map(file)? });
        let initial_slots = crate::geru_env::stream_slots()
            .unwrap_or(DEFAULT_STREAM_SLOTS)
            .clamp(2, MAX_STREAM_SLOTS);
        Ok(Self {
            mmap,
            file_size,
            evictions: Arc::new(EvictionStats::default()),
            layers: std::sync::atomic::AtomicUsize::new(0),
            stream_slots: std::sync::atomic::AtomicUsize::new(initial_slots),
            rowq8_cache: std::sync::Arc::new(Mutex::new(Rowq8LayerCache::default())),
            #[cfg(windows)]
            locked_ranges: Mutex::new(Vec::new()),
            requant: None,
            requant_generation: std::sync::atomic::AtomicU64::new(0),
            #[cfg(windows)]
            locked_requant: None,
            #[cfg(windows)]
            ws_quota_raised: false,
            configured_layers: None,
            stream_engine: None,
        })
    }

    /// Returns a cloned `Arc<Mmap>` handle so standalone `.geru` views (`RequantCache`, panels, scales)
    /// share the exact same single OS mapping with zero duplicate file mappings.
    #[inline]
    pub fn mmap_arc(&self) -> Arc<Mmap> {
        Arc::clone(&self.mmap)
    }

    /// Returns the active layer residency limit (`0` = unbounded in-RAM, `N > 0` = rolling `N`-layer cap).
    #[inline]
    pub fn layers(&self) -> usize {
        self.layers.load(Ordering::Relaxed)
    }

    /// Returns the configured async ring-buffer slot count (`S`, default `2`).
    #[inline]
    pub fn stream_slots(&self) -> usize {
        self.stream_slots.load(Ordering::Relaxed)
    }

    #[cfg(windows)]
    fn unlock_requant_and_reset_quota(&mut self) {
        use windows_sys::Win32::System::Memory::VirtualUnlock;
        if self.ws_quota_raised {
            reset_working_set_quota();
            self.ws_quota_raised = false;
        }
        if let Some((addr, len)) = self.locked_requant.take() {
            // SAFETY: matching unlock for previous `VirtualLock` over engine-owned `.geru` mapping.
            unsafe {
                VirtualUnlock(addr as *const std::ffi::c_void, len);
            }
        }
    }

    #[cfg(windows)]
    fn lock_requant_when_unbounded(&mut self, num_threads: usize) {
        if let Some(payload) = self
            .requant
            .as_ref()
            .filter(|c| c.is_file_backed())
            .and_then(|c| c.lock_payload_span())
        {
            use windows_sys::Win32::System::Memory::VirtualLock;
            const PAGE: usize = 4096;
            let addr = payload.0 as usize;
            let start = addr & !(PAGE - 1);
            let end = (addr + payload.1 + (PAGE - 1)) & !(PAGE - 1);
            let len = end.saturating_sub(start);
            if len == 0 {
                return;
            }
            let ptr = start as *const std::ffi::c_void;
            Self::prefetch_raw_ptr_range(start as *const u8, len);

            // Raise the process working-set quota when free physical RAM comfortably covers
            // the `.geru` payload (+512 MiB OS headroom), then parallel pre-touch across pool
            // workers so `VirtualLock` pins warm PTEs in ~300 ms without `ERROR_WORKING_SET_QUOTA`
            // or post-benchmark Standby-List soft-fault jitter.
            let free_ram = crate::budget::probe_free_ram();
            if len > (1024 * 1024) && free_ram >= (len as u64).saturating_add(512 * 1024 * 1024) {
                if raise_working_set_quota_for_lock(len) {
                    self.ws_quota_raised = true;
                }
            }
            let touch_threads = num_threads.max(
                std::thread::available_parallelism()
                    .map(|n| (n.get() / 2).max(1))
                    .unwrap_or(4),
            );
            let _ = parallel_touch_span(start, len, touch_threads);

            // SAFETY: Win32 API against pages this process owns (mmap-backed); success checked,
            // with matching unlock + quota reset on `set_layers` / `Drop`.
            let ok = unsafe { VirtualLock(ptr, len) != 0 };
            if !ok {
                if self.ws_quota_raised {
                    reset_working_set_quota();
                    self.ws_quota_raised = false;
                }
                eprintln!(
                    "[GERU-F16] requant payload VirtualLock failed ({} MiB); falling back to OS-managed residency",
                    payload.1 / (1024 * 1024)
                );
            } else {
                self.locked_requant = Some((ptr as usize, len));
                eprintln!(
                    "[GERU-F16] requant payload VirtualLock engaged ({} MiB)",
                    payload.1 / (1024 * 1024)
                );
            }
        }
    }

    fn rebuild_stream_engine(&mut self) {
        if let Some(mut old_engine) = self.stream_engine.take() {
            old_engine.shutdown_and_evict(&self.evictions);
        }
        let layers = self.layers();
        if layers == 0 {
            return;
        }
        let Some((ref layouts, num_threads)) = self.configured_layers else {
            return;
        };
        const PAGE: usize = 4096;
        let mmap_base = self.mmap.as_ptr() as usize;
        let mmap_len = self.mmap.len();
        let requant_file_span = self
            .requant
            .as_ref()
            .filter(|c| c.is_file_backed())
            .and_then(|c| c.payload_span())
            .map(|(p, l)| (p as usize, l));

        let mut spans = Vec::with_capacity(layouts.len());
        for meta in layouts {
            let mut geru_min = usize::MAX;
            let mut geru_max = 0usize;
            let mut geru_matched = 0u8;
            if let (Some(cache), Some((base_addr, backing_len))) =
                (self.requant.as_ref(), requant_file_span)
            {
                for i in 0..(meta.gemm_count as usize) {
                    if let Some(sl) = cache.lookup(meta.gemm_offsets[i]) {
                        let rel_start = (sl.as_ptr() as usize).wrapping_sub(base_addr);
                        let rel_end = rel_start.saturating_add(sl.len());
                        if rel_end <= backing_len {
                            geru_min = geru_min.min(rel_start);
                            geru_max = geru_max.max(rel_end);
                            geru_matched += 1;
                        }
                    }
                }
            }

            let has_geru = geru_min < geru_max && requant_file_span.is_some();
            let all_gemms_in_geru = has_geru && geru_matched == meta.gemm_count;

            let (geru_evict_ptr, geru_evict_len) = if let (true, Some((base_addr, _))) =
                (has_geru, requant_file_span)
            {
                let ev_start = geru_min.div_ceil(PAGE) * PAGE;
                let ev_end = (geru_max / PAGE) * PAGE;
                let ev_len = ev_end.saturating_sub(ev_start);
                if ev_len > 0 {
                    (base_addr + ev_start, ev_len)
                } else {
                    (0, 0)
                }
            } else {
                (0, 0)
            };

            let (gguf_evict_ptr, gguf_evict_len) = if !all_gemms_in_geru && meta.gguf_bytes > 0 {
                let ev_start = meta.gguf_offset.div_ceil(PAGE) * PAGE;
                let end_off = meta.gguf_offset.saturating_add(meta.gguf_bytes).min(mmap_len);
                let ev_end = (end_off / PAGE) * PAGE;
                let ev_len = ev_end.saturating_sub(ev_start);
                if ev_len > 0 {
                    (mmap_base + ev_start, ev_len)
                } else {
                    (0, 0)
                }
            } else {
                (0, 0)
            };

            let (touch_ptr, touch_len) = if let (true, Some((base_addr, backing_len))) =
                (has_geru, requant_file_span)
            {
                let t_start = geru_min & !(PAGE - 1);
                let t_end = geru_max.min(backing_len);
                (base_addr + t_start, t_end.saturating_sub(t_start))
            } else if self.requant.is_none() && meta.gguf_bytes > 0 && meta.gguf_offset < mmap_len {
                let t_start = meta.gguf_offset & !(PAGE - 1);
                let t_end = meta.gguf_offset.saturating_add(meta.gguf_bytes).min(mmap_len);
                (mmap_base + t_start, t_end.saturating_sub(t_start))
            } else {
                (0, 0)
            };

            let total_chunks = if touch_len > 0 {
                touch_len.div_ceil(TOUCH_CHUNK_BYTES)
            } else {
                0
            };

            spans.push(LayerSpanSpec {
                touch_ptr,
                touch_len,
                total_chunks,
                geru_evict_ptr,
                geru_evict_len,
                gguf_evict_ptr,
                gguf_evict_len,
            });
        }

        self.stream_engine = LayerStreamingEngine::new(
            layers,
            self.stream_slots(),
            spans,
            num_threads,
            Arc::clone(&self.evictions),
            self.requant.clone(),
        );
    }

    /// Registers the parsed Transformer layer layout and active worker thread count so
    /// bounded `layers > 0` streaming can pin `(layers - slot_count)` prefix layers and
    /// asynchronously ring-buffer the remaining layers across `slot_count` lookahead slots.
    pub fn configure_layer_streaming(&mut self, layers: &[LayerBlock], num_threads: usize) {
        let mut metas = Vec::with_capacity(layers.len());
        for layer in layers {
            let slots = [
                layer.attn_q.as_ref(),
                layer.attn_k.as_ref(),
                layer.attn_v.as_ref(),
                layer.attn_output.as_ref(),
                layer.ffn_gate.as_ref(),
                layer.ffn_up.as_ref(),
                layer.ffn_down.as_ref(),
            ];
            let mut gemm_offsets = [0u64; 7];
            let mut gemm_count = 0u8;
            for desc in slots.into_iter().flatten() {
                gemm_offsets[gemm_count as usize] = desc.abs_file_offset;
                gemm_count += 1;
            }
            metas.push(LayerLayoutMeta {
                gguf_offset: layer.min_file_offset as usize,
                gguf_bytes: layer.total_bytes,
                gemm_offsets,
                gemm_count,
            });
        }
        self.configured_layers = Some((metas, num_threads.max(1)));
        self.rebuild_stream_engine();
    }

    /// Applies a solved [`crate::budget::CpuResidencyPlan`] to this mapping and configures
    /// the ring-buffered streaming engine when bounded residency is active.
    pub fn apply_cpu_residency_plan(
        &mut self,
        plan: &crate::budget::CpuResidencyPlan,
        layers: &[LayerBlock],
        num_threads: usize,
    ) {
        self.set_layers(plan.mmap_layer_cap());
        if !plan.is_full_resident {
            self.set_stream_slots(plan.stream_slots);
        }
        self.configure_layer_streaming(layers, num_threads);
    }

    /// Updates the active layer residency limit (`0` = all in RAM) and trims `rowq8_cache` if `layers > 0`.
    pub fn set_layers(&mut self, layers: usize) {
        if let Some(mut old_engine) = self.stream_engine.take() {
            old_engine.shutdown_and_evict(&self.evictions);
        }
        let prev_layers = self.layers.swap(layers, Ordering::Relaxed);
        if layers > 0 {
            #[cfg(windows)]
            self.unlock_requant_and_reset_quota();

            let evicted = {
                let mut cache = self
                    .rowq8_cache
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let mut out = Vec::new();
                while cache.entries.len() > layers {
                    if let Some(old) = cache.entries.pop_front() {
                        out.push(old);
                    }
                }
                out
            };
            for old in evicted {
                self.evict_layer_entry(&old);
                drop(old);
            }
            Self::trim_working_set();
            self.rebuild_stream_engine();
        } else if prev_layers > 0 {
            #[cfg(windows)]
            if self.locked_requant.is_none() {
                let nt = self.configured_layers.as_ref().map_or(4, |(_, t)| *t);
                self.lock_requant_when_unbounded(nt);
            }
            #[cfg(unix)]
            self.advise_requant_resident();
        }
    }

    /// Updates the ring-buffer lookahead slot count (`[2, MAX_STREAM_SLOTS]`) and rebuilds
    /// the streaming engine when bounded residency is active.
    pub fn set_stream_slots(&mut self, slots: usize) {
        let clamped = slots.clamp(2, MAX_STREAM_SLOTS);
        let prev = self.stream_slots.swap(clamped, Ordering::Relaxed);
        if prev != clamped && self.layers() > 0 {
            self.rebuild_stream_engine();
        }
    }

    /// Looks up a cached `Rowq8PairWeights` panel for `(layer_idx, key)`.
    pub fn rowq8_get(
        &self,
        layer_idx: usize,
        key: &(u64, u64, u64, u64),
    ) -> Option<std::sync::Arc<crate::kernels::Rowq8PairWeights>> {
        let cache = self
            .rowq8_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache
            .entries
            .iter()
            .find(|e| e.layer_idx == layer_idx)
            .and_then(|e| e.rowq8_tensors.get(key))
            .cloned()
    }

    /// Validates that `requant_span` (`(base_addr, offset, len)`) falls strictly within
    /// `self.requant`'s live file-backed mapping span `[map_base .. map_base + map_len)`.
    fn validate_requant_span(
        &self,
        requant_span: Option<(usize, usize, usize)>,
    ) -> Option<(usize, usize, usize)> {
        let (addr, off, len) = requant_span?;
        if len == 0 {
            return None;
        }
        let (base, cap) = self
            .requant
            .as_ref()
            .filter(|c| c.is_file_backed())
            .and_then(|c| c.payload_span())?;
        let base_addr = base as usize;
        let map_end = base_addr.checked_add(cap)?;
        let span_end = addr.checked_add(off)?.checked_add(len)?;
        if addr != base_addr || span_end > map_end {
            return None;
        }
        Some((addr, off, len))
    }

    /// Inserts a newly built `Rowq8PairWeights` panel for `(layer_idx, key)`, enforcing `layers` capacity.
    pub fn rowq8_insert(
        &self,
        layer_idx: usize,
        gguf_offset: usize,
        gguf_bytes: usize,
        requant_span: Option<(usize, usize, usize)>,
        key: (u64, u64, u64, u64),
        rq: std::sync::Arc<crate::kernels::Rowq8PairWeights>,
    ) {
        let requant_span = self.validate_requant_span(requant_span);
        let layers = self.layers();
        let mut evicted = Vec::new();
        {
            let mut cache = self
                .rowq8_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = cache.entries.iter_mut().find(|e| e.layer_idx == layer_idx) {
                entry.rowq8_tensors.insert(key, rq);
                return;
            }
            if layers > 0 {
                while cache.entries.len() >= layers {
                    if let Some(old) = cache.entries.pop_front() {
                        evicted.push(old);
                    }
                }
            }
            let mut rowq8_tensors = std::collections::HashMap::with_capacity(5);
            rowq8_tensors.insert(key, rq);
            let gen = self.requant_generation.load(Ordering::Acquire);
            cache.entries.push_back(ResidentLayerEntry {
                layer_idx,
                gguf_offset,
                gguf_bytes,
                requant_span,
                requant_gen: gen,
                rowq8_tensors,
                blockq8_tensors: std::collections::HashMap::new(),
            });
        }
        for old in evicted {
            self.evict_layer_entry(&old);
            drop(old);
        }
    }

    #[cfg(test)]
    pub(crate) fn rowq8_cache_entry_count(&self) -> usize {
        self.rowq8_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .len()
    }

    /// Looks up a cached `Blockq8PanelWeights` panel for `(layer_idx, key)`.
    pub fn blockq8_get(
        &self,
        layer_idx: usize,
        key: &(u64, u64, u64, u64),
    ) -> Option<std::sync::Arc<crate::kernels::Blockq8PanelWeights>> {
        let cache = self
            .rowq8_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache
            .entries
            .iter()
            .find(|e| e.layer_idx == layer_idx)
            .and_then(|e| e.blockq8_tensors.get(key))
            .cloned()
    }

    /// Inserts newly built `Blockq8PanelWeights` panel(s) for `(layer_idx, key)`, enforcing `layers` capacity.
    pub fn blockq8_insert(
        &self,
        layer_idx: usize,
        gguf_offset: usize,
        gguf_bytes: usize,
        requant_span: Option<(usize, usize, usize)>,
        panels: &[(
            (u64, u64, u64, u64),
            std::sync::Arc<crate::kernels::Blockq8PanelWeights>,
        )],
    ) {
        let requant_span = self.validate_requant_span(requant_span);
        let layers = self.layers();
        let mut evicted = Vec::new();
        {
            let mut cache = self
                .rowq8_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = cache.entries.iter_mut().find(|e| e.layer_idx == layer_idx) {
                for (k, bq) in panels {
                    entry.blockq8_tensors.insert(*k, std::sync::Arc::clone(bq));
                }
                return;
            }
            if layers > 0 {
                while cache.entries.len() >= layers {
                    if let Some(old) = cache.entries.pop_front() {
                        evicted.push(old);
                    }
                }
            }
            let mut blockq8_tensors = std::collections::HashMap::with_capacity(panels.len().max(2));
            for (k, bq) in panels {
                blockq8_tensors.insert(*k, std::sync::Arc::clone(bq));
            }
            let gen = self.requant_generation.load(Ordering::Acquire);
            cache.entries.push_back(ResidentLayerEntry {
                layer_idx,
                gguf_offset,
                gguf_bytes,
                requant_span,
                requant_gen: gen,
                rowq8_tensors: std::collections::HashMap::new(),
                blockq8_tensors,
            });
        }
        for old in evicted {
            self.evict_layer_entry(&old);
            drop(old);
        }
    }

    /// Evicts the `.geru` and `.gguf` pages associated with `entry`.
    fn evict_layer_entry(&self, entry: &ResidentLayerEntry) {
        if entry.requant_gen == self.requant_generation.load(Ordering::Acquire) {
            if let Some((base_addr, req_off, req_len)) = self.validate_requant_span(entry.requant_span) {
                self.evict_raw_ptr_range(base_addr as *const u8, req_off, req_len);
            }
        }
        self.evict_range(entry.gguf_offset, entry.gguf_bytes);
    }

    /// Trims interior mapped pages in `self.mmap[offset .. offset + length]` in a single OS call
    /// without per-4KB `DiscardVirtualMemory` syscall overhead.
    pub fn trim_mapped_file_span(&self, offset: usize, length: usize) {
        if offset >= self.mmap.len() || length == 0 {
            return;
        }
        const PAGE_SIZE: usize = 4096;
        let aligned_offset = offset.div_ceil(PAGE_SIZE) * PAGE_SIZE;
        let end_offset = offset.saturating_add(length).min(self.mmap.len());
        let aligned_end = (end_offset / PAGE_SIZE) * PAGE_SIZE;
        let aligned_len = aligned_end.saturating_sub(aligned_offset);
        if aligned_len == 0 {
            return;
        }
        evict_aligned_mapped_span(
            (self.mmap.as_ptr() as usize) + aligned_offset,
            aligned_len,
            &self.evictions,
        );
    }

    /// Evicts physical pages of an arbitrary mapped backing `[base_ptr + offset .. + length]`.
    fn evict_raw_ptr_range(&self, base_ptr: *const u8, offset: usize, length: usize) {
        if base_ptr.is_null() || length == 0 {
            return;
        }
        const PAGE_SIZE: usize = 4096;
        let aligned_offset = offset.div_ceil(PAGE_SIZE) * PAGE_SIZE;
        let end_offset = offset.saturating_add(length);
        let aligned_end = (end_offset / PAGE_SIZE) * PAGE_SIZE;
        let aligned_len = aligned_end.saturating_sub(aligned_offset);
        if aligned_len == 0 {
            return;
        }
        evict_aligned_mapped_span(
            (base_ptr as usize) + aligned_offset,
            aligned_len,
            &self.evictions,
        );
    }

    /// Issues a best-effort OS prefetch hint over `[ptr .. ptr + len)`.
    #[cfg(windows)]
    fn prefetch_raw_ptr_range(ptr: *const u8, len: usize) {
        if ptr.is_null() || len == 0 {
            return;
        }
        // SAFETY: Caller supplies a live readable address range `[ptr, ptr + len)` within process address space; prefetch is advisory.
        unsafe {
            use windows_sys::Win32::System::Memory::{
                PrefetchVirtualMemory, WIN32_MEMORY_RANGE_ENTRY,
            };
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let entry = WIN32_MEMORY_RANGE_ENTRY {
                VirtualAddress: ptr as *mut std::ffi::c_void,
                NumberOfBytes: len,
            };
            let _ = PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0);
        }
    }

    #[cfg(unix)]
    fn advise_requant_resident(&self) {
        if let Some(payload) = self.requant.as_ref().and_then(|c| c.lock_payload_span()) {
            const PAGE: usize = 4096;
            let addr = payload.0 as usize;
            let start = addr & !(PAGE - 1);
            let end = (addr + payload.1 + (PAGE - 1)) & !(PAGE - 1);
            let len = end.saturating_sub(start);
            if len > 0 {
                // SAFETY: page-aligned madvise over engine-owned RequantCache mapping (`full resident` only).
                unsafe {
                    #[cfg(target_os = "linux")]
                    {
                        let _ = libc::madvise(
                            start as *mut std::ffi::c_void,
                            len,
                            libc::MADV_HUGEPAGE,
                        );
                    }
                    libc::madvise(start as *mut std::ffi::c_void, len, libc::MADV_WILLNEED);
                }
            }
        }
    }

    /// Attaches the F16 requant auto-dispatch cache (`None` = the model keeps
    /// its parsed tensor formats everywhere; every default path unchanged).
    pub fn set_requant_cache(&mut self, cache: Option<std::sync::Arc<crate::requant::RequantCache>>) {
        if let Some(mut old_engine) = self.stream_engine.take() {
            old_engine.shutdown_and_evict(&self.evictions);
        }
        #[cfg(windows)]
        self.unlock_requant_and_reset_quota();

        // Drain and evict all cached layer spans BEFORE dropping/replacing `self.requant`,
        // so stale virtual addresses can never be passed to `madvise`/`VirtualUnlock` after unmap.
        let drained: Vec<ResidentLayerEntry> = {
            let mut guard = self
                .rowq8_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.entries.drain(..).collect()
        };
        for old in &drained {
            self.evict_layer_entry(old);
        }
        drop(drained);

        self.requant_generation.fetch_add(1, Ordering::AcqRel);
        self.requant = cache;
        let effective_layers = self.layers();
        if effective_layers == 0 {
            #[cfg(windows)]
            {
                let nt = self.configured_layers.as_ref().map_or(0, |(_, t)| *t);
                self.lock_requant_when_unbounded(nt);
            }
            #[cfg(unix)]
            self.advise_requant_resident();
        } else {
            eprintln!(
                "[GERU-F16] layer streaming preload active (cap={} layers, stream_slots={}); requant payload VirtualLock disengaged for minimum peak RAM",
                effective_layers,
                self.stream_slots()
            );
            self.rebuild_stream_engine();
        }
    }

    /// Returns the raw memory-mapped byte slice.
    #[inline]
    pub fn data(&self) -> &[u8] {
        &self.mmap[..]
    }

    /// Acquires an RAII weight guard for a Transformer layer block.
    ///
    /// Executes ring-buffered/single-slot page touch & eviction when bounded residency is active,
    /// and retains pages when full-resident (`layers == 0`).
    pub fn acquire_layer_guard<'a>(
        &'a self,
        layer: &LayerBlock,
        next_layer: Option<&LayerBlock>,
    ) -> Result<LayerWeightGuard<'a>, GeruError> {
        let layer_offset = layer.min_file_offset as usize;
        let layer_bytes = layer.total_bytes;
        let mmap_len = self.mmap.len();

        if layer_offset.saturating_add(layer_bytes) > mmap_len {
            return Err(GeruError::InvalidTensorBounds {
                name: format!("layer_{}", layer.layer_idx),
                offset: layer.min_file_offset,
                size: layer_bytes as u64,
                file_size: mmap_len as u64,
            });
        }

        let requant_engaged = self.requant.is_some();
        let layers = self.layers();
        let requant_span = self
            .requant
            .as_ref()
            .and_then(|c| c.layer_payload_span(layer))
            .map(|(p, o, l)| (p as usize, o, l));

        let mut prefetch_pool_cycles = 0u64;
        let mut recycle_stream_slot = false;

        if layers > 0 {
            if let Some(ref stream_eng) = self.stream_engine {
                let (cyc, recycle) = stream_eng.acquire_layer(layer.layer_idx, &self.evictions);
                prefetch_pool_cycles = cyc;
                recycle_stream_slot = recycle;
            } else {
                // Standalone `MemoryMappedModel` fallback when `configure_layer_streaming`
                // was not called: evict BEFORE touching to enforce `<= layers` residency,
                // and fault pages cooperatively without failing single-thread `VirtualLock`.
                let mut evicted: Vec<ResidentLayerEntry> = Vec::new();
                let mut entered_span: Option<(usize, usize, usize)> = None;
                {
                    let mut cache = self
                        .rowq8_cache
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if let Some(pos) = cache.entries.iter().position(|e| e.layer_idx == layer.layer_idx) {
                        if let Some(existing) = cache.entries.remove(pos) {
                            cache.entries.push_back(existing);
                        }
                    } else {
                        while cache.entries.len() >= layers {
                            if let Some(old) = cache.entries.pop_front() {
                                evicted.push(old);
                            }
                        }
                        entered_span = requant_span;
                        let gen = self.requant_generation.load(Ordering::Acquire);
                        cache.entries.push_back(ResidentLayerEntry {
                            layer_idx: layer.layer_idx,
                            gguf_offset: layer_offset,
                            gguf_bytes: layer_bytes,
                            requant_span,
                            requant_gen: gen,
                            rowq8_tensors: std::collections::HashMap::new(),
                            blockq8_tensors: std::collections::HashMap::new(),
                        });
                    }
                }
                for old in &evicted {
                    self.evict_layer_entry(old);
                }
                if let Some((base_ptr, rel_off, len)) = entered_span {
                    if len > 0 {
                        const PAGE_SIZE: usize = 4096;
                        let touch_start = rel_off & !(PAGE_SIZE - 1);
                        let touch_end = rel_off.saturating_add(len);
                        let touch_len = touch_end.saturating_sub(touch_start);
                        if touch_len > 0 {
                            prefetch_pool_cycles =
                                parallel_touch_span(base_ptr + touch_start, touch_len, 4);
                        }
                    }
                }
            }
        }
        if let Some(ref cache) = self.requant {
            if !cache.are_all_scales_validated() {
                cache.validate_layer_scales_once(layer)?;
            }
        }

        let is_pinned = layers == 0;

        // Asynchronously prefetch next layer when bounded without an active ring engine
        if let Some(next) = next_layer {
            if !requant_engaged && layers > 0 && self.stream_engine.is_none() {
                self.prefetch_range(next.min_file_offset as usize, next.total_bytes);
            }
        }

        let slice = &self.mmap[layer_offset..layer_offset + layer_bytes];

        Ok(LayerWeightGuard {
            layer_idx: layer.layer_idx,
            model: self,
            layer_offset,
            layer_bytes,
            requant_span,
            is_pinned,
            recycle_stream_slot,
            prefetch_pool_cycles,
            slice,
            requant: self.requant.as_ref().map(std::sync::Arc::as_ref),
        })
    }

    /// Safely retrieves a sub-slice corresponding to a global tensor (e.g. `token_embd.weight`).
    pub fn global_tensor_slice(&self, tensor: &TensorDesc) -> Result<&[u8], GeruError> {
        let abs_start = tensor.abs_file_offset as usize;
        let byte_len = tensor.byte_len as usize;
        let abs_end = abs_start.checked_add(byte_len).ok_or_else(|| {
            GeruError::InvalidTensorBounds {
                name: tensor.name.clone(),
                offset: tensor.abs_file_offset,
                size: tensor.byte_len,
                file_size: self.file_size,
            }
        })?;

        if abs_end > self.mmap.len() {
            return Err(GeruError::InvalidTensorBounds {
                name: tensor.name.clone(),
                offset: tensor.abs_file_offset,
                size: tensor.byte_len,
                file_size: self.file_size,
            });
        }

        Ok(&self.mmap[abs_start..abs_end])
    }

    /// Discards physical DRAM pages associated with a specific byte range, forcing the OS
    /// kernel to immediately reclaim physical frames and prevent working set growth.
    ///
    /// Note: `VirtualUnlock` on pages that were never locked always fails with
    /// `ERROR_NOT_LOCKED` (making eviction a no-op). This method therefore (1) tries
    /// `DiscardVirtualMemory` (works for private / pagefile-backed ranges), (2) releases
    /// ranges previously registered by `prefetch_range` with `VirtualLock` via a matching
    /// `VirtualUnlock`, and (3) records every failure in [`EvictionStats`] instead of
    /// swallowing it.
    pub fn evict_range(&self, offset: usize, length: usize) {
        if offset >= self.mmap.len() || length == 0 {
            return;
        }

        const PAGE_SIZE: usize = 4096;
        let aligned_offset = offset.div_ceil(PAGE_SIZE) * PAGE_SIZE;
        let end_offset = offset.saturating_add(length).min(self.mmap.len());
        let aligned_end = (end_offset / PAGE_SIZE) * PAGE_SIZE;
        let aligned_len = aligned_end.min(self.mmap.len()).saturating_sub(aligned_offset);

        if aligned_len == 0 {
            return;
        }

        self.evictions.evict_calls.fetch_add(1, Ordering::Relaxed);

        // SAFETY: slice access of the mmap backing store restricted to `aligned_offset..+len` verified against the file's byte length (and offset alignment for u32/u64 views).
        let ptr = unsafe { self.mmap.as_ptr().add(aligned_offset) as *mut std::ffi::c_void };

        #[cfg(windows)]
        // SAFETY: `ptr` points inside the live `self.mmap` mapping for `aligned_len` bytes; `locked_ranges` tracks previously `VirtualLock`ed sub-ranges.
        unsafe {
            use windows_sys::Win32::System::Memory::{DiscardVirtualMemory, VirtualUnlock};

            // 1) First choice: a true content discard. Windows rejects it on file mappings
            //    with ERROR_INVALID_PARAMETER; succeeded ranges are fully handled here.
            if DiscardVirtualMemory(ptr, aligned_len) == 0 {
                self.evictions.discard_success_bytes.fetch_add(aligned_len as u64, Ordering::Relaxed);
                return;
            }
            self.evictions.discard_fail_bytes.fetch_add(aligned_len as u64, Ordering::Relaxed);

            // 2) File mappings: release the pages this model previously locked (registered by
            //    `prefetch_range`), unlocking exactly the overlapping registered sub-ranges.
            let mut registered_bytes = 0usize;
            {
                let mut locked = self.locked_ranges.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let mut new_locked = Vec::with_capacity(locked.len());
                for &(lo, hi) in locked.iter() {
                    let overlap_lo = lo.max(aligned_offset);
                    let overlap_hi = hi.min(aligned_offset + aligned_len);
                    if overlap_lo < overlap_hi {
                        let u_ptr = self.mmap.as_ptr().add(overlap_lo) as *const std::ffi::c_void;
                        let u_len = overlap_hi - overlap_lo;
                        if VirtualUnlock(u_ptr, u_len) != 0 {
                            registered_bytes += u_len;
                            if lo < overlap_lo {
                                new_locked.push((lo, overlap_lo));
                            }
                            if hi > overlap_hi {
                                new_locked.push((overlap_hi, hi));
                            }
                        } else {
                            new_locked.push((lo, hi));
                        }
                    } else {
                        new_locked.push((lo, hi));
                    }
                }
                *locked = new_locked;
            }
            if registered_bytes > 0 {
                self.evictions.unlock_success_bytes.fetch_add(registered_bytes as u64, Ordering::Relaxed);
            }

            // 3) Best-effort remainder (accounted, not double-unlocked): pages that were
            //    never registered are accounted in unlock_not_locked_bytes.
            let remaining = aligned_len.saturating_sub(registered_bytes);
            if remaining > 0 {
                self.evictions.unlock_not_locked_bytes.fetch_add(remaining as u64, Ordering::Relaxed);
            }
        }

        #[cfg(unix)]
        // SAFETY: OS virtual-memory API against memory owned by this process (mmap backed); parameters file/page-aligned by the surrounding safe code.
        unsafe {
            libc::madvise(ptr, aligned_len, libc::MADV_DONTNEED);
            let _ = self.evictions.unlock_success_bytes.fetch_update(
                Ordering::Relaxed,
                Ordering::Relaxed,
                |v| Some(v.saturating_add(aligned_len as u64)),
            );
        }

        // Non-Windows/Unix platforms have no discard primitive here; nothing to report.
        #[cfg(not(any(windows, unix)))]
        {
            let _ = ptr;
        }
    }

    /// Snapshot of kernel eviction statistics for monitoring / deep-profile reports.
    pub fn eviction_stats(&self) -> EvictionStatsSnapshot {
        self.evictions.snapshot()
    }

    /// Trims the overall process working set when explicitly requested at major memory thresholds.
    pub fn trim_working_set() {
        #[cfg(windows)]
        // SAFETY: OS virtual-memory API against memory owned by this process (mmap backed); parameters file/page-aligned by the surrounding safe code.
        unsafe {
            use windows_sys::Win32::System::ProcessStatus::K32EmptyWorkingSet;
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            K32EmptyWorkingSet(GetCurrentProcess());
        }
    }

    /// Asynchronously requests the OS memory manager and NVMe storage controller to prefetch
    /// a layer block into physical DRAM via Direct Memory Access (DMA).
    pub fn prefetch_range(&self, offset: usize, length: usize) {
        if offset >= self.mmap.len() || length == 0 {
            return;
        }

        const PAGE_SIZE: usize = 4096;
        let aligned_offset = (offset / PAGE_SIZE) * PAGE_SIZE;
        let end_offset = offset.saturating_add(length).min(self.mmap.len());
        let aligned_end = end_offset.div_ceil(PAGE_SIZE) * PAGE_SIZE;
        let aligned_len = aligned_end.min(self.mmap.len()).saturating_sub(aligned_offset);

        if aligned_len == 0 {
            return;
        }

        // SAFETY: slice access of the mmap backing store restricted to `aligned_offset..+len` verified against the file's byte length (and offset alignment for u32/u64 views).
        let ptr = unsafe { self.mmap.as_ptr().add(aligned_offset) as *mut std::ffi::c_void };

        #[cfg(windows)]
        // SAFETY: `ptr` points inside the live `self.mmap` mapping for `aligned_len` bytes; `PrefetchVirtualMemory` and `VirtualLock` only advise/pin process pages.
        unsafe {
            use windows_sys::Win32::System::Memory::{PrefetchVirtualMemory, WIN32_MEMORY_RANGE_ENTRY};
            use windows_sys::Win32::System::Threading::GetCurrentProcess;

            let entry = WIN32_MEMORY_RANGE_ENTRY {
                VirtualAddress: ptr,
                NumberOfBytes: aligned_len,
            };

            let _ = PrefetchVirtualMemory(
                GetCurrentProcess(),
                1,
                &entry,
                0,
            );

            // Register + VirtualLock the prefetched range so that `evict_range`
            // can later release it from the working set with a real, per-range `VirtualUnlock`
            // (un-locked mapped-file pages cannot be trimmed with any user-mode API).
            // Lock failures (e.g. working-set quota) are measured, not fatal: those ranges
            // simply degrade back to best-effort behavior at eviction time.
            let allowed_bytes = self.register_locked_range(aligned_offset, aligned_len, ptr);
            match allowed_bytes {
                Some(len) => {
                    self.evictions.prefetch_lock_success_bytes.fetch_add(len as u64, Ordering::Relaxed);
                }
                None => {
                    self.evictions.prefetch_lock_fail_bytes.fetch_add(aligned_len as u64, Ordering::Relaxed);
                }
            }
        }

        #[cfg(unix)]
        // SAFETY: OS virtual-memory API against memory owned by this process (mmap backed); parameters file/page-aligned by the surrounding safe code.
        unsafe {
            libc::madvise(ptr, aligned_len, libc::MADV_WILLNEED);
        }
    }

    /// Registers a page-aligned range for later unlock-based eviction.
    /// `VirtualLock`s the range and records it in the registry unless it is already
    /// registered. Returns `Some(len)` on success, `None` on failure/skip.
    #[cfg(windows)]
    fn register_locked_range(
        &self,
        aligned_offset: usize,
        aligned_len: usize,
        ptr: *mut std::ffi::c_void,
    ) -> Option<usize> {
        use windows_sys::Win32::System::Memory::VirtualLock;

        let mut locked = self
            .locked_ranges
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let range_end = aligned_offset + aligned_len;
        // Already registered (fully): keep one lock/unlock pair per range.
        if locked.iter().any(|&(lo, hi)| lo <= aligned_offset && hi >= range_end) {
            self.evictions.prefetch_lock_skipped_bytes.fetch_add(aligned_len as u64, Ordering::Relaxed);
            return Some(aligned_len); // already resident & registered on a prior prefetch
        }
        // SAFETY: Win32 API against pages this process owns (mmap-backed or committed); success checked, leaving page unlock discipline to the matching unlock on cleanup.
        if unsafe { VirtualLock(ptr, aligned_len) } == 0 {
            return None;
        }
        locked.push((aligned_offset, range_end));
        Some(aligned_len)
    }
}

impl Drop for MemoryMappedModel {
    fn drop(&mut self) {
        if let Some(mut old_engine) = self.stream_engine.take() {
            old_engine.shutdown_and_evict(&self.evictions);
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Memory::VirtualUnlock;
            self.unlock_requant_and_reset_quota();

            if self.layers() > 0 {
                if let Ok(mut cache) = self.rowq8_cache.lock() {
                    let entries: Vec<ResidentLayerEntry> = cache.entries.drain(..).collect();
                    drop(cache);
                    for entry in &entries {
                        self.evict_layer_entry(entry);
                    }
                }
            }

            if let Ok(mut locked) = self.locked_ranges.lock() {
                for (lo, hi) in locked.drain(..) {
                    // SAFETY: `lo` was recorded from an in-bounds `aligned_offset` inside `self.mmap`.
                    let u_ptr = unsafe { self.mmap.as_ptr().add(lo) } as *const std::ffi::c_void;
                    let u_len = hi - lo;
                    // SAFETY: unlock previously locked prefetch ranges
                    unsafe {
                        VirtualUnlock(u_ptr, u_len);
                    }
                }
            }
        }
    }
}

/// Zero-copy RAII lifetime guard providing safe typed access to a single layer's weights.
pub struct LayerWeightGuard<'a> {
    pub layer_idx: usize,
    model: &'a MemoryMappedModel,
    layer_offset: usize,
    layer_bytes: usize,
    requant_span: Option<(usize, usize, usize)>,
    is_pinned: bool,
    recycle_stream_slot: bool,
    prefetch_pool_cycles: u64,
    slice: &'a [u8],
    /// F16 requant auto-dispatch cache (engine-owned, immutable entries).
    /// `Some` = requantized Q8_0 tensors are served from here, keyed by the
    /// tensor's absolute file offset; the raw F16 mmap pages are never read.
    requant: Option<&'a crate::requant::RequantCache>,
}

impl<'a> LayerWeightGuard<'a> {
    pub fn requant(&self) -> Option<&'a crate::requant::RequantCache> {
        self.requant
    }

    #[inline]
    pub fn model(&self) -> &'a MemoryMappedModel {
        self.model
    }

    #[inline]
    pub fn requant_span(&self) -> Option<(usize, usize, usize)> {
        self.requant_span
    }

    /// RDTSC cycles inside `acquire_layer_guard` already accounted by `global_thread_pool()`.
    #[inline]
    pub fn prefetch_pool_cycles(&self) -> u64 {
        self.prefetch_pool_cycles
    }
}

impl<'a> Deref for LayerWeightGuard<'a> {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.slice
    }
}

impl<'a> AsRef<[u8]> for LayerWeightGuard<'a> {
    fn as_ref(&self) -> &[u8] {
        self.slice
    }
}

impl<'a> Drop for LayerWeightGuard<'a> {
    fn drop(&mut self) {
        if self.recycle_stream_slot {
            if let Some(ref stream_eng) = self.model.stream_engine {
                stream_eng.on_guard_drop(self.layer_idx);
            }
        } else if self.model.stream_engine.is_none() && !self.is_pinned {
            self.model.evict_range(self.layer_offset, self.layer_bytes);
        }
    }
}

impl<'a> LayerWeightGuard<'a> {
    /// Extracts an exact slice reference for an individual tensor within this layer block.
    ///
    /// F16 requant auto-dispatch: when the requant cache has an entry for this
    /// tensor's absolute file offset, the returned slice is the requantized
    /// Q8_0 payload instead of the raw F16 bytes (bounds are still validated
    /// against the raw file layout first).
    pub fn tensor_slice<'b>(&'b self, tensor: &TensorDesc) -> Result<&'b [u8], GeruError> {
        let abs_start = tensor.abs_file_offset as usize;
        let byte_len = tensor.byte_len as usize;
        let abs_end = abs_start.checked_add(byte_len).ok_or_else(|| {
            GeruError::InvalidTensorBounds {
                name: tensor.name.clone(),
                offset: tensor.abs_file_offset,
                size: tensor.byte_len,
                file_size: self.model.file_size,
            }
        })?;

        let layer_start = self.layer_offset;
        let layer_end = self.layer_offset + self.layer_bytes;

        if abs_start < layer_start || abs_end > layer_end {
            return Err(GeruError::InvalidTensorBounds {
                name: tensor.name.clone(),
                offset: tensor.abs_file_offset,
                size: tensor.byte_len,
                file_size: self.model.file_size,
            });
        }

        let rel_start = abs_start - layer_start;
        let rel_end = abs_end - layer_start;
        if let Some(cache) = self.requant {
            if cache.contains_offset(tensor.abs_file_offset) {
                return cache.lookup(tensor.abs_file_offset).ok_or_else(|| {
                    GeruError::Custom(format!(
                        "Requant cache lookup failed for tensor {} at offset {:#x}",
                        tensor.name, tensor.abs_file_offset
                    ))
                });
            }
        }
        Ok(&self.slice[rel_start..rel_end])
    }

    pub fn layer_offset(&self) -> usize {
        self.layer_offset
    }

    pub fn layer_bytes(&self) -> usize {
        self.layer_bytes
    }

    pub fn is_pinned(&self) -> bool {
        self.is_pinned
    }

    pub fn file_size(&self) -> u64 {
        self.model.file_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static STREAM_ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn ring_buffer_honors_geru_stream_zero_for_sync_ablation() {
        let _guard = STREAM_ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = std::env::var_os("GERU_STREAM");

        // Allocate a read-only-for-test backing buffer covering 10 layers * 64 KiB.
        const LAYER_BYTES: usize = 64 * 1024;
        const NUM_LAYERS: usize = 10;
        let backing = vec![0x5Au8; LAYER_BYTES * NUM_LAYERS];
        let base_addr = backing.as_ptr() as usize;
        let spans: Vec<LayerSpanSpec> = (0..NUM_LAYERS)
            .map(|i| LayerSpanSpec {
                touch_ptr: base_addr + i * LAYER_BYTES,
                touch_len: LAYER_BYTES,
                total_chunks: LAYER_BYTES.div_ceil(TOUCH_CHUNK_BYTES),
                geru_evict_ptr: 0,
                geru_evict_len: 0,
                gguf_evict_ptr: 0,
                gguf_evict_len: 0,
            })
            .collect();

        // 1) GERU_STREAM=0 -> synchronous RingBuffered mode with 0 background threads.
        std::env::set_var("GERU_STREAM", "0");
        let ev_sync = Arc::new(EvictionStats::default());
        let mut sync_eng = LayerStreamingEngine::new(
            6,
            2,
            spans.clone(),
            2,
            Arc::clone(&ev_sync),
            None,
        )
        .expect("RingBuffered engine must initialize for layers=6, num_layers=10");

        match &sync_eng {
            LayerStreamingEngine::RingBuffered {
                pinned_count,
                slot_count,
                workers,
                ..
            } => {
                assert_eq!(*pinned_count, 4);
                assert_eq!(*slot_count, 2);
                assert!(
                    workers.is_empty(),
                    "GERU_STREAM=0 must spawn 0 background prefetch threads, got {}",
                    workers.len()
                );
            }
            _ => panic!("expected RingBuffered topology"),
        }

        for pass in 0..2 {
            for layer_idx in 0..NUM_LAYERS {
                let (_cyc, recycle) = sync_eng.acquire_layer(layer_idx, &ev_sync);
                assert_eq!(recycle, layer_idx >= 4, "pass={pass} layer={layer_idx}");
                if recycle {
                    sync_eng.on_guard_drop(layer_idx);
                }
            }
        }
        sync_eng.shutdown_and_evict(&ev_sync);

        // 2) GERU_STREAM=1 -> async RingBuffered mode with 2 background SMT prefetch threads.
        std::env::set_var("GERU_STREAM", "1");
        let ev_async = Arc::new(EvictionStats::default());
        let mut async_eng =
            LayerStreamingEngine::new(6, 2, spans, 2, Arc::clone(&ev_async), None)
                .expect("RingBuffered engine must initialize with async threads");

        match &async_eng {
            LayerStreamingEngine::RingBuffered { workers, .. } => {
                assert_eq!(
                    workers.len(),
                    2,
                    "GERU_STREAM=1 must spawn 2 background prefetch threads"
                );
            }
            _ => panic!("expected RingBuffered topology"),
        }
        async_eng.shutdown_and_evict(&ev_async);

        match prev {
            Some(v) => std::env::set_var("GERU_STREAM", v),
            None => std::env::remove_var("GERU_STREAM"),
        }
        drop(backing);
    }

    #[test]
    fn ring_buffer_concurrent_uneven_spans_and_evictions_stay_in_bounds() {
        assert!(
            std::mem::size_of::<SlotRuntime>() <= 64,
            "SlotRuntime must fit in a single 64-byte cache line, got {}",
            std::mem::size_of::<SlotRuntime>()
        );

        let _guard = STREAM_ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = std::env::var_os("GERU_STREAM");
        std::env::set_var("GERU_STREAM", "1");

        // Sharply uneven layer spans ending with a 4 KiB layer flush against the end
        // of the backing Vec so any torn (ptr, len) pair or OOB read faults immediately.
        const LAYER_SIZES: &[usize] = &[
            4 * 1024,
            256 * 1024,
            4 * 1024,
            192 * 1024,
            4 * 1024,
            128 * 1024,
            4 * 1024,
            256 * 1024,
            4 * 1024,
            4 * 1024,
        ];
        let total_bytes: usize = LAYER_SIZES.iter().sum();
        let backing = vec![0xA5u8; total_bytes];
        let base_addr = backing.as_ptr() as usize;

        let mut offset = 0usize;
        let spans: Vec<LayerSpanSpec> = LAYER_SIZES
            .iter()
            .map(|&sz| {
                let sp = LayerSpanSpec {
                    touch_ptr: base_addr + offset,
                    touch_len: sz,
                    total_chunks: sz.div_ceil(TOUCH_CHUNK_BYTES),
                    geru_evict_ptr: 0,
                    geru_evict_len: 0,
                    gguf_evict_ptr: 0,
                    gguf_evict_len: 0,
                };
                offset += sz;
                sp
            })
            .collect();
        assert_eq!(offset, total_bytes);

        let ev = Arc::new(EvictionStats::default());
        let mut eng = LayerStreamingEngine::new(
            4,
            2,
            spans,
            2,
            Arc::clone(&ev),
            None,
        )
        .expect("RingBuffered engine must initialize for uneven spans");

        std::thread::scope(|s| {
            for tid in 0..2usize {
                let eng_ref = &eng;
                let ev_ref = &ev;
                s.spawn(move || {
                    for pass in 0..25usize {
                        for step in 0..LAYER_SIZES.len() {
                            let layer_idx = if (tid + pass) % 2 == 0 {
                                step
                            } else {
                                LAYER_SIZES.len() - 1 - step
                            };
                            let (_cyc, recycle) = eng_ref.acquire_layer(layer_idx, ev_ref);
                            if recycle {
                                eng_ref.on_guard_drop(layer_idx);
                            }
                        }
                    }
                });
            }
        });

        if let LayerStreamingEngine::RingBuffered { shared, .. } = &eng {
            for (i, rt) in shared.slot_rt.iter().enumerate() {
                assert_eq!(
                    rt.active_touchers.load(Ordering::SeqCst),
                    0,
                    "slot {i} leaked active_touchers"
                );
            }
        } else {
            panic!("expected RingBuffered topology");
        }

        eng.shutdown_and_evict(&ev);

        match prev {
            Some(v) => std::env::set_var("GERU_STREAM", v),
            None => std::env::remove_var("GERU_STREAM"),
        }
        drop(backing);
    }
}
