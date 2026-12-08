// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Persistent low-jitter worker thread pool, core affinity, and disjoint output buffers.

use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicPtr;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::sync::Condvar;
use std::sync::Mutex;
use std::sync::OnceLock;
use crate::error::GeruError;

/// Disjoint memory output slice wrapper preventing aliasing with active &mut references.
#[derive(Clone, Copy)]
pub struct DisjointOutputBuffer {
    pub ptr: *mut f32,
    pub len: usize,
}

// SAFETY: `ptr` points to a caller-owned `f32` buffer of `len` elements partitioned into disjoint per-worker row ranges.
unsafe impl Send for DisjointOutputBuffer {}

// SAFETY: Concurrent access is restricted to disjoint row indices via `write`/`write_at`/`write_add`.
unsafe impl Sync for DisjointOutputBuffer {}

impl DisjointOutputBuffer {
    /// # Safety
    /// Caller must ensure `index < self.len` and that no concurrent writes alias this element.
    #[inline]
    pub unsafe fn write(&self, index: usize, val: f32) {
        // SAFETY: Caller guarantees `index < self.len` and exclusive element ownership.
        unsafe {
            debug_assert!(index < self.len);
            *self.ptr.add(index) = val;
        }
    }

    /// # Safety
    /// Caller must ensure `index < self.len` and that no concurrent writes alias this element.
    #[inline]
    pub unsafe fn write_at(&self, index: usize, val: f32) {
        // SAFETY: Caller guarantees `index < self.len` and exclusive element ownership.
        unsafe {
            debug_assert!(index < self.len);
            *self.ptr.add(index) = val;
        }
    }

    /// In-place residual accumulation epilogue (`+=`).
    ///
    /// # Safety
    /// Caller must ensure `index < self.len` and that this element is touched
    /// by exactly one thread during the whole GEMM phase (row-ownership
    /// invariant: work-stealing tile owns disjoint row ranges and each K
    /// reduction completes inside its own ukernel call, so no partial sums
    /// ever cross threads).
    #[inline]
    pub unsafe fn write_add(&self, index: usize, val: f32) {
        // SAFETY: Caller guarantees `index < self.len` and single-thread ownership of this element.
        unsafe {
            debug_assert!(index < self.len);
            *self.ptr.add(index) += val;
        }
    }

    /// # Safety
    /// Caller must ensure `offset <= self.len`.
    #[inline]
    pub unsafe fn get_ptr(&self, offset: usize) -> *mut f32 {
        // SAFETY: Caller guarantees `offset <= self.len` within the backing allocation.
        unsafe {
            self.ptr.add(offset)
        }
    }
}

// Persistent Thread Pool (Zero-Allocation Atomic Phase Spin-Barrier)

const SPIN_LIMIT: usize = 50_000;

const SHUTDOWN_FLAG: u64 = 1 << 63;

#[repr(align(64))]
pub struct CacheAligned<T>(pub T);

impl<T> std::ops::Deref for CacheAligned<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

// NOTE: worker affinity is managed with `GetProcessAffinityMask` /
// `SetThreadAffinityMask` only (both exported by `windows-sys`). Freshly spawned pool
// workers inherit the process affinity mask as their thread mask, so the process mask is
// the correct pre-pin "previous mask" to save and the exact mask to restore on shutdown.

#[cfg(target_os = "linux")]
mod worker_affinity {
    use std::cell::Cell;

    thread_local! {
        static SAVED_CPUSET: Cell<Option<libc::cpu_set_t>> = const { Cell::new(None) };
    }

    /// Pins the calling worker thread to the `core_bit`-th CPU inside its currently allowed cpuset.
    ///
    /// # Safety
    ///
    /// Must be called from a live worker thread; mutates OS thread scheduling affinity.
    pub(super) unsafe fn pin_worker_to_core(core_bit: usize) -> (usize, Option<usize>) {
        if core_bit >= libc::CPU_SETSIZE as usize {
            return (0, None);
        }
        // SAFETY: Linux `pthread_getaffinity_np`/`pthread_setaffinity_np` receive valid zeroed `cpu_set_t` buffers on the current thread.
        unsafe {
            let mut allowed: libc::cpu_set_t = std::mem::zeroed();
            if libc::pthread_getaffinity_np(
                libc::pthread_self(),
                std::mem::size_of::<libc::cpu_set_t>(),
                &mut allowed,
            ) != 0
            {
                return (0, None);
            }

            let mut allowed_cpus: Vec<usize> = Vec::with_capacity(64);
            for cpu in 0..(libc::CPU_SETSIZE as usize) {
                if libc::CPU_ISSET(cpu, &allowed) {
                    allowed_cpus.push(cpu);
                }
            }
            if allowed_cpus.len() <= 1 {
                return (0, None);
            }

            // Find the `core_bit`-th set CPU bit inside the allowed cpuset mask
            // (so `taskset` and container cpusets are respected!).
            let target_cpu = allowed_cpus[core_bit % allowed_cpus.len()];

            let mut cpuset: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut cpuset);
            libc::CPU_SET(target_cpu, &mut cpuset);
            let ret = libc::pthread_setaffinity_np(
                libc::pthread_self(),
                std::mem::size_of::<libc::cpu_set_t>(),
                &cpuset,
            );
            if ret == 0 {
                SAVED_CPUSET.with(|c| c.set(Some(allowed)));
                let applied_repr = 1usize.checked_shl(target_cpu as u32).unwrap_or(1);
                (1, Some(applied_repr))
            } else {
                (0, None)
            }
        }
    }

    /// Restores the calling thread's original Linux CPU affinity mask saved by `pin_worker_to_core`.
    ///
    /// # Safety
    ///
    /// Must be called on the same worker thread that saved `SAVED_CPUSET`.
    pub(super) unsafe fn restore(previous_mask: usize) {
        if previous_mask != 0 {
            if let Some(saved) = SAVED_CPUSET.with(|c| c.take()) {
                // SAFETY: `saved` is a valid `cpu_set_t` previously obtained from `pthread_getaffinity_np`.
                unsafe {
                    let _ = libc::pthread_setaffinity_np(
                        libc::pthread_self(),
                        std::mem::size_of::<libc::cpu_set_t>(),
                        &saved,
                    );
                }
            }
        }
    }
}

#[cfg(windows)]
// Worker-thread affinity management. Pinning is only applied when the requested
// core lies inside the thread's currently allowed affinity set (never overriding an outer
// process/parent pin restriction), and the previous mask is returned so the worker can
// restore it at shutdown (`ThreadPool::drop`).
mod worker_affinity {
    /// Returns `(previous_mask, applied_mask)` where `applied_mask` is the mask actually set
    /// (`None` when pinning was skipped because the thread is already restricted to the
    /// target core, or the target core is outside the allowed set).
    ///
    /// # Safety
    ///
    /// Must be called from a live Win32 worker thread; mutates thread affinity within `process_mask`.
    pub(super) unsafe fn pin_worker_to_core(core_bit: usize) -> (usize, Option<usize>) {
        // SAFETY: Queries process affinity mask and restricts `GetCurrentThread()` within allowed bits.
        unsafe {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask};

        let mut process_mask: usize = 0;
        let mut system_mask: usize = 0;
        if GetProcessAffinityMask(GetCurrentProcess(), &mut process_mask, &mut system_mask) == 0
            || process_mask == 0
        {
            return (0, None);
        }
        let Some(target) = 1usize.checked_shl(core_bit as u32) else {
            return (process_mask, None);
        };
        // Respect an outer affinity restriction (CPU group / job object / parent pin).
        if process_mask == target {
            return (process_mask, None); // already restricted to exactly the requested core
        }
        if target & process_mask == 0 {
            return (process_mask, None); // requested core not allowed for this thread
        }
        windows_sys::Win32::System::Threading::SetThreadAffinityMask(
            windows_sys::Win32::System::Threading::GetCurrentThread(),
            target,
        );
        (process_mask, Some(target))
    }}

    /// Restores the original affinity mask captured at pin time.
    ///
    /// # Safety
    ///
    /// `previous_mask` must be a non-zero affinity mask valid for `GetCurrentProcess()`.
    pub(super) unsafe fn restore(previous_mask: usize) {
        // SAFETY: `previous_mask` was returned by `GetProcessAffinityMask` on the same thread.
        unsafe {
        if previous_mask != 0 {
            windows_sys::Win32::System::Threading::SetThreadAffinityMask(
                windows_sys::Win32::System::Threading::GetCurrentThread(),
                previous_mask,
            );
        }
    }}
}

#[cfg(not(any(target_os = "linux", windows)))]
mod worker_affinity {
    /// No-op affinity pin on platforms without explicit worker affinity support.
    ///
    /// # Safety
    ///
    /// Matches the cross-platform `worker_affinity` signature; performs no unsafe operations.
    #[allow(dead_code)]
    pub(super) unsafe fn pin_worker_to_core(_core_bit: usize) -> (usize, Option<usize>) {
        (0, None)
    }

    /// No-op affinity restore on platforms without explicit worker affinity support.
    ///
    /// # Safety
    ///
    /// Matches the cross-platform `worker_affinity` signature; performs no unsafe operations.
    #[allow(dead_code)]
    pub(super) unsafe fn restore(_previous_mask: usize) {}
}

struct WorkerSlot {
    park_lock: Mutex<bool>,
    park_cvar: Condvar,
    is_parked: CacheAligned<AtomicBool>,
}

struct PoolShared {
    phase: CacheAligned<AtomicU64>,
    active_workers: CacheAligned<AtomicUsize>,
    workers_needed: CacheAligned<AtomicUsize>,
    task_count: AtomicUsize,
    claimed_idx: AtomicUsize,
    func: AtomicPtr<()>,
    ctx: AtomicPtr<()>,
    caller_lock: Mutex<bool>,
    caller_cvar: Condvar,
    worker_slots: Vec<WorkerSlot>,
    telemetry: Vec<crate::telemetry::WorkerThreadTelemetry>,
    /// First panic captured from any task executed inside `execute_batch_scoped`
    /// (caller or worker). Returned as an error at the synchronization point instead of
    /// silently handing the caller corrupted output buffers.
    panic_error: Mutex<Option<GeruError>>,
}

impl PoolShared {
    #[inline]
    fn advance_phase(&self, workers_needed: usize) -> u64 {
        let prev = self.phase.load(Ordering::Relaxed);
        let next_counter = ((prev >> 16) & 0x7FFF_FFFF_FFFF).wrapping_add(1);
        let new_phase = (next_counter << 16) | ((workers_needed as u64) & 0xFFFF);
        // SeqCst (`xchg` on x86-64) drains the caller's store buffer BEFORE checking
        // `worker_slots[w].is_parked`, eliminating Dekker store-load lost wakeups.
        self.phase.store(new_phase, Ordering::SeqCst);
        new_phase
    }

    #[inline]
    fn park_worker_until_phase_change(&self, worker_idx: usize, current_phase: u64) -> u64 {
        let slot = &self.worker_slots[worker_idx];
        let mut guard = slot
            .park_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SeqCst (`xchg` on x86-64) under `park_lock` drains the worker's store buffer
        // BEFORE re-reading `self.phase`, forming a total-order Dekker pair with
        // `advance_phase` + `wake_parked_workers`.
        slot.is_parked.store(true, Ordering::SeqCst);
        let mut observed = self.phase.load(Ordering::SeqCst);
        while observed == current_phase {
            guard = slot
                .park_cvar
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            observed = self.phase.load(Ordering::SeqCst);
        }
        slot.is_parked.store(false, Ordering::SeqCst);
        drop(guard);
        observed
    }

    #[inline]
    fn wake_parked_workers(&self, workers_needed: usize) {
        for w in 0..workers_needed {
            let slot = &self.worker_slots[w];
            if slot.is_parked.load(Ordering::SeqCst) {
                let _guard = slot
                    .park_lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                slot.park_cvar.notify_one();
            }
        }
    }

    #[inline]
    fn unpack_phase(phase_val: u64) -> (u64, usize) {
        let counter = (phase_val >> 16) & 0x7FFF_FFFF_FFFF;
        let needed = (phase_val & 0xFFFF) as usize;
        (counter, needed)
    }
}

/// Drops a caught panic payload inside `catch_unwind` so a panicking `Drop` impl never triggers a double-panic abort.
fn drop_panic_payload_safely(payload: Box<dyn std::any::Any + Send>) {
    let mut md = std::mem::ManuallyDrop::new(payload);
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: `md` is moved into this closure and dropped at most once; if dropping panics, `ManuallyDrop` skips a second drop.
        unsafe { std::mem::ManuallyDrop::drop(&mut md) };
    }));
}

/// Converts and stores a caught panic payload, then drops it without risking a double-panic.
fn handle_task_panic(
    slot: &Mutex<Option<GeruError>>,
    context: &str,
    payload: Box<dyn std::any::Any + Send>,
) {
    let err = geru_error_from_panic(context, &*payload);
    store_panic_error(slot, err);
    drop_panic_payload_safely(payload);
}

/// Converts a caught panic payload into a descriptive [`GeruError`].
fn geru_error_from_panic(context: &str, payload: &(dyn std::any::Any + Send)) -> GeruError {
    let message = if payload.downcast_ref::<&'static str>().is_some() {
        payload.downcast_ref::<&'static str>().unwrap().to_string()
    } else if payload.downcast_ref::<String>().is_some() {
        payload.downcast_ref::<String>().unwrap().clone()
    } else {
        "non-string panic payload".to_string()
    };
    GeruError::Custom(format!("ThreadPool {}: {}", context, message))
}

/// Stores a panic error into the pool slot (first panic wins) -- best effort.
fn store_panic_error(slot: &Mutex<Option<GeruError>>, err: GeruError) {
    let mut guard = slot.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.get_or_insert(err);
    drop(guard);
}

/// Reusable zero-allocation worker thread pool.
pub struct ThreadPool {
    size: usize,
    state: Arc<PoolShared>,
    dispatch_lock: Mutex<()>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl ThreadPool {
    #[inline]
    pub fn size(&self) -> usize {
        self.size
    }

    pub fn new(size: usize) -> Self {
        let size = size.clamp(1, 1024);
        let num_workers = size.saturating_sub(1);
        let mut worker_slots = Vec::with_capacity(num_workers);
        for _ in 0..num_workers {
            worker_slots.push(WorkerSlot {
                park_lock: Mutex::new(false),
                park_cvar: Condvar::new(),
                is_parked: CacheAligned(AtomicBool::new(false)),
            });
        }

        let mut telemetry = Vec::with_capacity(size);
        for _ in 0..size {
            telemetry.push(crate::telemetry::WorkerThreadTelemetry::default());
        }

        let shared = Arc::new(PoolShared {
            phase: CacheAligned(AtomicU64::new(0)),
            active_workers: CacheAligned(AtomicUsize::new(0)),
            workers_needed: CacheAligned(AtomicUsize::new(0)),
            task_count: AtomicUsize::new(0),
            claimed_idx: AtomicUsize::new(0),
            func: AtomicPtr::new(std::ptr::null_mut()),
            ctx: AtomicPtr::new(std::ptr::null_mut()),
            caller_lock: Mutex::new(false),
            caller_cvar: Condvar::new(),
            worker_slots,
            telemetry,
            panic_error: Mutex::new(None),
        });

        let mut workers = Vec::with_capacity(num_workers);
        #[cfg(any(windows, target_os = "linux"))]
        let logical_cores = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(8);
        #[cfg(any(windows, target_os = "linux"))]
        // SMT-aware worker -> logical-processor pin plan. For the
        // first (logical/2 - 1) workers this pins to distinct even LPs
        // (one worker per physical core: 2, 4, 6, 8, 10, 12, 14, with
        // LP0 left to the caller), so 1T/4T/8T batches run with zero
        // SMT resource contention across physical cores. Workers beyond
        // the physical core count (id >= logical/2) pin to the odd
        // sibling LPs (1, 3, 5, 7, 9, 11, 13, 15), covering all logical
        // processors cleanly when 16T is requested.
        let pin_lp = move |id: usize| -> usize {
            let half = logical_cores / 2;
            if logical_cores >= 4 && logical_cores % 2 == 0 {
                if id < half {
                    (id * 2) % logical_cores
                } else {
                    ((id - half) * 2 + 1) % logical_cores
                }
            } else {
                id % logical_cores
            }
        };

        for id in 1..size {
            let pool = Arc::clone(&shared);
            let worker_idx = id - 1;
            let handle = std::thread::Builder::new()
                .name(format!("geru-worker-{}", id))
                .spawn(move || {
                    #[cfg(any(windows, target_os = "linux"))]
                    // Pin pool-owned workers to distinct physical cores round-robin,
                    // capturing the allowed (process) affinity mask so shutdown (Drop) restores it.
                    // SAFETY: `pin_lp(id)` is a valid logical processor index and this runs once on this worker thread at startup.
                    let (original_mask, applied_mask) = unsafe { worker_affinity::pin_worker_to_core(pin_lp(id)) };

                    let mut current_phase = 0u64;
                    loop {
                        // 1. Low-latency spin-poll
                        let prof_spin = crate::telemetry::is_telemetry_enabled();
                        let bc_spin = crate::telemetry::is_breadcrumbs_enabled();
                        if bc_spin {
                            pool.telemetry[id].current_state.store(crate::telemetry::worker_state::SPINNING, Ordering::Relaxed);
                        }
                        let t_spin_start = if prof_spin { crate::telemetry::rdtsc_start() } else { 0 };
                        let mut new_phase = pool.phase.load(Ordering::Acquire);
                        if new_phase == current_phase {
                            for _ in 0..SPIN_LIMIT {
                                new_phase = pool.phase.load(Ordering::Acquire);
                                if new_phase != current_phase {
                                    break;
                                }
                                std::hint::spin_loop();
                            }
                        }
                        let t_spin_end = if prof_spin { crate::telemetry::rdtsc_end() } else { 0 };
                        if prof_spin {
                            pool.telemetry[id].spin_wait_cycles.fetch_add(t_spin_end.saturating_sub(t_spin_start), Ordering::Relaxed);
                        }

                        // 2. Park on this worker's PRIVATE Condvar if idle
                        if new_phase == current_phase {
                            let prof_park = crate::telemetry::is_telemetry_enabled();
                            if crate::telemetry::is_breadcrumbs_enabled() {
                                pool.telemetry[id].current_state.store(crate::telemetry::worker_state::PARKED, Ordering::Relaxed);
                            }
                            let t_park_start = if prof_park { crate::telemetry::rdtsc_start() } else { 0 };
                            new_phase = pool.park_worker_until_phase_change(worker_idx, current_phase);
                            let t_park_end = if prof_park { crate::telemetry::rdtsc_end() } else { 0 };
                            if prof_park {
                                pool.telemetry[id].park_wait_cycles.fetch_add(t_park_end.saturating_sub(t_park_start), Ordering::Relaxed);
                            }
                        }

                        if (new_phase & SHUTDOWN_FLAG) != 0 {
                            // Restore the worker's pre-pool affinity mask on shutdown.
                            #[cfg(any(windows, target_os = "linux"))]
                            // SAFETY: `original_mask` was captured for this OS thread at startup and is restored on shutdown.
                            unsafe { worker_affinity::restore(original_mask) };
                            let _ = applied_mask;
                            break;
                        }

                        current_phase = new_phase;
                        let (_, needed) = PoolShared::unpack_phase(current_phase);

                        // 3. Precision activation: if this worker is not needed, immediately sleep without spinning
                        if id > needed {
                            let prof_idle = crate::telemetry::is_telemetry_enabled();
                            if crate::telemetry::is_breadcrumbs_enabled() {
                                pool.telemetry[id].current_state.store(crate::telemetry::worker_state::PARKED, Ordering::Relaxed);
                            }
                            let t_park_start = if prof_idle { crate::telemetry::rdtsc_start() } else { 0 };
                            let _ = pool.park_worker_until_phase_change(worker_idx, current_phase);
                            let t_park_end = if prof_idle { crate::telemetry::rdtsc_end() } else { 0 };
                            if prof_idle {
                                pool.telemetry[id].park_wait_cycles.fetch_add(t_park_end.saturating_sub(t_park_start), Ordering::Relaxed);
                            }
                            continue;
                        }

                        // Re-check telemetry state AFTER waking for this active batch (fixes PROF-1)
                        let prof = crate::telemetry::is_telemetry_enabled();
                        let bc = crate::telemetry::is_breadcrumbs_enabled();
                        if prof {
                            pool.telemetry[id].batches_participated.fetch_add(1, Ordering::Relaxed);
                        }

                        struct WorkerActiveGuard<'a> {
                            pool: &'a PoolShared,
                            released: bool,
                        }
                        impl<'a> WorkerActiveGuard<'a> {
                            fn release(&mut self) {
                                if !self.released {
                                    self.released = true;
                                    // 5. Decrement active workers with AcqRel barrier
                                    let prev = self.pool.active_workers.fetch_sub(1, Ordering::AcqRel);
                                    if prev == 1 {
                                        let mut guard = self
                                            .pool
                                            .caller_lock
                                            .lock()
                                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                                        *guard = true;
                                        self.pool.caller_cvar.notify_all();
                                    }
                                }
                            }
                        }
                        impl<'a> Drop for WorkerActiveGuard<'a> {
                            fn drop(&mut self) {
                                self.release();
                            }
                        }
                        let mut active_guard = WorkerActiveGuard {
                            pool: &pool,
                            released: false,
                        };

                        // 4. Active worker: execute claimed tasks
                        let task_count = pool.task_count.load(Ordering::Acquire);
                        let func_ptr = pool.func.load(Ordering::Acquire);
                        let ctx_ptr = pool.ctx.load(Ordering::Acquire);

                        if !func_ptr.is_null() {
                            let trampoline: unsafe fn(*const (), usize) =
                                // SAFETY: `func_ptr` was stored from an `unsafe fn(*const (), usize)` in `dispatch()` before releasing the worker wave.
                                unsafe { std::mem::transmute(func_ptr as usize) };

                            loop {
                                let idx = pool.claimed_idx.fetch_add(1, Ordering::Relaxed);
                                if idx >= task_count {
                                    break;
                                }
                                if prof {
                                    pool.telemetry[id].tasks_claimed.fetch_add(1, Ordering::Relaxed);
                                }
                                if bc {
                                    pool.telemetry[id].record_task_claim(idx);
                                }
                                let t_comp_start = if prof { crate::telemetry::rdtsc_start() } else { 0 };
                                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    // SAFETY: `ctx_ptr` outlives this worker wave (guaranteed by `active_guard` / caller join) and task `idx < task_count` is uniquely claimed via atomic fetch_add.
                                    unsafe { trampoline(ctx_ptr, idx) }
                                }));
                                let t_comp_end = if prof { crate::telemetry::rdtsc_end() } else { 0 };
                                if prof {
                                    pool.telemetry[id].active_compute_cycles.fetch_add(t_comp_end.saturating_sub(t_comp_start), Ordering::Relaxed);
                                }
                                // Never silently discard a panicking task and keep
                                // returning Ok with corrupted output buffers -- record the panic
                                // (first wins) and stop claiming further tasks; the caller
                                // observes the error at the synchronization point.
                                if let Err(payload) = outcome {
                                    handle_task_panic(&pool.panic_error, "worker task panicked", payload);
                                    break;
                                }
                            }
                        }

                        if bc {
                            pool.telemetry[id].current_state.store(crate::telemetry::worker_state::BARRIER_WAIT, Ordering::Relaxed);
                        }

                        // Per-worker barrier skew. When a worker exits the
                        // task-claiming loop it usually still has to wait for straggler
                        // workers to finish the batch; that tail wait previously fell
                        // through to the next outer-loop iteration and was
                        // misclassified as spin/park wait (workers 1..N showed 0.00 ms
                        // barrier skew even when they all waited at the barrier).
                        // While profiling, measure the wait here and record it as this
                        // worker's barrier skew instead. There is no double counting
                        // with the thread-0 skew measurement in execute_batch_scoped:
                        // each thread measures only its own waiting clock.
                        let t_skew_0 = if prof { crate::telemetry::rdtsc_start() } else { 0 };

                        active_guard.release();

                        if prof {
                            // Spin until every active worker has left the claim loop
                            // for this batch. Bail out as soon as the phase advances
                            // (the next batch was dispatched, or the pool is shutting
                            // down) so a late dispatch can never deadlock this worker
                            // inside the skew wait.
                            loop {
                                if pool.active_workers.load(Ordering::Acquire) == 0 {
                                    break;
                                }
                                if pool.phase.load(Ordering::Acquire) != current_phase {
                                    break;
                                }
                                std::hint::spin_loop();
                            }
                            let skew = crate::telemetry::rdtsc_end().saturating_sub(t_skew_0);
                            pool.telemetry[id].barrier_skew_cycles.fetch_add(skew, Ordering::Relaxed);
                        }
                    }
                })
                .expect("Failed to spawn thread pool worker");
            workers.push(handle);
        }

        // NOTE: the thread that constructs the pool (typically the host caller
        // thread) is deliberately NOT pinned to any core. Pinning it to Core 0 permanently
        // hijacked host server threads; pool workers are pinned individually above.

        Self {
            size,
            state: shared,
            dispatch_lock: Mutex::new(()),
            workers,
        }
    }

    /// Zero-allocation scoped batch execution using atomic phase spin-barrier with targeted wakeups.
    ///
    /// Task panics are caught (`catch_unwind` kept for barrier integrity) and
    /// propagated as `Err(GeruError)` at the synchronization point -- this function never
    /// returns `Ok` after a task panicked (output buffers would be corrupted).
    pub fn execute_batch_scoped<'a, F>(&self, tasks: Vec<F>) -> Result<(), GeruError>
    where
        F: FnOnce() + Send + 'a,
    {
        if tasks.is_empty() {
            return Ok(());
        }
        let mut slots: Vec<Option<F>> = tasks.into_iter().map(Some).collect();
        self.execute_batch_scoped_slice(&mut slots)
    }

    /// Allocation-free variant of [`Self::execute_batch_scoped`] for hot call
    /// sites (avoids ~288 per-pass `Vec::with_capacity(num_threads)` heap
    /// allocations per forward pass).
    ///
    /// `tasks` holds `Some(task)` for every task to run. Each task is claimed
    /// exactly once (atomic index) via `Option::take`, so unclaimed tasks are
    /// dropped normally by the caller's backing storage -- no guard, no leak, no
    /// double drop, unlike the Vec-based path which must `set_len(0)`.
    pub fn execute_batch_scoped_slice<F>(&self, tasks: &mut [Option<F>]) -> Result<(), GeruError>
    where
        F: FnOnce() + Send,
    {
        if tasks.is_empty() {
            return Ok(());
        }
        if tasks.iter().any(Option::is_none) {
            return Err(GeruError::Custom(
                "ThreadPool::execute_batch_scoped_slice received None task slot".to_string(),
            ));
        }
        // Per-task timer/counter overhead is gated; one relaxed load per batch.
        let prof = crate::telemetry::is_telemetry_enabled();
        if tasks.len() == 1 || self.workers.is_empty() {
            if prof {
                self.state.telemetry[0].batches_participated.fetch_add(1, Ordering::Relaxed);
            }
            for slot in tasks {
                let task = slot.take().expect("slice task already consumed");
                if prof {
                    self.state.telemetry[0].tasks_claimed.fetch_add(1, Ordering::Relaxed);
                }
                let t_start = if prof { crate::telemetry::rdtsc_start() } else { 0 };
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(task));
                let t_end = if prof { crate::telemetry::rdtsc_end() } else { 0 };
                if prof {
                    self.state.telemetry[0].active_compute_cycles.fetch_add(t_end.saturating_sub(t_start), Ordering::Relaxed);
                }
                if let Err(payload) = outcome {
                    let err = geru_error_from_panic("task panicked (single-task path)", &*payload);
                    drop_panic_payload_safely(payload);
                    return Err(err);
                }
            }
            return Ok(());
        }

        let _dispatch_guard = {
            let t_dispatch_0 = if prof { crate::telemetry::rdtsc_start() } else { 0 };
            let guard = self
                .dispatch_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if prof {
                let waited = crate::telemetry::rdtsc_end().saturating_sub(t_dispatch_0);
                self.state.telemetry[0].park_wait_cycles.fetch_add(waited, Ordering::Relaxed);
            }
            guard
        };

        let num_tasks = tasks.len();
        let workers_needed = (num_tasks.saturating_sub(1)).min(self.workers.len());
        let tasks_ptr: *mut Option<F> = tasks.as_mut_ptr();

        // SAFETY: `tasks` is pre-validated to have `Some` in every slot `[0..num_tasks)`, and
        // `barrier_guard` ensures all workers finish (`active_workers == 0`) before `tasks`
        // can be dropped or re-borrowed, even if a closure or caller unwinds.
        unsafe fn trampoline<F: FnOnce()>(ctx: *const (), idx: usize) { unsafe {
            let slot = ctx as *mut Option<F>;
            let task = (*slot.add(idx)).take().expect("slice task already claimed");
            task();
        }}

        struct ScopedSliceBarrierGuard<'a> {
            state: &'a PoolShared,
            prof: bool,
            bc: bool,
            completed: bool,
        }
        impl<'a> ScopedSliceBarrierGuard<'a> {
            fn wait(&mut self) {
                if self.completed {
                    return;
                }
                self.completed = true;
                if self.bc {
                    self.state.telemetry[0]
                        .current_state
                        .store(crate::telemetry::worker_state::BARRIER_WAIT, Ordering::Relaxed);
                }
                let t_skew_start = if self.prof { crate::telemetry::rdtsc_start() } else { 0 };
                for _ in 0..SPIN_LIMIT {
                    if self.state.active_workers.load(Ordering::Acquire) == 0 {
                        break;
                    }
                    std::hint::spin_loop();
                }
                if self.state.active_workers.load(Ordering::Acquire) > 0 {
                    let mut guard = self
                        .state
                        .caller_lock
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    while self.state.active_workers.load(Ordering::Acquire) > 0 {
                        guard = self
                            .state
                            .caller_cvar
                            .wait(guard)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                }
                let t_skew_end = if self.prof { crate::telemetry::rdtsc_end() } else { 0 };
                if self.prof {
                    self.state.telemetry[0]
                        .barrier_skew_cycles
                        .fetch_add(t_skew_end.saturating_sub(t_skew_start), Ordering::Relaxed);
                }
                if self.bc {
                    self.state.telemetry[0]
                        .current_state
                        .store(crate::telemetry::worker_state::PARKED, Ordering::Relaxed);
                }
            }
        }
        impl<'a> Drop for ScopedSliceBarrierGuard<'a> {
            fn drop(&mut self) {
                self.wait();
            }
        }

        self.state.task_count.store(num_tasks, Ordering::Release);
        self.state.claimed_idx.store(1, Ordering::Release); // index 0 executed by caller
        self.state.ctx.store(tasks_ptr as *mut (), Ordering::Release);
        self.state.func.store((trampoline::<F> as unsafe fn(*const (), usize) as usize) as *mut (), Ordering::Release);
        self.state.workers_needed.store(workers_needed, Ordering::Release);
        self.state.active_workers.store(workers_needed, Ordering::Release);

        // Advance phase (`SeqCst`), arm the RAII barrier guard before waking workers,
        // and signal only workers that are actually parked (`SeqCst`).
        self.state.advance_phase(workers_needed);
        let bc = crate::telemetry::is_breadcrumbs_enabled();
        let mut barrier_guard = ScopedSliceBarrierGuard {
            state: &self.state,
            prof,
            bc,
            completed: false,
        };
        self.state.wake_parked_workers(workers_needed);

        if prof {
            self.state.telemetry[0].batches_participated.fetch_add(1, Ordering::Relaxed);
        }

        // Caller executes task 0 immediately via raw pointer (no whole-slice `&mut` re-borrow).
        if prof {
            self.state.telemetry[0].tasks_claimed.fetch_add(1, Ordering::Relaxed);
        }
        if bc {
            self.state.telemetry[0].record_task_claim(0);
        }
        let t_comp_start = if prof { crate::telemetry::rdtsc_start() } else { 0 };
        // SAFETY: slot 0 is owned exclusively by caller (`claimed_idx` starts at 1) and pre-validated `Some`.
        if let Some(main_task) = unsafe { (*tasks_ptr).take() } {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(main_task));
            let t_comp_end = if prof { crate::telemetry::rdtsc_end() } else { 0 };
            if prof {
                self.state.telemetry[0].active_compute_cycles.fetch_add(t_comp_end.saturating_sub(t_comp_start), Ordering::Relaxed);
            }
            if let Err(payload) = outcome {
                handle_task_panic(&self.state.panic_error, "caller main task panicked", payload);
            }
        }

        // Caller helps steal remaining tasks if available
        loop {
            let idx = self.state.claimed_idx.fetch_add(1, Ordering::Relaxed);
            if idx >= num_tasks {
                break;
            }
            if prof {
                self.state.telemetry[0].tasks_claimed.fetch_add(1, Ordering::Relaxed);
            }
            if bc {
                self.state.telemetry[0].record_task_claim(idx);
            }
            let t_steal_start = if prof { crate::telemetry::rdtsc_start() } else { 0 };
            // SAFETY: `idx < num_tasks` uniquely claimed via `claimed_idx.fetch_add(1)`.
            if let Some(task) = unsafe { (*tasks_ptr.add(idx)).take() } {
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(task));
                let t_steal_end = if prof { crate::telemetry::rdtsc_end() } else { 0 };
                if prof {
                    self.state.telemetry[0].active_compute_cycles.fetch_add(t_steal_end.saturating_sub(t_steal_start), Ordering::Relaxed);
                }
                if let Err(payload) = outcome {
                    handle_task_panic(&self.state.panic_error, "caller stolen task panicked", payload);
                }
            }
        }

        barrier_guard.wait();
        drop(barrier_guard);

        // Propagate the first recorded task panic as a real error.
        {
            let mut slot = self.state.panic_error.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(err) = slot.take() {
                return Err(err);
            }
        }
        Ok(())
    }

    pub fn reset_telemetry(&self) {
        for t in &self.state.telemetry {
            t.reset();
        }
    }

    /// `SCALING-ANAT` (temporary gated probe, `GERU_STAGE_ANAT=1`): per-worker
    /// active-compute-cycle snapshot for stage-level busy-vs-wait decomposition.
    /// Relaxed loads; only meaningful between pool barriers, where every worker
    /// has already left its claim loop before the caller returns.
    pub fn busy_cycles_snapshot(&self) -> Vec<u64> {
        self.state
            .telemetry
            .iter()
            .map(|t| t.active_compute_cycles.load(Ordering::Relaxed))
            .collect()
    }

    /// Attributes caller-side (thread 0) single-threaded stage cycles to
    /// `telemetry[0].active_compute_cycles`.
    ///
    /// Thread 0 executes several scalar stages of every transformer layer OUTSIDE
    /// `execute_batch_scoped` (input embedding gather, pre-attention RMSNorm, QKV
    /// bias adds, residual add + pre-FFN RMSNorm, post-FFN residual add, weight
    /// prefetch/evict, final pooling + output_norm). None of that work was visible
    /// to `WorkerThreadTelemetry`, corrupting `compute_ratio_pct`,
    /// `effective_threads` and `pool_efficiency_pct` in the deep profile. The
    /// engine accumulates those cycles during a profiled pass and flushes them
    /// here; parallel stage cycles are already recorded inside
    /// `execute_batch_scoped` and are NOT double-counted.
    pub fn record_caller_serial_cycles(&self, cycles: u64) {
        if cycles > 0 {
            self.state.telemetry[0]
                .active_compute_cycles
                .fetch_add(cycles, Ordering::Relaxed);
        }
    }

    pub fn get_telemetry_snapshot(&self, nominal_freq_ghz: f64) -> Vec<crate::telemetry::WorkerTelemetrySnapshot> {
        self.state
            .telemetry
            .iter()
            .enumerate()
            .map(|(id, t)| t.snapshot(id, nominal_freq_ghz))
            .collect()
    }

    pub fn generate_deep_profile_report(
        &self,
        nominal_freq_ghz: f64,
        tensor_audit: Option<crate::telemetry::TensorAuditReport>,
        disjoint_audit: Option<crate::telemetry::DisjointAuditResult>,
    ) -> crate::telemetry::DeepProfileReport {
        let snapshots = self.get_telemetry_snapshot(nominal_freq_ghz);
        let mut tot_compute = 0u64;
        let mut tot_spin = 0u64;
        let mut tot_park = 0u64;
        let mut tot_skew = 0u64;
        let mut tot_tasks = 0usize;
        let mut max_worker_cycles = 0u64;

        for s in &snapshots {
            // Only aggregate threads that actually participated in the
            // profiled pass. Pool workers beyond the per-batch `workers_needed` count
            // sleep through the entire pass and would otherwise contribute ~100%
            // park-wait time for the whole forward pass, artificially tanking
            // pool_efficiency_pct and inflating max_worker_cycles (corrupting
            // effective_threads). `batches_participated` is incremented per batch only
            // by woken, needed workers; thread 0 (the caller) always executes the pass.
            let participated = s.thread_id == 0 || s.batches_participated > 0;
            if !participated {
                continue;
            }
            tot_compute += s.active_compute_cycles;
            tot_spin += s.spin_wait_cycles;
            tot_park += s.park_wait_cycles;
            tot_skew += s.barrier_skew_cycles;
            tot_tasks += s.tasks_claimed;
            let worker_tot = s.active_compute_cycles + s.spin_wait_cycles + s.park_wait_cycles + s.barrier_skew_cycles;
            if worker_tot > max_worker_cycles {
                max_worker_cycles = worker_tot;
            }
        }

        let effective_threads = if max_worker_cycles > 0 {
            tot_compute as f64 / max_worker_cycles as f64
        } else {
            0.0
        };

        let total_all = tot_compute + tot_spin + tot_park + tot_skew;
        let pool_efficiency_pct = if total_all > 0 {
            (tot_compute as f64 / total_all as f64) * 100.0
        } else {
            0.0
        };

        let barrier_skew_pct = if total_all > 0 {
            (tot_skew as f64 / total_all as f64) * 100.0
        } else {
            0.0
        };

        crate::telemetry::DeepProfileReport {
            thread_snapshots: snapshots,
            nominal_freq_ghz,
            total_active_compute_cycles: tot_compute,
            total_spin_wait_cycles: tot_spin,
            total_park_wait_cycles: tot_park,
            total_barrier_skew_cycles: tot_skew,
            total_tasks: tot_tasks,
            effective_threads,
            pool_efficiency_pct,
            barrier_skew_pct,
            tensor_audit,
            disjoint_audit,
            // Filled in by GeruEngine::generate_deep_profile_report, which owns the
            // buffer registration.
            disjoint_overlap: None,
        }
    }

    /// Formats a lock-free deadlock / hang diagnostic snapshot across the pool barrier and
    /// every worker thread's private breadcrumb cacheline (`current_state`, `last_layer`,
    /// `last_stage`, `last_task_idx`, `is_parked`).
    ///
    /// Safe to call from an external watchdog thread even while workers are spinning or stuck.
    pub fn dump_watchdog_state(&self) -> String {
        let phase_raw = self.state.phase.load(Ordering::Relaxed);
        let (phase_counter, needed) = PoolShared::unpack_phase(phase_raw);
        let active_workers = self.state.active_workers.load(Ordering::Relaxed);
        let task_count = self.state.task_count.load(Ordering::Relaxed);
        let claimed_idx = self.state.claimed_idx.load(Ordering::Relaxed);
        let (cur_layer, _, cur_stage_name) = crate::telemetry::current_stage_breadcrumb();

        let mut out = String::new();
        out.push_str("==================== GERu SPIN-BARRIER DEADLOCK WATCHDOG DUMP ====================\n");
        out.push_str(&format!(
            "Engine Breadcrumb : layer = {} | stage = {}\n",
            cur_layer, cur_stage_name
        ));
        out.push_str(&format!(
            "Pool Barrier State: phase = {} | active_workers = {} / needed = {} | tasks claimed = {} / {}\n",
            phase_counter, active_workers, needed, claimed_idx, task_count
        ));
        out.push_str("----------------------------------------------------------------------------------\n");
        out.push_str("| TID | State        | SlotParked | LastLayer | LastStage                 | LastTask |\n");
        out.push_str("----------------------------------------------------------------------------------\n");
        for (tid, t) in self.state.telemetry.iter().enumerate() {
            let st = t.current_state.load(Ordering::Relaxed);
            let st_name = crate::telemetry::worker_state::name(st);
            let parked = if tid == 0 {
                false
            } else {
                self.state
                    .worker_slots
                    .get(tid - 1)
                    .map_or(false, |s| s.is_parked.load(Ordering::Relaxed))
            };
            let last_layer = t.last_layer_idx.load(Ordering::Relaxed);
            let last_stage = crate::telemetry::stage_ids::name(t.last_stage_id.load(Ordering::Relaxed));
            let last_task = t.last_task_idx.load(Ordering::Relaxed);
            out.push_str(&format!(
                "| {:>3} | {:<12} | {:<10} | {:>9} | {:<25} | {:>8} |\n",
                tid, st_name, parked, last_layer, last_stage, last_task
            ));
        }
        out.push_str("==================================================================================\n");
        out
    }
}

/// RAII Deadlock Watchdog that monitors a `ThreadPool` (or `global_thread_pool()`) from an
/// out-of-band sleeping OS thread (`0.00%` CPU while waiting on a `Condvar`).
///
/// While armed, worker breadcrumbs are enabled (`set_watchdog_enabled(true)`). If `Drop` is
/// not reached before `timeout`, the watchdog dumps the complete lock-free worker state table
/// and invokes the configured timeout handler.
pub struct DeadlockWatchdog {
    done: Arc<(Mutex<bool>, Condvar)>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl DeadlockWatchdog {
    /// Arms a deadlock watchdog against `global_thread_pool()` that prints the worker dump
    /// to `stderr` and exits with code `124` if `timeout` expires before this guard is dropped.
    pub fn arm_process_abort(timeout: std::time::Duration) -> Self {
        Self::arm_with_callback(timeout, |dump| {
            eprintln!("\n[GERU WATCHDOG] FATAL TIMEOUT EXCEEDED — DUMPING THREAD POOL STATE:\n{}", dump);
            std::process::exit(124);
        })
    }

    /// Arms a deadlock watchdog with a custom callback (used in integration tests to verify
    /// deadlock state dumps without terminating the test runner process).
    pub fn arm_with_callback<F>(timeout: std::time::Duration, on_timeout: F) -> Self
    where
        F: FnOnce(String) + Send + 'static,
    {
        crate::telemetry::set_watchdog_enabled(true);
        let done = Arc::new((Mutex::new(false), Condvar::new()));
        let done_bg = Arc::clone(&done);
        let handle = std::thread::Builder::new()
            .name("geru-watchdog".to_string())
            .spawn(move || {
                let (lock, cvar) = &*done_bg;
                let guard = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let (guard, wait_res) = cvar
                    .wait_timeout_while(guard, timeout, |finished| !*finished)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if !*guard && wait_res.timed_out() {
                    let dump = global_thread_pool().dump_watchdog_state();
                    drop(guard);
                    on_timeout(dump);
                }
            })
            .ok();
        Self { done, handle }
    }

    /// Arms a deadlock watchdog against a specific `ThreadPool` reference via `Arc` state
    /// isn't needed when testing `global_thread_pool()`, or callers can call
    /// `pool.dump_watchdog_state()` directly inside `on_timeout`.
    pub fn disarm(mut self) {
        self.shutdown_inner();
    }

    fn shutdown_inner(&mut self) {
        {
            let (lock, cvar) = &*self.done;
            let mut guard = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            *guard = true;
            cvar.notify_all();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        crate::telemetry::set_watchdog_enabled(false);
    }
}

impl Drop for DeadlockWatchdog {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.state.phase.fetch_or(SHUTDOWN_FLAG, Ordering::SeqCst);
        for slot in &self.state.worker_slots {
            let _guard = slot.park_lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            slot.park_cvar.notify_one();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

pub fn global_thread_pool() -> &'static ThreadPool {
    static POOL: OnceLock<ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let logical = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(4);
        // Previous `(logical / 2).max(4).min(8)` heuristics hard-capped the pool at 8
        // workers, so requests for more threads executed on at most 8 cores. Sizing the pool
        // to the LOGICAL core count instead was measured ~30% slower on
        // every parallel stage (qkv/gqa/attn_out/swiglu) at 4T/8T on an 8C/16T Zen 4:
        // (a) ThreadPool::new's pin stride is `logical >= size * 2 ? 2 : 1`, so a
        //     16-worker pool pins workers to SMT-sibling LPs (1,2,3,...) that share
        //     L1D/L2/vector execution with each other instead of distinct physical cores;
        // (b) surplus workers (id > workers_needed) re-visit the same even LPs that active
        //     workers are pinned to, so their per-batch condvar wakes land on
        //     compute-saturated cores.
        // The pool therefore defaults to sizing around the PHYSICAL core count (logical/2 when SMT is
        // present): `stride` selects distinct even LPs again, and the first m workers map
        // to the first m physical cores so workers unneeded by smaller batches idle on
        // cores that no active worker uses (a 16C/32T host gets 16 physical workers).
        //
        // For explicit 16T SMT dispatch, physical sizing alone was a hard ceiling --
        // `effective_worker_count` caps ANY request at `pool.size()`, so
        // a 16T request on an 8C/16T host ran on 8 workers and memory-latency-bound
        // regimes could not pull the SMT siblings' MSHRs / DRAM streams. The pool is
        // therefore raised monotonically: max(physical, min(logical, 16)). On 8C/16T
        // hosts that is 16 workers (2 per physical core); on hosts >= 16C physical
        // sizing is unchanged (min(logical,16) <= physical), and `ThreadPool::new`
        // pins the first physical-size workers to even LPs so <= physical batches
        // keep the exact physical-core mapping -- only sibling LPs (odd) are added
        // for larger explicit requests. Unnamed default callers of EngineConfig still
        // default to the physical core count (`engine.rs` EngineConfig::default).
        let physical = if logical >= 8 { logical / 2 } else { logical };
        ThreadPool::new(physical.max(logical.min(16)))
    })
}

impl ThreadPool {
    /// Returns the number of task chunks a dispatcher should create for a requested
    /// `num_threads`: never more task chunks than pool workers can execute
    /// concurrently, never fewer than one.
    pub fn effective_worker_count(&self, requested: usize) -> usize {
        requested.min(self.size()).max(1)
    }
}
