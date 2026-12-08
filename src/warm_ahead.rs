//! # Budget-Capped Warm-Ahead Reader (default-ON, `GERU_WARM_AHEAD=0` to disable)
//!
//! At engine open, ONE background thread sequentially reads the model file into the
//! OS page cache, in file order, chunked (~4-8 MB reads). This warms the storage
//! pipeline for the first inference calls: the memory-mapped reads performed by the
//! compute path hit the page cache instead of blocking on NVMe/HDD latency.
//!
//! Invariants (Lane 1 design contract):
//! - **Numerics-neutral forever**: the mechanism is strictly READ-ONLY. No
//!   `VirtualLock`, no `DiscardVirtualMemory`, no eviction, no policy changes,
//!   no pinned working-set growth. The mmap consumed by kernels reads identical
//!   bytes; this module only pre-populates the OS page cache those pages map to.
//! - **Byte-budget capped, never unbounded**: the reader stops after
//!   `budget_bytes` total reads (configured `max_ram_mb` under `BalancedCap`,
//!   or `min(total_model_bytes, DEFAULT_BUDGET_BYTES)` otherwise). This makes
//!   the default-on behavior safe for every future model/architecture
//!   (MoE, tied embeddings, towers) -- the cap is in bytes, not layer counts.
//! - **Fail-safe**: any read error (disk IO failure, quota) stops the reader
//!   immediately and permanently. The engine is never affected: warm-ahead
//!   failure is indistinguishable from a cold cache.
//! - **Pausable by design**: there is no pause/suspend state. When a compute
//!   thread page-faults ahead of the reader position, the kernel handles the
//!   fault normally; the reader just keeps reading forward.
//! - **Idempotent**: re-running the reader (multi open, re-open) is a pure
//!   page-cache re-read -- no state accumulates, second passes are no-ops at
//!   the OS level (pages already resident are re-read without affecting
//!   anything but very brief IO time).

use std::fs::File;
#[cfg(not(any(unix, windows)))]
use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

/// Default byte budget when no `max_ram_mb` is configured:
/// `min(total_model_bytes, 1.5 GiB)`. Chosen as a sensible saturation point for
/// the OS page cache on mainstream machines -- warm but never evicting the
/// process's own working set competitively on smaller RAM hosts.
pub const DEFAULT_BUDGET_BYTES: u64 = 1_500 * 1024 * 1024;

/// Sequential chunk size (4-8 MB band, midpoint). Single NVMe QD1 reads of this
/// size run near peak bandwidth while keeping buffer allocations off the
/// hot-alloc accounting of the engine.
pub const CHUNK_BYTES: u64 = 6 * 1024 * 1024;

/// Environment gate (`GERU_WARM_AHEAD`): `0` disables the reader entirely.
/// Default (unset / any other value) is ON.
pub fn env_gate_open() -> bool {
    crate::geru_env::flag_unset_means_on("GERU_WARM_AHEAD")
}

/// Resolves the warm-ahead byte budget for a model file of `model_bytes` under
/// an optional explicit Host RAM cap (`max_ram_mb`).
pub fn budget_for_ram_cap(model_bytes: u64, max_ram_mb: Option<u64>) -> u64 {
    match max_ram_mb {
        Some(mb) => mb.saturating_mul(1024 * 1024).min(model_bytes),
        None => model_bytes.min(DEFAULT_BUDGET_BYTES),
    }
}

/// Shared live state of a spawned warm-ahead reader (also the cancel channel).
#[derive(Debug, Default)]
struct WarmAheadState {
    /// Set to `true` to tell the reader to stop ASAP (between chunks and on
    /// short reads); permanent, never cleared.
    cancel: AtomicBool,
    /// Bytes actually read from disk so far (monotonic).
    bytes_read: AtomicU64,
}

impl WarmAheadState {
    fn is_canceled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
}

/// Handle to a running warm-ahead reader.
///
/// Dropping the handle cancels the reader and waits for it to finish/bail out --
/// cancellation latency is bounded by one ~6 MiB chunk read, so this is fast and
/// guarantees deterministic cleanup (no background IO racing engine teardown or
/// byte-exact leak audits).
pub struct WarmAheadHandle {
    state: Arc<WarmAheadState>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl WarmAheadHandle {
    /// Synchronous cancel: asks the reader to stop now (does not wait).
    pub fn cancel(&self) {
        self.state.cancel.store(true, Ordering::Relaxed);
    }

    /// Bytes successfully read so far (monotonic counter).
    pub fn bytes_read(&self) -> u64 {
        self.state.bytes_read.load(Ordering::Relaxed)
    }

    /// Whether the reader is still running (journaling only; the engine never
    /// depends on this value).
    pub fn is_finished(&self) -> bool {
        self.join.as_ref().map_or(true, std::thread::JoinHandle::is_finished)
    }

    /// Aborts the reader and waits for it to exit, returning the total bytes
    /// read so far. Cancellation latency is bounded by one ~6 MiB chunk read
    /// (cancel sits at the top of the chunk loop).
    pub fn join(mut self) -> u64 {
        self.state.cancel.store(true, Ordering::Relaxed);
        let state = std::mem::replace(&mut self.state, Arc::new(WarmAheadState::default()));
        let _ = self.join.take().map(std::thread::JoinHandle::join);
        state.bytes_read.load(Ordering::Relaxed)
    }

    /// Lets the pass run to its own completion (EOF / budget / error) and then
    /// joins it, returning the total bytes read. Does NOT cancel.
    pub fn wait_complete(self) -> u64 {
        let mut this = self;
        let state = Arc::clone(&this.state);
        let _ = this.join.take().map(std::thread::JoinHandle::join);
        state.bytes_read.load(Ordering::Relaxed)
    }
}

impl Drop for WarmAheadHandle {
    fn drop(&mut self) {
        // Deterministic teardown: cancel + join (bounded by one chunk read).
        self.state.cancel.store(true, Ordering::Relaxed);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

/// Spawns the single warm-ahead reader thread for this engine.
///
/// `file` is the engine's own model file handle (duplicated internally via
/// `try_clone`, so the engine's descriptor ownership is untouched). Returns
/// `None` when the env gate (`GERU_WARM_AHEAD=0`) disables the mechanism.
///
/// The reader never writes anywhere, never calls any kernel memory-control,
/// never changes policy, and dies silently-and-permanently on any read error.
pub fn spawn_warm_ahead(file: &File, model_bytes: u64, budget_bytes: u64) -> Option<WarmAheadHandle> {
    if !env_gate_open() {
        return None;
    }

    // Never plan to read more than the file itself.
    let budget = budget_bytes.min(model_bytes);
    if budget == 0 {
        return None;
    }

    let state = Arc::new(WarmAheadState::default());
    spawn_with_state(state, file, budget)
}

/// Internal: spawns the reader thread against a pre-built shared state
/// (deterministic construction point for cancel-before-start tests).
fn spawn_with_state(state: Arc<WarmAheadState>, file: &File, budget: u64) -> Option<WarmAheadHandle> {
    let reader_file = match file.try_clone() {
        Ok(f) => f,
        Err(_) => return None, // fail-safe: treat as cold cache forever
    };

    let thread_state = Arc::clone(&state);

    let join = std::thread::Builder::new()
        .name("geru-warm-ahead".into())
        .stack_size(256 * 1024)
        .spawn(move || {
            // Sequential, file-order chunked positional read straight into a reused buffer.
            // Uses pread/seek_read so OS cursor state is not shared/raced.
            let mut chunk_buf = vec![0u8; CHUNK_BYTES as usize];
            let mut remaining = budget;
            let mut file_pos = 0u64;

            while remaining > 0 && !thread_state.is_canceled() {
                let want = remaining.min(CHUNK_BYTES) as usize;
                match read_exact_or_short_at(&reader_file, &mut chunk_buf[..want], file_pos) {
                    Ok(got) => {
                        if got == 0 {
                            return; // EOF: whole budgeted warm pass complete
                        }
                        file_pos += got as u64;
                        remaining -= got as u64;
                        thread_state
                            .bytes_read
                            .fetch_add(got as u64, Ordering::Relaxed);
                        if got < want {
                            return; // short read at EOF tail
                        }
                    }
                    Err(_) => return, // (b) permanent stop: disk IO / quota error
                }
            }
        })
        .ok()?; // thread spawn failure => no warm-ahead, engine unaffected

    Some(WarmAheadHandle {
        state,
        join: Some(join),
    })
}

/// Reads up to `buf.len()` bytes at `offset` via positional I/O, tolerating short chunks,
/// returning total bytes read (0 = EOF).
fn read_exact_or_short_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    let mut total = 0usize;
    while total < buf.len() {
        let cur_offset = offset
            .checked_add(total as u64)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "offset overflow"))?;
        #[cfg(unix)]
        let res = std::os::unix::fs::FileExt::read_at(file, &mut buf[total..], cur_offset);
        #[cfg(windows)]
        let res = std::os::windows::fs::FileExt::seek_read(file, &mut buf[total..], cur_offset);
        #[cfg(not(any(unix, windows)))]
        let res = {
            let mut f = file;
            f.seek(SeekFrom::Start(cur_offset))?;
            f.read(&mut buf[total..])
        };
        match res {
            Ok(0) => break, // EOF
            Ok(n) => total += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}

#[cfg(test)]
mod unit {
    use super::*;
    use std::fs::OpenOptions;

    /// Serializes env-var mutation against tests that rely on the default
    /// GERU_WARM_AHEAD (ON) state within this test binary.
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Prepares a large (sparse) file by truncating to `size` -- contents are
    /// irrelevant, the reader only measures byte budget, not content.
    fn make_sparse_file(path: &std::path::Path, size: u64) -> File {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .expect("test file open");
        file.set_len(size).expect("sparse alloc");
        File::open(path).expect("reopen read-only")
    }

    /// (a) Byte budget respected on a synthetic sparse file (16 MiB file, 5 MiB budget).
    #[test]
    fn warm_reader_respects_byte_budget() {
        let path = std::env::temp_dir().join("geru_warm_budget.bin");
        let file = make_sparse_file(&path, 16 * 1024 * 1024);
        let model_bytes = file.metadata().unwrap().len();
        assert_eq!(model_bytes, 16 * 1024 * 1024);

        let budget = 5 * 1024 * 1024;
        let _env_guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let handle = spawn_warm_ahead(&file, model_bytes, budget).expect("spawn");
        let read = handle.wait_complete();
        // Budget is a hard cap: exactly the budget is read (never zero for a
        // healthy file, never one byte more than the cap).
        assert_eq!(read, budget, "budget must be hit exactly");
        let _ = std::fs::remove_file(&path);
    }

    /// Cancelable: cancel BEFORE start -- deterministic reader never reads a byte.
    #[test]
    fn warm_reader_cancel_before_start_reads_nothing() {
        let path = std::env::temp_dir().join("geru_warm_cancel_pre.bin");
        let file = make_sparse_file(&path, 16 * 1024 * 1024);
        let model_bytes = file.metadata().unwrap().len();

        let state = Arc::new(WarmAheadState::default());
        state.cancel.store(true, Ordering::Relaxed);
        let _env_guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let handle = spawn_with_state(state, &file, model_bytes).expect("spawn");
        let read = handle.join();
        assert_eq!(read, 0, "pre-canceled reader must not read a single byte");
        let _ = std::fs::remove_file(&path);
    }

    /// Cancelable: mid-run cancel -- the reader keeps at most one in-flight
    /// chunk after the cancel flag is set, then stops. Post-cancel overshoot is
    /// bounded: `read <= observed_at_cancel + 2 * CHUNK_BYTES`.
    #[test]
    fn warm_reader_cancel_midrun_bounded_overshoot() {
        let path = std::env::temp_dir().join("geru_warm_cancel_mid.bin");
        // 128 MiB: far larger than what can slip past the cancel flag.
        let file = make_sparse_file(&path, 128 * 1024 * 1024);
        let model_bytes = file.metadata().unwrap().len();

        let _env_guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let handle = spawn_warm_ahead(&file, model_bytes, model_bytes).expect("spawn");
        let mut observed_at_cancel = 0u64;
        while observed_at_cancel == 0 && !handle.is_finished() {
            std::hint::spin_loop();
            observed_at_cancel = handle.bytes_read();
        }
        handle.cancel();
        let read = handle.join();
        assert!(observed_at_cancel > 0 && read >= observed_at_cancel);
        assert!(
            read <= observed_at_cancel + CHUNK_BYTES * 2,
            "cancel overshoot unbounded: observed {observed_at_cancel}, joined {read}"
        );
        assert!(read <= model_bytes);
        let _ = std::fs::remove_file(&path);
    }

    /// (c) Idempotent across multiple opens: repeated spawn-and-complete passes
    /// over the same file are independent, all succeed, and all stop at EOF.
    #[test]
    fn warm_reader_idempotent_across_multiple_opens() {
        let path = std::env::temp_dir().join("geru_warm_idem.bin");
        let file = make_sparse_file(&path, 8 * 1024 * 1024);
        let model_bytes = file.metadata().unwrap().len();

        let _env_guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let first = spawn_warm_ahead(&file, model_bytes, model_bytes).unwrap();
        let n1 = first.wait_complete();

        let second = spawn_warm_ahead(&file, model_bytes, model_bytes).unwrap();
        let n2 = second.wait_complete();

        // Every pass stops at the same EOF point: stable, independent, no drift.
        assert_eq!(n1, model_bytes, "first pass must warm the whole file");
        assert_eq!(n2, model_bytes, "second pass must be an identical no-op re-read");
        let _ = std::fs::remove_file(&path);
    }

    /// Budget resolution rules: explicit `max_ram_mb` caps the budget, `None`
    /// uses `min(model_bytes, DEFAULT_BUDGET_BYTES)`; budgets never exceed the file.
    #[test]
    fn budget_resolution_rules() {
        let small = 100u64 * 1024 * 1024;
        assert_eq!(budget_for_ram_cap(small, None), DEFAULT_BUDGET_BYTES.min(small));
        assert_eq!(budget_for_ram_cap(small, Some(64)), 64 * 1024 * 1024);
        assert_eq!(budget_for_ram_cap(small, Some(1024)), small);
    }

    /// Env gate: `GERU_WARM_AHEAD=0` disables spawning outright.
    #[test]
    fn env_gate_hard_off() {
        let original = crate::geru_env::var_guess("GERU_WARM_AHEAD");
        let _env_guard = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        std::env::set_var("GERU_WARM_AHEAD", "0");
        let path = std::env::temp_dir().join("geru_warm_gate.bin");
        let file = make_sparse_file(&path, 4096);
        let model_bytes = file.metadata().unwrap().len();
        assert!(spawn_warm_ahead(&file, model_bytes, model_bytes).is_none());
        match original {
            Some(v) => std::env::set_var("GERU_WARM_AHEAD", v),
            None => std::env::remove_var("GERU_WARM_AHEAD"),
        }
        let _ = std::fs::remove_file(&path);
    }
}

