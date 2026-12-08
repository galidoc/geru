// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Shared filesystem utilities for symlink/reparse-point rejection, `CREATE_NEW`
//! exclusive staging, exclusive share-mode / `flock` read open, stale temporary file
//! cleanup, and repository-relative path formatting.

use std::path::Path;
#[cfg(test)]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, Ordering};

pub use geru_format::fs_guard::{
    create_exclusive_tmp_file, reject_ancestor_symlinks, reject_if_symlink,
};

/// Restricts the process-wide Windows DLL search order to `%SystemRoot%\System32`
/// (`LOAD_LIBRARY_SEARCH_SYSTEM32`), preventing CWD / `%PATH%` DLL search-order hijacking.
///
/// Must ONLY be called from standalone CLI entrypoints (`geru`, `geru-pack`), never from
/// `geru_rt` library entrypoints where a host application owns process-wide DLL search policy.
pub fn harden_cli_dll_search_order() {
    #[cfg(windows)]
    // SAFETY: `LOAD_LIBRARY_SEARCH_SYSTEM32` restricts process DLL lookup exclusively to System32.
    unsafe {
        use windows_sys::Win32::System::LibraryLoader::{
            SetDefaultDllDirectories, LOAD_LIBRARY_SEARCH_SYSTEM32,
        };
        let _ = SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32);
    }
}

/// Loads a Windows system DLL strictly from `%SystemRoot%\System32` using `LoadLibraryExW`
/// with `LOAD_LIBRARY_SEARCH_SYSTEM32`, bypassing CWD and `%PATH%`.
#[cfg(windows)]
pub(crate) fn load_windows_system32_dll(ascii_name: &str) -> Option<*mut core::ffi::c_void> {
    use windows_sys::Win32::System::LibraryLoader::{
        LoadLibraryExW, LOAD_LIBRARY_SEARCH_SYSTEM32,
    };
    let mut wide: Vec<u16> = ascii_name.encode_utf16().collect();
    wide.push(0);
    // SAFETY: NUL-terminated UTF-16 DLL name; `LOAD_LIBRARY_SEARCH_SYSTEM32` restricts lookup to System32.
    let h = unsafe {
        LoadLibraryExW(
            wide.as_ptr(),
            core::ptr::null_mut(),
            LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
    };
    if h.is_null() {
        None
    } else {
        Some(h)
    }
}

pub const TMP_SWEEP_MIN_AGE_SECS: u64 = 600;
pub static TMP_SWEEP_AGE_OVERRIDE_SECS: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
pub static OPEN_MODE_PLAIN_FALLBACK: AtomicBool = AtomicBool::new(false);

/// Returns whether test-only plain open fallback is active (always `false` in production builds).
#[inline]
pub(crate) fn is_plain_open_fallback() -> bool {
    #[cfg(test)]
    {
        OPEN_MODE_PLAIN_FALLBACK.load(Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        false
    }
}

fn tmp_sweep_min_age_secs() -> u64 {
    let o = TMP_SWEEP_AGE_OVERRIDE_SECS.load(Ordering::Relaxed);
    if o > 0 {
        o
    } else {
        TMP_SWEEP_MIN_AGE_SECS
    }
}

/// Tmp-name pattern law: the name must contain a `.tmp.` segment whose trailing segments
/// are all non-empty digit runs (PID and timestamp/sequence).
pub(crate) fn stale_tmp_pattern(name: &str) -> bool {
    const MARKER: &str = ".tmp.";
    let Some(m) = name.find(MARKER) else { return false };
    if m < 2 || name.as_bytes()[m - 1] == b'.' {
        return false;
    }
    let after = name[m + MARKER.len()..].trim_end_matches('.').split('.');
    let mut runs = 0usize;
    for seg in after.filter(|s| !s.is_empty()) {
        if !seg.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        runs += 1;
    }
    runs >= 1
}

/// Best-effort sweep of stale temporary siblings of `shadow`'s parent directory.
pub(crate) fn sweep_stale_tmp_siblings(shadow: &Path) -> usize {
    let Some(dir) = shadow.parent().filter(|d| !d.as_os_str().is_empty()) else {
        return 0;
    };
    let norm_dir: std::path::PathBuf = dir.components().collect();
    if norm_dir.as_os_str().is_empty() {
        return 0;
    }
    if reject_ancestor_symlinks(&norm_dir).is_err() {
        return 0;
    }
    let Ok(entries) = std::fs::read_dir(&norm_dir) else {
        return 0;
    };
    let Some(shadow_name) = shadow.file_name().and_then(|n| n.to_str()) else {
        return 0;
    };
    let name_prefix = format!("{}.tmp.", shadow_name);
    let min_age = tmp_sweep_min_age_secs();
    let now = std::time::SystemTime::now();
    let mut removed = 0usize;
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else { continue };
        if ft.is_dir() || ft.is_symlink() {
            continue;
        }
        let name = entry.file_name();
        let Some(n) = name.to_str() else { continue };
        if !n.starts_with(&name_prefix) {
            continue;
        }
        if !stale_tmp_pattern(n) {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        let Ok(mtime) = meta.modified() else { continue };
        let Ok(age) = now.duration_since(mtime) else { continue };
        if age.as_secs() < min_age {
            continue;
        }
        if std::fs::remove_file(entry.path()).is_ok() {
            removed += 1;
        }
    }
    if removed > 0 {
        eprintln!(
            "[GERU] stale tmp sweep: removed {} file(s) older than {}s in {}",
            removed,
            min_age,
            geru_format::sanitize_for_terminal(&display_repo_relative(&norm_dir))
        );
    }
    removed
}

/// Returns `true` for Windows reparse tags that redirect path resolution (symbolic links and
/// NTFS junctions / volume mount points), and `false` for benign storage-filter reparse tags
/// (e.g. OneDrive cloud stubs `IO_REPARSE_TAG_CLOUD*`, CompactOS `IO_REPARSE_TAG_WOF`,
/// NTFS deduplication `IO_REPARSE_TAG_DEDUP`).
#[inline]
pub(crate) fn is_symlink_or_mount_reparse_tag(tag: u32) -> bool {
    const IO_REPARSE_TAG_MOUNT_POINT: u32 = 0xA000_0003;
    const IO_REPARSE_TAG_SYMLINK: u32 = 0xA000_000C;
    tag == IO_REPARSE_TAG_SYMLINK || tag == IO_REPARSE_TAG_MOUNT_POINT
}

/// Opens a regular file in read-only mode after rejecting symlinks / NTFS reparse points at
/// both path and handle level, enforcing `FILE_SHARE_READ` on Windows.
#[cfg(windows)]
pub fn exclusive_read_open(path: &Path) -> std::io::Result<std::fs::File> {
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        FileAttributeTagInfo, GetFileInformationByHandle, GetFileInformationByHandleEx,
        GetFileType, BY_HANDLE_FILE_INFORMATION, FILE_ATTRIBUTE_REPARSE_POINT,
        FILE_ATTRIBUTE_TAG_INFO, FILE_FLAG_OPEN_REPARSE_POINT, FILE_TYPE_DISK,
    };

    reject_if_symlink(path)?;
    const FILE_SHARE_READ: u32 = 1;
    let open_with_flags = |custom_flags: u32| -> std::io::Result<std::fs::File> {
        let mut opts = std::fs::OpenOptions::new();
        opts.read(true);
        if custom_flags != 0 {
            opts.custom_flags(custom_flags);
        }
        if !is_plain_open_fallback() {
            opts.share_mode(FILE_SHARE_READ);
        }
        match opts.open(path) {
            Ok(f) => Ok(f),
            Err(e) if matches!(e.raw_os_error(), Some(32) | Some(33)) => {
                let redacted = geru_format::sanitize_for_terminal(
                    &crate::diagnostics::redact_path_to_basename(&path.to_string_lossy()),
                );
                eprintln!(
                    "[GERU-SECURITY] exclusive open refused: a concurrent writer holds '{}' (exclusive-open trust boundary)",
                    redacted
                );
                Err(e)
            }
            Err(e) => Err(e),
        }
    };

    let inspect_handle = |file: &std::fs::File| -> std::io::Result<(BY_HANDLE_FILE_INFORMATION, Option<u32>)> {
        let h = file.as_raw_handle() as windows_sys::Win32::Foundation::HANDLE;
        // SAFETY: `h` is a valid open file handle owned by `file`.
        let ftype = unsafe { GetFileType(h) };
        if ftype != FILE_TYPE_DISK {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "[GERU-SECURITY] non-disk file handle refused in exclusive_read_open",
            ));
        }
        // SAFETY: `BY_HANDLE_FILE_INFORMATION` is a plain C struct zeroed before OS query populates it.
        let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { core::mem::zeroed() };
        // SAFETY: `h` is valid and `info` is properly aligned writable stack storage.
        let ok = unsafe { GetFileInformationByHandle(h, &mut info) };
        if ok == 0 {
            return Err(std::io::Error::last_os_error());
        }
        let reparse_tag = if (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            // SAFETY: `FILE_ATTRIBUTE_TAG_INFO` is a plain C struct zeroed before OS query populates it.
            let mut tag_info: FILE_ATTRIBUTE_TAG_INFO = unsafe { core::mem::zeroed() };
            // SAFETY: `h` is valid and `tag_info` is writable stack storage of `FILE_ATTRIBUTE_TAG_INFO`.
            let tag_ok = unsafe {
                GetFileInformationByHandleEx(
                    h,
                    FileAttributeTagInfo,
                    &mut tag_info as *mut _ as *mut _,
                    core::mem::size_of::<FILE_ATTRIBUTE_TAG_INFO>() as u32,
                )
            };
            if tag_ok == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "[GERU-SECURITY] NTFS reparse point refused (tag query failed)",
                ));
            }
            Some(tag_info.ReparseTag)
        } else {
            None
        };
        Ok((info, reparse_tag))
    };

    let file = open_with_flags(FILE_FLAG_OPEN_REPARSE_POINT)?;
    let (info, reparse_tag) = inspect_handle(&file)?;
    if let Some(tag) = reparse_tag {
        if is_symlink_or_mount_reparse_tag(tag) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "[GERU-SECURITY] symlink or mount-point reparse point refused at handle verification",
            ));
        }
        // Benign storage-filter reparse point (e.g. OneDrive cloud stub, CompactOS WOF, Dedupe):
        // drop the first handle before re-opening without `FILE_FLAG_OPEN_REPARSE_POINT` so
        // `FILE_SHARE_READ` still applies and verify file identity to close any TOCTOU swap.
        drop(file);
        let reopened = open_with_flags(0)?;
        let (info2, reparse_tag2) = inspect_handle(&reopened)?;
        if (info2.dwVolumeSerialNumber, info2.nFileIndexHigh, info2.nFileIndexLow)
            != (info.dwVolumeSerialNumber, info.nFileIndexHigh, info.nFileIndexLow)
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "[GERU-SECURITY] file identity changed across storage-filter re-open",
            ));
        }
        if let Some(tag2) = reparse_tag2 {
            if is_symlink_or_mount_reparse_tag(tag2) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "[GERU-SECURITY] symlink or mount-point reparse point refused at handle verification",
                ));
            }
        }
        return Ok(reopened);
    }
    Ok(file)
}

/// Opens a regular file in read-only mode with `O_NOFOLLOW | O_NONBLOCK`, verifies `is_file()`
/// before acquiring a non-blocking shared advisory lock (`flock(LOCK_SH | LOCK_NB)`) on Unix.
#[cfg(unix)]
pub fn exclusive_read_open(path: &Path) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    use std::os::unix::io::AsRawFd;

    reject_if_symlink(path)?;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    if !file.metadata()?.file_type().is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "[GERU-SECURITY] non-regular file refused in exclusive_read_open",
        ));
    }
    if is_plain_open_fallback() {
        return Ok(file);
    }
    // SAFETY: `file.as_raw_fd()` is a valid open regular-file descriptor owned by `file`.
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_SH | libc::LOCK_NB) };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        let redacted = geru_format::sanitize_for_terminal(
            &crate::diagnostics::redact_path_to_basename(&path.to_string_lossy()),
        );
        eprintln!(
            "[GERU-SECURITY] exclusive open refused: a concurrent writer holds '{}' (flock LOCK_SH|LOCK_NB: {})",
            redacted, err
        );
        return Err(err);
    }
    Ok(file)
}

#[cfg(not(any(windows, unix)))]
pub fn exclusive_read_open(path: &Path) -> std::io::Result<std::fs::File> {
    reject_if_symlink(path)?;
    std::fs::File::open(path)
}

/// Helper module for stale temporary file sweep operations.
pub mod tmp_sweep {
    use super::*;

    pub const MIN_AGE_SECS: u64 = super::TMP_SWEEP_MIN_AGE_SECS;

    pub fn sweep_stale_near(path: &Path) -> usize {
        super::sweep_stale_tmp_siblings(path)
    }

    pub fn set_sweep_age_override_secs(secs: u64) {
        super::TMP_SWEEP_AGE_OVERRIDE_SECS.store(secs, Ordering::Relaxed);
    }

    pub fn clear_sweep_age_override() {
        super::TMP_SWEEP_AGE_OVERRIDE_SECS.store(0, Ordering::Relaxed);
    }
}

/// Resolves the `.gguf` file path for external `llama.cpp` baselines when `model_path` points
/// to a standalone `.geru` container (`GeruEngine` itself loads `model_path` directly).
///
/// Default auto-discovery prioritizes 8-bit `Q8_0` GGUF siblings (`*-q8_0.gguf` / `*.q8_0.gguf`)
/// so head-to-head benchmarks compare apples-to-apples 8-bit VNNI execution by default, before
/// falling back to `BF16` or `FP16` GGUF siblings. Pass `explicit_llama_model` (`--llama-model`)
/// to override with a specific GGUF checkpoint.
pub fn resolve_llamacpp_gguf_for(
    model_path: &Path,
    explicit_llama_model: Option<&Path>,
) -> Result<std::path::PathBuf, String> {
    if let Some(exp) = explicit_llama_model {
        if !exp.exists() {
            return Err(format!(
                "--llama-model file not found at '{}'",
                exp.display()
            ));
        }
        return Ok(exp.to_path_buf());
    }

    let is_standalone_geru = {
        use std::io::Read;
        let mut magic = [0u8; 8];
        if let Ok(mut f) = exclusive_read_open(model_path) {
            f.read_exact(&mut magic).is_ok() && magic == geru_format::HEADER_MAGIC
        } else {
            false
        }
    };

    if !is_standalone_geru {
        return Ok(model_path.to_path_buf());
    }

    let parent = model_path.parent().unwrap_or_else(|| Path::new("."));
    let stem = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let candidates = [
        parent.join(format!("{}-q8_0.gguf", stem)),
        parent.join(format!("{}.q8_0.gguf", stem)),
        parent.join(format!("{}-Q8_0.gguf", stem)),
        parent.join(format!("{}.Q8_0.gguf", stem)),
        parent.join(format!("{}-bf16.gguf", stem)),
        parent.join(format!("{}.bf16.gguf", stem)),
        parent.join(format!("{}-BF16.gguf", stem)),
        parent.join(format!("{}.BF16.gguf", stem)),
        parent.join(format!("{}-f16.gguf", stem)),
        parent.join(format!("{}.f16.gguf", stem)),
        parent.join(format!("{}.gguf", stem)),
    ];
    for cand in &candidates {
        if cand.exists() {
            return Ok(cand.clone());
        }
    }

    Err(format!(
        "target model '{}' is a standalone .geru container, which external llama.cpp cannot parse; \
         no sibling *-q8_0.gguf / *-bf16.gguf / *-f16.gguf found; pass --llama-model <path.gguf> or run --runtimes geru",
        geru_format::sanitize_for_terminal(&display_repo_relative(model_path))
    ))
}

fn is_repo_root(dir: &std::path::Path) -> bool {
    dir.join("Cargo.toml").is_file() && dir.join("crates").join("geru-format").is_dir()
}

/// Locate the workspace root strictly by walking up from CWD or current executable until
/// `<root>/Cargo.toml` + `<root>/crates/geru-format` are found (never embeds compile-time
/// absolute host paths and never escapes above the repository root).
pub fn find_repo_root() -> Option<std::path::PathBuf> {
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur = Some(cwd.as_path());
        for _ in 0..6 {
            if let Some(d) = cur {
                if is_repo_root(d) {
                    return Some(d.to_path_buf());
                }
                cur = d.parent();
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..6 {
            if let Some(d) = cur {
                if is_repo_root(d) {
                    return Some(d.to_path_buf());
                }
                cur = d.parent();
            }
        }
    }
    None
}

fn in_repo_roots() -> Vec<std::path::PathBuf> {
    if let Some(root) = find_repo_root() {
        return vec![root];
    }
    std::env::current_dir().map(|d| vec![d]).unwrap_or_default()
}

fn dir_has_model_files(dir: &std::path::Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|e| {
        e.path()
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("geru") || ext.eq_ignore_ascii_case("gguf"))
    })
}

/// Resolve the directory containing benchmark models strictly within the repository.
///
/// Order: `GERU_MODELS_DIR` env var -> `<repo_root>/benchmarks/models` (or
/// `<repo_root>/benchmarks/.cache/models` if populated) -> `<repo_root>/benchmarks/models`.
pub fn resolve_models_dir() -> std::path::PathBuf {
    if let Some(env_val) = std::env::var_os("GERU_MODELS_DIR") {
        if !env_val.is_empty() {
            return std::path::PathBuf::from(env_val);
        }
    }
    let roots = in_repo_roots();
    let mut first_existing_dir: Option<std::path::PathBuf> = None;
    for root in &roots {
        for cand in [
            root.join("benchmarks").join("models"),
            root.join("benchmarks").join(".cache").join("models"),
        ] {
            if cand.is_dir() {
                if dir_has_model_files(&cand) {
                    return cand;
                }
                if first_existing_dir.is_none() {
                    first_existing_dir = Some(cand);
                }
            }
        }
    }
    if let Some(existing) = first_existing_dir {
        return existing;
    }
    if let Some(root) = find_repo_root() {
        return root.join("benchmarks").join("models");
    }
    std::path::PathBuf::from("benchmarks").join("models")
}

/// Resolve the default `.geru` (or `.gguf`) checkpoint inside `resolve_models_dir()`.
///
/// Order: `GERU_MODEL` env var -> standard checkpoint names inside `resolve_models_dir()`
/// or `<repo_root>/benchmarks/models` -> `<models_dir>/harrier-oss-v1-0.6b.geru`.
pub fn resolve_default_geru_model() -> std::path::PathBuf {
    if let Some(env_val) = std::env::var_os("GERU_MODEL") {
        if !env_val.is_empty() {
            return std::path::PathBuf::from(env_val);
        }
    }
    const DEFAULT_CANDIDATES: &[&str] = &[
        "harrier-oss-v1-0.6b.geru",
        "harrier-oss-v1-0.6b-q8_0.gguf",
        "Qwen3-Embedding-4B.geru",
        "Qwen3-Embedding-4B-q8_0.gguf",
    ];
    let primary_dir = resolve_models_dir();
    for name in DEFAULT_CANDIDATES {
        let cand = primary_dir.join(name);
        if cand.is_file() {
            return cand;
        }
    }
    for root in in_repo_roots() {
        for sub in [
            root.join("benchmarks").join("models"),
            root.join("benchmarks").join(".cache").join("models"),
        ] {
            for name in DEFAULT_CANDIDATES {
                let cand = sub.join(name);
                if cand.is_file() {
                    return cand;
                }
            }
        }
    }
    primary_dir.join("harrier-oss-v1-0.6b.geru")
}

/// Resolve the `llama.cpp` binary directory (`llama-bench` / `llama-quantize`) inside the repository.
///
/// Order: `GERU_LLAMACPP_DIR` env var -> `<repo_root>/benchmarks/runtimes/llama-cpp` ->
/// `<repo_root>/benchmarks/.cache/llama-cpp` -> `PATH` search for `llama-bench`.
pub fn resolve_llamacpp_dir() -> Option<std::path::PathBuf> {
    if let Some(env_val) = std::env::var_os("GERU_LLAMACPP_DIR") {
        if !env_val.is_empty() {
            return Some(std::path::PathBuf::from(env_val));
        }
    }
    let bench_exe = if cfg!(windows) {
        "llama-bench.exe"
    } else {
        "llama-bench"
    };
    let roots = in_repo_roots();
    for root in &roots {
        for cand in [
            root.join("benchmarks").join("runtimes").join("llama-cpp"),
            root.join("benchmarks")
                .join("runtimes")
                .join("llama-cpp")
                .join("build")
                .join("bin"),
            root.join("benchmarks").join(".cache").join("llama-cpp"),
        ] {
            if cand.join(bench_exe).is_file() {
                return Some(cand);
            }
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            if dir.join(bench_exe).is_file() {
                return Some(dir);
            }
        }
    }
    for root in &roots {
        for cand in [
            root.join("benchmarks").join("runtimes").join("llama-cpp"),
            root.join("benchmarks").join(".cache").join("llama-cpp"),
        ] {
            if cand.is_dir() {
                return Some(cand);
            }
        }
    }
    None
}

fn resolve_llamacpp_variant_dir(
    env_var: &str,
    dir_name: &str,
    include_build_bin: bool,
) -> Option<std::path::PathBuf> {
    let env_val = std::env::var_os(env_var);
    let roots = in_repo_roots();
    resolve_llamacpp_variant_dir_with(env_val.as_deref(), &roots, dir_name, include_build_bin)
}

fn resolve_llamacpp_variant_dir_with(
    env_val: Option<&std::ffi::OsStr>,
    roots: &[std::path::PathBuf],
    dir_name: &str,
    include_build_bin: bool,
) -> Option<std::path::PathBuf> {
    if let Some(val) = env_val {
        if !val.is_empty() {
            return Some(std::path::PathBuf::from(val));
        }
    }
    let bench_exe = if cfg!(windows) {
        "llama-bench.exe"
    } else {
        "llama-bench"
    };
    for root in roots {
        let rt_dir = root.join("benchmarks").join("runtimes").join(dir_name);
        if rt_dir.join(bench_exe).is_file() {
            return Some(rt_dir);
        }
        if include_build_bin {
            let bin_dir = rt_dir.join("build").join("bin");
            if bin_dir.join(bench_exe).is_file() {
                return Some(bin_dir);
            }
        }
        let cache_dir = root.join("benchmarks").join(".cache").join(dir_name);
        if cache_dir.join(bench_exe).is_file() {
            return Some(cache_dir);
        }
    }
    None
}

/// Resolve the Vulkan-enabled `llama.cpp` runtime directory (`benchmarks/runtimes/llama-cpp-vulkan`).
pub fn resolve_llamacpp_vulkan_dir() -> Option<std::path::PathBuf> {
    resolve_llamacpp_variant_dir("GERU_LLAMACPP_VULKAN_DIR", "llama-cpp-vulkan", false)
}

/// Resolve the CUDA-enabled `llama.cpp` runtime directory (`benchmarks/runtimes/llama-cpp-cuda`).
pub fn resolve_llamacpp_cuda_dir() -> Option<std::path::PathBuf> {
    resolve_llamacpp_variant_dir("GERU_LLAMACPP_CUDA_DIR", "llama-cpp-cuda", true)
}

/// Resolve the parity oracle directory strictly inside the repository.
///
/// Order: `GERU_ORACLE_DIR` env var -> `<repo_root>/benchmarks/.cache/oracle`.
pub fn resolve_oracle_dir() -> std::path::PathBuf {
    if let Some(env_val) = std::env::var_os("GERU_ORACLE_DIR") {
        if !env_val.is_empty() {
            return std::path::PathBuf::from(env_val);
        }
    }
    if let Some(root) = find_repo_root() {
        return root.join("benchmarks").join(".cache").join("oracle");
    }
    std::path::PathBuf::from("benchmarks").join(".cache").join("oracle")
}

/// Resolve the logs output directory relative to `GERU_LOGS_DIR` or `<repo_root>/benchmarks/logs`.
pub fn resolve_logs_dir() -> std::path::PathBuf {
    if let Some(env_val) = std::env::var_os("GERU_LOGS_DIR") {
        if !env_val.is_empty() {
            return std::path::PathBuf::from(env_val);
        }
    }
    if let Some(root) = find_repo_root() {
        return root.join("benchmarks").join("logs");
    }
    std::path::PathBuf::from("benchmarks").join("logs")
}

fn normalize_for_rel_display(path: &std::path::Path) -> String {
    let s = path.to_string_lossy().replace('\\', "/");
    s.strip_prefix("//?/").unwrap_or(&s).to_string()
}

fn strip_repo_prefix<'a>(path_norm: &'a str, root_norm: &str) -> Option<&'a str> {
    let root_trimmed = root_norm.trim_end_matches('/');
    if root_trimmed.is_empty() {
        return None;
    }
    #[cfg(windows)]
    let matches = path_norm
        .get(..root_trimmed.len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(root_trimmed));
    #[cfg(not(windows))]
    let matches = path_norm.starts_with(root_trimmed);
    if !matches {
        return None;
    }
    let rest = &path_norm[root_trimmed.len()..];
    if rest.is_empty() {
        Some("")
    } else {
        rest.strip_prefix('/')
    }
}

fn redact_external_path(raw_norm: &str) -> String {
    let trimmed = raw_norm.trim_end_matches('/');
    let file_name = trimmed
        .rsplit('/')
        .next()
        .filter(|seg| !seg.is_empty() && !seg.ends_with(':') && *seg != "." && *seg != "..");
    match file_name {
        Some(name) => format!("<external-path>/{}", name),
        None => "<external-path>".to_string(),
    }
}

/// Format a path relative to the repository root with forward slashes when inside the repo,
/// or redact paths outside the repository to `<external-path>/<filename>`.
pub fn display_repo_relative(path: &std::path::Path) -> String {
    let raw_norm = normalize_for_rel_display(path);
    let looks_rooted_or_parent = path.is_absolute()
        || raw_norm.starts_with('/')
        || (raw_norm.len() >= 2
            && raw_norm.as_bytes()[0].is_ascii_alphabetic()
            && raw_norm.as_bytes()[1] == b':')
        || raw_norm.split('/').any(|seg| seg == "..");
    if !looks_rooted_or_parent {
        return raw_norm.strip_prefix("./").unwrap_or(&raw_norm).to_string();
    }
    if let Some(root) = find_repo_root() {
        let root_norm = normalize_for_rel_display(&root);
        if let Some(rel) = strip_repo_prefix(&raw_norm, &root_norm) {
            return if rel.is_empty() {
                ".".to_string()
            } else {
                rel.to_string()
            };
        }
        if let (Ok(canon_path), Ok(canon_root)) =
            (std::fs::canonicalize(path), std::fs::canonicalize(&root))
        {
            let canon_p_norm = normalize_for_rel_display(&canon_path);
            let canon_r_norm = normalize_for_rel_display(&canon_root);
            if let Some(rel) = strip_repo_prefix(&canon_p_norm, &canon_r_norm) {
                return if rel.is_empty() {
                    ".".to_string()
                } else {
                    rel.to_string()
                };
            }
        }
    }
    redact_external_path(&raw_norm)
}

#[cfg(test)]
mod tests {
    use super::{display_repo_relative, find_repo_root, resolve_llamacpp_gguf_for};

    #[test]
    fn display_repo_relative_strips_repo_root() {
        let root = find_repo_root().expect("repo root must exist");
        let sample = root.join("benchmarks").join("logs").join("run.json");
        assert_eq!(
            display_repo_relative(&sample),
            "benchmarks/logs/run.json"
        );
        assert_eq!(
            display_repo_relative(std::path::Path::new(".\\benchmarks\\models\\m.geru")),
            "benchmarks/models/m.geru"
        );
        assert_eq!(
            display_repo_relative(std::path::Path::new(concat!(r"C:\Us", r"ers\Alice\models\secret.geru"))),
            "<external-path>/secret.geru"
        );
        assert_eq!(
            display_repo_relative(std::path::Path::new(concat!("/", "home/alice/models/qwen.gguf"))),
            "<external-path>/qwen.gguf"
        );
        assert_eq!(
            display_repo_relative(std::path::Path::new("../../outside/weights.bin")),
            "<external-path>/weights.bin"
        );
    }

    #[test]
    fn resolve_llamacpp_gguf_prefers_q8_0_over_bf16_and_f16() {
        let uniq = format!(
            "geru_resolve_gguf_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let dir = std::env::temp_dir().join(uniq);
        std::fs::create_dir_all(&dir).expect("create temp test dir");

        let geru = dir.join("test-model.geru");
        let q8 = dir.join("test-model-q8_0.gguf");
        let bf16 = dir.join("test-model-bf16.gguf");
        let f16 = dir.join("test-model.f16.gguf");
        let missing = dir.join("does-not-exist.gguf");

        std::fs::write(&geru, geru_format::HEADER_MAGIC).expect("write dummy .geru");
        std::fs::write(&q8, b"GGUFdummy_q8").expect("write dummy q8_0");
        std::fs::write(&bf16, b"GGUFdummy_bf16").expect("write dummy bf16");
        std::fs::write(&f16, b"GGUFdummy_f16").expect("write dummy f16");

        // (a) With all siblings present, q8_0 must be chosen first.
        assert_eq!(resolve_llamacpp_gguf_for(&geru, None).unwrap(), q8);

        // (d) Explicit override honors --llama-model even when q8_0 exists, and errors when missing.
        assert_eq!(resolve_llamacpp_gguf_for(&geru, Some(&bf16)).unwrap(), bf16);
        assert!(resolve_llamacpp_gguf_for(&geru, Some(&missing)).is_err());

        // (b) Removing q8_0 falls back to bf16.
        std::fs::remove_file(&q8).expect("remove q8");
        assert_eq!(resolve_llamacpp_gguf_for(&geru, None).unwrap(), bf16);

        // (c) Removing bf16 falls back to f16.
        std::fs::remove_file(&bf16).expect("remove bf16");
        assert_eq!(resolve_llamacpp_gguf_for(&geru, None).unwrap(), f16);

        // (e) Passing a non-standalone .gguf returns that path unchanged.
        assert_eq!(resolve_llamacpp_gguf_for(&f16, None).unwrap(), f16);

        // Removing remaining f16 returns Err for standalone .geru without siblings.
        std::fs::remove_file(&f16).expect("remove f16");
        assert!(resolve_llamacpp_gguf_for(&geru, None).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_llamacpp_cuda_dir_checks_env_and_candidate_order() {
        let uniq = format!(
            "geru_resolve_cuda_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let root = std::env::temp_dir().join(uniq);
        let rt_dir = root.join("benchmarks").join("runtimes").join("llama-cpp-cuda");
        let bin_dir = rt_dir.join("build").join("bin");
        let cache_dir = root.join("benchmarks").join(".cache").join("llama-cpp-cuda");
        std::fs::create_dir_all(&bin_dir).expect("create build/bin dir");
        std::fs::create_dir_all(&cache_dir).expect("create cache dir");

        let bench_exe = if cfg!(windows) {
            "llama-bench.exe"
        } else {
            "llama-bench"
        };
        let roots = [root.clone()];

        // Empty repo tree returns None.
        assert_eq!(
            super::resolve_llamacpp_variant_dir_with(None, &roots, "llama-cpp-cuda", true),
            None
        );

        // Non-empty env override wins immediately without touching process env.
        let custom = root.join("custom-cuda");
        assert_eq!(
            super::resolve_llamacpp_variant_dir_with(
                Some(custom.as_os_str()),
                &roots,
                "llama-cpp-cuda",
                true,
            ),
            Some(custom)
        );

        // Empty env value falls through to repo search.
        std::fs::write(cache_dir.join(bench_exe), b"dummy").expect("write cache bench");
        assert_eq!(
            super::resolve_llamacpp_variant_dir_with(
                Some(std::ffi::OsStr::new("")),
                &roots,
                "llama-cpp-cuda",
                true,
            ),
            Some(cache_dir.clone())
        );

        // `runtimes/llama-cpp-cuda/build/bin` takes precedence over `.cache`.
        std::fs::write(bin_dir.join(bench_exe), b"dummy").expect("write build/bin bench");
        assert_eq!(
            super::resolve_llamacpp_variant_dir_with(None, &roots, "llama-cpp-cuda", true),
            Some(bin_dir)
        );

        // `runtimes/llama-cpp-cuda` takes precedence over `build/bin` and `.cache`.
        std::fs::write(rt_dir.join(bench_exe), b"dummy").expect("write runtimes bench");
        assert_eq!(
            super::resolve_llamacpp_variant_dir_with(None, &roots, "llama-cpp-cuda", true),
            Some(rt_dir)
        );

        // On a host with staged `benchmarks/runtimes/llama-cpp-cuda`, public resolver finds it.
        if std::env::var_os("GERU_LLAMACPP_CUDA_DIR").is_none() {
            if let Some(repo_root) = find_repo_root() {
                let expected = repo_root
                    .join("benchmarks")
                    .join("runtimes")
                    .join("llama-cpp-cuda");
                if expected.join(bench_exe).is_file() {
                    assert_eq!(super::resolve_llamacpp_cuda_dir(), Some(expected));
                }
            }
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn sweep_stale_tmp_siblings_refuses_symlink_or_junction_parent_dir() {
        use std::time::{Duration, SystemTime};

        let uniq = format!(
            "geru_sweep_symlink_test_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let root = std::env::temp_dir().join(uniq);
        let real_dir = root.join("real_dir");
        let link_dir = root.join("link_dir");
        std::fs::create_dir_all(&real_dir).expect("create real_dir");

        let stale_file = real_dir.join("model.geru.tmp.1234.56789");
        {
            let f = std::fs::File::create(&stale_file).expect("create stale tmp file");
            let old_time = SystemTime::now() - Duration::from_secs(super::TMP_SWEEP_MIN_AGE_SECS + 120);
            f.set_modified(old_time).expect("backdate stale tmp file");
        }

        let created = {
            #[cfg(windows)]
            {
                std::process::Command::new("cmd")
                    .args([
                        "/C",
                        "mklink",
                        "/J",
                        &link_dir.to_string_lossy(),
                        &real_dir.to_string_lossy(),
                    ])
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .status()
                    .map(|s| s.success())
                    .unwrap_or(false)
            }
            #[cfg(unix)]
            {
                std::os::unix::fs::symlink(&real_dir, &link_dir).is_ok()
            }
        };

        if created {
            let shadow_via_link = link_dir.join("model.geru");
            let removed = super::sweep_stale_tmp_siblings(&shadow_via_link);
            assert_eq!(removed, 0, "must refuse sweeping through symlinked/junction parent dir");
            assert!(stale_file.exists(), "stale file inside target dir must remain untouched");

            // Nested child path inside a symlinked ancestor must also be refused.
            let nested_via_link = link_dir.join("nested").join("model.geru");
            assert_eq!(super::sweep_stale_tmp_siblings(&nested_via_link), 0);

            #[cfg(windows)]
            let _ = std::fs::remove_dir(&link_dir);
            #[cfg(unix)]
            let _ = std::fs::remove_file(&link_dir);
        }

        // Direct non-symlink directory should still sweep stale siblings normally.
        let shadow_direct = real_dir.join("model.geru");
        let removed_direct = super::sweep_stale_tmp_siblings(&shadow_direct);
        assert_eq!(removed_direct, 1);
        assert!(!stale_file.exists());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn windows_reparse_tag_classification_allows_wof_and_cloud_blocks_symlinks() {
        assert!(super::is_symlink_or_mount_reparse_tag(0xA000_000C)); // IO_REPARSE_TAG_SYMLINK
        assert!(super::is_symlink_or_mount_reparse_tag(0xA000_0003)); // IO_REPARSE_TAG_MOUNT_POINT
        assert!(!super::is_symlink_or_mount_reparse_tag(0x8000_0017)); // IO_REPARSE_TAG_WOF
        assert!(!super::is_symlink_or_mount_reparse_tag(0x9000_001A)); // IO_REPARSE_TAG_CLOUD
        assert!(!super::is_symlink_or_mount_reparse_tag(0x8000_0013)); // IO_REPARSE_TAG_DEDUP
    }
}
