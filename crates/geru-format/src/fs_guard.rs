// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Pure-`std` filesystem trust-boundary guards for `.geru` containers and `.tmp` staging files:
//! - Symlink and NTFS junction / mount-point reparse-point rejection (`symlink_metadata`)
//! - Exclusive `CREATE_NEW` (`O_EXCL`) temporary file creation
//! - Atomic rename commit with pre-commit destination symlink verification

use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Normalizes trailing separators and `.` segments without resolving symlinks.
fn normalize_lexical(path: &Path) -> PathBuf {
    path.components().collect()
}

#[inline]
fn is_macos_system_root_symlink(path: &Path) -> bool {
    #[cfg(target_os = "macos")]
    {
        matches!(path.to_str(), Some("/tmp" | "/var" | "/etc"))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = path;
        false
    }
}

/// Rejects any existing symlink or NTFS junction in `dir` and its ancestors, exempting
/// Apple SIP-protected macOS system root symlinks (`/tmp`, `/var`, `/etc`) so
/// `std::env::temp_dir()` (`/var/folders/...`) and `/tmp/...` work on macOS while
/// user-controlled directory symlinks remain refused.
pub fn reject_ancestor_symlinks(dir: &Path) -> io::Result<()> {
    let norm = normalize_lexical(dir);
    for anc in norm.ancestors() {
        if anc.as_os_str().is_empty() || is_macos_system_root_symlink(anc) {
            continue;
        }
        reject_if_symlink(anc)?;
    }
    Ok(())
}

/// Rejects `path` if `symlink_metadata(path)` resolves to a symbolic link or NTFS junction /
/// mount-point reparse point (`FileType::is_symlink()`). Returns `Ok(())` if `path` does not exist
/// yet (`ErrorKind::NotFound`) or is a regular file.
pub fn reject_if_symlink(path: &Path) -> io::Result<()> {
    let norm = normalize_lexical(path);
    match std::fs::symlink_metadata(&norm) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "[GERU-SECURITY] symlink or reparse point refused at '{}'",
                        crate::sanitize::sanitize_for_terminal(&norm.to_string_lossy())
                    ),
                ));
            }
            Ok(())
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

/// Creates a staging `.tmp` file exclusively (`CREATE_NEW` / `O_EXCL`), refusing any pre-existing
/// file, symlink, or NTFS reparse point at `tmp`.
pub fn create_exclusive_tmp_file(tmp: &Path) -> io::Result<File> {
    reject_if_symlink(tmp)?;
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o644);
    }
    opts.open(tmp)
}

/// Generates a unique `.tmp.<pid>.<nanos>.<seq>` path derived from `dest` and opens it
/// exclusively, retrying up to 16 times on `AlreadyExists`.
pub fn create_unique_tmp_file(dest: &Path) -> io::Result<(PathBuf, File)> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let raw_bytes = dest.as_os_str().as_encoded_bytes();
    if raw_bytes.is_empty()
        || raw_bytes.ends_with(b"/")
        || raw_bytes.ends_with(b"\\")
        || raw_bytes.ends_with(b"/.")
        || raw_bytes.ends_with(b"\\.")
        || dest == Path::new(".")
        || dest == Path::new("..")
        || dest.file_name().is_none()
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "[GERU-SECURITY] temporary staging destination must be a file path, not a directory",
        ));
    }
    let norm_dest = normalize_lexical(dest);
    if norm_dest.file_name().is_none() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "[GERU-SECURITY] temporary staging destination has no file name",
        ));
    }
    reject_if_symlink(&norm_dest)?;
    if let Some(parent) = norm_dest.parent() {
        if !parent.as_os_str().is_empty() {
            reject_ancestor_symlinks(parent)?;
        }
    }

    let pid = std::process::id();
    for _ in 0..16 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let mut tmp_os = norm_dest.as_os_str().to_os_string();
        tmp_os.push(format!(".tmp.{}.{}.{}", pid, nanos, seq));
        let tmp_path = PathBuf::from(tmp_os);
        match create_exclusive_tmp_file(&tmp_path) {
            Ok(file) => return Ok((tmp_path, file)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "exhausted retries creating unique temporary staging file",
    ))
}

/// Commits `tmp` to `dest` via atomic rename after verifying neither `tmp` nor `dest` is a
/// symlink / reparse point. Removes `tmp` on rename failure.
pub fn commit_tmp_atomic(tmp: &Path, dest: &Path) -> io::Result<()> {
    if let Err(e) = reject_if_symlink(tmp).and_then(|()| reject_if_symlink(dest)) {
        let _ = std::fs::remove_file(tmp);
        return Err(e);
    }
    match std::fs::rename(tmp, dest) {
        Ok(()) => {
            #[cfg(unix)]
            if let Some(dir) = dest.parent().filter(|d| !d.as_os_str().is_empty()) {
                if let Ok(d) = File::open(dir) {
                    let _ = d.sync_all();
                }
            }
            Ok(())
        }
        Err(e) => {
            let _ = std::fs::remove_file(tmp);
            Err(e)
        }
    }
}

/// Atomically commits `tmp` to `dest` ONLY when `dest` does not yet exist (`!force` no-clobber),
/// verifying neither `tmp` nor `dest` is a symlink / reparse point. Removes `tmp` on failure.
pub fn commit_tmp_no_clobber(tmp: &Path, dest: &Path) -> io::Result<()> {
    if let Err(e) = reject_if_symlink(tmp).and_then(|()| reject_if_symlink(dest)) {
        let _ = std::fs::remove_file(tmp);
        return Err(e);
    }

    #[cfg(unix)]
    let res = {
        match std::fs::hard_link(tmp, dest) {
            Ok(()) => {
                let _ = std::fs::remove_file(tmp);
                if let Some(dir) = dest.parent().filter(|d| !d.as_os_str().is_empty()) {
                    if let Ok(d) = File::open(dir) {
                        let _ = d.sync_all();
                    }
                }
                Ok(())
            }
            Err(e)
                if e.kind() == io::ErrorKind::Unsupported
                    || matches!(e.raw_os_error(), Some(1 | 38 | 45 | 78 | 95)) =>
            {
                // Some Unix mounts (exFAT, FAT32, WSL 9p/DrvFs, CIFS, FUSE) return
                // EPERM/ENOSYS/EOPNOTSUPP for `hard_link`; fall back cleanly without deleting a
                // multi-GB temp file unless `dest` actually exists.
                match std::fs::symlink_metadata(dest) {
                    Ok(_) => {
                        let _ = std::fs::remove_file(tmp);
                        Err(io::Error::new(
                            io::ErrorKind::AlreadyExists,
                            "destination already exists",
                        ))
                    }
                    Err(me) if me.kind() == io::ErrorKind::NotFound => {
                        if let Err(se) = reject_if_symlink(tmp) {
                            let _ = std::fs::remove_file(tmp);
                            return Err(se);
                        }
                        match std::fs::rename(tmp, dest) {
                            Ok(()) => {
                                if let Some(dir) =
                                    dest.parent().filter(|d| !d.as_os_str().is_empty())
                                {
                                    if let Ok(d) = File::open(dir) {
                                        let _ = d.sync_all();
                                    }
                                }
                                Ok(())
                            }
                            Err(re) => {
                                let _ = std::fs::remove_file(tmp);
                                Err(re)
                            }
                        }
                    }
                    Err(me) => {
                        let _ = std::fs::remove_file(tmp);
                        Err(me)
                    }
                }
            }
            Err(e) => {
                let _ = std::fs::remove_file(tmp);
                Err(e)
            }
        }
    };

    #[cfg(windows)]
    let res = {
        use std::os::windows::ffi::OsStrExt;
        extern "system" {
            fn MoveFileExW(
                lp_existing_file_name: *const u16,
                lp_new_file_name: *const u16,
                dw_flags: u32,
            ) -> i32;
        }
        let src_wide: Vec<u16> = tmp.as_os_str().encode_wide().collect();
        let dst_wide: Vec<u16> = dest.as_os_str().encode_wide().collect();
        if src_wide.contains(&0) || dst_wide.contains(&0) {
            let _ = std::fs::remove_file(tmp);
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "[GERU-SECURITY] interior NUL in path refused before MoveFileExW",
            ));
        }
        let mut src_w = src_wide;
        src_w.push(0);
        let mut dst_w = dst_wide;
        dst_w.push(0);
        // SAFETY: both null-terminated UTF-16 buffers outlive the synchronous Win32 API call;
        // `dwFlags = 0` omits `MOVEFILE_REPLACE_EXISTING` so existing destinations fail atomically.
        let ok = unsafe { MoveFileExW(src_w.as_ptr(), dst_w.as_ptr(), 0) };
        if ok != 0 {
            Ok(())
        } else {
            let err = io::Error::last_os_error();
            let _ = std::fs::remove_file(tmp);
            Err(err)
        }
    };

    #[cfg(not(any(unix, windows)))]
    let res = {
        match std::fs::hard_link(tmp, dest) {
            Ok(()) => {
                let _ = std::fs::remove_file(tmp);
                Ok(())
            }
            Err(e) => {
                let _ = std::fs::remove_file(tmp);
                Err(e)
            }
        }
    };

    res
}

/// Validates every existing ancestor of `dir` against symlinks / NTFS junctions before calling
/// `std::fs::create_dir_all(dir)`.
pub fn create_dir_all_checked(dir: &Path) -> io::Result<()> {
    let norm = normalize_lexical(dir);
    if norm.as_os_str().is_empty() {
        return Ok(());
    }
    reject_ancestor_symlinks(&norm)?;
    std::fs::create_dir_all(&norm)
}
