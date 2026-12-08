//! 1-hop unbuffered asynchronous NVMe DMA reader and page-locked host buffer utilities.
//!
//! Opens `.geru` / `.gguf` containers directly with OS page-cache bypass
//! (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` on Windows; `O_DIRECT` on Unix)
//! so full-resident uploads and bounded-VRAM layer streaming transfer weights from NVMe
//! directly into page-locked DMA staging memory without faulting mmap PTEs or blowing
//! process Working Set / Peak Host RAM.

#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::c_void;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::ptr;

/// Hardware sector / 4K page boundary required by unbuffered direct I/O.
pub const NVME_SECTOR_BYTES: usize = 4096;

#[inline]
pub fn checked_align_up_u64(v: u64, align: u64) -> Option<u64> {
    if align <= 1 {
        Some(v)
    } else {
        debug_assert!(align.is_power_of_two());
        v.checked_add(align - 1).map(|x| x & !(align - 1))
    }
}

#[inline]
pub fn checked_align_up_usize(v: usize, align: usize) -> Option<usize> {
    if align <= 1 {
        Some(v)
    } else {
        debug_assert!(align.is_power_of_two());
        v.checked_add(align - 1).map(|x| x & !(align - 1))
    }
}

#[inline]
pub const fn align_up_u64(v: u64, align: u64) -> u64 {
    if align <= 1 {
        v
    } else {
        assert!(align.is_power_of_two());
        match v.checked_add(align - 1) {
            Some(x) => x & !(align - 1),
            None => panic!("align_up_u64 overflow"),
        }
    }
}

#[inline]
pub const fn align_up_usize(v: usize, align: usize) -> usize {
    if align <= 1 {
        v
    } else {
        assert!(align.is_power_of_two());
        match v.checked_add(align - 1) {
            Some(x) => x & !(align - 1),
            None => panic!("align_up_usize overflow"),
        }
    }
}

#[cfg(windows)]
#[allow(non_snake_case, non_camel_case_types)]
mod win_ffi {
    use super::*;

    pub type HANDLE = *mut c_void;
    pub type BOOL = i32;
    pub type DWORD = u32;
    pub const INVALID_HANDLE_VALUE: HANDLE = (-1isize) as HANDLE;

    pub const GENERIC_READ: DWORD = 0x8000_0000;
    pub const FILE_SHARE_READ: DWORD = 0x0000_0001;
    pub const OPEN_EXISTING: DWORD = 3;
    pub const FILE_ATTRIBUTE_NORMAL: DWORD = 0x0000_0080;
    pub const FILE_ATTRIBUTE_REPARSE_POINT: DWORD = 0x0000_0400;
    pub const FILE_FLAG_OVERLAPPED: DWORD = 0x4000_0000;
    pub const FILE_FLAG_NO_BUFFERING: DWORD = 0x2000_0000;
    pub const FILE_FLAG_SEQUENTIAL_SCAN: DWORD = 0x0800_0000;
    pub const FILE_FLAG_OPEN_REPARSE_POINT: DWORD = 0x0020_0000;
    pub const FILE_TYPE_DISK: DWORD = 0x0001;
    pub const FILE_ATTRIBUTE_TAG_INFO_CLASS: DWORD = 9;

    #[repr(C)]
    pub struct FILE_ATTRIBUTE_TAG_INFO {
        pub FileAttributes: DWORD,
        pub ReparseTag: DWORD,
    }

    #[repr(C)]
    pub struct BY_HANDLE_FILE_INFORMATION {
        pub dwFileAttributes: DWORD,
        pub ftCreationTime: [DWORD; 2],
        pub ftLastAccessTime: [DWORD; 2],
        pub ftLastWriteTime: [DWORD; 2],
        pub dwVolumeSerialNumber: DWORD,
        pub nFileSizeHigh: DWORD,
        pub nFileSizeLow: DWORD,
        pub nNumberOfLinks: DWORD,
        pub nFileIndexHigh: DWORD,
        pub nFileIndexLow: DWORD,
    }

    pub const MEM_COMMIT: DWORD = 0x0000_1000;
    pub const MEM_RESERVE: DWORD = 0x0000_2000;
    pub const MEM_RELEASE: DWORD = 0x0000_8000;
    pub const PAGE_READWRITE: DWORD = 0x0000_0004;

    pub const ERROR_HANDLE_EOF: DWORD = 38;
    pub const ERROR_IO_PENDING: DWORD = 997;
    pub const ERROR_NOT_FOUND: DWORD = 1168;

    #[repr(C)]
    pub struct OVERLAPPED {
        pub Internal: usize,
        pub InternalHigh: usize,
        pub Offset: DWORD,
        pub OffsetHigh: DWORD,
        pub hEvent: HANDLE,
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn CreateFileW(
            lpFileName: *const u16,
            dwDesiredAccess: DWORD,
            dwShareMode: DWORD,
            lpSecurityAttributes: *mut c_void,
            dwCreationDisposition: DWORD,
            dwFlagsAndAttributes: DWORD,
            hTemplateFile: HANDLE,
        ) -> HANDLE;

        pub fn ReadFile(
            hFile: HANDLE,
            lpBuffer: *mut c_void,
            nNumberOfBytesToRead: DWORD,
            lpNumberOfBytesRead: *mut DWORD,
            lpOverlapped: *mut OVERLAPPED,
        ) -> BOOL;

        pub fn GetOverlappedResult(
            hFile: HANDLE,
            lpOverlapped: *mut OVERLAPPED,
            lpNumberOfBytesTransferred: *mut DWORD,
            bWait: BOOL,
        ) -> BOOL;
        pub fn CancelIoEx(hFile: HANDLE, lpOverlapped: *mut OVERLAPPED) -> BOOL;

        pub fn CreateEventW(
            lpEventAttributes: *mut c_void,
            bManualReset: BOOL,
            bInitialState: BOOL,
            lpName: *const u16,
        ) -> HANDLE;

        pub fn ResetEvent(hEvent: HANDLE) -> BOOL;

        pub fn CloseHandle(hObject: HANDLE) -> BOOL;

        pub fn GetFileSizeEx(hFile: HANDLE, lpFileSize: *mut i64) -> BOOL;

        pub fn GetFileType(hFile: HANDLE) -> DWORD;

        pub fn GetFileInformationByHandle(
            hFile: HANDLE,
            lpFileInformation: *mut BY_HANDLE_FILE_INFORMATION,
        ) -> BOOL;

        pub fn GetFileInformationByHandleEx(
            hFile: HANDLE,
            FileInformationClass: DWORD,
            lpFileInformation: *mut c_void,
            dwBufferSize: DWORD,
        ) -> BOOL;

        pub fn VirtualAlloc(
            lpAddress: *mut c_void,
            dwSize: usize,
            flAllocationType: DWORD,
            flProtect: DWORD,
        ) -> *mut c_void;

        pub fn VirtualFree(
            lpAddress: *mut c_void,
            dwSize: usize,
            dwFreeType: DWORD,
        ) -> BOOL;

        pub fn VirtualLock(lpAddress: *mut c_void, dwSize: usize) -> BOOL;

        pub fn VirtualUnlock(lpAddress: *mut c_void, dwSize: usize) -> BOOL;

        #[cfg(test)]
        pub fn VirtualProtect(
            lpAddress: *mut c_void,
            dwSize: usize,
            flNewProtect: DWORD,
            lpflOldProtect: *mut DWORD,
        ) -> BOOL;

        pub fn GetLastError() -> DWORD;
    }
    #[cfg(test)]
    pub const PAGE_READONLY: DWORD = 0x0000_0002;
}

/// Attempts to pin an existing virtual memory span in physical RAM (`VirtualLock` / `mlock`).
fn try_lock_host_pages(ptr: *mut u8, len: usize) -> bool {
    if ptr.is_null() || len == 0 {
        return false;
    }
    #[cfg(windows)]
    {
        // SAFETY: Caller passes valid virtual memory region `(ptr, len)`.
        unsafe { win_ffi::VirtualLock(ptr as *mut c_void, len) != 0 }
    }
    #[cfg(unix)]
    {
        // SAFETY: Caller passes valid mapped memory region `(ptr, len)`.
        unsafe { libc::mlock(ptr as *const c_void, len) == 0 }
    }
    #[cfg(not(any(windows, unix)))]
    {
        false
    }
}

/// Releases a previously locked virtual memory span (`VirtualUnlock` / `munlock`).
fn unlock_host_pages(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    #[cfg(windows)]
    {
        // SAFETY: Matches a prior successful `VirtualLock(ptr, len)`.
        unsafe {
            let _ = win_ffi::VirtualUnlock(ptr as *mut c_void, len);
        }
    }
    #[cfg(unix)]
    {
        // SAFETY: Matches a prior successful `mlock(ptr, len)`.
        unsafe {
            let _ = libc::munlock(ptr as *const c_void, len);
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HostAllocKind {
    VirtualAlloc,
    MmapAnon,
    VecHeap,
}

/// 4096-byte page-aligned host buffer suitable for unbuffered `FILE_FLAG_NO_BUFFERING` / `O_DIRECT`
/// DMA targets and `VirtualLock`/`mlock` overflow layer caching.
pub struct AlignedHostBuf {
    ptr: *mut u8,
    capacity: usize,
    locked: bool,
    kind: HostAllocKind,
    _fallback_vec: Vec<u8>,
}

// SAFETY: `AlignedHostBuf` exclusively owns its backing allocation and exposes access only via `&self`/`&mut self`.
unsafe impl Send for AlignedHostBuf {}

impl AlignedHostBuf {
    /// Allocates at least `min_bytes` (rounded up to a multiple of [`NVME_SECTOR_BYTES`])
    /// aligned on a 4096-byte page boundary.
    pub fn alloc(min_bytes: usize) -> Result<Self, String> {
        let cap = checked_align_up_usize(min_bytes.max(NVME_SECTOR_BYTES), NVME_SECTOR_BYTES)
            .ok_or_else(|| format!("AlignedHostBuf::alloc({}) size overflow", min_bytes))?;
        #[cfg(windows)]
        {
            // SAFETY: `VirtualAlloc(NULL, cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)`
            // allocates 64 KiB-aligned (`>= 4096 B`) zeroed virtual memory owned by `self`.
            let raw = unsafe {
                win_ffi::VirtualAlloc(
                    ptr::null_mut(),
                    cap,
                    win_ffi::MEM_COMMIT | win_ffi::MEM_RESERVE,
                    win_ffi::PAGE_READWRITE,
                )
            };
            if raw.is_null() {
                // SAFETY: `GetLastError` reads thread-local Win32 error code immediately after failed `VirtualAlloc`.
                let err = unsafe { win_ffi::GetLastError() };
                return Err(format!("VirtualAlloc({} bytes) failed (err={})", cap, err));
            }
            Ok(Self {
                ptr: raw as *mut u8,
                capacity: cap,
                locked: false,
                kind: HostAllocKind::VirtualAlloc,
                _fallback_vec: Vec::new(),
            })
        }
        #[cfg(unix)]
        {
            // SAFETY: Anonymous private mmap produces a page-aligned (`>= 4096 B`) zeroed allocation.
            let raw = unsafe {
                libc::mmap(
                    ptr::null_mut(),
                    cap,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if raw == libc::MAP_FAILED {
                return Err(format!(
                    "mmap anonymous ({} bytes) failed: {}",
                    cap,
                    std::io::Error::last_os_error()
                ));
            }
            Ok(Self {
                ptr: raw as *mut u8,
                capacity: cap,
                locked: false,
                kind: HostAllocKind::MmapAnon,
                _fallback_vec: Vec::new(),
            })
        }
        #[cfg(not(any(windows, unix)))]
        {
            let mut v = vec![0u8; cap + NVME_SECTOR_BYTES];
            let base = v.as_mut_ptr() as usize;
            let aligned = (base + NVME_SECTOR_BYTES - 1) & !(NVME_SECTOR_BYTES - 1);
            Ok(Self {
                ptr: aligned as *mut u8,
                capacity: cap,
                locked: false,
                kind: HostAllocKind::VecHeap,
                _fallback_vec: v,
            })
        }
    }

    /// Best-effort lock (`VirtualLock` / `mlock`) so cached layer weights remain resident in physical DRAM.
    pub fn try_lock(&mut self) -> bool {
        if self.locked {
            return true;
        }
        self.locked = try_lock_host_pages(self.ptr, self.capacity);
        self.locked
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub fn as_slice(&self, len: usize) -> &[u8] {
        let n = len.min(self.capacity);
        // SAFETY: `ptr` owns `capacity >= n` initialized bytes for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr, n) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        let n = len.min(self.capacity);
        // SAFETY: Exclusive `&mut self` owns `capacity >= n` writable bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, n) }
    }
}

impl Drop for AlignedHostBuf {
    fn drop(&mut self) {
        if self.locked {
            unlock_host_pages(self.ptr, self.capacity);
            self.locked = false;
        }
        match self.kind {
            HostAllocKind::VirtualAlloc => {
                #[cfg(windows)]
                if !self.ptr.is_null() {
                    // SAFETY: `self.ptr` was returned by `VirtualAlloc(..., MEM_COMMIT | MEM_RESERVE)`.
                    unsafe {
                        let _ = win_ffi::VirtualFree(
                            self.ptr as *mut c_void,
                            0,
                            win_ffi::MEM_RELEASE,
                        );
                    }
                    self.ptr = ptr::null_mut();
                }
            }
            HostAllocKind::MmapAnon => {
                #[cfg(unix)]
                if !self.ptr.is_null() && self.capacity > 0 {
                    // SAFETY: `self.ptr` and `self.capacity` match the `mmap` call in `alloc`.
                    unsafe {
                        let _ = libc::munmap(self.ptr as *mut c_void, self.capacity);
                    }
                    self.ptr = ptr::null_mut();
                }
            }
            HostAllocKind::VecHeap => {}
        }
    }
}

/// Reusable asynchronous I/O slot backing a single in-flight `ReadFile(OVERLAPPED)` request.
pub struct NvmeAsyncSlot {
    #[cfg(windows)]
    event: win_ffi::HANDLE,
    #[cfg(windows)]
    overlapped: Box<win_ffi::OVERLAPPED>,
    #[cfg(windows)]
    dst_ptr: *mut u8,
    #[cfg(windows)]
    read_off: u64,
    pending: bool,
    head_pad: usize,
    req_len: usize,
    #[cfg(windows)]
    need_bytes: usize,
    #[cfg(windows)]
    aligned_len: usize,
    #[cfg(windows)]
    sync_completed: bool,
    #[cfg(windows)]
    used_win_handle: bool,
}

// SAFETY: `NvmeAsyncSlot` owns its event handle and `OVERLAPPED` storage exclusively under `&mut self`.
unsafe impl Send for NvmeAsyncSlot {}

impl NvmeAsyncSlot {
    /// Creates an idle async I/O request slot with a reusable manual-reset wait event.
    pub fn new() -> Result<Self, String> {
        #[cfg(windows)]
        {
            // SAFETY: Creates an unnamed manual-reset initially nonsignaled Win32 event.
            let ev = unsafe { win_ffi::CreateEventW(ptr::null_mut(), 1, 0, ptr::null()) };
            if ev.is_null() {
                // SAFETY: `GetLastError` reads thread-local Win32 error code immediately after failed `CreateEventW`.
                let err = unsafe { win_ffi::GetLastError() };
                return Err(format!("CreateEventW failed (err={})", err));
            }
            Ok(Self {
                event: ev,
                overlapped: Box::new(win_ffi::OVERLAPPED {
                    Internal: 0,
                    InternalHigh: 0,
                    Offset: 0,
                    OffsetHigh: 0,
                    hEvent: ev,
                }),
                dst_ptr: ptr::null_mut(),
                read_off: 0,
                pending: false,
                head_pad: 0,
                req_len: 0,
                need_bytes: 0,
                aligned_len: 0,
                sync_completed: false,
                used_win_handle: false,
            })
        }
        #[cfg(not(windows))]
        {
            Ok(Self {
                pending: false,
                head_pad: 0,
                req_len: 0,
            })
        }
    }

    #[inline]
    pub fn is_pending(&self) -> bool {
        self.pending
    }
}

/// RAII unwind guard that owns `NvmeAsyncSlot`s during an async upload loop and
/// cancels + drains any pending kernel overlapped I/O before host buffers are dropped.
pub struct NvmeSlotsDrainGuard<'a> {
    reader: &'a mut NvmeDirectReader,
    slots: Vec<NvmeAsyncSlot>,
}

impl<'a> NvmeSlotsDrainGuard<'a> {
    pub fn new(reader: &'a mut NvmeDirectReader, slots: Vec<NvmeAsyncSlot>) -> Self {
        Self { reader, slots }
    }

    #[inline]
    pub fn parts(&mut self) -> (&mut NvmeDirectReader, &mut [NvmeAsyncSlot]) {
        (self.reader, &mut self.slots)
    }

    pub fn drain_now(&mut self) {
        self.reader.cancel_and_drain_slots(&mut self.slots, None);
    }
}

impl<'a> Drop for NvmeSlotsDrainGuard<'a> {
    fn drop(&mut self) {
        self.reader.cancel_and_drain_slots(&mut self.slots, None);
    }
}

impl Drop for NvmeAsyncSlot {
    fn drop(&mut self) {
        #[cfg(windows)]
        if !self.event.is_null() {
            // SAFETY: Event was created via `CreateEventW` and is owned solely by `self`.
            unsafe {
                let _ = win_ffi::CloseHandle(self.event);
            }
            self.event = ptr::null_mut();
        }
    }
}

#[cfg(windows)]
struct WinFileHandle {
    raw: win_ffi::HANDLE,
}

#[cfg(windows)]
// SAFETY: `WinFileHandle` is an owned read-only OS file handle accessed under reader ownership.
unsafe impl Send for WinFileHandle {}

#[cfg(windows)]
impl Drop for WinFileHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() && self.raw != win_ffi::INVALID_HANDLE_VALUE {
            // SAFETY: Owned handle opened via `CreateFileW`.
            unsafe {
                let _ = win_ffi::CloseHandle(self.raw);
            }
            self.raw = win_ffi::INVALID_HANDLE_VALUE;
        }
    }
}

/// 1-hop unbuffered asynchronous file DMA reader with automatic sector alignment and buffered fallback.
pub struct NvmeDirectReader {
    path: PathBuf,
    file_size: u64,
    direct_io: bool,
    async_io: bool,
    #[cfg(windows)]
    win_handle: Option<WinFileHandle>,
    #[cfg(unix)]
    unix_fd: Option<i32>,
    fallback_file: Option<File>,
}

// SAFETY: `NvmeDirectReader` owns its OS handles exclusively and serializes mutating operations via `&mut self`
// (or immutable `pread` / non-overlapping `OVERLAPPED` offsets when used cleanly).
unsafe impl Send for NvmeDirectReader {}

impl Drop for NvmeDirectReader {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Some(fd) = self.unix_fd.take() {
            if fd >= 0 {
                // SAFETY: Owned file descriptor opened via `libc::open`.
                unsafe {
                    let _ = libc::close(fd);
                }
            }
        }
    }
}

fn safe_path_label(path: &Path) -> String {
    geru_format::sanitize_for_terminal(&crate::diagnostics::redact_path_to_basename(
        &path.to_string_lossy(),
    ))
}

impl NvmeDirectReader {
    /// Opens `path` read-only using unbuffered asynchronous DMA where supported,
    /// falling back transparently to buffered overlapped/std I/O on filesystems that forbid direct I/O.
    pub fn open(path: &Path) -> Result<Self, String> {
        let safe_label = safe_path_label(path);
        crate::fs_util::reject_if_symlink(path)
            .map_err(|e| format!("NvmeDirectReader symlink/path check failed for '{}': {}", safe_label, e))?;

        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            let wide: Vec<u16> = path
                .as_os_str()
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();

            let open_win_handle = |flags: win_ffi::DWORD| -> Option<WinFileHandle> {
                // SAFETY: `wide` is NUL-terminated UTF-16 path; returned handle is verified or closed on drop.
                let h = unsafe {
                    win_ffi::CreateFileW(
                        wide.as_ptr(),
                        win_ffi::GENERIC_READ,
                        win_ffi::FILE_SHARE_READ,
                        ptr::null_mut(),
                        win_ffi::OPEN_EXISTING,
                        flags,
                        ptr::null_mut(),
                    )
                };
                if h != win_ffi::INVALID_HANDLE_VALUE && !h.is_null() {
                    Some(WinFileHandle { raw: h })
                } else {
                    None
                }
            };

            let inspect_win_handle = |h: win_ffi::HANDLE| -> Result<(win_ffi::BY_HANDLE_FILE_INFORMATION, Option<u32>), String> {
                // SAFETY: `h` is a valid open Win32 file handle checked below.
                if unsafe { win_ffi::GetFileType(h) } != win_ffi::FILE_TYPE_DISK {
                    return Err(format!(
                        "[GERU-SECURITY] non-disk file handle refused for '{}'",
                        safe_label
                    ));
                }
                // SAFETY: `BY_HANDLE_FILE_INFORMATION` is a plain C struct zeroed before OS query populates it.
                let mut info: win_ffi::BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
                // SAFETY: `h` is a valid disk handle and `info` is valid writable stack storage.
                if unsafe { win_ffi::GetFileInformationByHandle(h, &mut info) } == 0 {
                    return Err(format!(
                        "GetFileInformationByHandle('{}') failed (err={})",
                        safe_label,
                        // SAFETY: `GetLastError` retrieves failure code for `GetFileInformationByHandle`.
                        unsafe { win_ffi::GetLastError() }
                    ));
                }
                let reparse_tag = if (info.dwFileAttributes & win_ffi::FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
                    // SAFETY: `FILE_ATTRIBUTE_TAG_INFO` is a plain C struct zeroed before OS query populates it.
                    let mut tag_info: win_ffi::FILE_ATTRIBUTE_TAG_INFO = unsafe { std::mem::zeroed() };
                    // SAFETY: `h` is a valid disk handle and `tag_info` is writable stack storage.
                    let tag_ok = unsafe {
                        win_ffi::GetFileInformationByHandleEx(
                            h,
                            win_ffi::FILE_ATTRIBUTE_TAG_INFO_CLASS,
                            &mut tag_info as *mut _ as *mut c_void,
                            std::mem::size_of::<win_ffi::FILE_ATTRIBUTE_TAG_INFO>() as win_ffi::DWORD,
                        )
                    };
                    if tag_ok == 0 {
                        return Err(format!(
                            "[GERU-SECURITY] NTFS reparse point refused at '{}' (tag query failed)",
                            safe_label
                        ));
                    }
                    Some(tag_info.ReparseTag)
                } else {
                    None
                };
                Ok((info, reparse_tag))
            };

            let verify_or_reopen_storage_filter = |guard: WinFileHandle, flags_no_reparse: win_ffi::DWORD| -> Result<Option<(WinFileHandle, u64)>, String> {
                let (info, reparse_tag) = inspect_win_handle(guard.raw)?;
                let active_guard = if let Some(tag) = reparse_tag {
                    if crate::fs_util::is_symlink_or_mount_reparse_tag(tag) {
                        return Err(format!(
                            "[GERU-SECURITY] symlink/mount-point reparse point handle refused at '{}'",
                            safe_label
                        ));
                    }
                    // Benign storage-filter reparse tag (OneDrive cloud stub, CompactOS WOF, Dedupe):
                    // drop the reparse-point handle before re-opening with filtering enabled, and
                    // check volume serial + file index identity to close any path swap.
                    // If the filter rejects these flags (e.g. FILE_FLAG_NO_BUFFERING), return Ok(None)
                    // so open() falls through to the buffered fallback path.
                    drop(guard);
                    let Some(reopened) = open_win_handle(flags_no_reparse) else {
                        return Ok(None);
                    };
                    let (info2, reparse_tag2) = inspect_win_handle(reopened.raw)?;
                    if (info2.dwVolumeSerialNumber, info2.nFileIndexHigh, info2.nFileIndexLow)
                        != (info.dwVolumeSerialNumber, info.nFileIndexHigh, info.nFileIndexLow)
                    {
                        return Err(format!(
                            "[GERU-SECURITY] file identity changed across storage-filter reopen for '{}'",
                            safe_label
                        ));
                    }
                    if let Some(tag2) = reparse_tag2 {
                        if crate::fs_util::is_symlink_or_mount_reparse_tag(tag2) {
                            return Err(format!(
                                "[GERU-SECURITY] symlink/mount-point reparse point handle refused at '{}'",
                                safe_label
                            ));
                        }
                    }
                    reopened
                } else {
                    guard
                };

                let mut exact_sz = 0i64;
                // SAFETY: `active_guard.raw` is a valid disk handle and `exact_sz` is valid `i64` out-storage.
                if unsafe { win_ffi::GetFileSizeEx(active_guard.raw, &mut exact_sz) } == 0 || exact_sz < 0 {
                    return Err(format!(
                        "GetFileSizeEx('{}') failed (err={})",
                        safe_label,
                        // SAFETY: `GetLastError` retrieves failure code for `GetFileSizeEx`.
                        unsafe { win_ffi::GetLastError() }
                    ));
                }
                Ok(Some((active_guard, exact_sz as u64)))
            };

            // 1) Try `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN | FILE_FLAG_OPEN_REPARSE_POINT`.
            let direct_flags_base = win_ffi::FILE_ATTRIBUTE_NORMAL
                | win_ffi::FILE_FLAG_NO_BUFFERING
                | win_ffi::FILE_FLAG_OVERLAPPED
                | win_ffi::FILE_FLAG_SEQUENTIAL_SCAN;
            if let Some(guard) = open_win_handle(direct_flags_base | win_ffi::FILE_FLAG_OPEN_REPARSE_POINT) {
                if let Some((guard, exact_sz)) = verify_or_reopen_storage_filter(guard, direct_flags_base)? {
                    return Ok(Self {
                        path: path.to_path_buf(),
                        file_size: exact_sz,
                        direct_io: true,
                        async_io: true,
                        win_handle: Some(guard),
                        fallback_file: None,
                    });
                }
            }

            // 2) Fallback to `FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN | FILE_FLAG_OPEN_REPARSE_POINT`.
            let ov_flags_base = win_ffi::FILE_ATTRIBUTE_NORMAL
                | win_ffi::FILE_FLAG_OVERLAPPED
                | win_ffi::FILE_FLAG_SEQUENTIAL_SCAN;
            if let Some(guard) = open_win_handle(ov_flags_base | win_ffi::FILE_FLAG_OPEN_REPARSE_POINT) {
                if let Some((guard, exact_sz)) = verify_or_reopen_storage_filter(guard, ov_flags_base)? {
                    return Ok(Self {
                        path: path.to_path_buf(),
                        file_size: exact_sz,
                        direct_io: false,
                        async_io: true,
                        win_handle: Some(guard),
                        fallback_file: None,
                    });
                }
            }

            // 3) Final fallback to standard `exclusive_read_open` file I/O.
            let f = crate::fs_util::exclusive_read_open(path)
                .map_err(|e| format!("NvmeDirectReader fallback open('{}') failed: {}", safe_label, e))?;
            let exact_sz = f
                .metadata()
                .map_err(|e| format!("NvmeDirectReader metadata('{}') failed: {}", safe_label, e))?
                .len();
            Ok(Self {
                path: path.to_path_buf(),
                file_size: exact_sz,
                direct_io: false,
                async_io: false,
                win_handle: None,
                fallback_file: Some(f),
            })
        }

        #[cfg(unix)]
        {
            use std::ffi::CString;
            use std::os::unix::ffi::OsStrExt;
            crate::fs_util::reject_if_symlink(path)
                .map_err(|e| format!("NvmeDirectReader symlink check('{}') failed: {}", safe_label, e))?;
            let c_path = CString::new(path.as_os_str().as_bytes())
                .map_err(|e| format!("Invalid Unix path '{}': {}", safe_label, e))?;

            let verify_unix_fd = |fd: i32| -> Result<u64, String> {
                // SAFETY: `fd` is a valid open descriptor; `stat` is zero-initialized.
                let mut st: libc::stat = unsafe { std::mem::zeroed() };
                // SAFETY: `fd` is open and `&mut st` is valid writable `libc::stat` storage.
                if unsafe { libc::fstat(fd, &mut st) } != 0 {
                    let err = std::io::Error::last_os_error();
                    // SAFETY: Close descriptor before returning error.
                    unsafe {
                        let _ = libc::close(fd);
                    }
                    return Err(format!("NvmeDirectReader fstat('{}') failed: {}", safe_label, err));
                }
                if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
                    // SAFETY: Close non-regular descriptor before returning error.
                    unsafe {
                        let _ = libc::close(fd);
                    }
                    return Err(format!(
                        "[GERU-SECURITY] non-regular file refused for '{}'",
                        safe_label
                    ));
                }
                let exact_sz = u64::try_from(st.st_size).map_err(|_| {
                    // SAFETY: Close descriptor on negative size error.
                    unsafe {
                        let _ = libc::close(fd);
                    }
                    format!("NvmeDirectReader negative file size for '{}'", safe_label)
                })?;
                if crate::fs_util::is_plain_open_fallback() {
                    return Ok(exact_sz);
                }
                // SAFETY: `fd` is an open read-only descriptor.
                let rc = unsafe { libc::flock(fd, libc::LOCK_SH | libc::LOCK_NB) };
                if rc != 0 {
                    let err = std::io::Error::last_os_error();
                    // SAFETY: Closing descriptor on lock refusal prevents FD leak.
                    unsafe {
                        let _ = libc::close(fd);
                    }
                    return Err(format!(
                        "[GERU-SECURITY] exclusive open refused for '{}': {}",
                        safe_label,
                        err
                    ));
                }
                Ok(exact_sz)
            };

            #[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
            let o_direct_flag = libc::O_DIRECT;
            #[cfg(not(any(target_os = "linux", target_os = "android", target_os = "freebsd")))]
            let o_direct_flag = 0;

            let open_flags_base =
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK;
            let fd = if o_direct_flag != 0 {
                // SAFETY: Valid NUL-terminated path with read-only O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK flags.
                unsafe { libc::open(c_path.as_ptr(), open_flags_base | o_direct_flag) }
            } else {
                -1
            };
            if fd >= 0 {
                let exact_sz = verify_unix_fd(fd)?;
                return Ok(Self {
                    path: path.to_path_buf(),
                    file_size: exact_sz,
                    direct_io: true,
                    async_io: false,
                    unix_fd: Some(fd),
                    fallback_file: None,
                });
            }

            // SAFETY: `c_path` is a NUL-terminated path opened read-only without `O_DIRECT` fallback.
            let fd_buf = unsafe { libc::open(c_path.as_ptr(), open_flags_base) };
            if fd_buf >= 0 {
                let exact_sz = verify_unix_fd(fd_buf)?;
                return Ok(Self {
                    path: path.to_path_buf(),
                    file_size: exact_sz,
                    direct_io: false,
                    async_io: false,
                    unix_fd: Some(fd_buf),
                    fallback_file: None,
                });
            }

            let f = crate::fs_util::exclusive_read_open(path)
                .map_err(|e| format!("NvmeDirectReader open('{}') failed: {}", safe_label, e))?;
            let exact_sz = f
                .metadata()
                .map_err(|e| format!("NvmeDirectReader metadata('{}') failed: {}", safe_label, e))?
                .len();
            Ok(Self {
                path: path.to_path_buf(),
                file_size: exact_sz,
                direct_io: false,
                async_io: false,
                unix_fd: None,
                fallback_file: Some(f),
            })
        }

        #[cfg(not(any(windows, unix)))]
        {
            let f = crate::fs_util::exclusive_read_open(path)
                .map_err(|e| format!("NvmeDirectReader open('{}') failed: {}", safe_label, e))?;
            let exact_sz = f
                .metadata()
                .map_err(|e| format!("NvmeDirectReader metadata('{}') failed: {}", safe_label, e))?
                .len();
            Ok(Self {
                path: path.to_path_buf(),
                file_size: exact_sz,
                direct_io: false,
                async_io: false,
                fallback_file: Some(f),
            })
        }
    }

    #[inline]
    pub fn file_size(&self) -> u64 {
        self.file_size
    }

    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[inline]
    pub fn is_direct_io(&self) -> bool {
        self.direct_io
    }

    #[inline]
    pub fn is_async_io(&self) -> bool {
        self.async_io
    }

    /// Checked variant of [`Self::required_staging_bytes`] returning an error on `u64` / `usize` overflow.
    #[inline]
    pub fn checked_required_staging_bytes(offset: u64, len: usize) -> Result<usize, String> {
        if len == 0 {
            return Ok(NVME_SECTOR_BYTES);
        }
        let aligned_off = offset & !((NVME_SECTOR_BYTES as u64) - 1);
        let req_end = offset
            .checked_add(len as u64)
            .ok_or_else(|| "required_staging_bytes offset+len overflow".to_string())?;
        let aligned_end = checked_align_up_u64(req_end, NVME_SECTOR_BYTES as u64)
            .ok_or_else(|| "required_staging_bytes alignment overflow".to_string())?;
        let bytes = usize::try_from(aligned_end - aligned_off)
            .map_err(|_| "required_staging_bytes usize overflow".to_string())?;
        Ok(bytes.max(NVME_SECTOR_BYTES))
    }

    /// Computes required sector-aligned staging byte capacity for a `(offset, len)` read.
    #[inline]
    pub fn required_staging_bytes(offset: u64, len: usize) -> usize {
        Self::checked_required_staging_bytes(offset, len).expect("required_staging_bytes overflow")
    }

    fn ensure_fallback_file(&mut self) -> Result<&mut File, String> {
        if self.fallback_file.is_none() {
            let f = crate::fs_util::exclusive_read_open(&self.path)
                .map_err(|e| format!("NvmeDirectReader fallback open failed: {}", e))?;
            self.fallback_file = Some(f);
        }
        Ok(self.fallback_file.as_mut().unwrap())
    }

    /// Submits an asynchronous (or fallback synchronous) read of `[offset .. offset + len)` into
    /// raw caller buffer `(dst_ptr, dst_cap)`.
    ///
    /// # Safety
    /// - `dst_ptr` must remain valid, writable, and pinned for at least `dst_cap` bytes until
    ///   [`Self::wait_read_async`] completes for `slot`.
    /// - When [`Self::is_direct_io`] is `true`, `dst_ptr` must be 4096-byte aligned and `dst_cap`
    ///   must be at least [`Self::required_staging_bytes(offset, len)`].
    /// - After completion, payload bytes reside at `dst_ptr[head_pad .. head_pad + len]`.
    pub unsafe fn start_read_raw_async(
        &mut self,
        offset: u64,
        len: usize,
        dst_ptr: *mut u8,
        dst_cap: usize,
        slot: &mut NvmeAsyncSlot,
    ) -> Result<(), String> {
        if slot.pending {
            return Err("NvmeAsyncSlot already has a pending read".to_string());
        }
        if len == 0 {
            slot.pending = true;
            slot.head_pad = 0;
            slot.req_len = 0;
            #[cfg(windows)]
            {
                slot.need_bytes = 0;
                slot.aligned_len = 0;
                slot.sync_completed = true;
                slot.used_win_handle = false;
            }
            return Ok(());
        }
        let req_end = offset
            .checked_add(len as u64)
            .ok_or_else(|| "NvmeDirectReader read offset overflow".to_string())?;
        if req_end > self.file_size {
            return Err(format!(
                "NvmeDirectReader out-of-bounds read: [{}..{}) > file_size {}",
                offset, req_end, self.file_size
            ));
        }

        let aligned_off = offset & !((NVME_SECTOR_BYTES as u64) - 1);
        let head_pad = (offset - aligned_off) as usize;
        let aligned_end = align_up_u64(req_end, NVME_SECTOR_BYTES as u64);
        let aligned_len_u64 = aligned_end - aligned_off;
        if aligned_len_u64 > (u32::MAX as u64 / 2) {
            return Err(format!(
                "NvmeDirectReader single async read too large ({} bytes); chunk <= 64 MiB",
                aligned_len_u64
            ));
        }
        let aligned_len = aligned_len_u64 as usize;
        let need_bytes = head_pad + len;

        if dst_ptr.is_null() {
            return Err("NvmeDirectReader dst_ptr cannot be null".to_string());
        }

        #[cfg(windows)]
        {
            if let Some(ref wh) = self.win_handle {
                let is_aligned = (dst_ptr as usize) & (NVME_SECTOR_BYTES - 1) == 0;
                let can_use_handle = if self.direct_io {
                    is_aligned && dst_cap >= aligned_len && dst_cap >= need_bytes
                } else {
                    dst_cap >= len
                };
                if can_use_handle {
                    let (read_off, read_len, used_pad, used_need) = if self.direct_io {
                        (aligned_off, aligned_len, head_pad, need_bytes)
                    } else {
                        (offset, len, 0usize, len)
                    };
                    let read_len_u32 = u32::try_from(read_len).map_err(|_| {
                        format!("NvmeDirectReader read length {} exceeds u32::MAX", read_len)
                    })?;

                    // SAFETY: `slot.event` is valid; `slot.overlapped` is heap-pinned for the duration of the async op.
                    unsafe {
                        let _ = win_ffi::ResetEvent(slot.event);
                        slot.overlapped.Internal = 0;
                        slot.overlapped.InternalHigh = 0;
                        slot.overlapped.Offset = (read_off & 0xFFFF_FFFF) as u32;
                        slot.overlapped.OffsetHigh = (read_off >> 32) as u32;
                        slot.overlapped.hEvent = slot.event;
                    }
                    // SAFETY: Win32 overlapped `ReadFile` requires `lpNumberOfBytesRead = NULL`;
                    // byte count is always obtained via `GetOverlappedResult` in `wait_read_async`.
                    let ok = unsafe {
                        win_ffi::ReadFile(
                            wh.raw,
                            dst_ptr as *mut c_void,
                            read_len_u32,
                            ptr::null_mut(),
                            slot.overlapped.as_mut() as *mut win_ffi::OVERLAPPED,
                        )
                    };
                    if ok != 0 {
                        slot.pending = true;
                        slot.dst_ptr = dst_ptr;
                        slot.read_off = read_off;
                        slot.head_pad = used_pad;
                        slot.req_len = len;
                        slot.need_bytes = used_need;
                        slot.aligned_len = read_len;
                        slot.sync_completed = true;
                        slot.used_win_handle = true;
                        return Ok(());
                    }
                    // SAFETY: Read thread-local Win32 error immediately after async/unbuffered `ReadFile`.
                    let err = unsafe { win_ffi::GetLastError() };
                    if err == win_ffi::ERROR_IO_PENDING {
                        slot.pending = true;
                        slot.dst_ptr = dst_ptr;
                        slot.read_off = read_off;
                        slot.head_pad = used_pad;
                        slot.req_len = len;
                        slot.need_bytes = used_need;
                        slot.aligned_len = read_len;
                        slot.sync_completed = false;
                        slot.used_win_handle = true;
                        return Ok(());
                    }
                    // Keep `self.win_handle` open because other slots may still have pending overlapped
                    // I/O requiring `wait_read_async` or `cancel_and_drain_slots`.
                    return Err(format!(
                        "NvmeDirectReader ReadFile failed (err={}, offset={}, len={}, direct_io={})",
                        err, read_off, read_len, self.direct_io
                    ));
                }
            }
        }

        // Unix O_DIRECT / pread or Windows buffered fallback path.
        if dst_cap < len {
            return Err(format!(
                "NvmeDirectReader dst buffer too small ({} < {})",
                dst_cap, len
            ));
        }

        #[cfg(unix)]
        if self.unix_fd.is_some() {
            let unix_pread = |fd: i32, ptr: *mut c_void, want: usize, off: u64| -> Result<isize, String> {
                #[cfg(any(target_os = "linux", target_os = "android"))]
                {
                    let off64 = i64::try_from(off).map_err(|_| {
                        format!("NvmeDirectReader offset {} overflows i64/off64_t", off)
                    })?;
                    // SAFETY: Caller ensures `ptr` has `want` writable bytes and `fd` is valid.
                    Ok(unsafe { libc::pread64(fd, ptr, want, off64 as libc::off64_t) })
                }
                #[cfg(not(any(target_os = "linux", target_os = "android")))]
                {
                    let offt = libc::off_t::try_from(off).map_err(|_| {
                        format!("NvmeDirectReader offset {} overflows off_t", off)
                    })?;
                    // SAFETY: Caller ensures `ptr` has `want` writable bytes and `fd` is valid.
                    Ok(unsafe { libc::pread(fd, ptr, want, offt) })
                }
            };

            if let Some(fd) = self.unix_fd {
                let ptr_aligned = (dst_ptr as usize) & (NVME_SECTOR_BYTES - 1) == 0;
                if self.direct_io && ptr_aligned && dst_cap >= aligned_len {
                    let mut total_done = 0usize;
                    let mut ok = true;
                    while total_done < need_bytes {
                        let want = aligned_len - total_done;
                        let off_now = aligned_off + (total_done as u64);
                        // SAFETY: `dst_ptr.add(total_done)` has `want` writable aligned bytes.
                        let n = unix_pread(fd, unsafe { dst_ptr.add(total_done) } as *mut c_void, want, off_now)?;
                        if n > 0 {
                            total_done += n as usize;
                        } else if n == 0 {
                            break;
                        } else {
                            let e = std::io::Error::last_os_error();
                            if e.kind() == std::io::ErrorKind::Interrupted {
                                continue;
                            }
                            ok = false;
                            break;
                        }
                    }
                    if ok && total_done >= need_bytes {
                        slot.pending = true;
                        slot.head_pad = head_pad;
                        slot.req_len = len;
                        return Ok(());
                    }
                    // Disable direct_io if filesystem rejected aligned pread (or hit unaligned partial EOF)
                    // and clear O_DIRECT (or close fd) so buffered `unix_pread` handles the read cleanly.
                    self.direct_io = false;
                    #[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
                    {
                        // SAFETY: `fd` is a valid open file descriptor owned by `self`.
                        let cur_flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
                        if cur_flags < 0
                            // SAFETY: Clears `O_DIRECT` on valid `fd` using flags retrieved above.
                            || unsafe { libc::fcntl(fd, libc::F_SETFL, cur_flags & !libc::O_DIRECT) }
                                < 0
                        {
                            // SAFETY: Close `fd` when `O_DIRECT` fallback cannot be cleared.
                            unsafe {
                                let _ = libc::close(fd);
                            }
                            self.unix_fd = None;
                        }
                    }
                    #[cfg(not(any(target_os = "linux", target_os = "android", target_os = "freebsd")))]
                    {
                        // SAFETY: Close `O_DIRECT` descriptor before falling back to buffered file handle.
                        unsafe {
                            let _ = libc::close(fd);
                        }
                        self.unix_fd = None;
                    }
                }
            }
            if !self.direct_io {
                if let Some(fd) = self.unix_fd {
                    let mut total_done = 0usize;
                    while total_done < len {
                        // SAFETY: `dst_ptr.add(total_done)` has `len - total_done` writable bytes.
                        let n = unix_pread(
                            fd,
                            // SAFETY: `total_done < len`, so `dst_ptr.add(total_done)` stays within caller buffer.
                            unsafe { dst_ptr.add(total_done) } as *mut c_void,
                            len - total_done,
                            offset + total_done as u64,
                        )?;
                        if n > 0 {
                            total_done += n as usize;
                        } else if n == 0 {
                            return Err("NvmeDirectReader unexpected EOF in pread".to_string());
                        } else {
                            let e = std::io::Error::last_os_error();
                            if e.kind() == std::io::ErrorKind::Interrupted {
                                continue;
                            }
                            return Err(format!("NvmeDirectReader pread failed: {}", e));
                        }
                    }
                    slot.pending = true;
                    slot.head_pad = 0;
                    slot.req_len = len;
                    return Ok(());
                }
            }
        }

        // Standard buffered `std::fs::File` read at `[offset .. offset + len)` into `dst_ptr[0..len]`.
        let file = self.ensure_fallback_file()?;
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| format!("NvmeDirectReader fallback seek({}) failed: {}", offset, e))?;
        // SAFETY: `dst_ptr` points to at least `dst_cap >= len` writable bytes until `wait_read_async`.
        let out_slice = unsafe { std::slice::from_raw_parts_mut(dst_ptr, len) };
        file.read_exact(out_slice)
            .map_err(|e| format!("NvmeDirectReader fallback read_exact({}) failed: {}", len, e))?;

        slot.pending = true;
        slot.head_pad = 0;
        slot.req_len = len;
        #[cfg(windows)]
        {
            slot.need_bytes = len;
            slot.aligned_len = len;
            slot.sync_completed = true;
            slot.used_win_handle = false;
        }
        Ok(())
    }

    /// Submits an asynchronous (or fallback synchronous) read of `[offset .. offset + len)` into
    /// owned [`AlignedHostBuf`] `dst` and tracks completion in `slot`.
    ///
    /// # Safety
    /// - `dst` must remain alive, unmoved, and untouched until [`Self::wait_read_async`] (or
    ///   [`Self::cancel_and_drain_slots`]) completes for `slot`.
    /// - `slot` must not be dropped or reused while the asynchronous read is pending.
    pub unsafe fn start_read_async(
        &mut self,
        offset: u64,
        len: usize,
        dst: &mut AlignedHostBuf,
        slot: &mut NvmeAsyncSlot,
    ) -> Result<(), String> {
        let cap = dst.capacity();
        let ptr = dst.as_mut_ptr();
        // SAFETY: Caller guarantees `dst` and `slot` remain pinned and untouched until `wait_read_async`
        // or `cancel_and_drain_slots` finishes; `dst` owns `(ptr, cap)` page-aligned host memory.
        unsafe { self.start_read_raw_async(offset, len, ptr, cap, slot) }
    }

    /// Waits for an in-flight read on `slot` to finish, returning `(head_pad, req_len)` inside `dst`.
    pub fn wait_read_async(&self, slot: &mut NvmeAsyncSlot) -> Result<(usize, usize), String> {
        if !slot.pending {
            return Err("wait_read_async called on non-pending NvmeAsyncSlot".to_string());
        }
        slot.pending = false;
        #[cfg(windows)]
        let used_win_handle = {
            let u = slot.used_win_handle;
            slot.used_win_handle = false;
            u
        };

        if slot.req_len == 0 {
            return Ok((0, 0));
        }

        #[cfg(windows)]
        if used_win_handle {
            let dst_ptr = slot.dst_ptr;
            slot.dst_ptr = ptr::null_mut();
            let base_off = slot.read_off;
            let total_len = slot.aligned_len;
            if let Some(ref wh) = self.win_handle {
                if total_len > 0 && slot.need_bytes > 0 {
                    let mut done = 0usize;
                    loop {
                        let mut transferred: win_ffi::DWORD = 0;
                        // SAFETY: `wh.raw` and `slot.overlapped` belong to the in-flight/completed overlapped read.
                        let ok = unsafe {
                            win_ffi::GetOverlappedResult(
                                wh.raw,
                                slot.overlapped.as_mut() as *mut win_ffi::OVERLAPPED,
                                &mut transferred,
                                1,
                            )
                        };
                        if ok == 0 {
                            // SAFETY: Read thread-local Win32 error immediately after `GetOverlappedResult`.
                            let err = unsafe { win_ffi::GetLastError() };
                            if err == win_ffi::ERROR_HANDLE_EOF {
                                done = done.saturating_add(transferred as usize);
                                break;
                            }
                            return Err(format!(
                                "GetOverlappedResult failed (err={}, transferred={}, done={}, need={})",
                                err, transferred, done, slot.need_bytes
                            ));
                        }
                        if transferred == 0 {
                            break;
                        }
                        done = done.saturating_add(transferred as usize);
                        if done >= slot.need_bytes || done >= total_len || dst_ptr.is_null() {
                            break;
                        }
                        // Handle Win32 short overlapped reads by issuing continuation `ReadFile`s.
                        let rem = total_len - done;
                        let rem_u32 = u32::try_from(rem).map_err(|_| {
                            format!("NvmeDirectReader continuation length {} exceeds u32::MAX", rem)
                        })?;
                        let next_off = base_off.saturating_add(done as u64);
                        // SAFETY: `slot.event` is valid and `slot.overlapped` is uniquely owned by `slot` before reissuing `ReadFile`.
                        unsafe {
                            let _ = win_ffi::ResetEvent(slot.event);
                            slot.overlapped.Internal = 0;
                            slot.overlapped.InternalHigh = 0;
                            slot.overlapped.Offset = (next_off & 0xFFFF_FFFF) as u32;
                            slot.overlapped.OffsetHigh = (next_off >> 32) as u32;
                            slot.overlapped.hEvent = slot.event;
                        }
                        // SAFETY: `done < total_len` and `wh.raw` is a valid overlapped handle; buffer remains valid for `rem_u32` bytes.
                        let ok2 = unsafe {
                            win_ffi::ReadFile(
                                wh.raw,
                                dst_ptr.add(done) as *mut c_void,
                                rem_u32,
                                ptr::null_mut(),
                                slot.overlapped.as_mut() as *mut win_ffi::OVERLAPPED,
                            )
                        };
                        if ok2 == 0 {
                            // SAFETY: Read thread-local Win32 error immediately after `ReadFile`.
                            let err2 = unsafe { win_ffi::GetLastError() };
                            if err2 == win_ffi::ERROR_HANDLE_EOF {
                                break;
                            }
                            if err2 != win_ffi::ERROR_IO_PENDING {
                                return Err(format!(
                                    "NvmeDirectReader short-read continuation ReadFile failed (err={}, offset={}, rem={})",
                                    err2, next_off, rem_u32
                                ));
                            }
                        }
                    }
                    if done < slot.need_bytes {
                        return Err(format!(
                            "NvmeDirectReader short async/sync read: got {} bytes < need {} bytes (aligned={})",
                            done, slot.need_bytes, total_len
                        ));
                    }
                }
            }
        }

        Ok((slot.head_pad, slot.req_len))
    }

    /// Cancels any pending asynchronous OS I/O on `slots` (or marked in `in_flight`) and waits
    /// synchronously for kernel completion before host DMA buffers may be freed.
    pub fn cancel_and_drain_slots(
        &self,
        slots: &mut [NvmeAsyncSlot],
        mut in_flight: Option<&mut [bool]>,
    ) {
        for (idx, slot) in slots.iter_mut().enumerate() {
            let flagged = in_flight
                .as_ref()
                .and_then(|flags| flags.get(idx).copied())
                .unwrap_or(false);
            if !(flagged || slot.pending) {
                continue;
            }

            #[cfg(windows)]
            if slot.pending && slot.used_win_handle {
                if let Some(ref wh) = self.win_handle {
                    if !slot.sync_completed {
                        // SAFETY: `wh.raw` is a valid file handle owned by `self` and `slot.overlapped`
                        // remains pinned on the heap until `GetOverlappedResult(..., TRUE)` finishes.
                        unsafe {
                            let cancelled = win_ffi::CancelIoEx(
                                wh.raw,
                                slot.overlapped.as_mut() as *mut win_ffi::OVERLAPPED,
                            );
                            if cancelled == 0 {
                                let err = win_ffi::GetLastError();
                                // `ERROR_NOT_FOUND` means the I/O already completed before cancellation.
                                let _ = err == win_ffi::ERROR_NOT_FOUND;
                            }
                            let mut transferred: win_ffi::DWORD = 0;
                            let _ = win_ffi::GetOverlappedResult(
                                wh.raw,
                                slot.overlapped.as_mut() as *mut win_ffi::OVERLAPPED,
                                &mut transferred,
                                1,
                            );
                        }
                    } else if slot.aligned_len > 0 && slot.need_bytes > 0 {
                        let mut transferred: win_ffi::DWORD = 0;
                        // SAFETY: Drains the completed overlapped state before releasing buffers.
                        unsafe {
                            let _ = win_ffi::GetOverlappedResult(
                                wh.raw,
                                slot.overlapped.as_mut() as *mut win_ffi::OVERLAPPED,
                                &mut transferred,
                                1,
                            );
                        }
                    }
                }
            }

            slot.pending = false;
            #[cfg(windows)]
            {
                slot.sync_completed = false;
                slot.used_win_handle = false;
            }
            if let Some(ref mut flags) = in_flight {
                if let Some(flag) = flags.get_mut(idx) {
                    *flag = false;
                }
            }
        }
    }

    /// Reads `[offset .. offset + dst.len())` synchronously into arbitrary caller slice `dst`,
    /// using an internal 4096-byte aligned bounce buffer when unbuffered direct I/O is active.
    pub fn read_exact_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), String> {
        if dst.is_empty() {
            return Ok(());
        }
        let end = offset.checked_add(dst.len() as u64).ok_or_else(|| {
            format!(
                "NvmeDirectReader::read_exact_at offset overflow ({} + {})",
                offset,
                dst.len()
            )
        })?;
        if end > self.file_size {
            return Err(format!(
                "NvmeDirectReader::read_exact_at out of bounds ({} > file_size {})",
                end, self.file_size
            ));
        }
        let chunk_max = 16 * 1024 * 1024;
        let need_tmp = dst.len().min(chunk_max);
        let need_plus_guard = need_tmp
            .checked_add(NVME_SECTOR_BYTES * 2)
            .ok_or_else(|| "NvmeDirectReader::read_exact_at staging guard overflow".to_string())?;
        let req_cap = Self::checked_required_staging_bytes(offset, need_tmp)?.max(need_plus_guard);
        let mut staging = AlignedHostBuf::alloc(req_cap)?;
        let mut slot = NvmeAsyncSlot::new()?;

        let mut pos = 0usize;
        while pos < dst.len() {
            let chunk = (dst.len() - pos).min(chunk_max);
            let cur_off = offset
                .checked_add(pos as u64)
                .ok_or_else(|| "NvmeDirectReader::read_exact_at cursor overflow".to_string())?;
            // SAFETY: `staging` and `slot` live exclusively on this stack frame and are drained
            // synchronously by `wait_read_async` on the very next line before any reuse or drop.
            unsafe {
                self.start_read_async(cur_off, chunk, &mut staging, &mut slot)?;
            }
            let (head_pad, got) = self.wait_read_async(&mut slot)?;
            if got == 0 {
                return Err(format!(
                    "NvmeDirectReader::read_exact_at unexpected EOF at offset {} (remaining {})",
                    cur_off,
                    dst.len() - pos
                ));
            }
            dst[pos..pos + got].copy_from_slice(&staging.as_slice(head_pad + got)[head_pad..head_pad + got]);
            pos += got;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn nvme_direct_reader_arbitrary_offsets_and_async_overlap() {
        let mut path = std::env::temp_dir();
        let pid = std::process::id();
        path.push(format!("geru_nvme_dma_unit_{}.bin", pid));

        // Non-4K-multiple size (137_777 bytes) exercising sector rounding + tail EOF sector read.
        let total = 137_777usize;
        let expected: Vec<u8> = (0..total)
            .map(|i| ((i.wrapping_mul(31) ^ (i >> 5)) & 0xFF) as u8)
            .collect();
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&expected).unwrap();
            f.flush().unwrap();
        }

        let mut reader = NvmeDirectReader::open(&path).unwrap();
        assert_eq!(reader.file_size(), total as u64);

        // Unaligned arbitrary slices (head, middle crossing multiple 4K sectors, exact EOF tail)
        let spans = [
            (0usize, 13usize),
            (17usize, 5000usize),
            (4095usize, 8194usize),
            (total - 777, 777usize),
            (total - 4097, 4097usize),
        ];
        for (off, len) in spans {
            let mut got = vec![0u8; len];
            reader.read_exact_at(off as u64, &mut got).unwrap();
            assert_eq!(&got[..], &expected[off..off + len], "mismatch at ({}, {})", off, len);
        }

        // Overlapped multi-slot async pipeline read directly into two 4K-aligned buffers
        let mut buf0 = AlignedHostBuf::alloc(NvmeDirectReader::required_staging_bytes(513, 20000)).unwrap();
        let mut buf1 = AlignedHostBuf::alloc(NvmeDirectReader::required_staging_bytes(70111, 67666)).unwrap();
        let mut s0 = NvmeAsyncSlot::new().unwrap();
        let mut s1 = NvmeAsyncSlot::new().unwrap();

        // SAFETY: `buf0`/`buf1` and `s0`/`s1` outlive and remain untouched until `wait_read_async` below.
        unsafe {
            reader.start_read_async(513, 20000, &mut buf0, &mut s0).unwrap();
            reader.start_read_async(70111, 67666, &mut buf1, &mut s1).unwrap();
        }

        let (pad0, len0) = reader.wait_read_async(&mut s0).unwrap();
        assert_eq!(len0, 20000);
        assert_eq!(
            &buf0.as_slice(pad0 + len0)[pad0..pad0 + len0],
            &expected[513..20513]
        );

        let (pad1, len1) = reader.wait_read_async(&mut s1).unwrap();
        assert_eq!(len1, 67666);
        assert_eq!(
            &buf1.as_slice(pad1 + len1)[pad1..pad1 + len1],
            &expected[70111..total]
        );

        drop(reader);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn nvme_direct_reader_cancel_and_drain_before_buffer_drop() {
        let mut path = std::env::temp_dir();
        let pid = std::process::id();
        path.push(format!("geru_nvme_cancel_unit_{}.bin", pid));

        let total = 262_144usize;
        let payload = vec![0x5Au8; total];
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&payload).unwrap();
            f.flush().unwrap();
        }

        let mut reader = NvmeDirectReader::open(&path).unwrap();
        let mut buf0 = AlignedHostBuf::alloc(NvmeDirectReader::required_staging_bytes(0, 131_072)).unwrap();
        let mut buf1 =
            AlignedHostBuf::alloc(NvmeDirectReader::required_staging_bytes(131_072, 131_072)).unwrap();
        let mut slots = vec![NvmeAsyncSlot::new().unwrap(), NvmeAsyncSlot::new().unwrap()];
        let mut in_flight = vec![true, true];

        // SAFETY: `buf0`/`buf1` and `slots[0]`/`slots[1]` are drained via `cancel_and_drain_slots` below before dropping.
        unsafe {
            reader
                .start_read_async(0, 131_072, &mut buf0, &mut slots[0])
                .unwrap();
            reader
                .start_read_async(131_072, 131_072, &mut buf1, &mut slots[1])
                .unwrap();
        }
        assert!(slots.iter().all(|s| s.is_pending()));

        reader.cancel_and_drain_slots(&mut slots, Some(&mut in_flight));
        assert!(slots.iter().all(|s| !s.is_pending()));
        assert_eq!(in_flight, vec![false, false]);

        drop(buf0);
        drop(buf1);
        drop(slots);
        drop(reader);
        let _ = std::fs::remove_file(&path);
    }

    #[cfg(windows)]
    #[test]
    fn nvme_read_error_preserves_win_handle_for_pending_slots() {
        let mut path = std::env::temp_dir();
        path.push(format!("geru_nvme_err_keep_handle_{}.bin", std::process::id()));

        let total = 262_144usize;
        let expected: Vec<u8> = (0..total).map(|i| ((i * 17 + 3) & 0xFF) as u8).collect();
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&expected).unwrap();
            f.flush().unwrap();
        }

        let mut reader = NvmeDirectReader::open(&path).unwrap();
        assert!(reader.win_handle.is_some());

        let mut buf0 =
            AlignedHostBuf::alloc(NvmeDirectReader::required_staging_bytes(0, 131_072)).unwrap();
        let mut buf_ro =
            AlignedHostBuf::alloc(NvmeDirectReader::required_staging_bytes(131_072, 131_072))
                .unwrap();
        let mut s0 = NvmeAsyncSlot::new().unwrap();
        let mut s1 = NvmeAsyncSlot::new().unwrap();

        // SAFETY: `buf0` and `s0` remain pinned and untouched until `wait_read_async` completes below.
        unsafe {
            reader.start_read_async(0, 131_072, &mut buf0, &mut s0).unwrap();
        }

        let mut old_prot: win_ffi::DWORD = 0;
        let ok_vp = unsafe {
            win_ffi::VirtualProtect(
                buf_ro.as_mut_ptr() as *mut c_void,
                buf_ro.capacity(),
                win_ffi::PAGE_READONLY,
                &mut old_prot,
            )
        };
        assert_ne!(ok_vp, 0, "VirtualProtect(PAGE_READONLY) failed");

        // SAFETY: `buf_ro` and `s1` remain live on this frame for the synchronous error test.
        let err = unsafe { reader.start_read_async(131_072, 131_072, &mut buf_ro, &mut s1) };
        assert!(err.is_err(), "ReadFile into PAGE_READONLY buffer must return Err");
        assert!(
            reader.win_handle.is_some(),
            "ReadFile error must keep win_handle open for pending slots"
        );
        assert!(!s1.is_pending());

        let (pad0, len0) = reader.wait_read_async(&mut s0).unwrap();
        assert_eq!(len0, 131_072);
        assert_eq!(
            &buf0.as_slice(pad0 + len0)[pad0..pad0 + len0],
            &expected[0..131_072]
        );

        unsafe {
            let _ = win_ffi::VirtualProtect(
                buf_ro.as_mut_ptr() as *mut c_void,
                buf_ro.capacity(),
                old_prot,
                &mut old_prot,
            );
        }
        drop(reader);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn nvme_read_exact_at_rejects_overflow_and_oob_without_panicking() {
        let mut path = std::env::temp_dir();
        path.push(format!("geru_nvme_oob_unit_{}.bin", std::process::id()));
        std::fs::write(&path, &[0xABu8; 4096]).unwrap();

        let mut reader = NvmeDirectReader::open(&path).unwrap();
        let mut dst = [0u8; 32];
        assert!(reader.read_exact_at(u64::MAX - 8, &mut dst).is_err());
        assert!(reader.read_exact_at(4080, &mut dst).is_err());

        drop(reader);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn nvme_checked_required_staging_bytes_rejects_overflow() {
        assert!(NvmeDirectReader::checked_required_staging_bytes(u64::MAX - 16, 64).is_err());
        assert_eq!(NvmeDirectReader::checked_required_staging_bytes(0, 0), Ok(NVME_SECTOR_BYTES));
    }
}
