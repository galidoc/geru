// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Tier 1 (panic hook), Tier 2 (async-signal-safe OS crash handler), and
//! Tier 3 (exclusive privacy-safe diagnostic log `--log-file`) facilities.
//!
//! Global panic hooks and OS signal/SEH handlers are installed ONLY by
//! standalone CLI entrypoints via [`install_cli_crash_handlers`], never by the
//! `geru_rt` C-ABI library (`cdylib`).

#![deny(unsafe_op_in_unsafe_fn)]

use core::fmt::{self, Write as _};
use std::fs::{File, OpenOptions};
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{
    compiler_fence, AtomicBool, AtomicIsize, AtomicU16, AtomicU32, AtomicU64, AtomicU8, AtomicUsize,
    Ordering,
};
use std::sync::{Mutex, Once};
use std::time::Instant;

use serde::Serialize;

pub const BUILD_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const BUILD_GIT_SHA: &str = match option_env!("GERU_BUILD_GIT_SHA") {
    Some(s) => s,
    None => "unknown",
};
pub const BUILD_TARGET: &str = match option_env!("GERU_BUILD_TARGET") {
    Some(s) => s,
    None => "unknown",
};
pub const BUILD_PROFILE: &str = match option_env!("GERU_BUILD_PROFILE") {
    Some(s) => s,
    None => {
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }
    }
};

/// Maximum bytes written to a `--log-file` diagnostic log (256 KiB).
pub const MAX_LOG_BYTES: usize = 256 * 1024;
const LOG_TRUNCATION_MARKER: &str = "[truncated at 256 KiB]\n";

#[cfg(unix)]
const LOG_HANDLE_NONE: isize = -1;
#[cfg(not(unix))]
const LOG_HANDLE_NONE: isize = 0;

static BREADCRUMB_STAGE: AtomicU16 = AtomicU16::new(0);
static BREADCRUMB_LAYER: AtomicU16 = AtomicU16::new(0);
static BREADCRUMB_OP: AtomicU8 = AtomicU8::new(0);
static BREADCRUMB_BACKEND: AtomicU8 = AtomicU8::new(0);
static BREADCRUMB_ISA: AtomicU8 = AtomicU8::new(0);
static BREADCRUMB_MODE: AtomicU8 = AtomicU8::new(0);

static CPU_ISA_MASK: AtomicU16 = AtomicU16::new(0);
static MODEL_NUM_LAYERS: AtomicU32 = AtomicU32::new(0);
static MODEL_D_MODEL: AtomicU32 = AtomicU32::new(0);
static MODEL_SEQ_LEN: AtomicU32 = AtomicU32::new(0);
static MODEL_BATCH_SIZE: AtomicU32 = AtomicU32::new(0);
static MODEL_THREADS: AtomicU32 = AtomicU32::new(0);

static LOG_RAW_HANDLE: AtomicIsize = AtomicIsize::new(LOG_HANDLE_NONE);
static LOG_BYTES_WRITTEN: AtomicUsize = AtomicUsize::new(0);
static LOG_TRUNCATED: AtomicBool = AtomicBool::new(false);
static CRASH_OWNER_TID: AtomicU64 = AtomicU64::new(0);
static CRASH_REPORT_DONE: AtomicBool = AtomicBool::new(false);
static CLI_CRASH_HANDLERS_ONCE: Once = Once::new();

#[cfg(windows)]
static MAIN_MODULE_BASE: AtomicUsize = AtomicUsize::new(0);
#[cfg(windows)]
static MAIN_MODULE_SIZE: AtomicUsize = AtomicUsize::new(0);
#[cfg(unix)]
static MAIN_ADDR_REF: AtomicUsize = AtomicUsize::new(0);

/// Compile-time build provenance for `--doctor`, crash banners, and `--log-file`.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct BuildInfo {
    pub version: String,
    pub git_sha: String,
    pub target: String,
    pub profile: String,
}

/// Returns compile-time build metadata without embedding host paths or usernames.
pub fn build_info() -> BuildInfo {
    BuildInfo {
        version: BUILD_VERSION.to_string(),
        git_sha: BUILD_GIT_SHA.to_string(),
        target: BUILD_TARGET.to_string(),
        profile: BUILD_PROFILE.to_string(),
    }
}

/// Coarse runtime execution stages packed into `EXEC_BREADCRUMB`.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecStage {
    Startup = 0,
    Doctor = 1,
    OpenModel = 2,
    PlanResidency = 3,
    InitGpu = 4,
    Tokenize = 5,
    EmbedForward = 6,
    BatchForward = 7,
    LateChunkForward = 8,
    RerankForward = 9,
    LayerForward = 10,
    Pool = 11,
    Complete = 12,
}

impl ExecStage {
    pub const ALL: [ExecStage; 13] = [
        ExecStage::Startup,
        ExecStage::Doctor,
        ExecStage::OpenModel,
        ExecStage::PlanResidency,
        ExecStage::InitGpu,
        ExecStage::Tokenize,
        ExecStage::EmbedForward,
        ExecStage::BatchForward,
        ExecStage::LateChunkForward,
        ExecStage::RerankForward,
        ExecStage::LayerForward,
        ExecStage::Pool,
        ExecStage::Complete,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            ExecStage::Startup => "Startup",
            ExecStage::Doctor => "Doctor",
            ExecStage::OpenModel => "OpenModel",
            ExecStage::PlanResidency => "PlanResidency",
            ExecStage::InitGpu => "InitGpu",
            ExecStage::Tokenize => "Tokenize",
            ExecStage::EmbedForward => "EmbedForward",
            ExecStage::BatchForward => "BatchForward",
            ExecStage::LateChunkForward => "LateChunkForward",
            ExecStage::RerankForward => "RerankForward",
            ExecStage::LayerForward => "LayerForward",
            ExecStage::Pool => "Pool",
            ExecStage::Complete => "Complete",
        }
    }

    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            0 => Some(ExecStage::Startup),
            1 => Some(ExecStage::Doctor),
            2 => Some(ExecStage::OpenModel),
            3 => Some(ExecStage::PlanResidency),
            4 => Some(ExecStage::InitGpu),
            5 => Some(ExecStage::Tokenize),
            6 => Some(ExecStage::EmbedForward),
            7 => Some(ExecStage::BatchForward),
            8 => Some(ExecStage::LateChunkForward),
            9 => Some(ExecStage::RerankForward),
            10 => Some(ExecStage::LayerForward),
            11 => Some(ExecStage::Pool),
            12 => Some(ExecStage::Complete),
            _ => None,
        }
    }
}

/// Coarse per-operator execution breadcrumb within a layer or pass.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecOp {
    None = 0,
    RmsNorm = 1,
    QkvProj = 2,
    Rope = 3,
    GqaAttn = 4,
    AttnOut = 5,
    FfnNorm = 6,
    FfnGateUp = 7,
    FfnDown = 8,
    GpuSubmit = 9,
    MmapStream = 10,
    Pool = 11,
}

impl ExecOp {
    pub const ALL: [ExecOp; 12] = [
        ExecOp::None,
        ExecOp::RmsNorm,
        ExecOp::QkvProj,
        ExecOp::Rope,
        ExecOp::GqaAttn,
        ExecOp::AttnOut,
        ExecOp::FfnNorm,
        ExecOp::FfnGateUp,
        ExecOp::FfnDown,
        ExecOp::GpuSubmit,
        ExecOp::MmapStream,
        ExecOp::Pool,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            ExecOp::None => "none",
            ExecOp::RmsNorm => "rms_norm",
            ExecOp::QkvProj => "qkv_proj",
            ExecOp::Rope => "rope",
            ExecOp::GqaAttn => "gqa_attn",
            ExecOp::AttnOut => "attn_out",
            ExecOp::FfnNorm => "ffn_norm",
            ExecOp::FfnGateUp => "ffn_gate_up",
            ExecOp::FfnDown => "ffn_down",
            ExecOp::GpuSubmit => "gpu_submit",
            ExecOp::MmapStream => "mmap_stream",
            ExecOp::Pool => "pool",
        }
    }

    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => ExecOp::RmsNorm,
            2 => ExecOp::QkvProj,
            3 => ExecOp::Rope,
            4 => ExecOp::GqaAttn,
            5 => ExecOp::AttnOut,
            6 => ExecOp::FfnNorm,
            7 => ExecOp::FfnGateUp,
            8 => ExecOp::FfnDown,
            9 => ExecOp::GpuSubmit,
            10 => ExecOp::MmapStream,
            11 => ExecOp::Pool,
            _ => ExecOp::None,
        }
    }
}

/// Decoded lock-free execution breadcrumb snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BreadcrumbSnapshot {
    pub stage: ExecStage,
    pub stage_raw: u16,
    pub layer_idx: u16,
    pub op: ExecOp,
    pub backend_code: u8,
    pub isa_code: u8,
    pub mode_code: u8,
    pub isa_mask: u16,
    pub model_layers: u32,
    pub model_d_model: u32,
    pub seq_len: u32,
    pub batch_size: u32,
    pub threads: u32,
    pub backend: &'static str,
    pub isa_tier: &'static str,
    pub mode: &'static str,
}

const MASK_STAGE: u64 = 0x0000_0000_0000_FFFF;

/// Packs `(stage, layer_idx, backend_code, isa_code, mode_code, 0)` into a single `u64`.
#[inline]
pub const fn pack_breadcrumb(
    stage: ExecStage,
    layer_idx: u16,
    backend_code: u8,
    isa_code: u8,
    mode_code: u8,
) -> u64 {
    (stage as u16 as u64)
        | ((layer_idx as u64) << 16)
        | ((backend_code as u64) << 32)
        | ((isa_code as u64) << 40)
        | ((mode_code as u64) << 48)
}

/// Decodes a packed `u64` breadcrumb into a [`BreadcrumbSnapshot`].
#[inline]
pub const fn unpack_breadcrumb(raw: u64) -> BreadcrumbSnapshot {
    let stage_raw = (raw & MASK_STAGE) as u16;
    let stage = match ExecStage::from_u16(stage_raw) {
        Some(s) => s,
        None => ExecStage::Startup,
    };
    let layer_idx = ((raw >> 16) & 0xFFFF) as u16;
    let backend_code = ((raw >> 32) & 0xFF) as u8;
    let isa_code = ((raw >> 40) & 0xFF) as u8;
    let mode_code = ((raw >> 48) & 0xFF) as u8;
    BreadcrumbSnapshot {
        stage,
        stage_raw,
        layer_idx,
        op: ExecOp::None,
        backend_code,
        isa_code,
        mode_code,
        isa_mask: 0,
        model_layers: 0,
        model_d_model: 0,
        seq_len: 0,
        batch_size: 0,
        threads: 0,
        backend: decode_backend_code(backend_code),
        isa_tier: decode_isa_code(isa_code),
        mode: decode_mode_code(mode_code),
    }
}

pub const fn decode_backend_code(code: u8) -> &'static str {
    match code {
        1 => "CPU",
        2 => "CUDA",
        3 => "Vulkan",
        4 => "Auto",
        5 => "GPU",
        _ => "unknown",
    }
}

#[inline]
fn contains_ascii_ignore_case(haystack: &str, needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    let h = haystack.as_bytes();
    if h.len() < needle.len() {
        return false;
    }
    h.windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

pub fn encode_backend_str(s: &str) -> u8 {
    let trimmed = s.trim();
    if contains_ascii_ignore_case(trimmed, b"cuda") {
        2
    } else if contains_ascii_ignore_case(trimmed, b"vulkan") {
        3
    } else if trimmed.eq_ignore_ascii_case("cpu") {
        1
    } else if trimmed.eq_ignore_ascii_case("auto") {
        4
    } else if trimmed.eq_ignore_ascii_case("gpu") {
        5
    } else {
        0
    }
}

pub const fn decode_isa_code(code: u8) -> &'static str {
    match code {
        1 => "AVX-512 Primary",
        2 => "AVX2+FMA",
        3 => "AVX2+FMA (no F16C)",
        4 => "AArch64 NEON",
        5 => "Unsupported",
        6 => "Other",
        _ => "unknown",
    }
}

pub fn encode_isa_tier_str(s: &str) -> u8 {
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("unknown") {
        0
    } else if contains_ascii_ignore_case(trimmed, b"avx-512")
        || contains_ascii_ignore_case(trimmed, b"avx512")
    {
        1
    } else if contains_ascii_ignore_case(trimmed, b"no f16c") {
        3
    } else if contains_ascii_ignore_case(trimmed, b"avx2") {
        2
    } else if contains_ascii_ignore_case(trimmed, b"neon")
        || contains_ascii_ignore_case(trimmed, b"aarch64")
    {
        4
    } else if contains_ascii_ignore_case(trimmed, b"unsupported") {
        5
    } else {
        6
    }
}

pub const fn decode_mode_code(code: u8) -> &'static str {
    match code {
        1 => "doctor",
        2 => "embed",
        3 => "batch",
        4 => "late_chunk",
        5 => "rerank",
        _ => "unknown",
    }
}

pub fn encode_mode_str(s: &str) -> u8 {
    let trimmed = s.trim();
    if trimmed.eq_ignore_ascii_case("doctor") {
        1
    } else if trimmed.eq_ignore_ascii_case("embed") {
        2
    } else if trimmed.eq_ignore_ascii_case("batch") {
        3
    } else if trimmed.eq_ignore_ascii_case("late_chunk")
        || trimmed.eq_ignore_ascii_case("late-chunk")
    {
        4
    } else if trimmed.eq_ignore_ascii_case("rerank") {
        5
    } else {
        0
    }
}

/// Branchless, lock-free update of the coarse execution stage.
#[inline]
pub fn set_stage(stage: ExecStage) {
    BREADCRUMB_STAGE.store(stage as u16, Ordering::Relaxed);
}

/// Branchless, lock-free update of the current layer index (called once per layer loop header).
#[inline]
pub fn set_layer(layer_idx: u16) {
    BREADCRUMB_LAYER.store(layer_idx, Ordering::Relaxed);
}

/// Branchless, lock-free update of the coarse operator breadcrumb.
#[inline]
pub fn set_op(op: ExecOp) {
    BREADCRUMB_OP.store(op as u8, Ordering::Relaxed);
}

/// Lock-free update of the active or requested backend code.
#[inline]
pub fn set_backend_from_str(backend: &str) {
    BREADCRUMB_BACKEND.store(encode_backend_str(backend), Ordering::Relaxed);
}

/// Lock-free update of the detected CPU ISA tier code.
#[inline]
pub fn set_isa_tier_from_str(isa_tier: &str) {
    BREADCRUMB_ISA.store(encode_isa_tier_str(isa_tier), Ordering::Relaxed);
}

/// Lock-free update of the active CLI/engine execution mode.
#[inline]
pub fn set_mode_from_str(mode: &str) {
    BREADCRUMB_MODE.store(encode_mode_str(mode), Ordering::Relaxed);
}

/// Startup-only store of the 11-bit host CPU ISA feature mask.
#[inline]
pub fn set_cpu_isa_mask(mask: u16) {
    CPU_ISA_MASK.store(mask, Ordering::Relaxed);
}

/// Detects the 11-bit host x86-64 ISA feature bitmask without heap allocation.
pub fn detect_cpu_isa_mask() -> u16 {
    #[cfg(target_arch = "x86_64")]
    {
        let mut mask = 0u16;
        if crate::kernels::has_avx2() {
            mask |= 1 << 0;
        }
        if crate::kernels::has_fma() {
            mask |= 1 << 1;
        }
        if crate::kernels::has_f16c() {
            mask |= 1 << 2;
        }
        if crate::kernels::has_avxvnni() {
            mask |= 1 << 3;
        }
        if crate::kernels::has_avx512f() {
            mask |= 1 << 4;
        }
        if crate::kernels::has_avx512bw() {
            mask |= 1 << 5;
        }
        if crate::kernels::has_avx512dq() {
            mask |= 1 << 6;
        }
        if crate::kernels::has_avx512vl() {
            mask |= 1 << 7;
        }
        if crate::kernels::has_avx512vnni() {
            mask |= 1 << 8;
        }
        if crate::kernels::has_avx512bf16() {
            mask |= 1 << 9;
        }
        if crate::kernels::has_avx512vnni_vl() {
            mask |= 1 << 10;
        }
        mask
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

/// Formats an 11-bit CPU ISA mask into `w` without heap allocation.
pub fn format_isa_mask_into_buf<W: fmt::Write>(w: &mut W, mask: u16) {
    const ISA_FLAG_NAMES: [(u16, &str); 11] = [
        (1 << 0, "avx2"),
        (1 << 1, "fma"),
        (1 << 2, "f16c"),
        (1 << 3, "avx_vnni"),
        (1 << 4, "avx512f"),
        (1 << 5, "avx512bw"),
        (1 << 6, "avx512dq"),
        (1 << 7, "avx512vl"),
        (1 << 8, "avx512vnni"),
        (1 << 9, "avx512bf16"),
        (1 << 10, "avx512vnni_vl"),
    ];
    let mut wrote_any = false;
    for &(bit, name) in &ISA_FLAG_NAMES {
        if (mask & bit) != 0 {
            if wrote_any {
                let _ = w.write_str(",");
            }
            let _ = w.write_str(name);
            wrote_any = true;
        }
    }
    if !wrote_any {
        let _ = w.write_str("none");
    }
}

/// Model-open-only update of static model dimensions and worker thread count.
#[inline]
pub fn set_model_context(layers: usize, d_model: usize, threads: usize) {
    MODEL_NUM_LAYERS.store(layers.min(u32::MAX as usize) as u32, Ordering::Relaxed);
    MODEL_D_MODEL.store(d_model.min(u32::MAX as usize) as u32, Ordering::Relaxed);
    MODEL_THREADS.store(threads.min(u32::MAX as usize) as u32, Ordering::Relaxed);
}

/// Forward-pass-entry update of sequence length and batch size.
#[inline]
pub fn set_pass_dims(seq_len: usize, batch_size: usize) {
    MODEL_SEQ_LEN.store(seq_len.min(u32::MAX as usize) as u32, Ordering::Relaxed);
    MODEL_BATCH_SIZE.store(batch_size.min(u32::MAX as usize) as u32, Ordering::Relaxed);
}

/// Lock-free snapshot of the current execution breadcrumb and static runtime context.
#[inline]
pub fn snapshot_breadcrumb() -> BreadcrumbSnapshot {
    let stage_raw = BREADCRUMB_STAGE.load(Ordering::Relaxed);
    let stage = ExecStage::from_u16(stage_raw).unwrap_or(ExecStage::Startup);
    let layer_idx = BREADCRUMB_LAYER.load(Ordering::Relaxed);
    let op = ExecOp::from_u8(BREADCRUMB_OP.load(Ordering::Relaxed));
    let backend_code = BREADCRUMB_BACKEND.load(Ordering::Relaxed);
    let isa_code = BREADCRUMB_ISA.load(Ordering::Relaxed);
    let mode_code = BREADCRUMB_MODE.load(Ordering::Relaxed);
    BreadcrumbSnapshot {
        stage,
        stage_raw,
        layer_idx,
        op,
        backend_code,
        isa_code,
        mode_code,
        isa_mask: CPU_ISA_MASK.load(Ordering::Relaxed),
        model_layers: MODEL_NUM_LAYERS.load(Ordering::Relaxed),
        model_d_model: MODEL_D_MODEL.load(Ordering::Relaxed),
        seq_len: MODEL_SEQ_LEN.load(Ordering::Relaxed),
        batch_size: MODEL_BATCH_SIZE.load(Ordering::Relaxed),
        threads: MODEL_THREADS.load(Ordering::Relaxed),
        backend: decode_backend_code(backend_code),
        isa_tier: decode_isa_code(isa_code),
        mode: decode_mode_code(mode_code),
    }
}

/// Extracts only the final path component (splitting on `/` and `\`), sanitized for logs.
/// Returns `"<unknown>"` if empty or if no non-empty file component exists.
pub fn redact_path_to_basename(path: &str) -> String {
    let trimmed = path.trim_end_matches(|c| c == '/' || c == '\\');
    if trimmed.is_empty() {
        return "<unknown>".to_string();
    }
    let last = trimmed
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("");
    if last.is_empty() || (last.len() == 2 && last.as_bytes()[1] == b':') {
        return "<unknown>".to_string();
    }
    sanitize_log_value(last)
}

/// Collapses `\r` and `\n` to spaces and escapes control/ANSI/BiDi sequences via
/// `geru_format::sanitize_for_terminal` so untrusted text cannot forge log lines.
pub fn sanitize_log_value(s: &str) -> String {
    let mut collapsed = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch == '\r' || ch == '\n' {
            collapsed.push(' ');
        } else {
            collapsed.push(ch);
        }
    }
    geru_format::sanitize_for_terminal(&collapsed)
}

fn split_file_line_col(s: &str) -> (&str, &str) {
    let bytes = s.as_bytes();
    let mut idx = bytes.len();
    let mut splits = 0;
    while idx > 0 && splits < 2 {
        let mut d = idx;
        while d > 0 && bytes[d - 1].is_ascii_digit() {
            d -= 1;
        }
        if d < idx && d > 0 && bytes[d - 1] == b':' {
            idx = d - 1;
            splits += 1;
        } else {
            break;
        }
    }
    if splits > 0 {
        (&s[..idx], &s[idx..])
    } else {
        (s, "")
    }
}

fn is_path_span_boundary_before(prev: Option<char>) -> bool {
    match prev {
        None => true,
        Some(c) => {
            c.is_whitespace()
                || matches!(
                    c,
                    '\'' | '"' | '(' | '[' | '{' | '=' | '<' | ',' | ';' | ':'
                )
        }
    }
}

fn is_hard_path_terminator(c: char) -> bool {
    c == '\r'
        || c == '\n'
        || c == '\t'
        || c.is_control()
        || matches!(c, '\'' | '"' | ')' | ']' | '}' | '>' | ',' | ';')
}

fn is_posix_user_root_only(path_part: &str) -> bool {
    let trimmed = path_part.trim_end_matches('/');
    let parts: Vec<&str> = trimmed.split('/').filter(|p| !p.is_empty()).collect();
    parts.len() <= 2
        && parts
            .first()
            .is_some_and(|p| p.eq_ignore_ascii_case("home") || p.eq_ignore_ascii_case("users"))
}

fn is_windows_user_root_only(path_part: &str) -> bool {
    let trimmed = path_part.trim_end_matches(['\\', '/']);
    let parts: Vec<&str> = trimmed.split(['\\', '/']).filter(|p| !p.is_empty()).collect();
    parts.len() <= 3
        && parts.get(1).is_some_and(|p| p.eq_ignore_ascii_case("users"))
}

fn is_unc_root_only(unc_tail: &str) -> bool {
    let trimmed = unc_tail.trim_end_matches(['\\', '/']);
    let parts: Vec<&str> = trimmed.split(['\\', '/']).filter(|p| !p.is_empty()).collect();
    parts.len() <= 2
}

#[derive(Clone, Copy)]
enum InlinePathKind {
    WinDrive { strip_prefix: usize, primary_sep: char },
    PosixHome { strip_prefix: usize },
    Unc { strip_prefix: usize, primary_sep: char },
}

impl InlinePathKind {
    const fn strip_prefix(self) -> usize {
        match self {
            InlinePathKind::WinDrive { strip_prefix, .. }
            | InlinePathKind::PosixHome { strip_prefix }
            | InlinePathKind::Unc { strip_prefix, .. } => strip_prefix,
        }
    }

    const fn primary_sep(self) -> char {
        match self {
            InlinePathKind::WinDrive { primary_sep, .. }
            | InlinePathKind::Unc { primary_sep, .. } => primary_sep,
            InlinePathKind::PosixHome { .. } => '/',
        }
    }
}

fn is_win_drive_bytes(b: &[u8]) -> Option<char> {
    if b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && (b[2] == b'\\' || b[2] == b'/')
    {
        Some(b[2] as char)
    } else {
        None
    }
}

fn is_posix_home_bytes(b: &[u8]) -> bool {
    b.get(..6).is_some_and(|p| p.eq_ignore_ascii_case(b"/home/"))
        || b.get(..7).is_some_and(|p| p.eq_ignore_ascii_case(b"/users/"))
}

fn parse_unc_tail_sep(tail: &str) -> Option<char> {
    let mut chars = tail.chars();
    let first = chars.next()?;
    if first == '\\' || first == '/' || first == '?' || first == '.' || first.is_whitespace()
        || is_hard_path_terminator(first)
    {
        return None;
    }
    for ch in chars.by_ref() {
        if ch == '\\' || ch == '/' {
            let next = chars.next()?;
            if next == '\\'
                || next == '/'
                || next.is_whitespace()
                || is_hard_path_terminator(next)
            {
                return None;
            }
            return Some(ch);
        }
        if ch.is_whitespace() || is_hard_path_terminator(ch) {
            return None;
        }
    }
    None
}

fn match_inline_path_prefix(rest: &str) -> Option<InlinePathKind> {
    let b = rest.as_bytes();
    if b.get(..8).is_some_and(|p| p.eq_ignore_ascii_case(b"file:///")) {
        let after = &b[8..];
        if let Some(sep) = is_win_drive_bytes(after) {
            return Some(InlinePathKind::WinDrive {
                strip_prefix: 8,
                primary_sep: sep,
            });
        }
        if after.get(..5).is_some_and(|p| p.eq_ignore_ascii_case(b"home/"))
            || after.get(..6).is_some_and(|p| p.eq_ignore_ascii_case(b"users/"))
        {
            return Some(InlinePathKind::PosixHome { strip_prefix: 7 });
        }
        return None;
    }

    if rest.starts_with(r"\\?\") || rest.starts_with("//?/") {
        let after = &b[4..];
        if after.get(..4).is_some_and(|p| p.eq_ignore_ascii_case(b"unc\\") || p.eq_ignore_ascii_case(b"unc/")) {
            if let Some(sep) = parse_unc_tail_sep(&rest[8..]) {
                return Some(InlinePathKind::Unc {
                    strip_prefix: 8,
                    primary_sep: sep,
                });
            }
        }
        if let Some(sep) = is_win_drive_bytes(after) {
            return Some(InlinePathKind::WinDrive {
                strip_prefix: 4,
                primary_sep: sep,
            });
        }
        return None;
    }

    if let Some(unc_tail) = rest.strip_prefix(r"\\") {
        if let Some(sep) = parse_unc_tail_sep(unc_tail) {
            return Some(InlinePathKind::Unc {
                strip_prefix: 2,
                primary_sep: sep,
            });
        }
    }

    if let Some(sep) = is_win_drive_bytes(b) {
        return Some(InlinePathKind::WinDrive {
            strip_prefix: 0,
            primary_sep: sep,
        });
    }

    if is_posix_home_bytes(b) {
        return Some(InlinePathKind::PosixHome { strip_prefix: 0 });
    }

    None
}

fn can_continue_across_space(
    input: &str,
    start: usize,
    space_pos: usize,
    kind: InlinePathKind,
) -> bool {
    let primary_sep = kind.primary_sep();
    let tail = &input[space_pos..];
    let hard_end = tail
        .char_indices()
        .find(|&(_, c)| is_hard_path_terminator(c))
        .map_or(tail.len(), |(o, _)| o);
    let ahead = &tail[..hard_end];

    let mut space_count = 0usize;
    let mut prev_ch: Option<char> = None;
    for (rel, ch) in ahead.char_indices() {
        if ch == ' ' {
            space_count += 1;
            if space_count > 3 {
                break;
            }
            if match_inline_path_prefix(&ahead[rel + 1..]).is_some() {
                return false;
            }
        } else if ch == primary_sep {
            if prev_ch.is_some_and(|p| !p.is_whitespace()) {
                return true;
            }
            return false;
        } else if ch.is_whitespace() {
            break;
        }
        prev_ch = Some(ch);
    }

    // Handle unquoted `<user_home>\<First> <Last>` at end-of-line or before hard terminator
    // without swallowing normal lowercase prose like `<drive>:\<users_dir>\alice failed`.
    let current = &input[start + kind.strip_prefix()..space_pos];
    let is_depth2_user_root = match kind {
        InlinePathKind::WinDrive { .. } => {
            !current.ends_with(['\\', '/']) && {
                let parts: Vec<&str> = current.split(['\\', '/']).filter(|p| !p.is_empty()).collect();
                parts.len() == 3 && parts.get(1).is_some_and(|p| p.eq_ignore_ascii_case("users"))
            }
        }
        InlinePathKind::PosixHome { .. } => {
            !current.ends_with('/') && {
                let parts: Vec<&str> = current.split('/').filter(|p| !p.is_empty()).collect();
                parts.len() == 2
                    && parts
                        .first()
                        .is_some_and(|p| p.eq_ignore_ascii_case("home") || p.eq_ignore_ascii_case("users"))
            }
        }
        InlinePathKind::Unc { .. } => false,
    };

    if is_depth2_user_root {
        let after_space = &ahead[1..];
        let word_end = after_space
            .char_indices()
            .find(|&(_, c)| c.is_whitespace() || is_hard_path_terminator(c))
            .map_or(after_space.len(), |(o, _)| o);
        let word = &after_space[..word_end];
        let next_ch = after_space[word_end..].chars().next();
        if !word.is_empty()
            && word.as_bytes()[0].is_ascii_uppercase()
            && word
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
            && next_ch.is_none_or(is_hard_path_terminator)
        {
            return true;
        }
    }

    false
}

fn find_inline_path_span_end(
    input: &str,
    start: usize,
    prev: Option<char>,
    kind: InlinePathKind,
) -> usize {
    if let Some(q) = prev.filter(|&c| c == '\'' || c == '"') {
        return input[start..]
            .char_indices()
            .find(|&(_, ch)| ch == q || ch == '\r' || ch == '\n' || ch.is_control())
            .map_or(input.len(), |(off, _)| start + off);
    }

    for (rel, ch) in input[start..].char_indices() {
        if is_hard_path_terminator(ch) {
            return start + rel;
        }
        if ch == ' ' {
            if !can_continue_across_space(input, start, start + rel, kind) {
                return start + rel;
            }
        } else if ch.is_whitespace() {
            return start + rel;
        }
    }
    input.len()
}

/// Scans arbitrary text for inline Windows drive paths, UNC paths, `file://` URIs, or POSIX
/// home paths (including paths with spaces) and redacts them to basenames (or `<redacted>`
/// when only a user-home or UNC share root is present), preserving `:line:col`.
pub fn redact_inline_user_paths(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;

    while i < input.len() {
        let prev = if i == 0 {
            None
        } else {
            input[..i].chars().next_back()
        };
        let rest = &input[i..];

        if is_path_span_boundary_before(prev) {
            if let Some(kind) = match_inline_path_prefix(rest) {
                let span_end = find_inline_path_span_end(input, i, prev, kind);
                let span = &input[i..span_end];
                let underlying = &span[kind.strip_prefix()..];
                let (path_part, line_col) = split_file_line_col(underlying);
                let root_only = match kind {
                    InlinePathKind::PosixHome { .. } => is_posix_user_root_only(path_part),
                    InlinePathKind::WinDrive { .. } => is_windows_user_root_only(path_part),
                    InlinePathKind::Unc { .. } => is_unc_root_only(path_part),
                };
                if root_only {
                    out.push_str("<redacted>");
                    out.push_str(line_col);
                } else {
                    out.push_str(&redact_path_to_basename(path_part));
                    out.push_str(line_col);
                }
                i = span_end;
                continue;
            }
        }

        let ch = rest.chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

/// Redacts host paths line-by-line inside captured Rust backtraces (`at <path>:<line>:<col>`
/// and inline user-home path spans), preserving `<line>:<col>` suffixes.
pub fn redact_backtrace_paths(bt_str: &str) -> String {
    let mut out = String::with_capacity(bt_str.len());
    for (idx, line) in bt_str.split('\n').enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let line_no_cr = line.strip_suffix('\r').unwrap_or(line);
        let trimmed = line_no_cr.trim_start();
        let indent_len = line_no_cr.len() - trimmed.len();
        if let Some(after_at) = trimmed.strip_prefix("at ") {
            let (file_part, line_col) = split_file_line_col(after_at.trim());
            out.push_str(&line_no_cr[..indent_len]);
            out.push_str("at ");
            out.push_str(&redact_path_to_basename(file_part));
            out.push_str(line_col);
        } else {
            out.push_str(&redact_inline_user_paths(line_no_cr));
        }
    }
    out
}

fn push_path_variants_for_redaction(
    p: &Path,
    replacement: &str,
    pairs: &mut Vec<(String, String)>,
) {
    let native = p.to_string_lossy().into_owned();
    let mut candidates = Vec::with_capacity(4);
    if native.len() > 3 {
        candidates.push(native.clone());
    }
    let stripped = native
        .strip_prefix(r"\\?\")
        .or_else(|| native.strip_prefix("//?/"));
    if let Some(s) = stripped {
        if s.len() > 3 {
            candidates.push(s.to_string());
        }
    }
    for c in candidates {
        let fwd = c.replace('\\', "/");
        pairs.push((c, replacement.to_string()));
        if fwd.len() > 3 {
            pairs.push((fwd, replacement.to_string()));
        }
    }
}

fn replace_path_needle(text: &str, needle: &str, replacement: &str) -> String {
    if needle.is_empty() {
        return text.to_string();
    }
    #[cfg(windows)]
    {
        let text_lower = text.to_ascii_lowercase();
        let needle_lower = needle.to_ascii_lowercase();
        let mut out = String::with_capacity(text.len());
        let mut pos = 0usize;
        while let Some(rel) = text_lower[pos..].find(&needle_lower) {
            let match_start = pos + rel;
            let match_end = match_start + needle.len();
            if !text.is_char_boundary(match_start) || !text.is_char_boundary(match_end) {
                break;
            }
            out.push_str(&text[pos..match_start]);
            out.push_str(replacement);
            pos = match_end;
        }
        out.push_str(&text[pos..]);
        out
    }
    #[cfg(not(windows))]
    {
        text.replace(needle, replacement)
    }
}

/// Redacts `candidate_paths`, their lexically normalized/canonicalized forms, and all
/// ancestor directory prefixes (`len > 3`) from error strings, plus any remaining inline
/// user-home paths, without modifying `redact_path_to_basename` semantics.
pub fn redact_error_paths(msg: &str, candidate_paths: &[&str]) -> String {
    let mut pairs: Vec<(String, String)> = Vec::new();
    for &raw_str in candidate_paths {
        if raw_str.trim().is_empty() {
            continue;
        }
        let base = redact_path_to_basename(raw_str);
        let raw_path = Path::new(raw_str);
        let norm_path: PathBuf = raw_path.components().collect();

        let mut roots = vec![raw_path.to_path_buf(), norm_path];
        if let Ok(canon) = std::fs::canonicalize(raw_path) {
            roots.push(canon);
        }

        for root in roots {
            push_path_variants_for_redaction(&root, &base, &mut pairs);
            for anc in root.ancestors().skip(1) {
                if anc.as_os_str().len() > 3 {
                    push_path_variants_for_redaction(anc, "<redacted>", &mut pairs);
                }
            }
        }
    }

    // Sort longest-first so full file paths map to basename before directory ancestors map to `<redacted>`.
    pairs.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
    pairs.dedup_by(|a, b| a.0 == b.0);

    let mut out = msg.to_string();
    for (needle, repl) in &pairs {
        out = replace_path_needle(&out, needle, repl);
    }
    redact_inline_user_paths(&out)
}

fn redact_panic_file(file: &str) -> String {
    let norm = file.replace('\\', "/");
    for marker in ["/src/", "/crates/", "/tests/", "/tools/"] {
        if let Some(idx) = norm.rfind(marker) {
            return sanitize_log_value(&norm[idx + 1..]);
        }
    }
    let is_abs = norm.starts_with('/')
        || (norm.len() >= 2 && norm.as_bytes()[1] == b':' && norm.as_bytes()[0].is_ascii_alphabetic());
    if is_abs {
        redact_path_to_basename(&norm)
    } else {
        sanitize_log_value(&norm)
    }
}

/// Fixed-capacity UTF-8 stack buffer implementing `core::fmt::Write` with zero heap allocation
/// and panic-free truncation on overflow (safe inside async-signal-safe OS crash handlers).
pub struct StackBuf<const N: usize> {
    buf: [u8; N],
    len: usize,
    truncated: bool,
}

impl<const N: usize> StackBuf<N> {
    pub const fn new() -> Self {
        Self {
            buf: [0u8; N],
            len: 0,
            truncated: false,
        }
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }

    pub fn is_truncated(&self) -> bool {
        self.truncated
    }
}

impl<const N: usize> Default for StackBuf<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> fmt::Write for StackBuf<N> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        if self.truncated {
            return Ok(());
        }
        let avail = N.saturating_sub(self.len);
        if s.len() <= avail {
            self.buf[self.len..self.len + s.len()].copy_from_slice(s.as_bytes());
            self.len += s.len();
            return Ok(());
        }
        // Truncate strictly at a valid UTF-8 scalar boundary.
        let mut copy_len = avail;
        while copy_len > 0 && !s.is_char_boundary(copy_len) {
            copy_len -= 1;
        }
        if copy_len > 0 {
            self.buf[self.len..self.len + copy_len].copy_from_slice(&s.as_bytes()[..copy_len]);
            self.len += copy_len;
        }
        self.truncated = true;
        Ok(())
    }
}

/// Structured low-level fault metadata passed to [`format_crash_signal_report`].
pub struct CrashSignalDetails<'a> {
    pub signal_name: &'a str,
    pub code_val: u64,
    pub code_hint: &'a str,
    pub rip: usize,
    pub base_addr: usize,
    pub base_size: usize,
    pub mem_addr: Option<usize>,
    pub access_kind: Option<&'static str>,
    pub ntstatus: Option<u32>,
    pub opcode_bytes: &'a [u8],
    pub stack_frames: &'a [usize],
}

#[inline]
const fn is_in_main_module(addr: usize, base_addr: usize, base_size: usize) -> bool {
    base_addr != 0 && addr >= base_addr && (base_size == 0 || (addr - base_addr) < base_size)
}

/// Returns the maximum safe byte count `[1..=16]` readable from `rip` without crossing a 4 KiB page boundary.
#[inline]
pub const fn opcode_read_len_within_page(rip: usize) -> usize {
    let rem = 4096usize - (rip & 0xFFF);
    if rem < 16 {
        rem
    } else {
        16
    }
}

/// Safely reads up to 16 opcode bytes starting at `rip` within a single 4 KiB page.
///
/// # Safety
/// Must ONLY be called synchronously from a faulting-thread handler for `SIGILL` /
/// `EXCEPTION_ILLEGAL_INSTRUCTION` / `EXCEPTION_PRIV_INSTRUCTION` after verifying `rip >= 0x10000`.
#[cfg(any(unix, windows))]
unsafe fn read_faulting_opcode_bytes(
    rip: usize,
    base_addr: usize,
    enforce_above_base: bool,
    out: &mut [u8; 16],
) -> usize {
    if rip < 0x10000 {
        return 0;
    }
    if enforce_above_base && (base_addr == 0 || rip < base_addr) {
        return 0;
    }
    let n = opcode_read_len_within_page(rip);
    let ptr = rip as *const u8;
    for i in 0..n {
        // SAFETY: `rip >= 0x10000` is the faulting executable PC, and `i < n` stays strictly
        // inside the same 4 KiB page as `rip`.
        out[i] = unsafe { core::ptr::read_volatile(ptr.add(i)) };
    }
    n
}

/// Pure stack-allocated formatter for Phase 2 supplemental crash details (`opcode_hex`, `stack_rvas`).
pub fn format_crash_details_append<const N: usize>(
    buf: &mut StackBuf<N>,
    opcode_bytes: &[u8],
    stack_frames: &[usize],
    base_addr: usize,
    base_size: usize,
) {
    if !opcode_bytes.is_empty() {
        let _ = write!(buf, "opcode_hex :");
        for &b in opcode_bytes.iter().take(16) {
            let _ = write!(buf, " {b:02x}");
        }
        let _ = writeln!(buf);
    }
    if !stack_frames.is_empty() {
        let _ = write!(buf, "stack_rvas :");
        for &addr in stack_frames.iter().take(16) {
            if is_in_main_module(addr, base_addr, base_size) {
                let _ = write!(buf, " rva=0x{:x}", addr - base_addr);
            } else {
                let _ = write!(buf, " ext");
            }
        }
        let _ = writeln!(buf);
    }
}

/// Pure stack-allocated formatter for Tier 2 OS signal / SEH crash banners.
#[allow(clippy::too_many_arguments)]
pub fn format_crash_signal_report<const N: usize>(
    buf: &mut StackBuf<N>,
    details: &CrashSignalDetails<'_>,
    bc: BreadcrumbSnapshot,
    version: &str,
    git_sha: &str,
    target: &str,
    profile: &str,
) {
    let _ = writeln!(buf, "\n=== GERu CRASH REPORT (SIGNAL) ===");
    let _ = writeln!(buf, "build      : geru {version} ({git_sha}, {target}, {profile})");
    let _ = writeln!(buf, "os_arch    : {}/{}", std::env::consts::OS, std::env::consts::ARCH);
    let _ = writeln!(
        buf,
        "signal     : {} (code=0x{:x}, {})",
        details.signal_name, details.code_val, details.code_hint
    );
    let _ = writeln!(buf, "rip        : 0x{:016x}", details.rip);
    let _ = writeln!(buf, "module_base: 0x{:016x}", details.base_addr);
    let _ = writeln!(buf, "base_size  : 0x{:x}", details.base_size);
    if details.rip != 0 && details.base_addr != 0 {
        if let Some(rva) = details.rip.checked_sub(details.base_addr) {
            if details.base_size == 0 || rva < details.base_size {
                let _ = writeln!(buf, "module_rva : 0x{rva:016x}");
            } else {
                let _ = writeln!(buf, "module_rva : n/a (outside main module)");
            }
        } else {
            let _ = writeln!(buf, "module_rva : n/a (rip < base_addr)");
        }
    } else {
        let _ = writeln!(buf, "module_rva : n/a");
    }
    if let Some(mem_addr) = details.mem_addr {
        let _ = writeln!(buf, "mem_addr   : 0x{mem_addr:016x}");
    }
    if let Some(kind) = details.access_kind {
        let _ = writeln!(buf, "access_kind: {kind}");
    }
    if let Some(st) = details.ntstatus {
        let _ = writeln!(buf, "ntstatus   : 0x{st:08x}");
    }
    format_crash_details_append(
        buf,
        details.opcode_bytes,
        details.stack_frames,
        details.base_addr,
        details.base_size,
    );
    let _ = writeln!(
        buf,
        "breadcrumb : isa={} backend={} mode={} last_stage={} last_layer={} op={}",
        bc.isa_tier,
        bc.backend,
        bc.mode,
        bc.stage.as_str(),
        bc.layer_idx,
        bc.op.as_str()
    );
    let _ = write!(buf, "isa_mask   : 0x{:04x} (", bc.isa_mask);
    format_isa_mask_into_buf(buf, bc.isa_mask);
    let _ = writeln!(buf, ")");
    let _ = writeln!(
        buf,
        "model      : L{}xD{} seq={} batch={} threads={}",
        bc.model_layers, bc.model_d_model, bc.seq_len, bc.batch_size, bc.threads
    );
    let _ = writeln!(
        buf,
        "report_bug : Re-run with `--log-file geru-debug.log` and attach `geru --doctor --self-test --json > geru-doctor.json`."
    );
    let _ = writeln!(buf, "==================================");
}

/// Pure formatter for Tier 1 Rust panic crash banners.
pub fn format_panic_report(
    location: &str,
    message: &str,
    backtrace_text: Option<&str>,
    bc: BreadcrumbSnapshot,
    bi: &BuildInfo,
) -> String {
    let mut out = String::with_capacity(1024);
    let _ = writeln!(out, "\n=== GERu CRASH REPORT (PANIC) ===");
    let _ = writeln!(
        out,
        "build      : geru {} ({}, {}, {})",
        sanitize_log_value(&bi.version),
        sanitize_log_value(&bi.git_sha),
        sanitize_log_value(&bi.target),
        sanitize_log_value(&bi.profile)
    );
    let _ = writeln!(
        out,
        "os_arch    : {}/{}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    let _ = writeln!(
        out,
        "breadcrumb : isa={} backend={} mode={} last_stage={} last_layer={} op={}",
        bc.isa_tier,
        bc.backend,
        bc.mode,
        bc.stage.as_str(),
        bc.layer_idx,
        bc.op.as_str()
    );
    let _ = write!(out, "isa_mask   : 0x{:04x} (", bc.isa_mask);
    format_isa_mask_into_buf(&mut out, bc.isa_mask);
    let _ = writeln!(out, ")");
    let _ = writeln!(
        out,
        "model      : L{}xD{} seq={} batch={} threads={}",
        bc.model_layers, bc.model_d_model, bc.seq_len, bc.batch_size, bc.threads
    );
    let redacted_loc = redact_inline_user_paths(location);
    let _ = writeln!(out, "location   : {}", sanitize_log_value(&redacted_loc));
    let redacted_msg = redact_inline_user_paths(message);
    let _ = writeln!(out, "message    : {}", sanitize_log_value(&redacted_msg));
    match backtrace_text {
        Some(bt) if !bt.trim().is_empty() => {
            let redacted_bt = redact_backtrace_paths(bt);
            let _ = writeln!(out, "backtrace  :");
            for line in redacted_bt.trim_end().split('\n') {
                let _ = writeln!(out, "{}", sanitize_log_value(line));
            }
        }
        _ => {
            let _ = writeln!(
                out,
                "backtrace  : disabled (Re-run with RUST_BACKTRACE=1 for a Rust stack trace)"
            );
        }
    }
    let _ = writeln!(
        out,
        "report_bug : Please run `geru --doctor --self-test --json > geru-doctor.json`\n             and attach it with this banner (and `--log-file geru-debug.log` if reproducible)."
    );
    let _ = writeln!(out, "=================================");
    out
}

/// Exclusively creates a new diagnostic log file at `path` (`CREATE_NEW` / `O_EXCL`,
/// `0o600` on Unix), rejecting empty/directory paths, pre-existing files, symlinks,
/// NTFS junctions, and ancestor symlinks.
pub fn open_exclusive_log_file(path: &Path) -> io::Result<File> {
    let raw_bytes = path.as_os_str().as_encoded_bytes();
    if raw_bytes.is_empty()
        || raw_bytes.ends_with(b"/")
        || raw_bytes.ends_with(b"\\")
        || raw_bytes.ends_with(b"/.")
        || raw_bytes.ends_with(b"\\.")
        || path == Path::new(".")
        || path == Path::new("..")
        || path.file_name().is_none()
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "diagnostic log path must point to a file, not a directory or empty path",
        ));
    }

    let norm: PathBuf = path.components().collect();
    if norm.file_name().is_none() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "diagnostic log path has no valid file name",
        ));
    }

    geru_format::fs_guard::reject_if_symlink(&norm)?;
    if let Some(parent) = norm.parent() {
        if !parent.as_os_str().is_empty() {
            geru_format::fs_guard::reject_ancestor_symlinks(parent)?;
        }
    }

    match std::fs::symlink_metadata(&norm) {
        Ok(meta) => {
            if meta.is_dir() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "diagnostic log path points to an existing directory",
                ));
            }
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "diagnostic log file already exists (refusing to overwrite)",
            ));
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }

    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(&norm)
}

struct DiagnosticLogInner {
    file: Option<File>,
    bytes_written: usize,
    truncated: bool,
    raw_handle: isize,
    owns_global_handle: bool,
    created_at: Instant,
}

/// Bounded (256 KiB), privacy-safe, no-clobber diagnostic log (`--log-file`).
pub struct DiagnosticLog {
    inner: Mutex<DiagnosticLogInner>,
}

impl DiagnosticLog {
    /// Exclusively creates `path` and registers its raw OS handle for crash-time writes
    /// if no other global log handle is currently registered.
    pub fn create(path: &Path) -> io::Result<Self> {
        let file = open_exclusive_log_file(path)?;

        #[cfg(unix)]
        let raw_handle = {
            use std::os::unix::io::AsRawFd;
            file.as_raw_fd() as isize
        };
        #[cfg(windows)]
        let raw_handle = {
            use std::os::windows::io::AsRawHandle;
            file.as_raw_handle() as isize
        };
        #[cfg(not(any(unix, windows)))]
        let raw_handle = 0isize;

        let owns_global_handle = raw_handle != LOG_HANDLE_NONE
            && LOG_RAW_HANDLE
                .compare_exchange(
                    LOG_HANDLE_NONE,
                    raw_handle,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok();
        if owns_global_handle {
            LOG_BYTES_WRITTEN.store(0, Ordering::Release);
            LOG_TRUNCATED.store(false, Ordering::Release);
        }

        Ok(Self {
            inner: Mutex::new(DiagnosticLogInner {
                file: Some(file),
                bytes_written: 0,
                truncated: false,
                raw_handle,
                owns_global_handle,
                created_at: Instant::now(),
            }),
        })
    }

    fn write_bounded(&self, line: &str) {
        let Ok(mut inner) = self.inner.lock() else {
            return;
        };
        if inner.truncated || line.is_empty() {
            return;
        }
        let bytes = line.as_bytes();
        let owns_global = inner.owns_global_handle;
        if owns_global {
            let outcome = try_reserve_global_log_write(bytes);
            let Some(ref mut file) = inner.file else {
                return;
            };
            match outcome {
                LogReserve::Full => {
                    let _ = file.write_all(bytes);
                }
                LogReserve::Partial {
                    prefix_len,
                    emit_marker,
                } => {
                    if prefix_len > 0 {
                        let _ = file.write_all(&bytes[..prefix_len]);
                    }
                    if emit_marker {
                        let _ = file.write_all(LOG_TRUNCATION_MARKER.as_bytes());
                    }
                    inner.truncated = true;
                }
                LogReserve::Exhausted { emit_marker } => {
                    if emit_marker {
                        let _ = file.write_all(LOG_TRUNCATION_MARKER.as_bytes());
                    }
                    inner.truncated = true;
                }
            }
            return;
        }

        let effective_limit = MAX_LOG_BYTES.saturating_sub(LOG_TRUNCATION_MARKER.len());
        let cur = inner.bytes_written;
        if cur.saturating_add(bytes.len()) <= effective_limit {
            let Some(ref mut file) = inner.file else {
                return;
            };
            if file.write_all(bytes).is_ok() {
                inner.bytes_written = cur + bytes.len();
            }
        } else {
            let avail = effective_limit.saturating_sub(cur);
            let safe_len = utf8_prefix_len(bytes, avail);
            if let Some(ref mut file) = inner.file {
                if safe_len > 0 {
                    let _ = file.write_all(&bytes[..safe_len]);
                }
                let _ = file.write_all(LOG_TRUNCATION_MARKER.as_bytes());
            }
            inner.bytes_written = MAX_LOG_BYTES;
            inner.truncated = true;
        }
    }

    /// Writes the initial hardware, environment, build, and redacted-configuration header.
    #[allow(clippy::too_many_arguments)]
    pub fn write_header(
        &self,
        mode: &str,
        isa_tier: &str,
        device_pref: &str,
        model_path: Option<&str>,
        threads: Option<usize>,
        max_ram_mb: Option<u64>,
        max_vram_mb: Option<u64>,
        mrl_dim: Option<usize>,
    ) {
        const ALLOWED_ENV_KEYS: [&str; 9] = [
            "GERU_DEVICE",
            "GERU_MAX_RAM_MB",
            "GERU_MAX_VRAM_MB",
            "GERU_ROWQ8",
            "GERU_BF16_ATTN",
            "GERU_DISABLE_AVX512",
            "GERU_STREAM_SLOTS",
            "GERU_GPU_VERBOSE",
            "GERU_F16_REQUANT",
        ];

        let bi = build_info();
        let model_base = model_path
            .map(redact_path_to_basename)
            .unwrap_or_else(|| "none".to_string());
        let threads_str = threads
            .map(|t| t.to_string())
            .unwrap_or_else(|| "auto".to_string());
        let ram_str = max_ram_mb
            .map(|m| format!("{m}MiB"))
            .unwrap_or_else(|| "auto".to_string());
        let vram_str = max_vram_mb
            .map(|m| format!("{m}MiB"))
            .unwrap_or_else(|| "auto".to_string());
        let mrl_str = mrl_dim
            .map(|d| d.to_string())
            .unwrap_or_else(|| "full".to_string());

        let cpu_brand = sanitize_log_value(&redact_inline_user_paths(
            &crate::telemetry::detect_cpu_brand_string(),
        ));
        let isa_mask = detect_cpu_isa_mask();
        let mut isa_flags = String::new();
        format_isa_mask_into_buf(&mut isa_flags, isa_mask);
        let logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1);
        let (_, phys_raw) = crate::doctor::detect_cpu_topology(logical);
        let phys = phys_raw.max(1).min(logical);
        let (ram_avail_gib, ram_total_gib) = probe_host_ram_gib();

        let mut env_line = String::from("[geru] stage=env");
        let mut any_env = false;
        for key in ALLOWED_ENV_KEYS {
            if let Ok(val) = std::env::var(key) {
                let trimmed = val.trim();
                if !trimmed.is_empty() {
                    let safe_val = sanitize_log_value(&redact_inline_user_paths(trimmed));
                    let _ = write!(env_line, " {key}={safe_val}");
                    any_env = true;
                }
            }
        }
        if !any_env {
            env_line.push_str(" active=none");
        }

        let header = format!(
            "# GERu Diagnostic Log (privacy-safe: prompts/docs omitted, paths redacted to basenames)\n\
             [geru] stage=header version={} git_sha={} target={} profile={} os={} arch={} isa_tier={}\n\
             [geru] stage=hw cpu_brand={} isa_mask=0x{:04x} ({}) cores={}/{} ram_avail_gib={:.2} ram_total_gib={:.2}\n\
             {}\n\
             [geru] stage=config mode={} device={} model={} threads={} max_ram={} max_vram={} mrl={}\n",
            sanitize_log_value(&bi.version),
            sanitize_log_value(&bi.git_sha),
            sanitize_log_value(&bi.target),
            sanitize_log_value(&bi.profile),
            std::env::consts::OS,
            std::env::consts::ARCH,
            sanitize_log_value(isa_tier),
            cpu_brand,
            isa_mask,
            isa_flags,
            phys,
            logical,
            ram_avail_gib,
            ram_total_gib,
            env_line,
            sanitize_log_value(mode),
            sanitize_log_value(device_pref),
            model_base,
            threads_str,
            ram_str,
            vram_str,
            mrl_str,
        );
        self.write_bounded(&header);
    }

    /// Appends a sanitized coarse milestone event (`stage` + `kv`).
    pub fn log_event(&self, stage: &str, kv: &str) {
        let elapsed_ms = self
            .inner
            .lock()
            .map(|g| g.created_at.elapsed().as_millis())
            .unwrap_or(0);
        let s = sanitize_log_value(stage);
        let k = sanitize_log_value(kv);
        let line = if k.is_empty() {
            format!("[geru] t_ms={elapsed_ms} stage={s}\n")
        } else {
            format!("[geru] t_ms={elapsed_ms} stage={s} {k}\n")
        };
        self.write_bounded(&line);
    }

    /// Flushes, unregisters the raw crash-time handle, and closes the log file.
    pub fn finish(self) {
        drop(self);
    }

    /// Best-effort raw-handle crash write used by the Tier 1 panic hook without acquiring locks.
    pub fn write_crash_block_best_effort(text: &str) {
        let raw = LOG_RAW_HANDLE.load(Ordering::Acquire);
        write_signal_banner_to_log_handle(raw, text.as_bytes());
    }
}

#[derive(Clone, Copy)]
enum LogReserve {
    Full,
    Partial { prefix_len: usize, emit_marker: bool },
    Exhausted { emit_marker: bool },
}

fn utf8_prefix_len(data: &[u8], max_len: usize) -> usize {
    let mut n = max_len.min(data.len());
    if let Ok(s) = core::str::from_utf8(data) {
        while n > 0 && !s.is_char_boundary(n) {
            n -= 1;
        }
        return n;
    }
    while n > 0 && (data[n - 1] & 0b1100_0000) == 0b1000_0000 {
        n -= 1;
    }
    if n > 0 && data[n - 1] >= 0b1000_0000 {
        n -= 1;
    }
    n
}

fn try_reserve_global_log_write(data: &[u8]) -> LogReserve {
    if LOG_TRUNCATED.load(Ordering::Acquire) {
        return LogReserve::Exhausted { emit_marker: false };
    }
    let effective_limit = MAX_LOG_BYTES.saturating_sub(LOG_TRUNCATION_MARKER.len());
    let mut cur = LOG_BYTES_WRITTEN.load(Ordering::Acquire);
    loop {
        if LOG_TRUNCATED.load(Ordering::Acquire) || cur >= effective_limit {
            let emit_marker = !LOG_TRUNCATED.swap(true, Ordering::AcqRel);
            return LogReserve::Exhausted { emit_marker };
        }
        if cur.saturating_add(data.len()) <= effective_limit {
            match LOG_BYTES_WRITTEN.compare_exchange_weak(
                cur,
                cur + data.len(),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return LogReserve::Full,
                Err(observed) => cur = observed,
            }
        } else {
            let avail = effective_limit - cur;
            let safe_len = utf8_prefix_len(data, avail);
            // Reserve up to `effective_limit` so no smaller concurrent write can race into any
            // leftover UTF-8 alignment padding bytes before `LOG_TRUNCATED` is set.
            match LOG_BYTES_WRITTEN.compare_exchange_weak(
                cur,
                effective_limit,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    let emit_marker = !LOG_TRUNCATED.swap(true, Ordering::AcqRel);
                    return LogReserve::Partial {
                        prefix_len: safe_len,
                        emit_marker,
                    };
                }
                Err(observed) => cur = observed,
            }
        }
    }
}

/// Lock-free, async-signal-safe bounded append to the active raw `--log-file` handle,
/// enforcing `MAX_LOG_BYTES` atomically across normal logging and crash handlers while
/// preserving a valid UTF-8 prefix of a crash banner when truncating near the cap.
fn write_signal_banner_to_log_handle(log_h: isize, banner: &[u8]) {
    if log_h == LOG_HANDLE_NONE || banner.is_empty() {
        return;
    }
    match try_reserve_global_log_write(banner) {
        LogReserve::Full => {
            write_raw_handle_all(log_h, banner);
        }
        LogReserve::Partial {
            prefix_len,
            emit_marker,
        } => {
            if prefix_len > 0 {
                write_raw_handle_all(log_h, &banner[..prefix_len]);
            }
            if emit_marker {
                write_raw_handle_all(log_h, LOG_TRUNCATION_MARKER.as_bytes());
            }
        }
        LogReserve::Exhausted { emit_marker } => {
            if emit_marker {
                write_raw_handle_all(log_h, LOG_TRUNCATION_MARKER.as_bytes());
            }
        }
    }
}

impl Drop for DiagnosticLog {
    fn drop(&mut self) {
        if let Ok(mut inner) = self.inner.lock() {
            // CRITICAL: Clear global raw handle BEFORE closing/dropping `File` so a crash
            // handler can never write to a closed or OS-reused file descriptor / HANDLE.
            // Do NOT reset `LOG_BYTES_WRITTEN` / `LOG_TRUNCATED` here: `create()` resets them
            // atomically only after winning the `LOG_RAW_HANDLE` CAS, preventing a stale drop
            // from clobbering a concurrent new handle's counters.
            if inner.owns_global_handle {
                let _ = LOG_RAW_HANDLE.compare_exchange(
                    inner.raw_handle,
                    LOG_HANDLE_NONE,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                inner.owns_global_handle = false;
                compiler_fence(Ordering::SeqCst);
            }
            if let Some(mut file) = inner.file.take() {
                let _ = file.flush();
            }
        }
    }
}

#[cfg(unix)]
/// # Safety
/// Must be called on a thread with valid TLS `errno` (async-signal-safe).
#[inline]
unsafe fn raw_errno() -> libc::c_int {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `__errno_location` returns the thread-local errno pointer on Linux.
        unsafe { *libc::__errno_location() }
    }
    #[cfg(any(target_os = "macos", target_os = "freebsd"))]
    {
        // SAFETY: `__error` returns the thread-local errno pointer on macOS/FreeBSD.
        unsafe { *libc::__error() }
    }
    #[cfg(target_os = "android")]
    {
        // SAFETY: `__errno` returns the thread-local errno pointer on Android bionic.
        unsafe { *libc::__errno() }
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "freebsd",
        target_os = "android"
    )))]
    {
        0
    }
}

#[cfg(unix)]
fn write_raw_handle_all(raw: isize, data: &[u8]) {
    if raw < 0 || data.is_empty() {
        return;
    }
    let fd = raw as libc::c_int;
    let mut off = 0usize;
    while off < data.len() {
        // SAFETY: `fd` is an open file descriptor (`STDERR_FILENO` or active log fd), and
        // `data[off..]` is valid readable memory for `data.len() - off` bytes.
        let n = unsafe { libc::write(fd, data[off..].as_ptr().cast(), data.len() - off) };
        if n < 0 {
            // SAFETY: Reads thread-local `errno` directly without invoking `std::io::Error`.
            if unsafe { raw_errno() } == libc::EINTR {
                continue;
            }
            break;
        }
        if n == 0 {
            break;
        }
        off += n as usize;
    }
}

#[cfg(windows)]
fn write_raw_handle_all(raw: isize, data: &[u8]) {
    #[link(name = "kernel32")]
    extern "system" {
        fn WriteFile(
            h_file: *mut core::ffi::c_void,
            lp_buffer: *const u8,
            n_number_of_bytes_to_write: u32,
            lp_number_of_bytes_written: *mut u32,
            lp_overlapped: *mut core::ffi::c_void,
        ) -> i32;
    }
    if raw == 0 || raw == -1 || data.is_empty() {
        return;
    }
    let handle = raw as *mut core::ffi::c_void;
    let mut off = 0usize;
    while off < data.len() {
        let chunk = (data.len() - off).min(u32::MAX as usize) as u32;
        let mut written: u32 = 0;
        // SAFETY: `handle` is a valid synchronous Win32 HANDLE and `data[off..]` is valid
        // readable memory for `chunk` bytes; `written` is valid stack storage.
        let ok = unsafe {
            WriteFile(
                handle,
                data[off..].as_ptr(),
                chunk,
                &mut written,
                core::ptr::null_mut(),
            )
        };
        if ok == 0 || written == 0 {
            break;
        }
        off += written as usize;
    }
}

#[cfg(not(any(unix, windows)))]
fn write_raw_handle_all(_raw: isize, _data: &[u8]) {}

fn install_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        let bc = snapshot_breadcrumb();
        let bi = build_info();
        let location = match info.location() {
            Some(loc) => format!("{}:{}:{}", redact_panic_file(loc.file()), loc.line(), loc.column()),
            None => "<unknown>".to_string(),
        };
        let payload = if let Some(s) = info.payload().downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "<non-string panic payload>".to_string()
        };

        let bt = std::backtrace::Backtrace::capture();
        let bt_rendered = if bt.status() == std::backtrace::BacktraceStatus::Captured {
            Some(bt.to_string())
        } else {
            None
        };

        let banner = format_panic_report(&location, &payload, bt_rendered.as_deref(), bc, &bi);
        let _ = io::stderr().write_all(banner.as_bytes());
        let _ = io::stderr().flush();
        DiagnosticLog::write_crash_block_best_effort(&banner);
    }));
}

#[cfg(unix)]
const SI_SEGV_MAPERR: libc::c_int = 1;
#[cfg(unix)]
const SI_SEGV_ACCERR: libc::c_int = 2;

#[cfg(all(unix, target_os = "linux"))]
const SI_ILL_ILLOPC: libc::c_int = 1;
#[cfg(all(unix, target_os = "linux"))]
const SI_ILL_ILLOPN: libc::c_int = 2;
#[cfg(all(unix, target_os = "linux"))]
const SI_ILL_ILLADR: libc::c_int = 3;
#[cfg(all(unix, target_os = "linux"))]
const SI_ILL_PRVOPC: libc::c_int = 5;
#[cfg(all(unix, target_os = "linux"))]
const SI_FPE_INTDIV: libc::c_int = 1;
#[cfg(all(unix, target_os = "linux"))]
const SI_FPE_FLTDIV: libc::c_int = 3;
#[cfg(all(unix, target_os = "linux"))]
const SI_FPE_FLTINV: libc::c_int = 7;

#[cfg(all(unix, target_os = "macos"))]
const SI_ILL_ILLOPC: libc::c_int = 1;
#[cfg(all(unix, target_os = "macos"))]
const SI_ILL_PRVOPC: libc::c_int = 3;
#[cfg(all(unix, target_os = "macos"))]
const SI_ILL_ILLOPN: libc::c_int = 4;
#[cfg(all(unix, target_os = "macos"))]
const SI_ILL_ILLADR: libc::c_int = 5;
#[cfg(all(unix, target_os = "macos"))]
const SI_FPE_FLTDIV: libc::c_int = 1;
#[cfg(all(unix, target_os = "macos"))]
const SI_FPE_FLTINV: libc::c_int = 5;
#[cfg(all(unix, target_os = "macos"))]
const SI_FPE_INTDIV: libc::c_int = 7;

#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
const SI_ILL_ILLOPC: libc::c_int = 1;
#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
const SI_ILL_ILLOPN: libc::c_int = 2;
#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
const SI_ILL_ILLADR: libc::c_int = 3;
#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
const SI_ILL_PRVOPC: libc::c_int = 5;
#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
const SI_FPE_INTDIV: libc::c_int = 1;
#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
const SI_FPE_FLTDIV: libc::c_int = 3;
#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
const SI_FPE_FLTINV: libc::c_int = 7;

#[cfg(unix)]
fn unix_signal_meta(sig: libc::c_int, si_code: libc::c_int) -> (&'static str, &'static str) {
    match sig {
        libc::SIGILL => {
            let hint = match si_code {
                SI_ILL_ILLOPC => "ILL_ILLOPC (illegal opcode / unsupported ISA instruction)",
                SI_ILL_ILLOPN => "ILL_ILLOPN (illegal operand)",
                SI_ILL_ILLADR => "ILL_ILLADR (illegal addressing mode)",
                SI_ILL_PRVOPC => "ILL_PRVOPC (privileged opcode)",
                _ => "SIGILL",
            };
            ("SIGILL", hint)
        }
        libc::SIGSEGV => {
            let hint = match si_code {
                SI_SEGV_MAPERR => "SEGV_MAPERR (address not mapped)",
                SI_SEGV_ACCERR => "SEGV_ACCERR (invalid permissions)",
                _ => "SIGSEGV",
            };
            ("SIGSEGV", hint)
        }
        libc::SIGBUS => {
            let hint = match si_code {
                libc::BUS_ADRALN => "BUS_ADRALN (alignment fault)",
                libc::BUS_ADRERR => "BUS_ADRERR (nonexistent physical address / truncated mmap)",
                libc::BUS_OBJERR => "BUS_OBJERR (object-specific hardware error)",
                _ => "SIGBUS",
            };
            ("SIGBUS", hint)
        }
        libc::SIGFPE => {
            let hint = match si_code {
                SI_FPE_INTDIV => "FPE_INTDIV (integer divide by zero)",
                SI_FPE_FLTDIV => "FPE_FLTDIV (floating-point divide by zero)",
                SI_FPE_FLTINV => "FPE_FLTINV (invalid floating-point operation)",
                _ => "SIGFPE",
            };
            ("SIGFPE", hint)
        }
        _ => ("SIGNAL", "unknown"),
    }
}

#[cfg(unix)]
/// # Safety
/// Must only be called from inside a POSIX signal handler for `sig`.
unsafe fn unblock_and_reraise_signal(sig: libc::c_int) -> ! {
    // SAFETY: `sigaction`, `sigemptyset`, `sigaddset`, `pthread_sigmask`, `raise`, and `_exit`
    // are all async-signal-safe POSIX functions. Explicitly restoring `SIG_DFL` (since
    // `SA_RESETHAND` is omitted to serialize concurrent crashing threads) ensures `raise(sig)`
    // terminates with default signal disposition.
    unsafe {
        let mut dfl: libc::sigaction = core::mem::zeroed();
        dfl.sa_sigaction = libc::SIG_DFL;
        libc::sigemptyset(&mut dfl.sa_mask);
        let _ = libc::sigaction(sig, &dfl, core::ptr::null_mut());

        let mut set: libc::sigset_t = core::mem::zeroed();
        libc::sigemptyset(&mut set);
        libc::sigaddset(&mut set, sig);
        let _ = libc::pthread_sigmask(libc::SIG_UNBLOCK, &set, core::ptr::null_mut());
        let _ = libc::raise(sig);
        libc::_exit(128 + sig);
    }
}

#[cfg(unix)]
/// # Safety
/// `ucontext`, if non-null, must point to a valid `libc::ucontext_t` supplied by a `SA_SIGINFO` signal handler.
unsafe fn extract_unix_rip(
    sig: libc::c_int,
    si_addr: usize,
    ucontext: *mut libc::c_void,
) -> usize {
    if !ucontext.is_null() {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            // SAFETY: Kernel passes a valid `ucontext_t` to `SA_SIGINFO` handlers on Linux x86_64.
            let uc = unsafe { &*(ucontext as *const libc::ucontext_t) };
            return uc.uc_mcontext.gregs[libc::REG_RIP as usize] as usize;
        }
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            // SAFETY: Kernel passes a valid `ucontext_t` to `SA_SIGINFO` handlers on Linux aarch64.
            let uc = unsafe { &*(ucontext as *const libc::ucontext_t) };
            return uc.uc_mcontext.pc as usize;
        }
    }
    let _ = ucontext;
    match sig {
        libc::SIGILL | libc::SIGFPE => si_addr,
        _ => 0,
    }
}

/// # Safety
///
/// Invoked by the OS as a POSIX `SA_SIGINFO` signal handler; `info` and `ucontext`
/// must either be null or valid pointers supplied by the kernel for `sig`.
#[cfg(unix)]
unsafe extern "C" fn unix_crash_handler(
    sig: libc::c_int,
    info: *mut libc::siginfo_t,
    ucontext: *mut libc::c_void,
) {
    // SAFETY: `pthread_self` is async-signal-safe per POSIX.
    let raw_tid = unsafe { libc::pthread_self() } as usize as u64;
    let tid = if raw_tid == 0 { 1 } else { raw_tid };
    match CRASH_OWNER_TID.compare_exchange(0, tid, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => {}
        Err(owner) if owner == tid => {
            CRASH_REPORT_DONE.store(true, Ordering::Release);
            // SAFETY: Same-thread recursive fault; restore `SIG_DFL`, unblock, and re-raise.
            unsafe { unblock_and_reraise_signal(sig) };
        }
        Err(_other) => {
            let ts = libc::timespec {
                tv_sec: 0,
                tv_nsec: 1_000_000,
            };
            for _ in 0..300 {
                if CRASH_REPORT_DONE.load(Ordering::Acquire) {
                    break;
                }
                // SAFETY: `nanosleep` is async-signal-safe per POSIX; `ts` is stack-allocated.
                unsafe {
                    let _ = libc::nanosleep(&ts, core::ptr::null_mut());
                }
            }
            // SAFETY: Sibling crash owner finished (or timed out); restore `SIG_DFL` and re-raise.
            unsafe { unblock_and_reraise_signal(sig) };
        }
    }

    let (si_code, si_addr) = if !info.is_null() {
        // SAFETY: Kernel passes a valid `siginfo_t` pointer when `SA_SIGINFO` is set.
        unsafe { ((*info).si_code, (*info).si_addr() as usize) }
    } else {
        (0, 0)
    };
    // SAFETY: `ucontext` is provided by kernel `SA_SIGINFO` delivery on the faulting thread.
    let rip = unsafe { extract_unix_rip(sig, si_addr, ucontext) };
    let mem_addr = match sig {
        libc::SIGSEGV | libc::SIGBUS => Some(si_addr),
        _ => None,
    };
    let (sig_name, code_hint) = unix_signal_meta(sig, si_code);
    let base_addr = MAIN_ADDR_REF.load(Ordering::Acquire);
    let bc = snapshot_breadcrumb();

    // Phase 1: Zero risky memory/stack probes -- flush core crash banner first.
    let details = CrashSignalDetails {
        signal_name: sig_name,
        code_val: (si_code as u32) as u64,
        code_hint,
        rip,
        base_addr,
        base_size: 0,
        mem_addr,
        access_kind: None,
        ntstatus: None,
        opcode_bytes: &[],
        stack_frames: &[],
    };

    let mut buf = StackBuf::<2560>::new();
    format_crash_signal_report(
        &mut buf,
        &details,
        bc,
        BUILD_VERSION,
        BUILD_GIT_SHA,
        BUILD_TARGET,
        BUILD_PROFILE,
    );

    write_raw_handle_all(libc::STDERR_FILENO as isize, buf.as_bytes());
    let log_fd = LOG_RAW_HANDLE.load(Ordering::Acquire);
    write_signal_banner_to_log_handle(log_fd, buf.as_bytes());

    // Phase 2: Best-effort supplemental opcode bytes after Phase 1 is safely flushed.
    let mut opcode_buf = [0u8; 16];
    let opcode_len = if sig == libc::SIGILL
        && matches!(si_code, SI_ILL_ILLOPC | SI_ILL_ILLOPN | SI_ILL_PRVOPC)
        && rip >= 0x10000
    {
        // SAFETY: `SIGILL` faulting PC `rip >= 0x10000` is readable within its 4 KiB page.
        unsafe { read_faulting_opcode_bytes(rip, base_addr, false, &mut opcode_buf) }
    } else {
        0
    };

    if opcode_len > 0 {
        let mut buf2 = StackBuf::<1536>::new();
        format_crash_details_append(&mut buf2, &opcode_buf[..opcode_len], &[], base_addr, 0);
        if !buf2.as_bytes().is_empty() {
            write_raw_handle_all(libc::STDERR_FILENO as isize, buf2.as_bytes());
            write_signal_banner_to_log_handle(log_fd, buf2.as_bytes());
        }
    }

    CRASH_REPORT_DONE.store(true, Ordering::Release);

    // SAFETY: Unblock `sig` only after formatting/writing finishes so `raise(sig)` triggers
    // default signal termination (`WIFSIGNALED`).
    unsafe { unblock_and_reraise_signal(sig) };
}

#[cfg(unix)]
fn install_os_crash_handler() {
    let mut base = install_cli_crash_handlers as usize;
    // SAFETY: `dladdr` resolves the ELF/Mach-O image base at startup (never in a signal handler).
    unsafe {
        let mut dl_info: libc::Dl_info = core::mem::zeroed();
        if libc::dladdr(install_cli_crash_handlers as *const core::ffi::c_void, &mut dl_info) != 0
            && !dl_info.dli_fbase.is_null()
        {
            base = dl_info.dli_fbase as usize;
        }
    }
    MAIN_ADDR_REF.store(base, Ordering::Release);
    // SAFETY: Zeroed `sigaction` with `sa_sigaction` pointing to an `extern "C"` async-signal-safe
    // handler and `SA_SIGINFO` (omitting `SA_RESETHAND` so concurrent sibling threads serialize).
    unsafe {
        let mut sa: libc::sigaction = core::mem::zeroed();
        sa.sa_flags = libc::SA_SIGINFO;
        sa.sa_sigaction = unix_crash_handler as usize;
        libc::sigemptyset(&mut sa.sa_mask);
        for sig in [libc::SIGILL, libc::SIGSEGV, libc::SIGBUS, libc::SIGFPE] {
            let _ = libc::sigaction(sig, &sa, core::ptr::null_mut());
        }
    }
}

#[cfg(windows)]
mod win_seh {
    use super::*;

    const STD_ERROR_HANDLE: u32 = -12i32 as u32;
    const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

    #[repr(C)]
    pub(super) struct ExceptionRecord {
        pub(super) exception_code: u32,
        pub(super) exception_flags: u32,
        pub(super) exception_record: *mut ExceptionRecord,
        pub(super) exception_address: *mut core::ffi::c_void,
        pub(super) number_parameters: u32,
        pub(super) exception_information: [usize; 15],
    }

    #[repr(C)]
    pub(super) struct ExceptionPointers {
        pub(super) exception_record: *mut ExceptionRecord,
        pub(super) context_record: *mut core::ffi::c_void,
    }

    type UnhandledExceptionFilter =
        Option<unsafe extern "system" fn(*mut ExceptionPointers) -> i32>;

    #[link(name = "kernel32")]
    extern "system" {
        fn SetUnhandledExceptionFilter(
            lp_top_level_exception_filter: UnhandledExceptionFilter,
        ) -> UnhandledExceptionFilter;
        fn GetStdHandle(n_std_handle: u32) -> *mut core::ffi::c_void;
        fn RtlCaptureStackBackTrace(
            frames_to_skip: u32,
            frames_to_capture: u32,
            back_trace: *mut *mut core::ffi::c_void,
            back_trace_hash: *mut u32,
        ) -> u16;
    }

    fn windows_exception_meta(code: u32) -> (&'static str, &'static str) {
        match code {
            0xC000_001D => (
                "EXCEPTION_ILLEGAL_INSTRUCTION",
                "illegal CPU instruction (check AVX2/FMA/F16C support)",
            ),
            0xC000_0005 => ("EXCEPTION_ACCESS_VIOLATION", "invalid memory read/write"),
            0xC000_0006 => (
                "EXCEPTION_IN_PAGE_ERROR",
                "I/O failure paging memory-mapped model file",
            ),
            0xC000_00FD => ("EXCEPTION_STACK_OVERFLOW", "thread stack exhausted"),
            0xC000_0096 => ("EXCEPTION_PRIV_INSTRUCTION", "privileged instruction"),
            0xC000_0094 => ("EXCEPTION_INT_DIVIDE_BY_ZERO", "integer divide by zero"),
            _ => ("EXCEPTION_FATAL", "unhandled Windows SEH exception"),
        }
    }

    /// Parses `OptionalHeader.SizeOfImage` from a loaded PE image base, returning `0` if any
    /// header validation fails.
    ///
    /// # Safety
    /// `base` must be null or point to a mapped PE module header in the current process.
    unsafe fn parse_pe_size_of_image(base: *const u8) -> usize {
        if base.is_null() || (base as usize) < 0x10000 {
            return 0;
        }
        // SAFETY: Caller guarantees `base` is a valid mapped PE image header.
        unsafe {
            let mz = core::ptr::read_unaligned(base as *const u16);
            if mz != 0x5A4D {
                return 0;
            }
            let e_lfanew = core::ptr::read_unaligned(base.add(0x3C) as *const u32);
            if !(0x40..=0x1000).contains(&e_lfanew) {
                return 0;
            }
            let pe_off = e_lfanew as usize;
            let pe_sig = core::ptr::read_unaligned(base.add(pe_off) as *const u32);
            if pe_sig != 0x0000_4550 {
                return 0;
            }
            let size_of_opt = core::ptr::read_unaligned(base.add(pe_off + 20) as *const u16);
            if size_of_opt < 60 {
                return 0;
            }
            let opt_off = pe_off + 24;
            let opt_magic = core::ptr::read_unaligned(base.add(opt_off) as *const u16);
            if opt_magic != 0x010B && opt_magic != 0x020B {
                return 0;
            }
            let size_of_image = core::ptr::read_unaligned(base.add(opt_off + 56) as *const u32);
            size_of_image as usize
        }
    }

    fn can_read_opcode_windows(rip: usize, base_addr: usize, base_size: usize) -> bool {
        use windows_sys::Win32::System::Memory::{
            VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_EXECUTE_READ,
            PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS,
            PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY,
        };
        if base_addr == 0 || base_size == 0 || rip < base_addr || (rip - base_addr) >= base_size {
            return false;
        }
        const READABLE_PROTECT: u32 = PAGE_READONLY
            | PAGE_READWRITE
            | PAGE_WRITECOPY
            | PAGE_EXECUTE_READ
            | PAGE_EXECUTE_READWRITE
            | PAGE_EXECUTE_WRITECOPY;
        // SAFETY: `MEMORY_BASIC_INFORMATION` is a plain C struct; `VirtualQuery` writes to `mbi`.
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
        // SAFETY: `VirtualQuery` accepts any process address safely and populates valid `mbi` stack storage.
        let queried = unsafe {
            VirtualQuery(
                rip as *const core::ffi::c_void,
                &mut mbi,
                core::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if queried == 0 {
            return false;
        }
        mbi.State == MEM_COMMIT
            && (mbi.Protect & PAGE_GUARD) == 0
            && (mbi.Protect & PAGE_NOACCESS) == 0
            && (mbi.Protect & READABLE_PROTECT) != 0
    }

    /// # Safety
    ///
    /// Invoked by Windows SEH as a vectored/unhandled exception filter; `ep` must
    /// either be null or a valid `ExceptionPointers` supplied by the OS.
    unsafe extern "system" fn windows_crash_handler(ep: *mut ExceptionPointers) -> i32 {
        let (code, fault_addr, access_kind, mem_addr, ntstatus) = if !ep.is_null() {
            // SAFETY: Windows SEH passes valid `ExceptionPointers` and optional `ExceptionRecord`.
            let rec = unsafe { (*ep).exception_record };
            if !rec.is_null() {
                // SAFETY: `rec` is non-null and aligned per Win32 SEH ABI; `number_parameters`
                // bounds accesses into `exception_information`.
                unsafe {
                    let c = (*rec).exception_code;
                    let addr = (*rec).exception_address as usize;
                    let n_params = ((*rec).number_parameters as usize).min(15);
                    let mut kind = None;
                    let mut m_addr = None;
                    let mut nt_st = None;
                    if c == 0xC000_0005 || c == 0xC000_0006 {
                        if n_params >= 1 {
                            kind = Some(match (*rec).exception_information[0] {
                                0 => "read",
                                1 => "write",
                                8 => "dep_exec",
                                _ => "unknown",
                            });
                        }
                        if n_params >= 2 {
                            m_addr = Some((*rec).exception_information[1]);
                        }
                        if c == 0xC000_0006 && n_params >= 3 {
                            nt_st = Some((*rec).exception_information[2] as u32);
                        }
                    }
                    (c, addr, kind, m_addr, nt_st)
                }
            } else {
                (0, 0, None, None, None)
            }
        } else {
            (0, 0, None, None, None)
        };

        // Return before claiming `CRASH_OWNER_TID` so benign informational/debug SEH
        // notifications never suppress a real concurrent thread's crash report.
        if code < 0x8000_0000 {
            return EXCEPTION_CONTINUE_SEARCH;
        }

        // SAFETY: `GetCurrentThreadId` is a pure kernel32 TEB read.
        let raw_tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() } as u64;
        let tid = if raw_tid == 0 { 1 } else { raw_tid };
        match CRASH_OWNER_TID.compare_exchange(0, tid, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => {}
            Err(owner) if owner == tid => {
                // Same-thread recursive fault (e.g. during Phase 2); mark done and exit handler.
                CRASH_REPORT_DONE.store(true, Ordering::Release);
                return EXCEPTION_CONTINUE_SEARCH;
            }
            Err(_other) => {
                for _ in 0..300 {
                    if CRASH_REPORT_DONE.load(Ordering::Acquire) {
                        break;
                    }
                    // SAFETY: Brief 1 ms yield while the crashing owner thread flushes Phase 1/2.
                    unsafe { windows_sys::Win32::System::Threading::Sleep(1) };
                }
                return EXCEPTION_CONTINUE_SEARCH;
            }
        }

        let (exc_name, exc_hint) = windows_exception_meta(code);
        let base_addr = MAIN_MODULE_BASE.load(Ordering::Acquire);
        let base_size = MAIN_MODULE_SIZE.load(Ordering::Acquire);
        let bc = snapshot_breadcrumb();

        // Phase 1: Zero risky memory/stack probes -- flush core crash banner first.
        let details = CrashSignalDetails {
            signal_name: exc_name,
            code_val: code as u64,
            code_hint: exc_hint,
            rip: fault_addr,
            base_addr,
            base_size,
            mem_addr,
            access_kind,
            ntstatus,
            opcode_bytes: &[],
            stack_frames: &[],
        };

        let mut buf = StackBuf::<2560>::new();
        format_crash_signal_report(
            &mut buf,
            &details,
            bc,
            BUILD_VERSION,
            BUILD_GIT_SHA,
            BUILD_TARGET,
            BUILD_PROFILE,
        );

        // SAFETY: `GetStdHandle(STD_ERROR_HANDLE)` is a pure kernel32 handle lookup.
        let stderr_h = unsafe { GetStdHandle(STD_ERROR_HANDLE) } as isize;
        write_raw_handle_all(stderr_h, buf.as_bytes());
        let log_h = LOG_RAW_HANDLE.load(Ordering::Acquire);
        write_signal_banner_to_log_handle(log_h, buf.as_bytes());

        // Phase 2: Best-effort supplemental opcode bytes and backtrace after Phase 1 is flushed.
        let mut opcode_buf = [0u8; 16];
        let opcode_len = if (code == 0xC000_001D || code == 0xC000_0096)
            && can_read_opcode_windows(fault_addr, base_addr, base_size)
        {
            // SAFETY: `can_read_opcode_windows` verified bounds and `VirtualQuery` readable committed page.
            unsafe { read_faulting_opcode_bytes(fault_addr, base_addr, true, &mut opcode_buf) }
        } else {
            0
        };

        let mut raw_ptrs: [*mut core::ffi::c_void; 16] = [core::ptr::null_mut(); 16];
        let mut stack_frames = [0usize; 16];
        let n_frames = if code != 0xC000_00FD {
            // SAFETY: `raw_ptrs` has capacity for 16 pointers; skipped on stack overflow.
            let captured = unsafe {
                RtlCaptureStackBackTrace(1, 16, raw_ptrs.as_mut_ptr(), core::ptr::null_mut())
            } as usize;
            let count = captured.min(16);
            for i in 0..count {
                stack_frames[i] = raw_ptrs[i] as usize;
            }
            count
        } else {
            0
        };

        if opcode_len > 0 || n_frames > 0 {
            let mut buf2 = StackBuf::<1536>::new();
            format_crash_details_append(
                &mut buf2,
                &opcode_buf[..opcode_len],
                &stack_frames[..n_frames],
                base_addr,
                base_size,
            );
            if !buf2.as_bytes().is_empty() {
                write_raw_handle_all(stderr_h, buf2.as_bytes());
                write_signal_banner_to_log_handle(log_h, buf2.as_bytes());
            }
        }

        CRASH_REPORT_DONE.store(true, Ordering::Release);

        EXCEPTION_CONTINUE_SEARCH
    }

    pub(super) fn install() {
        // SAFETY: `GetModuleHandleW(null)` returns the base address of the current `.exe` module.
        let hmod = unsafe {
            windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(core::ptr::null())
        };
        MAIN_MODULE_BASE.store(hmod as usize, Ordering::Release);
        // SAFETY: `hmod` is the mapped PE module base returned by `GetModuleHandleW(null)`.
        let img_size = unsafe { parse_pe_size_of_image(hmod as *const u8) };
        MAIN_MODULE_SIZE.store(img_size, Ordering::Release);
        // SAFETY: Registers process-wide top-level SEH filter for standalone CLI binary.
        unsafe {
            let _ = SetUnhandledExceptionFilter(Some(windows_crash_handler));
        }
    }
}

#[cfg(windows)]
fn install_os_crash_handler() {
    win_seh::install();
}

#[cfg(not(any(unix, windows)))]
fn install_os_crash_handler() {}

/// Installs Tier 1 (custom panic hook) and Tier 2 (minimal async-signal-safe OS signal/SEH
/// crash handler) at most once.
///
/// MUST ONLY be called from standalone CLI entrypoints (`src/main.rs`), NEVER from `geru_rt`
/// C-ABI (`cdylib`) entrypoints where the embedding host owns process-wide handlers.
pub fn install_cli_crash_handlers() {
    CLI_CRASH_HANDLERS_ONCE.call_once(|| {
        install_os_crash_handler();
        install_panic_hook();
    });
}

/// Lightweight startup-only host physical RAM probe returning `(avail_gib, total_gib)` without
/// initializing GPUs or performing working-set mutations.
pub fn probe_host_ram_gib() -> (f64, f64) {
    const GIB: f64 = (1024u64 * 1024 * 1024) as f64;
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        // SAFETY: `MEMORYSTATUSEX` is zero-initialized with `dwLength` set per Win32 ABI.
        let mut status: MEMORYSTATUSEX = unsafe { core::mem::zeroed() };
        status.dwLength = core::mem::size_of::<MEMORYSTATUSEX>() as u32;
        // SAFETY: `status` is valid stack storage with initialized `dwLength`.
        if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 {
            return (
                status.ullAvailPhys as f64 / GIB,
                status.ullTotalPhys as f64 / GIB,
            );
        }
        (0.0, 0.0)
    }
    #[cfg(target_os = "linux")]
    {
        let content = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let parse_kib = |key: &str| -> Option<u64> {
            for line in content.lines() {
                if let Some(rest) = line.strip_prefix(key) {
                    let num = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())?;
                    return Some(num * 1024);
                }
            }
            None
        };
        let total = parse_kib("MemTotal:").unwrap_or(0);
        let avail = parse_kib("MemAvailable:")
            .or_else(|| parse_kib("MemFree:"))
            .unwrap_or(0);
        (avail as f64 / GIB, total as f64 / GIB)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        (0.0, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_info_is_populated_without_host_leaks() {
        let bi = build_info();
        assert!(!bi.version.is_empty());
        assert!(!bi.git_sha.is_empty());
        assert!(!bi.target.is_empty());
        assert!(!bi.profile.is_empty());
        for field in [&bi.version, &bi.git_sha, &bi.target, &bi.profile] {
            assert!(!field.contains("Users\\"), "unexpected host path: {field}");
            assert!(!field.contains("/home/"), "unexpected host path: {field}");
        }
    }

    #[test]
    fn breadcrumb_pack_unpack_roundtrips_all_stages_and_layers() {
        for &stage in &ExecStage::ALL {
            for layer in [0u16, 1, 35, u16::MAX] {
                let raw = pack_breadcrumb(stage, layer, 2, 1, 4);
                let snap = unpack_breadcrumb(raw);
                assert_eq!(snap.stage, stage);
                assert_eq!(snap.layer_idx, layer);
                assert_eq!(snap.backend, "CUDA");
                assert_eq!(snap.isa_tier, "AVX-512 Primary");
                assert_eq!(snap.mode, "late_chunk");
            }
        }
    }

    #[test]
    fn redact_and_sanitize_strip_paths_and_controls() {
        let win_sample = ["C:", "Users", "alice", "models", "harrier.geru"].join("\\");
        let posix_sample = ["", "home", "alice", "models", "qwen3.gguf"].join("/");
        assert_eq!(redact_path_to_basename(&win_sample), "harrier.geru");
        assert_eq!(redact_path_to_basename(&posix_sample), "qwen3.gguf");
        assert_eq!(redact_path_to_basename("/"), "<unknown>");
        assert_eq!(redact_path_to_basename(""), "<unknown>");
        assert_eq!(redact_path_to_basename(r"C:\"), "<unknown>");

        let forged = sanitize_log_value("ok\r\n[geru] stage=fake\x1b[31m\u{202e}");
        assert!(!forged.contains('\n'));
        assert!(!forged.contains('\r'));
        assert!(!forged.contains('\x1b'));
        assert!(!forged.contains('\u{202e}'));
    }

    #[test]
    fn stack_buf_and_signal_formatter_handle_underflow_and_truncation() {
        let bc = unpack_breadcrumb(pack_breadcrumb(ExecStage::LayerForward, 35, 1, 2, 2));
        let mut tiny = StackBuf::<48>::new();
        let tiny_details = CrashSignalDetails {
            signal_name: "SIGSEGV",
            code_val: 1,
            code_hint: "SEGV_MAPERR",
            rip: 0x1000,
            base_addr: 0x2000,
            base_size: 0,
            mem_addr: Some(0xdead_beef),
            access_kind: None,
            ntstatus: None,
            opcode_bytes: &[],
            stack_frames: &[],
        };
        format_crash_signal_report(
            &mut tiny,
            &tiny_details,
            bc,
            "0.1.0",
            "abc123def456",
            "x86_64-unknown-linux-gnu",
            "release",
        );
        assert!(tiny.is_truncated());
        assert_eq!(tiny.as_bytes().len(), 48);
        assert!(core::str::from_utf8(tiny.as_bytes()).is_ok());

        let mut full = StackBuf::<2560>::new();
        let full_details = CrashSignalDetails {
            signal_name: "EXCEPTION_ACCESS_VIOLATION",
            code_val: 0xC000_0005,
            code_hint: "invalid memory read/write",
            rip: 0x0000_0000_0000_1000,
            base_addr: 0x0000_7FF6_0000_0000,
            base_size: 0x0010_0000,
            mem_addr: Some(0x0000_0000_0000_0028),
            access_kind: Some("read"),
            ntstatus: None,
            opcode_bytes: &[],
            stack_frames: &[0x0000_7FF6_0000_1234, 0x0000_7FF5_0000_0500],
        };
        format_crash_signal_report(
            &mut full,
            &full_details,
            bc,
            "0.1.0",
            "abc123def456",
            "x86_64-pc-windows-msvc",
            "release",
        );
        assert!(!full.is_truncated());
        assert!(full.as_str().contains("module_rva : n/a (rip < base_addr)"));
        assert!(full.as_str().contains("last_stage=LayerForward last_layer=35 op=none"));
        assert!(full.as_str().contains("access_kind: read"));
        assert!(full.as_str().contains("rva=0x1234 ext"));
        assert!(!full.as_str().contains("7ff500000500"));
    }

    #[test]
    fn opcode_page_boundary_and_exec_op_roundtrip() {
        assert_eq!(opcode_read_len_within_page(0x10FF8), 8);
        assert_eq!(opcode_read_len_within_page(0x10FF0), 16);
        assert_eq!(opcode_read_len_within_page(0x10000), 16);
        for &op in &ExecOp::ALL {
            assert_eq!(ExecOp::from_u8(op as u8), op);
            assert!(!op.as_str().is_empty());
        }
        assert_eq!(ExecOp::from_u8(255), ExecOp::None);
    }
}

