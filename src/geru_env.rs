//! Shared parsing/dispatch of `GERU_*` env-feature gates.
//!
//! # Standard Architecture
//!
//! By default, the optimized execution paths are enabled:
//! * AVX-512 VNNI tetrad panels (`GERU_ROWQ8` unset -> ON)
//! * BF16 attention acceleration (`GERU_BF16_ATTN` unset -> ON)
//! * Automatic memory sizing (`GERU_MAX_VRAM_MB` / `GERU_MAX_RAM_MB` unset -> `auto`)
//!
//! Setting specific feature `=0` disables it for bisection/testing.

use std::cell::Cell;

thread_local! {
    /// Pass-scoped caller-thread cache for hot per-pass `GERU_*` flags.
    /// Populated once per forward pass via [`PassEnvGuard::enter`] to avoid ~250-1,200+
    /// `GetEnvironmentVariableW` PEB-lock syscalls per pass while keeping env-var
    /// reads 100% dynamic across passes and unit tests.
    static PASS_ENV_CACHE: Cell<Option<PassEnvSnapshot>> = const { Cell::new(None) };
}

#[derive(Clone, Copy)]
struct PassEnvSnapshot {
    rowq8: bool,
    bf16_attn: bool,
    gpu_imma: bool,
    gpu_imma_per_row: bool,
    gpu_collapse_l1: bool,
    gpu_factor_l0: bool,
}

/// RAII guard caching hot `GERU_*` flags for the duration of a forward pass.
pub struct PassEnvGuard {
    prev: Option<PassEnvSnapshot>,
}

impl PassEnvGuard {
    #[inline]
    pub fn enter() -> Self {
        let prev = PASS_ENV_CACHE.with(|c| c.get());
        if prev.is_none() {
            let snap = PassEnvSnapshot {
                rowq8: flag_unset_means_on("GERU_ROWQ8"),
                bf16_attn: flag_unset_means_on("GERU_BF16_ATTN"),
                gpu_imma: flag_unset_means_on("GERU_GPU_IMMA"),
                gpu_imma_per_row: raw_flag_set_to_1("GERU_GPU_IMMA_PER_ROW"),
                gpu_collapse_l1: flag_unset_means_on("GERU_GPU_COLLAPSE_L1"),
                gpu_factor_l0: flag_unset_means_on("GERU_GPU_FACTOR_L0"),
            };
            PASS_ENV_CACHE.with(|c| c.set(Some(snap)));
        }
        Self { prev }
    }
}

impl Drop for PassEnvGuard {
    #[inline]
    fn drop(&mut self) {
        PASS_ENV_CACHE.with(|c| c.set(self.prev));
    }
}

/// Opt-out gate: `GERU_ROWQ8` (defaults to ON; unset enables, "=0" disables).
#[inline]
pub fn rowq8_enabled() -> bool {
    if let Some(snap) = PASS_ENV_CACHE.with(|c| c.get()) {
        return snap.rowq8;
    }
    flag_unset_means_on("GERU_ROWQ8")
}

#[inline]
fn raw_flag_set_to_1(name: &str) -> bool {
    std::env::var(name).ok().is_some_and(|v| v.trim() == "1")
}

/// General flag evaluation.
#[inline]
pub fn flag_set_to_1(name: &str) -> bool {
    if name == "GERU_ROWQ8" {
        return rowq8_enabled();
    }
    if name == "GERU_GPU_IMMA_PER_ROW" {
        return gpu_imma_per_row();
    }
    raw_flag_set_to_1(name)
}

/// Opt-out gate: unset enables; any set value disables iff exactly `"0"`.
#[inline]
pub fn flag_unset_means_on(name: &str) -> bool {
    std::env::var(name).ok().is_none_or(|v| v.trim() != "0")
}

/// Raw env fetch for string-field gates (`Some` set / `None` unset).
#[inline]
pub fn var_guess(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// BF16 attention acceleration: Defaults to ON (`true`) when unset.
/// Setting `GERU_BF16_ATTN=0` explicitly disables BF16 attention.
#[inline]
pub fn bf16_attn_enabled() -> bool {
    if let Some(snap) = PASS_ENV_CACHE.with(|c| c.get()) {
        return snap.bf16_attn;
    }
    flag_unset_means_on("GERU_BF16_ATTN")
}

/// Parses a `--max-vram-mb` / `--max-ram-mb` CLI value (`"auto"` -> `Ok(None)`,
/// positive integer MiB -> `Ok(Some(mb))`; `"0"`, negative, or non-numeric -> `Err`).
pub fn parse_memory_budget_mb_arg(raw: &str, flag_name: &str) -> Result<Option<u64>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{flag_name} value cannot be empty (expected positive integer MiB or 'auto')"));
    }
    if trimmed.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    let mb = trimmed.parse::<u64>().map_err(|_| {
        format!(
            "invalid {flag_name} value '{raw}': expected a positive integer MiB value or 'auto'"
        )
    })?;
    if mb == 0 {
        return Err(format!(
            "invalid {flag_name} value '{raw}': must be > 0 MiB or 'auto'"
        ));
    }
    Ok(Some(mb))
}

/// Formats an optional MiB ceiling for human-readable output (`None` -> `"auto"`, `Some(mb)` -> `"<mb> MiB"`).
#[inline]
pub fn format_memory_budget_label(mb: Option<u64>) -> String {
    match mb {
        Some(v) => format!("{v} MiB"),
        None => "auto".to_string(),
    }
}

/// Parses an env MiB ceiling string (`"auto"` / unset / invalid -> `None`, positive integer -> `Some(mb)`).
#[inline]
fn parse_env_budget_mb_str(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return None;
    }
    trimmed.parse::<u64>().ok().filter(|&mb| mb > 0)
}

/// Optional GPU VRAM ceiling in MiB (`GERU_MAX_VRAM_MB=<MiB|auto>`).
#[inline]
pub fn max_vram_mb() -> Option<u64> {
    var_guess("GERU_MAX_VRAM_MB").and_then(|v| parse_env_budget_mb_str(&v))
}

/// Optional Host RAM ceiling in MiB (`GERU_MAX_RAM_MB=<MiB|auto>`).
#[inline]
pub fn max_ram_mb() -> Option<u64> {
    var_guess("GERU_MAX_RAM_MB").and_then(|v| parse_env_budget_mb_str(&v))
}

/// Configurable ring-buffer slot count for async layer prefetching.
/// Reads `GERU_STREAM_SLOTS`. Clamped downstream to `[2, MAX_STREAM_SLOTS]`.
#[inline]
pub fn stream_slots() -> Option<usize> {
    var_guess("GERU_STREAM_SLOTS").and_then(|v| v.trim().parse::<usize>().ok())
}

/// Default total-token DoS budget for one fused ragged-batch pass: **32,768
/// tokens**. Sized from the shipped scratch economics: the initial scratchpad
/// is `min(context_length, 2048).max(128)` tokens (`src/engine.rs` open path;
/// a 512-token input lands at <=2048), and every fused-batch pass over
/// `T` tokens grows it to `T.next_power_of_two()`. At 32k tokens the ~dozen
/// `f32` scratch buffers (k/v/hidden/normed/q/attn/attn_proj ~ 20k+ f32 per
/// token at d_model 2560-scale) stay in the low-GiB order instead of
/// unbounded; a single call with B x huge documents can no longer push scratch
/// past that bound (server-context OOM/DoS fence).
/// Escapable per call with `GERU_TOTAL_TOKEN_BUDGET` (set a larger value), and
/// hard-rejection-freedom preserved: a single document larger than the budget
/// is still honored with a one-shot pass (`src/engine.rs`, never rejected).
/// Note: that escape is a RESOURCE escape only -- the separate per-doc
/// position fence rejects any document beyond the model's
/// `context_length` even single-doc.
pub const EMBED_TOTAL_TOKEN_BUDGET_DEFAULT: usize = 32 * 1024;

/// Total-token budget (in tokens) for one fused ragged-batch pass, as
/// [`EMBED_TOTAL_TOKEN_BUDGET_DEFAULT`] unless overridden.
///
/// Reads `GERU_TOTAL_TOKEN_BUDGET` (numeric, `layers()`-convention: parsed per
/// call so in-process env overrides apply). **`0` disables the cap entirely**
/// (unbounded monolithic batching). Above-budget calls
/// decompose into sub-batch passes that are numerically identical to
/// re-submitting the chunks as their own batches. They are NOT bitwise
/// identical to the oversized monolithic pass: an 8-token quantization group
/// can span a document boundary inside a monolithic pass, and sub-batch
/// re-quantization groups those tail/head tokens with padding instead (see
/// `tests\test_batch_budget.rs` -- "as-if rebatch" invariant).
#[inline]
pub fn total_token_budget() -> usize {
    var_guess("GERU_TOTAL_TOKEN_BUDGET")
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(EMBED_TOTAL_TOKEN_BUDGET_DEFAULT)
}

/// Optional `GERU_DEVICE` override (`auto`, `gpu`, `vulkan`, `cpu`).
#[inline]
pub fn device_preference() -> Option<crate::types::DevicePreference> {
    var_guess("GERU_DEVICE").and_then(|v| crate::types::DevicePreference::parse(&v).ok())
}

/// Returns `true` when `GERU_GPU_VERBOSE=1` is set in the process environment.
#[inline]
pub fn gpu_verbose() -> bool {
    flag_set_to_1("GERU_GPU_VERBOSE")
}

#[inline]
fn parse_bool_01_true_false(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        Some("1") => true,
        Some(v) => v.eq_ignore_ascii_case("true"),
        None => false,
    }
}

/// Returns `true` when `GERU_GPU_FAST_PER_ROW` is set to `1` or `true` (case-insensitive).
/// Values `0`, `false`, or unset return `false`.
#[inline]
pub fn gpu_fast_per_row() -> bool {
    let v = var_guess("GERU_GPU_FAST_PER_ROW");
    parse_bool_01_true_false(v.as_deref())
}

/// Returns `true` when `GERU_GPU_FAST_PER_ROW_SMOOTH_WDOWN` is set to `1` or `true`
/// (case-insensitive). Values `0`, `false`, or unset return `false`.
#[inline]
pub fn gpu_fast_per_row_smooth_wdown() -> bool {
    let v = var_guess("GERU_GPU_FAST_PER_ROW_SMOOTH_WDOWN");
    parse_bool_01_true_false(v.as_deref())
}

/// Returns `true` when `GERU_GPU_PROFILE_ISA=1` is set in the process environment.
#[inline]
pub fn gpu_profile_isa() -> bool {
    flag_set_to_1("GERU_GPU_PROFILE_ISA")
}

/// Returns `true` when `GERU_GPU_SHADER_CLOCK=1` is set in the process environment.
#[inline]
pub fn gpu_shader_clock() -> bool {
    flag_set_to_1("GERU_GPU_SHADER_CLOCK")
}

/// Opt-out gate for W8A8 INT8 `16x16x32` IMMA Tensor Core kernels (`GERU_GPU_IMMA` unset -> ON; `=0` disables).
#[inline]
pub fn gpu_imma_enabled() -> bool {
    if let Some(snap) = PASS_ENV_CACHE.with(|c| c.get()) {
        return snap.gpu_imma;
    }
    flag_unset_means_on("GERU_GPU_IMMA")
}

/// Optional opt-in (`GERU_GPU_IMMA_PER_ROW=1`) to use single per-row activation scale on IMMA projections.
#[inline]
pub fn gpu_imma_per_row() -> bool {
    if let Some(snap) = PASS_ENV_CACHE.with(|c| c.get()) {
        return snap.gpu_imma_per_row;
    }
    raw_flag_set_to_1("GERU_GPU_IMMA_PER_ROW")
}

/// Opt-out gate for multi-doc Layer `L-1` gather-slicing on `LastToken`/`Cls` (`GERU_GPU_COLLAPSE_L1` unset -> ON; `=0` disables).
#[inline]
pub fn gpu_collapse_l1_enabled() -> bool {
    if let Some(snap) = PASS_ENV_CACHE.with(|c| c.get()) {
        return snap.gpu_collapse_l1;
    }
    flag_unset_means_on("GERU_GPU_COLLAPSE_L1")
}

/// Opt-out gate for Layer-0 unique vocabulary token factoring (`GERU_GPU_FACTOR_L0` unset -> ON; `=0` disables).
#[inline]
pub fn gpu_factor_l0_enabled() -> bool {
    if let Some(snap) = PASS_ENV_CACHE.with(|c| c.get()) {
        return snap.gpu_factor_l0;
    }
    flag_unset_means_on("GERU_GPU_FACTOR_L0")
}

/// Opt-in gate for VRAM-resident `token_embd` + 4B `u32` token-ID upload + on-GPU gather
/// (`GERU_GPU_VOCAB_VRAM=1` enables; unset/`0` defaults OFF to save 297-741 MiB VRAM).
#[inline]
pub fn gpu_vocab_vram_enabled() -> bool {
    flag_set_to_1("GERU_GPU_VOCAB_VRAM")
}

/// Opt-in strict gate (`GERU_STRICT_SPILL=1`) causing CUDA PTX module loading to fail
/// immediately if any kernel reports `LOCAL_SIZE_BYTES > 0` (defaults OFF in production so
/// future drivers/untested architectures warn and continue instead of failing CUDA init).
#[inline]
pub fn gpu_strict_spill() -> bool {
    flag_set_to_1("GERU_STRICT_SPILL")
}

/// Optional GPU backend override (`GERU_GPU_BACKEND=cuda|vulkan|auto`).
/// Unset / `auto` defaults to CUDA for GPU-tiled `.geru` containers on NVIDIA GPUs when available, with automatic Vulkan fallback.
#[inline]
pub fn gpu_backend_override() -> Option<String> {
    let v = var_guess("GERU_GPU_BACKEND")?;
    let trimmed = v.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_ascii_lowercase())
    }
}

/// Returns `true` when `GERU_ALLOW_SHARED_VRAM=1` explicitly permits full GPU residency
/// to exceed dedicated physical GPU VRAM (which may spill into shared host memory on WDDM).
pub(crate) fn allow_shared_vram() -> bool {
    flag_set_to_1("GERU_ALLOW_SHARED_VRAM")
}

/// Optional GPU device selector (`GERU_GPU_DEVICE=<index|uuid>`).
#[inline]
pub fn gpu_device_spec() -> Option<String> {
    let v = var_guess("GERU_GPU_DEVICE")?;
    let trimmed = v.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Returns `true` when `GERU_STRICT_CUDA=1` forbids silent downgrade to Vulkan or CPU.
#[inline]
pub fn strict_cuda() -> bool {
    flag_set_to_1("GERU_STRICT_CUDA")
}

/// Parses a raw `CUDA_VISIBLE_DEVICES` string according to NVIDIA CUDA semantics:
/// - empty / `"-1"` / `"none"` / `"nodevfiles"` -> `Some(vec![])` (masked out)
/// - comma-separated list truncating at the first `"-1"` (e.g. `"0,-1"` -> `["0"]`).
#[inline]
pub fn parse_cuda_visible_devices_str(raw: &str) -> Vec<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("-1")
        || trimmed.eq_ignore_ascii_case("none")
        || trimmed.eq_ignore_ascii_case("nodevfiles")
    {
        return Vec::new();
    }
    let mut items = Vec::new();
    for tok in trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if tok == "-1"
            || tok.eq_ignore_ascii_case("none")
            || tok.eq_ignore_ascii_case("nodevfiles")
        {
            break;
        }
        items.push(tok.to_string());
    }
    items
}

/// Parses `CUDA_VISIBLE_DEVICES` into `None` (unset) or `Some(tokens)` (empty = masked out).
#[inline]
pub fn parse_cuda_visible_devices() -> Option<Vec<String>> {
    let raw = std::env::var("CUDA_VISIBLE_DEVICES").ok()?;
    Some(parse_cuda_visible_devices_str(&raw))
}

#[cfg(test)]
mod tests {
    use super::{
        format_memory_budget_label, gpu_fast_per_row, gpu_fast_per_row_smooth_wdown, max_ram_mb,
        max_vram_mb, parse_bool_01_true_false, parse_cuda_visible_devices_str,
        parse_env_budget_mb_str, parse_memory_budget_mb_arg,
    };

    #[test]
    fn parse_memory_budget_mb_arg_handles_auto_positive_and_invalid() {
        assert_eq!(parse_memory_budget_mb_arg("auto", "--max-ram-mb"), Ok(None));
        assert_eq!(parse_memory_budget_mb_arg(" AUTO ", "--max-vram-mb"), Ok(None));
        assert_eq!(
            parse_memory_budget_mb_arg("2048", "--max-vram-mb"),
            Ok(Some(2048))
        );
        assert_eq!(
            parse_memory_budget_mb_arg(" 512 ", "--max-ram-mb"),
            Ok(Some(512))
        );
        assert!(parse_memory_budget_mb_arg("0", "--max-vram-mb").is_err());
        assert!(parse_memory_budget_mb_arg("", "--max-ram-mb").is_err());
        assert!(parse_memory_budget_mb_arg("-1", "--max-ram-mb").is_err());
        assert!(parse_memory_budget_mb_arg("abc", "--max-vram-mb").is_err());
        assert_eq!(format_memory_budget_label(None), "auto");
        assert_eq!(format_memory_budget_label(Some(1024)), "1024 MiB");
    }

    #[test]
    fn parse_cuda_visible_devices_truncates_at_negative_one() {
        assert_eq!(parse_cuda_visible_devices_str(""), Vec::<String>::new());
        assert_eq!(parse_cuda_visible_devices_str("-1"), Vec::<String>::new());
        assert_eq!(parse_cuda_visible_devices_str("none"), Vec::<String>::new());
        assert_eq!(parse_cuda_visible_devices_str("-1,0"), Vec::<String>::new());
        assert_eq!(parse_cuda_visible_devices_str("0,-1"), vec!["0"]);
        assert_eq!(parse_cuda_visible_devices_str("0,-1,1"), vec!["0"]);
        assert_eq!(parse_cuda_visible_devices_str("1"), vec!["1"]);
        assert_eq!(parse_cuda_visible_devices_str("1,2"), vec!["1", "2"]);
        assert_eq!(parse_cuda_visible_devices_str("1,0"), vec!["1", "0"]);
        assert_eq!(
            parse_cuda_visible_devices_str("GPU-11223344,-1,0"),
            vec!["GPU-11223344"]
        );
    }

    #[test]
    fn env_memory_ceilings_read_and_reject_invalid() {
        assert_eq!(parse_env_budget_mb_str("3072"), Some(3072));
        assert_eq!(parse_env_budget_mb_str(" 384 "), Some(384));
        assert_eq!(parse_env_budget_mb_str("auto"), None);
        assert_eq!(parse_env_budget_mb_str("0"), None);
        assert_eq!(parse_env_budget_mb_str(""), None);
        assert_eq!(parse_env_budget_mb_str("abc"), None);
        assert_eq!(parse_env_budget_mb_str("-1"), None);

        let prev_v = std::env::var_os("GERU_MAX_VRAM_MB");
        let prev_r = std::env::var_os("GERU_MAX_RAM_MB");
        std::env::set_var("GERU_MAX_VRAM_MB", "2048");
        std::env::set_var("GERU_MAX_RAM_MB", "1024");
        assert_eq!(max_vram_mb(), Some(2048));
        assert_eq!(max_ram_mb(), Some(1024));
        std::env::set_var("GERU_MAX_VRAM_MB", "auto");
        std::env::set_var("GERU_MAX_RAM_MB", "0");
        assert_eq!(max_vram_mb(), None);
        assert_eq!(max_ram_mb(), None);
        match prev_v {
            Some(v) => std::env::set_var("GERU_MAX_VRAM_MB", v),
            None => std::env::remove_var("GERU_MAX_VRAM_MB"),
        }
        match prev_r {
            Some(v) => std::env::set_var("GERU_MAX_RAM_MB", v),
            None => std::env::remove_var("GERU_MAX_RAM_MB"),
        }
    }

    #[test]
    fn gpu_fast_per_row_parses_01_true_false() {
        assert!(!parse_bool_01_true_false(None));
        assert!(!parse_bool_01_true_false(Some("0")));
        assert!(!parse_bool_01_true_false(Some("false")));
        assert!(!parse_bool_01_true_false(Some("FALSE")));
        assert!(parse_bool_01_true_false(Some("1")));
        assert!(parse_bool_01_true_false(Some("true")));
        assert!(parse_bool_01_true_false(Some(" TRUE ")));

        let prev = std::env::var_os("GERU_GPU_FAST_PER_ROW");
        std::env::set_var("GERU_GPU_FAST_PER_ROW", "true");
        assert!(gpu_fast_per_row());
        std::env::set_var("GERU_GPU_FAST_PER_ROW", "0");
        assert!(!gpu_fast_per_row());
        std::env::set_var("GERU_GPU_FAST_PER_ROW", "1");
        assert!(gpu_fast_per_row());
        std::env::set_var("GERU_GPU_FAST_PER_ROW", "false");
        assert!(!gpu_fast_per_row());
        match prev {
            Some(v) => std::env::set_var("GERU_GPU_FAST_PER_ROW", v),
            None => std::env::remove_var("GERU_GPU_FAST_PER_ROW"),
        }
    }

    #[test]
    fn gpu_fast_per_row_smooth_wdown_parses_01_true_false() {
        let prev = std::env::var_os("GERU_GPU_FAST_PER_ROW_SMOOTH_WDOWN");
        std::env::remove_var("GERU_GPU_FAST_PER_ROW_SMOOTH_WDOWN");
        assert!(!gpu_fast_per_row_smooth_wdown());
        std::env::set_var("GERU_GPU_FAST_PER_ROW_SMOOTH_WDOWN", "true");
        assert!(gpu_fast_per_row_smooth_wdown());
        std::env::set_var("GERU_GPU_FAST_PER_ROW_SMOOTH_WDOWN", "TRUE");
        assert!(gpu_fast_per_row_smooth_wdown());
        std::env::set_var("GERU_GPU_FAST_PER_ROW_SMOOTH_WDOWN", "0");
        assert!(!gpu_fast_per_row_smooth_wdown());
        std::env::set_var("GERU_GPU_FAST_PER_ROW_SMOOTH_WDOWN", "1");
        assert!(gpu_fast_per_row_smooth_wdown());
        std::env::set_var("GERU_GPU_FAST_PER_ROW_SMOOTH_WDOWN", "false");
        assert!(!gpu_fast_per_row_smooth_wdown());
        match prev {
            Some(v) => std::env::set_var("GERU_GPU_FAST_PER_ROW_SMOOTH_WDOWN", v),
            None => std::env::remove_var("GERU_GPU_FAST_PER_ROW_SMOOTH_WDOWN"),
        }
    }

    #[test]
    fn pass_env_guard_caches_gpu_flags_and_restores_dynamic_reads() {
        use super::{
            PassEnvGuard, flag_set_to_1, gpu_collapse_l1_enabled, gpu_factor_l0_enabled,
            gpu_imma_enabled, gpu_imma_per_row,
        };

        let vars = [
            "GERU_GPU_IMMA",
            "GERU_GPU_IMMA_PER_ROW",
            "GERU_GPU_COLLAPSE_L1",
            "GERU_GPU_FACTOR_L0",
        ];
        let saved: Vec<Option<std::ffi::OsString>> =
            vars.iter().map(std::env::var_os).collect();
        for v in &vars {
            std::env::remove_var(v);
        }

        // Dynamic defaults when unguarded
        assert!(gpu_imma_enabled());
        assert!(!gpu_imma_per_row());
        assert!(!flag_set_to_1("GERU_GPU_IMMA_PER_ROW"));
        assert!(gpu_collapse_l1_enabled());
        assert!(gpu_factor_l0_enabled());

        // Enter outer PassEnvGuard and verify snapshot is frozen across env mutations
        {
            let _outer = PassEnvGuard::enter();
            std::env::set_var("GERU_GPU_IMMA", "0");
            std::env::set_var("GERU_GPU_IMMA_PER_ROW", "1");
            std::env::set_var("GERU_GPU_COLLAPSE_L1", "0");
            std::env::set_var("GERU_GPU_FACTOR_L0", "0");

            assert!(gpu_imma_enabled());
            assert!(!gpu_imma_per_row());
            assert!(!flag_set_to_1("GERU_GPU_IMMA_PER_ROW"));
            assert!(gpu_collapse_l1_enabled());
            assert!(gpu_factor_l0_enabled());

            // Nested guard must reuse outer snapshot without re-reading env
            {
                let _inner = PassEnvGuard::enter();
                assert!(gpu_imma_enabled());
                assert!(!gpu_imma_per_row());
                assert!(gpu_collapse_l1_enabled());
                assert!(gpu_factor_l0_enabled());
            }

            // Still frozen while outer guard is alive
            assert!(gpu_imma_enabled());
            assert!(!gpu_imma_per_row());
        }

        // After outer drop, dynamic std::env::var reads resume immediately
        assert!(!gpu_imma_enabled());
        assert!(gpu_imma_per_row());
        assert!(flag_set_to_1("GERU_GPU_IMMA_PER_ROW"));
        assert!(!gpu_collapse_l1_enabled());
        assert!(!gpu_factor_l0_enabled());

        for (name, prev) in vars.iter().zip(saved) {
            match prev {
                Some(v) => std::env::set_var(name, v),
                None => std::env::remove_var(name),
            }
        }
    }
}
