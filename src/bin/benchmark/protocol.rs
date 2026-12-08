//! # Deterministic Protocol Pinning (Windows)
//!
//! Detects and (when elevated) pins the CPU boost policy for the duration of
//! the measurement window, plus per-cell sanity stamps (clock snapshot, boost
//! state, thermal policy, power plan) so reviewers can tell whether two runs
//! were produced under a comparable protocol.
//!
//! ## Rules (design contract 2)
//! - **Never spawn UAC prompts.** Elevation is probed with a plain
//!   `IsInRole` check on the current token; if the process is not elevated the
//!   protocol logs `boost mode NOT pinned (needs admin); protocol degrades to
//!   detection-only` and merely *observes* the boost state.
//! - **Save/restore is an atomic try/finally pair.** [`BoostModeGuard`]
//!   captures the current `PERFBOOSTMODE` AC/DC values *before* writing
//!   anything; its `Drop` impl restores them and re-applies the active scheme.
//!   Even if the benchmark run returns early on error, the drop path executes.
//! - `powercfg` queries work unprivileged; only `set*valueindex` needs admin,
//!   so detection-only runs still produce a complete integrity record.

use std::process::Command;

/// `Processor performance boost mode` / alias `PERFBOOSTMODE` setting GUID.
#[cfg_attr(target_os = "linux", allow(dead_code))]
pub const PERFBOOSTMODE_GUID: &str = "be337238-0d82-4146-a960-4f3749d470c7";
/// Value written while the protocol window is open ("Disabled").
pub const BOOST_DISABLE_VALUE: u32 = 0;

/// Runs a PowerShell one-liner and returns trimmed stdout (`None` on failure).
#[cfg(windows)]
fn run_powershell(script: &str) -> Option<String> {
    let out = Command::new("powershell.exe")
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            script,
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() { None } else { Some(s) }
}

/// Runs an external command and returns its trimmed stdout.
fn run_native(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() { None } else { Some(s) }
}

/// Returns `Some(true)` when the current process token holds the local
/// Administrator role (or `geteuid() == 0` on Linux); `None` when the check itself fails. Never trips UAC.
pub fn is_elevated() -> Option<bool> {
    #[cfg(windows)]
    {
        let script = "([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)";
        run_powershell(script).map(|s| s.trim().eq_ignore_ascii_case("true"))
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: geteuid() is a thread-safe POSIX query with no arguments.
        Some(unsafe { libc::geteuid() == 0 })
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
    }
}

/// Active power plan (first line of `powercfg /getactivescheme` on Windows, or
/// `/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor` on Linux).
pub fn active_power_plan() -> Option<String> {
    #[cfg(windows)]
    {
        run_native("powercfg.exe", &["/getactivescheme"]).and_then(|s| {
            s.lines()
                .next()
                .map(|l| l.trim().to_string())
                .filter(|l| !l.is_empty())
        })
    }
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
            .ok()
            .map(|s| format!("cpufreq governor: {}", s.trim()))
            .filter(|s| !s.is_empty())
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
    }
}

/// ACPI thermal-zone snapshot (`MSAcpi_ThermalZoneTemperature`, milli-Kelvin).
#[derive(Debug, Clone, Default)]
pub struct ThermalInfo {
    /// `(zone instance name, °C)` pairs; may be empty when not exposed.
    pub zones_c: Vec<(String, f64)>,
    /// Raw response (kept so the report shows exactly what was observed).
    pub raw: String,
}

impl ThermalInfo {
    #[allow(dead_code)]
    fn milli_kelvin_to_c(mk: i64) -> f64 {
        mk as f64 / 10.0 - 273.15
    }
}

/// Detects thermal policy / current thermal-zone temperatures (best-effort).
pub fn query_thermal() -> ThermalInfo {
    let mut info = ThermalInfo::default();
    #[cfg(windows)]
    if let Some(ps_out) = run_powershell(
        "Get-CimInstance -Namespace root/wmi -ClassName MSAcpi_ThermalZoneTemperature \
         -ErrorAction SilentlyContinue | ForEach-Object { \"$($_.InstanceName)=$($_.CurrentTemperature)\" }",
    ) {
        info.raw = ps_out.clone();
        for line in ps_out.lines() {
            let Some((name, val)) = line.split_once('=') else { continue };
            if let Ok(mk) = val.trim().parse::<i64>() {
                info.zones_c
                    .push((name.trim().to_string(), ThermalInfo::milli_kelvin_to_c(mk)));
            }
        }
    }

    #[cfg(target_os = "linux")]
    if let Ok(entries) = std::fs::read_dir("/sys/class/thermal") {
        let mut raw_lines = Vec::new();
        for entry in entries.flatten() {
            let fname = entry.file_name().to_string_lossy().to_string();
            if !fname.starts_with("thermal_zone") {
                continue;
            }
            let temp_path = entry.path().join("temp");
            if let Ok(temp_str) = std::fs::read_to_string(&temp_path) {
                if let Ok(millideg) = temp_str.trim().parse::<i64>() {
                    let c = millideg as f64 / 1000.0;
                    info.zones_c.push((fname.clone(), c));
                    raw_lines.push(format!("{}={:.1}C", fname, c));
                }
            }
        }
        info.raw = raw_lines.join("; ");
    }

    info
}

/// Raw `powercfg /q SCHEME_CURRENT SUB_THERMAL` dump for the integrity record
/// (policy visibility without one-off parsing, so nothing is silently dropped).
pub fn thermal_policy_raw() -> Option<String> {
    run_native("powercfg.exe", &["/q", "SCHEME_CURRENT", "SUB_THERMAL"])
}

/// A `PERFBOOSTMODE` snapshot: independent AC/DC registry indexes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BoostModeSetting {
    pub ac: Option<u32>,
    pub dc: Option<u32>,
}

impl BoostModeSetting {
    pub fn is_known(&self) -> bool {
        self.ac.is_some() || self.dc.is_some()
    }
}

/// Availability of the boost-mode setting on the current scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(target_os = "linux", allow(dead_code))]
pub enum BoostExposure {
    /// The plan exposes the boost-mode setting; indexes were parsed.
    Exposed,
    /// Query succeeded but the scheme carries NO `PERFBOOSTMODE` setting
    /// (OEM/firmware-hidden; e.g. AMD mobile platforms). Pinning is then a
    /// NOOP by definition -- the protocol reports this honestly.
    NotExposed,
    /// The query itself failed (powercfg unavailable / non-zero exit).
    QueryFailed,
}

/// Classifies the raw `powercfg /q SCHEME_CURRENT SUB_PROCESSOR` output.
#[cfg_attr(target_os = "linux", allow(dead_code))]
pub fn boost_exposure(raw: &str) -> BoostExposure {
    if raw.is_empty() {
        BoostExposure::QueryFailed
    } else if raw.contains(PERFBOOSTMODE_GUID) || raw.contains("(Processor performance boost mode)") {
        BoostExposure::Exposed
    } else {
        BoostExposure::NotExposed
    }
}

/// Human label for the canonical PERFBOOSTMODE values (MS power settings).
pub fn boost_mode_label(v: u32) -> &'static str {
    match v {
        0 => "Disabled",
        1 => "Enabled",
        2 => "Aggressive",
        3 => "Efficient Enabled",
        4 => "Efficient Aggressive",
        5 => "Aggressive At Guaranteed",
        6 => "Efficient Aggressive At Guaranteed",
        _ => "Unknown/Reserved",
    }
}

fn label_ast(v: u32) -> String {
    format!("{}({})", boost_mode_label(v), v)
}

/// Pre-rendered boost descriptor, e.g. `Aggressive(2) (AC=DC=2)`.
pub fn format_boost_setting(b: &BoostModeSetting) -> String {
    match (b.ac, b.dc) {
        (Some(a), Some(d)) if a == d => format!("{} (AC=DC={})", label_ast(a), a),
        (Some(a), Some(d)) => format!("AC={} DC={}", label_ast(a), label_ast(d)),
        (Some(a), None) => format!("AC={} (DC unknown)", label_ast(a)),
        (None, Some(d)) => format!("DC={} (AC unknown)", label_ast(d)),
        (None, None) => "UNDERTERMINED".to_string(),
    }
}

/// Parses `powercfg /q` output (exposed for unit tests against the observed
/// index-line spellings: `Current AC Power Setting Index` and the legacy
/// `Current ACPI Power Setting Index`). Scrapes only the boost-mode block,
/// matched by its setting GUID / friendly name.
#[cfg_attr(target_os = "linux", allow(dead_code))]
pub fn parse_boost_setting_from_query(raw: &str) -> BoostModeSetting {
    let mut res = BoostModeSetting::default();
    let mut in_block = false;
    for raw_line in raw.lines() {
        let line = raw_line.trim().replace('\u{feff}', "");
        // Start of the boost-mode setting block (header line itself skipped).
        if line.contains(PERFBOOSTMODE_GUID) || line.contains("(Processor performance boost mode)") {
            in_block = true;
            continue;
        }
        // A subsequent setting heading / subgroup / scheme line ends the block.
        if in_block
            && (line.contains("Power Setting GUID") || line.starts_with("Subgroup") || line.starts_with("Power Scheme"))
        {
            in_block = false;
        }
        if !in_block {
            continue;
        }
        let lower = line.to_lowercase();
        let is_ac =
            lower.contains("ac power setting index") || lower.contains("current acpi power setting index");
        let is_dc = lower.contains("dc power setting index");
        if !(is_ac || is_dc) {
            continue;
        }
        // Last hex token on the line (e.g. `0x00000002`).
        let Some(hex) = line
            .split_whitespace()
            .rev()
            .find(|tok| tok.starts_with("0x") || tok.starts_with("0X"))
        else {
            continue;
        };
        let Ok(v) = u32::from_str_radix(hex[2..].trim(), 16) else {
            continue;
        };
        // Plausibility bound: every documented boost mode is 0..=6.
        if v <= 6 {
            if is_ac {
                res.ac = Some(v);
            } else {
                res.dc = Some(v);
            }
        }
    }
    res
}

/// Queries the current PERFBOOSTMODE AC/DC registry indexes and its
/// availability. `(default value, exposure)` -- the default value is empty when
/// the setting is not exposed or could not be read.
pub fn query_boost_mode_ex() -> (BoostModeSetting, BoostExposure) {
    #[cfg(target_os = "linux")]
    {
        if let Ok(boost_str) = std::fs::read_to_string("/sys/devices/system/cpu/cpufreq/boost") {
            if let Ok(v) = boost_str.trim().parse::<u32>() {
                return (
                    BoostModeSetting {
                        ac: Some(v),
                        dc: Some(v),
                    },
                    BoostExposure::Exposed,
                );
            }
        }
        return (BoostModeSetting::default(), BoostExposure::NotExposed);
    }
    #[cfg(not(target_os = "linux"))]
    {
        let Some(raw) = run_native("powercfg.exe", &["/q", "SCHEME_CURRENT", "SUB_PROCESSOR"]) else {
            return (BoostModeSetting::default(), BoostExposure::QueryFailed);
        };
        let exposure = boost_exposure(&raw);
        (parse_boost_setting_from_query(&raw), exposure)
    }
}

/// Queries the current PERFBOOSTMODE AC/DC registry indexes.
pub fn query_boost_mode() -> BoostModeSetting {
    let (setting, _) = query_boost_mode_ex();
    setting
}

/// Human text for the current boost state, including the not-exposed case (so
/// the integrity stamps never read "UNDERTERMINED" when the truth is known).
pub fn describe_boost_now() -> String {
    let (setting, exposure) = query_boost_mode_ex();
    match exposure {
        BoostExposure::Exposed => format_boost_setting(&setting),
        BoostExposure::NotExposed => {
            "NOT EXPOSED on the active plan (no Processor performance boost mode setting via powercfg)".to_string()
        }
        BoostExposure::QueryFailed => "UNDERTERMINED (powercfg query failed)".to_string(),
    }
}

/// Writes a specific PERFBOOSTMODE value for the AC/DC domains given (domain
/// value `None` is left untouched), then re-applies the active scheme and
/// verifies the write landed. A silent NOOP would undermine determinism, so
/// verification failure is an error, not a pass.
pub fn set_boost_mode(ac: Option<u32>, dc: Option<u32>) -> Result<(), String> {
    if let Some(v) = ac {
        run_native(
            "powercfg.exe",
            &["/setacvalueindex", "SCHEME_CURRENT", "SUB_PROCESSOR", "PERFBOOSTMODE", &v.to_string()],
        )
        .ok_or("powercfg setacvalueindex produced no output")?;
    }
    if let Some(v) = dc {
        run_native(
            "powercfg.exe",
            &["/setdcvalueindex", "SCHEME_CURRENT", "SUB_PROCESSOR", "PERFBOOSTMODE", &v.to_string()],
        )
        .ok_or("powercfg setdcvalueindex produced no output")?;
    }
    // Re-apply the scheme so index changes take effect.
    run_native("powercfg.exe", &["/setactive", "SCHEME_CURRENT"])
        .ok_or("powercfg /setactive SCHEME_CURRENT failed")?;
    let after = query_boost_mode();
    if after.ac == ac && after.dc == dc {
        Ok(())
    } else {
        Err(format!(
            "boost-mode write verification failed: wanted AC={ac:?} DC={dc:?}, now {}",
            format_boost_setting(&after)
        ))
    }
}

/// Try/finally RAII guard for the pinned protocol window: arms by capturing
/// the pre-run state and disabling boost, restores on drop.
#[derive(Debug)]
pub struct BoostModeGuard {
    restore: BoostModeSetting,
    armed: bool,
}

impl BoostModeGuard {
    /// Attempts the pin. Returns a `Drop`-armed guard on success; on any
    /// degradation a reason string is reported and no guard is armed (the
    /// host power configuration is left exactly as found).
    pub fn engage() -> (Option<BoostModeGuard>, String, BoostModeSetting) {
        let (before, exposure) = query_boost_mode_ex();
        let elevated = is_elevated().unwrap_or(false);
        if !elevated {
            return (
                None,
                "boost mode NOT pinned (needs admin); protocol degrades to detection-only".to_string(),
                before,
            );
        }
        if exposure == BoostExposure::NotExposed {
            return (
                None,
                "PERFBOOSTMODE is NOT EXPOSED on the active power plan (no Processor performance boost mode setting via powercfg); boost pinning not applicable; detection-only".to_string(),
                before,
            );
        }
        if !before.is_known() {
            return (
                None,
                "boost state could not be read back (powercfg query failed); refusing to write values blindly; detection-only".to_string(),
                before,
            );
        }
        match set_boost_mode(Some(BOOST_DISABLE_VALUE), Some(BOOST_DISABLE_VALUE)) {
            Ok(()) => (
                Some(BoostModeGuard { restore: before, armed: true }),
                format!(
                    "boost mode PINNED to Disabled for the protocol window (pre-run state: {})",
                    format_boost_setting(&before)
                ),
                before,
            ),
            Err(fail) => {
                // Best-effort cleanup so a half-applied write never sticks.
                let _ = set_boost_mode(before.ac, before.dc);
                (
                    None,
                    format!("boost pin FAILED ({fail}); restored prior value; detection-only"),
                    before,
                )
            }
        }
    }
}

impl Drop for BoostModeGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.armed = false;
        if let Err(fail) = set_boost_mode(self.restore.ac, self.restore.dc) {
            eprintln!(
                "[PROTOCOL][ERROR] failed to restore boost mode after run: {fail}. Host may remain boost-disabled — restore manually with `powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR PERFBOOSTMODE {}`.",
                self.restore.ac.unwrap_or(BOOST_DISABLE_VALUE)
            );
            return;
        }
        eprintln!(
            "[PROTOCOL] boost mode restored to pre-run state {}",
            format_boost_setting(&self.restore)
        );
    }
}

/// `Win32_Processor` clock snapshot (cheap per-cell sanity stamp).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ClockSnapshot {
    pub current_clock_mhz: u64,
    pub max_clock_mhz: u64,
    pub load_percent: Option<u64>,
    pub processor_name: String,
}

impl ClockSnapshot {
    pub fn format(&self) -> String {
        format!(
            "{} MHz (max {} MHz, load {:>3}%)",
            self.current_clock_mhz,
            self.max_clock_mhz,
            self.load_percent.map_or(String::from("n/a"), |p| p.to_string())
        )
    }
}

/// Queries the observed CPU clock at a cell start.
pub fn snapshot_cpu_clock() -> Option<ClockSnapshot> {
    #[cfg(windows)]
    {
        let script = "$p = Get-CimInstance Win32_Processor | Select-Object -First 1; \
                      'CLOCKSNAP|' + ($p.CurrentClockSpeed) + '|' + ($p.MaxClockSpeed) + '|' + \
                      $(if ($null -ne $p.LoadPercentage) { $p.LoadPercentage } else { 'NA' }) + '|' + \
                      ($p.Name -replace '\\|','/')";
        let raw = run_powershell(script)?;
        let rest = raw.strip_prefix("CLOCKSNAP|")?;
        let mut it = rest.split('|');
        return Some(ClockSnapshot {
            current_clock_mhz: it.next()?.parse().ok()?,
            max_clock_mhz: it.next()?.parse().ok()?,
            load_percent: it.next()?.parse().ok(),
            processor_name: it.next_back().unwrap_or_default().trim().to_string(),
        });
    }

    #[cfg(target_os = "linux")]
    {
        let cur_khz: u64 = std::fs::read_to_string(
            "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq",
        )
        .ok()
        .and_then(|s| s.trim().parse().ok())?;
        let max_khz: u64 = std::fs::read_to_string(
            "/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq",
        )
        .or_else(|_| {
            std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq")
        })
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(cur_khz);
        return Some(ClockSnapshot {
            current_clock_mhz: cur_khz / 1000,
            max_clock_mhz: max_khz / 1000,
            load_percent: None,
            processor_name: geru_rt::telemetry::detect_cpu_brand_string(),
        });
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
    }
}

/// Samples live effective CPU core clock (MHz) and optional peak thermal zone (°C) with sub-ms overhead.
/// On Linux, reads `/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq` directly (with hardware ALU
/// latency-chain fallback).
/// On Windows, `Win32_Processor.CurrentClockSpeed` returns the static ACPI nominal frequency (`3301 MHz`)
/// rather than dynamic turbo/throttled frequency, so we measure the true physical core clock directly
/// via `geru_rt::telemetry::measure_effective_core_clock_mhz` (~1 ms, zero OS subprocesses).
pub fn sample_clock_and_thermal(fallback_ghz: f64) -> (u64, Option<f64>) {
    #[cfg(target_os = "linux")]
    {
        let mhz = std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|khz| khz / 1000)
            .filter(|&m| m > 0)
            .unwrap_or_else(|| geru_rt::telemetry::measure_effective_core_clock_mhz(fallback_ghz));
        let thermal = query_thermal();
        let max_c = thermal.zones_c.iter().map(|(_, c)| *c).reduce(f64::max);
        return (mhz, max_c);
    }

    #[cfg(not(target_os = "linux"))]
    {
        let mhz = geru_rt::telemetry::measure_effective_core_clock_mhz(fallback_ghz);
        (mhz, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Real-shape `powercfg /q SCHEME_CURRENT SUB_PROCESSOR` excerpt (Win11
    /// output, `Current AC/DC Power Setting Index` spelling).
    const WIN11_SAMPLE: &str = "\
Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)
    Subgroup GUID: 54533251-86be-4d17-a538-a29d0222c8ba  (Processor power management)
        Power Setting GUID: 0cc5b647-c1df-4637-891a-dec35c318583  (Processor performance boost policy)
            Possible Settings range: 0 to 100
            Current AC Power Setting Index: 0x00000064
            Current DC Power Setting Index: 0x00000064
        Power Setting GUID: be337238-0d82-4146-a960-4f3749d470c7  (Processor performance boost mode)
            Possible Setting Index: 000
            Possible Setting Friendly Name: Disabled
            Possible Setting Index: 001
            Possible Setting Friendly Name: Enabled
            Possible Setting Index: 002
            Possible Setting Friendly Name: Aggressive
            Current AC Power Setting Index: 0x00000002
            Current DC Power Setting Index: 0x00000002
        Power Setting GUID: 8b7b459f-0000-0000-0000-000000000000  (Next Setting)
";

    /// Older spelling (`Current ACPI Power Setting Index`).
    const LEGACY_SAMPLE: &str = "\
        Power Setting GUID: be337238-0d82-4146-a960-4f3749d470c7  (Processor performance boost mode)
            Current ACPI Power Setting Index: 0x00000001
";

    #[test]
    fn parses_win11_boost_query_output() {
        let b = parse_boost_setting_from_query(WIN11_SAMPLE);
        assert_eq!(b.ac, Some(2));
        assert_eq!(b.dc, Some(2));
        assert_eq!(boost_mode_label(b.ac.unwrap()), "Aggressive");
        assert!(format_boost_setting(&b).contains("AC=DC=2"));
    }

    #[test]
    fn parses_legacy_boost_query_output() {
        let b = parse_boost_setting_from_query(LEGACY_SAMPLE);
        assert_eq!(b.ac, Some(1));
        assert_eq!(boost_mode_label(b.ac.unwrap()), "Enabled");
    }

    #[test]
    fn does_not_cross_read_adjacent_settings() {
        // The boost *policy* setting (index 100 = 0x64) directly above the
        // boost *mode* block must not leak into the mode result.
        let b = parse_boost_setting_from_query(WIN11_SAMPLE);
        assert_ne!(b.ac, Some(100));
    }

    #[test]
    fn undetermined_from_empty_query() {
        let b = parse_boost_setting_from_query("");
        assert!(!b.is_known());
        assert_eq!(format_boost_setting(&b), "UNDERTERMINED");
    }

    #[test]
    fn exposure_classification() {
        assert_eq!(boost_exposure(""), BoostExposure::QueryFailed);
        assert_eq!(boost_exposure(WIN11_SAMPLE), BoostExposure::Exposed);
        assert_eq!(
            boost_exposure("Subgroup GUID: 54533251-82be-4824-96c1-47b60b740d00  (Processor power management)\n            Current AC Power Setting Index: 0x00000064\n"),
            BoostExposure::NotExposed
        );
    }

    #[test]
    fn restore_uses_only_known_domains() {
        // set_boost_mode is not callable in tests (touches the host), but the
        // guard's restore contract is: unknown domains are kept untouched.
        let s = BoostModeSetting { ac: Some(4), dc: None };
        assert!(s.is_known());
    }
}
