// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Command-line argument parsing and runtime configuration for `geru-server`.

use std::fmt;
use std::net::IpAddr;
use std::path::Path;

use geru_format::sanitize_for_terminal;
use geru_rt::geru_env::parse_memory_budget_mb_arg;
use geru_rt::types::DevicePreference;

pub const DEFAULT_HOST: &str = "127.0.0.1";
pub const DEFAULT_PORT: u16 = 8080;
pub const DEFAULT_MAX_BODY_MB: usize = 16;
pub const DEFAULT_MAX_QUEUE: usize = 64;
pub const DEFAULT_REQUEST_TIMEOUT_SECS: u64 = 60;

/// Parsed configuration for the HTTP embeddings server.
#[derive(Clone)]
pub struct ServerConfig {
    pub model_path: Option<String>,
    pub host: String,
    pub port: u16,
    pub model_name: Option<String>,
    pub device: DevicePreference,
    pub threads: Option<usize>,
    pub max_ram_mb: Option<u64>,
    pub max_vram_mb: Option<u64>,
    pub api_key: Option<String>,
    pub max_body_mb: usize,
    pub max_queue: usize,
    pub request_timeout_secs: u64,
}

impl fmt::Debug for ServerConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ServerConfig")
            .field("model_path", &self.model_path)
            .field("host", &self.host)
            .field("port", &self.port)
            .field("model_name", &self.model_name)
            .field("device", &self.device)
            .field("threads", &self.threads)
            .field("max_ram_mb", &self.max_ram_mb)
            .field("max_vram_mb", &self.max_vram_mb)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("max_body_mb", &self.max_body_mb)
            .field("max_queue", &self.max_queue)
            .field("request_timeout_secs", &self.request_timeout_secs)
            .finish()
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            model_path: None,
            host: DEFAULT_HOST.to_string(),
            port: DEFAULT_PORT,
            model_name: None,
            device: DevicePreference::Auto,
            threads: None,
            max_ram_mb: None,
            max_vram_mb: None,
            api_key: None,
            max_body_mb: DEFAULT_MAX_BODY_MB,
            max_queue: DEFAULT_MAX_QUEUE,
            request_timeout_secs: DEFAULT_REQUEST_TIMEOUT_SECS,
        }
    }
}

impl ServerConfig {
    /// Returns the maximum request body size in bytes.
    pub fn max_body_bytes(&self) -> usize {
        self.max_body_mb.saturating_mul(1024 * 1024)
    }
}

/// Outcome of CLI argument parsing.
#[derive(Debug)]
pub enum ParseOutcome {
    Run(ServerConfig),
    ExitInfo(String),
}

/// Formats the CLI usage text.
pub fn format_usage() -> String {
    let mut out = String::new();
    out.push_str("GERu OpenAI-compatible Embeddings Server\n\n");
    out.push_str("Usage:\n");
    out.push_str("  geru-server --model <path.geru|path.gguf> [options]\n\n");
    out.push_str("Options:\n");
    out.push_str("  -h, --help                         Show this help message and exit\n");
    out.push_str("  -V, --version                      Show version information and exit\n");
    out.push_str("      --model <path>                 Path to a .geru or .gguf model file\n");
    out.push_str("      --host <addr>                  Bind address (default: 127.0.0.1)\n");
    out.push_str("      --port <u16>                   Listen port (default: 8080)\n");
    out.push_str("      --model-name <alias>           Model ID exposed on /v1/models and /v1/embeddings\n");
    out.push_str("      --device <backend>             auto (default), gpu, cuda, vulkan, or cpu\n");
    out.push_str("      --threads <n>                  CPU worker thread count\n");
    out.push_str("      --max-ram-mb <MiB|auto>        Host RAM ceiling in MiB or 'auto' (default)\n");
    out.push_str("      --max-vram-mb <MiB|auto>       Process-total GPU VRAM ceiling in MiB or 'auto'\n");
    out.push_str("      --api-key <secret>             Require Bearer token on /v1/* (or GERU_API_KEY env)\n");
    out.push_str("      --max-body-mb <MiB>            Max HTTP request body size in MiB (default: 16)\n");
    out.push_str("      --max-queue <n>                Max queued embedding requests (default: 64)\n");
    out.push_str("      --request-timeout-secs <secs>  Per-request inference timeout in seconds (default: 60)\n");
    out
}

/// Parses CLI arguments from the process environment.
pub fn parse_cli_args() -> Result<ParseOutcome, String> {
    let args: Vec<String> = std::env::args().collect();
    let env_api_key = std::env::var("GERU_API_KEY").ok();
    parse_args_with_env(&args, env_api_key.as_deref())
}

/// Parses an argument slice with an optional `GERU_API_KEY` fallback.
pub fn parse_args_with_env(
    args: &[String],
    env_api_key: Option<&str>,
) -> Result<ParseOutcome, String> {
    let mut cfg = ServerConfig::default();
    let mut i = 1usize;

    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-h" | "--help" => {
                return Ok(ParseOutcome::ExitInfo(format_usage()));
            }
            "-V" | "--version" => {
                return Ok(ParseOutcome::ExitInfo(format!(
                    "geru-server {}",
                    env!("CARGO_PKG_VERSION")
                )));
            }
            "--model" => {
                let val = next_value(args, &mut i, "--model", true)?;
                cfg.model_path = Some(val.to_string());
            }
            "--host" => {
                let val = next_value(args, &mut i, "--host", true)?;
                if val.chars().any(|c| c.is_whitespace() || c.is_control()) {
                    return Err("Invalid --host value: whitespace and control characters are not allowed".to_string());
                }
                cfg.host = val.to_string();
            }
            "--port" => {
                let val = next_value(args, &mut i, "--port", true)?;
                cfg.port = val.parse::<u16>().map_err(|_| {
                    format!(
                        "Invalid --port value '{}': expected 0..=65535",
                        sanitize_for_terminal(val)
                    )
                })?;
            }
            "--model-name" => {
                let val = next_value(args, &mut i, "--model-name", true)?;
                if val.trim().is_empty() {
                    return Err("--model-name requires a non-empty string".to_string());
                }
                cfg.model_name = Some(val.to_string());
            }
            "--device" => {
                let val = next_value(args, &mut i, "--device", true)?;
                cfg.device = DevicePreference::parse(val).map_err(|e| sanitize_for_terminal(&e))?;
            }
            "--threads" => {
                let val = next_value(args, &mut i, "--threads", true)?;
                let parsed = val.parse::<usize>().ok().filter(|&v| v > 0).ok_or_else(|| {
                    format!(
                        "Invalid --threads value '{}': expected positive integer",
                        sanitize_for_terminal(val)
                    )
                })?;
                cfg.threads = Some(parsed);
            }
            "--max-ram-mb" => {
                let val = next_value(args, &mut i, "--max-ram-mb", true)?;
                cfg.max_ram_mb = parse_memory_budget_mb_arg(val, "--max-ram-mb")
                    .map_err(|e| sanitize_for_terminal(&e))?;
            }
            "--max-vram-mb" => {
                let val = next_value(args, &mut i, "--max-vram-mb", true)?;
                cfg.max_vram_mb = parse_memory_budget_mb_arg(val, "--max-vram-mb")
                    .map_err(|e| sanitize_for_terminal(&e))?;
            }
            "--api-key" => {
                let val = next_value(args, &mut i, "--api-key", false)?;
                if val.is_empty() {
                    return Err("--api-key requires a non-empty secret".to_string());
                }
                cfg.api_key = Some(val.to_string());
            }
            "--max-body-mb" => {
                let val = next_value(args, &mut i, "--max-body-mb", true)?;
                let parsed = val.parse::<usize>().ok().filter(|&v| v > 0).ok_or_else(|| {
                    format!(
                        "Invalid --max-body-mb value '{}': expected positive integer",
                        sanitize_for_terminal(val)
                    )
                })?;
                if parsed.checked_mul(1024 * 1024).is_none() {
                    return Err(format!(
                        "--max-body-mb value '{}' overflows usize",
                        sanitize_for_terminal(val)
                    ));
                }
                cfg.max_body_mb = parsed;
            }
            "--max-queue" => {
                let val = next_value(args, &mut i, "--max-queue", true)?;
                let parsed = val.parse::<usize>().ok().filter(|&v| v > 0).ok_or_else(|| {
                    format!(
                        "Invalid --max-queue value '{}': expected positive integer",
                        sanitize_for_terminal(val)
                    )
                })?;
                if parsed > tokio::sync::Semaphore::MAX_PERMITS {
                    return Err(format!(
                        "--max-queue value '{}' exceeds maximum queue capacity ({})",
                        sanitize_for_terminal(val),
                        tokio::sync::Semaphore::MAX_PERMITS
                    ));
                }
                cfg.max_queue = parsed;
            }
            "--request-timeout-secs" => {
                let val = next_value(args, &mut i, "--request-timeout-secs", true)?;
                let parsed = val.parse::<u64>().ok().filter(|&v| v > 0).ok_or_else(|| {
                    format!(
                        "Invalid --request-timeout-secs value '{}': expected positive integer",
                        sanitize_for_terminal(val)
                    )
                })?;
                cfg.request_timeout_secs = parsed;
            }
            other => {
                let safe = sanitize_for_terminal(other);
                if other.starts_with('-') {
                    return Err(format!("Unknown option '{}'", safe));
                }
                return Err(format!("Unexpected positional argument '{}'", safe));
            }
        }
        i += 1;
    }

    if cfg.api_key.is_none() {
        if let Some(env_val) = env_api_key {
            if !env_val.is_empty() {
                cfg.api_key = Some(env_val.to_string());
            }
        }
    }

    if cfg.device == DevicePreference::Cpu && cfg.max_vram_mb.is_some() {
        return Err(
            "--max-vram-mb cannot be combined with --device cpu (GPU is disabled; use --max-ram-mb instead)"
                .to_string(),
        );
    }

    Ok(ParseOutcome::Run(cfg))
}

fn next_value<'a>(
    args: &'a [String],
    idx: &mut usize,
    flag: &str,
    reject_flag_like: bool,
) -> Result<&'a str, String> {
    if *idx + 1 >= args.len() {
        return Err(format!("{} requires an argument", flag));
    }
    let val = args[*idx + 1].as_str();
    if val.trim().is_empty() {
        return Err(format!("{} requires a non-empty argument", flag));
    }
    if reject_flag_like && (val.starts_with("--") || val == "-h" || val == "-V") {
        return Err(format!(
            "{} requires a value before '{}'",
            flag,
            sanitize_for_terminal(val)
        ));
    }
    *idx += 1;
    Ok(val)
}

/// Resolves the advertised model name from `--model-name`, model metadata `general.name`,
/// or a sanitized file stem fallback.
pub fn resolve_model_name(
    cli_alias: Option<&str>,
    metadata_general_name: Option<&str>,
    model_path: &Path,
) -> String {
    if let Some(alias) = cli_alias {
        let trimmed = alias.trim();
        if !trimmed.is_empty() {
            return sanitize_for_terminal(trimmed);
        }
    }
    if let Some(meta_name) = metadata_general_name {
        let trimmed = meta_name.trim();
        if !trimmed.is_empty() {
            return sanitize_for_terminal(trimmed);
        }
    }
    if let Some(stem) = model_path.file_stem().and_then(|s| s.to_str()) {
        let trimmed = stem.trim();
        if !trimmed.is_empty() {
            return sanitize_for_terminal(trimmed);
        }
    }
    "geru-model".to_string()
}

/// Returns true if `host` refers to a loopback address (`127.0.0.0/8`, `::1`, or `localhost`).
pub fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim().trim_start_matches('[').trim_end_matches(']');
    if trimmed.eq_ignore_ascii_case("localhost") {
        return true;
    }
    trimmed
        .parse::<IpAddr>()
        .map(|ip| ip.is_loopback())
        .unwrap_or(false)
}

/// Returns a startup warning message if binding to a non-loopback address without API key auth.
pub fn startup_bind_warning(host: &str, has_api_key: bool) -> Option<&'static str> {
    if !has_api_key && !is_loopback_host(host) {
        Some(
            "[WARN] Binding to a non-loopback address without --api-key or GERU_API_KEY; /v1/* endpoints are unauthenticated.",
        )
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vec_args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn parse_defaults_and_env_api_key() {
        let args = vec_args(&["geru-server", "--model", "model.geru"]);
        let ParseOutcome::Run(cfg) = parse_args_with_env(&args, Some("secret-env-key")).unwrap()
        else {
            panic!("expected Run");
        };
        assert_eq!(cfg.model_path.as_deref(), Some("model.geru"));
        assert_eq!(cfg.host, "127.0.0.1");
        assert_eq!(cfg.port, 8080);
        assert_eq!(cfg.max_body_mb, 16);
        assert_eq!(cfg.max_queue, 64);
        assert_eq!(cfg.request_timeout_secs, 60);
        assert_eq!(cfg.api_key.as_deref(), Some("secret-env-key"));
    }

    #[test]
    fn cli_api_key_overrides_env_and_debug_redacts_secret() {
        let args = vec_args(&[
            "geru-server",
            "--model",
            "m.gguf",
            "--api-key",
            "cli-secret-token",
            "--host",
            "0.0.0.0",
            "--port",
            "9090",
            "--max-body-mb",
            "32",
            "--max-queue",
            "128",
            "--request-timeout-secs",
            "120",
        ]);
        let ParseOutcome::Run(cfg) = parse_args_with_env(&args, Some("env-secret")).unwrap()
        else {
            panic!("expected Run");
        };
        assert_eq!(cfg.api_key.as_deref(), Some("cli-secret-token"));
        assert_eq!(cfg.host, "0.0.0.0");
        assert_eq!(cfg.port, 9090);
        assert_eq!(cfg.max_body_bytes(), 32 * 1024 * 1024);
        assert_eq!(cfg.max_queue, 128);
        assert_eq!(cfg.request_timeout_secs, 120);
        let dbg = format!("{:?}", cfg);
        assert!(!dbg.contains("cli-secret-token"));
        assert!(dbg.contains("[REDACTED]"));
    }

    #[test]
    fn model_name_precedence_and_sanitization() {
        let p = Path::new("/tmp/my\x1bmodel.gguf");
        assert_eq!(
            resolve_model_name(Some("custom-alias"), Some("meta-name"), p),
            "custom-alias"
        );
        assert_eq!(
            resolve_model_name(None, Some("  Qwen3-Embedding  "), p),
            "Qwen3-Embedding"
        );
        assert_eq!(
            resolve_model_name(None, Some("   "), p),
            "my\\u{001b}model"
        );
        assert_eq!(
            resolve_model_name(None, None, Path::new("")),
            "geru-model"
        );
    }

    #[test]
    fn non_loopback_warning_logic() {
        assert!(startup_bind_warning("127.0.0.1", false).is_none());
        assert!(startup_bind_warning("::1", false).is_none());
        assert!(startup_bind_warning("localhost", false).is_none());
        assert!(startup_bind_warning("0.0.0.0", false).is_some());
        assert!(startup_bind_warning("0.0.0.0", true).is_none());
        assert!(startup_bind_warning("192.168.1.10", false).is_some());
    }

    #[test]
    fn rejects_invalid_numeric_flags_and_cpu_vram_conflict() {
        let huge_queue = usize::MAX.to_string();
        for bad in [
            vec_args(&["geru-server", "--port", "70000"]),
            vec_args(&["geru-server", "--max-body-mb", "0"]),
            vec_args(&["geru-server", "--max-queue", "0"]),
            vec_args(&["geru-server", "--max-queue", &huge_queue]),
            vec_args(&["geru-server", "--request-timeout-secs", "0"]),
            vec_args(&["geru-server", "--threads", "0"]),
            vec_args(&["geru-server", "--device", "cpu", "--max-vram-mb", "512"]),
            vec_args(&["geru-server", "--unknown-flag"]),
        ] {
            assert!(parse_args_with_env(&bad, None).is_err(), "expected err for {:?}", bad);
        }
    }

    #[test]
    fn cli_errors_sanitize_control_characters() {
        for args in [
            vec_args(&["geru-server", "--port", "\x1b[31mbad"]),
            vec_args(&["geru-server", "--threads", "\x1b[2J0"]),
            vec_args(&["geru-server", "--\x1b[31munknown"]),
            vec_args(&["geru-server", "pos\x1b[31marg"]),
            vec_args(&["geru-server", "--port", "--\x1b[31mnext"]),
            vec_args(&["geru-server", "--device", "\x1b[31mbad"]),
            vec_args(&["geru-server", "--max-ram-mb", "\x1b[31mbad"]),
            vec_args(&["geru-server", "--max-vram-mb", "\x1b[31m0"]),
        ] {
            let err = parse_args_with_env(&args, None).unwrap_err();
            assert!(!err.contains('\x1b'), "raw escape leaked in error: {err:?}");
            assert!(err.contains("\\u{001b}"), "expected escaped escape in error: {err:?}");
        }
    }
}
