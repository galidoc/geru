// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Integration and unit tests for Tier 1 (panic hook), Tier 2 (OS signal/SEH handler),
//! Tier 3 (`--log-file` exclusive diagnostic log), and build provenance (`build_info` / `--doctor`).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use geru_rt::diagnostics::{
    build_info, format_crash_details_append, format_crash_signal_report, format_isa_mask_into_buf,
    format_panic_report, opcode_read_len_within_page, pack_breadcrumb, redact_backtrace_paths,
    redact_error_paths, redact_inline_user_paths, redact_path_to_basename, sanitize_log_value,
    set_backend_from_str, set_cpu_isa_mask, set_isa_tier_from_str, set_layer, set_mode_from_str,
    set_model_context, set_op, set_pass_dims, set_stage, snapshot_breadcrumb, unpack_breadcrumb,
    BreadcrumbSnapshot, CrashSignalDetails, DiagnosticLog, ExecOp, ExecStage, StackBuf,
    MAX_LOG_BYTES,
};
use geru_rt::generator::{generate_canonical_gguf_v3, ModelArchPreset};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);
static GLOBAL_LOG_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
static GLOBAL_BREADCRUMB_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("{}_{}_{}_{}", prefix, std::process::id(), nanos, seq));
    std::fs::create_dir_all(&dir).expect("create unique temp dir");
    dir
}

fn check_no_host_leaks(text: &str) {
    let lower = text.to_ascii_lowercase();
    let win_users = ["c:", "users", ""].join("\\");
    let win_users_posix = ["c:", "users", ""].join("/");
    let unix_home = ["", "home", ""].join("/");
    let mac_users = ["", "users", ""].join("/");
    assert!(!lower.contains(&win_users), "leaked Windows user path in:\n{text}");
    assert!(!lower.contains(&win_users_posix), "leaked POSIX-slash Windows user path in:\n{text}");
    assert!(!text.contains(&unix_home), "leaked Unix home path in:\n{text}");
    assert!(!text.contains(&mac_users), "leaked macOS user path in:\n{text}");

    for env_key in ["USERPROFILE", "HOME"] {
        if let Ok(val) = std::env::var(env_key) {
            let trimmed = val.trim();
            if trimmed.len() >= 3 {
                assert!(
                    !lower.contains(&trimmed.to_ascii_lowercase()),
                    "leaked {env_key} in:\n{text}"
                );
            }
        }
    }
    for env_key in ["USERNAME", "USER"] {
        if let Ok(val) = std::env::var(env_key) {
            let trimmed = val.trim();
            if trimmed.len() >= 3 {
                let user_l = trimmed.to_ascii_lowercase();
                assert!(
                    !lower.contains(&format!("\\{user_l}\\"))
                        && !lower.contains(&format!("/{user_l}/")),
                    "leaked {env_key} path segment in:\n{text}"
                );
            }
        }
    }
}

#[test]
fn test_build_info_non_empty_and_no_host_leaks() {
    let bi = build_info();
    assert!(!bi.version.is_empty());
    assert!(!bi.git_sha.is_empty());
    assert!(!bi.target.is_empty());
    assert!(!bi.profile.is_empty());

    check_no_host_leaks(&bi.version);
    check_no_host_leaks(&bi.git_sha);
    check_no_host_leaks(&bi.target);
    check_no_host_leaks(&bi.profile);
}

#[test]
fn test_breadcrumb_pack_unpack_all_stages_and_boundary_layers() {
    let boundary_layers = [0u16, 1, 35, u16::MAX];
    let backend_codes = [0u8, 1, 2, 3, 4, 5];
    let isa_codes = [0u8, 1, 2, 3, 4, 5, 6];
    let mode_codes = [0u8, 1, 2, 3, 4, 5];

    for &stage in &ExecStage::ALL {
        for &layer in &boundary_layers {
            for &b in &backend_codes {
                for &isa in &isa_codes {
                    for &m in &mode_codes {
                        let packed = pack_breadcrumb(stage, layer, b, isa, m);
                        let snap: BreadcrumbSnapshot = unpack_breadcrumb(packed);
                        assert_eq!(snap.stage, stage);
                        assert_eq!(snap.stage_raw, stage as u16);
                        assert_eq!(snap.layer_idx, layer);
                        assert_eq!(snap.op, ExecOp::None);
                        assert_eq!(snap.backend_code, b);
                        assert_eq!(snap.isa_code, isa);
                        assert_eq!(snap.mode_code, m);
                        assert_eq!(snap.isa_mask, 0);
                        assert_eq!(snap.model_layers, 0);
                        assert_eq!(snap.model_d_model, 0);
                        assert_eq!(snap.seq_len, 0);
                        assert_eq!(snap.batch_size, 0);
                        assert_eq!(snap.threads, 0);
                        assert!(!snap.stage.as_str().is_empty());
                        assert!(!snap.backend.is_empty());
                        assert!(!snap.isa_tier.is_empty());
                        assert!(!snap.mode.is_empty());
                    }
                }
            }
        }
    }
}

#[test]
fn test_stack_buf_and_crash_formatters_safety() {
    let mut bc = unpack_breadcrumb(pack_breadcrumb(ExecStage::LayerForward, 35, 1, 1, 2));
    bc.op = ExecOp::QkvProj;
    bc.isa_mask = 0x01ff;
    bc.model_layers = 28;
    bc.model_d_model = 1024;
    bc.seq_len = 64;
    bc.batch_size = 4;
    bc.threads = 8;
    let bi = build_info();

    // 1. Underflow safety when rip < base_addr + extreme u64::MAX code
    let mut buf = StackBuf::<2560>::new();
    let details_underflow = CrashSignalDetails {
        signal_name: "EXCEPTION_ACCESS_VIOLATION",
        code_val: u64::MAX,
        code_hint: "test extreme code",
        rip: 0x0000_0000_0000_0040,
        base_addr: 0x0000_7FF7_1234_0000,
        base_size: 0x0010_0000,
        mem_addr: Some(0x0000_0000_0000_0010),
        access_kind: Some("read"),
        ntstatus: Some(0xC000_009C),
        opcode_bytes: &[0xc5, 0xfc, 0x28, 0x00],
        stack_frames: &[0x0000_7FF7_1234_2000, 0x0000_7FF5_0000_1000],
    };
    format_crash_signal_report(
        &mut buf,
        &details_underflow,
        bc,
        &bi.version,
        &bi.git_sha,
        &bi.target,
        &bi.profile,
    );
    assert!(!buf.is_truncated());
    let rendered = buf.as_str();
    assert!(rendered.contains("=== GERu CRASH REPORT (SIGNAL) ==="));
    assert!(rendered.contains("0xffffffffffffffff"));
    assert!(rendered.contains("rip        : 0x0000000000000040"));
    assert!(rendered.contains("module_rva : n/a (rip < base_addr)"));
    assert!(rendered.contains("mem_addr   : 0x0000000000000010"));
    assert!(rendered.contains("access_kind: read"));
    assert!(rendered.contains("ntstatus   : 0xc000009c"));
    assert!(rendered.contains("opcode_hex : c5 fc 28 00"));
    assert!(rendered.contains("stack_rvas : rva=0x2000 ext"));
    assert!(!rendered.contains("7ff500001000"));
    assert!(rendered.contains("last_stage=LayerForward last_layer=35 op=qkv_proj"));
    assert!(rendered.contains("isa_mask   : 0x01ff ("));
    assert!(rendered.contains("model      : L28xD1024 seq=64 batch=4 threads=8"));

    // 2. Normal RVA arithmetic
    let mut buf_rva = StackBuf::<2560>::new();
    let details_rva = CrashSignalDetails {
        signal_name: "SIGSEGV",
        code_val: 1,
        code_hint: "SEGV_MAPERR",
        rip: 0x0000_7FF7_1234_1234,
        base_addr: 0x0000_7FF7_1234_0000,
        base_size: 0,
        mem_addr: None,
        access_kind: None,
        ntstatus: None,
        opcode_bytes: &[],
        stack_frames: &[],
    };
    format_crash_signal_report(
        &mut buf_rva,
        &details_rva,
        bc,
        &bi.version,
        &bi.git_sha,
        &bi.target,
        &bi.profile,
    );
    assert!(!buf_rva.is_truncated());
    assert!(buf_rva.as_str().contains("module_rva : 0x0000000000001234"));

    // 3. Truncation safety on tiny buffer (including multi-byte UTF-8 boundary)
    let mut tiny = StackBuf::<64>::new();
    let details_tiny = CrashSignalDetails {
        signal_name: "SIGILL",
        code_val: 2,
        code_hint: "ILL_ILLOPC — αβγδ",
        rip: usize::MAX,
        base_addr: 1,
        base_size: 0,
        mem_addr: None,
        access_kind: None,
        ntstatus: None,
        opcode_bytes: &[],
        stack_frames: &[],
    };
    format_crash_signal_report(
        &mut tiny,
        &details_tiny,
        bc,
        &bi.version,
        &bi.git_sha,
        &bi.target,
        &bi.profile,
    );
    assert!(tiny.is_truncated());
    assert!(tiny.as_bytes().len() <= 64);
    assert!(std::str::from_utf8(tiny.as_bytes()).is_ok());

    // 4. Panic formatter sanitizes payload and location and redacts paths in message
    let panic_banner = format_panic_report(
        "src/engine.rs:100:5",
        "bad\r\npayload\x1b[31m\u{202e}",
        None,
        bc,
        &bi,
    );
    assert!(panic_banner.contains("=== GERu CRASH REPORT (PANIC) ==="));
    assert!(panic_banner.contains("RUST_BACKTRACE=1"));
    assert!(panic_banner.contains("op=qkv_proj"));
    assert!(panic_banner.contains("isa_mask   : 0x01ff ("));
    assert!(panic_banner.contains("model      : L28xD1024 seq=64 batch=4 threads=8"));
    assert!(!panic_banner.contains('\x1b'));
    assert!(!panic_banner.contains('\u{202e}'));
    assert!(panic_banner.contains("bad  payload\\u{001b}[31m\\u{202e}"));

    let win_secret = ["C:", "Users", "Alice", "secret.geru"].join("\\");
    let posix_secret = ["", "home", "bob", "secret.geru"].join("/");
    let panic_msg_paths = format_panic_report(
        "src/engine.rs:100:5",
        &format!("failed opening {win_secret} and {posix_secret}"),
        None,
        bc,
        &bi,
    );
    assert!(panic_msg_paths.contains("failed opening secret.geru and secret.geru"));
    assert!(!panic_msg_paths.contains("Alice"));
    assert!(!panic_msg_paths.contains("bob"));
    check_no_host_leaks(&panic_msg_paths);
}

#[test]
fn test_branchless_breadcrumbs_exec_op_isa_mask_and_page_boundary() {
    let _guard = GLOBAL_BREADCRUMB_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    for &op in &ExecOp::ALL {
        assert_eq!(ExecOp::from_u8(op as u8), op);
        assert!(!op.as_str().is_empty());
        set_op(op);
        assert_eq!(snapshot_breadcrumb().op, op);
    }

    set_stage(ExecStage::LayerForward);
    set_layer(17);
    set_op(ExecOp::FfnGateUp);
    set_backend_from_str("CUDA");
    set_isa_tier_from_str("AVX-512 Primary");
    set_mode_from_str("batch");
    set_cpu_isa_mask(0b111_1111_1111);
    set_model_context(32, 2048, 8);
    set_pass_dims(128, 4);

    let snap = snapshot_breadcrumb();
    assert_eq!(snap.stage, ExecStage::LayerForward);
    assert_eq!(snap.layer_idx, 17);
    assert_eq!(snap.op, ExecOp::FfnGateUp);
    assert_eq!(snap.backend, "CUDA");
    assert_eq!(snap.isa_tier, "AVX-512 Primary");
    assert_eq!(snap.mode, "batch");
    assert_eq!(snap.isa_mask, 0x07ff);
    assert_eq!(snap.model_layers, 32);
    assert_eq!(snap.model_d_model, 2048);
    assert_eq!(snap.seq_len, 128);
    assert_eq!(snap.batch_size, 4);
    assert_eq!(snap.threads, 8);

    let mut flags_buf = String::new();
    format_isa_mask_into_buf(&mut flags_buf, 0);
    assert_eq!(flags_buf, "none");
    flags_buf.clear();
    format_isa_mask_into_buf(&mut flags_buf, 0x0007);
    assert_eq!(flags_buf, "avx2,fma,f16c");

    assert_eq!(opcode_read_len_within_page(0x10FF8), 8);
    assert_eq!(opcode_read_len_within_page(0x10FF0), 16);
    assert_eq!(opcode_read_len_within_page(0x10000), 16);
}

#[test]
fn test_diagnostic_log_security_cap_and_redaction() {
    let _guard = GLOBAL_LOG_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = unique_temp_dir("geru_diag_log");

    // 1. Exclusive creation + no-clobber on pre-existing file
    let existing = dir.join("existing.log");
    std::fs::write(&existing, b"keep-me-intact").unwrap();
    let err = DiagnosticLog::create(&existing).err().expect("must refuse existing file");
    assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
    assert_eq!(std::fs::read(&existing).unwrap(), b"keep-me-intact");

    // 2. Refuses directory paths & trailing separators
    assert!(DiagnosticLog::create(&dir).is_err());
    assert!(DiagnosticLog::create(Path::new("")).is_err());
    assert!(DiagnosticLog::create(Path::new(".")).is_err());
    assert!(DiagnosticLog::create(Path::new("..")).is_err());
    let trailing = format!("{}{}", dir.display(), std::path::MAIN_SEPARATOR);
    assert!(DiagnosticLog::create(Path::new(&trailing)).is_err());

    // 3. Refuses ancestor symlink (NTFS junction on Windows / symlink on Unix)
    let real_target = dir.join("real_sub");
    std::fs::create_dir_all(&real_target).unwrap();
    let link_dir = dir.join("link_sub");
    #[cfg(windows)]
    let dir_linked = Command::new("cmd")
        .args([
            "/C",
            "mklink",
            "/J",
            &link_dir.to_string_lossy(),
            &real_target.to_string_lossy(),
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    #[cfg(unix)]
    let dir_linked = std::os::unix::fs::symlink(&real_target, &link_dir).is_ok();
    if dir_linked {
        assert!(
            DiagnosticLog::create(&link_dir.join("child.log")).is_err(),
            "must refuse log file beneath symlink/junction ancestor"
        );
    }

    // 4. Refuses file symlink (skip gracefully on Windows without SeCreateSymbolicLinkPrivilege)
    let target_file = dir.join("sym_target.txt");
    std::fs::write(&target_file, b"original").unwrap();
    let file_link = dir.join("sym_file.log");
    #[cfg(windows)]
    let file_linked = match std::os::windows::fs::symlink_file(&target_file, &file_link) {
        Ok(()) => true,
        Err(e) if e.raw_os_error() == Some(1314) => false,
        Err(_) => false,
    };
    #[cfg(unix)]
    let file_linked = std::os::unix::fs::symlink(&target_file, &file_link).is_ok();
    if file_linked {
        assert!(
            DiagnosticLog::create(&file_link).is_err(),
            "must refuse symlink destination"
        );
        assert_eq!(std::fs::read(&target_file).unwrap(), b"original");
    }

    // 5. Path redaction, sanitization, Unix 0o600 permissions, and 256 KiB cap
    let capped_log = dir.join("capped.log");
    let win_model = ["C:", "Users", "alice", "secret_folder", "model.geru"].join("\\");
    let posix_model = ["", "home", "alice", "secret_folder", "model.gguf"].join("/");
    assert_eq!(redact_path_to_basename(&win_model), "model.geru");
    assert_eq!(redact_path_to_basename(&posix_model), "model.gguf");
    assert_eq!(redact_path_to_basename("/"), "<unknown>");
    assert_eq!(redact_path_to_basename(""), "<unknown>");

    let log = DiagnosticLog::create(&capped_log).expect("create diagnostic log");
    log.write_header(
        "embed",
        "AVX2+FMA",
        "cpu",
        Some(&win_model),
        Some(4),
        Some(512),
        None,
        None,
    );
    log.log_event(
        "sanitize\r\n[forged]\x1b[31m\u{202e}",
        &format!(
            "posix_base={} payload=line1\n[geru] forged\r\n\x1b[0m\u{202a}",
            redact_path_to_basename(&posix_model)
        ),
    );
    let filler = "x".repeat(2048);
    for idx in 0..200 {
        log.log_event("flood", &format!("idx={idx} pad={filler}"));
    }
    log.finish();

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&capped_log).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "diagnostic log must be mode 0600 on Unix");
    }

    let bytes = std::fs::read(&capped_log).unwrap();
    assert!(
        bytes.len() <= MAX_LOG_BYTES,
        "log exceeded 256 KiB cap: {} > {}",
        bytes.len(),
        MAX_LOG_BYTES
    );
    let text = String::from_utf8(bytes).expect("log must remain valid UTF-8");
    assert!(text.contains("[truncated at 256 KiB]"));
    assert!(text.contains("model=model.geru"));
    assert!(text.contains("posix_base=model.gguf"));
    assert!(!text.contains("alice"));
    assert!(!text.contains("secret_folder"));
    assert!(!text.contains('\x1b'));
    assert!(!text.contains('\u{202e}'));
    assert!(!text.contains('\u{202a}'));
    assert!(!text.contains('\r'));
    assert!(!text.lines().any(|l| l.starts_with("[geru] forged") || l.starts_with("[forged]")));
    check_no_host_leaks(&text);

    // Verify sanitize_log_value directly
    let san = sanitize_log_value("a\rb\nc\x1b[31m\u{202e}");
    assert_eq!(san, "a b c\\u{001b}[31m\\u{202e}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_doctor_json_and_log_file_privacy() {
    let geru_bin = env!("CARGO_BIN_EXE_geru");
    let dir = unique_temp_dir("geru_cli_diag");

    // 1. `geru --doctor --self-test --json` emits build.{version,git_sha,target,profile} & 5-line fingerprint
    let doc_out = Command::new(geru_bin)
        .args(["--doctor", "--self-test", "--json"])
        .output()
        .expect("run geru --doctor --self-test --json");
    assert!(
        matches!(doc_out.status.code(), Some(0) | Some(2)),
        "unexpected doctor exit {:?}: stderr={}",
        doc_out.status,
        String::from_utf8_lossy(&doc_out.stderr)
    );
    let doc_json: serde_json::Value =
        serde_json::from_slice(&doc_out.stdout).expect("parse doctor JSON");
    assert!(doc_json["build"]["version"].as_str().is_some_and(|s| !s.is_empty()));
    assert!(doc_json["build"]["git_sha"].as_str().is_some_and(|s| !s.is_empty()));
    assert!(doc_json["build"]["target"].as_str().is_some_and(|s| !s.is_empty()));
    assert!(doc_json["build"]["profile"].as_str().is_some_and(|s| !s.is_empty()));
    let fp = doc_json["fingerprint"].as_array().expect("fingerprint array");
    assert_eq!(fp.len(), 5);
    let ver = doc_json["build"]["version"].as_str().unwrap();
    let sha = doc_json["build"]["git_sha"].as_str().unwrap();
    assert!(
        fp[0].as_str().unwrap().contains(&format!("v{ver} ({sha})")),
        "fingerprint[0] missing build version/sha: {:?}",
        fp[0]
    );
    let doc_stdout = String::from_utf8_lossy(&doc_out.stdout);
    assert!(
        !doc_stdout.contains("\"uuid\""),
        "--doctor JSON must not emit persistent GPU UUIDs: {doc_stdout}"
    );
    assert!(
        !doc_stdout.contains("\"GPU-"),
        "--doctor JSON must not emit raw GPU UUID strings: {doc_stdout}"
    );

    // 1b. `geru --doctor --model <nonexistent_abs_path_in_temp> --json` redacts user directory paths
    let abs_missing = dir.join("doctor_missing_abs_model.geru");
    let doc_model_out = Command::new(geru_bin)
        .args([
            "--doctor",
            "--model",
            abs_missing.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run geru --doctor --model <abs> --json");
    assert_eq!(doc_model_out.status.code(), Some(3));
    let doc_model_stdout = String::from_utf8_lossy(&doc_model_out.stdout);
    let doc_model_json: serde_json::Value =
        serde_json::from_slice(&doc_model_out.stdout).expect("parse doctor --model JSON");
    assert_eq!(
        doc_model_json["model"]["path"].as_str(),
        Some("doctor_missing_abs_model.geru")
    );
    assert!(doc_model_json["model"]["error"]
        .as_str()
        .unwrap_or("")
        .contains("doctor_missing_abs_model.geru"));
    check_no_host_leaks(&doc_model_stdout);

    // 2. `geru --doctor --log-file <tmp>` writes valid log with zero host-dir leaks
    let doc_log = dir.join("doctor.log");
    let doc_log_out = Command::new(geru_bin)
        .args(["--doctor", "--log-file", doc_log.to_str().unwrap()])
        .output()
        .expect("run geru --doctor --log-file");
    assert!(
        matches!(doc_log_out.status.code(), Some(0) | Some(2)),
        "doctor --log-file exit={:?}",
        doc_log_out.status
    );
    let doc_log_text = std::fs::read_to_string(&doc_log).expect("read doctor log");
    assert!(doc_log_text.contains("stage=header"));
    assert!(doc_log_text.contains("stage=hw"));
    assert!(doc_log_text.contains("isa_mask=0x"));
    assert!(doc_log_text.contains("stage=env"));
    assert!(doc_log_text.contains("stage=doctor"));
    check_no_host_leaks(&doc_log_text);

    // 3. `geru --model <tiny.gguf> --prompt CANARY_SECRET_PROMPT_XYZ_98765 --log-file <tmp>`
    let model_path = dir.join("tiny_diag_test.gguf");
    generate_canonical_gguf_v3(&model_path, ModelArchPreset::MiniTest, None, None)
        .expect("generate tiny test GGUF");
    let infer_log = dir.join("infer.log");
    let canary = "CANARY_SECRET_PROMPT_XYZ_98765";
    let infer_out = Command::new(geru_bin)
        .args([
            "--device",
            "cpu",
            "--model",
            model_path.to_str().unwrap(),
            "--prompt",
            canary,
            "--log-file",
            infer_log.to_str().unwrap(),
        ])
        .output()
        .expect("run geru inference with --log-file");
    assert_eq!(
        infer_out.status.code(),
        Some(0),
        "inference failed: stderr={}",
        String::from_utf8_lossy(&infer_out.stderr)
    );
    let infer_log_text = std::fs::read_to_string(&infer_log).expect("read inference log");
    assert!(infer_log_text.contains("stage=header"));
    assert!(infer_log_text.contains("stage=hw"));
    assert!(infer_log_text.contains("isa_mask=0x"));
    assert!(infer_log_text.contains("stage=env"));
    assert!(infer_log_text.contains("model=tiny_diag_test.gguf"));
    assert!(infer_log_text.contains("stage=open_model"));
    assert!(infer_log_text.contains("stage=residency"));
    assert!(infer_log_text.contains("stage=inference_start"));
    assert!(infer_log_text.contains("stage=complete"));
    assert!(
        !infer_log_text.contains(canary),
        "CRITICAL: diagnostic log leaked prompt canary!"
    );
    check_no_host_leaks(&infer_log_text);

    // 4. `geru --model <nonexistent> --log-file <existing_file>` exits 3 and leaves existing file untouched
    let untouched = dir.join("existing_cli.log");
    std::fs::write(&untouched, b"do-not-clobber").unwrap();
    let missing_model = dir.join("does_not_exist_12345.geru");
    let clobber_out = Command::new(geru_bin)
        .args([
            "--model",
            missing_model.to_str().unwrap(),
            "--log-file",
            untouched.to_str().unwrap(),
        ])
        .output()
        .expect("run geru with pre-existing --log-file");
    assert_eq!(clobber_out.status.code(), Some(3));
    assert_eq!(std::fs::read(&untouched).unwrap(), b"do-not-clobber");

    // 5. `geru --model <nonexistent> --log-file <new_file>` exits 3 and logs sanitized error cleanly
    let err_log = dir.join("missing_model_err.log");
    let missing_out = Command::new(geru_bin)
        .args([
            "--model",
            missing_model.to_str().unwrap(),
            "--log-file",
            err_log.to_str().unwrap(),
        ])
        .output()
        .expect("run geru with missing model and new --log-file");
    assert_eq!(missing_out.status.code(), Some(3));
    let err_log_text = std::fs::read_to_string(&err_log).expect("read missing-model error log");
    assert!(err_log_text.contains("stage=header"));
    assert!(err_log_text.contains("stage=error"));
    assert!(err_log_text.contains("does_not_exist_12345.geru"));
    check_no_host_leaks(&err_log_text);

    // 6. Invalid --log-file flag values exit 3
    for bad_args in [
        vec!["--log-file"],
        vec!["--log-file", "--doctor"],
        vec!["--log-file", ""],
    ] {
        let bad_out = Command::new(geru_bin)
            .args(&bad_args)
            .output()
            .expect("run geru with invalid --log-file");
        assert_eq!(bad_out.status.code(), Some(3), "args={bad_args:?}");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_backtrace_and_error_path_redaction_regressions() {
    let bc = unpack_breadcrumb(pack_breadcrumb(ExecStage::EmbedForward, 3, 1, 2, 2));
    let bi = build_info();

    let posix_bt_path = ["", "home", "alice", "proj", "src", "foo.rs:42:5"].join("/");
    let win_bt_path = ["C:", "Users", "Alice", "proj", "src", "foo.rs:42:5"].join("\\");
    let raw_bt = format!(
        "   0: geru_rt::engine::step\n             at {posix_bt_path}\n   1: geru_rt::engine::next\n             at {win_bt_path}\n   2: helper with path {}\n",
        ["", "Users", "bob", "secret", "lib.rs:9:1"].join("/")
    );

    let redacted_bt = redact_backtrace_paths(&raw_bt);
    assert!(redacted_bt.contains("at foo.rs:42:5"));
    assert!(redacted_bt.contains("lib.rs:9:1"));
    assert!(!redacted_bt.contains("alice"));
    assert!(!redacted_bt.contains("Alice"));
    assert!(!redacted_bt.contains("bob"));
    check_no_host_leaks(&redacted_bt);

    let panic_banner = format_panic_report(
        &win_bt_path,
        "boom",
        Some(&raw_bt),
        bc,
        &bi,
    );
    assert!(panic_banner.contains("location   : foo.rs:42:5"));
    assert!(panic_banner.contains("at foo.rs:42:5"));
    assert!(!panic_banner.contains("\\u{000a}"));
    assert!(panic_banner.contains("backtrace  :\n   0:"));
    assert!(panic_banner.contains("\n   1: geru_rt::engine::next\n"));
    let bt_lines = panic_banner
        .split("backtrace  :\n")
        .nth(1)
        .unwrap()
        .split("report_bug :")
        .next()
        .unwrap()
        .lines()
        .count();
    assert!(bt_lines >= 5, "expected multi-line backtrace, got {bt_lines} lines");
    assert!(!panic_banner.contains("alice"));
    assert!(!panic_banner.contains("Alice"));
    check_no_host_leaks(&panic_banner);

    // Verify `redact_error_paths` strips normalized paths and ancestor directories
    let dir = unique_temp_dir("geru_err_redact");
    let sub = dir.join("nested_secret_user_dir");
    std::fs::create_dir_all(&sub).unwrap();
    let model_file = sub.join("tiny.geru");
    std::fs::write(&model_file, b"stub").unwrap();
    let unnormalized = sub.join(".").join("tiny.geru");

    let posix_anc = ["", "home", "alice", "models"].join("/");
    let posix_model = ["", "home", "alice", "models", "model.geru"].join("/");
    let win_anc = ["C:", "Users", "Alice", "models"].join("\\");
    let win_model = ["C:", "Users", "Alice", "models", "model.geru"].join("\\");

    let err_msg = format!(
        "symlink refused at '{}' while opening '{}'; posix='{}' win='{}'",
        sub.display(),
        unnormalized.display(),
        posix_anc,
        win_anc,
    );
    let redacted_err = redact_error_paths(
        &err_msg,
        &[
            unnormalized.to_str().unwrap(),
            &posix_model,
            &win_model,
        ],
    );
    assert!(redacted_err.contains("tiny.geru"));
    assert!(redacted_err.contains("<redacted>"));
    assert!(!redacted_err.contains("nested_secret_user_dir"));
    assert!(!redacted_err.contains("alice"));
    assert!(!redacted_err.contains("Alice"));
    check_no_host_leaks(&redacted_err);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_diagnostic_log_drop_recreate_and_crash_cap_counters() {
    let _guard = GLOBAL_LOG_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = unique_temp_dir("geru_diag_recreate");

    // 1. Fill & truncate first log, then drop it.
    let log1_path = dir.join("first.log");
    let log1 = DiagnosticLog::create(&log1_path).expect("create first log");
    let filler = "z".repeat(2048);
    for idx in 0..160 {
        log1.log_event("fill", &format!("idx={idx} {filler}"));
    }
    // Crash block write after truncation must not exceed MAX_LOG_BYTES.
    DiagnosticLog::write_crash_block_best_effort("SHOULD_NOT_APPEAR_AFTER_TRUNCATION\n");
    log1.finish();

    let log1_bytes = std::fs::read(&log1_path).unwrap();
    assert!(log1_bytes.len() <= MAX_LOG_BYTES);
    let log1_text = String::from_utf8(log1_bytes).unwrap();
    assert!(log1_text.contains("[truncated at 256 KiB]"));
    assert!(!log1_text.contains("SHOULD_NOT_APPEAR_AFTER_TRUNCATION"));

    // 2. Recreate a second log: global counters reset cleanly by create() only, never stuck truncated.
    let log2_path = dir.join("second.log");
    let log2 = DiagnosticLog::create(&log2_path).expect("create second log");
    log2.log_event("fresh", "status=ok");
    DiagnosticLog::write_crash_block_best_effort("[geru] stage=crash_note ok=1\n");
    // Drop a stale non-owning log concurrently before finishing log2: must NOT clobber log2's counters.
    let log3_path = dir.join("third_non_owning.log");
    let log3 = DiagnosticLog::create(&log3_path).expect("create third log while log2 active");
    log3.log_event("other", "x=1");
    log3.finish();

    log2.log_event("after_third_drop", "still_active=1");
    log2.finish();

    let log2_text = std::fs::read_to_string(&log2_path).unwrap();
    assert!(log2_text.contains("stage=fresh status=ok"));
    assert!(log2_text.contains("stage=crash_note ok=1"));
    assert!(log2_text.contains("stage=after_third_drop still_active=1"));
    assert!(!log2_text.contains("[truncated at 256 KiB]"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_two_phase_append_and_base_size_bounds() {
    let bc = unpack_breadcrumb(pack_breadcrumb(ExecStage::LayerForward, 4, 2, 1, 2));
    let bi = build_info();
    let base = 0x0000_7FF7_0000_0000usize;
    let size = 0x0010_0000usize;

    // 1. Phase 1 with rip outside `base_addr + base_size` emits `n/a (outside main module)`
    let mut phase1 = StackBuf::<2560>::new();
    let outside_details = CrashSignalDetails {
        signal_name: "EXCEPTION_ACCESS_VIOLATION",
        code_val: 0xC000_0005,
        code_hint: "invalid memory read/write",
        rip: base + size + 0x100,
        base_addr: base,
        base_size: size,
        mem_addr: Some(0x10),
        access_kind: Some("read"),
        ntstatus: None,
        opcode_bytes: &[],
        stack_frames: &[],
    };
    format_crash_signal_report(
        &mut phase1,
        &outside_details,
        bc,
        &bi.version,
        &bi.git_sha,
        &bi.target,
        &bi.profile,
    );
    assert!(phase1.as_str().contains("base_size  : 0x100000"));
    assert!(phase1.as_str().contains("module_rva : n/a (outside main module)"));
    assert!(!phase1.as_str().contains("opcode_hex"));
    assert!(!phase1.as_str().contains("stack_rvas"));

    // 2. Phase 2 helper enforces `base_size` upper bound on `stack_frames` (`rva=` vs `ext=`)
    let mut phase2 = StackBuf::<1536>::new();
    let frames = [
        base + 0x1234,      // inside main module
        base + size - 1,    // inside main module (last byte)
        base + size,        // outside main module (exact upper bound)
        base - 0x10,        // below base
    ];
    format_crash_details_append(&mut phase2, &[0x90, 0xc3], &frames, base, size);
    let p2 = phase2.as_str();
    assert!(p2.contains("opcode_hex : 90 c3"));
    assert!(p2.contains("rva=0x1234"));
    assert!(p2.contains("rva=0xfffff"));
    assert_eq!(p2.matches(" ext").count(), 2);
    assert!(!p2.contains(&format!("{:x}", base + size)));
    assert!(!p2.contains(&format!("{:x}", base - 0x10)));
}

#[test]
fn test_redact_inline_user_paths_bypasses() {
    let u = "Users";
    let h = "home";
    let win_space_file = ["C:", u, "John Doe", "Documents", "secret", "model.geru"].join("\\");
    let win_space_root = ["C:", u, "John Doe"].join("\\");
    let win_alice_file = ["C:", u, "alice", "m.geru"].join("\\");
    let win_alice_root = ["C:", u, "alice"].join("\\");
    let win_alice_posix = ["C:", u, "alice", "m.geru"].join("/");
    let posix_alice_file = ["", h, "alice", "m.geru"].join("/");

    // Case 1: Quoted Windows path with spaces
    let c1 = redact_inline_user_paths(&format!(r#"failed opening "{win_space_file}""#));
    assert_eq!(c1, r#"failed opening "model.geru""#);

    // Case 2: Unquoted Windows path with spaces + trailing prose word
    let c2 = redact_inline_user_paths(&format!("{win_space_file} failed"));
    assert_eq!(c2, "model.geru failed");

    // Case 2b: Unquoted user root with space (`First Last`) and quoted user root
    assert_eq!(redact_inline_user_paths(&win_space_root), "<redacted>");
    assert_eq!(
        redact_inline_user_paths(&format!(r#""{win_space_root}""#)),
        r#""<redacted>""#
    );
    assert_eq!(
        redact_inline_user_paths(&format!("{win_alice_root} failed")),
        "<redacted> failed"
    );

    // Case 3: Win32 extended-length prefix `\\?\` and `//?/`
    assert_eq!(
        redact_inline_user_paths(&format!(r"\\?\{win_alice_file}")),
        "m.geru"
    );
    assert_eq!(
        redact_inline_user_paths(&format!("//?/{win_alice_posix}")),
        "m.geru"
    );
    assert_eq!(
        redact_inline_user_paths(r"\\?\UNC\corp-fs01\share\alice\model.geru"),
        "model.geru"
    );

    // Case 4: `file:///` URIs (Windows drive, POSIX home, users)
    assert_eq!(
        redact_inline_user_paths(&format!("file:///{win_alice_posix}")),
        "m.geru"
    );
    assert_eq!(redact_inline_user_paths("file:///D:/work/secret/m.geru:12:4"), "m.geru:12:4");
    assert_eq!(
        redact_inline_user_paths(&format!("file://{posix_alice_file}")),
        "m.geru"
    );
    assert_eq!(
        redact_inline_user_paths(&format!("file://{}", ["", "users", "alice"].join("/"))),
        "<redacted>"
    );

    // Case 5: Colon boundary (`err:C:\...`)
    assert_eq!(
        redact_inline_user_paths(&format!("err:{win_alice_file}")),
        "err:m.geru"
    );

    // Case 6: UNC path `\\server\share\...` and root `\\server\share`
    assert_eq!(redact_inline_user_paths(r"\\corp-fs01\share\alice\model.geru"), "model.geru");
    assert_eq!(redact_inline_user_paths(r"\\corp-fs01\share"), "<redacted>");

    // Case 7: Case-insensitive `/users/` and `/HOME/`
    let c7 = redact_inline_user_paths(&format!(
        "{} & {}",
        ["", "users", "alice", "model.geru"].join("/"),
        ["", "HOME", "bob", "model.geru"].join("/"),
    ));
    assert_eq!(c7, "model.geru & model.geru");
    assert_eq!(
        redact_inline_user_paths(&["", "USERS", "alice"].join("/")),
        "<redacted>"
    );
    assert_eq!(
        redact_inline_user_paths(&["", "HOME", "bob"].join("/")),
        "<redacted>"
    );
}

#[test]
fn test_diagnostic_log_prefix_preserving_crash_truncation() {
    let _guard = GLOBAL_LOG_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = unique_temp_dir("geru_diag_prefix_trunc");
    let log_path = dir.join("prefix_trunc.log");

    let log = DiagnosticLog::create(&log_path).expect("create diagnostic log");
    // Fill to within ~1200 bytes of MAX_LOG_BYTES so normal logs still fit cleanly.
    let chunk = "a".repeat(2000);
    for idx in 0..129 {
        log.log_event("pad", &format!("i={idx:03} {chunk}"));
    }

    // Write a 2.5 KiB crash banner with multi-byte UTF-8 near the boundary.
    let crash_banner = format!(
        "\n=== GERu CRASH REPORT (SIGNAL) ===\nsignal     : SIGILL\ncontext    : {}\n==================================\n",
        "αβγδ".repeat(300)
    );
    DiagnosticLog::write_crash_block_best_effort(&crash_banner);
    // Subsequent normal/crash writes after truncation must not exceed MAX_LOG_BYTES or duplicate marker.
    log.log_event("after_trunc", "should_be_ignored=1");
    DiagnosticLog::write_crash_block_best_effort("SHOULD_NOT_APPEAR\n");
    log.finish();

    let bytes = std::fs::read(&log_path).unwrap();
    assert!(
        bytes.len() <= MAX_LOG_BYTES,
        "exceeded MAX_LOG_BYTES: {} > {}",
        bytes.len(),
        MAX_LOG_BYTES
    );
    let text = String::from_utf8(bytes).expect("truncated log must remain valid UTF-8");
    assert!(
        text.contains("=== GERu CRASH REPORT (SIGNAL) ==="),
        "crash banner header prefix must be preserved on partial truncation"
    );
    assert!(text.contains("signal     : SIGILL"));
    assert_eq!(text.matches("[truncated at 256 KiB]").count(), 1);
    assert!(!text.contains("should_be_ignored=1"));
    assert!(!text.contains("SHOULD_NOT_APPEAR"));

    let _ = std::fs::remove_dir_all(&dir);
}
