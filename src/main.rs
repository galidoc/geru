// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! # GERu: Galidoc Embedding Runtime (.geru & GGUF)
//!
//! Standalone out-of-core CPU & GPU (CUDA / Vulkan) inference engine optimized for
//! embedding, late-chunking, and cross-encoder reranking workloads.

#![deny(unsafe_op_in_unsafe_fn)]

use geru_rt::attention::AttentionMask;
use geru_rt::engine::{DevicePreference, EngineConfig, GeruEngine};
use geru_rt::error::GeruError;
use geru_rt::geru_env::{format_memory_budget_label, parse_memory_budget_mb_arg};

use std::path::{Path, PathBuf};
use std::time::Instant;

fn print_banner() {
    println!("\n==========================================================================================");
    println!("   GERu: Galidoc Embedding Runtime (.geru & GGUF)");
    println!("   Standalone Out-of-Core CPU & GPU (CUDA / Vulkan) Embedding and Reranking Engine");
    println!("==========================================================================================\n");
}

fn print_usage() {
    println!("Usage:");
    println!("  0. Run Host Hardware, ISA, GPU & Container Diagnostics:");
    println!("     geru --doctor [--self-test] [--json] [--device <auto|gpu|cuda|vulkan|cpu>] [--model <path>] [--log-file <path>]");
    println!();
    println!("  1. Single-Input Embedding Inference:");
    println!("     geru --model <path.geru|path.gguf> [--prompt <text>] [options]");
    println!("     geru <path.geru|path.gguf> [--prompt <text>] [options]");
    println!();
    println!("  2. Layer-Major Multi-Input Batching:");
    println!("     geru --model <path> --batch <doc1> <doc2> ...");
    println!();
    println!("  3. Single-Pass Branched Causal Late Chunking:");
    println!("     geru --model <path> --late-chunk <para1> <para2> ...");
    println!();
    println!("  4. Cross-Encoder Reranking:");
    println!("     geru --model <path> --rerank --query <text> --docs <d1> <d2> ...");
    println!();
    println!("Options:");
    println!("  -h, --help                         Show this help message and exit");
    println!("  -V, --version                      Show version information and exit");
    println!("      --model <path>                 Path to a .geru or .gguf model file");
    println!("      --prompt <text>                Input text to embed");
    println!("      --batch <doc1> <doc2> ...      Embed multiple documents in a layer-major batch");
    println!("      --late-chunk <p1> <p2> ...     Embed paragraphs via single-pass late chunking");
    println!("      --rerank                       Run cross-encoder relevance scoring");
    println!("      --query <text>                 Query text for --rerank");
    println!("      --docs <d1> <d2> ...           Candidate documents for --rerank");
    println!("      --mrl <dim>                    Truncate embeddings to Matryoshka dimension <dim>");
    println!("      --threads <n>                  CPU worker thread count");
    println!("      --device <backend>             auto (default), gpu, cuda, vulkan, or cpu");
    println!("      --gpu-device <index|uuid>      Target GPU ordinal or 16-byte UUID");
    println!("      --max-ram-mb <MiB|auto>        Host RAM ceiling in MiB or 'auto' (default)");
    println!("      --max-vram-mb <MiB|auto>       Process-total GPU VRAM ceiling in MiB or 'auto'");
    println!("      --doctor                       Run host/ISA/RAM/GPU/container diagnostics");
    println!("      --self-test                    With --doctor: run 128x128 CPU+GPU kernel parity test");
    println!("      --json                         Emit machine-readable JSON output (works with --doctor and inference modes)");
    println!("      --verbose                      Emit [GERU-CPU]/[GERU-GPU] residency diagnostics to stderr");
    println!("      --log-file <path>              Write privacy-safe diagnostic log to a new file (no-clobber)");
    println!("==========================================================================================\n");
}

#[derive(Debug, Clone)]
struct CliOptions {
    doctor: bool,
    doctor_self_test: bool,
    json: bool,
    verbose: bool,
    log_file: Option<PathBuf>,
    model_path: Option<String>,
    mrl_dim: Option<usize>,
    threads: Option<usize>,
    prompt: Option<String>,
    batch_docs: Vec<String>,
    late_chunk_chunks: Vec<String>,
    rerank: bool,
    rerank_query: Option<String>,
    rerank_docs: Vec<String>,
    max_vram_mb: Option<u64>,
    max_ram_mb: Option<u64>,
    device: DevicePreference,
    gpu_device: Option<String>,
}

impl Default for CliOptions {
    fn default() -> Self {
        Self {
            doctor: false,
            doctor_self_test: false,
            json: false,
            verbose: false,
            log_file: None,
            model_path: None,
            mrl_dim: None,
            threads: None,
            prompt: None,
            batch_docs: Vec::new(),
            late_chunk_chunks: Vec::new(),
            rerank: false,
            rerank_query: None,
            rerank_docs: Vec::new(),
            max_vram_mb: None,
            max_ram_mb: None,
            device: DevicePreference::Auto,
            gpu_device: None,
        }
    }
}

fn parse_cli_args() -> CliOptions {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 1 {
        print_banner();
        print_usage();
        std::process::exit(0);
    }
    let mut opts = CliOptions::default();

    let mut i = 1;
    while i < args.len() {
        let arg = &args[i];
        match arg.as_str() {
            "--help" | "-h" => {
                print_banner();
                print_usage();
                std::process::exit(0);
            }
            "--version" | "-V" => {
                println!("geru {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            "--model" => {
                if i + 1 >= args.len()
                    || args[i + 1].starts_with("--")
                    || args[i + 1] == "-h"
                    || args[i + 1] == "-V"
                    || args[i + 1].trim().is_empty()
                {
                    eprintln!("[ERROR] --model requires a path argument");
                    std::process::exit(3);
                }
                opts.model_path = Some(args[i + 1].clone());
                i += 1;
            }
            "--prompt" => {
                if i + 1 >= args.len() {
                    eprintln!("[ERROR] --prompt requires a text argument");
                    std::process::exit(3);
                }
                opts.prompt = Some(args[i + 1].clone());
                i += 1;
            }
            "--batch" => {
                i += 1;
                while i < args.len() && !args[i].starts_with("--") && args[i] != "-h" && args[i] != "-V" {
                    opts.batch_docs.push(args[i].clone());
                    i += 1;
                }
                if opts.batch_docs.is_empty() {
                    eprintln!("[ERROR] --batch requires at least one document argument");
                    std::process::exit(3);
                }
                continue;
            }
            "--late-chunk" => {
                i += 1;
                while i < args.len() && !args[i].starts_with("--") && args[i] != "-h" && args[i] != "-V" {
                    opts.late_chunk_chunks.push(args[i].clone());
                    i += 1;
                }
                if opts.late_chunk_chunks.is_empty() {
                    eprintln!("[ERROR] --late-chunk requires at least one paragraph argument");
                    std::process::exit(3);
                }
                continue;
            }
            "--rerank" => {
                opts.rerank = true;
            }
            "--query" => {
                if i + 1 >= args.len() {
                    eprintln!("[ERROR] --query requires a text argument");
                    std::process::exit(3);
                }
                opts.rerank_query = Some(args[i + 1].clone());
                i += 1;
            }
            "--docs" => {
                i += 1;
                while i < args.len() && !args[i].starts_with("--") && args[i] != "-h" && args[i] != "-V" {
                    opts.rerank_docs.push(args[i].clone());
                    i += 1;
                }
                if opts.rerank_docs.is_empty() {
                    eprintln!("[ERROR] --docs requires at least one document argument");
                    std::process::exit(3);
                }
                continue;
            }
            "--mrl" => {
                if i + 1 >= args.len() {
                    eprintln!("[ERROR] --mrl requires a positive integer argument");
                    std::process::exit(3);
                }
                match args[i + 1].parse::<usize>() {
                    Ok(v) if v > 0 => opts.mrl_dim = Some(v),
                    _ => {
                        eprintln!("[ERROR] Invalid --mrl value '{}'", args[i + 1]);
                        std::process::exit(3);
                    }
                }
                i += 1;
            }
            "--threads" => {
                if i + 1 >= args.len() {
                    eprintln!("[ERROR] --threads requires a positive integer argument");
                    std::process::exit(3);
                }
                match args[i + 1].parse::<usize>() {
                    Ok(v) if v > 0 => opts.threads = Some(v),
                    _ => {
                        eprintln!("[ERROR] Invalid --threads value '{}'", args[i + 1]);
                        std::process::exit(3);
                    }
                }
                i += 1;
            }
            "--device" => {
                if i + 1 >= args.len() {
                    eprintln!("[ERROR] --device requires an argument (<auto|gpu|cuda|vulkan|cpu>)");
                    std::process::exit(3);
                }
                match DevicePreference::parse(&args[i + 1]) {
                    Ok(d) => opts.device = d,
                    Err(e) => {
                        eprintln!("[ERROR] {}", e);
                        std::process::exit(3);
                    }
                }
                i += 1;
            }
            "--gpu-device" => {
                if i + 1 >= args.len() {
                    eprintln!("[ERROR] --gpu-device requires an index or UUID argument");
                    std::process::exit(3);
                }
                if let Err(e) = geru_rt::types::GpuDeviceSelector::parse(&args[i + 1]) {
                    eprintln!("[ERROR] {}", e);
                    std::process::exit(3);
                }
                opts.gpu_device = Some(args[i + 1].clone());
                i += 1;
            }
            "--max-ram-mb" => {
                if i + 1 >= args.len() {
                    eprintln!("[ERROR] --max-ram-mb requires a positive integer MiB argument or 'auto'");
                    std::process::exit(3);
                }
                match parse_memory_budget_mb_arg(&args[i + 1], "--max-ram-mb") {
                    Ok(v) => opts.max_ram_mb = v,
                    Err(e) => {
                        eprintln!("[ERROR] {}", e);
                        std::process::exit(3);
                    }
                }
                i += 1;
            }
            "--max-vram-mb" => {
                if i + 1 >= args.len() {
                    eprintln!("[ERROR] --max-vram-mb requires a positive integer MiB argument or 'auto'");
                    std::process::exit(3);
                }
                match parse_memory_budget_mb_arg(&args[i + 1], "--max-vram-mb") {
                    Ok(v) => opts.max_vram_mb = v,
                    Err(e) => {
                        eprintln!("[ERROR] {}", e);
                        std::process::exit(3);
                    }
                }
                i += 1;
            }
            "--doctor" => {
                opts.doctor = true;
            }
            "--self-test" => {
                opts.doctor_self_test = true;
            }
            "--json" => {
                opts.json = true;
            }
            "--verbose" => {
                opts.verbose = true;
                std::env::set_var("GERU_GPU_VERBOSE", "1");
            }
            "--log-file" => {
                if i + 1 >= args.len()
                    || args[i + 1].starts_with("--")
                    || args[i + 1] == "-h"
                    || args[i + 1] == "-V"
                    || args[i + 1].trim().is_empty()
                {
                    eprintln!("[ERROR] --log-file requires a file path argument");
                    std::process::exit(3);
                }
                opts.log_file = Some(PathBuf::from(&args[i + 1]));
                i += 1;
            }
            other => {
                if i == 1 && other == "doctor" {
                    eprintln!("[ERROR] Unknown subcommand 'doctor'; use the flat flag `--doctor`.");
                    std::process::exit(3);
                }
                if other.starts_with('-') {
                    eprintln!("[ERROR] Unknown option '{}'", other);
                    std::process::exit(3);
                }
                if opts.model_path.is_none() {
                    opts.model_path = Some(other.to_string());
                } else {
                    eprintln!("[ERROR] Unexpected positional argument '{}'", other);
                    std::process::exit(3);
                }
            }
        }
        i += 1;
    }

    if opts.doctor
        && (opts.prompt.is_some()
            || !opts.batch_docs.is_empty()
            || !opts.late_chunk_chunks.is_empty()
            || opts.rerank
            || opts.rerank_query.is_some()
            || !opts.rerank_docs.is_empty()
            || opts.mrl_dim.is_some()
            || opts.threads.is_some()
            || opts.max_ram_mb.is_some()
            || opts.max_vram_mb.is_some()
            || opts.gpu_device.is_some())
    {
        eprintln!(
            "[ERROR] Inference options cannot be combined with --doctor (allowed with --doctor: --self-test, --json, --device, --model, --log-file)"
        );
        std::process::exit(3);
    }

    if (opts.rerank_query.is_some() || !opts.rerank_docs.is_empty()) && !opts.rerank {
        eprintln!("[ERROR] --query and --docs require --rerank");
        std::process::exit(3);
    }

    let task_mode_count = usize::from(opts.prompt.is_some())
        + usize::from(!opts.batch_docs.is_empty())
        + usize::from(!opts.late_chunk_chunks.is_empty())
        + usize::from(opts.rerank);
    if task_mode_count > 1 {
        eprintln!(
            "[ERROR] Only one task mode (--prompt, --batch, --late-chunk, or --rerank) may be specified at a time"
        );
        std::process::exit(3);
    }

    if opts.doctor_self_test && !opts.doctor {
        eprintln!("[ERROR] --self-test requires --doctor");
        std::process::exit(3);
    }

    opts
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    geru_rt::fs_util::harden_cli_dll_search_order();
    geru_rt::diagnostics::install_cli_crash_handlers();
    geru_rt::diagnostics::set_cpu_isa_mask(geru_rt::diagnostics::detect_cpu_isa_mask());
    geru_rt::diagnostics::set_stage(geru_rt::diagnostics::ExecStage::Startup);
    let isa_tier = geru_rt::doctor::detect_cpu_isa_tier();
    geru_rt::diagnostics::set_isa_tier_from_str(&isa_tier);

    let opts = parse_cli_args();

    let mode_label = if opts.doctor {
        "doctor"
    } else if opts.rerank {
        "rerank"
    } else if !opts.late_chunk_chunks.is_empty() {
        "late_chunk"
    } else if !opts.batch_docs.is_empty() {
        "batch"
    } else {
        "embed"
    };
    geru_rt::diagnostics::set_mode_from_str(mode_label);
    geru_rt::diagnostics::set_backend_from_str(opts.device.as_str());

    let resolved_model_path = if opts.doctor {
        opts.model_path.clone()
    } else {
        Some(opts.model_path.clone().unwrap_or_else(|| {
            geru_rt::fs_util::resolve_default_geru_model()
                .to_string_lossy()
                .into_owned()
        }))
    };

    let diag_log = match opts.log_file {
        Some(ref log_path) => match geru_rt::diagnostics::DiagnosticLog::create(log_path) {
            Ok(log) => {
                log.write_header(
                    mode_label,
                    &isa_tier,
                    opts.device.as_str(),
                    resolved_model_path.as_deref(),
                    opts.threads,
                    opts.max_ram_mb,
                    opts.max_vram_mb,
                    opts.mrl_dim,
                );
                Some(log)
            }
            Err(e) => {
                eprintln!(
                    "[ERROR] Failed to create --log-file '{}': {}",
                    geru_rt::diagnostics::redact_path_to_basename(&log_path.to_string_lossy()),
                    geru_format::sanitize_for_terminal(&e.to_string())
                );
                std::process::exit(3);
            }
        },
        None => None,
    };

    if opts.doctor {
        geru_rt::diagnostics::set_stage(geru_rt::diagnostics::ExecStage::Doctor);
        let doc_opts = geru_rt::doctor::DoctorOptions {
            self_test: opts.doctor_self_test,
            json: opts.json,
            device: opts.device,
            model_path: opts.model_path.as_ref().map(PathBuf::from),
        };
        let report = geru_rt::doctor::collect_doctor_report(&doc_opts);
        if opts.json {
            geru_rt::doctor::print_doctor_json(&report);
        } else {
            geru_rt::doctor::print_doctor_human(&report);
        }
        if let Some(log) = diag_log {
            log.log_event(
                "doctor",
                &format!(
                    "status={} exit_code={} warnings={} errors={} recommended_device={} self_test={} self_test_passed={} model_valid={}",
                    report.status,
                    report.exit_code,
                    report.warnings.len(),
                    report.errors.len(),
                    report.recommended_config.recommended_device,
                    report.self_test.requested,
                    report.self_test.passed,
                    report.model.valid
                ),
            );
            log.finish();
        }
        geru_rt::diagnostics::set_stage(geru_rt::diagnostics::ExecStage::Complete);
        std::process::exit(report.exit_code);
    }

    let model_path = resolved_model_path.unwrap_or_else(|| {
        geru_rt::fs_util::resolve_default_geru_model()
            .to_string_lossy()
            .into_owned()
    });

    if !Path::new(&model_path).exists() {
        if let Some(log) = diag_log {
            log.log_event(
                "error",
                &format!(
                    "reason=model_not_found model={}",
                    geru_rt::diagnostics::redact_path_to_basename(&model_path)
                ),
            );
            log.finish();
        }
        if !opts.json {
            print_banner();
        }
        eprintln!(
            "[ERROR] Model file not found: {}",
            geru_format::sanitize_for_terminal(&model_path)
        );
        if !opts.json {
            print_usage();
        }
        std::process::exit(3);
    }

    if !opts.json {
        print_banner();
    }
    let res = run_inference(&model_path, &opts, diag_log.as_ref());
    match res {
        Ok(()) => {
            if let Some(log) = diag_log {
                log.finish();
            }
            Ok(())
        }
        Err(CliRunError::InvalidConfig(msg)) => {
            if let Some(log) = diag_log {
                let safe_msg = geru_rt::diagnostics::redact_error_paths(&msg, &[&model_path]);
                log.log_event("error", &format!("kind=invalid_config detail={}", safe_msg));
                log.finish();
            }
            eprintln!("[ERROR] {}", geru_format::sanitize_for_terminal(&msg));
            std::process::exit(3);
        }
        Err(CliRunError::Runtime(msg)) => {
            if let Some(log) = diag_log {
                let safe_msg = geru_rt::diagnostics::redact_error_paths(&msg, &[&model_path]);
                log.log_event("error", &format!("kind=runtime detail={}", safe_msg));
                log.finish();
            }
            Err(msg.into())
        }
    }
}

enum CliRunError {
    InvalidConfig(String),
    Runtime(String),
}

fn map_engine_err<T>(res: Result<T, GeruError>, ctx: &str) -> Result<T, CliRunError> {
    match res {
        Ok(v) => Ok(v),
        Err(GeruError::InvalidConfig(msg)) => Err(CliRunError::InvalidConfig(msg)),
        Err(e) => Err(CliRunError::Runtime(format!(
            "{}: {}",
            ctx,
            geru_format::sanitize_for_terminal(&e.to_string())
        ))),
    }
}

fn print_backend_and_residency(engine: &mut GeruEngine) {
    let ram_budget_lbl = format_memory_budget_label(engine.config.effective_max_ram_mb());
    let vram_budget_lbl = format_memory_budget_label(engine.config.effective_max_vram_mb());
    if let Some(di) = engine.gpu_device_info() {
        let gpu_name = geru_format::sanitize_for_terminal(&di.name);
        let backend = engine.active_backend();
        let stats = engine.gpu_memory_stats();
        let vram = stats.as_ref().map(|s| s.peak_vram_mib).unwrap_or(0.0);
        println!(
            "Compute Backend           : {} GPU ({}, Peak VRAM: {:.2} MiB)",
            backend, gpu_name, vram
        );
        if let Some(ref s) = stats {
            if s.is_resident {
                println!(
                    "Solved Residency          : Full VRAM ({} layers) | VRAM Budget={} | RAM Budget={}",
                    s.pinned_layer_count, vram_budget_lbl, ram_budget_lbl
                );
            } else {
                println!(
                    "Solved Residency          : {} VRAM pinned + {} Host RAM pinned + {} NVMe streamed ({} ring slots) | VRAM Budget={} | RAM Budget={}",
                    s.pinned_layer_count,
                    s.pinned_ram_layer_count,
                    s.nvme_stream_layer_count,
                    s.stream_slot_count,
                    vram_budget_lbl,
                    ram_budget_lbl
                );
            }
        }
    } else {
        println!("Compute Backend           : CPU");
        if let Some(plan) = engine.cpu_residency_plan() {
            if plan.is_full_resident {
                println!(
                    "Solved Residency          : Full RAM ({} layers, est {:.1} MiB) | RAM Budget={}",
                    plan.num_layers,
                    plan.estimated_peak_ram_bytes as f64 / (1024.0 * 1024.0),
                    ram_budget_lbl
                );
            } else {
                println!(
                    "Solved Residency          : {} pinned + {} streaming slot(s) (est {:.1} MiB) | RAM Budget={}",
                    plan.pinned_layers,
                    plan.stream_slots,
                    plan.estimated_peak_ram_bytes as f64 / (1024.0 * 1024.0),
                    ram_budget_lbl
                );
            }
        }
    }
}

fn json_escape(s: &str) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn fmt_f32(v: f32) -> String {
    if v.is_finite() {
        if v == 0.0 {
            "0.0".to_string()
        } else {
            format!("{}", v)
        }
    } else {
        "0.0".to_string()
    }
}

fn fmt_f64_ms(v: f64) -> String {
    if v.is_finite() {
        format!("{:.3}", v)
    } else {
        "0.0".to_string()
    }
}

fn format_f32_array(vals: &[f32]) -> String {
    let mut out = String::with_capacity(vals.len() * 10 + 2);
    out.push('[');
    for (idx, &v) in vals.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&fmt_f32(v));
    }
    out.push(']');
    out
}

fn run_inference(
    model_path: &str,
    opts: &CliOptions,
    diag_log: Option<&geru_rt::diagnostics::DiagnosticLog>,
) -> Result<(), CliRunError> {
    let num_threads = opts.threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| {
                let n = n.get();
                if n >= 8 { n / 2 } else { n }
            })
            .unwrap_or(4)
    });

    let config = EngineConfig {
        num_threads,
        mrl_dim: opts.mrl_dim,
        f16_requant: None,
        attention_mask: AttentionMask::Causal,
        max_vram_mb: opts.max_vram_mb,
        max_ram_mb: opts.max_ram_mb,
        device: opts.device,
        gpu_device: opts.gpu_device.clone(),
        ..Default::default()
    };

    let open_start = Instant::now();
    let mut engine = map_engine_err(
        GeruEngine::open(model_path, config),
        "Failed to open model",
    )?;
    let open_elapsed = open_start.elapsed();

    if let Some(log) = diag_log {
        let model_base = geru_rt::diagnostics::redact_path_to_basename(model_path);
        log.log_event(
            "open_model",
            &format!(
                "model={} arch={} layers={} d_model={} backend={} open_ms={:.1}",
                model_base,
                engine.model.hyperparams.architecture,
                engine.model.layers.len(),
                engine.model.hyperparams.embedding_length,
                engine.active_backend(),
                open_elapsed.as_secs_f64() * 1000.0
            ),
        );
        let ram_budget_lbl = format_memory_budget_label(engine.config.effective_max_ram_mb());
        let vram_budget_lbl = format_memory_budget_label(engine.config.effective_max_vram_mb());
        if let Some(raw_gpu_name) = engine.gpu_device_info().map(|di| di.name.clone()) {
            let gpu_name = geru_rt::diagnostics::sanitize_log_value(
                &geru_rt::diagnostics::redact_inline_user_paths(&raw_gpu_name),
            );
            let stats = engine.gpu_memory_stats();
            let vram = stats.as_ref().map(|s| s.peak_vram_mib).unwrap_or(0.0);
            if let Some(ref s) = stats {
                log.log_event(
                    "residency",
                    &format!(
                        "backend={} gpu_name={} peak_vram_mib={:.2} full_vram={} vram_layers={} ram_layers={} nvme_layers={} slots={} vram_budget={} ram_budget={} threads={}",
                        engine.active_backend(),
                        gpu_name,
                        vram,
                        s.is_resident,
                        s.pinned_layer_count,
                        s.pinned_ram_layer_count,
                        s.nvme_stream_layer_count,
                        s.stream_slot_count,
                        vram_budget_lbl,
                        ram_budget_lbl,
                        engine.config.num_threads
                    ),
                );
            } else {
                log.log_event(
                    "residency",
                    &format!(
                        "backend={} gpu_name={} peak_vram_mib={:.2} vram_budget={} ram_budget={} threads={}",
                        engine.active_backend(),
                        gpu_name,
                        vram,
                        vram_budget_lbl,
                        ram_budget_lbl,
                        engine.config.num_threads
                    ),
                );
            }
        } else if let Some(plan) = engine.cpu_residency_plan() {
            let est_mib = plan.estimated_peak_ram_bytes as f64 / (1024.0 * 1024.0);
            log.log_event(
                "residency",
                &format!(
                    "backend=CPU full_ram={} pinned_layers={} stream_slots={} est_mib={:.1} ram_budget={} threads={}",
                    plan.is_full_resident,
                    plan.pinned_layers,
                    plan.stream_slots,
                    est_mib,
                    ram_budget_lbl,
                    engine.config.num_threads
                ),
            );
        } else {
            log.log_event(
                "residency",
                &format!(
                    "backend=CPU full_ram=unknown ram_budget={} threads={}",
                    ram_budget_lbl, engine.config.num_threads
                ),
            );
        }
    }

    if opts.verbose && engine.gpu_device_info().is_none() {
        let ram_budget_lbl = format_memory_budget_label(engine.config.effective_max_ram_mb());
        if let Some(plan) = engine.cpu_residency_plan() {
            let est_mib = plan.estimated_peak_ram_bytes as f64 / (1024.0 * 1024.0);
            if plan.is_full_resident {
                eprintln!(
                    "[GERU-CPU] residency=Full RAM ({} layers, est {:.1} MiB) ram_budget={} threads={}",
                    plan.num_layers, est_mib, ram_budget_lbl, engine.config.num_threads
                );
            } else {
                eprintln!(
                    "[GERU-CPU] residency={} pinned + {} streaming slot(s) (est {:.1} MiB) ram_budget={} threads={}",
                    plan.pinned_layers,
                    plan.stream_slots,
                    est_mib,
                    ram_budget_lbl,
                    engine.config.num_threads
                );
            }
        } else {
            eprintln!(
                "[GERU-CPU] residency=unknown ram_budget={} threads={}",
                ram_budget_lbl, engine.config.num_threads
            );
        }
    }

    if !opts.json {
        println!(
            "Model Target              : {} ({}, {} layers, d_model={}, open={:.1} ms)",
            geru_format::sanitize_for_terminal(model_path),
            geru_format::sanitize_for_terminal(&engine.model.hyperparams.architecture),
            engine.model.layers.len(),
            engine.model.hyperparams.embedding_length,
            open_elapsed.as_secs_f64() * 1000.0
        );
        print_backend_and_residency(&mut engine);
    }

    let total_start = Instant::now();

    if opts.rerank {
        let query = opts.rerank_query.as_deref().unwrap_or("What is GERu?");
        let default_docs = [
            "GERu is an out-of-core sub-1GB RAM streaming inference engine for .geru and GGUF models.",
            "Weather forecast for tomorrow is sunny with a high of 75 degrees.",
            "The quick brown fox jumps over the lazy dog.",
        ];
        let doc_refs: Vec<&str> = if opts.rerank_docs.is_empty() {
            default_docs.to_vec()
        } else {
            opts.rerank_docs.iter().map(|s| s.as_str()).collect()
        };

        if !opts.json {
            println!("\n================== GERU-RANK CROSS-ENCODER ==================");
            println!("Query: \"{}\"", geru_format::sanitize_for_terminal(query));
            println!("Scoring {} candidate document(s)...", doc_refs.len());
        }

        let instruct = "Given a query, determine if the document answers it.";
        if let Some(log) = diag_log {
            log.log_event("inference_start", &format!("mode=rerank docs={}", doc_refs.len()));
        }
        let (results, flops) = map_engine_err(
            engine.rerank(instruct, query, &doc_refs),
            "Reranker execution error",
        )?;
        let elapsed = total_start.elapsed();
        if let Some(log) = diag_log {
            log.log_event(
                "complete",
                &format!(
                    "mode=rerank docs={} elapsed_ms={:.2} total_flops={}",
                    results.len(),
                    elapsed.as_secs_f64() * 1000.0,
                    flops.total_flops()
                ),
            );
        }

        if opts.json {
            let results_json: Vec<String> = results
                .iter()
                .enumerate()
                .map(|(rank, res)| {
                    format!(
                        "{{\"rank\":{},\"candidate_idx\":{},\"score\":{}}}",
                        rank + 1,
                        res.candidate_idx,
                        fmt_f32(res.score)
                    )
                })
                .collect();
            println!(
                "{{\"mode\":\"rerank\",\"model\":{},\"backend\":{},\"query\":{},\"elapsed_ms\":{},\"results\":[{}]}}",
                json_escape(model_path),
                json_escape(engine.active_backend()),
                json_escape(query),
                fmt_f64_ms(elapsed.as_secs_f64() * 1000.0),
                results_json.join(",")
            );
        } else {
            println!("-------------------------------------------------------------");
            println!("Rank | Score    | Candidate Index | Document Preview");
            println!("-----+----------+-----------------+--------------------------");
            for (rank, res) in results.iter().enumerate() {
                let doc_text = doc_refs[res.candidate_idx];
                let preview = if doc_text.len() > 50 {
                    let end = doc_text
                        .char_indices()
                        .nth(47)
                        .map_or(doc_text.len(), |(idx, _)| idx);
                    format!("{}...", geru_format::sanitize_for_terminal(&doc_text[..end]))
                } else {
                    geru_format::sanitize_for_terminal(doc_text)
                };
                println!(
                    "{:>4} | {:.6} | Doc {:>10} | {}",
                    rank + 1,
                    res.score,
                    res.candidate_idx,
                    preview
                );
                if let Some(ref attribs) = res.token_attributions {
                    let top_attribs: Vec<String> = attribs
                        .iter()
                        .take(3)
                        .map(|(tok, w)| {
                            format!("{}:{:.3}", geru_format::sanitize_for_terminal(tok.trim()), w)
                        })
                        .collect();
                    println!("     | Top Attributions: [{}]", top_attribs.join(", "));
                }
            }
            println!("Elapsed Time        : {:.2} ms", elapsed.as_secs_f64() * 1000.0);
            println!("Total Executed FLOPs: {}", flops.total_flops());
            println!("=============================================================\n");
        }
    } else if !opts.late_chunk_chunks.is_empty() {
        let chunk_refs: Vec<&str> = opts.late_chunk_chunks.iter().map(|s| s.as_str()).collect();
        if !opts.json {
            println!("\n======== SINGLE-PASS BRANCHED CAUSAL LATE CHUNKING ========");
            println!(
                "Processing {} chunks in a single forward pass with N=K slicing...",
                chunk_refs.len()
            );
        }

        if let Some(log) = diag_log {
            log.log_event("inference_start", &format!("mode=late_chunk chunks={}", chunk_refs.len()));
        }
        let (chunk_vecs, flops) = map_engine_err(
            engine.embed_late_chunks(&chunk_refs),
            "Late chunking forward pass error",
        )?;
        let elapsed = total_start.elapsed();
        let d_mrl = chunk_vecs
            .first()
            .map(|e| e.dim)
            .unwrap_or_else(|| {
                engine
                    .config
                    .mrl_dim
                    .unwrap_or_else(|| engine.effective_embedding_length())
            });
        if let Some(log) = diag_log {
            log.log_event(
                "complete",
                &format!(
                    "mode=late_chunk chunks={} dim={} elapsed_ms={:.2} total_flops={}",
                    chunk_vecs.len(),
                    d_mrl,
                    elapsed.as_secs_f64() * 1000.0,
                    flops.total_flops()
                ),
            );
        }

        if opts.json {
            let emb_arrays: Vec<String> = chunk_vecs
                .iter()
                .map(|e| format_f32_array(&e.fp32))
                .collect();
            println!(
                "{{\"mode\":\"late_chunk\",\"model\":{},\"backend\":{},\"dim\":{},\"elapsed_ms\":{},\"count\":{},\"embeddings\":[{}]}}",
                json_escape(model_path),
                json_escape(engine.active_backend()),
                d_mrl,
                fmt_f64_ms(elapsed.as_secs_f64() * 1000.0),
                chunk_vecs.len(),
                emb_arrays.join(",")
            );
        } else {
            println!(
                "Extracted {} chunk vectors (dimension = {}):",
                chunk_vecs.len(),
                d_mrl
            );
            for (idx, emb) in chunk_vecs.iter().enumerate() {
                let norm: f32 = emb.fp32.iter().map(|&x| x * x).sum::<f32>().sqrt();
                println!(
                    "  Chunk {}: L2 norm = {:.6}, preview = [{:.4}, {:.4}, {:.4}, ...]",
                    idx,
                    norm,
                    emb.fp32.first().unwrap_or(&0.0),
                    emb.fp32.get(1).unwrap_or(&0.0),
                    emb.fp32.get(2).unwrap_or(&0.0)
                );
            }
            println!("Elapsed Time        : {:.2} ms", elapsed.as_secs_f64() * 1000.0);
            println!("Total Executed FLOPs: {}", flops.total_flops());
            println!("===========================================================\n");
        }
    } else if !opts.batch_docs.is_empty() {
        let doc_refs: Vec<&str> = opts.batch_docs.iter().map(|s| s.as_str()).collect();
        if !opts.json {
            println!("\n============== LAYER-MAJOR MULTI-INPUT BATCH ==============");
            println!(
                "Batch size: {} sequence(s) (True Layer-Major execution)",
                doc_refs.len()
            );
        }

        if let Some(log) = diag_log {
            log.log_event("inference_start", &format!("mode=batch docs={}", doc_refs.len()));
        }
        let (embeddings, flops) = map_engine_err(
            engine.embed_batch(&doc_refs),
            "Layer-major batch execution error",
        )?;
        let elapsed = total_start.elapsed();
        if let Some(log) = diag_log {
            log.log_event(
                "complete",
                &format!(
                    "mode=batch docs={} elapsed_ms={:.2} total_flops={}",
                    embeddings.len(),
                    elapsed.as_secs_f64() * 1000.0,
                    flops.total_flops()
                ),
            );
        }

        if opts.json {
            let dim = embeddings
                .first()
                .map(|e| e.dim)
                .unwrap_or_else(|| {
                    engine
                        .config
                        .mrl_dim
                        .unwrap_or_else(|| engine.effective_embedding_length())
                });
            let emb_arrays: Vec<String> = embeddings
                .iter()
                .map(|e| format_f32_array(&e.fp32))
                .collect();
            println!(
                "{{\"mode\":\"batch\",\"model\":{},\"backend\":{},\"dim\":{},\"elapsed_ms\":{},\"count\":{},\"embeddings\":[{}]}}",
                json_escape(model_path),
                json_escape(engine.active_backend()),
                dim,
                fmt_f64_ms(elapsed.as_secs_f64() * 1000.0),
                embeddings.len(),
                emb_arrays.join(",")
            );
        } else {
            for (idx, emb) in embeddings.iter().enumerate() {
                let norm: f32 = emb.fp32.iter().map(|&x| x * x).sum::<f32>().sqrt();
                println!(
                    "  Sequence {}: \"{}\" -> dim={}, norm={:.6}",
                    idx,
                    geru_format::sanitize_for_terminal(doc_refs[idx]),
                    emb.dim,
                    norm
                );
            }
            println!("Elapsed Time              : {:.2} ms", elapsed.as_secs_f64() * 1000.0);
            println!("Total Batch Executed FLOPs: {}", flops.total_flops());
            println!("===========================================================\n");
        }
    } else {
        let prompt_text = opts
            .prompt
            .as_deref()
            .unwrap_or("The GERu runtime streams foundation models cleanly across CPU and GPU.");
        let token_ids = engine.tokenizer.encode(prompt_text, true);
        if let Some(log) = diag_log {
            log.log_event("inference_start", &format!("mode=embed tokens={}", token_ids.len()));
        }
        let (emb, flops) = map_engine_err(engine.embed(prompt_text), "Inference error")?;
        let elapsed = total_start.elapsed();
        if let Some(log) = diag_log {
            log.log_event(
                "complete",
                &format!(
                    "mode=embed tokens={} dim={} elapsed_ms={:.2} total_flops={}",
                    token_ids.len(),
                    emb.dim,
                    elapsed.as_secs_f64() * 1000.0,
                    flops.total_flops()
                ),
            );
        }

        let l2_norm: f32 = emb.fp32.iter().map(|&x| x * x).sum::<f32>().sqrt();

        if opts.json {
            println!(
                "{{\"mode\":\"embed\",\"model\":{},\"backend\":{},\"architecture\":{},\"layers\":{},\"dim\":{},\"tokens\":{},\"elapsed_ms\":{},\"l2_norm\":{},\"embedding\":{}}}",
                json_escape(model_path),
                json_escape(engine.active_backend()),
                json_escape(&engine.model.hyperparams.architecture),
                engine.model.layers.len(),
                emb.dim,
                token_ids.len(),
                fmt_f64_ms(elapsed.as_secs_f64() * 1000.0),
                fmt_f32(l2_norm),
                format_f32_array(&emb.fp32)
            );
        } else {
            let total_flops_num = flops.total_flops();
            let tf = total_flops_num.max(1) as f64;

            println!("\n================== GERu INFERENCE REPORT ==================");
            println!(
                "Input Prompt              : \"{}\"",
                geru_format::sanitize_for_terminal(prompt_text)
            );
            println!("Token Count (Sequence)    : {} tokens", token_ids.len());
            println!("Elapsed Inference Time    : {:.2} ms", elapsed.as_secs_f64() * 1000.0);
            println!("Output Representation (d) : {} dimensions", emb.dim);
            println!("Exact Euclidean L2 Norm   : {:.6}", l2_norm);
            println!(
                "FP32 Embedding [0..8]     : [{:.6}, {:.6}, {:.6}, {:.6}, {:.6}, {:.6}, {:.6}, {:.6}]",
                emb.fp32.first().unwrap_or(&0.0),
                emb.fp32.get(1).unwrap_or(&0.0),
                emb.fp32.get(2).unwrap_or(&0.0),
                emb.fp32.get(3).unwrap_or(&0.0),
                emb.fp32.get(4).unwrap_or(&0.0),
                emb.fp32.get(5).unwrap_or(&0.0),
                emb.fp32.get(6).unwrap_or(&0.0),
                emb.fp32.get(7).unwrap_or(&0.0),
            );
            println!("Multi-Resolution Footprint:");
            println!("  - FP32 Dense Vector     : {} bytes", emb.fp32.len() * 4);
            println!(
                "  - FP16 Half-Precision   : {} bytes (2x compression)",
                emb.fp16.len() * 2
            );
            println!(
                "  - INT8 Quantized Vector : {} bytes (4x compression, scale = {:.6})",
                emb.int8.len(),
                emb.int8_scale
            );
            println!(
                "  - 1-Bit Sign Packed     : {} bytes (32x compression, {} u64 words)",
                emb.binary_u64.len() * 8,
                emb.binary_u64.len()
            );
            println!("Hardware FLOP Breakdown:");
            println!(
                "  - RMSNorm FLOPs         : {:>12} ({:>5.1}%)",
                flops.rmsnorm_flops,
                (flops.rmsnorm_flops as f64 / tf) * 100.0
            );
            println!(
                "  - QKV Projection FLOPs  : {:>12} ({:>5.1}%)",
                flops.qkv_flops,
                (flops.qkv_flops as f64 / tf) * 100.0
            );
            println!(
                "  - RoPE Rotation FLOPs   : {:>12} ({:>5.1}%)",
                flops.rope_flops,
                (flops.rope_flops as f64 / tf) * 100.0
            );
            println!(
                "  - GQA Attention FLOPs   : {:>12} ({:>5.1}%)",
                flops.gqa_flops,
                (flops.gqa_flops as f64 / tf) * 100.0
            );
            println!(
                "  - Attn Output FLOPs     : {:>12} ({:>5.1}%)",
                flops.attn_out_flops,
                (flops.attn_out_flops as f64 / tf) * 100.0
            );
            println!(
                "  - SwiGLU FFN FLOPs      : {:>12} ({:>5.1}%)",
                flops.ffn_flops,
                (flops.ffn_flops as f64 / tf) * 100.0
            );
            println!(
                "  - Output Norm FLOPs     : {:>12} ({:>5.1}%)",
                flops.output_norm_flops,
                (flops.output_norm_flops as f64 / tf) * 100.0
            );
            println!("  - Total Executed FLOPs  : {:>12}", total_flops_num);
            println!("==============================================================\n");
        }
    }

    Ok(())
}
