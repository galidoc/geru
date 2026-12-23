// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! # `geru-pack`: Standalone Multimodal `.geru` v0.1 Converter, Inspector, Verifier & Comparator
//!
//! Subcommands:
//! - `geru-pack convert <hf_dir_or_gguf> -o <output.geru> [--force] [--threads N]`
//! - `geru-pack inspect <file.geru>`
//! - `geru-pack verify <file.geru> [--source <hf_dir_or_gguf>]`
//! - `geru-pack compare <standalone.geru> <reference.gguf> [--json <report.json>] [--threads N]`

#![deny(unsafe_op_in_unsafe_fn)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use geru_format::{
    GeneralMetadataSpec, GeruContainerView, GpuTransformSpec, StorageEncoding, TextModalitySpec,
    TokenizerMetadataSpec, HEADER_MAGIC,
};
use geru_pack::compare::{compare_standalone_vs_gguf, CompareAuditReport};
use geru_pack::gguf_convert::convert_gguf_to_standalone_geru_with_mrl_dims;
use geru_pack::hf_convert::{
    convert_hf_to_standalone_geru_with_mrl_dims_ex, StandalonePackReport,
};
use geru_pack::{hex_sha256, inspect_gpu_vram_summary, parse_mrl_dims_arg, verify_geru_file, PackProfile};

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(8)
}

fn print_usage() {
    println!("GERu-Pack: Standalone Multimodal .geru v0.1 Converter, Inspector, Verifier & Comparator");
    println!("=======================================================================================");
    println!("Subcommands:");
    println!("  geru-pack convert <hf_dir_or_gguf> -o <output.geru> [--mrl-dims <d1,d2,...>] [--no-fast-per-row] [--fast-per-row-smooth-wdown] [--hadamard-2pass] [--no-hadamard] [--force] [--threads N]");
    println!("      (default)                   Unified CPU+GPU zero-copy layout (`geru.layout = \"unified_fast_row\"`, H_128)");
    println!("      --mrl-dims <dims>           Comma-separated strictly ascending positive MRL dimensions");
    println!("      --no-fast-per-row           Opt out of unified_fast_row and pack group128_strict instead (mutually exclusive with --fast-per-row*)");
    println!("      --fast-per-row-smooth-wdown Opt-in SmoothQuant W_down with 2-pass H_128 (HF & GGUF -> .geru)");
    println!("      --hadamard-2pass            Opt-in 2-pass transposed H_128 on {{qkv, wo, gate_up}} (requires unified/fast-per-row + Hadamard)");
    println!("  geru-pack inspect <file.geru>");
    println!("  geru-pack verify  <file.geru> [--source <hf_dir_or_gguf>]");
    println!("  geru-pack compare <standalone.geru> <reference.gguf> [--json <report.json>] [--threads N]");
    println!("  geru-pack --version | -V");
}

fn cmd_convert(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut source_opt: Option<PathBuf> = None;
    let mut output_opt: Option<PathBuf> = None;
    let mut force = false;
    let mut threads = default_threads();
    let mut profile = PackProfile::Unified;
    let mut use_hadamard = true;
    let mut use_hadamard_2pass = false;
    let mut fast_per_row = false;
    let mut fast_per_row_explicit = false;
    let mut fast_per_row_smooth_wdown = false;
    let mut no_fast_per_row = false;
    let mut mrl_dims: Vec<u32> = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" if i + 1 < args.len() => {
                output_opt = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--force" | "-f" => {
                force = true;
                i += 1;
            }
            "--no-hadamard" => {
                use_hadamard = false;
                i += 1;
            }
            "--hadamard-2pass" => {
                use_hadamard_2pass = true;
                i += 1;
            }
            "--fast-per-row" => {
                fast_per_row = true;
                fast_per_row_explicit = true;
                i += 1;
            }
            "--fast-per-row-smooth-wdown" => {
                profile = PackProfile::Gpu;
                fast_per_row = true;
                fast_per_row_explicit = true;
                fast_per_row_smooth_wdown = true;
                i += 1;
            }
            "--no-fast-per-row" => {
                profile = PackProfile::Gpu;
                no_fast_per_row = true;
                fast_per_row = false;
                i += 1;
            }
            "--mrl-dims" => {
                if i + 1 >= args.len() {
                    return Err("--mrl-dims requires a comma-separated list of positive integers".into());
                }
                mrl_dims = parse_mrl_dims_arg(&args[i + 1]).map_err(|e| {
                    format!(
                        "invalid --mrl-dims '{}': {}",
                        geru_format::sanitize_for_terminal(&args[i + 1]),
                        e
                    )
                })?;
                i += 2;
            }
            "--threads" | "-t" if i + 1 < args.len() => {
                let parsed: usize = args[i + 1].parse()?;
                if parsed == 0 || parsed > 256 {
                    return Err(format!("--threads {} must be in 1..=256", parsed).into());
                }
                threads = parsed;
                i += 2;
            }
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            arg if !arg.starts_with('-') => {
                if source_opt.is_none() {
                    source_opt = Some(PathBuf::from(arg));
                } else if output_opt.is_none() {
                    output_opt = Some(PathBuf::from(arg));
                } else {
                    return Err(format!("unexpected positional argument '{}'", arg).into());
                }
                i += 1;
            }
            other => {
                eprintln!(
                    "[ERROR] unknown option '{}' for 'geru-pack convert'",
                    geru_format::sanitize_for_terminal(other)
                );
                std::process::exit(3);
            }
        }
    }

    if no_fast_per_row && (fast_per_row_explicit || fast_per_row_smooth_wdown) {
        eprintln!(
            "[ERROR] --no-fast-per-row cannot be combined with --fast-per-row or --fast-per-row-smooth-wdown"
        );
        std::process::exit(3);
    }

    let source = source_opt.ok_or("missing <hf_dir_or_gguf> input path")?;
    if !source.exists() {
        return Err(format!("source path does not exist: {}", source.display()).into());
    }

    let is_hf_source = source.is_dir()
        || source
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"));

    let output = match output_opt {
        Some(p) => p,
        None => {
            if source.is_dir() {
                let stem = source
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("model");
                source
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join(format!("{}.geru", stem))
            } else {
                source.with_extension("geru")
            }
        }
    };

    if output.symlink_metadata().is_ok() {
        geru_format::reject_if_symlink(&output).map_err(|e| format!("[GERU-SECURITY] {}", e))?;
        if !force {
            return Err(format!(
                "output file '{}' already exists (pass --force to replace it)",
                geru_format::sanitize_for_terminal(&output.display().to_string())
            )
            .into());
        }
    }
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            geru_format::create_dir_all_checked(parent)?;
        }
    }

    println!("==========================================================================================");
    println!("   GERu-Pack: Direct Standalone Multimodal .geru v0.1 Converter");
    println!(
        "   Source       : {}",
        geru_format::sanitize_for_terminal(&geru_rt::fs_util::display_repo_relative(&source))
    );
    println!(
        "   Output       : {}",
        geru_format::sanitize_for_terminal(&geru_rt::fs_util::display_repo_relative(&output))
    );
    println!("   Threads      : {}", threads);
    println!("==========================================================================================");

    let effective_hadamard = use_hadamard;
    let effective_fast_per_row = fast_per_row || profile == PackProfile::Unified;

    let report: StandalonePackReport = if is_hf_source {
        convert_hf_to_standalone_geru_with_mrl_dims_ex(
            &source,
            &output,
            threads,
            profile,
            effective_hadamard,
            effective_fast_per_row,
            fast_per_row_smooth_wdown,
            use_hadamard_2pass,
            force,
            &mrl_dims,
        )?
    } else {
        convert_gguf_to_standalone_geru_with_mrl_dims(
            &source,
            &output,
            threads,
            profile,
            effective_hadamard,
            effective_fast_per_row,
            fast_per_row_smooth_wdown,
            use_hadamard_2pass,
            force,
            &mrl_dims,
        )?
    };

    let src_mib = report.source_bytes as f64 / (1024.0 * 1024.0);
    let out_mib = report.output_bytes as f64 / (1024.0 * 1024.0);
    let layers_mib = report.layers_region_bytes as f64 / (1024.0 * 1024.0);
    let reduction = (1.0 - (report.output_bytes as f64 / report.source_bytes.max(1) as f64)) * 100.0;

    println!(
        "[SUCCESS] Standalone .geru v{}.{} packed & cryptographically sealed in {:.2}s!",
        report.header.version_major, report.header.version_minor, report.elapsed_secs
    );
    println!("------------------------------------------------------------------------------------------");
    println!(
        "   Model / Arch       : {} ({}, source={})",
        geru_format::sanitize_for_terminal(&report.model_name),
        geru_format::sanitize_for_terminal(&report.architecture),
        geru_format::sanitize_for_terminal(&report.source_format)
    );
    println!(
        "   Backbone           : {} layers | d_model={} | vocab={} | tensors={}",
        report.layer_count, report.hidden_size, report.vocab_size, report.tensor_count
    );
    if !mrl_dims.is_empty() {
        println!("   MRL Dims           : {:?}", mrl_dims);
    }
    println!(
        "   Source Size        : {:.2} MiB ({:.2} GiB)",
        src_mib,
        src_mib / 1024.0
    );
    println!(
        "   Standalone .geru   : {:.2} MiB ({:.2} GiB)  [{:.1}% smaller than source]",
        out_mib,
        out_mib / 1024.0,
        reduction
    );
    println!(
        "   Layers Region      : {:.2} MiB (offset {} .. {}) (token_embd outside layers_region)",
        layers_mib,
        report.header.layers_region_offset,
        report.header.layers_region_offset + report.header.layers_region_byte_len
    );
    println!(
        "   Meta SHA-256       : {}",
        hex_sha256(&report.header.meta_sha256)
    );
    println!(
        "   Source Manifest    : {}",
        hex_sha256(&report.header.source_manifest_sha256)
    );
    println!("==========================================================================================");
    Ok(())
}

fn cmd_inspect(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let Some(path_str) = args.first() else {
        print_usage();
        std::process::exit(1);
    };
    let path = PathBuf::from(path_str);
    let file = geru_rt::fs_util::exclusive_read_open(&path)?;
    // SAFETY: read-only memory map over exclusively read-locked file handle.
    let mmap = unsafe { memmap2::MmapOptions::new().map(&file)? };
    let bytes = &mmap[..];

    if bytes.len() >= 8 && bytes[0..8] == HEADER_MAGIC {
        let view = GeruContainerView::parse_and_validate(bytes)?;
        let hdr = view.header();
        let general = GeneralMetadataSpec::from_kv_map(view.kv()).ok();
        let text = TextModalitySpec::from_kv_map(view.kv()).ok();
        let tok = TokenizerMetadataSpec::from_kv_map(view.kv()).ok();

        let mut enc_counts: BTreeMap<String, (usize, u64)> = BTreeMap::new();
        let mut global_bytes = 0u64;
        for t in view.tensors() {
            let e = enc_counts
                .entry(format!("{:?}", t.encoding))
                .or_insert((0, 0));
            e.0 += 1;
            e.1 += t.payload_byte_len;
            if t.layer_index < 0 {
                global_bytes += t.payload_byte_len;
            }
        }

        println!("==========================================================================================");
        println!(
            "   GERu Standalone Container Inspection: {} (v{}.{})",
            geru_format::sanitize_for_terminal(&geru_rt::fs_util::display_repo_relative(&path)),
            hdr.version_major,
            hdr.version_minor
        );
        println!("==========================================================================================");
        println!(
            "   Total File Size     : {} B ({:.2} MiB / {:.3} GiB)",
            hdr.total_file_byte_len,
            hdr.total_file_byte_len as f64 / (1024.0 * 1024.0),
            hdr.total_file_byte_len as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        println!(
            "   Flags / Modalities  : flags={:#x} | modality_mask={:#x} | page_align={} B",
            hdr.flags, hdr.modality_mask, hdr.page_align
        );
        let mrl_supported = (hdr.flags & geru_format::FLAG_MRL_SUPPORTED) != 0;
        let mrl_dims_ref: &[u32] = text.as_ref().map(|tx| tx.mrl_dims.as_slice()).unwrap_or(&[]);
        println!(
            "   MRL Support         : FLAG_MRL_SUPPORTED={} (mrl_supported={}) | text.mrl_dims={:?}",
            mrl_supported, mrl_supported, mrl_dims_ref
        );
        println!(
            "   Sections            : KV=[{}..+{} B ({} keys)] | TOC=[{}..+{} B ({} tensors)] | DataOffset={}",
            hdr.kv_offset,
            hdr.kv_byte_len,
            hdr.kv_count,
            hdr.toc_offset,
            hdr.toc_byte_len,
            hdr.tensor_count,
            hdr.data_section_offset
        );
        println!(
            "   Memory Regions      : GlobalPayloads={:.2} MiB | LayersRegion=[{}..{}] ({:.2} MiB)",
            global_bytes as f64 / (1024.0 * 1024.0),
            hdr.layers_region_offset,
            hdr.layers_region_offset + hdr.layers_region_byte_len,
            hdr.layers_region_byte_len as f64 / (1024.0 * 1024.0)
        );
        if let Ok((dma_ready, gpu_spec, layers_vram, max_layer_vram, stream_8l_2s, layer_cnt)) =
            inspect_gpu_vram_summary(&view)
        {
            let enc_desc = gpu_spec
                .as_ref()
                .map(|g| format!(
                    "enc='{}' | payload_align={} B | scale_align={} B",
                    geru_format::sanitize_for_terminal(&g.panel_encoding),
                    g.min_payload_align,
                    g.min_scale_align
                ))
                .unwrap_or_else(|| "legacy container (no gpu.* metadata)".to_string());
            println!(
                "   GPU DMA & VRAM      : dma_ready={} ({}) | layers_vram_bytes={} ({:.2} MiB) | max_layer_vram_bytes={} ({:.2} MiB) | stream(8L/2S, L={})={:.2} MiB",
                dma_ready,
                enc_desc,
                layers_vram,
                layers_vram as f64 / (1024.0 * 1024.0),
                max_layer_vram,
                max_layer_vram as f64 / (1024.0 * 1024.0),
                layer_cnt,
                stream_8l_2s as f64 / (1024.0 * 1024.0),
            );
        }
        if let Ok(xform) = GpuTransformSpec::from_kv_map(view.kv()) {
            if xform.gamma_folded || xform.hadamard_block > 0 {
                let gamma_roles_label = if !xform.gamma_folded {
                    "none"
                } else if xform.gamma_folded_roles.is_empty() {
                    "attn,ffn"
                } else {
                    xform.gamma_folded_roles.as_str()
                };
                let safe_gamma = geru_format::sanitize_for_terminal(gamma_roles_label);
                let safe_hadamard = geru_format::sanitize_for_terminal(&xform.hadamard_roles);
                let safe_2pass = if xform.hadamard_2pass_roles.is_empty() {
                    "none".to_string()
                } else {
                    geru_format::sanitize_for_terminal(&xform.hadamard_2pass_roles)
                };
                println!(
                    "   GPU Transforms      : gamma_folded={} ({}) | hadamard_block={} | roles='{}' | hadamard_2pass='{}'",
                    xform.gamma_folded,
                    safe_gamma,
                    xform.hadamard_block,
                    safe_hadamard,
                    safe_2pass
                );
            }
        }
        println!(
            "   Meta CRC32C/SHA256  : {:#010x} | {}",
            hdr.meta_crc32c,
            hex_sha256(&hdr.meta_sha256)
        );
        println!(
            "   Footer (v{}.{})       : OK | magic=FOOTER_MAGIC | crc32c={:#010x}",
            hdr.version_major,
            hdr.version_minor,
            view.footer().footer_crc32c
        );
        println!(
            "   Source Manifest     : {}",
            hex_sha256(&hdr.source_manifest_sha256)
        );
        if let Some(g) = general {
            let layout_str = view
                .kv()
                .get(geru_format::keys::GERU_LAYOUT)
                .and_then(geru_format::GeruKvValue::as_str)
                .unwrap_or("<none>");
            println!(
                "   General Spec        : name='{}' | arch='{}' | task='{}' | source='{}' | layout='{}'",
                geru_format::sanitize_for_terminal(&g.name),
                geru_format::sanitize_for_terminal(&g.architecture),
                geru_format::sanitize_for_terminal(&g.task),
                geru_format::sanitize_for_terminal(&g.source_format),
                geru_format::sanitize_for_terminal(layout_str)
            );
        }
        if let Some(tx) = text {
            println!(
                "   Text Backbone       : L={} | d_model={} | ffn={} | H_q={} | H_kv={} | head_dim={} | pool='{}' | eps={} | rope={}",
                tx.layer_count,
                tx.hidden_size,
                tx.ffn_size,
                tx.head_count,
                tx.kv_head_count,
                tx.head_dim,
                geru_format::sanitize_for_terminal(&tx.pooling_type),
                tx.rms_norm_eps,
                tx.rope_theta
            );
        }
        if let Some(tk) = tok {
            println!(
                "   Embedded Tokenizer  : model='{}' | pre='{}' | vocab={} | merges={} | bos={:?}(add={}) | eos={:?}(add={}) | pad={:?}",
                geru_format::sanitize_for_terminal(&tk.model),
                geru_format::sanitize_for_terminal(&tk.pre_tokenizer),
                tk.tokens.len(),
                tk.merges.len(),
                tk.bos_token_id,
                tk.add_bos,
                tk.eos_token_id,
                tk.add_eos,
                tk.pad_token_id
            );
        }
        println!("------------------------------------------------------------------------------------------");
        println!("   Tensor Storage Breakdown:");
        for (enc, (cnt, b)) in &enc_counts {
            println!(
                "     - {:<22} : {:>4} tensor(s), {:>9.2} MiB",
                enc,
                cnt,
                *b as f64 / (1024.0 * 1024.0)
            );
        }
        println!("------------------------------------------------------------------------------------------");
        println!("   Global & Sample Layer Tensors:");
        for t in view.tensors().iter().filter(|t| t.layer_index < 0 || t.layer_index == 0).take(14) {
            let enc_tag = match t.encoding {
                StorageEncoding::GpuTcI8Row => "GpuTcI8Row",
                StorageEncoding::GpuTcI8Group128 => "GpuTcI8Group128",
                StorageEncoding::UnifiedI8Row => "UnifiedI8Row",
                StorageEncoding::UnifiedI8RowG128Aux => "UnifiedI8RowG128Aux",
                StorageEncoding::Rowq8TetradU8F32 => "Rowq8TetradU8F32",
                StorageEncoding::Blockq8TetradU8F16 => "Blockq8TetradU8F16",
                StorageEncoding::BF16 => "BF16",
                StorageEncoding::F16 => "F16",
                StorageEncoding::F32 => "F32",
                StorageEncoding::Q8_0 => "Q8_0",
            };
            println!(
                "     [L={:>2}] {:<30} {:<18} dims={:<16} off={:>10} len={:>8.2} MiB crc={:#010x}",
                t.layer_index,
                geru_format::sanitize_for_terminal(&t.name),
                enc_tag,
                format!("{:?}", &t.dims[..t.n_dims as usize]),
                t.payload_offset,
                t.payload_byte_len as f64 / (1024.0 * 1024.0),
                t.payload_crc32c
            );
        }
        println!("==========================================================================================");
        return Ok(());
    }

    Err(format!(
        "unrecognized container magic in '{}'",
        geru_format::sanitize_for_terminal(&geru_rt::fs_util::display_repo_relative(&path))
    )
    .into())
}

fn cmd_verify(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    if args.is_empty() {
        print_usage();
        std::process::exit(1);
    }
    let geru_path = PathBuf::from(&args[0]);
    let mut explicit_source: Option<PathBuf> = None;
    let mut i = 1usize;
    while i < args.len() {
        if args[i] == "--source" && i + 1 < args.len() {
            explicit_source = Some(PathBuf::from(&args[i + 1]));
            i += 2;
        } else {
            return Err(format!(
                "unknown verify argument '{}'",
                geru_format::sanitize_for_terminal(&args[i])
            )
            .into());
        }
    }

    let t0 = Instant::now();
    let summary = verify_geru_file(&geru_path, explicit_source.as_deref())?;
    println!(
        "[VERIFY OK] {} verified in {:.2} ms\n  {}",
        geru_format::sanitize_for_terminal(&geru_rt::fs_util::display_repo_relative(&geru_path)),
        t0.elapsed().as_secs_f64() * 1000.0,
        summary
    );
    Ok(())
}

fn cmd_compare(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    if args.len() < 2 {
        print_usage();
        std::process::exit(1);
    }
    let standalone_path = PathBuf::from(&args[0]);
    let gguf_path = PathBuf::from(&args[1]);
    let mut json_out: Option<PathBuf> = None;
    let mut threads = default_threads();

    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--json" if i + 1 < args.len() => {
                json_out = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--threads" | "-t" if i + 1 < args.len() => {
                let parsed: usize = args[i + 1].parse()?;
                if parsed == 0 || parsed > 256 {
                    return Err(format!("--threads {} must be in 1..=256", parsed).into());
                }
                threads = parsed;
                i += 2;
            }
            other => {
                return Err(format!(
                    "unknown option '{}' for 'geru-pack compare'",
                    geru_format::sanitize_for_terminal(other)
                )
                .into());
            }
        }
    }

    let rep = compare_standalone_vs_gguf(
        &standalone_path,
        &gguf_path,
        json_out.as_deref(),
        threads,
    )?;
    print_compare_report(&rep, json_out.as_deref());
    Ok(())
}

fn print_compare_report(r: &CompareAuditReport, json_out: Option<&Path>) {
    println!("==========================================================================================================");
    println!(" GERu SAFETENSORS->.geru vs GGUF IN-RAM MATHEMATICAL AUDIT");
    println!("==========================================================================================================");
    println!(
        "  Standalone .geru : {} ({:.2} MiB total, {:.2} MiB layers_region)",
        geru_format::sanitize_for_terminal(&r.standalone_path),
        r.standalone_bytes as f64 / (1024.0 * 1024.0),
        r.standalone_layers_region_bytes as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  Reference .gguf  : {} ({:.2} MiB) | Audit Time: {:.2}s",
        geru_format::sanitize_for_terminal(&r.reference_gguf_path),
        r.reference_gguf_bytes as f64 / (1024.0 * 1024.0),
        r.elapsed_secs
    );
    println!("----------------------------------------------------------------------------------------------------------");
    println!(
        "  [1. Hyperparams]   Exact Match = {} | arch='{}' L={} d={} ffn={} H={}/{} hd={} pool={} eps={} rope={}",
        r.hyperparams.exact_match,
        geru_format::sanitize_for_terminal(&r.hyperparams.standalone_arch),
        r.hyperparams.layer_count,
        r.hyperparams.hidden_size,
        r.hyperparams.ffn_size,
        r.hyperparams.head_count,
        r.hyperparams.head_count_kv,
        r.hyperparams.head_dim,
        geru_format::sanitize_for_terminal(&r.hyperparams.pooling_standalone),
        r.hyperparams.rms_norm_eps_standalone,
        r.hyperparams.rope_theta_standalone
    );
    println!(
        "  [2. Tokenizer]     Exact Match = {} | vocab={}/{} ({:.2}%) | merges={}/{} ({:.2}%) | eos={:?} add_eos={}",
        r.tokenizer.exact_config_match,
        r.tokenizer.token_strings_exact_matches,
        r.tokenizer.vocab_size_gguf,
        r.tokenizer.token_strings_match_pct,
        r.tokenizer.merges_exact_matches,
        r.tokenizer.merges_count_gguf,
        r.tokenizer.merges_match_pct,
        r.tokenizer.eos_id_standalone,
        r.tokenizer.add_eos_standalone
    );
    if r.tokenizer.oracle_suite_found {
        println!(
            "                     Diverse Prompts = {}/{} ({:.2}%) | Golden Oracle 442 = {}/{} vs GGUF ({:.2}%), {}/{} vs HF ({:.2}%)",
            r.tokenizer.diverse_prompts_exact_matches,
            r.tokenizer.diverse_prompts_total,
            r.tokenizer.diverse_prompts_match_pct,
            r.tokenizer.oracle_exact_vs_gguf,
            r.tokenizer.oracle_prompts_total,
            r.tokenizer.oracle_exact_vs_gguf_pct,
            r.tokenizer.oracle_exact_vs_hf,
            r.tokenizer.oracle_prompts_total,
            r.tokenizer.oracle_exact_vs_hf_pct
        );
    }
    println!(
        "  [3. token_embd]    {} vs {} ({}x{} = {}M elems) | Exact f32 Eq = {:.2}% | Mean Row Cos = {:.8} (Min = {:.8})",
        r.token_embd.standalone_encoding,
        r.token_embd.gguf_type,
        r.token_embd.vocab_rows,
        r.token_embd.hidden_dim,
        r.token_embd.total_elements / 1_000_000,
        r.token_embd.exact_f32_equal_pct,
        r.token_embd.mean_row_cosine,
        r.token_embd.min_row_cosine
    );
    println!(
        "                     FP16 Subnormal Range (<2^-14): {} elems ({} flushed to 0 in FP16) | Normal max|diff|={:.3e} | Mean|diff|={:.3e}",
        r.token_embd.fp16_subnormal_range_elems,
        r.token_embd.fp16_underflow_to_zero_elems,
        r.token_embd.normal_range_max_abs_diff,
        r.token_embd.mean_abs_diff
    );
    println!(
        "  [4. 1D RMSNorms]   {} tensors ({} elems) | Exact f32 Tensors = {}/{} | Max|diff| = {:.3e} | Min Cos = {:.10}",
        r.norms_1d.tensor_count,
        r.norms_1d.total_elements,
        r.norms_1d.exact_f32_equal_tensors,
        r.norms_1d.tensor_count,
        r.norms_1d.max_abs_diff,
        r.norms_1d.min_cosine
    );
    let g = &r.gemm_matrices.overall;
    let rq = &r.gemm_matrices.rowq8_tetrad_u8_f32;
    let bq = &r.gemm_matrices.blockq8_tetrad_u8_f16;
    println!(
        "  [5. GEMM Panels]   {} matrices ({:.1}M elems) | Exact u8={:.2}% | |dq|<=1: {:.4}% | |dq|<=2: {:.5}% | max|dq|={}",
        g.matrix_count,
        g.total_elements as f64 / 1e6,
        g.exact_u8_byte_match_pct,
        g.within_1_lsb_pct,
        g.within_2_lsb_pct,
        g.max_abs_dq
    );
    println!(
        "                     Dequant Matrix Cosine: Mean={:.9}, p05={:.9}, Min={:.9} ({}) | Scale RelDiff Mean={:.3e} Max={:.3e}",
        g.dequant_cosine_mean,
        g.dequant_cosine_p05,
        g.dequant_cosine_min,
        geru_format::sanitize_for_terminal(&g.min_cosine_tensor),
        g.mean_rel_scale_diff,
        g.max_rel_scale_diff
    );
    println!(
        "                     - Rowq8   ({:>3} mats): Exact u8={:.2}% | |dq|<=1={:.4}% | max|dq|={} | Dequant Cos Mean={:.9} Min={:.9}",
        rq.matrix_count,
        rq.exact_u8_byte_match_pct,
        rq.within_1_lsb_pct,
        rq.max_abs_dq,
        rq.dequant_cosine_mean,
        rq.dequant_cosine_min
    );
    println!(
        "                     - Blockq8 ({:>3} mats): Exact u8={:.2}% | |dq|<=1={:.4}% | max|dq|={} | Dequant Cos Mean={:.9} Min={:.9}",
        bq.matrix_count,
        bq.exact_u8_byte_match_pct,
        bq.within_1_lsb_pct,
        bq.max_abs_dq,
        bq.dequant_cosine_mean,
        bq.dequant_cosine_min
    );
    let e2e = &r.end_to_end_embeddings;
    println!(
        "  [6. End-to-End]    {} prompts (All Tokens Identical={}) | Cosine Mean={:.8} | p05={:.8} | Min={:.8} | Max L2={:.6} | Max Linf={:.6}",
        e2e.prompt_count,
        e2e.all_tokens_identical,
        e2e.cosine_mean,
        e2e.cosine_p05,
        e2e.cosine_min,
        e2e.l2_distance_max,
        e2e.linf_max_abs_diff
    );
    println!(
        "                     Cold Open (layers=8): Standalone .geru = {:.2} ms vs GGUF+.geru = {:.2} ms",
        e2e.standalone_open_ms, e2e.gguf_open_ms
    );
    if let Some(jp) = json_out {
        println!(
            "  [JSON Report]      Saved to {}",
            geru_format::sanitize_for_terminal(&geru_rt::fs_util::display_repo_relative(jp))
        );
    }
    println!("==========================================================================================================");
}

fn main() {
    if let Err(e) = run() {
        eprintln!(
            "Error: {}",
            geru_format::sanitize_for_terminal(&e.to_string())
        );
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    geru_rt::fs_util::harden_cli_dll_search_order();
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 || args[1] == "--help" || args[1] == "-h" {
        print_usage();
        return Ok(());
    }
    if args[1] == "--version" || args[1] == "-V" {
        println!("geru-pack {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }

    match args[1].as_str() {
        "convert" => return cmd_convert(&args[2..]),
        "inspect" => return cmd_inspect(&args[2..]),
        "verify" => return cmd_verify(&args[2..]),
        "compare" => return cmd_compare(&args[2..]),
        _ => {}
    }

    let src = PathBuf::from(&args[1]);
    if !args[1].starts_with('-') && src.exists() {
        return cmd_convert(&args[1..]);
    }

    eprintln!(
        "[ERROR] Unknown subcommand or missing source path: {}",
        geru_format::sanitize_for_terminal(&args[1])
    );
    print_usage();
    std::process::exit(1);
}
