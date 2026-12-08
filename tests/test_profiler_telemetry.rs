use geru_rt::telemetry::{
    cycles_to_us, estimate_cpu_freq_ghz, format_cycles_with_commas, rdtsc, LayerCycleProfile,
};

#[test]
fn test_rdtsc_monotonicity() {
    let t0 = rdtsc();
    // Perform short work
    let mut sum = 0u64;
    for i in 0..10_000 {
        sum = sum.wrapping_add(i);
    }
    std::hint::black_box(sum);
    let t1 = rdtsc();

    assert!(t1 >= t0, "RDTSC must be monotonically non-decreasing: t0={}, t1={}", t0, t1);
    let diff = t1 - t0;
    assert!(diff > 0, "Loop must consume > 0 cycles");
}

#[test]
fn test_cycles_to_us_conversion() {
    // At 3.0 GHz, 3,000,000,000 cycles = 1 second = 1,000,000 us.
    // 3,000 cycles = 1 us.
    let us = cycles_to_us(3000, 3.0);
    assert!((us - 1.0).abs() < 1e-6);

    let us_zero_freq = cycles_to_us(3000, 0.0); // should fallback to 3.0 GHz
    assert!((us_zero_freq - 1.0).abs() < 1e-6);

    // At 4.0 GHz, 4000 cycles = 1 us.
    let us_4g = cycles_to_us(4000, 4.0);
    assert!((us_4g - 1.0).abs() < 1e-6);
}

#[test]
fn test_estimate_cpu_freq_ghz() {
    let freq = estimate_cpu_freq_ghz();
    println!("Estimated CPU Frequency: {:.2} GHz", freq);
    assert!((0.5..=8.0).contains(&freq), "Frequency must be within realistic bounds");
}

#[test]
fn test_format_cycles_with_commas() {
    assert_eq!(format_cycles_with_commas(0), "0");
    assert_eq!(format_cycles_with_commas(12), "12");
    assert_eq!(format_cycles_with_commas(123), "123");
    assert_eq!(format_cycles_with_commas(1234), "1,234");
    assert_eq!(format_cycles_with_commas(1234567), "1,234,567");
    assert_eq!(format_cycles_with_commas(12450100), "12,450,100");
}

#[test]
fn test_layer_cycle_profile_calculations_and_table() {
    let profile = LayerCycleProfile {
        prefetch_cycles: 12_450_100,
        attn_norm_cycles: 312_040,
        qkv_cycles: 15_120_400,
        rope_cycles: 450_200,
        gqa_cycles: 3_100_200,
        attn_out_cycles: 5_240_100,
        ffn_cycles: 13_850_000,
        // Residual/norm stages split out of the ffn_cycles window.
        residual_norm_cycles: 1_200_000,
        ffn_residual_cycles: 800_000,
        evict_cycles: 350_000,
        total_cycles: 52_873_040,
    };

    let profiled_sum = profile.sum_profiled_cycles();
    assert_eq!(profiled_sum, 52_873_040);
    assert_eq!(profile.unprofiled_cycles(), 0);

    // Stage percentage checks
    let prefetch_pct = profile.percentage(profile.prefetch_cycles);
    assert!((prefetch_pct - 23.55).abs() < 0.1);

    let qkv_pct = profile.percentage(profile.qkv_cycles);
    assert!((qkv_pct - 28.59).abs() < 0.1);

    let ffn_pct = profile.percentage(profile.ffn_cycles);
    assert!((ffn_pct - 26.20).abs() < 0.1);

    let residual_pct = profile.percentage(profile.residual_norm_cycles);
    assert!((residual_pct - 2.27).abs() < 0.1);

    // Table printing test
    let freq = 3.8;
    let table = profile.format_table(freq);
    println!("\nFormatted Stage Attribution Table:\n{}", table);

    // Check table content
    assert!(table.contains("Transformer Layer Pipeline Stage"));
    assert!(table.contains("Weight Prefetch / Streaming"));
    assert!(table.contains("Pre-Attention RMSNorm"));
    assert!(table.contains("QKV Projections"));
    assert!(table.contains("RoPE Positional Embedding"));
    assert!(table.contains("GQA Online Attention"));
    assert!(table.contains("Attention Output (Wo)"));
    assert!(table.contains("SwiGLU Feed-Forward (FFN)"));
    assert!(table.contains("Weight Evict / Ring Advance"));
    assert!(table.contains("Residual Add + Pre-FFN RMSNorm"));
    // The post-FFN residual add is fused into the W_down GEMM epilogue,
    // so stage 10's label changed accordingly.
    assert!(table.contains("Post-FFN Residual (fused into 7)"));
    assert!(table.contains("Total Layer Execution"));
    assert!(table.contains("3.80 GHz"));

    // Multi-layer aggregation test
    let profiles = vec![profile, profile];
    let agg = LayerCycleProfile::aggregate(&profiles);
    assert_eq!(agg.total_cycles, profile.total_cycles * 2);

    let avg = LayerCycleProfile::average(&profiles);
    assert_eq!(avg.total_cycles, profile.total_cycles);

    let summary = LayerCycleProfile::format_summary_table(&profiles, freq);
    assert!(summary.contains("2 Layers Analyzed"));
}

#[test]
fn test_gpu_clk_isa_attribution_roofline_and_nvml_rendering() {
    use geru_rt::gpu::pipelines::PipelineIsaStats;
    use geru_rt::gpu::profiler::{
        GpuBoundaryMetrics, GpuClockBreakdown, GpuDetailedProfile, GpuGraphPassDelta,
        GpuRooflineSpec,
    };
    use geru_rt::gpu::vk_sys::{
        decode_nvml_throttle_reasons, NvmlMonitor, NvmlTelemetrySnapshot,
    };

    // 1. Hardware Roofline math (dense ops/clk/SM): Volta 7.0 vs Turing 7.5 vs GA100 8.0 vs GA10x/Ada 8.9 vs Hopper 9.0 vs Blackwell 10.0/12.0
    let rf70 = GpuRooflineSpec::from_hw(7, 0, 80, 1530.0, 877_000, 4096, Some("Tesla V100")).unwrap();
    assert_eq!(rf70.int8_ops_per_sm_clk, 512.0);
    assert_eq!(rf70.fp16_ops_per_sm_clk, 1024.0);
    assert_eq!(rf70.fp32_ops_per_sm_clk, 128.0);

    let rf75 = GpuRooflineSpec::from_hw(7, 5, 40, 1770.0, 7_000_000, 256, Some("NVIDIA GeForce RTX 2070 SUPER")).unwrap();
    assert_eq!(rf75.int8_ops_per_sm_clk, 2048.0);
    assert_eq!(rf75.fp16_ops_per_sm_clk, 512.0);
    assert_eq!(rf75.fp32_ops_per_sm_clk, 128.0);
    assert!((rf75.peak_mem_bw_gb_s - 448.0).abs() < 1e-6);
    assert!((rf75.peak_int8_tops - 144.9984).abs() < 1e-4);

    let rft4 = GpuRooflineSpec::from_hw(7, 5, 40, 1590.0, 5_000_000, 256, Some("Tesla T4")).unwrap();
    assert_eq!(rft4.fp16_ops_per_sm_clk, 1024.0);

    let rf80 = GpuRooflineSpec::from_hw(8, 0, 108, 1410.0, 1_215_000, 5120, Some("NVIDIA A100-SXM4-80GB")).unwrap();
    assert_eq!(rf80.int8_ops_per_sm_clk, 4096.0);
    assert_eq!(rf80.fp16_ops_per_sm_clk, 2048.0);
    assert_eq!(rf80.fp32_ops_per_sm_clk, 128.0);

    let rf89 = GpuRooflineSpec::from_hw(8, 9, 128, 2520.0, 10_501_000, 384, Some("NVIDIA GeForce RTX 4090")).unwrap();
    assert_eq!(rf89.int8_ops_per_sm_clk, 2048.0);
    assert_eq!(rf89.fp16_ops_per_sm_clk, 512.0);
    assert_eq!(rf89.fp32_ops_per_sm_clk, 256.0);

    let rf_l40s = GpuRooflineSpec::from_hw(8, 9, 142, 2520.0, 9_001_000, 384, Some("NVIDIA L40S")).unwrap();
    assert_eq!(rf_l40s.fp16_ops_per_sm_clk, 1024.0);

    let rf90 = GpuRooflineSpec::from_hw(9, 0, 132, 1830.0, 2_619_000, 5120, Some("NVIDIA H100")).unwrap();
    assert_eq!(rf90.int8_ops_per_sm_clk, 8192.0);
    assert_eq!(rf90.fp16_ops_per_sm_clk, 4096.0);
    assert_eq!(rf90.fp32_ops_per_sm_clk, 256.0);

    let rf100 = GpuRooflineSpec::from_hw(10, 0, 148, 1965.0, 4_000_000, 8192, Some("NVIDIA B200")).unwrap();
    assert_eq!(rf100.int8_ops_per_sm_clk, 16384.0);
    assert_eq!(rf100.fp16_ops_per_sm_clk, 8192.0);

    let rf120 = GpuRooflineSpec::from_hw(12, 0, 170, 2407.0, 14_000_000, 512, Some("NVIDIA GeForce RTX 5090")).unwrap();
    assert_eq!(rf120.int8_ops_per_sm_clk, 2048.0);
    assert_eq!(rf120.fp16_ops_per_sm_clk, 512.0);
    assert_eq!(rf120.fp32_ops_per_sm_clk, 256.0);

    // 2. Throttle decoder + optional NVML snapshot load
    assert_eq!(decode_nvml_throttle_reasons(0), vec!["None".to_string()]);
    let reasons = decode_nvml_throttle_reasons(0x4 | 0x8 | 0x40);
    assert!(reasons.contains(&"SwPowerCap".to_string()));
    assert!(reasons.contains(&"HwSlowdown".to_string()));
    assert!(reasons.contains(&"HwThermalSlowdown".to_string()));
    if let Some(nv) = NvmlMonitor::try_load() {
        let snap = nv.query_telemetry_snapshot();
        assert!(snap.sm_clock_mhz.is_none() || snap.sm_clock_mhz.unwrap() > 0);
    }

    // 3. `_clk` ISA attribution merge + ASCII/Markdown rendering + serde roundtrip
    let prod_stats = vec![PipelineIsaStats {
        pipeline_name: "gemm_i8_tc_m64".to_string(),
        subgroup_size: 32,
        vgpr_count: Some(124),
        occupancy_pct: Some(50.0),
        local_spill_bytes: Some(0),
        shared_mem_bytes: Some(8192),
        ..Default::default()
    }];
    let clk_stats = vec![PipelineIsaStats {
        pipeline_name: "gemm_i8_tc_m64".to_string(),
        subgroup_size: 32,
        vgpr_count: Some(139),
        occupancy_pct: Some(25.0),
        local_spill_bytes: Some(0),
        shared_mem_bytes: Some(8192),
        ..Default::default()
    }];
    let mut gp = GpuDetailedProfile {
        device_name: "NVIDIA GeForce RTX 2070 SUPER".to_string(),
        num_layers: 36,
        seq_len: 512,
        total_gpu_pass_us: 105_000.0,
        total_gpu_pass_ms: 105.0,
        total_layer_compute_us: 104_000.0,
        boundary: GpuBoundaryMetrics {
            h2d_upload_us: 100.0,
            pool_norm_l2_us: 500.0,
            d2h_readback_us: 400.0,
            host_dma_total_us: 12_500.0,
            nvme_wait_total_us: 45_000.0,
        },
        isa_stats: prod_stats,
        shader_clock_breakdown: Some(GpuClockBreakdown::from_raw_families(&[
            ("gemm_i8_tc", [30, 32, 10, 20, 8]),
            ("gemv_dp4a_v4", [40, 10, 25, 15, 10]),
            ("rmsnorm_quant_i8", [20, 30, 25, 15, 10]),
        ])),
        roofline: Some(rf75),
        graph_vs_ungraphed: Some(GpuGraphPassDelta {
            seq_len: 32,
            graphed_pass_ms: 1.95,
            ungraphed_profiled_pass_ms: 3.35,
            ungraphed_vs_graphed_delta_ms: 1.40,
            ungraphed_vs_graphed_overhead_pct: 71.79,
            ..Default::default()
        }),
        nvml_telemetry: Some(NvmlTelemetrySnapshot {
            sm_clock_mhz: Some(1770),
            mem_clock_mhz: Some(7000),
            power_mw: Some(148_500),
            throttle_reasons: Some(0),
            throttle_labels: vec!["None".to_string()],
        }),
        allocated_vram_mib: 3642.2,
        resident_layers_vram_mib: 3420.0,
        scratch_vram_mib: 222.2,
        peak_vram_mib: 4100.0,
        total_vram_mib: 8192.0,
        ..Default::default()
    };
    gp.merge_clk_isa_stats(clk_stats);
    assert_eq!(gp.isa_stats[0].clk_vgpr_count, Some(139));
    assert_eq!(gp.isa_stats[0].clk_occupancy_pct, Some(25.0));
    assert_eq!(gp.clk_isa_stats.len(), 1);

    let json = serde_json::to_string(&gp).unwrap();
    let roundtrip: GpuDetailedProfile = serde_json::from_str(&json).unwrap();
    assert_eq!(roundtrip.isa_stats[0].clk_vgpr_count, Some(139));
    assert_eq!(roundtrip.boundary.nvme_wait_total_us, 45_000.0);

    let ascii = roundtrip.format_ascii();
    let md = roundtrip.format_markdown("Harrier CUDA");
    assert!(ascii.contains("gemm_i8_tc_m64: prod(124R/50.0%) -> _clk(139R/25.0%)"));
    assert!(ascii.contains("139R/25%"));
    assert!(ascii.contains("NVMe Wait = 45.00 ms"));
    assert!(ascii.contains("PCIe H2D DMA = 12.50 ms"));
    assert!(ascii.contains("cuGraphLaunch=1.950 ms"));
    assert!(ascii.contains("Peak INT8=145.00 TOPS"));
    assert!(ascii.contains("GDDR6 BW=448.0 GB/s"));
    assert!(ascii.contains("Mem Clock=7000 MHz | Power=148.50 W | Throttle=None"));
    assert!(md.contains("`_clk` Regs/Occ"));
    assert!(md.contains("139R / 25.0%"));
    assert!(md.contains("Graph vs Ungraphed Delta (`32t`)"));

    // Matching prod vs _clk regs/occ must emit concise 0-delta summary instead of dumping all kernels
    let mut gp_same = roundtrip;
    gp_same.isa_stats[0].clk_vgpr_count = gp_same.isa_stats[0].vgpr_count;
    gp_same.isa_stats[0].clk_occupancy_pct = gp_same.isa_stats[0].occupancy_pct;
    let ascii_same = gp_same.format_ascii();
    assert!(ascii_same.contains("all 1 _clk kernels match prod regs/occupancy (0 deltas)"));
}

#[test]
fn test_layer_bench_gpu_vram_scoring_rejects_slow_balanced_sweet_spot() {
    use geru_rt::layer_bench::{
        build_profile_recommendations, describe_residency_mode, finalize_memory_bench_analysis,
        MemoryBenchEntry,
    };

    let mut entries = vec![
        MemoryBenchEntry {
            flag_name: "--max-vram-mb".to_string(),
            budget_mb: Some(1850),
            budget_label: "1850 MiB".to_string(),
            mode_label: describe_residency_mode(false, 14, 2, 36, true, 22, 0),
            is_full_resident: false,
            solved_pinned_layers: 14,
            solved_stream_slots: 2,
            mean_ms: 704.83,
            std_ms: 5.0,
            min_ms: 699.0,
            max_ms: 710.0,
            tok_per_s: 726.4,
            peak_ram_mib: 515.0, // Host RAM artificially higher than resident GPU!
            self_peak_ram_mib: 515.0,
            peak_vram_mib: 3100.0,
            allocated_vram_mib: 1850.0,
            mem_vs_full_mib: None,
            mem_pct_of_full: None,
            overhead_vs_full_pct: None,
            est_resident_mib: 1800.0,
            skipped_reason: None,
        },
        MemoryBenchEntry {
            flag_name: "--max-vram-mb".to_string(),
            budget_mb: None,
            budget_label: "auto".to_string(),
            mode_label: describe_residency_mode(true, 36, 0, 36, true, 0, 0),
            is_full_resident: true,
            solved_pinned_layers: 36,
            solved_stream_slots: 0,
            mean_ms: 104.78,
            std_ms: 0.4,
            min_ms: 104.2,
            max_ms: 105.3,
            tok_per_s: 4886.4,
            peak_ram_mib: 221.0,
            self_peak_ram_mib: 221.0,
            peak_vram_mib: 4500.0,
            allocated_vram_mib: 3642.2,
            mem_vs_full_mib: None,
            mem_pct_of_full: None,
            overhead_vs_full_pct: None,
            est_resident_mib: 3600.0,
            skipped_reason: None,
        },
    ];
    finalize_memory_bench_analysis(&mut entries);
    let profiles = build_profile_recommendations(&entries, 2);
    let min_vram = profiles
        .iter()
        .find(|p| p.profile == "Minimum VRAM Floor")
        .expect("GPU run must emit Minimum VRAM Floor recommendation");
    assert_eq!(min_vram.budget_mb, Some(1850));
    assert!(
        min_vram.mem_saved_vs_full_mib.unwrap() > 1700.0,
        "GPU Minimum VRAM Floor should report Alloc VRAM saved vs full, got {:?}",
        min_vram.mem_saved_vs_full_mib
    );
    assert!(
        !profiles
            .iter()
            .any(|p| p.profile.contains("Balanced Sweet-Spot") && p.budget_mb == Some(1850)),
        "+572% streaming latency must never be labeled Balanced Sweet-Spot: {:?}",
        profiles
    );
}

#[test]
fn test_profiler_python_script_escaping() {
    use geru_rt::profiler::generate_python_script;

    let dir = std::env::temp_dir().join(format!("geru_prof_esc_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let evil_name = r#"<script>alert("xss")</script>"; import os; os.system('id')"#;
    let py_path = dir.join("plot.py");
    generate_python_script(&py_path, "geru.csv", "base.csv", evil_name).unwrap();
    let py = std::fs::read_to_string(&py_path).unwrap();
    assert!(py.contains(r#"\\\"xss\\\""#) || py.contains(r#"\"xss\""#));
    assert!(!py.contains("model_title = \"<script>alert(\"xss\")\""));

    let _ = std::fs::remove_dir_all(&dir);
}
