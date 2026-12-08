// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Unified Byte-Ceiling Memory Budget (`--max-ram-mb` & `--max-vram-mb`) Integration Tests.
//!
//! Covers:
//! 1. Whole-layer floor math (`2.5` -> 2 slots async, `1.5` -> 1 slot sync + warning, `< 1.0` -> `Err(InvalidConfig)` with MiB breakdown).
//! 2. Explicit `--device cpu --max-vram-mb 1000` rejected with `Err(GeruError::InvalidConfig)`.
//! 3. `--max-vram-mb 0` and `--max-ram-mb 0` rejected with `Err(GeruError::InvalidConfig)`.
//! 4. CPU scratchpad growth beyond `--max-ram-mb` rejected cleanly BEFORE allocation.
//! 5. `--device auto` with impossible `--max-vram-mb` / `--max-ram-mb` fails loudly (`Err(InvalidConfig)`) instead of falling back to CPU.
//! 6. Inverse budget helpers (`budget_mb_for_target_cpu_layers`, `budget_mb_for_target_gpu_layers`) round-trip accurately.
//! 7. Live CPU `Qwen2_5_0_5B` 4L streaming vs full-resident exact parity (`cos >= 0.999999`) via `max_ram_mb` and `set_max_ram_mb`.
//! 8. Live GPU `max_ram_mb` fixed host floor violation (`Some(5)`) fails loudly even when VRAM fits all layers.

use std::path::{Path, PathBuf};

use geru_rt::budget::{
    budget_mb_for_target_cpu_layers, budget_mb_for_target_gpu_layers, plan_cpu_layer_residency,
};
use geru_rt::embedding::cosine_similarity_f32;
use geru_rt::engine::{DevicePreference, EngineConfig, GeruEngine};
use geru_rt::error::GeruError;
use geru_rt::generator::{generate_canonical_gguf_v3_with_context_length, ModelArchPreset};
use geru_rt::gpu::VulkanContext;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;

fn temp_model_path(tag: &str) -> PathBuf {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "geru_mem_budget_{}_{}_{}.gguf",
        std::process::id(),
        tag,
        n
    ))
}

fn gpu_is_available() -> bool {
    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan {
        VulkanContext::global().is_ok()
    } else {
        geru_rt::gpu::cuda_backend::CudaContext::global().is_ok() || VulkanContext::global().is_ok()
    }
}

fn compute_cpu_layer_bytes(engine: &GeruEngine) -> Vec<u64> {
    engine
        .model
        .layers
        .iter()
        .map(|l| {
            engine
                .requant_cache
                .as_deref()
                .and_then(|c| c.layer_payload_span(l).map(|(_, _, len)| len as u64))
                .unwrap_or(l.total_bytes as u64)
        })
        .collect()
}

#[test]
fn test_cpu_floor_math_sync_warning_and_below_minimum_breakdown() {
    let layers = vec![100 * MIB; 8];
    let fixed = 200 * MIB;

    // 2.5 layers (200 + 250 = 450 MiB) -> strictly 2 whole async slots, 0 pinned, no sync warning.
    let p_25 = plan_cpu_layer_residency(Some(450), &layers, fixed, 2, 16 * GIB)
        .expect("2.5 layers must fit 2 async slots");
    assert!(!p_25.is_full_resident);
    assert_eq!(p_25.pinned_layers, 0);
    assert_eq!(p_25.stream_slots, 2);
    assert_eq!(p_25.resident_layer_cap, 2);
    assert!(!p_25.sync_single_slot_warning);

    // 1.5 layers (200 + 150 = 350 MiB) -> strictly 1 sync slot with warning.
    let p_15 = plan_cpu_layer_residency(Some(350), &layers, fixed, 2, 16 * GIB)
        .expect("1.5 layers must fit 1 sync slot");
    assert!(!p_15.is_full_resident);
    assert_eq!(p_15.pinned_layers, 0);
    assert_eq!(p_15.stream_slots, 1);
    assert_eq!(p_15.resident_layer_cap, 1);
    assert!(p_15.sync_single_slot_warning);

    // < 1.0 layers (200 + 99 = 299 MiB) -> Err with MiB breakdown.
    let err = plan_cpu_layer_residency(Some(299), &layers, fixed, 2, 16 * GIB)
        .expect_err("< 1.0 layer must be rejected");
    assert!(err.contains("Minimum viable"), "missing Minimum viable: {err}");
    assert!(err.contains("300.0 MiB"), "missing 300.0 MiB breakdown: {err}");
    assert!(err.contains("200.0 MiB"), "missing fixed MiB breakdown: {err}");
    assert!(err.contains("100.0 MiB"), "missing layer MiB breakdown: {err}");

    // Also verify GeruEngine::open rejects an impossible CPU max_ram_mb with InvalidConfig + breakdown.
    let model_path = temp_model_path("cpu_floor_open");
    generate_canonical_gguf_v3_with_context_length(
        &model_path,
        ModelArchPreset::MiniTest,
        Some(2),
        None,
        Some(128),
    )
    .expect("generate MiniTest");
    let res = GeruEngine::open(
        &model_path,
        EngineConfig {
            device: DevicePreference::Cpu,
            max_ram_mb: Some(1),
            num_threads: 2,
            ..Default::default()
        },
    );
    match res {
        Err(GeruError::InvalidConfig(msg)) => {
            assert!(
                msg.contains("Minimum viable") && msg.contains("MiB"),
                "unexpected InvalidConfig message: {msg}"
            );
        }
        Ok(_) => panic!("max_ram_mb=1 must fail on CPU"),
        Err(other) => panic!("expected InvalidConfig, got {other:?}"),
    }
    let _ = std::fs::remove_file(&model_path);
}

#[test]
fn test_cpu_device_rejects_max_vram_mb_and_zero_budgets() {
    let model_path = temp_model_path("flag_validation");
    generate_canonical_gguf_v3_with_context_length(
        &model_path,
        ModelArchPreset::MiniTest,
        Some(2),
        None,
        Some(128),
    )
    .expect("generate MiniTest");

    // 1. Explicit --device cpu --max-vram-mb 1000 -> Err(InvalidConfig)
    let cfg_cpu_vram = EngineConfig {
        device: DevicePreference::Cpu,
        max_vram_mb: Some(1000),
        num_threads: 2,
        ..Default::default()
    };
    assert!(matches!(
        cfg_cpu_vram.validate_flags(),
        Err(GeruError::InvalidConfig(_))
    ));
    let res_cpu_vram = GeruEngine::open(&model_path, cfg_cpu_vram);
    assert!(
        matches!(res_cpu_vram, Err(GeruError::InvalidConfig(_))),
        "expected InvalidConfig for --device cpu --max-vram-mb 1000"
    );

    // 2. --max-vram-mb 0 -> Err(InvalidConfig)
    let cfg_zero_vram = EngineConfig {
        device: DevicePreference::Auto,
        max_vram_mb: Some(0),
        num_threads: 2,
        ..Default::default()
    };
    assert!(matches!(
        cfg_zero_vram.validate_flags(),
        Err(GeruError::InvalidConfig(_))
    ));
    assert!(matches!(
        GeruEngine::open(&model_path, cfg_zero_vram),
        Err(GeruError::InvalidConfig(_))
    ));

    // 3. --max-ram-mb 0 -> Err(InvalidConfig)
    let cfg_zero_ram = EngineConfig {
        device: DevicePreference::Cpu,
        max_ram_mb: Some(0),
        num_threads: 2,
        ..Default::default()
    };
    assert!(matches!(
        cfg_zero_ram.validate_flags(),
        Err(GeruError::InvalidConfig(_))
    ));
    assert!(matches!(
        GeruEngine::open(&model_path, cfg_zero_ram),
        Err(GeruError::InvalidConfig(_))
    ));

    let _ = std::fs::remove_file(&model_path);
}

#[test]
fn test_cpu_scratchpad_growth_beyond_max_ram_mb_rejected_before_allocation() {
    let model_path = temp_model_path("scratchpad_growth");
    generate_canonical_gguf_v3_with_context_length(
        &model_path,
        ModelArchPreset::Qwen2_5_0_5B,
        Some(4),
        Some(128),
        Some(4096),
    )
    .expect("generate Qwen2_5_0_5B 4L ctx=4096");

    // Probe full open to read layer sizes and fixed overhead at seq=128.
    let probe = GeruEngine::open(
        &model_path,
        EngineConfig {
            device: DevicePreference::Cpu,
            num_threads: 4,
            ..Default::default()
        },
    )
    .expect("open probe");
    let plan_probe = probe.cpu_residency_plan().expect("cpu plan").clone();
    let layer_bytes = compute_cpu_layer_bytes(&probe);
    drop(probe);

    // Pick cap for 2 layers (+1 MiB slack so initial 128t scratchpad fits comfortably,
    // while expanding scratchpad to 2048 tokens exceeds cap_mb).
    let cap_2_mb = budget_mb_for_target_cpu_layers(&layer_bytes, plan_probe.fixed_overhead_bytes, 2, 2);
    let tight_cap_mb = cap_2_mb + 1;

    let mut eng = GeruEngine::open(
        &model_path,
        EngineConfig {
            device: DevicePreference::Cpu,
            max_ram_mb: Some(tight_cap_mb),
            stream_slots: Some(2),
            num_threads: 4,
            ..Default::default()
        },
    )
    .expect("open tight CPU budget");

    // Short prompt (32 tokens) succeeds and initializes scratchpad at max_seq_len = 32.
    let short_toks = vec![10u32; 32];
    let (emb_ok, _) = eng
        .embed_tokens(&short_toks, false)
        .expect("short sequence within budget must succeed");
    assert!(!emb_ok.fp32.is_empty());
    assert_eq!(eng.scratchpad.max_seq_len, 32);

    // Oversized sequence (4096 tokens, within context_length=4096) would expand KV scratchpad beyond tight_cap_mb.
    // Must fail cleanly with InvalidConfig BEFORE reallocating `eng.scratchpad`.
    let long_toks = vec![10u32; 4096];
    let err = eng
        .embed_tokens(&long_toks, false)
        .expect_err("2048-token scratchpad expansion must be rejected cleanly");
    assert!(
        matches!(err, GeruError::InvalidConfig(ref m) if m.contains("KV scratchpad") && m.contains("--max-ram-mb")),
        "expected InvalidConfig mentioning KV scratchpad & --max-ram-mb, got {err:?}"
    );
    assert_eq!(
        eng.scratchpad.max_seq_len, 32,
        "scratchpad must NOT be reallocated when projected peak exceeds --max-ram-mb"
    );

    drop(eng);
    let _ = std::fs::remove_file(&model_path);
}

#[test]
fn test_auto_device_impossible_budgets_fail_loudly_without_cpu_fallback() {
    let model_path = temp_model_path("auto_impossible");
    generate_canonical_gguf_v3_with_context_length(
        &model_path,
        ModelArchPreset::MiniTest,
        Some(2),
        None,
        Some(128),
    )
    .expect("generate MiniTest");

    // Impossible max_ram_mb=1 under DevicePreference::Auto must always fail with InvalidConfig.
    let res_ram = GeruEngine::open(
        &model_path,
        EngineConfig {
            device: DevicePreference::Auto,
            max_ram_mb: Some(1),
            num_threads: 2,
            ..Default::default()
        },
    );
    assert!(
        matches!(res_ram, Err(GeruError::InvalidConfig(_))),
        "Auto + impossible max_ram_mb=1 must return Err(InvalidConfig)"
    );

    // When a GPU is present, Auto + impossible max_vram_mb=1 must fail loudly instead of falling back to CPU.
    if gpu_is_available() {
        let res_vram = GeruEngine::open(
            &model_path,
            EngineConfig {
                device: DevicePreference::Auto,
                max_vram_mb: Some(1),
                num_threads: 2,
                ..Default::default()
            },
        );
        assert!(
            matches!(res_vram, Err(GeruError::InvalidConfig(_))),
            "Auto + impossible max_vram_mb=1 on GPU host must fail with InvalidConfig instead of CPU fallback"
        );
    }

    let _ = std::fs::remove_file(&model_path);
}

#[test]
fn test_inverse_budget_helpers_roundtrip_cpu_and_gpu() {
    // 1. CPU inverse helper round-trip across uniform & uneven layer sizes and slot counts.
    let uniform_layers = vec![96 * MIB; 24];
    let fixed_cpu = 128 * MIB;
    for slots in [2usize, 3, 4] {
        for target in [1usize, 2, 3, 8, 12] {
            if target > 1 && target < slots {
                continue;
            }
            let mb = budget_mb_for_target_cpu_layers(&uniform_layers, fixed_cpu, target, slots);
            let plan = plan_cpu_layer_residency(Some(mb), &uniform_layers, fixed_cpu, slots, 64 * GIB)
                .expect("round-trip cpu plan");
            assert!(!plan.is_full_resident);
            assert_eq!(plan.resident_layer_cap, target);
            if target == 1 {
                assert_eq!(plan.stream_slots, 1);
                assert_eq!(plan.pinned_layers, 0);
            } else {
                assert_eq!(plan.stream_slots, slots);
                assert_eq!(plan.pinned_layers, target - slots);
            }
        }
    }
    let mb_all = budget_mb_for_target_cpu_layers(&uniform_layers, fixed_cpu, 24, 2);
    let plan_all = plan_cpu_layer_residency(Some(mb_all), &uniform_layers, fixed_cpu, 2, 64 * GIB)
        .expect("full fit cpu plan");
    assert!(plan_all.is_full_resident);

    // Uneven layer sizes
    let uneven = vec![16 * MIB, 32 * MIB, 128 * MIB, 24 * MIB, 64 * MIB, 16 * MIB];
    let mb_uneven_3 = budget_mb_for_target_cpu_layers(&uneven, 64 * MIB, 3, 2);
    let plan_uneven_3 =
        plan_cpu_layer_residency(Some(mb_uneven_3), &uneven, 64 * MIB, 2, 64 * GIB).unwrap();
    assert!(!plan_uneven_3.is_full_resident);
    assert_eq!(plan_uneven_3.resident_layer_cap, 3);
    assert_eq!(plan_uneven_3.pinned_layers, 1);
    assert_eq!(plan_uneven_3.stream_slots, 2);

    // 2. GPU inverse helper monotonicity + live GPU round-trip when GPU is available.
    let gpu_layers = vec![24 * MIB; 8];
    let non_layer = 200 * MIB;
    for interleaved in [false, true] {
        let mb1 = budget_mb_for_target_gpu_layers(&gpu_layers, non_layer, 1, 2, interleaved);
        let mb2 = budget_mb_for_target_gpu_layers(&gpu_layers, non_layer, 2, 2, interleaved);
        let mb4 = budget_mb_for_target_gpu_layers(&gpu_layers, non_layer, 4, 2, interleaved);
        let mb8 = budget_mb_for_target_gpu_layers(&gpu_layers, non_layer, 8, 2, interleaved);
        assert!(mb1 * MIB > non_layer);
        assert!(mb1 < mb2 && mb2 < mb4 && mb4 < mb8);
    }

    if gpu_is_available() {
        let model_path = temp_model_path("gpu_roundtrip");
        generate_canonical_gguf_v3_with_context_length(
            &model_path,
            ModelArchPreset::Qwen2_5_0_5B,
            Some(4),
            Some(256),
            Some(256),
        )
        .expect("generate Qwen2_5_0_5B 4L");

        let mut probe = GeruEngine::open(
            &model_path,
            EngineConfig {
                device: DevicePreference::Gpu,
                num_threads: 4,
                ..Default::default()
            },
        )
        .expect("open GPU probe");
        let st_probe = probe.gpu_memory_stats().expect("gpu stats");
        assert!(st_probe.is_resident);
        let aligned = probe.gpu.as_ref().unwrap().layer_aligned_bytes();
        let interleaved = probe.gpu.as_ref().unwrap().allow_interleaved();
        drop(probe);

        let cap_2_mb =
            budget_mb_for_target_gpu_layers(&aligned, st_probe.non_layer_vram_bytes, 2, 2, interleaved);
        let mut gpu_2 = GeruEngine::open(
            &model_path,
            EngineConfig {
                device: DevicePreference::Gpu,
                max_vram_mb: Some(cap_2_mb),
                stream_slots: Some(2),
                num_threads: 4,
                ..Default::default()
            },
        )
        .expect("open GPU target=2");
        let st_2 = gpu_2.gpu_memory_stats().expect("gpu stats target=2");
        assert!(!st_2.is_resident, "target=2 must stream on 4L Qwen2_5_0_5B");
        assert_eq!(st_2.pinned_layer_count, 0);
        assert_eq!(st_2.stream_slot_count, 2);
        drop(gpu_2);

        let cap_4_mb =
            budget_mb_for_target_gpu_layers(&aligned, st_probe.non_layer_vram_bytes, 4, 2, interleaved);
        let mut gpu_4 = GeruEngine::open(
            &model_path,
            EngineConfig {
                device: DevicePreference::Gpu,
                max_vram_mb: Some(cap_4_mb),
                stream_slots: Some(2),
                num_threads: 4,
                ..Default::default()
            },
        )
        .expect("open GPU target=4");
        let st_4 = gpu_4.gpu_memory_stats().expect("gpu stats target=4");
        assert!(st_4.is_resident, "target=4 must fit all 4 layers resident");
        drop(gpu_4);

        let _ = std::fs::remove_file(&model_path);
    }
}

#[test]
fn test_live_cpu_qwen25_4l_streaming_vs_resident_exact_parity() {
    let model_path = temp_model_path("qwen25_4l_cpu_parity");
    generate_canonical_gguf_v3_with_context_length(
        &model_path,
        ModelArchPreset::Qwen2_5_0_5B,
        Some(4),
        Some(256),
        Some(256),
    )
    .expect("generate Qwen2_5_0_5B 4L");

    let prompt = "Unified byte-ceiling memory residency solver parity verification across CPU streaming.";

    let mut eng_all = GeruEngine::open(
        &model_path,
        EngineConfig {
            device: DevicePreference::Cpu,
            max_ram_mb: None,
            num_threads: 4,
            ..Default::default()
        },
    )
    .expect("open CPU full resident");
    let plan_all = eng_all.cpu_residency_plan().expect("cpu plan").clone();
    assert!(plan_all.is_full_resident);
    let layer_bytes = compute_cpu_layer_bytes(&eng_all);
    let (emb_all, _) = eng_all.embed(prompt).expect("embed resident");

    let cap_2_mb =
        budget_mb_for_target_cpu_layers(&layer_bytes, plan_all.fixed_overhead_bytes, 2, 2);
    let mut eng_stream = GeruEngine::open(
        &model_path,
        EngineConfig {
            device: DevicePreference::Cpu,
            max_ram_mb: Some(cap_2_mb),
            stream_slots: Some(2),
            num_threads: 4,
            ..Default::default()
        },
    )
    .expect("open CPU streaming target=2");
    let plan_stream = eng_stream.cpu_residency_plan().expect("streaming cpu plan");
    assert!(!plan_stream.is_full_resident);
    assert_eq!(plan_stream.resident_layer_cap, 2);
    let (emb_stream, _) = eng_stream.embed(prompt).expect("embed streaming");

    let cos = cosine_similarity_f32(&emb_all.fp32, &emb_stream.fp32);
    assert!(
        cos >= 0.999999,
        "CPU streaming vs resident cos={cos:.8} < 0.999999"
    );

    // Dynamic set_max_ram_mb transition on live engine: None -> Some(cap_2_mb) -> None.
    eng_all
        .set_max_ram_mb(Some(cap_2_mb))
        .expect("dynamic set_max_ram_mb(Some)");
    assert!(!eng_all.cpu_residency_plan().unwrap().is_full_resident);
    let (emb_dyn_stream, _) = eng_all.embed(prompt).expect("embed dynamic stream");
    assert!(cosine_similarity_f32(&emb_all.fp32, &emb_dyn_stream.fp32) >= 0.999999);

    eng_all
        .set_max_ram_mb(None)
        .expect("dynamic set_max_ram_mb(None)");
    assert!(eng_all.cpu_residency_plan().unwrap().is_full_resident);
    let (emb_dyn_all, _) = eng_all.embed(prompt).expect("embed dynamic resident");
    assert!(cosine_similarity_f32(&emb_all.fp32, &emb_dyn_all.fp32) >= 0.999999);

    drop(eng_stream);
    drop(eng_all);
    let _ = std::fs::remove_file(&model_path);
}

#[test]
fn test_gpu_max_ram_mb_fixed_host_floor_violation_fails_loudly() {
    if !gpu_is_available() {
        eprintln!("[SKIP] No GPU available for GPU host RAM floor test");
        return;
    }

    let harrier_path = Path::new("benchmarks/models/harrier-oss-v1-0.6b.geru");
    let temp_synth = if !harrier_path.exists() {
        let p = temp_model_path("gpu_host_floor");
        generate_canonical_gguf_v3_with_context_length(
            &p,
            ModelArchPreset::MiniTest,
            Some(2),
            None,
            Some(128),
        )
        .expect("generate MiniTest");
        Some(p)
    } else {
        None
    };
    let model_path = temp_synth.as_deref().unwrap_or(harrier_path);

    // Even with max_vram_mb = None (all layers fit in VRAM), max_ram_mb = Some(5) violates
    // GPU_HOST_BASE_OVERHEAD_BYTES (48 MiB) + staging buffers and MUST fail with InvalidConfig.
    let res = GeruEngine::open(
        model_path,
        EngineConfig {
            device: DevicePreference::Gpu,
            max_vram_mb: None,
            max_ram_mb: Some(5),
            num_threads: 2,
            ..Default::default()
        },
    );
    match res {
        Err(GeruError::InvalidConfig(msg)) => {
            assert!(
                msg.contains("--max-ram-mb") && msg.contains("Host RAM"),
                "unexpected GPU host floor error: {msg}"
            );
        }
        Ok(_) => panic!("GPU max_ram_mb=5 must fail fixed Host RAM floor even when VRAM fits all layers"),
        Err(other) => panic!("expected InvalidConfig, got {other:?}"),
    }

    if let Some(p) = temp_synth {
        let _ = std::fs::remove_file(p);
    }
}
