use std::fs::OpenOptions;
use std::io::Write;
use geru_rt::budget::{budget_mb_for_target_cpu_layers, plan_cpu_layer_residency};
use geru_rt::engine::{DevicePreference, EngineConfig, GeruEngine};
use geru_rt::error::GeruError;
use geru_rt::gguf::LayerBlock;
use geru_rt::memory::MemoryMappedModel;
use geru_rt::types::{GgmlType, TensorDesc};

#[test]
fn test_memory_mapped_model_and_layer_guard() {
    let temp_dir = std::env::temp_dir();
    let test_file_path = temp_dir.join("geru_test_mmap.bin");

    // Write a test pattern into file (64 KB)
    let total_file_size = 64 * 1024;
    {
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&test_file_path)
            .expect("Failed to create temp file");
        let pattern: Vec<u8> = (0..total_file_size).map(|i| (i % 256) as u8).collect();
        file.write_all(&pattern).expect("Failed to write test pattern");
        file.flush().expect("Failed to flush test file");
    }

    let file = OpenOptions::new()
        .read(true)
        .open(&test_file_path)
        .expect("Failed to open temp file for reading");

    let mut model = MemoryMappedModel::from_file(&file).expect("Failed to memory-map file");
    assert_eq!(model.file_size, total_file_size as u64);

    // 1. Test global tensor slicing
    let valid_global_tensor = TensorDesc {
        name: "token_embd.weight".to_string(),
        dims: vec![16, 16],
        n_dims: 2,
        ggml_type: GgmlType::F32,
        rel_offset: 0,
        abs_file_offset: 1024,
        byte_len: 16 * 16 * 4, // 1024 bytes
    };
    let global_slice = model.global_tensor_slice(&valid_global_tensor).unwrap();
    assert_eq!(global_slice.len(), 1024);
    assert_eq!(global_slice[0], (1024 % 256) as u8);

    // Global tensor out of bounds
    let oob_global_tensor = TensorDesc {
        name: "oob.weight".to_string(),
        dims: vec![1024, 1024],
        n_dims: 2,
        ggml_type: GgmlType::F32,
        rel_offset: 0,
        abs_file_offset: 60 * 1024,
        byte_len: 1024 * 1024 * 4,
    };
    assert!(matches!(
        model.global_tensor_slice(&oob_global_tensor),
        Err(GeruError::InvalidTensorBounds { .. })
    ));

    // 2. Test LayerWeightGuard under StrictOutOfCore
    let layer_0 = LayerBlock {
        layer_idx: 0,
        min_file_offset: 4096,
        max_file_offset: 12288,
        total_bytes: 8192,
        tensor_names: vec!["blk.0.attn_q.weight".to_string()],
        attn_norm: None,
        attn_q: Some(TensorDesc {
            name: "blk.0.attn_q.weight".to_string(),
            dims: vec![16, 32],
            n_dims: 2,
            ggml_type: GgmlType::F32,
            rel_offset: 0,
            abs_file_offset: 4096,
            byte_len: 2048,
        }),
        attn_q_bias: None,
        attn_k: None,
        attn_k_bias: None,
        attn_v: None,
        attn_v_bias: None,
        attn_q_norm: None,
        attn_k_norm: None,
        attn_output: None,
        ffn_norm: None,
        ffn_gate: None,
        ffn_up: None,
        ffn_down: None,
        ffn_glu_tanh: false,
        attn_post_norm: None,
        ffn_post_norm: None,
        ..Default::default()
    };

    let layer_1 = LayerBlock {
        layer_idx: 1,
        min_file_offset: 12288,
        max_file_offset: 20480,
        total_bytes: 8192,
        tensor_names: vec![],
        ..Default::default()
    };

    {
        model.set_layers(1);
        let guard_strict = model
            .acquire_layer_guard(&layer_0, Some(&layer_1))
            .expect("Failed to acquire layer guard under bounded streaming");

        assert_eq!(guard_strict.len(), 8192);
        assert!(!guard_strict.is_pinned());

        // Extract sub-slice
        let q_tensor = layer_0.attn_q.as_ref().unwrap();
        let q_slice = guard_strict.tensor_slice(q_tensor).unwrap();
        assert_eq!(q_slice.len(), 2048);
        assert_eq!(q_slice[0], (4096 % 256) as u8);

        // Guard drops here and executes evict_range without error
    }

    // 3. Test LayerWeightGuard under full residency (layers == 0)
    {
        model.set_layers(0);
        let guard_elastic = model
            .acquire_layer_guard(&layer_0, None)
            .expect("Failed to acquire layer guard under full residency");
        assert!(guard_elastic.is_pinned());
    }

    // 4. Test LayerWeightGuard via CpuResidencyPlan (tight cap -> unpinned vs generous cap -> pinned)
    {
        let layer_bytes = vec![1024 * 1024u64; 8];
        let fixed = 1024 * 1024u64;
        let plan_bounded = plan_cpu_layer_residency(Some(4), &layer_bytes, fixed, 2, 16 * 1024 * 1024 * 1024)
            .expect("bounded plan");
        assert!(!plan_bounded.is_full_resident);
        model.apply_cpu_residency_plan(&plan_bounded, &[], 1);
        let guard_bounded = model.acquire_layer_guard(&layer_0, None).unwrap();
        assert!(!guard_bounded.is_pinned());
        drop(guard_bounded);

        let plan_full = plan_cpu_layer_residency(Some(16), &layer_bytes, fixed, 2, 16 * 1024 * 1024 * 1024)
            .expect("full plan");
        assert!(plan_full.is_full_resident);
        model.apply_cpu_residency_plan(&plan_full, &[], 1);
        let guard_full = model.acquire_layer_guard(&layer_0, None).unwrap();
        assert!(guard_full.is_pinned());
    }

    // Clean up temp file
    let _ = std::fs::remove_file(&test_file_path);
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
fn test_streaming_layers_bit_identical_to_all() {
    let temp_dir = std::env::temp_dir();
    let model_path = temp_dir.join("geru_test_stream_layers_equiv.gguf");
    let geru_path = temp_dir.join("geru_test_stream_layers_equiv.geru");

    let _ = std::fs::remove_file(&model_path);
    let _ = std::fs::remove_file(&geru_path);

    // Use Qwen2_5_0_5B (6 layers, ~18-24 MiB/layer) so integer-MiB max_ram_mb cleanly isolates
    // 1, 2, and 4 resident layers from full 6-layer residency.
    geru_rt::generator::generate_canonical_gguf_v3(
        &model_path,
        geru_rt::generator::ModelArchPreset::Qwen2_5_0_5B,
        Some(6),
        Some(256),
    )
    .expect("Failed to generate canonical Qwen2_5_0_5B 6L GGUF");

    let batch = [
        "Streaming equivalence verification prompt alpha across rolling layer slots",
        "Second sequence testing cross-pass wraparound and prefix-pinned layer retention",
        "Third prompt ensuring zero numerical drift across full resident and bounded max_ram_mb",
    ];

    let cfg_all = EngineConfig {
        device: DevicePreference::Cpu,
        max_ram_mb: None,
        ..Default::default()
    };
    let mut engine_all = GeruEngine::open(&model_path, cfg_all)
        .expect("Failed to open max_ram_mb=None engine");
    let plan_all = engine_all.cpu_residency_plan().expect("cpu residency plan").clone();
    assert!(plan_all.is_full_resident);
    let layer_bytes = compute_cpu_layer_bytes(&engine_all);
    let (baseline, _) = engine_all
        .embed_batch(&batch)
        .expect("max_ram_mb=None embed_batch failed");

    let mut caps = Vec::new();
    for &target_layers in &[1usize, 2, 4] {
        let cap_mb = budget_mb_for_target_cpu_layers(
            &layer_bytes,
            plan_all.fixed_overhead_bytes,
            target_layers,
            2,
        );
        caps.push((target_layers, cap_mb));
        let cfg_l = EngineConfig {
            device: DevicePreference::Cpu,
            max_ram_mb: Some(cap_mb),
            stream_slots: Some(2),
            ..Default::default()
        };
        let mut engine_l = GeruEngine::open(&model_path, cfg_l).unwrap_or_else(|e| {
            panic!(
                "Failed to open target_layers={} (max_ram_mb={}) engine: {:?}",
                target_layers, cap_mb, e
            )
        });
        let plan_l = engine_l.cpu_residency_plan().expect("cpu residency plan");
        assert!(!plan_l.is_full_resident, "target_layers={target_layers} must stream");
        assert_eq!(plan_l.resident_layer_cap, target_layers);

        // Run two consecutive passes per layer cap to exercise cross-pass slot wraparound.
        for pass in 0..2 {
            let (out, _) = engine_l.embed_batch(&batch).unwrap_or_else(|e| {
                panic!(
                    "target_layers={} pass {} embed_batch failed: {:?}",
                    target_layers, pass, e
                )
            });
            assert_eq!(out.len(), baseline.len());
            for (idx, (got, want)) in out.iter().zip(baseline.iter()).enumerate() {
                assert_eq!(
                    got.fp32.len(),
                    want.fp32.len(),
                    "target_layers={} pass {} seq {} dim mismatch",
                    target_layers,
                    pass,
                    idx
                );
                for (d, (&g, &r)) in got.fp32.iter().zip(want.fp32.iter()).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        r.to_bits(),
                        "Bitwise mismatch at target_layers={} pass {} seq {} dim {}: got {} ({:#010x}) vs resident {} ({:#010x})",
                        target_layers,
                        pass,
                        idx,
                        d,
                        g,
                        g.to_bits(),
                        r,
                        r.to_bits()
                    );
                }
            }
        }
    }

    // Also verify dynamic `set_max_ram_mb` transitions on a live engine instance:
    // all -> 2 -> 1 -> 4 -> all.
    for cap_opt in [Some(caps[1].1), Some(caps[0].1), Some(caps[2].1), None] {
        engine_all
            .set_max_ram_mb(cap_opt)
            .unwrap_or_else(|e| panic!("set_max_ram_mb({:?}) failed: {:?}", cap_opt, e));
        let (out, _) = engine_all
            .embed_batch(&batch)
            .unwrap_or_else(|e| panic!("Dynamic max_ram_mb={:?} embed_batch failed: {:?}", cap_opt, e));
        for (idx, (got, want)) in out.iter().zip(baseline.iter()).enumerate() {
            for (d, (&g, &r)) in got.fp32.iter().zip(want.fp32.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    r.to_bits(),
                    "Dynamic set_max_ram_mb({:?}) mismatch at seq {} dim {}",
                    cap_opt,
                    idx,
                    d
                );
            }
        }
    }
    drop(engine_all);

    let _ = std::fs::remove_file(&model_path);
    let _ = std::fs::remove_file(&geru_path);
}

#[test]
fn test_ring_buffer_flexible_stream_slots_2_3_4_bit_identical() {
    let temp_dir = std::env::temp_dir();
    let model_path = temp_dir.join("geru_test_stream_slots_equiv.gguf");
    let geru_path = temp_dir.join("geru_test_stream_slots_equiv.geru");

    let _ = std::fs::remove_file(&model_path);
    let _ = std::fs::remove_file(&geru_path);

    geru_rt::generator::generate_canonical_gguf_v3(
        &model_path,
        geru_rt::generator::ModelArchPreset::Qwen2_5_0_5B,
        Some(8),
        Some(256),
    )
    .expect("Failed to generate canonical Qwen2_5_0_5B 8L GGUF");

    let batch = [
        "Ring-buffer flexible slot parity verification alpha",
        "Testing 2, 3, 4, and 8 prefetch slots across bounded resident targets",
    ];

    let mut engine_all = GeruEngine::open(
        &model_path,
        EngineConfig {
            device: DevicePreference::Cpu,
            max_ram_mb: None,
            ..Default::default()
        },
    )
    .expect("Failed to open baseline engine");
    let plan_all = engine_all.cpu_residency_plan().expect("cpu plan").clone();
    assert!(plan_all.is_full_resident);
    let layer_bytes = compute_cpu_layer_bytes(&engine_all);
    let (baseline, _) = engine_all
        .embed_batch(&batch)
        .expect("baseline embed_batch failed");

    for &slots in &[2usize, 3, 4, 8] {
        for &target_layers in &[2usize, 3, 4, 6] {
            let cap_mb = budget_mb_for_target_cpu_layers(
                &layer_bytes,
                plan_all.fixed_overhead_bytes,
                target_layers,
                slots,
            );
            let cfg = EngineConfig {
                device: DevicePreference::Cpu,
                max_ram_mb: Some(cap_mb),
                stream_slots: Some(slots),
                ..Default::default()
            };
            let mut engine = GeruEngine::open(&model_path, cfg).unwrap_or_else(|e| {
                panic!(
                    "Failed to open target_layers={} (cap={} MiB) stream_slots={}: {:?}",
                    target_layers, cap_mb, slots, e
                )
            });
            assert!(!engine.cpu_residency_plan().unwrap().is_full_resident);
            for pass in 0..2 {
                let (out, _) = engine.embed_batch(&batch).unwrap_or_else(|e| {
                    panic!(
                        "embed_batch failed (slots={}, target_layers={}, pass={}): {:?}",
                        slots, target_layers, pass, e
                    )
                });
                for (idx, (got, want)) in out.iter().zip(baseline.iter()).enumerate() {
                    for (d, (&g, &r)) in got.fp32.iter().zip(want.fp32.iter()).enumerate() {
                        assert_eq!(
                            g.to_bits(),
                            r.to_bits(),
                            "Bitwise mismatch for slots={} target_layers={} pass={} seq={} dim={}",
                            slots,
                            target_layers,
                            pass,
                            idx,
                            d
                        );
                    }
                }
            }

            engine_all.set_stream_slots(slots);
            engine_all.set_max_ram_mb(Some(cap_mb)).unwrap_or_else(|e| {
                panic!(
                    "Dynamic set_stream_slots({}) + set_max_ram_mb({}) failed: {:?}",
                    slots, cap_mb, e
                )
            });
            let (dyn_out, _) = engine_all.embed_batch(&batch).unwrap_or_else(|e| {
                panic!(
                    "Dynamic embed_batch failed (slots={}, target_layers={}): {:?}",
                    slots, target_layers, e
                )
            });
            for (idx, (got, want)) in dyn_out.iter().zip(baseline.iter()).enumerate() {
                for (d, (&g, &r)) in got.fp32.iter().zip(want.fp32.iter()).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        r.to_bits(),
                        "Dynamic mismatch for slots={} target_layers={} seq={} dim={}",
                        slots,
                        target_layers,
                        idx,
                        d
                    );
                }
            }
        }
    }

    drop(engine_all);
    let _ = std::fs::remove_file(&model_path);
    let _ = std::fs::remove_file(&geru_path);
}
