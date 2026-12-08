// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Unit tests for GPU residency planning, NVML selector resolution, and Vulkan descriptor validation.

    use super::*;

    #[test]
    fn plan_gpu_layer_residency_honors_host_ram_budget_mb() {
        let make_plans = |n: usize, per_layer_mb: u64| -> Vec<LayerPlanGpu> {
            (0..n)
                .map(|i| LayerPlanGpu {
                    layer_idx: i,
                    layers_region_start: (i as u64) * per_layer_mb * 1024 * 1024,
                    byte_len: per_layer_mb * 1024 * 1024,
                    pinned_vram_offset: None,
                    contiguous_from_layers_region: true,
                    q: LayerMatrixSpec::default(),
                    k: LayerMatrixSpec::default(),
                    v: LayerMatrixSpec::default(),
                    o: LayerMatrixSpec::default(),
                    gate: LayerMatrixSpec::default(),
                    up: LayerMatrixSpec::default(),
                    down: LayerMatrixSpec::default(),
                    gate_up_twin: None,
                    needs_f32_ffn_act: true,
                    needs_q8_ffn_act: false,
                })
                .collect()
        };

        // 8 layers * 100 MiB = 800 MiB total; 500 MiB VRAM budget forces overflow.
        let mut p_unbounded = make_plans(8, 100);
        let (r_unbounded, _, _) = plan_gpu_layer_residency(
            Some(500),
            None,
            0,
            8,
            &mut p_unbounded,
            100 * 1024 * 1024,
            2,
            0,
            0,
            4096 * 1024 * 1024,
            8192 * 1024 * 1024,
            Some(32 * 1024 * 1024 * 1024),
            false,
            false,
        )
        .expect("unbounded Tier-2 plan");
        assert!(!r_unbounded.is_resident);
        assert!(r_unbounded.cache_overflow_in_pinned_ram);
        assert!(r_unbounded.pinned_ram_layers > 0);
        assert_eq!(r_unbounded.nvme_stream_layers, 0);

        // With 64 MiB host RAM budget (< 100 MiB layer), overflow must NOT pin host RAM -> Tier-3 NVMe stream!
        let mut p_capped = make_plans(8, 100);
        let (r_capped, _, _) = plan_gpu_layer_residency(
            Some(500),
            Some(64),
            48 * 1024 * 1024,
            8,
            &mut p_capped,
            100 * 1024 * 1024,
            2,
            0,
            0,
            4096 * 1024 * 1024,
            8192 * 1024 * 1024,
            Some(32 * 1024 * 1024 * 1024),
            false,
            false,
        )
        .expect("capped Tier-3 plan");
        assert!(!r_capped.is_resident);
        assert!(!r_capped.cache_overflow_in_pinned_ram);
        assert_eq!(r_capped.pinned_ram_layers, 0);
        assert!(r_capped.nvme_stream_layers > 0);
        assert_eq!(
            r_capped.pinned_layers + r_capped.nvme_stream_layers,
            8
        );

        // 3-tier cascade: 8 layers * 100 MiB, 500 MiB VRAM budget fits 2 in VRAM (+2 slots=200 MiB),
        // 350 MiB host cap fits partial Tier 2 (3 layers = 300 MiB <= 350 MiB), remaining 3 -> Tier 3 NVMe.
        let mut p_3tier = make_plans(8, 100);
        let (r_3tier, _, _) = plan_gpu_layer_residency(
            Some(500),
            Some(350),
            0,
            8,
            &mut p_3tier,
            100 * 1024 * 1024,
            2,
            0,
            0,
            4096 * 1024 * 1024,
            8192 * 1024 * 1024,
            Some(32 * 1024 * 1024 * 1024),
            false,
            false,
        )
        .expect("3-tier partial cascade plan");
        assert_eq!(r_3tier.pinned_layers, 2);
        assert_eq!(r_3tier.pinned_ram_layers, 3);
        assert_eq!(r_3tier.nvme_stream_layers, 3);
        assert_eq!(
            r_3tier.pinned_layers + r_3tier.pinned_ram_layers + r_3tier.nvme_stream_layers,
            8
        );

        // OS >= 4096 MiB free physical RAM floor caps Tier 2 even when user sets no max_ram_mb.
        let mut p_floor = make_plans(8, 100);
        let (r_floor, _, _) = plan_gpu_layer_residency(
            Some(500),
            None,
            0,
            8,
            &mut p_floor,
            100 * 1024 * 1024,
            2,
            0,
            0,
            4096 * 1024 * 1024,
            8192 * 1024 * 1024,
            Some(4320 * 1024 * 1024), // 224 MiB above 4096 MiB floor -> fits at most 2*100 MiB
            false,
            false,
        )
        .expect("host floor cascade plan");
        assert!(r_floor.pinned_ram_layers <= 2);
        assert!(r_floor.nvme_stream_layers >= 4);

        // Below 4096 MiB free OS RAM -> 0 Tier 2 layers pinned.
        let mut p_low_os = make_plans(8, 100);
        let (r_low_os, _, _) = plan_gpu_layer_residency(
            Some(500),
            None,
            0,
            8,
            &mut p_low_os,
            100 * 1024 * 1024,
            2,
            0,
            0,
            4096 * 1024 * 1024,
            8192 * 1024 * 1024,
            Some(3800 * 1024 * 1024),
            false,
            false,
        )
        .expect("below floor plan");
        assert_eq!(r_low_os.pinned_ram_layers, 0);
        assert_eq!(r_low_os.nvme_stream_layers, 6);

        // WDDM fallback when free_vram_bytes == 0 must reserve max(15% total, 512 MiB), NOT assume all fit.
        let mut p_wddm = make_plans(16, 512); // 8192 MiB layers on 8192 MiB total VRAM
        let (r_wddm, _, _) = plan_gpu_layer_residency(
            None,
            None,
            0,
            16,
            &mut p_wddm,
            512 * 1024 * 1024,
            2,
            100 * 1024 * 1024,
            0,
            0, // free_vram_bytes == 0
            8192 * 1024 * 1024,
            Some(32 * 1024 * 1024 * 1024),
            false,
            false,
        )
        .expect("WDDM free=0 safe fallback");
        assert!(!r_wddm.is_resident);
        assert!(r_wddm.pinned_layers < 16);

        // 1.5 layers of net VRAM space (with ~16 MiB graph_reserve for 186 MiB cap) must floor
        // to 1 synchronous streaming slot (0 pinned), NOT fail or use 2 slots.
        let mut p_f1 = make_plans(8, 100);
        let (r_f1, f1_vram, _) = plan_gpu_layer_residency(
            Some(186),
            None,
            0,
            8,
            &mut p_f1,
            100 * 1024 * 1024,
            2,
            0,
            0,
            4096 * 1024 * 1024,
            8192 * 1024 * 1024,
            Some(32 * 1024 * 1024 * 1024),
            false,
            false,
        )
        .expect("1.5-layer budget floors to 1 sync slot");
        assert!(!r_f1.is_resident);
        assert_eq!(r_f1.stream_slots, 1);
        assert_eq!(r_f1.pinned_layers, 0);
        assert_eq!(f1_vram, 100 * 1024 * 1024);

        // 2.5 layers of net VRAM space must floor to 2 async slots (0 pinned), NOT 3.
        let mut p_f2_5 = make_plans(8, 100);
        let (r_f2_5, f25_vram, _) = plan_gpu_layer_residency(
            Some(280),
            None,
            0,
            8,
            &mut p_f2_5,
            100 * 1024 * 1024,
            2,
            0,
            0,
            4096 * 1024 * 1024,
            8192 * 1024 * 1024,
            Some(32 * 1024 * 1024 * 1024),
            false,
            false,
        )
        .expect("2.5-layer budget floors to 2 async slots");
        assert!(!r_f2_5.is_resident);
        assert_eq!(r_f2_5.stream_slots, 2);
        assert_eq!(r_f2_5.pinned_layers, 0);
        assert_eq!(f25_vram, 200 * 1024 * 1024);

        // Uncapped streaming cascades into shared VRAM or streaming slots cleanly; explicit allow_shared_vram=true
        // permits 10 GiB on 8 GiB GPU.
        let mut p_all_oom = make_plans(10, 1024); // 10 GiB on 8 GiB GPU
        let (r_all_shared, _, _) = plan_gpu_layer_residency(
            None,
            None,
            0,
            10,
            &mut p_all_oom,
            1024 * 1024 * 1024,
            2,
            256 * 1024 * 1024,
            0,
            7500 * 1024 * 1024,
            8192 * 1024 * 1024,
            Some(32 * 1024 * 1024 * 1024),
            true,
            false,
        )
        .expect("allow_shared_vram permits full residency beyond dedicated VRAM");
        assert!(r_all_shared.is_resident);

        // Stream-slot step-down: when 4 slots exceed remaining VRAM (`free = 500 MiB`,
        // `headroom = 250 MiB` -> `avail = 250 MiB`), step down to 2 (not straight from 4 to 1).
        let mut p_slot_step = make_plans(8, 100);
        let (r_slot_step, _, _) = plan_gpu_layer_residency(
            None,
            None,
            0,
            8,
            &mut p_slot_step,
            100 * 1024 * 1024,
            4,
            0,
            0,
            500 * 1024 * 1024,
            8192 * 1024 * 1024,
            Some(32 * 1024 * 1024 * 1024),
            false,
            false,
        )
        .expect("stream slot step-down plan");
        assert!(!r_slot_step.is_resident);
        assert_eq!(r_slot_step.pinned_layers, 0);
        assert_eq!(r_slot_step.stream_slots, 2);

        // Pinned-first slack reclamation + interleaved schedule (Qwen3-4B 3G proxy: 36 * 97 MiB, cap 3072 MiB, non_layer 120 MiB):
        // Initial `avail_for_layers` (`headroom=192`) = 2760 MiB -> 26 pinned + 2 slots;
        // `verified_layers_ceiling` (`graph_reserve=32`) = 2920 MiB -> must reclaim slack for 28 pinned + 2 slots (NOT 26+4).
        let mut p_qwen = make_plans(36, 97);
        let (r_qwen, qwen_layers_vram, qwen_ring_off) = plan_gpu_layer_residency(
            Some(3072),
            None,
            0,
            36,
            &mut p_qwen,
            97 * 1024 * 1024,
            2,
            120 * 1024 * 1024,
            0,
            7000 * 1024 * 1024,
            8192 * 1024 * 1024,
            Some(32 * 1024 * 1024 * 1024),
            false,
            true,
        )
        .expect("Qwen3-4B 3G pinned-first interleaved plan");
        assert!(!r_qwen.is_resident);
        assert_eq!(r_qwen.pinned_layers, 28);
        assert_eq!(r_qwen.stream_slots, 2);
        assert_eq!(r_qwen.pinned_ram_layers, 8);
        assert_eq!(r_qwen.nvme_stream_layers, 0);
        assert_eq!(r_qwen.overflow_layer_indices, vec![6, 10, 14, 18, 22, 26, 30, 35]);
        assert!(qwen_layers_vram + 120 * 1024 * 1024 <= 3072 * 1024 * 1024);
        assert_eq!(qwen_ring_off, 28 * 97 * 1024 * 1024);
        for l_idx in 0..36 {
            if r_qwen.layer_is_pinned[l_idx] {
                assert!(p_qwen[l_idx].pinned_vram_offset.is_some());
            } else {
                assert!(p_qwen[l_idx].pinned_vram_offset.is_none());
            }
        }

        // Verify Tier-3 NVMe consistency when host RAM leaves <1 overflow layer (64 MiB <= 48 fixed + 97 MiB layer):
        let mut p_qwen_nvme = make_plans(36, 97);
        let (r_qwen_nvme, _, _) = plan_gpu_layer_residency(
            Some(3072),
            Some(64),
            48 * 1024 * 1024,
            36,
            &mut p_qwen_nvme,
            97 * 1024 * 1024,
            2,
            120 * 1024 * 1024,
            0,
            7000 * 1024 * 1024,
            8192 * 1024 * 1024,
            Some(32 * 1024 * 1024 * 1024),
            false,
            true,
        )
        .expect("Qwen3-4B 3G Tier-3 NVMe plan");
        assert_eq!(r_qwen_nvme.pinned_layers, 28);
        assert_eq!(r_qwen_nvme.stream_slots, 2);
        assert_eq!(r_qwen_nvme.pinned_ram_layers, 0);
        assert_eq!(r_qwen_nvme.nvme_stream_layers, 8);
        assert_eq!(r_qwen_nvme.overflow_layer_indices.len(), 8);

        // Process-total VRAM budget enforcement: when `non_layer_vram_bytes` includes driver
        // context overhead (`driver_ctx + buffers = 96 + 120 = 216 MiB` under `3072 MiB`),
        // total (`driver_ctx + buffers + layers + graph_reserve <= max_vram_mb`).
        let mut p_proc_total = make_plans(36, 97);
        let driver_ctx_plus_bufs = (96 + 120) * 1024 * 1024;
        let (r_proc_total, proc_total_layers_vram, _) = plan_gpu_layer_residency(
            Some(3072),
            None,
            0,
            36,
            &mut p_proc_total,
            97 * 1024 * 1024,
            2,
            driver_ctx_plus_bufs,
            0,
            7000 * 1024 * 1024,
            8192 * 1024 * 1024,
            Some(32 * 1024 * 1024 * 1024),
            false,
            true,
        )
        .expect("process-total VRAM budget streaming plan");
        assert!(!r_proc_total.is_resident);
        assert!(r_proc_total.pinned_layers < 28);
        let graph_reserve = (3072u64 * 1024 * 1024 / 64).clamp(16 * 1024 * 1024, 32 * 1024 * 1024);
        assert!(
            driver_ctx_plus_bufs + proc_total_layers_vram + graph_reserve <= 3072 * 1024 * 1024,
            "process-total VRAM budget violated: ctx_buf={} + layers={} + graph={} > 3072 MiB",
            driver_ctx_plus_bufs / (1024 * 1024),
            proc_total_layers_vram / (1024 * 1024),
            graph_reserve / (1024 * 1024),
        );

        // Reject impossible VRAM cap (< non_layer + 1 slot) and impossible RAM cap (< fixed_host_ram) cleanly.
        let mut p_impossible = make_plans(8, 20);
        let err_vram_low = plan_gpu_layer_residency(
            Some(64),
            None,
            0,
            8,
            &mut p_impossible,
            20 * 1024 * 1024,
            2,
            60 * 1024 * 1024,
            0,
            7000 * 1024 * 1024,
            8192 * 1024 * 1024,
            Some(32 * 1024 * 1024 * 1024),
            false,
            true,
        )
        .unwrap_err();
        assert!(is_gpu_budget_error(&err_vram_low));
        assert!(
            plan_gpu_layer_residency(
                None,
                Some(0),
                48 * 1024 * 1024,
                8,
                &mut p_impossible,
                20 * 1024 * 1024,
                2,
                60 * 1024 * 1024,
                0,
                7000 * 1024 * 1024,
                8192 * 1024 * 1024,
                Some(32 * 1024 * 1024 * 1024),
                false,
                true,
            )
            .is_err(),
            "max_ram_mb=0 must be rejected"
        );
        assert!(
            plan_gpu_layer_residency(
                None,
                Some(40),
                48 * 1024 * 1024,
                8,
                &mut p_impossible,
                20 * 1024 * 1024,
                2,
                60 * 1024 * 1024,
                0,
                7000 * 1024 * 1024,
                8192 * 1024 * 1024,
                Some(32 * 1024 * 1024 * 1024),
                false,
                true,
            )
            .is_err(),
            "max_ram_mb < fixed_host_ram must be rejected"
        );
    }

    #[test]
    fn nvml_target_resolution_respects_cuda_visible_devices() {
        use super::{plan_nvml_target_resolution, NvmlTargetResolution};
        use crate::geru_env::parse_cuda_visible_devices_str;
        use crate::types::{parse_gpu_uuid_bytes, GpuDeviceSelector};

        let vis_0_stop = parse_cuda_visible_devices_str("0,-1");
        assert_eq!(vis_0_stop, vec!["0"]);
        assert_eq!(
            plan_nvml_target_resolution(&GpuDeviceSelector::Auto, Some(&vis_0_stop)),
            NvmlTargetResolution::VisibleCudaOrdinal(0)
        );
        assert_eq!(
            plan_nvml_target_resolution(&GpuDeviceSelector::Ordinal(1), Some(&vis_0_stop)),
            NvmlTargetResolution::MaskedOut
        );

        let vis_1 = parse_cuda_visible_devices_str("1");
        assert_eq!(
            plan_nvml_target_resolution(&GpuDeviceSelector::Auto, Some(&vis_1)),
            NvmlTargetResolution::VisibleCudaOrdinal(0)
        );
        assert_eq!(
            plan_nvml_target_resolution(&GpuDeviceSelector::Ordinal(0), Some(&vis_1)),
            NvmlTargetResolution::VisibleCudaOrdinal(0)
        );

        let vis_1_2 = parse_cuda_visible_devices_str("1,2");
        assert_eq!(
            plan_nvml_target_resolution(&GpuDeviceSelector::Auto, Some(&vis_1_2)),
            NvmlTargetResolution::VisibleCudaOrdinal(0)
        );
        assert_eq!(
            plan_nvml_target_resolution(&GpuDeviceSelector::Ordinal(1), Some(&vis_1_2)),
            NvmlTargetResolution::VisibleCudaOrdinal(1)
        );

        let vis_1_0 = parse_cuda_visible_devices_str("1,0");
        assert_eq!(
            plan_nvml_target_resolution(&GpuDeviceSelector::Auto, Some(&vis_1_0)),
            NvmlTargetResolution::VisibleCudaOrdinal(0)
        );
        assert_eq!(
            plan_nvml_target_resolution(&GpuDeviceSelector::Ordinal(1), Some(&vis_1_0)),
            NvmlTargetResolution::VisibleCudaOrdinal(1)
        );

        let sample_uuid = "GPU-11223344-5566-7788-99aa-bbccddeeff00";
        let uuid_bytes = parse_gpu_uuid_bytes(sample_uuid).unwrap();
        let vis_uuid = parse_cuda_visible_devices_str(sample_uuid);
        assert_eq!(
            plan_nvml_target_resolution(&GpuDeviceSelector::Auto, Some(&vis_uuid)),
            NvmlTargetResolution::ExactUuid(uuid_bytes)
        );

        let vis_empty = parse_cuda_visible_devices_str("-1");
        assert_eq!(
            plan_nvml_target_resolution(&GpuDeviceSelector::Auto, Some(&vis_empty)),
            NvmlTargetResolution::MaskedOut
        );
    }

    #[test]
    fn vulkan_streaming_layers_meta_empty_and_error_recovery() {
        if !VulkanContext::probe_available(&crate::types::GpuDeviceSelector::Auto) {
            return;
        }
        let gguf_path = std::env::temp_dir().join("geru_vk_stream_err_recovery.gguf");
        let _ = std::fs::remove_file(&gguf_path);
        crate::generator::generate_canonical_gguf_v3(
            &gguf_path,
            crate::generator::ModelArchPreset::Qwen2_5_0_5B,
            Some(4),
            Some(256),
        )
        .expect("generate 4L Qwen2.5 GGUF");

        let mut cpu = crate::engine::GeruEngine::open(
            &gguf_path,
            crate::engine::EngineConfig {
                num_threads: 2,
                device: crate::types::DevicePreference::Cpu,
                f16_requant: Some(true),
                ..Default::default()
            },
        )
        .expect("open Qwen2.5 on CPU");

        let open_vk = |cap: Option<u64>| {
            VulkanGpuEngine::try_new_for_device(
                &cpu.model,
                &cpu.mmap,
                Some(&gguf_path),
                None,
                &cpu.pinned_norms,
                &cpu.pinned_output_norm,
                &cpu.rope_table,
                cpu.requant_cache.as_deref(),
                cap,
                None,
                2,
                None,
                false,
                &crate::types::GpuDeviceSelector::Auto,
            )
            .ok()
        };
        let Some(mut vk_probe) = open_vk(None) else {
            drop(cpu);
            let _ = std::fs::remove_file(&gguf_path);
            return;
        };
        let non_layer = vk_probe.memory_stats().non_layer_vram_bytes;
        let aligned: Vec<u64> = vk_probe.layer_plans.iter().map(|p| p.byte_len).collect();
        let allow_interleaved = false;
        drop(vk_probe);

        let cap_mb = crate::budget::budget_mb_for_target_gpu_layers(
            &aligned,
            non_layer,
            2,
            2,
            allow_interleaved,
        );
        let Some(mut vk) = open_vk(Some(cap_mb)) else {
            drop(cpu);
            let _ = std::fs::remove_file(&gguf_path);
            return;
        };
        if vk.is_resident {
            // Opening with `cap_mb <= 4096` lowers Vulkan's scratch reserve from `8192t` to `4096t`,
            // shrinking `non_layer_vram_bytes`; recompute the budget from the capped non-layer footprint.
            let non_layer_capped = vk.memory_stats().non_layer_vram_bytes;
            drop(vk);
            let cap_mb = crate::budget::budget_mb_for_target_gpu_layers(
                &aligned,
                non_layer_capped,
                2,
                2,
                allow_interleaved,
            );
            let Some(reopened) = open_vk(Some(cap_mb)) else {
                drop(cpu);
                let _ = std::fs::remove_file(&gguf_path);
                return;
            };
            vk = reopened;
        }
        assert!(!vk.is_resident);
        assert_eq!(vk.num_layers, 4);
        assert_eq!(vk.stream_slots, 2);

        let prefix_toks = [1u32, 2, 3, 4, 5, 6];
        let suffix_toks = [7u32, 8, 9];

        let pfx_full = vk
            .build_prefix_cache(
                "vk_full",
                &prefix_toks,
                &mut cpu.vocab_embedder,
                &cpu.mmap,
                &cpu.model.layers,
                cpu.requant_cache.as_deref(),
            )
            .expect("baseline streaming prefix capture");
        let pfx_empty_meta = vk
            .build_prefix_cache(
                "vk_empty_meta",
                &prefix_toks,
                &mut cpu.vocab_embedder,
                &cpu.mmap,
                &[],
                cpu.requant_cache.as_deref(),
            )
            .expect("streaming prefix capture with empty layers_meta");
        assert_eq!(pfx_empty_meta.per_layer_k, pfx_full.per_layer_k);
        assert_eq!(pfx_empty_meta.per_layer_v, pfx_full.per_layer_v);

        let (ref_pfx_emb, _) = vk
            .embed_with_prefix_cache(
                &pfx_full,
                &suffix_toks,
                &mut cpu.vocab_embedder,
                &cpu.mmap,
                &cpu.model.layers,
                cpu.requant_cache.as_deref(),
            )
            .expect("baseline prefix inject");
        let (ref_fwd_emb, _, _) = vk
            .embed_tokens_with_profile(
                &suffix_toks,
                &mut cpu.vocab_embedder,
                &cpu.mmap,
                &cpu.model.layers,
                cpu.requant_cache.as_deref(),
                &AttentionMask::Causal,
                false,
                false,
            )
            .expect("baseline normal streaming pass");

        // Trigger a mid-stream error at layer 2 while transfer/compute slots & fences are active.
        vk.ensure_scratch_and_io_capacity(prefix_toks.len(), prefix_toks.len())
            .expect("ensure scratch");
        vk.stage_tokens_bf16(&prefix_toks, 0, &mut cpu.vocab_embedder, &cpu.mmap)
            .expect("stage tokens");
        let mut bad_cache =
            PinnedPrefixKvCache::new("vk_bad", &prefix_toks, 2, vk.n_kv_heads, vk.head_dim);
        let err_res = vk.execute_transformer_pass(
            &cpu.mmap,
            &cpu.model.layers,
            cpu.requant_cache.as_deref(),
            prefix_toks.len(),
            prefix_toks.len(),
            prefix_toks.len(),
            0,
            0,
            0,
            None,
            None,
            None,
            None,
            1,
            None,
            true,
            false,
            None,
            Some(&mut bad_cache),
            None,
            None,
        );
        assert!(err_res.is_err(), "expected mid-stream capture failure at layer 2");

        if let Some(ref ring) = vk.transfer_ring {
            assert!(ring.compute_pending.iter().all(|&p| !p));
            assert!(ring.slot_last_compute_val.iter().all(|&v| v == 0));
            assert!(ring.slot_last_xfer_val.iter().all(|&v| v == 0));
        }

        // Subsequent passes on the same streaming engine must succeed cleanly.
        let (post_pfx_emb, _) = vk
            .embed_with_prefix_cache(
                &pfx_full,
                &suffix_toks,
                &mut cpu.vocab_embedder,
                &cpu.mmap,
                &cpu.model.layers,
                cpu.requant_cache.as_deref(),
            )
            .expect("post-error prefix inject");
        let (post_fwd_emb, _, _) = vk
            .embed_tokens_with_profile(
                &suffix_toks,
                &mut cpu.vocab_embedder,
                &cpu.mmap,
                &cpu.model.layers,
                cpu.requant_cache.as_deref(),
                &AttentionMask::Causal,
                false,
                false,
            )
            .expect("post-error normal streaming pass");

        let cos_pfx = crate::embedding::cosine_similarity_f32(&ref_pfx_emb.fp32, &post_pfx_emb.fp32);
        let cos_fwd = crate::embedding::cosine_similarity_f32(&ref_fwd_emb.fp32, &post_fwd_emb.fp32);
        assert!(cos_pfx >= 0.9999, "post-error prefix inject cos={}", cos_pfx);
        assert!(cos_fwd >= 0.9999, "post-error normal pass cos={}", cos_fwd);

        drop(vk);
        drop(cpu);
        let _ = std::fs::remove_file(&gguf_path);
    }

    fn make_dummy_layer_plan(idx: usize, byte_len: u64) -> LayerPlanGpu {
        LayerPlanGpu {
            layer_idx: idx,
            layers_region_start: 0,
            byte_len,
            pinned_vram_offset: None,
            contiguous_from_layers_region: false,
            q: LayerMatrixSpec::default(),
            k: LayerMatrixSpec::default(),
            v: LayerMatrixSpec::default(),
            o: LayerMatrixSpec::default(),
            gate: LayerMatrixSpec::default(),
            up: LayerMatrixSpec::default(),
            down: LayerMatrixSpec::default(),
            gate_up_twin: None,
            needs_f32_ffn_act: false,
            needs_q8_ffn_act: false,
        }
    }

    #[test]
    fn plan_gpu_layer_residency_honors_interleaved_and_shared_vram_guard() {
        const MIB: u64 = 1024 * 1024;
        // Uneven layer sizes across 8 layers: with Fixed(7) => stream_slots = 2 (600 MiB ring),
        // pinned = 5. build_layer_residency_schedule pins [0,1,2,3,6] when interleaved (500 MiB)
        // vs [0,1,2,3,4] when contiguous (700 MiB).
        let sizes = [
            100 * MIB,
            100 * MIB,
            100 * MIB,
            100 * MIB,
            300 * MIB,
            100 * MIB,
            100 * MIB,
            300 * MIB,
        ];
        let mut plans_interleaved: Vec<LayerPlanGpu> = sizes
            .iter()
            .enumerate()
            .map(|(i, &b)| make_dummy_layer_plan(i, b))
            .collect();
        let mut plans_contig = plans_interleaved.clone();

        // Cap = 100 MiB non-layer + 500 MiB interleaved pinned + 600 MiB ring = 1200 MiB,
        // plus 32 MiB graph_reserve -> 1232 MiB.
        // Contiguous requires 100 + 700 + 600 = 1400 MiB -> pinned drops from 5 to 3.
        let ok_res = plan_gpu_layer_residency(
            Some(1232),
            None,
            0,
            8,
            &mut plans_interleaved,
            300 * MIB,
            2,
            100 * MIB,
            50 * MIB,
            4096 * MIB,
            4096 * MIB,
            None,
            true,
            true,
        )
        .expect("interleaved should pin 5 layers under 1232 MiB");
        assert_eq!(ok_res.0.pinned_layers, 5);
        assert_eq!(ok_res.0.stream_slots, 2);

        let contig_res = plan_gpu_layer_residency(
            Some(1232),
            None,
            0,
            8,
            &mut plans_contig,
            300 * MIB,
            2,
            100 * MIB,
            50 * MIB,
            4096 * MIB,
            4096 * MIB,
            None,
            true,
            false,
        )
        .expect("contiguous should degrade pinned count cleanly");
        assert!(
            contig_res.0.pinned_layers < 5,
            "contiguous expected < 5 pinned layers, got {}",
            contig_res.0.pinned_layers
        );

        // Uncapped without shared VRAM on tight free_vram (400 MiB < 100 non_layer + 300 slot + headroom)
        // must fail cleanly instead of silently spilling into shared host VRAM.
        let mut plans_vram = plans_interleaved.clone();
        let err_free = plan_gpu_layer_residency(
            None,
            None,
            0,
            8,
            &mut plans_vram,
            300 * MIB,
            2,
            100 * MIB,
            50 * MIB,
            400 * MIB,
            8192 * MIB,
            None,
            false,
            true,
        )
        .unwrap_err();
        assert!(
            err_free.contains("cannot fit 1 streaming layer slot"),
            "unexpected discrete VRAM error: {err_free}"
        );
    }

    #[test]
    fn vulkan_matrix_desc_validation_rejects_bad_geometry_alignment_and_size() {
        let make_desc = |dims: Vec<u64>, byte_len: u64| TensorDesc {
            name: "blk.0.attn_q.weight".to_string(),
            dims,
            n_dims: 2,
            ggml_type: GgmlType::Q8_0,
            rel_offset: 0,
            abs_file_offset: 0,
            byte_len,
        };
        let valid_row = make_desc(vec![64, 16], 16 * 64 + 64);
        assert_eq!(
            validate_vulkan_matrix_desc(&valid_row, GpuWeightKind::GpuTcI8Row, 64, 16, 16 * 64 + 64),
            Ok((64, 16))
        );
        // Geometry mismatch (e.g., [32, 16] masquerading as [64, 16])
        let bad_dims = make_desc(vec![32, 16], 16 * 32 + 64);
        assert!(validate_vulkan_matrix_desc(&bad_dims, GpuWeightKind::GpuTcI8Row, 64, 16, 16 * 32 + 64).is_err());
        // Non-2D
        let bad_rank = make_desc(vec![64, 16, 1], 16 * 64 + 64);
        assert!(validate_vulkan_matrix_desc(&bad_rank, GpuWeightKind::GpuTcI8Row, 64, 16, 16 * 64 + 64).is_err());
        // Unaligned for GpuTcI8Group128 (in_dim=64 not divisible by 128)
        assert!(validate_vulkan_matrix_desc(&valid_row, GpuWeightKind::GpuTcI8Group128, 64, 16, 2080).is_err());
        // Truncated byte length
        assert!(validate_vulkan_matrix_desc(&valid_row, GpuWeightKind::GpuTcI8Row, 64, 16, 16 * 64 + 63).is_err());
    }

    #[test]
    fn residency_banner_sanitizes_device_name() {
        let info = GpuDeviceInfo {
            name: "GPU\x1b[31mEvil\n\u{202E}Name".to_string(),
            vendor_id: 0x10de,
            device_id: 0,
            driver_version: 1,
            api_version: 1,
            total_vram_bytes: 8 * 1024 * 1024 * 1024,
            free_vram_bytes: 8 * 1024 * 1024 * 1024,
            has_dp4a: true,
            has_coopmat: true,
            has_coopmat_f16_16x16x16: true,
            has_coopmat_i8_16x16x32: false,
            int8_imma_supported: false,
            has_vulkan_memory_model: false,
            has_16bit_storage: true,
            has_bda: false,
            has_pipeline_executable_properties: false,
            has_mem_budget_ext: false,
            has_shader_clock: false,
            has_shader_buffer_int64_atomics: false,
            subgroup_size: 32,
            max_shared_mem_bytes: 49152,
            compute_qf: 0,
            transfer_qf: 0,
            sm_count: 16,
            cc_major: 8,
            cc_minor: 9,
            sm_clock_khz: 1000,
            mem_clock_khz: 1000,
            mem_bus_width_bits: 128,
            device_uuid: Some([0x11; 16]),
            adapter_luid: None,
        };
        let banner = format_startup_residency_banner(
            "CUDA", &info, "Resident", 4, 4, 0, 0, 1024, 512, 256, 2048, Some(false),
        );
        assert!(!banner.contains('\x1b'));
        assert!(!banner.contains('\n'));
        assert!(!banner.contains('\u{202E}'));
        assert!(banner.contains("GPU") && banner.contains("Evil") && banner.contains("Name"));
    }
