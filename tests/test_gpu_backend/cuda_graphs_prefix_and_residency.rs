// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Integration tests for MRL rerank, clock profiling, cuGraph capture/replay, VRAM prefix cache, and residency.

#[allow(unused_imports)]
use std::collections::BTreeMap;
#[allow(unused_imports)]
use std::path::{Path, PathBuf};

#[allow(unused_imports)]
use geru_rt::attention::AttentionMask;
#[allow(unused_imports)]
use geru_rt::embedding::cosine_similarity_f32;
#[allow(unused_imports)]
use geru_rt::engine::{DevicePreference, EngineConfig, GeruEngine};
#[allow(unused_imports)]
use geru_rt::format::{
    plan_layers_region_vram_stats, GeneralMetadataSpec, GeruContainerView, GeruKvValue,
    GeruStreamingWriter, GeruTensorPlan, GpuModalitySpec, ModalityDomain, StorageEncoding,
    TensorRole, TextModalitySpec, TokenizerMetadataSpec, FLAG_GPU_DMA_READY,
    FLAG_LAYER_GROUPED_4K, FLAG_TEXT_BACKBONE, MODALITY_TEXT,
};
#[allow(unused_imports)]
use geru_rt::generator::{generate_canonical_gguf_v3, ModelArchPreset};
#[allow(unused_imports)]
use geru_rt::gpu::VulkanContext;
#[allow(unused_imports)]
use geru_rt::quant::f32_to_bf16;
#[allow(unused_imports)]
use geru_rt::requant::{
    gpu_tc_i8_group128_payload_len_checked, gpu_tc_i8_group128_twin_payload_len_checked,
    gpu_tc_i8_row_payload_len_checked, q8_0_payload_len_checked,
    requant_16bit_tensor_to_blockq8_panel_into, requant_16bit_tensor_to_gpu_tc_i8_group128_into,
    requant_16bit_tensor_to_gpu_tc_i8_row_into, requant_16bit_tensor_to_rowq8_panel_into,
    requant_16bit_tensors_to_gpu_tc_i8_group128_twin_into, rowq8_payload_len_checked,
};
#[allow(unused_imports)]
use geru_rt::types::GgmlType;
#[allow(unused_imports)]
use super::common;
#[allow(unused_imports)]
use super::helpers::*;

#[test]
fn test_mrl_rerank_device_cuda_zero_layer_and_drop() {
    // 1. Vulkan 0-layer GGUF guard + DevicePreference::Cuda / --strict-cuda refuses Vulkan fallback.
    let gguf0_path = temp_test_path("safety_0layer.gguf");
    generate_canonical_gguf_v3(&gguf0_path, ModelArchPreset::MiniTest, Some(0), Some(128))
        .expect("generate MiniTest 0L GGUF");

    let mut cpu0 = GeruEngine::open(
        &gguf0_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let prompt0 = "Zero-layer guard check for Vulkan and CUDA GPU paths.";
    let (e_cpu0, _) = cpu0.embed(prompt0).unwrap();

    if VulkanContext::global().is_ok() {
        let _gv = EnvVarGuard::set("GERU_GPU_BACKEND", "vulkan");
        let cuda_gguf_res = GeruEngine::open(
            &gguf0_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Cuda,
                ..Default::default()
            },
        );
        assert!(
            cuda_gguf_res.is_err(),
            "DevicePreference::Cuda must refuse GGUF when GERU_GPU_BACKEND=vulkan without silently falling back"
        );

        let mut vk0 = GeruEngine::open(
            &gguf0_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Gpu,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(vk0.active_backend(), "Vulkan");
        let (e_vk0, _) = vk0.embed(prompt0).unwrap();
        let cos0 = cosine_similarity_f32(&e_cpu0.fp32, &e_vk0.fp32);
        assert!(cos0 >= 0.9999, "0-layer Vulkan vs CPU cos={}", cos0);
    }

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if !want_vulkan {
        let mut cuda0 = GeruEngine::open(
            &gguf0_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Cuda,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(cuda0.active_backend(), "CUDA");
        let (e_cu0, _) = cuda0.embed(prompt0).unwrap();
        let cos0 = cosine_similarity_f32(&e_cpu0.fp32, &e_cu0.fp32);
        assert!(cos0 >= 0.9999, "0-layer CUDA vs CPU cos={}", cos0);
    }
    drop(cpu0);
    let _ = std::fs::remove_file(&gguf0_path);

    // 2. Vulkan streaming repeat open/infer/drop stress + rerank token attributions.
    let vk_stream_path = temp_test_path("safety_vk_stream");
    build_synthetic_geru_v2_container_custom(&vk_stream_path, 3, "last", 512, 1536, 8, 2, 64);
    let docs = [
        "CUDA PTX tensor cores deliver fast normalized embeddings.",
        "Vulkan compute pipeline provides cross-vendor portability.",
    ];

    if VulkanContext::global().is_ok() {
        let _g = EnvVarGuard::set("GERU_GPU_BACKEND", "vulkan");
        // DevicePreference::Cuda must fail cleanly when GERU_GPU_BACKEND=vulkan.
        assert!(GeruEngine::open(
            &vk_stream_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Cuda,
                ..Default::default()
            }
        )
        .is_err());

        if active_gpu_is_non32_vulkan() {
            let probe_res = GeruEngine::open(
                &vk_stream_path,
                EngineConfig {
                    num_threads: 2,
                    device: DevicePreference::Gpu,
                    ..Default::default()
                },
            );
            assert_vulkan_requires_subgroup32(
                probe_res,
                "test_mrl_rerank_device_cuda_zero_layer_and_drop (i8_g128)",
            );
        } else {
            let vk_cap_1_mb = {
                let mut probe = GeruEngine::open(
                    &vk_stream_path,
                    EngineConfig {
                        num_threads: 2,
                        device: DevicePreference::Gpu,
                        ..Default::default()
                    },
                )
                .unwrap();
                compute_gpu_streaming_vram_cap_mb(&mut probe, 1, 2)
            };
            for _ in 0..3 {
                let mut vk_stream = GeruEngine::open(
                    &vk_stream_path,
                    EngineConfig {
                        num_threads: 2,
                        max_vram_mb: Some(vk_cap_1_mb),
                        stream_slots: Some(2),
                        device: DevicePreference::Gpu,
                        ..Default::default()
                    },
                )
                .unwrap();
                assert_eq!(vk_stream.active_backend(), "Vulkan");
                assert!(!vk_stream.gpu_memory_stats().unwrap().is_resident);
                let _ = vk_stream.embed(docs[0]).unwrap();
            }
        }
    }

    let geru_path = temp_test_path("safety_container");
    build_synthetic_geru_v2_container(&geru_path, 3);

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan || geru_rt::gpu::cuda_backend::CudaContext::global().is_err() {
        let _ = std::fs::remove_file(&vk_stream_path);
        let _ = std::fs::remove_file(&geru_path);
        return;
    }

    // 3. Explicit DevicePreference::Cuda + has_bar1_input_buffer() == false + MRL graph cache invalidation.
    let mut cuda_eng = GeruEngine::open(
        &geru_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cuda,
            mrl_dim: None,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(cuda_eng.active_backend(), "CUDA");
    assert!(
        !cuda_eng.gpu.as_ref().unwrap().has_bar1_input_buffer(),
        "CUDA backend must not falsely advertise a Vulkan BAR1 input buffer"
    );

    let mut cpu_ref = GeruEngine::open(
        &geru_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cpu,
            mrl_dim: None,
            ..Default::default()
        },
    )
    .unwrap();

    // Prime graph cache at full dim, then switch mrl_dim on equal-length prompt without reopening.
    let mrl_prompt = "Equal-length prompt to test CUDA Graph Key and set_mrl_dim cache invalidation.";
    let (cu_full, _) = cuda_eng.embed(mrl_prompt).unwrap();
    let (cp_full, _) = cpu_ref.embed(mrl_prompt).unwrap();
    assert_eq!(cu_full.fp32.len(), cp_full.fp32.len());
    assert!(cosine_similarity_f32(&cp_full.fp32, &cu_full.fp32) >= 0.995);

    cuda_eng.config.mrl_dim = Some(64);
    cpu_ref.config.mrl_dim = Some(64);
    let (cu_64, _) = cuda_eng.embed(mrl_prompt).unwrap();
    let (cp_64, _) = cpu_ref.embed(mrl_prompt).unwrap();
    assert_eq!(cu_64.fp32.len(), 64);
    let cos_64 = cosine_similarity_f32(&cp_64.fp32, &cu_64.fp32);
    assert!(cos_64 >= 0.995, "MRL=64 after full graph prime cos={}", cos_64);

    cuda_eng.config.mrl_dim = Some(128);
    cpu_ref.config.mrl_dim = Some(128);
    let (cu_128, _) = cuda_eng.embed(mrl_prompt).unwrap();
    let (cp_128, _) = cpu_ref.embed(mrl_prompt).unwrap();
    assert_eq!(cu_128.fp32.len(), 128);
    let cos_128 = cosine_similarity_f32(&cp_128.fp32, &cu_128.fp32);
    assert!(cos_128 >= 0.995, "MRL=128 after MRL=64 cos={}", cos_128);

    // 4. Rerank token attributions alignment: CUDA vs Vulkan vs CPU.
    cuda_eng.config.mrl_dim = None;
    cpu_ref.config.mrl_dim = None;
    let (rr_cu, _) = cuda_eng.rerank("Relevance", "tensor cores", &docs).unwrap();
    let (rr_cp, _) = cpu_ref.rerank("Relevance", "tensor cores", &docs).unwrap();
    for idx in 0..docs.len() {
        let cu = rr_cu.iter().find(|r| r.candidate_idx == idx).unwrap();
        let cp = rr_cp.iter().find(|r| r.candidate_idx == idx).unwrap();
        let att_cu = cu.token_attributions.as_ref().unwrap();
        let att_cp = cp.token_attributions.as_ref().unwrap();
        assert_eq!(att_cu.len(), att_cp.len());
    }
    if VulkanContext::global().is_ok() {
        let (rr_vk, _) = {
            let _g = EnvVarGuard::set("GERU_GPU_BACKEND", "vulkan");
            let mut vk_eng = GeruEngine::open(
                &geru_path,
                EngineConfig {
                    num_threads: 2,
                    device: DevicePreference::Gpu,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(vk_eng.active_backend(), "Vulkan");
            vk_eng.rerank("Relevance", "tensor cores", &docs).unwrap()
        };
        for idx in 0..docs.len() {
            let cu = rr_cu.iter().find(|r| r.candidate_idx == idx).unwrap();
            let vk = rr_vk.iter().find(|r| r.candidate_idx == idx).unwrap();
            let att_cu = cu.token_attributions.as_ref().unwrap();
            let att_vk = vk.token_attributions.as_ref().unwrap();
            assert_eq!(att_cu.len(), att_vk.len());
            let w_cu: Vec<f32> = att_cu.iter().map(|(_, w)| *w).collect();
            let w_vk: Vec<f32> = att_vk.iter().map(|(_, w)| *w).collect();
            let (mut dot, mut n_cu, mut n_vk, mut max_diff) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
            for (&a, &b) in w_cu.iter().zip(w_vk.iter()) {
                dot += f64::from(a) * f64::from(b);
                n_cu += f64::from(a) * f64::from(a);
                n_vk += f64::from(b) * f64::from(b);
                max_diff = max_diff.max((a - b).abs());
            }
            let cos_attr = dot / (n_cu.sqrt() * n_vk.sqrt()).max(1e-12);
            assert!(
                cos_attr >= 0.999 && max_diff < 0.005,
                "CUDA vs Vulkan rerank token_attributions[{}] cos={} max_diff={} ({:?} vs {:?})",
                idx,
                cos_attr,
                max_diff,
                w_cu,
                w_vk
            );
        }
    }

    // 5. CUDA streaming repeated open/infer/drop stress on layer-separable .geru v0.1 container.
    drop(cuda_eng);
    drop(cpu_ref);
    let cuda_cap_1_mb = {
        let mut probe = GeruEngine::open(
            &vk_stream_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Cuda,
                ..Default::default()
            },
        )
        .unwrap();
        compute_gpu_streaming_vram_cap_mb(&mut probe, 1, 2)
    };
    for _ in 0..3 {
        let mut cu_stream = GeruEngine::open(
            &vk_stream_path,
            EngineConfig {
                num_threads: 2,
                max_vram_mb: Some(cuda_cap_1_mb),
                stream_slots: Some(2),
                device: DevicePreference::Cuda,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(cu_stream.active_backend(), "CUDA");
        assert!(!cu_stream.gpu_memory_stats().unwrap().is_resident);
        let _ = cu_stream.embed(docs[0]).unwrap();
    }

    let _ = std::fs::remove_file(&vk_stream_path);
    let _ = std::fs::remove_file(&geru_path);
}

#[test]
fn test_cuda_clk_spill_zero_and_all_family_clock_profile() {
    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    let ctx_global = match geru_rt::gpu::cuda_backend::CudaContext::global() {
        Ok(c) if !want_vulkan => c,
        _ => {
            eprintln!("Skipping CUDA profiler test under Vulkan or no CUDA GPU");
            return;
        }
    };

    // 1. Every kernel in BOTH default and `_clk` modules must have LOCAL_SIZE_BYTES == 0
    for st in ctx_global.isa_stats() {
        assert_eq!(
            st.local_spill_bytes,
            Some(0),
            "Default CUDA kernel `{}` spilled {:?}B",
            st.pipeline_name,
            st.local_spill_bytes
        );
    }
    let cf = ctx_global
        .clock_fns()
        .expect("CUDA `_clk` module must compile without error");
    assert!(
        !cf.isa_stats.is_empty(),
        "`clock_fns()` must populate ISA stats for `_clk` kernels"
    );
    let required_clk_fams = [
        "gemv_i8_dp4a_v4",
        "gemv_qkv_i8_dp4a_v4",
        "gemv_gate_up_swiglu_i8_dp4a_v4",
        "rmsnorm_quant_i8",
        "splitk_reduce_rmsnorm_i8",
        "streamk_reduce_swiglu_i8",
        "splitk_reduce_swiglu_i8",
        "splitk_reduce_pool_norm_l2",
        "layernorm_quant_i8",
        "gelu_quant_i8",
    ];
    for name in required_clk_fams {
        let st = cf
            .isa_stats
            .iter()
            .find(|s| s.pipeline_name == name)
            .unwrap_or_else(|| panic!("Missing `{}` in clock_fns().isa_stats", name));
        assert_eq!(
            st.local_spill_bytes,
            Some(0),
            "`_clk` kernel `{}` spilled {:?}B",
            name,
            st.local_spill_bytes
        );
        assert!(st.vgpr_count.is_some(), "`_clk` `{}` missing vgpr_count", name);
    }
    for st in &cf.isa_stats {
        assert_eq!(
            st.local_spill_bytes,
            Some(0),
            "`_clk` kernel `{}` spilled {:?}B",
            st.pipeline_name,
            st.local_spill_bytes
        );
    }

    // 2. Live Harrier calibrated profile check (unclocked -> clocked + streaming NVMe wait)
    let harrier_path = Path::new("benchmarks/models/harrier-oss-v1-0.6b.geru");
    if !harrier_path.exists() {
        eprintln!("Skipping live Harrier CUDA profiler check (missing harrier-oss-v1-0.6b.geru)");
        return;
    }
    let mut eng = GeruEngine::open(
        harrier_path,
        EngineConfig {
            num_threads: 4,
            device: DevicePreference::Cuda,
            ..Default::default()
        },
    )
    .unwrap();
    let toks32: Vec<u32> = (0..32usize).map(|i| [101, 2023, 2003, 1037][i % 4]).collect();

    let was_tel = geru_rt::telemetry::is_telemetry_enabled();
    // Warm unprofiled pass captures `cuGraphLaunch` baseline time (`last_graphed_pass_us`)
    geru_rt::telemetry::set_telemetry_enabled(false);
    let _ = eng.embed_tokens(&toks32, false).unwrap();

    // Unclocked profiled pass
    eng.reset_deep_profiler();
    eng.set_gpu_shader_clock(false);
    let _ = eng.embed_tokens_with_profile(&toks32, false).unwrap();
    let base_gp = eng.gpu_detailed_profile().unwrap().clone();
    assert!(base_gp.roofline.is_some(), "CUDA profile missing GpuRooflineSpec");
    let rf = base_gp.roofline.as_ref().unwrap();
    assert!(rf.peak_int8_tops > 1.0 && rf.peak_mem_bw_gb_s > 50.0);
    assert!(
        base_gp.graph_vs_ungraphed.is_some(),
        "Resident CUDA profile after warm pass should record cuGraphLaunch vs ungraphed delta"
    );
    if base_gp
        .nvml_telemetry
        .as_ref()
        .and_then(|n| n.sm_clock_mhz)
        .is_some()
    {
        let gvu = base_gp.graph_vs_ungraphed.as_ref().unwrap();
        assert!(
            gvu.graphed_sm_clock_mhz.is_some(),
            "Warm graphed pass before telemetry was enabled must capture graphed_sm_clock_mhz"
        );
        assert!(
            gvu.iso_clock_delta_ms.is_some(),
            "graph_vs_ungraphed must compute iso_clock_delta_ms when NVML SM clock is available"
        );
    }
    let mid_q = base_gp
        .sub_stage("14. ffn_mid_quant")
        .expect("sub_stages must contain 14. ffn_mid_quant");
    assert!(
        mid_q.duration_us > 0.0,
        "32t Harrier (n64 SwiGLU + gelu_quant_i8) must attribute non-zero time to 14. ffn_mid_quant (got {:.2} us)",
        mid_q.duration_us
    );

    // Clocked pass verifies all-family %clock64 coverage and `_clk` ISA merge
    eng.reset_deep_profiler();
    eng.set_gpu_shader_clock(true);
    let _ = eng.embed_tokens_with_profile(&toks32, false).unwrap();
    eng.set_gpu_shader_clock(false);
    let clk_gp = eng.gpu_detailed_profile().unwrap();
    let clk_bd = clk_gp
        .shader_clock_breakdown
        .as_ref()
        .expect("Clocked pass must populate shader_clock_breakdown");
    for fam in [
        "rmsnorm_quant_i8",
        "gemv_i8_dp4a_v4",
        "splitk_reduce_pool_norm_l2",
        "gelu_quant_i8",
    ] {
        assert!(
            clk_bd
                .per_kernel
                .iter()
                .any(|k| k.kernel_family == fam && k.total_cycles > 0),
            "Expected non-zero `%clock64` cycles for `{}` in 32t Harrier pass (got {:?})",
            fam,
            clk_bd
                .per_kernel
                .iter()
                .map(|k| (&k.kernel_family, k.total_cycles))
                .collect::<Vec<_>>()
        );
    }
    assert!(
        clk_gp
            .isa_stats
            .iter()
            .any(|s| s.clk_vgpr_count.is_some() && s.clk_occupancy_pct.is_some()),
        "Clocked GpuDetailedProfile must attach clk_vgpr_count / clk_occupancy_pct"
    );
    let cap_2_mb = compute_gpu_streaming_vram_cap_mb(&mut eng, 2, 2);
    drop(eng);

    // Streaming pass verifies NVMe wait + stream_dma CUevent timing
    let mut stream_eng = GeruEngine::open(
        harrier_path,
        EngineConfig {
            num_threads: 4,
            max_vram_mb: Some(cap_2_mb),
            stream_slots: Some(2),
            device: DevicePreference::Cuda,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!stream_eng.gpu_memory_stats().unwrap().is_resident);
    stream_eng.reset_deep_profiler();
    stream_eng.set_gpu_shader_clock(false);
    let _ = stream_eng.embed_tokens_with_profile(&toks32, false).unwrap();
    let sgp = stream_eng.gpu_detailed_profile().unwrap();
    geru_rt::telemetry::set_telemetry_enabled(was_tel);
    assert!(
        sgp.boundary.host_dma_total_us > 0.0,
        "Streaming CUDA profile must record PCIe stream_dma duration (`host_dma_total_us` > 0)"
    );
    assert!(
        sgp.boundary.nvme_wait_total_us >= 0.0,
        "Streaming CUDA profile must track `nvme_wait_total_us`"
    );
}


#[test]
fn test_autohybrid_cugraph_capture_and_replay() {
    let _tel_guard = TelemetryResetGuard::disable();
    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan || geru_rt::gpu::cuda_backend::CudaContext::global().is_err() {
        eprintln!("Skipping AutoHybrid CUgraphExec test (no CUDA backend)");
        return;
    }
    let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("benchmarks/models/harrier-oss-v1-0.6b.geru");
    if !model_path.exists() {
        eprintln!("Skipping AutoHybrid CUgraphExec test ({} missing)", model_path.display());
        return;
    }

    let prompt_a = "Multi-stream AutoHybrid CUgraphExec overlap verification prompt. ".repeat(3);
    let prompt_b = "Distinct sequence length verifies AutoHybrid CUDA graph key partitioning. ".repeat(5);

    let (toks_a, toks_b, ref_a, ref_b) = {
        let mut eng_ref = GeruEngine::open(
            &model_path,
            EngineConfig {
                device: DevicePreference::Cuda,
                ..Default::default()
            },
        )
        .expect("open CUDA resident reference");
        let ta = eng_ref.tokenizer.encode(&prompt_a, true);
        let tb = eng_ref.tokenizer.encode(&prompt_b, true);
        assert_ne!(ta.len(), tb.len(), "test prompts must differ in token length");
        assert!(tb.len() <= 512);
        let (ra, _) = eng_ref.embed_tokens(&ta, false).expect("resident embed A");
        let (rb, _) = eng_ref.embed_tokens(&tb, false).expect("resident embed B");
        (ta, tb, ra, rb)
    };

    let cap_mb = adaptive_harrier_vram_cap_mb_in_test(384);
    let mut eng_hyb = GeruEngine::open(
        &model_path,
        EngineConfig {
            device: DevicePreference::Cuda,
            max_vram_mb: Some(cap_mb),
            ..Default::default()
        },
    )
    .unwrap_or_else(|e| panic!("open CUDA AutoHybrid {cap_mb} MiB: {e:?}"));
    let hyb_stats = eng_hyb.gpu_memory_stats().expect("AutoHybrid stats");
    assert!(!hyb_stats.is_resident);
    assert!(hyb_stats.pinned_layer_count > 0, "expected pinned VRAM layers > 0");
    assert!(
        hyb_stats.pinned_ram_layer_count > 0,
        "expected pinned RAM overflow layers > 0"
    );
    assert_eq!(hyb_stats.nvme_stream_layer_count, 0, "expected pure VRAM+PinnedRAM mode");
    assert!(hyb_stats.stream_slot_count >= 1);

    let (emb_a1, _) = eng_hyb.embed_tokens(&toks_a, false).expect("AutoHybrid A #1");
    let dma1 = eng_hyb.gpu_memory_stats().unwrap().dma_bytes_transferred;
    assert!(dma1 > 0, "AutoHybrid pass must account PCIe DMA bytes");
    if let Some(geru_rt::gpu::GpuEngine::Cuda(ref c)) = eng_hyb.gpu {
        assert_eq!(c.graph_cache_len(), 1);
        assert_eq!(c.graph_cache_captures(), 1);
        assert_eq!(c.graph_cache_hits(), 0);
        assert_eq!(c.last_pass_per_layer_syncs(), 0);
    } else {
        panic!("expected CUDA engine");
    }
    let cos_a1 = cosine_similarity_f32(&emb_a1.fp32, &ref_a.fp32);
    assert!(cos_a1 >= 0.99999, "AutoHybrid A #1 cos vs resident = {cos_a1}");

    let (emb_a2, _) = eng_hyb.embed_tokens(&toks_a, false).expect("AutoHybrid A #2");
    let dma2 = eng_hyb.gpu_memory_stats().unwrap().dma_bytes_transferred;
    assert_eq!(dma2, dma1 * 2, "replay must account identical DMA bytes");
    if let Some(geru_rt::gpu::GpuEngine::Cuda(ref c)) = eng_hyb.gpu {
        assert_eq!(c.graph_cache_len(), 1);
        assert_eq!(c.graph_cache_captures(), 1);
        assert_eq!(c.graph_cache_hits(), 1, "2nd call must hit multi-stream CUgraphExec cache");
        assert_eq!(c.last_pass_per_layer_syncs(), 0);
    }
    let cos_a2 = cosine_similarity_f32(&emb_a2.fp32, &ref_a.fp32);
    assert!(cos_a2 >= 0.99999, "AutoHybrid A #2 cos vs resident = {cos_a2}");
    let replay_delta = emb_a1
        .fp32
        .iter()
        .zip(emb_a2.fp32.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(replay_delta <= 1e-6, "replay delta = {replay_delta}");

    let (emb_b, _) = eng_hyb.embed_tokens(&toks_b, false).expect("AutoHybrid B");
    if let Some(geru_rt::gpu::GpuEngine::Cuda(ref c)) = eng_hyb.gpu {
        assert_eq!(c.graph_cache_len(), 2);
        assert_eq!(c.graph_cache_captures(), 2);
        assert_eq!(c.graph_cache_hits(), 1);
        assert_eq!(c.last_pass_per_layer_syncs(), 0);
    }
    let cos_b = cosine_similarity_f32(&emb_b.fp32, &ref_b.fp32);
    assert!(cos_b >= 0.99999, "AutoHybrid B cos vs resident = {cos_b}");

    // Compare graphed output against an ungraphed profiled run (`collect_profile = true`).
    let was_tel = geru_rt::telemetry::is_telemetry_enabled();
    eng_hyb.reset_deep_profiler();
    let (emb_prof, _, _) = eng_hyb
        .embed_tokens_with_profile(&toks_a, true)
        .expect("AutoHybrid ungraphed profiled A");
    geru_rt::telemetry::set_telemetry_enabled(was_tel);
    let cos_prof_vs_graph = cosine_similarity_f32(&emb_a1.fp32, &emb_prof.fp32);
    assert!(
        cos_prof_vs_graph >= 0.99999,
        "AutoHybrid graphed vs ungraphed cos = {cos_prof_vs_graph}"
    );
}

#[test]
fn test_vram_prefix_cache_cugraph_capture_replay_and_fallback() {
    let _tel_guard = TelemetryResetGuard::disable();
    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan || geru_rt::gpu::cuda_backend::CudaContext::global().is_err() {
        eprintln!("Skipping AutoHybrid VRAM prefix cache test (no CUDA backend)");
        return;
    }
    let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("benchmarks/models/harrier-oss-v1-0.6b.geru");
    if !model_path.exists() {
        eprintln!("Skipping AutoHybrid VRAM prefix cache test ({} missing)", model_path.display());
        return;
    }

    let prefix_1 = "System prompt: analyze CUDA multi-stream overlap and Head-Major KV cache layout.\nContext: ";
    let suffix_1 = "Evaluate graph capture determinism for shared prefix inference.";
    let prefix_2 = "Alternate prompt: inspect quantized transformer matrix throughput.\nQuery: ";
    let suffix_2 = "Compare prefix splice accuracy against uncached execution.";

    let (full_emb_1, full_emb_2, vram_sfx_1) = {
        let mut eng = GeruEngine::open(
            &model_path,
            EngineConfig {
                device: DevicePreference::Cuda,
                ..Default::default()
            },
        )
        .expect("open CUDA resident engine");

        let add_eos = eng.tokenizer.add_eos_token
            || eng.model.hyperparams.pooling_type == geru_rt::PoolingType::LastToken;

        let pfx1 = eng.build_prefix_cache(prefix_1).expect("build prefix_1");
        let id1 = match eng.gpu.as_ref().unwrap() {
            geru_rt::gpu::GpuEngine::Cuda(c) => {
                assert!(c.vram_prefix_cache_bytes() > 0, "VRAM prefix cache must allocate device bytes");
                c.vram_prefix_cache_id().expect("vram_prefix_cache_id should be Some")
            }
            _ => panic!("expected CUDA engine"),
        };

        let sfx1_toks = eng.tokenizer.encode(suffix_1, add_eos);
        let mut full_toks_1 = pfx1.prefix_token_ids.clone();
        full_toks_1.extend_from_slice(&sfx1_toks);
        let (f1, _) = eng.embed_tokens(&full_toks_1, false).expect("full uncached pass 1");

        let (before_len, before_cap, before_hits) = match eng.gpu.as_ref().unwrap() {
            geru_rt::gpu::GpuEngine::Cuda(c) => {
                (c.graph_cache_len(), c.graph_cache_captures(), c.graph_cache_hits())
            }
            _ => unreachable!(),
        };

        let (s1_a, _) = eng
            .embed_with_prefix_cache(&pfx1, suffix_1)
            .expect("prefix suffix 1 #1");
        match eng.gpu.as_ref().unwrap() {
            geru_rt::gpu::GpuEngine::Cuda(c) => {
                assert_eq!(c.graph_cache_len(), before_len + 1);
                assert_eq!(c.graph_cache_captures(), before_cap + 1);
                assert_eq!(c.graph_cache_hits(), before_hits);
                assert_eq!(c.last_pass_per_layer_syncs(), 0, "VRAM prefix path must not sync per layer");
            }
            _ => unreachable!(),
        }
        let cos1_a = cosine_similarity_f32(&s1_a.fp32, &f1.fp32);
        assert!(cos1_a >= 0.9995, "Harrier 28L VRAM prefix suffix 1 #1 cos = {cos1_a}");

        let (s1_b, _) = eng
            .embed_with_prefix_cache(&pfx1, suffix_1)
            .expect("prefix suffix 1 #2");
        match eng.gpu.as_ref().unwrap() {
            geru_rt::gpu::GpuEngine::Cuda(c) => {
                assert_eq!(c.graph_cache_len(), before_len + 1);
                assert_eq!(c.graph_cache_captures(), before_cap + 1);
                assert_eq!(c.graph_cache_hits(), before_hits + 1, "2nd suffix call must hit CUgraphExec");
                assert_eq!(c.last_pass_per_layer_syncs(), 0);
            }
            _ => unreachable!(),
        }
        let cos1_b = cosine_similarity_f32(&s1_b.fp32, &f1.fp32);
        assert!(cos1_b >= 0.9995, "Harrier 28L VRAM prefix suffix 1 #2 cos = {cos1_b}");
        let replay_delta = s1_a
            .fp32
            .iter()
            .zip(s1_b.fp32.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(replay_delta <= 1e-6, "prefix CUgraphExec replay delta = {replay_delta}");

        // Rebuilding prefix cache must increment cache ID and invalidate stale graph cache entries.
        let pfx2 = eng.build_prefix_cache(prefix_2).expect("build prefix_2");
        let id2 = match eng.gpu.as_ref().unwrap() {
            geru_rt::gpu::GpuEngine::Cuda(c) => {
                assert_eq!(c.graph_cache_len(), 0, "rebuild must invalidate stale graph_cache");
                c.vram_prefix_cache_id().expect("id2")
            }
            _ => unreachable!(),
        };
        assert!(id2 > id1, "expected monotonic prefix_cache_id ({id2} > {id1})");

        let mut full_toks_2 = pfx2.prefix_token_ids.clone();
        full_toks_2.extend_from_slice(&eng.tokenizer.encode(suffix_2, add_eos));
        let (f2, _) = eng.embed_tokens(&full_toks_2, false).expect("full uncached pass 2");
        let (b2_len, b2_cap, b2_hits) = match eng.gpu.as_ref().unwrap() {
            geru_rt::gpu::GpuEngine::Cuda(c) => {
                (c.graph_cache_len(), c.graph_cache_captures(), c.graph_cache_hits())
            }
            _ => unreachable!(),
        };
        let (s2_a, _) = eng.embed_with_prefix_cache(&pfx2, suffix_2).expect("prefix suffix 2 #1");
        let (s2_b, _) = eng.embed_with_prefix_cache(&pfx2, suffix_2).expect("prefix suffix 2 #2");
        match eng.gpu.as_ref().unwrap() {
            geru_rt::gpu::GpuEngine::Cuda(c) => {
                assert_eq!(c.graph_cache_len(), b2_len + 1);
                assert_eq!(c.graph_cache_captures(), b2_cap + 1);
                assert_eq!(c.graph_cache_hits(), b2_hits + 1);
                assert_eq!(c.last_pass_per_layer_syncs(), 0);
            }
            _ => unreachable!(),
        }
        let cos2_a = cosine_similarity_f32(&s2_a.fp32, &f2.fp32);
        let cos2_b = cosine_similarity_f32(&s2_b.fp32, &f2.fp32);
        assert!(cos2_a >= 0.9995, "Harrier 28L VRAM prefix suffix 2 #1 cos = {cos2_a}");
        assert!(cos2_b >= 0.9995, "Harrier 28L VRAM prefix suffix 2 #2 cos = {cos2_b}");

        // Switching back to an earlier PinnedPrefixKvCache must lazily refresh VRAM and avoid stale graph hits.
        let (s1_rebind, _) = eng
            .embed_with_prefix_cache(&pfx1, suffix_1)
            .expect("rebind pfx1");
        match eng.gpu.as_ref().unwrap() {
            geru_rt::gpu::GpuEngine::Cuda(c) => {
                let id3 = c.vram_prefix_cache_id().expect("id3");
                assert!(id3 > id2, "rebind must bump cache id ({id3} > {id2})");
                assert_eq!(c.last_pass_per_layer_syncs(), 0);
            }
            _ => unreachable!(),
        }
        let cos_rebind = cosine_similarity_f32(&s1_rebind.fp32, &f1.fp32);
        assert!(cos_rebind >= 0.9995, "rebind pfx1 cos = {cos_rebind}");

        (f1, f2, s1_a)
    };

    // AutoHybrid + VRAM prefix cache + CUgraphExec replay.
    // Probe a feasible AutoHybrid cap (`!is_resident`) with enough layer-boundary slack for VRAM prefix cache
    // regardless of driver context size (e.g., 96 MiB on Windows vs 256 MiB on Linux CUDA 13.2).
    let base_cap_mb = adaptive_harrier_vram_cap_mb_in_test(384);
    let start_cap_mb = if base_cap_mb > 384 { base_cap_mb + 128 } else { base_cap_mb };
    let mut cap_mb = start_cap_mb;
    let mut found_hyb = None;
    for step in 0..=16u64 {
        let cand_mb = start_cap_mb + step * 4;
        let mut cand = GeruEngine::open(
            &model_path,
            EngineConfig {
                device: DevicePreference::Cuda,
                max_vram_mb: Some(cand_mb),
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("open AutoHybrid {cand_mb} MiB for prefix cache: {e:?}"));
        let is_hyb = cand
            .gpu_memory_stats()
            .is_some_and(|s| !s.is_resident && s.pinned_layer_count < 28);
        if !is_hyb {
            break;
        }
        let pfx_h = cand.build_prefix_cache(prefix_2).expect("AutoHybrid prefix_2");
        let has_vram_pfx = matches!(
            cand.gpu.as_ref(),
            Some(geru_rt::gpu::GpuEngine::Cuda(c)) if c.vram_prefix_cache_id().is_some()
        );
        if has_vram_pfx {
            cap_mb = cand_mb;
            found_hyb = Some((cand, pfx_h));
            break;
        }
    }
    {
        let (mut eng_hyb, pfx_h) = found_hyb.unwrap_or_else(|| {
            panic!(
                "no AutoHybrid cap in [{start_cap_mb}..={}] MiB fit VRAM prefix cache",
                start_cap_mb + 64
            )
        });
        if let Some(geru_rt::gpu::GpuEngine::Cuda(ref c)) = eng_hyb.gpu {
            assert!(c.vram_prefix_cache_id().is_some());
        }
        let (sh1, _) = eng_hyb.embed_with_prefix_cache(&pfx_h, suffix_2).expect("hyb suffix 1");
        let (sh2, _) = eng_hyb.embed_with_prefix_cache(&pfx_h, suffix_2).expect("hyb suffix 2");
        if let Some(geru_rt::gpu::GpuEngine::Cuda(ref c)) = eng_hyb.gpu {
            assert_eq!(c.graph_cache_captures(), 1);
            assert_eq!(c.graph_cache_hits(), 1);
            assert_eq!(c.last_pass_per_layer_syncs(), 0);
        }
        let cos_hyb1 = cosine_similarity_f32(&sh1.fp32, &full_emb_2.fp32);
        let cos_hyb2 = cosine_similarity_f32(&sh2.fp32, &full_emb_2.fp32);
        assert!(cos_hyb1 >= 0.9995, "hyb suffix 1 cos = {cos_hyb1}");
        assert!(cos_hyb2 >= 0.9995, "hyb suffix 2 cos = {cos_hyb2}");
    }

    // Tight VRAM budget rejects impossible cap cleanly, then opens with a minimal feasible tight cap
    // so VRAM prefix allocation declines and exercises the host fallback path.
    {
        let err_impossible = GeruEngine::open(
            &model_path,
            EngineConfig {
                device: DevicePreference::Cuda,
                max_vram_mb: Some(1),
                ..Default::default()
            },
        );
        assert!(
            err_impossible.is_err(),
            "impossible max_vram_mb=1 must be rejected cleanly"
        );

        let mut lo = 64u64;
        let mut hi = cap_mb;
        while lo < hi {
            let mid = (lo + hi) / 2;
            let probe = GeruEngine::open(
                &model_path,
                EngineConfig {
                    device: DevicePreference::Cuda,
                    max_vram_mb: Some(mid),
                    ..Default::default()
                },
            );
            if probe.is_ok() {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        // Add 4 MiB slack for dynamic RoPE table expansion at 4096t while keeping total headroom < (cap/16).
        let tight_cap_mb = lo + 4;
        let mut eng_tight = GeruEngine::open(
            &model_path,
            EngineConfig {
                device: DevicePreference::Cuda,
                max_vram_mb: Some(tight_cap_mb),
                ..Default::default()
            },
        )
        .expect("open minimal feasible tight VRAM AutoHybrid engine");
        // Grow scratch up to reserve_tokens so allocated VRAM consumes reserved non_layer_vram.
        let warm_toks = vec![100u32; 4096];
        let _ = eng_tight
            .embed_tokens(&warm_toks, false)
            .expect("tight budget 4096t scratch warm");
        let pfx_tight = eng_tight
            .build_prefix_cache(prefix_1)
            .expect("tight fallback build_prefix_cache");
        if let Some(geru_rt::gpu::GpuEngine::Cuda(ref c)) = eng_tight.gpu {
            assert!(
                c.vram_prefix_cache_id().is_none(),
                "tight VRAM budget must decline VRAM prefix alloc"
            );
            assert_eq!(c.vram_prefix_cache_bytes(), 0);
        }
        let (s_tight, _) = eng_tight
            .embed_with_prefix_cache(&pfx_tight, suffix_1)
            .expect("tight fallback embed_with_prefix_cache");
        if let Some(geru_rt::gpu::GpuEngine::Cuda(ref c)) = eng_tight.gpu {
            assert!(
                c.last_pass_per_layer_syncs() > 0,
                "host fallback must exercise Branch 4 sync path"
            );
        }
        let cos_tight = cosine_similarity_f32(&s_tight.fp32, &full_emb_1.fp32);
        let cos_tight_vs_vram = cosine_similarity_f32(&s_tight.fp32, &vram_sfx_1.fp32);
        assert!(cos_tight >= 0.9995, "tight fallback cos vs full = {cos_tight}");
        assert!(
            cos_tight_vs_vram >= 0.999999,
            "VRAM prefix vs host fallback cos = {cos_tight_vs_vram}"
        );
    }

    // Also verify shallow 3-layer causal container clears >= 0.99999 vs full [prefix; suffix].
    {
        let syn_path = temp_test_path("syn_prefix_cache");
        build_synthetic_geru_v2_container(&syn_path, 3);
        let mut eng_syn = GeruEngine::open(
            &syn_path,
            EngineConfig {
                device: DevicePreference::Cuda,
                ..Default::default()
            },
        )
        .expect("open synthetic v2 CUDA");
        let add_eos_syn = eng_syn.tokenizer.add_eos_token
            || eng_syn.model.hyperparams.pooling_type == geru_rt::PoolingType::LastToken;
        let syn_pfx_txt = "Hello world CUDA PTX prefix splice ";
        let syn_sfx_txt = "suffix tokens verify parity";
        let syn_pfx = eng_syn.build_prefix_cache(syn_pfx_txt).expect("syn build_prefix");
        let mut syn_full_toks = syn_pfx.prefix_token_ids.clone();
        syn_full_toks.extend_from_slice(&eng_syn.tokenizer.encode(syn_sfx_txt, add_eos_syn));
        let (syn_full, _) = eng_syn.embed_tokens(&syn_full_toks, false).expect("syn full");
        let (syn_sfx1, _) = eng_syn.embed_with_prefix_cache(&syn_pfx, syn_sfx_txt).expect("syn sfx1");
        let (syn_sfx2, _) = eng_syn.embed_with_prefix_cache(&syn_pfx, syn_sfx_txt).expect("syn sfx2");
        if let Some(geru_rt::gpu::GpuEngine::Cuda(ref c)) = eng_syn.gpu {
            assert_eq!(c.last_pass_per_layer_syncs(), 0);
            assert!(c.graph_cache_hits() >= 1);
        }
        let cos_syn1 = cosine_similarity_f32(&syn_sfx1.fp32, &syn_full.fp32);
        let cos_syn2 = cosine_similarity_f32(&syn_sfx2.fp32, &syn_full.fp32);
        eprintln!("syn 3L prefix cos1={:.8} cos2={:.8}", cos_syn1, cos_syn2);
        assert!(cos_syn1 >= 0.99999, "3L synthetic prefix cos1 = {cos_syn1}");
        assert!(cos_syn2 >= 0.99999, "3L synthetic prefix cos2 = {cos_syn2}");
    }
}

#[test]
fn test_cuda_fused_qkv_g128_and_mixed() {
    use geru_rt::gpu::cuda_sys::{
        CUDA_SUCCESS, CU_CTX_SCHED_AUTO, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
        CU_FUNC_ATTRIBUTE_NUM_REGS, CudaApi,
    };
    use geru_rt::gpu::ptx_kernels::{
        GEMM_I8_TC_M64_CFG, GEMM_QKV_I8_TC_M16_CFG, GEMM_QKV_I8_TC_M32N64_CFG,
        GEMM_QKV_I8_TC_M64_CFG, generate_full_ptx,
    };
    use geru_rt::quant::f32_to_f16;
    use std::ffi::c_void;
    use std::ptr;

    let api = match CudaApi::load() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("Skipping fused QKV g128 test (no nvcuda): {}", e);
            return;
        }
    };
    assert_eq!(unsafe { (api.cu_init)(0) }, CUDA_SUCCESS);
    let mut dev_count = 0i32;
    api.check(unsafe { (api.cu_device_get_count)(&mut dev_count) }, "cnt").unwrap();
    if dev_count <= 0 {
        return;
    }
    let mut dev = 0i32;
    api.check(unsafe { (api.cu_device_get)(&mut dev, 0) }, "dev").unwrap();
    let cc_maj = api.device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).unwrap();
    let cc_min = api.device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).unwrap();
    let mut ctx: geru_rt::gpu::cuda_sys::CUcontext = ptr::null_mut();
    api.check(unsafe { (api.cu_ctx_create)(&mut ctx, CU_CTX_SCHED_AUTO, dev) }, "ctx").unwrap();

    struct G<'a> {
        api: &'a CudaApi,
        ctx: geru_rt::gpu::cuda_sys::CUcontext,
        module: geru_rt::gpu::cuda_sys::CUmodule,
        allocs: Vec<u64>,
    }
    impl<'a> Drop for G<'a> {
        fn drop(&mut self) {
            unsafe {
                for p in self.allocs.drain(..) {
                    if p != 0 {
                        let _ = (self.api.cu_mem_free)(p);
                    }
                }
                if !self.module.is_null() {
                    let _ = (self.api.cu_module_unload)(self.module);
                }
                if !self.ctx.is_null() {
                    let _ = (self.api.cu_ctx_destroy)(self.ctx);
                }
            }
        }
    }
    let mut g = G { api: &api, ctx, module: ptr::null_mut(), allocs: Vec::new() };
    let arch_prof = geru_rt::gpu::ptx_kernels::CudaArchProfile::for_cc(cc_maj, cc_min);
    let ptx = generate_full_ptx(&arch_prof);
    let (module, _, err_log) = api.load_ptx_module(&ptx).unwrap();
    assert!(err_log.is_empty(), "PTX err_log: {}", err_log);
    g.module = module;

    let get_fn = |name: &str, max_regs: Option<i32>| {
        let cname = std::ffi::CString::new(name).unwrap();
        let mut func: geru_rt::gpu::cuda_sys::CUfunction = ptr::null_mut();
        api.check(unsafe { (api.cu_module_get_function)(&mut func, module, cname.as_ptr()) }, name).unwrap();
        let regs = api.func_attribute(func, CU_FUNC_ATTRIBUTE_NUM_REGS).unwrap();
        let spill = api.func_attribute(func, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES).unwrap();
        assert_eq!(spill, 0, "{} spilled {}B", name, spill);
        if let Some(lim) = max_regs {
            assert!(regs <= lim, "{} regs {} > {}", name, regs, lim);
        }
        eprintln!("  fused QKV g128 kernel {:26}: regs={:3}, spill={}B", name, regs, spill);
        func
    };
    let f_qkv_m64 = get_fn(GEMM_QKV_I8_TC_M64_CFG.name, Some(126));
    let f_qkv_m32n64 = get_fn(GEMM_QKV_I8_TC_M32N64_CFG.name, None);
    let f_qkv_m16 = get_fn(GEMM_QKV_I8_TC_M16_CFG.name, None);
    let f_qkv_v4 = get_fn("gemv_qkv_i8_dp4a_v4", None);
    let f_gemm_m64 = get_fn(GEMM_I8_TC_M64_CFG.name, Some(126));
    let f_gemv_v4 = get_fn("gemv_i8_dp4a_v4", None);

    let alloc_up = |g: &mut G, bytes: &[u8]| -> u64 {
        let mut d = 0u64;
        api.check(unsafe { (api.cu_mem_alloc)(&mut d, bytes.len().max(256)) }, "alloc").unwrap();
        g.allocs.push(d);
        api.check(unsafe { (api.cu_memcpy_htod_async)(d, bytes.as_ptr() as *const c_void, bytes.len(), ptr::null_mut()) }, "htod").unwrap();
        d
    };
    let alloc_zero = |g: &mut G, len: usize| -> u64 {
        let mut d = 0u64;
        api.check(unsafe { (api.cu_mem_alloc)(&mut d, len.max(256)) }, "allocz").unwrap();
        g.allocs.push(d);
        api.check(unsafe { (api.cu_memset_d32_async)(d, 0, len.div_ceil(4), ptr::null_mut()) }, "zero").unwrap();
        d
    };
    let dl_f32 = |d: u64, count: usize| -> Vec<f32> {
        let mut b = vec![0u8; count * 4];
        api.check(unsafe { (api.cu_memcpy_dtoh_async)(b.as_mut_ptr() as *mut c_void, d, b.len(), ptr::null_mut()) }, "d2h").unwrap();
        api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "sync").unwrap();
        b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    };

    let make_row_w = |n: usize, k: usize, salt: usize| -> Vec<u8> {
        let tst = 64 + (k / 32) * 512;
        let mut raw = vec![0u8; (n / 16) * tst];
        for nt in 0..(n / 16) {
            let b0 = nt * tst;
            for r16 in 0..16 {
                let r = nt * 16 + r16;
                let sc = 0.011 + ((r * 13 + salt) % 29) as f32 * 0.0017;
                raw[b0 + r16 * 4..b0 + r16 * 4 + 4].copy_from_slice(&sc.to_le_bytes());
                for blk in 0..(k / 32) {
                    for kk in 0..32 {
                        let c = blk * 32 + kk;
                        raw[b0 + 64 + blk * 512 + r16 * 32 + kk] =
                            ((((r * 17 + c * 7 + salt) % 115) as i32 - 57) as i8) as u8;
                    }
                }
            }
        }
        raw
    };
    let make_g128_w = |n: usize, k: usize, salt: usize| -> Vec<u8> {
        let kg = k / 128;
        let mut raw = vec![0u8; (n / 16) * kg * 2080];
        for nt in 0..(n / 16) {
            for g_idx in 0..kg {
                let b0 = (nt * kg + g_idx) * 2080;
                for r16 in 0..16 {
                    let r = nt * 16 + r16;
                    let h = f32_to_f16(0.012 + ((r * 5 + g_idx * 13 + salt) % 17) as f32 * 0.002);
                    raw[b0 + r16 * 2..b0 + r16 * 2 + 2].copy_from_slice(&h.to_le_bytes());
                    for blk in 0..4 {
                        for kk in 0..32 {
                            raw[b0 + 32 + blk * 512 + r16 * 32 + kk] =
                                ((((r * 19 + g_idx * 29 + (blk * 32 + kk) * 5 + salt) % 109) as i32 - 54) as i8) as u8;
                        }
                    }
                }
            }
        }
        raw
    };
    let make_x_g128 = |m: usize, k: usize, act_row: bool| -> Vec<u8> {
        let n_grps = if act_row { 1 } else { k / 128 };
        let q_bytes = m * k;
        let sc_off = q_bytes.div_ceil(256) * 256;
        let mut raw = vec![0u8; sc_off + m * n_grps * 4];
        for r in 0..m {
            for gg in 0..n_grps {
                let sc = 0.017 + ((r * 11 + gg * 7) % 23) as f32 * 0.0019;
                let o = sc_off + (r * n_grps + gg) * 4;
                raw[o..o + 4].copy_from_slice(&sc.to_le_bytes());
            }
            for c in 0..k {
                raw[r * k + c] = ((((r * 23 + c * 5) % 119) as i32 - 59) as i8) as u8;
            }
        }
        raw
    };

    let (k, nq, nk, nv) = (256usize, 256usize, 128usize, 128usize);
    let d_wq_g = alloc_up(&mut g, &make_g128_w(nq, k, 3));
    let d_wk_g = alloc_up(&mut g, &make_g128_w(nk, k, 11));
    let d_wv_g = alloc_up(&mut g, &make_g128_w(nv, k, 19));
    let d_wq_r = alloc_up(&mut g, &make_row_w(nq, k, 29));
    let make_bias = |n: usize, s: usize| -> Vec<u8> {
        (0..n).flat_map(|i| (((i * 7 + s) % 13) as f32 * 0.03 - 0.15).to_le_bytes()).collect()
    };
    let d_bq = alloc_up(&mut g, &make_bias(nq, 1));
    let d_bk = alloc_up(&mut g, &make_bias(nk, 2));
    let d_bv = alloc_up(&mut g, &make_bias(nv, 3));

    for &(m, f_qkv, bm, bn, thr, is_v4, mixed, act_row) in &[
        (72usize, f_qkv_m64, GEMM_QKV_I8_TC_M64_CFG.bm, GEMM_QKV_I8_TC_M64_CFG.bn, GEMM_QKV_I8_TC_M64_CFG.threads(), false, false, false),
        (72usize, f_qkv_m64, GEMM_QKV_I8_TC_M64_CFG.bm, GEMM_QKV_I8_TC_M64_CFG.bn, GEMM_QKV_I8_TC_M64_CFG.threads(), false, true, false),
        (29usize, f_qkv_m32n64, GEMM_QKV_I8_TC_M32N64_CFG.bm, GEMM_QKV_I8_TC_M32N64_CFG.bn, GEMM_QKV_I8_TC_M32N64_CFG.threads(), false, false, false),
        (13usize, f_qkv_m16, GEMM_QKV_I8_TC_M16_CFG.bm, GEMM_QKV_I8_TC_M16_CFG.bn, GEMM_QKV_I8_TC_M16_CFG.threads(), false, true, true),
        (3usize, f_qkv_v4, 1, 16, 64, true, false, false),
        (1usize, f_qkv_v4, 1, 16, 64, true, true, true),
    ] {
        let d_x = alloc_up(&mut g, &make_x_g128(m, k, act_row));
        let d_oq = alloc_zero(&mut g, m * nq * 4);
        let d_ok = alloc_zero(&mut g, m * nk * 4);
        let d_ov = alloc_zero(&mut g, m * nv * 4);
        let wq = if mixed { d_wq_r } else { d_wq_g };
        let qkv_flags = (if act_row { 1u32 } else { 0u32 })
            | (if !mixed { 8u32 } else { 0u32 })
            | 16u32
            | 32u32;
        let qkv_gx = (nq as u32).div_ceil(bn) + (nk as u32).div_ceil(bn) + (nv as u32).div_ceil(bn);
        let gy = if is_v4 { 1 } else { (m as u32).div_ceil(bm) };
        {
            let mut p = (
                wq, d_wk_g, d_wv_g, d_x, d_bq, d_bk, d_bv, d_oq, d_ok, d_ov,
                m as u32, nq as u32, nk as u32, nv as u32, k as u32, qkv_flags,
            );
            let mut prm: [*mut c_void; 16] = [
                &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void,
                &mut p.2 as *mut _ as *mut c_void, &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
                &mut p.8 as *mut _ as *mut c_void, &mut p.9 as *mut _ as *mut c_void,
                &mut p.10 as *mut _ as *mut c_void, &mut p.11 as *mut _ as *mut c_void,
                &mut p.12 as *mut _ as *mut c_void, &mut p.13 as *mut _ as *mut c_void,
                &mut p.14 as *mut _ as *mut c_void, &mut p.15 as *mut _ as *mut c_void,
            ];
            api.check(unsafe {
                (api.cu_launch_kernel)(f_qkv, qkv_gx, gy, 1, thr, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut())
            }, "fused_qkv").unwrap();
        }
        // Reference 3 separate GEMM/GEMV launches
        let d_rq = alloc_zero(&mut g, m * nq * 4);
        let d_rk = alloc_zero(&mut g, m * nk * 4);
        let d_rv = alloc_zero(&mut g, m * nv * 4);
        for &(wp, bp, op, np, is_g) in &[
            (wq, d_bq, d_rq, nq, !mixed),
            (d_wk_g, d_bk, d_rk, nk, true),
            (d_wv_g, d_bv, d_rv, nv, true),
        ] {
            let mut gflags = if act_row { 32u32 } else { 0u32 };
            if is_g {
                gflags |= 16u32;
            }
            let mut p = (wp, d_x, bp, op, m as u32, np as u32, k as u32, gflags, 0u64);
            if is_v4 {
                let mut prm: [*mut c_void; 9] = [
                    &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void,
                    &mut p.2 as *mut _ as *mut c_void, &mut p.3 as *mut _ as *mut c_void,
                    &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
                    &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
                    &mut p.8 as *mut _ as *mut c_void,
                ];
                api.check(unsafe {
                    (api.cu_launch_kernel)(f_gemv_v4, (np as u32).div_ceil(16), 1, 1, 64, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut())
                }, "ref_gemv_v4").unwrap();
            } else {
                let mut prm: [*mut c_void; 8] = [
                    &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void,
                    &mut p.2 as *mut _ as *mut c_void, &mut p.3 as *mut _ as *mut c_void,
                    &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
                    &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
                ];
                api.check(unsafe {
                    (api.cu_launch_kernel)(f_gemm_m64, (np as u32).div_ceil(GEMM_I8_TC_M64_CFG.bn), (m as u32).div_ceil(GEMM_I8_TC_M64_CFG.bm), 1, GEMM_I8_TC_M64_CFG.threads(), 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut())
                }, "ref_gemm").unwrap();
            }
        }
        for (tag, d_got, d_ref, n_part) in [("Q", d_oq, d_rq, nq), ("K", d_ok, d_rk, nk), ("V", d_ov, d_rv, nv)] {
            let got = dl_f32(d_got, m * n_part);
            let exp = dl_f32(d_ref, m * n_part);
            let cos = cosine_similarity_f32(&got, &exp);
            let max_d = got.iter().zip(exp.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(cos >= 0.99999 && max_d < 1e-4, "m={} mixed={} row={} {}: cos={} diff={}", m, mixed, act_row, tag, cos, max_d);
        }
    }

    // Verify Nq=0 (K+V fused only, e.g. L-1) on gemv_qkv_i8_dp4a_v4 and gemm_qkv_i8_tc_m64
    for &(m, f_kv, bm, bn, thr, is_v4) in &[
        (3usize, f_qkv_v4, 1u32, 16u32, 64u32, true),
        (36usize, f_qkv_m64, GEMM_QKV_I8_TC_M64_CFG.bm, GEMM_QKV_I8_TC_M64_CFG.bn, GEMM_QKV_I8_TC_M64_CFG.threads(), false),
    ] {
        let d_x = alloc_up(&mut g, &make_x_g128(m, k, false));
        let d_ok = alloc_zero(&mut g, m * nk * 4);
        let d_ov = alloc_zero(&mut g, m * nv * 4);
        let gx = (nk as u32).div_ceil(bn) + (nv as u32).div_ceil(bn);
        let gy = if is_v4 { 1 } else { (m as u32).div_ceil(bm) };
        let mut p = (d_wk_g, d_wk_g, d_wv_g, d_x, 0u64, d_bk, d_bv, 0u64, d_ok, d_ov, m as u32, 0u32, nk as u32, nv as u32, k as u32, 16u32 | 32u32);
        let mut prm: [*mut c_void; 16] = [
            &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void,
            &mut p.2 as *mut _ as *mut c_void, &mut p.3 as *mut _ as *mut c_void,
            &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
            &mut p.8 as *mut _ as *mut c_void, &mut p.9 as *mut _ as *mut c_void,
            &mut p.10 as *mut _ as *mut c_void, &mut p.11 as *mut _ as *mut c_void,
            &mut p.12 as *mut _ as *mut c_void, &mut p.13 as *mut _ as *mut c_void,
            &mut p.14 as *mut _ as *mut c_void, &mut p.15 as *mut _ as *mut c_void,
        ];
        api.check(unsafe {
            (api.cu_launch_kernel)(f_kv, gx, gy, 1, thr, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut())
        }, "fused_kv_g128").unwrap();
        let d_rk = alloc_zero(&mut g, m * nk * 4);
        let d_rv = alloc_zero(&mut g, m * nv * 4);
        for &(wp, bp, op, np) in &[(d_wk_g, d_bk, d_rk, nk), (d_wv_g, d_bv, d_rv, nv)] {
            let mut p2 = (wp, d_x, bp, op, m as u32, np as u32, k as u32, 16u32, 0u64);
            if is_v4 {
                let mut prm2: [*mut c_void; 9] = [
                    &mut p2.0 as *mut _ as *mut c_void, &mut p2.1 as *mut _ as *mut c_void,
                    &mut p2.2 as *mut _ as *mut c_void, &mut p2.3 as *mut _ as *mut c_void,
                    &mut p2.4 as *mut _ as *mut c_void, &mut p2.5 as *mut _ as *mut c_void,
                    &mut p2.6 as *mut _ as *mut c_void, &mut p2.7 as *mut _ as *mut c_void,
                    &mut p2.8 as *mut _ as *mut c_void,
                ];
                api.check(unsafe {
                    (api.cu_launch_kernel)(f_gemv_v4, (np as u32).div_ceil(16), 1, 1, 64, 1, 1, 0, ptr::null_mut(), prm2.as_mut_ptr(), ptr::null_mut())
                }, "ref_kv_v4").unwrap();
            } else {
                let mut prm2: [*mut c_void; 8] = [
                    &mut p2.0 as *mut _ as *mut c_void, &mut p2.1 as *mut _ as *mut c_void,
                    &mut p2.2 as *mut _ as *mut c_void, &mut p2.3 as *mut _ as *mut c_void,
                    &mut p2.4 as *mut _ as *mut c_void, &mut p2.5 as *mut _ as *mut c_void,
                    &mut p2.6 as *mut _ as *mut c_void, &mut p2.7 as *mut _ as *mut c_void,
                ];
                api.check(unsafe {
                    (api.cu_launch_kernel)(f_gemm_m64, (np as u32).div_ceil(GEMM_I8_TC_M64_CFG.bn), (m as u32).div_ceil(GEMM_I8_TC_M64_CFG.bm), 1, GEMM_I8_TC_M64_CFG.threads(), 1, 1, 0, ptr::null_mut(), prm2.as_mut_ptr(), ptr::null_mut())
                }, "ref_kv").unwrap();
            }
        }
        for (tag, d_got, d_ref, n_part) in [("K", d_ok, d_rk, nk), ("V", d_ov, d_rv, nv)] {
            let cos = cosine_similarity_f32(&dl_f32(d_got, m * n_part), &dl_f32(d_ref, m * n_part));
            assert!(cos >= 0.99999, "Nq=0 m={} {}: cos={}", m, tag, cos);
        }
    }
}

#[test]
fn test_cuda_l1_cls_m1_and_unified_prep() {
    use geru_rt::gpu::cuda_sys::{
        CUDA_SUCCESS, CU_CTX_SCHED_AUTO, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
        CudaApi,
    };
    use geru_rt::gpu::ptx_kernels::{CUDA_QKV_PREP_THREADS, generate_full_ptx};
    use std::ffi::c_void;
    use std::ptr;

    let api = match CudaApi::load() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("Skipping L-1 Cls M=1 / unified prep test (no nvcuda): {}", e);
            return;
        }
    };
    assert_eq!(unsafe { (api.cu_init)(0) }, CUDA_SUCCESS);
    let mut dev_count = 0i32;
    api.check(unsafe { (api.cu_device_get_count)(&mut dev_count) }, "cnt").unwrap();
    if dev_count <= 0 {
        return;
    }

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));

    // 1. End-to-end 3-layer causal PoolingType::Cls parity: GPU Cls M=1 vs CPU reference
    if !want_vulkan {
        let cls_path = temp_test_path("l1_cls_m1");
        build_synthetic_geru_v2_container_with_pooling(&cls_path, 3, "cls");
        let mut gpu_eng = GeruEngine::open(
            &cls_path,
            EngineConfig {
                device: DevicePreference::Cuda,
                ..Default::default()
            },
        )
        .expect("open cls CUDA");
        let mut cpu_eng = GeruEngine::open(
            &cls_path,
            EngineConfig {
                device: DevicePreference::Cpu,
                ..Default::default()
            },
        )
        .expect("open cls CPU");
        let toks: Vec<u32> = (0..24).map(|i| 10 + ((i * 17) % 240) as u32).collect();
        let (gpu_emb, _, _) = gpu_eng.embed_tokens_with_profile(&toks, false).expect("cls gpu");
        let (cpu_emb, _) = cpu_eng.embed_tokens(&toks, false).expect("cls cpu");
        let cos = cosine_similarity_f32(&gpu_emb.fp32, &cpu_emb.fp32);
        eprintln!("  Cls M=1 synthetic 3L cos_vs_cpu={:.8}", cos);
        assert!(cos >= 0.9995, "Cls M=1 GPU vs CPU cos={cos}");
    }

    // 2. Direct kernel parity: gemv_i8_dp4a_v4 with p_x_sc_ptr != 0 + unified qkv_prep_hm_pack (flags & 32)
    let mut dev = 0i32;
    api.check(unsafe { (api.cu_device_get)(&mut dev, 0) }, "dev").unwrap();
    let cc_maj = api.device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).unwrap();
    let cc_min = api.device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).unwrap();
    let mut ctx: geru_rt::gpu::cuda_sys::CUcontext = ptr::null_mut();
    api.check(unsafe { (api.cu_ctx_create)(&mut ctx, CU_CTX_SCHED_AUTO, dev) }, "ctx").unwrap();
    struct G<'a> {
        api: &'a CudaApi,
        ctx: geru_rt::gpu::cuda_sys::CUcontext,
        module: geru_rt::gpu::cuda_sys::CUmodule,
        allocs: Vec<u64>,
    }
    impl<'a> Drop for G<'a> {
        fn drop(&mut self) {
            unsafe {
                for p in self.allocs.drain(..) {
                    if p != 0 {
                        let _ = (self.api.cu_mem_free)(p);
                    }
                }
                if !self.module.is_null() {
                    let _ = (self.api.cu_module_unload)(self.module);
                }
                if !self.ctx.is_null() {
                    let _ = (self.api.cu_ctx_destroy)(self.ctx);
                }
            }
        }
    }
    let mut g = G { api: &api, ctx, module: ptr::null_mut(), allocs: Vec::new() };
    let arch_prof = geru_rt::gpu::ptx_kernels::CudaArchProfile::for_cc(cc_maj, cc_min);
    let ptx = generate_full_ptx(&arch_prof);
    let (module, _, err_log) = api.load_ptx_module(&ptx).unwrap();
    assert!(err_log.is_empty(), "PTX err_log: {}", err_log);
    g.module = module;

    let get_fn = |name: &str| {
        let cname = std::ffi::CString::new(name).unwrap();
        let mut func: geru_rt::gpu::cuda_sys::CUfunction = ptr::null_mut();
        api.check(unsafe { (api.cu_module_get_function)(&mut func, module, cname.as_ptr()) }, name).unwrap();
        let spill = api.func_attribute(func, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES).unwrap();
        assert_eq!(spill, 0, "{} spilled {}B", name, spill);
        func
    };
    let f_gv4 = get_fn("gemv_i8_dp4a_v4");
    let f_prep = get_fn("qkv_prep_hm_pack");

    let alloc_up = |g: &mut G, bytes: &[u8]| -> u64 {
        let mut d = 0u64;
        api.check(unsafe { (api.cu_mem_alloc)(&mut d, bytes.len().max(256)) }, "alloc").unwrap();
        g.allocs.push(d);
        api.check(unsafe { (api.cu_memcpy_htod_async)(d, bytes.as_ptr() as *const c_void, bytes.len(), ptr::null_mut()) }, "htod").unwrap();
        d
    };
    let alloc_zero = |g: &mut G, len: usize| -> u64 {
        let mut d = 0u64;
        api.check(unsafe { (api.cu_mem_alloc)(&mut d, len.max(256)) }, "allocz").unwrap();
        g.allocs.push(d);
        api.check(unsafe { (api.cu_memset_d32_async)(d, 0, len.div_ceil(4), ptr::null_mut()) }, "zero").unwrap();
        d
    };
    let dl_bytes = |d: u64, len: usize| -> Vec<u8> {
        let mut b = vec![0u8; len];
        api.check(unsafe { (api.cu_memcpy_dtoh_async)(b.as_mut_ptr() as *mut c_void, d, len, ptr::null_mut()) }, "d2h").unwrap();
        api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "sync").unwrap();
        b
    };

    // 2a: gemv_i8_dp4a_v4 p_x_sc_ptr slicing row p_target out of multi-row norm_f16_bda
    {
        let (rows, p_tgt, n_out, k_dim) = (7usize, 5usize, 64usize, 256usize);
        let n_grps = k_dim / 128;
        let q_bytes = rows * k_dim;
        let sc_off = q_bytes.div_ceil(256) * 256;
        let mut x_multi = vec![0u8; sc_off + rows * n_grps * 4];
        for r in 0..rows {
            for gg in 0..n_grps {
                let s = 0.02 + ((r * 9 + gg * 5) % 13) as f32 * 0.003;
                let o = sc_off + (r * n_grps + gg) * 4;
                x_multi[o..o + 4].copy_from_slice(&s.to_le_bytes());
            }
            for c in 0..k_dim {
                x_multi[r * k_dim + c] = ((((r * 17 + c * 3) % 101) as i32 - 50) as i8) as u8;
            }
        }
        let s_sc_off = k_dim.div_ceil(256) * 256;
        let mut x_single = vec![0u8; s_sc_off + n_grps * 4];
        x_single[..k_dim].copy_from_slice(&x_multi[p_tgt * k_dim..(p_tgt + 1) * k_dim]);
        x_single[s_sc_off..].copy_from_slice(&x_multi[sc_off + p_tgt * n_grps * 4..sc_off + (p_tgt + 1) * n_grps * 4]);

        let tst = 64 + (k_dim / 32) * 512;
        let mut w_raw = vec![0u8; (n_out / 16) * tst];
        for nt in 0..(n_out / 16) {
            let b0 = nt * tst;
            for r16 in 0..16 {
                let s = 0.015 + ((nt * 16 + r16) % 19) as f32 * 0.001;
                w_raw[b0 + r16 * 4..b0 + r16 * 4 + 4].copy_from_slice(&s.to_le_bytes());
                for blk in 0..(k_dim / 32) {
                    for kk in 0..32 {
                        w_raw[b0 + 64 + blk * 512 + r16 * 32 + kk] =
                            ((((nt * 16 + r16) * 7 + blk * 32 + kk) % 97) as i32 - 48) as i8 as u8;
                    }
                }
            }
        }
        let d_w = alloc_up(&mut g, &w_raw);
        let d_xm = alloc_up(&mut g, &x_multi);
        let d_xs = alloc_up(&mut g, &x_single);
        let d_om = alloc_zero(&mut g, n_out * 4);
        let d_os = alloc_zero(&mut g, n_out * 4);
        let row_x = d_xm + (p_tgt * k_dim) as u64;
        let row_sc = d_xm + (sc_off + p_tgt * n_grps * 4) as u64;
        for &(xp, xscp, op) in &[(d_xs, 0u64, d_os), (row_x, row_sc, d_om)] {
            let mut p = (d_w, xp, 0u64, op, 1u32, n_out as u32, k_dim as u32, 0u32, xscp);
            let mut prm: [*mut c_void; 9] = [
                &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void,
                &mut p.2 as *mut _ as *mut c_void, &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
                &mut p.8 as *mut _ as *mut c_void,
            ];
            api.check(unsafe {
                (api.cu_launch_kernel)(f_gv4, (n_out / 16) as u32, 1, 1, 64, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut())
            }, "gv4_slice").unwrap();
        }
        assert_eq!(dl_bytes(d_om, n_out * 4), dl_bytes(d_os, n_out * 4), "gemv_i8_dp4a_v4 p_x_sc_ptr must be bit-exact");
    }

    // 2b: Unified L-1 qkv_prep_hm_pack (flags & 32) with q_sk=2, kv_sk=1, non-null q_pos_ptr
    {
        let (m_kv, p_tgt, hq, hkv, hd, kvs, kvwo, pos_off, q_sk) =
            (9usize, 6usize, 32usize, 8usize, 128usize, 16usize, 3usize, 11usize, 2u32);
        let q_in: Vec<f32> = (0..(q_sk as usize) * hq * hd).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
        let k_in: Vec<f32> = (0..m_kv * hkv * hd).map(|i| ((i % 31) as f32 - 15.0) * 0.04).collect();
        let v_in: Vec<f32> = (0..m_kv * hkv * hd).map(|i| ((i % 23) as f32 - 11.0) * 0.03).collect();
        let bq: Vec<f32> = (0..hq * hd).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect();
        let qn: Vec<f32> = (0..hd).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
        let kn: Vec<f32> = (0..hd).map(|i| 0.9 + (i % 5) as f32 * 0.04).collect();
        let qpos: Vec<u32> = (0..m_kv as u32).map(|i| i * 2 + 1).collect();
        let cos: Vec<f32> = (0..64 * (hd / 2)).map(|i| (i as f32 * 0.03).cos()).collect();
        let sin: Vec<f32> = (0..64 * (hd / 2)).map(|i| (i as f32 * 0.03).sin()).collect();
        let to_u8 = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let d_qin = alloc_up(&mut g, &to_u8(&q_in));
        let d_kin = alloc_up(&mut g, &to_u8(&k_in));
        let d_vin = alloc_up(&mut g, &to_u8(&v_in));
        let d_bq = alloc_up(&mut g, &to_u8(&bq));
        let d_qn = alloc_up(&mut g, &to_u8(&qn));
        let d_kn = alloc_up(&mut g, &to_u8(&kn));
        let d_cos = alloc_up(&mut g, &to_u8(&cos));
        let d_sin = alloc_up(&mut g, &to_u8(&sin));
        let d_qpos = alloc_up(&mut g, &qpos.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());

        let q_bytes = hq * hd * 2;
        let kv_bytes = hkv * kvs * hd * 2;
        let d_q_ref = alloc_zero(&mut g, q_bytes);
        let d_k_ref = alloc_zero(&mut g, kv_bytes);
        let d_v_ref = alloc_zero(&mut g, kv_bytes);
        let d_q_cmb = alloc_zero(&mut g, q_bytes);
        let d_k_cmb = alloc_zero(&mut g, kv_bytes);
        let d_v_cmb = alloc_zero(&mut g, kv_bytes);

        let base_prep = 1u32 | 4u32 | 64u32;
        let hpc = CUDA_QKV_PREP_THREADS / 16;
        // Separate Q then KV reference launches
        {
            let mut pq = (
                d_qin, d_kin, d_vin, d_bq, 0u64, 0u64, d_q_ref, d_k_ref, d_v_ref, d_qn, d_kn,
                d_cos, d_sin, 0u64, 0u64, 1u32, hq as u32, hkv as u32, hd as u32, kvs as u32,
                kvwo as u32, (pos_off as u32) + qpos[p_tgt], q_sk, 1u32, 1e-6f32, base_prep | 16u32,
            );
            let mut prm: [*mut c_void; 26] = [
                &mut pq.0 as *mut _ as *mut c_void, &mut pq.1 as *mut _ as *mut c_void, &mut pq.2 as *mut _ as *mut c_void,
                &mut pq.3 as *mut _ as *mut c_void, &mut pq.4 as *mut _ as *mut c_void, &mut pq.5 as *mut _ as *mut c_void,
                &mut pq.6 as *mut _ as *mut c_void, &mut pq.7 as *mut _ as *mut c_void, &mut pq.8 as *mut _ as *mut c_void,
                &mut pq.9 as *mut _ as *mut c_void, &mut pq.10 as *mut _ as *mut c_void, &mut pq.11 as *mut _ as *mut c_void,
                &mut pq.12 as *mut _ as *mut c_void, &mut pq.13 as *mut _ as *mut c_void, &mut pq.14 as *mut _ as *mut c_void,
                &mut pq.15 as *mut _ as *mut c_void, &mut pq.16 as *mut _ as *mut c_void, &mut pq.17 as *mut _ as *mut c_void,
                &mut pq.18 as *mut _ as *mut c_void, &mut pq.19 as *mut _ as *mut c_void, &mut pq.20 as *mut _ as *mut c_void,
                &mut pq.21 as *mut _ as *mut c_void, &mut pq.22 as *mut _ as *mut c_void, &mut pq.23 as *mut _ as *mut c_void,
                &mut pq.24 as *mut _ as *mut c_void, &mut pq.25 as *mut _ as *mut c_void,
            ];
            api.check(unsafe {
                (api.cu_launch_kernel)(f_prep, (hq as u32).div_ceil(hpc), 1, 1, CUDA_QKV_PREP_THREADS, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut())
            }, "prep_ref_q").unwrap();

            let mut pkv = (
                d_qin, d_kin, d_vin, 0u64, 0u64, 0u64, d_q_ref, d_k_ref, d_v_ref, d_qn, d_kn,
                d_cos, d_sin, d_qpos, 0u64, m_kv as u32, hq as u32, hkv as u32, hd as u32, kvs as u32,
                kvwo as u32, pos_off as u32, 1u32, m_kv as u32, 1e-6f32, base_prep | 8u32,
            );
            let mut prm2: [*mut c_void; 26] = [
                &mut pkv.0 as *mut _ as *mut c_void, &mut pkv.1 as *mut _ as *mut c_void, &mut pkv.2 as *mut _ as *mut c_void,
                &mut pkv.3 as *mut _ as *mut c_void, &mut pkv.4 as *mut _ as *mut c_void, &mut pkv.5 as *mut _ as *mut c_void,
                &mut pkv.6 as *mut _ as *mut c_void, &mut pkv.7 as *mut _ as *mut c_void, &mut pkv.8 as *mut _ as *mut c_void,
                &mut pkv.9 as *mut _ as *mut c_void, &mut pkv.10 as *mut _ as *mut c_void, &mut pkv.11 as *mut _ as *mut c_void,
                &mut pkv.12 as *mut _ as *mut c_void, &mut pkv.13 as *mut _ as *mut c_void, &mut pkv.14 as *mut _ as *mut c_void,
                &mut pkv.15 as *mut _ as *mut c_void, &mut pkv.16 as *mut _ as *mut c_void, &mut pkv.17 as *mut _ as *mut c_void,
                &mut pkv.18 as *mut _ as *mut c_void, &mut pkv.19 as *mut _ as *mut c_void, &mut pkv.20 as *mut _ as *mut c_void,
                &mut pkv.21 as *mut _ as *mut c_void, &mut pkv.22 as *mut _ as *mut c_void, &mut pkv.23 as *mut _ as *mut c_void,
                &mut pkv.24 as *mut _ as *mut c_void, &mut pkv.25 as *mut _ as *mut c_void,
            ];
            api.check(unsafe {
                (api.cu_launch_kernel)(f_prep, ((2 * hkv) as u32).div_ceil(hpc), m_kv as u32, 1, CUDA_QKV_PREP_THREADS, 1, 1, 0, ptr::null_mut(), prm2.as_mut_ptr(), ptr::null_mut())
            }, "prep_ref_kv").unwrap();
        }
        // Single unified L-1 launch
        {
            let kv_gx = ((2 * hkv) as u32).div_ceil(hpc);
            let q_gx = (hq as u32).div_ceil(hpc);
            let gy = (m_kv as u32) + q_gx.div_ceil(kv_gx);
            let comb_flags = base_prep | 32u32 | (q_sk << 7) | ((p_tgt as u32) << 11);
            let mut pc = (
                d_qin, d_kin, d_vin, d_bq, 0u64, 0u64, d_q_cmb, d_k_cmb, d_v_cmb, d_qn, d_kn,
                d_cos, d_sin, d_qpos, 0u64, m_kv as u32, hq as u32, hkv as u32, hd as u32, kvs as u32,
                kvwo as u32, pos_off as u32, 1u32, m_kv as u32, 1e-6f32, comb_flags,
            );
            let mut prmc: [*mut c_void; 26] = [
                &mut pc.0 as *mut _ as *mut c_void, &mut pc.1 as *mut _ as *mut c_void, &mut pc.2 as *mut _ as *mut c_void,
                &mut pc.3 as *mut _ as *mut c_void, &mut pc.4 as *mut _ as *mut c_void, &mut pc.5 as *mut _ as *mut c_void,
                &mut pc.6 as *mut _ as *mut c_void, &mut pc.7 as *mut _ as *mut c_void, &mut pc.8 as *mut _ as *mut c_void,
                &mut pc.9 as *mut _ as *mut c_void, &mut pc.10 as *mut _ as *mut c_void, &mut pc.11 as *mut _ as *mut c_void,
                &mut pc.12 as *mut _ as *mut c_void, &mut pc.13 as *mut _ as *mut c_void, &mut pc.14 as *mut _ as *mut c_void,
                &mut pc.15 as *mut _ as *mut c_void, &mut pc.16 as *mut _ as *mut c_void, &mut pc.17 as *mut _ as *mut c_void,
                &mut pc.18 as *mut _ as *mut c_void, &mut pc.19 as *mut _ as *mut c_void, &mut pc.20 as *mut _ as *mut c_void,
                &mut pc.21 as *mut _ as *mut c_void, &mut pc.22 as *mut _ as *mut c_void, &mut pc.23 as *mut _ as *mut c_void,
                &mut pc.24 as *mut _ as *mut c_void, &mut pc.25 as *mut _ as *mut c_void,
            ];
            api.check(unsafe {
                (api.cu_launch_kernel)(f_prep, kv_gx, gy, 1, CUDA_QKV_PREP_THREADS, 1, 1, 0, ptr::null_mut(), prmc.as_mut_ptr(), ptr::null_mut())
            }, "prep_comb").unwrap();
        }
        assert_eq!(dl_bytes(d_q_cmb, q_bytes), dl_bytes(d_q_ref, q_bytes), "unified qkv_prep Q must match exact bytes");
        assert_eq!(dl_bytes(d_k_cmb, kv_bytes), dl_bytes(d_k_ref, kv_bytes), "unified qkv_prep K must match exact bytes");
        assert_eq!(dl_bytes(d_v_cmb, kv_bytes), dl_bytes(d_v_ref, kv_bytes), "unified qkv_prep V must match exact bytes");
    }
}

#[test]
fn test_cuda_arch_profile_autoscaling() {
    use geru_rt::gpu::cuda_backend::{
        choose_split_k_for_arch, plan_l2_access_policy, prefer_m128n64_tile,
        prefer_swiglu_m64n128_tile, splitk_partial_buf_bytes_for_arch,
    };
    use geru_rt::gpu::ptx_kernels::{
        compile_ptx, compute_swizzle_grp_cap, flash_attn_tc_dyn_smem_bytes_for_profile,
        flash_attn_tc_stages_for_profile, gemm_tc_dyn_smem_bytes_for_profile,
        gemm_tc_smem_bytes_for_profile, gemm_tc_stages_for_profile, generate_full_ptx,
        ptx_target_for_arch, CudaArchProfile, GEMM_GATE_UP_SWIGLU_TC_M32N64_CFG,
        GEMM_GATE_UP_SWIGLU_TC_M64_CFG, GEMM_GATE_UP_SWIGLU_TC_M64_SK_CFG,
        GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG, GEMM_GATE_UP_SWIGLU_TC_ROW_M64N128_CFG,
        GEMM_I8_TC_M16_CFG, GEMM_I8_TC_M32_CFG, GEMM_I8_TC_M64_CFG,
    };

    // 1. Synthetic multi-arch hardware profiles matching SM 7.5 / SM 8.0 / SM 8.9 specs:
    //    - SM 7.5 Turing (34 SMs, 4 MiB L2, 64 KiB opt-in SMEM)
    //    - SM 8.0 Ampere (108 SMs, 40 MiB L2, 164 KiB opt-in SMEM)
    //    - SM 8.9 Ada (128 SMs, 48 MiB L2, 100 KiB opt-in SMEM)
    let sm75 = CudaArchProfile {
        cc_major: 7,
        cc_minor: 5,
        sm_count: 34,
        l2_cache_bytes: 4 * 1024 * 1024,
        max_smem_optin: 64 * 1024,
        max_smem_sm: 64 * 1024,
        max_regs_sm: 65536,
        max_threads_sm: 1024,
        max_persisting_l2: 0,
        max_access_window_bytes: 0,
        driver_version: 12060,
    };
    let sm80 = CudaArchProfile {
        cc_major: 8,
        cc_minor: 0,
        sm_count: 108,
        l2_cache_bytes: 40 * 1024 * 1024,
        max_smem_optin: 164 * 1024,
        max_smem_sm: 164 * 1024,
        max_regs_sm: 65536,
        max_threads_sm: 2048,
        max_persisting_l2: 30 * 1024 * 1024,
        max_access_window_bytes: 128 * 1024 * 1024,
        driver_version: 12060,
    };
    let sm89 = CudaArchProfile {
        cc_major: 8,
        cc_minor: 9,
        sm_count: 128,
        l2_cache_bytes: 48 * 1024 * 1024,
        max_smem_optin: 100 * 1024,
        max_smem_sm: 100 * 1024,
        max_regs_sm: 65536,
        max_threads_sm: 1536,
        max_persisting_l2: 40 * 1024 * 1024,
        max_access_window_bytes: 128 * 1024 * 1024,
        driver_version: 12060,
    };
    let sm89_old_drv = CudaArchProfile {
        driver_version: 11060,
        ..sm89
    };
    let sm90_old_drv = CudaArchProfile {
        cc_major: 9,
        cc_minor: 0,
        driver_version: 11070,
        ..sm80
    };

    // 2. Driver-gated PTX target resolution & header emission.
    assert_eq!(ptx_target_for_arch(&sm75), ("7.5", "sm_75"));
    assert_eq!(ptx_target_for_arch(&sm80), ("7.5", "sm_80"));
    assert_eq!(ptx_target_for_arch(&sm89), ("8.0", "sm_89"));
    assert_eq!(ptx_target_for_arch(&sm89_old_drv), ("7.5", "sm_80"));
    assert_eq!(ptx_target_for_arch(&sm90_old_drv), ("7.5", "sm_80"));

    // 3. Uncapped Opt-In SMEM & 3-4 stage cp.async selection (SM 8.0+ >= 96 KiB vs SM 7.5).
    assert_eq!(gemm_tc_stages_for_profile(&GEMM_I8_TC_M32_CFG, &sm75, false), 2);
    assert_eq!(gemm_tc_stages_for_profile(&GEMM_I8_TC_M64_CFG, &sm75, false), 2);
    assert_eq!(gemm_tc_stages_for_profile(&GEMM_GATE_UP_SWIGLU_TC_M64_CFG, &sm75, true), 2);
    assert_eq!(gemm_tc_dyn_smem_bytes_for_profile(&GEMM_GATE_UP_SWIGLU_TC_M64_CFG, &sm75, true), 0);
    assert_eq!(GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG.bk, 64);
    assert_eq!(gemm_tc_smem_bytes_for_profile(&GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG, &sm75, true), 49152);
    assert_eq!(gemm_tc_dyn_smem_bytes_for_profile(&GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG, &sm75, true), 0);
    assert_eq!(gemm_tc_stages_for_profile(&GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG, &sm80, true), 4);
    assert_eq!(gemm_tc_smem_bytes_for_profile(&GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG, &sm80, true), 98304);
    assert_eq!(gemm_tc_dyn_smem_bytes_for_profile(&GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG, &sm80, true), 98304);
    assert_eq!(flash_attn_tc_stages_for_profile(256, &sm75), 1);
    assert_eq!(flash_attn_tc_dyn_smem_bytes_for_profile(256, &sm75), 49152);
    assert_eq!(flash_attn_tc_stages_for_profile(128, &sm75), 2);
    assert_eq!(flash_attn_tc_dyn_smem_bytes_for_profile(128, &sm75), 16384);

    // SM 8.0 (164 KiB): 4-stage cp.async across GEMM/SwiGLU/FA (dyn SMEM > 64 KiB on heavy kernels)
    assert_eq!(gemm_tc_stages_for_profile(&GEMM_I8_TC_M16_CFG, &sm80, false), 4);
    assert_eq!(gemm_tc_stages_for_profile(&GEMM_I8_TC_M64_CFG, &sm80, false), 4);
    assert_eq!(gemm_tc_stages_for_profile(&GEMM_GATE_UP_SWIGLU_TC_M64_CFG, &sm80, true), 4);
    assert_eq!(gemm_tc_smem_bytes_for_profile(&GEMM_GATE_UP_SWIGLU_TC_M64_CFG, &sm80, true), 81920);
    assert_eq!(gemm_tc_dyn_smem_bytes_for_profile(&GEMM_GATE_UP_SWIGLU_TC_M64_CFG, &sm80, true), 81920);
    assert_eq!(flash_attn_tc_stages_for_profile(128, &sm80), 4);
    assert_eq!(flash_attn_tc_dyn_smem_bytes_for_profile(128, &sm80), 32768);
    assert_eq!(flash_attn_tc_stages_for_profile(256, &sm80), 4);
    assert_eq!(flash_attn_tc_dyn_smem_bytes_for_profile(256, &sm80), 98304);
    // SM 8.0+ with 64 KiB opt-in must clamp d=256 to 1 KV stage (48 KiB dyn SMEM <= 64 KiB).
    let sm80_64k = CudaArchProfile { max_smem_optin: 65536, ..sm80 };
    assert_eq!(flash_attn_tc_stages_for_profile(256, &sm80_64k), 1);
    assert_eq!(flash_attn_tc_dyn_smem_bytes_for_profile(256, &sm80_64k), 49152);

    // SM 8.9 (100 KiB): 4 stages on <= 48 KiB GEMMs, 3 stages on 60-80 KiB heavy SMEM (dyn SMEM > 48/64 KiB)
    assert_eq!(gemm_tc_stages_for_profile(&GEMM_I8_TC_M64_CFG, &sm89, false), 4);
    assert_eq!(gemm_tc_stages_for_profile(&GEMM_GATE_UP_SWIGLU_TC_M32N64_CFG, &sm89, true), 4);
    assert_eq!(gemm_tc_stages_for_profile(&GEMM_GATE_UP_SWIGLU_TC_M64_CFG, &sm89, true), 3);
    assert_eq!(gemm_tc_dyn_smem_bytes_for_profile(&GEMM_GATE_UP_SWIGLU_TC_M64_CFG, &sm89, true), 61440);
    assert_eq!(flash_attn_tc_stages_for_profile(256, &sm89), 3);
    assert_eq!(flash_attn_tc_dyn_smem_bytes_for_profile(256, &sm89), 81920);

    // 4. L2-driven CTA swizzle `grp_cap` scaling & SwiGLU producer/reducer parity
    assert_eq!(compute_swizzle_grp_cap(&sm75, 16, 32, false), 32);
    assert_eq!(compute_swizzle_grp_cap(&sm75, 32, 32, false), 16);
    assert_eq!(compute_swizzle_grp_cap(&sm75, 64, 128, true), 8);
    let grp_m64_sk_sm80 = compute_swizzle_grp_cap(&sm80, 64, 128, true);
    let grp_m64_sk_sm89 = compute_swizzle_grp_cap(&sm89, 64, 128, true);
    assert!(grp_m64_sk_sm80 > 8 && grp_m64_sk_sm80 <= 32);
    assert!(grp_m64_sk_sm89 > 8 && grp_m64_sk_sm89 <= 32);
    assert!(compute_swizzle_grp_cap(&sm80, 16, 32, false) > 32);
    assert!(compute_swizzle_grp_cap(&sm80, 32, 32, false) > 16);

    // Verify full PTX contents for all synthetic profiles
    let ptx_sm75_bytes = generate_full_ptx(&sm75);
    let ptx_sm80_bytes = generate_full_ptx(&sm80);
    let ptx_sm89_bytes = generate_full_ptx(&sm89);
    let ptx_old_bytes = generate_full_ptx(&sm89_old_drv);
    let ptx_sm75 = String::from_utf8(ptx_sm75_bytes.clone()).unwrap();
    let ptx_sm80 = String::from_utf8(ptx_sm80_bytes.clone()).unwrap();
    let ptx_sm89 = String::from_utf8(ptx_sm89_bytes.clone()).unwrap();
    let ptx_old = String::from_utf8(ptx_old_bytes).unwrap();

    assert!(ptx_sm75.contains(".target sm_75"));
    assert!(ptx_sm80.contains(".target sm_80"));
    assert!(ptx_sm89.contains(".version 8.0") && ptx_sm89.contains(".target sm_89"));
    assert!(ptx_old.contains(".version 7.5") && ptx_old.contains(".target sm_80"));

    // Multi-stage cp.async emits wait_group 2 on 4-stage SM 8.0 & wait_group 1 on 3-stage SM 8.9
    assert!(ptx_sm80.contains("cp.async.wait_group 2;"));
    assert!(ptx_sm80.contains("cp.async.cg.shared.global.L2::cache_hint"));
    assert!(ptx_sm80.contains("mov.u64 %rd_sa_base, smem_dyn;"));
    assert!(ptx_sm89.contains("cp.async.wait_group 1;"));
    assert!(ptx_sm89.contains("mov.u64 %rd_sa_base, smem_dyn;"));
    assert!(!ptx_sm75.contains("cp.async.wait_group"));
    assert!(!ptx_sm75.contains("mov.u64 %rd_sa_base, smem_dyn;"));

    // Verify producer (m64_sk) & streamk_reduce_swiglu_i8 both encode matching L2 grp_cap
    let m64_sk_entry = ".visible .entry gemm_gate_up_swiglu_i8_tc_m64_sk(";
    let red_entry = ".visible .entry streamk_reduce_swiglu_i8(";
    let m64_sk_sm80 = &ptx_sm80[ptx_sm80.find(m64_sk_entry).unwrap()..];
    let m64_sk_end = m64_sk_sm80.find("\n.visible .entry ").unwrap_or(m64_sk_sm80.len());
    let red_sm80 = &ptx_sm80[ptx_sm80.find(red_entry).unwrap()..];
    let red_end = red_sm80.find("\n.visible .entry ").unwrap_or(red_sm80.len());
    assert!(m64_sk_sm80[..m64_sk_end].contains(&format!("min.u32 %grp_m, %m_tiles, {};", grp_m64_sk_sm80)));
    assert!(red_sm80[..red_end].contains(&format!(" {};", grp_m64_sk_sm80)));

    // 5. Uncapped L2 persisting access policy (> 32 MiB) & streaming DMA policy
    let l2_sm75 = plan_l2_access_policy(&sm75, 4 * 1024 * 1024, 0, 1024, 1024, 512 * 1024 * 1024);
    assert!(!l2_sm75.supported);
    let l2_sm89 = plan_l2_access_policy(
        &sm89,
        40 * 1024 * 1024,
        4 * 1024 * 1024,
        256 * 1024,
        256 * 1024,
        4 * 1024 * 1024 * 1024,
    );
    assert!(l2_sm89.supported);
    assert!(l2_sm89.reserve_bytes > 32 * 1024 * 1024);
    assert_eq!(l2_sm89.reserve_bytes, 40 * 1024 * 1024);
    assert_eq!(l2_sm89.compute_win_bytes, 40 * 1024 * 1024);
    assert_eq!(l2_sm89.dma_stream_win_bytes, 128 * 1024 * 1024);

    // 6. L2-aware Split-K & partial buffer scaling
    let sk_buf_75 = splitk_partial_buf_bytes_for_arch(&sm75, 19456);
    let sk_buf_80 = splitk_partial_buf_bytes_for_arch(&sm80, 19456);
    let sk_buf_89 = splitk_partial_buf_bytes_for_arch(&sm89, 19456);
    assert!(sk_buf_75 <= 24 * 1024 * 1024);
    assert!(sk_buf_80 > 24 * 1024 * 1024 && sk_buf_80 <= 40 * 1024 * 1024);
    assert!(sk_buf_89 > 24 * 1024 * 1024 && sk_buf_89 <= 48 * 1024 * 1024);

    // SM 7.5 32t proven Split-K preserved: Harrier o_proj=4, Qwen3-4B o_proj=2
    assert_eq!(choose_split_k_for_arch(&sm75, sk_buf_75, 16, 32, 1024, 2048, true, 512), 4);
    assert_eq!(choose_split_k_for_arch(&sm75, sk_buf_75, 40, 32, 2560, 4096, true, 512), 2);
    // SM 8.0 / SM 8.9 cap Split-K at 4 when base_wgs * 4 >= sm_count to cut partial+reduce traffic
    assert_eq!(choose_split_k_for_arch(&sm80, sk_buf_80, 40, 32, 2560, 4096, true, 512), 4);
    assert_eq!(choose_split_k_for_arch(&sm89, sk_buf_89, 40, 32, 2560, 4096, true, 512), 4);
    // Small L2 blocks oversized Split-K that exceeds 0.50 * l2_cache_bytes (e.g., 64 * 5120 * 4 = 1.25 MiB * 2 > 2 MiB)
    assert_eq!(choose_split_k_for_arch(&sm75, sk_buf_75, 40, 64, 5120, 4096, false, 512), 1);
    // M > 64: SM 7.5 stays untouched (1); high-SM / large-L2 relieves wave starvation while fitting <= 0.50 * L2
    assert_eq!(choose_split_k_for_arch(&sm75, sk_buf_75, 32, 512, 1024, 2048, false, 512), 1);
    assert_eq!(choose_split_k_for_arch(&sm89, sk_buf_89, 32, 512, 1024, 2048, false, 512), 4);
    assert_eq!(choose_split_k_for_arch(&sm89, sk_buf_89, 64, 512, 1024, 3072, true, 512), 4);
    assert_eq!(choose_split_k_for_arch(&sm89, sk_buf_89, 80, 512, 2560, 4096, false, 512), 3);
    assert_eq!(choose_split_k_for_arch(&sm89, sk_buf_89, 160, 512, 2560, 9728, true, 512), 4);
    assert_eq!(choose_split_k_for_arch(&sm89, sk_buf_89, 192, 512, 6144, 2560, false, 512), 1);
    assert_eq!(choose_split_k_for_arch(&sm89, sk_buf_89, 192, 512, 3072, 2560, false, 512), 1);
    assert_eq!(choose_split_k_for_arch(&sm89, sk_buf_89, 128, 512, 4096, 1024, false, 512), 1);

    // SM 8.6 (RTX 3090: 82 SMs, 6 MiB L2) & SM 12.0 (170 SMs, 96 MiB L2) wave-tail tuning
    let sm86 = CudaArchProfile {
        cc_major: 8,
        cc_minor: 6,
        sm_count: 82,
        l2_cache_bytes: 6 * 1024 * 1024,
        max_smem_optin: 100 * 1024,
        max_smem_sm: 100 * 1024,
        max_regs_sm: 65536,
        max_threads_sm: 1536,
        max_persisting_l2: 4 * 1024 * 1024,
        max_access_window_bytes: 64 * 1024 * 1024,
        driver_version: 13020,
    };
    let sm120 = CudaArchProfile::for_cc(12, 0);
    // Small-L2 (<16 MiB, RTX 3090): m128n64 doubles waves for g128 (<3*82) and row_m128 (<=82 SMs);
    // Large-L2 (>=16 MiB, RTX 4090/5090): keeps 128x128 tile geometry.
    assert!(prefer_m128n64_tile(&sm86, 512, 4096, false));
    assert!(!prefer_m128n64_tile(&sm86, 512, 4096, true));
    assert!(prefer_m128n64_tile(&sm86, 512, 2560, true));
    assert!(!prefer_m128n64_tile(&sm89, 512, 2560, false));
    assert!(!prefer_m128n64_tile(&sm120, 512, 4096, false));
    assert!(!prefer_m128n64_tile(&sm120, 512, 4096, true));
    // Harrier 512t (M=512, N=1024) on SM 8.6 uses m128n64 (64 < 82 SMs) and unlocks 2 MiB*2 Split-K=2 in 6 MiB L2
    assert!(prefer_m128n64_tile(&sm86, 512, 1024, true));
    let sk_buf_86 = splitk_partial_buf_bytes_for_arch(&sm86, 19456);
    assert_eq!(choose_split_k_for_arch(&sm86, sk_buf_86, 64, 512, 1024, 2048, false, 512), 2);
    // Oversized N=4096 still stays split_k=1 on SM 8.6 (slice 8 MiB > 6 MiB L2)
    assert_eq!(choose_split_k_for_arch(&sm86, sk_buf_86, 256, 512, 4096, 12288, true, 512), 1);

    // Multi-generation & in-between SKU matrix (RTX 2060S .. RTX 5090):
    // verifies static <=48 KiB SMEM (2 CTAs/SM), half-wave tail elimination on SwiGLU m64n128 (small-L2 M>=128 + all-SM8+ 64<=M<128),
    // and safe 32t Split-K=4 scaling bounded by each SKU's L2 cache.
    let make_sku = |cc_maj: i32, cc_min: i32, sms: i32, l2_mb: i32| CudaArchProfile {
        cc_major: cc_maj,
        cc_minor: cc_min,
        sm_count: sms,
        l2_cache_bytes: l2_mb * 1024 * 1024,
        max_smem_optin: if cc_maj >= 8 { 100 * 1024 } else { 64 * 1024 },
        max_smem_sm: if cc_maj >= 8 { 100 * 1024 } else { 64 * 1024 },
        max_regs_sm: 65536,
        max_threads_sm: if cc_maj >= 8 && cc_min != 0 { 1536 } else { 1024 },
        max_persisting_l2: 4 * 1024 * 1024,
        max_access_window_bytes: 64 * 1024 * 1024,
        driver_version: 13020,
    };
    let rtx_2060s = make_sku(7, 5, 34, 4);
    let rtx_3060 = make_sku(8, 6, 28, 3);
    let rtx_3070 = make_sku(8, 6, 46, 4);
    let rtx_3080 = make_sku(8, 6, 68, 5);
    let rtx_4070 = make_sku(8, 9, 46, 36);
    let rtx_4080 = make_sku(8, 9, 76, 64);

    assert!(!prefer_swiglu_m64n128_tile(&rtx_2060s, 512, 3072));
    for sku in [&rtx_3060, &rtx_3070, &rtx_3080, &sm86, &rtx_4070, &rtx_4080, &sm89, &sm120] {
        assert!(
            gemm_tc_smem_bytes_for_profile(&GEMM_GATE_UP_SWIGLU_TC_ROW_M64N128_CFG, sku, true) <= 49152,
            "SwiGLU m64n128 must fit <=48 KiB SMEM on SM {}.{} ({} SMs) for 2 CTAs/SM",
            sku.cc_major, sku.cc_minor, sku.sm_count
        );
        assert!(prefer_swiglu_m64n128_tile(sku, 96, 9728));
    }
    // Harrier 512t (d_ffn=3072 => wgs_128=96): m64n128 eliminates half-wave tail on small-L2 3070/3080/3090;
    // large-L2 (>=16 MiB) 4080/4090/5090 stay on 3-4 stage row_m128.
    assert!(prefer_swiglu_m64n128_tile(&rtx_3070, 512, 3072));
    assert!(prefer_swiglu_m64n128_tile(&rtx_3080, 512, 3072));
    assert!(prefer_swiglu_m64n128_tile(&sm86, 512, 3072));
    assert!(!prefer_swiglu_m64n128_tile(&rtx_4080, 512, 3072));
    assert!(!prefer_swiglu_m64n128_tile(&sm89, 512, 3072));
    assert!(!prefer_swiglu_m64n128_tile(&sm120, 512, 3072));
    // Qwen3-4B 512t (d_ffn=9728 => wgs_128=304): large-L2 RTX 4090 stays on row_m128 (#71 protection)
    assert!(!prefer_swiglu_m64n128_tile(&sm89, 512, 9728));
    // Qwen3-8B 512t (d_ffn=12288 => wgs_128=384): stays on row_m128 across 3090 (4.68w) and 5090 (large-L2)
    assert!(!prefer_swiglu_m64n128_tile(&sm86, 512, 12288));
    assert!(!prefer_swiglu_m64n128_tile(&sm120, 512, 12288));

    // 32t Qwen3-8B attn_out/ffn_down (m=32, n=4096, k=4096, base_wgs=128):
    // 2060S stays split_k=1; 3080/3090/4080/4090/5090 jump to split_k=4 within <=50% L2!
    assert_eq!(choose_split_k_for_arch(&rtx_2060s, sk_buf_75, 128, 32, 4096, 4096, true, 512), 1);
    assert_eq!(choose_split_k_for_arch(&rtx_3080, splitk_partial_buf_bytes_for_arch(&rtx_3080, 19456), 128, 32, 4096, 4096, true, 512), 4);
    assert_eq!(choose_split_k_for_arch(&sm86, sk_buf_86, 128, 32, 4096, 4096, true, 512), 4);
    assert_eq!(choose_split_k_for_arch(&rtx_4080, splitk_partial_buf_bytes_for_arch(&rtx_4080, 19456), 128, 32, 4096, 4096, true, 512), 4);
    assert_eq!(choose_split_k_for_arch(&sm89, sk_buf_89, 128, 32, 4096, 4096, true, 512), 4);
    assert_eq!(choose_split_k_for_arch(&sm120, splitk_partial_buf_bytes_for_arch(&sm120, 19456), 128, 32, 4096, 4096, true, 512), 4);

    // 7. cuLinkCreate_v2 validation on driver-supported targets for default & clocked multi-stage PTX.
    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if !want_vulkan {
        if let Ok(ctx) = geru_rt::gpu::cuda_backend::CudaContext::global() {
            ctx.make_current().expect("cuda make_current");
            let ptx_sm80_clk = compile_ptx(&sm80, true);
            let ptx_sm89_clk = compile_ptx(&sm89, true);
            for (label, ptx, tgt) in [
                ("sm_75 default", ptx_sm75_bytes.as_slice(), 75usize),
                ("sm_80 4-stage default", ptx_sm80_bytes.as_slice(), 80usize),
                ("sm_80 4-stage clk", ptx_sm80_clk.as_slice(), 80usize),
                ("sm_89 3-stage default", ptx_sm89_bytes.as_slice(), 89usize),
                ("sm_89 3-stage clk", ptx_sm89_clk.as_slice(), 89usize),
            ] {
                let (cubin_bytes, _log) = ctx
                    .api
                    .validate_ptx_for_target(ptx, tgt)
                    .unwrap_or_else(|e| panic!("cuLinkCreate_v2 failed for {}: {}", label, e));
                assert!(cubin_bytes > 0, "empty cubin for {}", label);
            }
        }
    }
    let _ = GEMM_GATE_UP_SWIGLU_TC_M64_SK_CFG;
}

// GPU Device Reliability, UUID Matching, TDR Recovery & Encoders

#[test]
fn test_gpu_device_uuid_matching_and_nvml_telemetry() {
    use geru_rt::gpu::vk_sys::NvmlMonitor;
    use geru_rt::gpu::VulkanContext;
    use geru_rt::types::{format_gpu_uuid, parse_gpu_uuid_bytes, GpuDeviceSelector};

    // Unit checks on selector parsing & 16-byte UUID normalization
    let sample_uuid = "GPU-11223344-5566-7788-99aa-bbccddeeff00";
    let parsed_bytes = parse_gpu_uuid_bytes(sample_uuid).expect("parse NVIDIA GPU UUID");
    assert_eq!(format_gpu_uuid(&parsed_bytes), sample_uuid);
    assert_eq!(GpuDeviceSelector::parse("0").unwrap(), GpuDeviceSelector::Ordinal(0));
    assert_eq!(
        GpuDeviceSelector::parse(sample_uuid).unwrap(),
        GpuDeviceSelector::Uuid(parsed_bytes)
    );
    assert_eq!(
        GpuDeviceSelector::parse("11223344").unwrap(),
        GpuDeviceSelector::UuidPrefix("11223344".to_string())
    );
    assert!(GpuDeviceSelector::parse("not-a-valid-uuid!").is_err());

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan {
        if let Ok(vk0) = VulkanContext::for_selector(&GpuDeviceSelector::Ordinal(0)) {
            if let Some(uuid) = vk0.device_info.device_uuid {
                let s = format_gpu_uuid(&uuid);
                let vk_by_uuid = VulkanContext::for_selector(&GpuDeviceSelector::Uuid(uuid))
                    .expect("Vulkan select by 16-byte UUID");
                assert_eq!(vk_by_uuid.device_info.device_uuid, Some(uuid));
                if let Some(nvml) = NvmlMonitor::try_load_for_uuid(Some(&uuid)) {
                    assert_eq!(nvml.query_device_uuid(), Some(uuid), "NVML UUID mismatch for {}", s);
                }
            }
        }
        return;
    }

    let Ok(cu0) = geru_rt::gpu::cuda_backend::CudaContext::for_selector(&GpuDeviceSelector::Ordinal(0))
    else {
        eprintln!("Skipping CUDA UUID matching test (no CUDA GPU)");
        return;
    };
    let uuid = cu0.device_info.device_uuid.expect("CUDA device must expose 16-byte hardware UUID");
    let uuid_str = format_gpu_uuid(&uuid);

    // Match by exact UUID and short hex prefix across CUDA, Vulkan, and NVML
    let cu_uuid = geru_rt::gpu::cuda_backend::CudaContext::for_selector(&GpuDeviceSelector::Uuid(uuid))
        .expect("CUDA select by 16-byte UUID");
    assert_eq!(cu_uuid.device_info.device_uuid, Some(uuid));

    let pfx = &uuid_str[4..12];
    let cu_pfx = geru_rt::gpu::cuda_backend::CudaContext::for_selector(
        &GpuDeviceSelector::UuidPrefix(pfx.to_string()),
    )
    .expect("CUDA select by UUID prefix");
    assert_eq!(cu_pfx.device_info.device_uuid, Some(uuid));

    if let Ok(vk_uuid) = VulkanContext::for_selector(&GpuDeviceSelector::Uuid(uuid)) {
        assert_eq!(vk_uuid.device_info.device_uuid, Some(uuid));
    } else if VulkanContext::global().is_ok() {
        panic!("Vulkan failed to match exact CUDA 16-byte UUID");
    }

    if let Some(nvml) = NvmlMonitor::try_load_for_uuid(Some(&uuid)) {
        assert_eq!(nvml.query_device_uuid(), Some(uuid));
    }
    if let Some(nvml_sel) = geru_rt::gpu::nvml_monitor_for_selector(Some(&uuid_str), None) {
        assert_eq!(nvml_sel.query_device_uuid(), Some(uuid));
    }

    // Out-of-bounds ordinal and nonexistent UUID must fail loudly
    assert!(geru_rt::gpu::cuda_backend::CudaContext::for_selector(&GpuDeviceSelector::Ordinal(99)).is_err());
    assert!(
        geru_rt::gpu::cuda_backend::CudaContext::for_selector(&GpuDeviceSelector::Uuid([0xAB; 16]))
            .is_err()
    );
}

#[test]
fn test_recoverable_cuda_context_and_tdr_diagnostics() {
    use geru_rt::gpu::cuda_backend::CudaContext;
    use geru_rt::gpu::cuda_sys::CUDA_ERROR_LAUNCH_TIMEOUT;
    use geru_rt::types::GpuDeviceSelector;

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan {
        eprintln!("Skipping CUDA context recovery test under GERU_GPU_BACKEND=vulkan");
        return;
    }

    let Ok(ctx_a) = CudaContext::for_selector(&GpuDeviceSelector::Ordinal(0)) else {
        eprintln!("Skipping CUDA context recovery test (no CUDA GPU)");
        return;
    };

    // Simulate a WDDM TDR launch timeout (rc=702): must emit diagnostic hint, poison & evict `ctx_a`
    let err = ctx_a
        .simulate_driver_status_for_test(CUDA_ERROR_LAUNCH_TIMEOUT, "cuStreamSynchronize(sim_tdr)")
        .expect_err("simulated TDR timeout must return Err");
    assert!(
        err.contains("702") && (err.contains("WDDM") || err.contains("TDR")),
        "missing WDDM TDR hint in error: {}",
        err
    );

    // Subsequent context acquire must return a fresh non-poisoned context (!Arc::ptr_eq)
    let ctx_b = CudaContext::for_selector(&GpuDeviceSelector::Ordinal(0))
        .expect("recoverable CudaContext registry must rebuild cleanly after eviction");
    assert!(
        !std::sync::Arc::ptr_eq(&ctx_a, &ctx_b),
        "evicted poisoned CudaContext must not be reused"
    );
    ctx_b.make_current().expect("rebuilt context make_current");
}

#[test]
fn test_strict_cuda_and_residency_banner() {
    let gguf_path = temp_test_path("strict_banner.gguf");
    generate_canonical_gguf_v3(&gguf_path, ModelArchPreset::MiniTest, Some(2), Some(256))
        .expect("generate MiniTest 2L GGUF");

    // Under GERU_GPU_BACKEND=vulkan, `--strict-cuda` MUST fail loudly even with DevicePreference::Auto/Gpu
    {
        let _gv = EnvVarGuard::set("GERU_GPU_BACKEND", "vulkan");
        for dev in [DevicePreference::Auto, DevicePreference::Gpu] {
            let res = GeruEngine::open(
                &gguf_path,
                EngineConfig {
                    num_threads: 2,
                    device: dev,
                    strict_cuda: true,
                    ..Default::default()
                },
            );
            assert!(
                res.is_err(),
                "--strict-cuda must forbid silent downgrade to Vulkan/CPU for device={:?}",
                dev
            );
        }
    }

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if !want_vulkan {
        let eng = GeruEngine::open(
            &gguf_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Gpu,
                strict_cuda: true,
                gpu_device: Some("0".to_string()),
                ..Default::default()
            },
        )
        .expect("strict_cuda open on CUDA");
        assert_eq!(eng.active_backend(), "CUDA");
        let banner = eng
            .gpu
            .as_ref()
            .expect("gpu engine")
            .format_residency_banner();
        assert!(!banner.contains('\n') && !banner.contains('\r'), "banner not 1-line: {:?}", banner);
        assert!(banner.starts_with("[GERU-GPU]"), "unexpected banner prefix: {}", banner);
        assert!(
            banner.contains("backend=CUDA") && banner.contains("uuid="),
            "banner missing CUDA/UUID fields: {}",
            banner
        );
    }
    let _ = std::fs::remove_file(&gguf_path);
}

#[test]
fn test_onload_gguf_repack_and_standalone_geru_roundtrip() {
    let _tel_guard = TelemetryStateGuard::new();
    use geru_rt::engine::extract_all_pinned_norms_and_encoder_globals;
    use geru_rt::gguf::GgufModel;
    use geru_rt::gpu::repack::{
        plan_onload_unified_pack_with_options, write_standalone_gguf_geru_atomic,
    };
    use geru_rt::memory::MemoryMappedModel;
    use geru_rt::tokenizer::GgufTokenizer;

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan {
        eprintln!("Skipping CUDA on-load repack test under GERU_GPU_BACKEND=vulkan");
        return;
    }

    let dir = temp_test_path("onload_repack_dir");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("onload_repack.gguf");
    let standalone_path = temp_test_path("onload_standalone.geru");
    let _ = std::fs::remove_file(&standalone_path);
    generate_canonical_gguf_v3(&gguf_path, ModelArchPreset::MiniTest, Some(2), Some(256))
        .expect("generate MiniTest 2L GGUF");

    let mut cpu = GeruEngine::open(
        &gguf_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let toks: Vec<u32> = (0..32usize).map(|i| 10 + (i as u32 * 3) % 100).collect();
    let (e_cpu, _) = cpu.embed_tokens(&toks, true).unwrap();

    // 1. Opening raw `.gguf` on CUDA executes in-RAM/VRAM repack with 0 disk writes in model dir.
    let mut cuda_onload = GeruEngine::open(
        &gguf_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Gpu,
            strict_cuda: true,
            ..Default::default()
        },
    )
    .expect("open GGUF on CUDA via on-load repack");
    assert_eq!(cuda_onload.active_backend(), "CUDA");
    let entries: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    assert_eq!(
        entries,
        vec!["onload_repack.gguf".to_string()],
        "raw GGUF open must create 0 sidecar/extra files in model dir"
    );
    cuda_onload.reset_deep_profiler();
    let (e_onload, _, _) = cuda_onload.embed_tokens_with_profile(&toks, false).unwrap();
    let gp = cuda_onload.gpu_detailed_profile().expect("CUDA profile");
    assert!(
        gp.dispatch_telemetry.coopmat_dispatches > 0,
        "on-load GGUF must execute CUDA IMMA Tensor Core kernels (coopmat_dispatches={})",
        gp.dispatch_telemetry.coopmat_dispatches
    );
    let cos_onload = cosine_similarity_f32(&e_cpu.fp32, &e_onload.fp32);
    assert!(cos_onload >= 0.9985, "on-load GGUF CUDA vs CPU cos={}", cos_onload);
    drop(cuda_onload);

    // 2. Explicit standalone `.geru` write via `write_standalone_gguf_geru_atomic` & CUDA reload.
    {
        let f = geru_rt::fs_util::exclusive_read_open(&gguf_path).unwrap();
        let mmap = MemoryMappedModel::from_file(&f).unwrap();
        let model = GgufModel::parse(std::io::Cursor::new(mmap.data())).unwrap();
        let tok = GgufTokenizer::from_metadata(&model.metadata).unwrap();
        let hp = &model.hyperparams;
        let (pinned_norms, pinned_out, _) = extract_all_pinned_norms_and_encoder_globals(
            &model,
            mmap.data(),
            hp.embedding_length,
            hp.feed_forward_length,
            hp.head_count * hp.head_dim,
            hp.head_count_kv * hp.head_dim,
            hp.head_dim,
            true,
        )
        .unwrap();
        let plan = plan_onload_unified_pack_with_options(&model, true).unwrap();
        write_standalone_gguf_geru_atomic(
            &gguf_path,
            &standalone_path,
            &model,
            &tok,
            &mmap,
            &pinned_norms,
            &pinned_out,
            &plan,
            2,
            [0x42u8; 32],
        )
        .unwrap();
    }

    let mut cuda_standalone = GeruEngine::open(
        &standalone_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Gpu,
            strict_cuda: true,
            ..Default::default()
        },
    )
    .expect("open standalone .geru on CUDA");
    assert_eq!(cuda_standalone.active_backend(), "CUDA");
    let (e_standalone, _) = cuda_standalone.embed_tokens(&toks, false).unwrap();
    let cos_standalone = cosine_similarity_f32(&e_cpu.fp32, &e_standalone.fp32);
    assert!(
        cos_standalone >= 0.9985,
        "standalone unified .geru CUDA vs CPU cos={}",
        cos_standalone
    );

    drop(cpu);
    drop(cuda_standalone);
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_file(&standalone_path);
}

