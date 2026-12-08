// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Integration tests for GPU discovery, GGUF parity, DMA streaming, coopmat, profiler, and shader clocks.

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
fn test_device_preference_and_vulkan_discovery() {
    assert_eq!(DevicePreference::parse("auto").unwrap(), DevicePreference::Auto);
    assert_eq!(DevicePreference::parse("gpu").unwrap(), DevicePreference::Gpu);
    assert_eq!(DevicePreference::parse("vulkan").unwrap(), DevicePreference::Vulkan);
    assert_eq!(DevicePreference::parse("cuda").unwrap(), DevicePreference::Cuda);
    assert_eq!(DevicePreference::parse("cpu").unwrap(), DevicePreference::Cpu);
    assert!(DevicePreference::parse("metal").is_err());

    let Ok(ctx) = VulkanContext::global() else {
        eprintln!("[SKIP] No Vulkan 1.3 GPU available");
        return;
    };
    assert!(ctx.device_info.has_dp4a, "GPU must advertise DP4A support");
    assert!(ctx.device_info.total_vram_bytes > 0);
}

#[test]
fn test_gpu_vs_cpu_gguf_all_entrypoints_parity() {
    let gguf_path = temp_test_path("minitest_4l.gguf");
    generate_canonical_gguf_v3(&gguf_path, ModelArchPreset::MiniTest, Some(4), Some(256))
        .expect("generate MiniTest 4L GGUF");

    let mut cpu = GeruEngine::open(
        &gguf_path,
        EngineConfig {
            device: DevicePreference::Cpu,
            num_threads: 4,
            ..Default::default()
        },
    )
    .expect("open CPU");
    assert_eq!(cpu.active_backend(), "CPU");
    assert!(cpu.gpu.is_none());

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    let expected_gpu_backend = if want_vulkan { "Vulkan" } else { "CUDA" };

    let batch = [
        "Short text",
        "Medium length embedding candidate document for ragged batch verification.",
        "Another candidate with distinct length.",
    ];

    // Use Qwen2_5_0_5B 4L (~18-24 MiB/layer) for integer-MiB GPU streaming vs resident parity
    let stream_gguf_path = temp_test_path("qwen25_4l_stream.gguf");
    generate_canonical_gguf_v3(&stream_gguf_path, ModelArchPreset::Qwen2_5_0_5B, Some(4), Some(256))
        .expect("generate Qwen2_5_0_5B 4L GGUF");
    let prompt = "Vulkan bare-metal compute shaders run directly via SPIR-V.";
    let mut gpu_stream_ref = GeruEngine::open(
        &stream_gguf_path,
        EngineConfig {
            device: DevicePreference::Gpu,
            num_threads: 4,
            ..Default::default()
        },
    )
    .expect("open Qwen2_5_0_5B resident GPU");
    let (e_sref, f_sref) = gpu_stream_ref.embed(prompt).unwrap();
    let (b_sref, bf_sref) = gpu_stream_ref.embed_batch(&batch).unwrap();
    let stream_cap_mb = compute_gpu_streaming_vram_cap_mb(&mut gpu_stream_ref, 2, 2);
    drop(gpu_stream_ref);

    let mut gpu_stream = GeruEngine::open(
        &stream_gguf_path,
        EngineConfig {
            device: DevicePreference::Gpu,
            max_vram_mb: Some(stream_cap_mb),
            stream_slots: Some(2),
            num_threads: 4,
            ..Default::default()
        },
    )
    .expect("open GPU streaming");
    assert_eq!(gpu_stream.active_backend(), expected_gpu_backend);
    assert!(!gpu_stream.gpu_memory_stats().unwrap().is_resident);
    let (e_str, f_str) = gpu_stream.embed(prompt).unwrap();
    let (b_str, bf_str) = gpu_stream.embed_batch(&batch).unwrap();
    drop(gpu_stream);
    let _ = std::fs::remove_file(&stream_gguf_path);

    assert_eq!(f_sref.total_flops(), f_str.total_flops());
    let cos_stream = cosine_similarity_f32(&e_sref.fp32, &e_str.fp32);
    assert!(cos_stream >= 0.999999, "resident vs streaming GPU cos={}", cos_stream);
    assert_eq!(bf_sref.total_flops(), bf_str.total_flops());
    for i in 0..batch.len() {
        let cs = cosine_similarity_f32(&b_sref[i].fp32, &b_str[i].fp32);
        assert!(cs >= 0.999999, "batch[{}] stream vs resident cos={}", i, cs);
    }

    let mut gpu = GeruEngine::open(
        &gguf_path,
        EngineConfig {
            device: DevicePreference::Gpu,
            num_threads: 4,
            ..Default::default()
        },
    )
    .expect("open GPU");
    assert_eq!(gpu.active_backend(), expected_gpu_backend);
    assert!(gpu.gpu.is_some());
    let (e_cpu, f_cpu) = cpu.embed(prompt).unwrap();
    let (e_gpu, f_gpu) = gpu.embed(prompt).unwrap();
    assert!(f_gpu.total_flops() >= f_cpu.total_flops());

    let cos_single = cosine_similarity_f32(&e_cpu.fp32, &e_gpu.fp32);
    assert!(cos_single >= 0.9999, "single GPU vs CPU cos={}", cos_single);

    // Profiled call verifies VkQueryPool per-layer breakdown + detailed GPU profile
    let (ep_gpu, _, profs) = gpu.embed_with_profile(prompt).unwrap();
    assert_eq!(profs.len(), 4);
    assert_eq!(ep_gpu.fp32, e_gpu.fp32);
    assert!(profs.iter().any(|p| p.total_cycles > 0), "GPU timestamps must populate LayerCycleProfile");
    let gp_check = gpu
        .gpu_detailed_profile()
        .expect("embed_with_profile must populate GpuDetailedProfile");
    assert_eq!(gp_check.sub_stages.len(), 18);
    assert!(gp_check.total_gpu_pass_us > 0.0);
    assert!(gp_check.dispatch_telemetry.total_dispatches > 0);

    // Ragged batch parity
    let (b_cpu, bf_cpu) = cpu.embed_batch(&batch).unwrap();
    let (b_gpu, bf_gpu) = gpu.embed_batch(&batch).unwrap();
    assert!(bf_gpu.total_flops() >= bf_cpu.total_flops());
    for i in 0..batch.len() {
        let c = cosine_similarity_f32(&b_cpu[i].fp32, &b_gpu[i].fp32);
        assert!(c >= 0.9999, "batch[{}] GPU vs CPU cos={}", i, c);
    }

    // Prefix KV cache parity
    let pfx_cpu = cpu.build_prefix_cache("Instruction: classify topic\n").unwrap();
    let pfx_gpu = gpu.build_prefix_cache("Instruction: classify topic\n").unwrap();
    let (pc_cpu, _) = cpu.embed_with_prefix_cache(&pfx_cpu, "Vulkan compute pipeline").unwrap();
    let (pc_gpu, _) = gpu.embed_with_prefix_cache(&pfx_gpu, "Vulkan compute pipeline").unwrap();
    let cos_pfx = cosine_similarity_f32(&pc_cpu.fp32, &pc_gpu.fp32);
    assert!(cos_pfx >= 0.9999, "prefix cache GPU vs CPU cos={}", cos_pfx);

    // Late chunking parity
    let chunks = ["Chunk one discusses SPIR-V.", "Chunk two covers buffer device address.", "Chunk three validates output."];
    let (lc_cpu, _) = cpu.embed_late_chunks(&chunks).unwrap();
    let (lc_gpu, _) = gpu.embed_late_chunks(&chunks).unwrap();
    for i in 0..chunks.len() {
        let cl = cosine_similarity_f32(&lc_cpu[i].fp32, &lc_gpu[i].fp32);
        assert!(cl >= 0.9999, "late chunk[{}] cos={}", i, cl);
    }

    // Reranker parity
    let (rr_cpu, _) = cpu.rerank("Relevance", "Vulkan compute", &batch).unwrap();
    let (rr_gpu, _) = gpu.rerank("Relevance", "Vulkan compute", &batch).unwrap();
    assert_eq!(rr_cpu.len(), rr_gpu.len());
    for c in &rr_cpu {
        let g = rr_gpu
            .iter()
            .find(|r| r.candidate_idx == c.candidate_idx)
            .expect("missing candidate_idx in GPU rerank results");
        assert!(
            (c.score - g.score).abs() < 1e-2,
            "rerank[{}] score mismatch: cpu={} gpu={}",
            c.candidate_idx,
            c.score,
            g.score
        );
    }

    // Bidirectional attention mask check
    drop(cpu);
    drop(gpu);
    let mut bi_cpu = GeruEngine::open(
        &gguf_path,
        EngineConfig {
            device: DevicePreference::Cpu,
            attention_mask: AttentionMask::Bidirectional,
            ..Default::default()
        },
    )
    .unwrap();
    let mut bi_gpu = GeruEngine::open(
        &gguf_path,
        EngineConfig {
            device: DevicePreference::Gpu,
            attention_mask: AttentionMask::Bidirectional,
            ..Default::default()
        },
    )
    .unwrap();
    let (bi_ec, _) = bi_cpu.embed(prompt).unwrap();
    let (bi_eg, _) = bi_gpu.embed(prompt).unwrap();
    let cos_bi = cosine_similarity_f32(&bi_ec.fp32, &bi_eg.fp32);
    assert!(cos_bi >= 0.9999, "bidirectional GPU vs CPU cos={}", cos_bi);

    let stats_g = bi_gpu.gpu_memory_stats().expect("gpu_memory_stats");
    assert!(stats_g.peak_vram_mib > 0.0);
    assert!(stats_g.is_resident);

    drop(bi_cpu);
    drop(bi_gpu);
    let _ = std::fs::remove_file(&gguf_path);
}

#[test]
fn test_gpu_standalone_geru_dma_streaming_and_rope_growth() {
    let geru_path = temp_test_path("synth_gpu.geru");
    build_synthetic_geru_container(&geru_path, 4);

    let raw = std::fs::read(&geru_path).unwrap();
    let view = GeruContainerView::parse_and_validate(&raw).unwrap();
    assert!(view.is_gpu_dma_ready());
    assert!(!view.layers_region_slice().is_empty());
    for l in 0..4u32 {
        let (s, e) = view.layer_byte_range(l).expect("layer_byte_range");
        assert_eq!(s % 4096, 0);
        assert!(e > s);
    }
    let gpu_spec = GpuModalitySpec::from_kv_map(view.kv())
        .expect("gpu metadata parse")
        .expect("gpu metadata present");
    assert!(gpu_spec.layers_vram_bytes > 0);
    assert!(gpu_spec.max_layer_vram_bytes > 0);

    let mut cpu = GeruEngine::open(
        &geru_path,
        EngineConfig {
            device: DevicePreference::Cpu,
            num_threads: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let mut gpu_res = GeruEngine::open(
        &geru_path,
        EngineConfig {
            device: DevicePreference::Gpu,
            num_threads: 2,
            ..Default::default()
        },
    )
    .unwrap();
    // Test both M=1 (trailing) and M > 64 (RoPE + scratch dynamic growth)
    let long_toks: Vec<u32> = (0..96u32).map(|i| 10 + (i % 240)).collect();
    let (c_res, cf_full, _) = cpu.embed_tokens_with_profile(&long_toks, true).unwrap();
    let (g_res, gf_full, _) = gpu_res.embed_tokens_with_profile(&long_toks, true).unwrap();
    let (c_n1, cf_n1, _) = cpu.embed_tokens_with_profile(&long_toks, false).unwrap();
    let (g_n1, gf_n1, _) = gpu_res.embed_tokens_with_profile(&long_toks, false).unwrap();
    let backend_name = gpu_res.active_backend().to_string();
    let r_stats_compact = gpu_res.gpu_memory_stats().unwrap();
    drop(gpu_res);

    let cos_gc = cosine_similarity_f32(&c_res.fp32, &g_res.fp32);
    let min_cos_gc = if backend_name == "CUDA" {
        0.9970
    } else {
        0.9990
    };
    assert!(cos_gc >= min_cos_gc, "standalone .geru GPU vs CPU cos={}", cos_gc);

    let cos_n1_cpu = cosine_similarity_f32(&c_n1.fp32, &g_n1.fp32);
    let cos_n1_full = cosine_similarity_f32(&g_n1.fp32, &g_res.fp32);
    let min_cos_n1 = if backend_name == "CUDA" {
        0.9970
    } else {
        0.9985
    };
    assert!(
        cos_n1_cpu >= min_cos_n1,
        "L-1 (N=1) GPU vs CPU cos={} (cos_gc={} cos_n1_full={})",
        cos_n1_cpu,
        cos_gc,
        cos_n1_full,
    );
    assert!(cos_n1_full >= 0.9999, "L-1 (N=1) vs full final layer cos={}", cos_n1_full);
    assert!(
        gf_n1.total_flops() < gf_full.total_flops() && cf_n1.total_flops() < cf_full.total_flops(),
        "expected L-1 (N=1) FLOP reduction: gpu_n1={} vs full={}, cpu_n1={} vs full={}",
        gf_n1.total_flops(),
        gf_full.total_flops(),
        cf_n1.total_flops(),
        cf_full.total_flops()
    );
    assert!(
        r_stats_compact.resident_layers_vram_bytes < gpu_spec.layers_vram_bytes,
        "expected stripped layers_vram ({}) < full layers_region ({})",
        r_stats_compact.resident_layers_vram_bytes,
        gpu_spec.layers_vram_bytes
    );

    // Layer-separable streaming check (4 layers of 512x1536 -> ~3 MiB/layer)
    let stream_geru_path = temp_test_path("synth_gpu_stream.geru");
    build_synthetic_geru_container_sized(&stream_geru_path, 4, 512, 1536, 8, 2, 64);
    let stream_raw = std::fs::read(&stream_geru_path).unwrap();
    let stream_view = GeruContainerView::parse_and_validate(&stream_raw).unwrap();
    let stream_spec = GpuModalitySpec::from_kv_map(stream_view.kv())
        .expect("gpu metadata parse")
        .expect("gpu metadata present");

    let mut gpu_stream_res = GeruEngine::open(
        &stream_geru_path,
        EngineConfig {
            device: DevicePreference::Gpu,
            num_threads: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let (g_long_s, _, _) = gpu_stream_res.embed_tokens_with_profile(&long_toks, true).unwrap();
    let (g_n1_s, gf_n1_s, _) = gpu_stream_res.embed_tokens_with_profile(&long_toks, false).unwrap();
    let seq_cases = [
        vec![42u32],
        vec![11u32, 22, 33],
        vec![11u32, 22, 33, 44],
        vec![11u32, 22, 33, 44, 55],
    ];
    let mut g_seq_results = Vec::new();
    for seq in &seq_cases {
        for &force_full in &[false, true] {
            let (ge, _, _) = gpu_stream_res.embed_tokens_with_profile(seq, force_full).unwrap();
            g_seq_results.push(ge);
        }
    }
    let r_stats = gpu_stream_res.gpu_memory_stats().unwrap();
    let stream_cap_mb = compute_gpu_streaming_vram_cap_mb(&mut gpu_stream_res, 2, 2);
    drop(gpu_stream_res);

    let mut gpu_stream = GeruEngine::open(
        &stream_geru_path,
        EngineConfig {
            device: DevicePreference::Gpu,
            max_vram_mb: Some(stream_cap_mb),
            stream_slots: Some(2),
            num_threads: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let (s_res, _, _) = gpu_stream.embed_tokens_with_profile(&long_toks, true).unwrap();
    assert!(cosine_similarity_f32(&g_long_s.fp32, &s_res.fp32) >= 0.999999);

    let (s_n1, sf_n1, _) = gpu_stream.embed_tokens_with_profile(&long_toks, false).unwrap();
    assert!(cosine_similarity_f32(&g_n1_s.fp32, &s_n1.fp32) >= 0.999999);
    assert_eq!(sf_n1.total_flops(), gf_n1_s.total_flops());

    // Fused Gate+Up+SwiGLU+Q8_1 across GEMV (M <= 4) and GEMM (M > 4) regimes + single-token M=1
    let mut g_idx = 0usize;
    for seq in &seq_cases {
        for &force_full in &[false, true] {
            let ge = &g_seq_results[g_idx];
            g_idx += 1;
            let (se, _, _) = gpu_stream.embed_tokens_with_profile(seq, force_full).unwrap();
            let gs = cosine_similarity_f32(&ge.fp32, &se.fp32);
            let max_abs_diff = ge
                .fp32
                .iter()
                .zip(se.fp32.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                gs >= 0.999999 && max_abs_diff == 0.0,
                "len={} force_full={} stream vs resident cos={}, max_diff={}",
                seq.len(),
                force_full,
                gs,
                max_abs_diff
            );
        }
    }

    let s_stats = gpu_stream.gpu_memory_stats().unwrap();
    assert!(!s_stats.is_resident);
    assert_eq!(s_stats.pinned_layer_count, 0);
    assert_eq!(s_stats.stream_slot_count, 2);
    assert!(r_stats.resident_layers_vram_bytes < stream_spec.layers_vram_bytes);
    // 10 streaming forward passes ran across resident vs streamed comparison.
    assert_eq!(s_stats.dma_bytes_transferred, 10 * r_stats.resident_layers_vram_bytes);

    drop(cpu);
    drop(gpu_stream);
    let _ = std::fs::remove_file(&geru_path);
    let _ = std::fs::remove_file(&stream_geru_path);
}

#[test]
fn test_gpu_coopmat_capability_and_kernels_parity() {
    use geru_rt::gpu::memory::GpuBuffer;
    use geru_rt::gpu::pipelines::{GateUpSwigluGemmPc, QkvTetradGemmPc, TetradGemmPc};
    use geru_rt::gpu::vk_sys::*;
    use geru_rt::quant::{f16_to_f32, f32_to_f16};

    let Ok(ctx) = VulkanContext::global() else {
        eprintln!("[SKIP] No Vulkan 1.3 GPU available");
        return;
    };
    assert!(ctx.device_info.has_dp4a, "GPU must advertise DP4A support");

    let pipes = &ctx.pipelines;
    if !ctx.device_info.has_coopmat_f16_16x16x16 {
        assert!(pipes.gemm_tetrad_coopmat_m32.is_null());
        assert!(pipes.gemm_tetrad_coopmat_m64.is_null());
        assert!(pipes.gemm_qkv_tetrad_coopmat_m32.is_null());
        assert!(pipes.gemm_qkv_tetrad_coopmat_m64.is_null());
        assert!(pipes.gemm_gate_up_swiglu_coopmat_m32.is_null());
        assert!(pipes.gemm_gate_up_swiglu_coopmat_m64.is_null());
        eprintln!("[Vulkan] DP4A-only GPU verified: CoopMat cleanly disabled, fallback intact");
        return;
    }

    assert!(ctx.device_info.has_coopmat);
    assert!(ctx.device_info.has_vulkan_memory_model);
    assert!(ctx.device_info.has_16bit_storage);
    assert!(!pipes.gemm_tetrad_coopmat_m32.is_null());
    assert!(!pipes.gemm_tetrad_coopmat_m64.is_null());
    assert!(!pipes.gemm_qkv_tetrad_coopmat_m32.is_null());
    assert!(!pipes.gemm_qkv_tetrad_coopmat_m64.is_null());
    assert!(!pipes.gemm_gate_up_swiglu_coopmat_m32.is_null());
    assert!(!pipes.gemm_gate_up_swiglu_coopmat_m64.is_null());

    // Helper: deterministic BF16-like weights & activations -> Tetrad payload + exact F32 dequant
    let make_vec = |seed: usize, len: usize, scale: f32| -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((i.wrapping_mul(31).wrapping_add(seed * 97)) as f32 * 0.043).sin() * scale;
                let h = f32_to_f16(x);
                f16_to_f32(h)
            })
            .collect()
    };

    let encode_weights = |k: usize, n: usize, seed: usize, blockq8: bool| -> (Vec<u8>, Vec<f32>) {
        let vals = make_vec(seed, n * k, 0.35);
        let mut src_bf16 = Vec::with_capacity(vals.len() * 2);
        for &v in &vals {
            src_bf16.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        let payload = if blockq8 {
            let plen = q8_0_payload_len_checked(k, n).unwrap();
            let mut out = vec![0u8; plen];
            requant_16bit_tensor_to_blockq8_panel_into(&src_bf16, GgmlType::BF16, k, n, 2, &mut out)
                .unwrap();
            out
        } else {
            let plen = rowq8_payload_len_checked(k, n).unwrap();
            let mut out = vec![0u8; plen];
            requant_16bit_tensor_to_rowq8_panel_into(&src_bf16, GgmlType::BF16, k, n, 2, &mut out)
                .unwrap();
            out
        };

        // Dequantize exact stored tetrad bytes to F32 [N, K] matching GPU arithmetic
        let n_blocks = k / 32;
        let tetrads = n / 4;
        let panel_bytes = tetrads * n_blocks * 128;
        let mut deq = vec![0.0f32; n * k];
        for t in 0..tetrads {
            for b in 0..n_blocks {
                let blk_off = (t * n_blocks + b) * 128;
                for r in 0..4 {
                    let row = t * 4 + r;
                    let scale = if blockq8 {
                        let s_off = panel_bytes + (t * n_blocks + b) * 8 + r * 2;
                        f16_to_f32(u16::from_le_bytes([payload[s_off], payload[s_off + 1]]))
                    } else {
                        let s_off = panel_bytes + row * 4;
                        f32::from_le_bytes([
                            payload[s_off],
                            payload[s_off + 1],
                            payload[s_off + 2],
                            payload[s_off + 3],
                        ])
                    };
                    for kk in 0..32 {
                        let q = (payload[blk_off + r * 32 + kk] ^ 0x80) as i8 as f32;
                        deq[row * k + b * 32 + kk] = q * scale;
                    }
                }
            }
        }
        (payload, deq)
    };

    let alloc_host_buf = |bytes: &[u8]| -> GpuBuffer {
        let mut buf = unsafe {
            GpuBuffer::allocate(
                ctx.device,
                &ctx.fns,
                &ctx.mem_props,
                bytes.len().max(256) as u64,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                0,
                &ctx.shared_qfs,
                true,
                true,
            )
            .expect("allocate host test buffer")
        };
        if !bytes.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.mapped_ptr, bytes.len());
            }
        }
        let _ = &mut buf;
        buf
    };

    let f32_to_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };
    let u32_to_bytes = |vals: &[u32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };
    let f16_to_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        out
    };

    let mut cmd_pool: VkCommandPool = std::ptr::null_mut();
    let mut cmd_buf: VkCommandBuffer = std::ptr::null_mut();
    let mut fence: VkFence = std::ptr::null_mut();
    unsafe {
        let cp_ci = VkCommandPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queueFamilyIndex: ctx.compute_qf,
        };
        vk_check(
            (ctx.fns.create_command_pool)(ctx.device, &cp_ci, std::ptr::null(), &mut cmd_pool),
            "create_command_pool",
        )
        .unwrap();
        let cb_ai = VkCommandBufferAllocateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: std::ptr::null(),
            commandPool: cmd_pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: 1,
        };
        vk_check(
            (ctx.fns.allocate_command_buffers)(ctx.device, &cb_ai, &mut cmd_buf),
            "allocate_command_buffers",
        )
        .unwrap();
        let f_ci = VkFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
        };
        vk_check(
            (ctx.fns.create_fence)(ctx.device, &f_ci, std::ptr::null(), &mut fence),
            "create_fence",
        )
        .unwrap();
    }

    let norm_cos = |a: &[f32], b: &[f32]| -> f32 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
    };

    let run_dispatch = |pipe: VkPipeline, pc_ptr: *const std::ffi::c_void, pc_len: u32, gx: u32, gy: u32| {
        unsafe {
            vk_check((ctx.fns.reset_fences)(ctx.device, 1, &fence), "reset_fences").unwrap();
            vk_check((ctx.fns.reset_command_buffer)(cmd_buf, 0), "reset_command_buffer").unwrap();
            let bi = VkCommandBufferBeginInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                pNext: std::ptr::null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                pInheritanceInfo: std::ptr::null(),
            };
            vk_check((ctx.fns.begin_command_buffer)(cmd_buf, &bi), "begin_command_buffer").unwrap();
            (ctx.fns.cmd_bind_pipeline)(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            (ctx.fns.cmd_push_constants)(
                cmd_buf,
                pipes.layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                pc_len,
                pc_ptr,
            );
            (ctx.fns.cmd_dispatch)(cmd_buf, gx, gy, 1);
            vk_check((ctx.fns.end_command_buffer)(cmd_buf), "end_command_buffer").unwrap();
            let si = VkSubmitInfo {
                sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                pNext: std::ptr::null(),
                waitSemaphoreCount: 0,
                pWaitSemaphores: std::ptr::null(),
                pWaitDstStageMask: std::ptr::null(),
                commandBufferCount: 1,
                pCommandBuffers: &cmd_buf,
                signalSemaphoreCount: 0,
                pSignalSemaphores: std::ptr::null(),
            };
            vk_check(ctx.submit_compute_queue(1, &si, fence), "queue_submit").unwrap();
            vk_check(
                (ctx.fns.wait_for_fences)(ctx.device, 1, &fence, VK_TRUE, u64::MAX),
                "wait_for_fences",
            )
            .unwrap();
        }
    };

    let read_f32 = |buf: &GpuBuffer, len: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; len];
        unsafe {
            std::ptr::copy_nonoverlapping(buf.mapped_ptr, out.as_mut_ptr() as *mut u8, len * 4);
        }
        out
    };
    let read_f16_as_f32 = |buf: &GpuBuffer, len: usize| -> Vec<f32> {
        let mut raw = vec![0u16; len];
        unsafe {
            std::ptr::copy_nonoverlapping(buf.mapped_ptr, raw.as_mut_ptr() as *mut u8, len * 2);
        }
        raw.into_iter().map(f16_to_f32).collect()
    };

    // 1. gemm_tetrad_coopmat (_m32 with M=17 tail + K=96 + F16 + bias + residual; _m64 with M=33 tail & M=96, Rowq8 & Blockq8)
    for &(m, n, k, blockq8, x_f16, use_bias, use_res, is_m32) in &[
        (17usize, 32usize, 96usize, false, true, true, true, true),
        (32, 64, 64, true, false, false, false, true),
        (33, 64, 64, true, true, true, false, false),
        (96, 128, 64, false, true, false, true, false),
    ] {
        let x = make_vec(100 + m, m * k, 0.5);
        let (w_bytes, w_deq) = encode_weights(k, n, 200 + n, blockq8);
        let bias = make_vec(300 + n, n, 0.2);
        let init_out = make_vec(400 + m, m * n, 0.3);

        let mut expected = vec![0.0f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = 0.0f32;
                for ki in 0..k {
                    acc += x[mi * k + ki] * w_deq[ni * k + ki];
                }
                if use_bias {
                    acc += bias[ni];
                }
                if use_res {
                    acc += init_out[mi * n + ni];
                }
                expected[mi * n + ni] = acc;
            }
        }

        let mut w_buf = alloc_host_buf(&w_bytes);
        let mut x_buf = alloc_host_buf(&if x_f16 { f16_to_bytes(&x) } else { f32_to_bytes(&x) });
        let mut b_buf = alloc_host_buf(&f32_to_bytes(&bias));
        let mut o_buf = alloc_host_buf(&f32_to_bytes(&init_out));
        let flags = (if blockq8 { 1 } else { 0 })
            | (if use_res { 2 } else { 0 })
            | (if x_f16 { 4 } else { 0 });
        let pc = TetradGemmPc {
            w_ptr: w_buf.device_address,
            x_q8_ptr: x_buf.device_address,
            bias_ptr: if use_bias { b_buf.device_address } else { 0 },
            out_ptr: o_buf.device_address,
            m: m as u32,
            n: n as u32,
            k: k as u32,
            flags,
        };
        let (pipe, bm, bn) = if is_m32 {
            (pipes.gemm_tetrad_coopmat_m32, 32u32, 32u32)
        } else {
            (pipes.gemm_tetrad_coopmat_m64, 64u32, 128u32)
        };
        run_dispatch(
            pipe,
            (&pc as *const TetradGemmPc) as *const _,
            std::mem::size_of::<TetradGemmPc>() as u32,
            (n as u32).div_ceil(bn),
            (m as u32).div_ceil(bm),
        );
        let got = read_f32(&o_buf, m * n);
        let cos = cosine_similarity_f32(&expected, &got);
        let max_err = expected
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            cos >= 0.99999 && max_err < 0.02,
            "tetrad coopmat m={} n={} k={} bq8={} failed: cos={} max_err={}",
            m, n, k, blockq8, cos, max_err
        );
        unsafe {
            w_buf.destroy(ctx.device, &ctx.fns);
            x_buf.destroy(ctx.device, &ctx.fns);
            b_buf.destroy(ctx.device, &ctx.fns);
            o_buf.destroy(ctx.device, &ctx.fns);
        }
    }

    // 1b. gemm_tetrad_coopmat GPU-tiled INT8 layouts (GpuTcI8Row & GpuTcI8Group128 across _m32 & _m64)
    let encode_v2_row = |k: usize, n: usize, seed: usize| -> (Vec<u8>, Vec<f32>) {
        let vals = make_vec(seed, n * k, 0.35);
        let mut src_bf16 = Vec::with_capacity(vals.len() * 2);
        for &v in &vals {
            src_bf16.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        let plen = gpu_tc_i8_row_payload_len_checked(k, n).unwrap();
        let mut payload = vec![0u8; plen];
        requant_16bit_tensor_to_gpu_tc_i8_row_into(&src_bf16, GgmlType::BF16, k, n, 2, &mut payload)
            .unwrap();
        let stride = 64 + 16 * k;
        let n_tiles = n / 16;
        let k_tiles = k / 32;
        let mut deq = vec![0.0f32; n * k];
        for nt in 0..n_tiles {
            let t = &payload[nt * stride..(nt + 1) * stride];
            for r in 0..16 {
                let row = nt * 16 + r;
                let s = f32::from_le_bytes(t[r * 4..r * 4 + 4].try_into().unwrap());
                for kt in 0..k_tiles {
                    let q_slice = &t[64 + kt * 512 + r * 32..64 + kt * 512 + r * 32 + 32];
                    for kk in 0..32 {
                        deq[row * k + kt * 32 + kk] = (q_slice[kk] as i8 as f32) * s;
                    }
                }
            }
        }
        (payload, deq)
    };
    let encode_v2_g128 = |k: usize, n: usize, seed: usize| -> (Vec<u8>, Vec<f32>) {
        let vals = make_vec(seed, n * k, 0.35);
        let mut src_bf16 = Vec::with_capacity(vals.len() * 2);
        for &v in &vals {
            src_bf16.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        let plen = gpu_tc_i8_group128_payload_len_checked(k, n).unwrap();
        let mut payload = vec![0u8; plen];
        requant_16bit_tensor_to_gpu_tc_i8_group128_into(
            &src_bf16,
            GgmlType::BF16,
            k,
            n,
            2,
            &mut payload,
        )
        .unwrap();
        let n_tiles = n / 16;
        let k_groups = k / 128;
        let mut deq = vec![0.0f32; n * k];
        for nt in 0..n_tiles {
            for kg in 0..k_groups {
                let st = &payload[(nt * k_groups + kg) * 2080..(nt * k_groups + kg + 1) * 2080];
                for r in 0..16 {
                    let row = nt * 16 + r;
                    let s = f16_to_f32(u16::from_le_bytes([st[r * 2], st[r * 2 + 1]]));
                    for sub in 0..4 {
                        let q_slice = &st[32 + sub * 512 + r * 32..32 + sub * 512 + r * 32 + 32];
                        for kk in 0..32 {
                            deq[row * k + kg * 128 + sub * 32 + kk] = (q_slice[kk] as i8 as f32) * s;
                        }
                    }
                }
            }
        }
        (payload, deq)
    };
    let encode_v2_twin = |k: usize, n: usize, seed_g: usize, seed_u: usize| -> (Vec<u8>, Vec<f32>, Vec<f32>) {
        let vg = make_vec(seed_g, n * k, 0.35);
        let vu = make_vec(seed_u, n * k, 0.35);
        let mut bf_g = Vec::with_capacity(vg.len() * 2);
        let mut bf_u = Vec::with_capacity(vu.len() * 2);
        for &v in &vg {
            bf_g.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        for &v in &vu {
            bf_u.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        let plen = gpu_tc_i8_group128_twin_payload_len_checked(k, n).unwrap();
        let mut payload = vec![0u8; plen];
        requant_16bit_tensors_to_gpu_tc_i8_group128_twin_into(
            &bf_g,
            GgmlType::BF16,
            &bf_u,
            GgmlType::BF16,
            k,
            n,
            2,
            &mut payload,
        )
        .unwrap();
        let n_tiles = n / 16;
        let k_groups = k / 128;
        let mut deq_g = vec![0.0f32; n * k];
        let mut deq_u = vec![0.0f32; n * k];
        for nt in 0..n_tiles {
            for kg in 0..k_groups {
                let st_base = (nt * k_groups + kg) * 4160;
                for (part, deq) in [(0usize, &mut deq_g), (1usize, &mut deq_u)] {
                    let st = &payload[st_base + part * 2080..st_base + (part + 1) * 2080];
                    for r in 0..16 {
                        let row = nt * 16 + r;
                        let s = f16_to_f32(u16::from_le_bytes([st[r * 2], st[r * 2 + 1]]));
                        for sub in 0..4 {
                            let q_slice = &st[32 + sub * 512 + r * 32..32 + sub * 512 + r * 32 + 32];
                            for kk in 0..32 {
                                deq[row * k + kg * 128 + sub * 32 + kk] =
                                    (q_slice[kk] as i8 as f32) * s;
                            }
                        }
                    }
                }
            }
        }
        (payload, deq_g, deq_u)
    };

    for &(m, n, k, is_g128, use_bias, use_res, is_m32) in &[
        (17usize, 32usize, 128usize, false, true, true, true),
        (32, 64, 128, true, false, false, true),
        (33, 128, 128, false, true, true, false),
        (65, 128, 256, true, true, false, false),
        (104, 1024, 1024, false, false, true, false),
        (104, 1024, 1024, true, false, false, false),
    ] {
        let x = make_vec(150 + m, m * k, 0.5);
        let (w_bytes, w_deq) = if is_g128 {
            encode_v2_g128(k, n, 250 + n)
        } else {
            encode_v2_row(k, n, 250 + n)
        };
        let bias = make_vec(350 + n, n, 0.2);
        let init_out = make_vec(450 + m, m * n, 0.3);
        let mut expected = vec![0.0f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = 0.0f32;
                for ki in 0..k {
                    acc += x[mi * k + ki] * w_deq[ni * k + ki];
                }
                if use_bias {
                    acc += bias[ni];
                }
                if use_res {
                    acc += init_out[mi * n + ni];
                }
                expected[mi * n + ni] = acc;
            }
        }
        let mut w_buf = alloc_host_buf(&w_bytes);
        let mut x_buf = alloc_host_buf(&f16_to_bytes(&x));
        let mut b_buf = alloc_host_buf(&f32_to_bytes(&bias));
        let mut o_buf = alloc_host_buf(&f32_to_bytes(&init_out));
        let flags = 4u32
            | (if use_res { 2 } else { 0 })
            | (if is_g128 { 16 } else { 8 });
        let pc = TetradGemmPc {
            w_ptr: w_buf.device_address,
            x_q8_ptr: x_buf.device_address,
            bias_ptr: if use_bias { b_buf.device_address } else { 0 },
            out_ptr: o_buf.device_address,
            m: m as u32,
            n: n as u32,
            k: k as u32,
            flags,
        };
        let (pipe, bm, bn) = if is_m32 {
            (pipes.gemm_tetrad_coopmat_m32, 32u32, 32u32)
        } else {
            (pipes.gemm_tetrad_coopmat_m64, 64u32, 128u32)
        };
        run_dispatch(
            pipe,
            (&pc as *const TetradGemmPc) as *const _,
            std::mem::size_of::<TetradGemmPc>() as u32,
            (n as u32).div_ceil(bn),
            (m as u32).div_ceil(bm),
        );
        let got = read_f32(&o_buf, m * n);
        let cos = cosine_similarity_f32(&expected, &got);
        let max_err = expected
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            cos >= 0.99999 && max_err < 0.02,
            "tetrad coopmat v2 m={} n={} k={} g128={} is_m32={} failed: cos={} max_err={}",
            m, n, k, is_g128, is_m32, cos, max_err
        );
        unsafe {
            w_buf.destroy(ctx.device, &ctx.fns);
            x_buf.destroy(ctx.device, &ctx.fns);
            b_buf.destroy(ctx.device, &ctx.fns);
            o_buf.destroy(ctx.device, &ctx.fns);
        }
    }

    // 2. gemm_qkv_tetrad_coopmat (_m32 full QKV + _m64 Nq==0 final-layer KV-only)
    for &(m, nq, nk, nv, k, is_m32) in &[(23usize, 64usize, 32usize, 32usize, 96usize, true), (65, 0, 32, 32, 64, false)] {
        let x = make_vec(500 + m, m * k, 0.45);
        let (wq_bytes, wq_deq) = encode_weights(k, nq.max(4), 601, false);
        let (wk_bytes, wk_deq) = encode_weights(k, nk, 602, true);
        let (wv_bytes, wv_deq) = encode_weights(k, nv, 603, false);
        let bq = make_vec(611, nq.max(4), 0.1);
        let bk = make_vec(612, nk, 0.1);
        let bv = make_vec(613, nv, 0.1);

        let mut x_buf = alloc_host_buf(&f16_to_bytes(&x));
        let mut wq_buf = alloc_host_buf(&wq_bytes);
        let mut wk_buf = alloc_host_buf(&wk_bytes);
        let mut wv_buf = alloc_host_buf(&wv_bytes);
        let mut bq_buf = alloc_host_buf(&f32_to_bytes(&bq));
        let mut bk_buf = alloc_host_buf(&f32_to_bytes(&bk));
        let mut bv_buf = alloc_host_buf(&f32_to_bytes(&bv));
        let mut oq_buf = alloc_host_buf(&vec![0u8; (m * nq.max(4)) * 4]);
        let mut ok_buf = alloc_host_buf(&vec![0u8; (m * nk) * 4]);
        let mut ov_buf = alloc_host_buf(&vec![0u8; (m * nv) * 4]);

        let pc = QkvTetradGemmPc {
            wq_ptr: if nq > 0 { wq_buf.device_address } else { 0 },
            wk_ptr: wk_buf.device_address,
            wv_ptr: wv_buf.device_address,
            x_q8_ptr: x_buf.device_address,
            bq_ptr: if nq > 0 { bq_buf.device_address } else { 0 },
            bk_ptr: bk_buf.device_address,
            bv_ptr: bv_buf.device_address,
            oq_ptr: if nq > 0 { oq_buf.device_address } else { 0 },
            ok_ptr: ok_buf.device_address,
            ov_ptr: ov_buf.device_address,
            m: m as u32,
            nq: nq as u32,
            nk: nk as u32,
            nv: nv as u32,
            k: k as u32,
            flags: 2u32 | 8u32, // k=Blockq8, x_is_f16
        };
        let (pipe, bm, bn) = if is_m32 {
            (pipes.gemm_qkv_tetrad_coopmat_m32, 32u32, 64u32)
        } else {
            (pipes.gemm_qkv_tetrad_coopmat_m64, 64u32, 128u32)
        };
        let gx = (nq as u32).div_ceil(bn) + (nk as u32).div_ceil(bn) + (nv as u32).div_ceil(bn);
        run_dispatch(
            pipe,
            (&pc as *const QkvTetradGemmPc) as *const _,
            std::mem::size_of::<QkvTetradGemmPc>() as u32,
            gx,
            (m as u32).div_ceil(bm),
        );

        let check_proj = |n_out: usize, w_deq: &[f32], bias: &[f32], out_buf: &GpuBuffer, tag: &str| {
            let mut exp = vec![0.0f32; m * n_out];
            for mi in 0..m {
                for ni in 0..n_out {
                    let mut acc = bias[ni];
                    for ki in 0..k {
                        acc += x[mi * k + ki] * w_deq[ni * k + ki];
                    }
                    exp[mi * n_out + ni] = acc;
                }
            }
            let got = read_f32(out_buf, m * n_out);
            let rep = common::parity::compute_parity_report(&got, &exp);
            let cos = cosine_similarity_f32(&exp, &got);
            assert!(
                rep.all_finite && rep.rel_l2 <= 5e-4 && rep.max_abs <= 5e-3 && cos >= 0.99999,
                "qkv {} m={} failed: cos={} rel_l2={} max_abs={} finite={}",
                tag, m, cos, rep.rel_l2, rep.max_abs, rep.all_finite
            );
        };
        if nq > 0 {
            check_proj(nq, &wq_deq, &bq, &oq_buf, "Q");
        }
        check_proj(nk, &wk_deq, &bk, &ok_buf, "K");
        check_proj(nv, &wv_deq, &bv, &ov_buf, "V");

        unsafe {
            x_buf.destroy(ctx.device, &ctx.fns);
            wq_buf.destroy(ctx.device, &ctx.fns);
            wk_buf.destroy(ctx.device, &ctx.fns);
            wv_buf.destroy(ctx.device, &ctx.fns);
            bq_buf.destroy(ctx.device, &ctx.fns);
            bk_buf.destroy(ctx.device, &ctx.fns);
            bv_buf.destroy(ctx.device, &ctx.fns);
            oq_buf.destroy(ctx.device, &ctx.fns);
            ok_buf.destroy(ctx.device, &ctx.fns);
            ov_buf.destroy(ctx.device, &ctx.fns);
        }
    }

    // 2b. gemm_qkv_tetrad_coopmat GPU-tiled GpuTcI8Row (_m32 & _m64)
    for &(m, nq, nk, nv, k, is_m32) in &[
        (23usize, 64usize, 32usize, 32usize, 128usize, true),
        (65, 64, 32, 32, 128, false),
        (65, 0, 32, 32, 128, false),
        (104, 1024, 512, 512, 1024, false),
    ] {
        let x = make_vec(550 + m, m * k, 0.45);
        let (wq_bytes, wq_deq) = encode_v2_row(k, nq.max(16), 651);
        let (wk_bytes, wk_deq) = encode_v2_row(k, nk, 652);
        let (wv_bytes, wv_deq) = encode_v2_row(k, nv, 653);
        let bq = make_vec(661, nq.max(16), 0.1);
        let bk = make_vec(662, nk, 0.1);
        let bv = make_vec(663, nv, 0.1);

        let mut x_buf = alloc_host_buf(&f16_to_bytes(&x));
        let mut wq_buf = alloc_host_buf(&wq_bytes);
        let mut wk_buf = alloc_host_buf(&wk_bytes);
        let mut wv_buf = alloc_host_buf(&wv_bytes);
        let mut bq_buf = alloc_host_buf(&f32_to_bytes(&bq));
        let mut bk_buf = alloc_host_buf(&f32_to_bytes(&bk));
        let mut bv_buf = alloc_host_buf(&f32_to_bytes(&bv));
        let mut oq_buf = alloc_host_buf(&vec![0u8; (m * nq.max(16)) * 4]);
        let mut ok_buf = alloc_host_buf(&vec![0u8; (m * nk) * 4]);
        let mut ov_buf = alloc_host_buf(&vec![0u8; (m * nv) * 4]);

        let pc = QkvTetradGemmPc {
            wq_ptr: if nq > 0 { wq_buf.device_address } else { 0 },
            wk_ptr: wk_buf.device_address,
            wv_ptr: wv_buf.device_address,
            x_q8_ptr: x_buf.device_address,
            bq_ptr: if nq > 0 { bq_buf.device_address } else { 0 },
            bk_ptr: bk_buf.device_address,
            bv_ptr: bv_buf.device_address,
            oq_ptr: if nq > 0 { oq_buf.device_address } else { 0 },
            ok_ptr: ok_buf.device_address,
            ov_ptr: ov_buf.device_address,
            m: m as u32,
            nq: nq as u32,
            nk: nk as u32,
            nv: nv as u32,
            k: k as u32,
            flags: 8u32 | 16u32 | 32u32 | 64u32,
        };
        let (pipe, bm, bn) = if is_m32 {
            (pipes.gemm_qkv_tetrad_coopmat_m32, 32u32, 64u32)
        } else {
            (pipes.gemm_qkv_tetrad_coopmat_m64, 64u32, 128u32)
        };
        let gx = (nq as u32).div_ceil(bn) + (nk as u32).div_ceil(bn) + (nv as u32).div_ceil(bn);
        run_dispatch(
            pipe,
            (&pc as *const QkvTetradGemmPc) as *const _,
            std::mem::size_of::<QkvTetradGemmPc>() as u32,
            gx,
            (m as u32).div_ceil(bm),
        );
        let check_proj = |n_out: usize, w_deq: &[f32], bias: &[f32], out_buf: &GpuBuffer, tag: &str| {
            let mut exp = vec![0.0f32; m * n_out];
            for mi in 0..m {
                for ni in 0..n_out {
                    let mut acc = bias[ni];
                    for ki in 0..k {
                        acc += x[mi * k + ki] * w_deq[ni * k + ki];
                    }
                    exp[mi * n_out + ni] = acc;
                }
            }
            let got = read_f32(out_buf, m * n_out);
            let rep = common::parity::compute_parity_report(&got, &exp);
            let cos = cosine_similarity_f32(&exp, &got);
            assert!(
                rep.all_finite && rep.rel_l2 <= 5e-4 && rep.max_abs <= 5e-3 && cos >= 0.99999,
                "qkv v2 {} m={} is_m32={} failed: cos={} rel_l2={} max_abs={} finite={}",
                tag, m, is_m32, cos, rep.rel_l2, rep.max_abs, rep.all_finite
            );
        };
        if nq > 0 {
            check_proj(nq, &wq_deq, &bq, &oq_buf, "Q");
        }
        check_proj(nk, &wk_deq, &bk, &ok_buf, "K");
        check_proj(nv, &wv_deq, &bv, &ov_buf, "V");
        unsafe {
            x_buf.destroy(ctx.device, &ctx.fns);
            wq_buf.destroy(ctx.device, &ctx.fns);
            wk_buf.destroy(ctx.device, &ctx.fns);
            wv_buf.destroy(ctx.device, &ctx.fns);
            bq_buf.destroy(ctx.device, &ctx.fns);
            bk_buf.destroy(ctx.device, &ctx.fns);
            bv_buf.destroy(ctx.device, &ctx.fns);
            oq_buf.destroy(ctx.device, &ctx.fns);
            ok_buf.destroy(ctx.device, &ctx.fns);
            ov_buf.destroy(ctx.device, &ctx.fns);
        }
    }

    // 3. gemm_gate_up_swiglu_coopmat (_m32 SwiGLU + _m64 GeGLU tanh, F16 + F32 outputs)
    for &(m, n, k, use_tanh, is_m32) in &[(19usize, 64usize, 96usize, false, true), (96, 128, 64, true, false)] {
        let x = make_vec(700 + m, m * k, 0.5);
        let (wg_bytes, wg_deq) = encode_weights(k, n, 801, true);
        let (wu_bytes, wu_deq) = encode_weights(k, n, 802, false);

        let mut exp = vec![0.0f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for ki in 0..k {
                    g += x[mi * k + ki] * wg_deq[ni * k + ki];
                    u += x[mi * k + ki] * wu_deq[ni * k + ki];
                }
                let act = if use_tanh {
                    let g3 = g * g * g;
                    let v = (0.7978845608028654 * (g + 0.044715 * g3)).clamp(-12.0, 12.0);
                    0.5 * g * (1.0 + v.tanh()) * u
                } else {
                    let s = if g < -40.0 { 0.0 } else { g / (1.0 + (-g).exp()) };
                    s * u
                };
                exp[mi * n + ni] = act;
            }
        }

        let mut x_buf = alloc_host_buf(&f16_to_bytes(&x));
        let mut wg_buf = alloc_host_buf(&wg_bytes);
        let mut wu_buf = alloc_host_buf(&wu_bytes);
        let mut out_f32_buf = alloc_host_buf(&vec![0u8; m * n * 4]);
        let mut out_f16_buf = alloc_host_buf(&vec![0u8; m * n * 2]);
        let flags = 1u32 | 4u32 | 8u32 | (if use_tanh { 16 } else { 0 }) | 32u32;
        let pc = GateUpSwigluGemmPc {
            wg_ptr: wg_buf.device_address,
            wu_ptr: wu_buf.device_address,
            x_q8_ptr: x_buf.device_address,
            out_f32_ptr: out_f32_buf.device_address,
            out_q8_ptr: out_f16_buf.device_address,
            m: m as u32,
            n: n as u32,
            k: k as u32,
            flags,
        };
        let (pipe, bm, bn) = if is_m32 {
            (pipes.gemm_gate_up_swiglu_coopmat_m32, 32u32, 32u32)
        } else {
            (pipes.gemm_gate_up_swiglu_coopmat_m64, 64u32, 64u32)
        };
        run_dispatch(
            pipe,
            (&pc as *const GateUpSwigluGemmPc) as *const _,
            std::mem::size_of::<GateUpSwigluGemmPc>() as u32,
            (n as u32).div_ceil(bn),
            (m as u32).div_ceil(bm),
        );
        let got_f32 = read_f32(&out_f32_buf, m * n);
        let got_f16 = read_f16_as_f32(&out_f16_buf, m * n);
        let rep32 = common::parity::compute_parity_report(&got_f32, &exp);
        let rep16 = common::parity::compute_parity_report(&got_f16, &exp);
        let cos32 = cosine_similarity_f32(&exp, &got_f32);
        let cos16 = cosine_similarity_f32(&exp, &got_f16);
        assert!(
            rep32.all_finite
                && rep16.all_finite
                && rep32.rel_l2 <= 5e-4
                && rep16.rel_l2 <= 2e-3
                && rep32.max_abs <= 3e-2
                && rep16.max_abs <= 0.15
                && cos32 >= 0.99999
                && cos16 >= 0.99999,
            "gate_up m={} tanh={} failed: cos32={} cos16={} rel_l2_32={} rel_l2_16={} max_abs_32={} max_abs_16={}",
            m, use_tanh, cos32, cos16, rep32.rel_l2, rep16.rel_l2, rep32.max_abs, rep16.max_abs
        );
        unsafe {
            x_buf.destroy(ctx.device, &ctx.fns);
            wg_buf.destroy(ctx.device, &ctx.fns);
            wu_buf.destroy(ctx.device, &ctx.fns);
            out_f32_buf.destroy(ctx.device, &ctx.fns);
            out_f16_buf.destroy(ctx.device, &ctx.fns);
        }
    }

    // 3b. gemm_gate_up_swiglu_coopmat GPU-tiled GpuTcI8Group128 split + FfnGateUpTwin interleaved (_m32 & _m64)
    for &(m, n, k, use_tanh, is_twin, is_m32, write_f32) in &[
        (19usize, 64usize, 128usize, false, false, true, true),
        (19, 64, 128, false, true, true, false),
        (65, 128, 256, true, true, false, true),
        (65, 128, 128, false, true, false, true),
        (104, 1024, 1024, false, true, false, false),
    ] {
        let x = make_vec(750 + m, m * k, 0.5);
        let (wg_bytes, wu_bytes, wg_deq, wu_deq) = if is_twin {
            let (twin_bytes, dg, du) = encode_v2_twin(k, n, 851, 852);
            (twin_bytes, vec![0u8; 256], dg, du)
        } else {
            let (bg, dg) = encode_v2_g128(k, n, 851);
            let (bu, du) = encode_v2_g128(k, n, 852);
            (bg, bu, dg, du)
        };
        let mut exp = vec![0.0f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for ki in 0..k {
                    g += x[mi * k + ki] * wg_deq[ni * k + ki];
                    u += x[mi * k + ki] * wu_deq[ni * k + ki];
                }
                let act = if use_tanh {
                    let g3 = g * g * g;
                    let v = (0.7978845608028654 * (g + 0.044715 * g3)).clamp(-12.0, 12.0);
                    0.5 * g * (1.0 + v.tanh()) * u
                } else {
                    let s = if g < -40.0 { 0.0 } else { g / (1.0 + (-g).exp()) };
                    s * u
                };
                exp[mi * n + ni] = act;
            }
        }
        let mut x_buf = alloc_host_buf(&f16_to_bytes(&x));
        let mut wg_buf = alloc_host_buf(&wg_bytes);
        let mut wu_buf = alloc_host_buf(&wu_bytes);
        let mut out_f32_buf = alloc_host_buf(&vec![0u8; m * n * 4]);
        let mut out_f16_buf = alloc_host_buf(&vec![0u8; m * n * 2]);
        let flags = 4u32
            | (if write_f32 { 8 } else { 0 })
            | (if use_tanh { 16 } else { 0 })
            | 32u32
            | 64u32
            | (if is_twin { 128 } else { 0 });
        let pc = GateUpSwigluGemmPc {
            wg_ptr: wg_buf.device_address,
            wu_ptr: if is_twin { wg_buf.device_address } else { wu_buf.device_address },
            x_q8_ptr: x_buf.device_address,
            out_f32_ptr: out_f32_buf.device_address,
            out_q8_ptr: out_f16_buf.device_address,
            m: m as u32,
            n: n as u32,
            k: k as u32,
            flags,
        };
        let (pipe, bm, bn) = if is_m32 {
            (pipes.gemm_gate_up_swiglu_coopmat_m32, 32u32, 32u32)
        } else {
            (pipes.gemm_gate_up_swiglu_coopmat_m64, 64u32, 64u32)
        };
        run_dispatch(
            pipe,
            (&pc as *const GateUpSwigluGemmPc) as *const _,
            std::mem::size_of::<GateUpSwigluGemmPc>() as u32,
            (n as u32).div_ceil(bn),
            (m as u32).div_ceil(bm),
        );
        let got_f32 = read_f32(&out_f32_buf, m * n);
        let got_f16 = read_f16_as_f32(&out_f16_buf, m * n);
        let cos32 = if write_f32 {
            cosine_similarity_f32(&exp, &got_f32)
        } else {
            1.0
        };
        let cos16 = cosine_similarity_f32(&exp, &got_f16);
        assert!(
            cos32 >= 0.99999 && cos16 >= 0.99999,
            "gate_up v2 m={} n={} k={} tanh={} twin={} is_m32={} failed: cos32={} cos16={}",
            m, n, k, use_tanh, is_twin, is_m32, cos32, cos16
        );
        unsafe {
            x_buf.destroy(ctx.device, &ctx.fns);
            wg_buf.destroy(ctx.device, &ctx.fns);
            wu_buf.destroy(ctx.device, &ctx.fns);
            out_f32_buf.destroy(ctx.device, &ctx.fns);
            out_f16_buf.destroy(ctx.device, &ctx.fns);
        }
    }

    // 4. qknorm_rope_hm_pack (F16 vs F32 KV, neox vs interleaved) + flash_attn_gqa (kv_is_f16)
    //    + flash_attn_gqa_coopmat_d128 (Causal, Bidirectional, doc_span ragged, non-multiple-of-16 M, GQA=2/4)
    {
        use geru_rt::attention::RopeTable;
        use geru_rt::gpu::pipelines::{FlashAttnGqaPc, QkNormRopePc};

        assert!(!pipes.flash_attn_gqa_coopmat_d128.is_null());
        assert!(!pipes.flash_attn_gqa_coopmat_d128_w2.is_null());
        assert!(!pipes.flash_attn_gqa_coopmat_d256.is_null());

        for &(neox, head_dim) in &[(true, 16usize), (false, 32usize), (true, 128usize)] {
            let m = 21usize;
            let h_q = 4usize;
            let h_kv = 2usize;
            let kv_stride = m;
            let q = make_vec(901, m * h_q * head_dim, 0.8);
            let k_tm = make_vec(902, m * h_kv * head_dim, 0.8);
            let v_tm = make_vec(903, m * h_kv * head_dim, 0.8);
            let q_norm = make_vec(904, head_dim, 0.3);
            let k_norm = make_vec(905, head_dim, 0.3);
            let rope = RopeTable::new_with_neox(64, head_dim, 1_000_000.0, neox);

            let mut q_f32_buf = alloc_host_buf(&f32_to_bytes(&q));
            let mut q_f16_buf = alloc_host_buf(&f32_to_bytes(&q));
            let k_tm_buf = alloc_host_buf(&f32_to_bytes(&k_tm));
            let v_tm_buf = alloc_host_buf(&f32_to_bytes(&v_tm));
            let qn_buf = alloc_host_buf(&f32_to_bytes(&q_norm));
            let kn_buf = alloc_host_buf(&f32_to_bytes(&k_norm));
            let cos_buf = alloc_host_buf(&f32_to_bytes(&rope.cos_table));
            let sin_buf = alloc_host_buf(&f32_to_bytes(&rope.sin_table));
            let khm_f32_buf = alloc_host_buf(&vec![0u8; h_kv * kv_stride * head_dim * 4]);
            let vhm_f32_buf = alloc_host_buf(&vec![0u8; h_kv * kv_stride * head_dim * 4]);
            let khm_f16_buf = alloc_host_buf(&vec![0u8; h_kv * kv_stride * head_dim * 2]);
            let vhm_f16_buf = alloc_host_buf(&vec![0u8; h_kv * kv_stride * head_dim * 2]);

            let pc_f32 = QkNormRopePc {
                q_ptr: q_f32_buf.device_address,
                k_tm_ptr: k_tm_buf.device_address,
                v_tm_ptr: v_tm_buf.device_address,
                k_hm_ptr: khm_f32_buf.device_address,
                v_hm_ptr: vhm_f32_buf.device_address,
                q_norm_ptr: qn_buf.device_address,
                k_norm_ptr: kn_buf.device_address,
                cos_ptr: cos_buf.device_address,
                sin_ptr: sin_buf.device_address,
                q_pos_ptr: 0,
                m: m as u32,
                h_q: h_q as u32,
                h_kv: h_kv as u32,
                head_dim: head_dim as u32,
                kv_stride: kv_stride as u32,
                kv_write_offset: 0,
                pos_offset: 0,
                eps: 1e-6,
                flags: if neox { 1 } else { 0 },
                q_slice_pos: 0,
            };
            run_dispatch(
                pipes.qknorm_rope_hm_pack,
                (&pc_f32 as *const QkNormRopePc) as *const _,
                std::mem::size_of::<QkNormRopePc>() as u32,
                (h_q + h_kv) as u32,
                m as u32,
            );

            let pc_f16 = QkNormRopePc {
                q_ptr: q_f16_buf.device_address,
                k_hm_ptr: khm_f16_buf.device_address,
                v_hm_ptr: vhm_f16_buf.device_address,
                flags: (if neox { 1 } else { 0 }) | 4,
                ..pc_f32
            };
            run_dispatch(
                pipes.qknorm_rope_hm_pack,
                (&pc_f16 as *const QkNormRopePc) as *const _,
                std::mem::size_of::<QkNormRopePc>() as u32,
                (h_q + h_kv) as u32,
                m as u32,
            );

            let n_kv_elems = h_kv * kv_stride * head_dim;
            let k_ref = read_f32(&khm_f32_buf, n_kv_elems);
            let v_ref = read_f32(&vhm_f32_buf, n_kv_elems);
            let k_got = read_f16_as_f32(&khm_f16_buf, n_kv_elems);
            let v_got = read_f16_as_f32(&vhm_f16_buf, n_kv_elems);
            let ck = norm_cos(&k_ref, &k_got);
            let cv = norm_cos(&v_ref, &v_got);
            assert!(
                ck >= 0.99999 && cv >= 0.99999,
                "qknorm_rope_hm_pack FP16 failed neox={} hd={}: cos_k={} cos_v={}",
                neox, head_dim, ck, cv
            );

            unsafe {
                q_f32_buf.destroy(ctx.device, &ctx.fns);
                q_f16_buf.destroy(ctx.device, &ctx.fns);
                let mut kb = k_tm_buf; kb.destroy(ctx.device, &ctx.fns);
                let mut vb = v_tm_buf; vb.destroy(ctx.device, &ctx.fns);
                let mut qnb = qn_buf; qnb.destroy(ctx.device, &ctx.fns);
                let mut knb = kn_buf; knb.destroy(ctx.device, &ctx.fns);
                let mut cb = cos_buf; cb.destroy(ctx.device, &ctx.fns);
                let mut sb = sin_buf; sb.destroy(ctx.device, &ctx.fns);
                let mut k32 = khm_f32_buf; k32.destroy(ctx.device, &ctx.fns);
                let mut v32 = vhm_f32_buf; v32.destroy(ctx.device, &ctx.fns);
                let mut k16 = khm_f16_buf; k16.destroy(ctx.device, &ctx.fns);
                let mut v16 = vhm_f16_buf; v16.destroy(ctx.device, &ctx.fns);
            }
        }

        // FlashAttention CoopMat vs CPU exact F32 reference across Causal, Bidirectional, doc_span, M=17/32/65, GQA=2/4
        for &(m, h_q, h_kv, head_dim, mask_type, use_doc_span, out_f16) in &[
            (17usize, 4usize, 2usize, 16usize, 0u32, false, false),
            (96, 4, 2, 16, 0, false, true),    // Multi-block Causal d=16 F16 out (exact standalone geometry)
            (96, 16, 8, 128, 0, false, true),  // Multi-block Harrier GQA=2 Causal d=128
            (96, 32, 8, 128, 1, false, true),  // Multi-block Qwen3-4B GQA=4 Bidirectional d=128
            (32, 16, 8, 128, 0, false, true),  // Harrier GQA=2 Causal
            (65, 32, 8, 128, 0, true, true),   // Qwen3-4B GQA=4 Causal ragged doc_span
            (37, 16, 8, 128, 1, true, false),  // Bidirectional ragged doc_span
            (33, 8, 2, 256, 0, true, true),    // d=256 variant ragged doc_span
        ] {
            let kv_len = m;
            let kv_stride = m;
            let q = make_vec(1000 + m, m * h_q * head_dim, 0.7);
            let k_hm = make_vec(2000 + m, h_kv * kv_stride * head_dim, 0.7);
            let v_hm = make_vec(3000 + m, h_kv * kv_stride * head_dim, 0.7);

            let mut doc_spans: Vec<u32> = Vec::new();
            let mut q_pos: Vec<u32> = Vec::new();
            if use_doc_span {
                let split1 = (m / 3).max(1);
                let split2 = ((2 * m) / 3).max(split1 + 1).min(m);
                let spans = [(0, split1), (split1, split2), (split2, m)];
                for p in 0..m {
                    let (s, e) = spans.iter().copied().find(|&(s, e)| p >= s && p < e).unwrap();
                    doc_spans.push(s as u32);
                    doc_spans.push(e as u32);
                    q_pos.push((p - s) as u32);
                }
            }

            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let gqa_ratio = h_q / h_kv;
            let mut expected = vec![0.0f32; m * h_q * head_dim];
            for p in 0..m {
                let (t_start, t_end) = if use_doc_span {
                    (doc_spans[p * 2] as usize, doc_spans[p * 2 + 1] as usize)
                } else {
                    (0, kv_len)
                };
                let t_upper = if mask_type == 1 { t_end } else { t_end.min(p + 1) };
                for h in 0..h_q {
                    let kv_h = h / gqa_ratio;
                    let q_off = (p * h_q + h) * head_dim;
                    let mut scores = Vec::with_capacity(t_upper.saturating_sub(t_start));
                    let mut max_s = f32::NEG_INFINITY;
                    for t in t_start..t_upper {
                        let k_off = (kv_h * kv_stride + t) * head_dim;
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot += q[q_off + d] * k_hm[k_off + d];
                        }
                        let s = dot * scale;
                        max_s = max_s.max(s);
                        scores.push(s);
                    }
                    let mut sum_w = 0.0f32;
                    let mut weights = Vec::with_capacity(scores.len());
                    for s in scores {
                        let w = (s - max_s).exp();
                        sum_w += w;
                        weights.push(w);
                    }
                    let inv = if sum_w > 0.0 { 1.0 / sum_w } else { 0.0 };
                    let o_off = (p * h_q + h) * head_dim;
                    for (idx, t) in (t_start..t_upper).enumerate() {
                        let w = weights[idx] * inv;
                        let v_off = (kv_h * kv_stride + t) * head_dim;
                        for d in 0..head_dim {
                            expected[o_off + d] += w * v_hm[v_off + d];
                        }
                    }
                }
            }

            let q_buf = alloc_host_buf(&f32_to_bytes(&q));
            let k_buf = alloc_host_buf(&f16_to_bytes(&k_hm));
            let v_buf = alloc_host_buf(&f16_to_bytes(&v_hm));
            let out_elems = m * h_q * head_dim;
            let o_buf = alloc_host_buf(&vec![0u8; out_elems * (if out_f16 { 2 } else { 4 })]);
            let o_scalar_buf = alloc_host_buf(&vec![0u8; out_elems * (if out_f16 { 2 } else { 4 })]);
            let qp_buf = alloc_host_buf(&u32_to_bytes(&q_pos));
            let ds_buf = alloc_host_buf(&u32_to_bytes(&doc_spans));

            let flags_cm = 32u32 | (if out_f16 { 16u32 } else { 1u32 });
            let pc_cm = FlashAttnGqaPc {
                q_ptr: q_buf.device_address,
                k_hm_ptr: k_buf.device_address,
                v_hm_ptr: v_buf.device_address,
                out_ptr: o_buf.device_address,
                q_pos_ptr: if use_doc_span { qp_buf.device_address } else { 0 },
                kv_blocked_ptr: 0,
                doc_span_ptr: if use_doc_span { ds_buf.device_address } else { 0 },
                attn_weights_ptr: 0,
                out_q8_ptr: 0,
                m: m as u32,
                kv_len: kv_len as u32,
                kv_stride: kv_stride as u32,
                h_q: h_q as u32,
                h_kv: h_kv as u32,
                head_dim: head_dim as u32,
                pos_offset: 0,
                mask_type,
                scale,
                flags: flags_cm,
            };
            let use_w2 = head_dim <= 128 && gqa_ratio <= 2 && m <= 32;
            let warps_per_wg = if head_dim > 128 || use_w2 { 2usize } else { 4usize };
            let q_pairs = if gqa_ratio < warps_per_wg { warps_per_wg / gqa_ratio } else { 1 };
            let head_groups = gqa_ratio.div_ceil(warps_per_wg);
            let cm_pipe = if head_dim > 128 {
                pipes.flash_attn_gqa_coopmat_d256
            } else if use_w2 {
                pipes.flash_attn_gqa_coopmat_d128_w2
            } else {
                pipes.flash_attn_gqa_coopmat_d128
            };
            run_dispatch(
                cm_pipe,
                (&pc_cm as *const FlashAttnGqaPc) as *const _,
                std::mem::size_of::<FlashAttnGqaPc>() as u32,
                (h_kv * head_groups) as u32,
                (m as u32).div_ceil((16 * q_pairs) as u32),
            );
            let got_cm = if out_f16 {
                read_f16_as_f32(&o_buf, out_elems)
            } else {
                read_f32(&o_buf, out_elems)
            };
            // Verify scalar flash_attn_gqa with kv_is_f16 (bit5)
            let mut flags_sc = flags_cm;
            let (gx, gy) = if gqa_ratio == 4 {
                flags_sc |= 8;
                (h_kv as u32, m as u32)
            } else {
                flags_sc |= 4;
                (h_kv as u32, (m as u32).div_ceil(2))
            };
            let pc_sc = FlashAttnGqaPc {
                out_ptr: o_scalar_buf.device_address,
                flags: flags_sc,
                ..pc_cm
            };
            run_dispatch(
                pipes.flash_attn_gqa,
                (&pc_sc as *const FlashAttnGqaPc) as *const _,
                std::mem::size_of::<FlashAttnGqaPc>() as u32,
                gx,
                gy,
            );
            let got_sc = if out_f16 {
                read_f16_as_f32(&o_scalar_buf, out_elems)
            } else {
                read_f32(&o_scalar_buf, out_elems)
            };
            let cos_sc = norm_cos(&expected, &got_sc);
            assert!(
                cos_sc >= 0.9999,
                "flash_attn_gqa (kv_is_f16) failed m={} h_q={} h_kv={} hd={} mask={} doc={}: cos={}",
                m, h_q, h_kv, head_dim, mask_type, use_doc_span, cos_sc
            );

            let cos_cm = norm_cos(&expected, &got_cm);
            let max_err_cm = expected.iter().zip(&got_cm).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(
                cos_cm >= 0.9999,
                "flash_attn_gqa_coopmat failed m={} h_q={} h_kv={} hd={} mask={} doc={} f16={}: cos={} max_err={}",
                m, h_q, h_kv, head_dim, mask_type, use_doc_span, out_f16, cos_cm, max_err_cm
            );

            unsafe {
                let mut b = q_buf; b.destroy(ctx.device, &ctx.fns);
                let mut b = k_buf; b.destroy(ctx.device, &ctx.fns);
                let mut b = v_buf; b.destroy(ctx.device, &ctx.fns);
                let mut b = o_buf; b.destroy(ctx.device, &ctx.fns);
                let mut b = o_scalar_buf; b.destroy(ctx.device, &ctx.fns);
                let mut b = qp_buf; b.destroy(ctx.device, &ctx.fns);
                let mut b = ds_buf; b.destroy(ctx.device, &ctx.fns);
            }
        }
    }

    unsafe {
        (ctx.fns.destroy_fence)(ctx.device, fence, std::ptr::null());
        (ctx.fns.destroy_command_pool)(ctx.device, cmd_pool, std::ptr::null());
    }
}

#[test]
fn test_gpu_deep_profiler_isa_and_dispatch_telemetry() {
    let _tel_guard = TelemetryStateGuard::new();
    use geru_rt::gpu::profiler::{PASS_BOUNDARY_QUERIES, QUERIES_PER_LAYER, SUB_STAGES_PER_LAYER};

    assert_eq!(QUERIES_PER_LAYER, 19);
    assert_eq!(SUB_STAGES_PER_LAYER, 18);
    assert_eq!(PASS_BOUNDARY_QUERIES, 4);

    let geru_path = temp_test_path("vk_prof.geru");
    build_synthetic_geru_container(&geru_path, 4);
    let geru_stream_path = temp_test_path("vk_prof_stream.geru");
    build_synthetic_geru_container_sized(&geru_stream_path, 4, 512, 1536, 8, 2, 64);

    let mut gpu_res = GeruEngine::open(
        &geru_path,
        EngineConfig {
            device: DevicePreference::Gpu,
            num_threads: 2,
            ..Default::default()
        },
    )
    .expect("open resident GPU");

    let toks: Vec<u32> = (0..96u32).map(|i| 10 + (i % 240)).collect();

    // Unprofiled pass must leave gpu_detailed_profile() as None (zero profiling overhead).
    let _ = gpu_res.embed_tokens(&toks, false).unwrap();
    assert!(
        gpu_res.gpu_detailed_profile().is_none(),
        "unprofiled forward pass must not populate GpuDetailedProfile"
    );

    // Profiled final-layer N=1 sliced pass on resident GPU
    gpu_res.reset_deep_profiler();
    let (_, _, profs_n1) = gpu_res.embed_tokens_with_profile(&toks, false).unwrap();
    assert_eq!(profs_n1.len(), 4);
    assert!(profs_n1.iter().all(|p| p.total_cycles > 0));
    let _ = gpu_res.generate_deep_profile_report(3.5);

    let gp_n1 = gpu_res
        .gpu_detailed_profile()
        .expect("profiled GPU pass must populate GpuDetailedProfile")
        .clone();
    assert_eq!(gp_n1.num_layers, 4);
    assert_eq!(gp_n1.seq_len, 96);
    assert_eq!(gp_n1.sub_stages.len(), 18);
    assert_eq!(gp_n1.final_layer_sub_stages.len(), 18);

    for expected in [
        "ffn_gate_up_swiglu",
        "ffn_mid_quant",
        "ffn_down_gemm",
        "qkv_kv_or_fused",
        "qkv_q_sliced",
        "qknorm_rope_q",
        "qknorm_rope_kv",
        "attn_out_quant",
        "attn_out_gemm",
        "attn_post_norm",
    ] {
        assert!(
            gp_n1.sub_stage(expected).is_some(),
            "missing sub-stage '{}'",
            expected
        );
    }

    assert!(gp_n1.total_gpu_pass_us > 0.0);
    assert!(gp_n1.total_layer_compute_us > 0.0);
    assert!(gp_n1.boundary.h2d_upload_us >= 0.0);
    assert!(gp_n1.boundary.pool_norm_l2_us > 0.0);
    assert!(gp_n1.boundary.d2h_readback_us >= 0.0);

    // Dispatch telemetry check on final-layer N=1 slicing (L-1 splits q_only (4*1) and kv_only (2*96) => 0 dead WGs!)
    let dt_n1 = &gp_n1.dispatch_telemetry;
    assert!(dt_n1.total_dispatches > 0);
    assert_eq!(
        dt_n1.launched_workgroups,
        dt_n1.active_workgroups + dt_n1.dead_or_padded_workgroups
    );
    assert!(dt_n1.coopmat_dispatches + dt_n1.dp4a_dispatches + dt_n1.fallback_dispatches > 0);
    let rope_n1 = dt_n1
        .pipeline("qknorm_rope_hm_pack")
        .expect("qknorm_rope_hm_pack must be tracked in GpuDispatchTelemetry");
    assert_eq!(rope_n1.dispatches, 5);
    assert_eq!(rope_n1.dead_or_padded_workgroups, 0);
    assert_eq!(
        dt_n1
            .pipeline("pool_norm_l2")
            .expect("pool_norm_l2 must be tracked")
            .dispatches,
        1
    );

    // Profiled full final layer pass (force_full_final_layer = true => 0 dead RoPE WGs)
    gpu_res.reset_deep_profiler();
    let (_, _, _) = gpu_res.embed_tokens_with_profile(&toks, true).unwrap();
    let _ = gpu_res.generate_deep_profile_report(3.5);
    let gp_full = gpu_res
        .gpu_detailed_profile()
        .expect("full profiled pass")
        .clone();
    let rope_full = gp_full
        .dispatch_telemetry
        .pipeline("qknorm_rope_hm_pack")
        .unwrap();
    assert_eq!(rope_full.dead_or_padded_workgroups, 0);

    drop(gpu_res);
    let stream_cap_mb = {
        let mut probe = GeruEngine::open(
            &geru_stream_path,
            EngineConfig {
                device: DevicePreference::Gpu,
                num_threads: 2,
                ..Default::default()
            },
        )
        .expect("open stream probe GPU");
        compute_gpu_streaming_vram_cap_mb(&mut probe, 2, 2)
    };
    let mut gpu_stream = GeruEngine::open(
        &geru_stream_path,
        EngineConfig {
            device: DevicePreference::Gpu,
            max_vram_mb: Some(stream_cap_mb),
            stream_slots: Some(2),
            num_threads: 2,
            ..Default::default()
        },
    )
    .expect("open streaming GPU");
    assert!(!gpu_stream.gpu_memory_stats().unwrap().is_resident);

    // Streaming GPU mode (max_vram_mb bounded) must stamp all 19 queries/layer + 4 boundary queries cleanly
    gpu_stream.reset_deep_profiler();
    let (_, _, profs_stream) = gpu_stream.embed_tokens_with_profile(&toks, false).unwrap();
    let _ = gpu_stream.generate_deep_profile_report(3.5);
    assert_eq!(profs_stream.len(), 4);
    assert!(profs_stream.iter().all(|p| p.total_cycles > 0));
    let gp_stream = gpu_stream
        .gpu_detailed_profile()
        .expect("streaming GPU profile")
        .clone();
    assert_eq!(gp_stream.sub_stages.len(), 18);
    assert!(gp_stream.boundary.pool_norm_l2_us > 0.0);
    assert!(gp_stream.boundary.host_dma_total_us >= 0.0);

    // VK_KHR_pipeline_executable_properties ISA stats check (if supported by device)
    if let Ok(ctx) = VulkanContext::global() {
        if ctx.device_info.has_pipeline_executable_properties {
            let isa = ctx
                .inspect_pipeline_isa()
                .expect("VK_KHR_pipeline_executable_properties inspection must succeed when advertised");
            assert!(!isa.is_empty());
            assert!(!gp_n1.isa_stats.is_empty());
            assert!(isa.iter().any(|s| s.pipeline_name == "rmsnorm_quant_q8_1"));
            assert!(isa.iter().any(|s| s.pipeline_name == "qknorm_rope_hm_pack"));
            assert!(isa
                .iter()
                .any(|s| s.vgpr_count.is_some() || !s.raw_statistics.is_empty()));
            for s in isa {
                if let Some(spill) = s.local_spill_bytes {
                    assert!(
                        spill < 1024 * 1024,
                        "local_spill_bytes for {} should be sanitized (<1 MiB), got {}",
                        s.pipeline_name,
                        spill
                    );
                }
            }
        }
    }

    let rendered = gp_n1.format_ascii();
    assert!(rendered.contains("ffn_gate_up_swiglu"));
    assert!(rendered.contains("qkv_q_sliced"));
    assert!(rendered.contains("ext. pool_norm_l2"));
    assert!(rendered.contains("qknorm_rope_hm_pack"));
    assert!(rendered.contains("VK_KHR_pipeline_executable_properties"));

    drop(gpu_stream);
    let _ = std::fs::remove_file(&geru_path);
    let _ = std::fs::remove_file(&geru_stream_path);
}

#[test]
fn test_gpu_shader_clock_and_kernels_and_bar1_bf16() {
    let _tel_guard = TelemetryStateGuard::new();
    use geru_rt::gpu::memory::GpuBuffer;
    use geru_rt::gpu::pipelines::{QkNormRopePc, RmsNormQuantPc, TetradGemmPc};
    use geru_rt::gpu::vk_sys::*;
    use geru_rt::quant::f16_to_f32;

    let Ok(ctx) = VulkanContext::global() else {
        eprintln!("[SKIP] No Vulkan 1.3 GPU available");
        return;
    };

    let alloc_host_bda = |size: u64| -> GpuBuffer {
        unsafe {
            GpuBuffer::allocate(
                ctx.device,
                &ctx.fns,
                &ctx.mem_props,
                size,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                &[ctx.compute_qf],
                true,
                true,
            )
            .unwrap()
        }
    };

    let mut cmd_pool: VkCommandPool = std::ptr::null_mut();
    let cp_ci = VkCommandPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        queueFamilyIndex: ctx.compute_qf,
    };
    unsafe {
        vk_check(
            (ctx.fns.create_command_pool)(ctx.device, &cp_ci, std::ptr::null(), &mut cmd_pool),
            "cp",
        )
        .unwrap();
    }
    let mut cmd: VkCommandBuffer = std::ptr::null_mut();
    let cb_ai = VkCommandBufferAllocateInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        pNext: std::ptr::null(),
        commandPool: cmd_pool,
        level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        commandBufferCount: 1,
    };
    unsafe {
        vk_check(
            (ctx.fns.allocate_command_buffers)(ctx.device, &cb_ai, &mut cmd),
            "cb",
        )
        .unwrap();
    }
    let mut fence: VkFence = std::ptr::null_mut();
    let f_ci = VkFenceCreateInfo {
        sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
    };
    unsafe {
        vk_check(
            (ctx.fns.create_fence)(ctx.device, &f_ci, std::ptr::null(), &mut fence),
            "fence",
        )
        .unwrap();
    }

    let dispatch_single = |pipe: VkPipeline, pc_ptr: *const std::ffi::c_void, pc_sz: u32, gx: u32, gy: u32| unsafe {
        vk_check((ctx.fns.reset_command_buffer)(cmd, 0), "reset_cb").unwrap();
        let bi = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: std::ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            pInheritanceInfo: std::ptr::null(),
        };
        vk_check((ctx.fns.begin_command_buffer)(cmd, &bi), "begin_cb").unwrap();
        (ctx.fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        (ctx.fns.cmd_push_constants)(cmd, ctx.pipelines.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_sz, pc_ptr);
        (ctx.fns.cmd_dispatch)(cmd, gx, gy, 1);
        vk_check((ctx.fns.end_command_buffer)(cmd), "end_cb").unwrap();
        let si = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: std::ptr::null(),
            waitSemaphoreCount: 0,
            pWaitSemaphores: std::ptr::null(),
            pWaitDstStageMask: std::ptr::null(),
            commandBufferCount: 1,
            pCommandBuffers: &cmd,
            signalSemaphoreCount: 0,
            pSignalSemaphores: std::ptr::null(),
        };
        vk_check(ctx.submit_compute_queue(1, &si, fence), "submit").unwrap();
        vk_check((ctx.fns.wait_for_fences)(ctx.device, 1, &fence, VK_TRUE, 5_000_000_000), "wait").unwrap();
        vk_check((ctx.fns.reset_fences)(ctx.device, 1, &fence), "reset_f").unwrap();
    };

    // 1. gemv_tetrad_dp4a (vectorized 128-bit Uvec4RoBuf + tail loop) across M=1..4 & K=64,96,160,512
    for &(n, k, use_bq8) in &[
        (32usize, 64usize, false),
        (32usize, 96usize, true),
        (64usize, 160usize, false),
        (64usize, 512usize, true),
    ] {
        let mut x_f32_all = vec![0.0f32; 4 * k];
        for (i, v) in x_f32_all.iter_mut().enumerate() {
            *v = ((i.wrapping_mul(19) % 41) as f32 - 20.0) * 0.05;
        }
        let mut w_u16 = vec![0u16; n * k];
        for r in 0..n {
            for c in 0..k {
                let f = ((r.wrapping_mul(31).wrapping_add(c.wrapping_mul(13)) % 29) as f32 - 14.0) * 0.04;
                w_u16[r * k + c] = f32_to_bf16(f);
            }
        }
        let w_bytes = unsafe {
            std::slice::from_raw_parts(w_u16.as_ptr() as *const u8, w_u16.len() * 2)
        };
        let mut panel = if use_bq8 {
            let plen = q8_0_payload_len_checked(k, n).unwrap();
            let mut buf = vec![0u8; plen];
            requant_16bit_tensor_to_blockq8_panel_into(w_bytes, GgmlType::BF16, k, n, 2, &mut buf)
                .unwrap();
            buf
        } else {
            let plen = rowq8_payload_len_checked(k, n).unwrap();
            let mut buf = vec![0u8; plen];
            requant_16bit_tensor_to_rowq8_panel_into(w_bytes, GgmlType::BF16, k, n, 2, &mut buf)
                .unwrap();
            buf
        };
        let _ = &mut panel;
        let w_ref = panel_to_f32_reference(&panel, n, k, use_bq8);
        let bias: Vec<f32> = (0..n).map(|i| (i as f32 - 10.0) * 0.01).collect();
        let x_buf = alloc_host_bda((4 * k * 4) as u64);
        let q8_buf = alloc_host_bda((4 * (k / 32) * 40) as u64);
        let w_buf = alloc_host_bda(panel.len() as u64);
        let b_buf = alloc_host_bda((n * 4) as u64);
        let out_buf = alloc_host_bda((4 * n * 4) as u64);
        let g_buf = alloc_host_bda((k * 4) as u64);
        unsafe {
            std::ptr::copy_nonoverlapping(x_f32_all.as_ptr() as *const u8, x_buf.mapped_ptr, x_f32_all.len() * 4);
            std::ptr::copy_nonoverlapping(panel.as_ptr(), w_buf.mapped_ptr, panel.len());
            std::ptr::copy_nonoverlapping(bias.as_ptr() as *const u8, b_buf.mapped_ptr, n * 4);
            for c in 0..k {
                *(g_buf.mapped_ptr as *mut f32).add(c) = 1.0;
            }
        }
        for m in 1..=4usize {
            let norm_pc = RmsNormQuantPc {
                x_ptr: x_buf.device_address,
                res_ptr: 0,
                gamma_ptr: g_buf.device_address,
                out_f32_ptr: 0,
                out_q8_ptr: q8_buf.device_address,
                out_f16_ptr: 0,
                m: m as u32,
                k: k as u32,
                eps: 1e-6,
                flags: 2u32 | 16u32,
            };
            dispatch_single(
                ctx.pipelines.rmsnorm_quant_q8_1,
                (&norm_pc as *const RmsNormQuantPc) as *const _,
                std::mem::size_of::<RmsNormQuantPc>() as u32,
                m as u32,
                1,
            );
            for &add_res in &[false, true] {
                let res_init = 0.25f32;
                unsafe {
                    for idx in 0..(m * n) {
                        *(out_buf.mapped_ptr as *mut f32).add(idx) = res_init;
                    }
                }
                let gemv_pc = TetradGemmPc {
                    w_ptr: w_buf.device_address,
                    x_q8_ptr: q8_buf.device_address,
                    bias_ptr: b_buf.device_address,
                    out_ptr: out_buf.device_address,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    flags: (if use_bq8 { 1u32 } else { 0u32 }) | (if add_res { 2u32 } else { 0u32 }),
                };
                dispatch_single(
                    ctx.pipelines.gemv_tetrad_dp4a,
                    (&gemv_pc as *const TetradGemmPc) as *const _,
                    std::mem::size_of::<TetradGemmPc>() as u32,
                    (n / 4) as u32,
                    1,
                );
                let out_slice = unsafe { std::slice::from_raw_parts(out_buf.mapped_ptr as *const f32, m * n) };
                let mut ref_out = vec![0.0f32; m * n];
                for mi in 0..m {
                    for ni in 0..n {
                        let mut sum = 0.0f32;
                        for ki in 0..k {
                            sum += x_f32_all[mi * k + ki] * w_ref[ni * k + ki];
                        }
                        ref_out[mi * n + ni] = sum + bias[ni] + if add_res { res_init } else { 0.0 };
                    }
                }
                let cos = cosine_similarity_f32(&ref_out, out_slice);
                assert!(
                    cos >= 0.9995,
                    "gemv_tetrad_dp4a parity M={} N={} K={} bq8={} add_res={}: cos={}",
                    m,
                    n,
                    k,
                    use_bq8,
                    add_res,
                    cos
                );
            }
        }
        unsafe {
            for mut b in [x_buf, q8_buf, w_buf, b_buf, out_buf, g_buf] {
                b.destroy(ctx.device, &ctx.fns);
            }
        }
    }

    // 2. rmsnorm_quant_q8_1 `x_is_bf16` (64) + `write_x_f32_to_res` (128) parity vs F32 path
    {
        let m = 4usize;
        let k = 128usize;
        let mut x_bf16 = vec![0u16; m * k];
        let mut x_f32 = vec![0.0f32; m * k];
        for i in 0..(m * k) {
            let b = f32_to_bf16(((i % 37) as f32 - 18.0) * 0.11);
            x_bf16[i] = b;
            x_f32[i] = f32::from_bits((b as u32) << 16);
        }
        let gamma: Vec<f32> = (0..k).map(|i| 0.8 + (i as f32) * 0.003).collect();
        let x_bf16_buf = alloc_host_bda((m * k * 2) as u64);
        let x_f32_buf = alloc_host_bda((m * k * 4) as u64);
        let res_f32_buf = alloc_host_bda((m * k * 4) as u64);
        let g_buf = alloc_host_bda((k * 4) as u64);
        let f16_a = alloc_host_bda((m * k * 2) as u64);
        let f16_b = alloc_host_bda((m * k * 2) as u64);
        let q8_a = alloc_host_bda((m * (k / 32) * 40) as u64);
        let q8_b = alloc_host_bda((m * (k / 32) * 40) as u64);
        unsafe {
            std::ptr::copy_nonoverlapping(x_bf16.as_ptr() as *const u8, x_bf16_buf.mapped_ptr, m * k * 2);
            std::ptr::copy_nonoverlapping(x_f32.as_ptr() as *const u8, x_f32_buf.mapped_ptr, m * k * 4);
            std::ptr::copy_nonoverlapping(gamma.as_ptr() as *const u8, g_buf.mapped_ptr, k * 4);
        }
        let pc_f32 = RmsNormQuantPc {
            x_ptr: x_f32_buf.device_address,
            res_ptr: 0,
            gamma_ptr: g_buf.device_address,
            out_f32_ptr: 0,
            out_q8_ptr: q8_a.device_address,
            out_f16_ptr: f16_a.device_address,
            m: m as u32,
            k: k as u32,
            eps: 1e-6,
            flags: 2u32 | 32u32,
        };
        dispatch_single(
            ctx.pipelines.rmsnorm_quant_q8_1,
            (&pc_f32 as *const RmsNormQuantPc) as *const _,
            std::mem::size_of::<RmsNormQuantPc>() as u32,
            m as u32,
            1,
        );
        let pc_bf16 = RmsNormQuantPc {
            x_ptr: x_bf16_buf.device_address,
            res_ptr: res_f32_buf.device_address,
            gamma_ptr: g_buf.device_address,
            out_f32_ptr: 0,
            out_q8_ptr: q8_b.device_address,
            out_f16_ptr: f16_b.device_address,
            m: m as u32,
            k: k as u32,
            eps: 1e-6,
            flags: 2u32 | 32u32 | 64u32 | 128u32,
        };
        dispatch_single(
            ctx.pipelines.rmsnorm_quant_q8_1,
            (&pc_bf16 as *const RmsNormQuantPc) as *const _,
            std::mem::size_of::<RmsNormQuantPc>() as u32,
            m as u32,
            1,
        );
        unsafe {
            let unpacked = std::slice::from_raw_parts(res_f32_buf.mapped_ptr as *const f32, m * k);
            assert_eq!(unpacked, x_f32.as_slice(), "write_x_f32 must match exact F32 bits");
            let a_u16 = std::slice::from_raw_parts(f16_a.mapped_ptr as *const u16, m * k);
            let b_u16 = std::slice::from_raw_parts(f16_b.mapped_ptr as *const u16, m * k);
            for i in 0..(m * k) {
                let d = (f16_to_f32(a_u16[i]) - f16_to_f32(b_u16[i])).abs();
                assert!(d <= 1e-3, "rmsnorm BF16 vs F32 f16 mismatch at {}: {}", i, d);
            }
            let qa = std::slice::from_raw_parts(q8_a.mapped_ptr, m * (k / 32) * 40);
            let qb = std::slice::from_raw_parts(q8_b.mapped_ptr, m * (k / 32) * 40);
            assert_eq!(qa, qb, "rmsnorm BF16 vs F32 Q8_1 bytes must match bit-exact");
            for mut b in [x_bf16_buf, x_f32_buf, res_f32_buf, g_buf, f16_a, f16_b, q8_a, q8_b] {
                b.destroy(ctx.device, &ctx.fns);
            }
        }
    }

    // 3. qknorm_rope_hm_pack split q_only | kv_only vs combined fused dispatch bit-exact check
    {
        let m = 8usize;
        let h_q = 4usize;
        let h_kv = 2usize;
        let hd = 64usize;
        let p_tgt = m - 1;
        let q_init: Vec<f32> = (0..(m * h_q * hd)).map(|i| ((i % 23) as f32 - 11.0) * 0.1).collect();
        let k_tm: Vec<f32> = (0..(m * h_kv * hd)).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
        let v_tm: Vec<f32> = (0..(m * h_kv * hd)).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
        let qg: Vec<f32> = vec![1.1f32; hd];
        let kg: Vec<f32> = vec![0.9f32; hd];
        let cos_t: Vec<f32> = (0..(m * (hd / 2))).map(|i| (i as f32 * 0.1).cos()).collect();
        let sin_t: Vec<f32> = (0..(m * (hd / 2))).map(|i| (i as f32 * 0.1).sin()).collect();

        let q_comb = alloc_host_bda((h_q * hd * 4) as u64);
        let q_split = alloc_host_bda((h_q * hd * 4) as u64);
        let k_in = alloc_host_bda((k_tm.len() * 4) as u64);
        let v_in = alloc_host_bda((v_tm.len() * 4) as u64);
        let kh_comb = alloc_host_bda((k_tm.len() * 2) as u64);
        let vh_comb = alloc_host_bda((v_tm.len() * 2) as u64);
        let kh_split = alloc_host_bda((k_tm.len() * 2) as u64);
        let vh_split = alloc_host_bda((v_tm.len() * 2) as u64);
        let qg_b = alloc_host_bda((hd * 4) as u64);
        let kg_b = alloc_host_bda((hd * 4) as u64);
        let cos_b = alloc_host_bda((cos_t.len() * 4) as u64);
        let sin_b = alloc_host_bda((sin_t.len() * 4) as u64);
        unsafe {
            let pt_off = p_tgt * h_q * hd * 4;
            std::ptr::copy_nonoverlapping(q_init[p_tgt * h_q * hd..].as_ptr() as *const u8, q_comb.mapped_ptr, h_q * hd * 4);
            std::ptr::copy_nonoverlapping(q_init[p_tgt * h_q * hd..].as_ptr() as *const u8, q_split.mapped_ptr, h_q * hd * 4);
            let _ = pt_off;
            std::ptr::copy_nonoverlapping(k_tm.as_ptr() as *const u8, k_in.mapped_ptr, k_tm.len() * 4);
            std::ptr::copy_nonoverlapping(v_tm.as_ptr() as *const u8, v_in.mapped_ptr, v_tm.len() * 4);
            std::ptr::copy_nonoverlapping(qg.as_ptr() as *const u8, qg_b.mapped_ptr, hd * 4);
            std::ptr::copy_nonoverlapping(kg.as_ptr() as *const u8, kg_b.mapped_ptr, hd * 4);
            std::ptr::copy_nonoverlapping(cos_t.as_ptr() as *const u8, cos_b.mapped_ptr, cos_t.len() * 4);
            std::ptr::copy_nonoverlapping(sin_t.as_ptr() as *const u8, sin_b.mapped_ptr, sin_t.len() * 4);
        }

        let comb_pc = QkNormRopePc {
            q_ptr: q_comb.device_address,
            k_tm_ptr: k_in.device_address,
            v_tm_ptr: v_in.device_address,
            k_hm_ptr: kh_comb.device_address,
            v_hm_ptr: vh_comb.device_address,
            q_norm_ptr: qg_b.device_address,
            k_norm_ptr: kg_b.device_address,
            cos_ptr: cos_b.device_address,
            sin_ptr: sin_b.device_address,
            q_pos_ptr: 0,
            m: m as u32,
            h_q: h_q as u32,
            h_kv: h_kv as u32,
            head_dim: hd as u32,
            kv_stride: m as u32,
            kv_write_offset: 0,
            pos_offset: 0,
            eps: 1e-6,
            flags: 1u32 | 2u32 | 4u32,
            q_slice_pos: p_tgt as u32,
        };
        dispatch_single(
            ctx.pipelines.qknorm_rope_hm_pack,
            (&comb_pc as *const QkNormRopePc) as *const _,
            std::mem::size_of::<QkNormRopePc>() as u32,
            (h_q + h_kv) as u32,
            m as u32,
        );

        let q_only_pc = QkNormRopePc {
            q_ptr: q_split.device_address,
            k_tm_ptr: k_in.device_address,
            v_tm_ptr: v_in.device_address,
            k_hm_ptr: kh_split.device_address,
            v_hm_ptr: vh_split.device_address,
            q_norm_ptr: qg_b.device_address,
            k_norm_ptr: kg_b.device_address,
            cos_ptr: cos_b.device_address,
            sin_ptr: sin_b.device_address,
            q_pos_ptr: 0,
            m: 1,
            h_q: h_q as u32,
            h_kv: h_kv as u32,
            head_dim: hd as u32,
            kv_stride: m as u32,
            kv_write_offset: 0,
            pos_offset: 0,
            eps: 1e-6,
            flags: 1u32 | 2u32 | 4u32 | 16u32,
            q_slice_pos: p_tgt as u32,
        };
        dispatch_single(
            ctx.pipelines.qknorm_rope_hm_pack,
            (&q_only_pc as *const QkNormRopePc) as *const _,
            std::mem::size_of::<QkNormRopePc>() as u32,
            h_q as u32,
            1,
        );
        let kv_only_pc = QkNormRopePc {
            m: m as u32,
            flags: 1u32 | 4u32 | 8u32,
            q_slice_pos: 0,
            ..q_only_pc
        };
        dispatch_single(
            ctx.pipelines.qknorm_rope_hm_pack,
            (&kv_only_pc as *const QkNormRopePc) as *const _,
            std::mem::size_of::<QkNormRopePc>() as u32,
            h_kv as u32,
            m as u32,
        );
        unsafe {
            assert_eq!(
                std::slice::from_raw_parts(q_comb.mapped_ptr as *const u32, h_q * hd),
                std::slice::from_raw_parts(q_split.mapped_ptr as *const u32, h_q * hd)
            );
            assert_eq!(
                std::slice::from_raw_parts(kh_comb.mapped_ptr, k_tm.len() * 2),
                std::slice::from_raw_parts(kh_split.mapped_ptr, k_tm.len() * 2)
            );
            assert_eq!(
                std::slice::from_raw_parts(vh_comb.mapped_ptr, v_tm.len() * 2),
                std::slice::from_raw_parts(vh_split.mapped_ptr, v_tm.len() * 2)
            );
            for mut b in [q_comb, q_split, k_in, v_in, kh_comb, vh_comb, kh_split, vh_split, qg_b, kg_b, cos_b, sin_b] {
                b.destroy(ctx.device, &ctx.fns);
            }
        }
    }

    unsafe {
        (ctx.fns.destroy_fence)(ctx.device, fence, std::ptr::null());
        (ctx.fns.destroy_command_pool)(ctx.device, cmd_pool, std::ptr::null());
    }

    // 4. End-to-end VK_KHR_shader_clock + BAR1 BF16 parity across 4-layer & 1-layer models + prefix cache + batch
    for &num_layers in &[4usize, 1usize] {
        let geru_path = temp_test_path(&format!("vk_coopmat_{}l.geru", num_layers));
        build_synthetic_geru_container(&geru_path, num_layers);

        let mut cpu = GeruEngine::open(
            &geru_path,
            EngineConfig {
                device: DevicePreference::Cpu,
                num_threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
        let mut gpu = GeruEngine::open(
            &geru_path,
            EngineConfig {
                device: DevicePreference::Gpu,
                num_threads: 2,
                ..Default::default()
            },
        )
        .unwrap();

        let toks: Vec<u32> = (0..64u32).map(|i| 10 + (i % 240)).collect();

        // Default un-clocked profiled pass leaves shader_clock_breakdown = None
        gpu.reset_deep_profiler();
        let (emb_unclk, _, _) = gpu.embed_tokens_with_profile(&toks, false).unwrap();
        let gp_unclk = gpu.gpu_detailed_profile().unwrap().clone();
        assert!(gp_unclk.shader_clock_breakdown.is_none());

        // Opt-in VK_KHR_shader_clock profiled pass on 4-layer model
        if num_layers == 4 && ctx.device_info.has_coopmat && ctx.device_info.has_shader_clock && ctx.device_info.has_shader_buffer_int64_atomics {
            gpu.set_gpu_shader_clock(true);
            gpu.reset_deep_profiler();
            let (emb_clk, _, _) = gpu.embed_tokens_with_profile(&toks, false).unwrap();
            gpu.set_gpu_shader_clock(false);

            let max_clk_diff = emb_unclk
                .fp32
                .iter()
                .zip(emb_clk.fp32.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_clk_diff < 1e-4,
                "shader-clock kernels must remain numerically equivalent (max_diff={})",
                max_clk_diff
            );

            let gp_clk = gpu.gpu_detailed_profile().unwrap().clone();
            let clk = gp_clk
                .shader_clock_breakdown
                .as_ref()
                .expect("VK_KHR_shader_clock breakdown expected when enabled");
            assert!(clk.total_cycles > 0);
            let pct_sum = clk.gmem_wait_pct
                + clk.smem_rw_pct
                + clk.dequant_alu_pct
                + clk.mma_math_pct
                + clk.barrier_epilogue_pct;
            assert!(
                (99.5..=100.5).contains(&pct_sum),
                "5-bucket percentages must sum to 100%, got {}",
                pct_sum
            );
            if gpu.active_backend() == "Vulkan" {
                assert_eq!(clk.per_kernel.len(), 4);
            } else {
                assert!(clk.per_kernel.len() >= 4);
            }
            assert!(clk.per_kernel.iter().all(|k| k.total_cycles > 0));
            let ascii = gp_clk.format_ascii();
            let md = gp_clk.format_markdown("Vulkan ShaderClock Test");
            assert!(ascii.contains("Shader Clock Breakdown"));
            assert!(ascii.contains("gmem_wait="));
            assert!(md.contains("Shader Clock Cycle Breakdown"));
            assert!(md.contains("barrier_epilogue"));
            if gpu.active_backend() == "Vulkan" {
                assert!(ascii.contains("VK_KHR_shader_clock"));
                assert!(md.contains("VK_KHR_shader_clock"));
            } else {
                assert!(ascii.contains("%clock"));
                assert!(md.contains("%clock"));
            }
        }

        // Verify BAR1 BF16 parity on embed_tokens, embed_batch, build_prefix_cache, embed_with_prefix_cache
        let (c_emb, _, _) = cpu.embed_tokens_with_profile(&toks, false).unwrap();
        let cos_emb = cosine_similarity_f32(&c_emb.fp32, &emb_unclk.fp32);
        assert!(cos_emb >= 0.9990, "layers={} embed_tokens cos={}", num_layers, cos_emb);

        let short_batch = ["Hello world Vulkan GPU", "streaming alpha beta"];
        let (c_short, _) = cpu.embed_batch(&short_batch).unwrap();
        let (g_short, _) = gpu.embed_batch(&short_batch).unwrap();
        for (i, (cb, gb)) in c_short.iter().zip(g_short.iter()).enumerate() {
            let (g_single, _) = gpu.embed(short_batch[i]).unwrap();
            let cos_single_gpu = cosine_similarity_f32(&g_single.fp32, &gb.fp32);
            let cos = cosine_similarity_f32(&cb.fp32, &gb.fp32);
            // With Tensor Core activation lowered to M >= 8, `short_batch` (M >= 8) executes CoopMat/IMMA
            // while single item[1] ("streaming alpha beta", M <= 4) uses DP4A Q8_1 (matching `batch` below).
            assert!(
                cos_single_gpu >= 0.9980,
                "layers={} short_batch[{}] vs single GPU cos={}",
                num_layers, i, cos_single_gpu
            );
            // CUDA on-load repacks synthetic Blockq8Tetrad (32w scales) to GpuTcI8Group128 (128w scales) at d_model=64 without Hadamard.
            let min_cos = if gpu.active_backend() == "CUDA" { 0.9940 } else { 0.9980 };
            assert!(cos >= min_cos, "layers={} short_batch[{}] cos={}", num_layers, i, cos);
        }

        let batch = [
            "Hello world Vulkan GPU",
            "streaming alpha beta",
            "Vulkan cooperative matrix shared memory GEMM throughput benchmark",
        ];
        let (c_batch, _) = cpu.embed_batch(&batch).unwrap();
        let (g_batch, _) = gpu.embed_batch(&batch).unwrap();
        for (i, (cb, gb)) in c_batch.iter().zip(g_batch.iter()).enumerate() {
            let (g_single, _) = gpu.embed(batch[i]).unwrap();
            let cos_single_gpu = cosine_similarity_f32(&g_single.fp32, &gb.fp32);
            let cos = cosine_similarity_f32(&cb.fp32, &gb.fp32);
            assert!(
                cos_single_gpu >= 0.9980,
                "layers={} batch[{}] vs single GPU cos={}",
                num_layers, i, cos_single_gpu
            );
            let min_batch_cos = if gpu.active_backend() == "CUDA" { 0.9940 } else { 0.9990 };
            assert!(cos >= min_batch_cos, "layers={} batch[{}] cos={}", num_layers, i, cos);
        }

        let pfx = gpu.build_prefix_cache("Hello world Vulkan GPU ").unwrap();
        let c_sfx = cpu.embed("Hello world Vulkan GPU alpha beta").unwrap();
        let g_sfx = gpu.embed_with_prefix_cache(&pfx, "alpha beta").unwrap();
        let cos_pfx = cosine_similarity_f32(&c_sfx.0.fp32, &g_sfx.0.fp32);
        let min_pfx_cos = if gpu.active_backend() == "CUDA" { 0.9970 } else { 0.9990 };
        assert!(cos_pfx >= min_pfx_cos, "layers={} prefix cache cos={}", num_layers, cos_pfx);

        drop(cpu);
        drop(gpu);
        let _ = std::fs::remove_file(&geru_path);
    }
}

