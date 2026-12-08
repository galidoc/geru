// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Integration tests for encoder/reranker parity, chunked causal prefill, zero-layer cache, and row m128 kernels.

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
fn test_encoder_cls_seq3_imma_per_row_and_out_of_range_pos_tt_parity() {
    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan || geru_rt::gpu::cuda_backend::CudaContext::global().is_err() {
        return;
    }
    let enc_path = temp_test_path("bert_cls.gguf");
    // BERT MHA without explicit head_count_kv, PoolingType::Cls (u32=2), post_norm=true, max_pos=4, token_types=2.
    build_custom_encoder_gguf(
        &enc_path,
        "bert",
        128,
        256,
        2,
        2,
        true,
        false,
        false,
        2,
        false,
        false,
        false,
        4,
        2,
    );
    let gguf = geru_rt::gguf::GgufModel::load(&enc_path).expect("parse BERT MHA GGUF");
    assert_eq!(gguf.hyperparams.head_count_kv, gguf.hyperparams.head_count);
    assert_eq!(gguf.hyperparams.pooling_type, geru_rt::gguf::PoolingType::Cls);

    let mut cpu = GeruEngine::open(
        &enc_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .expect("open BERT CPU");
    let mut cuda = GeruEngine::open(
        &enc_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cuda,
            ..Default::default()
        },
    )
    .expect("open BERT CUDA");
    assert_eq!(cuda.active_backend(), "CUDA");

    // 1. seq_len = 3 (<= 4) with PoolingType::Cls -> exercises L-1 m_active = 1 (gu_out_g32 == true).
    let tok3 = [101u32, 7, 102];
    let seg3 = [0u32, 1, 0];
    let (e_cpu3, _) = cpu.embed_tokens_with_segment_ids(&tok3, Some(&seg3), false).expect("cpu seq3");
    let (e_cu3, _) = cuda.embed_tokens_with_segment_ids(&tok3, Some(&seg3), false).expect("cuda seq3");
    let cos3 = cosine_similarity_f32(&e_cpu3.fp32, &e_cu3.fp32);
    let diff3 = e_cpu3
        .fp32
        .iter()
        .zip(&e_cu3.fp32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(cos3 >= 0.999 && diff3 < 0.015, "CLS seq3 g32 parity cos={cos3} diff={diff3}");

    // 2. GERU_GPU_IMMA_PER_ROW=1 honors bit 9 (512) in layernorm_quant_i8 + gelu_quant_i8 on m_active=3 and m_active=1.
    {
        let _imma_row = EnvVarGuard::set("GERU_GPU_IMMA_PER_ROW", "1");
        let (e_cu_row, _) = cuda
            .embed_tokens_with_segment_ids(&tok3, Some(&seg3), false)
            .expect("cuda imma_per_row seq3");
        let cos_row = cosine_similarity_f32(&e_cpu3.fp32, &e_cu_row.fp32);
        let diff_row = e_cpu3
            .fp32
            .iter()
            .zip(&e_cu_row.fp32)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            cos_row >= 0.995 && diff_row < 0.025,
            "CLS seq3 IMMA_PER_ROW=1 d128 parity cos={cos_row} diff={diff_row}"
        );
    }

    // 2b. d_model = 256 exercises g128 (2 scales/row) vs bit-9 per-row (1 scale/row) mismatch guard.
    let enc256_path = temp_test_path("bert_cls_256.gguf");
    build_custom_encoder_gguf(
        &enc256_path,
        "bert",
        256,
        512,
        4,
        4,
        false,
        true,
        false,
        2,
        false,
        false,
        false,
        16,
        2,
    );
    {
        let _imma_row = EnvVarGuard::set("GERU_GPU_IMMA_PER_ROW", "1");
        let mut cpu256 = GeruEngine::open(
            &enc256_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Cpu,
                ..Default::default()
            },
        )
        .expect("open BERT256 CPU");
        let mut cu256 = GeruEngine::open(
            &enc256_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Cuda,
                ..Default::default()
            },
        )
        .expect("open BERT256 CUDA");
        let (c256, _) = cpu256.embed_tokens_with_segment_ids(&tok3, Some(&seg3), false).expect("cpu256 seq3");
        let (g256, _) = cu256.embed_tokens_with_segment_ids(&tok3, Some(&seg3), false).expect("cuda256 seq3");
        let cos256 = cosine_similarity_f32(&c256.fp32, &g256.fp32);
        let diff256 = c256.fp32.iter().zip(&g256.fp32).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            cos256 >= 0.99 && diff256 < 0.025,
            "CLS seq3 IMMA_PER_ROW=1 d256 parity cos={cos256} diff={diff256}"
        );
    }
    let _ = std::fs::remove_file(&enc256_path);

    // 3. Out-of-range position_embd (seq_len=6 > max_pos=4) and token_type_ids (>= token_types_rows=2) skip cleanly.
    let tok6 = [101u32, 5, 11, 22, 33, 102];
    let seg6_a = [0u32, 1, 2, 7, 1, 0];
    let seg6_b = [0u32, 1, 42, 99, 1, 0];
    let (e_cpu6a, _) = cpu.embed_tokens_with_segment_ids(&tok6, Some(&seg6_a), false).expect("cpu oob a");
    let (e_cpu6b, _) = cpu.embed_tokens_with_segment_ids(&tok6, Some(&seg6_b), false).expect("cpu oob b");
    let (e_cu6a, _) = cuda.embed_tokens_with_segment_ids(&tok6, Some(&seg6_a), false).expect("cuda oob a");
    let (e_cu6b, _) = cuda.embed_tokens_with_segment_ids(&tok6, Some(&seg6_b), false).expect("cuda oob b");
    assert_eq!(e_cpu6a.fp32, e_cpu6b.fp32, "CPU must skip out-of-range token_types without clamping");
    assert_eq!(e_cu6a.fp32, e_cu6b.fp32, "CUDA must skip out-of-range token_types without clamping");
    let cos6 = cosine_similarity_f32(&e_cpu6a.fp32, &e_cu6a.fp32);
    let diff6 = e_cpu6a
        .fp32
        .iter()
        .zip(&e_cu6a.fp32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(cos6 >= 0.999 && diff6 < 0.015, "OOB pos/token_types parity cos={cos6} diff={diff6}");

    drop(cuda);
    drop(cpu);
    let _ = std::fs::remove_file(&enc_path);
}

#[test]
fn test_nomic_fused_qkv_and_bert_mha_gguf_parity() {
    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan || geru_rt::gpu::cuda_backend::CudaContext::global().is_err() {
        return;
    }
    let nomic_path = temp_test_path("nomic_fused_qkv.gguf");
    // Nomic-BERT with fused blk.{l}.attn_qkv.weight/.bias, missing head_count_kv, PoolingType::Mean (1), pre-norm.
    build_custom_encoder_gguf(
        &nomic_path,
        "nomic-bert",
        128,
        256,
        2,
        2,
        false,
        true,
        false,
        1,
        false,
        true,
        false,
        32,
        2,
    );
    let gguf = geru_rt::gguf::GgufModel::load(&nomic_path).expect("open fused QKV Nomic GGUF");
    assert_eq!(gguf.hyperparams.head_count_kv, gguf.hyperparams.head_count);
    assert!(gguf.hyperparams.use_layer_norm);
    assert_eq!(gguf.layers.len(), 2);
    for l in &gguf.layers {
        assert!(l.attn_q.is_some() && l.attn_k.is_some() && l.attn_v.is_some());
        assert!(l.attn_q_bias.is_some() && l.attn_k_bias.is_some() && l.attn_v_bias.is_some());
    }

    let mut cpu = GeruEngine::open(
        &nomic_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .expect("open Nomic CPU");
    let mut cuda = GeruEngine::open(
        &nomic_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cuda,
            ..Default::default()
        },
    )
    .expect("open Nomic CUDA");
    assert_eq!(cuda.active_backend(), "CUDA");

    let tokens = [101u32, 3, 9, 15, 27, 102];
    let (e_cpu, _) = cpu.embed_tokens(&tokens, false).expect("nomic cpu embed");
    let (e_cu, _) = cuda.embed_tokens(&tokens, false).expect("nomic cuda embed");
    let cos = cosine_similarity_f32(&e_cpu.fp32, &e_cu.fp32);
    let diff = e_cpu
        .fp32
        .iter()
        .zip(&e_cu.fp32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(cos >= 0.999 && diff < 0.015, "Nomic fused attn_qkv CPU/CUDA parity cos={cos} diff={diff}");

    drop(cuda);
    drop(cpu);
    let _ = std::fs::remove_file(&nomic_path);
}


#[test]
fn test_rerank_with_mrl_dim_cuda_and_vulkan() {
    let gguf_path = temp_test_path("rerank_mrl.gguf");
    build_synthetic_rerank_gguf(&gguf_path, false);
    let oob_path = temp_test_path("rerank_oob.gguf");
    build_synthetic_rerank_gguf(&oob_path, true);

    let docs = [
        "CUDA PTX kernels accelerate rerankers cleanly.",
        "Unrelated weather forecast note.",
    ];

    let mut cpu_eng = GeruEngine::open(
        &gguf_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cpu,
            mrl_dim: Some(64),
            ..Default::default()
        },
    )
    .expect("open CPU rerank MRL");
    let (rr_cpu, _) = cpu_eng.rerank("Relevance", "CUDA kernels", &docs).expect("cpu rerank");
    assert!(
        rr_cpu.iter().all(|r| (r.score - 0.5).abs() > 1e-4),
        "expected calibrated non-0.5 scores from output.weight, got {:?}",
        rr_cpu
    );
    let (emb_cpu_mrl, _) = cpu_eng.embed("check mrl dimension").expect("cpu embed mrl");
    assert_eq!(emb_cpu_mrl.fp32.len(), 64);

    // Vulkan with mrl_dim = Some(64) vs Vulkan without mrl_dim + error propagation on out-of-bounds head row.
    if VulkanContext::global().is_ok() {
        let _g = EnvVarGuard::set("GERU_GPU_BACKEND", "vulkan");
        let mut vk_ref = GeruEngine::open(
            &gguf_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Gpu,
                mrl_dim: None,
                ..Default::default()
            },
        )
        .expect("open Vulkan rerank ref");
        let (rr_vk_ref, _) = vk_ref.rerank("Relevance", "CUDA kernels", &docs).expect("vulkan ref rerank");

        let mut vk_eng = GeruEngine::open(
            &gguf_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Gpu,
                mrl_dim: Some(64),
                ..Default::default()
            },
        )
        .expect("open Vulkan rerank MRL");
        assert_eq!(vk_eng.active_backend(), "Vulkan");
        let (emb_vk_pre, _) = vk_eng.embed("warmup mrl").expect("vulkan embed pre");
        assert_eq!(emb_vk_pre.fp32.len(), 64);

        let (rr_vk, _) = vk_eng.rerank("Relevance", "CUDA kernels", &docs).expect("vulkan rerank");
        for idx in 0..docs.len() {
            let vc = rr_vk.iter().find(|r| r.candidate_idx == idx).unwrap();
            let vr = rr_vk_ref.iter().find(|r| r.candidate_idx == idx).unwrap();
            let cc = rr_cpu.iter().find(|r| r.candidate_idx == idx).unwrap();
            assert!(
                (vc.score - vr.score).abs() < 1e-4
                    && (vc.score - cc.score).abs() < 0.03
                    && (vc.score - 0.5).abs() > 0.05,
                "Vulkan rerank MRL=64 score mismatch[{}]: vk={} vk_ref={} cpu={}",
                idx,
                vc.score,
                vr.score,
                cc.score
            );
        }
        // Confirm mrl_dim was properly restored after rerank.
        let (emb_vk_post, _) = vk_eng.embed("warmup mrl").expect("vulkan embed post");
        assert_eq!(emb_vk_post.fp32.len(), 64);
        assert!(cosine_similarity_f32(&emb_vk_pre.fp32, &emb_vk_post.fp32) >= 0.9999);

        let mut vk_oob = GeruEngine::open(
            &oob_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Gpu,
                ..Default::default()
            },
        )
        .expect("open Vulkan OOB rerank");
        let err = vk_oob
            .rerank("Relevance", "CUDA kernels", &docs)
            .expect_err("Vulkan rerank must propagate scorer error instead of defaulting to 0.5");
        assert!(err.to_string().contains("output.weight") || err.to_string().contains("bounds"));
    }

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if !want_vulkan && geru_rt::gpu::cuda_backend::CudaContext::global().is_ok() {
        let mut cu_ref = GeruEngine::open(
            &gguf_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Cuda,
                mrl_dim: None,
                ..Default::default()
            },
        )
        .expect("open CUDA rerank ref");
        let (rr_cu_ref, _) = cu_ref.rerank("Relevance", "CUDA kernels", &docs).expect("cuda ref rerank");

        let mut cu_mrl = GeruEngine::open(
            &gguf_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Cuda,
                mrl_dim: Some(64),
                ..Default::default()
            },
        )
        .expect("open CUDA rerank MRL");
        assert_eq!(cu_mrl.active_backend(), "CUDA");
        let (emb_cu_pre, _) = cu_mrl.embed("warmup mrl").expect("cuda embed pre");
        assert_eq!(emb_cu_pre.fp32.len(), 64);

        let (rr_cu_mrl, _) = cu_mrl.rerank("Relevance", "CUDA kernels", &docs).expect("cuda mrl rerank");
        for idx in 0..docs.len() {
            let cm = rr_cu_mrl.iter().find(|r| r.candidate_idx == idx).unwrap();
            let cr = rr_cu_ref.iter().find(|r| r.candidate_idx == idx).unwrap();
            let cc = rr_cpu.iter().find(|r| r.candidate_idx == idx).unwrap();
            assert!(
                (cm.score - cr.score).abs() < 1e-4
                    && (cm.score - cc.score).abs() < 0.03
                    && (cm.score - 0.5).abs() > 0.05,
                "CUDA rerank MRL=64 score mismatch[{}]: cu_mrl={} cu_ref={} cpu={}",
                idx,
                cm.score,
                cr.score,
                cc.score
            );
        }
        let (emb_cu_post, _) = cu_mrl.embed("warmup mrl").expect("cuda embed post");
        assert_eq!(emb_cu_post.fp32.len(), 64);
        assert!(cosine_similarity_f32(&emb_cu_pre.fp32, &emb_cu_post.fp32) >= 0.9999);

        let mut cu_oob = GeruEngine::open(
            &oob_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Cuda,
                ..Default::default()
            },
        )
        .expect("open CUDA OOB rerank");
        let err = cu_oob
            .rerank("Relevance", "CUDA kernels", &docs)
            .expect_err("CUDA rerank must propagate scorer error instead of defaulting to 0.5");
        assert!(err.to_string().contains("output.weight") || err.to_string().contains("bounds"));
    }

    drop(cpu_eng);
    let _ = std::fs::remove_file(&gguf_path);
    let _ = std::fs::remove_file(&oob_path);
}


#[test]
fn test_encoder_layernorm_gelu_pos_token_types_parity() {
    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));

    for (label, post_norm, with_out_norm, gelu_tanh) in [
        ("bert_postln_erf", true, false, false),
        ("bert_preln_outnorm_tanh", false, true, true),
    ] {
        let enc_path = temp_test_path(&format!("encoder_{}.gguf", label));
        build_synthetic_encoder_gguf(&enc_path, post_norm, with_out_norm, gelu_tanh);

        if want_vulkan {
            let vk_res = GeruEngine::open(
                &enc_path,
                EngineConfig {
                    num_threads: 2,
                    device: DevicePreference::Gpu,
                    ..Default::default()
                },
            );
            assert!(
                vk_res.is_err(),
                "{}: Vulkan must reject encoder GGUF instead of corrupting output",
                label
            );
            let _ = std::fs::remove_file(&enc_path);
            continue;
        }

        let mut cpu = GeruEngine::open(
            &enc_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Cpu,
                ..Default::default()
            },
        )
        .unwrap();
        let mut cuda = GeruEngine::open(
            &enc_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Cuda,
                strict_cuda: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(cuda.active_backend(), "CUDA");
        assert_eq!(cpu.effective_attention_mask(), AttentionMask::Bidirectional);

        let toks: Vec<u32> = vec![101, 5, 17, 29, 102, 41, 53, 102];
        let seg_mix: Vec<u32> = vec![0, 0, 0, 0, 0, 1, 1, 1];
        let seg_zeros: Vec<u32> = vec![0; toks.len()];

        let (c_mix, _) = cpu.embed_tokens_with_segment_ids(&toks, Some(&seg_mix), false).unwrap();
        let (g_mix, _) = cuda.embed_tokens_with_segment_ids(&toks, Some(&seg_mix), false).unwrap();
        let cos_mix = cosine_similarity_f32(&c_mix.fp32, &g_mix.fp32);
        assert!(
            cos_mix >= 0.999,
            "{} mixed token_types CUDA vs CPU cos={:.6} (< 0.999)",
            label,
            cos_mix
        );

        let (c_none, _) = cpu.embed_tokens(&toks, false).unwrap();
        let (g_none, _) = cuda.embed_tokens(&toks, false).unwrap();
        let cos_none = cosine_similarity_f32(&c_none.fp32, &g_none.fp32);
        assert!(
            cos_none >= 0.999,
            "{} default token_types=None CUDA vs CPU cos={:.6} (< 0.999)",
            label,
            cos_none
        );

        let (g_zero, _) = cuda.embed_tokens_with_segment_ids(&toks, Some(&seg_zeros), false).unwrap();
        let diff_seg = g_mix
            .fp32
            .iter()
            .zip(g_zero.fp32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff_seg > 1e-4,
            "{} changing token_type_ids had no effect (max_diff={})",
            label,
            diff_seg
        );

        drop(cpu);
        drop(cuda);
        let _ = std::fs::remove_file(&enc_path);
    }
}


#[test]
fn test_cuda_vram_prefix_cache_inplace_mutation_and_l2_pinning() {
    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan {
        return;
    }
    let model_path = Path::new("benchmarks/models/harrier-oss-v1-0.6b.geru");
    if !model_path.exists() {
        eprintln!("Skipping causal BF16 prefix cache inplace mutation test (missing Harrier)");
        return;
    }

    let mut cuda_eng = GeruEngine::open(
        model_path,
        EngineConfig {
            num_threads: 4,
            device: DevicePreference::Cuda,
            strict_cuda: true,
            ..Default::default()
        },
    )
    .expect("open Harrier CUDA");
    let mut cpu_eng = GeruEngine::open(
        model_path,
        EngineConfig {
            num_threads: 4,
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .expect("open Harrier CPU");

    let mut pfx = cuda_eng
        .build_prefix_cache("System instruction: verify in-place KV cache invalidation and L2 pinning.")
        .expect("build prefix cache on CUDA");
    let id0 = match cuda_eng.gpu.as_ref().unwrap() {
        geru_rt::gpu::GpuEngine::Cuda(c) => c.vram_prefix_cache_id().expect("id0 after build_prefix_cache"),
        _ => unreachable!(),
    };
    let (out_orig, _) = cuda_eng
        .embed_with_prefix_cache(&pfx, "user query A")
        .expect("initial embed_with_prefix_cache");

    // Mutate layer 0 K/V in-place via `store_layer_kv` keeping exact heap pointer addresses.
    let k0_ptr = pfx.per_layer_k[0].as_ptr();
    let v0_ptr = pfx.per_layer_v[0].as_ptr();
    let mod_k: Vec<f32> = pfx.per_layer_k[0].iter().map(|&v| v + 0.65).collect();
    let mod_v: Vec<f32> = pfx.per_layer_v[0].iter().map(|&v| v - 0.45).collect();
    pfx.store_layer_kv(0, &mod_k, &mod_v).expect("store_layer_kv");
    assert_eq!(pfx.per_layer_k[0].as_ptr(), k0_ptr);
    assert_eq!(pfx.per_layer_v[0].as_ptr(), v0_ptr);

    let (out_mut1_gpu, _) = cuda_eng
        .embed_with_prefix_cache(&pfx, "user query A")
        .expect("post store_layer_kv embed");
    let (out_mut1_cpu, _) = cpu_eng
        .embed_with_prefix_cache(&pfx, "user query A")
        .expect("CPU post store_layer_kv embed");
    let id1 = match cuda_eng.gpu.as_ref().unwrap() {
        geru_rt::gpu::GpuEngine::Cuda(c) => {
            assert_eq!(c.graph_cache_len(), 1, "stale prefix graph must be invalidated");
            c.vram_prefix_cache_id().expect("id1")
        }
        _ => unreachable!(),
    };
    assert!(id1 > id0, "expected vram_prefix_cache_id bump ({id1} > {id0})");
    let delta1 = out_orig
        .fp32
        .iter()
        .zip(&out_mut1_gpu.fp32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(delta1 > 1e-3, "in-place store_layer_kv did not refresh VRAM cache (delta={delta1})");
    let cos1 = cosine_similarity_f32(&out_mut1_cpu.fp32, &out_mut1_gpu.fp32);
    assert!(cos1 >= 0.9995, "in-place store_layer_kv parity cos={cos1}");

    // Mutate layer 1 directly without changing vector allocations/pointers at all.
    pfx.per_layer_k[1][0] += 1.25;
    pfx.per_layer_v[1][0] -= 1.25;
    assert_eq!(pfx.per_layer_k[0].as_ptr(), k0_ptr);
    assert_eq!(pfx.per_layer_v[0].as_ptr(), v0_ptr);

    let (out_mut2_gpu, _) = cuda_eng
        .embed_with_prefix_cache(&pfx, "user query A")
        .expect("post direct slice mutation embed");
    let (out_mut2_cpu, _) = cpu_eng
        .embed_with_prefix_cache(&pfx, "user query A")
        .expect("CPU post direct slice mutation embed");
    let id2 = match cuda_eng.gpu.as_ref().unwrap() {
        geru_rt::gpu::GpuEngine::Cuda(c) => c.vram_prefix_cache_id().expect("id2"),
        _ => unreachable!(),
    };
    assert!(id2 > id1, "direct slice mutation must bump vram_prefix_cache_id ({id2} > {id1})");
    let cos2 = cosine_similarity_f32(&out_mut2_cpu.fp32, &out_mut2_gpu.fp32);
    assert!(cos2 >= 0.9995, "direct slice mutation parity cos={cos2}");
}

#[test]
fn test_auto_device_writes_zero_files_on_cpu_fallback() {
    // Case 1: Out-of-range GPU ordinal masks both CUDA and Vulkan; Auto falls back to CPU
    // cleanly without creating any files in the model directory.
    let dir = temp_test_path("auto_no_gpu_dir");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("auto_no_gpu.gguf");
    generate_canonical_gguf_v3(&gguf_path, ModelArchPreset::MiniTest, Some(2), Some(256))
        .expect("generate MiniTest 2L GGUF");

    {
        let _g_dev = EnvVarGuard::set("GERU_GPU_DEVICE", "99");
        let mut eng = GeruEngine::open(
            &gguf_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Auto,
                ..Default::default()
            },
        )
        .expect("open Auto with masked GPU");
        assert_eq!(eng.active_backend(), "CPU");
        let files: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().to_string())
            .collect();
        assert_eq!(
            files,
            vec!["auto_no_gpu.gguf".to_string()],
            "DevicePreference::Auto on CPU-only host must create 0 extra files"
        );
        let (emb, _) = eng.embed_tokens(&[1, 2, 3, 4], false).expect("CPU fallback embed");
        assert!(!emb.fp32.is_empty());
    }
    let _ = std::fs::remove_dir_all(&dir);

    // Case 2: Under GERU_GPU_BACKEND=vulkan, an encoder GGUF cannot run on Vulkan; Auto falls back
    // to CPU cleanly without creating any extra files.
    let enc_dir = temp_test_path("auto_enc_vk_dir");
    let _ = std::fs::remove_dir_all(&enc_dir);
    std::fs::create_dir_all(&enc_dir).unwrap();
    let enc_path = enc_dir.join("auto_enc_vk.gguf");
    build_synthetic_encoder_gguf(&enc_path, false, true, false);
    {
        let _g_bk = EnvVarGuard::set("GERU_GPU_BACKEND", "vulkan");
        let mut eng = GeruEngine::open(
            &enc_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Auto,
                ..Default::default()
            },
        )
        .expect("open encoder GGUF on Auto with Vulkan-only");
        assert_eq!(eng.active_backend(), "CPU");
        let files: Vec<_> = std::fs::read_dir(&enc_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().to_string())
            .collect();
        assert_eq!(
            files,
            vec!["auto_enc_vk.gguf".to_string()],
            "Auto fallback on encoder GGUF must create 0 extra files"
        );
        let (emb, _) = eng.embed_tokens(&[101, 5, 6, 102], false).expect("encoder CPU fallback embed");
        assert!(!emb.fp32.is_empty());
    }
    let _ = std::fs::remove_dir_all(&enc_dir);
}

#[test]
fn test_cuda_ffn_down_bias_m1_final_layer_parity() {
    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan {
        return;
    }

    let bias_path = temp_test_path("ffn_down_bias_m1.gguf");
    let nobias_path = temp_test_path("ffn_down_nobias_m1.gguf");
    let _ = std::fs::remove_file(&bias_path);
    let _ = std::fs::remove_file(&nobias_path);
    // `include_ffn_gate = false` routes CPU through `embed_tokens_encoder_cpu` -> `safe_matmul_biased`
    // while keeping `!use_layer_norm && !post_norm` so CUDA evaluates the `final_pool_spec` guard.
    build_custom_causal_bf16_gguf(&bias_path, 256, 1024, 2, false, true);
    build_custom_causal_bf16_gguf(&nobias_path, 256, 1024, 2, false, false);

    let mut cpu_bias = GeruEngine::open(
        &bias_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cpu,
            f16_requant: Some(true),
            ..Default::default()
        },
    )
    .expect("open biased causal CPU");
    let mut cu_bias = GeruEngine::open(
        &bias_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cuda,
            strict_cuda: true,
            ..Default::default()
        },
    )
    .expect("open biased causal CUDA");
    let mut cu_nobias = GeruEngine::open(
        &nobias_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cuda,
            strict_cuda: true,
            ..Default::default()
        },
    )
    .expect("open nobias causal CUDA");

    for toks in [&[7u32][..], &[1u32, 2, 3, 4][..]] {
        let (c_b, _) = cpu_bias.embed_tokens(toks, false).expect("cpu biased");
        let (g_b, _) = cu_bias.embed_tokens(toks, false).expect("cuda biased");
        let (g_nb, _) = cu_nobias.embed_tokens(toks, false).expect("cuda nobias");

        let cos = cosine_similarity_f32(&c_b.fp32, &g_b.fp32);
        assert!(
            cos >= 0.999,
            "ffn_down_bias != 0 m_active==1 parity len={} cos={}",
            toks.len(),
            cos
        );
        let bias_effect = g_b
            .fp32
            .iter()
            .zip(&g_nb.fp32)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            bias_effect > 1e-2,
            "ffn_down_bias must affect CUDA m==1 final-layer output (effect={bias_effect})"
        );
    }

    drop(cpu_bias);
    drop(cu_bias);
    drop(cu_nobias);
    let _ = std::fs::remove_file(&bias_path);
    let _ = std::fs::remove_file(&nobias_path);
}

#[test]
fn test_cuda_512t_chunked_causal_prefill_parity() {
    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan {
        return;
    }

    let chunk_path = temp_test_path("512t_chunk_bf16.gguf");
    let _ = std::fs::remove_file(&chunk_path);
    build_custom_causal_bf16_gguf(&chunk_path, 512, 1536, 2, true, false);

    let mut cpu = GeruEngine::open(
        &chunk_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cpu,
            f16_requant: Some(true),
            ..Default::default()
        },
    )
    .expect("open chunked test GGUF CPU");
    let mut cuda_res = GeruEngine::open(
        &chunk_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cuda,
            strict_cuda: true,
            ..Default::default()
        },
    )
    .expect("open chunked test GGUF CUDA resident");
    let toks600: Vec<u32> = (0..600usize).map(|i| ((i * 7 + 3) % 120) as u32).collect();
    let (e_cpu, _) = cpu.embed_tokens(&toks600, false).expect("CPU 600t embed");
    let (e_res, _) = cuda_res.embed_tokens(&toks600, false).expect("CUDA resident 600t embed");
    let chunk_cap_1_mb = compute_gpu_streaming_vram_cap_mb(&mut cuda_res, 1, 2);
    drop(cuda_res);
    // Bounded 1-slot streaming leaves `vocab_vram_buf == None`, forcing `stage_chunked_tokens_to_x_bda`
    // (`bf16_direct == true`) and `x_preloaded_to_x_bda == true` (`x_in_bytes == 0`) at seq_len=600.
    let mut cuda = GeruEngine::open(
        &chunk_path,
        EngineConfig {
            num_threads: 2,
            max_vram_mb: Some(chunk_cap_1_mb),
            stream_slots: Some(2),
            device: DevicePreference::Cuda,
            strict_cuda: true,
            ..Default::default()
        },
    )
    .expect("open chunked test GGUF CUDA");
    assert!(!cuda.gpu_memory_stats().unwrap().is_resident);

    let (e_cu, _) = cuda.embed_tokens(&toks600, false).expect("CUDA 600t chunked embed");
    let cos = cosine_similarity_f32(&e_cpu.fp32, &e_cu.fp32);
    let cos_cu = cosine_similarity_f32(&e_res.fp32, &e_cu.fp32);
    assert!(cos >= 0.999, "CUDA 600t chunked causal BF16 vs CPU parity cos={cos}");
    assert!(cos_cu >= 0.9999, "CUDA 600t chunked vs resident CUDA cos={cos_cu}");

    drop(cpu);
    drop(cuda);
    let _ = std::fs::remove_file(&chunk_path);

    let harrier_path = Path::new("benchmarks/models/harrier-oss-v1-0.6b.geru");
    if harrier_path.exists() {
        let mut h_cpu = GeruEngine::open(
            harrier_path,
            EngineConfig {
                num_threads: 4,
                device: DevicePreference::Cpu,
                ..Default::default()
            },
        )
        .expect("open Harrier CPU");
        let mut h_res = GeruEngine::open(
            harrier_path,
            EngineConfig {
                num_threads: 4,
                device: DevicePreference::Cuda,
                strict_cuda: true,
                ..Default::default()
            },
        )
        .expect("open Harrier CUDA resident");
        let harrier_cap_1_mb = compute_gpu_streaming_vram_cap_mb(&mut h_res, 1, 2);
        let mut h_toks: Vec<u32> = (0..600usize).map(|i| 100 + ((i * 31) % 4096) as u32).collect();
        // Causal LastToken pooling expects the sequence to terminate on EOS.
        h_toks[599] = h_cpu.tokenizer.eos_token_id;
        let (hc, _) = h_cpu.embed_tokens(&h_toks, false).expect("Harrier CPU 600t");
        let (hr, _) = h_res.embed_tokens(&h_toks, false).expect("Harrier CUDA resident 600t");
        drop(h_res);
        let mut h_cu = GeruEngine::open(
            harrier_path,
            EngineConfig {
                num_threads: 4,
                max_vram_mb: Some(harrier_cap_1_mb),
                stream_slots: Some(2),
                device: DevicePreference::Cuda,
                strict_cuda: true,
                ..Default::default()
            },
        )
        .expect("open Harrier CUDA streaming");
        assert!(!h_cu.gpu_memory_stats().unwrap().is_resident);
        let (hg, _) = h_cu.embed_tokens(&h_toks, false).expect("Harrier CUDA 600t");
        let h_cos = cosine_similarity_f32(&hc.fp32, &hg.fp32);
        let h_cu_cos = cosine_similarity_f32(&hr.fp32, &hg.fp32);
        assert!(
            h_cu_cos >= 0.9999,
            "Harrier CUDA streaming 600t chunked vs resident CUDA cos={h_cu_cos}"
        );
        assert!(h_cos >= 0.9980, "Harrier CUDA streaming 600t chunked parity cos={h_cos}");

        let long_prompt = "Information retrieval across long causal passages validates 512t chunked BF16 prefill staging. ".repeat(40);
        let (hc_txt, _) = h_cpu.embed(&long_prompt).expect("Harrier CPU long prompt");
        let (hg_txt, _) = h_cu.embed(&long_prompt).expect("Harrier CUDA long prompt");
        let h_txt_cos = cosine_similarity_f32(&hc_txt.fp32, &hg_txt.fp32);
        assert!(h_txt_cos >= 0.9995, "Harrier CUDA streaming >512t prompt parity cos={h_txt_cos}");
    }
}

#[test]
fn test_vulkan_zero_layer_prefix_cache_parity() {
    let geru0_path = temp_test_path("vk_zero_layer_pfx");
    let _ = std::fs::remove_file(&geru0_path);
    build_synthetic_geru_v2_container(&geru0_path, 0);

    let mut cpu0 = GeruEngine::open(
        &geru0_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .expect("open 0-layer .geru CPU");

    let Ok(_) = VulkanContext::global() else {
        eprintln!("[SKIP] No Vulkan 1.3 GPU available");
        let _ = std::fs::remove_file(&geru0_path);
        return;
    };
    {
        let _gv = EnvVarGuard::set("GERU_GPU_BACKEND", "vulkan");
        let mut vk0 = GeruEngine::open(
            &geru0_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Gpu,
                ..Default::default()
            },
        )
        .expect("open 0-layer .geru Vulkan");
        assert_eq!(vk0.active_backend(), "Vulkan");

        let pfx_cpu = cpu0.build_prefix_cache("Zero layer prefix text").expect("CPU 0L prefix capture");
        let pfx_vk = vk0.build_prefix_cache("Zero layer prefix text").expect("Vulkan 0L prefix capture");
        let (emb_cpu, _) = cpu0.embed_with_prefix_cache(&pfx_cpu, "suffix query").expect("CPU 0L prefix inject");
        let (emb_vk, _) = vk0.embed_with_prefix_cache(&pfx_vk, "suffix query").expect("Vulkan 0L prefix inject");

        let norm_vk: f32 = emb_vk.fp32.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm_vk - 1.0).abs() < 1e-3, "Vulkan 0L prefix inject returned non-unit norm={norm_vk}");
        let cos = cosine_similarity_f32(&emb_cpu.fp32, &emb_vk.fp32);
        assert!(cos >= 0.9999, "Vulkan 0L prefix inject vs CPU cos={cos}");
    }

    drop(cpu0);
    let _ = std::fs::remove_file(&geru0_path);
}

#[test]
fn test_cuda_row_m128_dense_qkv_swiglu_parity() {
    use geru_rt::gpu::cuda_backend::CudaContext;
    use geru_rt::gpu::cuda_sys::CUfunction;
    use geru_rt::gpu::ptx_kernels::{
        compile_ptx_aux, compile_ptx_core, gemm_tc_dyn_smem_bytes_for_profile, CudaArchProfile,
        GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG, GEMM_I8_TC_ROW_M128_CFG, GEMM_QKV_I8_TC_ROW_M128_CFG,
    };
    use std::ffi::c_void;
    use std::ptr;

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan {
        eprintln!("Skipping CUDA row_m128 test under GERU_GPU_BACKEND=vulkan");
        return;
    }

    // Verify zero Cold-Open JIT cost: `compile_ptx_core` omits `row_m128` while `compile_ptx_aux` emits all three.
    for (maj, min) in [(7, 5), (8, 0), (8, 9)] {
        let prof = CudaArchProfile::for_cc(maj, min);
        let core_ptx = String::from_utf8(compile_ptx_core(&prof)).unwrap();
        let aux_ptx = String::from_utf8(compile_ptx_aux(&prof)).unwrap();
        for kname in [
            "gemm_i8_tc_row_m128",
            "gemm_qkv_i8_tc_row_m128",
            "gemm_gate_up_swiglu_i8_tc_row_m128",
        ] {
            let entry = format!(".visible .entry {}(", kname);
            assert!(!core_ptx.contains(&entry), "core PTX must NOT include {}", kname);
            assert!(aux_ptx.contains(&entry), "aux PTX missing {}", kname);
        }
    }

    let ctx = match CudaContext::global() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Skipping CUDA row_m128 test (no CUDA): {}", e);
            return;
        }
    };
    ctx.make_current().unwrap();
    let aux = ctx.aux_fns().expect("CudaContext::aux_fns()");
    let api = &ctx.api;

    let mut allocs: Vec<u64> = Vec::new();
    let alloc_up = |allocs: &mut Vec<u64>, bytes: &[u8]| -> u64 {
        let mut d = 0u64;
        api.check(unsafe { (api.cu_mem_alloc)(&mut d, bytes.len().max(256)) }, "cuMemAlloc")
            .unwrap();
        allocs.push(d);
        api.check(
            unsafe {
                (api.cu_memcpy_htod_async)(
                    d,
                    bytes.as_ptr() as *const c_void,
                    bytes.len(),
                    ptr::null_mut(),
                )
            },
            "cuMemcpyHtoD",
        )
        .unwrap();
        d
    };
    let alloc_zero = |allocs: &mut Vec<u64>, len: usize| -> u64 {
        let mut d = 0u64;
        api.check(unsafe { (api.cu_mem_alloc)(&mut d, len.max(256)) }, "cuMemAllocZero")
            .unwrap();
        allocs.push(d);
        api.check(
            unsafe { (api.cu_memset_d32_async)(d, 0, len.div_ceil(4), ptr::null_mut()) },
            "cuMemsetD32",
        )
        .unwrap();
        d
    };
    let dl_bytes = |d: u64, count: usize| -> Vec<u8> {
        let mut out = vec![0u8; count];
        api.check(
            unsafe {
                (api.cu_memcpy_dtoh_async)(
                    out.as_mut_ptr() as *mut c_void,
                    d,
                    count,
                    ptr::null_mut(),
                )
            },
            "cuMemcpyDtoHAsync",
        )
        .unwrap();
        api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "sync")
            .unwrap();
        out
    };
    let dl_f32 = |d: u64, count: usize| -> Vec<f32> {
        let raw = dl_bytes(d, count * 4);
        raw.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };

    let make_x_per_row = |m: usize, k: usize, salt: usize| -> (Vec<u8>, Vec<i8>, Vec<f32>) {
        let q_bytes = (m * k).div_ceil(256) * 256;
        let mut raw = vec![0u8; q_bytes + m * 4];
        let mut xi8 = vec![0i8; m * k];
        let mut xsc = vec![0f32; m];
        for r in 0..m {
            let row: Vec<f32> = (0..k)
                .map(|c| (((r * 41 + c * 17 + salt) % 89) as f32 - 44.0) * 0.018)
                .collect();
            let d = row.iter().fold(0f32, |a, &v| a.max(v.abs())) / 127.0;
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            xsc[r] = d;
            raw[q_bytes + r * 4..q_bytes + r * 4 + 4].copy_from_slice(&d.to_le_bytes());
            for c in 0..k {
                let q = (row[c] * id).round().clamp(-127.0, 127.0) as i8;
                xi8[r * k + c] = q;
                raw[r * k + c] = q as u8;
            }
        }
        (raw, xi8, xsc)
    };
    let make_row_w = |n: usize, k: usize, salt: usize| -> (Vec<u8>, Vec<i8>, Vec<f32>) {
        let tst = 64 + (k / 32) * 512;
        let mut raw = vec![0u8; (n / 16) * tst];
        let mut wi8 = vec![0i8; n * k];
        let mut wsc = vec![0f32; n];
        for r in 0..n {
            let row: Vec<f32> = (0..k)
                .map(|c| (((r * 37 + c * 13 + salt) % 73) as f32 - 36.0) * 0.014)
                .collect();
            let d = row.iter().fold(0f32, |a, &v| a.max(v.abs())) / 127.0;
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            wsc[r] = d;
            for c in 0..k {
                wi8[r * k + c] = (row[c] * id).round().clamp(-127.0, 127.0) as i8;
            }
        }
        for nt in 0..(n / 16) {
            let b0 = nt * tst;
            for r16 in 0..16 {
                raw[b0 + r16 * 4..b0 + r16 * 4 + 4]
                    .copy_from_slice(&wsc[nt * 16 + r16].to_le_bytes());
            }
            for b in 0..(k / 32) {
                for r16 in 0..16 {
                    for kk in 0..32 {
                        raw[b0 + 64 + b * 512 + r16 * 32 + kk] =
                            wi8[(nt * 16 + r16) * k + b * 32 + kk] as u8;
                    }
                }
            }
        }
        (raw, wi8, wsc)
    };

    let m = 135usize; // >128 and non-multiple of 128
    let k = 224usize; // non-multiple of 64/128, exercises multi-stage wrap + single-block kk=0 tail
    let n = 160usize; // non-multiple of 128

    let (x_raw, x_i8, x_sc) = make_x_per_row(m, k, 5);
    let d_x = alloc_up(&mut allocs, &x_raw);

    // 1. gemm_i8_tc_row_m128 (bias + add_res + act_per_row)
    let (w_raw, w_i8, w_sc) = make_row_w(n, k, 11);
    let bias: Vec<f32> = (0..n).map(|c| ((c % 19) as f32 - 9.0) * 0.05).collect();
    let res_init: Vec<f32> = (0..m * n).map(|i| (((i * 7) % 31) as f32 - 15.0) * 0.03).collect();
    let d_w = alloc_up(&mut allocs, &w_raw);
    let d_bias = alloc_up(
        &mut allocs,
        &bias.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    );
    let d_out = alloc_up(
        &mut allocs,
        &res_init.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    );
    let smem_gemm = gemm_tc_dyn_smem_bytes_for_profile(&GEMM_I8_TC_ROW_M128_CFG, &ctx.arch_profile, false);
    {
        let mut p = (d_w, d_x, d_bias, d_out, m as u32, n as u32, k as u32, 2u32 | 32u32);
        let mut prm: [*mut c_void; 8] = [
            &mut p.0 as *mut _ as *mut c_void,
            &mut p.1 as *mut _ as *mut c_void,
            &mut p.2 as *mut _ as *mut c_void,
            &mut p.3 as *mut _ as *mut c_void,
            &mut p.4 as *mut _ as *mut c_void,
            &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void,
            &mut p.7 as *mut _ as *mut c_void,
        ];
        api.check(
            unsafe {
                (api.cu_launch_kernel)(
                    aux.gemm_i8_tc_row_m128 as CUfunction,
                    (n as u32).div_ceil(GEMM_I8_TC_ROW_M128_CFG.bn),
                    (m as u32).div_ceil(GEMM_I8_TC_ROW_M128_CFG.bm),
                    1,
                    GEMM_I8_TC_ROW_M128_CFG.threads(),
                    1,
                    1,
                    smem_gemm,
                    ptr::null_mut(),
                    prm.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch gemm_i8_tc_row_m128",
        )
        .unwrap();
    }
    let got_dense = dl_f32(d_out, m * n);
    let mut max_dense_err = 0f32;
    for r in 0..m {
        for c in 0..n {
            let mut idot = 0i32;
            for kk in 0..k {
                idot += (x_i8[r * k + kk] as i32) * (w_i8[c * k + kk] as i32);
            }
            let ref_v = (idot as f32) * x_sc[r] * w_sc[c] + bias[c] + res_init[r * n + c];
            max_dense_err = max_dense_err.max((got_dense[r * n + c] - ref_v).abs());
        }
    }
    eprintln!("  gemm_i8_tc_row_m128 (M={m}, N={n}, K={k}): max_err={:.6e}", max_dense_err);
    assert!(max_dense_err < 1e-4, "gemm_i8_tc_row_m128 max_err={}", max_dense_err);

    // 1b. gemm_i8_tc_row_m128n64 & gemm_i8_tc_g128_m128n64 (M=135, N=160, K=224 -> multi-tile N64 parity)
    for (kname, kfn, cfg_n64) in [
        (
            "gemm_i8_tc_row_m128n64",
            aux.gemm_i8_tc_row_m128n64,
            geru_rt::gpu::ptx_kernels::GEMM_I8_TC_ROW_M128N64_CFG,
        ),
        (
            "gemm_i8_tc_g128_m128n64",
            aux.gemm_i8_tc_g128_m128n64,
            geru_rt::gpu::ptx_kernels::GEMM_I8_TC_G128_M128N64_CFG,
        ),
    ] {
        let d_out_n64 = alloc_up(
            &mut allocs,
            &res_init.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        );
        let smem_n64 =
            gemm_tc_dyn_smem_bytes_for_profile(&cfg_n64, &ctx.arch_profile, false);
        let mut p = (d_w, d_x, d_bias, d_out_n64, m as u32, n as u32, k as u32, 2u32 | 32u32);
        let mut prm: [*mut c_void; 8] = [
            &mut p.0 as *mut _ as *mut c_void,
            &mut p.1 as *mut _ as *mut c_void,
            &mut p.2 as *mut _ as *mut c_void,
            &mut p.3 as *mut _ as *mut c_void,
            &mut p.4 as *mut _ as *mut c_void,
            &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void,
            &mut p.7 as *mut _ as *mut c_void,
        ];
        api.check(
            unsafe {
                (api.cu_launch_kernel)(
                    kfn as CUfunction,
                    (n as u32).div_ceil(cfg_n64.bn),
                    (m as u32).div_ceil(cfg_n64.bm),
                    1,
                    cfg_n64.threads(),
                    1,
                    1,
                    smem_n64,
                    ptr::null_mut(),
                    prm.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            kname,
        )
        .unwrap();
        let got_n64 = dl_f32(d_out_n64, m * n);
        let mut max_n64_err = 0f32;
        for r in 0..m {
            for c in 0..n {
                let mut idot = 0i32;
                for kk in 0..k {
                    idot += (x_i8[r * k + kk] as i32) * (w_i8[c * k + kk] as i32);
                }
                let ref_v = (idot as f32) * x_sc[r] * w_sc[c] + bias[c] + res_init[r * n + c];
                max_n64_err = max_n64_err.max((got_n64[r * n + c] - ref_v).abs());
            }
        }
        eprintln!("  {} (M={m}, N={n}, K={k}): max_err={:.6e}", kname, max_n64_err);
        assert!(max_n64_err < 1e-4, "{} max_err={}", kname, max_n64_err);
    }

    // 1c. Split-K (grid_z=2) numerical parity on m128n64 kernels (K=512 -> 4x 128-super-tiles split 2+2)
    let k_sk = 512usize;
    let (x_sk_raw, x_sk_i8, x_sk_sc) = make_x_per_row(m, k_sk, 7);
    let (w_sk_raw, w_sk_i8, w_sk_sc) = make_row_w(n, k_sk, 13);
    let d_x_sk = alloc_up(&mut allocs, &x_sk_raw);
    let d_w_sk = alloc_up(&mut allocs, &w_sk_raw);
    for (kname, kfn, cfg_n64) in [
        (
            "gemm_i8_tc_row_m128n64_splitk2",
            aux.gemm_i8_tc_row_m128n64,
            geru_rt::gpu::ptx_kernels::GEMM_I8_TC_ROW_M128N64_CFG,
        ),
        (
            "gemm_i8_tc_g128_m128n64_splitk2",
            aux.gemm_i8_tc_g128_m128n64,
            geru_rt::gpu::ptx_kernels::GEMM_I8_TC_G128_M128N64_CFG,
        ),
    ] {
        let d_out_sk = alloc_up(&mut allocs, &vec![0u8; 2 * m * n * 4]);
        let smem_n64 =
            gemm_tc_dyn_smem_bytes_for_profile(&cfg_n64, &ctx.arch_profile, false);
        let mut p = (d_w_sk, d_x_sk, 0u64, d_out_sk, m as u32, n as u32, k_sk as u32, 32u32);
        let mut prm: [*mut c_void; 8] = [
            &mut p.0 as *mut _ as *mut c_void,
            &mut p.1 as *mut _ as *mut c_void,
            &mut p.2 as *mut _ as *mut c_void,
            &mut p.3 as *mut _ as *mut c_void,
            &mut p.4 as *mut _ as *mut c_void,
            &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void,
            &mut p.7 as *mut _ as *mut c_void,
        ];
        api.check(
            unsafe {
                (api.cu_launch_kernel)(
                    kfn as CUfunction,
                    (n as u32).div_ceil(cfg_n64.bn),
                    (m as u32).div_ceil(cfg_n64.bm),
                    2,
                    cfg_n64.threads(),
                    1,
                    1,
                    smem_n64,
                    ptr::null_mut(),
                    prm.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            kname,
        )
        .unwrap();
        let got_sk = dl_f32(d_out_sk, 2 * m * n);
        let mut max_sk_err = 0f32;
        for r in 0..m {
            for c in 0..n {
                let mut idot = 0i32;
                for kk in 0..k_sk {
                    idot += (x_sk_i8[r * k_sk + kk] as i32) * (w_sk_i8[c * k_sk + kk] as i32);
                }
                let ref_v = (idot as f32) * x_sk_sc[r] * w_sk_sc[c];
                let sum_v = got_sk[r * n + c] + got_sk[m * n + r * n + c];
                max_sk_err = max_sk_err.max((sum_v - ref_v).abs());
            }
        }
        eprintln!("  {} (M={m}, N={n}, K={k_sk}, z=2): max_err={:.6e}", kname, max_sk_err);
        assert!(max_sk_err < 1e-4, "{} max_err={}", kname, max_sk_err);
    }

    // 1d. Split-K (grid_z=2) Group128 activation (flags=0) numerical parity on gemm_i8_tc_g128_m128n64
    {
        let q_g128_bytes = (m * k_sk).div_ceil(256) * 256;
        let n_grps = k_sk / 128;
        let mut x_g128_raw = vec![0u8; q_g128_bytes + m * n_grps * 4];
        let mut x_g128_i8 = vec![0i8; m * k_sk];
        let mut x_g128_sc = vec![0f32; m * n_grps];
        for r in 0..m {
            for grp in 0..n_grps {
                let vals: Vec<f32> = (0..128)
                    .map(|c| (((r * 43 + (grp * 128 + c) * 19 + 9) % 83) as f32 - 41.0) * 0.017)
                    .collect();
                let d = vals.iter().fold(0f32, |a, &v| a.max(v.abs())) / 127.0;
                let id = if d > 0.0 { 1.0 / d } else { 0.0 };
                x_g128_sc[r * n_grps + grp] = d;
                let sc_off = q_g128_bytes + (r * n_grps + grp) * 4;
                x_g128_raw[sc_off..sc_off + 4].copy_from_slice(&d.to_le_bytes());
                for c in 0..128 {
                    let q = (vals[c] * id).round().clamp(-127.0, 127.0) as i8;
                    x_g128_i8[r * k_sk + grp * 128 + c] = q;
                    x_g128_raw[r * k_sk + grp * 128 + c] = q as u8;
                }
            }
        }
        let d_x_g128 = alloc_up(&mut allocs, &x_g128_raw);
        let d_out_g128_sk = alloc_up(&mut allocs, &vec![0u8; 2 * m * n * 4]);
        let cfg_n64 = geru_rt::gpu::ptx_kernels::GEMM_I8_TC_G128_M128N64_CFG;
        let smem_n64 = gemm_tc_dyn_smem_bytes_for_profile(&cfg_n64, &ctx.arch_profile, false);
        let mut p = (d_w_sk, d_x_g128, 0u64, d_out_g128_sk, m as u32, n as u32, k_sk as u32, 0u32);
        let mut prm: [*mut c_void; 8] = [
            &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void,
            &mut p.2 as *mut _ as *mut c_void, &mut p.3 as *mut _ as *mut c_void,
            &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
        ];
        api.check(
            unsafe {
                (api.cu_launch_kernel)(
                    aux.gemm_i8_tc_g128_m128n64 as CUfunction,
                    (n as u32).div_ceil(cfg_n64.bn),
                    (m as u32).div_ceil(cfg_n64.bm),
                    2,
                    cfg_n64.threads(),
                    1,
                    1,
                    smem_n64,
                    ptr::null_mut(),
                    prm.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "gemm_i8_tc_g128_m128n64_act_g128_splitk2",
        )
        .unwrap();
        let got_sk = dl_f32(d_out_g128_sk, 2 * m * n);
        let mut max_sk_err = 0f32;
        for r in 0..m {
            for c in 0..n {
                let mut ref_v = 0.0f32;
                for grp in 0..n_grps {
                    let mut idot = 0i32;
                    for kk in 0..128 {
                        let idx = grp * 128 + kk;
                        idot += (x_g128_i8[r * k_sk + idx] as i32) * (w_sk_i8[c * k_sk + idx] as i32);
                    }
                    ref_v += (idot as f32) * x_g128_sc[r * n_grps + grp] * w_sk_sc[c];
                }
                let sum_v = got_sk[r * n + c] + got_sk[m * n + r * n + c];
                max_sk_err = max_sk_err.max((sum_v - ref_v).abs());
            }
        }
        eprintln!("  gemm_i8_tc_g128_m128n64_act_g128_splitk2 (M={m}, N={n}, K={k_sk}): max_err={:.6e}", max_sk_err);
        assert!(max_sk_err < 1e-4, "g128_m128n64 flags=0 splitk2 max_err={}", max_sk_err);
    }

    // 2. gemm_qkv_i8_tc_row_m128 (both GQA Nq>0 and KV-only Nq=0)
    let (nq, nk, nv) = (192usize, 128usize, 128usize);
    let (wq_raw, wq_i8, wq_sc) = make_row_w(nq, k, 21);
    let (wk_raw, wk_i8, wk_sc) = make_row_w(nk, k, 22);
    let (wv_raw, wv_i8, wv_sc) = make_row_w(nv, k, 23);
    let bq: Vec<f32> = (0..nq).map(|c| ((c % 11) as f32 - 5.0) * 0.03).collect();
    let bk: Vec<f32> = (0..nk).map(|c| ((c % 13) as f32 - 6.0) * 0.025).collect();
    let bv: Vec<f32> = (0..nv).map(|c| ((c % 17) as f32 - 8.0) * 0.02).collect();
    let d_wq = alloc_up(&mut allocs, &wq_raw);
    let d_wk = alloc_up(&mut allocs, &wk_raw);
    let d_wv = alloc_up(&mut allocs, &wv_raw);
    let d_bq = alloc_up(&mut allocs, &bq.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let d_bk = alloc_up(&mut allocs, &bk.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let d_bv = alloc_up(&mut allocs, &bv.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let d_oq = alloc_zero(&mut allocs, m * nq * 4);
    let d_ok = alloc_zero(&mut allocs, m * nk * 4);
    let d_ov = alloc_zero(&mut allocs, m * nv * 4);
    let smem_qkv = gemm_tc_dyn_smem_bytes_for_profile(&GEMM_QKV_I8_TC_ROW_M128_CFG, &ctx.arch_profile, false);
    {
        let mut p = (
            d_wq, d_wk, d_wv, d_x, d_bq, d_bk, d_bv, d_oq, d_ok, d_ov,
            m as u32, nq as u32, nk as u32, nv as u32, k as u32, 1u32,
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
        let gx = (nq as u32).div_ceil(GEMM_QKV_I8_TC_ROW_M128_CFG.bn)
            + (nk as u32).div_ceil(GEMM_QKV_I8_TC_ROW_M128_CFG.bn)
            + (nv as u32).div_ceil(GEMM_QKV_I8_TC_ROW_M128_CFG.bn);
        api.check(
            unsafe {
                (api.cu_launch_kernel)(
                    aux.gemm_qkv_i8_tc_row_m128 as CUfunction,
                    gx,
                    (m as u32).div_ceil(GEMM_QKV_I8_TC_ROW_M128_CFG.bm),
                    1,
                    GEMM_QKV_I8_TC_ROW_M128_CFG.threads(),
                    1,
                    1,
                    smem_qkv,
                    ptr::null_mut(),
                    prm.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch gemm_qkv_i8_tc_row_m128",
        )
        .unwrap();
    }
    let got_oq = dl_f32(d_oq, m * nq);
    let got_ok = dl_f32(d_ok, m * nk);
    let got_ov = dl_f32(d_ov, m * nv);
    let mut max_qkv_err = 0f32;
    for (got, wi8, wsc, bvec, n_dim) in [
        (&got_oq, &wq_i8, &wq_sc, &bq, nq),
        (&got_ok, &wk_i8, &wk_sc, &bk, nk),
        (&got_ov, &wv_i8, &wv_sc, &bv, nv),
    ] {
        for r in 0..m {
            for c in 0..n_dim {
                let mut idot = 0i32;
                for kk in 0..k {
                    idot += (x_i8[r * k + kk] as i32) * (wi8[c * k + kk] as i32);
                }
                let ref_v = (idot as f32) * x_sc[r] * wsc[c] + bvec[c];
                max_qkv_err = max_qkv_err.max((got[r * n_dim + c] - ref_v).abs());
            }
        }
    }
    eprintln!("  gemm_qkv_i8_tc_row_m128 (M={m}, Nq={nq}/Nk={nk}/Nv={nv}): max_err={:.6e}", max_qkv_err);
    assert!(max_qkv_err < 1e-4, "gemm_qkv_i8_tc_row_m128 max_err={}", max_qkv_err);

    // 2b. Nq = 0 path on gemm_qkv_i8_tc_row_m128
    let d_ok2 = alloc_zero(&mut allocs, m * nk * 4);
    let d_ov2 = alloc_zero(&mut allocs, m * nv * 4);
    {
        let mut p = (
            0u64, d_wk, d_wv, d_x, 0u64, d_bk, d_bv, 0u64, d_ok2, d_ov2,
            m as u32, 0u32, nk as u32, nv as u32, k as u32, 1u32,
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
        let gx = (nk as u32).div_ceil(GEMM_QKV_I8_TC_ROW_M128_CFG.bn)
            + (nv as u32).div_ceil(GEMM_QKV_I8_TC_ROW_M128_CFG.bn);
        api.check(
            unsafe {
                (api.cu_launch_kernel)(
                    aux.gemm_qkv_i8_tc_row_m128 as CUfunction,
                    gx,
                    (m as u32).div_ceil(GEMM_QKV_I8_TC_ROW_M128_CFG.bm),
                    1,
                    GEMM_QKV_I8_TC_ROW_M128_CFG.threads(),
                    1,
                    1,
                    smem_qkv,
                    ptr::null_mut(),
                    prm.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch gemm_qkv_i8_tc_row_m128 Nq=0",
        )
        .unwrap();
    }
    let got_ok2 = dl_f32(d_ok2, m * nk);
    let got_ov2 = dl_f32(d_ov2, m * nv);
    let max_nq0 = got_ok2
        .iter()
        .zip(&got_ok)
        .chain(got_ov2.iter().zip(&got_ov))
        .fold(0f32, |a, (&x, &y)| a.max((x - y).abs()));
    assert!(max_nq0 < 1e-6, "gemm_qkv_i8_tc_row_m128 Nq=0 mismatch={}", max_nq0);

    // 3a. gemm_gate_up_swiglu_i8_tc_row_m128 write_f32 (N=160 non-multiple of 128, M=135, K=224)
    let (wg_raw, wg_i8, wg_sc) = make_row_w(n, k, 31);
    let (wu_raw, wu_i8, wu_sc) = make_row_w(n, k, 37);
    let d_wg = alloc_up(&mut allocs, &wg_raw);
    let d_wu = alloc_up(&mut allocs, &wu_raw);
    let d_swiglu_f32 = alloc_zero(&mut allocs, m * n * 4);
    let smem_gu = gemm_tc_dyn_smem_bytes_for_profile(
        &GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG,
        &ctx.arch_profile,
        true,
    );
    {
        let mut p = (
            d_wg, d_wu, d_x, d_swiglu_f32, 0u64, m as u32, n as u32, k as u32, 8u32 | 256u32,
        );
        let mut prm: [*mut c_void; 9] = [
            &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void,
            &mut p.2 as *mut _ as *mut c_void, &mut p.3 as *mut _ as *mut c_void,
            &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
            &mut p.8 as *mut _ as *mut c_void,
        ];
        api.check(
            unsafe {
                (api.cu_launch_kernel)(
                    aux.gemm_gate_up_swiglu_i8_tc_row_m128 as CUfunction,
                    (n as u32).div_ceil(GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG.bn),
                    (m as u32).div_ceil(GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG.bm),
                    1,
                    GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG.threads(),
                    1,
                    1,
                    smem_gu,
                    ptr::null_mut(),
                    prm.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch gemm_gate_up_swiglu_i8_tc_row_m128 f32",
        )
        .unwrap();
    }
    let got_sw_f32 = dl_f32(d_swiglu_f32, m * n);
    let mut max_sw_err = 0f32;
    for r in 0..m {
        for c in 0..n {
            let mut ig = 0i32;
            let mut iu = 0i32;
            for kk in 0..k {
                let xv = x_i8[r * k + kk] as i32;
                ig += xv * (wg_i8[c * k + kk] as i32);
                iu += xv * (wu_i8[c * k + kk] as i32);
            }
            let g = (ig as f32) * x_sc[r] * wg_sc[c];
            let u = (iu as f32) * x_sc[r] * wu_sc[c];
            let silu_g = g / (1.0 + (-g).exp());
            max_sw_err = max_sw_err.max((got_sw_f32[r * n + c] - silu_g * u).abs());
        }
    }
    eprintln!("  gemm_gate_up_swiglu_i8_tc_row_m128 f32 (M={m}, N={n}, K={k}): max_err={:.6e}", max_sw_err);
    assert!(max_sw_err < 1e-3, "gemm_gate_up_swiglu_i8_tc_row_m128 f32 max_err={}", max_sw_err);

    // 3b. gemm_gate_up_swiglu_i8_tc_row_m128 H_128 + write_i8 (out_g32, M=135, N=128, K=160)
    let (n_h, k_h) = (128usize, 160usize);
    let (xh_raw, xh_i8, xh_sc) = make_x_per_row(m, k_h, 43);
    let (wgh_raw, wgh_i8, wgh_sc) = make_row_w(n_h, k_h, 47);
    let (wuh_raw, wuh_i8, wuh_sc) = make_row_w(n_h, k_h, 53);
    let d_xh = alloc_up(&mut allocs, &xh_raw);
    let d_wgh = alloc_up(&mut allocs, &wgh_raw);
    let d_wuh = alloc_up(&mut allocs, &wuh_raw);
    let oq_bytes = (m * n_h).div_ceil(256) * 256;
    let d_oq_h = alloc_zero(&mut allocs, oq_bytes + m * (n_h / 32) * 4);
    {
        // write_i8(4) | act_per_row(256) | out_g32(2048) | fwht_128(4096)
        let mut p = (
            d_wgh, d_wuh, d_xh, 0u64, d_oq_h, m as u32, n_h as u32, k_h as u32,
            4u32 | 256u32 | 2048u32 | 4096u32,
        );
        let mut prm: [*mut c_void; 9] = [
            &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void,
            &mut p.2 as *mut _ as *mut c_void, &mut p.3 as *mut _ as *mut c_void,
            &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
            &mut p.8 as *mut _ as *mut c_void,
        ];
        api.check(
            unsafe {
                (api.cu_launch_kernel)(
                    aux.gemm_gate_up_swiglu_i8_tc_row_m128 as CUfunction,
                    (n_h as u32).div_ceil(GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG.bn),
                    (m as u32).div_ceil(GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG.bm),
                    1,
                    GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG.threads(),
                    1,
                    1,
                    smem_gu,
                    ptr::null_mut(),
                    prm.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch gemm_gate_up_swiglu_i8_tc_row_m128 H_128 i8",
        )
        .unwrap();
    }
    let got_oh_raw = dl_bytes(d_oq_h, oq_bytes + m * (n_h / 32) * 4);
    let mut cpu_fwht = vec![0f32; m * n_h];
    let mut gpu_deq = vec![0f32; m * n_h];
    let inv_sqrt128 = (128.0f32).sqrt().recip();
    for r in 0..m {
        let mut row = [0f32; 128];
        for c in 0..n_h {
            let mut ig = 0i32;
            let mut iu = 0i32;
            for kk in 0..k_h {
                let xv = xh_i8[r * k_h + kk] as i32;
                ig += xv * (wgh_i8[c * k_h + kk] as i32);
                iu += xv * (wuh_i8[c * k_h + kk] as i32);
            }
            let g = (ig as f32) * xh_sc[r] * wgh_sc[c];
            let u = (iu as f32) * xh_sc[r] * wuh_sc[c];
            row[c] = (g / (1.0 + (-g).exp())) * u;
        }
        let mut step = 1usize;
        while step < 128 {
            for b in (0..128).step_by(step * 2) {
                for j in 0..step {
                    let a = row[b + j];
                    let v = row[b + j + step];
                    row[b + j] = a + v;
                    row[b + j + step] = a - v;
                }
            }
            step *= 2;
        }
        for c in 0..n_h {
            cpu_fwht[r * n_h + c] = row[c] * inv_sqrt128;
            let grp = c / 32;
            let sc_off = oq_bytes + (r * 4 + grp) * 4;
            let sc = f32::from_le_bytes(got_oh_raw[sc_off..sc_off + 4].try_into().unwrap());
            gpu_deq[r * n_h + c] = (got_oh_raw[r * n_h + c] as i8 as f32) * sc;
        }
    }
    let (mut dot, mut na2, mut nb2, mut max_h_err) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
    for (&a, &b) in cpu_fwht.iter().zip(&gpu_deq) {
        dot += (a as f64) * (b as f64);
        na2 += (a as f64) * (a as f64);
        nb2 += (b as f64) * (b as f64);
        max_h_err = max_h_err.max((a - b).abs());
    }
    let h_cos = (dot / (na2.sqrt() * nb2.sqrt())) as f32;
    eprintln!(
        "  gemm_gate_up_swiglu_i8_tc_row_m128 H_128 + out_g32 (M={m}, N={n_h}, K={k_h}): cos={:.6}, max_err={:.6e}",
        h_cos, max_h_err
    );
    assert!(h_cos >= 0.9999, "gemm_gate_up_swiglu_i8_tc_row_m128 H_128 cos={}", h_cos);
    assert!(max_h_err < 0.05, "gemm_gate_up_swiglu_i8_tc_row_m128 H_128 max_err={}", max_h_err);

    // 3c. gemm_gate_up_swiglu_i8_tc_row_m128 H_128 + out_g128 + write_f32 (M=135, N=256, K=256, multi-tile K%64==0)
    let (n_h2, k_h2) = (256usize, 256usize);
    let (xh2_raw, xh2_i8, xh2_sc) = make_x_per_row(m, k_h2, 61);
    let (wgh2_raw, wgh2_i8, wgh2_sc) = make_row_w(n_h2, k_h2, 67);
    let (wuh2_raw, wuh2_i8, wuh2_sc) = make_row_w(n_h2, k_h2, 71);
    let d_xh2 = alloc_up(&mut allocs, &xh2_raw);
    let d_wgh2 = alloc_up(&mut allocs, &wgh2_raw);
    let d_wuh2 = alloc_up(&mut allocs, &wuh2_raw);
    let oq2_bytes = (m * n_h2).div_ceil(256) * 256;
    let d_of2 = alloc_zero(&mut allocs, m * n_h2 * 4);
    let d_oq2 = alloc_zero(&mut allocs, oq2_bytes + m * (n_h2 / 128) * 4);
    {
        // write_i8(4) | write_f32(8) | act_per_row(256) | fwht_128(4096) (out_g128 since N % 128 == 0)
        let mut p = (
            d_wgh2, d_wuh2, d_xh2, d_of2, d_oq2, m as u32, n_h2 as u32, k_h2 as u32,
            4u32 | 8u32 | 256u32 | 4096u32,
        );
        let mut prm: [*mut c_void; 9] = [
            &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void,
            &mut p.2 as *mut _ as *mut c_void, &mut p.3 as *mut _ as *mut c_void,
            &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
            &mut p.8 as *mut _ as *mut c_void,
        ];
        api.check(
            unsafe {
                (api.cu_launch_kernel)(
                    aux.gemm_gate_up_swiglu_i8_tc_row_m128 as CUfunction,
                    (n_h2 as u32).div_ceil(GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG.bn),
                    (m as u32).div_ceil(GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG.bm),
                    1,
                    GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG.threads(),
                    1,
                    1,
                    smem_gu,
                    ptr::null_mut(),
                    prm.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch gemm_gate_up_swiglu_i8_tc_row_m128 H_128 out_g128",
        )
        .unwrap();
    }
    let got_of2 = dl_f32(d_of2, m * n_h2);
    let got_oq2 = dl_bytes(d_oq2, oq2_bytes + m * (n_h2 / 128) * 4);
    let mut max_f2_err = 0f32;
    let (mut dot2, mut na2_2, mut nb2_2) = (0.0f64, 0.0f64, 0.0f64);
    for r in 0..m {
        for b128 in 0..(n_h2 / 128) {
            let mut blk = [0f32; 128];
            for c in 0..128 {
                let col = b128 * 128 + c;
                let mut ig = 0i32;
                let mut iu = 0i32;
                for kk in 0..k_h2 {
                    let xv = xh2_i8[r * k_h2 + kk] as i32;
                    ig += xv * (wgh2_i8[col * k_h2 + kk] as i32);
                    iu += xv * (wuh2_i8[col * k_h2 + kk] as i32);
                }
                let g = (ig as f32) * xh2_sc[r] * wgh2_sc[col];
                let u = (iu as f32) * xh2_sc[r] * wuh2_sc[col];
                blk[c] = (g / (1.0 + (-g).exp())) * u;
            }
            let mut step = 1usize;
            while step < 128 {
                for b in (0..128).step_by(step * 2) {
                    for j in 0..step {
                        let a = blk[b + j];
                        let v = blk[b + j + step];
                        blk[b + j] = a + v;
                        blk[b + j + step] = a - v;
                    }
                }
                step *= 2;
            }
            let sc_off = oq2_bytes + (r * (n_h2 / 128) + b128) * 4;
            let sc = f32::from_le_bytes(got_oq2[sc_off..sc_off + 4].try_into().unwrap());
            for c in 0..128 {
                let col = b128 * 128 + c;
                let ref_v = blk[c] * inv_sqrt128;
                max_f2_err = max_f2_err.max((got_of2[r * n_h2 + col] - ref_v).abs());
                let qv = (got_oq2[r * n_h2 + col] as i8 as f32) * sc;
                dot2 += (ref_v as f64) * (qv as f64);
                na2_2 += (ref_v as f64) * (ref_v as f64);
                nb2_2 += (qv as f64) * (qv as f64);
            }
        }
    }
    let h2_cos = (dot2 / (na2_2.sqrt() * nb2_2.sqrt())) as f32;
    assert!(max_f2_err < 1e-4, "gemm_gate_up_swiglu_i8_tc_row_m128 H_128 f32 max_err={}", max_f2_err);
    assert!(h2_cos >= 0.9999, "gemm_gate_up_swiglu_i8_tc_row_m128 H_128 out_g128 cos={}", h2_cos);

    // 3d. gemm_gate_up_swiglu_i8_tc_row_m64n128 (SM 8.0+ 2-CTAs/SM 64x128): out_f32 AND H_128 + out_g128
    if let Some(m64n128_fn) = aux.gemm_gate_up_swiglu_i8_tc_row_m64n128 {
        let cfg64 = geru_rt::gpu::ptx_kernels::GEMM_GATE_UP_SWIGLU_TC_ROW_M64N128_CFG;
        let smem64 = gemm_tc_dyn_smem_bytes_for_profile(&cfg64, &ctx.arch_profile, true);

        let d_sw64_f32 = alloc_zero(&mut allocs, m * n * 4);
        let mut p = (d_wg, d_wu, d_x, d_sw64_f32, 0u64, m as u32, n as u32, k as u32, 8u32 | 256u32);
        let mut prm: [*mut c_void; 9] = [
            &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void,
            &mut p.2 as *mut _ as *mut c_void, &mut p.3 as *mut _ as *mut c_void,
            &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
            &mut p.8 as *mut _ as *mut c_void,
        ];
        api.check(
            unsafe {
                (api.cu_launch_kernel)(
                    m64n128_fn as CUfunction,
                    (n as u32).div_ceil(cfg64.bn),
                    (m as u32).div_ceil(cfg64.bm),
                    1,
                    cfg64.threads(),
                    1,
                    1,
                    smem64,
                    ptr::null_mut(),
                    prm.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch gemm_gate_up_swiglu_i8_tc_row_m64n128 f32",
        )
        .unwrap();
        let got_64_f32 = dl_f32(d_sw64_f32, m * n);
        let max_64_f32_diff = got_64_f32
            .iter()
            .zip(&got_sw_f32)
            .fold(0f32, |a, (&x, &y)| a.max((x - y).abs()));
        eprintln!("  gemm_gate_up_swiglu_i8_tc_row_m64n128 f32 vs m128 diff={:.6e}", max_64_f32_diff);
        assert!(max_64_f32_diff < 1e-5, "row_m64n128 f32 diff={}", max_64_f32_diff);

        let d_of64 = alloc_zero(&mut allocs, m * n_h2 * 4);
        let d_oq64 = alloc_zero(&mut allocs, oq2_bytes + m * (n_h2 / 128) * 4);
        let mut p2 = (
            d_wgh2, d_wuh2, d_xh2, d_of64, d_oq64, m as u32, n_h2 as u32, k_h2 as u32,
            4u32 | 8u32 | 256u32 | 4096u32,
        );
        let mut prm2: [*mut c_void; 9] = [
            &mut p2.0 as *mut _ as *mut c_void, &mut p2.1 as *mut _ as *mut c_void,
            &mut p2.2 as *mut _ as *mut c_void, &mut p2.3 as *mut _ as *mut c_void,
            &mut p2.4 as *mut _ as *mut c_void, &mut p2.5 as *mut _ as *mut c_void,
            &mut p2.6 as *mut _ as *mut c_void, &mut p2.7 as *mut _ as *mut c_void,
            &mut p2.8 as *mut _ as *mut c_void,
        ];
        api.check(
            unsafe {
                (api.cu_launch_kernel)(
                    m64n128_fn as CUfunction,
                    (n_h2 as u32).div_ceil(cfg64.bn),
                    (m as u32).div_ceil(cfg64.bm),
                    1,
                    cfg64.threads(),
                    1,
                    1,
                    smem64,
                    ptr::null_mut(),
                    prm2.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch gemm_gate_up_swiglu_i8_tc_row_m64n128 H_128 out_g128",
        )
        .unwrap();
        let got_of64 = dl_f32(d_of64, m * n_h2);
        let got_oq64 = dl_bytes(d_oq64, oq2_bytes + m * (n_h2 / 128) * 4);
        let max_64_h_f32 = got_of64
            .iter()
            .zip(&got_of2)
            .fold(0f32, |a, (&x, &y)| a.max((x - y).abs()));
        let max_64_h_i8 = got_oq64.iter().zip(&got_oq2).filter(|(a, b)| a != b).count();
        eprintln!(
            "  gemm_gate_up_swiglu_i8_tc_row_m64n128 H_128 vs m128: f32_diff={:.6e}, byte_diffs={}",
            max_64_h_f32, max_64_h_i8
        );
        assert!(max_64_h_f32 < 1e-5, "row_m64n128 H_128 f32 diff={}", max_64_h_f32);
        assert_eq!(max_64_h_i8, 0, "row_m64n128 H_128 i8 byte_diffs={}", max_64_h_i8);
    }

    unsafe {
        for p in allocs {
            let _ = (api.cu_mem_free)(p);
        }
    }
}

#[test]
fn test_fast_per_row_in_memory_and_standalone_gguf_parity() {
    use geru_rt::engine::extract_all_pinned_norms_and_encoder_globals;
    use geru_rt::gguf::GgufModel;
    use geru_rt::gpu::repack::{
        plan_onload_unified_pack_with_options, write_standalone_gguf_geru_atomic,
    };
    use geru_rt::memory::MemoryMappedModel;
    use geru_rt::tokenizer::GgufTokenizer;

    let dir = temp_test_path("fast_row_unified_dir");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("fast_row_unified.gguf");
    let unified_geru = temp_test_path("fast_row_unified.geru");
    let _ = std::fs::remove_file(&unified_geru);

    generate_canonical_gguf_v3(&gguf_path, ModelArchPreset::Qwen2_5_0_5B, Some(4), Some(256))
        .expect("generate Qwen2_5_0_5B 4L GGUF");
    let toks: Vec<u32> = (0..72usize).map(|i| 10 + (i as u32 * 5) % 200).collect();

    let mut cpu = GeruEngine::open(
        &gguf_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .expect("open MiniTest CPU");
    let (emb_cpu, _) = cpu.embed_tokens(&toks, false).expect("CPU embed_tokens");

    // 1. Default in-memory repack (`fast_per_row: false`) writes 0 files in model dir.
    let mut gpu_def = GeruEngine::open(
        &gguf_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Gpu,
            fast_per_row: false,
            ..Default::default()
        },
    )
    .expect("open MiniTest GPU default");
    let (emb_def, _) = gpu_def.embed_tokens(&toks, false).expect("GPU default embed_tokens");

    // 2. `--fast-per-row` in-memory repack writes 0 files in model dir.
    let mut gpu_fast = GeruEngine::open(
        &gguf_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Gpu,
            fast_per_row: true,
            ..Default::default()
        },
    )
    .expect("open MiniTest GPU fast_per_row");
    let (emb_fast1, _) = gpu_fast.embed_tokens(&toks, false).expect("GPU fast-row embed_tokens");

    let dir_files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    assert_eq!(
        dir_files,
        vec!["fast_row_unified.gguf".to_string()],
        "on-load GGUF opens must create 0 sidecar files"
    );

    // 3. Explicit standalone unified `.geru` write via `write_standalone_gguf_geru_atomic` & reload parity.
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
            &unified_geru,
            &model,
            &tok,
            &mmap,
            &pinned_norms,
            &pinned_out,
            &plan,
            2,
            [0x77u8; 32],
        )
        .unwrap();
    }

    let f = std::fs::File::open(&unified_geru).unwrap();
    let mmap = geru_rt::memory::MemoryMappedModel::from_file(&f).unwrap();
    let view = GeruContainerView::parse_and_validate(mmap.data()).unwrap();
    assert_eq!(
        view.kv()
            .get(geru_rt::format::keys::GERU_LAYOUT)
            .and_then(GeruKvValue::as_str),
        Some(geru_rt::format::LAYOUT_UNIFIED_FAST_ROW)
    );
    assert_eq!(
        view.kv().get(geru_rt::format::keys::GPU_FAST_PER_ROW),
        Some(&GeruKvValue::Bool(true))
    );
    assert_eq!(
        view.kv().get(geru_rt::format::keys::GPU_SMOOTH_WDOWN),
        Some(&GeruKvValue::Bool(false))
    );
    assert!(!view.kv().get("gpu.gamma_folded.ffn").is_some_and(|v| matches!(v, GeruKvValue::Bool(true))));
    drop(view);
    drop(mmap);
    drop(f);

    let cos_def = cosine_similarity_f32(&emb_cpu.fp32, &emb_def.fp32);
    let cos_fast = cosine_similarity_f32(&emb_cpu.fp32, &emb_fast1.fp32);
    assert!(cos_def >= 0.9990, "default GPU parity cos={}", cos_def);
    assert!(cos_fast >= 0.9985, "fast_per_row GPU parity cos={}", cos_fast);

    let gpu_fast_hit = if active_gpu_is_non32_vulkan() {
        let res = GeruEngine::open(
            &unified_geru,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Gpu,
                ..Default::default()
            },
        );
        assert_vulkan_requires_subgroup32(
            res,
            "test_fast_per_row_in_memory_and_standalone_gguf_parity (FWHT-128)",
        );
        None
    } else {
        let mut eng = GeruEngine::open(
            &unified_geru,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Gpu,
                ..Default::default()
            },
        )
        .expect("open standalone unified .geru on GPU");
        let (emb_fast2, _) = eng.embed_tokens(&toks, false).expect("GPU unified");
        let cos_hit = cosine_similarity_f32(&emb_fast1.fp32, &emb_fast2.fp32);
        eprintln!(
            "  [unified MiniTest backend={}] def_cos={:.6}, fast_cos={:.6}, hit_cos={:.6}",
            gpu_fast.active_backend(),
            cos_def,
            cos_fast,
            cos_hit
        );
        assert!(cos_hit >= 0.9985, "standalone unified vs on-load fast_per_row cos={}", cos_hit);
        Some(eng)
    };

    let mut cpu_fast = GeruEngine::open(
        &unified_geru,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .expect("open standalone unified .geru on CPU");
    let (emb_cpu_fast, _) = cpu_fast.embed_tokens(&toks, false).expect("CPU unified");
    let cos_cpu_fast = cosine_similarity_f32(&emb_cpu.fp32, &emb_cpu_fast.fp32);
    assert!(cos_cpu_fast >= 0.9985, "unified CPU parity cos={}", cos_cpu_fast);
    let cpu_cap_1_mb = compute_cpu_streaming_ram_cap_mb(&cpu_fast, 1, 2);
    let mut cpu_fast_l1 = GeruEngine::open(
        &unified_geru,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cpu,
            max_ram_mb: Some(cpu_cap_1_mb),
            ..Default::default()
        },
    )
    .expect("open standalone unified .geru on CPU bounded max_ram_mb");
    assert!(!cpu_fast_l1.cpu_residency_plan().unwrap().is_full_resident);
    let (emb_cpu_fast_l1, _) = cpu_fast_l1.embed_tokens(&toks, false).expect("CPU unified L1");
    let cos_cpu_l1 = cosine_similarity_f32(&emb_cpu_fast.fp32, &emb_cpu_fast_l1.fp32);
    assert!(cos_cpu_l1 >= 0.9999, "unified CPU bounded vs unbounded cos={}", cos_cpu_l1);

    drop(cpu_fast_l1);
    drop(cpu_fast);
    drop(gpu_fast_hit);
    drop(gpu_fast);
    drop(gpu_def);
    drop(cpu);
    let _ = std::fs::remove_file(&unified_geru);
    let _ = std::fs::remove_dir_all(&dir);
}



