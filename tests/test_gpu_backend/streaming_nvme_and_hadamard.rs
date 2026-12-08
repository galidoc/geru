// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Integration tests for CUDA graph streaming, Split-K fusion, NVMe DMA, and Hadamard/gamma folding.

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
fn test_cuda_v2_end_to_end_graph_streaming_and_fallback() {
    let _tel_guard = TelemetryStateGuard::new();

    if std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"))
    {
        eprintln!("Skipping CUDA end-to-end test (GERU_GPU_BACKEND=vulkan)");
        return;
    }
    if geru_rt::gpu::cuda_backend::CudaContext::global().is_err() {
        eprintln!("Skipping CUDA end-to-end test (no CUDA Driver/GPU)");
        return;
    }

    let geru_path = temp_test_path("cuda_streaming_test");
    build_synthetic_geru_v2_container(&geru_path, 3);

    let prompt_m16 = "Hello world CUDA PTX tensor core streaming alpha beta ".repeat(3);
    let mut cpu = GeruEngine::open(
        &geru_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let toks = cpu.tokenizer.encode(&prompt_m16, true);
    let (ce, _, _) = cpu.embed_tokens_with_profile(&toks, false).unwrap();

    // 1. Default CUDA selection + `inspect_gpu_isa()` + `gpu_detailed_profile()` + all entrypoints
    let mut cuda_res = GeruEngine::open(
        &geru_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Gpu,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(cuda_res.active_backend(), "CUDA");

    let isa = cuda_res
        .inspect_gpu_isa()
        .expect("CUDA ISA present")
        .expect("CUDA ISA inspected");
    assert!(isa.len() >= 13);
    for st in isa {
        assert_eq!(st.local_spill_bytes, Some(0), "Kernel {} spilled!", st.pipeline_name);
        assert!(st.vgpr_count.unwrap_or(0) > 0);
    }

    // Ungraphed profiled run (collect_profile = true)
    cuda_res.reset_deep_profiler();
    let (ge_prof, _, prof_layers) = cuda_res.embed_tokens_with_profile(&toks, true).unwrap();
    assert_eq!(prof_layers.len(), 3);
    let det = cuda_res.gpu_detailed_profile().expect("CUDA detailed profile");
    assert_eq!(det.sub_stages.len(), 18);
    assert!(det.total_gpu_pass_us > 0.0);
    assert!(det.dispatch_telemetry.total_dispatches > 0);

    // Graphed steady-state run (`cuGraphLaunch`, collect_profile = false)
    let (ge_graph, _, _) = cuda_res.embed_tokens_with_profile(&toks, false).unwrap();
    let max_prof_vs_graph = ge_prof
        .fp32
        .iter()
        .zip(ge_graph.fp32.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_prof_vs_graph <= 1e-6,
        "CUDA profiled vs cuGraph max |Δ| = {}",
        max_prof_vs_graph
    );

    // 2. CUDA Graph bounded LRU eviction across > 32 distinct token lengths (`M = 1..=36`)
    for m in 1..=36usize {
        let prompt = format!("token_{} ", m).repeat(m);
        let t = cpu.tokenizer.encode(&prompt, true);
        let (ge_m, _, _) = cuda_res.embed_tokens_with_profile(&t, false).unwrap();
        let (ce_m, _, _) = cpu.embed_tokens_with_profile(&t, false).unwrap();
        let cos_m = cosine_similarity_f32(&ce_m.fp32, &ge_m.fp32);
        assert!(
            cos_m >= 0.995,
            "CUDA vs CPU M={} (tlen={}) cos={}",
            m,
            t.len(),
            cos_m
        );
    }

    // 3. Batch fused, prefix cache, late chunks, rerank on CUDA vs CPU
    let docs = [
        "CUDA bare-metal PTX Tensor Cores run fast.",
        "Vulkan remains portable fallback for AMD and Intel GPUs.",
    ];
    let (c_batch, _) = cpu.embed_batch(&docs).unwrap();
    let (g_batch, _) = cuda_res.embed_batch(&docs).unwrap();
    for (i, (c, g)) in c_batch.iter().zip(g_batch.iter()).enumerate() {
        let cos = cosine_similarity_f32(&c.fp32, &g.fp32);
        assert!(cos >= 0.998, "CUDA embed_batch[{}] cos={}", i, cos);
    }

    let c_pfx = cpu.build_prefix_cache("Shared prefix text: ").unwrap();
    let g_pfx = cuda_res.build_prefix_cache("Shared prefix text: ").unwrap();
    let (c_pe, _) = cpu.embed_with_prefix_cache(&c_pfx, "suffix query").unwrap();
    let (g_pe, _) = cuda_res
        .embed_with_prefix_cache(&g_pfx, "suffix query")
        .unwrap();
    let cos_pfx = cosine_similarity_f32(&c_pe.fp32, &g_pe.fp32);
    assert!(cos_pfx >= 0.998, "CUDA prefix cache cos={}", cos_pfx);

    let (c_lc, _) = cpu.embed_late_chunks(&docs).unwrap();
    let (g_lc, _) = cuda_res.embed_late_chunks(&docs).unwrap();
    for (i, (c, g)) in c_lc.iter().zip(g_lc.iter()).enumerate() {
        let cos = cosine_similarity_f32(&c.fp32, &g.fp32);
        assert!(cos >= 0.998, "CUDA late_chunks[{}] cos={}", i, cos);
    }

    let (c_rr, _) = cpu.rerank("Relevance", "query text", &docs).unwrap();
    let (g_rr, _) = cuda_res.rerank("Relevance", "query text", &docs).unwrap();
    assert_eq!(c_rr.len(), g_rr.len());
    for c in &c_rr {
        let g = g_rr
            .iter()
            .find(|r| r.candidate_idx == c.candidate_idx)
            .expect("missing candidate_idx in CUDA rerank results");
        assert!((c.score - g.score).abs() < 0.02, "rerank score diff");
        let ca = c.token_attributions.as_ref().expect("CPU attributions");
        let ga = g.token_attributions.as_ref().expect("CUDA attributions");
        assert_eq!(ca.len(), ga.len(), "attribution length mismatch");
        for ((ct, cw), (gt, gw)) in ca.iter().zip(ga.iter()) {
            assert_eq!(ct, gt, "attribution token mismatch");
            assert!(gw.is_finite());
            let _ = cw;
        }
    }

    // Done with `cuda_res`; drop it before opening `cuda_stream_res` / `cuda_stream`
    // so process-total `--max-vram-mb` reflects only the streaming engine under test.
    drop(cuda_res);

    // 4. Full resident vs 1-slot bounded streaming (DMA sliding-window streaming on CUDA): max |Δ| == 0.0
    let max_stream_delta = {
        let stream_geru_path = temp_test_path("cuda_streaming_cap");
        build_synthetic_geru_v2_container_custom(&stream_geru_path, 3, "last", 512, 1536, 8, 2, 64);
        let stream_toks = cpu.tokenizer.encode(&prompt_m16, true);
        let mut cuda_stream_res = GeruEngine::open(
            &stream_geru_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Gpu,
                ..Default::default()
            },
        )
        .unwrap();
        let (ge_res_s, _, _) = cuda_stream_res
            .embed_tokens_with_profile(&stream_toks, false)
            .unwrap();
        let cap_1_mb = compute_gpu_streaming_vram_cap_mb(&mut cuda_stream_res, 1, 2);
        drop(cuda_stream_res);

        let mut cuda_stream = GeruEngine::open(
            &stream_geru_path,
            EngineConfig {
                num_threads: 2,
                max_vram_mb: Some(cap_1_mb),
                stream_slots: Some(2),
                device: DevicePreference::Gpu,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(cuda_stream.active_backend(), "CUDA");
        let st_mem = cuda_stream.gpu_memory_stats().expect("stream memory stats");
        assert!(!st_mem.is_resident);
        let (ge_stream, _, _) = cuda_stream
            .embed_tokens_with_profile(&stream_toks, false)
            .unwrap();
        let st_mem_after = cuda_stream
            .gpu_memory_stats()
            .expect("stream memory stats after");
        assert!(st_mem_after.dma_bytes_transferred > 0);
        let d = ge_res_s
            .fp32
            .iter()
            .zip(ge_stream.fp32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            d, 0.0,
            "CUDA full-resident vs bounded-stream must be bit-identical (delta={})",
            d
        );
        let _ = std::fs::remove_file(&stream_geru_path);
        d
    };

    let cos_cuda_cpu = cosine_similarity_f32(&ce.fp32, &ge_graph.fp32);
    assert!(cos_cuda_cpu >= 0.995, "CUDA vs CPU cos={}", cos_cuda_cpu);

    // 5. Explicit Vulkan override (`GERU_GPU_BACKEND=vulkan`) parity & `GERU_GPU_IMMA=0` fallback
    if VulkanContext::global().is_ok() {
        let (ge_vk, cos_vk_cpu) = {
            let _g = EnvVarGuard::set("GERU_GPU_BACKEND", "vulkan");
            let mut vk = GeruEngine::open(
                &geru_path,
                EngineConfig {
                    num_threads: 2,
                    device: DevicePreference::Gpu,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(vk.active_backend(), "Vulkan");
            let (e, _, _) = vk.embed_tokens_with_profile(&toks, false).unwrap();
            let c = cosine_similarity_f32(&ce.fp32, &e.fp32);
            (e, c)
        };
        {
            let _g = EnvVarGuard::set("GERU_GPU_IMMA", "0");
            let imma0 = GeruEngine::open(
                &geru_path,
                EngineConfig {
                    num_threads: 2,
                    device: DevicePreference::Gpu,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(imma0.active_backend(), "Vulkan");
        }

        let cos_cuda_vk = cosine_similarity_f32(&ge_vk.fp32, &ge_graph.fp32);
        eprintln!(
            "  CUDA v2 end-to-end: CUDA-vs-CPU={:.6}, Vulkan-vs-CPU={:.6}, CUDA-vs-Vulkan={:.6}, stream_delta={:.1e}",
            cos_cuda_cpu, cos_vk_cpu, cos_cuda_vk, max_stream_delta
        );
        assert!(
            cos_cuda_cpu + 0.002 >= cos_vk_cpu,
            "CUDA vs CPU ({}) worse than Vulkan vs CPU ({})",
            cos_cuda_cpu,
            cos_vk_cpu
        );
        assert!(cos_cuda_vk >= 0.999, "CUDA vs Vulkan cos={}", cos_cuda_vk);
    } else {
        eprintln!(
            "  CUDA v2 end-to-end: CUDA-vs-CPU={:.6}, stream_delta={:.1e} (Vulkan skipped: no Vulkan 1.3 GPU)",
            cos_cuda_cpu, max_stream_delta
        );
    }

    let _ = std::fs::remove_file(&geru_path);
}

#[test]
fn test_cuda_splitk_and_residual_rmsnorm_fusion() {
    use geru_rt::gpu::cuda_sys::{
        CudaApi, CUDA_SUCCESS, CU_CTX_SCHED_AUTO, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
        CU_FUNC_ATTRIBUTE_NUM_REGS,
    };
    use geru_rt::gpu::ptx_kernels::generate_full_ptx;
    use geru_rt::quant::{f16_to_f32, f32_to_f16};
    use std::ffi::c_void;
    use std::ptr;

    let api = match CudaApi::load() {
        Ok(a) => a,
        Err(_) => return,
    };
    assert_eq!(unsafe { (api.cu_init)(0) }, CUDA_SUCCESS);
    let mut dev_count = 0i32;
    api.check(unsafe { (api.cu_device_get_count)(&mut dev_count) }, "cuDeviceGetCount")
        .unwrap();
    if dev_count <= 0 {
        return;
    }
    let mut dev = 0i32;
    api.check(unsafe { (api.cu_device_get)(&mut dev, 0) }, "cuDeviceGet").unwrap();
    let cc_maj = api
        .device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        .unwrap();
    let cc_min = api
        .device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        .unwrap();

    let mut ctx: geru_rt::gpu::cuda_sys::CUcontext = ptr::null_mut();
    api.check(
        unsafe { (api.cu_ctx_create)(&mut ctx, CU_CTX_SCHED_AUTO, dev) },
        "cuCtxCreate_v2",
    )
    .unwrap();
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
    let mut g = G {
        api: &api,
        ctx,
        module: ptr::null_mut(),
        allocs: Vec::new(),
    };
    let arch_prof = geru_rt::gpu::ptx_kernels::CudaArchProfile::for_cc(cc_maj, cc_min);
    let ptx = generate_full_ptx(&arch_prof);
    let (module, _, err_log) = api.load_ptx_module(&ptx).unwrap();
    g.module = module;
    assert!(err_log.is_empty(), "JIT error: {}", err_log);

    let all_kernel_names = [
        "rmsnorm_quant_i8",
        "gemm_i8_tc_m16",
        "gemm_i8_tc_m32",
        "gemm_i8_tc_m64",
        "gemm_qkv_i8_tc_m16",
        "gemm_qkv_i8_tc_m32",
        "gemm_qkv_i8_tc_m64",
        "gemm_gate_up_swiglu_i8_tc_m16",
        "gemm_gate_up_swiglu_i8_tc_m32n64",
        "gemm_gate_up_swiglu_i8_tc_m64",
        "splitk_reduce_rmsnorm_i8",
        "splitk_reduce_swiglu_i8",
        "qknorm_rope_hm_pack",
        "flash_attn_gqa",
        "flash_attn_gqa_tc_d64",
        "flash_attn_gqa_tc_d128",
        "pool_norm_l2",
        "gemv_i8_dp4a",
        "gemv_qkv_i8_dp4a",
        "gemv_gate_up_swiglu_i8_dp4a",
    ];
    let mut fns = std::collections::HashMap::new();
    for &name in &all_kernel_names {
        let cname = std::ffi::CString::new(name).unwrap();
        let mut func: geru_rt::gpu::cuda_sys::CUfunction = ptr::null_mut();
        api.check(unsafe { (api.cu_module_get_function)(&mut func, module, cname.as_ptr()) }, name)
            .unwrap();
        let regs = api.func_attribute(func, CU_FUNC_ATTRIBUTE_NUM_REGS).unwrap();
        let spill = api.func_attribute(func, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES).unwrap();
        assert_eq!(spill, 0, "{} spilled {} bytes (regs={})", name, spill, regs);
        fns.insert(name, func);
    }

    let alloc_up = |g: &mut G, bytes: &[u8]| -> u64 {
        let mut d = 0u64;
        api.check(unsafe { (api.cu_mem_alloc)(&mut d, bytes.len().max(256)) }, "alloc").unwrap();
        g.allocs.push(d);
        if !bytes.is_empty() {
            api.check(
                unsafe {
                    (api.cu_memcpy_htod_async)(
                        d,
                        bytes.as_ptr() as *const c_void,
                        bytes.len(),
                        ptr::null_mut(),
                    )
                },
                "htod",
            )
            .unwrap();
        }
        d
    };
    let alloc_zero = |g: &mut G, len: usize| -> u64 {
        let zeros = vec![0u8; len.max(256)];
        alloc_up(g, &zeros)
    };
    let dl_bytes = |d: u64, len: usize| -> Vec<u8> {
        let mut out = vec![0u8; len];
        api.check(
            unsafe {
                (api.cu_memcpy_dtoh_async)(
                    out.as_mut_ptr() as *mut c_void,
                    d,
                    len,
                    ptr::null_mut(),
                )
            },
            "dtoh",
        )
        .unwrap();
        api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "dtoh_sync")
            .unwrap();
        out
    };
    let dl_f32 = |d: u64, len: usize| -> Vec<f32> {
        let raw = dl_bytes(d, len * 4);
        raw.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let f32_to_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };

    // Pack helpers matching GpuTcI8Row & GpuTcI8Group128
    let pack_v2_row = |n: usize, k: usize, seed: usize| -> (Vec<u8>, Vec<f32>) {
        let n16 = n.div_ceil(16);
        let tile_bytes = 64 + k * 16;
        let mut payload = vec![0u8; n16 * tile_bytes];
        let mut deq = vec![0f32; n * k];
        let n_blocks = k / 32;
        for row in 0..n {
            let scale = 0.01f32 * (1.0 + ((row + seed) % 7) as f32 * 0.25);
            let t16 = row / 16;
            let r16 = row % 16;
            let t_base = t16 * tile_bytes;
            payload[t_base + r16 * 4..t_base + r16 * 4 + 4].copy_from_slice(&scale.to_le_bytes());
            for b in 0..n_blocks {
                for kk in 0..32 {
                    let q = ((((row * 13 + b * 7 + kk * 3 + seed) % 23) as i32) - 11) as i8;
                    payload[t_base + 64 + b * 512 + r16 * 32 + kk] = q as u8;
                    deq[row * k + b * 32 + kk] = (q as f32) * scale;
                }
            }
        }
        (payload, deq)
    };
    let pack_v2_g128 = |n: usize, k: usize, seed: usize| -> (Vec<u8>, Vec<f32>) {
        let n16 = n.div_ceil(16);
        let n_kg = k / 128;
        let mut payload = vec![0u8; n16 * n_kg * 2080];
        let mut deq = vec![0f32; n * k];
        for row in 0..n {
            let t16 = row / 16;
            let r16 = row % 16;
            for kg in 0..n_kg {
                let st = (t16 * n_kg + kg) * 2080;
                let s_f16 = f32_to_f16(0.015f32 * (1.0 + ((row + kg + seed) % 5) as f32 * 0.2));
                let scale = f16_to_f32(s_f16);
                payload[st + r16 * 2..st + r16 * 2 + 2].copy_from_slice(&s_f16.to_le_bytes());
                for ks in 0..4 {
                    for kk in 0..32 {
                        let q = ((((row * 5 + kg * 11 + ks * 17 + kk + seed) % 21) as i32) - 10) as i8;
                        payload[st + 32 + ks * 512 + r16 * 32 + kk] = q as u8;
                        deq[row * k + (kg * 4 + ks) * 32 + kk] = (q as f32) * scale;
                    }
                }
            }
        }
        (payload, deq)
    };
    let pack_x_i8 = |m: usize, k: usize, g_size: usize, seed: usize| -> (Vec<u8>, Vec<f32>) {
        let n_grps = k / g_size;
        let data_bytes = (m * k).div_ceil(256) * 256;
        let mut payload = vec![0u8; data_bytes + m * n_grps * 4];
        let mut deq = vec![0f32; m * k];
        for r in 0..m {
            for grp in 0..n_grps {
                let s = 0.02f32 * (1.0 + ((r + grp + seed) % 9) as f32 * 0.15);
                let sc_off = data_bytes + (r * n_grps + grp) * 4;
                payload[sc_off..sc_off + 4].copy_from_slice(&s.to_le_bytes());
                for c in 0..g_size {
                    let q = ((((r * 19 + grp * 7 + c * 5 + seed) % 25) as i32) - 12) as i8;
                    payload[r * k + grp * g_size + c] = q as u8;
                    deq[r * k + grp * g_size + c] = (q as f32) * s;
                }
            }
        }
        (payload, deq)
    };

    // 1. Test Split-K determinism & accuracy across M=8, 19, 32 on gemm_i8_tc_{m16,m32}
    for &(m, n, k, use_g128, split_k) in &[
        (8usize, 96usize, 512usize, false, 4u32),
        (19usize, 128usize, 512usize, true, 4u32),
        (32usize, 160usize, 1024usize, true, 4u32),
    ] {
        let (w_bytes, _) = if use_g128 {
            pack_v2_g128(n, k, 11)
        } else {
            pack_v2_row(n, k, 11)
        };
        let (x_bytes, _) = pack_x_i8(m, k, 128, 3);
        let bias: Vec<f32> = (0..n).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
        let init_res: Vec<f32> = (0..m * n).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();

        let d_w = alloc_up(&mut g, &w_bytes);
        let d_x = alloc_up(&mut g, &x_bytes);
        let d_b = alloc_up(&mut g, &f32_to_bytes(&bias));
        let d_out1 = alloc_up(&mut g, &f32_to_bytes(&init_res));
        let d_out2 = alloc_up(&mut g, &f32_to_bytes(&init_res));
        let d_out3 = alloc_up(&mut g, &f32_to_bytes(&init_res));
        let d_part = alloc_zero(&mut g, (split_k as usize) * m * n * 4);

        let (kname, bm, bn, thr) = if m <= 16 {
            ("gemm_i8_tc_m16", 16u32, 32u32, 64u32)
        } else {
            ("gemm_i8_tc_m32", 32u32, 32u32, 128u32)
        };
        let gx = (n as u32).div_ceil(bn);
        let gy = (m as u32).div_ceil(bm);
        let base_flags = 64u32 | if use_g128 { 16u32 } else { 0u32 };

        // Baseline split_k = 1
        {
            let mut p = (d_w, d_x, d_b, d_out1, m as u32, n as u32, k as u32, base_flags | 2u32);
            let mut prm: [*mut c_void; 8] = [
                &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void,
                &mut p.2 as *mut _ as *mut c_void, &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
            ];
            api.check(unsafe { (api.cu_launch_kernel)(fns[kname], gx, gy, 1, thr, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "sk1").unwrap();
        }
        // Split-K run A and B (verify determinism)
        for d_out_target in [d_out2, d_out3] {
            let mut p = (d_w, d_x, 0u64, d_part, m as u32, n as u32, k as u32, base_flags);
            let mut prm: [*mut c_void; 8] = [
                &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void,
                &mut p.2 as *mut _ as *mut c_void, &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
            ];
            api.check(unsafe { (api.cu_launch_kernel)(fns[kname], gx, gy, split_k, thr, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "skn").unwrap();
            let mut rp = (d_part, d_b, d_out_target, 0u64, 0u64, 0u64, m as u32, n as u32, split_k, 1e-6f32, 1u32);
            let mut rprm: [*mut c_void; 11] = [
                &mut rp.0 as *mut _ as *mut c_void, &mut rp.1 as *mut _ as *mut c_void,
                &mut rp.2 as *mut _ as *mut c_void, &mut rp.3 as *mut _ as *mut c_void,
                &mut rp.4 as *mut _ as *mut c_void, &mut rp.5 as *mut _ as *mut c_void,
                &mut rp.6 as *mut _ as *mut c_void, &mut rp.7 as *mut _ as *mut c_void,
                &mut rp.8 as *mut _ as *mut c_void, &mut rp.9 as *mut _ as *mut c_void,
                &mut rp.10 as *mut _ as *mut c_void,
            ];
            api.check(unsafe { (api.cu_launch_kernel)(fns["splitk_reduce_rmsnorm_i8"], m as u32, 1, 1, 256, 1, 1, 0, ptr::null_mut(), rprm.as_mut_ptr(), ptr::null_mut()) }, "skred").unwrap();
        }
        api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "sync").unwrap();
        let ref_v = dl_f32(d_out1, m * n);
        let got_a = dl_f32(d_out2, m * n);
        let got_b = dl_f32(d_out3, m * n);
        let max_err = ref_v.iter().zip(got_a.iter()).fold(0f32, |acc, (a, b)| acc.max((a - b).abs()));
        let det_diff = got_a.iter().zip(got_b.iter()).fold(0f32, |acc, (a, b)| acc.max((a - b).abs()));
        assert!(max_err < 1e-4, "Split-K GEMM mismatch M={} N={} K={}: {}", m, n, k, max_err);
        assert_eq!(det_diff, 0.0, "Split-K non-deterministic diff={}", det_diff);
    }

    // 2. Test Split-K QKV (gemm_qkv_i8_tc_{m16,m32}) at M=8 & M=19
    for &(m, nq, nk, nv, k, split_k) in &[(8usize, 128usize, 64usize, 64usize, 512usize, 4u32), (19usize, 192usize, 64usize, 64usize, 512usize, 4u32)] {
        let (wq_b, _) = pack_v2_row(nq, k, 1);
        let (wk_b, _) = pack_v2_row(nk, k, 2);
        let (wv_b, _) = pack_v2_row(nv, k, 3);
        let (x_b, _) = pack_x_i8(m, k, 128, 5);
        let bq: Vec<f32> = (0..nq).map(|i| (i as f32) * 0.01).collect();
        let bk: Vec<f32> = (0..nk).map(|i| -(i as f32) * 0.01).collect();
        let bv: Vec<f32> = (0..nv).map(|i| (i as f32) * 0.005).collect();

        let d_wq = alloc_up(&mut g, &wq_b);
        let d_wk = alloc_up(&mut g, &wk_b);
        let d_wv = alloc_up(&mut g, &wv_b);
        let d_x = alloc_up(&mut g, &x_b);
        let d_bq = alloc_up(&mut g, &f32_to_bytes(&bq));
        let d_bk = alloc_up(&mut g, &f32_to_bytes(&bk));
        let d_bv = alloc_up(&mut g, &f32_to_bytes(&bv));

        let d_oq1 = alloc_zero(&mut g, m * nq * 4);
        let d_ok1 = alloc_zero(&mut g, m * nk * 4);
        let d_ov1 = alloc_zero(&mut g, m * nv * 4);
        let d_oq2 = alloc_zero(&mut g, m * nq * 4);
        let d_ok2 = alloc_zero(&mut g, m * nk * 4);
        let d_ov2 = alloc_zero(&mut g, m * nv * 4);
        let d_pq = alloc_zero(&mut g, (split_k as usize) * m * nq * 4);
        let d_pk = alloc_zero(&mut g, (split_k as usize) * m * nk * 4);
        let d_pv = alloc_zero(&mut g, (split_k as usize) * m * nv * 4);

        let (kname, bm, bn, thr) = if m <= 16 {
            ("gemm_qkv_i8_tc_m16", 16u32, 32u32, 64u32)
        } else {
            ("gemm_qkv_i8_tc_m32", 32u32, 32u32, 128u32)
        };
        let gx = (nq as u32).div_ceil(bn) + (nk as u32).div_ceil(bn) + (nv as u32).div_ceil(bn);
        let gy = (m as u32).div_ceil(bm);

        {
            let mut p = (d_wq, d_wk, d_wv, d_x, d_bq, d_bk, d_bv, d_oq1, d_ok1, d_ov1, m as u32, nq as u32, nk as u32, nv as u32, k as u32, 2u32);
            let mut prm: [*mut c_void; 16] = [
                &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void, &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void, &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
                &mut p.8 as *mut _ as *mut c_void, &mut p.9 as *mut _ as *mut c_void, &mut p.10 as *mut _ as *mut c_void, &mut p.11 as *mut _ as *mut c_void,
                &mut p.12 as *mut _ as *mut c_void, &mut p.13 as *mut _ as *mut c_void, &mut p.14 as *mut _ as *mut c_void, &mut p.15 as *mut _ as *mut c_void,
            ];
            api.check(unsafe { (api.cu_launch_kernel)(fns[kname], gx, gy, 1, thr, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "qkv1").unwrap();
        }
        {
            let mut p = (d_wq, d_wk, d_wv, d_x, 0u64, 0u64, 0u64, d_pq, d_pk, d_pv, m as u32, nq as u32, nk as u32, nv as u32, k as u32, 2u32);
            let mut prm: [*mut c_void; 16] = [
                &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void, &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void, &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
                &mut p.8 as *mut _ as *mut c_void, &mut p.9 as *mut _ as *mut c_void, &mut p.10 as *mut _ as *mut c_void, &mut p.11 as *mut _ as *mut c_void,
                &mut p.12 as *mut _ as *mut c_void, &mut p.13 as *mut _ as *mut c_void, &mut p.14 as *mut _ as *mut c_void, &mut p.15 as *mut _ as *mut c_void,
            ];
            api.check(unsafe { (api.cu_launch_kernel)(fns[kname], gx, gy, split_k, thr, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "qkvn").unwrap();
            for (d_p, d_b, d_o, dim_n) in [(d_pq, d_bq, d_oq2, nq), (d_pk, d_bk, d_ok2, nk), (d_pv, d_bv, d_ov2, nv)] {
                let mut rp = (d_p, d_b, d_o, 0u64, 0u64, 0u64, m as u32, dim_n as u32, split_k, 1e-6f32, 0u32);
                let mut rprm: [*mut c_void; 11] = [
                    &mut rp.0 as *mut _ as *mut c_void, &mut rp.1 as *mut _ as *mut c_void, &mut rp.2 as *mut _ as *mut c_void, &mut rp.3 as *mut _ as *mut c_void,
                    &mut rp.4 as *mut _ as *mut c_void, &mut rp.5 as *mut _ as *mut c_void, &mut rp.6 as *mut _ as *mut c_void, &mut rp.7 as *mut _ as *mut c_void,
                    &mut rp.8 as *mut _ as *mut c_void, &mut rp.9 as *mut _ as *mut c_void, &mut rp.10 as *mut _ as *mut c_void,
                ];
                api.check(unsafe { (api.cu_launch_kernel)(fns["splitk_reduce_rmsnorm_i8"], m as u32, 1, 1, 256, 1, 1, 0, ptr::null_mut(), rprm.as_mut_ptr(), ptr::null_mut()) }, "qkvred").unwrap();
            }
        }
        api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "sync_qkv").unwrap();
        for (d1, d2, len) in [(d_oq1, d_oq2, m * nq), (d_ok1, d_ok2, m * nk), (d_ov1, d_ov2, m * nv)] {
            let v1 = dl_f32(d1, len);
            let v2 = dl_f32(d2, len);
            let err = v1.iter().zip(v2.iter()).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            assert!(err < 1e-4, "Split-K QKV err={}", err);
        }
    }

    // 3. Test Gate+Up+SwiGLU / GeLU-tanh across M=8, 19, 32, 65 (m16/m32/m64 + Split-K)
    for &(m, n, k, tanh, g32_out, split_k) in &[
        (8usize, 256usize, 512usize, false, false, 4u32),
        (19usize, 256usize, 512usize, true, true, 4u32),
        (65usize, 256usize, 512usize, false, false, 1u32),
    ] {
        let (wg_b, wg_deq) = pack_v2_g128(n, k, 21);
        let (wu_b, wu_deq) = pack_v2_g128(n, k, 29);
        let (x_b, x_deq) = pack_x_i8(m, k, 128, 9);
        let d_wg = alloc_up(&mut g, &wg_b);
        let d_wu = alloc_up(&mut g, &wu_b);
        let d_x = alloc_up(&mut g, &x_b);
        let q_bytes = (m * n).div_ceil(256) * 256 + m * (n / if g32_out { 32 } else { 128 }) * 4;
        let d_f1 = alloc_zero(&mut g, m * n * 4);
        let d_q1 = alloc_zero(&mut g, q_bytes);
        let d_f2 = alloc_zero(&mut g, m * n * 4);
        let d_q2 = alloc_zero(&mut g, q_bytes);

        let (kname, bm, bn, thr, dyn_smem) = {
            let cfg = if m <= 16 {
                geru_rt::gpu::ptx_kernels::GEMM_GATE_UP_SWIGLU_TC_M16_CFG
            } else if m <= 32 {
                geru_rt::gpu::ptx_kernels::GEMM_GATE_UP_SWIGLU_TC_M32N64_CFG
            } else {
                geru_rt::gpu::ptx_kernels::GEMM_GATE_UP_SWIGLU_TC_M64_CFG
            };
            let smem = geru_rt::gpu::ptx_kernels::gemm_tc_dyn_smem_bytes_for_profile(&cfg, &arch_prof, true);
            configure_cuda_dyn_smem(&api, fns[cfg.name], smem);
            (cfg.name, cfg.bm, cfg.bn, cfg.threads(), smem)
        };
        let gx = (n as u32).div_ceil(bn);
        let gy = (m as u32).div_ceil(bm);
        let mut flags = 4u32 | 8u32 | 64u32 | 512u32;
        if tanh {
            flags |= 16u32;
        }
        if g32_out {
            flags |= 2048u32;
        }
        {
            let mut p = (d_wg, d_wu, d_x, d_f1, d_q1, m as u32, n as u32, k as u32, flags);
            let mut prm: [*mut c_void; 9] = [
                &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void, &mut p.8 as *mut _ as *mut c_void,
            ];
            api.check(unsafe { (api.cu_launch_kernel)(fns[kname], gx, gy, 1, thr, 1, 1, dyn_smem, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "gu1").unwrap();
        }
        if split_k > 1 {
            let d_pg = alloc_zero(&mut g, (split_k as usize) * m * n * 4);
            let d_pu = alloc_zero(&mut g, (split_k as usize) * m * n * 4);
            let mut p = (d_wg, d_wu, d_x, d_pg, d_pu, m as u32, n as u32, k as u32, flags);
            let mut prm: [*mut c_void; 9] = [
                &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void, &mut p.8 as *mut _ as *mut c_void,
            ];
            api.check(unsafe { (api.cu_launch_kernel)(fns[kname], gx, gy, split_k, thr, 1, 1, dyn_smem, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "gun").unwrap();
            let mut rg = (d_pg, d_pu, d_f2, d_q2, m as u32, n as u32, split_k, flags);
            let mut rprm: [*mut c_void; 8] = [
                &mut rg.0 as *mut _ as *mut c_void, &mut rg.1 as *mut _ as *mut c_void, &mut rg.2 as *mut _ as *mut c_void,
                &mut rg.3 as *mut _ as *mut c_void, &mut rg.4 as *mut _ as *mut c_void, &mut rg.5 as *mut _ as *mut c_void,
                &mut rg.6 as *mut _ as *mut c_void, &mut rg.7 as *mut _ as *mut c_void,
            ];
            api.check(unsafe { (api.cu_launch_kernel)(fns["splitk_reduce_swiglu_i8"], (n as u32).div_ceil(1024), m as u32, 1, 256, 1, 1, 0, ptr::null_mut(), rprm.as_mut_ptr(), ptr::null_mut()) }, "gured").unwrap();
            api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "sync_gu").unwrap();
            let f1 = dl_f32(d_f1, m * n);
            let f2 = dl_f32(d_f2, m * n);
            // Verify baseline against exact CPU reference at M=8, 19, 65
            let mut cpu_max_err = 0f32;
            for r in 0..m {
                for c in 0..n {
                    let mut dg = 0f32;
                    let mut du = 0f32;
                    for kk in 0..k {
                        let xv = x_deq[r * k + kk];
                        dg += xv * wg_deq[c * k + kk];
                        du += xv * wu_deq[c * k + kk];
                    }
                    let act = if tanh {
                        let inner = 0.79788456f32 * (dg + 0.044715f32 * dg * dg * dg);
                        0.5f32 * dg * (1.0f32 + inner.clamp(-12.0, 12.0).tanh())
                    } else {
                        dg / (1.0f32 + (-dg).exp())
                    };
                    cpu_max_err = cpu_max_err.max((f1[r * n + c] - act * du).abs());
                }
            }
            assert!(cpu_max_err < 2e-4, "GateUp SwiGLU CPU ref err={} M={}", cpu_max_err, m);
            let err = f1.iter().zip(f2.iter()).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            assert!(err < 1e-4, "Split-K SwiGLU f32 err={}", err);
            let q1 = dl_bytes(d_q1, q_bytes);
            let q2 = dl_bytes(d_q2, q_bytes);
            let data_bytes = m * n;
            let mut max_q_diff = 0i32;
            for idx in 0..data_bytes {
                max_q_diff = max_q_diff.max(((q1[idx] as i8 as i32) - (q2[idx] as i8 as i32)).abs());
            }
            assert!(
                max_q_diff <= 1,
                "Split-K SwiGLU quantized i8 max diff={} (expected <= 1) M={}",
                max_q_diff,
                m
            );
            let sc_off = data_bytes.div_ceil(256) * 256;
            for (c1, c2) in q1[sc_off..].chunks_exact(4).zip(q2[sc_off..].chunks_exact(4)) {
                let s1 = f32::from_le_bytes([c1[0], c1[1], c1[2], c1[3]]);
                let s2 = f32::from_le_bytes([c2[0], c2[1], c2[2], c2[3]]);
                assert!((s1 - s2).abs() < 1e-5, "Split-K SwiGLU scale diff: {} vs {}", s1, s2);
            }
        } else {
            // Also verify m64 (M=65) output scales match CPU recomputation
            api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "sync_gu64").unwrap();
            let f1 = dl_f32(d_f1, m * n);
            let q1 = dl_bytes(d_q1, q_bytes);
            let sc_base = (m * n).div_ceil(256) * 256;
            for r in 0..m {
                for grp in 0..(n / 128) {
                    let amax = (0..128).fold(0f32, |a, c| a.max(f1[r * n + grp * 128 + c].abs()));
                    let sd = f32::from_le_bytes(q1[sc_base + (r * (n / 128) + grp) * 4..sc_base + (r * (n / 128) + grp) * 4 + 4].try_into().unwrap());
                    assert!((sd - amax / 127.0).abs() < 1e-5);
                }
            }
        }
    }

    // 4. Test Fused Split-K Reduce + Residual + RMSNorm + i8_g128 & Single-Read rmsnorm_quant_i8
    {
        let (m, n, split_k) = (12usize, 1024usize, 4u32);
        let parts: Vec<f32> = (0..(split_k as usize) * m * n)
            .map(|i| (((i * 17) % 101) as f32 - 50.0) * 0.005)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| ((i % 9) as f32 - 4.0) * 0.02).collect();
        let x0: Vec<f32> = (0..m * n).map(|i| (((i * 23) % 89) as f32 - 44.0) * 0.03).collect();
        let gam: Vec<f32> = (0..n).map(|i| 0.8 + ((i % 7) as f32) * 0.05).collect();

        let d_part = alloc_up(&mut g, &f32_to_bytes(&parts));
        let d_bias = alloc_up(&mut g, &f32_to_bytes(&bias));
        let d_x = alloc_up(&mut g, &f32_to_bytes(&x0));
        let d_gam = alloc_up(&mut g, &f32_to_bytes(&gam));
        let d_of32 = alloc_zero(&mut g, m * n * 4);
        let q_bytes = (m * n).div_ceil(256) * 256 + m * (n / 128) * 4;
        let d_oq8 = alloc_zero(&mut g, q_bytes);

        let mut rp = (d_part, d_bias, d_x, d_gam, d_of32, d_oq8, m as u32, n as u32, split_k, 1e-6f32, 1u32 | 4u32 | 256u32);
        let mut rprm: [*mut c_void; 11] = [
            &mut rp.0 as *mut _ as *mut c_void, &mut rp.1 as *mut _ as *mut c_void, &mut rp.2 as *mut _ as *mut c_void,
            &mut rp.3 as *mut _ as *mut c_void, &mut rp.4 as *mut _ as *mut c_void, &mut rp.5 as *mut _ as *mut c_void,
            &mut rp.6 as *mut _ as *mut c_void, &mut rp.7 as *mut _ as *mut c_void, &mut rp.8 as *mut _ as *mut c_void,
            &mut rp.9 as *mut _ as *mut c_void, &mut rp.10 as *mut _ as *mut c_void,
        ];
        api.check(unsafe { (api.cu_launch_kernel)(fns["splitk_reduce_rmsnorm_i8"], m as u32, 1, 1, 256, 1, 1, 0, ptr::null_mut(), rprm.as_mut_ptr(), ptr::null_mut()) }, "fused_rn").unwrap();

        // Also run single-read fast path rmsnorm_quant_i8 directly on a 2560-dim row with add_res
        let k2560 = 2560usize;
        let res2: Vec<f32> = (0..m * k2560).map(|i| (((i * 7) % 31) as f32 - 15.0) * 0.02).collect();
        let x2: Vec<f32> = (0..m * k2560).map(|i| (((i * 11) % 41) as f32 - 20.0) * 0.03).collect();
        let gam2: Vec<f32> = (0..k2560).map(|i| 0.9 + ((i % 5) as f32) * 0.04).collect();
        let d_x2 = alloc_up(&mut g, &f32_to_bytes(&x2));
        let d_res2 = alloc_up(&mut g, &f32_to_bytes(&res2));
        let d_gam2 = alloc_up(&mut g, &f32_to_bytes(&gam2));
        let d_of2 = alloc_zero(&mut g, m * k2560 * 4);
        let qb2 = (m * k2560).div_ceil(256) * 256 + m * (k2560 / 128) * 4;
        let d_oq2 = alloc_zero(&mut g, qb2);
        let mut p2 = (d_x2, d_res2, d_gam2, d_of2, d_oq2, m as u32, k2560 as u32, 1e-6f32, 1u32 | 4u32 | 256u32, 0u64);
        let mut prm2: [*mut c_void; 10] = [
            &mut p2.0 as *mut _ as *mut c_void, &mut p2.1 as *mut _ as *mut c_void, &mut p2.2 as *mut _ as *mut c_void,
            &mut p2.3 as *mut _ as *mut c_void, &mut p2.4 as *mut _ as *mut c_void, &mut p2.5 as *mut _ as *mut c_void,
            &mut p2.6 as *mut _ as *mut c_void, &mut p2.7 as *mut _ as *mut c_void, &mut p2.8 as *mut _ as *mut c_void,
            &mut p2.9 as *mut _ as *mut c_void,
        ];
        api.check(unsafe { (api.cu_launch_kernel)(fns["rmsnorm_quant_i8"], m as u32, 1, 1, 256, 1, 1, 0, ptr::null_mut(), prm2.as_mut_ptr(), ptr::null_mut()) }, "rn_fast").unwrap();

        api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "sync_rn").unwrap();
        let got_x = dl_f32(d_x, m * n);
        let got_of = dl_f32(d_of32, m * n);
        let got_oq = dl_bytes(d_oq8, q_bytes);
        let sc_off_base = (m * n).div_ceil(256) * 256;
        let mut max_x_err = 0f32;
        let mut max_of_err = 0f32;
        for r in 0..m {
            let mut row_x = vec![0f32; n];
            let mut sum_sq = 0f64;
            for c in 0..n {
                let mut s = 0f32;
                for sl in 0..(split_k as usize) {
                    s += parts[sl * m * n + r * n + c];
                }
                let xv = x0[r * n + c] + s + bias[c];
                row_x[c] = xv;
                sum_sq += (xv as f64) * (xv as f64);
                max_x_err = max_x_err.max((got_x[r * n + c] - xv).abs());
            }
            let inv = (1.0 / (sum_sq / (n as f64) + 1e-6).sqrt()) as f32;
            for c in 0..n {
                let y = row_x[c] * inv * gam[c];
                max_of_err = max_of_err.max((got_of[r * n + c] - y).abs());
            }
            for grp in 0..(n / 128) {
                let amax = (0..128).fold(0f32, |a, c| a.max(got_of[r * n + grp * 128 + c].abs()));
                let sd = f32::from_le_bytes(got_oq[sc_off_base + (r * (n / 128) + grp) * 4..sc_off_base + (r * (n / 128) + grp) * 4 + 4].try_into().unwrap());
                assert!((sd - amax / 127.0).abs() < 1e-5);
            }
        }
        assert!(max_x_err < 1e-5, "fused residual max_err={}", max_x_err);
        assert!(max_of_err < 1e-5, "fused rmsnorm max_err={}", max_of_err);

        let got_of2 = dl_f32(d_of2, m * k2560);
        let mut max_2560_err = 0f32;
        for r in 0..m {
            let mut row_x = vec![0f32; k2560];
            let mut sum_sq = 0f64;
            for c in 0..k2560 {
                let xv = x2[r * k2560 + c] + res2[r * k2560 + c];
                row_x[c] = xv;
                sum_sq += (xv as f64) * (xv as f64);
            }
            let inv = (1.0 / (sum_sq / (k2560 as f64) + 1e-6).sqrt()) as f32;
            for c in 0..k2560 {
                let y = row_x[c] * inv * gam2[c];
                max_2560_err = max_2560_err.max((got_of2[r * k2560 + c] - y).abs());
            }
        }
        assert!(max_2560_err < 1e-5, "single-read rmsnorm K=2560 max_err={}", max_2560_err);
    }
}

#[test]
fn test_vulkan_tiled_gguf_q8_0_and_float_fallback() {
    use geru_rt::gpu::memory::GpuBuffer;
    use geru_rt::gpu::pipelines::FallbackGemmPc;
    use geru_rt::gpu::vk_sys::*;
    use geru_rt::quant::{f16_to_f32, f32_to_bf16, f32_to_f16};

    let Ok(ctx) = VulkanContext::global() else {
        eprintln!("[SKIP] No Vulkan 1.3 GPU available");
        return;
    };
    let pipes = &ctx.pipelines;

    let alloc_host = |bytes: &[u8]| -> GpuBuffer {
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
            .expect("alloc host buffer")
        };
        if !bytes.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.mapped_ptr, bytes.len());
            }
        }
        let _ = &mut buf;
        buf
    };
    let f32_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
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
        vk_check((ctx.fns.create_command_pool)(ctx.device, &cp_ci, std::ptr::null(), &mut cmd_pool), "cp").unwrap();
        let cb_ai = VkCommandBufferAllocateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: std::ptr::null(),
            commandPool: cmd_pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: 1,
        };
        vk_check((ctx.fns.allocate_command_buffers)(ctx.device, &cb_ai, &mut cmd_buf), "cb").unwrap();
        let f_ci = VkFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
        };
        vk_check((ctx.fns.create_fence)(ctx.device, &f_ci, std::ptr::null(), &mut fence), "fence").unwrap();
    }

    let run_fb = |pc: FallbackGemmPc, gx: u32, gy: u32| {
        unsafe {
            vk_check((ctx.fns.reset_fences)(ctx.device, 1, &fence), "rf").unwrap();
            vk_check((ctx.fns.reset_command_buffer)(cmd_buf, 0), "rcb").unwrap();
            let bi = VkCommandBufferBeginInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                pNext: std::ptr::null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                pInheritanceInfo: std::ptr::null(),
            };
            vk_check((ctx.fns.begin_command_buffer)(cmd_buf, &bi), "bcb").unwrap();
            (ctx.fns.cmd_bind_pipeline)(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.gguf_fallback_gemm as VkPipeline);
            (ctx.fns.cmd_push_constants)(
                cmd_buf,
                pipes.layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                std::mem::size_of::<FallbackGemmPc>() as u32,
                (&pc as *const FallbackGemmPc) as *const std::ffi::c_void,
            );
            (ctx.fns.cmd_dispatch)(cmd_buf, gx, gy, 1);
            vk_check((ctx.fns.end_command_buffer)(cmd_buf), "ecb").unwrap();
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
            vk_check(ctx.submit_compute_queue(1, &si, fence), "qs").unwrap();
            vk_check((ctx.fns.wait_for_fences)(ctx.device, 1, &fence, VK_TRUE, u64::MAX), "wf").unwrap();
        }
    };

    // A. Q8_0 (type_id=3): test small M=8 AND multi-tile boundary M=70, N=130, K=256 (34-byte unaligned odd blocks + bias + res)
    for &(m, n, k, with_bias_res) in &[(8usize, 96usize, 128usize, false), (70usize, 130usize, 256usize, true)] {
        let nb = k / 32;
        let mut w_bytes = vec![0u8; n * nb * 34];
        let mut w_q = vec![0i8; n * k];
        let mut w_d = vec![0f32; n * nb];
        for r in 0..n {
            for b in 0..nb {
                let d_h = f32_to_f16(0.02f32 * (1.0 + ((r + b) % 7) as f32 * 0.15));
                let d_f = f16_to_f32(d_h);
                w_d[r * nb + b] = d_f;
                let off = (r * nb + b) * 34;
                w_bytes[off..off + 2].copy_from_slice(&d_h.to_le_bytes());
                for kk in 0..32 {
                    let q = ((((r * 13 + b * 7 + kk * 3) % 27) as i32) - 13) as i8;
                    w_q[r * k + b * 32 + kk] = q;
                    w_bytes[off + 2 + kk] = q as u8;
                }
            }
        }
        let mut x_bytes = vec![0u8; m * nb * 40];
        let mut x_q = vec![0i8; m * k];
        let mut x_d = vec![0f32; m * nb];
        for r in 0..m {
            for b in 0..nb {
                let d_f = 0.03f32 * (1.0 + ((r * 3 + b) % 5) as f32 * 0.2);
                x_d[r * nb + b] = d_f;
                let off = (r * nb + b) * 40;
                for kk in 0..32 {
                    let q = ((((r * 11 + b * 5 + kk * 7) % 25) as i32) - 12) as i8;
                    x_q[r * k + b * 32 + kk] = q;
                    x_bytes[off + kk] = q as u8;
                }
                x_bytes[off + 32..off + 36].copy_from_slice(&d_f.to_le_bytes());
            }
        }
        let bias: Vec<f32> = (0..n).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        let res0: Vec<f32> = (0..m * n).map(|i| if with_bias_res { ((i % 11) as f32 - 5.0) * 0.1 } else { 0.0 }).collect();

        let mut bw = alloc_host(&w_bytes);
        let mut bx = alloc_host(&x_bytes);
        let mut bb = alloc_host(&f32_bytes(&bias));
        let mut bout = alloc_host(&f32_bytes(&res0));

        run_fb(
            FallbackGemmPc {
                w_ptr: bw.device_address,
                x_f32_ptr: 0,
                x_q8_ptr: bx.device_address,
                bias_ptr: if with_bias_res { bb.device_address } else { 0 },
                out_ptr: bout.device_address,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                type_id: 3,
                flags: if with_bias_res { 1 } else { 0 },
                _pad: 0,
            },
            (n as u32).div_ceil(64),
            (m as u32).div_ceil(64),
        );

        let mut got = vec![0f32; m * n];
        unsafe {
            std::ptr::copy_nonoverlapping(bout.mapped_ptr, got.as_mut_ptr() as *mut u8, m * n * 4);
        }
        let mut max_err = 0f32;
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = if with_bias_res { res0[mi * n + ni] + bias[ni] } else { 0.0 };
                for b in 0..nb {
                    let mut idot = 0i32;
                    for kk in 0..32 {
                        idot += (w_q[ni * k + b * 32 + kk] as i32) * (x_q[mi * k + b * 32 + kk] as i32);
                    }
                    acc += (idot as f32) * w_d[ni * nb + b] * x_d[mi * nb + b];
                }
                max_err = max_err.max((got[mi * n + ni] - acc).abs());
            }
        }
        assert!(max_err < 2e-4, "Q8_0 tiled fallback M={} N={} max_err={}", m, n, max_err);
        unsafe {
            bw.destroy(ctx.device, &ctx.fns);
            bx.destroy(ctx.device, &ctx.fns);
            bb.destroy(ctx.device, &ctx.fns);
            bout.destroy(ctx.device, &ctx.fns);
        }
    }

    // B. F32 (0), F16 (1), BF16 (2) tiled fallback on unaligned boundary (M=67, N=71, K=83)
    let (m, n, k) = (67usize, 71usize, 83usize);
    let x_f32: Vec<f32> = (0..m * k).map(|i| (((i * 13) % 41) as f32 - 20.0) * 0.04).collect();
    let w_f32: Vec<f32> = (0..n * k).map(|i| (((i * 17) % 37) as f32 - 18.0) * 0.03).collect();
    let mut bx = alloc_host(&f32_bytes(&x_f32));
    for type_id in [0u32, 1u32, 2u32] {
        let w_bytes = match type_id {
            0 => f32_bytes(&w_f32),
            1 => {
                let mut v = Vec::with_capacity(n * k * 2);
                for &val in &w_f32 {
                    v.extend_from_slice(&f32_to_f16(val).to_le_bytes());
                }
                v
            }
            _ => {
                let mut v = Vec::with_capacity(n * k * 2);
                for &val in &w_f32 {
                    v.extend_from_slice(&f32_to_bf16(val).to_le_bytes());
                }
                v
            }
        };
        let mut bw = alloc_host(&w_bytes);
        let zeros = vec![0f32; m * n];
        let mut bout = alloc_host(&f32_bytes(&zeros));
        run_fb(
            FallbackGemmPc {
                w_ptr: bw.device_address,
                x_f32_ptr: bx.device_address,
                x_q8_ptr: 0,
                bias_ptr: 0,
                out_ptr: bout.device_address,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                type_id,
                flags: 0,
                _pad: 0,
            },
            (n as u32).div_ceil(64),
            (m as u32).div_ceil(64),
        );
        let mut got = vec![0f32; m * n];
        unsafe {
            std::ptr::copy_nonoverlapping(bout.mapped_ptr, got.as_mut_ptr() as *mut u8, m * n * 4);
        }
        let mut max_err = 0f32;
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = 0f32;
                for ki in 0..k {
                    let wv = match type_id {
                        0 => w_f32[ni * k + ki],
                        1 => f16_to_f32(f32_to_f16(w_f32[ni * k + ki])),
                        _ => f32::from_bits((f32_to_bf16(w_f32[ni * k + ki]) as u32) << 16),
                    };
                    acc += x_f32[mi * k + ki] * wv;
                }
                max_err = max_err.max((got[mi * n + ni] - acc).abs());
            }
        }
        let tol = if type_id == 0 { 1e-4 } else { 2e-3 };
        assert!(max_err < tol, "fallback type_id={} max_err={}", type_id, max_err);
        unsafe {
            bw.destroy(ctx.device, &ctx.fns);
            bout.destroy(ctx.device, &ctx.fns);
        }
    }
    unsafe {
        bx.destroy(ctx.device, &ctx.fns);
        (ctx.fns.destroy_fence)(ctx.device, fence, std::ptr::null());
        (ctx.fns.destroy_command_pool)(ctx.device, cmd_pool, std::ptr::null());
    }
}

#[test]
fn test_gpu_small_m_threshold_lowering_end_to_end() {
    let _tel_guard = TelemetryStateGuard::new();
    struct EnvVarGuard {
        key: &'static str,
        prev: Option<String>,
    }
    impl EnvVarGuard {
        fn set(key: &'static str, val: &str) -> Self {
            let prev = std::env::var(key).ok();
            unsafe {
                std::env::set_var(key, val);
            }
            Self { key, prev }
        }
    }
    impl Drop for EnvVarGuard {
        fn drop(&mut self) {
            unsafe {
                match &self.prev {
                    Some(v) => std::env::set_var(self.key, v),
                    None => std::env::remove_var(self.key),
                }
            }
        }
    }

    let model_path = Path::new("benchmarks/models/harrier-oss-v1-0.6b.geru");
    if !model_path.exists() {
        return;
    }
    let mut cpu = GeruEngine::open(
        model_path,
        EngineConfig {
            num_threads: 4,
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let encoded = cpu.tokenizer.encode(
        "Instruct: Retrieve semantically similar passages.\nQuery: How do bare metal Tensor Core kernels optimize small batch transformer inference latency across modern NVIDIA GPUs?",
        true,
    );
    assert!(encoded.len() >= 19, "encodedlen={}", encoded.len());
    let toks_8: Vec<u32> = encoded[..8].to_vec();
    let toks_12: Vec<u32> = encoded[..12].to_vec();
    let toks_19: Vec<u32> = encoded[..19].to_vec();

    // Test both default CUDA backend and Vulkan backend at M = 8, 12, 19
    for backend_opt in [None, Some("vulkan")] {
        if backend_opt == Some("vulkan") && VulkanContext::global().is_err() {
            eprintln!("[SKIP] Vulkan M=8/12/19 check skipped (no Vulkan 1.3 GPU available)");
            continue;
        }
        let _guard = backend_opt.map(|b| EnvVarGuard::set("GERU_GPU_BACKEND", b));
        let mut gpu = GeruEngine::open(
            model_path,
            EngineConfig {
                num_threads: 4,
                device: DevicePreference::Gpu,
                ..Default::default()
            },
        )
        .unwrap();
        for toks in [&toks_8, &toks_12, &toks_19] {
            let (ce, _) = cpu.embed_tokens(toks, false).unwrap();
            gpu.reset_deep_profiler();
            let (ge, _, _) = gpu.embed_tokens_with_profile(toks, true).unwrap();
            let prof = gpu.gpu_detailed_profile().expect("detailed profile");
            assert!(
                prof.dispatch_telemetry.coopmat_dispatches > 0,
                "backend={} M={} must engage Tensor Core / CoopMat dispatches!",
                gpu.active_backend(),
                toks.len()
            );
            let cos = cosine_similarity_f32(&ce.fp32, &ge.fp32);
            assert!(
                cos >= 0.9985,
                "backend={} M={} cos={}",
                gpu.active_backend(),
                toks.len(),
                cos
            );
        }
    }
}

#[test]
fn test_nvme_direct_reader_parity_and_async_overlap() {
    use geru_rt::gpu::nvme_dma::{AlignedHostBuf, NvmeAsyncSlot, NvmeDirectReader};

    let geru_path = temp_test_path("nvme_direct.geru");
    build_synthetic_geru_container(&geru_path, 4);
    let raw_bytes = std::fs::read(&geru_path).unwrap();
    let view = GeruContainerView::parse_and_validate(&raw_bytes).unwrap();
    let lr_off = view.header().layers_region_offset;
    let lr_len = view.header().layers_region_byte_len as usize;
    assert!(lr_len > 8192);

    let mut reader = NvmeDirectReader::open(&geru_path).unwrap();
    assert_eq!(reader.file_size(), raw_bytes.len() as u64);
    #[cfg(windows)]
    {
        assert!(reader.is_direct_io(), "expected FILE_FLAG_NO_BUFFERING on NTFS");
        assert!(reader.is_async_io(), "expected FILE_FLAG_OVERLAPPED on NTFS");
    }

    // Verify arbitrary unaligned offsets + sector-spanning + tail EOF slices
    let spans = [
        (0usize, 64usize),
        (137usize, 5003usize),
        ((lr_off as usize) + 17, lr_len.min(65555) - 17),
        (raw_bytes.len() - 4100, 4100usize),
        (raw_bytes.len() - 333, 333usize),
    ];
    for &(off, len) in &spans {
        let mut dst = vec![0u8; len];
        reader.read_exact_at(off as u64, &mut dst).unwrap();
        assert_eq!(
            &dst[..],
            &raw_bytes[off..off + len],
            "NvmeDirectReader mismatch at ({}, {})",
            off,
            len
        );
    }

    // Verify overlapped double-buffered async reads across 2 AlignedHostBufs
    let half = lr_len / 2;
    let mut b0 = AlignedHostBuf::alloc(NvmeDirectReader::required_staging_bytes(lr_off, half)).unwrap();
    let mut b1 = AlignedHostBuf::alloc(NvmeDirectReader::required_staging_bytes(
        lr_off + (half as u64),
        lr_len - half,
    ))
    .unwrap();
    let mut s0 = NvmeAsyncSlot::new().unwrap();
    let mut s1 = NvmeAsyncSlot::new().unwrap();

    // SAFETY: `b0`/`b1` and `s0`/`s1` outlive and remain untouched until `wait_read_async` below.
    unsafe {
        reader.start_read_async(lr_off, half, &mut b0, &mut s0).unwrap();
        reader
            .start_read_async(lr_off + (half as u64), lr_len - half, &mut b1, &mut s1)
            .unwrap();
    }

    let (p0, g0) = reader.wait_read_async(&mut s0).unwrap();
    let (p1, g1) = reader.wait_read_async(&mut s1).unwrap();
    assert_eq!(g0, half);
    assert_eq!(g1, lr_len - half);
    let lr_slice = view.layers_region_slice();
    assert_eq!(&b0.as_slice(p0 + g0)[p0..p0 + g0], &lr_slice[..half]);
    assert_eq!(&b1.as_slice(p1 + g1)[p1..p1 + g1], &lr_slice[half..]);

    // Out-of-bounds read must error cleanly
    let mut oob = vec![0u8; 64];
    assert!(reader.read_exact_at(raw_bytes.len() as u64, &mut oob).is_err());

    drop(reader);
    let _ = std::fs::remove_file(&geru_path);
}

#[test]
fn test_auto_hybrid_and_nvme_streaming_cuda_vulkan_exact_parity() {
    struct EnvVarGuard {
        key: &'static str,
        prev: Option<String>,
    }
    impl EnvVarGuard {
        fn set(key: &'static str, val: &str) -> Self {
            let prev = std::env::var(key).ok();
            unsafe {
                std::env::set_var(key, val);
            }
            Self { key, prev }
        }
    }
    impl Drop for EnvVarGuard {
        fn drop(&mut self) {
            unsafe {
                match &self.prev {
                    Some(v) => std::env::set_var(self.key, v),
                    None => std::env::remove_var(self.key),
                }
            }
        }
    }

    // 1) Synthetic `.geru` (6 layers, ~3.3 MiB/layer): validates full resident vs tight VRAM+RAM (Tier-3 NVMe) vs impossible cap on CUDA & Vulkan
    let geru_path = temp_test_path("auto_hybrid_streaming.geru");
    build_synthetic_geru_v2_container_custom(&geru_path, 6, "last", 512, 1536, 8, 2, 64);
    let toks = vec![1u32, 5, 11, 17, 23, 31, 43, 59];
    let batch = vec![vec![1u32, 5, 11], vec![17u32, 23, 31, 43, 59]];

    for backend_opt in [None, Some("vulkan")] {
        if backend_opt == Some("vulkan") && VulkanContext::global().is_err() {
            eprintln!("[SKIP] Vulkan AutoHybrid synthetic check skipped (no Vulkan 1.3 GPU available)");
            continue;
        }
        let _guard = backend_opt.map(|b| EnvVarGuard::set("GERU_GPU_BACKEND", b));

        if active_gpu_is_non32_vulkan() {
            let res = GeruEngine::open(
                &geru_path,
                EngineConfig {
                    num_threads: 2,
                    device: DevicePreference::Gpu,
                    ..Default::default()
                },
            );
            assert_vulkan_requires_subgroup32(
                res,
                "test_auto_hybrid_and_nvme_streaming_cuda_vulkan_exact_parity (i8_g128)",
            );
            continue;
        }

        let mut eng_all = GeruEngine::open(
            &geru_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Gpu,
                ..Default::default()
            },
        )
        .unwrap();
        let stats_all = eng_all.gpu_memory_stats().unwrap();
        assert!(stats_all.is_resident);
        assert_eq!(stats_all.pinned_layer_count, 6);
        assert_eq!(stats_all.pinned_ram_layer_count, 0);
        assert_eq!(stats_all.nvme_stream_layer_count, 0);
        let cap_2_mb = compute_gpu_streaming_vram_cap_mb(&mut eng_all, 2, 2);
        let fixed_host_bytes =
            geru_rt::budget::GPU_HOST_BASE_OVERHEAD_BYTES.saturating_add(stats_all.staging_host_bytes);
        let tight_host_mb = fixed_host_bytes.div_ceil(1024 * 1024) + 1;
        let (emb_all, _) = eng_all.embed_tokens(&toks, true).unwrap();
        let (batch_all, _) = eng_all.embed_batch_budgeted(batch.clone()).unwrap();
        drop(eng_all);

        let mut eng_l2 = GeruEngine::open(
            &geru_path,
            EngineConfig {
                num_threads: 2,
                max_vram_mb: Some(cap_2_mb),
                max_ram_mb: Some(tight_host_mb),
                stream_slots: Some(2),
                device: DevicePreference::Gpu,
                ..Default::default()
            },
        )
        .unwrap();
        let stats_l2 = eng_l2.gpu_memory_stats().unwrap();
        assert!(!stats_l2.is_resident);
        assert_eq!(stats_l2.pinned_layer_count, 0);
        assert_eq!(stats_l2.pinned_ram_layer_count, 0);
        assert_eq!(stats_l2.nvme_stream_layer_count, 6);
        let (emb_l2, _) = eng_l2.embed_tokens(&toks, true).unwrap();
        let (batch_l2, _) = eng_l2.embed_batch_budgeted(batch.clone()).unwrap();
        let max_d_l2 = emb_all
            .fp32
            .iter()
            .zip(emb_l2.fp32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(max_d_l2, 0.0, "bounded NVMe streaming delta={}", max_d_l2);
        for (a, b) in batch_all.iter().zip(batch_l2.iter()) {
            let d = a
                .fp32
                .iter()
                .zip(b.fp32.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(d, 0.0, "bounded NVMe streaming batch delta={}", d);
        }
        drop(eng_l2);

        let err_impossible = GeruEngine::open(
            &geru_path,
            EngineConfig {
                num_threads: 2,
                max_vram_mb: Some(1),
                stream_slots: Some(2),
                device: DevicePreference::Gpu,
                ..Default::default()
            },
        );
        assert!(
            err_impossible.is_err(),
            "impossible max_vram_mb=1 must be rejected cleanly instead of silently exceeding budget"
        );
    }

    let _ = std::fs::remove_file(&geru_path);

    // 2) Real `.geru` model test when available (`harrier-oss-v1-0.6b.geru`):
    //    verifies partial `0 < K < L` VRAM+PinnedRAM split under `max_vram_mb = 384` (process-total VRAM budget) AND exact `0.0` parity!
    let real_model = Path::new("benchmarks/models/harrier-oss-v1-0.6b.geru");
    if real_model.exists() {
        for backend_opt in [None, Some("vulkan")] {
            if backend_opt == Some("vulkan") && VulkanContext::global().is_err() {
                eprintln!("[SKIP] Vulkan AutoHybrid harrier check skipped (no Vulkan 1.3 GPU available)");
                continue;
            }
            let _guard = backend_opt.map(|b| EnvVarGuard::set("GERU_GPU_BACKEND", b));
            let mut m_all = GeruEngine::open(
                real_model,
                EngineConfig {
                    num_threads: 4,
                    device: DevicePreference::Gpu,
                    ..Default::default()
                },
            )
            .unwrap();
            let real_toks = m_all
                .tokenizer
                .encode("Query: verify auto-hybrid VRAM and locked Host RAM streaming parity.", true);
            let real_batch = vec![
                real_toks.clone(),
                m_all.tokenizer.encode("Document: second sample for AutoHybrid batch parity verification.", true),
            ];
            let (ref_e, _) = m_all.embed_tokens(&real_toks, true).unwrap();
            let (ref_batch, _) = m_all.embed_batch_budgeted(real_batch.clone()).unwrap();
            drop(m_all);

            let cap_mb = if backend_opt == Some("vulkan") {
                384
            } else {
                adaptive_harrier_vram_cap_mb_in_test(384)
            };
            let mut m_ah = GeruEngine::open(
                real_model,
                EngineConfig {
                    num_threads: 4,
                    max_vram_mb: Some(cap_mb),
                    stream_slots: Some(2),
                    device: DevicePreference::Gpu,
                    ..Default::default()
                },
            )
            .unwrap();
            let st_ah = m_ah.gpu_memory_stats().unwrap();
            assert!(!st_ah.is_resident);
            assert!(
                st_ah.pinned_layer_count > 0 && st_ah.pinned_ram_layer_count > 0,
                "expected partial VRAM + PinnedRAM split for harrier 0.6B at {cap_mb} MiB (got vram={}, ram={})",
                st_ah.pinned_layer_count,
                st_ah.pinned_ram_layer_count
            );
            assert_eq!(st_ah.nvme_stream_layer_count, 0);
            let alloc_mib = st_ah.allocated_vram_bytes as f64 / (1024.0 * 1024.0);
            let mib = 1024.0 * 1024.0;
            let sibling_ctx_mib = match m_ah.active_backend() {
                "Vulkan" => {
                    geru_rt::gpu::cuda_backend::CudaContext::cached_driver_ctx_vram_bytes() as f64
                        / mib
                }
                "CUDA" => geru_rt::gpu::VulkanContext::cached_driver_ctx_vram_bytes() as f64 / mib,
                _ => 0.0,
            };
            assert!(
                st_ah.peak_vram_mib >= alloc_mib,
                "process peak_vram_mib ({:.2}) must be >= allocated_vram ({:.2}) on {}",
                st_ah.peak_vram_mib,
                alloc_mib,
                m_ah.active_backend()
            );
            assert!(
                (st_ah.peak_vram_mib - sibling_ctx_mib) <= cap_mb as f64,
                "process-total VRAM budget max_vram_mb={cap_mb} exceeded on {}: peak_vram_mib={:.2} (sibling_ctx={:.2}, alloc={:.2})",
                m_ah.active_backend(),
                st_ah.peak_vram_mib,
                sibling_ctx_mib,
                alloc_mib
            );
            let (ah_e, _) = m_ah.embed_tokens(&real_toks, true).unwrap();
            let (ah_batch, _) = m_ah.embed_batch_budgeted(real_batch).unwrap();
            let st_ah_post = m_ah.gpu_memory_stats().unwrap();
            assert!(
                (st_ah_post.peak_vram_mib - sibling_ctx_mib) <= cap_mb as f64,
                "process-total VRAM budget max_vram_mb={cap_mb} exceeded post-embed on {}: peak_vram_mib={:.2} (sibling_ctx={:.2})",
                m_ah.active_backend(),
                st_ah_post.peak_vram_mib,
                sibling_ctx_mib
            );
            let d_ah = ref_e
                .fp32
                .iter()
                .zip(ah_e.fp32.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(
                d_ah,
                0.0,
                "harrier auto-hybrid vs all must be bit-identical (backend={}, d={})",
                m_ah.active_backend(),
                d_ah
            );
            for (idx, (rb, ab)) in ref_batch.iter().zip(ah_batch.iter()).enumerate() {
                let db = rb
                    .fp32
                    .iter()
                    .zip(ab.fp32.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert_eq!(
                    db,
                    0.0,
                    "harrier auto-hybrid batch[{idx}] vs all must be bit-identical (backend={}, d={})",
                    m_ah.active_backend(),
                    db
                );
            }
        }
    }
}

#[test]
fn test_gpu_hadamard_and_gamma_folding_cuda_and_vulkan() {
    use geru_rt::gpu::ptx_kernels::{generate_full_ptx, GEMM_GATE_UP_SWIGLU_TC_M64_CFG};
    use geru_rt::quant::{f16_to_f32, f32_to_bf16, f32_to_f16};
    use geru_rt::requant::{
        fwht_128_f64_in_place, gpu_tc_i8_group128_twin_payload_len_checked,
        requant_16bit_tensors_to_gpu_tc_i8_group128_twin_into,
    };
    use geru_rt::types::GgmlType;

    let fwht_row = |src: &[f32]| -> Vec<f32> {
        let mut out = src.to_vec();
        for ch in out.chunks_exact_mut(128) {
            let mut blk = [0.0f64; 128];
            for (i, &v) in ch.iter().enumerate() {
                blk[i] = f64::from(v);
            }
            fwht_128_f64_in_place(&mut blk);
            for (dst, &v) in ch.iter_mut().zip(blk.iter()) {
                *dst = v as f32;
            }
        }
        out
    };
    let cos_f32 = |a: &[f32], b: &[f32]| -> f32 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let dx = f64::from(x);
            let dy = f64::from(y);
            dot += dx * dy;
            na += dx * dx;
            nb += dy * dy;
        }
        if na > 0.0 && nb > 0.0 {
            (dot / (na.sqrt() * nb.sqrt())) as f32
        } else {
            1.0
        }
    };

    // 1. CUDA PTX direct FWHT + i8_g128 kernel verification
    if let Ok(api) = geru_rt::gpu::cuda_sys::CudaApi::load() {
        use geru_rt::gpu::cuda_sys::*;
        use std::ffi::c_void;
        use std::ptr;
        assert_eq!(unsafe { (api.cu_init)(0) }, CUDA_SUCCESS);
        let mut dev_count = 0i32;
        api.check(unsafe { (api.cu_device_get_count)(&mut dev_count) }, "cuDeviceGetCount")
            .unwrap();
        if dev_count > 0 {
            let mut dev = 0i32;
            api.check(unsafe { (api.cu_device_get)(&mut dev, 0) }, "cuDeviceGet").unwrap();
            let cc_maj = api.device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).unwrap();
            let cc_min = api.device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).unwrap();
            let mut ctx: CUcontext = ptr::null_mut();
            api.check(unsafe { (api.cu_ctx_create)(&mut ctx, CU_CTX_SCHED_AUTO, dev) }, "cuCtxCreate")
                .unwrap();
            struct CudaGuard<'a> {
                api: &'a CudaApi,
                ctx: CUcontext,
                module: CUmodule,
                allocs: Vec<u64>,
            }
            impl<'a> Drop for CudaGuard<'a> {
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
            let mut cg = CudaGuard { api: &api, ctx, module: ptr::null_mut(), allocs: Vec::new() };
            let arch_prof = geru_rt::gpu::ptx_kernels::CudaArchProfile::for_cc(cc_maj, cc_min);
            let ptx = generate_full_ptx(&arch_prof);
            let (module, _, err_log) = api.load_ptx_module(&ptx).expect("FWHT-128 PTX JIT");
            cg.module = module;
            assert!(err_log.is_empty(), "PTX JIT warnings/errors: {}", err_log);

            let get_fn = |name: &str| -> CUfunction {
                let c = std::ffi::CString::new(name).unwrap();
                let mut f: CUfunction = ptr::null_mut();
                api.check(unsafe { (api.cu_module_get_function)(&mut f, module, c.as_ptr()) }, name)
                    .unwrap();
                let spill = api.func_attribute(f, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES).unwrap();
                assert_eq!(spill, 0, "FWHT-128 kernel {} spilled {} B", name, spill);
                f
            };
            let alloc_up = |g: &mut CudaGuard, bytes: &[u8]| -> u64 {
                let mut d = 0u64;
                api.check(unsafe { (api.cu_mem_alloc)(&mut d, bytes.len().max(256)) }, "alloc").unwrap();
                g.allocs.push(d);
                api.check(unsafe { (api.cu_memcpy_htod_async)(d, bytes.as_ptr() as *const c_void, bytes.len(), ptr::null_mut()) }, "h2d").unwrap();
                d
            };
            let alloc_z = |g: &mut CudaGuard, len: usize| -> u64 {
                let mut d = 0u64;
                api.check(unsafe { (api.cu_mem_alloc)(&mut d, len.max(256)) }, "allocz").unwrap();
                g.allocs.push(d);
                api.check(unsafe { (api.cu_memset_d32_async)(d, 0, len.div_ceil(4), ptr::null_mut()) }, "zero").unwrap();
                d
            };
            let dl = |d: u64, len: usize| -> Vec<u8> {
                let mut out = vec![0u8; len];
                api.check(unsafe { (api.cu_memcpy_dtoh_async)(out.as_mut_ptr() as *mut c_void, d, len, ptr::null_mut()) }, "d2h").unwrap();
                api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "sync").unwrap();
                out
            };

            // 1a. rmsnorm_quant_i8: fwht_128(4096) | skip_gamma(8192) across g128, g32, and per_row!
            let fn_rn = get_fn("rmsnorm_quant_i8");
            let m_rn = 5usize;
            let k_rn = 256usize;
            let x_in: Vec<f32> = (0..m_rn * k_rn)
                .map(|i| {
                    let base = (((i * 37) % 97) as f32 - 48.0) * 0.025;
                    if i % 128 == 11 { base + 9.0 } else { base }
                })
                .collect();
            let d_xf32 = alloc_up(&mut cg, &x_in.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
            let mut rn_normed_exp = Vec::with_capacity(m_rn * k_rn);
            let mut rn_exp = Vec::with_capacity(m_rn * k_rn);
            for r in 0..m_rn {
                let sl = &x_in[r * k_rn..(r + 1) * k_rn];
                let sq: f32 = sl.iter().map(|v| v * v).sum::<f32>() / (k_rn as f32);
                let inv = 1.0 / (sq + 1e-6).sqrt();
                let normed: Vec<f32> = sl.iter().map(|&v| v * inv).collect();
                rn_normed_exp.extend_from_slice(&normed);
                rn_exp.extend(fwht_row(&normed));
            }
            for &(mode_flag, gs) in &[(0u32, 128usize), (2048u32, 32usize), (512u32, 256usize)] {
                let d_of32 = alloc_z(&mut cg, m_rn * k_rn * 4);
                let q_bytes = (m_rn * k_rn).div_ceil(256) * 256;
                let n_grps = k_rn / gs;
                let d_oi8 = alloc_z(&mut cg, q_bytes + m_rn * n_grps * 4);
                let mut p = (
                    d_xf32, 0u64, 0u64, d_of32, d_oi8, m_rn as u32, k_rn as u32, 1e-6f32,
                    4u32 | 256u32 | 4096u32 | 8192u32 | mode_flag, 0u64,
                );
                let mut prm: [*mut c_void; 10] = [
                    &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void,
                    &mut p.2 as *mut _ as *mut c_void, &mut p.3 as *mut _ as *mut c_void,
                    &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
                    &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
                    &mut p.8 as *mut _ as *mut c_void, &mut p.9 as *mut _ as *mut c_void,
                ];
                api.check(unsafe { (api.cu_launch_kernel)(fn_rn, m_rn as u32, 1, 1, 256, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "rn_hadamard").unwrap();
                let got_f32: Vec<f32> = dl(d_of32, m_rn * k_rn * 4)
                    .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                let f32_err = rn_normed_exp.iter().zip(&got_f32).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(f32_err < 1e-4, "CUDA rmsnorm FWHT-128 gs={} unrotated out_f32 f32_err={}", gs, f32_err);
                let raw = dl(d_oi8, q_bytes + m_rn * n_grps * 4);
                for r in 0..m_rn {
                    for g in 0..n_grps {
                        let soff = q_bytes + (r * n_grps + g) * 4;
                        let sc = f32::from_le_bytes(raw[soff..soff + 4].try_into().unwrap());
                        for c in 0..gs {
                            let idx = r * k_rn + g * gs + c;
                            let deq = (raw[idx] as i8 as f32) * sc;
                            assert!((deq - rn_exp[idx]).abs() <= sc * 0.6 + 1e-4, "rn FWHT-128 gs={} idx={} deq={} exp={}", gs, idx, deq, rn_exp[idx]);
                        }
                    }
                }
            }
            eprintln!("  CUDA rmsnorm_quant_i8 FWHT-128 (g128, g32, per_row, skip_gamma): OK");

            // 1b. splitk_reduce_rmsnorm_i8 with fwht_128 | skip_gamma (gamma_ptr=0)
            let fn_skr_rn = get_fn("splitk_reduce_rmsnorm_i8");
            let sk = 2usize;
            let part0: Vec<f32> = x_in.iter().map(|v| v * 0.6).collect();
            let part1: Vec<f32> = x_in.iter().map(|v| v * 0.4).collect();
            let mut both_parts = part0;
            both_parts.extend_from_slice(&part1);
            let d_part = alloc_up(&mut cg, &both_parts.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
            let d_dummy_x = alloc_z(&mut cg, m_rn * k_rn * 4);
            let d_of32 = alloc_z(&mut cg, m_rn * k_rn * 4);
            let q_bytes = (m_rn * k_rn).div_ceil(256) * 256;
            let d_oi8 = alloc_z(&mut cg, q_bytes + m_rn * 2 * 4);
            {
                let mut p = (d_part, 0u64, d_dummy_x, 0u64, d_of32, d_oi8, m_rn as u32, k_rn as u32, sk as u32, 1e-6f32, 4u32 | 256u32 | 4096u32 | 8192u32);
                let mut prm: [*mut c_void; 11] = [
                    &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void,
                    &mut p.2 as *mut _ as *mut c_void, &mut p.3 as *mut _ as *mut c_void,
                    &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
                    &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
                    &mut p.8 as *mut _ as *mut c_void, &mut p.9 as *mut _ as *mut c_void,
                    &mut p.10 as *mut _ as *mut c_void,
                ];
                api.check(unsafe { (api.cu_launch_kernel)(fn_skr_rn, m_rn as u32, 1, 1, 256, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "skr_rn_hadamard").unwrap();
            }
            let got_sk_rn: Vec<f32> = dl(d_of32, m_rn * k_rn * 4)
                .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let err_skr_rn = rn_normed_exp.iter().zip(&got_sk_rn).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err_skr_rn < 1e-4, "CUDA splitk_reduce_rmsnorm FWHT-128 unrotated out_f32 err={}", err_skr_rn);
            let raw_skr = dl(d_oi8, q_bytes + m_rn * 2 * 4);
            for r in 0..m_rn {
                for g in 0..2 {
                    let soff = q_bytes + (r * 2 + g) * 4;
                    let sc = f32::from_le_bytes(raw_skr[soff..soff + 4].try_into().unwrap());
                    for c in 0..128 {
                        let idx = r * k_rn + g * 128 + c;
                        let deq = (raw_skr[idx] as i8 as f32) * sc;
                        assert!((deq - rn_exp[idx]).abs() <= sc * 0.6 + 1e-4, "skr FWHT-128 idx={} deq={} exp={}", idx, deq, rn_exp[idx]);
                    }
                }
            }
            eprintln!("  CUDA splitk_reduce_rmsnorm_i8 FWHT-128: max_err={:.3e}", err_skr_rn);

            // 1c. gemm_gate_up_swiglu_i8_tc_m32n64 + gemv_gate_up_swiglu_i8_dp4a + splitk_reduce_swiglu_i8 with fwht_128
            let k_gu = 128usize;
            let n_gu = 256usize;
            let wg_vals: Vec<f32> = (0..n_gu * k_gu).map(|i| (((i * 23) % 79) as f32 - 39.0) * 0.015).collect();
            let wu_vals: Vec<f32> = (0..n_gu * k_gu).map(|i| (((i * 31) % 83) as f32 - 41.0) * 0.015).collect();
            let bf_g: Vec<u8> = wg_vals.iter().flat_map(|v| f32_to_bf16(*v).to_le_bytes()).collect();
            let bf_u: Vec<u8> = wu_vals.iter().flat_map(|v| f32_to_bf16(*v).to_le_bytes()).collect();
            let mut twin_raw = vec![0u8; gpu_tc_i8_group128_twin_payload_len_checked(k_gu, n_gu).unwrap()];
            requant_16bit_tensors_to_gpu_tc_i8_group128_twin_into(&bf_g, GgmlType::BF16, &bf_u, GgmlType::BF16, k_gu, n_gu, 1, &mut twin_raw).unwrap();
            let mut deq_wg = vec![0.0f32; n_gu * k_gu];
            let mut deq_wu = vec![0.0f32; n_gu * k_gu];
            for nt in 0..(n_gu / 16) {
                let base = nt * 4160;
                for (part, dst) in [(0usize, &mut deq_wg), (1usize, &mut deq_wu)] {
                    let st = &twin_raw[base + part * 2080..base + (part + 1) * 2080];
                    for r in 0..16 {
                        let s = f16_to_f32(u16::from_le_bytes([st[r * 2], st[r * 2 + 1]]));
                        for sub in 0..4 {
                            let sl = &st[32 + sub * 512 + r * 32..32 + sub * 512 + r * 32 + 32];
                            for kk in 0..32 {
                                dst[(nt * 16 + r) * k_gu + sub * 32 + kk] = (sl[kk] as i8 as f32) * s;
                            }
                        }
                    }
                }
            }
            let d_twin = alloc_up(&mut cg, &twin_raw);

            let run_gu_case = |m_gu: usize, use_dp4a: bool, cg: &mut CudaGuard| {
                let mut x_q = vec![0i8; m_gu * k_gu];
                let mut x_sc = vec![0f32; m_gu];
                let mut x_raw = vec![0u8; (m_gu * k_gu).div_ceil(256) * 256 + m_gu * 4];
                let sc_off = (m_gu * k_gu).div_ceil(256) * 256;
                for r in 0..m_gu {
                    x_sc[r] = 0.02 + (r % 5) as f32 * 0.005;
                    x_raw[sc_off + r * 4..sc_off + r * 4 + 4].copy_from_slice(&x_sc[r].to_le_bytes());
                    for k in 0..k_gu {
                        let q = (((r * 19 + k * 7) % 91) as i32 - 45) as i8;
                        x_q[r * k_gu + k] = q;
                        x_raw[r * k_gu + k] = q as u8;
                    }
                }
                let mut cpu_exp = Vec::with_capacity(m_gu * n_gu);
                for r in 0..m_gu {
                    let mut row_sw = vec![0.0f32; n_gu];
                    for c in 0..n_gu {
                        let mut g_acc = 0.0f32;
                        let mut u_acc = 0.0f32;
                        for k in 0..k_gu {
                            let xv = (x_q[r * k_gu + k] as f32) * x_sc[r];
                            g_acc += xv * deq_wg[c * k_gu + k];
                            u_acc += xv * deq_wu[c * k_gu + k];
                        }
                        row_sw[c] = (g_acc / (1.0 + (-g_acc).exp())) * u_acc;
                    }
                    cpu_exp.extend(fwht_row(&row_sw));
                }
                let d_x = alloc_up(cg, &x_raw);
                let d_of32 = alloc_z(cg, m_gu * n_gu * 4);
                let oq_off = (m_gu * n_gu).div_ceil(256) * 256;
                let d_oi8 = alloc_z(cg, oq_off + m_gu * (n_gu / 128) * 4);
                let mut p = (d_twin, 0u64, d_x, d_of32, d_oi8, m_gu as u32, n_gu as u32, k_gu as u32, 4u32 | 8u32 | 128u32 | 4096u32);
                let mut prm: [*mut c_void; 9] = [
                    &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void,
                    &mut p.2 as *mut _ as *mut c_void, &mut p.3 as *mut _ as *mut c_void,
                    &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
                    &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
                    &mut p.8 as *mut _ as *mut c_void,
                ];
                if use_dp4a {
                    let f = get_fn("gemv_gate_up_swiglu_i8_dp4a");
                    api.check(unsafe { (api.cu_launch_kernel)(f, (n_gu / 128) as u32, 1, 1, 256, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "dp4a_hadamard").unwrap();
                } else {
                    let f = get_fn("gemm_gate_up_swiglu_i8_tc_m64");
                    let gx = (n_gu as u32).div_ceil(GEMM_GATE_UP_SWIGLU_TC_M64_CFG.bn);
                    let gy = (m_gu as u32).div_ceil(GEMM_GATE_UP_SWIGLU_TC_M64_CFG.bm);
                    let dyn_smem = geru_rt::gpu::ptx_kernels::gemm_tc_dyn_smem_bytes_for_profile(
                        &GEMM_GATE_UP_SWIGLU_TC_M64_CFG,
                        &arch_prof,
                        true,
                    );
                    configure_cuda_dyn_smem(&api, f, dyn_smem);
                    api.check(unsafe { (api.cu_launch_kernel)(f, gx, gy, 1, GEMM_GATE_UP_SWIGLU_TC_M64_CFG.threads(), 1, 1, dyn_smem, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "tc_gu_hadamard").unwrap();
                }
                let got_f32: Vec<f32> = dl(d_of32, m_gu * n_gu * 4)
                    .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                let max_err = cpu_exp.iter().zip(&got_f32).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_err < 2e-3, "CUDA swiglu FWHT-128 dp4a={} f32 max_err={}", use_dp4a, max_err);
                let got_i8 = dl(d_oi8, oq_off + m_gu * (n_gu / 128) * 4);
                for r in 0..m_gu {
                    for g in 0..(n_gu / 128) {
                        let soff = oq_off + (r * (n_gu / 128) + g) * 4;
                        let sc = f32::from_le_bytes(got_i8[soff..soff + 4].try_into().unwrap());
                        for c in 0..128 {
                            let idx = r * n_gu + g * 128 + c;
                            let deq = (got_i8[idx] as i8 as f32) * sc;
                            assert!((deq - cpu_exp[idx]).abs() <= sc * 0.6 + 2e-3);
                        }
                    }
                }
            };
            run_gu_case(3, true, &mut cg);
            run_gu_case(21, false, &mut cg);
            eprintln!("  CUDA SwiGLU DP4A + TC_M64 (fwht_128 + g128): OK");

            // 1d. splitk_reduce_swiglu_i8 with fwht_128
            let fn_skr_gu = get_fn("splitk_reduce_swiglu_i8");
            let pg: Vec<f32> = (0..sk * m_rn * n_gu).map(|i| (((i * 17) % 61) as f32 - 30.0) * 0.04).collect();
            let pu: Vec<f32> = (0..sk * m_rn * n_gu).map(|i| (((i * 29) % 53) as f32 - 26.0) * 0.04).collect();
            let d_pg = alloc_up(&mut cg, &pg.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
            let d_pu = alloc_up(&mut cg, &pu.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
            let d_of32 = alloc_z(&mut cg, m_rn * n_gu * 4);
            let oq_off = (m_rn * n_gu).div_ceil(256) * 256;
            let d_oi8 = alloc_z( &mut cg, oq_off + m_rn * (n_gu / 128) * 4);
            let mut skr_exp = Vec::with_capacity(m_rn * n_gu);
            for r in 0..m_rn {
                let mut row_sw = vec![0.0f32; n_gu];
                for c in 0..n_gu {
                    let g_s: f32 = (0..sk).map(|s| pg[s * (m_rn * n_gu) + r * n_gu + c]).sum();
                    let u_s: f32 = (0..sk).map(|s| pu[s * (m_rn * n_gu) + r * n_gu + c]).sum();
                    row_sw[c] = (g_s / (1.0 + (-g_s).exp())) * u_s;
                }
                skr_exp.extend(fwht_row(&row_sw));
            }
            {
                let mut p = (d_pg, d_pu, d_of32, d_oi8, m_rn as u32, n_gu as u32, sk as u32, 4u32 | 8u32 | 4096u32);
                let mut prm: [*mut c_void; 8] = [
                    &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void,
                    &mut p.2 as *mut _ as *mut c_void, &mut p.3 as *mut _ as *mut c_void,
                    &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
                    &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
                ];
                api.check(unsafe { (api.cu_launch_kernel)(fn_skr_gu, (n_gu as u32).div_ceil(1024), m_rn as u32, 1, 256, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "skr_gu_hadamard").unwrap();
            }
            let got_skr_gu: Vec<f32> = dl(d_of32, m_rn * n_gu * 4)
                .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let err_skr_gu = skr_exp.iter().zip(&got_skr_gu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err_skr_gu < 1e-3, "CUDA splitk_reduce_swiglu FWHT-128 err={}", err_skr_gu);
            eprintln!("  CUDA splitk_reduce_swiglu_i8 FWHT-128: max_err={:.3e}", err_skr_gu);

            // 1e. flash_attn_gqa (M=3) + flash_attn_gqa_tc_d128 (M=17) with fwht_128 (flag bit 7 = 128) + write_i8_g128 (flag 64)
            let hq = 4usize;
            let hkv = 2usize;
            let hd = 128usize;
            let scale = 1.0f32 / (hd as f32).sqrt();
            for &(m_fa, use_tc) in &[(3usize, false), (17usize, true)] {
                let q_f: Vec<f32> = (0..m_fa * hq * hd).map(|i| (((i * 19) % 53) as f32 - 26.0) * 0.04).collect();
                let k_h: Vec<u16> = (0..hkv * m_fa * hd).map(|i| f32_to_f16((((i * 23) % 47) as f32 - 23.0) * 0.04)).collect();
                let v_h: Vec<u16> = (0..hkv * m_fa * hd).map(|i| f32_to_f16((((i * 29) % 61) as f32 - 30.0) * 0.04)).collect();
                let mut cpu_fa = vec![0.0f32; m_fa * hq * hd];
                for t in 0..m_fa {
                    for h in 0..hq {
                        let kvh = h / (hq / hkv);
                        let mut scores = vec![0.0f32; t + 1];
                        let mut mx = f32::NEG_INFINITY;
                        for j in 0..=t {
                            let mut s = 0.0f32;
                            for d in 0..hd {
                                s += q_f[(t * hq + h) * hd + d] * f16_to_f32(k_h[(kvh * m_fa + j) * hd + d]);
                            }
                            s *= scale;
                            scores[j] = s;
                            mx = mx.max(s);
                        }
                        let mut lsum = 0.0f32;
                        for s in &mut scores {
                            *s = (*s - mx).exp();
                            lsum += *s;
                        }
                        let mut head_out = vec![0.0f32; hd];
                        for j in 0..=t {
                            let w = scores[j] / lsum;
                            for d in 0..hd {
                                head_out[d] += w * f16_to_f32(v_h[(kvh * m_fa + j) * hd + d]);
                            }
                        }
                        let rot = fwht_row(&head_out);
                        cpu_fa[(t * hq + h) * hd..(t * hq + h + 1) * hd].copy_from_slice(&rot);
                    }
                }
                let d_q = alloc_up(&mut cg, &q_f.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
                let d_k = alloc_up(&mut cg, &k_h.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
                let d_v = alloc_up(&mut cg, &v_h.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
                let q_b = (m_fa * hq * hd).div_ceil(256) * 256;
                let d_o = alloc_z(&mut cg, q_b + m_fa * hq * 4);
                let fa_flags = 4u32 | 32u32 | 64u32 | 128u32; // gqa2 | kv_f16 | i8_g128 | fwht_128
                if use_tc {
                    let mut pfa = (d_q, d_k, d_v, d_o, 0u64, 0u64, 0u64, m_fa as u32, m_fa as u32, m_fa as u32, hq as u32, hkv as u32, hd as u32, 0u32, 0u32, scale, fa_flags);
                    let mut prm: [*mut c_void; 17] = [
                        &mut pfa.0 as *mut _ as *mut c_void, &mut pfa.1 as *mut _ as *mut c_void,
                        &mut pfa.2 as *mut _ as *mut c_void, &mut pfa.3 as *mut _ as *mut c_void,
                        &mut pfa.4 as *mut _ as *mut c_void, &mut pfa.5 as *mut _ as *mut c_void,
                        &mut pfa.6 as *mut _ as *mut c_void, &mut pfa.7 as *mut _ as *mut c_void,
                        &mut pfa.8 as *mut _ as *mut c_void, &mut pfa.9 as *mut _ as *mut c_void,
                        &mut pfa.10 as *mut _ as *mut c_void, &mut pfa.11 as *mut _ as *mut c_void,
                        &mut pfa.12 as *mut _ as *mut c_void, &mut pfa.13 as *mut _ as *mut c_void,
                        &mut pfa.14 as *mut _ as *mut c_void, &mut pfa.15 as *mut _ as *mut c_void,
                        &mut pfa.16 as *mut _ as *mut c_void,
                    ];
                    let fn_fa = get_fn("flash_attn_gqa_tc_d128");
                    let gy = (m_fa as u32).div_ceil(32);
                    let fa_smem = geru_rt::gpu::ptx_kernels::flash_attn_tc_dyn_smem_bytes_for_profile(128, &arch_prof);
                    api.check(unsafe { (api.cu_launch_kernel)(fn_fa, hkv as u32, gy, 1, 128, 1, 1, fa_smem, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "fa_hadamard").unwrap();
                } else {
                    let mut pfa = (d_q, d_k, d_v, d_o, 0u64, 0u64, 0u64, 0u64, m_fa as u32, m_fa as u32, m_fa as u32, hq as u32, hkv as u32, hd as u32, 0u32, 0u32, scale, fa_flags);
                    let mut prm: [*mut c_void; 18] = [
                        &mut pfa.0 as *mut _ as *mut c_void, &mut pfa.1 as *mut _ as *mut c_void,
                        &mut pfa.2 as *mut _ as *mut c_void, &mut pfa.3 as *mut _ as *mut c_void,
                        &mut pfa.4 as *mut _ as *mut c_void, &mut pfa.5 as *mut _ as *mut c_void,
                        &mut pfa.6 as *mut _ as *mut c_void, &mut pfa.7 as *mut _ as *mut c_void,
                        &mut pfa.8 as *mut _ as *mut c_void, &mut pfa.9 as *mut _ as *mut c_void,
                        &mut pfa.10 as *mut _ as *mut c_void, &mut pfa.11 as *mut _ as *mut c_void,
                        &mut pfa.12 as *mut _ as *mut c_void, &mut pfa.13 as *mut _ as *mut c_void,
                        &mut pfa.14 as *mut _ as *mut c_void, &mut pfa.15 as *mut _ as *mut c_void,
                        &mut pfa.16 as *mut _ as *mut c_void, &mut pfa.17 as *mut _ as *mut c_void,
                    ];
                    let fn_fa = get_fn("flash_attn_gqa");
                    let gy = (m_fa as u32).div_ceil(2);
                    api.check(unsafe { (api.cu_launch_kernel)(fn_fa, hkv as u32, gy, 1, 128, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "fa_hadamard").unwrap();
                }
                let raw = dl(d_o, q_b + m_fa * hq * 4);
                let mut gpu_fa = vec![0.0f32; m_fa * hq * hd];
                for rh in 0..(m_fa * hq) {
                    let sc = f32::from_le_bytes(raw[q_b + rh * 4..q_b + rh * 4 + 4].try_into().unwrap());
                    for d in 0..hd {
                        gpu_fa[rh * hd + d] = (raw[rh * hd + d] as i8 as f32) * sc;
                    }
                }
                let cos = cos_f32(&cpu_fa, &gpu_fa);
                assert!(cos >= 0.999, "CUDA FA FWHT-128 tc={} cos={}", use_tc, cos);
            }
            eprintln!("  CUDA flash_attn_gqa & flash_attn_gqa_tc_d128 (fwht_128 + i8_g128): OK");
        }
    }

    // 2. Vulkan direct rmsnorm_quant_q8_1 kernel verification
    if let Ok(ctx) = VulkanContext::global() {
        use geru_rt::gpu::memory::GpuBuffer;
        use geru_rt::gpu::pipelines::RmsNormQuantPc;
        use geru_rt::gpu::vk_sys::*;
        let m_vk = 5usize;
        let k_vk = 256usize;
        let x_vk: Vec<f32> = (0..m_vk * k_vk).map(|i| (((i * 41) % 89) as f32 - 44.0) * 0.03).collect();
        let mut exp_vk = Vec::with_capacity(m_vk * k_vk);
        let mut normed_vk = Vec::with_capacity(m_vk * k_vk);
        for r in 0..m_vk {
            let sl = &x_vk[r * k_vk..(r + 1) * k_vk];
            let inv = 1.0 / (sl.iter().map(|v| v * v).sum::<f32>() / (k_vk as f32) + 1e-6).sqrt();
            let normed: Vec<f32> = sl.iter().map(|&v| v * inv).collect();
            normed_vk.extend(&normed);
            exp_vk.extend(fwht_row(&normed));
        }
        let alloc_vk = |bytes: &[u8]| -> GpuBuffer {
            let b = unsafe {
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
                .unwrap()
            };
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), b.mapped_ptr, bytes.len()); }
            b
        };
        let mut bx = alloc_vk(&x_vk.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let mut bof = alloc_vk(&vec![0u8; m_vk * k_vk * 4]);
        let q_bytes = (m_vk * k_vk).div_ceil(256) * 256;
        let mut boi = alloc_vk(&vec![0u8; q_bytes + m_vk * 2 * 4]);
        let mut cmd_pool: VkCommandPool = std::ptr::null_mut();
        let mut cmd: VkCommandBuffer = std::ptr::null_mut();
        let mut fence: VkFence = std::ptr::null_mut();
        unsafe {
            let pi = VkCommandPoolCreateInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                pNext: std::ptr::null(),
                flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                queueFamilyIndex: ctx.device_info.compute_qf,
            };
            vk_check((ctx.fns.create_command_pool)(ctx.device, &pi, std::ptr::null(), &mut cmd_pool), "pool").unwrap();
            let ai = VkCommandBufferAllocateInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                pNext: std::ptr::null(),
                commandPool: cmd_pool,
                level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                commandBufferCount: 1,
            };
            vk_check((ctx.fns.allocate_command_buffers)(ctx.device, &ai, &mut cmd), "cb").unwrap();
            let fi = VkFenceCreateInfo {
                sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                pNext: std::ptr::null(),
                flags: 0,
            };
            vk_check((ctx.fns.create_fence)(ctx.device, &fi, std::ptr::null(), &mut fence), "fence").unwrap();
            let bi = VkCommandBufferBeginInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                pNext: std::ptr::null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                pInheritanceInfo: std::ptr::null(),
            };
            vk_check((ctx.fns.begin_command_buffer)(cmd, &bi), "begin").unwrap();
            (ctx.fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx.pipelines.rmsnorm_quant_q8_1);
            let pc = RmsNormQuantPc {
                x_ptr: bx.device_address,
                res_ptr: 0,
                gamma_ptr: 0,
                out_f32_ptr: bof.device_address,
                out_q8_ptr: 0,
                out_f16_ptr: boi.device_address,
                m: m_vk as u32,
                k: k_vk as u32,
                eps: 1e-6,
                flags: 4u32 | 256u32 | 4096u32 | 8192u32,
            };
            (ctx.fns.cmd_push_constants)(
                cmd,
                ctx.pipelines.layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                std::mem::size_of::<RmsNormQuantPc>() as u32,
                (&pc as *const RmsNormQuantPc) as *const _,
            );
            (ctx.fns.cmd_dispatch)(cmd, m_vk as u32, 1, 1);
            vk_check((ctx.fns.end_command_buffer)(cmd), "end").unwrap();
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
            vk_check((ctx.fns.wait_for_fences)(ctx.device, 1, &fence, VK_TRUE, u64::MAX), "wait").unwrap();
        }
        let mut got_f32_b = vec![0u8; m_vk * k_vk * 4];
        let mut got_i8_b = vec![0u8; q_bytes + m_vk * 2 * 4];
        unsafe {
            std::ptr::copy_nonoverlapping(bof.mapped_ptr, got_f32_b.as_mut_ptr(), got_f32_b.len());
            std::ptr::copy_nonoverlapping(boi.mapped_ptr, got_i8_b.as_mut_ptr(), got_i8_b.len());
            (ctx.fns.destroy_fence)(ctx.device, fence, std::ptr::null());
            (ctx.fns.destroy_command_pool)(ctx.device, cmd_pool, std::ptr::null());
            bx.destroy(ctx.device, &ctx.fns);
            bof.destroy(ctx.device, &ctx.fns);
            boi.destroy(ctx.device, &ctx.fns);
        }
        let got_f32: Vec<f32> = got_f32_b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let vk_err = normed_vk.iter().zip(&got_f32).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(vk_err < 1e-4, "Vulkan rmsnorm FWHT-128 f32 err={}", vk_err);
        if ctx.device_info.subgroup_size == 32 {
            for r in 0..m_vk {
                for g in 0..2 {
                    let soff = q_bytes + (r * 2 + g) * 4;
                    let sc = f32::from_le_bytes(got_i8_b[soff..soff + 4].try_into().unwrap());
                    for c in 0..128 {
                        let idx = r * k_vk + g * 128 + c;
                        let deq = (got_i8_b[idx] as i8 as f32) * sc;
                        assert!((deq - exp_vk[idx]).abs() <= sc * 0.6 + 1e-4);
                    }
                }
            }
            eprintln!("  Vulkan rmsnorm_quant_q8_1 (fwht_128 + skip_gamma): max_err={:.3e}", vk_err);
        } else {
            eprintln!(
                "[SKIP] Vulkan rmsnorm_quant_q8_1 FWHT-128 i8 check requires subgroup_size == 32 (got {}); F32 RMSNorm verified max_err={:.3e}",
                ctx.device_info.subgroup_size, vk_err
            );
        }
    }
}

