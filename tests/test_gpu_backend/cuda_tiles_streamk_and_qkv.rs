// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Integration tests for m32n64/gu256 tiles, L1 collapse, SMEM carveout, vocab gather, Stream-K, and BAR1 output.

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
fn test_cuda_m32n64_and_gu256_kernels_parity_and_no_spill() {
    use geru_rt::gpu::cuda_sys::{
        CudaApi, CUDA_SUCCESS, CU_CTX_SCHED_AUTO, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,
        CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, CU_FUNC_ATTRIBUTE_NUM_REGS, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
    };
    use geru_rt::gpu::ptx_kernels::{
        generate_full_ptx, GEMM_GATE_UP_SWIGLU_TC_M32N64_CFG, GEMM_GATE_UP_SWIGLU_TC_M64_CFG,
        GEMM_I8_TC_M32N64_CFG, GEMM_I8_TC_M64_CFG, GEMM_QKV_I8_TC_M32N64_CFG,
    };
    use geru_rt::quant::f32_to_f16;
    use std::ffi::c_void;
    use std::ptr;

    let api = match CudaApi::load() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("Skipping CUDA TC kernel test (no nvcuda): {}", e);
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
    let max_threads_sm = api.device_attribute(dev, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR).unwrap();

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

    let get_fn = |name: &str, expected_thr: u32, min_cta_per_sm: i32| {
        let cname = std::ffi::CString::new(name).unwrap();
        let mut func: geru_rt::gpu::cuda_sys::CUfunction = ptr::null_mut();
        api.check(unsafe { (api.cu_module_get_function)(&mut func, module, cname.as_ptr()) }, name).unwrap();
        let regs = api.func_attribute(func, CU_FUNC_ATTRIBUTE_NUM_REGS).unwrap();
        let spill = api.func_attribute(func, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES).unwrap();
        let smem = api.func_attribute(func, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES).unwrap();
        let active = api.occupancy_max_active_blocks_per_sm(func, expected_thr, 0).unwrap();
        let occ = (active * expected_thr as i32) as f32 / (max_threads_sm.max(1) as f32) * 100.0;
        eprintln!(
            "  CUDA kernel {:30}: regs={:3}, spill={}B, smem={}B, active_ctas/SM={}, occ={:.1}%",
            name, regs, spill, smem, active, occ
        );
        assert_eq!(spill, 0, "{} spilled {}B", name, spill);
        assert!(active >= min_cta_per_sm, "{} active_ctas/SM {} < {}", name, active, min_cta_per_sm);
        func
    };
    let f_m32n64 = get_fn(GEMM_I8_TC_M32N64_CFG.name, GEMM_I8_TC_M32N64_CFG.threads(), 2);
    let f_qkv_m32n64 = get_fn(GEMM_QKV_I8_TC_M32N64_CFG.name, GEMM_QKV_I8_TC_M32N64_CFG.threads(), 2);
    let f_m64 = get_fn(GEMM_I8_TC_M64_CFG.name, GEMM_I8_TC_M64_CFG.threads(), 2);
    let f_gu_m32n64 = get_fn(GEMM_GATE_UP_SWIGLU_TC_M32N64_CFG.name, GEMM_GATE_UP_SWIGLU_TC_M32N64_CFG.threads(), 2);
    let f_gu_m64 = get_fn(GEMM_GATE_UP_SWIGLU_TC_M64_CFG.name, GEMM_GATE_UP_SWIGLU_TC_M64_CFG.threads(), 1);
    let _ = f_m64;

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
    let dl_bytes = |d: u64, len: usize| -> Vec<u8> {
        let mut b = vec![0u8; len];
        api.check(unsafe { (api.cu_memcpy_dtoh_async)(b.as_mut_ptr() as *mut c_void, d, len, ptr::null_mut()) }, "d2h").unwrap();
        api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "sync").unwrap();
        b
    };

    let m = 29usize;
    let k = 256usize;
    let x_q_bytes = m * k;
    let x_sc_off = x_q_bytes.div_ceil(256) * 256;
    let mut x_raw = vec![0u8; x_sc_off + m * (k / 128) * 4];
    let mut x_i8 = vec![0i8; m * k];
    let mut x_sc = vec![0f32; m * (k / 128)];
    for r in 0..m {
        for g128 in 0..(k / 128) {
            let sc = 0.015 + ((r * 7 + g128 * 3) % 19) as f32 * 0.002;
            x_sc[r * (k / 128) + g128] = sc;
            let o = x_sc_off + (r * (k / 128) + g128) * 4;
            x_raw[o..o + 4].copy_from_slice(&sc.to_le_bytes());
            for kk in 0..128 {
                let v = (((r * 13 + g128 * 5 + kk * 3) % 121) as i32 - 60) as i8;
                x_i8[r * k + g128 * 128 + kk] = v;
                x_raw[r * k + g128 * 128 + kk] = v as u8;
            }
        }
    }
    let d_x = alloc_up(&mut g, &x_raw);

    let make_row_w = |n: usize, k: usize, salt: usize| -> (Vec<u8>, Vec<i8>, Vec<f32>) {
        let tst = 64 + (k / 32) * 512;
        let mut raw = vec![0u8; (n / 16) * tst];
        let mut wq = vec![0i8; n * k];
        let mut wsc = vec![0f32; n];
        for r in 0..n {
            let sc = 0.01 + ((r * 11 + salt) % 23) as f32 * 0.0015;
            wsc[r] = sc;
            for c in 0..k {
                wq[r * k + c] = (((r * 17 + c * 7 + salt) % 115) as i32 - 57) as i8;
            }
        }
        for nt in 0..(n / 16) {
            let b0 = nt * tst;
            for r16 in 0..16 {
                raw[b0 + r16 * 4..b0 + r16 * 4 + 4].copy_from_slice(&wsc[nt * 16 + r16].to_le_bytes());
            }
            for blk in 0..(k / 32) {
                for r16 in 0..16 {
                    for kk in 0..32 {
                        raw[b0 + 64 + blk * 512 + r16 * 32 + kk] = wq[(nt * 16 + r16) * k + blk * 32 + kk] as u8;
                    }
                }
            }
        }
        (raw, wq, wsc)
    };
    let make_g128_w = |n: usize, k: usize, salt: usize| -> (Vec<u8>, Vec<i8>, Vec<f32>) {
        let kg = k / 128;
        let mut raw = vec![0u8; (n / 16) * kg * 2080];
        let mut wq = vec![0i8; n * k];
        let mut wsc = vec![0f32; n * kg];
        for r in 0..n {
            for g_idx in 0..kg {
                let raw_sc = 0.012 + ((r * 5 + g_idx * 13 + salt) % 17) as f32 * 0.002;
                let sc_h = f32_to_f16(raw_sc);
                let sc = geru_rt::quant::f16_to_f32(sc_h);
                wsc[r * kg + g_idx] = sc;
                for kk in 0..128 {
                    wq[r * k + g_idx * 128 + kk] = (((r * 19 + g_idx * 29 + kk * 5 + salt) % 109) as i32 - 54) as i8;
                }
            }
        }
        for nt in 0..(n / 16) {
            for g_idx in 0..kg {
                let b0 = (nt * kg + g_idx) * 2080;
                for r16 in 0..16 {
                    let h = f32_to_f16(wsc[(nt * 16 + r16) * kg + g_idx]);
                    raw[b0 + r16 * 2..b0 + r16 * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
                for blk in 0..4 {
                    for r16 in 0..16 {
                        for kk in 0..32 {
                            raw[b0 + 32 + blk * 512 + r16 * 32 + kk] =
                                wq[(nt * 16 + r16) * k + g_idx * 128 + blk * 32 + kk] as u8;
                        }
                    }
                }
            }
        }
        (raw, wq, wsc)
    };

    // 1. gemm_i8_tc_m32n64: GpuTcI8Row (fast !p_g128 path) + bias + add_residual AND GpuTcI8Group128 path
    let n_dense = 128usize;
    let (w_row_raw, w_row_i8, w_row_sc) = make_row_w(n_dense, k, 11);
    let bias: Vec<f32> = (0..n_dense).map(|i| ((i % 19) as f32 - 9.0) * 0.03).collect();
    let res0: Vec<f32> = (0..m * n_dense).map(|i| ((i % 23) as f32 - 11.0) * 0.04).collect();
    let d_w_row = alloc_up(&mut g, &w_row_raw);
    let d_bias = alloc_up(&mut g, &bias.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let d_out_row = alloc_up(&mut g, &res0.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    {
        // flags = add_res(2) | act_g128(64) = 66
        let mut p = (d_w_row, d_x, d_bias, d_out_row, m as u32, n_dense as u32, k as u32, 66u32);
        let mut prm: [*mut c_void; 8] = [
            &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
            &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
        ];
        api.check(unsafe {
            (api.cu_launch_kernel)(
                f_m32n64,
                (n_dense as u32).div_ceil(GEMM_I8_TC_M32N64_CFG.bn),
                (m as u32).div_ceil(GEMM_I8_TC_M32N64_CFG.bm),
                1,
                GEMM_I8_TC_M32N64_CFG.threads(),
                1,
                1,
                0,
                ptr::null_mut(),
                prm.as_mut_ptr(),
                ptr::null_mut(),
            )
        }, "l_m32n64_row").unwrap();
    }
    let got_row = dl_f32(d_out_row, m * n_dense);
    let mut err_row = 0f32;
    for r in 0..m {
        for c in 0..n_dense {
            let mut acc = 0f32;
            for g_idx in 0..(k / 128) {
                let mut dot = 0i32;
                for kk in 0..128 {
                    dot += (x_i8[r * k + g_idx * 128 + kk] as i32) * (w_row_i8[c * k + g_idx * 128 + kk] as i32);
                }
                acc += (dot as f32) * x_sc[r * (k / 128) + g_idx];
            }
            let expected = res0[r * n_dense + c] + acc * w_row_sc[c] + bias[c];
            err_row = err_row.max((got_row[r * n_dense + c] - expected).abs());
        }
    }
    assert!(err_row < 1e-4, "gemm_i8_tc_m32n64 GpuTcI8Row err={}", err_row);

    let (w_g128_raw, w_g128_i8, w_g128_sc) = make_g128_w(n_dense, k, 23);
    let d_w_g128 = alloc_up(&mut g, &w_g128_raw);
    let d_out_g128 = alloc_zero(&mut g, m * n_dense * 4);
    {
        // flags = p_g128(16) | act_g128(64) = 80
        let mut p = (d_w_g128, d_x, 0u64, d_out_g128, m as u32, n_dense as u32, k as u32, 80u32);
        let mut prm: [*mut c_void; 8] = [
            &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
            &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
        ];
        api.check(unsafe {
            (api.cu_launch_kernel)(
                f_m32n64,
                (n_dense as u32).div_ceil(GEMM_I8_TC_M32N64_CFG.bn),
                (m as u32).div_ceil(GEMM_I8_TC_M32N64_CFG.bm),
                1,
                GEMM_I8_TC_M32N64_CFG.threads(),
                1,
                1,
                0,
                ptr::null_mut(),
                prm.as_mut_ptr(),
                ptr::null_mut(),
            )
        }, "l_m32n64_g128").unwrap();
    }
    let got_g128 = dl_f32(d_out_g128, m * n_dense);
    let mut err_g128 = 0f32;
    for r in 0..m {
        for c in 0..n_dense {
            let mut expected = 0f32;
            for g_idx in 0..(k / 128) {
                let mut dot = 0i32;
                for kk in 0..128 {
                    dot += (x_i8[r * k + g_idx * 128 + kk] as i32) * (w_g128_i8[c * k + g_idx * 128 + kk] as i32);
                }
                expected += (dot as f32) * x_sc[r * (k / 128) + g_idx] * w_g128_sc[c * (k / 128) + g_idx];
            }
            err_g128 = err_g128.max((got_g128[r * n_dense + c] - expected).abs());
        }
    }
    assert!(err_g128 < 1e-4, "gemm_i8_tc_m32n64 GpuTcI8Group128 err={}", err_g128);

    // 2. gemm_qkv_i8_tc_m32n64: Nq=128, Nk=64, Nv=64, K=256, act_g128
    let (nq, nk, nv) = (128usize, 64usize, 64usize);
    let (wq_raw, wq_i8, wq_sc) = make_row_w(nq, k, 31);
    let (wk_raw, wk_i8, wk_sc) = make_row_w(nk, k, 37);
    let (wv_raw, wv_i8, wv_sc) = make_row_w(nv, k, 41);
    let d_wq = alloc_up(&mut g, &wq_raw);
    let d_wk = alloc_up(&mut g, &wk_raw);
    let d_wv = alloc_up(&mut g, &wv_raw);
    let d_oq = alloc_zero(&mut g, m * nq * 4);
    let d_ok = alloc_zero(&mut g, m * nk * 4);
    let d_ov = alloc_zero(&mut g, m * nv * 4);
    let qkv_gx = (nq as u32).div_ceil(GEMM_QKV_I8_TC_M32N64_CFG.bn)
        + (nk as u32).div_ceil(GEMM_QKV_I8_TC_M32N64_CFG.bn)
        + (nv as u32).div_ceil(GEMM_QKV_I8_TC_M32N64_CFG.bn);
    {
        let mut p = (d_wq, d_wk, d_wv, d_x, 0u64, 0u64, 0u64, d_oq, d_ok, d_ov, m as u32, nq as u32, nk as u32, nv as u32, k as u32, 2u32);
        let mut prm: [*mut c_void; 16] = [
            &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
            &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void, &mut p.8 as *mut _ as *mut c_void,
            &mut p.9 as *mut _ as *mut c_void, &mut p.10 as *mut _ as *mut c_void, &mut p.11 as *mut _ as *mut c_void,
            &mut p.12 as *mut _ as *mut c_void, &mut p.13 as *mut _ as *mut c_void, &mut p.14 as *mut _ as *mut c_void,
            &mut p.15 as *mut _ as *mut c_void,
        ];
        api.check(unsafe {
            (api.cu_launch_kernel)(
                f_qkv_m32n64,
                qkv_gx,
                (m as u32).div_ceil(GEMM_QKV_I8_TC_M32N64_CFG.bm),
                1,
                GEMM_QKV_I8_TC_M32N64_CFG.threads(),
                1,
                1,
                0,
                ptr::null_mut(),
                prm.as_mut_ptr(),
                ptr::null_mut(),
            )
        }, "l_qkv_m32n64").unwrap();
    }
    let got_q = dl_f32(d_oq, m * nq);
    let got_k = dl_f32(d_ok, m * nk);
    let got_v = dl_f32(d_ov, m * nv);
    let mut err_qkv = 0f32;
    for &(got, wi8, wsc, n_part) in &[(&got_q, &wq_i8, &wq_sc, nq), (&got_k, &wk_i8, &wk_sc, nk), (&got_v, &wv_i8, &wv_sc, nv)] {
        for r in 0..m {
            for c in 0..n_part {
                let mut acc = 0f32;
                for g_idx in 0..(k / 128) {
                    let mut dot = 0i32;
                    for kk in 0..128 {
                        dot += (x_i8[r * k + g_idx * 128 + kk] as i32) * (wi8[c * k + g_idx * 128 + kk] as i32);
                    }
                    acc += (dot as f32) * x_sc[r * (k / 128) + g_idx];
                }
                err_qkv = err_qkv.max((got[r * n_part + c] - acc * wsc[c]).abs());
            }
        }
    }
    assert!(err_qkv < 1e-4, "gemm_qkv_i8_tc_m32n64 err={}", err_qkv);

    // 3a. gemm_gate_up_swiglu_i8_tc_m32n64 (bn=64, 256 threads, >= 2 CTAs/SM): non-FWHT wf32 parity
    // 3b. gemm_gate_up_swiglu_i8_tc_m64 (bn=128, 256 threads, >= 2 CTAs/SM): fwht_128 + out_g128 parity
    let n_ffn = 256usize;
    let (wg_raw, wg_i8, wg_sc) = make_g128_w(n_ffn, k, 53);
    let (wu_raw, wu_i8, wu_sc) = make_g128_w(n_ffn, k, 61);
    let d_wg = alloc_up(&mut g, &wg_raw);
    let d_wu = alloc_up(&mut g, &wu_raw);
    let d_gu_m32n64_f32 = alloc_zero(&mut g, m * n_ffn * 4);
    {
        // m32n64 (bn=64) uses separate gelu_quant_i8 for fwht/i8, so launch with flags = wf32(8) | g128(64) | act_g128(512) = 584
        let mut p = (d_wg, d_wu, d_x, d_gu_m32n64_f32, 0u64, m as u32, n_ffn as u32, k as u32, 584u32);
        let mut prm: [*mut c_void; 9] = [
            &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
            &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void, &mut p.8 as *mut _ as *mut c_void,
        ];
        api.check(unsafe {
            (api.cu_launch_kernel)(
                f_gu_m32n64,
                (n_ffn as u32).div_ceil(GEMM_GATE_UP_SWIGLU_TC_M32N64_CFG.bn),
                (m as u32).div_ceil(GEMM_GATE_UP_SWIGLU_TC_M32N64_CFG.bm),
                1,
                GEMM_GATE_UP_SWIGLU_TC_M32N64_CFG.threads(),
                1,
                1,
                0,
                ptr::null_mut(),
                prm.as_mut_ptr(),
                ptr::null_mut(),
            )
        }, "l_gu_m32n64_f32").unwrap();
    }
    let got_gu_m32n64_f32 = dl_f32(d_gu_m32n64_f32, m * n_ffn);

    let d_gu_f32 = alloc_zero(&mut g, m * n_ffn * 4);
    let out_q_bytes = (m * n_ffn).div_ceil(256) * 256;
    let d_gu_q8 = alloc_zero(&mut g, out_q_bytes + m * (n_ffn / 128) * 4);
    {
        // flags = wi8(4) | wf32(8) | g128(64) | act_g128(512) | fwht_128(4096) = 4684
        let mut p = (d_wg, d_wu, d_x, d_gu_f32, d_gu_q8, m as u32, n_ffn as u32, k as u32, 4684u32);
        let mut prm: [*mut c_void; 9] = [
            &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
            &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void, &mut p.8 as *mut _ as *mut c_void,
        ];
        let smem_gu_m64 = geru_rt::gpu::ptx_kernels::gemm_tc_dyn_smem_bytes_for_profile(
            &GEMM_GATE_UP_SWIGLU_TC_M64_CFG,
            &arch_prof,
            true,
        );
        configure_cuda_dyn_smem(&api, f_gu_m64, smem_gu_m64);
        api.check(unsafe {
            (api.cu_launch_kernel)(
                f_gu_m64,
                (n_ffn as u32).div_ceil(GEMM_GATE_UP_SWIGLU_TC_M64_CFG.bn),
                (m as u32).div_ceil(GEMM_GATE_UP_SWIGLU_TC_M64_CFG.bm),
                1,
                GEMM_GATE_UP_SWIGLU_TC_M64_CFG.threads(),
                1,
                1,
                smem_gu_m64,
                ptr::null_mut(),
                prm.as_mut_ptr(),
                ptr::null_mut(),
            )
        }, "l_gu_m64_fwht").unwrap();
    }
    let got_gu_fwht_f32 = dl_f32(d_gu_f32, m * n_ffn);
    let got_gu_fwht_i8 = dl_bytes(d_gu_q8, out_q_bytes + m * (n_ffn / 128) * 4);
    let mut err_gu_m32n64 = 0f32;
    let mut rel_gu_m32n64 = 0f32;
    let mut err_gu_fwht = 0f32;
    let mut rel_gu_fwht = 0f32;
    let mut max_gu_ulp = 0f32;
    for r in 0..m {
        let mut row_swiglu = vec![0f32; n_ffn];
        for c in 0..n_ffn {
            let (mut fg, mut fu) = (0f32, 0f32);
            for g_idx in 0..(k / 128) {
                let (mut dg, mut du) = (0i32, 0i32);
                for kk in 0..128 {
                    let xv = x_i8[r * k + g_idx * 128 + kk] as i32;
                    dg += xv * (wg_i8[c * k + g_idx * 128 + kk] as i32);
                    du += xv * (wu_i8[c * k + g_idx * 128 + kk] as i32);
                }
                let xs = x_sc[r * (k / 128) + g_idx];
                fg += (dg as f32) * xs * wg_sc[c * (k / 128) + g_idx];
                fu += (du as f32) * xs * wu_sc[c * (k / 128) + g_idx];
            }
            let silu_g = fg / (1.0 + (-fg).exp());
            row_swiglu[c] = silu_g * fu;
        }
        // Apply exact orthogonal FWHT-128 on each 128-element chunk of row_swiglu
        let mut row_fwht = row_swiglu.clone();
        for blk in 0..(n_ffn / 128) {
            let s = &mut row_fwht[blk * 128..(blk + 1) * 128];
            let mut h = 1usize;
            while h < 128 {
                for b0 in (0..128).step_by(h * 2) {
                    for j in b0..(b0 + h) {
                        let a = s[j];
                        let b = s[j + h];
                        s[j] = a + b;
                        s[j + h] = a - b;
                    }
                }
                h <<= 1;
            }
            let inv = 1.0f32 / (128.0f32).sqrt();
            for v in s.iter_mut() {
                *v *= inv;
            }
        }
        let max_pre_fwht = row_swiglu.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let denom = max_pre_fwht.max(1.0);
        for c in 0..n_ffn {
            let abs_m32n64 = (got_gu_m32n64_f32[r * n_ffn + c] - row_swiglu[c]).abs();
            err_gu_m32n64 = err_gu_m32n64.max(abs_m32n64);
            rel_gu_m32n64 = rel_gu_m32n64.max(abs_m32n64 / denom);
            let abs_e = (got_gu_fwht_f32[r * n_ffn + c] - row_fwht[c]).abs();
            err_gu_fwht = err_gu_fwht.max(abs_e);
            rel_gu_fwht = rel_gu_fwht.max(abs_e / denom);
            let g128 = c / 128;
            let sc = f32::from_le_bytes(
                got_gu_fwht_i8[out_q_bytes + (r * (n_ffn / 128) + g128) * 4
                    ..out_q_bytes + (r * (n_ffn / 128) + g128) * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            let deq = (got_gu_fwht_i8[r * n_ffn + c] as i8 as f32) * sc;
            let ulp = if sc > 1e-8 { (deq - row_fwht[c]).abs() / sc } else { 0.0 };
            max_gu_ulp = max_gu_ulp.max(ulp);
        }
        if r == 0 {
            eprintln!("  [diag r=0] max_pre_fwht={:.3}, max_post_fwht={:.3}", max_pre_fwht, row_fwht.iter().fold(0f32, |a, &v| a.max(v.abs())));
        }
    }
    assert!(rel_gu_m32n64 < 1e-5, "gemm_gate_up_swiglu_i8_tc_m32n64 (wf32) abs={} rel={}", err_gu_m32n64, rel_gu_m32n64);
    assert!(rel_gu_fwht < 1e-5, "gemm_gate_up_swiglu_i8_tc_m64 (256t fwht) abs={} rel={}", err_gu_fwht, rel_gu_fwht);
    assert!(max_gu_ulp <= 0.55, "gemm_gate_up_swiglu_i8_tc_m64 (256t fwht) max_ulp={}", max_gu_ulp);
    eprintln!(
        "  CUDA TC kernels verified: row_err={:.3e}, g128_err={:.3e}, qkv_err={:.3e}, gu_m32n64_abs={:.3e} (rel={:.3e}), gu256_fwht_abs={:.3e} (rel={:.3e}), gu256_ulp={:.3}",
        err_row, err_g128, err_qkv, err_gu_m32n64, rel_gu_m32n64, err_gu_fwht, rel_gu_fwht, max_gu_ulp
    );
}

#[test]
fn test_gpu_multi_doc_l1_collapse_factor_l0_and_mean_guard() {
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

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan && VulkanContext::global().is_err() {
        eprintln!("Skipping L-1 slicing GPU test (GERU_GPU_BACKEND=vulkan but no Vulkan GPU)");
        return;
    }
    if !want_vulkan
        && geru_rt::gpu::cuda_backend::CudaContext::global().is_err()
        && VulkanContext::global().is_err()
    {
        eprintln!("Skipping L-1 slicing GPU test (no CUDA/Vulkan GPU)");
        return;
    }

    // 1. Direct Factor-L0 planner boundary checks (`U <= (N * 9) / 10 && N >= 8`).
    let too_short: Vec<Vec<u32>> = vec![vec![1, 1, 1, 2, 2, 2, 1]]; // N = 7
    assert!(
        geru_rt::gpu::memory::try_plan_factor_l0_seqs(&too_short, 7, 3).is_none(),
        "N < 8 must bypass Factor-L0"
    );
    let exact_boundary: Vec<Vec<u32>> = vec![(0..18u32).chain([0, 1]).collect()]; // N = 20, U = 18 == 0.90*20
    let plan_ok = geru_rt::gpu::memory::try_plan_factor_l0_seqs(&exact_boundary, 20, 3)
        .expect("U=18, N=20 must activate Factor-L0");
    assert_eq!(plan_ok.unique_ids.len(), 18);
    assert_eq!(plan_ok.tok_to_unique.len(), 20);
    for (idx, &tid) in exact_boundary[0].iter().enumerate() {
        let u = plan_ok.tok_to_unique[idx] as usize;
        assert_eq!(plan_ok.unique_ids[u], tid);
    }
    let above_boundary: Vec<Vec<u32>> = vec![(0..19u32).chain([0]).collect()]; // N = 20, U = 19 > 18
    assert!(
        geru_rt::gpu::memory::try_plan_factor_l0_seqs(&above_boundary, 20, 3).is_none(),
        "U > 0.90 * N must bypass Factor-L0"
    );

    // Helper generating a shared-prefix repeated-token batch (`U <= 0.90 * N`) or high-unique batch (`U > 0.90 * N`).
    let make_batch = |lengths: &[usize], high_unique: bool| -> Vec<Vec<u32>> {
        let mut docs = Vec::with_capacity(lengths.len());
        let mut cursor = 10u32;
        for (b, &len) in lengths.iter().enumerate() {
            let mut doc = Vec::with_capacity(len);
            if high_unique {
                for t in 0..len {
                    // Use nearly distinct token IDs across 256-token vocab so U > 0.90 * N.
                    let tid = 10 + ((cursor + t as u32) % 245);
                    doc.push(tid);
                }
                cursor = cursor.wrapping_add(len as u32);
            } else {
                // Shared 5-token prefix + small repeating domain vocab + distinct tail -> U << 0.90 * N.
                let prefix = [33u32, 44, 55, 66, 77];
                for t in 0..len {
                    if t < prefix.len().min(len.saturating_sub(1)) {
                        doc.push(prefix[t]);
                    } else if t + 1 == len {
                        doc.push(100 + (b as u32 % 16));
                    } else {
                        doc.push(80 + (((b * 3 + t * 5) % 14) as u32));
                    }
                }
            }
            docs.push(doc);
        }
        docs
    };

    let run_with_flags = |engine: &mut GeruEngine,
                          docs: &[Vec<u32>],
                          c_l1: &str,
                          f_l0: &str| {
        let _g1 = EnvVarGuard::set("GERU_GPU_COLLAPSE_L1", c_l1);
        let _g2 = EnvVarGuard::set("GERU_GPU_FACTOR_L0", f_l0);
        engine.embed_batch_budgeted(docs.to_vec()).unwrap()
    };

    let verify_case = |engine: &mut GeruEngine,
                       label: &str,
                       docs: &[Vec<u32>],
                       expect_collapse_l1: bool| {
        let n_total: usize = docs.iter().map(|d| d.len()).sum();
        // Sequential un-collapsed reference (`embed_tokens(&doc, true)` forces no L-1 fold).
        let mut seq_refs = Vec::with_capacity(docs.len());
        {
            let _g1 = EnvVarGuard::set("GERU_GPU_COLLAPSE_L1", "0");
            let _g2 = EnvVarGuard::set("GERU_GPU_FACTOR_L0", "0");
            for doc in docs {
                let (emb, _) = engine.embed_tokens(doc, true).unwrap();
                seq_refs.push(emb.fp32);
            }
        }

        let (on_embs, on_flops) = run_with_flags(engine, docs, "1", "1");
        let (on_rep, _) = run_with_flags(engine, docs, "1", "1");
        let (off_embs, off_flops) = run_with_flags(engine, docs, "0", "0");
        let (l1_only_embs, l1_only_flops) = run_with_flags(engine, docs, "1", "0");
        let (l0_only_embs, l0_only_flops) = run_with_flags(engine, docs, "0", "1");

        let is_cuda = engine.active_backend() == "CUDA";
        let is_real = label.starts_with("Real ");
        let _u_cnt = geru_rt::gpu::memory::try_plan_factor_l0_seqs(docs, n_total, 1)
            .map(|p| p.unique_ids.len())
            .unwrap_or(n_total);
        // On 28-layer Real Harrier CUDA (`unified_fast_row`), `M <= 64` AND `U > 64` vs `M=512`
        // (under wave-filling Split-K & M>=128 tiling) can run different `split_k`
        // schedules between `U` and `N=512`, introducing small FP32 accumulation-order variance
        // (~0.9992-0.9997) while `collapse_l1` alone (`M=512`) stays >= 0.99999.
        // Vulkan fallback remains on its proven un-collapsed path (bit-invariant to L0/L1 collapse toggles).
        let seq_floor = if is_cuda {
            if is_real { 0.9990f32 } else { 0.99999f32 }
        } else if is_real {
            0.9995f32
        } else {
            0.990f32
        };
        let l1_floor = if is_cuda { 0.99999f32 } else { 1.0f32 - 1e-6 };
        let l0_floor = if is_cuda && is_real {
            0.9990f32
        } else {
            0.99999f32
        };
        let off_floor = l1_floor.min(l0_floor);
        assert_eq!(on_embs.len(), docs.len(), "{}: batch output len mismatch", label);
        for b in 0..docs.len() {
            assert_eq!(on_embs[b].fp32, on_rep[b].fp32, "{}: non-deterministic replay on doc {}", label, b);
            let l2: f32 = on_embs[b].fp32.iter().map(|&v| v * v).sum::<f32>().sqrt();
            assert!((l2 - 1.0).abs() < 1e-4, "{}: bad L2 norm {} on doc {}", label, l2, b);

            let cos_seq = cosine_similarity_f32(&on_embs[b].fp32, &seq_refs[b]);
            assert!(
                cos_seq >= seq_floor,
                "{} doc {}: on vs sequential cosine {} < {}",
                label, b, cos_seq, seq_floor
            );
            if !is_cuda {
                assert_eq!(
                    on_embs[b].fp32, off_embs[b].fp32,
                    "{} doc {}: Vulkan un-collapsed fallback must stay bit-identical to toggles=0",
                    label, b
                );
                assert_eq!(l1_only_embs[b].fp32, off_embs[b].fp32);
                assert_eq!(l0_only_embs[b].fp32, off_embs[b].fp32);
            } else {
                let cos_off = cosine_similarity_f32(&on_embs[b].fp32, &off_embs[b].fp32);
                let cos_l1 = cosine_similarity_f32(&l1_only_embs[b].fp32, &off_embs[b].fp32);
                let cos_l0 = cosine_similarity_f32(&l0_only_embs[b].fp32, &off_embs[b].fp32);
                assert!(
                    cos_off >= off_floor,
                    "{} doc {}: on vs off cosine {} < {}",
                    label, b, cos_off, off_floor
                );
                assert!(
                    cos_l1 >= l1_floor,
                    "{} doc {}: collapse_l1 vs off cosine {} < {}",
                    label, b, cos_l1, l1_floor
                );
                assert!(
                    cos_l0 >= l0_floor,
                    "{} doc {}: factor_l0 vs off cosine {} < {}",
                    label, b, cos_l0, l0_floor
                );
            }
        }

        if !is_cuda {
            assert_eq!(on_flops.total_flops(), off_flops.total_flops());
            assert_eq!(l1_only_flops.total_flops(), off_flops.total_flops());
            assert_eq!(l0_only_flops.total_flops(), off_flops.total_flops());
        } else if expect_collapse_l1 {
            if docs.len() < n_total {
                assert!(
                    l1_only_flops.total_flops() < off_flops.total_flops(),
                    "{}: expected L-1 collapse to reduce reported FLOPs (got {} vs {})",
                    label, l1_only_flops.total_flops(), off_flops.total_flops()
                );
            }
        } else {
            // CRITICAL MATHEMATICAL GUARDRAIL: Mean pooling MUST NEVER slice/collapse Layer L-1!
            // Under FACTOR_L0=0, COLLAPSE_L1=1 vs 0 must execute identically (exact bit-identity & equal FLOPs).
            assert_eq!(
                l1_only_flops.total_flops(),
                off_flops.total_flops(),
                "{}: Mean pooling must NOT alter Layer L-1 FLOPs",
                label
            );
            assert_eq!(
                on_flops.total_flops(),
                l0_only_flops.total_flops(),
                "{}: Mean pooling FLOPs must be invariant to GERU_GPU_COLLAPSE_L1",
                label
            );
            for b in 0..docs.len() {
                assert_eq!(
                    l1_only_embs[b].fp32, off_embs[b].fp32,
                    "{}: Mean pooling with COLLAPSE_L1=1 must stay bit-identical to COLLAPSE_L1=0 on doc {}",
                    label, b
                );
            }
        }
    };

    // 2. Test 3-layer models across LastToken, Cls, and Mean (including multi-shape CUDA Graph transitions).
    if active_gpu_is_non32_vulkan() {
        let model_path = temp_test_path("fused_l3_last.geru");
        build_synthetic_geru_v2_container_with_pooling(&model_path, 3, "last");
        let open_res = GeruEngine::open(
            &model_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Gpu,
                ..Default::default()
            },
        );
        assert_vulkan_requires_subgroup32(
            open_res,
            "test_gpu_multi_doc_l1_collapse_factor_l0_and_mean_guard (i8_g128)",
        );
        let _ = std::fs::remove_file(&model_path);
        return;
    }
    for (pooling, expect_collapse) in [("last", true), ("cls", true), ("mean", false)] {
        let model_path = temp_test_path(&format!("fused_l3_{}.geru", pooling));
        build_synthetic_geru_v2_container_with_pooling(&model_path, 3, pooling);
        let mut engine = GeruEngine::open(
            &model_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Gpu,
                ..Default::default()
            },
        )
        .unwrap();
        let backend = engine.active_backend().to_string();
        assert!(
            backend == "CUDA" || backend == "Vulkan",
            "Expected GPU backend for L-1 slicing test, got {}",
            backend
        );
        if want_vulkan {
            assert_eq!(backend, "Vulkan");
        } else if geru_rt::gpu::cuda_backend::CudaContext::global().is_ok() {
            assert_eq!(backend, "CUDA");
        }

        let b4_low_u = make_batch(&[5, 9, 13, 7], false);
        let b4_810 = make_batch(&[8, 10, 7, 11], false);
        let b8_low_u = make_batch(&[6, 10, 4, 15, 8, 12, 7, 11], false);
        let b16_low_u = make_batch(
            &[8, 12, 10, 14, 9, 11, 16, 13, 8, 15, 10, 12, 17, 11, 9, 15],
            false,
        );
        let b4_high_u = make_batch(&[40, 45, 50, 55], true); // N=190, U > 0.90 * 190
        let b1_edge = vec![(0..18u32).chain([0, 1]).collect()]; // N=20, U=18 == 0.90*N
        let b1_above = vec![(0..19u32).chain([0]).collect()]; // N=20, U=19 > 0.90*N

        assert!(geru_rt::gpu::memory::try_plan_factor_l0_seqs(
            &b16_low_u,
            b16_low_u.iter().map(|s| s.len()).sum(),
            3,
        )
        .is_some());
        assert!(geru_rt::gpu::memory::try_plan_factor_l0_seqs(
            &b4_high_u,
            b4_high_u.iter().map(|s| s.len()).sum(),
            3,
        )
        .is_none());

        verify_case(&mut engine, &format!("L3 {} B=4 lowU", pooling), &b4_low_u, expect_collapse);
        verify_case(&mut engine, &format!("L3 {} B=4 810", pooling), &b4_810, expect_collapse);
        verify_case(&mut engine, &format!("L3 {} B=8 lowU", pooling), &b8_low_u, expect_collapse);
        verify_case(&mut engine, &format!("L3 {} B=16 lowU", pooling), &b16_low_u, expect_collapse);
        verify_case(&mut engine, &format!("L3 {} B=4 highU", pooling), &b4_high_u, expect_collapse);
        verify_case(&mut engine, &format!("L3 {} B=1 U=18/20", pooling), &b1_edge, expect_collapse);
        verify_case(&mut engine, &format!("L3 {} B=1 U=19/20", pooling), &b1_above, expect_collapse);
        // Re-run B=4 after switching shapes to exercise graph cache key lookup by (N, U, l1_multi_count).
        verify_case(&mut engine, &format!("L3 {} B=4 replay", pooling), &b4_low_u, expect_collapse);
    }

    // 3. Test single-layer (`num_layers == 1`) where Layer 0 == Layer L - 1 simultaneously runs Factor-L0 & Collapse-L1.
    for (pooling, expect_collapse) in [("last", true), ("cls", true), ("mean", false)] {
        let model_path = temp_test_path(&format!("fused_l1_{}.geru", pooling));
        build_synthetic_geru_v2_container_with_pooling(&model_path, 1, pooling);
        let mut engine = GeruEngine::open(
            &model_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Gpu,
                ..Default::default()
            },
        )
        .unwrap();

        let b1_single = make_batch(&[16], false);
        let b4_l3_lens = make_batch(&[5, 9, 13, 7], false);
        let b8_low_u = make_batch(&[6, 10, 5, 9, 8, 12, 7, 11], false);
        let b4_high_u = make_batch(&[40, 45, 50, 55], true);
        let b4_diff_toks: Vec<Vec<u32>> = vec![
            vec![15, 21, 27, 33, 39],
            vec![15, 21, 27, 33, 41, 47, 53, 59, 65],
            vec![15, 21, 27, 35, 43, 51, 59, 67, 75, 83, 91, 99, 107],
            vec![15, 21, 27, 37, 45, 55, 63],
        ];
        verify_case(&mut engine, &format!("L1 {} B=1", pooling), &b1_single, expect_collapse);
        verify_case(&mut engine, &format!("L1 {} B=4 l3lens", pooling), &b4_l3_lens, expect_collapse);
        verify_case(&mut engine, &format!("L1 {} B=8 lowU", pooling), &b8_low_u, expect_collapse);
        verify_case(&mut engine, &format!("L1 {} B=4 highU", pooling), &b4_high_u, expect_collapse);
        verify_case(&mut engine, &format!("L1 {} B=4 difftoks", pooling), &b4_diff_toks, expect_collapse);
    }

    // 4. Real-model B=16 packed batch L0/L1 collapse verification when Harrier standalone container is present.
    let real_path = Path::new("benchmarks/models/harrier-oss-v1-0.6b.geru");
    if real_path.exists() {
        let mut engine = GeruEngine::open(
            real_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Gpu,
                ..Default::default()
            },
        )
        .unwrap();
        let docs: Vec<Vec<u32>> = (0..16usize)
            .map(|b| {
                let mut d = engine.tokenizer.encode(
                    "Instruct: Given a web search query, retrieve relevant passages that answer the query.\nQuery: ",
                    false,
                );
                let tail = engine.tokenizer.encode(
                    &format!("gpu kernel optimization batch item {} tensor core latency throughput", b),
                    false,
                );
                d.extend_from_slice(&tail);
                if d.len() < 32 {
                    let pad_tok = d[d.len() - 1];
                    while d.len() < 32 {
                        d.push(pad_tok);
                    }
                } else {
                    d.truncate(32);
                }
                d
            })
            .collect();
        verify_case(&mut engine, "Real Harrier B=16x32t lowU", &docs, true);
        let docs_u70: Vec<Vec<u32>> = (0..16usize)
            .map(|b| {
                let base = 1000u32 + (b as u32) * 10u32;
                let mut d = vec![151643u32; 22];
                for k in 0..10u32 {
                    d.push(base + k);
                }
                d
            })
            .collect();
        verify_case(&mut engine, "Real Harrier B=16 U>64 lowU", &docs_u70, true);
    }

    eprintln!("  multi-doc L-1 slicing + Factor-L0 + Mean guardrail passed cleanly!");
}

#[test]
fn test_cuda_smem_64k_carveout_l2_hints_and_sm80_ptx() {
    use geru_rt::gpu::cuda_sys::{
        CudaApi, CUDA_SUCCESS, CUaccessPolicyWindow, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
        CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
        CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        CU_FUNC_ATTRIBUTE_NUM_REGS, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
    };
    use geru_rt::gpu::ptx_kernels::{
        compile_ptx, flash_attn_tc_dyn_smem_bytes, flash_attn_tc_dyn_smem_bytes_for_cc,
        flash_attn_tc_dyn_smem_bytes_for_profile, generate_full_ptx, ptx_arch_target_for_cc,
    };
    use geru_rt::quant::f32_to_f16;
    use std::ffi::c_void;
    use std::ptr;

    assert_eq!(flash_attn_tc_dyn_smem_bytes(64), 8192);
    assert_eq!(flash_attn_tc_dyn_smem_bytes(128), 16384);
    assert_eq!(flash_attn_tc_dyn_smem_bytes_for_cc(64, 7), 8192);
    assert_eq!(flash_attn_tc_dyn_smem_bytes_for_cc(128, 7), 16384);
    assert_eq!(flash_attn_tc_dyn_smem_bytes_for_cc(128, 8), 16384);
    for &(maj, min, exp_target) in &[
        (7, 5, "sm_75"),
        (8, 0, "sm_80"),
        (8, 9, "sm_89"),
        (12, 0, "sm_120"),
    ] {
        assert_eq!(ptx_arch_target_for_cc(maj, min).0, exp_target);
    }
    assert_eq!(
        std::mem::size_of::<CUaccessPolicyWindow>(),
        32,
        "CUaccessPolicyWindow ABI size mismatch"
    );

    // 1. PTX cache-streaming qualifiers & target gating (sm_75 vs sm_80/sm_89).
    let ptx_sm75 = String::from_utf8(compile_ptx(&geru_rt::gpu::ptx_kernels::CudaArchProfile::for_cc(7, 5), false)).expect("UTF-8 PTX sm_75");
    assert!(
        ptx_sm75.contains("ld.global.cs.v4.u32") && ptx_sm75.contains("ld.global.cs.s32"),
        "sm_75 PTX must emit .cs cache-streaming loads for weight matrices"
    );
    assert!(
        !ptx_sm75.contains(".L2::evict_first"),
        "sm_75 PTX must not emit sm_80-only L2::evict_first hints"
    );
    assert!(
        ptx_sm75.contains(".extern .shared .align 16 .b8 smem_dyn[];"),
        "PTX must declare module-scope dynamic SMEM symbol smem_dyn[]"
    );

    let ptx_sm80 = String::from_utf8(compile_ptx(&geru_rt::gpu::ptx_kernels::CudaArchProfile::for_cc(8, 0), false)).expect("UTF-8 PTX sm_80");
    assert!(
        ptx_sm80.contains("createpolicy.fractional.L2::evict_first.b64")
            && ptx_sm80.contains("createpolicy.fractional.L2::evict_last.b64")
            && ptx_sm80.contains("cp.async.cg.shared.global.L2::cache_hint")
            && ptx_sm80.contains("ld.global.L2::cache_hint.s32"),
        "sm_80 PTX must emit .L2::evict_first/.L2::evict_last cache policy hints"
    );
    let ptx_sm89 = String::from_utf8(compile_ptx(&geru_rt::gpu::ptx_kernels::CudaArchProfile::for_cc(8, 9), false)).expect("UTF-8 PTX sm_89");
    assert!(ptx_sm89.contains("createpolicy.fractional.L2::evict_first.b64"));

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan {
        eprintln!("  PTX syntax & SMEM checks OK (skipping live CUDA API under GERU_GPU_BACKEND=vulkan)");
        return;
    }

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

    // 2. Validate PTX compilation across sm_75, sm_80, sm_89 via cuLinkCreate_v2 on the real driver JIT.
    let ctx = geru_rt::gpu::cuda_backend::CudaContext::global().unwrap();
    ctx.make_current().unwrap();
    for (maj, min, ptx) in [
        (7u32, 5u32, ptx_sm75.as_bytes()),
        (8u32, 0u32, ptx_sm80.as_bytes()),
        (8u32, 9u32, ptx_sm89.as_bytes()),
    ] {
        let tgt = (maj * 10 + min) as usize;
        let ptx_label = ptx_arch_target_for_cc(maj as i32, min as i32);
        let mut nul = ptx.to_vec();
        nul.push(0);
        let (cubin_bytes, info) = api
            .validate_ptx_for_target(&nul, tgt)
            .unwrap_or_else(|e| panic!("cuLink validation failed for sm_{}{}: {}", maj, min, e));
        assert!(cubin_bytes > 0, "cuLink produced empty cubin for sm_{}{}", maj, min);
        eprintln!(
            "  cuLink sm_{}{} OK ({:?}, cubin={}B, info_len={})",
            maj,
            min,
            ptx_label,
            cubin_bytes,
            info.len()
        );
    }

    // 3. Check live CudaContext kernel attributes: 64 KiB dynamic SMEM carveout & 0 spills.
    let smem_per_sm = api
        .device_attribute(ctx.device, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)
        .unwrap_or(49152);
    for (name, func, expect_min_dyn) in [
        (
            "flash_attn_gqa_tc_d64",
            ctx.aux_fns().unwrap().flash_attn_gqa_tc_d64,
            flash_attn_tc_dyn_smem_bytes_for_profile(64, &ctx.arch_profile) as i32,
        ),
        (
            "flash_attn_gqa_tc_d128",
            ctx.flash_attn_gqa_tc_d128_fn().unwrap(),
            flash_attn_tc_dyn_smem_bytes_for_profile(128, &ctx.arch_profile) as i32,
        ),
        ("vocab_gather_bf16_to_x", ctx.fns.vocab_gather_bf16_to_x, 0),
    ] {
        let spill = api.func_attribute(func, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES).unwrap();
        let regs = api.func_attribute(func, CU_FUNC_ATTRIBUTE_NUM_REGS).unwrap();
        let max_dyn = api
            .func_attribute(func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)
            .unwrap();
        let carveout = api
            .func_attribute(func, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT)
            .unwrap();
        eprintln!(
            "  {:24}: NUM_REGS={:3}, SPILL={}, MAX_DYN_SMEM={}, CARVEOUT={}",
            name, regs, spill, max_dyn, carveout
        );
        assert_eq!(spill, 0, "{} spilled {} bytes", name, spill);
        assert!(
            max_dyn >= expect_min_dyn,
            "{} max_dyn_smem {} < {}",
            name,
            max_dyn,
            expect_min_dyn
        );
        if expect_min_dyn > 0 && smem_per_sm >= 65536 {
            assert_eq!(
                carveout, 100,
                "{} carveout expected 100 on SM with {}B SMEM",
                name, smem_per_sm
            );
            assert!(
                max_dyn >= 65536,
                "{} must unlock >=65536B SMEM when SM supports {}B (got {})",
                name,
                smem_per_sm,
                max_dyn
            );
        }
    }

    // 4. Direct flash_attn_gqa_tc kernel parity on M=1 and M=512 (causal single-doc and multi-doc packed).
    let cc_maj = api
        .device_attribute(ctx.device, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        .unwrap();
    let cc_min = api
        .device_attribute(ctx.device, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        .unwrap();
    struct ModGuard<'a> {
        api: &'a CudaApi,
        module: geru_rt::gpu::cuda_sys::CUmodule,
        allocs: Vec<u64>,
    }
    impl<'a> Drop for ModGuard<'a> {
        fn drop(&mut self) {
            unsafe {
                for &d in &self.allocs {
                    if d != 0 {
                        let _ = (self.api.cu_mem_free)(d);
                    }
                }
                if !self.module.is_null() {
                    let _ = (self.api.cu_module_unload)(self.module);
                }
            }
        }
    }
    let mut mg = ModGuard {
        api: &api,
        module: ptr::null_mut(),
        allocs: Vec::new(),
    };
    let arch_prof = geru_rt::gpu::ptx_kernels::CudaArchProfile::for_cc(cc_maj, cc_min);
    let mut ptx = generate_full_ptx(&arch_prof);
    if !ptx.ends_with(&[0]) {
        ptx.push(0);
    }
    let (module, _, err_log) = api.load_ptx_module(&ptx).unwrap();
    mg.module = module;
    assert!(err_log.is_empty(), "load_ptx_module err: {}", err_log);

    let load_m_fn = |name: &str, dyn_b: i32| {
        let cname = std::ffi::CString::new(name).unwrap();
        let mut func = ptr::null_mut();
        api.check(unsafe { (api.cu_module_get_function)(&mut func, module, cname.as_ptr()) }, name)
            .unwrap();
        if dyn_b > 0 {
            let _ = api.func_set_attribute(func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dyn_b);
            let _ = api.func_set_attribute(func, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);
        }
        func
    };
    let fn_d64 = load_m_fn("flash_attn_gqa_tc_d64", 65536);
    let fn_d128 = load_m_fn("flash_attn_gqa_tc_d128", 65536);

    for &(m, hq, hkv, hd, packed) in &[
        (1usize, 8usize, 4usize, 128usize, false),
        (512usize, 16usize, 8usize, 128usize, false),
        (512usize, 8usize, 4usize, 64usize, true),
    ] {
        let gqa = hq / hkv;
        let q_f32: Vec<f32> = (0..m * hq * hd)
            .map(|i| (((i.wrapping_mul(19) % 79) as f32) - 39.0) * 0.03)
            .collect();
        let k_f16: Vec<u16> = (0..hkv * m * hd)
            .map(|i| f32_to_f16((((i.wrapping_mul(23) % 71) as f32) - 35.0) * 0.03))
            .collect();
        let v_f16: Vec<u16> = (0..hkv * m * hd)
            .map(|i| f32_to_f16((((i.wrapping_mul(37) % 67) as f32) - 33.0) * 0.03))
            .collect();
        let split = m / 2;
        let (doc_spans, q_pos): (Vec<u32>, Vec<u32>) = if packed {
            let mut ds = Vec::with_capacity(m * 2);
            let mut qp = Vec::with_capacity(m);
            for p in 0..m {
                if p < split {
                    ds.extend_from_slice(&[0u32, split as u32]);
                    qp.push(p as u32);
                } else {
                    ds.extend_from_slice(&[split as u32, m as u32]);
                    qp.push((p - split) as u32);
                }
            }
            (ds, qp)
        } else {
            (Vec::new(), Vec::new())
        };

        let mut alloc_bytes = |bytes: &[u8]| -> u64 {
            let mut d = 0u64;
            api.check(unsafe { (api.cu_mem_alloc)(&mut d, bytes.len().max(256)) }, "alloc").unwrap();
            mg.allocs.push(d);
            if !bytes.is_empty() {
                api.check(
                    unsafe { (api.cu_memcpy_htod_async)(d, bytes.as_ptr() as *const c_void, bytes.len(), ptr::null_mut()) },
                    "h2d",
                )
                .unwrap();
            }
            d
        };
        let d_q = alloc_bytes(&q_f32.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let d_k = alloc_bytes(&k_f16.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let d_v = alloc_bytes(&v_f16.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let out_bytes = m * hq * hd * 4;
        let d_out = alloc_bytes(&vec![0u8; out_bytes]);
        let d_qp = if packed {
            alloc_bytes(&q_pos.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        } else {
            0
        };
        let d_doc = if packed {
            alloc_bytes(&doc_spans.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        } else {
            0
        };

        let flags = 32u32 | 1u32 | if gqa == 2 { 4 } else if gqa == 4 { 8 } else { 0 };
        let gy = if gqa == 4 {
            (m as u32).div_ceil(16)
        } else if gqa == 2 {
            (m as u32).div_ceil(32)
        } else {
            (m as u32).div_ceil(64)
        };
        let gx = if gqa >= 2 { hkv as u32 } else { hq as u32 };
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut pfa = (
            d_q, d_k, d_v, d_out, d_qp, 0u64, d_doc,
            m as u32, m as u32, m as u32, hq as u32, hkv as u32, hd as u32,
            0u32, 0u32, scale, flags,
        );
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
        let func = if hd == 128 { fn_d128 } else { fn_d64 };
        let smem = flash_attn_tc_dyn_smem_bytes_for_profile(hd as u32, &arch_prof);
        api.check(
            unsafe { (api.cu_launch_kernel)(func, gx, gy, 1, 128, 1, 1, smem, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) },
            "launch fa",
        )
        .unwrap();
        let mut raw = vec![0u8; out_bytes];
        api.check(unsafe { (api.cu_memcpy_dtoh_async)(raw.as_mut_ptr() as *mut c_void, d_out, out_bytes, ptr::null_mut()) }, "d2h")
            .unwrap();
        api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "sync")
            .unwrap();
        let gpu_out: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();

        // CPU spot-check on rows [0, m/2, m-1] across all heads to keep M=512 fast.
        for &tok in &[0usize, split.min(m - 1), m - 1] {
            let (ts, te) = if packed {
                (doc_spans[tok * 2] as usize, doc_spans[tok * 2 + 1] as usize)
            } else {
                (0, m)
            };
            for h in 0..hq {
                let kvh = h / gqa;
                let mut scores = vec![f32::NEG_INFINITY; te - ts];
                let mut mx = f32::NEG_INFINITY;
                for c in ts..=tok.min(te - 1) {
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        let qv = geru_rt::quant::f16_to_f32(f32_to_f16(q_f32[(tok * hq + h) * hd + d]));
                        let kv = geru_rt::quant::f16_to_f32(k_f16[(kvh * m + c) * hd + d]);
                        dot += qv * kv;
                    }
                    let s = dot * scale;
                    scores[c - ts] = s;
                    mx = mx.max(s);
                }
                let mut sum = 0.0f32;
                let mut ref_vec = vec![0.0f32; hd];
                for c in ts..=tok.min(te - 1) {
                    let w = (scores[c - ts] - mx).exp();
                    sum += w;
                    for d in 0..hd {
                        let vv = geru_rt::quant::f16_to_f32(v_f16[(kvh * m + c) * hd + d]);
                        ref_vec[d] += w * vv;
                    }
                }
                let inv = 1.0 / sum;
                let mut dot_num = 0.0f64;
                let mut n_ref = 0.0f64;
                let mut n_gpu = 0.0f64;
                for d in 0..hd {
                    let r = (ref_vec[d] * inv) as f64;
                    let g_v = gpu_out[(tok * hq + h) * hd + d] as f64;
                    dot_num += r * g_v;
                    n_ref += r * r;
                    n_gpu += g_v * g_v;
                }
                let cos = dot_num / (n_ref.sqrt() * n_gpu.sqrt()).max(1e-12);
                assert!(cos >= 0.9999, "FA M={} hd={} packed={} tok={} h={} cos={}", m, hd, packed, tok, h, cos);
            }
        }
        eprintln!("  FA M={}, hd={}, packed={}: OK (spot cos >= 0.9999)", m, hd, packed);
    }
}

#[test]
fn test_gpu_token_id_upload_and_vocab_gather_parity() {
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

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan || geru_rt::gpu::cuda_backend::CudaContext::global().is_err() {
        eprintln!("Skipping CUDA vocab gather test (Vulkan or no CUDA GPU)");
        return;
    }

    // 1. Synthetic L=3 and L=0 (F32 pool gather) exact bit-identity between GERU_GPU_VOCAB_VRAM=1 and 0.
    for &(layers, pooling) in &[(3usize, "last"), (0usize, "last"), (3usize, "mean")] {
        let model_path = temp_test_path(&format!("vgraph_l{}_{}.geru", layers, pooling));
        build_synthetic_geru_v2_container_with_pooling(&model_path, layers, pooling);

        let single_1 = vec![42u32];
        let single_32: Vec<u32> = (0..32u32).map(|i| 10 + (i % 19)).collect();
        let batch_low_u: Vec<Vec<u32>> = vec![
            vec![10, 11, 12, 13, 14, 15, 16, 17],
            vec![10, 11, 12, 13, 14, 15, 18, 19, 20],
            vec![10, 11, 12, 13, 14, 15, 21, 22],
            vec![10, 11, 12, 13, 14, 15, 23],
        ];
        let batch_high_u: Vec<Vec<u32>> = vec![
            (30..70u32).collect(),
            (70..115u32).collect(),
            (115..160u32).collect(),
            (160..210u32).collect(),
        ];

        let run_mode = |vocab_vram: &str| {
            let _g = EnvVarGuard::set("GERU_GPU_VOCAB_VRAM", vocab_vram);
            let mut eng = GeruEngine::open(
                &model_path,
                EngineConfig {
                    num_threads: 2,
                    device: DevicePreference::Gpu,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(eng.active_backend(), "CUDA");
            let e1 = eng.embed_tokens(&single_1, false).unwrap().0.fp32;
            let e32 = eng.embed_tokens(&single_32, false).unwrap().0.fp32;
            let e_low = eng.embed_batch_budgeted(batch_low_u.clone()).unwrap().0;
            let e_high = eng.embed_batch_budgeted(batch_high_u.clone()).unwrap().0;
            // Verify OOV token returns TokenOutOfVocabulary cleanly under both paths.
            let oov = eng.embed_tokens(&[999_999], false);
            assert!(
                matches!(oov, Err(geru_rt::GeruError::TokenOutOfVocabulary { .. })),
                "Expected TokenOutOfVocabulary on OOV token (vocab_vram={}), got {:?}",
                vocab_vram,
                oov
            );
            (e1, e32, e_low, e_high)
        };

        let (on_1, on_32, on_low, on_high) = run_mode("1");
        let (off_1, off_32, off_low, off_high) = run_mode("0");
        assert_eq!(on_1, off_1, "L={} {} single_1 must be bit-identical", layers, pooling);
        assert_eq!(on_32, off_32, "L={} {} single_32 must be bit-identical", layers, pooling);
        for b in 0..batch_low_u.len() {
            assert_eq!(on_low[b].fp32, off_low[b].fp32, "L={} {} lowU doc {}", layers, pooling, b);
        }
        for b in 0..batch_high_u.len() {
            assert_eq!(on_high[b].fp32, off_high[b].fp32, "L={} {} highU doc {}", layers, pooling, b);
        }
    }

    // 2. Real Harrier standalone container: full-resident (vocab_vram=1 vs 0) vs bounded-VRAM streaming bit-identity (max |Δ| == 0).
    let real_path = Path::new("benchmarks/models/harrier-oss-v1-0.6b.geru");
    if real_path.exists() {
        let mut t32: Vec<u32> = Vec::new();
        let mut t512: Vec<u32> = Vec::new();
        {
            let eng = GeruEngine::open(
                real_path,
                EngineConfig {
                    num_threads: 2,
                    device: DevicePreference::Gpu,
                    ..Default::default()
                },
            )
            .unwrap();
            let base = eng.tokenizer.encode(
                "Instruct: Verify bit-exact GPU token-ID vocab gather across layers=all and rolling streaming.\nQuery: transformer flash attention cache pinning",
                false,
            );
            for i in 0..32usize {
                t32.push(base[i % base.len()]);
            }
            for i in 0..512usize {
                t512.push(base[i % base.len()]);
            }
        }

        let run_real = |max_vram_mb: Option<u64>, vocab_vram: &str| {
            let _g = EnvVarGuard::set("GERU_GPU_VOCAB_VRAM", vocab_vram);
            let mut eng = GeruEngine::open(
                real_path,
                EngineConfig {
                    num_threads: 2,
                    max_vram_mb,
                    device: DevicePreference::Gpu,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(eng.active_backend(), "CUDA");
            let cap_8_mb = if max_vram_mb.is_none() {
                Some(compute_gpu_streaming_vram_cap_mb(&mut eng, 8, 2))
            } else {
                assert!(!eng.gpu_memory_stats().unwrap().is_resident);
                None
            };
            let e32 = eng.embed_tokens(&t32, false).unwrap().0.fp32;
            let e512 = eng.embed_tokens(&t512, false).unwrap().0.fp32;
            (e32, e512, cap_8_mb)
        };

        let (all_on_32, all_on_512, cap_8_mb) = run_real(None, "1");
        let (all_off_32, all_off_512, _) = run_real(None, "0");
        let (l8_32, l8_512, _) = run_real(cap_8_mb, "1");

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        let d_vram_32 = max_diff(&all_on_32, &all_off_32);
        let d_vram_512 = max_diff(&all_on_512, &all_off_512);
        let d_l8_32 = max_diff(&all_on_32, &l8_32);
        let d_l8_512 = max_diff(&all_on_512, &l8_512);
        eprintln!(
            "  Real Harrier max |Δ|: vocab_vram(32/512)={:.8}/{:.8}, all_vs_8(32/512)={:.8}/{:.8}",
            d_vram_32, d_vram_512, d_l8_32, d_l8_512
        );
        assert_eq!(d_vram_32, 0.0, "Harrier 32t vocab_vram must be bit-identical");
        assert_eq!(d_vram_512, 0.0, "Harrier 512t vocab_vram must be bit-identical");
        assert_eq!(d_l8_32, 0.0, "Harrier 32t layers=all vs layers=8 must have max |Δ| == 0.0");
        assert_eq!(d_l8_512, 0.0, "Harrier 512t layers=all vs layers=8 must have max |Δ| == 0.0");
    }

    eprintln!("  u32 token-ID upload & on-GPU vocab_gather parity passed cleanly!");
}

#[test]
fn test_cuda_streamk_determinism_tail_waves_and_gemv_v4() {
    use geru_rt::gpu::cuda_sys::{
        CudaApi, CUDA_SUCCESS, CU_CTX_SCHED_AUTO, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
        CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
        CU_FUNC_ATTRIBUTE_NUM_REGS,
    };
    use geru_rt::gpu::ptx_kernels::{
        generate_full_ptx, GEMM_GATE_UP_SWIGLU_TC_M32N64_CFG,
        GEMM_GATE_UP_SWIGLU_TC_M64N64_CFG, GEMM_GATE_UP_SWIGLU_TC_M64_CFG,
        GEMM_GATE_UP_SWIGLU_TC_M64_SK_CFG, GEMM_I8_TC_M32_CFG, GEMM_I8_TC_M64_CFG,
    };
    use geru_rt::quant::f32_to_f16;
    use std::ffi::c_void;
    use std::ptr;

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    let ctx_global = match geru_rt::gpu::cuda_backend::CudaContext::global() {
        Ok(c) if !want_vulkan => c,
        _ => {
            eprintln!("Skipping Stream-K CUDA test (Vulkan or no CUDA GPU)");
            return;
        }
    };

    // 1. Audit default & %clock64 PTX modules: LOCAL_SIZE_BYTES == 0 and MAX_THREADS_PER_BLOCK >= launch threads.
    let required_g13 = [
        "gemm_gate_up_swiglu_i8_tc_m64_sk",
        "gemm_gate_up_swiglu_i8_tc_m32n64",
        "gemm_gate_up_swiglu_i8_tc_m64n64",
        "gelu_quant_i8",
        "streamk_reduce_swiglu_i8",
        "gemv_i8_dp4a_v4",
        "gemv_qkv_i8_dp4a_v4",
        "gemv_gate_up_swiglu_i8_dp4a_v4",
    ];
    for req in required_g13 {
        assert!(
            ctx_global.isa_stats().iter().any(|s| s.pipeline_name == req),
            "Missing Stream-K pipeline `{}` in CudaContext::isa_stats",
            req
        );
    }
    for st in ctx_global.isa_stats() {
        assert_eq!(
            st.local_spill_bytes,
            Some(0),
            "Default CUDA kernel `{}` spilled {:?}B",
            st.pipeline_name,
            st.local_spill_bytes
        );
        let max_thr = st
            .raw_statistics
            .iter()
            .find(|r| r.name == "MAX_THREADS_PER_BLOCK")
            .and_then(|r| r.value.parse::<u32>().ok())
            .unwrap_or(1024);
        let cta_thr = st
            .raw_statistics
            .iter()
            .find(|r| r.name == "THREADS_PER_CTA")
            .and_then(|r| r.value.parse::<u32>().ok())
            .unwrap_or(32);
        assert!(
            max_thr >= cta_thr,
            "Default kernel `{}` MAX_THREADS_PER_BLOCK={} < THREADS_PER_CTA={}",
            st.pipeline_name,
            max_thr,
            cta_thr
        );
    }
    {
        let cf = ctx_global
            .clock_fns()
            .expect("%clock64 CUDA module must JIT-compile without register/thread overflow");
        ctx_global.make_current().unwrap();
        let clk_checks = [
            (cf.fns.gemm_gate_up_swiglu_i8_tc_m64_sk, GEMM_GATE_UP_SWIGLU_TC_M64_SK_CFG.threads(), "gemm_gate_up_swiglu_i8_tc_m64_sk_clk"),
            (cf.fns.gemm_gate_up_swiglu_i8_tc_m32n64, GEMM_GATE_UP_SWIGLU_TC_M32N64_CFG.threads(), "gemm_gate_up_swiglu_i8_tc_m32n64_clk"),
            (cf.fns.gemm_gate_up_swiglu_i8_tc_m64n64, GEMM_GATE_UP_SWIGLU_TC_M64N64_CFG.threads(), "gemm_gate_up_swiglu_i8_tc_m64n64_clk"),
            (cf.fns.gelu_quant_i8, 256, "gelu_quant_i8_clk"),
            (cf.fns.streamk_reduce_swiglu_i8, 256, "streamk_reduce_swiglu_i8_clk"),
            (cf.fns.gemm_i8_tc_m32, GEMM_I8_TC_M32_CFG.threads(), "gemm_i8_tc_m32_clk"),
            (cf.fns.gemm_i8_tc_m64, GEMM_I8_TC_M64_CFG.threads(), "gemm_i8_tc_m64_clk"),
            (cf.fns.flash_attn_gqa_tc_d128, 128, "flash_attn_gqa_tc_d128_clk"),
        ];
        for (func, thr, label) in clk_checks {
            let spill = ctx_global.api.func_attribute(func, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES).unwrap();
            let regs = ctx_global.api.func_attribute(func, CU_FUNC_ATTRIBUTE_NUM_REGS).unwrap();
            let max_t = ctx_global.api.func_attribute(func, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK).unwrap();
            eprintln!("  clk {:38}: regs={:3}, spill={}B, max_thr={}", label, regs, spill, max_t);
            assert_eq!(spill, 0, "{} spilled {}B", label, spill);
            assert!(max_t >= thr as i32, "{} max_thr={} < {}", label, max_t, thr);
        }
    }

    // 2. Isolated CUDA context for kernel-level Stream-K + L-1 GEMV v4 verification
    let api = CudaApi::load().unwrap();
    assert_eq!(unsafe { (api.cu_init)(0) }, CUDA_SUCCESS);
    let mut dev = 0i32;
    api.check(unsafe { (api.cu_device_get)(&mut dev, 0) }, "dev").unwrap();
    let cc_maj = api.device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).unwrap();
    let cc_min = api.device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).unwrap();
    let sm_count = api.device_attribute(dev, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT).unwrap().max(1) as u32;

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

    let get_fn = |name: &str, thr: u32| {
        let cname = std::ffi::CString::new(name).unwrap();
        let mut func: geru_rt::gpu::cuda_sys::CUfunction = ptr::null_mut();
        api.check(unsafe { (api.cu_module_get_function)(&mut func, module, cname.as_ptr()) }, name).unwrap();
        let regs = api.func_attribute(func, CU_FUNC_ATTRIBUTE_NUM_REGS).unwrap();
        let spill = api.func_attribute(func, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES).unwrap();
        let max_t = api.func_attribute(func, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK).unwrap();
        assert_eq!(spill, 0, "{} spilled {}B", name, spill);
        assert!(max_t >= thr as i32, "{} max_thr={} < {}", name, max_t, thr);
        eprintln!("  kernel {:34}: regs={:3}, spill=0B, max_thr={}", name, regs, max_t);
        func
    };
    let f_gu_m32n64 = get_fn(GEMM_GATE_UP_SWIGLU_TC_M32N64_CFG.name, GEMM_GATE_UP_SWIGLU_TC_M32N64_CFG.threads());
    let f_gu_m64 = get_fn(GEMM_GATE_UP_SWIGLU_TC_M64_CFG.name, GEMM_GATE_UP_SWIGLU_TC_M64_CFG.threads());
    let f_gu_m64n64 = get_fn(GEMM_GATE_UP_SWIGLU_TC_M64N64_CFG.name, GEMM_GATE_UP_SWIGLU_TC_M64N64_CFG.threads());
    let f_gu_m64_sk = get_fn(GEMM_GATE_UP_SWIGLU_TC_M64_SK_CFG.name, GEMM_GATE_UP_SWIGLU_TC_M64_SK_CFG.threads());
    let f_gelu_quant_i8 = get_fn("gelu_quant_i8", 256);
    let f_sk_red_gu = get_fn("streamk_reduce_swiglu_i8", 256);
    let f_gv4 = get_fn("gemv_i8_dp4a_v4", 64);
    let f_gqkv4 = get_fn("gemv_qkv_i8_dp4a_v4", 64);
    let f_ggu4 = get_fn("gemv_gate_up_swiglu_i8_dp4a_v4", 64);
    let f_red_rmsnorm = get_fn("splitk_reduce_rmsnorm_i8", 256);
    let f_red_swiglu = get_fn("splitk_reduce_swiglu_i8", 256);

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
    let zero_buf = |d: u64, len: usize| {
        api.check(unsafe { (api.cu_memset_d32_async)(d, 0, len.div_ceil(4), ptr::null_mut()) }, "zero_re").unwrap();
    };
    let dl_f32 = |d: u64, count: usize| -> Vec<f32> {
        let mut b = vec![0u8; count * 4];
        api.check(unsafe { (api.cu_memcpy_dtoh_async)(b.as_mut_ptr() as *mut c_void, d, b.len(), ptr::null_mut()) }, "d2h").unwrap();
        api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "sync").unwrap();
        b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    };
    let dl_bytes = |d: u64, len: usize| -> Vec<u8> {
        let mut b = vec![0u8; len];
        api.check(unsafe { (api.cu_memcpy_dtoh_async)(b.as_mut_ptr() as *mut c_void, d, len, ptr::null_mut()) }, "d2h_b").unwrap();
        api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "sync_b").unwrap();
        b
    };

    let make_x_g128 = |m: usize, k: usize, salt: usize| -> (Vec<u8>, Vec<i8>, Vec<f32>) {
        let x_q_bytes = m * k;
        let x_sc_off = x_q_bytes.div_ceil(256) * 256;
        let mut raw = vec![0u8; x_sc_off + m * (k / 128) * 4];
        let mut xq = vec![0i8; m * k];
        let mut xsc = vec![0f32; m * (k / 128)];
        for r in 0..m {
            for g128 in 0..(k / 128) {
                let sc = 0.014 + ((r * 7 + g128 * 3 + salt) % 19) as f32 * 0.002;
                xsc[r * (k / 128) + g128] = sc;
                let o = x_sc_off + (r * (k / 128) + g128) * 4;
                raw[o..o + 4].copy_from_slice(&sc.to_le_bytes());
                for kk in 0..128 {
                    let v = (((r * 13 + g128 * 5 + kk * 3 + salt) % 121) as i32 - 60) as i8;
                    xq[r * k + g128 * 128 + kk] = v;
                    raw[r * k + g128 * 128 + kk] = v as u8;
                }
            }
        }
        (raw, xq, xsc)
    };
    let make_row_w = |n: usize, k: usize, salt: usize| -> (Vec<u8>, Vec<i8>, Vec<f32>) {
        let tst = 64 + (k / 32) * 512;
        let mut raw = vec![0u8; (n / 16) * tst];
        let mut wq = vec![0i8; n * k];
        let mut wsc = vec![0f32; n];
        for r in 0..n {
            let sc = 0.011 + ((r * 11 + salt) % 23) as f32 * 0.0015;
            wsc[r] = sc;
            for c in 0..k {
                wq[r * k + c] = (((r * 17 + c * 7 + salt) % 115) as i32 - 57) as i8;
            }
        }
        for nt in 0..(n / 16) {
            let b0 = nt * tst;
            for r16 in 0..16 {
                raw[b0 + r16 * 4..b0 + r16 * 4 + 4].copy_from_slice(&wsc[nt * 16 + r16].to_le_bytes());
            }
            for blk in 0..(k / 32) {
                for r16 in 0..16 {
                    for kk in 0..32 {
                        raw[b0 + 64 + blk * 512 + r16 * 32 + kk] = wq[(nt * 16 + r16) * k + blk * 32 + kk] as u8;
                    }
                }
            }
        }
        (raw, wq, wsc)
    };
    let make_g128_w = |n: usize, k: usize, salt: usize| -> (Vec<u8>, Vec<i8>, Vec<f32>) {
        let kg = k / 128;
        let mut raw = vec![0u8; (n / 16) * kg * 2080];
        let mut wq = vec![0i8; n * k];
        let mut wsc = vec![0f32; n * kg];
        for r in 0..n {
            for g_idx in 0..kg {
                let sc_h = f32_to_f16(0.012 + ((r * 5 + g_idx * 13 + salt) % 17) as f32 * 0.002);
                let sc = geru_rt::quant::f16_to_f32(sc_h);
                wsc[r * kg + g_idx] = sc;
                for kk in 0..128 {
                    wq[r * k + g_idx * 128 + kk] = (((r * 19 + g_idx * 29 + kk * 5 + salt) % 109) as i32 - 54) as i8;
                }
            }
        }
        for nt in 0..(n / 16) {
            for g_idx in 0..kg {
                let b0 = (nt * kg + g_idx) * 2080;
                for r16 in 0..16 {
                    let h = f32_to_f16(wsc[(nt * 16 + r16) * kg + g_idx]);
                    raw[b0 + r16 * 2..b0 + r16 * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
                for blk in 0..4 {
                    for r16 in 0..16 {
                        for kk in 0..32 {
                            raw[b0 + 32 + blk * 512 + r16 * 32 + kk] =
                                wq[(nt * 16 + r16) * k + g_idx * 128 + blk * 32 + kk] as u8;
                        }
                    }
                }
            }
        }
        (raw, wq, wsc)
    };
    let cosine = |a: &[f32], b: &[f32]| -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xf, yf) = (f64::from(x), f64::from(y));
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-18)
    };
    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    };

    // 3. Stream-K SwiGLU correctness & bit-for-bit determinism across tail-wave shapes (m64_sk)
    let launch_sk_case = |g: &mut G, m: usize, n: usize, k: usize, fwht: bool| -> (Vec<f32>, Vec<f32>, Vec<u8>) {
        let cfg = GEMM_GATE_UP_SWIGLU_TC_M64_SK_CFG;
        let ref_cfg = GEMM_GATE_UP_SWIGLU_TC_M64_CFG;
        let f_sk = f_gu_m64_sk;
        let f_ref = f_gu_m64;

        let (x_raw, _, _) = make_x_g128(m, k, 7);
        let (wg_raw, _, _) = make_g128_w(n, k, 13);
        let (wu_raw, _, _) = make_g128_w(n, k, 29);
        let d_x = alloc_up(g, &x_raw);
        let d_wg = alloc_up(g, &wg_raw);
        let d_wu = alloc_up(g, &wu_raw);

        let gx = (n as u32).div_ceil(cfg.bn);
        let gy = (m as u32).div_ceil(cfg.bm);
        let total_tiles = gx * gy;
        let n_super = (k as u32).div_ceil(128);
        let wave = sm_count;
        let (dp_tiles, mut sk_ctas) = if total_tiles < wave * 2 {
            (0u32, wave)
        } else {
            ((total_tiles / wave) * wave, wave)
        };
        let sk_tiles = total_tiles - dp_tiles;
        sk_ctas = sk_ctas.min(sk_tiles * n_super);
        assert!(sk_ctas >= 2, "Test shape M={},N={},K={} needs non-trivial Stream-K split (sk_ctas={})", m, n, k, sk_ctas);

        let slot_bytes = (cfg.bm as usize) * (cfg.bn as usize) * 8;
        let part_bytes = (sk_ctas as usize) * 2 * slot_bytes;
        let out_q_bytes = (m * n).div_ceil(256) * 256;
        let q8_total = out_q_bytes + m * (n / 128) * 4;
        let d_part = alloc_zero(g, part_bytes);
        let d_ref_f32 = alloc_zero(g, m * n * 4);
        let d_ref_q8 = alloc_zero(g, q8_total);
        let d_sk_f32 = alloc_zero(g, m * n * 4);
        let d_sk_q8 = alloc_zero(g, q8_total);

        // flags = wi8(4) | wf32(8) | g128(64) | [fwht(4096) or out_g32(2048)]
        let gu_flags = 4u32 | 8u32 | 64u32 | if fwht { 4096u32 } else { 0u32 };

        // Reference non-SK TC launch
        let smem_ref = geru_rt::gpu::ptx_kernels::gemm_tc_dyn_smem_bytes_for_profile(&ref_cfg, &arch_prof, true);
        let smem_sk = geru_rt::gpu::ptx_kernels::gemm_tc_dyn_smem_bytes_for_profile(&cfg, &arch_prof, true);
        configure_cuda_dyn_smem(&api, f_ref, smem_ref);
        configure_cuda_dyn_smem(&api, f_sk, smem_sk);
        {
            let mut p = (d_wg, d_wu, d_x, d_ref_f32, d_ref_q8, m as u32, n as u32, k as u32, gu_flags);
            let mut prm: [*mut c_void; 9] = [
                &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void, &mut p.8 as *mut _ as *mut c_void,
            ];
            api.check(unsafe {
                (api.cu_launch_kernel)(f_ref, gx, gy, 1, ref_cfg.threads(), 1, 1, smem_ref, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut())
            }, "sk_ref").unwrap();
        }
        let ref_f32 = dl_f32(d_ref_f32, m * n);

        let run_sk_once = || -> (Vec<f32>, Vec<u8>) {
            zero_buf(d_part, part_bytes);
            zero_buf(d_sk_f32, m * n * 4);
            zero_buf(d_sk_q8, q8_total);
            let mut p = (d_wg, d_wu, d_x, d_sk_f32, d_sk_q8, m as u32, n as u32, k as u32, gu_flags, d_part, dp_tiles, sk_ctas);
            let mut prm: [*mut c_void; 12] = [
                &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void, &mut p.8 as *mut _ as *mut c_void,
                &mut p.9 as *mut _ as *mut c_void, &mut p.10 as *mut _ as *mut c_void, &mut p.11 as *mut _ as *mut c_void,
            ];
            api.check(unsafe {
                (api.cu_launch_kernel)(f_sk, dp_tiles + sk_ctas, 1, 1, cfg.threads(), 1, 1, smem_sk, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut())
            }, "sk_prod").unwrap();
            let mut rp = (d_part, d_sk_f32, d_sk_q8, m as u32, n as u32, k as u32, dp_tiles, sk_ctas, cfg.bm, gu_flags);
            let mut rprm: [*mut c_void; 10] = [
                &mut rp.0 as *mut _ as *mut c_void, &mut rp.1 as *mut _ as *mut c_void, &mut rp.2 as *mut _ as *mut c_void,
                &mut rp.3 as *mut _ as *mut c_void, &mut rp.4 as *mut _ as *mut c_void, &mut rp.5 as *mut _ as *mut c_void,
                &mut rp.6 as *mut _ as *mut c_void, &mut rp.7 as *mut _ as *mut c_void, &mut rp.8 as *mut _ as *mut c_void,
                &mut rp.9 as *mut _ as *mut c_void,
            ];
            api.check(unsafe {
                (api.cu_launch_kernel)(f_sk_red_gu, sk_ctas - 1, 1, 1, 256, 1, 1, 0, ptr::null_mut(), rprm.as_mut_ptr(), ptr::null_mut())
            }, "sk_red").unwrap();
            (dl_f32(d_sk_f32, m * n), dl_bytes(d_sk_q8, q8_total))
        };

        let (sk_f32_1, sk_q8_1) = run_sk_once();
        let (sk_f32_2, sk_q8_2) = run_sk_once();
        assert_eq!(sk_f32_1, sk_f32_2, "Stream-K replay f32 must be bit-identical (M={},N={},K={})", m, n, k);
        assert_eq!(sk_q8_1, sk_q8_2, "Stream-K replay q8+scales must be bit-identical (M={},N={},K={})", m, n, k);

        let cos = cosine(&sk_f32_1, &ref_f32);
        let diff = max_diff(&sk_f32_1, &ref_f32);
        let ref_max = ref_f32.iter().fold(1.0f32, |a, &v| a.max(v.abs()));
        let rel = diff / ref_max;
        eprintln!(
            "  Stream-K (M={:3}, N={:4}, K={:4}, m64=true, fwht={}): dp={}, sk={}, cos={:.7}, max|Δ|={:.6} (rel={:.3e})",
            m, n, k, fwht, dp_tiles, sk_ctas, cos, diff, rel
        );
        assert!(cos >= 0.99999, "Stream-K vs non-SK cos={} (M={},N={},K={})", cos, m, n, k);
        assert!(rel < 1e-5, "Stream-K vs non-SK rel={} abs={} (M={},N={},K={})", rel, diff, m, n, k);
        (sk_f32_1, ref_f32, sk_q8_1)
    };

    // Tail-wave shapes for Harrier (d=1024/N=3072) & Qwen3-4B (d=2560/N=9728) at 32t & 512t + heavy split shape
    let _ = launch_sk_case(&mut g, 32, 384, 512, false);
    let _ = launch_sk_case(&mut g, 32, 3072, 1024, true);
    let _ = launch_sk_case(&mut g, 32, 2560, 512, false);
    let _ = launch_sk_case(&mut g, 512, 512, 512, true);
    let _ = launch_sk_case(&mut g, 512, 3072, 1024, false);
    let _ = launch_sk_case(&mut g, 512, 9728, 512, true);

    // 3b. n64 SwiGLU (m64n64 & m32n64) + 2D gelu_quant_i8 (identity mode) parity & determinism
    let deq_out_q8 = |q8: &[u8], m: usize, n: usize, gsize: usize| -> Vec<f32> {
        let out_q_bytes = (m * n).div_ceil(256) * 256;
        let ng = n / gsize;
        let mut out = vec![0f32; m * n];
        for r in 0..m {
            for g_idx in 0..ng {
                let sc_off = out_q_bytes + (r * ng + g_idx) * 4;
                let sc = f32::from_le_bytes(q8[sc_off..sc_off + 4].try_into().unwrap());
                for kk in 0..gsize {
                    let idx = r * n + g_idx * gsize + kk;
                    out[idx] = (q8[idx] as i8 as f32) * sc;
                }
            }
        }
        out
    };
    let launch_n64_gelu_case = |g: &mut G, m: usize, n: usize, k: usize, use_m64: bool, fwht: bool, g32: bool, twin: bool| {
        let cfg = if use_m64 { GEMM_GATE_UP_SWIGLU_TC_M64N64_CFG } else { GEMM_GATE_UP_SWIGLU_TC_M32N64_CFG };
        let ref_cfg = GEMM_GATE_UP_SWIGLU_TC_M64_CFG;
        let f_n64 = if use_m64 { f_gu_m64n64 } else { f_gu_m32n64 };
        let f_ref = f_gu_m64;

        let (x_raw, _, _) = make_x_g128(m, k, 11);
        let (wg_raw, _, _) = make_g128_w(n, k, 17);
        let (wu_raw, _, _) = make_g128_w(n, k, 31);
        let d_x = alloc_up(g, &x_raw);
        let (d_wg, d_wu) = if twin {
            let mut twin_raw = vec![0u8; wg_raw.len() + wu_raw.len()];
            for (i, (cg, cu)) in wg_raw.chunks_exact(2080).zip(wu_raw.chunks_exact(2080)).enumerate() {
                twin_raw[i * 4160..i * 4160 + 2080].copy_from_slice(cg);
                twin_raw[i * 4160 + 2080..i * 4160 + 4160].copy_from_slice(cu);
            }
            (alloc_up(g, &twin_raw), 0u64)
        } else {
            (alloc_up(g, &wg_raw), alloc_up(g, &wu_raw))
        };

        let out_gsize = if g32 && !fwht { 32usize } else { 128usize };
        let out_q_bytes = (m * n).div_ceil(256) * 256;
        let q8_total = out_q_bytes + m * (n / out_gsize) * 4;
        let d_ref_f32 = alloc_zero(g, m * n * 4);
        let d_ref_q8 = alloc_zero(g, q8_total);
        let d_n64_f32 = alloc_zero(g, m * n * 4);
        let d_n64_q8 = alloc_zero(g, q8_total);

        let mut ref_flags = 4u32 | 8u32 | if twin { 128u32 } else { 64u32 };
        if fwht {
            ref_flags |= 4096u32;
        }
        if g32 {
            ref_flags |= 2048u32;
        }
        let n64_flags = (ref_flags & !(4u32 | 2048u32 | 4096u32)) | 8u32;
        let mut q_flags = 2u32;
        if g32 {
            q_flags |= 2048u32;
        }
        if fwht {
            q_flags |= 4096u32;
        }

        {
            let gx_ref = (n as u32).div_ceil(ref_cfg.bn);
            let gy_ref = (m as u32).div_ceil(ref_cfg.bm);
            let smem_ref = geru_rt::gpu::ptx_kernels::gemm_tc_dyn_smem_bytes_for_profile(&ref_cfg, &arch_prof, true);
            configure_cuda_dyn_smem(&api, f_ref, smem_ref);
            let launch_ref = |flags_r: u32| {
                let mut p = (d_wg, d_wu, d_x, d_ref_f32, d_ref_q8, m as u32, n as u32, k as u32, flags_r);
                let mut prm: [*mut c_void; 9] = [
                    &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
                    &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
                    &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void, &mut p.8 as *mut _ as *mut c_void,
                ];
                api.check(unsafe {
                    (api.cu_launch_kernel)(f_ref, gx_ref, gy_ref, 1, ref_cfg.threads(), 1, 1, smem_ref, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut())
                }, "n64_ref").unwrap();
            };
            if fwht {
                // When fwht=true, f_ref with fwht+wf32 writes post-FWHT f32; collect q8 with fwht and pre-FWHT f32 separately.
                launch_ref(ref_flags & !8u32);
                launch_ref(n64_flags);
            } else {
                launch_ref(ref_flags);
            }
        }
        let ref_f32 = dl_f32(d_ref_f32, m * n);
        let ref_q8 = dl_bytes(d_ref_q8, q8_total);

        let gx_n64 = (n as u32).div_ceil(cfg.bn);
        let gy_n64 = (m as u32).div_ceil(cfg.bm);
        let gq_gx = (((n / out_gsize) as u32).div_ceil(8)).max(1);
        let run_n64_once = || -> (Vec<f32>, Vec<u8>) {
            zero_buf(d_n64_f32, m * n * 4);
            zero_buf(d_n64_q8, q8_total);
            let mut p = (d_wg, d_wu, d_x, d_n64_f32, d_n64_q8, m as u32, n as u32, k as u32, n64_flags);
            let mut prm: [*mut c_void; 9] = [
                &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void, &mut p.8 as *mut _ as *mut c_void,
            ];
            api.check(unsafe {
                (api.cu_launch_kernel)(f_n64, gx_n64, gy_n64, 1, cfg.threads(), 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut())
            }, "n64_gemm").unwrap();
            let mut qp = (d_n64_f32, d_n64_q8, m as u32, n as u32, q_flags);
            let mut qprm: [*mut c_void; 5] = [
                &mut qp.0 as *mut _ as *mut c_void, &mut qp.1 as *mut _ as *mut c_void, &mut qp.2 as *mut _ as *mut c_void,
                &mut qp.3 as *mut _ as *mut c_void, &mut qp.4 as *mut _ as *mut c_void,
            ];
            api.check(unsafe {
                (api.cu_launch_kernel)(f_gelu_quant_i8, gq_gx, m as u32, 1, 256, 1, 1, 0, ptr::null_mut(), qprm.as_mut_ptr(), ptr::null_mut())
            }, "n64_gq").unwrap();
            (dl_f32(d_n64_f32, m * n), dl_bytes(d_n64_q8, q8_total))
        };

        let (n64_f32_1, n64_q8_1) = run_n64_once();
        let (n64_f32_2, n64_q8_2) = run_n64_once();
        assert_eq!(n64_f32_1, n64_f32_2, "n64 SwiGLU replay f32 must be bit-identical (M={},N={},K={})", m, n, k);
        assert_eq!(n64_q8_1, n64_q8_2, "n64 SwiGLU+2D gelu_quant_i8 replay q8 must be bit-identical (M={},N={},K={})", m, n, k);

        let cos_f32 = cosine(&n64_f32_1, &ref_f32);
        let diff_f32 = max_diff(&n64_f32_1, &ref_f32);
        let ref_max = ref_f32.iter().fold(1.0f32, |a, &v| a.max(v.abs()));
        let rel_f32 = diff_f32 / ref_max;
        let deq_ref = deq_out_q8(&ref_q8, m, n, out_gsize);
        let deq_n64 = deq_out_q8(&n64_q8_1, m, n, out_gsize);
        let cos_q8 = cosine(&deq_n64, &deq_ref);
        eprintln!(
            "  n64+gq (M={:3}, N={:4}, K={:4}, m64={}, fwht={}, g32={}, twin={}): cos_f32={:.7} (rel={:.3e}), cos_q8={:.7}",
            m, n, k, use_m64, fwht, g32, twin, cos_f32, rel_f32, cos_q8
        );
        assert!(cos_f32 >= 0.99999, "n64 f32 cos={} (M={},N={},K={})", cos_f32, m, n, k);
        assert!(rel_f32 < 1e-5, "n64 f32 rel={} abs={} (M={},N={},K={})", rel_f32, diff_f32, m, n, k);
        assert!(cos_q8 >= 0.9999, "n64+gq q8 deq cos={} (M={},N={},K={})", cos_q8, m, n, k);
    };
    launch_n64_gelu_case(&mut g, 96, 3072, 512, true, true, false, false);
    launch_n64_gelu_case(&mut g, 96, 3072, 512, true, true, false, true);
    launch_n64_gelu_case(&mut g, 96, 256, 512, true, false, false, false);
    launch_n64_gelu_case(&mut g, 96, 384, 512, true, false, true, false);
    launch_n64_gelu_case(&mut g, 32, 3072, 512, false, true, false, false);
    launch_n64_gelu_case(&mut g, 32, 3072, 512, false, true, false, true);
    launch_n64_gelu_case(&mut g, 32, 384, 512, false, false, true, false);

    // 4. L-1 M=1..4 vectorized DP4A GEMVs (gemv_i8_dp4a_v4, gemv_qkv_i8_dp4a_v4, gemv_gate_up_swiglu_i8_dp4a_v4)
    for &mv in &[1usize, 3usize] {
        let (n_gv, k_gv) = (256usize, 512usize);
        let (x_raw, xq, xsc) = make_x_g128(mv, k_gv, 41 + mv);
        let d_x = alloc_up(&mut g, &x_raw);

        // 4a. gemv_i8_dp4a_v4 (GpuTcI8Row & GpuTcI8Group128, split_k=1 and split_k=4)
        let (w_g128_raw, w_g128_i8, w_g128_sc) = make_g128_w(n_gv, k_gv, 53);
        let bias: Vec<f32> = (0..n_gv).map(|i| ((i % 13) as f32 - 6.0) * 0.025).collect();
        let res0: Vec<f32> = (0..mv * n_gv).map(|i| ((i % 17) as f32 - 8.0) * 0.03).collect();
        let d_wg128 = alloc_up(&mut g, &w_g128_raw);
        let d_bias = alloc_up(&mut g, &bias.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let d_out1 = alloc_up(&mut g, &res0.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let d_out4 = alloc_up(&mut g, &res0.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let d_part = alloc_zero(&mut g, 4 * mv * n_gv * 4);
        let mut ref_gemv = vec![0f32; mv * n_gv];
        for r in 0..mv {
            for c in 0..n_gv {
                let mut acc = 0f32;
                for g_idx in 0..(k_gv / 128) {
                    let mut dot = 0i32;
                    for kk in 0..128 {
                        dot += (xq[r * k_gv + g_idx * 128 + kk] as i32) * (w_g128_i8[c * k_gv + g_idx * 128 + kk] as i32);
                    }
                    acc += (dot as f32) * xsc[r * (k_gv / 128) + g_idx] * w_g128_sc[c * (k_gv / 128) + g_idx];
                }
                ref_gemv[r * n_gv + c] = res0[r * n_gv + c] + acc + bias[c];
            }
        }
        {
            let mut p = (d_wg128, d_x, d_bias, d_out1, mv as u32, n_gv as u32, k_gv as u32, 18u32, 0u64); // add_res(2)|g128(16)
            let mut prm: [*mut c_void; 9] = [
                &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void, &mut p.8 as *mut _ as *mut c_void,
            ];
            api.check(unsafe {
                (api.cu_launch_kernel)(f_gv4, (n_gv / 16) as u32, 1, 1, 64, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut())
            }, "gv4_sk1").unwrap();
        }
        {
            let mut p = (d_wg128, d_x, 0u64, d_part, mv as u32, n_gv as u32, k_gv as u32, 16u32, 0u64);
            let mut prm: [*mut c_void; 9] = [
                &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void, &mut p.8 as *mut _ as *mut c_void,
            ];
            api.check(unsafe {
                (api.cu_launch_kernel)(f_gv4, (n_gv / 16) as u32, 1, 4, 64, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut())
            }, "gv4_sk4").unwrap();
            let mut rp = (d_part, d_bias, d_out4, 0u64, 0u64, 0u64, mv as u32, n_gv as u32, 4u32, 1e-6f32, 1u32);
            let mut rprm: [*mut c_void; 11] = [
                &mut rp.0 as *mut _ as *mut c_void, &mut rp.1 as *mut _ as *mut c_void, &mut rp.2 as *mut _ as *mut c_void,
                &mut rp.3 as *mut _ as *mut c_void, &mut rp.4 as *mut _ as *mut c_void, &mut rp.5 as *mut _ as *mut c_void,
                &mut rp.6 as *mut _ as *mut c_void, &mut rp.7 as *mut _ as *mut c_void, &mut rp.8 as *mut _ as *mut c_void,
                &mut rp.9 as *mut _ as *mut c_void, &mut rp.10 as *mut _ as *mut c_void,
            ];
            api.check(unsafe {
                (api.cu_launch_kernel)(f_red_rmsnorm, mv as u32, 1, 1, 256, 1, 1, 0, ptr::null_mut(), rprm.as_mut_ptr(), ptr::null_mut())
            }, "gv4_red").unwrap();
        }
        let got1 = dl_f32(d_out1, mv * n_gv);
        let got4 = dl_f32(d_out4, mv * n_gv);
        assert!(max_diff(&got1, &ref_gemv) < 1e-4, "gemv_i8_dp4a_v4 M={} sk=1 err={}", mv, max_diff(&got1, &ref_gemv));
        assert!(max_diff(&got4, &ref_gemv) < 1e-4, "gemv_i8_dp4a_v4 M={} sk=4 err={}", mv, max_diff(&got4, &ref_gemv));

        // 4b. gemv_qkv_i8_dp4a_v4 (GpuTcI8Row)
        let (nq, nk, nv) = (256usize, 128usize, 128usize);
        let (wq_raw, wq_i8, wq_sc) = make_row_w(nq, k_gv, 61);
        let (wk_raw, wk_i8, wk_sc) = make_row_w(nk, k_gv, 67);
        let (wv_raw, wv_i8, wv_sc) = make_row_w(nv, k_gv, 71);
        let d_wq = alloc_up(&mut g, &wq_raw);
        let d_wk = alloc_up(&mut g, &wk_raw);
        let d_wv = alloc_up(&mut g, &wv_raw);
        let d_oq = alloc_zero(&mut g, mv * nq * 4);
        let d_ok = alloc_zero(&mut g, mv * nk * 4);
        let d_ov = alloc_zero(&mut g, mv * nv * 4);
        let qkv_gx = ((nq / 16) + (nk / 16) + (nv / 16)) as u32;
        {
            let mut p = (d_wq, d_wk, d_wv, d_x, 0u64, 0u64, 0u64, d_oq, d_ok, d_ov, mv as u32, nq as u32, nk as u32, nv as u32, k_gv as u32, 2u32);
            let mut prm: [*mut c_void; 16] = [
                &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void, &mut p.8 as *mut _ as *mut c_void,
                &mut p.9 as *mut _ as *mut c_void, &mut p.10 as *mut _ as *mut c_void, &mut p.11 as *mut _ as *mut c_void,
                &mut p.12 as *mut _ as *mut c_void, &mut p.13 as *mut _ as *mut c_void, &mut p.14 as *mut _ as *mut c_void,
                &mut p.15 as *mut _ as *mut c_void,
            ];
            api.check(unsafe {
                (api.cu_launch_kernel)(f_gqkv4, qkv_gx, 1, 1, 64, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut())
            }, "gqkv4").unwrap();
        }
        let gq = dl_f32(d_oq, mv * nq);
        let gk = dl_f32(d_ok, mv * nk);
        let gv = dl_f32(d_ov, mv * nv);
        for &(got, wi8, wsc, np) in &[(&gq, &wq_i8, &wq_sc, nq), (&gk, &wk_i8, &wk_sc, nk), (&gv, &wv_i8, &wv_sc, nv)] {
            for r in 0..mv {
                for c in 0..np {
                    let mut acc = 0f32;
                    for g_idx in 0..(k_gv / 128) {
                        let mut dot = 0i32;
                        for kk in 0..128 {
                            dot += (xq[r * k_gv + g_idx * 128 + kk] as i32) * (wi8[c * k_gv + g_idx * 128 + kk] as i32);
                        }
                        acc += (dot as f32) * xsc[r * (k_gv / 128) + g_idx];
                    }
                    let d = (got[r * np + c] - acc * wsc[c]).abs();
                    assert!(d < 1e-4, "gemv_qkv_i8_dp4a_v4 M={} diff={}", mv, d);
                }
            }
        }

        // 4c. gemv_gate_up_swiglu_i8_dp4a_v4 + splitk_reduce_swiglu_i8 (split_k=4 vs split_k=1)
        let (wg_raw, wg_i8, wg_sc) = make_g128_w(n_gv, k_gv, 79);
        let (wu_raw, wu_i8, wu_sc) = make_g128_w(n_gv, k_gv, 83);
        let d_wg = alloc_up(&mut g, &wg_raw);
        let d_wu = alloc_up(&mut g, &wu_raw);
        let d_pg = alloc_zero(&mut g, 4 * mv * n_gv * 4);
        let d_pu = alloc_zero(&mut g, 4 * mv * n_gv * 4);
        let d_out_f32 = alloc_zero(&mut g, mv * n_gv * 4);
        let q8_bytes = (mv * n_gv).div_ceil(256) * 256 + mv * (n_gv / 128) * 4;
        let d_out_q8 = alloc_zero(&mut g, q8_bytes);
        let gu_v4_flags = 4u32 | 8u32 | 64u32; // write_i8 | write_f32 | g128
        {
            let mut p = (d_wg, d_wu, d_x, d_pg, d_pu, mv as u32, n_gv as u32, k_gv as u32, gu_v4_flags);
            let mut prm: [*mut c_void; 9] = [
                &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void, &mut p.8 as *mut _ as *mut c_void,
            ];
            api.check(unsafe {
                (api.cu_launch_kernel)(f_ggu4, (n_gv / 16) as u32, 1, 4, 64, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut())
            }, "ggu4_sk4").unwrap();
            let mut rp = (d_pg, d_pu, d_out_f32, d_out_q8, mv as u32, n_gv as u32, 4u32, gu_v4_flags);
            let mut rprm: [*mut c_void; 8] = [
                &mut rp.0 as *mut _ as *mut c_void, &mut rp.1 as *mut _ as *mut c_void, &mut rp.2 as *mut _ as *mut c_void,
                &mut rp.3 as *mut _ as *mut c_void, &mut rp.4 as *mut _ as *mut c_void, &mut rp.5 as *mut _ as *mut c_void,
                &mut rp.6 as *mut _ as *mut c_void, &mut rp.7 as *mut _ as *mut c_void,
            ];
            api.check(unsafe {
                (api.cu_launch_kernel)(f_red_swiglu, (n_gv as u32).div_ceil(1024), mv as u32, 1, 256, 1, 1, 0, ptr::null_mut(), rprm.as_mut_ptr(), ptr::null_mut())
            }, "ggu4_red").unwrap();
        }
        let got_gu = dl_f32(d_out_f32, mv * n_gv);
        let mut ref_gu = vec![0f32; mv * n_gv];
        for r in 0..mv {
            for c in 0..n_gv {
                let (mut fg, mut fu) = (0f32, 0f32);
                for g_idx in 0..(k_gv / 128) {
                    let (mut dg, mut du) = (0i32, 0i32);
                    for kk in 0..128 {
                        let xv = xq[r * k_gv + g_idx * 128 + kk] as i32;
                        dg += xv * (wg_i8[c * k_gv + g_idx * 128 + kk] as i32);
                        du += xv * (wu_i8[c * k_gv + g_idx * 128 + kk] as i32);
                    }
                    let xs = xsc[r * (k_gv / 128) + g_idx];
                    fg += (dg as f32) * xs * wg_sc[c * (k_gv / 128) + g_idx];
                    fu += (du as f32) * xs * wu_sc[c * (k_gv / 128) + g_idx];
                }
                let silu = fg / (1.0 + (-fg).exp());
                ref_gu[r * n_gv + c] = silu * fu;
            }
        }
        let gu_err = max_diff(&got_gu, &ref_gu);
        let gu_max = ref_gu.iter().fold(1.0f32, |a, &v| a.max(v.abs()));
        let gu_rel = gu_err / gu_max;
        let gu_cos = cosine(&got_gu, &ref_gu);
        eprintln!("  GEMV_GU v4 M={}: cos={:.7}, max|Δ|={:.6} (rel={:.3e})", mv, gu_cos, gu_err, gu_rel);
        assert!(gu_cos >= 0.99999 && gu_rel < 1e-4, "gemv_gate_up_swiglu_i8_dp4a_v4 M={} cos={} rel={} abs={}", mv, gu_cos, gu_rel, gu_err);
    }

    // 5. Real standalone model end-to-end replay determinism + layers=all vs layers=8 bit-identity (M=1, 32, 512)
    drop(g);
    let mut tested_models = 0usize;
    let models_override = std::env::var_os("GERU_MODELS_DIR").map(std::path::PathBuf::from);
    for model_str in &[
        "benchmarks/models/harrier-oss-v1-0.6b.geru",
        "benchmarks/models/qwen3-embedding-4b-standalone.geru",
        "benchmarks/models/Qwen3-Embedding-4B.geru",
    ] {
        let local_path = Path::new(model_str);
        let alt_path = models_override
            .as_ref()
            .and_then(|d| local_path.file_name().map(|f| d.join(f)));
        let model_buf = if local_path.exists() {
            local_path.to_path_buf()
        } else if let Some(p) = alt_path.filter(|p| p.exists()) {
            p
        } else {
            continue;
        };
        let model_path = model_buf.as_path();
        tested_models += 1;
        let (t1, t32, t512) = {
            let eng = GeruEngine::open(
                model_path,
                EngineConfig {
                    num_threads: 2,
                    device: DevicePreference::Gpu,
                    ..Default::default()
                },
            )
            .unwrap();
            let base = eng.tokenizer.encode(
                "Instruct: Verify single-doc Stream-K & L-1 GEMV determinism.\nQuery: transformer embedding latency",
                false,
            );
            let t1 = vec![base[0]];
            let t32: Vec<u32> = (0..32).map(|i| base[i % base.len()]).collect();
            let t512: Vec<u32> = (0..512).map(|i| base[i % base.len()]).collect();
            (t1, t32, t512)
        };
        let run_eng = |max_vram_mb: Option<u64>| {
            let mut eng = GeruEngine::open(
                model_path,
                EngineConfig {
                    num_threads: 2,
                    max_vram_mb,
                    device: DevicePreference::Gpu,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(eng.active_backend(), "CUDA");
            let cap_8_mb = if max_vram_mb.is_none() {
                Some(compute_gpu_streaming_vram_cap_mb(&mut eng, 8, 2))
            } else {
                assert!(!eng.gpu_memory_stats().unwrap().is_resident);
                None
            };
            let e1_a = eng.embed_tokens(&t1, true).unwrap().0.fp32;
            let e1_b = eng.embed_tokens(&t1, true).unwrap().0.fp32;
            let e32_a = eng.embed_tokens(&t32, true).unwrap().0.fp32;
            let e32_b = eng.embed_tokens(&t32, true).unwrap().0.fp32;
            let e512_a = eng.embed_tokens(&t512, true).unwrap().0.fp32;
            let e512_b = eng.embed_tokens(&t512, true).unwrap().0.fp32;
            assert_eq!(max_diff(&e1_a, &e1_b), 0.0, "{} M=1 replay delta != 0", model_str);
            assert_eq!(max_diff(&e32_a, &e32_b), 0.0, "{} 32t replay delta != 0", model_str);
            assert_eq!(max_diff(&e512_a, &e512_b), 0.0, "{} 512t replay delta != 0", model_str);
            (e1_a, e32_a, e512_a, cap_8_mb)
        };
        let (all_1, all_32, all_512, cap_8_mb) = run_eng(None);
        let (l8_1, l8_32, l8_512, _) = run_eng(cap_8_mb);
        let (d1, d32, d512) = (max_diff(&all_1, &l8_1), max_diff(&all_32, &l8_32), max_diff(&all_512, &l8_512));
        eprintln!("  {} all vs 8 max |Δ|: M=1 {:.8}, 32t {:.8}, 512t {:.8}", model_str, d1, d32, d512);
        assert_eq!(d1, 0.0, "{} M=1 layers=all vs 8 max |Δ| != 0", model_str);
        assert_eq!(d32, 0.0, "{} 32t layers=all vs 8 max |Δ| != 0", model_str);
        assert_eq!(d512, 0.0, "{} 512t layers=all vs 8 max |Δ| != 0", model_str);
    }
    assert!(tested_models >= 1, "Expected at least one benchmark standalone .geru model");

    eprintln!("  Stream-K determinism, tail-wave coverage, L-1 GEMV v4, & %clock64 zero-spill checks passed cleanly!");
}

#[test]
fn test_cuda_qkv_prep_f16q_splitkv_and_pool_fusion() {
    use geru_rt::gpu::cuda_sys::{
        CudaApi, CUDA_SUCCESS, CU_CTX_SCHED_AUTO, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
        CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, CU_FUNC_ATTRIBUTE_NUM_REGS,
    };
    use geru_rt::gpu::ptx_kernels::{
        compile_ptx, flash_attn_tc_dyn_smem_bytes_for_profile, generate_full_ptx,
        CUDA_QKV_PREP_THREADS,
    };
    use geru_rt::quant::{f16_to_f32, f32_to_f16};
    use geru_rt::requant::fwht_128_f64_in_place;
    use std::ffi::c_void;
    use std::ptr;

    // 1. PTX generation check works regardless of backend (includes head-major split-KV entry points in default & clocked PTX).
    let ptx_sm89_def = compile_ptx(&geru_rt::gpu::ptx_kernels::CudaArchProfile::for_cc(8, 9), false);
    let ptx_sm89_clk = compile_ptx(&geru_rt::gpu::ptx_kernels::CudaArchProfile::for_cc(8, 9), true);
    let ptx_def_s = std::str::from_utf8(&ptx_sm89_def).unwrap();
    let ptx_clk_s = std::str::from_utf8(&ptx_sm89_clk).unwrap();
    assert!(ptx_clk_s.contains("p_clock_prof_ptr"), "Clocked PTX missing p_clock_prof_ptr");
    for entry in [
        "qkv_prep_hm_pack",
        "flash_attn_gqa_splitkv",
        "flash_attn_splitkv_reduce",
        "splitk_reduce_pool_norm_l2",
    ] {
        assert!(ptx_def_s.contains(entry), "Default PTX missing {}", entry);
        assert!(ptx_clk_s.contains(entry), "Clocked PTX missing {}", entry);
    }

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    let ctx_global = match geru_rt::gpu::cuda_backend::CudaContext::global() {
        Ok(c) if !want_vulkan => c,
        _ => {
            eprintln!("  QKV/FA PTX checks OK (skipping live CUDA execution under Vulkan or no CUDA GPU)");
            return;
        }
    };

    // 2. Zero-spill & MAX_THREADS_PER_BLOCK audit on ALL default and %clock64 PTX kernels.
    let qkv_fa_min_threads: &[(&str, i32)] = &[
        ("qkv_prep_hm_pack", CUDA_QKV_PREP_THREADS as i32),
        ("flash_attn_gqa_splitkv", 128),
        ("flash_attn_splitkv_reduce", 32),
        ("splitk_reduce_pool_norm_l2", 256),
        ("flash_attn_gqa", 128),
        ("flash_attn_gqa_tc_d64", 128),
        ("flash_attn_gqa_tc_d128", 128),
    ];
    for &(name, _need_thr) in qkv_fa_min_threads {
        let st = ctx_global
            .isa_stats()
            .iter()
            .find(|s| s.pipeline_name == name)
            .unwrap_or_else(|| panic!("Missing QKV/FA pipeline `{}` in CudaContext::isa_stats", name));
        assert_eq!(st.local_spill_bytes, Some(0), "Default `{}` spilled {:?}", name, st.local_spill_bytes);
    }
    for st in ctx_global.isa_stats() {
        assert_eq!(st.local_spill_bytes, Some(0), "Default kernel `{}` spilled!", st.pipeline_name);
    }

    let api = CudaApi::load().unwrap();
    api.check(unsafe { (api.cu_init)(0) }, "cuInit").unwrap();
    let mut dev = 0;
    api.check(unsafe { (api.cu_device_get)(&mut dev, 0) }, "cuDeviceGet").unwrap();
    let cc_maj = api.device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).unwrap();
    let cc_min = api.device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).unwrap();
    let mut cu_ctx = ptr::null_mut();
    api.check(unsafe { (api.cu_ctx_create)(&mut cu_ctx, CU_CTX_SCHED_AUTO, dev) }, "cuCtxCreate").unwrap();

    struct CudaTestHandles<'a> {
        api: &'a CudaApi,
        ctx: geru_rt::gpu::cuda_sys::CUcontext,
        m_def: geru_rt::gpu::cuda_sys::CUmodule,
        m_clk: geru_rt::gpu::cuda_sys::CUmodule,
        allocs: Vec<u64>,
    }
    impl<'a> Drop for CudaTestHandles<'a> {
        fn drop(&mut self) {
            unsafe {
                for p in self.allocs.drain(..) {
                    if p != 0 {
                        let _ = (self.api.cu_mem_free)(p);
                    }
                }
                if !self.m_def.is_null() {
                    let _ = (self.api.cu_module_unload)(self.m_def);
                }
                if !self.m_clk.is_null() {
                    let _ = (self.api.cu_module_unload)(self.m_clk);
                }
                if !self.ctx.is_null() {
                    let _ = (self.api.cu_ctx_destroy)(self.ctx);
                }
            }
        }
    }
    let mut g = CudaTestHandles {
        api: &api,
        ctx: cu_ctx,
        m_def: ptr::null_mut(),
        m_clk: ptr::null_mut(),
        allocs: Vec::new(),
    };
    let arch_prof = geru_rt::gpu::ptx_kernels::CudaArchProfile::for_cc(cc_maj, cc_min);
    let ptx_def = generate_full_ptx(&arch_prof);
    let ptx_clk = compile_ptx(&arch_prof, true);
    let (m_def, _, err_def) = api.load_ptx_module(&ptx_def).unwrap();
    g.m_def = m_def;
    assert!(err_def.is_empty(), "Default PTX JIT error: {}", err_def);
    let (m_clk, _, err_clk) = api.load_ptx_module(&ptx_clk).unwrap();
    g.m_clk = m_clk;
    assert!(err_clk.is_empty(), "Clocked PTX JIT error: {}", err_clk);

    let get_fn_checked = |m: geru_rt::gpu::cuda_sys::CUmodule, name: &str, min_thr: i32| {
        let cname = std::ffi::CString::new(name).unwrap();
        let mut func = ptr::null_mut();
        let rc = unsafe { (api.cu_module_get_function)(&mut func, m, cname.as_ptr()) };
        assert_eq!(rc, CUDA_SUCCESS, "Missing function {}", name);
        let regs = api.func_attribute(func, CU_FUNC_ATTRIBUTE_NUM_REGS).unwrap();
        let spill = api.func_attribute(func, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES).unwrap();
        let max_thr = api.func_attribute(func, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK).unwrap();
        assert_eq!(spill, 0, "`{}` spilled {} bytes", name, spill);
        assert!(max_thr >= min_thr, "`{}` max_thr={} < {}", name, max_thr, min_thr);
        eprintln!("  {:34} regs={:3} spill={} max_thr={}", name, regs, spill, max_thr);
        func
    };

    let f_prep = get_fn_checked(m_def, "qkv_prep_hm_pack", CUDA_QKV_PREP_THREADS as i32);
    let f_fa_split = get_fn_checked(m_def, "flash_attn_gqa_splitkv", 128);
    let f_fa_reduce = get_fn_checked(m_def, "flash_attn_splitkv_reduce", 32);
    let f_sk_pool = get_fn_checked(m_def, "splitk_reduce_pool_norm_l2", 256);
    let f_fa_scalar = get_fn_checked(m_def, "flash_attn_gqa", 128);
    let f_fa_tc_d64 = get_fn_checked(m_def, "flash_attn_gqa_tc_d64", 128);
    let f_fa_tc_d128 = get_fn_checked(m_def, "flash_attn_gqa_tc_d128", 128);
    for &(name, need_thr) in qkv_fa_min_threads {
        let _ = get_fn_checked(m_clk, name, need_thr);
    }

    let alloc_up = |g: &mut CudaTestHandles, bytes: &[u8]| -> u64 {
        let mut d = 0u64;
        api.check(unsafe { (api.cu_mem_alloc)(&mut d, bytes.len().max(256)) }, "alloc").unwrap();
        g.allocs.push(d);
        if !bytes.is_empty() {
            api.check(unsafe { (api.cu_memcpy_htod_async)(d, bytes.as_ptr() as *const c_void, bytes.len(), ptr::null_mut()) }, "h2d").unwrap();
        }
        d
    };
    let alloc_zero = |g: &mut CudaTestHandles, len: usize| -> u64 {
        let mut d = 0u64;
        api.check(unsafe { (api.cu_mem_alloc)(&mut d, len.max(256)) }, "allocz").unwrap();
        g.allocs.push(d);
        api.check(unsafe { (api.cu_memset_d32_async)(d, 0, len.max(4).div_ceil(4), ptr::null_mut()) }, "zero").unwrap();
        d
    };
    let dl_bytes = |d: u64, len: usize| -> Vec<u8> {
        let mut out = vec![0u8; len];
        api.check(unsafe { (api.cu_memcpy_dtoh_async)(out.as_mut_ptr() as *mut c_void, d, len, ptr::null_mut()) }, "d2h").unwrap();
        api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "sync").unwrap();
        out
    };
    let dl_f32 = |d: u64, n: usize| -> Vec<f32> {
        dl_bytes(d, n * 4)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let dl_f16_as_f32 = |d: u64, n: usize| -> Vec<f32> {
        dl_bytes(d, n * 2)
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
            .collect()
    };
    let to_f32_bytes = |s: &[f32]| -> Vec<u8> { s.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let to_u32_bytes = |s: &[u32]| -> Vec<u8> { s.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let cos_f32 = |a: &[f32], b: &[f32]| -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xf, yf) = (f64::from(x), f64::from(y));
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-18)
    };
    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    };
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
    let cpu_rmsnorm_neox = |x: &[f32], gam: Option<&[f32]>, cos_t: &[f32], sin_t: &[f32], pos: usize, hd: usize, eps: f32| -> Vec<f32> {
        let mut v = x.to_vec();
        if let Some(gm) = gam {
            let ss: f32 = v.iter().map(|z| z * z).sum::<f32>() / (hd as f32);
            let inv = 1.0f32 / (ss + eps).sqrt();
            for d in 0..hd {
                v[d] = v[d] * inv * gm[d];
            }
        }
        let half = hd / 2;
        let mut out = vec![0.0f32; hd];
        for i in 0..half {
            let c = cos_t[pos * half + i];
            let s = sin_t[pos * half + i];
            let x0 = v[i];
            let x1 = v[half + i];
            out[i] = x0 * c - x1 * s;
            out[half + i] = x1 * c + x0 * s;
        }
        out
    };

    // 3. `qkv_prep_hm_pack` (split_k=1 & split_k=4, factor_l0 tok_to_unique expand, d=64 & d=128)
    //    followed directly by `flash_attn_gqa` / `flash_attn_gqa_tc_{d64,d128}` reading native f16 Q (`flags | 512`).
    for &(m_in, m_out, hq, hkv, hd, split_k, use_tu) in &[
        (19usize, 19usize, 8usize, 4usize, 64usize, 4usize, false),
        (7usize, 19usize, 8usize, 2usize, 128usize, 1usize, true),
    ] {
        let eps = 1e-6f32;
        let half = hd / 2;
        let max_seq = 64usize;
        let pos_off = 5usize;
        let kv_off = 3usize;
        let kv_stride = 48usize;
        let nq = hq * hd;
        let nkv = hkv * hd;
        let q_in: Vec<f32> = (0..split_k * m_in * nq).map(|i| (((i * 19) % 53) as f32 - 26.0) * 0.03).collect();
        let k_in: Vec<f32> = (0..split_k * m_in * nkv).map(|i| (((i * 23) % 47) as f32 - 23.0) * 0.03).collect();
        let v_in: Vec<f32> = (0..split_k * m_in * nkv).map(|i| (((i * 29) % 61) as f32 - 30.0) * 0.03).collect();
        let bq: Vec<f32> = (0..nq).map(|i| (((i * 7) % 19) as f32 - 9.0) * 0.02).collect();
        let bk: Vec<f32> = (0..nkv).map(|i| (((i * 11) % 23) as f32 - 11.0) * 0.02).collect();
        let bv: Vec<f32> = (0..nkv).map(|i| (((i * 13) % 29) as f32 - 14.0) * 0.02).collect();
        let qn: Vec<f32> = (0..hd).map(|i| 0.85 + (i % 9) as f32 * 0.03).collect();
        let kn: Vec<f32> = (0..hd).map(|i| 1.15 - (i % 7) as f32 * 0.03).collect();
        let mut cos_t = vec![0.0f32; max_seq * half];
        let mut sin_t = vec![0.0f32; max_seq * half];
        for p in 0..max_seq {
            for i in 0..half {
                let ang = (p as f32) * 10000.0f32.powf(-((2 * i) as f32) / (hd as f32));
                cos_t[p * half + i] = ang.cos();
                sin_t[p * half + i] = ang.sin();
            }
        }
        let tok_to_u: Vec<u32> = (0..m_out).map(|t| (t * 3) % m_in).map(|v| v as u32).collect();
        let q_pos: Vec<u32> = (0..m_out).map(|t| (t % 7) as u32).collect();

        let d_qi = alloc_up(&mut g, &to_f32_bytes(&q_in));
        let d_ki = alloc_up(&mut g, &to_f32_bytes(&k_in));
        let d_vi = alloc_up(&mut g, &to_f32_bytes(&v_in));
        let d_bq = alloc_up(&mut g, &to_f32_bytes(&bq));
        let d_bk = alloc_up(&mut g, &to_f32_bytes(&bk));
        let d_bv = alloc_up(&mut g, &to_f32_bytes(&bv));
        let d_qn = alloc_up(&mut g, &to_f32_bytes(&qn));
        let d_kn = alloc_up(&mut g, &to_f32_bytes(&kn));
        let d_cos = alloc_up(&mut g, &to_f32_bytes(&cos_t));
        let d_sin = alloc_up(&mut g, &to_f32_bytes(&sin_t));
        let d_qp = alloc_up(&mut g, &to_u32_bytes(&q_pos));
        let d_tu = if use_tu { alloc_up(&mut g, &to_u32_bytes(&tok_to_u)) } else { 0u64 };
        let d_qo_f16 = alloc_zero(&mut g, m_out * nq * 2);
        let d_khm = alloc_zero(&mut g, hkv * kv_stride * hd * 2);
        let d_vhm = alloc_zero(&mut g, hkv * kv_stride * hd * 2);

        let prep_flags = 1u32 | 4u32 | 64u32; // neox | write_kv_f16 | write_q_f16
        let prep_gx = ((hq + 2 * hkv) as u32).div_ceil(8);
        let mut pp = (
            d_qi, d_ki, d_vi, d_bq, d_bk, d_bv, d_qo_f16, d_khm, d_vhm,
            d_qn, d_kn, d_cos, d_sin, d_qp, d_tu,
            m_out as u32, hq as u32, hkv as u32, hd as u32,
            kv_stride as u32, kv_off as u32, pos_off as u32, split_k as u32, m_in as u32,
            eps, prep_flags,
        );
        let mut prm: [*mut c_void; 26] = [
            &mut pp.0 as *mut _ as *mut c_void, &mut pp.1 as *mut _ as *mut c_void,
            &mut pp.2 as *mut _ as *mut c_void, &mut pp.3 as *mut _ as *mut c_void,
            &mut pp.4 as *mut _ as *mut c_void, &mut pp.5 as *mut _ as *mut c_void,
            &mut pp.6 as *mut _ as *mut c_void, &mut pp.7 as *mut _ as *mut c_void,
            &mut pp.8 as *mut _ as *mut c_void, &mut pp.9 as *mut _ as *mut c_void,
            &mut pp.10 as *mut _ as *mut c_void, &mut pp.11 as *mut _ as *mut c_void,
            &mut pp.12 as *mut _ as *mut c_void, &mut pp.13 as *mut _ as *mut c_void,
            &mut pp.14 as *mut _ as *mut c_void, &mut pp.15 as *mut _ as *mut c_void,
            &mut pp.16 as *mut _ as *mut c_void, &mut pp.17 as *mut _ as *mut c_void,
            &mut pp.18 as *mut _ as *mut c_void, &mut pp.19 as *mut _ as *mut c_void,
            &mut pp.20 as *mut _ as *mut c_void, &mut pp.21 as *mut _ as *mut c_void,
            &mut pp.22 as *mut _ as *mut c_void, &mut pp.23 as *mut _ as *mut c_void,
            &mut pp.24 as *mut _ as *mut c_void, &mut pp.25 as *mut _ as *mut c_void,
        ];
        api.check(
            unsafe { (api.cu_launch_kernel)(f_prep, prep_gx, m_out as u32, 1, CUDA_QKV_PREP_THREADS, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) },
            "qkv_prep_hm_pack",
        )
        .unwrap();

        let gpu_q = dl_f16_as_f32(d_qo_f16, m_out * nq);
        let gpu_k = dl_f16_as_f32(d_khm, hkv * kv_stride * hd);
        let gpu_v = dl_f16_as_f32(d_vhm, hkv * kv_stride * hd);
        let mut ref_q = vec![0.0f32; m_out * nq];
        let mut ref_k = vec![0.0f32; hkv * m_out * hd];
        let mut ref_v = vec![0.0f32; hkv * m_out * hd];
        for tok in 0..m_out {
            let src_t = if use_tu { tok_to_u[tok] as usize } else { tok };
            let rpos = (q_pos[tok] as usize) + pos_off;
            for h in 0..hq {
                let mut vec_h = vec![0.0f32; hd];
                for d in 0..hd {
                    let mut sum = bq[h * hd + d];
                    for s in 0..split_k {
                        sum += q_in[(s * m_in + src_t) * nq + h * hd + d];
                    }
                    vec_h[d] = sum;
                }
                let out_h = cpu_rmsnorm_neox(&vec_h, Some(&qn), &cos_t, &sin_t, rpos, hd, eps);
                for d in 0..hd {
                    ref_q[(tok * hq + h) * hd + d] = f16_to_f32(f32_to_f16(out_h[d]));
                }
            }
            for kvh in 0..hkv {
                let mut kh = vec![0.0f32; hd];
                let mut vh = vec![0.0f32; hd];
                for d in 0..hd {
                    let mut sk = bk[kvh * hd + d];
                    let mut sv = bv[kvh * hd + d];
                    for s in 0..split_k {
                        sk += k_in[(s * m_in + src_t) * nkv + kvh * hd + d];
                        sv += v_in[(s * m_in + src_t) * nkv + kvh * hd + d];
                    }
                    kh[d] = sk;
                    vh[d] = sv;
                }
                let k_out = cpu_rmsnorm_neox(&kh, Some(&kn), &cos_t, &sin_t, rpos, hd, eps);
                for d in 0..hd {
                    ref_k[(kvh * m_out + tok) * hd + d] = f16_to_f32(f32_to_f16(k_out[d]));
                    ref_v[(kvh * m_out + tok) * hd + d] = f16_to_f32(f32_to_f16(vh[d]));
                }
            }
        }
        assert!(cos_f32(&ref_q, &gpu_q) >= 0.99999);
        assert!(max_diff(&ref_q, &gpu_q) <= 2e-3);
        let mut gpu_k_slice = Vec::with_capacity(hkv * m_out * hd);
        let mut gpu_v_slice = Vec::with_capacity(hkv * m_out * hd);
        for kvh in 0..hkv {
            for tok in 0..m_out {
                let idx = (kvh * kv_stride + kv_off + tok) * hd;
                gpu_k_slice.extend_from_slice(&gpu_k[idx..idx + hd]);
                gpu_v_slice.extend_from_slice(&gpu_v[idx..idx + hd]);
            }
        }
        assert!(cos_f32(&ref_k, &gpu_k_slice) >= 0.99999);
        assert!(cos_f32(&ref_v, &gpu_v_slice) >= 0.99999);

        // Now run both scalar `flash_attn_gqa` and TC `flash_attn_gqa_tc_{d64,d128}` directly with native f16 Q (`flags | 512`).
        let kv_off_bytes = kv_off * hd * 2;
        let gqa = hq / hkv;
        let gqa_bit = if gqa == 4 { 8u32 } else if gqa == 2 { 4u32 } else { 0u32 };
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut ref_fa = vec![0.0f32; m_out * nq];
        for tok in 0..m_out {
            for h in 0..hq {
                let kvh = h / gqa;
                let mut scores = vec![f32::NEG_INFINITY; tok + 1];
                let mut mx = f32::NEG_INFINITY;
                for c in 0..=tok {
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += ref_q[(tok * hq + h) * hd + d] * ref_k[(kvh * m_out + c) * hd + d];
                    }
                    let s = dot * scale;
                    scores[c] = s;
                    mx = mx.max(s);
                }
                let sum: f32 = scores.iter().map(|s| (s - mx).exp()).sum();
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for c in 0..=tok {
                        acc += ((scores[c] - mx).exp() / sum) * ref_v[(kvh * m_out + c) * hd + d];
                    }
                    ref_fa[(tok * hq + h) * hd + d] = acc;
                }
            }
        }
        let d_fa_f32 = alloc_zero(&mut g, m_out * nq * 4);
        let d_fa_f16 = alloc_zero(&mut g, m_out * nq * 2);
        let q8_b = (m_out * nq).div_ceil(256) * 256;
        let d_fa_i8 = alloc_zero(&mut g, q8_b + m_out * hq * 4);
        // hd=128 supports i8_g128+fwht per-head; hd=64 writes F32 or F16 (128-element i8_g128 requires hd==128).
        let epilogue_modes: &[u8] = if hd == 128 { &[0, 2] } else { &[0, 1] }; // 0=f32, 1=f16, 2=i8_g128+fwht
        for use_tc in [false, true] {
            for &mode in epilogue_modes {
                let fa_flags = gqa_bit
                    | 32u32
                    | 512u32
                    | match mode {
                        1 => 16u32,
                        2 => 64u32 | 128u32,
                        _ => 1u32,
                    };
                let out_p = match mode {
                    1 => d_fa_f16,
                    2 => d_fa_i8,
                    _ => d_fa_f32,
                };
                if use_tc {
                    let mut pfa = (
                        d_qo_f16, d_khm + kv_off_bytes as u64, d_vhm + kv_off_bytes as u64,
                        out_p, 0u64, 0u64, 0u64,
                        m_out as u32, m_out as u32, kv_stride as u32, hq as u32, hkv as u32, hd as u32,
                        0u32, 0u32, scale, fa_flags,
                    );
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
                    let gy_tc = if gqa == 4 { (m_out as u32).div_ceil(16) } else if gqa == 2 { (m_out as u32).div_ceil(32) } else { (m_out as u32).div_ceil(64) };
                    let func = if hd == 128 { f_fa_tc_d128 } else { f_fa_tc_d64 };
                    let smem = flash_attn_tc_dyn_smem_bytes_for_profile(hd as u32, &arch_prof);
                    api.check(unsafe { (api.cu_launch_kernel)(func, hkv as u32, gy_tc, 1, 128, 1, 1, smem, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "fa_f16q").unwrap();
                } else {
                    let mut pfa = (
                        d_qo_f16, d_khm + kv_off_bytes as u64, d_vhm + kv_off_bytes as u64,
                        out_p, 0u64, 0u64, 0u64, 0u64,
                        m_out as u32, m_out as u32, kv_stride as u32, hq as u32, hkv as u32, hd as u32,
                        0u32, 0u32, scale, fa_flags,
                    );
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
                    let gy_sc = if gqa == 4 { m_out as u32 } else if gqa == 2 { (m_out as u32).div_ceil(2) } else { (m_out as u32).div_ceil(4) };
                    api.check(unsafe { (api.cu_launch_kernel)(f_fa_scalar, hkv as u32, gy_sc, 1, 128, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "fa_f16q").unwrap();
                }
                let (expected, got) = match mode {
                    2 => {
                        let mut exp_fwht = vec![0.0f32; m_out * nq];
                        for rh in 0..(m_out * hq) {
                            exp_fwht[rh * hd..(rh + 1) * hd].copy_from_slice(&fwht_row(&ref_fa[rh * hd..(rh + 1) * hd]));
                        }
                        let raw = dl_bytes(d_fa_i8, q8_b + m_out * hq * 4);
                        let mut got_i8 = vec![0.0f32; m_out * nq];
                        for rh in 0..(m_out * hq) {
                            let sc = f32::from_le_bytes(raw[q8_b + rh * 4..q8_b + rh * 4 + 4].try_into().unwrap());
                            for d in 0..hd {
                                got_i8[rh * hd + d] = (raw[rh * hd + d] as i8 as f32) * sc;
                            }
                        }
                        (exp_fwht, got_i8)
                    }
                    1 => (ref_fa.clone(), dl_f16_as_f32(d_fa_f16, m_out * nq)),
                    _ => (ref_fa.clone(), dl_f32(d_fa_f32, m_out * nq)),
                };
                let c = cos_f32(&expected, &got);
                assert!(c >= 0.999, "FA f16_q hd={} tc={} mode={} cos={}", hd, use_tc, mode, c);
            }
        }
    }

    // 5. `flash_attn_gqa_splitkv` + `flash_attn_splitkv_reduce` (M=1, kv_len=260, split_kv=4, Hq=8, Hkv=2, hd=128, q_is_f16)
    {
        let hq = 8usize;
        let hkv = 2usize;
        let gqa = hq / hkv;
        let hd = 128usize;
        let kv_len = 260usize;
        let split_kv = 4usize;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let q_f16: Vec<u16> = (0..hq * hd).map(|i| f32_to_f16((((i * 19) % 53) as f32 - 26.0) * 0.04)).collect();
        let k_f16: Vec<u16> = (0..hkv * kv_len * hd).map(|i| f32_to_f16((((i * 23) % 47) as f32 - 23.0) * 0.04)).collect();
        let v_f16: Vec<u16> = (0..hkv * kv_len * hd).map(|i| f32_to_f16((((i * 29) % 61) as f32 - 30.0) * 0.04)).collect();
        let q_b: Vec<u8> = q_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let k_b: Vec<u8> = k_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let v_b: Vec<u8> = v_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let d_q = alloc_up(&mut g, &q_b);
        let d_k = alloc_up(&mut g, &k_b);
        let d_v = alloc_up(&mut g, &v_b);
        let d_part = alloc_zero(&mut g, hq * split_kv * (hd * 4 + 8));
        let d_out_f32 = alloc_zero(&mut g, hq * hd * 4);
        let q8_bytes = (hq * hd).div_ceil(256) * 256;
        let d_out_i8 = alloc_zero(&mut g, q8_bytes + hq * 4);

        let mut ref_fa = vec![0.0f32; hq * hd];
        for h in 0..hq {
            let kvh = h / gqa;
            let mut scores = vec![0.0f32; kv_len];
            let mut mx = f32::NEG_INFINITY;
            for c in 0..kv_len {
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += f16_to_f32(q_f16[h * hd + d]) * f16_to_f32(k_f16[(kvh * kv_len + c) * hd + d]);
                }
                let s = dot * scale;
                scores[c] = s;
                mx = mx.max(s);
            }
            let sum: f32 = scores.iter().map(|s| (s - mx).exp()).sum();
            for d in 0..hd {
                let mut acc = 0.0f32;
                for c in 0..kv_len {
                    acc += ((scores[c] - mx).exp() / sum) * f16_to_f32(v_f16[(kvh * kv_len + c) * hd + d]);
                }
                ref_fa[h * hd + d] = acc;
            }
        }

        let sk_flags = 8u32 | 32u32 | 512u32; // gqa4 | kv_f16 | q_is_f16 (causal with pos_off = kv_len - 1)
        let mut p_sk = (
            d_q, d_k, d_v, 0u64, 0u64, 0u64, 0u64,
            1u32, kv_len as u32, kv_len as u32, hq as u32, hkv as u32, hd as u32,
            (kv_len - 1) as u32, 0u32, scale, sk_flags, split_kv as u32, d_part,
        );
        let mut prm_sk: [*mut c_void; 19] = [
            &mut p_sk.0 as *mut _ as *mut c_void, &mut p_sk.1 as *mut _ as *mut c_void,
            &mut p_sk.2 as *mut _ as *mut c_void, &mut p_sk.3 as *mut _ as *mut c_void,
            &mut p_sk.4 as *mut _ as *mut c_void, &mut p_sk.5 as *mut _ as *mut c_void,
            &mut p_sk.6 as *mut _ as *mut c_void, &mut p_sk.7 as *mut _ as *mut c_void,
            &mut p_sk.8 as *mut _ as *mut c_void, &mut p_sk.9 as *mut _ as *mut c_void,
            &mut p_sk.10 as *mut _ as *mut c_void, &mut p_sk.11 as *mut _ as *mut c_void,
            &mut p_sk.12 as *mut _ as *mut c_void, &mut p_sk.13 as *mut _ as *mut c_void,
            &mut p_sk.14 as *mut _ as *mut c_void, &mut p_sk.15 as *mut _ as *mut c_void,
            &mut p_sk.16 as *mut _ as *mut c_void, &mut p_sk.17 as *mut _ as *mut c_void,
            &mut p_sk.18 as *mut _ as *mut c_void,
        ];
        api.check(
            unsafe { (api.cu_launch_kernel)(f_fa_split, hkv as u32, split_kv as u32, 1, 128, 1, 1, 0, ptr::null_mut(), prm_sk.as_mut_ptr(), ptr::null_mut()) },
            "flash_attn_gqa_splitkv",
        )
        .unwrap();

        for write_i8 in [false, true] {
            let (out_p, rflags) = if write_i8 { (d_out_i8, 64u32 | 128u32) } else { (d_out_f32, 1u32) };
            let mut p_red = (d_part, out_p, hq as u32, hd as u32, split_kv as u32, rflags);
            let mut prm_red: [*mut c_void; 6] = [
                &mut p_red.0 as *mut _ as *mut c_void, &mut p_red.1 as *mut _ as *mut c_void,
                &mut p_red.2 as *mut _ as *mut c_void, &mut p_red.3 as *mut _ as *mut c_void,
                &mut p_red.4 as *mut _ as *mut c_void, &mut p_red.5 as *mut _ as *mut c_void,
            ];
            api.check(
                unsafe { (api.cu_launch_kernel)(f_fa_reduce, hq as u32, 1, 1, 32, 1, 1, 0, ptr::null_mut(), prm_red.as_mut_ptr(), ptr::null_mut()) },
                "flash_attn_splitkv_reduce",
            )
            .unwrap();
            if write_i8 {
                let mut exp_fwht = vec![0.0f32; hq * hd];
                for h in 0..hq {
                    exp_fwht[h * hd..(h + 1) * hd].copy_from_slice(&fwht_row(&ref_fa[h * hd..(h + 1) * hd]));
                }
                let raw = dl_bytes(d_out_i8, q8_bytes + hq * 4);
                let mut got = vec![0.0f32; hq * hd];
                for h in 0..hq {
                    let sc = f32::from_le_bytes(raw[q8_bytes + h * 4..q8_bytes + h * 4 + 4].try_into().unwrap());
                    for d in 0..hd {
                        got[h * hd + d] = (raw[h * hd + d] as i8 as f32) * sc;
                    }
                }
                assert!(cos_f32(&exp_fwht, &got) >= 0.999);
            } else {
                let got = dl_f32(d_out_f32, hq * hd);
                assert!(cos_f32(&ref_fa, &got) >= 0.99999);
                assert!(max_diff(&ref_fa, &got) <= 1e-4);
            }
        }
    }

    // 6. `splitk_reduce_pool_norm_l2` (split_k=4, D=1024, d_mrl=512, norm + L2)
    {
        let d_dim = 1024usize;
        let d_mrl = 512usize;
        let split_k = 4usize;
        let eps = 1e-6f32;
        let part: Vec<f32> = (0..split_k * d_dim).map(|i| (((i * 17) % 43) as f32 - 21.0) * 0.05).collect();
        let res: Vec<f32> = (0..d_dim).map(|i| (((i * 13) % 37) as f32 - 18.0) * 0.04).collect();
        let gam: Vec<f32> = (0..d_dim).map(|i| 0.8 + (i % 15) as f32 * 0.03).collect();
        let d_part = alloc_up(&mut g, &to_f32_bytes(&part));
        let d_res = alloc_up(&mut g, &to_f32_bytes(&res));
        let d_gam = alloc_up(&mut g, &to_f32_bytes(&gam));
        let d_out = alloc_zero(&mut g, d_mrl * 4);

        let mut pp = (d_part, d_res, d_gam, d_out, d_dim as u32, d_mrl as u32, split_k as u32, eps, 1u32 | 2u32);
        let mut prm: [*mut c_void; 9] = [
            &mut pp.0 as *mut _ as *mut c_void, &mut pp.1 as *mut _ as *mut c_void,
            &mut pp.2 as *mut _ as *mut c_void, &mut pp.3 as *mut _ as *mut c_void,
            &mut pp.4 as *mut _ as *mut c_void, &mut pp.5 as *mut _ as *mut c_void,
            &mut pp.6 as *mut _ as *mut c_void, &mut pp.7 as *mut _ as *mut c_void,
            &mut pp.8 as *mut _ as *mut c_void,
        ];
        api.check(
            unsafe { (api.cu_launch_kernel)(f_sk_pool, 1, 1, 1, 256, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) },
            "splitk_reduce_pool_norm_l2",
        )
        .unwrap();

        let got = dl_f32(d_out, d_mrl);
        let mut hidden = vec![0.0f32; d_dim];
        for i in 0..d_dim {
            let mut s = res[i];
            for k_s in 0..split_k {
                s += part[k_s * d_dim + i];
            }
            hidden[i] = s;
        }
        let ss: f32 = hidden.iter().map(|v| v * v).sum::<f32>() / (d_dim as f32);
        let inv = 1.0f32 / (ss + eps).sqrt();
        let mut normed: Vec<f32> = (0..d_mrl).map(|i| hidden[i] * inv * gam[i]).collect();
        let l2: f32 = normed.iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in &mut normed {
            *v /= l2;
        }
        assert!(cos_f32(&normed, &got) >= 0.999999);
        assert!(max_diff(&normed, &got) <= 1e-5);
    }

    // 7. Standalone `.geru` real-model determinism & `layers=all vs layers=8 max |Δ| == 0.0` across M=1, 32, 512.
    let mut tested_models = 0usize;
    let models_override = std::env::var_os("GERU_MODELS_DIR").map(std::path::PathBuf::from);
    for model_str in [
        "benchmarks/models/harrier-oss-v1-0.6b.geru",
        "benchmarks/models/Qwen3-Embedding-4B.geru",
    ] {
        let local_path = Path::new(model_str);
        let alt_path = models_override
            .as_ref()
            .and_then(|d| local_path.file_name().map(|f| d.join(f)));
        let model_buf = if local_path.exists() {
            local_path.to_path_buf()
        } else if let Some(p) = alt_path.filter(|p| p.exists()) {
            p
        } else {
            continue;
        };
        let model_path = model_buf.as_path();
        tested_models += 1;
        let run_model = |max_vram_mb: Option<u64>, seqs: &[Vec<u32>]| -> (Vec<Vec<f32>>, Option<u64>) {
            let mut eng = GeruEngine::open(
                model_path,
                EngineConfig {
                    num_threads: 2,
                    max_vram_mb,
                    device: DevicePreference::Gpu,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(eng.active_backend(), "CUDA");
            let cap_8_mb = if max_vram_mb.is_none() {
                Some(compute_gpu_streaming_vram_cap_mb(&mut eng, 8, 2))
            } else {
                assert!(!eng.gpu_memory_stats().unwrap().is_resident);
                None
            };
            let out = seqs.iter().map(|toks| eng.embed_tokens(toks, false).unwrap().0.fp32).collect();
            (out, cap_8_mb)
        };

        let probe_toks: Vec<u32> = vec![101, 2023, 2003, 1037, 3231, 4937, 2005, 999];
        let mut t32 = Vec::with_capacity(32);
        let mut t512 = Vec::with_capacity(512);
        for i in 0..32usize {
            t32.push(probe_toks[i % probe_toks.len()]);
        }
        for i in 0..512usize {
            t512.push(probe_toks[i % probe_toks.len()]);
        }
        let seqs = vec![vec![probe_toks[0]], t32, t512];
        let (all_a, cap_8_mb) = run_model(None, &seqs);
        let (all_b, _) = run_model(None, &seqs);
        let (l8, _) = run_model(cap_8_mb, &seqs);

        for (tag, (a, (b, c))) in [("M=1", (&all_a[0], (&all_b[0], &l8[0]))), ("32t", (&all_a[1], (&all_b[1], &l8[1]))), ("512t", (&all_a[2], (&all_b[2], &l8[2])))] {
            let d_det = max_diff(a, b);
            let d_l8 = max_diff(a, c);
            eprintln!("  {} {}: det_max|Δ|={:.8}, all_vs_8_max|Δ|={:.8}", model_str, tag, d_det, d_l8);
            assert_eq!(d_det, 0.0, "{} {} non-deterministic on CUDA", model_str, tag);
            assert_eq!(d_l8, 0.0, "{} {} layers=all vs 8 max |Δ| != 0", model_str, tag);
        }
    }
    assert!(tested_models >= 1, "Expected at least one benchmark standalone .geru model");

    eprintln!("  QKV prep, f16 Q FlashAttention, L-1 Split-KV FA, L-1 pool fusion, & %clock64 zero-spill checks passed cleanly!");
}

#[test]
fn test_cuda_bar1_mapped_output_and_vram_telemetry() {
    let _tel_guard = TelemetryStateGuard::new();
    use geru_rt::gpu::profiler::GpuDetailedProfile;

    // 1. Validate GpuDetailedProfile VRAM serde round-trip + ASCII/Markdown formatting across all backends.
    let synth = GpuDetailedProfile {
        device_name: "Test GPU".to_string(),
        num_layers: 28,
        seq_len: 32,
        timestamp_period_ns: 1.0,
        allocated_vram_mib: 612.50,
        resident_layers_vram_mib: 423.00,
        scratch_vram_mib: 189.50,
        peak_vram_mib: 1620.00,
        total_vram_mib: 8192.00,
        ..Default::default()
    };
    let synth_json = serde_json::to_string(&synth).unwrap();
    let synth_back: GpuDetailedProfile = serde_json::from_str(&synth_json).unwrap();
    assert!((synth_back.allocated_vram_mib - 612.50).abs() < 1e-6);
    assert!((synth_back.peak_vram_mib - 1620.00).abs() < 1e-6);
    let ascii = synth_back.format_ascii();
    let md = synth_back.format_markdown("VRAM Profiler Test");
    assert!(ascii.contains("VRAM Usage: Engine Alloc 612.50 MiB (Layers 423.00 + Scratch/Meta 189.50) | Process Peak 1620.00 / 8192.00 MiB"));
    assert!(md.contains("- **VRAM Usage:** Engine Alloc `612.50 MiB` (`Layers 423.00` + `Scratch/Meta 189.50`) | Process Peak `1620.00 / 8192.00 MiB`"));

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    let ctx_global = match geru_rt::gpu::cuda_backend::CudaContext::global() {
        Ok(c) if !want_vulkan => c,
        _ => {
            eprintln!("  profiler VRAM formatting OK (skipping live CUDA checks under Vulkan or no CUDA GPU)");
            return;
        }
    };

    // 2. Audit zero-spill & launchable MAX_THREADS_PER_BLOCK across BOTH default and %clock64 modules.
    assert!(
        !ctx_global.isa_stats().is_empty(),
        "Expected CUDA ISA telemetry on default module"
    );
    let _clk = ctx_global
        .clock_fns()
        .expect("Expected %clock64 CUDA module to JIT with zero local spills and valid max_threads");
    eprintln!(
        "  CUDA context: sm={}.{}, can_map_host={}, default_kernels={}",
        ctx_global.cc_major,
        ctx_global.cc_minor,
        ctx_global.can_map_host,
        ctx_global.isa_stats().len()
    );

    // 3. Validate live BAR1 mapped host output (`<= 64 KiB`) vs D2H fallback (`> 64 KiB`) + VRAM telemetry.
    let harrier_path = Path::new("benchmarks/models/harrier-oss-v1-0.6b.geru");
    if !harrier_path.exists() {
        eprintln!("  Skipping live Harrier VRAM check (missing benchmarks/models/harrier-oss-v1-0.6b.geru)");
        return;
    }
    let mut gpu = GeruEngine::open(
        harrier_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Gpu,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(gpu.active_backend(), "CUDA");

    let toks_a: Vec<u32> = (0..32usize).map(|i| [101, 2023, 2003, 1037][i % 4]).collect();
    let toks_b: Vec<u32> = (0..32usize).map(|i| [3231, 4937, 2005, 999][i % 4]).collect();

    // Single-doc profiled pass (`out_bytes = 4 KiB <= 64 KiB` BAR1 mapped host writeback path)
    let was_tel = geru_rt::telemetry::is_telemetry_enabled();
    gpu.reset_deep_profiler();
    let (single_a, _, _) = gpu.embed_tokens_with_profile(&toks_a, false).unwrap();
    geru_rt::telemetry::set_telemetry_enabled(was_tel);
    let (single_b, _, _) = gpu.embed_tokens_with_profile(&toks_b, false).unwrap();
    let (single_a_rep, _, _) = gpu.embed_tokens_with_profile(&toks_a, false).unwrap();
    let det_diff = single_a
        .fp32
        .iter()
        .zip(single_a_rep.fp32.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        det_diff,
        0.0,
        "BAR1 mapped host output must be bitwise deterministic"
    );

    let ms = gpu.gpu_memory_stats().expect("CUDA gpu_memory_stats");
    let alloc_mib = ms.allocated_vram_bytes as f64 / (1024.0 * 1024.0);
    assert!(
        ms.allocated_vram_bytes > ms.resident_layers_vram_bytes,
        "allocated_vram_bytes ({}) should include layers + scratch + meta + splitk",
        ms.allocated_vram_bytes
    );
    assert!(
        ms.peak_vram_mib >= alloc_mib * 0.9,
        "peak_vram_mib ({:.2}) inconsistent with alloc_mib ({:.2})",
        ms.peak_vram_mib,
        alloc_mib
    );

    let prof = gpu
        .gpu_detailed_profile()
        .expect("CUDA gpu_detailed_profile")
        .clone();
    assert!(prof.allocated_vram_mib > 400.0 && prof.resident_layers_vram_mib > 350.0);
    assert!(prof.scratch_vram_mib > 0.0 && prof.peak_vram_mib >= prof.allocated_vram_mib);
    assert!(prof.total_vram_mib >= prof.peak_vram_mib);
    assert!(prof.format_ascii().contains("VRAM Usage: Engine Alloc"));
    assert!(prof.format_markdown("Harrier CUDA").contains("- **VRAM Usage:** Engine Alloc"));

    // Multi-doc batch (`B=20` => `20 * 1024 * 4 = 80 KiB > 64 KiB` mapped buffer => D2H fallback path)
    let mut batch_seqs = Vec::with_capacity(20);
    for idx in 0..20 {
        batch_seqs.push(if idx % 2 == 0 { toks_a.clone() } else { toks_b.clone() });
    }
    let (batch_embs, _) = gpu.embed_batch_budgeted(batch_seqs).unwrap();
    assert_eq!(batch_embs.len(), 20);
    let cos_sim = |u: &[f32], v: &[f32]| -> f64 {
        let mut dot = 0.0f64;
        let mut nu = 0.0f64;
        let mut nv = 0.0f64;
        for (&x, &y) in u.iter().zip(v.iter()) {
            dot += f64::from(x) * f64::from(y);
            nu += f64::from(x) * f64::from(x);
            nv += f64::from(y) * f64::from(y);
        }
        dot / (nu.sqrt() * nv.sqrt()).max(1e-12)
    };
    let cos_a = cos_sim(&single_a.fp32, &batch_embs[0].fp32);
    let cos_b = cos_sim(&single_b.fp32, &batch_embs[1].fp32);
    eprintln!(
        "  Harrier BAR1 vs D2H-fallback: alloc={:.2} MiB (layers={:.2}, scratch/meta={:.2}), peak={:.2}/{:.2} MiB, cos_a={:.7}, cos_b={:.7}",
        prof.allocated_vram_mib,
        prof.resident_layers_vram_mib,
        prof.scratch_vram_mib,
        prof.peak_vram_mib,
        prof.total_vram_mib,
        cos_a,
        cos_b
    );
    assert!(cos_a >= 0.999, "BAR1 vs D2H fallback cos_a={} < 0.999", cos_a);
    assert!(cos_b >= 0.999, "BAR1 vs D2H fallback cos_b={} < 0.999", cos_b);
}

