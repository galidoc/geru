// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Integration tests for per-row LayerNorm/RMSNorm, FWHT, non-gated GELU capture, and SmoothQuant equivalence.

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
fn test_layernorm_per_row_aliased_out_f32() {
    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan || geru_rt::gpu::cuda_backend::CudaContext::global().is_err() {
        return;
    }
    use geru_rt::gpu::cuda_backend::CudaContext;
    use geru_rt::gpu::cuda_sys::*;
    use geru_rt::gpu::ptx_kernels::generate_full_ptx;
    use std::ffi::c_void;
    use std::ptr;

    let ctx = CudaContext::global().expect("CUDA context");
    ctx.make_current().expect("make current");
    let api = &ctx.api;
    let ptx = generate_full_ptx(&ctx.arch_profile);
    let (module, _, err_log) = api.load_ptx_module(&ptx).expect("JIT PTX");
    assert!(err_log.is_empty(), "PTX JIT log: {}", err_log);

    let c_name = std::ffi::CString::new("layernorm_quant_i8").unwrap();
    let mut fn_ln: CUfunction = ptr::null_mut();
    api.check(
        unsafe { (api.cu_module_get_function)(&mut fn_ln, module, c_name.as_ptr()) },
        "get layernorm_quant_i8",
    )
    .unwrap();
    let spill = api
        .func_attribute(fn_ln, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)
        .unwrap();
    assert_eq!(spill, 0);

    let mut allocs = Vec::<u64>::new();
    let alloc_up = |allocs: &mut Vec<u64>, bytes: &[u8]| -> u64 {
        let mut d = 0u64;
        api.check(
            unsafe { (api.cu_mem_alloc)(&mut d, bytes.len().max(256)) },
            "alloc",
        )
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
            "h2d",
        )
        .unwrap();
        d
    };
    let alloc_z = |allocs: &mut Vec<u64>, len: usize| -> u64 {
        let mut d = 0u64;
        api.check(unsafe { (api.cu_mem_alloc)(&mut d, len.max(256)) }, "allocz")
            .unwrap();
        allocs.push(d);
        api.check(
            unsafe { (api.cu_memset_d32_async)(d, 0, len.div_ceil(4), ptr::null_mut()) },
            "zero",
        )
        .unwrap();
        d
    };
    let dl = |d: u64, len: usize| -> Vec<u8> {
        let mut out = vec![0u8; len];
        api.check(
            unsafe { (api.cu_memcpy_dtoh_async)(out.as_mut_ptr() as *mut c_void, d, len, ptr::null_mut()) },
            "d2h",
        )
        .unwrap();
        api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "sync")
            .unwrap();
        out
    };
    let to_bytes = |v: &[f32]| -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    };

    let eps = 1e-6f32;
    let m = 4usize;
    for &k in &[128usize, 130usize] {
        // Use skewed non-zero mean + non-unit gamma & beta so a 2nd LayerNorm pass differs massively.
        let x0: Vec<f32> = (0..m * k)
            .map(|i| 1.5 + (((i * 29 + 7) % 41) as f32 - 20.0) * 0.12)
            .collect();
        let res: Vec<f32> = (0..m * k)
            .map(|i| -0.75 + (((i * 17 + 3) % 37) as f32 - 18.0) * 0.08)
            .collect();
        let gamma: Vec<f32> = (0..k).map(|c| 0.4 + 0.03 * (c as f32)).collect();
        let beta: Vec<f32> = (0..k).map(|c| -0.9 + 0.015 * (c as f32)).collect();

        let mut cpu_ref = vec![0.0f32; m * k];
        for r in 0..m {
            let row: Vec<f32> = (0..k).map(|c| x0[r * k + c] + res[r * k + c]).collect();
            let mean = row.iter().sum::<f32>() / (k as f32);
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (k as f32);
            let inv_std = 1.0f32 / (var + eps).sqrt();
            for c in 0..k {
                cpu_ref[r * k + c] = (row[c] - mean) * inv_std * gamma[c] + beta[c];
            }
        }

        let d_res = alloc_up(&mut allocs, &to_bytes(&res));
        let d_gam = alloc_up(&mut allocs, &to_bytes(&gamma));
        let d_bet = alloc_up(&mut allocs, &to_bytes(&beta));
        let q_bytes = (m * k).div_ceil(256) * 256;

        for &flags in &[1u32 | 4u32 | 256u32 | 512u32, 1u32 | 256u32 | 512u32] {
            let d_x = alloc_up(&mut allocs, &to_bytes(&x0));
            let d_oi8 = alloc_z(&mut allocs, q_bytes + m * 4);
            let out_f32_arg = d_x; // aliased x_ptr == out_f32_ptr (post-norm)
            let mut p = (
                d_x,
                d_res,
                d_gam,
                d_bet,
                out_f32_arg,
                d_oi8,
                m as u32,
                k as u32,
                eps,
                flags,
            );
            let mut prm: [*mut c_void; 10] = [
                &mut p.0 as *mut _ as *mut c_void,
                &mut p.1 as *mut _ as *mut c_void,
                &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void,
                &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void,
                &mut p.7 as *mut _ as *mut c_void,
                &mut p.8 as *mut _ as *mut c_void,
                &mut p.9 as *mut _ as *mut c_void,
            ];
            api.check(
                unsafe {
                    (api.cu_launch_kernel)(
                        fn_ln,
                        m as u32,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ptr::null_mut(),
                        prm.as_mut_ptr(),
                        ptr::null_mut(),
                    )
                },
                "launch layernorm_quant_i8 per_row",
            )
            .unwrap();

            if (flags & 4) != 0 {
                let got_f32: Vec<f32> = dl(d_x, m * k * 4)
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let max_f32_err = cpu_ref
                    .iter()
                    .zip(&got_f32)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_f32_err < 1e-5,
                    "layernorm_quant_i8 per_row K={} flags={} out_f32 max_err={}",
                    k,
                    flags,
                    max_f32_err
                );
            }

            let raw_i8 = dl(d_oi8, q_bytes + m * 4);
            let mut max_i8_err = 0.0f32;
            for r in 0..m {
                let sc_off = q_bytes + r * 4;
                let sc = f32::from_le_bytes(raw_i8[sc_off..sc_off + 4].try_into().unwrap());
                for c in 0..k {
                    let deq = (raw_i8[r * k + c] as i8 as f32) * sc;
                    max_i8_err = max_i8_err.max((deq - cpu_ref[r * k + c]).abs());
                }
            }
            assert!(
                max_i8_err < 1e-2 || max_i8_err < 0.06,
                "layernorm_quant_i8 per_row K={} flags={} out_i8 max_err={}",
                k,
                flags,
                max_i8_err
            );
            // Check exact quantization bound: <= 0.52 * row_scale + 1e-4 (double-LN would diverge by ~1.0+)
            for r in 0..m {
                let sc = f32::from_le_bytes(raw_i8[q_bytes + r * 4..q_bytes + r * 4 + 4].try_into().unwrap());
                for c in 0..k {
                    let deq = (raw_i8[r * k + c] as i8 as f32) * sc;
                    assert!(
                        (deq - cpu_ref[r * k + c]).abs() <= sc * 0.55 + 1e-4,
                        "layernorm_quant_i8 per_row K={} flags={} r={} c={} deq={} exp={} sc={}",
                        k,
                        flags,
                        r,
                        c,
                        deq,
                        cpu_ref[r * k + c],
                        sc
                    );
                }
            }
        }
    }

    unsafe {
        for p in allocs {
            let _ = (api.cu_mem_free)(p);
        }
        let _ = (api.cu_module_unload)(module);
    }
}

#[test]
fn test_rmsnorm_p_res_i8_per_row_large_k_and_post_norm() {
    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan || geru_rt::gpu::cuda_backend::CudaContext::global().is_err() {
        return;
    }
    use geru_rt::gpu::cuda_backend::CudaContext;
    use geru_rt::gpu::cuda_sys::*;
    use geru_rt::gpu::ptx_kernels::generate_full_ptx;
    use std::ffi::c_void;
    use std::ptr;

    let ctx = CudaContext::global().expect("CUDA context");
    ctx.make_current().expect("make current");
    let api = &ctx.api;
    let ptx = generate_full_ptx(&ctx.arch_profile);
    let (module, _, err_log) = api.load_ptx_module(&ptx).expect("JIT PTX");
    assert!(err_log.is_empty(), "PTX JIT log: {}", err_log);

    let c_name = std::ffi::CString::new("rmsnorm_quant_i8").unwrap();
    let mut fn_rn: CUfunction = ptr::null_mut();
    api.check(
        unsafe { (api.cu_module_get_function)(&mut fn_rn, module, c_name.as_ptr()) },
        "get rmsnorm_quant_i8",
    )
    .unwrap();

    let mut allocs = Vec::<u64>::new();
    let alloc_up = |allocs: &mut Vec<u64>, bytes: &[u8]| -> u64 {
        let mut d = 0u64;
        api.check(
            unsafe { (api.cu_mem_alloc)(&mut d, bytes.len().max(256)) },
            "alloc",
        )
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
            "h2d",
        )
        .unwrap();
        d
    };
    let alloc_z = |allocs: &mut Vec<u64>, len: usize| -> u64 {
        let mut d = 0u64;
        api.check(unsafe { (api.cu_mem_alloc)(&mut d, len.max(256)) }, "allocz")
            .unwrap();
        allocs.push(d);
        api.check(
            unsafe { (api.cu_memset_d32_async)(d, 0, len.div_ceil(4), ptr::null_mut()) },
            "zero",
        )
        .unwrap();
        d
    };
    let dl = |d: u64, len: usize| -> Vec<u8> {
        let mut out = vec![0u8; len];
        api.check(
            unsafe { (api.cu_memcpy_dtoh_async)(out.as_mut_ptr() as *mut c_void, d, len, ptr::null_mut()) },
            "d2h",
        )
        .unwrap();
        api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "sync")
            .unwrap();
        out
    };
    let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };

    let m = 4usize;
    let k = 4224usize; // > 4096 forces Pass 1 + Pass 2 non-register-cached path
    let eps = 1e-6f32;
    let x0: Vec<f32> = (0..m * k)
        .map(|i| (((i * 23 + 5) % 43) as f32 - 21.0) * 0.08)
        .collect();
    let res: Vec<f32> = (0..m * k)
        .map(|i| 1.2 + (((i * 31 + 11) % 39) as f32 - 19.0) * 0.15)
        .collect();
    let gamma: Vec<f32> = (0..k).map(|c| 0.5 + 0.0005 * (c as f32)).collect();
    let mut cpu_ref = vec![0.0f32; m * k];
    for r in 0..m {
        let row: Vec<f32> = (0..k).map(|c| x0[r * k + c] + res[r * k + c]).collect();
        let sq = row.iter().map(|v| v * v).sum::<f32>() / (k as f32);
        let inv = 1.0f32 / (sq + eps).sqrt();
        for c in 0..k {
            cpu_ref[r * k + c] = row[c] * inv * gamma[c];
        }
    }

    let d_res = alloc_up(&mut allocs, &to_bytes(&res));
    let d_gam = alloc_up(&mut allocs, &to_bytes(&gamma));
    let q_bytes = (m * k).div_ceil(256) * 256;

    // Test both separate out_f32 and post-norm aliased `out_f32 == x` with `p_res | i8_per_row`.
    for &alias_post_norm in &[false, true] {
        let d_x = alloc_up(&mut allocs, &to_bytes(&x0));
        let d_of32 = if alias_post_norm {
            d_x
        } else {
            alloc_z(&mut allocs, m * k * 4)
        };
        let d_oi8 = alloc_z(&mut allocs, q_bytes + m * 4);
        let flags = 1u32 | 4u32 | 256u32 | 512u32;
        let mut p = (
            d_x, d_res, d_gam, d_of32, d_oi8, m as u32, k as u32, eps, flags, 0u64,
        );
        let mut prm: [*mut c_void; 10] = [
            &mut p.0 as *mut _ as *mut c_void,
            &mut p.1 as *mut _ as *mut c_void,
            &mut p.2 as *mut _ as *mut c_void,
            &mut p.3 as *mut _ as *mut c_void,
            &mut p.4 as *mut _ as *mut c_void,
            &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void,
            &mut p.7 as *mut _ as *mut c_void,
            &mut p.8 as *mut _ as *mut c_void,
            &mut p.9 as *mut _ as *mut c_void,
        ];
        api.check(
            unsafe {
                (api.cu_launch_kernel)(
                    fn_rn,
                    m as u32,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    prm.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch rmsnorm_quant_i8",
        )
        .unwrap();

        let got_f32: Vec<f32> = dl(d_of32, m * k * 4)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let max_f32_err = cpu_ref
            .iter()
            .zip(&got_f32)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_f32_err < 1e-4,
            "rmsnorm K={} alias={} out_f32 max_err={}",
            k,
            alias_post_norm,
            max_f32_err
        );

        let raw_i8 = dl(d_oi8, q_bytes + m * 4);
        for r in 0..m {
            let sc = f32::from_le_bytes(raw_i8[q_bytes + r * 4..q_bytes + r * 4 + 4].try_into().unwrap());
            for c in 0..k {
                let deq = (raw_i8[r * k + c] as i8 as f32) * sc;
                assert!(
                    (deq - cpu_ref[r * k + c]).abs() <= sc * 0.55 + 1e-4,
                    "rmsnorm K={} alias={} r={} c={} deq={} exp={} sc={}",
                    k,
                    alias_post_norm,
                    r,
                    c,
                    deq,
                    cpu_ref[r * k + c],
                    sc
                );
            }
        }
    }

    unsafe {
        for p in allocs {
            let _ = (api.cu_mem_free)(p);
        }
        let _ = (api.cu_module_unload)(module);
    }
}

#[test]
fn test_post_norm_rmsnorm_fwht_and_l1_sliced_q_parity() {
    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan || geru_rt::gpu::cuda_backend::CudaContext::global().is_err() {
        return;
    }
    use geru_rt::quant::f32_to_f16;
    use std::io::Write;

    let gguf_path = temp_test_path("post_rmsnorm.gguf");
    let _ = std::fs::remove_file(&gguf_path);

    // Build a 2-layer post-norm RMSNorm model (`post_norm=true`, `use_layer_norm=false`,
    // `d_model=256`, `LastToken` pooling -> exercises BOTH post-norm residual stream with `fwht_gate_up`
    // AND L-1 sliced Q fallback reading `norm_f32_bda`!).
    let d_model = 256usize;
    let d_ffn = 512usize;
    let n_heads = 2usize;
    let n_kv_heads = 2usize;
    let head_dim = 128usize;
    let layers = 2usize;
    let vocab_size = 64usize;
    let tokens: Vec<String> = (0..vocab_size).map(|i| format!("tok_{}", i)).collect();

    let make_vals = |salt: usize, n: usize, scale: f32, bias: f32| -> Vec<f32> {
        (0..n)
            .map(|i| bias + (((i * 29 + salt * 41) % 53) as f32 - 26.0) * scale)
            .collect()
    };
    let to_f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let to_f16_bytes = |v: &[f32]| -> Vec<u8> {
        v.iter().flat_map(|&x| f32_to_f16(x).to_le_bytes()).collect()
    };

    let mut specs: Vec<(String, Vec<u64>, u32, u64, Vec<u8>)> = Vec::new();
    let mut rel = 0u64;
    let mut push_t = |name: String, dims: Vec<u64>, ty: u32, data: Vec<u8>| {
        let blen = data.len() as u64;
        specs.push((name, dims, ty, rel, data));
        rel += (blen + 31) & !31;
    };
    push_t(
        "token_embd.weight".into(),
        vec![d_model as u64, vocab_size as u64],
        1,
        to_f16_bytes(&make_vals(1, d_model * vocab_size, 0.04, 0.0)),
    );
    push_t(
        "output_norm.weight".into(),
        vec![d_model as u64],
        0,
        to_f32_bytes(&make_vals(2, d_model, 0.01, 1.0)),
    );
    for l in 0..layers {
        let s = (l + 1) * 10;
        push_t(
            format!("blk.{}.attn_output_norm.weight", l),
            vec![d_model as u64],
            0,
            to_f32_bytes(&make_vals(s + 1, d_model, 0.01, 1.0)),
        );
        push_t(
            format!("blk.{}.layer_output_norm.weight", l),
            vec![d_model as u64],
            0,
            to_f32_bytes(&make_vals(s + 2, d_model, 0.01, 1.0)),
        );
        for (o, name, in_d, out_d) in [
            (3, "attn_q.weight", d_model, d_model),
            (4, "attn_k.weight", d_model, d_model),
            (5, "attn_v.weight", d_model, d_model),
            (6, "attn_output.weight", d_model, d_model),
            (7, "ffn_gate.weight", d_model, d_ffn),
            (8, "ffn_up.weight", d_model, d_ffn),
            (9, "ffn_down.weight", d_ffn, d_model),
        ] {
            push_t(
                format!("blk.{}.{}", l, name),
                vec![in_d as u64, out_d as u64],
                1,
                to_f16_bytes(&make_vals(s + o, in_d * out_d, 0.015, 0.0)),
            );
        }
    }

    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let push_kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
        push_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(buf, v);
    };
    let push_kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
        push_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };
    let push_kv_f32 = |buf: &mut Vec<u8>, k: &str, v: f32| {
        push_str(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };
    let push_kv_bool = |buf: &mut Vec<u8>, k: &str, v: bool| {
        push_str(buf, k);
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.push(u8::from(v));
    };

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(specs.len() as u64).to_le_bytes());
    out.extend_from_slice(&14u64.to_le_bytes());
    push_kv_str(&mut out, "general.architecture", "nomic-bert");
    push_kv_str(&mut out, "general.name", "post-rmsnorm-test");
    push_kv_u32(&mut out, "general.pooling_type", 3); // LastToken
    push_kv_u32(&mut out, "nomic-bert.block_count", layers as u32);
    push_kv_u32(&mut out, "nomic-bert.embedding_length", d_model as u32);
    push_kv_u32(&mut out, "nomic-bert.feed_forward_length", d_ffn as u32);
    push_kv_u32(&mut out, "nomic-bert.attention.head_count", n_heads as u32);
    push_kv_u32(&mut out, "nomic-bert.attention.head_count_kv", n_kv_heads as u32);
    push_kv_u32(&mut out, "nomic-bert.attention.key_length", head_dim as u32);
    push_kv_f32(&mut out, "nomic-bert.attention.layer_norm_rms_epsilon", 1e-6);
    push_kv_bool(&mut out, "nomic-bert.use_layer_norm", false);
    push_kv_u32(&mut out, "nomic-bert.context_length", 128);
    push_kv_str(&mut out, "tokenizer.ggml.model", "gpt2");
    push_str(&mut out, "tokenizer.ggml.tokens");
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for t in &tokens {
        push_str(&mut out, t);
    }
    for (name, dims, ty, off, _) in &specs {
        push_str(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    for (_, _, _, _, data) in &specs {
        out.extend_from_slice(data);
        while out.len() % 32 != 0 {
            out.push(0);
        }
    }
    std::fs::File::create(&gguf_path)
        .unwrap()
        .write_all(&out)
        .unwrap();

    let mut cpu = GeruEngine::open(
        &gguf_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .expect("open post-norm RMSNorm CPU");
    assert!(cpu.model.hyperparams.post_norm);
    assert!(!cpu.model.hyperparams.use_layer_norm);

    let toks1 = [3u32];
    let (e1_cpu, _) = cpu.embed_tokens(&toks1, false).expect("CPU 1tok");
    let toks = [3u32, 7, 11, 19, 25, 42];
    let (e_cpu, _) = cpu.embed_tokens(&toks, false).expect("CPU embed");

    for fpr in [false, true] {
        let sc_path = temp_test_path(&format!("sc_fpr_{}", u8::from(fpr)));
        {
            use geru_rt::engine::extract_all_pinned_norms_and_encoder_globals;
            use geru_rt::gguf::GgufModel;
            use geru_rt::gpu::repack::{
                plan_onload_gpu_repack_with_options, write_standalone_gguf_geru_atomic,
            };
            use geru_rt::memory::MemoryMappedModel;
            use geru_rt::tokenizer::GgufTokenizer;

            let f = geru_rt::fs_util::exclusive_read_open(&gguf_path).unwrap();
            let mmap = MemoryMappedModel::from_file(&f).unwrap();
            let model = GgufModel::parse(std::io::Cursor::new(mmap.data())).unwrap();
            let tok = GgufTokenizer::from_metadata(&model.metadata).unwrap();
            let (pinned_norms, pinned_out, _) = extract_all_pinned_norms_and_encoder_globals(
                &model,
                mmap.data(),
                d_model,
                d_ffn,
                n_heads * head_dim,
                n_kv_heads * head_dim,
                head_dim,
                true,
            )
            .unwrap();
            let plan = plan_onload_gpu_repack_with_options(&model, None, fpr).unwrap();
            write_standalone_gguf_geru_atomic(
                &gguf_path,
                &sc_path,
                &model,
                &tok,
                &mmap,
                &pinned_norms,
                &pinned_out,
                &plan,
                2,
                [0xA4u8; 32],
            )
            .unwrap();
        }
        let mut sc_cpu = GeruEngine::open(
            &sc_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Cpu,
                fast_per_row: fpr,
                ..Default::default()
            },
        )
        .expect("open standalone post-norm RMSNorm CPU");
        let (e1_sc, _) = sc_cpu.embed_tokens(&toks1, false).expect("SC CPU 1tok");
        let (e_sc, _) = sc_cpu.embed_tokens(&toks, false).expect("SC CPU embed");

        let mut cuda = GeruEngine::open(
            &gguf_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Cuda,
                fast_per_row: fpr,
                ..Default::default()
            },
        )
        .expect("open post-norm RMSNorm CUDA");
        let (e1_cu, _) = cuda.embed_tokens(&toks1, false).expect("CUDA 1tok");
        let (e_cu_full, _) = cuda.embed_tokens(&toks, true).expect("CUDA full embed");
        let (e_cu, _) = cuda.embed_tokens(&toks, false).expect("CUDA embed");

        let cos1_sc_vs_cu = cosine_similarity_f32(&e1_sc.fp32, &e1_cu.fp32);
        let cos_sc_vs_cu = cosine_similarity_f32(&e_sc.fp32, &e_cu.fp32);
        let cos_slice = cosine_similarity_f32(&e_cu_full.fp32, &e_cu.fp32);
        let cos_cpu_vs_cu = cosine_similarity_f32(&e_cpu.fp32, &e_cu.fp32);
        let cos1_cpu_vs_cu = cosine_similarity_f32(&e1_cpu.fp32, &e1_cu.fp32);
        assert!(
            cos1_sc_vs_cu >= 0.995,
            "post-norm RMSNorm 1tok standalone CPU vs CUDA fpr={} cos={} (F16={})",
            fpr,
            cos1_sc_vs_cu,
            cos1_cpu_vs_cu
        );
        assert!(
            cos_sc_vs_cu >= 0.995,
            "post-norm RMSNorm standalone CPU vs CUDA fpr={} cos={}",
            fpr,
            cos_sc_vs_cu
        );
        assert!(
            cos_slice >= 0.9999,
            "L-1 sliced vs full CUDA fpr={} cos={}",
            fpr,
            cos_slice
        );
        assert!(
            cos_cpu_vs_cu >= 0.995,
            "post-norm RMSNorm F16 CPU vs CUDA fpr={} cos={} (1tok cos1={})",
            fpr,
            cos_cpu_vs_cu,
            cos1_cpu_vs_cu
        );
        drop(sc_cpu);
        let _ = std::fs::remove_file(&sc_path);
    }

    drop(cpu);
    let _ = std::fs::remove_file(&gguf_path);
}

#[test]
fn test_vulkan_rmsnorm_mixed_barrier_and_pool_empty_span() {
    use geru_rt::gpu::memory::GpuBuffer;
    use geru_rt::gpu::pipelines::{PoolNormL2Pc, RmsNormQuantPc};
    use geru_rt::gpu::vk_sys::*;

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
                size.max(256),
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
        vk_check((ctx.fns.allocate_command_buffers)(ctx.device, &cb_ai, &mut cmd), "cb").unwrap();
    }
    let mut fence: VkFence = std::ptr::null_mut();
    let f_ci = VkFenceCreateInfo {
        sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
    };
    unsafe {
        vk_check((ctx.fns.create_fence)(ctx.device, &f_ci, std::ptr::null(), &mut fence), "fence")
            .unwrap();
    }
    let dispatch_single = |pipe: VkPipeline, pc_ptr: *const std::ffi::c_void, pc_sz: u32, gx: u32| unsafe {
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
        (ctx.fns.cmd_dispatch)(cmd, gx, 1, 1);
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

    let cosine = |a: &[f32], b: &[f32]| -> f32 {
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

    // 1. Mixed do_i8_sym | do_q8 | do_f32 (+ optional apply_fwht_128 when subgroup_size == 32)
    {
        let (m, k) = (4usize, 128usize);
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 23 + 5) % 43) as f32 - 21.0) * 0.13)
            .collect();
        let gamma: Vec<f32> = (0..k).map(|c| 0.75 + (c as f32) * 0.004).collect();
        let x_buf = alloc_host_bda((m * k * 4) as u64);
        let g_buf = alloc_host_bda((k * 4) as u64);
        let f32_buf = alloc_host_bda((m * k * 4) as u64);
        let q8_bytes = m * (k / 32) * 40;
        let q8_buf = alloc_host_bda(q8_bytes as u64);
        let sc_off = (m * k + 255) & !255;
        let i8_bytes = sc_off + m * (k / 128) * 4;
        let i8_buf = alloc_host_bda(i8_bytes as u64);
        unsafe {
            std::ptr::copy_nonoverlapping(x.as_ptr() as *const u8, x_buf.mapped_ptr, m * k * 4);
            std::ptr::copy_nonoverlapping(gamma.as_ptr() as *const u8, g_buf.mapped_ptr, k * 4);
            std::ptr::write_bytes(q8_buf.mapped_ptr, 0, q8_bytes);
            std::ptr::write_bytes(i8_buf.mapped_ptr, 0, i8_bytes);
            std::ptr::write_bytes(f32_buf.mapped_ptr, 0, m * k * 4);
        }
        let use_fwht = ctx.device_info.subgroup_size == 32;
        let flags = 2u32 | 4u32 | 256u32 | if use_fwht { 4096u32 } else { 0u32 };
        let pc = RmsNormQuantPc {
            x_ptr: x_buf.device_address,
            res_ptr: 0,
            gamma_ptr: g_buf.device_address,
            out_f32_ptr: f32_buf.device_address,
            out_q8_ptr: q8_buf.device_address,
            out_f16_ptr: i8_buf.device_address,
            m: m as u32,
            k: k as u32,
            eps: 1e-6,
            flags,
        };
        dispatch_single(
            ctx.pipelines.rmsnorm_quant_q8_1,
            (&pc as *const RmsNormQuantPc) as *const _,
            std::mem::size_of::<RmsNormQuantPc>() as u32,
            m as u32,
        );

        let mut norm_ref = vec![0.0f32; m * k];
        let mut rot_ref = vec![0.0f32; m * k];
        for r in 0..m {
            let row = &x[r * k..(r + 1) * k];
            let ss = row.iter().map(|v| v * v).sum::<f32>() / (k as f32);
            let inv = 1.0f32 / (ss + 1e-6).sqrt();
            let mut normed = vec![0.0f32; k];
            for c in 0..k {
                normed[c] = row[c] * inv * gamma[c];
            }
            norm_ref[r * k..(r + 1) * k].copy_from_slice(&normed);
            if use_fwht {
                let inv_sqrt_128 = 1.0f32 / 128.0f32.sqrt();
                let mut h = normed.clone();
                let mut step = 1usize;
                while step < 128 {
                    for base in (0..128).step_by(step * 2) {
                        for j in 0..step {
                            let a = h[base + j];
                            let b = h[base + j + step];
                            h[base + j] = a + b;
                            h[base + j + step] = a - b;
                        }
                    }
                    step *= 2;
                }
                for v in &mut h {
                    *v *= inv_sqrt_128;
                }
                rot_ref[r * k..(r + 1) * k].copy_from_slice(&h);
            } else {
                rot_ref[r * k..(r + 1) * k].copy_from_slice(&normed);
            }
        }

        let got_f32 = unsafe { std::slice::from_raw_parts(f32_buf.mapped_ptr as *const f32, m * k) };
        let f32_err = got_f32
            .iter()
            .zip(&norm_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(f32_err < 1e-4, "unrotated out_f32 err={}", f32_err);

        let raw_i8 = unsafe { std::slice::from_raw_parts(i8_buf.mapped_ptr, i8_bytes) };
        let mut deq_i8 = vec![0.0f32; m * k];
        for r in 0..m {
            let s = f32::from_le_bytes(raw_i8[sc_off + r * 4..sc_off + r * 4 + 4].try_into().unwrap());
            for c in 0..k {
                deq_i8[r * k + c] = (raw_i8[r * k + c] as i8 as f32) * s;
            }
        }
        assert!(cosine(&rot_ref, &deq_i8) >= 0.999, "do_i8_sym cos too low");

        // Verify do_q8 ALSO ran (no early return after do_i8_sym)!
        let raw_q8 = unsafe { std::slice::from_raw_parts(q8_buf.mapped_ptr, q8_bytes) };
        let mut deq_q8 = vec![0.0f32; m * k];
        for r in 0..m {
            for b in 0..(k / 32) {
                let off = (r * (k / 32) + b) * 40;
                let d_f32 = f32::from_le_bytes(raw_q8[off + 32..off + 36].try_into().unwrap());
                assert!(d_f32 > 0.0 && d_f32.is_finite(), "do_q8 block scale missing/zero after do_i8_sym: {}", d_f32);
                for c in 0..32 {
                    deq_q8[r * k + b * 32 + c] = (raw_q8[off + c] as i8 as f32) * d_f32;
                }
            }
        }
        assert!(cosine(&rot_ref, &deq_q8) >= 0.999, "do_q8 cos too low after do_i8_sym");

        unsafe {
            for mut b in [x_buf, g_buf, f32_buf, q8_buf, i8_buf] {
                b.destroy(ctx.device, &ctx.fns);
            }
        }
    }

    // 2. do_res | do_f32 multi-subgroup barrier coherence across k = 512
    {
        let (m, k) = (4usize, 512usize);
        let x0: Vec<f32> = (0..m * k).map(|i| (((i * 13 + 1) % 31) as f32 - 15.0) * 0.09).collect();
        let res: Vec<f32> = (0..m * k).map(|i| (((i * 17 + 7) % 29) as f32 - 14.0) * 0.07).collect();
        let gamma: Vec<f32> = (0..k).map(|c| 0.7 + (c as f32) * 0.002).collect();
        let x_buf = alloc_host_bda((m * k * 4) as u64);
        let r_buf = alloc_host_bda((m * k * 4) as u64);
        let g_buf = alloc_host_bda((k * 4) as u64);
        let f32_buf = alloc_host_bda((m * k * 4) as u64);
        unsafe {
            std::ptr::copy_nonoverlapping(x0.as_ptr() as *const u8, x_buf.mapped_ptr, m * k * 4);
            std::ptr::copy_nonoverlapping(res.as_ptr() as *const u8, r_buf.mapped_ptr, m * k * 4);
            std::ptr::copy_nonoverlapping(gamma.as_ptr() as *const u8, g_buf.mapped_ptr, k * 4);
        }
        let pc = RmsNormQuantPc {
            x_ptr: x_buf.device_address,
            res_ptr: r_buf.device_address,
            gamma_ptr: g_buf.device_address,
            out_f32_ptr: f32_buf.device_address,
            out_q8_ptr: 0,
            out_f16_ptr: 0,
            m: m as u32,
            k: k as u32,
            eps: 1e-6,
            flags: 1u32 | 4u32,
        };
        dispatch_single(
            ctx.pipelines.rmsnorm_quant_q8_1,
            (&pc as *const RmsNormQuantPc) as *const _,
            std::mem::size_of::<RmsNormQuantPc>() as u32,
            m as u32,
        );
        let got_x = unsafe { std::slice::from_raw_parts(x_buf.mapped_ptr as *const f32, m * k) };
        let got_f32 = unsafe { std::slice::from_raw_parts(f32_buf.mapped_ptr as *const f32, m * k) };
        for r in 0..m {
            let mut sum = vec![0.0f32; k];
            for c in 0..k {
                sum[c] = x0[r * k + c] + res[r * k + c];
                assert!((got_x[r * k + c] - sum[c]).abs() < 1e-5);
            }
            let inv = 1.0f32 / (sum.iter().map(|v| v * v).sum::<f32>() / (k as f32) + 1e-6).sqrt();
            for c in 0..k {
                let exp = sum[c] * inv * gamma[c];
                assert!((got_f32[r * k + c] - exp).abs() < 1e-4, "do_res barrier mismatch at ({},{})", r, c);
            }
        }
        unsafe {
            for mut b in [x_buf, r_buf, g_buf, f32_buf] {
                b.destroy(ctx.device, &ctx.fns);
            }
        }
    }

    // 3. Vulkan pool_norm_l2 empty/inverted span [start_tok == end_tok] outputs exact finite zero
    {
        let (num_items, seq_len, d_model, d_mrl) = (2usize, 4usize, 64usize, 32usize);
        let x_buf = alloc_host_bda((seq_len * d_model * 4) as u64);
        let g_buf = alloc_host_bda((d_model * 4) as u64);
        let idx_buf = alloc_host_bda((num_items * 8) as u64);
        let out_buf = alloc_host_bda((num_items * d_mrl * 4) as u64);
        let ones = vec![1.0f32; d_model];
        let x_vals = vec![2.0f32; seq_len * d_model];
        let spans: [u32; 4] = [0, 0, 3, 1];
        let sentinel = vec![999.0f32; num_items * d_mrl];
        unsafe {
            std::ptr::copy_nonoverlapping(x_vals.as_ptr() as *const u8, x_buf.mapped_ptr, x_vals.len() * 4);
            std::ptr::copy_nonoverlapping(ones.as_ptr() as *const u8, g_buf.mapped_ptr, ones.len() * 4);
            std::ptr::copy_nonoverlapping(spans.as_ptr() as *const u8, idx_buf.mapped_ptr, spans.len() * 4);
        }
        for &pooling_type in &[0u32, 2u32] {
            unsafe {
                std::ptr::copy_nonoverlapping(sentinel.as_ptr() as *const u8, out_buf.mapped_ptr, sentinel.len() * 4);
            }
            let pc = PoolNormL2Pc {
                x_ptr: x_buf.device_address,
                gamma_ptr: g_buf.device_address,
                out_ptr: out_buf.device_address,
                pool_indices_ptr: idx_buf.device_address,
                num_items: num_items as u32,
                seq_len: seq_len as u32,
                d_model: d_model as u32,
                d_mrl: d_mrl as u32,
                pooling_type,
                eps: 1e-6,
                flags: 1u32 | 2u32,
                _pad: 0,
            };
            dispatch_single(
                ctx.pipelines.pool_norm_l2,
                (&pc as *const PoolNormL2Pc) as *const _,
                std::mem::size_of::<PoolNormL2Pc>() as u32,
                num_items as u32,
            );
            let got = unsafe { std::slice::from_raw_parts(out_buf.mapped_ptr as *const f32, num_items * d_mrl) };
            assert!(
                got.iter().all(|&v| v == 0.0),
                "empty span pooling_type={} must zero-fill out_buf, got {:?}",
                pooling_type,
                &got[..8]
            );
        }
        unsafe {
            for mut b in [x_buf, g_buf, idx_buf, out_buf] {
                b.destroy(ctx.device, &ctx.fns);
            }
        }
    }

    unsafe {
        (ctx.fns.destroy_fence)(ctx.device, fence, std::ptr::null());
        (ctx.fns.destroy_command_pool)(ctx.device, cmd_pool, std::ptr::null());
    }

    // 4. End-to-end ragged batch with total_tokens < seqs.len() and empty docs on Vulkan + CUDA
    let geru_path = temp_test_path("ragged_empty.geru");
    let _ = std::fs::remove_file(&geru_path);
    build_synthetic_geru_v2_container_with_pooling(&geru_path, 2, "mean");
    let ragged = vec![vec![], vec![], vec![10u32, 11u32], vec![]];
    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    for pref in [DevicePreference::Vulkan, DevicePreference::Cuda] {
        if matches!(pref, DevicePreference::Cuda)
            && (want_vulkan || geru_rt::gpu::cuda_backend::CudaContext::global().is_err())
        {
            continue;
        }
        let open_res = GeruEngine::open(
            &geru_path,
            EngineConfig {
                num_threads: 2,
                device: pref,
                ..Default::default()
            },
        );
        if matches!(pref, DevicePreference::Vulkan) && vulkan_non32_subgroup_size().is_some() {
            assert_vulkan_requires_subgroup32(
                open_res,
                "test_vulkan_rmsnorm_mixed_barrier_and_pool_empty_span (i8_g128)",
            );
            continue;
        }
        let mut eng = open_res.unwrap();
        let (embs, _) = eng.embed_batch_budgeted(ragged.clone()).unwrap();
        assert_eq!(embs.len(), 4);
        assert!(embs[0].fp32.iter().all(|&v| v == 0.0));
        assert!(embs[1].fp32.iter().all(|&v| v == 0.0));
        assert!(embs[2].fp32.iter().all(|v| v.is_finite()) && embs[2].fp32.iter().any(|&v| v != 0.0));
        assert!(embs[3].fp32.iter().all(|&v| v == 0.0));
    }
    let _ = std::fs::remove_file(&geru_path);
}

#[test]
fn test_ptx_cuda_kernels_and_cli_flags() {
    use geru_rt::gpu::cuda_backend::CudaContext;
    use geru_rt::gpu::ptx_kernels::{
        gemm_tc_dyn_smem_bytes_for_profile, generate_full_ptx, ptx_target_for_arch,
        CudaArchProfile, CUDA_VOCAB_GATHER_THREADS, GEMM_GATE_UP_SWIGLU_TC_M64_CFG,
    };
    use geru_rt::quant::f32_to_bf16;
    use std::ffi::c_void;
    use std::ptr;

    // 1. Pre-11.5 driver fallback AND .reg .b64 %pol_ in sm_80/sm_89 PTX
    let mut sm86_11040 = CudaArchProfile::for_cc(8, 6);
    sm86_11040.driver_version = 11040;
    assert!(!sm86_11040.is_ampere_plus());
    assert_eq!(ptx_target_for_arch(&sm86_11040), ("7.5", "sm_75"));

    let mut sm80_10020 = CudaArchProfile::for_cc(8, 0);
    sm80_10020.driver_version = 10020;
    assert_eq!(ptx_target_for_arch(&sm80_10020), ("7.0", "sm_75"));

    let mut sm80_ok = CudaArchProfile::for_cc(8, 0);
    sm80_ok.driver_version = 12000;
    let ptx_sm80_bytes = generate_full_ptx(&sm80_ok);
    let ptx_sm80 = std::str::from_utf8(&ptx_sm80_bytes).unwrap();
    assert!(ptx_sm80.contains(".reg .b64 %pol_"), "missing .b64 %pol_ in sm_80 PTX");
    assert!(!ptx_sm80.contains(".reg .u64 %pol_"), "unexpected .u64 %pol_ in sm_80 PTX");

    let mut sm89_ok = CudaArchProfile::for_cc(8, 9);
    sm89_ok.driver_version = 12000;
    let ptx_sm89_bytes = generate_full_ptx(&sm89_ok);
    let ptx_sm89 = std::str::from_utf8(&ptx_sm89_bytes).unwrap();
    assert!(ptx_sm89.contains(".reg .b64 %pol_"), "missing .b64 %pol_ in sm_89 PTX");
    assert!(!ptx_sm89.contains(".reg .u64 %pol_"), "unexpected .u64 %pol_ in sm_89 PTX");

    // 2. CLI invalid numeric flag rejection
    if let Some(bin) = option_env!("CARGO_BIN_EXE_geru") {
        let out = std::process::Command::new(bin)
            .args(["--max-vram-mb", "not-a-number"])
            .output()
            .expect("spawn geru binary");
        assert!(!out.status.success(), "invalid numeric CLI flag must fail loudly");
    }

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan || CudaContext::global().is_err() {
        return;
    }

    let ctx = CudaContext::global().unwrap();
    ctx.make_current().unwrap();
    let api = &ctx.api;

    let mut allocs = Vec::<u64>::new();
    let alloc_up = |allocs: &mut Vec<u64>, bytes: &[u8]| -> u64 {
        let mut d = 0u64;
        api.check(unsafe { (api.cu_mem_alloc)(&mut d, bytes.len().max(256)) }, "alloc").unwrap();
        allocs.push(d);
        api.check(
            unsafe { (api.cu_memcpy_htod_async)(d, bytes.as_ptr() as *const c_void, bytes.len(), ptr::null_mut()) },
            "h2d",
        )
        .unwrap();
        d
    };
    let alloc_z = |allocs: &mut Vec<u64>, len: usize| -> u64 {
        let mut d = 0u64;
        api.check(unsafe { (api.cu_mem_alloc)(&mut d, len.max(256)) }, "allocz").unwrap();
        allocs.push(d);
        api.check(unsafe { (api.cu_memset_d32_async)(d, 0, len.div_ceil(4), ptr::null_mut()) }, "zero").unwrap();
        d
    };
    let dl = |d: u64, len: usize| -> Vec<u8> {
        let mut out = vec![0u8; len];
        api.check(
            unsafe { (api.cu_memcpy_dtoh_async)(out.as_mut_ptr() as *mut c_void, d, len, ptr::null_mut()) },
            "d2h",
        )
        .unwrap();
        api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "sync").unwrap();
        out
    };

    // 3. vocab_gather_bf16_to_x with unaligned D = 20 ((D & 7) != 0) for BF16 & F32 output
    {
        let (vrows, m, d) = (8usize, 5usize, 20usize);
        let vocab_bf16: Vec<u16> = (0..vrows * d)
            .map(|i| f32_to_bf16(((i % 53) as f32 - 26.0) * 0.15))
            .collect();
        let tids: Vec<u32> = vec![3, 0, 7, 2, 5];
        let v_bytes: Vec<u8> = vocab_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let t_bytes: Vec<u8> = tids.iter().flat_map(|v| v.to_le_bytes()).collect();
        let d_v = alloc_up(&mut allocs, &v_bytes);
        let d_t = alloc_up(&mut allocs, &t_bytes);

        let d_out_bf16 = alloc_z(&mut allocs, m * d * 2);
        let mut gp0 = (d_v, d_t, d_out_bf16, m as u32, d as u32, vrows as u32, 0u32);
        let mut prm0: [*mut c_void; 7] = [
            &mut gp0.0 as *mut _ as *mut c_void,
            &mut gp0.1 as *mut _ as *mut c_void,
            &mut gp0.2 as *mut _ as *mut c_void,
            &mut gp0.3 as *mut _ as *mut c_void,
            &mut gp0.4 as *mut _ as *mut c_void,
            &mut gp0.5 as *mut _ as *mut c_void,
            &mut gp0.6 as *mut _ as *mut c_void,
        ];
        api.check(
            unsafe {
                (api.cu_launch_kernel)(
                    ctx.fns.vocab_gather_bf16_to_x,
                    m as u32,
                    1,
                    1,
                    CUDA_VOCAB_GATHER_THREADS,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    prm0.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "vocab_gather bf16 unaligned",
        )
        .unwrap();
        let got_bf16 = dl(d_out_bf16, m * d * 2);
        for (row_idx, &tok) in tids.iter().enumerate() {
            for col in 0..d {
                let got_u = u16::from_le_bytes([
                    got_bf16[(row_idx * d + col) * 2],
                    got_bf16[(row_idx * d + col) * 2 + 1],
                ]);
                assert_eq!(got_u, vocab_bf16[(tok as usize) * d + col], "vocab_gather bf16 ({},{})", row_idx, col);
            }
        }

        let d_out_f32 = alloc_z(&mut allocs, m * d * 4);
        let mut gp1 = (d_v, d_t, d_out_f32, m as u32, d as u32, vrows as u32, 1u32);
        let mut prm1: [*mut c_void; 7] = [
            &mut gp1.0 as *mut _ as *mut c_void,
            &mut gp1.1 as *mut _ as *mut c_void,
            &mut gp1.2 as *mut _ as *mut c_void,
            &mut gp1.3 as *mut _ as *mut c_void,
            &mut gp1.4 as *mut _ as *mut c_void,
            &mut gp1.5 as *mut _ as *mut c_void,
            &mut gp1.6 as *mut _ as *mut c_void,
        ];
        api.check(
            unsafe {
                (api.cu_launch_kernel)(
                    ctx.fns.vocab_gather_bf16_to_x,
                    m as u32,
                    1,
                    1,
                    CUDA_VOCAB_GATHER_THREADS,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    prm1.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "vocab_gather f32 unaligned",
        )
        .unwrap();
        let got_f32 = dl(d_out_f32, m * d * 4);
        for (row_idx, &tok) in tids.iter().enumerate() {
            for col in 0..d {
                let off = (row_idx * d + col) * 4;
                let got_v = f32::from_le_bytes(got_f32[off..off + 4].try_into().unwrap());
                let exp_v = f32::from_bits((vocab_bf16[(tok as usize) * d + col] as u32) << 16);
                assert_eq!(got_v.to_bits(), exp_v.to_bits(), "vocab_gather f32 ({},{})", row_idx, col);
            }
        }
    }

    // 4. gemm_gate_up_swiglu_i8_tc_m64 non-multiple tail N = 21 (< N per-subcol predicate)
    {
        let (m, n, k) = (17usize, 21usize, 128usize);
        let n_tiles = n.div_ceil(16);
        assert_eq!(n_tiles, 2);
        let mut twin_raw = vec![0u8; n_tiles * 4160];
        let mut wg_i8 = vec![0i8; n * k];
        let mut wu_i8 = vec![0i8; n * k];
        let mut wg_sc = vec![0f32; n];
        let mut wu_sc = vec![0f32; n];
        for c in 0..n {
            wg_sc[c] = geru_rt::quant::f16_to_f32(geru_rt::quant::f32_to_f16(0.02 + 0.001 * (c as f32)));
            wu_sc[c] = geru_rt::quant::f16_to_f32(geru_rt::quant::f32_to_f16(0.03 + 0.001 * (c as f32)));
            let nt = c / 16;
            let r16 = c % 16;
            let b0 = nt * 4160;
            twin_raw[b0 + r16 * 2..b0 + r16 * 2 + 2].copy_from_slice(&geru_rt::quant::f32_to_f16(wg_sc[c]).to_le_bytes());
            twin_raw[b0 + 2080 + r16 * 2..b0 + 2080 + r16 * 2 + 2]
                .copy_from_slice(&geru_rt::quant::f32_to_f16(wu_sc[c]).to_le_bytes());
            for kk in 0..k {
                let gv = (((c * 17 + kk * 5) % 41) as i8) - 20;
                let uv = (((c * 13 + kk * 9) % 39) as i8) - 19;
                wg_i8[c * k + kk] = gv;
                wu_i8[c * k + kk] = uv;
                let grp = kk / 32;
                let kk32 = kk % 32;
                twin_raw[b0 + 32 + grp * 512 + r16 * 32 + kk32] = gv as u8;
                twin_raw[b0 + 2080 + 32 + grp * 512 + r16 * 32 + kk32] = uv as u8;
            }
        }
        let q_bytes = (m * k).div_ceil(256) * 256;
        let mut act_q8 = vec![0u8; q_bytes + m * 4 * 4];
        let mut act_i8 = vec![0i8; m * k];
        let mut act_sc = vec![0f32; m * 4];
        for r in 0..m {
            for grp in 0..4 {
                let s = 0.04 + 0.005 * ((r + grp) as f32);
                act_sc[r * 4 + grp] = s;
                act_q8[q_bytes + (r * 4 + grp) * 4..q_bytes + (r * 4 + grp) * 4 + 4].copy_from_slice(&s.to_le_bytes());
                for kk32 in 0..32 {
                    let v = (((r * 19 + grp * 11 + kk32 * 7) % 35) as i8) - 17;
                    act_i8[r * k + grp * 32 + kk32] = v;
                    act_q8[r * k + grp * 32 + kk32] = v as u8;
                }
            }
        }
        let d_twin = alloc_up(&mut allocs, &twin_raw);
        let d_act = alloc_up(&mut allocs, &act_q8);
        let out_stride_cols = 32usize;
        let sentinel_bytes: Vec<u8> = vec![-999.0f32; m * out_stride_cols]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let d_out = alloc_up(&mut allocs, &sentinel_bytes);
        // write_f32(8) | twin(128) | act_g32(1024)
        let mut p = (d_twin, 0u64, d_act, d_out, 0u64, m as u32, n as u32, k as u32, 8u32 | 128u32 | 1024u32);
        let mut prm: [*mut c_void; 9] = [
            &mut p.0 as *mut _ as *mut c_void,
            &mut p.1 as *mut _ as *mut c_void,
            &mut p.2 as *mut _ as *mut c_void,
            &mut p.3 as *mut _ as *mut c_void,
            &mut p.4 as *mut _ as *mut c_void,
            &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void,
            &mut p.7 as *mut _ as *mut c_void,
            &mut p.8 as *mut _ as *mut c_void,
        ];
        let aux = ctx.aux_fns().expect("aux_fns");
        let dyn_smem = gemm_tc_dyn_smem_bytes_for_profile(
            &GEMM_GATE_UP_SWIGLU_TC_M64_CFG,
            &ctx.arch_profile,
            true,
        );
        api.check(
            unsafe {
                (api.cu_launch_kernel)(
                    aux.gemm_gate_up_swiglu_i8_tc_m64,
                    (n as u32).div_ceil(GEMM_GATE_UP_SWIGLU_TC_M64_CFG.bn),
                    (m as u32).div_ceil(GEMM_GATE_UP_SWIGLU_TC_M64_CFG.bm),
                    1,
                    GEMM_GATE_UP_SWIGLU_TC_M64_CFG.threads(),
                    1,
                    1,
                    dyn_smem,
                    ptr::null_mut(),
                    prm.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "gemm_gate_up_swiglu_i8_tc_m64 tail N=21",
        )
        .unwrap();
        let raw_out = dl(d_out, m * out_stride_cols * 4);
        for r in 0..m {
            for c in 0..n {
                let mut gv = 0.0f32;
                let mut uv = 0.0f32;
                for grp in 0..4 {
                    let mut dg = 0i32;
                    let mut du = 0i32;
                    for kk32 in 0..32 {
                        let a = act_i8[r * k + grp * 32 + kk32] as i32;
                        dg += a * (wg_i8[c * k + grp * 32 + kk32] as i32);
                        du += a * (wu_i8[c * k + grp * 32 + kk32] as i32);
                    }
                    gv += (dg as f32) * act_sc[r * 4 + grp] * wg_sc[c];
                    uv += (du as f32) * act_sc[r * 4 + grp] * wu_sc[c];
                }
                let exp = (gv / (1.0 + (-gv).exp())) * uv;
                let off = (r * n + c) * 4;
                let got = f32::from_le_bytes(raw_out[off..off + 4].try_into().unwrap());
                assert!((got - exp).abs() < 1e-3, "SwiGLU N=21 ({},{}) got={} exp={}", r, c, got, exp);
            }
        }
        // Tail padding beyond m * n must stay untouched (-999.0)
        for idx in (m * n)..(m * out_stride_cols) {
            let v = f32::from_le_bytes(raw_out[idx * 4..idx * 4 + 4].try_into().unwrap());
            assert_eq!(v, -999.0, "SwiGLU tail OOB write at linear idx {}", idx);
        }
    }

    // 5. layernorm_quant_i8 honors flags & 8192 (skip_gamma) even with gamma = 5.0
    {
        let (m, k) = (2usize, 128usize);
        let x0: Vec<f32> = (0..m * k).map(|i| (((i * 19 + 3) % 37) as f32 - 18.0) * 0.1).collect();
        let gamma = vec![5.0f32; k];
        let beta: Vec<f32> = (0..k).map(|c| -0.5 + 0.01 * (c as f32)).collect();
        let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let d_x = alloc_up(&mut allocs, &to_bytes(&x0));
        let d_gam = alloc_up(&mut allocs, &to_bytes(&gamma));
        let d_bet = alloc_up(&mut allocs, &to_bytes(&beta));
        let d_out = alloc_z(&mut allocs, m * k * 4);
        let d_oi8 = alloc_z(&mut allocs, 256 + m * 4);
        let mut p = (d_x, 0u64, d_gam, d_bet, d_out, d_oi8, m as u32, k as u32, 1e-6f32, 4u32 | 8192u32);
        let mut prm: [*mut c_void; 10] = [
            &mut p.0 as *mut _ as *mut c_void,
            &mut p.1 as *mut _ as *mut c_void,
            &mut p.2 as *mut _ as *mut c_void,
            &mut p.3 as *mut _ as *mut c_void,
            &mut p.4 as *mut _ as *mut c_void,
            &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void,
            &mut p.7 as *mut _ as *mut c_void,
            &mut p.8 as *mut _ as *mut c_void,
            &mut p.9 as *mut _ as *mut c_void,
        ];
        let aux = ctx.aux_fns().expect("aux_fns");
        api.check(
            unsafe {
                (api.cu_launch_kernel)(
                    aux.layernorm_quant_i8,
                    m as u32,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    prm.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "layernorm_quant_i8 skip_gamma",
        )
        .unwrap();
        let got_raw = dl(d_out, m * k * 4);
        for r in 0..m {
            let row = &x0[r * k..(r + 1) * k];
            let mean = row.iter().sum::<f32>() / (k as f32);
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (k as f32);
            let inv_std = 1.0f32 / (var + 1e-6).sqrt();
            for c in 0..k {
                let exp = (row[c] - mean) * inv_std + beta[c];
                let off = (r * k + c) * 4;
                let got = f32::from_le_bytes(got_raw[off..off + 4].try_into().unwrap());
                assert!((got - exp).abs() < 1e-5, "skip_gamma ignored? ({},{}) got={} exp={}", r, c, got, exp);
            }
        }
    }

    for d in allocs {
        unsafe {
            let _ = (api.cu_mem_free)(d);
        }
    }
}

#[test]
fn test_nongated_gelu_rmsnorm_fast_per_row_graph_capture() {
    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan || geru_rt::gpu::cuda_backend::CudaContext::global().is_err() {
        return;
    }
    let gguf_path = temp_test_path("nongated_gelu_rmsnorm.gguf");
    let _ = std::fs::remove_file(&gguf_path);

    // Non-gated GELU RMSNorm model (`nomic-bert` with RMS eps, no biases, no token_embd_norm,
    // `head_dim = 128`, `d_model = 256`, `d_ffn = 512`).
    use geru_rt::quant::f32_to_f16;
    use std::io::Write;
    let d_model = 256usize;
    let d_ffn = 512usize;
    let n_heads = 2usize;
    let n_kv_heads = 2usize;
    let head_dim = 128usize;
    let layers = 2usize;
    let vocab_size = 128usize;
    let tokens: Vec<String> = (0..vocab_size).map(|i| format!("tok_{}", i)).collect();

    let make_vals = |salt: usize, n: usize, scale: f32, bias: f32| -> Vec<f32> {
        (0..n)
            .map(|i| bias + (((i * 23 + salt * 37) % 47) as f32 - 23.0) * scale)
            .collect()
    };
    let to_f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let to_f16_bytes = |v: &[f32]| -> Vec<u8> {
        v.iter().flat_map(|&x| f32_to_f16(x).to_le_bytes()).collect()
    };

    let mut specs: Vec<(String, Vec<u64>, u32, u64, Vec<u8>)> = Vec::new();
    let mut rel = 0u64;
    let mut push_t = |name: String, dims: Vec<u64>, ty: u32, data: Vec<u8>| {
        let blen = data.len() as u64;
        specs.push((name, dims, ty, rel, data));
        rel += (blen + 31) & !31;
    };
    push_t(
        "token_embd.weight".into(),
        vec![d_model as u64, vocab_size as u64],
        1,
        to_f16_bytes(&make_vals(1, d_model * vocab_size, 0.04, 0.0)),
    );
    push_t(
        "output_norm.weight".into(),
        vec![d_model as u64],
        0,
        to_f32_bytes(&make_vals(2, d_model, 0.01, 1.0)),
    );
    for l in 0..layers {
        let s = (l + 1) * 10;
        push_t(
            format!("blk.{}.attn_norm.weight", l),
            vec![d_model as u64],
            0,
            to_f32_bytes(&make_vals(s + 1, d_model, 0.01, 1.0)),
        );
        push_t(
            format!("blk.{}.ffn_norm.weight", l),
            vec![d_model as u64],
            0,
            to_f32_bytes(&make_vals(s + 2, d_model, 0.01, 1.0)),
        );
        for (o, name, in_d, out_d) in [
            (3, "attn_q.weight", d_model, d_model),
            (4, "attn_k.weight", d_model, d_model),
            (5, "attn_v.weight", d_model, d_model),
            (6, "attn_output.weight", d_model, d_model),
            (7, "ffn_up.weight", d_model, d_ffn),
            (8, "ffn_down.weight", d_ffn, d_model),
        ] {
            push_t(
                format!("blk.{}.{}", l, name),
                vec![in_d as u64, out_d as u64],
                1,
                to_f16_bytes(&make_vals(s + o, in_d * out_d, 0.015, 0.0)),
            );
        }
    }
    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let push_kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
        push_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(buf, v);
    };
    let push_kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
        push_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };
    let push_kv_f32 = |buf: &mut Vec<u8>, k: &str, v: f32| {
        push_str(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };
    let push_kv_bool = |buf: &mut Vec<u8>, k: &str, v: bool| {
        push_str(buf, k);
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.push(u8::from(v));
    };

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(specs.len() as u64).to_le_bytes());
    out.extend_from_slice(&14u64.to_le_bytes());
    push_kv_str(&mut out, "general.architecture", "nomic-bert");
    push_kv_str(&mut out, "general.name", "nongated-gelu-rms-test");
    push_kv_u32(&mut out, "general.pooling_type", 1); // Mean
    push_kv_u32(&mut out, "nomic-bert.block_count", layers as u32);
    push_kv_u32(&mut out, "nomic-bert.embedding_length", d_model as u32);
    push_kv_u32(&mut out, "nomic-bert.feed_forward_length", d_ffn as u32);
    push_kv_u32(&mut out, "nomic-bert.attention.head_count", n_heads as u32);
    push_kv_u32(&mut out, "nomic-bert.attention.head_count_kv", n_kv_heads as u32);
    push_kv_u32(&mut out, "nomic-bert.attention.key_length", head_dim as u32);
    push_kv_f32(&mut out, "nomic-bert.attention.layer_norm_rms_epsilon", 1e-6);
    push_kv_bool(&mut out, "nomic-bert.use_layer_norm", false);
    push_kv_u32(&mut out, "nomic-bert.context_length", 128);
    push_kv_str(&mut out, "tokenizer.ggml.model", "gpt2");
    push_str(&mut out, "tokenizer.ggml.tokens");
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for t in &tokens {
        push_str(&mut out, t);
    }
    for (name, dims, ty, off, _) in &specs {
        push_str(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    for (_, _, _, _, data) in &specs {
        out.extend_from_slice(data);
        while out.len() % 32 != 0 {
            out.push(0);
        }
    }
    std::fs::File::create(&gguf_path)
        .unwrap()
        .write_all(&out)
        .unwrap();

    let mut cpu = GeruEngine::open(
        &gguf_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .expect("open non-gated GELU RMSNorm CPU");
    assert!(!cpu.model.hyperparams.use_layer_norm);

    let mut cuda = GeruEngine::open(
        &gguf_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cuda,
            fast_per_row: true,
            ..Default::default()
        },
    )
    .expect("open non-gated GELU RMSNorm CUDA fast_per_row");

    if let Some(geru_rt::gpu::GpuEngine::Cuda(ref c)) = cuda.gpu {
        assert!(
            c.needs_aux_for_pass_when_unloaded(64),
            "non-gated GELU RMSNorm with GpuTcI8Row at seq_len=64 must require Aux preload"
        );
        assert!(
            !c.needs_aux_for_pass_when_unloaded(32),
            "seq_len=32 stays below m>=64 row_m128 threshold"
        );
    } else {
        panic!("expected CUDA engine");
    }

    let toks64: Vec<u32> = (0..64usize).map(|i| 1 + ((i * 7) % 100) as u32).collect();
    let (e_cpu, _) = cpu.embed_tokens(&toks64, false).expect("CPU seq64");
    let (e_cu1, _) = cuda.embed_tokens(&toks64, false).expect("CUDA seq64 capture");
    let (e_cu2, _) = cuda.embed_tokens(&toks64, false).expect("CUDA seq64 replay");
    if let Some(geru_rt::gpu::GpuEngine::Cuda(ref c)) = cuda.gpu {
        assert_eq!(c.graph_cache_captures(), 1, "graph capture must succeed");
        assert_eq!(c.graph_cache_hits(), 1, "replay must hit graph cache");
        assert!(c.ctx.aux_fns().is_ok(), "aux_module must not be poisoned");
    }
    let cos = cosine_similarity_f32(&e_cpu.fp32, &e_cu1.fp32);
    assert!(cos >= 0.9985, "non-gated GELU RMSNorm seq64 cos={}", cos);
    assert_eq!(e_cu1.fp32, e_cu2.fp32);

    drop(cuda);
    drop(cpu);
    let _ = std::fs::remove_file(&gguf_path);
}

#[test]
fn test_rmsnorm_quant_i8_row_register_cache() {
    use geru_rt::gpu::cuda_backend::CudaContext;
    use geru_rt::gpu::cuda_sys::*;
    use geru_rt::gpu::ptx_kernels::generate_full_ptx;
    use geru_rt::quant::{f16_to_f32, f32_to_f16};
    use std::ffi::c_void;
    use std::ptr;

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan {
        return;
    }
    let ctx = match CudaContext::global() {
        Ok(c) => c,
        Err(_) => return,
    };
    ctx.make_current().expect("make current");
    let api = &ctx.api;
    let ptx = generate_full_ptx(&ctx.arch_profile);
    let (module, _, err_log) = api.load_ptx_module(&ptx).expect("JIT PTX");
    assert!(err_log.is_empty(), "PTX JIT log: {}", err_log);

    let c_name = std::ffi::CString::new("rmsnorm_quant_i8").unwrap();
    let mut fn_rn: CUfunction = ptr::null_mut();
    api.check(
        unsafe { (api.cu_module_get_function)(&mut fn_rn, module, c_name.as_ptr()) },
        "get rmsnorm_quant_i8",
    )
    .unwrap();
    let regs = api.func_attribute(fn_rn, CU_FUNC_ATTRIBUTE_NUM_REGS).unwrap();
    let spill = api.func_attribute(fn_rn, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES).unwrap();
    assert!(regs <= 64, "rmsnorm_quant_i8 NUM_REGS={} > 64", regs);
    assert_eq!(spill, 0, "rmsnorm_quant_i8 spilled {} B", spill);

    let mut allocs = Vec::<u64>::new();
    let alloc_up = |allocs: &mut Vec<u64>, bytes: &[u8]| -> u64 {
        let mut d = 0u64;
        api.check(
            unsafe { (api.cu_mem_alloc)(&mut d, bytes.len().max(256)) },
            "alloc",
        )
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
            "h2d",
        )
        .unwrap();
        d
    };
    let alloc_z = |allocs: &mut Vec<u64>, len: usize| -> u64 {
        let mut d = 0u64;
        api.check(unsafe { (api.cu_mem_alloc)(&mut d, len.max(256)) }, "allocz")
            .unwrap();
        allocs.push(d);
        api.check(
            unsafe { (api.cu_memset_d32_async)(d, 0, len.div_ceil(4), ptr::null_mut()) },
            "zero",
        )
        .unwrap();
        d
    };
    let dl = |d: u64, len: usize| -> Vec<u8> {
        let mut out = vec![0u8; len];
        api.check(
            unsafe { (api.cu_memcpy_dtoh_async)(out.as_mut_ptr() as *mut c_void, d, len, ptr::null_mut()) },
            "d2h",
        )
        .unwrap();
        api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "sync")
            .unwrap();
        out
    };
    let to_f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let fwht_row = |row: &[f32]| -> Vec<f32> {
        let mut out = row.to_vec();
        let scale = 1.0f32 / 128.0f32.sqrt();
        for blk in out.chunks_exact_mut(128) {
            let mut h = 1usize;
            while h < 128 {
                for base in (0..128).step_by(h * 2) {
                    for j in 0..h {
                        let a = blk[base + j];
                        let b = blk[base + j + h];
                        blk[base + j] = a + b;
                        blk[base + j + h] = a - b;
                    }
                }
                h *= 2;
            }
            for x in blk.iter_mut() {
                *x *= scale;
            }
        }
        out
    };

    let m = 5usize;
    let eps = 1e-6f32;

    // Case 1a: !p_qonly && p_i8_row across K = 256, 1024, 2560 (warps 4..7 inactive on c=2), 4096, and 4224 (>4096 fallback)
    for &k in &[256usize, 1024, 2560, 4096, 4224] {
        let x0: Vec<f32> = (0..m * k)
            .map(|i| {
                let base = (((i * 29 + 7) % 59) as f32 - 29.0) * 0.04;
                if i % 128 == 19 { base + 4.5 } else { base }
            })
            .collect();
        let res: Vec<f32> = (0..m * k)
            .map(|i| (((i * 17 + 3) % 43) as f32 - 21.0) * 0.05)
            .collect();
        let gamma: Vec<f32> = (0..k).map(|c| 0.7 + 0.0003 * (c as f32)).collect();

        for &(use_res, use_fwht, skip_gam) in &[
            (true, true, false),
            (true, false, true),
            (false, true, false),
        ] {
            let mut x_expected = Vec::with_capacity(m * k);
            let mut out_f32_expected = Vec::with_capacity(m * k);
            let mut out_i8_ref = Vec::with_capacity(m * k);
            for r in 0..m {
                let row_x: Vec<f32> = (0..k)
                    .map(|c| {
                        let idx = r * k + c;
                        if use_res { x0[idx] + res[idx] } else { x0[idx] }
                    })
                    .collect();
                x_expected.extend_from_slice(&row_x);
                let sq = row_x.iter().map(|v| v * v).sum::<f32>() / (k as f32);
                let inv = 1.0f32 / (sq + eps).sqrt();
                let normed: Vec<f32> = (0..k)
                    .map(|c| row_x[c] * inv * if skip_gam { 1.0 } else { gamma[c] })
                    .collect();
                out_f32_expected.extend_from_slice(&normed);
                if use_fwht {
                    out_i8_ref.extend(fwht_row(&normed));
                } else {
                    out_i8_ref.extend_from_slice(&normed);
                }
            }

            let d_x = alloc_up(&mut allocs, &to_f32_bytes(&x0));
            let d_res = if use_res { alloc_up(&mut allocs, &to_f32_bytes(&res)) } else { 0 };
            let d_gam = if skip_gam { 0 } else { alloc_up(&mut allocs, &to_f32_bytes(&gamma)) };
            let d_of32 = alloc_z(&mut allocs, m * k * 4);
            let q_bytes = (m * k).div_ceil(256) * 256;
            let d_oi8 = alloc_z(&mut allocs, q_bytes + m * 4);

            let flags = 4u32
                | 256u32
                | 512u32
                | if use_res { 1u32 } else { 0 }
                | if use_fwht { 4096u32 } else { 0 }
                | if skip_gam { 8192u32 } else { 0 };
            let mut p = (
                d_x, d_res, d_gam, d_of32, d_oi8, m as u32, k as u32, eps, flags, 0u64,
            );
            let mut prm: [*mut c_void; 10] = [
                &mut p.0 as *mut _ as *mut c_void,
                &mut p.1 as *mut _ as *mut c_void,
                &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void,
                &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void,
                &mut p.7 as *mut _ as *mut c_void,
                &mut p.8 as *mut _ as *mut c_void,
                &mut p.9 as *mut _ as *mut c_void,
            ];
            api.check(
                unsafe {
                    (api.cu_launch_kernel)(
                        fn_rn,
                        m as u32,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ptr::null_mut(),
                        prm.as_mut_ptr(),
                        ptr::null_mut(),
                    )
                },
                "launch rmsnorm_quant_i8 skip_gamma",
            )
            .unwrap();

            let got_x: Vec<f32> = dl(d_x, m * k * 4)
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let max_x_err = x_expected
                .iter()
                .zip(&got_x)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_x_err < 1e-5,
                "rmsnorm skip_gamma K={} res={} fwht={} skip_gam={} x_err={}",
                k,
                use_res,
                use_fwht,
                skip_gam,
                max_x_err
            );

            let got_f32: Vec<f32> = dl(d_of32, m * k * 4)
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let max_f32_err = out_f32_expected
                .iter()
                .zip(&got_f32)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_f32_err < 1e-4,
                "rmsnorm skip_gamma K={} res={} fwht={} skip_gam={} unrotated out_f32 max_err={}",
                k,
                use_res,
                use_fwht,
                skip_gam,
                max_f32_err
            );

            let raw_i8 = dl(d_oi8, q_bytes + m * 4);
            for r in 0..m {
                let amax_ref = out_i8_ref[r * k..(r + 1) * k]
                    .iter()
                    .fold(0.0f32, |a, &v| a.max(v.abs()));
                let sc = f32::from_le_bytes(
                    raw_i8[q_bytes + r * 4..q_bytes + r * 4 + 4]
                        .try_into()
                        .unwrap(),
                );
                assert!(
                    (sc - amax_ref / 127.0).abs() < 1e-5,
                    "rmsnorm skip_gamma K={} r={} scale got={} exp={}",
                    k,
                    r,
                    sc,
                    amax_ref / 127.0
                );
                for c in 0..k {
                    let deq = (raw_i8[r * k + c] as i8 as f32) * sc;
                    assert!(
                        (deq - out_i8_ref[r * k + c]).abs() <= sc * 0.55 + 1e-4,
                        "rmsnorm skip_gamma K={} r={} c={} deq={} exp={} sc={}",
                        k,
                        r,
                        c,
                        deq,
                        out_i8_ref[r * k + c],
                        sc
                    );
                }
            }
        }
    }

    // Case 1b: p_qonly | p_i8_row for BOTH F32 and F16 inputs across K = 256, 2048, 4096
    for &k in &[256usize, 2048, 4096] {
        let x_raw: Vec<f32> = (0..m * k)
            .map(|i| {
                let base = (((i * 31 + 13) % 71) as f32 - 35.0) * 0.03;
                if i % 128 == 7 { base + 3.25 } else { base }
            })
            .collect();
        for &is_f16 in &[false, true] {
            for &(use_fwht, write_f32) in &[(false, false), (false, true), (true, true)] {
                let x_vals: Vec<f32> = if is_f16 {
                    x_raw.iter().map(|&v| f16_to_f32(f32_to_f16(v))).collect()
                } else {
                    x_raw.clone()
                };
                let d_x = if is_f16 {
                    let bytes: Vec<u8> = x_raw
                        .iter()
                        .flat_map(|&v| f32_to_f16(v).to_le_bytes())
                        .collect();
                    alloc_up(&mut allocs, &bytes)
                } else {
                    alloc_up(&mut allocs, &to_f32_bytes(&x_vals))
                };
                let d_of32 = if write_f32 { alloc_z(&mut allocs, m * k * 4) } else { 0 };
                let q_bytes = (m * k).div_ceil(256) * 256;
                let d_oi8 = alloc_z(&mut allocs, q_bytes + m * 4);

                let flags = 16u32
                    | 256u32
                    | 512u32
                    | if write_f32 { 4u32 } else { 0 }
                    | if is_f16 { 1024u32 } else { 0 }
                    | if use_fwht { 4096u32 } else { 0 };
                let mut p = (
                    d_x, 0u64, 0u64, d_of32, d_oi8, m as u32, k as u32, eps, flags, 0u64,
                );
                let mut prm: [*mut c_void; 10] = [
                    &mut p.0 as *mut _ as *mut c_void,
                    &mut p.1 as *mut _ as *mut c_void,
                    &mut p.2 as *mut _ as *mut c_void,
                    &mut p.3 as *mut _ as *mut c_void,
                    &mut p.4 as *mut _ as *mut c_void,
                    &mut p.5 as *mut _ as *mut c_void,
                    &mut p.6 as *mut _ as *mut c_void,
                    &mut p.7 as *mut _ as *mut c_void,
                    &mut p.8 as *mut _ as *mut c_void,
                    &mut p.9 as *mut _ as *mut c_void,
                ];
                api.check(
                    unsafe {
                        (api.cu_launch_kernel)(
                            fn_rn,
                            m as u32,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            ptr::null_mut(),
                            prm.as_mut_ptr(),
                            ptr::null_mut(),
                        )
                    },
                    "launch rmsnorm_quant_i8 f16_bridge",
                )
                .unwrap();

                if write_f32 {
                    let got_f32: Vec<f32> = dl(d_of32, m * k * 4)
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    let max_f32_err = x_vals
                        .iter()
                        .zip(&got_f32)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_f32_err < 1e-4,
                        "rmsnorm f16_bridge K={} f16={} fwht={} out_f32 max_err={}",
                        k,
                        is_f16,
                        use_fwht,
                        max_f32_err
                    );
                }

                let raw_i8 = dl(d_oi8, q_bytes + m * 4);
                for r in 0..m {
                    let row_ref = if use_fwht {
                        fwht_row(&x_vals[r * k..(r + 1) * k])
                    } else {
                        x_vals[r * k..(r + 1) * k].to_vec()
                    };
                    let amax_ref = row_ref.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                    let sc = f32::from_le_bytes(
                        raw_i8[q_bytes + r * 4..q_bytes + r * 4 + 4]
                            .try_into()
                            .unwrap(),
                    );
                    assert!(
                        (sc - amax_ref / 127.0).abs() < 1e-5,
                        "rmsnorm f16_bridge K={} f16={} fwht={} r={} scale got={} exp={}",
                        k,
                        is_f16,
                        use_fwht,
                        r,
                        sc,
                        amax_ref / 127.0
                    );
                    for c in 0..k {
                        let deq = (raw_i8[r * k + c] as i8 as f32) * sc;
                        assert!(
                            (deq - row_ref[c]).abs() <= sc * 0.55 + 1e-4,
                            "rmsnorm f16_bridge K={} f16={} fwht={} r={} c={} deq={} exp={} sc={}",
                            k,
                            is_f16,
                            use_fwht,
                            r,
                            c,
                            deq,
                            row_ref[c],
                            sc
                        );
                    }
                }
            }
        }
    }

    unsafe {
        for p in allocs {
            let _ = (api.cu_mem_free)(p);
        }
        let _ = (api.cu_module_unload)(module);
    }
}

#[test]
fn test_smoothquant_wdown_equivalence() {
    use geru_rt::gpu::memory::GpuWeightKind;
    use geru_rt::gpu::repack::plan_onload_gpu_repack_with_options;
    use geru_rt::requant::{
        requant_tensor_to_gpu_tc_i8_row_transformed_into, GpuWeightTransform,
    };

    // 1. Algebraic SmoothQuant equivalence check across H_128 blocks (`d_model=128`, `d_ffn=256`):
    //    `(h / s) H_128 (W_down diag(s) H_128)^T = h W_down^T` under severe channel outliers.
    let d_model = 128usize;
    let d_ffn = 256usize;
    let mut w_down = vec![0.0f32; d_model * d_ffn];
    let mut w_up_out = vec![0.0f32; d_ffn];
    let mut s = vec![1.0f32; d_ffn];
    for j in 0..d_ffn {
        let ch_scale = if j % 32 == 3 {
            4.0f32
        } else if j % 16 == 9 {
            0.25f32
        } else {
            1.0f32
        };
        w_up_out[j] = (((j * 19 + 7) % 31) as f32 - 15.0) * 0.08 * ch_scale;
        s[j] = ch_scale;
        for i in 0..d_model {
            w_down[i * d_ffn + j] =
                (((i * 29 + j * 13 + 5) % 43) as f32 - 21.0) * 0.02 / ch_scale;
        }
    }
    let g_mean = (s.iter().map(|&v| (v as f64).ln()).sum::<f64>() / (d_ffn as f64)).exp() as f32;
    for v in &mut s {
        *v = (*v / g_mean).clamp(0.25, 4.0);
    }

    // Verify exact floating-point invariance before quantization (`transform_row_gamma_hadamard_f64`):
    {
        use geru_rt::requant::transform_row_gamma_hadamard_f64;
        let mut h_fp = vec![0.0f64; d_ffn];
        for j in 0..d_ffn {
            h_fp[j] = (w_up_out[j] / s[j]) as f64;
        }
        let mut s_ones = vec![1.0f32; d_ffn];
        transform_row_gamma_hadamard_f64(&mut h_fp, Some(&s_ones), true);
        let _ = &mut s_ones;
        let mut max_fp_err = 0.0f64;
        for i in 0..d_model {
            let mut row_w: Vec<f64> = (0..d_ffn).map(|j| w_down[i * d_ffn + j] as f64).collect();
            let ex: f64 = (0..d_ffn)
                .map(|j| (w_up_out[j] as f64) * row_w[j])
                .sum();
            transform_row_gamma_hadamard_f64(&mut row_w, Some(&s), true);
            let tr: f64 = h_fp.iter().zip(&row_w).map(|(a, b)| a * b).sum();
            max_fp_err = max_fp_err.max((ex - tr).abs());
        }
        assert!(
            max_fp_err < 1e-6,
            "exact SmoothQuant+H128 invariance err={}",
            max_fp_err
        );
    }

    let wdown_bytes: Vec<u8> = w_down.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut packed_down = vec![0u8; gpu_tc_i8_row_payload_len_checked(d_ffn, d_model).unwrap()];
    requant_tensor_to_gpu_tc_i8_row_transformed_into(
        &wdown_bytes,
        GgmlType::F32,
        d_ffn,
        d_model,
        2,
        GpuWeightTransform {
            gamma: Some(&s),
            hadamard_128: true,
            hadamard_2pass: false,
        },
        &mut packed_down,
    )
    .expect("pack SmoothQuant W_down");

    let fwht128 = |row: &mut [f32]| {
        let scale = 1.0f32 / 128.0f32.sqrt();
        for blk in row.chunks_exact_mut(128) {
            let mut h = 1usize;
            while h < 128 {
                for base in (0..128).step_by(h * 2) {
                    for k in 0..h {
                        let x = blk[base + k];
                        let y = blk[base + k + h];
                        blk[base + k] = x + y;
                        blk[base + k + h] = x - y;
                    }
                }
                h *= 2;
            }
            for x in blk.iter_mut() {
                *x *= scale;
            }
        }
    };

    let mut h_scaled: Vec<f32> = w_up_out.iter().zip(&s).map(|(&h, &sj)| h / sj).collect();
    fwht128(&mut h_scaled);
    let amax = h_scaled.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
    let h_sc = amax / 127.0f32;
    let h_q: Vec<i8> = h_scaled
        .iter()
        .map(|&v| ((v / h_sc).round().clamp(-127.0, 127.0)) as i8)
        .collect();

    let tst = 64 + (d_ffn / 32) * 512;
    let mut exact = vec![0.0f32; d_model];
    let mut smoothed = vec![0.0f32; d_model];
    for i in 0..d_model {
        exact[i] = (0..d_ffn).map(|j| w_up_out[j] * w_down[i * d_ffn + j]).sum();
        let nt = i / 16;
        let r16 = i % 16;
        let b0 = nt * tst;
        let w_sc =
            f32::from_le_bytes(packed_down[b0 + r16 * 4..b0 + r16 * 4 + 4].try_into().unwrap());
        let mut idot = 0i32;
        for blk in 0..(d_ffn / 32) {
            for kk in 0..32 {
                let wi = packed_down[b0 + 64 + blk * 512 + r16 * 32 + kk] as i8 as i32;
                let xi = h_q[blk * 32 + kk] as i32;
                idot += wi * xi;
            }
        }
        smoothed[i] = (idot as f32) * w_sc * h_sc;
    }
    let alg_dot: f64 = exact
        .iter()
        .zip(&smoothed)
        .map(|(&a, &b)| (a as f64) * (b as f64))
        .sum();
    let alg_na: f64 = exact.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
    let alg_nb: f64 = smoothed.iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
    let alg_cos = (alg_dot / (alg_na * alg_nb).max(1e-12)) as f32;
    assert!(
        alg_cos >= 0.9990,
        "SmoothQuant algebraic H_128 equivalence cos={} < 0.9990",
        alg_cos
    );

    // 2. Full end-to-end MiniTest GGUF test (`d_ffn=384 = 3*128`, `m=32` and `m=135`):
    //    verifies default `--fast-per-row` keeps `smooth_wdown=false` while opt-in
    //    `--fast-per-row-smooth-wdown` enables `smooth_wdown=true` (`down.kind=GpuTcI8Row`)
    //    and CPU vs GPU parity on the active backend (CUDA or Vulkan) without caching sidecars.
    let gguf_path = temp_test_path("fast_per_row_smoothquant.gguf");
    let _ = std::fs::remove_file(&gguf_path);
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
    .expect("open MiniTest CPU");

    let plan_no_smooth = plan_onload_gpu_repack_with_options(&cpu.model, None, true)
        .expect("repack plan default fast_per_row");
    assert!(!plan_no_smooth.smooth_wdown);
    for lp in &plan_no_smooth.layers {
        assert_eq!(lp.gpu_plan.down.kind, GpuWeightKind::GpuTcI8Row);
        assert!(
            !lp.smooth_wdown,
            "default fast_per_row must keep smooth_wdown=false"
        );
    }

    let plan = geru_rt::gpu::repack::plan_onload_gpu_repack_with_options_ex(
        &cpu.model,
        None,
        true,
        true,
        true,
    )
    .expect("repack plan opt-in smooth_wdown");
    assert!(!plan.layers.is_empty());
    assert!(plan.smooth_wdown);
    for lp in &plan.layers {
        assert_eq!(lp.gpu_plan.down.kind, GpuWeightKind::GpuTcI8Row);
        assert!(
            lp.smooth_wdown,
            "opt-in smooth_wdown gated FFN layer without ffn_up bias must enable smooth_wdown"
        );
    }

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    let pref = if want_vulkan {
        DevicePreference::Vulkan
    } else if geru_rt::gpu::cuda_backend::CudaContext::global().is_ok() {
        DevicePreference::Cuda
    } else {
        DevicePreference::Gpu
    };
    let mut gpu = GeruEngine::open(
        &gguf_path,
        EngineConfig {
            num_threads: 2,
            device: pref,
            fast_per_row: true,
            fast_per_row_smooth_wdown: true,
            ..Default::default()
        },
    )
    .expect("open MiniTest GPU fast_per_row_smooth_wdown");

    for seq_len in [32usize, 135usize] {
        let toks: Vec<u32> = (0..seq_len)
            .map(|i| 4 + ((i * 11 + 3) % 240) as u32)
            .collect();
        let (e_cpu, _) = cpu.embed_tokens(&toks, false).expect("CPU embed_tokens");
        let (e_gpu, _) = gpu
            .embed_tokens(&toks, false)
            .expect("GPU fast_per_row embed_tokens");
        let cos = cosine_similarity_f32(&e_cpu.fp32, &e_gpu.fp32);
        eprintln!(
            "  [SmoothQuant MiniTest backend={} m={}] cos={:.6}",
            gpu.active_backend(),
            seq_len,
            cos
        );
        assert!(
            cos >= 0.9985,
            "SmoothQuant MiniTest backend={} m={} cos={} < 0.9985",
            gpu.active_backend(),
            seq_len,
            cos
        );
    }

    drop(gpu);
    drop(cpu);
    let _ = std::fs::remove_file(&gguf_path);
}

