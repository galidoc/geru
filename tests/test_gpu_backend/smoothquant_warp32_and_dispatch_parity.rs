// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Integration tests for SmoothQuant Wdown, warp32/DRAM kernels, FA swizzle, unified DMA slicing, and 2-pass FWHT.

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
fn test_f16_ext_amax_swiglu_wdown_parity() {
    use geru_rt::gpu::cuda_backend::CudaContext;
    use geru_rt::gpu::cuda_sys::*;
    use geru_rt::gpu::ptx_kernels::{
        gemm_tc_dyn_smem_bytes_for_profile, generate_full_ptx,
        GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG, GEMM_I8_TC_ROW_M128_CFG,
    };
    use geru_rt::quant::f16_to_f32;
    use geru_rt::requant::{
        requant_tensor_to_gpu_tc_i8_row_transformed_into, GpuWeightTransform,
    };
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

    let get_fn = |name: &str| -> CUfunction {
        let cname = std::ffi::CString::new(name).unwrap();
        let mut f: CUfunction = ptr::null_mut();
        api.check(
            unsafe { (api.cu_module_get_function)(&mut f, module, cname.as_ptr()) },
            name,
        )
        .unwrap();
        assert_eq!(
            api.func_attribute(f, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)
                .unwrap(),
            0,
            "{} has local memory spill",
            name
        );
        f
    };
    let fn_gu = get_fn("gemm_gate_up_swiglu_i8_tc_row_m128");
    let fn_rn = get_fn("rmsnorm_quant_i8");
    let fn_dn = get_fn("gemm_i8_tc_row_m128");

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
            unsafe {
                (api.cu_memcpy_dtoh_async)(
                    out.as_mut_ptr() as *mut c_void,
                    d,
                    len,
                    ptr::null_mut(),
                )
            },
            "d2h",
        )
        .unwrap();
        api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "sync")
            .unwrap();
        out
    };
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

    let m = 135usize; // multi-tile (> 128) & non-multiple of 128
    let k = 128usize;
    let out_dim = 128usize;

    let mut x_f32 = vec![0.0f32; m * k];
    let q_x_bytes = (m * k).div_ceil(256) * 256;
    let mut x_raw = vec![0u8; q_x_bytes + m * 4];
    for r in 0..m {
        let row: Vec<f32> = (0..k)
            .map(|c| (((r * 31 + c * 17 + 9) % 79) as f32 - 39.0) * 0.025)
            .collect();
        let sc = row.iter().fold(0.0f32, |a, &v| a.max(v.abs())) / 127.0f32;
        x_raw[q_x_bytes + r * 4..q_x_bytes + r * 4 + 4].copy_from_slice(&sc.to_le_bytes());
        for c in 0..k {
            let q = (row[c] / sc).round().clamp(-127.0, 127.0) as i8;
            x_raw[r * k + c] = q as u8;
            x_f32[r * k + c] = (q as f32) * sc;
        }
    }
    let d_x = alloc_up(&mut allocs, &x_raw);

    // Exercise BOTH `K <= 4096` (`d_ffn = 256`, 2 CTAs) AND `K > 4096` (`d_ffn = 4608`, 36 CTAs)
    for &d_ffn in &[256usize, 4608usize] {
        let mut wg_f32 = vec![0.0f32; d_ffn * k];
        let mut wu_f32 = vec![0.0f32; d_ffn * k];
        let mut wd_f32 = vec![0.0f32; out_dim * d_ffn];
        let mut s = vec![1.0f32; d_ffn];
        for j in 0..d_ffn {
            // Vary channel magnitude across 128-wide CTA tiles so distinct CTAs compete in atomic max.
            let tile_boost = 0.5f32 + ((j / 128) % 5) as f32 * 0.45;
            s[j] = if j % 29 == 5 {
                2.5f32
            } else if j % 37 == 11 {
                0.4f32
            } else {
                1.0f32
            };
            for c in 0..k {
                wg_f32[j * k + c] =
                    ((((j * 13 + c * 29 + 3) % 61) as f32) - 30.0) * 0.015 * tile_boost;
                wu_f32[j * k + c] =
                    ((((j * 23 + c * 11 + 7) % 53) as f32) - 26.0) * 0.015 * tile_boost;
            }
            for i in 0..out_dim {
                wd_f32[i * d_ffn + j] =
                    ((((i * 41 + j * 17 + 1) % 67) as f32) - 33.0) * 0.012 / tile_boost;
            }
        }
        let mut wu_scaled = wu_f32.clone();
        for j in 0..d_ffn {
            for c in 0..k {
                wu_scaled[j * k + c] /= s[j];
            }
        }

        let pack_row = |w: &[f32], in_d: usize, out_d: usize, xform: GpuWeightTransform<'_>| {
            let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut out = vec![0u8; gpu_tc_i8_row_payload_len_checked(in_d, out_d).unwrap()];
            requant_tensor_to_gpu_tc_i8_row_transformed_into(
                &bytes,
                GgmlType::F32,
                in_d,
                out_d,
                2,
                xform,
                &mut out,
            )
            .unwrap();
            out
        };

        let wg_packed = pack_row(&wg_f32, k, d_ffn, GpuWeightTransform::default());
        let wu_packed = pack_row(&wu_scaled, k, d_ffn, GpuWeightTransform::default());
        let wd_packed = pack_row(
            &wd_f32,
            d_ffn,
            out_dim,
            GpuWeightTransform {
                gamma: Some(&s),
                hadamard_128: true,
                hadamard_2pass: false,
            },
        );

        let d_wg = alloc_up(&mut allocs, &wg_packed);
        let d_wu = alloc_up(&mut allocs, &wu_packed);
        let d_wd = alloc_up(&mut allocs, &wd_packed);

        let f16_data_bytes = m * d_ffn * 2;
        let f16_amax_off = (f16_data_bytes + 255) & !255;
        let d_f16_buf = alloc_z(&mut allocs, f16_amax_off + m * 4);
        let d_amax = d_f16_buf + f16_amax_off as u64;

        let q_mid_bytes = (m * d_ffn).div_ceil(256) * 256;
        let d_mid_i8 = alloc_z(&mut allocs, q_mid_bytes + m * 4);
        let d_out = alloc_z(&mut allocs, m * out_dim * 4);

        api.check(
            unsafe { (api.cu_memset_d32_async)(d_amax, 0, m, ptr::null_mut()) },
            "memset amax 0",
        )
        .unwrap();

        // 1) gemm_gate_up_swiglu_i8_tc_row_m128 with `write_f16(8192) | fwht(4096) | act_row(256)`
        let smem_gu = gemm_tc_dyn_smem_bytes_for_profile(
            &GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG,
            &ctx.arch_profile,
            true,
        );
        configure_cuda_dyn_smem(api, fn_gu, smem_gu);
        {
            let mut p = (
                d_wg,
                d_wu,
                d_x,
                d_f16_buf,
                0u64,
                m as u32,
                d_ffn as u32,
                k as u32,
                256u32 | 4096u32 | 8192u32,
            );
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
            api.check(
                unsafe {
                    (api.cu_launch_kernel)(
                        fn_gu,
                        (d_ffn as u32).div_ceil(GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG.bn),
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
                "launch swiglu write_f16",
            )
            .unwrap();
        }

        // 2) single-pass rmsnorm_quant_i8 (`qonly | i8_sym | i8_row | x_f16 | ext_amax`)
        {
            let mut p = (
                d_f16_buf,
                0u64,
                0u64,
                0u64,
                d_mid_i8,
                m as u32,
                d_ffn as u32,
                1e-6f32,
                16u32 | 256u32 | 512u32 | 1024u32 | 32768u32,
                0u64,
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
                "launch rmsnorm_quant_i8 ext_amax",
            )
            .unwrap();
        }

        // 3) W_down via gemm_i8_tc_row_m128 (`act_per_row = 32`)
        let smem_dn = gemm_tc_dyn_smem_bytes_for_profile(
            &GEMM_I8_TC_ROW_M128_CFG,
            &ctx.arch_profile,
            false,
        );
        configure_cuda_dyn_smem(api, fn_dn, smem_dn);
        {
            let mut p = (
                d_wd,
                d_mid_i8,
                0u64,
                d_out,
                m as u32,
                out_dim as u32,
                d_ffn as u32,
                32u32,
            );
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
                        fn_dn,
                        (out_dim as u32).div_ceil(GEMM_I8_TC_ROW_M128_CFG.bn),
                        (m as u32).div_ceil(GEMM_I8_TC_ROW_M128_CFG.bm),
                        1,
                        GEMM_I8_TC_ROW_M128_CFG.threads(),
                        1,
                        1,
                        smem_dn,
                        ptr::null_mut(),
                        prm.as_mut_ptr(),
                        ptr::null_mut(),
                    )
                },
                "launch gemm_i8_tc_row_m128 W_down",
            )
            .unwrap();
        }

        let got_f16_plus_amax = dl(d_f16_buf, f16_amax_off + m * 4);
        let got_mid_i8 = dl(d_mid_i8, q_mid_bytes + m * 4);
        let got_out: Vec<f32> = dl(d_out, m * out_dim * 4)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        let mut cpu_out = vec![0.0f32; m * out_dim];
        for r in 0..m {
            let mut h_row = vec![0.0f32; d_ffn];
            let mut h_scaled_row = vec![0.0f32; d_ffn];
            for j in 0..d_ffn {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for c in 0..k {
                    let xv = x_f32[r * k + c];
                    g += xv * wg_f32[j * k + c];
                    u += xv * wu_f32[j * k + c];
                }
                let silu = g / (1.0 + (-g).exp());
                let prod = silu * u;
                h_row[j] = prod;
                h_scaled_row[j] = prod / s[j];
            }

            let mut rot_ref = h_scaled_row.clone();
            fwht128(&mut rot_ref);
            let cpu_amax = rot_ref.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let gpu_amax = f32::from_le_bytes(
                got_f16_plus_amax[f16_amax_off + r * 4..f16_amax_off + r * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            assert!(
                (gpu_amax - cpu_amax).abs() <= cpu_amax * 0.02 + 1e-3,
                "F16 ext_amax mismatch d_ffn={} r={} got={} exp={}",
                d_ffn,
                r,
                gpu_amax,
                cpu_amax
            );
            let sc = f32::from_le_bytes(
                got_mid_i8[q_mid_bytes + r * 4..q_mid_bytes + r * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            assert!(
                (sc - gpu_amax / 127.0f32).abs() < 1e-5,
                "ext_amax scale mismatch d_ffn={} r={} sc={} amax/127={}",
                d_ffn,
                r,
                sc,
                gpu_amax / 127.0f32
            );
            for j in 0..d_ffn {
                let f16_bits = u16::from_le_bytes(
                    got_f16_plus_amax[(r * d_ffn + j) * 2..(r * d_ffn + j) * 2 + 2]
                        .try_into()
                        .unwrap(),
                );
                let f16_val = f16_to_f32(f16_bits);
                let deq = (got_mid_i8[r * d_ffn + j] as i8 as f32) * sc;
                assert!(
                    (deq - f16_val).abs() <= sc * 0.55 + 1e-3,
                    "i8 quant mismatch d_ffn={} r={} j={} deq={} f16={} sc={}",
                    d_ffn,
                    r,
                    j,
                    deq,
                    f16_val,
                    sc
                );
            }
            for i in 0..out_dim {
                let mut acc = 0.0f32;
                for j in 0..d_ffn {
                    acc += h_row[j] * wd_f32[i * d_ffn + j];
                }
                cpu_out[r * out_dim + i] = acc;
            }
        }
        let dot: f64 = cpu_out
            .iter()
            .zip(&got_out)
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        let na: f64 = cpu_out.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
        let nb: f64 = got_out.iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
        let cos = (dot / (na * nb).max(1e-12)) as f32;
        eprintln!(
            "  [F16+ext_amax SwiGLU->W_down d_ffn={}] cos={:.6}",
            d_ffn, cos
        );
        assert!(
            cos >= 0.9990,
            "F16+ext_amax chain parity d_ffn={} cos={} < 0.9990",
            d_ffn,
            cos
        );
    }

    unsafe {
        for p in allocs {
            let _ = (api.cu_mem_free)(p);
        }
        let _ = (api.cu_module_unload)(module);
    }
}

#[test]
fn test_warp32_wave_and_dram_kernel_parity() {
    use geru_rt::gpu::cuda_backend::CudaContext;
    use geru_rt::gpu::cuda_sys::{
        CUfunction, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    };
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

    struct Guard<'a> {
        api: &'a geru_rt::gpu::cuda_sys::CudaApi,
        module: geru_rt::gpu::cuda_sys::CUmodule,
        allocs: Vec<u64>,
    }
    impl<'a> Drop for Guard<'a> {
        fn drop(&mut self) {
            unsafe {
                for p in self.allocs.drain(..) {
                    let _ = (self.api.cu_mem_free)(p);
                }
                if !self.module.is_null() {
                    let _ = (self.api.cu_module_unload)(self.module);
                }
            }
        }
    }
    let mut g = Guard {
        api,
        module,
        allocs: Vec::new(),
    };

    let get_fn = |name: &str, min_thr: i32| -> CUfunction {
        let cname = std::ffi::CString::new(name).unwrap();
        let mut f: CUfunction = ptr::null_mut();
        api.check(
            unsafe { (api.cu_module_get_function)(&mut f, g.module, cname.as_ptr()) },
            name,
        )
        .unwrap();
        assert_eq!(
            api.func_attribute(f, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)
                .unwrap(),
            0,
            "{} spilled local memory",
            name
        );
        let max_t = api
            .func_attribute(f, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
            .unwrap();
        assert!(max_t >= min_thr, "{} max_thr={} < {}", name, max_t, min_thr);
        f
    };

    let fn_skr = get_fn("splitk_reduce_rmsnorm_i8", 256);
    let fn_fa1w = get_fn("flash_attn_gqa_tc_d128_1w", 32);
    let fn_fa2w = get_fn("flash_attn_gqa_tc_d128_2w", 64);

    let cos_f32 = |a: &[f32], b: &[f32]| -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    };

    let alloc_up = |g: &mut Guard<'_>, bytes: &[u8]| -> u64 {
        let mut d = 0u64;
        g.api
            .check(unsafe { (g.api.cu_mem_alloc)(&mut d, bytes.len().max(256)) }, "alloc")
            .unwrap();
        g.allocs.push(d);
        if !bytes.is_empty() {
            g.api
                .check(
                    unsafe {
                        (g.api.cu_memcpy_htod_async)(
                            d,
                            bytes.as_ptr() as *const c_void,
                            bytes.len(),
                            ptr::null_mut(),
                        )
                    },
                    "h2d",
                )
                .unwrap();
        }
        d
    };
    let alloc_z = |g: &mut Guard<'_>, len: usize| -> u64 {
        let mut d = 0u64;
        g.api
            .check(unsafe { (g.api.cu_mem_alloc)(&mut d, len.max(256)) }, "allocz")
            .unwrap();
        g.allocs.push(d);
        g.api
            .check(
                unsafe { (g.api.cu_memset_d32_async)(d, 0, len.div_ceil(4), ptr::null_mut()) },
                "zero",
            )
            .unwrap();
        d
    };
    let dl = |d: u64, len: usize| -> Vec<u8> {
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
            "d2h",
        )
        .unwrap();
        api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "sync")
            .unwrap();
        out
    };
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

    // Part A: `splitk_reduce_rmsnorm_i8` with `flags & 512` (`i8_per_row`), covering `sc_sk4` (`N=1024,sk=4`),
    // `fn_mc_sk2` (`N=1024/2560,sk=2`), and `fn_gen` (`N=2560,sk=3`).
    let eps = 1e-6f32;
    for &(m, n, sk, use_res, use_bias, use_fwht, skip_gam, write_f32) in &[
        (7usize, 1024usize, 4usize, true, true, false, false, true),
        (5, 1024, 2, true, false, true, true, false),
        (6, 2560, 2, true, true, true, false, true),
        (5, 2560, 3, false, false, false, false, false),
    ] {
        let partial: Vec<f32> = (0..sk * m * n)
            .map(|i| (((i.wrapping_mul(29) + 7) % 97) as f32 - 48.0) * 0.025)
            .collect();
        let bias: Vec<f32> = (0..n)
            .map(|i| (((i.wrapping_mul(17) + 3) % 41) as f32 - 20.0) * 0.02)
            .collect();
        let x_init: Vec<f32> = (0..m * n)
            .map(|i| (((i.wrapping_mul(37) + 11) % 83) as f32 - 41.0) * 0.03)
            .collect();
        let gamma: Vec<f32> = (0..n)
            .map(|i| 0.75 + ((i % 19) as f32) * 0.05)
            .collect();

        let d_part = alloc_up(&mut g, &partial.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let d_bias = if use_bias {
            alloc_up(&mut g, &bias.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        } else {
            0
        };
        let d_x = alloc_up(&mut g, &x_init.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let d_gam = if skip_gam {
            0
        } else {
            alloc_up(&mut g, &gamma.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        };
        let d_of32 = if write_f32 { alloc_z(&mut g, m * n * 4) } else { 0 };
        let q_bytes = (m * n).div_ceil(256) * 256;
        let d_oq8 = alloc_z(&mut g, q_bytes + m * 4);

        let mut flags = 256u32 | 512u32;
        if use_res {
            flags |= 1;
        }
        if write_f32 {
            flags |= 4;
        }
        if use_fwht {
            flags |= 4096;
        }
        if skip_gam {
            flags |= 8192;
        }

        let mut p = (
            d_part,
            d_bias,
            d_x,
            d_gam,
            d_of32,
            d_oq8,
            m as u32,
            n as u32,
            sk as u32,
            eps,
            flags,
        );
        let mut prm: [*mut c_void; 11] = [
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
            &mut p.10 as *mut _ as *mut c_void,
        ];
        api.check(
            unsafe {
                (api.cu_launch_kernel)(
                    fn_skr,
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
            "launch splitk_reduce_rmsnorm_i8 i8_per_row",
        )
        .unwrap();

        let got_x: Vec<f32> = dl(d_x, m * n * 4)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let got_of32: Vec<f32> = if write_f32 {
            dl(d_of32, m * n * 4)
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        } else {
            Vec::new()
        };
        let raw_q8 = dl(d_oq8, q_bytes + m * 4);

        let mut cpu_deq = vec![0.0f32; m * n];
        let mut gpu_deq = vec![0.0f32; m * n];
        for r in 0..m {
            let mut sum_row = vec![0.0f32; n];
            let mut sq = 0.0f64;
            for c in 0..n {
                let mut acc = 0.0f32;
                for s in 0..sk {
                    acc += partial[s * (m * n) + r * n + c];
                }
                if use_bias {
                    acc += bias[c];
                }
                if use_res {
                    acc += x_init[r * n + c];
                    assert!(
                        (got_x[r * n + c] - acc).abs() < 1e-4,
                        "residual mismatch r={} c={}: got={} exp={}",
                        r,
                        c,
                        got_x[r * n + c],
                        acc
                    );
                }
                sum_row[c] = acc;
                sq += (acc as f64) * (acc as f64);
            }
            let inv_rms = (1.0 / ((sq / n as f64) + eps as f64).sqrt()) as f32;
            let mut norm_row = vec![0.0f32; n];
            for c in 0..n {
                let v = sum_row[c] * inv_rms * if skip_gam { 1.0 } else { gamma[c] };
                norm_row[c] = v;
                if write_f32 {
                    assert!(
                        (got_of32[r * n + c] - v).abs() < 1e-4,
                        "out_f32 mismatch r={} c={}: got={} exp={}",
                        r,
                        c,
                        got_of32[r * n + c],
                        v
                    );
                }
            }
            let mut rot = norm_row.clone();
            if use_fwht {
                fwht128(&mut rot);
            }
            let amax_exp = rot.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let sc_exp = amax_exp / 127.0f32;
            let sc_got = f32::from_le_bytes(
                raw_q8[q_bytes + r * 4..q_bytes + r * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            assert!(
                (sc_got - sc_exp).abs() <= 1e-5 + sc_exp * 1e-4,
                "i8_per_row scale mismatch sk={} n={} r={}: got={} exp={}",
                sk,
                n,
                r,
                sc_got,
                sc_exp
            );
            for c in 0..n {
                cpu_deq[r * n + c] = rot[c];
                gpu_deq[r * n + c] = (raw_q8[r * n + c] as i8 as f32) * sc_got;
            }
        }
        let cos = cos_f32(&cpu_deq, &gpu_deq);
        assert!(
            cos >= 0.9999,
            "splitk_reduce_rmsnorm_i8 i8_per_row cos={} < 0.9999 (sk={}, n={})",
            cos,
            sk,
            n
        );
        eprintln!(
            "  [splitk_reduce_rmsnorm_i8 i8_per_row] sk={} n={} res={} bias={} fwht={} skip_gam={} -> cos={:.6}",
            sk, n, use_res, use_bias, use_fwht, skip_gam, cos
        );
    }

    // Part B: `flash_attn_gqa_tc_d128_1w` (`32` thr/CTA) and `flash_attn_gqa_tc_d128_2w` (`64` thr/CTA)
    let hd = 128usize;
    let scale = 1.0f32 / (hd as f32).sqrt();
    for &(warps_per_cta, fn_fa, m, hq, hkv, mask_t, use_doc, q_f16, out_mode, extra_gqa_flags) in &[
        (1u32, fn_fa1w, 32usize, 16usize, 8usize, 0u32, false, false, 0u32, 0u32),
        (1, fn_fa1w, 19, 4, 2, 1, false, true, 1, 4),
        (1, fn_fa1w, 27, 4, 2, 2, true, true, 2, 0),
        (2, fn_fa2w, 32, 8, 2, 0, false, false, 0, 0),
        (2, fn_fa2w, 19, 4, 1, 1, false, true, 1, 8),
        (2, fn_fa2w, 27, 8, 2, 2, true, true, 2, 0),
    ] {
        let gqa = hq / hkv;
        let kvs = m;
        let q_f32: Vec<f32> = (0..m * hq * hd)
            .map(|i| (((i.wrapping_mul(37) + 5) % 97) as f32 - 48.0) * 0.04)
            .collect();
        let q_f16_buf: Vec<u16> = q_f32.iter().map(|&v| f32_to_f16(v)).collect();
        let k_f16: Vec<u16> = (0..hkv * kvs * hd)
            .map(|i| f32_to_f16((((i.wrapping_mul(17) + 3) % 89) as f32 - 44.0) * 0.04))
            .collect();
        let v_f16: Vec<u16> = (0..hkv * kvs * hd)
            .map(|i| f32_to_f16((((i.wrapping_mul(31) + 9) % 73) as f32 - 36.0) * 0.04))
            .collect();

        let doc_spans: Vec<[u32; 2]> = (0..m)
            .map(|t| if t < m / 2 { [0, (m / 2) as u32] } else { [(m / 2) as u32, m as u32] })
            .collect();

        let mut cpu = vec![0.0f32; m * hq * hd];
        for t in 0..m {
            let (ts, te) = if use_doc {
                (doc_spans[t][0] as usize, (doc_spans[t][1] as usize).min(kvs))
            } else {
                (0usize, kvs)
            };
            let te_eff = if mask_t == 1 { te } else { te.min(t + 1) };
            for h in 0..hq {
                let kvh = h / gqa;
                let mut scores = vec![f32::NEG_INFINITY; te_eff.saturating_sub(ts)];
                let mut mx = f32::NEG_INFINITY;
                for j in ts..te_eff {
                    let mut s = 0.0f32;
                    for d in 0..hd {
                        let qv = if q_f16 {
                            f16_to_f32(q_f16_buf[(t * hq + h) * hd + d])
                        } else {
                            q_f32[(t * hq + h) * hd + d]
                        };
                        s += qv * f16_to_f32(k_f16[(kvh * kvs + j) * hd + d]);
                    }
                    s *= scale;
                    scores[j - ts] = s;
                    mx = mx.max(s);
                }
                let mut lsum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    lsum += *s;
                }
                let mut head_out = vec![0.0f32; hd];
                if lsum > 0.0 {
                    for j in ts..te_eff {
                        let w = scores[j - ts] / lsum;
                        for d in 0..hd {
                            head_out[d] += w * f16_to_f32(v_f16[(kvh * kvs + j) * hd + d]);
                        }
                    }
                }
                if out_mode == 0 {
                    fwht128(&mut head_out);
                }
                cpu[(t * hq + h) * hd..(t * hq + h + 1) * hd].copy_from_slice(&head_out);
            }
        }

        let d_q = if q_f16 {
            alloc_up(&mut g, &q_f16_buf.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        } else {
            alloc_up(&mut g, &q_f32.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        };
        let d_k = alloc_up(&mut g, &k_f16.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let d_v = alloc_up(&mut g, &v_f16.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let d_doc = if use_doc {
            alloc_up(&mut g, &doc_spans.iter().flat_map(|sp| [sp[0].to_le_bytes(), sp[1].to_le_bytes()].concat()).collect::<Vec<_>>())
        } else {
            0
        };

        let out_bytes = match out_mode {
            0 => (m * hq * hd).div_ceil(256) * 256 + m * hq * 4,
            1 => m * hq * hd * 2,
            _ => m * hq * hd * 4,
        };
        let d_o = alloc_z(&mut g, out_bytes);
        let mut fa_flags = 32u32 | extra_gqa_flags;
        if q_f16 {
            fa_flags |= 512;
        }
        match out_mode {
            0 => fa_flags |= 64 | 128,
            1 => fa_flags |= 16,
            _ => fa_flags |= 1,
        }

        let mut pfa = (
            d_q,
            d_k,
            d_v,
            d_o,
            0u64,
            0u64,
            d_doc,
            m as u32,
            kvs as u32,
            kvs as u32,
            hq as u32,
            hkv as u32,
            hd as u32,
            0u32,
            mask_t,
            scale,
            fa_flags,
        );
        let mut prm: [*mut c_void; 17] = [
            &mut pfa.0 as *mut _ as *mut c_void,
            &mut pfa.1 as *mut _ as *mut c_void,
            &mut pfa.2 as *mut _ as *mut c_void,
            &mut pfa.3 as *mut _ as *mut c_void,
            &mut pfa.4 as *mut _ as *mut c_void,
            &mut pfa.5 as *mut _ as *mut c_void,
            &mut pfa.6 as *mut _ as *mut c_void,
            &mut pfa.7 as *mut _ as *mut c_void,
            &mut pfa.8 as *mut _ as *mut c_void,
            &mut pfa.9 as *mut _ as *mut c_void,
            &mut pfa.10 as *mut _ as *mut c_void,
            &mut pfa.11 as *mut _ as *mut c_void,
            &mut pfa.12 as *mut _ as *mut c_void,
            &mut pfa.13 as *mut _ as *mut c_void,
            &mut pfa.14 as *mut _ as *mut c_void,
            &mut pfa.15 as *mut _ as *mut c_void,
            &mut pfa.16 as *mut _ as *mut c_void,
        ];
        let gx = (hq as u32) / warps_per_cta;
        let gy = (m as u32).div_ceil(16);
        let thr = warps_per_cta * 32;
        api.check(
            unsafe {
                (api.cu_launch_kernel)(
                    fn_fa,
                    gx,
                    gy,
                    1,
                    thr,
                    1,
                    1,
                    8192,
                    ptr::null_mut(),
                    prm.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch flash_attn_gqa_tc_d128_fg",
        )
        .unwrap();

        let raw = dl(d_o, out_bytes);
        let gpu: Vec<f32> = match out_mode {
            0 => {
                let q_b = (m * hq * hd).div_ceil(256) * 256;
                let mut v = vec![0.0f32; m * hq * hd];
                for rh in 0..(m * hq) {
                    let sc = f32::from_le_bytes(raw[q_b + rh * 4..q_b + rh * 4 + 4].try_into().unwrap());
                    for d in 0..hd {
                        v[rh * hd + d] = (raw[rh * hd + d] as i8 as f32) * sc;
                    }
                }
                v
            }
            1 => raw
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                .collect(),
            _ => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        };
        let cos = cos_f32(&cpu, &gpu);
        assert!(
            cos >= 0.999,
            "flash_attn_gqa_tc_d128_{}w parity cos={} < 0.999 (m={} hq={} hkv={} mask={} doc={} out={})",
            warps_per_cta,
            cos,
            m,
            hq,
            hkv,
            mask_t,
            use_doc,
            out_mode
        );
        eprintln!(
            "  [flash_attn_gqa_tc_d128_{}w] m={} hq={} hkv={} mask={} doc={} out={} -> cos={:.6}",
            warps_per_cta, m, hq, hkv, mask_t, use_doc, out_mode, cos
        );
    }
}

#[test]
fn test_fa_swizzle_and_swiglu_g128_parity() {
    use geru_rt::gpu::cuda_backend::CudaContext;
    use geru_rt::gpu::cuda_sys::{
        CUfunction, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    };
    use geru_rt::gpu::ptx_kernels::{
        compile_ptx, flash_attn_tc_dyn_smem_bytes_for_profile, CudaArchProfile,
        GEMM_GATE_UP_SWIGLU_TC_M64N64_CFG,
    };
    use geru_rt::quant::{f16_to_f32, f32_to_f16};
    use std::ffi::c_void;
    use std::ptr;

    // 1. PTX structural assertions on SM 7.5: zero `st.shared.u16` in FA TC, XOR-swizzled `st.shared.u32` + `ld.shared.v4.u32` in d128/1w/2w/d256,
    // and decoupled next-K `ldmatrix` before `skip_pf` in `gemm_gate_up_swiglu_i8_tc_m64n64`.
    let sm75 = CudaArchProfile::for_cc(7, 5);
    let ptx_sm75_bytes = compile_ptx(&sm75, false);
    let ptx_sm75 = String::from_utf8_lossy(&ptx_sm75_bytes);
    let extract_fn = |src: &str, name: &str| -> String {
        let sig = format!(".visible .entry {}(", name);
        let start = src
            .find(&sig)
            .unwrap_or_else(|| panic!("missing `{}` in PTX", name));
        let rest = &src[start..];
        let end = rest.find("\nret;").map_or(rest.len(), |i| i + 5);
        rest[..end].to_string()
    };
    for (name, expect_u32_ep) in [
        ("flash_attn_gqa_tc_d128", true),
        ("flash_attn_gqa_tc_d128_1w", true),
        ("flash_attn_gqa_tc_d128_2w", true),
        ("flash_attn_gqa_tc_d256", true),
        ("flash_attn_gqa_tc_d64", false),
    ] {
        let body = extract_fn(&ptx_sm75, name);
        assert!(
            !body.contains("st.shared.u16"),
            "{} must not emit bank-conflicted st.shared.u16",
            name
        );
        if expect_u32_ep {
            assert!(
                body.contains("prmt.b32")
                    && body.contains("st.shared.u32")
                    && body.contains("ld.shared.v4.u32"),
                "{} missing XOR-swizzled u32 epilogue",
                name
            );
        }
    }
    let gu_body = extract_fn(&ptx_sm75, "gemm_gate_up_swiglu_i8_tc_m64n64");
    let gu_kloop_start = gu_body.find("k_loop").expect("swiglu k_loop");
    let gu_kloop = &gu_body[gu_kloop_start..];
    let ldm_pos = gu_kloop
        .find("ldmatrix.sync.aligned.m8n8.x4.shared.b16")
        .expect("swiglu ldmatrix");
    let pf_pos = gu_kloop
        .find("@!%p_next bra")
        .expect("swiglu decoupled prefetch guard");
    assert!(
        ldm_pos < pf_pos,
        "gemm_gate_up_swiglu_i8_tc_m64n64 must decouple next-K LDG after kk=0 ldmatrix"
    );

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
    let ptx_all = compile_ptx(&ctx.arch_profile, false);
    let (mod_all, _, err_c) = api.load_ptx_module(&ptx_all).expect("JIT full PTX");
    assert!(err_c.is_empty(), "PTX JIT log: {}", err_c);

    struct Guard<'a> {
        api: &'a geru_rt::gpu::cuda_sys::CudaApi,
        module: geru_rt::gpu::cuda_sys::CUmodule,
        allocs: Vec<u64>,
    }
    impl<'a> Drop for Guard<'a> {
        fn drop(&mut self) {
            unsafe {
                for p in self.allocs.drain(..) {
                    let _ = (self.api.cu_mem_free)(p);
                }
                if !self.module.is_null() {
                    let _ = (self.api.cu_module_unload)(self.module);
                }
            }
        }
    }
    let mut g = Guard {
        api,
        module: mod_all,
        allocs: Vec::new(),
    };
    let get_fn = |name: &str, min_thr: i32| -> CUfunction {
        let cname = std::ffi::CString::new(name).unwrap();
        let mut f: CUfunction = ptr::null_mut();
        api.check(
            unsafe { (api.cu_module_get_function)(&mut f, mod_all, cname.as_ptr()) },
            name,
        )
        .unwrap();
        assert_eq!(
            api.func_attribute(f, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES).unwrap(),
            0,
            "{} spilled local memory",
            name
        );
        let max_t = api
            .func_attribute(f, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
            .unwrap();
        assert!(max_t >= min_thr, "{} max_thr={} < {}", name, max_t, min_thr);
        f
    };

    let alloc_up = |gd: &mut Guard, data: &[u8]| -> u64 {
        let mut d = 0u64;
        api.check(unsafe { (api.cu_mem_alloc)(&mut d, data.len().max(16)) }, "alloc")
            .unwrap();
        gd.allocs.push(d);
        api.check(
            unsafe { (api.cu_memcpy_htod_async)(d, data.as_ptr() as *const c_void, data.len(), ptr::null_mut()) },
            "htod",
        )
        .unwrap();
        d
    };
    let alloc_z = |gd: &mut Guard, bytes: usize| -> u64 {
        let mut d = 0u64;
        api.check(unsafe { (api.cu_mem_alloc)(&mut d, bytes.max(16)) }, "alloc_z")
            .unwrap();
        gd.allocs.push(d);
        api.check(unsafe { (api.cu_memset_d8_async)(d, 0, bytes.max(16), ptr::null_mut()) }, "zero")
            .unwrap();
        d
    };
    let dl = |d: u64, bytes: usize| -> Vec<u8> {
        let mut out = vec![0u8; bytes];
        api.check(
            unsafe { (api.cu_memcpy_dtoh_async)(out.as_mut_ptr() as *mut c_void, d, bytes, ptr::null_mut()) },
            "dtoh",
        )
        .unwrap();
        api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "sync")
            .unwrap();
        out
    };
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
    let fwht128 = |row: &mut [f32]| {
        let inv_sqrt128 = 1.0f32 / 128.0f32.sqrt();
        for blk in row.chunks_exact_mut(128) {
            let mut h = 1usize;
            while h < 128 {
                for base in (0..128).step_by(h * 2) {
                    for j in 0..h {
                        let x = blk[base + j];
                        let y = blk[base + j + h];
                        blk[base + j] = x + y;
                        blk[base + j + h] = x - y;
                    }
                }
                h *= 2;
            }
            for x in blk.iter_mut() {
                *x *= inv_sqrt128;
            }
        }
    };

    // 2. FlashAttention TC parity across d=64, d=128 (4w/1w/2w), d=256 XOR-swizzled i8_g128 epilogues
    let fn_d128 = get_fn("flash_attn_gqa_tc_d128", 128);
    let fn_d128_1w = get_fn("flash_attn_gqa_tc_d128_1w", 32);
    let fn_d128_2w = get_fn("flash_attn_gqa_tc_d128_2w", 64);
    let fn_d64 = get_fn("flash_attn_gqa_tc_d64", 128);
    let fn_d256 = get_fn("flash_attn_gqa_tc_d256", 128);

    for &(name, fn_fa, hd, warps, m, hq, hkv, mask_t, use_doc, q_f16, out_mode) in &[
        ("d128_4w_i8_multi", fn_d128, 128usize, 4u32, 64usize, 8usize, 2usize, 0u32, false, false, 0u32),
        ("d128_4w_i8_tail_gqa2", fn_d128, 128, 4, 35, 4, 2, 2, true, true, 0),
        ("d128_4w_f32_gqa1", fn_d128, 128, 4, 27, 4, 4, 1, false, true, 2),
        ("d128_1w_i8", fn_d128_1w, 128, 1, 31, 4, 2, 0, false, false, 0),
        ("d128_2w_i8", fn_d128_2w, 128, 2, 31, 4, 1, 2, true, true, 0),
        ("d256_4w_i8", fn_d256, 256, 4, 23, 4, 2, 0, true, false, 0),
        ("d256_4w_f32", fn_d256, 256, 4, 19, 4, 1, 2, false, true, 2),
        ("d64_4w_f16", fn_d64, 64, 4, 33, 8, 2, 2, true, true, 1),
        ("d64_4w_f32", fn_d64, 64, 4, 25, 4, 2, 0, false, false, 2),
    ] {
        let gqa = hq / hkv;
        let kvs = m;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let q_f32: Vec<f32> = (0..m * hq * hd)
            .map(|i| (((i.wrapping_mul(41) + 7) % 89) as f32 - 44.0) * 0.04)
            .collect();
        let q_f16_buf: Vec<u16> = q_f32.iter().map(|&v| f32_to_f16(v)).collect();
        let k_f16: Vec<u16> = (0..hkv * kvs * hd)
            .map(|i| f32_to_f16((((i.wrapping_mul(19) + 5) % 83) as f32 - 41.0) * 0.04))
            .collect();
        let v_f16: Vec<u16> = (0..hkv * kvs * hd)
            .map(|i| f32_to_f16((((i.wrapping_mul(29) + 11) % 79) as f32 - 39.0) * 0.04))
            .collect();
        let doc_spans: Vec<[u32; 2]> = (0..m)
            .map(|t| if t < m / 2 { [0, (m / 2) as u32] } else { [(m / 2) as u32, m as u32] })
            .collect();

        let mut cpu = vec![0.0f32; m * hq * hd];
        for t in 0..m {
            let (ts, te) = if use_doc {
                (doc_spans[t][0] as usize, (doc_spans[t][1] as usize).min(kvs))
            } else {
                (0usize, kvs)
            };
            let te_eff = if mask_t == 1 { te } else { te.min(t + 1) };
            for h in 0..hq {
                let kvh = h / gqa;
                let mut scores = vec![f32::NEG_INFINITY; te_eff.saturating_sub(ts)];
                let mut mx = f32::NEG_INFINITY;
                for j in ts..te_eff {
                    let mut s = 0.0f32;
                    for d in 0..hd {
                        let qv = if q_f16 {
                            f16_to_f32(q_f16_buf[(t * hq + h) * hd + d])
                        } else {
                            q_f32[(t * hq + h) * hd + d]
                        };
                        s += qv * f16_to_f32(k_f16[(kvh * kvs + j) * hd + d]);
                    }
                    s *= scale;
                    scores[j - ts] = s;
                    mx = mx.max(s);
                }
                let mut lsum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    lsum += *s;
                }
                let mut head_out = vec![0.0f32; hd];
                if lsum > 0.0 {
                    for j in ts..te_eff {
                        let w = scores[j - ts] / lsum;
                        for d in 0..hd {
                            head_out[d] += w * f16_to_f32(v_f16[(kvh * kvs + j) * hd + d]);
                        }
                    }
                }
                if out_mode == 0 {
                    fwht128(&mut head_out);
                }
                cpu[(t * hq + h) * hd..(t * hq + h + 1) * hd].copy_from_slice(&head_out);
            }
        }

        let d_q = if q_f16 {
            alloc_up(&mut g, &q_f16_buf.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        } else {
            alloc_up(&mut g, &q_f32.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        };
        let d_k = alloc_up(&mut g, &k_f16.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let d_v = alloc_up(&mut g, &v_f16.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let d_doc = if use_doc {
            alloc_up(
                &mut g,
                &doc_spans
                    .iter()
                    .flat_map(|sp| [sp[0].to_le_bytes(), sp[1].to_le_bytes()].concat())
                    .collect::<Vec<_>>(),
            )
        } else {
            0
        };
        let n_i8_grps = (hd / 128).max(1);
        let q_b = (m * hq * hd).div_ceil(256) * 256;
        let out_bytes = match out_mode {
            0 => q_b + m * hq * n_i8_grps * 4,
            1 => m * hq * hd * 2,
            _ => m * hq * hd * 4,
        };
        let d_o = alloc_z(&mut g, out_bytes);
        let mut fa_flags = 32u32;
        if q_f16 {
            fa_flags |= 512;
        }
        match out_mode {
            0 => fa_flags |= 64 | 128,
            1 => fa_flags |= 16,
            _ => fa_flags |= 1,
        }
        let (gx, gy) = if warps == 1 {
            (hq as u32, (m as u32).div_ceil(16))
        } else if warps == 2 {
            ((hq as u32) / 2, (m as u32).div_ceil(16))
        } else if gqa == 4 {
            fa_flags |= 8;
            (hkv as u32, (m as u32).div_ceil(16))
        } else if gqa == 2 {
            fa_flags |= 4;
            (hkv as u32, (m as u32).div_ceil(32))
        } else {
            (hq as u32, (m as u32).div_ceil(64))
        };
        let dyn_smem = if warps < 4 {
            8192
        } else {
            flash_attn_tc_dyn_smem_bytes_for_profile(hd as u32, &ctx.arch_profile)
        };
        configure_cuda_dyn_smem(api, fn_fa, dyn_smem);
        let mut pfa = (
            d_q,
            d_k,
            d_v,
            d_o,
            0u64,
            0u64,
            d_doc,
            m as u32,
            kvs as u32,
            kvs as u32,
            hq as u32,
            hkv as u32,
            hd as u32,
            0u32,
            mask_t,
            scale,
            fa_flags,
        );
        let mut prm: [*mut c_void; 17] = [
            &mut pfa.0 as *mut _ as *mut c_void,
            &mut pfa.1 as *mut _ as *mut c_void,
            &mut pfa.2 as *mut _ as *mut c_void,
            &mut pfa.3 as *mut _ as *mut c_void,
            &mut pfa.4 as *mut _ as *mut c_void,
            &mut pfa.5 as *mut _ as *mut c_void,
            &mut pfa.6 as *mut _ as *mut c_void,
            &mut pfa.7 as *mut _ as *mut c_void,
            &mut pfa.8 as *mut _ as *mut c_void,
            &mut pfa.9 as *mut _ as *mut c_void,
            &mut pfa.10 as *mut _ as *mut c_void,
            &mut pfa.11 as *mut _ as *mut c_void,
            &mut pfa.12 as *mut _ as *mut c_void,
            &mut pfa.13 as *mut _ as *mut c_void,
            &mut pfa.14 as *mut _ as *mut c_void,
            &mut pfa.15 as *mut _ as *mut c_void,
            &mut pfa.16 as *mut _ as *mut c_void,
        ];
        api.check(
            unsafe {
                (api.cu_launch_kernel)(
                    fn_fa,
                    gx,
                    gy,
                    1,
                    warps * 32,
                    1,
                    1,
                    dyn_smem,
                    ptr::null_mut(),
                    prm.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            name,
        )
        .unwrap();

        let raw = dl(d_o, out_bytes);
        let gpu: Vec<f32> = match out_mode {
            0 => {
                let mut v = vec![0.0f32; m * hq * hd];
                for t in 0..m {
                    for h in 0..hq {
                        for grp_i in 0..n_i8_grps {
                            let sc_off = q_b + ((t * hq + h) * n_i8_grps + grp_i) * 4;
                            let sc = f32::from_le_bytes(raw[sc_off..sc_off + 4].try_into().unwrap());
                            for d in (grp_i * 128)..((grp_i + 1) * 128) {
                                let idx = (t * hq + h) * hd + d;
                                v[idx] = (raw[idx] as i8 as f32) * sc;
                            }
                        }
                    }
                }
                v
            }
            1 => raw
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                .collect(),
            _ => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        };
        let cos = cos_f32(&cpu, &gpu);
        assert!(cos >= 0.999, "{} cos={} < 0.999", name, cos);
        eprintln!("  [FA {}] cos={:.6}", name, cos);
    }

    // 3. `gemm_gate_up_swiglu_i8_tc_m64n64` (`decouple_ldg_after_ldsm0`) multi-K Group128 parity (separate + Twin)
    let fn_gu64 = get_fn(
        GEMM_GATE_UP_SWIGLU_TC_M64N64_CFG.name,
        GEMM_GATE_UP_SWIGLU_TC_M64N64_CFG.threads() as i32,
    );
    let (m, n, k) = (77usize, 128usize, 384usize);
    let kg = k / 128;
    let x_q_b = m * k;
    let x_sc_off = x_q_b.div_ceil(256) * 256;
    let mut x_raw = vec![0u8; x_sc_off + m * kg * 4];
    let mut xq = vec![0i8; m * k];
    let mut xsc = vec![0f32; m * kg];
    for r in 0..m {
        for g_i in 0..kg {
            let sc = 0.015 + ((r * 7 + g_i * 5) % 17) as f32 * 0.002;
            xsc[r * kg + g_i] = sc;
            let o = x_sc_off + (r * kg + g_i) * 4;
            x_raw[o..o + 4].copy_from_slice(&sc.to_le_bytes());
            for kk in 0..128 {
                let v = (((r * 11 + g_i * 23 + kk * 3) % 113) as i32 - 56) as i8;
                xq[r * k + g_i * 128 + kk] = v;
                x_raw[r * k + g_i * 128 + kk] = v as u8;
            }
        }
    }
    let build_w = |salt: usize| -> (Vec<u8>, Vec<i8>, Vec<f32>) {
        let mut raw = vec![0u8; (n / 16) * kg * 2080];
        let mut wq = vec![0i8; n * k];
        let mut wsc = vec![0f32; n * kg];
        for r in 0..n {
            for g_i in 0..kg {
                let h = f32_to_f16(0.011 + ((r * 9 + g_i * 13 + salt) % 19) as f32 * 0.0018);
                wsc[r * kg + g_i] = f16_to_f32(h);
                for kk in 0..128 {
                    wq[r * k + g_i * 128 + kk] =
                        (((r * 17 + g_i * 31 + kk * 7 + salt) % 107) as i32 - 53) as i8;
                }
            }
        }
        for nt in 0..(n / 16) {
            for g_i in 0..kg {
                let b0 = (nt * kg + g_i) * 2080;
                for r16 in 0..16 {
                    let h = f32_to_f16(wsc[(nt * 16 + r16) * kg + g_i]);
                    raw[b0 + r16 * 2..b0 + r16 * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
                for blk in 0..4 {
                    for r16 in 0..16 {
                        for kk in 0..32 {
                            raw[b0 + 32 + blk * 512 + r16 * 32 + kk] =
                                wq[(nt * 16 + r16) * k + g_i * 128 + blk * 32 + kk] as u8;
                        }
                    }
                }
            }
        }
        (raw, wq, wsc)
    };
    let (wg_raw, wg_q, wg_sc) = build_w(13);
    let (wu_raw, wu_q, wu_sc) = build_w(29);
    let mut twin_raw = vec![0u8; wg_raw.len() + wu_raw.len()];
    for blk_i in 0..((n / 16) * kg) {
        let s = blk_i * 2080;
        twin_raw[blk_i * 4160..blk_i * 4160 + 2080].copy_from_slice(&wg_raw[s..s + 2080]);
        twin_raw[blk_i * 4160 + 2080..blk_i * 4160 + 4160].copy_from_slice(&wu_raw[s..s + 2080]);
    }
    let mut cpu_gu = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut gate = 0.0f32;
            let mut up = 0.0f32;
            for g_i in 0..kg {
                let (mut sg, mut su) = (0i32, 0i32);
                for kk in 0..128 {
                    let xv = xq[r * k + g_i * 128 + kk] as i32;
                    sg += xv * wg_q[c * k + g_i * 128 + kk] as i32;
                    su += xv * wu_q[c * k + g_i * 128 + kk] as i32;
                }
                gate += (sg as f32) * xsc[r * kg + g_i] * wg_sc[c * kg + g_i];
                up += (su as f32) * xsc[r * kg + g_i] * wu_sc[c * kg + g_i];
            }
            cpu_gu[r * n + c] = (gate / (1.0 + (-gate).exp())) * up;
        }
    }
    let d_x = alloc_up(&mut g, &x_raw);
    let d_wg = alloc_up(&mut g, &wg_raw);
    let d_wu = alloc_up(&mut g, &wu_raw);
    let d_twin = alloc_up(&mut g, &twin_raw);
    let out_q_b = (m * n).div_ceil(256) * 256;
    let out_q8_len = out_q_b + m * (n / 32) * 4;
    let d_out_f32 = alloc_z(&mut g, m * n * 4);
    let d_out_q8 = alloc_z(&mut g, out_q8_len);

    for &(twin, write_q8_g32, flags) in &[
        (false, false, 8u32 | 64u32),
        (true, false, 8u32 | 128u32),
        (true, true, 4u32 | 8u32 | 128u32 | 2048u32),
    ] {
        let (pwg, pwu) = if twin { (d_twin, d_twin) } else { (d_wg, d_wu) };
        let mut pgu = (
            pwg,
            pwu,
            d_x,
            d_out_f32,
            d_out_q8,
            m as u32,
            n as u32,
            k as u32,
            flags,
        );
        let mut prm: [*mut c_void; 9] = [
            &mut pgu.0 as *mut _ as *mut c_void,
            &mut pgu.1 as *mut _ as *mut c_void,
            &mut pgu.2 as *mut _ as *mut c_void,
            &mut pgu.3 as *mut _ as *mut c_void,
            &mut pgu.4 as *mut _ as *mut c_void,
            &mut pgu.5 as *mut _ as *mut c_void,
            &mut pgu.6 as *mut _ as *mut c_void,
            &mut pgu.7 as *mut _ as *mut c_void,
            &mut pgu.8 as *mut _ as *mut c_void,
        ];
        api.check(
            unsafe {
                (api.cu_launch_kernel)(
                    fn_gu64,
                    (n as u32).div_ceil(GEMM_GATE_UP_SWIGLU_TC_M64N64_CFG.bn),
                    (m as u32).div_ceil(GEMM_GATE_UP_SWIGLU_TC_M64N64_CFG.bm),
                    1,
                    GEMM_GATE_UP_SWIGLU_TC_M64N64_CFG.threads(),
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    prm.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "swiglu_m64n64",
        )
        .unwrap();
        let raw_f32 = dl(d_out_f32, m * n * 4);
        let gpu_f32: Vec<f32> = raw_f32
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let cos_f = cos_f32(&cpu_gu, &gpu_f32);
        assert!(cos_f >= 0.9999, "swiglu_m64n64 twin={} f32 cos={}", twin, cos_f);
        if write_q8_g32 {
            let raw_q8 = dl(d_out_q8, out_q8_len);
            let mut gpu_q8 = vec![0.0f32; m * n];
            let ng32 = n / 32;
            for r in 0..m {
                for g32 in 0..ng32 {
                    let sc_off = out_q_b + (r * ng32 + g32) * 4;
                    let sc = f32::from_le_bytes(raw_q8[sc_off..sc_off + 4].try_into().unwrap());
                    for kk in 0..32 {
                        let idx = r * n + g32 * 32 + kk;
                        gpu_q8[idx] = (raw_q8[idx] as i8 as f32) * sc;
                    }
                }
            }
            let cos_q = cos_f32(&cpu_gu, &gpu_q8);
            assert!(cos_q >= 0.999, "swiglu_m64n64 twin={} q8_g32 cos={}", twin, cos_q);
            eprintln!("  [swiglu_m64n64 twin={}] f32_cos={:.6}, q8_g32_cos={:.6}", twin, cos_f, cos_q);
        } else {
            eprintln!("  [swiglu_m64n64 twin={}] f32_cos={:.6}", twin, cos_f);
        }
    }
}

#[test]
fn test_fast_per_row_smoothquant_wdown_dispatch_and_zero_sidecar() {
    let _tel_guard = TelemetryStateGuard::new();
    use geru_rt::engine::extract_all_pinned_norms_and_encoder_globals;
    use geru_rt::gguf::GgufModel;
    use geru_rt::gpu::memory::GpuWeightKind;
    use geru_rt::gpu::repack::{
        plan_onload_unified_pack_with_options, write_standalone_gguf_geru_atomic,
    };
    use geru_rt::memory::MemoryMappedModel;
    use geru_rt::tokenizer::GgufTokenizer;

    let dir = temp_test_path("per_row_dispatch_dir");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("per_row_dispatch.gguf");
    let standalone_u_path = temp_test_path("per_row_dispatch_unified.geru");
    let _ = std::fs::remove_file(&standalone_u_path);

    generate_canonical_gguf_v3(&gguf_path, ModelArchPreset::MiniTest, Some(2), Some(256))
        .expect("generate MiniTest 2L GGUF");
    let toks: Vec<u32> = (0..135usize)
        .map(|i| 4 + ((i * 11 + 3) % 240) as u32)
        .collect();

    let mut cpu = GeruEngine::open(
        &gguf_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .expect("open MiniTest CPU");
    let (e_cpu, _) = cpu.embed_tokens(&toks, true).expect("CPU embed");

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

    // 1. Default Group128 mode (in-memory)
    let mut gpu_def = GeruEngine::open(
        &gguf_path,
        EngineConfig {
            num_threads: 2,
            device: pref,
            fast_per_row: false,
            fast_per_row_smooth_wdown: false,
            ..Default::default()
        },
    )
    .expect("open Default GPU");
    let (e_def, _) = gpu_def.embed_tokens(&toks, true).expect("Default GPU embed");

    // 2. Hardened default fast_per_row (--fast-per-row): down.kind == GpuTcI8Row, smooth_wdown == false,
    //    swiglu_row_m128 emits out_g128 directly, W_down runs gemm_i8_tc_m64 with 0 F16/amax bridge launches.
    let mut gpu_fr = GeruEngine::open(
        &gguf_path,
        EngineConfig {
            num_threads: 2,
            device: pref,
            fast_per_row: true,
            fast_per_row_smooth_wdown: false,
            ..Default::default()
        },
    )
    .expect("open fast_per_row GPU");
    gpu_fr.reset_deep_profiler();
    let (e_fr, _, _) = gpu_fr
        .embed_tokens_with_profile(&toks, true)
        .expect("fast_per_row profiled embed");

    // 3. Opt-in SmoothQuant W_down bridge (--fast-per-row --fast-per-row-smooth-wdown): smooth_wdown == true,
    //    F16/amax bridge launches rmsnorm_quant_i8 once per layer and W_down runs gemm_i8_tc_row_m128.
    let mut gpu_smooth = GeruEngine::open(
        &gguf_path,
        EngineConfig {
            num_threads: 2,
            device: pref,
            fast_per_row: true,
            fast_per_row_smooth_wdown: true,
            ..Default::default()
        },
    )
    .expect("open fast_per_row+smooth_wdown GPU");
    gpu_smooth.reset_deep_profiler();
    let (e_smooth, _, _) = gpu_smooth
        .embed_tokens_with_profile(&toks, true)
        .expect("fast_per_row+smooth_wdown profiled embed");

    let dir_entries: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    assert_eq!(
        dir_entries,
        vec!["per_row_dispatch.gguf".to_string()],
        "GGUF opens must write 0 sidecar files"
    );

    if gpu_fr.active_backend() == "CUDA" {
        assert_eq!(gpu_def.gpu_smooth_wdown(), Some(false));
        assert_eq!(gpu_fr.gpu_smooth_wdown(), Some(false));
        assert_eq!(gpu_smooth.gpu_smooth_wdown(), Some(true));
        assert_eq!(
            gpu_fr.gpu_down_weight_kinds(),
            Some(vec![GpuWeightKind::GpuTcI8Row; 2])
        );
        assert_eq!(
            gpu_smooth.gpu_down_weight_kinds(),
            Some(vec![GpuWeightKind::GpuTcI8Row; 2])
        );

        let dt_fr = &gpu_fr
            .gpu_detailed_profile()
            .expect("fast_per_row profile")
            .dispatch_telemetry;
        let dt_smooth = &gpu_smooth
            .gpu_detailed_profile()
            .expect("fast_per_row+smooth_wdown profile")
            .dispatch_telemetry;
        let count_pipe = |dt: &geru_rt::gpu::profiler::GpuDispatchTelemetry, name: &str| -> u64 {
            dt.pipeline(name).map_or(0, |p| p.dispatches)
        };
        let gu_fr = count_pipe(dt_fr, "gemm_gate_up_swiglu_i8_tc_row_m128")
            + count_pipe(dt_fr, "gemm_gate_up_swiglu_i8_tc_row_m64n128");
        let gu_smooth = count_pipe(dt_smooth, "gemm_gate_up_swiglu_i8_tc_row_m128")
            + count_pipe(dt_smooth, "gemm_gate_up_swiglu_i8_tc_row_m64n128");
        assert_eq!(
            gu_fr,
            2,
            "fast_per_row must use swiglu_row_m128*"
        );
        assert_eq!(
            gu_smooth,
            2,
            "fast_per_row+smooth_wdown must use swiglu_row_m128*"
        );
        let fr_wdown_tc = count_pipe(dt_fr, "gemm_i8_tc_m64")
            + count_pipe(dt_fr, "gemm_i8_tc_g128_m128")
            + count_pipe(dt_fr, "gemm_i8_tc_g128_m128n64");
        assert_eq!(
            fr_wdown_tc,
            2,
            "fast_per_row W_down must execute gemm_i8_tc_m64 or gemm_i8_tc_g128_m128* (out_g128)"
        );
        assert_eq!(
            count_pipe(dt_smooth, "gemm_i8_tc_m64")
                + count_pipe(dt_smooth, "gemm_i8_tc_g128_m128")
                + count_pipe(dt_smooth, "gemm_i8_tc_g128_m128n64"),
            0,
            "fast_per_row+smooth_wdown W_down must switch off Group128 TC onto row_m128*"
        );
        let rn_fr = count_pipe(dt_fr, "rmsnorm_quant_i8");
        let rn_smooth = count_pipe(dt_smooth, "rmsnorm_quant_i8");
        assert_eq!(
            rn_smooth,
            rn_fr,
            "fast_per_row+smooth_wdown must use wdown_rot128_p2_quant_i8 instead of extra rmsnorm_quant_i8 (rn_fr={}, rn_smooth={})",
            rn_fr,
            rn_smooth
        );
        let p2_fr = count_pipe(dt_fr, "wdown_rot128_p2_quant_i8");
        let p2_smooth = count_pipe(dt_smooth, "wdown_rot128_p2_quant_i8");
        assert_eq!(p2_fr, 0, "fast_per_row must launch 0 wdown_rot128_p2_quant_i8 kernels");
        assert_eq!(
            p2_smooth,
            2,
            "fast_per_row+smooth_wdown must launch 1 wdown_rot128_p2_quant_i8 per layer (got {})",
            p2_smooth
        );
        let r128_fr =
            count_pipe(dt_fr, "gemm_i8_tc_row_m128") + count_pipe(dt_fr, "gemm_i8_tc_row_m128n64");
        let r128_smooth = count_pipe(dt_smooth, "gemm_i8_tc_row_m128")
            + count_pipe(dt_smooth, "gemm_i8_tc_row_m128n64");
        assert_eq!(
            r128_smooth,
            r128_fr + 2,
            "fast_per_row+smooth_wdown must dispatch W_down on gemm_i8_tc_row_m128* (r128_fr={}, r128_smooth={})",
            r128_fr,
            r128_smooth
        );
        let (e_smooth_short, _) = gpu_smooth
            .embed_tokens(&toks[..32], true)
            .expect("smooth_wdown short M=32 embed");
        let (e_fr_short, _) = gpu_fr
            .embed_tokens(&toks[..32], true)
            .expect("fast_per_row short M=32 embed");
        assert!(
            cosine_similarity_f32(&e_fr_short.fp32, &e_smooth_short.fp32) >= 0.9980,
            "short M=32 regime must stay consistent between fast_per_row and smooth_wdown"
        );
    }

    // 4. Explicit standalone unified `.geru` reload preserves smooth_wdown=false.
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
            &standalone_u_path,
            &model,
            &tok,
            &mmap,
            &pinned_norms,
            &pinned_out,
            &plan,
            2,
            [0x88u8; 32],
        )
        .unwrap();
    }

    assert!(cosine_similarity_f32(&e_cpu.fp32, &e_def.fp32) >= 0.9990);
    assert!(cosine_similarity_f32(&e_cpu.fp32, &e_fr.fp32) >= 0.9985);
    assert!(cosine_similarity_f32(&e_cpu.fp32, &e_smooth.fp32) >= 0.9985);

    let reopen_u = if matches!(pref, DevicePreference::Vulkan) && vulkan_non32_subgroup_size().is_some()
    {
        let res = GeruEngine::open(
            &standalone_u_path,
            EngineConfig {
                num_threads: 2,
                device: pref,
                ..Default::default()
            },
        );
        assert_vulkan_requires_subgroup32(
            res,
            "test_fast_per_row_smoothquant_wdown_dispatch_and_zero_sidecar (FWHT-128)",
        );
        None
    } else {
        let mut eng = GeruEngine::open(
            &standalone_u_path,
            EngineConfig {
                num_threads: 2,
                device: pref,
                ..Default::default()
            },
        )
        .expect("open standalone unified .geru");
        if eng.active_backend() == "CUDA" {
            assert_eq!(eng.gpu_smooth_wdown(), Some(false));
        }
        let (e_re_u, _) = eng.embed_tokens(&toks, true).expect("reopen unified embed");
        assert!(cosine_similarity_f32(&e_fr.fp32, &e_re_u.fp32) >= 0.9985);
        Some(eng)
    };

    drop(reopen_u);
    drop(gpu_smooth);
    drop(gpu_fr);
    drop(gpu_def);
    drop(cpu);
    let _ = std::fs::remove_file(&standalone_u_path);
    let _ = std::fs::remove_dir_all(&dir);
}



#[test]
fn test_unified_dma_slicing_zero_vram_overhead_and_parity() {
    use geru_rt::engine::extract_all_pinned_norms_and_encoder_globals;
    use geru_rt::format::{keys, GeruContainerView, GeruKvValue, GpuModalitySpec, StorageEncoding};
    use geru_rt::gpu::memory::GpuWeightKind;
    use geru_rt::gpu::repack::{
        plan_onload_unified_pack_with_options, write_standalone_gguf_geru_atomic,
    };
    use geru_rt::gguf::GgufModel;
    use geru_rt::memory::MemoryMappedModel;
    use geru_rt::tokenizer::GgufTokenizer;

    let gguf_path = temp_test_path("unified_dma.gguf");
    let unified_path = temp_test_path("unified_dma.geru");
    for p in [&gguf_path, &unified_path] {
        let _ = std::fs::remove_file(p);
    }

    generate_canonical_gguf_v3(&gguf_path, ModelArchPreset::Qwen2_5_0_5B, Some(4), Some(256))
        .expect("generate Qwen2_5_0_5B 4L GGUF");
    let toks: Vec<u32> = (0..135usize)
        .map(|i| 4 + ((i * 11 + 3) % 240) as u32)
        .collect();

    // Build unified `.geru` container from the GGUF.
    {
        let f = geru_rt::fs_util::exclusive_read_open(&gguf_path).unwrap();
        let mmap = MemoryMappedModel::from_file(&f).unwrap();
        let model = GgufModel::parse(std::io::Cursor::new(mmap.data())).unwrap();
        let tok = GgufTokenizer::from_metadata(&model.metadata).unwrap();
        let hp = &model.hyperparams;
        let q_dim = hp.head_count * hp.head_dim;
        let kv_dim = hp.head_count_kv * hp.head_dim;
        let (pinned_norms, pinned_out, _) = extract_all_pinned_norms_and_encoder_globals(
            &model,
            mmap.data(),
            hp.embedding_length,
            hp.feed_forward_length,
            q_dim,
            kv_dim,
            hp.head_dim,
            true,
        )
        .unwrap();
        let plan = plan_onload_unified_pack_with_options(&model, true).unwrap();
        write_standalone_gguf_geru_atomic(
            &gguf_path,
            &unified_path,
            &model,
            &tok,
            &mmap,
            &pinned_norms,
            &pinned_out,
            &plan,
            2,
            [0x1Au8; 32],
        )
        .unwrap();
    }

    let u_raw = std::fs::read(&unified_path).unwrap();
    let u_view = GeruContainerView::parse_and_validate(&u_raw).unwrap();
    u_view.verify_full_integrity().unwrap();
    assert_eq!(
        u_view.kv().get(keys::GERU_LAYOUT).and_then(GeruKvValue::as_str),
        Some(geru_rt::format::LAYOUT_UNIFIED_FAST_ROW)
    );
    let q_entry = u_view.tensor("blk.0.attn_q.weight").unwrap();
    let d_entry = u_view.tensor("blk.0.ffn_down.weight").unwrap();
    assert_eq!(q_entry.encoding, StorageEncoding::UnifiedI8Row);
    assert_eq!(d_entry.encoding, StorageEncoding::UnifiedI8RowG128Aux);
    let u_gpu_spec = GpuModalitySpec::from_kv_map(u_view.kv()).unwrap().unwrap();
    assert!(u_gpu_spec.layers_vram_bytes < u_view.layers_region_slice().len() as u64);

    let mut cpu = GeruEngine::open(
        &gguf_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let (e_cpu, _) = cpu.embed_tokens(&toks, true).unwrap();

    // Open fast_per_row baseline on active GPU backend to assert 0 B extra GPU VRAM.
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

    let mut gpu_fr = GeruEngine::open(
        &gguf_path,
        EngineConfig {
            num_threads: 2,
            device: pref,
            fast_per_row: true,
            ..Default::default()
        },
    )
    .unwrap();
    let (e_fr, _) = gpu_fr.embed_tokens(&toks, true).unwrap();
    let stats_fr = gpu_fr.gpu_memory_stats().unwrap();
    drop(gpu_fr);

    // 1. Unified `.geru` on active GPU (full-resident vs bounded 1-layer streaming)
    let gpu_u_stream = if matches!(pref, DevicePreference::Vulkan)
        && vulkan_non32_subgroup_size().is_some()
    {
        let res = GeruEngine::open(
            &unified_path,
            EngineConfig {
                num_threads: 2,
                device: pref,
                ..Default::default()
            },
        );
        assert_vulkan_requires_subgroup32(
            res,
            "test_unified_dma_slicing_zero_vram_overhead_and_parity (FWHT-128)",
        );
        None
    } else {
        let mut gpu_u_all = GeruEngine::open(
            &unified_path,
            EngineConfig {
                num_threads: 2,
                device: pref,
                ..Default::default()
            },
        )
        .unwrap();
        let stats_u = gpu_u_all.gpu_memory_stats().unwrap();
        assert!(
            stats_u.resident_layers_vram_bytes <= stats_fr.resident_layers_vram_bytes,
            "Unified VRAM {} B must have 0 B extra overhead vs fast_per_row {} B",
            stats_u.resident_layers_vram_bytes,
            stats_fr.resident_layers_vram_bytes
        );
        assert!(
            stats_u.resident_layers_vram_bytes < u_view.layers_region_slice().len() as u64,
            "GPU VRAM {} B must exclude trailing CPU aux bytes (file layers_region={} B)",
            stats_u.resident_layers_vram_bytes,
            u_view.layers_region_slice().len()
        );
        if gpu_u_all.active_backend() == "CUDA" {
            assert_eq!(gpu_u_all.gpu_smooth_wdown(), Some(false));
            assert_eq!(
                gpu_u_all.gpu_down_weight_kinds(),
                Some(vec![GpuWeightKind::GpuTcI8Row; 4])
            );
        }

        let (e_u_all, _) = gpu_u_all.embed_tokens(&toks, true).unwrap();
        assert!(cosine_similarity_f32(&e_cpu.fp32, &e_u_all.fp32) >= 0.9985);
        assert!(cosine_similarity_f32(&e_fr.fp32, &e_u_all.fp32) >= 0.9999);

        let gpu_u_cap_1_mb = compute_gpu_streaming_vram_cap_mb(&mut gpu_u_all, 1, 2);
        drop(gpu_u_all);
        let mut stream_eng = GeruEngine::open(
            &unified_path,
            EngineConfig {
                num_threads: 2,
                device: pref,
                max_vram_mb: Some(gpu_u_cap_1_mb),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!stream_eng.gpu_memory_stats().unwrap().is_resident);
        let (e_u_stream, _) = stream_eng.embed_tokens(&toks, true).unwrap();
        let max_delta = e_u_all
            .fp32
            .iter()
            .zip(e_u_stream.fp32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(max_delta, 0.0, "layers=all vs layers=1 streaming delta");

        // 2. If running CUDA, also test Vulkan on the exact same unified `.geru` container.
        if !want_vulkan && vulkan_non32_subgroup_size().is_none() {
            if let Ok(mut vk_u) = GeruEngine::open(
                &unified_path,
                EngineConfig {
                    num_threads: 2,
                    device: DevicePreference::Vulkan,
                    ..Default::default()
                },
            ) {
                let vk_stats = vk_u.gpu_memory_stats().unwrap();
                assert_eq!(
                    vk_stats.resident_layers_vram_bytes,
                    stats_u.resident_layers_vram_bytes
                );
                let (e_vk, _) = vk_u.embed_tokens(&toks, true).unwrap();
                assert!(cosine_similarity_f32(&e_cpu.fp32, &e_vk.fp32) >= 0.9985);
                assert!(cosine_similarity_f32(&e_u_all.fp32, &e_vk.fp32) >= 0.9999);
            }
        }
        Some(stream_eng)
    };

    // 3. Also test CPU temporary compatibility on unified `.geru` (eager & streamed).
    let mut cpu_u = GeruEngine::open(
        &unified_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let (e_cpu_u, _) = cpu_u.embed_tokens(&toks, true).unwrap();
    assert!(cosine_similarity_f32(&e_cpu.fp32, &e_cpu_u.fp32) >= 0.9985);

    drop(cpu_u);
    drop(gpu_u_stream);
    drop(cpu);
    for p in [&gguf_path, &unified_path] {
        let _ = std::fs::remove_file(p);
    }
}

#[test]
fn test_zero_disk_files_and_cli_layout_rejections() {
    use geru_rt::engine::extract_all_pinned_norms_and_encoder_globals;
    use geru_rt::gguf::GgufModel;
    use geru_rt::gpu::repack::{
        plan_onload_unified_pack_with_options, write_standalone_gguf_geru_atomic,
    };
    use geru_rt::memory::MemoryMappedModel;
    use geru_rt::tokenizer::GgufTokenizer;

    let dir = temp_test_path("cli_reject_dir");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("model.gguf");
    let unified_path = dir.join("unified.geru");
    let legacy_path = dir.join("legacy_missing_layout.geru");

    generate_canonical_gguf_v3(&gguf_path, ModelArchPreset::MiniTest, Some(2), Some(256))
        .expect("generate MiniTest 2L GGUF");

    // 1. Pack unified .geru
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
            &unified_path,
            &model,
            &tok,
            &mmap,
            &pinned_norms,
            &pinned_out,
            &plan,
            2,
            [0x99u8; 32],
        )
        .unwrap();
    }

    // 2. Write a synthetic legacy .geru missing `geru.layout`.
    {
        let mut kv = BTreeMap::new();
        for (k, v) in (GeneralMetadataSpec {
            architecture: "qwen3".into(),
            name: "legacy-missing-layout".into(),
            task: "embedding".into(),
            source_format: "unit".into(),
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        for (k, v) in (TextModalitySpec {
            hidden_size: 64,
            layer_count: 1,
            head_count: 4,
            kv_head_count: 2,
            head_dim: 16,
            ffn_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            context_length: 128,
            pooling_type: "last".into(),
            mrl_dims: Vec::new(),
            norm_plus_one: false,
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        for (k, v) in (TokenizerMetadataSpec {
            model: "gpt2".into(),
            pre_tokenizer: "default".into(),
            tokens: vec!["a".into(), "b".into(), "c".into(), "d".into()],
            merges: Vec::new(),
            scores: vec![0.0; 4],
            token_types: vec![1; 4],
            bos_token_id: Some(0),
            eos_token_id: Some(1),
            unk_token_id: Some(0),
            pad_token_id: Some(0),
            add_bos: false,
            add_eos: false,
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        let plans = vec![GeruTensorPlan {
            name: "token_embd.weight".into(),
            modality: ModalityDomain::SharedGlobal,
            role: TensorRole::TokenEmbd,
            layer_index: -1,
            encoding: StorageEncoding::BF16,
            shape: vec![64, 4],
        }];
        let mut sw = GeruStreamingWriter::begin(
            &legacy_path,
            FLAG_TEXT_BACKBONE | FLAG_LAYER_GROUPED_4K,
            MODALITY_TEXT,
            [0u8; 32],
            &kv,
            &plans,
        )
        .unwrap();
        sw.write_next_tensor("token_embd.weight", &vec![0u8; 64 * 4 * 2])
            .unwrap();
        sw.finish().unwrap();
    }

    let geru_bin = env!("CARGO_BIN_EXE_geru");

    // (a) `--doctor --model <legacy.geru>` exits 3
    let doc_legacy = std::process::Command::new(geru_bin)
        .args(["--doctor", "--model", legacy_path.to_str().unwrap()])
        .output()
        .expect("run geru --doctor --model legacy");
    assert_eq!(doc_legacy.status.code(), Some(3), "doctor legacy exit={:?}", doc_legacy.status);

    // (b) `geru --device cpu --model <legacy.geru> --prompt hi` exits 3
    let run_legacy = std::process::Command::new(geru_bin)
        .args([
            "--device",
            "cpu",
            "--model",
            legacy_path.to_str().unwrap(),
            "--prompt",
            "hi",
        ])
        .output()
        .expect("run geru on legacy.geru");
    assert_eq!(run_legacy.status.code(), Some(3), "engine legacy exit={:?}", run_legacy.status);

    // (c) `geru --device cpu --no-fast-per-row --model <unified.geru> --prompt hi` exits 3 (unknown/pack-only flag)
    //     and engine-level `no_fast_per_row: true` rejects `unified.geru` with InvalidConfig
    let run_conflict = std::process::Command::new(geru_bin)
        .args([
            "--device",
            "cpu",
            "--no-fast-per-row",
            "--model",
            unified_path.to_str().unwrap(),
            "--prompt",
            "hi",
        ])
        .output()
        .expect("run geru --no-fast-per-row on unified.geru");
    assert_eq!(
        run_conflict.status.code(),
        Some(3),
        "unified + --no-fast-per-row exit={:?}",
        run_conflict.status
    );
    let engine_conflict = GeruEngine::open(
        &unified_path,
        EngineConfig {
            device: DevicePreference::Cpu,
            no_fast_per_row: true,
            ..Default::default()
        },
    );
    assert!(
        matches!(engine_conflict, Err(geru_rt::error::GeruError::InvalidConfig(_))),
        "expected InvalidConfig for unified.geru + no_fast_per_row"
    );

    // (d) Retired CLI flags exit 3
    for retired_args in [
        vec!["--cache-gpu-pack", "--model", gguf_path.to_str().unwrap(), "--prompt", "hi"],
        vec!["--mode", "geru", "--model", gguf_path.to_str().unwrap(), "--prompt", "hi"],
        vec!["--benchmark", gguf_path.to_str().unwrap()],
        vec!["--generate-mock-f16", "out.gguf"],
        vec!["--bench-memory", "--model", gguf_path.to_str().unwrap()],
        vec!["--gguf", gguf_path.to_str().unwrap(), "--prompt", "hi"],
        vec!["--fast-per-row", "--model", gguf_path.to_str().unwrap(), "--prompt", "hi"],
        vec!["--strict-cuda", "--model", gguf_path.to_str().unwrap(), "--prompt", "hi"],
    ] {
        let out = std::process::Command::new(geru_bin)
            .args(&retired_args)
            .output()
            .expect("run geru with retired flag");
        assert_eq!(
            out.status.code(),
            Some(3),
            "retired {:?} exit={:?}",
            retired_args,
            out.status
        );
    }

    // (e) Bare `geru` (no args) exits 0 and prints usage to stdout
    let bare = std::process::Command::new(geru_bin)
        .output()
        .expect("run bare geru");
    assert_eq!(bare.status.code(), Some(0), "bare geru exit={:?}", bare.status);
    let bare_stdout = String::from_utf8_lossy(&bare.stdout);
    assert!(
        bare_stdout.contains("Usage:"),
        "bare geru stdout missing Usage:: {}",
        bare_stdout
    );

    // (f) `--query "q"` without `--rerank` exits 3
    let query_no_rerank = std::process::Command::new(geru_bin)
        .args(["--query", "q"])
        .output()
        .expect("run geru --query without --rerank");
    assert_eq!(
        query_no_rerank.status.code(),
        Some(3),
        "--query without --rerank exit={:?}",
        query_no_rerank.status
    );

    // (g) `--prompt "a" --batch "b"` exits 3
    let conflicting_modes = std::process::Command::new(geru_bin)
        .args(["--prompt", "a", "--batch", "b"])
        .output()
        .expect("run geru --prompt --batch");
    assert_eq!(
        conflicting_modes.status.code(),
        Some(3),
        "--prompt + --batch exit={:?}",
        conflicting_modes.status
    );

    // (h) `--doctor --prompt "a"` exits 3
    let doctor_with_prompt = std::process::Command::new(geru_bin)
        .args(["--doctor", "--prompt", "a"])
        .output()
        .expect("run geru --doctor --prompt");
    assert_eq!(
        doctor_with_prompt.status.code(),
        Some(3),
        "--doctor --prompt exit={:?}",
        doctor_with_prompt.status
    );

    // (i) `--self-test` without `--doctor` exits 3
    let self_test_no_doctor = std::process::Command::new(geru_bin)
        .args(["--self-test"])
        .output()
        .expect("run geru --self-test without --doctor");
    assert_eq!(
        self_test_no_doctor.status.code(),
        Some(3),
        "--self-test without --doctor exit={:?}",
        self_test_no_doctor.status
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_cuda_kernel_parity_dispatch_paths() {
    use geru_rt::gpu::cuda_backend::CudaContext;
    use geru_rt::gpu::cuda_sys::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES;
    use geru_rt::quant::{f16_to_f32, f32_to_f16};
    use std::ffi::c_void;
    use std::ptr;

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan {
        eprintln!("Skipping CUDA kernel parity dispatch test (GERU_GPU_BACKEND=vulkan)");
        return;
    }
    let ctx = match CudaContext::global() {
        Ok(c) => c,
        Err(_) => {
            eprintln!("Skipping CUDA kernel parity dispatch test (no CUDA Driver/GPU)");
            return;
        }
    };
    ctx.make_current().expect("ctx.make_current()");

    for (kname, func) in [
        ("flash_attn_gqa_tc_d128_smem", ctx.aux_fns().unwrap().flash_attn_gqa_tc_d128_smem),
        (
            "gemm_gate_up_swiglu_i8_tc_row_m32n32",
            ctx.gemm_gate_up_swiglu_i8_tc_row_m32n32_fn().unwrap(),
        ),
    ] {
        assert_eq!(
            ctx.api
                .func_attribute(func, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)
                .unwrap(),
            0,
            "{} must have 0B local spill",
            kname
        );
    }

    struct AllocGuard<'a> {
        ctx: &'a CudaContext,
        allocs: Vec<u64>,
    }
    impl<'a> Drop for AllocGuard<'a> {
        fn drop(&mut self) {
            unsafe {
                for p in self.allocs.drain(..) {
                    let _ = (self.ctx.api.cu_mem_free)(p);
                }
            }
        }
    }
    let mut g = AllocGuard {
        ctx: &ctx,
        allocs: Vec::new(),
    };
    let alloc_up = |g: &mut AllocGuard, bytes: &[u8]| -> u64 {
        let mut d = 0u64;
        g.ctx
            .api
            .check(unsafe { (g.ctx.api.cu_mem_alloc)(&mut d, bytes.len().max(256)) }, "alloc")
            .unwrap();
        g.allocs.push(d);
        if !bytes.is_empty() {
            g.ctx
                .api
                .check(
                    unsafe {
                        (g.ctx.api.cu_memcpy_htod_async)(
                            d,
                            bytes.as_ptr() as *const c_void,
                            bytes.len(),
                            ptr::null_mut(),
                        )
                    },
                    "h2d",
                )
                .unwrap();
        }
        d
    };
    let alloc_zero = |g: &mut AllocGuard, len: usize| -> u64 {
        let mut d = 0u64;
        g.ctx
            .api
            .check(unsafe { (g.ctx.api.cu_mem_alloc)(&mut d, len.max(256)) }, "allocz")
            .unwrap();
        g.allocs.push(d);
        g.ctx
            .api
            .check(
                unsafe {
                    (g.ctx.api.cu_memset_d32_async)(d, 0, len.max(4).div_ceil(4), ptr::null_mut())
                },
                "zero",
            )
            .unwrap();
        d
    };
    let dl_bytes = |d: u64, len: usize| -> Vec<u8> {
        let mut out = vec![0u8; len];
        ctx.api
            .check(
                unsafe {
                    (ctx.api.cu_memcpy_dtoh_async)(
                        out.as_mut_ptr() as *mut c_void,
                        d,
                        len,
                        ptr::null_mut(),
                    )
                },
                "d2h",
            )
            .unwrap();
        ctx.api
            .check(unsafe { (ctx.api.cu_stream_synchronize)(ptr::null_mut()) }, "sync")
            .unwrap();
        out
    };

    // 1. `flash_attn_gqa_tc_d128_smem` parity across causal/bidir, GQA 1/2/4, doc_span, F16/F32 Q, F32/i8_g128 out.
    let hd = 128usize;
    for &(m, hq, hkv, mask_t, use_doc, use_f16_q, write_i8) in &[
        (19usize, 8usize, 4usize, 0u32, true, false, false),
        (19, 8, 2, 0, false, true, false),
        (42, 4, 2, 1, true, true, true),
        (42, 4, 2, 0, true, true, true),
        (32, 4, 4, 0, false, true, false),
        (129, 8, 2, 2, true, true, false),
    ] {
        let gqa = hq / hkv;
        let kvs = m;
        let q_f32: Vec<f32> = (0..m * hq * hd)
            .map(|i| (((i.wrapping_mul(37) % 101) as f32) - 50.0) * 0.04)
            .collect();
        let q_f16: Vec<u16> = q_f32.iter().map(|&v| f32_to_f16(v)).collect();
        let k_f16: Vec<u16> = (0..hkv * kvs * hd)
            .map(|i| f32_to_f16((((i.wrapping_mul(17) % 89) as f32) - 44.0) * 0.04))
            .collect();
        let v_f16: Vec<u16> = (0..hkv * kvs * hd)
            .map(|i| f32_to_f16((((i.wrapping_mul(31) % 73) as f32) - 36.0) * 0.04))
            .collect();
        let split = m / 3;
        let mut doc_spans = Vec::with_capacity(m * 2);
        let mut q_pos = Vec::with_capacity(m);
        let kv_blk: Vec<u32> = (0..kvs).map(|c| u32::from(c % 7 == 3)).collect();
        for p in 0..m {
            if p < split {
                doc_spans.push(0u32);
                doc_spans.push(split as u32);
                q_pos.push(p as u32);
            } else {
                doc_spans.push(split as u32);
                doc_spans.push(m as u32);
                q_pos.push((p - split) as u32);
            }
        }
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut cpu_out = vec![0.0f32; m * hq * hd];
        for tok in 0..m {
            let qp = tok;
            let (ts, te) = if use_doc {
                (doc_spans[tok * 2] as usize, doc_spans[tok * 2 + 1] as usize)
            } else {
                (0, m)
            };
            for h in 0..hq {
                let kvh = h / gqa;
                let mut scores = Vec::new();
                let mut mx = f32::NEG_INFINITY;
                for c in 0..m {
                    let mut ok = c >= ts && c < te;
                    if mask_t != 1 {
                        ok &= c <= qp;
                    }
                    if mask_t == 2 && kv_blk[c] != 0 && c != qp {
                        ok = false;
                    }
                    if ok {
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            let qv = f16_to_f32(q_f16[(tok * hq + h) * hd + d]);
                            let kv = f16_to_f32(k_f16[(kvh * kvs + c) * hd + d]);
                            dot += qv * kv;
                        }
                        let s = dot * scale;
                        mx = mx.max(s);
                        scores.push((c, s));
                    }
                }
                let mut sum = 0.0f32;
                for &(c, s) in &scores {
                    let w = (s - mx).exp();
                    sum += w;
                    for d in 0..hd {
                        cpu_out[(tok * hq + h) * hd + d] += w * f16_to_f32(v_f16[(kvh * kvs + c) * hd + d]);
                    }
                }
                let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                for d in 0..hd {
                    cpu_out[(tok * hq + h) * hd + d] *= inv;
                }
            }
        }

        let d_q = if use_f16_q {
            alloc_up(&mut g, &q_f16.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<_>>())
        } else {
            alloc_up(&mut g, &q_f32.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>())
        };
        let d_k = alloc_up(&mut g, &k_f16.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<_>>());
        let d_v = alloc_up(&mut g, &v_f16.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<_>>());
        let out_bytes = if write_i8 {
            (m * hq * hd).div_ceil(256) * 256 + (m * hq) * 4
        } else {
            m * hq * hd * 4
        };
        let d_out = alloc_zero(&mut g, out_bytes);
        let d_qp = if use_doc {
            alloc_up(&mut g, &q_pos.iter().flat_map(|u| u.to_le_bytes()).collect::<Vec<_>>())
        } else {
            0
        };
        let d_blk = if mask_t == 2 {
            alloc_up(&mut g, &kv_blk.iter().flat_map(|u| u.to_le_bytes()).collect::<Vec<_>>())
        } else {
            0
        };
        let d_doc = if use_doc {
            alloc_up(&mut g, &doc_spans.iter().flat_map(|u| u.to_le_bytes()).collect::<Vec<_>>())
        } else {
            0
        };
        let mut flags = 32u32;
        if use_f16_q {
            flags |= 512;
        }
        flags |= if write_i8 { 64 } else { 1 };
        let (gx, gy) = if gqa == 4 {
            flags |= 8;
            (hkv as u32, (m as u32).div_ceil(16))
        } else if gqa == 2 {
            flags |= 4;
            (hkv as u32, (m as u32).div_ceil(32))
        } else {
            (hq as u32, (m as u32).div_ceil(64))
        };
        let mut pfa = (
            d_q,
            d_k,
            d_v,
            d_out,
            d_qp,
            d_blk,
            d_doc,
            m as u32,
            m as u32,
            kvs as u32,
            hq as u32,
            hkv as u32,
            hd as u32,
            0u32,
            mask_t,
            scale,
            flags,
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
        ctx.api
            .check(
                unsafe {
                    (ctx.api.cu_launch_kernel)(
                        ctx.aux_fns().unwrap().flash_attn_gqa_tc_d128_smem,
                        gx,
                        gy,
                        1,
                        128,
                        1,
                        1,
                        0,
                        ptr::null_mut(),
                        prm.as_mut_ptr(),
                        ptr::null_mut(),
                    )
                },
                "flash_attn_gqa_tc_d128_smem",
            )
            .unwrap();
        let raw = dl_bytes(d_out, out_bytes);
        let mut gpu_out = vec![0.0f32; m * hq * hd];
        if write_i8 {
            let sc_off = (m * hq * hd).div_ceil(256) * 256;
            for th in 0..(m * hq) {
                let sb = &raw[sc_off + th * 4..sc_off + (th + 1) * 4];
                let sc = f32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]]);
                for d in 0..hd {
                    let qi = raw[th * hd + d] as i8;
                    gpu_out[th * hd + d] = (qi as f32) * sc;
                }
            }
        } else {
            for i in 0..gpu_out.len() {
                gpu_out[i] = f32::from_le_bytes([
                    raw[i * 4],
                    raw[i * 4 + 1],
                    raw[i * 4 + 2],
                    raw[i * 4 + 3],
                ]);
            }
        }
        let max_err = gpu_out
            .iter()
            .zip(cpu_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let tol = if write_i8 { 0.03 } else { 0.002 };
        assert!(
            max_err < tol,
            "flash_attn_gqa_tc_d128_smem parity failed (m={}, hq={}, hkv={}, mask={}, doc={}, f16={}, i8={}): max_err={} >= {}",
            m, hq, hkv, mask_t, use_doc, use_f16_q, write_i8, max_err, tol
        );
    }
}

#[test]
fn test_cuda_2pass_hadamard_rmsnorm_and_splitk_reduce_parity() {
    use geru_rt::gpu::cuda_backend::CudaContext;
    use geru_rt::gpu::cuda_sys::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES;
    use geru_rt::kernels::{
        fwht_128_2pass_f32_rows_in_place_parallel, fwht_128_rows_with_mode_parallel,
    };
    use geru_rt::quant::f32_to_f16;
    use std::ffi::c_void;
    use std::ptr;

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan {
        eprintln!("Skipping 2-pass CUDA parity test (GERU_GPU_BACKEND=vulkan)");
        return;
    }
    let ctx = match CudaContext::global() {
        Ok(c) => c,
        Err(_) => {
            eprintln!("Skipping 2-pass CUDA parity test (no CUDA Driver/GPU)");
            return;
        }
    };
    ctx.make_current().expect("ctx.make_current()");

    for (kname, func) in [
        ("rmsnorm_quant_i8", ctx.fns.rmsnorm_quant_i8),
        ("splitk_reduce_rmsnorm_i8", ctx.fns.splitk_reduce_rmsnorm_i8),
    ] {
        assert_eq!(
            ctx.api
                .func_attribute(func, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)
                .unwrap(),
            0,
            "{} must have 0B local spill",
            kname
        );
    }

    struct AllocGuard<'a> {
        ctx: &'a CudaContext,
        allocs: Vec<u64>,
    }
    impl<'a> Drop for AllocGuard<'a> {
        fn drop(&mut self) {
            unsafe {
                for p in self.allocs.drain(..) {
                    let _ = (self.ctx.api.cu_mem_free)(p);
                }
            }
        }
    }
    let mut g = AllocGuard {
        ctx: &ctx,
        allocs: Vec::new(),
    };
    let alloc_up = |g: &mut AllocGuard, bytes: &[u8]| -> u64 {
        let mut d = 0u64;
        g.ctx
            .api
            .check(unsafe { (g.ctx.api.cu_mem_alloc)(&mut d, bytes.len().max(256)) }, "alloc")
            .unwrap();
        g.allocs.push(d);
        if !bytes.is_empty() {
            g.ctx
                .api
                .check(
                    unsafe {
                        (g.ctx.api.cu_memcpy_htod_async)(
                            d,
                            bytes.as_ptr() as *const c_void,
                            bytes.len(),
                            ptr::null_mut(),
                        )
                    },
                    "h2d",
                )
                .unwrap();
        }
        d
    };
    let alloc_zero = |g: &mut AllocGuard, len: usize| -> u64 {
        let mut d = 0u64;
        g.ctx
            .api
            .check(unsafe { (g.ctx.api.cu_mem_alloc)(&mut d, len.max(256)) }, "allocz")
            .unwrap();
        g.allocs.push(d);
        g.ctx
            .api
            .check(
                unsafe {
                    (g.ctx.api.cu_memset_d32_async)(d, 0, len.max(4).div_ceil(4), ptr::null_mut())
                },
                "zero",
            )
            .unwrap();
        d
    };
    let dl_bytes = |d: u64, len: usize| -> Vec<u8> {
        let mut out = vec![0u8; len];
        ctx.api
            .check(
                unsafe {
                    (ctx.api.cu_memcpy_dtoh_async)(
                        out.as_mut_ptr() as *mut c_void,
                        d,
                        len,
                        ptr::null_mut(),
                    )
                },
                "d2h",
            )
            .unwrap();
        ctx.api
            .check(unsafe { (ctx.api.cu_stream_synchronize)(ptr::null_mut()) }, "sync")
            .unwrap();
        out
    };
    let f32s_to_bytes = |v: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for &x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    };
    let u16s_to_bytes = |v: &[u16]| -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 2);
        for &x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    };
    let dequant_oq8 = |raw: &[u8], m: usize, k: usize, i8_row: bool| -> Vec<f32> {
        let sc_off = (m * k).div_ceil(256) * 256;
        let grp_size = if i8_row { k } else { 128 };
        let n_grps = k / grp_size;
        let mut out = vec![0.0f32; m * k];
        for r in 0..m {
            for grp in 0..n_grps {
                let off = sc_off + (r * n_grps + grp) * 4;
                let sc = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                for j in 0..grp_size {
                    let idx = r * k + grp * grp_size + j;
                    out[idx] = (raw[idx] as i8 as f32) * sc;
                }
            }
        }
        out
    };
    let max_rel_err = |a: &[f32], b: &[f32]| -> (f32, f32) {
        let mut max_abs = 0.0f32;
        let mut max_elem = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            max_abs = max_abs.max((x - y).abs());
            max_elem = max_elem.max(y.abs());
        }
        (max_abs, max_abs / max_elem.max(1e-6))
    };

    let m = 3usize;
    let eps = 1e-6f32;
    for &k in &[1024usize, 2560usize, 4096usize] {
        // Deliberately inject 100x block-scale spikes across 128-element blocks to stress 2-pass mixing.
        let x: Vec<f32> = (0..m * k)
            .map(|i| {
                let col = i % k;
                let blk = col / 128;
                let mult = if blk == 0 { 25.0 } else if blk == 3 { 8.0 } else { 0.25 };
                ((((i.wrapping_mul(41) % 97) as f32) - 48.0) * 0.03) * mult
            })
            .collect();
        let res: Vec<f32> = (0..m * k)
            .map(|i| (((i.wrapping_mul(29) % 83) as f32) - 41.0) * 0.015)
            .collect();
        let gamma: Vec<f32> = (0..k)
            .map(|j| 0.5 + 1.5 * (((j * 13) % 31) as f32 / 31.0))
            .collect();

        // CPU reference: norm((x + res)) * gamma, plus 2-pass FWHT_128.
        let mut cpu_norm = vec![0.0f32; m * k];
        for r in 0..m {
            let mut ss = 0.0f64;
            for j in 0..k {
                let v = (x[r * k + j] + res[r * k + j]) as f64;
                ss += v * v;
            }
            let inv = (1.0 / ((ss / k as f64 + eps as f64).sqrt())) as f32;
            for j in 0..k {
                cpu_norm[r * k + j] = (x[r * k + j] + res[r * k + j]) * inv * gamma[j];
            }
        }
        let mut cpu_rot = cpu_norm.clone();
        fwht_128_2pass_f32_rows_in_place_parallel(&mut cpu_rot, k, 1);

        let d_gam = alloc_up(&mut g, &f32s_to_bytes(&gamma));
        let n_g128 = k / 128;
        let oq8_bytes = (m * k).div_ceil(256) * 256 + m * n_g128 * 4;
        let d_of32 = alloc_zero(&mut g, m * k * 4);
        let d_oq8 = alloc_zero(&mut g, oq8_bytes);

        // 1) rmsnorm_quant_i8 F32 + residual + gamma + out_f32 (both i8_row and i8_g128)
        for &i8_row in &[false, true] {
            let d_x = alloc_up(&mut g, &f32s_to_bytes(&x));
            let d_res = alloc_up(&mut g, &f32s_to_bytes(&res));
            let flags = 1u32 | 4u32 | 256u32 | 4096u32 | 65536u32 | if i8_row { 512 } else { 0 };
            let mut p = (
                d_x, d_res, d_gam, d_of32, d_oq8, m as u32, k as u32, eps, flags, 0u64,
            );
            let mut prm: [*mut c_void; 10] = [
                &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void,
                &mut p.2 as *mut _ as *mut c_void, &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
                &mut p.8 as *mut _ as *mut c_void, &mut p.9 as *mut _ as *mut c_void,
            ];
            ctx.api
                .check(
                    unsafe {
                        (ctx.api.cu_launch_kernel)(
                            ctx.fns.rmsnorm_quant_i8,
                            m as u32, 1, 1, 256, 1, 1, (k * 4) as u32, ptr::null_mut(),
                            prm.as_mut_ptr(), ptr::null_mut(),
                        )
                    },
                    "rmsnorm_quant_i8 2pass f32",
                )
                .unwrap();
            let raw_oq8 = dl_bytes(d_oq8, oq8_bytes);
            let gpu_deq = dequant_oq8(&raw_oq8, m, k, i8_row);
            let (m_abs, m_rel) = max_rel_err(&gpu_deq, &cpu_rot);
            assert!(
                m_rel < 0.025,
                "rmsnorm_quant_i8 2pass F32 parity failed (k={}, i8_row={}): max_abs={}, max_rel={}",
                k, i8_row, m_abs, m_rel
            );
            let raw_of32 = dl_bytes(d_of32, m * k * 4);
            let gpu_f32: Vec<f32> = raw_of32
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let (f32_abs, _) = max_rel_err(&gpu_f32, &cpu_norm);
            assert!(
                f32_abs < 1e-4,
                "rmsnorm_quant_i8 2pass out_f32 must stay unrotated (k={}, i8_row={}): max_abs={}",
                k, i8_row, f32_abs
            );
        }

        // 2) rmsnorm_quant_i8 qonly Pass-2-only (W_o path: Pass 1 already in input, Pass 2 only `flags |= 65536` without 4096)
        let mut p1_only = cpu_norm.clone();
        fwht_128_rows_with_mode_parallel(&mut p1_only, k, 1, true, false);
        for &i8_row in &[false, true] {
            let d_in = if i8_row {
                let p1_f16: Vec<u16> = p1_only.iter().map(|&v| f32_to_f16(v)).collect();
                alloc_up(&mut g, &u16s_to_bytes(&p1_f16))
            } else {
                alloc_up(&mut g, &f32s_to_bytes(&p1_only))
            };
            let flags = 16u32 | 256u32 | 65536u32 | if i8_row { 512 | 1024 } else { 0 };
            let mut p = (d_in, 0u64, 0u64, 0u64, d_oq8, m as u32, k as u32, eps, flags, 0u64);
            let mut prm: [*mut c_void; 10] = [
                &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void,
                &mut p.2 as *mut _ as *mut c_void, &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
                &mut p.8 as *mut _ as *mut c_void, &mut p.9 as *mut _ as *mut c_void,
            ];
            ctx.api
                .check(
                    unsafe {
                        (ctx.api.cu_launch_kernel)(
                            ctx.fns.rmsnorm_quant_i8,
                            m as u32, 1, 1, 256, 1, 1, (k * 4) as u32, ptr::null_mut(),
                            prm.as_mut_ptr(), ptr::null_mut(),
                        )
                    },
                    "rmsnorm_quant_i8 qonly pass2",
                )
                .unwrap();
            let raw_oq8 = dl_bytes(d_oq8, oq8_bytes);
            let gpu_deq = dequant_oq8(&raw_oq8, m, k, i8_row);
            let (m_abs, m_rel) = max_rel_err(&gpu_deq, &cpu_rot);
            assert!(
                m_rel < 0.025,
                "rmsnorm_quant_i8 W_o Pass-2-only parity failed (k={}, i8_row={}): max_abs={}, max_rel={}",
                k, i8_row, m_abs, m_rel
            );
        }

        // 3) rmsnorm_quant_i8 BF16 input (Layer 0 Branch A general path)
        let x_bf16: Vec<u16> = x.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
        let x_bf16_f32: Vec<f32> = x_bf16
            .iter()
            .map(|&b| f32::from_bits((b as u32) << 16))
            .collect();
        let mut cpu_bf_rot = vec![0.0f32; m * k];
        for r in 0..m {
            let ss: f64 = (0..k).map(|j| (x_bf16_f32[r * k + j] as f64).powi(2)).sum();
            let inv = (1.0 / ((ss / k as f64 + eps as f64).sqrt())) as f32;
            for j in 0..k {
                cpu_bf_rot[r * k + j] = x_bf16_f32[r * k + j] * inv * gamma[j];
            }
        }
        fwht_128_2pass_f32_rows_in_place_parallel(&mut cpu_bf_rot, k, 1);
        for &i8_row in &[false, true] {
            let d_bf = alloc_up(&mut g, &u16s_to_bytes(&x_bf16));
            let flags = 64u32 | 256u32 | 4096u32 | 65536u32 | if i8_row { 512 } else { 0 };
            let mut p = (d_bf, 0u64, d_gam, 0u64, d_oq8, m as u32, k as u32, eps, flags, 0u64);
            let mut prm: [*mut c_void; 10] = [
                &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void,
                &mut p.2 as *mut _ as *mut c_void, &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
                &mut p.8 as *mut _ as *mut c_void, &mut p.9 as *mut _ as *mut c_void,
            ];
            ctx.api
                .check(
                    unsafe {
                        (ctx.api.cu_launch_kernel)(
                            ctx.fns.rmsnorm_quant_i8,
                            m as u32, 1, 1, 256, 1, 1, (k * 4) as u32, ptr::null_mut(),
                            prm.as_mut_ptr(), ptr::null_mut(),
                        )
                    },
                    "rmsnorm_quant_i8 2pass bf16",
                )
                .unwrap();
            let raw_oq8 = dl_bytes(d_oq8, oq8_bytes);
            let gpu_deq = dequant_oq8(&raw_oq8, m, k, i8_row);
            let (m_abs, m_rel) = max_rel_err(&gpu_deq, &cpu_bf_rot);
            assert!(
                m_rel < 0.025,
                "rmsnorm_quant_i8 2pass BF16 parity failed (k={}, i8_row={}): max_abs={}, max_rel={}",
                k, i8_row, m_abs, m_rel
            );
        }

        // 4) splitk_reduce_rmsnorm_i8 (`split_k = 2` partials + bias + residual + gamma)
        let split_k = 2u32;
        let bias: Vec<f32> = (0..k)
            .map(|j| (((j * 19) % 43) as f32 - 21.0) * 0.01)
            .collect();
        let mut part = vec![0.0f32; (split_k as usize) * m * k];
        for i in 0..m * k {
            let p0 = x[i] * 0.6 - bias[i % k] * 0.5;
            let p1 = x[i] * 0.4 - bias[i % k] * 0.5;
            part[i] = p0;
            part[m * k + i] = p1;
        }
        let d_part = alloc_up(&mut g, &f32s_to_bytes(&part));
        let d_bias = alloc_up(&mut g, &f32s_to_bytes(&bias));
        for &i8_row in &[false, true] {
            let d_x = alloc_up(&mut g, &f32s_to_bytes(&res));
            let red_flags =
                1u32 | 4u32 | 256u32 | 4096u32 | 65536u32 | if i8_row { 512 } else { 0 };
            let mut rp = (
                d_part, d_bias, d_x, d_gam, d_of32, d_oq8, m as u32, k as u32, split_k, eps,
                red_flags,
            );
            let mut rprm: [*mut c_void; 11] = [
                &mut rp.0 as *mut _ as *mut c_void, &mut rp.1 as *mut _ as *mut c_void,
                &mut rp.2 as *mut _ as *mut c_void, &mut rp.3 as *mut _ as *mut c_void,
                &mut rp.4 as *mut _ as *mut c_void, &mut rp.5 as *mut _ as *mut c_void,
                &mut rp.6 as *mut _ as *mut c_void, &mut rp.7 as *mut _ as *mut c_void,
                &mut rp.8 as *mut _ as *mut c_void, &mut rp.9 as *mut _ as *mut c_void,
                &mut rp.10 as *mut _ as *mut c_void,
            ];
            ctx.api
                .check(
                    unsafe {
                        (ctx.api.cu_launch_kernel)(
                            ctx.fns.splitk_reduce_rmsnorm_i8,
                            m as u32, 1, 1, 256, 1, 1, (k * 4) as u32, ptr::null_mut(),
                            rprm.as_mut_ptr(), ptr::null_mut(),
                        )
                    },
                    "splitk_reduce_rmsnorm_i8 2pass",
                )
                .unwrap();
            let raw_oq8 = dl_bytes(d_oq8, oq8_bytes);
            let gpu_deq = dequant_oq8(&raw_oq8, m, k, i8_row);
            let (m_abs, m_rel) = max_rel_err(&gpu_deq, &cpu_rot);
            assert!(
                m_rel < 0.025,
                "splitk_reduce_rmsnorm_i8 2pass parity failed (k={}, i8_row={}): max_abs={}, max_rel={}",
                k, i8_row, m_abs, m_rel
            );
        }
    }
}

#[test]
fn test_gpu_mrl_dim_zero_and_vulkan_empty_rerank_rejected() {
    let gguf_path = temp_test_path("gpu_mrl_zero_empty_rerank.gguf");
    build_synthetic_rerank_gguf(&gguf_path, false);

    let bad_cfg = EngineConfig {
        num_threads: 2,
        device: DevicePreference::Gpu,
        mrl_dim: Some(0),
        ..Default::default()
    };
    assert!(matches!(
        GeruEngine::open(&gguf_path, bad_cfg),
        Err(geru_rt::error::GeruError::InvalidConfig(_))
    ));

    if VulkanContext::global().is_ok() {
        let _g = EnvVarGuard::set("GERU_GPU_BACKEND", "vulkan");
        let mut vk_eng = GeruEngine::open(
            &gguf_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Gpu,
                ..Default::default()
            },
        )
        .expect("open Vulkan engine");
        assert_eq!(vk_eng.active_backend(), "Vulkan");

        if let Some(ref mut gpu) = vk_eng.gpu {
            assert!(matches!(
                gpu.set_mrl_dim(Some(0)),
                Err(geru_rt::error::GeruError::InvalidConfig(_))
            ));
            let empty_cand: Vec<(usize, Vec<u32>, std::ops::Range<usize>)> = vec![(0, Vec::new(), 0..0)];
            let err = gpu
                .rerank_tokenized(
                    &empty_cand,
                    &vk_eng.tokenizer,
                    &mut vk_eng.vocab_embedder,
                    &vk_eng.mmap,
                    &vk_eng.model.layers,
                    vk_eng.requant_cache.as_deref(),
                    &None,
                )
                .expect_err("Vulkan rerank_tokenized must reject empty token sequence");
            assert!(err.to_string().contains("empty token sequence"), "err={err}");
        } else {
            panic!("expected Vulkan GpuEngine");
        }
    }

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if !want_vulkan && geru_rt::gpu::cuda_backend::CudaContext::global().is_ok() {
        let mut cu_eng = GeruEngine::open(
            &gguf_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Cuda,
                ..Default::default()
            },
        )
        .expect("open CUDA engine");
        assert_eq!(cu_eng.active_backend(), "CUDA");
        if let Some(ref mut gpu) = cu_eng.gpu {
            assert!(matches!(
                gpu.set_mrl_dim(Some(0)),
                Err(geru_rt::error::GeruError::InvalidConfig(_))
            ));
            let empty_cand: Vec<(usize, Vec<u32>, std::ops::Range<usize>)> = vec![(0, Vec::new(), 0..0)];
            let err = gpu
                .rerank_tokenized(
                    &empty_cand,
                    &cu_eng.tokenizer,
                    &mut cu_eng.vocab_embedder,
                    &cu_eng.mmap,
                    &cu_eng.model.layers,
                    cu_eng.requant_cache.as_deref(),
                    &None,
                )
                .expect_err("CUDA rerank_tokenized must reject empty token sequence");
            assert!(err.to_string().contains("empty token sequence"), "err={err}");
        } else {
            panic!("expected CUDA GpuEngine");
        }
    }

    let _ = std::fs::remove_file(&gguf_path);
}

#[test]
fn test_wdown_rot128_p2_quant_i8_parity() {
    use geru_rt::gpu::cuda_backend::CudaContext;
    use geru_rt::gpu::cuda_sys::*;
    use geru_rt::quant::f16_to_f32;
    use geru_rt::requant::{fwht_128_2pass_f64_in_place, fwht_128_f64_in_place};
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
    let aux = ctx.aux_fns().expect("aux_fns");
    let p2_fn = aux.wdown_rot128_p2_quant_i8;
    let spill_bytes = api
        .func_attribute(p2_fn, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)
        .expect("local_size_bytes");
    assert_eq!(
        spill_bytes, 0,
        "wdown_rot128_p2_quant_i8 spilled {} bytes to local memory",
        spill_bytes
    );

    let cases: &[(usize, usize)] = &[(1, 256), (7, 3072), (64, 9728), (5, 12288)];
    for &(m, k) in cases {
        let mut raw_f32 = vec![0.0f32; m * k];
        for r in 0..m {
            for c in 0..k {
                let mut v = (((r * 131 + c * 37 + 11) % 101) as f32 - 50.0) * 0.03;
                // Inject strong single-channel outliers to verify cross-block 2-pass dispersion.
                if c == (r * 257 + 19) % k {
                    v = 180.0;
                }
                raw_f32[r * k + c] = v;
            }
        }

        // Pre-apply Pass-1 H_128 for flag modes 0 (F32 post-P1) and 1 (F16 post-P1).
        let mut p1_f32 = raw_f32.clone();
        for row in p1_f32.chunks_exact_mut(k) {
            for blk in row.chunks_exact_mut(128) {
                let mut f64_blk: [f64; 128] = [0.0; 128];
                for i in 0..128 {
                    f64_blk[i] = blk[i] as f64;
                }
                fwht_128_f64_in_place(&mut f64_blk);
                for i in 0..128 {
                    blk[i] = f64_blk[i] as f32;
                }
            }
        }
        let p1_f16: Vec<u16> = p1_f32
            .iter()
            .map(|&v| geru_rt::quant::f32_to_f16(v))
            .collect();

        let out_q_bytes = ((m * k) + 255) & !255;
        let out_total_bytes = out_q_bytes + m * 4;
        let dyn_smem = ((k / 128) * 260) as u32;

        for flag_mode in [0u32, 1u32, 2u32] {
            let in_bytes: Vec<u8> = match flag_mode {
                0 => p1_f32.iter().flat_map(|v| v.to_le_bytes()).collect(),
                1 => p1_f16.iter().flat_map(|v| v.to_le_bytes()).collect(),
                2 => raw_f32.iter().flat_map(|v| v.to_le_bytes()).collect(),
                _ => unreachable!(),
            };
            let mut d_in: u64 = 0;
            let mut d_out: u64 = 0;
            api.check(
                unsafe { (api.cu_mem_alloc)(&mut d_in, in_bytes.len().max(256)) },
                "alloc_in",
            )
            .unwrap();
            api.check(
                unsafe { (api.cu_mem_alloc)(&mut d_out, out_total_bytes.max(256)) },
                "alloc_out",
            )
            .unwrap();
            api.check(
                unsafe {
                    (api.cu_memcpy_htod_async)(
                        d_in,
                        in_bytes.as_ptr() as *const c_void,
                        in_bytes.len(),
                        ptr::null_mut(),
                    )
                },
                "h2d",
            )
            .unwrap();
            api.check(
                unsafe {
                    (api.cu_memset_d32_async)(d_out, 0, out_total_bytes.div_ceil(4), ptr::null_mut())
                },
                "zero",
            )
            .unwrap();

            let mut p0 = d_in;
            let mut p1 = d_out;
            let mut p2 = m as u32;
            let mut p3 = k as u32;
            let mut p4 = flag_mode;
            let mut prm: [*mut c_void; 5] = [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
                &mut p4 as *mut _ as *mut c_void,
            ];
            api.check(
                unsafe {
                    (api.cu_launch_kernel)(
                        p2_fn,
                        m as u32,
                        1,
                        1,
                        256,
                        1,
                        1,
                        dyn_smem,
                        ptr::null_mut(),
                        prm.as_mut_ptr(),
                        ptr::null_mut(),
                    )
                },
                "launch_wdown_p2",
            )
            .unwrap();
            api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "sync")
                .unwrap();

            let mut host_out = vec![0u8; out_total_bytes];
            api.check(
                unsafe {
                    (api.cu_memcpy_dtoh_async)(
                        host_out.as_mut_ptr() as *mut c_void,
                        d_out,
                        out_total_bytes,
                        ptr::null_mut(),
                    )
                },
                "d2h",
            )
            .unwrap();
            api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "sync_d2h")
                .unwrap();
            unsafe {
                let _ = (api.cu_mem_free)(d_in);
                let _ = (api.cu_mem_free)(d_out);
            }

            let tol_rel = 2e-3f64;
            for r in 0..m {
                let mut ref_row = vec![0.0f64; k];
                for c in 0..k {
                    ref_row[c] = match flag_mode {
                        1 => f16_to_f32(p1_f16[r * k + c]) as f64,
                        _ => raw_f32[r * k + c] as f64,
                    };
                }
                if flag_mode == 1 {
                    // For flag_mode=1 input already includes F16 Pass-1 H_128, so apply P + Pass-2 H_128.
                    let n_blocks = k / 128;
                    let mut scratch = vec![0.0f64; k];
                    for b in 0..n_blocks {
                        for j in 0..128 {
                            scratch[j * n_blocks + b] = ref_row[b * 128 + j];
                        }
                    }
                    for (idx, chunk) in scratch.chunks_exact_mut(128).enumerate() {
                        let blk: &mut [f64; 128] = chunk.try_into().unwrap();
                        fwht_128_f64_in_place(blk);
                        ref_row[idx * 128..(idx + 1) * 128].copy_from_slice(blk);
                    }
                } else {
                    fwht_128_2pass_f64_in_place(&mut ref_row);
                }
                let ref_amax = ref_row.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
                let ref_scale = ref_amax / 127.0;
                let sc_off = out_q_bytes + r * 4;
                let gpu_scale =
                    f32::from_le_bytes(host_out[sc_off..sc_off + 4].try_into().unwrap()) as f64;
                let rel_err = (gpu_scale - ref_scale).abs() / ref_scale.max(1e-12);
                assert!(
                    rel_err < tol_rel,
                    "scale mismatch (m={}, k={}, flag={}) row={}: gpu={} ref={} rel_err={}",
                    m,
                    k,
                    flag_mode,
                    r,
                    gpu_scale,
                    ref_scale,
                    rel_err
                );

                let ref_f32: Vec<f32> = ref_row.iter().map(|&v| v as f32).collect();
                let mut deq_f32 = vec![0.0f32; k];
                for c in 0..k {
                    deq_f32[c] = (host_out[r * k + c] as i8) as f32 * (gpu_scale as f32);
                }
                let cos = cosine_similarity_f32(&ref_f32, &deq_f32);
                assert!(
                    cos >= 0.9999,
                    "cosine too low (m={}, k={}, flag={}) row={}: cos={}",
                    m,
                    k,
                    flag_mode,
                    r,
                    cos
                );
            }
        }
    }
}

#[test]
fn test_gpu_mrl_out_of_bounds_rejected_and_valid_mrl_parity() {
    let gguf_path = temp_test_path("gpu_mrl_bounds_and_parity.gguf");
    generate_canonical_gguf_v3(&gguf_path, ModelArchPreset::MiniTest, Some(1), Some(128))
        .expect("generate MiniTest GGUF");

    let d_model = 128usize;
    let bad_open_cfg = EngineConfig {
        num_threads: 2,
        device: DevicePreference::Gpu,
        mrl_dim: Some(d_model + 1),
        ..Default::default()
    };
    assert!(matches!(
        GeruEngine::open(&gguf_path, bad_open_cfg),
        Err(geru_rt::error::GeruError::InvalidConfig(_))
    ));

    let mut cpu_ref = GeruEngine::open(
        &gguf_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .expect("open CPU reference");

    let prompt = "GPU Matryoshka dimension parity test";

    let check_backend = |eng: &mut GeruEngine, cpu_ref: &mut GeruEngine| {
        if let Some(ref mut gpu) = eng.gpu {
            assert!(matches!(
                gpu.set_mrl_dim(Some(d_model + 1)),
                Err(geru_rt::error::GeruError::InvalidConfig(_))
            ));
        } else {
            panic!("expected GpuEngine");
        }

        for &mrl in &[32usize, 64usize, d_model] {
            eng.config.mrl_dim = Some(mrl);
            cpu_ref.config.mrl_dim = Some(mrl);
            let (gpu_emb, _) = eng.embed(prompt).expect("GPU embed valid MRL");
            let (cpu_emb, _) = cpu_ref.embed(prompt).expect("CPU embed valid MRL");
            assert_eq!(gpu_emb.fp32.len(), mrl);
            assert_eq!(cpu_emb.fp32.len(), mrl);
            let gpu_norm: f32 = gpu_emb.fp32.iter().map(|&x| x * x).sum::<f32>().sqrt();
            assert!((gpu_norm - 1.0).abs() < 1e-4, "gpu_norm={gpu_norm} mrl={mrl}");
            let cos = cosine_similarity_f32(&cpu_emb.fp32, &gpu_emb.fp32);
            assert!(cos >= 0.995, "backend={} mrl={mrl} cos={cos}", eng.active_backend());
        }

        eng.config.mrl_dim = Some(d_model + 1);
        assert!(matches!(
            eng.embed(prompt),
            Err(geru_rt::error::GeruError::InvalidConfig(_))
        ));
    };

    if VulkanContext::global().is_ok() {
        let _g = EnvVarGuard::set("GERU_GPU_BACKEND", "vulkan");
        let mut vk_eng = GeruEngine::open(
            &gguf_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Gpu,
                ..Default::default()
            },
        )
        .expect("open Vulkan engine");
        assert_eq!(vk_eng.active_backend(), "Vulkan");
        check_backend(&mut vk_eng, &mut cpu_ref);
    }

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if !want_vulkan && geru_rt::gpu::cuda_backend::CudaContext::global().is_ok() {
        let mut cu_eng = GeruEngine::open(
            &gguf_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Cuda,
                ..Default::default()
            },
        )
        .expect("open CUDA engine");
        assert_eq!(cu_eng.active_backend(), "CUDA");
        check_backend(&mut cu_eng, &mut cpu_ref);
    }

    let _ = std::fs::remove_file(&gguf_path);
}






