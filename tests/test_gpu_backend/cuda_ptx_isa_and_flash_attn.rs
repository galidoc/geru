// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Integration tests for CUDA ISA register/spill gates, FlashAttention d256, IMMA fallbacks, and full PTX JIT.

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
fn test_cuda_isa_register_and_spill_gate() {
    use geru_rt::gpu::cuda_backend::CudaContext;
    use geru_rt::gpu::ptx_kernels::{
        compile_ptx, compile_ptx_core, flash_attn_tc_dyn_smem_bytes,
        flash_attn_tc_dyn_smem_bytes_for_cc,
    };

    // 1. PTX verification across SM 7.5 and SM 8.0+ (cp.async.wait_group 1 overlap, d=256 TC FA, and SM 8.0+ kernels).
    let core_sm75_bytes = compile_ptx_core(&geru_rt::gpu::ptx_kernels::CudaArchProfile::for_cc(7, 5));
    let core_sm75 = String::from_utf8_lossy(&core_sm75_bytes);
    assert!(
        core_sm75.contains(".visible .entry flash_attn_gqa_tc_d128("),
        "SM 7.5 Core PTX must include flash_attn_gqa_tc_d128"
    );
    assert!(
        !core_sm75.contains(".visible .entry flash_attn_gqa_tc_d128_smem("),
        "SM 7.5 Core PTX must omit SM 8.0+ flash_attn_gqa_tc_d128_smem for cold-start TTFE"
    );
    assert!(
        !core_sm75.contains(".visible .entry gemm_gate_up_swiglu_i8_tc_row_m32n32("),
        "SM 7.5 Core PTX must omit SM 8.0+ gemm_gate_up_swiglu_i8_tc_row_m32n32 for cold-start TTFE"
    );
    let core_sm89_bytes = compile_ptx_core(&geru_rt::gpu::ptx_kernels::CudaArchProfile::for_cc(8, 9));
    let core_sm89 = String::from_utf8_lossy(&core_sm89_bytes);
    assert!(
        core_sm89.contains(".visible .entry gemm_gate_up_swiglu_i8_tc_row_m32n32("),
        "SM 8.9 Core PTX must include gemm_gate_up_swiglu_i8_tc_row_m32n32 for warm 32t cold-cache"
    );
    assert!(
        !core_sm89.contains(".visible .entry flash_attn_gqa_tc_d128(")
            && !core_sm89.contains(".visible .entry flash_attn_gqa_tc_d128_smem("),
        "SM 8.9 Core PTX must omit heavy 4-warp d=128 FA kernels for cold-start TTFE"
    );
    let ptx_sm75_bytes = compile_ptx(&geru_rt::gpu::ptx_kernels::CudaArchProfile::for_cc(7, 5), false);
    let ptx_sm75 = String::from_utf8_lossy(&ptx_sm75_bytes);
    assert!(
        ptx_sm75.contains(".visible .entry flash_attn_gqa_tc_d256("),
        "SM 7.5 PTX missing flash_attn_gqa_tc_d256"
    );
    assert!(
        ptx_sm75.contains(".visible .entry flash_attn_gqa_tc_d128_smem("),
        "SM 7.5 PTX missing flash_attn_gqa_tc_d128_smem"
    );
    assert!(
        ptx_sm75.contains(".visible .entry gemm_gate_up_swiglu_i8_tc_row_m32n32("),
        "SM 7.5 PTX missing gemm_gate_up_swiglu_i8_tc_row_m32n32"
    );
    let ptx_sm80_bytes = compile_ptx(&geru_rt::gpu::ptx_kernels::CudaArchProfile::for_cc(8, 0), false);
    let ptx_sm80 = String::from_utf8_lossy(&ptx_sm80_bytes);
    assert!(
        ptx_sm80.contains(".visible .entry flash_attn_gqa_tc_d256("),
        "SM 8.0 PTX missing flash_attn_gqa_tc_d256"
    );
    for smem_kernel in [
        "flash_attn_gqa_tc_d128_smem",
        "gemm_gate_up_swiglu_i8_tc_row_m32n32",
    ] {
        assert!(
            ptx_sm80.contains(&format!(".visible .entry {}(", smem_kernel)),
            "SM 8.0 PTX missing kernel `{}`",
            smem_kernel
        );
    }
    let fa_d128_pos = ptx_sm80
        .find(".visible .entry flash_attn_gqa_tc_d128(")
        .expect("SM 8.0 PTX missing flash_attn_gqa_tc_d128");
    let fa_d128_slice = &ptx_sm80[fa_d128_pos..];
    let fa_d128_end = fa_d128_slice.find("\n.visible .entry ").unwrap_or(fa_d128_slice.len());
    assert!(
        fa_d128_slice[..fa_d128_end].contains("cp.async.wait_group 1;"),
        "SM 8.0 flash_attn_gqa_tc_d128 must use cp.async.wait_group 1 overlap"
    );
    let fa_2w_pos = ptx_sm80
        .find(".visible .entry flash_attn_gqa_tc_d128_2w(")
        .expect("SM 8.0 PTX missing flash_attn_gqa_tc_d128_2w");
    let fa_2w_slice = &ptx_sm80[fa_2w_pos..];
    let fa_2w_end = fa_2w_slice.find("\n.visible .entry ").unwrap_or(fa_2w_slice.len());
    assert!(
        fa_2w_slice[..fa_2w_end].contains("shl.b32 %r1, %r26, 1; setp.ge.u32 %p2, %r1, %r12;"),
        "flash_attn_gqa_tc_d128_2w must exit CTA-uniformly before bar.sync 0"
    );
    let fa_d256_pos = ptx_sm80
        .find(".visible .entry flash_attn_gqa_tc_d256(")
        .expect("SM 8.0 PTX missing flash_attn_gqa_tc_d256");
    assert!(
        ptx_sm80[fa_d256_pos..].contains("cp.async.wait_group 1;"),
        "SM 8.0 flash_attn_gqa_tc_d256 must use cp.async.wait_group 1 overlap"
    );
    assert_eq!(flash_attn_tc_dyn_smem_bytes(256), 49152);
    assert_eq!(flash_attn_tc_dyn_smem_bytes_for_cc(256, 7), 49152);
    assert_eq!(flash_attn_tc_dyn_smem_bytes_for_cc(256, 8), 65536);

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan {
        eprintln!("Skipping live CUDA ISA gate (GERU_GPU_BACKEND=vulkan); PTX syntax verified.");
        return;
    }
    let ctx = match CudaContext::global() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Skipping live CUDA ISA gate ({})", e);
            return;
        }
    };
    ctx.make_current().expect("ctx.make_current()");

    // Validate sm_75, sm_80, sm_86, sm_89 (and sm_90 / sm_120 when supported by driver) via cuLinkCreate_v2 on the host CUDA driver.
    let drv = ctx.arch_profile.driver_version;
    let mut targets: Vec<(i32, i32, usize, &'static str)> = vec![
        (7, 5, 75, "sm_75"),
        (8, 0, 80, "sm_80"),
        (8, 6, 86, "sm_86"),
        (8, 9, 89, "sm_89"),
    ];
    if drv >= 12000 {
        targets.push((9, 0, 90, "sm_90"));
    }
    if drv >= 12080 {
        targets.push((12, 0, 120, "sm_120"));
    }
    for &(maj, min, tgt, label) in &targets {
        for clk in [false, true] {
            let mut ptx = compile_ptx(&geru_rt::gpu::ptx_kernels::CudaArchProfile::for_cc(maj, min), clk);
            if ptx.last().copied() != Some(0) {
                ptx.push(0);
            }
            let (bytes, log) = ctx
                .api
                .validate_ptx_for_target(&ptx, tgt)
                .unwrap_or_else(|e| panic!("cuLink {} (clk={}) failed: {}", label, clk, e));
            assert!(bytes > 0, "empty cubin for {} clk={}: {}", label, clk, log);
            let lines: Vec<&str> = log.lines().collect();
            for (li, line) in lines.iter().enumerate() {
                if line.contains("gemm_gate_up_swiglu_i8_tc_m32n64")
                    || line.contains("'rmsnorm_quant_i8'")
                    || line.contains("layernorm_quant_i8")
                    || line.contains("gelu_quant_i8")
                    || line.contains("row_m128")
                    || line.contains("row_m32n32")
                    || line.contains("g128_m128")
                    || line.contains("flash_attn_gqa_tc_d128_smem")
                    || line.contains("flash_attn_gqa_tc_d256")
                {
                    let next_line = lines.get(li + 1).copied().unwrap_or("");
                    eprintln!("  [{} clk={}] {} | {}", label, clk, line, next_line.trim());
                }
                if line.contains("spill") && !line.contains("0 bytes spill stores, 0 bytes spill loads") {
                    let prev_line = li.checked_sub(1).and_then(|i| lines.get(i)).copied().unwrap_or("");
                    if prev_line.contains("flash_attn_gqa_tc_d256")
                        || (!clk && prev_line.contains("flash_attn_gqa_tc_d128_smem"))
                    {
                        eprintln!(
                            "  [{} clk={}] NOTE: ignoring documented cuLink -rdc stack artifact ({}: {}); whole-program LOCAL_SIZE_BYTES=0 enforced below",
                            label, clk, prev_line.trim(), line.trim()
                        );
                    } else {
                        panic!("{} (clk={}) spilled ({}): {}", label, clk, prev_line.trim(), line);
                    }
                }
            }
        }
    }

    // 2. Live CUDA context ISA register & zero-spill gate (default AND `_clk` modules).
    let check_module = |label: &str, stats: &[geru_rt::gpu::PipelineIsaStats]| {
        assert!(!stats.is_empty(), "{} isa_stats must not be empty", label);
        assert!(
            stats.iter().any(|s| s.pipeline_name == "flash_attn_gqa_tc_d256"),
            "{} missing flash_attn_gqa_tc_d256",
            label
        );
        for st in stats {
            assert_eq!(
                st.local_spill_bytes,
                Some(0),
                "{} kernel `{}` spilled ({:?} bytes)",
                label,
                st.pipeline_name,
                st.local_spill_bytes
            );
            let raw_spill = st
                .raw_statistics
                .iter()
                .find(|r| r.name == "LOCAL_SIZE_BYTES")
                .and_then(|r| r.value.parse::<u64>().ok());
            assert_eq!(
                raw_spill,
                Some(0),
                "{} kernel `{}` LOCAL_SIZE_BYTES={:?}",
                label,
                st.pipeline_name,
                raw_spill
            );
            let max_tpb = st
                .raw_statistics
                .iter()
                .find(|r| r.name == "MAX_THREADS_PER_BLOCK")
                .and_then(|r| r.value.parse::<u64>().ok())
                .unwrap_or(1024);
            let tpb = st
                .raw_statistics
                .iter()
                .find(|r| r.name == "THREADS_PER_CTA")
                .and_then(|r| r.value.parse::<u64>().ok())
                .unwrap_or(1);
            assert!(
                max_tpb >= tpb,
                "{} kernel `{}` MAX_THREADS_PER_BLOCK ({}) < THREADS_PER_CTA ({})",
                label,
                st.pipeline_name,
                max_tpb,
                tpb
            );
            eprintln!(
                "  [{:7}] {:32}: NUM_REGS={:?}, occ={:?}%, LOCAL_SIZE_BYTES={:?}, MAX_TPB={}/{}",
                label, st.pipeline_name, st.vgpr_count, st.occupancy_pct, st.local_spill_bytes, max_tpb, tpb
            );
        }
    };
    let _ = ctx.aux_fns().expect("CudaContext::aux_fns()");
    check_module("default", ctx.isa_stats());
    let cf = ctx.clock_fns().expect("CudaContext::clock_fns()");
    check_module("_clk", &cf.isa_stats);

    for row_name in [
        "gemm_i8_tc_row_m128",
        "gemm_i8_tc_row_m128n64",
        "gemm_i8_tc_g128_m128n64",
        "gemm_qkv_i8_tc_row_m128",
        "gemm_gate_up_swiglu_i8_tc_row_m128",
    ] {
        for (mod_lbl, mod_stats) in [("default", ctx.isa_stats()), ("_clk", &cf.isa_stats)] {
            let st = mod_stats
                .iter()
                .find(|s| s.pipeline_name == row_name)
                .unwrap_or_else(|| panic!("{} missing `{}` in isa_stats", mod_lbl, row_name));
            assert_eq!(
                st.local_spill_bytes,
                Some(0),
                "{} `{}` spilled {:?}B",
                mod_lbl,
                row_name,
                st.local_spill_bytes
            );
            assert!(
                st.vgpr_count.is_some() && st.occupancy_pct.is_some(),
                "{} `{}` missing reg/occupancy telemetry",
                mod_lbl,
                row_name
            );
        }
    }
    if ctx.arch_profile.is_ampere_plus() {
        for (mod_lbl, mod_stats) in [("default", ctx.isa_stats()), ("_clk", &cf.isa_stats)] {
            let st = mod_stats
                .iter()
                .find(|s| s.pipeline_name == "gemm_gate_up_swiglu_i8_tc_row_m64n128")
                .unwrap_or_else(|| panic!("{} missing `gemm_gate_up_swiglu_i8_tc_row_m64n128`", mod_lbl));
            assert_eq!(st.local_spill_bytes, Some(0), "{} `row_m64n128` spilled", mod_lbl);
            if mod_lbl == "default" {
                assert!(
                    st.vgpr_count.unwrap_or(0) <= 128,
                    "prod row_m64n128 vgprs {:?} > 128 (would block 2 CTAs/SM)",
                    st.vgpr_count
                );
            }
        }
    }
    let fa_smem_st = ctx
        .isa_stats()
        .iter()
        .find(|s| s.pipeline_name == "flash_attn_gqa_tc_d128_smem")
        .expect("default missing `flash_attn_gqa_tc_d128_smem`");
    assert_eq!(
        fa_smem_st.local_spill_bytes,
        Some(0),
        "default `flash_attn_gqa_tc_d128_smem` spilled {:?}B",
        fa_smem_st.local_spill_bytes
    );
    let fa_smem_regs = fa_smem_st.vgpr_count.expect("NUM_REGS present for flash_attn_gqa_tc_d128_smem");
    assert!(
        fa_smem_regs <= 128,
        "flash_attn_gqa_tc_d128_smem uses {} regs (must be <= 128)",
        fa_smem_regs
    );

    let min_occ_512_thr = (512.0 / (ctx.max_threads_sm.max(1024) as f64)) * 100.0 - 0.1;
    for row_8w in ["gemm_i8_tc_row_m128", "gemm_qkv_i8_tc_row_m128"] {
        let st = ctx
            .isa_stats()
            .iter()
            .find(|s| s.pipeline_name == row_8w)
            .unwrap_or_else(|| panic!("default missing `{}`", row_8w));
        let regs = st.vgpr_count.expect("NUM_REGS present");
        let occ = st.occupancy_pct.expect("occupancy_pct present");
        assert!(
            regs <= 128,
            "row_m128 8-warp occupancy cliff regression: `{}` uses {} regs (must be <= 128)",
            row_8w,
            regs
        );
        assert!(
            occ >= min_occ_512_thr,
            "row_m128 8-warp occupancy regression: `{}` occ={:.1}% (must be >= {:.1}% for 512 active thr/SM)",
            row_8w,
            occ,
            min_occ_512_thr
        );
    }
    for (mod_lbl, mod_stats) in [("default", ctx.isa_stats()), ("_clk", &cf.isa_stats)] {
        let st = mod_stats
            .iter()
            .find(|s| s.pipeline_name == "gemm_gate_up_swiglu_i8_tc_row_m128")
            .unwrap_or_else(|| panic!("{} missing gemm_gate_up_swiglu_i8_tc_row_m128", mod_lbl));
        let regs = st.vgpr_count.expect("NUM_REGS present");
        let occ = st.occupancy_pct.expect("occupancy_pct present");
        assert!(
            regs <= 128,
            "{} `gemm_gate_up_swiglu_i8_tc_row_m128` crossed 128R cliff: {} regs",
            mod_lbl,
            regs
        );
        assert!(
            occ >= min_occ_512_thr,
            "{} `gemm_gate_up_swiglu_i8_tc_row_m128` occupancy regression: occ={:.1}% (< {:.1}%)",
            mod_lbl,
            occ,
            min_occ_512_thr
        );
    }

    let find_stat = |name: &str| {
        ctx.isa_stats()
            .iter()
            .find(|s| s.pipeline_name == name)
            .unwrap_or_else(|| panic!("missing `{}` in ctx.isa_stats", name))
    };

    for m64_name in [
        "gemm_i8_tc_m64",
        "gemm_gate_up_swiglu_i8_tc_m64",
        "gemm_gate_up_swiglu_i8_tc_m64n64",
        "gemm_gate_up_swiglu_i8_tc_m64_sk",
        "gemm_qkv_i8_tc_m64",
    ] {
        let st = find_stat(m64_name);
        let regs = st.vgpr_count.expect("NUM_REGS present");
        let occ = st.occupancy_pct.expect("occupancy_pct present");
        assert!(
            regs <= 128,
            "m64 occupancy cliff regression: `{}` uses {} regs (must be <= 128)",
            m64_name,
            regs
        );
        assert!(
            occ >= min_occ_512_thr,
            "m64 occupancy regression: `{}` occ={:.1}% (must be >= {:.1}% for 512 active thr/SM)",
            m64_name,
            occ,
            min_occ_512_thr
        );
    }

    for (name, max_regs) in [
        ("rmsnorm_quant_i8", 64u64),
        ("gemm_i8_tc_m32", 64u64),
        ("gemm_qkv_i8_tc_m32", 64u64),
        ("gemm_i8_tc_m32n64", 96u64),
        ("gemm_qkv_i8_tc_m32n64", 96u64),
        ("gemm_i8_tc_m16", 96u64),
        ("gemm_qkv_i8_tc_m16", 96u64),
        ("gemm_gate_up_swiglu_i8_tc_m32n64", 80u64),
    ] {
        let st = find_stat(name);
        let regs = st.vgpr_count.expect("NUM_REGS present");
        assert!(
            regs <= max_regs,
            "Tile `{}` crossed SM occupancy cliff: NUM_REGS={} > {}",
            name,
            regs,
            max_regs
        );
    }
    let st_rn_clk = cf
        .isa_stats
        .iter()
        .find(|s| s.pipeline_name == "rmsnorm_quant_i8")
        .expect("_clk missing rmsnorm_quant_i8");
    let regs_rn_clk = st_rn_clk.vgpr_count.expect("_clk rmsnorm_quant_i8 NUM_REGS");
    assert!(
        regs_rn_clk <= 64,
        "_clk `rmsnorm_quant_i8` crossed 100% occ cliff: NUM_REGS={} > 64",
        regs_rn_clk
    );
    let st_m32n64 = find_stat("gemm_gate_up_swiglu_i8_tc_m32n64");
    let occ_m32n64 = st_m32n64.occupancy_pct.expect("occupancy_pct present");
    let smem_m32n64 = geru_rt::gpu::ptx_kernels::gemm_tc_smem_bytes_for_profile(
        &geru_rt::gpu::ptx_kernels::GEMM_GATE_UP_SWIGLU_TC_M32N64_CFG,
        &ctx.arch_profile,
        true,
    ) as i32;
    let ctas_m32n64 = if smem_m32n64 > 0 {
        (ctx.max_smem_sm / smem_m32n64).min(3)
    } else {
        3
    };
    let min_occ_m32n64 = ((ctas_m32n64 * 256) as f64 / (ctx.max_threads_sm.max(1024) as f64)) * 100.0 - 0.1;
    assert!(
        occ_m32n64 >= min_occ_m32n64,
        "m32n64 occupancy regression: occ={:.1}% (must be >= {:.1}% for {} CTAs/SM)",
        occ_m32n64,
        min_occ_m32n64,
        ctas_m32n64
    );
}

#[test]
fn test_cuda_flash_attn_tc_d256_parity() {
    let _tel_guard = TelemetryStateGuard::new();
    use geru_rt::gpu::cuda_backend::CudaContext;
    use geru_rt::gpu::cuda_sys::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES;
    use geru_rt::gpu::ptx_kernels::flash_attn_tc_dyn_smem_bytes_for_profile;
    use geru_rt::quant::{f16_to_f32, f32_to_f16};
    use std::ffi::c_void;
    use std::ptr;

    let want_vulkan = std::env::var("GERU_GPU_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("vulkan"));
    if want_vulkan {
        eprintln!("Skipping CUDA d=256 FA test (GERU_GPU_BACKEND=vulkan)");
        return;
    }
    let ctx = match CudaContext::global() {
        Ok(c) => c,
        Err(_) => {
            eprintln!("Skipping CUDA d=256 FA test (no CUDA Driver/GPU)");
            return;
        }
    };
    ctx.make_current().expect("ctx.make_current()");
    let st_d256 = ctx
        .isa_stats()
        .iter()
        .find(|s| s.pipeline_name == "flash_attn_gqa_tc_d256")
        .expect("flash_attn_gqa_tc_d256 ISA stats present");
    assert_eq!(st_d256.local_spill_bytes, Some(0), "d256 kernel must have 0 spills");
    assert_eq!(
        ctx.api
            .func_attribute(
                ctx.aux_fns().unwrap().flash_attn_gqa_tc_d256,
                CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
            )
            .unwrap(),
        0
    );

    // Part A: Direct `flash_attn_gqa_tc_d256` kernel parity across M=19/42, GQA=1/2/4, doc_span, F32 & i8_g128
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
        g.ctx.api
            .check(unsafe { (g.ctx.api.cu_mem_alloc)(&mut d, bytes.len().max(256)) }, "alloc")
            .unwrap();
        g.allocs.push(d);
        if !bytes.is_empty() {
            g.ctx.api
                .check(
                    unsafe {
                        (g.ctx.api.cu_memcpy_htod_async)(d, bytes.as_ptr() as *const c_void, bytes.len(), ptr::null_mut())
                    },
                    "h2d",
                )
                .unwrap();
        }
        d
    };
    let alloc_zero = |g: &mut AllocGuard, len: usize| -> u64 {
        let mut d = 0u64;
        g.ctx.api
            .check(unsafe { (g.ctx.api.cu_mem_alloc)(&mut d, len.max(256)) }, "allocz")
            .unwrap();
        g.allocs.push(d);
        g.ctx.api
            .check(unsafe { (g.ctx.api.cu_memset_d32_async)(d, 0, len.max(4).div_ceil(4), ptr::null_mut()) }, "zero")
            .unwrap();
        d
    };
    let dl_bytes = |d: u64, len: usize| -> Vec<u8> {
        let mut out = vec![0u8; len];
        ctx.api
            .check(
                unsafe { (ctx.api.cu_memcpy_dtoh_async)(out.as_mut_ptr() as *mut c_void, d, len, ptr::null_mut()) },
                "d2h",
            )
            .unwrap();
        ctx.api.check(unsafe { (ctx.api.cu_stream_synchronize)(ptr::null_mut()) }, "sync").unwrap();
        out
    };

    let hd = 256usize;
    let dyn_smem = flash_attn_tc_dyn_smem_bytes_for_profile(hd as u32, &ctx.arch_profile);
    for &(m, hq, hkv, mask_t, use_doc, use_f16_q, write_i8) in &[
        (19usize, 8usize, 4usize, 0u32, true, false, false),
        (19, 8, 2, 0, false, true, false),
        (42, 4, 2, 1, true, true, true),
        (42, 4, 2, 0, true, true, true),
        (32, 4, 4, 0, false, true, false),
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
                let inv = 1.0 / sum;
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
            (m * hq * hd).div_ceil(256) * 256 + (m * hq * (hd / 128)) * 4
        } else {
            m * hq * hd * 4
        };
        let d_out = alloc_zero(&mut g, out_bytes);
        let d_qp = if use_doc {
            alloc_up(&mut g, &q_pos.iter().flat_map(|u| u.to_le_bytes()).collect::<Vec<_>>())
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
            0u64,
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
        ctx.api
            .check(
                unsafe {
                    (ctx.api.cu_launch_kernel)(
                        ctx.aux_fns().unwrap().flash_attn_gqa_tc_d256,
                        gx,
                        gy,
                        1,
                        128,
                        1,
                        1,
                        dyn_smem,
                        ptr::null_mut(),
                        prm.as_mut_ptr(),
                        ptr::null_mut(),
                    )
                },
                "launch flash_attn_gqa_tc_d256",
            )
            .unwrap();
        let raw = dl_bytes(d_out, out_bytes);
        let gpu_f32: Vec<f32> = if write_i8 {
            let sc_off = (m * hq * hd).div_ceil(256) * 256;
            let n_grp = hd / 128;
            let mut dec = vec![0.0f32; m * hq * hd];
            for r in 0..m * hq {
                for g_idx in 0..n_grp {
                    let sb = sc_off + (r * n_grp + g_idx) * 4;
                    let s = f32::from_le_bytes(raw[sb..sb + 4].try_into().unwrap());
                    for d in 0..128 {
                        dec[r * hd + g_idx * 128 + d] = (raw[r * hd + g_idx * 128 + d] as i8 as f32) * s;
                    }
                }
            }
            dec
        } else {
            raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a, &b) in cpu_out.iter().zip(gpu_f32.iter()) {
            let da = f64::from(a);
            let db = f64::from(b);
            dot += da * db;
            na += da * da;
            nb += db * db;
        }
        let cos = if na > 0.0 && nb > 0.0 {
            (dot / (na.sqrt() * nb.sqrt())) as f32
        } else {
            1.0
        };
        let max_err = cpu_out
            .iter()
            .zip(gpu_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "  flash_attn_gqa_tc_d256 (M={}, GQA={}, mask={}, doc={}, f16Q={}, i8={}): cos={:.6}, max_err={:.3e}",
            m, gqa, mask_t, use_doc, use_f16_q, write_i8, cos, max_err
        );
        let min_cos = if write_i8 { 0.9998 } else { 0.9999 };
        assert!(cos >= min_cos, "d256 direct cos={} < {}", cos, min_cos);
    }

    // Part B: End-to-end synthetic `head_dim = 256` `.geru` container forward pass (`seq_len >= 16`)
    let geru_path = temp_test_path("d256_tc_fa.geru");
    build_synthetic_geru_v2_container_custom(&geru_path, 2, "last", 512, 1024, 4, 2, 256);

    let mut cpu = GeruEngine::open(
        &geru_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let mut gpu = GeruEngine::open(
        &geru_path,
        EngineConfig {
            num_threads: 2,
            device: DevicePreference::Gpu,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(gpu.active_backend(), "CUDA");

    let prompt = "Hello world Vulkan GPU streaming alpha beta ".repeat(3);
    let toks = cpu.tokenizer.encode(&prompt, true);
    assert!(toks.len() >= 16, "need seq_len >= 16, got {}", toks.len());
    let (ce, _, _) = cpu.embed_tokens_with_profile(&toks, false).unwrap();
    gpu.reset_deep_profiler();
    let (ge, _, _) = gpu.embed_tokens_with_profile(&toks, true).unwrap();
    let det = gpu.gpu_detailed_profile().expect("d=256 detailed profile");
    assert!(
        det.dispatch_telemetry
            .per_pipeline
            .iter()
            .any(|p| p.pipeline_name == "flash_attn_gqa_tc_d256"),
        "Expected flash_attn_gqa_tc_d256 dispatch telemetry, got: {:?}",
        det.dispatch_telemetry
            .per_pipeline
            .iter()
            .map(|p| &p.pipeline_name)
            .collect::<Vec<_>>()
    );
    let _ = gpu.generate_deep_profile_report(3.5);
    let cos_single = cosine_similarity_f32(&ce.fp32, &ge.fp32);
    eprintln!("  end-to-end d=256 (seq={}) cos={:.6}", toks.len(), cos_single);
    assert!(cos_single >= 0.9999, "d256 end-to-end single cos={} < 0.9999", cos_single);

    let batch2 = "Hello world Vulkan GPU alpha beta ".repeat(2);
    let toks2 = cpu.tokenizer.encode(&batch2, true);
    let (ce2, _, _) = cpu.embed_tokens_with_profile(&toks2, false).unwrap();
    let (ge2, _, _) = gpu.embed_tokens_with_profile(&toks2, false).unwrap();
    let cos_single2 = cosine_similarity_f32(&ce2.fp32, &ge2.fp32);
    eprintln!("  end-to-end d=256 single2 (seq={}) cos={:.6}", toks2.len(), cos_single2);
    let batch = [prompt.as_str(), batch2.as_str()];
    let (cb, _) = cpu.embed_batch(&batch).unwrap();
    let (gb, _) = gpu.embed_batch(&batch).unwrap();
    for (i, (c, ge_b)) in cb.iter().zip(gb.iter()).enumerate() {
        let cos_b = cosine_similarity_f32(&c.fp32, &ge_b.fp32);
        eprintln!("  end-to-end d=256 batch[{}] cos={:.6}", i, cos_b);
        assert!(cos_b >= 0.9995, "d256 end-to-end batch[{}] cos={} < 0.9995", i, cos_b);
    }
    let cos_b1_vs_s2 = cosine_similarity_f32(&ge2.fp32, &gb[1].fp32);
    eprintln!("  end-to-end d=256 GPU single2 vs GPU batch[1] cos={:.6}", cos_b1_vs_s2);
    assert!(cos_b1_vs_s2 >= 0.99995, "batch[1] diverged from single2: {}", cos_b1_vs_s2);

    let _ = std::fs::remove_file(&geru_path);
}

#[test]
fn test_gpu_v2_layout_twin_and_cpu_fallback() {
    let geru_path = temp_test_path("twin_repack.geru");
    build_synthetic_geru_v2_container(&geru_path, 3);

    // Verify 1D norms/biases are strictly outside layers_region!
    let raw = std::fs::read(&geru_path).unwrap();
    let view = geru_rt::format::GeruContainerView::parse_and_validate(&raw).unwrap();
    for t in view.tensors() {
        if t.layer_index >= 0 {
            assert_eq!(t.n_dims, 2, "1D tensor '{}' must not be in layers_region", t.name);
        }
    }
    drop(raw);

    let med_prompt = "Hello world Vulkan GPU streaming alpha beta ";
    let m32_prompt = med_prompt.repeat(2);
    let long_prompt = med_prompt.repeat(5);

    // Resident pass on compact .geru v0.1 container (all_layers cos >= 0.9980).
    // Streaming pass on larger layer-separable .geru v0.1 container verifies bounded CPU + GPU MiB streaming.
    let stream_geru_path = temp_test_path("twin_repack_stream.geru");
    build_synthetic_geru_v2_container_custom(&stream_geru_path, 4, "last", 512, 1536, 8, 2, 64);
    let (cpu_cap_mb, gpu_cap_mb) = {
        let cpu_probe = GeruEngine::open(
            &stream_geru_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Cpu,
                ..Default::default()
            },
        )
        .unwrap();
        let gpu_probe_res = GeruEngine::open(
            &stream_geru_path,
            EngineConfig {
                num_threads: 2,
                device: DevicePreference::Gpu,
                ..Default::default()
            },
        );
        if active_gpu_is_non32_vulkan() {
            assert_vulkan_requires_subgroup32(
                gpu_probe_res,
                "test_gpu_v2_layout_twin_and_cpu_fallback (i8_g128)",
            );
            let _ = std::fs::remove_file(&geru_path);
            let _ = std::fs::remove_file(&stream_geru_path);
            return;
        }
        let mut gpu_probe = gpu_probe_res.unwrap();
        let caps = (
            compute_cpu_streaming_ram_cap_mb(&cpu_probe, 2, 2),
            compute_gpu_streaming_vram_cap_mb(&mut gpu_probe, 2, 2),
        );
        drop(gpu_probe);
        caps
    };

    for &(streaming, label) in &[(false, "resident"), (true, "streaming")] {
        let active_path = if streaming {
            &stream_geru_path
        } else {
            &geru_path
        };
        let mut cpu = GeruEngine::open(
            active_path,
            EngineConfig {
                num_threads: 2,
                max_ram_mb: streaming.then_some(cpu_cap_mb),
                device: DevicePreference::Cpu,
                ..Default::default()
            },
        )
        .unwrap();
        let mut gpu = GeruEngine::open(
            active_path,
            EngineConfig {
                num_threads: 2,
                max_vram_mb: streaming.then_some(gpu_cap_mb),
                device: DevicePreference::Gpu,
                ..Default::default()
            },
        )
        .unwrap();
        if streaming {
            assert!(!cpu.cpu_residency_plan().unwrap().is_full_resident);
            assert!(!gpu.gpu_memory_stats().unwrap().is_resident);
        }

        let mut worst = 1.0f32;
        for prompt in ["Hello world", med_prompt, m32_prompt.as_str(), long_prompt.as_str()] {
            let (ce, _) = cpu.embed(prompt).unwrap();
            let (ge, _) = gpu.embed(prompt).unwrap();
            worst = worst.min(cosine_similarity_f32(&ce.fp32, &ge.fp32));
        }

        let batch = ["Hello world", med_prompt, long_prompt.as_str()];
        let (cb, _) = cpu.embed_batch(&batch).unwrap();
        let (gb, _) = gpu.embed_batch(&batch).unwrap();

        let pfx = gpu.build_prefix_cache("Hello world Vulkan GPU ").unwrap();
        let (cs, _) = cpu.embed("Hello world Vulkan GPU alpha beta").unwrap();
        let (gs, _) = gpu.embed_with_prefix_cache(&pfx, "alpha beta").unwrap();
        let cos_pfx = cosine_similarity_f32(&cs.fp32, &gs.fp32);
        let min_cos = if streaming { 0.9965 } else { 0.9980 };
        assert!(worst >= min_cos, "CUDA v2 {} worst single cos={}", label, worst);
        assert!(cos_pfx >= min_cos, "CUDA v2 {} prefix cache cos={}", label, cos_pfx);
        for (i, (c, g)) in cb.iter().zip(gb.iter()).enumerate() {
            let cos = cosine_similarity_f32(&c.fp32, &g.fp32);
            assert!(cos >= min_cos, "CUDA v2 {} batch[{}] cos={}", label, i, cos);
        }
    }

    let _ = std::fs::remove_file(&geru_path);
    let _ = std::fs::remove_file(&stream_geru_path);
}

#[test]
fn test_gpu_imma_kernels_isa_and_fallback() {
    let _tel_guard = TelemetryStateGuard::new();
    use geru_rt::gpu::memory::GpuBuffer;
    use geru_rt::gpu::pipelines::{GateUpSwigluGemmPc, QkvTetradGemmPc, RmsNormQuantPc, TetradGemmPc};
    use geru_rt::gpu::vk_sys::*;
    use geru_rt::quant::{f16_to_f32, f32_to_f16};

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

    let Ok(ctx) = VulkanContext::global() else {
        eprintln!("[SKIP] No Vulkan 1.3 GPU available");
        return;
    };
    assert_eq!(
        ctx.device_info.int8_imma_supported,
        ctx.device_info.has_coopmat && ctx.device_info.has_coopmat_i8_16x16x32
    );
    if !ctx.device_info.int8_imma_supported || ctx.device_info.subgroup_size != 32 {
        eprintln!(
            "[SKIP] SINT8 16x16x32 IMMA not supported (supported={}, sg={})",
            ctx.device_info.int8_imma_supported, ctx.device_info.subgroup_size
        );
        return;
    }

    let pipes = &ctx.pipelines;
    assert!(!pipes.gemm_i8_imma_m32.is_null());
    assert!(!pipes.gemm_i8_imma_m64.is_null());
    assert!(!pipes.gemm_qkv_i8_imma_m32.is_null());
    assert!(!pipes.gemm_qkv_i8_imma_m64.is_null());
    assert!(!pipes.gemm_gate_up_swiglu_i8_imma_m32.is_null());
    assert!(!pipes.gemm_gate_up_swiglu_i8_imma_m64.is_null());

    // 1. ISA audit: all 6 IMMA pipelines must have 0 register spills.
    if ctx.device_info.has_pipeline_executable_properties {
        let isa = ctx.inspect_pipeline_isa().expect("inspect_pipeline_isa");
        for name in [
            "gemm_i8_imma_m32",
            "gemm_i8_imma_m64",
            "gemm_qkv_i8_imma_m32",
            "gemm_qkv_i8_imma_m64",
            "gemm_gate_up_swiglu_i8_imma_m32",
            "gemm_gate_up_swiglu_i8_imma_m64",
        ] {
            let st = isa
                .iter()
                .find(|s| s.pipeline_name == name)
                .unwrap_or_else(|| panic!("missing ISA stats for {}", name));
            assert_eq!(
                st.local_spill_bytes, Some(0),
                "{} must compile with 0 register spills, got {:?}",
                name, st.local_spill_bytes
            );
        }
    }

    let alloc_host_buf = |bytes: &[u8]| -> GpuBuffer {
        let buf = unsafe {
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
        buf
    };
    let mut cmd_pool: VkCommandPool = std::ptr::null_mut();
    let mut cmd_buf: VkCommandBuffer = std::ptr::null_mut();
    let mut fence: VkFence = std::ptr::null_mut();
    unsafe {
        let cp_ci = VkCommandPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queueFamilyIndex: ctx.device_info.compute_qf,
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
    let run_dispatch = |pipe: VkPipeline, pc_ptr: *const std::ffi::c_void, pc_size: u32, gx: u32, gy: u32| unsafe {
        vk_check((ctx.fns.reset_command_buffer)(cmd_buf, 0), "reset_cb").unwrap();
        let bi = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: std::ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            pInheritanceInfo: std::ptr::null(),
        };
        vk_check((ctx.fns.begin_command_buffer)(cmd_buf, &bi), "begin_cb").unwrap();
        (ctx.fns.cmd_bind_pipeline)(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        (ctx.fns.cmd_push_constants)(cmd_buf, pipes.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size, pc_ptr);
        (ctx.fns.cmd_dispatch)(cmd_buf, gx, gy, 1);
        vk_check((ctx.fns.end_command_buffer)(cmd_buf), "end_cb").unwrap();
        vk_check((ctx.fns.reset_fences)(ctx.device, 1, &fence), "reset_fence").unwrap();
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
        vk_check(ctx.submit_compute_queue(1, &si, fence), "submit").unwrap();
        vk_check((ctx.fns.wait_for_fences)(ctx.device, 1, &fence, VK_TRUE, u64::MAX), "wait").unwrap();
    };

    let make_vec = |seed: usize, len: usize, amp: f32| -> Vec<f32> {
        (0..len)
            .map(|i| (((i.wrapping_mul(37).wrapping_add(seed * 73)) % 199) as f32 / 99.5 - 1.0) * amp)
            .collect()
    };
    let true_cos = |a: &[f32], b: &[f32]| -> f32 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xf, yf) = (f64::from(x), f64::from(y));
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        (dot / (na.sqrt() * nb.sqrt() + 1e-30)) as f32
    };
    let encode_i8_act = |vals: &[f32], m: usize, k: usize, group_size: usize| -> (Vec<u8>, Vec<f32>) {
        let n_groups = if group_size == 0 { 1 } else { k / group_size };
        let gs = if group_size == 0 { k } else { group_size };
        let data_aligned = (m * k + 255) & !255;
        let mut buf = vec![0u8; data_aligned + m * n_groups * 4];
        let mut deq = vec![0.0f32; m * k];
        for r in 0..m {
            for g in 0..n_groups {
                let c0 = g * gs;
                let mut amax = 0.0f32;
                for c in c0..(c0 + gs) {
                    amax = amax.max(vals[r * k + c].abs());
                }
                let d = amax / 127.0;
                let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                let s_off = data_aligned + (r * n_groups + g) * 4;
                buf[s_off..s_off + 4].copy_from_slice(&d.to_le_bytes());
                for c in c0..(c0 + gs) {
                    let q = (vals[r * k + c] * id).round().clamp(-127.0, 127.0) as i8;
                    buf[r * k + c] = q as u8;
                    deq[r * k + c] = (q as f32) * d;
                }
            }
        }
        (buf, deq)
    };
    let encode_v2_row = |k: usize, n: usize, seed: usize| -> (Vec<u8>, Vec<f32>) {
        let vals = make_vec(seed, n * k, 0.3);
        let mut bf16 = Vec::with_capacity(vals.len() * 2);
        for &v in &vals {
            bf16.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        let mut payload = vec![0u8; gpu_tc_i8_row_payload_len_checked(k, n).unwrap()];
        requant_16bit_tensor_to_gpu_tc_i8_row_into(&bf16, GgmlType::BF16, k, n, 2, &mut payload).unwrap();
        let stride = 64 + k * 16;
        let n_blocks = k / 32;
        let mut deq = vec![0.0f32; n * k];
        for nt in 0..(n / 16) {
            let tile = &payload[nt * stride..(nt + 1) * stride];
            for r in 0..16 {
                let s = f32::from_le_bytes([tile[r * 4], tile[r * 4 + 1], tile[r * 4 + 2], tile[r * 4 + 3]]);
                for b in 0..n_blocks {
                    let sl = &tile[64 + b * 512 + r * 32..64 + b * 512 + r * 32 + 32];
                    for kk in 0..32 {
                        deq[(nt * 16 + r) * k + b * 32 + kk] = (sl[kk] as i8 as f32) * s;
                    }
                }
            }
        }
        (payload, deq)
    };
    let encode_v2_g128 = |k: usize, n: usize, seed: usize| -> (Vec<u8>, Vec<f32>) {
        let vals = make_vec(seed, n * k, 0.3);
        let mut bf16 = Vec::with_capacity(vals.len() * 2);
        for &v in &vals {
            bf16.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        let mut payload = vec![0u8; gpu_tc_i8_group128_payload_len_checked(k, n).unwrap()];
        requant_16bit_tensor_to_gpu_tc_i8_group128_into(&bf16, GgmlType::BF16, k, n, 2, &mut payload).unwrap();
        let k_groups = k / 128;
        let mut deq = vec![0.0f32; n * k];
        for nt in 0..(n / 16) {
            for kg in 0..k_groups {
                let st = &payload[(nt * k_groups + kg) * 2080..(nt * k_groups + kg + 1) * 2080];
                for r in 0..16 {
                    let s = f16_to_f32(u16::from_le_bytes([st[r * 2], st[r * 2 + 1]]));
                    for sub in 0..4 {
                        let sl = &st[32 + sub * 512 + r * 32..32 + sub * 512 + r * 32 + 32];
                        for kk in 0..32 {
                            deq[(nt * 16 + r) * k + kg * 128 + sub * 32 + kk] = (sl[kk] as i8 as f32) * s;
                        }
                    }
                }
            }
        }
        (payload, deq)
    };
    let read_f32 = |buf: &GpuBuffer, n: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; n];
        unsafe {
            std::ptr::copy_nonoverlapping(buf.mapped_ptr as *const f32, out.as_mut_ptr(), n);
        }
        out
    };

    // 2. gemm_i8_imma (_m32/_m64 x GpuTcI8Row/GpuTcI8Group128 x per_row/g128/g32 x bias/res)
    for &(m, n, k, is_g128, act_gs, use_bias, use_res, is_m32) in &[
        (17usize, 32usize, 128usize, false, 0usize, true, true, true),
        (19, 32, 96, false, 32, true, false, true),
        (29, 128, 128, false, 32, true, true, true),
        (65, 128, 256, false, 128, false, true, false),
        (67, 128, 256, true, 128, true, true, false),
        (65, 128, 256, true, 0, false, false, false),
        (35, 128, 128, false, 128, false, true, false),
        (71, 128, 128, false, 32, true, true, false),
    ] {
        let x_raw = make_vec(100 + m, m * k, 1.5);
        let (x_bytes, x_deq) = encode_i8_act(&x_raw, m, k, act_gs);
        let (w_bytes, w_deq) = if is_g128 {
            encode_v2_g128(k, n, 200 + n)
        } else {
            encode_v2_row(k, n, 200 + n)
        };
        let bias = make_vec(300 + n, n, 0.2);
        let init_out = make_vec(400 + m, m * n, 0.25);
        let mut expected = vec![0.0f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = 0.0f32;
                for ki in 0..k {
                    acc += x_deq[mi * k + ki] * w_deq[ni * k + ki];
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
        let mut x_buf = alloc_host_buf(&x_bytes);
        let mut b_buf = alloc_host_buf(&bias.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let mut o_buf = alloc_host_buf(&init_out.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let act_bit = match act_gs {
            0 => 32u32,
            32 => 128u32,
            _ => 64u32,
        };
        let flags = (if is_g128 { 16u32 } else { 8u32 }) | (if use_res { 2 } else { 0 }) | act_bit;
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
            (pipes.gemm_i8_imma_m32, 32u32, 32u32)
        } else {
            (pipes.gemm_i8_imma_m64, 64u32, 128u32)
        };
        run_dispatch(pipe, (&pc as *const TetradGemmPc) as *const _, std::mem::size_of::<TetradGemmPc>() as u32, (n as u32).div_ceil(bn), (m as u32).div_ceil(bm));
        let got = read_f32(&o_buf, m * n);
        let cos = true_cos(&expected, &got);
        let max_err = expected.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(cos >= 0.99999 && max_err < 1e-2, "gemm_i8_imma m={} g128={} gs={} failed: cos={} err={}", m, is_g128, act_gs, cos, max_err);
        unsafe {
            w_buf.destroy(ctx.device, &ctx.fns);
            x_buf.destroy(ctx.device, &ctx.fns);
            b_buf.destroy(ctx.device, &ctx.fns);
            o_buf.destroy(ctx.device, &ctx.fns);
        }
    }

    // 3. gemm_qkv_i8_imma (full QKV _m32 + Nq==0 final-layer KV-only _m64 + Nk=64<BN _m64)
    for &(m, nq, nk, nv, k, act_gs, is_m32) in &[
        (19usize, 64usize, 32usize, 32usize, 128usize, 128usize, true),
        (65, 0, 128, 128, 128, 0, false),
        (35, 128, 64, 64, 128, 128, false),
    ] {
        let x_raw = make_vec(500 + m, m * k, 1.2);
        let (x_bytes, x_deq) = encode_i8_act(&x_raw, m, k, act_gs);
        let (wq_b, wq_d) = encode_v2_row(k, nq.max(16), 601);
        let (wk_b, wk_d) = encode_v2_row(k, nk, 602);
        let (wv_b, wv_d) = encode_v2_row(k, nv, 603);
        let bq = make_vec(701, nq.max(16), 0.1);
        let bk = make_vec(702, nk, 0.1);
        let bv = make_vec(703, nv, 0.1);
        let wq_buf = alloc_host_buf(&wq_b);
        let wk_buf = alloc_host_buf(&wk_b);
        let wv_buf = alloc_host_buf(&wv_b);
        let x_buf = alloc_host_buf(&x_bytes);
        let bq_buf = alloc_host_buf(&bq.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let bk_buf = alloc_host_buf(&bk.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let bv_buf = alloc_host_buf(&bv.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let oq_buf = alloc_host_buf(&vec![0u8; (m * nq.max(16) * 4).max(256)]);
        let ok_buf = alloc_host_buf(&vec![0u8; m * nk * 4]);
        let ov_buf = alloc_host_buf(&vec![0u8; m * nv * 4]);
        let act_bit = if act_gs == 0 { 1u32 } else if act_gs == 128 { 2u32 } else { 4u32 };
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
            flags: act_bit,
        };
        let (pipe, bm, bn) = if is_m32 {
            (pipes.gemm_qkv_i8_imma_m32, 32u32, 64u32)
        } else {
            (pipes.gemm_qkv_i8_imma_m64, 64u32, 128u32)
        };
        let total_tiles = (if nq > 0 { (nq as u32).div_ceil(bn) } else { 0 }) + (nk as u32).div_ceil(bn) + (nv as u32).div_ceil(bn);
        run_dispatch(pipe, (&pc as *const QkvTetradGemmPc) as *const _, std::mem::size_of::<QkvTetradGemmPc>() as u32, total_tiles, (m as u32).div_ceil(bm));
        let check_proj = |buf: &GpuBuffer, w_d: &[f32], b_v: &[f32], n_dim: usize, lbl: &str| {
            let mut exp = vec![0.0f32; m * n_dim];
            for mi in 0..m {
                for ni in 0..n_dim {
                    let mut acc = b_v[ni];
                    for ki in 0..k {
                        acc += x_deq[mi * k + ki] * w_d[ni * k + ki];
                    }
                    exp[mi * n_dim + ni] = acc;
                }
            }
            let got = read_f32(buf, m * n_dim);
            let cos = true_cos(&exp, &got);
            let max_err = exp.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(cos >= 0.99999 && max_err < 1e-2, "gemm_qkv_i8_imma {} m={} cos={} err={}", lbl, m, cos, max_err);
        };
        if nq > 0 {
            check_proj(&oq_buf, &wq_d, &bq, nq, "Q");
        }
        check_proj(&ok_buf, &wk_d, &bk, nk, "K");
        check_proj(&ov_buf, &wv_d, &bv, nv, "V");
        unsafe {
            for mut b in [wq_buf, wk_buf, wv_buf, x_buf, bq_buf, bk_buf, bv_buf, oq_buf, ok_buf, ov_buf] {
                b.destroy(ctx.device, &ctx.fns);
            }
        }
    }

    // 4. gemm_gate_up_swiglu_i8_imma + FfnGateUpTwin + fused i8 epilogue -> gemm_i8_imma W_down chain
    for &(m, n_ffn, k, d_out, is_m32, out_g32) in &[
        (21usize, 128usize, 128usize, 64usize, true, false),
        (65, 256, 256, 128, false, false),
        (35, 128, 128, 128, false, false),
        (90, 128, 128, 128, false, true),
    ] {
        let x_raw = make_vec(800 + m, m * k, 1.3);
        let in_gs = if out_g32 { 32usize } else { 128usize };
        let (x_bytes, x_deq) = encode_i8_act(&x_raw, m, k, in_gs);
        let vg = make_vec(901, n_ffn * k, 0.35);
        let vu = make_vec(902, n_ffn * k, 0.35);
        let bf_g: Vec<u8> = vg.iter().flat_map(|v| f32_to_bf16(*v).to_le_bytes()).collect();
        let bf_u: Vec<u8> = vu.iter().flat_map(|v| f32_to_bf16(*v).to_le_bytes()).collect();
        let mut twin = vec![0u8; gpu_tc_i8_group128_twin_payload_len_checked(k, n_ffn).unwrap()];
        requant_16bit_tensors_to_gpu_tc_i8_group128_twin_into(&bf_g, GgmlType::BF16, &bf_u, GgmlType::BF16, k, n_ffn, 2, &mut twin).unwrap();
        let mut deq_g = vec![0.0f32; n_ffn * k];
        let mut deq_u = vec![0.0f32; n_ffn * k];
        let kg_n = k / 128;
        for nt in 0..(n_ffn / 16) {
            for kg in 0..kg_n {
                let base = (nt * kg_n + kg) * 4160;
                for (part, dst) in [(0usize, &mut deq_g), (1usize, &mut deq_u)] {
                    let st = &twin[base + part * 2080..base + (part + 1) * 2080];
                    for r in 0..16 {
                        let s = f16_to_f32(u16::from_le_bytes([st[r * 2], st[r * 2 + 1]]));
                        for sub in 0..4 {
                            let sl = &st[32 + sub * 512 + r * 32..32 + sub * 512 + r * 32 + 32];
                            for kk in 0..32 {
                                dst[(nt * 16 + r) * k + kg * 128 + sub * 32 + kk] = (sl[kk] as i8 as f32) * s;
                            }
                        }
                    }
                }
            }
        }
        let (wd_bytes, wd_deq) = encode_v2_row(n_ffn, d_out, 903);
        let mut exp_act = vec![0.0f32; m * n_ffn];
        for mi in 0..m {
            for ni in 0..n_ffn {
                let (mut ag, mut au) = (0.0f32, 0.0f32);
                for ki in 0..k {
                    ag += x_deq[mi * k + ki] * deq_g[ni * k + ki];
                    au += x_deq[mi * k + ki] * deq_u[ni * k + ki];
                }
                let sig = 1.0 / (1.0 + (-ag).exp());
                exp_act[mi * n_ffn + ni] = ag * sig * au;
            }
        }
        let gs_out = if out_g32 { 32usize } else { 128usize };
        let (exp_act_i8_bytes, exp_act_deq) = encode_i8_act(&exp_act, m, n_ffn, gs_out);
        let _ = exp_act_i8_bytes;
        let mut exp_down = vec![0.0f32; m * d_out];
        let mut exp_down_q = vec![0.0f32; m * d_out];
        for mi in 0..m {
            for di in 0..d_out {
                let mut acc = 0.0f32;
                let mut acc_q = 0.0f32;
                for ki in 0..n_ffn {
                    acc += exp_act[mi * n_ffn + ki] * wd_deq[di * n_ffn + ki];
                    acc_q += exp_act_deq[mi * n_ffn + ki] * wd_deq[di * n_ffn + ki];
                }
                exp_down[mi * d_out + di] = acc;
                exp_down_q[mi * d_out + di] = acc_q;
            }
        }
        let i8_bytes = ((m * n_ffn + 255) & !255) + m * (n_ffn / gs_out) * 4;
        let tw_buf = alloc_host_buf(&twin);
        let x_buf = alloc_host_buf(&x_bytes);
        let f32_buf = alloc_host_buf(&vec![0u8; m * n_ffn * 4]);
        let i8_buf = alloc_host_buf(&vec![0u8; i8_bytes]);
        let wd_buf = alloc_host_buf(&wd_bytes);
        let down_buf = alloc_host_buf(&vec![0u8; m * d_out * 4]);
        let gu_pc = GateUpSwigluGemmPc {
            wg_ptr: tw_buf.device_address,
            wu_ptr: tw_buf.device_address,
            x_q8_ptr: x_buf.device_address,
            out_f32_ptr: f32_buf.device_address,
            out_q8_ptr: i8_buf.device_address,
            m: m as u32,
            n: n_ffn as u32,
            k: k as u32,
            flags: 4u32 | 64u32 | 128u32 | (if out_g32 { 1024u32 | 2048u32 } else { 8u32 | 512u32 }),
        };
        let (gu_pipe, down_pipe, bm, bn, dn_bm, dn_bn) = if is_m32 {
            (pipes.gemm_gate_up_swiglu_i8_imma_m32, pipes.gemm_i8_imma_m32, 32u32, 128u32, 32u32, 32u32)
        } else {
            (pipes.gemm_gate_up_swiglu_i8_imma_m64, pipes.gemm_i8_imma_m64, 64u32, 128u32, 64u32, 128u32)
        };
        run_dispatch(gu_pipe, (&gu_pc as *const GateUpSwigluGemmPc) as *const _, std::mem::size_of::<GateUpSwigluGemmPc>() as u32, (n_ffn as u32).div_ceil(bn), (m as u32).div_ceil(bm));
        if !out_g32 {
            let got_act = read_f32(&f32_buf, m * n_ffn);
            let rep_act = common::parity::compute_parity_report(&got_act, &exp_act);
            let cos_act = true_cos(&exp_act, &got_act);
            assert!(
                rep_act.all_finite && rep_act.rel_l2 <= 1e-4 && rep_act.max_abs <= 4e-3 && cos_act >= 0.99995,
                "gate_up_swiglu_i8_imma act m={} cos={} rel_l2={} max_abs={}",
                m, cos_act, rep_act.rel_l2, rep_act.max_abs
            );
        } else {
            let ng_out = n_ffn / gs_out;
            let sc_off = (m * n_ffn + 255) & !255;
            let mut raw = vec![0u8; i8_bytes];
            unsafe { std::ptr::copy_nonoverlapping(i8_buf.mapped_ptr, raw.as_mut_ptr(), i8_bytes); }
            let mut deq_act = vec![0.0f32; m * n_ffn];
            for r in 0..m {
                for g in 0..ng_out {
                    let s = f32::from_le_bytes([
                        raw[sc_off + (r * ng_out + g) * 4],
                        raw[sc_off + (r * ng_out + g) * 4 + 1],
                        raw[sc_off + (r * ng_out + g) * 4 + 2],
                        raw[sc_off + (r * ng_out + g) * 4 + 3],
                    ]);
                    for c in (g * gs_out)..((g + 1) * gs_out) {
                        deq_act[r * n_ffn + c] = (raw[r * n_ffn + c] as i8 as f32) * s;
                    }
                }
            }
            let cos_i8 = true_cos(&exp_act_deq, &deq_act);
            let max_i8_err = exp_act_deq.iter().zip(&deq_act).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(cos_i8 >= 0.99998 && max_i8_err < 0.05, "gate_up out_g32 deq_i8 cos={} err={}", cos_i8, max_i8_err);
        }

        let dn_pc = TetradGemmPc {
            w_ptr: wd_buf.device_address,
            x_q8_ptr: i8_buf.device_address,
            bias_ptr: 0,
            out_ptr: down_buf.device_address,
            m: m as u32,
            n: d_out as u32,
            k: n_ffn as u32,
            flags: 8u32 | (if out_g32 { 128u32 } else { 64u32 }),
        };
        run_dispatch(down_pipe, (&dn_pc as *const TetradGemmPc) as *const _, std::mem::size_of::<TetradGemmPc>() as u32, (d_out as u32).div_ceil(dn_bn), (m as u32).div_ceil(dn_bm));
        let got_down = read_f32(&down_buf, m * d_out);
        let rep_dn = common::parity::compute_parity_report(&got_down, &exp_down);
        let rep_dn_q = common::parity::compute_parity_report(&got_down, &exp_down_q);
        let cos_dn = true_cos(&exp_down, &got_down);
        let cos_dn_q = true_cos(&exp_down_q, &got_down);
        assert!(
            rep_dn.all_finite
                && rep_dn_q.rel_l2 <= 2e-3
                && rep_dn.rel_l2 <= 0.08
                && rep_dn_q.max_abs <= 6.0
                && rep_dn.max_abs <= 40.0
                && cos_dn_q >= 0.99995
                && cos_dn >= 0.9995,
            "fused SwiGLU->i8->W_down m={} cos_f32={} cos_q={} rel_l2_f32={} rel_l2_q={} max_abs_f32={} max_abs_q={}",
            m, cos_dn, cos_dn_q, rep_dn.rel_l2, rep_dn_q.rel_l2, rep_dn.max_abs, rep_dn_q.max_abs
        );
        unsafe {
            for mut b in [tw_buf, x_buf, f32_buf, i8_buf, wd_buf, down_buf] {
                b.destroy(ctx.device, &ctx.fns);
            }
        }
    }

    // 5. rmsnorm_quant_q8_1 do_i8_sym + quant_only(f16->i8) round-trip
    {
        let (m, k) = (4usize, 256usize);
        let x_vals = make_vec(950, m * k, 2.0);
        let mut x_f16 = alloc_host_buf(&x_vals.iter().flat_map(|v| f32_to_f16(*v).to_le_bytes()).collect::<Vec<_>>());
        let i8_bytes = ((m * k + 255) & !255) + m * (k / 128) * 4;
        let mut out_i8 = alloc_host_buf(&vec![0u8; i8_bytes]);
        let r_pc = RmsNormQuantPc {
            x_ptr: x_f16.device_address,
            res_ptr: 0,
            gamma_ptr: 0,
            out_f32_ptr: 0,
            out_q8_ptr: 0,
            out_f16_ptr: out_i8.device_address,
            m: m as u32,
            k: k as u32,
            eps: 1e-6,
            flags: 16u32 | 256u32 | 1024u32,
        };
        run_dispatch(pipes.rmsnorm_quant_q8_1, (&r_pc as *const RmsNormQuantPc) as *const _, std::mem::size_of::<RmsNormQuantPc>() as u32, m as u32, 1);
        let mut raw = vec![0u8; i8_bytes];
        unsafe { std::ptr::copy_nonoverlapping(out_i8.mapped_ptr, raw.as_mut_ptr(), i8_bytes); }
        let sc_off = (m * k + 255) & !255;
        let mut deq = vec![0.0f32; m * k];
        for r in 0..m {
            for g in 0..2 {
                let s = f32::from_le_bytes([
                    raw[sc_off + (r * 2 + g) * 4],
                    raw[sc_off + (r * 2 + g) * 4 + 1],
                    raw[sc_off + (r * 2 + g) * 4 + 2],
                    raw[sc_off + (r * 2 + g) * 4 + 3],
                ]);
                for c in (g * 128)..((g + 1) * 128) {
                    deq[r * k + c] = (raw[r * k + c] as i8 as f32) * s;
                }
            }
        }
        assert!(true_cos(&x_vals, &deq) >= 0.9999);
        unsafe {
            x_f16.destroy(ctx.device, &ctx.fns);
            out_i8.destroy(ctx.device, &ctx.fns);
        }
    }

    unsafe {
        (ctx.fns.destroy_fence)(ctx.device, fence, std::ptr::null());
        (ctx.fns.destroy_command_pool)(ctx.device, cmd_pool, std::ptr::null());
    }

    // 6. End-to-end synthetic v2 model: IMMA=1 vs IMMA=0 fallback vs CPU + shader clock telemetry
    let geru_path = temp_test_path("imma_gemm_test");
    build_synthetic_geru_v2_container(&geru_path, 2);
    let prompt_m16 = "Hello world Vulkan GPU streaming alpha beta ".repeat(3);

    let mut cpu = GeruEngine::open(&geru_path, EngineConfig { num_threads: 2, device: DevicePreference::Cpu, ..Default::default() }).unwrap();
    let toks = cpu.tokenizer.encode(&prompt_m16, true);
    let (ce, _, _) = cpu.embed_tokens_with_profile(&toks, false).unwrap();

    let (ge_off, det_off) = {
        let _g = EnvVarGuard::set("GERU_GPU_IMMA", "0");
        let mut gpu = GeruEngine::open(&geru_path, EngineConfig { num_threads: 2, device: DevicePreference::Gpu, ..Default::default() }).unwrap();
        gpu.reset_deep_profiler();
        let (e, _, _) = gpu.embed_tokens_with_profile(&toks, false).unwrap();
        let det = gpu.gpu_detailed_profile().cloned();
        (e, det)
    };
    let (ge_on, det_on) = {
        let _gb = EnvVarGuard::set("GERU_GPU_BACKEND", "vulkan");
        let _g1 = EnvVarGuard::set("GERU_GPU_IMMA", "1");
        let mut gpu = GeruEngine::open(&geru_path, EngineConfig { num_threads: 2, device: DevicePreference::Gpu, ..Default::default() }).unwrap();
        assert_eq!(gpu.active_backend(), "Vulkan");
        gpu.set_gpu_shader_clock(true);
        gpu.reset_deep_profiler();
        let (e, _, _) = gpu.embed_tokens_with_profile(&toks, false).unwrap();
        gpu.set_gpu_shader_clock(false);
        let det = gpu.gpu_detailed_profile().cloned();
        (e, det)
    };

    let cos_on_cpu = cosine_similarity_f32(&ce.fp32, &ge_on.fp32);
    let cos_on_off = cosine_similarity_f32(&ge_off.fp32, &ge_on.fp32);
    assert!(cos_on_cpu >= 0.9985, "IMMA vs CPU cos={}", cos_on_cpu);
    assert!(cos_on_off >= 0.9990, "IMMA=1 vs IMMA=0 cos={}", cos_on_off);

    let off_tel = det_off.expect("IMMA=0 profile").dispatch_telemetry;
    assert!(!off_tel.per_pipeline.iter().any(|p| p.pipeline_name.contains("_imma_")));

    let on_det = det_on.expect("IMMA=1 profile");
    assert_eq!(on_det.dispatch_telemetry.dead_or_padded_workgroups, 0);
    assert!(on_det.dispatch_telemetry.per_pipeline.iter().any(|p| p.pipeline_name.starts_with("gemm_i8_imma")));
    assert!(on_det.dispatch_telemetry.per_pipeline.iter().any(|p| p.pipeline_name.starts_with("gemm_qkv_i8_imma")));
    assert!(on_det.dispatch_telemetry.per_pipeline.iter().any(|p| p.pipeline_name.starts_with("gemm_gate_up_swiglu_i8_imma")));
    let clk = on_det.shader_clock_breakdown.expect("IMMA shader clock breakdown");
    assert_eq!(clk.per_kernel.len(), 4);
    assert_eq!(clk.per_kernel[0].kernel_family, "gemm_i8_imma");
    assert_eq!(clk.per_kernel[1].kernel_family, "gemm_qkv_i8_imma");
    assert_eq!(clk.per_kernel[2].kernel_family, "gemm_gate_up_swiglu_i8_imma");
    assert!(clk.per_kernel.iter().all(|k| k.total_cycles > 0));

    let _ = std::fs::remove_file(&geru_path);
}

#[test]
fn test_cuda_full_ptx_all_kernels_jit_and_math() {
    use geru_rt::gpu::cuda_sys::{
        CudaApi, CUDA_SUCCESS, CU_CTX_SCHED_AUTO, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
        CU_FUNC_ATTRIBUTE_NUM_REGS, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
    };
    use geru_rt::gpu::ptx_kernels::{
        generate_full_ptx, GEMM_GATE_UP_SWIGLU_TC_M64_CFG, GEMM_I8_TC_M64_CFG,
        GEMM_QKV_I8_TC_M64_CFG,
    };
    use std::ffi::c_void;
    use std::ptr;

    let api = match CudaApi::load() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("Skipping CUDA full PTX kernel test (no nvcuda): {}", e);
            return;
        }
    };
    assert_eq!(unsafe { (api.cu_init)(0) }, CUDA_SUCCESS);
    let mut dev_count = 0i32;
    api.check(unsafe { (api.cu_device_get_count)(&mut dev_count) }, "cuDeviceGetCount")
        .unwrap();
    if dev_count <= 0 {
        return;
    }
    let mut dev = 0i32;
    api.check(unsafe { (api.cu_device_get)(&mut dev, 0) }, "cuDeviceGet")
        .unwrap();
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
    let (module, info_log, err_log) = match api.load_ptx_module(&ptx) {
        Ok(res) => res,
        Err(e) => {
            let text = String::from_utf8_lossy(&ptx);
            let lines: Vec<&str> = text.lines().collect();
            let err_preview: String = e.lines().take(30).collect::<Vec<_>>().join("\n");
            panic!(
                "Full PTX JIT failed ({} lines):\n{}\ninfo={:?}",
                lines.len(),
                err_preview,
                info_log_fallback(&ptx)
            );
        }
    };
    fn info_log_fallback(ptx: &[u8]) -> usize {
        ptx.len()
    }
    g.module = module;
    assert!(err_log.is_empty(), "Expected 0 JIT error log, got: {}", err_log);
    eprintln!("Full PTX JIT OK (info_log={:?}):", info_log);

    let all_names = [
        "rmsnorm_quant_i8",
        "gemm_i8_tc_m32",
        "gemm_i8_tc_m32n64",
        "gemm_i8_tc_m64",
        "gemm_qkv_i8_tc_m32",
        "gemm_qkv_i8_tc_m32n64",
        "gemm_qkv_i8_tc_m64",
        "gemm_gate_up_swiglu_i8_tc_m16",
        "gemm_gate_up_swiglu_i8_tc_m64",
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
    for &name in &all_names {
        let cname = std::ffi::CString::new(name).unwrap();
        let mut func: geru_rt::gpu::cuda_sys::CUfunction = ptr::null_mut();
        api.check(
            unsafe { (api.cu_module_get_function)(&mut func, module, cname.as_ptr()) },
            name,
        )
        .unwrap();
        let regs = api.func_attribute(func, CU_FUNC_ATTRIBUTE_NUM_REGS).unwrap();
        let spill = api.func_attribute(func, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES).unwrap();
        let smem = api.func_attribute(func, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES).unwrap();
        eprintln!(
            "  kernel {:32}: NUM_REGS={:3}, LOCAL_SIZE_BYTES={}, SHARED_SIZE_BYTES={}",
            name, regs, spill, smem
        );
        assert_eq!(spill, 0, "Kernel {} spilled {} bytes", name, spill);
        fns.insert(name, func);
    }

    let alloc_up = |g: &mut G, bytes: &[u8]| -> u64 {
        let mut d = 0u64;
        api.check(unsafe { (api.cu_mem_alloc)(&mut d, bytes.len().max(256)) }, "alloc").unwrap();
        g.allocs.push(d);
        api.check(unsafe { (api.cu_memcpy_htod_async)(d, bytes.as_ptr() as *const c_void, bytes.len(), ptr::null_mut()) }, "h2d").unwrap();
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
        let mut out = vec![0u8; len];
        api.check(unsafe { (api.cu_memcpy_dtoh_async)(out.as_mut_ptr() as *mut c_void, d, len, ptr::null_mut()) }, "d2h").unwrap();
        api.check(unsafe { (api.cu_stream_synchronize)(ptr::null_mut()) }, "sync").unwrap();
        out
    };
    let dl_f32 = |d: u64, count: usize| -> Vec<f32> {
        let b = dl_bytes(d, count * 4);
        b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    };

    // 1. Validate rmsnorm_quant_i8 (BF16 -> write_x_f32 + i8_g128 sym + f32 out)
    let m_rn = 5usize;
    let k_rn = 256usize;
    let x_f32: Vec<f32> = (0..m_rn * k_rn).map(|i| (((i * 37) % 97) as f32 - 48.0) * 0.03).collect();
    let x_bf16_u16: Vec<u16> = x_f32.iter().map(|&v| f32_to_bf16(v)).collect();
    let x_f32_from_bf16: Vec<f32> = x_bf16_u16.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
    let gamma: Vec<f32> = (0..k_rn).map(|i| 0.8 + (i % 13) as f32 * 0.03).collect();
    let d_x = alloc_up(&mut g, &x_bf16_u16.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<_>>());
    let d_res = alloc_zero(&mut g, m_rn * k_rn * 4);
    let d_gam = alloc_up(&mut g, &gamma.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>());
    let d_of32 = alloc_zero(&mut g, m_rn * k_rn * 4);
    let q_bytes = (m_rn * k_rn).div_ceil(256) * 256;
    let d_oi8 = alloc_zero(&mut g, q_bytes + m_rn * (k_rn / 128) * 4);
    {
        let mut p0 = d_x;
        let mut p1 = d_res;
        let mut p2 = d_gam;
        let mut p3 = d_of32;
        let mut p4 = d_oi8;
        let mut p5 = m_rn as u32;
        let mut p6 = k_rn as u32;
        let mut p7 = 1e-6f32;
        // write_f32(4) | x_is_bf16(64) | write_x_f32_to_res(128) | write_i8_sym(256)
        let mut p8 = 4u32 | 64u32 | 128u32 | 256u32;
        let mut p9 = 0u64;
        let mut prm: [*mut c_void; 10] = [
            &mut p0 as *mut _ as *mut c_void, &mut p1 as *mut _ as *mut c_void, &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void, &mut p4 as *mut _ as *mut c_void, &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void, &mut p7 as *mut _ as *mut c_void, &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
        ];
        api.check(unsafe { (api.cu_launch_kernel)(fns["rmsnorm_quant_i8"], m_rn as u32, 1, 1, 256, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "rn").unwrap();
    }
    let got_res = dl_f32(d_res, m_rn * k_rn);
    let got_of32 = dl_f32(d_of32, m_rn * k_rn);
    let got_oi8 = dl_bytes(d_oi8, q_bytes + m_rn * 2 * 4);
    for r in 0..m_rn {
        let sl = &x_f32_from_bf16[r * k_rn..(r + 1) * k_rn];
        let sq: f32 = sl.iter().map(|v| v * v).sum::<f32>() / (k_rn as f32);
        let inv = 1.0 / (sq + 1e-6).sqrt();
        for c in 0..k_rn {
            let exp_v = sl[c] * inv * gamma[c];
            assert!((got_res[r * k_rn + c] - sl[c]).abs() < 1e-6);
            assert!((got_of32[r * k_rn + c] - exp_v).abs() < 1e-5, "rn f32 diff");
            let sc_off = q_bytes + (r * 2 + c / 128) * 4;
            let sc = f32::from_le_bytes(got_oi8[sc_off..sc_off + 4].try_into().unwrap());
            let deq = (got_oi8[r * k_rn + c] as i8 as f32) * sc;
            assert!((deq - exp_v).abs() < 0.025, "rn i8 deq={} exp={}", deq, exp_v);
        }
    }
    eprintln!("  rmsnorm_quant_i8 BF16 -> res_f32 + i8_g128: OK");

    // 2. Validate qknorm_rope_hm_pack + flash_attn_gqa (GQA=4, d=128, write_i8_g128, Causal)
    let m_fa = 19usize;
    let hq = 4usize;
    let hkv = 1usize;
    let hd = 128usize;
    let half_d = hd / 2;
    let max_seq = 32usize;
    let q_init: Vec<f32> = (0..m_fa * hq * hd).map(|i| (((i * 19) % 53) as f32 - 26.0) * 0.04).collect();
    let k_init: Vec<f32> = (0..m_fa * hkv * hd).map(|i| (((i * 23) % 47) as f32 - 23.0) * 0.04).collect();
    let v_init: Vec<f32> = (0..m_fa * hkv * hd).map(|i| (((i * 29) % 61) as f32 - 30.0) * 0.04).collect();
    let q_norm: Vec<f32> = (0..hd).map(|i| 0.9 + (i % 7) as f32 * 0.02).collect();
    let k_norm: Vec<f32> = (0..hd).map(|i| 1.1 - (i % 5) as f32 * 0.02).collect();
    let mut cos_t = vec![0f32; max_seq * half_d];
    let mut sin_t = vec![0f32; max_seq * half_d];
    for pos in 0..max_seq {
        for i in 0..half_d {
            let ang = (pos as f32) * 10000.0f32.powf(-((2 * i) as f32) / (hd as f32));
            cos_t[pos * half_d + i] = ang.cos();
            sin_t[pos * half_d + i] = ang.sin();
        }
    }
    let d_q = alloc_up(&mut g, &q_init.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>());
    let d_ktm = alloc_up(&mut g, &k_init.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>());
    let d_vtm = alloc_up(&mut g, &v_init.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>());
    let d_khm = alloc_zero(&mut g, hkv * max_seq * hd * 2);
    let d_vhm = alloc_zero(&mut g, hkv * max_seq * hd * 2);
    let d_qn = alloc_up(&mut g, &q_norm.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>());
    let d_kn = alloc_up(&mut g, &k_norm.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>());
    let d_cos = alloc_up(&mut g, &cos_t.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>());
    let d_sin = alloc_up(&mut g, &sin_t.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>());
    {
        let mut p = (d_q, d_ktm, d_vtm, d_khm, d_vhm, d_qn, d_kn, d_cos, d_sin, 0u64, m_fa as u32, hq as u32, hkv as u32, hd as u32, max_seq as u32, 0u32, 0u32, 1e-6f32, 1u32 | 4u32, 0u32, 0u64);
        let mut prm: [*mut c_void; 21] = [
            &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
            &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void, &mut p.8 as *mut _ as *mut c_void,
            &mut p.9 as *mut _ as *mut c_void, &mut p.10 as *mut _ as *mut c_void, &mut p.11 as *mut _ as *mut c_void,
            &mut p.12 as *mut _ as *mut c_void, &mut p.13 as *mut _ as *mut c_void, &mut p.14 as *mut _ as *mut c_void,
            &mut p.15 as *mut _ as *mut c_void, &mut p.16 as *mut _ as *mut c_void, &mut p.17 as *mut _ as *mut c_void,
            &mut p.18 as *mut _ as *mut c_void, &mut p.19 as *mut _ as *mut c_void, &mut p.20 as *mut _ as *mut c_void,
        ];
        let qk_threads = geru_rt::gpu::ptx_kernels::CUDA_QKNORM_ROPE_THREADS;
        let qk_gx = ((hq + hkv) as u32).div_ceil((qk_threads / 32).max(1));
        api.check(unsafe { (api.cu_launch_kernel)(fns["qknorm_rope_hm_pack"], qk_gx, m_fa as u32, 1, qk_threads, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "qknorm").unwrap();
    }
    let fa_i8_bytes = (m_fa * hq * hd).div_ceil(256) * 256;
    let d_fa_f32 = alloc_zero(&mut g, m_fa * hq * hd * 4);
    let d_fa_i8 = alloc_zero(&mut g, fa_i8_bytes + m_fa * hq * 4);
    for (flags, out_ptr) in [(1u32 | 8u32 | 32u32, d_fa_f32), (8u32 | 32u32 | 64u32, d_fa_i8)] {
        let mut p = (d_q, d_khm, d_vhm, out_ptr, 0u64, 0u64, 0u64, 0u64, m_fa as u32, m_fa as u32, max_seq as u32, hq as u32, hkv as u32, hd as u32, 0u32, 0u32, 1.0 / (hd as f32).sqrt(), flags);
        let mut prm: [*mut c_void; 18] = [
            &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
            &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void, &mut p.8 as *mut _ as *mut c_void,
            &mut p.9 as *mut _ as *mut c_void, &mut p.10 as *mut _ as *mut c_void, &mut p.11 as *mut _ as *mut c_void,
            &mut p.12 as *mut _ as *mut c_void, &mut p.13 as *mut _ as *mut c_void, &mut p.14 as *mut _ as *mut c_void,
            &mut p.15 as *mut _ as *mut c_void, &mut p.16 as *mut _ as *mut c_void, &mut p.17 as *mut _ as *mut c_void,
        ];
        api.check(unsafe { (api.cu_launch_kernel)(fns["flash_attn_gqa"], hkv as u32, m_fa as u32, 1, 128, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "fa").unwrap();
    }
    let got_fa_f32 = dl_f32(d_fa_f32, m_fa * hq * hd);
    let got_fa_i8 = dl_bytes(d_fa_i8, fa_i8_bytes + m_fa * hq * 4);
    // Verify F32 matches dequantized i8_g128 and matches CPU attention over rotated Q/K/V
    let q_rot = dl_f32(d_q, m_fa * hq * hd);
    let mut max_fa_err = 0f32;
    for t in 0..m_fa {
        for hh in 0..hq {
            let mut k_rot_all = vec![0f32; (t + 1) * hd];
            for kt in 0..=t {
                let sl = &k_init[kt * hd..(kt + 1) * hd];
                let inv = 1.0 / (sl.iter().map(|v| v * v).sum::<f32>() / (hd as f32) + 1e-6).sqrt();
                for i in 0..half_d {
                    let x0 = sl[i] * inv * k_norm[i];
                    let x1 = sl[i + half_d] * inv * k_norm[i + half_d];
                    let c = cos_t[kt * half_d + i];
                    let s = sin_t[kt * half_d + i];
                    k_rot_all[kt * hd + i] = x0 * c - x1 * s;
                    k_rot_all[kt * hd + i + half_d] = x0 * s + x1 * c;
                }
            }
            let mut scs = vec![0f32; t + 1];
            let mut mx = f32::NEG_INFINITY;
            for kt in 0..=t {
                let mut dot = 0f32;
                for d in 0..hd {
                    dot += q_rot[(t * hq + hh) * hd + d] * k_rot_all[kt * hd + d];
                }
                scs[kt] = dot / (hd as f32).sqrt();
                mx = mx.max(scs[kt]);
            }
            let exps: Vec<f32> = scs.iter().map(|&v| (v - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let sc_off = fa_i8_bytes + (t * hq + hh) * 4;
            let sc_q = f32::from_le_bytes(got_fa_i8[sc_off..sc_off + 4].try_into().unwrap());
            for d in 0..hd {
                let mut ref_o = 0f32;
                for kt in 0..=t {
                    ref_o += (exps[kt] / sum) * v_init[kt * hd + d];
                }
                let got_o = got_fa_f32[(t * hq + hh) * hd + d];
                max_fa_err = max_fa_err.max((got_o - ref_o).abs());
                let deq_i8 = (got_fa_i8[(t * hq + hh) * hd + d] as i8 as f32) * sc_q;
                assert!((deq_i8 - got_o).abs() < 0.02, "fa i8 deq mismatch");
            }
        }
    }
    eprintln!("  qknorm_rope_hm_pack + flash_attn_gqa (GQA=4, d=128, write_i8_g128): max_err={:.6e}", max_fa_err);
    assert!(max_fa_err < 1.5e-3, "flash_attn_gqa max_err={}", max_fa_err);

    // 3. Validate pool_norm_l2 (Mean pooling + RMSNorm + MRL + L2)
    let seq_p = 7usize;
    let dm_p = 320usize;
    let dmrl_p = 128usize;
    let xp: Vec<f32> = (0..seq_p * dm_p).map(|i| (((i * 13) % 41) as f32 - 20.0) * 0.05).collect();
    let gp: Vec<f32> = (0..dm_p).map(|i| 1.0 + (i % 9) as f32 * 0.04).collect();
    let d_xp = alloc_up(&mut g, &xp.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>());
    let d_gp = alloc_up(&mut g, &gp.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>());
    let d_op = alloc_zero(&mut g, dmrl_p * 4);
    {
        let mut p = (d_xp, d_gp, d_op, 0u64, 1u32, seq_p as u32, dm_p as u32, dmrl_p as u32, 2u32, 1e-6f32, 3u32);
        let mut prm: [*mut c_void; 11] = [
            &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
            &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void, &mut p.8 as *mut _ as *mut c_void,
            &mut p.9 as *mut _ as *mut c_void, &mut p.10 as *mut _ as *mut c_void,
        ];
        api.check(unsafe { (api.cu_launch_kernel)(fns["pool_norm_l2"], 1, 1, 1, 256, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "pool").unwrap();
    }
    let got_pool = dl_f32(d_op, dmrl_p);
    let mut mean_cpu = vec![0f32; dm_p];
    for t in 0..seq_p {
        for d in 0..dm_p {
            mean_cpu[d] += xp[t * dm_p + d] / (seq_p as f32);
        }
    }
    let inv_rms_p = 1.0 / (mean_cpu.iter().map(|v| v * v).sum::<f32>() / (dm_p as f32) + 1e-6).sqrt();
    let mut ref_p: Vec<f32> = (0..dmrl_p).map(|d| mean_cpu[d] * inv_rms_p * gp[d]).collect();
    let inv_l2_p = 1.0 / (ref_p.iter().map(|v| v * v).sum::<f32>() + 1e-12).sqrt();
    for v in &mut ref_p {
        *v *= inv_l2_p;
    }
    let max_pool_err = got_pool.iter().zip(ref_p.iter()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("  pool_norm_l2 Mean+RMSNorm+MRL+L2: max_err={:.6e}", max_pool_err);
    assert!(max_pool_err < 1e-5);

    // 4. Validate DP4A M=3 GEMV + gemm_qkv_i8_tc_m64 (including Nq=0)
    let _ = GEMM_QKV_I8_TC_M64_CFG;
    let m_dp = 3usize;
    let k_dp = 256usize;
    let n_dp = 128usize;
    let w_dp: Vec<f32> = (0..n_dp * k_dp).map(|i| (((i * 17) % 83) as f32 - 41.0) * 0.01).collect();
    let x_dp: Vec<f32> = (0..m_dp * k_dp).map(|i| (((i * 31) % 67) as f32 - 33.0) * 0.02).collect();
    let mut w_raw = vec![0u8; (n_dp / 16) * (64 + (k_dp / 32) * 512)];
    let mut w_q = vec![0i8; n_dp * k_dp];
    let mut w_sc = vec![0f32; n_dp];
    for r in 0..n_dp {
        let amax = w_dp[r * k_dp..(r + 1) * k_dp].iter().fold(0f32, |a, &b| a.max(b.abs()));
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        w_sc[r] = d;
        for c in 0..k_dp {
            w_q[r * k_dp + c] = (w_dp[r * k_dp + c] * id).round().clamp(-127.0, 127.0) as i8;
        }
    }
    let tile_st = 64 + (k_dp / 32) * 512;
    for nt in 0..(n_dp / 16) {
        let base = nt * tile_st;
        for r16 in 0..16 {
            w_raw[base + r16 * 4..base + r16 * 4 + 4].copy_from_slice(&w_sc[nt * 16 + r16].to_le_bytes());
        }
        for b in 0..(k_dp / 32) {
            for r16 in 0..16 {
                for kk in 0..32 {
                    w_raw[base + 64 + b * 512 + r16 * 32 + kk] = w_q[(nt * 16 + r16) * k_dp + b * 32 + kk] as u8;
                }
            }
        }
    }
    let q_x_bytes = (m_dp * k_dp).div_ceil(256) * 256;
    let mut x_raw = vec![0u8; q_x_bytes + m_dp * (k_dp / 32) * 4];
    let mut x_q = vec![0i8; m_dp * k_dp];
    let mut x_sc = vec![0f32; m_dp * (k_dp / 32)];
    for r in 0..m_dp {
        for b in 0..(k_dp / 32) {
            let sl = &x_dp[r * k_dp + b * 32..r * k_dp + (b + 1) * 32];
            let d = sl.iter().fold(0f32, |a, &v| a.max(v.abs())) / 127.0;
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            x_sc[r * (k_dp / 32) + b] = d;
            let so = q_x_bytes + (r * (k_dp / 32) + b) * 4;
            x_raw[so..so + 4].copy_from_slice(&d.to_le_bytes());
            for kk in 0..32 {
                let qv = (sl[kk] * id).round().clamp(-127.0, 127.0) as i8;
                x_q[r * k_dp + b * 32 + kk] = qv;
                x_raw[r * k_dp + b * 32 + kk] = qv as u8;
            }
        }
    }
    let d_wdp = alloc_up(&mut g, &w_raw);
    let d_xdp = alloc_up(&mut g, &x_raw);
    let d_odp = alloc_zero(&mut g, m_dp * n_dp * 4);
    {
        let mut p = (d_wdp, d_xdp, 0u64, d_odp, m_dp as u32, n_dp as u32, k_dp as u32, 128u32);
        let mut prm: [*mut c_void; 8] = [
            &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
            &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
        ];
        api.check(unsafe { (api.cu_launch_kernel)(fns["gemv_i8_dp4a"], (n_dp / 16) as u32, 1, 1, 128, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "gemv").unwrap();
    }
    let got_dp = dl_f32(d_odp, m_dp * n_dp);
    let mut max_dp_err = 0f32;
    for r in 0..m_dp {
        for c in 0..n_dp {
            let mut acc = 0f32;
            for b in 0..(k_dp / 32) {
                let mut idot = 0i32;
                for kk in 0..32 {
                    idot += (x_q[r * k_dp + b * 32 + kk] as i32) * (w_q[c * k_dp + b * 32 + kk] as i32);
                }
                acc += (idot as f32) * x_sc[r * (k_dp / 32) + b] * w_sc[c];
            }
            max_dp_err = max_dp_err.max((got_dp[r * n_dp + c] - acc).abs());
        }
    }
    eprintln!("  gemv_i8_dp4a (M=3, act_g32): max_err={:.6e}", max_dp_err);
    assert!(max_dp_err < 1e-4, "gemv_i8_dp4a max_err={}", max_dp_err);

    // 5. Probe K=128, M=71 regression cases (act_g32, out_g32, m64 QKV/dense, SwiGLU m64, FA GQA=2 d=32 f16)
    let m_g32 = 71usize;
    let k_g32 = 128usize;
    let x_g32_f32: Vec<f32> = (0..m_g32 * k_g32).map(|i| (((i * 29 + 7) % 101) as f32 - 50.0) * 0.03).collect();
    let x_g32_bf16: Vec<u16> = x_g32_f32.iter().map(|&v| geru_rt::quant::f32_to_bf16(v)).collect();
    let x_g32_f32_bf: Vec<f32> = x_g32_bf16.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
    let gam_g32: Vec<f32> = (0..k_g32).map(|i| 0.95 + (i % 7) as f32 * 0.02).collect();
    let d_xbf_g32 = alloc_up(&mut g, &x_g32_bf16.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let d_gam_g32 = alloc_up(&mut g, &gam_g32.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let d_res_g32 = alloc_zero(&mut g, m_g32 * k_g32 * 4);
    let q_g32_bytes = (m_g32 * k_g32).div_ceil(256) * 256;
    let d_qi8_g32 = alloc_zero(&mut g, q_g32_bytes + m_g32 * (k_g32 / 32) * 4);
    {
        // bf16(64)|write_res(128)|write_i8_sym(256)|write_i8_g32(2048)
        let mut p = (d_xbf_g32, d_res_g32, d_gam_g32, 0u64, d_qi8_g32, m_g32 as u32, k_g32 as u32, 1e-6f32, 64u32 | 128u32 | 256u32 | 2048u32, 0u64);
        let mut prm: [*mut c_void; 10] = [
            &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
            &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void, &mut p.8 as *mut _ as *mut c_void,
            &mut p.9 as *mut _ as *mut c_void,
        ];
        api.check(unsafe { (api.cu_launch_kernel)(fns["rmsnorm_quant_i8"], m_g32 as u32, 1, 1, 256, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "rn_g32").unwrap();
    }
    let got_qi8_g32 = dl_bytes(d_qi8_g32, q_g32_bytes + m_g32 * 4 * 4);
    let mut cpu_qi8_g32 = vec![0i8; m_g32 * k_g32];
    let mut cpu_qsc_g32 = vec![0f32; m_g32 * 4];
    for r in 0..m_g32 {
        let sl = &x_g32_f32_bf[r * k_g32..(r + 1) * k_g32];
        let inv = 1.0 / (sl.iter().map(|v| v * v).sum::<f32>() / (k_g32 as f32) + 1e-6).sqrt();
        for grp in 0..4 {
            let vals: Vec<f32> = (0..32).map(|c| sl[grp * 32 + c] * inv * gam_g32[grp * 32 + c]).collect();
            let d = vals.iter().fold(0f32, |a, &v| a.max(v.abs())) / 127.0;
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            cpu_qsc_g32[r * 4 + grp] = d;
            let gpu_d = f32::from_le_bytes(got_qi8_g32[q_g32_bytes + (r * 4 + grp) * 4..q_g32_bytes + (r * 4 + grp) * 4 + 4].try_into().unwrap());
            assert!((gpu_d - d).abs() < 1e-5, "rn_g32 scale r={} g={} gpu={} cpu={}", r, grp, gpu_d, d);
            for c in 0..32 {
                let q = (vals[c] * id).round().clamp(-127.0, 127.0) as i8;
                cpu_qi8_g32[r * k_g32 + grp * 32 + c] = q;
                let gq = got_qi8_g32[r * k_g32 + grp * 32 + c] as i8;
                assert!((gq as i32 - q as i32).abs() <= 1, "rn_g32 q r={} c={} g={} c={}", r, grp * 32 + c, gq, q);
            }
        }
    }
    eprintln!("  rmsnorm_quant_i8 (M=71, K=128, write_i8_g32): OK");

    // 5b. gemm_qkv_i8_tc_m64 (M=71, Nq=128, Nk=64, Nv=64, K=128, act_g32)
    let make_row_w = |n: usize, k: usize, salt: usize| -> (Vec<u8>, Vec<i8>, Vec<f32>) {
        let mut raw = vec![0u8; (n / 16) * (64 + (k / 32) * 512)];
        let mut wq = vec![0i8; n * k];
        let mut wsc = vec![0f32; n];
        for r in 0..n {
            let row: Vec<f32> = (0..k).map(|c| (((r * 37 + c * 13 + salt) % 71) as f32 - 35.0) * 0.015).collect();
            let d = row.iter().fold(0f32, |a, &v| a.max(v.abs())) / 127.0;
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            wsc[r] = d;
            for c in 0..k {
                wq[r * k + c] = (row[c] * id).round().clamp(-127.0, 127.0) as i8;
            }
        }
        let tst = 64 + (k / 32) * 512;
        for nt in 0..(n / 16) {
            let b0 = nt * tst;
            for r16 in 0..16 {
                raw[b0 + r16 * 4..b0 + r16 * 4 + 4].copy_from_slice(&wsc[nt * 16 + r16].to_le_bytes());
            }
            for b in 0..(k / 32) {
                for r16 in 0..16 {
                    for kk in 0..32 {
                        raw[b0 + 64 + b * 512 + r16 * 32 + kk] = wq[(nt * 16 + r16) * k + b * 32 + kk] as u8;
                    }
                }
            }
        }
        (raw, wq, wsc)
    };
    let (wq_raw, wq_i8, wq_sc) = make_row_w(128, 128, 1);
    let (wk_raw, wk_i8, wk_sc) = make_row_w(64, 128, 2);
    let (wv_raw, wv_i8, wv_sc) = make_row_w(64, 128, 3);
    let d_wq_g32 = alloc_up(&mut g, &wq_raw);
    let d_wk_g32 = alloc_up(&mut g, &wk_raw);
    let d_wv_g32 = alloc_up(&mut g, &wv_raw);
    let d_oq_g32 = alloc_zero(&mut g, m_g32 * 128 * 4);
    let d_ok_g32 = alloc_zero(&mut g, m_g32 * 64 * 4);
    let d_ov_g32 = alloc_zero(&mut g, m_g32 * 64 * 4);
    {
        let mut p = (d_wq_g32, d_wk_g32, d_wv_g32, d_qi8_g32, 0u64, 0u64, 0u64, d_oq_g32, d_ok_g32, d_ov_g32, m_g32 as u32, 128u32, 64u32, 64u32, 128u32, 4u32);
        let mut prm: [*mut c_void; 16] = [
            &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
            &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void, &mut p.8 as *mut _ as *mut c_void,
            &mut p.9 as *mut _ as *mut c_void, &mut p.10 as *mut _ as *mut c_void, &mut p.11 as *mut _ as *mut c_void,
            &mut p.12 as *mut _ as *mut c_void, &mut p.13 as *mut _ as *mut c_void, &mut p.14 as *mut _ as *mut c_void,
            &mut p.15 as *mut _ as *mut c_void,
        ];
        let qkv_gx = 128u32.div_ceil(GEMM_QKV_I8_TC_M64_CFG.bn)
            + 64u32.div_ceil(GEMM_QKV_I8_TC_M64_CFG.bn)
            + 64u32.div_ceil(GEMM_QKV_I8_TC_M64_CFG.bn);
        api.check(unsafe { (api.cu_launch_kernel)(fns["gemm_qkv_i8_tc_m64"], qkv_gx, (m_g32 as u32).div_ceil(GEMM_QKV_I8_TC_M64_CFG.bm), 1, GEMM_QKV_I8_TC_M64_CFG.threads(), 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "qkv64").unwrap();
    }
    let got_oq_g32 = dl_f32(d_oq_g32, m_g32 * 128);
    let got_ok_g32 = dl_f32(d_ok_g32, m_g32 * 64);
    let got_ov_g32 = dl_f32(d_ov_g32, m_g32 * 64);
    let mut max_qkv64_err = 0f32;
    for (got, wi8, wsc, n_dim) in [(&got_oq_g32, &wq_i8, &wq_sc, 128usize), (&got_ok_g32, &wk_i8, &wk_sc, 64), (&got_ov_g32, &wv_i8, &wv_sc, 64)] {
        for r in 0..m_g32 {
            for c in 0..n_dim {
                let mut acc = 0f32;
                for grp in 0..4 {
                    let mut idot = 0i32;
                    for kk in 0..32 {
                        let gx = got_qi8_g32[r * 128 + grp * 32 + kk] as i8 as i32;
                        idot += gx * (wi8[c * 128 + grp * 32 + kk] as i32);
                    }
                    let gsc = f32::from_le_bytes(got_qi8_g32[q_g32_bytes + (r * 4 + grp) * 4..q_g32_bytes + (r * 4 + grp) * 4 + 4].try_into().unwrap());
                    acc += (idot as f32) * gsc * wsc[c];
                }
                max_qkv64_err = max_qkv64_err.max((got[r * n_dim + c] - acc).abs());
            }
        }
    }
    eprintln!("  gemm_qkv_i8_tc_m64 (M=71, act_g32): max_err={:.6e}", max_qkv64_err);
    assert!(max_qkv64_err < 1e-4, "gemm_qkv_i8_tc_m64 max_err={}", max_qkv64_err);

    // 5c. gemm_gate_up_swiglu_i8_tc_m64 (M=71, N=128, K=128, act_g32, out_g32)
    let mut twin_raw = vec![0u8; (128 / 16) * 4160];
    let mut wg_i8_tw = vec![0i8; 128 * 128];
    let mut wu_i8_tw = vec![0i8; 128 * 128];
    let mut wg_sc_tw = vec![0f32; 128];
    let mut wu_sc_tw = vec![0f32; 128];
    for c in 0..128 {
        let rg: Vec<f32> = (0..128).map(|k| (((c * 19 + k * 23) % 59) as f32 - 29.0) * 0.02).collect();
        let ru: Vec<f32> = (0..128).map(|k| (((c * 31 + k * 11) % 61) as f32 - 30.0) * 0.02).collect();
        let dg = rg.iter().fold(0f32, |a, &v| a.max(v.abs())) / 127.0;
        let du = ru.iter().fold(0f32, |a, &v| a.max(v.abs())) / 127.0;
        wg_sc_tw[c] = geru_rt::quant::f16_to_f32(geru_rt::quant::f32_to_f16(dg));
        wu_sc_tw[c] = geru_rt::quant::f16_to_f32(geru_rt::quant::f32_to_f16(du));
        let idg = if wg_sc_tw[c] > 0.0 { 1.0 / wg_sc_tw[c] } else { 0.0 };
        let idu = if wu_sc_tw[c] > 0.0 { 1.0 / wu_sc_tw[c] } else { 0.0 };
        for k in 0..128 {
            wg_i8_tw[c * 128 + k] = (rg[k] * idg).round().clamp(-127.0, 127.0) as i8;
            wu_i8_tw[c * 128 + k] = (ru[k] * idu).round().clamp(-127.0, 127.0) as i8;
        }
    }
    for nt in 0..8 {
        let b0 = nt * 4160;
        for r16 in 0..16 {
            let sg16 = geru_rt::quant::f32_to_f16(wg_sc_tw[nt * 16 + r16]);
            let su16 = geru_rt::quant::f32_to_f16(wu_sc_tw[nt * 16 + r16]);
            twin_raw[b0 + r16 * 2..b0 + r16 * 2 + 2].copy_from_slice(&sg16.to_le_bytes());
            twin_raw[b0 + 2080 + r16 * 2..b0 + 2080 + r16 * 2 + 2].copy_from_slice(&su16.to_le_bytes());
        }
        for b in 0..4 {
            for r16 in 0..16 {
                for kk in 0..32 {
                    twin_raw[b0 + 32 + b * 512 + r16 * 32 + kk] = wg_i8_tw[(nt * 16 + r16) * 128 + b * 32 + kk] as u8;
                    twin_raw[b0 + 2080 + 32 + b * 512 + r16 * 32 + kk] = wu_i8_tw[(nt * 16 + r16) * 128 + b * 32 + kk] as u8;
                }
            }
        }
    }
    let d_twin_g32 = alloc_up(&mut g, &twin_raw);
    let d_gu_f32 = alloc_zero(&mut g, m_g32 * 128 * 4);
    let d_gu_i8 = alloc_zero(&mut g, q_g32_bytes + m_g32 * 4 * 4);
    {
        // write_i8(4)|write_f32(8)|twin(128)|act_g32(1024)|out_g32(2048)
        let mut p = (d_twin_g32, 0u64, d_qi8_g32, d_gu_f32, d_gu_i8, m_g32 as u32, 128u32, 128u32, 4u32 | 8u32 | 128u32 | 1024u32 | 2048u32);
        let mut prm: [*mut c_void; 9] = [
            &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
            &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void, &mut p.8 as *mut _ as *mut c_void,
        ];
        let swg64_smem = geru_rt::gpu::ptx_kernels::gemm_tc_dyn_smem_bytes_for_profile(
            &GEMM_GATE_UP_SWIGLU_TC_M64_CFG,
            &arch_prof,
            true,
        );
        configure_cuda_dyn_smem(&api, fns["gemm_gate_up_swiglu_i8_tc_m64"], swg64_smem);
        api.check(unsafe { (api.cu_launch_kernel)(fns["gemm_gate_up_swiglu_i8_tc_m64"], 128u32.div_ceil(GEMM_GATE_UP_SWIGLU_TC_M64_CFG.bn), (m_g32 as u32).div_ceil(GEMM_GATE_UP_SWIGLU_TC_M64_CFG.bm), 1, GEMM_GATE_UP_SWIGLU_TC_M64_CFG.threads(), 1, 1, swg64_smem, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "swg64").unwrap();
    }
    let got_gu_f32 = dl_f32(d_gu_f32, m_g32 * 128);
    let got_gu_i8 = dl_bytes(d_gu_i8, q_g32_bytes + m_g32 * 4 * 4);
    let mut max_swg32_err = 0f32;
    let mut max_swg32_i8_err = 0f32;
    for r in 0..m_g32 {
        let mut row_f32 = [0f32; 128];
        for c in 0..128 {
            let mut gv = 0f32;
            let mut uv = 0f32;
            for grp in 0..4 {
                let mut dg = 0i32;
                let mut du = 0i32;
                for kk in 0..32 {
                    let gx = got_qi8_g32[r * 128 + grp * 32 + kk] as i8 as i32;
                    dg += gx * (wg_i8_tw[c * 128 + grp * 32 + kk] as i32);
                    du += gx * (wu_i8_tw[c * 128 + grp * 32 + kk] as i32);
                }
                let gsc = f32::from_le_bytes(got_qi8_g32[q_g32_bytes + (r * 4 + grp) * 4..q_g32_bytes + (r * 4 + grp) * 4 + 4].try_into().unwrap());
                gv += (dg as f32) * gsc * wg_sc_tw[c];
                uv += (du as f32) * gsc * wu_sc_tw[c];
            }
            let sw = (gv / (1.0 + (-gv).exp())) * uv;
            row_f32[c] = sw;
            max_swg32_err = max_swg32_err.max((got_gu_f32[r * 128 + c] - sw).abs());
        }
        for grp in 0..4 {
            let gsc = f32::from_le_bytes(got_gu_i8[q_g32_bytes + (r * 4 + grp) * 4..q_g32_bytes + (r * 4 + grp) * 4 + 4].try_into().unwrap());
            for c in 0..32 {
                let col = grp * 32 + c;
                let deq = (got_gu_i8[r * 128 + col] as i8 as f32) * gsc;
                let err = (deq - row_f32[col]).abs();
                let ulp = if gsc > 1e-8 { err / gsc } else { err };
                assert!(ulp <= 0.55, "swg32 i8 ulp={} deq={} f32={} gsc={}", ulp, deq, row_f32[col], gsc);
                max_swg32_i8_err = max_swg32_i8_err.max(ulp);
            }
        }
    }
    eprintln!("  gemm_gate_up_swiglu_i8_tc_m64 (M=71, act_g32, out_g32): f32_err={:.6e}, max_ulp={:.3}", max_swg32_err, max_swg32_i8_err);
    assert!(max_swg32_err < 1e-4 && max_swg32_i8_err <= 0.55);

    // 5d. gemm_i8_tc_m64 (M=71, N=128, K=128, act_g32 + add_res) reading gemm_gate_up_swiglu output
    let (wdown_raw, wdown_i8, wdown_sc) = make_row_w(128, 128, 9);
    let d_wdown_g32 = alloc_up(&mut g, &wdown_raw);
    let res_init: Vec<f32> = (0..m_g32 * 128).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
    let d_out_g32 = alloc_up(&mut g, &res_init.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    {
        // add_res(2) | act_g32(128) = 130
        let mut p = (d_wdown_g32, d_gu_i8, 0u64, d_out_g32, m_g32 as u32, 128u32, 128u32, 130u32);
        let mut prm: [*mut c_void; 8] = [
            &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
            &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
        ];
        api.check(unsafe { (api.cu_launch_kernel)(fns["gemm_i8_tc_m64"], 128u32.div_ceil(GEMM_I8_TC_M64_CFG.bn), (m_g32 as u32).div_ceil(GEMM_I8_TC_M64_CFG.bm), 1, GEMM_I8_TC_M64_CFG.threads(), 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "gemm64").unwrap();
    }
    let got_down_g32 = dl_f32(d_out_g32, m_g32 * 128);
    let mut max_down64_err = 0f32;
    for r in 0..m_g32 {
        for c in 0..128 {
            let mut acc = res_init[r * 128 + c];
            for grp in 0..4 {
                let mut idot = 0i32;
                for kk in 0..32 {
                    idot += (got_gu_i8[r * 128 + grp * 32 + kk] as i8 as i32) * (wdown_i8[c * 128 + grp * 32 + kk] as i32);
                }
                let gsc = f32::from_le_bytes(got_gu_i8[q_g32_bytes + (r * 4 + grp) * 4..q_g32_bytes + (r * 4 + grp) * 4 + 4].try_into().unwrap());
                acc += (idot as f32) * gsc * wdown_sc[c];
            }
            max_down64_err = max_down64_err.max((got_down_g32[r * 128 + c] - acc).abs());
        }
    }
    eprintln!("  gemm_i8_tc_m64 (M=71, act_g32+res): max_err={:.6e}", max_down64_err);
    assert!(max_down64_err < 1e-4, "gemm64 max_err={}", max_down64_err);

    // 5e. flash_attn_gqa (GQA=2, Hq=4, Hkv=2, hd=32, M=71, Causal, write_f16) + NeoX qknorm
    let m_fa2 = 71usize;
    let hq2 = 4usize;
    let hkv2 = 2usize;
    let hd2 = 32usize;
    let half_d2 = hd2 / 2;
    let q2: Vec<f32> = (0..m_fa2 * hq2 * hd2).map(|i| (((i * 19) % 53) as f32 - 26.0) * 0.05).collect();
    let k2: Vec<f32> = (0..m_fa2 * hkv2 * hd2).map(|i| (((i * 23) % 47) as f32 - 23.0) * 0.05).collect();
    let v2: Vec<f32> = (0..m_fa2 * hkv2 * hd2).map(|i| (((i * 29) % 61) as f32 - 30.0) * 0.05).collect();
    let qn2: Vec<f32> = (0..hd2).map(|i| 0.95 + (i % 7) as f32 * 0.02).collect();
    let kn2: Vec<f32> = (0..hd2).map(|i| 1.05 - (i % 5) as f32 * 0.02).collect();
    let mut cos2 = vec![0f32; m_fa2 * half_d2];
    let mut sin2 = vec![0f32; m_fa2 * half_d2];
    for pos in 0..m_fa2 {
        for i in 0..half_d2 {
            let ang = (pos as f32) * 10000.0f32.powf(-((2 * i) as f32) / (hd2 as f32));
            cos2[pos * half_d2 + i] = ang.cos();
            sin2[pos * half_d2 + i] = ang.sin();
        }
    }
    let d_q2 = alloc_up(&mut g, &q2.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>());
    let d_ktm2 = alloc_up(&mut g, &k2.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>());
    let d_vtm2 = alloc_up(&mut g, &v2.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>());
    let d_khm2 = alloc_zero(&mut g, hkv2 * m_fa2 * hd2 * 2);
    let d_vhm2 = alloc_zero(&mut g, hkv2 * m_fa2 * hd2 * 2);
    let d_qn2 = alloc_up(&mut g, &qn2.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>());
    let d_kn2 = alloc_up(&mut g, &kn2.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>());
    let d_cos2 = alloc_up(&mut g, &cos2.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>());
    let d_sin2 = alloc_up(&mut g, &sin2.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>());
    {
        // flags = 1 (NeoX) | 4 (write_kv_f16)
        let mut p = (d_q2, d_ktm2, d_vtm2, d_khm2, d_vhm2, d_qn2, d_kn2, d_cos2, d_sin2, 0u64, m_fa2 as u32, hq2 as u32, hkv2 as u32, hd2 as u32, m_fa2 as u32, 0u32, 0u32, 1e-6f32, 5u32, 0u32, 0u64);
        let mut prm: [*mut c_void; 21] = [
            &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
            &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void, &mut p.8 as *mut _ as *mut c_void,
            &mut p.9 as *mut _ as *mut c_void, &mut p.10 as *mut _ as *mut c_void, &mut p.11 as *mut _ as *mut c_void,
            &mut p.12 as *mut _ as *mut c_void, &mut p.13 as *mut _ as *mut c_void, &mut p.14 as *mut _ as *mut c_void,
            &mut p.15 as *mut _ as *mut c_void, &mut p.16 as *mut _ as *mut c_void, &mut p.17 as *mut _ as *mut c_void,
            &mut p.18 as *mut _ as *mut c_void, &mut p.19 as *mut _ as *mut c_void, &mut p.20 as *mut _ as *mut c_void,
        ];
        let qk_threads2 = geru_rt::gpu::ptx_kernels::CUDA_QKNORM_ROPE_THREADS;
        let qk_gx2 = ((hq2 + hkv2) as u32).div_ceil((qk_threads2 / 32).max(1));
        api.check(unsafe { (api.cu_launch_kernel)(fns["qknorm_rope_hm_pack"], qk_gx2, m_fa2 as u32, 1, qk_threads2, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "qk2").unwrap();
    }
    let d_fa2_f16 = alloc_zero(&mut g, m_fa2 * hq2 * hd2 * 2);
    {
        // flags = write_f16(16) | kv_is_f16(32) | gqa_group_2(4) = 52
        let mut p = (d_q2, d_khm2, d_vhm2, d_fa2_f16, 0u64, 0u64, 0u64, 0u64, m_fa2 as u32, m_fa2 as u32, m_fa2 as u32, hq2 as u32, hkv2 as u32, hd2 as u32, 0u32, 0u32, 1.0 / (hd2 as f32).sqrt(), 52u32);
        let mut prm: [*mut c_void; 18] = [
            &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
            &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void, &mut p.8 as *mut _ as *mut c_void,
            &mut p.9 as *mut _ as *mut c_void, &mut p.10 as *mut _ as *mut c_void, &mut p.11 as *mut _ as *mut c_void,
            &mut p.12 as *mut _ as *mut c_void, &mut p.13 as *mut _ as *mut c_void, &mut p.14 as *mut _ as *mut c_void,
            &mut p.15 as *mut _ as *mut c_void, &mut p.16 as *mut _ as *mut c_void, &mut p.17 as *mut _ as *mut c_void,
        ];
        api.check(unsafe { (api.cu_launch_kernel)(fns["flash_attn_gqa"], hkv2 as u32, (m_fa2 as u32).div_ceil(2), 1, 128, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "fa2").unwrap();
    }
    let got_fa2_bytes = dl_bytes(d_fa2_f16, m_fa2 * hq2 * hd2 * 2);
    let q2_rot = dl_f32(d_q2, m_fa2 * hq2 * hd2);
    let mut max_fa2_err = 0f32;
    for t in 0..m_fa2 {
        for hh in 0..hq2 {
            let kvh = hh / 2;
            let mut k_rot_all = vec![0f32; (t + 1) * hd2];
            for kt in 0..=t {
                let sl = &k2[(kt * hkv2 + kvh) * hd2..(kt * hkv2 + kvh + 1) * hd2];
                let inv = 1.0 / (sl.iter().map(|v| v * v).sum::<f32>() / (hd2 as f32) + 1e-6).sqrt();
                for i in 0..half_d2 {
                    let x0 = sl[i] * inv * kn2[i];
                    let x1 = sl[i + half_d2] * inv * kn2[i + half_d2];
                    let c = cos2[kt * half_d2 + i];
                    let s = sin2[kt * half_d2 + i];
                    k_rot_all[kt * hd2 + i] = x0 * c - x1 * s;
                    k_rot_all[kt * hd2 + i + half_d2] = x0 * s + x1 * c;
                }
            }
            let mut scs = vec![0f32; t + 1];
            let mut mx = f32::NEG_INFINITY;
            for kt in 0..=t {
                let mut dot = 0f32;
                for d in 0..hd2 {
                    dot += q2_rot[(t * hq2 + hh) * hd2 + d] * k_rot_all[kt * hd2 + d];
                }
                scs[kt] = dot / (hd2 as f32).sqrt();
                mx = mx.max(scs[kt]);
            }
            let exps: Vec<f32> = scs.iter().map(|&v| (v - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for d in 0..hd2 {
                let mut ref_o = 0f32;
                for kt in 0..=t {
                    ref_o += (exps[kt] / sum) * v2[(kt * hkv2 + kvh) * hd2 + d];
                }
                let idx = (t * hq2 + hh) * hd2 + d;
                let got_h = u16::from_le_bytes([got_fa2_bytes[idx * 2], got_fa2_bytes[idx * 2 + 1]]);
                let got_o = geru_rt::quant::f16_to_f32(got_h);
                max_fa2_err = max_fa2_err.max((got_o - ref_o).abs());
            }
        }
    }
    eprintln!("  qknorm + flash_attn_gqa (GQA=2, d=32, M=40, write_f16): max_err={:.6e}", max_fa2_err);
    assert!(max_fa2_err < 2e-3, "fa2 max_err={}", max_fa2_err);

    // 5f. rmsnorm_quant_i8 quant_only | x_is_f16 | write_i8_g32 & x_is_f32 | write_i8_g32
    let d_fa2_q8 = alloc_zero(&mut g, (m_fa2 * 128).div_ceil(256) * 256 + m_fa2 * 4 * 4);
    {
        let mut p = (d_fa2_f16, 0u64, 0u64, 0u64, d_fa2_q8, m_fa2 as u32, 128u32, 1e-6f32, 16u32 | 256u32 | 1024u32 | 2048u32, 0u64);
        let mut prm: [*mut c_void; 10] = [
            &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void, &mut p.2 as *mut _ as *mut c_void,
            &mut p.3 as *mut _ as *mut c_void, &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void, &mut p.8 as *mut _ as *mut c_void,
            &mut p.9 as *mut _ as *mut c_void,
        ];
        api.check(unsafe { (api.cu_launch_kernel)(fns["rmsnorm_quant_i8"], m_fa2 as u32, 1, 1, 256, 1, 1, 0, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) }, "rn_f16_q").unwrap();
    }
    let got_fa2_q8 = dl_bytes(d_fa2_q8, (m_fa2 * 128).div_ceil(256) * 256 + m_fa2 * 4 * 4);
    let qb5f = (m_fa2 * 128).div_ceil(256) * 256;
    for r in 0..m_fa2 {
        for grp in 0..4 {
            let vals: Vec<f32> = (0..32).map(|c| {
                let idx = r * 128 + grp * 32 + c;
                geru_rt::quant::f16_to_f32(u16::from_le_bytes([got_fa2_bytes[idx * 2], got_fa2_bytes[idx * 2 + 1]]))
            }).collect();
            let d = vals.iter().fold(0f32, |a, &v| a.max(v.abs())) / 127.0;
            let gd = f32::from_le_bytes(got_fa2_q8[qb5f + (r * 4 + grp) * 4..qb5f + (r * 4 + grp) * 4 + 4].try_into().unwrap());
            assert!((gd - d).abs() < 1e-5, "5f scale r={} g={} gd={} d={}", r, grp, gd, d);
        }
    }
    eprintln!("  rmsnorm_quant_i8 (quant_only | x_is_f16 | g32, M=71): OK");
}

#[test]
fn test_cuda_ptx_flash_attn_tc_jit_and_math() {
    use geru_rt::gpu::cuda_sys::{
        CudaApi, CUDA_SUCCESS, CU_CTX_SCHED_AUTO, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
        CU_FUNC_ATTRIBUTE_NUM_REGS, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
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

    let load_fn = |name: &str| {
        let cname = std::ffi::CString::new(name).unwrap();
        let mut func: geru_rt::gpu::cuda_sys::CUfunction = ptr::null_mut();
        api.check(unsafe { (api.cu_module_get_function)(&mut func, module, cname.as_ptr()) }, name)
            .unwrap();
        let regs = api.func_attribute(func, CU_FUNC_ATTRIBUTE_NUM_REGS).unwrap();
        let spill = api.func_attribute(func, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES).unwrap();
        let smem = api.func_attribute(func, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES).unwrap();
        eprintln!("  {:28}: NUM_REGS={:3}, LOCAL_SIZE_BYTES={}, SHARED_SIZE_BYTES={}", name, regs, spill, smem);
        assert_eq!(spill, 0, "{} spilled {} bytes", name, spill);
        func
    };
    let fn_d64 = load_fn("flash_attn_gqa_tc_d64");
    let fn_d128 = load_fn("flash_attn_gqa_tc_d128");

    let alloc_up = |g: &mut G, bytes: &[u8]| -> u64 {
        let mut d = 0u64;
        api.check(unsafe { (api.cu_mem_alloc)(&mut d, bytes.len().max(256)) }, "alloc").unwrap();
        g.allocs.push(d);
        if !bytes.is_empty() {
            api.check(unsafe { (api.cu_memcpy_htod_async)(d, bytes.as_ptr() as *const c_void, bytes.len(), ptr::null_mut()) }, "h2d").unwrap();
        }
        d
    };
    let alloc_zero = |g: &mut G, len: usize| -> u64 {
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

    // Test ragged non-16-multiple M across GQA=4/2/1, Causal/Bidir/Blocked, doc_span, F32 & i8_g128, d=128 & d=64
    let cases: &[(usize, usize, usize, usize, u32, bool, bool, bool)] = &[
        (19, 16, 4, 128, 0, true,  false, false), // GQA=4, M=19, Causal + doc_span -> F32
        (19, 16, 8, 128, 0, false, false, true),  // GQA=2, M=19, Causal -> i8_g128 (Harrier M=19 exact!)
        (35, 16, 8, 128, 1, false, false, true),  // GQA=2, M=35, Bidir -> i8_g128
        (42, 16, 8, 128, 0, true,  false, true),  // GQA=2, M=42, Causal + doc_span -> i8_g128 (Harrier batch pattern)
        (65, 8,  8, 128, 2, true,  true,  false), // GQA=1, M=65, Causal + doc_span + blocked -> F32
        (19, 8,  4, 64,  0, true,  false, false), // GQA=2, d=64, M=19, Causal + doc_span -> F32
    ];

    for &(m, hq, hkv, hd, mask_t, use_doc, use_blk, write_i8) in cases {
        let gqa = hq / hkv;
        let kv_len = m;
        let kvs = kv_len;
        let q_f32: Vec<f32> = (0..m * hq * hd)
            .map(|i| (((i.wrapping_mul(29) % 101) as f32) - 50.0) * 0.04)
            .collect();
        let k_f16_vals: Vec<u16> = (0..hkv * kvs * hd)
            .map(|i| {
                let v = (((i.wrapping_mul(17) % 89) as f32) - 44.0) * 0.04;
                f32_to_f16(v)
            })
            .collect();
        let v_f16_vals: Vec<u16> = (0..hkv * kvs * hd)
            .map(|i| {
                let v = (((i.wrapping_mul(31) % 73) as f32) - 36.0) * 0.04;
                f32_to_f16(v)
            })
            .collect();

        let mut doc_spans = Vec::with_capacity(m * 2);
        let mut q_pos = Vec::with_capacity(m);
        let split = m / 3;
        for p in 0..m {
            if p < split {
                doc_spans.push(0u32);
                doc_spans.push(split as u32);
                q_pos.push(p as u32);
            } else {
                doc_spans.push(split as u32);
                doc_spans.push(m as u32);
                q_pos.push((p - split) as u32); // Doc-local RoPE pos (`embed_batch` semantics!)
            }
        }
        let kv_blocked: Vec<u32> = (0..kv_len).map(|j| if j % 5 == 2 { 1 } else { 0 }).collect();

        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut cpu_out = vec![0.0f32; m * hq * hd];
        for tok in 0..m {
            let qp = tok;
            let (ts, te) = if use_doc {
                (doc_spans[tok * 2] as usize, doc_spans[tok * 2 + 1] as usize)
            } else {
                (0, kv_len)
            };
            for h in 0..hq {
                let kvh = h / gqa;
                let mut scores = Vec::with_capacity(kv_len);
                let mut mx = f32::NEG_INFINITY;
                for c in 0..kv_len {
                    let mut ok = c >= ts && c < te;
                    if mask_t != 1 {
                        ok &= c <= qp;
                    }
                    if mask_t == 2 && use_blk && c != qp && kv_blocked[c] != 0 {
                        ok = false;
                    }
                    if ok {
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            let qv = f16_to_f32(f32_to_f16(q_f32[(tok * hq + h) * hd + d]));
                            let kv = f16_to_f32(k_f16_vals[(kvh * kvs + c) * hd + d]);
                            dot += qv * kv;
                        }
                        let s = dot * scale;
                        mx = mx.max(s);
                        scores.push((c, s));
                    }
                }
                if scores.is_empty() {
                    continue;
                }
                let mut sum = 0.0f32;
                for &(c, s) in &scores {
                    let w = (s - mx).exp();
                    sum += w;
                    for d in 0..hd {
                        let vv = f16_to_f32(v_f16_vals[(kvh * kvs + c) * hd + d]);
                        cpu_out[(tok * hq + h) * hd + d] += w * vv;
                    }
                }
                let inv = 1.0 / sum;
                for d in 0..hd {
                    cpu_out[(tok * hq + h) * hd + d] *= inv;
                }
            }
        }

        let d_q = alloc_up(&mut g, &q_f32.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>());
        let d_k = alloc_up(&mut g, &k_f16_vals.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<_>>());
        let d_v = alloc_up(&mut g, &v_f16_vals.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<_>>());
        let out_bytes = if write_i8 {
            (m * hq * hd).div_ceil(256) * 256 + m * hq * 4
        } else {
            m * hq * hd * 4
        };
        let d_out = alloc_zero(&mut g, out_bytes);
        let d_qp = if use_doc {
            alloc_up(&mut g, &q_pos.iter().flat_map(|u| u.to_le_bytes()).collect::<Vec<_>>())
        } else {
            0
        };
        let d_blk = if use_blk {
            alloc_up(&mut g, &kv_blocked.iter().flat_map(|u| u.to_le_bytes()).collect::<Vec<_>>())
        } else {
            0
        };
        let d_doc = if use_doc {
            alloc_up(&mut g, &doc_spans.iter().flat_map(|u| u.to_le_bytes()).collect::<Vec<_>>())
        } else {
            0
        };

        let mut flags = 32u32;
        flags |= if write_i8 { 64u32 } else { 1u32 };
        let (gx, gy) = if gqa == 4 {
            flags |= 8u32;
            (hkv as u32, (m as u32).div_ceil(16))
        } else if gqa == 2 {
            flags |= 4u32;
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
            kv_len as u32,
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
        let func = if hd == 128 { fn_d128 } else { fn_d64 };
        let dyn_smem = geru_rt::gpu::ptx_kernels::flash_attn_tc_dyn_smem_bytes_for_profile(hd as u32, &arch_prof);
        api.check(
            unsafe { (api.cu_launch_kernel)(func, gx, gy, 1, 128, 1, 1, dyn_smem, ptr::null_mut(), prm.as_mut_ptr(), ptr::null_mut()) },
            "launch flash_attn_gqa_tc",
        )
        .unwrap();

        let raw = dl_bytes(d_out, out_bytes);
        let gpu_f32: Vec<f32> = if write_i8 {
            let sc_off = (m * hq * hd).div_ceil(256) * 256;
            let mut dec = vec![0.0f32; m * hq * hd];
            for r in 0..m * hq {
                let s = f32::from_le_bytes(raw[sc_off + r * 4..sc_off + r * 4 + 4].try_into().unwrap());
                for d in 0..hd {
                    dec[r * hd + d] = (raw[r * hd + d] as i8 as f32) * s;
                }
            }
            dec
        } else {
            raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        };

        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a, &b) in cpu_out.iter().zip(gpu_f32.iter()) {
            let da = f64::from(a);
            let db = f64::from(b);
            dot += da * db;
            na += da * da;
            nb += db * db;
        }
        let cos = if na > 0.0 && nb > 0.0 {
            (dot / (na.sqrt() * nb.sqrt())) as f32
        } else {
            1.0
        };
        let max_err = cpu_out.iter().zip(gpu_f32.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!(
            "  flash_attn_gqa_tc_d{} (M={}, GQA={}, mask={}, doc={}, blk={}, i8={}): cos={:.6}, max_err={:.3e}",
            hd, m, gqa, mask_t, use_doc, use_blk, write_i8, cos, max_err
        );
        let tol = if write_i8 { 1.5e-2 } else { 2.0e-3 };
        assert!(cos >= 0.9995, "cos={} too low", cos);
        assert!(max_err <= tol, "max_err={} > {}", max_err, tol);
    }
}

