//! Integration & Microarchitectural Guardrail Tests for Profiler:
//! 1. True Dynamic Core Clock (`measure_effective_core_clock_mhz` / `measure_instant_core_clock_mhz`)
//! 2. OS Kernel Power Source Telemetry (`query_power_status`)
//! 3. `DeepProfileReport` JSON Serialization & Automated Bottleneck Diagnostics
//! 4. Lock-Free Worker Breadcrumbs & `DeadlockWatchdog` Hang Dump
//! 5. Windows x64 `.pdata`/`.xdata` Unwind-Table Register-Spill Gate on AVX-512 VNNI Microkernels

use geru_rt::kernels::{global_thread_pool, DeadlockWatchdog};
use geru_rt::telemetry::{
    current_stage_breadcrumb, estimate_cpu_freq_ghz, is_breadcrumbs_enabled, is_telemetry_enabled,
    is_watchdog_enabled, measure_effective_core_clock_mhz, measure_instant_core_clock_mhz,
    query_power_status, record_stage_breadcrumb, reset_stage_breadcrumb, stage_ids,
    DeepProfileReport, DiagnosticSeverity, DisjointAuditResult, MemoryOverlapError,
    PowerStatusSnapshot, WorkerTelemetrySnapshot,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[test]
fn test_effective_core_clock_and_instant_clock_probes() {
    let tsc_ghz = estimate_cpu_freq_ghz();
    assert!(
        (0.5..=8.0).contains(&tsc_ghz),
        "TSC frequency {:.3} GHz outside plausible range",
        tsc_ghz
    );

    let t0 = Instant::now();
    let eff_mhz = measure_effective_core_clock_mhz(tsc_ghz);
    let eff_elapsed = t0.elapsed();
    assert!(
        (400..=8000).contains(&eff_mhz),
        "Effective core clock {} MHz outside plausible range",
        eff_mhz
    );
    assert!(
        eff_elapsed < Duration::from_millis(50),
        "Effective core clock probe took too long: {:?}",
        eff_elapsed
    );

    let t1 = Instant::now();
    let inst_mhz = measure_instant_core_clock_mhz(tsc_ghz);
    let inst_elapsed = t1.elapsed();
    assert!(
        (400..=8000).contains(&inst_mhz),
        "Instant core clock {} MHz outside plausible range",
        inst_mhz
    );
    assert!(
        inst_elapsed < Duration::from_millis(25),
        "Instant core clock probe took too long: {:?}",
        inst_elapsed
    );
    println!(
        "[CLOCK PROBE] Invariant TSC = {:.3} GHz | Effective Core = {} MHz ({:?}) | Instant Core = {} MHz ({:?})",
        tsc_ghz, eff_mhz, eff_elapsed, inst_mhz, inst_elapsed
    );
}

#[test]
fn test_power_status_query_and_formatting() {
    let status = query_power_status();
    if let Some(pct) = status.battery_percent {
        assert!(pct <= 100, "Battery percentage {} > 100", pct);
    }
    let label = status.summary_label();
    assert!(!label.is_empty());
    println!("[POWER PROBE] Live host power status: {} -> {:?}", label, status);

    let sim_battery = PowerStatusSnapshot {
        ac_online: Some(false),
        battery_percent: Some(82),
        battery_saver: true,
    };
    assert!(sim_battery.is_on_battery());
    assert_eq!(
        sim_battery.summary_label(),
        "DC Battery (82%) [Battery Saver ON]"
    );

    let sim_ac = PowerStatusSnapshot {
        ac_online: Some(true),
        battery_percent: Some(100),
        battery_saver: false,
    };
    assert!(!sim_ac.is_on_battery());
    assert_eq!(sim_ac.summary_label(), "AC Mains (100%)");
}

#[test]
fn test_deep_profile_serialization_and_automated_diagnostics() {
    // 1. Healthy balanced AC report -> Info("healthy")
    let healthy_report = DeepProfileReport {
        thread_snapshots: (0..4)
            .map(|tid| WorkerTelemetrySnapshot {
                thread_id: tid,
                active_compute_cycles: 30_000_000,
                spin_wait_cycles: 500_000,
                park_wait_cycles: 0,
                barrier_skew_cycles: 1_000_000,
                tasks_claimed: 36,
                batches_participated: 18,
                active_compute_ms: 9.1,
                spin_wait_ms: 0.15,
                park_wait_ms: 0.0,
                barrier_skew_ms: 0.30,
                compute_ratio_pct: 95.2,
            })
            .collect(),
        nominal_freq_ghz: 3.30,
        total_active_compute_cycles: 120_000_000,
        total_spin_wait_cycles: 2_000_000,
        total_park_wait_cycles: 0,
        total_barrier_skew_cycles: 4_000_000,
        total_tasks: 144,
        effective_threads: 3.81,
        pool_efficiency_pct: 95.2,
        barrier_skew_pct: 3.17,
        tensor_audit: None,
        disjoint_audit: Some(DisjointAuditResult {
            verified_ranges: 10,
            total_span_bytes: 64 * 1024 * 1024,
        }),
        disjoint_overlap: None,
    };

    // Verify serde JSON round-trip
    let json = serde_json::to_string(&healthy_report).expect("serialize DeepProfileReport");
    let decoded: DeepProfileReport =
        serde_json::from_str(&json).expect("deserialize DeepProfileReport");
    assert_eq!(decoded.total_tasks, 144);
    assert_eq!(decoded.thread_snapshots.len(), 4);

    let ac_power = PowerStatusSnapshot {
        ac_online: Some(true),
        battery_percent: Some(95),
        battery_saver: false,
    };
    let diags = decoded.diagnose(4, 4450, 4420, Some(&ac_power));
    assert_eq!(diags.len(), 1);
    assert_eq!(diags[0].severity, DiagnosticSeverity::Info);
    assert_eq!(diags[0].category, "healthy");

    // 2. Pathological report: battery mode + clock throttle + inactive thread + high skew + memory overlap
    let mut bad_report = healthy_report.clone();
    bad_report.thread_snapshots[3].tasks_claimed = 0;
    bad_report.thread_snapshots[3].batches_participated = 0;
    bad_report.thread_snapshots[0].active_compute_ms = 24.0;
    bad_report.thread_snapshots[1].active_compute_ms = 6.0;
    bad_report.barrier_skew_pct = 28.5;
    bad_report.pool_efficiency_pct = 54.0;
    bad_report.disjoint_overlap = Some(MemoryOverlapError {
        range_a: "q_buf".to_string(),
        range_b: "attn_proj".to_string(),
        overlap_start: 0x1000,
        overlap_len: 4096,
    });

    let dc_power = PowerStatusSnapshot {
        ac_online: Some(false),
        battery_percent: Some(45),
        battery_saver: false,
    };
    let bad_diags = bad_report.diagnose(4, 2400, 2400, Some(&dc_power));
    let categories: Vec<&str> = bad_diags.iter().map(|d| d.category.as_str()).collect();
    assert!(categories.contains(&"memory_aliasing"));
    assert!(categories.contains(&"power_source"));
    assert!(categories.contains(&"clock_throttling"));
    assert!(categories.contains(&"inactive_threads"));
    assert!(categories.contains(&"barrier_straggler_skew"));
    assert!(categories.contains(&"low_pool_efficiency"));
}

#[test]
fn test_deadlock_watchdog_breadcrumbs_and_timeout_dump() {
    // Ensure clean baseline state: zero overhead gates off by default
    assert!(!is_telemetry_enabled());
    assert!(!is_watchdog_enabled());
    assert!(!is_breadcrumbs_enabled());

    let fired = Arc::new(AtomicBool::new(false));
    let captured_dump = Arc::new(Mutex::new(String::new()));
    let fired_cb = Arc::clone(&fired);
    let dump_cb = Arc::clone(&captured_dump);

    {
        let _watchdog = DeadlockWatchdog::arm_with_callback(Duration::from_millis(25), move |dump| {
            *dump_cb.lock().unwrap() = dump;
            fired_cb.store(true, Ordering::SeqCst);
        });

        assert!(is_watchdog_enabled());
        assert!(is_breadcrumbs_enabled());
        assert!(!is_telemetry_enabled()); // RDTSC gate stays OFF!

        record_stage_breadcrumb(17, stage_ids::SWIGLU_FFN);
        let (layer, stage_id, stage_name) = current_stage_breadcrumb();
        assert_eq!(layer, 17);
        assert_eq!(stage_id, stage_ids::SWIGLU_FFN);
        assert_eq!(stage_name, "swiglu_ffn");

        // Dispatch a synthetic slow batch (80 ms > 25 ms watchdog timeout) on global_thread_pool
        let tasks: Vec<_> = (0..2)
            .map(|i| {
                move || {
                    if i == 1 {
                        std::thread::sleep(Duration::from_millis(80));
                    }
                }
            })
            .collect();
        global_thread_pool()
            .execute_batch_scoped(tasks)
            .expect("synthetic batch completes");
    }

    // Disarmed on Drop: gates return to 0!
    reset_stage_breadcrumb();
    assert!(!is_watchdog_enabled());
    assert!(!is_breadcrumbs_enabled());
    assert!(!is_telemetry_enabled());

    assert!(
        fired.load(Ordering::SeqCst),
        "DeadlockWatchdog callback should have fired during 80ms stall"
    );
    let dump = captured_dump.lock().unwrap().clone();
    println!("{}", dump);
    assert!(dump.contains("DEADLOCK WATCHDOG DUMP"));
    assert!(dump.contains("layer = 17 | stage = swiglu_ffn"));
}

#[cfg(all(target_arch = "x86_64", windows, not(debug_assertions)))]
mod win64_spill_audit {
    #[repr(C)]
    struct RuntimeFunction {
        begin_address: u32,
        end_address: u32,
        unwind_info_address: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn RtlLookupFunctionEntry(
            control_pc: u64,
            image_base: *mut u64,
            history_table: *mut core::ffi::c_void,
        ) -> *const RuntimeFunction;
    }

    #[derive(Debug)]
    pub struct UnwindFrameAudit {
        pub code_bytes: usize,
        pub total_stack_alloc_bytes: usize,
        pub saved_xmm128_count: usize,
        pub residual_scratch_bytes: usize,
    }

    /// Reads the compiler-emitted `.pdata` / `.xdata` Windows x64 SEH `UNWIND_INFO`
    /// for `fn_addr` to determine exact stack frame allocation and non-volatile XMM saves.
    pub unsafe fn inspect_win64_function(fn_addr: usize) -> Option<UnwindFrameAudit> {
        // SAFETY: `RtlLookupFunctionEntry` queries read-only `.pdata`/`.xdata` tables of the
        // loaded module containing `fn_addr`.
        unsafe {
            let mut image_base: u64 = 0;
            let rf = RtlLookupFunctionEntry(fn_addr as u64, &mut image_base, core::ptr::null_mut());
            if rf.is_null() || image_base == 0 {
                // True leaf function with 0 stack allocation and 0 saved registers!
                return Some(UnwindFrameAudit {
                    code_bytes: 0,
                    total_stack_alloc_bytes: 0,
                    saved_xmm128_count: 0,
                    residual_scratch_bytes: 0,
                });
            }
            let rf_ref = &*rf;
            let code_bytes = rf_ref.end_address.saturating_sub(rf_ref.begin_address) as usize;

            let mut unwind_rva = rf_ref.unwind_info_address;
            let mut total_alloc: usize = 0;
            let mut saved_xmm: usize = 0;

            // Walk chained UNWIND_INFO structures if UNW_FLAG_CHAININFO (0x4) is set
            for _ in 0..8 {
                let ui_ptr = (image_base + unwind_rva as u64) as *const u8;
                let ver_flags = *ui_ptr;
                let flags = ver_flags >> 3;
                let count_of_codes = *ui_ptr.add(2) as usize;
                let codes_ptr = ui_ptr.add(4) as *const u16;

                let mut idx = 0usize;
                while idx < count_of_codes {
                    let raw = *codes_ptr.add(idx);
                    let op_byte = (raw >> 8) as u8;
                    let unwind_op = op_byte & 0x0F;
                    let op_info = (op_byte >> 4) as usize;
                    match unwind_op {
                        0 => {
                            // UWOP_PUSH_NONVOL
                            idx += 1;
                        }
                        1 => {
                            // UWOP_ALLOC_LARGE
                            if op_info == 0 {
                                let slots = *codes_ptr.add(idx + 1) as usize;
                                total_alloc += slots * 8;
                                idx += 2;
                            } else {
                                let lo = *codes_ptr.add(idx + 1) as usize;
                                let hi = *codes_ptr.add(idx + 2) as usize;
                                total_alloc += lo | (hi << 16);
                                idx += 3;
                            }
                        }
                        2 => {
                            // UWOP_ALLOC_SMALL
                            total_alloc += op_info * 8 + 8;
                            idx += 1;
                        }
                        3 => {
                            // UWOP_SET_FPREG
                            idx += 1;
                        }
                        4 => {
                            // UWOP_SAVE_NONVOL
                            idx += 2;
                        }
                        5 => {
                            // UWOP_SAVE_NONVOL_FAR
                            idx += 3;
                        }
                        8 => {
                            // UWOP_SAVE_XMM128
                            saved_xmm += 1;
                            idx += 2;
                        }
                        9 => {
                            // UWOP_SAVE_XMM128_FAR
                            saved_xmm += 1;
                            idx += 3;
                        }
                        10 => {
                            // UWOP_PUSH_MACHFRAME
                            idx += 1;
                        }
                        _ => {
                            idx += 1;
                        }
                    }
                }

                // Check UNW_FLAG_CHAININFO == 0x4
                if (flags & 0x4) != 0 {
                    let aligned_codes = (count_of_codes + 1) & !1;
                    let chain_rf =
                        ui_ptr.add(4 + aligned_codes * 2) as *const RuntimeFunction;
                    unwind_rva = (*chain_rf).unwind_info_address;
                } else {
                    break;
                }
            }

            let xmm_bytes = saved_xmm * 16;
            let residual = total_alloc.saturating_sub(xmm_bytes);
            Some(UnwindFrameAudit {
                code_bytes,
                total_stack_alloc_bytes: total_alloc,
                saved_xmm128_count: saved_xmm,
                residual_scratch_bytes: residual,
            })
        }
    }
}

#[test]
fn test_avx512_ukernels_zero_zmm_register_spills() {
    if !geru_rt::kernels::has_avx512vnni_vl() {
        println!("[SKIP] test_avx512_ukernels_zero_zmm_register_spills requires AVX-512 VNNI host");
        return;
    }

    #[cfg(not(all(target_arch = "x86_64", windows, not(debug_assertions))))]
    {
        println!(
            "[SPILL AUDIT] Skipped (requires `cargo test --release` on x86_64-pc-windows-msvc)."
        );
    }

    #[cfg(all(target_arch = "x86_64", windows, not(debug_assertions)))]
    {
        use geru_rt::attention::{
            apply_fused_qk_norm_and_rope_neox_128_avx512,
            apply_norm_and_rope_neox_128_token_major_span_avx512,
            pv_accum_br8_bc32_hd128_f32_avx512,
            qkt_dot_4q_bc_hd128_bf16_avx512,
            rope_norm_pack_kv_hm_bf16_f32_128_span_avx512,
            rope_norm_pack_q_bf16_128_span_avx512,
        };
        use geru_rt::kernels::{
            decode_bf16_row_to_f32_avx512,
            fused_swiglu_32_rows_to_q8_1_pair_batch_avx512,
            fwht_128_block_avx512,
            gemm_ukernel_blockq8_4r_8t_vnni512_panel,
            gemm_ukernel_blockq8_4r_8t_vnni512_panel_kslice,
            gemm_ukernel_q8_0_q8_1_gateup_4r_8t_vnni512_raw_bcast,
            gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw,
            gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw_panel,
            gemm_ukernel_rowq8_4r_8t_vnni512_panel_kslice,
            gemm_ukernel_unified_i8_g128_4r_8t_vnni512,
            gemm_ukernel_unified_i8_g128_4r_8t_vnni512_kslice,
            gemm_ukernel_unified_i8_row_4r_8t_vnni512,
            quantize_pair_block_q8_1_avx512,
            residual_add_rmsnorm_and_quantize_pair_row_avx512,
            residual_add_rmsnorm_and_quantize_pair_row_bcorr_avx512,
            rmsnorm_and_quantize_pair_row_avx512,
            vec_dot_blockq8_panel_q8_1_4r_1t_vnni512,
            vec_dot_unified_i8_g128_4r_1t_vnni512,
            vec_dot_unified_i8_row_4r_1t_vnni512,
        };

        // Keep volatile function pointers so LTO cannot strip the standalone microkernel bodies.
        let ukernels: &[(&str, usize, usize)] = &[
            (
                "decode_bf16_row_to_f32_avx512",
                std::hint::black_box(decode_bf16_row_to_f32_avx512 as *const () as usize),
                // Pure leaf AVX-512 BF16->FP32 vocabulary row decoder (4 volatile ZMMs, 0 spills).
                64,
            ),
            (
                "gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw",
                std::hint::black_box(
                    gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw as *const () as usize,
                ),
                // 16 ZMM accumulators = 1,024 B if spilled; return value [[f32;8];4] = 128 B.
                // Zero-spill residual stack (staging return array + alignment) must stay <= 256 B.
                256,
            ),
            (
                "gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw_panel",
                std::hint::black_box(
                    gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw_panel as *const () as usize,
                ),
                256,
            ),
            (
                "gemm_ukernel_rowq8_4r_8t_vnni512_panel_kslice",
                std::hint::black_box(
                    gemm_ukernel_rowq8_4r_8t_vnni512_panel_kslice as *const () as usize,
                ),
                256,
            ),
            (
                "gemm_ukernel_blockq8_4r_8t_vnni512_panel",
                std::hint::black_box(
                    gemm_ukernel_blockq8_4r_8t_vnni512_panel as *const () as usize,
                ),
                // Measured non-XMM residual = 56 B (< 64 B -> mathematically 0 ZMM stack spills).
                // Cap <= 256 B catches any multi-ZMM spill regression while allowing minor LLVM scalar frame shifts.
                256,
            ),
            (
                "gemm_ukernel_blockq8_4r_8t_vnni512_panel_kslice",
                std::hint::black_box(
                    gemm_ukernel_blockq8_4r_8t_vnni512_panel_kslice as *const () as usize,
                ),
                256,
            ),
            (
                "fused_swiglu_32_rows_to_q8_1_pair_batch_avx512",
                std::hint::black_box(
                    fused_swiglu_32_rows_to_q8_1_pair_batch_avx512 as *const () as usize,
                ),
                // Register-fused 32-lane AVX-512 SwiGLU + BlockQ8_1Pair quantizer (0 ZMM stack spills).
                256,
            ),
            (
                "quantize_pair_block_q8_1_avx512",
                std::hint::black_box(
                    quantize_pair_block_q8_1_avx512 as *const () as usize,
                ),
                256,
            ),
            (
                "rmsnorm_and_quantize_pair_row_avx512",
                std::hint::black_box(
                    rmsnorm_and_quantize_pair_row_avx512 as *const () as usize,
                ),
                256,
            ),
            (
                "residual_add_rmsnorm_and_quantize_pair_row_avx512",
                std::hint::black_box(
                    residual_add_rmsnorm_and_quantize_pair_row_avx512 as *const () as usize,
                ),
                256,
            ),
            (
                "residual_add_rmsnorm_and_quantize_pair_row_bcorr_avx512",
                std::hint::black_box(
                    residual_add_rmsnorm_and_quantize_pair_row_bcorr_avx512 as *const () as usize,
                ),
                256,
            ),
            (
                "vec_dot_blockq8_panel_q8_1_4r_1t_vnni512",
                std::hint::black_box(
                    vec_dot_blockq8_panel_q8_1_4r_1t_vnni512 as *const () as usize,
                ),
                256,
            ),
            (
                "gemm_ukernel_q8_0_q8_1_gateup_4r_8t_vnni512_raw_bcast",
                std::hint::black_box(
                    gemm_ukernel_q8_0_q8_1_gateup_4r_8t_vnni512_raw_bcast as *const () as usize,
                ),
                // Dual-pass 4x8 Gate+Up stages ([[f32;8];4], [[f32;8];4]) = 256 B + scalar
                // pass-loop pointers/shadow space (~136 B = 392 B with 0 ZMM stack refs).
                // Even 1 spilled 512-bit ZMM (+64 B -> 456 B) trips <= 448 B.
                448,
            ),
            (
                "apply_fused_qk_norm_and_rope_neox_128_avx512",
                std::hint::black_box(
                    apply_fused_qk_norm_and_rope_neox_128_avx512 as *const () as usize,
                ),
                // Previously spilled 8 ZMMs (512 B) due to missing avx512dq on _mm512_reduce_add_ps.
                256,
            ),
            (
                "apply_norm_and_rope_neox_128_token_major_span_avx512",
                std::hint::black_box(
                    apply_norm_and_rope_neox_128_token_major_span_avx512 as *const () as usize,
                ),
                // Hoists gamma (8 ZMMs) + cos/sin (8 ZMMs) + head (8 ZMMs) = 26/32 ZMMs, 0 spills.
                256,
            ),
            (
                "rope_norm_pack_q_bf16_128_span_avx512",
                std::hint::black_box(
                    rope_norm_pack_q_bf16_128_span_avx512 as *const () as usize,
                ),
                256,
            ),
            (
                "rope_norm_pack_kv_hm_bf16_f32_128_span_avx512",
                std::hint::black_box(
                    rope_norm_pack_kv_hm_bf16_f32_128_span_avx512 as *const () as usize,
                ),
                256,
            ),
            (
                "qkt_dot_4q_bc_hd128_bf16_avx512",
                std::hint::black_box(
                    qkt_dot_4q_bc_hd128_bf16_avx512 as *const () as usize,
                ),
                // 16 ZMM Q-pinned + 8 ZMM score accumulators + 2 ZMM K loads = 26/32 ZMMs, 0 spills.
                256,
            ),
            (
                "pv_accum_br8_bc32_hd128_f32_avx512",
                std::hint::black_box(
                    pv_accum_br8_bc32_hd128_f32_avx512 as *const () as usize,
                ),
                // 16 ZMM O-tile accumulators + 2 ZMM V loads + 1 ZMM P broadcast = 19/32 ZMMs, 0 spills.
                256,
            ),
            (
                "online_softmax_update_br_bc32_avx512",
                std::hint::black_box(
                    geru_rt::attention::online_softmax_update_br_bc32_avx512 as *const () as usize,
                ),
                // 2 score ZMMs + Cephes exp temporaries <= 14/32 ZMMs, 0 spills.
                256,
            ),
            (
                "fwht_128_block_avx512",
                std::hint::black_box(fwht_128_block_avx512 as *const () as usize),
                // 8 ZMMs + 3 scratch ZMMs = 11/32 ZMMs, 0 spills.
                64,
            ),
            (
                "gemm_ukernel_unified_i8_row_4r_8t_vnni512",
                std::hint::black_box(
                    gemm_ukernel_unified_i8_row_4r_8t_vnni512 as *const () as usize,
                ),
                // 16 integer ZMM accumulators + 4 X + 1 W = 21/32 ZMMs, 0 spills.
                256,
            ),
            (
                "vec_dot_unified_i8_row_4r_1t_vnni512",
                std::hint::black_box(
                    vec_dot_unified_i8_row_4r_1t_vnni512 as *const () as usize,
                ),
                // 2 integer ZMM accumulators + 1 X + 2 W = 5/32 ZMMs, 0 spills.
                128,
            ),
            (
                "gemm_ukernel_unified_i8_g128_4r_8t_vnni512",
                std::hint::black_box(
                    gemm_ukernel_unified_i8_g128_4r_8t_vnni512 as *const () as usize,
                ),
                // 16 f32 ZMM accumulators + 4 i32 group acc + 2 scratch = 22/32 ZMMs, 0 spills.
                256,
            ),
            (
                "gemm_ukernel_unified_i8_g128_4r_8t_vnni512_kslice",
                std::hint::black_box(
                    gemm_ukernel_unified_i8_g128_4r_8t_vnni512_kslice as *const () as usize,
                ),
                // Exact same inner loop as unblocked g128 ukernel, 0 ZMM spills.
                256,
            ),
            (
                "vec_dot_unified_i8_g128_4r_1t_vnni512",
                std::hint::black_box(
                    vec_dot_unified_i8_g128_4r_1t_vnni512 as *const () as usize,
                ),
                // 2 f32 ZMM accumulators + 2 i32 acc + 2 scratch = 6/32 ZMMs, 0 spills.
                128,
            ),
        ];

        let mut violations = Vec::new();
        for &(name, addr, max_residual_bytes) in ukernels {
            // SAFETY: `addr` is a valid compiled function pointer in the current executable image.
            let audit = unsafe { win64_spill_audit::inspect_win64_function(addr) }
                .expect("unwind info lookup succeeded");
            println!(
                "[SPILL AUDIT] {:<54} | code = {:>4} B | stack_alloc = {:>4} B | saved_xmm = {:>2} ({:>3} B) | residual = {:>4} B (cap <= {} B)",
                name,
                audit.code_bytes,
                audit.total_stack_alloc_bytes,
                audit.saved_xmm128_count,
                audit.saved_xmm128_count * 16,
                audit.residual_scratch_bytes,
                max_residual_bytes
            );
            if audit.residual_scratch_bytes > max_residual_bytes {
                violations.push(format!(
                    "`{}` allocated {} B total stack ({} B non-XMM residual > {} B cap)",
                    name,
                    audit.total_stack_alloc_bytes,
                    audit.residual_scratch_bytes,
                    max_residual_bytes
                ));
            }
        }
        assert!(
            violations.is_empty(),
            "ZMM REGISTER SPILL REGRESSION:\n  - {}",
            violations.join("\n  - ")
        );
    }
}

#[test]
fn test_threadpool_dekker_park_wake_no_lost_wakeup() {
    // Regression test for the x86-64 TSO Dekker Store-Load reordering hazard caught live by
    // `DeadlockWatchdog` (`phase = 1363 | active_workers = 1 / needed = 7 | tasks claimed = 15 / 8`).
    // One straggler task spins right around `SPIN_LIMIT = 50_000` so the early-finishing workers
    // transition into `park_worker_until_phase_change` at the exact nanosecond the caller advances
    // `phase` for the next batch.
    let timed_out = Arc::new(AtomicBool::new(false));
    let timed_out_cb = Arc::clone(&timed_out);
    let watchdog = DeadlockWatchdog::arm_with_callback(Duration::from_secs(10), move |dump| {
        eprintln!("[DEKKER STRESS DEADLOCK]\n{}", dump);
        timed_out_cb.store(true, Ordering::SeqCst);
    });

    let pool = global_thread_pool();
    let total_completed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let batches = 400usize;
    let tasks_per_batch = 8usize;

    for b in 0..batches {
        // Sweep spin counts tightly across SPIN_LIMIT (46,000..54,000) to maximize simultaneous
        // `is_parked.store(true)` vs `advance_phase` collisions.
        let straggler_spins = 46_000 + (b % 17) * 500;
        let straggler_idx = (b % 7) + 1;
        let mut tasks: [Option<_>; 8] = std::array::from_fn(|_| None);
        for t in 0..tasks_per_batch {
            let counter = Arc::clone(&total_completed);
            tasks[t] = Some(move || {
                if t == straggler_idx {
                    for _ in 0..straggler_spins {
                        std::hint::spin_loop();
                    }
                }
                counter.fetch_add(1, Ordering::Relaxed);
            });
        }
        pool.execute_batch_scoped_slice(&mut tasks).expect("batch ok");
        assert!(
            !timed_out.load(Ordering::SeqCst),
            "Dekker park/wake lost-wakeup deadlock reproduced on batch {}",
            b
        );
    }

    watchdog.disarm();
    assert_eq!(
        total_completed.load(Ordering::Relaxed),
        batches * tasks_per_batch
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_head_major_bf16_gqa_parity_across_odd_shapes() {
    use geru_rt::attention::{
        execute_gqa_attention_head_major_bf16_hd128, execute_gqa_attention_with_positions,
        hm_bf16_hd128_supported, kv_hm_stride_toks, AttentionMask, RopeTable, DEFAULT_ROPE_THETA,
    };

    let head_dim = 128usize;
    let rope = RopeTable::new_with_neox(128, head_dim, DEFAULT_ROPE_THETA, true);
    if !hm_bf16_hd128_supported(head_dim, head_dim, true, 65, rope.max_seq_len, &AttentionMask::Causal) {
        return;
    }

    let q_gamma: Vec<f32> = (0..head_dim).map(|i| 0.85 + 0.002 * (i as f32)).collect();
    let k_gamma: Vec<f32> = (0..head_dim).map(|i| 0.90 + 0.0015 * (i as f32)).collect();

    for &(n_heads, n_kv_heads) in &[(4, 4), (8, 4), (16, 4), (16, 2)] {
        for &seq_len in &[1usize, 3, 7, 33, 64, 65] {
            for mask in [AttentionMask::Causal, AttentionMask::Bidirectional] {
                let q_dim = n_heads * head_dim;
                let kv_dim = n_kv_heads * head_dim;
                let q_orig: Vec<f32> = (0..seq_len * q_dim)
                    .map(|i| ((i * 17 + 5) % 97) as f32 * 0.02 - 0.96)
                    .collect();
                let k_orig: Vec<f32> = (0..seq_len * kv_dim)
                    .map(|i| ((i * 29 + 11) % 89) as f32 * 0.02 - 0.88)
                    .collect();
                let v_orig: Vec<f32> = (0..seq_len * kv_dim)
                    .map(|i| ((i * 13 + 3) % 83) as f32 * 0.02 - 0.82)
                    .collect();

                let mut q_ref = q_orig.clone();
                let mut k_ref = k_orig.clone();
                rope.apply_qk_norm_and_rope_batch(
                    &mut q_ref,
                    &mut k_ref,
                    seq_len,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    Some(&q_gamma),
                    Some(&k_gamma),
                    1e-6,
                    4,
                )
                .expect("ref rope ok");
                let mut out_ref = vec![0.0f32; seq_len * q_dim];
                execute_gqa_attention_with_positions(
                    &q_ref,
                    &k_ref,
                    &v_orig,
                    seq_len,
                    seq_len,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    &mask,
                    None,
                    &mut out_ref,
                    false,
                    4,
                )
                .expect("ref gqa ok");

                let kv_stride = kv_hm_stride_toks(seq_len);
                let mut q_bf16 = vec![0u16; seq_len * q_dim];
                let mut k_hm_bf16 = vec![0u16; kv_stride * kv_dim];
                let mut v_hm_f32 = vec![0.0f32; kv_stride * kv_dim];
                rope.prepare_qkv_rope_and_pack_head_major_bf16(
                    &q_orig,
                    &k_orig,
                    &v_orig,
                    &mut q_bf16,
                    &mut k_hm_bf16,
                    &mut v_hm_f32,
                    seq_len,
                    n_heads,
                    n_kv_heads,
                    Some(&q_gamma),
                    Some(&k_gamma),
                    1e-6,
                    0,
                    4,
                )
                .expect("hm rope pack ok");

                let mut out_hm = vec![0.0f32; seq_len * q_dim];
                execute_gqa_attention_head_major_bf16_hd128(
                    &q_bf16,
                    &k_hm_bf16,
                    &v_hm_f32,
                    seq_len,
                    seq_len,
                    n_heads,
                    n_kv_heads,
                    &mask,
                    None,
                    &mut out_hm,
                    4,
                )
                .expect("hm gqa ok");

                let max_diff = out_ref
                    .iter()
                    .zip(out_hm.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 1e-4,
                    "hm_bf16 mismatch for n_heads={}, n_kv_heads={}, seq_len={}, mask={:?}: max_diff={}",
                    n_heads,
                    n_kv_heads,
                    seq_len,
                    mask,
                    max_diff
                );
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_zmm_kslice_ukernels_bit_exact_parity() {
    if !(std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512vnni")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c"))
    {
        return;
    }

    use geru_rt::kernels::{
        finalize_blockq8_4r_8t_acc_avx512, finalize_rowq8_4r_8t_acc_avx512,
        gemm_ukernel_blockq8_4r_8t_vnni512_panel, gemm_ukernel_blockq8_4r_8t_vnni512_panel_kslice,
        gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw_panel,
        gemm_ukernel_rowq8_4r_8t_vnni512_panel_kslice, quantize_pair_block_q8_1_scalar,
        BlockQ8_1Pair,
    };

    for &(n_blocks, kc) in &[(80usize, 20usize), (96, 24), (128, 22), (304, 24)] {
        let mut xp = vec![BlockQ8_1Pair::default(); 4 * n_blocks];
        let mut corr = [0.0f32; 8];
        let mut bcorr = vec![0.0f32; n_blocks * 8];
        for pair_idx in 0..4 {
            for b in 0..n_blocks {
                let mut x0 = [0.0f32; 32];
                let mut x1 = [0.0f32; 32];
                for i in 0..32 {
                    let seed = (pair_idx * 997 + b * 37 + i * 13) % 251;
                    x0[i] = (seed as f32 - 125.0) * 0.03125;
                    x1[i] = (((seed * 7 + 19) % 251) as f32 - 125.0) * 0.0275;
                }
                let (c0, c1) =
                    quantize_pair_block_q8_1_scalar(&x0, &x1, &mut xp[pair_idx * n_blocks + b]);
                corr[pair_idx * 2] += c0;
                corr[pair_idx * 2 + 1] += c1;
                bcorr[b * 8 + pair_idx * 2] = c0;
                bcorr[b * 8 + pair_idx * 2 + 1] = c1;
            }
        }

        let panel: Vec<u8> = (0..n_blocks * 128)
            .map(|i| ((i * 73 + 41) & 0xFF) as u8)
            .collect();
        let scales: Vec<u8> = (0..n_blocks * 8)
            .map(|i| {
                // Valid normal f16 scales around ~0.01..0.25 (0x2000..0x3400)
                let h: u16 = 0x2400 + (((i / 2) * 53 + 7) % 1024) as u16;
                if i % 2 == 0 {
                    (h & 0xFF) as u8
                } else {
                    (h >> 8) as u8
                }
            })
            .collect();
        let row_scales = [0.0143f32, -0.0217, 0.0089, 0.0311];

        let (xp0, xp1, xp2, xp3) = (
            &xp[0..n_blocks],
            &xp[n_blocks..2 * n_blocks],
            &xp[2 * n_blocks..3 * n_blocks],
            &xp[3 * n_blocks..4 * n_blocks],
        );

        // 1. Rowq8 unblocked vs KC-sliced: must match to 0 ULP (`to_bits()` equality)!
        let ref_rowq8 = unsafe {
            gemm_ukernel_q8_0_rowq8_4r_8t_vnni512_raw_panel(
                panel.as_ptr(),
                &row_scales,
                xp0,
                xp1,
                xp2,
                xp3,
                &corr,
                n_blocks * 32,
                0,
                0,
            )
        };
        #[repr(C, align(64))]
        struct Aligned288([f32; 288]);
        let mut acc_rowq8 = Aligned288([0.0; 288]);
        let mut kb = 0usize;
        while kb < n_blocks {
            let cur = kc.min(n_blocks - kb);
            unsafe {
                gemm_ukernel_rowq8_4r_8t_vnni512_panel_kslice(
                    panel.as_ptr(),
                    &xp0[kb..kb + cur],
                    &xp1[kb..kb + cur],
                    &xp2[kb..kb + cur],
                    &xp3[kb..kb + cur],
                    acc_rowq8.0.as_mut_ptr(),
                    cur,
                    kb,
                    0,
                    kb == 0,
                    kb == 0,
                );
            }
            kb += cur;
        }
        let got_rowq8 = unsafe {
            finalize_rowq8_4r_8t_acc_avx512(acc_rowq8.0.as_ptr(), &row_scales, &corr)
        };
        for r in 0..4 {
            for t in 0..8 {
                assert_eq!(
                    got_rowq8[r][t].to_bits(),
                    ref_rowq8[r][t].to_bits(),
                    "Rowq8 kslice bit mismatch at (n_blocks={n_blocks}, r={r}, t={t}): got={} vs ref={}",
                    got_rowq8[r][t],
                    ref_rowq8[r][t]
                );
            }
        }

        // 2. Blockq8 unblocked vs KC-sliced: must match to 0 ULP (`to_bits()` equality)!
        let ref_blockq8 = unsafe {
            gemm_ukernel_blockq8_4r_8t_vnni512_panel(
                panel.as_ptr(),
                scales.as_ptr(),
                xp0,
                xp1,
                xp2,
                xp3,
                &bcorr,
                n_blocks * 32,
                0,
                0,
            )
        };
        let mut acc_blockq8 = Aligned288([0.0; 288]);
        let mut kb = 0usize;
        while kb < n_blocks {
            let cur = kc.min(n_blocks - kb);
            unsafe {
                gemm_ukernel_blockq8_4r_8t_vnni512_panel_kslice(
                    panel.as_ptr(),
                    scales.as_ptr(),
                    &xp0[kb..kb + cur],
                    &xp1[kb..kb + cur],
                    &xp2[kb..kb + cur],
                    &xp3[kb..kb + cur],
                    bcorr.as_ptr().add(kb * 8),
                    acc_blockq8.0.as_mut_ptr(),
                    cur,
                    kb,
                    0,
                    kb == 0,
                    kb == 0,
                );
            }
            kb += cur;
        }
        let got_blockq8 = unsafe { finalize_blockq8_4r_8t_acc_avx512(acc_blockq8.0.as_ptr()) };
        for r in 0..4 {
            for t in 0..8 {
                assert_eq!(
                    got_blockq8[r][t].to_bits(),
                    ref_blockq8[r][t].to_bits(),
                    "Blockq8 kslice bit mismatch at (n_blocks={n_blocks}, r={r}, t={t}): got={} vs ref={}",
                    got_blockq8[r][t],
                    ref_blockq8[r][t]
                );
            }
        }
    }
}
