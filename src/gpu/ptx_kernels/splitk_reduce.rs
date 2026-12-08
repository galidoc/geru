// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! PTX emitters for Split-K and Stream-K reduction kernels with fused RMSNorm, pooling, and SwiGLU.

use super::buf::*;
use super::config::*;

/// Deterministic fixed-order Split-K reduction with optional bias, residual add, and fused
/// RMSNorm + symmetric i8 quantization (`N <= 4096` single-pass register-cached path).
pub(super) fn emit_splitk_reduce_rmsnorm_i8(p: &mut PtxBuf, profile_clocks: bool) {
    p.raw(".visible .entry splitk_reduce_rmsnorm_i8(");
    p.raw("    .param .u64 p_partial_ptr,");
    p.raw("    .param .u64 p_bias_ptr,");
    p.raw("    .param .u64 p_x_ptr,");
    p.raw("    .param .u64 p_gamma_ptr,");
    p.raw("    .param .u64 p_out_f32_ptr,");
    p.raw("    .param .u64 p_out_q8_ptr,");
    p.raw("    .param .u32 p_M,");
    p.raw("    .param .u32 p_N,");
    p.raw("    .param .u32 p_split_k,");
    p.raw("    .param .f32 p_eps,");
    if profile_clocks {
        p.raw("    .param .u32 p_flags,");
        p.raw("    .param .u64 p_clock_prof_ptr");
    } else {
        p.raw("    .param .u32 p_flags");
    }
    p.raw(")");
    p.raw("{");
    p.line(".shared .align 4 .f32 smem_warp[8];");
    p.line(".shared .align 4 .f32 smem_scalar[2];");
    p.line(".reg .pred %p<16>;");
    p.line(".reg .pred %p_res, %p_gam, %p_bias, %p_f32, %p_i8sym, %p_i8_row, %p_i8_g128, %p_i8_g32, %p_vec4, %p_in, %p_fast_norm, %p_fwht, %p_fwht_p2, %p_skip_gam;");
    p.line(".reg .u32 %row, %ltid, %warp_id, %lane, %M, %N, %N4, %split_k, %flags, %n_grps, %s, %k, %k4, %r<28>;");
    p.line(".reg .s32 %qs<4>;");
    p.line(".reg .f32 %eps, %sum_sq, %amax_row, %inv_rms, %xc<16>, %f<20>;");
    p.line(".reg .u64 %rd_part, %rd_bias, %rd_x, %rd_gam, %rd_of32, %rd_oq8, %rd_sc, %rd_out_i8, %rd_slice, %rd_row_part, %rd_p, %rd<14>;");
    if profile_clocks {
        emit_clk_decls(p);
    }

    p.line("mov.u32 %row, %ctaid.x;");
    p.line("ld.param.u32 %M, [p_M];");
    p.line("setp.ge.u32 %p0, %row, %M;");
    let exit_lbl = p.next_lbl("skr_exit");
    if profile_clocks {
        p.line("setp.ne.u32 %p_clk, %row, %row;");
    }
    p.line(&format!("@%p0 bra {};", exit_lbl));

    p.line("mov.u32 %ltid, %tid.x;");
    p.line("shr.u32 %warp_id, %ltid, 5;");
    p.line("and.b32 %lane, %ltid, 31;");
    p.line("ld.param.u64 %rd_part, [p_partial_ptr];");
    p.line("ld.param.u64 %rd_bias, [p_bias_ptr];");
    p.line("ld.param.u64 %rd_x, [p_x_ptr];");
    p.line("ld.param.u64 %rd_gam, [p_gamma_ptr];");
    p.line("ld.param.u64 %rd_of32, [p_out_f32_ptr];");
    p.line("ld.param.u64 %rd_oq8, [p_out_q8_ptr];");
    p.line("ld.param.u32 %N, [p_N];");
    p.line("ld.param.u32 %split_k, [p_split_k];");
    p.line("ld.param.f32 %eps, [p_eps];");
    p.line("ld.param.u32 %flags, [p_flags];");
    if profile_clocks {
        emit_clk_init(p);
    }

    p.line("and.b32 %r0, %flags, 1;");
    p.line("setp.ne.u32 %p_res, %r0, 0;");
    p.line("and.b32 %r0, %flags, 4;");
    p.line("setp.ne.u32 %p_f32, %r0, 0;");
    p.line("and.b32 %r0, %flags, 256;");
    p.line("setp.ne.u32 %p_i8sym, %r0, 0;");
    p.line("and.b32 %r0, %flags, 512;");
    p.line("setp.ne.u32 %p_i8_row, %r0, 0;");
    p.line("and.b32 %r0, %flags, 2048;");
    p.line("setp.ne.u32 %p1, %r0, 0;"); // req_g32
    p.line("and.b32 %r0, %flags, 4096;");
    p.line("setp.ne.u32 %p_fwht, %r0, 0;");
    p.line("and.b32 %r0, %flags, 65536;");
    p.line("setp.ne.u32 %p_fwht_p2, %r0, 0;");
    p.line("and.b32 %r0, %flags, 8192;");
    p.line("setp.ne.u32 %p_skip_gam, %r0, 0;");
    p.line("setp.ne.u64 %p_gam, %rd_gam, 0; and.b32 %r0, %flags, 8192; setp.eq.u32 %p0, %r0, 0; and.pred %p_gam, %p_gam, %p0;");
    p.line("setp.ne.u64 %p_bias, %rd_bias, 0;");

    p.line("shr.u32 %N4, %N, 2;");
    p.line("and.b32 %r0, %N, 3;");
    p.line("setp.eq.u32 %p_vec4, %r0, 0;");
    p.line("and.b32 %r0, %N, 31;");
    p.line("setp.eq.u32 %p2, %r0, 0;");
    p.line("and.b32 %r0, %N, 127;");
    p.line("setp.eq.u32 %p3, %r0, 0;");
    p.line("and.pred %p_fwht, %p_fwht, %p3;");
    p.line("and.pred %p_i8_row, %p_i8_row, %p_i8sym;");
    p.line("and.pred %p_i8_row, %p_i8_row, %p2;");
    p.line("not.pred %p8, %p_i8_row;");
    p.line("not.pred %p4, %p1;");
    p.line("and.pred %p_i8_g128, %p_i8sym, %p8;");
    p.line("and.pred %p_i8_g128, %p_i8_g128, %p4;");
    p.line("and.pred %p_i8_g128, %p_i8_g128, %p3;");
    p.line("not.pred %p5, %p_i8_g128;");
    p.line("and.pred %p_i8_g32, %p_i8sym, %p8;");
    p.line("and.pred %p_i8_g32, %p_i8_g32, %p2;");
    p.line("and.pred %p_i8_g32, %p_i8_g32, %p5;");
    p.line("or.pred %p6, %p_i8_g128, %p_i8_g32;");
    p.line("or.pred %p6, %p6, %p_i8_row;");
    p.line("or.pred %p7, %p_gam, %p_skip_gam;");
    p.line("and.pred %p_fast_norm, %p7, %p6;");
    p.line("setp.le.u32 %p7, %N, 4096;");
    p.line("and.pred %p_fast_norm, %p_fast_norm, %p7;");
    p.line("setp.ge.u32 %p5, %N, 256;");
    p.line("and.pred %p5, %p5, %p7;");
    p.line("and.pred %p5, %p5, %p3;");
    p.line("or.pred %p7, %p_i8_row, %p_i8_g128;");
    p.line("and.pred %p_fwht_p2, %p_fwht_p2, %p5;");
    p.line("and.pred %p_fwht_p2, %p_fwht_p2, %p7;");
    p.line("and.pred %p_fwht_p2, %p_fwht_p2, %p_fast_norm;");

    p.line("mul.wide.u32 %rd_slice, %M, %N;");
    p.line("shl.b64 %rd_slice, %rd_slice, 2;");
    p.line("mul.wide.u32 %rd0, %row, %N;");
    p.line("shl.b64 %rd1, %rd0, 2;");
    p.line("add.u64 %rd_row_part, %rd_part, %rd1;");
    p.line("add.u64 %rd_x, %rd_x, %rd1;");
    p.line("add.u64 %rd_of32, %rd_of32, %rd1;");

    // Pure reduction path (!p_fast_norm): fixed-order slice sum + bias + optional residual -> x
    let do_fast_norm = p.next_lbl("skr_fast_norm");
    p.line(&format!("@%p_fast_norm bra {};", do_fast_norm));
    let pure_scl = p.next_lbl("skr_pure_scl");
    p.line(&format!("@!%p_vec4 bra {};", pure_scl));

    p.line("mov.u32 %k4, %ltid;");
    let pv_loop = p.next_lbl("skr_pvl");
    p.lbl(&pv_loop);
    p.line("setp.ge.u32 %p0, %k4, %N4;");
    p.line(&format!("@%p0 bra {};", exit_lbl));
    p.line("mul.wide.u32 %rd0, %k4, 16;");
    p.line("add.u64 %rd_p, %rd_row_part, %rd0;");
    p.line("mov.f32 %f0, 0f00000000;");
    p.line("mov.f32 %f1, 0f00000000;");
    p.line("mov.f32 %f2, 0f00000000;");
    p.line("mov.f32 %f3, 0f00000000;");
    p.line("mov.u32 %s, 0;");
    let pv_sl = p.next_lbl("skr_pvsl");
    let pv_sd = p.next_lbl("skr_pvsd");
    p.lbl(&pv_sl);
    p.line("setp.ge.u32 %p0, %s, %split_k;");
    p.line(&format!("@%p0 bra {};", pv_sd));
    p.line("ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd_p];");
    p.line("add.f32 %f0, %f0, %f4;");
    p.line("add.f32 %f1, %f1, %f5;");
    p.line("add.f32 %f2, %f2, %f6;");
    p.line("add.f32 %f3, %f3, %f7;");
    p.line("add.u64 %rd_p, %rd_p, %rd_slice;");
    p.line("add.u32 %s, %s, 1;");
    p.line(&format!("bra {};", pv_sl));
    p.lbl(&pv_sd);
    let pv_nb = p.next_lbl("skr_pvnb");
    p.line(&format!("@!%p_bias bra {};", pv_nb));
    p.line("add.u64 %rd2, %rd_bias, %rd0;");
    p.line("ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd2];");
    p.line("add.f32 %f0, %f0, %f4;");
    p.line("add.f32 %f1, %f1, %f5;");
    p.line("add.f32 %f2, %f2, %f6;");
    p.line("add.f32 %f3, %f3, %f7;");
    p.lbl(&pv_nb);
    p.line("add.u64 %rd3, %rd_x, %rd0;");
    let pv_nr = p.next_lbl("skr_pvnr");
    p.line(&format!("@!%p_res bra {};", pv_nr));
    p.line("ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd3];");
    p.line("add.f32 %f0, %f0, %f4;");
    p.line("add.f32 %f1, %f1, %f5;");
    p.line("add.f32 %f2, %f2, %f6;");
    p.line("add.f32 %f3, %f3, %f7;");
    p.lbl(&pv_nr);
    p.line("st.global.v4.f32 [%rd3], {%f0, %f1, %f2, %f3};");
    p.line("add.u32 %k4, %k4, 256;");
    p.line(&format!("bra {};", pv_loop));

    // Scalar fallback when N % 4 != 0
    p.lbl(&pure_scl);
    p.line("mov.u32 %k, %ltid;");
    let ps_loop = p.next_lbl("skr_psl");
    p.lbl(&ps_loop);
    p.line("setp.ge.u32 %p0, %k, %N;");
    p.line(&format!("@%p0 bra {};", exit_lbl));
    p.line("mul.wide.u32 %rd0, %k, 4;");
    p.line("add.u64 %rd_p, %rd_row_part, %rd0;");
    p.line("mov.f32 %f0, 0f00000000;");
    p.line("mov.u32 %s, 0;");
    let ps_sl = p.next_lbl("skr_pssl");
    let ps_sd = p.next_lbl("skr_pssd");
    p.lbl(&ps_sl);
    p.line("setp.ge.u32 %p0, %s, %split_k;");
    p.line(&format!("@%p0 bra {};", ps_sd));
    p.line("ld.global.nc.f32 %f4, [%rd_p];");
    p.line("add.f32 %f0, %f0, %f4;");
    p.line("add.u64 %rd_p, %rd_p, %rd_slice;");
    p.line("add.u32 %s, %s, 1;");
    p.line(&format!("bra {};", ps_sl));
    p.lbl(&ps_sd);
    let ps_nb = p.next_lbl("skr_psnb");
    p.line(&format!("@!%p_bias bra {};", ps_nb));
    p.line("add.u64 %rd2, %rd_bias, %rd0;");
    p.line("ld.global.nc.f32 %f4, [%rd2];");
    p.line("add.f32 %f0, %f0, %f4;");
    p.lbl(&ps_nb);
    p.line("add.u64 %rd3, %rd_x, %rd0;");
    let ps_nr = p.next_lbl("skr_psnr");
    p.line(&format!("@!%p_res bra {};", ps_nr));
    p.line("ld.global.f32 %f4, [%rd3];");
    p.line("add.f32 %f0, %f0, %f4;");
    p.lbl(&ps_nr);
    p.line("st.global.f32 [%rd3], %f0;");
    p.line("add.u32 %k, %k, 256;");
    p.line(&format!("bra {};", ps_loop));

    // Fused fast path: deterministic slice sum + bias + residual + RMSNorm + i8_g128/i8_g32/i8_row
    p.lbl(&do_fast_norm);
    p.line("mov.f32 %sum_sq, 0f00000000;");
    let fn_chk_sk2 = p.next_lbl("skr_fn_chk_sk2");
    let sk4_nb = p.next_lbl("skr_sk4_nb");
    let sk4_nr = p.next_lbl("skr_sk4_nr");
    let fn_mc_sk2 = p.next_lbl("skr_fn_mc_sk2");
    let fn_gen = p.next_lbl("skr_fn_gen");
    let fn_p1_done = p.next_lbl("skr_fn_p1_done");

    p.line("setp.eq.u32 %p1, %split_k, 4; setp.le.u32 %p2, %N4, 256; and.pred %p1, %p1, %p2;");
    p.line(&format!("@!%p1 bra {};", fn_chk_sk2));
    p.line("setp.lt.u32 %p10, %ltid, %N4;");
    p.line(&format!("@!%p10 bra {};", fn_p1_done));
    p.line("mul.wide.u32 %rd0, %ltid, 16; add.u64 %rd_p, %rd_row_part, %rd0;");
    p.line("add.u64 %rd1, %rd_p, %rd_slice; add.u64 %rd2, %rd1, %rd_slice; add.u64 %rd3, %rd2, %rd_slice;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("ld.global.nc.v4.f32 {%xc0, %xc1, %xc2, %xc3}, [%rd_p];");
    p.line("ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd1];");
    p.line("ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd2];");
    p.line("ld.global.nc.v4.f32 {%f8, %f9, %f10, %f11}, [%rd3];");
    p.line("add.u64 %rd4, %rd_bias, %rd0; add.u64 %rd5, %rd_x, %rd0;");
    p.line("@%p_bias ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd4];");
    p.line("@%p_res ld.global.v4.f32 {%xc4, %xc5, %xc6, %xc7}, [%rd5];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%xc0".to_string(), "%f11".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    for i in 0..4usize {
        p.line(&format!("add.f32 %xc{0}, %xc{0}, %f{0};", i));
        p.line(&format!("add.f32 %xc{0}, %xc{0}, %f{1};", i, 4 + i));
        p.line(&format!("add.f32 %xc{0}, %xc{0}, %f{1};", i, 8 + i));
    }
    p.line(&format!("@!%p_bias bra {};", sk4_nb));
    for i in 0..4usize {
        p.line(&format!("add.f32 %xc{0}, %xc{0}, %f{1};", i, 12 + i));
    }
    p.lbl(&sk4_nb);
    p.line(&format!("@!%p_res bra {};", sk4_nr));
    for i in 0..4usize {
        p.line(&format!("add.f32 %xc{0}, %xc{0}, %xc{1};", i, 4 + i));
    }
    p.line("st.global.v4.f32 [%rd5], {%xc0, %xc1, %xc2, %xc3};");
    p.lbl(&sk4_nr);
    for i in 0..4usize {
        p.line(&format!("fma.rn.f32 %sum_sq, %xc{0}, %xc{0}, %sum_sq;", i));
    }
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.line(&format!("bra {};", fn_p1_done));

    p.lbl(&fn_chk_sk2);
    p.line("setp.eq.u32 %p1, %split_k, 2;");
    p.line(&format!("@!%p1 bra {};", fn_gen));
    p.lbl(&fn_mc_sk2);
    p.line("setp.lt.u32 %p10, %ltid, %N4;");
    p.line("add.u32 %r0, %ltid, 256; setp.lt.u32 %p11, %r0, %N4;");
    p.line("add.u32 %r0, %ltid, 512; setp.lt.u32 %p12, %r0, %N4;");
    p.line("add.u32 %r0, %ltid, 768; setp.lt.u32 %p13, %r0, %N4;");
    p.line("mul.wide.u32 %rd0, %ltid, 16;");
    p.line("add.u64 %rd_p, %rd_row_part, %rd0;");
    p.line("add.u64 %rd1, %rd_p, %rd_slice;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("@%p10 ld.global.nc.v4.f32 {%xc0, %xc1, %xc2, %xc3}, [%rd_p];");
    p.line("@%p11 ld.global.nc.v4.f32 {%xc4, %xc5, %xc6, %xc7}, [%rd_p+4096];");
    p.line("@%p12 ld.global.nc.v4.f32 {%xc8, %xc9, %xc10, %xc11}, [%rd_p+8192];");
    p.line("@%p13 ld.global.nc.v4.f32 {%xc12, %xc13, %xc14, %xc15}, [%rd_p+12288];");
    p.line("@%p10 ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd1];");
    p.line("@%p11 ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd1+4096];");
    p.line("@%p12 ld.global.nc.v4.f32 {%f8, %f9, %f10, %f11}, [%rd1+8192];");
    p.line("@%p13 ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd1+12288];");
    if profile_clocks {
        p.line("@!%p10 mov.f32 %xc0, 0f00000000;");
        p.line("@!%p10 mov.f32 %f3, 0f00000000;");
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%xc0".to_string(), "%f3".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    for c in 0..4usize {
        for i in 0..4usize {
            p.line(&format!("@%p{} add.f32 %xc{}, %xc{}, %f{};", 10 + c, c * 4 + i, c * 4 + i, c * 4 + i));
        }
    }
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    let mc_nb = p.next_lbl("skr_mc_nb");
    p.line(&format!("@!%p_bias bra {};", mc_nb));
    p.line("add.u64 %rd2, %rd_bias, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("@%p10 ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd2];");
    p.line("@%p11 ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd2+4096];");
    p.line("@%p12 ld.global.nc.v4.f32 {%f8, %f9, %f10, %f11}, [%rd2+8192];");
    p.line("@%p13 ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd2+12288];");
    if profile_clocks {
        p.line("@!%p10 mov.f32 %f0, 0f00000000;");
        p.line("@!%p10 mov.f32 %f3, 0f00000000;");
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f0".to_string(), "%f3".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    for c in 0..4usize {
        for i in 0..4usize {
            p.line(&format!("@%p{} add.f32 %xc{}, %xc{}, %f{};", 10 + c, c * 4 + i, c * 4 + i, c * 4 + i));
        }
    }
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.lbl(&mc_nb);
    let mc_nr = p.next_lbl("skr_mc_nr");
    p.line(&format!("@!%p_res bra {};", mc_nr));
    p.line("add.u64 %rd3, %rd_x, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("@%p10 ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3];");
    p.line("@%p11 ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd3+4096];");
    p.line("@%p12 ld.global.v4.f32 {%f8, %f9, %f10, %f11}, [%rd3+8192];");
    p.line("@%p13 ld.global.v4.f32 {%f12, %f13, %f14, %f15}, [%rd3+12288];");
    if profile_clocks {
        p.line("@!%p10 mov.f32 %f0, 0f00000000;");
        p.line("@!%p10 mov.f32 %f3, 0f00000000;");
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f0".to_string(), "%f3".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    for c in 0..4usize {
        for i in 0..4usize {
            p.line(&format!("@%p{} add.f32 %xc{}, %xc{}, %f{};", 10 + c, c * 4 + i, c * 4 + i, c * 4 + i));
        }
    }
    p.line("@%p10 st.global.v4.f32 [%rd3], {%xc0, %xc1, %xc2, %xc3};");
    p.line("@%p11 st.global.v4.f32 [%rd3+4096], {%xc4, %xc5, %xc6, %xc7};");
    p.line("@%p12 st.global.v4.f32 [%rd3+8192], {%xc8, %xc9, %xc10, %xc11};");
    p.line("@%p13 st.global.v4.f32 [%rd3+12288], {%xc12, %xc13, %xc14, %xc15};");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.lbl(&mc_nr);
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    for c in 0..4usize {
        for i in 0..4usize {
            p.line(&format!("@%p{} fma.rn.f32 %sum_sq, %xc{}, %xc{}, %sum_sq;", 10 + c, c * 4 + i, c * 4 + i));
        }
    }
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.line(&format!("bra {};", fn_p1_done));

    p.lbl(&fn_gen);
    for c in 0..4usize {
        let fn_sk = p.next_lbl(&format!("skr_fn_sk_{}", c));
        let fn_sl = p.next_lbl(&format!("skr_fn_sl_{}", c));
        let fn_sd = p.next_lbl(&format!("skr_fn_sd_{}", c));
        let fn_nb = p.next_lbl(&format!("skr_fn_nb_{}", c));
        let fn_nr = p.next_lbl(&format!("skr_fn_nr_{}", c));
        if c == 0 {
            p.line("mov.u32 %k4, %ltid;");
        } else {
            p.line(&format!("add.u32 %k4, %ltid, {};", c * 256));
        }
        p.line("setp.lt.u32 %p0, %k4, %N4;");
        p.line(&format!("@!%p0 bra {};", fn_sk));
        p.line("mul.wide.u32 %rd0, %k4, 16;");
        p.line("add.u64 %rd_p, %rd_row_part, %rd0;");
        p.line(&format!("mov.f32 %xc{}, 0f00000000;", c * 4));
        p.line(&format!("mov.f32 %xc{}, 0f00000000;", c * 4 + 1));
        p.line(&format!("mov.f32 %xc{}, 0f00000000;", c * 4 + 2));
        p.line(&format!("mov.f32 %xc{}, 0f00000000;", c * 4 + 3));
        p.line("mov.u32 %s, 0;");
        p.lbl(&fn_sl);
        p.line("setp.ge.u32 %p0, %s, %split_k;");
        p.line(&format!("@%p0 bra {};", fn_sd));
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.line("ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd_p];");
        if profile_clocks {
            emit_clk_end_b32(
                p,
                "%clk_t1",
                "%clk_t0",
                "%clk_gmem",
                &["%f4".to_string(), "%f7".to_string()],
            );
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        for i in 0..4 {
            p.line(&format!("add.f32 %xc{}, %xc{}, %f{};", c * 4 + i, c * 4 + i, 4 + i));
        }
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        }
        p.line("add.u64 %rd_p, %rd_p, %rd_slice;");
        p.line("add.u32 %s, %s, 1;");
        p.line(&format!("bra {};", fn_sl));
        p.lbl(&fn_sd);
        p.line(&format!("@!%p_bias bra {};", fn_nb));
        p.line("add.u64 %rd2, %rd_bias, %rd0;");
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.line("ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd2];");
        if profile_clocks {
            emit_clk_end_b32(
                p,
                "%clk_t1",
                "%clk_t0",
                "%clk_gmem",
                &["%f4".to_string(), "%f7".to_string()],
            );
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        for i in 0..4 {
            p.line(&format!("add.f32 %xc{}, %xc{}, %f{};", c * 4 + i, c * 4 + i, 4 + i));
        }
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        }
        p.lbl(&fn_nb);
        p.line(&format!("@!%p_res bra {};", fn_nr));
        p.line("add.u64 %rd3, %rd_x, %rd0;");
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.line("ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd3];");
        if profile_clocks {
            emit_clk_end_b32(
                p,
                "%clk_t1",
                "%clk_t0",
                "%clk_gmem",
                &["%f4".to_string(), "%f7".to_string()],
            );
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        for i in 0..4 {
            p.line(&format!("add.f32 %xc{}, %xc{}, %f{};", c * 4 + i, c * 4 + i, 4 + i));
        }
        p.line(&format!(
            "st.global.v4.f32 [%rd3], {{%xc{}, %xc{}, %xc{}, %xc{}}};",
            c * 4,
            c * 4 + 1,
            c * 4 + 2,
            c * 4 + 3
        ));
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        }
        p.lbl(&fn_nr);
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        for i in 0..4 {
            p.line(&format!("fma.rn.f32 %sum_sq, %xc{}, %xc{}, %sum_sq;", c * 4 + i, c * 4 + i));
        }
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        }
        p.lbl(&fn_sk);
    }
    p.lbl(&fn_p1_done);

    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.emit_warp_reduce_f32("%sum_sq", "%f10", "add.f32", 16);
    p.line("setp.eq.u32 %p0, %lane, 0;");
    p.line("mov.u64 %rd0, smem_warp;");
    p.line("mul.wide.u32 %rd3, %warp_id, 4;");
    p.line("add.u64 %rd0, %rd0, %rd3;");
    p.line("@%p0 st.shared.f32 [%rd0], %sum_sq;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_smem");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("bar.sync 0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("setp.eq.u32 %p0, %ltid, 0;");
    let fn_t0 = p.next_lbl("skr_fn_t0");
    p.line(&format!("@!%p0 bra {};", fn_t0));
    p.line("mov.f32 %f0, 0f00000000;");
    p.line("mov.u64 %rd0, smem_warp;");
    for w in 0..8 {
        p.line(&format!("ld.shared.f32 %f2, [%rd0+{}];", w * 4));
        p.line("add.f32 %f0, %f0, %f2;");
    }
    p.line("cvt.rn.f32.u32 %f2, %N;");
    p.line("div.rn.f32 %f0, %f0, %f2;");
    p.line("add.f32 %f0, %f0, %eps;");
    p.line("sqrt.rn.f32 %f0, %f0;");
    p.line("div.rn.f32 %f0, 0f3F800000, %f0;");
    p.line("mov.u64 %rd0, smem_scalar;");
    p.line("st.shared.f32 [%rd0], %f0;");
    p.lbl(&fn_t0);
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("bar.sync 0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("mov.u64 %rd0, smem_scalar;");
    p.line("ld.shared.f32 %inv_rms, [%rd0];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_smem", &["%inv_rms".to_string()]);
    }
    let fast_row_lbl = p.next_lbl("skr_fast_row");
    p.line(&format!("@%p_i8_row bra {};", fast_row_lbl));

    p.line("mul.wide.u32 %rd0, %M, %N;");
    p.line("add.u64 %rd0, %rd0, 255;");
    p.line("and.b64 %rd0, %rd0, -256;");
    p.line("add.u64 %rd_sc, %rd_oq8, %rd0;");
    p.line("mul.wide.u32 %rd0, %row, %N;");
    p.line("add.u64 %rd_out_i8, %rd_oq8, %rd0;");
    p.line("shr.u32 %r0, %N, 7;");
    p.line("shr.u32 %r1, %N, 5;");
    p.line("selp.u32 %n_grps, %r0, %r1, %p_i8_g128;");
    p.line("mul.wide.u32 %rd0, %row, %n_grps;");
    p.line("shl.b64 %rd0, %rd0, 2;");
    p.line("add.u64 %rd_sc, %rd_sc, %rd0;");
    let skr_g128_p2 = p.next_lbl("skr_g128_p2");
    p.line(&format!("@%p_fwht_p2 bra {};", skr_g128_p2));

    for c in 0..4usize {
        if c > 0 {
            p.line(&format!("setp.ge.u32 %p0, {}, %N4;", c * 256));
            p.line(&format!("@%p0 bra {};", exit_lbl));
        }
        let p2_ld = p.next_lbl(&format!("skr_p2_ld_{}", c));
        let p2_sgam = p.next_lbl(&format!("skr_p2_sg_{}", c));
        let p2_sfw = p.next_lbl(&format!("skr_p2_sfw_{}", c));
        let p2_of = p.next_lbl(&format!("skr_p2_of_{}", c));
        let p2_no128 = p.next_lbl(&format!("skr_p2_n128_{}", c));
        let p2_rdo = p.next_lbl(&format!("skr_p2_rdo_{}", c));
        let p2_st = p.next_lbl(&format!("skr_p2_st_{}", c));
        let p2_sc = p.next_lbl(&format!("skr_p2_sc_{}", c));
        if c == 0 {
            p.line("mov.u32 %k4, %ltid;");
        } else {
            p.line(&format!("add.u32 %k4, %ltid, {};", c * 256));
        }
        p.line("setp.lt.u32 %p_in, %k4, %N4;");
        p.line("mov.f32 %f0, 0f00000000;");
        p.line("mov.f32 %f1, 0f00000000;");
        p.line("mov.f32 %f2, 0f00000000;");
        p.line("mov.f32 %f3, 0f00000000;");
        p.line(&format!("@!%p_in bra {};", p2_ld));
        p.line("mul.wide.u32 %rd0, %k4, 16;");
        for idx in 0..4 {
            p.line(&format!("mul.f32 %f{}, %xc{}, %inv_rms;", idx, c * 4 + idx));
        }
        p.line(&format!("@%p_skip_gam bra {};", p2_sgam));
        p.line("add.u64 %rd4, %rd_gam, %rd0;");
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.line("ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];");
        if profile_clocks {
            emit_clk_end_b32(
                p,
                "%clk_t1",
                "%clk_t0",
                "%clk_gmem",
                &["%f4".to_string(), "%f7".to_string()],
            );
        }
        for idx in 0..4 {
            p.line(&format!("mul.f32 %f{}, %f{}, %f{};", idx, idx, 4 + idx));
        }
        p.lbl(&p2_sgam);
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        // Invariant: `out_f32` ALWAYS holds unrotated normalized F32 while `out_i8` holds FWHT-rotated INT8.
        p.line("and.pred %p0, %p_f32, %p_in;");
        p.line(&format!("@!%p0 bra {};", p2_of));
        p.line("add.u64 %rd4, %rd_of32, %rd0;");
        p.line("st.global.v4.f32 [%rd4], {%f0, %f1, %f2, %f3};");
        p.lbl(&p2_of);
        p.line(&format!("@!%p_fwht bra {};", p2_sfw));
        p.emit_fwht_128_4f("%f0", "%f1", "%f2", "%f3", "%lane", "%f16", "%f17", "%f18", "%r15", "%p10");
        p.lbl(&p2_sfw);
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        }
        p.lbl(&p2_ld);

        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        for idx in 0..4 {
            p.line(&format!("abs.f32 %f{}, %f{};", 8 + idx, idx));
        }
        p.line("max.f32 %f8, %f8, %f9;");
        p.line("max.f32 %f10, %f10, %f11;");
        p.line("max.f32 %f8, %f8, %f10;");
        p.line(&format!("@!%p_i8_g128 bra {};", p2_no128));
        p.emit_warp_reduce_f32("%f8", "%f9", "max.f32", 16);
        p.line(&format!("bra {};", p2_rdo));
        p.lbl(&p2_no128);
        p.emit_warp_reduce_f32("%f8", "%f9", "max.f32", 4);
        p.lbl(&p2_rdo);

        p.line("div.rn.f32 %f9, %f8, 0f42FE0000;");
        p.line("setp.gt.f32 %p0, %f8, 0f00000000;");
        p.line("div.rn.f32 %f10, 0f42FE0000, %f8;");
        p.line("selp.f32 %f10, %f10, 0f00000000, %p0;");
        for idx in 0..4 {
            p.line(&format!("mul.f32 %f11, %f{}, %f10;", idx));
            p.emit_round_i8(&format!("%qs{}", idx), "%f11", "%f12", "%f13", "%p0");
        }
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.line(&format!("@!%p_in bra {};", p2_st));
        p.line("and.b32 %r8, %qs0, 255;");
        p.line("bfi.b32 %r8, %qs1, %r8, 8, 8;");
        p.line("bfi.b32 %r8, %qs2, %r8, 16, 8;");
        p.line("bfi.b32 %r8, %qs3, %r8, 24, 8;");
        p.line("mul.wide.u32 %rd0, %k4, 4;");
        p.line("add.u64 %rd0, %rd_out_i8, %rd0;");
        p.line("st.global.u32 [%rd0], %r8;");

        p.line("setp.eq.u32 %p0, %lane, 0;");
        p.line("and.b32 %r9, %lane, 7;");
        p.line("setp.eq.u32 %p1, %r9, 0;");
        p.line("and.pred %p2, %p0, %p_i8_g128;");
        p.line("not.pred %p3, %p_i8_g128;");
        p.line("and.pred %p3, %p1, %p3;");
        p.line("or.pred %p0, %p2, %p3;");
        p.line(&format!("@!%p0 bra {};", p2_sc));
        p.line(&format!("add.u32 %r10, %warp_id, {};", c * 8));
        p.line("shr.u32 %r11, %k4, 3;");
        p.line("selp.u32 %r10, %r10, %r11, %p_i8_g128;");
        p.line("mul.wide.u32 %rd0, %r10, 4;");
        p.line("add.u64 %rd0, %rd_sc, %rd0;");
        p.line("st.global.f32 [%rd0], %f9;");
        p.lbl(&p2_sc);
        p.lbl(&p2_st);
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
        }
    }
    p.line(&format!("bra {};", exit_lbl));

    p.lbl(&skr_g128_p2);
    p.line("shr.u32 %r21, %N, 7;");
    for c in 0..4usize {
        let sk_fg = p.next_lbl(&format!("skr_fgp2_sk_{}", c));
        let sk_of32 = p.next_lbl(&format!("skr_fgp2_of32_{}", c));
        let sk_gam = p.next_lbl(&format!("skr_fgp2_sg_{}", c));
        let sk_fw = p.next_lbl(&format!("skr_fgp2_sf_{}", c));
        if c == 0 {
            p.line("mov.u32 %k4, %ltid;");
        } else {
            p.line(&format!("add.u32 %k4, %ltid, {};", c * 256));
        }
        p.line("setp.lt.u32 %p14, %k4, %N4;");
        p.line(&format!("@!%p14 bra {};", sk_fg));
        p.line("mul.wide.u32 %rd0, %k4, 16;");
        for idx in 0..4 {
            p.line(&format!("mul.f32 %f{}, %xc{}, %inv_rms;", idx, c * 4 + idx));
        }
        p.line(&format!("@%p_skip_gam bra {};", sk_gam));
        p.line("add.u64 %rd4, %rd_gam, %rd0;");
        p.line("ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];");
        for idx in 0..4 {
            p.line(&format!("mul.f32 %f{}, %f{}, %f{};", idx, idx, 4 + idx));
        }
        p.lbl(&sk_gam);
        p.line(&format!("@!%p_f32 bra {};", sk_of32));
        p.line("add.u64 %rd4, %rd_of32, %rd0;");
        p.line("st.global.v4.f32 [%rd4], {%f0, %f1, %f2, %f3};");
        p.lbl(&sk_of32);
        p.line(&format!("@!%p_fwht bra {};", sk_fw));
        p.emit_fwht_128_4f("%f0", "%f1", "%f2", "%f3", "%lane", "%f16", "%f17", "%f18", "%r15", "%p10");
        p.lbl(&sk_fw);
        p.lbl(&sk_fg);
        p.emit_rot128_scatter_v4(
            c,
            "%r25",
            "%N4",
            "%r21",
            ["%f0", "%f1", "%f2", "%f3"],
            "%r22",
            "%r23",
            "%r24",
            "%p14",
            "%rd12",
            "%rd13",
        );
    }
    p.line("bar.sync 0;");
    for c in 0..4usize {
        let sk_gg = p.next_lbl(&format!("skr_gg128_sk_{}", c));
        let sk_gsc = p.next_lbl(&format!("skr_gg128_sc_{}", c));
        p.emit_rot128_gather_v4_and_fwht(
            c,
            "%k4",
            "%N4",
            ["%f0", "%f1", "%f2", "%f3"],
            "%r23",
            "%r24",
            "%p14",
            "%rd12",
            "%rd13",
            "%r15",
            "%p10",
            &sk_gg,
        );
        for idx in 0..4 {
            p.line(&format!("abs.f32 %f{}, %f{};", 8 + idx, idx));
        }
        p.line("max.f32 %f8, %f8, %f9;");
        p.line("max.f32 %f10, %f10, %f11;");
        p.line("max.f32 %f8, %f8, %f10;");
        p.emit_warp_reduce_f32("%f8", "%f9", "max.f32", 16);
        p.line("div.rn.f32 %f9, %f8, 0f42FE0000;");
        p.line("setp.gt.f32 %p0, %f8, 0f00000000;");
        p.line("div.rn.f32 %f10, 0f42FE0000, %f8;");
        p.line("selp.f32 %f10, %f10, 0f00000000, %p0;");
        for idx in 0..4 {
            p.line(&format!("mul.f32 %f11, %f{}, %f10;", idx));
            p.emit_round_i8(&format!("%qs{}", idx), "%f11", "%f12", "%f13", "%p0");
        }
        p.line("and.b32 %r12, %qs0, 255;");
        p.line("bfi.b32 %r12, %qs1, %r12, 8, 8;");
        p.line("bfi.b32 %r12, %qs2, %r12, 16, 8;");
        p.line("bfi.b32 %r12, %qs3, %r12, 24, 8;");
        p.line("mul.wide.u32 %rd0, %k4, 4;");
        p.line("add.u64 %rd0, %rd_out_i8, %rd0;");
        p.line("st.global.u32 [%rd0], %r12;");
        p.line("setp.eq.u32 %p0, %lane, 0;");
        p.line(&format!("@!%p0 bra {};", sk_gsc));
        p.line(&format!("add.u32 %r10, %warp_id, {};", c * 8));
        p.line("mul.wide.u32 %rd0, %r10, 4;");
        p.line("add.u64 %rd0, %rd_sc, %rd0;");
        p.line("st.global.f32 [%rd0], %f9;");
        p.lbl(&sk_gsc);
        p.lbl(&sk_gg);
    }
    p.line(&format!("bra {};", exit_lbl));

    // Register-cached single-pass normalization + CTA amax_row reduction + i8_per_row quantization (`flags & 512`)
    p.lbl(&fast_row_lbl);
    p.line("mov.f32 %amax_row, 0f00000000;");
    let fr_p1_done = p.next_lbl("skr_fr_p1_done");
    for c in 0..4usize {
        if c > 0 {
            p.line(&format!("setp.ge.u32 %p0, {}, %N4;", c * 256));
            p.line(&format!("@%p0 bra {};", fr_p1_done));
        }
        let sk_c = p.next_lbl(&format!("skr_fr_skc_{}", c));
        let sk_gam = p.next_lbl(&format!("skr_fr_sg_{}", c));
        let sk_of32 = p.next_lbl(&format!("skr_fr_of32_{}", c));
        let sk_fw = p.next_lbl(&format!("skr_fr_fw_{}", c));
        if c == 0 {
            p.line("mov.u32 %k4, %ltid;");
        } else {
            p.line(&format!("add.u32 %k4, %ltid, {};", c * 256));
        }
        p.line("setp.lt.u32 %p0, %k4, %N4;");
        p.line(&format!("@!%p0 bra {};", sk_c));
        p.line("mul.wide.u32 %rd0, %k4, 16;");
        for idx in 0..4usize {
            p.line(&format!("mul.f32 %xc{}, %xc{}, %inv_rms;", c * 4 + idx, c * 4 + idx));
        }
        p.line(&format!("@%p_skip_gam bra {};", sk_gam));
        p.line("add.u64 %rd4, %rd_gam, %rd0;");
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.line("ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];");
        if profile_clocks {
            emit_clk_end_b32(
                p,
                "%clk_t1",
                "%clk_t0",
                "%clk_gmem",
                &["%f4".to_string(), "%f7".to_string()],
            );
        }
        for idx in 0..4usize {
            p.line(&format!("mul.f32 %xc{}, %xc{}, %f{};", c * 4 + idx, c * 4 + idx, 4 + idx));
        }
        p.lbl(&sk_gam);
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.line(&format!("@!%p_f32 bra {};", sk_of32));
        p.line("add.u64 %rd4, %rd_of32, %rd0;");
        p.line(&format!(
            "st.global.v4.f32 [%rd4], {{%xc{}, %xc{}, %xc{}, %xc{}}};",
            c * 4,
            c * 4 + 1,
            c * 4 + 2,
            c * 4 + 3
        ));
        p.lbl(&sk_of32);
        p.line(&format!("@!%p_fwht bra {};", sk_fw));
        p.emit_fwht_128_4f(
            &format!("%xc{}", c * 4),
            &format!("%xc{}", c * 4 + 1),
            &format!("%xc{}", c * 4 + 2),
            &format!("%xc{}", c * 4 + 3),
            "%lane",
            "%f16",
            "%f17",
            "%f18",
            "%r15",
            "%p10",
        );
        p.lbl(&sk_fw);
        for idx in 0..4usize {
            p.line(&format!("abs.f32 %f{}, %xc{};", 8 + idx, c * 4 + idx));
        }
        p.line("max.f32 %f8, %f8, %f9;");
        p.line("max.f32 %f10, %f10, %f11;");
        p.line("max.f32 %f8, %f8, %f10;");
        p.line("max.f32 %amax_row, %amax_row, %f8;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        }
        p.lbl(&sk_c);
    }
    p.lbl(&fr_p1_done);

    let fr_skip_p2 = p.next_lbl("skr_fr_skip_p2");
    p.line(&format!("@!%p_fwht_p2 bra {};", fr_skip_p2));
    p.line("shr.u32 %r21, %N, 7;");
    for c in 0..4usize {
        p.emit_rot128_scatter_v4(
            c,
            "%r25",
            "%N4",
            "%r21",
            [
                &format!("%xc{}", c * 4),
                &format!("%xc{}", c * 4 + 1),
                &format!("%xc{}", c * 4 + 2),
                &format!("%xc{}", c * 4 + 3),
            ],
            "%r22",
            "%r23",
            "%r24",
            "%p14",
            "%rd12",
            "%rd13",
        );
    }
    p.line("bar.sync 0;");
    p.line("mov.f32 %amax_row, 0f00000000;");
    for c in 0..4usize {
        let sk_frg = p.next_lbl(&format!("skr_fr_g2_{}", c));
        p.emit_rot128_gather_v4_and_fwht(
            c,
            "%r25",
            "%N4",
            [
                &format!("%xc{}", c * 4),
                &format!("%xc{}", c * 4 + 1),
                &format!("%xc{}", c * 4 + 2),
                &format!("%xc{}", c * 4 + 3),
            ],
            "%r23",
            "%r24",
            "%p14",
            "%rd12",
            "%rd13",
            "%r15",
            "%p10",
            &sk_frg,
        );
        for idx in 0..4usize {
            p.line(&format!("abs.f32 %f{}, %xc{};", 8 + idx, c * 4 + idx));
        }
        p.line("max.f32 %f8, %f8, %f9;");
        p.line("max.f32 %f10, %f10, %f11;");
        p.line("max.f32 %f8, %f8, %f10;");
        p.line("max.f32 %amax_row, %amax_row, %f8;");
        p.lbl(&sk_frg);
    }
    p.lbl(&fr_skip_p2);

    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.emit_warp_reduce_f32("%amax_row", "%f10", "max.f32", 16);
    p.line("setp.eq.u32 %p0, %lane, 0;");
    p.line("mov.u64 %rd0, smem_warp;");
    p.line("mul.wide.u32 %rd3, %warp_id, 4;");
    p.line("add.u64 %rd0, %rd0, %rd3;");
    p.line("@%p0 st.shared.f32 [%rd0], %amax_row;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_smem");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("bar.sync 0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("setp.eq.u32 %p0, %ltid, 0;");
    let fr_skip_t0 = p.next_lbl("skr_fr_t0");
    p.line(&format!("@!%p0 bra {};", fr_skip_t0));
    p.line("mov.f32 %f1, 0f00000000;");
    p.line("mov.u64 %rd0, smem_warp;");
    for w in 0..8 {
        p.line(&format!("ld.shared.f32 %f3, [%rd0+{}];", w * 4));
        p.line("max.f32 %f1, %f1, %f3;");
    }
    p.line("mov.u64 %rd0, smem_scalar;");
    p.line("st.shared.f32 [%rd0+4], %f1;");
    p.lbl(&fr_skip_t0);
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("bar.sync 0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("mov.u64 %rd0, smem_scalar;");
    p.line("ld.shared.f32 %amax_row, [%rd0+4];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_smem", &["%amax_row".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }

    p.line("mul.wide.u32 %rd0, %M, %N;");
    p.line("add.u64 %rd0, %rd0, 255;");
    p.line("and.b64 %rd0, %rd0, -256;");
    p.line("add.u64 %rd_sc, %rd_oq8, %rd0;");
    p.line("mul.wide.u32 %rd0, %row, %N;");
    p.line("add.u64 %rd_out_i8, %rd_oq8, %rd0;");
    p.line("div.rn.f32 %f14, %amax_row, 0f42FE0000;");
    p.line("setp.gt.f32 %p0, %amax_row, 0f00000000;");
    p.line("div.rn.f32 %f15, 0f42FE0000, %amax_row;");
    p.line("selp.f32 %f15, %f15, 0f00000000, %p0;");
    p.line("setp.eq.u32 %p0, %ltid, 0;");
    let fr_nosc = p.next_lbl("skr_fr_nosc");
    p.line(&format!("@!%p0 bra {};", fr_nosc));
    p.line("mul.wide.u32 %rd0, %row, 4;");
    p.line("add.u64 %rd0, %rd_sc, %rd0;");
    p.line("st.global.f32 [%rd0], %f14;");
    p.lbl(&fr_nosc);
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }

    for c in 0..4usize {
        if c == 0 {
            p.line("mov.u32 %k4, %ltid;");
        } else {
            p.line(&format!("add.u32 %k4, %ltid, {};", c * 256));
        }
        p.line("setp.ge.u32 %p0, %k4, %N4;");
        p.line(&format!("@%p0 bra {};", exit_lbl));
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        for idx in 0..4usize {
            p.line(&format!("mul.f32 %f11, %xc{}, %f15;", c * 4 + idx));
            p.emit_round_i8(&format!("%qs{}", idx), "%f11", "%f12", "%f13", "%p0");
        }
        p.line("and.b32 %r8, %qs0, 255;");
        p.line("bfi.b32 %r8, %qs1, %r8, 8, 8;");
        p.line("bfi.b32 %r8, %qs2, %r8, 16, 8;");
        p.line("bfi.b32 %r8, %qs3, %r8, 24, 8;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.line("mul.wide.u32 %rd0, %k4, 4;");
        p.line("add.u64 %rd0, %rd_out_i8, %rd0;");
        p.line("st.global.u32 [%rd0], %r8;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
        }
    }

    p.lbl(&exit_lbl);
    if profile_clocks {
        emit_clk_flush(p, 8);
    }
    p.line("ret;");
    p.raw("}\n");
}

/// Emits `splitk_reduce_pool_norm_l2`: fuses `L-1` (`M = 1`, `D <= 4096`, `D % 4 == 0`)
/// Split-K reduction + residual add + optional final `output_norm` RMSNorm + MRL truncation + L2 normalize
/// directly in registers (`%xc<16>`), eliminating intermediate `x_active_ptr` write/read & `pool_norm_l2` launch.
pub(super) fn emit_splitk_reduce_pool_norm_l2(p: &mut PtxBuf, profile_clocks: bool) {
    p.raw(".visible .entry splitk_reduce_pool_norm_l2(");
    p.raw("    .param .u64 p_partial_ptr,");
    p.raw("    .param .u64 p_res_ptr,");
    p.raw("    .param .u64 p_gamma_ptr,");
    p.raw("    .param .u64 p_out_ptr,");
    p.raw("    .param .u32 p_D,");
    p.raw("    .param .u32 p_d_mrl,");
    p.raw("    .param .u32 p_split_k,");
    p.raw("    .param .f32 p_eps,");
    if profile_clocks {
        p.raw("    .param .u32 p_flags,");
        p.raw("    .param .u64 p_clock_prof_ptr");
    } else {
        p.raw("    .param .u32 p_flags");
    }
    p.raw(")");
    p.raw("{");
    p.line(".shared .align 4 .f32 smem_warp[8];");
    p.line(".shared .align 4 .f32 smem_scalar;");
    p.line(".reg .pred %p<8>;");
    p.line(".reg .pred %p_norm, %p_l2;");
    p.line(".reg .u32 %ltid, %warp_id, %lane, %D, %D4, %dmrl, %sk, %flags, %s, %k4, %r<8>;");
    p.line(".reg .f32 %eps, %sum_sq, %inv_rms, %inv_l2, %xc<16>, %f<16>;");
    p.line(".reg .u64 %rd_part, %rd_res, %rd_gam, %rd_out, %rd_slice, %rd_p, %rd<6>;");
    if profile_clocks {
        emit_clk_decls(p);
    }

    let exit_lbl = p.next_lbl("srp_exit");
    p.line("mov.u32 %r0, %ctaid.x; setp.ne.u32 %p0, %r0, 0;");
    if profile_clocks {
        p.line("setp.ne.u32 %p_clk, %r0, %r0;");
    }
    p.line(&format!("@%p0 bra {};", exit_lbl));
    p.line("mov.u32 %ltid, %tid.x; shr.u32 %warp_id, %ltid, 5; and.b32 %lane, %ltid, 31;");
    p.line("ld.param.u64 %rd_part, [p_partial_ptr]; ld.param.u64 %rd_res, [p_res_ptr];");
    p.line("ld.param.u64 %rd_gam, [p_gamma_ptr]; ld.param.u64 %rd_out, [p_out_ptr];");
    p.line("ld.param.u32 %D, [p_D]; ld.param.u32 %dmrl, [p_d_mrl]; ld.param.u32 %sk, [p_split_k];");
    p.line("ld.param.f32 %eps, [p_eps]; ld.param.u32 %flags, [p_flags];");
    if profile_clocks {
        emit_clk_init(p);
    }

    p.line("shr.u32 %D4, %D, 2; min.u32 %dmrl, %dmrl, %D;");
    p.line("and.b32 %r0, %flags, 1; setp.ne.u32 %p0, %r0, 0; setp.ne.u64 %p1, %rd_gam, 0; and.pred %p_norm, %p0, %p1;");
    p.line("and.b32 %r0, %flags, 2; setp.ne.u32 %p_l2, %r0, 0;");
    p.line("mul.wide.u32 %rd_slice, %D, 4;");

    p.line("mov.f32 %sum_sq, 0f00000000;");
    for c in 0..4usize {
        let sk_c = p.next_lbl(&format!("srp_c_{}", c));
        let sl = p.next_lbl(&format!("srp_sl_{}", c));
        let sd = p.next_lbl(&format!("srp_sd_{}", c));
        if c == 0 {
            p.line("mov.u32 %k4, %ltid;");
        } else {
            p.line(&format!("add.u32 %k4, %ltid, {};", c * 256));
        }
        p.line(&format!("setp.lt.u32 %p0, %k4, %D4; @!%p0 bra {};", sk_c));
        p.line("mul.wide.u32 %rd0, %k4, 16; add.u64 %rd_p, %rd_part, %rd0;");
        for i in 0..4usize {
            p.line(&format!("mov.f32 %xc{}, 0f00000000;", c * 4 + i));
        }
        p.line("mov.u32 %s, 0;");
        p.lbl(&sl);
        p.line(&format!("setp.ge.u32 %p0, %s, %sk; @%p0 bra {};", sd));
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.line("ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd_p];");
        if profile_clocks {
            emit_clk_end_b32(
                p,
                "%clk_t1",
                "%clk_t0",
                "%clk_gmem",
                &["%f0".to_string(), "%f3".to_string()],
            );
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        for i in 0..4usize {
            p.line(&format!("add.f32 %xc{}, %xc{}, %f{};", c * 4 + i, c * 4 + i, i));
        }
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        }
        p.line("add.u64 %rd_p, %rd_p, %rd_slice; add.u32 %s, %s, 1;");
        p.line(&format!("bra {};", sl));
        p.lbl(&sd);
        p.line("add.u64 %rd1, %rd_res, %rd0;");
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.line("ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd1];");
        if profile_clocks {
            emit_clk_end_b32(
                p,
                "%clk_t1",
                "%clk_t0",
                "%clk_gmem",
                &["%f0".to_string(), "%f3".to_string()],
            );
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        for i in 0..4usize {
            p.line(&format!("add.f32 %xc{}, %xc{}, %f{};", c * 4 + i, c * 4 + i, i));
            p.line(&format!("fma.rn.f32 %sum_sq, %xc{}, %xc{}, %sum_sq;", c * 4 + i, c * 4 + i));
        }
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        }
        p.lbl(&sk_c);
    }

    let emit_cta_sum = |p: &mut PtxBuf, val_reg: &str, out_reg: &str| {
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.line(&format!("mov.f32 %f8, {};", val_reg));
        p.emit_warp_reduce_f32("%f8", "%f9", "add.f32", 16);
        p.line("setp.eq.u32 %p0, %lane, 0; mov.u64 %rd0, smem_warp; mul.wide.u32 %rd1, %warp_id, 4; add.u64 %rd0, %rd0, %rd1; @%p0 st.shared.f32 [%rd0], %f8;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_smem");
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.line("bar.sync 0;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.line("setp.eq.u32 %p0, %ltid, 0;");
        let sk_t0 = p.next_lbl("srp_t0");
        p.line(&format!("@!%p0 bra {};", sk_t0));
        p.line("mov.f32 %f9, 0f00000000; mov.u64 %rd0, smem_warp;");
        for w in 0..8 {
            p.line(&format!("ld.shared.f32 %f10, [%rd0+{}]; add.f32 %f9, %f9, %f10;", w * 4));
        }
        p.line("mov.u64 %rd0, smem_scalar; st.shared.f32 [%rd0], %f9;");
        p.lbl(&sk_t0);
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_smem");
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.line("bar.sync 0;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.line(&format!("mov.u64 %rd0, smem_scalar; ld.shared.f32 {}, [%rd0];", out_reg));
        if profile_clocks {
            emit_clk_end_b32(
                p,
                "%clk_t1",
                "%clk_t0",
                "%clk_smem",
                &[out_reg.to_string()],
            );
        }
    };

    let sk_norm = p.next_lbl("srp_skn");
    p.line(&format!("@!%p_norm bra {};", sk_norm));
    emit_cta_sum(p, "%sum_sq", "%f0");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("cvt.rn.f32.u32 %f1, %D; div.rn.f32 %f0, %f0, %f1; add.f32 %f0, %f0, %eps; sqrt.rn.f32 %f0, %f0; div.rn.f32 %inv_rms, 0f3F800000, %f0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    for c in 0..4usize {
        let sk_nc = p.next_lbl(&format!("srp_nc_{}", c));
        if c == 0 {
            p.line("mov.u32 %k4, %ltid;");
        } else {
            p.line(&format!("add.u32 %k4, %ltid, {};", c * 256));
        }
        p.line(&format!("setp.lt.u32 %p0, %k4, %D4; @!%p0 bra {};", sk_nc));
        p.line("mul.wide.u32 %rd0, %k4, 16; add.u64 %rd0, %rd_gam, %rd0;");
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.line("ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];");
        if profile_clocks {
            emit_clk_end_b32(
                p,
                "%clk_t1",
                "%clk_t0",
                "%clk_gmem",
                &["%f0".to_string(), "%f3".to_string()],
            );
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        for i in 0..4usize {
            p.line(&format!("mul.f32 %xc{}, %xc{}, %inv_rms; mul.f32 %xc{}, %xc{}, %f{};", c * 4 + i, c * 4 + i, c * 4 + i, c * 4 + i, i));
        }
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        }
        p.lbl(&sk_nc);
    }
    p.lbl(&sk_norm);

    p.line("mov.f32 %inv_l2, 0f3F800000;");
    let sk_l2 = p.next_lbl("srp_skl2");
    p.line(&format!("@!%p_l2 bra {};", sk_l2));
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("mov.f32 %f12, 0f00000000;");
    for c in 0..4usize {
        let sk_lc = p.next_lbl(&format!("srp_lc_{}", c));
        if c == 0 {
            p.line("mov.u32 %k4, %ltid;");
        } else {
            p.line(&format!("add.u32 %k4, %ltid, {};", c * 256));
        }
        p.line("shl.b32 %r0, %k4, 2;");
        p.line(&format!("setp.lt.u32 %p0, %r0, %dmrl; @!%p0 bra {};", sk_lc));
        for i in 0..4usize {
            p.line(&format!("add.u32 %r1, %r0, {}; setp.lt.u32 %p1, %r1, %dmrl; @%p1 fma.rn.f32 %f12, %xc{}, %xc{}, %f12;", i, c * 4 + i, c * 4 + i));
        }
        p.lbl(&sk_lc);
    }
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    emit_cta_sum(p, "%f12", "%f0");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("add.f32 %f0, %f0, 0f2B8CBCCC; sqrt.rn.f32 %f0, %f0; div.rn.f32 %inv_l2, 0f3F800000, %f0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.lbl(&sk_l2);

    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    for c in 0..4usize {
        let sk_stc = p.next_lbl(&format!("srp_stc_{}", c));
        let st_scl = p.next_lbl(&format!("srp_sts_{}", c));
        if c == 0 {
            p.line("mov.u32 %k4, %ltid;");
        } else {
            p.line(&format!("add.u32 %k4, %ltid, {};", c * 256));
        }
        p.line("shl.b32 %r0, %k4, 2;");
        p.line(&format!("setp.lt.u32 %p0, %r0, %dmrl; @!%p0 bra {};", sk_stc));
        p.line("add.u32 %r1, %r0, 4;");
        p.line(&format!("setp.gt.u32 %p0, %r1, %dmrl; @%p0 bra {};", st_scl));
        for i in 0..4usize {
            p.line(&format!("mul.f32 %f{}, %xc{}, %inv_l2;", i, c * 4 + i));
        }
        p.line("mul.wide.u32 %rd0, %k4, 16; add.u64 %rd0, %rd_out, %rd0; st.global.v4.f32 [%rd0], {%f0, %f1, %f2, %f3};");
        p.line(&format!("bra {};", sk_stc));
        p.lbl(&st_scl);
        for i in 0..4usize {
            p.line(&format!("add.u32 %r1, %r0, {}; setp.lt.u32 %p0, %r1, %dmrl; mul.f32 %f0, %xc{}, %inv_l2; mul.wide.u32 %rd0, %r1, 4; add.u64 %rd0, %rd_out, %rd0; @%p0 st.global.f32 [%rd0], %f0;", i, c * 4 + i));
        }
        p.lbl(&sk_stc);
    }
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }

    p.lbl(&exit_lbl);
    if profile_clocks {
        emit_clk_flush(p, 11);
    }
    p.line("ret;");
    p.raw("}\n");
}
/// sums gate & up f32 partials across slices `0..split_k-1`, applies SwiGLU or GeLU-tanh,
/// and quantizes dynamic symmetric `i8` (`g128` or `g32`).
pub(super) fn emit_splitk_reduce_swiglu_i8(p: &mut PtxBuf, profile_clocks: bool) {
    p.raw(".visible .entry splitk_reduce_swiglu_i8(");
    p.raw("    .param .u64 p_part_gate_ptr,");
    p.raw("    .param .u64 p_part_up_ptr,");
    p.raw("    .param .u64 p_out_f32_ptr,");
    p.raw("    .param .u64 p_out_q8_ptr,");
    p.raw("    .param .u32 p_M,");
    p.raw("    .param .u32 p_N,");
    p.raw("    .param .u32 p_split_k,");
    if profile_clocks {
        p.raw("    .param .u32 p_flags,");
        p.raw("    .param .u64 p_clock_prof_ptr");
    } else {
        p.raw("    .param .u32 p_flags");
    }
    p.raw(")");
    p.raw("{");
    p.line(".reg .pred %p<16>, %p_wi8, %p_wf32, %p_tanh, %p_out_g128, %p_in, %p_fwht;");
    p.line(".reg .u32 %row, %ltid, %warp_id, %lane, %M, %N, %N4, %split_k, %flags, %k4, %col, %s, %n_grps, %r<16>;");
    p.line(".reg .s32 %qs<4>;");
    p.line(".reg .f32 %fg<4>, %fu<4>, %fy<4>, %f<16>;");
    p.line(".reg .u64 %rd_pg, %rd_pu, %rd_of32, %rd_oq8, %rd_sc, %rd_slice, %rd_off, %rd_g, %rd_u, %rd<8>;");
    if profile_clocks {
        emit_clk_decls(p);
    }

    p.line("mov.u32 %row, %ctaid.y;");
    p.line("ld.param.u32 %M, [p_M];");
    p.line("setp.ge.u32 %p0, %row, %M;");
    let exit_lbl = p.next_lbl("skg_exit");
    if profile_clocks {
        p.line("setp.ne.u32 %p_clk, %row, %row;");
    }
    p.line(&format!("@%p0 bra {};", exit_lbl));

    p.line("mov.u32 %ltid, %tid.x;");
    p.line("shr.u32 %warp_id, %ltid, 5;");
    p.line("and.b32 %lane, %ltid, 31;");
    p.line("ld.param.u64 %rd_pg, [p_part_gate_ptr];");
    p.line("ld.param.u64 %rd_pu, [p_part_up_ptr];");
    p.line("ld.param.u64 %rd_of32, [p_out_f32_ptr];");
    p.line("ld.param.u64 %rd_oq8, [p_out_q8_ptr];");
    p.line("ld.param.u32 %N, [p_N];");
    p.line("ld.param.u32 %split_k, [p_split_k];");
    p.line("ld.param.u32 %flags, [p_flags];");
    if profile_clocks {
        emit_clk_init(p);
    }

    p.line("and.b32 %r0, %flags, 4;");
    p.line("setp.ne.u32 %p_wi8, %r0, 0;");
    p.line("and.b32 %r0, %flags, 8;");
    p.line("setp.ne.u32 %p_wf32, %r0, 0;");
    p.line("and.b32 %r0, %flags, 16;");
    p.line("setp.ne.u32 %p_tanh, %r0, 0;");
    p.line("and.b32 %r0, %flags, 2048;");
    p.line("setp.ne.u32 %p1, %r0, 0;"); // req_g32
    p.line("and.b32 %r0, %flags, 4096;");
    p.line("setp.ne.u32 %p_fwht, %r0, 0;");
    p.line("and.b32 %r0, %N, 127;");
    p.line("setp.eq.u32 %p2, %r0, 0;");
    p.line("not.pred %p3, %p1;");
    p.line("and.pred %p_out_g128, %p3, %p2;");
    p.line("and.pred %p_fwht, %p_fwht, %p2;");

    p.line("shr.u32 %N4, %N, 2;");
    p.line("mov.u32 %r0, %ctaid.x;");
    p.line("mad.lo.u32 %k4, %r0, 256, %ltid;");
    p.line("shl.b32 %col, %k4, 2;");
    p.line("setp.lt.u32 %p_in, %k4, %N4;");

    for i in 0..4 {
        p.line(&format!("mov.f32 %fg{}, 0f00000000;", i));
        p.line(&format!("mov.f32 %fu{}, 0f00000000;", i));
        p.line(&format!("mov.f32 %fy{}, 0f00000000;", i));
    }

    p.line("mul.wide.u32 %rd_slice, %M, %N;");
    p.line("shl.b64 %rd_slice, %rd_slice, 2;");
    p.line("mad.wide.u32 %rd_off, %row, %N, 0;");
    p.line("cvt.u64.u32 %rd0, %col;");
    p.line("add.u64 %rd_off, %rd_off, %rd0;");
    p.line("shl.b64 %rd_off, %rd_off, 2;");

    let sk_sum = p.next_lbl("skg_sk_sum");
    p.line(&format!("@!%p_in bra {};", sk_sum));
    p.line("add.u64 %rd_g, %rd_pg, %rd_off;");
    p.line("add.u64 %rd_u, %rd_pu, %rd_off;");
    p.line("mov.u32 %s, 0;");
    let sl_loop = p.next_lbl("skg_sl");
    let sl_done = p.next_lbl("skg_sd");
    p.lbl(&sl_loop);
    p.line("setp.ge.u32 %p0, %s, %split_k;");
    p.line(&format!("@%p0 bra {};", sl_done));
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd_g];");
    p.line("ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd_u];");
    if profile_clocks {
        emit_clk_end_b32(
            p,
            "%clk_t1",
            "%clk_t0",
            "%clk_gmem",
            &["%f0".to_string(), "%f4".to_string(), "%f7".to_string()],
        );
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    for i in 0..4 {
        p.line(&format!("add.f32 %fg{}, %fg{}, %f{};", i, i, i));
        p.line(&format!("add.f32 %fu{}, %fu{}, %f{};", i, i, 4 + i));
    }
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.line("add.u64 %rd_g, %rd_g, %rd_slice;");
    p.line("add.u64 %rd_u, %rd_u, %rd_slice;");
    p.line("add.u32 %s, %s, 1;");
    p.line(&format!("bra {};", sl_loop));
    p.lbl(&sl_done);

    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    for i in 0..4 {
        let l_gl = p.next_lbl(&format!("skg_gl_{}", i));
        let l_dn = p.next_lbl(&format!("skg_adn_{}", i));
        p.line(&format!("@%p_tanh bra {};", l_gl));
        p.line(&format!("setp.lt.f32 %p2, %fg{}, 0fC2200000;", i));
        p.line(&format!("mul.f32 %f0, %fg{}, 0fBFB8AA3B;", i));
        p.line("ex2.approx.f32 %f0, %f0;");
        p.line("add.f32 %f0, %f0, 0f3F800000;");
        p.line(&format!("div.rn.f32 %f0, %fg{}, %f0;", i));
        p.line("selp.f32 %f0, 0f00000000, %f0, %p2;");
        p.line(&format!("mul.f32 %fy{}, %f0, %fu{};", i, i));
        p.line(&format!("bra {};", l_dn));

        p.lbl(&l_gl);
        p.line(&format!("mul.f32 %f0, %fg{}, %fg{};", i, i));
        p.line(&format!("mul.f32 %f0, %f0, %fg{};", i));
        p.line(&format!("fma.rn.f32 %f0, %f0, 0f3D372713, %fg{};", i));
        p.line("mul.f32 %f0, %f0, 0f3F4C422A;");
        p.line("min.f32 %f0, %f0, 0f41400000;");
        p.line("max.f32 %f0, %f0, 0fC1400000;");
        p.line("mul.f32 %f1, %f0, 0fC038AA3B;");
        p.line("ex2.approx.f32 %f1, %f1;");
        p.line("add.f32 %f1, %f1, 0f3F800000;");
        p.line("div.rn.f32 %f1, 0f40000000, %f1;");
        p.line(&format!("mul.f32 %f0, %fg{}, 0f3F000000;", i));
        p.line("mul.f32 %f0, %f0, %f1;");
        p.line(&format!("mul.f32 %fy{}, %f0, %fu{};", i, i));
        p.lbl(&l_dn);
    }

    let sk_fw = p.next_lbl("skg_skfw");
    p.line(&format!("@!%p_fwht bra {};", sk_fw));
    p.emit_fwht_128_4f("%fy0", "%fy1", "%fy2", "%fy3", "%lane", "%f8", "%f9", "%f10", "%r10", "%p4");
    p.lbl(&sk_fw);

    p.line("and.pred %p0, %p_wf32, %p_in;");
    let sk_wf = p.next_lbl("skg_skwf");
    p.line(&format!("@!%p0 bra {};", sk_wf));
    p.line("add.u64 %rd0, %rd_of32, %rd_off;");
    p.line("st.global.v4.f32 [%rd0], {%fy0, %fy1, %fy2, %fy3};");
    p.lbl(&sk_wf);
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.lbl(&sk_sum);

    p.line(&format!("@!%p_wi8 bra {};", exit_lbl));
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    for i in 0..4 {
        p.line(&format!("abs.f32 %f{}, %fy{};", 8 + i, i));
    }
    p.line("max.f32 %f8, %f8, %f9;");
    p.line("max.f32 %f10, %f10, %f11;");
    p.line("max.f32 %f8, %f8, %f10;");
    let sk_no128 = p.next_lbl("skg_n128");
    let sk_rdo = p.next_lbl("skg_rdo");
    p.line(&format!("@!%p_out_g128 bra {};", sk_no128));
    p.line("selp.f32 %f8, %f8, 0f00000000, %p_in;");
    p.emit_warp_reduce_f32("%f8", "%f9", "max.f32", 16);
    p.line(&format!("bra {};", sk_rdo));
    p.lbl(&sk_no128);
    p.emit_warp_reduce_f32("%f8", "%f9", "max.f32", 4);
    p.lbl(&sk_rdo);

    p.line("div.rn.f32 %f9, %f8, 0f42FE0000;");
    p.line("setp.gt.f32 %p0, %f8, 0f00000000;");
    p.line("div.rn.f32 %f10, 0f42FE0000, %f8;");
    p.line("selp.f32 %f10, %f10, 0f00000000, %p0;");
    for i in 0..4 {
        p.line(&format!("mul.f32 %f11, %fy{}, %f10;", i));
        p.emit_round_i8(&format!("%qs{}", i), "%f11", "%f12", "%f13", "%p0");
    }
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line(&format!("@!%p_in bra {};", exit_lbl));
    p.line("and.b32 %r8, %qs0, 255;");
    p.line("bfi.b32 %r8, %qs1, %r8, 8, 8;");
    p.line("bfi.b32 %r8, %qs2, %r8, 16, 8;");
    p.line("bfi.b32 %r8, %qs3, %r8, 24, 8;");
    p.line("mad.wide.u32 %rd0, %row, %N, %rd_oq8;");
    p.line("cvt.u64.u32 %rd1, %col;");
    p.line("add.u64 %rd0, %rd0, %rd1;");
    p.line("st.global.u32 [%rd0], %r8;");

    p.line("setp.eq.u32 %p0, %lane, 0;");
    p.line("and.b32 %r9, %lane, 7;");
    p.line("setp.eq.u32 %p1, %r9, 0;");
    p.line("and.pred %p2, %p0, %p_out_g128;");
    p.line("not.pred %p3, %p_out_g128;");
    p.line("and.pred %p3, %p1, %p3;");
    p.line("or.pred %p0, %p2, %p3;");
    let sk_nsc = p.next_lbl("skg_nsc");
    p.line(&format!("@!%p0 bra {};", sk_nsc));
    p.line("mul.wide.u32 %rd0, %M, %N;");
    p.line("add.u64 %rd0, %rd0, 255;");
    p.line("and.b64 %rd0, %rd0, -256;");
    p.line("add.u64 %rd_sc, %rd_oq8, %rd0;");
    p.line("selp.u32 %r10, 128, 32, %p_out_g128;");
    p.line("add.u32 %n_grps, %N, %r10;");
    p.line("sub.u32 %n_grps, %n_grps, 1;");
    p.line("div.u32 %n_grps, %n_grps, %r10;");
    p.line("shr.u32 %r11, %col, 7;");
    p.line("shr.u32 %r12, %col, 5;");
    p.line("selp.u32 %r11, %r11, %r12, %p_out_g128;");
    p.line("mad.lo.u32 %r12, %row, %n_grps, %r11;");
    p.line("mul.wide.u32 %rd0, %r12, 4;");
    p.line("add.u64 %rd0, %rd_sc, %rd0;");
    p.line("st.global.f32 [%rd0], %f9;");
    p.lbl(&sk_nsc);
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }

    p.lbl(&exit_lbl);
    if profile_clocks {
        emit_clk_flush(p, 10);
    }
    p.line("ret;");
    p.raw("}\n");
}

/// Deterministic Stream-K boundary reduction + SwiGLU/GeLU-tanh + FWHT-128 + symmetric i8 quant.
/// Launched with `grid = (sk_ctas - 1, 1, 1)`, `threads = 256` (`8` warps/CTA); each split tile
/// is uniquely claimed by boundary `b == c_first` and summed in ascending CTA order.
pub(super) fn emit_streamk_reduce_swiglu_i8(p: &mut PtxBuf, arch: &CudaArchProfile, profile_clocks: bool) {
    p.raw(".visible .entry streamk_reduce_swiglu_i8(");
    p.raw("    .param .u64 p_part_ptr,");
    p.raw("    .param .u64 p_out_f32_ptr,");
    p.raw("    .param .u64 p_out_q8_ptr,");
    p.raw("    .param .u32 p_M,");
    p.raw("    .param .u32 p_N,");
    p.raw("    .param .u32 p_K,");
    p.raw("    .param .u32 p_dp_tiles,");
    p.raw("    .param .u32 p_sk_ctas,");
    p.raw("    .param .u32 p_bm,");
    if profile_clocks {
        p.raw("    .param .u32 p_flags,");
        p.raw("    .param .u64 p_clock_prof_ptr");
    } else {
        p.raw("    .param .u32 p_flags");
    }
    p.raw(")");
    p.raw("{");
    p.line(".reg .pred %p<16>, %p_wi8, %p_wf32, %p_tanh, %p_out_g128, %p_in, %p_fwht;");
    p.line(".reg .u32 %ltid, %warp_id, %lane, %M, %N, %K, %dp_tiles, %sk_ctas, %bm, %flags;");
    p.line(".reg .u32 %m_tiles, %n_tiles, %n_super, %total_tiles, %sk_tiles, %c_first, %c_last, %c_cur;");
    p.line(".reg .u32 %m_base, %n_base, %row_local, %gm, %gcol, %n_grps, %slot_stride, %up_off, %elem_off, %r<16>;");
    p.line(".reg .s32 %qs<4>;");
    p.line(".reg .f32 %fg<4>, %fu<4>, %fy<4>, %f<16>;");
    p.line(".reg .u64 %rd_part, %rd_of32, %rd_oq8, %rd_sc, %rd_tot, %rd<12>;");
    if profile_clocks {
        emit_clk_decls(p);
    }

    let exit_lbl = p.next_lbl("skr_gu_exit");
    p.line("ld.param.u32 %M, [p_M];");
    if profile_clocks {
        p.line("setp.ne.u32 %p_clk, %M, %M;");
    }
    p.line("ld.param.u32 %N, [p_N];");
    p.line("ld.param.u32 %K, [p_K];");
    p.line("ld.param.u32 %dp_tiles, [p_dp_tiles];");
    p.line("ld.param.u32 %sk_ctas, [p_sk_ctas];");
    p.line("ld.param.u32 %bm, [p_bm];");
    p.line("setp.lt.u32 %p0, %sk_ctas, 2;");
    p.line(&format!("@%p0 bra {};", exit_lbl));
    p.line("mov.u32 %r0, %ctaid.x;");
    p.line("sub.u32 %r1, %sk_ctas, 1;");
    p.line("setp.ge.u32 %p0, %r0, %r1;");
    p.line(&format!("@%p0 bra {};", exit_lbl));

    p.line("add.u32 %m_tiles, %M, %bm;");
    p.line("sub.u32 %m_tiles, %m_tiles, 1;");
    p.line("div.u32 %m_tiles, %m_tiles, %bm;");
    p.line("add.u32 %n_tiles, %N, 127;");
    p.line("shr.u32 %n_tiles, %n_tiles, 7;");
    p.line("add.u32 %n_super, %K, 127;");
    p.line("shr.u32 %n_super, %n_super, 7;");
    p.line("mul.lo.u32 %total_tiles, %m_tiles, %n_tiles;");
    p.line("setp.ge.u32 %p0, %dp_tiles, %total_tiles;");
    p.line("setp.eq.u32 %p1, %n_super, 0;");
    p.line("or.pred %p0, %p0, %p1;");
    p.line(&format!("@%p0 bra {};", exit_lbl));

    p.line("sub.u32 %sk_tiles, %total_tiles, %dp_tiles;");
    p.line("mul.wide.u32 %rd_tot, %sk_tiles, %n_super;");
    p.line("add.u32 %r2, %r0, 1;");
    p.line("cvt.u64.u32 %rd0, %r2;");
    p.line("cvt.u64.u32 %rd1, %sk_ctas;");
    p.line("mul.lo.u64 %rd2, %rd0, %rd_tot;");
    p.line("div.u64 %rd3, %rd2, %rd1;"); // u_cut
    p.line("cvt.u64.u32 %rd4, %n_super;");
    p.line("rem.u64 %rd5, %rd3, %rd4;");
    p.line("setp.eq.u64 %p0, %rd5, 0;");
    p.line(&format!("@%p0 bra {};", exit_lbl));

    p.line("div.u64 %rd5, %rd3, %rd4;");
    p.line("cvt.u32.u64 %r3, %rd5;"); // rel_tile
    p.line("mul.wide.u32 %rd2, %r3, %n_super;");
    p.line("add.u64 %rd3, %rd2, 1;");
    p.line("mul.lo.u64 %rd3, %rd3, %rd1;");
    p.line("sub.u64 %rd3, %rd3, 1;");
    p.line("div.u64 %rd3, %rd3, %rd_tot;");
    p.line("cvt.u32.u64 %c_first, %rd3;");
    p.line("setp.ne.u32 %p0, %r0, %c_first;");
    p.line(&format!("@%p0 bra {};", exit_lbl));

    p.line("add.u64 %rd3, %rd2, %rd4;");
    p.line("mul.lo.u64 %rd3, %rd3, %rd1;");
    p.line("sub.u64 %rd3, %rd3, 1;");
    p.line("div.u64 %rd3, %rd3, %rd_tot;");
    p.line("cvt.u32.u64 %c_last, %rd3;");

    // Decode wg_lin = dp_tiles + rel_tile with same GROUP_M swizzle as producer
    p.line("add.u32 %r4, %dp_tiles, %r3;");
    let grp_cap_m16 = compute_swizzle_grp_cap(arch, 16, 128, true);
    let grp_cap_m32 = compute_swizzle_grp_cap(arch, 32, 128, true);
    let grp_cap_m64 = compute_swizzle_grp_cap(arch, 64, 128, true);
    p.line("setp.le.u32 %p0, %bm, 16;");
    p.line("setp.le.u32 %p1, %bm, 32;");
    p.line(&format!("selp.u32 %r5, {}, {}, %p1;", grp_cap_m32, grp_cap_m64));
    p.line(&format!("selp.u32 %r5, {}, %r5, %p0;", grp_cap_m16)); // grp_cap
    p.line("min.u32 %r5, %m_tiles, %r5;");
    p.line("max.u32 %r5, %r5, 1;"); // grp_m
    p.line("mul.lo.u32 %r6, %r5, %n_tiles;"); // tpg
    p.line("div.u32 %r7, %r4, %r6;"); // grp_idx
    p.line("mul.lo.u32 %r8, %r7, %r5;"); // first_m
    p.line("sub.u32 %r9, %m_tiles, %r8;");
    p.line("min.u32 %r9, %r9, %r5;"); // cur_grp_m
    p.line("rem.u32 %r11, %r4, %r6;"); // in_grp
    p.line("rem.u32 %r12, %r11, %r9;"); // m_tile_off
    p.line("add.u32 %r12, %r8, %r12;"); // m_tile
    p.line("div.u32 %r13, %r11, %r9;"); // n_tile
    p.line("mul.lo.u32 %m_base, %r12, %bm;");
    p.line("shl.b32 %n_base, %r13, 7;");

    p.line("mov.u32 %ltid, %tid.x;");
    p.line("shr.u32 %warp_id, %ltid, 5;");
    p.line("and.b32 %lane, %ltid, 31;");
    p.line("ld.param.u64 %rd_part, [p_part_ptr];");
    p.line("ld.param.u64 %rd_of32, [p_out_f32_ptr];");
    p.line("ld.param.u64 %rd_oq8, [p_out_q8_ptr];");
    p.line("ld.param.u32 %flags, [p_flags];");
    if profile_clocks {
        emit_clk_init(p);
    }

    p.line("and.b32 %r0, %flags, 4; setp.ne.u32 %p_wi8, %r0, 0;");
    p.line("and.b32 %r0, %flags, 8; setp.ne.u32 %p_wf32, %r0, 0;");
    p.line("and.b32 %r0, %flags, 16; setp.ne.u32 %p_tanh, %r0, 0;");
    p.line("and.b32 %r0, %flags, 2048; setp.ne.u32 %p1, %r0, 0;");
    p.line("and.b32 %r0, %flags, 4096; setp.ne.u32 %p_fwht, %r0, 0;");
    p.line("and.b32 %r0, %N, 127; setp.eq.u32 %p2, %r0, 0;");
    p.line("not.pred %p3, %p1; and.pred %p_out_g128, %p3, %p2;");
    p.line("and.pred %p_fwht, %p_fwht, %p2;");

    p.line("shl.b32 %slot_stride, %bm, 10;"); // 2 * bm * 128 * 4
    p.line("shl.b32 %up_off, %bm, 9;"); // bm * 128 * 4
    p.line("mul.wide.u32 %rd0, %M, %N; add.u64 %rd0, %rd0, 255; and.b64 %rd0, %rd0, -256; add.u64 %rd_sc, %rd_oq8, %rd0;");
    p.line("selp.u32 %r0, 128, 32, %p_out_g128;");
    p.line("add.u32 %n_grps, %N, %r0; sub.u32 %n_grps, %n_grps, 1; div.u32 %n_grps, %n_grps, %r0;");

    p.line("shl.b32 %r0, %lane, 2; add.u32 %gcol, %n_base, %r0;");
    p.line("mov.u32 %row_local, %warp_id;");
    let row_loop = p.next_lbl("skr_gu_row");
    let row_done = p.next_lbl("skr_gu_row_done");
    p.lbl(&row_loop);
    p.line("setp.ge.u32 %p0, %row_local, %bm;");
    p.line(&format!("@%p0 bra {};", row_done));
    p.line("add.u32 %gm, %m_base, %row_local;");
    p.line("setp.lt.u32 %p0, %gm, %M;");
    p.line("setp.lt.u32 %p1, %gcol, %N;");
    p.line("and.pred %p_in, %p0, %p1;");

    for i in 0..4 {
        p.line(&format!("mov.f32 %fg{}, 0f00000000;", i));
        p.line(&format!("mov.f32 %fu{}, 0f00000000;", i));
        p.line(&format!("mov.f32 %fy{}, 0f00000000;", i));
    }

    let sk_row_skip = p.next_lbl("skr_gu_skip_in");
    p.line(&format!("@!%p_in bra {};", sk_row_skip));
    p.line("shl.b32 %r0, %row_local, 9; shl.b32 %r1, %lane, 4; add.u32 %elem_off, %r0, %r1;");
    p.line("shl.b32 %r2, %c_first, 1; add.u32 %r2, %r2, 1;"); // first slot = 2*c_first + 1
    p.line("mul.wide.u32 %rd0, %r2, %slot_stride; add.u64 %rd0, %rd_part, %rd0;");
    p.line("cvt.u64.u32 %rd1, %elem_off; add.u64 %rd0, %rd0, %rd1;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("ld.global.nc.v4.f32 {%fg0, %fg1, %fg2, %fg3}, [%rd0];");
    p.line("cvt.u64.u32 %rd2, %up_off; add.u64 %rd1, %rd0, %rd2;");
    p.line("ld.global.nc.v4.f32 {%fu0, %fu1, %fu2, %fu3}, [%rd1];");
    if profile_clocks {
        emit_clk_end_b32(
            p,
            "%clk_t1",
            "%clk_t0",
            "%clk_gmem",
            &["%fg0".to_string(), "%fu0".to_string(), "%fu3".to_string()],
        );
    }

    p.line("add.u32 %c_cur, %c_first, 1;");
    let c_loop = p.next_lbl("skr_gu_cloop");
    let c_done = p.next_lbl("skr_gu_cdone");
    p.lbl(&c_loop);
    p.line("setp.gt.u32 %p0, %c_cur, %c_last;");
    p.line(&format!("@%p0 bra {};", c_done));
    p.line("shl.b32 %r2, %c_cur, 1;"); // slot = 2 * c_cur
    p.line("mul.wide.u32 %rd0, %r2, %slot_stride; add.u64 %rd0, %rd_part, %rd0;");
    p.line("cvt.u64.u32 %rd1, %elem_off; add.u64 %rd0, %rd0, %rd1;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];");
    p.line("cvt.u64.u32 %rd2, %up_off; add.u64 %rd1, %rd0, %rd2;");
    p.line("ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd1];");
    if profile_clocks {
        emit_clk_end_b32(
            p,
            "%clk_t1",
            "%clk_t0",
            "%clk_gmem",
            &["%f0".to_string(), "%f4".to_string(), "%f7".to_string()],
        );
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    for i in 0..4 {
        p.line(&format!("add.f32 %fg{}, %fg{}, %f{};", i, i, i));
        p.line(&format!("add.f32 %fu{}, %fu{}, %f{};", i, i, 4 + i));
    }
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.line("add.u32 %c_cur, %c_cur, 1;");
    p.line(&format!("bra {};", c_loop));
    p.lbl(&c_done);

    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    for i in 0..4 {
        let l_gl = p.next_lbl(&format!("skr_gu_gl_{}", i));
        let l_dn = p.next_lbl(&format!("skr_gu_adn_{}", i));
        p.line(&format!("@%p_tanh bra {};", l_gl));
        p.line(&format!("setp.lt.f32 %p2, %fg{}, 0fC2200000;", i));
        p.line(&format!("mul.f32 %f0, %fg{}, 0fBFB8AA3B;", i));
        p.line("ex2.approx.f32 %f0, %f0;");
        p.line("add.f32 %f0, %f0, 0f3F800000;");
        p.line(&format!("div.rn.f32 %f0, %fg{}, %f0;", i));
        p.line("selp.f32 %f0, 0f00000000, %f0, %p2;");
        p.line(&format!("mul.f32 %fy{}, %f0, %fu{};", i, i));
        p.line(&format!("bra {};", l_dn));

        p.lbl(&l_gl);
        p.line(&format!("mul.f32 %f0, %fg{}, %fg{};", i, i));
        p.line(&format!("mul.f32 %f0, %f0, %fg{};", i));
        p.line(&format!("fma.rn.f32 %f0, %f0, 0f3D372713, %fg{};", i));
        p.line("mul.f32 %f0, %f0, 0f3F4C422A;");
        p.line("min.f32 %f0, %f0, 0f41400000;");
        p.line("max.f32 %f0, %f0, 0fC1400000;");
        p.line("mul.f32 %f1, %f0, 0fC038AA3B;");
        p.line("ex2.approx.f32 %f1, %f1;");
        p.line("add.f32 %f1, %f1, 0f3F800000;");
        p.line("div.rn.f32 %f1, 0f40000000, %f1;");
        p.line(&format!("mul.f32 %f0, %fg{}, 0f3F000000;", i));
        p.line("mul.f32 %f0, %f0, %f1;");
        p.line(&format!("mul.f32 %fy{}, %f0, %fu{};", i, i));
        p.lbl(&l_dn);
    }
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.lbl(&sk_row_skip);

    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    let sk_fw = p.next_lbl("skr_gu_skfw");
    p.line(&format!("@!%p_fwht bra {};", sk_fw));
    p.emit_fwht_128_4f("%fy0", "%fy1", "%fy2", "%fy3", "%lane", "%f8", "%f9", "%f10", "%r10", "%p4");
    p.lbl(&sk_fw);

    p.line("and.pred %p0, %p_wf32, %p_in;");
    let sk_wf = p.next_lbl("skr_gu_skwf");
    p.line(&format!("@!%p0 bra {};", sk_wf));
    p.line("mad.wide.u32 %rd0, %gm, %N, 0; cvt.u64.u32 %rd1, %gcol; add.u64 %rd0, %rd0, %rd1; shl.b64 %rd0, %rd0, 2; add.u64 %rd0, %rd_of32, %rd0;");
    p.line("st.global.v4.f32 [%rd0], {%fy0, %fy1, %fy2, %fy3};");
    p.lbl(&sk_wf);

    let sk_next_row = p.next_lbl("skr_gu_next_row");
    p.line(&format!("@!%p_wi8 bra {};", sk_next_row));
    for i in 0..4 {
        p.line(&format!("abs.f32 %f{}, %fy{};", 8 + i, i));
    }
    p.line("max.f32 %f8, %f8, %f9;");
    p.line("max.f32 %f10, %f10, %f11;");
    p.line("max.f32 %f8, %f8, %f10;");
    let sk_no128 = p.next_lbl("skr_gu_n128");
    let sk_rdo = p.next_lbl("skr_gu_rdo");
    p.line(&format!("@!%p_out_g128 bra {};", sk_no128));
    p.emit_warp_reduce_f32("%f8", "%f9", "max.f32", 16);
    p.line(&format!("bra {};", sk_rdo));
    p.lbl(&sk_no128);
    p.emit_warp_reduce_f32("%f8", "%f9", "max.f32", 4);
    p.lbl(&sk_rdo);

    p.line("div.rn.f32 %f9, %f8, 0f42FE0000;");
    p.line("setp.gt.f32 %p0, %f8, 0f00000000;");
    p.line("div.rn.f32 %f10, 0f42FE0000, %f8;");
    p.line("selp.f32 %f10, %f10, 0f00000000, %p0;");
    for i in 0..4 {
        p.line(&format!("mul.f32 %f11, %fy{}, %f10;", i));
        p.emit_round_i8(&format!("%qs{}", i), "%f11", "%f12", "%f13", "%p0");
    }
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line(&format!("@!%p_in bra {};", sk_next_row));
    p.line("and.b32 %r8, %qs0, 255;");
    p.line("bfi.b32 %r8, %qs1, %r8, 8, 8;");
    p.line("bfi.b32 %r8, %qs2, %r8, 16, 8;");
    p.line("bfi.b32 %r8, %qs3, %r8, 24, 8;");
    p.line("mad.wide.u32 %rd0, %gm, %N, %rd_oq8;");
    p.line("cvt.u64.u32 %rd1, %gcol;");
    p.line("add.u64 %rd0, %rd0, %rd1;");
    p.line("st.global.u32 [%rd0], %r8;");

    p.line("setp.eq.u32 %p0, %lane, 0;");
    p.line("and.b32 %r9, %lane, 7;");
    p.line("setp.eq.u32 %p1, %r9, 0;");
    p.line("and.pred %p2, %p0, %p_out_g128;");
    p.line("not.pred %p3, %p_out_g128;");
    p.line("and.pred %p3, %p1, %p3;");
    p.line("or.pred %p0, %p2, %p3;");
    let sk_gu_nsc = p.next_lbl("skr_gu_nsc");
    p.line(&format!("@!%p0 bra {};", sk_gu_nsc));
    p.line("shr.u32 %r11, %gcol, 7;");
    p.line("shr.u32 %r12, %gcol, 5;");
    p.line("selp.u32 %r11, %r11, %r12, %p_out_g128;");
    p.line("mad.lo.u32 %r12, %gm, %n_grps, %r11;");
    p.line("mul.wide.u32 %rd0, %r12, 4;");
    p.line("add.u64 %rd0, %rd_sc, %rd0;");
    p.line("st.global.f32 [%rd0], %f9;");
    p.lbl(&sk_gu_nsc);

    p.lbl(&sk_next_row);
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }
    p.line("add.u32 %row_local, %row_local, 8;");
    p.line(&format!("bra {};", row_loop));
    p.lbl(&row_done);

    p.lbl(&exit_lbl);
    if profile_clocks {
        emit_clk_flush(p, 9);
    }
    p.line("ret;");
    p.raw("}\n");
}

