// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! PTX emitters for legacy and vectorized DP4A GEMV and fused SwiGLU decode kernels.

use super::buf::*;

/// Emits DP4A GEMV (`M = 1..4`) for `gemv_i8_dp4a` OR fused `gemv_qkv_i8_dp4a` (`GpuTcI8Row` & `GpuTcI8Group128`).
/// Block = 128 threads (4 warps); each CTA computes 1 `nt16` tile (16 output cols, 4 rows/warp).
pub(super) fn emit_gemv_dp4a_impl(p: &mut PtxBuf, is_qkv: bool, is_ampere_plus: bool) {
    let name = if is_qkv { "gemv_qkv_i8_dp4a" } else { "gemv_i8_dp4a" };
    p.raw(&format!(".visible .entry {}(", name));
    if is_qkv {
        p.raw("    .param .u64 p_wq_ptr, .param .u64 p_wk_ptr, .param .u64 p_wv_ptr,");
        p.raw("    .param .u64 p_x_i8_ptr,");
        p.raw("    .param .u64 p_bq_ptr, .param .u64 p_bk_ptr, .param .u64 p_bv_ptr,");
        p.raw("    .param .u64 p_oq_ptr, .param .u64 p_ok_ptr, .param .u64 p_ov_ptr,");
        p.raw("    .param .u32 p_M, .param .u32 p_Nq, .param .u32 p_Nk, .param .u32 p_Nv, .param .u32 p_K, .param .u32 p_flags");
    } else {
        p.raw("    .param .u64 p_w_ptr, .param .u64 p_x_i8_ptr, .param .u64 p_bias_ptr, .param .u64 p_out_ptr,");
        p.raw("    .param .u32 p_M, .param .u32 p_N, .param .u32 p_K, .param .u32 p_flags");
    }
    p.raw(")");
    p.raw("{");
    p.line(".reg .pred %p<16>;");
    p.line(".reg .pred %p_add_res, %p_g128, %p_act_row, %p_act_g128, %p_act_g32, %p_f32_acc, %p_bias;");
    p.line(".reg .u32 %ltid, %warp_id, %lane, %r_lane, %u_idx, %nt16, %row;");
    p.line(".reg .u32 %M, %N, %K, %flags, %n_blocks, %n_act_grps, %n_k_grps_w, %b, %qmask, %r<24>;");
    if is_qkv {
        p.line(".reg .u32 %Nq, %Nk, %Nv, %qt, %kt, %vt, %qkt;");
    }
    p.line(".reg .s32 %s_w, %s_x<4>, %acc<4>, %pdot;");
    p.line(".reg .b16 %h<2>;");
    p.line(".reg .f32 %res<4>, %dw, %dx<4>, %f<8>;");
    p.line(".reg .u64 %rd_w, %rd_x, %rd_bias, %rd_out, %rd_x_sc, %rd_tile, %rd<12>;");
    if is_ampere_plus {
        p.line(".reg .b64 %pol_act, %pol_w;");
    }

    let exit_lbl = p.next_lbl("gv_exit");
    p.line("mov.u32 %ltid, %tid.x; shr.u32 %warp_id, %ltid, 5; and.b32 %lane, %ltid, 31; shr.u32 %r_lane, %lane, 3; and.b32 %u_idx, %lane, 7;");
    p.line("ld.param.u64 %rd_x, [p_x_i8_ptr]; ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %flags, [p_flags];");
    p.line("mov.u32 %r0, %ctaid.x;"); // tile index
    if is_qkv {
        p.line("ld.param.u32 %Nq, [p_Nq]; ld.param.u32 %Nk, [p_Nk]; ld.param.u32 %Nv, [p_Nv];");
        p.line("add.u32 %qt, %Nq, 15; shr.u32 %qt, %qt, 4; add.u32 %kt, %Nk, 15; shr.u32 %kt, %kt, 4; add.u32 %vt, %Nv, 15; shr.u32 %vt, %vt, 4; add.u32 %qkt, %qt, %kt;");
        let l_k = p.next_lbl("gv_k");
        let l_v = p.next_lbl("gv_v");
        let l_dn = p.next_lbl("gv_dn");
        p.line(&format!("setp.lt.u32 %p0, %r0, %qt; @!%p0 bra {};", l_k));
        p.line("ld.param.u64 %rd_w, [p_wq_ptr]; ld.param.u64 %rd_bias, [p_bq_ptr]; ld.param.u64 %rd_out, [p_oq_ptr]; mov.u32 %N, %Nq; mov.u32 %nt16, %r0; and.b32 %r1, %flags, 8;");
        p.line(&format!("bra {};", l_dn));
        p.lbl(&l_k);
        p.line(&format!("setp.lt.u32 %p0, %r0, %qkt; @!%p0 bra {};", l_v));
        p.line("ld.param.u64 %rd_w, [p_wk_ptr]; ld.param.u64 %rd_bias, [p_bk_ptr]; ld.param.u64 %rd_out, [p_ok_ptr]; mov.u32 %N, %Nk; sub.u32 %nt16, %r0, %qt; and.b32 %r1, %flags, 16;");
        p.line(&format!("bra {};", l_dn));
        p.lbl(&l_v);
        p.line("ld.param.u64 %rd_w, [p_wv_ptr]; ld.param.u64 %rd_bias, [p_bv_ptr]; ld.param.u64 %rd_out, [p_ov_ptr]; mov.u32 %N, %Nv; sub.u32 %nt16, %r0, %qkt; and.b32 %r1, %flags, 32;");
        p.lbl(&l_dn);
        p.line("setp.ne.u32 %p_add_res, %M, %M; setp.ne.u32 %p_g128, %r1, 0;");
        p.line("and.b32 %r1, %flags, 1; setp.ne.u32 %p_act_row, %r1, 0;");
        p.line("and.b32 %r1, %flags, 4; setp.ne.u32 %p_act_g32, %r1, 0;");
    } else {
        p.line("ld.param.u64 %rd_w, [p_w_ptr]; ld.param.u64 %rd_bias, [p_bias_ptr]; ld.param.u64 %rd_out, [p_out_ptr]; ld.param.u32 %N, [p_N];");
        p.line("mov.u32 %nt16, %r0;");
        p.line("and.b32 %r1, %flags, 2; setp.ne.u32 %p_add_res, %r1, 0;");
        p.line("and.b32 %r1, %flags, 16; setp.ne.u32 %p_g128, %r1, 0;");
        p.line("and.b32 %r1, %flags, 32; setp.ne.u32 %p_act_row, %r1, 0;");
        p.line("and.b32 %r1, %flags, 128; setp.ne.u32 %p_act_g32, %r1, 0;");
    }

    p.line("and.b32 %r2, %lane, 24; mov.u32 %qmask, 255; shl.b32 %qmask, %qmask, %r2;");
    p.line("shl.b32 %r1, %warp_id, 2; add.u32 %r1, %r1, %r_lane;"); // r16 (0..15)
    p.line("mad.lo.u32 %row, %nt16, 16, %r1;");
    p.line(&format!("setp.ge.u32 %p0, %row, %N; @%p0 bra {};", exit_lbl));

    p.line("and.b32 %r2, %K, 127; setp.eq.u32 %p0, %r2, 0; not.pred %p1, %p_act_row; not.pred %p2, %p_act_g32;");
    p.line("and.pred %p_act_g128, %p1, %p2; and.pred %p_act_g128, %p_act_g128, %p0;");
    p.line("not.pred %p3, %p_act_g128; and.pred %p_act_g32, %p1, %p3;");
    p.line("or.pred %p_f32_acc, %p1, %p_g128;");
    p.line("setp.ne.u64 %p_bias, %rd_bias, 0;");

    p.line("shr.u32 %n_blocks, %K, 5; shr.u32 %n_k_grps_w, %K, 7;");
    p.line("selp.u32 %r2, %n_blocks, 1, %p_act_g32; selp.u32 %n_act_grps, %n_k_grps_w, %r2, %p_act_g128;");
    p.line("mul.wide.u32 %rd0, %M, %K; add.u64 %rd0, %rd0, 255; and.b64 %rd0, %rd0, -256; add.u64 %rd_x_sc, %rd_x, %rd0;");

    // tile base for GpuTcI8Row: w_ptr + nt16 * (64 + K * 16)
    p.line("mad.lo.u32 %r3, %K, 16, 64; mad.wide.u32 %rd_tile, %nt16, %r3, %rd_w;");
    p.line("mov.f32 %dw, 0f3F800000;");
    let sk_row_dw = p.next_lbl("gv_skrdw");
    p.line(&format!("@%p_g128 bra {};", sk_row_dw));
    p.line("mul.wide.u32 %rd0, %r1, 4; add.u64 %rd0, %rd_tile, %rd0; ld.global.nc.f32 %dw, [%rd0];");
    p.lbl(&sk_row_dw);

    for m in 0..4usize {
        p.line(&format!("mov.s32 %acc{}, 0; mov.f32 %res{}, 0f00000000; mov.f32 %dx{}, 0f3F800000;", m, m, m));
    }
    // Load per-row x scale if act_per_row
    let sk_xrow = p.next_lbl("gv_skxr");
    p.line(&format!("@!%p_act_row bra {};", sk_xrow));
    for m in 0..4usize {
        p.line(&format!("setp.gt.u32 %p0, %M, {}; mul.wide.u32 %rd0, {}, 4; add.u64 %rd0, %rd_x_sc, %rd0; @%p0 ld.global.nc.f32 %dx{}, [%rd0];", m, m, m));
    }
    p.lbl(&sk_xrow);

    if is_ampere_plus {
        p.line("createpolicy.fractional.L2::evict_last.b64 %pol_act, 1.0;");
        p.line("createpolicy.fractional.L2::evict_first.b64 %pol_w, 1.0;");
    }
    p.line("mov.u32 %b, 0;");
    let b_loop = p.next_lbl("gv_bl");
    let b_end = p.next_lbl("gv_be");
    p.lbl(&b_loop);
    p.line(&format!("setp.ge.u32 %p0, %b, %n_blocks; @%p0 bra {};", b_end));

    // Load w_u32
    let w_ld_op = if is_ampere_plus {
        "ld.global.L2::cache_hint.s32 %s_w, [%rd1], %pol_w;"
    } else {
        "ld.global.cs.s32 %s_w, [%rd1];"
    };
    let x_ld_op = if is_ampere_plus {
        "ld.global.nc.L2::cache_hint.s32 %s_x0, [%rd0], %pol_act;"
    } else {
        "ld.global.nc.s32 %s_x0, [%rd0];"
    };
    let lb_row = p.next_lbl("gv_lbr");
    let lb_dn = p.next_lbl("gv_lbdn");
    p.line(&format!("@!%p_g128 bra {};", lb_row));
    p.line("shr.u32 %r4, %b, 2; and.b32 %r5, %b, 3; mad.lo.u32 %r6, %nt16, %n_k_grps_w, %r4;");
    p.line("mul.wide.u32 %rd0, %r6, 2080; add.u64 %rd0, %rd_w, %rd0;");
    p.line("shl.b32 %r7, %r5, 9; mad.lo.u32 %r7, %r1, 32, %r7; shl.b32 %r8, %u_idx, 2; add.u32 %r7, %r7, %r8; add.u32 %r7, %r7, 32;");
    p.line(&format!("cvt.u64.u32 %rd1, %r7; add.u64 %rd1, %rd0, %rd1; {}", w_ld_op));
    p.line(&format!("bra {};", lb_dn));
    p.lbl(&lb_row);
    p.line("shl.b32 %r7, %b, 9; mad.lo.u32 %r7, %r1, 32, %r7; shl.b32 %r8, %u_idx, 2; add.u32 %r7, %r7, %r8; add.u32 %r7, %r7, 64;");
    p.line(&format!("cvt.u64.u32 %rd1, %r7; add.u64 %rd1, %rd_tile, %rd1; {}", w_ld_op));
    p.lbl(&lb_dn);

    // Accumulate dp4a for M=1..4
    p.line("shl.b32 %r9, %b, 5; shl.b32 %r8, %u_idx, 2; add.u32 %r9, %r9, %r8;");
    for m in 0..4usize {
        if m > 0 {
            p.line(&format!("setp.le.u32 %p0, %M, {};", m));
            p.line(&format!("@%p0 bra gv_skdp_{};", m));
        }
        p.line(&format!("mad.wide.u32 %rd0, {}, %K, %rd_x; cvt.u64.u32 %rd1, %r9; add.u64 %rd0, %rd0, %rd1;", m));
        p.line(x_ld_op);
        p.line(&format!("dp4a.s32.s32 %acc{}, %s_w, %s_x0, %acc{};", m, m));
        if m > 0 {
            p.lbl(&format!("gv_skdp_{}", m));
        }
    }

    // Flush at end of group: p_f32_acc && (act_g32 || ((b&3)==3) || (b+1>=n_blocks))
    p.line("and.b32 %r10, %b, 3; setp.eq.u32 %p0, %r10, 3; add.u32 %r11, %b, 1; setp.ge.u32 %p1, %r11, %n_blocks;");
    p.line("or.pred %p0, %p0, %p1; or.pred %p0, %p0, %p_act_g32; and.pred %p0, %p0, %p_f32_acc;");
    let no_fl = p.next_lbl("gv_nofl");
    p.line(&format!("@!%p0 bra {};", no_fl));
    p.line("shr.u32 %r12, %b, 2;");
    // Load g128 dw if needed
    let fl_dw_dn = p.next_lbl("gv_fldwdn");
    p.line(&format!("@!%p_g128 bra {};", fl_dw_dn));
    p.line("mad.lo.u32 %r6, %nt16, %n_k_grps_w, %r12; mul.wide.u32 %rd0, %r6, 2080; add.u64 %rd0, %rd_w, %rd0;");
    p.line("mul.wide.u32 %rd1, %r1, 2; add.u64 %rd0, %rd0, %rd1; ld.global.nc.u16 %r13, [%rd0]; mov.b32 {%h0, %h1}, %r13; cvt.f32.f16 %dw, %h0;");
    p.lbl(&fl_dw_dn);
    p.line("selp.u32 %r13, %b, %r12, %p_act_g32;"); // act_g
    p.line("selp.u32 %r15, 0, %r13, %p_act_row;");
    for m in 0..4usize {
        if m > 0 {
            p.line(&format!("setp.le.u32 %p0, %M, {}; @%p0 bra gv_skfl_{};", m, m));
        }
        p.line(&format!("mad.lo.u32 %r14, {}, %n_act_grps, %r15; mul.wide.u32 %rd0, %r14, 4; add.u64 %rd0, %rd_x_sc, %rd0; ld.global.nc.f32 %f2, [%rd0];", m));
        p.line(&format!("shfl.sync.bfly.b32 %pdot, %acc{}, 4, 31, %qmask; add.s32 %acc{}, %acc{}, %pdot;", m, m, m));
        p.line(&format!("shfl.sync.bfly.b32 %pdot, %acc{}, 2, 31, %qmask; add.s32 %acc{}, %acc{}, %pdot;", m, m, m));
        p.line(&format!("shfl.sync.bfly.b32 %pdot, %acc{}, 1, 31, %qmask; add.s32 %acc{}, %acc{}, %pdot;", m, m, m));
        p.line(&format!("cvt.rn.f32.s32 %f0, %acc{}; mul.f32 %f1, %dw, %f2; fma.rn.f32 %res{}, %f0, %f1, %res{}; mov.s32 %acc{}, 0;", m, m, m, m));
        if m > 0 {
            p.lbl(&format!("gv_skfl_{}", m));
        }
    }
    p.lbl(&no_fl);
    p.line("add.u32 %b, %b, 1;");
    p.line(&format!("bra {};", b_loop));

    p.lbl(&b_end);
    // Final flush if !p_f32_acc (act_per_row && !g128)
    let not_ar_ep = p.next_lbl("gv_narep");
    p.line(&format!("@%p_f32_acc bra {};", not_ar_ep));
    for m in 0..4usize {
        if m > 0 {
            p.line(&format!("setp.le.u32 %p0, %M, {}; @%p0 bra gv_skef_{};", m, m));
        }
        p.line(&format!("shfl.sync.bfly.b32 %pdot, %acc{}, 4, 31, %qmask; add.s32 %acc{}, %acc{}, %pdot;", m, m, m));
        p.line(&format!("shfl.sync.bfly.b32 %pdot, %acc{}, 2, 31, %qmask; add.s32 %acc{}, %acc{}, %pdot;", m, m, m));
        p.line(&format!("shfl.sync.bfly.b32 %pdot, %acc{}, 1, 31, %qmask; add.s32 %acc{}, %acc{}, %pdot;", m, m, m));
        p.line(&format!("cvt.rn.f32.s32 %f0, %acc{}; mul.f32 %f1, %dw, %dx{}; mul.f32 %res{}, %f0, %f1;", m, m, m));
        if m > 0 {
            p.lbl(&format!("gv_skef_{}", m));
        }
    }
    p.lbl(&not_ar_ep);

    // Only u_idx == 0 writes out + bias + residual
    p.line(&format!("setp.eq.u32 %p0, %u_idx, 0; @!%p0 bra {};", exit_lbl));
    p.line("mov.f32 %f2, 0f00000000;");
    p.line("mul.wide.u32 %rd0, %row, 4; add.u64 %rd0, %rd_bias, %rd0; @%p_bias ld.global.nc.f32 %f2, [%rd0];");
    for m in 0..4usize {
        if m > 0 {
            p.line(&format!("setp.le.u32 %p0, %M, {}; @%p0 bra gv_sko_{};", m, m));
        }
        p.line(&format!("add.f32 %f3, %res{}, %f2;", m));
        p.line(&format!("mad.wide.u32 %rd0, {}, %N, 0; mul.wide.u32 %rd1, %row, 1; add.u64 %rd0, %rd0, %rd1; shl.b64 %rd0, %rd0, 2; add.u64 %rd0, %rd_out, %rd0;", m));
        p.line(&format!("@!%p_add_res bra gv_st_{};", m));
        p.line("ld.global.f32 %f4, [%rd0]; add.f32 %f3, %f3, %f4;");
        p.lbl(&format!("gv_st_{}", m));
        p.line("st.global.f32 [%rd0], %f3;");
        if m > 0 {
            p.lbl(&format!("gv_sko_{}", m));
        }
    }

    p.lbl(&exit_lbl);
    p.line("ret;");
    p.raw("}\n");
}

/// Emits `gemv_gate_up_swiglu_i8_dp4a` (`M = 1..4` FFN fused Gate+Up + SwiGLU/GeGLU + dynamic i8 `g32` + optional F32).
/// Block = 256 threads (8 warps = 32 channels = 1 output g32 block per CTA).
pub(super) fn emit_gemv_gate_up_swiglu_i8_dp4a(p: &mut PtxBuf, is_ampere_plus: bool) {
    p.raw(".visible .entry gemv_gate_up_swiglu_i8_dp4a(");
    p.raw("    .param .u64 p_wg_ptr, .param .u64 p_wu_ptr, .param .u64 p_x_i8_ptr, .param .u64 p_out_f32_ptr, .param .u64 p_out_q8_ptr,");
    p.raw("    .param .u32 p_M, .param .u32 p_N, .param .u32 p_K, .param .u32 p_flags");
    p.raw(")");
    p.raw("{");
    p.line(".shared .align 16 .f32 smem_act[512];"); // [4 M][128 N] (or stride 32 when !fwht)
    p.line(".reg .pred %p<16>;");
    p.line(".reg .pred %p_wi8, %p_wf32, %p_tanh, %p_fwht, %p_out_g32, %p_out_g128, %p_g128, %p_twin, %p_g128_any, %p_act_row, %p_act_g128, %p_act_g32, %p_f32_acc;");
    p.line(".reg .u32 %ltid, %warp_id, %lane, %r_lane, %u_idx, %b_out, %nt16, %row16, %row;");
    p.line(".reg .u32 %M, %N, %K, %flags, %n_blocks, %n_k_grps_w, %n_act_grps, %b, %n_out_g32, %r<32>;");
    p.line(".reg .s32 %s_wg, %s_wu, %s_x, %accg<4>, %accu<4>, %pdot, %qs<4>;");
    p.line(".reg .b16 %h<2>;");
    p.line(".reg .f32 %resg<4>, %resu<4>, %dwg, %dwu, %dx<4>, %f<16>;");
    p.line(".reg .u64 %rd_wg, %rd_wu, %rd_x, %rd_of32, %rd_oq8, %rd_x_sc, %rd_out_sc, %rd<12>;");
    if is_ampere_plus {
        p.line(".reg .b64 %pol_act, %pol_w;");
    }

    let exit_lbl = p.next_lbl("gvs_exit");
    p.line("mov.u32 %ltid, %tid.x; shr.u32 %warp_id, %ltid, 5; and.b32 %lane, %ltid, 31; shr.u32 %r_lane, %lane, 3; and.b32 %u_idx, %lane, 7;");
    p.line("mov.u32 %b_out, %ctaid.x;");
    p.line("ld.param.u32 %M, [p_M]; ld.param.u32 %N, [p_N]; ld.param.u32 %K, [p_K]; ld.param.u32 %flags, [p_flags];");
    p.line("and.b32 %r0, %flags, 4096; setp.ne.u32 %p_fwht, %r0, 0;");
    p.line("and.b32 %r0, %N, 127; setp.eq.u32 %p0, %r0, 0; and.pred %p_fwht, %p_fwht, %p0;");
    p.line("shl.b32 %r0, %b_out, 7; shl.b32 %r1, %b_out, 5; selp.u32 %r0, %r0, %r1, %p_fwht;");
    p.line("setp.ge.u32 %p0, %r0, %N;");
    p.line(&format!("@%p0 bra {};", exit_lbl));

    p.line("ld.param.u64 %rd_wg, [p_wg_ptr]; ld.param.u64 %rd_wu, [p_wu_ptr]; ld.param.u64 %rd_x, [p_x_i8_ptr]; ld.param.u64 %rd_of32, [p_out_f32_ptr]; ld.param.u64 %rd_oq8, [p_out_q8_ptr];");
    p.line("and.b32 %r0, %flags, 4; setp.ne.u32 %p_wi8, %r0, 0;");
    p.line("and.b32 %r0, %flags, 8; setp.ne.u32 %p_wf32, %r0, 0;");
    p.line("and.b32 %r0, %flags, 16; setp.ne.u32 %p_tanh, %r0, 0;");
    p.line("and.b32 %r0, %flags, 2048; setp.ne.u32 %p_out_g32, %r0, 0;");
    p.line("and.b32 %r0, %N, 127; setp.eq.u32 %p0, %r0, 0; not.pred %p1, %p_out_g32; and.pred %p_out_g128, %p1, %p0; and.pred %p_out_g128, %p_out_g128, %p_fwht;");
    p.line("and.b32 %r0, %flags, 64; setp.ne.u32 %p_g128, %r0, 0;");
    p.line("and.b32 %r0, %flags, 128; setp.ne.u32 %p_twin, %r0, 0;");
    p.line("or.pred %p_g128_any, %p_g128, %p_twin;");
    p.line("and.b32 %r0, %flags, 256; setp.ne.u32 %p_act_row, %r0, 0;");
    p.line("and.b32 %r0, %flags, 1024; setp.ne.u32 %p_act_g32, %r0, 0;");
    p.line("and.b32 %r0, %K, 127; setp.eq.u32 %p0, %r0, 0; not.pred %p1, %p_act_row; not.pred %p2, %p_act_g32;");
    p.line("and.pred %p_act_g128, %p1, %p2; and.pred %p_act_g128, %p_act_g128, %p0;");
    p.line("not.pred %p3, %p_act_g128; and.pred %p_act_g32, %p1, %p3;");
    p.line("or.pred %p_f32_acc, %p1, %p_g128_any;");

    p.line("shr.u32 %n_blocks, %K, 5; shr.u32 %n_k_grps_w, %K, 7; add.u32 %n_out_g32, %N, 31; shr.u32 %n_out_g32, %n_out_g32, 5;");
    p.line("selp.u32 %r0, %n_blocks, 1, %p_act_g32; selp.u32 %n_act_grps, %n_k_grps_w, %r0, %p_act_g128;");
    p.line("mul.wide.u32 %rd0, %M, %K; add.u64 %rd0, %rd0, 255; and.b64 %rd0, %rd0, -256; add.u64 %rd_x_sc, %rd_x, %rd0;");

    for m in 0..4usize {
        p.line(&format!("mov.f32 %dx{}, 0f3F800000;", m));
        p.line(&format!("setp.gt.u32 %p0, %M, {}; and.pred %p0, %p0, %p_act_row; mul.wide.u32 %rd0, {}, 4; add.u64 %rd0, %rd_x_sc, %rd0; @%p0 ld.global.nc.f32 %dx{}, [%rd0];", m, m, m));
    }

    p.line("mov.u64 %rd0, smem_act; mul.wide.u32 %rd1, %ltid, 4; add.u64 %rd0, %rd0, %rd1; mov.f32 %f0, 0f00000000; st.shared.f32 [%rd0], %f0; st.shared.f32 [%rd0+1024], %f0;");
    p.line("bar.sync 0;");
    if is_ampere_plus {
        p.line("createpolicy.fractional.L2::evict_last.b64 %pol_act, 1.0;");
        p.line("createpolicy.fractional.L2::evict_first.b64 %pol_w, 1.0;");
    }
    p.line("mov.u32 %r18, 0;"); // sub-block idx (0..4 if fwht else 0..1)
    p.line("selp.u32 %r19, 4, 1, %p_fwht;");
    p.line("selp.u32 %r21, 128, 32, %p_fwht;");
    let gvs_sub_l = p.next_lbl("gvs_sub_l");
    p.lbl(&gvs_sub_l);
    p.line("mad.lo.u32 %r20, %b_out, 4, %r18; selp.u32 %r20, %r20, %b_out, %p_fwht;");
    p.line("shl.b32 %r1, %r20, 3; add.u32 %r1, %r1, %warp_id;"); // tetrad idx t
    p.line("shr.u32 %nt16, %r1, 2; and.b32 %r2, %r1, 3; shl.b32 %r2, %r2, 2; add.u32 %row16, %r2, %r_lane;");
    p.line("mad.lo.u32 %row, %nt16, 16, %row16;");

    for m in 0..4usize {
        p.line(&format!("mov.s32 %accg{}, 0; mov.s32 %accu{}, 0; mov.f32 %resg{}, 0f00000000; mov.f32 %resu{}, 0f00000000;", m, m, m, m));
    }

    p.line("mov.f32 %dwg, 0f3F800000; mov.f32 %dwu, 0f3F800000;");
    let sk_rw = p.next_lbl("gvs_skrw");
    p.line(&format!("@%p_g128_any bra {};", sk_rw));
    p.line("mad.lo.u32 %r3, %K, 16, 64; mad.wide.u32 %rd0, %nt16, %r3, %rd_wg; mul.wide.u32 %rd1, %row16, 4; add.u64 %rd0, %rd0, %rd1; setp.lt.u32 %p0, %row, %N; @%p0 ld.global.nc.f32 %dwg, [%rd0];");
    p.line("mad.wide.u32 %rd0, %nt16, %r3, %rd_wu; add.u64 %rd0, %rd0, %rd1; @%p0 ld.global.nc.f32 %dwu, [%rd0];");
    p.lbl(&sk_rw);

    p.line("mov.u32 %b, 0;");
    let b_loop = p.next_lbl("gvs_bl");
    let b_end = p.next_lbl("gvs_be");
    p.lbl(&b_loop);
    p.line(&format!("setp.ge.u32 %p0, %b, %n_blocks; @%p0 bra {};", b_end));

    p.line("mov.s32 %s_wg, 0; mov.s32 %s_wu, 0;");
    let sk_bw = p.next_lbl("gvs_skbw");
    p.line(&format!("setp.lt.u32 %p0, %row, %N; @!%p0 bra {};", sk_bw));
    let bw_row = p.next_lbl("gvs_bwr");
    let bw_dn = p.next_lbl("gvs_bwdn");
    p.line(&format!("@!%p_g128_any bra {};", bw_row));
    p.line("shr.u32 %r4, %b, 2; and.b32 %r5, %b, 3; mad.lo.u32 %r6, %nt16, %n_k_grps_w, %r4;");
    p.line("selp.u32 %r7, 4160, 2080, %p_twin; mul.wide.u32 %rd0, %r6, %r7; add.u64 %rd1, %rd_wg, %rd0;");
    p.line("mul.wide.u32 %rd2, %r6, 2080; add.u64 %rd2, %rd_wu, %rd2; add.u64 %rd3, %rd1, 2080; selp.u64 %rd2, %rd3, %rd2, %p_twin;");
    p.line("shl.b32 %r8, %r5, 9; mad.lo.u32 %r8, %row16, 32, %r8; shl.b32 %r9, %u_idx, 2; add.u32 %r8, %r8, %r9; add.u32 %r8, %r8, 32; cvt.u64.u32 %rd4, %r8;");
    let wg_ld_op = if is_ampere_plus {
        "ld.global.L2::cache_hint.s32 %s_wg, [%rd3], %pol_w;"
    } else {
        "ld.global.cs.s32 %s_wg, [%rd3];"
    };
    let wu_ld_op = if is_ampere_plus {
        "ld.global.L2::cache_hint.s32 %s_wu, [%rd3], %pol_w;"
    } else {
        "ld.global.cs.s32 %s_wu, [%rd3];"
    };
    let xs_ld_op = if is_ampere_plus {
        "ld.global.nc.L2::cache_hint.s32 %s_x, [%rd0], %pol_act;"
    } else {
        "ld.global.nc.s32 %s_x, [%rd0];"
    };
    p.line(&format!("add.u64 %rd3, %rd1, %rd4; {}", wg_ld_op));
    p.line(&format!("add.u64 %rd3, %rd2, %rd4; {}", wu_ld_op));
    p.line(&format!("bra {};", bw_dn));
    p.lbl(&bw_row);
    p.line("mad.lo.u32 %r3, %K, 16, 64; mad.wide.u32 %rd1, %nt16, %r3, %rd_wg; mad.wide.u32 %rd2, %nt16, %r3, %rd_wu;");
    p.line("shl.b32 %r8, %b, 9; mad.lo.u32 %r8, %row16, 32, %r8; shl.b32 %r9, %u_idx, 2; add.u32 %r8, %r8, %r9; add.u32 %r8, %r8, 64; cvt.u64.u32 %rd4, %r8;");
    p.line(&format!("add.u64 %rd3, %rd1, %rd4; {}", wg_ld_op));
    p.line(&format!("add.u64 %rd3, %rd2, %rd4; {}", wu_ld_op));
    p.lbl(&bw_dn);
    p.lbl(&sk_bw);

    p.line("shl.b32 %r9, %b, 5; shl.b32 %r10, %u_idx, 2; add.u32 %r9, %r9, %r10;");
    for m in 0..4usize {
        if m > 0 {
            p.line(&format!("setp.le.u32 %p0, %M, {}; @%p0 bra gvs_skdp_{};", m, m));
        }
        p.line(&format!("mad.wide.u32 %rd0, {}, %K, %rd_x; cvt.u64.u32 %rd1, %r9; add.u64 %rd0, %rd0, %rd1; {}", m, xs_ld_op));
        p.line(&format!("dp4a.s32.s32 %accg{}, %s_wg, %s_x, %accg{};", m, m));
        p.line(&format!("dp4a.s32.s32 %accu{}, %s_wu, %s_x, %accu{};", m, m));
        if m > 0 {
            p.lbl(&format!("gvs_skdp_{}", m));
        }
    }

    p.line("and.b32 %r10, %b, 3; setp.eq.u32 %p0, %r10, 3; add.u32 %r11, %b, 1; setp.ge.u32 %p1, %r11, %n_blocks;");
    p.line("or.pred %p0, %p0, %p1; or.pred %p0, %p0, %p_act_g32; and.pred %p0, %p0, %p_f32_acc;");
    let no_fl = p.next_lbl("gvs_nofl");
    p.line(&format!("@!%p0 bra {};", no_fl));
    p.line("shr.u32 %r12, %b, 2;");
    let fl_dwdn = p.next_lbl("gvs_fldwdn");
    p.line("setp.lt.u32 %p0, %row, %N; and.pred %p0, %p0, %p_g128_any;");
    p.line(&format!("@!%p0 bra {};", fl_dwdn));
    p.line("mad.lo.u32 %r6, %nt16, %n_k_grps_w, %r12; selp.u32 %r7, 4160, 2080, %p_twin; mul.wide.u32 %rd0, %r6, %r7; add.u64 %rd1, %rd_wg, %rd0;");
    p.line("mul.wide.u32 %rd2, %r6, 2080; add.u64 %rd2, %rd_wu, %rd2; add.u64 %rd3, %rd1, 2080; selp.u64 %rd2, %rd3, %rd2, %p_twin;");
    p.line("mul.wide.u32 %rd4, %row16, 2; add.u64 %rd1, %rd1, %rd4; add.u64 %rd2, %rd2, %rd4;");
    p.line("ld.global.nc.u16 %r13, [%rd1]; mov.b32 {%h0, %h1}, %r13; cvt.f32.f16 %dwg, %h0;");
    p.line("ld.global.nc.u16 %r13, [%rd2]; mov.b32 {%h0, %h1}, %r13; cvt.f32.f16 %dwu, %h0;");
    p.lbl(&fl_dwdn);
    p.line("selp.u32 %r13, %b, %r12, %p_act_g32;");
    p.line("selp.u32 %r15, 0, %r13, %p_act_row;");
    for m in 0..4usize {
        if m > 0 {
            p.line(&format!("setp.le.u32 %p0, %M, {}; @%p0 bra gvs_skfl_{};", m, m));
        }
        p.line(&format!("mad.lo.u32 %r14, {}, %n_act_grps, %r15; mul.wide.u32 %rd0, %r14, 4; add.u64 %rd0, %rd_x_sc, %rd0; ld.global.nc.f32 %f2, [%rd0];", m));
        for (acc, res, dw) in [("%accg", "%resg", "%dwg"), ("%accu", "%resu", "%dwu")] {
            p.line(&format!("shfl.sync.bfly.b32 %pdot, {}{}, 4, 31, 4294967295; add.s32 {}{}, {}{}, %pdot;", acc, m, acc, m, acc, m));
            p.line(&format!("shfl.sync.bfly.b32 %pdot, {}{}, 2, 31, 4294967295; add.s32 {}{}, {}{}, %pdot;", acc, m, acc, m, acc, m));
            p.line(&format!("shfl.sync.bfly.b32 %pdot, {}{}, 1, 31, 4294967295; add.s32 {}{}, {}{}, %pdot;", acc, m, acc, m, acc, m));
            p.line(&format!("cvt.rn.f32.s32 %f0, {}{}; mul.f32 %f1, {}, %f2; fma.rn.f32 {}{}, %f0, %f1, {}{}; mov.s32 {}{}, 0;", acc, m, dw, res, m, res, m, acc, m));
        }
        if m > 0 {
            p.lbl(&format!("gvs_skfl_{}", m));
        }
    }
    p.lbl(&no_fl);
    p.line("add.u32 %b, %b, 1;");
    p.line(&format!("bra {};", b_loop));

    p.lbl(&b_end);
    let not_ar_ep = p.next_lbl("gvs_narep");
    p.line(&format!("@%p_f32_acc bra {};", not_ar_ep));
    for m in 0..4usize {
        if m > 0 {
            p.line(&format!("setp.le.u32 %p0, %M, {}; @%p0 bra gvs_skef_{};", m, m));
        }
        for (acc, res, dw) in [("%accg", "%resg", "%dwg"), ("%accu", "%resu", "%dwu")] {
            p.line(&format!("shfl.sync.bfly.b32 %pdot, {}{}, 4, 31, 4294967295; add.s32 {}{}, {}{}, %pdot;", acc, m, acc, m, acc, m));
            p.line(&format!("shfl.sync.bfly.b32 %pdot, {}{}, 2, 31, 4294967295; add.s32 {}{}, {}{}, %pdot;", acc, m, acc, m, acc, m));
            p.line(&format!("shfl.sync.bfly.b32 %pdot, {}{}, 1, 31, 4294967295; add.s32 {}{}, {}{}, %pdot;", acc, m, acc, m, acc, m));
            p.line(&format!("cvt.rn.f32.s32 %f0, {}{}; mul.f32 %f1, {}, %dx{}; mul.f32 {}{}, %f0, %f1;", acc, m, dw, m, res, m));
        }
        if m > 0 {
            p.lbl(&format!("gvs_skef_{}", m));
        }
    }
    p.lbl(&not_ar_ep);

    // Write SwiGLU/GeGLU outputs from u_idx == 0 into smem_act
    p.line("shl.b32 %r14, %warp_id, 2; add.u32 %r14, %r14, %r_lane;"); // local col 0..31 within sub-block
    p.line("mad.lo.u32 %r15, %r20, 32, %r14;"); // global col
    p.line("setp.eq.u32 %p0, %u_idx, 0; setp.lt.u32 %p1, %r15, %N; and.pred %p0, %p0, %p1;");
    let sk_act = p.next_lbl("gvs_skact");
    p.line(&format!("@!%p0 bra {};", sk_act));
    for m in 0..4usize {
        if m > 0 {
            p.line(&format!("setp.le.u32 %p1, %M, {}; @%p1 bra gvs_ska_{};", m, m));
        }
        p.line(&format!("mov.f32 %f0, %resg{}; mov.f32 %f1, %resu{};", m, m));
        let l_tanh = p.next_lbl(&format!("gvs_th_{}", m));
        let l_adn = p.next_lbl(&format!("gvs_adn_{}", m));
        p.line(&format!("@%p_tanh bra {};", l_tanh));
        // SwiGLU: g / (1 + ex2(-g * LOG2E)) * u
        p.line("mul.f32 %f2, %f0, 0fBFB8AA3B; ex2.approx.f32 %f2, %f2; add.f32 %f2, %f2, 0f3F800000; div.rn.f32 %f2, %f0, %f2;");
        p.line("setp.lt.f32 %p2, %f0, 0fC2200000; selp.f32 %f2, 0f00000000, %f2, %p2; mul.f32 %f3, %f2, %f1;");
        p.line(&format!("bra {};", l_adn));
        // GeGLU-tanh
        p.lbl(&l_tanh);
        p.line("mul.f32 %f2, %f0, %f0; mul.f32 %f2, %f2, %f0; fma.rn.f32 %f2, %f2, 0f3D372713, %f0;"); // 0.044715 = 0x3D372713
        p.line("mul.f32 %f2, %f2, 0f3F4C422A; abs.f32 %f4, %f2; min.f32 %f4, %f4, 0f41400000;"); // 0.79788456 = 0x3F4C422A
        p.line("mul.f32 %f5, %f4, 0fC038AA3B; ex2.approx.f32 %f5, %f5;"); // exp(-2*|v|)
        p.line("sub.f32 %f6, 0f3F800000, %f5; add.f32 %f7, 0f3F800000, %f5; div.rn.f32 %f6, %f6, %f7;");
        p.line("neg.f32 %f7, %f6; setp.lt.f32 %p2, %f2, 0f00000000; selp.f32 %f6, %f7, %f6, %p2;");
        p.line("add.f32 %f6, %f6, 0f3F800000; mul.f32 %f6, %f6, 0f3F000000; mul.f32 %f6, %f6, %f0; mul.f32 %f3, %f6, %f1;");
        p.lbl(&l_adn);
        let sk_wf = p.next_lbl(&format!("gvs_skwf_{}", m));
        p.line("not.pred %p2, %p_fwht; and.pred %p2, %p_wf32, %p2;");
        p.line(&format!("@!%p2 bra {};", sk_wf));
        p.line(&format!("mad.wide.u32 %rd0, {}, %N, 0; cvt.u64.u32 %rd1, %r15; add.u64 %rd0, %rd0, %rd1; shl.b64 %rd0, %rd0, 2; add.u64 %rd0, %rd_of32, %rd0; st.global.f32 [%rd0], %f3;", m));
        p.lbl(&sk_wf);
        p.line(&format!("shl.b32 %r17, %r18, 5; add.u32 %r17, %r17, %r14; mov.u64 %rd0, smem_act; mad.lo.u32 %r16, {}, %r21, %r17; mul.wide.u32 %rd1, %r16, 4; add.u64 %rd0, %rd0, %rd1; st.shared.f32 [%rd0], %f3;", m));
        if m > 0 {
            p.lbl(&format!("gvs_ska_{}", m));
        }
    }
    p.lbl(&sk_act);
    p.line("add.u32 %r18, %r18, 1; setp.lt.u32 %p0, %r18, %r19;");
    p.line(&format!("@%p0 bra {};", gvs_sub_l));
    p.line("bar.sync 0;");

    // Quantize from smem_act: warps 0..min(M,4)-1 handle row m directly!
    p.line("or.pred %p0, %p_wi8, %p_wf32; and.pred %p0, %p0, %p_fwht;");
    let gvs_fw_ep = p.next_lbl("gvs_fw_ep");
    p.line(&format!("@%p0 bra {};", gvs_fw_ep));
    p.line(&format!("@!%p_wi8 bra {};", exit_lbl));
    p.line("setp.ge.u32 %p0, %warp_id, %M; setp.ge.u32 %p1, %warp_id, 4; or.pred %p0, %p0, %p1;");
    p.line(&format!("@%p0 bra {};", exit_lbl));
    p.line("mov.u64 %rd0, smem_act; mad.lo.u32 %r0, %warp_id, 32, %lane; mul.wide.u32 %rd1, %r0, 4; add.u64 %rd0, %rd0, %rd1; ld.shared.f32 %f0, [%rd0];");
    p.line("abs.f32 %f1, %f0;");
    p.emit_warp_reduce_f32("%f1", "%f2", "max.f32", 16);
    p.line("div.rn.f32 %f2, %f1, 0f42FE0000;"); // d
    p.line("setp.gt.f32 %p0, %f1, 0f00000000; div.rn.f32 %f3, 0f42FE0000, %f1; selp.f32 %f3, %f3, 0f00000000, %p0;"); // id
    p.line("mul.f32 %f4, %f0, %f3;");
    p.emit_round_i8("%qs0", "%f4", "%f5", "%f6", "%p0");
    p.emit_pack_4_i8_lanes("%qs0", "%r1", "%r2");
    p.line("shl.b32 %r3, %b_out, 5; add.u32 %r3, %r3, %lane;");
    p.line("and.b32 %r4, %lane, 3; setp.eq.u32 %p0, %r4, 0; setp.lt.u32 %p1, %r3, %N; and.pred %p0, %p0, %p1;");
    let sk_qst = p.next_lbl("gvs_skqst");
    p.line(&format!("@!%p0 bra {};", sk_qst));
    p.line("mad.wide.u32 %rd0, %warp_id, %N, %rd_oq8; cvt.u64.u32 %rd1, %r3; add.u64 %rd0, %rd0, %rd1; st.global.u32 [%rd0], %r1;");
    p.lbl(&sk_qst);
    p.line("setp.eq.u32 %p0, %lane, 0; setp.lt.u32 %p1, %b_out, %n_out_g32; and.pred %p0, %p0, %p1;");
    p.line(&format!("@!%p0 bra {};", exit_lbl));
    p.line("mul.wide.u32 %rd0, %M, %N; add.u64 %rd0, %rd0, 255; and.b64 %rd0, %rd0, -256; add.u64 %rd_out_sc, %rd_oq8, %rd0;");
    p.line("mad.lo.u32 %r5, %warp_id, %n_out_g32, %b_out; mul.wide.u32 %rd1, %r5, 4; add.u64 %rd_out_sc, %rd_out_sc, %rd1; st.global.f32 [%rd_out_sc], %f2;");
    p.line(&format!("bra {};", exit_lbl));

    p.lbl(&gvs_fw_ep);
    p.line("setp.ge.u32 %p0, %warp_id, %M; setp.ge.u32 %p1, %warp_id, 4; or.pred %p0, %p0, %p1;");
    p.line(&format!("@%p0 bra {};", exit_lbl));
    p.line("mad.lo.u32 %r0, %warp_id, 128, 0; shl.b32 %r1, %lane, 2; add.u32 %r0, %r0, %r1; mul.wide.u32 %rd0, %r0, 4; mov.u64 %rd1, smem_act; add.u64 %rd0, %rd0, %rd1;");
    p.line("ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];");
    p.emit_fwht_128_4f("%f0", "%f1", "%f2", "%f3", "%lane", "%f8", "%f9", "%f10", "%r10", "%p2");
    p.line("shl.b32 %r3, %b_out, 7; add.u32 %r3, %r3, %r1;"); // global col = b_out*128 + lane*4
    let gvs_fw_sk32 = p.next_lbl("gvs_fwsk32");
    p.line(&format!("@!%p_wf32 bra {};", gvs_fw_sk32));
    p.line("mad.wide.u32 %rd0, %warp_id, %N, 0; cvt.u64.u32 %rd1, %r3; add.u64 %rd0, %rd0, %rd1; shl.b64 %rd0, %rd0, 2; add.u64 %rd0, %rd_of32, %rd0;");
    p.line("st.global.v4.f32 [%rd0], {%f0, %f1, %f2, %f3};");
    p.lbl(&gvs_fw_sk32);
    p.line(&format!("@!%p_wi8 bra {};", exit_lbl));
    for c in 0..4usize {
        p.line(&format!("abs.f32 %f{}, %f{};", 4 + c, c));
    }
    p.line("max.f32 %f4, %f4, %f5; max.f32 %f6, %f6, %f7; max.f32 %f4, %f4, %f6;");
    let gvs_fw_n128 = p.next_lbl("gvs_fwn128");
    let gvs_fw_rdo = p.next_lbl("gvs_fwrdo");
    p.line(&format!("@!%p_out_g128 bra {};", gvs_fw_n128));
    p.emit_warp_reduce_f32("%f4", "%f5", "max.f32", 16);
    p.line(&format!("bra {};", gvs_fw_rdo));
    p.lbl(&gvs_fw_n128);
    p.emit_warp_reduce_f32("%f4", "%f5", "max.f32", 4);
    p.lbl(&gvs_fw_rdo);
    p.line("div.rn.f32 %f5, %f4, 0f42FE0000;");
    p.line("setp.gt.f32 %p0, %f4, 0f00000000; div.rn.f32 %f6, 0f42FE0000, %f4; selp.f32 %f6, %f6, 0f00000000, %p0;");
    for c in 0..4usize {
        p.line(&format!("mul.f32 %f7, %f{}, %f6;", c));
        p.emit_round_i8(&format!("%qs{}", c), "%f7", "%f8", "%f9", "%p0");
    }
    p.line("and.b32 %r4, %qs0, 255; bfi.b32 %r4, %qs1, %r4, 8, 8; bfi.b32 %r4, %qs2, %r4, 16, 8; bfi.b32 %r4, %qs3, %r4, 24, 8;");
    p.line("mad.wide.u32 %rd0, %warp_id, %N, %rd_oq8; cvt.u64.u32 %rd1, %r3; add.u64 %rd0, %rd0, %rd1; st.global.u32 [%rd0], %r4;");
    p.line("setp.eq.u32 %p0, %lane, 0; and.b32 %r5, %lane, 7; setp.eq.u32 %p1, %r5, 0;");
    p.line("and.pred %p2, %p0, %p_out_g128; not.pred %p3, %p_out_g128; and.pred %p3, %p1, %p3; or.pred %p0, %p2, %p3;");
    p.line(&format!("@!%p0 bra {};", exit_lbl));
    p.line("mul.wide.u32 %rd0, %M, %N; add.u64 %rd0, %rd0, 255; and.b64 %rd0, %rd0, -256; add.u64 %rd_out_sc, %rd_oq8, %rd0;");
    p.line("shr.u32 %r6, %N, 7; selp.u32 %r6, %r6, %n_out_g32, %p_out_g128;");
    p.line("shl.b32 %r7, %b_out, 2; shr.u32 %r8, %lane, 3; add.u32 %r7, %r7, %r8; selp.u32 %r7, %b_out, %r7, %p_out_g128;");
    p.line("mad.lo.u32 %r9, %warp_id, %r6, %r7; mul.wide.u32 %rd1, %r9, 4; add.u64 %rd_out_sc, %rd_out_sc, %rd1; st.global.f32 [%rd_out_sc], %f5;");

    p.lbl(&exit_lbl);
    p.line("ret;");
    p.raw("}\n");
}


/// Vectorized (`v4.u32`, 1 warp = 16 rows, `lane * 16` contiguous coalesced loads, `64` thr/CTA)
/// DP4A GEMV for `M = 1..4` (`K % 128 == 0`, supports `GpuTcI8Group128` + `GpuTcI8Row` + `grid.z` Split-K).
pub(super) fn emit_gemv_dp4a_v4_impl(
    p: &mut PtxBuf,
    is_qkv: bool,
    is_ampere_plus: bool,
    profile_clocks: bool,
) {
    let name = if is_qkv {
        "gemv_qkv_i8_dp4a_v4"
    } else {
        "gemv_i8_dp4a_v4"
    };
    p.raw(&format!(".visible .entry {}(", name));
    if is_qkv {
        p.raw("    .param .u64 p_wq_ptr, .param .u64 p_wk_ptr, .param .u64 p_wv_ptr,");
        p.raw("    .param .u64 p_x_i8_ptr,");
        p.raw("    .param .u64 p_bq_ptr, .param .u64 p_bk_ptr, .param .u64 p_bv_ptr,");
        p.raw("    .param .u64 p_oq_ptr, .param .u64 p_ok_ptr, .param .u64 p_ov_ptr,");
        if profile_clocks {
            p.raw("    .param .u32 p_M, .param .u32 p_Nq, .param .u32 p_Nk, .param .u32 p_Nv, .param .u32 p_K, .param .u32 p_flags, .param .u64 p_clock_prof_ptr");
        } else {
            p.raw("    .param .u32 p_M, .param .u32 p_Nq, .param .u32 p_Nk, .param .u32 p_Nv, .param .u32 p_K, .param .u32 p_flags");
        }
    } else {
        p.raw("    .param .u64 p_w_ptr, .param .u64 p_x_i8_ptr, .param .u64 p_bias_ptr, .param .u64 p_out_ptr,");
        if profile_clocks {
            p.raw("    .param .u32 p_M, .param .u32 p_N, .param .u32 p_K, .param .u32 p_flags, .param .u64 p_x_sc_ptr, .param .u64 p_clock_prof_ptr");
        } else {
            p.raw("    .param .u32 p_M, .param .u32 p_N, .param .u32 p_K, .param .u32 p_flags, .param .u64 p_x_sc_ptr");
        }
    }
    p.raw(")");
    p.raw("{");
    p.line(".shared .align 4 .f32 smem_warp[64];");
    p.line(".reg .pred %p<12>, %p_add_res, %p_g128, %p_act_row, %p_act_g128, %p_act_g32, %p_bias, %p_splitk, %p_in_row;");
    p.line(".reg .pred %p_m<4>;");
    p.line(".reg .u32 %ltid, %warp_id, %lane, %row16, %half, %nt16, %row, %M, %N, %K, %flags;");
    p.line(".reg .u32 %n_kg, %n_act_grps, %split_k, %slice_id, %kg, %kg_end, %w_step, %r<20>;");
    if is_qkv {
        p.line(".reg .u32 %Nq, %Nk, %Nv, %qt, %kt, %qkt;");
    }
    p.line(".reg .u32 %wv<16>, %xv<16>;");
    p.line(".reg .s32 %acc, %pdot;");
    p.line(".reg .b16 %h<2>;");
    p.line(".reg .f32 %dx<4>, %res<4>, %dw, %sx, %f<8>;");
    p.line(".reg .u64 %rd_w, %rd_x, %rd_bias, %rd_out, %rd_x_sc, %rd_w_blk, %rd_w_sc, %rd_xm<4>, %rd<8>;");
    if is_ampere_plus {
        p.line(".reg .b64 %pol_w;");
    }
    if profile_clocks {
        emit_clk_decls(p);
    }

    let exit_lbl = p.next_lbl("gv4_exit");
    p.line("mov.u32 %ltid, %tid.x; shr.u32 %warp_id, %ltid, 5; and.b32 %lane, %ltid, 31;");
    if profile_clocks {
        p.line("setp.ne.u32 %p_clk, %ltid, %ltid;");
    }
    p.line("shr.u32 %row16, %lane, 1; and.b32 %half, %lane, 1;");
    p.line("ld.param.u64 %rd_x, [p_x_i8_ptr]; ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %flags, [p_flags];");
    p.line("mov.u32 %r0, %ctaid.x;");
    if is_qkv {
        p.line("ld.param.u32 %Nq, [p_Nq]; ld.param.u32 %Nk, [p_Nk]; ld.param.u32 %Nv, [p_Nv];");
        p.line("add.u32 %qt, %Nq, 15; shr.u32 %qt, %qt, 4;");
        p.line("add.u32 %kt, %Nk, 15; shr.u32 %kt, %kt, 4;");
        p.line("add.u32 %qkt, %qt, %kt;");
        let lk = p.next_lbl("gv4_k");
        let lv = p.next_lbl("gv4_v");
        let ldn = p.next_lbl("gv4_dn");
        p.line("setp.lt.u32 %p0, %r0, %qt;");
        p.line(&format!("@!%p0 bra {};", lk));
        p.line("ld.param.u64 %rd_w, [p_wq_ptr]; ld.param.u64 %rd_bias, [p_bq_ptr]; ld.param.u64 %rd_out, [p_oq_ptr]; mov.u32 %N, %Nq; mov.u32 %nt16, %r0; and.b32 %r1, %flags, 8;");
        p.line(&format!("bra {};", ldn));
        p.lbl(&lk);
        p.line("setp.lt.u32 %p0, %r0, %qkt;");
        p.line(&format!("@!%p0 bra {};", lv));
        p.line("ld.param.u64 %rd_w, [p_wk_ptr]; ld.param.u64 %rd_bias, [p_bk_ptr]; ld.param.u64 %rd_out, [p_ok_ptr]; mov.u32 %N, %Nk; sub.u32 %nt16, %r0, %qt; and.b32 %r1, %flags, 16;");
        p.line(&format!("bra {};", ldn));
        p.lbl(&lv);
        p.line("ld.param.u64 %rd_w, [p_wv_ptr]; ld.param.u64 %rd_bias, [p_bv_ptr]; ld.param.u64 %rd_out, [p_ov_ptr]; mov.u32 %N, %Nv; sub.u32 %nt16, %r0, %qkt; and.b32 %r1, %flags, 32;");
        p.lbl(&ldn);
        p.line("setp.ne.u32 %p_add_res, %M, %M; setp.ne.u32 %p_g128, %r1, 0;");
        p.line("and.b32 %r1, %flags, 1; setp.ne.u32 %p_act_row, %r1, 0;");
        p.line("and.b32 %r1, %flags, 4; setp.ne.u32 %p_act_g32, %r1, 0;");
    } else {
        p.line("ld.param.u64 %rd_w, [p_w_ptr]; ld.param.u64 %rd_bias, [p_bias_ptr]; ld.param.u64 %rd_out, [p_out_ptr]; ld.param.u32 %N, [p_N];");
        p.line("mov.u32 %nt16, %r0;");
        p.line("and.b32 %r1, %flags, 2; setp.ne.u32 %p_add_res, %r1, 0;");
        p.line("and.b32 %r1, %flags, 16; setp.ne.u32 %p_g128, %r1, 0;");
        p.line("and.b32 %r1, %flags, 32; setp.ne.u32 %p_act_row, %r1, 0;");
        p.line("and.b32 %r1, %flags, 128; setp.ne.u32 %p_act_g32, %r1, 0;");
    }

    p.line("shl.b32 %r0, %nt16, 4; setp.ge.u32 %p0, %r0, %N;");
    p.line(&format!("@%p0 bra {};", exit_lbl));
    p.line("add.u32 %row, %r0, %row16; setp.lt.u32 %p_in_row, %row, %N;");
    if profile_clocks {
        emit_clk_init(p);
    }

    p.line("not.pred %p1, %p_act_row; not.pred %p2, %p_act_g32;");
    p.line("and.pred %p_act_g128, %p1, %p2;");
    p.line("not.pred %p3, %p_act_g128; and.pred %p_act_g32, %p1, %p3;");
    p.line("shr.u32 %n_kg, %K, 7; shr.u32 %r1, %K, 5;");
    p.line("selp.u32 %r2, %r1, 1, %p_act_g32; selp.u32 %n_act_grps, %n_kg, %r2, %p_act_g128;");

    p.line("mov.u32 %split_k, %nctaid.z; mov.u32 %slice_id, %ctaid.z;");
    p.line("setp.gt.u32 %p_splitk, %split_k, 1;");
    p.line("mul.lo.u32 %r0, %slice_id, %n_kg; div.u32 %r0, %r0, %split_k;");
    p.line("add.u32 %r1, %slice_id, 1; mul.lo.u32 %r1, %r1, %n_kg; div.u32 %kg_end, %r1, %split_k;");
    p.line("add.u32 %kg, %r0, %warp_id;");
    p.line("setp.ne.u64 %p_bias, %rd_bias, 0;");
    if is_qkv {
        p.line("mul.wide.u32 %rd0, %M, %K; add.u64 %rd0, %rd0, 255; and.b64 %rd0, %rd0, -256; add.u64 %rd_x_sc, %rd_x, %rd0;");
    } else {
        p.line("ld.param.u64 %rd_x_sc, [p_x_sc_ptr]; setp.eq.u64 %p0, %rd_x_sc, 0;");
        p.line("@%p0 mul.wide.u32 %rd0, %M, %K; @%p0 add.u64 %rd0, %rd0, 255; @%p0 and.b64 %rd0, %rd0, -256; @%p0 add.u64 %rd_x_sc, %rd_x, %rd0;");
    }

    for m in 0..4usize {
        p.line(&format!("setp.gt.u32 %p_m{}, %M, {};", m, m));
        p.line(&format!("mov.f32 %res{}, 0f00000000;", m));
        p.line(&format!("mov.f32 %dx{}, 0f3F800000;", m));
        p.line(&format!(
            "and.pred %p0, %p_m{}, %p_act_row; mul.wide.u32 %rd0, {}, 4; add.u64 %rd0, %rd_x_sc, %rd0; @%p0 ld.global.nc.f32 %dx{}, [%rd0];",
            m, m, m
        ));
        p.line(&format!("mad.wide.u32 %rd0, {}, %K, %rd_x;", m));
        p.line("shl.b32 %r2, %kg, 7; shl.b32 %r3, %half, 4; add.u32 %r2, %r2, %r3; cvt.u64.u32 %rd1, %r2;");
        p.line(&format!("add.u64 %rd_xm{}, %rd0, %rd1;", m));
    }

    // Weight pointer & scale initialization (g128 vs GpuTcI8Row)
    p.line("mov.f32 %dw, 0f3F800000;");
    let l_row_init = p.next_lbl("gv4_rinit");
    let l_init_dn = p.next_lbl("gv4_idn");
    p.line(&format!("@!%p_g128 bra {};", l_row_init));
    p.line("mad.lo.u32 %r2, %nt16, %n_kg, %kg; mul.wide.u32 %rd0, %r2, 2080; add.u64 %rd0, %rd_w, %rd0;");
    p.line("mul.wide.u32 %rd1, %row16, 2; add.u64 %rd_w_sc, %rd0, %rd1;");
    p.line("shl.b32 %r3, %lane, 4; add.u32 %r3, %r3, 32; cvt.u64.u32 %rd1, %r3; add.u64 %rd_w_blk, %rd0, %rd1;");
    p.line("mov.u32 %w_step, 4160;");
    p.line(&format!("bra {};", l_init_dn));
    p.lbl(&l_row_init);
    p.line("mad.lo.u32 %r2, %K, 16, 64; mad.wide.u32 %rd0, %nt16, %r2, %rd_w;");
    p.line("mul.wide.u32 %rd1, %row16, 4; add.u64 %rd1, %rd0, %rd1; @%p_in_row ld.global.nc.f32 %dw, [%rd1];");
    p.line("shl.b32 %r3, %kg, 11; shl.b32 %r4, %lane, 4; add.u32 %r3, %r3, %r4; add.u32 %r3, %r3, 64; cvt.u64.u32 %rd1, %r3; add.u64 %rd_w_blk, %rd0, %rd1;");
    p.line("mov.u32 %w_step, 4096;");
    p.lbl(&l_init_dn);
    if is_ampere_plus {
        p.line("createpolicy.fractional.L2::evict_first.b64 %pol_w, 1.0;");
    }

    let kg_loop = p.next_lbl("gv4_kgl");
    let kg_done = p.next_lbl("gv4_kgd");
    p.lbl(&kg_loop);
    p.line("setp.ge.u32 %p0, %kg, %kg_end;");
    p.line(&format!("@%p0 bra {};", kg_done));

    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    let sk_g128_sc = p.next_lbl("gv4_skgsc");
    p.line("and.pred %p0, %p_g128, %p_in_row;");
    p.line(&format!("@!%p0 bra {};", sk_g128_sc));
    p.line("ld.global.nc.u16 %r1, [%rd_w_sc]; mov.b32 {%h0, %h1}, %r1; cvt.f32.f16 %dw, %h0;");
    p.lbl(&sk_g128_sc);
    p.line("add.u64 %rd_w_sc, %rd_w_sc, 4160;");

    for sb in 0..4usize {
        let base = sb * 4;
        if is_ampere_plus {
            p.line(&format!(
                "ld.global.L2::cache_hint.v4.u32 {{%wv{}, %wv{}, %wv{}, %wv{}}}, [%rd_w_blk+{}], %pol_w;",
                base,
                base + 1,
                base + 2,
                base + 3,
                sb * 512
            ));
        } else {
            p.line(&format!(
                "ld.global.cs.v4.u32 {{%wv{}, %wv{}, %wv{}, %wv{}}}, [%rd_w_blk+{}];",
                base,
                base + 1,
                base + 2,
                base + 3,
                sb * 512
            ));
        }
    }
    if profile_clocks {
        emit_clk_end_b32(
            p,
            "%clk_t1",
            "%clk_t0",
            "%clk_gmem",
            &["%wv0".to_string(), "%wv8".to_string(), "%wv15".to_string()],
        );
    }

    for m in 0..4usize {
        let sk_m = p.next_lbl(&format!("gv4_skm_{}", m));
        if m > 0 {
            p.line(&format!("@!%p_m{} bra {};", m, sk_m));
        }
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        for sb in 0..4usize {
            let base = sb * 4;
            p.line(&format!(
                "ld.global.nc.v4.u32 {{%xv{}, %xv{}, %xv{}, %xv{}}}, [%rd_xm{}+{}];",
                base,
                base + 1,
                base + 2,
                base + 3,
                m,
                sb * 32
            ));
        }
        if profile_clocks {
            emit_clk_end_b32(
                p,
                "%clk_t1",
                "%clk_t0",
                "%clk_gmem",
                &["%xv0".to_string(), "%xv8".to_string(), "%xv15".to_string()],
            );
        }
        let l_g32 = p.next_lbl(&format!("gv4_g32_{}", m));
        let l_mdn = p.next_lbl(&format!("gv4_mdn_{}", m));
        p.line(&format!("@%p_act_g32 bra {};", l_g32));
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.line("mov.s32 %acc, 0;");
        for idx in 0..16usize {
            p.line(&format!("dp4a.s32.s32 %acc, %wv{}, %xv{}, %acc;", idx, idx));
        }
        p.line("shfl.sync.bfly.b32 %pdot, %acc, 1, 31, 4294967295; add.s32 %acc, %acc, %pdot;");
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_mma", &["%acc".to_string()]);
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.line("cvt.rn.f32.s32 %f0, %acc;");
        p.line("mov.f32 %sx, 0f3F800000;");
        let sk_sx = p.next_lbl(&format!("gv4_sksx_{}", m));
        p.line(&format!("@%p_act_row bra {};", sk_sx));
        p.line(&format!(
            "mad.lo.u32 %r2, {}, %n_act_grps, %kg; mul.wide.u32 %rd0, %r2, 4; add.u64 %rd0, %rd_x_sc, %rd0; ld.global.nc.f32 %sx, [%rd0];",
            m
        ));
        p.lbl(&sk_sx);
        p.line("mul.f32 %f1, %dw, %sx;");
        p.line(&format!("fma.rn.f32 %res{}, %f0, %f1, %res{};", m, m));
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        }
        p.line(&format!("bra {};", l_mdn));

        p.lbl(&l_g32);
        p.line(&format!("mad.lo.u32 %r2, {}, %n_act_grps, 0; shl.b32 %r3, %kg, 2; add.u32 %r2, %r2, %r3;", m));
        for sb in 0..4usize {
            if profile_clocks {
                emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
            }
            p.line("mov.s32 %acc, 0;");
            for j in 0..4usize {
                let idx = sb * 4 + j;
                p.line(&format!("dp4a.s32.s32 %acc, %wv{}, %xv{}, %acc;", idx, idx));
            }
            p.line("shfl.sync.bfly.b32 %pdot, %acc, 1, 31, 4294967295; add.s32 %acc, %acc, %pdot;");
            if profile_clocks {
                emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_mma", &["%acc".to_string()]);
                emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
            }
            p.line("cvt.rn.f32.s32 %f0, %acc;");
            p.line(&format!("add.u32 %r4, %r2, {}; mul.wide.u32 %rd0, %r4, 4; add.u64 %rd0, %rd_x_sc, %rd0; ld.global.nc.f32 %sx, [%rd0];", sb));
            p.line("mul.f32 %f1, %dw, %sx;");
            p.line(&format!("fma.rn.f32 %res{}, %f0, %f1, %res{};", m, m));
            if profile_clocks {
                emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
            }
        }
        p.lbl(&l_mdn);
        p.line(&format!("add.u64 %rd_xm{}, %rd_xm{}, 256;", m, m));
        if m > 0 {
            p.lbl(&sk_m);
        }
    }

    p.line("cvt.u64.u32 %rd0, %w_step; add.u64 %rd_w_blk, %rd_w_blk, %rd0;");
    p.line("add.u32 %kg, %kg, 2;");
    p.line(&format!("bra {};", kg_loop));
    p.lbl(&kg_done);

    // Combine Warp 1 -> Warp 0 in smem_warp
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("setp.eq.u32 %p0, %warp_id, 1; setp.eq.u32 %p1, %half, 0; and.pred %p0, %p0, %p1; and.pred %p0, %p0, %p_in_row;");
    let sk_w1 = p.next_lbl("gv4_skw1");
    p.line(&format!("@!%p0 bra {};", sk_w1));
    p.line("mov.u64 %rd0, smem_warp; mul.wide.u32 %rd1, %row16, 4; add.u64 %rd0, %rd0, %rd1;");
    for m in 0..4usize {
        p.line(&format!(
            "@%p_m{} st.shared.f32 [%rd0+{}], %res{};",
            m, m * 64, m
        ));
    }
    p.lbl(&sk_w1);
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_smem");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("bar.sync 0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }

    p.line("setp.eq.u32 %p0, %warp_id, 0; setp.eq.u32 %p1, %half, 0; and.pred %p0, %p0, %p1; and.pred %p0, %p0, %p_in_row;");
    p.line(&format!("@!%p0 bra {};", exit_lbl));
    p.line("mov.u64 %rd0, smem_warp; mul.wide.u32 %rd1, %row16, 4; add.u64 %rd0, %rd0, %rd1;");
    p.line("mov.f32 %f2, 0f00000000;");
    p.line("@%p_bias mul.wide.u32 %rd2, %row, 4; @%p_bias add.u64 %rd2, %rd_bias, %rd2; @%p_bias ld.global.nc.f32 %f2, [%rd2];");
    p.line("not.pred %p2, %p_splitk; and.pred %p3, %p_bias, %p2; and.pred %p4, %p_add_res, %p2;");
    p.line("mul.wide.u32 %rd3, %M, %N; shl.b64 %rd3, %rd3, 2; cvt.u64.u32 %rd4, %slice_id; mul.lo.u64 %rd3, %rd3, %rd4; @%p_splitk add.u64 %rd_out, %rd_out, %rd3;");

    for m in 0..4usize {
        let sk_om = p.next_lbl(&format!("gv4_skom_{}", m));
        if m > 0 {
            p.line(&format!("@!%p_m{} bra {};", m, sk_om));
        }
        p.line(&format!("ld.shared.f32 %f0, [%rd0+{}]; add.f32 %f1, %res{}, %f0;", m * 64, m));
        p.line(&format!("@%p_act_row mul.f32 %f1, %f1, %dx{};", m));
        p.line("@%p3 add.f32 %f1, %f1, %f2;");
        p.line(&format!("mad.wide.u32 %rd4, {}, %N, 0; cvt.u64.u32 %rd5, %row; add.u64 %rd4, %rd4, %rd5; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd_out, %rd4;", m));
        p.line("@%p4 ld.global.f32 %f3, [%rd4]; @%p4 add.f32 %f1, %f1, %f3;");
        p.line("st.global.f32 [%rd4], %f1;");
        if m > 0 {
            p.lbl(&sk_om);
        }
    }
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }

    p.lbl(&exit_lbl);
    if profile_clocks {
        emit_clk_flush(p, if is_qkv { 5 } else { 4 });
    }
    p.line("ret;");
    p.raw("}\n");
}

/// Vectorized (`v4.u32`, 1 warp = 16 rows, `lane * 16` coalesced Gate+Up loads, `64` thr/CTA)
/// DP4A Fused Gate+Up GEMV emitting `[split_k, M, N]` Gate/Up f32 partials for `splitk_reduce_swiglu_i8`.
pub(super) fn emit_gemv_gate_up_swiglu_i8_dp4a_v4(
    p: &mut PtxBuf,
    is_ampere_plus: bool,
    profile_clocks: bool,
) {
    p.raw(".visible .entry gemv_gate_up_swiglu_i8_dp4a_v4(");
    p.raw("    .param .u64 p_wg_ptr, .param .u64 p_wu_ptr, .param .u64 p_x_i8_ptr, .param .u64 p_part_gate_ptr, .param .u64 p_part_up_ptr,");
    if profile_clocks {
        p.raw("    .param .u32 p_M, .param .u32 p_N, .param .u32 p_K, .param .u32 p_flags, .param .u64 p_clock_prof_ptr");
    } else {
        p.raw("    .param .u32 p_M, .param .u32 p_N, .param .u32 p_K, .param .u32 p_flags");
    }
    p.raw(")");
    p.raw("{");
    p.line(".shared .align 4 .f32 smem_warp[128];"); // [0..63]=gate, [64..127]=up
    p.line(".reg .pred %p<12>, %p_g128, %p_twin, %p_g128_any, %p_act_row, %p_act_g128, %p_act_g32, %p_in_row;");
    p.line(".reg .pred %p_m<4>;");
    p.line(".reg .u32 %ltid, %warp_id, %lane, %row16, %half, %nt16, %row, %M, %N, %K, %flags;");
    p.line(".reg .u32 %n_kg, %n_act_grps, %split_k, %slice_id, %kg, %kg_end, %w_step, %r<20>;");
    p.line(".reg .u32 %wvg<16>, %wvu<16>, %xv<16>;");
    p.line(".reg .s32 %acc, %pdot;");
    p.line(".reg .b16 %h<2>;");
    p.line(".reg .f32 %dx<4>, %resg<4>, %resu<4>, %dwg, %dwu, %sx, %f<8>;");
    p.line(".reg .u64 %rd_wg, %rd_wu, %rd_x, %rd_pg, %rd_pu, %rd_x_sc, %rd_wg_blk, %rd_wu_blk, %rd_wg_sc, %rd_wu_sc, %rd_xm<4>, %rd<8>;");
    if is_ampere_plus {
        p.line(".reg .b64 %pol_w;");
    }
    if profile_clocks {
        emit_clk_decls(p);
    }

    let exit_lbl = p.next_lbl("gvgu4_exit");
    p.line("mov.u32 %ltid, %tid.x; shr.u32 %warp_id, %ltid, 5; and.b32 %lane, %ltid, 31;");
    if profile_clocks {
        p.line("setp.ne.u32 %p_clk, %ltid, %ltid;");
    }
    p.line("shr.u32 %row16, %lane, 1; and.b32 %half, %lane, 1;");
    p.line("ld.param.u64 %rd_wg, [p_wg_ptr]; ld.param.u64 %rd_wu, [p_wu_ptr]; ld.param.u64 %rd_x, [p_x_i8_ptr];");
    p.line("ld.param.u64 %rd_pg, [p_part_gate_ptr]; ld.param.u64 %rd_pu, [p_part_up_ptr];");
    p.line("ld.param.u32 %M, [p_M]; ld.param.u32 %N, [p_N]; ld.param.u32 %K, [p_K]; ld.param.u32 %flags, [p_flags];");

    p.line("mov.u32 %nt16, %ctaid.x; shl.b32 %r0, %nt16, 4; setp.ge.u32 %p0, %r0, %N;");
    p.line(&format!("@%p0 bra {};", exit_lbl));
    p.line("add.u32 %row, %r0, %row16; setp.lt.u32 %p_in_row, %row, %N;");
    if profile_clocks {
        emit_clk_init(p);
    }

    p.line("and.b32 %r0, %flags, 64; setp.ne.u32 %p_g128, %r0, 0;");
    p.line("and.b32 %r0, %flags, 128; setp.ne.u32 %p_twin, %r0, 0;");
    p.line("or.pred %p_g128_any, %p_g128, %p_twin;");
    p.line("and.b32 %r0, %flags, 256; setp.ne.u32 %p_act_row, %r0, 0;");
    p.line("and.b32 %r0, %flags, 1024; setp.ne.u32 %p_act_g32, %r0, 0;");
    p.line("not.pred %p1, %p_act_row; not.pred %p2, %p_act_g32; and.pred %p_act_g128, %p1, %p2;");
    p.line("not.pred %p3, %p_act_g128; and.pred %p_act_g32, %p1, %p3;");

    p.line("shr.u32 %n_kg, %K, 7; shr.u32 %r1, %K, 5;");
    p.line("selp.u32 %r2, %r1, 1, %p_act_g32; selp.u32 %n_act_grps, %n_kg, %r2, %p_act_g128;");
    p.line("mov.u32 %split_k, %nctaid.z; mov.u32 %slice_id, %ctaid.z;");
    p.line("mul.lo.u32 %r0, %slice_id, %n_kg; div.u32 %r0, %r0, %split_k;");
    p.line("add.u32 %r1, %slice_id, 1; mul.lo.u32 %r1, %r1, %n_kg; div.u32 %kg_end, %r1, %split_k;");
    p.line("add.u32 %kg, %r0, %warp_id;");
    p.line("mul.wide.u32 %rd0, %M, %K; add.u64 %rd0, %rd0, 255; and.b64 %rd0, %rd0, -256; add.u64 %rd_x_sc, %rd_x, %rd0;");

    for m in 0..4usize {
        p.line(&format!("setp.gt.u32 %p_m{}, %M, {};", m, m));
        p.line(&format!("mov.f32 %resg{}, 0f00000000; mov.f32 %resu{}, 0f00000000;", m, m));
        p.line(&format!("mov.f32 %dx{}, 0f3F800000;", m));
        p.line(&format!(
            "and.pred %p0, %p_m{}, %p_act_row; mul.wide.u32 %rd0, {}, 4; add.u64 %rd0, %rd_x_sc, %rd0; @%p0 ld.global.nc.f32 %dx{}, [%rd0];",
            m, m, m
        ));
        p.line(&format!("mad.wide.u32 %rd0, {}, %K, %rd_x;", m));
        p.line("shl.b32 %r2, %kg, 7; shl.b32 %r3, %half, 4; add.u32 %r2, %r2, %r3; cvt.u64.u32 %rd1, %r2;");
        p.line(&format!("add.u64 %rd_xm{}, %rd0, %rd1;", m));
    }

    p.line("mov.f32 %dwg, 0f3F800000; mov.f32 %dwu, 0f3F800000;");
    let l_rinit = p.next_lbl("gvgu4_ri");
    let l_idn = p.next_lbl("gvgu4_id");
    p.line(&format!("@!%p_g128_any bra {};", l_rinit));
    p.line("mad.lo.u32 %r2, %nt16, %n_kg, %kg; selp.u32 %r3, 4160, 2080, %p_twin; mul.wide.u32 %rd0, %r2, %r3; add.u64 %rd1, %rd_wg, %rd0;");
    p.line("mul.wide.u32 %rd2, %r2, 2080; add.u64 %rd2, %rd_wu, %rd2; add.u64 %rd3, %rd1, 2080; selp.u64 %rd2, %rd3, %rd2, %p_twin;");
    p.line("mul.wide.u32 %rd3, %row16, 2; add.u64 %rd_wg_sc, %rd1, %rd3; add.u64 %rd_wu_sc, %rd2, %rd3;");
    p.line("shl.b32 %r4, %lane, 4; add.u32 %r4, %r4, 32; cvt.u64.u32 %rd3, %r4; add.u64 %rd_wg_blk, %rd1, %rd3; add.u64 %rd_wu_blk, %rd2, %rd3;");
    p.line("selp.u32 %w_step, 8320, 4160, %p_twin;");
    p.line(&format!("bra {};", l_idn));
    p.lbl(&l_rinit);
    p.line("mad.lo.u32 %r2, %K, 16, 64; mad.wide.u32 %rd1, %nt16, %r2, %rd_wg; mad.wide.u32 %rd2, %nt16, %r2, %rd_wu;");
    p.line("mul.wide.u32 %rd3, %row16, 4; add.u64 %rd4, %rd1, %rd3; @%p_in_row ld.global.nc.f32 %dwg, [%rd4];");
    p.line("add.u64 %rd4, %rd2, %rd3; @%p_in_row ld.global.nc.f32 %dwu, [%rd4];");
    p.line("shl.b32 %r4, %kg, 11; shl.b32 %r5, %lane, 4; add.u32 %r4, %r4, %r5; add.u32 %r4, %r4, 64; cvt.u64.u32 %rd3, %r4; add.u64 %rd_wg_blk, %rd1, %rd3; add.u64 %rd_wu_blk, %rd2, %rd3;");
    p.line("mov.u32 %w_step, 4096;");
    p.lbl(&l_idn);
    if is_ampere_plus {
        p.line("createpolicy.fractional.L2::evict_first.b64 %pol_w, 1.0;");
    }

    let kg_loop = p.next_lbl("gvgu4_kgl");
    let kg_done = p.next_lbl("gvgu4_kgd");
    p.lbl(&kg_loop);
    p.line("setp.ge.u32 %p0, %kg, %kg_end;");
    p.line(&format!("@%p0 bra {};", kg_done));

    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    let sk_gsc = p.next_lbl("gvgu4_skgsc");
    p.line("and.pred %p0, %p_g128_any, %p_in_row;");
    p.line(&format!("@!%p0 bra {};", sk_gsc));
    p.line("ld.global.nc.u16 %r1, [%rd_wg_sc]; mov.b32 {%h0, %h1}, %r1; cvt.f32.f16 %dwg, %h0;");
    p.line("ld.global.nc.u16 %r1, [%rd_wu_sc]; mov.b32 {%h0, %h1}, %r1; cvt.f32.f16 %dwu, %h0;");
    p.lbl(&sk_gsc);
    p.line("cvt.u64.u32 %rd0, %w_step; add.u64 %rd_wg_sc, %rd_wg_sc, %rd0; add.u64 %rd_wu_sc, %rd_wu_sc, %rd0;");

    // Hoist Gate & Up weight loads once per K-group across M = 1..4 rows.
    for (w_reg, w_blk) in [("%wvg", "%rd_wg_blk"), ("%wvu", "%rd_wu_blk")] {
        for sb in 0..4usize {
            let base = sb * 4;
            if is_ampere_plus {
                p.line(&format!(
                    "ld.global.L2::cache_hint.v4.u32 {{{0}{1}, {0}{2}, {0}{3}, {0}{4}}}, [{5}+{6}], %pol_w;",
                    w_reg,
                    base,
                    base + 1,
                    base + 2,
                    base + 3,
                    w_blk,
                    sb * 512
                ));
            } else {
                p.line(&format!(
                    "ld.global.cs.v4.u32 {{{0}{1}, {0}{2}, {0}{3}, {0}{4}}}, [{5}+{6}];",
                    w_reg,
                    base,
                    base + 1,
                    base + 2,
                    base + 3,
                    w_blk,
                    sb * 512
                ));
            }
        }
    }
    if profile_clocks {
        emit_clk_end_b32(
            p,
            "%clk_t1",
            "%clk_t0",
            "%clk_gmem",
            &[
                "%wvg0".to_string(),
                "%wvg15".to_string(),
                "%wvu0".to_string(),
                "%wvu15".to_string(),
            ],
        );
    }

    for m in 0..4usize {
        let sk_m = p.next_lbl(&format!("gvgu4_skm_{}", m));
        if m > 0 {
            p.line(&format!("@!%p_m{} bra {};", m, sk_m));
        }
        // Load x[m] once, then accumulate both hoisted Gate and Up weights.
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        for sb in 0..4usize {
            let base = sb * 4;
            p.line(&format!(
                "ld.global.nc.v4.u32 {{%xv{}, %xv{}, %xv{}, %xv{}}}, [%rd_xm{}+{}];",
                base,
                base + 1,
                base + 2,
                base + 3,
                m,
                sb * 32
            ));
        }
        if profile_clocks {
            emit_clk_end_b32(
                p,
                "%clk_t1",
                "%clk_t0",
                "%clk_gmem",
                &["%xv0".to_string(), "%xv8".to_string(), "%xv15".to_string()],
            );
        }
        for (is_up, w_reg, res_pfx, dw_reg) in [
            (false, "%wvg", "%resg", "%dwg"),
            (true, "%wvu", "%resu", "%dwu"),
        ] {
            let l_g32 = p.next_lbl(&format!("gvgu4_g32_{}_{}", if is_up { 1 } else { 0 }, m));
            let l_dn = p.next_lbl(&format!("gvgu4_dn_{}_{}", if is_up { 1 } else { 0 }, m));
            p.line(&format!("@%p_act_g32 bra {};", l_g32));
            if profile_clocks {
                emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
            }
            p.line("mov.s32 %acc, 0;");
            for idx in 0..16usize {
                p.line(&format!("dp4a.s32.s32 %acc, {}{}, %xv{}, %acc;", w_reg, idx, idx));
            }
            p.line("shfl.sync.bfly.b32 %pdot, %acc, 1, 31, 4294967295; add.s32 %acc, %acc, %pdot;");
            if profile_clocks {
                emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_mma", &["%acc".to_string()]);
                emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
            }
            p.line("cvt.rn.f32.s32 %f0, %acc;");
            p.line("mov.f32 %sx, 0f3F800000;");
            let sk_sx = p.next_lbl(&format!("gvgu4_sksx_{}_{}", if is_up { 1 } else { 0 }, m));
            p.line(&format!("@%p_act_row bra {};", sk_sx));
            p.line(&format!(
                "mad.lo.u32 %r2, {}, %n_act_grps, %kg; mul.wide.u32 %rd0, %r2, 4; add.u64 %rd0, %rd_x_sc, %rd0; ld.global.nc.f32 %sx, [%rd0];",
                m
            ));
            p.lbl(&sk_sx);
            p.line(&format!("mul.f32 %f1, {}, %sx;", dw_reg));
            p.line(&format!("fma.rn.f32 {}{}, %f0, %f1, {}{};", res_pfx, m, res_pfx, m));
            if profile_clocks {
                emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
            }
            p.line(&format!("bra {};", l_dn));

            p.lbl(&l_g32);
            p.line(&format!("mad.lo.u32 %r2, {}, %n_act_grps, 0; shl.b32 %r3, %kg, 2; add.u32 %r2, %r2, %r3;", m));
            for sb in 0..4usize {
                if profile_clocks {
                    emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
                }
                p.line("mov.s32 %acc, 0;");
                for j in 0..4usize {
                    let idx = sb * 4 + j;
                    p.line(&format!("dp4a.s32.s32 %acc, {}{}, %xv{}, %acc;", w_reg, idx, idx));
                }
                p.line("shfl.sync.bfly.b32 %pdot, %acc, 1, 31, 4294967295; add.s32 %acc, %acc, %pdot;");
                if profile_clocks {
                    emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_mma", &["%acc".to_string()]);
                    emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
                }
                p.line("cvt.rn.f32.s32 %f0, %acc;");
                p.line(&format!("add.u32 %r4, %r2, {}; mul.wide.u32 %rd0, %r4, 4; add.u64 %rd0, %rd_x_sc, %rd0; ld.global.nc.f32 %sx, [%rd0];", sb));
                p.line(&format!("mul.f32 %f1, {}, %sx;", dw_reg));
                p.line(&format!("fma.rn.f32 {}{}, %f0, %f1, {}{};", res_pfx, m, res_pfx, m));
                if profile_clocks {
                    emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
                }
            }
            p.lbl(&l_dn);
        }
        p.line(&format!("add.u64 %rd_xm{}, %rd_xm{}, 256;", m, m));
        if m > 0 {
            p.lbl(&sk_m);
        }
    }

    p.line("cvt.u64.u32 %rd0, %w_step; add.u64 %rd_wg_blk, %rd_wg_blk, %rd0; add.u64 %rd_wu_blk, %rd_wu_blk, %rd0;");
    p.line("add.u32 %kg, %kg, 2;");
    p.line(&format!("bra {};", kg_loop));
    p.lbl(&kg_done);

    // Combine Warp 1 -> Warp 0 in smem_warp and write [slice_id, M, N] partials
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("setp.eq.u32 %p0, %warp_id, 1; setp.eq.u32 %p1, %half, 0; and.pred %p0, %p0, %p1; and.pred %p0, %p0, %p_in_row;");
    let sk_w1 = p.next_lbl("gvgu4_skw1");
    p.line(&format!("@!%p0 bra {};", sk_w1));
    p.line("mov.u64 %rd0, smem_warp; mul.wide.u32 %rd1, %row16, 4; add.u64 %rd0, %rd0, %rd1;");
    for m in 0..4usize {
        p.line(&format!("@%p_m{} st.shared.f32 [%rd0+{}], %resg{};", m, m * 64, m));
        p.line(&format!("@%p_m{} st.shared.f32 [%rd0+{}], %resu{};", m, 256 + m * 64, m));
    }
    p.lbl(&sk_w1);
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_smem");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("bar.sync 0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }

    p.line("setp.eq.u32 %p0, %warp_id, 0; setp.eq.u32 %p1, %half, 0; and.pred %p0, %p0, %p1; and.pred %p0, %p0, %p_in_row;");
    p.line(&format!("@!%p0 bra {};", exit_lbl));
    p.line("mov.u64 %rd0, smem_warp; mul.wide.u32 %rd1, %row16, 4; add.u64 %rd0, %rd0, %rd1;");
    p.line("mul.wide.u32 %rd2, %M, %N; shl.b64 %rd2, %rd2, 2; cvt.u64.u32 %rd3, %slice_id; mul.lo.u64 %rd2, %rd2, %rd3;");
    p.line("add.u64 %rd_pg, %rd_pg, %rd2; add.u64 %rd_pu, %rd_pu, %rd2;");
    for m in 0..4usize {
        let sk_om = p.next_lbl(&format!("gvgu4_skom_{}", m));
        if m > 0 {
            p.line(&format!("@!%p_m{} bra {};", m, sk_om));
        }
        p.line(&format!("ld.shared.f32 %f0, [%rd0+{}]; add.f32 %f1, %resg{}, %f0; @%p_act_row mul.f32 %f1, %f1, %dx{};", m * 64, m, m));
        p.line(&format!("ld.shared.f32 %f2, [%rd0+{}]; add.f32 %f3, %resu{}, %f2; @%p_act_row mul.f32 %f3, %f3, %dx{};", 256 + m * 64, m, m));
        p.line(&format!("mad.wide.u32 %rd4, {}, %N, 0; cvt.u64.u32 %rd5, %row; add.u64 %rd4, %rd4, %rd5; shl.b64 %rd4, %rd4, 2;", m));
        p.line("add.u64 %rd5, %rd_pg, %rd4; st.global.f32 [%rd5], %f1;");
        p.line("add.u64 %rd5, %rd_pu, %rd4; st.global.f32 [%rd5], %f3;");
        if m > 0 {
            p.lbl(&sk_om);
        }
    }
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }

    p.lbl(&exit_lbl);
    if profile_clocks {
        emit_clk_flush(p, 6);
    }
    p.line("ret;");
    p.raw("}\n");
}

