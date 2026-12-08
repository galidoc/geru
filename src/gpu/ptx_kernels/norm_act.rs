// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! PTX emitters for fused RMSNorm INT8 quantization, QK-norm RoPE, and QKV head-major packing.

use super::buf::*;
use super::config::*;

/// Emits `rmsnorm_quant_i8` (F32/F16/BF16 input -> optional residual add + RMSNorm + symmetric i8 `g128`/`g32`/`per_row`, F32, F16).
pub(super) fn emit_rmsnorm_quant_i8(p: &mut PtxBuf, profile_clocks: bool) {
    p.raw(".visible .entry rmsnorm_quant_i8(");
    p.raw("    .param .u64 p_x_ptr,");
    p.raw("    .param .u64 p_res_ptr,");
    p.raw("    .param .u64 p_gamma_ptr,");
    p.raw("    .param .u64 p_out_f32_ptr,");
    p.raw("    .param .u64 p_out_f16_ptr,");
    p.raw("    .param .u32 p_M,");
    p.raw("    .param .u32 p_K,");
    p.raw("    .param .f32 p_eps,");
    p.raw("    .param .u32 p_flags,");
    if profile_clocks {
        p.raw("    .param .u64 p_idx_map_ptr,");
        p.raw("    .param .u64 p_clock_prof_ptr");
    } else {
        p.raw("    .param .u64 p_idx_map_ptr");
    }
    p.raw(")");
    p.raw("{");
    p.line(".shared .align 4 .f32 smem_warp[8];");
    p.line(".shared .align 4 .f32 smem_amax_warp[8];");
    p.line(".shared .align 4 .f32 smem_scalar[2];");
    p.line(".reg .pred %p<16>;");
    p.line(".reg .pred %p_res, %p_f32, %p_only_res, %p_qonly, %p_f16, %p_bf16, %p_wx_res;");
    p.line(".reg .pred %p_i8sym, %p_i8_row, %p_x_f16, %p_i8_g128, %p_i8_g32, %p_vec4, %p_fwht, %p_fwht_p2, %p_skip_gam, %p_idx_map, %p_copy_idx;");
    p.line(".reg .u32 %row, %src_row, %res_row, %ltid, %warp_id, %lane, %M, %K, %K4, %flags, %n_grps, %k4_fast, %r<28>;");
    p.line(".reg .s32 %s<8>;");
    p.line(".reg .b16 %h<8>;");
    p.line(".reg .f32 %eps, %sum_sq, %amax_row, %inv_rms, %xc<16>, %f<20>;");
    p.line(".reg .u64 %rd_x, %rd_res, %rd_gam, %rd_of32, %rd_of16, %rd_sc, %rd_idxmap, %rd<14>;");
    if profile_clocks {
        emit_clk_decls(p);
    }

    p.line("mov.u32 %row, %ctaid.x;");
    p.line("ld.param.u32 %M, [p_M];");
    p.line("setp.ge.u32 %p0, %row, %M;");
    let exit_lbl = p.next_lbl("rn_exit");
    if profile_clocks {
        p.line("setp.ne.u32 %p_clk, %row, %row;");
    }
    p.line(&format!("@%p0 bra {};", exit_lbl));

    p.line("mov.u32 %ltid, %tid.x;");
    p.line("shr.u32 %warp_id, %ltid, 5;");
    p.line("and.b32 %lane, %ltid, 31;");
    p.line("ld.param.u64 %rd_x, [p_x_ptr];");
    p.line("ld.param.u64 %rd_res, [p_res_ptr];");
    p.line("ld.param.u64 %rd_gam, [p_gamma_ptr];");
    p.line("ld.param.u64 %rd_of32, [p_out_f32_ptr];");
    p.line("ld.param.u64 %rd_of16, [p_out_f16_ptr];");
    p.line("ld.param.u32 %K, [p_K];");
    p.line("ld.param.f32 %eps, [p_eps];");
    p.line("ld.param.u32 %flags, [p_flags];");
    p.line("ld.param.u64 %rd_idxmap, [p_idx_map_ptr];");
    p.line("setp.ne.u64 %p_idx_map, %rd_idxmap, 0;");
    if profile_clocks {
        emit_clk_init(p);
    }

    p.line("and.b32 %r0, %flags, 1;");
    p.line("setp.ne.u32 %p_res, %r0, 0;");
    p.line("and.b32 %r0, %flags, 4;");
    p.line("setp.ne.u32 %p_f32, %r0, 0;");
    p.line("and.b32 %r0, %flags, 8;");
    p.line("setp.ne.u32 %p_only_res, %r0, 0;");
    p.line("and.b32 %r0, %flags, 16384;");
    p.line("setp.ne.u32 %p_copy_idx, %r0, 0;");
    p.line("and.pred %p_copy_idx, %p_copy_idx, %p_only_res;");
    p.line("and.b32 %r0, %flags, 16;");
    p.line("setp.ne.u32 %p_qonly, %r0, 0;");
    p.line("and.b32 %r0, %flags, 32;");
    p.line("setp.ne.u32 %p_f16, %r0, 0;");
    p.line("and.b32 %r0, %flags, 64;");
    p.line("setp.ne.u32 %p_bf16, %r0, 0;");
    p.line("and.b32 %r0, %flags, 128;");
    p.line("setp.ne.u32 %p_wx_res, %r0, 0;");
    p.line("and.b32 %r0, %flags, 256;");
    p.line("setp.ne.u32 %p_i8sym, %r0, 0;");
    p.line("and.b32 %r0, %flags, 512;");
    p.line("setp.ne.u32 %p_i8_row, %r0, 0;");
    p.line("and.b32 %r0, %flags, 1024;");
    p.line("setp.ne.u32 %p_x_f16, %r0, 0;");
    p.line("and.b32 %r0, %flags, 2048;");
    p.line("setp.ne.u32 %p1, %r0, 0;"); // req_g32
    p.line("and.b32 %r0, %flags, 4096;");
    p.line("setp.ne.u32 %p_fwht, %r0, 0;");
    p.line("and.b32 %r0, %flags, 65536;");
    p.line("setp.ne.u32 %p_fwht_p2, %r0, 0;");
    p.line("and.b32 %r0, %flags, 8192;");
    p.line("setp.ne.u32 %p_skip_gam, %r0, 0;");

    // Disable add_res when x is 16-bit
    p.line("or.pred %p2, %p_bf16, %p_x_f16;");
    p.line("not.pred %p3, %p2;");
    p.line("and.pred %p_res, %p_res, %p3;");

    // Check K alignments
    p.line("and.b32 %r0, %K, 31;");
    p.line("setp.eq.u32 %p4, %r0, 0;");
    p.line("and.pred %p_i8sym, %p_i8sym, %p4;");
    p.line("and.b32 %r0, %K, 127;");
    p.line("setp.eq.u32 %p4, %r0, 0;");
    p.line("and.pred %p_fwht, %p_fwht, %p4;");
    p.line("not.pred %p5, %p_i8_row;");
    p.line("not.pred %p6, %p1;");
    p.line("and.pred %p_i8_g128, %p_i8sym, %p5;");
    p.line("and.pred %p_i8_g128, %p_i8_g128, %p6;");
    p.line("and.pred %p_i8_g128, %p_i8_g128, %p4;");
    p.line("not.pred %p7, %p_i8_g128;");
    p.line("and.pred %p_i8_g32, %p_i8sym, %p5;");
    p.line("and.pred %p_i8_g32, %p_i8_g32, %p7;");
    p.line("not.pred %p8, %p_i8_g32;");
    p.line("and.pred %p_i8_row, %p_i8sym, %p8;");
    p.line("and.pred %p_i8_row, %p_i8_row, %p7;");
    p.line("setp.ge.u32 %p5, %K, 256;");
    p.line("setp.le.u32 %p6, %K, 4096;");
    p.line("and.pred %p4, %p4, %p5;");
    p.line("and.pred %p4, %p4, %p6;");
    p.line("or.pred %p5, %p_i8_row, %p_i8_g128;");
    p.line("and.pred %p_fwht_p2, %p_fwht_p2, %p4;");
    p.line("and.pred %p_fwht_p2, %p_fwht_p2, %p5;");
    let emit_test_ext_amax = |p: &mut PtxBuf, dst_pred: &str, tmp_pred: &str| {
        p.line("and.b32 %r0, %flags, 32768;");
        p.line(&format!("setp.ne.u32 {}, %r0, 0;", dst_pred));
        p.line(&format!("and.pred {}, {}, %p_qonly;", dst_pred, dst_pred));
        p.line(&format!("not.pred {}, %p_fwht;", tmp_pred));
        p.line(&format!("and.pred {}, {}, {};", dst_pred, dst_pred, tmp_pred));
        p.line(&format!("not.pred {}, %p_fwht_p2;", tmp_pred));
        p.line(&format!("and.pred {}, {}, {};", dst_pred, dst_pred, tmp_pred));
        p.line(&format!("not.pred {}, %p_f32;", tmp_pred));
        p.line(&format!("and.pred {}, {}, {};", dst_pred, dst_pred, tmp_pred));
    };

    p.line("shr.u32 %K4, %K, 2;");
    p.line("and.b32 %r0, %K, 3;");
    p.line("setp.eq.u32 %p_vec4, %r0, 0;");

    p.line("mov.u32 %src_row, %row;");
    p.line("mov.u32 %res_row, %row;");
    let no_imap = p.next_lbl("rn_no_imap");
    p.line(&format!("@!%p_idx_map bra {};", no_imap));
    p.line("mul.wide.u32 %rd0, %row, 4;");
    p.line("add.u64 %rd0, %rd_idxmap, %rd0;");
    p.line("ld.global.nc.u32 %r0, [%rd0];");
    p.line("selp.u32 %src_row, %row, %r0, %p_only_res;");
    p.line("selp.u32 %res_row, %r0, %row, %p_copy_idx;");
    p.lbl(&no_imap);

    p.line("mul.wide.u32 %rd0, %src_row, %K;");
    p.line("shl.b64 %rd1, %rd0, 2;"); // src_f32_bytes
    p.line("shl.b64 %rd2, %rd0, 1;"); // src_16_bytes
    p.line("selp.u64 %rd2, %rd2, %rd1, %p2;"); // row_x_bytes
    p.line("add.u64 %rd_x, %rd_x, %rd2;");
    p.line("mul.wide.u32 %rd0, %res_row, %K;");
    p.line("shl.b64 %rd1, %rd0, 2;"); // res_f32_bytes
    p.line("add.u64 %rd_res, %rd_res, %rd1;");
    p.line("mul.wide.u32 %rd0, %row, %K;");
    p.line("shl.b64 %rd1, %rd0, 2;"); // row_f32_bytes
    p.line("add.u64 %rd_of32, %rd_of32, %rd1;");

    // Fast path: only_residual_add (or copy_indexed_to_x when bit14 set)
    let not_only_res = p.next_lbl("rn_not_only_res");
    p.line(&format!("@!%p_only_res bra {};", not_only_res));
    let or_vec = p.next_lbl("rn_or_vec");
    let or_scl = p.next_lbl("rn_or_scl");
    p.line(&format!("@!%p_vec4 bra {};", or_scl));
    p.line("mov.u32 %r0, %ltid;");
    p.lbl(&or_vec);
    p.line("setp.ge.u32 %p0, %r0, %K4;");
    p.line(&format!("@%p0 bra {};", exit_lbl));
    p.line("mul.wide.u32 %rd0, %r0, 16;");
    p.line("add.u64 %rd3, %rd_x, %rd0;");
    p.line("add.u64 %rd4, %rd_res, %rd0;");
    p.line("ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];");
    let or_cpv = p.next_lbl("rn_or_cpv");
    p.line(&format!("@%p_copy_idx bra {};", or_cpv));
    p.line("ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3];");
    p.line("add.f32 %f4, %f0, %f4;");
    p.line("add.f32 %f5, %f1, %f5;");
    p.line("add.f32 %f6, %f2, %f6;");
    p.line("add.f32 %f7, %f3, %f7;");
    p.lbl(&or_cpv);
    p.line("st.global.v4.f32 [%rd3], {%f4, %f5, %f6, %f7};");
    p.line("add.u32 %r0, %r0, 256;");
    p.line(&format!("bra {};", or_vec));

    p.lbl(&or_scl);
    p.line("mov.u32 %r0, %ltid;");
    let or_sl = p.next_lbl("rn_or_sl");
    p.lbl(&or_sl);
    p.line("setp.ge.u32 %p0, %r0, %K;");
    p.line(&format!("@%p0 bra {};", exit_lbl));
    p.line("mul.wide.u32 %rd0, %r0, 4;");
    p.line("add.u64 %rd3, %rd_x, %rd0;");
    p.line("add.u64 %rd4, %rd_res, %rd0;");
    p.line("ld.global.nc.f32 %f4, [%rd4];");
    let or_cps = p.next_lbl("rn_or_cps");
    p.line(&format!("@%p_copy_idx bra {};", or_cps));
    p.line("ld.global.f32 %f0, [%rd3];");
    p.line("add.f32 %f4, %f0, %f4;");
    p.lbl(&or_cps);
    p.line("st.global.f32 [%rd3], %f4;");
    p.line("add.u32 %r0, %r0, 256;");
    p.line(&format!("bra {};", or_sl));

    // Pass 1: compute sum_sq (+ amax_unscaled for i8_per_row)
    p.lbl(&not_only_res);

    // Single-read register-cached fast path for K <= 4096 (!f16 && !bf16):
    // - i8_g128: !qonly && !x_f16
    // - i8_row:  (!qonly && !x_f16) || qonly (supports both F32 and F16 input for qonly)
    let skip_fast_g128 = p.next_lbl("rn_skip_fg128");
    let fast_qonly_load = p.next_lbl("rn_fq_load");
    let fast_row_norm_phase = p.next_lbl("rn_frow_norm");
    p.line("not.pred %p0, %p_qonly;");
    p.line("not.pred %p1, %p_x_f16;");
    p.line("and.pred %p0, %p0, %p1;");
    p.line("and.pred %p1, %p0, %p_i8_g128;");
    p.line("or.pred %p2, %p0, %p_qonly;");
    p.line("and.pred %p2, %p2, %p_i8_row;");
    p.line("or.pred %p0, %p1, %p2;");
    p.line("or.pred %p1, %p_f16, %p_bf16;");
    p.line("not.pred %p1, %p1;");
    p.line("and.pred %p0, %p0, %p1;");
    p.line("setp.le.u32 %p1, %K, 4096;");
    p.line("and.pred %p0, %p0, %p1;");
    p.line(&format!("@!%p0 bra {};", skip_fast_g128));
    p.line(&format!("@%p_qonly bra {};", fast_qonly_load));

    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("mov.f32 %sum_sq, 0f00000000;");
    let fast_with_res = p.next_lbl("rn_fg_with_res");
    let fast_p1_done = p.next_lbl("rn_fg_p1_done");
    p.line("or.pred %p0, %p_res, %p_wx_res;");
    p.line(&format!("@%p0 bra {};", fast_with_res));

    // Zero-branch pipelined Pass 1 for !has_res && !wx_res: issue all valid v4 loads back-to-back,
    // with a dedicated single-chunk bypass for K <= 1024 so c=1..3 add zero overhead.
    let multi_chunk_no_res = p.next_lbl("rn_fg_mc_nr");
    p.line("mul.wide.u32 %rd0, %ltid, 16;");
    p.line("add.u64 %rd3, %rd_x, %rd0;");
    p.line("setp.lt.u32 %p10, %ltid, %K4;");
    p.line("setp.gt.u32 %p11, %K4, 256;");
    p.line(&format!("@%p11 bra {};", multi_chunk_no_res));

    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("@%p10 ld.global.v4.f32 {%xc0, %xc1, %xc2, %xc3}, [%rd3];");
    if profile_clocks {
        p.line("@!%p10 mov.f32 %xc0, 0f00000000;");
        p.line("@!%p10 mov.f32 %xc3, 0f00000000;");
        emit_clk_end_b32(
            p,
            "%clk_t1",
            "%clk_t0",
            "%clk_gmem",
            &["%xc0".to_string(), "%xc3".to_string()],
        );
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    for i in 0..4usize {
        p.line(&format!(
            "@%p10 fma.rn.f32 %sum_sq, %xc{}, %xc{}, %sum_sq;",
            i, i
        ));
    }
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.line(&format!("bra {};", fast_p1_done));

    p.lbl(&multi_chunk_no_res);
    // Pre-zero chunks 1..3 so all 4 LDG.E.128 issue back-to-back without keeping
    // %p11..%p13 live across the FFMA chain (fma(0, 0, +0..sum_sq) == sum_sq).
    for i in 4..16usize {
        p.line(&format!("mov.f32 %xc{}, 0f00000000;", i));
    }
    p.line("add.u32 %r0, %ltid, 256;");
    p.line("setp.lt.u32 %p11, %r0, %K4;");
    p.line("add.u32 %r0, %ltid, 512;");
    p.line("setp.lt.u32 %p12, %r0, %K4;");
    p.line("add.u32 %r0, %ltid, 768;");
    p.line("setp.lt.u32 %p13, %r0, %K4;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("ld.global.v4.f32 {%xc0, %xc1, %xc2, %xc3}, [%rd3];");
    p.line("@%p11 ld.global.v4.f32 {%xc4, %xc5, %xc6, %xc7}, [%rd3+4096];");
    p.line("@%p12 ld.global.v4.f32 {%xc8, %xc9, %xc10, %xc11}, [%rd3+8192];");
    p.line("@%p13 ld.global.v4.f32 {%xc12, %xc13, %xc14, %xc15}, [%rd3+12288];");
    if profile_clocks {
        emit_clk_end_b32(
            p,
            "%clk_t1",
            "%clk_t0",
            "%clk_gmem",
            &["%xc0".to_string(), "%xc3".to_string()],
        );
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    for i in 0..16usize {
        p.line(&format!("fma.rn.f32 %sum_sq, %xc{}, %xc{}, %sum_sq;", i, i));
    }
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.line(&format!("bra {};", fast_p1_done));

    p.lbl(&fast_with_res);
    for c in 0..4usize {
        let sk_c = p.next_lbl(&format!("rn_fc_p1_{}", c));
        let sk_add = p.next_lbl(&format!("rn_fc_add_{}", c));
        if c == 0 {
            p.line("mov.u32 %k4_fast, %ltid;");
        } else {
            p.line(&format!("add.u32 %k4_fast, %ltid, {};", c * 256));
        }
        p.line("setp.lt.u32 %p0, %k4_fast, %K4;");
        p.line(&format!("@!%p0 bra {};", sk_c));
        p.line("mul.wide.u32 %rd0, %k4_fast, 16;");
        p.line("add.u64 %rd3, %rd_x, %rd0;");
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.line(&format!(
            "ld.global.v4.f32 {{%xc{}, %xc{}, %xc{}, %xc{}}}, [%rd3];",
            c * 4,
            c * 4 + 1,
            c * 4 + 2,
            c * 4 + 3
        ));
        if profile_clocks {
            let xc_wait = [
                format!("%xc{}", c * 4),
                format!("%xc{}", c * 4 + 3),
            ];
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &xc_wait);
        }
        p.line(&format!("@!%p_res bra {};", sk_add));
        p.line("add.u64 %rd4, %rd_res, %rd0;");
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
        p.lbl(&sk_add);
        let sk_fc_nw = p.next_lbl(&format!("rn_fc_nw_{}", c));
        p.line("not.pred %p0, %p_res;");
        p.line("and.pred %p0, %p0, %p_wx_res;");
        p.line(&format!("@!%p0 bra {};", sk_fc_nw));
        p.line("add.u64 %rd4, %rd_res, %rd0;");
        p.line(&format!(
            "st.global.v4.f32 [%rd4], {{%xc{}, %xc{}, %xc{}, %xc{}}};",
            c * 4,
            c * 4 + 1,
            c * 4 + 2,
            c * 4 + 3
        ));
        p.lbl(&sk_fc_nw);
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        for i in 0..4 {
            p.line(&format!("fma.rn.f32 %sum_sq, %xc{}, %xc{}, %sum_sq;", c * 4 + i, c * 4 + i));
        }
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        }
        p.lbl(&sk_c);
    }
    p.lbl(&fast_p1_done);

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
    let f_skip_t0 = p.next_lbl("rn_fg_t0");
    p.line(&format!("@!%p0 bra {};", f_skip_t0));
    p.line("mov.f32 %f0, 0f00000000;");
    p.line("mov.u64 %rd0, smem_warp;");
    for w in 0..8 {
        p.line(&format!("ld.shared.f32 %f2, [%rd0+{}];", w * 4));
        p.line("add.f32 %f0, %f0, %f2;");
    }
    p.line("cvt.rn.f32.u32 %f2, %K;");
    p.line("div.rn.f32 %f0, %f0, %f2;");
    p.line("add.f32 %f0, %f0, %eps;");
    p.line("sqrt.rn.f32 %f0, %f0;");
    p.line("div.rn.f32 %f0, 0f3F800000, %f0;");
    p.line("mov.u64 %rd0, smem_scalar;");
    p.line("st.shared.f32 [%rd0], %f0;");
    p.lbl(&f_skip_t0);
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
    p.line(&format!("@%p_i8_row bra {};", fast_row_norm_phase));

    p.line("mul.wide.u32 %rd0, %M, %K;");
    p.line("add.u64 %rd0, %rd0, 255;");
    p.line("and.b64 %rd0, %rd0, -256;");
    p.line("add.u64 %rd_sc, %rd_of16, %rd0;");
    p.line("mul.wide.u32 %rd0, %row, %K;");
    p.line("add.u64 %rd5, %rd_of16, %rd0;");
    p.line("shr.u32 %n_grps, %K, 7;");
    p.line("mul.wide.u32 %rd0, %row, %n_grps;");
    p.line("shl.b64 %rd0, %rd0, 2;");
    p.line("add.u64 %rd_sc, %rd_sc, %rd0;");
    let fg128_p2 = p.next_lbl("rn_fg128_p2");
    let rn_g128_p2_gather = p.next_lbl("rn_g128_p2_gather");
    p.line(&format!("@%p_fwht_p2 bra {};", fg128_p2));

    for c in 0..4usize {
        let sk_of32 = p.next_lbl(&format!("rn_fc_of32_{}", c));
        let sk_sc = p.next_lbl(&format!("rn_fc_sc_{}", c));
        if c == 0 {
            p.line("mov.u32 %k4_fast, %ltid;");
        } else {
            p.line(&format!("add.u32 %k4_fast, %ltid, {};", c * 256));
        }
        p.line("setp.ge.u32 %p0, %k4_fast, %K4;");
        p.line(&format!("@%p0 bra {};", exit_lbl));
        let sk_gam = p.next_lbl(&format!("rn_fc_sg_{}", c));
        let sk_fw = p.next_lbl(&format!("rn_fc_sf_{}", c));
        p.line("mul.wide.u32 %rd0, %k4_fast, 16;");
        for idx in 0..4 {
            p.line(&format!("mul.f32 %f{}, %xc{}, %inv_rms;", idx, c * 4 + idx));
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
        for idx in 0..4 {
            p.line(&format!("mul.f32 %f{}, %f{}, %f{};", idx, idx, 4 + idx));
        }
        p.lbl(&sk_gam);
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        // Invariant: `out_f32` ALWAYS holds unrotated normalized F32 while `out_i8` holds FWHT-rotated INT8.
        p.line(&format!("@!%p_f32 bra {};", sk_of32));
        p.line("add.u64 %rd4, %rd_of32, %rd0;");
        p.line("st.global.v4.f32 [%rd4], {%f0, %f1, %f2, %f3};");
        p.lbl(&sk_of32);
        p.line(&format!("@!%p_fwht bra {};", sk_fw));
        p.emit_fwht_128_4f("%f0", "%f1", "%f2", "%f3", "%lane", "%f16", "%f17", "%f18", "%r20", "%p10");
        p.lbl(&sk_fw);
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
            p.emit_round_i8(&format!("%s{}", idx), "%f11", "%f12", "%f13", "%p0");
        }
        p.line("and.b32 %r12, %s0, 255;");
        p.line("bfi.b32 %r12, %s1, %r12, 8, 8;");
        p.line("bfi.b32 %r12, %s2, %r12, 16, 8;");
        p.line("bfi.b32 %r12, %s3, %r12, 24, 8;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.line("mul.wide.u32 %rd0, %k4_fast, 4;");
        p.line("add.u64 %rd0, %rd5, %rd0;");
        p.line("st.global.u32 [%rd0], %r12;");
        p.line("setp.eq.u32 %p0, %lane, 0;");
        p.line(&format!("@!%p0 bra {};", sk_sc));
        p.line(&format!("add.u32 %r10, %warp_id, {};", c * 8));
        p.line("mul.wide.u32 %rd0, %r10, 4;");
        p.line("add.u64 %rd0, %rd_sc, %rd0;");
        p.line("st.global.f32 [%rd0], %f9;");
        p.lbl(&sk_sc);
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
        }
    }
    p.line(&format!("bra {};", exit_lbl));

    p.lbl(&fg128_p2);
    p.line("shr.u32 %r21, %K, 7;");
    for c in 0..4usize {
        let sk_fg = p.next_lbl(&format!("rn_fgp2_sk_{}", c));
        let sk_of32 = p.next_lbl(&format!("rn_fgp2_of32_{}", c));
        let sk_gam = p.next_lbl(&format!("rn_fgp2_sg_{}", c));
        let sk_fw = p.next_lbl(&format!("rn_fgp2_sf_{}", c));
        if c == 0 {
            p.line("mov.u32 %k4_fast, %ltid;");
        } else {
            p.line(&format!("add.u32 %k4_fast, %ltid, {};", c * 256));
        }
        p.line("setp.lt.u32 %p14, %k4_fast, %K4;");
        p.line(&format!("@!%p14 bra {};", sk_fg));
        p.line("mul.wide.u32 %rd0, %k4_fast, 16;");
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
        p.emit_fwht_128_4f("%f0", "%f1", "%f2", "%f3", "%lane", "%f16", "%f17", "%f18", "%r20", "%p10");
        p.lbl(&sk_fw);
        p.lbl(&sk_fg);
        p.emit_rot128_scatter_v4(
            c,
            "%r25",
            "%K4",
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
    p.lbl(&rn_g128_p2_gather);
    for c in 0..4usize {
        let sk_gg = p.next_lbl(&format!("rn_gg128_sk_{}", c));
        let sk_gsc = p.next_lbl(&format!("rn_gg128_sc_{}", c));
        p.emit_rot128_gather_v4_and_fwht(
            c,
            "%k4_fast",
            "%K4",
            ["%f0", "%f1", "%f2", "%f3"],
            "%r23",
            "%r24",
            "%p14",
            "%rd12",
            "%rd13",
            "%r20",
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
            p.emit_round_i8(&format!("%s{}", idx), "%f11", "%f12", "%f13", "%p0");
        }
        p.line("and.b32 %r12, %s0, 255;");
        p.line("bfi.b32 %r12, %s1, %r12, 8, 8;");
        p.line("bfi.b32 %r12, %s2, %r12, 16, 8;");
        p.line("bfi.b32 %r12, %s3, %r12, 24, 8;");
        p.line("mul.wide.u32 %rd0, %k4_fast, 4;");
        p.line("add.u64 %rd0, %rd5, %rd0;");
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

    // Fast p_qonly loader for i8_row (F32 or F16 input, K <= 4096) into %xc0..%xc15
    p.lbl(&fast_qonly_load);
    p.line("setp.lt.u32 %p10, %ltid, %K4;");
    p.line("add.u32 %r0, %ltid, 256;");
    p.line("setp.lt.u32 %p11, %r0, %K4;");
    p.line("add.u32 %r0, %ltid, 512;");
    p.line("setp.lt.u32 %p12, %r0, %K4;");
    p.line("add.u32 %r0, %ltid, 768;");
    p.line("setp.lt.u32 %p13, %r0, %K4;");
    let fq_f16 = p.next_lbl("rn_fq_f16");
    p.line(&format!("@%p_x_f16 bra {};", fq_f16));
    p.line("mul.wide.u32 %rd0, %ltid, 16;");
    p.line("add.u64 %rd3, %rd_x, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("@%p10 ld.global.v4.f32 {%xc0, %xc1, %xc2, %xc3}, [%rd3];");
    p.line("@%p11 ld.global.v4.f32 {%xc4, %xc5, %xc6, %xc7}, [%rd3+4096];");
    p.line("@%p12 ld.global.v4.f32 {%xc8, %xc9, %xc10, %xc11}, [%rd3+8192];");
    p.line("@%p13 ld.global.v4.f32 {%xc12, %xc13, %xc14, %xc15}, [%rd3+12288];");
    if profile_clocks {
        p.line("@!%p10 mov.f32 %xc0, 0f00000000;");
        p.line("@!%p10 mov.f32 %xc3, 0f00000000;");
        emit_clk_end_b32(
            p,
            "%clk_t1",
            "%clk_t0",
            "%clk_gmem",
            &["%xc0".to_string(), "%xc3".to_string()],
        );
    }
    p.line(&format!("bra {};", fast_row_norm_phase));

    p.lbl(&fq_f16);
    p.line("mul.wide.u32 %rd0, %ltid, 8;");
    p.line("add.u64 %rd3, %rd_x, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("@%p10 ld.global.v2.u32 {%r1, %r2}, [%rd3];");
    p.line("@%p11 ld.global.v2.u32 {%r3, %r4}, [%rd3+2048];");
    p.line("@%p12 ld.global.v2.u32 {%r5, %r6}, [%rd3+4096];");
    p.line("@%p13 ld.global.v2.u32 {%r7, %r8}, [%rd3+6144];");
    for c in 0..4usize {
        let p_c = format!("%p{}", 10 + c);
        let r_lo = format!("%r{}", 1 + c * 2);
        let r_hi = format!("%r{}", 2 + c * 2);
        p.line(&format!("@{} mov.b32 {{%h0, %h1}}, {};", p_c, r_lo));
        p.line(&format!("@{} mov.b32 {{%h2, %h3}}, {};", p_c, r_hi));
        for i in 0..4usize {
            p.line(&format!("@{} cvt.f32.f16 %xc{}, %h{};", p_c, c * 4 + i, i));
        }
    }
    if profile_clocks {
        p.line("@!%p10 mov.f32 %xc0, 0f00000000;");
        p.line("@!%p10 mov.f32 %xc3, 0f00000000;");
        emit_clk_end_b32(
            p,
            "%clk_t1",
            "%clk_t0",
            "%clk_gmem",
            &["%xc0".to_string(), "%xc3".to_string()],
        );
    }

    let emit_load_ext_amax = |p: &mut PtxBuf| {
        p.line("ld.param.u64 %rd0, [p_x_ptr];");
        p.line("mul.wide.u32 %rd1, %M, %K;");
        p.line("shl.b64 %rd2, %rd1, 2;");
        p.line("shl.b64 %rd3, %rd1, 1;");
        p.line("selp.u64 %rd1, %rd3, %rd2, %p_x_f16;");
        p.line("add.u64 %rd1, %rd1, 255;");
        p.line("and.b64 %rd1, %rd1, -256;");
        p.line("add.u64 %rd0, %rd0, %rd1;");
        p.line("mul.wide.u32 %rd1, %src_row, 4;");
        p.line("add.u64 %rd0, %rd0, %rd1;");
        p.line("ld.global.f32 %amax_row, [%rd0];");
    };

    // Shared in-register normalization / optional out_f32 / optional FWHT / amax_row phase for i8_row (K <= 4096)
    let fr_comp_amax = p.next_lbl("rn_fr_cam");
    let fr_have_amax = p.next_lbl("rn_fr_ham");
    p.lbl(&fast_row_norm_phase);
    emit_test_ext_amax(p, "%p0", "%p1");
    p.line(&format!("@!%p0 bra {};", fr_comp_amax));
    emit_load_ext_amax(p);
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line(&format!("bra {};", fr_have_amax));
    p.lbl(&fr_comp_amax);
    p.line("mov.f32 %amax_row, 0f00000000;");
    for c in 0..4usize {
        let sk_chunk = p.next_lbl(&format!("rn_fr_skc_{}", c));
        let sk_norm = p.next_lbl(&format!("rn_fr_skn_{}", c));
        let sk_gam = p.next_lbl(&format!("rn_fr_sg_{}", c));
        let sk_of32 = p.next_lbl(&format!("rn_fr_of32_{}", c));
        let sk_fw = p.next_lbl(&format!("rn_fr_fw_{}", c));
        if c == 0 {
            p.line("mov.u32 %k4_fast, %ltid;");
        } else {
            p.line(&format!("add.u32 %k4_fast, %ltid, {};", c * 256));
        }
        p.line("setp.lt.u32 %p0, %k4_fast, %K4;");
        p.line(&format!("@!%p0 bra {};", sk_chunk));
        p.line("mul.wide.u32 %rd0, %k4_fast, 16;");
        p.line(&format!("@%p_qonly bra {};", sk_norm));
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        for idx in 0..4usize {
            p.line(&format!("mul.f32 %xc{}, %xc{}, %inv_rms;", c * 4 + idx, c * 4 + idx));
        }
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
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
        p.lbl(&sk_norm);
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        // Invariant: `out_f32` ALWAYS holds unrotated normalized F32 while `out_i8` holds FWHT-rotated INT8.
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
            "%r20",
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
        p.lbl(&sk_chunk);
    }

    // Optional 2-pass transposed H_128 (`flags & 65536`): [B, 128] -> [128, B] in SMEM + Pass 2 FWHT
    let rn_fr_skip_p2 = p.next_lbl("rn_fr_skip_p2");
    let rn_fr_p2_cta_red = p.next_lbl("rn_fr_p2_cta_red");
    p.line(&format!("@!%p_fwht_p2 bra {};", rn_fr_skip_p2));
    p.line("shr.u32 %r21, %K, 7;");
    for c in 0..4usize {
        p.emit_rot128_scatter_v4(
            c,
            "%r25",
            "%K4",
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
        let sk_fr_g = p.next_lbl(&format!("rn_fr_g2_{}", c));
        p.emit_rot128_gather_v4_and_fwht(
            c,
            "%r25",
            "%K4",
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
            "%r20",
            "%p10",
            &sk_fr_g,
        );
        for idx in 0..4usize {
            p.line(&format!("abs.f32 %f{}, %xc{};", 8 + idx, c * 4 + idx));
        }
        p.line("max.f32 %f8, %f8, %f9;");
        p.line("max.f32 %f10, %f10, %f11;");
        p.line("max.f32 %f8, %f8, %f10;");
        p.line("max.f32 %amax_row, %amax_row, %f8;");
        p.lbl(&sk_fr_g);
    }
    p.lbl(&rn_fr_skip_p2);

    // Shared CTA amax_row reduction & register quantization for i8_row
    p.lbl(&rn_fr_p2_cta_red);
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.emit_warp_reduce_f32("%amax_row", "%f10", "max.f32", 16);
    p.line("setp.eq.u32 %p0, %lane, 0;");
    p.line("mov.u64 %rd1, smem_amax_warp;");
    p.line("mul.wide.u32 %rd3, %warp_id, 4;");
    p.line("add.u64 %rd1, %rd1, %rd3;");
    p.line("@%p0 st.shared.f32 [%rd1], %amax_row;");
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
    let fr_skip_t0 = p.next_lbl("rn_fr_skt0");
    p.line(&format!("@!%p0 bra {};", fr_skip_t0));
    p.line("mov.f32 %f1, 0f00000000;");
    p.line("mov.u64 %rd1, smem_amax_warp;");
    for w in 0..8 {
        p.line(&format!("ld.shared.f32 %f3, [%rd1+{}];", w * 4));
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

    p.lbl(&fr_have_amax);
    p.line("mul.wide.u32 %rd0, %M, %K;");
    p.line("add.u64 %rd0, %rd0, 255;");
    p.line("and.b64 %rd0, %rd0, -256;");
    p.line("add.u64 %rd_sc, %rd_of16, %rd0;");
    p.line("mul.wide.u32 %rd0, %row, %K;");
    p.line("add.u64 %rd5, %rd_of16, %rd0;");
    p.line("div.rn.f32 %f14, %amax_row, 0f42FE0000;");
    p.line("setp.gt.f32 %p0, %amax_row, 0f00000000;");
    p.line("div.rn.f32 %f15, 0f42FE0000, %amax_row;");
    p.line("selp.f32 %f15, %f15, 0f00000000, %p0;");
    p.line("setp.eq.u32 %p0, %ltid, 0;");
    let fr_nosc = p.next_lbl("rn_fr_nosc");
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
            p.line("mov.u32 %k4_fast, %ltid;");
        } else {
            p.line(&format!("add.u32 %k4_fast, %ltid, {};", c * 256));
        }
        p.line("setp.ge.u32 %p0, %k4_fast, %K4;");
        p.line(&format!("@%p0 bra {};", exit_lbl));
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        for idx in 0..4usize {
            p.line(&format!("mul.f32 %f11, %xc{}, %f15;", c * 4 + idx));
            p.emit_round_i8(&format!("%s{}", idx), "%f11", "%f12", "%f13", "%p0");
        }
        p.line("and.b32 %r12, %s0, 255;");
        p.line("bfi.b32 %r12, %s1, %r12, 8, 8;");
        p.line("bfi.b32 %r12, %s2, %r12, 16, 8;");
        p.line("bfi.b32 %r12, %s3, %r12, 24, 8;");
        p.line("mul.wide.u32 %rd0, %k4_fast, 4;");
        p.line("add.u64 %rd0, %rd5, %rd0;");
        p.line("st.global.u32 [%rd0], %r12;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        }
    }
    p.line(&format!("bra {};", exit_lbl));
    p.lbl(&skip_fast_g128);
    p.line("mov.f32 %inv_rms, 0f3F800000;");
    let after_p1 = p.next_lbl("rn_after_p1");
    p.line(&format!("@%p_qonly bra {};", after_p1));
    p.line("mov.f32 %sum_sq, 0f00000000;");
    p.line("mov.f32 %amax_row, 0f00000000;");
    let p1_scl = p.next_lbl("rn_p1_scl");
    let p1_done = p.next_lbl("rn_p1_done");
    p.line(&format!("@!%p_vec4 bra {};", p1_scl));

    p.line("mov.u32 %r0, %ltid;");
    let p1_vl = p.next_lbl("rn_p1_vl");
    p.lbl(&p1_vl);
    p.line("setp.ge.u32 %p0, %r0, %K4;");
    p.line(&format!("@%p0 bra {};", p1_done));
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    let p1_bf = p.next_lbl("rn_p1_bf");
    let p1_f16 = p.next_lbl("rn_p1_f16");
    let p1_f32 = p.next_lbl("rn_p1_f32");
    let p1_got = p.next_lbl("rn_p1_got");
    p.line(&format!("@%p_bf16 bra {};", p1_bf));
    p.line(&format!("@%p_x_f16 bra {};", p1_f16));
    p.lbl(&p1_f32);
    p.line("mul.wide.u32 %rd0, %r0, 16;");
    p.line("add.u64 %rd3, %rd_x, %rd0;");
    p.line("ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3];");
    let p1_no_add = p.next_lbl("rn_p1_noadd");
    p.line(&format!("@!%p_res bra {};", p1_no_add));
    p.line("add.u64 %rd4, %rd_res, %rd0;");
    p.line("ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];");
    p.line("add.f32 %f0, %f0, %f4;");
    p.line("add.f32 %f1, %f1, %f5;");
    p.line("add.f32 %f2, %f2, %f6;");
    p.line("add.f32 %f3, %f3, %f7;");
    p.line("st.global.v4.f32 [%rd3], {%f0, %f1, %f2, %f3};");
    p.lbl(&p1_no_add);
    let p1_no_wx = p.next_lbl("rn_p1_nowx");
    p.line("not.pred %p0, %p_res;");
    p.line("and.pred %p0, %p0, %p_wx_res;");
    p.line(&format!("@!%p0 bra {};", p1_no_wx));
    p.line("add.u64 %rd4, %rd_res, %rd0;");
    p.line("st.global.v4.f32 [%rd4], {%f0, %f1, %f2, %f3};");
    p.lbl(&p1_no_wx);
    p.line(&format!("bra {};", p1_got));

    p.lbl(&p1_bf);
    p.line("mul.wide.u32 %rd0, %r0, 8;");
    p.line("add.u64 %rd3, %rd_x, %rd0;");
    p.line("ld.global.nc.v2.u32 {%r1, %r2}, [%rd3];");
    p.line("and.b32 %r3, %r1, 65535;");
    p.line("shl.b32 %r3, %r3, 16;");
    p.line("mov.b32 %f0, %r3;");
    p.line("and.b32 %r3, %r1, -65536;");
    p.line("mov.b32 %f1, %r3;");
    p.line("and.b32 %r3, %r2, 65535;");
    p.line("shl.b32 %r3, %r3, 16;");
    p.line("mov.b32 %f2, %r3;");
    p.line("and.b32 %r3, %r2, -65536;");
    p.line("mov.b32 %f3, %r3;");
    let p1_wres = p.next_lbl("rn_p1_wres");
    p.line(&format!("@!%p_wx_res bra {};", p1_got));
    p.lbl(&p1_wres);
    p.line("mul.wide.u32 %rd0, %r0, 16;");
    p.line("add.u64 %rd4, %rd_res, %rd0;");
    p.line("st.global.v4.f32 [%rd4], {%f0, %f1, %f2, %f3};");
    p.line(&format!("bra {};", p1_got));

    p.lbl(&p1_f16);
    p.line("mul.wide.u32 %rd0, %r0, 8;");
    p.line("add.u64 %rd3, %rd_x, %rd0;");
    p.line("ld.global.nc.v2.u32 {%r1, %r2}, [%rd3];");
    p.line("mov.b32 {%h0, %h1}, %r1;");
    p.line("mov.b32 {%h2, %h3}, %r2;");
    p.line("cvt.f32.f16 %f0, %h0;");
    p.line("cvt.f32.f16 %f1, %h1;");
    p.line("cvt.f32.f16 %f2, %h2;");
    p.line("cvt.f32.f16 %f3, %h3;");
    p.line(&format!("@%p_wx_res bra {};", p1_wres));

    p.lbl(&p1_got);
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
    p.line("fma.rn.f32 %sum_sq, %f0, %f0, %sum_sq;");
    p.line("fma.rn.f32 %sum_sq, %f1, %f1, %sum_sq;");
    p.line("fma.rn.f32 %sum_sq, %f2, %f2, %sum_sq;");
    p.line("fma.rn.f32 %sum_sq, %f3, %f3, %sum_sq;");
    let p1_no_ar = p.next_lbl("rn_p1_noar");
    let p1_skg = p.next_lbl("rn_p1_skg");
    p.line("not.pred %p9, %p_fwht;");
    p.line("and.pred %p9, %p_i8_row, %p9;");
    p.line(&format!("@!%p9 bra {};", p1_no_ar));
    p.line(&format!("@%p_skip_gam bra {};", p1_skg));
    p.line("mul.wide.u32 %rd0, %r0, 16;");
    p.line("add.u64 %rd4, %rd_gam, %rd0;");
    p.line("ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];");
    for idx in 0..4 {
        p.line(&format!("mul.f32 %f{}, %f{}, %f{};", idx, idx, 4 + idx));
    }
    p.lbl(&p1_skg);
    for idx in 0..4 {
        p.line(&format!("abs.f32 %f{}, %f{};", idx, idx));
        p.line(&format!("max.f32 %amax_row, %amax_row, %f{};", idx));
    }
    p.lbl(&p1_no_ar);
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.line("add.u32 %r0, %r0, 256;");
    p.line(&format!("bra {};", p1_vl));

    // Scalar Pass 1 fallback when K % 4 != 0
    p.lbl(&p1_scl);
    p.line("mov.u32 %r0, %ltid;");
    let p1_sl = p.next_lbl("rn_p1_sl");
    p.lbl(&p1_sl);
    p.line("setp.ge.u32 %p0, %r0, %K;");
    p.line(&format!("@%p0 bra {};", p1_done));
    let p1_sbf = p.next_lbl("rn_p1_sbf");
    let p1_sf16 = p.next_lbl("rn_p1_sf16");
    let p1_sgot = p.next_lbl("rn_p1_sgot");
    p.line(&format!("@%p_bf16 bra {};", p1_sbf));
    p.line(&format!("@%p_x_f16 bra {};", p1_sf16));
    p.line("mul.wide.u32 %rd0, %r0, 4;");
    p.line("add.u64 %rd3, %rd_x, %rd0;");
    p.line("ld.global.f32 %f0, [%rd3];");
    let p1_snoadd = p.next_lbl("rn_p1_snoadd");
    p.line(&format!("@!%p_res bra {};", p1_snoadd));
    p.line("add.u64 %rd4, %rd_res, %rd0;");
    p.line("ld.global.nc.f32 %f4, [%rd4];");
    p.line("add.f32 %f0, %f0, %f4;");
    p.line("st.global.f32 [%rd3], %f0;");
    p.lbl(&p1_snoadd);
    let p1_sno_wx = p.next_lbl("rn_p1_snowx");
    p.line("not.pred %p0, %p_res;");
    p.line("and.pred %p0, %p0, %p_wx_res;");
    p.line(&format!("@!%p0 bra {};", p1_sno_wx));
    p.line("add.u64 %rd4, %rd_res, %rd0;");
    p.line("st.global.f32 [%rd4], %f0;");
    p.lbl(&p1_sno_wx);
    p.line(&format!("bra {};", p1_sgot));
    p.lbl(&p1_sbf);
    p.line("mul.wide.u32 %rd0, %r0, 2;");
    p.line("add.u64 %rd3, %rd_x, %rd0;");
    p.line("ld.global.nc.u16 %r1, [%rd3];");
    p.line("shl.b32 %r1, %r1, 16;");
    p.line("mov.b32 %f0, %r1;");
    let p1_swr = p.next_lbl("rn_p1_swr");
    p.line(&format!("@!%p_wx_res bra {};", p1_sgot));
    p.lbl(&p1_swr);
    p.line("mul.wide.u32 %rd0, %r0, 4;");
    p.line("add.u64 %rd4, %rd_res, %rd0;");
    p.line("st.global.f32 [%rd4], %f0;");
    p.line(&format!("bra {};", p1_sgot));
    p.lbl(&p1_sf16);
    p.line("mul.wide.u32 %rd0, %r0, 2;");
    p.line("add.u64 %rd3, %rd_x, %rd0;");
    p.line("ld.global.nc.u16 %r1, [%rd3];");
    p.line("mov.b32 {%h0, %h1}, %r1;");
    p.line("cvt.f32.f16 %f0, %h0;");
    p.line(&format!("@%p_wx_res bra {};", p1_swr));
    p.lbl(&p1_sgot);
    p.line("fma.rn.f32 %sum_sq, %f0, %f0, %sum_sq;");
    p.line("add.u32 %r0, %r0, 256;");
    p.line(&format!("bra {};", p1_sl));

    // Reduce sum_sq (and amax_row) across 256 threads
    p.lbl(&p1_done);
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.emit_warp_reduce_f32("%sum_sq", "%f10", "add.f32", 16);
    p.emit_warp_reduce_f32("%amax_row", "%f10", "max.f32", 16);
    p.line("setp.eq.u32 %p0, %lane, 0;");
    p.line("mov.u64 %rd0, smem_warp;");
    p.line("mov.u64 %rd1, smem_amax_warp;");
    p.line("mul.wide.u32 %rd3, %warp_id, 4;");
    p.line("add.u64 %rd0, %rd0, %rd3;");
    p.line("add.u64 %rd1, %rd1, %rd3;");
    p.line("@%p0 st.shared.f32 [%rd0], %sum_sq;");
    p.line("@%p0 st.shared.f32 [%rd1], %amax_row;");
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
    let skip_t0 = p.next_lbl("rn_skip_t0");
    p.line(&format!("@!%p0 bra {};", skip_t0));
    p.line("mov.f32 %f0, 0f00000000;");
    p.line("mov.f32 %f1, 0f00000000;");
    p.line("mov.u64 %rd0, smem_warp;");
    p.line("mov.u64 %rd1, smem_amax_warp;");
    for w in 0..8 {
        p.line(&format!("ld.shared.f32 %f2, [%rd0+{}];", w * 4));
        p.line("add.f32 %f0, %f0, %f2;");
        p.line(&format!("ld.shared.f32 %f3, [%rd1+{}];", w * 4));
        p.line("max.f32 %f1, %f1, %f3;");
    }
    p.line("cvt.rn.f32.u32 %f2, %K;");
    p.line("div.rn.f32 %f0, %f0, %f2;");
    p.line("add.f32 %f0, %f0, %eps;");
    p.line("sqrt.rn.f32 %f0, %f0;");
    p.line("div.rn.f32 %f0, 0f3F800000, %f0;");
    p.line("mul.f32 %f1, %f1, %f0;");
    p.line("mov.u64 %rd0, smem_scalar;");
    p.line("st.shared.f32 [%rd0], %f0;");
    p.line("st.shared.f32 [%rd0+4], %f1;");
    p.lbl(&skip_t0);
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
    p.line("ld.shared.f32 %amax_row, [%rd0+4];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_smem", &["%inv_rms".to_string()]);
    }
    p.lbl(&after_p1);

    // Helper: load vec4 xv from x (BF16 / F16 / F32) for k4 index in reg `idx_reg`
    let emit_load_v4_p2 = |p: &mut PtxBuf, idx_reg: &str, write_f32_if_req: bool| {
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        let l_bf = p.next_lbl("rn_lbf");
        let l_f16 = p.next_lbl("rn_lf16");
        let l_got = p.next_lbl("rn_lgot");
        p.line(&format!("@%p_bf16 bra {};", l_bf));
        p.line(&format!("@%p_x_f16 bra {};", l_f16));
        p.line(&format!("mul.wide.u32 %rd0, {}, 16;", idx_reg));
        p.line("add.u64 %rd3, %rd_x, %rd0;");
        p.line("ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3];");
        p.line(&format!("bra {};", l_got));
        p.lbl(&l_bf);
        p.line(&format!("mul.wide.u32 %rd0, {}, 8;", idx_reg));
        p.line("add.u64 %rd3, %rd_x, %rd0;");
        p.line("ld.global.nc.v2.u32 {%r1, %r2}, [%rd3];");
        p.line("and.b32 %r3, %r1, 65535;");
        p.line("shl.b32 %r3, %r3, 16;");
        p.line("mov.b32 %f0, %r3;");
        p.line("and.b32 %r3, %r1, -65536;");
        p.line("mov.b32 %f1, %r3;");
        p.line("and.b32 %r3, %r2, 65535;");
        p.line("shl.b32 %r3, %r3, 16;");
        p.line("mov.b32 %f2, %r3;");
        p.line("and.b32 %r3, %r2, -65536;");
        p.line("mov.b32 %f3, %r3;");
        p.line(&format!("bra {};", l_got));
        p.lbl(&l_f16);
        p.line(&format!("mul.wide.u32 %rd0, {}, 8;", idx_reg));
        p.line("add.u64 %rd3, %rd_x, %rd0;");
        p.line("ld.global.v2.u32 {%r1, %r2}, [%rd3];");
        p.line("mov.b32 {%h0, %h1}, %r1;");
        p.line("mov.b32 {%h2, %h3}, %r2;");
        p.line("cvt.f32.f16 %f0, %h0;");
        p.line("cvt.f32.f16 %f1, %h1;");
        p.line("cvt.f32.f16 %f2, %h2;");
        p.line("cvt.f32.f16 %f3, %h3;");
        p.lbl(&l_got);
        if profile_clocks {
            emit_clk_end_b32(
                p,
                "%clk_t1",
                "%clk_t0",
                "%clk_gmem",
                &["%f0".to_string(), "%f3".to_string()],
            );
        }
        let l_skip_norm = p.next_lbl("rn_snorm");
        let l_skip_gam = p.next_lbl("rn_sgam");
        p.line(&format!("@%p_qonly bra {};", l_skip_norm));
        for idx in 0..4 {
            p.line(&format!("mul.f32 %f{}, %f{}, %inv_rms;", idx, idx));
        }
        p.line(&format!("@%p_skip_gam bra {};", l_skip_gam));
        p.line(&format!("mul.wide.u32 %rd0, {}, 16;", idx_reg));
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
        p.lbl(&l_skip_gam);
        p.lbl(&l_skip_norm);
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        // Invariant: `out_f32` ALWAYS holds unrotated normalized F32 while `out_i8` holds FWHT-rotated INT8.
        if write_f32_if_req {
            let l_skip_of32 = p.next_lbl("rn_sof32");
            p.line(&format!("@!%p_f32 bra {};", l_skip_of32));
            p.line(&format!("mul.wide.u32 %rd0, {}, 16;", idx_reg));
            p.line("add.u64 %rd4, %rd_of32, %rd0;");
            p.line("st.global.v4.f32 [%rd4], {%f0, %f1, %f2, %f3};");
            p.lbl(&l_skip_of32);
        }
        let l_skip_fwht = p.next_lbl("rn_sfwht");
        p.line(&format!("@!%p_fwht bra {};", l_skip_fwht));
        p.emit_fwht_128_4f("%f0", "%f1", "%f2", "%f3", "%lane", "%f16", "%f17", "%f18", "%r20", "%p10");
        p.lbl(&l_skip_fwht);
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        }
    };

    // Branch A: write_i8_sym && !write_f16
    let not_i8sym_fast = p.next_lbl("rn_not_i8sym");
    p.line("not.pred %p2, %p_f16;");
    p.line("and.pred %p0, %p_i8sym, %p2;");
    p.line(&format!("@!%p0 bra {};", not_i8sym_fast));

    // scales_base = out_f16_ptr + align_up(M * K, 256)
    p.line("mul.wide.u32 %rd0, %M, %K;");
    p.line("add.u64 %rd0, %rd0, 255;");
    p.line("and.b64 %rd0, %rd0, -256;");
    p.line("add.u64 %rd_sc, %rd_of16, %rd0;");
    p.line("mul.wide.u32 %rd0, %row, %K;");
    p.line("add.u64 %rd5, %rd_of16, %rd0;"); // out_i8 row base

    // General-path 2-pass transposed H_128 (`flags & 65536`, e.g., Layer 0 BF16 input):
    let gen_p2_skip = p.next_lbl("rn_gen_p2_sk");
    p.line(&format!("@!%p_fwht_p2 bra {};", gen_p2_skip));
    p.line("shr.u32 %r21, %K, 7;");
    for c in 0..4usize {
        let sk_gl = p.next_lbl(&format!("rn_gp2_ld_{}", c));
        if c == 0 {
            p.line("mov.u32 %r11, %ltid;");
        } else {
            p.line(&format!("add.u32 %r11, %ltid, {};", c * 256));
        }
        p.line("setp.lt.u32 %p14, %r11, %K4;");
        p.line(&format!("@!%p14 bra {};", sk_gl));
        emit_load_v4_p2(p, "%r11", true);
        p.lbl(&sk_gl);
        p.emit_rot128_scatter_v4(
            c,
            "%r25",
            "%K4",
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
    let gen_p2_row = p.next_lbl("rn_gen_p2_row");
    p.line(&format!("@!%p_i8_g128 bra {};", gen_p2_row));
    p.line("shr.u32 %n_grps, %K, 7;");
    p.line("mul.wide.u32 %rd0, %row, %n_grps;");
    p.line("shl.b64 %rd0, %rd0, 2;");
    p.line("add.u64 %rd_sc, %rd_sc, %rd0;");
    p.line(&format!("bra {};", rn_g128_p2_gather));
    p.lbl(&gen_p2_row);
    p.line("mov.f32 %amax_row, 0f00000000;");
    for c in 0..4usize {
        let sk_gr = p.next_lbl(&format!("rn_gp2_gr_{}", c));
        p.emit_rot128_gather_v4_and_fwht(
            c,
            "%r25",
            "%K4",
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
            "%r20",
            "%p10",
            &sk_gr,
        );
        for idx in 0..4usize {
            p.line(&format!("abs.f32 %f{}, %xc{};", 8 + idx, c * 4 + idx));
        }
        p.line("max.f32 %f8, %f8, %f9;");
        p.line("max.f32 %f10, %f10, %f11;");
        p.line("max.f32 %f8, %f8, %f10;");
        p.line("max.f32 %amax_row, %amax_row, %f8;");
        p.lbl(&sk_gr);
    }
    p.line(&format!("bra {};", rn_fr_p2_cta_red));
    p.lbl(&gen_p2_skip);

    // A1: i8_g128
    let not_g128 = p.next_lbl("rn_not_g128");
    p.line(&format!("@!%p_i8_g128 bra {};", not_g128));
    p.line("shr.u32 %n_grps, %K, 7;");
    p.line("mul.wide.u32 %rd0, %row, %n_grps;");
    p.line("shl.b64 %rd0, %rd0, 2;");
    p.line("add.u64 %rd_sc, %rd_sc, %rd0;");
    p.line("mov.u32 %r10, %warp_id;");
    let g128_loop = p.next_lbl("rn_g128_l");
    p.lbl(&g128_loop);
    p.line("setp.ge.u32 %p0, %r10, %n_grps;");
    p.line(&format!("@%p0 bra {};", exit_lbl));
    p.line("shl.b32 %r11, %r10, 5;");
    p.line("add.u32 %r11, %r11, %lane;"); // k4
    emit_load_v4_p2(p, "%r11", true);
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    for idx in 0..4 {
        p.line(&format!("abs.f32 %f{}, %f{};", 8 + idx, idx));
    }
    p.line("max.f32 %f8, %f8, %f9;");
    p.line("max.f32 %f10, %f10, %f11;");
    p.line("max.f32 %f8, %f8, %f10;");
    p.emit_warp_reduce_f32("%f8", "%f9", "max.f32", 16);
    p.line("div.rn.f32 %f9, %f8, 0f42FE0000;"); // d
    p.line("setp.gt.f32 %p0, %f8, 0f00000000;");
    p.line("div.rn.f32 %f10, 0f42FE0000, %f8;");
    p.line("selp.f32 %f10, %f10, 0f00000000, %p0;"); // id
    for idx in 0..4 {
        p.line(&format!("mul.f32 %f11, %f{}, %f10;", idx));
        p.emit_round_i8(&format!("%s{}", idx), "%f11", "%f12", "%f13", "%p0");
    }
    p.line("and.b32 %r12, %s0, 255;");
    p.line("bfi.b32 %r12, %s1, %r12, 8, 8;");
    p.line("bfi.b32 %r12, %s2, %r12, 16, 8;");
    p.line("bfi.b32 %r12, %s3, %r12, 24, 8;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("mul.wide.u32 %rd0, %r11, 4;");
    p.line("add.u64 %rd0, %rd5, %rd0;");
    p.line("st.global.u32 [%rd0], %r12;");
    p.line("setp.eq.u32 %p0, %lane, 0;");
    let g128_nosc = p.next_lbl("rn_g128_nsc");
    p.line(&format!("@!%p0 bra {};", g128_nosc));
    p.line("mul.wide.u32 %rd0, %r10, 4;");
    p.line("add.u64 %rd0, %rd_sc, %rd0;");
    p.line("st.global.f32 [%rd0], %f9;");
    p.lbl(&g128_nosc);
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }
    p.line("add.u32 %r10, %r10, 8;");
    p.line(&format!("bra {};", g128_loop));

    // A2: i8_g32
    p.lbl(&not_g128);
    let not_g32 = p.next_lbl("rn_not_g32");
    p.line(&format!("@!%p_i8_g32 bra {};", not_g32));
    p.line("shr.u32 %n_grps, %K, 5;");
    p.line("mul.wide.u32 %rd0, %row, %n_grps;");
    p.line("shl.b64 %rd0, %rd0, 2;");
    p.line("add.u64 %rd_sc, %rd_sc, %rd0;");

    let g32_no_fwht = p.next_lbl("rn_g32_nofw");
    p.line(&format!("@!%p_fwht bra {};", g32_no_fwht));
    p.line("shr.u32 %r15, %K, 7;"); // n_fwht_groups (K / 128)
    p.line("mov.u32 %r10, %warp_id;");
    let g32_fw_l = p.next_lbl("rn_g32_fwl");
    p.lbl(&g32_fw_l);
    p.line("setp.ge.u32 %p0, %r10, %r15;");
    p.line(&format!("@%p0 bra {};", exit_lbl));
    p.line("shl.b32 %r11, %r10, 5;");
    p.line("add.u32 %r11, %r11, %lane;"); // k4
    emit_load_v4_p2(p, "%r11", true);
    for idx in 0..4 {
        p.line(&format!("abs.f32 %f{}, %f{};", 8 + idx, idx));
    }
    p.line("max.f32 %f8, %f8, %f9;");
    p.line("max.f32 %f10, %f10, %f11;");
    p.line("max.f32 %f8, %f8, %f10;");
    p.emit_warp_reduce_f32("%f8", "%f9", "max.f32", 4);
    p.line("div.rn.f32 %f9, %f8, 0f42FE0000;");
    p.line("setp.gt.f32 %p0, %f8, 0f00000000;");
    p.line("div.rn.f32 %f10, 0f42FE0000, %f8;");
    p.line("selp.f32 %f10, %f10, 0f00000000, %p0;");
    for idx in 0..4 {
        p.line(&format!("mul.f32 %f11, %f{}, %f10;", idx));
        p.emit_round_i8(&format!("%s{}", idx), "%f11", "%f12", "%f13", "%p0");
    }
    p.line("and.b32 %r12, %s0, 255;");
    p.line("bfi.b32 %r12, %s1, %r12, 8, 8;");
    p.line("bfi.b32 %r12, %s2, %r12, 16, 8;");
    p.line("bfi.b32 %r12, %s3, %r12, 24, 8;");
    p.line("mul.wide.u32 %rd0, %r11, 4;");
    p.line("add.u64 %rd0, %rd5, %rd0;");
    p.line("st.global.u32 [%rd0], %r12;");
    p.line("and.b32 %r13, %lane, 7;");
    p.line("setp.eq.u32 %p0, %r13, 0;");
    let g32_fw_nsc = p.next_lbl("rn_g32_fwnsc");
    p.line(&format!("@!%p0 bra {};", g32_fw_nsc));
    p.line("shl.b32 %r13, %r10, 2;");
    p.line("shr.u32 %r14, %lane, 3;");
    p.line("or.b32 %r13, %r13, %r14;");
    p.line("mul.wide.u32 %rd0, %r13, 4;");
    p.line("add.u64 %rd0, %rd_sc, %rd0;");
    p.line("st.global.f32 [%rd0], %f9;");
    p.lbl(&g32_fw_nsc);
    p.line("add.u32 %r10, %r10, 8;");
    p.line(&format!("bra {};", g32_fw_l));

    p.lbl(&g32_no_fwht);
    p.line("mov.u32 %r10, %warp_id;");
    let g32_loop = p.next_lbl("rn_g32_l");
    p.lbl(&g32_loop);
    p.line("setp.ge.u32 %p0, %r10, %n_grps;");
    p.line(&format!("@%p0 bra {};", exit_lbl));
    p.line("shl.b32 %r11, %r10, 5;");
    p.line("add.u32 %r11, %r11, %lane;"); // k
    let g32_bf = p.next_lbl("rn_g32_bf");
    let g32_f16 = p.next_lbl("rn_g32_f16");
    let g32_got = p.next_lbl("rn_g32_got");
    p.line(&format!("@%p_bf16 bra {};", g32_bf));
    p.line(&format!("@%p_x_f16 bra {};", g32_f16));
    p.line("mul.wide.u32 %rd0, %r11, 4;");
    p.line("add.u64 %rd3, %rd_x, %rd0;");
    p.line("ld.global.f32 %f0, [%rd3];");
    p.line(&format!("bra {};", g32_got));
    p.lbl(&g32_bf);
    p.line("mul.wide.u32 %rd0, %r11, 2;");
    p.line("add.u64 %rd3, %rd_x, %rd0;");
    p.line("ld.global.nc.u16 %r1, [%rd3];");
    p.line("shl.b32 %r1, %r1, 16;");
    p.line("mov.b32 %f0, %r1;");
    p.line(&format!("bra {};", g32_got));
    p.lbl(&g32_f16);
    p.line("mul.wide.u32 %rd0, %r11, 2;");
    p.line("add.u64 %rd3, %rd_x, %rd0;");
    p.line("ld.global.nc.u16 %r1, [%rd3];");
    p.line("mov.b32 {%h0, %h1}, %r1;");
    p.line("cvt.f32.f16 %f0, %h0;");
    p.lbl(&g32_got);
    let g32_sn = p.next_lbl("rn_g32_sn");
    let g32_sgam = p.next_lbl("rn_g32_sgam");
    p.line(&format!("@%p_qonly bra {};", g32_sn));
    p.line("mul.f32 %f0, %f0, %inv_rms;");
    p.line(&format!("@%p_skip_gam bra {};", g32_sgam));
    p.line("mul.wide.u32 %rd0, %r11, 4;");
    p.line("add.u64 %rd4, %rd_gam, %rd0;");
    p.line("ld.global.nc.f32 %f4, [%rd4];");
    p.line("mul.f32 %f0, %f0, %f4;");
    p.lbl(&g32_sgam);
    p.lbl(&g32_sn);
    let g32_sf = p.next_lbl("rn_g32_sf");
    p.line(&format!("@!%p_f32 bra {};", g32_sf));
    p.line("mul.wide.u32 %rd0, %r11, 4;");
    p.line("add.u64 %rd4, %rd_of32, %rd0;");
    p.line("st.global.f32 [%rd4], %f0;");
    p.lbl(&g32_sf);
    p.line("abs.f32 %f8, %f0;");
    p.emit_warp_reduce_f32("%f8", "%f9", "max.f32", 16);
    p.line("div.rn.f32 %f9, %f8, 0f42FE0000;");
    p.line("setp.gt.f32 %p0, %f8, 0f00000000;");
    p.line("div.rn.f32 %f10, 0f42FE0000, %f8;");
    p.line("selp.f32 %f10, %f10, 0f00000000, %p0;");
    p.line("mul.f32 %f11, %f0, %f10;");
    p.emit_round_i8("%s0", "%f11", "%f12", "%f13", "%p0");
    p.emit_pack_4_i8_lanes("%s0", "%r12", "%r13");
    p.line("and.b32 %r14, %lane, 3;");
    p.line("setp.eq.u32 %p0, %r14, 0;");
    let g32_nost = p.next_lbl("rn_g32_nost");
    p.line(&format!("@!%p0 bra {};", g32_nost));
    p.line("mul.wide.u32 %rd0, %r11, 1;");
    p.line("add.u64 %rd0, %rd5, %rd0;");
    p.line("st.global.u32 [%rd0], %r12;");
    p.lbl(&g32_nost);
    p.line("setp.eq.u32 %p0, %lane, 0;");
    let g32_nsc = p.next_lbl("rn_g32_nsc");
    p.line(&format!("@!%p0 bra {};", g32_nsc));
    p.line("mul.wide.u32 %rd0, %r10, 4;");
    p.line("add.u64 %rd0, %rd_sc, %rd0;");
    p.line("st.global.f32 [%rd0], %f9;");
    p.lbl(&g32_nsc);
    p.line("add.u32 %r10, %r10, 8;");
    p.line(&format!("bra {};", g32_loop));

    // A3: i8_per_row
    p.lbl(&not_g32);
    let pr_have_amax = p.next_lbl("rn_pr_have_am");
    let pr_ext_amax = p.next_lbl("rn_pr_ext_am");
    emit_test_ext_amax(p, "%p0", "%p1");
    p.line(&format!("@%p0 bra {};", pr_ext_amax));
    p.line("or.pred %p0, %p_qonly, %p_fwht;");
    p.line(&format!("@!%p0 bra {};", pr_have_amax));
    p.line("mov.f32 %amax_row, 0f00000000;");
    p.line("mov.u32 %r10, %ltid;");
    let pr_am_l = p.next_lbl("rn_pr_aml");
    let pr_am_done = p.next_lbl("rn_pr_amd");
    p.lbl(&pr_am_l);
    p.line("setp.ge.u32 %p0, %r10, %K4;");
    p.line(&format!("@%p0 bra {};", pr_am_done));
    emit_load_v4_p2(p, "%r10", false);
    for idx in 0..4 {
        p.line(&format!("abs.f32 %f{}, %f{};", idx, idx));
        p.line(&format!("max.f32 %amax_row, %amax_row, %f{};", idx));
    }
    p.line("add.u32 %r10, %r10, 256;");
    p.line(&format!("bra {};", pr_am_l));
    p.lbl(&pr_am_done);
    p.emit_warp_reduce_f32("%amax_row", "%f10", "max.f32", 16);
    p.line("setp.eq.u32 %p0, %lane, 0;");
    p.line("mov.u64 %rd1, smem_amax_warp;");
    p.line("mul.wide.u32 %rd3, %warp_id, 4;");
    p.line("add.u64 %rd1, %rd1, %rd3;");
    p.line("@%p0 st.shared.f32 [%rd1], %amax_row;");
    p.line("bar.sync 0;");
    p.line("setp.eq.u32 %p0, %ltid, 0;");
    let pr_sk = p.next_lbl("rn_pr_sk");
    p.line(&format!("@!%p0 bra {};", pr_sk));
    p.line("mov.f32 %f1, 0f00000000;");
    p.line("mov.u64 %rd1, smem_amax_warp;");
    for w in 0..8 {
        p.line(&format!("ld.shared.f32 %f3, [%rd1+{}];", w * 4));
        p.line("max.f32 %f1, %f1, %f3;");
    }
    p.line("mov.u64 %rd0, smem_scalar;");
    p.line("st.shared.f32 [%rd0+4], %f1;");
    p.lbl(&pr_sk);
    p.line("bar.sync 0;");
    p.line("mov.u64 %rd0, smem_scalar;");
    p.line("ld.shared.f32 %amax_row, [%rd0+4];");
    p.line(&format!("bra {};", pr_have_amax));
    p.lbl(&pr_ext_amax);
    emit_load_ext_amax(p);

    p.lbl(&pr_have_amax);
    p.line("div.rn.f32 %f14, %amax_row, 0f42FE0000;"); // d
    p.line("setp.gt.f32 %p0, %amax_row, 0f00000000;");
    p.line("div.rn.f32 %f15, 0f42FE0000, %amax_row;");
    p.line("selp.f32 %f15, %f15, 0f00000000, %p0;"); // id
    p.line("setp.eq.u32 %p0, %ltid, 0;");
    let pr_nos = p.next_lbl("rn_pr_nos");
    p.line(&format!("@!%p0 bra {};", pr_nos));
    p.line("mul.wide.u32 %rd0, %row, 4;");
    p.line("add.u64 %rd0, %rd_sc, %rd0;");
    p.line("st.global.f32 [%rd0], %f14;");
    p.lbl(&pr_nos);
    p.line("mov.u32 %r10, %ltid;");
    let pr_qloop = p.next_lbl("rn_pr_ql");
    p.lbl(&pr_qloop);
    p.line("setp.ge.u32 %p0, %r10, %K4;");
    p.line(&format!("@%p0 bra {};", exit_lbl));
    emit_load_v4_p2(p, "%r10", true);
    for idx in 0..4 {
        p.line(&format!("mul.f32 %f11, %f{}, %f15;", idx));
        p.emit_round_i8(&format!("%s{}", idx), "%f11", "%f12", "%f13", "%p0");
    }
    p.line("and.b32 %r12, %s0, 255;");
    p.line("bfi.b32 %r12, %s1, %r12, 8, 8;");
    p.line("bfi.b32 %r12, %s2, %r12, 16, 8;");
    p.line("bfi.b32 %r12, %s3, %r12, 24, 8;");
    p.line("mul.wide.u32 %rd0, %r10, 4;");
    p.line("add.u64 %rd0, %rd5, %rd0;");
    p.line("st.global.u32 [%rd0], %r12;");
    p.line("add.u32 %r10, %r10, 256;");
    p.line(&format!("bra {};", pr_qloop));

    // Branch B: write_f32 and/or write_f16
    p.lbl(&not_i8sym_fast);
    p.line("mul.wide.u32 %rd0, %row, %K;");
    p.line("shl.b64 %rd0, %rd0, 1;");
    p.line("add.u64 %rd_of16, %rd_of16, %rd0;");
    let skip_f32_f16 = p.next_lbl("rn_sk_ff");
    p.line("or.pred %p0, %p_f32, %p_f16;");
    p.line(&format!("@!%p0 bra {};", skip_f32_f16));
    let ff_scl = p.next_lbl("rn_ff_scl");
    p.line(&format!("@!%p_vec4 bra {};", ff_scl));
    p.line("mov.u32 %r10, %ltid;");
    let ff_vl = p.next_lbl("rn_ff_vl");
    p.lbl(&ff_vl);
    p.line("setp.ge.u32 %p0, %r10, %K4;");
    p.line(&format!("@%p0 bra {};", skip_f32_f16));
    emit_load_v4_p2(p, "%r10", true);
    let ff_nof16 = p.next_lbl("rn_ff_nof16");
    p.line(&format!("@!%p_f16 bra {};", ff_nof16));
    for idx in 0..4 {
        p.line(&format!("min.f32 %f{}, %f{}, 0f477FE000;", idx, idx)); // clamp +/-65504
        p.line(&format!("max.f32 %f{}, %f{}, 0fC77FE000;", idx, idx));
        p.line(&format!("cvt.rn.f16.f32 %h{}, %f{};", idx, idx));
    }
    p.line("mov.b32 %r12, {%h0, %h1};");
    p.line("mov.b32 %r13, {%h2, %h3};");
    p.line("mul.wide.u32 %rd0, %r10, 8;");
    p.line("add.u64 %rd0, %rd_of16, %rd0;");
    p.line("st.global.v2.u32 [%rd0], {%r12, %r13};");
    p.lbl(&ff_nof16);
    p.line("add.u32 %r10, %r10, 256;");
    p.line(&format!("bra {};", ff_vl));

    // Scalar f32/f16 fallback when K % 4 != 0
    p.lbl(&ff_scl);
    p.line("mov.u32 %r10, %ltid;");
    let ff_sl = p.next_lbl("rn_ff_sl");
    p.lbl(&ff_sl);
    p.line("setp.ge.u32 %p0, %r10, %K;");
    p.line(&format!("@%p0 bra {};", skip_f32_f16));
    let ffs_bf = p.next_lbl("rn_ffs_bf");
    let ffs_f16 = p.next_lbl("rn_ffs_f16");
    let ffs_got = p.next_lbl("rn_ffs_got");
    p.line(&format!("@%p_bf16 bra {};", ffs_bf));
    p.line(&format!("@%p_x_f16 bra {};", ffs_f16));
    p.line("mul.wide.u32 %rd0, %r10, 4;");
    p.line("add.u64 %rd3, %rd_x, %rd0;");
    p.line("ld.global.f32 %f0, [%rd3];");
    p.line(&format!("bra {};", ffs_got));
    p.lbl(&ffs_bf);
    p.line("mul.wide.u32 %rd0, %r10, 2;");
    p.line("add.u64 %rd3, %rd_x, %rd0;");
    p.line("ld.global.nc.u16 %r1, [%rd3]; shl.b32 %r1, %r1, 16; mov.b32 %f0, %r1;");
    p.line(&format!("bra {};", ffs_got));
    p.lbl(&ffs_f16);
    p.line("mul.wide.u32 %rd0, %r10, 2;");
    p.line("add.u64 %rd3, %rd_x, %rd0;");
    p.line("ld.global.nc.u16 %r1, [%rd3]; mov.b32 {%h0, %h1}, %r1; cvt.f32.f16 %f0, %h0;");
    p.lbl(&ffs_got);
    let ffs_sn = p.next_lbl("rn_ffs_sn");
    let ffs_sgam = p.next_lbl("rn_ffs_sgam");
    p.line(&format!("@%p_qonly bra {};", ffs_sn));
    p.line("mul.f32 %f0, %f0, %inv_rms;");
    p.line(&format!("@%p_skip_gam bra {};", ffs_sgam));
    p.line("mul.wide.u32 %rd0, %r10, 4;");
    p.line("add.u64 %rd4, %rd_gam, %rd0;");
    p.line("ld.global.nc.f32 %f4, [%rd4];");
    p.line("mul.f32 %f0, %f0, %f4;");
    p.lbl(&ffs_sgam);
    p.lbl(&ffs_sn);
    let ffs_nf32 = p.next_lbl("rn_ffs_nf32");
    p.line(&format!("@!%p_f32 bra {};", ffs_nf32));
    p.line("mul.wide.u32 %rd0, %r10, 4;");
    p.line("add.u64 %rd4, %rd_of32, %rd0;");
    p.line("st.global.f32 [%rd4], %f0;");
    p.lbl(&ffs_nf32);
    let ffs_nf16 = p.next_lbl("rn_ffs_nf16");
    p.line(&format!("@!%p_f16 bra {};", ffs_nf16));
    p.line("min.f32 %f0, %f0, 0f477FE000; max.f32 %f0, %f0, 0fC77FE000;");
    p.line("cvt.rn.f16.f32 %h0, %f0;");
    p.line("mov.b32 %r12, {%h0, %h0};");
    p.line("mul.wide.u32 %rd0, %r10, 2;");
    p.line("add.u64 %rd4, %rd_of16, %rd0;");
    p.line("st.global.u16 [%rd4], %r12;");
    p.lbl(&ffs_nf16);
    p.line("add.u32 %r10, %r10, 256;");
    p.line(&format!("bra {};", ff_sl));

    p.lbl(&skip_f32_f16);
    p.lbl(&exit_lbl);
    if profile_clocks {
        emit_clk_flush(p, 7);
    }
    p.line("ret;");
    p.raw("}\n");
}

/// Emits `qknorm_rope_hm_pack` (per-head RMSNorm + NeoX/GPT-J RoPE + Head-Major F16/F32 KV pack).
pub(super) fn emit_qknorm_rope_hm_pack(p: &mut PtxBuf) {
    p.raw(".visible .entry qknorm_rope_hm_pack(");
    p.raw("    .param .u64 p_q_ptr,");
    p.raw("    .param .u64 p_k_tm_ptr,");
    p.raw("    .param .u64 p_v_tm_ptr,");
    p.raw("    .param .u64 p_k_hm_ptr,");
    p.raw("    .param .u64 p_v_hm_ptr,");
    p.raw("    .param .u64 p_q_norm_ptr,");
    p.raw("    .param .u64 p_k_norm_ptr,");
    p.raw("    .param .u64 p_cos_ptr,");
    p.raw("    .param .u64 p_sin_ptr,");
    p.raw("    .param .u64 p_q_pos_ptr,");
    p.raw("    .param .u32 p_M,");
    p.raw("    .param .u32 p_Hq,");
    p.raw("    .param .u32 p_Hkv,");
    p.raw("    .param .u32 p_head_dim,");
    p.raw("    .param .u32 p_kv_stride,");
    p.raw("    .param .u32 p_kv_write_offset,");
    p.raw("    .param .u32 p_pos_offset,");
    p.raw("    .param .f32 p_eps,");
    p.raw("    .param .u32 p_flags,");
    p.raw("    .param .u32 p_q_slice_pos,");
    p.raw("    .param .u64 p_tok_to_unique_ptr");
    p.raw(")");
    p.raw("{");
    p.line(".reg .pred %p<16>;");
    p.line(".reg .pred %p_kv_only, %p_q_only, %p_is_q, %p_neox, %p_qsingle, %p_kv_f16, %p_norm, %p_kf16_p, %p_q_ktm;");
    p.line(".reg .u32 %lane, %bx, %tok, %M, %Hq, %Hkv, %hd, %half_d, %kvs, %kvwo, %pos_off, %flags, %qsp;");
    p.line(".reg .u32 %h_idx, %pos, %p_src, %tot_h, %r<20>;");
    p.line(".reg .b16 %h<8>;");
    p.line(".reg .f32 %eps, %sum_sq, %inv_rms, %r0_a<8>, %r1_a<8>, %f<16>;");
    p.line(".reg .u64 %rd_q, %rd_ktm, %rd_vtm, %rd_khm, %rd_vhm, %rd_norm, %rd_cos, %rd_sin, %rd_qpos, %rd_src, %rd_dst, %rd_qdst, %rd_utok, %rd<12>;");

    let exit_lbl = p.next_lbl("qk_exit");
    let heads_per_cta = CUDA_QKNORM_ROPE_THREADS / 32;
    p.line("mov.u32 %r0, %tid.x;");
    p.line("and.b32 %lane, %r0, 31;");
    p.line("shr.u32 %r0, %r0, 5;");
    p.line("mov.u32 %bx, %ctaid.x;");
    p.line(&format!("mad.lo.u32 %bx, %bx, {}, %r0;", heads_per_cta));
    p.line("mov.u32 %tok, %ctaid.y;");
    p.line("ld.param.u32 %M, [p_M];");
    p.line("ld.param.u32 %Hq, [p_Hq];");
    p.line("ld.param.u32 %Hkv, [p_Hkv];");
    p.line("ld.param.u32 %hd, [p_head_dim];");
    p.line("ld.param.u32 %kvs, [p_kv_stride];");
    p.line("ld.param.u32 %kvwo, [p_kv_write_offset];");
    p.line("ld.param.u32 %pos_off, [p_pos_offset];");
    p.line("ld.param.f32 %eps, [p_eps];");
    p.line("ld.param.u32 %flags, [p_flags];");
    p.line("ld.param.u32 %qsp, [p_q_slice_pos];");

    p.line("and.b32 %r0, %flags, 1;");
    p.line("setp.ne.u32 %p_neox, %r0, 0;");
    p.line("and.b32 %r0, %flags, 2;");
    p.line("setp.ne.u32 %p_qsingle, %r0, 0;");
    p.line("and.b32 %r0, %flags, 4;");
    p.line("setp.ne.u32 %p_kv_f16, %r0, 0;");
    p.line("and.b32 %r0, %flags, 8;");
    p.line("setp.ne.u32 %p_kv_only, %r0, 0;");
    p.line("and.b32 %r0, %flags, 16;");
    p.line("setp.ne.u32 %p_q_only, %r0, 0;");

    p.line("add.u32 %r1, %Hq, %bx;");
    p.line("selp.u32 %h_idx, %r1, %bx, %p_kv_only;");
    p.line("setp.lt.u32 %p_is_q, %h_idx, %Hq;");
    p.line("and.b32 %r0, %flags, 32;");
    p.line("setp.ne.u32 %p_q_ktm, %r0, 0;");
    p.line("and.pred %p_q_ktm, %p_q_ktm, %p_is_q;");
    p.line("add.u32 %tot_h, %Hq, %Hkv;");

    // Bounds check
    p.line("setp.ge.u32 %p0, %tok, %M;");
    p.line("setp.ge.u32 %p1, %h_idx, %tot_h;");
    p.line("or.pred %p0, %p0, %p1;");
    p.line("setp.gt.u32 %p1, %tok, 0;");
    p.line("and.pred %p1, %p1, %p_qsingle;");
    p.line("and.pred %p1, %p1, %p_is_q;");
    p.line("or.pred %p0, %p0, %p1;");
    p.line("and.pred %p1, %p_kv_only, %p_is_q;");
    p.line("or.pred %p0, %p0, %p1;");
    p.line("not.pred %p2, %p_is_q;");
    p.line("and.pred %p1, %p_q_only, %p2;");
    p.line("or.pred %p0, %p0, %p1;");
    p.line(&format!("@%p0 bra {};", exit_lbl));

    p.line("ld.param.u64 %rd_q, [p_q_ptr];");
    p.line("ld.param.u64 %rd_ktm, [p_k_tm_ptr];");
    p.line("ld.param.u64 %rd_vtm, [p_v_tm_ptr];");
    p.line("ld.param.u64 %rd_khm, [p_k_hm_ptr];");
    p.line("ld.param.u64 %rd_vhm, [p_v_hm_ptr];");
    p.line("ld.param.u64 %rd_cos, [p_cos_ptr];");
    p.line("ld.param.u64 %rd_sin, [p_sin_ptr];");
    p.line("ld.param.u64 %rd_qpos, [p_q_pos_ptr];");
    p.line("ld.param.u64 %rd0, [p_q_norm_ptr];");
    p.line("ld.param.u64 %rd1, [p_k_norm_ptr];");
    p.line("selp.u64 %rd_norm, %rd0, %rd1, %p_is_q;");
    p.line("setp.ne.u64 %p_norm, %rd_norm, 0;");

    p.line("shr.u32 %half_d, %hd, 1;");

    // Resolve pos
    p.line("and.pred %p0, %p_qsingle, %p_is_q;");
    p.line("add.u32 %pos, %pos_off, %tok;");
    p.line("setp.ne.u64 %p1, %rd_qpos, 0;");
    p.line("not.pred %p2, %p0;");
    p.line("and.pred %p1, %p1, %p2;");
    let no_qpos = p.next_lbl("qk_noqpos");
    p.line(&format!("@!%p1 bra {};", no_qpos));
    p.line("mul.wide.u32 %rd0, %tok, 4;");
    p.line("add.u64 %rd0, %rd_qpos, %rd0;");
    p.line("ld.global.nc.u32 %r2, [%rd0];");
    p.line("add.u32 %pos, %pos_off, %r2;");
    p.lbl(&no_qpos);
    p.line("selp.u32 %pos, %qsp, %pos, %p0;");

    p.line("mul.wide.u32 %rd0, %pos, %half_d;");
    p.line("shl.b64 %rd0, %rd0, 2;");
    p.line("add.u64 %rd_cos, %rd_cos, %rd0;");
    p.line("add.u64 %rd_sin, %rd_sin, %rd0;");

    p.line("selp.u32 %r10, 0, %tok, %p0;");
    p.line("mov.u32 %p_src, %r10;");
    p.line("ld.param.u64 %rd_utok, [p_tok_to_unique_ptr];");
    p.line("setp.ne.u64 %p1, %rd_utok, 0;");
    p.line("not.pred %p2, %p0;");
    p.line("and.pred %p1, %p1, %p2;");
    let no_utok = p.next_lbl("qk_noutok");
    p.line(&format!("@!%p1 bra {};", no_utok));
    p.line("mul.wide.u32 %rd0, %tok, 4;");
    p.line("add.u64 %rd0, %rd_utok, %rd0;");
    p.line("ld.global.nc.u32 %p_src, [%rd0];");
    p.lbl(&no_utok);
    p.line("mad.lo.u32 %r11, %r10, %Hq, %h_idx;");
    p.line("mul.wide.u32 %rd6, %r11, %hd;");
    p.line("shl.b64 %rd6, %rd6, 2;");
    p.line("add.u64 %rd_qdst, %rd_q, %rd6;");

    p.line("mad.lo.u32 %r2, %p_src, %Hq, %h_idx;");
    p.line("mul.wide.u32 %rd0, %r2, %hd;");
    p.line("shl.b64 %rd0, %rd0, 2;");
    p.line("sub.u32 %r3, %h_idx, %Hq;");
    p.line("mad.lo.u32 %r4, %p_src, %Hkv, %r3;");
    p.line("mul.wide.u32 %rd1, %r4, %hd;");
    p.line("shl.b64 %rd1, %rd1, 2;");
    p.line("selp.u64 %rd2, %rd0, %rd1, %p_is_q;"); // src_bytes
    p.line("selp.u64 %rd6, %rd_ktm, %rd_q, %p_q_ktm;");
    p.line("add.u64 %rd_src, %rd_ktm, %rd2;");
    p.line("add.u64 %rd3, %rd6, %rd2;");
    p.line("selp.u64 %rd_src, %rd3, %rd_src, %p_is_q;");

    // dst_bytes for K/V HM
    p.line("add.u32 %r5, %kvwo, %tok;");
    p.line("mad.lo.u32 %r5, %r3, %kvs, %r5;");
    p.line("mul.wide.u32 %rd3, %r5, %hd;");
    p.line("shl.b64 %rd4, %rd3, 1;");
    p.line("shl.b64 %rd5, %rd3, 2;");
    p.line("selp.u64 %rd3, %rd4, %rd5, %p_kv_f16;"); // hm_bytes
    p.line("add.u64 %rd_khm, %rd_khm, %rd3;");
    p.line("add.u64 %rd_vhm, %rd_vhm, %rd3;");
    p.line("add.u64 %rd_vtm, %rd_vtm, %rd2;");

    // Load Q/K pairs into r0_a<8>, r1_a<8> and compute sum_sq
    p.line("mov.f32 %sum_sq, 0f00000000;");
    for iter in 0..8usize {
        p.line(&format!("add.u32 %r6, %lane, {};", iter * 32));
        let skip_ld = p.next_lbl(&format!("qk_sld_{}", iter));
        p.line("setp.ge.u32 %p0, %r6, %half_d;");
        p.line(&format!("@%p0 bra {};", skip_ld));
        let ld_gptj = p.next_lbl(&format!("qk_lgj_{}", iter));
        let ld_done = p.next_lbl(&format!("qk_ldn_{}", iter));
        p.line(&format!("@!%p_neox bra {};", ld_gptj));
        p.line("mul.wide.u32 %rd0, %r6, 4;");
        p.line("add.u64 %rd0, %rd_src, %rd0;");
        p.line(&format!("ld.global.nc.f32 %r0_a{}, [%rd0];", iter));
        p.line("mul.wide.u32 %rd1, %half_d, 4;");
        p.line("add.u64 %rd0, %rd0, %rd1;");
        p.line(&format!("ld.global.nc.f32 %r1_a{}, [%rd0];", iter));
        p.line(&format!("bra {};", ld_done));
        p.lbl(&ld_gptj);
        p.line("mul.wide.u32 %rd0, %r6, 8;");
        p.line("add.u64 %rd0, %rd_src, %rd0;");
        p.line(&format!(
            "ld.global.nc.v2.f32 {{%r0_a{}, %r1_a{}}}, [%rd0];",
            iter, iter
        ));
        p.lbl(&ld_done);
        p.line(&format!(
            "fma.rn.f32 %sum_sq, %r0_a{}, %r0_a{}, %sum_sq;",
            iter, iter
        ));
        p.line(&format!(
            "fma.rn.f32 %sum_sq, %r1_a{}, %r1_a{}, %sum_sq;",
            iter, iter
        ));
        p.lbl(&skip_ld);
    }

    p.line("mov.f32 %inv_rms, 0f3F800000;");
    let skip_norm = p.next_lbl("qk_sknorm");
    p.line(&format!("@!%p_norm bra {};", skip_norm));
    p.emit_warp_reduce_f32("%sum_sq", "%f0", "add.f32", 16);
    p.line("cvt.rn.f32.u32 %f0, %hd;");
    p.line("div.rn.f32 %f0, %sum_sq, %f0;");
    p.line("add.f32 %f0, %f0, %eps;");
    p.line("sqrt.rn.f32 %f0, %f0;");
    p.line("div.rn.f32 %inv_rms, 0f3F800000, %f0;");
    p.lbl(&skip_norm);

    // Apply norm + RoPE and store Q or K
    p.line("and.b32 %r0, %hd, 3;");
    p.line("setp.eq.u32 %p0, %r0, 0;");
    p.line("not.pred %p1, %p_is_q;");
    p.line("and.pred %p_kf16_p, %p1, %p_kv_f16;");
    p.line("and.pred %p_kf16_p, %p_kf16_p, %p0;");

    for iter in 0..8usize {
        p.line(&format!("add.u32 %r6, %lane, {};", iter * 32));
        p.line("setp.lt.u32 %p0, %r6, %half_d;");
        // If entire warp has r6 >= half_d we can skip rest; compute valid rx0/rx1 cleanly
        p.line("mov.f32 %f0, 0f00000000;");
        p.line("mov.f32 %f1, 0f00000000;");
        let st_done = p.next_lbl(&format!("qk_stdn_{}", iter));
        let st_not_valid = p.next_lbl(&format!("qk_stnv_{}", iter));
        p.line(&format!("@!%p0 bra {};", st_not_valid));

        p.line(&format!("mov.f32 %f0, %r0_a{};", iter));
        p.line(&format!("mov.f32 %f1, %r1_a{};", iter));
        let st_nnorm = p.next_lbl(&format!("qk_stnn_{}", iter));
        p.line(&format!("@!%p_norm bra {};", st_nnorm));
        let st_n_gj = p.next_lbl(&format!("qk_stngj_{}", iter));
        let st_n_dn = p.next_lbl(&format!("qk_stndn_{}", iter));
        p.line(&format!("@!%p_neox bra {};", st_n_gj));
        p.line("mul.wide.u32 %rd0, %r6, 4;");
        p.line("add.u64 %rd0, %rd_norm, %rd0;");
        p.line("ld.global.nc.f32 %f2, [%rd0];");
        p.line("mul.wide.u32 %rd1, %half_d, 4;");
        p.line("add.u64 %rd0, %rd0, %rd1;");
        p.line("ld.global.nc.f32 %f3, [%rd0];");
        p.line(&format!("bra {};", st_n_dn));
        p.lbl(&st_n_gj);
        p.line("mul.wide.u32 %rd0, %r6, 8;");
        p.line("add.u64 %rd0, %rd_norm, %rd0;");
        p.line("ld.global.nc.v2.f32 {%f2, %f3}, [%rd0];");
        p.lbl(&st_n_dn);
        p.line("mul.f32 %f0, %f0, %inv_rms; mul.f32 %f0, %f0, %f2;");
        p.line("mul.f32 %f1, %f1, %inv_rms; mul.f32 %f1, %f1, %f3;");
        p.lbl(&st_nnorm);

        p.line("mul.wide.u32 %rd0, %r6, 4;");
        p.line("add.u64 %rd1, %rd_cos, %rd0;");
        p.line("add.u64 %rd2, %rd_sin, %rd0;");
        p.line("ld.global.nc.f32 %f4, [%rd1];"); // c
        p.line("ld.global.nc.f32 %f5, [%rd2];"); // s
        p.line("mul.f32 %f6, %f0, %f4;");
        p.line("neg.f32 %f7, %f1;");
        p.line("fma.rn.f32 %f6, %f7, %f5, %f6;"); // rx0 = x0*c - x1*s
        p.line("mul.f32 %f7, %f0, %f5;");
        p.line("fma.rn.f32 %f7, %f1, %f4, %f7;"); // rx1 = x0*s + x1*c

        p.lbl(&st_not_valid);
        // Note for neox k_f16_paired, warp lane^1 shuffle must remain convergent
        let st_neox = p.next_lbl(&format!("qk_sneox_{}", iter));
        p.line(&format!("@%p_neox bra {};", st_neox));
        // GPT-J paired write
        p.line(&format!("@!%p0 bra {};", st_done));
        let gj_k = p.next_lbl(&format!("qk_gjk_{}", iter));
        p.line(&format!("@!%p_is_q bra {};", gj_k));
        p.line("mul.wide.u32 %rd0, %r6, 8;");
        p.line("add.u64 %rd0, %rd_qdst, %rd0;");
        p.line("st.global.v2.f32 [%rd0], {%f6, %f7};");
        p.line(&format!("bra {};", st_done));
        p.lbl(&gj_k);
        let gj_kf16 = p.next_lbl(&format!("qk_gjk16_{}", iter));
        p.line(&format!("@%p_kv_f16 bra {};", gj_kf16));
        p.line("mul.wide.u32 %rd0, %r6, 8;");
        p.line("add.u64 %rd0, %rd_khm, %rd0;");
        p.line("st.global.v2.f32 [%rd0], {%f6, %f7};");
        p.line(&format!("bra {};", st_done));
        p.lbl(&gj_kf16);
        p.line("min.f32 %f6, %f6, 0f477FE000; max.f32 %f6, %f6, 0fC77FE000;");
        p.line("min.f32 %f7, %f7, 0f477FE000; max.f32 %f7, %f7, 0fC77FE000;");
        p.line("cvt.rn.f16.f32 %h0, %f6;");
        p.line("cvt.rn.f16.f32 %h1, %f7;");
        p.line("mov.b32 %r7, {%h0, %h1};");
        p.line("mul.wide.u32 %rd0, %r6, 4;");
        p.line("add.u64 %rd0, %rd_khm, %rd0;");
        p.line("st.global.u32 [%rd0], %r7;");
        p.line(&format!("bra {};", st_done));

        // NeoX write (convergent shuffle path when k_f16_paired)
        p.lbl(&st_neox);
        let nx_k = p.next_lbl(&format!("qk_nxk_{}", iter));
        let nx_kf16 = p.next_lbl(&format!("qk_nxk16_{}", iter));
        p.line(&format!("@!%p_is_q bra {};", nx_k));
        p.line(&format!("@!%p0 bra {};", st_done));
        p.line("mul.wide.u32 %rd0, %r6, 4;");
        p.line("add.u64 %rd0, %rd_qdst, %rd0;");
        p.line("st.global.f32 [%rd0], %f6;");
        p.line("mul.wide.u32 %rd1, %half_d, 4;");
        p.line("add.u64 %rd0, %rd0, %rd1;");
        p.line("st.global.f32 [%rd0], %f7;");
        p.line(&format!("bra {};", st_done));

        p.lbl(&nx_k);
        p.line(&format!("@%p_kv_f16 bra {};", nx_kf16));
        p.line(&format!("@!%p0 bra {};", st_done));
        p.line("mul.wide.u32 %rd0, %r6, 4;");
        p.line("add.u64 %rd0, %rd_khm, %rd0;");
        p.line("st.global.f32 [%rd0], %f6;");
        p.line("mul.wide.u32 %rd1, %half_d, 4;");
        p.line("add.u64 %rd0, %rd0, %rd1;");
        p.line("st.global.f32 [%rd0], %f7;");
        p.line(&format!("bra {};", st_done));

        p.lbl(&nx_kf16);
        let nx_kf16_scl = p.next_lbl(&format!("qk_nxk16s_{}", iter));
        p.line(&format!("@!%p_kf16_p bra {};", nx_kf16_scl));
        p.line("min.f32 %f6, %f6, 0f477FE000; max.f32 %f6, %f6, 0fC77FE000;");
        p.line("min.f32 %f7, %f7, 0f477FE000; max.f32 %f7, %f7, 0fC77FE000;");
        p.line("shfl.sync.bfly.b32 %f8, %f6, 1, 31, 4294967295;");
        p.line("shfl.sync.bfly.b32 %f9, %f7, 1, 31, 4294967295;");
        p.line("and.b32 %r7, %lane, 1;");
        p.line("setp.eq.u32 %p1, %r7, 0;");
        p.line("and.pred %p1, %p1, %p0;");
        p.line("add.u32 %r8, %r6, 1;");
        p.line("setp.lt.u32 %p2, %r8, %half_d;");
        p.line("and.pred %p1, %p1, %p2;");
        p.line(&format!("@!%p1 bra {};", st_done));
        p.line("cvt.rn.f16.f32 %h0, %f6; cvt.rn.f16.f32 %h1, %f8;");
        p.line("mov.b32 %r9, {%h0, %h1};");
        p.line("mul.wide.u32 %rd0, %r6, 2;");
        p.line("add.u64 %rd0, %rd_khm, %rd0;");
        p.line("st.global.u32 [%rd0], %r9;");
        p.line("cvt.rn.f16.f32 %h0, %f7; cvt.rn.f16.f32 %h1, %f9;");
        p.line("mov.b32 %r9, {%h0, %h1};");
        p.line("mul.wide.u32 %rd1, %half_d, 2;");
        p.line("add.u64 %rd0, %rd0, %rd1;");
        p.line("st.global.u32 [%rd0], %r9;");
        p.line(&format!("bra {};", st_done));

        p.lbl(&nx_kf16_scl);
        p.line(&format!("@!%p0 bra {};", st_done));
        p.line("min.f32 %f6, %f6, 0f477FE000; max.f32 %f6, %f6, 0fC77FE000;");
        p.line("min.f32 %f7, %f7, 0f477FE000; max.f32 %f7, %f7, 0fC77FE000;");
        p.line("cvt.rn.f16.f32 %h0, %f6; mov.b32 %r9, {%h0, %h0};");
        p.line("mul.wide.u32 %rd0, %r6, 2;");
        p.line("add.u64 %rd0, %rd_khm, %rd0;");
        p.line("st.global.u16 [%rd0], %r9;");
        p.line("cvt.rn.f16.f32 %h0, %f7; mov.b32 %r9, {%h0, %h0};");
        p.line("mul.wide.u32 %rd1, %half_d, 2;");
        p.line("add.u64 %rd0, %rd0, %rd1;");
        p.line("st.global.u16 [%rd0], %r9;");
        p.lbl(&st_done);
    }

    // Copy V -> v_hm_ptr when !is_q
    p.line(&format!("@%p_is_q bra {};", exit_lbl));
    p.line("and.b32 %r0, %hd, 3;");
    p.line("setp.eq.u32 %p0, %r0, 0;"); // hd % 4 == 0
    p.line("shr.u32 %r1, %hd, 2;"); // hd4
    let v_f32 = p.next_lbl("qk_vf32");
    let v_scl_f16 = p.next_lbl("qk_vsf16");
    let v_scl_f32 = p.next_lbl("qk_vsf32");
    p.line(&format!("@!%p_kv_f16 bra {};", v_f32));
    p.line(&format!("@!%p0 bra {};", v_scl_f16));
    p.line("mov.u32 %r2, %lane;");
    let v16_vl = p.next_lbl("qk_v16_vl");
    p.lbl(&v16_vl);
    p.line("setp.ge.u32 %p1, %r2, %r1;");
    p.line(&format!("@%p1 bra {};", exit_lbl));
    p.line("mul.wide.u32 %rd0, %r2, 16;");
    p.line("add.u64 %rd0, %rd_vtm, %rd0;");
    p.line("ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];");
    for idx in 0..4 {
        p.line(&format!("min.f32 %f{}, %f{}, 0f477FE000; max.f32 %f{}, %f{}, 0fC77FE000; cvt.rn.f16.f32 %h{}, %f{};", idx, idx, idx, idx, idx, idx));
    }
    p.line("mov.b32 %r3, {%h0, %h1}; mov.b32 %r4, {%h2, %h3};");
    p.line("mul.wide.u32 %rd1, %r2, 8;");
    p.line("add.u64 %rd1, %rd_vhm, %rd1;");
    p.line("st.global.v2.u32 [%rd1], {%r3, %r4};");
    p.line("add.u32 %r2, %r2, 32;");
    p.line(&format!("bra {};", v16_vl));

    p.lbl(&v_scl_f16);
    p.line("mov.u32 %r2, %lane;");
    let v16_sl = p.next_lbl("qk_v16_sl");
    p.lbl(&v16_sl);
    p.line("setp.ge.u32 %p1, %r2, %hd;");
    p.line(&format!("@%p1 bra {};", exit_lbl));
    p.line("mul.wide.u32 %rd0, %r2, 4; add.u64 %rd0, %rd_vtm, %rd0;");
    p.line("ld.global.nc.f32 %f0, [%rd0];");
    p.line("min.f32 %f0, %f0, 0f477FE000; max.f32 %f0, %f0, 0fC77FE000; cvt.rn.f16.f32 %h0, %f0; mov.b32 %r3, {%h0, %h0};");
    p.line("mul.wide.u32 %rd1, %r2, 2; add.u64 %rd1, %rd_vhm, %rd1;");
    p.line("st.global.u16 [%rd1], %r3;");
    p.line("add.u32 %r2, %r2, 32;");
    p.line(&format!("bra {};", v16_sl));

    p.lbl(&v_f32);
    p.line(&format!("@!%p0 bra {};", v_scl_f32));
    p.line("mov.u32 %r2, %lane;");
    let v32_vl = p.next_lbl("qk_v32_vl");
    p.lbl(&v32_vl);
    p.line("setp.ge.u32 %p1, %r2, %r1;");
    p.line(&format!("@%p1 bra {};", exit_lbl));
    p.line("mul.wide.u32 %rd0, %r2, 16; add.u64 %rd0, %rd_vtm, %rd0;");
    p.line("ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];");
    p.line("mul.wide.u32 %rd1, %r2, 16; add.u64 %rd1, %rd_vhm, %rd1;");
    p.line("st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3};");
    p.line("add.u32 %r2, %r2, 32;");
    p.line(&format!("bra {};", v32_vl));

    p.lbl(&v_scl_f32);
    p.line("mov.u32 %r2, %lane;");
    let v32_sl = p.next_lbl("qk_v32_sl");
    p.lbl(&v32_sl);
    p.line("setp.ge.u32 %p1, %r2, %hd;");
    p.line(&format!("@%p1 bra {};", exit_lbl));
    p.line("mul.wide.u32 %rd0, %r2, 4; add.u64 %rd0, %rd_vtm, %rd0;");
    p.line("ld.global.nc.f32 %f0, [%rd0];");
    p.line("mul.wide.u32 %rd1, %r2, 4; add.u64 %rd1, %rd_vhm, %rd1;");
    p.line("st.global.f32 [%rd1], %f0;");
    p.line("add.u32 %r2, %r2, 32;");
    p.line(&format!("bra {};", v32_sl));

    p.lbl(&exit_lbl);
    p.line("ret;");
    p.raw("}\n");
}

/// Emits `qkv_prep_hm_pack`: vectorized 16-thread-per-head Q/K/V prep kernel (`128` thr/CTA = `8` heads/CTA)
/// supporting optional `split_k` reduction + bias, per-head RMSNorm, NeoX/GPT-J RoPE, `f16` `Q` (`flags & 64`)
/// and `f16` head-major `K_hm` / `V_hm` (`flags & 4`), with `v4.f32` / `v2.u32` fast paths for `hd == 128` & `64`.
pub(super) fn emit_qkv_prep_hm_pack(p: &mut PtxBuf) {
    p.raw(".visible .entry qkv_prep_hm_pack(");
    p.raw("    .param .u64 p_q_in_ptr,");
    p.raw("    .param .u64 p_k_in_ptr,");
    p.raw("    .param .u64 p_v_in_ptr,");
    p.raw("    .param .u64 p_bq_ptr,");
    p.raw("    .param .u64 p_bk_ptr,");
    p.raw("    .param .u64 p_bv_ptr,");
    p.raw("    .param .u64 p_q_out_ptr,");
    p.raw("    .param .u64 p_k_hm_ptr,");
    p.raw("    .param .u64 p_v_hm_ptr,");
    p.raw("    .param .u64 p_q_norm_ptr,");
    p.raw("    .param .u64 p_k_norm_ptr,");
    p.raw("    .param .u64 p_cos_ptr,");
    p.raw("    .param .u64 p_sin_ptr,");
    p.raw("    .param .u64 p_q_pos_ptr,");
    p.raw("    .param .u64 p_tok_to_unique_ptr,");
    p.raw("    .param .u32 p_M,");
    p.raw("    .param .u32 p_Hq,");
    p.raw("    .param .u32 p_Hkv,");
    p.raw("    .param .u32 p_head_dim,");
    p.raw("    .param .u32 p_kv_stride,");
    p.raw("    .param .u32 p_kv_write_offset,");
    p.raw("    .param .u32 p_pos_offset,");
    p.raw("    .param .u32 p_split_k,");
    p.raw("    .param .u32 p_M_in,");
    p.raw("    .param .f32 p_eps,");
    p.raw("    .param .u32 p_flags");
    p.raw(")");
    p.raw("{");
    p.line(".reg .pred %p<16>;");
    p.line(".reg .pred %p_kv_only, %p_q_only, %p_comb_l1, %p_comb_q, %p_is_q, %p_is_k, %p_is_v, %p_neox, %p_kv_f16, %p_q_f16, %p_dst_f16, %p_norm, %p_bias, %p_sk1, %p_use_utok, %p_use_qpos;");
    p.line(".reg .u32 %lane16, %bx, %tok, %tok_end, %r_postok, %M, %M_in, %Hq, %Hkv, %hd, %half_d, %kvs, %kvwo, %pos_off, %sk, %flags;");
    p.line(".reg .u32 %h_idx, %lh, %n_h_in, %pos, %p_src, %tot_h, %s, %hw_mask, %r<24>;");
    p.line(".reg .b16 %h<8>;");
    p.line(".reg .f32 %eps, %sum_sq, %inv_rms, %x<4>, %y<4>, %c<4>, %sv<4>, %r0_a<8>, %r1_a<8>, %f<8>;");
    p.line(".reg .u64 %rd_in, %rd_dst, %rd_norm, %rd_cos, %rd_sin, %rd_p, %rd<12>;");

    let exit_lbl = p.next_lbl("qp_exit");
    let heads_per_cta = CUDA_QKV_PREP_THREADS / 16;
    p.line("mov.u32 %r0, %tid.x;");
    p.line("and.b32 %r1, %r0, 16; mov.u32 %hw_mask, 65535; shl.b32 %hw_mask, %hw_mask, %r1;");
    p.line("and.b32 %lane16, %r0, 15;");
    p.line("shr.u32 %r0, %r0, 4;");
    p.line("mov.u32 %bx, %ctaid.x;");
    p.line(&format!("mad.lo.u32 %bx, %bx, {}, %r0;", heads_per_cta));
    p.line("mov.u32 %tok, %ctaid.y;");
    p.line("ld.param.u32 %M, [p_M];");
    p.line("ld.param.u32 %Hq, [p_Hq];");
    p.line("ld.param.u32 %Hkv, [p_Hkv];");
    p.line("ld.param.u32 %hd, [p_head_dim];");
    p.line("ld.param.u32 %kvs, [p_kv_stride];");
    p.line("ld.param.u32 %kvwo, [p_kv_write_offset];");
    p.line("ld.param.u32 %pos_off, [p_pos_offset];");
    p.line("ld.param.u32 %sk, [p_split_k];");
    p.line("ld.param.u32 %M_in, [p_M_in];");
    p.line("ld.param.f32 %eps, [p_eps];");
    p.line("ld.param.u32 %flags, [p_flags];");

    p.line("and.b32 %r1, %flags, 1; setp.ne.u32 %p_neox, %r1, 0;");
    p.line("and.b32 %r1, %flags, 4; setp.ne.u32 %p_kv_f16, %r1, 0;");
    p.line("and.b32 %r1, %flags, 8; setp.ne.u32 %p_kv_only, %r1, 0;");
    p.line("and.b32 %r1, %flags, 16; setp.ne.u32 %p_q_only, %r1, 0;");
    p.line("and.b32 %r1, %flags, 32; setp.ne.u32 %p_comb_l1, %r1, 0;");
    p.line("and.b32 %r1, %flags, 64; setp.ne.u32 %p_q_f16, %r1, 0;");
    p.line("setp.le.u32 %p_sk1, %sk, 1;");

    // Unified L-1 Single(p_target) mode (flags & 32): ctaid.y < M => KV heads, ctaid.y >= M => Q heads (tok=0, M_in=1)
    p.line("setp.ge.u32 %p0, %tok, %M; and.pred %p_comb_q, %p_comb_l1, %p0;");
    p.line("add.u32 %tok_end, %tok, 1;");
    let no_cq_lbl = p.next_lbl("qp_nocq");
    let no_tpc_lbl = p.next_lbl("qp_notpc");
    p.line(&format!("@%p_comb_l1 bra {};", no_tpc_lbl));
    p.line("mov.u32 %r2, %nctaid.y;");
    p.line("setp.eq.u32 %p0, %r2, %M;");
    p.line(&format!("@%p0 bra {};", no_tpc_lbl));
    p.line("add.u32 %r1, %M, %r2; sub.u32 %r1, %r1, 1; div.u32 %r1, %r1, %r2;");
    p.line("mul.lo.u32 %tok, %tok, %r1;");
    p.line("add.u32 %tok_end, %tok, %r1;");
    p.line("min.u32 %tok_end, %tok_end, %M;");
    p.lbl(&no_tpc_lbl);
    p.line("mov.u32 %r_postok, %tok;");
    p.line(&format!("@!%p_comb_q bra {};", no_cq_lbl));
    p.line("mov.u32 %r3, %ctaid.y; sub.u32 %r3, %r3, %M; mov.u32 %r4, %nctaid.x; mov.u32 %r5, %ctaid.x; mad.lo.u32 %r3, %r3, %r4, %r5;");
    p.line(&format!("mad.lo.u32 %bx, %r3, {}, %r0;", heads_per_cta));
    p.line("mov.u32 %tok, 0; mov.u32 %tok_end, 1; mov.u32 %M_in, 1;");
    p.line("shr.u32 %sk, %flags, 7; and.b32 %sk, %sk, 15; setp.le.u32 %p_sk1, %sk, 1;");
    p.line("shr.u32 %r_postok, %flags, 11;");
    p.lbl(&no_cq_lbl);
    p.line("not.pred %p2, %p_comb_q; and.pred %p2, %p_comb_l1, %p2; or.pred %p_kv_only, %p_kv_only, %p2;");
    p.line("or.pred %p_q_only, %p_q_only, %p_comb_q;");

    p.line("add.u32 %r1, %Hq, %bx;");
    p.line("selp.u32 %h_idx, %r1, %bx, %p_kv_only;");
    p.line("add.u32 %r2, %Hq, %Hkv;");
    p.line("add.u32 %tot_h, %r2, %Hkv;");

    p.line("setp.ge.u32 %p0, %tok, %M;");
    p.line("setp.ge.u32 %p1, %h_idx, %tot_h;");
    p.line("or.pred %p0, %p0, %p1;");
    p.line("setp.lt.u32 %p_is_q, %h_idx, %Hq;");
    p.line("setp.ge.u32 %p_is_v, %h_idx, %r2;");
    p.line("not.pred %p2, %p_is_q; not.pred %p3, %p_is_v; and.pred %p_is_k, %p2, %p3;");
    p.line("and.pred %p1, %p_q_only, %p2;");
    p.line("or.pred %p0, %p0, %p1;");
    p.line(&format!("@%p0 bra {};", exit_lbl));

    // Resolve loop-invariant lh, n_h_in, rd_in_base (%rd10), rd_bias, rd_norm, rd_dst_base (%rd11), rd_slice
    p.line("sub.u32 %r3, %h_idx, %Hq;");
    p.line("sub.u32 %r4, %h_idx, %r2;");
    p.line("selp.u32 %lh, %h_idx, %r3, %p_is_q;");
    p.line("selp.u32 %lh, %r4, %lh, %p_is_v;");
    p.line("selp.u32 %n_h_in, %Hq, %Hkv, %p_is_q;");

    p.line("ld.param.u64 %rd0, [p_q_in_ptr]; ld.param.u64 %rd1, [p_k_in_ptr]; ld.param.u64 %rd2, [p_v_in_ptr];");
    p.line("selp.u64 %rd10, %rd0, %rd1, %p_is_q; selp.u64 %rd10, %rd2, %rd10, %p_is_v;");
    p.line("ld.param.u64 %rd0, [p_bq_ptr]; ld.param.u64 %rd1, [p_bk_ptr]; ld.param.u64 %rd2, [p_bv_ptr];");
    p.line("selp.u64 %rd0, %rd0, %rd1, %p_is_q; selp.u64 %rd0, %rd2, %rd0, %p_is_v;");
    p.line("setp.ne.u64 %p_bias, %rd0, 0;");
    p.line("ld.param.u64 %rd0, [p_q_norm_ptr]; ld.param.u64 %rd1, [p_k_norm_ptr];");
    p.line("selp.u64 %rd_norm, %rd0, %rd1, %p_is_q; selp.u64 %rd_norm, 0, %rd_norm, %p_is_v;");
    p.line("setp.ne.u64 %p_norm, %rd_norm, 0;");
    p.line("and.pred %p0, %p_is_q, %p_q_f16; not.pred %p1, %p_is_q; and.pred %p1, %p1, %p_kv_f16; or.pred %p_dst_f16, %p0, %p1;");

    p.line("ld.param.u64 %rd0, [p_tok_to_unique_ptr];");
    p.line("setp.ne.u64 %p0, %rd0, 0; not.pred %p1, %p_comb_q; and.pred %p_use_utok, %p0, %p1;");
    p.line("ld.param.u64 %rd0, [p_q_pos_ptr]; setp.ne.u64 %p_use_qpos, %rd0, 0;");
    p.line("ld.param.u64 %rd0, [p_q_out_ptr]; ld.param.u64 %rd1, [p_k_hm_ptr]; ld.param.u64 %rd2, [p_v_hm_ptr];");
    p.line("selp.u64 %rd11, %rd0, %rd1, %p_is_q; selp.u64 %rd11, %rd2, %rd11, %p_is_v;");

    p.line("shr.u32 %half_d, %hd, 1;");

    let emit_tok_ptrs = |p: &mut PtxBuf| {
        p.line("mov.u32 %p_src, %tok;");
        let no_ut = p.next_lbl("qp_nout");
        p.line(&format!("@!%p_use_utok bra {};", no_ut));
        p.line("ld.param.u64 %rd1, [p_tok_to_unique_ptr]; mul.wide.u32 %rd0, %tok, 4; add.u64 %rd0, %rd1, %rd0; ld.global.nc.u32 %p_src, [%rd0];");
        p.lbl(&no_ut);
        p.line("mad.lo.u32 %r10, %p_src, %n_h_in, %lh;");
        p.line("mul.wide.u32 %rd0, %r10, %hd; shl.b64 %rd0, %rd0, 2; add.u64 %rd_in, %rd10, %rd0;");
        p.line("mad.lo.u32 %r10, %tok, %Hq, %lh;");
        p.line("add.u32 %r11, %kvwo, %tok; mad.lo.u32 %r11, %lh, %kvs, %r11;");
        p.line("selp.u32 %r10, %r10, %r11, %p_is_q;");
        p.line("mul.wide.u32 %rd0, %r10, %hd;");
        p.line("shl.b64 %rd1, %rd0, 1; shl.b64 %rd2, %rd0, 2; selp.u64 %rd0, %rd1, %rd2, %p_dst_f16;");
        p.line("add.u64 %rd_dst, %rd11, %rd0;");
    };

    // Check vectorized fast path eligibility: neox && p_q_f16 && p_kv_f16 && (hd == 128 || hd == 64)
    p.line("and.pred %p0, %p_neox, %p_q_f16; and.pred %p0, %p0, %p_kv_f16;");
    p.line("setp.eq.u32 %p1, %hd, 128; and.pred %p1, %p0, %p1;");
    p.line("setp.eq.u32 %p2, %hd, 64; and.pred %p2, %p0, %p2;");

    let fast_64 = p.next_lbl("qp_f64");
    let gen_path = p.next_lbl("qp_gen");
    p.line(&format!("@!%p1 bra {};", fast_64));

    // FAST PATH 1: hd == 128, neox, f16 Q/K/V (16 thr/head, v4.f32 in, v2.u32 out)
    p.line("shl.b32 %r0, %lane16, 4;"); // c0_f32_off = lane16 * 16B (4 floats)
    p.line("shl.b32 %r1, %lane16, 3;"); // lane16 * 8B (4 f16)

    let f128_tok_loop = p.next_lbl("qp128_tloop");
    let f128_tok_next = p.next_lbl("qp128_tnext");
    p.lbl(&f128_tok_loop);
    emit_tok_ptrs(p);
    p.line("cvt.u64.u32 %rd_p, %r0; add.u64 %rd_p, %rd_in, %rd_p;");
    p.line("mov.f32 %x0, 0f00000000; mov.f32 %x1, 0f00000000; mov.f32 %x2, 0f00000000; mov.f32 %x3, 0f00000000;");
    p.line("mov.f32 %y0, 0f00000000; mov.f32 %y1, 0f00000000; mov.f32 %y2, 0f00000000; mov.f32 %y3, 0f00000000;");
    let f128_sk1 = p.next_lbl("qp128_sk1");
    let f128_skl = p.next_lbl("qp128_skl");
    let f128_skd = p.next_lbl("qp128_skd");
    p.line(&format!("@%p_sk1 bra {};", f128_sk1));
    p.line("mov.u32 %s, 0;");
    p.line("mul.wide.u32 %rd0, %M_in, %n_h_in; mul.wide.u32 %rd1, %hd, 4; mul.lo.u64 %rd3, %rd0, %rd1;");
    p.lbl(&f128_skl);
    p.line(&format!("setp.ge.u32 %p0, %s, %sk; @%p0 bra {};", f128_skd));
    p.line("ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd_p];");
    p.line("ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd_p+256];");
    p.line("add.f32 %x0, %x0, %f0; add.f32 %x1, %x1, %f1; add.f32 %x2, %x2, %f2; add.f32 %x3, %x3, %f3;");
    p.line("add.f32 %y0, %y0, %f4; add.f32 %y1, %y1, %f5; add.f32 %y2, %y2, %f6; add.f32 %y3, %y3, %f7;");
    p.line("add.u64 %rd_p, %rd_p, %rd3; add.u32 %s, %s, 1;");
    p.line(&format!("bra {};", f128_skl));
    p.lbl(&f128_sk1);
    p.line("ld.global.nc.v4.f32 {%x0, %x1, %x2, %x3}, [%rd_p];");
    p.line("ld.global.nc.v4.f32 {%y0, %y1, %y2, %y3}, [%rd_p+256];");
    p.lbl(&f128_skd);
    let f128_nb = p.next_lbl("qp128_nb");
    p.line(&format!("@!%p_bias bra {};", f128_nb));
    p.line("ld.param.u64 %rd0, [p_bq_ptr]; ld.param.u64 %rd1, [p_bk_ptr]; ld.param.u64 %rd2, [p_bv_ptr];");
    p.line("selp.u64 %rd0, %rd0, %rd1, %p_is_q; selp.u64 %rd0, %rd2, %rd0, %p_is_v;");
    p.line("mul.wide.u32 %rd1, %lh, %hd; shl.b64 %rd1, %rd1, 2; add.u64 %rd0, %rd0, %rd1;");
    p.line("cvt.u64.u32 %rd1, %r0; add.u64 %rd0, %rd0, %rd1;");
    p.line("ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];");
    p.line("ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd0+256];");
    for j in 0..4usize {
        p.line(&format!("add.f32 %x{0}, %x{0}, %f{0}; add.f32 %y{0}, %y{0}, %f{1};", j, j + 4));
    }
    p.lbl(&f128_nb);

    // If V: direct clamp -> f16 v2.u32 store
    let f128_qk = p.next_lbl("qp128_qk");
    p.line(&format!("@!%p_is_v bra {};", f128_qk));
    p.line("cvt.u64.u32 %rd0, %r1; add.u64 %rd0, %rd_dst, %rd0;");
    for (arr, off) in [("%x", 0u32), ("%y", 128u32)] {
        for j in 0..4usize {
            p.line(&format!(
                "min.f32 %f{}, {}{}, 0f477FE000; max.f32 %f{}, %f{}, 0fC77FE000; cvt.rn.f16.f32 %h{}, %f{};",
                j, arr, j, j, j, j, j
            ));
        }
        p.line("mov.b32 %r2, {%h0, %h1}; mov.b32 %r3, {%h2, %h3};");
        p.line(&format!("st.global.v2.u32 [%rd0+{}], {{%r2, %r3}};", off));
    }
    p.line(&format!("bra {};", f128_tok_next));

    p.lbl(&f128_qk);
    // RMSNorm across 16-thread subwarp first (keeps live F32 regs low -> 100% occupancy)
    p.line("mov.f32 %sum_sq, 0f00000000;");
    for j in 0..4usize {
        p.line(&format!("fma.rn.f32 %sum_sq, %x{}, %x{}, %sum_sq;", j, j));
        p.line(&format!("fma.rn.f32 %sum_sq, %y{}, %y{}, %sum_sq;", j, j));
    }
    p.line("mov.f32 %inv_rms, 0f3F800000;");
    let f128_skn = p.next_lbl("qp128_skn");
    p.line(&format!("@!%p_norm bra {};", f128_skn));
    for sh in [8u32, 4, 2, 1] {
        p.line(&format!("shfl.sync.bfly.b32 %f0, %sum_sq, {}, 31, %hw_mask; add.f32 %sum_sq, %sum_sq, %f0;", sh));
    }
    p.line("cvt.u64.u32 %rd0, %r0; add.u64 %rd0, %rd_norm, %rd0;");
    p.line("ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd0];");
    p.line("mul.f32 %f0, %sum_sq, 0f3C000000; add.f32 %f0, %f0, %eps; sqrt.rn.f32 %f0, %f0; div.rn.f32 %inv_rms, 0f3F800000, %f0;");
    p.line("ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0+256];");
    for j in 0..4usize {
        p.line(&format!("mul.f32 %x{0}, %x{0}, %inv_rms; mul.f32 %x{0}, %x{0}, %f{1};", j, j + 4));
    }
    for j in 0..4usize {
        p.line(&format!("mul.f32 %y{0}, %y{0}, %inv_rms; mul.f32 %y{0}, %y{0}, %f{0};", j));
    }
    p.lbl(&f128_skn);

    p.line("ld.param.u64 %rd_cos, [p_cos_ptr]; ld.param.u64 %rd_sin, [p_sin_ptr];");
    p.line("selp.u32 %r12, %r_postok, %tok, %p_comb_q;");
    p.line("add.u32 %pos, %pos_off, %r12;");
    let f128_nqp = p.next_lbl("qp128_nqp");
    p.line(&format!("@!%p_use_qpos bra {};", f128_nqp));
    p.line("ld.param.u64 %rd1, [p_q_pos_ptr]; mul.wide.u32 %rd0, %r12, 4; add.u64 %rd0, %rd1, %rd0; ld.global.nc.u32 %r13, [%rd0]; add.u32 %pos, %pos_off, %r13;");
    p.lbl(&f128_nqp);
    p.line("mul.wide.u32 %rd0, %pos, 256; cvt.u64.u32 %rd1, %r0; add.u64 %rd0, %rd0, %rd1;");
    p.line("add.u64 %rd_cos, %rd_cos, %rd0; add.u64 %rd_sin, %rd_sin, %rd0;");
    p.line("ld.global.nc.v4.f32 {%c0, %c1, %c2, %c3}, [%rd_cos];");
    p.line("ld.global.nc.v4.f32 {%sv0, %sv1, %sv2, %sv3}, [%rd_sin];");

    for j in 0..4usize {
        p.line(&format!("mul.f32 %f0, %x{}, %c{}; neg.f32 %f1, %y{}; fma.rn.f32 %f2, %f1, %sv{}, %f0;", j, j, j, j));
        p.line(&format!("mul.f32 %f0, %x{}, %sv{}; fma.rn.f32 %f3, %y{}, %c{}, %f0;", j, j, j, j));
        p.line(&format!("mov.f32 %x{}, %f2; mov.f32 %y{}, %f3;", j, j));
    }
    p.line("cvt.u64.u32 %rd0, %r1; add.u64 %rd0, %rd_dst, %rd0;");
    for (arr, off) in [("%x", 0u32), ("%y", 128u32)] {
        for j in 0..4usize {
            p.line(&format!(
                "min.f32 %f{}, {}{}, 0f477FE000; max.f32 %f{}, %f{}, 0fC77FE000; cvt.rn.f16.f32 %h{}, %f{};",
                j, arr, j, j, j, j, j
            ));
        }
        p.line("mov.b32 %r2, {%h0, %h1}; mov.b32 %r3, {%h2, %h3};");
        p.line(&format!("st.global.v2.u32 [%rd0+{}], {{%r2, %r3}};", off));
    }
    p.lbl(&f128_tok_next);
    p.line("add.u32 %tok, %tok, 1; setp.lt.u32 %p0, %tok, %tok_end;");
    p.line(&format!("@%p0 bra {};", f128_tok_loop));
    p.line(&format!("bra {};", exit_lbl));

    // FAST PATH 2: hd == 64, neox, f16 Q/K/V (16 thr/head, v2.f32 in, u32 out)
    p.lbl(&fast_64);
    p.line(&format!("@!%p2 bra {};", gen_path));
    p.line("shl.b32 %r0, %lane16, 3;"); // c0_f32_off = lane16 * 8B (2 floats)
    p.line("shl.b32 %r1, %lane16, 2;"); // lane16 * 4B (2 f16)
    let f64_tok_loop = p.next_lbl("qp64_tloop");
    let f64_tok_next = p.next_lbl("qp64_tnext");
    p.lbl(&f64_tok_loop);
    emit_tok_ptrs(p);
    p.line("cvt.u64.u32 %rd_p, %r0; add.u64 %rd_p, %rd_in, %rd_p;");
    p.line("mov.f32 %x0, 0f00000000; mov.f32 %x1, 0f00000000; mov.f32 %y0, 0f00000000; mov.f32 %y1, 0f00000000;");
    let f64_sk1 = p.next_lbl("qp64_sk1");
    let f64_skl = p.next_lbl("qp64_skl");
    let f64_skd = p.next_lbl("qp64_skd");
    p.line(&format!("@%p_sk1 bra {};", f64_sk1));
    p.line("mov.u32 %s, 0;");
    p.line("mul.wide.u32 %rd0, %M_in, %n_h_in; mul.wide.u32 %rd1, %hd, 4; mul.lo.u64 %rd3, %rd0, %rd1;");
    p.lbl(&f64_skl);
    p.line(&format!("setp.ge.u32 %p0, %s, %sk; @%p0 bra {};", f64_skd));
    p.line("ld.global.nc.v2.f32 {%f0, %f1}, [%rd_p]; ld.global.nc.v2.f32 {%f2, %f3}, [%rd_p+128];");
    p.line("add.f32 %x0, %x0, %f0; add.f32 %x1, %x1, %f1; add.f32 %y0, %y0, %f2; add.f32 %y1, %y1, %f3;");
    p.line("add.u64 %rd_p, %rd_p, %rd3; add.u32 %s, %s, 1;");
    p.line(&format!("bra {};", f64_skl));
    p.lbl(&f64_sk1);
    p.line("ld.global.nc.v2.f32 {%x0, %x1}, [%rd_p]; ld.global.nc.v2.f32 {%y0, %y1}, [%rd_p+128];");
    p.lbl(&f64_skd);
    let f64_nb = p.next_lbl("qp64_nb");
    p.line(&format!("@!%p_bias bra {};", f64_nb));
    p.line("ld.param.u64 %rd0, [p_bq_ptr]; ld.param.u64 %rd1, [p_bk_ptr]; ld.param.u64 %rd2, [p_bv_ptr];");
    p.line("selp.u64 %rd0, %rd0, %rd1, %p_is_q; selp.u64 %rd0, %rd2, %rd0, %p_is_v;");
    p.line("mul.wide.u32 %rd1, %lh, %hd; shl.b64 %rd1, %rd1, 2; add.u64 %rd0, %rd0, %rd1;");
    p.line("cvt.u64.u32 %rd1, %r0; add.u64 %rd0, %rd0, %rd1;");
    p.line("ld.global.nc.v2.f32 {%f0, %f1}, [%rd0]; ld.global.nc.v2.f32 {%f2, %f3}, [%rd0+128];");
    p.line("add.f32 %x0, %x0, %f0; add.f32 %x1, %x1, %f1; add.f32 %y0, %y0, %f2; add.f32 %y1, %y1, %f3;");
    p.lbl(&f64_nb);

    let f64_qk = p.next_lbl("qp64_qk");
    p.line(&format!("@!%p_is_v bra {};", f64_qk));
    p.line("cvt.u64.u32 %rd0, %r1; add.u64 %rd0, %rd_dst, %rd0;");
    for (arr, off) in [("%x", 0u32), ("%y", 64u32)] {
        for j in 0..2usize {
            p.line(&format!(
                "min.f32 %f{}, {}{}, 0f477FE000; max.f32 %f{}, %f{}, 0fC77FE000; cvt.rn.f16.f32 %h{}, %f{};",
                j, arr, j, j, j, j, j
            ));
        }
        p.line("mov.b32 %r2, {%h0, %h1};");
        p.line(&format!("st.global.u32 [%rd0+{}], %r2;", off));
    }
    p.line(&format!("bra {};", f64_tok_next));

    p.lbl(&f64_qk);
    p.line("ld.param.u64 %rd_cos, [p_cos_ptr]; ld.param.u64 %rd_sin, [p_sin_ptr];");
    p.line("selp.u32 %r12, %r_postok, %tok, %p_comb_q;");
    p.line("add.u32 %pos, %pos_off, %r12;");
    let f64_nqp = p.next_lbl("qp64_nqp");
    p.line(&format!("@!%p_use_qpos bra {};", f64_nqp));
    p.line("ld.param.u64 %rd1, [p_q_pos_ptr]; mul.wide.u32 %rd0, %r12, 4; add.u64 %rd0, %rd1, %rd0; ld.global.nc.u32 %r13, [%rd0]; add.u32 %pos, %pos_off, %r13;");
    p.lbl(&f64_nqp);
    p.line("mul.wide.u32 %rd0, %pos, 128; cvt.u64.u32 %rd1, %r0; add.u64 %rd0, %rd0, %rd1;");
    p.line("add.u64 %rd_cos, %rd_cos, %rd0; add.u64 %rd_sin, %rd_sin, %rd0;");
    p.line("ld.global.nc.v2.f32 {%c0, %c1}, [%rd_cos]; ld.global.nc.v2.f32 {%sv0, %sv1}, [%rd_sin];");

    p.line("mov.f32 %sum_sq, 0f00000000;");
    for j in 0..2usize {
        p.line(&format!("fma.rn.f32 %sum_sq, %x{}, %x{}, %sum_sq; fma.rn.f32 %sum_sq, %y{}, %y{}, %sum_sq;", j, j, j, j));
    }
    p.line("mov.f32 %inv_rms, 0f3F800000;");
    let f64_skn = p.next_lbl("qp64_skn");
    p.line(&format!("@!%p_norm bra {};", f64_skn));
    for sh in [8u32, 4, 2, 1] {
        p.line(&format!("shfl.sync.bfly.b32 %f0, %sum_sq, {}, 31, %hw_mask; add.f32 %sum_sq, %sum_sq, %f0;", sh));
    }
    p.line("mul.f32 %f0, %sum_sq, 0f3C800000; add.f32 %f0, %f0, %eps; sqrt.rn.f32 %f0, %f0; div.rn.f32 %inv_rms, 0f3F800000, %f0;");
    p.line("cvt.u64.u32 %rd0, %r0; add.u64 %rd0, %rd_norm, %rd0;");
    p.line("ld.global.nc.v2.f32 {%f0, %f1}, [%rd0]; ld.global.nc.v2.f32 {%f2, %f3}, [%rd0+128];");
    for j in 0..2usize {
        p.line(&format!("mul.f32 %x{}, %x{}, %inv_rms; mul.f32 %x{}, %x{}, %f{};", j, j, j, j, j));
        p.line(&format!("mul.f32 %y{}, %y{}, %inv_rms; mul.f32 %y{}, %y{}, %f{};", j, j, j, j, j + 2));
    }
    p.lbl(&f64_skn);

    for j in 0..2usize {
        p.line(&format!("mul.f32 %f0, %x{}, %c{}; neg.f32 %f1, %y{}; fma.rn.f32 %f2, %f1, %sv{}, %f0;", j, j, j, j));
        p.line(&format!("mul.f32 %f0, %x{}, %sv{}; fma.rn.f32 %f3, %y{}, %c{}, %f0;", j, j, j, j));
        p.line(&format!("mov.f32 %x{}, %f2; mov.f32 %y{}, %f3;", j, j));
    }
    p.line("cvt.u64.u32 %rd0, %r1; add.u64 %rd0, %rd_dst, %rd0;");
    for (arr, off) in [("%x", 0u32), ("%y", 64u32)] {
        for j in 0..2usize {
            p.line(&format!(
                "min.f32 %f{}, {}{}, 0f477FE000; max.f32 %f{}, %f{}, 0fC77FE000; cvt.rn.f16.f32 %h{}, %f{};",
                j, arr, j, j, j, j, j
            ));
        }
        p.line("mov.b32 %r2, {%h0, %h1};");
        p.line(&format!("st.global.u32 [%rd0+{}], %r2;", off));
    }
    p.lbl(&f64_tok_next);
    p.line("add.u32 %tok, %tok, 1; setp.lt.u32 %p0, %tok, %tok_end;");
    p.line(&format!("@%p0 bra {};", f64_tok_loop));
    p.line(&format!("bra {};", exit_lbl));

    // GENERAL PATH: any hd <= 256, GPT-J or NeoX, F16 or F32
    p.lbl(&gen_path);
    p.line("mul.wide.u32 %rd1, %M_in, %n_h_in; mul.wide.u32 %rd2, %hd, 4; mul.lo.u64 %rd4, %rd1, %rd2;");
    let gen_tok_loop = p.next_lbl("qpgen_tloop");
    let gen_tok_next = p.next_lbl("qpgen_tnext");
    p.lbl(&gen_tok_loop);
    emit_tok_ptrs(p);
    let gen_qk = p.next_lbl("qpgen_qk");
    p.line(&format!("@!%p_is_v bra {};", gen_qk));
    p.line("mov.u32 %r2, %lane16;");
    let gv_l = p.next_lbl("qpgen_vl");
    p.lbl(&gv_l);
    p.line(&format!("setp.ge.u32 %p0, %r2, %hd; @%p0 bra {};", gen_tok_next));
    p.line("mul.wide.u32 %rd0, %r2, 4; add.u64 %rd_p, %rd_in, %rd0;");
    p.line("mov.f32 %f0, 0f00000000; mov.u32 %s, 0;");
    let gv_sl = p.next_lbl("qpgen_vsl");
    let gv_sd = p.next_lbl("qpgen_vsd");
    p.lbl(&gv_sl);
    p.line(&format!("setp.ge.u32 %p0, %s, %sk; @%p0 bra {};", gv_sd));
    p.line("ld.global.nc.f32 %f1, [%rd_p]; add.f32 %f0, %f0, %f1; add.u64 %rd_p, %rd_p, %rd4; add.u32 %s, %s, 1;");
    p.line(&format!("bra {};", gv_sl));
    p.lbl(&gv_sd);
    let gv_nb = p.next_lbl("qpgen_vnb");
    p.line(&format!("@!%p_bias bra {};", gv_nb));
    p.line("ld.param.u64 %rd1, [p_bv_ptr]; mul.wide.u32 %rd2, %lh, %hd; shl.b64 %rd2, %rd2, 2; add.u64 %rd1, %rd1, %rd2;");
    p.line("add.u64 %rd1, %rd1, %rd0; ld.global.nc.f32 %f1, [%rd1]; add.f32 %f0, %f0, %f1;");
    p.lbl(&gv_nb);
    let gv_sf32 = p.next_lbl("qpgen_vf32");
    let gv_snx = p.next_lbl("qpgen_vnx");
    p.line(&format!("@!%p_dst_f16 bra {};", gv_sf32));
    p.line("min.f32 %f0, %f0, 0f477FE000; max.f32 %f0, %f0, 0fC77FE000; cvt.rn.f16.f32 %h0, %f0; mov.b32 %r3, {%h0, %h0};");
    p.line("mul.wide.u32 %rd1, %r2, 2; add.u64 %rd1, %rd_dst, %rd1; st.global.u16 [%rd1], %r3;");
    p.line(&format!("bra {};", gv_snx));
    p.lbl(&gv_sf32);
    p.line("add.u64 %rd1, %rd_dst, %rd0; st.global.f32 [%rd1], %f0;");
    p.lbl(&gv_snx);
    p.line("add.u32 %r2, %r2, 16;");
    p.line(&format!("bra {};", gv_l));

    p.lbl(&gen_qk);
    p.line("mov.f32 %sum_sq, 0f00000000;");
    for iter in 0..8usize {
        p.line(&format!("add.u32 %r6, %lane16, {};", iter * 16));
        let skip_ld = p.next_lbl(&format!("qpgen_sld_{}", iter));
        p.line(&format!("setp.ge.u32 %p0, %r6, %half_d; @%p0 bra {};", skip_ld));
        p.line(&format!("mov.f32 %r0_a{}, 0f00000000; mov.f32 %r1_a{}, 0f00000000;", iter, iter));
        p.line("mul.wide.u32 %rd0, %r6, 4; shl.b64 %rd1, %rd0, 1; selp.u64 %rd0, %rd0, %rd1, %p_neox;");
        p.line("add.u64 %rd_p, %rd_in, %rd0;");
        p.line("mul.wide.u32 %rd1, %half_d, 4; mov.u64 %rd2, 4; selp.u64 %rd1, %rd1, %rd2, %p_neox;");
        p.line("mov.u32 %s, 0;");
        let sl = p.next_lbl(&format!("qpgen_sl_{}", iter));
        let sd = p.next_lbl(&format!("qpgen_sd_{}", iter));
        p.lbl(&sl);
        p.line(&format!("setp.ge.u32 %p0, %s, %sk; @%p0 bra {};", sd));
        p.line(&format!("ld.global.nc.f32 %f0, [%rd_p]; add.f32 %r0_a{}, %r0_a{}, %f0;", iter, iter));
        p.line("add.u64 %rd3, %rd_p, %rd1;");
        p.line(&format!("ld.global.nc.f32 %f1, [%rd3]; add.f32 %r1_a{}, %r1_a{}, %f1;", iter, iter));
        p.line("add.u64 %rd_p, %rd_p, %rd4; add.u32 %s, %s, 1;");
        p.line(&format!("bra {};", sl));
        p.lbl(&sd);
        let nb = p.next_lbl(&format!("qpgen_nb_{}", iter));
        p.line(&format!("@!%p_bias bra {};", nb));
        p.line("ld.param.u64 %rd2, [p_bq_ptr]; ld.param.u64 %rd3, [p_bk_ptr]; selp.u64 %rd3, %rd2, %rd3, %p_is_q;");
        p.line("mul.wide.u32 %rd2, %lh, %hd; shl.b64 %rd2, %rd2, 2; add.u64 %rd3, %rd3, %rd2; add.u64 %rd3, %rd3, %rd0;");
        p.line(&format!("ld.global.nc.f32 %f0, [%rd3]; add.f32 %r0_a{}, %r0_a{}, %f0;", iter, iter));
        p.line("add.u64 %rd3, %rd3, %rd1;");
        p.line(&format!("ld.global.nc.f32 %f1, [%rd3]; add.f32 %r1_a{}, %r1_a{}, %f1;", iter, iter));
        p.lbl(&nb);
        p.line(&format!("fma.rn.f32 %sum_sq, %r0_a{}, %r0_a{}, %sum_sq;", iter, iter));
        p.line(&format!("fma.rn.f32 %sum_sq, %r1_a{}, %r1_a{}, %sum_sq;", iter, iter));
        p.lbl(&skip_ld);
    }

    p.line("mov.f32 %inv_rms, 0f3F800000;");
    let g_skn = p.next_lbl("qpgen_skn");
    p.line(&format!("@!%p_norm bra {};", g_skn));
    for sh in [8u32, 4, 2, 1] {
        p.line(&format!("shfl.sync.bfly.b32 %f0, %sum_sq, {}, 31, %hw_mask; add.f32 %sum_sq, %sum_sq, %f0;", sh));
    }
    p.line("cvt.rn.f32.u32 %f0, %hd; div.rn.f32 %f0, %sum_sq, %f0; add.f32 %f0, %f0, %eps; sqrt.rn.f32 %f0, %f0; div.rn.f32 %inv_rms, 0f3F800000, %f0;");
    p.lbl(&g_skn);

    p.line("ld.param.u64 %rd_cos, [p_cos_ptr]; ld.param.u64 %rd_sin, [p_sin_ptr];");
    p.line("selp.u32 %r12, %r_postok, %tok, %p_comb_q;");
    p.line("add.u32 %pos, %pos_off, %r12;");
    let g_nqp = p.next_lbl("qpgen_nqp");
    p.line(&format!("@!%p_use_qpos bra {};", g_nqp));
    p.line("ld.param.u64 %rd1, [p_q_pos_ptr]; mul.wide.u32 %rd0, %r12, 4; add.u64 %rd0, %rd1, %rd0; ld.global.nc.u32 %r1, [%rd0]; add.u32 %pos, %pos_off, %r1;");
    p.lbl(&g_nqp);
    p.line("mul.wide.u32 %rd0, %pos, %half_d; shl.b64 %rd0, %rd0, 2; add.u64 %rd_cos, %rd_cos, %rd0; add.u64 %rd_sin, %rd_sin, %rd0;");

    for iter in 0..8usize {
        p.line(&format!("add.u32 %r6, %lane16, {};", iter * 16));
        p.line("setp.lt.u32 %p0, %r6, %half_d;");
        let st_done = p.next_lbl(&format!("qpgen_stdn_{}", iter));
        p.line(&format!("@!%p0 bra {};", st_done));
        p.line(&format!("mov.f32 %f0, %r0_a{}; mov.f32 %f1, %r1_a{};", iter, iter));
        let st_nn = p.next_lbl(&format!("qpgen_stnn_{}", iter));
        p.line(&format!("@!%p_norm bra {};", st_nn));
        p.line("mul.wide.u32 %rd0, %r6, 4; shl.b64 %rd1, %rd0, 1; selp.u64 %rd0, %rd0, %rd1, %p_neox;");
        p.line("add.u64 %rd2, %rd_norm, %rd0; ld.global.nc.f32 %f2, [%rd2];");
        p.line("mul.wide.u32 %rd1, %half_d, 4; mov.u64 %rd3, 4; selp.u64 %rd1, %rd1, %rd3, %p_neox;");
        p.line("add.u64 %rd2, %rd2, %rd1; ld.global.nc.f32 %f3, [%rd2];");
        p.line("mul.f32 %f0, %f0, %inv_rms; mul.f32 %f0, %f0, %f2;");
        p.line("mul.f32 %f1, %f1, %inv_rms; mul.f32 %f1, %f1, %f3;");
        p.lbl(&st_nn);

        p.line("mul.wide.u32 %rd0, %r6, 4; add.u64 %rd1, %rd_cos, %rd0; add.u64 %rd2, %rd_sin, %rd0;");
        p.line("ld.global.nc.f32 %f4, [%rd1]; ld.global.nc.f32 %f5, [%rd2];");
        p.line("mul.f32 %f6, %f0, %f4; neg.f32 %f7, %f1; fma.rn.f32 %f6, %f7, %f5, %f6;");
        p.line("mul.f32 %f7, %f0, %f5; fma.rn.f32 %f7, %f1, %f4, %f7;");

        p.line("mul.wide.u32 %rd0, %r6, 4; shl.b64 %rd1, %rd0, 1; selp.u64 %rd0, %rd0, %rd1, %p_neox;");
        p.line("mul.wide.u32 %rd1, %half_d, 4; mov.u64 %rd2, 4; selp.u64 %rd1, %rd1, %rd2, %p_neox;");
        let st_f16 = p.next_lbl(&format!("qpgen_sf16_{}", iter));
        p.line(&format!("@%p_dst_f16 bra {};", st_f16));
        p.line("add.u64 %rd0, %rd_dst, %rd0; st.global.f32 [%rd0], %f6;");
        p.line("add.u64 %rd0, %rd0, %rd1; st.global.f32 [%rd0], %f7;");
        p.line(&format!("bra {};", st_done));
        p.lbl(&st_f16);
        p.line("min.f32 %f6, %f6, 0f477FE000; max.f32 %f6, %f6, 0fC77FE000; cvt.rn.f16.f32 %h0, %f6; mov.b32 %r7, {%h0, %h0};");
        p.line("min.f32 %f7, %f7, 0f477FE000; max.f32 %f7, %f7, 0fC77FE000; cvt.rn.f16.f32 %h1, %f7; mov.b32 %r8, {%h1, %h1};");
        p.line("shr.u64 %rd0, %rd0, 1; shr.u64 %rd1, %rd1, 1;");
        p.line("add.u64 %rd0, %rd_dst, %rd0; st.global.u16 [%rd0], %r7;");
        p.line("add.u64 %rd0, %rd0, %rd1; st.global.u16 [%rd0], %r8;");
        p.lbl(&st_done);
    }
    p.lbl(&gen_tok_next);
    p.line("add.u32 %tok, %tok, 1; setp.lt.u32 %p0, %tok, %tok_end;");
    p.line(&format!("@%p0 bra {};", gen_tok_loop));

    p.lbl(&exit_lbl);
    p.line("ret;");
    p.raw("}\n");
}

/// Emits `wdown_rot128_p2_quant_i8`: 2-pass orthogonal transposed `H_128 P H_128` quantization
/// from F32 or F16 SwiGLU rows to symmetric per-row `i8` + trailing per-row `f32` scales.
///
/// Flags:
/// - bit 0 (`1`): input is F16 (else F32)
/// - bit 1 (`2`): input is raw un-rotated SwiGLU and needs Pass-1 `H_128` before transpose scatter
pub(super) fn emit_wdown_rot128_p2_quant_i8(p: &mut PtxBuf, profile_clocks: bool) {
    p.raw(".visible .entry wdown_rot128_p2_quant_i8(");
    p.raw("    .param .u64 p_in_ptr,");
    p.raw("    .param .u64 p_out_i8_ptr,");
    p.raw("    .param .u32 p_M,");
    p.raw("    .param .u32 p_K,");
    if profile_clocks {
        p.raw("    .param .u32 p_flags,");
        p.raw("    .param .u64 p_clock_prof_ptr");
    } else {
        p.raw("    .param .u32 p_flags");
    }
    p.raw(")");
    p.raw("{");
    p.line(".shared .align 4 .f32 smem_amax_warp[8];");
    p.line(".shared .align 4 .f32 smem_scalar[2];");
    p.line(".reg .pred %p<8>, %p_in_f16, %p_p1_fwht;");
    p.line(".reg .u32 %row, %ltid, %warp_id, %lane, %M, %K, %flags, %B, %b, %c, %j, %cur_b, %idx0, %smem_off, %r<10>;");
    p.line(".reg .b16 %h<4>;");
    p.line(".reg .f32 %amax_row, %scale, %inv_scale, %f<8>;");
    p.line(".reg .s32 %s<4>;");
    p.line(".reg .u64 %rd_in, %rd_out, %rd_sc, %rd_smem, %rd<4>;");
    if profile_clocks {
        emit_clk_decls(p);
    }

    let exit_lbl = p.next_lbl("wdp2_exit");
    p.line("mov.u32 %row, %ctaid.x;");
    p.line("mov.u32 %ltid, %tid.x;");
    p.line("ld.param.u32 %M, [p_M];");
    p.line("ld.param.u32 %K, [p_K];");
    p.line("ld.param.u32 %flags, [p_flags];");
    p.line("setp.ge.u32 %p0, %row, %M;");
    p.line("setp.lt.u32 %p1, %K, 256;");
    p.line("or.pred %p0, %p0, %p1;");
    p.line("and.b32 %r0, %K, 127;");
    p.line("setp.ne.u32 %p1, %r0, 0;");
    p.line("or.pred %p0, %p0, %p1;");
    if profile_clocks {
        p.line("setp.ne.u32 %p_clk, %row, %row;");
    }
    p.line(&format!("@%p0 bra {};", exit_lbl));
    if profile_clocks {
        emit_clk_init(p);
    }

    p.line("shr.u32 %warp_id, %ltid, 5;");
    p.line("and.b32 %lane, %ltid, 31;");
    p.line("shr.u32 %B, %K, 7;");
    p.line("and.b32 %r0, %flags, 1;");
    p.line("setp.ne.u32 %p_in_f16, %r0, 0;");
    p.line("and.b32 %r0, %flags, 2;");
    p.line("setp.ne.u32 %p_p1_fwht, %r0, 0;");
    p.line("ld.param.u64 %rd_in, [p_in_ptr];");
    p.line("ld.param.u64 %rd_out, [p_out_i8_ptr];");
    p.line("mov.u64 %rd_smem, smem_dyn;");

    p.line("mul.wide.u32 %rd0, %row, %K;");
    p.line("shl.b64 %rd1, %rd0, 1;");
    p.line("shl.b64 %rd2, %rd0, 2;");
    p.line("selp.u64 %rd1, %rd1, %rd2, %p_in_f16;");
    p.line("add.u64 %rd_in, %rd_in, %rd1;");

    p.line("mul.wide.u32 %rd0, %M, %K;");
    p.line("add.u64 %rd0, %rd0, 255;");
    p.line("and.b64 %rd0, %rd0, -256;");
    p.line("add.u64 %rd_sc, %rd_out, %rd0;");
    p.line("mul.wide.u32 %rd0, %row, %K;");
    p.line("add.u64 %rd_out, %rd_out, %rd0;");

    // Stage 1: stage F16 row into padded dynamic SMEM (stride 260 B per 128-elem block).
    p.line("mov.u32 %b, %warp_id;");
    let s1_loop = p.next_lbl("wdp2_s1_loop");
    let s1_done = p.next_lbl("wdp2_s1_done");
    let s1_f16 = p.next_lbl("wdp2_s1_f16");
    let s1_have_f32 = p.next_lbl("wdp2_s1_f32_ready");
    let s1_no_p1 = p.next_lbl("wdp2_s1_no_p1");
    let s1_st_u32 = p.next_lbl("wdp2_s1_st");
    p.lbl(&s1_loop);
    p.line("setp.ge.u32 %p0, %b, %B;");
    p.line(&format!("@%p0 bra {};", s1_done));
    p.line("shl.b32 %r0, %b, 7; shl.b32 %r1, %lane, 2; add.u32 %r0, %r0, %r1;");
    p.line("shl.b32 %r3, %lane, 3; mad.lo.u32 %smem_off, %b, 260, %r3;");
    p.line("cvt.u64.u32 %rd2, %smem_off; add.u64 %rd2, %rd_smem, %rd2;");
    p.line(&format!("@%p_in_f16 bra {};", s1_f16));
    p.line("mul.wide.u32 %rd0, %r0, 4; add.u64 %rd0, %rd_in, %rd0;");
    p.line("ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];");
    p.line(&format!("bra {};", s1_have_f32));
    p.lbl(&s1_f16);
    p.line("mul.wide.u32 %rd0, %r0, 2; add.u64 %rd0, %rd_in, %rd0;");
    p.line("ld.global.v2.u32 {%r4, %r5}, [%rd0];");
    p.line(&format!("@!%p_p1_fwht bra {};", s1_st_u32));
    p.line("mov.b32 {%h0, %h1}, %r4; mov.b32 {%h2, %h3}, %r5;");
    p.line("cvt.f32.f16 %f0, %h0; cvt.f32.f16 %f1, %h1; cvt.f32.f16 %f2, %h2; cvt.f32.f16 %f3, %h3;");
    p.lbl(&s1_have_f32);
    p.line(&format!("@!%p_p1_fwht bra {};", s1_no_p1));
    p.emit_fwht_128_4f("%f0", "%f1", "%f2", "%f3", "%lane", "%f4", "%f5", "%f6", "%r6", "%p1");
    p.lbl(&s1_no_p1);
    for c in 0..4usize {
        p.line(&format!(
            "min.f32 %f{}, %f{}, 0f477FE000; max.f32 %f{}, %f{}, 0fC77FE000; cvt.rn.f16.f32 %h{}, %f{};",
            c, c, c, c, c, c
        ));
    }
    p.line("mov.b32 %r4, {%h0, %h1}; mov.b32 %r5, {%h2, %h3};");
    p.lbl(&s1_st_u32);
    p.line("st.shared.u32 [%rd2], %r4;");
    p.line("st.shared.u32 [%rd2+4], %r5;");
    p.line("add.u32 %b, %b, 8;");
    p.line(&format!("bra {};", s1_loop));
    p.lbl(&s1_done);
    p.line("bar.sync 0;");

    let emit_gather_p2_and_fwht = |p: &mut PtxBuf| {
        p.line("shl.b32 %r0, %c, 7; shl.b32 %r1, %lane, 2; add.u32 %idx0, %r0, %r1;");
        p.line("div.u32 %j, %idx0, %B;");
        p.line("rem.u32 %cur_b, %idx0, %B;");
        for r in 0..4usize {
            p.line("shl.b32 %r3, %j, 1; mad.lo.u32 %smem_off, %cur_b, 260, %r3;");
            p.line("cvt.u64.u32 %rd0, %smem_off; add.u64 %rd0, %rd_smem, %rd0;");
            p.line(&format!(
                "ld.shared.u16 %r4, [%rd0]; mov.b32 {{%h0, %h1}}, %r4; cvt.f32.f16 %f{}, %h0;",
                r
            ));
            if r < 3 {
                p.line("add.u32 %cur_b, %cur_b, 1;");
                p.line("setp.eq.u32 %p1, %cur_b, %B;");
                p.line("selp.u32 %cur_b, 0, %cur_b, %p1;");
                p.line("add.u32 %r5, %j, 1;");
                p.line("selp.u32 %j, %r5, %j, %p1;");
            }
        }
        p.emit_fwht_128_4f("%f0", "%f1", "%f2", "%f3", "%lane", "%f4", "%f5", "%f6", "%r6", "%p1");
    };

    // Stage 2: Pass-2 transpose gather + H_128 + row amax reduction.
    p.line("mov.f32 %amax_row, 0f00000000;");
    p.line("mov.u32 %c, %warp_id;");
    let s2_loop = p.next_lbl("wdp2_s2_loop");
    let s2_done = p.next_lbl("wdp2_s2_done");
    p.lbl(&s2_loop);
    p.line("setp.ge.u32 %p0, %c, %B;");
    p.line(&format!("@%p0 bra {};", s2_done));
    emit_gather_p2_and_fwht(p);
    for r in 0..4usize {
        p.line(&format!("abs.f32 %f4, %f{}; max.f32 %amax_row, %amax_row, %f4;", r));
    }
    p.line("add.u32 %c, %c, 8;");
    p.line(&format!("bra {};", s2_loop));
    p.lbl(&s2_done);

    p.emit_warp_reduce_f32("%amax_row", "%f4", "max.f32", 16);
    p.line("setp.eq.u32 %p0, %lane, 0;");
    p.line("mov.u64 %rd0, smem_amax_warp; mul.wide.u32 %rd1, %warp_id, 4; add.u64 %rd0, %rd0, %rd1;");
    p.line("@%p0 st.shared.f32 [%rd0], %amax_row;");
    p.line("bar.sync 0;");
    p.line("setp.eq.u32 %p0, %ltid, 0;");
    let s2_skip_r = p.next_lbl("wdp2_s2_skr");
    p.line(&format!("@!%p0 bra {};", s2_skip_r));
    p.line("mov.f32 %f4, 0f00000000; mov.u64 %rd0, smem_amax_warp;");
    for w in 0..8usize {
        p.line(&format!("ld.shared.f32 %f5, [%rd0+{}]; max.f32 %f4, %f4, %f5;", w * 4));
    }
    p.line("mov.u64 %rd1, smem_scalar; st.shared.f32 [%rd1], %f4;");
    p.lbl(&s2_skip_r);
    p.line("bar.sync 0;");
    p.line("mov.u64 %rd1, smem_scalar; ld.shared.f32 %amax_row, [%rd1];");
    p.line("div.rn.f32 %scale, %amax_row, 0f42FE0000;");
    p.line("setp.gt.f32 %p1, %amax_row, 0f00000000;");
    p.line("div.rn.f32 %inv_scale, 0f42FE0000, %amax_row;");
    p.line("selp.f32 %inv_scale, %inv_scale, 0f00000000, %p1;");
    p.line("setp.eq.u32 %p0, %ltid, 0;");
    let s2_skip_sc = p.next_lbl("wdp2_s2_sksc");
    p.line(&format!("@!%p0 bra {};", s2_skip_sc));
    p.line("mul.wide.u32 %rd0, %row, 4; add.u64 %rd0, %rd_sc, %rd0;");
    p.line("st.global.f32 [%rd0], %scale;");
    p.lbl(&s2_skip_sc);

    // Stage 3: Pass-2 transpose gather + H_128 + symmetric per-row i8 quantize & coalesced store.
    p.line("mov.u32 %c, %warp_id;");
    let s3_loop = p.next_lbl("wdp2_s3_loop");
    let s3_done = p.next_lbl("wdp2_s3_done");
    p.lbl(&s3_loop);
    p.line("setp.ge.u32 %p0, %c, %B;");
    p.line(&format!("@%p0 bra {};", s3_done));
    emit_gather_p2_and_fwht(p);
    for r in 0..4usize {
        p.line(&format!("mul.f32 %f4, %f{}, %inv_scale;", r));
        p.emit_round_i8(&format!("%s{}", r), "%f4", "%f5", "%f6", "%p1");
    }
    p.line("and.b32 %r4, %s0, 255;");
    p.line("bfi.b32 %r4, %s1, %r4, 8, 8;");
    p.line("bfi.b32 %r4, %s2, %r4, 16, 8;");
    p.line("bfi.b32 %r4, %s3, %r4, 24, 8;");
    p.line("shl.b32 %r0, %c, 7; shl.b32 %r1, %lane, 2; add.u32 %r0, %r0, %r1;");
    p.line("cvt.u64.u32 %rd0, %r0; add.u64 %rd0, %rd_out, %rd0;");
    p.line("st.global.u32 [%rd0], %r4;");
    p.line("add.u32 %c, %c, 8;");
    p.line(&format!("bra {};", s3_loop));
    p.lbl(&s3_done);

    if profile_clocks {
        emit_clk_flush(p, 2);
    }
    p.lbl(&exit_lbl);
    p.line("ret;");
    p.raw("}\n");
}

