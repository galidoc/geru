// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! PTX emitters for grouped-128 Tensor Core IMMA GEMM, QKV, and fused SwiGLU kernels.

use super::buf::*;
use super::config::*;

/// Emits PTX for `gemm_i8_tc_{m32,m64}` OR fused `gemm_qkv_i8_tc_{m32,m64}`
/// (`GpuTcI8Row` & `GpuTcI8Group128`, with optional QKV routing and `Nq == 0` KV-only, and optional Stream-K).
pub(super) fn emit_gemm_i8_tc_impl(
    p: &mut PtxBuf,
    cfg: GemmTileConfig,
    arch: &CudaArchProfile,
    is_qkv: bool,
    profile_clocks: bool,
) {
    let is_ampere_plus = arch.is_ampere_plus();
    let bm = cfg.bm;
    let bn = cfg.bn;
    let bk = cfg.bk;
    let warps_m = cfg.warps_m;
    let warps_n = cfg.warps_n;
    let local_size = warps_m * warps_n * 32;
    let wm = bm / warps_m;
    let wn = bn / warps_n;
    let tm = wm / 16;
    let tn = wn / 16;
    let bk_blocks = bk / 32;
    let bk_u4 = bk / 16;
    let a_stride = bk;
    let b_stride = bk;
    let a_stage_bytes = bm * a_stride;
    let b_stage_bytes = bn * b_stride;
    let a_u4_total = bm * bk_u4;
    let b_u4_total = (bn / 16) * bk_blocks * 32;
    let a_iters = a_u4_total.div_ceil(local_size);
    let b_iters = b_u4_total.div_ceil(local_size);
    let num_stages = gemm_tc_stages_for_profile(&cfg, arch, false);
    let multi_stage_cp = is_ampere_plus && num_stages >= 3;
    let grp_cap = compute_swizzle_grp_cap(arch, bm, bn, false);
    let n_tiles_acc = (tm * tn) as usize;

    p.raw(&format!(".visible .entry {}(", cfg.name));
    if is_qkv {
        p.raw("    .param .u64 p_wq_ptr,");
        p.raw("    .param .u64 p_wk_ptr,");
        p.raw("    .param .u64 p_wv_ptr,");
        p.raw("    .param .u64 p_x_i8_ptr,");
        p.raw("    .param .u64 p_bq_ptr,");
        p.raw("    .param .u64 p_bk_ptr,");
        p.raw("    .param .u64 p_bv_ptr,");
        p.raw("    .param .u64 p_oq_ptr,");
        p.raw("    .param .u64 p_ok_ptr,");
        p.raw("    .param .u64 p_ov_ptr,");
        p.raw("    .param .u32 p_M,");
        p.raw("    .param .u32 p_Nq,");
        p.raw("    .param .u32 p_Nk,");
        p.raw("    .param .u32 p_Nv,");
        p.raw("    .param .u32 p_K,");
        if profile_clocks {
            p.raw("    .param .u32 p_flags,");
            p.raw("    .param .u64 p_clock_prof_ptr");
        } else {
            p.raw("    .param .u32 p_flags");
        }
    } else {
        p.raw("    .param .u64 p_w_ptr,");
        p.raw("    .param .u64 p_x_i8_ptr,");
        p.raw("    .param .u64 p_bias_ptr,");
        p.raw("    .param .u64 p_out_ptr,");
        p.raw("    .param .u32 p_M,");
        p.raw("    .param .u32 p_N,");
        p.raw("    .param .u32 p_K,");
        if profile_clocks {
            p.raw("    .param .u32 p_flags,");
            p.raw("    .param .u64 p_clock_prof_ptr");
        } else {
            p.raw("    .param .u32 p_flags");
        }
    }
    p.raw(")");
    if local_size >= 512 {
        p.raw(".maxnreg 128");
    }
    p.raw("{");
    let smem_a_bytes = num_stages * a_stage_bytes;
    let smem_b_bytes = num_stages * b_stage_bytes;
    let total_smem_bytes = smem_a_bytes + smem_b_bytes;
    let use_dyn_smem = total_smem_bytes > 49152;
    if !use_dyn_smem {
        p.line(&format!(".shared .align 16 .b8 smem[{}];", total_smem_bytes));
    }
    let frag_double_buf = cfg.bm <= 32 && bk_blocks == 2 && tn == 1 && (is_qkv || cfg.bm <= 16);
    let scale_prefetch_over_mma = cfg.bm <= 16 || (cfg.bm == 32 && tn >= 2);
    p.line(".reg .pred %p<16>;");
    p.line(".reg .pred %p_add_res, %p_g128, %p_act_row, %p_act_g128, %p_act_g32, %p_f32_acc, %p_bias, %p_next, %p_splitk, %p_not_splitk, %p_do_flush;");
    if multi_stage_cp {
        p.line(".reg .pred %p_pf_go;");
        p.line(".reg .u32 %r_sa_pf, %r_sb_pf, %r_pf_b, %r_pf_ahead;");
    }
    p.line(&format!(".reg .pred %p_a_row<{}>, %p_b_nok<{}>;", a_iters.max(1), b_iters.max(1)));
    if a_iters * local_size > a_u4_total {
        p.line(&format!(".reg .pred %p_a_ltid<{}>;", a_iters.max(1)));
    }
    if b_iters * local_size > b_u4_total {
        p.line(&format!(".reg .pred %p_b_ltid<{}>;", b_iters.max(1)));
    }
    p.line(".reg .u32 %ltid, %cta_x, %cta_y, %m_tiles, %n_tiles, %wg_lin, %grp_m, %tpg, %grp_idx;");
    p.line(".reg .u32 %first_m, %rem_m, %cur_grp_m, %in_grp, %m_tile_off, %m_tile, %n_tile;");
    p.line(".reg .u32 %m_base, %n_base, %warp_id, %lane, %warp_m, %warp_n, %grp_id, %t_in_grp, %t_col_pair;");
    p.line(".reg .u32 %M, %N, %K, %flags, %n_blocks, %total_n16, %nt16_base, %n_act_grps, %n_k_grps_w;");
    p.line(".reg .u32 %r_sa_stg, %r_sb_stg, %r_sa_nstg, %r_sb_nstg, %b_base, %b_end, %split_k, %slice_id, %n_super, %next_b, %cur_b, %act_g, %w_kg;");
    p.line(&format!(".reg .u32 %ka<{}>, %bl<{}>, %r_sa_st<{}>, %r_sb_st<{}>;", a_iters.max(1), b_iters.max(1), a_iters.max(1), b_iters.max(1)));
    p.line(".reg .u32 %r_ldma0, %r_ldmb0;");
    if is_qkv {
        p.line(".reg .u32 %Nq, %Nk, %Nv, %q_tiles, %k_tiles, %v_tiles, %qk_tiles;");
    }
    p.line(".reg .u32 %r<48>;");
    p.line(".reg .b16 %h<8>;");
    p.line("    .reg .u64 %rd_w, %rd_x, %rd_bias, %rd_out, %rd_x_sc, %rd_sa_base, %rd<16>;");
    if is_ampere_plus {
        p.line("    .reg .b64 %pol_act, %pol_w;");
    }
    p.line(&format!(".reg .u64 %rd_ga<{}>, %rd_gb<{}>;", a_iters.max(1), b_iters.max(1)));
    p.line(&format!(".reg .s32 %acc<{}>;", (n_tiles_acc * 8).max(8)));
    p.line(&format!(".reg .f32 %res<{}>;", (n_tiles_acc * 8).max(8)));
    p.line(&format!(
        ".reg .f32 %sx<{}>, %sw<{}>, %f<16>;",
        (tm * 2).max(4),
        (tn * 4).max(8)
    ));
    p.line(&format!(".reg .b32 %afrag<{}>;", (tm * 4).max(4)));
    p.line(&format!(".reg .b32 %bfrag<{}>;", (tn * 4).max(4)));
    if frag_double_buf {
        p.line(&format!(".reg .b32 %afrag_n<{}>;", (tm * 4).max(4)));
        p.line(&format!(".reg .b32 %bfrag_n<{}>;", (tn * 4).max(4)));
    }
    p.line(&format!(".reg .u32 %pre_a<{}>;", (a_iters * 4).max(4)));
    p.line(&format!(".reg .u32 %pre_b<{}>;", (b_iters * 4).max(4)));
    if profile_clocks {
        emit_clk_decls(p);
    }

    let exit_lbl = p.next_lbl("exit");
    if is_qkv {
        p.line("ld.param.u64 %rd_x, [p_x_i8_ptr];");
        p.line("ld.param.u32 %M, [p_M];");
        p.line("ld.param.u32 %Nq, [p_Nq];");
        p.line("ld.param.u32 %Nk, [p_Nk];");
        p.line("ld.param.u32 %Nv, [p_Nv];");
        p.line("ld.param.u32 %K, [p_K];");
        p.line("ld.param.u32 %flags, [p_flags];");

        p.line("mov.u32 %ltid, %tid.x;");
        p.line("mov.u32 %cta_x, %ctaid.x;");
        p.line("mov.u32 %cta_y, %ctaid.y;");
        p.line(&format!("add.u32 %q_tiles, %Nq, {};", bn - 1));
        p.line(&format!("div.u32 %q_tiles, %q_tiles, {};", bn));
        p.line(&format!("add.u32 %k_tiles, %Nk, {};", bn - 1));
        p.line(&format!("div.u32 %k_tiles, %k_tiles, {};", bn));
        p.line(&format!("add.u32 %v_tiles, %Nv, {};", bn - 1));
        p.line(&format!("div.u32 %v_tiles, %v_tiles, {};", bn));
        p.line("add.u32 %qk_tiles, %q_tiles, %k_tiles;");
        p.line("add.u32 %n_tiles, %qk_tiles, %v_tiles;");
        p.line(&format!("add.u32 %m_tiles, %M, {};", bm - 1));
        p.line(&format!("div.u32 %m_tiles, %m_tiles, {};", bm));
        p.line("mad.lo.u32 %wg_lin, %cta_y, %n_tiles, %cta_x;");
    p.line(&format!("min.u32 %grp_m, %m_tiles, {};", grp_cap));
        p.line("max.u32 %grp_m, %grp_m, 1;");
        p.line("mul.lo.u32 %tpg, %grp_m, %n_tiles;");
        p.line("setp.eq.u32 %p0, %tpg, 0;");
        p.line(&format!("@%p0 bra {};", exit_lbl));
        p.line("div.u32 %grp_idx, %wg_lin, %tpg;");
        p.line("mul.lo.u32 %first_m, %grp_idx, %grp_m;");
        p.line("sub.u32 %rem_m, %m_tiles, %first_m;");
        p.line("min.u32 %cur_grp_m, %rem_m, %grp_m;");
        p.line("rem.u32 %in_grp, %wg_lin, %tpg;");
        p.line("rem.u32 %m_tile_off, %in_grp, %cur_grp_m;");
        p.line("add.u32 %m_tile, %first_m, %m_tile_off;");
        p.line("div.u32 %n_tile, %in_grp, %cur_grp_m;");
        p.line(&format!("mul.lo.u32 %m_base, %m_tile, {};", bm));
        p.line("setp.ge.u32 %p0, %m_base, %M;");
        p.line("setp.ge.u32 %p1, %n_tile, %n_tiles;");
        p.line("or.pred %p0, %p0, %p1;");
        p.line(&format!("@%p0 bra {};", exit_lbl));

        let l_k = p.next_lbl("qkv_k");
        let l_v = p.next_lbl("qkv_v");
        let l_sel_done = p.next_lbl("qkv_done");
        p.line("setp.lt.u32 %p0, %n_tile, %q_tiles;");
        p.line(&format!("@!%p0 bra {};", l_k));
        p.line("ld.param.u64 %rd_w, [p_wq_ptr];");
        p.line("mov.u32 %N, %Nq;");
        p.line("mov.u32 %r0, %n_tile;");
        p.line("and.b32 %r1, %flags, 8;");
        p.line(&format!("bra {};", l_sel_done));

        p.lbl(&l_k);
        p.line("setp.lt.u32 %p0, %n_tile, %qk_tiles;");
        p.line(&format!("@!%p0 bra {};", l_v));
        p.line("ld.param.u64 %rd_w, [p_wk_ptr];");
        p.line("mov.u32 %N, %Nk;");
        p.line("sub.u32 %r0, %n_tile, %q_tiles;");
        p.line("and.b32 %r1, %flags, 16;");
        p.line(&format!("bra {};", l_sel_done));

        p.lbl(&l_v);
        p.line("ld.param.u64 %rd_w, [p_wv_ptr];");
        p.line("mov.u32 %N, %Nv;");
        p.line("sub.u32 %r0, %n_tile, %qk_tiles;");
        p.line("and.b32 %r1, %flags, 32;");

        p.lbl(&l_sel_done);
        p.line("setp.ne.u32 %p_g128, %r1, 0;");
        p.line(&format!("mul.lo.u32 %n_base, %r0, {};", bn));
        p.line("setp.ge.u32 %p0, %n_base, %N;");
        p.line(&format!("@%p0 bra {};", exit_lbl));
        p.line("shr.u32 %warp_id, %ltid, 5;");
        p.line("and.b32 %lane, %ltid, 31;");
        if warps_n.is_power_of_two() {
            let sh = warps_n.trailing_zeros();
            p.line(&format!("shr.u32 %warp_m, %warp_id, {};", sh));
            p.line(&format!("and.b32 %warp_n, %warp_id, {};", warps_n - 1));
        } else {
            p.line(&format!("div.u32 %warp_m, %warp_id, {};", warps_n));
            p.line(&format!("rem.u32 %warp_n, %warp_id, {};", warps_n));
        }
        p.line("shr.u32 %grp_id, %lane, 2;");
        p.line("and.b32 %t_in_grp, %lane, 3;");
        p.line("shl.b32 %t_col_pair, %t_in_grp, 1;");

        // QKV flags: bit0=act_per_row, bit2=act_g32, bit3/4/5=q/k/v GpuTcI8Group128; no residual
        p.line("setp.ne.u32 %p_add_res, %M, %M;");
        p.line("and.b32 %r0, %flags, 1;");
        p.line("setp.ne.u32 %p_act_row, %r0, 0;");
        p.line("and.b32 %r0, %flags, 4;");
        p.line("setp.ne.u32 %p_act_g32, %r0, 0;");
    } else {
        p.line("ld.param.u64 %rd_w, [p_w_ptr];");
        p.line("ld.param.u64 %rd_x, [p_x_i8_ptr];");
        p.line("ld.param.u32 %M, [p_M];");
        p.line("ld.param.u32 %N, [p_N];");
        p.line("ld.param.u32 %K, [p_K];");
        p.line("ld.param.u32 %flags, [p_flags];");

        emit_cta_swizzle_and_ids(p, bm, bn, warps_n, "%M", "%N", &exit_lbl, grp_cap);

        p.line("and.b32 %r0, %flags, 2;");
        p.line("setp.ne.u32 %p_add_res, %r0, 0;");
        p.line("and.b32 %r0, %flags, 16;");
        p.line("setp.ne.u32 %p_g128, %r0, 0;");
        p.line("and.b32 %r0, %flags, 32;");
        p.line("setp.ne.u32 %p_act_row, %r0, 0;");
        p.line("and.b32 %r0, %flags, 128;");
        p.line("setp.ne.u32 %p_act_g32, %r0, 0;");
    }
    p.line("and.b32 %r0, %K, 127;");
    p.line("setp.eq.u32 %p0, %r0, 0;");
    p.line("not.pred %p1, %p_act_row;");
    p.line("not.pred %p2, %p_act_g32;");
    p.line("and.pred %p_act_g128, %p1, %p2;");
    p.line("and.pred %p_act_g128, %p_act_g128, %p0;");
    p.line("not.pred %p3, %p_act_g128;");
    p.line("and.pred %p_act_g32, %p1, %p3;");
    p.line("or.pred %p_f32_acc, %p1, %p_g128;");

    p.line("shr.u32 %n_blocks, %K, 5;");
    p.line("add.u32 %total_n16, %N, 15;");
    p.line("shr.u32 %total_n16, %total_n16, 4;");
    p.line("shr.u32 %nt16_base, %n_base, 4;");
    p.line("shr.u32 %n_k_grps_w, %K, 7;");

    // Deterministic Split-K along 128-element super-tiles (%nctaid.z > 1)
    p.line("mov.u32 %split_k, %nctaid.z;");
    p.line("setp.gt.u32 %p_splitk, %split_k, 1;");
    p.line("not.pred %p_not_splitk, %p_splitk;");
    p.line("and.pred %p_add_res, %p_add_res, %p_not_splitk;");
    p.line("mov.u32 %b_base, 0;");
    p.line("mov.u32 %b_end, %n_blocks;");
    let split_skip_lbl = p.next_lbl("split_skip");
    p.line(&format!("@!%p_splitk bra {};", split_skip_lbl));
    p.line("mov.u32 %slice_id, %ctaid.z;");
    p.line("add.u32 %r0, %n_blocks, 3;");
    p.line("shr.u32 %n_super, %r0, 2;");
    p.line("mul.lo.u32 %r0, %slice_id, %n_super;");
    p.line("div.u32 %b_base, %r0, %split_k;");
    p.line("shl.b32 %b_base, %b_base, 2;");
    p.line("add.u32 %r1, %slice_id, 1;");
    p.line("mul.lo.u32 %r1, %r1, %n_super;");
    p.line("div.u32 %b_end, %r1, %split_k;");
    p.line("shl.b32 %b_end, %b_end, 2;");
    p.line("min.u32 %b_end, %b_end, %n_blocks;");
    p.lbl(&split_skip_lbl);

    if use_dyn_smem {
        p.line("mov.u64 %rd_sa_base, smem_dyn;");
    } else {
        p.line("mov.u64 %rd_sa_base, smem;");
    }
    let norm_step_b = bk_blocks * 512;
    let wrap_step_g128 = 2080 - (4 - bk_blocks) * 512;
    let bk_u4_shift = bk_u4.trailing_zeros();

    // Zero accumulators
    for idx in 0..(n_tiles_acc * 8) {
        p.line(&format!("mov.s32 %acc{}, 0;", idx));
        p.line(&format!("mov.f32 %res{}, 0f00000000;", idx));
    }

    // Precompute loop-invariant GMEM pointers, SMEM write offsets, and ldmatrix base offsets BEFORE k_loop
    for i in 0..a_iters {
        let ii = i as usize;
        p.line(&format!("add.u32 %r0, %ltid, {};", i * local_size));
        if a_iters * local_size > a_u4_total {
            p.line(&format!("setp.lt.u32 %p_a_ltid{}, %r0, {};", ii, a_u4_total));
        }
        p.line(&format!("shr.u32 %r1, %r0, {};", bk_u4_shift)); // row_a
        p.line(&format!("and.b32 %r2, %r0, {};", bk_u4 - 1)); // k16
        p.line("add.u32 %r3, %m_base, %r1;"); // gm
        p.line(&format!("setp.lt.u32 %p_a_row{}, %r3, %M;", ii));
        if a_iters * local_size > a_u4_total {
            p.line(&format!("and.pred %p_a_row{}, %p_a_row{}, %p_a_ltid{};", ii, ii, ii));
        }
        p.line("shl.b32 %r4, %r2, 4;"); // k_off = k16 * 16
        p.line("shl.b32 %r5, %b_base, 5;"); // b_base * 32
        p.line(&format!("add.u32 %ka{}, %r4, %r5;", ii)); // initial k byte offset
        p.line("mad.wide.u32 %rd0, %r3, %K, %rd_x;");
        p.line(&format!("cvt.u64.u32 %rd1, %ka{};", ii));
        p.line(&format!("add.u64 %rd_ga{}, %rd0, %rd1;", ii));
        p.line(&format!("mul.lo.u32 %r3, %r1, {};", a_stride));
        emit_xor_swizzle_k16(p, bk, "%r1", "%r4", "%r5", "%r7");
        p.line(&format!("add.u32 %r_sa_st{}, %r3, %r4;", ii));
    }

    p.line("mad.lo.u32 %r10, %K, 16, 64;"); // tile_stride for GpuTcI8Row
    for i in 0..b_iters {
        let ii = i as usize;
        p.line(&format!("add.u32 %r0, %ltid, {};", i * local_size));
        if b_iters * local_size > b_u4_total {
            p.line(&format!("setp.lt.u32 %p_b_ltid{}, %r0, {};", ii, b_u4_total));
        }
        p.line("and.b32 %r1, %r0, 1;"); // kh
        p.line("shr.u32 %r2, %r0, 1;");
        p.line("and.b32 %r2, %r2, 15;"); // r16
        p.line("shr.u32 %r3, %r0, 5;"); // tb
        if bk_blocks.is_power_of_two() {
            p.line(&format!("shr.u32 %r12, %r3, {};", bk_blocks.trailing_zeros())); // nt_local
            p.line(&format!("and.b32 %r5, %r3, {};", bk_blocks - 1)); // bk_off
        } else {
            p.line(&format!("div.u32 %r12, %r3, {};", bk_blocks));
            p.line(&format!("rem.u32 %r5, %r3, {};", bk_blocks));
        }
        p.line("add.u32 %r4, %nt16_base, %r12;"); // nt16
        p.line(&format!("setp.lt.u32 %p_b_nok{}, %r4, %total_n16;", ii));
        if b_iters * local_size > b_u4_total {
            p.line(&format!("and.pred %p_b_nok{}, %p_b_nok{}, %p_b_ltid{};", ii, ii, ii));
        }
        p.line(&format!("add.u32 %bl{}, %b_base, %r5;", ii));

        // Hoisted SMEM write offset (from smem[0])
        p.line("shl.b32 %r6, %r12, 4;");
        p.line("add.u32 %r6, %r6, %r2;"); // n_local
        p.line("shl.b32 %r7, %r5, 1;");
        p.line("add.u32 %r7, %r7, %r1;"); // k_u4_off
        p.line("shl.b32 %r7, %r7, 4;"); // k_byte_off
        emit_xor_swizzle_k16(p, bk, "%r6", "%r7", "%r9", "%r13");
        p.line(&format!("mad.lo.u32 %r8, %r6, {}, %r7;", b_stride));
        p.line(&format!("add.u32 %r_sb_st{}, %r8, {};", ii, smem_a_bytes));

        // Initial GMEM pointer for stage 0
        let l_row = p.next_lbl("init_lb_row");
        let l_done_gb = p.next_lbl("init_lb_done");
        p.line(&format!("@!%p_g128 bra {};", l_row));
        p.line(&format!("shr.u32 %r6, %bl{}, 2;", ii));
        p.line(&format!("and.b32 %r7, %bl{}, 3;", ii));
        p.line("mad.lo.u32 %r8, %r4, %n_k_grps_w, %r6;");
        p.line("mul.wide.u32 %rd0, %r8, 2080;");
        p.line("add.u64 %rd0, %rd_w, %rd0;");
        p.line("shl.b32 %r8, %r7, 9;");
        p.line("shl.b32 %r9, %r2, 5;");
        p.line("add.u32 %r8, %r8, %r9;");
        p.line("shl.b32 %r9, %r1, 4;");
        p.line("add.u32 %r8, %r8, %r9;");
        p.line("add.u32 %r8, %r8, 32;");
        p.line("cvt.u64.u32 %rd1, %r8;");
        p.line(&format!("add.u64 %rd_gb{}, %rd0, %rd1;", ii));
        p.line(&format!("bra {};", l_done_gb));
        p.lbl(&l_row);
        p.line("mad.wide.u32 %rd0, %r4, %r10, %rd_w;");
        p.line(&format!("shl.b32 %r8, %bl{}, 9;", ii));
        p.line("shl.b32 %r9, %r2, 5;");
        p.line("add.u32 %r8, %r8, %r9;");
        p.line("shl.b32 %r9, %r1, 4;");
        p.line("add.u32 %r8, %r8, %r9;");
        p.line("add.u32 %r8, %r8, 64;");
        p.line("cvt.u64.u32 %rd1, %r8;");
        p.line(&format!("add.u64 %rd_gb{}, %rd0, %rd1;", ii));
        p.lbl(&l_done_gb);
    }

    // Hoisted warp ldmatrix base SMEM offsets (kk=0; kk=1 uses xor 32)
    p.line("and.b32 %r20, %lane, 15;");
    p.line("and.b32 %r21, %lane, 16;");
    emit_ldm_swizzle_mask(p, bk, "%r20", "%r38", "%r39");
    p.line("xor.b32 %r39, %r21, %r38;");
    p.line(&format!("mul.lo.u32 %r22, %warp_m, {};", wm));
    p.line("add.u32 %r22, %r22, %r20;");
    p.line(&format!("mad.lo.u32 %r_ldma0, %r22, {}, %r39;", a_stride));
    p.line(&format!("mul.lo.u32 %r23, %warp_n, {};", wn));
    p.line("add.u32 %r23, %r23, %r20;");
    p.line(&format!("mad.lo.u32 %r_ldmb0, %r23, {}, %r39;", b_stride));
    p.line(&format!("add.u32 %r_ldmb0, %r_ldmb0, {};", smem_a_bytes));

    let emit_advance_ptrs = |p: &mut PtxBuf, next_b_reg: &str| {
        for i in 0..a_iters {
            let ii = i as usize;
            p.line(&format!("add.u32 %ka{}, %ka{}, {};", ii, ii, bk));
            p.line(&format!("add.u64 %rd_ga{}, %rd_ga{}, {};", ii, ii, bk));
        }
        p.line(&format!("and.b32 %r0, {}, 3;", next_b_reg));
        p.line("setp.eq.u32 %p0, %r0, 0;");
        p.line("and.pred %p0, %p0, %p_g128;");
        p.line(&format!(
            "selp.u64 %rd2, {}, {}, %p0;",
            wrap_step_g128, norm_step_b
        ));
        for i in 0..b_iters {
            let ii = i as usize;
            p.line(&format!("add.u32 %bl{}, %bl{}, {};", ii, ii, bk_blocks));
            p.line(&format!("add.u64 %rd_gb{}, %rd_gb{}, %rd2;", ii, ii));
        }
    };

    let emit_load_a_to_regs = |p: &mut PtxBuf, reg_base: usize| {
        for i in 0..a_iters {
            let ii = i as usize;
            let r_off = (reg_base + ii) * 4;
            let (r0, r1, r2, r3) = (
                format!("%pre_a{}", r_off),
                format!("%pre_a{}", r_off + 1),
                format!("%pre_a{}", r_off + 2),
                format!("%pre_a{}", r_off + 3),
            );
            p.line(&format!("mov.u32 {}, 0;", r0));
            p.line(&format!("mov.u32 {}, 0;", r1));
            p.line(&format!("mov.u32 {}, 0;", r2));
            p.line(&format!("mov.u32 {}, 0;", r3));
            p.line(&format!("setp.lt.u32 %p0, %ka{}, %K;", ii));
            p.line(&format!("and.pred %p0, %p0, %p_a_row{};", ii));
            p.line(&format!(
                "@%p0 ld.global.nc.v4.u32 {{{}, {}, {}, {}}}, [%rd_ga{}];",
                r0, r1, r2, r3, ii
            ));
        }
    };

    let emit_store_a_regs_to_smem = |p: &mut PtxBuf, sa_stg_reg: &str, reg_base: usize| {
        for i in 0..a_iters {
            let ii = i as usize;
            let r_off = (reg_base + ii) * 4;
            p.line(&format!("add.u32 %r0, %r_sa_st{}, {};", ii, sa_stg_reg));
            p.line("cvt.u64.u32 %rd0, %r0;");
            p.line("add.u64 %rd0, %rd_sa_base, %rd0;");
            let pred = if a_iters * local_size > a_u4_total {
                format!("@%p_a_ltid{} ", ii)
            } else {
                String::new()
            };
            p.line(&format!(
                "{}st.shared.v4.u32 [%rd0], {{%pre_a{}, %pre_a{}, %pre_a{}, %pre_a{}}};",
                pred, r_off, r_off + 1, r_off + 2, r_off + 3
            ));
        }
    };

    let emit_load_b_to_regs = |p: &mut PtxBuf| {
        for i in 0..b_iters {
            let ii = i as usize;
            let r_off = ii * 4;
            let (r0, r1, r2, r3) = (
                format!("%pre_b{}", r_off),
                format!("%pre_b{}", r_off + 1),
                format!("%pre_b{}", r_off + 2),
                format!("%pre_b{}", r_off + 3),
            );
            p.line(&format!("mov.u32 {}, 0;", r0));
            p.line(&format!("mov.u32 {}, 0;", r1));
            p.line(&format!("mov.u32 {}, 0;", r2));
            p.line(&format!("mov.u32 {}, 0;", r3));
            p.line(&format!("setp.lt.u32 %p0, %bl{}, %b_end;", ii));
            p.line(&format!("and.pred %p0, %p0, %p_b_nok{};", ii));
            p.line(&format!(
                "@%p0 ld.global.cs.v4.u32 {{{}, {}, {}, {}}}, [%rd_gb{}];",
                r0, r1, r2, r3, ii
            ));
        }
    };

    let emit_store_b_regs_to_smem = |p: &mut PtxBuf, sb_stg_reg: &str| {
        for i in 0..b_iters {
            let ii = i as usize;
            let r_off = ii * 4;
            p.line(&format!("add.u32 %r0, %r_sb_st{}, {};", ii, sb_stg_reg));
            p.line("cvt.u64.u32 %rd0, %r0;");
            p.line("add.u64 %rd0, %rd_sa_base, %rd0;");
            let pred = if b_iters * local_size > b_u4_total {
                format!("@%p_b_ltid{} ", ii)
            } else {
                String::new()
            };
            p.line(&format!(
                "{}st.shared.v4.u32 [%rd0], {{%pre_b{}, %pre_b{}, %pre_b{}, %pre_b{}}};",
                pred, r_off, r_off + 1, r_off + 2, r_off + 3
            ));
        }
    };

    // cp.async emitters for sm_80+ with L2::evict_last (activations) & L2::evict_first (streaming weights)
    let emit_cp_async_stage = |p: &mut PtxBuf, sa_stg_reg: &str, sb_stg_reg: &str| {
        for i in 0..a_iters {
            let ii = i as usize;
            let skip = p.next_lbl("skip_cpa");
            if a_iters * local_size > a_u4_total {
                p.line(&format!("@!%p_a_ltid{} bra {};", ii, skip));
            }
            p.line(&format!("add.u32 %r0, %r_sa_st{}, {};", ii, sa_stg_reg));
            p.line("cvt.u64.u32 %rd2, %r0;");
            p.line("add.u64 %rd2, %rd_sa_base, %rd2;");
            p.line(&format!("setp.lt.u32 %p0, %ka{}, %K;", ii));
            p.line(&format!("and.pred %p0, %p0, %p_a_row{};", ii));
            p.line("selp.u32 %r8, 16, 0, %p0;");
            p.line(&format!("selp.u64 %rd0, %rd_ga{}, %rd_x, %p0;", ii));
            p.line("cp.async.cg.shared.global.L2::cache_hint [%rd2], [%rd0], 16, %r8, %pol_act;");
            if a_iters * local_size > a_u4_total {
                p.lbl(&skip);
            }
        }
        for i in 0..b_iters {
            let ii = i as usize;
            let skip = p.next_lbl("skip_cpb");
            if b_iters * local_size > b_u4_total {
                p.line(&format!("@!%p_b_ltid{} bra {};", ii, skip));
            }
            p.line(&format!("add.u32 %r0, %r_sb_st{}, {};", ii, sb_stg_reg));
            p.line("cvt.u64.u32 %rd2, %r0;");
            p.line("add.u64 %rd2, %rd_sa_base, %rd2;");
            p.line(&format!("setp.lt.u32 %p0, %bl{}, %b_end;", ii));
            p.line(&format!("and.pred %p0, %p0, %p_b_nok{};", ii));
            p.line("selp.u32 %r13, 16, 0, %p0;");
            p.line(&format!("selp.u64 %rd0, %rd_gb{}, %rd_x, %p0;", ii));
            p.line("cp.async.cg.shared.global.L2::cache_hint [%rd2], [%rd0], 16, %r13, %pol_w;");
            if b_iters * local_size > b_u4_total {
                p.lbl(&skip);
            }
        }
        p.line("cp.async.commit_group;");
    };

    if profile_clocks {
        emit_clk_init(p);
    }
    p.line("mov.u32 %r_sa_stg, 0;");
    p.line("mov.u32 %r_sb_stg, 0;");
    let k_loop_end = p.next_lbl("k_loop_end");
    p.line("setp.ge.u32 %p0, %b_base, %b_end;");
    p.line(&format!("@%p0 bra {};", k_loop_end));
    if is_ampere_plus {
        p.line("createpolicy.fractional.L2::evict_last.b64 %pol_act, 1.0;");
        p.line("createpolicy.fractional.L2::evict_first.b64 %pol_w, 1.0;");
    }

    let clk_family = if is_qkv { 1u32 } else { 0u32 };
    let pre_regs: Vec<String> = (0..(a_iters * 4) as usize)
        .map(|i| format!("%pre_a{}", i))
        .chain((0..(b_iters * 4) as usize).map(|i| format!("%pre_b{}", i)))
        .collect();
    let res_regs: Vec<String> = (0..(n_tiles_acc * 8))
        .map(|i| format!("%res{}", i))
        .collect();
    let sm_frag_regs: Vec<String> = (0..(tm * 4) as usize)
        .map(|a| format!("%afrag{}", a))
        .chain((0..(tn * 4) as usize).map(|b| format!("%bfrag{}", b)))
        .collect();
    let sm_frag_n_regs: Vec<String> = if frag_double_buf {
        (0..(tm * 4) as usize)
            .map(|a| format!("%afrag_n{}", a))
            .chain((0..(tn * 4) as usize).map(|b| format!("%bfrag_n{}", b)))
            .collect()
    } else {
        Vec::new()
    };
    let acc_grid_regs: Vec<String> = (0..(n_tiles_acc * 8))
        .map(|i| format!("%acc{}", i))
        .collect();

    // Prologue load stage 0 (or 0..S-1 for multi-stage cp.async)
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%r_sa_stg");
    }
    if multi_stage_cp {
        p.line("mov.u32 %r_sa_pf, 0;");
        p.line("mov.u32 %r_sb_pf, 0;");
        p.line("mov.u32 %r_pf_b, %b_base;");
        p.line("mov.u32 %r_pf_ahead, 0;");
        emit_cp_async_stage(p, "%r_sa_pf", "%r_sb_pf");
        emit_advance_ring_stage(p, "%r_sa_pf", a_stage_bytes, num_stages * a_stage_bytes);
        emit_advance_ring_stage(p, "%r_sb_pf", b_stage_bytes, num_stages * b_stage_bytes);
        p.line(&format!("add.u32 %r_pf_b, %r_pf_b, {};", bk_blocks));
        for _s in 1..(num_stages - 1) {
            p.line("setp.lt.u32 %p_pf_go, %r_pf_b, %b_end;");
            let pro_sk = p.next_lbl("pro_sk");
            p.line(&format!("@!%p_pf_go bra {};", pro_sk));
            emit_advance_ptrs(p, "%r_pf_b");
            emit_cp_async_stage(p, "%r_sa_pf", "%r_sb_pf");
            emit_advance_ring_stage(p, "%r_sa_pf", a_stage_bytes, num_stages * a_stage_bytes);
            emit_advance_ring_stage(p, "%r_sb_pf", b_stage_bytes, num_stages * b_stage_bytes);
            p.line(&format!("add.u32 %r_pf_b, %r_pf_b, {};", bk_blocks));
            p.line("add.u32 %r_pf_ahead, %r_pf_ahead, 1;");
            p.lbl(&pro_sk);
        }
        emit_wait_group_dyn(p, "%r_pf_ahead", num_stages - 2);
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_gmem");
        }
        p.line("bar.sync 0;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t0", "%clk_t1", "%clk_bar");
        }
    } else if is_ampere_plus {
        emit_cp_async_stage(p, "%r_sa_stg", "%r_sb_stg");
        p.line("cp.async.wait_group 0;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_gmem");
        }
        p.line("bar.sync 0;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t0", "%clk_t1", "%clk_bar");
        }
    } else {
        emit_load_a_to_regs(p, 0);
        emit_load_b_to_regs(p);
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &pre_regs);
            p.line("and.b32 %clk_tmp, %clk_t1, %clk_zero;");
            p.line("add.u32 %r_sa_stg, %r_sa_stg, %clk_tmp;");
        }
        emit_store_a_regs_to_smem(p, "%r_sa_stg", 0);
        emit_store_b_regs_to_smem(p, "%r_sb_stg");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t0", "%clk_t1", "%clk_smem");
        }
        p.line("bar.sync 0;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
        }
    }

    let k_loop = p.next_lbl("k_loop");
    p.lbl(&k_loop);
    p.line(&format!("add.u32 %r25, %b_base, {};", bk_blocks));
    p.line("setp.lt.u32 %p_next, %r25, %b_end;");
    let emit_next_k_pf = |p: &mut PtxBuf| {
        let skip_pf = p.next_lbl("skip_pf");
        p.line(&format!("@!%p_next bra {};", skip_pf));
        p.line(&format!("add.u32 %r26, %b_base, {};", bk_blocks));
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%r26");
        }
        emit_advance_ptrs(p, "%r26");
        if is_ampere_plus {
            emit_cp_async_stage(p, "%r_sa_nstg", "%r_sb_nstg");
        } else {
            emit_load_a_to_regs(p, 0);
            emit_load_b_to_regs(p);
        }
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_gmem");
        }
        p.lbl(&skip_pf);
    };
    if multi_stage_cp {
        let skip_pf = p.next_lbl("skip_pf");
        p.line("setp.lt.u32 %p_pf_go, %r_pf_b, %b_end;");
        p.line(&format!("@!%p_pf_go bra {};", skip_pf));
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%r_pf_b");
        }
        emit_advance_ptrs(p, "%r_pf_b");
        emit_cp_async_stage(p, "%r_sa_pf", "%r_sb_pf");
        emit_advance_ring_stage(p, "%r_sa_pf", a_stage_bytes, num_stages * a_stage_bytes);
        emit_advance_ring_stage(p, "%r_sb_pf", b_stage_bytes, num_stages * b_stage_bytes);
        p.line(&format!("add.u32 %r_pf_b, %r_pf_b, {};", bk_blocks));
        p.line("add.u32 %r_pf_ahead, %r_pf_ahead, 1;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_gmem");
        }
        p.lbl(&skip_pf);
    } else {
        if is_ampere_plus {
            if cfg.double_buffer {
                p.line(&format!("xor.b32 %r_sa_nstg, %r_sa_stg, {};", a_stage_bytes));
                p.line(&format!("xor.b32 %r_sb_nstg, %r_sb_stg, {};", b_stage_bytes));
            } else {
                p.line("mov.u32 %r_sa_nstg, 0;");
                p.line("mov.u32 %r_sb_nstg, 0;");
            }
        }
        emit_next_k_pf(p);
    }

    let emit_ldmatrix_a = |p: &mut PtxBuf, kk: u32, a_pref: &str| {
        p.line("add.u32 %r24, %r_ldma0, %r_sa_stg;");
        if kk > 0 {
            p.line(&format!("xor.b32 %r24, %r24, {};", kk * 32));
        }
        p.line("cvt.u64.u32 %rd0, %r24;");
        p.line("add.u64 %rd0, %rd_sa_base, %rd0;");
        for ti in 0..tm {
            let ao = (ti * 4) as usize;
            let off = ti * 16 * a_stride;
            if off == 0 {
                p.line(&format!(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{}{}, {}{}, {}{}, {}{}}}, [%rd0];",
                    a_pref, ao, a_pref, ao + 1, a_pref, ao + 2, a_pref, ao + 3
                ));
            } else {
                p.line(&format!(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{}{}, {}{}, {}{}, {}{}}}, [%rd0+{}];",
                    a_pref, ao, a_pref, ao + 1, a_pref, ao + 2, a_pref, ao + 3, off
                ));
            }
        }
    };
    let emit_ldmatrix_stage = |p: &mut PtxBuf, kk: u32, a_pref: &str, b_pref: &str| {
        emit_ldmatrix_a(p, kk, a_pref);
        p.line("add.u32 %r25, %r_ldmb0, %r_sb_stg;");
        if kk > 0 {
            p.line(&format!("xor.b32 %r25, %r25, {};", kk * 32));
        }
        p.line("cvt.u64.u32 %rd1, %r25;");
        p.line("add.u64 %rd1, %rd_sa_base, %rd1;");
        for tj in 0..tn {
            let bo = (tj * 4) as usize;
            let off = tj * 16 * b_stride;
            if off == 0 {
                p.line(&format!(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{}{}, {}{}, {}{}, {}{}}}, [%rd1];",
                    b_pref, bo, b_pref, bo + 1, b_pref, bo + 2, b_pref, bo + 3
                ));
            } else {
                p.line(&format!(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{}{}, {}{}, {}{}, {}{}}}, [%rd1+{}];",
                    b_pref, bo, b_pref, bo + 1, b_pref, bo + 2, b_pref, bo + 3, off
                ));
            }
        }
    };

    let emit_flush_math_body = |p: &mut PtxBuf, kk: u32, split_over_mma: bool, fast_row_flush: &str| {
        let done_flush_math = p.next_lbl(&format!("flush_done_{}", kk));
        if split_over_mma {
            if profile_clocks {
                emit_clk_pin_start_u32(p, "%clk_t0", "%r40");
            }
            p.line(&format!("@!%p_g128 bra {};", fast_row_flush));
            for tj in 0..tn {
                let sw_base = (tj * 4) as usize;
                let r_sw0 = 40 + (tj as usize) * 2;
                let r_sw1 = r_sw0 + 1;
                p.line(&format!("mov.b32 {{%h0, %h1}}, %r{}; cvt.f32.f16 %sw{}, %h0; cvt.f32.f16 %sw{}, %h1;", r_sw0, sw_base, sw_base + 1));
                p.line(&format!("mov.b32 {{%h0, %h1}}, %r{}; cvt.f32.f16 %sw{}, %h0; cvt.f32.f16 %sw{}, %h1;", r_sw1, sw_base + 2, sw_base + 3));
            }
        } else if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_gmem");
            emit_clk_pin_start_u32(p, "%clk_t0", "%cur_b");
        }
        for ti in 0..tm {
            let sx0 = format!("%sx{}", ti * 2);
            let sx1 = format!("%sx{}", ti * 2 + 1);
            for tj in 0..tn {
                let sw_base = (tj * 4) as usize;
                let co = ((ti * tn + tj) * 8) as usize;
                for (r_i, acc_base) in [(&sx0, 0usize), (&sx1, 4usize)] {
                    for c in 0..4 {
                        let idx = co + acc_base + c;
                        p.line(&format!("mul.f32 %f0, {}, %sw{};", r_i, sw_base + c));
                        p.line(&format!("cvt.rn.f32.s32 %f1, %acc{};", idx));
                        p.line(&format!("fma.rn.f32 %res{}, %f1, %f0, %res{};", idx, idx));
                        p.line(&format!("mov.s32 %acc{}, 0;", idx));
                    }
                }
            }
        }
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_alu", &res_regs);
        }
        p.line(&format!("bra {};", done_flush_math));

        p.lbl(fast_row_flush);
        if !split_over_mma && profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_gmem");
            emit_clk_pin_start_u32(p, "%clk_t0", "%cur_b");
        }
        for ti in 0..tm {
            let sx0 = format!("%sx{}", ti * 2);
            let sx1 = format!("%sx{}", ti * 2 + 1);
            for tj in 0..tn {
                let co = ((ti * tn + tj) * 8) as usize;
                for (r_i, acc_base) in [(&sx0, 0usize), (&sx1, 4usize)] {
                    for c in 0..4 {
                        let idx = co + acc_base + c;
                        p.line(&format!("cvt.rn.f32.s32 %f1, %acc{};", idx));
                        p.line(&format!("fma.rn.f32 %res{}, %f1, {}, %res{};", idx, r_i, idx));
                        p.line(&format!("mov.s32 %acc{}, 0;", idx));
                    }
                }
            }
        }
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_alu", &res_regs);
        }
        p.lbl(&done_flush_math);
    };

    let emit_flush_scale_loads = |p: &mut PtxBuf, kk: u32, split_over_mma: bool| {
        p.line("and.b32 %r26, %cur_b, 3;");
        p.line("setp.eq.u32 %p_do_flush, %r26, 3;");
        p.line("add.u32 %r27, %cur_b, 1;");
        p.line("setp.ge.u32 %p1, %r27, %b_end;");
        p.line("or.pred %p_do_flush, %p_do_flush, %p1;");
        p.line("or.pred %p_do_flush, %p_do_flush, %p_act_g32;");
        p.line("and.pred %p_do_flush, %p_do_flush, %p_f32_acc;");
        let no_flush_ld = p.next_lbl(&format!("no_fl_ld_{}", kk));
        p.line(&format!("@!%p_do_flush bra {};", no_flush_ld));
        p.line("shr.u32 %w_kg, %cur_b, 2;");
        p.line("selp.u32 %act_g, %cur_b, %w_kg, %p_act_g32;");
        if profile_clocks && !split_over_mma {
            emit_clk_pin_start_u32(p, "%clk_t0", "%w_kg");
        } else if profile_clocks {
            // Ensure `%r40` is initialized before `!p_g128` skips the scale-prefetch loads.
            p.line("mov.u32 %r40, 0;");
        }
        emit_warp_tile_ids(p, warps_n);
        let fast_row_flush = p.next_lbl(&format!("flush_row_{}", kk));
        let after_sc_ld = if split_over_mma {
            p.next_lbl(&format!("fl_scdn_{}", kk))
        } else {
            fast_row_flush.clone()
        };

        // Inline GMEM scale path
        p.line("ld.param.u32 %M, [p_M];");
        p.line("shr.u32 %r36, %K, 7;");
        p.line("shr.u32 %r35, %K, 5;");
        p.line("selp.u32 %r35, %r35, 1, %p_act_g32;");
        p.line("selp.u32 %n_act_grps, %r36, %r35, %p_act_g128;");
        emit_compute_x_sc(p, "%M", "%K", "%rd_x_sc");
        for ti in 0..tm {
            let sx0 = format!("%sx{}", ti * 2);
            let sx1 = format!("%sx{}", ti * 2 + 1);
            p.line(&format!("mov.f32 {}, 0f3F800000;", sx0));
            p.line(&format!("mov.f32 {}, 0f3F800000;", sx1));
            let skip_sx = p.next_lbl(&format!("skip_sx_{}_{}", kk, ti));
            p.line(&format!("@%p_act_row bra {};", skip_sx));
            p.line(&format!("mad.lo.u32 %r28, %warp_m, {}, %m_base;", wm));
            p.line(&format!("add.u32 %r28, %r28, {};", ti * 16));
            p.line("add.u32 %r28, %r28, %grp_id;"); // m0
            p.line("setp.lt.u32 %p1, %r28, %M;");
            p.line(&format!("mov.f32 {}, 0f00000000;", sx0));
            p.line("mad.lo.u32 %r29, %r28, %n_act_grps, %act_g;");
            p.line("mul.wide.u32 %rd0, %r29, 4;");
            p.line("add.u64 %rd0, %rd_x_sc, %rd0;");
            p.line(&format!("@%p1 ld.global.nc.f32 {}, [%rd0];", sx0));
            p.line("add.u32 %r28, %r28, 8;"); // m1
            p.line("setp.lt.u32 %p1, %r28, %M;");
            p.line(&format!("mov.f32 {}, 0f00000000;", sx1));
            p.line("mad.lo.u32 %r29, %r28, %n_act_grps, %act_g;");
            p.line("mul.wide.u32 %rd0, %r29, 4;");
            p.line("add.u64 %rd0, %rd_x_sc, %rd0;");
            p.line(&format!("@%p1 ld.global.nc.f32 {}, [%rd0];", sx1));
            p.lbl(&skip_sx);
        }

        // Fast Row-wise Weight Path (`!p_g128` -> `%sw == 1.0f` deferred to epilogue; skip `%sw` loads & FMULs!)
        p.line(&format!("@!%p_g128 bra {};", after_sc_ld));

        if !is_qkv {
            p.line("ld.param.u64 %rd_w, [p_w_ptr];");
            p.line("ld.param.u32 %N, [p_N];");
        }
        p.line(&format!("mad.lo.u32 %r28, %warp_n, {}, %n_base;", wn));
        p.line("add.u32 %r28, %r28, %t_col_pair;"); // n_lo (even) for tj=0
        for tj in 0..tn {
            let skip_sw = p.next_lbl(&format!("skip_sw_{}_{}", kk, tj));
            if split_over_mma {
                let r_sw0 = format!("%r{}", 40 + (tj as usize) * 2);
                let r_sw1 = format!("%r{}", 40 + (tj as usize) * 2 + 1);
                p.line(&format!("mov.u32 {}, 1006648320;", r_sw0));
                p.line(&format!("mov.u32 {}, 1006648320;", r_sw1));
                if tj > 0 {
                    p.line("add.u32 %r28, %r28, 16;");
                }
                p.line("setp.ge.u32 %p1, %r28, %N;");
                p.line(&format!("@%p1 bra {};", skip_sw));
                p.line("shr.u32 %r29, %r28, 4;"); // nt16
                p.line("and.b32 %r30, %r28, 15;"); // 0,2,4,6
                p.line("mad.lo.u32 %r31, %r29, %r36, %w_kg;");
                p.line("mul.wide.u32 %rd0, %r31, 2080;");
                p.line("add.u64 %rd0, %rd_w, %rd0;");
                p.line("shl.b32 %r32, %r30, 1;");
                p.line("cvt.u64.u32 %rd1, %r32;");
                p.line("add.u64 %rd1, %rd0, %rd1;");
                p.line(&format!("ld.global.nc.u32 {}, [%rd1];", r_sw0));
                p.line("add.u64 %rd1, %rd1, 16;");
                p.line(&format!("ld.global.nc.u32 {}, [%rd1];", r_sw1));
            } else {
                let sw_base = (tj * 4) as usize;
                let (s0, s1, s2, s3) = (
                    format!("%sw{}", sw_base),
                    format!("%sw{}", sw_base + 1),
                    format!("%sw{}", sw_base + 2),
                    format!("%sw{}", sw_base + 3),
                );
                p.line(&format!("mov.f32 {}, 0f3F800000;", s0));
                p.line(&format!("mov.f32 {}, 0f3F800000;", s1));
                p.line(&format!("mov.f32 {}, 0f3F800000;", s2));
                p.line(&format!("mov.f32 {}, 0f3F800000;", s3));
                if tj > 0 {
                    p.line("add.u32 %r28, %r28, 16;");
                }
                p.line("setp.ge.u32 %p1, %r28, %N;");
                p.line(&format!("@%p1 bra {};", skip_sw));
                p.line("shr.u32 %r29, %r28, 4;"); // nt16
                p.line("and.b32 %r30, %r28, 15;"); // 0,2,4,6
                p.line("mad.lo.u32 %r31, %r29, %r36, %w_kg;");
                p.line("mul.wide.u32 %rd0, %r31, 2080;");
                p.line("add.u64 %rd0, %rd_w, %rd0;");
                p.line("shl.b32 %r32, %r30, 1;");
                p.line("cvt.u64.u32 %rd1, %r32;");
                p.line("add.u64 %rd1, %rd0, %rd1;");
                p.line("ld.global.nc.u32 %r33, [%rd1];");
                p.line("mov.b32 {%h0, %h1}, %r33;");
                p.line(&format!("cvt.f32.f16 {}, %h0;", s0));
                p.line(&format!("cvt.f32.f16 {}, %h1;", s1));
                p.line("add.u64 %rd1, %rd1, 16;"); // +8 cols * 2B
                p.line("ld.global.nc.u32 %r33, [%rd1];");
                p.line("mov.b32 {%h0, %h1}, %r33;");
                p.line(&format!("cvt.f32.f16 {}, %h0;", s2));
                p.line(&format!("cvt.f32.f16 {}, %h1;", s3));
            }
            p.lbl(&skip_sw);
        }
        if split_over_mma {
            p.lbl(&after_sc_ld);
            if profile_clocks {
                emit_clk_add_now(p, "%clk_t0", "%clk_t1", "%clk_gmem");
                p.line("mov.u32 %clk_t1, %clk_t0;");
            }
        } else {
            emit_flush_math_body(p, kk, false, &fast_row_flush);
        }
        p.lbl(&no_flush_ld);
    };

    let emit_flush_math_guarded = |p: &mut PtxBuf, kk: u32| {
        let no_flush = p.next_lbl(&format!("no_flush{}", kk));
        let fast_row_flush = p.next_lbl(&format!("flush_row_{}", kk));
        p.line(&format!("@!%p_do_flush bra {};", no_flush));
        emit_flush_math_body(p, kk, true, &fast_row_flush);
        p.lbl(&no_flush);
    };

    if frag_double_buf {
        // Double-buffered ldmatrix.x4 (`kk=0` + `kk=1` pipelined before `kk=0` MMA) with ZERO extra persistent predicates
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%r_sa_stg");
        }
        emit_ldmatrix_stage(p, 0, "%afrag", "%bfrag");
        p.line("add.u32 %cur_b, %b_base, 1;");
        p.line("setp.lt.u32 %p0, %cur_b, %b_end;");
        let skip_ldm1 = p.next_lbl("skip_ldm1");
        p.line(&format!("@!%p0 bra {};", skip_ldm1));
        emit_ldmatrix_stage(p, 1, "%afrag_n", "%bfrag_n");
        p.lbl(&skip_ldm1);
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_smem", &sm_frag_regs);
        }

        // kk=0 MMA + flush
        if scale_prefetch_over_mma {
            p.line("mov.u32 %cur_b, %b_base;");
            emit_flush_scale_loads(p, 0, true);
        }
        emit_mma_16x16x32_grid_ex(p, is_ampere_plus, tm, tn, "%afrag", "%bfrag", "%acc");
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t0", "%clk_t1", "%clk_mma", &acc_grid_regs);
        }
        if scale_prefetch_over_mma {
            emit_flush_math_guarded(p, 0);
        } else {
            p.line("mov.u32 %cur_b, %b_base;");
            emit_flush_scale_loads(p, 0, false);
        }

        // kk=1 MMA (recomputes ephemeral %p0 so no persistent %p_kk1 needed)
        p.line("add.u32 %cur_b, %b_base, 1;");
        p.line("setp.lt.u32 %p0, %cur_b, %b_end;");
        let skip_kk1 = p.next_lbl("skip_kk1");
        p.line(&format!("@!%p0 bra {};", skip_kk1));
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%r_sb_stg");
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_smem", &sm_frag_n_regs);
        }
        if scale_prefetch_over_mma {
            emit_flush_scale_loads(p, 1, true);
        }
        emit_mma_16x16x32_grid_ex(p, is_ampere_plus, tm, tn, "%afrag_n", "%bfrag_n", "%acc");
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t0", "%clk_t1", "%clk_mma", &acc_grid_regs);
        }
        if scale_prefetch_over_mma {
            emit_flush_math_guarded(p, 1);
        } else {
            emit_flush_scale_loads(p, 1, false);
        }
        p.lbl(&skip_kk1);
    } else {
        for kk in 0..bk_blocks {
            p.line(&format!("add.u32 %cur_b, %b_base, {};", kk));
            let skip_kk = p.next_lbl(&format!("skip_kk{}", kk));
            p.line("setp.ge.u32 %p0, %cur_b, %b_end;");
            p.line(&format!("@%p0 bra {};", skip_kk));
            if profile_clocks {
                emit_clk_pin_start_u32(p, "%clk_t0", "%r_sa_stg");
            }
            emit_ldmatrix_stage(p, kk, "%afrag", "%bfrag");
            if profile_clocks {
                emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_smem", &sm_frag_regs);
            }
            if scale_prefetch_over_mma {
                emit_flush_scale_loads(p, kk, true);
            }
            emit_mma_16x16x32_grid(p, is_ampere_plus, tm, tn, "%acc");
            if profile_clocks {
                emit_clk_end_b32(p, "%clk_t0", "%clk_t1", "%clk_mma", &acc_grid_regs);
            }
            if scale_prefetch_over_mma {
                emit_flush_math_guarded(p, kk);
            } else {
                emit_flush_scale_loads(p, kk, false);
            }
            p.lbl(&skip_kk);
        }
    }

    // Store prefetched next tile to SMEM and sync
    let no_next_lbl = p.next_lbl("no_next");
    p.line(&format!("@!%p_next bra {};", no_next_lbl));
    if multi_stage_cp {
        emit_advance_ring_stage(p, "%r_sa_stg", a_stage_bytes, num_stages * a_stage_bytes);
        emit_advance_ring_stage(p, "%r_sb_stg", b_stage_bytes, num_stages * b_stage_bytes);
        p.line("sub.u32 %r_pf_ahead, %r_pf_ahead, 1;");
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%r_sa_stg");
        }
        emit_wait_group_dyn(p, "%r_pf_ahead", num_stages - 2);
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_gmem");
        }
    } else {
        if !is_ampere_plus {
            if cfg.double_buffer {
                p.line(&format!("xor.b32 %r_sa_nstg, %r_sa_stg, {};", a_stage_bytes));
                p.line(&format!("xor.b32 %r_sb_nstg, %r_sb_stg, {};", b_stage_bytes));
            } else {
                p.line("mov.u32 %r_sa_nstg, 0;");
                p.line("mov.u32 %r_sb_nstg, 0;");
            }
        }
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%r_sa_nstg");
        }
        if is_ampere_plus {
            p.line("cp.async.wait_group 0;");
            if profile_clocks {
                emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_gmem");
            }
        } else {
            if profile_clocks {
                emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &pre_regs);
                p.line("and.b32 %clk_tmp, %clk_t1, %clk_zero;");
                p.line("add.u32 %r_sa_nstg, %r_sa_nstg, %clk_tmp;");
            }
            emit_store_a_regs_to_smem(p, "%r_sa_nstg", 0);
            emit_store_b_regs_to_smem(p, "%r_sb_nstg");
            if profile_clocks {
                emit_clk_add_now(p, "%clk_t0", "%clk_t1", "%clk_smem");
            }
        }
        p.line("mov.u32 %r_sa_stg, %r_sa_nstg;");
        p.line("mov.u32 %r_sb_stg, %r_sb_nstg;");
    }
    p.lbl(&no_next_lbl);
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%b_base");
    }
    p.line("bar.sync 0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }
    p.line(&format!("add.u32 %b_base, %b_base, {};", bk_blocks));
    p.line(&format!("@%p_next bra {};", k_loop));

    p.lbl(&k_loop_end);
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%K");
    }
    p.line("ld.param.u32 %M, [p_M];");
    if !is_qkv {
        p.line("ld.param.u32 %N, [p_N];");
    }

    // Load epilogue pointers here so they stay out of k_loop register pressure
    if is_qkv {
        let l_ek = p.next_lbl("ep_qkv_k");
        let l_ev = p.next_lbl("ep_qkv_v");
        let l_ed = p.next_lbl("ep_qkv_done");
        p.line("setp.lt.u32 %p0, %n_tile, %q_tiles;");
        p.line(&format!("@!%p0 bra {};", l_ek));
        p.line("ld.param.u64 %rd_bias, [p_bq_ptr];");
        p.line("ld.param.u64 %rd_out, [p_oq_ptr];");
        p.line(&format!("bra {};", l_ed));
        p.lbl(&l_ek);
        p.line("setp.lt.u32 %p0, %n_tile, %qk_tiles;");
        p.line(&format!("@!%p0 bra {};", l_ev));
        p.line("ld.param.u64 %rd_bias, [p_bk_ptr];");
        p.line("ld.param.u64 %rd_out, [p_ok_ptr];");
        p.line(&format!("bra {};", l_ed));
        p.lbl(&l_ev);
        p.line("ld.param.u64 %rd_bias, [p_bv_ptr];");
        p.line("ld.param.u64 %rd_out, [p_ov_ptr];");
        p.lbl(&l_ed);
    } else {
        p.line("ld.param.u64 %rd_bias, [p_bias_ptr];");
        p.line("ld.param.u64 %rd_out, [p_out_ptr];");
    }
    p.line("setp.ne.u64 %p_bias, %rd_bias, 0;");
    p.line("and.pred %p_bias, %p_bias, %p_not_splitk;");
    let ep_no_sk = p.next_lbl("ep_no_sk");
    p.line(&format!("@!%p_splitk bra {};", ep_no_sk));
    p.line("mov.u32 %slice_id, %ctaid.z;");
    p.line("mul.wide.u32 %rd0, %M, %N;");
    p.line("shl.b64 %rd0, %rd0, 2;");
    p.line("cvt.u64.u32 %rd1, %slice_id;");
    p.line("mul.lo.u64 %rd0, %rd0, %rd1;");
    p.line("add.u64 %rd_out, %rd_out, %rd0;");
    p.lbl(&ep_no_sk);

    // Epilogue: reload W base (if non-QKV) & recompute warp ids so k_loop doesn't hold them live
    emit_warp_tile_ids(p, warps_n);
    emit_compute_x_sc(p, "%M", "%K", "%rd_x_sc");
    if !is_qkv {
        p.line("ld.param.u64 %rd_w, [p_w_ptr];");
    }
    p.line("mad.lo.u32 %r10, %K, 16, 64;"); // GpuTcI8Row tile stride
    for tj in 0..tn {
        p.line(&format!("mad.lo.u32 %r28, %warp_n, {}, %n_base;", wn));
        p.line(&format!("add.u32 %r28, %r28, {};", tj * 16));
        p.line("add.u32 %r28, %r28, %t_col_pair;"); // n_lo (even)
        let skip_tj = p.next_lbl(&format!("ep_skip_tj{}", tj));
        p.line("setp.ge.u32 %p0, %r28, %N;");
        p.line(&format!("@%p0 bra {};", skip_tj));

        p.line("mov.f32 %sw0, 0f3F800000;");
        p.line("mov.f32 %sw1, 0f3F800000;");
        p.line("mov.f32 %sw2, 0f3F800000;");
        p.line("mov.f32 %sw3, 0f3F800000;");
        let skip_ep_sw = p.next_lbl(&format!("ep_skip_sw{}", tj));
        p.line(&format!("@%p_g128 bra {};", skip_ep_sw));
        p.line("shr.u32 %r29, %r28, 4;"); // nt16
        p.line("and.b32 %r30, %r28, 15;"); // 0,2,4,6
        p.line("mad.wide.u32 %rd0, %r29, %r10, %rd_w;");
        p.line("shl.b32 %r31, %r30, 2;");
        p.line("cvt.u64.u32 %rd1, %r31;");
        p.line("add.u64 %rd1, %rd0, %rd1;");
        p.line("ld.global.nc.v2.f32 {%sw0, %sw1}, [%rd1];");
        p.line("add.u64 %rd1, %rd1, 32;");
        p.line("ld.global.nc.v2.f32 {%sw2, %sw3}, [%rd1];");
        p.lbl(&skip_ep_sw);

        p.line("and.b32 %r30, %N, 1; setp.eq.u32 %p5, %r30, 0;");
        p.line("add.u32 %r30, %r28, 1; setp.lt.u32 %p2, %r30, %N;");
        p.line("add.u32 %r30, %r28, 8; setp.lt.u32 %p3, %r30, %N;");
        p.line("add.u32 %r30, %r28, 9; setp.lt.u32 %p6, %r30, %N;");
        p.line("and.pred %p4, %p5, %p6;");

        p.line("mov.f32 %sw4, 0f00000000;"); // bias0..3 in sw4..sw7
        p.line("mov.f32 %sw5, 0f00000000;");
        p.line("mov.f32 %sw6, 0f00000000;");
        p.line("mov.f32 %sw7, 0f00000000;");
        let skip_ep_b = p.next_lbl(&format!("ep_skip_b{}", tj));
        p.line(&format!("@!%p_bias bra {};", skip_ep_b));
        p.line("mul.wide.u32 %rd0, %r28, 4;");
        p.line("add.u64 %rd0, %rd_bias, %rd0;");
        let b_lo_sc = p.next_lbl(&format!("ep_blosc{}", tj));
        let b_hi_ck = p.next_lbl(&format!("ep_bhick{}", tj));
        p.line(&format!("@!%p2 bra {};", b_lo_sc));
        p.line("ld.global.nc.v2.f32 {%sw4, %sw5}, [%rd0];");
        p.line(&format!("bra {};", b_hi_ck));
        p.lbl(&b_lo_sc);
        p.line("ld.global.nc.f32 %sw4, [%rd0];");
        p.lbl(&b_hi_ck);
        let b_hi_sc = p.next_lbl(&format!("ep_bhisc{}", tj));
        p.line(&format!("@!%p6 bra {};", b_hi_sc));
        p.line("add.u64 %rd0, %rd0, 32;");
        p.line("ld.global.nc.v2.f32 {%sw6, %sw7}, [%rd0];");
        p.line(&format!("bra {};", skip_ep_b));
        p.lbl(&b_hi_sc);
        p.line("@%p3 ld.global.nc.f32 %sw6, [%rd0+32];");
        p.lbl(&skip_ep_b);

        for ti in 0..tm {
            let co = ((ti * tn + tj) * 8) as usize;
            p.line(&format!("mad.lo.u32 %r29, %warp_m, {}, %m_base;", wm));
            p.line(&format!("add.u32 %r29, %r29, {};", ti * 16));
            p.line("add.u32 %r29, %r29, %grp_id;"); // m0
            for (row_idx, (row_add, base_k)) in [(0usize, 0usize), (8usize, 4usize)].into_iter().enumerate() {
                if row_add > 0 {
                    p.line("add.u32 %r29, %r29, 8;");
                }
                let skip_row = p.next_lbl(&format!("ep_skip_r_{}_{}_{}", tj, ti, row_idx));
                p.line("setp.ge.u32 %p1, %r29, %M;");
                p.line(&format!("@%p1 bra {};", skip_row));

                p.line("mov.f32 %f0, 0f3F800000;"); // xr
                let skip_xr = p.next_lbl(&format!("ep_skip_xr_{}_{}_{}", tj, ti, row_idx));
                p.line(&format!("@!%p_act_row bra {};", skip_xr));
                p.line("mul.wide.u32 %rd0, %r29, 4;");
                p.line("add.u64 %rd0, %rd_x_sc, %rd0;");
                p.line("ld.global.nc.f32 %f0, [%rd0];");
                p.lbl(&skip_xr);

                // Combine val0..val3
                for c_sub in 0..4 {
                    let s_reg = format!("%f{}", 1 + c_sub);
                    let r_reg = format!("%res{}", co + base_k + c_sub);
                    let a_reg = format!("%acc{}", co + base_k + c_sub);
                    let sw_reg = format!("%sw{}", c_sub);
                    let b_reg = format!("%sw{}", 4 + c_sub);
                    p.line(&format!("cvt.rn.f32.s32 %f8, {};", a_reg));
                    p.line(&format!("selp.f32 {}, {}, %f8, %p_f32_acc;", s_reg, r_reg));
                    p.line(&format!("mul.f32 %f9, {}, %f0;", sw_reg));
                    p.line(&format!("fma.rn.f32 {}, {}, %f9, {};", s_reg, s_reg, b_reg));
                }

                // Store [m_row, n_lo..+1] and [m_row, n_lo+8..+9] as v2.f32 when 8B-aligned & in bounds,
                // else guarded scalar f32 stores for N % 16 != 0 tails.
                p.line("mad.wide.u32 %rd0, %r29, %N, 0;");
                p.line("cvt.u64.u32 %rd1, %r28;");
                p.line("add.u64 %rd0, %rd0, %rd1;");
                p.line("shl.b64 %rd0, %rd0, 2;");
                p.line("add.u64 %rd0, %rd_out, %rd0;");
                let slow_st = p.next_lbl(&format!("ep_slowst_{}_{}_{}", tj, ti, row_idx));
                p.line(&format!("@!%p4 bra {};", slow_st));
                let no_res0 = p.next_lbl(&format!("ep_nr0_{}_{}_{}", tj, ti, row_idx));
                p.line(&format!("@!%p_add_res bra {};", no_res0));
                p.line("ld.global.v2.f32 {%f8, %f9}, [%rd0];");
                p.line("add.f32 %f1, %f1, %f8;");
                p.line("add.f32 %f2, %f2, %f9;");
                p.line("ld.global.v2.f32 {%f8, %f9}, [%rd0+32];");
                p.line("add.f32 %f3, %f3, %f8;");
                p.line("add.f32 %f4, %f4, %f9;");
                p.lbl(&no_res0);
                p.line("st.global.v2.f32 [%rd0], {%f1, %f2};");
                p.line("st.global.v2.f32 [%rd0+32], {%f3, %f4};");
                p.line(&format!("bra {};", skip_row));

                p.lbl(&slow_st);
                let no_res_sc = p.next_lbl(&format!("ep_nrsc_{}_{}_{}", tj, ti, row_idx));
                p.line(&format!("@!%p_add_res bra {};", no_res_sc));
                p.line("ld.global.f32 %f8, [%rd0]; add.f32 %f1, %f1, %f8;");
                p.line("@%p2 ld.global.f32 %f8, [%rd0+4]; @%p2 add.f32 %f2, %f2, %f8;");
                p.line("@%p3 ld.global.f32 %f8, [%rd0+32]; @%p3 add.f32 %f3, %f3, %f8;");
                p.line("@%p6 ld.global.f32 %f8, [%rd0+36]; @%p6 add.f32 %f4, %f4, %f8;");
                p.lbl(&no_res_sc);
                p.line("st.global.f32 [%rd0], %f1;");
                p.line("@%p2 st.global.f32 [%rd0+4], %f2;");
                p.line("@%p3 st.global.f32 [%rd0+32], %f3;");
                p.line("@%p6 st.global.f32 [%rd0+36], %f4;");
                p.lbl(&skip_row);
            }
        }
        p.lbl(&skip_tj);
    }

    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
        emit_clk_flush(p, clk_family);
    }

    p.lbl(&exit_lbl);
    p.line("ret;");
    p.raw("}\n");
}

/// Emits PTX for `gemm_gate_up_swiglu_i8_tc_{m32,m64}` (`FfnGateUpTwin` / `GpuTcI8Group128` / `GpuTcI8Row`).
pub(super) fn emit_gemm_gate_up_swiglu_i8_tc(
    p: &mut PtxBuf,
    cfg: GemmTileConfig,
    arch: &CudaArchProfile,
    profile_clocks: bool,
) {
    emit_gemm_gate_up_swiglu_i8_tc_impl(p, cfg, arch, profile_clocks, false);
}

pub(super) fn emit_gemm_gate_up_swiglu_i8_tc_streamk(
    p: &mut PtxBuf,
    cfg: GemmTileConfig,
    arch: &CudaArchProfile,
    profile_clocks: bool,
) {
    emit_gemm_gate_up_swiglu_i8_tc_impl(p, cfg, arch, profile_clocks, true);
}

pub(super) fn emit_gemm_gate_up_swiglu_i8_tc_impl(
    p: &mut PtxBuf,
    cfg: GemmTileConfig,
    arch: &CudaArchProfile,
    profile_clocks: bool,
    is_streamk: bool,
) {
    let is_ampere_plus = arch.is_ampere_plus();
    let bm = cfg.bm;
    let bn = cfg.bn;
    let bk = cfg.bk;
    let warps_m = cfg.warps_m;
    let warps_n = cfg.warps_n;
    let local_size = warps_m * warps_n * 32;
    let wm = bm / warps_m;
    let wn = bn / warps_n;
    let tm = wm / 16;
    let tn = wn / 16;
    let bk_blocks = bk / 32;
    let bk_u4 = bk / 16;
    let a_stride = bk;
    let b_stride = bk;
    let a_stage_bytes = bm * a_stride;
    let b_stage_bytes = bn * b_stride;
    let a_u4_total = bm * bk_u4;
    let b_u4_total = (bn / 16) * bk_blocks * 32;
    let b2_u4_total = b_u4_total * 2;
    let a_iters = a_u4_total.div_ceil(local_size);
    let b2_iters = b2_u4_total.div_ceil(local_size);
    let dual_b_sym = b2_iters == 2 && local_size == b_u4_total;
    let b_state_iters = if dual_b_sym { 1 } else { b2_iters };
    let num_stages = gemm_tc_stages_for_profile(&cfg, arch, true);
    let multi_stage_cp = is_ampere_plus && num_stages >= 3;
    let decouple_ldg_after_ldsm0 =
        !is_ampere_plus && !multi_stage_cp && cfg.bm == 64 && cfg.bn == 64 && !is_streamk;
    let grp_cap = compute_swizzle_grp_cap(arch, bm, bn, true);
    let n_tiles_acc = (tm * tn) as usize;
    let smem_a_bytes = (num_stages * a_stage_bytes).max(bm * warps_n * 4);

    p.raw(&format!(".visible .entry {}(", cfg.name));
    p.raw("    .param .u64 p_wg_ptr,");
    p.raw("    .param .u64 p_wu_ptr,");
    p.raw("    .param .u64 p_x_i8_ptr,");
    p.raw("    .param .u64 p_out_f32_ptr,");
    p.raw("    .param .u64 p_out_q8_ptr,");
    p.raw("    .param .u32 p_M,");
    p.raw("    .param .u32 p_N,");
    p.raw("    .param .u32 p_K,");
    if is_streamk {
        p.raw("    .param .u32 p_flags,");
        p.raw("    .param .u64 p_part_ptr,");
        p.raw("    .param .u32 p_dp_tiles,");
        if profile_clocks {
            p.raw("    .param .u32 p_sk_ctas,");
            p.raw("    .param .u64 p_clock_prof_ptr");
        } else {
            p.raw("    .param .u32 p_sk_ctas");
        }
    } else if profile_clocks {
        p.raw("    .param .u32 p_flags,");
        p.raw("    .param .u64 p_clock_prof_ptr");
    } else {
        p.raw("    .param .u32 p_flags");
    }
    p.raw(")");
    if cfg.bm == 32 && cfg.bn == 64 && !is_streamk {
        p.raw(".maxnreg 80");
    }
    p.raw("{");
    let smem_b_bytes = num_stages * b_stage_bytes;
    let smem_bg_off = smem_a_bytes;
    let smem_bu_off = smem_a_bytes + smem_b_bytes;
    let total_smem_bytes = smem_a_bytes + 2 * smem_b_bytes;
    let use_dyn_smem = total_smem_bytes > 49152;
    if !use_dyn_smem {
        p.line(&format!(".shared .align 16 .b8 smem[{}];", total_smem_bytes));
    }
    if is_streamk && profile_clocks && local_size >= 512 {
        p.line(".shared .align 4 .u32 smem_sk_meta[4];");
    }

    p.line(".reg .pred %p<18>;");
    p.line(".reg .pred %p_wi8, %p_wf32, %p_tanh, %p_fwht, %p_g128, %p_twin, %p_g128_any;");
    p.line(".reg .pred %p_act_row, %p_act_g128, %p_act_g32, %p_f32_acc, %p_out_g32, %p_out_g128, %p_next, %p_splitk, %p_not_splitk, %p_do_flush;");
    if multi_stage_cp {
        p.line(".reg .pred %p_pf_go;");
        p.line(".reg .u32 %r_sa_pf, %r_sb_pf, %r_pf_b, %r_pf_ahead;");
    }
    p.line(&format!(".reg .pred %p_a_row<{}>, %p_b_nok<{}>;", a_iters.max(1), b_state_iters.max(1)));
    if a_iters * local_size > a_u4_total {
        p.line(&format!(".reg .pred %p_a_ltid<{}>;", a_iters.max(1)));
    }
    if b2_iters * local_size > b2_u4_total {
        p.line(&format!(".reg .pred %p_b_ltid<{}>;", b2_iters.max(1)));
    }
    p.line(".reg .u32 %ltid, %cta_x, %cta_y, %m_tiles, %n_tiles, %wg_lin, %grp_m, %tpg, %grp_idx;");
    p.line(".reg .u32 %first_m, %rem_m, %cur_grp_m, %in_grp, %m_tile_off, %m_tile, %n_tile;");
    p.line(".reg .u32 %m_base, %n_base, %warp_id, %lane, %warp_m, %warp_n, %grp_id, %t_in_grp, %t_col_pair;");
    p.line(".reg .u32 %M, %N, %K, %flags, %n_blocks, %total_n16, %nt16_base, %n_act_grps, %n_k_grps_w;");
    p.line(".reg .u32 %r_sa_stg, %r_sb_stg, %r_sa_nstg, %r_sb_nstg, %b_base, %b_end, %split_k, %slice_id, %n_super, %next_b, %cur_b, %act_g, %w_kg;");
    p.line(&format!(".reg .u32 %ka<{}>, %bl<{}>, %r_sa_st<{}>, %r_sb_st<{}>;", a_iters.max(1), b_state_iters.max(1), a_iters.max(1), b_state_iters.max(1)));
    p.line(".reg .u32 %r_ldma0, %r_ldmb0;");
    p.line(".reg .u32 %r<48>;");
    p.line(".reg .b16 %h<8>;");
    p.line(".reg .u64 %rd_wg, %rd_wu, %rd_b_up_off, %rd_x, %rd_of32, %rd_oq8, %rd_x_sc, %rd_out_sc;");
    p.line(".reg .u64 %rd_sa_base, %rd_step_wrap, %rd<16>;");
    if is_ampere_plus {
        p.line(".reg .b64 %pol_act, %pol_w;");
    }
    p.line(&format!(".reg .u64 %rd_ga<{}>, %rd_gb<{}>;", a_iters.max(1), b_state_iters.max(1)));
    let acc_cnt = (n_tiles_acc * 8).max(8);
    p.line(&format!(".reg .s32 %accg<{}>, %accu<{}>;", acc_cnt, acc_cnt));
    p.line(&format!(".reg .f32 %resg<{}>, %resu<{}>;", acc_cnt, acc_cnt));
    p.line(&format!(
        ".reg .f32 %sx<{}>, %swg<{}>, %swu<{}>, %f<16>;",
        (tm * 2).max(2),
        (tn * 4).max(4),
        (tn * 4).max(4)
    ));
    p.line(&format!(
        ".reg .b32 %afrag<{}>, %bgfrag<{}>, %bufrag<{}>;",
        (tm * 4).max(4),
        (tn * 4).max(4),
        (tn * 4).max(4)
    ));
    p.line(&format!(".reg .u32 %pre_a<{}>;", (a_iters * 4).max(4)));
    p.line(&format!(".reg .u32 %pre_b<{}>;", (b2_iters * 4).max(4)));
    if profile_clocks {
        emit_clk_decls(p);
    }

    if !is_streamk {
        p.line("ld.param.u64 %rd_wg, [p_wg_ptr];");
        p.line("ld.param.u64 %rd_wu, [p_wu_ptr];");
        p.line("ld.param.u64 %rd_x, [p_x_i8_ptr];");
    }
    p.line("ld.param.u32 %M, [p_M];");
    p.line("ld.param.u32 %N, [p_N];");
    p.line("ld.param.u32 %K, [p_K];");
    p.line("ld.param.u32 %flags, [p_flags];");

    let exit_lbl = p.next_lbl("exit");
    let sk_tile_loop = p.next_lbl("sk_gu_tile_loop");
    let sk_tile_next = p.next_lbl("sk_gu_tile_next");
    if is_streamk {
        p.line("mov.u32 %cta_x, %ctaid.x;");
        p.line("mov.u32 %cta_y, 0;");
        p.line(&format!("add.u32 %m_tiles, %M, {};", bm - 1));
        p.line(&format!("div.u32 %m_tiles, %m_tiles, {};", bm));
        p.line(&format!("add.u32 %n_tiles, %N, {};", bn - 1));
        p.line(&format!("div.u32 %n_tiles, %n_tiles, {};", bn));
    } else {
        emit_cta_swizzle_and_ids(p, bm, bn, warps_n, "%M", "%N", &exit_lbl, grp_cap);
        // Flags (epilogue-only flags wi8/wf32/tanh/out_g32/out_g128 deferred to k_loop_end to keep <=7 predicates live in k_loop)
        p.line("and.b32 %r0, %flags, 64;");
        p.line("setp.ne.u32 %p_g128, %r0, 0;");
        p.line("and.b32 %r0, %flags, 128;");
        p.line("setp.ne.u32 %p_twin, %r0, 0;");
        p.line("or.pred %p_g128_any, %p_g128, %p_twin;");
        p.line("and.b32 %r0, %flags, 256;");
        p.line("setp.ne.u32 %p_act_row, %r0, 0;");
        p.line("and.b32 %r0, %flags, 1024;");
        p.line("setp.ne.u32 %p_act_g32, %r0, 0;");

        p.line("and.b32 %r0, %K, 127;");
        p.line("setp.eq.u32 %p0, %r0, 0;");
        p.line("not.pred %p1, %p_act_row;");
        p.line("not.pred %p2, %p_act_g32;");
        p.line("and.pred %p_act_g128, %p1, %p2;");
        p.line("and.pred %p_act_g128, %p_act_g128, %p0;");
        p.line("not.pred %p3, %p_act_g128;");
        p.line("and.pred %p_act_g32, %p1, %p3;");
        p.line("or.pred %p_f32_acc, %p1, %p_g128_any;");

        p.line("shr.u32 %n_blocks, %K, 5;");
        p.line("add.u32 %total_n16, %N, 15;");
    p.line("shr.u32 %total_n16, %total_n16, 4;");
        p.line("shr.u32 %n_k_grps_w, %K, 7;");
    }

    if is_streamk {
        p.line("shr.u32 %n_blocks, %K, 5;");
        p.line("add.u32 %r0, %n_blocks, 3;");
        p.line("shr.u32 %r14, %r0, 2;"); // local n_super
        p.line("mul.lo.u32 %r6, %m_tiles, %n_tiles;");
        p.line("setp.eq.u32 %p0, %r6, 0;");
        p.line("setp.eq.u32 %p1, %r14, 0;");
        p.line("or.pred %p0, %p0, %p1;");
        p.line(&format!("@%p0 bra {};", exit_lbl));
        p.line("ld.param.u32 %r0, [p_dp_tiles];");
        p.line("ld.param.u32 %r1, [p_sk_ctas];");
        p.line("setp.lt.u32 %p0, %cta_x, %r0;");
        let sk_init_sk = p.next_lbl("sk_gu_init_sk");
        let sk_init_done = p.next_lbl("sk_gu_init_done");
        p.line(&format!("@!%p0 bra {};", sk_init_sk));
        p.line("add.u32 %r5, %cta_x, 1;");
        p.line("shl.b32 %r5, %r5, 16;");
        p.line("or.b32 %split_k, %r5, %cta_x;"); // (tile_end << 16) | tile_idx
        p.line(&format!("bra {};", sk_init_done));
        p.lbl(&sk_init_sk);
        p.line("setp.eq.u32 %p0, %r1, 0;");
        p.line("sub.u32 %r2, %cta_x, %r0;");
        p.line("setp.ge.u32 %p1, %r2, %r1;");
        p.line("or.pred %p0, %p0, %p1;");
        p.line("setp.ge.u32 %p1, %r0, %r6;");
        p.line("or.pred %p0, %p0, %p1;");
        p.line(&format!("@%p0 bra {};", exit_lbl));
        p.line("sub.u32 %r3, %r6, %r0;");
        p.line("mul.wide.u32 %rd0, %r3, %r14;");
        p.line("cvt.u64.u32 %rd1, %r2;");
        p.line("cvt.u64.u32 %rd2, %r1;");
        p.line("mul.lo.u64 %rd3, %rd1, %rd0; div.u64 %rd3, %rd3, %rd2; cvt.u32.u64 %r4, %rd3;");
        p.line("add.u64 %rd1, %rd1, 1; mul.lo.u64 %rd3, %rd1, %rd0; div.u64 %rd3, %rd3, %rd2; cvt.u32.u64 %r5, %rd3;");
        p.line("setp.ge.u32 %p0, %r4, %r5;");
        p.line(&format!("@%p0 bra {};", exit_lbl));
        p.line("div.u32 %r7, %r4, %r14;");
        p.line("sub.u32 %r8, %r5, 1; div.u32 %r8, %r8, %r14; add.u32 %r8, %r8, 1;");
        p.line("add.u32 %r7, %r0, %r7;"); // tile_idx
        p.line("add.u32 %r8, %r0, %r8;"); // tile_end
        p.line("shl.b32 %r8, %r8, 16;");
        p.line("or.b32 %split_k, %r8, %r7;");
        p.lbl(&sk_init_done);
        if use_dyn_smem {
            p.line("mov.u64 %rd_sa_base, smem_dyn;");
        } else {
            p.line("mov.u64 %rd_sa_base, smem;");
        }
        p.lbl(&sk_tile_loop);
        p.line("ld.param.u32 %M, [p_M];");
        p.line("ld.param.u32 %N, [p_N];");
        p.line("ld.param.u32 %K, [p_K];");
        p.line("ld.param.u32 %flags, [p_flags];");
        p.line("and.b32 %r0, %flags, 64; setp.ne.u32 %p_g128, %r0, 0;");
        p.line("and.b32 %r0, %flags, 128; setp.ne.u32 %p_twin, %r0, 0;");
        p.line("or.pred %p_g128_any, %p_g128, %p_twin;");
        p.line("and.b32 %r0, %flags, 256; setp.ne.u32 %p_act_row, %r0, 0;");
        p.line("and.b32 %r0, %flags, 1024; setp.ne.u32 %p_act_g32, %r0, 0;");
        p.line("and.b32 %r0, %K, 127; setp.eq.u32 %p0, %r0, 0;");
        p.line("not.pred %p1, %p_act_row; not.pred %p2, %p_act_g32;");
        p.line("and.pred %p_act_g128, %p1, %p2; and.pred %p_act_g128, %p_act_g128, %p0;");
        p.line("not.pred %p3, %p_act_g128; and.pred %p_act_g32, %p1, %p3;");
        p.line("or.pred %p_f32_acc, %p1, %p_g128_any;");
        p.line("shr.u32 %n_blocks, %K, 5;");
        p.line("add.u32 %total_n16, %N, 15;");
    p.line("shr.u32 %total_n16, %total_n16, 4;");
        p.line("shr.u32 %n_k_grps_w, %K, 7;");
        p.line(&format!("add.u32 %m_tiles, %M, {};", bm - 1));
        p.line(&format!("div.u32 %m_tiles, %m_tiles, {};", bm));
        p.line(&format!("add.u32 %n_tiles, %N, {};", bn - 1));
        p.line(&format!("div.u32 %n_tiles, %n_tiles, {};", bn));
        p.line("and.b32 %wg_lin, %split_k, 65535;");
        emit_decode_wg_lin(p, bm, bn, "%M", "%N", &sk_tile_next, grp_cap);
        p.line("shr.u32 %nt16_base, %n_base, 4;");
        let sk_rng_done = p.next_lbl("sk_gu_rng_done");
        p.line("ld.param.u32 %r0, [p_dp_tiles];");
        p.line("mov.u32 %cta_x, %ctaid.x;");
        p.line("setp.lt.u32 %p0, %cta_x, %r0;");
        p.line("@%p0 mov.u32 %b_base, 0;");
        p.line("@%p0 mov.u32 %b_end, %n_blocks;");
        p.line("@%p0 setp.ne.u32 %p_splitk, %M, %M;");
        p.line(&format!("@%p0 bra {};", sk_rng_done));
        p.line("add.u32 %r14, %n_blocks, 3;");
        p.line("shr.u32 %r14, %r14, 2;"); // local n_super
        p.line("mul.lo.u32 %r6, %m_tiles, %n_tiles;");
        p.line("ld.param.u32 %r1, [p_sk_ctas];");
        p.line("sub.u32 %r2, %cta_x, %r0;"); // sk_cta
        p.line("sub.u32 %r3, %r6, %r0;"); // sk_tiles
        p.line("mul.wide.u32 %rd0, %r3, %r14;");
        p.line("cvt.u64.u32 %rd1, %r2;");
        p.line("cvt.u64.u32 %rd2, %r1;");
        p.line("mul.lo.u64 %rd3, %rd1, %rd0; div.u64 %rd3, %rd3, %rd2; cvt.u32.u64 %r4, %rd3;"); // unit_start
        p.line("add.u64 %rd1, %rd1, 1; mul.lo.u64 %rd3, %rd1, %rd0; div.u64 %rd3, %rd3, %rd2; cvt.u32.u64 %r5, %rd3;"); // unit_end
        p.line("sub.u32 %r6, %wg_lin, %r0;"); // rel_tile
        p.line("mul.lo.u32 %r7, %r6, %r14;"); // t_u0
        p.line("add.u32 %r8, %r7, %r14;"); // t_u1
        p.line("max.u32 %r9, %r4, %r7;");
        p.line("min.u32 %r10, %r5, %r8;");
        p.line("sub.u32 %r9, %r9, %r7;"); // s_start
        p.line("sub.u32 %r10, %r10, %r7;"); // s_end
        p.line("shl.b32 %b_base, %r9, 2;");
        p.line("shl.b32 %r11, %r10, 2;");
        p.line("min.u32 %b_end, %r11, %n_blocks;");
        p.line("setp.gt.u32 %p0, %r9, 0;");
        p.line("setp.lt.u32 %p1, %r10, %r14;");
        p.line("or.pred %p_splitk, %p0, %p1;");
        p.line("shl.b32 %r12, %r2, 1;");
        p.line("add.u32 %r13, %r12, 1;");
        p.line("selp.u32 %slice_id, %r12, %r13, %p0;");
        p.lbl(&sk_rng_done);
        p.line("mov.u32 %ltid, %tid.x;");
        emit_warp_tile_ids(p, warps_n);
        p.line("ld.param.u64 %rd_wg, [p_wg_ptr];");
        p.line("ld.param.u64 %rd_wu, [p_wu_ptr];");
        p.line("ld.param.u64 %rd_x, [p_x_i8_ptr];");
    } else {
        p.line("shr.u32 %nt16_base, %n_base, 4;");
        // Deterministic Split-K along 128-element super-tiles (%nctaid.z > 1)
        p.line("mov.u32 %split_k, %nctaid.z;");
        p.line("setp.gt.u32 %p_splitk, %split_k, 1;");
        p.line("mov.u32 %b_base, 0;");
        p.line("mov.u32 %b_end, %n_blocks;");
        let sk_gu_skip = p.next_lbl("sk_gu_skip");
        p.line(&format!("@!%p_splitk bra {};", sk_gu_skip));
        p.line("mov.u32 %slice_id, %ctaid.z;");
        p.line("add.u32 %r0, %n_blocks, 3;");
        p.line("shr.u32 %n_super, %r0, 2;");
        p.line("mul.lo.u32 %r0, %slice_id, %n_super;");
        p.line("div.u32 %b_base, %r0, %split_k;");
        p.line("shl.b32 %b_base, %b_base, 2;");
        p.line("add.u32 %r1, %slice_id, 1;");
        p.line("mul.lo.u32 %r1, %r1, %n_super;");
        p.line("div.u32 %b_end, %r1, %split_k;");
        p.line("shl.b32 %b_end, %b_end, 2;");
        p.line("min.u32 %b_end, %b_end, %n_blocks;");
        p.lbl(&sk_gu_skip);
        if use_dyn_smem {
            p.line("mov.u64 %rd_sa_base, smem_dyn;");
        } else {
            p.line("mov.u64 %rd_sa_base, smem;");
        }
    }
    let norm_step_b = bk_blocks * 512;
    let wrap_step_g128 = 2080 - (4 - bk_blocks) * 512;
    let wrap_step_twin = 4160 - (4 - bk_blocks) * 512;
    let bk_u4_shift = bk_u4.trailing_zeros();

    for idx in 0..(n_tiles_acc * 8) {
        p.line(&format!("mov.s32 %accg{}, 0;", idx));
        p.line(&format!("mov.s32 %accu{}, 0;", idx));
        p.line(&format!("mov.f32 %resg{}, 0f00000000;", idx));
        p.line(&format!("mov.f32 %resu{}, 0f00000000;", idx));
    }

    // Precompute loop-invariant GMEM/SMEM/ldmatrix offsets BEFORE k_loop

    for i in 0..a_iters {
        let ii = i as usize;
        p.line(&format!("add.u32 %r0, %ltid, {};", i * local_size));
        if a_iters * local_size > a_u4_total {
            p.line(&format!("setp.lt.u32 %p_a_ltid{}, %r0, {};", ii, a_u4_total));
        }
        p.line(&format!("shr.u32 %r1, %r0, {};", bk_u4_shift));
        p.line(&format!("and.b32 %r2, %r0, {};", bk_u4 - 1));
        p.line("add.u32 %r3, %m_base, %r1;");
        p.line(&format!("setp.lt.u32 %p_a_row{}, %r3, %M;", ii));
        if a_iters * local_size > a_u4_total {
            p.line(&format!("and.pred %p_a_row{}, %p_a_row{}, %p_a_ltid{};", ii, ii, ii));
        }
        p.line("shl.b32 %r4, %r2, 4;");
        p.line("shl.b32 %r5, %b_base, 5;");
        p.line(&format!("add.u32 %ka{}, %r4, %r5;", ii));
        p.line("mad.wide.u32 %rd0, %r3, %K, %rd_x;");
        p.line(&format!("cvt.u64.u32 %rd1, %ka{};", ii));
        p.line(&format!("add.u64 %rd_ga{}, %rd0, %rd1;", ii));
        p.line(&format!("mul.lo.u32 %r3, %r1, {};", a_stride));
        emit_xor_swizzle_k16(p, bk, "%r1", "%r4", "%r5", "%r7");
        p.line(&format!("add.u32 %r_sa_st{}, %r3, %r4;", ii));
    }

    p.line("mad.lo.u32 %r10, %K, 16, 64;");
    p.line("sub.u64 %rd0, %rd_wu, %rd_wg;");
    p.line("and.pred %p0, %p_g128_any, %p_twin;");
    p.line("selp.u64 %rd_b_up_off, 2080, %rd0, %p0;");
    for i in 0..b_state_iters {
        let ii = i as usize;
        p.line(&format!("add.u32 %r0, %ltid, {};", i * local_size));
        if b2_iters * local_size > b2_u4_total {
            p.line(&format!("setp.lt.u32 %p_b_ltid{}, %r0, {};", ii, b2_u4_total));
        }
        p.line(&format!("setp.ge.u32 %p2, %r0, {};", b_u4_total)); // is_up (loop invariant)
        p.line(&format!("sub.u32 %r11, %r0, {};", b_u4_total));
        p.line("selp.u32 %r0, %r11, %r0, %p2;");

        p.line("and.b32 %r1, %r0, 1;");
        p.line("shr.u32 %r2, %r0, 1;");
        p.line("and.b32 %r2, %r2, 15;");
        p.line("shr.u32 %r3, %r0, 5;");
        if bk_blocks.is_power_of_two() {
            p.line(&format!("shr.u32 %r12, %r3, {};", bk_blocks.trailing_zeros())); // nt_local
            p.line(&format!("and.b32 %r5, %r3, {};", bk_blocks - 1)); // bk_off
        } else {
            p.line(&format!("div.u32 %r12, %r3, {};", bk_blocks));
            p.line(&format!("rem.u32 %r5, %r3, {};", bk_blocks));
        }
        p.line("add.u32 %r4, %nt16_base, %r12;");
        p.line(&format!("setp.lt.u32 %p_b_nok{}, %r4, %total_n16;", ii));
        if b2_iters * local_size > b2_u4_total {
            p.line(&format!("and.pred %p_b_nok{}, %p_b_nok{}, %p_b_ltid{};", ii, ii, ii));
        }
        p.line(&format!("add.u32 %bl{}, %b_base, %r5;", ii));

        // Hoisted SMEM write offset (bg vs bu resolved once!)
        p.line("shl.b32 %r6, %r12, 4;");
        p.line("add.u32 %r6, %r6, %r2;");
        p.line("shl.b32 %r7, %r5, 1;");
        p.line("add.u32 %r7, %r7, %r1;");
        p.line("shl.b32 %r7, %r7, 4;");
        emit_xor_swizzle_k16(p, bk, "%r6", "%r7", "%r14", "%r15");
        p.line(&format!("mad.lo.u32 %r8, %r6, {}, %r7;", b_stride));
        p.line(&format!("selp.u32 %r9, {}, {}, %p2;", smem_bu_off, smem_bg_off));
        p.line(&format!("add.u32 %r_sb_st{}, %r8, %r9;", ii));

        // Initial GMEM pointer for stage 0
        let l_row = p.next_lbl("init_lb2_row");
        let l_done_gb = p.next_lbl("init_lb2_done");
        p.line(&format!("@!%p_g128_any bra {};", l_row));
        p.line(&format!("shr.u32 %r6, %bl{}, 2;", ii));
        p.line(&format!("and.b32 %r7, %bl{}, 3;", ii));
        p.line("mad.lo.u32 %r8, %r4, %n_k_grps_w, %r6;");
        p.line("selp.u32 %r9, 4160, 2080, %p_twin;");
        p.line("mul.wide.u32 %rd0, %r8, %r9;");
        p.line("selp.u64 %rd2, %rd_wu, %rd_wg, %p2;");
        p.line("selp.u64 %rd2, %rd_wg, %rd2, %p_twin;");
        p.line("add.u64 %rd0, %rd2, %rd0;");
        p.line("and.pred %p3, %p_twin, %p2;");
        p.line("selp.u64 %rd3, 2080, 0, %p3;");
        p.line("add.u64 %rd0, %rd0, %rd3;");
        p.line("shl.b32 %r8, %r7, 9;");
        p.line("shl.b32 %r9, %r2, 5;");
        p.line("add.u32 %r8, %r8, %r9;");
        p.line("shl.b32 %r9, %r1, 4;");
        p.line("add.u32 %r8, %r8, %r9;");
        p.line("add.u32 %r8, %r8, 32;");
        p.line("cvt.u64.u32 %rd1, %r8;");
        p.line(&format!("add.u64 %rd_gb{}, %rd0, %rd1;", ii));
        p.line(&format!("bra {};", l_done_gb));
        p.lbl(&l_row);
        p.line("selp.u64 %rd2, %rd_wu, %rd_wg, %p2;");
        p.line("mad.wide.u32 %rd0, %r4, %r10, %rd2;");
        p.line(&format!("shl.b32 %r8, %bl{}, 9;", ii));
        p.line("shl.b32 %r9, %r2, 5;");
        p.line("add.u32 %r8, %r8, %r9;");
        p.line("shl.b32 %r9, %r1, 4;");
        p.line("add.u32 %r8, %r8, %r9;");
        p.line("add.u32 %r8, %r8, 64;");
        p.line("cvt.u64.u32 %rd1, %r8;");
        p.line(&format!("add.u64 %rd_gb{}, %rd0, %rd1;", ii));
        p.lbl(&l_done_gb);
    }

    // Hoisted warp ldmatrix base SMEM offsets (bg at %r_ldmb0; bu at +smem_b_bytes immediate)
    p.line("and.b32 %r20, %lane, 15;");
    p.line("and.b32 %r21, %lane, 16;");
    emit_ldm_swizzle_mask(p, bk, "%r20", "%r38", "%r39");
    p.line("xor.b32 %r39, %r21, %r38;");
    p.line(&format!("mul.lo.u32 %r22, %warp_m, {};", wm));
    p.line("add.u32 %r22, %r22, %r20;");
    p.line(&format!("mad.lo.u32 %r_ldma0, %r22, {}, %r39;", a_stride));
    p.line(&format!("mul.lo.u32 %r23, %warp_n, {};", wn));
    p.line("add.u32 %r23, %r23, %r20;");
    p.line(&format!("mad.lo.u32 %r_ldmb0, %r23, {}, %r39;", b_stride));
    p.line(&format!("add.u32 %r_ldmb0, %r_ldmb0, {};", smem_bg_off));

    let emit_advance_ptrs = |p: &mut PtxBuf, next_b_reg: &str| {
        for i in 0..a_iters {
            let ii = i as usize;
            p.line(&format!("add.u32 %ka{}, %ka{}, {};", ii, ii, bk));
            p.line(&format!("add.u64 %rd_ga{}, %rd_ga{}, {};", ii, ii, bk));
        }
        p.line(&format!("and.b32 %r0, {}, 3;", next_b_reg));
        p.line("setp.eq.u32 %p0, %r0, 0;");
        p.line("and.pred %p0, %p0, %p_g128_any;");
        p.line(&format!(
            "selp.u32 %r1, {}, {}, %p_twin;",
            wrap_step_twin, wrap_step_g128
        ));
        p.line(&format!("selp.u32 %r1, %r1, {}, %p0;", norm_step_b));
        p.line("cvt.u64.u32 %rd2, %r1;");
        for i in 0..b_state_iters {
            let ii = i as usize;
            p.line(&format!("add.u32 %bl{}, %bl{}, {};", ii, ii, bk_blocks));
            p.line(&format!("add.u64 %rd_gb{}, %rd_gb{}, %rd2;", ii, ii));
        }
    };

    let emit_load_a_to_regs = |p: &mut PtxBuf| {
        for i in 0..a_iters {
            let ii = i as usize;
            let r_off = ii * 4;
            let (r0, r1, r2, r3) = (
                format!("%pre_a{}", r_off),
                format!("%pre_a{}", r_off + 1),
                format!("%pre_a{}", r_off + 2),
                format!("%pre_a{}", r_off + 3),
            );
            p.line(&format!("mov.u32 {}, 0;", r0));
            p.line(&format!("mov.u32 {}, 0;", r1));
            p.line(&format!("mov.u32 {}, 0;", r2));
            p.line(&format!("mov.u32 {}, 0;", r3));
            p.line(&format!("setp.lt.u32 %p0, %ka{}, %K;", ii));
            p.line(&format!("and.pred %p0, %p0, %p_a_row{};", ii));
            p.line(&format!(
                "@%p0 ld.global.nc.v4.u32 {{{}, {}, {}, {}}}, [%rd_ga{}];",
                r0, r1, r2, r3, ii
            ));
        }
    };

    let emit_store_a_regs = |p: &mut PtxBuf, sa_stg_reg: &str| {
        for i in 0..a_iters {
            let ii = i as usize;
            let r_off = ii * 4;
            p.line(&format!("add.u32 %r0, %r_sa_st{}, {};", ii, sa_stg_reg));
            p.line("cvt.u64.u32 %rd0, %r0;");
            p.line("add.u64 %rd0, %rd_sa_base, %rd0;");
            let pred = if a_iters * local_size > a_u4_total {
                format!("@%p_a_ltid{} ", ii)
            } else {
                String::new()
            };
            p.line(&format!(
                "{}st.shared.v4.u32 [%rd0], {{%pre_a{}, %pre_a{}, %pre_a{}, %pre_a{}}};",
                pred, r_off, r_off + 1, r_off + 2, r_off + 3
            ));
        }
    };

    let emit_load_b2_to_regs = |p: &mut PtxBuf| {
        if dual_b_sym {
            for r in 0..8 {
                p.line(&format!("mov.u32 %pre_b{}, 0;", r));
            }
            p.line("setp.lt.u32 %p0, %bl0, %b_end;");
            p.line("and.pred %p0, %p0, %p_b_nok0;");
            p.line("@%p0 ld.global.cs.v4.u32 {%pre_b0, %pre_b1, %pre_b2, %pre_b3}, [%rd_gb0];");
            p.line("add.u64 %rd0, %rd_gb0, %rd_b_up_off;");
            p.line("@%p0 ld.global.cs.v4.u32 {%pre_b4, %pre_b5, %pre_b6, %pre_b7}, [%rd0];");
        } else {
            for i in 0..b2_iters {
                let ii = i as usize;
                let r_off = ii * 4;
                let (r0, r1, r2, r3) = (
                    format!("%pre_b{}", r_off),
                    format!("%pre_b{}", r_off + 1),
                    format!("%pre_b{}", r_off + 2),
                    format!("%pre_b{}", r_off + 3),
                );
                p.line(&format!("mov.u32 {}, 0;", r0));
                p.line(&format!("mov.u32 {}, 0;", r1));
                p.line(&format!("mov.u32 {}, 0;", r2));
                p.line(&format!("mov.u32 {}, 0;", r3));
                p.line(&format!("setp.lt.u32 %p0, %bl{}, %b_end;", ii));
                p.line(&format!("and.pred %p0, %p0, %p_b_nok{};", ii));
                p.line(&format!(
                    "@%p0 ld.global.cs.v4.u32 {{{}, {}, {}, {}}}, [%rd_gb{}];",
                    r0, r1, r2, r3, ii
                ));
            }
        }
    };

    let emit_store_b2_regs = |p: &mut PtxBuf, sb_stg_reg: &str| {
        if dual_b_sym {
            p.line(&format!("add.u32 %r0, %r_sb_st0, {};", sb_stg_reg));
            p.line("cvt.u64.u32 %rd0, %r0;");
            p.line("add.u64 %rd0, %rd_sa_base, %rd0;");
            p.line("st.shared.v4.u32 [%rd0], {%pre_b0, %pre_b1, %pre_b2, %pre_b3};");
            p.line(&format!(
                "st.shared.v4.u32 [%rd0+{}], {{%pre_b4, %pre_b5, %pre_b6, %pre_b7}};",
                smem_b_bytes
            ));
        } else {
            for i in 0..b2_iters {
                let ii = i as usize;
                let r_off = ii * 4;
                p.line(&format!("add.u32 %r0, %r_sb_st{}, {};", ii, sb_stg_reg));
                p.line("cvt.u64.u32 %rd0, %r0;");
                p.line("add.u64 %rd0, %rd_sa_base, %rd0;");
                let pred = if b2_iters * local_size > b2_u4_total {
                    format!("@%p_b_ltid{} ", ii)
                } else {
                    String::new()
                };
                p.line(&format!(
                    "{}st.shared.v4.u32 [%rd0], {{%pre_b{}, %pre_b{}, %pre_b{}, %pre_b{}}};",
                    pred, r_off, r_off + 1, r_off + 2, r_off + 3
                ));
            }
        }
    };

    let emit_cp_async_stage = |p: &mut PtxBuf, sa_stg_reg: &str, sb_stg_reg: &str| {
        for i in 0..a_iters {
            let ii = i as usize;
            let skip = p.next_lbl("skip_cpa");
            if a_iters * local_size > a_u4_total {
                p.line(&format!("@!%p_a_ltid{} bra {};", ii, skip));
            }
            p.line(&format!("add.u32 %r0, %r_sa_st{}, {};", ii, sa_stg_reg));
            p.line("cvt.u64.u32 %rd2, %r0;");
            p.line("add.u64 %rd2, %rd_sa_base, %rd2;");
            p.line(&format!("setp.lt.u32 %p0, %ka{}, %K;", ii));
            p.line(&format!("and.pred %p0, %p0, %p_a_row{};", ii));
            p.line("selp.u32 %r8, 16, 0, %p0;");
            p.line(&format!("selp.u64 %rd0, %rd_ga{}, %rd_x, %p0;", ii));
            p.line("cp.async.cg.shared.global.L2::cache_hint [%rd2], [%rd0], 16, %r8, %pol_act;");
            if a_iters * local_size > a_u4_total {
                p.lbl(&skip);
            }
        }
        if dual_b_sym {
            p.line(&format!("add.u32 %r0, %r_sb_st0, {};", sb_stg_reg));
            p.line("cvt.u64.u32 %rd2, %r0;");
            p.line("add.u64 %rd2, %rd_sa_base, %rd2;");
            p.line("setp.lt.u32 %p0, %bl0, %b_end;");
            p.line("and.pred %p0, %p0, %p_b_nok0;");
            p.line("selp.u32 %r13, 16, 0, %p0;");
            p.line("selp.u64 %rd0, %rd_gb0, %rd_x, %p0;");
            p.line("cp.async.cg.shared.global.L2::cache_hint [%rd2], [%rd0], 16, %r13, %pol_w;");
            p.line(&format!("add.u64 %rd2, %rd2, {};", smem_b_bytes));
            p.line("add.u64 %rd0, %rd_gb0, %rd_b_up_off;");
            p.line("selp.u64 %rd0, %rd0, %rd_x, %p0;");
            p.line("cp.async.cg.shared.global.L2::cache_hint [%rd2], [%rd0], 16, %r13, %pol_w;");
        } else {
            for i in 0..b2_iters {
                let ii = i as usize;
                let skip = p.next_lbl("skip_cpb2");
                if b2_iters * local_size > b2_u4_total {
                    p.line(&format!("@!%p_b_ltid{} bra {};", ii, skip));
                }
                p.line(&format!("add.u32 %r0, %r_sb_st{}, {};", ii, sb_stg_reg));
                p.line("cvt.u64.u32 %rd2, %r0;");
                p.line("add.u64 %rd2, %rd_sa_base, %rd2;");
                p.line(&format!("setp.lt.u32 %p0, %bl{}, %b_end;", ii));
                p.line(&format!("and.pred %p0, %p0, %p_b_nok{};", ii));
                p.line("selp.u32 %r13, 16, 0, %p0;");
                p.line(&format!("selp.u64 %rd0, %rd_gb{}, %rd_x, %p0;", ii));
                p.line("cp.async.cg.shared.global.L2::cache_hint [%rd2], [%rd0], 16, %r13, %pol_w;");
                if b2_iters * local_size > b2_u4_total {
                    p.lbl(&skip);
                }
            }
        }
        p.line("cp.async.commit_group;");
    };

    if profile_clocks {
        if is_streamk && local_size >= 512 {
            p.line("mov.u32 %r0, %tid.x; setp.eq.u32 %p0, %r0, 0;");
            p.line("@%p0 st.shared.u32 [smem_sk_meta+0], %m_base;");
            p.line("@%p0 st.shared.u32 [smem_sk_meta+4], %n_base;");
            p.line("@%p0 st.shared.u32 [smem_sk_meta+8], %slice_id;");
            p.line("@%p0 st.shared.u32 [smem_sk_meta+12], %split_k;");
        }
        emit_clk_init(p);
    }
    p.line("mov.u32 %r_sa_stg, 0;");
    p.line("mov.u32 %r_sb_stg, 0;");
    let k_loop_end = p.next_lbl("k_loop_end");
    p.line("setp.ge.u32 %p0, %b_base, %b_end;");
    p.line(&format!("@%p0 bra {};", k_loop_end));
    if is_ampere_plus {
        p.line("createpolicy.fractional.L2::evict_last.b64 %pol_act, 1.0;");
        p.line("createpolicy.fractional.L2::evict_first.b64 %pol_w, 1.0;");
    }

    let pre_regs: Vec<String> = if is_ampere_plus {
        Vec::new()
    } else {
        (0..(a_iters * 4) as usize)
            .map(|i| format!("%pre_a{}", i))
            .chain((0..(b2_iters * 4) as usize).map(|i| format!("%pre_b{}", i)))
            .collect()
    };
    let res_regs: Vec<String> = (0..(n_tiles_acc * 8))
        .flat_map(|i| [format!("%resg{}", i), format!("%resu{}", i)])
        .collect();
    let sm_frag_regs: Vec<String> = (0..(tm * 4) as usize)
        .map(|a| format!("%afrag{}", a))
        .chain((0..(tn * 4) as usize).map(|b| format!("%bgfrag{}", b)))
        .chain((0..(tn * 4) as usize).map(|b| format!("%bufrag{}", b)))
        .collect();
    let acc_dual_regs: Vec<String> = (0..(n_tiles_acc * 8))
        .flat_map(|i| [format!("%accg{}", i), format!("%accu{}", i)])
        .collect();

    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%r_sa_stg");
    }
    if multi_stage_cp {
        p.line("mov.u32 %r_sa_pf, 0;");
        p.line("mov.u32 %r_sb_pf, 0;");
        p.line("mov.u32 %r_pf_b, %b_base;");
        p.line("mov.u32 %r_pf_ahead, 0;");
        emit_cp_async_stage(p, "%r_sa_pf", "%r_sb_pf");
        emit_advance_ring_stage(p, "%r_sa_pf", a_stage_bytes, num_stages * a_stage_bytes);
        emit_advance_ring_stage(p, "%r_sb_pf", b_stage_bytes, num_stages * b_stage_bytes);
        p.line(&format!("add.u32 %r_pf_b, %r_pf_b, {};", bk_blocks));
        for _s in 1..(num_stages - 1) {
            p.line("setp.lt.u32 %p_pf_go, %r_pf_b, %b_end;");
            let pro_sk = p.next_lbl("pro_sk");
            p.line(&format!("@!%p_pf_go bra {};", pro_sk));
            emit_advance_ptrs(p, "%r_pf_b");
            emit_cp_async_stage(p, "%r_sa_pf", "%r_sb_pf");
            emit_advance_ring_stage(p, "%r_sa_pf", a_stage_bytes, num_stages * a_stage_bytes);
            emit_advance_ring_stage(p, "%r_sb_pf", b_stage_bytes, num_stages * b_stage_bytes);
            p.line(&format!("add.u32 %r_pf_b, %r_pf_b, {};", bk_blocks));
            p.line("add.u32 %r_pf_ahead, %r_pf_ahead, 1;");
            p.lbl(&pro_sk);
        }
        emit_wait_group_dyn(p, "%r_pf_ahead", num_stages - 2);
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_gmem");
        }
        p.line("bar.sync 0;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t0", "%clk_t1", "%clk_bar");
        }
    } else if is_ampere_plus {
        emit_cp_async_stage(p, "%r_sa_stg", "%r_sb_stg");
        p.line("cp.async.wait_group 0;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_gmem");
        }
        p.line("bar.sync 0;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t0", "%clk_t1", "%clk_bar");
        }
    } else {
        emit_load_a_to_regs(p);
        emit_load_b2_to_regs(p);
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &pre_regs);
            p.line("and.b32 %clk_tmp, %clk_t1, %clk_zero;");
            p.line("add.u32 %r_sa_stg, %r_sa_stg, %clk_tmp;");
        }
        emit_store_a_regs(p, "%r_sa_stg");
        emit_store_b2_regs(p, "%r_sb_stg");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t0", "%clk_t1", "%clk_smem");
        }
        p.line("bar.sync 0;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
        }
    }

    let k_loop = p.next_lbl("k_loop");
    p.lbl(&k_loop);
    p.line(&format!("add.u32 %r25, %b_base, {};", bk_blocks));
    p.line("setp.lt.u32 %p_next, %r25, %b_end;");
    let emit_next_k_pf = |p: &mut PtxBuf| {
        let skip_pf = p.next_lbl("skip_pf");
        p.line(&format!("@!%p_next bra {};", skip_pf));
        p.line(&format!("add.u32 %r26, %b_base, {};", bk_blocks));
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%r26");
        }
        emit_advance_ptrs(p, "%r26");
        if is_ampere_plus {
            emit_cp_async_stage(p, "%r_sa_nstg", "%r_sb_nstg");
        } else {
            emit_load_a_to_regs(p);
            emit_load_b2_to_regs(p);
        }
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_gmem");
        }
        p.lbl(&skip_pf);
    };
    if multi_stage_cp {
        let skip_pf = p.next_lbl("skip_pf");
        p.line("setp.lt.u32 %p_pf_go, %r_pf_b, %b_end;");
        p.line(&format!("@!%p_pf_go bra {};", skip_pf));
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%r_pf_b");
        }
        emit_advance_ptrs(p, "%r_pf_b");
        emit_cp_async_stage(p, "%r_sa_pf", "%r_sb_pf");
        emit_advance_ring_stage(p, "%r_sa_pf", a_stage_bytes, num_stages * a_stage_bytes);
        emit_advance_ring_stage(p, "%r_sb_pf", b_stage_bytes, num_stages * b_stage_bytes);
        p.line(&format!("add.u32 %r_pf_b, %r_pf_b, {};", bk_blocks));
        p.line("add.u32 %r_pf_ahead, %r_pf_ahead, 1;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_gmem");
        }
        p.lbl(&skip_pf);
    } else {
        if is_ampere_plus {
            if cfg.double_buffer {
                p.line(&format!("xor.b32 %r_sa_nstg, %r_sa_stg, {};", a_stage_bytes));
                p.line(&format!("xor.b32 %r_sb_nstg, %r_sb_stg, {};", b_stage_bytes));
            } else {
                p.line("mov.u32 %r_sa_nstg, 0;");
                p.line("mov.u32 %r_sb_nstg, 0;");
            }
        }
        if !decouple_ldg_after_ldsm0 {
            emit_next_k_pf(p);
        }
    }

    let emit_gu_flush_scale_preamble = |p: &mut PtxBuf, kk: u32| {
        p.line("shr.u32 %w_kg, %cur_b, 2;");
        p.line("selp.u32 %act_g, %cur_b, %w_kg, %p_act_g32;");
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%w_kg");
        }
        emit_warp_tile_ids(p, warps_n);
        p.line("ld.param.u32 %M, [p_M];");
        p.line("shr.u32 %r36, %K, 7;");
        p.line("shr.u32 %r35, %K, 5;");
        p.line("selp.u32 %r35, %r35, 1, %p_act_g32;");
        p.line("selp.u32 %n_act_grps, %r36, %r35, %p_act_g128;");
        emit_compute_x_sc(p, "%M", "%K", "%rd_x_sc");
        for ti in 0..tm {
            let sx0 = format!("%sx{}", ti * 2);
            let sx1 = format!("%sx{}", ti * 2 + 1);
            p.line(&format!("mov.f32 {}, 0f3F800000;", sx0));
            p.line(&format!("mov.f32 {}, 0f3F800000;", sx1));
            let skip_sx = p.next_lbl(&format!("skip_sx_{}_{}", kk, ti));
            p.line(&format!("@%p_act_row bra {};", skip_sx));
            p.line(&format!("mad.lo.u32 %r28, %warp_m, {}, %m_base;", wm));
            p.line(&format!("add.u32 %r28, %r28, {};", ti * 16));
            p.line("add.u32 %r28, %r28, %grp_id;");
            p.line("setp.lt.u32 %p1, %r28, %M;");
            p.line(&format!("mov.f32 {}, 0f00000000;", sx0));
            p.line("mad.lo.u32 %r29, %r28, %n_act_grps, %act_g;");
            p.line("mul.wide.u32 %rd0, %r29, 4;");
            p.line("add.u64 %rd0, %rd_x_sc, %rd0;");
            p.line(&format!("@%p1 ld.global.nc.f32 {}, [%rd0];", sx0));
            p.line("add.u32 %r28, %r28, 8;");
            p.line("setp.lt.u32 %p1, %r28, %M;");
            p.line(&format!("mov.f32 {}, 0f00000000;", sx1));
            p.line("mad.lo.u32 %r29, %r28, %n_act_grps, %act_g;");
            p.line("mul.wide.u32 %rd0, %r29, 4;");
            p.line("add.u64 %rd0, %rd_x_sc, %rd0;");
            p.line(&format!("@%p1 ld.global.nc.f32 {}, [%rd0];", sx1));
            p.lbl(&skip_sx);
        }
        // Prefetch BOTH Gate & Up weight scales cleanly (`FfnGateUpTwin` uses single +2080B scale offset)
        p.line("ld.param.u32 %N, [p_N];");
        p.line("ld.param.u64 %rd_wg, [p_wg_ptr];");
        p.line("@!%p_twin ld.param.u64 %rd_wu, [p_wu_ptr];");
        p.line(&format!("mad.lo.u32 %r28, %warp_n, {}, %n_base;", wn));
        p.line("add.u32 %r28, %r28, %t_col_pair;");
    };

    let emit_gu_flush_tj_scale_loads = |p: &mut PtxBuf, kk: u32, tj: u32| {
        p.line("mov.u32 %r34, 1006648320;"); // (1.0f16, 1.0f16)
        p.line("mov.u32 %r35, 1006648320;");
        p.line("mov.u32 %r37, 1006648320;");
        p.line("mov.u32 %r38, 1006648320;");
        if tj > 0 {
            p.line("add.u32 %r28, %r28, 16;");
        }
        let skip_sw = p.next_lbl(&format!("skip_sw_{}_{}", kk, tj));
        p.line(&format!("@!%p_g128_any bra {};", skip_sw));
        p.line("setp.ge.u32 %p1, %r28, %N;");
        p.line(&format!("@%p1 bra {};", skip_sw));
        p.line("shr.u32 %r29, %r28, 4;");
        p.line("and.b32 %r30, %r28, 15;");
        p.line("mad.lo.u32 %r31, %r29, %r36, %w_kg;");
        p.line("selp.u32 %r32, 4160, 2080, %p_twin;");
        p.line("mul.wide.u32 %rd0, %r31, %r32;");
        p.line("shl.b32 %r33, %r30, 1;");
        p.line("cvt.u64.u32 %rd4, %r33;");
        p.line("add.u64 %rd1, %rd_wg, %rd0;");
        p.line("add.u64 %rd1, %rd1, %rd4;"); // st_g
        let l_twin_u = p.next_lbl(&format!("twinu_{}_{}", kk, tj));
        let l_u_ld = p.next_lbl(&format!("uload_{}_{}", kk, tj));
        p.line(&format!("@%p_twin bra {};", l_twin_u));
        p.line("mul.wide.u32 %rd3, %r31, 2080;");
        p.line("add.u64 %rd2, %rd_wu, %rd3;");
        p.line("add.u64 %rd2, %rd2, %rd4;");
        p.line(&format!("bra {};", l_u_ld));
        p.lbl(&l_twin_u);
        p.line("add.u64 %rd2, %rd1, 2080;");
        p.lbl(&l_u_ld);
        p.line("ld.global.nc.u32 %r34, [%rd1];");
        p.line("ld.global.nc.u32 %r35, [%rd1+16];");
        p.line("ld.global.nc.u32 %r37, [%rd2];");
        p.line("ld.global.nc.u32 %r38, [%rd2+16];");
        p.lbl(&skip_sw);
    };

    let emit_gu_flush_tj_math = |p: &mut PtxBuf, tj: u32| {
        let sw_base = (tj * 4) as usize;
        let (s0, s1, s2, s3) = (
            format!("%swg{}", sw_base),
            format!("%swg{}", sw_base + 1),
            format!("%swg{}", sw_base + 2),
            format!("%swg{}", sw_base + 3),
        );
        for &(acc_pref, res_pref, r_lo, r_hi) in
            &[("%accg", "%resg", "%r34", "%r35"), ("%accu", "%resu", "%r37", "%r38")]
        {
            p.line(&format!("mov.b32 {{%h0, %h1}}, {};", r_lo));
            p.line(&format!("cvt.f32.f16 {}, %h0;", s0));
            p.line(&format!("cvt.f32.f16 {}, %h1;", s1));
            p.line(&format!("mov.b32 {{%h0, %h1}}, {};", r_hi));
            p.line(&format!("cvt.f32.f16 {}, %h0;", s2));
            p.line(&format!("cvt.f32.f16 {}, %h1;", s3));

            for ti in 0..tm {
                let sx0 = format!("%sx{}", ti * 2);
                let sx1 = format!("%sx{}", ti * 2 + 1);
                let co = ((ti * tn + tj) * 8) as usize;
                for (r_i, base_off) in [(&sx0, 0usize), (&sx1, 4usize)] {
                    for c in 0..4 {
                        let idx = co + base_off + c;
                        p.line(&format!("mul.f32 %f0, {}, %swg{};", r_i, sw_base + c));
                        p.line(&format!("cvt.rn.f32.s32 %f1, {}{};", acc_pref, idx));
                        p.line(&format!(
                            "fma.rn.f32 {}{}, %f1, %f0, {}{};",
                            res_pref, idx, res_pref, idx
                        ));
                        p.line(&format!("mov.s32 {}{}, 0;", acc_pref, idx));
                    }
                }
            }
        }
    };

    for kk in 0..bk_blocks {
        p.line(&format!("add.u32 %cur_b, %b_base, {};", kk));
        let skip_kk = p.next_lbl(&format!("skip_kk{}", kk));
        p.line("setp.ge.u32 %p0, %cur_b, %b_end;");
        p.line(&format!("@%p0 bra {};", skip_kk));

        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%r_sa_stg");
        }
        if tm == 2 && tn == 1 {
            // Dual-pointer ldmatrix sequence (%rd0 for A, %rd1 for BG/BU)
            p.line("add.u32 %r24, %r_ldma0, %r_sa_stg;");
            if kk > 0 {
                p.line(&format!("xor.b32 %r24, %r24, {};", kk * 32));
            }
            p.line("cvt.u64.u32 %rd0, %r24; add.u64 %rd0, %rd_sa_base, %rd0;");
            p.line("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%afrag0, %afrag1, %afrag2, %afrag3}, [%rd0];");
            p.line(&format!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%afrag4, %afrag5, %afrag6, %afrag7}}, [%rd0+{}];", 16 * a_stride));
            p.line("add.u32 %r25, %r_ldmb0, %r_sb_stg;");
            if kk > 0 {
                p.line(&format!("xor.b32 %r25, %r25, {};", kk * 32));
            }
            p.line("cvt.u64.u32 %rd1, %r25; add.u64 %rd1, %rd_sa_base, %rd1;");
            p.line("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bgfrag0, %bgfrag1, %bgfrag2, %bgfrag3}, [%rd1];");
            p.line(&format!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bufrag0, %bufrag1, %bufrag2, %bufrag3}}, [%rd1+{}];", smem_b_bytes));
        } else {
            p.line("add.u32 %r24, %r_ldma0, %r_sa_stg;");
            if kk > 0 {
                p.line(&format!("xor.b32 %r24, %r24, {};", kk * 32));
            }
            p.line("cvt.u64.u32 %rd0, %r24;");
            p.line("add.u64 %rd0, %rd_sa_base, %rd0;");
            for ti in 0..tm {
                let ao = (ti * 4) as usize;
                let off = ti * 16 * a_stride;
                if off == 0 {
                    p.line(&format!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%afrag{}, %afrag{}, %afrag{}, %afrag{}}}, [%rd0];",
                        ao, ao + 1, ao + 2, ao + 3
                    ));
                } else {
                    p.line(&format!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%afrag{}, %afrag{}, %afrag{}, %afrag{}}}, [%rd0+{}];",
                        ao, ao + 1, ao + 2, ao + 3, off
                    ));
                }
            }

            p.line("add.u32 %r25, %r_ldmb0, %r_sb_stg;");
            if kk > 0 {
                p.line(&format!("xor.b32 %r25, %r25, {};", kk * 32));
            }
            p.line("cvt.u64.u32 %rd1, %r25;");
            p.line("add.u64 %rd1, %rd_sa_base, %rd1;");
            for tj in 0..tn {
                let bo = (tj * 4) as usize;
                let off_g = tj * 16 * b_stride;
                let off_u = smem_b_bytes + off_g;
                if off_g == 0 {
                    p.line(&format!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bgfrag{}, %bgfrag{}, %bgfrag{}, %bgfrag{}}}, [%rd1];",
                        bo, bo + 1, bo + 2, bo + 3
                    ));
                } else {
                    p.line(&format!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bgfrag{}, %bgfrag{}, %bgfrag{}, %bgfrag{}}}, [%rd1+{}];",
                        bo, bo + 1, bo + 2, bo + 3, off_g
                    ));
                }
                p.line(&format!(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bufrag{}, %bufrag{}, %bufrag{}, %bufrag{}}}, [%rd1+{}];",
                    bo, bo + 1, bo + 2, bo + 3, off_u
                ));
            }
        }
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_smem", &sm_frag_regs);
        }
        if decouple_ldg_after_ldsm0 && kk == 0 {
            emit_next_k_pf(p);
        }
        emit_mma_16x16x32_dual_grid(p, is_ampere_plus, tm, tn, "%accg", "%accu");
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t0", "%clk_t1", "%clk_mma", &acc_dual_regs);
        }

        // Flush gate & up accumulators
        p.line("and.b32 %r26, %cur_b, 3;");
        p.line("setp.eq.u32 %p_do_flush, %r26, 3;");
        p.line("add.u32 %r27, %cur_b, 1;");
        p.line("setp.ge.u32 %p1, %r27, %b_end;");
        p.line("or.pred %p_do_flush, %p_do_flush, %p1;");
        p.line("or.pred %p_do_flush, %p_do_flush, %p_act_g32;");
        p.line("and.pred %p_do_flush, %p_do_flush, %p_f32_acc;");
        let no_flush = p.next_lbl(&format!("no_flush{}", kk));
        p.line(&format!("@!%p_do_flush bra {};", no_flush));
        emit_gu_flush_scale_preamble(p, kk);
        for tj in 0..tn {
            if profile_clocks && tj > 0 {
                emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_alu", &res_regs);
                emit_clk_pin_start_u32(p, "%clk_t0", "%w_kg");
            }
            emit_gu_flush_tj_scale_loads(p, kk, tj);
            if profile_clocks {
                emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_gmem");
                emit_clk_pin_start_u32(p, "%clk_t0", "%cur_b");
            }
            emit_gu_flush_tj_math(p, tj);
        }
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_alu", &res_regs);
        }
        p.lbl(&no_flush);
        p.lbl(&skip_kk);
    }

    let no_next_lbl = p.next_lbl("no_next");
    p.line(&format!("@!%p_next bra {};", no_next_lbl));
    if multi_stage_cp {
        emit_advance_ring_stage(p, "%r_sa_stg", a_stage_bytes, num_stages * a_stage_bytes);
        emit_advance_ring_stage(p, "%r_sb_stg", b_stage_bytes, num_stages * b_stage_bytes);
        p.line("sub.u32 %r_pf_ahead, %r_pf_ahead, 1;");
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%r_sa_stg");
        }
        emit_wait_group_dyn(p, "%r_pf_ahead", num_stages - 2);
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_gmem");
        }
    } else {
        if !is_ampere_plus {
            if cfg.double_buffer {
                p.line(&format!("xor.b32 %r_sa_nstg, %r_sa_stg, {};", a_stage_bytes));
                p.line(&format!("xor.b32 %r_sb_nstg, %r_sb_stg, {};", b_stage_bytes));
            } else {
                p.line("mov.u32 %r_sa_nstg, 0;");
                p.line("mov.u32 %r_sb_nstg, 0;");
            }
        }
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%r_sa_nstg");
        }
        if is_ampere_plus {
            p.line("cp.async.wait_group 0;");
            if profile_clocks {
                emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_gmem");
            }
        } else {
            if profile_clocks {
                emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &pre_regs);
                p.line("and.b32 %clk_tmp, %clk_t1, %clk_zero;");
                p.line("add.u32 %r_sa_nstg, %r_sa_nstg, %clk_tmp;");
            }
            emit_store_a_regs(p, "%r_sa_nstg");
            emit_store_b2_regs(p, "%r_sb_nstg");
            if profile_clocks {
                emit_clk_add_now(p, "%clk_t0", "%clk_t1", "%clk_smem");
            }
        }
        p.line("mov.u32 %r_sa_stg, %r_sa_nstg;");
        p.line("mov.u32 %r_sb_stg, %r_sb_nstg;");
    }
    p.lbl(&no_next_lbl);
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%b_base");
    }
    p.line("bar.sync 0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }
    p.line(&format!("add.u32 %b_base, %b_base, {};", bk_blocks));
    p.line(&format!("@%p_next bra {};", k_loop));

    p.lbl(&k_loop_end);
    if profile_clocks {
        if is_streamk && local_size >= 512 {
            p.line("bar.sync 0;");
            p.line("ld.shared.u32 %m_base, [smem_sk_meta+0];");
            p.line("ld.shared.u32 %n_base, [smem_sk_meta+4];");
            p.line("ld.shared.u32 %slice_id, [smem_sk_meta+8];");
            p.line("ld.shared.u32 %split_k, [smem_sk_meta+12];");
        }
        emit_clk_pin_start_u32(p, "%clk_t0", "%K");
    }
    p.line("ld.param.u32 %M, [p_M];");
    p.line("ld.param.u32 %N, [p_N];");

    // Reload output pointers in epilogue to free 4 registers inside k_loop
    p.line("ld.param.u64 %rd_of32, [p_out_f32_ptr];");
    p.line("ld.param.u64 %rd_oq8, [p_out_q8_ptr];");
    let ep_gu_no_sk = p.next_lbl("ep_gu_no_sk");
    p.line(&format!("@!%p_splitk bra {};", ep_gu_no_sk));
    if is_streamk {
        let slot_elems = bm * bn;
        p.line("ld.param.u64 %rd_of32, [p_part_ptr];");
        p.line(&format!("mul.wide.u32 %rd0, %slice_id, {};", slot_elems * 8));
        p.line("add.u64 %rd_of32, %rd_of32, %rd0;");
        p.line(&format!("add.u64 %rd_oq8, %rd_of32, {};", slot_elems * 4));
    } else {
        p.line("mov.u32 %slice_id, %ctaid.z;");
        p.line("mul.wide.u32 %rd0, %M, %N;");
        p.line("shl.b64 %rd0, %rd0, 2;");
        p.line("cvt.u64.u32 %rd1, %slice_id;");
        p.line("mul.lo.u64 %rd0, %rd0, %rd1;");
        p.line("add.u64 %rd_of32, %rd_of32, %rd0;");
        p.line("add.u64 %rd_oq8, %rd_oq8, %rd0;");
    }
    p.lbl(&ep_gu_no_sk);

    // Epilogue: reload Wg/Wu, flags & recompute warp ids so k_loop doesn't keep them live
    p.line("ld.param.u32 %flags, [p_flags];");
    p.line("not.pred %p_not_splitk, %p_splitk;");
    p.line("and.b32 %r0, %flags, 4; setp.ne.u32 %p_wi8, %r0, 0; and.pred %p_wi8, %p_wi8, %p_not_splitk;");
    p.line("and.b32 %r0, %flags, 8; setp.ne.u32 %p_wf32, %r0, 0;");
    p.line("and.b32 %r0, %flags, 16; setp.ne.u32 %p_tanh, %r0, 0;");
    p.line("and.b32 %r0, %flags, 4096; setp.ne.u32 %p_fwht, %r0, 0;");
    p.line("and.b32 %r0, %flags, 2048; setp.ne.u32 %p_out_g32, %r0, 0;");
    p.line("and.b32 %r0, %N, 127; setp.eq.u32 %p0, %r0, 0; not.pred %p1, %p_out_g32; and.pred %p_out_g128, %p1, %p0;");
    p.line("and.pred %p_fwht, %p_fwht, %p0; and.pred %p_fwht, %p_fwht, %p_not_splitk;");
    if bn != 128 {
        p.line("setp.ne.u32 %p_out_g128, %M, %M;");
        p.line("setp.ne.u32 %p_fwht, %M, %M;");
    }
    emit_warp_tile_ids(p, warps_n);
    emit_compute_x_sc(p, "%M", "%K", "%rd_x_sc");
    p.line("ld.param.u64 %rd_wg, [p_wg_ptr];");
    p.line("ld.param.u64 %rd_wu, [p_wu_ptr];");
    p.line("mad.lo.u32 %r10, %K, 16, 64;");
    for tj in 0..tn {
        let sw_base = (tj * 4) as usize;
        p.line(&format!("mad.lo.u32 %r28, %warp_n, {}, %n_base;", wn));
        p.line(&format!("add.u32 %r28, %r28, {};", tj * 16));
        p.line("add.u32 %r28, %r28, %t_col_pair;");
        p.line("setp.lt.u32 %p0, %r28, %N;");
        p.line("and.b32 %r30, %N, 1; setp.eq.u32 %p5, %r30, 0;");
        p.line("add.u32 %r30, %r28, 1; setp.lt.u32 %p7, %r30, %N;");
        p.line("add.u32 %r30, %r28, 8; setp.lt.u32 %p8, %r30, %N;");
        p.line("add.u32 %r30, %r28, 9; setp.lt.u32 %p6, %r30, %N;");
        p.line("and.pred %p9, %p5, %p6;");

        for s in 0..4 {
            p.line(&format!("mov.f32 %swg{}, 0f3F800000;", sw_base + s));
            p.line(&format!("mov.f32 %swu{}, 0f3F800000;", sw_base + s));
        }
        let skip_ep_sw = p.next_lbl(&format!("ep_skip_sw{}", tj));
        p.line(&format!("@%p_g128_any bra {};", skip_ep_sw));
        p.line(&format!("@!%p0 bra {};", skip_ep_sw));
        p.line("shr.u32 %r29, %r28, 4;");
        p.line("and.b32 %r30, %r28, 15;");
        p.line("shl.b32 %r31, %r30, 2;");
        p.line("mad.wide.u32 %rd0, %r29, %r10, %rd_wg;");
        p.line("cvt.u64.u32 %rd1, %r31;");
        p.line("add.u64 %rd0, %rd0, %rd1;");
        p.line(&format!(
            "ld.global.nc.v2.f32 {{%swg{}, %swg{}}}, [%rd0];",
            sw_base,
            sw_base + 1
        ));
        p.line(&format!(
            "ld.global.nc.v2.f32 {{%swg{}, %swg{}}}, [%rd0+32];",
            sw_base + 2,
            sw_base + 3
        ));
        p.line("mad.wide.u32 %rd0, %r29, %r10, %rd_wu;");
        p.line("add.u64 %rd0, %rd0, %rd1;");
        p.line(&format!(
            "ld.global.nc.v2.f32 {{%swu{}, %swu{}}}, [%rd0];",
            sw_base,
            sw_base + 1
        ));
        p.line(&format!(
            "ld.global.nc.v2.f32 {{%swu{}, %swu{}}}, [%rd0+32];",
            sw_base + 2,
            sw_base + 3
        ));
        p.lbl(&skip_ep_sw);

        for ti in 0..tm {
            let co = ((ti * tn + tj) * 8) as usize;
            p.line(&format!("mad.lo.u32 %r29, %warp_m, {}, %m_base;", wm));
            p.line(&format!("add.u32 %r29, %r29, {};", ti * 16));
            p.line("add.u32 %r29, %r29, %grp_id;");
            for (row_idx, base_k) in [(0usize, 0usize), (1usize, 4usize)] {
                if row_idx > 0 {
                    p.line("add.u32 %r29, %r29, 8;");
                }
                p.line("setp.lt.u32 %p1, %r29, %M;");
                p.line("and.pred %p1, %p1, %p0;"); // in_bounds

                p.line("mov.f32 %f0, 0f3F800000;"); // xr
                let skip_xr = p.next_lbl(&format!("ep_xr_{}_{}_{}", tj, ti, row_idx));
                p.line(&format!("@!%p_act_row bra {};", skip_xr));
                p.line(&format!("@!%p1 bra {};", skip_xr));
                p.line("mul.wide.u32 %rd0, %r29, 4;");
                p.line("add.u64 %rd0, %rd_x_sc, %rd0;");
                p.line("ld.global.nc.f32 %f0, [%rd0];");
                p.lbl(&skip_xr);

                for c in 0..4 {
                    let rg = format!("%resg{}", co + base_k + c);
                    let ru = format!("%resu{}", co + base_k + c);
                    let ag = format!("%accg{}", co + base_k + c);
                    let au = format!("%accu{}", co + base_k + c);
                    p.line(&format!("cvt.rn.f32.s32 %f1, {};", ag));
                    p.line(&format!("selp.f32 %f2, {}, %f1, %p_f32_acc;", rg));
                    p.line(&format!("mul.f32 %f3, %swg{}, %f0;", sw_base + c));
                    p.line(&format!("mul.f32 %f2, %f2, %f3;"));

                    p.line(&format!("cvt.rn.f32.s32 %f1, {};", au));
                    p.line(&format!("selp.f32 %f4, {}, %f1, %p_f32_acc;", ru));
                    p.line(&format!("mul.f32 %f3, %swu{}, %f0;", sw_base + c));
                    p.line(&format!("mul.f32 %f4, %f4, %f3;"));

                    // Activation: Split-K partial passthrough OR SwiGLU vs GeLU-tanh
                    let l_gelu = p.next_lbl(&format!("gelu_{}_{}_{}_{}", tj, ti, row_idx, c));
                    let l_act_done = p.next_lbl(&format!("actd_{}_{}_{}_{}", tj, ti, row_idx, c));
                    match c {
                        0 => p.line(&format!("@%p_splitk selp.f32 {}, %f4, 0f00000000, %p1;", ru)),
                        1 => {
                            p.line("and.pred %p2, %p1, %p7;");
                            p.line(&format!("@%p_splitk selp.f32 {}, %f4, 0f00000000, %p2;", ru));
                        }
                        2 => {
                            p.line("and.pred %p2, %p1, %p8;");
                            p.line(&format!("@%p_splitk selp.f32 {}, %f4, 0f00000000, %p2;", ru));
                        }
                        _ => {
                            p.line("and.pred %p2, %p1, %p6;");
                            p.line(&format!("@%p_splitk selp.f32 {}, %f4, 0f00000000, %p2;", ru));
                        }
                    }
                    p.line("@%p_splitk mov.f32 %f5, %f2;");
                    p.line(&format!("@%p_splitk bra {};", l_act_done));
                    p.line(&format!("@%p_tanh bra {};", l_gelu));
                    // SwiGLU: (g < -40.0) ? 0.0 : g / (1.0 + ex2(-g * LOG2E)) * u
                    p.line("setp.lt.f32 %p2, %f2, 0fC2200000;"); // -40.0
                    p.line("mul.f32 %f5, %f2, 0fBFB8AA3B;"); // -g * 1.44269504
                    p.line("ex2.approx.f32 %f5, %f5;");
                    p.line("add.f32 %f5, %f5, 0f3F800000;");
                    p.line("div.rn.f32 %f5, %f2, %f5;");
                    p.line("selp.f32 %f5, 0f00000000, %f5, %p2;");
                    p.line("mul.f32 %f5, %f5, %f4;");
                    p.line(&format!("bra {};", l_act_done));

                    p.lbl(&l_gelu);
                    // GeLU-tanh: 0.5 * g * (1 + tanh(clamp(0.79788456 * (g + 0.044715 * g^3), -12, 12))) * u
                    p.line("mul.f32 %f5, %f2, %f2;");
                    p.line("mul.f32 %f5, %f5, %f2;");
                    p.line("fma.rn.f32 %f5, %f5, 0f3D372713, %f2;"); // 0.044715 = 0x3D372713
                    p.line("mul.f32 %f5, %f5, 0f3F4C422A;"); // 0.79788456 = 0x3F4C422A
                    p.line("min.f32 %f5, %f5, 0f41400000;"); // +12.0
                    p.line("max.f32 %f5, %f5, 0fC1400000;"); // -12.0
                    // tanh(v) = 2 / (1 + ex2(-2 * LOG2E * v)) - 1
                    p.line("mul.f32 %f6, %f5, 0fC038AA3B;"); // -2 * 1.44269504 = -2.88539008
                    p.line("ex2.approx.f32 %f6, %f6;");
                    p.line("add.f32 %f6, %f6, 0f3F800000;");
                    p.line("div.rn.f32 %f6, 0f40000000, %f6;"); // 2 / (1 + e^-2v)
                    p.line("mul.f32 %f5, %f2, 0f3F000000;"); // 0.5 * g
                    p.line("mul.f32 %f5, %f5, %f6;"); // 0.5 * g * (1 + tanh(v))
                    p.line("mul.f32 %f5, %f5, %f4;");

                    p.lbl(&l_act_done);
                    match c {
                        0 => p.line(&format!("selp.f32 {}, %f5, 0f00000000, %p1;", rg)),
                        1 => {
                            p.line("and.pred %p2, %p1, %p7;");
                            p.line(&format!("selp.f32 {}, %f5, 0f00000000, %p2;", rg));
                        }
                        2 => {
                            p.line("and.pred %p2, %p1, %p8;");
                            p.line(&format!("selp.f32 {}, %f5, 0f00000000, %p2;", rg));
                        }
                        _ => {
                            p.line("and.pred %p2, %p1, %p6;");
                            p.line(&format!("selp.f32 {}, %f5, 0f00000000, %p2;", rg));
                        }
                    }
                }

                let skip_wf32 = p.next_lbl(&format!("skip_wf32_{}_{}_{}", tj, ti, row_idx));
                let skip_sk_st = p.next_lbl(&format!("sk_st_{}_{}_{}", tj, ti, row_idx));
                p.line(&format!("@!%p_splitk bra {};", skip_sk_st));
                p.line(&format!("@!%p1 bra {};", skip_wf32));
                if is_streamk {
                    p.line("sub.u32 %r30, %r29, %m_base;");
                    p.line("sub.u32 %r31, %r28, %n_base;");
                    p.line(&format!("mad.lo.u32 %r30, %r30, {}, %r31;", bn));
                    p.line("mul.wide.u32 %rd0, %r30, 4;");
                } else {
                    p.line("mad.wide.u32 %rd0, %r29, %N, 0;");
                    p.line("cvt.u64.u32 %rd1, %r28;");
                    p.line("add.u64 %rd0, %rd0, %rd1;");
                    p.line("shl.b64 %rd0, %rd0, 2;");
                }
                let emit_guarded_st_v2_or_scalar =
                    |p: &mut PtxBuf, ptr_reg: &str, r0: &str, r1: &str, r2: &str, r3: &str, tag: &str| {
                        let slow = p.next_lbl(&format!("sks_{}", tag));
                        let dn = p.next_lbl(&format!("skd_{}", tag));
                        p.line(&format!("@!%p9 bra {};", slow));
                        p.line(&format!("st.global.v2.f32 [{}], {{{}, {}}};", ptr_reg, r0, r1));
                        p.line(&format!("st.global.v2.f32 [{}+32], {{{}, {}}};", ptr_reg, r2, r3));
                        p.line(&format!("bra {};", dn));
                        p.lbl(&slow);
                        p.line(&format!("st.global.f32 [{}], {};", ptr_reg, r0));
                        p.line(&format!("@%p7 st.global.f32 [{}+4], {};", ptr_reg, r1));
                        p.line(&format!("@%p8 st.global.f32 [{}+32], {};", ptr_reg, r2));
                        p.line(&format!("@%p6 st.global.f32 [{}+36], {};", ptr_reg, r3));
                        p.lbl(&dn);
                    };
                p.line("add.u64 %rd1, %rd_of32, %rd0;");
                if is_streamk {
                    p.line(&format!(
                        "st.global.v2.f32 [%rd1], {{%resg{}, %resg{}}};",
                        co + base_k,
                        co + base_k + 1
                    ));
                    p.line(&format!(
                        "st.global.v2.f32 [%rd1+32], {{%resg{}, %resg{}}};",
                        co + base_k + 2,
                        co + base_k + 3
                    ));
                    p.line("add.u64 %rd1, %rd_oq8, %rd0;");
                    p.line(&format!(
                        "st.global.v2.f32 [%rd1], {{%resu{}, %resu{}}};",
                        co + base_k,
                        co + base_k + 1
                    ));
                    p.line(&format!(
                        "st.global.v2.f32 [%rd1+32], {{%resu{}, %resu{}}};",
                        co + base_k + 2,
                        co + base_k + 3
                    ));
                } else {
                    emit_guarded_st_v2_or_scalar(
                        p,
                        "%rd1",
                        &format!("%resg{}", co + base_k),
                        &format!("%resg{}", co + base_k + 1),
                        &format!("%resg{}", co + base_k + 2),
                        &format!("%resg{}", co + base_k + 3),
                        &format!("sg_{}_{}_{}", tj, ti, row_idx),
                    );
                    p.line("add.u64 %rd1, %rd_oq8, %rd0;");
                    emit_guarded_st_v2_or_scalar(
                        p,
                        "%rd1",
                        &format!("%resu{}", co + base_k),
                        &format!("%resu{}", co + base_k + 1),
                        &format!("%resu{}", co + base_k + 2),
                        &format!("%resu{}", co + base_k + 3),
                        &format!("su_{}_{}_{}", tj, ti, row_idx),
                    );
                }
                p.line(&format!("bra {};", skip_wf32));
                p.lbl(&skip_sk_st);
                p.line("not.pred %p2, %p_fwht;");
                p.line("and.pred %p2, %p_wf32, %p2;");
                p.line(&format!("@!%p2 bra {};", skip_wf32));
                p.line(&format!("@!%p1 bra {};", skip_wf32));
                p.line("mad.wide.u32 %rd0, %r29, %N, 0;");
                p.line("cvt.u64.u32 %rd1, %r28;");
                p.line("add.u64 %rd0, %rd0, %rd1;");
                p.line("shl.b64 %rd0, %rd0, 2;");
                p.line("add.u64 %rd0, %rd_of32, %rd0;");
                emit_guarded_st_v2_or_scalar(
                    p,
                    "%rd0",
                    &format!("%resg{}", co + base_k),
                    &format!("%resg{}", co + base_k + 1),
                    &format!("%resg{}", co + base_k + 2),
                    &format!("%resg{}", co + base_k + 3),
                    &format!("wf_{}_{}_{}", tj, ti, row_idx),
                );
                p.lbl(&skip_wf32);
            }
        }
    }

    // Dynamic symmetric i8 epilogue (`write_i8`)
    let skip_wi8 = p.next_lbl("skip_wi8");
    if bn == 128 {
        let no_fwht_ep = p.next_lbl("no_fwht_swiglu");
        p.line("or.pred %p0, %p_wi8, %p_wf32;");
        p.line("and.pred %p0, %p0, %p_fwht;");
        p.line(&format!("@!%p0 bra {};", no_fwht_ep));

        p.line("bar.sync 0;");
        for ti in 0..tm {
            p.line(&format!(
                "mul.lo.u32 %r32, %warp_m, {}; add.u32 %r32, %r32, {}; add.u32 %r32, %r32, %grp_id;",
                wm,
                ti * 16
            ));
            for (row_idx, base_k) in [(0usize, 0usize), (1usize, 4usize)] {
                if row_idx > 0 {
                    p.line("add.u32 %r32, %r32, 8;");
                }
                for tj in 0..tn {
                    let co = ((ti * tn + tj) * 8) as usize;
                    p.line(&format!(
                        "mad.lo.u32 %r33, %warp_n, {}, {}; add.u32 %r33, %r33, %t_col_pair;",
                        wn,
                        tj * 16
                    ));
                    p.line("shl.b32 %r34, %r32, 9; shl.b32 %r35, %r33, 2; add.u32 %r34, %r34, %r35; cvt.u64.u32 %rd0, %r34; add.u64 %rd0, %rd_sa_base, %rd0;");
                    p.line(&format!(
                        "st.shared.v2.f32 [%rd0], {{%resg{}, %resg{}}};",
                        co + base_k,
                        co + base_k + 1
                    ));
                    p.line(&format!(
                        "st.shared.v2.f32 [%rd0+32], {{%resg{}, %resg{}}};",
                        co + base_k + 2,
                        co + base_k + 3
                    ));
                }
            }
        }
        p.line("bar.sync 0;");

        p.line("selp.u32 %r30, 128, 32, %p_out_g128;");
        p.line("add.u32 %r31, %N, %r30; sub.u32 %r31, %r31, 1; div.u32 %r31, %r31, %r30;");
        p.line("mul.wide.u32 %rd0, %M, %N; add.u64 %rd0, %rd0, 255; and.b64 %rd0, %rd0, -256; add.u64 %rd_out_sc, %rd_oq8, %rd0;");
        p.line("shr.u32 %r32, %ltid, 5;"); // linear warp_id 0..total_warps-1
        p.line("shl.b32 %r37, %lane, 2; add.u32 %r37, %r37, %n_base;"); // global col = n_base + lane * 4
        let total_warps = warps_m * warps_n;
        let row_iters = bm / total_warps;
        for it in 0..row_iters {
            p.line(&format!("add.u32 %r33, %r32, {};", it * total_warps)); // row_local
            p.line("add.u32 %r34, %m_base, %r33;"); // gm
            p.line("setp.lt.u32 %p1, %r34, %M;");
            p.line("shl.b32 %r35, %r33, 9; shl.b32 %r36, %lane, 4; add.u32 %r35, %r35, %r36;");
            p.line("cvt.u64.u32 %rd0, %r35; add.u64 %rd0, %rd_sa_base, %rd0;");
            p.line("ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];");
            p.emit_fwht_128_4f("%f0", "%f1", "%f2", "%f3", "%lane", "%f8", "%f9", "%f10", "%r36", "%p2");

            let fw_sk_f32 = p.next_lbl(&format!("fwht_gu_sk32_{}", it));
            p.line("and.pred %p2, %p_wf32, %p1;");
            p.line(&format!("@!%p2 bra {};", fw_sk_f32));
            p.line("mad.wide.u32 %rd0, %r34, %N, 0; cvt.u64.u32 %rd1, %r37; add.u64 %rd0, %rd0, %rd1; shl.b64 %rd0, %rd0, 2; add.u64 %rd0, %rd_of32, %rd0;");
            p.line("st.global.v4.f32 [%rd0], {%f0, %f1, %f2, %f3};");
            p.lbl(&fw_sk_f32);

            let fw_sk_i8 = p.next_lbl(&format!("fwht_gu_ski8_{}", it));
            p.line(&format!("@!%p_wi8 bra {};", fw_sk_i8));
            for c in 0..4 {
                p.line(&format!("abs.f32 %f{}, %f{};", 4 + c, c));
            }
            p.line("max.f32 %f4, %f4, %f5; max.f32 %f6, %f6, %f7; max.f32 %f4, %f4, %f6;");
            let fw_no128 = p.next_lbl(&format!("fwht_gu_n128_{}", it));
            let fw_rdo = p.next_lbl(&format!("fwht_gu_rdo_{}", it));
            p.line(&format!("@!%p_out_g128 bra {};", fw_no128));
            p.emit_warp_reduce_f32("%f4", "%f5", "max.f32", 16);
            p.line(&format!("bra {};", fw_rdo));
            p.lbl(&fw_no128);
            p.emit_warp_reduce_f32("%f4", "%f5", "max.f32", 4);
            p.lbl(&fw_rdo);

            p.line("div.rn.f32 %f5, %f4, 0f42FE0000;");
            p.line("setp.gt.f32 %p2, %f4, 0f00000000; div.rn.f32 %f6, 0f42FE0000, %f4; selp.f32 %f6, %f6, 0f00000000, %p2;");
            for c in 0..4 {
                p.line(&format!("mul.f32 %f7, %f{}, %f6;", c));
                p.emit_round_i8(&format!("%r{}", 38 + c), "%f7", "%f8", "%f9", "%p2");
            }
            p.line(&format!("@!%p1 bra {};", fw_sk_i8));
            p.line("and.b32 %r42, %r38, 255; bfi.b32 %r42, %r39, %r42, 8, 8; bfi.b32 %r42, %r40, %r42, 16, 8; bfi.b32 %r42, %r41, %r42, 24, 8;");
            p.line("mad.wide.u32 %rd0, %r34, %N, %rd_oq8; cvt.u64.u32 %rd1, %r37; add.u64 %rd0, %rd0, %rd1;");
            p.line("st.global.u32 [%rd0], %r42;");

            p.line("setp.eq.u32 %p2, %lane, 0; and.b32 %r43, %lane, 7; setp.eq.u32 %p3, %r43, 0;");
            p.line("selp.u32 %r43, 0, %r43, %p_out_g128;"); // reuse check
            p.line("and.pred %p4, %p2, %p_out_g128; not.pred %p5, %p_out_g128; and.pred %p5, %p3, %p5; or.pred %p2, %p4, %p5;");
            let fw_sk_sc = p.next_lbl(&format!("fwht_gu_sksc_{}", it));
            p.line(&format!("@!%p2 bra {};", fw_sk_sc));
            p.line("shr.u32 %r43, %n_base, 7; shr.u32 %r44, %n_base, 5; shr.u32 %r45, %lane, 3; add.u32 %r44, %r44, %r45;");
            p.line("selp.u32 %r43, %r43, %r44, %p_out_g128;");
            p.line("mad.lo.u32 %r44, %r34, %r31, %r43; mul.wide.u32 %rd0, %r44, 4; add.u64 %rd0, %rd_out_sc, %rd0;");
            p.line("st.global.f32 [%rd0], %f5;");
            p.lbl(&fw_sk_sc);
            p.lbl(&fw_sk_i8);
        }
        p.line(&format!("bra {};", skip_wi8));
        p.lbl(&no_fwht_ep);
    }
    p.line(&format!("@!%p_wi8 bra {};", skip_wi8));

    // out_group_size = out_g128 ? 128 : 32
    p.line("selp.u32 %r30, 128, 32, %p_out_g128;");
    p.line("add.u32 %r31, %N, %r30;");
    p.line("sub.u32 %r31, %r31, 1;");
    p.line("div.u32 %r31, %r31, %r30;"); // n_out_groups in %r31
    p.line("mul.wide.u32 %rd0, %M, %N;");
    p.line("add.u64 %rd0, %rd0, 255;");
    p.line("and.b64 %rd0, %rd0, -256;");
    p.line("add.u64 %rd_out_sc, %rd_oq8, %rd0;");

    p.line("bar.sync 0;");
    for ti in 0..tm {
        for (row_idx, base_k) in [(0usize, 0usize), (1usize, 4usize)] {
            p.line("mov.f32 %f0, 0f00000000;");
            for tj in 0..tn {
                let co = ((ti * tn + tj) * 8) as usize;
                for c in 0..4 {
                    p.line(&format!("abs.f32 %f1, %resg{};", co + base_k + c));
                    p.line("max.f32 %f0, %f0, %f1;");
                }
            }
            p.line("shfl.sync.bfly.b32 %f1, %f0, 1, 31, 4294967295;");
            p.line("max.f32 %f0, %f0, %f1;");
            p.line("shfl.sync.bfly.b32 %f1, %f0, 2, 31, 4294967295;");
            p.line("max.f32 %f0, %f0, %f1;");

            // Save warp max into smem_a[row_local * warps_n + warp_n] (for out_g128)
            p.line(&format!("mul.lo.u32 %r32, %warp_m, {};", wm));
            p.line(&format!(
                "add.u32 %r32, %r32, {};",
                ti * 16 + row_idx as u32 * 8
            ));
            p.line("add.u32 %r32, %r32, %grp_id;"); // row_local (0..BM-1)
            p.line(&format!("mad.lo.u32 %r33, %r32, {}, %warp_n;", warps_n));
            p.line("mul.wide.u32 %rd0, %r33, 4;");
            p.line("add.u64 %rd0, %rd_sa_base, %rd0;");
            p.line("setp.eq.u32 %p0, %t_in_grp, 0;");
            if wn == 16 {
                // Both out_g128 (8 warps) and out_g32 (2 warps of wn=16) reduce via smem_a
                p.line("@%p0 st.shared.f32 [%rd0], %f0;");
            } else {
                p.line("and.pred %p0, %p0, %p_out_g128;");
                p.line("@%p0 st.shared.f32 [%rd0], %f0;");
            }
            p.line(&format!("mov.f32 %sx{}, %f0;", (ti as usize) * 2 + row_idx));
        }
    }

    if wn == 16 {
        p.line("bar.sync 0;");
    } else {
        let skip_amax_bar = p.next_lbl("skip_amax_bar");
        p.line(&format!("@!%p_out_g128 bra {};", skip_amax_bar));
        p.line("bar.sync 0;");
        p.lbl(&skip_amax_bar);
    }

    for ti in 0..tm {
        for (row_idx, base_k) in [(0usize, 0usize), (1usize, 4usize)] {
            p.line(&format!("mul.lo.u32 %r32, %warp_m, {};", wm));
            p.line(&format!(
                "add.u32 %r32, %r32, {};",
                ti * 16 + row_idx as u32 * 8
            ));
            p.line("add.u32 %r32, %r32, %grp_id;"); // row_local
            p.line("add.u32 %r34, %m_base, %r32;"); // gm
            p.line("setp.lt.u32 %p1, %r34, %M;");

            // Compute amax across warps if out_g128 (or warp pair for wn=16 out_g32)
            p.line(&format!("mov.f32 %f0, %sx{};", (ti as usize) * 2 + row_idx));
            p.line(&format!("mul.lo.u32 %r33, %r32, {};", warps_n));
            if wn == 16 {
                let done_max = p.next_lbl(&format!("done_max_{}_{}", ti, row_idx));
                let g32_pair = p.next_lbl(&format!("g32_pair_{}_{}", ti, row_idx));
                p.line(&format!("@!%p_out_g128 bra {};", g32_pair));
                p.line("mul.wide.u32 %rd0, %r33, 4;");
                p.line("add.u64 %rd0, %rd_sa_base, %rd0;");
                p.line("mov.f32 %f0, 0f00000000;");
                for wni in 0..warps_n {
                    p.line(&format!("ld.shared.f32 %f1, [%rd0+{}];", wni * 4));
                    p.line("max.f32 %f0, %f0, %f1;");
                }
                p.line(&format!("bra {};", done_max));
                p.lbl(&g32_pair);
                p.line("and.b32 %r35, %warp_n, -2;");
                p.line("add.u32 %r33, %r33, %r35;");
                p.line("mul.wide.u32 %rd0, %r33, 4;");
                p.line("add.u64 %rd0, %rd_sa_base, %rd0;");
                p.line("ld.shared.f32 %f0, [%rd0];");
                p.line("ld.shared.f32 %f1, [%rd0+4];");
                p.line("max.f32 %f0, %f0, %f1;");
                p.lbl(&done_max);
            } else {
                let skip_g128_max = p.next_lbl(&format!("skip_g128_max_{}_{}", ti, row_idx));
                p.line(&format!("@!%p_out_g128 bra {};", skip_g128_max));
                p.line("mul.wide.u32 %rd0, %r33, 4;");
                p.line("add.u64 %rd0, %rd_sa_base, %rd0;");
                p.line("mov.f32 %f0, 0f00000000;");
                for wni in 0..warps_n {
                    p.line(&format!("ld.shared.f32 %f1, [%rd0+{}];", wni * 4));
                    p.line("max.f32 %f0, %f0, %f1;");
                }
                p.lbl(&skip_g128_max);
            }

            // d = amax / 127.0, id = (amax > 0) ? (127.0 / amax) : 0.0
            p.line("div.rn.f32 %f2, %f0, 0f42FE0000;"); // 127.0 = 0x42FE0000
            p.line("setp.gt.f32 %p2, %f0, 0f00000000;");
            p.line("div.rn.f32 %f3, 0f42FE0000, %f0;");
            p.line("selp.f32 %f3, %f3, 0f00000000, %p2;");

            // Store scale d
            p.line("shr.u32 %r35, %n_base, 7;"); // g_idx for g128
            p.line(&format!("mad.lo.u32 %r36, %warp_n, {}, %n_base;", wn));
            p.line("shr.u32 %r36, %r36, 5;"); // g_idx for g32
            p.line("selp.u32 %r35, %r35, %r36, %p_out_g128;");
            p.line("setp.eq.u32 %p3, %warp_n, 0;");
            if wn == 16 {
                p.line("and.b32 %r36, %warp_n, 1;");
                p.line("setp.eq.u32 %p5, %r36, 0;");
                p.line("not.pred %p4, %p_out_g128;");
                p.line("and.pred %p4, %p4, %p5;");
            } else {
                p.line("not.pred %p4, %p_out_g128;");
            }
            p.line("or.pred %p3, %p3, %p4;");
            p.line("setp.eq.u32 %p4, %t_in_grp, 0;");
            p.line("and.pred %p3, %p3, %p4;");
            p.line("and.pred %p3, %p3, %p1;");
            p.line("setp.lt.u32 %p4, %r35, %r31;");
            p.line("and.pred %p3, %p3, %p4;");
            let skip_dsc = p.next_lbl(&format!("skip_dsc_{}_{}", ti, row_idx));
            p.line(&format!("@!%p3 bra {};", skip_dsc));
            p.line("mad.lo.u32 %r37, %r34, %r31, %r35;");
            p.line("mul.wide.u32 %rd0, %r37, 4;");
            p.line("add.u64 %rd0, %rd_out_sc, %rd0;");
            p.line("st.global.f32 [%rd0], %f2;");
            p.lbl(&skip_dsc);

            // Quantize & pack 16 bytes per tj -> st.global.v4.u32
            for tj in 0..tn {
                let co = ((ti * tn + tj) * 8) as usize;
                for c in 0..4 {
                    p.line(&format!("mul.f32 %f4, %resg{}, %f3;", co + base_k + c));
                    p.emit_round_i8(&format!("%r{}", 10 + c), "%f4", "%f5", "%f6", "%p4");
                }
                p.emit_pack_16_i8_lanes(
                    "%r10", "%r11", "%r12", "%r13", "%r14", "%r15", "%r16", "%r17", "%r18", "%r19",
                );
                p.line(&format!("mad.lo.u32 %r37, %warp_n, {}, %n_base;", wn));
                p.line(&format!("add.u32 %r37, %r37, {};", tj * 16));
                p.line("setp.eq.u32 %p3, %t_in_grp, 0;");
                p.line("setp.lt.u32 %p4, %r37, %N;");
                p.line("and.pred %p3, %p3, %p4;");
                p.line("and.pred %p3, %p3, %p1;");
                let skip_st16 = p.next_lbl(&format!("skip_st16_{}_{}_{}", ti, row_idx, tj));
                let slow_st16 = p.next_lbl(&format!("slow_st16_{}_{}_{}", ti, row_idx, tj));
                p.line(&format!("@!%p3 bra {};", skip_st16));
                p.line("mad.wide.u32 %rd0, %r34, %N, %rd_oq8;");
                p.line("cvt.u64.u32 %rd1, %r37;");
                p.line("add.u64 %rd0, %rd0, %rd1;");
                p.line("and.b32 %r38, %N, 15; setp.ne.u32 %p4, %r38, 0;");
                p.line(&format!("@%p4 bra {};", slow_st16));
                p.line("st.global.v4.u32 [%rd0], {%r14, %r15, %r16, %r17};");
                p.line(&format!("bra {};", skip_st16));
                p.lbl(&slow_st16);
                for (word_idx, reg) in ["%r14", "%r15", "%r16", "%r17"].iter().enumerate() {
                    for b in 0..4usize {
                        let col_off = word_idx * 4 + b;
                        p.line(&format!("add.u32 %r38, %r37, {}; setp.lt.u32 %p4, %r38, %N;", col_off));
                        if b == 0 {
                            p.line(&format!("@%p4 st.global.u8 [%rd0+{}], {};", col_off, reg));
                        } else {
                            p.line(&format!("shr.u32 %r39, {}, {}; @%p4 st.global.u8 [%rd0+{}], %r39;", reg, b * 8, col_off));
                        }
                    }
                }
                p.lbl(&skip_st16);
            }
        }
    }

    p.lbl(&skip_wi8);
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
        if is_streamk {
            emit_clk_flush(p, 2);
        }
    }
    if is_streamk {
        p.lbl(&sk_tile_next);
        p.line("add.u32 %split_k, %split_k, 1;");
        p.line("and.b32 %r0, %split_k, 65535;");
        p.line("shr.u32 %r1, %split_k, 16;");
        p.line("setp.lt.u32 %p0, %r0, %r1;");
        p.line("@%p0 bar.sync 0;");
        p.line(&format!("@%p0 bra {};", sk_tile_loop));
    }
    if profile_clocks && !is_streamk {
        emit_clk_flush(p, 2);
    }
    p.lbl(&exit_lbl);
    p.line("ret;");
    p.raw("}\n");
}

/// Emits dense GEMM kernel `gemm_i8_tc_{m32,m64}`.
pub(super) fn emit_gemm_i8_tc(p: &mut PtxBuf, cfg: GemmTileConfig, arch: &CudaArchProfile, profile_clocks: bool) {
    emit_gemm_i8_tc_impl(p, cfg, arch, false, profile_clocks);
}

/// Emits fused QKV (or KV-only when `Nq == 0`) GEMM kernel `gemm_qkv_i8_tc_{m32,m64}`.
pub(super) fn emit_gemm_qkv_i8_tc(
    p: &mut PtxBuf,
    cfg: GemmTileConfig,
    arch: &CudaArchProfile,
    profile_clocks: bool,
) {
    emit_gemm_i8_tc_impl(p, cfg, arch, true, profile_clocks);
}

