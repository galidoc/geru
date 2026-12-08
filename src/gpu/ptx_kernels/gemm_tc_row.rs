// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! PTX emitters for per-row scaled Tensor Core IMMA GEMM, QKV, and fused SwiGLU kernels.

use super::buf::*;
use super::config::*;

/// Emits dedicated pure-`.s32` All-Row (`GpuTcI8Row` = encoding 8) `128x128` Tensor Core GEMM /
/// fused QKV kernel (`gemm_i8_tc_row_m128` / `gemm_qkv_i8_tc_row_m128`).
///
/// Accumulates the entire `K` loop solely in `.s32` `%acc<32>` with zero inner `%res` FP32
/// conversion/scaling inside the loop, applying `scale_x[row] * scale_w[col]` once in the epilogue.
pub(super) fn emit_gemm_i8_tc_row_m128_impl(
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
    let total_smem_bytes = gemm_tc_smem_bytes_for_profile(&cfg, arch, false);
    let use_dyn_smem = total_smem_bytes > 49152;
    let norm_step_b = bk_blocks * 512;
    let bk_u4_shift = bk_u4.trailing_zeros();

    let use_256_row_ident =
        local_size == 256 && bm == 128 && bn == 128 && bk == 64 && a_iters == 2 && b_iters == 2;
    let stream_a_pingpong = tm > 2;
    let skip_pre_regs = is_ampere_plus && multi_stage_cp && !is_qkv && bn == 32;
    let afrag_regs = if stream_a_pingpong { 8 } else { (tm * 4).max(4) };
    let ka_cnt = if use_256_row_ident { 1 } else { a_iters.max(1) };
    let bl_cnt = if use_256_row_ident { 1 } else { b_iters.max(1) };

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
    } else {
        p.raw("    .param .u64 p_w_ptr,");
        p.raw("    .param .u64 p_x_i8_ptr,");
        p.raw("    .param .u64 p_bias_ptr,");
        p.raw("    .param .u64 p_out_ptr,");
        p.raw("    .param .u32 p_M,");
        p.raw("    .param .u32 p_N,");
        p.raw("    .param .u32 p_K,");
    }
    if profile_clocks {
        p.raw("    .param .u32 p_flags,");
        p.raw("    .param .u64 p_clock_prof_ptr");
    } else {
        p.raw("    .param .u32 p_flags");
    }
    p.raw(")");
    p.raw("{");
    if !use_dyn_smem {
        p.line(&format!(".shared .align 16 .b8 smem[{}];", total_smem_bytes));
    }

    p.line(".reg .pred %p<12>;");
    p.line(".reg .pred %p_add_res, %p_act_row, %p_next, %p_splitk, %p_not_splitk, %p_bias;");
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
    p.line(".reg .u32 %M, %N, %K, %flags, %n_blocks, %total_n16, %nt16_base;");
    p.line(".reg .u32 %r_sa_stg, %r_sb_stg, %r_sa_nstg, %r_sb_nstg, %b_base, %b_end, %split_k, %slice_id, %n_super, %cur_b;");
    p.line(&format!(
        ".reg .u32 %ka<{}>, %bl<{}>, %r_sa_st<{}>, %r_sb_st<{}>;",
        ka_cnt,
        bl_cnt,
        ka_cnt,
        bl_cnt
    ));
    p.line(".reg .u32 %r_ldma0, %r_ldmb0;");
    if is_qkv {
        p.line(".reg .u32 %Nq, %Nk, %Nv, %q_tiles, %k_tiles, %v_tiles, %qk_tiles;");
    }
    p.line(".reg .u32 %r<44>;");
    p.line(".reg .u64 %rd_w, %rd_x, %rd_bias, %rd_out, %rd_x_sc, %rd_sa_base, %rd<16>;");
    if is_ampere_plus {
        p.line(".reg .b64 %pol_act, %pol_w;");
    }
    p.line(&format!(".reg .u64 %rd_ga<{}>, %rd_gb<{}>;", a_iters.max(1), b_iters.max(1)));
    p.line(&format!(".reg .s32 %acc<{}>;", (n_tiles_acc * 8).max(8)));
    p.line(".reg .f32 %sw<8>, %f<16>;");
    p.line(&format!(".reg .b32 %afrag<{}>;", afrag_regs));
    p.line(&format!(".reg .b32 %bfrag<{}>;", (tn * 4).max(4)));
    if !skip_pre_regs {
        p.line(&format!(".reg .u32 %pre_a<{}>;", (a_iters * 4).max(4)));
        p.line(&format!(".reg .u32 %pre_b<{}>;", (b_iters * 4).max(4)));
    }
    if profile_clocks {
        emit_clk_decls(p);
    }

    let exit_lbl = p.next_lbl("r128_exit");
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

        let l_k = p.next_lbl("r128_qkv_k");
        let l_v = p.next_lbl("r128_qkv_v");
        let l_sel_done = p.next_lbl("r128_qkv_done");
        p.line("setp.lt.u32 %p0, %n_tile, %q_tiles;");
        p.line(&format!("@!%p0 bra {};", l_k));
        p.line("ld.param.u64 %rd_w, [p_wq_ptr];");
        p.line("mov.u32 %N, %Nq;");
        p.line("mov.u32 %r0, %n_tile;");
        p.line(&format!("bra {};", l_sel_done));

        p.lbl(&l_k);
        p.line("setp.lt.u32 %p0, %n_tile, %qk_tiles;");
        p.line(&format!("@!%p0 bra {};", l_v));
        p.line("ld.param.u64 %rd_w, [p_wk_ptr];");
        p.line("mov.u32 %N, %Nk;");
        p.line("sub.u32 %r0, %n_tile, %q_tiles;");
        p.line(&format!("bra {};", l_sel_done));

        p.lbl(&l_v);
        p.line("ld.param.u64 %rd_w, [p_wv_ptr];");
        p.line("mov.u32 %N, %Nv;");
        p.line("sub.u32 %r0, %n_tile, %qk_tiles;");

        p.lbl(&l_sel_done);
        p.line(&format!("mul.lo.u32 %n_base, %r0, {};", bn));
        p.line("setp.ge.u32 %p0, %n_base, %N;");
        p.line(&format!("@%p0 bra {};", exit_lbl));
        p.line("shr.u32 %warp_id, %ltid, 5;");
        p.line("and.b32 %lane, %ltid, 31;");
        let sh = warps_n.trailing_zeros();
        p.line(&format!("shr.u32 %warp_m, %warp_id, {};", sh));
        p.line(&format!("and.b32 %warp_n, %warp_id, {};", warps_n - 1));
        p.line("shr.u32 %grp_id, %lane, 2;");
        p.line("and.b32 %t_in_grp, %lane, 3;");
        p.line("shl.b32 %t_col_pair, %t_in_grp, 1;");
        p.line("setp.ne.u32 %p_add_res, %M, %M;");
        p.line("and.b32 %r0, %flags, 1;");
        p.line("setp.ne.u32 %p_act_row, %r0, 0;");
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
        p.line("and.b32 %r0, %flags, 32;");
        p.line("setp.ne.u32 %p_act_row, %r0, 0;");
    }

    p.line("shr.u32 %n_blocks, %K, 5;");
    p.line("add.u32 %total_n16, %N, 15;");
    p.line("shr.u32 %total_n16, %total_n16, 4;");
    p.line("shr.u32 %nt16_base, %n_base, 4;");

    // Deterministic Split-K along 128-element super-tiles (%nctaid.z > 1)
    p.line("mov.u32 %split_k, %nctaid.z;");
    p.line("setp.gt.u32 %p_splitk, %split_k, 1;");
    p.line("not.pred %p_not_splitk, %p_splitk;");
    p.line("and.pred %p_add_res, %p_add_res, %p_not_splitk;");
    p.line("mov.u32 %b_base, 0;");
    p.line("mov.u32 %b_end, %n_blocks;");
    let split_skip_lbl = p.next_lbl("r128_split_skip");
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

    for idx in 0..(n_tiles_acc * 8) {
        p.line(&format!("mov.s32 %acc{}, 0;", idx));
    }

    for i in 0..a_iters {
        let ii = i as usize;
        p.line(&format!("add.u32 %r0, %ltid, {};", i * local_size));
        if a_iters * local_size > a_u4_total {
            p.line(&format!("setp.lt.u32 %p_a_ltid{}, %r0, {};", ii, a_u4_total));
        }
        p.line(&format!("shr.u32 %r1, %r0, {};", bk_u4_shift));
        p.line("add.u32 %r3, %m_base, %r1;");
        p.line(&format!("setp.lt.u32 %p_a_row{}, %r3, %M;", ii));
        if a_iters * local_size > a_u4_total {
            p.line(&format!("and.pred %p_a_row{}, %p_a_row{}, %p_a_ltid{};", ii, ii, ii));
        }
        if use_256_row_ident && i == 1 {
            // Structural identity (local_size=256, bm=128, bk=64): %ka1 == %ka0, %r_sa_st1 == %r_sa_st0 + 4096
            p.line("mad.wide.u32 %rd0, %r3, %K, %rd_x;");
            p.line("cvt.u64.u32 %rd1, %ka0;");
            p.line("add.u64 %rd_ga1, %rd0, %rd1;");
        } else {
            p.line(&format!("and.b32 %r2, %r0, {};", bk_u4 - 1));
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
    }

    let smem_a_bytes = num_stages * a_stage_bytes;
    p.line("mad.lo.u32 %r10, %K, 16, 64;");
    for i in 0..b_iters {
        let ii = i as usize;
        p.line(&format!("add.u32 %r0, %ltid, {};", i * local_size));
        if b_iters * local_size > b_u4_total {
            p.line(&format!("setp.lt.u32 %p_b_ltid{}, %r0, {};", ii, b_u4_total));
        }
        p.line("and.b32 %r1, %r0, 1;");
        p.line("shr.u32 %r2, %r0, 1;");
        p.line("and.b32 %r2, %r2, 15;");
        p.line("shr.u32 %r3, %r0, 5;");
        p.line(&format!("shr.u32 %r12, %r3, {};", bk_blocks.trailing_zeros()));
        p.line("add.u32 %r4, %nt16_base, %r12;");
        p.line(&format!("setp.lt.u32 %p_b_nok{}, %r4, %total_n16;", ii));
        if b_iters * local_size > b_u4_total {
            p.line(&format!("and.pred %p_b_nok{}, %p_b_nok{}, %p_b_ltid{};", ii, ii, ii));
        }
        let bl_idx = if use_256_row_ident && i == 1 { 0 } else { ii };
        if !(use_256_row_ident && i == 1) {
            p.line(&format!("and.b32 %r5, %r3, {};", bk_blocks - 1));
            p.line(&format!("add.u32 %bl{}, %b_base, %r5;", ii));

            p.line("shl.b32 %r6, %r12, 4;");
            p.line("add.u32 %r6, %r6, %r2;");
            p.line("shl.b32 %r7, %r5, 1;");
            p.line("add.u32 %r7, %r7, %r1;");
            p.line("shl.b32 %r7, %r7, 4;");
            emit_xor_swizzle_k16(p, bk, "%r6", "%r7", "%r9", "%r13");
            p.line(&format!("mad.lo.u32 %r8, %r6, {}, %r7;", b_stride));
            p.line(&format!("add.u32 %r_sb_st{}, %r8, {};", ii, smem_a_bytes));
        }

        // Pure GpuTcI8Row GMEM pointer
        p.line("mad.wide.u32 %rd0, %r4, %r10, %rd_w;");
        p.line(&format!("shl.b32 %r8, %bl{}, 9;", bl_idx));
        p.line("shl.b32 %r9, %r2, 5;");
        p.line("add.u32 %r8, %r8, %r9;");
        p.line("shl.b32 %r9, %r1, 4;");
        p.line("add.u32 %r8, %r8, %r9;");
        p.line("add.u32 %r8, %r8, 64;");
        p.line("cvt.u64.u32 %rd1, %r8;");
        p.line(&format!("add.u64 %rd_gb{}, %rd0, %rd1;", ii));
    }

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

    let emit_advance_ptrs = |p: &mut PtxBuf| {
        for i in 0..ka_cnt {
            p.line(&format!("add.u32 %ka{}, %ka{}, {};", i, i, bk));
        }
        for i in 0..a_iters {
            p.line(&format!("add.u64 %rd_ga{}, %rd_ga{}, {};", i, i, bk));
        }
        for i in 0..bl_cnt {
            p.line(&format!("add.u32 %bl{}, %bl{}, {};", i, i, bk_blocks));
        }
        for i in 0..b_iters {
            p.line(&format!("add.u64 %rd_gb{}, %rd_gb{}, {};", i, i, norm_step_b));
        }
    };

    let emit_load_a_to_regs = |p: &mut PtxBuf| {
        if use_256_row_ident {
            p.line("setp.lt.u32 %p1, %ka0, %K;");
            for i in 0..2usize {
                let r_off = i * 4;
                let (r0, r1, r2, r3) = (
                    format!("%pre_a{}", r_off),
                    format!("%pre_a{}", r_off + 1),
                    format!("%pre_a{}", r_off + 2),
                    format!("%pre_a{}", r_off + 3),
                );
                p.line(&format!("mov.u32 {}, 0; mov.u32 {}, 0; mov.u32 {}, 0; mov.u32 {}, 0;", r0, r1, r2, r3));
                p.line(&format!("and.pred %p0, %p1, %p_a_row{};", i));
                p.line(&format!("@%p0 ld.global.nc.v4.u32 {{{}, {}, {}, {}}}, [%rd_ga{}];", r0, r1, r2, r3, i));
            }
        } else {
            for i in 0..a_iters {
                let ii = i as usize;
                let r_off = ii * 4;
                let (r0, r1, r2, r3) = (
                    format!("%pre_a{}", r_off),
                    format!("%pre_a{}", r_off + 1),
                    format!("%pre_a{}", r_off + 2),
                    format!("%pre_a{}", r_off + 3),
                );
                p.line(&format!("mov.u32 {}, 0; mov.u32 {}, 0; mov.u32 {}, 0; mov.u32 {}, 0;", r0, r1, r2, r3));
                p.line(&format!("setp.lt.u32 %p0, %ka{}, %K;", ii));
                p.line(&format!("and.pred %p0, %p0, %p_a_row{};", ii));
                p.line(&format!("@%p0 ld.global.nc.v4.u32 {{{}, {}, {}, {}}}, [%rd_ga{}];", r0, r1, r2, r3, ii));
            }
        }
    };
    let emit_store_a_regs = |p: &mut PtxBuf, sa_stg_reg: &str| {
        if use_256_row_ident {
            p.line(&format!("add.u32 %r0, %r_sa_st0, {};", sa_stg_reg));
            p.line("cvt.u64.u32 %rd0, %r0; add.u64 %rd0, %rd_sa_base, %rd0;");
            p.line("st.shared.v4.u32 [%rd0], {%pre_a0, %pre_a1, %pre_a2, %pre_a3};");
            p.line("st.shared.v4.u32 [%rd0+4096], {%pre_a4, %pre_a5, %pre_a6, %pre_a7};");
        } else {
            for i in 0..a_iters {
                let ii = i as usize;
                let r_off = ii * 4;
                p.line(&format!("add.u32 %r0, %r_sa_st{}, {};", ii, sa_stg_reg));
                p.line("cvt.u64.u32 %rd0, %r0; add.u64 %rd0, %rd_sa_base, %rd0;");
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
        }
    };
    let emit_load_b_to_regs = |p: &mut PtxBuf| {
        if use_256_row_ident {
            p.line("setp.lt.u32 %p1, %bl0, %b_end;");
            for i in 0..2usize {
                let r_off = i * 4;
                let (r0, r1, r2, r3) = (
                    format!("%pre_b{}", r_off),
                    format!("%pre_b{}", r_off + 1),
                    format!("%pre_b{}", r_off + 2),
                    format!("%pre_b{}", r_off + 3),
                );
                p.line(&format!("mov.u32 {}, 0; mov.u32 {}, 0; mov.u32 {}, 0; mov.u32 {}, 0;", r0, r1, r2, r3));
                p.line(&format!("and.pred %p0, %p1, %p_b_nok{};", i));
                p.line(&format!("@%p0 ld.global.cs.v4.u32 {{{}, {}, {}, {}}}, [%rd_gb{}];", r0, r1, r2, r3, i));
            }
        } else {
            for i in 0..b_iters {
                let ii = i as usize;
                let r_off = ii * 4;
                let (r0, r1, r2, r3) = (
                    format!("%pre_b{}", r_off),
                    format!("%pre_b{}", r_off + 1),
                    format!("%pre_b{}", r_off + 2),
                    format!("%pre_b{}", r_off + 3),
                );
                p.line(&format!("mov.u32 {}, 0; mov.u32 {}, 0; mov.u32 {}, 0; mov.u32 {}, 0;", r0, r1, r2, r3));
                p.line(&format!("setp.lt.u32 %p0, %bl{}, %b_end;", ii));
                p.line(&format!("and.pred %p0, %p0, %p_b_nok{};", ii));
                p.line(&format!("@%p0 ld.global.cs.v4.u32 {{{}, {}, {}, {}}}, [%rd_gb{}];", r0, r1, r2, r3, ii));
            }
        }
    };
    let emit_store_b_regs = |p: &mut PtxBuf, sb_stg_reg: &str| {
        if use_256_row_ident {
            p.line(&format!("add.u32 %r0, %r_sb_st0, {};", sb_stg_reg));
            p.line("cvt.u64.u32 %rd0, %r0; add.u64 %rd0, %rd_sa_base, %rd0;");
            p.line("st.shared.v4.u32 [%rd0], {%pre_b0, %pre_b1, %pre_b2, %pre_b3};");
            p.line("st.shared.v4.u32 [%rd0+4096], {%pre_b4, %pre_b5, %pre_b6, %pre_b7};");
        } else {
            for i in 0..b_iters {
                let ii = i as usize;
                let r_off = ii * 4;
                p.line(&format!("add.u32 %r0, %r_sb_st{}, {};", ii, sb_stg_reg));
                p.line("cvt.u64.u32 %rd0, %r0; add.u64 %rd0, %rd_sa_base, %rd0;");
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
        }
    };
    let emit_cp_async_stage = |p: &mut PtxBuf, sa_stg_reg: &str, sb_stg_reg: &str| {
        for i in 0..a_iters {
            let ii = i as usize;
            let skip = p.next_lbl("r128_sk_cpa");
            if a_iters * local_size > a_u4_total {
                p.line(&format!("@!%p_a_ltid{} bra {};", ii, skip));
            }
            if use_256_row_ident && i == 1 {
                p.line("add.u64 %rd2, %rd2, 4096;");
            } else {
                p.line(&format!("add.u32 %r0, %r_sa_st{}, {};", ii, sa_stg_reg));
                p.line("cvt.u64.u32 %rd2, %r0; add.u64 %rd2, %rd_sa_base, %rd2;");
            }
            let ka_idx = if use_256_row_ident { 0 } else { ii };
            p.line(&format!("setp.lt.u32 %p0, %ka{}, %K; and.pred %p0, %p0, %p_a_row{};", ka_idx, ii));
            p.line("selp.u32 %r8, 16, 0, %p0;");
            p.line(&format!("selp.u64 %rd0, %rd_ga{}, %rd_x, %p0;", ii));
            p.line("cp.async.cg.shared.global.L2::cache_hint [%rd2], [%rd0], 16, %r8, %pol_act;");
            if a_iters * local_size > a_u4_total {
                p.lbl(&skip);
            }
        }
        for i in 0..b_iters {
            let ii = i as usize;
            let skip = p.next_lbl("r128_sk_cpb");
            if b_iters * local_size > b_u4_total {
                p.line(&format!("@!%p_b_ltid{} bra {};", ii, skip));
            }
            if use_256_row_ident && i == 1 {
                p.line("add.u64 %rd2, %rd2, 4096;");
            } else {
                p.line(&format!("add.u32 %r0, %r_sb_st{}, {};", ii, sb_stg_reg));
                p.line("cvt.u64.u32 %rd2, %r0; add.u64 %rd2, %rd_sa_base, %rd2;");
            }
            let bl_idx = if use_256_row_ident { 0 } else { ii };
            p.line(&format!("setp.lt.u32 %p0, %bl{}, %b_end; and.pred %p0, %p0, %p_b_nok{};", bl_idx, ii));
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
    p.line("mov.u32 %r_sa_stg, 0; mov.u32 %r_sb_stg, 0;");
    let k_loop_end = p.next_lbl("r128_k_end");
    p.line("setp.ge.u32 %p0, %b_base, %b_end;");
    p.line(&format!("@%p0 bra {};", k_loop_end));
    if is_ampere_plus {
        p.line("createpolicy.fractional.L2::evict_last.b64 %pol_act, 1.0;");
        p.line("createpolicy.fractional.L2::evict_first.b64 %pol_w, 1.0;");
    }

    let clk_family = if is_qkv { 1u32 } else { 0u32 };
    let pre_regs: Vec<String> = if skip_pre_regs {
        Vec::new()
    } else {
        (0..(a_iters * 4) as usize)
            .map(|i| format!("%pre_a{}", i))
            .chain((0..(b_iters * 4) as usize).map(|i| format!("%pre_b{}", i)))
            .collect()
    };
    let sm_frag_regs: Vec<String> = (0..afrag_regs as usize)
        .map(|a| format!("%afrag{}", a))
        .chain((0..(tn * 4) as usize).map(|b| format!("%bfrag{}", b)))
        .collect();
    let sm_frag_init_regs: Vec<String> = (0..4usize)
        .map(|a| format!("%afrag{}", a))
        .chain((0..(tn * 4) as usize).map(|b| format!("%bfrag{}", b)))
        .collect();
    let acc_grid_regs: Vec<String> = (0..(n_tiles_acc * 8))
        .map(|i| format!("%acc{}", i))
        .collect();

    let emit_ldmatrix_a_tile = |p: &mut PtxBuf, ti: u32, a_pref: &str, a_off: usize| {
        let off = ti * 16 * a_stride;
        if off == 0 {
            p.line(&format!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{}{}, {}{}, {}{}, {}{}}}, [%rd0];",
                a_pref, a_off, a_pref, a_off + 1, a_pref, a_off + 2, a_pref, a_off + 3
            ));
        } else {
            p.line(&format!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{}{}, {}{}, {}{}, {}{}}}, [%rd0+{}];",
                a_pref, a_off, a_pref, a_off + 1, a_pref, a_off + 2, a_pref, a_off + 3, off
            ));
        }
    };
    let emit_ldmatrix_b_tiles = |p: &mut PtxBuf, b_prefix: &str| {
        for tj in 0..tn {
            let bo = (tj * 4) as usize;
            let off = tj * 16 * b_stride;
            if off == 0 {
                p.line(&format!(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{}{}, {}{}, {}{}, {}{}}}, [%rd1];",
                    b_prefix, bo, b_prefix, bo + 1, b_prefix, bo + 2, b_prefix, bo + 3
                ));
            } else {
                p.line(&format!(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{}{}, {}{}, {}{}, {}{}}}, [%rd1+{}];",
                    b_prefix, bo, b_prefix, bo + 1, b_prefix, bo + 2, b_prefix, bo + 3, off
                ));
            }
        }
    };
    let emit_ldmatrix_stage_to = |p: &mut PtxBuf, kk: u32, a_pref: &str, b_pref: &str| {
        p.line("add.u32 %r24, %r_ldma0, %r_sa_stg;");
        if kk > 0 {
            p.line(&format!("xor.b32 %r24, %r24, {};", kk * 32));
        }
        p.line("cvt.u64.u32 %rd0, %r24; add.u64 %rd0, %rd_sa_base, %rd0;");
        for ti in 0..tm {
            emit_ldmatrix_a_tile(p, ti, a_pref, (ti * 4) as usize);
        }
        p.line("add.u32 %r25, %r_ldmb0, %r_sb_stg;");
        if kk > 0 {
            p.line(&format!("xor.b32 %r25, %r25, {};", kk * 32));
        }
        p.line("cvt.u64.u32 %rd1, %r25; add.u64 %rd1, %rd_sa_base, %rd1;");
        emit_ldmatrix_b_tiles(p, b_pref);
    };

    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%r_sa_stg");
    }
    if multi_stage_cp {
        p.line("mov.u32 %r_sa_pf, 0; mov.u32 %r_sb_pf, 0; mov.u32 %r_pf_b, %b_base; mov.u32 %r_pf_ahead, 0;");
        emit_cp_async_stage(p, "%r_sa_pf", "%r_sb_pf");
        emit_advance_ring_stage(p, "%r_sa_pf", a_stage_bytes, num_stages * a_stage_bytes);
        emit_advance_ring_stage(p, "%r_sb_pf", b_stage_bytes, num_stages * b_stage_bytes);
        p.line(&format!("add.u32 %r_pf_b, %r_pf_b, {};", bk_blocks));
        for _s in 1..(num_stages - 1) {
            p.line("setp.lt.u32 %p_pf_go, %r_pf_b, %b_end;");
            let pro_sk = p.next_lbl("r128_pro_sk");
            p.line(&format!("@!%p_pf_go bra {};", pro_sk));
            emit_advance_ptrs(p);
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
        emit_load_b_to_regs(p);
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &pre_regs);
            p.line("and.b32 %clk_tmp, %clk_t1, %clk_zero; add.u32 %r_sa_stg, %r_sa_stg, %clk_tmp;");
        }
        emit_store_a_regs(p, "%r_sa_stg");
        emit_store_b_regs(p, "%r_sb_stg");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t0", "%clk_t1", "%clk_smem");
        }
        p.line("bar.sync 0;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
        }
    }

    let k_loop = p.next_lbl("r128_k_loop");
    p.lbl(&k_loop);
    p.line(&format!("add.u32 %r25, %b_base, {};", bk_blocks));
    p.line("setp.lt.u32 %p_next, %r25, %b_end;");
    if multi_stage_cp {
        let skip_pf = p.next_lbl("r128_sk_pf");
        p.line("setp.lt.u32 %p_pf_go, %r_pf_b, %b_end;");
        p.line(&format!("@!%p_pf_go bra {};", skip_pf));
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%r_pf_b");
        }
        emit_advance_ptrs(p);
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
            p.line(&format!("xor.b32 %r_sa_nstg, %r_sa_stg, {};", a_stage_bytes));
            p.line(&format!("xor.b32 %r_sb_nstg, %r_sb_stg, {};", b_stage_bytes));
        }
        let skip_pf = p.next_lbl("r128_sk_pf");
        p.line(&format!("@!%p_next bra {};", skip_pf));
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%r25");
        }
        emit_advance_ptrs(p);
        if is_ampere_plus {
            emit_cp_async_stage(p, "%r_sa_nstg", "%r_sb_nstg");
        } else {
            emit_load_a_to_regs(p);
            emit_load_b_to_regs(p);
        }
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_gmem");
        }
        p.lbl(&skip_pf);
    }

    let emit_mma_ti_sm75_k = |p: &mut PtxBuf, ti: u32, a_off: usize, b_prefix: &str, k_hi: bool| {
        let base_k = if k_hi { 2usize } else { 0usize };
        for tj in 0..tn {
            let bo = (tj * 4) as usize;
            let co = ((ti * tn + tj) * 8) as usize;
            for &(m_off, n_off, c_idx) in
                &[(0usize, 0usize, 0usize), (0, 1, 2), (1, 0, 4), (1, 1, 6)]
            {
                let a = format!("%afrag{}", a_off + base_k + m_off);
                let b = format!("{}{}", b_prefix, bo + base_k + n_off);
                let c0 = format!("%acc{}", co + c_idx);
                let c1 = format!("%acc{}", co + c_idx + 1);
                p.line(&format!(
                    "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {{{}, {}}}, {{{}}}, {{{}}}, {{{}, {}}};",
                    c0, c1, a, b, c0, c1
                ));
            }
        }
    };
    let emit_mma_ti_sm80_tj = |p: &mut PtxBuf, ti: u32, tj: u32, a_off: usize, b_prefix: &str| {
        let bo = (tj * 4) as usize;
        let co = ((ti * tn + tj) * 8) as usize;
        emit_mma_16x16x32(
            p,
            true,
            [
                &format!("%acc{}", co),
                &format!("%acc{}", co + 1),
                &format!("%acc{}", co + 2),
                &format!("%acc{}", co + 3),
                &format!("%acc{}", co + 4),
                &format!("%acc{}", co + 5),
                &format!("%acc{}", co + 6),
                &format!("%acc{}", co + 7),
            ],
            [
                &format!("%afrag{}", a_off),
                &format!("%afrag{}", a_off + 1),
                &format!("%afrag{}", a_off + 2),
                &format!("%afrag{}", a_off + 3),
            ],
            [
                &format!("{}{}", b_prefix, bo),
                &format!("{}{}", b_prefix, bo + 1),
                &format!("{}{}", b_prefix, bo + 2),
                &format!("{}{}", b_prefix, bo + 3),
            ],
        );
    };
    let emit_kk_streaming_a_pingpong = |p: &mut PtxBuf, kk: u32| {
        p.line("add.u32 %r24, %r_ldma0, %r_sa_stg;");
        if kk > 0 {
            p.line(&format!("xor.b32 %r24, %r24, {};", kk * 32));
        }
        p.line("cvt.u64.u32 %rd0, %r24; add.u64 %rd0, %rd_sa_base, %rd0;");
        p.line("add.u32 %r25, %r_ldmb0, %r_sb_stg;");
        if kk > 0 {
            p.line(&format!("xor.b32 %r25, %r25, {};", kk * 32));
        }
        p.line("cvt.u64.u32 %rd1, %r25; add.u64 %rd1, %rd_sa_base, %rd1;");

        emit_ldmatrix_a_tile(p, 0, "%afrag", 0);
        emit_ldmatrix_b_tiles(p, "%bfrag");
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_smem", &sm_frag_init_regs);
        }
        for ti in 0..tm {
            let cur_a = ((ti & 1) * 4) as usize;
            let nxt_a = (((ti + 1) & 1) * 4) as usize;
            if is_ampere_plus {
                emit_mma_ti_sm80_tj(p, ti, 0, cur_a, "%bfrag");
                if ti + 1 < tm {
                    emit_ldmatrix_a_tile(p, ti + 1, "%afrag", nxt_a);
                }
                for tj in 1..tn {
                    emit_mma_ti_sm80_tj(p, ti, tj, cur_a, "%bfrag");
                }
            } else {
                emit_mma_ti_sm75_k(p, ti, cur_a, "%bfrag", false);
                if ti + 1 < tm {
                    emit_ldmatrix_a_tile(p, ti + 1, "%afrag", nxt_a);
                }
                emit_mma_ti_sm75_k(p, ti, cur_a, "%bfrag", true);
            }
        }
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t0", "%clk_t1", "%clk_mma", &acc_grid_regs);
        }
    };

    // Pure .s32 MMA passes (`kk = 0`, `kk = 1`) -- ZERO scale loads, ZERO %res math!
    if stream_a_pingpong {
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%r_sa_stg");
        }
        emit_kk_streaming_a_pingpong(p, 0);

        p.line("add.u32 %cur_b, %b_base, 1;");
        p.line("setp.lt.u32 %p0, %cur_b, %b_end;");
        let skip_kk1 = p.next_lbl("r128_sk_kk1");
        p.line(&format!("@!%p0 bra {};", skip_kk1));
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%r_sb_stg");
        }
        emit_kk_streaming_a_pingpong(p, 1);
        p.lbl(&skip_kk1);
    } else {
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%r_sa_stg");
        }
        emit_ldmatrix_stage_to(p, 0, "%afrag", "%bfrag");
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_smem", &sm_frag_regs);
        }
        emit_mma_16x16x32_grid_ex(p, is_ampere_plus, tm, tn, "%afrag", "%bfrag", "%acc");
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t0", "%clk_t1", "%clk_mma", &acc_grid_regs);
        }

        p.line("add.u32 %cur_b, %b_base, 1;");
        p.line("setp.lt.u32 %p0, %cur_b, %b_end;");
        let skip_kk1 = p.next_lbl("r128_sk_kk1");
        p.line(&format!("@!%p0 bra {};", skip_kk1));
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%r_sb_stg");
        }
        emit_ldmatrix_stage_to(p, 1, "%afrag", "%bfrag");
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_smem", &sm_frag_regs);
        }
        emit_mma_16x16x32_grid_ex(p, is_ampere_plus, tm, tn, "%afrag", "%bfrag", "%acc");
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t0", "%clk_t1", "%clk_mma", &acc_grid_regs);
        }
        p.lbl(&skip_kk1);
    }

    let no_next_lbl = p.next_lbl("r128_no_next");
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
            p.line(&format!("xor.b32 %r_sa_nstg, %r_sa_stg, {};", a_stage_bytes));
            p.line(&format!("xor.b32 %r_sb_nstg, %r_sb_stg, {};", b_stage_bytes));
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
                p.line("and.b32 %clk_tmp, %clk_t1, %clk_zero; add.u32 %r_sa_nstg, %r_sa_nstg, %clk_tmp;");
            }
            emit_store_a_regs(p, "%r_sa_nstg");
            emit_store_b_regs(p, "%r_sb_nstg");
            if profile_clocks {
                emit_clk_add_now(p, "%clk_t0", "%clk_t1", "%clk_smem");
            }
        }
        p.line("mov.u32 %r_sa_stg, %r_sa_nstg; mov.u32 %r_sb_stg, %r_sb_nstg;");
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

    // Epilogue: apply (scale_x * scale_w) ONCE, add optional bias/residual, write f32
    p.lbl(&k_loop_end);
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%K");
    }
    p.line("ld.param.u32 %M, [p_M];");
    if !is_qkv {
        p.line("ld.param.u32 %N, [p_N];");
    }
    if is_qkv {
        let l_ek = p.next_lbl("r128_ep_k");
        let l_ev = p.next_lbl("r128_ep_v");
        let l_ed = p.next_lbl("r128_ep_d");
        p.line("setp.lt.u32 %p0, %n_tile, %q_tiles;");
        p.line(&format!("@!%p0 bra {};", l_ek));
        p.line("ld.param.u64 %rd_bias, [p_bq_ptr]; ld.param.u64 %rd_out, [p_oq_ptr];");
        p.line(&format!("bra {};", l_ed));
        p.lbl(&l_ek);
        p.line("setp.lt.u32 %p0, %n_tile, %qk_tiles;");
        p.line(&format!("@!%p0 bra {};", l_ev));
        p.line("ld.param.u64 %rd_bias, [p_bk_ptr]; ld.param.u64 %rd_out, [p_ok_ptr];");
        p.line(&format!("bra {};", l_ed));
        p.lbl(&l_ev);
        p.line("ld.param.u64 %rd_bias, [p_bv_ptr]; ld.param.u64 %rd_out, [p_ov_ptr];");
        p.lbl(&l_ed);
    } else {
        p.line("ld.param.u64 %rd_bias, [p_bias_ptr];");
        p.line("ld.param.u64 %rd_out, [p_out_ptr];");
        p.line("ld.param.u64 %rd_w, [p_w_ptr];");
    }
    p.line("setp.ne.u64 %p_bias, %rd_bias, 0; and.pred %p_bias, %p_bias, %p_not_splitk;");
    let ep_no_sk = p.next_lbl("r128_ep_nosk");
    p.line(&format!("@!%p_splitk bra {};", ep_no_sk));
    p.line("mov.u32 %slice_id, %ctaid.z;");
    p.line("mul.wide.u32 %rd0, %M, %N; shl.b64 %rd0, %rd0, 2; cvt.u64.u32 %rd1, %slice_id;");
    p.line("mul.lo.u64 %rd0, %rd0, %rd1; add.u64 %rd_out, %rd_out, %rd0;");
    p.lbl(&ep_no_sk);

    emit_warp_tile_ids(p, warps_n);
    emit_compute_x_sc(p, "%M", "%K", "%rd_x_sc");
    p.line("mad.lo.u32 %r10, %K, 16, 64;");
    for tj in 0..tn {
        p.line(&format!("mad.lo.u32 %r28, %warp_n, {}, %n_base;", wn));
        p.line(&format!("add.u32 %r28, %r28, {};", tj * 16));
        p.line("add.u32 %r28, %r28, %t_col_pair;");
        let skip_tj = p.next_lbl(&format!("r128_sk_tj{}", tj));
        p.line("setp.ge.u32 %p0, %r28, %N;");
        p.line(&format!("@%p0 bra {};", skip_tj));

        p.line("shr.u32 %r29, %r28, 4; and.b32 %r30, %r28, 15;");
        p.line("mad.wide.u32 %rd0, %r29, %r10, %rd_w;");
        p.line("shl.b32 %r31, %r30, 2; cvt.u64.u32 %rd1, %r31; add.u64 %rd1, %rd0, %rd1;");
        p.line("ld.global.nc.v2.f32 {%sw0, %sw1}, [%rd1];");
        p.line("add.u64 %rd1, %rd1, 32;");
        p.line("ld.global.nc.v2.f32 {%sw2, %sw3}, [%rd1];");

        p.line("and.b32 %r30, %N, 1; setp.eq.u32 %p5, %r30, 0;");
        p.line("add.u32 %r30, %r28, 1; setp.lt.u32 %p2, %r30, %N;");
        p.line("add.u32 %r30, %r28, 8; setp.lt.u32 %p3, %r30, %N;");
        p.line("add.u32 %r30, %r28, 9; setp.lt.u32 %p6, %r30, %N;");
        p.line("and.pred %p4, %p5, %p6;");

        p.line("mov.f32 %sw4, 0f00000000; mov.f32 %sw5, 0f00000000; mov.f32 %sw6, 0f00000000; mov.f32 %sw7, 0f00000000;");
        let skip_ep_b = p.next_lbl(&format!("r128_sk_b{}", tj));
        p.line(&format!("@!%p_bias bra {};", skip_ep_b));
        p.line("mul.wide.u32 %rd0, %r28, 4; add.u64 %rd0, %rd_bias, %rd0;");
        let b_lo_sc = p.next_lbl(&format!("r128_blosc{}", tj));
        let b_hi_ck = p.next_lbl(&format!("r128_bhick{}", tj));
        p.line(&format!("@!%p2 bra {};", b_lo_sc));
        p.line("ld.global.nc.v2.f32 {%sw4, %sw5}, [%rd0];");
        p.line(&format!("bra {};", b_hi_ck));
        p.lbl(&b_lo_sc);
        p.line("ld.global.nc.f32 %sw4, [%rd0];");
        p.lbl(&b_hi_ck);
        let b_hi_sc = p.next_lbl(&format!("r128_bhisc{}", tj));
        p.line(&format!("@!%p6 bra {};", b_hi_sc));
        p.line("add.u64 %rd0, %rd0, 32; ld.global.nc.v2.f32 {%sw6, %sw7}, [%rd0];");
        p.line(&format!("bra {};", skip_ep_b));
        p.lbl(&b_hi_sc);
        p.line("@%p3 ld.global.nc.f32 %sw6, [%rd0+32];");
        p.lbl(&skip_ep_b);

        for ti in 0..tm {
            let co = ((ti * tn + tj) * 8) as usize;
            p.line(&format!("mad.lo.u32 %r29, %warp_m, {}, %m_base;", wm));
            p.line(&format!("add.u32 %r29, %r29, {}; add.u32 %r29, %r29, %grp_id;", ti * 16));
            for (row_idx, (row_add, base_k)) in [(0usize, 0usize), (8usize, 4usize)].into_iter().enumerate() {
                if row_add > 0 {
                    p.line("add.u32 %r29, %r29, 8;");
                }
                let skip_row = p.next_lbl(&format!("r128_sk_r_{}_{}_{}", tj, ti, row_idx));
                p.line("setp.ge.u32 %p1, %r29, %M;");
                p.line(&format!("@%p1 bra {};", skip_row));

                p.line("mov.f32 %f0, 0f3F800000;");
                let skip_xr = p.next_lbl(&format!("r128_sk_xr_{}_{}_{}", tj, ti, row_idx));
                p.line(&format!("@!%p_act_row bra {};", skip_xr));
                p.line("mul.wide.u32 %rd0, %r29, 4; add.u64 %rd0, %rd_x_sc, %rd0; ld.global.nc.f32 %f0, [%rd0];");
                p.lbl(&skip_xr);

                for c_sub in 0..4 {
                    p.line(&format!("cvt.rn.f32.s32 %f8, %acc{};", co + base_k + c_sub));
                    p.line(&format!("mul.f32 %f9, %sw{}, %f0;", c_sub));
                    p.line(&format!("fma.rn.f32 %f{}, %f8, %f9, %sw{};", 1 + c_sub, 4 + c_sub));
                }

                p.line("mad.wide.u32 %rd0, %r29, %N, 0; cvt.u64.u32 %rd1, %r28; add.u64 %rd0, %rd0, %rd1; shl.b64 %rd0, %rd0, 2; add.u64 %rd0, %rd_out, %rd0;");
                let slow_st = p.next_lbl(&format!("r128_slowst_{}_{}_{}", tj, ti, row_idx));
                p.line(&format!("@!%p4 bra {};", slow_st));
                let no_res0 = p.next_lbl(&format!("r128_nr0_{}_{}_{}", tj, ti, row_idx));
                p.line(&format!("@!%p_add_res bra {};", no_res0));
                p.line("ld.global.v2.f32 {%f8, %f9}, [%rd0]; add.f32 %f1, %f1, %f8; add.f32 %f2, %f2, %f9;");
                p.line("ld.global.v2.f32 {%f8, %f9}, [%rd0+32]; add.f32 %f3, %f3, %f8; add.f32 %f4, %f4, %f9;");
                p.lbl(&no_res0);
                p.line("st.global.v2.f32 [%rd0], {%f1, %f2}; st.global.v2.f32 [%rd0+32], {%f3, %f4};");
                p.line(&format!("bra {};", skip_row));

                p.lbl(&slow_st);
                let no_res_sc = p.next_lbl(&format!("r128_nrsc_{}_{}_{}", tj, ti, row_idx));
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

/// Emits pure-`.s32` All-Row `128x128` dense GEMM kernel `gemm_i8_tc_row_m128`.
pub(super) fn emit_gemm_i8_tc_row_m128(p: &mut PtxBuf, arch: &CudaArchProfile, profile_clocks: bool) {
    emit_gemm_i8_tc_row_m128_impl(p, GEMM_I8_TC_ROW_M128_CFG, arch, false, profile_clocks);
}

/// Emits pure-`.s32` All-Row `128x128` fused QKV GEMM kernel `gemm_qkv_i8_tc_row_m128`.
pub(super) fn emit_gemm_qkv_i8_tc_row_m128(p: &mut PtxBuf, arch: &CudaArchProfile, profile_clocks: bool) {
    emit_gemm_i8_tc_row_m128_impl(p, GEMM_QKV_I8_TC_ROW_M128_CFG, arch, true, profile_clocks);
}

/// Emits dedicated pure-`.s32` All-Row (`GpuTcI8Row` = encoding 8) `128x128` fused
/// `gate+up+SwiGLU/GeLU-tanh` Tensor Core kernel `gemm_gate_up_swiglu_i8_tc_row_m128`
/// with `bk=64` 2-stage SMEM, `LDSM`/`LDG` decoupling, and optional `H_128` (`fwht_128`)
/// 2-chunk 64-row `544 B`-strided bank-conflict-free SMEM staging and `f32`/`i8` epilogues.
pub(super) fn emit_gemm_gate_up_swiglu_i8_tc_row_m128(
    p: &mut PtxBuf,
    arch: &CudaArchProfile,
    profile_clocks: bool,
) {
    emit_gemm_gate_up_swiglu_i8_tc_row_impl(
        p,
        GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG,
        arch,
        profile_clocks,
    );
}

pub(super) fn emit_gemm_gate_up_swiglu_i8_tc_row_impl(
    p: &mut PtxBuf,
    cfg: GemmTileConfig,
    arch: &CudaArchProfile,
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
    let b2_u4_total = b_u4_total * 2;
    let a_iters = a_u4_total.div_ceil(local_size);
    let b2_iters = b2_u4_total.div_ceil(local_size);
    let num_stages = gemm_tc_stages_for_profile(&cfg, arch, true);
    let multi_stage_cp = is_ampere_plus && num_stages >= 3;
    let grp_cap = compute_swizzle_grp_cap(arch, bm, bn, true);
    let n_tiles_acc = (tm * tn) as usize;
    let acc_cnt = (n_tiles_acc * 8).max(8);
    let smem_a_bytes = (num_stages * a_stage_bytes).max(bm * warps_n * 4);
    let smem_b_bytes = num_stages * b_stage_bytes;
    let smem_bg_off = smem_a_bytes;
    let smem_bu_off = smem_bg_off + smem_b_bytes;
    let total_smem_bytes = gemm_tc_smem_bytes_for_profile(&cfg, arch, true);
    let use_dyn_smem = total_smem_bytes > 49152;
    let norm_step_b = bk_blocks * 512;
    let bk_u4_shift = bk_u4.trailing_zeros();

    let use_512_gu_ident =
        local_size == 512 && bm == 128 && bn == 128 && bk == 64 && a_iters == 1 && b2_iters == 2;
    let use_256_gu_ident = is_ampere_plus
        && local_size == 256
        && bm == 64
        && bn == 128
        && bk == 64
        && a_iters == 1
        && b2_iters == 4;
    let bl_cnt = if use_512_gu_ident || use_256_gu_ident {
        1
    } else {
        b2_iters.max(1)
    };
    let nok_cnt = if use_512_gu_ident {
        1
    } else if use_256_gu_ident {
        2
    } else {
        b2_iters.max(1)
    };

    p.raw(&format!(".visible .entry {}(", cfg.name));
    p.raw("    .param .u64 p_wg_ptr,");
    p.raw("    .param .u64 p_wu_ptr,");
    p.raw("    .param .u64 p_x_i8_ptr,");
    p.raw("    .param .u64 p_out_f32_ptr,");
    p.raw("    .param .u64 p_out_q8_ptr,");
    p.raw("    .param .u32 p_M,");
    p.raw("    .param .u32 p_N,");
    p.raw("    .param .u32 p_K,");
    if profile_clocks {
        p.raw("    .param .u32 p_flags,");
        p.raw("    .param .u64 p_clock_prof_ptr");
    } else {
        p.raw("    .param .u32 p_flags");
    }
    p.raw(")");
    p.raw("{");
    if !use_dyn_smem {
        p.line(&format!(".shared .align 16 .b8 smem[{}];", total_smem_bytes));
    }

    p.line(".reg .pred %p<12>;");
    p.line(".reg .pred %p_act_row, %p_wi8, %p_wf32, %p_wf16, %p_tanh, %p_fwht, %p_out_g32, %p_out_g128, %p_next, %p_splitk, %p_not_splitk;");
    if multi_stage_cp {
        p.line(".reg .pred %p_pf_go;");
        p.line(".reg .u32 %r_sa_pf, %r_sb_pf, %r_pf_b, %r_pf_ahead;");
    }
    p.line(&format!(".reg .pred %p_a_row<{}>, %p_b_nok<{}>;", a_iters.max(1), nok_cnt));
    if a_iters * local_size > a_u4_total {
        p.line(&format!(".reg .pred %p_a_ltid<{}>;", a_iters.max(1)));
    }
    if b2_iters * local_size > b2_u4_total {
        p.line(&format!(".reg .pred %p_b_ltid<{}>;", b2_iters.max(1)));
    }
    p.line(".reg .u32 %ltid, %cta_x, %cta_y, %m_tiles, %n_tiles, %wg_lin, %grp_m, %tpg, %grp_idx;");
    p.line(".reg .u32 %first_m, %rem_m, %cur_grp_m, %in_grp, %m_tile_off, %m_tile, %n_tile;");
    p.line(".reg .u32 %m_base, %n_base, %warp_id, %lane, %warp_m, %warp_n, %grp_id, %t_in_grp, %t_col_pair;");
    p.line(".reg .u32 %M, %N, %K, %flags, %n_blocks, %total_n16, %nt16_base;");
    p.line(".reg .u32 %r_sa_stg, %r_sb_stg, %r_sa_nstg, %r_sb_nstg, %b_base, %b_end, %split_k, %slice_id, %n_super, %cur_b;");
    p.line(&format!(
        ".reg .u32 %ka<{}>, %bl<{}>, %r_sa_st<{}>, %r_sb_st<{}>;",
        a_iters.max(1),
        bl_cnt,
        a_iters.max(1),
        bl_cnt
    ));
    p.line(".reg .u32 %r_ldma0, %r_ldmb0;");
    p.line(".reg .u32 %r<48>;");
    p.line(".reg .u64 %rd_wg, %rd_wu, %rd_x, %rd_of32, %rd_oq8, %rd_x_sc, %rd_out_sc, %rd_sa_base, %rd<16>;");
    if is_ampere_plus {
        p.line(".reg .b64 %pol_act, %pol_w;");
    }
    p.line(&format!(".reg .u64 %rd_ga<{}>, %rd_gb<{}>;", a_iters.max(1), b2_iters.max(1)));
    p.line(&format!(".reg .s32 %accg<{}>, %accu<{}>;", acc_cnt, acc_cnt));
    p.line(&format!(".reg .f32 %resg<{}>;", acc_cnt));
    p.line(".reg .f32 %swg<4>, %swu<4>, %f<16>;");
    p.line(".reg .b16 %h<4>;");
    p.line(&format!(
        ".reg .b32 %afrag<{}>, %bfrag<{}>;",
        (tm * 4).max(4),
        (tn * 4).max(4)
    ));
    if !is_ampere_plus {
        p.line(&format!(".reg .u32 %pre_a<{}>, %pre_b<{}>;", (a_iters * 4).max(4), (b2_iters * 4).max(4)));
    }
    if profile_clocks {
        emit_clk_decls(p);
    }

    p.line("ld.param.u64 %rd_wg, [p_wg_ptr];");
    p.line("ld.param.u64 %rd_wu, [p_wu_ptr];");
    p.line("ld.param.u64 %rd_x, [p_x_i8_ptr];");
    p.line("ld.param.u32 %M, [p_M];");
    p.line("ld.param.u32 %N, [p_N];");
    p.line("ld.param.u32 %K, [p_K];");
    p.line("ld.param.u32 %flags, [p_flags];");

    let exit_lbl = p.next_lbl("gu128_exit");
    emit_cta_swizzle_and_ids(p, bm, bn, warps_n, "%M", "%N", &exit_lbl, grp_cap);

    p.line("shr.u32 %n_blocks, %K, 5;");
    p.line("add.u32 %total_n16, %N, 15;");
    p.line("shr.u32 %total_n16, %total_n16, 4;");
    p.line("shr.u32 %nt16_base, %n_base, 4;");

    // Deterministic Split-K along 128-element super-tiles (%nctaid.z > 1)
    p.line("mov.u32 %split_k, %nctaid.z;");
    p.line("setp.gt.u32 %p_splitk, %split_k, 1;");
    p.line("mov.u32 %b_base, 0;");
    p.line("mov.u32 %b_end, %n_blocks;");
    let split_skip = p.next_lbl("gu128_split_sk");
    p.line(&format!("@!%p_splitk bra {};", split_skip));
    p.line("mov.u32 %slice_id, %ctaid.z;");
    p.line("add.u32 %r0, %n_blocks, 3; shr.u32 %n_super, %r0, 2;");
    p.line("mul.lo.u32 %r0, %slice_id, %n_super; div.u32 %b_base, %r0, %split_k; shl.b32 %b_base, %b_base, 2;");
    p.line("add.u32 %r1, %slice_id, 1; mul.lo.u32 %r1, %r1, %n_super; div.u32 %b_end, %r1, %split_k; shl.b32 %b_end, %b_end, 2;");
    p.line("min.u32 %b_end, %b_end, %n_blocks;");
    p.lbl(&split_skip);

    if use_dyn_smem {
        p.line("mov.u64 %rd_sa_base, smem_dyn;");
    } else {
        p.line("mov.u64 %rd_sa_base, smem;");
    }

    for idx in 0..(n_tiles_acc * 8) {
        p.line(&format!("mov.s32 %accg{}, 0; mov.s32 %accu{}, 0;", idx, idx));
    }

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
        p.line("shl.b32 %r4, %r2, 4; shl.b32 %r5, %b_base, 5;");
        p.line(&format!("add.u32 %ka{}, %r4, %r5;", ii));
        p.line("mad.wide.u32 %rd0, %r3, %K, %rd_x;");
        p.line(&format!("cvt.u64.u32 %rd1, %ka{}; add.u64 %rd_ga{}, %rd0, %rd1;", ii, ii));
        p.line(&format!("mul.lo.u32 %r3, %r1, {};", a_stride));
        emit_xor_swizzle_k16(p, bk, "%r1", "%r4", "%r5", "%r7");
        p.line(&format!("add.u32 %r_sa_st{}, %r3, %r4;", ii));
    }

    p.line("mad.lo.u32 %r10, %K, 16, 64;");
    if use_512_gu_ident {
        // Structural identity (local_size=512, bm=128, bn=128, bk=64):
        // i=0 (ltid in 0..511) is ALWAYS Gate; i=1 (ltid+512) is ALWAYS Up with identical tile/SMEM coords.
        p.line("and.b32 %r1, %ltid, 1; shr.u32 %r2, %ltid, 1; and.b32 %r2, %r2, 15; shr.u32 %r3, %ltid, 5;");
        p.line(&format!("shr.u32 %r12, %r3, {};", bk_blocks.trailing_zeros()));
        p.line(&format!("and.b32 %r5, %r3, {};", bk_blocks - 1));
        p.line("add.u32 %r4, %nt16_base, %r12;");
        p.line("setp.lt.u32 %p_b_nok0, %r4, %total_n16;");
        p.line("add.u32 %bl0, %b_base, %r5;");

        p.line("shl.b32 %r6, %r12, 4; add.u32 %r6, %r6, %r2; shl.b32 %r7, %r5, 1; add.u32 %r7, %r7, %r1; shl.b32 %r7, %r7, 4;");
        emit_xor_swizzle_k16(p, bk, "%r6", "%r7", "%r14", "%r15");
        p.line(&format!("mad.lo.u32 %r8, %r6, {}, %r7;", b_stride));
        p.line(&format!("add.u32 %r_sb_st0, %r8, {};", smem_bg_off));

        p.line("shl.b32 %r8, %bl0, 9; shl.b32 %r9, %r2, 5; add.u32 %r8, %r8, %r9; shl.b32 %r9, %r1, 4; add.u32 %r8, %r8, %r9; add.u32 %r8, %r8, 64;");
        p.line("cvt.u64.u32 %rd1, %r8;");
        p.line("mad.wide.u32 %rd0, %r4, %r10, %rd_wg; add.u64 %rd_gb0, %rd0, %rd1;");
        p.line("mad.wide.u32 %rd0, %r4, %r10, %rd_wu; add.u64 %rd_gb1, %rd0, %rd1;");
    } else if use_256_gu_ident {
        // Structural identity (local_size=256, bm=64, bn=128, bk=64):
        // sub-half 0 (r4=nt16_base+r12, rows 0..63), sub-half 1 (r11=r4+4, rows 64..127 -> +4096 B preserving swizzle).
        p.line("and.b32 %r1, %ltid, 1; shr.u32 %r2, %ltid, 1; and.b32 %r2, %r2, 15; shr.u32 %r3, %ltid, 5;");
        p.line(&format!("shr.u32 %r12, %r3, {};", bk_blocks.trailing_zeros()));
        p.line(&format!("and.b32 %r5, %r3, {};", bk_blocks - 1));
        p.line("add.u32 %r4, %nt16_base, %r12; add.u32 %r11, %r4, 4;");
        p.line("setp.lt.u32 %p_b_nok0, %r4, %total_n16; setp.lt.u32 %p_b_nok1, %r11, %total_n16;");
        p.line("add.u32 %bl0, %b_base, %r5;");

        p.line("shl.b32 %r6, %r12, 4; add.u32 %r6, %r6, %r2; shl.b32 %r7, %r5, 1; add.u32 %r7, %r7, %r1; shl.b32 %r7, %r7, 4;");
        emit_xor_swizzle_k16(p, bk, "%r6", "%r7", "%r14", "%r15");
        p.line(&format!("mad.lo.u32 %r8, %r6, {}, %r7;", b_stride));
        p.line(&format!("add.u32 %r_sb_st0, %r8, {};", smem_bg_off));

        p.line("shl.b32 %r8, %bl0, 9; shl.b32 %r9, %r2, 5; add.u32 %r8, %r8, %r9; shl.b32 %r9, %r1, 4; add.u32 %r8, %r8, %r9; add.u32 %r8, %r8, 64;");
        p.line("cvt.u64.u32 %rd1, %r8;");
        p.line("mad.wide.u32 %rd0, %r4, %r10, %rd_wg; add.u64 %rd_gb0, %rd0, %rd1;");
        p.line("mad.wide.u32 %rd0, %r11, %r10, %rd_wg; add.u64 %rd_gb1, %rd0, %rd1;");
        p.line("mad.wide.u32 %rd0, %r4, %r10, %rd_wu; add.u64 %rd_gb2, %rd0, %rd1;");
        p.line("mad.wide.u32 %rd0, %r11, %r10, %rd_wu; add.u64 %rd_gb3, %rd0, %rd1;");
    } else {
        for i in 0..b2_iters {
            let ii = i as usize;
            p.line(&format!("add.u32 %r0, %ltid, {};", i * local_size));
            if b2_iters * local_size > b2_u4_total {
                p.line(&format!("setp.lt.u32 %p_b_ltid{}, %r0, {};", ii, b2_u4_total));
            }
            p.line(&format!("setp.ge.u32 %p2, %r0, {};", b_u4_total));
            p.line(&format!("sub.u32 %r11, %r0, {}; selp.u32 %r0, %r11, %r0, %p2;", b_u4_total));
            p.line("and.b32 %r1, %r0, 1; shr.u32 %r2, %r0, 1; and.b32 %r2, %r2, 15; shr.u32 %r3, %r0, 5;");
            p.line(&format!("shr.u32 %r12, %r3, {};", bk_blocks.trailing_zeros()));
            p.line(&format!("and.b32 %r5, %r3, {};", bk_blocks - 1));
            p.line("add.u32 %r4, %nt16_base, %r12;");
            p.line(&format!("setp.lt.u32 %p_b_nok{}, %r4, %total_n16;", ii));
            if b2_iters * local_size > b2_u4_total {
                p.line(&format!("and.pred %p_b_nok{}, %p_b_nok{}, %p_b_ltid{};", ii, ii, ii));
            }
            p.line(&format!("add.u32 %bl{}, %b_base, %r5;", ii));

            p.line("shl.b32 %r6, %r12, 4; add.u32 %r6, %r6, %r2; shl.b32 %r7, %r5, 1; add.u32 %r7, %r7, %r1; shl.b32 %r7, %r7, 4;");
            emit_xor_swizzle_k16(p, bk, "%r6", "%r7", "%r14", "%r15");
            p.line(&format!("mad.lo.u32 %r8, %r6, {}, %r7;", b_stride));
            p.line(&format!("selp.u32 %r9, {}, {}, %p2;", smem_bu_off, smem_bg_off));
            p.line(&format!("add.u32 %r_sb_st{}, %r8, %r9;", ii));

            p.line("selp.u64 %rd2, %rd_wu, %rd_wg, %p2;");
            p.line("mad.wide.u32 %rd0, %r4, %r10, %rd2;");
            p.line(&format!("shl.b32 %r8, %bl{}, 9;", ii));
            p.line("shl.b32 %r9, %r2, 5; add.u32 %r8, %r8, %r9; shl.b32 %r9, %r1, 4; add.u32 %r8, %r8, %r9; add.u32 %r8, %r8, 64;");
            p.line("cvt.u64.u32 %rd1, %r8;");
            p.line(&format!("add.u64 %rd_gb{}, %rd0, %rd1;", ii));
        }
    }

    p.line("and.b32 %r20, %lane, 15; and.b32 %r21, %lane, 16;");
    emit_ldm_swizzle_mask(p, bk, "%r20", "%r38", "%r39");
    p.line("xor.b32 %r39, %r21, %r38;");
    p.line(&format!("mul.lo.u32 %r22, %warp_m, {}; add.u32 %r22, %r22, %r20; mad.lo.u32 %r_ldma0, %r22, {}, %r39;", wm, a_stride));
    p.line(&format!("mul.lo.u32 %r23, %warp_n, {}; add.u32 %r23, %r23, %r20; mad.lo.u32 %r_ldmb0, %r23, {}, %r39;", wn, b_stride));
    p.line(&format!("add.u32 %r_ldmb0, %r_ldmb0, {};", smem_bg_off));

    let emit_advance_ptrs = |p: &mut PtxBuf| {
        for i in 0..a_iters {
            let ii = i as usize;
            p.line(&format!("add.u32 %ka{}, %ka{}, {}; add.u64 %rd_ga{}, %rd_ga{}, {};", ii, ii, bk, ii, ii, bk));
        }
        if use_512_gu_ident {
            p.line(&format!("add.u32 %bl0, %bl0, {}; add.u64 %rd_gb0, %rd_gb0, {}; add.u64 %rd_gb1, %rd_gb1, {};", bk_blocks, norm_step_b, norm_step_b));
        } else if use_256_gu_ident {
            p.line(&format!("add.u32 %bl0, %bl0, {}; add.u64 %rd_gb0, %rd_gb0, {}; add.u64 %rd_gb1, %rd_gb1, {}; add.u64 %rd_gb2, %rd_gb2, {}; add.u64 %rd_gb3, %rd_gb3, {};", bk_blocks, norm_step_b, norm_step_b, norm_step_b, norm_step_b));
        } else {
            for i in 0..b2_iters {
                let ii = i as usize;
                p.line(&format!("add.u32 %bl{}, %bl{}, {}; add.u64 %rd_gb{}, %rd_gb{}, {};", ii, ii, bk_blocks, ii, ii, norm_step_b));
            }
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
            p.line(&format!("mov.u32 {}, 0; mov.u32 {}, 0; mov.u32 {}, 0; mov.u32 {}, 0;", r0, r1, r2, r3));
            p.line(&format!("setp.lt.u32 %p0, %ka{}, %K; and.pred %p0, %p0, %p_a_row{};", ii, ii));
            p.line(&format!("@%p0 ld.global.nc.v4.u32 {{{}, {}, {}, {}}}, [%rd_ga{}];", r0, r1, r2, r3, ii));
        }
    };
    let emit_store_a_regs = |p: &mut PtxBuf, sa_stg_reg: &str| {
        for i in 0..a_iters {
            let ii = i as usize;
            let r_off = ii * 4;
            p.line(&format!("add.u32 %r0, %r_sa_st{}, {}; cvt.u64.u32 %rd0, %r0; add.u64 %rd0, %rd_sa_base, %rd0;", ii, sa_stg_reg));
            let pred = if a_iters * local_size > a_u4_total {
                format!("@%p_a_ltid{} ", ii)
            } else {
                String::new()
            };
            p.line(&format!("{}st.shared.v4.u32 [%rd0], {{%pre_a{}, %pre_a{}, %pre_a{}, %pre_a{}}};", pred, r_off, r_off + 1, r_off + 2, r_off + 3));
        }
    };
    let emit_load_b2_to_regs = |p: &mut PtxBuf| {
        if use_512_gu_ident {
            p.line("mov.u32 %pre_b0, 0; mov.u32 %pre_b1, 0; mov.u32 %pre_b2, 0; mov.u32 %pre_b3, 0;");
            p.line("mov.u32 %pre_b4, 0; mov.u32 %pre_b5, 0; mov.u32 %pre_b6, 0; mov.u32 %pre_b7, 0;");
            p.line("setp.lt.u32 %p0, %bl0, %b_end; and.pred %p0, %p0, %p_b_nok0;");
            p.line("@%p0 ld.global.cs.v4.u32 {%pre_b0, %pre_b1, %pre_b2, %pre_b3}, [%rd_gb0];");
            p.line("@%p0 ld.global.cs.v4.u32 {%pre_b4, %pre_b5, %pre_b6, %pre_b7}, [%rd_gb1];");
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
                p.line(&format!("mov.u32 {}, 0; mov.u32 {}, 0; mov.u32 {}, 0; mov.u32 {}, 0;", r0, r1, r2, r3));
                p.line(&format!("setp.lt.u32 %p0, %bl{}, %b_end; and.pred %p0, %p0, %p_b_nok{};", ii, ii));
                p.line(&format!("@%p0 ld.global.cs.v4.u32 {{{}, {}, {}, {}}}, [%rd_gb{}];", r0, r1, r2, r3, ii));
            }
        }
    };
    let emit_store_b2_regs = |p: &mut PtxBuf, sb_stg_reg: &str| {
        if use_512_gu_ident {
            p.line(&format!("add.u32 %r0, %r_sb_st0, {}; cvt.u64.u32 %rd0, %r0; add.u64 %rd0, %rd_sa_base, %rd0;", sb_stg_reg));
            p.line("st.shared.v4.u32 [%rd0], {%pre_b0, %pre_b1, %pre_b2, %pre_b3};");
            p.line(&format!("st.shared.v4.u32 [%rd0+{}], {{%pre_b4, %pre_b5, %pre_b6, %pre_b7}};", smem_b_bytes));
        } else {
            for i in 0..b2_iters {
                let ii = i as usize;
                let r_off = ii * 4;
                p.line(&format!("add.u32 %r0, %r_sb_st{}, {}; cvt.u64.u32 %rd0, %r0; add.u64 %rd0, %rd_sa_base, %rd0;", ii, sb_stg_reg));
                let pred = if b2_iters * local_size > b2_u4_total {
                    format!("@%p_b_ltid{} ", ii)
                } else {
                    String::new()
                };
                p.line(&format!("{}st.shared.v4.u32 [%rd0], {{%pre_b{}, %pre_b{}, %pre_b{}, %pre_b{}}};", pred, r_off, r_off + 1, r_off + 2, r_off + 3));
            }
        }
    };
    let emit_cp_async_stage = |p: &mut PtxBuf, sa_stg_reg: &str, sb_stg_reg: &str| {
        for i in 0..a_iters {
            let ii = i as usize;
            let skip = p.next_lbl("gu128_sk_cpa");
            if a_iters * local_size > a_u4_total {
                p.line(&format!("@!%p_a_ltid{} bra {};", ii, skip));
            }
            p.line(&format!("add.u32 %r0, %r_sa_st{}, {}; cvt.u64.u32 %rd2, %r0; add.u64 %rd2, %rd_sa_base, %rd2;", ii, sa_stg_reg));
            p.line(&format!("setp.lt.u32 %p0, %ka{}, %K; and.pred %p0, %p0, %p_a_row{};", ii, ii));
            p.line("selp.u32 %r8, 16, 0, %p0;");
            p.line(&format!("selp.u64 %rd0, %rd_ga{}, %rd_x, %p0;", ii));
            p.line("cp.async.cg.shared.global.L2::cache_hint [%rd2], [%rd0], 16, %r8, %pol_act;");
            if a_iters * local_size > a_u4_total {
                p.lbl(&skip);
            }
        }
        if use_512_gu_ident {
            p.line(&format!("add.u32 %r0, %r_sb_st0, {}; cvt.u64.u32 %rd2, %r0; add.u64 %rd2, %rd_sa_base, %rd2;", sb_stg_reg));
            p.line("setp.lt.u32 %p0, %bl0, %b_end; and.pred %p0, %p0, %p_b_nok0;");
            p.line("selp.u32 %r13, 16, 0, %p0;");
            p.line("selp.u64 %rd0, %rd_gb0, %rd_x, %p0;");
            p.line("cp.async.cg.shared.global.L2::cache_hint [%rd2], [%rd0], 16, %r13, %pol_w;");
            p.line("selp.u64 %rd0, %rd_gb1, %rd_x, %p0;");
            p.line(&format!("cp.async.cg.shared.global.L2::cache_hint [%rd2+{}], [%rd0], 16, %r13, %pol_w;", smem_b_bytes));
        } else if use_256_gu_ident {
            p.line(&format!("add.u32 %r0, %r_sb_st0, {}; cvt.u64.u32 %rd2, %r0; add.u64 %rd2, %rd_sa_base, %rd2;", sb_stg_reg));
            p.line("setp.lt.u32 %p0, %bl0, %b_end; and.pred %p0, %p0, %p_b_nok0; selp.u32 %r13, 16, 0, %p0;");
            p.line("selp.u64 %rd0, %rd_gb0, %rd_x, %p0;");
            p.line("cp.async.cg.shared.global.L2::cache_hint [%rd2], [%rd0], 16, %r13, %pol_w;");
            p.line("selp.u64 %rd0, %rd_gb2, %rd_x, %p0;");
            p.line(&format!("cp.async.cg.shared.global.L2::cache_hint [%rd2+{}], [%rd0], 16, %r13, %pol_w;", smem_b_bytes));
            p.line("setp.lt.u32 %p0, %bl0, %b_end; and.pred %p0, %p0, %p_b_nok1; selp.u32 %r13, 16, 0, %p0;");
            p.line("selp.u64 %rd0, %rd_gb1, %rd_x, %p0;");
            p.line("cp.async.cg.shared.global.L2::cache_hint [%rd2+4096], [%rd0], 16, %r13, %pol_w;");
            p.line("selp.u64 %rd0, %rd_gb3, %rd_x, %p0;");
            p.line(&format!("cp.async.cg.shared.global.L2::cache_hint [%rd2+{}], [%rd0], 16, %r13, %pol_w;", smem_b_bytes + 4096));
        } else {
            for i in 0..b2_iters {
                let ii = i as usize;
                let skip = p.next_lbl("gu128_sk_cpb");
                if b2_iters * local_size > b2_u4_total {
                    p.line(&format!("@!%p_b_ltid{} bra {};", ii, skip));
                }
                p.line(&format!("add.u32 %r0, %r_sb_st{}, {}; cvt.u64.u32 %rd2, %r0; add.u64 %rd2, %rd_sa_base, %rd2;", ii, sb_stg_reg));
                p.line(&format!("setp.lt.u32 %p0, %bl{}, %b_end; and.pred %p0, %p0, %p_b_nok{};", ii, ii));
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
        emit_clk_init(p);
    }
    p.line("mov.u32 %r_sa_stg, 0; mov.u32 %r_sb_stg, 0;");
    let k_loop_end = p.next_lbl("gu128_k_end");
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
    let sm_ab_regs: Vec<String> = (0..(tm * 4) as usize)
        .map(|a| format!("%afrag{}", a))
        .chain((0..(tn * 4) as usize).map(|b| format!("%bfrag{}", b)))
        .collect();
    let sm_b_regs: Vec<String> = (0..(tn * 4) as usize)
        .map(|b| format!("%bfrag{}", b))
        .collect();
    let acc_gate_regs: Vec<String> = (0..(n_tiles_acc * 8))
        .map(|i| format!("%accg{}", i))
        .collect();
    let acc_up_regs: Vec<String> = (0..(n_tiles_acc * 8))
        .map(|i| format!("%accu{}", i))
        .collect();

    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%r_sa_stg");
    }
    if multi_stage_cp {
        p.line("mov.u32 %r_sa_pf, 0; mov.u32 %r_sb_pf, 0; mov.u32 %r_pf_b, %b_base; mov.u32 %r_pf_ahead, 0;");
        emit_cp_async_stage(p, "%r_sa_pf", "%r_sb_pf");
        emit_advance_ring_stage(p, "%r_sa_pf", a_stage_bytes, num_stages * a_stage_bytes);
        emit_advance_ring_stage(p, "%r_sb_pf", b_stage_bytes, num_stages * b_stage_bytes);
        p.line(&format!("add.u32 %r_pf_b, %r_pf_b, {};", bk_blocks));
        for _s in 1..(num_stages - 1) {
            p.line("setp.lt.u32 %p_pf_go, %r_pf_b, %b_end;");
            let pro_sk = p.next_lbl("gu128_pro_sk");
            p.line(&format!("@!%p_pf_go bra {};", pro_sk));
            emit_advance_ptrs(p);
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
            p.line("and.b32 %clk_tmp, %clk_t1, %clk_zero; add.u32 %r_sa_stg, %r_sa_stg, %clk_tmp;");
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

    let emit_next_k_prefetch = |p: &mut PtxBuf| {
        if multi_stage_cp {
            let skip_pf = p.next_lbl("gu128_sk_pf");
            p.line("setp.lt.u32 %p_pf_go, %r_pf_b, %b_end;");
            p.line(&format!("@!%p_pf_go bra {};", skip_pf));
            if profile_clocks {
                emit_clk_pin_start_u32(p, "%clk_t0", "%r_pf_b");
            }
            emit_advance_ptrs(p);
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
            let skip_pf = p.next_lbl("gu128_sk_pf");
            p.line(&format!("@!%p_next bra {};", skip_pf));
            if profile_clocks {
                emit_clk_pin_start_u32(p, "%clk_t0", "%r25");
            }
            emit_advance_ptrs(p);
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
        }
    };

    let emit_kk_staggered = |p: &mut PtxBuf, kk: u32, emit_pf_after_bu_ldsm: bool| {
        if profile_clocks {
            emit_clk_pin_start_u32(
                p,
                "%clk_t0",
                if kk == 0 { "%r_sa_stg" } else { "%r_sb_stg" },
            );
        }
        p.line("add.u32 %r24, %r_ldma0, %r_sa_stg;");
        if kk > 0 {
            p.line(&format!("xor.b32 %r24, %r24, {};", kk * 32));
        }
        p.line("cvt.u64.u32 %rd0, %r24; add.u64 %rd0, %rd_sa_base, %rd0;");
        for ti in 0..tm {
            let ao = (ti * 4) as usize;
            let off = ti * 16 * a_stride;
            if off == 0 {
                p.line(&format!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%afrag{}, %afrag{}, %afrag{}, %afrag{}}}, [%rd0];", ao, ao + 1, ao + 2, ao + 3));
            } else {
                p.line(&format!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%afrag{}, %afrag{}, %afrag{}, %afrag{}}}, [%rd0+{}];", ao, ao + 1, ao + 2, ao + 3, off));
            }
        }
        p.line("add.u32 %r25, %r_ldmb0, %r_sb_stg;");
        if kk > 0 {
            p.line(&format!("xor.b32 %r25, %r25, {};", kk * 32));
        }
        p.line("cvt.u64.u32 %rd1, %r25; add.u64 %rd1, %rd_sa_base, %rd1;");
        for tj in 0..tn {
            let bo = (tj * 4) as usize;
            let off = tj * 16 * b_stride;
            if off == 0 {
                p.line(&format!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bfrag{}, %bfrag{}, %bfrag{}, %bfrag{}}}, [%rd1];", bo, bo + 1, bo + 2, bo + 3));
            } else {
                p.line(&format!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bfrag{}, %bfrag{}, %bfrag{}, %bfrag{}}}, [%rd1+{}];", bo, bo + 1, bo + 2, bo + 3, off));
            }
        }
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_smem", &sm_ab_regs);
        }
        emit_mma_16x16x32_grid_ex(p, is_ampere_plus, tm, tn, "%afrag", "%bfrag", "%accg");
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t0", "%clk_t1", "%clk_mma", &acc_gate_regs);
        }
        for tj in 0..tn {
            let bo = (tj * 4) as usize;
            let off = smem_b_bytes + tj * 16 * b_stride;
            p.line(&format!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bfrag{}, %bfrag{}, %bfrag{}, %bfrag{}}}, [%rd1+{}];",
                bo, bo + 1, bo + 2, bo + 3, off
            ));
        }
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_smem", &sm_b_regs);
        }
        if emit_pf_after_bu_ldsm {
            emit_next_k_prefetch(p);
        }
        emit_mma_16x16x32_grid_ex(p, is_ampere_plus, tm, tn, "%afrag", "%bfrag", "%accu");
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t0", "%clk_t1", "%clk_mma", &acc_up_regs);
        }
    };

    let k_loop = p.next_lbl("gu128_k_loop");
    p.lbl(&k_loop);
    p.line(&format!("add.u32 %r25, %b_base, {};", bk_blocks));
    p.line("setp.lt.u32 %p_next, %r25, %b_end;");
    if !multi_stage_cp && is_ampere_plus {
        p.line(&format!("xor.b32 %r_sa_nstg, %r_sa_stg, {};", a_stage_bytes));
        p.line(&format!("xor.b32 %r_sb_nstg, %r_sb_stg, {};", b_stage_bytes));
    }

    // Staggered Gate-then-Up MMA passes (`kk = 0`, `kk = 1`) with next-K prefetch decoupled after kk=0 LDSM
    emit_kk_staggered(p, 0, true);
    p.line("add.u32 %cur_b, %b_base, 1;");
    p.line("setp.lt.u32 %p0, %cur_b, %b_end;");
    let skip_kk1 = p.next_lbl("gu128_sk_kk1");
    p.line(&format!("@!%p0 bra {};", skip_kk1));
    emit_kk_staggered(p, 1, false);
    p.lbl(&skip_kk1);

    let no_next_lbl = p.next_lbl("gu128_no_next");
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
            p.line(&format!("xor.b32 %r_sa_nstg, %r_sa_stg, {};", a_stage_bytes));
            p.line(&format!("xor.b32 %r_sb_nstg, %r_sb_stg, {};", b_stage_bytes));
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
                p.line("and.b32 %clk_tmp, %clk_t1, %clk_zero; add.u32 %r_sa_nstg, %r_sa_nstg, %clk_tmp;");
            }
            emit_store_a_regs(p, "%r_sa_nstg");
            emit_store_b2_regs(p, "%r_sb_nstg");
            if profile_clocks {
                emit_clk_add_now(p, "%clk_t0", "%clk_t1", "%clk_smem");
            }
        }
        p.line("mov.u32 %r_sa_stg, %r_sa_nstg; mov.u32 %r_sb_stg, %r_sb_nstg;");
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

    // Epilogue
    p.lbl(&k_loop_end);
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%K");
    }
    p.line("ld.param.u32 %M, [p_M]; ld.param.u32 %N, [p_N];");
    p.line("ld.param.u64 %rd_of32, [p_out_f32_ptr]; ld.param.u64 %rd_oq8, [p_out_q8_ptr];");
    let ep_nosk = p.next_lbl("gu128_ep_nosk");
    p.line(&format!("@!%p_splitk bra {};", ep_nosk));
    p.line("mov.u32 %slice_id, %ctaid.z; mul.wide.u32 %rd0, %M, %N; shl.b64 %rd0, %rd0, 2; cvt.u64.u32 %rd1, %slice_id; mul.lo.u64 %rd0, %rd0, %rd1;");
    p.line("add.u64 %rd_of32, %rd_of32, %rd0; add.u64 %rd_oq8, %rd_oq8, %rd0;");
    p.lbl(&ep_nosk);

    p.line("ld.param.u32 %flags, [p_flags];");
    p.line("not.pred %p_not_splitk, %p_splitk;");
    p.line("and.b32 %r0, %flags, 4; setp.ne.u32 %p_wi8, %r0, 0; and.pred %p_wi8, %p_wi8, %p_not_splitk;");
    p.line("and.b32 %r0, %flags, 8; setp.ne.u32 %p_wf32, %r0, 0;");
    p.line("and.b32 %r0, %flags, 8192; setp.ne.u32 %p_wf16, %r0, 0; and.pred %p_wf16, %p_wf16, %p_not_splitk;");
    p.line("and.b32 %r0, %flags, 16; setp.ne.u32 %p_tanh, %r0, 0;");
    p.line("and.b32 %r0, %flags, 256; setp.ne.u32 %p_act_row, %r0, 0;");
    p.line("and.b32 %r0, %flags, 2048; setp.ne.u32 %p_out_g32, %r0, 0;");
    p.line("and.b32 %r0, %flags, 4096; setp.ne.u32 %p_fwht, %r0, 0;");
    p.line("and.b32 %r0, %N, 127; setp.eq.u32 %p0, %r0, 0; not.pred %p1, %p_out_g32; and.pred %p_out_g128, %p1, %p0;");
    p.line("and.pred %p_fwht, %p_fwht, %p0; and.pred %p_fwht, %p_fwht, %p_not_splitk;");
    emit_warp_tile_ids(p, warps_n);
    emit_compute_x_sc(p, "%M", "%K", "%rd_x_sc");
    p.line("ld.param.u64 %rd_wg, [p_wg_ptr]; ld.param.u64 %rd_wu, [p_wu_ptr];");
    p.line("mad.lo.u32 %r10, %K, 16, 64;");

    let emit_guarded_st_v2_or_scalar =
        |p: &mut PtxBuf, ptr_reg: &str, r0: &str, r1: &str, r2: &str, r3: &str, tag: &str| {
            let slow = p.next_lbl(&format!("gu128_sks_{}", tag));
            let dn = p.next_lbl(&format!("gu128_skd_{}", tag));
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

    for tj in 0..tn {
        p.line(&format!("mad.lo.u32 %r28, %warp_n, {}, %n_base; add.u32 %r28, %r28, {}; add.u32 %r28, %r28, %t_col_pair;", wn, tj * 16));
        p.line("setp.lt.u32 %p0, %r28, %N;");
        p.line("and.b32 %r30, %N, 1; setp.eq.u32 %p5, %r30, 0;");
        p.line("add.u32 %r30, %r28, 1; setp.lt.u32 %p7, %r30, %N;");
        p.line("add.u32 %r30, %r28, 8; setp.lt.u32 %p8, %r30, %N;");
        p.line("add.u32 %r30, %r28, 9; setp.lt.u32 %p6, %r30, %N;");
        p.line("and.pred %p9, %p5, %p6;");

        for s in 0..4 {
            p.line(&format!("mov.f32 %swg{}, 0f3F800000; mov.f32 %swu{}, 0f3F800000;", s, s));
        }
        let skip_ep_sw = p.next_lbl(&format!("gu128_ep_sw{}", tj));
        p.line(&format!("@!%p0 bra {};", skip_ep_sw));
        p.line("shr.u32 %r29, %r28, 4; and.b32 %r30, %r28, 15; shl.b32 %r31, %r30, 2; cvt.u64.u32 %rd1, %r31;");
        p.line("mad.wide.u32 %rd0, %r29, %r10, %rd_wg; add.u64 %rd0, %rd0, %rd1;");
        p.line("ld.global.nc.v2.f32 {%swg0, %swg1}, [%rd0]; ld.global.nc.v2.f32 {%swg2, %swg3}, [%rd0+32];");
        p.line("mad.wide.u32 %rd0, %r29, %r10, %rd_wu; add.u64 %rd0, %rd0, %rd1;");
        p.line("ld.global.nc.v2.f32 {%swu0, %swu1}, [%rd0]; ld.global.nc.v2.f32 {%swu2, %swu3}, [%rd0+32];");
        p.lbl(&skip_ep_sw);

        for ti in 0..tm {
            let co = ((ti * tn + tj) * 8) as usize;
            p.line(&format!("mad.lo.u32 %r29, %warp_m, {}, %m_base; add.u32 %r29, %r29, {}; add.u32 %r29, %r29, %grp_id;", wm, ti * 16));
            for (row_idx, base_k) in [(0usize, 0usize), (1usize, 4usize)] {
                if row_idx > 0 {
                    p.line("add.u32 %r29, %r29, 8;");
                }
                p.line("setp.lt.u32 %p1, %r29, %M; and.pred %p1, %p1, %p0;");
                p.line("mov.f32 %f0, 0f3F800000;");
                let skip_xr = p.next_lbl(&format!("gu128_xr_{}_{}_{}", tj, ti, row_idx));
                p.line(&format!("@!%p_act_row bra {}; @!%p1 bra {};", skip_xr, skip_xr));
                p.line("mul.wide.u32 %rd0, %r29, 4; add.u64 %rd0, %rd_x_sc, %rd0; ld.global.nc.f32 %f0, [%rd0];");
                p.lbl(&skip_xr);

                for c in 0..4 {
                    let rg = format!("%resg{}", co + base_k + c);
                    let ag = format!("%accg{}", co + base_k + c);
                    let au = format!("%accu{}", co + base_k + c);
                    p.line(&format!("cvt.rn.f32.s32 %f1, {}; mul.f32 %f3, %swg{}, %f0; mul.f32 %f2, %f1, %f3;", ag, c));
                    p.line(&format!("cvt.rn.f32.s32 %f1, {}; mul.f32 %f3, %swu{}, %f0; mul.f32 %f4, %f1, %f3;", au, c));

                    let l_gelu = p.next_lbl(&format!("gu128_gelu_{}_{}_{}_{}", tj, ti, row_idx, c));
                    let l_act_done = p.next_lbl(&format!("gu128_actd_{}_{}_{}_{}", tj, ti, row_idx, c));
                    p.line(&format!("@%p_splitk mov.f32 %f{}, %f4;", 10 + c));
                    p.line(&format!("@%p_splitk selp.f32 {}, %f2, 0f00000000, %p1;", rg));
                    p.line(&format!("@%p_splitk bra {};", l_act_done));
                    p.line(&format!("@%p_tanh bra {};", l_gelu));
                    // SwiGLU: (g < -40.0) ? 0.0 : g / (1.0 + ex2(-g * LOG2E)) * u
                    p.line("setp.lt.f32 %p2, %f2, 0fC2200000;");
                    p.line("mul.f32 %f5, %f2, 0fBFB8AA3B; ex2.approx.f32 %f5, %f5; add.f32 %f5, %f5, 0f3F800000;");
                    p.line("div.rn.f32 %f5, %f2, %f5; selp.f32 %f5, 0f00000000, %f5, %p2; mul.f32 %f5, %f5, %f4;");
                    p.line(&format!("bra {};", l_act_done));

                    p.lbl(&l_gelu);
                    p.line("mul.f32 %f5, %f2, %f2; mul.f32 %f5, %f5, %f2; fma.rn.f32 %f5, %f5, 0f3D372713, %f2;");
                    p.line("mul.f32 %f5, %f5, 0f3F4C422A; min.f32 %f5, %f5, 0f41400000; max.f32 %f5, %f5, 0fC1400000;");
                    p.line("mul.f32 %f6, %f5, 0fC038AA3B; ex2.approx.f32 %f6, %f6; add.f32 %f6, %f6, 0f3F800000;");
                    p.line("div.rn.f32 %f6, 0f40000000, %f6; mul.f32 %f5, %f2, 0f3F000000; mul.f32 %f5, %f5, %f6; mul.f32 %f5, %f5, %f4;");

                    p.lbl(&l_act_done);
                    match c {
                        0 => p.line(&format!("@!%p_splitk selp.f32 {}, %f5, 0f00000000, %p1;", rg)),
                        1 => {
                            p.line("and.pred %p2, %p1, %p7;");
                            p.line(&format!("@!%p_splitk selp.f32 {}, %f5, 0f00000000, %p2;", rg));
                        }
                        2 => {
                            p.line("and.pred %p2, %p1, %p8;");
                            p.line(&format!("@!%p_splitk selp.f32 {}, %f5, 0f00000000, %p2;", rg));
                        }
                        _ => {
                            p.line("and.pred %p2, %p1, %p6;");
                            p.line(&format!("@!%p_splitk selp.f32 {}, %f5, 0f00000000, %p2;", rg));
                        }
                    }
                }

                // Write Split-K partial gate/up OR direct non-FWHT f32 output
                let skip_wf32 = p.next_lbl(&format!("gu128_sk_wf_{}_{}_{}", tj, ti, row_idx));
                let skip_sk_st = p.next_lbl(&format!("gu128_sk_st_{}_{}_{}", tj, ti, row_idx));
                p.line(&format!("@!%p_splitk bra {};", skip_sk_st));
                p.line(&format!("@!%p1 bra {};", skip_wf32));
                p.line("mad.wide.u32 %rd0, %r29, %N, 0; cvt.u64.u32 %rd1, %r28; add.u64 %rd0, %rd0, %rd1; shl.b64 %rd0, %rd0, 2;");
                p.line("add.u64 %rd1, %rd_of32, %rd0;");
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
                    "%f10",
                    "%f11",
                    "%f12",
                    "%f13",
                    &format!("su_{}_{}_{}", tj, ti, row_idx),
                );
                p.line(&format!("bra {};", skip_wf32));

                p.lbl(&skip_sk_st);
                p.line("not.pred %p2, %p_fwht; and.pred %p2, %p_wf32, %p2; and.pred %p2, %p2, %p1;");
                p.line(&format!("@!%p2 bra {};", skip_wf32));
                p.line("mad.wide.u32 %rd0, %r29, %N, 0; cvt.u64.u32 %rd1, %r28; add.u64 %rd0, %rd0, %rd1; shl.b64 %rd0, %rd0, 2; add.u64 %rd0, %rd_of32, %rd0;");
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

    let skip_wi8 = p.next_lbl("gu128_ep_end");
    p.line(&format!("@%p_splitk bra {};", skip_wi8));

    // 2-pass 64-row SMEM FWHT H_128 staging (`34816 B` SMEM across 2 chunks of `(warp_m >> 1) = 0..1`, `544 B` conflict-free stride)
    let no_fwht_ep = p.next_lbl("gu128_no_fwht");
    p.line("or.pred %p0, %p_wi8, %p_wf32; or.pred %p0, %p0, %p_wf16; and.pred %p0, %p0, %p_fwht;");
    p.line(&format!("@!%p0 bra {};", no_fwht_ep));

    // Synchronize all warps before overwriting K-loop SMEM with chunk 0..1 epilogue staging
    p.line("bar.sync 0;");
    p.line("selp.u32 %r30, 128, 32, %p_out_g128;");
    p.line("add.u32 %r31, %N, %r30; sub.u32 %r31, %r31, 1; div.u32 %r31, %r31, %r30;");
    p.line("mul.wide.u32 %rd0, %M, %N; shl.b64 %rd1, %rd0, 1; selp.u64 %rd0, %rd1, %rd0, %p_wf16;");
    p.line("add.u64 %rd0, %rd0, 255; and.b64 %rd0, %rd0, -256; selp.u64 %rd1, %rd_of32, %rd_oq8, %p_wf16; add.u64 %rd_out_sc, %rd1, %rd0;");
    p.line("mov.u32 %r32, %tid.x; shr.u32 %r32, %r32, 5;"); // lin_warp_id (0..15)
    p.line("shl.b32 %r37, %lane, 2; add.u32 %r37, %r37, %n_base;");

    let ep_stride_bytes = bn * 4 + 32; // 544 B (136 banks, 136 mod 32 == 8 -> 0 bank conflicts on STS.64 & LDS.128)
    let chunk_rows = wm * 2; // 64
    let total_warps = warps_m * warps_n; // 16
    let chunk_row_iters = chunk_rows / total_warps; // 4
    for chunk in 0..(warps_m / 2) {
        if chunk > 0 {
            p.line("bar.sync 0;");
        }
        let skip_chunk_st = p.next_lbl(&format!("gu128_fw_skst_{}", chunk));
        p.line(&format!("shr.u32 %r33, %warp_m, 1; setp.eq.u32 %p0, %r33, {};", chunk));
        p.line(&format!("@!%p0 bra {};", skip_chunk_st));
        for ti in 0..tm {
            p.line("and.b32 %r33, %warp_m, 1; shl.b32 %r33, %r33, 5; add.u32 %r33, %r33, %grp_id;");
            if ti > 0 {
                p.line(&format!("add.u32 %r33, %r33, {};", ti * 16));
            }
            for (row_idx, base_k) in [(0usize, 0usize), (1usize, 4usize)] {
                if row_idx > 0 {
                    p.line("add.u32 %r33, %r33, 8;");
                }
                for tj in 0..tn {
                    let co = ((ti * tn + tj) * 8) as usize;
                    p.line(&format!("mad.lo.u32 %r34, %warp_n, {}, {}; add.u32 %r34, %r34, %t_col_pair;", wn, tj * 16));
                    p.line(&format!("shl.b32 %r36, %r34, 2; mad.lo.u32 %r35, %r33, {}, %r36; cvt.u64.u32 %rd0, %r35; add.u64 %rd0, %rd_sa_base, %rd0;", ep_stride_bytes));
                    p.line(&format!("st.shared.v2.f32 [%rd0], {{%resg{}, %resg{}}};", co + base_k, co + base_k + 1));
                    p.line(&format!("st.shared.v2.f32 [%rd0+32], {{%resg{}, %resg{}}};", co + base_k + 2, co + base_k + 3));
                }
            }
        }
        p.lbl(&skip_chunk_st);
        p.line("bar.sync 0;");

        for it in 0..chunk_row_iters {
            p.line(&format!("add.u32 %r33, %r32, {};", it * total_warps)); // 0..63 within chunk
            p.line(&format!("add.u32 %r34, %m_base, {}; add.u32 %r34, %r34, %r33;", chunk * chunk_rows));
            p.line("setp.lt.u32 %p1, %r34, %M;");
            p.line(&format!("shl.b32 %r36, %lane, 4; mad.lo.u32 %r35, %r33, {}, %r36;", ep_stride_bytes));
            p.line("cvt.u64.u32 %rd0, %r35; add.u64 %rd0, %rd_sa_base, %rd0;");
            p.line("ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];");
            p.emit_fwht_128_4f("%f0", "%f1", "%f2", "%f3", "%lane", "%f8", "%f9", "%f10", "%r36", "%p2");

            let fw_sk_f32 = p.next_lbl(&format!("gu128_fw_f32_{}_{}", chunk, it));
            p.line("and.pred %p2, %p_wf32, %p1;");
            p.line(&format!("@!%p2 bra {};", fw_sk_f32));
            p.line("mad.wide.u32 %rd0, %r34, %N, 0; cvt.u64.u32 %rd1, %r37; add.u64 %rd0, %rd0, %rd1; shl.b64 %rd0, %rd0, 2; add.u64 %rd0, %rd_of32, %rd0;");
            p.line("st.global.v4.f32 [%rd0], {%f0, %f1, %f2, %f3};");
            p.lbl(&fw_sk_f32);

            let fw_sk_f16 = p.next_lbl(&format!("gu128_fw_f16_{}_{}", chunk, it));
            p.line(&format!("@!%p_wf16 bra {};", fw_sk_f16));
            for c in 0..4 {
                p.line(&format!("min.f32 %f{}, %f{}, 0f477FE000; max.f32 %f{}, %f{}, 0fC77FE000;", c, c, c, c));
                p.line(&format!("cvt.rn.f16.f32 %h{}, %f{};", c, c));
                p.line(&format!("abs.f32 %f{}, %f{};", 4 + c, c));
            }
            p.line("max.f32 %f4, %f4, %f5; max.f32 %f6, %f6, %f7; max.f32 %f4, %f4, %f6;");
            p.emit_warp_reduce_f32("%f4", "%f5", "max.f32", 16);
            p.line(&format!("@!%p1 bra {};", fw_sk_f16));
            p.line("mov.b32 %r38, {%h0, %h1}; mov.b32 %r39, {%h2, %h3};");
            p.line("mad.wide.u32 %rd0, %r34, %N, 0; cvt.u64.u32 %rd1, %r37; add.u64 %rd0, %rd0, %rd1; shl.b64 %rd0, %rd0, 1; add.u64 %rd0, %rd_of32, %rd0;");
            p.line("st.global.v2.u32 [%rd0], {%r38, %r39};");
            p.line("setp.eq.u32 %p2, %lane, 0;");
            let fw_sk_amax = p.next_lbl(&format!("gu128_fw_am_{}_{}", chunk, it));
            p.line(&format!("@!%p2 bra {};", fw_sk_amax));
            p.line("mov.b32 %r40, %f4; mul.wide.u32 %rd0, %r34, 4; add.u64 %rd0, %rd_out_sc, %rd0;");
            p.line("atom.global.max.u32 %r41, [%rd0], %r40;");
            p.lbl(&fw_sk_amax);
            p.lbl(&fw_sk_f16);

            let fw_sk_i8 = p.next_lbl(&format!("gu128_fw_i8_{}_{}", chunk, it));
            p.line(&format!("@!%p_wi8 bra {};", fw_sk_i8));
            for c in 0..4 {
                p.line(&format!("abs.f32 %f{}, %f{};", 4 + c, c));
            }
            p.line("max.f32 %f4, %f4, %f5; max.f32 %f6, %f6, %f7; max.f32 %f4, %f4, %f6;");
            let fw_no128 = p.next_lbl(&format!("gu128_fw_n128_{}_{}", chunk, it));
            let fw_rdo = p.next_lbl(&format!("gu128_fw_rdo_{}_{}", chunk, it));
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
            p.line("and.pred %p4, %p2, %p_out_g128; not.pred %p5, %p_out_g128; and.pred %p5, %p3, %p5; or.pred %p2, %p4, %p5;");
            let fw_sk_sc = p.next_lbl(&format!("gu128_fw_sc_{}_{}", chunk, it));
            p.line(&format!("@!%p2 bra {};", fw_sk_sc));
            p.line("shr.u32 %r43, %n_base, 7; shr.u32 %r44, %n_base, 5; shr.u32 %r45, %lane, 3; add.u32 %r44, %r44, %r45;");
            p.line("selp.u32 %r43, %r43, %r44, %p_out_g128;");
            p.line("mad.lo.u32 %r44, %r34, %r31, %r43; mul.wide.u32 %rd0, %r44, 4; add.u64 %rd0, %rd_out_sc, %rd0;");
            p.line("st.global.f32 [%rd0], %f5;");
            p.lbl(&fw_sk_sc);
            p.lbl(&fw_sk_i8);
        }
    }
    p.line(&format!("bra {};", skip_wi8));

    // Non-FWHT dynamic symmetric i8 epilogue (`write_i8` with `out_g128` or `out_g32`)
    p.lbl(&no_fwht_ep);
    p.line(&format!("@!%p_wi8 bra {};", skip_wi8));
    p.line("selp.u32 %r30, 128, 32, %p_out_g128;");
    p.line("add.u32 %r31, %N, %r30; sub.u32 %r31, %r31, 1; div.u32 %r31, %r31, %r30;");
    p.line("mul.wide.u32 %rd0, %M, %N; add.u64 %rd0, %rd0, 255; and.b64 %rd0, %rd0, -256; add.u64 %rd_out_sc, %rd_oq8, %rd0;");

    p.line("bar.sync 0;");
    // First store per-warp row amax for all (ti, row_idx) when out_g128, reuse %f10..%f13 for the 4 rows per warp!
    for ti in 0..tm {
        for (row_idx, base_k) in [(0usize, 0usize), (1usize, 4usize)] {
            let r_f = (ti as usize) * 2 + row_idx;
            p.line("mov.f32 %f0, 0f00000000;");
            for tj in 0..tn {
                let co = ((ti * tn + tj) * 8) as usize;
                for c in 0..4 {
                    p.line(&format!("abs.f32 %f1, %resg{}; max.f32 %f0, %f0, %f1;", co + base_k + c));
                }
            }
            p.line("shfl.sync.bfly.b32 %f1, %f0, 1, 31, 4294967295; max.f32 %f0, %f0, %f1;");
            p.line("shfl.sync.bfly.b32 %f1, %f0, 2, 31, 4294967295; max.f32 %f0, %f0, %f1;");
            p.line(&format!("mov.f32 %f{}, %f0;", 10 + r_f));
            p.line(&format!("mul.lo.u32 %r32, %warp_m, {}; add.u32 %r32, %r32, {}; add.u32 %r32, %r32, %grp_id;", wm, ti * 16 + row_idx as u32 * 8));
            p.line(&format!("mad.lo.u32 %r33, %r32, {}, %warp_n; mul.wide.u32 %rd0, %r33, 4; add.u64 %rd0, %rd_sa_base, %rd0;", warps_n));
            p.line("setp.eq.u32 %p0, %t_in_grp, 0; and.pred %p0, %p0, %p_out_g128; @%p0 st.shared.f32 [%rd0], %f0;");
        }
    }
    let skip_amax_bar = p.next_lbl("gu128_sk_amaxb");
    p.line(&format!("@!%p_out_g128 bra {};", skip_amax_bar));
    p.line("bar.sync 0;");
    p.lbl(&skip_amax_bar);

    for ti in 0..tm {
        for (row_idx, base_k) in [(0usize, 0usize), (1usize, 4usize)] {
            let r_f = (ti as usize) * 2 + row_idx;
            p.line(&format!("mul.lo.u32 %r32, %warp_m, {}; add.u32 %r32, %r32, {}; add.u32 %r32, %r32, %grp_id;", wm, ti * 16 + row_idx as u32 * 8));
            p.line("add.u32 %r34, %m_base, %r32; setp.lt.u32 %p1, %r34, %M;");
            p.line(&format!("mov.f32 %f0, %f{};", 10 + r_f));
            let skip_g128_max = p.next_lbl(&format!("gu128_sk_gmax_{}_{}", ti, row_idx));
            p.line(&format!("@!%p_out_g128 bra {};", skip_g128_max));
            p.line(&format!("mul.lo.u32 %r33, %r32, {}; mul.wide.u32 %rd0, %r33, 4; add.u64 %rd0, %rd_sa_base, %rd0;", warps_n));
            p.line("mov.f32 %f0, 0f00000000;");
            for wni in 0..warps_n {
                p.line(&format!("ld.shared.f32 %f1, [%rd0+{}]; max.f32 %f0, %f0, %f1;", wni * 4));
            }
            p.lbl(&skip_g128_max);

            p.line("div.rn.f32 %f2, %f0, 0f42FE0000;");
            p.line("setp.gt.f32 %p2, %f0, 0f00000000; div.rn.f32 %f3, 0f42FE0000, %f0; selp.f32 %f3, %f3, 0f00000000, %p2;");

            p.line("shr.u32 %r35, %n_base, 7;");
            p.line(&format!("mad.lo.u32 %r36, %warp_n, {}, %n_base; shr.u32 %r36, %r36, 5;", wn));
            p.line("selp.u32 %r35, %r35, %r36, %p_out_g128;");
            p.line("setp.eq.u32 %p3, %warp_n, 0; not.pred %p4, %p_out_g128; or.pred %p3, %p3, %p4;");
            p.line("setp.eq.u32 %p4, %t_in_grp, 0; and.pred %p3, %p3, %p4; and.pred %p3, %p3, %p1;");
            p.line("setp.lt.u32 %p4, %r35, %r31; and.pred %p3, %p3, %p4;");
            let skip_dsc = p.next_lbl(&format!("gu128_sk_dsc_{}_{}", ti, row_idx));
            p.line(&format!("@!%p3 bra {};", skip_dsc));
            p.line("mad.lo.u32 %r37, %r34, %r31, %r35; mul.wide.u32 %rd0, %r37, 4; add.u64 %rd0, %rd_out_sc, %rd0; st.global.f32 [%rd0], %f2;");
            p.lbl(&skip_dsc);

            for tj in 0..tn {
                let co = ((ti * tn + tj) * 8) as usize;
                for c in 0..4 {
                    p.line(&format!("mul.f32 %f4, %resg{}, %f3;", co + base_k + c));
                    p.emit_round_i8(&format!("%r{}", 10 + c), "%f4", "%f5", "%f6", "%p4");
                }
                p.emit_pack_16_i8_lanes("%r10", "%r11", "%r12", "%r13", "%r14", "%r15", "%r16", "%r17", "%r18", "%r19");
                p.line(&format!("mad.lo.u32 %r37, %warp_n, {}, %n_base; add.u32 %r37, %r37, {};", wn, tj * 16));
                p.line("setp.eq.u32 %p3, %t_in_grp, 0; setp.lt.u32 %p4, %r37, %N; and.pred %p3, %p3, %p4; and.pred %p3, %p3, %p1;");
                let skip_st16 = p.next_lbl(&format!("gu128_sk_st16_{}_{}_{}", ti, row_idx, tj));
                let slow_st16 = p.next_lbl(&format!("gu128_slow_st16_{}_{}_{}", ti, row_idx, tj));
                p.line(&format!("@!%p3 bra {};", skip_st16));
                p.line("mad.wide.u32 %rd0, %r34, %N, %rd_oq8; cvt.u64.u32 %rd1, %r37; add.u64 %rd0, %rd0, %rd1;");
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
        emit_clk_flush(p, 2);
    }
    p.lbl(&exit_lbl);
    p.line("ret;");
    p.raw("}\n");
}

/// Emits pure-`.s32` `32x32` All-Row (`GpuTcI8Row` + per-row activation) `out_f32` SwiGLU/GeLU-tanh
/// bandwidth kernel (`128` thr = `2x2` warps, `tm=1, tn=1`, structural `128`-thr Gate/Up identity).
pub(super) fn emit_gemm_gate_up_swiglu_i8_tc_row_m32n32(
    p: &mut PtxBuf,
    arch: &CudaArchProfile,
    profile_clocks: bool,
) {
    let cfg = GEMM_GATE_UP_SWIGLU_ROW_M32N32_CFG;
    let is_ampere_plus = arch.is_ampere_plus();
    let bm = cfg.bm;
    let bn = cfg.bn;
    let bk = cfg.bk;
    let warps_m = cfg.warps_m;
    let warps_n = cfg.warps_n;
    let wm = bm / warps_m; // 16
    let wn = bn / warps_n; // 16
    let bk_blocks = bk / 32; // 2
    let a_stage_bytes = bm * bk; // 2048
    let b_stage_bytes = bn * bk; // 2048
    let num_stages = gemm_tc_stages_for_profile(&cfg, arch, true);
    let multi_stage_cp = is_ampere_plus && num_stages >= 3;
    let grp_cap = compute_swizzle_grp_cap(arch, bm, bn, true);
    let smem_a_bytes = num_stages * a_stage_bytes;
    let smem_b_bytes = num_stages * b_stage_bytes;
    let smem_bg_off = smem_a_bytes;
    let total_smem_bytes = smem_a_bytes + 2 * smem_b_bytes;
    let norm_step_b = bk_blocks * 512;

    p.raw(&format!(".visible .entry {}(", cfg.name));
    p.raw("    .param .u64 p_wg_ptr,");
    p.raw("    .param .u64 p_wu_ptr,");
    p.raw("    .param .u64 p_x_i8_ptr,");
    p.raw("    .param .u64 p_out_f32_ptr,");
    p.raw("    .param .u64 p_out_q8_ptr,");
    p.raw("    .param .u32 p_M,");
    p.raw("    .param .u32 p_N,");
    p.raw("    .param .u32 p_K,");
    if profile_clocks {
        p.raw("    .param .u32 p_flags,");
        p.raw("    .param .u64 p_clock_prof_ptr");
    } else {
        p.raw("    .param .u32 p_flags");
    }
    p.raw(")");
    p.raw("{");
    p.line(&format!(".shared .align 16 .b8 smem[{}];", total_smem_bytes));

    p.line(".reg .pred %p<10>, %p_act_row, %p_tanh, %p_next, %p_a_row0, %p_b_nok0;");
    if multi_stage_cp {
        p.line(".reg .pred %p_pf_go;");
        p.line(".reg .u32 %r_sa_pf, %r_sb_pf, %r_pf_b, %r_pf_ahead;");
    }
    p.line(".reg .u32 %ltid, %cta_x, %cta_y, %m_tiles, %n_tiles, %wg_lin, %grp_m, %tpg, %grp_idx;");
    p.line(".reg .u32 %first_m, %rem_m, %cur_grp_m, %in_grp, %m_tile_off, %m_tile, %n_tile;");
    p.line(".reg .u32 %m_base, %n_base, %warp_id, %lane, %warp_m, %warp_n, %grp_id, %t_in_grp, %t_col_pair;");
    p.line(".reg .u32 %M, %N, %K, %flags, %n_blocks, %total_n16, %nt16_base;");
    p.line(".reg .u32 %r_sa_stg, %r_sb_stg, %r_sa_nstg, %r_sb_nstg, %b_base, %b_end, %cur_b;");
    p.line(".reg .u32 %ka0, %bl0, %r_sa_st0, %r_sb_st0, %r_ldma0, %r_ldmb0, %r<34>;");
    p.line(".reg .u64 %rd_wg, %rd_wu, %rd_x, %rd_of32, %rd_x_sc, %rd_sa_base, %rd_ga0, %rd_gb0, %rd_gb1, %rd<8>;");
    if is_ampere_plus {
        p.line(".reg .b64 %pol_act, %pol_w;");
    }
    p.line(".reg .s32 %accg<8>, %accu<8>;");
    p.line(".reg .f32 %swg<4>, %swu<4>, %f<12>;");
    p.line(".reg .b32 %afrag<4>, %bfrag<4>;");
    if !is_ampere_plus {
        p.line(".reg .u32 %pre_a<4>, %pre_b<8>;");
    }
    if profile_clocks {
        emit_clk_decls(p);
    }

    p.line("ld.param.u64 %rd_wg, [p_wg_ptr]; ld.param.u64 %rd_wu, [p_wu_ptr]; ld.param.u64 %rd_x, [p_x_i8_ptr];");
    p.line("ld.param.u32 %M, [p_M]; ld.param.u32 %N, [p_N]; ld.param.u32 %K, [p_K]; ld.param.u32 %flags, [p_flags];");
    let exit_lbl = p.next_lbl("gu32_exit");
    emit_cta_swizzle_and_ids(p, bm, bn, warps_n, "%M", "%N", &exit_lbl, grp_cap);

    p.line("shr.u32 %n_blocks, %K, 5; add.u32 %total_n16, %N, 15; shr.u32 %total_n16, %total_n16, 4; shr.u32 %nt16_base, %n_base, 4;");
    p.line("mov.u32 %b_base, 0; mov.u32 %b_end, %n_blocks;");
    p.line("mov.u64 %rd_sa_base, smem;");
    for idx in 0..8 {
        p.line(&format!("mov.s32 %accg{}, 0; mov.s32 %accu{}, 0;", idx, idx));
    }

    // A init (`local_size=128 == bm*4`)
    p.line("shr.u32 %r1, %ltid, 2; and.b32 %r2, %ltid, 3; add.u32 %r3, %m_base, %r1; setp.lt.u32 %p_a_row0, %r3, %M;");
    p.line("shl.b32 %ka0, %r2, 4; mad.wide.u32 %rd0, %r3, %K, %rd_x; cvt.u64.u32 %rd1, %ka0; add.u64 %rd_ga0, %rd0, %rd1;");
    p.line("shl.b32 %r3, %r1, 6; mov.u32 %r4, %ka0;");
    emit_xor_swizzle_k16(p, bk, "%r1", "%r4", "%r5", "%r7");
    p.line("add.u32 %r_sa_st0, %r3, %r4;");

    // B init (`128 == (32/16)*2*32`): i=0 Gate, i=1 Up at `+smem_b_bytes`
    p.line("mad.lo.u32 %r10, %K, 16, 64;");
    p.line("and.b32 %r1, %ltid, 1; shr.u32 %r2, %ltid, 1; and.b32 %r2, %r2, 15; shr.u32 %r3, %ltid, 5;");
    p.line("shr.u32 %r12, %r3, 1; and.b32 %r5, %r3, 1; add.u32 %r4, %nt16_base, %r12;");
    p.line("setp.lt.u32 %p_b_nok0, %r4, %total_n16; mov.u32 %bl0, %r5;");
    p.line("shl.b32 %r6, %r12, 4; add.u32 %r6, %r6, %r2; shl.b32 %r7, %r5, 1; add.u32 %r7, %r7, %r1; shl.b32 %r7, %r7, 4;");
    emit_xor_swizzle_k16(p, bk, "%r6", "%r7", "%r14", "%r15");
    p.line(&format!("mad.lo.u32 %r8, %r6, {}, %r7; add.u32 %r_sb_st0, %r8, {};", bk, smem_bg_off));
    p.line("shl.b32 %r8, %bl0, 9; shl.b32 %r9, %r2, 5; add.u32 %r8, %r8, %r9; shl.b32 %r9, %r1, 4; add.u32 %r8, %r8, %r9; add.u32 %r8, %r8, 64;");
    p.line("cvt.u64.u32 %rd1, %r8; mad.wide.u32 %rd0, %r4, %r10, %rd_wg; add.u64 %rd_gb0, %rd0, %rd1;");
    p.line("mad.wide.u32 %rd0, %r4, %r10, %rd_wu; add.u64 %rd_gb1, %rd0, %rd1;");

    p.line("and.b32 %r20, %lane, 15; and.b32 %r21, %lane, 16;");
    emit_ldm_swizzle_mask(p, bk, "%r20", "%r22", "%r23");
    p.line("xor.b32 %r23, %r21, %r22;");
    p.line(&format!("mul.lo.u32 %r24, %warp_m, {}; add.u32 %r24, %r24, %r20; mad.lo.u32 %r_ldma0, %r24, {}, %r23;", wm, bk));
    p.line(&format!("mul.lo.u32 %r25, %warp_n, {}; add.u32 %r25, %r25, %r20; mad.lo.u32 %r_ldmb0, %r25, {}, %r23; add.u32 %r_ldmb0, %r_ldmb0, {};", wn, bk, smem_bg_off));

    let emit_adv = |p: &mut PtxBuf| {
        p.line(&format!("add.u32 %ka0, %ka0, {}; add.u64 %rd_ga0, %rd_ga0, {}; add.u32 %bl0, %bl0, {}; add.u64 %rd_gb0, %rd_gb0, {}; add.u64 %rd_gb1, %rd_gb1, {};", bk, bk, bk_blocks, norm_step_b, norm_step_b));
    };
    let emit_cp_stg = |p: &mut PtxBuf, sa_r: &str, sb_r: &str| {
        p.line(&format!("add.u32 %r0, %r_sa_st0, {}; cvt.u64.u32 %rd2, %r0; add.u64 %rd2, %rd_sa_base, %rd2;", sa_r));
        p.line("setp.lt.u32 %p0, %ka0, %K; and.pred %p0, %p0, %p_a_row0; selp.u32 %r8, 16, 0, %p0; selp.u64 %rd0, %rd_ga0, %rd_x, %p0;");
        p.line("cp.async.cg.shared.global.L2::cache_hint [%rd2], [%rd0], 16, %r8, %pol_act;");
        p.line(&format!("add.u32 %r0, %r_sb_st0, {}; cvt.u64.u32 %rd2, %r0; add.u64 %rd2, %rd_sa_base, %rd2;", sb_r));
        p.line("setp.lt.u32 %p0, %bl0, %b_end; and.pred %p0, %p0, %p_b_nok0; selp.u32 %r9, 16, 0, %p0;");
        p.line("selp.u64 %rd0, %rd_gb0, %rd_x, %p0; cp.async.cg.shared.global.L2::cache_hint [%rd2], [%rd0], 16, %r9, %pol_w;");
        p.line("selp.u64 %rd0, %rd_gb1, %rd_x, %p0;");
        p.line(&format!("cp.async.cg.shared.global.L2::cache_hint [%rd2+{}], [%rd0], 16, %r9, %pol_w;", smem_b_bytes));
        p.line("cp.async.commit_group;");
    };

    if profile_clocks {
        emit_clk_init(p);
    }
    p.line("mov.u32 %r_sa_stg, 0; mov.u32 %r_sb_stg, 0;");
    let k_end = p.next_lbl("gu32_k_end");
    p.line("setp.ge.u32 %p0, %b_base, %b_end;");
    p.line(&format!("@%p0 bra {};", k_end));
    if is_ampere_plus {
        p.line("createpolicy.fractional.L2::evict_last.b64 %pol_act, 1.0;");
        p.line("createpolicy.fractional.L2::evict_first.b64 %pol_w, 1.0;");
    }

    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%r_sa_stg");
    }
    if multi_stage_cp {
        p.line("mov.u32 %r_sa_pf, 0; mov.u32 %r_sb_pf, 0; mov.u32 %r_pf_b, %b_base; mov.u32 %r_pf_ahead, 0;");
        emit_cp_stg(p, "%r_sa_pf", "%r_sb_pf");
        emit_advance_ring_stage(p, "%r_sa_pf", a_stage_bytes, num_stages * a_stage_bytes);
        emit_advance_ring_stage(p, "%r_sb_pf", b_stage_bytes, num_stages * b_stage_bytes);
        p.line(&format!("add.u32 %r_pf_b, %r_pf_b, {};", bk_blocks));
        for _s in 1..(num_stages - 1) {
            p.line("setp.lt.u32 %p_pf_go, %r_pf_b, %b_end;");
            let pro_sk = p.next_lbl("gu32_pro_sk");
            p.line(&format!("@!%p_pf_go bra {};", pro_sk));
            emit_adv(p);
            emit_cp_stg(p, "%r_sa_pf", "%r_sb_pf");
            emit_advance_ring_stage(p, "%r_sa_pf", a_stage_bytes, num_stages * a_stage_bytes);
            emit_advance_ring_stage(p, "%r_sb_pf", b_stage_bytes, num_stages * b_stage_bytes);
            p.line(&format!("add.u32 %r_pf_b, %r_pf_b, {};", bk_blocks));
            p.line("add.u32 %r_pf_ahead, %r_pf_ahead, 1;");
            p.lbl(&pro_sk);
        }
        emit_wait_group_dyn(p, "%r_pf_ahead", num_stages - 2);
    } else if is_ampere_plus {
        emit_cp_stg(p, "%r_sa_stg", "%r_sb_stg");
        p.line("cp.async.wait_group 0;");
    } else {
        p.line("mov.u32 %pre_a0, 0; mov.u32 %pre_a1, 0; mov.u32 %pre_a2, 0; mov.u32 %pre_a3, 0;");
        p.line("setp.lt.u32 %p0, %ka0, %K; and.pred %p0, %p0, %p_a_row0; @%p0 ld.global.nc.v4.u32 {%pre_a0, %pre_a1, %pre_a2, %pre_a3}, [%rd_ga0];");
        p.line("mov.u32 %pre_b0, 0; mov.u32 %pre_b1, 0; mov.u32 %pre_b2, 0; mov.u32 %pre_b3, 0;");
        p.line("mov.u32 %pre_b4, 0; mov.u32 %pre_b5, 0; mov.u32 %pre_b6, 0; mov.u32 %pre_b7, 0;");
        p.line("setp.lt.u32 %p0, %bl0, %b_end; and.pred %p0, %p0, %p_b_nok0;");
        p.line("@%p0 ld.global.cs.v4.u32 {%pre_b0, %pre_b1, %pre_b2, %pre_b3}, [%rd_gb0];");
        p.line("@%p0 ld.global.cs.v4.u32 {%pre_b4, %pre_b5, %pre_b6, %pre_b7}, [%rd_gb1];");
        p.line("add.u32 %r0, %r_sa_st0, %r_sa_stg; cvt.u64.u32 %rd0, %r0; add.u64 %rd0, %rd_sa_base, %rd0; st.shared.v4.u32 [%rd0], {%pre_a0, %pre_a1, %pre_a2, %pre_a3};");
        p.line("add.u32 %r0, %r_sb_st0, %r_sb_stg; cvt.u64.u32 %rd0, %r0; add.u64 %rd0, %rd_sa_base, %rd0;");
        p.line(&format!("st.shared.v4.u32 [%rd0], {{%pre_b0, %pre_b1, %pre_b2, %pre_b3}}; st.shared.v4.u32 [%rd0+{}], {{%pre_b4, %pre_b5, %pre_b6, %pre_b7}};", smem_b_bytes));
    }
    p.line("bar.sync 0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }

    let accg_regs: Vec<String> = (0..8).map(|i| format!("%accg{}", i)).collect();
    let accu_regs: Vec<String> = (0..8).map(|i| format!("%accu{}", i)).collect();

    let emit_kk = |p: &mut PtxBuf, kk: u32, pf: bool| {
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", if kk == 0 { "%r_sa_stg" } else { "%r_sb_stg" });
        }
        p.line("add.u32 %r24, %r_ldma0, %r_sa_stg;");
        if kk > 0 {
            p.line(&format!("xor.b32 %r24, %r24, {};", kk * 32));
        }
        p.line("cvt.u64.u32 %rd0, %r24; add.u64 %rd0, %rd_sa_base, %rd0;");
        p.line("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%afrag0, %afrag1, %afrag2, %afrag3}, [%rd0];");
        p.line("add.u32 %r25, %r_ldmb0, %r_sb_stg;");
        if kk > 0 {
            p.line(&format!("xor.b32 %r25, %r25, {};", kk * 32));
        }
        p.line("cvt.u64.u32 %rd1, %r25; add.u64 %rd1, %rd_sa_base, %rd1;");
        p.line("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%bfrag0, %bfrag1, %bfrag2, %bfrag3}, [%rd1];");
        emit_mma_16x16x32_grid_ex(p, is_ampere_plus, 1, 1, "%afrag", "%bfrag", "%accg");
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_mma", &accg_regs);
        }
        p.line(&format!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bfrag0, %bfrag1, %bfrag2, %bfrag3}}, [%rd1+{}];", smem_b_bytes));
        if pf {
            if multi_stage_cp {
                let sk_pf = p.next_lbl("gu32_sk_pf");
                p.line("setp.lt.u32 %p_pf_go, %r_pf_b, %b_end;");
                p.line(&format!("@!%p_pf_go bra {};", sk_pf));
                emit_adv(p);
                emit_cp_stg(p, "%r_sa_pf", "%r_sb_pf");
                emit_advance_ring_stage(p, "%r_sa_pf", a_stage_bytes, num_stages * a_stage_bytes);
                emit_advance_ring_stage(p, "%r_sb_pf", b_stage_bytes, num_stages * b_stage_bytes);
                p.line(&format!("add.u32 %r_pf_b, %r_pf_b, {};", bk_blocks));
                p.line("add.u32 %r_pf_ahead, %r_pf_ahead, 1;");
                p.lbl(&sk_pf);
            } else {
                let sk_pf = p.next_lbl("gu32_sk_pf");
                p.line(&format!("@!%p_next bra {};", sk_pf));
                emit_adv(p);
                if is_ampere_plus {
                    emit_cp_stg(p, "%r_sa_nstg", "%r_sb_nstg");
                } else {
                    p.line("mov.u32 %pre_a0, 0; mov.u32 %pre_a1, 0; mov.u32 %pre_a2, 0; mov.u32 %pre_a3, 0;");
                    p.line("setp.lt.u32 %p0, %ka0, %K; and.pred %p0, %p0, %p_a_row0; @%p0 ld.global.nc.v4.u32 {%pre_a0, %pre_a1, %pre_a2, %pre_a3}, [%rd_ga0];");
                    p.line("mov.u32 %pre_b0, 0; mov.u32 %pre_b1, 0; mov.u32 %pre_b2, 0; mov.u32 %pre_b3, 0;");
                    p.line("mov.u32 %pre_b4, 0; mov.u32 %pre_b5, 0; mov.u32 %pre_b6, 0; mov.u32 %pre_b7, 0;");
                    p.line("setp.lt.u32 %p0, %bl0, %b_end; and.pred %p0, %p0, %p_b_nok0;");
                    p.line("@%p0 ld.global.cs.v4.u32 {%pre_b0, %pre_b1, %pre_b2, %pre_b3}, [%rd_gb0];");
                    p.line("@%p0 ld.global.cs.v4.u32 {%pre_b4, %pre_b5, %pre_b6, %pre_b7}, [%rd_gb1];");
                }
                p.lbl(&sk_pf);
            }
        }
        emit_mma_16x16x32_grid_ex(p, is_ampere_plus, 1, 1, "%afrag", "%bfrag", "%accu");
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%b_base");
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_mma", &accu_regs);
        }
    };

    let k_loop = p.next_lbl("gu32_k_loop");
    p.lbl(&k_loop);
    p.line(&format!("add.u32 %r25, %b_base, {};", bk_blocks));
    p.line("setp.lt.u32 %p_next, %r25, %b_end;");
    if !multi_stage_cp && is_ampere_plus {
        p.line(&format!("xor.b32 %r_sa_nstg, %r_sa_stg, {}; xor.b32 %r_sb_nstg, %r_sb_stg, {};", a_stage_bytes, b_stage_bytes));
    }
    emit_kk(p, 0, true);
    p.line("add.u32 %cur_b, %b_base, 1; setp.lt.u32 %p0, %cur_b, %b_end;");
    let sk_kk1 = p.next_lbl("gu32_sk_kk1");
    p.line(&format!("@!%p0 bra {};", sk_kk1));
    emit_kk(p, 1, false);
    p.lbl(&sk_kk1);

    let no_next = p.next_lbl("gu32_no_next");
    p.line(&format!("@!%p_next bra {};", no_next));
    if multi_stage_cp {
        emit_advance_ring_stage(p, "%r_sa_stg", a_stage_bytes, num_stages * a_stage_bytes);
        emit_advance_ring_stage(p, "%r_sb_stg", b_stage_bytes, num_stages * b_stage_bytes);
        p.line("sub.u32 %r_pf_ahead, %r_pf_ahead, 1;");
        emit_wait_group_dyn(p, "%r_pf_ahead", num_stages - 2);
    } else {
        if !is_ampere_plus {
            p.line(&format!("xor.b32 %r_sa_nstg, %r_sa_stg, {}; xor.b32 %r_sb_nstg, %r_sb_stg, {};", a_stage_bytes, b_stage_bytes));
            p.line("add.u32 %r0, %r_sa_st0, %r_sa_nstg; cvt.u64.u32 %rd0, %r0; add.u64 %rd0, %rd_sa_base, %rd0; st.shared.v4.u32 [%rd0], {%pre_a0, %pre_a1, %pre_a2, %pre_a3};");
            p.line("add.u32 %r0, %r_sb_st0, %r_sb_nstg; cvt.u64.u32 %rd0, %r0; add.u64 %rd0, %rd_sa_base, %rd0;");
            p.line(&format!("st.shared.v4.u32 [%rd0], {{%pre_b0, %pre_b1, %pre_b2, %pre_b3}}; st.shared.v4.u32 [%rd0+{}], {{%pre_b4, %pre_b5, %pre_b6, %pre_b7}};", smem_b_bytes));
        } else {
            p.line("cp.async.wait_group 0;");
        }
        p.line("mov.u32 %r_sa_stg, %r_sa_nstg; mov.u32 %r_sb_stg, %r_sb_nstg;");
    }
    p.lbl(&no_next);
    p.line("bar.sync 0;");
    p.line(&format!("add.u32 %b_base, %b_base, {}; @%p_next bra {};", bk_blocks, k_loop));

    p.lbl(&k_end);
    p.line("ld.param.u32 %M, [p_M]; ld.param.u32 %N, [p_N]; ld.param.u64 %rd_of32, [p_out_f32_ptr]; ld.param.u32 %flags, [p_flags];");
    p.line("and.b32 %r0, %flags, 16; setp.ne.u32 %p_tanh, %r0, 0;");
    p.line("and.b32 %r0, %flags, 256; setp.ne.u32 %p_act_row, %r0, 0;");
    emit_warp_tile_ids(p, warps_n);
    emit_compute_x_sc(p, "%M", "%K", "%rd_x_sc");
    p.line("ld.param.u64 %rd_wg, [p_wg_ptr]; ld.param.u64 %rd_wu, [p_wu_ptr]; mad.lo.u32 %r10, %K, 16, 64;");
    p.line("mad.lo.u32 %r20, %warp_n, 16, %n_base; add.u32 %r20, %r20, %t_col_pair;");
    p.line("setp.lt.u32 %p0, %r20, %N;");
    p.line("and.b32 %r11, %N, 1; setp.eq.u32 %p5, %r11, 0;");
    p.line("add.u32 %r11, %r20, 1; setp.lt.u32 %p7, %r11, %N;");
    p.line("add.u32 %r11, %r20, 8; setp.lt.u32 %p8, %r11, %N;");
    p.line("add.u32 %r11, %r20, 9; setp.lt.u32 %p6, %r11, %N;");
    p.line("and.pred %p9, %p5, %p6;");
    for s in 0..4 {
        p.line(&format!("mov.f32 %swg{}, 0f3F800000; mov.f32 %swu{}, 0f3F800000;", s, s));
    }
    let sk_ep_sw = p.next_lbl("gu32_ep_sw");
    p.line(&format!("@!%p0 bra {};", sk_ep_sw));
    p.line("shr.u32 %r21, %r20, 4; and.b32 %r22, %r20, 15; shl.b32 %r23, %r22, 2; cvt.u64.u32 %rd1, %r23;");
    p.line("mad.wide.u32 %rd0, %r21, %r10, %rd_wg; add.u64 %rd0, %rd0, %rd1;");
    p.line("ld.global.nc.v2.f32 {%swg0, %swg1}, [%rd0]; ld.global.nc.v2.f32 {%swg2, %swg3}, [%rd0+32];");
    p.line("mad.wide.u32 %rd0, %r21, %r10, %rd_wu; add.u64 %rd0, %rd0, %rd1;");
    p.line("ld.global.nc.v2.f32 {%swu0, %swu1}, [%rd0]; ld.global.nc.v2.f32 {%swu2, %swu3}, [%rd0+32];");
    p.lbl(&sk_ep_sw);

    p.line(&format!("mad.lo.u32 %r21, %warp_m, {}, %m_base; add.u32 %r21, %r21, %grp_id;", wm));
    for (row_idx, base_k) in [(0usize, 0usize), (1usize, 4usize)] {
        if row_idx > 0 {
            p.line("add.u32 %r21, %r21, 8;");
        }
        p.line("setp.lt.u32 %p1, %r21, %M; and.pred %p1, %p1, %p0;");
        let sk_r = p.next_lbl(&format!("gu32_sk_r{}", row_idx));
        p.line(&format!("@!%p1 bra {};", sk_r));
        p.line("mov.f32 %f0, 0f3F800000;");
        let sk_xr = p.next_lbl(&format!("gu32_sk_xr{}", row_idx));
        p.line(&format!("@!%p_act_row bra {};", sk_xr));
        p.line("mul.wide.u32 %rd0, %r21, 4; add.u64 %rd0, %rd_x_sc, %rd0; ld.global.nc.f32 %f0, [%rd0];");
        p.lbl(&sk_xr);
        for c in 0..4 {
            p.line(&format!("cvt.rn.f32.s32 %f1, %accg{}; mul.f32 %f3, %swg{}, %f0; mul.f32 %f2, %f1, %f3;", base_k + c, c));
            p.line(&format!("cvt.rn.f32.s32 %f1, %accu{}; mul.f32 %f3, %swu{}, %f0; mul.f32 %f4, %f1, %f3;", base_k + c, c));
            let l_gl = p.next_lbl(&format!("gu32_gl_{}_{}", row_idx, c));
            let l_dn = p.next_lbl(&format!("gu32_dn_{}_{}", row_idx, c));
            p.line(&format!("@%p_tanh bra {};", l_gl));
            p.line("setp.lt.f32 %p2, %f2, 0fC2200000; mul.f32 %f5, %f2, 0fBFB8AA3B; ex2.approx.f32 %f5, %f5; add.f32 %f5, %f5, 0f3F800000;");
            p.line(&format!("div.rn.f32 %f5, %f2, %f5; selp.f32 %f5, 0f00000000, %f5, %p2; mul.f32 %f{}, %f5, %f4; bra {};", 8 + c, l_dn));
            p.lbl(&l_gl);
            p.line("mul.f32 %f5, %f2, %f2; mul.f32 %f5, %f5, %f2; fma.rn.f32 %f5, %f5, 0f3D372713, %f2;");
            p.line("mul.f32 %f5, %f5, 0f3F4C422A; min.f32 %f5, %f5, 0f41400000; max.f32 %f5, %f5, 0fC1400000;");
            p.line("mul.f32 %f6, %f5, 0fC038AA3B; ex2.approx.f32 %f6, %f6; add.f32 %f6, %f6, 0f3F800000;");
            p.line(&format!("div.rn.f32 %f6, 0f40000000, %f6; mul.f32 %f5, %f2, 0f3F000000; mul.f32 %f5, %f5, %f6; mul.f32 %f{}, %f5, %f4;", 8 + c));
            p.lbl(&l_dn);
        }
        p.line("mad.wide.u32 %rd0, %r21, %N, 0; cvt.u64.u32 %rd1, %r20; add.u64 %rd0, %rd0, %rd1; shl.b64 %rd0, %rd0, 2; add.u64 %rd0, %rd_of32, %rd0;");
        let slow = p.next_lbl(&format!("gu32_slow_{}", row_idx));
        p.line(&format!("@!%p9 bra {};", slow));
        p.line("st.global.v2.f32 [%rd0], {%f8, %f9}; st.global.v2.f32 [%rd0+32], {%f10, %f11};");
        p.line(&format!("bra {};", sk_r));
        p.lbl(&slow);
        p.line("st.global.f32 [%rd0], %f8; @%p7 st.global.f32 [%rd0+4], %f9; @%p8 st.global.f32 [%rd0+32], %f10; @%p6 st.global.f32 [%rd0+36], %f11;");
        p.lbl(&sk_r);
    }

    if profile_clocks {
        emit_clk_flush(p, 2);
    }
    p.lbl(&exit_lbl);
    p.line("ret;");
    p.raw("}\n");
}

