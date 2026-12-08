// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! PTX emitters for pooling, vocabulary gather, prefix KV splice, LayerNorm, and GELU kernels.

use super::buf::*;
use super::config::*;

/// Emits `pool_norm_l2` (Pooling: LastToken=0, Cls=1, Mean=2, None=3 -> optional RMSNorm -> MRL truncation -> L2 normalize).
pub(super) fn emit_pool_norm_l2(p: &mut PtxBuf) {
    p.raw(".visible .entry pool_norm_l2(");
    p.raw("    .param .u64 p_x_ptr,");
    p.raw("    .param .u64 p_gamma_ptr,");
    p.raw("    .param .u64 p_out_ptr,");
    p.raw("    .param .u64 p_pool_indices_ptr,");
    p.raw("    .param .u32 p_num_items,");
    p.raw("    .param .u32 p_seq_len,");
    p.raw("    .param .u32 p_d_model,");
    p.raw("    .param .u32 p_d_mrl,");
    p.raw("    .param .u32 p_pooling_type,");
    p.raw("    .param .f32 p_eps,");
    p.raw("    .param .u32 p_flags");
    p.raw(")");
    p.raw("{");
    p.line(".shared .align 4 .f32 smem_warp[8];");
    p.line(".shared .align 4 .f32 smem_scalar;");
    p.line(".reg .pred %p<12>;");
    p.line(".reg .pred %p_norm, %p_l2, %p_vec4;");
    p.line(".reg .u32 %item, %ltid, %warp_id, %lane, %num_items, %seq_len, %dm, %dmrl, %ptype, %flags;");
    p.line(".reg .u32 %st_tok, %en_tok, %tok, %r<16>;");
    p.line(".reg .f32 %eps, %inv_rms, %inv_l2, %ma<32>, %f<16>;");
    p.line(".reg .u64 %rd_x, %rd_gam, %rd_out, %rd_pidx, %rd_tok, %rd<8>;");

    let exit_lbl = p.next_lbl("pl_exit");
    p.line("mov.u32 %item, %ctaid.x;");
    p.line("ld.param.u32 %num_items, [p_num_items];");
    p.line("setp.ge.u32 %p0, %item, %num_items;");
    p.line(&format!("@%p0 bra {};", exit_lbl));

    p.line("mov.u32 %ltid, %tid.x; shr.u32 %warp_id, %ltid, 5; and.b32 %lane, %ltid, 31;");
    p.line("ld.param.u64 %rd_x, [p_x_ptr]; ld.param.u64 %rd_gam, [p_gamma_ptr]; ld.param.u64 %rd_out, [p_out_ptr]; ld.param.u64 %rd_pidx, [p_pool_indices_ptr];");
    p.line("ld.param.u32 %seq_len, [p_seq_len]; ld.param.u32 %dm, [p_d_model]; ld.param.u32 %dmrl, [p_d_mrl]; ld.param.u32 %ptype, [p_pooling_type];");
    p.line("ld.param.f32 %eps, [p_eps]; ld.param.u32 %flags, [p_flags];");

    p.line("min.u32 %dmrl, %dmrl, %dm;");
    p.line("and.b32 %r0, %flags, 1; setp.ne.u32 %p0, %r0, 0; setp.ne.u64 %p1, %rd_gam, 0; and.pred %p_norm, %p0, %p1;");
    p.line("and.b32 %r0, %flags, 2; setp.ne.u32 %p_l2, %r0, 0;");
    p.line("and.b32 %r0, %flags, 4; setp.ne.u32 %p2, %r0, 0;");
    p.line("mov.u32 %st_tok, 0; mov.u32 %en_tok, %seq_len;");
    p.line("setp.ne.u64 %p0, %rd_pidx, 0;");
    let no_pidx = p.next_lbl("pl_nopidx");
    p.line(&format!("@!%p0 bra {};", no_pidx));
    p.line("mul.wide.u32 %rd0, %item, 8; add.u64 %rd0, %rd_pidx, %rd0; ld.global.nc.v2.u32 {%st_tok, %en_tok}, [%rd0];");
    p.lbl(&no_pidx);
    p.line("selp.u32 %st_tok, %item, %st_tok, %p2;");
    p.line("add.u32 %r1, %item, 1;");
    p.line("selp.u32 %en_tok, %r1, %en_tok, %p2;");

    p.line("mul.wide.u32 %rd0, %item, %dmrl; shl.b64 %rd0, %rd0, 2; add.u64 %rd_out, %rd_out, %rd0;");

    let non_empty_lbl = p.next_lbl("pl_nonempty");
    p.line(&format!("setp.lt.u32 %p0, %st_tok, %en_tok; @%p0 bra {};", non_empty_lbl));
    p.line("mov.u32 %r2, %ltid;");
    let zero_l = p.next_lbl("pl_zerol");
    p.lbl(&zero_l);
    p.line(&format!("setp.ge.u32 %p0, %r2, %dmrl; @%p0 bra {};", exit_lbl));
    p.line("mul.wide.u32 %rd0, %r2, 4; add.u64 %rd0, %rd_out, %rd0; st.global.f32 [%rd0], 0f00000000;");
    p.line("add.u32 %r2, %r2, 256;");
    p.line(&format!("bra {};", zero_l));
    p.lbl(&non_empty_lbl);

    let emit_wg_sum = |p: &mut PtxBuf, val_reg: &str, out_reg: &str| {
        p.line(&format!("mov.f32 %f10, {};", val_reg));
        p.emit_warp_reduce_f32("%f10", "%f11", "add.f32", 16);
        p.line("setp.eq.u32 %p0, %lane, 0; mov.u64 %rd0, smem_warp; mul.wide.u32 %rd1, %warp_id, 4; add.u64 %rd0, %rd0, %rd1; @%p0 st.shared.f32 [%rd0], %f10; bar.sync 0;");
        p.line("setp.eq.u32 %p0, %ltid, 0;");
        let sk = p.next_lbl("pl_skws");
        p.line(&format!("@!%p0 bra {};", sk));
        p.line("mov.f32 %f11, 0f00000000; mov.u64 %rd0, smem_warp;");
        for w in 0..8 {
            p.line(&format!("ld.shared.f32 %f12, [%rd0+{}]; add.f32 %f11, %f11, %f12;", w * 4));
        }
        p.line("mov.u64 %rd0, smem_scalar; st.shared.f32 [%rd0], %f11;");
        p.lbl(&sk);
        p.line("bar.sync 0; mov.u64 %rd0, smem_scalar;");
        p.line(&format!("ld.shared.f32 {}, [%rd0];", out_reg));
    };

    // Single-token branch: pooling_type != 2 || end_tok <= start_tok + 1
    p.line("setp.ne.u32 %p0, %ptype, 2;");
    p.line("add.u32 %r0, %st_tok, 1; setp.le.u32 %p1, %en_tok, %r0;");
    p.line("or.pred %p0, %p0, %p1;");
    let mean_lbl = p.next_lbl("pl_mean");
    p.line(&format!("@!%p0 bra {};", mean_lbl));

    p.line("setp.eq.u32 %p0, %ptype, 1;");
    p.line("sub.u32 %r1, %en_tok, 1;");
    p.line("selp.u32 %tok, %st_tok, %r1, %p0;");
    p.line("mul.wide.u32 %rd0, %tok, %dm; shl.b64 %rd0, %rd0, 2; add.u64 %rd_tok, %rd_x, %rd0;");

    p.line("mov.f32 %inv_rms, 0f3F800000;");
    let sk_sn = p.next_lbl("pl_sksn");
    p.line(&format!("@!%p_norm bra {};", sk_sn));
    p.line("mov.f32 %f0, 0f00000000; mov.u32 %r2, %ltid;");
    let sq_l = p.next_lbl("pl_sql");
    let sq_dn = p.next_lbl("pl_sqdn");
    p.lbl(&sq_l);
    p.line(&format!("setp.ge.u32 %p0, %r2, %dm; @%p0 bra {};", sq_dn));
    p.line("mul.wide.u32 %rd0, %r2, 4; add.u64 %rd0, %rd_tok, %rd0; ld.global.nc.f32 %f1, [%rd0];");
    p.line("fma.rn.f32 %f0, %f1, %f1, %f0; add.u32 %r2, %r2, 256;");
    p.line(&format!("bra {};", sq_l));
    p.lbl(&sq_dn);
    emit_wg_sum(p, "%f0", "%f2");
    p.line("cvt.rn.f32.u32 %f3, %dm; div.rn.f32 %f2, %f2, %f3; add.f32 %f2, %f2, %eps; sqrt.rn.f32 %f2, %f2; div.rn.f32 %inv_rms, 0f3F800000, %f2;");
    p.lbl(&sk_sn);

    p.line("mov.f32 %inv_l2, 0f3F800000;");
    let sk_sl2 = p.next_lbl("pl_sksl2");
    p.line(&format!("@!%p_l2 bra {};", sk_sl2));
    p.line("mov.f32 %f0, 0f00000000; mov.u32 %r2, %ltid;");
    let l2_l = p.next_lbl("pl_l2l");
    let l2_dn = p.next_lbl("pl_l2dn");
    p.lbl(&l2_l);
    p.line(&format!("setp.ge.u32 %p0, %r2, %dmrl; @%p0 bra {};", l2_dn));
    p.line("mul.wide.u32 %rd0, %r2, 4; add.u64 %rd1, %rd_tok, %rd0; ld.global.nc.f32 %f1, [%rd1];");
    let l2_nn = p.next_lbl("pl_l2nn");
    p.line(&format!("@!%p_norm bra {};", l2_nn));
    p.line("add.u64 %rd2, %rd_gam, %rd0; ld.global.nc.f32 %f2, [%rd2]; mul.f32 %f1, %f1, %inv_rms; mul.f32 %f1, %f1, %f2;");
    p.lbl(&l2_nn);
    p.line("fma.rn.f32 %f0, %f1, %f1, %f0; add.u32 %r2, %r2, 256;");
    p.line(&format!("bra {};", l2_l));
    p.lbl(&l2_dn);
    emit_wg_sum(p, "%f0", "%f2");
    p.line("add.f32 %f2, %f2, 0f2B8CBCCC; sqrt.rn.f32 %f2, %f2; div.rn.f32 %inv_l2, 0f3F800000, %f2;"); // +1e-12
    p.lbl(&sk_sl2);

    p.line("mov.u32 %r2, %ltid;");
    let st_l = p.next_lbl("pl_stl");
    p.lbl(&st_l);
    p.line(&format!("setp.ge.u32 %p0, %r2, %dmrl; @%p0 bra {};", exit_lbl));
    p.line("mul.wide.u32 %rd0, %r2, 4; add.u64 %rd1, %rd_tok, %rd0; ld.global.nc.f32 %f1, [%rd1];");
    let st_nn = p.next_lbl("pl_stnn");
    p.line(&format!("@!%p_norm bra {};", st_nn));
    p.line("add.u64 %rd2, %rd_gam, %rd0; ld.global.nc.f32 %f2, [%rd2]; mul.f32 %f1, %f1, %inv_rms; mul.f32 %f1, %f1, %f2;");
    p.lbl(&st_nn);
    p.line("mul.f32 %f1, %f1, %inv_l2; add.u64 %rd3, %rd_out, %rd0; st.global.f32 [%rd3], %f1; add.u32 %r2, %r2, 256;");
    p.line(&format!("bra {};", st_l));

    // Mean pooling branch
    p.lbl(&mean_lbl);
    for idx in 0..32usize {
        p.line(&format!("mov.f32 %ma{}, 0f00000000;", idx));
    }
    p.line("mov.u32 %tok, %st_tok;");
    let mt_l = p.next_lbl("pl_mtl");
    let mt_dn = p.next_lbl("pl_mtdn");
    p.lbl(&mt_l);
    p.line(&format!("setp.ge.u32 %p0, %tok, %en_tok; @%p0 bra {};", mt_dn));
    p.line("mul.wide.u32 %rd0, %tok, %dm; shl.b64 %rd0, %rd0, 2; add.u64 %rd_tok, %rd_x, %rd0;");
    for idx in 0..32usize {
        let sk_i = p.next_lbl(&format!("pl_mi_{}", idx));
        p.line(&format!("add.u32 %r2, %ltid, {}; setp.ge.u32 %p0, %r2, %dm; @%p0 bra {};", idx * 256, sk_i));
        p.line("mul.wide.u32 %rd0, %r2, 4; add.u64 %rd0, %rd_tok, %rd0; ld.global.nc.f32 %f1, [%rd0];");
        p.line(&format!("add.f32 %ma{}, %ma{}, %f1;", idx, idx));
        p.lbl(&sk_i);
    }
    p.line("add.u32 %tok, %tok, 1;");
    p.line(&format!("bra {};", mt_l));

    p.lbl(&mt_dn);
    p.line("sub.u32 %r0, %en_tok, %st_tok; cvt.rn.f32.u32 %f4, %r0; div.rn.f32 %f4, 0f3F800000, %f4;"); // inv_cnt
    p.line("mov.f32 %f0, 0f00000000;");
    for idx in 0..32usize {
        let sk_i = p.next_lbl(&format!("pl_msq_{}", idx));
        p.line(&format!("add.u32 %r2, %ltid, {}; setp.ge.u32 %p0, %r2, %dm; @%p0 bra {};", idx * 256, sk_i));
        p.line(&format!("mul.f32 %ma{}, %ma{}, %f4;", idx, idx));
        p.line(&format!("fma.rn.f32 %f0, %ma{}, %ma{}, %f0;", idx, idx));
        p.lbl(&sk_i);
    }
    p.line("mov.f32 %inv_rms, 0f3F800000;");
    let sk_mn = p.next_lbl("pl_skmn");
    p.line(&format!("@!%p_norm bra {};", sk_mn));
    emit_wg_sum(p, "%f0", "%f2");
    p.line("cvt.rn.f32.u32 %f3, %dm; div.rn.f32 %f2, %f2, %f3; add.f32 %f2, %f2, %eps; sqrt.rn.f32 %f2, %f2; div.rn.f32 %inv_rms, 0f3F800000, %f2;");
    p.lbl(&sk_mn);

    p.line("mov.f32 %f0, 0f00000000;");
    for idx in 0..32usize {
        let sk_i = p.next_lbl(&format!("pl_mnm_{}", idx));
        p.line(&format!("add.u32 %r2, %ltid, {}; setp.ge.u32 %p0, %r2, %dmrl; @%p0 bra {};", idx * 256, sk_i));
        let sk_ng = p.next_lbl(&format!("pl_skng_{}", idx));
        p.line(&format!("@!%p_norm bra {};", sk_ng));
        p.line("mul.wide.u32 %rd0, %r2, 4; add.u64 %rd0, %rd_gam, %rd0; ld.global.nc.f32 %f2, [%rd0];");
        p.line(&format!("mul.f32 %ma{}, %ma{}, %inv_rms; mul.f32 %ma{}, %ma{}, %f2;", idx, idx, idx, idx));
        p.lbl(&sk_ng);
        p.line(&format!("fma.rn.f32 %f0, %ma{}, %ma{}, %f0;", idx, idx));
        p.lbl(&sk_i);
    }
    p.line("mov.f32 %inv_l2, 0f3F800000;");
    let sk_ml2 = p.next_lbl("pl_skml2");
    p.line(&format!("@!%p_l2 bra {};", sk_ml2));
    emit_wg_sum(p, "%f0", "%f2");
    p.line("add.f32 %f2, %f2, 0f2B8CBCCC; sqrt.rn.f32 %f2, %f2; div.rn.f32 %inv_l2, 0f3F800000, %f2;");
    p.lbl(&sk_ml2);

    for idx in 0..32usize {
        let sk_i = p.next_lbl(&format!("pl_mst_{}", idx));
        p.line(&format!("add.u32 %r2, %ltid, {}; setp.ge.u32 %p0, %r2, %dmrl; @%p0 bra {};", idx * 256, sk_i));
        p.line(&format!("mul.f32 %f1, %ma{}, %inv_l2;", idx));
        p.line("mul.wide.u32 %rd0, %r2, 4; add.u64 %rd0, %rd_out, %rd0; st.global.f32 [%rd0], %f1;");
        p.lbl(&sk_i);
    }

    p.lbl(&exit_lbl);
    p.line("ret;");
    p.raw("}\n");
}

/// Emits `vocab_gather_bf16_to_x`: gathers `[M, D]` BF16 rows from VRAM-resident `token_embd.weight`
/// using compact 4B `u32` token IDs (vectorized `v4.u32` = 8 BF16s per lane + scalar tail).
/// `flags & 1` writes unpacked `F32` (`num_layers == 0`), otherwise writes packed `BF16`.
pub(super) fn emit_vocab_gather_bf16_to_x(p: &mut PtxBuf) {
    p.raw(".visible .entry vocab_gather_bf16_to_x(");
    p.raw("    .param .u64 p_vocab_ptr,");
    p.raw("    .param .u64 p_tok_ids_ptr,");
    p.raw("    .param .u64 p_out_ptr,");
    p.raw("    .param .u32 p_M,");
    p.raw("    .param .u32 p_D,");
    p.raw("    .param .u32 p_vocab_rows,");
    p.raw("    .param .u32 p_flags");
    p.raw(")");
    p.raw("{");
    p.line(".reg .pred %p<4>;");
    p.line(".reg .u32 %m, %M, %D, %vrows, %flags, %ltid, %tok, %col, %d_vec, %r<16>;");
    p.line(".reg .u64 %rd_src, %rd_dst, %rd<6>;");

    let exit_lbl = p.next_lbl("vg_exit");
    let vec_loop = p.next_lbl("vg_vloop");
    let vec_done = p.next_lbl("vg_vdone");
    let tail_loop = p.next_lbl("vg_tloop");

    p.line("mov.u32 %m, %ctaid.x; ld.param.u32 %M, [p_M];");
    p.line(&format!("setp.ge.u32 %p0, %m, %M; @%p0 bra {};", exit_lbl));
    p.line("ld.param.u32 %D, [p_D]; ld.param.u32 %vrows, [p_vocab_rows]; ld.param.u32 %flags, [p_flags];");
    p.line("mov.u32 %ltid, %tid.x;");

    p.line("ld.param.u64 %rd0, [p_tok_ids_ptr]; mul.wide.u32 %rd1, %m, 4; add.u64 %rd0, %rd0, %rd1;");
    p.line("ld.global.nc.u32 %tok, [%rd0];");
    p.line("setp.lt.u32 %p2, %tok, %vrows;");
    p.line("setp.gt.u32 %p3, %vrows, 0; sub.u32 %r0, %vrows, 1; min.u32 %tok, %tok, %r0; selp.u32 %tok, %tok, 0, %p3;");

    p.line("ld.param.u64 %rd_src, [p_vocab_ptr]; ld.param.u64 %rd_dst, [p_out_ptr];");
    p.line("mul.wide.u32 %rd0, %tok, %D; shl.b64 %rd0, %rd0, 1; add.u64 %rd_src, %rd_src, %rd0;");
    p.line("and.b32 %r0, %flags, 1; setp.ne.u32 %p1, %r0, 0;"); // out_f32 = %p1
    p.line("mul.wide.u32 %rd0, %m, %D; selp.u32 %r0, 2, 1, %p1; shl.b64 %rd0, %rd0, %r0; add.u64 %rd_dst, %rd_dst, %rd0;");

    p.line("and.b32 %r0, %D, 7; setp.eq.u32 %p0, %r0, 0; and.b32 %d_vec, %D, -8; selp.u32 %d_vec, %d_vec, 0, %p0;");
    p.line("shl.b32 %col, %ltid, 3;");
    p.lbl(&vec_loop);
    p.line(&format!("setp.ge.u32 %p0, %col, %d_vec; @%p0 bra {};", vec_done));
    p.line("cvt.u64.u32 %rd0, %col; shl.b64 %rd1, %rd0, 1; add.u64 %rd2, %rd_src, %rd1;");
    p.line("mov.u32 %r0, 0; mov.u32 %r1, 0; mov.u32 %r2, 0; mov.u32 %r3, 0;");
    p.line("@%p2 ld.global.nc.v4.u32 {%r0, %r1, %r2, %r3}, [%rd2];");
    let st_f32 = p.next_lbl("vg_vf32");
    let st_dn = p.next_lbl("vg_vdn");
    p.line(&format!("@%p1 bra {};", st_f32));
    p.line("add.u64 %rd3, %rd_dst, %rd1; st.global.v4.u32 [%rd3], {%r0, %r1, %r2, %r3};");
    p.line(&format!("bra {};", st_dn));
    p.lbl(&st_f32);
    p.line("shl.b64 %rd3, %rd0, 2; add.u64 %rd3, %rd_dst, %rd3;");
    p.line("shl.b32 %r4, %r0, 16; and.b32 %r5, %r0, -65536;");
    p.line("shl.b32 %r6, %r1, 16; and.b32 %r7, %r1, -65536;");
    p.line("st.global.v4.u32 [%rd3], {%r4, %r5, %r6, %r7};");
    p.line("shl.b32 %r8, %r2, 16; and.b32 %r9, %r2, -65536;");
    p.line("shl.b32 %r10, %r3, 16; and.b32 %r11, %r3, -65536;");
    p.line("st.global.v4.u32 [%rd3+16], {%r8, %r9, %r10, %r11};");
    p.lbl(&st_dn);
    p.line("add.u32 %col, %col, 2048;");
    p.line(&format!("bra {};", vec_loop));

    p.lbl(&vec_done);
    p.line("add.u32 %col, %d_vec, %ltid;");
    p.lbl(&tail_loop);
    p.line(&format!("setp.ge.u32 %p0, %col, %D; @%p0 bra {};", exit_lbl));
    p.line("cvt.u64.u32 %rd0, %col; shl.b64 %rd1, %rd0, 1; add.u64 %rd2, %rd_src, %rd1;");
    p.line("mov.u32 %r0, 0; @%p2 ld.global.nc.u16 %r0, [%rd2];");
    let tst_f32 = p.next_lbl("vg_tf32");
    let tst_dn = p.next_lbl("vg_tdn");
    p.line(&format!("@%p1 bra {};", tst_f32));
    p.line("add.u64 %rd3, %rd_dst, %rd1; st.global.u16 [%rd3], %r0;");
    p.line(&format!("bra {};", tst_dn));
    p.lbl(&tst_f32);
    p.line("shl.b32 %r0, %r0, 16; shl.b64 %rd3, %rd0, 2; add.u64 %rd3, %rd_dst, %rd3; st.global.u32 [%rd3], %r0;");
    p.lbl(&tst_dn);
    p.line("add.u32 %col, %col, 256;");
    p.line(&format!("bra {};", tail_loop));

    p.lbl(&exit_lbl);
    p.line("ret;");
    p.raw("}\n");
}

/// Emits `prefix_kv_splice_f16`: device-to-device async splice of pre-transposed FP16 Head-Major
/// prefix K and V `[n_kv_heads][prefix_len][head_dim]` into `k_hm_bda` and `v_hm_bda`
/// `[n_kv_heads][kv_stride][head_dim]` at positions `0..prefix_len` per KV head.
/// Runs cleanly inside `CUgraphExec` with zero host synchronizations.
pub(super) fn emit_prefix_kv_splice_f16(p: &mut PtxBuf) {
    p.raw(".visible .entry prefix_kv_splice_f16(");
    p.raw("    .param .u64 p_src_k_ptr,");
    p.raw("    .param .u64 p_src_v_ptr,");
    p.raw("    .param .u64 p_dst_k_ptr,");
    p.raw("    .param .u64 p_dst_v_ptr,");
    p.raw("    .param .u32 p_n_kv_heads,");
    p.raw("    .param .u32 p_prefix_len,");
    p.raw("    .param .u32 p_kv_stride,");
    p.raw("    .param .u32 p_head_dim");
    p.raw(")");
    p.raw("{");
    p.line(".reg .pred %p<5>;");
    p.line(".reg .u32 %tx, %bx, %by, %Hkv, %plen, %kvs, %hd, %hd_u32, %row_u32, %kv_h, %idx, %r<8>;");
    p.line(".reg .u64 %rd_src, %rd_dst, %rd<4>;");

    let exit_lbl = p.next_lbl("pfx_exit");
    let tail_lbl = p.next_lbl("pfx_tail");

    p.line("mov.u32 %tx, %tid.x; mov.u32 %bx, %ctaid.x; mov.u32 %by, %ctaid.y;");
    p.line("ld.param.u32 %Hkv, [p_n_kv_heads]; ld.param.u32 %plen, [p_prefix_len];");
    p.line("ld.param.u32 %kvs, [p_kv_stride]; ld.param.u32 %hd, [p_head_dim];");

    p.line("shl.b32 %r0, %Hkv, 1;");
    p.line(&format!("setp.ge.u32 %p0, %by, %r0; @%p0 bra {};", exit_lbl));
    p.line("setp.ge.u32 %p1, %by, %Hkv;"); // %p1 = is_v
    p.line("sub.u32 %r1, %by, %Hkv; selp.u32 %kv_h, %r1, %by, %p1;");
    p.line("ld.param.u64 %rd0, [p_src_k_ptr]; ld.param.u64 %rd1, [p_src_v_ptr]; selp.u64 %rd_src, %rd1, %rd0, %p1;");
    p.line("ld.param.u64 %rd0, [p_dst_k_ptr]; ld.param.u64 %rd1, [p_dst_v_ptr]; selp.u64 %rd_dst, %rd1, %rd0, %p1;");

    p.line("shr.u32 %hd_u32, %hd, 1;");
    p.line("mul.lo.u32 %row_u32, %plen, %hd_u32;");
    p.line("mul.lo.u32 %r0, %kv_h, %row_u32;");
    p.line("mul.wide.u32 %rd0, %r0, 4; add.u64 %rd_src, %rd_src, %rd0;");
    p.line("mul.lo.u32 %r1, %kvs, %hd_u32; mul.lo.u32 %r1, %kv_h, %r1;");
    p.line("mul.wide.u32 %rd1, %r1, 4; add.u64 %rd_dst, %rd_dst, %rd1;");

    p.line(&format!("mad.lo.u32 %r0, %bx, {}, %tx; shl.b32 %idx, %r0, 2;", CUDA_PREFIX_SPLICE_THREADS));
    p.line(&format!("setp.ge.u32 %p0, %idx, %row_u32; @%p0 bra {};", exit_lbl));

    p.line("cvt.u64.u32 %rd0, %idx; shl.b64 %rd0, %rd0, 2;");
    p.line("add.u64 %rd_src, %rd_src, %rd0; add.u64 %rd_dst, %rd_dst, %rd0;");
    p.line("or.b64 %rd2, %rd_src, %rd_dst; and.b64 %rd2, %rd2, 15; setp.eq.u64 %p2, %rd2, 0;");
    p.line("add.u32 %r2, %idx, 4; setp.le.u32 %p3, %r2, %row_u32; and.pred %p2, %p2, %p3;");
    p.line(&format!("@!%p2 bra {};", tail_lbl));
    p.line("ld.global.nc.v4.u32 {%r4, %r5, %r6, %r7}, [%rd_src];");
    p.line("st.global.v4.u32 [%rd_dst], {%r4, %r5, %r6, %r7};");
    p.line(&format!("bra {};", exit_lbl));

    p.lbl(&tail_lbl);
    p.line("ld.global.nc.u32 %r4, [%rd_src]; st.global.u32 [%rd_dst], %r4;");
    for j in 1..4u32 {
        p.line(&format!(
            "add.u32 %r2, %idx, {}; setp.ge.u32 %p0, %r2, %row_u32; @%p0 bra {};",
            j, exit_lbl
        ));
        p.line(&format!(
            "ld.global.nc.u32 %r4, [%rd_src+{}]; st.global.u32 [%rd_dst+{}], %r4;",
            j * 4,
            j * 4
        ));
    }

    p.lbl(&exit_lbl);
    p.line("ret;");
    p.raw("}\n");
}


/// Emits helper instructions evaluating non-gated GeLU (`erf` A&S 7.1.26 when `!is_tanh`, or `tanh` GeLU
/// when `is_tanh`) in-place on `%f_val`. Clobbers `%f_t0..%f_t3`, `%p_t0`.
pub(super) fn emit_eval_gelu_f32(
    p: &mut PtxBuf,
    val: &str,
    p_tanh: &str,
    p_tmp: &str,
    ft0: &str,
    ft1: &str,
    ft2: &str,
    ft3: &str,
) {
    let l_tanh = p.next_lbl("gelu_th");
    let l_done = p.next_lbl("gelu_dn");
    p.line(&format!("@%{} bra {};", p_tanh.trim_start_matches('%'), l_tanh));

    // Exact erf-GeLU via Abramowitz & Stegun 7.1.26 (`|err| < 1.5e-7`):
    // z = |x| * FRAC_1_SQRT_2; t = 1 / (1 + P*z)
    p.line(&format!("abs.f32 {0}, {1};", ft0, val));
    p.line(&format!("mul.f32 {0}, {0}, 0f3F3504F3;", ft0)); // 0.7071067811865475
    p.line(&format!("fma.rn.f32 {0}, {1}, 0f3EA7BA05, 0f3F800000;", ft1, ft0)); // 1 + 0.3275911*z
    p.line(&format!("div.rn.f32 {0}, 0f3F800000, {0};", ft1)); // t
    // Horner polynomial: (((((a5*t + a4)*t + a3)*t + a2)*t + a1)*t)
    p.line(&format!("fma.rn.f32 {0}, {1}, 0f3F87DC22, 0fBFBA00E3;", ft2, ft1)); // a5*t + a4
    p.line(&format!("fma.rn.f32 {0}, {0}, {1}, 0f3FB5F0E3;", ft2, ft1)); // *t + a3
    p.line(&format!("fma.rn.f32 {0}, {0}, {1}, 0fBE91A98E;", ft2, ft1)); // *t + a2
    p.line(&format!("fma.rn.f32 {0}, {0}, {1}, 0f3E827906;", ft2, ft1)); // *t + a1
    p.line(&format!("mul.f32 {0}, {0}, {1};", ft2, ft1)); // poly * t
    // exp(-z^2) clamped to z^2 <= 20
    p.line(&format!("mul.f32 {0}, {1}, {1};", ft3, ft0));
    p.line(&format!("min.f32 {0}, {0}, 0f41A00000;", ft3)); // 20.0
    p.line(&format!("mul.f32 {0}, {0}, 0fBFB8AA3B;", ft3)); // -LOG2E * z^2
    p.line(&format!("ex2.approx.f32 {0}, {0};", ft3));
    // erf_abs = 1 - poly * exp(-z^2)
    p.line(&format!("neg.f32 {0}, {0};", ft2));
    p.line(&format!("fma.rn.f32 {0}, {0}, {1}, 0f3F800000;", ft2, ft3));
    p.line(&format!("setp.lt.f32 {0}, {1}, 0f00000000;", p_tmp, val));
    p.line(&format!("neg.f32 {0}, {1};", ft3, ft2));
    p.line(&format!("selp.f32 {0}, {1}, {2}, {3};", ft2, ft3, ft2, p_tmp));
    p.line(&format!("add.f32 {0}, {0}, 0f3F800000;", ft2));
    p.line(&format!("mul.f32 {0}, {0}, 0f3F000000;", val));
    p.line(&format!("mul.f32 {0}, {0}, {1};", val, ft2));
    p.line(&format!("bra {};", l_done));

    // Tanh-GeLU: 0.5 * x * (1 + tanh(clamp(0.79788456 * (x + 0.044715 * x^3), -12, 12)))
    p.lbl(&l_tanh);
    p.line(&format!("mul.f32 {0}, {1}, {1};", ft0, val));
    p.line(&format!("mul.f32 {0}, {0}, {1};", ft0, val));
    p.line(&format!("fma.rn.f32 {0}, {0}, 0f3D372713, {1};", ft0, val));
    p.line(&format!("mul.f32 {0}, {0}, 0f3F4C422A;", ft0));
    p.line(&format!("min.f32 {0}, {0}, 0f41400000;", ft0));
    p.line(&format!("max.f32 {0}, {0}, 0fC1400000;", ft0));
    p.line(&format!("mul.f32 {0}, {0}, 0fC038AA3B;", ft0));
    p.line(&format!("ex2.approx.f32 {0}, {0};", ft0));
    p.line(&format!("add.f32 {0}, {0}, 0f3F800000;", ft0));
    p.line(&format!("div.rn.f32 {0}, 0f40000000, {0};", ft0)); // 2 / (1 + e^-2v) = 1 + tanh(v)
    p.line(&format!("mul.f32 {0}, {0}, 0f3F000000;", val));
    p.line(&format!("mul.f32 {0}, {0}, {1};", val, ft0));

    p.lbl(&l_done);
}

/// Emits `add_pos_token_type_embd`: adds learned `position_embd` and segment `token_types`
/// embeddings directly into `[M, D]` F32 hidden buffer `x_ptr` on GPU.
pub(super) fn emit_add_pos_token_type_embd(p: &mut PtxBuf) {
    p.raw(".visible .entry add_pos_token_type_embd(");
    p.raw("    .param .u64 p_x_ptr,");
    p.raw("    .param .u64 p_pos_embd_ptr,");
    p.raw("    .param .u64 p_tt_embd_ptr,");
    p.raw("    .param .u64 p_tt_ids_ptr,");
    p.raw("    .param .u32 p_M,");
    p.raw("    .param .u32 p_D,");
    p.raw("    .param .u32 p_pos_off,");
    p.raw("    .param .u32 p_pos_len,");
    p.raw("    .param .u32 p_tt_len");
    p.raw(")");
    p.raw("{");
    p.line(".reg .pred %p<6>;");
    p.line(".reg .u32 %row, %col, %M, %D, %pos_off, %pos_len, %tt_len, %pos, %seg, %r<4>;");
    p.line(".reg .f32 %f<4>;");
    p.line(".reg .u64 %rd_x, %rd_pos, %rd_tt, %rd_ids, %rd<4>;");

    let exit_lbl = p.next_lbl("ap_exit");
    p.line("mov.u32 %row, %ctaid.y;");
    p.line("mov.u32 %r0, %ctaid.x;");
    p.line("mov.u32 %r1, %tid.x;");
    p.line("mad.lo.u32 %col, %r0, 256, %r1;");
    p.line("ld.param.u32 %M, [p_M];");
    p.line("ld.param.u32 %D, [p_D];");
    p.line("setp.ge.u32 %p0, %row, %M;");
    p.line("setp.ge.u32 %p1, %col, %D;");
    p.line("or.pred %p0, %p0, %p1;");
    p.line(&format!("@%p0 bra {};", exit_lbl));

    p.line("ld.param.u64 %rd_x, [p_x_ptr];");
    p.line("ld.param.u64 %rd_pos, [p_pos_embd_ptr];");
    p.line("ld.param.u64 %rd_tt, [p_tt_embd_ptr];");
    p.line("ld.param.u64 %rd_ids, [p_tt_ids_ptr];");
    p.line("ld.param.u32 %pos_off, [p_pos_off];");
    p.line("ld.param.u32 %pos_len, [p_pos_len];");
    p.line("ld.param.u32 %tt_len, [p_tt_len];");

    p.line("mad.wide.u32 %rd0, %row, %D, 0;");
    p.line("cvt.u64.u32 %rd1, %col;");
    p.line("add.u64 %rd0, %rd0, %rd1;");
    p.line("shl.b64 %rd0, %rd0, 2;");
    p.line("add.u64 %rd_x, %rd_x, %rd0;");
    p.line("ld.global.f32 %f0, [%rd_x];");

    p.line("setp.ne.u64 %p0, %rd_pos, 0;");
    p.line("setp.gt.u32 %p1, %pos_len, 0;");
    p.line("and.pred %p0, %p0, %p1;");
    let no_pos = p.next_lbl("ap_nopos");
    p.line(&format!("@!%p0 bra {};", no_pos));
    p.line("add.u32 %pos, %pos_off, %row;");
    p.line("setp.ge.u32 %p2, %pos, %pos_len;");
    p.line(&format!("@%p2 bra {};", no_pos));
    p.line("mad.wide.u32 %rd2, %pos, %D, 0;");
    p.line("add.u64 %rd2, %rd2, %rd1;");
    p.line("shl.b64 %rd2, %rd2, 2;");
    p.line("add.u64 %rd2, %rd_pos, %rd2;");
    p.line("ld.global.nc.f32 %f1, [%rd2];");
    p.line("add.f32 %f0, %f0, %f1;");
    p.lbl(&no_pos);

    p.line("setp.ne.u64 %p0, %rd_tt, 0;");
    p.line("setp.gt.u32 %p1, %tt_len, 0;");
    p.line("and.pred %p0, %p0, %p1;");
    let no_tt = p.next_lbl("ap_nott");
    p.line(&format!("@!%p0 bra {};", no_tt));
    p.line("mov.u32 %seg, 0;");
    p.line("setp.ne.u64 %p2, %rd_ids, 0;");
    let no_id = p.next_lbl("ap_noid");
    p.line(&format!("@!%p2 bra {};", no_id));
    p.line("mul.wide.u32 %rd2, %row, 4;");
    p.line("add.u64 %rd2, %rd_ids, %rd2;");
    p.line("ld.global.nc.u32 %seg, [%rd2];");
    p.lbl(&no_id);
    p.line("setp.ge.u32 %p2, %seg, %tt_len;");
    p.line(&format!("@%p2 bra {};", no_tt));
    p.line("mad.wide.u32 %rd2, %seg, %D, 0;");
    p.line("add.u64 %rd2, %rd2, %rd1;");
    p.line("shl.b64 %rd2, %rd2, 2;");
    p.line("add.u64 %rd2, %rd_tt, %rd2;");
    p.line("ld.global.nc.f32 %f1, [%rd2];");
    p.line("add.f32 %f0, %f0, %f1;");
    p.lbl(&no_tt);

    p.line("st.global.f32 [%rd_x], %f0;");
    p.lbl(&exit_lbl);
    p.line("ret;");
    p.raw("}\n");
}

/// Emits `layernorm_quant_i8`: mean-subtracted LayerNorm (`gamma`, optional `beta`, `eps`)
/// supporting optional in-place residual add (`flags & 1`), F32 output (`flags & 4`),
/// optional FWHT-128 before quantization (`flags & 4096`), and symmetric i8 (`g128` / `g32` / `per_row`) into `out_f16_ptr`.
pub(super) fn emit_layernorm_quant_i8(p: &mut PtxBuf, profile_clocks: bool) {
    p.raw(".visible .entry layernorm_quant_i8(");
    p.raw("    .param .u64 p_x_ptr,");
    p.raw("    .param .u64 p_res_ptr,");
    p.raw("    .param .u64 p_gamma_ptr,");
    p.raw("    .param .u64 p_beta_ptr,");
    p.raw("    .param .u64 p_out_f32_ptr,");
    p.raw("    .param .u64 p_out_f16_ptr,");
    p.raw("    .param .u32 p_M,");
    p.raw("    .param .u32 p_K,");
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
    p.line(".reg .pred %p<12>;");
    p.line(".reg .pred %p_res, %p_f32, %p_i8sym, %p_i8_row, %p_i8_g128, %p_i8_g32, %p_fwht, %p_gam, %p_beta, %p_k4;");
    p.line(".reg .u32 %row, %ltid, %warp_id, %lane, %M, %K, %K4, %flags, %n_grps, %r<20>;");
    p.line(".reg .s32 %s<6>;");
    p.line(".reg .f32 %eps, %sum_x, %sum_sq, %mean, %inv_std, %amax_row, %f<20>;");
    p.line(".reg .u64 %rd_x, %rd_res, %rd_gam, %rd_beta, %rd_of32, %rd_of16, %rd_sc, %rd<10>;");
    if profile_clocks {
        emit_clk_decls(p);
    }

    p.line("mov.u32 %row, %ctaid.x;");
    p.line("ld.param.u32 %M, [p_M];");
    p.line("setp.ge.u32 %p0, %row, %M;");
    let exit_lbl = p.next_lbl("ln_exit");
    if profile_clocks {
        p.line("setp.ne.u32 %p_clk, %row, %row;");
    }
    p.line(&format!("@%p0 bra {};", exit_lbl));

    p.line("mov.u32 %ltid, %tid.x; shr.u32 %warp_id, %ltid, 5; and.b32 %lane, %ltid, 31;");
    p.line("ld.param.u64 %rd_x, [p_x_ptr];");
    p.line("ld.param.u64 %rd_res, [p_res_ptr];");
    p.line("ld.param.u64 %rd_gam, [p_gamma_ptr];");
    p.line("ld.param.u64 %rd_beta, [p_beta_ptr];");
    p.line("ld.param.u64 %rd_of32, [p_out_f32_ptr];");
    p.line("ld.param.u64 %rd_of16, [p_out_f16_ptr];");
    p.line("ld.param.u32 %K, [p_K];");
    p.line("ld.param.f32 %eps, [p_eps];");
    p.line("ld.param.u32 %flags, [p_flags];");
    if profile_clocks {
        emit_clk_init(p);
    }

    p.line("and.b32 %r0, %flags, 1; setp.ne.u32 %p_res, %r0, 0;");
    p.line("setp.ne.u64 %p0, %rd_res, 0; and.pred %p_res, %p_res, %p0;");
    p.line("and.b32 %r0, %flags, 4; setp.ne.u32 %p_f32, %r0, 0;");
    p.line("setp.ne.u64 %p0, %rd_of32, 0; and.pred %p_f32, %p_f32, %p0;");
    p.line("and.b32 %r0, %flags, 256; setp.ne.u32 %p_i8sym, %r0, 0;");
    p.line("setp.ne.u64 %p0, %rd_of16, 0; and.pred %p_i8sym, %p_i8sym, %p0;");
    p.line("and.b32 %r0, %flags, 512; setp.ne.u32 %p_i8_row, %r0, 0;");
    p.line("and.b32 %r0, %flags, 2048; setp.ne.u32 %p1, %r0, 0;"); // req_g32
    p.line("and.b32 %r0, %flags, 4096; setp.ne.u32 %p_fwht, %r0, 0;");
    p.line("and.b32 %r0, %K, 3; setp.eq.u32 %p_k4, %r0, 0;");
    p.line("and.b32 %r0, %K, 127; setp.eq.u32 %p2, %r0, 0;");
    p.line("and.pred %p_fwht, %p_fwht, %p2;");
    p.line("not.pred %p5, %p_i8_row; not.pred %p6, %p1;");
    p.line("and.pred %p_i8_g128, %p_i8sym, %p5; and.pred %p_i8_g128, %p_i8_g128, %p6; and.pred %p_i8_g128, %p_i8_g128, %p2;");
    p.line("not.pred %p7, %p_i8_g128;");
    p.line("and.pred %p_i8_g32, %p_i8sym, %p5; and.pred %p_i8_g32, %p_i8_g32, %p7;");
    p.line("not.pred %p8, %p_i8_g32;");
    p.line("and.pred %p_i8_row, %p_i8sym, %p8; and.pred %p_i8_row, %p_i8_row, %p7;");
    p.line("setp.ne.u64 %p_gam, %rd_gam, 0; and.b32 %r0, %flags, 8192; setp.eq.u32 %p0, %r0, 0; and.pred %p_gam, %p_gam, %p0;");
    p.line("setp.ne.u64 %p_beta, %rd_beta, 0;");

    p.line("shr.u32 %K4, %K, 2;");
    p.line("mul.wide.u32 %rd0, %row, %K; shl.b64 %rd0, %rd0, 2;");
    p.line("add.u64 %rd_x, %rd_x, %rd0;");
    p.line("add.u64 %rd_res, %rd_res, %rd0;");
    p.line("add.u64 %rd_of32, %rd_of32, %rd0;");

    // Pass 1: optional residual add in-place on `rd_x` + sum_x (v4 when K%4==0, scalar when K%4!=0)
    p.line("mov.f32 %sum_x, 0f00000000; mov.u32 %r0, %ltid;");
    let p1_l = p.next_lbl("ln_p1_l");
    let p1_sc = p.next_lbl("ln_p1_sc");
    let p1_dn = p.next_lbl("ln_p1_dn");
    p.line(&format!("@!%p_k4 bra {};", p1_sc));
    p.lbl(&p1_l);
    p.line(&format!("setp.ge.u32 %p0, %r0, %K4; @%p0 bra {};", p1_dn));
    p.line("mul.wide.u32 %rd0, %r0, 16; add.u64 %rd3, %rd_x, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f0".to_string(), "%f3".to_string()]);
    }
    let p1_nr = p.next_lbl("ln_p1_nr");
    p.line(&format!("@!%p_res bra {};", p1_nr));
    p.line("add.u64 %rd4, %rd_res, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f4".to_string(), "%f7".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("add.f32 %f0, %f0, %f4; add.f32 %f1, %f1, %f5; add.f32 %f2, %f2, %f6; add.f32 %f3, %f3, %f7;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("st.global.v4.f32 [%rd3], {%f0, %f1, %f2, %f3};");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }
    p.lbl(&p1_nr);
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("add.f32 %f0, %f0, %f1; add.f32 %f2, %f2, %f3; add.f32 %f0, %f0, %f2;");
    p.line("add.f32 %sum_x, %sum_x, %f0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.line("add.u32 %r0, %r0, 256;");
    p.line(&format!("bra {};", p1_l));
    p.lbl(&p1_sc);
    p.line(&format!("setp.ge.u32 %p0, %r0, %K; @%p0 bra {};", p1_dn));
    p.line("mul.wide.u32 %rd0, %r0, 4; add.u64 %rd3, %rd_x, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("ld.global.f32 %f0, [%rd3];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f0".to_string()]);
    }
    let p1_snr = p.next_lbl("ln_p1_snr");
    p.line(&format!("@!%p_res bra {};", p1_snr));
    p.line("add.u64 %rd4, %rd_res, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("ld.global.nc.f32 %f4, [%rd4];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f4".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("add.f32 %f0, %f0, %f4;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("st.global.f32 [%rd3], %f0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }
    p.lbl(&p1_snr);
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("add.f32 %sum_x, %sum_x, %f0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.line("add.u32 %r0, %r0, 256;");
    p.line(&format!("bra {};", p1_sc));
    p.lbl(&p1_dn);

    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.emit_warp_reduce_f32("%sum_x", "%f10", "add.f32", 16);
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("setp.eq.u32 %p0, %lane, 0; mov.u64 %rd0, smem_warp; mul.wide.u32 %rd1, %warp_id, 4; add.u64 %rd0, %rd0, %rd1; @%p0 st.shared.f32 [%rd0], %sum_x;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_smem");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("bar.sync 0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }
    p.line("setp.eq.u32 %p0, %ltid, 0;");
    let sk_m = p.next_lbl("ln_sk_m");
    p.line(&format!("@!%p0 bra {};", sk_m));
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("mov.f32 %f0, 0f00000000; mov.u64 %rd0, smem_warp;");
    for w in 0..8 {
        p.line(&format!("ld.shared.f32 %f1, [%rd0+{}]; add.f32 %f0, %f0, %f1;", w * 4));
    }
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_smem");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("cvt.rn.f32.u32 %f1, %K; div.rn.f32 %f0, %f0, %f1;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("mov.u64 %rd0, smem_scalar; st.shared.f32 [%rd0], %f0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_smem");
    }
    p.lbl(&sk_m);
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("bar.sync 0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("mov.u64 %rd0, smem_scalar; ld.shared.f32 %mean, [%rd0];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_smem", &["%mean".to_string()]);
    }

    // Pass 2: sum((x - mean)^2)
    p.line("mov.f32 %sum_sq, 0f00000000; mov.u32 %r0, %ltid;");
    let p2_l = p.next_lbl("ln_p2_l");
    let p2_sc = p.next_lbl("ln_p2_sc");
    let p2_dn = p.next_lbl("ln_p2_dn");
    p.line(&format!("@!%p_k4 bra {};", p2_sc));
    p.lbl(&p2_l);
    p.line(&format!("setp.ge.u32 %p0, %r0, %K4; @%p0 bra {};", p2_dn));
    p.line("mul.wide.u32 %rd0, %r0, 16; add.u64 %rd3, %rd_x, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f0".to_string(), "%f3".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    for i in 0..4 {
        p.line(&format!("sub.f32 %f{}, %f{}, %mean; fma.rn.f32 %sum_sq, %f{}, %f{}, %sum_sq;", i, i, i, i));
    }
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.line("add.u32 %r0, %r0, 256;");
    p.line(&format!("bra {};", p2_l));
    p.lbl(&p2_sc);
    p.line(&format!("setp.ge.u32 %p0, %r0, %K; @%p0 bra {};", p2_dn));
    p.line("mul.wide.u32 %rd0, %r0, 4; add.u64 %rd3, %rd_x, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("ld.global.f32 %f0, [%rd3];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f0".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("sub.f32 %f0, %f0, %mean; fma.rn.f32 %sum_sq, %f0, %f0, %sum_sq;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.line("add.u32 %r0, %r0, 256;");
    p.line(&format!("bra {};", p2_sc));
    p.lbl(&p2_dn);

    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.emit_warp_reduce_f32("%sum_sq", "%f10", "add.f32", 16);
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("setp.eq.u32 %p0, %lane, 0; mov.u64 %rd0, smem_warp; mul.wide.u32 %rd1, %warp_id, 4; add.u64 %rd0, %rd0, %rd1; @%p0 st.shared.f32 [%rd0], %sum_sq;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_smem");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("bar.sync 0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }
    p.line("setp.eq.u32 %p0, %ltid, 0;");
    let sk_v = p.next_lbl("ln_sk_v");
    p.line(&format!("@!%p0 bra {};", sk_v));
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("mov.f32 %f0, 0f00000000; mov.u64 %rd0, smem_warp;");
    for w in 0..8 {
        p.line(&format!("ld.shared.f32 %f1, [%rd0+{}]; add.f32 %f0, %f0, %f1;", w * 4));
    }
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_smem");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("cvt.rn.f32.u32 %f1, %K; div.rn.f32 %f0, %f0, %f1; add.f32 %f0, %f0, %eps; sqrt.rn.f32 %f0, %f0; div.rn.f32 %f0, 0f3F800000, %f0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("mov.u64 %rd0, smem_scalar; st.shared.f32 [%rd0+4], %f0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_smem");
    }
    p.lbl(&sk_v);
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("bar.sync 0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("mov.u64 %rd0, smem_scalar; ld.shared.f32 %inv_std, [%rd0+4];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_smem", &["%inv_std".to_string()]);
    }

    let emit_ln_v4 = |p: &mut PtxBuf, k4_reg: &str, write_f32: bool| {
        p.line(&format!("mul.wide.u32 %rd0, {}, 16;", k4_reg));
        p.line("add.u64 %rd3, %rd_x, %rd0;");
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.line("ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3];");
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f0".to_string(), "%f3".to_string()]);
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        for i in 0..4 {
            p.line(&format!("sub.f32 %f{0}, %f{0}, %mean; mul.f32 %f{0}, %f{0}, %inv_std;", i));
        }
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        }
        let l_ng = p.next_lbl("ln_ng");
        p.line(&format!("@!%p_gam bra {};", l_ng));
        p.line("add.u64 %rd4, %rd_gam, %rd0;");
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.line("ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];");
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f4".to_string(), "%f7".to_string()]);
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        for i in 0..4 {
            p.line(&format!("mul.f32 %f{0}, %f{0}, %f{1};", i, 4 + i));
        }
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        }
        p.lbl(&l_ng);
        let l_nb = p.next_lbl("ln_nb");
        p.line(&format!("@!%p_beta bra {};", l_nb));
        p.line("add.u64 %rd4, %rd_beta, %rd0;");
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.line("ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];");
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f4".to_string(), "%f7".to_string()]);
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        for i in 0..4 {
            p.line(&format!("add.f32 %f{0}, %f{0}, %f{1};", i, 4 + i));
        }
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        }
        p.lbl(&l_nb);
        // Store pre-FWHT normalized F32 cleanly before any FWHT rotation!
        if write_f32 {
            let l_nf = p.next_lbl("ln_nf32");
            p.line(&format!("@!%p_f32 bra {};", l_nf));
            p.line("add.u64 %rd4, %rd_of32, %rd0;");
            if profile_clocks {
                emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
            }
            p.line("st.global.v4.f32 [%rd4], {%f0, %f1, %f2, %f3};");
            if profile_clocks {
                emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
            }
            p.lbl(&l_nf);
        }
        let l_nfw = p.next_lbl("ln_nfw");
        p.line(&format!("@!%p_fwht bra {};", l_nfw));
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.emit_fwht_128_4f("%f0", "%f1", "%f2", "%f3", "%lane", "%f16", "%f17", "%f18", "%r18", "%p10");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        }
        p.lbl(&l_nfw);
    };

    // Fast F32-only path (`!p_i8sym`): store normalized floats without quant overhead
    let want_i8_lbl = p.next_lbl("ln_want_i8");
    p.line(&format!("@%p_i8sym bra {};", want_i8_lbl));
    p.line("mov.u32 %r0, %ltid;");
    let f32_l = p.next_lbl("ln_f32_l");
    let f32_sc = p.next_lbl("ln_f32_sc");
    p.line(&format!("@!%p_k4 bra {};", f32_sc));
    p.lbl(&f32_l);
    p.line(&format!("setp.ge.u32 %p0, %r0, %K4; @%p0 bra {};", exit_lbl));
    p.line("mul.wide.u32 %rd0, %r0, 16; add.u64 %rd3, %rd_x, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f0".to_string(), "%f3".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    for i in 0..4 {
        p.line(&format!("sub.f32 %f{0}, %f{0}, %mean; mul.f32 %f{0}, %f{0}, %inv_std;", i));
    }
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    let l_ng2 = p.next_lbl("ln_ng2");
    p.line(&format!("@!%p_gam bra {};", l_ng2));
    p.line("add.u64 %rd4, %rd_gam, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f4".to_string(), "%f7".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    for i in 0..4 {
        p.line(&format!("mul.f32 %f{0}, %f{0}, %f{1};", i, 4 + i));
    }
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.lbl(&l_ng2);
    let l_nb2 = p.next_lbl("ln_nb2");
    p.line(&format!("@!%p_beta bra {};", l_nb2));
    p.line("add.u64 %rd4, %rd_beta, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f4".to_string(), "%f7".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    for i in 0..4 {
        p.line(&format!("add.f32 %f{0}, %f{0}, %f{1};", i, 4 + i));
    }
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.lbl(&l_nb2);
    let l_nof32 = p.next_lbl("ln_nof32");
    p.line(&format!("@!%p_f32 bra {};", l_nof32));
    p.line("add.u64 %rd4, %rd_of32, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("st.global.v4.f32 [%rd4], {%f0, %f1, %f2, %f3};");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }
    p.lbl(&l_nof32);
    p.line("add.u32 %r0, %r0, 256;");
    p.line(&format!("bra {};", f32_l));

    p.lbl(&f32_sc);
    p.line(&format!("setp.ge.u32 %p0, %r0, %K; @%p0 bra {};", exit_lbl));
    p.line("mul.wide.u32 %rd0, %r0, 4; add.u64 %rd3, %rd_x, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("ld.global.f32 %f0, [%rd3];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f0".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("sub.f32 %f0, %f0, %mean; mul.f32 %f0, %f0, %inv_std;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    let l_sng2 = p.next_lbl("ln_sng2");
    p.line(&format!("@!%p_gam bra {};", l_sng2));
    p.line("add.u64 %rd4, %rd_gam, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("ld.global.nc.f32 %f4, [%rd4];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f4".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("mul.f32 %f0, %f0, %f4;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.lbl(&l_sng2);
    let l_snb2 = p.next_lbl("ln_snb2");
    p.line(&format!("@!%p_beta bra {};", l_snb2));
    p.line("add.u64 %rd4, %rd_beta, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("ld.global.nc.f32 %f4, [%rd4];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f4".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("add.f32 %f0, %f0, %f4;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.lbl(&l_snb2);
    p.line("add.u64 %rd4, %rd_of32, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("@%p_f32 st.global.f32 [%rd4], %f0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }
    p.line("add.u32 %r0, %r0, 256;");
    p.line(&format!("bra {};", f32_sc));

    // Symmetric i8 output (`out_f16_ptr` payload + trailing aligned scales)
    p.lbl(&want_i8_lbl);
    p.line("mul.wide.u32 %rd0, %M, %K; add.u64 %rd0, %rd0, 255; and.b64 %rd0, %rd0, -256;");
    p.line("add.u64 %rd_sc, %rd_of16, %rd0;");
    p.line("mul.wide.u32 %rd0, %row, %K; add.u64 %rd5, %rd_of16, %rd0;");

    // Branch G128 (`%p_i8_g128`)
    let ln_g32_lbl = p.next_lbl("ln_g32");
    p.line(&format!("@!%p_i8_g128 bra {};", ln_g32_lbl));
    p.line("shr.u32 %n_grps, %K, 7; mul.wide.u32 %rd0, %row, %n_grps; shl.b64 %rd0, %rd0, 2; add.u64 %rd_sc, %rd_sc, %rd0;");
    p.line("mov.u32 %r10, %warp_id;");
    let g128_l = p.next_lbl("ln_g128_l");
    p.lbl(&g128_l);
    p.line(&format!("setp.ge.u32 %p0, %r10, %n_grps; @%p0 bra {};", exit_lbl));
    p.line("shl.b32 %r11, %r10, 5; add.u32 %r11, %r11, %lane;");
    emit_ln_v4(p, "%r11", true);
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    for idx in 0..4 {
        p.line(&format!("abs.f32 %f{}, %f{};", 8 + idx, idx));
    }
    p.line("max.f32 %f8, %f8, %f9; max.f32 %f10, %f10, %f11; max.f32 %f8, %f8, %f10;");
    p.emit_warp_reduce_f32("%f8", "%f9", "max.f32", 16);
    p.line("div.rn.f32 %f9, %f8, 0f42FE0000; setp.gt.f32 %p0, %f8, 0f00000000; div.rn.f32 %f10, 0f42FE0000, %f8; selp.f32 %f10, %f10, 0f00000000, %p0;");
    for idx in 0..4 {
        p.line(&format!("mul.f32 %f11, %f{}, %f10;", idx));
        p.emit_round_i8(&format!("%s{}", idx), "%f11", "%f12", "%f13", "%p0");
    }
    p.line("and.b32 %r12, %s0, 255; bfi.b32 %r12, %s1, %r12, 8, 8; bfi.b32 %r12, %s2, %r12, 16, 8; bfi.b32 %r12, %s3, %r12, 24, 8;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("mul.wide.u32 %rd0, %r11, 4; add.u64 %rd0, %rd5, %rd0; st.global.u32 [%rd0], %r12;");
    p.line("setp.eq.u32 %p0, %lane, 0;");
    let g128_nsc = p.next_lbl("ln_g128_nsc");
    p.line(&format!("@!%p0 bra {};", g128_nsc));
    p.line("mul.wide.u32 %rd0, %r10, 4; add.u64 %rd0, %rd_sc, %rd0; st.global.f32 [%rd0], %f9;");
    p.lbl(&g128_nsc);
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }
    p.line("add.u32 %r10, %r10, 8;");
    p.line(&format!("bra {};", g128_l));

    // Branch G32 (`(K + 31) >> 5` groups) with optional FWHT-128 (`%p_fwht`)
    p.lbl(&ln_g32_lbl);
    let ln_per_row_lbl = p.next_lbl("ln_per_row");
    p.line(&format!("@!%p_i8_g32 bra {};", ln_per_row_lbl));
    p.line("add.u32 %n_grps, %K, 31; shr.u32 %n_grps, %n_grps, 5; mul.wide.u32 %rd0, %row, %n_grps; shl.b64 %rd0, %rd0, 2; add.u64 %rd_sc, %rd_sc, %rd0;");
    let g32_nofw = p.next_lbl("ln_g32_nofw");
    p.line(&format!("@!%p_fwht bra {};", g32_nofw));
    p.line("shr.u32 %r15, %K, 7; mov.u32 %r10, %warp_id;");
    let g32_fw_l = p.next_lbl("ln_g32_fwl");
    p.lbl(&g32_fw_l);
    p.line(&format!("setp.ge.u32 %p0, %r10, %r15; @%p0 bra {};", exit_lbl));
    p.line("shl.b32 %r11, %r10, 5; add.u32 %r11, %r11, %lane;");
    emit_ln_v4(p, "%r11", true);
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    for idx in 0..4 {
        p.line(&format!("abs.f32 %f{}, %f{};", 8 + idx, idx));
    }
    p.line("max.f32 %f8, %f8, %f9; max.f32 %f10, %f10, %f11; max.f32 %f8, %f8, %f10;");
    p.emit_warp_reduce_f32("%f8", "%f9", "max.f32", 4);
    p.line("div.rn.f32 %f9, %f8, 0f42FE0000; setp.gt.f32 %p0, %f8, 0f00000000; div.rn.f32 %f10, 0f42FE0000, %f8; selp.f32 %f10, %f10, 0f00000000, %p0;");
    for idx in 0..4 {
        p.line(&format!("mul.f32 %f11, %f{}, %f10;", idx));
        p.emit_round_i8(&format!("%s{}", idx), "%f11", "%f12", "%f13", "%p0");
    }
    p.line("and.b32 %r12, %s0, 255; bfi.b32 %r12, %s1, %r12, 8, 8; bfi.b32 %r12, %s2, %r12, 16, 8; bfi.b32 %r12, %s3, %r12, 24, 8;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("mul.wide.u32 %rd0, %r11, 4; add.u64 %rd0, %rd5, %rd0; st.global.u32 [%rd0], %r12;");
    p.line("and.b32 %r13, %lane, 7; setp.eq.u32 %p0, %r13, 0;");
    let g32_fwnsc = p.next_lbl("ln_g32_fwnsc");
    p.line(&format!("@!%p0 bra {};", g32_fwnsc));
    p.line("shl.b32 %r13, %r10, 2; shr.u32 %r14, %lane, 3; or.b32 %r13, %r13, %r14;");
    p.line("mul.wide.u32 %rd0, %r13, 4; add.u64 %rd0, %rd_sc, %rd0; st.global.f32 [%rd0], %f9;");
    p.lbl(&g32_fwnsc);
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }
    p.line("add.u32 %r10, %r10, 8;");
    p.line(&format!("bra {};", g32_fw_l));

    p.lbl(&g32_nofw);
    p.line("mov.u32 %r10, %warp_id;");
    let g32_l = p.next_lbl("ln_g32_l");
    p.lbl(&g32_l);
    p.line(&format!("setp.ge.u32 %p0, %r10, %n_grps; @%p0 bra {};", exit_lbl));
    p.line("shl.b32 %r11, %r10, 5; add.u32 %r11, %r11, %lane;");
    p.line("setp.lt.u32 %p1, %r11, %K; mov.f32 %f0, 0f00000000;");
    p.line("mul.wide.u32 %rd0, %r11, 4; add.u64 %rd3, %rd_x, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("@%p1 ld.global.f32 %f0, [%rd3];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f0".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("sub.f32 %f0, %f0, %mean; mul.f32 %f0, %f0, %inv_std;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    let g32_ng = p.next_lbl("ln_g32_ng");
    p.line(&format!("@!%p_gam bra {};", g32_ng));
    p.line("add.u64 %rd4, %rd_gam, %rd0;");
    if profile_clocks {
        p.line("mov.f32 %f4, 0f00000000;");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("@%p1 ld.global.nc.f32 %f4, [%rd4];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f4".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("mul.f32 %f0, %f0, %f4;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.lbl(&g32_ng);
    let g32_nb = p.next_lbl("ln_g32_nb");
    p.line(&format!("@!%p_beta bra {};", g32_nb));
    p.line("add.u64 %rd4, %rd_beta, %rd0;");
    if profile_clocks {
        p.line("mov.f32 %f4, 0f00000000;");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("@%p1 ld.global.nc.f32 %f4, [%rd4];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f4".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("add.f32 %f0, %f0, %f4;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.lbl(&g32_nb);
    p.line("selp.f32 %f0, %f0, 0f00000000, %p1;");
    let g32_nf = p.next_lbl("ln_g32_nf");
    p.line("and.pred %p2, %p_f32, %p1;");
    p.line(&format!("@!%p2 bra {};", g32_nf));
    p.line("add.u64 %rd4, %rd_of32, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("st.global.f32 [%rd4], %f0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }
    p.lbl(&g32_nf);
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("abs.f32 %f8, %f0;");
    p.emit_warp_reduce_f32("%f8", "%f9", "max.f32", 16);
    p.line("div.rn.f32 %f9, %f8, 0f42FE0000; setp.gt.f32 %p0, %f8, 0f00000000; div.rn.f32 %f10, 0f42FE0000, %f8; selp.f32 %f10, %f10, 0f00000000, %p0;");
    p.line("mul.f32 %f11, %f0, %f10;");
    p.emit_round_i8("%s0", "%f11", "%f12", "%f13", "%p0");
    p.line("shl.b32 %r14, %r10, 5; add.u32 %r14, %r14, 32; setp.le.u32 %p2, %r14, %K; and.pred %p2, %p_k4, %p2;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    let g32_u8 = p.next_lbl("ln_g32_u8");
    let g32_nst = p.next_lbl("ln_g32_nst");
    p.line(&format!("@!%p2 bra {};", g32_u8));
    p.emit_pack_4_i8_lanes("%s0", "%r12", "%r13");
    p.line("and.b32 %r14, %lane, 3; setp.eq.u32 %p0, %r14, 0;");
    p.line(&format!("@!%p0 bra {};", g32_nst));
    p.line("mul.wide.u32 %rd0, %r11, 1; add.u64 %rd0, %rd5, %rd0; st.global.u32 [%rd0], %r12;");
    p.line(&format!("bra {};", g32_nst));
    p.lbl(&g32_u8);
    p.line("mul.wide.u32 %rd0, %r11, 1; add.u64 %rd0, %rd5, %rd0; and.b32 %r12, %s0, 255; @%p1 st.global.u8 [%rd0], %r12;");
    p.lbl(&g32_nst);
    p.line("setp.eq.u32 %p0, %lane, 0;");
    let g32_nsc = p.next_lbl("ln_g32_nsc");
    p.line(&format!("@!%p0 bra {};", g32_nsc));
    p.line("mul.wide.u32 %rd0, %r10, 4; add.u64 %rd0, %rd_sc, %rd0; st.global.f32 [%rd0], %f9;");
    p.lbl(&g32_nsc);
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }
    p.line("add.u32 %r10, %r10, 8;");
    p.line(&format!("bra {};", g32_l));

    // Branch i8_per_row (`flags & 512`): single scale per row
    p.lbl(&ln_per_row_lbl);
    p.line("mov.f32 %amax_row, 0f00000000; mov.u32 %r10, %ltid;");
    let pr_aml = p.next_lbl("ln_pr_aml");
    let pr_amsc = p.next_lbl("ln_pr_amsc");
    let pr_amd = p.next_lbl("ln_pr_amd");
    p.line(&format!("@!%p_k4 bra {};", pr_amsc));
    p.lbl(&pr_aml);
    p.line(&format!("setp.ge.u32 %p0, %r10, %K4; @%p0 bra {};", pr_amd));
    emit_ln_v4(p, "%r10", false);
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    for idx in 0..4 {
        p.line(&format!("abs.f32 %f{}, %f{}; max.f32 %amax_row, %amax_row, %f{};", idx, idx, idx));
    }
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.line("add.u32 %r10, %r10, 256;");
    p.line(&format!("bra {};", pr_aml));
    p.lbl(&pr_amsc);
    p.line(&format!("setp.ge.u32 %p0, %r10, %K; @%p0 bra {};", pr_amd));
    p.line("mul.wide.u32 %rd0, %r10, 4; add.u64 %rd3, %rd_x, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("ld.global.f32 %f0, [%rd3];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f0".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("sub.f32 %f0, %f0, %mean; mul.f32 %f0, %f0, %inv_std;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    let pr_sng = p.next_lbl("ln_pr_sng");
    p.line(&format!("@!%p_gam bra {};", pr_sng));
    p.line("add.u64 %rd4, %rd_gam, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("ld.global.nc.f32 %f4, [%rd4];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f4".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("mul.f32 %f0, %f0, %f4;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.lbl(&pr_sng);
    let pr_snb = p.next_lbl("ln_pr_snb");
    p.line(&format!("@!%p_beta bra {};", pr_snb));
    p.line("add.u64 %rd4, %rd_beta, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("ld.global.nc.f32 %f4, [%rd4];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f4".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("add.f32 %f0, %f0, %f4;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.lbl(&pr_snb);
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("abs.f32 %f0, %f0; max.f32 %amax_row, %amax_row, %f0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.line("add.u32 %r10, %r10, 256;");
    p.line(&format!("bra {};", pr_amsc));
    p.lbl(&pr_amd);
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.emit_warp_reduce_f32("%amax_row", "%f10", "max.f32", 16);
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("setp.eq.u32 %p0, %lane, 0; mov.u64 %rd0, smem_warp; mul.wide.u32 %rd1, %warp_id, 4; add.u64 %rd0, %rd0, %rd1; @%p0 st.shared.f32 [%rd0], %amax_row;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_smem");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("bar.sync 0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }
    p.line("setp.eq.u32 %p0, %ltid, 0;");
    let pr_sk = p.next_lbl("ln_pr_sk");
    p.line(&format!("@!%p0 bra {};", pr_sk));
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("mov.f32 %f1, 0f00000000; mov.u64 %rd0, smem_warp;");
    for w in 0..8 {
        p.line(&format!("ld.shared.f32 %f2, [%rd0+{}]; max.f32 %f1, %f1, %f2;", w * 4));
    }
    p.line("st.shared.f32 [%rd0], %f1;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_smem");
    }
    p.lbl(&pr_sk);
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("bar.sync 0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("mov.u64 %rd0, smem_warp; ld.shared.f32 %amax_row, [%rd0];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_smem", &["%amax_row".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("div.rn.f32 %f14, %amax_row, 0f42FE0000;");
    p.line("setp.gt.f32 %p0, %amax_row, 0f00000000; div.rn.f32 %f15, 0f42FE0000, %amax_row; selp.f32 %f15, %f15, 0f00000000, %p0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.line("setp.eq.u32 %p0, %ltid, 0;");
    let pr_nos = p.next_lbl("ln_pr_nos");
    p.line(&format!("@!%p0 bra {};", pr_nos));
    p.line("mul.wide.u32 %rd0, %row, 4; add.u64 %rd0, %rd_sc, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("st.global.f32 [%rd0], %f14;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }
    p.lbl(&pr_nos);
    p.line("mov.u32 %r10, %ltid;");
    let pr_ql = p.next_lbl("ln_pr_ql");
    let pr_qsc = p.next_lbl("ln_pr_qsc");
    p.line(&format!("@!%p_k4 bra {};", pr_qsc));
    p.lbl(&pr_ql);
    p.line(&format!("setp.ge.u32 %p0, %r10, %K4; @%p0 bra {};", exit_lbl));
    emit_ln_v4(p, "%r10", true);
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    for idx in 0..4 {
        p.line(&format!("mul.f32 %f11, %f{}, %f15;", idx));
        p.emit_round_i8(&format!("%s{}", idx), "%f11", "%f12", "%f13", "%p0");
    }
    p.line("and.b32 %r12, %s0, 255; bfi.b32 %r12, %s1, %r12, 8, 8; bfi.b32 %r12, %s2, %r12, 16, 8; bfi.b32 %r12, %s3, %r12, 24, 8;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("mul.wide.u32 %rd0, %r10, 4; add.u64 %rd0, %rd5, %rd0; st.global.u32 [%rd0], %r12;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }
    p.line("add.u32 %r10, %r10, 256;");
    p.line(&format!("bra {};", pr_ql));

    p.lbl(&pr_qsc);
    p.line(&format!("setp.ge.u32 %p0, %r10, %K; @%p0 bra {};", exit_lbl));
    p.line("mul.wide.u32 %rd0, %r10, 4; add.u64 %rd3, %rd_x, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("ld.global.f32 %f0, [%rd3];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f0".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("sub.f32 %f0, %f0, %mean; mul.f32 %f0, %f0, %inv_std;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    let pr_qng = p.next_lbl("ln_pr_qng");
    p.line(&format!("@!%p_gam bra {};", pr_qng));
    p.line("add.u64 %rd4, %rd_gam, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("ld.global.nc.f32 %f4, [%rd4];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f4".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("mul.f32 %f0, %f0, %f4;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.lbl(&pr_qng);
    let pr_qnb = p.next_lbl("ln_pr_qnb");
    p.line(&format!("@!%p_beta bra {};", pr_qnb));
    p.line("add.u64 %rd4, %rd_beta, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("ld.global.nc.f32 %f4, [%rd4];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f4".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("add.f32 %f0, %f0, %f4;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
    }
    p.lbl(&pr_qnb);
    p.line("add.u64 %rd4, %rd_of32, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("@%p_f32 st.global.f32 [%rd4], %f0;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("mul.f32 %f11, %f0, %f15;");
    p.emit_round_i8("%s0", "%f11", "%f12", "%f13", "%p0");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("mul.wide.u32 %rd0, %r10, 1; add.u64 %rd0, %rd5, %rd0; and.b32 %r12, %s0, 255; st.global.u8 [%rd0], %r12;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }
    p.line("add.u32 %r10, %r10, 256;");
    p.line(&format!("bra {};", pr_qsc));

    p.lbl(&exit_lbl);
    if profile_clocks {
        emit_clk_flush(p, 12);
    }
    p.line("ret;");
    p.raw("}\n");
}

/// Emits `gelu_quant_i8`: reads `[M, K]` F32 (post `W_up + bias` or `SwiGLU` intermediate),
/// applies exact `erf`-GeLU (`!(flags & 1)`) or `tanh`-GeLU (`flags & 1`) or identity (`flags & 2`),
/// optional `fwht_128` (`flags & 4096`), and quantizes symmetric `i8` (`g128` or `g32`) directly into
/// `out_i8_ptr`. Supports grid-stride `grid_y <= M` token coarsening.
pub(super) fn emit_gelu_quant_i8(p: &mut PtxBuf, profile_clocks: bool) {
    p.raw(".visible .entry gelu_quant_i8(");
    p.raw("    .param .u64 p_in_f32_ptr,");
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
    p.line(".reg .pred %p<8>;");
    p.line(".reg .pred %p_tanh, %p_ident, %p_g128, %p_fwht;");
    p.line(".reg .u32 %row, %ltid, %warp_id, %lane, %M, %K, %flags, %n_grps, %r<20>;");
    p.line(".reg .s32 %s<6>;");
    p.line(".reg .f32 %f<20>;");
    p.line(".reg .u64 %rd_in, %rd_out, %rd_sc, %rd<8>;");
    if profile_clocks {
        emit_clk_decls(p);
    }

    p.line("mov.u32 %row, %ctaid.y;");
    p.line("ld.param.u32 %M, [p_M];");
    p.line("setp.ge.u32 %p0, %row, %M;");
    let exit_lbl = p.next_lbl("gq_exit");
    if profile_clocks {
        p.line("setp.ne.u32 %p_clk, %row, %row;");
    }
    p.line(&format!("@%p0 bra {};", exit_lbl));

    p.line("mov.u32 %ltid, %tid.x; shr.u32 %warp_id, %ltid, 5; and.b32 %lane, %ltid, 31;");
    p.line("mov.u32 %r16, %ctaid.x; mov.u32 %r17, %nctaid.x; shl.b32 %r17, %r17, 3;");
    p.line("mov.u32 %r19, %nctaid.y;");
    p.line("ld.param.u64 %rd4, [p_in_f32_ptr];");
    p.line("ld.param.u64 %rd5, [p_out_i8_ptr];");
    p.line("ld.param.u32 %K, [p_K];");
    p.line("ld.param.u32 %flags, [p_flags];");
    if profile_clocks {
        emit_clk_init(p);
    }

    p.line("and.b32 %r0, %flags, 1; setp.ne.u32 %p_tanh, %r0, 0;");
    p.line("and.b32 %r0, %flags, 2; setp.ne.u32 %p_ident, %r0, 0;");
    p.line("and.b32 %r0, %flags, 2048; setp.eq.u32 %p1, %r0, 0;"); // !req_g32
    p.line("and.b32 %r0, %K, 127; setp.eq.u32 %p2, %r0, 0;");
    p.line("and.pred %p_g128, %p1, %p2;");
    p.line("and.b32 %r0, %flags, 4096; setp.ne.u32 %p_fwht, %r0, 0; and.pred %p_fwht, %p_fwht, %p2;");

    p.line("mul.wide.u32 %rd0, %M, %K; add.u64 %rd0, %rd0, 255; and.b64 %rd0, %rd0, -256;");
    p.line("add.u64 %rd6, %rd5, %rd0;"); // rd_sc_base

    let row_loop_lbl = p.next_lbl("gq_row_loop");
    let row_next_lbl = p.next_lbl("gq_row_next");
    p.lbl(&row_loop_lbl);
    p.line("mul.wide.u32 %rd0, %row, %K;");
    p.line("add.u64 %rd_out, %rd5, %rd0;");
    p.line("shl.b64 %rd0, %rd0, 2;");
    p.line("add.u64 %rd_in, %rd4, %rd0;");

    let emit_gelu_v4 = |p: &mut PtxBuf, k4_reg: &str| {
        p.line(&format!("mul.wide.u32 %rd0, {}, 16; add.u64 %rd3, %rd_in, %rd0;", k4_reg));
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }
        p.line("ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3];");
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f0".to_string(), "%f3".to_string()]);
            emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
        }

        let l_ident = p.next_lbl("gq_ident");
        p.line(&format!("@%p_ident bra {};", l_ident));
        for idx in 0..4 {
            emit_eval_gelu_f32(
                p,
                &format!("%f{}", idx),
                "%p_tanh",
                "%p3",
                "%f4",
                "%f5",
                "%f6",
                "%f7",
            );
        }
        p.lbl(&l_ident);
        let l_nfw = p.next_lbl("gq_nfw");
        p.line(&format!("@!%p_fwht bra {};", l_nfw));
        p.emit_fwht_128_4f("%f0", "%f1", "%f2", "%f3", "%lane", "%f16", "%f17", "%f18", "%r18", "%p4");
        p.lbl(&l_nfw);
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        }
    };

    // Branch G128
    let gq_g32_lbl = p.next_lbl("gq_g32");
    p.line(&format!("@!%p_g128 bra {};", gq_g32_lbl));
    p.line("shr.u32 %n_grps, %K, 7; mul.wide.u32 %rd0, %row, %n_grps; shl.b64 %rd0, %rd0, 2; add.u64 %rd_sc, %rd6, %rd0;");
    p.line("mad.lo.u32 %r10, %r16, 8, %warp_id;");
    let g128_l = p.next_lbl("gq_g128_l");
    p.lbl(&g128_l);
    p.line(&format!("setp.ge.u32 %p0, %r10, %n_grps; @%p0 bra {};", row_next_lbl));
    p.line("shl.b32 %r11, %r10, 5; add.u32 %r11, %r11, %lane;");
    emit_gelu_v4(p, "%r11");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    for idx in 0..4 {
        p.line(&format!("abs.f32 %f{}, %f{};", 8 + idx, idx));
    }
    p.line("max.f32 %f8, %f8, %f9; max.f32 %f10, %f10, %f11; max.f32 %f8, %f8, %f10;");
    p.emit_warp_reduce_f32("%f8", "%f9", "max.f32", 16);
    p.line("div.rn.f32 %f9, %f8, 0f42FE0000; setp.gt.f32 %p0, %f8, 0f00000000; div.rn.f32 %f10, 0f42FE0000, %f8; selp.f32 %f10, %f10, 0f00000000, %p0;");
    for idx in 0..4 {
        p.line(&format!("mul.f32 %f11, %f{}, %f10;", idx));
        p.emit_round_i8(&format!("%s{}", idx), "%f11", "%f12", "%f13", "%p0");
    }
    p.line("and.b32 %r12, %s0, 255; bfi.b32 %r12, %s1, %r12, 8, 8; bfi.b32 %r12, %s2, %r12, 16, 8; bfi.b32 %r12, %s3, %r12, 24, 8;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("mul.wide.u32 %rd0, %r11, 4; add.u64 %rd0, %rd_out, %rd0; st.global.u32 [%rd0], %r12;");
    p.line("setp.eq.u32 %p0, %lane, 0;");
    let g128_nsc = p.next_lbl("gq_g128_nsc");
    p.line(&format!("@!%p0 bra {};", g128_nsc));
    p.line("mul.wide.u32 %rd0, %r10, 4; add.u64 %rd0, %rd_sc, %rd0; st.global.f32 [%rd0], %f9;");
    p.lbl(&g128_nsc);
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }
    p.line("add.u32 %r10, %r10, %r17;");
    p.line(&format!("bra {};", g128_l));

    // Branch G32 (with optional FWHT-128)
    p.lbl(&gq_g32_lbl);
    p.line("add.u32 %n_grps, %K, 31; shr.u32 %n_grps, %n_grps, 5; mul.wide.u32 %rd0, %row, %n_grps; shl.b64 %rd0, %rd0, 2; add.u64 %rd_sc, %rd6, %rd0;");
    let g32_nofw = p.next_lbl("gq_g32_nofw");
    p.line(&format!("@!%p_fwht bra {};", g32_nofw));
    p.line("shr.u32 %r15, %K, 7; mad.lo.u32 %r10, %r16, 8, %warp_id;");
    let g32_fwl = p.next_lbl("gq_g32_fwl");
    p.lbl(&g32_fwl);
    p.line(&format!("setp.ge.u32 %p0, %r10, %r15; @%p0 bra {};", row_next_lbl));
    p.line("shl.b32 %r11, %r10, 5; add.u32 %r11, %r11, %lane;");
    emit_gelu_v4(p, "%r11");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    for idx in 0..4 {
        p.line(&format!("abs.f32 %f{}, %f{};", 8 + idx, idx));
    }
    p.line("max.f32 %f8, %f8, %f9; max.f32 %f10, %f10, %f11; max.f32 %f8, %f8, %f10;");
    p.emit_warp_reduce_f32("%f8", "%f9", "max.f32", 4);
    p.line("div.rn.f32 %f9, %f8, 0f42FE0000; setp.gt.f32 %p0, %f8, 0f00000000; div.rn.f32 %f10, 0f42FE0000, %f8; selp.f32 %f10, %f10, 0f00000000, %p0;");
    for idx in 0..4 {
        p.line(&format!("mul.f32 %f11, %f{}, %f10;", idx));
        p.emit_round_i8(&format!("%s{}", idx), "%f11", "%f12", "%f13", "%p0");
    }
    p.line("and.b32 %r12, %s0, 255; bfi.b32 %r12, %s1, %r12, 8, 8; bfi.b32 %r12, %s2, %r12, 16, 8; bfi.b32 %r12, %s3, %r12, 24, 8;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("mul.wide.u32 %rd0, %r11, 4; add.u64 %rd0, %rd_out, %rd0; st.global.u32 [%rd0], %r12;");
    p.line("and.b32 %r13, %lane, 7; setp.eq.u32 %p0, %r13, 0;");
    let g32_fwnsc = p.next_lbl("gq_g32_fwnsc");
    p.line(&format!("@!%p0 bra {};", g32_fwnsc));
    p.line("shl.b32 %r13, %r10, 2; shr.u32 %r14, %lane, 3; or.b32 %r13, %r13, %r14;");
    p.line("mul.wide.u32 %rd0, %r13, 4; add.u64 %rd0, %rd_sc, %rd0; st.global.f32 [%rd0], %f9;");
    p.lbl(&g32_fwnsc);
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }
    p.line("add.u32 %r10, %r10, %r17;");
    p.line(&format!("bra {};", g32_fwl));

    p.lbl(&g32_nofw);
    p.line("mad.lo.u32 %r10, %r16, 8, %warp_id;");
    p.line("and.b32 %r15, %K, 3; setp.eq.u32 %p4, %r15, 0;");
    let g32_l = p.next_lbl("gq_g32_l");
    p.lbl(&g32_l);
    p.line(&format!("setp.ge.u32 %p0, %r10, %n_grps; @%p0 bra {};", row_next_lbl));
    p.line("shl.b32 %r11, %r10, 5; add.u32 %r11, %r11, %lane;");
    p.line("setp.lt.u32 %p5, %r11, %K; mov.f32 %f0, 0f00000000;");
    p.line("mul.wide.u32 %rd0, %r11, 4; add.u64 %rd3, %rd_in, %rd0;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    p.line("@%p5 ld.global.nc.f32 %f0, [%rd3];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%f0".to_string()]);
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    let g32_ident = p.next_lbl("gq_g32_ident");
    p.line(&format!("@%p_ident bra {};", g32_ident));
    emit_eval_gelu_f32(p, "%f0", "%p_tanh", "%p3", "%f4", "%f5", "%f6", "%f7");
    p.lbl(&g32_ident);
    p.line("selp.f32 %f0, %f0, 0f00000000, %p5;");
    p.line("abs.f32 %f8, %f0;");
    p.emit_warp_reduce_f32("%f8", "%f9", "max.f32", 16);
    p.line("div.rn.f32 %f9, %f8, 0f42FE0000; setp.gt.f32 %p0, %f8, 0f00000000; div.rn.f32 %f10, 0f42FE0000, %f8; selp.f32 %f10, %f10, 0f00000000, %p0;");
    p.line("mul.f32 %f11, %f0, %f10;");
    p.emit_round_i8("%s0", "%f11", "%f12", "%f13", "%p0");
    p.line("shl.b32 %r14, %r10, 5; add.u32 %r14, %r14, 32; setp.le.u32 %p6, %r14, %K; and.pred %p6, %p4, %p6;");
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_alu");
        emit_clk_pin_start_u32(p, "%clk_t0", "%flags");
    }
    let g32_u8 = p.next_lbl("gq_g32_u8");
    let g32_nst = p.next_lbl("gq_g32_nst");
    p.line(&format!("@!%p6 bra {};", g32_u8));
    p.emit_pack_4_i8_lanes("%s0", "%r12", "%r13");
    p.line("and.b32 %r14, %lane, 3; setp.eq.u32 %p0, %r14, 0;");
    p.line(&format!("@!%p0 bra {};", g32_nst));
    p.line("mul.wide.u32 %rd0, %r11, 1; add.u64 %rd0, %rd_out, %rd0; st.global.u32 [%rd0], %r12;");
    p.line(&format!("bra {};", g32_nst));
    p.lbl(&g32_u8);
    p.line("mul.wide.u32 %rd0, %r11, 1; add.u64 %rd0, %rd_out, %rd0; and.b32 %r12, %s0, 255; @%p5 st.global.u8 [%rd0], %r12;");
    p.lbl(&g32_nst);
    p.line("setp.eq.u32 %p0, %lane, 0;");
    let g32_nsc = p.next_lbl("gq_g32_nsc");
    p.line(&format!("@!%p0 bra {};", g32_nsc));
    p.line("mul.wide.u32 %rd0, %r10, 4; add.u64 %rd0, %rd_sc, %rd0; st.global.f32 [%rd0], %f9;");
    p.lbl(&g32_nsc);
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
    }
    p.line("add.u32 %r10, %r10, %r17;");
    p.line(&format!("bra {};", g32_l));

    p.lbl(&row_next_lbl);
    p.line("add.u32 %row, %row, %r19;");
    p.line("setp.lt.u32 %p0, %row, %M;");
    p.line(&format!("@%p0 bra {};", row_loop_lbl));

    p.lbl(&exit_lbl);
    if profile_clocks {
        emit_clk_flush(p, 13);
    }
    p.line("ret;");
    p.raw("}\n");
}

