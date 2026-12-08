// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! PTX emitters for scalar and Tensor Core FlashAttention GQA and split-KV kernels.

use super::buf::*;
use super::config::*;

/// Emits `flash_attn_gqa` (warp-cooperative GQA FlashAttention-2 with `write_i8_g128`, `write_f16`, `write_f32`,
/// Causal/Bidirectional/BranchedCausal masks, `doc_span_ptr`, `q_pos_ptr`, `kv_blocked_ptr`, `attn_weights_ptr`).
pub(super) fn emit_flash_attn_gqa(p: &mut PtxBuf) {
    emit_flash_attn_gqa_impl(p, false);
}

/// Emits `flash_attn_gqa_splitkv` (`M = 1` Split-KV FlashAttention-2 writing `(O_part, m, l)` slices per head).
pub(super) fn emit_flash_attn_gqa_splitkv(p: &mut PtxBuf) {
    emit_flash_attn_gqa_impl(p, true);
}

pub(super) fn emit_flash_attn_gqa_impl(p: &mut PtxBuf, is_splitkv: bool) {
    let kname = if is_splitkv {
        "flash_attn_gqa_splitkv"
    } else {
        "flash_attn_gqa"
    };
    p.raw(&format!(".visible .entry {}(", kname));
    p.raw("    .param .u64 p_q_ptr,");
    p.raw("    .param .u64 p_k_hm_ptr,");
    p.raw("    .param .u64 p_v_hm_ptr,");
    p.raw("    .param .u64 p_out_ptr,");
    p.raw("    .param .u64 p_q_pos_ptr,");
    p.raw("    .param .u64 p_kv_blocked_ptr,");
    p.raw("    .param .u64 p_doc_span_ptr,");
    if !is_splitkv {
        p.raw("    .param .u64 p_attn_weights_ptr,");
    }
    p.raw("    .param .u32 p_M,");
    p.raw("    .param .u32 p_kv_len,");
    p.raw("    .param .u32 p_kv_stride,");
    p.raw("    .param .u32 p_Hq,");
    p.raw("    .param .u32 p_Hkv,");
    p.raw("    .param .u32 p_head_dim,");
    p.raw("    .param .u32 p_pos_offset,");
    p.raw("    .param .u32 p_mask_type,");
    p.raw("    .param .f32 p_scale,");
    if is_splitkv {
        p.raw("    .param .u32 p_flags,");
        p.raw("    .param .u32 p_split_kv,");
        p.raw("    .param .u64 p_part_ptr");
    } else {
        p.raw("    .param .u32 p_flags");
    }
    p.raw(")");
    p.raw("{");
    p.line(".shared .align 16 .f32 tile_kv[2048];");
    p.line(".shared .align 4 .f32 smem_scores[64];"); // [4 warps][16 bc]
    p.line(".shared .align 4 .u32 smem_bounds[2];");
    p.line(".reg .pred %p<20>;");
    p.line(".reg .pred %p_act, %p_kv_f16, %p_qf16, %p_blocked, %p_wi8_g128, %p_wf16, %p_wf32, %p_vec4;");
    p.line(".reg .u32 %ltid, %warp_id, %lane, %bx, %by, %M, %kv_len, %kvs, %Hq, %Hkv, %hd, %pos_off, %mask_t, %flags;");
    p.line(".reg .u32 %h, %kv_h, %tok, %gqa_ratio, %BC, %d_iters, %my_ts, %my_te, %my_qpos;");
    p.line(".reg .u32 %wg_ts, %wg_te, %t0, %bc_act, %j, %jv, %i, %r<32>;");
    if is_splitkv {
        p.line(".reg .u32 %sk, %sk_idx;");
    }
    p.line(".reg .s32 %s<8>;");
    p.line(".reg .b16 %h<8>;");
    p.line(".reg .f32 %scale, %mi, %li, %tile_max, %m_new, %rescale, %qr<8>, %or<8>, %f<20>;");
    if is_splitkv {
        p.line(".reg .u64 %rd_q, %rd_k, %rd_v, %rd_out, %rd_qpos, %rd_blk, %rd_doc;");
    } else {
        p.line(".reg .u64 %rd_q, %rd_k, %rd_v, %rd_out, %rd_qpos, %rd_blk, %rd_doc, %rd_aw;");
    }
    p.line(".reg .u64 %rd_kv_head, %rd_tile_kv, %rd_sm_sc, %rd<16>;");

    let exit_lbl = p.next_lbl("fa_exit");
    p.line("mov.u32 %ltid, %tid.x;");
    p.line("shr.u32 %warp_id, %ltid, 5;");
    p.line("and.b32 %lane, %ltid, 31;");
    p.line("mov.u32 %bx, %ctaid.x;");
    p.line("mov.u32 %by, %ctaid.y;");
    p.line("ld.param.u32 %M, [p_M];");
    p.line("ld.param.u32 %kv_len, [p_kv_len];");
    p.line("ld.param.u32 %kvs, [p_kv_stride];");
    p.line("ld.param.u32 %Hq, [p_Hq];");
    p.line("ld.param.u32 %Hkv, [p_Hkv];");
    p.line("ld.param.u32 %hd, [p_head_dim];");
    p.line("ld.param.u32 %pos_off, [p_pos_offset];");
    p.line("ld.param.u32 %mask_t, [p_mask_type];");
    p.line("ld.param.f32 %scale, [p_scale];");
    p.line("ld.param.u32 %flags, [p_flags];");
    if is_splitkv {
        p.line("ld.param.u32 %sk, [p_split_kv];");
        p.line("mov.u32 %sk_idx, %by;");
    }

    p.line("div.u32 %gqa_ratio, %Hq, %Hkv;");
    p.line("and.b32 %r0, %flags, 8;");
    p.line("setp.ne.u32 %p0, %r0, 0;");
    p.line("and.b32 %r1, %flags, 4;");
    p.line("setp.ne.u32 %p1, %r1, 0;");

    let mode2 = p.next_lbl("fa_m2");
    let mode0 = p.next_lbl("fa_m0");
    let mode_dn = p.next_lbl("fa_mdn");
    p.line(&format!("@!%p0 bra {};", mode2));
    // Mode gqa_group_4: kv_h=bx, h=kv_h*4 + warp_id
    p.line("mov.u32 %kv_h, %bx;");
    p.line("mad.lo.u32 %h, %kv_h, 4, %warp_id;");
    if is_splitkv {
        p.line("mov.u32 %tok, 0;");
        p.line("setp.ge.u32 %p2, %kv_h, %Hkv;");
        p.line("setp.ge.u32 %p3, %sk_idx, %sk;");
    } else {
        p.line("mov.u32 %tok, %by;");
        p.line("setp.ge.u32 %p2, %kv_h, %Hkv;");
        p.line("setp.ge.u32 %p3, %tok, %M;");
    }
    p.line("or.pred %p2, %p2, %p3;");
    p.line(&format!("@%p2 bra {};", exit_lbl));
    p.line(&format!("bra {};", mode_dn));

    p.lbl(&mode2);
    p.line(&format!("@!%p1 bra {};", mode0));
    // Mode gqa_group_2: kv_h=bx, h=kv_h*2 + (warp_id&1)
    p.line("mov.u32 %kv_h, %bx;");
    p.line("and.b32 %r2, %warp_id, 1;");
    p.line("mad.lo.u32 %h, %kv_h, 2, %r2;");
    p.line("shr.u32 %r3, %warp_id, 1;");
    if is_splitkv {
        p.line("mov.u32 %tok, %r3;");
        p.line("setp.ge.u32 %p2, %kv_h, %Hkv;");
        p.line("setp.ge.u32 %p3, %sk_idx, %sk;");
    } else {
        p.line("mad.lo.u32 %tok, %by, 2, %r3;");
        p.line("shl.b32 %r4, %by, 1;");
        p.line("setp.ge.u32 %p2, %kv_h, %Hkv;");
        p.line("setp.ge.u32 %p3, %r4, %M;");
    }
    p.line("or.pred %p2, %p2, %p3;");
    p.line(&format!("@%p2 bra {};", exit_lbl));
    p.line(&format!("bra {};", mode_dn));

    p.lbl(&mode0);
    // Mode 0: h=bx, kv_h=h/gqa_ratio
    p.line("mov.u32 %h, %bx;");
    p.line("div.u32 %kv_h, %h, %gqa_ratio;");
    if is_splitkv {
        p.line("mov.u32 %tok, %warp_id;");
        p.line("setp.ge.u32 %p2, %h, %Hq;");
        p.line("setp.ge.u32 %p3, %sk_idx, %sk;");
    } else {
        p.line("mad.lo.u32 %tok, %by, 4, %warp_id;");
        p.line("shl.b32 %r4, %by, 2;");
        p.line("setp.ge.u32 %p2, %h, %Hq;");
        p.line("setp.ge.u32 %p3, %r4, %M;");
    }
    p.line("or.pred %p2, %p2, %p3;");
    p.line(&format!("@%p2 bra {};", exit_lbl));

    p.lbl(&mode_dn);
    p.line("setp.lt.u32 %p2, %tok, %M;");
    p.line("setp.lt.u32 %p3, %h, %Hq;");
    p.line("and.pred %p_act, %p2, %p3;");

    p.line("setp.le.u32 %p0, %hd, 128;");
    p.line("setp.le.u32 %p1, %hd, 256;");
    p.line("selp.u32 %BC, 8, 4, %p1;");
    p.line("selp.u32 %BC, 16, %BC, %p0;");
    p.line("add.u32 %d_iters, %hd, 31;");
    p.line("shr.u32 %d_iters, %d_iters, 5;");
    p.line("and.b32 %r0, %hd, 3;");
    p.line("setp.eq.u32 %p_vec4, %r0, 0;");

    p.line("ld.param.u64 %rd_q, [p_q_ptr];");
    p.line("ld.param.u64 %rd_k, [p_k_hm_ptr];");
    p.line("ld.param.u64 %rd_v, [p_v_hm_ptr];");
    p.line("ld.param.u64 %rd_out, [p_out_ptr];");
    p.line("ld.param.u64 %rd_qpos, [p_q_pos_ptr];");
    p.line("ld.param.u64 %rd_blk, [p_kv_blocked_ptr];");
    p.line("ld.param.u64 %rd_doc, [p_doc_span_ptr];");
    if !is_splitkv {
        p.line("ld.param.u64 %rd_aw, [p_attn_weights_ptr];");
    }
    p.line("setp.ne.u64 %p_blocked, %rd_blk, 0;");
    p.line("and.b32 %r0, %flags, 32;");
    p.line("setp.ne.u32 %p_kv_f16, %r0, 0;");
    p.line("and.b32 %r0, %flags, 512;");
    p.line("setp.ne.u32 %p_qf16, %r0, 0;");

    // Resolve my_ts, my_te, my_qpos
    p.line("mov.u32 %my_ts, 0;");
    p.line("mov.u32 %my_te, %kv_len;");
    p.line("mov.u32 %my_qpos, 0;");
    let qp_done = p.next_lbl("fa_qpdn");
    p.line(&format!("@!%p_act bra {};", qp_done));
    p.line("add.u32 %my_qpos, %pos_off, %tok;");
    p.line("setp.ne.u64 %p0, %rd_qpos, 0;");
    let no_qp = p.next_lbl("fa_noqp");
    p.line(&format!("@!%p0 bra {};", no_qp));
    p.line("mul.wide.u32 %rd0, %tok, 4; add.u64 %rd0, %rd_qpos, %rd0;");
    p.line("ld.global.nc.u32 %r0, [%rd0];");
    p.line("add.u32 %my_qpos, %pos_off, %r0;");
    p.lbl(&no_qp);
    p.line("setp.ne.u64 %p0, %rd_doc, 0;");
    p.line(&format!("@!%p0 bra {};", qp_done));
    p.line("mul.wide.u32 %rd0, %tok, 8; add.u64 %rd0, %rd_doc, %rd0;");
    p.line("ld.global.nc.v2.u32 {%r0, %r1}, [%rd0];");
    p.line("mov.u32 %my_ts, %r0;");
    p.line("min.u32 %my_te, %kv_len, %r1;");
    p.line("setp.eq.u32 %p0, %mask_t, 0;");
    p.line("setp.eq.u32 %p1, %mask_t, 2;");
    p.line("or.pred %p0, %p0, %p1;");
    p.line("and.b32 %r2, %flags, 256; setp.eq.u32 %p2, %r2, 0; and.pred %p0, %p0, %p2;");
    p.line("selp.u32 %my_qpos, %tok, %my_qpos, %p0;");
    p.lbl(&qp_done);

    if is_splitkv {
        let sk_part_dn = p.next_lbl("fa_skpart_dn");
        p.line(&format!("@!%p_act bra {};", sk_part_dn));
        p.line("setp.ne.u32 %p1, %mask_t, 1; add.u32 %r1, %my_qpos, 1; min.u32 %r2, %my_te, %r1; selp.u32 %my_te, %r2, %my_te, %p1;");
        p.line("setp.gt.u32 %p0, %my_te, %my_ts; sub.u32 %r0, %my_te, %my_ts; selp.u32 %r0, %r0, 0, %p0;");
        p.line("add.u32 %r1, %r0, %sk; sub.u32 %r1, %r1, 1; div.u32 %r1, %r1, %sk;");
        p.line("mad.lo.u32 %r2, %sk_idx, %r1, %my_ts; min.u32 %my_ts, %r2, %my_te;");
        p.line("add.u32 %r3, %my_ts, %r1; min.u32 %my_te, %r3, %my_te;");
        p.lbl(&sk_part_dn);
    }

    // Compute WG min/max t bounds via smem_bounds[2]
    p.line("mov.u64 %rd0, smem_bounds;");
    p.line("setp.eq.u32 %p0, %ltid, 0;");
    let sk_binit = p.next_lbl("fa_skbinit");
    p.line(&format!("@!%p0 bra {};", sk_binit));
    p.line("st.shared.u32 [%rd0], %kv_len;");
    p.line("mov.u32 %r0, 0;");
    p.line("st.shared.u32 [%rd0+4], %r0;");
    p.lbl(&sk_binit);
    p.line("bar.sync 0;");
    p.line("setp.eq.u32 %p0, %lane, 0;");
    p.line("and.pred %p0, %p0, %p_act;");
    let sk_bupd = p.next_lbl("fa_skbupd");
    p.line(&format!("@!%p0 bra {};", sk_bupd));
    p.line("add.u32 %r1, %my_qpos, 1;");
    p.line("min.u32 %r1, %my_te, %r1;");
    p.line("setp.eq.u32 %p1, %mask_t, 1;");
    p.line("selp.u32 %r1, %my_te, %r1, %p1;"); // upper
    p.line("atom.shared.min.u32 %r2, [%rd0], %my_ts;");
    p.line("atom.shared.max.u32 %r2, [%rd0+4], %r1;");
    p.lbl(&sk_bupd);
    p.line("bar.sync 0;");
    p.line("ld.shared.u32 %wg_ts, [%rd0];");
    p.line("ld.shared.u32 %r0, [%rd0+4];");
    p.line("min.u32 %wg_te, %kv_len, %r0;");

    // Zero qr<8>, or<8> & load Q into qr<0..d_iters>
    for idx in 0..8usize {
        p.line(&format!("mov.f32 %qr{}, 0f00000000;", idx));
        p.line(&format!("mov.f32 %or{}, 0f00000000;", idx));
    }
    let sk_qload = p.next_lbl("fa_skq");
    p.line(&format!("@!%p_act bra {};", sk_qload));
    p.line("mad.lo.u32 %r0, %tok, %Hq, %h;");
    p.line("mul.wide.u32 %rd0, %r0, %hd;");
    p.line("shl.b64 %rd1, %rd0, 1;");
    p.line("shl.b64 %rd2, %rd0, 2;");
    p.line("selp.u64 %rd0, %rd1, %rd2, %p_qf16;");
    p.line("add.u64 %rd0, %rd_q, %rd0;");
    let qload_f32 = p.next_lbl("fa_qf32");
    p.line(&format!("@!%p_qf16 bra {};", qload_f32));
    for idx in 0..8usize {
        p.line(&format!("add.u32 %r1, %lane, {};", idx * 32));
        p.line("setp.lt.u32 %p0, %r1, %hd;");
        p.line("mul.wide.u32 %rd1, %r1, 2; add.u64 %rd1, %rd0, %rd1;");
        p.line("mov.u32 %r2, 0; @%p0 ld.global.nc.u16 %r2, [%rd1]; mov.b32 {%h0, %h1}, %r2;");
        p.line(&format!("@%p0 cvt.f32.f16 %qr{}, %h0;", idx));
    }
    p.line(&format!("bra {};", sk_qload));
    p.lbl(&qload_f32);
    for idx in 0..8usize {
        p.line(&format!("add.u32 %r1, %lane, {};", idx * 32));
        p.line("setp.lt.u32 %p0, %r1, %hd;");
        p.line("mul.wide.u32 %rd1, %r1, 4; add.u64 %rd1, %rd0, %rd1;");
        p.line(&format!("@%p0 ld.global.nc.f32 %qr{}, [%rd1];", idx));
    }
    p.lbl(&sk_qload);

    p.line("mov.f32 %mi, 0fFE967699;");
    p.line("mov.f32 %li, 0f00000000;");
    p.line("mul.wide.u32 %rd0, %kv_h, %kvs;");
    p.line("mul.wide.u32 %rd1, %hd, 1;");
    p.line("mul.lo.u64 %rd_kv_head, %rd0, %rd1;");
    p.line("shl.b64 %rd2, %rd_kv_head, 1;");
    p.line("shl.b64 %rd3, %rd_kv_head, 2;");
    p.line("selp.u64 %rd_kv_head, %rd2, %rd3, %p_kv_f16;");
    p.line("mov.u64 %rd_tile_kv, tile_kv;");
    p.line("mul.wide.u32 %rd0, %warp_id, 64;"); // 16 f32 * 4B per warp
    p.line("mov.u64 %rd_sm_sc, smem_scores;");
    p.line("add.u64 %rd_sm_sc, %rd_sm_sc, %rd0;");

    // Helper: load K or V tile `[t0 .. t0+bc_act)` into `tile_kv`
    let emit_load_kv = |p: &mut PtxBuf, head_base_reg: &str| {
        p.line("mul.wide.u32 %rd0, %t0, %hd;");
        p.line("shl.b64 %rd1, %rd0, 1;");
        p.line("shl.b64 %rd2, %rd0, 2;");
        p.line("selp.u64 %rd0, %rd1, %rd2, %p_kv_f16;");
        p.line("add.u64 %rd0, %rd0, %rd_kv_head;");
        p.line(&format!("add.u64 %rd0, {}, %rd0;", head_base_reg)); // tile_addr
        p.line("mul.lo.u32 %r5, %bc_act, %hd;"); // total_elems
        let l_f32 = p.next_lbl("fa_lkv_f32");
        let l_f16_scl = p.next_lbl("fa_lkv_16s");
        let l_f32_scl = p.next_lbl("fa_lkv_32s");
        let l_done = p.next_lbl("fa_lkv_dn");
        p.line(&format!("@!%p_kv_f16 bra {};", l_f32));
        // F16 path: check hd & 7 == 0 (8 elems per u4)
        p.line("and.b32 %r6, %hd, 7;");
        p.line("setp.eq.u32 %p0, %r6, 0;");
        p.line(&format!("@!%p0 bra {};", l_f16_scl));
        p.line("shr.u32 %r7, %r5, 3;"); // total_u4
        p.line("mov.u32 %r8, %ltid;");
        let f16_v4l = p.next_lbl("fa_lkv_16vl");
        p.lbl(&f16_v4l);
        p.line("setp.ge.u32 %p0, %r8, %r7;");
        p.line(&format!("@%p0 bra {};", l_done));
        p.line("mul.wide.u32 %rd1, %r8, 16; add.u64 %rd2, %rd0, %rd1;");
        p.line("ld.global.nc.v4.u32 {%r9, %r10, %r11, %r12}, [%rd2];");
        for (wi, wr) in ["%r9", "%r10", "%r11", "%r12"].into_iter().enumerate() {
            p.line(&format!("mov.b32 {{%h0, %h1}}, {};", wr));
            p.line(&format!("cvt.f32.f16 %f{}, %h0;", wi * 2));
            p.line(&format!("cvt.f32.f16 %f{}, %h1;", wi * 2 + 1));
        }
        p.line("mul.wide.u32 %rd1, %r8, 32; add.u64 %rd2, %rd_tile_kv, %rd1;");
        p.line("st.shared.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};");
        p.line("st.shared.v4.f32 [%rd2+16], {%f4, %f5, %f6, %f7};");
        p.line("add.u32 %r8, %r8, 128;");
        p.line(&format!("bra {};", f16_v4l));

        p.lbl(&l_f16_scl);
        p.line("mov.u32 %r8, %ltid;");
        let f16_sl = p.next_lbl("fa_lkv_16sl");
        p.lbl(&f16_sl);
        p.line("setp.ge.u32 %p0, %r8, %r5;");
        p.line(&format!("@%p0 bra {};", l_done));
        p.line("mul.wide.u32 %rd1, %r8, 2; add.u64 %rd2, %rd0, %rd1;");
        p.line("ld.global.nc.u16 %r9, [%rd2]; mov.b32 {%h0, %h1}, %r9; cvt.f32.f16 %f0, %h0;");
        p.line("mul.wide.u32 %rd1, %r8, 4; add.u64 %rd2, %rd_tile_kv, %rd1;");
        p.line("st.shared.f32 [%rd2], %f0;");
        p.line("add.u32 %r8, %r8, 128;");
        p.line(&format!("bra {};", f16_sl));

        p.lbl(&l_f32);
        p.line(&format!("@!%p_vec4 bra {};", l_f32_scl));
        p.line("shr.u32 %r7, %r5, 2;");
        p.line("mov.u32 %r8, %ltid;");
        let f32_vl = p.next_lbl("fa_lkv_32vl");
        p.lbl(&f32_vl);
        p.line("setp.ge.u32 %p0, %r8, %r7;");
        p.line(&format!("@%p0 bra {};", l_done));
        p.line("mul.wide.u32 %rd1, %r8, 16; add.u64 %rd2, %rd0, %rd1; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd2];");
        p.line("add.u64 %rd2, %rd_tile_kv, %rd1; st.shared.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};");
        p.line("add.u32 %r8, %r8, 128;");
        p.line(&format!("bra {};", f32_vl));

        p.lbl(&l_f32_scl);
        p.line("mov.u32 %r8, %ltid;");
        let f32_sl = p.next_lbl("fa_lkv_32sl");
        p.lbl(&f32_sl);
        p.line("setp.ge.u32 %p0, %r8, %r5;");
        p.line(&format!("@%p0 bra {};", l_done));
        p.line("mul.wide.u32 %rd1, %r8, 4; add.u64 %rd2, %rd0, %rd1; ld.global.nc.f32 %f0, [%rd2];");
        p.line("add.u64 %rd2, %rd_tile_kv, %rd1; st.shared.f32 [%rd2], %f0;");
        p.line("add.u32 %r8, %r8, 128;");
        p.line(&format!("bra {};", f32_sl));
        p.lbl(&l_done);
    };

    // Main KV tile loop: for t0 = wg_ts; t0 < wg_te; t0 += BC
    p.line("mov.u32 %t0, %wg_ts;");
    let kv_loop = p.next_lbl("fa_kvl");
    let kv_end = p.next_lbl("fa_kve");
    p.lbl(&kv_loop);
    p.line("setp.ge.u32 %p0, %t0, %wg_te;");
    p.line(&format!("@%p0 bra {};", kv_end));
    p.line("sub.u32 %r0, %wg_te, %t0;");
    p.line("min.u32 %bc_act, %BC, %r0;");

    emit_load_kv(p, "%rd_k");
    p.line("bar.sync 0;");

    // Compute Q * K^T scores[0..bc_act) and store into smem_scores[warp_id][j]
    p.line("mov.f32 %tile_max, 0fFE967699;");
    p.line("mov.u32 %j, 0;");
    // 4-way quad dot-product for j+3 < bc_act
    let j4_loop = p.next_lbl("fa_j4l");
    let j1_loop = p.next_lbl("fa_j1l");
    let j_done = p.next_lbl("fa_jdn");
    p.lbl(&j4_loop);
    p.line("add.u32 %r0, %j, 3;");
    p.line("setp.ge.u32 %p0, %r0, %bc_act;");
    p.line(&format!("@%p0 bra {};", j1_loop));
    p.line("mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;");
    let sk_j4d = p.next_lbl("fa_skj4d");
    p.line(&format!("@!%p_act bra {};", sk_j4d));
    p.line("mul.lo.u32 %r1, %j, %hd;");
    p.line("add.u32 %r2, %r1, %hd;");
    p.line("add.u32 %r3, %r2, %hd;");
    p.line("add.u32 %r4, %r3, %hd;");
    for idx in 0..8usize {
        let sk_i = p.next_lbl(&format!("fa_j4i_{}", idx));
        p.line(&format!("add.u32 %r5, %lane, {};", idx * 32));
        p.line("setp.ge.u32 %p0, %r5, %hd;");
        p.line(&format!("@%p0 bra {};", sk_i));
        for (ri, rrow) in ["%r1", "%r2", "%r3", "%r4"].into_iter().enumerate() {
            p.line(&format!("add.u32 %r6, {}, %r5; mul.wide.u32 %rd0, %r6, 4; add.u64 %rd0, %rd_tile_kv, %rd0;", rrow));
            p.line("ld.shared.f32 %f8, [%rd0];");
            p.line(&format!("fma.rn.f32 %f{}, %qr{}, %f8, %f{};", ri, idx, ri));
        }
        p.lbl(&sk_i);
    }
    p.lbl(&sk_j4d);
    // 4-way butterfly fold across warp
    p.line("and.b32 %r6, %lane, 1;");
    p.line("setp.eq.u32 %p0, %r6, 0;");
    p.line("selp.f32 %f8, %f1, %f0, %p0;");
    p.line("selp.f32 %f9, %f0, %f1, %p0;");
    p.line("shfl.sync.bfly.b32 %f10, %f8, 1, 31, 4294967295;");
    p.line("add.f32 %f8, %f9, %f10;"); // a01
    p.line("selp.f32 %f10, %f3, %f2, %p0;");
    p.line("selp.f32 %f11, %f2, %f3, %p0;");
    p.line("shfl.sync.bfly.b32 %f12, %f10, 1, 31, 4294967295;");
    p.line("add.f32 %f10, %f11, %f12;"); // a23
    p.line("and.b32 %r7, %lane, 2;");
    p.line("setp.eq.u32 %p1, %r7, 0;");
    p.line("selp.f32 %f12, %f10, %f8, %p1;");
    p.line("selp.f32 %f13, %f8, %f10, %p1;");
    p.line("shfl.sync.bfly.b32 %f14, %f12, 2, 31, 4294967295;");
    p.line("add.f32 %f12, %f13, %f14;"); // sum4
    p.line("shfl.sync.bfly.b32 %f14, %f12, 4, 31, 4294967295; add.f32 %f12, %f12, %f14;");
    p.line("shfl.sync.bfly.b32 %f14, %f12, 8, 31, 4294967295; add.f32 %f12, %f12, %f14;");
    p.line("shfl.sync.bfly.b32 %f14, %f12, 16, 31, 4294967295; add.f32 %f12, %f12, %f14;");
    p.line("and.b32 %r8, %lane, -4;");
    for sidx in 0..4u32 {
        p.line(&format!("add.u32 %r9, %r8, {};", sidx));
        p.line(&format!("shfl.sync.idx.b32 %f{}, %f12, %r9, 31, 4294967295;", sidx));
        p.line(&format!("mul.f32 %f{}, %f{}, %scale;", sidx, sidx));
    }
    for sidx in 0..4u32 {
        // Check is_pos_allowed + doc bounds for t = t0 + j + sidx
        p.line(&format!("add.u32 %r9, %t0, %j; add.u32 %r9, %r9, {};", sidx));
        p.line("setp.ge.u32 %p0, %r9, %my_ts;");
        p.line("setp.lt.u32 %p1, %r9, %my_te;");
        p.line("and.pred %p0, %p0, %p1;");
        p.line("and.pred %p0, %p0, %p_act;");
        // mask_type == 1 (bidir) -> allow; else r9 <= my_qpos; if mask==2 && r9!=my_qpos && blocked -> check blk[r9]==0
        let allow_chk_dn = p.next_lbl(&format!("fa_ac4_{}", sidx));
        p.line("setp.eq.u32 %p2, %mask_t, 1;");
        p.line(&format!("@%p2 bra {};", allow_chk_dn));
        p.line("setp.le.u32 %p3, %r9, %my_qpos;");
        p.line("and.pred %p0, %p0, %p3;");
        p.line("setp.eq.u32 %p4, %mask_t, 2;");
        p.line("setp.ne.u32 %p5, %r9, %my_qpos;");
        p.line("and.pred %p4, %p4, %p5;");
        p.line("and.pred %p4, %p4, %p_blocked;");
        p.line("and.pred %p4, %p4, %p0;");
        p.line(&format!("@!%p4 bra {};", allow_chk_dn));
        p.line("mul.wide.u32 %rd0, %r9, 4; add.u64 %rd0, %rd_blk, %rd0; ld.global.nc.u32 %r10, [%rd0];");
        p.line("setp.eq.u32 %p5, %r10, 0; and.pred %p0, %p0, %p5;");
        p.lbl(&allow_chk_dn);
        p.line(&format!("selp.f32 %f{}, %f{}, 0fFE967699, %p0;", sidx, sidx));
        p.line(&format!("max.f32 %f15, %tile_max, %f{};", sidx));
        p.line("selp.f32 %tile_max, %f15, %tile_max, %p0;");
        p.line(&format!("add.u32 %r11, %j, {}; mul.wide.u32 %rd0, %r11, 4; add.u64 %rd0, %rd_sm_sc, %rd0;", sidx));
        p.line(&format!("setp.eq.u32 %p6, %lane, 0; @%p6 st.shared.f32 [%rd0], %f{};", sidx));
    }
    p.line("add.u32 %j, %j, 4;");
    p.line(&format!("bra {};", j4_loop));

    // Scalar tail j < bc_act
    p.lbl(&j1_loop);
    p.line("setp.ge.u32 %p0, %j, %bc_act;");
    p.line(&format!("@%p0 bra {};", j_done));
    p.line("mov.f32 %f0, 0f00000000;");
    let sk_j1d = p.next_lbl("fa_skj1d");
    p.line(&format!("@!%p_act bra {};", sk_j1d));
    p.line("mul.lo.u32 %r1, %j, %hd;");
    for idx in 0..8usize {
        let sk_i = p.next_lbl(&format!("fa_j1i_{}", idx));
        p.line(&format!("add.u32 %r5, %lane, {};", idx * 32));
        p.line("setp.ge.u32 %p0, %r5, %hd;");
        p.line(&format!("@%p0 bra {};", sk_i));
        p.line("add.u32 %r6, %r1, %r5; mul.wide.u32 %rd0, %r6, 4; add.u64 %rd0, %rd_tile_kv, %rd0; ld.shared.f32 %f8, [%rd0];");
        p.line(&format!("fma.rn.f32 %f0, %qr{}, %f8, %f0;", idx));
        p.lbl(&sk_i);
    }
    p.lbl(&sk_j1d);
    p.emit_warp_reduce_f32("%f0", "%f8", "add.f32", 16);
    p.line("mul.f32 %f0, %f0, %scale;");
    p.line("add.u32 %r9, %t0, %j;");
    p.line("setp.ge.u32 %p0, %r9, %my_ts; setp.lt.u32 %p1, %r9, %my_te; and.pred %p0, %p0, %p1; and.pred %p0, %p0, %p_act;");
    let ac1_dn = p.next_lbl("fa_ac1dn");
    p.line("setp.eq.u32 %p2, %mask_t, 1;");
    p.line(&format!("@%p2 bra {};", ac1_dn));
    p.line("setp.le.u32 %p3, %r9, %my_qpos; and.pred %p0, %p0, %p3;");
    p.line("setp.eq.u32 %p4, %mask_t, 2; setp.ne.u32 %p5, %r9, %my_qpos; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p_blocked; and.pred %p4, %p4, %p0;");
    p.line(&format!("@!%p4 bra {};", ac1_dn));
    p.line("mul.wide.u32 %rd0, %r9, 4; add.u64 %rd0, %rd_blk, %rd0; ld.global.nc.u32 %r10, [%rd0];");
    p.line("setp.eq.u32 %p5, %r10, 0; and.pred %p0, %p0, %p5;");
    p.lbl(&ac1_dn);
    p.line("selp.f32 %f0, %f0, 0fFE967699, %p0;");
    p.line("max.f32 %f15, %tile_max, %f0; selp.f32 %tile_max, %f15, %tile_max, %p0;");
    p.line("mul.wide.u32 %rd0, %j, 4; add.u64 %rd0, %rd_sm_sc, %rd0;");
    p.line("setp.eq.u32 %p6, %lane, 0; @%p6 st.shared.f32 [%rd0], %f0;");
    p.line("add.u32 %j, %j, 1;");
    p.line(&format!("bra {};", j1_loop));

    p.lbl(&j_done);
    p.line("bar.sync 0;");
    emit_load_kv(p, "%rd_v");
    p.line("bar.sync 0;");

    // Softmax update + V accumulate
    p.line("setp.gt.f32 %p0, %tile_max, 0fF16C8F90;");
    p.line("and.pred %p0, %p0, %p_act;");
    let sk_pv = p.next_lbl("fa_skpv");
    p.line(&format!("@!%p0 bra {};", sk_pv));
    p.line("max.f32 %m_new, %mi, %tile_max;");
    p.line("sub.f32 %f0, %mi, %m_new;");
    p.line("mul.f32 %f0, %f0, 0f3FB8AA3B;"); // * LOG2E
    p.line("ex2.approx.f32 %f0, %f0;");
    p.line("setp.gt.f32 %p1, %li, 0f00000000;");
    p.line("selp.f32 %rescale, %f0, 0f00000000, %p1;");
    p.line("mul.f32 %li, %li, %rescale;");
    for idx in 0..8usize {
        p.line(&format!("mul.f32 %or{}, %or{}, %rescale;", idx, idx));
    }

    p.line("mov.u32 %jv, 0;");
    let pv_loop = p.next_lbl("fa_pvl");
    let pv_end = p.next_lbl("fa_pve");
    p.lbl(&pv_loop);
    p.line("setp.ge.u32 %p1, %jv, %bc_act;");
    p.line(&format!("@%p1 bra {};", pv_end));
    p.line("mul.wide.u32 %rd0, %jv, 4; add.u64 %rd0, %rd_sm_sc, %rd0; ld.shared.f32 %f0, [%rd0];");
    p.line("setp.gt.f32 %p1, %f0, 0fF16C8F90;");
    let pv_skip_j = p.next_lbl("fa_pvsk");
    p.line(&format!("@!%p1 bra {};", pv_skip_j));
    p.line("sub.f32 %f0, %f0, %m_new;");
    p.line("mul.f32 %f0, %f0, 0f3FB8AA3B;");
    p.line("ex2.approx.f32 %f1, %f0;"); // pv
    p.line("add.f32 %li, %li, %f1;");
    p.line("mul.lo.u32 %r1, %jv, %hd;");
    for idx in 0..8usize {
        let sk_vi = p.next_lbl(&format!("fa_pvi_{}", idx));
        p.line(&format!("add.u32 %r5, %lane, {};", idx * 32));
        p.line("setp.ge.u32 %p2, %r5, %hd;");
        p.line(&format!("@%p2 bra {};", sk_vi));
        p.line("add.u32 %r6, %r1, %r5; mul.wide.u32 %rd0, %r6, 4; add.u64 %rd0, %rd_tile_kv, %rd0; ld.shared.f32 %f2, [%rd0];");
        p.line(&format!("fma.rn.f32 %or{}, %f1, %f2, %or{};", idx, idx));
        p.lbl(&sk_vi);
    }
    p.lbl(&pv_skip_j);
    p.line("add.u32 %jv, %jv, 1;");
    p.line(&format!("bra {};", pv_loop));
    p.lbl(&pv_end);
    p.line("mov.f32 %mi, %m_new;");
    p.lbl(&sk_pv);

    p.line("bar.sync 0;");
    p.line("add.u32 %t0, %t0, %BC;");
    p.line(&format!("bra {};", kv_loop));
    p.lbl(&kv_end);

    // Epilogue
    p.line(&format!("@!%p_act bra {};", exit_lbl));
    if is_splitkv {
        p.line("ld.param.u64 %rd0, [p_part_ptr];");
        p.line("mad.lo.u32 %r0, %h, %sk, %sk_idx;");
        p.line("mul.wide.u32 %rd1, %r0, %hd; shl.b64 %rd1, %rd1, 2; add.u64 %rd1, %rd0, %rd1;");
        for idx in 0..8usize {
            let sk_p = p.next_lbl(&format!("fa_skpo_{}", idx));
            p.line(&format!("add.u32 %r1, %lane, {}; setp.lt.u32 %p0, %r1, %hd; @!%p0 bra {};", idx * 32, sk_p));
            p.line(&format!("mul.wide.u32 %rd2, %r1, 4; add.u64 %rd2, %rd1, %rd2; st.global.f32 [%rd2], %or{};", idx));
            p.lbl(&sk_p);
        }
        p.line("mul.lo.u32 %r2, %Hq, %sk; mul.wide.u32 %rd2, %r2, %hd; shl.b64 %rd2, %rd2, 2; add.u64 %rd2, %rd0, %rd2;");
        p.line("mul.wide.u32 %rd3, %r0, 8; add.u64 %rd2, %rd2, %rd3;");
        p.line("setp.eq.u32 %p0, %lane, 0; @%p0 st.global.v2.f32 [%rd2], {%mi, %li};");
    } else {
        emit_flash_attn_epilogue(p);

        // Optional rerank attention weights capture (last query token only)
        p.line("setp.ne.u64 %p0, %rd_aw, 0;");
        p.line("add.u32 %r0, %tok, 1; setp.eq.u32 %p1, %r0, %M;");
        p.line("and.pred %p0, %p0, %p1;");
        p.line(&format!("@!%p0 bra {};", exit_lbl));
        p.line("mul.wide.u32 %rd0, %h, %kv_len; shl.b64 %rd0, %rd0, 2; add.u64 %rd_aw, %rd_aw, %rd0;");
        p.line("mov.u32 %r1, 0;");
        let aw_l = p.next_lbl("fa_awl");
        p.lbl(&aw_l);
        p.line("setp.ge.u32 %p0, %r1, %kv_len;");
        p.line(&format!("@%p0 bra {};", exit_lbl));
        p.line("setp.gt.f32 %p0, %li, 0f00000000;");
        p.line("setp.ge.u32 %p1, %r1, %my_ts; setp.lt.u32 %p2, %r1, %my_te; and.pred %p0, %p0, %p1; and.pred %p0, %p0, %p2;");
        let aw_ac = p.next_lbl("fa_awac");
        p.line("setp.eq.u32 %p3, %mask_t, 1;");
        p.line(&format!("@%p3 bra {};", aw_ac));
        p.line("setp.le.u32 %p4, %r1, %my_qpos; and.pred %p0, %p0, %p4;");
        p.line("setp.eq.u32 %p5, %mask_t, 2; setp.ne.u32 %p6, %r1, %my_qpos; and.pred %p5, %p5, %p6; and.pred %p5, %p5, %p_blocked; and.pred %p5, %p5, %p0;");
        p.line(&format!("@!%p5 bra {};", aw_ac));
        p.line("mul.wide.u32 %rd0, %r1, 4; add.u64 %rd0, %rd_blk, %rd0; ld.global.nc.u32 %r2, [%rd0];");
        p.line("setp.eq.u32 %p6, %r2, 0; and.pred %p0, %p0, %p6;");
        p.lbl(&aw_ac);
        p.line("mov.f32 %f0, 0f00000000;");
        let aw_sk = p.next_lbl("fa_awsk");
        p.line(&format!("@!%p0 bra {};", aw_sk));
        p.line("mov.f32 %f1, 0f00000000;");
        p.line("mul.wide.u32 %rd0, %r1, %hd; shl.b64 %rd1, %rd0, 1; shl.b64 %rd2, %rd0, 2; selp.u64 %rd0, %rd1, %rd2, %p_kv_f16;");
        p.line("add.u64 %rd0, %rd0, %rd_kv_head; add.u64 %rd0, %rd_k, %rd0;");
        for idx in 0..8usize {
            let sk_i = p.next_lbl(&format!("fa_awi_{}", idx));
            p.line(&format!("add.u32 %r3, %lane, {}; setp.ge.u32 %p1, %r3, %hd; @%p1 bra {};", idx * 32, sk_i));
            let aw_f32 = p.next_lbl(&format!("fa_awf32_{}", idx));
            let aw_got = p.next_lbl(&format!("fa_awg_{}", idx));
            p.line(&format!("@!%p_kv_f16 bra {};", aw_f32));
            p.line("mul.wide.u32 %rd1, %r3, 2; add.u64 %rd1, %rd0, %rd1; ld.global.nc.u16 %r4, [%rd1]; mov.b32 {%h0, %h1}, %r4; cvt.f32.f16 %f2, %h0;");
            p.line(&format!("bra {};", aw_got));
            p.lbl(&aw_f32);
            p.line("mul.wide.u32 %rd1, %r3, 4; add.u64 %rd1, %rd0, %rd1; ld.global.nc.f32 %f2, [%rd1];");
            p.lbl(&aw_got);
            p.line(&format!("fma.rn.f32 %f1, %qr{}, %f2, %f1;", idx));
            p.lbl(&sk_i);
        }
        p.emit_warp_reduce_f32("%f1", "%f2", "add.f32", 16);
        p.line("mul.f32 %f1, %f1, %scale; sub.f32 %f1, %f1, %mi; mul.f32 %f1, %f1, 0f3FB8AA3B; ex2.approx.f32 %f1, %f1; mul.f32 %f0, %f1, %f15;");
        p.lbl(&aw_sk);
        p.line("setp.eq.u32 %p1, %lane, 0; mul.wide.u32 %rd0, %r1, 4; add.u64 %rd0, %rd_aw, %rd0;");
        p.line("@%p1 st.global.f32 [%rd0], %f0;");
        p.line("add.u32 %r1, %r1, 1;");
        p.line(&format!("bra {};", aw_l));
    }

    p.lbl(&exit_lbl);
    p.line("ret;");
    p.raw("}\n");
}

/// Shared epilogue helper for `flash_attn_gqa` and `flash_attn_splitkv_reduce`:
/// normalizes `%or0..%or7` by `%li`, applies optional FWHT (`flags & 128`),
/// and writes `i8_g128` (`flags & 64`), `f16` (`flags & 16`), or `f32` to `%rd_out`.
pub(super) fn emit_flash_attn_epilogue(p: &mut PtxBuf) {
    p.line("setp.gt.f32 %p0, %li, 0f00000000;");
    p.line("div.rn.f32 %f15, 0f3F800000, %li;");
    p.line("selp.f32 %f15, %f15, 0f00000000, %p0;"); // inv_l in %f15
    for idx in 0..8usize {
        p.line(&format!("mul.f32 %or{}, %or{}, %f15;", idx, idx));
    }
    let sk_fa_fwht = p.next_lbl("fa_skfw");
    p.line("and.b32 %r0, %flags, 128; setp.ne.u32 %p0, %r0, 0;");
    p.line("and.b32 %r0, %hd, 127; setp.eq.u32 %p1, %r0, 0; and.pred %p0, %p0, %p1;");
    p.line(&format!("@!%p0 bra {};", sk_fa_fwht));
    for grp in 0..2usize {
        let sk_fg = p.next_lbl(&format!("fa_fwgrp_{}", grp));
        if grp > 0 {
            p.line("setp.le.u32 %p0, %hd, 128;");
            p.line(&format!("@%p0 bra {};", sk_fg));
        }
        let b = grp * 4;
        for mask in [1u32, 2, 4, 8, 16] {
            p.line(&format!("and.b32 %r0, %lane, {}; setp.eq.u32 %p0, %r0, 0;", mask));
            for sub in 0..4usize {
                let r = format!("%or{}", b + sub);
                p.line(&format!("shfl.sync.bfly.b32 %f0, {}, {}, 31, 4294967295;", r, mask));
                p.line(&format!("add.f32 %f1, {}, %f0; sub.f32 %f2, %f0, {}; selp.f32 {}, %f1, %f2, %p0;", r, r, r));
            }
        }
        p.line(&format!(
            "add.f32 %f0, %or{}, %or{}; sub.f32 %or{}, %or{}, %or{}; mov.f32 %or{}, %f0;",
            b, b + 1, b + 1, b, b + 1, b
        ));
        p.line(&format!(
            "add.f32 %f0, %or{}, %or{}; sub.f32 %or{}, %or{}, %or{}; mov.f32 %or{}, %f0;",
            b + 2, b + 3, b + 3, b + 2, b + 3, b + 2
        ));
        p.line(&format!(
            "add.f32 %f0, %or{}, %or{}; sub.f32 %or{}, %or{}, %or{}; mov.f32 %or{}, %f0;",
            b, b + 2, b + 2, b, b + 2, b
        ));
        p.line(&format!(
            "add.f32 %f0, %or{}, %or{}; sub.f32 %or{}, %or{}, %or{}; mov.f32 %or{}, %f0;",
            b + 1, b + 3, b + 3, b + 1, b + 3, b + 1
        ));
        for sub in 0..4usize {
            p.line(&format!("mul.f32 %or{}, %or{}, 0f3DB504F3;", b + sub, b + sub));
        }
        if grp > 0 {
            p.lbl(&sk_fg);
        }
    }
    p.lbl(&sk_fa_fwht);

    p.line("and.b32 %r0, %hd, 127;");
    p.line("setp.eq.u32 %p0, %r0, 0;");
    p.line("and.b32 %r0, %flags, 64;");
    p.line("setp.ne.u32 %p1, %r0, 0;");
    p.line("and.pred %p_wi8_g128, %p0, %p1;");

    p.line("and.b32 %r0, %flags, 16;");
    p.line("setp.ne.u32 %p2, %r0, 0;");
    p.line("not.pred %p3, %p_wi8_g128;");
    p.line("and.pred %p_wf16, %p2, %p3;");

    p.line("and.b32 %r0, %flags, 1;");
    p.line("setp.ne.u32 %p4, %r0, 0;");
    p.line("and.b32 %r0, %flags, 83;"); // 1 | 2 | 16 | 64
    p.line("setp.eq.u32 %p5, %r0, 0;");
    p.line("or.pred %p_wf32, %p4, %p5;");
    p.line("and.pred %p_wf32, %p_wf32, %p3;");

    // Branch E1: write_i8_g128 (groups of 128 elements = 4 consecutive `i` iterations across 32 warp lanes)
    let ep_not_i8 = p.next_lbl("fa_ep_ni8");
    p.line(&format!("@!%p_wi8_g128 bra {};", ep_not_i8));
    p.line("mul.lo.u32 %r0, %Hq, %hd;"); // q_dim
    p.line("shr.u32 %r1, %r0, 7;"); // n_k_groups
    p.line("shr.u32 %r2, %hd, 7;"); // groups_per_head
    p.line("mul.wide.u32 %rd0, %M, %r0;");
    p.line("add.u64 %rd0, %rd0, 255; and.b64 %rd0, %rd0, -256;");
    p.line("add.u64 %rd10, %rd_out, %rd0;"); // scales_base in %rd10
    p.line("mad.lo.u32 %r3, %tok, %Hq, %h;");
    p.line("mul.wide.u32 %rd1, %r3, %hd; add.u64 %rd1, %rd_out, %rd1;"); // row i8 dst

    // Process up to 2 groups of 128 (`d_iters <= 8`, group 0 = or0..3, group 1 = or4..7)
    for grp in 0..2usize {
        let sk_grp = p.next_lbl(&format!("fa_skgrp_{}", grp));
        p.line(&format!("setp.le.u32 %p0, %r2, {};", grp));
        p.line(&format!("@%p0 bra {};", sk_grp));
        p.line("mov.f32 %f8, 0f00000000;");
        for sub in 0..4usize {
            let idx = grp * 4 + sub;
            p.line(&format!("abs.f32 %f9, %or{}; max.f32 %f8, %f8, %f9;", idx));
        }
        p.emit_warp_reduce_f32("%f8", "%f9", "max.f32", 16);
        p.line("div.rn.f32 %f9, %f8, 0f42FE0000;"); // d
        p.line("setp.gt.f32 %p0, %f8, 0f00000000;");
        p.line("div.rn.f32 %f10, 0f42FE0000, %f8;");
        p.line("selp.f32 %f10, %f10, 0f00000000, %p0;"); // id
        p.line(&format!("mad.lo.u32 %r4, %h, %r2, {};", grp)); // g_idx
        p.line("mad.lo.u32 %r5, %tok, %r1, %r4;");
        p.line("mul.wide.u32 %rd2, %r5, 4; add.u64 %rd2, %rd10, %rd2;");
        p.line("setp.eq.u32 %p0, %lane, 0; @%p0 st.global.f32 [%rd2], %f9;");
        for sub in 0..4usize {
            let idx = grp * 4 + sub;
            p.line(&format!("mul.f32 %f11, %or{}, %f10;", idx));
            p.emit_round_i8(&format!("%s{}", sub), "%f11", "%f12", "%f13", "%p0");
            p.emit_pack_4_i8_lanes(&format!("%s{}", sub), "%r6", "%r7");
            p.line("and.b32 %r8, %lane, 3; setp.eq.u32 %p0, %r8, 0;");
            let sk_p = p.next_lbl(&format!("fa_i8sp_{}_{}", grp, sub));
            p.line(&format!("@!%p0 bra {};", sk_p));
            p.line(&format!("add.u32 %r9, %lane, {};", idx * 32));
            p.line("cvt.u64.u32 %rd3, %r9; add.u64 %rd3, %rd1, %rd3;");
            p.line("st.global.u32 [%rd3], %r6;");
            p.lbl(&sk_p);
        }
        p.lbl(&sk_grp);
    }

    // Branch E2: write_f32 and/or write_f16
    let ep_after_out = p.next_lbl("fa_ep_after");
    p.line(&format!("bra {};", ep_after_out));
    p.lbl(&ep_not_i8);
    p.line("mad.lo.u32 %r0, %tok, %Hq, %h;");
    p.line("mul.wide.u32 %rd0, %r0, %hd;");
    p.line("shl.b64 %rd1, %rd0, 2; add.u64 %rd1, %rd_out, %rd1;"); // out f32
    p.line("shl.b64 %rd2, %rd0, 1; add.u64 %rd2, %rd_out, %rd2;"); // out f16
    p.line("and.b32 %r1, %hd, 1; setp.eq.u32 %p6, %r1, 0;"); // hd % 2 == 0
    for idx in 0..8usize {
        p.line(&format!("add.u32 %r2, %lane, {};", idx * 32));
        p.line("setp.lt.u32 %p0, %r2, %hd;");
        p.line(&format!("mov.f32 %f0, %or{};", idx));
        p.line("and.pred %p1, %p_wf32, %p0;");
        let sk_w32 = p.next_lbl(&format!("fa_w32_{}", idx));
        p.line(&format!("@!%p1 bra {};", sk_w32));
        p.line("mul.wide.u32 %rd3, %r2, 4; add.u64 %rd3, %rd1, %rd3;");
        p.line("st.global.f32 [%rd3], %f0;");
        p.lbl(&sk_w32);

        let sk_w16 = p.next_lbl(&format!("fa_w16_{}", idx));
        p.line(&format!("@!%p_wf16 bra {};", sk_w16));
        p.line("min.f32 %f0, %f0, 0f477FE000; max.f32 %f0, %f0, 0fC77FE000;");
        p.line("shfl.sync.bfly.b32 %f1, %f0, 1, 31, 4294967295;");
        let w16_s = p.next_lbl(&format!("fa_w16s_{}", idx));
        p.line(&format!("@!%p6 bra {};", w16_s));
        p.line("and.b32 %r3, %lane, 1; setp.eq.u32 %p2, %r3, 0;");
        p.line("add.u32 %r4, %r2, 1; setp.lt.u32 %p3, %r4, %hd;");
        p.line("and.pred %p2, %p2, %p3; and.pred %p2, %p2, %p0;");
        p.line(&format!("@!%p2 bra {};", sk_w16));
        p.line("cvt.rn.f16.f32 %h0, %f0; cvt.rn.f16.f32 %h1, %f1; mov.b32 %r5, {%h0, %h1};");
        p.line("mul.wide.u32 %rd3, %r2, 2; add.u64 %rd3, %rd2, %rd3; st.global.u32 [%rd3], %r5;");
        p.line(&format!("bra {};", sk_w16));
        p.lbl(&w16_s);
        p.line(&format!("@!%p0 bra {};", sk_w16));
        p.line("cvt.rn.f16.f32 %h0, %f0; mov.b32 %r5, {%h0, %h0};");
        p.line("mul.wide.u32 %rd3, %r2, 2; add.u64 %rd3, %rd2, %rd3; st.global.u16 [%rd3], %r5;");
        p.lbl(&sk_w16);
    }
    p.lbl(&ep_after_out);
}

/// Emits `flash_attn_splitkv_reduce`: merges `split_kv` online-softmax `(O_part, m, l)` slices
/// per head (`32` thr/CTA = 1 warp/head, `gx = Hq`) and reuses `emit_flash_attn_epilogue`.
pub(super) fn emit_flash_attn_splitkv_reduce(p: &mut PtxBuf) {
    p.raw(".visible .entry flash_attn_splitkv_reduce(");
    p.raw("    .param .u64 p_part_ptr,");
    p.raw("    .param .u64 p_out_ptr,");
    p.raw("    .param .u32 p_Hq,");
    p.raw("    .param .u32 p_head_dim,");
    p.raw("    .param .u32 p_split_kv,");
    p.raw("    .param .u32 p_flags");
    p.raw(")");
    p.raw("{");
    p.line(".reg .pred %p<16>;");
    p.line(".reg .pred %p_wi8_g128, %p_wf16, %p_wf32;");
    p.line(".reg .u32 %lane, %h, %tok, %M, %Hq, %hd, %sk, %flags, %slot, %s_idx, %r<16>;");
    p.line(".reg .s32 %s<8>;");
    p.line(".reg .b16 %h<4>;");
    p.line(".reg .f32 %mi, %li, %or<8>, %f<16>;");
    p.line(".reg .u64 %rd_part, %rd_ml, %rd_out, %rd<16>;");

    let exit_lbl = p.next_lbl("far_exit");
    p.line("mov.u32 %lane, %tid.x; mov.u32 %h, %ctaid.x; mov.u32 %tok, 0; mov.u32 %M, 1;");
    p.line("ld.param.u64 %rd_part, [p_part_ptr]; ld.param.u64 %rd_out, [p_out_ptr];");
    p.line("ld.param.u32 %Hq, [p_Hq]; ld.param.u32 %hd, [p_head_dim]; ld.param.u32 %sk, [p_split_kv]; ld.param.u32 %flags, [p_flags];");
    p.line(&format!("setp.ge.u32 %p0, %h, %Hq; @%p0 bra {};", exit_lbl));

    p.line("mul.lo.u32 %r0, %Hq, %sk; mul.wide.u32 %rd0, %r0, %hd; shl.b64 %rd0, %rd0, 2; add.u64 %rd_ml, %rd_part, %rd0;");
    p.line("mov.f32 %mi, 0fFF800000; mov.f32 %li, 0f00000000;");
    for idx in 0..8usize {
        p.line(&format!("mov.f32 %or{}, 0f00000000;", idx));
    }

    p.line("mov.u32 %s_idx, 0;");
    let r_loop = p.next_lbl("far_l");
    let r_next = p.next_lbl("far_n");
    let r_done = p.next_lbl("far_dn");
    p.lbl(&r_loop);
    p.line(&format!("setp.ge.u32 %p0, %s_idx, %sk; @%p0 bra {};", r_done));
    p.line("mad.lo.u32 %slot, %h, %sk, %s_idx;");
    p.line("mul.wide.u32 %rd0, %slot, 8; add.u64 %rd0, %rd_ml, %rd0;");
    p.line("ld.global.nc.v2.f32 {%f0, %f1}, [%rd0];");
    p.line(&format!("setp.le.f32 %p0, %f1, 0f00000000; @%p0 bra {};", r_next));

    p.line("max.f32 %f2, %mi, %f0;");
    p.line("sub.f32 %f3, %mi, %f2; mul.f32 %f3, %f3, 0f3FB8AA3B; ex2.approx.f32 %f3, %f3;");
    p.line("setp.gt.f32 %p1, %li, 0f00000000; selp.f32 %f3, %f3, 0f00000000, %p1;");
    p.line("sub.f32 %f4, %f0, %f2; mul.f32 %f4, %f4, 0f3FB8AA3B; ex2.approx.f32 %f4, %f4;");

    p.line("mul.wide.u32 %rd1, %slot, %hd; shl.b64 %rd1, %rd1, 2; add.u64 %rd1, %rd_part, %rd1;");
    for idx in 0..8usize {
        let sk_i = p.next_lbl(&format!("far_i_{}", idx));
        p.line(&format!("add.u32 %r1, %lane, {}; setp.ge.u32 %p1, %r1, %hd; @%p1 bra {};", idx * 32, sk_i));
        p.line("mul.wide.u32 %rd2, %r1, 4; add.u64 %rd2, %rd1, %rd2; ld.global.nc.f32 %f5, [%rd2];");
        p.line(&format!("mul.f32 %or{}, %or{}, %f3; fma.rn.f32 %or{}, %f5, %f4, %or{};", idx, idx, idx, idx));
        p.lbl(&sk_i);
    }
    p.line("mul.f32 %f6, %li, %f3; fma.rn.f32 %li, %f1, %f4, %f6; mov.f32 %mi, %f2;");
    p.lbl(&r_next);
    p.line(&format!("add.u32 %s_idx, %s_idx, 1; bra {};", r_loop));

    p.lbl(&r_done);
    emit_flash_attn_epilogue(p);
    p.lbl(&exit_lbl);
    p.line("ret;");
    p.raw("}\n");
}

/// Emits Tensor Core GQA FlashAttention-2 (`mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`)
/// for `head_dim == 64`, `128`, or `256`, with GQA head-sharing across 4 warps (`128` threads/CTA),
/// bank-conflict-free `ldmatrix.m8n8.x4` (K) & `x4.trans` (V), register-direct softmax, and
/// `write_i8_g128` / `write_f16` / `write_f32` outputs.
/// - `d=64, 128`: Q stays in `%qa` registers; KV uses 2-stage ping-pong SMEM (`cp.async.wait_group 1` on `SM 8.0+`).
/// - `d=256`: Q stays in SMEM `[0..32 KiB)` and streams 1 `k_pair` (`%qa<4>`) per iteration so `%o<128>` stays
///   in registers with 0 local spills; KV uses 1-stage (`16 KiB`) on `SM 7.5` (`48 KiB` total) and 2-stage (`32 KiB`,
///   `cp.async.wait_group 1`) on `SM 8.0+` (`64 KiB` total).
pub(super) fn emit_flash_attn_gqa_tc(p: &mut PtxBuf, head_dim: u32, arch: &CudaArchProfile, profile_clocks: bool) {
    emit_flash_attn_gqa_tc_impl(p, head_dim, arch, profile_clocks, 4);
}

/// Emits fine-grained (`1`-warp `32` thr/CTA or `2`-warp `64` thr/CTA, `16` tokens/CTA, `8192 B` `smem_dyn`)
/// TC FlashAttention (`d=128`) for short-context small-batch (`M <= 32 && kv_len <= 64`) wave saturation.
pub(super) fn emit_flash_attn_gqa_tc_fg(
    p: &mut PtxBuf,
    cta_warps: u32,
    arch: &CudaArchProfile,
    profile_clocks: bool,
) {
    emit_flash_attn_gqa_tc_impl(p, 128, arch, profile_clocks, cta_warps);
}

pub(super) fn emit_flash_attn_gqa_tc_impl(
    p: &mut PtxBuf,
    head_dim: u32,
    arch: &CudaArchProfile,
    profile_clocks: bool,
    cta_warps: u32,
) {
    assert!(head_dim == 64 || head_dim == 128 || head_dim == 256);
    assert!(cta_warps == 4 || (head_dim == 128 && (cta_warps == 1 || cta_warps == 2)));
    let fine_grained = cta_warps < 4;
    let single_warp_16t = cta_warps == 1;
    let is_ampere_plus = arch.is_ampere_plus();
    let kv_stages = if fine_grained {
        1
    } else {
        flash_attn_tc_stages_for_profile(head_dim, arch)
    };
    let kv_multi_stage = is_ampere_plus && kv_stages >= 3;
    let q_in_smem = head_dim == 256;
    let kv_double_buf = kv_stages >= 2;
    let cta_threads: u32 = cta_warps * 32;
    let d_slices = head_dim / 8;
    let k_pairs = head_dim / 16;
    let row_bytes = head_dim * 2;
    let smem_half_bytes = 16 * row_bytes;
    let buf_shift = if head_dim == 256 {
        10u32
    } else if head_dim == 128 {
        9u32
    } else {
        8u32
    }; // (t0 & 16) << buf_shift = 0 or 2*smem_half_bytes
    let warp_q_bytes = smem_half_bytes; // 16 rows * row_bytes = 8192 (d256), 4096 (d128), 2048 (d64)
    let kv_smem_base: u32 = if q_in_smem { 4 * warp_q_bytes } else { 0 };
    let kv_v4_iters = (16 * head_dim / 8) / cta_threads; // 128 thr: 4/2/1; 64 thr: 4; 32 thr: 8
    let v4_per_row_mask = (head_dim / 8) - 1;
    let v4_row_shift = (head_dim / 8).trailing_zeros();
    let q_cb_iters = head_dim / 32; // 8 for d=256, 4 for d=128, 2 for d=64

    let f_neg_inf = format!("0f{:08X}", (-1e38f32).to_bits());
    let f_neg_gate = format!("0f{:08X}", (-1e29f32).to_bits());
    let f_log2e = format!("0f{:08X}", std::f32::consts::LOG2_E.to_bits());

    let entry_name = if cta_warps < 4 {
        format!("flash_attn_gqa_tc_d{}_{}w", head_dim, cta_warps)
    } else {
        format!("flash_attn_gqa_tc_d{}", head_dim)
    };
    p.raw(&format!(".visible .entry {}(", entry_name));
    p.raw("    .param .u64 p_q_ptr,");
    p.raw("    .param .u64 p_k_hm_ptr,");
    p.raw("    .param .u64 p_v_hm_ptr,");
    p.raw("    .param .u64 p_out_ptr,");
    p.raw("    .param .u64 p_q_pos_ptr,");
    p.raw("    .param .u64 p_kv_blocked_ptr,");
    p.raw("    .param .u64 p_doc_span_ptr,");
    p.raw("    .param .u32 p_M,");
    p.raw("    .param .u32 p_kv_len,");
    p.raw("    .param .u32 p_kv_stride,");
    p.raw("    .param .u32 p_Hq,");
    p.raw("    .param .u32 p_Hkv,");
    p.raw("    .param .u32 p_head_dim,");
    p.raw("    .param .u32 p_pos_offset,");
    p.raw("    .param .u32 p_mask_type,");
    p.raw("    .param .f32 p_scale,");
    if profile_clocks {
        p.raw("    .param .u32 p_flags,");
        p.raw("    .param .u64 p_clock_prof_ptr");
    } else {
        p.raw("    .param .u32 p_flags");
    }
    p.raw(")");
    p.raw("{");
    // Dynamic module-scope SMEM `smem_dyn` (d=128 -> 16 KiB -> 3 CTAs/SM in 64 KiB carveout; d=64 -> 8 KiB -> 5 CTAs/SM;
    // d=256 -> 32 KiB Q + 16 KiB 1-stage KV (SM75) or 32 KiB 2-stage KV (SM80+)):
    // 1) prologue wbounds [0..32), 2) coalesced Q stage [0..4*warp_q_bytes),
    // 3) XOR-swizzled K+V tiles at `kv_smem_base`, 4) epilogue i8 stage [0..8192).
    p.line(".reg .pred %p<8>;");
    p.line(".reg .pred %p_act_lo, %p_act_hi, %p_mask_blk, %p_pf;");
    p.line(".reg .u32 %r_ldmk, %wg_te, %t0;");
    if kv_multi_stage {
        p.line(".reg .u32 %r_kv_stg, %r_kv_pf, %r_kv_pft, %r_kv_ahead;");
    }
    if profile_clocks {
        p.line(".reg .u32 %ltid;");
    }
    p.line(".reg .u32 %r<34>;");
    p.line(".reg .s32 %rs<2>;");
    p.line(".reg .b16 %h<4>;");
    let qa_reg_cnt = if q_in_smem { 4 } else { d_slices * 2 };
    p.line(&format!(".reg .b32 %qa<{}>, %pa<4>, %kb<4>;", qa_reg_cnt));
    p.line(&format!(
        ".reg .f32 %mi_lo, %mi_hi, %li_lo, %li_hi, %o<{}>, %s<8>, %f<6>;",
        d_slices * 4
    ));
    p.line(".reg .u64 %rd<7>;");
    if profile_clocks {
        emit_clk_decls(p);
    }

    let exit_lbl = p.next_lbl("fatc_exit");
    if profile_clocks {
        p.line("mov.u32 %ltid, %tid.x;");
    }
    p.line("mov.u32 %r0, %tid.x;");
    p.line("shr.u32 %r18, %r0, 5;"); // warp_id
    p.line("and.b32 %r19, %r0, 31;"); // lane
    p.line("shr.u32 %r20, %r19, 2;"); // grp_id
    p.line("mov.u32 %r26, %ctaid.x; mov.u32 %r27, %ctaid.y;");
    p.line("ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_kv_len]; ld.param.u32 %r12, [p_Hq]; ld.param.u32 %r13, [p_Hkv];");
    p.line("ld.param.u32 %r14, [p_flags]; ld.param.u32 %r15, [p_pos_offset]; ld.param.u32 %r16, [p_mask_type]; ld.param.u32 %r17, [p_kv_stride];");

    p.line("div.u32 %r0, %r12, %r13;"); // gqa_ratio
    if cta_warps == 1 {
        p.line("mov.u32 %r21, %r26; div.u32 %r22, %r21, %r0; shl.b32 %r23, %r27, 4;"); // h=%r21, kv_h=%r22, tok_base=%r23
        p.line("setp.ge.u32 %p2, %r21, %r12; setp.ge.u32 %p3, %r23, %r10; or.pred %p2, %p2, %p3;");
        p.line(&format!("@%p2 bra {};", exit_lbl));
    } else if cta_warps == 2 {
        p.line("mad.lo.u32 %r21, %r26, 2, %r18; div.u32 %r22, %r21, %r0; shl.b32 %r23, %r27, 4;"); // h=%r21, kv_h=%r22, tok_base=%r23
        p.line("shl.b32 %r1, %r26, 1; setp.ge.u32 %p2, %r1, %r12; setp.ge.u32 %p3, %r23, %r10; or.pred %p2, %p2, %p3;");
        p.line(&format!("@%p2 bra {};", exit_lbl));
    } else {
        p.line("and.b32 %r1, %r14, 8; setp.ne.u32 %p0, %r1, 0;");
        p.line("and.b32 %r1, %r14, 4; setp.ne.u32 %p1, %r1, 0;");
        let m2 = p.next_lbl("fatc_m2");
        let m0 = p.next_lbl("fatc_m0");
        let mdn = p.next_lbl("fatc_mdn");
        p.line(&format!("@!%p0 bra {};", m2));
        p.line("mov.u32 %r22, %r26; mad.lo.u32 %r21, %r22, 4, %r18; shl.b32 %r23, %r27, 4;"); // kv_h=%r22, h=%r21, tok_base=%r23
        p.line("setp.ge.u32 %p2, %r22, %r13; setp.ge.u32 %p3, %r23, %r10; or.pred %p2, %p2, %p3;");
        p.line(&format!("@%p2 bra {}; bra {};", exit_lbl, mdn));

        p.lbl(&m2);
        p.line(&format!("@!%p1 bra {};", m0));
        p.line("mov.u32 %r22, %r26; and.b32 %r2, %r18, 1; mad.lo.u32 %r21, %r22, 2, %r2;");
        p.line("shl.b32 %r3, %r27, 5; shr.u32 %r4, %r18, 1; shl.b32 %r4, %r4, 4; add.u32 %r23, %r3, %r4;");
        p.line("setp.ge.u32 %p2, %r22, %r13; setp.ge.u32 %p3, %r3, %r10; or.pred %p2, %p2, %p3;");
        p.line(&format!("@%p2 bra {}; bra {};", exit_lbl, mdn));

        p.lbl(&m0);
        p.line("mov.u32 %r21, %r26; div.u32 %r22, %r21, %r0; shl.b32 %r3, %r27, 6; shl.b32 %r4, %r18, 4; add.u32 %r23, %r3, %r4;");
        p.line("setp.ge.u32 %p2, %r21, %r12; setp.ge.u32 %p3, %r3, %r10; or.pred %p2, %p2, %p3;");
        p.line(&format!("@%p2 bra {};", exit_lbl));

        p.lbl(&mdn);
    }
    if profile_clocks {
        emit_clk_init(p);
    }
    p.line("add.u32 %r24, %r23, %r20; add.u32 %r25, %r24, 8;"); // row_lo=%r24, row_hi=%r25
    p.line("setp.lt.u32 %p0, %r21, %r12;"); // h < Hq
    p.line("setp.lt.u32 %p1, %r24, %r10; and.pred %p_act_lo, %p0, %p1;");
    p.line("setp.lt.u32 %p1, %r25, %r10; and.pred %p_act_hi, %p0, %p1;");

    p.line("ld.param.u64 %rd0, [p_kv_blocked_ptr]; ld.param.u64 %rd1, [p_q_pos_ptr]; ld.param.u64 %rd2, [p_doc_span_ptr];");
    p.line("setp.ne.u64 %p0, %rd0, 0; setp.eq.u32 %p1, %r16, 2; and.pred %p_mask_blk, %p0, %p1;");
    p.line("setp.eq.u32 %p2, %r16, 1;"); // p_bidir

    p.line("mov.u32 %r28, %r11; mov.u32 %r29, 0; mov.u32 %r30, 0;");
    p.line("mov.u32 %r31, %r11; mov.u32 %r32, 0; mov.u32 %r33, 0;");
    p.line("setp.ne.u64 %p0, %rd1, 0; setp.ne.u64 %p1, %rd2, 0;");
    p.line("setp.eq.u32 %p4, %r16, 0; setp.eq.u32 %p5, %r16, 2; or.pred %p3, %p4, %p5;");
    p.line("and.b32 %r2, %r14, 256; setp.eq.u32 %p4, %r2, 0; and.pred %p3, %p3, %p4;");
    for (suffix, row_r, p_act, ts_r, te_r, qp_r) in [
        ("lo", "%r24", "%p_act_lo", "%r28", "%r29", "%r30"),
        ("hi", "%r25", "%p_act_hi", "%r31", "%r32", "%r33"),
    ] {
        let sk_r = p.next_lbl(&format!("fatc_skb_{}", suffix));
        let sk_q = p.next_lbl(&format!("fatc_skq_{}", suffix));
        let dn_q = p.next_lbl(&format!("fatc_dnq_{}", suffix));
        let sk_d = p.next_lbl(&format!("fatc_skd_{}", suffix));
        let dn_d = p.next_lbl(&format!("fatc_dnd_{}", suffix));
        p.line(&format!("@!{} bra {};", p_act, sk_r));
        p.line(&format!("@!%p0 bra {};", sk_q));
        p.line(&format!("mul.wide.u32 %rd3, {}, 4; add.u64 %rd3, %rd1, %rd3; ld.global.nc.u32 %r0, [%rd3]; add.u32 {}, %r15, %r0; bra {};", row_r, qp_r, dn_q));
        p.lbl(&sk_q);
        p.line(&format!("add.u32 {}, %r15, {};", qp_r, row_r));
        p.lbl(&dn_q);
        p.line(&format!("@!%p1 bra {};", sk_d));
        p.line(&format!("mul.wide.u32 %rd3, {}, 8; add.u64 %rd3, %rd2, %rd3; ld.global.nc.v2.u32 {{%r0, %r1}}, [%rd3]; mov.u32 {}, %r0; min.u32 {}, %r1, %r11;", row_r, ts_r, te_r));
        p.line(&format!("selp.u32 {}, {}, {}, %p3; bra {};", qp_r, row_r, qp_r, dn_d));
        p.lbl(&sk_d);
        p.line(&format!("mov.u32 {}, 0; mov.u32 {}, %r11;", ts_r, te_r));
        p.lbl(&dn_d);
        p.line(&format!("add.u32 %r1, {}, 1; min.u32 %r1, {}, %r1; selp.u32 {}, {}, %r1, %p2;", qp_r, te_r, te_r, te_r));
        p.lbl(&sk_r);
    }

    p.line("min.u32 %r26, %r28, %r31; max.u32 %wg_te, %r29, %r32;");
    for sh in [16u32, 8, 4, 2, 1] {
        p.line(&format!("shfl.sync.bfly.b32 %r0, %r26, {}, 31, 4294967295; min.u32 %r26, %r26, %r0;", sh));
        p.line(&format!("shfl.sync.bfly.b32 %r0, %wg_te, {}, 31, 4294967295; max.u32 %wg_te, %wg_te, %r0;", sh));
    }
    if single_warp_16t {
        p.line("min.u32 %wg_te, %wg_te, %r11;");
    } else {
        p.line("mov.u64 %rd0, smem_dyn; setp.eq.u32 %p0, %r19, 0;");
        let sk_wb = p.next_lbl("fatc_skwb");
        p.line(&format!("@!%p0 bra {};", sk_wb));
        p.line("mul.wide.u32 %rd1, %r18, 4; add.u64 %rd1, %rd0, %rd1; st.shared.u32 [%rd1], %r26; st.shared.u32 [%rd1+16], %wg_te;");
        p.lbl(&sk_wb);
        p.line("bar.sync 0;");
        p.line("mov.u32 %r26, %r11; mov.u32 %wg_te, 0;");
        for w in 0..cta_warps {
            p.line(&format!("ld.shared.u32 %r0, [%rd0+{}]; min.u32 %r26, %r26, %r0;", w * 4));
            p.line(&format!("ld.shared.u32 %r0, [%rd0+{}]; max.u32 %wg_te, %wg_te, %r0;", 16 + w * 4));
        }
        p.line("min.u32 %wg_te, %wg_te, %r11;");
        p.line("bar.sync 0;"); // Wait for all warps to read wbounds before reusing smem_dyn for coalesced Q stage
    }

    // Coalesced F16 or F32 Q load -> XOR-swizzled smem_dyn -> ldmatrix into %qa
    p.line("ld.param.u64 %rd3, [p_q_ptr];");
    p.line("and.b32 %r0, %r14, 512; setp.ne.u32 %p5, %r0, 0;"); // p5 = q_is_f16
    p.line("shr.u32 %r1, %r19, 3;"); // r4 = lane >> 3 (0..3)
    p.line("and.b32 %r2, %r19, 7;"); // c8_base = lane & 7 (0..7)
    p.line("shl.b32 %r3, %r2, 4;"); // col_byte_off = (lane & 7) * 16
    p.line("setp.lt.u32 %p4, %r21, %r12;"); // h < Hq
    p.line(&format!("mul.lo.u32 %r4, %r18, {};", warp_q_bytes)); // warp_smem_base
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%r4");
    }
    p.line("mov.u32 %r27, 0;"); // rb = 0, 4, 8, 12
    let q_f16_loop = p.next_lbl("fatc_qf16_l");
    let q_rb_loop = p.next_lbl("fatc_qrb_l");
    let q_stage_done = p.next_lbl("fatc_q_sdn");
    p.line(&format!("@%p5 bra {};", q_f16_loop));

    p.lbl(&q_rb_loop);
    p.line("add.u32 %r5, %r1, %r27;"); // row_off in 0..15
    p.line("add.u32 %r6, %r23, %r5;"); // tok = tok_base + row_off
    p.line("setp.lt.u32 %p0, %r6, %r10; and.pred %p0, %p0, %p4;");
    p.line(&format!(
        "mad.lo.u32 %r7, %r6, %r12, %r21; mul.wide.u32 %rd0, %r7, {}; cvt.u64.u32 %rd1, %r3; add.u64 %rd0, %rd0, %rd1; add.u64 %rd0, %rd3, %rd0;",
        head_dim * 4
    ));
    p.line("and.b32 %r8, %r5, 7; shl.b32 %r8, %r8, 1;");
    p.line(&format!("mad.lo.u32 %r9, %r5, {}, %r4;", row_bytes));
    for cb in 0..q_cb_iters {
        let zq = p.next_lbl(&format!("fatc_zq_{}", cb));
        let dnq = p.next_lbl(&format!("fatc_dnq_{}", cb));
        p.line(&format!("@!%p0 bra {};", zq));
        p.line(&format!("ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd0+{}];", cb * 128));
        p.line("cvt.rn.f16.f32 %h0, %f0; cvt.rn.f16.f32 %h1, %f1; mov.b32 %r11, {%h0, %h1};");
        p.line("cvt.rn.f16.f32 %h2, %f2; cvt.rn.f16.f32 %h3, %f3; mov.b32 %r13, {%h2, %h3};");
        p.line(&format!("bra {};", dnq));
        p.lbl(&zq);
        p.line("mov.u32 %r11, 0; mov.u32 %r13, 0;");
        p.lbl(&dnq);
        p.line(&format!("add.u32 %r14, %r2, {}; xor.b32 %r14, %r14, %r8; shl.b32 %r14, %r14, 3; add.u32 %r14, %r9, %r14;", cb * 8));
        p.line("mov.u64 %rd1, smem_dyn; cvt.u64.u32 %rd2, %r14; add.u64 %rd1, %rd1, %rd2;");
        p.line("st.shared.v2.u32 [%rd1], {%r11, %r13};");
    }
    p.line("add.u32 %r27, %r27, 4; setp.lt.u32 %p0, %r27, 16;");
    p.line(&format!("@%p0 bra {};", q_rb_loop));
    p.line(&format!("bra {};", q_stage_done));

    // Direct F16 Q load (50% less GMEM traffic, 0 f32->f16 conversions, 16B v4.u32 load & st.shared)
    let q_f16_cb_iters = head_dim / 64;
    p.lbl(&q_f16_loop);
    p.line("add.u32 %r5, %r1, %r27;"); // row_off in 0..15
    p.line("add.u32 %r6, %r23, %r5;"); // tok = tok_base + row_off
    p.line("setp.lt.u32 %p0, %r6, %r10; and.pred %p0, %p0, %p4;");
    p.line(&format!(
        "mad.lo.u32 %r7, %r6, %r12, %r21; mul.wide.u32 %rd0, %r7, {}; cvt.u64.u32 %rd1, %r3; add.u64 %rd0, %rd0, %rd1; add.u64 %rd0, %rd3, %rd0;",
        head_dim * 2
    ));
    p.line("and.b32 %r8, %r5, 7;");
    p.line(&format!("mad.lo.u32 %r9, %r5, {}, %r4;", row_bytes));
    for cb in 0..q_f16_cb_iters {
        p.line("mov.u32 %r11, 0; mov.u32 %r13, 0; mov.u32 %r14, 0; mov.u32 %r15, 0;");
        p.line(&format!(
            "@%p0 ld.global.nc.v4.u32 {{%r11, %r13, %r14, %r15}}, [%rd0+{}];",
            cb * 128
        ));
        p.line(&format!(
            "add.u32 %r16, %r2, {}; xor.b32 %r16, %r16, %r8; shl.b32 %r16, %r16, 4; add.u32 %r16, %r9, %r16;",
            cb * 8
        ));
        p.line("mov.u64 %rd1, smem_dyn; cvt.u64.u32 %rd2, %r16; add.u64 %rd1, %rd1, %rd2;");
        p.line("st.shared.v4.u32 [%rd1], {%r11, %r13, %r14, %r15};");
    }
    p.line("add.u32 %r27, %r27, 4; setp.lt.u32 %p0, %r27, 16;");
    p.line(&format!("@%p0 bra {};", q_f16_loop));

    p.lbl(&q_stage_done);
    p.line("bar.warp.sync 4294967295;");

    if !q_in_smem {
        // ldmatrix Q from smem_dyn into %qa
        p.line(&format!("and.b32 %r5, %r19, 15; mul.lo.u32 %r5, %r5, {};", row_bytes));
        p.line("shr.u32 %r6, %r19, 4; and.b32 %r7, %r19, 7; xor.b32 %r6, %r6, %r7;");
        p.line("add.u32 %r7, %r5, %r4;"); // warp_q_base + (lane & 15) * row_bytes
        for kp in 0..k_pairs {
            p.line(&format!("xor.b32 %r8, %r6, {}; shl.b32 %r8, %r8, 4; add.u32 %r8, %r7, %r8;", kp * 2));
            p.line("mov.u64 %rd0, smem_dyn; cvt.u64.u32 %rd1, %r8; add.u64 %rd0, %rd0, %rd1;");
            p.line(&format!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%qa{}, %qa{}, %qa{}, %qa{}}}, [%rd0];",
                kp * 4, kp * 4 + 1, kp * 4 + 2, kp * 4 + 3
            ));
        }
        if single_warp_16t {
            p.line("bar.warp.sync 4294967295;");
        } else {
            p.line("bar.sync 0;");
        }
    }
    // Pack ldmatrix KV base offset: ((lane & 15) * row_bytes) | ((lane >> 4) ^ (lane & 7))
    p.line(&format!("and.b32 %r0, %r19, 15; mul.lo.u32 %r0, %r0, {};", row_bytes));
    p.line("shr.u32 %r1, %r19, 4; and.b32 %r2, %r19, 7; xor.b32 %r1, %r1, %r2;");
    p.line("or.b32 %r_ldmk, %r0, %r1;");
    if profile_clocks {
        if q_in_smem {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &["%r_ldmk".to_string()]);
        } else {
            let qa_regs: Vec<String> = (0..qa_reg_cnt as usize).map(|i| format!("%qa{}", i)).collect();
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &qa_regs);
        }
    }

    // Initialize O and direct FP32 softmax state AFTER Q load
    for i in 0..(d_slices * 4) {
        p.line(&format!("mov.f32 %o{}, 0f00000000;", i));
    }
    p.line(&format!("mov.f32 %mi_lo, {}; mov.f32 %mi_hi, {};", f_neg_inf, f_neg_inf));
    p.line("mov.f32 %li_lo, 0f00000000; mov.f32 %li_hi, 0f00000000;");

    let kv_gmem_regs: Vec<String> = (10..14).map(|i| format!("%r{}", i)).collect();
    let kb_regs: Vec<String> = (0..4).map(|i| format!("%kb{}", i)).collect();
    let qa_kb_regs: Vec<String> = (0..4)
        .map(|i| format!("%qa{}", i))
        .chain((0..4).map(|i| format!("%kb{}", i)))
        .collect();
    let s_regs_all: Vec<String> = (0..8).map(|i| format!("%s{}", i)).collect();
    let pa_regs: Vec<String> = (0..4).map(|i| format!("%pa{}", i)).collect();

    let emit_kv_h_stride_off = |p: &mut PtxBuf| {
        // Recompute kv_h * kv_stride into %r6 without holding a persistent register across the KV loop.
        if cta_warps == 1 {
            p.line("mov.u32 %r6, %ctaid.x; ld.param.u32 %r1, [p_Hq]; ld.param.u32 %r2, [p_Hkv]; setp.ne.u32 %p0, %r1, %r2;");
        } else if cta_warps == 2 {
            p.line("mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 1; ld.param.u32 %r1, [p_Hq]; ld.param.u32 %r2, [p_Hkv]; setp.ne.u32 %p0, %r1, %r2;");
        } else {
            p.line("mov.u32 %r6, %ctaid.x; ld.param.u32 %r0, [p_flags]; and.b32 %r0, %r0, 12; setp.eq.u32 %p0, %r0, 0;");
            p.line("ld.param.u32 %r1, [p_Hq]; ld.param.u32 %r2, [p_Hkv]; setp.ne.u32 %p1, %r1, %r2; and.pred %p0, %p0, %p1;");
        }
        let sk_kvh_div = p.next_lbl("fatc_skkvd");
        p.line(&format!("@!%p0 bra {};", sk_kvh_div));
        p.line("div.u32 %r1, %r1, %r2; div.u32 %r6, %r6, %r1;");
        p.lbl(&sk_kvh_div);
        p.line("ld.param.u32 %r0, [p_kv_stride]; mul.lo.u32 %r6, %r6, %r0;");
        p.line("mov.u32 %r7, %tid.x;");
    };

    let emit_kv_tile_coords = |p: &mut PtxBuf, it: u32| {
        p.line(&format!("add.u32 %r0, %r7, {};", it * cta_threads));
        p.line(&format!("shr.u32 %r1, %r0, {};", v4_row_shift)); // row_in_tile
        p.line(&format!("and.b32 %r2, %r0, {};", v4_per_row_mask)); // col16
    };

    let emit_kv_smem_ptr = |p: &mut PtxBuf, buf_off_reg: &str| {
        p.line("and.b32 %r3, %r1, 7; xor.b32 %r3, %r2, %r3; shl.b32 %r3, %r3, 4;");
        p.line(&format!("mad.lo.u32 %r3, %r1, {}, %r3; add.u32 %r3, %r3, {};", row_bytes, buf_off_reg));
        if kv_smem_base > 0 {
            p.line(&format!("add.u32 %r3, %r3, {};", kv_smem_base));
        }
        p.line("mov.u64 %rd0, smem_dyn; cvt.u64.u32 %rd1, %r3; add.u64 %rd1, %rd0, %rd1;");
    };

    let emit_kv_gmem_off = |p: &mut PtxBuf, tile_t_reg: &str| {
        p.line(&format!("add.u32 %r4, {}, %r1; setp.lt.u32 %p0, %r4, %wg_te; add.u32 %r4, %r4, %r6; shl.b32 %r2, %r2, 4;", tile_t_reg));
        p.line(&format!("mul.wide.u32 %rd3, %r4, {}; cvt.u64.u32 %rd4, %r2; add.u64 %rd3, %rd3, %rd4;", row_bytes));
    };

    let emit_load_kv_tile = |p: &mut PtxBuf, tile_t_reg: &str, buf_off_reg: &str| {
        emit_kv_h_stride_off(p);
        if !is_ampere_plus && head_dim == 256 && kv_v4_iters > 1 {
            let kv_ld_loop = p.next_lbl("fatc_kvld_l");
            p.line("mov.u32 %r28, 0;");
            p.lbl(&kv_ld_loop);
            p.line(&format!("mad.lo.u32 %r0, %r28, {}, %r7;", cta_threads));
            p.line(&format!("shr.u32 %r1, %r0, {};", v4_row_shift));
            p.line(&format!("and.b32 %r2, %r0, {};", v4_per_row_mask));
            emit_kv_smem_ptr(p, buf_off_reg);
            emit_kv_gmem_off(p, tile_t_reg);
            p.line("ld.param.u64 %rd2, [p_k_hm_ptr]; add.u64 %rd4, %rd2, %rd3;");
            p.line("mov.u32 %r10, 0; mov.u32 %r11, 0; mov.u32 %r12, 0; mov.u32 %r13, 0;");
            p.line("@%p0 ld.global.nc.v4.u32 {%r10, %r11, %r12, %r13}, [%rd4];");
            p.line("st.shared.v4.u32 [%rd1], {%r10, %r11, %r12, %r13};");
            p.line(&format!("add.u64 %rd1, %rd1, {};", smem_half_bytes));
            p.line("ld.param.u64 %rd2, [p_v_hm_ptr]; add.u64 %rd4, %rd2, %rd3;");
            p.line("mov.u32 %r10, 0; mov.u32 %r11, 0; mov.u32 %r12, 0; mov.u32 %r13, 0;");
            p.line("@%p0 ld.global.nc.v4.u32 {%r10, %r11, %r12, %r13}, [%rd4];");
            p.line("st.shared.v4.u32 [%rd1], {%r10, %r11, %r12, %r13};");
            p.line("add.u32 %r28, %r28, 1;");
            p.line(&format!("setp.lt.u32 %p0, %r28, {};", kv_v4_iters));
            p.line(&format!("@%p0 bra {};", kv_ld_loop));
        } else {
            for it in 0..kv_v4_iters {
                emit_kv_tile_coords(p, it);
                emit_kv_smem_ptr(p, buf_off_reg);
                emit_kv_gmem_off(p, tile_t_reg);
                if is_ampere_plus {
                    p.line("selp.u32 %r5, 16, 0, %p0;");
                    p.line("ld.param.u64 %rd2, [p_k_hm_ptr]; add.u64 %rd4, %rd2, %rd3; selp.u64 %rd4, %rd4, %rd2, %p0;");
                    p.line("cp.async.cg.shared.global [%rd1], [%rd4], 16, %r5;");
                    p.line(&format!("add.u64 %rd1, %rd1, {};", smem_half_bytes));
                    p.line("ld.param.u64 %rd2, [p_v_hm_ptr]; add.u64 %rd4, %rd2, %rd3; selp.u64 %rd4, %rd4, %rd2, %p0;");
                    p.line("cp.async.cg.shared.global [%rd1], [%rd4], 16, %r5;");
                } else {
                    p.line("ld.param.u64 %rd2, [p_k_hm_ptr]; add.u64 %rd4, %rd2, %rd3;");
                    p.line("mov.u32 %r10, 0; mov.u32 %r11, 0; mov.u32 %r12, 0; mov.u32 %r13, 0;");
                    p.line("@%p0 ld.global.nc.v4.u32 {%r10, %r11, %r12, %r13}, [%rd4];");
                    p.line("st.shared.v4.u32 [%rd1], {%r10, %r11, %r12, %r13};");
                    p.line(&format!("add.u64 %rd1, %rd1, {};", smem_half_bytes));
                    p.line("ld.param.u64 %rd2, [p_v_hm_ptr]; add.u64 %rd4, %rd2, %rd3;");
                    p.line("mov.u32 %r10, 0; mov.u32 %r11, 0; mov.u32 %r12, 0; mov.u32 %r13, 0;");
                    p.line("@%p0 ld.global.nc.v4.u32 {%r10, %r11, %r12, %r13}, [%rd4];");
                    p.line("st.shared.v4.u32 [%rd1], {%r10, %r11, %r12, %r13};");
                }
            }
        }
        if is_ampere_plus {
            p.line("cp.async.commit_group;");
        }
    };

    p.line("mov.u32 %t0, %r26;");
    let kv_loop = p.next_lbl("fatc_kvl");
    let kv_end = p.next_lbl("fatc_kve");
    let kv_stage_bytes = 2 * smem_half_bytes;
    let kv_ring_limit = kv_stages * kv_stage_bytes;
    let kv_coarse_clk = profile_clocks && !is_ampere_plus && head_dim == 256;
    if kv_multi_stage {
        p.line("setp.ge.u32 %p0, %t0, %wg_te;");
        p.line(&format!("@%p0 bra {};", kv_end));
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%t0");
        }
        p.line("mov.u32 %r_kv_stg, 0;");
        p.line("mov.u32 %r_kv_pf, 0;");
        p.line("mov.u32 %r_kv_pft, %t0;");
        p.line("mov.u32 %r_kv_ahead, 0;");
        emit_load_kv_tile(p, "%r_kv_pft", "%r_kv_pf");
        emit_advance_ring_stage(p, "%r_kv_pf", kv_stage_bytes, kv_ring_limit);
        p.line("add.u32 %r_kv_pft, %r_kv_pft, 16;");
        for _s in 1..(kv_stages - 1) {
            p.line("setp.lt.u32 %p_pf, %r_kv_pft, %wg_te;");
            let sk_pf0 = p.next_lbl("fatc_skpf_pro");
            p.line(&format!("@!%p_pf bra {};", sk_pf0));
            emit_load_kv_tile(p, "%r_kv_pft", "%r_kv_pf");
            emit_advance_ring_stage(p, "%r_kv_pf", kv_stage_bytes, kv_ring_limit);
            p.line("add.u32 %r_kv_pft, %r_kv_pft, 16;");
            p.line("add.u32 %r_kv_ahead, %r_kv_ahead, 1;");
            p.lbl(&sk_pf0);
        }
        emit_wait_group_dyn(p, "%r_kv_ahead", kv_stages - 2);
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_gmem");
        }
        p.line("bar.sync 0;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t0", "%clk_t1", "%clk_bar");
        }
        p.lbl(&kv_loop);
        p.line("setp.lt.u32 %p_pf, %r_kv_pft, %wg_te;");
        let sk_pf_top = p.next_lbl("fatc_skpft");
        p.line(&format!("@!%p_pf bra {};", sk_pf_top));
        emit_load_kv_tile(p, "%r_kv_pft", "%r_kv_pf");
        emit_advance_ring_stage(p, "%r_kv_pf", kv_stage_bytes, kv_ring_limit);
        p.line("add.u32 %r_kv_pft, %r_kv_pft, 16;");
        p.line("add.u32 %r_kv_ahead, %r_kv_ahead, 1;");
        p.lbl(&sk_pf_top);
        p.line("mov.u32 %r8, %r_kv_stg;");
    } else if is_ampere_plus && kv_double_buf {
        // SM 8.0+ true 2-stage cp.async pipeline: overlap KV tile j+1 copy with QK/PV MMA on tile j (`cp.async.wait_group 1`).
        p.line("setp.ge.u32 %p0, %t0, %wg_te;");
        p.line(&format!("@%p0 bra {};", kv_end));
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%t0");
        }
        p.line(&format!("and.b32 %r8, %t0, 16; shl.b32 %r8, %r8, {};", buf_shift));
        emit_load_kv_tile(p, "%t0", "%r8");
        p.line("add.u32 %r14, %t0, 16; setp.lt.u32 %p_pf, %r14, %wg_te;");
        let sk_pf0 = p.next_lbl("fatc_skpf0");
        p.line(&format!("@!%p_pf bra {};", sk_pf0));
        p.line(&format!("xor.b32 %r15, %r8, {};", 2 * smem_half_bytes));
        emit_load_kv_tile(p, "%r14", "%r15");
        p.lbl(&sk_pf0);
        p.line("@%p_pf cp.async.wait_group 1;");
        p.line("@!%p_pf cp.async.wait_group 0;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_gmem");
        }
        p.line("bar.sync 0;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t0", "%clk_t1", "%clk_bar");
        }
        p.lbl(&kv_loop);
        p.line(&format!("and.b32 %r8, %t0, 16; shl.b32 %r8, %r8, {};", buf_shift));
    } else {
        if kv_coarse_clk {
            emit_clk_pin_start_u32(p, "%clk_t0", "%t0");
        }
        p.lbl(&kv_loop);
        p.line("setp.ge.u32 %p0, %t0, %wg_te;");
        p.line(&format!("@%p0 bra {};", kv_end));
        if kv_double_buf {
            p.line(&format!("and.b32 %r8, %t0, 16; shl.b32 %r8, %r8, {};", buf_shift));
        } else {
            p.line("mov.u32 %r8, 0;");
        }

        // Phase 1: XOR-swizzled K+V tile load
        if profile_clocks && !kv_coarse_clk {
            emit_clk_pin_start_u32(p, "%clk_t0", "%t0");
        }
        emit_load_kv_tile(p, "%t0", "%r8");
        if is_ampere_plus {
            p.line("cp.async.wait_group 0;");
        }
        if profile_clocks && !kv_coarse_clk {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &kv_gmem_regs);
        }
        if single_warp_16t {
            p.line("bar.warp.sync 4294967295;");
        } else {
            p.line("bar.sync 0;");
        }
        if profile_clocks && !kv_coarse_clk {
            emit_clk_add_now(p, "%clk_t0", "%clk_t1", "%clk_bar");
        }
    }

    // Phase 2: Q @ K^T -> %s0..%s7 (d<=128: Q 100% in %qa; d=256: Q streamed 1 k_pair at a time from SMEM)
    for idx in 0..8 {
        p.line(&format!("mov.f32 %s{}, 0f00000000;", idx));
    }
    if q_in_smem {
        p.line("mov.u32 %r3, %tid.x; shr.u32 %r3, %r3, 5;");
        p.line(&format!("mul.lo.u32 %r3, %r3, {};", warp_q_bytes));
        p.line("and.b32 %r4, %r_ldmk, -16; add.u32 %r3, %r3, %r4;");
        p.line("and.b32 %r4, %r_ldmk, 7;");
    }
    p.line("and.b32 %r0, %r_ldmk, -16; add.u32 %r0, %r0, %r8; and.b32 %r1, %r_ldmk, 7;");
    if kv_smem_base > 0 {
        p.line(&format!("add.u32 %r0, %r0, {};", kv_smem_base));
    }
    if q_in_smem && !is_ampere_plus {
        let qk_loop = p.next_lbl("fatc_qkl");
        p.line("mov.u32 %r28, 0;");
        p.lbl(&qk_loop);
        if profile_clocks && !kv_coarse_clk {
            emit_clk_pin_start_u32(p, "%clk_t0", "%t0");
        }
        p.line("xor.b32 %r5, %r4, %r28; shl.b32 %r5, %r5, 4; add.u32 %r5, %r3, %r5;");
        p.line("mov.u64 %rd0, smem_dyn; cvt.u64.u32 %rd1, %r5; add.u64 %rd0, %rd0, %rd1;");
        p.line("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%qa0, %qa1, %qa2, %qa3}, [%rd0];");
        p.line("xor.b32 %r2, %r1, %r28; shl.b32 %r2, %r2, 4; add.u32 %r2, %r0, %r2;");
        p.line("mov.u64 %rd0, smem_dyn; cvt.u64.u32 %rd1, %r2; add.u64 %rd0, %rd0, %rd1;");
        p.line("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb0, %kb1, %kb2, %kb3}, [%rd0];");
        if profile_clocks && !kv_coarse_clk {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_smem", &qa_kb_regs);
        }
        p.line("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%s0, %s1, %s2, %s3}, {%qa0, %qa1}, {%kb0}, {%s0, %s1, %s2, %s3};");
        p.line("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%s4, %s5, %s6, %s7}, {%qa0, %qa1}, {%kb1}, {%s4, %s5, %s6, %s7};");
        p.line("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%s0, %s1, %s2, %s3}, {%qa2, %qa3}, {%kb2}, {%s0, %s1, %s2, %s3};");
        p.line("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%s4, %s5, %s6, %s7}, {%qa2, %qa3}, {%kb3}, {%s4, %s5, %s6, %s7};");
        if profile_clocks && !kv_coarse_clk {
            emit_clk_end_b32(p, "%clk_t0", "%clk_t1", "%clk_mma", &s_regs_all);
        }
        p.line("add.u32 %r28, %r28, 2;");
        p.line(&format!("setp.lt.u32 %p0, %r28, {};", k_pairs * 2));
        p.line(&format!("@%p0 bra {};", qk_loop));
    } else {
        for kp in 0..k_pairs {
            if profile_clocks {
                emit_clk_pin_start_u32(p, "%clk_t0", "%t0");
            }
            if q_in_smem {
                p.line(&format!("xor.b32 %r5, %r4, {}; shl.b32 %r5, %r5, 4; add.u32 %r5, %r3, %r5;", kp * 2));
                p.line("mov.u64 %rd0, smem_dyn; cvt.u64.u32 %rd1, %r5; add.u64 %rd0, %rd0, %rd1;");
                p.line("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%qa0, %qa1, %qa2, %qa3}, [%rd0];");
            }
            p.line(&format!("xor.b32 %r2, %r1, {}; shl.b32 %r2, %r2, 4; add.u32 %r2, %r0, %r2;", kp * 2));
            p.line("mov.u64 %rd0, smem_dyn; cvt.u64.u32 %rd1, %r2; add.u64 %rd0, %rd0, %rd1;");
            p.line("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb0, %kb1, %kb2, %kb3}, [%rd0];");
            if profile_clocks {
                emit_clk_end_b32(
                    p,
                    "%clk_t1",
                    "%clk_t0",
                    "%clk_smem",
                    if q_in_smem { &qa_kb_regs } else { &kb_regs },
                );
            }
            let a_k0 = if q_in_smem { 0 } else { kp * 4 };
            let a_k1 = if q_in_smem { 2 } else { kp * 4 + 2 };
            if is_ampere_plus {
                p.line(&format!(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%s0, %s1, %s2, %s3}}, {{%qa{}, %qa{}, %qa{}, %qa{}}}, {{%kb0, %kb2}}, {{%s0, %s1, %s2, %s3}};",
                    a_k0, a_k0 + 1, a_k1, a_k1 + 1
                ));
                p.line(&format!(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%s4, %s5, %s6, %s7}}, {{%qa{}, %qa{}, %qa{}, %qa{}}}, {{%kb1, %kb3}}, {{%s4, %s5, %s6, %s7}};",
                    a_k0, a_k0 + 1, a_k1, a_k1 + 1
                ));
            } else {
                p.line(&format!(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%s0, %s1, %s2, %s3}}, {{%qa{}, %qa{}}}, {{%kb0}}, {{%s0, %s1, %s2, %s3}};",
                    a_k0, a_k0 + 1
                ));
                p.line(&format!(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%s4, %s5, %s6, %s7}}, {{%qa{}, %qa{}}}, {{%kb1}}, {{%s4, %s5, %s6, %s7}};",
                    a_k0, a_k0 + 1
                ));
                p.line(&format!(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%s0, %s1, %s2, %s3}}, {{%qa{}, %qa{}}}, {{%kb2}}, {{%s0, %s1, %s2, %s3}};",
                    a_k1, a_k1 + 1
                ));
                p.line(&format!(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%s4, %s5, %s6, %s7}}, {{%qa{}, %qa{}}}, {{%kb3}}, {{%s4, %s5, %s6, %s7}};",
                    a_k1, a_k1 + 1
                ));
            }
            if profile_clocks {
                emit_clk_end_b32(p, "%clk_t0", "%clk_t1", "%clk_mma", &s_regs_all);
            }
        }
    }

    // Phase 3: Lossless FP32 online softmax (recomputes bounds cleanly without %qb0/%qb1 persistent GPRs)
    if profile_clocks && !kv_coarse_clk {
        emit_clk_pin_start_u32(p, "%clk_t0", "%t0");
    }
    p.line("mov.u32 %r14, %tid.x;");
    p.line("and.b32 %r0, %r14, 3; shl.b32 %r0, %r0, 1; add.u32 %r4, %t0, %r0;"); // %r4 = kr_base
    p.line("add.u32 %r9, %t0, 16; min.u32 %r9, %r9, %wg_te;"); // %r9 = t_end = min(t0 + 16, wg_te)
    p.line("mov.u32 %r6, 0;"); // %r6 = blk_mask bits 0..3
    let sk_blk_ld = p.next_lbl("fatc_skblk");
    p.line(&format!("@!%p_mask_blk bra {};", sk_blk_ld));
    p.line("ld.param.u64 %rd1, [p_kv_blocked_ptr];");
    for (idx, off) in [(0u32, 0u32), (1, 1), (2, 8), (3, 9)] {
        let sk_i = p.next_lbl(&format!("fatc_blki_{}", idx));
        p.line(&format!("add.u32 %r0, %r4, {}; setp.ge.u32 %p0, %r0, %r9; @%p0 bra {};", off, sk_i));
        p.line("mul.wide.u32 %rd0, %r0, 4; add.u64 %rd0, %rd1, %rd0; ld.global.nc.u32 %r1, [%rd0];");
        p.line(&format!("setp.ne.u32 %p0, %r1, 0; @%p0 or.b32 %r6, %r6, {};", 1u32 << idx));
        p.lbl(&sk_i);
    }
    p.lbl(&sk_blk_ld);

    if fine_grained {
        p.line("mov.u32 %r15, %tid.x; and.b32 %r2, %r15, 31; shr.u32 %r2, %r2, 2;");
        p.line("ld.param.u32 %r3, [p_flags];");
        p.line("mov.u32 %r5, %ctaid.y; shl.b32 %r14, %r5, 4; add.u32 %r14, %r14, %r2;"); // %r14 = row_lo
    } else {
        p.line("mov.u32 %r15, %tid.x; shr.u32 %r1, %r15, 5; and.b32 %r2, %r15, 31; shr.u32 %r2, %r2, 2;");
        p.line("ld.param.u32 %r3, [p_flags]; and.b32 %r5, %r3, 8; setp.ne.u32 %p0, %r5, 0;");
        p.line("and.b32 %r5, %r3, 4; setp.ne.u32 %p1, %r5, 0;");
        p.line("mov.u32 %r5, %ctaid.y; shl.b32 %r7, %r5, 4;");
        p.line("shl.b32 %r13, %r5, 5; and.b32 %r10, %r1, 2; shl.b32 %r10, %r10, 3; add.u32 %r13, %r13, %r10;");
        p.line("shl.b32 %r10, %r5, 6; shl.b32 %r11, %r1, 4; add.u32 %r10, %r10, %r11;");
        p.line("selp.u32 %r13, %r13, %r10, %p1; selp.u32 %r7, %r7, %r13, %p0; add.u32 %r14, %r7, %r2;"); // %r14 = row_lo
    }
    p.line("ld.param.u64 %rd1, [p_q_pos_ptr]; ld.param.u64 %rd2, [p_doc_span_ptr];");
    p.line("or.b64 %rd3, %rd1, %rd2; setp.ne.u64 %p0, %rd3, 0;");
    p.line("ld.param.u32 %r15, [p_mask_type]; setp.eq.u32 %p2, %r15, 1;"); // p_bidir
    p.line("ld.param.u32 %r5, [p_pos_offset]; ld.param.u32 %r7, [p_kv_len];");
    p.line("ld.param.f32 %f0, [p_scale];");
    let p3_slow = p.next_lbl("fatc_p3_slow");
    let p3_done = p.next_lbl("fatc_p3_done");
    p.line(&format!("@%p0 bra {};", p3_slow));

    // Branchless fast path when q_pos_ptr == 0 && doc_span_ptr == 0
    for (s_regs, p_act, is_hi_r) in [
        (["%s0", "%s1", "%s4", "%s5"], "%p_act_lo", false),
        (["%s2", "%s3", "%s6", "%s7"], "%p_act_hi", true),
    ] {
        if is_hi_r {
            p.line("add.u32 %r14, %r14, 8;");
        }
        p.line("add.u32 %r12, %r5, %r14; add.u32 %r1, %r12, 1; min.u32 %r1, %r7, %r1; selp.u32 %r11, %r7, %r1, %p2;");
        for (idx, (sr, k_off)) in [
            (0u32, (s_regs[0], 0u32)),
            (1, (s_regs[1], 1)),
            (2, (s_regs[2], 8)),
            (3, (s_regs[3], 9)),
        ] {
            p.line(&format!("add.u32 %r1, %r4, {};", k_off));
            p.line(&format!("setp.lt.u32 %p4, %r1, %r9; setp.lt.u32 %p5, %r1, %r11; and.pred %p4, %p4, %p5; and.pred %p4, %p4, {};", p_act));
            p.line(&format!("setp.ne.u32 %p5, %r1, %r12; and.b32 %r2, %r6, {}; setp.ne.u32 %p6, %r2, 0; and.pred %p5, %p5, %p6; not.pred %p5, %p5; and.pred %p4, %p4, %p5;", 1u32 << idx));
            p.line(&format!("mul.f32 %f1, {}, %f0; selp.f32 {}, %f1, {}, %p4;", sr, sr, f_neg_inf));
        }
    }
    p.line(&format!("bra {};", p3_done));

    // General path when q_pos_ptr != 0 || doc_span_ptr != 0
    p.lbl(&p3_slow);
    p.line("setp.ne.u64 %p0, %rd1, 0; setp.ne.u64 %p1, %rd2, 0;");
    p.line("setp.eq.u32 %p4, %r15, 0; setp.eq.u32 %p5, %r15, 2; or.pred %p3, %p4, %p5;");
    p.line("and.b32 %r13, %r3, 256; setp.eq.u32 %p4, %r13, 0; and.pred %p3, %p3, %p4;");
    for (suffix, s_regs, p_act, is_hi_r) in [
        ("lo", ["%s0", "%s1", "%s4", "%s5"], "%p_act_lo", false),
        ("hi", ["%s2", "%s3", "%s6", "%s7"], "%p_act_hi", true),
    ] {
        let sk_r = p.next_lbl(&format!("fatc_p3skr_{}", suffix));
        let sk_q = p.next_lbl(&format!("fatc_p3skq_{}", suffix));
        let dn_q = p.next_lbl(&format!("fatc_p3dnq_{}", suffix));
        let sk_d = p.next_lbl(&format!("fatc_p3skd_{}", suffix));
        let dn_d = p.next_lbl(&format!("fatc_p3dnd_{}", suffix));
        let dn_r = p.next_lbl(&format!("fatc_p3dnr_{}", suffix));
        if is_hi_r {
            p.line("add.u32 %r14, %r14, 8;");
        }
        p.line(&format!("@!{} bra {};", p_act, sk_r));
        p.line(&format!("@!%p0 bra {};", sk_q));
        p.line("mul.wide.u32 %rd3, %r14, 4; add.u64 %rd3, %rd1, %rd3; ld.global.nc.u32 %r1, [%rd3]; add.u32 %r12, %r5, %r1;");
        p.line(&format!("bra {};", dn_q));
        p.lbl(&sk_q);
        p.line("add.u32 %r12, %r5, %r14;");
        p.lbl(&dn_q);
        p.line(&format!("@!%p1 bra {};", sk_d));
        p.line("mul.wide.u32 %rd3, %r14, 8; add.u64 %rd3, %rd2, %rd3; ld.global.nc.v2.u32 {%r10, %r11}, [%rd3]; min.u32 %r11, %r11, %r7;");
        p.line(&format!("selp.u32 %r12, %r14, %r12, %p3; bra {};", dn_d));
        p.lbl(&sk_d);
        p.line("mov.u32 %r10, 0; mov.u32 %r11, %r7;");
        p.lbl(&dn_d);
        p.line("add.u32 %r1, %r12, 1; min.u32 %r1, %r11, %r1; selp.u32 %r11, %r11, %r1, %p2;");
        for (idx, (sr, k_off)) in [
            (0u32, (s_regs[0], 0u32)),
            (1, (s_regs[1], 1)),
            (2, (s_regs[2], 8)),
            (3, (s_regs[3], 9)),
        ] {
            p.line(&format!("add.u32 %r1, %r4, {};", k_off));
            p.line("setp.lt.u32 %p4, %r1, %r9; setp.ge.u32 %p5, %r1, %r10; and.pred %p4, %p4, %p5;");
            p.line("setp.lt.u32 %p5, %r1, %r11; and.pred %p4, %p4, %p5;");
            p.line(&format!("setp.ne.u32 %p5, %r1, %r12; and.b32 %r2, %r6, {}; setp.ne.u32 %p6, %r2, 0; and.pred %p5, %p5, %p6; not.pred %p5, %p5; and.pred %p4, %p4, %p5;", 1u32 << idx));
            p.line(&format!("mul.f32 %f1, {}, %f0; selp.f32 {}, %f1, {}, %p4;", sr, sr, f_neg_inf));
        }
        p.line(&format!("bra {};", dn_r));
        p.lbl(&sk_r);
        for sr in s_regs {
            p.line(&format!("mov.f32 {}, {};", sr, f_neg_inf));
        }
        p.lbl(&dn_r);
    }
    p.lbl(&p3_done);

    for (s_regs, p_act, mi_reg, li_reg, pa_k0, pa_k8, o_off) in [
        (["%s0", "%s1", "%s4", "%s5"], "%p_act_lo", "%mi_lo", "%li_lo", "%pa0", "%pa2", 0usize),
        (["%s2", "%s3", "%s6", "%s7"], "%p_act_hi", "%mi_hi", "%li_hi", "%pa1", "%pa3", 2usize),
    ] {
        p.line(&format!("max.f32 %f1, {}, {}; max.f32 %f2, {}, {}; max.f32 %f1, %f1, %f2;", s_regs[0], s_regs[1], s_regs[2], s_regs[3]));
        p.emit_warp_reduce_f32("%f1", "%f2", "max.f32", 2);
        p.line(&format!("setp.gt.f32 %p0, %f1, {}; and.pred %p0, %p0, {};", f_neg_gate, p_act));
        p.line(&format!("max.f32 %f2, {}, %f1; selp.f32 %f2, %f2, {}, %p0;", mi_reg, mi_reg)); // %f2 = m_new
        p.line(&format!("sub.f32 %f3, {}, %f2; mul.f32 %f3, %f3, {}; ex2.approx.f32 %f3, %f3;", mi_reg, f_log2e));
        p.line(&format!("setp.gt.f32 %p1, {}, 0f00000000; selp.f32 %f3, %f3, 0f00000000, %p1;", li_reg));
        p.line("selp.f32 %f3, %f3, 0f3F800000, %p0;"); // %f3 = rescale
        p.line(&format!("mul.f32 {}, {}, %f3;", li_reg, li_reg));
        for dt in 0..d_slices as usize {
            p.line(&format!("mul.f32 %o{}, %o{}, %f3;", dt * 4 + o_off, dt * 4 + o_off));
            p.line(&format!("mul.f32 %o{}, %o{}, %f3;", dt * 4 + o_off + 1, dt * 4 + o_off + 1));
        }

        p.line("mov.f32 %f4, 0f00000000;");
        for (sa, sb, pa_dst) in [
            (s_regs[0], s_regs[1], pa_k0),
            (s_regs[2], s_regs[3], pa_k8),
        ] {
            for (elem_idx, sr) in [(0usize, sa), (1usize, sb)] {
                p.line(&format!(
                    "setp.gt.f32 %p1, {}, {}; and.pred %p1, %p1, %p0; sub.f32 %f3, {}, %f2; mul.f32 %f3, %f3, {}; ex2.approx.f32 %f3, %f3; selp.f32 %f1, %f3, 0f00000000, %p1;",
                    sr, f_neg_gate, sr, f_log2e
                ));
                p.line("add.f32 %f4, %f4, %f1;");
                p.line(&format!("cvt.rn.f16.f32 %h{}, %f1;", elem_idx));
            }
            p.line(&format!("mov.b32 {}, {{%h0, %h1}};", pa_dst));
        }
        p.emit_warp_reduce_f32("%f4", "%f1", "add.f32", 2);
        p.line(&format!("add.f32 {}, {}, %f4; mov.f32 {}, %f2;", li_reg, li_reg, mi_reg));
    }
    if profile_clocks && !kv_coarse_clk {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_alu", &pa_regs);
    }

    // Phase 4: P @ V -> %o
    p.line(&format!("and.b32 %r0, %r_ldmk, -16; add.u32 %r0, %r0, %r8; add.u32 %r0, %r0, {}; and.b32 %r1, %r_ldmk, 7;", smem_half_bytes + kv_smem_base));
    for dp in 0..k_pairs {
        if profile_clocks && !kv_coarse_clk {
            emit_clk_pin_start_u32(p, "%clk_t0", "%t0");
        }
        p.line(&format!("xor.b32 %r2, %r1, {}; shl.b32 %r2, %r2, 4; add.u32 %r2, %r0, %r2;", dp * 2));
        p.line("mov.u64 %rd0, smem_dyn; cvt.u64.u32 %rd1, %r2; add.u64 %rd0, %rd0, %rd1;");
        p.line("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%kb0, %kb1, %kb2, %kb3}, [%rd0];");
        if profile_clocks && !kv_coarse_clk {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_smem", &kb_regs);
        }
        let o0 = (dp * 2) * 4;
        let o1 = (dp * 2 + 1) * 4;
        if is_ampere_plus {
            p.line(&format!(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%o{}, %o{}, %o{}, %o{}}}, {{%pa0, %pa1, %pa2, %pa3}}, {{%kb0, %kb1}}, {{%o{}, %o{}, %o{}, %o{}}};",
                o0, o0 + 1, o0 + 2, o0 + 3, o0, o0 + 1, o0 + 2, o0 + 3
            ));
            p.line(&format!(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%o{}, %o{}, %o{}, %o{}}}, {{%pa0, %pa1, %pa2, %pa3}}, {{%kb2, %kb3}}, {{%o{}, %o{}, %o{}, %o{}}};",
                o1, o1 + 1, o1 + 2, o1 + 3, o1, o1 + 1, o1 + 2, o1 + 3
            ));
        } else {
            p.line(&format!(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%o{}, %o{}, %o{}, %o{}}}, {{%pa0, %pa1}}, {{%kb0}}, {{%o{}, %o{}, %o{}, %o{}}};",
                o0, o0 + 1, o0 + 2, o0 + 3, o0, o0 + 1, o0 + 2, o0 + 3
            ));
            p.line(&format!(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%o{}, %o{}, %o{}, %o{}}}, {{%pa2, %pa3}}, {{%kb1}}, {{%o{}, %o{}, %o{}, %o{}}};",
                o0, o0 + 1, o0 + 2, o0 + 3, o0, o0 + 1, o0 + 2, o0 + 3
            ));
            p.line(&format!(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%o{}, %o{}, %o{}, %o{}}}, {{%pa0, %pa1}}, {{%kb2}}, {{%o{}, %o{}, %o{}, %o{}}};",
                o1, o1 + 1, o1 + 2, o1 + 3, o1, o1 + 1, o1 + 2, o1 + 3
            ));
            p.line(&format!(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%o{}, %o{}, %o{}, %o{}}}, {{%pa2, %pa3}}, {{%kb3}}, {{%o{}, %o{}, %o{}, %o{}}};",
                o1, o1 + 1, o1 + 2, o1 + 3, o1, o1 + 1, o1 + 2, o1 + 3
            ));
        }
        if profile_clocks && !kv_coarse_clk {
            let o_regs: Vec<String> = (o0..(o1 + 4)).map(|i| format!("%o{}", i)).collect();
            emit_clk_end_b32(p, "%clk_t0", "%clk_t1", "%clk_mma", &o_regs);
        }
    }

    p.line("add.u32 %t0, %t0, 16;");
    if kv_multi_stage {
        p.line("setp.ge.u32 %p0, %t0, %wg_te;");
        p.line(&format!("@%p0 bra {};", kv_end));
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%t0");
        }
        emit_advance_ring_stage(p, "%r_kv_stg", kv_stage_bytes, kv_ring_limit);
        p.line("sub.u32 %r_kv_ahead, %r_kv_ahead, 1;");
        emit_wait_group_dyn(p, "%r_kv_ahead", kv_stages - 2);
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_gmem");
        }
        p.line("bar.sync 0;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t0", "%clk_t1", "%clk_bar");
        }
    } else if is_ampere_plus && kv_double_buf {
        p.line("setp.ge.u32 %p0, %t0, %wg_te;");
        p.line(&format!("@%p0 bra {};", kv_end));
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%t0");
        }
        p.line("bar.sync 0;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
        }
        p.line("add.u32 %r14, %t0, 16; setp.lt.u32 %p_pf, %r14, %wg_te;");
        let sk_pf1 = p.next_lbl("fatc_skpf1");
        p.line(&format!("@!%p_pf bra {};", sk_pf1));
        p.line(&format!("and.b32 %r8, %t0, 16; shl.b32 %r8, %r8, {};", buf_shift));
        p.line(&format!("xor.b32 %r15, %r8, {};", 2 * smem_half_bytes));
        emit_load_kv_tile(p, "%r14", "%r15");
        p.lbl(&sk_pf1);
        p.line("@%p_pf cp.async.wait_group 1;");
        p.line("@!%p_pf cp.async.wait_group 0;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t0", "%clk_t1", "%clk_gmem");
        }
        p.line("bar.sync 0;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
        }
    } else if !kv_double_buf {
        // 1-stage SMEM (d=256 on SM 7.5, or 1w d=128): synchronize CTA before next tile overwrites KV SMEM.
        p.line("setp.lt.u32 %p0, %t0, %wg_te;");
        if single_warp_16t {
            p.line("@%p0 bar.warp.sync 4294967295;");
        } else {
            p.line("@%p0 bar.sync 0;");
        }
    }
    p.line(&format!("bra {};", kv_loop));
    p.lbl(&kv_end);
    if kv_coarse_clk {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_mma", &["%mi_lo".to_string()]);
    }

    // Epilogue: reload params & recompute thread coordinates cleanly
    p.line("ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_Hq]; ld.param.u32 %r12, [p_Hkv];");
    p.line("ld.param.u32 %r13, [p_flags]; ld.param.u64 %rd6, [p_out_ptr];");
    p.line("mov.u32 %r22, %tid.x;");
    p.line("shr.u32 %r14, %r22, 5;"); // warp_id
    p.line("and.b32 %r15, %r22, 31;"); // lane
    p.line("shr.u32 %r16, %r15, 2;"); // grp_id
    p.line("and.b32 %r17, %r15, 3;"); // t_in_grp
    p.line("mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ctaid.y;");
    if cta_warps == 1 {
        p.line("mov.u32 %r18, %r0; shl.b32 %r19, %r1, 4;"); // h=%r18, tok_base=%r19
    } else if cta_warps == 2 {
        p.line("mad.lo.u32 %r18, %r0, 2, %r14; shl.b32 %r19, %r1, 4;"); // h=%r18, tok_base=%r19
    } else {
        p.line("div.u32 %r2, %r11, %r12;"); // gqa_ratio
        p.line("and.b32 %r3, %r13, 8; setp.ne.u32 %p0, %r3, 0;");
        p.line("and.b32 %r3, %r13, 4; setp.ne.u32 %p1, %r3, 0;");
        let em2 = p.next_lbl("fatc_em2");
        let em0 = p.next_lbl("fatc_em0");
        let emdn = p.next_lbl("fatc_emdn");
        p.line(&format!("@!%p0 bra {};", em2));
        p.line("mad.lo.u32 %r18, %r0, 4, %r14; shl.b32 %r19, %r1, 4;"); // h=%r18, tok_base=%r19
        p.line(&format!("bra {};", emdn));
        p.lbl(&em2);
        p.line(&format!("@!%p1 bra {};", em0));
        p.line("and.b32 %r3, %r14, 1; mad.lo.u32 %r18, %r0, 2, %r3; shl.b32 %r3, %r1, 5; shr.u32 %r4, %r14, 1; shl.b32 %r4, %r4, 4; add.u32 %r19, %r3, %r4;");
        p.line(&format!("bra {};", emdn));
        p.lbl(&em0);
        p.line("mov.u32 %r18, %r0; shl.b32 %r3, %r1, 6; shl.b32 %r4, %r14, 4; add.u32 %r19, %r3, %r4;");
        p.lbl(&emdn);
    }
    p.line("add.u32 %r20, %r19, %r16; add.u32 %r21, %r20, 8;"); // row_lo=%r20, row_hi=%r21
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%r11");
    }

    // Normalize O by inv_l_lo (%f0) and inv_l_hi (%f1) from direct %li_lo / %li_hi
    p.line("setp.gt.f32 %p0, %li_lo, 0f00000000; div.rn.f32 %f0, 0f3F800000, %li_lo; selp.f32 %f0, %f0, 0f00000000, %p0;");
    p.line("setp.gt.f32 %p0, %li_hi, 0f00000000; div.rn.f32 %f1, 0f3F800000, %li_hi; selp.f32 %f1, %f1, 0f00000000, %p0;");
    for dt in 0..d_slices as usize {
        p.line(&format!("mul.f32 %o{}, %o{}, %f0; mul.f32 %o{}, %o{}, %f0;", dt * 4, dt * 4, dt * 4 + 1, dt * 4 + 1));
        p.line(&format!("mul.f32 %o{}, %o{}, %f1; mul.f32 %o{}, %o{}, %f1;", dt * 4 + 2, dt * 4 + 2, dt * 4 + 3, dt * 4 + 3));
    }
    if head_dim % 128 == 0 {
        let sk_fatc_fwht = p.next_lbl("fatc_skfw");
        p.line("and.b32 %r0, %r13, 128; setp.ne.u32 %p0, %r0, 0;");
        p.line(&format!("@!%p0 bra {};", sk_fatc_fwht));
        let n_fwht_grps = (head_dim / 128) as usize;
        for fw_g in 0..n_fwht_grps {
            let dt_base = fw_g * 16;
            for o_off in [0usize, 2usize] {
                for dt_local in 0..16usize {
                    let dt = dt_base + dt_local;
                    let a = format!("%o{}", dt * 4 + o_off);
                    let b = format!("%o{}", dt * 4 + o_off + 1);
                    p.line(&format!("add.f32 %f0, {}, {}; sub.f32 {}, {}, {}; mov.f32 {}, %f0;", a, b, b, a, b, a));
                }
                for step in [1usize, 2, 4, 8] {
                    for dt_local in 0..16usize {
                        if (dt_local & step) == 0 {
                            let dt = dt_base + dt_local;
                            let dt2 = dt_base + (dt_local ^ step);
                            for s in 0..2usize {
                                let a = format!("%o{}", dt * 4 + o_off + s);
                                let b = format!("%o{}", dt2 * 4 + o_off + s);
                                p.line(&format!("add.f32 %f0, {}, {}; sub.f32 {}, {}, {}; mov.f32 {}, %f0;", a, b, b, a, b, a));
                            }
                        }
                    }
                }
                for mask in [1u32, 2] {
                    p.line(&format!("and.b32 %r0, %r17, {}; setp.eq.u32 %p0, %r0, 0;", mask));
                    for dt_local in 0..16usize {
                        let dt = dt_base + dt_local;
                        for s in 0..2usize {
                            let r = format!("%o{}", dt * 4 + o_off + s);
                            p.line(&format!("shfl.sync.bfly.b32 %f0, {}, {}, 31, 4294967295;", r, mask));
                            p.line(&format!("add.f32 %f1, {}, %f0; sub.f32 %f2, %f0, {}; selp.f32 {}, %f1, %f2, %p0;", r, r, r));
                        }
                    }
                }
                for dt_local in 0..16usize {
                    let dt = dt_base + dt_local;
                    for s in 0..2usize {
                        let r = format!("%o{}", dt * 4 + o_off + s);
                        p.line(&format!("mul.f32 {}, {}, 0f3DB504F3;", r, r));
                    }
                }
            }
        }
        p.lbl(&sk_fatc_fwht);
    }

    // Epilogue flags: %p0=i8_g128, %p1=wf16, %p2=wf32
    p.line(&format!("setp.eq.u32 %p0, {}, 0;", head_dim & 127));
    p.line("and.b32 %r0, %r13, 64; setp.ne.u32 %p3, %r0, 0; and.pred %p0, %p0, %p3;"); // p_wi8_g128
    p.line("and.b32 %r0, %r13, 16; setp.ne.u32 %p1, %r0, 0; not.pred %p3, %p0; and.pred %p1, %p1, %p3;");
    p.line("and.b32 %r0, %r13, 1; setp.ne.u32 %p2, %r0, 0; and.b32 %r0, %r13, 83; setp.eq.u32 %p4, %r0, 0;");
    p.line("or.pred %p2, %p2, %p4; and.pred %p2, %p2, %p3;");

    let ep_not_i8 = p.next_lbl("fatc_ep_ni8");
    p.line(&format!("@!%p0 bra {};", ep_not_i8));
    if head_dim % 128 == 0 {
        let n_i8_grps = (head_dim / 128) as usize;
        if single_warp_16t {
            p.line("bar.warp.sync 4294967295;");
        } else {
            p.line("bar.sync 0;"); // Ensure all warps have finished reading V/Q from smem_dyn before reusing it
        }
        for grp in 0..n_i8_grps {
            let dt_base = grp * 16;
            p.line(&format!("mul.lo.u32 %r0, %r11, {};", head_dim));
            p.line("mul.wide.u32 %rd0, %r10, %r0; add.u64 %rd0, %rd0, 255; and.b64 %rd0, %rd0, -256; add.u64 %rd1, %rd6, %rd0;"); // scales base = %rd1
            p.line(&format!("mul.lo.u32 %r2, %r11, {};", n_i8_grps)); // n_k_groups = Hq * (head_dim / 128)

            for (p_act, row_r, o_off, sc_tag) in [
                ("%p_act_lo", "%r20", 0usize, "lo"),
                ("%p_act_hi", "%r21", 2usize, "hi"),
            ] {
                p.line("mov.f32 %f0, 0f00000000;");
                for dt_local in 0..16usize {
                    let dt = dt_base + dt_local;
                    p.line(&format!("abs.f32 %f1, %o{}; max.f32 %f0, %f0, %f1; abs.f32 %f1, %o{}; max.f32 %f0, %f0, %f1;", dt * 4 + o_off, dt * 4 + o_off + 1));
                }
                p.emit_warp_reduce_f32("%f0", "%f1", "max.f32", 2);
                p.line("div.rn.f32 %f2, %f0, 0f42FE0000;");
                p.line("setp.gt.f32 %p3, %f0, 0f00000000; div.rn.f32 %f3, 0f42FE0000, %f0; selp.f32 %f3, %f3, 0f00000000, %p3;");
                let sk_sc = p.next_lbl(&format!("fatc_sksc_{}_{}", grp, sc_tag));
                p.line("setp.eq.u32 %p3, %r17, 0;");
                p.line(&format!("and.pred %p3, %p3, {}; @!%p3 bra {};", p_act, sk_sc));
                p.line(&format!("mad.lo.u32 %r1, %r18, {}, {};", n_i8_grps, grp)); // g_idx = h * n_g + grp
                p.line(&format!("mad.lo.u32 %r1, {}, %r2, %r1; mul.wide.u32 %rd0, %r1, 4; add.u64 %rd0, %rd1, %rd0; st.global.f32 [%rd0], %f2;", row_r));
                p.lbl(&sk_sc);
                p.line(&format!("mov.f32 {}, %f3;", if sc_tag == "lo" { "%f4" } else { "%f5" }));
            }

            p.line("mov.u64 %rd0, smem_dyn; mul.lo.u32 %r0, %r14, 2048; cvt.u64.u32 %rd2, %r0; add.u64 %rd1, %rd0, %rd2;");
            p.line("and.b32 %r0, %r17, 1; setp.ne.u32 %p3, %r0, 0; selp.u32 %r6, 12918, 21520, %p3;");
            p.line("shl.b32 %r7, %r0, 3; and.b32 %r1, %r17, 2; shl.b32 %r1, %r1, 1; or.b32 %r7, %r7, %r1;");
            p.line("shl.b32 %r8, %r16, 7; add.u32 %r8, %r8, %r7;");
            p.line("shl.b32 %r9, %r16, 4;");
            for c in 0..8usize {
                let dt_e = dt_base + c * 2;
                let dt_o = dt_e + 1;
                p.line(&format!("mul.f32 %f0, %o{}, %f4;", dt_e * 4));
                p.emit_round_i8("%rs0", "%f0", "%f1", "%f2", "%p3");
                p.line(&format!("mul.f32 %f0, %o{}, %f4;", dt_e * 4 + 1));
                p.emit_round_i8("%rs1", "%f0", "%f1", "%f2", "%p3");
                p.line("and.b32 %r3, %rs0, 255; bfi.b32 %r3, %rs1, %r3, 8, 8;");
                p.line(&format!("mul.f32 %f0, %o{}, %f4;", dt_o * 4));
                p.emit_round_i8("%rs0", "%f0", "%f1", "%f2", "%p3");
                p.line(&format!("mul.f32 %f0, %o{}, %f4;", dt_o * 4 + 1));
                p.emit_round_i8("%rs1", "%f0", "%f1", "%f2", "%p3");
                p.line("bfi.b32 %r3, %rs0, %r3, 16, 8; bfi.b32 %r3, %rs1, %r3, 24, 8;");
                p.line("shfl.sync.bfly.b32 %r4, %r3, 1, 31, 4294967295;");
                p.line("prmt.b32 %r3, %r3, %r4, %r6;");

                p.line(&format!("mul.f32 %f0, %o{}, %f5;", dt_e * 4 + 2));
                p.emit_round_i8("%rs0", "%f0", "%f1", "%f2", "%p3");
                p.line(&format!("mul.f32 %f0, %o{}, %f5;", dt_e * 4 + 3));
                p.emit_round_i8("%rs1", "%f0", "%f1", "%f2", "%p3");
                p.line("and.b32 %r5, %rs0, 255; bfi.b32 %r5, %rs1, %r5, 8, 8;");
                p.line(&format!("mul.f32 %f0, %o{}, %f5;", dt_o * 4 + 2));
                p.emit_round_i8("%rs0", "%f0", "%f1", "%f2", "%p3");
                p.line(&format!("mul.f32 %f0, %o{}, %f5;", dt_o * 4 + 3));
                p.emit_round_i8("%rs1", "%f0", "%f1", "%f2", "%p3");
                p.line("bfi.b32 %r5, %rs0, %r5, 16, 8; bfi.b32 %r5, %rs1, %r5, 24, 8;");
                p.line("shfl.sync.bfly.b32 %r4, %r5, 1, 31, 4294967295;");
                p.line("prmt.b32 %r5, %r5, %r4, %r6;");

                p.line(&format!("xor.b32 %r4, %r9, {}; add.u32 %r4, %r4, %r8; cvt.u64.u32 %rd2, %r4; add.u64 %rd2, %rd1, %rd2;", c * 16));
                p.line("st.shared.u32 [%rd2], %r3;");
                p.line("st.shared.u32 [%rd2+1024], %r5;");
            }
            p.line("bar.warp.sync 4294967295;");
            p.line("setp.lt.u32 %p3, %r18, %r11;");
            for it in 0..4u32 {
                p.line(&format!("add.u32 %r0, %r15, {};", it * 32));
                p.line("shr.u32 %r1, %r0, 3; and.b32 %r2, %r0, 7;");
                p.line("add.u32 %r3, %r19, %r1;");
                let sk_st = p.next_lbl(&format!("fatc_skst_{}_{}", grp, it));
                p.line(&format!("setp.lt.u32 %p4, %r3, %r10; and.pred %p4, %p4, %p3; @!%p4 bra {};", sk_st));
                p.line("and.b32 %r4, %r1, 7; xor.b32 %r4, %r4, %r2; shl.b32 %r4, %r4, 4;");
                p.line("shl.b32 %r5, %r1, 7; add.u32 %r4, %r5, %r4; cvt.u64.u32 %rd0, %r4; add.u64 %rd0, %rd1, %rd0;");
                p.line("ld.shared.v4.u32 {%r5, %r6, %r7, %r8}, [%rd0];");
                p.line("shl.b32 %r2, %r2, 4;");
                p.line(&format!("mad.lo.u32 %r9, %r3, %r11, %r18; mul.wide.u32 %rd4, %r9, {}; add.u64 %rd4, %rd4, {}; cvt.u64.u32 %rd5, %r2; add.u64 %rd4, %rd4, %rd5; add.u64 %rd4, %rd6, %rd4;", head_dim, grp * 128));
                p.line("st.global.v4.u32 [%rd4], {%r5, %r6, %r7, %r8};");
                p.lbl(&sk_st);
            }
            if grp + 1 < n_i8_grps {
                p.line("bar.warp.sync 4294967295;");
            }
        }
    }
    let ep_done_lbl = p.next_lbl("fatc_ep_done");
    p.line(&format!("bra {};", ep_done_lbl));

    p.lbl(&ep_not_i8);
    p.line("shl.b32 %r0, %r17, 1;");
    for (p_act, row_r, o_off, tag) in [
        ("%p_act_lo", "%r20", 0usize, "lo"),
        ("%p_act_hi", "%r21", 2usize, "hi"),
    ] {
        let sk_r = p.next_lbl(&format!("fatc_ep_skr_{}", tag));
        let sk_f32 = p.next_lbl(&format!("fatc_ep_sk32_{}", tag));
        let sk_f16 = p.next_lbl(&format!("fatc_ep_sk16_{}", tag));
        p.line(&format!("@!{} bra {};", p_act, sk_r));
        p.line(&format!("mad.lo.u32 %r1, {}, %r11, %r18; mul.wide.u32 %rd0, %r1, {}; cvt.u64.u32 %rd1, %r0; add.u64 %rd0, %rd0, %rd1;", row_r, head_dim));
        p.line("shl.b64 %rd2, %rd0, 2; add.u64 %rd2, %rd6, %rd2;");
        p.line("shl.b64 %rd3, %rd0, 1; add.u64 %rd3, %rd6, %rd3;");

        p.line(&format!("@!%p2 bra {};", sk_f32));
        for dt in 0..d_slices as usize {
            p.line(&format!("st.global.v2.f32 [%rd2+{}], {{%o{}, %o{}}};", dt * 32, dt * 4 + o_off, dt * 4 + o_off + 1));
        }
        p.lbl(&sk_f32);

        p.line(&format!("@!%p1 bra {};", sk_f16));
        for dt in 0..d_slices as usize {
            p.line(&format!("min.f32 %f0, %o{}, 0f477FE000; max.f32 %f0, %f0, 0fC77FE000;", dt * 4 + o_off));
            p.line(&format!("min.f32 %f1, %o{}, 0f477FE000; max.f32 %f1, %f1, 0fC77FE000;", dt * 4 + o_off + 1));
            p.line("cvt.rn.f16.f32 %h0, %f0; cvt.rn.f16.f32 %h1, %f1; mov.b32 %r2, {%h0, %h1};");
            p.line(&format!("st.global.u32 [%rd3+{}], %r2;", dt * 16));
        }
        p.lbl(&sk_f16);
        p.lbl(&sk_r);
    }

    p.lbl(&ep_done_lbl);
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
        emit_clk_flush(p, 3);
    }
    p.lbl(&exit_lbl);
    p.line("ret;");
    p.raw("}\n");
}

/// Emits `flash_attn_gqa_tc_d128_smem` (register-diet d=128 FA: SMEM-backed per-row bounds + 2-stage KV to keep register count <= 128).
pub(super) fn emit_flash_attn_gqa_tc_d128_smem(
    p: &mut PtxBuf,
    arch: &CudaArchProfile,
    profile_clocks: bool,
) {
    let head_dim = 128u32;
    let cta_warps = 4u32;
    let is_ampere_plus = arch.is_ampere_plus();
    let d_slices = 16u32;
    let k_pairs = 8u32;
    let row_bytes = 256u32;
    let q_row_bytes = 128u32;
    let smem_half_bytes = 4096u32;
    let buf_shift = 9u32; // (t0 & 16) << 9 = 0 or 8192
    let warp_q_bytes = 2048u32;
    let kv_v4_iters = 2u32; // (16 * 128 / 8) / 128
    let v4_per_row_mask = 15u32;
    let v4_row_shift = 4u32;
    let q_cb_iters = 4u32;

    let f_neg_inf = format!("0f{:08X}", (-1e38f32).to_bits());
    let f_neg_gate = format!("0f{:08X}", (-1e29f32).to_bits());
    let f_log2e = format!("0f{:08X}", std::f32::consts::LOG2_E.to_bits());

    p.raw(".visible .entry flash_attn_gqa_tc_d128_smem(");
    p.raw("    .param .u64 p_q_ptr,");
    p.raw("    .param .u64 p_k_hm_ptr,");
    p.raw("    .param .u64 p_v_hm_ptr,");
    p.raw("    .param .u64 p_out_ptr,");
    p.raw("    .param .u64 p_q_pos_ptr,");
    p.raw("    .param .u64 p_kv_blocked_ptr,");
    p.raw("    .param .u64 p_doc_span_ptr,");
    p.raw("    .param .u32 p_M,");
    p.raw("    .param .u32 p_kv_len,");
    p.raw("    .param .u32 p_kv_stride,");
    p.raw("    .param .u32 p_Hq,");
    p.raw("    .param .u32 p_Hkv,");
    p.raw("    .param .u32 p_head_dim,");
    p.raw("    .param .u32 p_pos_offset,");
    p.raw("    .param .u32 p_mask_type,");
    p.raw("    .param .f32 p_scale,");
    if profile_clocks {
        p.raw("    .param .u32 p_flags,");
        p.raw("    .param .u64 p_clock_prof_ptr");
    } else {
        p.raw("    .param .u32 p_flags");
    }
    p.raw(")");
    if !profile_clocks {
        p.raw(".maxnreg 128");
    }
    p.raw("{");
    // Static SMEM (25368 B total <= 25600 B for 4 CTAs/SM on SM 8.9):
    // 2-stage KV (16 KiB) + persistent Q_hi half (8 KiB) + per-row bounds/scalar/kv_blocked mask cache (792 B).
    p.line(".shared .align 16 .b8 smem_fa[16384];");
    p.line(".shared .align 16 .b8 smem_qhi[8192];");
    p.line(".shared .align 4 .u32 smem_bnds[198];");
    p.line(".reg .pred %p<8>, %p_ep_lo, %p_ep_hi;");
    p.line(".reg .u32 %t0;");
    if profile_clocks {
        p.line(".reg .u32 %ltid;");
    }
    p.line(".reg .u32 %r<31>;");
    p.line(".reg .s32 %rs<2>;");
    p.line(".reg .b16 %h<4>;");
    p.line(".reg .b32 %qa<16>, %pa<4>, %kb<4>;");
    p.line(".reg .f32 %mi_lo, %mi_hi, %li_lo, %li_hi, %o<64>, %s<8>, %f<6>;");
    p.line(".reg .u64 %rd<7>;");
    if profile_clocks {
        emit_clk_decls(p);
    }

    let exit_lbl = p.next_lbl("fa4_exit");
    if profile_clocks {
        p.line("mov.u32 %ltid, %tid.x;");
    }
    p.line("mov.u32 %r0, %tid.x;");
    p.line("shr.u32 %r18, %r0, 5;"); // warp_id
    p.line("and.b32 %r19, %r0, 31;"); // lane
    p.line("shr.u32 %r20, %r19, 2;"); // grp_id
    p.line("mov.u32 %r26, %ctaid.x; mov.u32 %r27, %ctaid.y;");
    p.line("ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_kv_len]; ld.param.u32 %r12, [p_Hq]; ld.param.u32 %r13, [p_Hkv];");
    p.line("ld.param.u32 %r14, [p_flags]; ld.param.u32 %r15, [p_pos_offset]; ld.param.u32 %r16, [p_mask_type]; ld.param.u32 %r17, [p_kv_stride];");

    p.line("div.u32 %r0, %r12, %r13;"); // gqa_ratio
    p.line("and.b32 %r1, %r14, 8; setp.ne.u32 %p0, %r1, 0;");
    p.line("and.b32 %r1, %r14, 4; setp.ne.u32 %p1, %r1, 0;");
    let m2 = p.next_lbl("fa4_m2");
    let m0 = p.next_lbl("fa4_m0");
    let mdn = p.next_lbl("fa4_mdn");
    p.line(&format!("@!%p0 bra {};", m2));
    p.line("mov.u32 %r22, %r26; mad.lo.u32 %r21, %r22, 4, %r18; shl.b32 %r23, %r27, 4;");
    p.line("setp.ge.u32 %p2, %r22, %r13; setp.ge.u32 %p3, %r23, %r10; or.pred %p2, %p2, %p3;");
    p.line(&format!("@%p2 bra {}; bra {};", exit_lbl, mdn));

    p.lbl(&m2);
    p.line(&format!("@!%p1 bra {};", m0));
    p.line("mov.u32 %r22, %r26; and.b32 %r2, %r18, 1; mad.lo.u32 %r21, %r22, 2, %r2;");
    p.line("shl.b32 %r3, %r27, 5; shr.u32 %r4, %r18, 1; shl.b32 %r4, %r4, 4; add.u32 %r23, %r3, %r4;");
    p.line("setp.ge.u32 %p2, %r22, %r13; setp.ge.u32 %p3, %r3, %r10; or.pred %p2, %p2, %p3;");
    p.line(&format!("@%p2 bra {}; bra {};", exit_lbl, mdn));

    p.lbl(&m0);
    p.line("mov.u32 %r21, %r26; div.u32 %r22, %r21, %r0; shl.b32 %r3, %r27, 6; shl.b32 %r4, %r18, 4; add.u32 %r23, %r3, %r4;");
    p.line("setp.ge.u32 %p2, %r21, %r12; setp.ge.u32 %p3, %r3, %r10; or.pred %p2, %p2, %p3;");
    p.line(&format!("@%p2 bra {};", exit_lbl));

    p.lbl(&mdn);
    if profile_clocks {
        emit_clk_init(p);
    }

    // Cache CTA-uniform kv_h*kv_stride, has_blk_mask, and p_scale in smem_bnds[192..195].
    p.line("ld.param.u64 %rd0, [p_kv_blocked_ptr]; ld.param.u64 %rd1, [p_q_pos_ptr]; ld.param.u64 %rd2, [p_doc_span_ptr];");
    p.line("setp.ne.u64 %p0, %rd0, 0; setp.eq.u32 %p1, %r16, 2; and.pred %p5, %p0, %p1;"); // has_blk_mask
    p.line("mov.u32 %r0, %tid.x; setp.eq.u32 %p0, %r0, 0;");
    let sk_s0 = p.next_lbl("fa4_sks0");
    p.line(&format!("@!%p0 bra {};", sk_s0));
    p.line("mov.u64 %rd5, smem_bnds;");
    p.line("mul.lo.u32 %r1, %r22, %r17; st.shared.u32 [%rd5+768], %r1;");
    p.line("selp.u32 %r2, 1, 0, %p5; st.shared.u32 [%rd5+772], %r2;");
    p.line("ld.param.f32 %f0, [p_scale]; st.shared.f32 [%rd5+780], %f0;");
    p.line("st.shared.u32 [%rd5+784], 0; st.shared.u32 [%rd5+788], 0;");
    p.lbl(&sk_s0);

    // Per-row bounds into smem_bnds[(tid.x >> 2) * 24 + {0..20}] and CTA wg_ts/wg_te reduction.
    p.line("add.u32 %r24, %r23, %r20; add.u32 %r25, %r24, 8;"); // row_lo=%r24, row_hi=%r25
    p.line("setp.lt.u32 %p7, %r21, %r12;"); // h < Hq
    p.line("setp.eq.u32 %p2, %r16, 1;"); // p_bidir
    p.line("setp.ne.u64 %p0, %rd1, 0; setp.ne.u64 %p1, %rd2, 0;");
    p.line("setp.eq.u32 %p4, %r16, 0; setp.eq.u32 %p5, %r16, 2; or.pred %p3, %p4, %p5;");
    p.line("and.b32 %r2, %r14, 256; setp.eq.u32 %p4, %r2, 0; and.pred %p3, %p3, %p4;");

    // Use %r26=%wg_ts, %r27=%wg_te temporarily during CTA bounds reduction, then persist wg_te in smem_bnds+776.
    p.line("mov.u32 %r26, -1; mov.u32 %r27, 0;");
    p.line("mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 2; mul.lo.u32 %r1, %r1, 24;");
    p.line("mov.u64 %rd5, smem_bnds; cvt.u64.u32 %rd6, %r1; add.u64 %rd5, %rd5, %rd6;");
    p.line("and.b32 %r0, %r0, 3; setp.eq.u32 %p6, %r0, 0;"); // leader of 4-thread row group

    for (suffix, row_r, sm_off) in [("lo", "%r24", 0u32), ("hi", "%r25", 12u32)] {
        let sk_r = p.next_lbl(&format!("fa4_skb_{}", suffix));
        let sk_q = p.next_lbl(&format!("fa4_skq_{}", suffix));
        let dn_q = p.next_lbl(&format!("fa4_dnq_{}", suffix));
        let sk_d = p.next_lbl(&format!("fa4_skd_{}", suffix));
        let dn_d = p.next_lbl(&format!("fa4_dnd_{}", suffix));
        let st_r = p.next_lbl(&format!("fa4_str_{}", suffix));
        p.line(&format!("setp.lt.u32 %p4, {}, %r10; and.pred %p4, %p4, %p7;", row_r));
        p.line("mov.u32 %r28, -1; mov.u32 %r29, 0; mov.u32 %r30, 0;");
        p.line(&format!("@!%p4 bra {};", sk_r));
        p.line(&format!("@!%p0 bra {};", sk_q));
        p.line(&format!("mul.wide.u32 %rd3, {}, 4; add.u64 %rd3, %rd1, %rd3; ld.global.nc.u32 %r0, [%rd3]; add.u32 %r30, %r15, %r0; bra {};", row_r, dn_q));
        p.lbl(&sk_q);
        p.line(&format!("add.u32 %r30, %r15, {};", row_r));
        p.lbl(&dn_q);
        p.line(&format!("@!%p1 bra {};", sk_d));
        p.line(&format!("mul.wide.u32 %rd3, {}, 8; add.u64 %rd3, %rd2, %rd3; ld.global.nc.v2.u32 {{%r0, %r1}}, [%rd3]; mov.u32 %r28, %r0; min.u32 %r29, %r1, %r11;", row_r));
        p.line(&format!("selp.u32 %r30, {}, %r30, %p3; bra {};", row_r, dn_d));
        p.lbl(&sk_d);
        p.line("mov.u32 %r28, 0; mov.u32 %r29, %r11;");
        p.lbl(&dn_d);
        p.line("add.u32 %r1, %r30, 1; min.u32 %r1, %r29, %r1; selp.u32 %r29, %r29, %r1, %p2;");
        p.line("min.u32 %r26, %r26, %r28; max.u32 %r27, %r27, %r29;");
        p.lbl(&sk_r);
        p.line(&format!("@!%p6 bra {};", st_r));
        p.line(&format!("st.shared.u32 [%rd5+{}], %r28;", sm_off));
        p.line(&format!("st.shared.u32 [%rd5+{}], %r29;", sm_off + 4));
        p.line(&format!("st.shared.u32 [%rd5+{}], %r30;", sm_off + 8));
        p.lbl(&st_r);
    }

    for sh in [16u32, 8, 4, 2, 1] {
        p.line(&format!("shfl.sync.bfly.b32 %r0, %r26, {}, 31, 4294967295; min.u32 %r26, %r26, %r0;", sh));
        p.line(&format!("shfl.sync.bfly.b32 %r0, %r27, {}, 31, 4294967295; max.u32 %r27, %r27, %r0;", sh));
    }
    p.line("mov.u64 %rd0, smem_fa; setp.eq.u32 %p0, %r19, 0;");
    let sk_wb = p.next_lbl("fa4_skwb");
    p.line(&format!("@!%p0 bra {};", sk_wb));
    p.line("mul.wide.u32 %rd1, %r18, 4; add.u64 %rd1, %rd0, %rd1; st.shared.u32 [%rd1], %r26; st.shared.u32 [%rd1+16], %r27;");
    p.lbl(&sk_wb);
    p.line("bar.sync 0;");
    p.line("mov.u32 %r26, %r11; mov.u32 %r27, 0;");
    for w in 0..cta_warps {
        p.line(&format!("ld.shared.u32 %r0, [%rd0+{}]; min.u32 %r26, %r26, %r0;", w * 4));
        p.line(&format!("ld.shared.u32 %r0, [%rd0+{}]; max.u32 %r27, %r27, %r0;", 16 + w * 4));
    }
    p.line("min.u32 %r27, %r27, %r11;");
    p.line("mov.u32 %r0, %tid.x; setp.eq.u32 %p0, %r0, 0; mov.u64 %rd5, smem_bnds; @%p0 st.shared.u32 [%rd5+776], %r27;");
    p.line("bar.sync 0;");

    // Coalesced F16 or F32 Q load -> XOR-swizzled smem_fa (d=0..63) + smem_qhi (d=64..127) -> ldmatrix %qa0..%qa15
    p.line("ld.param.u64 %rd3, [p_q_ptr];");
    p.line("and.b32 %r0, %r14, 512; setp.ne.u32 %p5, %r0, 0;");
    p.line("shr.u32 %r1, %r19, 3;");
    p.line("and.b32 %r2, %r19, 7;");
    p.line("shl.b32 %r3, %r2, 4;");
    p.line("setp.lt.u32 %p4, %r21, %r12;");
    p.line(&format!("mul.lo.u32 %r4, %r18, {};", warp_q_bytes));
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%r4");
    }
    p.line("mov.u32 %r27, 0;");
    let q_f16_loop = p.next_lbl("fa4_qf16_l");
    let q_rb_loop = p.next_lbl("fa4_qrb_l");
    let q_stage_done = p.next_lbl("fa4_q_sdn");
    p.line(&format!("@%p5 bra {};", q_f16_loop));

    p.lbl(&q_rb_loop);
    p.line("add.u32 %r5, %r1, %r27;");
    p.line("add.u32 %r6, %r23, %r5;");
    p.line("setp.lt.u32 %p0, %r6, %r10; and.pred %p0, %p0, %p4;");
    p.line(&format!(
        "mad.lo.u32 %r7, %r6, %r12, %r21; mul.wide.u32 %rd0, %r7, {}; cvt.u64.u32 %rd1, %r3; add.u64 %rd0, %rd0, %rd1; add.u64 %rd0, %rd3, %rd0;",
        head_dim * 4
    ));
    p.line("and.b32 %r8, %r5, 7; shl.b32 %r8, %r8, 1;");
    p.line(&format!("mad.lo.u32 %r9, %r5, {}, %r4;", q_row_bytes));
    for cb in 0..q_cb_iters {
        let zq = p.next_lbl(&format!("fa4_zq_{}", cb));
        let dnq = p.next_lbl(&format!("fa4_dnq_{}", cb));
        p.line(&format!("@!%p0 bra {};", zq));
        p.line(&format!("ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd0+{}];", cb * 128));
        p.line("cvt.rn.f16.f32 %h0, %f0; cvt.rn.f16.f32 %h1, %f1; mov.b32 %r11, {%h0, %h1};");
        p.line("cvt.rn.f16.f32 %h2, %f2; cvt.rn.f16.f32 %h3, %f3; mov.b32 %r13, {%h2, %h3};");
        p.line(&format!("bra {};", dnq));
        p.lbl(&zq);
        p.line("mov.u32 %r11, 0; mov.u32 %r13, 0;");
        p.lbl(&dnq);
        let sm_base = if cb < 2 { "smem_fa" } else { "smem_qhi" };
        let cb_local = cb % 2;
        p.line(&format!("add.u32 %r14, %r2, {}; xor.b32 %r14, %r14, %r8; shl.b32 %r14, %r14, 3; add.u32 %r14, %r9, %r14;", cb_local * 8));
        p.line(&format!("mov.u64 %rd1, {}; cvt.u64.u32 %rd2, %r14; add.u64 %rd1, %rd1, %rd2;", sm_base));
        p.line("st.shared.v2.u32 [%rd1], {%r11, %r13};");
    }
    p.line("add.u32 %r27, %r27, 4; setp.lt.u32 %p0, %r27, 16;");
    p.line(&format!("@%p0 bra {};", q_rb_loop));
    p.line(&format!("bra {};", q_stage_done));

    let q_f16_cb_iters = head_dim / 64;
    p.lbl(&q_f16_loop);
    p.line("add.u32 %r5, %r1, %r27;");
    p.line("add.u32 %r6, %r23, %r5;");
    p.line("setp.lt.u32 %p0, %r6, %r10; and.pred %p0, %p0, %p4;");
    p.line(&format!(
        "mad.lo.u32 %r7, %r6, %r12, %r21; mul.wide.u32 %rd0, %r7, {}; cvt.u64.u32 %rd1, %r3; add.u64 %rd0, %rd0, %rd1; add.u64 %rd0, %rd3, %rd0;",
        head_dim * 2
    ));
    p.line("and.b32 %r8, %r5, 7;");
    p.line(&format!("mad.lo.u32 %r9, %r5, {}, %r4;", q_row_bytes));
    for cb in 0..q_f16_cb_iters {
        p.line("mov.u32 %r11, 0; mov.u32 %r13, 0; mov.u32 %r14, 0; mov.u32 %r15, 0;");
        p.line(&format!(
            "@%p0 ld.global.nc.v4.u32 {{%r11, %r13, %r14, %r15}}, [%rd0+{}];",
            cb * 128
        ));
        let sm_base = if cb == 0 { "smem_fa" } else { "smem_qhi" };
        p.line("xor.b32 %r16, %r2, %r8; shl.b32 %r16, %r16, 4; add.u32 %r16, %r9, %r16;");
        p.line(&format!("mov.u64 %rd1, {}; cvt.u64.u32 %rd2, %r16; add.u64 %rd1, %rd1, %rd2;", sm_base));
        p.line("st.shared.v4.u32 [%rd1], {%r11, %r13, %r14, %r15};");
    }
    p.line("add.u32 %r27, %r27, 4; setp.lt.u32 %p0, %r27, 16;");
    p.line(&format!("@%p0 bra {};", q_f16_loop));

    p.lbl(&q_stage_done);
    p.line("bar.warp.sync 4294967295;");

    p.line(&format!("and.b32 %r5, %r19, 15; mul.lo.u32 %r5, %r5, {};", q_row_bytes));
    p.line("shr.u32 %r6, %r19, 4; and.b32 %r7, %r19, 7; xor.b32 %r6, %r6, %r7;");
    p.line("add.u32 %r7, %r5, %r4;");
    for kp in 0..4u32 {
        p.line(&format!("xor.b32 %r8, %r6, {}; shl.b32 %r8, %r8, 4; add.u32 %r8, %r7, %r8;", kp * 2));
        p.line("mov.u64 %rd0, smem_fa; cvt.u64.u32 %rd1, %r8; add.u64 %rd0, %rd0, %rd1;");
        p.line(&format!(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%qa{}, %qa{}, %qa{}, %qa{}}}, [%rd0];",
            kp * 4, kp * 4 + 1, kp * 4 + 2, kp * 4 + 3
        ));
    }
    p.line("bar.sync 0;");

    if profile_clocks {
        let qa_regs: Vec<String> = (0..16).map(|i| format!("%qa{}", i)).collect();
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &qa_regs);
    }

    for i in 0..64 {
        p.line(&format!("mov.f32 %o{}, 0f00000000;", i));
    }
    p.line(&format!("mov.f32 %mi_lo, {}; mov.f32 %mi_hi, {};", f_neg_inf, f_neg_inf));
    p.line("mov.f32 %li_lo, 0f00000000; mov.f32 %li_hi, 0f00000000;");

    let kv_gmem_regs: Vec<String> = (10..14).map(|i| format!("%r{}", i)).collect();
    let kb_regs: Vec<String> = (0..4).map(|i| format!("%kb{}", i)).collect();
    let s_regs_all: Vec<String> = (0..8).map(|i| format!("%s{}", i)).collect();
    let pa_regs: Vec<String> = (0..4).map(|i| format!("%pa{}", i)).collect();

    let emit_load_kv_tile = |p: &mut PtxBuf, tile_t_reg: &str, buf_off_reg: &str| {
        p.line("mov.u64 %rd0, smem_bnds; ld.shared.u32 %r6, [%rd0+768]; ld.shared.u32 %r9, [%rd0+776];");
        p.line("mov.u32 %r7, %tid.x;");
        for it in 0..kv_v4_iters {
            p.line(&format!("add.u32 %r0, %r7, {};", it * 128));
            p.line(&format!("shr.u32 %r1, %r0, {};", v4_row_shift));
            p.line(&format!("and.b32 %r2, %r0, {};", v4_per_row_mask));
            p.line("and.b32 %r3, %r1, 7; xor.b32 %r3, %r2, %r3; shl.b32 %r3, %r3, 4;");
            p.line(&format!("mad.lo.u32 %r3, %r1, {}, %r3; add.u32 %r3, %r3, {};", row_bytes, buf_off_reg));
            p.line("mov.u64 %rd0, smem_fa; cvt.u64.u32 %rd1, %r3; add.u64 %rd1, %rd0, %rd1;");
            p.line(&format!("add.u32 %r4, {}, %r1; setp.lt.u32 %p0, %r4, %r9; add.u32 %r4, %r4, %r6; shl.b32 %r2, %r2, 4;", tile_t_reg));
            p.line(&format!("mul.wide.u32 %rd3, %r4, {}; cvt.u64.u32 %rd4, %r2; add.u64 %rd3, %rd3, %rd4;", row_bytes));
            if is_ampere_plus {
                p.line("selp.u32 %r5, 16, 0, %p0;");
                p.line("ld.param.u64 %rd2, [p_k_hm_ptr]; add.u64 %rd4, %rd2, %rd3; selp.u64 %rd4, %rd4, %rd2, %p0;");
                p.line("cp.async.cg.shared.global [%rd1], [%rd4], 16, %r5;");
                p.line(&format!("add.u64 %rd1, %rd1, {};", smem_half_bytes));
                p.line("ld.param.u64 %rd2, [p_v_hm_ptr]; add.u64 %rd4, %rd2, %rd3; selp.u64 %rd4, %rd4, %rd2, %p0;");
                p.line("cp.async.cg.shared.global [%rd1], [%rd4], 16, %r5;");
            } else {
                p.line("ld.param.u64 %rd2, [p_k_hm_ptr]; add.u64 %rd4, %rd2, %rd3;");
                p.line("mov.u32 %r10, 0; mov.u32 %r11, 0; mov.u32 %r12, 0; mov.u32 %r13, 0;");
                p.line("@%p0 ld.global.nc.v4.u32 {%r10, %r11, %r12, %r13}, [%rd4];");
                p.line("st.shared.v4.u32 [%rd1], {%r10, %r11, %r12, %r13};");
                p.line(&format!("add.u64 %rd1, %rd1, {};", smem_half_bytes));
                p.line("ld.param.u64 %rd2, [p_v_hm_ptr]; add.u64 %rd4, %rd2, %rd3;");
                p.line("mov.u32 %r10, 0; mov.u32 %r11, 0; mov.u32 %r12, 0; mov.u32 %r13, 0;");
                p.line("@%p0 ld.global.nc.v4.u32 {%r10, %r11, %r12, %r13}, [%rd4];");
                p.line("st.shared.v4.u32 [%rd1], {%r10, %r11, %r12, %r13};");
            }
        }
        let sk_blk_stage = p.next_lbl("fa4_skbs");
        p.line("mov.u64 %rd0, smem_bnds; ld.shared.u32 %r0, [%rd0+772]; setp.ne.u32 %p0, %r0, 0;");
        p.line("mov.u32 %r1, %tid.x; setp.lt.u32 %p1, %r1, 32; and.pred %p0, %p0, %p1;");
        p.line(&format!("@!%p0 bra {};", sk_blk_stage));
        p.line(&format!("setp.lt.u32 %p2, %r1, 16; add.u32 %r2, {}, %r1; setp.lt.u32 %p3, %r2, %r9; and.pred %p2, %p2, %p3;", tile_t_reg));
        p.line("mov.u32 %r3, 0; ld.param.u64 %rd2, [p_kv_blocked_ptr]; mul.wide.u32 %rd3, %r2, 4; add.u64 %rd2, %rd2, %rd3;");
        p.line("@%p2 ld.global.nc.u32 %r3, [%rd2];");
        p.line("setp.ne.u32 %p3, %r3, 0; vote.sync.ballot.b32 %r4, %p3, 4294967295;");
        p.line(&format!("setp.eq.u32 %p2, %r1, 0; shr.u32 %r5, {}, 11; add.u32 %r5, %r5, 784; cvt.u64.u32 %rd3, %r5; add.u64 %rd0, %rd0, %rd3;", buf_off_reg));
        p.line("@%p2 st.shared.u32 [%rd0], %r4;");
        p.lbl(&sk_blk_stage);
        if is_ampere_plus {
            p.line("cp.async.commit_group;");
        }
    };

    p.line("mov.u32 %t0, %r26;");
    let kv_loop = p.next_lbl("fa4_kvl");
    let kv_end = p.next_lbl("fa4_kve");
    if is_ampere_plus {
        p.line("mov.u64 %rd0, smem_bnds; ld.shared.u32 %r9, [%rd0+776];");
        p.line("setp.ge.u32 %p0, %t0, %r9;");
        p.line(&format!("@%p0 bra {};", kv_end));
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%t0");
        }
        p.line(&format!("and.b32 %r8, %t0, 16; shl.b32 %r8, %r8, {};", buf_shift));
        emit_load_kv_tile(p, "%t0", "%r8");
        p.line("add.u32 %r14, %t0, 16; setp.lt.u32 %p7, %r14, %r9;");
        let sk_pf0 = p.next_lbl("fa4_skpf0");
        p.line(&format!("@!%p7 bra {};", sk_pf0));
        p.line(&format!("xor.b32 %r15, %r8, {};", 2 * smem_half_bytes));
        emit_load_kv_tile(p, "%r14", "%r15");
        p.lbl(&sk_pf0);
        p.line("@%p7 cp.async.wait_group 1;");
        p.line("@!%p7 cp.async.wait_group 0;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_gmem");
        }
        p.line("bar.sync 0;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t0", "%clk_t1", "%clk_bar");
        }
        p.lbl(&kv_loop);
        p.line(&format!("and.b32 %r8, %t0, 16; shl.b32 %r8, %r8, {};", buf_shift));
    } else {
        p.lbl(&kv_loop);
        p.line("mov.u64 %rd0, smem_bnds; ld.shared.u32 %r9, [%rd0+776];");
        p.line("setp.ge.u32 %p0, %t0, %r9;");
        p.line(&format!("@%p0 bra {};", kv_end));
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%t0");
        }
        p.line(&format!("and.b32 %r8, %t0, 16; shl.b32 %r8, %r8, {};", buf_shift));
        emit_load_kv_tile(p, "%t0", "%r8");
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_gmem", &kv_gmem_regs);
        }
        p.line("bar.sync 0;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t0", "%clk_t1", "%clk_bar");
        }
    }

    // Phase 2: Q @ K^T -> %s0..%s7 (kp=0..3 from %qa0..%qa15, kp=4..7 streaming Q_hi from smem_qhi into dead %pa0..%pa3)
    for idx in 0..8 {
        p.line(&format!("mov.f32 %s{}, 0f00000000;", idx));
    }
    p.line("mov.u32 %r3, %tid.x;");
    p.line(&format!("and.b32 %r0, %r3, 15; mul.lo.u32 %r0, %r0, {}; add.u32 %r0, %r0, %r8;", row_bytes));
    p.line("shr.u32 %r1, %r3, 4; and.b32 %r1, %r1, 1; and.b32 %r2, %r3, 7; xor.b32 %r1, %r1, %r2;");
    p.line(&format!("shr.u32 %r4, %r3, 5; shl.b32 %r4, %r4, 11; and.b32 %r5, %r3, 15; mul.lo.u32 %r5, %r5, {}; add.u32 %r4, %r4, %r5;", q_row_bytes));
    for kp in 0..4u32 {
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%t0");
        }
        p.line(&format!("xor.b32 %r2, %r1, {}; shl.b32 %r2, %r2, 4; add.u32 %r2, %r0, %r2;", kp * 2));
        p.line("mov.u64 %rd0, smem_fa; cvt.u64.u32 %rd1, %r2; add.u64 %rd0, %rd0, %rd1;");
        p.line("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb0, %kb1, %kb2, %kb3}, [%rd0];");
        let b = kp * 4;
        let (q0, q1, q2, q3) = (
            format!("%qa{}", b),
            format!("%qa{}", b + 1),
            format!("%qa{}", b + 2),
            format!("%qa{}", b + 3),
        );
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_smem", &kb_regs);
        }
        if is_ampere_plus {
            p.line(&format!(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%s0, %s1, %s2, %s3}}, {{{}, {}, {}, {}}}, {{%kb0, %kb2}}, {{%s0, %s1, %s2, %s3}};",
                q0, q1, q2, q3
            ));
            p.line(&format!(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%s4, %s5, %s6, %s7}}, {{{}, {}, {}, {}}}, {{%kb1, %kb3}}, {{%s4, %s5, %s6, %s7}};",
                q0, q1, q2, q3
            ));
        } else {
            p.line(&format!(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%s0, %s1, %s2, %s3}}, {{{}, {}}}, {{%kb0}}, {{%s0, %s1, %s2, %s3}};",
                q0, q1
            ));
            p.line(&format!(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%s4, %s5, %s6, %s7}}, {{{}, {}}}, {{%kb1}}, {{%s4, %s5, %s6, %s7}};",
                q0, q1
            ));
            p.line(&format!(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%s0, %s1, %s2, %s3}}, {{{}, {}}}, {{%kb2}}, {{%s0, %s1, %s2, %s3}};",
                q2, q3
            ));
            p.line(&format!(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%s4, %s5, %s6, %s7}}, {{{}, {}}}, {{%kb3}}, {{%s4, %s5, %s6, %s7}};",
                q2, q3
            ));
        }
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t0", "%clk_t1", "%clk_mma", &s_regs_all);
        }
    }
    let kp_hi_loop = p.next_lbl("fa4_kphi_l");
    p.line("mov.u32 %r6, 0;");
    p.lbl(&kp_hi_loop);
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%t0");
    }
    p.line("add.u32 %r7, %r6, 8; xor.b32 %r2, %r1, %r7; shl.b32 %r2, %r2, 4; add.u32 %r2, %r0, %r2;");
    p.line("mov.u64 %rd0, smem_fa; cvt.u64.u32 %rd1, %r2; add.u64 %rd0, %rd0, %rd1;");
    p.line("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb0, %kb1, %kb2, %kb3}, [%rd0];");
    p.line("xor.b32 %r5, %r1, %r6; shl.b32 %r5, %r5, 4; add.u32 %r5, %r4, %r5;");
    p.line("mov.u64 %rd0, smem_qhi; cvt.u64.u32 %rd1, %r5; add.u64 %rd0, %rd0, %rd1;");
    p.line("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%pa0, %pa1, %pa2, %pa3}, [%rd0];");
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_smem", &kb_regs);
    }
    if is_ampere_plus {
        p.line("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%s0, %s1, %s2, %s3}, {%pa0, %pa1, %pa2, %pa3}, {%kb0, %kb2}, {%s0, %s1, %s2, %s3};");
        p.line("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%s4, %s5, %s6, %s7}, {%pa0, %pa1, %pa2, %pa3}, {%kb1, %kb3}, {%s4, %s5, %s6, %s7};");
    } else {
        p.line("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%s0, %s1, %s2, %s3}, {%pa0, %pa1}, {%kb0}, {%s0, %s1, %s2, %s3};");
        p.line("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%s4, %s5, %s6, %s7}, {%pa0, %pa1}, {%kb1}, {%s4, %s5, %s6, %s7};");
        p.line("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%s0, %s1, %s2, %s3}, {%pa2, %pa3}, {%kb2}, {%s0, %s1, %s2, %s3};");
        p.line("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%s4, %s5, %s6, %s7}, {%pa2, %pa3}, {%kb3}, {%s4, %s5, %s6, %s7};");
    }
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t0", "%clk_t1", "%clk_mma", &s_regs_all);
    }
    p.line("add.u32 %r6, %r6, 2; setp.lt.u32 %p0, %r6, 8;");
    p.line(".pragma \"nounroll\";");
    p.line(&format!("@%p0 bra {};", kp_hi_loop));

    // Phase 3: Branchless SMEM-bounds + SMEM-staged kv_blocked online softmax.
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%t0");
    }
    p.line("mov.u64 %rd0, smem_bnds;");
    p.line("mov.u32 %r0, %tid.x;");
    p.line("and.b32 %r1, %r0, 3; shl.b32 %r1, %r1, 1; add.u32 %r4, %t0, %r1;"); // %r4 = kr_base
    p.line("ld.shared.u32 %r2, [%rd0+776]; add.u32 %r9, %t0, 16; min.u32 %r9, %r9, %r2;"); // %r9 = t_end
    p.line("and.b32 %r2, %t0, 16; shr.u32 %r2, %r2, 2; add.u32 %r2, %r2, 784; cvt.u64.u32 %rd1, %r2; add.u64 %rd1, %rd0, %rd1; ld.shared.u32 %r6, [%rd1]; shr.u32 %r6, %r6, %r1;");
    p.line("shr.u32 %r1, %r0, 2; mul.lo.u32 %r1, %r1, 24;");

    p.line("ld.shared.f32 %f0, [%rd0+780];"); // scale
    p.line("cvt.u64.u32 %rd1, %r1; add.u64 %rd0, %rd0, %rd1;"); // smem_bnds row pair base
    for (s_regs, sm_off, mi_reg, li_reg, pa_k0, pa_k8, o_off) in [
        (["%s0", "%s1", "%s4", "%s5"], 0u32, "%mi_lo", "%li_lo", "%pa0", "%pa2", 0usize),
        (["%s2", "%s3", "%s6", "%s7"], 12u32, "%mi_hi", "%li_hi", "%pa1", "%pa3", 2usize),
    ] {
        p.line(&format!("ld.shared.u32 %r10, [%rd0+{}];", sm_off)); // tstart
        p.line(&format!("ld.shared.u32 %r11, [%rd0+{}];", sm_off + 4)); // tend
        p.line(&format!("ld.shared.u32 %r12, [%rd0+{}];", sm_off + 8)); // qpos
        for (sr, k_off) in [
            (s_regs[0], 0u32),
            (s_regs[1], 1),
            (s_regs[2], 8),
            (s_regs[3], 9),
        ] {
            p.line(&format!("add.u32 %r1, %r4, {};", k_off));
            p.line("setp.lt.u32 %p4, %r1, %r9; setp.ge.u32 %p5, %r1, %r10; and.pred %p4, %p4, %p5;");
            p.line("setp.lt.u32 %p5, %r1, %r11; and.pred %p4, %p4, %p5;");
            p.line(&format!("setp.ne.u32 %p5, %r1, %r12; and.b32 %r2, %r6, {}; setp.ne.u32 %p6, %r2, 0; and.pred %p5, %p5, %p6; not.pred %p5, %p5; and.pred %p4, %p4, %p5;", 1u32 << k_off));
            p.line(&format!("mul.f32 %f1, {}, %f0; selp.f32 {}, %f1, {}, %p4;", sr, sr, f_neg_inf));
        }

        p.line(&format!("max.f32 %f1, {}, {}; max.f32 %f2, {}, {}; max.f32 %f1, %f1, %f2;", s_regs[0], s_regs[1], s_regs[2], s_regs[3]));
        p.emit_warp_reduce_f32("%f1", "%f2", "max.f32", 2);
        p.line(&format!("setp.gt.f32 %p0, %f1, {};", f_neg_gate));
        p.line(&format!("max.f32 %f2, {}, %f1; selp.f32 %f2, %f2, {}, %p0;", mi_reg, mi_reg));
        p.line(&format!("sub.f32 %f3, {}, %f2; mul.f32 %f3, %f3, {}; ex2.approx.f32 %f3, %f3;", mi_reg, f_log2e));
        p.line(&format!("setp.gt.f32 %p1, {}, 0f00000000; selp.f32 %f3, %f3, 0f00000000, %p1;", li_reg));
        p.line("selp.f32 %f3, %f3, 0f3F800000, %p0;");
        p.line(&format!("mul.f32 {}, {}, %f3;", li_reg, li_reg));
        for dt in 0..d_slices as usize {
            p.line(&format!("mul.f32 %o{}, %o{}, %f3;", dt * 4 + o_off, dt * 4 + o_off));
            p.line(&format!("mul.f32 %o{}, %o{}, %f3;", dt * 4 + o_off + 1, dt * 4 + o_off + 1));
        }

        p.line("mov.f32 %f4, 0f00000000;");
        for (sa, sb, pa_dst) in [
            (s_regs[0], s_regs[1], pa_k0),
            (s_regs[2], s_regs[3], pa_k8),
        ] {
            for (elem_idx, sr) in [(0usize, sa), (1usize, sb)] {
                p.line(&format!(
                    "setp.gt.f32 %p1, {}, {}; and.pred %p1, %p1, %p0; sub.f32 %f3, {}, %f2; mul.f32 %f3, %f3, {}; ex2.approx.f32 %f3, %f3; selp.f32 %f1, %f3, 0f00000000, %p1;",
                    sr, f_neg_gate, sr, f_log2e
                ));
                p.line("add.f32 %f4, %f4, %f1;");
                p.line(&format!("cvt.rn.f16.f32 %h{}, %f1;", elem_idx));
            }
            p.line(&format!("mov.b32 {}, {{%h0, %h1}};", pa_dst));
        }
        p.emit_warp_reduce_f32("%f4", "%f1", "add.f32", 2);
        p.line(&format!("add.f32 {}, {}, %f4; mov.f32 {}, %f2;", li_reg, li_reg, mi_reg));
    }
    if profile_clocks {
        emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_alu", &pa_regs);
    }

    // Phase 4: P @ V -> %o
    p.line(&format!("and.b32 %r8, %t0, 16; shl.b32 %r8, %r8, {};", buf_shift));
    p.line("mov.u32 %r3, %tid.x;");
    p.line(&format!("and.b32 %r0, %r3, 15; mul.lo.u32 %r0, %r0, {}; add.u32 %r0, %r0, %r8; add.u32 %r0, %r0, {};", row_bytes, smem_half_bytes));
    p.line("shr.u32 %r1, %r3, 4; and.b32 %r1, %r1, 1; and.b32 %r2, %r3, 7; xor.b32 %r1, %r1, %r2;");
    for dp in 0..k_pairs {
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%t0");
        }
        p.line(&format!("xor.b32 %r2, %r1, {}; shl.b32 %r2, %r2, 4; add.u32 %r2, %r0, %r2;", dp * 2));
        p.line("mov.u64 %rd0, smem_fa; cvt.u64.u32 %rd1, %r2; add.u64 %rd0, %rd0, %rd1;");
        p.line("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%kb0, %kb1, %kb2, %kb3}, [%rd0];");
        if profile_clocks {
            emit_clk_end_b32(p, "%clk_t1", "%clk_t0", "%clk_smem", &kb_regs);
        }
        let o0 = (dp * 2) * 4;
        let o1 = (dp * 2 + 1) * 4;
        if is_ampere_plus {
            p.line(&format!(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%o{}, %o{}, %o{}, %o{}}}, {{%pa0, %pa1, %pa2, %pa3}}, {{%kb0, %kb1}}, {{%o{}, %o{}, %o{}, %o{}}};",
                o0, o0 + 1, o0 + 2, o0 + 3, o0, o0 + 1, o0 + 2, o0 + 3
            ));
            p.line(&format!(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%o{}, %o{}, %o{}, %o{}}}, {{%pa0, %pa1, %pa2, %pa3}}, {{%kb2, %kb3}}, {{%o{}, %o{}, %o{}, %o{}}};",
                o1, o1 + 1, o1 + 2, o1 + 3, o1, o1 + 1, o1 + 2, o1 + 3
            ));
        } else {
            p.line(&format!(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%o{}, %o{}, %o{}, %o{}}}, {{%pa0, %pa1}}, {{%kb0}}, {{%o{}, %o{}, %o{}, %o{}}};",
                o0, o0 + 1, o0 + 2, o0 + 3, o0, o0 + 1, o0 + 2, o0 + 3
            ));
            p.line(&format!(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%o{}, %o{}, %o{}, %o{}}}, {{%pa2, %pa3}}, {{%kb1}}, {{%o{}, %o{}, %o{}, %o{}}};",
                o0, o0 + 1, o0 + 2, o0 + 3, o0, o0 + 1, o0 + 2, o0 + 3
            ));
            p.line(&format!(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%o{}, %o{}, %o{}, %o{}}}, {{%pa0, %pa1}}, {{%kb2}}, {{%o{}, %o{}, %o{}, %o{}}};",
                o1, o1 + 1, o1 + 2, o1 + 3, o1, o1 + 1, o1 + 2, o1 + 3
            ));
            p.line(&format!(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%o{}, %o{}, %o{}, %o{}}}, {{%pa2, %pa3}}, {{%kb3}}, {{%o{}, %o{}, %o{}, %o{}}};",
                o1, o1 + 1, o1 + 2, o1 + 3, o1, o1 + 1, o1 + 2, o1 + 3
            ));
        }
        if profile_clocks {
            let o_regs: Vec<String> = (o0..(o1 + 4)).map(|i| format!("%o{}", i)).collect();
            emit_clk_end_b32(p, "%clk_t0", "%clk_t1", "%clk_mma", &o_regs);
        }
    }

    p.line("add.u32 %t0, %t0, 16;");
    if is_ampere_plus {
        p.line("mov.u64 %rd0, smem_bnds; ld.shared.u32 %r9, [%rd0+776];");
        p.line("setp.ge.u32 %p0, %t0, %r9;");
        p.line(&format!("@%p0 bra {};", kv_end));
        if profile_clocks {
            emit_clk_pin_start_u32(p, "%clk_t0", "%t0");
        }
        p.line("bar.sync 0;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
        }
        p.line("add.u32 %r14, %t0, 16; setp.lt.u32 %p7, %r14, %r9;");
        let sk_pf1 = p.next_lbl("fa4_skpf1");
        p.line(&format!("@!%p7 bra {};", sk_pf1));
        p.line(&format!("and.b32 %r8, %t0, 16; shl.b32 %r8, %r8, {};", buf_shift));
        p.line(&format!("xor.b32 %r15, %r8, {};", 2 * smem_half_bytes));
        emit_load_kv_tile(p, "%r14", "%r15");
        p.lbl(&sk_pf1);
        p.line("@%p7 cp.async.wait_group 1;");
        p.line("@!%p7 cp.async.wait_group 0;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t0", "%clk_t1", "%clk_gmem");
        }
        p.line("bar.sync 0;");
        if profile_clocks {
            emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
        }
    }
    p.line(&format!("bra {};", kv_loop));
    p.lbl(&kv_end);

    // Epilogue: reload params & recompute thread coordinates & %p_ep_lo / %p_ep_hi cleanly
    p.line("ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_Hq]; ld.param.u32 %r12, [p_Hkv];");
    p.line("ld.param.u32 %r13, [p_flags]; ld.param.u64 %rd6, [p_out_ptr];");
    p.line("mov.u32 %r22, %tid.x;");
    p.line("shr.u32 %r14, %r22, 5;"); // warp_id
    p.line("and.b32 %r15, %r22, 31;"); // lane
    p.line("shr.u32 %r16, %r15, 2;"); // grp_id
    p.line("and.b32 %r17, %r15, 3;"); // t_in_grp
    p.line("mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ctaid.y;");
    p.line("div.u32 %r2, %r11, %r12;");
    p.line("and.b32 %r3, %r13, 8; setp.ne.u32 %p0, %r3, 0;");
    p.line("and.b32 %r3, %r13, 4; setp.ne.u32 %p1, %r3, 0;");
    let em2 = p.next_lbl("fa4_em2");
    let em0 = p.next_lbl("fa4_em0");
    let emdn = p.next_lbl("fa4_emdn");
    p.line(&format!("@!%p0 bra {};", em2));
    p.line("mad.lo.u32 %r18, %r0, 4, %r14; shl.b32 %r19, %r1, 4;");
    p.line(&format!("bra {};", emdn));
    p.lbl(&em2);
    p.line(&format!("@!%p1 bra {};", em0));
    p.line("and.b32 %r3, %r14, 1; mad.lo.u32 %r18, %r0, 2, %r3; shl.b32 %r3, %r1, 5; shr.u32 %r4, %r14, 1; shl.b32 %r4, %r4, 4; add.u32 %r19, %r3, %r4;");
    p.line(&format!("bra {};", emdn));
    p.lbl(&em0);
    p.line("mov.u32 %r18, %r0; shl.b32 %r3, %r1, 6; shl.b32 %r4, %r14, 4; add.u32 %r19, %r3, %r4;");
    p.lbl(&emdn);
    p.line("add.u32 %r20, %r19, %r16; add.u32 %r21, %r20, 8;");
    p.line("setp.lt.u32 %p0, %r18, %r11;");
    p.line("setp.lt.u32 %p1, %r20, %r10; and.pred %p_ep_lo, %p0, %p1;");
    p.line("setp.lt.u32 %p1, %r21, %r10; and.pred %p_ep_hi, %p0, %p1;");
    if profile_clocks {
        emit_clk_pin_start_u32(p, "%clk_t0", "%r11");
    }

    p.line("setp.gt.f32 %p0, %li_lo, 0f00000000; div.rn.f32 %f0, 0f3F800000, %li_lo; selp.f32 %f0, %f0, 0f00000000, %p0;");
    p.line("setp.gt.f32 %p0, %li_hi, 0f00000000; div.rn.f32 %f1, 0f3F800000, %li_hi; selp.f32 %f1, %f1, 0f00000000, %p0;");
    for dt in 0..16usize {
        p.line(&format!("mul.f32 %o{}, %o{}, %f0; mul.f32 %o{}, %o{}, %f0;", dt * 4, dt * 4, dt * 4 + 1, dt * 4 + 1));
        p.line(&format!("mul.f32 %o{}, %o{}, %f1; mul.f32 %o{}, %o{}, %f1;", dt * 4 + 2, dt * 4 + 2, dt * 4 + 3, dt * 4 + 3));
    }

    let sk_fwht = p.next_lbl("fa4_skfw");
    p.line("and.b32 %r0, %r13, 128; setp.ne.u32 %p0, %r0, 0;");
    p.line(&format!("@!%p0 bra {};", sk_fwht));
    for o_off in [0usize, 2usize] {
        for dt in 0..16usize {
            let a = format!("%o{}", dt * 4 + o_off);
            let b = format!("%o{}", dt * 4 + o_off + 1);
            p.line(&format!("add.f32 %f0, {}, {}; sub.f32 {}, {}, {}; mov.f32 {}, %f0;", a, b, b, a, b, a));
        }
        for step in [1usize, 2, 4, 8] {
            for dt in 0..16usize {
                if (dt & step) == 0 {
                    let dt2 = dt ^ step;
                    for s in 0..2usize {
                        let a = format!("%o{}", dt * 4 + o_off + s);
                        let b = format!("%o{}", dt2 * 4 + o_off + s);
                        p.line(&format!("add.f32 %f0, {}, {}; sub.f32 {}, {}, {}; mov.f32 {}, %f0;", a, b, b, a, b, a));
                    }
                }
            }
        }
        for mask in [1u32, 2] {
            p.line(&format!("and.b32 %r0, %r17, {}; setp.eq.u32 %p0, %r0, 0;", mask));
            for dt in 0..16usize {
                for s in 0..2usize {
                    let r = format!("%o{}", dt * 4 + o_off + s);
                    p.line(&format!("shfl.sync.bfly.b32 %f0, {}, {}, 31, 4294967295;", r, mask));
                    p.line(&format!("add.f32 %f1, {}, %f0; sub.f32 %f2, %f0, {}; selp.f32 {}, %f1, %f2, %p0;", r, r, r));
                }
            }
        }
        for dt in 0..16usize {
            for s in 0..2usize {
                let r = format!("%o{}", dt * 4 + o_off + s);
                p.line(&format!("mul.f32 {}, {}, 0f3DB504F3;", r, r));
            }
        }
    }
    p.lbl(&sk_fwht);

    p.line("and.b32 %r0, %r13, 64; setp.ne.u32 %p0, %r0, 0;");
    p.line("and.b32 %r0, %r13, 16; setp.ne.u32 %p1, %r0, 0; not.pred %p3, %p0; and.pred %p1, %p1, %p3;");
    p.line("and.b32 %r0, %r13, 1; setp.ne.u32 %p2, %r0, 0; and.b32 %r0, %r13, 83; setp.eq.u32 %p4, %r0, 0;");
    p.line("or.pred %p2, %p2, %p4; and.pred %p2, %p2, %p3;");

    let ep_not_i8 = p.next_lbl("fa4_ep_ni8");
    p.line(&format!("@!%p0 bra {};", ep_not_i8));
    p.line("bar.sync 0;");
    p.line("mul.lo.u32 %r0, %r11, 128;");
    p.line("mul.wide.u32 %rd0, %r10, %r0; add.u64 %rd0, %rd0, 255; and.b64 %rd0, %rd0, -256; add.u64 %rd1, %rd6, %rd0;");
    p.line("mov.u32 %r2, %r11;"); // n_k_groups = Hq

    for (p_act, row_r, o_off, sc_tag) in [
        ("%p_ep_lo", "%r20", 0usize, "lo"),
        ("%p_ep_hi", "%r21", 2usize, "hi"),
    ] {
        p.line("mov.f32 %f0, 0f00000000;");
        for dt in 0..16usize {
            p.line(&format!("abs.f32 %f1, %o{}; max.f32 %f0, %f0, %f1; abs.f32 %f1, %o{}; max.f32 %f0, %f0, %f1;", dt * 4 + o_off, dt * 4 + o_off + 1));
        }
        p.emit_warp_reduce_f32("%f0", "%f1", "max.f32", 2);
        p.line("div.rn.f32 %f2, %f0, 0f42FE0000;");
        p.line("setp.gt.f32 %p3, %f0, 0f00000000; div.rn.f32 %f3, 0f42FE0000, %f0; selp.f32 %f3, %f3, 0f00000000, %p3;");
        let sk_sc = p.next_lbl(&format!("fa4_sksc_{}", sc_tag));
        p.line("setp.eq.u32 %p3, %r17, 0;");
        p.line(&format!("and.pred %p3, %p3, {}; @!%p3 bra {};", p_act, sk_sc));
        p.line(&format!("mad.lo.u32 %r1, {}, %r2, %r18; mul.wide.u32 %rd0, %r1, 4; add.u64 %rd0, %rd1, %rd0; st.global.f32 [%rd0], %f2;", row_r));
        p.lbl(&sk_sc);
        p.line(&format!("mov.f32 {}, %f3;", if sc_tag == "lo" { "%f4" } else { "%f5" }));
    }

    p.line("mov.u64 %rd0, smem_fa; mul.lo.u32 %r0, %r14, 2048; cvt.u64.u32 %rd2, %r0; add.u64 %rd1, %rd0, %rd2;");
    p.line("and.b32 %r0, %r17, 1; setp.ne.u32 %p3, %r0, 0; selp.u32 %r6, 12918, 21520, %p3;");
    p.line("shl.b32 %r7, %r0, 3; and.b32 %r1, %r17, 2; shl.b32 %r1, %r1, 1; or.b32 %r7, %r7, %r1;");
    p.line("shl.b32 %r8, %r16, 7; add.u32 %r8, %r8, %r7;");
    p.line("shl.b32 %r9, %r16, 4;");
    for c in 0..8usize {
        let dt_e = c * 2;
        let dt_o = dt_e + 1;
        p.line(&format!("mul.f32 %f0, %o{}, %f4;", dt_e * 4));
        p.emit_round_i8("%rs0", "%f0", "%f1", "%f2", "%p3");
        p.line(&format!("mul.f32 %f0, %o{}, %f4;", dt_e * 4 + 1));
        p.emit_round_i8("%rs1", "%f0", "%f1", "%f2", "%p3");
        p.line("and.b32 %r3, %rs0, 255; bfi.b32 %r3, %rs1, %r3, 8, 8;");
        p.line(&format!("mul.f32 %f0, %o{}, %f4;", dt_o * 4));
        p.emit_round_i8("%rs0", "%f0", "%f1", "%f2", "%p3");
        p.line(&format!("mul.f32 %f0, %o{}, %f4;", dt_o * 4 + 1));
        p.emit_round_i8("%rs1", "%f0", "%f1", "%f2", "%p3");
        p.line("bfi.b32 %r3, %rs0, %r3, 16, 8; bfi.b32 %r3, %rs1, %r3, 24, 8;");
        p.line("shfl.sync.bfly.b32 %r4, %r3, 1, 31, 4294967295;");
        p.line("prmt.b32 %r3, %r3, %r4, %r6;");

        p.line(&format!("mul.f32 %f0, %o{}, %f5;", dt_e * 4 + 2));
        p.emit_round_i8("%rs0", "%f0", "%f1", "%f2", "%p3");
        p.line(&format!("mul.f32 %f0, %o{}, %f5;", dt_e * 4 + 3));
        p.emit_round_i8("%rs1", "%f0", "%f1", "%f2", "%p3");
        p.line("and.b32 %r5, %rs0, 255; bfi.b32 %r5, %rs1, %r5, 8, 8;");
        p.line(&format!("mul.f32 %f0, %o{}, %f5;", dt_o * 4 + 2));
        p.emit_round_i8("%rs0", "%f0", "%f1", "%f2", "%p3");
        p.line(&format!("mul.f32 %f0, %o{}, %f5;", dt_o * 4 + 3));
        p.emit_round_i8("%rs1", "%f0", "%f1", "%f2", "%p3");
        p.line("bfi.b32 %r5, %rs0, %r5, 16, 8; bfi.b32 %r5, %rs1, %r5, 24, 8;");
        p.line("shfl.sync.bfly.b32 %r4, %r5, 1, 31, 4294967295;");
        p.line("prmt.b32 %r5, %r5, %r4, %r6;");

        p.line(&format!("xor.b32 %r4, %r9, {}; add.u32 %r4, %r4, %r8; cvt.u64.u32 %rd2, %r4; add.u64 %rd2, %rd1, %rd2;", c * 16));
        p.line("st.shared.u32 [%rd2], %r3;");
        p.line("st.shared.u32 [%rd2+1024], %r5;");
    }
    p.line("bar.warp.sync 4294967295;");
    p.line("setp.lt.u32 %p3, %r18, %r11;");
    for it in 0..4u32 {
        p.line(&format!("add.u32 %r0, %r15, {};", it * 32));
        p.line("shr.u32 %r1, %r0, 3; and.b32 %r2, %r0, 7;");
        p.line("add.u32 %r3, %r19, %r1;");
        let sk_st = p.next_lbl(&format!("fa4_skst_{}", it));
        p.line(&format!("setp.lt.u32 %p4, %r3, %r10; and.pred %p4, %p4, %p3; @!%p4 bra {};", sk_st));
        p.line("and.b32 %r4, %r1, 7; xor.b32 %r4, %r4, %r2; shl.b32 %r4, %r4, 4;");
        p.line("shl.b32 %r5, %r1, 7; add.u32 %r4, %r5, %r4; cvt.u64.u32 %rd0, %r4; add.u64 %rd0, %rd1, %rd0;");
        p.line("ld.shared.v4.u32 {%r5, %r6, %r7, %r8}, [%rd0];");
        p.line("shl.b32 %r2, %r2, 4;");
        p.line("mad.lo.u32 %r9, %r3, %r11, %r18; mul.wide.u32 %rd4, %r9, 128; cvt.u64.u32 %rd5, %r2; add.u64 %rd4, %rd4, %rd5; add.u64 %rd4, %rd6, %rd4;");
        p.line("st.global.v4.u32 [%rd4], {%r5, %r6, %r7, %r8};");
        p.lbl(&sk_st);
    }
    let ep_done_lbl = p.next_lbl("fa4_ep_done");
    p.line(&format!("bra {};", ep_done_lbl));

    p.lbl(&ep_not_i8);
    p.line("shl.b32 %r0, %r17, 1;");
    for (p_act, row_r, o_off, tag) in [
        ("%p_ep_lo", "%r20", 0usize, "lo"),
        ("%p_ep_hi", "%r21", 2usize, "hi"),
    ] {
        let sk_r = p.next_lbl(&format!("fa4_ep_skr_{}", tag));
        let sk_f32 = p.next_lbl(&format!("fa4_ep_sk32_{}", tag));
        let sk_f16 = p.next_lbl(&format!("fa4_ep_sk16_{}", tag));
        p.line(&format!("@!{} bra {};", p_act, sk_r));
        p.line(&format!("mad.lo.u32 %r1, {}, %r11, %r18; mul.wide.u32 %rd0, %r1, 128; cvt.u64.u32 %rd1, %r0; add.u64 %rd0, %rd0, %rd1;", row_r));
        p.line("shl.b64 %rd2, %rd0, 2; add.u64 %rd2, %rd6, %rd2;");
        p.line("shl.b64 %rd3, %rd0, 1; add.u64 %rd3, %rd6, %rd3;");

        p.line(&format!("@!%p2 bra {};", sk_f32));
        for dt in 0..16usize {
            p.line(&format!("st.global.v2.f32 [%rd2+{}], {{%o{}, %o{}}};", dt * 32, dt * 4 + o_off, dt * 4 + o_off + 1));
        }
        p.lbl(&sk_f32);

        p.line(&format!("@!%p1 bra {};", sk_f16));
        for dt in 0..16usize {
            p.line(&format!("min.f32 %f0, %o{}, 0f477FE000; max.f32 %f0, %f0, 0fC77FE000;", dt * 4 + o_off));
            p.line(&format!("min.f32 %f1, %o{}, 0f477FE000; max.f32 %f1, %f1, 0fC77FE000;", dt * 4 + o_off + 1));
            p.line("cvt.rn.f16.f32 %h0, %f0; cvt.rn.f16.f32 %h1, %f1; mov.b32 %r2, {%h0, %h1};");
            p.line(&format!("st.global.u32 [%rd3+{}], %r2;", dt * 16));
        }
        p.lbl(&sk_f16);
        p.lbl(&sk_r);
    }

    p.lbl(&ep_done_lbl);
    if profile_clocks {
        emit_clk_add_now(p, "%clk_t1", "%clk_t0", "%clk_bar");
        emit_clk_flush(p, 3);
    }
    p.lbl(&exit_lbl);
    p.line("ret;");
    p.raw("}\n");
}

