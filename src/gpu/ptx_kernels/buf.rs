// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Structured PTX text builder, tensor-core MMA macro emitters, and hardware clock helpers.

use std::fmt::Write;

use super::config::*;

/// Simple structured PTX text builder with scoped helper emitters.
pub(super) struct PtxBuf {
    pub(super) s: String,
    pub(super) lbl_seq: u32,
}


pub(super) fn emit_advance_ring_stage(p: &mut PtxBuf, reg: &str, step: u32, limit: u32) {
    p.line(&format!("add.u32 {0}, {0}, {1};", reg, step));
    p.line(&format!("setp.ge.u32 %p0, {0}, {1};", reg, limit));
    p.line(&format!("@%p0 mov.u32 {0}, 0;", reg));
}

pub(super) fn emit_wait_group_dyn(p: &mut PtxBuf, ahead_reg: &str, max_wait: u32) {
    match max_wait {
        0 => p.line("cp.async.wait_group 0;"),
        1 => {
            p.line(&format!("setp.eq.u32 %p0, {}, 0;", ahead_reg));
            p.line("@%p0 cp.async.wait_group 0;");
            p.line("@!%p0 cp.async.wait_group 1;");
        }
        2 => {
            p.line(&format!("setp.eq.u32 %p0, {}, 0;", ahead_reg));
            p.line(&format!("setp.eq.u32 %p1, {}, 1;", ahead_reg));
            p.line("@%p0 cp.async.wait_group 0;");
            p.line("@%p1 cp.async.wait_group 1;");
            p.line("or.pred %p0, %p0, %p1;");
            p.line("@!%p0 cp.async.wait_group 2;");
        }
        _ => {
            p.line(&format!("setp.eq.u32 %p0, {}, 0;", ahead_reg));
            p.line(&format!("setp.eq.u32 %p1, {}, 1;", ahead_reg));
            p.line(&format!("setp.eq.u32 %p2, {}, 2;", ahead_reg));
            p.line("@%p0 cp.async.wait_group 0;");
            p.line("@%p1 cp.async.wait_group 1;");
            p.line("@%p2 cp.async.wait_group 2;");
            p.line("or.pred %p0, %p0, %p1;");
            p.line("or.pred %p0, %p0, %p2;");
            p.line("@!%p0 cp.async.wait_group 3;");
        }
    }
}

impl PtxBuf {
    pub(super) fn new(arch: &CudaArchProfile) -> Self {
        let mut s = String::with_capacity(64 * 1024);
        let (ptx_ver, target) = ptx_target_for_arch(arch);
        let _ = writeln!(s, ".version {}", ptx_ver);
        let _ = writeln!(s, ".target {}", target);
        let _ = writeln!(s, ".address_size 64\n");
        let _ = writeln!(s, ".extern .shared .align 16 .b8 smem_dyn[];\n");
        Self { s, lbl_seq: 0 }
    }

    #[inline]
    pub(super) fn line(&mut self, txt: &str) {
        self.s.push_str("    ");
        self.s.push_str(txt);
        self.s.push('\n');
    }

    #[inline]
    pub(super) fn raw(&mut self, txt: &str) {
        self.s.push_str(txt);
        self.s.push('\n');
    }

    #[inline]
    pub(super) fn next_lbl(&mut self, prefix: &str) -> String {
        let id = self.lbl_seq;
        self.lbl_seq += 1;
        format!("L_{}_{}", prefix, id)
    }

    #[inline]
    pub(super) fn lbl(&mut self, name: &str) {
        let _ = writeln!(self.s, "{}:", name);
    }

    /// Emits butterfly warp reduction (`add.f32` or `max.f32`) down from `max_xor` (`16`, `4`, `2`, `1`).
    pub(super) fn emit_warp_reduce_f32(&mut self, reg: &str, tmp: &str, op: &str, mut offset: u32) {
        while offset >= 1 {
            self.line(&format!(
                "shfl.sync.bfly.b32 {}, {}, {}, 31, 4294967295;",
                tmp, reg, offset
            ));
            self.line(&format!("{} {}, {}, {};", op, reg, reg, tmp));
            offset >>= 1;
        }
    }

    /// Packs 1 signed i8 (`s32`/`u32` low byte) per lane across 4 consecutive lanes into `out_u32`
    /// in `(lane & 3) == 0`.
    pub(super) fn emit_pack_4_i8_lanes(&mut self, q: &str, out_u32: &str, rtmp: &str) {
        self.line(&format!("shfl.sync.bfly.b32 {}, {}, 1, 31, 4294967295;", rtmp, q));
        self.line(&format!("bfi.b32 {}, {}, {}, 8, 8;", out_u32, rtmp, q));
        self.line(&format!("and.b32 {}, {}, 65535;", out_u32, out_u32));
        self.line(&format!("shfl.sync.bfly.b32 {}, {}, 2, 31, 4294967295;", rtmp, out_u32));
        self.line(&format!("bfi.b32 {}, {}, {}, 16, 16;", out_u32, rtmp, out_u32));
    }

    /// Emits `round_away_zero` (`(v >= 0) ? trunc(v + 0.5) : trunc(v - 0.5)`) clamped to `[-127, 127]`.
    pub(super) fn emit_round_i8(&mut self, dst_s32: &str, src_f32: &str, ftmp0: &str, ftmp1: &str, ptmp: &str) {
        self.line(&format!("setp.lt.f32 {}, {}, 0f00000000;", ptmp, src_f32));
        self.line(&format!(
            "selp.f32 {}, 0fBF000000, 0f3F000000, {};",
            ftmp0, ptmp
        ));
        self.line(&format!("add.f32 {}, {}, {};", ftmp1, src_f32, ftmp0));
        self.line(&format!("cvt.rzi.s32.f32 {}, {};", dst_s32, ftmp1));
        self.line(&format!("min.s32 {}, {}, 127;", dst_s32, dst_s32));
        self.line(&format!("max.s32 {}, {}, -127;", dst_s32, dst_s32));
    }

    /// Packs 4 signed i8 values (`s32` in low byte) from 4 lanes (`lane & 3 == 0..3`) into `uvec4`
    /// in lane `t_in_grp == 0` using two warp shuffles (`^1`, `^2`) for `st.global.v4.u32` (16 bytes).
    /// Input: `q0` (col `2*t`), `q1` (col `2*t+1`), `q2` (col `8+2*t`), `q3` (col `8+2*t+1`).
    /// Output in `t == 0`: `u0, u1, u2, u3` holding columns `0..3, 4..7, 8..11, 12..15`.
    pub(super) fn emit_pack_16_i8_lanes(
        &mut self,
        q0: &str,
        q1: &str,
        q2: &str,
        q3: &str,
        u0: &str,
        u1: &str,
        u2: &str,
        u3: &str,
        rtmp0: &str,
        rtmp1: &str,
    ) {
        // Pack 16-bit pairs locally: lo16 = (q0 & 0xff) | ((q1 & 0xff) << 8), hi16 = (q2 & 0xff) | ((q3 & 0xff) << 8)
        self.line(&format!("and.b32 {}, {}, 255;", rtmp0, q0));
        self.line(&format!("bfi.b32 {}, {}, {}, 8, 8;", rtmp0, q1, rtmp0));
        self.line(&format!("and.b32 {}, {}, 255;", rtmp1, q2));
        self.line(&format!("bfi.b32 {}, {}, {}, 8, 8;", rtmp1, q3, rtmp1));

        // Shuffle XOR 1: pair (t=0,1) and (t=2,3)
        self.line(&format!(
            "shfl.sync.bfly.b32 {}, {}, 1, 31, 4294967295;",
            u0, rtmp0
        ));
        self.line(&format!("bfi.b32 {}, {}, {}, 16, 16;", u0, u0, rtmp0));
        self.line(&format!(
            "shfl.sync.bfly.b32 {}, {}, 1, 31, 4294967295;",
            u2, rtmp1
        ));
        self.line(&format!("bfi.b32 {}, {}, {}, 16, 16;", u2, u2, rtmp1));

        // Shuffle XOR 2: bring t=2's u0, u2 into t=0's u1, u3
        self.line(&format!(
            "shfl.sync.bfly.b32 {}, {}, 2, 31, 4294967295;",
            u1, u0
        ));
        self.line(&format!(
            "shfl.sync.bfly.b32 {}, {}, 2, 31, 4294967295;",
            u3, u2
        ));
    }

    /// Emits exact orthogonal block Sylvester Hadamard transform `Q_128 = H_128 / sqrt(128)`
    /// over 128 contiguous f32 elements distributed across one warp as 4 consecutive elements per lane
    /// (`[4*lane + 0..3]`). Zero shared memory, zero barriers (`2` intra-thread + `5` `shfl.bfly` + `1/sqrt(128)`).
    pub(super) fn emit_fwht_128_4f(
        &mut self,
        f0: &str,
        f1: &str,
        f2: &str,
        f3: &str,
        lane: &str,
        t0: &str,
        t1: &str,
        t2: &str,
        rtmp: &str,
        ptmp: &str,
    ) {
        self.line(&format!(
            "add.f32 {}, {}, {}; sub.f32 {}, {}, {}; mov.f32 {}, {};",
            t0, f0, f1, f1, f0, f1, f0, t0
        ));
        self.line(&format!(
            "add.f32 {}, {}, {}; sub.f32 {}, {}, {}; mov.f32 {}, {};",
            t2, f2, f3, f3, f2, f3, f2, t2
        ));
        self.line(&format!(
            "add.f32 {}, {}, {}; sub.f32 {}, {}, {}; mov.f32 {}, {};",
            t0, f0, f2, f2, f0, f2, f0, t0
        ));
        self.line(&format!(
            "add.f32 {}, {}, {}; sub.f32 {}, {}, {}; mov.f32 {}, {};",
            t1, f1, f3, f3, f1, f3, f1, t1
        ));
        for mask in [1u32, 2, 4, 8, 16] {
            self.line(&format!(
                "and.b32 {}, {}, {}; setp.eq.u32 {}, {}, 0;",
                rtmp, lane, mask, ptmp, rtmp
            ));
            for r in [f0, f1, f2, f3] {
                self.line(&format!(
                    "shfl.sync.bfly.b32 {}, {}, {}, 31, 4294967295;",
                    t0, r, mask
                ));
                self.line(&format!(
                    "add.f32 {}, {}, {}; sub.f32 {}, {}, {}; selp.f32 {}, {}, {}, {};",
                    t1, r, t0, t2, t0, r, r, t1, t2, ptmp
                ));
            }
        }
        for r in [f0, f1, f2, f3] {
            self.line(&format!("mul.f32 {}, {}, 0f3DB504F3;", r, r));
        }
    }

    /// Scatters 4 contiguous float registers from `k4 = ltid + c*256` (`b = warp_id + c*8`)
    /// into `[128, B]` transposed layout in XOR-bank-swizzled `smem_dyn` (`[0..K-1]`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_rot128_scatter_v4(
        &mut self,
        c: usize,
        k4_reg: &str,
        k4_lim_reg: &str,
        b_reg: &str,
        regs: [&str; 4],
        tmp0: &str,
        tmp1: &str,
        tmp2: &str,
        p_valid: &str,
        rd_a: &str,
        rd_b: &str,
    ) {
        let sk = self.next_lbl(&format!("rot_sc_sk_{}", c));
        if c == 0 {
            self.line(&format!("mov.u32 {}, %ltid;", k4_reg));
        } else {
            self.line(&format!("add.u32 {}, %ltid, {};", k4_reg, c * 256));
        }
        self.line(&format!("setp.lt.u32 {}, {}, {};", p_valid, k4_reg, k4_lim_reg));
        self.line(&format!("@!{} bra {};", p_valid, sk));
        if c == 0 {
            self.line(&format!("mov.u32 {}, %warp_id;", tmp0));
        } else {
            self.line(&format!("add.u32 {}, %warp_id, {};", tmp0, c * 8));
        }
        self.line(&format!(
            "shl.b32 {}, %lane, 2; mad.lo.u32 {}, {}, {}, {};",
            tmp1, tmp1, tmp1, b_reg, tmp0
        ));
        for (i, reg) in regs.iter().enumerate() {
            self.line(&format!(
                "shr.u32 {}, {}, 7; and.b32 {}, {}, 7; shl.b32 {}, {}, 2; xor.b32 {}, {}, {};",
                tmp2, tmp1, tmp2, tmp2, tmp2, tmp2, tmp2, tmp1, tmp2
            ));
            self.line(&format!(
                "mul.wide.u32 {}, {}, 4; mov.u64 {}, smem_dyn; add.u64 {}, {}, {};",
                rd_a, tmp2, rd_b, rd_b, rd_b, rd_a
            ));
            self.line(&format!("st.shared.f32 [{}], {};", rd_b, reg));
            if i < 3 {
                self.line(&format!("add.u32 {}, {}, {};", tmp1, tmp1, b_reg));
            }
        }
        self.lbl(&sk);
    }

    /// Gathers 4 contiguous float elements from XOR-bank-swizzled `smem_dyn` (`k4 = ltid + c*256 < k4_lim_reg`)
    /// and runs `emit_fwht_128_4f` in place on `[r0, r1, r2, r3]` when valid (`k4_lim_reg % 32 == 0` -> warp-uniform).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_rot128_gather_v4_and_fwht(
        &mut self,
        c: usize,
        k4_reg: &str,
        k4_lim_reg: &str,
        regs: [&str; 4],
        tmp1: &str,
        tmp2: &str,
        p_valid: &str,
        rd_a: &str,
        rd_b: &str,
        fw_rtmp: &str,
        fw_ptmp: &str,
        skip_lbl: &str,
    ) {
        if c == 0 {
            self.line(&format!("mov.u32 {}, %ltid;", k4_reg));
        } else {
            self.line(&format!("add.u32 {}, %ltid, {};", k4_reg, c * 256));
        }
        self.line(&format!("setp.lt.u32 {}, {}, {};", p_valid, k4_reg, k4_lim_reg));
        self.line(&format!("@!{} bra {};", p_valid, skip_lbl));
        self.line(&format!("shl.b32 {}, {}, 2;", tmp1, k4_reg));
        self.line(&format!(
            "shr.u32 {}, {}, 7; and.b32 {}, {}, 7; shl.b32 {}, {}, 2; xor.b32 {}, {}, {};",
            tmp2, tmp1, tmp2, tmp2, tmp2, tmp2, tmp2, tmp1, tmp2
        ));
        self.line(&format!(
            "mul.wide.u32 {}, {}, 4; mov.u64 {}, smem_dyn; add.u64 {}, {}, {};",
            rd_a, tmp2, rd_b, rd_b, rd_b, rd_a
        ));
        self.line(&format!(
            "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{}];",
            regs[0], regs[1], regs[2], regs[3], rd_b
        ));
        self.emit_fwht_128_4f(
            regs[0], regs[1], regs[2], regs[3], "%lane", "%f16", "%f17", "%f18", fw_rtmp, fw_ptmp,
        );
    }
}

/// Emits CTA swizzle + thread/warp/lane coordinates shared by Tensor Core GEMMs.
pub(super) fn emit_decode_wg_lin(
    p: &mut PtxBuf,
    bm: u32,
    bn: u32,
    m_reg: &str,
    n_reg: &str,
    exit_lbl: &str,
    grp_cap: u32,
) {
    p.line(&format!("min.u32 %grp_m, %m_tiles, {};", grp_cap));
    p.line("max.u32 %grp_m, %grp_m, 1;");
    p.line("mul.lo.u32 %tpg, %grp_m, %n_tiles;");
    p.line("setp.eq.u32 %p0, %tpg, 0;");
    p.line(&format!("@{} bra {};", "%p0", exit_lbl));
    p.line("div.u32 %grp_idx, %wg_lin, %tpg;");
    p.line("mul.lo.u32 %first_m, %grp_idx, %grp_m;");
    p.line("sub.u32 %rem_m, %m_tiles, %first_m;");
    p.line("min.u32 %cur_grp_m, %rem_m, %grp_m;");
    p.line("rem.u32 %in_grp, %wg_lin, %tpg;");
    p.line("rem.u32 %m_tile_off, %in_grp, %cur_grp_m;");
    p.line("add.u32 %m_tile, %first_m, %m_tile_off;");
    p.line("div.u32 %n_tile, %in_grp, %cur_grp_m;");
    p.line(&format!("mul.lo.u32 %m_base, %m_tile, {};", bm));
    p.line(&format!("mul.lo.u32 %n_base, %n_tile, {};", bn));
    p.line(&format!("setp.ge.u32 %p0, %m_base, {};", m_reg));
    p.line(&format!("setp.ge.u32 %p1, %n_base, {};", n_reg));
    p.line("or.pred %p0, %p0, %p1;");
    p.line(&format!("@%p0 bra {};", exit_lbl));
}

pub(super) fn emit_cta_swizzle_and_ids(
    p: &mut PtxBuf,
    bm: u32,
    bn: u32,
    warps_n: u32,
    m_reg: &str,
    n_reg: &str,
    exit_lbl: &str,
    grp_cap: u32,
) {
    p.line("mov.u32 %ltid, %tid.x;");
    p.line("mov.u32 %cta_x, %ctaid.x;");
    p.line("mov.u32 %cta_y, %ctaid.y;");
    p.line(&format!("add.u32 %m_tiles, {}, {};", m_reg, bm - 1));
    p.line(&format!("div.u32 %m_tiles, %m_tiles, {};", bm));
    p.line(&format!("add.u32 %n_tiles, {}, {};", n_reg, bn - 1));
    p.line(&format!("div.u32 %n_tiles, %n_tiles, {};", bn));
    p.line("mad.lo.u32 %wg_lin, %cta_y, %n_tiles, %cta_x;");
    emit_decode_wg_lin(p, bm, bn, m_reg, n_reg, exit_lbl, grp_cap);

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
}

pub(super) fn emit_compute_x_sc(p: &mut PtxBuf, m_reg: &str, k_reg: &str, out_rd: &str) {
    p.line(&format!("ld.param.u64 {}, [p_x_i8_ptr];", out_rd));
    p.line(&format!("mul.wide.u32 %rd0, {}, {};", m_reg, k_reg));
    p.line("add.u64 %rd0, %rd0, 255;");
    p.line("and.b64 %rd0, %rd0, -256;");
    p.line(&format!("add.u64 {}, {}, %rd0;", out_rd, out_rd));
}

/// Recomputes warp/lane coordinates from `%tid.x` inside rare branches/epilogues
/// so 5-7 scalar registers do not remain live across the entire K-loop.
pub(super) fn emit_warp_tile_ids(p: &mut PtxBuf, warps_n: u32) {
    p.line("mov.u32 %r28, %tid.x;");
    p.line("shr.u32 %warp_id, %r28, 5;");
    p.line("and.b32 %lane, %r28, 31;");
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
}

/// Emits `ldmatrix.m8n8.x4` + `mma.sync` (`m8n8k16` on `sm_75`, `m16n8k32` on `sm_80+`)
/// for a `[16 x 16]` tile using preloaded `{a0,a1,a2,a3}` and `{b0,b1,b2,b3}`.
pub(super) fn emit_mma_16x16x32(
    p: &mut PtxBuf,
    is_ampere_plus: bool,
    c: [&str; 8],
    a: [&str; 4],
    b: [&str; 4],
) {
    if is_ampere_plus {
        p.line(&format!(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{{}, {}, {}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}}};",
            c[0], c[1], c[4], c[5], a[0], a[1], a[2], a[3], b[0], b[2], c[0], c[1], c[4], c[5]
        ));
        p.line(&format!(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{{}, {}, {}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}}};",
            c[2], c[3], c[6], c[7], a[0], a[1], a[2], a[3], b[1], b[3], c[2], c[3], c[6], c[7]
        ));
    } else {
        // Group all k=0..15 m8n8k16 ops before all k=16..31 ops so each accumulator pair
        // has 4x deeper instruction gap before its RAW dependency.
        // k=0..15: m0n0, m0n8, m8n0, m8n8
        p.line(&format!(
            "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {{{}, {}}}, {{{}}}, {{{}}}, {{{}, {}}};",
            c[0], c[1], a[0], b[0], c[0], c[1]
        ));
        p.line(&format!(
            "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {{{}, {}}}, {{{}}}, {{{}}}, {{{}, {}}};",
            c[2], c[3], a[0], b[1], c[2], c[3]
        ));
        p.line(&format!(
            "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {{{}, {}}}, {{{}}}, {{{}}}, {{{}, {}}};",
            c[4], c[5], a[1], b[0], c[4], c[5]
        ));
        p.line(&format!(
            "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {{{}, {}}}, {{{}}}, {{{}}}, {{{}, {}}};",
            c[6], c[7], a[1], b[1], c[6], c[7]
        ));
        // k=16..31: m0n0, m0n8, m8n0, m8n8
        p.line(&format!(
            "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {{{}, {}}}, {{{}}}, {{{}}}, {{{}, {}}};",
            c[0], c[1], a[2], b[2], c[0], c[1]
        ));
        p.line(&format!(
            "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {{{}, {}}}, {{{}}}, {{{}}}, {{{}, {}}};",
            c[2], c[3], a[2], b[3], c[2], c[3]
        ));
        p.line(&format!(
            "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {{{}, {}}}, {{{}}}, {{{}}}, {{{}, {}}};",
            c[4], c[5], a[3], b[2], c[4], c[5]
        ));
        p.line(&format!(
            "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {{{}, {}}}, {{{}}}, {{{}}}, {{{}, {}}};",
            c[6], c[7], a[3], b[3], c[6], c[7]
        ));
    }
}

/// Emits bank-conflict-free XOR swizzle on 16-byte K offset (`kbyte_reg`) inside a K-stage
/// with zero row padding (`stride == bk`), matching `ldmatrix.m8n8.x4` and `st.shared.v4`.
#[inline]
pub(super) fn emit_xor_swizzle_k16(
    p: &mut PtxBuf,
    bk: u32,
    row_reg: &str,
    kbyte_reg: &str,
    t0: &str,
    t1: &str,
) {
    if bk >= 64 {
        p.line(&format!("and.b32 {}, {}, 2; shl.b32 {}, {}, 4;", t0, row_reg, t0, t0));
        p.line(&format!("and.b32 {}, {}, 4; shl.b32 {}, {}, 2;", t1, row_reg, t1, t1));
        p.line(&format!(
            "xor.b32 {}, {}, {}; xor.b32 {}, {}, {};",
            kbyte_reg, kbyte_reg, t0, kbyte_reg, kbyte_reg, t1
        ));
    } else {
        p.line(&format!("and.b32 {}, {}, 4; shl.b32 {}, {}, 2;", t0, row_reg, t0, t0));
        p.line(&format!("xor.b32 {}, {}, {};", kbyte_reg, kbyte_reg, t0));
    }
}

/// Precomputes the warp-lane SMEM XOR swizzle mask (`0, 16, 32, 48`) from `lane & 15`,
/// invariant across all `16x16` sub-tiles (`ti * 16`, `tj * 16`, `warp * 16`).
#[inline]
pub(super) fn emit_ldm_swizzle_mask(
    p: &mut PtxBuf,
    bk: u32,
    lane15_reg: &str,
    mask_reg: &str,
    tmp_reg: &str,
) {
    if bk >= 64 {
        p.line(&format!(
            "and.b32 {}, {}, 2; shl.b32 {}, {}, 4;",
            mask_reg, lane15_reg, mask_reg, mask_reg
        ));
        p.line(&format!(
            "and.b32 {}, {}, 4; shl.b32 {}, {}, 2;",
            tmp_reg, lane15_reg, tmp_reg, tmp_reg
        ));
        p.line(&format!("xor.b32 {}, {}, {};", mask_reg, mask_reg, tmp_reg));
    } else {
        p.line(&format!(
            "and.b32 {}, {}, 4; shl.b32 {}, {}, 2;",
            mask_reg, lane15_reg, mask_reg, mask_reg
        ));
    }
}

/// Emits a full `(tm x tn)` grid of `16x16x32` MMA tiles from preloaded `%afrag[0..tm*4]` and
/// `%bfrag[0..tn*4]`. On `sm_75`, issues all `k=0..15` ops across the entire `(tm x tn)` grid
/// before all `k=16..31` ops to maximize Tensor Core pipeline ILP and hide accumulator RAW latency.
pub(super) fn emit_mma_16x16x32_grid(
    p: &mut PtxBuf,
    is_ampere_plus: bool,
    tm: u32,
    tn: u32,
    acc_prefix: &str,
) {
    emit_mma_16x16x32_grid_ex(p, is_ampere_plus, tm, tn, "%afrag", "%bfrag", acc_prefix);
}

pub(super) fn emit_mma_16x16x32_grid_sm75_half(
    p: &mut PtxBuf,
    tm: u32,
    tn: u32,
    a_prefix: &str,
    b_prefix: &str,
    acc_prefix: &str,
    k_hi: bool,
) {
    let base_k = if k_hi { 2 } else { 0 };
    for ti in 0..tm {
        let ao = (ti * 4) as usize;
        for tj in 0..tn {
            let bo = (tj * 4) as usize;
            let co = ((ti * tn + tj) * 8) as usize;
            for &(m_off, n_off, c_idx) in
                &[(0usize, 0usize, 0usize), (0, 1, 2), (1, 0, 4), (1, 1, 6)]
            {
                let a = format!("{}{}", a_prefix, ao + base_k + m_off);
                let b = format!("{}{}", b_prefix, bo + base_k + n_off);
                let c0 = format!("{}{}", acc_prefix, co + c_idx);
                let c1 = format!("{}{}", acc_prefix, co + c_idx + 1);
                p.line(&format!(
                    "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {{{}, {}}}, {{{}}}, {{{}}}, {{{}, {}}};",
                    c0, c1, a, b, c0, c1
                ));
            }
        }
    }
}

pub(super) fn emit_mma_16x16x32_dual_grid_sm75_half(
    p: &mut PtxBuf,
    tm: u32,
    tn: u32,
    accg_prefix: &str,
    accu_prefix: &str,
    k_hi: bool,
) {
    let base_k = if k_hi { 2 } else { 0 };
    for ti in 0..tm {
        let ao = (ti * 4) as usize;
        for tj in 0..tn {
            let bo = (tj * 4) as usize;
            let co = ((ti * tn + tj) * 8) as usize;
            for &(m_off, n_off, c_idx) in
                &[(0usize, 0usize, 0usize), (0, 1, 2), (1, 0, 4), (1, 1, 6)]
            {
                let a = format!("%afrag{}", ao + base_k + m_off);
                let bg = format!("%bgfrag{}", bo + base_k + n_off);
                let bu = format!("%bufrag{}", bo + base_k + n_off);
                let cg0 = format!("{}{}", accg_prefix, co + c_idx);
                let cg1 = format!("{}{}", accg_prefix, co + c_idx + 1);
                let cu0 = format!("{}{}", accu_prefix, co + c_idx);
                let cu1 = format!("{}{}", accu_prefix, co + c_idx + 1);
                p.line(&format!(
                    "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {{{}, {}}}, {{{}}}, {{{}}}, {{{}, {}}};",
                    cg0, cg1, a, bg, cg0, cg1
                ));
                p.line(&format!(
                    "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {{{}, {}}}, {{{}}}, {{{}}}, {{{}, {}}};",
                    cu0, cu1, a, bu, cu0, cu1
                ));
            }
        }
    }
}

pub(super) fn emit_mma_16x16x32_grid_ex(
    p: &mut PtxBuf,
    is_ampere_plus: bool,
    tm: u32,
    tn: u32,
    a_prefix: &str,
    b_prefix: &str,
    acc_prefix: &str,
) {
    if is_ampere_plus {
        for ti in 0..tm {
            let ao = (ti * 4) as usize;
            for tj in 0..tn {
                let bo = (tj * 4) as usize;
                let co = ((ti * tn + tj) * 8) as usize;
                emit_mma_16x16x32(
                    p,
                    true,
                    [
                        &format!("{}{}", acc_prefix, co),
                        &format!("{}{}", acc_prefix, co + 1),
                        &format!("{}{}", acc_prefix, co + 2),
                        &format!("{}{}", acc_prefix, co + 3),
                        &format!("{}{}", acc_prefix, co + 4),
                        &format!("{}{}", acc_prefix, co + 5),
                        &format!("{}{}", acc_prefix, co + 6),
                        &format!("{}{}", acc_prefix, co + 7),
                    ],
                    [
                        &format!("{}{}", a_prefix, ao),
                        &format!("{}{}", a_prefix, ao + 1),
                        &format!("{}{}", a_prefix, ao + 2),
                        &format!("{}{}", a_prefix, ao + 3),
                    ],
                    [
                        &format!("{}{}", b_prefix, bo),
                        &format!("{}{}", b_prefix, bo + 1),
                        &format!("{}{}", b_prefix, bo + 2),
                        &format!("{}{}", b_prefix, bo + 3),
                    ],
                );
            }
        }
        return;
    }

    for k_hi in [false, true] {
        emit_mma_16x16x32_grid_sm75_half(p, tm, tn, a_prefix, b_prefix, acc_prefix, k_hi);
    }
}

/// Emits dual-output (Gate + Up) `(tm x tn)` MMA grid sharing `%afrag[0..tm*4]` against preloaded
/// `%bgfrag[0..tn*4]` and `%bufrag[0..tn*4]`. On `sm_75`, issues all Gate+Up `k=0..15` ops before `k=16..31`.
pub(super) fn emit_mma_16x16x32_dual_grid(
    p: &mut PtxBuf,
    is_ampere_plus: bool,
    tm: u32,
    tn: u32,
    accg_prefix: &str,
    accu_prefix: &str,
) {
    if is_ampere_plus {
        for ti in 0..tm {
            let ao = (ti * 4) as usize;
            for tj in 0..tn {
                let bo = (tj * 4) as usize;
                let co = ((ti * tn + tj) * 8) as usize;
                for (acc_prefix, b_prefix) in [(accg_prefix, "%bgfrag"), (accu_prefix, "%bufrag")] {
                    emit_mma_16x16x32(
                        p,
                        true,
                        [
                            &format!("{}{}", acc_prefix, co),
                            &format!("{}{}", acc_prefix, co + 1),
                            &format!("{}{}", acc_prefix, co + 2),
                            &format!("{}{}", acc_prefix, co + 3),
                            &format!("{}{}", acc_prefix, co + 4),
                            &format!("{}{}", acc_prefix, co + 5),
                            &format!("{}{}", acc_prefix, co + 6),
                            &format!("{}{}", acc_prefix, co + 7),
                        ],
                        [
                            &format!("%afrag{}", ao),
                            &format!("%afrag{}", ao + 1),
                            &format!("%afrag{}", ao + 2),
                            &format!("%afrag{}", ao + 3),
                        ],
                        [
                            &format!("{}{}", b_prefix, bo),
                            &format!("{}{}", b_prefix, bo + 1),
                            &format!("{}{}", b_prefix, bo + 2),
                            &format!("{}{}", b_prefix, bo + 3),
                        ],
                    );
                }
            }
        }
        return;
    }

    for k_hi in [false, true] {
        emit_mma_16x16x32_dual_grid_sm75_half(p, tm, tn, accg_prefix, accu_prefix, k_hi);
    }
}

pub(super) fn emit_clk_decls(p: &mut PtxBuf) {
    p.line(".reg .pred %p_clk, %p_clk_tmp;");
    p.line(".reg .u32 %clk_zero, %clk_tmp, %clk_val, %clk_gmem, %clk_smem, %clk_alu, %clk_mma, %clk_bar, %clk_t0, %clk_t1, %clk_dt;");
    p.line(".reg .u64 %rd_clk, %clk_t64;");
}

pub(super) fn emit_clk_init(p: &mut PtxBuf) {
    p.line("ld.param.u64 %rd_clk, [p_clock_prof_ptr];");
    p.line("setp.ne.u64 %p_clk_tmp, %rd_clk, 0;");
    p.line("setp.eq.u32 %p_clk, %ltid, 0;");
    p.line("and.pred %p_clk, %p_clk, %p_clk_tmp;");
    p.line("ld.param.u32 %clk_zero, [p_flags];");
    p.line("shr.u32 %clk_zero, %clk_zero, 31;");
    p.line("mov.u32 %clk_gmem, 0; mov.u32 %clk_smem, 0; mov.u32 %clk_alu, 0; mov.u32 %clk_mma, 0; mov.u32 %clk_bar, 0;");
    p.line("mov.u32 %clk_t0, 0; mov.u32 %clk_t1, 0;");
}

#[inline]
pub(super) fn emit_clk_pin_start_u32(p: &mut PtxBuf, t_reg: &str, live_u32_reg: &str) {
    p.line(&format!("mov.u32 {}, %clock;", t_reg));
    p.line(&format!("and.b32 %clk_tmp, {}, %clk_zero;", t_reg));
    p.line(&format!("add.u32 {}, {}, %clk_tmp;", live_u32_reg, live_u32_reg));
}

pub(super) fn emit_clk_end_b32(p: &mut PtxBuf, dst_t: &str, start_t: &str, acc_reg: &str, regs: &[String]) {
    p.line("mov.u32 %clk_tmp, 0;");
    for r in regs {
        p.line(&format!("mov.b32 %clk_val, {};", r));
        p.line("xor.b32 %clk_tmp, %clk_tmp, %clk_val;");
    }
    p.line("and.b32 %clk_tmp, %clk_tmp, %clk_zero;");
    p.line("setp.eq.u32 %p_clk_tmp, %clk_tmp, 0;");
    p.line(&format!("@%p_clk_tmp mov.u32 {}, %clock;", dst_t));
    p.line(&format!("sub.u32 %clk_dt, {}, {};", dst_t, start_t));
    p.line(&format!("@%p_clk add.u32 {}, {}, %clk_dt;", acc_reg, acc_reg));
}

#[inline]
pub(super) fn emit_clk_add_now(p: &mut PtxBuf, dst_t: &str, start_t: &str, acc_reg: &str) {
    p.line(&format!("mov.u32 {}, %clock;", dst_t));
    p.line(&format!("sub.u32 %clk_dt, {}, {};", dst_t, start_t));
    p.line(&format!("@%p_clk add.u32 {}, {}, %clk_dt;", acc_reg, acc_reg));
}

pub(super) fn emit_clk_flush(p: &mut PtxBuf, family_idx: u32) {
    let lbl = p.next_lbl("clk_skip_flush");
    let base_off = family_idx * 40;
    p.line(&format!("@!%p_clk bra {};", lbl));
    p.line("ld.param.u64 %rd_clk, [p_clock_prof_ptr];");
    for (idx, reg) in ["%clk_gmem", "%clk_smem", "%clk_alu", "%clk_mma", "%clk_bar"]
        .iter()
        .enumerate()
    {
        p.line(&format!("cvt.u64.u32 %clk_t64, {};", reg));
        p.line(&format!(
            "atom.global.add.u64 %clk_t64, [%rd_clk+{}], %clk_t64;",
            base_off + (idx as u32) * 8
        ));
    }
    p.lbl(&lbl);
}

