// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Single-layer transformer forward pass recording (attention, FlashAttention, and FFN SwiGLU).

use std::ffi::c_void;

use crate::gpu::cuda_sys::*;
use crate::gpu::memory::{align_up_u64, GpuWeightKind, L1SliceTarget};
use crate::gpu::profiler::{DispatchCategory, GpuDispatchTelemetry, QUERIES_PER_LAYER};
use crate::gpu::ptx_kernels::{
    flash_attn_tc_dyn_smem_bytes_for_profile, gemm_tc_dyn_smem_bytes_for_profile,
    CUDA_QKNORM_ROPE_THREADS, GEMM_GATE_UP_SWIGLU_ROW_M32N32_CFG,
    GEMM_GATE_UP_SWIGLU_TC_M16_CFG, GEMM_GATE_UP_SWIGLU_TC_M32N64_CFG,
    GEMM_GATE_UP_SWIGLU_TC_M64N64_CFG, GEMM_GATE_UP_SWIGLU_TC_M64_CFG,
    GEMM_GATE_UP_SWIGLU_TC_M64_SK_CFG, GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG,
    GEMM_GATE_UP_SWIGLU_TC_ROW_M64N128_CFG,
};
use crate::gpu::imma_act_flags_for_k;

use super::engine::{prefer_swiglu_m64n128_tile, CudaGpuEngine};
use super::functions::CudaClockFunctions;

impl CudaGpuEngine {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_layer_forward(
        &self,
        stream: CUstream,
        layer_idx: usize,
        layer_vram_ptr: u64,
        seq_len: usize,
        kv_len: usize,
        kv_stride: usize,
        kv_write_offset: usize,
        pos_offset: usize,
        q_pos_ptr: u64,
        kv_blocked_ptr: u64,
        doc_span_ptr: u64,
        mask_type: u32,
        attn_weights_ptr: u64,
        l1_target: L1SliceTarget,
        factor_l0_opt: Option<(usize, u64)>,
        input_bf16_ptr: u64,
        attn_norm_prefused: bool,
        allow_next_norm_fuse: bool,
        next_needs_norm_f32: bool,
        final_pool: Option<(usize, bool, u64)>,
        stamp_events: bool,
        clock_prof_ptr: u64,
        dispatch_tel: Option<&mut GpuDispatchTelemetry>,
    ) -> (bool, bool) {
        self.record_layer_forward_impl(
            stream,
            layer_idx,
            layer_vram_ptr,
            self.scratch.x_bda,
            seq_len,
            kv_len,
            kv_stride,
            kv_write_offset,
            pos_offset,
            q_pos_ptr,
            kv_blocked_ptr,
            doc_span_ptr,
            mask_type,
            attn_weights_ptr,
            l1_target,
            false,
            factor_l0_opt,
            input_bf16_ptr,
            attn_norm_prefused,
            allow_next_norm_fuse,
            next_needs_norm_f32,
            final_pool,
            stamp_events,
            clock_prof_ptr,
            dispatch_tel,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_layer_forward_impl(
        &self,
        stream: CUstream,
        layer_idx: usize,
        layer_vram_ptr: u64,
        x_base_ptr: u64,
        seq_len: usize,
        kv_len: usize,
        kv_stride: usize,
        kv_write_offset: usize,
        pos_offset: usize,
        q_pos_ptr: u64,
        kv_blocked_ptr: u64,
        doc_span_ptr: u64,
        mask_type: u32,
        attn_weights_ptr: u64,
        l1_target: L1SliceTarget,
        kv_only_populate: bool,
        factor_l0_opt: Option<(usize, u64)>,
        input_bf16_ptr: u64,
        attn_norm_prefused: bool,
        allow_next_norm_fuse: bool,
        next_needs_norm_f32: bool,
        final_pool: Option<(usize, bool, u64)>,
        stamp_events: bool,
        clock_prof_ptr: u64,
        mut dispatch_tel: Option<&mut GpuDispatchTelemetry>,
    ) -> (bool, bool) {
        let api = &self.ctx.api;
        let fns = &self.ctx.fns;
        let clock_ctx: Option<(&CudaClockFunctions, u64)> = if clock_prof_ptr != 0 {
            self.ctx.clock_fns().ok().map(|cf| (cf, clock_prof_ptr))
        } else {
            None
        };
        let plan = &self.layer_plans[layer_idx];
        let nb = &self.meta.layers[layer_idx];
        let sc = &self.scratch;
        let (l0_u, l0_utok_ptr) = if layer_idx == 0 {
            factor_l0_opt.unwrap_or((seq_len, 0))
        } else {
            (seq_len, 0)
        };
        let factor_l0 = layer_idx == 0 && l0_utok_ptr != 0;
        let n1_p_target = l1_target.single_target();
        let l1_multi = match l1_target {
            L1SliceTarget::Multi {
                count,
                target_idx_bda,
                q_slice_pos_bda,
                doc_span_bda,
            } => Some((count, target_idx_bda, q_slice_pos_bda, doc_span_bda)),
            _ => None,
        };
        let can_reuse_norm_i8 = !factor_l0 && self.d_model % 128 == 0 && self.q_dim % 16 == 0;
        let cls_l1_m1 = !kv_only_populate
            && !factor_l0
            && !attn_norm_prefused
            && n1_p_target == Some(0)
            && mask_type == 0
            && doc_span_ptr == 0
            && attn_weights_ptr == 0
            && q_pos_ptr == 0;
        let use_sliced_qkv = l1_target.is_active() && !cls_l1_m1;
        let eff_kv_seq_len = if cls_l1_m1 { 1usize } else { seq_len };
        let eff_kv_len = if cls_l1_m1 { kv_write_offset + 1 } else { kv_len };
        let kv_proj_m = if factor_l0 { l0_u } else { eff_kv_seq_len };
        let m_u32 = eff_kv_seq_len as u32;
        let m_active = match l1_target {
            L1SliceTarget::Single(_) => 1usize,
            L1SliceTarget::Multi { count, .. } => count,
            L1SliceTarget::None => seq_len,
        };
        let m_active_u32 = m_active as u32;
        let p_target = n1_p_target.unwrap_or(0);
        let x_active_ptr = match l1_target {
            L1SliceTarget::Single(p_t) => x_base_ptr + (p_t * self.d_model * 4) as u64,
            L1SliceTarget::Multi { .. } => sc.x_collapse_bda,
            L1SliceTarget::None => x_base_ptr,
        };
        let norm_f32_q_ptr = if n1_p_target.is_some() {
            sc.norm_f32_bda + (p_target * self.d_model * 4) as u64
        } else {
            sc.norm_f32_bda
        };

        let ev_base = layer_idx * (QUERIES_PER_LAYER as usize);
        let stamp = |off: usize| {
            if stamp_events {
                self.prof_events.record(api, stream, ev_base + off);
            }
        };

        let imma_per_row = self.effective_imma_per_row();
        let (dmodel_norm_i8_bit, dmodel_gemm_flags, dmodel_qkv_flags, dmodel_gu_flags) =
            imma_act_flags_for_k(self.d_model, imma_per_row);
        let qkv_norm_xform = (if self.fwht_qkv { 4096u32 } else { 0 })
            | (if self.fwht_qkv_2pass { 65536u32 } else { 0 })
            | (if self.fold_attn_gamma { 8192u32 } else { 0 });
        let ffn_norm_xform = (if self.fwht_gate_up { 4096u32 } else { 0 })
            | (if self.fwht_gate_up_2pass { 65536u32 } else { 0 })
            | (if self.fold_ffn_gamma { 8192u32 } else { 0 });

        stamp(0); // 0..1: prefetch
        stamp(1); // 1..2: attn_norm
        if factor_l0 {
            let flags = 256u32 | dmodel_norm_i8_bit | qkv_norm_xform | 64u32 | 128u32;
            self.dispatch_rmsnorm(
                stream,
                input_bf16_ptr,
                sc.x_collapse_bda,
                nb.attn_norm,
                sc.norm_f32_bda,
                sc.norm_f16_bda,
                l0_u as u32,
                self.d_model as u32,
                flags,
                clock_ctx,
                &mut dispatch_tel,
            );
            // Expand [U, D] -> [N, D] into `x_base_ptr` for residual add & optional L=1 gather.
            self.dispatch_rmsnorm_mapped(
                stream,
                x_base_ptr,
                sc.x_collapse_bda,
                0,
                0,
                0,
                m_u32,
                self.d_model as u32,
                8u32 | 16384u32,
                l0_utok_ptr,
                clock_ctx,
                &mut dispatch_tel,
            );
        } else if !attn_norm_prefused || input_bf16_ptr != 0 {
            if self.post_norm {
                let mut flags = 16u32
                    | 256u32
                    | dmodel_norm_i8_bit
                    | (if self.fwht_qkv { 4096u32 } else { 0 })
                    | (if self.fwht_qkv_2pass { 65536u32 } else { 0 });
                let mut out_f32_arg = 0u64;
                if use_sliced_qkv && n1_p_target.is_some() && !can_reuse_norm_i8 {
                    flags |= 4u32;
                    out_f32_arg = sc.norm_f32_bda;
                }
                self.dispatch_rmsnorm(
                    stream,
                    x_base_ptr,
                    0,
                    0,
                    out_f32_arg,
                    sc.norm_f16_bda,
                    m_u32,
                    self.d_model as u32,
                    flags,
                    clock_ctx,
                    &mut dispatch_tel,
                );
            } else if self.use_layer_norm {
                let mut flags = 256u32 | dmodel_norm_i8_bit | (if self.fwht_qkv { 4096u32 } else { 0 });
                if use_sliced_qkv && n1_p_target.is_some() && !can_reuse_norm_i8 {
                    flags |= 4u32;
                }
                self.dispatch_layernorm(
                    stream,
                    x_base_ptr,
                    0,
                    nb.attn_norm,
                    nb.attn_norm_bias,
                    sc.norm_f32_bda,
                    sc.norm_f16_bda,
                    m_u32,
                    self.d_model as u32,
                    flags,
                    clock_ctx,
                    &mut dispatch_tel,
                );
            } else {
                let mut flags = 256u32 | dmodel_norm_i8_bit | qkv_norm_xform;
                let src_x = if input_bf16_ptr != 0 {
                    flags |= 64u32 | 128u32; // x_is_bf16 | write_x_f32_to_res
                    input_bf16_ptr
                } else {
                    x_base_ptr
                };
                if use_sliced_qkv && n1_p_target.is_some() && !can_reuse_norm_i8 {
                    // Only needed if L-1 Q slice must quantize M=1 from norm_f32_bda
                    flags |= 4u32;
                }
                self.dispatch_rmsnorm(
                    stream,
                    src_x,
                    if input_bf16_ptr != 0 { x_base_ptr } else { 0 },
                    nb.attn_norm,
                    sc.norm_f32_bda,
                    sc.norm_f16_bda,
                    m_u32,
                    self.d_model as u32,
                    flags,
                    clock_ctx,
                    &mut dispatch_tel,
                );
            }
        }

        let use_f16_q = self.head_dim == 64 || self.head_dim == 128 || self.head_dim == 256;
        stamp(2); // 2..3: qkv_kv_or_fused
        let (q_sk, kv_sk, q_in_ptr, k_in_ptr, v_in_ptr) = if use_sliced_qkv {
            let defer_kv_sk = use_f16_q && l1_multi.is_none_or(|(b_cnt, ..)| b_cnt <= 4);
            let k_slice_bytes = u64::from(self.kv_dim as u32) * 4u64;
            let can_defer_1tok_kv = defer_kv_sk && self.splitk_partial_buf.bytes >= k_slice_bytes * 16 + 512;
            let (kv_sk, k_in_ptr, v_in_ptr, kv_part_end) = if kv_proj_m > 1 {
                let (sk, _, k_p, v_p) = self.dispatch_qkv_i8_to_ex(
                    stream,
                    layer_vram_ptr,
                    plan,
                    nb,
                    sc.norm_f16_bda,
                    sc.q_bda,
                    kv_proj_m,
                    0,
                    self.kv_dim as u32,
                    self.kv_dim as u32,
                    dmodel_qkv_flags,
                    defer_kv_sk,
                    clock_ctx,
                    &mut dispatch_tel,
                );
                let end = if sk > 1 {
                    align_up_u64(
                        self.splitk_partial_buf.ptr
                            + u64::from(sk) * (kv_proj_m as u64) * u64::from(self.kv_dim as u32) * 8u64,
                        256,
                    )
                } else {
                    self.splitk_partial_buf.ptr
                };
                (sk, k_p, v_p, end)
            } else if can_defer_1tok_kv {
                let (_, k_sk, k_part_ptr) = self.dispatch_matmul_i8_with_norm_ex(
                    stream,
                    layer_vram_ptr,
                    &plan.k,
                    kv_proj_m,
                    sc.norm_f16_bda,
                    0,
                    dmodel_gemm_flags,
                    nb.k_bias,
                    sc.k_tm_bda,
                    false,
                    None,
                    Some(self.splitk_partial_buf.ptr),
                    None,
                    clock_ctx,
                    &mut dispatch_tel,
                );
                let k_end = if k_sk > 1 {
                    align_up_u64(self.splitk_partial_buf.ptr + u64::from(k_sk) * k_slice_bytes, 256)
                } else {
                    self.splitk_partial_buf.ptr
                };
                let (_, v_sk, v_part_ptr) = self.dispatch_matmul_i8_with_norm_ex(
                    stream,
                    layer_vram_ptr,
                    &plan.v,
                    kv_proj_m,
                    sc.norm_f16_bda,
                    0,
                    dmodel_gemm_flags,
                    nb.v_bias,
                    sc.v_tm_bda,
                    false,
                    None,
                    if k_sk > 1 { Some(k_end) } else { Some(self.splitk_partial_buf.ptr) },
                    None,
                    clock_ctx,
                    &mut dispatch_tel,
                );
                debug_assert_eq!(k_sk, v_sk);
                let v_end = if v_sk > 1 {
                    align_up_u64(v_part_ptr + u64::from(v_sk) * k_slice_bytes, 256)
                } else {
                    k_end
                };
                (
                    k_sk,
                    if k_sk > 1 { k_part_ptr } else { sc.k_tm_bda },
                    if v_sk > 1 { v_part_ptr } else { sc.v_tm_bda },
                    v_end,
                )
            } else {
                self.dispatch_matmul_i8(
                    stream,
                    layer_vram_ptr,
                    &plan.k,
                    kv_proj_m,
                    sc.norm_f16_bda,
                    dmodel_gemm_flags,
                    nb.k_bias,
                    sc.k_tm_bda,
                    false,
                    clock_ctx,
                    &mut dispatch_tel,
                );
                self.dispatch_matmul_i8(
                    stream,
                    layer_vram_ptr,
                    &plan.v,
                    kv_proj_m,
                    sc.norm_f16_bda,
                    dmodel_gemm_flags,
                    nb.v_bias,
                    sc.v_tm_bda,
                    false,
                    clock_ctx,
                    &mut dispatch_tel,
                );
                (1u32, sc.k_tm_bda, sc.v_tm_bda, self.splitk_partial_buf.ptr)
            };
            stamp(3); // 3..4: qkv_q_sliced (M = B)
            let q_i8_ptr = sc.norm_q8_bda;
            let q_out_ptr = if use_f16_q { sc.q_u_bda } else { sc.q_bda };
            let (q_sk, q_in_ptr) = if let Some((b_cnt, target_idx_bda, _, _)) = l1_multi {
                let q_map_gamma = if self.post_norm { 0 } else { nb.attn_norm };
                let q_map_flags = if self.post_norm {
                    16u32
                        | 128u32
                        | 256u32
                        | dmodel_norm_i8_bit
                        | (if self.fwht_qkv { 4096u32 } else { 0 })
                        | (if self.fwht_qkv_2pass { 65536u32 } else { 0 })
                } else {
                    128u32 | 256u32 | dmodel_norm_i8_bit | qkv_norm_xform
                };
                self.dispatch_rmsnorm_mapped(
                    stream,
                    x_base_ptr,
                    sc.x_collapse_bda,
                    q_map_gamma,
                    0,
                    q_i8_ptr,
                    b_cnt as u32,
                    self.d_model as u32,
                    q_map_flags,
                    target_idx_bda,
                    clock_ctx,
                    &mut dispatch_tel,
                );
                if use_f16_q && b_cnt <= 4 {
                    let (_, sk, qp) = self.dispatch_matmul_i8_with_norm_ex(
                        stream,
                        layer_vram_ptr,
                        &plan.q,
                        b_cnt,
                        q_i8_ptr,
                        0,
                        dmodel_gemm_flags,
                        nb.q_bias,
                        q_out_ptr,
                        false,
                        None,
                        Some(kv_part_end),
                        None,
                        clock_ctx,
                        &mut dispatch_tel,
                    );
                    (sk, if sk > 1 { qp } else { q_out_ptr })
                } else {
                    self.dispatch_matmul_i8(
                        stream,
                        layer_vram_ptr,
                        &plan.q,
                        b_cnt,
                        q_i8_ptr,
                        dmodel_gemm_flags,
                        nb.q_bias,
                        q_out_ptr,
                        false,
                        clock_ctx,
                        &mut dispatch_tel,
                    );
                    (1u32, q_out_ptr)
                }
            } else {
                let (q_x_ptr, q_x_sc_ptr) = if can_reuse_norm_i8 {
                    let n_act_grps = match dmodel_norm_i8_bit {
                        512 => 1usize,
                        0 if self.d_model % 128 == 0 => self.d_model / 128,
                        _ => self.d_model / 32,
                    };
                    let row_x = sc.norm_f16_bda + (p_target * self.d_model) as u64;
                    let row_sc = sc.norm_f16_bda
                        + align_up_u64((kv_proj_m * self.d_model) as u64, 256)
                        + (p_target * n_act_grps * 4) as u64;
                    (row_x, row_sc)
                } else {
                    if factor_l0 {
                        self.dispatch_rmsnorm(
                            stream,
                            x_active_ptr,
                            0,
                            nb.attn_norm,
                            0,
                            q_i8_ptr,
                            1,
                            self.d_model as u32,
                            256u32 | dmodel_norm_i8_bit | qkv_norm_xform,
                            clock_ctx,
                            &mut dispatch_tel,
                        );
                    } else {
                        // Invariant: `out_f32` (`norm_f32_q_ptr`) ALWAYS stores unrotated normalized F32
                        // (both `rmsnorm_quant_i8` / `splitk_reduce_rmsnorm_i8` and `layernorm_quant_i8`),
                        // so passing `4096` here when `self.fwht_qkv` applies `H_128` exactly once.
                        let q_slice_src = if self.post_norm { x_active_ptr } else { norm_f32_q_ptr };
                        self.dispatch_rmsnorm(
                            stream,
                            q_slice_src,
                            0,
                            0,
                            0,
                            q_i8_ptr,
                            1,
                            self.d_model as u32,
                            16u32
                                | 256u32
                                | dmodel_norm_i8_bit
                                | (if self.fwht_qkv { 4096u32 } else { 0 })
                                | (if self.fwht_qkv_2pass { 65536u32 } else { 0 }),
                            clock_ctx,
                            &mut dispatch_tel,
                        );
                    }
                    (q_i8_ptr, 0u64)
                };
                let (_, sk, qp) = self.dispatch_matmul_i8_with_norm_ex(
                    stream,
                    layer_vram_ptr,
                    &plan.q,
                    1,
                    q_x_ptr,
                    q_x_sc_ptr,
                    dmodel_gemm_flags,
                    nb.q_bias,
                    q_out_ptr,
                    false,
                    None,
                    if use_f16_q { Some(kv_part_end) } else { None },
                    None,
                    clock_ctx,
                    &mut dispatch_tel,
                );
                (sk, if sk > 1 { qp } else { q_out_ptr })
            };
            (q_sk, kv_sk, q_in_ptr, k_in_ptr, v_in_ptr)
        } else if kv_only_populate && use_f16_q {
            let (kv_sk, _, k_p, v_p) = self.dispatch_qkv_i8_to_ex(
                stream,
                layer_vram_ptr,
                plan,
                nb,
                sc.norm_f16_bda,
                sc.q_u_bda,
                kv_proj_m,
                0,
                self.kv_dim as u32,
                self.kv_dim as u32,
                dmodel_qkv_flags,
                true,
                clock_ctx,
                &mut dispatch_tel,
            );
            stamp(3);
            (1u32, kv_sk, 0u64, k_p, v_p)
        } else {
            let q_out_ptr = if use_f16_q || factor_l0 { sc.q_u_bda } else { sc.q_bda };
            let (qkv_sk, q_p, k_p, v_p) = self.dispatch_qkv_i8_to_ex(
                stream,
                layer_vram_ptr,
                plan,
                nb,
                sc.norm_f16_bda,
                q_out_ptr,
                kv_proj_m,
                self.q_dim as u32,
                self.kv_dim as u32,
                self.kv_dim as u32,
                dmodel_qkv_flags,
                use_f16_q,
                clock_ctx,
                &mut dispatch_tel,
            );
            stamp(3);
            (qkv_sk, qkv_sk, q_p, k_p, v_p)
        };

        stamp(4); // 4..5: qknorm_rope_q
        if use_f16_q {
            let base_prep = (if self.rope_neox { 1u32 } else { 0u32 }) | 4u32 | 64u32;
            if kv_only_populate {
                stamp(5);
                self.dispatch_qkv_prep_hm_pack(
                    stream,
                    0,
                    k_in_ptr,
                    v_in_ptr,
                    0,
                    if kv_sk > 1 { nb.k_bias } else { 0 },
                    if kv_sk > 1 { nb.v_bias } else { 0 },
                    sc.q_bda,
                    nb,
                    q_pos_ptr,
                    l0_utok_ptr,
                    m_u32,
                    kv_proj_m as u32,
                    kv_stride,
                    kv_write_offset,
                    pos_offset as u32,
                    kv_sk,
                    base_prep | 8u32,
                    &mut dispatch_tel,
                );
                return (false, false);
            } else if use_sliced_qkv {
                if l1_multi.is_none()
                    && q_sk <= 15
                    && p_target < (1 << 21)
                    && self.n_kv_heads > 0
                {
                    let comb_flags =
                        base_prep | 32u32 | ((q_sk & 15) << 7) | ((p_target as u32) << 11);
                    self.dispatch_qkv_prep_hm_pack(
                        stream,
                        q_in_ptr,
                        k_in_ptr,
                        v_in_ptr,
                        if q_sk > 1 { nb.q_bias } else { 0 },
                        if kv_sk > 1 { nb.k_bias } else { 0 },
                        if kv_sk > 1 { nb.v_bias } else { 0 },
                        sc.q_bda,
                        nb,
                        q_pos_ptr,
                        l0_utok_ptr,
                        m_u32,
                        kv_proj_m as u32,
                        kv_stride,
                        kv_write_offset,
                        pos_offset as u32,
                        kv_sk,
                        comb_flags,
                        &mut dispatch_tel,
                    );
                    stamp(5); // 5..6: unified L-1 Q+KV prep
                } else {
                    let (q_m_u32, q_pos_p, q_pos_off) =
                        if let Some((b_cnt, _, q_slice_pos_bda, _)) = l1_multi {
                            (b_cnt as u32, q_slice_pos_bda, pos_offset as u32)
                        } else {
                            let eff_p = self
                                .host_aux_u32
                                .get(p_target)
                                .filter(|_| q_pos_ptr != 0)
                                .copied()
                                .unwrap_or(p_target as u32);
                            (1u32, 0u64, (pos_offset as u32) + eff_p)
                        };
                    self.dispatch_qkv_prep_hm_pack(
                        stream,
                        q_in_ptr,
                        k_in_ptr,
                        v_in_ptr,
                        if q_sk > 1 { nb.q_bias } else { 0 },
                        0,
                        0,
                        sc.q_bda,
                        nb,
                        q_pos_p,
                        0,
                        q_m_u32,
                        q_m_u32,
                        kv_stride,
                        kv_write_offset,
                        q_pos_off,
                        q_sk,
                        base_prep | 16u32,
                        &mut dispatch_tel,
                    );
                    stamp(5); // 5..6: qknorm_rope_kv
                    self.dispatch_qkv_prep_hm_pack(
                        stream,
                        q_in_ptr,
                        k_in_ptr,
                        v_in_ptr,
                        0,
                        if kv_sk > 1 { nb.k_bias } else { 0 },
                        if kv_sk > 1 { nb.v_bias } else { 0 },
                        sc.q_bda,
                        nb,
                        q_pos_ptr,
                        l0_utok_ptr,
                        m_u32,
                        kv_proj_m as u32,
                        kv_stride,
                        kv_write_offset,
                        pos_offset as u32,
                        kv_sk,
                        base_prep | 8u32,
                        &mut dispatch_tel,
                    );
                }
            } else {
                self.dispatch_qkv_prep_hm_pack(
                    stream,
                    q_in_ptr,
                    k_in_ptr,
                    v_in_ptr,
                    if q_sk > 1 { nb.q_bias } else { 0 },
                    if kv_sk > 1 { nb.k_bias } else { 0 },
                    if kv_sk > 1 { nb.v_bias } else { 0 },
                    sc.q_bda,
                    nb,
                    q_pos_ptr,
                    l0_utok_ptr,
                    m_u32,
                    kv_proj_m as u32,
                    kv_stride,
                    kv_write_offset,
                    pos_offset as u32,
                    q_sk,
                    base_prep,
                    &mut dispatch_tel,
                );
                stamp(5);
            }
        } else {
            let Some(qknorm_fn) = self.aux_fn_or_err(|a| a.qknorm_rope_hm_pack) else {
                return (false, false);
            };
            let mut base_r = if self.rope_neox { 1u32 } else { 0u32 } | 4u32; // write_kv_f16
            if use_sliced_qkv || factor_l0 {
                let (q_launch_flags, q_ktm_ptr, q_launch_qpos, q_launch_gy, q_slice_pos, q_utok_ptr) =
                    if let Some((b_cnt, _, q_slice_pos_bda, _)) = l1_multi {
                        (
                            base_r | 16u32,
                            sc.k_tm_bda,
                            q_slice_pos_bda,
                            b_cnt as u32,
                            0u32,
                            0u64,
                        )
                    } else if n1_p_target.is_some() {
                        let eff_p = self
                            .host_aux_u32
                            .get(p_target)
                            .filter(|_| q_pos_ptr != 0)
                            .copied()
                            .unwrap_or(p_target as u32);
                        let qsp = (pos_offset as u32) + eff_p;
                        (base_r | 2u32 | 16u32, sc.k_tm_bda, q_pos_ptr, 1u32, qsp, 0u64)
                    } else {
                        // Layer 0 unique vocab factoring with full sequence Q: read Q_u from `sc.q_u_bda`.
                        (
                            base_r | 16u32 | 32u32,
                            sc.q_u_bda,
                            q_pos_ptr,
                            m_u32,
                            0u32,
                            l0_utok_ptr,
                        )
                    };
                let mut pq = (
                    sc.q_bda,
                    q_ktm_ptr,
                    sc.v_tm_bda,
                    sc.k_hm_bda,
                    sc.v_hm_bda,
                    nb.attn_q_norm,
                    nb.attn_k_norm,
                    self.cos_table_ptr,
                    self.sin_table_ptr,
                    q_launch_qpos,
                    q_launch_gy,
                    self.n_heads as u32,
                    self.n_kv_heads as u32,
                    self.head_dim as u32,
                    kv_stride as u32,
                    kv_write_offset as u32,
                    pos_offset as u32,
                    self.eps,
                    q_launch_flags,
                    q_slice_pos,
                    q_utok_ptr,
                );
                let mut prm_q: [*mut c_void; 21] = [
                    &mut pq.0 as *mut _ as *mut c_void, &mut pq.1 as *mut _ as *mut c_void,
                    &mut pq.2 as *mut _ as *mut c_void, &mut pq.3 as *mut _ as *mut c_void,
                    &mut pq.4 as *mut _ as *mut c_void, &mut pq.5 as *mut _ as *mut c_void,
                    &mut pq.6 as *mut _ as *mut c_void, &mut pq.7 as *mut _ as *mut c_void,
                    &mut pq.8 as *mut _ as *mut c_void, &mut pq.9 as *mut _ as *mut c_void,
                    &mut pq.10 as *mut _ as *mut c_void, &mut pq.11 as *mut _ as *mut c_void,
                    &mut pq.12 as *mut _ as *mut c_void, &mut pq.13 as *mut _ as *mut c_void,
                    &mut pq.14 as *mut _ as *mut c_void, &mut pq.15 as *mut _ as *mut c_void,
                    &mut pq.16 as *mut _ as *mut c_void, &mut pq.17 as *mut _ as *mut c_void,
                    &mut pq.18 as *mut _ as *mut c_void, &mut pq.19 as *mut _ as *mut c_void,
                    &mut pq.20 as *mut _ as *mut c_void,
                ];
                let heads_per_cta = (CUDA_QKNORM_ROPE_THREADS / 32).max(1);
                let gx_q = (self.n_heads as u32).div_ceil(heads_per_cta);
                self.launch_kernel(
                    api,
                    qknorm_fn,
                    gx_q,
                    q_launch_gy,
                    CUDA_QKNORM_ROPE_THREADS,
                    stream,
                    &mut prm_q,
                );
                if let Some(dt) = dispatch_tel.as_deref_mut() {
                    let wgs = u64::from(gx_q) * u64::from(q_launch_gy);
                    dt.record_dispatch(
                        "qknorm_rope_hm_pack",
                        DispatchCategory::Utility,
                        wgs,
                        wgs,
                    );
                }

                stamp(5); // 5..6: qknorm_rope_kv
                let kv_only_flags = base_r | 8u32;
                let mut pkv = (
                    sc.q_bda,
                    sc.k_tm_bda,
                    sc.v_tm_bda,
                    sc.k_hm_bda,
                    sc.v_hm_bda,
                    nb.attn_q_norm,
                    nb.attn_k_norm,
                    self.cos_table_ptr,
                    self.sin_table_ptr,
                    q_pos_ptr,
                    m_u32,
                    self.n_heads as u32,
                    self.n_kv_heads as u32,
                    self.head_dim as u32,
                    kv_stride as u32,
                    kv_write_offset as u32,
                    pos_offset as u32,
                    self.eps,
                    kv_only_flags,
                    0u32,
                    l0_utok_ptr,
                );
                let mut prm_kv: [*mut c_void; 21] = [
                    &mut pkv.0 as *mut _ as *mut c_void, &mut pkv.1 as *mut _ as *mut c_void,
                    &mut pkv.2 as *mut _ as *mut c_void, &mut pkv.3 as *mut _ as *mut c_void,
                    &mut pkv.4 as *mut _ as *mut c_void, &mut pkv.5 as *mut _ as *mut c_void,
                    &mut pkv.6 as *mut _ as *mut c_void, &mut pkv.7 as *mut _ as *mut c_void,
                    &mut pkv.8 as *mut _ as *mut c_void, &mut pkv.9 as *mut _ as *mut c_void,
                    &mut pkv.10 as *mut _ as *mut c_void, &mut pkv.11 as *mut _ as *mut c_void,
                    &mut pkv.12 as *mut _ as *mut c_void, &mut pkv.13 as *mut _ as *mut c_void,
                    &mut pkv.14 as *mut _ as *mut c_void, &mut pkv.15 as *mut _ as *mut c_void,
                    &mut pkv.16 as *mut _ as *mut c_void, &mut pkv.17 as *mut _ as *mut c_void,
                    &mut pkv.18 as *mut _ as *mut c_void, &mut pkv.19 as *mut _ as *mut c_void,
                    &mut pkv.20 as *mut _ as *mut c_void,
                ];
                let heads_per_cta = (CUDA_QKNORM_ROPE_THREADS / 32).max(1);
                let gx_kv = (self.n_kv_heads as u32).div_ceil(heads_per_cta);
                self.launch_kernel(
                    api,
                    qknorm_fn,
                    gx_kv,
                    m_u32,
                    CUDA_QKNORM_ROPE_THREADS,
                    stream,
                    &mut prm_kv,
                );
                if let Some(dt) = dispatch_tel.as_deref_mut() {
                    let wgs = u64::from(gx_kv) * u64::from(m_u32);
                    dt.record_dispatch("qknorm_rope_hm_pack", DispatchCategory::Utility, wgs, wgs);
                }
            } else {
                base_r &= !2u32;
                let mut p_all = (
                    sc.q_bda,
                    sc.k_tm_bda,
                    sc.v_tm_bda,
                    sc.k_hm_bda,
                    sc.v_hm_bda,
                    nb.attn_q_norm,
                    nb.attn_k_norm,
                    self.cos_table_ptr,
                    self.sin_table_ptr,
                    q_pos_ptr,
                    m_u32,
                    self.n_heads as u32,
                    self.n_kv_heads as u32,
                    self.head_dim as u32,
                    kv_stride as u32,
                    kv_write_offset as u32,
                    pos_offset as u32,
                    self.eps,
                    base_r,
                    0u32,
                    0u64,
                );
                let mut prm: [*mut c_void; 21] = [
                    &mut p_all.0 as *mut _ as *mut c_void, &mut p_all.1 as *mut _ as *mut c_void,
                    &mut p_all.2 as *mut _ as *mut c_void, &mut p_all.3 as *mut _ as *mut c_void,
                    &mut p_all.4 as *mut _ as *mut c_void, &mut p_all.5 as *mut _ as *mut c_void,
                    &mut p_all.6 as *mut _ as *mut c_void, &mut p_all.7 as *mut _ as *mut c_void,
                    &mut p_all.8 as *mut _ as *mut c_void, &mut p_all.9 as *mut _ as *mut c_void,
                    &mut p_all.10 as *mut _ as *mut c_void, &mut p_all.11 as *mut _ as *mut c_void,
                    &mut p_all.12 as *mut _ as *mut c_void, &mut p_all.13 as *mut _ as *mut c_void,
                    &mut p_all.14 as *mut _ as *mut c_void, &mut p_all.15 as *mut _ as *mut c_void,
                    &mut p_all.16 as *mut _ as *mut c_void, &mut p_all.17 as *mut _ as *mut c_void,
                    &mut p_all.18 as *mut _ as *mut c_void, &mut p_all.19 as *mut _ as *mut c_void,
                    &mut p_all.20 as *mut _ as *mut c_void,
                ];
                let heads_per_cta = (CUDA_QKNORM_ROPE_THREADS / 32).max(1);
                let gx = ((self.n_heads + self.n_kv_heads) as u32).div_ceil(heads_per_cta);
                self.launch_kernel(
                    api,
                    qknorm_fn,
                    gx,
                    m_u32,
                    CUDA_QKNORM_ROPE_THREADS,
                    stream,
                    &mut prm,
                );
                if let Some(dt) = dispatch_tel.as_deref_mut() {
                    let wgs = u64::from(gx) * u64::from(m_u32);
                    dt.record_dispatch("qknorm_rope_hm_pack", DispatchCategory::Utility, wgs, wgs);
                }
                stamp(5);
            }
        }

        if kv_only_populate {
            return (false, false);
        }

        // 6..7: gqa_attention
        // Fuse per-128-group (per-head) i8 quantization in FlashAttention epilogue only when
        // using per-group INT8 (`!imma_per_row`) and 1-pass `wo` (`!fwht_wo_2pass`): 2-pass `wo`
        // runs Pass 2 cross-head `[B, 128] -> [128, B]` transpose + `H_128` inside `attn_out_quant`.
        let fa_fuses_o_i8 =
            self.head_dim % 128 == 0 && !imma_per_row && !self.fwht_wo_2pass;
        stamp(6);
        {
            let gqa_ratio = (self.n_heads / self.n_kv_heads.max(1)).max(1);
            let mut fa_flags = 32u32 | if use_f16_q { 512u32 } else { 0u32 }; // kv_is_f16 | q_is_f16
            if fa_fuses_o_i8 {
                fa_flags |= 64u32; // write_i8_g128 directly into attn_out_bda
            } else if imma_per_row && !self.fwht_wo_2pass {
                fa_flags |= 16u32; // write_f16 into attn_out_bda (halves FA-O write + attn_out_quant read)
            } else {
                fa_flags |= 1u32; // write_f32 into attn_out_bda (exact before attn_out_quant)
            }
            if self.fwht_wo {
                fa_flags |= 128u32;
            }
            let use_tc_fa = m_active >= 16
                && (self.head_dim == 256 || self.head_dim == 128 || self.head_dim == 64)
                && attn_weights_ptr == 0;
            let (fa_q_pos_ptr, fa_pos_off, fa_doc_ptr) = if let Some((_, target_idx_bda, _, doc_span_bda)) = l1_multi {
                fa_flags |= 256u32;
                (target_idx_bda, pos_offset as u32, doc_span_bda)
            } else if let Some(p_t) = n1_p_target {
                let eff_p = self
                    .host_aux_u32
                    .get(p_t)
                    .filter(|_| q_pos_ptr != 0)
                    .copied()
                    .unwrap_or(p_t as u32);
                (0u64, (pos_offset as u32) + eff_p, 0u64)
            } else {
                (q_pos_ptr, pos_offset as u32, doc_span_ptr)
            };
            let base_gx = if gqa_ratio == 4 || gqa_ratio == 2 {
                self.n_kv_heads as u32
            } else {
                self.n_heads as u32
            };
            let sm_count = (self.ctx.sm_count.max(1)) as u32;
            let split_kv_cand = (sm_count.saturating_mul(2))
                .div_ceil(base_gx.max(1))
                .min((eff_kv_len as u32 / 32).max(1))
                .min(8);
            let split_kv_bytes =
                (self.n_heads * (split_kv_cand as usize) * (self.head_dim * 4 + 8)) as u64;
            let use_splitkv_fa = !use_tc_fa
                && m_active == 1
                && eff_kv_len >= 128
                && split_kv_cand >= 2
                && attn_weights_ptr == 0
                && self.head_dim <= 256
                && split_kv_bytes <= self.splitk_partial_buf.bytes;
            let scale = 1.0f32 / (self.head_dim as f32).sqrt();
            if use_splitkv_fa {
                if gqa_ratio == 4 {
                    fa_flags |= 8u32;
                } else if gqa_ratio == 2 {
                    fa_flags |= 4u32;
                }
                let part_ptr = self.splitk_partial_buf.ptr;
                let mut pfask = (
                    sc.q_bda,
                    sc.k_hm_bda,
                    sc.v_hm_bda,
                    sc.attn_out_bda,
                    fa_q_pos_ptr,
                    kv_blocked_ptr,
                    fa_doc_ptr,
                    1u32,
                    eff_kv_len as u32,
                    kv_stride as u32,
                    self.n_heads as u32,
                    self.n_kv_heads as u32,
                    self.head_dim as u32,
                    fa_pos_off,
                    mask_type,
                    scale,
                    fa_flags,
                    split_kv_cand,
                    part_ptr,
                );
                let mut prm: [*mut c_void; 19] = [
                    &mut pfask.0 as *mut _ as *mut c_void, &mut pfask.1 as *mut _ as *mut c_void,
                    &mut pfask.2 as *mut _ as *mut c_void, &mut pfask.3 as *mut _ as *mut c_void,
                    &mut pfask.4 as *mut _ as *mut c_void, &mut pfask.5 as *mut _ as *mut c_void,
                    &mut pfask.6 as *mut _ as *mut c_void, &mut pfask.7 as *mut _ as *mut c_void,
                    &mut pfask.8 as *mut _ as *mut c_void, &mut pfask.9 as *mut _ as *mut c_void,
                    &mut pfask.10 as *mut _ as *mut c_void, &mut pfask.11 as *mut _ as *mut c_void,
                    &mut pfask.12 as *mut _ as *mut c_void, &mut pfask.13 as *mut _ as *mut c_void,
                    &mut pfask.14 as *mut _ as *mut c_void, &mut pfask.15 as *mut _ as *mut c_void,
                    &mut pfask.16 as *mut _ as *mut c_void, &mut pfask.17 as *mut _ as *mut c_void,
                    &mut pfask.18 as *mut _ as *mut c_void,
                ];
                self.launch_kernel(
                    api,
                    fns.flash_attn_gqa_splitkv,
                    base_gx,
                    split_kv_cand,
                    128,
                    stream,
                    &mut prm,
                );
                if let Some(dt) = dispatch_tel.as_deref_mut() {
                    let wgs = u64::from(base_gx) * u64::from(split_kv_cand);
                    dt.record_dispatch("flash_attn_gqa_splitkv", DispatchCategory::Fallback, wgs, wgs);
                }
                let mut pred = (
                    part_ptr,
                    sc.attn_out_bda,
                    self.n_heads as u32,
                    self.head_dim as u32,
                    split_kv_cand,
                    fa_flags,
                );
                let mut prmr: [*mut c_void; 6] = [
                    &mut pred.0 as *mut _ as *mut c_void,
                    &mut pred.1 as *mut _ as *mut c_void,
                    &mut pred.2 as *mut _ as *mut c_void,
                    &mut pred.3 as *mut _ as *mut c_void,
                    &mut pred.4 as *mut _ as *mut c_void,
                    &mut pred.5 as *mut _ as *mut c_void,
                ];
                let hq_u32 = self.n_heads as u32;
                self.launch_kernel(
                    api,
                    fns.flash_attn_splitkv_reduce,
                    hq_u32,
                    1,
                    32,
                    stream,
                    &mut prmr,
                );
                if let Some(dt) = dispatch_tel.as_deref_mut() {
                    dt.record_dispatch(
                        "flash_attn_splitkv_reduce",
                        DispatchCategory::Utility,
                        u64::from(hq_u32),
                        u64::from(hq_u32),
                    );
                }
            } else {
            let tc_base_ctas = if gqa_ratio == 4 {
                base_gx * m_active_u32.div_ceil(16)
            } else if gqa_ratio == 2 {
                base_gx * m_active_u32.div_ceil(32)
            } else {
                base_gx * m_active_u32.div_ceil(64)
            };
            let use_tc_fa_1w = use_tc_fa
                && self.head_dim == 128
                && m_active <= 32
                && eff_kv_len <= 64
                && tc_base_ctas.saturating_mul(3) <= sm_count;
            let use_tc_fa_2w = use_tc_fa
                && !use_tc_fa_1w
                && self.head_dim == 128
                && m_active <= 32
                && eff_kv_len <= 64
                && gqa_ratio >= 2
                && gqa_ratio % 2 == 0
                && self.n_heads % 2 == 0
                && tc_base_ctas < sm_count;
            let use_tc_fa_d128_smem = use_tc_fa
                && self.head_dim == 128
                && !use_tc_fa_1w
                && !use_tc_fa_2w
                && self.ctx.arch_profile.is_ampere_plus();
            let (fa_fn, fa_name, fa_cat, fa_gx, fa_gy) = if use_tc_fa {
                let (t_fn, t_name) = if self.head_dim == 256 {
                    let fn_d256 = match clock_ctx {
                        Some((cf, _)) => cf.fns.flash_attn_gqa_tc_d256,
                        None => match self.aux_fn_or_err(|a| a.flash_attn_gqa_tc_d256) {
                            Some(f) => f,
                            None => return (false, false),
                        },
                    };
                    (fn_d256, "flash_attn_gqa_tc_d256")
                } else if use_tc_fa_1w {
                    (
                        clock_ctx.map_or(fns.flash_attn_gqa_tc_d128_1w, |(cf, _)| {
                            cf.fns.flash_attn_gqa_tc_d128_1w
                        }),
                        "flash_attn_gqa_tc_d128_1w",
                    )
                } else if use_tc_fa_2w {
                    (
                        clock_ctx.map_or(fns.flash_attn_gqa_tc_d128_2w, |(cf, _)| {
                            cf.fns.flash_attn_gqa_tc_d128_2w
                        }),
                        "flash_attn_gqa_tc_d128_2w",
                    )
                } else if use_tc_fa_d128_smem {
                    let fn_smem = match clock_ctx {
                        Some((cf, _)) => cf.fns.flash_attn_gqa_tc_d128_smem,
                        None => match self.aux_fn_or_err(|a| a.flash_attn_gqa_tc_d128_smem) {
                            Some(f) => f,
                            None => return (false, false),
                        },
                    };
                    (fn_smem, "flash_attn_gqa_tc_d128_smem")
                } else if self.head_dim == 128 {
                    let fn_d128 = match clock_ctx {
                        Some((cf, _)) => cf.fns.flash_attn_gqa_tc_d128,
                        None => match fns.flash_attn_gqa_tc_d128 {
                            Some(f) => f,
                            None => match self.aux_fn_or_err(|a| {
                                a.flash_attn_gqa_tc_d128
                                    .expect("flash_attn_gqa_tc_d128 present in Aux on SM 8.0+")
                            }) {
                                Some(f) => f,
                                None => return (false, false),
                            },
                        },
                    };
                    (fn_d128, "flash_attn_gqa_tc_d128")
                } else {
                    let fn_d64 = match clock_ctx {
                        Some((cf, _)) => cf.fns.flash_attn_gqa_tc_d64,
                        None => match self.aux_fn_or_err(|a| a.flash_attn_gqa_tc_d64) {
                            Some(f) => f,
                            None => return (false, false),
                        },
                    };
                    (fn_d64, "flash_attn_gqa_tc_d64")
                };
                let (gx, gy) = if use_tc_fa_1w {
                    (self.n_heads as u32, m_active_u32.div_ceil(16))
                } else if use_tc_fa_2w {
                    ((self.n_heads as u32) / 2, m_active_u32.div_ceil(16))
                } else if gqa_ratio == 4 {
                    fa_flags |= 8u32;
                    (self.n_kv_heads as u32, m_active_u32.div_ceil(16))
                } else if gqa_ratio == 2 {
                    fa_flags |= 4u32;
                    (self.n_kv_heads as u32, m_active_u32.div_ceil(32))
                } else {
                    (self.n_heads as u32, m_active_u32.div_ceil(64))
                };
                (t_fn, t_name, DispatchCategory::CoopMat, gx, gy)
            } else {
                let (gx, gy) = if gqa_ratio == 4 {
                    fa_flags |= 8u32;
                    (self.n_kv_heads as u32, m_active_u32)
                } else if gqa_ratio == 2 {
                    fa_flags |= 4u32;
                    (self.n_kv_heads as u32, m_active_u32.div_ceil(2))
                } else {
                    (self.n_heads as u32, m_active_u32.div_ceil(4))
                };
                (fns.flash_attn_gqa, "flash_attn_gqa", DispatchCategory::Fallback, gx, gy)
            };
            if use_tc_fa {
                let fa_threads = if use_tc_fa_1w {
                    32
                } else if use_tc_fa_2w {
                    64
                } else {
                    128
                };
                let fa_dyn_smem = if use_tc_fa_d128_smem {
                    0
                } else if use_tc_fa_1w || use_tc_fa_2w {
                    8192
                } else {
                    flash_attn_tc_dyn_smem_bytes_for_profile(
                        self.head_dim as u32,
                        &self.ctx.arch_profile,
                    )
                };
                let mut pfa = (
                    sc.q_bda,
                    sc.k_hm_bda,
                    sc.v_hm_bda,
                    sc.attn_out_bda,
                    fa_q_pos_ptr,
                    kv_blocked_ptr,
                    fa_doc_ptr,
                    m_active_u32,
                    eff_kv_len as u32,
                    kv_stride as u32,
                    self.n_heads as u32,
                    self.n_kv_heads as u32,
                    self.head_dim as u32,
                    fa_pos_off,
                    mask_type,
                    scale,
                    fa_flags,
                    clock_ctx.map_or(0u64, |(_, ptr)| ptr),
                );
                if clock_ctx.is_some() {
                    let mut prm: [*mut c_void; 18] = [
                        &mut pfa.0 as *mut _ as *mut c_void, &mut pfa.1 as *mut _ as *mut c_void,
                        &mut pfa.2 as *mut _ as *mut c_void, &mut pfa.3 as *mut _ as *mut c_void,
                        &mut pfa.4 as *mut _ as *mut c_void, &mut pfa.5 as *mut _ as *mut c_void,
                        &mut pfa.6 as *mut _ as *mut c_void, &mut pfa.7 as *mut _ as *mut c_void,
                        &mut pfa.8 as *mut _ as *mut c_void, &mut pfa.9 as *mut _ as *mut c_void,
                        &mut pfa.10 as *mut _ as *mut c_void, &mut pfa.11 as *mut _ as *mut c_void,
                        &mut pfa.12 as *mut _ as *mut c_void, &mut pfa.13 as *mut _ as *mut c_void,
                        &mut pfa.14 as *mut _ as *mut c_void, &mut pfa.15 as *mut _ as *mut c_void,
                        &mut pfa.16 as *mut _ as *mut c_void, &mut pfa.17 as *mut _ as *mut c_void,
                    ];
                    self.launch_kernel_3d_smem(
                        api,
                        fa_fn,
                        fa_gx,
                        fa_gy,
                        1,
                        fa_threads,
                        fa_dyn_smem,
                        stream,
                        &mut prm,
                    );
                } else {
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
                    self.launch_kernel_3d_smem(
                        api,
                        fa_fn,
                        fa_gx,
                        fa_gy,
                        1,
                        fa_threads,
                        fa_dyn_smem,
                        stream,
                        &mut prm,
                    );
                }
            } else {
                let mut pfa = (
                    sc.q_bda,
                    sc.k_hm_bda,
                    sc.v_hm_bda,
                    sc.attn_out_bda,
                    fa_q_pos_ptr,
                    kv_blocked_ptr,
                    fa_doc_ptr,
                    attn_weights_ptr,
                    m_active_u32,
                    eff_kv_len as u32,
                    kv_stride as u32,
                    self.n_heads as u32,
                    self.n_kv_heads as u32,
                    self.head_dim as u32,
                    fa_pos_off,
                    mask_type,
                    scale,
                    fa_flags,
                );
                let mut prm: [*mut c_void; 18] = [
                    &mut pfa.0 as *mut _ as *mut c_void, &mut pfa.1 as *mut _ as *mut c_void,
                    &mut pfa.2 as *mut _ as *mut c_void, &mut pfa.3 as *mut _ as *mut c_void,
                    &mut pfa.4 as *mut _ as *mut c_void, &mut pfa.5 as *mut _ as *mut c_void,
                    &mut pfa.6 as *mut _ as *mut c_void, &mut pfa.7 as *mut _ as *mut c_void,
                    &mut pfa.8 as *mut _ as *mut c_void, &mut pfa.9 as *mut _ as *mut c_void,
                    &mut pfa.10 as *mut _ as *mut c_void, &mut pfa.11 as *mut _ as *mut c_void,
                    &mut pfa.12 as *mut _ as *mut c_void, &mut pfa.13 as *mut _ as *mut c_void,
                    &mut pfa.14 as *mut _ as *mut c_void, &mut pfa.15 as *mut _ as *mut c_void,
                    &mut pfa.16 as *mut _ as *mut c_void, &mut pfa.17 as *mut _ as *mut c_void,
                ];
                self.launch_kernel_3d_smem(
                    api,
                    fa_fn,
                    fa_gx,
                    fa_gy,
                    1,
                    128,
                    0,
                    stream,
                    &mut prm,
                );
            }
            if let Some(dt) = dispatch_tel.as_deref_mut() {
                let wgs = u64::from(fa_gx) * u64::from(fa_gy);
                dt.record_dispatch(fa_name, fa_cat, wgs, wgs);
            }
            }
        }

        // 7..8: attn_out_quant
        stamp(7);
        let (o_x_i8_ptr, o_act_flags) = if fa_fuses_o_i8 {
            (sc.attn_out_bda, 64u32)
        } else {
            let (qdim_norm_bit, qdim_gemm_flags, _, _) =
                imma_act_flags_for_k(self.q_dim, imma_per_row);
            let x_f16_bit = if imma_per_row && !self.fwht_wo_2pass {
                1024u32
            } else {
                0u32
            };
            let wo_p2_bit = if self.fwht_wo_2pass { 65536u32 } else { 0u32 };
            self.dispatch_rmsnorm(
                stream,
                sc.attn_out_bda,
                0,
                0,
                0,
                sc.norm_q8_bda,
                m_active_u32,
                self.q_dim as u32,
                16u32 | 256u32 | qdim_norm_bit | x_f16_bit | wo_p2_bit, // quant_only | write_i8_sym | [x_is_f16] | [fwht_p2]
                clock_ctx,
                &mut dispatch_tel,
            );
            (sc.norm_q8_bda, qdim_gemm_flags)
        };

        // 8..9: attn_out_gemm
        stamp(8);
        let pre_ffn_flags = 256u32 | dmodel_norm_i8_bit | ffn_norm_xform;
        let has_attn_post = nb.attn_post_norm != 0;
        if self.post_norm {
            self.dispatch_matmul_i8(
                stream,
                layer_vram_ptr,
                &plan.o,
                m_active,
                o_x_i8_ptr,
                o_act_flags,
                nb.o_bias,
                sc.norm_f32_bda,
                false,
                clock_ctx,
                &mut dispatch_tel,
            );
            stamp(9);
            stamp(10);
            stamp(11);
            let post_attn_flags = 1u32 | 4u32 | pre_ffn_flags;
            if self.use_layer_norm {
                self.dispatch_layernorm(
                    stream,
                    x_active_ptr,
                    sc.norm_f32_bda,
                    nb.attn_norm,
                    nb.attn_norm_bias,
                    x_active_ptr,
                    sc.norm_f16_bda,
                    m_active_u32,
                    self.d_model as u32,
                    post_attn_flags,
                    clock_ctx,
                    &mut dispatch_tel,
                );
            } else {
                self.dispatch_rmsnorm(
                    stream,
                    x_active_ptr,
                    sc.norm_f32_bda,
                    nb.attn_norm,
                    x_active_ptr,
                    sc.norm_f16_bda,
                    m_active_u32,
                    self.d_model as u32,
                    post_attn_flags,
                    clock_ctx,
                    &mut dispatch_tel,
                );
            }
        } else {
            let o_out = if has_attn_post { sc.norm_f32_bda } else { x_active_ptr };
            let pre_ffn_fused = self.dispatch_matmul_i8_with_norm(
                stream,
                layer_vram_ptr,
                &plan.o,
                m_active,
                o_x_i8_ptr,
                o_act_flags,
                nb.o_bias,
                o_out,
                !has_attn_post,
                if !has_attn_post && !self.use_layer_norm {
                    Some((nb.ffn_norm, sc.norm_f32_bda, sc.norm_f16_bda, pre_ffn_flags))
                } else {
                    None
                },
                clock_ctx,
                &mut dispatch_tel,
            );

            // 9..10: attn_post_norm
            stamp(9);
            if has_attn_post {
                if self.use_layer_norm {
                    self.dispatch_layernorm(
                        stream,
                        sc.norm_f32_bda,
                        0,
                        nb.attn_post_norm,
                        nb.attn_post_norm_bias,
                        sc.norm_f32_bda,
                        0,
                        m_active_u32,
                        self.d_model as u32,
                        4u32,
                        clock_ctx,
                        &mut dispatch_tel,
                    );
                } else {
                    self.dispatch_rmsnorm(
                        stream,
                        sc.norm_f32_bda,
                        0,
                        nb.attn_post_norm,
                        sc.norm_f32_bda,
                        0,
                        m_active_u32,
                        self.d_model as u32,
                        4u32,
                        clock_ctx,
                        &mut dispatch_tel,
                    );
                }
            }

            // 10..11: attn_residual_add, 11..12: pre_ffn_norm
            stamp(10);
            stamp(11);
            if !pre_ffn_fused {
                let mut flags = pre_ffn_flags;
                if has_attn_post {
                    flags |= 1u32;
                }
                if self.use_layer_norm {
                    self.dispatch_layernorm(
                        stream,
                        x_active_ptr,
                        if has_attn_post { sc.norm_f32_bda } else { 0 },
                        nb.ffn_norm,
                        nb.ffn_norm_bias,
                        sc.norm_f32_bda,
                        sc.norm_f16_bda,
                        m_active_u32,
                        self.d_model as u32,
                        flags,
                        clock_ctx,
                        &mut dispatch_tel,
                    );
                } else {
                    self.dispatch_rmsnorm(
                        stream,
                        x_active_ptr,
                        if has_attn_post { sc.norm_f32_bda } else { 0 },
                        nb.ffn_norm,
                        sc.norm_f32_bda,
                        sc.norm_f16_bda,
                        m_active_u32,
                        self.d_model as u32,
                        flags,
                        clock_ctx,
                        &mut dispatch_tel,
                    );
                }
            }
        }

        // 12..13: ffn_gate_up_swiglu OR non-gated GeLU FFN
        stamp(12);
        let mut stamped_13 = false;
        let mut down_uses_per_row = false;
        let gu_uses_dp4a = m_active <= 4;
        let gu_out_g32 = (!self.fwht_wdown && gu_uses_dp4a) || self.d_ffn < 256 || (self.d_ffn % 128) != 0;
        if plan.gate_up_twin.is_none() && plan.gate.kind == GpuWeightKind::None {
            self.dispatch_matmul_i8(
                stream,
                layer_vram_ptr,
                &plan.up,
                m_active,
                sc.norm_f16_bda,
                dmodel_gemm_flags,
                nb.ffn_up_bias,
                sc.gate_bda,
                false,
                clock_ctx,
                &mut dispatch_tel,
            );
            stamp(13);
            stamped_13 = true;
            let mut gelu_flags = if self.ffn_glu_tanh { 1u32 } else { 0u32 };
            if gu_out_g32 {
                gelu_flags |= 2048u32;
            }
            if self.fwht_wdown {
                gelu_flags |= 4096u32;
            }
            self.dispatch_gelu_quant_i8(
                stream,
                sc.gate_bda,
                sc.up_bda,
                m_active_u32,
                self.d_ffn as u32,
                gelu_flags,
                clock_ctx,
                &mut dispatch_tel,
            );
        } else {
            let is_twin = plan.gate_up_twin.is_some();
            let (wg_ptr, wu_ptr, is_g128) = if let Some(ref twin) = plan.gate_up_twin {
                (layer_vram_ptr + twin.rel_offset_in_layer, 0u64, true)
            } else {
                (
                    layer_vram_ptr + plan.gate.rel_offset_in_layer,
                    layer_vram_ptr + plan.up.rel_offset_in_layer,
                    plan.gate.kind == GpuWeightKind::GpuTcI8Group128,
                )
            };
            let mut gu_flags = 4u32 | dmodel_gu_flags; // write_i8
            if self.ffn_glu_tanh {
                gu_flags |= 16u32;
            }
            if is_twin {
                gu_flags |= 128u32;
            } else if is_g128 {
                gu_flags |= 64u32;
            }
            if self.fwht_wdown {
                gu_flags |= 4096u32;
            }
            if gu_out_g32 {
                gu_flags |= 2048u32;
            }

            if gu_uses_dp4a {
                if self.d_model % 128 == 0 && self.d_ffn % 16 == 0 {
                    let gx = (self.d_ffn as u32) / 16;
                    let sm_count = (self.ctx.sm_count.max(1)) as u32;
                    let n_kg = (self.d_model as u32) / 128;
                    let slice_bytes = u64::from(m_active_u32) * (self.d_ffn as u64) * 4u64;
                    let p2_f32_need = slice_bytes.saturating_add(256);
                    let total_avail = if !self.fwht_wdown_2pass || sc.gate_bda != 0 {
                        self.splitk_partial_buf.bytes
                    } else {
                        self.splitk_partial_buf.bytes.saturating_sub(p2_f32_need)
                    };
                    let max_budget = if slice_bytes > 0 {
                        ((total_avail / 2) / slice_bytes) as u32
                    } else {
                        0
                    };
                    if max_budget >= 1 {
                        let target = sm_count.saturating_mul(12);
                        let split_k = if gx < target && n_kg >= 4 && max_budget >= 2 {
                            target.div_ceil(gx.max(1)).min(n_kg / 2).min(max_budget).min(6).max(1)
                        } else {
                            1
                        };
                        let p_gate = self.splitk_partial_buf.ptr;
                        let p_up = p_gate + u64::from(split_k) * slice_bytes;
                        let v4_fn = clock_ctx.map_or(fns.gemv_gate_up_swiglu_i8_dp4a_v4, |(cf, _)| {
                            cf.fns.gemv_gate_up_swiglu_i8_dp4a_v4
                        });
                        let reduce_fn = clock_ctx.map_or(fns.splitk_reduce_swiglu_i8, |(cf, _)| {
                            cf.fns.splitk_reduce_swiglu_i8
                        });
                        let mut pgu = (
                            wg_ptr,
                            wu_ptr,
                            sc.norm_f16_bda,
                            p_gate,
                            p_up,
                            m_active_u32,
                            self.d_ffn as u32,
                            self.d_model as u32,
                            gu_flags,
                            clock_ctx.map_or(0u64, |(_, ptr)| ptr),
                        );
                        if clock_ctx.is_some() {
                            let mut prm: [*mut c_void; 10] = [
                                &mut pgu.0 as *mut _ as *mut c_void, &mut pgu.1 as *mut _ as *mut c_void,
                                &mut pgu.2 as *mut _ as *mut c_void, &mut pgu.3 as *mut _ as *mut c_void,
                                &mut pgu.4 as *mut _ as *mut c_void, &mut pgu.5 as *mut _ as *mut c_void,
                                &mut pgu.6 as *mut _ as *mut c_void, &mut pgu.7 as *mut _ as *mut c_void,
                                &mut pgu.8 as *mut _ as *mut c_void, &mut pgu.9 as *mut _ as *mut c_void,
                            ];
                            self.launch_kernel_3d(
                                api,
                                v4_fn,
                                gx,
                                1,
                                split_k,
                                64,
                                stream,
                                &mut prm,
                            );
                        } else {
                            let mut prm: [*mut c_void; 9] = [
                                &mut pgu.0 as *mut _ as *mut c_void, &mut pgu.1 as *mut _ as *mut c_void,
                                &mut pgu.2 as *mut _ as *mut c_void, &mut pgu.3 as *mut _ as *mut c_void,
                                &mut pgu.4 as *mut _ as *mut c_void, &mut pgu.5 as *mut _ as *mut c_void,
                                &mut pgu.6 as *mut _ as *mut c_void, &mut pgu.7 as *mut _ as *mut c_void,
                                &mut pgu.8 as *mut _ as *mut c_void,
                            ];
                            self.launch_kernel_3d(
                                api,
                                v4_fn,
                                gx,
                                1,
                                split_k,
                                64,
                                stream,
                                &mut prm,
                            );
                        }
                        if let Some(dt) = dispatch_tel.as_deref_mut() {
                            let wgs = u64::from(gx) * u64::from(split_k);
                            dt.record_dispatch(
                                "gemv_gate_up_swiglu_i8_dp4a_v4",
                                DispatchCategory::Dp4a,
                                wgs,
                                wgs,
                            );
                        }
                        let (red_out_f32, red_flags) = if self.fwht_wdown_2pass {
                            let f32_out = if sc.gate_bda != 0 {
                                sc.gate_bda
                            } else {
                                (p_up + u64::from(split_k) * slice_bytes + 255u64) & !255u64
                            };
                            (f32_out, (gu_flags & !4u32) | 8u32)
                        } else {
                            (sc.gate_bda, gu_flags)
                        };
                        let mut rg = (
                            p_gate,
                            p_up,
                            red_out_f32,
                            sc.up_bda,
                            m_active_u32,
                            self.d_ffn as u32,
                            split_k,
                            red_flags,
                            clock_ctx.map_or(0u64, |(_, ptr)| ptr),
                        );
                        let r_gx = (self.d_ffn as u32).div_ceil(1024);
                        if clock_ctx.is_some() {
                            let mut rprm: [*mut c_void; 9] = [
                                &mut rg.0 as *mut _ as *mut c_void, &mut rg.1 as *mut _ as *mut c_void,
                                &mut rg.2 as *mut _ as *mut c_void, &mut rg.3 as *mut _ as *mut c_void,
                                &mut rg.4 as *mut _ as *mut c_void, &mut rg.5 as *mut _ as *mut c_void,
                                &mut rg.6 as *mut _ as *mut c_void, &mut rg.7 as *mut _ as *mut c_void,
                                &mut rg.8 as *mut _ as *mut c_void,
                            ];
                            self.launch_kernel(
                                api,
                                reduce_fn,
                                r_gx,
                                m_active_u32,
                                256,
                                stream,
                                &mut rprm,
                            );
                        } else {
                            let mut rprm: [*mut c_void; 8] = [
                                &mut rg.0 as *mut _ as *mut c_void, &mut rg.1 as *mut _ as *mut c_void,
                                &mut rg.2 as *mut _ as *mut c_void, &mut rg.3 as *mut _ as *mut c_void,
                                &mut rg.4 as *mut _ as *mut c_void, &mut rg.5 as *mut _ as *mut c_void,
                                &mut rg.6 as *mut _ as *mut c_void, &mut rg.7 as *mut _ as *mut c_void,
                            ];
                            self.launch_kernel(
                                api,
                                reduce_fn,
                                r_gx,
                                m_active_u32,
                                256,
                                stream,
                                &mut rprm,
                            );
                        }
                        if let Some(dt) = dispatch_tel.as_deref_mut() {
                            let wgs = u64::from(r_gx) * u64::from(m_active_u32);
                            dt.record_dispatch(
                                "splitk_reduce_swiglu_i8",
                                DispatchCategory::Utility,
                                wgs,
                                wgs,
                            );
                        }
                        if self.fwht_wdown_2pass {
                            stamp(13);
                            stamped_13 = true;
                            self.dispatch_wdown_rot128_p2_quant_i8(
                                stream,
                                red_out_f32,
                                sc.up_bda,
                                m_active_u32,
                                self.d_ffn as u32,
                                0u32,
                                clock_ctx,
                                &mut dispatch_tel,
                            );
                            down_uses_per_row = true;
                        }
                    } else if let Some(dp4a_fn) = self.aux_fn_or_err(|a| a.gemv_gate_up_swiglu_i8_dp4a) {
                        let (launch_out_f32, launch_flags) = if self.fwht_wdown_2pass {
                            let f32_out = if sc.gate_bda != 0 {
                                sc.gate_bda
                            } else if slice_bytes <= self.splitk_partial_buf.bytes {
                                self.splitk_partial_buf.ptr
                            } else {
                                Self::record_cu_launch_rc(&self.last_launch_err, 2, 0, 0, 0, 0, 0);
                                return (false, false);
                            };
                            (f32_out, (gu_flags & !4u32) | 8u32)
                        } else {
                            (sc.gate_bda, gu_flags)
                        };
                        let mut pgu = (
                            wg_ptr,
                            wu_ptr,
                            sc.norm_f16_bda,
                            launch_out_f32,
                            sc.up_bda,
                            m_active_u32,
                            self.d_ffn as u32,
                            self.d_model as u32,
                            launch_flags,
                        );
                        let mut prm: [*mut c_void; 9] = [
                            &mut pgu.0 as *mut _ as *mut c_void, &mut pgu.1 as *mut _ as *mut c_void,
                            &mut pgu.2 as *mut _ as *mut c_void, &mut pgu.3 as *mut _ as *mut c_void,
                            &mut pgu.4 as *mut _ as *mut c_void, &mut pgu.5 as *mut _ as *mut c_void,
                            &mut pgu.6 as *mut _ as *mut c_void, &mut pgu.7 as *mut _ as *mut c_void,
                            &mut pgu.8 as *mut _ as *mut c_void,
                        ];
                        let gx = if self.fwht_wdown {
                            (self.d_ffn as u32) / 128
                        } else {
                            (self.d_ffn as u32).div_ceil(32)
                        };
                        self.launch_kernel(
                            api,
                            dp4a_fn,
                            gx,
                            1,
                            256,
                            stream,
                            &mut prm,
                        );
                        if let Some(dt) = dispatch_tel.as_deref_mut() {
                            let wgs = u64::from(gx);
                            dt.record_dispatch("gemv_gate_up_swiglu_i8_dp4a", DispatchCategory::Dp4a, wgs, wgs);
                        }
                        if self.fwht_wdown_2pass {
                            stamp(13);
                            stamped_13 = true;
                            self.dispatch_wdown_rot128_p2_quant_i8(
                                stream,
                                launch_out_f32,
                                sc.up_bda,
                                m_active_u32,
                                self.d_ffn as u32,
                                0u32,
                                clock_ctx,
                                &mut dispatch_tel,
                            );
                            down_uses_per_row = true;
                        }
                    } else {
                        return (false, false);
                    }
                } else if let Some(dp4a_fn) = self.aux_fn_or_err(|a| a.gemv_gate_up_swiglu_i8_dp4a) {
                    let slice_bytes = u64::from(m_active_u32) * (self.d_ffn as u64) * 4u64;
                    let (launch_out_f32, launch_flags) = if self.fwht_wdown_2pass {
                        let f32_out = if sc.gate_bda != 0 {
                            sc.gate_bda
                        } else if slice_bytes <= self.splitk_partial_buf.bytes {
                            self.splitk_partial_buf.ptr
                        } else {
                            Self::record_cu_launch_rc(&self.last_launch_err, 2, 0, 0, 0, 0, 0);
                            return (false, false);
                        };
                        (f32_out, (gu_flags & !4u32) | 8u32)
                    } else {
                        (sc.gate_bda, gu_flags)
                    };
                    let mut pgu = (
                        wg_ptr,
                        wu_ptr,
                        sc.norm_f16_bda,
                        launch_out_f32,
                        sc.up_bda,
                        m_active_u32,
                        self.d_ffn as u32,
                        self.d_model as u32,
                        launch_flags,
                    );
                    let mut prm: [*mut c_void; 9] = [
                        &mut pgu.0 as *mut _ as *mut c_void, &mut pgu.1 as *mut _ as *mut c_void,
                        &mut pgu.2 as *mut _ as *mut c_void, &mut pgu.3 as *mut _ as *mut c_void,
                        &mut pgu.4 as *mut _ as *mut c_void, &mut pgu.5 as *mut _ as *mut c_void,
                        &mut pgu.6 as *mut _ as *mut c_void, &mut pgu.7 as *mut _ as *mut c_void,
                        &mut pgu.8 as *mut _ as *mut c_void,
                    ];
                    let gx = if self.fwht_wdown {
                        (self.d_ffn as u32) / 128
                    } else {
                        (self.d_ffn as u32).div_ceil(32)
                    };
                    self.launch_kernel(
                        api,
                        dp4a_fn,
                        gx,
                        1,
                        256,
                        stream,
                        &mut prm,
                    );
                    if let Some(dt) = dispatch_tel.as_deref_mut() {
                        let wgs = u64::from(gx);
                        dt.record_dispatch("gemv_gate_up_swiglu_i8_dp4a", DispatchCategory::Dp4a, wgs, wgs);
                    }
                    if self.fwht_wdown_2pass {
                        stamp(13);
                        stamped_13 = true;
                        self.dispatch_wdown_rot128_p2_quant_i8(
                            stream,
                            launch_out_f32,
                            sc.up_bda,
                            m_active_u32,
                            self.d_ffn as u32,
                            0u32,
                            clock_ctx,
                            &mut dispatch_tel,
                        );
                        down_uses_per_row = true;
                    }
                } else {
                    return (false, false);
                }
            } else {
                let f32_need_bytes = (m_active as u64) * (self.d_ffn as u64) * 4u64;
                let f32_out_opt = if sc.gate_bda != 0 {
                    Some(sc.gate_bda)
                } else if f32_need_bytes <= self.splitk_partial_buf.bytes {
                    Some(self.splitk_partial_buf.ptr)
                } else {
                    None
                };
                let f16_data_bytes = (m_active as u64) * (self.d_ffn as u64) * 2u64;
                let f16_amax_off = (f16_data_bytes + 255u64) & !255u64;
                let f16_amax_need_bytes = f16_amax_off + (m_active as u64) * 4u64;
                let f16_amax_out_opt = if sc.gate_bda != 0 && f16_amax_need_bytes <= f32_need_bytes {
                    Some((sc.gate_bda, sc.gate_bda + f16_amax_off))
                } else if f16_amax_need_bytes <= self.splitk_partial_buf.bytes {
                    Some((
                        self.splitk_partial_buf.ptr,
                        self.splitk_partial_buf.ptr + f16_amax_off,
                    ))
                } else {
                    None
                };
                let base_row_gu = imma_per_row
                    && !is_twin
                    && !is_g128
                    && plan.gate.kind == GpuWeightKind::GpuTcI8Row
                    && plan.up.kind == GpuWeightKind::GpuTcI8Row;
                let use_row_m128_gu = m_active >= 64
                    && base_row_gu
                    && self.d_ffn > 64;
                let use_row_m32n32_gu = m_active > 16
                    && m_active <= 32
                    && self.ctx.arch_profile.is_ampere_plus()
                    && base_row_gu
                    && self.d_ffn > 32
                    && f32_out_opt.is_some();
                // `gemm_gate_up_swiglu_i8_tc_row_m128` emits `out_g128`/`out_g32` directly into `sc.up_bda`
                // so `W_down` keeps 128-wide block activation precision (preserving >= 0.9985 on Qwen3-4B's
                // 9728-wide FFN while avoiding an extra FP32 GMEM write + `rmsnorm_quant_i8` launch).
                let can_n64_gelu = !use_row_m128_gu
                    && !use_row_m32n32_gu
                    && (self.d_ffn % 32 == 0)
                    && (gu_flags & 4) != 0
                    && f32_out_opt.is_some();
                let use_m32n64 = m_active > 16 && m_active <= 32 && can_n64_gelu;
                let use_m64n64 = m_active > 32 && can_n64_gelu;
                let (func, pname, cfg) = if m_active <= 16 {
                    (
                        clock_ctx.map_or(fns.gemm_gate_up_swiglu_i8_tc_m16, |(cf, _)| {
                            cf.fns.gemm_gate_up_swiglu_i8_tc_m16
                        }),
                        GEMM_GATE_UP_SWIGLU_TC_M16_CFG.name,
                        GEMM_GATE_UP_SWIGLU_TC_M16_CFG,
                    )
                } else if use_row_m32n32_gu {
                    let f = match clock_ctx {
                        Some((cf, _)) => cf.fns.gemm_gate_up_swiglu_i8_tc_row_m32n32,
                        None => match fns.gemm_gate_up_swiglu_i8_tc_row_m32n32 {
                            Some(f) => f,
                            None => match self.aux_fn_or_err(|a| {
                                a.gemm_gate_up_swiglu_i8_tc_row_m32n32
                                    .expect("row_m32n32 present in Aux on SM 7.5")
                            }) {
                                Some(f) => f,
                                None => return (false, false),
                            },
                        },
                    };
                    (
                        f,
                        GEMM_GATE_UP_SWIGLU_ROW_M32N32_CFG.name,
                        GEMM_GATE_UP_SWIGLU_ROW_M32N32_CFG,
                    )
                } else if use_m32n64 {
                    (
                        clock_ctx.map_or(fns.gemm_gate_up_swiglu_i8_tc_m32n64, |(cf, _)| {
                            cf.fns.gemm_gate_up_swiglu_i8_tc_m32n64
                        }),
                        GEMM_GATE_UP_SWIGLU_TC_M32N64_CFG.name,
                        GEMM_GATE_UP_SWIGLU_TC_M32N64_CFG,
                    )
                } else if use_row_m128_gu {
                    if prefer_swiglu_m64n128_tile(&self.ctx.arch_profile, m_active, self.d_ffn as u32) {
                        let f = match clock_ctx {
                            Some((cf, _)) => match cf.fns.gemm_gate_up_swiglu_i8_tc_row_m64n128 {
                                Some(f) => f,
                                None => cf.fns.gemm_gate_up_swiglu_i8_tc_row_m128,
                            },
                            None => match self.aux_fn_or_err(|a| {
                                a.gemm_gate_up_swiglu_i8_tc_row_m64n128
                                    .unwrap_or(a.gemm_gate_up_swiglu_i8_tc_row_m128)
                            }) {
                                Some(f) => f,
                                None => return (false, false),
                            },
                        };
                        (
                            f,
                            GEMM_GATE_UP_SWIGLU_TC_ROW_M64N128_CFG.name,
                            GEMM_GATE_UP_SWIGLU_TC_ROW_M64N128_CFG,
                        )
                    } else {
                        let f = match clock_ctx {
                            Some((cf, _)) => cf.fns.gemm_gate_up_swiglu_i8_tc_row_m128,
                            None => match self.aux_fn_or_err(|a| a.gemm_gate_up_swiglu_i8_tc_row_m128) {
                                Some(f) => f,
                                None => return (false, false),
                            },
                        };
                        (
                            f,
                            GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG.name,
                            GEMM_GATE_UP_SWIGLU_TC_ROW_M128_CFG,
                        )
                    }
                } else if use_m64n64 {
                    (
                        clock_ctx.map_or(fns.gemm_gate_up_swiglu_i8_tc_m64n64, |(cf, _)| {
                            cf.fns.gemm_gate_up_swiglu_i8_tc_m64n64
                        }),
                        GEMM_GATE_UP_SWIGLU_TC_M64N64_CFG.name,
                        GEMM_GATE_UP_SWIGLU_TC_M64N64_CFG,
                    )
                } else {
                    let f = match clock_ctx {
                        Some((cf, _)) => cf.fns.gemm_gate_up_swiglu_i8_tc_m64,
                        None => match self.aux_fn_or_err(|a| a.gemm_gate_up_swiglu_i8_tc_m64) {
                            Some(f) => f,
                            None => return (false, false),
                        },
                    };
                    (f, GEMM_GATE_UP_SWIGLU_TC_M64_CFG.name, GEMM_GATE_UP_SWIGLU_TC_M64_CFG)
                };
                let gx = (self.d_ffn as u32).div_ceil(cfg.bn);
                let gy = m_active_u32.div_ceil(cfg.bm);
                let base_wgs = gx * gy;
                let stream_k_plan = if m_active > 16
                    && !use_m64n64
                    && !use_m32n64
                    && !use_row_m128_gu
                    && !use_row_m32n32_gu
                    && !self.fwht_wdown_2pass
                {
                    self.choose_stream_k_swiglu(base_wgs, self.d_model as u32, cfg.bm, 1)
                } else {
                    None
                };
                if let Some((dp_tiles, sk_ctas)) = stream_k_plan {
                    let (sk_func, sk_pname, sk_cfg) = {
                        let f = match clock_ctx {
                            Some((cf, _)) => cf.fns.gemm_gate_up_swiglu_i8_tc_m64_sk,
                            None => match self.aux_fn_or_err(|a| a.gemm_gate_up_swiglu_i8_tc_m64_sk) {
                                Some(f) => f,
                                None => return (false, false),
                            },
                        };
                        (f, GEMM_GATE_UP_SWIGLU_TC_M64_SK_CFG.name, GEMM_GATE_UP_SWIGLU_TC_M64_SK_CFG)
                    };
                    let sk_reduce_fn = match clock_ctx {
                        Some((cf, _)) => cf.fns.streamk_reduce_swiglu_i8,
                        None => match self.aux_fn_or_err(|a| a.streamk_reduce_swiglu_i8) {
                            Some(f) => f,
                            None => return (false, false),
                        },
                    };
                    let mut pgu = (
                        wg_ptr,
                        wu_ptr,
                        sc.norm_f16_bda,
                        sc.gate_bda,
                        sc.up_bda,
                        m_active_u32,
                        self.d_ffn as u32,
                        self.d_model as u32,
                        gu_flags,
                        self.splitk_partial_buf.ptr,
                        dp_tiles,
                        sk_ctas,
                        clock_ctx.map_or(0u64, |(_, ptr)| ptr),
                    );
                    let sk_grid_x = dp_tiles + sk_ctas;
                    let sk_dyn_smem =
                        gemm_tc_dyn_smem_bytes_for_profile(&sk_cfg, &self.ctx.arch_profile, true);
                    if clock_ctx.is_some() {
                        let mut prm: [*mut c_void; 13] = [
                            &mut pgu.0 as *mut _ as *mut c_void, &mut pgu.1 as *mut _ as *mut c_void,
                            &mut pgu.2 as *mut _ as *mut c_void, &mut pgu.3 as *mut _ as *mut c_void,
                            &mut pgu.4 as *mut _ as *mut c_void, &mut pgu.5 as *mut _ as *mut c_void,
                            &mut pgu.6 as *mut _ as *mut c_void, &mut pgu.7 as *mut _ as *mut c_void,
                            &mut pgu.8 as *mut _ as *mut c_void, &mut pgu.9 as *mut _ as *mut c_void,
                            &mut pgu.10 as *mut _ as *mut c_void, &mut pgu.11 as *mut _ as *mut c_void,
                            &mut pgu.12 as *mut _ as *mut c_void,
                        ];
                        self.launch_kernel_3d_smem(
                            api,
                            sk_func,
                            sk_grid_x,
                            1,
                            1,
                            sk_cfg.threads(),
                            sk_dyn_smem,
                            stream,
                            &mut prm,
                        );
                    } else {
                        let mut prm: [*mut c_void; 12] = [
                            &mut pgu.0 as *mut _ as *mut c_void, &mut pgu.1 as *mut _ as *mut c_void,
                            &mut pgu.2 as *mut _ as *mut c_void, &mut pgu.3 as *mut _ as *mut c_void,
                            &mut pgu.4 as *mut _ as *mut c_void, &mut pgu.5 as *mut _ as *mut c_void,
                            &mut pgu.6 as *mut _ as *mut c_void, &mut pgu.7 as *mut _ as *mut c_void,
                            &mut pgu.8 as *mut _ as *mut c_void, &mut pgu.9 as *mut _ as *mut c_void,
                            &mut pgu.10 as *mut _ as *mut c_void, &mut pgu.11 as *mut _ as *mut c_void,
                        ];
                        self.launch_kernel_3d_smem(
                            api,
                            sk_func,
                            sk_grid_x,
                            1,
                            1,
                            sk_cfg.threads(),
                            sk_dyn_smem,
                            stream,
                            &mut prm,
                        );
                    }
                    if let Some(dt) = dispatch_tel.as_deref_mut() {
                        let wgs = u64::from(sk_grid_x);
                        dt.record_dispatch(sk_pname, DispatchCategory::CoopMat, wgs, wgs);
                    }
                    let mut rg = (
                        self.splitk_partial_buf.ptr,
                        sc.gate_bda,
                        sc.up_bda,
                        m_active_u32,
                        self.d_ffn as u32,
                        self.d_model as u32,
                        dp_tiles,
                        sk_ctas,
                        sk_cfg.bm,
                        gu_flags,
                        clock_ctx.map_or(0u64, |(_, ptr)| ptr),
                    );
                    let red_wgs = sk_ctas - 1;
                    if clock_ctx.is_some() {
                        let mut rprm: [*mut c_void; 11] = [
                            &mut rg.0 as *mut _ as *mut c_void, &mut rg.1 as *mut _ as *mut c_void,
                            &mut rg.2 as *mut _ as *mut c_void, &mut rg.3 as *mut _ as *mut c_void,
                            &mut rg.4 as *mut _ as *mut c_void, &mut rg.5 as *mut _ as *mut c_void,
                            &mut rg.6 as *mut _ as *mut c_void, &mut rg.7 as *mut _ as *mut c_void,
                            &mut rg.8 as *mut _ as *mut c_void, &mut rg.9 as *mut _ as *mut c_void,
                            &mut rg.10 as *mut _ as *mut c_void,
                        ];
                        self.launch_kernel(
                            api,
                            sk_reduce_fn,
                            red_wgs,
                            1,
                            256,
                            stream,
                            &mut rprm,
                        );
                    } else {
                        let mut rprm: [*mut c_void; 10] = [
                            &mut rg.0 as *mut _ as *mut c_void, &mut rg.1 as *mut _ as *mut c_void,
                            &mut rg.2 as *mut _ as *mut c_void, &mut rg.3 as *mut _ as *mut c_void,
                            &mut rg.4 as *mut _ as *mut c_void, &mut rg.5 as *mut _ as *mut c_void,
                            &mut rg.6 as *mut _ as *mut c_void, &mut rg.7 as *mut _ as *mut c_void,
                            &mut rg.8 as *mut _ as *mut c_void, &mut rg.9 as *mut _ as *mut c_void,
                        ];
                        self.launch_kernel(
                            api,
                            sk_reduce_fn,
                            red_wgs,
                            1,
                            256,
                            stream,
                            &mut rprm,
                        );
                    }
                    if let Some(dt) = dispatch_tel.as_deref_mut() {
                        let wgs = u64::from(red_wgs);
                        dt.record_dispatch("streamk_reduce_swiglu_i8", DispatchCategory::Utility, wgs, wgs);
                    }
                } else {
                let swiglu_min_k =
                    if m_active <= 32 && base_wgs < (self.ctx.sm_count.max(1) as u32) {
                        1024
                    } else {
                        2048
                    };
                let split_k = if use_m64n64
                    || use_m32n64
                    || use_row_m128_gu
                    || use_row_m32n32_gu
                    || self.fwht_wdown_2pass
                {
                    1
                } else {
                    self.choose_split_k(
                        base_wgs,
                        m_active,
                        2 * self.d_ffn,
                        self.d_model as u32,
                        false,
                        swiglu_min_k,
                    )
                };
                let dyn_smem = gemm_tc_dyn_smem_bytes_for_profile(&cfg, &self.ctx.arch_profile, true);
                if split_k > 1 {
                    let p_gate = self.splitk_partial_buf.ptr;
                    let p_up = p_gate
                        + u64::from(split_k) * u64::from(m_active_u32) * (self.d_ffn as u64) * 4u64;
                    let mut pgu = (
                        wg_ptr,
                        wu_ptr,
                        sc.norm_f16_bda,
                        p_gate,
                        p_up,
                        m_active_u32,
                        self.d_ffn as u32,
                        self.d_model as u32,
                        gu_flags,
                        clock_ctx.map_or(0u64, |(_, ptr)| ptr),
                    );
                    if clock_ctx.is_some() {
                        let mut prm: [*mut c_void; 10] = [
                            &mut pgu.0 as *mut _ as *mut c_void, &mut pgu.1 as *mut _ as *mut c_void,
                            &mut pgu.2 as *mut _ as *mut c_void, &mut pgu.3 as *mut _ as *mut c_void,
                            &mut pgu.4 as *mut _ as *mut c_void, &mut pgu.5 as *mut _ as *mut c_void,
                            &mut pgu.6 as *mut _ as *mut c_void, &mut pgu.7 as *mut _ as *mut c_void,
                            &mut pgu.8 as *mut _ as *mut c_void, &mut pgu.9 as *mut _ as *mut c_void,
                        ];
                        self.launch_kernel_3d_smem(
                            api,
                            func,
                            gx,
                            gy,
                            split_k,
                            cfg.threads(),
                            dyn_smem,
                            stream,
                            &mut prm,
                        );
                    } else {
                        let mut prm: [*mut c_void; 9] = [
                            &mut pgu.0 as *mut _ as *mut c_void, &mut pgu.1 as *mut _ as *mut c_void,
                            &mut pgu.2 as *mut _ as *mut c_void, &mut pgu.3 as *mut _ as *mut c_void,
                            &mut pgu.4 as *mut _ as *mut c_void, &mut pgu.5 as *mut _ as *mut c_void,
                            &mut pgu.6 as *mut _ as *mut c_void, &mut pgu.7 as *mut _ as *mut c_void,
                            &mut pgu.8 as *mut _ as *mut c_void,
                        ];
                        self.launch_kernel_3d_smem(
                            api,
                            func,
                            gx,
                            gy,
                            split_k,
                            cfg.threads(),
                            dyn_smem,
                            stream,
                            &mut prm,
                        );
                    }
                    if let Some(dt) = dispatch_tel.as_deref_mut() {
                        let wgs = u64::from(base_wgs) * u64::from(split_k);
                        dt.record_dispatch(pname, DispatchCategory::CoopMat, wgs, wgs);
                    }
                    let mut rg = (
                        p_gate,
                        p_up,
                        sc.gate_bda,
                        sc.up_bda,
                        m_active_u32,
                        self.d_ffn as u32,
                        split_k,
                        gu_flags,
                        clock_ctx.map_or(0u64, |(_, ptr)| ptr),
                    );
                    let r_gx = (self.d_ffn as u32).div_ceil(1024);
                    let splitk_reduce_fn = clock_ctx.map_or(fns.splitk_reduce_swiglu_i8, |(cf, _)| {
                        cf.fns.splitk_reduce_swiglu_i8
                    });
                    if clock_ctx.is_some() {
                        let mut rprm: [*mut c_void; 9] = [
                            &mut rg.0 as *mut _ as *mut c_void, &mut rg.1 as *mut _ as *mut c_void,
                            &mut rg.2 as *mut _ as *mut c_void, &mut rg.3 as *mut _ as *mut c_void,
                            &mut rg.4 as *mut _ as *mut c_void, &mut rg.5 as *mut _ as *mut c_void,
                            &mut rg.6 as *mut _ as *mut c_void, &mut rg.7 as *mut _ as *mut c_void,
                            &mut rg.8 as *mut _ as *mut c_void,
                        ];
                        self.launch_kernel(
                            api,
                            splitk_reduce_fn,
                            r_gx,
                            m_active_u32,
                            256,
                            stream,
                            &mut rprm,
                        );
                    } else {
                        let mut rprm: [*mut c_void; 8] = [
                            &mut rg.0 as *mut _ as *mut c_void, &mut rg.1 as *mut _ as *mut c_void,
                            &mut rg.2 as *mut _ as *mut c_void, &mut rg.3 as *mut _ as *mut c_void,
                            &mut rg.4 as *mut _ as *mut c_void, &mut rg.5 as *mut _ as *mut c_void,
                            &mut rg.6 as *mut _ as *mut c_void, &mut rg.7 as *mut _ as *mut c_void,
                        ];
                        self.launch_kernel(
                            api,
                            splitk_reduce_fn,
                            r_gx,
                            m_active_u32,
                            256,
                            stream,
                            &mut rprm,
                        );
                    }
                    if let Some(dt) = dispatch_tel.as_deref_mut() {
                        let wgs = u64::from(r_gx) * u64::from(m_active_u32);
                        dt.record_dispatch("splitk_reduce_swiglu_i8", DispatchCategory::Utility, wgs, wgs);
                    }
                } else {
                    let use_n64_f32_gelu = use_m64n64 || use_m32n64 || use_row_m32n32_gu;
                    let use_wdown_p2_f16 = !use_n64_f32_gelu
                        && self.fwht_wdown_2pass
                        && use_row_m128_gu
                        && (gu_flags & 4096) != 0
                        && (self.d_ffn % 128 == 0)
                        && f16_amax_out_opt.is_some();
                    let use_wdown_p2_f32 = self.fwht_wdown_2pass && !use_wdown_p2_f16;
                    if use_wdown_p2_f32 && f32_out_opt.is_none() {
                        Self::record_cu_launch_rc(&self.last_launch_err, 2, 0, 0, 0, 0, 0);
                        return (false, false);
                    }
                    let use_wdown_f16_amax = !self.fwht_wdown_2pass
                        && !use_n64_f32_gelu
                        && self.smooth_wdown
                        && use_row_m128_gu
                        && plan.down.kind == GpuWeightKind::GpuTcI8Row
                        && (gu_flags & 4096) != 0
                        && (self.d_ffn % 128 == 0)
                        && f16_amax_out_opt.is_some();
                    let use_wdown_f32_row = !self.fwht_wdown_2pass
                        && !use_n64_f32_gelu
                        && self.smooth_wdown
                        && !use_wdown_f16_amax
                        && use_row_m128_gu
                        && plan.down.kind == GpuWeightKind::GpuTcI8Row
                        && f32_out_opt.is_some();
                    let (launch_out_f32, launch_flags) = if use_n64_f32_gelu {
                        (
                            f32_out_opt.unwrap_or(sc.gate_bda),
                            (gu_flags & !(4u32 | 2048u32 | 4096u32)) | 8u32,
                        )
                    } else if use_wdown_p2_f16 {
                        let (f16_buf, _amax_buf) = f16_amax_out_opt.unwrap();
                        (f16_buf, (gu_flags & !4u32) | 8192u32)
                    } else if use_wdown_p2_f32 {
                        (
                            f32_out_opt.unwrap_or(sc.gate_bda),
                            (gu_flags & !4u32) | 8u32,
                        )
                    } else if use_wdown_f16_amax {
                        let (f16_buf, amax_buf) = f16_amax_out_opt.unwrap();
                        // SAFETY: `amax_buf` covers `m_active * 4` writable bytes on live `stream`.
                        let rc = unsafe {
                            (api.cu_memset_d32_async)(amax_buf, 0, m_active, stream)
                        };
                        if rc != CUDA_SUCCESS {
                            Self::record_cu_launch_rc(
                                &self.last_launch_err,
                                rc,
                                0,
                                0,
                                0,
                                0,
                                0,
                            );
                        }
                        (f16_buf, (gu_flags & !4u32) | 8192u32)
                    } else if use_wdown_f32_row {
                        (
                            f32_out_opt.unwrap_or(sc.gate_bda),
                            (gu_flags & !4u32) | 8u32,
                        )
                    } else {
                        (sc.gate_bda, gu_flags)
                    };
                    let mut pgu = (
                        wg_ptr,
                        wu_ptr,
                        sc.norm_f16_bda,
                        launch_out_f32,
                        sc.up_bda,
                        m_active_u32,
                        self.d_ffn as u32,
                        self.d_model as u32,
                        launch_flags,
                        clock_ctx.map_or(0u64, |(_, ptr)| ptr),
                    );
                    if clock_ctx.is_some() {
                        let mut prm: [*mut c_void; 10] = [
                            &mut pgu.0 as *mut _ as *mut c_void, &mut pgu.1 as *mut _ as *mut c_void,
                            &mut pgu.2 as *mut _ as *mut c_void, &mut pgu.3 as *mut _ as *mut c_void,
                            &mut pgu.4 as *mut _ as *mut c_void, &mut pgu.5 as *mut _ as *mut c_void,
                            &mut pgu.6 as *mut _ as *mut c_void, &mut pgu.7 as *mut _ as *mut c_void,
                            &mut pgu.8 as *mut _ as *mut c_void, &mut pgu.9 as *mut _ as *mut c_void,
                        ];
                        self.launch_kernel_3d_smem(
                            api,
                            func,
                            gx,
                            gy,
                            1,
                            cfg.threads(),
                            dyn_smem,
                            stream,
                            &mut prm,
                        );
                    } else {
                        let mut prm: [*mut c_void; 9] = [
                            &mut pgu.0 as *mut _ as *mut c_void, &mut pgu.1 as *mut _ as *mut c_void,
                            &mut pgu.2 as *mut _ as *mut c_void, &mut pgu.3 as *mut _ as *mut c_void,
                            &mut pgu.4 as *mut _ as *mut c_void, &mut pgu.5 as *mut _ as *mut c_void,
                            &mut pgu.6 as *mut _ as *mut c_void, &mut pgu.7 as *mut _ as *mut c_void,
                            &mut pgu.8 as *mut _ as *mut c_void,
                        ];
                        self.launch_kernel_3d_smem(
                            api,
                            func,
                            gx,
                            gy,
                            1,
                            cfg.threads(),
                            dyn_smem,
                            stream,
                            &mut prm,
                        );
                    }
                    if let Some(dt) = dispatch_tel.as_deref_mut() {
                        let wgs = u64::from(base_wgs);
                        dt.record_dispatch(pname, DispatchCategory::CoopMat, wgs, wgs);
                    }
                    if use_wdown_p2_f16 {
                        stamp(13);
                        stamped_13 = true;
                        self.dispatch_wdown_rot128_p2_quant_i8(
                            stream,
                            launch_out_f32,
                            sc.up_bda,
                            m_active_u32,
                            self.d_ffn as u32,
                            1u32,
                            clock_ctx,
                            &mut dispatch_tel,
                        );
                        down_uses_per_row = true;
                    } else if use_wdown_p2_f32 {
                        stamp(13);
                        stamped_13 = true;
                        let p2_flags = if use_n64_f32_gelu { 2u32 } else { 0u32 };
                        self.dispatch_wdown_rot128_p2_quant_i8(
                            stream,
                            launch_out_f32,
                            sc.up_bda,
                            m_active_u32,
                            self.d_ffn as u32,
                            p2_flags,
                            clock_ctx,
                            &mut dispatch_tel,
                        );
                        down_uses_per_row = true;
                    } else if use_wdown_f16_amax {
                        stamp(13);
                        stamped_13 = true;
                        self.dispatch_rmsnorm(
                            stream,
                            launch_out_f32,
                            0,
                            0,
                            0,
                            sc.up_bda,
                            m_active_u32,
                            self.d_ffn as u32,
                            16u32 | 256u32 | 512u32 | 1024u32 | 32768u32,
                            clock_ctx,
                            &mut dispatch_tel,
                        );
                        down_uses_per_row = true;
                    } else if use_wdown_f32_row {
                        stamp(13);
                        stamped_13 = true;
                        self.dispatch_rmsnorm(
                            stream,
                            launch_out_f32,
                            0,
                            0,
                            0,
                            sc.up_bda,
                            m_active_u32,
                            self.d_ffn as u32,
                            16u32 | 256u32 | 512u32,
                            clock_ctx,
                            &mut dispatch_tel,
                        );
                        down_uses_per_row = true;
                    } else if use_n64_f32_gelu && (gu_flags & 4) != 0 {
                        stamp(13);
                        stamped_13 = true;
                        let mut q_flags = 2u32;
                        if gu_out_g32 {
                            q_flags |= 2048u32;
                        }
                        if self.fwht_wdown {
                            q_flags |= 4096u32;
                        }
                        self.dispatch_gelu_quant_i8(
                            stream,
                            launch_out_f32,
                            sc.up_bda,
                            m_active_u32,
                            self.d_ffn as u32,
                            q_flags,
                            clock_ctx,
                            &mut dispatch_tel,
                        );
                    }
                }
                }
            }
        }

        // 13..14: ffn_mid_quant (0 duration when quant is fused into Gate+Up; measures `gelu_quant_i8` for n64 / non-gated FFN)
        if !stamped_13 {
            stamp(13);
        }

        // 14..15: ffn_down_gemm
        stamp(14);
        let has_ffn_post = nb.ffn_post_norm != 0;
        let down_act_flags = if down_uses_per_row {
            32u32
        } else if gu_out_g32 {
            128u32
        } else {
            64u32
        };
        let (next_attn_fused, pool_fused) = if self.post_norm {
            self.dispatch_matmul_i8(
                stream,
                layer_vram_ptr,
                &plan.down,
                m_active,
                sc.up_bda,
                down_act_flags,
                nb.ffn_down_bias,
                sc.norm_f32_bda,
                false,
                clock_ctx,
                &mut dispatch_tel,
            );
            stamp(15);
            stamp(16);
            if self.use_layer_norm {
                self.dispatch_layernorm(
                    stream,
                    x_active_ptr,
                    sc.norm_f32_bda,
                    nb.ffn_norm,
                    nb.ffn_norm_bias,
                    x_active_ptr,
                    0,
                    m_active_u32,
                    self.d_model as u32,
                    1u32 | 4u32,
                    clock_ctx,
                    &mut dispatch_tel,
                );
            } else {
                self.dispatch_rmsnorm(
                    stream,
                    x_active_ptr,
                    sc.norm_f32_bda,
                    nb.ffn_norm,
                    x_active_ptr,
                    0,
                    m_active_u32,
                    self.d_model as u32,
                    1u32 | 4u32,
                    clock_ctx,
                    &mut dispatch_tel,
                );
            }
            (false, false)
        } else {
            let down_out = if has_ffn_post { sc.norm_f32_bda } else { x_active_ptr };
            let next_attn_spec = if allow_next_norm_fuse
                && !has_ffn_post
                && !self.use_layer_norm
                && layer_idx + 1 < self.num_layers
            {
                let next_nb = &self.meta.layers[layer_idx + 1];
                if next_nb.attn_post_norm == 0 {
                    let mut nf = 256u32 | dmodel_norm_i8_bit | qkv_norm_xform;
                    if next_needs_norm_f32 {
                        nf |= 4u32;
                    }
                    Some((next_nb.attn_norm, sc.norm_f32_bda, sc.norm_f16_bda, nf))
                } else {
                    None
                }
            } else {
                None
            };
            let is_final = layer_idx + 1 == self.num_layers;
            let final_pool_spec = if is_final
                && !has_ffn_post
                && !self.use_layer_norm
                && m_active == 1
                && nb.ffn_down_bias == 0
            {
                final_pool.map(|(d_mrl, do_l2, pool_out_ptr)| {
                    (
                        self.meta.output_norm_bda,
                        pool_out_ptr,
                        d_mrl,
                        self.has_output_norm,
                        do_l2,
                    )
                })
            } else {
                None
            };
            let (down_res, _, _) = self.dispatch_matmul_i8_with_norm_ex(
                stream,
                layer_vram_ptr,
                &plan.down,
                m_active,
                sc.up_bda,
                0,
                down_act_flags,
                nb.ffn_down_bias,
                down_out,
                !has_ffn_post,
                next_attn_spec,
                None,
                final_pool_spec,
                clock_ctx,
                &mut dispatch_tel,
            );
            let res_pair = if final_pool_spec.is_some() {
                (false, down_res)
            } else {
                (down_res, false)
            };

            // 15..16: ffn_post_norm
            stamp(15);
            if has_ffn_post {
                if self.use_layer_norm {
                    self.dispatch_layernorm(
                        stream,
                        sc.norm_f32_bda,
                        0,
                        nb.ffn_post_norm,
                        nb.ffn_post_norm_bias,
                        sc.norm_f32_bda,
                        0,
                        m_active_u32,
                        self.d_model as u32,
                        4u32,
                        clock_ctx,
                        &mut dispatch_tel,
                    );
                } else {
                    self.dispatch_rmsnorm(
                        stream,
                        sc.norm_f32_bda,
                        0,
                        nb.ffn_post_norm,
                        sc.norm_f32_bda,
                        0,
                        m_active_u32,
                        self.d_model as u32,
                        4u32,
                        clock_ctx,
                        &mut dispatch_tel,
                    );
                }
            }

            // 16..17: ffn_residual_add
            stamp(16);
            if has_ffn_post {
                self.dispatch_rmsnorm(
                    stream,
                    x_active_ptr,
                    sc.norm_f32_bda,
                    0,
                    0,
                    0,
                    m_active_u32,
                    self.d_model as u32,
                    8u32,
                    clock_ctx,
                    &mut dispatch_tel,
                );
            }
            res_pair
        };

        // 17..18: evict / layer end
        stamp(17);
        stamp(18);
        (next_attn_fused, pool_fused)
    }
}
