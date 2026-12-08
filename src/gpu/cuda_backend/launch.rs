// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! CUDA kernel launch helpers, Split-K/Stream-K dispatch, norm/GEMM/QKV/pooling launchers.

use std::ffi::c_void;
use std::ptr;

use crate::error::GeruError;
use crate::gpu::cuda_sys::*;
use crate::gpu::memory::{GpuWeightKind, LayerMatrixSpec, LayerNormBdas, LayerPlanGpu, MetaVramLayout};
use crate::gpu::profiler::{DispatchCategory, GpuDispatchTelemetry};
use crate::gpu::ptx_kernels::{
    gemm_tc_dyn_smem_bytes_for_profile, CUDA_QKV_PREP_THREADS, GEMM_I8_TC_G128_M128N64_CFG,
    GEMM_I8_TC_G128_M128_CFG, GEMM_I8_TC_M16_CFG, GEMM_I8_TC_M32N64_CFG, GEMM_I8_TC_M32_CFG,
    GEMM_I8_TC_M64_CFG, GEMM_I8_TC_ROW_M128N64_CFG, GEMM_I8_TC_ROW_M128_CFG,
    GEMM_QKV_I8_TC_M16_CFG, GEMM_QKV_I8_TC_M32N64_CFG, GEMM_QKV_I8_TC_M32_CFG,
    GEMM_QKV_I8_TC_M64_CFG, GEMM_QKV_I8_TC_ROW_M128_CFG,
};

use super::buffers::CudaLaunchError;
use super::engine::{choose_split_k_for_arch, prefer_m128n64_tile, CudaGpuEngine};
use super::functions::{CudaAuxFunctions, CudaClockFunctions};
#[cfg(test)]
use super::tests;

impl CudaGpuEngine {
    #[inline]
    pub(super) fn record_cu_launch_rc(
        last_launch_err: &std::cell::Cell<Option<CudaLaunchError>>,
        rc: i32,
        gx: u32,
        gy: u32,
        gz: u32,
        threads: u32,
        shared_mem_bytes: u32,
    ) {
        if rc != CUDA_SUCCESS {
            if crate::geru_env::gpu_verbose() {
                eprintln!(
                    "[GERU-CUDA] ERROR: cuLaunchKernel failed rc={} (grid={}x{}x{}, thr={}, smem={})",
                    rc, gx, gy, gz, threads, shared_mem_bytes
                );
            }
            if last_launch_err.get().is_none() {
                last_launch_err.set(Some(CudaLaunchError {
                    rc,
                    gx,
                    gy,
                    gz,
                    threads,
                    shared_mem_bytes,
                }));
            }
        }
    }

    #[inline]
    #[cfg(test)]
    pub(super) fn take_launch_error_from(
        last_launch_err: &std::cell::Cell<Option<CudaLaunchError>>,
    ) -> Result<(), GeruError> {
        if let Some(err) = last_launch_err.take() {
            Err(GeruError::Custom(err.to_string()))
        } else {
            Ok(())
        }
    }

    #[inline]
    pub(super) fn clear_launch_error(&self) {
        self.last_launch_err.set(None);
        *self.last_aux_err.borrow_mut() = None;
    }

    #[inline]
    pub(super) fn take_launch_error(&self) -> Result<(), GeruError> {
        if let Some(aux_err) = self.last_aux_err.borrow_mut().take() {
            self.last_launch_err.set(None);
            return Err(GeruError::Custom(aux_err));
        }
        if let Some(err) = self.last_launch_err.take() {
            let detail = err.to_string();
            return self
                .ctx
                .check_driver_rc(err.rc, &detail)
                .map_err(GeruError::Custom);
        }
        Ok(())
    }

    #[inline]
    pub(super) fn aux_fn_or_err(&self, pick: impl FnOnce(&CudaAuxFunctions) -> CUfunction) -> Option<CUfunction> {
        match self.ctx.aux_fns() {
            Ok(aux) => Some(pick(aux)),
            Err(e) => {
                let msg = format!("CUDA Aux PTX module load failed: {}", e);
                if crate::geru_env::gpu_verbose() {
                    eprintln!("[GERU-CUDA] ERROR: {}", msg);
                }
                let mut slot = self.last_aux_err.borrow_mut();
                if slot.is_none() {
                    *slot = Some(msg);
                }
                None
            }
        }
    }

    pub(super) fn needs_aux_for_pass(&self, seq_len: usize) -> bool {
        if self.ctx.aux_module.get().is_some() {
            return false;
        }
        self.needs_aux_for_pass_when_unloaded(seq_len)
    }

    pub fn needs_aux_for_pass_when_unloaded(&self, seq_len: usize) -> bool {
        let f32_in = self.needs_f32_input();
        if self.has_token_embd_norm
            || (f32_in && (self.meta.position_embd_bda != 0 || self.meta.token_types_bda != 0))
        {
            return true;
        }
        if self.num_layers == 0 {
            return false;
        }
        if self.use_layer_norm || self.head_dim != 128 {
            return true;
        }
        if self.ctx.arch_profile.is_ampere_plus() && self.head_dim == 128 && seq_len > 32 {
            return true;
        }
        if !self.d_model.is_multiple_of(128)
            || !self.d_ffn.is_multiple_of(128)
            || !self.q_dim.is_multiple_of(128)
            || !self.d_model.is_multiple_of(16)
            || !self.q_dim.is_multiple_of(16)
            || !self.kv_dim.is_multiple_of(16)
            || !self.d_ffn.is_multiple_of(16)
        {
            return true;
        }
        let has_row_mat = self.layer_plans.iter().any(|p| {
            [
                p.q.kind,
                p.k.kind,
                p.v.kind,
                p.o.kind,
                p.gate.kind,
                p.up.kind,
                p.down.kind,
            ]
            .into_iter()
            .any(|k| k == GpuWeightKind::GpuTcI8Row)
        });
        if seq_len >= 64 && (self.effective_imma_per_row() || has_row_mat) {
            return true;
        }
        let is_non_gated_gelu = self
            .layer_plans
            .iter()
            .all(|p| p.gate_up_twin.is_none() && p.gate.kind == GpuWeightKind::None);
        if !is_non_gated_gelu {
            let dp4a_m_max = if seq_len <= 4 { seq_len } else { 4 };
            let slice_bytes_max = (dp4a_m_max as u64) * (self.d_ffn as u64) * 4u64;
            if slice_bytes_max > 0 && (self.splitk_partial_buf.bytes / 2) < slice_bytes_max {
                return true;
            }
            let f32_need_bytes = (seq_len as u64) * (self.d_ffn as u64) * 4u64;
            let has_f32_out =
                self.scratch.gate_bda != 0 || f32_need_bytes <= self.splitk_partial_buf.bytes;
            if seq_len > 16 && (!self.d_ffn.is_multiple_of(32) || !has_f32_out) {
                return true;
            }
        }
        false
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_kernel_with_err(
        last_launch_err: &std::cell::Cell<Option<CudaLaunchError>>,
        api: &CudaApi,
        func: CUfunction,
        gx: u32,
        gy: u32,
        threads: u32,
        stream: CUstream,
        params: &mut [*mut c_void],
    ) {
        Self::launch_kernel_3d_smem_with_err(
            last_launch_err,
            api,
            func,
            gx,
            gy,
            1,
            threads,
            0,
            stream,
            params,
        );
    }

    #[inline]
    pub(super) fn launch_kernel(
        &self,
        api: &CudaApi,
        func: CUfunction,
        gx: u32,
        gy: u32,
        threads: u32,
        stream: CUstream,
        params: &mut [*mut c_void],
    ) {
        self.launch_kernel_3d(api, func, gx, gy, 1, threads, stream, params);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_kernel_3d(
        &self,
        api: &CudaApi,
        func: CUfunction,
        gx: u32,
        gy: u32,
        gz: u32,
        threads: u32,
        stream: CUstream,
        params: &mut [*mut c_void],
    ) {
        self.launch_kernel_3d_smem(api, func, gx, gy, gz, threads, 0, stream, params);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_kernel_3d_smem(
        &self,
        api: &CudaApi,
        func: CUfunction,
        gx: u32,
        gy: u32,
        gz: u32,
        threads: u32,
        shared_mem_bytes: u32,
        stream: CUstream,
        params: &mut [*mut c_void],
    ) {
        Self::launch_kernel_3d_smem_with_err(
            &self.last_launch_err,
            api,
            func,
            gx,
            gy,
            gz,
            threads,
            shared_mem_bytes,
            stream,
            params,
        );
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_kernel_3d_smem_with_err(
        last_launch_err: &std::cell::Cell<Option<CudaLaunchError>>,
        api: &CudaApi,
        func: CUfunction,
        gx: u32,
        gy: u32,
        gz: u32,
        threads: u32,
        shared_mem_bytes: u32,
        stream: CUstream,
        params: &mut [*mut c_void],
    ) {
        if gx == 0 || gy == 0 || gz == 0 {
            return;
        }
        // SAFETY: Kernel parameters in `params` point to valid caller stack slots matching `func`'s ABI; grid/block dims are non-zero.
        let rc = unsafe {
            (api.cu_launch_kernel)(
                func,
                gx,
                gy,
                gz,
                threads,
                1,
                1,
                shared_mem_bytes,
                stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        Self::record_cu_launch_rc(last_launch_err, rc, gx, gy, gz, threads, shared_mem_bytes);
    }

    #[inline]
    pub(super) fn choose_split_k(
        &self,
        base_wgs: u32,
        m: usize,
        n_total_elems: usize,
        k_dim: u32,
        fuses_next_norm: bool,
        min_k_required: u32,
    ) -> u32 {
        #[cfg(test)]
        if tests::DISABLE_STREAMK.load(std::sync::atomic::Ordering::Relaxed) {
            return 1;
        }
        choose_split_k_for_arch(
            &self.ctx.arch_profile,
            self.splitk_partial_buf.bytes,
            base_wgs,
            m,
            n_total_elems,
            k_dim,
            fuses_next_norm,
            min_k_required,
        )
    }

    #[inline]
    pub(super) fn choose_stream_k_swiglu(
        &self,
        total_tiles: u32,
        k_dim: u32,
        bm: u32,
        occ_per_sm: u32,
    ) -> Option<(u32, u32)> {
        let n_super = k_dim.div_ceil(128);
        if total_tiles == 0 || k_dim < 512 || n_super < 2 {
            return None;
        }
        let sm_count = (self.ctx.sm_count.max(1)) as u32;
        let wave = sm_count.saturating_mul(occ_per_sm.max(1));
        if wave < 2 || total_tiles % wave == 0 {
            return None;
        }
        #[cfg(test)]
        if tests::DISABLE_STREAMK.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        // Skip 2-kernel Stream-K + reduce when data-parallel wave efficiency is already >= 92%
        // (e.g., Qwen3-4B 512t: 608/612 = 99.35%, Harrier 512t: 192/204 = 94.12%)
        // or the grid already spans >= 6 full waves.
        let padded_tiles = total_tiles.div_ceil(wave).saturating_mul(wave);
        if total_tiles.saturating_mul(100) >= padded_tiles.saturating_mul(92)
            || total_tiles >= wave.saturating_mul(6)
        {
            return None;
        }
        // Small-grid guard (e.g., Harrier-0.6B 32t: 24 tiles * 8 super-tiles < 4*wave):
        // skip 2-kernel Stream-K + reduce overhead when work does not fill a multi-super-tile wave.
        if total_tiles < wave && total_tiles.saturating_mul(n_super) < wave.saturating_mul(4) {
            return None;
        }
        let (dp_tiles, mut sk_ctas) = if total_tiles < wave.saturating_mul(2) {
            (0u32, wave)
        } else {
            let full_waves = total_tiles / wave;
            (full_waves * wave, wave)
        };
        let sk_tiles = total_tiles.saturating_sub(dp_tiles);
        let sk_work = sk_tiles.saturating_mul(n_super);
        if sk_work < 2 {
            return None;
        }
        let slot_bytes = u64::from(bm) * 128u64 * 2u64 * 4u64;
        if u64::from(sk_ctas) * 2u64 * slot_bytes > self.splitk_partial_buf.bytes {
            if sm_count >= 2 && u64::from(sm_count) * 2u64 * slot_bytes <= self.splitk_partial_buf.bytes {
                sk_ctas = sm_count;
            } else {
                return None;
            }
        }
        sk_ctas = sk_ctas.min(sk_work);
        if sk_ctas < 2 {
            return None;
        }
        Some((dp_tiles, sk_ctas))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_rmsnorm(
        &self,
        stream: CUstream,
        x_ptr: u64,
        res_ptr: u64,
        gamma_ptr: u64,
        out_f32_ptr: u64,
        out_i8_ptr: u64,
        m: u32,
        k: u32,
        flags: u32,
        clock_ctx: Option<(&CudaClockFunctions, u64)>,
        dispatch_tel: &mut Option<&mut GpuDispatchTelemetry>,
    ) {
        self.dispatch_rmsnorm_mapped(
            stream,
            x_ptr,
            res_ptr,
            gamma_ptr,
            out_f32_ptr,
            out_i8_ptr,
            m,
            k,
            flags,
            0,
            clock_ctx,
            dispatch_tel,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_rmsnorm_mapped(
        &self,
        stream: CUstream,
        x_ptr: u64,
        res_ptr: u64,
        gamma_ptr: u64,
        out_f32_ptr: u64,
        out_i8_ptr: u64,
        m: u32,
        k: u32,
        flags: u32,
        idx_map_ptr: u64,
        clock_ctx: Option<(&CudaClockFunctions, u64)>,
        dispatch_tel: &mut Option<&mut GpuDispatchTelemetry>,
    ) {
        let api = &self.ctx.api;
        let mut p = (
            x_ptr,
            res_ptr,
            gamma_ptr,
            out_f32_ptr,
            out_i8_ptr,
            m,
            k,
            self.eps,
            flags,
            idx_map_ptr,
            clock_ctx.map_or(0u64, |(_, ptr)| ptr),
        );
        let dyn_smem = if (flags & 65536) != 0 {
            k.saturating_mul(4)
        } else {
            0
        };
        if let Some((cf, _)) = clock_ctx {
            let mut prm: [*mut c_void; 11] = [
                &mut p.0 as *mut _ as *mut c_void,
                &mut p.1 as *mut _ as *mut c_void,
                &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void,
                &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void,
                &mut p.7 as *mut _ as *mut c_void,
                &mut p.8 as *mut _ as *mut c_void,
                &mut p.9 as *mut _ as *mut c_void,
                &mut p.10 as *mut _ as *mut c_void,
            ];
            self.launch_kernel_3d_smem(
                api,
                cf.fns.rmsnorm_quant_i8,
                m,
                1,
                1,
                256,
                dyn_smem,
                stream,
                &mut prm,
            );
        } else {
            let mut prm: [*mut c_void; 10] = [
                &mut p.0 as *mut _ as *mut c_void,
                &mut p.1 as *mut _ as *mut c_void,
                &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void,
                &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void,
                &mut p.7 as *mut _ as *mut c_void,
                &mut p.8 as *mut _ as *mut c_void,
                &mut p.9 as *mut _ as *mut c_void,
            ];
            self.launch_kernel_3d_smem(
                api,
                self.ctx.fns.rmsnorm_quant_i8,
                m,
                1,
                1,
                256,
                dyn_smem,
                stream,
                &mut prm,
            );
        }
        if let Some(dt) = dispatch_tel.as_deref_mut() {
            let wgs = u64::from(m);
            dt.record_dispatch("rmsnorm_quant_i8", DispatchCategory::Utility, wgs, wgs);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_layernorm(
        &self,
        stream: CUstream,
        x_ptr: u64,
        res_ptr: u64,
        gamma_ptr: u64,
        beta_ptr: u64,
        out_f32_ptr: u64,
        out_i8_ptr: u64,
        m: u32,
        k: u32,
        flags: u32,
        clock_ctx: Option<(&CudaClockFunctions, u64)>,
        dispatch_tel: &mut Option<&mut GpuDispatchTelemetry>,
    ) {
        let api = &self.ctx.api;
        let mut p = (
            x_ptr,
            res_ptr,
            gamma_ptr,
            beta_ptr,
            out_f32_ptr,
            out_i8_ptr,
            m,
            k,
            self.eps,
            flags,
            clock_ctx.map_or(0u64, |(_, ptr)| ptr),
        );
        if let Some((cf, _)) = clock_ctx {
            let mut prm: [*mut c_void; 11] = [
                &mut p.0 as *mut _ as *mut c_void,
                &mut p.1 as *mut _ as *mut c_void,
                &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void,
                &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void,
                &mut p.7 as *mut _ as *mut c_void,
                &mut p.8 as *mut _ as *mut c_void,
                &mut p.9 as *mut _ as *mut c_void,
                &mut p.10 as *mut _ as *mut c_void,
            ];
            self.launch_kernel(
                api,
                cf.fns.layernorm_quant_i8,
                m,
                1,
                256,
                stream,
                &mut prm,
            );
        } else {
            let Some(ln_fn) = self.aux_fn_or_err(|a| a.layernorm_quant_i8) else {
                return;
            };
            let mut prm: [*mut c_void; 10] = [
                &mut p.0 as *mut _ as *mut c_void,
                &mut p.1 as *mut _ as *mut c_void,
                &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void,
                &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void,
                &mut p.7 as *mut _ as *mut c_void,
                &mut p.8 as *mut _ as *mut c_void,
                &mut p.9 as *mut _ as *mut c_void,
            ];
            self.launch_kernel(
                api,
                ln_fn,
                m,
                1,
                256,
                stream,
                &mut prm,
            );
        }
        if let Some(dt) = dispatch_tel.as_deref_mut() {
            dt.record_dispatch("layernorm_quant_i8", DispatchCategory::Utility, m as u64, m as u64);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_gelu_quant_i8(
        &self,
        stream: CUstream,
        in_f32_ptr: u64,
        out_i8_ptr: u64,
        m: u32,
        k: u32,
        flags: u32,
        clock_ctx: Option<(&CudaClockFunctions, u64)>,
        dispatch_tel: &mut Option<&mut GpuDispatchTelemetry>,
    ) {
        let api = &self.ctx.api;
        let mut p = (
            in_f32_ptr,
            out_i8_ptr,
            m,
            k,
            flags,
            clock_ctx.map_or(0u64, |(_, ptr)| ptr),
        );
        let g = if k % 128 == 0 && ((flags & 2048) == 0 || (flags & 4096) != 0) {
            k / 128
        } else {
            k.div_ceil(32)
        };
        let grid_x = g.div_ceil(8).max(1);
        let toks_per_cta = if m <= 32 { 1u32 } else { 2u32 };
        let grid_y = m.div_ceil(toks_per_cta).max(1);
        if let Some((cf, _)) = clock_ctx {
            let mut prm: [*mut c_void; 6] = [
                &mut p.0 as *mut _ as *mut c_void,
                &mut p.1 as *mut _ as *mut c_void,
                &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void,
                &mut p.5 as *mut _ as *mut c_void,
            ];
            self.launch_kernel_3d_smem(api, cf.fns.gelu_quant_i8, grid_x, grid_y, 1, 256, 0, stream, &mut prm);
        } else {
            let mut prm: [*mut c_void; 5] = [
                &mut p.0 as *mut _ as *mut c_void,
                &mut p.1 as *mut _ as *mut c_void,
                &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void,
            ];
            self.launch_kernel_3d_smem(
                api,
                self.ctx.fns.gelu_quant_i8,
                grid_x,
                grid_y,
                1,
                256,
                0,
                stream,
                &mut prm,
            );
        }
        if let Some(dt) = dispatch_tel.as_deref_mut() {
            let wgs = u64::from(grid_x) * u64::from(grid_y);
            dt.record_dispatch("gelu_quant_i8", DispatchCategory::Utility, wgs, wgs);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_wdown_rot128_p2_quant_i8(
        &self,
        stream: CUstream,
        in_ptr: u64,
        out_i8_ptr: u64,
        m: u32,
        k: u32,
        flags: u32,
        clock_ctx: Option<(&CudaClockFunctions, u64)>,
        dispatch_tel: &mut Option<&mut GpuDispatchTelemetry>,
    ) {
        let api = &self.ctx.api;
        let dyn_smem = (k / 128).saturating_mul(260);
        let mut p = (
            in_ptr,
            out_i8_ptr,
            m,
            k,
            flags,
            clock_ctx.map_or(0u64, |(_, ptr)| ptr),
        );
        if let Some((cf, _)) = clock_ctx {
            let mut prm: [*mut c_void; 6] = [
                &mut p.0 as *mut _ as *mut c_void,
                &mut p.1 as *mut _ as *mut c_void,
                &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void,
                &mut p.5 as *mut _ as *mut c_void,
            ];
            self.launch_kernel_3d_smem(
                api,
                cf.fns.wdown_rot128_p2_quant_i8,
                m,
                1,
                1,
                256,
                dyn_smem,
                stream,
                &mut prm,
            );
        } else {
            let Some(p2_fn) = self.aux_fn_or_err(|a| a.wdown_rot128_p2_quant_i8) else {
                return;
            };
            let mut prm: [*mut c_void; 5] = [
                &mut p.0 as *mut _ as *mut c_void,
                &mut p.1 as *mut _ as *mut c_void,
                &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void,
            ];
            self.launch_kernel_3d_smem(
                api,
                p2_fn,
                m,
                1,
                1,
                256,
                dyn_smem,
                stream,
                &mut prm,
            );
        }
        if let Some(dt) = dispatch_tel.as_deref_mut() {
            dt.record_dispatch(
                "wdown_rot128_p2_quant_i8",
                DispatchCategory::Utility,
                u64::from(m),
                u64::from(m),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_add_pos_token_type_embd_raw(
        last_launch_err: &std::cell::Cell<Option<CudaLaunchError>>,
        api: &CudaApi,
        fn_handle: CUfunction,
        meta: &MetaVramLayout,
        d_model: usize,
        stream: CUstream,
        x_ptr: u64,
        tt_ids_ptr: u64,
        m: u32,
        pos_off: u32,
    ) {
        let mut p = (
            x_ptr,
            meta.position_embd_bda,
            meta.token_types_bda,
            tt_ids_ptr,
            m,
            d_model as u32,
            pos_off,
            meta.position_embd_rows as u32,
            meta.token_types_rows as u32,
        );
        let mut prm: [*mut c_void; 9] = [
            &mut p.0 as *mut _ as *mut c_void,
            &mut p.1 as *mut _ as *mut c_void,
            &mut p.2 as *mut _ as *mut c_void,
            &mut p.3 as *mut _ as *mut c_void,
            &mut p.4 as *mut _ as *mut c_void,
            &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void,
            &mut p.7 as *mut _ as *mut c_void,
            &mut p.8 as *mut _ as *mut c_void,
        ];
        let gx = (d_model as u32).div_ceil(256);
        Self::launch_kernel_with_err(last_launch_err, api, fn_handle, gx, m, 256, stream, &mut prm);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_matmul_i8(
        &self,
        stream: CUstream,
        layer_vram_ptr: u64,
        mat: &LayerMatrixSpec,
        m: usize,
        x_i8_ptr: u64,
        i8_act_flags: u32,
        bias_ptr: u64,
        out_ptr: u64,
        add_residual: bool,
        clock_ctx: Option<(&CudaClockFunctions, u64)>,
        dispatch_tel: &mut Option<&mut GpuDispatchTelemetry>,
    ) {
        let _ = self.dispatch_matmul_i8_with_norm(
            stream,
            layer_vram_ptr,
            mat,
            m,
            x_i8_ptr,
            i8_act_flags,
            bias_ptr,
            out_ptr,
            add_residual,
            None,
            clock_ctx,
            dispatch_tel,
        );
    }

    /// Dispatches quantized `i8` GEMV/GEMM with deterministic Split-K (`gz > 1`) when
    /// base workgroups under-fill SMs. When `next_norm` is `Some((gamma, out_f32, out_q8, flags))`
    /// and Split-K triggers cleanly, fuses reduction + bias + residual add + RMSNorm + `i8`
    /// quantization into one single-pass kernel and returns `true`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_matmul_i8_with_norm(
        &self,
        stream: CUstream,
        layer_vram_ptr: u64,
        mat: &LayerMatrixSpec,
        m: usize,
        x_i8_ptr: u64,
        i8_act_flags: u32,
        bias_ptr: u64,
        out_ptr: u64,
        add_residual: bool,
        next_norm: Option<(u64, u64, u64, u32)>,
        clock_ctx: Option<(&CudaClockFunctions, u64)>,
        dispatch_tel: &mut Option<&mut GpuDispatchTelemetry>,
    ) -> bool {
        self.dispatch_matmul_i8_with_norm_ex(
            stream,
            layer_vram_ptr,
            mat,
            m,
            x_i8_ptr,
            0,
            i8_act_flags,
            bias_ptr,
            out_ptr,
            add_residual,
            next_norm,
            None,
            None,
            clock_ctx,
            dispatch_tel,
        )
        .0
    }

    /// Extended `dispatch_matmul_i8_with_norm` supporting:
    /// - `x_sc_ptr`: non-zero custom scale pointer for slicing a quantized row from an existing `norm_f16_bda` buffer (`gemv_i8_dp4a_v4`).
    /// - `defer_splitk_buf: Some(partial_buf)` -> when `m <= 4 && use_v4 && split_k > 1`, leaves partials
    ///   unreduced in `partial_buf` and returns `(_, split_k, partial_buf)` for downstream fused reduction.
    /// - `final_pool: Some((out_norm_bda, pooled_bda, d_mrl, has_output_norm, do_l2_norm))` -> when `m == 1`,
    ///   fuses Split-K reduction + residual add + output RMSNorm + MRL + L2 norm into `splitk_reduce_pool_norm_l2`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_matmul_i8_with_norm_ex(
        &self,
        stream: CUstream,
        layer_vram_ptr: u64,
        mat: &LayerMatrixSpec,
        m: usize,
        x_i8_ptr: u64,
        x_sc_ptr: u64,
        i8_act_flags: u32,
        bias_ptr: u64,
        out_ptr: u64,
        add_residual: bool,
        next_norm: Option<(u64, u64, u64, u32)>,
        defer_splitk_buf: Option<u64>,
        final_pool: Option<(u64, u64, usize, bool, bool)>,
        clock_ctx: Option<(&CudaClockFunctions, u64)>,
        dispatch_tel: &mut Option<&mut GpuDispatchTelemetry>,
    ) -> (bool, u32, u64) {
        if m == 0 || mat.kind == GpuWeightKind::None {
            return (false, 1, 0);
        }
        let api = &self.ctx.api;
        let w_ptr = layer_vram_ptr + mat.rel_offset_in_layer;
        let n_dim = mat.out_dim;
        let k_dim = mat.in_dim;
        let mut flags = i8_act_flags;
        if mat.kind == GpuWeightKind::GpuTcI8Group128 {
            flags |= 16u32;
        }
        if add_residual {
            flags |= 2u32;
        }

        if m <= 4 {
            let use_v4 = k_dim % 128 == 0 && n_dim % 16 == 0;
            let can_fuse_pool_dp4a = use_v4
                && m == 1
                && add_residual
                && bias_ptr == 0
                && final_pool.is_some()
                && n_dim <= 4096
                && n_dim % 4 == 0;
            let can_fuse_norm_dp4a = use_v4
                && !can_fuse_pool_dp4a
                && next_norm.is_some_and(|(gam, of32, _, nf)| {
                    (gam != 0 || (nf & 8192) != 0)
                        && of32 != 0
                        && n_dim <= 4096
                        && n_dim % 32 == 0
                        && (nf & 256) != 0
                });
            if use_v4 {
                let gx = n_dim / 16;
                let sm_count = (self.ctx.sm_count.max(1)) as u32;
                let n_kg = k_dim / 128;
                let slice_bytes = (m as u64) * u64::from(n_dim) * 4u64;
                let (part_ptr, avail_bytes) = match defer_splitk_buf {
                    Some(p_buf) => {
                        let start = self.splitk_partial_buf.ptr;
                        let end = start + self.splitk_partial_buf.bytes;
                        if p_buf >= start && p_buf < end {
                            (p_buf, end - p_buf)
                        } else {
                            (self.splitk_partial_buf.ptr, 0)
                        }
                    }
                    None => (self.splitk_partial_buf.ptr, self.splitk_partial_buf.bytes),
                };
                let max_budget = if slice_bytes > 0 {
                    (avail_bytes / slice_bytes) as u32
                } else {
                    1
                };
                let target = if can_fuse_norm_dp4a || can_fuse_pool_dp4a || k_dim >= 4096 {
                    sm_count.saturating_mul(14)
                } else {
                    sm_count.saturating_mul(8)
                };
                let split_k = if gx < target && n_kg >= 4 && max_budget >= 2 {
                    target.div_ceil(gx.max(1)).min(n_kg / 2).min(max_budget).min(8).max(1)
                } else if (can_fuse_norm_dp4a || can_fuse_pool_dp4a) && n_kg >= 2 && max_budget >= 2 {
                    2.min(max_budget)
                } else {
                    1
                };
                let defer_active = defer_splitk_buf.is_some() && split_k > 1;
                let gemv_out = if split_k > 1 { part_ptr } else { out_ptr };
                let gemv_bias = if split_k > 1 { 0u64 } else { bias_ptr };
                let gemv_flags = if split_k > 1 { flags & !2u32 } else { flags };
                let active_v4_fn = clock_ctx.map_or(self.ctx.fns.gemv_i8_dp4a_v4, |(cf, _)| {
                    cf.fns.gemv_i8_dp4a_v4
                });
                let mut p = (
                    w_ptr,
                    x_i8_ptr,
                    gemv_bias,
                    gemv_out,
                    m as u32,
                    n_dim,
                    k_dim,
                    gemv_flags,
                    x_sc_ptr,
                    clock_ctx.map_or(0u64, |(_, ptr)| ptr),
                );
                if clock_ctx.is_some() {
                    let mut prm: [*mut c_void; 10] = [
                        &mut p.0 as *mut _ as *mut c_void,
                        &mut p.1 as *mut _ as *mut c_void,
                        &mut p.2 as *mut _ as *mut c_void,
                        &mut p.3 as *mut _ as *mut c_void,
                        &mut p.4 as *mut _ as *mut c_void,
                        &mut p.5 as *mut _ as *mut c_void,
                        &mut p.6 as *mut _ as *mut c_void,
                        &mut p.7 as *mut _ as *mut c_void,
                        &mut p.8 as *mut _ as *mut c_void,
                        &mut p.9 as *mut _ as *mut c_void,
                    ];
                    self.launch_kernel_3d(
                        api,
                        active_v4_fn,
                        gx,
                        1,
                        split_k,
                        64,
                        stream,
                        &mut prm,
                    );
                } else {
                    let mut prm: [*mut c_void; 9] = [
                        &mut p.0 as *mut _ as *mut c_void,
                        &mut p.1 as *mut _ as *mut c_void,
                        &mut p.2 as *mut _ as *mut c_void,
                        &mut p.3 as *mut _ as *mut c_void,
                        &mut p.4 as *mut _ as *mut c_void,
                        &mut p.5 as *mut _ as *mut c_void,
                        &mut p.6 as *mut _ as *mut c_void,
                        &mut p.7 as *mut _ as *mut c_void,
                        &mut p.8 as *mut _ as *mut c_void,
                    ];
                    self.launch_kernel_3d(
                        api,
                        active_v4_fn,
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
                    dt.record_dispatch("gemv_i8_dp4a_v4", DispatchCategory::Dp4a, wgs, wgs);
                }
                if defer_active {
                    return (false, split_k, part_ptr);
                }
                if split_k > 1 {
                    if can_fuse_pool_dp4a {
                        let (out_norm_bda, pooled_bda, d_mrl, has_out_norm, do_l2) =
                            final_pool.unwrap();
                        let p_flags = (if has_out_norm { 1u32 } else { 0u32 })
                            | (if do_l2 { 2u32 } else { 0u32 });
                        let pool_red_fn =
                            clock_ctx.map_or(self.ctx.fns.splitk_reduce_pool_norm_l2, |(cf, _)| {
                                cf.fns.splitk_reduce_pool_norm_l2
                            });
                        let mut fp = (
                            part_ptr,
                            out_ptr,
                            out_norm_bda,
                            pooled_bda,
                            n_dim,
                            d_mrl as u32,
                            split_k,
                            self.eps,
                            p_flags,
                            clock_ctx.map_or(0u64, |(_, ptr)| ptr),
                        );
                        if clock_ctx.is_some() {
                            let mut fprm: [*mut c_void; 10] = [
                                &mut fp.0 as *mut _ as *mut c_void,
                                &mut fp.1 as *mut _ as *mut c_void,
                                &mut fp.2 as *mut _ as *mut c_void,
                                &mut fp.3 as *mut _ as *mut c_void,
                                &mut fp.4 as *mut _ as *mut c_void,
                                &mut fp.5 as *mut _ as *mut c_void,
                                &mut fp.6 as *mut _ as *mut c_void,
                                &mut fp.7 as *mut _ as *mut c_void,
                                &mut fp.8 as *mut _ as *mut c_void,
                                &mut fp.9 as *mut _ as *mut c_void,
                            ];
                            self.launch_kernel(api, pool_red_fn, 1, 1, 256, stream, &mut fprm);
                        } else {
                            let mut fprm: [*mut c_void; 9] = [
                                &mut fp.0 as *mut _ as *mut c_void,
                                &mut fp.1 as *mut _ as *mut c_void,
                                &mut fp.2 as *mut _ as *mut c_void,
                                &mut fp.3 as *mut _ as *mut c_void,
                                &mut fp.4 as *mut _ as *mut c_void,
                                &mut fp.5 as *mut _ as *mut c_void,
                                &mut fp.6 as *mut _ as *mut c_void,
                                &mut fp.7 as *mut _ as *mut c_void,
                                &mut fp.8 as *mut _ as *mut c_void,
                            ];
                            self.launch_kernel(api, pool_red_fn, 1, 1, 256, stream, &mut fprm);
                        }
                        if let Some(dt) = dispatch_tel.as_deref_mut() {
                            dt.record_dispatch(
                                "splitk_reduce_pool_norm_l2",
                                DispatchCategory::Utility,
                                1,
                                1,
                            );
                        }
                        return (true, 1, 0);
                    }
                    let (gamma_ptr, out_f32_ptr, out_q8_ptr, red_flags) = if can_fuse_norm_dp4a {
                        let (gam, of32, oq8, nf) = next_norm.unwrap();
                        (gam, of32, oq8, nf | if add_residual { 1u32 } else { 0u32 })
                    } else {
                        (0u64, 0u64, 0u64, if add_residual { 1u32 } else { 0u32 })
                    };
                    let m_u32 = m as u32;
                    let sk_red_fn =
                        clock_ctx.map_or(self.ctx.fns.splitk_reduce_rmsnorm_i8, |(cf, _)| {
                            cf.fns.splitk_reduce_rmsnorm_i8
                        });
                    let mut rp = (
                        part_ptr,
                        bias_ptr,
                        out_ptr,
                        gamma_ptr,
                        out_f32_ptr,
                        out_q8_ptr,
                        m_u32,
                        n_dim,
                        split_k,
                        self.eps,
                        red_flags,
                        clock_ctx.map_or(0u64, |(_, ptr)| ptr),
                    );
                    let red_dyn_smem = if (red_flags & 65536) != 0 {
                        n_dim.saturating_mul(4)
                    } else {
                        0
                    };
                    if clock_ctx.is_some() {
                        let mut rprm: [*mut c_void; 12] = [
                            &mut rp.0 as *mut _ as *mut c_void,
                            &mut rp.1 as *mut _ as *mut c_void,
                            &mut rp.2 as *mut _ as *mut c_void,
                            &mut rp.3 as *mut _ as *mut c_void,
                            &mut rp.4 as *mut _ as *mut c_void,
                            &mut rp.5 as *mut _ as *mut c_void,
                            &mut rp.6 as *mut _ as *mut c_void,
                            &mut rp.7 as *mut _ as *mut c_void,
                            &mut rp.8 as *mut _ as *mut c_void,
                            &mut rp.9 as *mut _ as *mut c_void,
                            &mut rp.10 as *mut _ as *mut c_void,
                            &mut rp.11 as *mut _ as *mut c_void,
                        ];
                        self.launch_kernel_3d_smem(
                            api,
                            sk_red_fn,
                            m_u32,
                            1,
                            1,
                            256,
                            red_dyn_smem,
                            stream,
                            &mut rprm,
                        );
                    } else {
                        let mut rprm: [*mut c_void; 11] = [
                            &mut rp.0 as *mut _ as *mut c_void,
                            &mut rp.1 as *mut _ as *mut c_void,
                            &mut rp.2 as *mut _ as *mut c_void,
                            &mut rp.3 as *mut _ as *mut c_void,
                            &mut rp.4 as *mut _ as *mut c_void,
                            &mut rp.5 as *mut _ as *mut c_void,
                            &mut rp.6 as *mut _ as *mut c_void,
                            &mut rp.7 as *mut _ as *mut c_void,
                            &mut rp.8 as *mut _ as *mut c_void,
                            &mut rp.9 as *mut _ as *mut c_void,
                            &mut rp.10 as *mut _ as *mut c_void,
                        ];
                        self.launch_kernel_3d_smem(
                            api,
                            sk_red_fn,
                            m_u32,
                            1,
                            1,
                            256,
                            red_dyn_smem,
                            stream,
                            &mut rprm,
                        );
                    }
                    if let Some(dt) = dispatch_tel.as_deref_mut() {
                        dt.record_dispatch(
                            "splitk_reduce_rmsnorm_i8",
                            DispatchCategory::Utility,
                            u64::from(m_u32),
                            u64::from(m_u32),
                        );
                    }
                    return (can_fuse_norm_dp4a, 1, 0);
                }
                return (false, 1, 0);
            }
            let mut p = (w_ptr, x_i8_ptr, bias_ptr, out_ptr, m as u32, n_dim, k_dim, flags);
            let mut prm: [*mut c_void; 8] = [
                &mut p.0 as *mut _ as *mut c_void,
                &mut p.1 as *mut _ as *mut c_void,
                &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void,
                &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void,
                &mut p.7 as *mut _ as *mut c_void,
            ];
            let Some(dp4a_fn) = self.aux_fn_or_err(|a| a.gemv_i8_dp4a) else {
                return (false, 1, 0);
            };
            let gx = n_dim.div_ceil(16);
            self.launch_kernel(
                api,
                dp4a_fn,
                gx,
                1,
                128,
                stream,
                &mut prm,
            );
            if let Some(dt) = dispatch_tel.as_deref_mut() {
                let wgs = u64::from(gx);
                dt.record_dispatch("gemv_i8_dp4a", DispatchCategory::Dp4a, wgs, wgs);
            }
            return (false, 1, 0);
        }

        let is_ampere_plus = self.ctx.arch_profile.is_ampere_plus();
        let small_32t_n32 = is_ampere_plus && n_dim.div_ceil(64) < (self.ctx.sm_count.max(1) as u32);
        let (func, pname, cfg) = if m <= 16 {
            (
                clock_ctx.map_or(self.ctx.fns.gemm_i8_tc_m16, |(cf, _)| cf.fns.gemm_i8_tc_m16),
                GEMM_I8_TC_M16_CFG.name,
                GEMM_I8_TC_M16_CFG,
            )
        } else if m <= 32 {
            if !small_32t_n32 && n_dim >= 2048 && n_dim % 64 == 0 {
                (
                    clock_ctx.map_or(self.ctx.fns.gemm_i8_tc_m32n64, |(cf, _)| {
                        cf.fns.gemm_i8_tc_m32n64
                    }),
                    GEMM_I8_TC_M32N64_CFG.name,
                    GEMM_I8_TC_M32N64_CFG,
                )
            } else {
                (
                    clock_ctx.map_or(self.ctx.fns.gemm_i8_tc_m32, |(cf, _)| cf.fns.gemm_i8_tc_m32),
                    GEMM_I8_TC_M32_CFG.name,
                    GEMM_I8_TC_M32_CFG,
                )
            }
        } else if n_dim <= 64 {
            (
                clock_ctx.map_or(self.ctx.fns.gemm_i8_tc_m32, |(cf, _)| cf.fns.gemm_i8_tc_m32),
                GEMM_I8_TC_M32_CFG.name,
                GEMM_I8_TC_M32_CFG,
            )
        } else if m >= 64 && mat.kind == GpuWeightKind::GpuTcI8Row && (flags & 32) != 0 {
            let use_n64 = prefer_m128n64_tile(&self.ctx.arch_profile, m, n_dim, true);
            let f = match clock_ctx {
                Some((cf, _)) => {
                    if use_n64 {
                        cf.fns.gemm_i8_tc_row_m128n64
                    } else {
                        cf.fns.gemm_i8_tc_row_m128
                    }
                }
                None => {
                    match self.aux_fn_or_err(|a| {
                        if use_n64 {
                            a.gemm_i8_tc_row_m128n64
                        } else {
                            a.gemm_i8_tc_row_m128
                        }
                    }) {
                        Some(f) => f,
                        None => return (false, 1, 0),
                    }
                }
            };
            let cfg = if use_n64 {
                GEMM_I8_TC_ROW_M128N64_CFG
            } else {
                GEMM_I8_TC_ROW_M128_CFG
            };
            (f, cfg.name, cfg)
        } else if m >= 128 && prefer_m128n64_tile(&self.ctx.arch_profile, m, n_dim, false) {
            let f = match clock_ctx {
                Some((cf, _)) => cf.fns.gemm_i8_tc_g128_m128n64,
                None => match self.aux_fn_or_err(|a| a.gemm_i8_tc_g128_m128n64) {
                    Some(f) => f,
                    None => return (false, 1, 0),
                },
            };
            (f, GEMM_I8_TC_G128_M128N64_CFG.name, GEMM_I8_TC_G128_M128N64_CFG)
        } else if m >= 128 && is_ampere_plus {
            let f = match clock_ctx {
                Some((cf, _)) => cf.fns.gemm_i8_tc_g128_m128,
                None => match self.aux_fn_or_err(|a| a.gemm_i8_tc_g128_m128) {
                    Some(f) => f,
                    None => return (false, 1, 0),
                },
            };
            (f, GEMM_I8_TC_G128_M128_CFG.name, GEMM_I8_TC_G128_M128_CFG)
        } else {
            (
                clock_ctx.map_or(self.ctx.fns.gemm_i8_tc_m64, |(cf, _)| cf.fns.gemm_i8_tc_m64),
                GEMM_I8_TC_M64_CFG.name,
                GEMM_I8_TC_M64_CFG,
            )
        };
        let gx = n_dim.div_ceil(cfg.bn);
        let gy = (m as u32).div_ceil(cfg.bm);
        let base_wgs = gx * gy;
        let can_fuse_norm = next_norm.is_some_and(|(gam, _, _, nf)| {
            (gam != 0 || (nf & 8192) != 0)
                && n_dim <= 4096
                && n_dim % 32 == 0
                && (nf & 256) != 0
        });
        let split_k = self.choose_split_k(base_wgs, m, n_dim as usize, k_dim, can_fuse_norm, 512);
        let dyn_smem = gemm_tc_dyn_smem_bytes_for_profile(&cfg, &self.ctx.arch_profile, false);

        if split_k > 1 {
            let mut p = (
                w_ptr,
                x_i8_ptr,
                0u64,
                self.splitk_partial_buf.ptr,
                m as u32,
                n_dim,
                k_dim,
                flags & !2u32,
                clock_ctx.map_or(0u64, |(_, ptr)| ptr),
            );
            if clock_ctx.is_some() {
                let mut prm: [*mut c_void; 9] = [
                    &mut p.0 as *mut _ as *mut c_void,
                    &mut p.1 as *mut _ as *mut c_void,
                    &mut p.2 as *mut _ as *mut c_void,
                    &mut p.3 as *mut _ as *mut c_void,
                    &mut p.4 as *mut _ as *mut c_void,
                    &mut p.5 as *mut _ as *mut c_void,
                    &mut p.6 as *mut _ as *mut c_void,
                    &mut p.7 as *mut _ as *mut c_void,
                    &mut p.8 as *mut _ as *mut c_void,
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
                let mut prm: [*mut c_void; 8] = [
                    &mut p.0 as *mut _ as *mut c_void,
                    &mut p.1 as *mut _ as *mut c_void,
                    &mut p.2 as *mut _ as *mut c_void,
                    &mut p.3 as *mut _ as *mut c_void,
                    &mut p.4 as *mut _ as *mut c_void,
                    &mut p.5 as *mut _ as *mut c_void,
                    &mut p.6 as *mut _ as *mut c_void,
                    &mut p.7 as *mut _ as *mut c_void,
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

            let (gamma_ptr, out_f32_ptr, out_q8_ptr, red_flags) = if can_fuse_norm {
                let (gam, of32, oq8, nf) = next_norm.unwrap();
                (gam, of32, oq8, nf | if add_residual { 1u32 } else { 0u32 })
            } else {
                (0u64, 0u64, 0u64, if add_residual { 1u32 } else { 0u32 })
            };
            let sk_red_fn =
                clock_ctx.map_or(self.ctx.fns.splitk_reduce_rmsnorm_i8, |(cf, _)| {
                    cf.fns.splitk_reduce_rmsnorm_i8
                });
            let mut rp = (
                self.splitk_partial_buf.ptr,
                bias_ptr,
                out_ptr,
                gamma_ptr,
                out_f32_ptr,
                out_q8_ptr,
                m as u32,
                n_dim,
                split_k,
                self.eps,
                red_flags,
                clock_ctx.map_or(0u64, |(_, ptr)| ptr),
            );
            let m_u32 = m as u32;
            let red_dyn_smem = if (red_flags & 65536) != 0 {
                n_dim.saturating_mul(4)
            } else {
                0
            };
            if clock_ctx.is_some() {
                let mut rprm: [*mut c_void; 12] = [
                    &mut rp.0 as *mut _ as *mut c_void,
                    &mut rp.1 as *mut _ as *mut c_void,
                    &mut rp.2 as *mut _ as *mut c_void,
                    &mut rp.3 as *mut _ as *mut c_void,
                    &mut rp.4 as *mut _ as *mut c_void,
                    &mut rp.5 as *mut _ as *mut c_void,
                    &mut rp.6 as *mut _ as *mut c_void,
                    &mut rp.7 as *mut _ as *mut c_void,
                    &mut rp.8 as *mut _ as *mut c_void,
                    &mut rp.9 as *mut _ as *mut c_void,
                    &mut rp.10 as *mut _ as *mut c_void,
                    &mut rp.11 as *mut _ as *mut c_void,
                ];
                self.launch_kernel_3d_smem(
                    api,
                    sk_red_fn,
                    m_u32,
                    1,
                    1,
                    256,
                    red_dyn_smem,
                    stream,
                    &mut rprm,
                );
            } else {
                let mut rprm: [*mut c_void; 11] = [
                    &mut rp.0 as *mut _ as *mut c_void,
                    &mut rp.1 as *mut _ as *mut c_void,
                    &mut rp.2 as *mut _ as *mut c_void,
                    &mut rp.3 as *mut _ as *mut c_void,
                    &mut rp.4 as *mut _ as *mut c_void,
                    &mut rp.5 as *mut _ as *mut c_void,
                    &mut rp.6 as *mut _ as *mut c_void,
                    &mut rp.7 as *mut _ as *mut c_void,
                    &mut rp.8 as *mut _ as *mut c_void,
                    &mut rp.9 as *mut _ as *mut c_void,
                    &mut rp.10 as *mut _ as *mut c_void,
                ];
                self.launch_kernel_3d_smem(
                    api,
                    sk_red_fn,
                    m_u32,
                    1,
                    1,
                    256,
                    red_dyn_smem,
                    stream,
                    &mut rprm,
                );
            }
            if let Some(dt) = dispatch_tel.as_deref_mut() {
                dt.record_dispatch(
                    "splitk_reduce_rmsnorm_i8",
                    DispatchCategory::Utility,
                    u64::from(m_u32),
                    u64::from(m_u32),
                );
            }
            return (can_fuse_norm, 1, 0);
        }

        let mut p = (
            w_ptr,
            x_i8_ptr,
            bias_ptr,
            out_ptr,
            m as u32,
            n_dim,
            k_dim,
            flags,
            clock_ctx.map_or(0u64, |(_, ptr)| ptr),
        );
        if clock_ctx.is_some() {
            let mut prm: [*mut c_void; 9] = [
                &mut p.0 as *mut _ as *mut c_void,
                &mut p.1 as *mut _ as *mut c_void,
                &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void,
                &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void,
                &mut p.7 as *mut _ as *mut c_void,
                &mut p.8 as *mut _ as *mut c_void,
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
            let mut prm: [*mut c_void; 8] = [
                &mut p.0 as *mut _ as *mut c_void,
                &mut p.1 as *mut _ as *mut c_void,
                &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void,
                &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void,
                &mut p.7 as *mut _ as *mut c_void,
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
        (false, 1, 0)
    }


    /// Extended QKV projection dispatcher supporting deferred `split_k > 1` reduction (`qkv_prep_hm_pack`).
    /// Returns `(split_k, q_in_ptr, k_in_ptr, v_in_ptr)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_qkv_i8_to_ex(
        &self,
        stream: CUstream,
        layer_vram_ptr: u64,
        plan: &LayerPlanGpu,
        nb: &LayerNormBdas,
        x_i8_ptr: u64,
        oq_ptr: u64,
        m: usize,
        nq: u32,
        nk: u32,
        nv: u32,
        qkv_flags: u32,
        defer_splitk_reduce: bool,
        clock_ctx: Option<(&CudaClockFunctions, u64)>,
        dispatch_tel: &mut Option<&mut GpuDispatchTelemetry>,
    ) -> (u32, u64, u64, u64) {
        let sc = &self.scratch;
        if m == 0 || (nq == 0 && nk == 0 && nv == 0) {
            return (1, oq_ptr, sc.k_tm_bda, sc.v_tm_bda);
        }
        let is_tc_i8_kind =
            |k: GpuWeightKind| matches!(k, GpuWeightKind::GpuTcI8Row | GpuWeightKind::GpuTcI8Group128);
        if (nq > 0 && !is_tc_i8_kind(plan.q.kind))
            || (nk > 0 && !is_tc_i8_kind(plan.k.kind))
            || (nv > 0 && !is_tc_i8_kind(plan.v.kind))
        {
            let gf = (qkv_flags & 7) << 5;
            if nq > 0 {
                self.dispatch_matmul_i8(
                    stream,
                    layer_vram_ptr,
                    &plan.q,
                    m,
                    x_i8_ptr,
                    gf,
                    nb.q_bias,
                    oq_ptr,
                    false,
                    clock_ctx,
                    dispatch_tel,
                );
            }
            if nk > 0 {
                self.dispatch_matmul_i8(
                    stream,
                    layer_vram_ptr,
                    &plan.k,
                    m,
                    x_i8_ptr,
                    gf,
                    nb.k_bias,
                    self.scratch.k_tm_bda,
                    false,
                    clock_ctx,
                    dispatch_tel,
                );
            }
            if nv > 0 {
                self.dispatch_matmul_i8(
                    stream,
                    layer_vram_ptr,
                    &plan.v,
                    m,
                    x_i8_ptr,
                    gf,
                    nb.v_bias,
                    self.scratch.v_tm_bda,
                    false,
                    clock_ctx,
                    dispatch_tel,
                );
            }
            return (1, oq_ptr, sc.k_tm_bda, sc.v_tm_bda);
        }
        let mut qkv_flags = qkv_flags & 7;
        if nq > 0 && plan.q.kind == GpuWeightKind::GpuTcI8Group128 {
            qkv_flags |= 8;
        }
        if nk > 0 && plan.k.kind == GpuWeightKind::GpuTcI8Group128 {
            qkv_flags |= 16;
        }
        if nv > 0 && plan.v.kind == GpuWeightKind::GpuTcI8Group128 {
            qkv_flags |= 32;
        }
        let api = &self.ctx.api;

        if m <= 4 {
            let use_v4 = self.d_model % 128 == 0 && nq % 16 == 0 && nk % 16 == 0 && nv % 16 == 0;
            let gx = nq.div_ceil(16) + nk.div_ceil(16) + nv.div_ceil(16);
            let mut p = (
                layer_vram_ptr + plan.q.rel_offset_in_layer,
                layer_vram_ptr + plan.k.rel_offset_in_layer,
                layer_vram_ptr + plan.v.rel_offset_in_layer,
                x_i8_ptr,
                nb.q_bias,
                nb.k_bias,
                nb.v_bias,
                oq_ptr,
                sc.k_tm_bda,
                sc.v_tm_bda,
                m as u32,
                nq,
                nk,
                nv,
                self.d_model as u32,
                qkv_flags,
                clock_ctx.map_or(0u64, |(_, ptr)| ptr),
            );
            if use_v4 {
                let v4_fn = clock_ctx.map_or(self.ctx.fns.gemv_qkv_i8_dp4a_v4, |(cf, _)| {
                    cf.fns.gemv_qkv_i8_dp4a_v4
                });
                if clock_ctx.is_some() {
                    let mut prm: [*mut c_void; 17] = [
                        &mut p.0 as *mut _ as *mut c_void,
                        &mut p.1 as *mut _ as *mut c_void,
                        &mut p.2 as *mut _ as *mut c_void,
                        &mut p.3 as *mut _ as *mut c_void,
                        &mut p.4 as *mut _ as *mut c_void,
                        &mut p.5 as *mut _ as *mut c_void,
                        &mut p.6 as *mut _ as *mut c_void,
                        &mut p.7 as *mut _ as *mut c_void,
                        &mut p.8 as *mut _ as *mut c_void,
                        &mut p.9 as *mut _ as *mut c_void,
                        &mut p.10 as *mut _ as *mut c_void,
                        &mut p.11 as *mut _ as *mut c_void,
                        &mut p.12 as *mut _ as *mut c_void,
                        &mut p.13 as *mut _ as *mut c_void,
                        &mut p.14 as *mut _ as *mut c_void,
                        &mut p.15 as *mut _ as *mut c_void,
                        &mut p.16 as *mut _ as *mut c_void,
                    ];
                    self.launch_kernel(api, v4_fn, gx, 1, 64, stream, &mut prm);
                } else {
                    let mut prm: [*mut c_void; 16] = [
                        &mut p.0 as *mut _ as *mut c_void,
                        &mut p.1 as *mut _ as *mut c_void,
                        &mut p.2 as *mut _ as *mut c_void,
                        &mut p.3 as *mut _ as *mut c_void,
                        &mut p.4 as *mut _ as *mut c_void,
                        &mut p.5 as *mut _ as *mut c_void,
                        &mut p.6 as *mut _ as *mut c_void,
                        &mut p.7 as *mut _ as *mut c_void,
                        &mut p.8 as *mut _ as *mut c_void,
                        &mut p.9 as *mut _ as *mut c_void,
                        &mut p.10 as *mut _ as *mut c_void,
                        &mut p.11 as *mut _ as *mut c_void,
                        &mut p.12 as *mut _ as *mut c_void,
                        &mut p.13 as *mut _ as *mut c_void,
                        &mut p.14 as *mut _ as *mut c_void,
                        &mut p.15 as *mut _ as *mut c_void,
                    ];
                    self.launch_kernel(api, v4_fn, gx, 1, 64, stream, &mut prm);
                }
                if let Some(dt) = dispatch_tel.as_deref_mut() {
                    let wgs = u64::from(gx);
                    dt.record_dispatch("gemv_qkv_i8_dp4a_v4", DispatchCategory::Dp4a, wgs, wgs);
                }
            } else {
                let mut prm: [*mut c_void; 16] = [
                    &mut p.0 as *mut _ as *mut c_void,
                    &mut p.1 as *mut _ as *mut c_void,
                    &mut p.2 as *mut _ as *mut c_void,
                    &mut p.3 as *mut _ as *mut c_void,
                    &mut p.4 as *mut _ as *mut c_void,
                    &mut p.5 as *mut _ as *mut c_void,
                    &mut p.6 as *mut _ as *mut c_void,
                    &mut p.7 as *mut _ as *mut c_void,
                    &mut p.8 as *mut _ as *mut c_void,
                    &mut p.9 as *mut _ as *mut c_void,
                    &mut p.10 as *mut _ as *mut c_void,
                    &mut p.11 as *mut _ as *mut c_void,
                    &mut p.12 as *mut _ as *mut c_void,
                    &mut p.13 as *mut _ as *mut c_void,
                    &mut p.14 as *mut _ as *mut c_void,
                    &mut p.15 as *mut _ as *mut c_void,
                ];
                if let Some(dp4a_fn) = self.aux_fn_or_err(|a| a.gemv_qkv_i8_dp4a) {
                    self.launch_kernel(
                        api,
                        dp4a_fn,
                        gx,
                        1,
                        128,
                        stream,
                        &mut prm,
                    );
                    if let Some(dt) = dispatch_tel.as_deref_mut() {
                        let wgs = u64::from(gx);
                        dt.record_dispatch("gemv_qkv_i8_dp4a", DispatchCategory::Dp4a, wgs, wgs);
                    }
                }
            }
            return (1, oq_ptr, sc.k_tm_bda, sc.v_tm_bda);
        }

        let all_qkv_row = (qkv_flags & 1) != 0
            && (nq == 0 || plan.q.kind == GpuWeightKind::GpuTcI8Row)
            && (nk == 0 || plan.k.kind == GpuWeightKind::GpuTcI8Row)
            && (nv == 0 || plan.v.kind == GpuWeightKind::GpuTcI8Row);
        let qkv_32t_n32 = self.ctx.arch_profile.is_ampere_plus()
            && (nq.div_ceil(64) + nk.div_ceil(64) + nv.div_ceil(64))
                < (self.ctx.sm_count.max(1) as u32);
        let (func, pname, cfg) = if m <= 16 {
            (
                clock_ctx.map_or(self.ctx.fns.gemm_qkv_i8_tc_m16, |(cf, _)| {
                    cf.fns.gemm_qkv_i8_tc_m16
                }),
                GEMM_QKV_I8_TC_M16_CFG.name,
                GEMM_QKV_I8_TC_M16_CFG,
            )
        } else if m <= 32 {
            if !qkv_32t_n32 && nq % 64 == 0 && nk % 64 == 0 && nv % 64 == 0 && (nq + nk + nv) >= 2048 {
                (
                    clock_ctx.map_or(self.ctx.fns.gemm_qkv_i8_tc_m32n64, |(cf, _)| {
                        cf.fns.gemm_qkv_i8_tc_m32n64
                    }),
                    GEMM_QKV_I8_TC_M32N64_CFG.name,
                    GEMM_QKV_I8_TC_M32N64_CFG,
                )
            } else {
                (
                    clock_ctx.map_or(self.ctx.fns.gemm_qkv_i8_tc_m32, |(cf, _)| {
                        cf.fns.gemm_qkv_i8_tc_m32
                    }),
                    GEMM_QKV_I8_TC_M32_CFG.name,
                    GEMM_QKV_I8_TC_M32_CFG,
                )
            }
        } else if m >= 64 && all_qkv_row {
            let f = match clock_ctx {
                Some((cf, _)) => cf.fns.gemm_qkv_i8_tc_row_m128,
                None => match self.aux_fn_or_err(|a| a.gemm_qkv_i8_tc_row_m128) {
                    Some(f) => f,
                    None => return (1, oq_ptr, sc.k_tm_bda, sc.v_tm_bda),
                },
            };
            (f, GEMM_QKV_I8_TC_ROW_M128_CFG.name, GEMM_QKV_I8_TC_ROW_M128_CFG)
        } else {
            (
                clock_ctx.map_or(self.ctx.fns.gemm_qkv_i8_tc_m64, |(cf, _)| {
                    cf.fns.gemm_qkv_i8_tc_m64
                }),
                GEMM_QKV_I8_TC_M64_CFG.name,
                GEMM_QKV_I8_TC_M64_CFG,
            )
        };
        let gx = nq.div_ceil(cfg.bn) + nk.div_ceil(cfg.bn) + nv.div_ceil(cfg.bn);
        let gy = (m as u32).div_ceil(cfg.bm);
        let base_wgs = gx * gy;
        let split_k = self.choose_split_k(base_wgs, m, (nq + nk + nv) as usize, self.d_model as u32, false, 512);
        let dyn_smem = gemm_tc_dyn_smem_bytes_for_profile(&cfg, &self.ctx.arch_profile, false);

        if split_k > 1 {
            let pq = self.splitk_partial_buf.ptr;
            let pk = pq + u64::from(split_k) * (m as u64) * u64::from(nq) * 4u64;
            let pv = pk + u64::from(split_k) * (m as u64) * u64::from(nk) * 4u64;
            let mut p = (
                layer_vram_ptr + plan.q.rel_offset_in_layer,
                layer_vram_ptr + plan.k.rel_offset_in_layer,
                layer_vram_ptr + plan.v.rel_offset_in_layer,
                x_i8_ptr,
                0u64,
                0u64,
                0u64,
                pq,
                pk,
                pv,
                m as u32,
                nq,
                nk,
                nv,
                self.d_model as u32,
                qkv_flags,
                clock_ctx.map_or(0u64, |(_, ptr)| ptr),
            );
            if clock_ctx.is_some() {
                let mut prm: [*mut c_void; 17] = [
                    &mut p.0 as *mut _ as *mut c_void,
                    &mut p.1 as *mut _ as *mut c_void,
                    &mut p.2 as *mut _ as *mut c_void,
                    &mut p.3 as *mut _ as *mut c_void,
                    &mut p.4 as *mut _ as *mut c_void,
                    &mut p.5 as *mut _ as *mut c_void,
                    &mut p.6 as *mut _ as *mut c_void,
                    &mut p.7 as *mut _ as *mut c_void,
                    &mut p.8 as *mut _ as *mut c_void,
                    &mut p.9 as *mut _ as *mut c_void,
                    &mut p.10 as *mut _ as *mut c_void,
                    &mut p.11 as *mut _ as *mut c_void,
                    &mut p.12 as *mut _ as *mut c_void,
                    &mut p.13 as *mut _ as *mut c_void,
                    &mut p.14 as *mut _ as *mut c_void,
                    &mut p.15 as *mut _ as *mut c_void,
                    &mut p.16 as *mut _ as *mut c_void,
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
                let mut prm: [*mut c_void; 16] = [
                    &mut p.0 as *mut _ as *mut c_void,
                    &mut p.1 as *mut _ as *mut c_void,
                    &mut p.2 as *mut _ as *mut c_void,
                    &mut p.3 as *mut _ as *mut c_void,
                    &mut p.4 as *mut _ as *mut c_void,
                    &mut p.5 as *mut _ as *mut c_void,
                    &mut p.6 as *mut _ as *mut c_void,
                    &mut p.7 as *mut _ as *mut c_void,
                    &mut p.8 as *mut _ as *mut c_void,
                    &mut p.9 as *mut _ as *mut c_void,
                    &mut p.10 as *mut _ as *mut c_void,
                    &mut p.11 as *mut _ as *mut c_void,
                    &mut p.12 as *mut _ as *mut c_void,
                    &mut p.13 as *mut _ as *mut c_void,
                    &mut p.14 as *mut _ as *mut c_void,
                    &mut p.15 as *mut _ as *mut c_void,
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
            if defer_splitk_reduce {
                return (split_k, pq, pk, pv);
            }
            let m_u32 = m as u32;
            for (part_ptr, bias_ptr, out_ptr, n_dim) in [
                (pq, nb.q_bias, oq_ptr, nq),
                (pk, nb.k_bias, sc.k_tm_bda, nk),
                (pv, nb.v_bias, sc.v_tm_bda, nv),
            ] {
                if n_dim == 0 {
                    continue;
                }
                let mut rp = (
                    part_ptr,
                    bias_ptr,
                    out_ptr,
                    0u64,
                    0u64,
                    0u64,
                    m_u32,
                    n_dim,
                    split_k,
                    self.eps,
                    0u32,
                );
                if let Some((cf, mut clk_ptr)) = clock_ctx {
                    let mut rprm: [*mut c_void; 12] = [
                        &mut rp.0 as *mut _ as *mut c_void,
                        &mut rp.1 as *mut _ as *mut c_void,
                        &mut rp.2 as *mut _ as *mut c_void,
                        &mut rp.3 as *mut _ as *mut c_void,
                        &mut rp.4 as *mut _ as *mut c_void,
                        &mut rp.5 as *mut _ as *mut c_void,
                        &mut rp.6 as *mut _ as *mut c_void,
                        &mut rp.7 as *mut _ as *mut c_void,
                        &mut rp.8 as *mut _ as *mut c_void,
                        &mut rp.9 as *mut _ as *mut c_void,
                        &mut rp.10 as *mut _ as *mut c_void,
                        &mut clk_ptr as *mut _ as *mut c_void,
                    ];
                    self.launch_kernel(
                        api,
                        cf.fns.splitk_reduce_rmsnorm_i8,
                        m_u32,
                        1,
                        256,
                        stream,
                        &mut rprm,
                    );
                } else {
                    let mut rprm: [*mut c_void; 11] = [
                        &mut rp.0 as *mut _ as *mut c_void,
                        &mut rp.1 as *mut _ as *mut c_void,
                        &mut rp.2 as *mut _ as *mut c_void,
                        &mut rp.3 as *mut _ as *mut c_void,
                        &mut rp.4 as *mut _ as *mut c_void,
                        &mut rp.5 as *mut _ as *mut c_void,
                        &mut rp.6 as *mut _ as *mut c_void,
                        &mut rp.7 as *mut _ as *mut c_void,
                        &mut rp.8 as *mut _ as *mut c_void,
                        &mut rp.9 as *mut _ as *mut c_void,
                        &mut rp.10 as *mut _ as *mut c_void,
                    ];
                    self.launch_kernel(
                        api,
                        self.ctx.fns.splitk_reduce_rmsnorm_i8,
                        m_u32,
                        1,
                        256,
                        stream,
                        &mut rprm,
                    );
                }
                if let Some(dt) = dispatch_tel.as_deref_mut() {
                    dt.record_dispatch(
                        "splitk_reduce_rmsnorm_i8",
                        DispatchCategory::Utility,
                        u64::from(m_u32),
                        u64::from(m_u32),
                    );
                }
            }
            return (1, oq_ptr, sc.k_tm_bda, sc.v_tm_bda);
        }

        let mut p = (
            layer_vram_ptr + plan.q.rel_offset_in_layer,
            layer_vram_ptr + plan.k.rel_offset_in_layer,
            layer_vram_ptr + plan.v.rel_offset_in_layer,
            x_i8_ptr,
            nb.q_bias,
            nb.k_bias,
            nb.v_bias,
            oq_ptr,
            sc.k_tm_bda,
            sc.v_tm_bda,
            m as u32,
            nq,
            nk,
            nv,
            self.d_model as u32,
            qkv_flags,
            clock_ctx.map_or(0u64, |(_, ptr)| ptr),
        );
        if clock_ctx.is_some() {
            let mut prm: [*mut c_void; 17] = [
                &mut p.0 as *mut _ as *mut c_void,
                &mut p.1 as *mut _ as *mut c_void,
                &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void,
                &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void,
                &mut p.7 as *mut _ as *mut c_void,
                &mut p.8 as *mut _ as *mut c_void,
                &mut p.9 as *mut _ as *mut c_void,
                &mut p.10 as *mut _ as *mut c_void,
                &mut p.11 as *mut _ as *mut c_void,
                &mut p.12 as *mut _ as *mut c_void,
                &mut p.13 as *mut _ as *mut c_void,
                &mut p.14 as *mut _ as *mut c_void,
                &mut p.15 as *mut _ as *mut c_void,
                &mut p.16 as *mut _ as *mut c_void,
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
            let mut prm: [*mut c_void; 16] = [
                &mut p.0 as *mut _ as *mut c_void,
                &mut p.1 as *mut _ as *mut c_void,
                &mut p.2 as *mut _ as *mut c_void,
                &mut p.3 as *mut _ as *mut c_void,
                &mut p.4 as *mut _ as *mut c_void,
                &mut p.5 as *mut _ as *mut c_void,
                &mut p.6 as *mut _ as *mut c_void,
                &mut p.7 as *mut _ as *mut c_void,
                &mut p.8 as *mut _ as *mut c_void,
                &mut p.9 as *mut _ as *mut c_void,
                &mut p.10 as *mut _ as *mut c_void,
                &mut p.11 as *mut _ as *mut c_void,
                &mut p.12 as *mut _ as *mut c_void,
                &mut p.13 as *mut _ as *mut c_void,
                &mut p.14 as *mut _ as *mut c_void,
                &mut p.15 as *mut _ as *mut c_void,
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
        (1, oq_ptr, sc.k_tm_bda, sc.v_tm_bda)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_qkv_prep_hm_pack(
        &self,
        stream: CUstream,
        q_in_ptr: u64,
        k_in_ptr: u64,
        v_in_ptr: u64,
        bq_ptr: u64,
        bk_ptr: u64,
        bv_ptr: u64,
        q_out_ptr: u64,
        nb: &LayerNormBdas,
        q_pos_ptr: u64,
        tok_to_unique_ptr: u64,
        m_out: u32,
        m_in: u32,
        kv_stride: usize,
        kv_write_offset: usize,
        pos_offset: u32,
        split_k: u32,
        flags: u32,
        dispatch_tel: &mut Option<&mut GpuDispatchTelemetry>,
    ) {
        if m_out == 0 {
            return;
        }
        let sc = &self.scratch;
        let heads_per_cta = (CUDA_QKV_PREP_THREADS / 16).max(1);
        let (gx, gy) = if (flags & 32) != 0 {
            let kv_gx = (2 * self.n_kv_heads as u32).div_ceil(heads_per_cta);
            let q_gx = (self.n_heads as u32).div_ceil(heads_per_cta);
            (kv_gx, m_out + q_gx.div_ceil(kv_gx.max(1)))
        } else {
            let total_heads = if (flags & 16) != 0 {
                self.n_heads as u32
            } else if (flags & 8) != 0 {
                (2 * self.n_kv_heads) as u32
            } else {
                (self.n_heads + 2 * self.n_kv_heads) as u32
            };
            let is_fast_rope = (flags & 1) != 0
                && (flags & 4) != 0
                && (flags & 64) != 0
                && (self.head_dim == 128 || self.head_dim == 64);
            let gx = total_heads.div_ceil(heads_per_cta);
            let sm_count = (self.ctx.sm_count.max(1)) as u32;
            let tok_per_cta = if m_out >= 512 && is_fast_rope && gx.saturating_mul(m_out / 8) >= sm_count.saturating_mul(10) {
                8
            } else if m_out >= 128 && is_fast_rope {
                4
            } else {
                1
            };
            (gx, m_out.div_ceil(tok_per_cta))
        };
        let mut p = (
            q_in_ptr,
            k_in_ptr,
            v_in_ptr,
            bq_ptr,
            bk_ptr,
            bv_ptr,
            q_out_ptr,
            sc.k_hm_bda,
            sc.v_hm_bda,
            nb.attn_q_norm,
            nb.attn_k_norm,
            self.cos_table_ptr,
            self.sin_table_ptr,
            q_pos_ptr,
            tok_to_unique_ptr,
            m_out,
            self.n_heads as u32,
            self.n_kv_heads as u32,
            self.head_dim as u32,
            kv_stride as u32,
            kv_write_offset as u32,
            pos_offset,
            split_k,
            m_in,
            self.eps,
            flags,
        );
        let mut prm: [*mut c_void; 26] = [
            &mut p.0 as *mut _ as *mut c_void, &mut p.1 as *mut _ as *mut c_void,
            &mut p.2 as *mut _ as *mut c_void, &mut p.3 as *mut _ as *mut c_void,
            &mut p.4 as *mut _ as *mut c_void, &mut p.5 as *mut _ as *mut c_void,
            &mut p.6 as *mut _ as *mut c_void, &mut p.7 as *mut _ as *mut c_void,
            &mut p.8 as *mut _ as *mut c_void, &mut p.9 as *mut _ as *mut c_void,
            &mut p.10 as *mut _ as *mut c_void, &mut p.11 as *mut _ as *mut c_void,
            &mut p.12 as *mut _ as *mut c_void, &mut p.13 as *mut _ as *mut c_void,
            &mut p.14 as *mut _ as *mut c_void, &mut p.15 as *mut _ as *mut c_void,
            &mut p.16 as *mut _ as *mut c_void, &mut p.17 as *mut _ as *mut c_void,
            &mut p.18 as *mut _ as *mut c_void, &mut p.19 as *mut _ as *mut c_void,
            &mut p.20 as *mut _ as *mut c_void, &mut p.21 as *mut _ as *mut c_void,
            &mut p.22 as *mut _ as *mut c_void, &mut p.23 as *mut _ as *mut c_void,
            &mut p.24 as *mut _ as *mut c_void, &mut p.25 as *mut _ as *mut c_void,
        ];
        self.launch_kernel(
            &self.ctx.api,
            self.ctx.fns.qkv_prep_hm_pack,
            gx,
            gy,
            CUDA_QKV_PREP_THREADS,
            stream,
            &mut prm,
        );
        if let Some(dt) = dispatch_tel.as_deref_mut() {
            let wgs = u64::from(gx) * u64::from(gy);
            dt.record_dispatch("qkv_prep_hm_pack", DispatchCategory::Utility, wgs, wgs);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_pool_norm_l2(
        &self,
        stream: CUstream,
        seq_len: usize,
        pool_idx_ptr: u64,
        out_dev_ptr: u64,
        pool_num_items: usize,
        pool_code: u32,
        d_mrl: usize,
        do_l2_norm: bool,
        collapsed_multi: bool,
        dispatch_tel: &mut Option<&mut GpuDispatchTelemetry>,
    ) {
        if self.use_layer_norm && self.has_output_norm && self.scratch.x_collapse_bda != 0 {
            if !collapsed_multi {
                let mut pc1 = (
                    self.scratch.x_bda,
                    0u64,
                    self.scratch.x_collapse_bda,
                    pool_idx_ptr,
                    pool_num_items as u32,
                    seq_len as u32,
                    self.d_model as u32,
                    self.d_model as u32,
                    pool_code,
                    self.eps,
                    0u32,
                );
                let mut prm1: [*mut c_void; 11] = [
                    &mut pc1.0 as *mut _ as *mut c_void, &mut pc1.1 as *mut _ as *mut c_void,
                    &mut pc1.2 as *mut _ as *mut c_void, &mut pc1.3 as *mut _ as *mut c_void,
                    &mut pc1.4 as *mut _ as *mut c_void, &mut pc1.5 as *mut _ as *mut c_void,
                    &mut pc1.6 as *mut _ as *mut c_void, &mut pc1.7 as *mut _ as *mut c_void,
                    &mut pc1.8 as *mut _ as *mut c_void, &mut pc1.9 as *mut _ as *mut c_void,
                    &mut pc1.10 as *mut _ as *mut c_void,
                ];
                self.launch_kernel(
                    &self.ctx.api,
                    self.ctx.fns.pool_norm_l2,
                    pool_num_items as u32,
                    1,
                    256,
                    stream,
                    &mut prm1,
                );
            }
            self.dispatch_layernorm(
                stream,
                self.scratch.x_collapse_bda,
                0,
                self.meta.output_norm_bda,
                self.meta.output_norm_bias_bda,
                self.scratch.x_collapse_bda,
                0,
                pool_num_items as u32,
                self.d_model as u32,
                4u32,
                None,
                dispatch_tel,
            );
            let mut pc2 = (
                self.scratch.x_collapse_bda,
                0u64,
                out_dev_ptr,
                0u64,
                pool_num_items as u32,
                pool_num_items as u32,
                self.d_model as u32,
                d_mrl as u32,
                1u32,
                self.eps,
                (if do_l2_norm { 2u32 } else { 0u32 }) | 4u32,
            );
            let mut prm2: [*mut c_void; 11] = [
                &mut pc2.0 as *mut _ as *mut c_void, &mut pc2.1 as *mut _ as *mut c_void,
                &mut pc2.2 as *mut _ as *mut c_void, &mut pc2.3 as *mut _ as *mut c_void,
                &mut pc2.4 as *mut _ as *mut c_void, &mut pc2.5 as *mut _ as *mut c_void,
                &mut pc2.6 as *mut _ as *mut c_void, &mut pc2.7 as *mut _ as *mut c_void,
                &mut pc2.8 as *mut _ as *mut c_void, &mut pc2.9 as *mut _ as *mut c_void,
                &mut pc2.10 as *mut _ as *mut c_void,
            ];
            self.launch_kernel(
                &self.ctx.api,
                self.ctx.fns.pool_norm_l2,
                pool_num_items as u32,
                1,
                256,
                stream,
                &mut prm2,
            );
            if let Some(dt) = dispatch_tel.as_deref_mut() {
                let wgs = pool_num_items as u64;
                dt.record_dispatch("pool_norm_l2", DispatchCategory::Utility, wgs, wgs);
            }
            return;
        }
        let mut pc = (
            if collapsed_multi {
                self.scratch.x_collapse_bda
            } else {
                self.scratch.x_bda
            },
            self.meta.output_norm_bda,
            out_dev_ptr,
            pool_idx_ptr,
            pool_num_items as u32,
            seq_len as u32,
            self.d_model as u32,
            d_mrl as u32,
            pool_code,
            self.eps,
            (if self.has_output_norm { 1u32 } else { 0u32 })
                | (if do_l2_norm { 2u32 } else { 0u32 })
                | (if collapsed_multi { 4u32 } else { 0u32 }),
        );
        let mut prm: [*mut c_void; 11] = [
            &mut pc.0 as *mut _ as *mut c_void, &mut pc.1 as *mut _ as *mut c_void,
            &mut pc.2 as *mut _ as *mut c_void, &mut pc.3 as *mut _ as *mut c_void,
            &mut pc.4 as *mut _ as *mut c_void, &mut pc.5 as *mut _ as *mut c_void,
            &mut pc.6 as *mut _ as *mut c_void, &mut pc.7 as *mut _ as *mut c_void,
            &mut pc.8 as *mut _ as *mut c_void, &mut pc.9 as *mut _ as *mut c_void,
            &mut pc.10 as *mut _ as *mut c_void,
        ];
        self.launch_kernel(
            &self.ctx.api,
            self.ctx.fns.pool_norm_l2,
            pool_num_items as u32,
            1,
            256,
            stream,
            &mut prm,
        );
        if let Some(dt) = dispatch_tel.as_deref_mut() {
            let wgs = pool_num_items as u64;
            dt.record_dispatch("pool_norm_l2", DispatchCategory::Utility, wgs, wgs);
        }
    }
}
