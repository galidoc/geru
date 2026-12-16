// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Backend-agnostic numerical parity conformance suite covering:
//! - Cross-platform deterministic synthetic generators (zero `libm`)
//! - `PARITY_REQUIRE_TIERS` strict anti-silent-fallback enforcement
//! - All CPU ISA tiers (`Scalar`, `Avx2`, `AvxVnni`, `Avx512Vnni`, `Neon*`) against pure-Rust scalar hubs
//! - End-to-end synthetic transformer parity across `CPU`, `CUDA`, and `Vulkan`

mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use common::parity::{
    assert_parity, check_required_tiers, enforce_required_tiers, fnv1a_f32_slice, fnv1a_i8_slice,
    gen_adversarial_f32_extremes, gen_adversarial_saturation_i8, gen_biased_normal,
    gen_sota_outlier_matrix, CpuIsaTier, GpuBackendTier, PrecisionProfile, SotaOutlierProfile,
    BOUNDARY_RMS_DIMS, BOUNDARY_SEQ_LENS,
};
use geru_rt::attention::{execute_gqa_attention, AttentionMask};
use geru_rt::engine::{DevicePreference, EngineConfig, GeruEngine};
use geru_rt::format::{
    plan_layers_region_vram_stats, GeneralMetadataSpec, GeruKvValue, GeruStreamingWriter,
    GeruTensorPlan, GpuModalitySpec, ModalityDomain, StorageEncoding, TensorRole, TextModalitySpec,
    TokenizerMetadataSpec, FLAG_GPU_DMA_READY, FLAG_LAYER_GROUPED_4K, FLAG_TEXT_BACKBONE,
    LAYOUT_GROUP128_STRICT, MODALITY_TEXT,
};
use geru_rt::kernels::{
    fused_fwht128_quantize_unified_row, fused_residual_add_rmsnorm, fused_rmsnorm,
    fwht_128_f32_rows_in_place_parallel, has_avx2, has_avx512f, has_avx512vnni_vl, has_avxvnni,
    has_fma, in_place_gelu_f32, in_place_gelu_f32_parallel,
    matmul_fused_swiglu_fwht128_unified_g128, matmul_unified_i8_from_f32,
    matmul_unified_i8_g128_residual_accum, matmul_unified_i8_row, resolved_gelu_isa_tag,
    resolved_rmsnorm_isa_tag, resolved_unified_i8_g128_isa_tag, resolved_unified_i8_isa_tag,
    unified_vnni_u8_mode, vec_dot_unified_i8_g128_4r_1t_scalar,
    vec_dot_unified_i8_row_4r_1t_scalar, Rowq8TetradPanel, UnifiedActScratch, UnifiedAuxKind,
    UnifiedI8RowWeights,
};
#[cfg(target_arch = "x86_64")]
use geru_rt::kernels::{UnifiedG128PairBlock, UnifiedU8PairBlock};
use geru_rt::quant::f32_to_bf16;
use geru_rt::requant::{
    fwht_128_f64_in_place, gpu_tc_i8_group128_twin_payload_len_checked,
    gpu_tc_i8_row_payload_len_checked, requant_16bit_tensor_to_gpu_tc_i8_row_into,
    requant_16bit_tensors_to_gpu_tc_i8_group128_twin_into,
};
use geru_rt::types::GgmlType;

static BACKEND_TEST_MUTEX: Mutex<()> = Mutex::new(());

// Helpers: Pure-Rust Portable References & Synthetic Weight Builders

struct BuiltUnifiedWeights {
    weights: UnifiedI8RowWeights,
    q_i8: Vec<i8>,
    row_scales: Vec<f32>,
    f32_quantized: Vec<f32>,
    f32_raw: Vec<f32>,
}

fn build_unified_weights_from_f32(
    raw: Vec<f32>,
    in_dim: usize,
    out_dim: usize,
    g128_aux: bool,
) -> BuiltUnifiedWeights {
    assert_eq!(raw.len(), out_dim * in_dim);
    assert_eq!(out_dim % 16, 0);
    assert_eq!(in_dim % 128, 0);

    let n_tiles = out_dim / 16;
    let n_blocks = in_dim / 32;
    let k_groups = in_dim / 128;
    let tile_stride = 64 + 16 * in_dim;

    let mut panel = vec![0u8; n_tiles * tile_stride];
    let mut q_i8 = vec![0i8; out_dim * in_dim];
    let mut row_scales = vec![0.0f32; out_dim];
    let mut f32_quantized = vec![0.0f32; out_dim * in_dim];
    let mut row_sums = vec![0i32; out_dim];
    let mut group_sums = vec![0i16; out_dim * k_groups];

    for t in 0..n_tiles {
        let tile = &mut panel[t * tile_stride..(t + 1) * tile_stride];
        for r_in_tile in 0..16usize {
            let row = t * 16 + r_in_tile;
            let row_raw = &raw[row * in_dim..(row + 1) * in_dim];
            let amax = row_raw.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let dw = if amax == 0.0 { 0.0 } else { amax / 127.0 };
            row_scales[row] = dw;
            tile[r_in_tile * 4..(r_in_tile + 1) * 4].copy_from_slice(&dw.to_le_bytes());

            let mut rsum = 0i32;
            for b in 0..n_blocks {
                let dst = &mut tile[64 + b * 512 + r_in_tile * 32..64 + b * 512 + (r_in_tile + 1) * 32];
                for e in 0..32usize {
                    let k = b * 32 + e;
                    let q: i8 = if dw == 0.0 {
                        0
                    } else {
                        (row_raw[k] / dw).round().clamp(-127.0, 127.0) as i8
                    };
                    dst[e] = q as u8;
                    q_i8[row * in_dim + k] = q;
                    f32_quantized[row * in_dim + k] = (q as f32) * dw;
                    rsum += q as i32;
                    group_sums[row * k_groups + b / 4] += q as i16;
                }
            }
            row_sums[row] = rsum;
        }
    }

    let aux = if g128_aux {
        let mut bytes = Vec::with_capacity(group_sums.len() * 2);
        for &g in &group_sums {
            bytes.extend_from_slice(&g.to_le_bytes());
        }
        bytes
    } else {
        let mut bytes = Vec::with_capacity(row_sums.len() * 4);
        for &s in &row_sums {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        bytes
    };

    let weights = UnifiedI8RowWeights {
        in_dim,
        out_dim,
        aux_kind: if g128_aux {
            UnifiedAuxKind::Group128I16
        } else {
            UnifiedAuxKind::RowI32
        },
        panel: Rowq8TetradPanel::Ram(std::sync::Arc::new(panel)),
        aux: Rowq8TetradPanel::Ram(std::sync::Arc::new(aux)),
    };

    BuiltUnifiedWeights {
        weights,
        q_i8,
        row_scales,
        f32_quantized,
        f32_raw: raw,
    }
}

fn build_unified_weights_from_i8(
    q_i8: Vec<i8>,
    row_scales: Vec<f32>,
    in_dim: usize,
    out_dim: usize,
    g128_aux: bool,
) -> BuiltUnifiedWeights {
    assert_eq!(q_i8.len(), out_dim * in_dim);
    assert_eq!(row_scales.len(), out_dim);
    let n_tiles = out_dim / 16;
    let n_blocks = in_dim / 32;
    let k_groups = in_dim / 128;
    let tile_stride = 64 + 16 * in_dim;

    let mut panel = vec![0u8; n_tiles * tile_stride];
    let mut f32_quantized = vec![0.0f32; out_dim * in_dim];
    let mut row_sums = vec![0i32; out_dim];
    let mut group_sums = vec![0i16; out_dim * k_groups];

    for t in 0..n_tiles {
        let tile = &mut panel[t * tile_stride..(t + 1) * tile_stride];
        for r_in_tile in 0..16usize {
            let row = t * 16 + r_in_tile;
            let dw = row_scales[row];
            tile[r_in_tile * 4..(r_in_tile + 1) * 4].copy_from_slice(&dw.to_le_bytes());
            let mut rsum = 0i32;
            for b in 0..n_blocks {
                let dst = &mut tile[64 + b * 512 + r_in_tile * 32..64 + b * 512 + (r_in_tile + 1) * 32];
                for e in 0..32usize {
                    let k = b * 32 + e;
                    let q = q_i8[row * in_dim + k];
                    dst[e] = q as u8;
                    f32_quantized[row * in_dim + k] = (q as f32) * dw;
                    rsum += q as i32;
                    group_sums[row * k_groups + b / 4] += q as i16;
                }
            }
            row_sums[row] = rsum;
        }
    }

    let aux = if g128_aux {
        let mut bytes = Vec::with_capacity(group_sums.len() * 2);
        for &g in &group_sums {
            bytes.extend_from_slice(&g.to_le_bytes());
        }
        bytes
    } else {
        let mut bytes = Vec::with_capacity(row_sums.len() * 4);
        for &s in &row_sums {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        bytes
    };

    let weights = UnifiedI8RowWeights {
        in_dim,
        out_dim,
        aux_kind: if g128_aux {
            UnifiedAuxKind::Group128I16
        } else {
            UnifiedAuxKind::RowI32
        },
        panel: Rowq8TetradPanel::Ram(std::sync::Arc::new(panel)),
        aux: Rowq8TetradPanel::Ram(std::sync::Arc::new(aux)),
    };

    BuiltUnifiedWeights {
        weights,
        q_i8,
        row_scales,
        f32_quantized: f32_quantized.clone(),
        f32_raw: f32_quantized,
    }
}

fn scalar_ref_i8_row_matmul(
    w_q: &[i8],
    w_scales: &[f32],
    x_q: &[i8],
    x_scales: &[f32],
    seq_len: usize,
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; seq_len * out_dim];
    for p in 0..seq_len {
        let xp = &x_q[p * in_dim..(p + 1) * in_dim];
        let dx = x_scales[p];
        for r in 0..out_dim {
            let wr = &w_q[r * in_dim..(r + 1) * in_dim];
            let mut acc = 0i64;
            for k in 0..in_dim {
                acc += (wr[k] as i64) * (xp[k] as i64);
            }
            out[p * out_dim + r] = (acc as f32) * (w_scales[r] * dx);
        }
    }
    out
}

fn scalar_ref_i8_g128_matmul(
    w_q: &[i8],
    w_scales: &[f32],
    x_q: &[i8],
    x_group_scales: &[f32],
    seq_len: usize,
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    let k_groups = in_dim / 128;
    let mut out = vec![0.0f32; seq_len * out_dim];
    for p in 0..seq_len {
        let xp = &x_q[p * in_dim..(p + 1) * in_dim];
        let xgs = &x_group_scales[p * k_groups..(p + 1) * k_groups];
        for r in 0..out_dim {
            let wr = &w_q[r * in_dim..(r + 1) * in_dim];
            let mut f_acc = 0.0f32;
            for g in 0..k_groups {
                let mut g_acc = 0i64;
                for k in (g * 128)..((g + 1) * 128) {
                    g_acc += (wr[k] as i64) * (xp[k] as i64);
                }
                f_acc += (g_acc as f32) * xgs[g];
            }
            out[p * out_dim + r] = f_acc * w_scales[r];
        }
    }
    out
}

fn scalar_ref_f64_matmul(
    w_f32: &[f32],
    x_f32: &[f32],
    seq_len: usize,
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; seq_len * out_dim];
    for p in 0..seq_len {
        let xp = &x_f32[p * in_dim..(p + 1) * in_dim];
        for r in 0..out_dim {
            let wr = &w_f32[r * in_dim..(r + 1) * in_dim];
            let mut acc = 0.0f64;
            for k in 0..in_dim {
                acc += f64::from(wr[k]) * f64::from(xp[k]);
            }
            out[p * out_dim + r] = acc as f32;
        }
    }
    out
}

fn extract_scratch_row_i8(
    scratch: &UnifiedActScratch,
    seq_len: usize,
    in_dim: usize,
) -> (Vec<i8>, Vec<f32>) {
    let mut x_q = vec![0i8; seq_len * in_dim];
    let mut x_scales = vec![0.0f32; seq_len];
    let mut tmp = vec![0u8; in_dim];
    for p in 0..seq_len {
        let (dx, is_u8) = scratch.extract_row_token_into(p, &mut tmp);
        x_scales[p] = dx;
        for k in 0..in_dim {
            let b = if is_u8 { tmp[k] ^ 0x80 } else { tmp[k] };
            x_q[p * in_dim + k] = b as i8;
        }
    }
    (x_q, x_scales)
}

fn extract_scratch_g128_i8(
    scratch: &UnifiedActScratch,
    seq_len: usize,
    in_dim: usize,
) -> (Vec<i8>, Vec<f32>) {
    let k_groups = in_dim / 128;
    let mut x_q = vec![0i8; seq_len * in_dim];
    let mut x_scales = vec![0.0f32; seq_len * k_groups];
    if scratch.active_g128_is_pair {
        for p in 0..seq_len {
            let pair_idx = p / 2;
            let half = p % 2;
            for g in 0..k_groups {
                let blk = &scratch.g128_pairs[pair_idx * k_groups + g];
                x_scales[p * k_groups + g] = blk.dx_pair[half * 8];
                for sub in 0..4usize {
                    for e in 0..32usize {
                        let u = blk.u_pair[sub][half * 32 + e];
                        x_q[p * in_dim + g * 128 + sub * 32 + e] = (u ^ 0x80) as i8;
                    }
                }
            }
        }
    } else {
        let is_u8 = unified_vnni_u8_mode();
        for p in 0..seq_len {
            for g in 0..k_groups {
                x_scales[p * k_groups + g] = scratch.g128_scales[p * k_groups + g];
            }
            for k in 0..in_dim {
                let b = scratch.g128_q_bytes[p * in_dim + k];
                x_q[p * in_dim + k] = (if is_u8 { b ^ 0x80 } else { b }) as i8;
            }
        }
    }
    (x_q, x_scales)
}

#[cfg(target_arch = "x86_64")]
fn pack_u8_pairs(x_i8: &[i8], seq_len: usize, in_dim: usize) -> Vec<UnifiedU8PairBlock> {
    let padded = seq_len.div_ceil(8) * 8;
    let n_blocks = in_dim / 32;
    let mut pairs = vec![UnifiedU8PairBlock::default(); (padded / 2) * n_blocks];
    for p in 0..padded {
        let pair_idx = p / 2;
        let half_off = (p % 2) * 32;
        for b in 0..n_blocks {
            for e in 0..32usize {
                let q = if p < seq_len {
                    x_i8[p * in_dim + b * 32 + e]
                } else {
                    0
                };
                pairs[pair_idx * n_blocks + b].u_pair[half_off + e] = (q as u8) ^ 0x80;
            }
        }
    }
    pairs
}

#[cfg(target_arch = "x86_64")]
fn pack_g128_pairs(
    x_i8: &[i8],
    x_scales: &[f32],
    seq_len: usize,
    in_dim: usize,
) -> Vec<UnifiedG128PairBlock> {
    let padded = seq_len.div_ceil(8) * 8;
    let k_groups = in_dim / 128;
    let mut pairs = vec![UnifiedG128PairBlock::default(); (padded / 2) * k_groups];
    for p in 0..padded {
        let pair_idx = p / 2;
        let half = p % 2;
        for g in 0..k_groups {
            let blk = &mut pairs[pair_idx * k_groups + g];
            let dx = if p < seq_len {
                x_scales[p * k_groups + g]
            } else {
                0.0
            };
            blk.dx_pair[half * 8..(half + 1) * 8].fill(dx);
            for sub in 0..4usize {
                for e in 0..32usize {
                    let q = if p < seq_len {
                        x_i8[p * in_dim + g * 128 + sub * 32 + e]
                    } else {
                        0
                    };
                    blk.u_pair[sub][half * 32 + e] = (q as u8) ^ 0x80;
                }
            }
        }
    }
    pairs
}

fn scalar_ref_rmsnorm(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
    let d = x.len();
    let ss: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let rms = 1.0 / ((ss / (d as f64)) + f64::from(eps)).sqrt();
    (0..d)
        .map(|i| (f64::from(x[i]) * rms * f64::from(gamma[i])) as f32)
        .collect()
}

fn scalar_ref_gelu_f64(x: f32, tanh_approx: bool) -> f32 {
    let xf = f64::from(x);
    if tanh_approx {
        if xf > 30.0 {
            return x;
        }
        if xf < -30.0 {
            return 0.0;
        }
        let inner = xf + 0.044715 * xf * xf * xf;
        (0.5 * xf * (1.0 + (0.7978845608028654 * inner).tanh())) as f32
    } else {
        let u = xf * std::f64::consts::FRAC_1_SQRT_2;
        let sign = if u < 0.0 { -1.0 } else { 1.0 };
        let ax = u.abs();
        let t = 1.0 / (1.0 + 0.3275911 * ax);
        let poly = t
            * (0.254829592
                + t * (-0.284496736
                    + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
        let erf_u = sign * (1.0 - poly * (-ax * ax).exp());
        (0.5 * xf * (1.0 + erf_u)) as f32
    }
}

fn scalar_ref_gqa_attention(
    q_buf: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    seq_len: usize,
    kv_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    mask: &AttentionMask,
) -> Vec<f32> {
    let q_stride = n_heads * head_dim;
    let kv_stride = n_kv_heads * head_dim;
    let group = n_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut out = vec![0.0f32; seq_len * q_stride];

    for p in 0..seq_len {
        for h in 0..n_heads {
            let kv_h = h / group;
            let q_off = p * q_stride + h * head_dim;
            let mut max_s = f64::NEG_INFINITY;
            let mut scores = vec![f64::NEG_INFINITY; kv_len];
            for t in 0..kv_len {
                if !mask.is_allowed(p, t) {
                    continue;
                }
                let k_off = t * kv_stride + kv_h * head_dim;
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += f64::from(q_buf[q_off + d]) * f64::from(k_cache[k_off + d]);
                }
                let s = dot * scale;
                scores[t] = s;
                if s > max_s {
                    max_s = s;
                }
            }

            let mut sum_exp = 0.0f64;
            let mut weights = vec![0.0f64; kv_len];
            if max_s.is_finite() {
                for t in 0..kv_len {
                    if scores[t].is_finite() {
                        let w = (scores[t] - max_s).exp();
                        weights[t] = w;
                        sum_exp += w;
                    }
                }
            }

            if sum_exp > 0.0 {
                let inv = 1.0 / sum_exp;
                for d in 0..head_dim {
                    let mut acc = 0.0f64;
                    for t in 0..kv_len {
                        let w = weights[t] * inv;
                        if w > 0.0 {
                            let v_off = t * kv_stride + kv_h * head_dim;
                            acc += w * f64::from(v_cache[v_off + d]);
                        }
                    }
                    out[q_off + d] = acc as f32;
                }
            }
        }
    }
    out
}

struct EnvVarGuard {
    key: &'static str,
    prev: Option<String>,
}

impl EnvVarGuard {
    fn set(key: &'static str, val: &str) -> Self {
        let prev = std::env::var(key).ok();
        unsafe {
            std::env::set_var(key, val);
        }
        Self { key, prev }
    }

    fn remove(key: &'static str) -> Self {
        let prev = std::env::var(key).ok();
        unsafe {
            std::env::remove_var(key);
        }
        Self { key, prev }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        unsafe {
            match &self.prev {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

struct TempFileGuard {
    path: PathBuf,
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn build_synthetic_geru_v2_container_parity(path: &Path) {
    let layers = 2usize;
    let d_model = 128usize;
    let d_ffn = 256usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 32usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let vocab_size = 264usize;

    let mut tokens = Vec::with_capacity(vocab_size);
    for b in 0..256u32 {
        let ch = char::from_u32(if (33..=126).contains(&b) { b } else { b + 256 }).unwrap();
        tokens.push(ch.to_string());
    }
    tokens.push("Hello".to_string());
    tokens.push("world".to_string());
    tokens.push("parity".to_string());
    tokens.push("kernel".to_string());
    tokens.push("tensor".to_string());
    tokens.push("<|endoftext|>".to_string());
    tokens.push("alpha".to_string());
    tokens.push("beta".to_string());
    let mut token_types = vec![1i32; vocab_size];
    token_types[261] = 3;

    let to_bf16_roundtrip = |vals: &[f32]| -> Vec<f32> {
        vals.iter()
            .map(|&v| {
                let bf = f32_to_bf16(v);
                f32::from_bits((bf as u32) << 16)
            })
            .collect()
    };
    let to_bf16_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            b.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        b
    };
    let to_f32_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    };

    let mut plans = Vec::new();
    let mut payloads = Vec::new();

    plans.push(GeruTensorPlan {
        name: "token_embd.weight".into(),
        modality: ModalityDomain::SharedGlobal,
        role: TensorRole::TokenEmbd,
        layer_index: -1,
        encoding: StorageEncoding::BF16,
        shape: vec![d_model as u64, vocab_size as u64],
    });
    let emb_vals = to_bf16_roundtrip(&gen_sota_outlier_matrix(
        0x1001,
        vocab_size,
        d_model,
        SotaOutlierProfile::harrier_weights(),
    ));
    payloads.push(("token_embd.weight".to_string(), to_bf16_bytes(&emb_vals)));

    plans.push(GeruTensorPlan {
        name: "output_norm.weight".into(),
        modality: ModalityDomain::SharedGlobal,
        role: TensorRole::OutputNorm,
        layer_index: -1,
        encoding: StorageEncoding::F32,
        shape: vec![d_model as u64],
    });
    payloads.push((
        "output_norm.weight".to_string(),
        to_f32_bytes(&gen_biased_normal(0x1002, d_model, 1.0, 0.05)),
    ));

    for l in 0..layers {
        let base = 0x2000u64 + (l as u64) * 32;
        for (name, role, len, salt) in [
            (format!("blk.{l}.attn_norm.weight"), TensorRole::AttnNorm, d_model, base + 1),
            (format!("blk.{l}.attn_q_norm.weight"), TensorRole::AttnQNorm, head_dim, base + 2),
            (format!("blk.{l}.attn_k_norm.weight"), TensorRole::AttnKNorm, head_dim, base + 3),
            (format!("blk.{l}.ffn_norm.weight"), TensorRole::FfnNorm, d_model, base + 4),
        ] {
            plans.push(GeruTensorPlan {
                name: name.clone(),
                modality: ModalityDomain::TextBackbone,
                role,
                layer_index: -1,
                encoding: StorageEncoding::F32,
                shape: vec![len as u64],
            });
            payloads.push((name, to_f32_bytes(&gen_biased_normal(salt, len, 1.0, 0.05))));
        }
    }

    for l in 0..layers {
        let li = l as i32;
        let base = 0x3000u64 + (l as u64) * 32;
        for (name, role, in_d, out_d, salt) in [
            (format!("blk.{l}.attn_q.weight"), TensorRole::AttnQ, d_model, q_dim, base + 5),
            (format!("blk.{l}.attn_k.weight"), TensorRole::AttnK, d_model, kv_dim, base + 6),
            (format!("blk.{l}.attn_v.weight"), TensorRole::AttnV, d_model, kv_dim, base + 7),
            (format!("blk.{l}.attn_output.weight"), TensorRole::AttnOut, q_dim, d_model, base + 8),
            (format!("blk.{l}.ffn_down.weight"), TensorRole::FfnDown, d_ffn, d_model, base + 11),
        ] {
            let w_vals = to_bf16_roundtrip(&gen_sota_outlier_matrix(
                salt,
                out_d,
                in_d,
                SotaOutlierProfile::harrier_weights(),
            ));
            let src = to_bf16_bytes(&w_vals);
            let plen = gpu_tc_i8_row_payload_len_checked(in_d, out_d).unwrap();
            let mut out = vec![0u8; plen];
            requant_16bit_tensor_to_gpu_tc_i8_row_into(
                &src,
                GgmlType::BF16,
                in_d,
                out_d,
                2,
                &mut out,
            )
            .unwrap();
            plans.push(GeruTensorPlan {
                name: name.clone(),
                modality: ModalityDomain::TextBackbone,
                role,
                layer_index: li,
                encoding: StorageEncoding::GpuTcI8Row,
                shape: vec![in_d as u64, out_d as u64],
            });
            payloads.push((name, out));
        }

        let g_vals = to_bf16_roundtrip(&gen_sota_outlier_matrix(
            base + 9,
            d_ffn,
            d_model,
            SotaOutlierProfile::harrier_weights(),
        ));
        let u_vals = to_bf16_roundtrip(&gen_sota_outlier_matrix(
            base + 10,
            d_ffn,
            d_model,
            SotaOutlierProfile::harrier_weights(),
        ));
        let g_src = to_bf16_bytes(&g_vals);
        let u_src = to_bf16_bytes(&u_vals);
        let twin_len = gpu_tc_i8_group128_twin_payload_len_checked(d_model, d_ffn).unwrap();
        let mut twin_out = vec![0u8; twin_len];
        requant_16bit_tensors_to_gpu_tc_i8_group128_twin_into(
            &g_src,
            GgmlType::BF16,
            &u_src,
            GgmlType::BF16,
            d_model,
            d_ffn,
            2,
            &mut twin_out,
        )
        .unwrap();
        let twin_name = format!("blk.{l}.ffn_gate_up.weight");
        plans.push(GeruTensorPlan {
            name: twin_name.clone(),
            modality: ModalityDomain::TextBackbone,
            role: TensorRole::FfnGateUpTwin,
            layer_index: li,
            encoding: StorageEncoding::GpuTcI8Group128,
            shape: vec![d_model as u64, (d_ffn * 2) as u64],
        });
        payloads.push((twin_name, twin_out));
    }

    let mut kv = BTreeMap::new();
    for (k, v) in (GeneralMetadataSpec {
        architecture: "qwen3".to_string(),
        name: "synthetic-parity-v2".to_string(),
        task: "embedding".to_string(),
        source_format: "safetensors_bf16".to_string(),
    })
    .to_kv_entries()
    {
        kv.insert(k, v);
    }
    for (k, v) in (TextModalitySpec {
        hidden_size: d_model as u32,
        layer_count: layers as u32,
        head_count: n_heads as u32,
        kv_head_count: n_kv_heads as u32,
        head_dim: head_dim as u32,
        ffn_size: d_ffn as u32,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        context_length: 512,
        pooling_type: "last".to_string(),
        mrl_dims: Vec::new(),
        norm_plus_one: false,
    })
    .to_kv_entries()
    {
        kv.insert(k, v);
    }
    for (k, v) in (TokenizerMetadataSpec {
        model: "gpt2".to_string(),
        pre_tokenizer: "qwen2".to_string(),
        tokens,
        merges: Vec::new(),
        token_types,
        scores: Vec::new(),
        bos_token_id: Some(261),
        eos_token_id: Some(261),
        unk_token_id: None,
        pad_token_id: Some(261),
        add_bos: false,
        add_eos: true,
    })
    .to_kv_entries()
    {
        kv.insert(k, v);
    }
    kv.insert("text.vocab_size".to_string(), GeruKvValue::U32(vocab_size as u32));
    kv.insert(
        geru_rt::format::keys::GERU_LAYOUT.to_string(),
        GeruKvValue::String(LAYOUT_GROUP128_STRICT.to_string()),
    );
    let (layers_vram_bytes, max_layer_vram_bytes) =
        plan_layers_region_vram_stats(&plans, 4096).unwrap();
    for (k, v) in (GpuModalitySpec {
        min_payload_align: 4096,
        min_scale_align: 32,
        layers_vram_bytes,
        max_layer_vram_bytes,
        panel_encoding: "gpu_tc_i8_row+gpu_tc_i8_group128_twin".to_string(),
    })
    .to_kv_entries()
    {
        kv.insert(k, v);
    }

    let mut writer = GeruStreamingWriter::begin(
        path,
        FLAG_TEXT_BACKBONE | FLAG_LAYER_GROUPED_4K | FLAG_GPU_DMA_READY,
        MODALITY_TEXT,
        [0xAA; 32],
        &kv,
        &plans,
    )
    .unwrap();
    for (name, data) in payloads {
        writer.write_next_tensor(&name, &data).unwrap();
    }
    writer.finish().unwrap();
}

// Test 1: Cross-Platform Bit-Exact Synthetic Generator Golden Digests

#[test]
fn test_synthetic_generators_cross_platform_digest() {
    let biased = gen_biased_normal(0xDEAD_BEEF_CAFE_0001, 2048, 0.25, 0.8);
    let qwen3 = gen_sota_outlier_matrix(
        0xDEAD_BEEF_CAFE_0002,
        17,
        256,
        SotaOutlierProfile::qwen3_activations(),
    );
    let harrier = gen_sota_outlier_matrix(
        0xDEAD_BEEF_CAFE_0003,
        32,
        128,
        SotaOutlierProfile::harrier_weights(),
    );
    let peaked = gen_sota_outlier_matrix(
        0xDEAD_BEEF_CAFE_0004,
        8,
        65,
        SotaOutlierProfile::peaked_attention_logits(),
    );
    let sat_i8 = gen_adversarial_saturation_i8(0xDEAD_BEEF_CAFE_0005, 1024);
    let extremes = gen_adversarial_f32_extremes(0xDEAD_BEEF_CAFE_0006, 512);

    let d_biased = fnv1a_f32_slice(&biased);
    let d_qwen3 = fnv1a_f32_slice(&qwen3);
    let d_harrier = fnv1a_f32_slice(&harrier);
    let d_peaked = fnv1a_f32_slice(&peaked);
    let d_sat_i8 = fnv1a_i8_slice(&sat_i8);
    let d_extremes = fnv1a_f32_slice(&extremes);

    assert_eq!(d_biased, 0x8d42_a686_6b3d_6aba, "d_biased=0x{d_biased:016x}");
    assert_eq!(d_qwen3, 0x9afa_dc62_b313_0f85, "d_qwen3=0x{d_qwen3:016x}");
    assert_eq!(d_harrier, 0x1b38_0d62_0ed7_4063, "d_harrier=0x{d_harrier:016x}");
    assert_eq!(d_peaked, 0x555d_ba2e_6d6e_6b46, "d_peaked=0x{d_peaked:016x}");
    assert_eq!(d_sat_i8, 0xbfd0_2f42_de51_45d8, "d_sat_i8=0x{d_sat_i8:016x}");
    assert_eq!(d_extremes, 0x08dd_63c7_5899_dbba, "d_extremes=0x{d_extremes:016x}");
}

// Test 2: PARITY_REQUIRE_TIERS Enforcement Unit Checks

#[test]
fn test_parity_require_tiers_enforcement() {
    let cpu_domain: Vec<&str> = CpuIsaTier::ALL.iter().map(|t| t.as_tag()).collect();
    let gpu_domain: Vec<&str> = GpuBackendTier::ALL.iter().map(|t| t.as_tag()).collect();

    // Passes when required tiers in domain ran; ignores tiers from the other domain (after validating).
    assert!(check_required_tiers("scalar,avx2,cuda", &cpu_domain, &["scalar", "avx2"]).is_ok());
    assert!(check_required_tiers("scalar,avx2,cuda", &gpu_domain, &["cuda", "vulkan"]).is_ok());
    assert!(check_required_tiers("", &cpu_domain, &["scalar"]).is_ok());

    // Fails loudly when a required tier in domain was skipped / missing.
    let err_missing = check_required_tiers("scalar,avx512vnni", &cpu_domain, &["scalar", "avx2"])
        .expect_err("missing avx512vnni must fail");
    assert!(err_missing.contains("avx512vnni"), "err={err_missing}");

    let err_gpu_missing = check_required_tiers("cuda,vulkan", &gpu_domain, &["cuda"])
        .expect_err("missing vulkan must fail");
    assert!(err_gpu_missing.contains("vulkan"), "err={err_gpu_missing}");

    // Fails loudly on unknown / typo tags regardless of domain.
    let err_typo = check_required_tiers("avx512vni", &gpu_domain, &["cuda", "vulkan"])
        .expect_err("typo tag must fail");
    assert!(err_typo.contains("Unknown"), "err={err_typo}");
}

// Test 3: CPU ISA Conformance Across All Operators & Tiers

#[test]
fn test_cpu_isa_conformance_all_operators() {
    let _env_lock = BACKEND_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let mut executed: Vec<&'static str> = Vec::new();
    let mut skipped: Vec<&'static str> = Vec::new();

    // Shared test matrices
    let in_dim = 256usize;
    let out_dim = 32usize;
    let n_blocks = in_dim / 32;
    let k_groups = in_dim / 128;

    let sat_w_i8 = gen_adversarial_saturation_i8(0x1111_0001, out_dim * in_dim);
    let sat_scales: Vec<f32> = (0..out_dim).map(|r| 0.015 + 0.002 * (r as f32)).collect();
    let bw_sat_row = build_unified_weights_from_i8(sat_w_i8.clone(), sat_scales.clone(), in_dim, out_dim, false);
    let bw_sat_g128 = build_unified_weights_from_i8(sat_w_i8, sat_scales, in_dim, out_dim, true);

    let sat_x_i8 = gen_adversarial_saturation_i8(0x1111_0002, 8 * in_dim);
    let sat_x_u8: Vec<u8> = sat_x_i8.iter().map(|&v| (v as u8) ^ 0x80).collect();
    let sat_x_s8: Vec<u8> = sat_x_i8.iter().map(|&v| v as u8).collect();
    let sat_dx8: [f32; 8] = std::array::from_fn(|t| 0.019 + 0.003 * (t as f32));
    #[cfg(target_arch = "x86_64")]
    let sat_xp_u8 = pack_u8_pairs(&sat_x_i8, 8, in_dim);
    let sat_dx_g128: Vec<f32> = (0..8 * k_groups)
        .map(|i| 0.013 + 0.002 * ((i % 7) as f32))
        .collect();
    #[cfg(target_arch = "x86_64")]
    let sat_xp_g128 = pack_g128_pairs(&sat_x_i8, &sat_dx_g128, 8, in_dim);

    let ref_sat_row = scalar_ref_i8_row_matmul(
        &bw_sat_row.q_i8,
        &bw_sat_row.row_scales,
        &sat_x_i8,
        &sat_dx8,
        8,
        out_dim,
        in_dim,
    );
    let ref_sat_g128 = scalar_ref_i8_g128_matmul(
        &bw_sat_g128.q_i8,
        &bw_sat_g128.row_scales,
        &sat_x_i8,
        &sat_dx_g128,
        8,
        out_dim,
        in_dim,
    );

    let fwht_in = gen_sota_outlier_matrix(
        0x2222_0001,
        17,
        256,
        SotaOutlierProfile::qwen3_activations(),
    );
    let mut fwht_ref = fwht_in.clone();
    for row in fwht_ref.chunks_exact_mut(128) {
        let mut blk = [0.0f64; 128];
        for (d, &s) in blk.iter_mut().zip(row.iter()) {
            *d = f64::from(s);
        }
        fwht_128_f64_in_place(&mut blk);
        for (d, &s) in row.iter_mut().zip(blk.iter()) {
            *d = s as f32;
        }
    }

    // Exhaustive tier loop
    for &tier in CpuIsaTier::ALL {
        match tier {
            CpuIsaTier::Scalar => {
                // Scalar 4r*1t Row & G128 against portable i64 hub
                for sub_t in 0..4usize {
                    let r0 = sub_t * 4;
                    let body = unsafe { bw_sat_row.weights.tile_body_ptr(0).add(sub_t * 128) };
                    let sc4 = bw_sat_row.weights.tile_row_scales_4(0, sub_t);
                    let sm4 = bw_sat_row.weights.row_sums_4(r0);
                    for t in 0..8usize {
                        let got_s8 = unsafe {
                            vec_dot_unified_i8_row_4r_1t_scalar(
                                body,
                                sc4,
                                sm4,
                                &sat_x_s8[t * in_dim..(t + 1) * in_dim],
                                sat_dx8[t],
                                n_blocks,
                                false,
                            )
                        };
                        let got_u8 = unsafe {
                            vec_dot_unified_i8_row_4r_1t_scalar(
                                body,
                                sc4,
                                sm4,
                                &sat_x_u8[t * in_dim..(t + 1) * in_dim],
                                sat_dx8[t],
                                n_blocks,
                                true,
                            )
                        };
                        let exp = &ref_sat_row[t * out_dim + r0..t * out_dim + r0 + 4];
                        assert_parity("scalar_row_1t_s8", &got_s8, exp, PrecisionProfile::Int8SameMath { k: in_dim });
                        assert_parity("scalar_row_1t_u8", &got_u8, exp, PrecisionProfile::Int8SameMath { k: in_dim });
                    }
                }
                let gs_all = bw_sat_g128.weights.group_sums_i16().unwrap();
                for sub_t in 0..4usize {
                    let r0 = sub_t * 4;
                    let body = unsafe { bw_sat_g128.weights.tile_body_ptr(0).add(sub_t * 128) };
                    let sc4 = bw_sat_g128.weights.tile_row_scales_4(0, sub_t);
                    let gs0 = &gs_all[r0 * k_groups..(r0 + 1) * k_groups];
                    let gs1 = &gs_all[(r0 + 1) * k_groups..(r0 + 2) * k_groups];
                    let gs2 = &gs_all[(r0 + 2) * k_groups..(r0 + 3) * k_groups];
                    let gs3 = &gs_all[(r0 + 3) * k_groups..(r0 + 4) * k_groups];
                    for t in 0..8usize {
                        let got = unsafe {
                            vec_dot_unified_i8_g128_4r_1t_scalar(
                                body,
                                sc4,
                                gs0,
                                gs1,
                                gs2,
                                gs3,
                                &sat_x_s8[t * in_dim..(t + 1) * in_dim],
                                &sat_dx_g128[t * k_groups..(t + 1) * k_groups],
                                k_groups,
                                false,
                            )
                        };
                        let exp = &ref_sat_g128[t * out_dim + r0..t * out_dim + r0 + 4];
                        assert_parity("scalar_g128_1t", &got, exp, PrecisionProfile::Int8SameMath { k: in_dim });
                    }
                }
                executed.push(tier.as_tag());
            }
            CpuIsaTier::Avx2 => {
                if !tier.is_supported_on_host() {
                    skipped.push(tier.as_tag());
                    continue;
                }
                #[cfg(target_arch = "x86_64")]
                {
                    use geru_rt::kernels::{
                        fwht_128_block_avx2, gemm_ukernel_unified_i8_g128_4r_2t_avx2,
                        gemm_ukernel_unified_i8_g128_4r_3t_avx2,
                        gemm_ukernel_unified_i8_row_4r_2t_avx2,
                        gemm_ukernel_unified_i8_row_4r_3t_avx2, vec_dot_unified_i8_g128_4r_1t_avx2,
                        vec_dot_unified_i8_row_4r_1t_avx2,
                    };
                    for sub_t in 0..4usize {
                        let r0 = sub_t * 4;
                        let body = unsafe { bw_sat_row.weights.tile_body_ptr(0).add(sub_t * 128) };
                        let sc4 = bw_sat_row.weights.tile_row_scales_4(0, sub_t);
                        let g1 = unsafe {
                            vec_dot_unified_i8_row_4r_1t_avx2(body, sc4, &sat_x_s8[0..in_dim], sat_dx8[0], n_blocks)
                        };
                        assert_parity("avx2_row_1t", &g1, &ref_sat_row[r0..r0 + 4], PrecisionProfile::Int8SameMath { k: in_dim });

                        let g2 = unsafe {
                            gemm_ukernel_unified_i8_row_4r_2t_avx2(
                                body, sc4, &sat_x_s8[0..in_dim], &sat_x_s8[in_dim..2 * in_dim],
                                sat_dx8[0], sat_dx8[1], n_blocks,
                            )
                        };
                        for t in 0..2usize {
                            let col = [g2[0][t], g2[1][t], g2[2][t], g2[3][t]];
                            assert_parity("avx2_row_2t", &col, &ref_sat_row[t * out_dim + r0..t * out_dim + r0 + 4], PrecisionProfile::Int8SameMath { k: in_dim });
                        }

                        let g3 = unsafe {
                            gemm_ukernel_unified_i8_row_4r_3t_avx2(
                                body, sc4, &sat_x_s8[0..in_dim], &sat_x_s8[in_dim..2 * in_dim],
                                &sat_x_s8[2 * in_dim..3 * in_dim], sat_dx8[0], sat_dx8[1], sat_dx8[2], n_blocks,
                            )
                        };
                        for t in 0..3usize {
                            let col = [g3[0][t], g3[1][t], g3[2][t], g3[3][t]];
                            assert_parity("avx2_row_3t", &col, &ref_sat_row[t * out_dim + r0..t * out_dim + r0 + 4], PrecisionProfile::Int8SameMath { k: in_dim });
                        }

                        let gbody = unsafe { bw_sat_g128.weights.tile_body_ptr(0).add(sub_t * 128) };
                        let gsc4 = bw_sat_g128.weights.tile_row_scales_4(0, sub_t);
                        let gg1 = unsafe {
                            vec_dot_unified_i8_g128_4r_1t_avx2(
                                gbody, gsc4, &sat_x_s8[0..in_dim], &sat_dx_g128[0..k_groups], k_groups,
                            )
                        };
                        assert_parity("avx2_g128_1t", &gg1, &ref_sat_g128[r0..r0 + 4], PrecisionProfile::Int8SameMath { k: in_dim });

                        let gg2 = unsafe {
                            gemm_ukernel_unified_i8_g128_4r_2t_avx2(
                                gbody, gsc4, &sat_x_s8[0..in_dim], &sat_x_s8[in_dim..2 * in_dim],
                                &sat_dx_g128[0..k_groups], &sat_dx_g128[k_groups..2 * k_groups], k_groups,
                            )
                        };
                        for t in 0..2usize {
                            let col = [gg2[0][t], gg2[1][t], gg2[2][t], gg2[3][t]];
                            assert_parity("avx2_g128_2t", &col, &ref_sat_g128[t * out_dim + r0..t * out_dim + r0 + 4], PrecisionProfile::Int8SameMath { k: in_dim });
                        }

                        let gg3 = unsafe {
                            gemm_ukernel_unified_i8_g128_4r_3t_avx2(
                                gbody, gsc4, &sat_x_s8[0..in_dim], &sat_x_s8[in_dim..2 * in_dim],
                                &sat_x_s8[2 * in_dim..3 * in_dim],
                                &sat_dx_g128[0..k_groups], &sat_dx_g128[k_groups..2 * k_groups],
                                &sat_dx_g128[2 * k_groups..3 * k_groups], k_groups,
                            )
                        };
                        for t in 0..3usize {
                            let col = [gg3[0][t], gg3[1][t], gg3[2][t], gg3[3][t]];
                            assert_parity("avx2_g128_3t", &col, &ref_sat_g128[t * out_dim + r0..t * out_dim + r0 + 4], PrecisionProfile::Int8SameMath { k: in_dim });
                        }
                    }

                    let mut fwht_avx2 = fwht_in.clone();
                    for blk in fwht_avx2.chunks_exact_mut(128) {
                        unsafe { fwht_128_block_avx2(blk.as_mut_ptr()) };
                    }
                    assert_parity("fwht_128_avx2", &fwht_avx2, &fwht_ref, PrecisionProfile::Fp32Reordered { k: 128 });
                }
                executed.push(tier.as_tag());
            }
            CpuIsaTier::AvxVnni => {
                if !tier.is_supported_on_host() {
                    skipped.push(tier.as_tag());
                    continue;
                }
                #[cfg(target_arch = "x86_64")]
                {
                    use geru_rt::kernels::{
                        gemm_ukernel_unified_i8_g128_4r_2t_avxvnni,
                        gemm_ukernel_unified_i8_row_4r_2t_avxvnni,
                        vec_dot_unified_i8_g128_4r_1t_avxvnni,
                        vec_dot_unified_i8_row_4r_1t_avxvnni,
                    };
                    let gs_all = bw_sat_g128.weights.group_sums_i16().unwrap();
                    for sub_t in 0..4usize {
                        let r0 = sub_t * 4;
                        let body = unsafe { bw_sat_row.weights.tile_body_ptr(0).add(sub_t * 128) };
                        let sc4 = bw_sat_row.weights.tile_row_scales_4(0, sub_t);
                        let sm4 = bw_sat_row.weights.row_sums_4(r0);
                        let v1 = unsafe {
                            vec_dot_unified_i8_row_4r_1t_avxvnni(
                                body, sc4, sm4, &sat_x_u8[0..in_dim], sat_dx8[0], n_blocks,
                            )
                        };
                        assert_parity("avxvnni_row_1t", &v1, &ref_sat_row[r0..r0 + 4], PrecisionProfile::Int8SameMath { k: in_dim });

                        let v2 = unsafe {
                            gemm_ukernel_unified_i8_row_4r_2t_avxvnni(
                                body, sc4, sm4, &sat_x_u8[0..in_dim], &sat_x_u8[in_dim..2 * in_dim],
                                sat_dx8[0], sat_dx8[1], n_blocks,
                            )
                        };
                        for t in 0..2usize {
                            let col = [v2[0][t], v2[1][t], v2[2][t], v2[3][t]];
                            assert_parity("avxvnni_row_2t", &col, &ref_sat_row[t * out_dim + r0..t * out_dim + r0 + 4], PrecisionProfile::Int8SameMath { k: in_dim });
                        }

                        let gbody = unsafe { bw_sat_g128.weights.tile_body_ptr(0).add(sub_t * 128) };
                        let gsc4 = bw_sat_g128.weights.tile_row_scales_4(0, sub_t);
                        let gs0 = &gs_all[r0 * k_groups..(r0 + 1) * k_groups];
                        let gs1 = &gs_all[(r0 + 1) * k_groups..(r0 + 2) * k_groups];
                        let gs2 = &gs_all[(r0 + 2) * k_groups..(r0 + 3) * k_groups];
                        let gs3 = &gs_all[(r0 + 3) * k_groups..(r0 + 4) * k_groups];

                        let vg1 = unsafe {
                            vec_dot_unified_i8_g128_4r_1t_avxvnni(
                                gbody, gsc4, gs0, gs1, gs2, gs3,
                                &sat_x_u8[0..in_dim], &sat_dx_g128[0..k_groups], k_groups,
                            )
                        };
                        assert_parity("avxvnni_g128_1t", &vg1, &ref_sat_g128[r0..r0 + 4], PrecisionProfile::Int8SameMath { k: in_dim });

                        let vg2 = unsafe {
                            gemm_ukernel_unified_i8_g128_4r_2t_avxvnni(
                                gbody, gsc4, gs0, gs1, gs2, gs3,
                                &sat_x_u8[0..in_dim], &sat_x_u8[in_dim..2 * in_dim],
                                &sat_dx_g128[0..k_groups], &sat_dx_g128[k_groups..2 * k_groups], k_groups,
                            )
                        };
                        for t in 0..2usize {
                            let col = [vg2[0][t], vg2[1][t], vg2[2][t], vg2[3][t]];
                            assert_parity("avxvnni_g128_2t", &col, &ref_sat_g128[t * out_dim + r0..t * out_dim + r0 + 4], PrecisionProfile::Int8SameMath { k: in_dim });
                        }
                    }
                }
                executed.push(tier.as_tag());
            }
            CpuIsaTier::Avx512Vnni => {
                if !tier.is_supported_on_host() {
                    skipped.push(tier.as_tag());
                    continue;
                }
                #[cfg(target_arch = "x86_64")]
                {
                    use geru_rt::kernels::{
                        fwht_128_block_avx512, gemm_ukernel_unified_i8_g128_4r_8t_vnni512,
                        gemm_ukernel_unified_i8_row_4r_8t_vnni512,
                        vec_dot_unified_i8_g128_4r_1t_vnni512,
                        vec_dot_unified_i8_row_4r_1t_vnni512,
                    };
                    let gs_all = bw_sat_g128.weights.group_sums_i16().unwrap();
                    for sub_t in 0..4usize {
                        let r0 = sub_t * 4;
                        let body = unsafe { bw_sat_row.weights.tile_body_ptr(0).add(sub_t * 128) };
                        let sc4 = bw_sat_row.weights.tile_row_scales_4(0, sub_t);
                        let sm4 = bw_sat_row.weights.row_sums_4(r0);
                        let v1 = unsafe {
                            vec_dot_unified_i8_row_4r_1t_vnni512(
                                body, sc4, sm4, &sat_x_u8[0..in_dim], sat_dx8[0], n_blocks,
                            )
                        };
                        assert_parity("vnni512_row_1t", &v1, &ref_sat_row[r0..r0 + 4], PrecisionProfile::Int8SameMath { k: in_dim });

                        let v8 = unsafe {
                            gemm_ukernel_unified_i8_row_4r_8t_vnni512(
                                body, sc4, sm4,
                                &sat_xp_u8[0..n_blocks],
                                &sat_xp_u8[n_blocks..2 * n_blocks],
                                &sat_xp_u8[2 * n_blocks..3 * n_blocks],
                                &sat_xp_u8[3 * n_blocks..4 * n_blocks],
                                &sat_dx8, n_blocks, 0,
                            )
                        };
                        for t in 0..8usize {
                            let col = [v8[0][t], v8[1][t], v8[2][t], v8[3][t]];
                            assert_parity("vnni512_row_8t", &col, &ref_sat_row[t * out_dim + r0..t * out_dim + r0 + 4], PrecisionProfile::Int8SameMath { k: in_dim });
                        }

                        let gbody = unsafe { bw_sat_g128.weights.tile_body_ptr(0).add(sub_t * 128) };
                        let gsc4 = bw_sat_g128.weights.tile_row_scales_4(0, sub_t);
                        let gs0 = &gs_all[r0 * k_groups..(r0 + 1) * k_groups];
                        let gs1 = &gs_all[(r0 + 1) * k_groups..(r0 + 2) * k_groups];
                        let gs2 = &gs_all[(r0 + 2) * k_groups..(r0 + 3) * k_groups];
                        let gs3 = &gs_all[(r0 + 3) * k_groups..(r0 + 4) * k_groups];

                        let vg1 = unsafe {
                            vec_dot_unified_i8_g128_4r_1t_vnni512(
                                gbody, gsc4, gs0, gs1, gs2, gs3,
                                &sat_x_u8[0..in_dim], &sat_dx_g128[0..k_groups], k_groups,
                            )
                        };
                        assert_parity("vnni512_g128_1t", &vg1, &ref_sat_g128[r0..r0 + 4], PrecisionProfile::Int8SameMath { k: in_dim });

                        let vg8 = unsafe {
                            gemm_ukernel_unified_i8_g128_4r_8t_vnni512(
                                gbody, gsc4, gs0, gs1, gs2, gs3,
                                &sat_xp_g128[0..k_groups],
                                &sat_xp_g128[k_groups..2 * k_groups],
                                &sat_xp_g128[2 * k_groups..3 * k_groups],
                                &sat_xp_g128[3 * k_groups..4 * k_groups],
                                k_groups, 0,
                            )
                        };
                        for t in 0..8usize {
                            let col = [vg8[0][t], vg8[1][t], vg8[2][t], vg8[3][t]];
                            assert_parity("vnni512_g128_8t", &col, &ref_sat_g128[t * out_dim + r0..t * out_dim + r0 + 4], PrecisionProfile::Int8SameMath { k: in_dim });
                        }
                    }

                    let mut fwht_512 = fwht_in.clone();
                    for blk in fwht_512.chunks_exact_mut(128) {
                        unsafe { fwht_128_block_avx512(blk.as_mut_ptr()) };
                    }
                    assert_parity("fwht_128_avx512", &fwht_512, &fwht_ref, PrecisionProfile::Fp32Reordered { k: 128 });
                }
                executed.push(tier.as_tag());
            }
            CpuIsaTier::Neon | CpuIsaTier::NeonDotProd | CpuIsaTier::NeonI8mm => {
                // Dedicated ARM64 NEON/dotprod/i8mm kernels not yet present; record as skipped.
                skipped.push(tier.as_tag());
            }
        }
    }

    // Anti-silent-fallback dispatch introspection checks
    let expected_unified_row_u8 = if cfg!(target_arch = "x86_64") && has_avx512vnni_vl() {
        "avx512vnni"
    } else if cfg!(target_arch = "x86_64") && has_avxvnni() && has_avx2() {
        "avxvnni"
    } else {
        "scalar"
    };
    let expected_unified_g128_u8 =
        if cfg!(target_arch = "x86_64") && has_avx512vnni_vl() && has_fma() {
            "avx512vnni"
        } else if cfg!(target_arch = "x86_64") && has_avxvnni() && has_avx2() {
            "avxvnni"
        } else {
            "scalar"
        };
    let expected_unified_s8 = if cfg!(target_arch = "x86_64") && has_avx2() {
        "avx2"
    } else {
        "scalar"
    };
    assert_eq!(resolved_unified_i8_isa_tag(true), expected_unified_row_u8);
    assert_eq!(resolved_unified_i8_isa_tag(false), expected_unified_s8);
    assert_eq!(resolved_unified_i8_g128_isa_tag(true), expected_unified_g128_u8);
    assert_eq!(resolved_unified_i8_g128_isa_tag(false), expected_unified_s8);

    let expected_gelu = if cfg!(target_arch = "x86_64") && has_avx512f() && has_fma() {
        "avx512"
    } else if cfg!(target_arch = "x86_64") && has_avx2() && has_fma() {
        "avx2"
    } else {
        "scalar"
    };
    assert_eq!(resolved_gelu_isa_tag(), expected_gelu);

    // Full Dispatcher Conformance Across Boundary Shapes & 4 Synthetic Families

    // A. UnifiedI8Row & UnifiedI8G128 full dispatchers across BOUNDARY_SEQ_LENS
    let w_row_sota = build_unified_weights_from_f32(
        gen_sota_outlier_matrix(0x3333_0001, out_dim, in_dim, SotaOutlierProfile::harrier_weights()),
        in_dim,
        out_dim,
        false,
    );
    let w_g128_sota = build_unified_weights_from_f32(
        gen_sota_outlier_matrix(0x3333_0004, out_dim, in_dim, SotaOutlierProfile::harrier_weights()),
        in_dim,
        out_dim,
        true,
    );
    // W_down for SwiGLU: in_dim = 128 (out_dim of gate/up = 128 -> let's build d_ffn = 128!)
    let d_ffn_sw = 128usize;
    let w_gate_sw = build_unified_weights_from_f32(
        gen_sota_outlier_matrix(0x3333_0012, d_ffn_sw, in_dim, SotaOutlierProfile::harrier_weights()),
        in_dim,
        d_ffn_sw,
        false,
    );
    let w_up_sw = build_unified_weights_from_f32(
        gen_sota_outlier_matrix(0x3333_0013, d_ffn_sw, in_dim, SotaOutlierProfile::harrier_weights()),
        in_dim,
        d_ffn_sw,
        false,
    );
    let w_down_sw = build_unified_weights_from_f32(
        gen_sota_outlier_matrix(0x3333_0014, in_dim, d_ffn_sw, SotaOutlierProfile::harrier_weights()),
        d_ffn_sw,
        in_dim,
        true,
    );

    let mut scratch = UnifiedActScratch::default();
    for &seq_len in BOUNDARY_SEQ_LENS {
        let x_biased = gen_biased_normal(0x4444_0000 + seq_len as u64, seq_len * in_dim, 0.25, 0.8);
        let x_qwen3 = gen_sota_outlier_matrix(
            0x4445_0000 + seq_len as u64,
            seq_len,
            in_dim,
            SotaOutlierProfile::qwen3_activations(),
        );

        // 1. matmul_unified_i8_row (quantized x -> same-math scalar i64 ref)
        fused_fwht128_quantize_unified_row(&x_biased, false, &mut scratch, seq_len, in_dim, 4).unwrap();
        let mut out_row = vec![0.0f32; seq_len * out_dim];
        matmul_unified_i8_row(&w_row_sota.weights, &scratch, seq_len, &mut out_row, None, false, None, 4).unwrap();
        let (xq_ext, xs_ext) = extract_scratch_row_i8(&scratch, seq_len, in_dim);
        let ref_row = scalar_ref_i8_row_matmul(&w_row_sota.q_i8, &w_row_sota.row_scales, &xq_ext, &xs_ext, seq_len, out_dim, in_dim);
        assert_parity(
            &format!("matmul_unified_i8_row_seq_{seq_len}"),
            &out_row,
            &ref_row,
            PrecisionProfile::Int8SameMath { k: in_dim },
        );

        // 2. matmul_unified_i8_from_f32 on Group128I16 under SOTA outliers + non-zero mean
        let mut out_g128 = vec![0.0f32; seq_len * out_dim];
        matmul_unified_i8_from_f32(&w_g128_sota.weights, &x_qwen3, seq_len, &mut scratch, &mut out_g128, None, false, None, 4).unwrap();
        let (gxq, gxs) = extract_scratch_g128_i8(&scratch, seq_len, in_dim);
        let ref_g128_i8 = scalar_ref_i8_g128_matmul(&w_g128_sota.q_i8, &w_g128_sota.row_scales, &gxq, &gxs, seq_len, out_dim, in_dim);
        assert_parity(
            &format!("matmul_g128_from_f32_same_math_seq_{seq_len}"),
            &out_g128,
            &ref_g128_i8,
            PrecisionProfile::Int8SameMath { k: in_dim },
        );
        let ref_g128_fp64 = scalar_ref_f64_matmul(&w_g128_sota.f32_raw, &x_qwen3, seq_len, out_dim, in_dim);
        assert_parity(
            &format!("matmul_g128_from_f32_vs_fp64_seq_{seq_len}"),
            &out_g128,
            &ref_g128_fp64,
            PrecisionProfile::QuantizedVsFp32 {
                max_rel_l2: 0.02,
                min_cos: 0.9995,
                atol: 1.5,
                rtol: 0.02,
            },
        );

        // 3. matmul_fused_swiglu_fwht128_unified_g128 + W_down under SOTA outliers
        fused_fwht128_quantize_unified_row(&x_qwen3, true, &mut scratch, seq_len, in_dim, 4).unwrap();
        let (in_xq, in_xs) = extract_scratch_row_i8(&scratch, seq_len, in_dim);
        matmul_fused_swiglu_fwht128_unified_g128(&w_gate_sw.weights, &w_up_sw.weights, &mut scratch, seq_len, true, 4).unwrap();
        let (mid_xq, mid_xs) = extract_scratch_g128_i8(&scratch, seq_len, d_ffn_sw);
        let mut out_down = vec![0.0f32; seq_len * in_dim];
        matmul_unified_i8_g128_residual_accum(&w_down_sw.weights, &scratch, seq_len, &mut out_down, None, false, None, 4).unwrap();

        let ref_down_same_math = scalar_ref_i8_g128_matmul(&w_down_sw.q_i8, &w_down_sw.row_scales, &mid_xq, &mid_xs, seq_len, in_dim, d_ffn_sw);
        assert_parity(
            &format!("fused_swiglu_wdown_same_math_seq_{seq_len}"),
            &out_down,
            &ref_down_same_math,
            PrecisionProfile::Int8SameMath { k: d_ffn_sw },
        );

        // Scalar SwiGLU+FWHT128 from exact quantized input (for QuantizedVsFp32 verification of SwiGLU + FWHT + g128 quant)
        let ref_gate = scalar_ref_i8_row_matmul(&w_gate_sw.q_i8, &w_gate_sw.row_scales, &in_xq, &in_xs, seq_len, d_ffn_sw, in_dim);
        let ref_up = scalar_ref_i8_row_matmul(&w_up_sw.q_i8, &w_up_sw.row_scales, &in_xq, &in_xs, seq_len, d_ffn_sw, in_dim);
        let mut ref_act_fwht = vec![0.0f32; seq_len * d_ffn_sw];
        for p in 0..seq_len {
            let mut blk = [0.0f64; 128];
            for r in 0..d_ffn_sw {
                let g = f64::from(ref_gate[p * d_ffn_sw + r]);
                let u = f64::from(ref_up[p * d_ffn_sw + r]);
                blk[r] = (g / (1.0 + (-g).exp())) * u;
            }
            fwht_128_f64_in_place(&mut blk);
            for r in 0..d_ffn_sw {
                ref_act_fwht[p * d_ffn_sw + r] = blk[r] as f32;
            }
        }
        let ref_down_fp = scalar_ref_f64_matmul(&w_down_sw.f32_quantized, &ref_act_fwht, seq_len, in_dim, d_ffn_sw);
        let ref_rms = ((ref_down_fp.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>()
            / (ref_down_fp.len() as f64))
            .sqrt()) as f32;
        assert_parity(
            &format!("fused_swiglu_wdown_vs_fp64_seq_{seq_len}"),
            &out_down,
            &ref_down_fp,
            PrecisionProfile::QuantizedVsFp32 {
                max_rel_l2: 0.015,
                min_cos: 0.9998,
                atol: (0.12 * ref_rms).max(0.5),
                rtol: 0.05,
            },
        );
    }

    // B. FWHT-128 parallel rows
    let mut fwht_par = fwht_in.clone();
    fwht_128_f32_rows_in_place_parallel(&mut fwht_par, 256, 4);
    assert_parity("fwht_128_parallel", &fwht_par, &fwht_ref, PrecisionProfile::Fp32Reordered { k: 128 });

    // C. RMSNorm & ResidualAdd+RMSNorm across BOUNDARY_RMS_DIMS
    for &d in BOUNDARY_RMS_DIMS {
        let expected_rms_isa = if cfg!(target_arch = "x86_64")
            && has_avx512f()
            && has_avx2()
            && has_fma()
            && d >= 16
        {
            "avx512"
        } else if cfg!(target_arch = "x86_64") && has_avx2() && has_fma() && d >= 8 {
            "avx2"
        } else {
            "scalar"
        };
        assert_eq!(resolved_rmsnorm_isa_tag(d), expected_rms_isa, "rmsnorm isa tag at d={d}");

        let gamma = gen_biased_normal(0x5555_0000 + d as u64, d, 1.0, 0.2);
        let x_norm_in = gen_sota_outlier_matrix(0x5556_0000 + d as u64, 1, d, SotaOutlierProfile::qwen3_activations());
        let x_ext_in = gen_adversarial_f32_extremes(0x5557_0000 + d as u64, d);
        let delta = gen_biased_normal(0x5558_0000 + d as u64, d, -0.1, 0.5);

        for (tag, x_in) in [("qwen3", &x_norm_in), ("extremes", &x_ext_in)] {
            let mut out_rms = vec![0.0f32; d];
            fused_rmsnorm(x_in, &gamma, 1e-6, &mut out_rms);
            let ref_rms = scalar_ref_rmsnorm(x_in, &gamma, 1e-6);
            assert_parity(&format!("fused_rmsnorm_{tag}_d{d}"), &out_rms, &ref_rms, PrecisionProfile::Fp32Reordered { k: d });

            let mut h_got = x_in.clone();
            let mut out_res = vec![0.0f32; d];
            fused_residual_add_rmsnorm(&mut h_got, &delta, &gamma, 1e-6, &mut out_res);
            let h_ref: Vec<f32> = x_in.iter().zip(delta.iter()).map(|(&a, &b)| a + b).collect();
            let ref_res = scalar_ref_rmsnorm(&h_ref, &gamma, 1e-6);
            assert_parity(&format!("fused_res_add_h_{tag}_d{d}"), &h_got, &h_ref, PrecisionProfile::Fp32Reordered { k: d });
            assert_parity(&format!("fused_res_add_rmsnorm_{tag}_d{d}"), &out_res, &ref_res, PrecisionProfile::Fp32Reordered { k: d });
        }
    }

    // D. GeLU (single & parallel, tanh_approx = false & true)
    let gelu_biased = gen_biased_normal(0x6666_0001, 257, 0.25, 1.5);
    let gelu_qwen3 = gen_sota_outlier_matrix(0x6666_0002, 1, 257, SotaOutlierProfile::qwen3_activations());
    let gelu_extremes = gen_adversarial_f32_extremes(0x6666_0003, 257);
    let gelu_large_par = gen_biased_normal(0x6666_0004, 33_024, 0.1, 2.0);
    for tanh_approx in [false, true] {
        for (tag, src) in [
            ("biased", &gelu_biased),
            ("qwen3", &gelu_qwen3),
            ("extremes", &gelu_extremes),
        ] {
            let mut got = src.clone();
            in_place_gelu_f32(&mut got, tanh_approx);
            let ref_v: Vec<f32> = src.iter().map(|&v| scalar_ref_gelu_f64(v, tanh_approx)).collect();
            assert_parity(
                &format!("in_place_gelu_{tag}_tanh_{tanh_approx}"),
                &got,
                &ref_v,
                PrecisionProfile::FastTranscendental {
                    atol: 2e-5,
                    rtol: 2e-4,
                    max_rel_l2: 2e-5,
                    min_cos: 0.999999,
                },
            );
        }
        let mut got_par = gelu_large_par.clone();
        in_place_gelu_f32_parallel(&mut got_par, tanh_approx, 4).unwrap();
        let ref_par: Vec<f32> = gelu_large_par.iter().map(|&v| scalar_ref_gelu_f64(v, tanh_approx)).collect();
        assert_parity(
            &format!("in_place_gelu_parallel_tanh_{tanh_approx}"),
            &got_par,
            &ref_par,
            PrecisionProfile::FastTranscendental {
                atol: 2e-5,
                rtol: 2e-4,
                max_rel_l2: 2e-5,
                min_cos: 0.999999,
            },
        );
    }

    // E. Online Softmax & GQA Attention under peaked sink (+28) logits & all 3 masks
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 64usize;
    for &seq_len in &[1usize, 2, 7, 17, 33, 65] {
        let mut q_buf = gen_biased_normal(0x7777_0000 + seq_len as u64, seq_len * n_heads * head_dim, 0.1, 0.25);
        let mut k_cache = gen_sota_outlier_matrix(
            0x7778_0000 + seq_len as u64,
            seq_len,
            n_kv_heads * head_dim,
            SotaOutlierProfile::peaked_attention_logits(),
        );
        let v_cache = gen_sota_outlier_matrix(
            0x7779_0000 + seq_len as u64,
            seq_len,
            n_kv_heads * head_dim,
            SotaOutlierProfile::qwen3_activations(),
        );
        // Align sink token (pos 0) & secondary peak so score at t=0 is ~+28 above baseline
        for p in 0..seq_len {
            for h in 0..n_heads {
                q_buf[p * n_heads * head_dim + h * head_dim] = 8.0;
            }
        }
        for kv_h in 0..n_kv_heads {
            k_cache[kv_h * head_dim] = 28.0;
            if seq_len > 3 {
                k_cache[(seq_len / 2) * n_kv_heads * head_dim + kv_h * head_dim] = 16.0;
            }
        }

        let mut masks: Vec<(&str, AttentionMask)> = vec![
            ("causal", AttentionMask::Causal),
            ("bidi", AttentionMask::Bidirectional),
        ];
        if seq_len >= 7 {
            masks.push((
                "branched",
                AttentionMask::BranchedCausal {
                    chunk_eos_positions: vec![2, seq_len / 2],
                },
            ));
        }

        for (mtag, mask) in &masks {
            let mut out_attn = vec![0.0f32; seq_len * n_heads * head_dim];
            {
                let _g_bf16 = EnvVarGuard::set("GERU_BF16_ATTN", "0");
                execute_gqa_attention(
                    &q_buf,
                    &k_cache,
                    &v_cache,
                    seq_len,
                    seq_len,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    mask,
                    &mut out_attn,
                    false,
                )
                .unwrap();
            }
            let ref_attn = scalar_ref_gqa_attention(
                &q_buf,
                &k_cache,
                &v_cache,
                seq_len,
                seq_len,
                n_heads,
                n_kv_heads,
                head_dim,
                mask,
            );
            assert_parity(
                &format!("gqa_attention_{mtag}_seq_{seq_len}"),
                &out_attn,
                &ref_attn,
                PrecisionProfile::FastTranscendental {
                    atol: 2e-4,
                    rtol: 2e-4,
                    max_rel_l2: 2e-4,
                    min_cos: 0.999999,
                },
            );

            if geru_rt::kernels::has_avx512bf16() {
                let mut out_bf16 = vec![0.0f32; seq_len * n_heads * head_dim];
                {
                    let _g_bf16 = EnvVarGuard::set("GERU_BF16_ATTN", "1");
                    execute_gqa_attention(
                        &q_buf,
                        &k_cache,
                        &v_cache,
                        seq_len,
                        seq_len,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        mask,
                        &mut out_bf16,
                        false,
                    )
                    .unwrap();
                }
                let q_bf16_f32: Vec<f32> = q_buf
                    .iter()
                    .map(|&v| f32::from_bits((f32_to_bf16(v) as u32) << 16))
                    .collect();
                let k_bf16_f32: Vec<f32> = k_cache
                    .iter()
                    .map(|&v| f32::from_bits((f32_to_bf16(v) as u32) << 16))
                    .collect();
                let ref_bf16 = scalar_ref_gqa_attention(
                    &q_bf16_f32,
                    &k_bf16_f32,
                    &v_cache,
                    seq_len,
                    seq_len,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    mask,
                );
                assert_parity(
                    &format!("gqa_attention_bf16_{mtag}_seq_{seq_len}"),
                    &out_bf16,
                    &ref_bf16,
                    PrecisionProfile::FastTranscendental {
                        atol: 2e-4,
                        rtol: 2e-4,
                        max_rel_l2: 2e-4,
                        min_cos: 0.999999,
                    },
                );
            }
        }
    }

    let cpu_domain: Vec<&str> = CpuIsaTier::ALL.iter().map(|t| t.as_tag()).collect();
    enforce_required_tiers("cpu_isa_conformance", &cpu_domain, &executed, &skipped);
}

// Test 4: Synthetic 2-Layer Transformer Cross-Backend Parity (CPU vs CUDA vs Vulkan)

#[test]
fn test_synthetic_transformer_cross_backend_parity() {
    let _lock = BACKEND_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());

    let geru_path = std::env::temp_dir().join(format!(
        "geru_parity_synthetic_{}.geru",
        std::process::id()
    ));
    let _cleanup = TempFileGuard {
        path: geru_path.clone(),
    };
    let _ = std::fs::remove_file(&geru_path);
    build_synthetic_geru_v2_container_parity(&geru_path);

    let seq_lens = [1usize, 2, 7, 17, 65];
    let token_seqs: Vec<Vec<u32>> = seq_lens
        .iter()
        .map(|&len| {
            (0..len)
                .map(|i| 10 + ((i * 7 + 3) % 240) as u32)
                .collect()
        })
        .collect();
    let batch_seqs: Vec<Vec<u32>> = vec![
        token_seqs[2].clone(),
        token_seqs[3].clone(),
        token_seqs[4].clone(),
    ];

    // 1. CPU hub baseline
    let mut cpu_single: Vec<Vec<f32>> = Vec::with_capacity(seq_lens.len());
    let mut cpu_batch: Vec<Vec<f32>> = Vec::with_capacity(batch_seqs.len());
    {
        let mut cpu = GeruEngine::open(
            &geru_path,
            EngineConfig {
                num_threads: 4,
                device: DevicePreference::Cpu,
                ..Default::default()
            },
        )
        .expect("open CPU engine");
        assert!(cpu.gpu.is_none());
        for toks in &token_seqs {
            let (emb, _) = cpu.embed_tokens(toks, false).expect("CPU embed_tokens");
            cpu_single.push(emb.fp32);
        }
        let (b_embs, _) = cpu
            .embed_batch_budgeted(batch_seqs.clone())
            .expect("CPU embed_batch_budgeted");
        for e in b_embs {
            cpu_batch.push(e.fp32);
        }
    }

    // 2. Exhaustive GPU backend loop
    let mut executed: Vec<&'static str> = Vec::new();
    let mut skipped: Vec<&'static str> = Vec::new();

    for &tier in GpuBackendTier::ALL {
        match tier {
            GpuBackendTier::Cuda => {
                if geru_rt::gpu::cuda_backend::CudaContext::global().is_err() {
                    skipped.push(tier.as_tag());
                    continue;
                }
                let _g_bk = EnvVarGuard::set("GERU_GPU_BACKEND", "cuda");
                let _g_sc = EnvVarGuard::remove("GERU_STRICT_CUDA");
                let mut eng = GeruEngine::open(
                    &geru_path,
                    EngineConfig {
                        num_threads: 2,
                        device: DevicePreference::Cuda,
                        ..Default::default()
                    },
                )
                .expect("open CUDA engine");
                let gpu_ref = eng.gpu.as_ref().expect("CUDA GPU engine active");
                assert_eq!(GpuBackendTier::from_gpu_engine(gpu_ref), tier);

                for (idx, toks) in token_seqs.iter().enumerate() {
                    let (emb, _) = eng.embed_tokens(toks, false).expect("CUDA embed_tokens");
                    let rep = assert_parity(
                        &format!("cross_backend_cuda_single_seq_{}", seq_lens[idx]),
                        &emb.fp32,
                        &cpu_single[idx],
                        PrecisionProfile::EndToEndCrossBackend {
                            max_rel_l2: 2e-3,
                            min_cos: 0.99999,
                            max_abs: 5e-4,
                        },
                    );
                    eprintln!(
                        "[parity][cuda][seq={}] rel_l2={:.6e} max_abs={:.6e} cos={:.8}",
                        seq_lens[idx], rep.rel_l2, rep.max_abs, rep.cosine
                    );
                }

                let (b_embs, _) = eng
                    .embed_batch_budgeted(batch_seqs.clone())
                    .expect("CUDA embed_batch_budgeted");
                for (b_idx, emb) in b_embs.iter().enumerate() {
                    assert_parity(
                        &format!("cross_backend_cuda_batch_{b_idx}"),
                        &emb.fp32,
                        &cpu_batch[b_idx],
                        PrecisionProfile::EndToEndCrossBackend {
                            max_rel_l2: 2e-3,
                            min_cos: 0.99999,
                            max_abs: 5e-4,
                        },
                    );
                }
                drop(eng);
                executed.push(tier.as_tag());
            }
            GpuBackendTier::Vulkan => {
                if geru_rt::gpu::VulkanContext::global().is_err() {
                    skipped.push(tier.as_tag());
                    continue;
                }
                let _g_bk = EnvVarGuard::set("GERU_GPU_BACKEND", "vulkan");
                let _g_sc = EnvVarGuard::remove("GERU_STRICT_CUDA");
                let mut eng = GeruEngine::open(
                    &geru_path,
                    EngineConfig {
                        num_threads: 2,
                        device: DevicePreference::Vulkan,
                        ..Default::default()
                    },
                )
                .expect("open Vulkan engine");
                let gpu_ref = eng.gpu.as_ref().expect("Vulkan GPU engine active");
                assert_eq!(GpuBackendTier::from_gpu_engine(gpu_ref), tier);

                for (idx, toks) in token_seqs.iter().enumerate() {
                    let (emb, _) = eng.embed_tokens(toks, false).expect("Vulkan embed_tokens");
                    let rep = assert_parity(
                        &format!("cross_backend_vulkan_single_seq_{}", seq_lens[idx]),
                        &emb.fp32,
                        &cpu_single[idx],
                        PrecisionProfile::EndToEndCrossBackend {
                            max_rel_l2: 2e-3,
                            min_cos: 0.99999,
                            max_abs: 5e-4,
                        },
                    );
                    eprintln!(
                        "[parity][vulkan][seq={}] rel_l2={:.6e} max_abs={:.6e} cos={:.8}",
                        seq_lens[idx], rep.rel_l2, rep.max_abs, rep.cosine
                    );
                }

                let (b_embs, _) = eng
                    .embed_batch_budgeted(batch_seqs.clone())
                    .expect("Vulkan embed_batch_budgeted");
                for (b_idx, emb) in b_embs.iter().enumerate() {
                    assert_parity(
                        &format!("cross_backend_vulkan_batch_{b_idx}"),
                        &emb.fp32,
                        &cpu_batch[b_idx],
                        PrecisionProfile::EndToEndCrossBackend {
                            max_rel_l2: 2e-3,
                            min_cos: 0.99999,
                            max_abs: 5e-4,
                        },
                    );
                }
                drop(eng);
                executed.push(tier.as_tag());
            }
        }
    }

    let gpu_domain: Vec<&str> = GpuBackendTier::ALL.iter().map(|t| t.as_tag()).collect();
    enforce_required_tiers("gpu_cross_backend_parity", &gpu_domain, &executed, &skipped);
}
