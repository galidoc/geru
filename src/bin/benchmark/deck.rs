//! # Analytic Deterministic Work Deck (engine-independent)
//!
//! Builds the per-cell deterministic work denominator directly from the GGUF
//! tensor inventory (`geru_rt::gguf::GgufModel`), with **zero dependence on
//! engine internals**: the deck is computed from model hyperparameters and
//! tensor descriptors only, so it is bit-identical for llama.cpp and GERu
//! whenever both engines load the same GGUF -- deterministic equality by
//! construction, not by measurement.
//!
//! ## FLOPs semantics
//! The FLOP formulas below **mirror exactly** the engine's `_flops` accounting
//! (`FlopCounter` increments in `src/engine.rs`). Every term tracks the same
//! expression the engine adds at the corresponding call site:
//!
//! | Stage | Engine accounting (per layer, standard multi-token path) |
//! |---|---|
//! | `rmsnorm_attn` | `T * 4 * d_model` (pre-attention RMSNorm) |
//! | `qkv` | `2 * T * (q_dim + 2*kv_dim) * d_model` |
//! | `rope` | `+T*n_heads*4*head_dim` (q-knorm) `+T*n_kv_heads*4*head_dim` (k-knorm) `+T*(n_heads+n_kv_heads)*3*head_dim` |
//! | `gqa` | `(T*(T+1)/2) * (4*head_dim + 3) * n_heads` (causal) |
//! | `attn_out` | `2 * T * d_model * q_dim` |
//! | `rmsnorm_residual` | `T * 5 * d_model` (residual add + pre-FFN RMSNorm) |
//! | `ffn` | `4*T*d_ffn*d_model + T*4*d_ffn` (fused Gate/Up) `+ 2*T*d_model*d_ffn + T*d_model` (W_down + fused residual) |
//! | `output_norm` | `4 * d_model` (once per forward pass, after all layers) |
//!
//! When the model pools on the last token (`PoolingType::LastToken`) and the
//! caller does not force a full final layer, the engine slices layer L-1 down
//! to `N=1`; the deck mirrors that final-layer accounting too (see
//! `StageFlops::final_layer_n1`).
//!
//! ## Weight bytes semantics
//! Weight bytes per stage come from the GGUF tensor descriptors
//! (`TensorDesc::byte_len`), i.e. quant-aware at the block level already
//! (e.g. `Q8_0` = 34 bytes / 32 elements). Norm/weight vectors are excluded
//! from per-pass weight reads because the engine pins them into DRAM once at
//! engine open (they are not re-read from the file per pass). The token
//! embedding gather is counted as `tokens * row_bytes(token_embd)`, assuming
//! every sequence token hits a distinct embedding row (true for the benchmark
//! harness's synthesized `idx*17+101` sequence and llama-bench's prompt
//! pattern) -- this upper-bound assumption is stated in the report legend.
//!
//! The deck is the **deterministic denominator**; wall-clock is the noisy
//! numerator. Their ratio (FLOP/s) is the primary cross-engine metric.

use geru_rt::gguf::{GgufModel, PoolingType};

/// Drift-alarm threshold constant (CV% above which a cell gets an explicit
/// drift warning). Tunable knob of the deterministic protocol.
pub const DRIFT_CV_ALARM_PCT: f64 = 8.0;

/// Per-stage analytic accounting for one full forward pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StageFlops {
    pub rmsnorm_attn: u64,
    pub qkv: u64,
    pub rope: u64,
    pub gqa: u64,
    pub attn_out: u64,
    pub rmsnorm_residual: u64,
    pub ffn: u64,
    pub output_norm: u64,
}

impl StageFlops {
    pub fn total(&self) -> u64 {
        self.rmsnorm_attn
            + self.qkv
            + self.rope
            + self.gqa
            + self.attn_out
            + self.rmsnorm_residual
            + self.ffn
            + self.output_norm
    }

    /// Adds one standard multi-token layer (all tokens 0..T-1 go through every
    /// stage). Mirrors `src/engine.rs` call-site accounting.
    #[cfg(test)]
    fn standard_layer(&mut self, tokens: u64, d: Dims, use_q_norm: bool, use_k_norm: bool) {
        self.standard_layer_ex(tokens, d, use_q_norm, use_k_norm, true, true, true);
    }

    #[allow(clippy::too_many_arguments)]
    fn standard_layer_ex(
        &mut self,
        tokens: u64,
        d: Dims,
        use_q_norm: bool,
        use_k_norm: bool,
        has_gate: bool,
        causal: bool,
        use_rope: bool,
    ) {
        let t = tokens;
        self.rmsnorm_attn += t * 4 * d.model as u64;
        self.qkv += 2 * t * (d.q_dim as u64 + 2 * d.kv_dim as u64) * d.model as u64;
        if use_q_norm {
            self.rope += t * d.heads as u64 * 4 * d.head_dim as u64;
        }
        if use_k_norm {
            self.rope += t * d.kv_heads as u64 * 4 * d.head_dim as u64;
        }
        if use_rope {
            self.rope += t * (d.heads as u64 + d.kv_heads as u64) * 3 * d.head_dim as u64;
        }
        let attn_pairs = if causal { (t * (t + 1)) / 2 } else { t * t };
        self.gqa += attn_pairs * (4 * d.head_dim as u64 + 3) * d.heads as u64;
        self.attn_out += 2 * t * d.model as u64 * d.q_dim as u64;
        self.rmsnorm_residual += t * 5 * d.model as u64;
        if has_gate {
            self.ffn += 4 * t * d.ffn as u64 * d.model as u64
                + t * 4 * d.ffn as u64
                + 2 * t * d.model as u64 * d.ffn as u64
                + t * d.model as u64;
        } else {
            self.ffn += 2 * t * d.ffn as u64 * d.model as u64
                + t * 8 * d.ffn as u64
                + 2 * t * d.model as u64 * d.ffn as u64
                + t * d.model as u64;
        }
    }

    /// Adds the final layer sliced down to `N=1` (last-token pooling), mirroring
    /// `src/engine.rs` lines 952-1075. Layer L-1 only.
    #[cfg(test)]
    fn final_layer_n1(&mut self, tokens: u64, d: Dims, use_q_norm: bool, use_k_norm: bool) {
        self.final_layer_n1_ex(tokens, d, use_q_norm, use_k_norm, true, true);
    }

    fn final_layer_n1_ex(
        &mut self,
        tokens: u64,
        d: Dims,
        use_q_norm: bool,
        use_k_norm: bool,
        has_gate: bool,
        use_rope: bool,
    ) {
        let t = tokens;
        self.rmsnorm_attn += t * 4 * d.model as u64;
        self.qkv += 2 * t * (2 * d.kv_dim as u64) * d.model as u64
            + 2 * 1 * (d.q_dim as u64) * d.model as u64;
        if use_k_norm {
            self.rope += t * d.kv_heads as u64 * 4 * d.head_dim as u64;
        }
        if use_rope {
            self.rope += t * d.kv_heads as u64 * 3 * d.head_dim as u64;
        }
        if use_q_norm {
            self.rope += d.heads as u64 * 4 * d.head_dim as u64;
        }
        if use_rope {
            self.rope += d.heads as u64 * 3 * d.head_dim as u64;
        }
        // Single query token attends over all `tokens` stored K/V positions.
        self.gqa += t * (4 * d.head_dim as u64 + 3) * d.heads as u64;
        self.attn_out += 2 * 1 * (d.model as u64) * d.q_dim as u64;
        self.rmsnorm_residual += 5 * d.model as u64;
        if has_gate {
            self.ffn += 4 * 1 * d.ffn as u64 * d.model as u64
                + 1 * 4 * d.ffn as u64
                + 2 * 1 * d.model as u64 * d.ffn as u64
                + 1 * d.model as u64;
        } else {
            self.ffn += 2 * 1 * d.ffn as u64 * d.model as u64
                + 1 * 8 * d.ffn as u64
                + 2 * 1 * d.model as u64 * d.ffn as u64
                + 1 * d.model as u64;
        }
    }
}

/// Architectural dimensions resolved the same way the engine resolves them at
/// open (`src/engine.rs` lines 247-253: identical `.max()` clamps).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dims {
    pub model: usize,
    pub ffn: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
}

/// Per-stage weight bytes read from quantized model weight storage in one
/// forward pass (activation bytes excluded -- see module docs).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StageBytes {
    pub token_gather: u64,
    pub qkv: u64,
    pub attn_out: u64,
    pub ffn: u64,
}

impl StageBytes {
    pub fn total(&self) -> u64 {
        self.token_gather + self.qkv + self.attn_out + self.ffn
    }
}

/// One rendered deck row (stage -> flops / bytes / intensity).
#[derive(Debug, Clone)]
pub struct DeckRow {
    pub stage: String,
    pub flops: u64,
    pub weight_bytes: u64,
    pub arithmetic_intensity: f64,
}

/// The complete deterministic work deck for one matrix cell.
#[derive(Debug, Clone)]
pub struct WorkDeck {
    pub tokens: usize,
    pub n_layers: usize,
    pub dims: Dims,
    pub pooling: &'static str,
    /// Whether the final layer was folded down to `N=1` (last-token pooling).
    pub final_layer_n1: bool,
    pub stage_flops: StageFlops,
    pub rows: Vec<DeckRow>,
    pub total_flops: u64,
    pub total_weight_bytes: u64,
}

/// Sum of descriptor byte lengths for an optional tensor (0 when absent).
fn tensor_bytes(desc: &Option<geru_rt::types::TensorDesc>) -> u64 {
    desc.as_ref().map(|t| t.byte_len).unwrap_or(0)
}

/// Builds the deterministic work deck for a full embedding forward pass of
/// `tokens` tokens from the parsed GGUF tensor inventory.
pub fn build_deck(model: &GgufModel, tokens: usize) -> Result<WorkDeck, String> {
    if tokens == 0 {
        return Err("deck requires tokens >= 1".to_string());
    }
    let hp = &model.hyperparams;
    let d = Dims {
        model: hp.embedding_length.max(64),
        ffn: hp.feed_forward_length.max(128),
        heads: hp.head_count.max(1),
        kv_heads: hp.head_count_kv.max(1),
        head_dim: hp.head_dim.max(16),
        q_dim: hp.head_count.max(1) * hp.head_dim.max(16),
        kv_dim: hp.head_count_kv.max(1) * hp.head_dim.max(16),
    };
    let n_layers = model.layers.len();
    if n_layers == 0 {
        return Err("GGUF inventory contains no transformer layers".to_string());
    }

    // Mirror the engine's final-layer decision exactly
    // (`apply_n1_slicing = is_final_layer && last_token_pooling && !force_full`).
    let final_layer_n1 = hp.pooling_type == PoolingType::LastToken;

    // QK-norm presence is a per-tensor property; assert homogeneity across layers.
    let use_q_norm = model.layers[0].attn_q_norm.is_some();
    let use_k_norm = model.layers[0].attn_k_norm.is_some();
    let has_gate = model.layers[0].ffn_gate.is_some()
        || model.layers[0]
            .other_tensors
            .keys()
            .any(|k| k.ends_with("ffn_gate_up.weight"));
    for layer in &model.layers {
        if layer.attn_q_norm.is_some() != use_q_norm || layer.attn_k_norm.is_some() != use_k_norm {
            return Err(format!(
                "layer {} q/k-norm presence differs from layer 0 — deck assumes homogeneous architecture",
                layer.layer_idx
            ));
        }
    }

    let stage_flops = compute_stage_flops_full_ex(
        d,
        n_layers,
        tokens,
        final_layer_n1,
        use_q_norm,
        use_k_norm,
        has_gate,
        hp.default_causal_attention,
        !hp.has_position_embd,
    );
    let total_flops = stage_flops.total();

    // Weight bytes per stage from tensor descriptors (all layers).
    let mut sb = StageBytes::default();
    let mut missing: Vec<&str> = Vec::new();
    for layer in &model.layers {
        let twin_desc = layer
            .other_tensors
            .iter()
            .find(|(k, _)| k.ends_with("ffn_gate_up.weight"))
            .map(|(_, v)| v);
        for (key, desc) in [
            ("attn_q", &layer.attn_q),
            ("attn_k", &layer.attn_k),
            ("attn_v", &layer.attn_v),
            ("attn_output", &layer.attn_output),
            ("ffn_down", &layer.ffn_down),
        ] {
            if desc.is_none() {
                missing.push(key);
            }
        }
        // `ffn_gate` is optional so non-gated GeLU encoder architectures (BERT/RoBERTa/Nomic) succeed.
        if twin_desc.is_none() && layer.ffn_up.is_none() {
            missing.push("ffn_up");
        }
        sb.qkv += tensor_bytes(&layer.attn_q) + tensor_bytes(&layer.attn_k) + tensor_bytes(&layer.attn_v);
        sb.attn_out += tensor_bytes(&layer.attn_output);
        let gu_bytes = twin_desc
            .map(|t| t.byte_len)
            .unwrap_or_else(|| tensor_bytes(&layer.ffn_gate) + tensor_bytes(&layer.ffn_up));
        sb.ffn += gu_bytes + tensor_bytes(&layer.ffn_down);
    }
    if !missing.is_empty() {
        return Err(format!(
            "GGUF inventory missing expected GEMM tensors: {:?}",
            missing
        ));
    }

    // Token-embedding gather: `tokens` distinct rows read per pass.
    let gather_row_bytes = model
        .global_tensors
        .token_embd
        .as_ref()
        .ok_or("token_embd.weight missing from GGUF inventory")?
        .ggml_type
        .byte_size_for_elements(d.model);
    sb.token_gather = (tokens as u64) * gather_row_bytes as u64;

    let stage_list: [(&str, u64, u64); 8] = [
        ("output_norm", stage_flops.output_norm, 0),
        ("rmsnorm_attn", stage_flops.rmsnorm_attn, 0),
        ("qkv", stage_flops.qkv, sb.qkv),
        ("rope", stage_flops.rope, 0),
        ("gqa", stage_flops.gqa, 0),
        ("attn_out", stage_flops.attn_out, sb.attn_out),
        ("rmsnorm_residual", stage_flops.rmsnorm_residual, 0),
        ("ffn", stage_flops.ffn, sb.ffn),
    ];
    let rows = stage_list
        .into_iter()
        .map(|(stage, flops, bytes)| DeckRow {
            stage: stage.to_string(),
            flops,
            weight_bytes: bytes,
            arithmetic_intensity: if bytes > 0 {
                flops as f64 / bytes as f64
            } else {
                0.0
            },
        })
        .collect();

    Ok(WorkDeck {
        tokens,
        n_layers,
        dims: d,
        pooling: match hp.pooling_type {
            PoolingType::None => "None",
            PoolingType::Mean => "Mean",
            PoolingType::Cls => "CLS",
            PoolingType::LastToken => "LastToken (engine folds final layer to N=1)",
        },
        final_layer_n1,
        stage_flops,
        rows,
        total_flops,
        total_weight_bytes: sb.total(),
    })
}

/// Full stage-FLOP computation carrying the layer count explicitly.
#[allow(clippy::too_many_arguments)]
fn compute_stage_flops_full_ex(
    d: Dims,
    n_layers: usize,
    tokens: usize,
    final_layer_n1: bool,
    use_q_norm: bool,
    use_k_norm: bool,
    has_gate: bool,
    causal: bool,
    use_rope: bool,
) -> StageFlops {
    let mut f = StageFlops::default();
    let std_layers = if final_layer_n1 {
        n_layers.saturating_sub(1)
    } else {
        n_layers
    };
    for _ in 0..std_layers {
        f.standard_layer_ex(tokens as u64, d, use_q_norm, use_k_norm, has_gate, causal, use_rope);
    }
    if final_layer_n1 {
        f.final_layer_n1_ex(tokens as u64, d, use_q_norm, use_k_norm, has_gate, use_rope);
    }
    f.output_norm += 4 * d.model as u64;
    f
}

/// Human rendering helpers with exact binary SI names.
pub fn format_flops_human(v: u64) -> String {
    const G: f64 = 1e9;
    const M: f64 = 1e6;
    if v as f64 >= G {
        format!("{:.3} GFLOP ({} ops)", v as f64 / G, v)
    } else if v as f64 >= M {
        format!("{:.3} MFLOP ({} ops)", v as f64 / M, v)
    } else {
        format!("{} ops", v)
    }
}

pub fn format_bytes_human(v: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    if v as f64 >= GIB {
        format!("{:.3} GiB ({} bytes)", v as f64 / GIB, v)
    } else if v as f64 >= MIB {
        format!("{:.3} MiB ({} bytes)", v as f64 / MIB, v)
    } else {
        format!("{} bytes", v)
    }
}

#[cfg(test)]
mod tests {
    use super::{Dims, StageFlops};

    fn dims_qwen3_4b() -> Dims {
        Dims {
            model: 2560,
            ffn: 9728,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            q_dim: 4096,
            kv_dim: 1024,
        }
    }

    #[test]
    fn dense_stages_scale_linearly_with_tokens() {
        let d = dims_qwen3_4b();
        let mut a = StageFlops::default();
        a.standard_layer(32, d, true, true);
        let mut b = StageFlops::default();
        b.standard_layer(64, d, true, true);
        // dense stages double between 32 and 64 tokens
        assert_eq!(2 * a.qkv, b.qkv);
        assert_eq!(2 * a.attn_out, b.attn_out);
        assert_eq!(2 * a.ffn, b.ffn);
        assert_eq!(2 * a.rmsnorm_attn, b.rmsnorm_attn);
        assert_eq!(2 * a.rmsnorm_residual, b.rmsnorm_residual);
        assert_eq!(2 * a.rope, b.rope);
        // attention is causal O(T^2) => strictly super-linear: 65 * (4*128+3) * 32 * 2 > 2 * 33*515*32
        assert!(b.gqa > 2 * a.gqa);
    }

    #[test]
    fn qwen3_4b_expected_dense_mac_totals() {
        let d = dims_qwen3_4b();
        let mut f = StageFlops::default();
        f.standard_layer(1, d, true, true);
        // qkv: 2 * T * (4096 + 2*1024) * 2560
        assert_eq!(f.qkv, 2 * (4096 + 2048) * 2560);
        // attn_out: 2 * T * 2560 * 4096
        assert_eq!(f.attn_out, 2 * 2560 * 4096);
        // ffn: gate/up 4*T*9728*2560 + T*4*9728 + down 2*T*2560*9728 + T*2560
        assert_eq!(
            f.ffn,
            4 * 9728 * 2560 + 4 * 9728 + 2 * 2560 * 9728 + 2560
        );
        // causal gqa at T=1: 1 pair
        assert_eq!(f.gqa, (4 * 128 + 3) * 32);
        // norms
        assert_eq!(f.rmsnorm_attn, 4 * 2560);
        assert_eq!(f.rmsnorm_residual, 5 * 2560);
        // rope: q_norm + k_norm + rotations
        assert_eq!(f.rope, 32 * 4 * 128 + 8 * 4 * 128 + (32 + 8) * 3 * 128);
    }

    #[test]
    fn final_layer_n1_formulas_match_engine_accounting() {
        let d = dims_qwen3_4b();
        let tokens = 512usize;
        let mut f = StageFlops::default();
        f.final_layer_n1(tokens as u64, d, true, true);
        // qkv: KV across all tokens + Q for the LAST token only
        assert_eq!(f.qkv, 2 * 512 * (2048) * 2560 + 2 * 4096 * 2560);
        // attn output has exactly one output row (N=1)
        assert_eq!(f.attn_out, 2 * 2560 * 4096);
        // residual norm for one row
        assert_eq!(f.rmsnorm_residual, 5 * 2560);
        // gqa: single query token over T KV positions (no causal halving)
        assert_eq!(f.gqa, 512 * (4 * 128 + 3) * 32);
        // rope: batch K over all tokens, Q only for the last token
        assert_eq!(
            f.rope,
            512 * 8 * 4 * 128 + 512 * 8 * 3 * 128 + 32 * 4 * 128 + 32 * 3 * 128
        );
        // ffn: 1 row
        assert_eq!(
            f.ffn,
            4 * 9728 * 2560 + 4 * 9728 + 2 * 2560 * 9728 + 2560
        );
    }

    #[test]
    fn non_gated_encoder_deck_allows_optional_ffn_gate() {
        use geru_rt::gguf::{
            GgufMetadata, GgufModel, GlobalTensors, LayerBlock, ModelHyperparams, PoolingType,
        };
        use geru_rt::types::{GgmlType, TensorDesc};
        use std::collections::HashMap;

        let mk_tensor = |name: &str, d0: u64, d1: u64| TensorDesc {
            name: name.to_string(),
            dims: vec![d0, d1],
            n_dims: 2,
            ggml_type: GgmlType::F16,
            rel_offset: 0,
            abs_file_offset: 0,
            byte_len: d0 * d1 * 2,
        };
        let layer = LayerBlock {
            layer_idx: 0,
            attn_q: Some(mk_tensor("blk.0.attn_q.weight", 768, 768)),
            attn_k: Some(mk_tensor("blk.0.attn_k.weight", 768, 768)),
            attn_v: Some(mk_tensor("blk.0.attn_v.weight", 768, 768)),
            attn_output: Some(mk_tensor("blk.0.attn_output.weight", 768, 768)),
            ffn_gate: None,
            ffn_up: Some(mk_tensor("blk.0.ffn_up.weight", 768, 3072)),
            ffn_down: Some(mk_tensor("blk.0.ffn_down.weight", 3072, 768)),
            ..Default::default()
        };
        let model = GgufModel {
            metadata: GgufMetadata::default(),
            hyperparams: ModelHyperparams {
                architecture: "bert".to_string(),
                block_count: 1,
                embedding_length: 768,
                feed_forward_length: 3072,
                head_count: 12,
                head_count_kv: 12,
                head_dim: 64,
                rms_norm_eps: 1e-12,
                rope_freq_base: 10000.0,
                context_length: 512,
                pooling_type: PoolingType::Cls,
                rope_neox: false,
                norm_plus_one: false,
                embed_scale: 1.0,
                ffn_glu_tanh: false,
                use_layer_norm: true,
                post_norm: true,
                has_position_embd: true,
                default_causal_attention: false,
            },
            global_tensors: GlobalTensors {
                token_embd: Some(mk_tensor("token_embd.weight", 768, 30522)),
                ..Default::default()
            },
            layers: vec![layer],
            tensor_data_base_offset: 0,
            tensors_by_name: HashMap::new(),
        };
        let deck = super::build_deck(&model, 32).expect("non-gated encoder deck must succeed");
        // Non-gated 2-GEMM FFN (up + down): 2*32*3072*768 + 2*32*768*3072 + 32*8*3072 + 32*768
        assert_eq!(
            deck.stage_flops.ffn,
            4 * 32 * 3072 * 768 + 32 * 8 * 3072 + 32 * 768
        );
    }
}
