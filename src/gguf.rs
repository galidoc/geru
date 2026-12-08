//! # Full GGUF v2/v3 Binary Parser & Dynamic Per-Layer Tensor Resolver
//!
//! Zero-copy parser for standard, unmodified GGUF v2 and v3 files.
//! Features:
//! - Full metadata key-value parsing (U8, I8, U16, I16, U32, I32, F32, Bool, String, Array, U64, I64, F64).
//! - Automatic architecture hyperparameter resolution (Qwen3, Qwen2, LLaMA, Mistral, Gemma, BERT).
//! - Canonical tensor resolution into `GlobalTensors` and per-layer `LayerBlock` structures.
//! - Exact physical file offset calculation aligned to `general.alignment` boundary.
//! - 100% backwards compatibility with legacy mock GGUF files and standard Hugging Face checkpoints.

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use byteorder::{LittleEndian, ReadBytesExt};

use crate::error::GeruError;
use crate::types::{GgmlType, TensorDesc};

/// Maximum allowed string length in GGUF metadata values (64 MB safety cap).
pub const MAX_STRING_LEN: usize = 64 * 1024 * 1024;
/// Maximum allowed tensor name length in GGUF tensor info tables.
pub const MAX_TENSOR_NAME_LEN: usize = 1024;
/// Maximum allowed array elements in GGUF metadata (128M elements safety cap).
pub const MAX_ARRAY_LEN: usize = 128 * 1024 * 1024;
/// Maximum aggregate decoded RAM budget across all GGUF metadata keys, strings, arrays, and tensor headers (128 MiB).
pub const MAX_METADATA_BYTES: usize = 128 * 1024 * 1024;

/// Conservative upper bounds for transformer hyperparameters.
pub const MAX_MODEL_BLOCK_COUNT: usize = 4_096;
pub const MAX_MODEL_EMBEDDING_LENGTH: usize = 65_536;
pub const MAX_MODEL_FEED_FORWARD_LENGTH: usize = 524_288;
pub const MAX_MODEL_HEAD_COUNT: usize = 2_048;
pub const MAX_MODEL_HEAD_DIM: usize = 4_096;
pub const MAX_MODEL_CONTEXT_LENGTH: usize = 1_048_576;
/// Maximum number of MRL truncation dimensions accepted in `text.mrl_dims`.
pub const MAX_MRL_DIMS_LEN: usize = 64;

#[allow(clippy::too_many_arguments)]
fn validate_model_hyperparams(
    block_count: usize,
    embedding_length: usize,
    feed_forward_length: usize,
    head_count: usize,
    head_count_kv: usize,
    head_dim: usize,
    context_length: usize,
    rms_norm_eps: f32,
    rope_freq_base: f32,
) -> Result<(), GeruError> {
    if block_count > MAX_MODEL_BLOCK_COUNT {
        return Err(GeruError::InvalidConfig(format!(
            "Invalid hyperparameter: block_count ({}) exceeds maximum {}",
            block_count, MAX_MODEL_BLOCK_COUNT
        )));
    }
    if embedding_length == 0 || embedding_length > MAX_MODEL_EMBEDDING_LENGTH {
        return Err(GeruError::InvalidConfig(format!(
            "Invalid hyperparameter: embedding_length ({}) must be in 1..={}",
            embedding_length, MAX_MODEL_EMBEDDING_LENGTH
        )));
    }
    if feed_forward_length == 0 || feed_forward_length > MAX_MODEL_FEED_FORWARD_LENGTH {
        return Err(GeruError::InvalidConfig(format!(
            "Invalid hyperparameter: feed_forward_length ({}) must be in 1..={}",
            feed_forward_length, MAX_MODEL_FEED_FORWARD_LENGTH
        )));
    }
    if head_count == 0 || head_count > MAX_MODEL_HEAD_COUNT {
        return Err(GeruError::InvalidConfig(format!(
            "Invalid hyperparameter: head_count ({}) must be in 1..={}",
            head_count, MAX_MODEL_HEAD_COUNT
        )));
    }
    if head_count_kv == 0 || head_count_kv > MAX_MODEL_HEAD_COUNT {
        return Err(GeruError::InvalidConfig(format!(
            "Invalid hyperparameter: head_count_kv ({}) must be in 1..={}",
            head_count_kv, MAX_MODEL_HEAD_COUNT
        )));
    }
    if head_count % head_count_kv != 0 {
        return Err(GeruError::InvalidConfig(format!(
            "Invalid hyperparameter: head_count ({}) must be divisible by head_count_kv ({})",
            head_count, head_count_kv
        )));
    }
    if head_dim == 0 || head_dim % 2 != 0 || head_dim > MAX_MODEL_HEAD_DIM {
        return Err(GeruError::InvalidConfig(format!(
            "Invalid hyperparameter: head_dim ({}) must be even and in 2..={}",
            head_dim, MAX_MODEL_HEAD_DIM
        )));
    }
    if head_count.checked_mul(head_dim).is_none() || head_count_kv.checked_mul(head_dim).is_none() {
        return Err(GeruError::InvalidConfig(
            "Invalid hyperparameter: head_count * head_dim overflows usize".to_string(),
        ));
    }
    if context_length == 0 || context_length > MAX_MODEL_CONTEXT_LENGTH {
        return Err(GeruError::InvalidConfig(format!(
            "Invalid hyperparameter: context_length ({}) must be in 1..={}",
            context_length, MAX_MODEL_CONTEXT_LENGTH
        )));
    }
    if !rms_norm_eps.is_finite() || rms_norm_eps <= 0.0 {
        return Err(GeruError::InvalidConfig(format!(
            "Invalid hyperparameter: rms_norm_eps must be finite and > 0.0, got {}",
            rms_norm_eps
        )));
    }
    if !rope_freq_base.is_finite() || rope_freq_base <= 0.0 {
        return Err(GeruError::InvalidConfig(format!(
            "Invalid hyperparameter: rope_freq_base must be finite and > 0.0, got {}",
            rope_freq_base
        )));
    }
    Ok(())
}

/// All valid value types supported in GGUF v2 and v3 metadata key-value storage.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    /// Attempts to extract value as an unsigned 32-bit integer.
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            GgufValue::U8(v) => Some(*v as u32),
            GgufValue::U16(v) => Some(*v as u32),
            GgufValue::U32(v) => Some(*v),
            GgufValue::U64(v) => (*v).try_into().ok(),
            GgufValue::I8(v) if *v >= 0 => Some(*v as u32),
            GgufValue::I16(v) if *v >= 0 => Some(*v as u32),
            GgufValue::I32(v) if *v >= 0 => (*v).try_into().ok(),
            GgufValue::I64(v) if *v >= 0 => (*v).try_into().ok(),
            _ => None,
        }
    }

    /// Attempts to extract value as a pointer-sized unsigned integer (`usize`).
    pub fn as_usize(&self) -> Option<usize> {
        match self {
            GgufValue::U8(v) => Some(*v as usize),
            GgufValue::U16(v) => Some(*v as usize),
            GgufValue::U32(v) => Some(*v as usize),
            GgufValue::U64(v) => (*v).try_into().ok(),
            GgufValue::I8(v) if *v >= 0 => Some(*v as usize),
            GgufValue::I16(v) if *v >= 0 => Some(*v as usize),
            GgufValue::I32(v) if *v >= 0 => (*v).try_into().ok(),
            GgufValue::I64(v) if *v >= 0 => (*v).try_into().ok(),
            _ => None,
        }
    }

    /// Attempts to extract value as a 64-bit unsigned integer.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            GgufValue::U8(v) => Some(*v as u64),
            GgufValue::U16(v) => Some(*v as u64),
            GgufValue::U32(v) => Some(*v as u64),
            GgufValue::U64(v) => Some(*v),
            GgufValue::I8(v) if *v >= 0 => Some(*v as u64),
            GgufValue::I16(v) if *v >= 0 => Some(*v as u64),
            GgufValue::I32(v) if *v >= 0 => (*v).try_into().ok(),
            GgufValue::I64(v) if *v >= 0 => (*v).try_into().ok(),
            _ => None,
        }
    }

    /// Attempts to extract value as a 32-bit float.
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            GgufValue::F32(v) => Some(*v),
            GgufValue::F64(v) => Some(*v as f32),
            GgufValue::U32(v) => Some(*v as f32),
            GgufValue::I32(v) => Some(*v as f32),
            _ => None,
        }
    }

    /// Attempts to extract value as a 64-bit float.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            GgufValue::F64(v) => Some(*v),
            GgufValue::F32(v) => Some(*v as f64),
            _ => None,
        }
    }

    /// Attempts to extract value as a boolean.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            GgufValue::Bool(v) => Some(*v),
            GgufValue::U8(v) => Some(*v != 0),
            _ => None,
        }
    }

    /// Attempts to extract value as a string slice reference.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns a slice of elements if this value is an array.
    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            GgufValue::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    /// Extracts all array items as a vector of strings if all elements are strings.
    pub fn as_string_array(&self) -> Option<Vec<String>> {
        match self {
            GgufValue::Array(arr) => {
                let mut res = Vec::with_capacity(arr.len());
                for item in arr {
                    let s = item.as_str()?;
                    res.push(s.to_string());
                }
                Some(res)
            }
            _ => None,
        }
    }

    /// Extracts all array items as a vector of 32-bit floats if all elements can convert to f32.
    pub fn as_f32_array(&self) -> Option<Vec<f32>> {
        match self {
            GgufValue::Array(arr) => {
                let mut res = Vec::with_capacity(arr.len());
                for item in arr {
                    let f = item.as_f32()?;
                    res.push(f);
                }
                Some(res)
            }
            _ => None,
        }
    }
}

/// Key-value metadata table loaded from the GGUF header.
#[derive(Debug, Clone, Default)]
pub struct GgufMetadata {
    pub values: HashMap<String, GgufValue>,
}

impl GgufMetadata {
    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.values.get(key)
    }

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.get(key).and_then(|v| v.as_u32())
    }

    pub fn get_usize(&self, key: &str) -> Option<usize> {
        self.get(key).and_then(|v| v.as_usize())
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(|v| v.as_u64())
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.get(key).and_then(|v| v.as_f32())
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(|v| v.as_str())
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.get(key).and_then(|v| v.as_bool())
    }

    pub fn get_string_array(&self, key: &str) -> Option<Vec<String>> {
        self.get(key).and_then(|v| v.as_string_array())
    }

    pub fn get_f32_array(&self, key: &str) -> Option<Vec<f32>> {
        self.get(key).and_then(|v| v.as_f32_array())
    }
}

/// Representation pooling strategy for embedding models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolingType {
    /// Causal / Autoregressive last non-padding token (Qwen3, Octen, Harrier, LLaMA).
    LastToken,
    /// Mean pooling across all non-padding token embeddings (BERT, Nomic, BGE).
    Mean,
    /// Leading `[CLS]` token embedding (BERT, RoBERTa).
    Cls,
    /// No pooling (raw token sequence embeddings).
    None,
}

/// Normalized architectural hyperparameters extracted from GGUF metadata.
#[derive(Debug, Clone)]
pub struct ModelHyperparams {
    /// Architecture family identifier (e.g. `qwen2`, `qwen3`, `llama`, `bert`).
    pub architecture: String,
    /// Number of Transformer layer blocks (`L`).
    pub block_count: usize,
    /// Hidden embedding dimension (`d_model`).
    pub embedding_length: usize,
    /// Intermediate feed-forward layer dimension (`d_ffn`).
    pub feed_forward_length: usize,
    /// Number of attention query heads (`H_q`).
    pub head_count: usize,
    /// Number of attention key/value heads (`H_kv`) for Grouped-Query Attention.
    pub head_count_kv: usize,
    /// Attention head dimension (`d_head`).
    /// Note: for `Qwen3-4B`, `d_head = 128` where `H_q * d_head = 4096 != d_model`.
    pub head_dim: usize,
    /// RMS normalization epsilon constant (`eps`).
    pub rms_norm_eps: f32,
    /// Base frequency for Rotary Position Embeddings (`theta`).
    pub rope_freq_base: f32,
    /// Maximum context window sequence length.
    pub context_length: usize,
    /// Output representation pooling method.
    pub pooling_type: PoolingType,
    /// Rotary Position Embedding NeoX half-split convention flag.
    pub rope_neox: bool,
    /// Gemma-family RMSNorm convention: every RMSNorm applies `(1.0 + weight) * rms(x)` instead of
    /// the Qwen/LLaMA `weight * rms(x)` convention (arch-gated, never global).
    pub norm_plus_one: bool,
    /// Gemma-family token-embedding input scale: input embeddings are multiplied by
    /// `sqrt(embedding_length)` before layer 0 (`1.0` for every other architecture).
    pub embed_scale: f32,
    /// Gemma-family FFN gate activation: tanh-approximate GELU (tanh-GELU),
    /// `0.5 * x * (1 + tanh(0.7978845608028654 * x))`, instead of SiLU.
    pub ffn_glu_tanh: bool,
    /// Mean-subtracted LayerNorm (`(x - mean) * inv_std * gamma + beta`) instead of RMSNorm.
    pub use_layer_norm: bool,
    /// Post-norm residual ordering (`LayerNorm(x + sublayer)` for classic BERT/BGE).
    pub post_norm: bool,
    /// Learned absolute positional embeddings (`position_embd.weight`); when true, RoPE is skipped.
    pub has_position_embd: bool,
    /// Default attention causality (`true` for causal decoders; `false` for bidirectional encoders).
    pub default_causal_attention: bool,
}

/// Global model-level weight tensors outside individual Transformer layer blocks.
#[derive(Debug, Clone, Default)]
pub struct GlobalTensors {
    /// Input token embedding lookup matrix (`token_embd.weight`).
    pub token_embd: Option<TensorDesc>,
    /// Learned positional embedding lookup matrix (`position_embd.weight`).
    pub position_embd: Option<TensorDesc>,
    /// Input embedding LayerNorm gamma (`token_embd_norm.weight`).
    pub token_embd_norm: Option<TensorDesc>,
    /// Input embedding LayerNorm beta bias (`token_embd_norm.bias`).
    pub token_embd_norm_bias: Option<TensorDesc>,
    /// Final pre-head RMS/Layer norm (`output_norm.weight`).
    pub output_norm: Option<TensorDesc>,
    /// Final pre-head LayerNorm beta bias (`output_norm.bias`).
    pub output_norm_bias: Option<TensorDesc>,
    /// Language model output head / projection (`output.weight`).
    pub output: Option<TensorDesc>,
    /// Token type embedding table (for BERT / cross-encoders).
    pub token_types: Option<TensorDesc>,
    /// Any other global tensors found outside layer blocks.
    pub other_tensors: HashMap<String, TensorDesc>,
}

/// Canonical weight tensor mappings and physical envelope for a single Transformer layer block.
#[derive(Debug, Clone, Default)]
pub struct LayerBlock {
    /// Zero-based layer index (`0..L`).
    pub layer_idx: usize,
    /// Minimum physical byte offset in the model file encompassing this layer's weights.
    pub min_file_offset: u64,
    /// Maximum physical byte offset in the model file encompassing this layer's weights.
    pub max_file_offset: u64,
    /// Total binary byte size encompassing this layer block envelope.
    pub total_bytes: usize,
    /// Names of all tensors contained within this layer block.
    pub tensor_names: Vec<String>,

    // Canonical Attention Tensors
    pub attn_norm: Option<TensorDesc>,
    pub attn_norm_bias: Option<TensorDesc>,
    pub attn_q: Option<TensorDesc>,
    pub attn_q_bias: Option<TensorDesc>,
    pub attn_k: Option<TensorDesc>,
    pub attn_k_bias: Option<TensorDesc>,
    pub attn_v: Option<TensorDesc>,
    pub attn_v_bias: Option<TensorDesc>,
    pub attn_q_norm: Option<TensorDesc>,
    pub attn_k_norm: Option<TensorDesc>,
    pub attn_output: Option<TensorDesc>,
    pub attn_output_bias: Option<TensorDesc>,

    // Canonical Feed-Forward Tensors
    pub ffn_norm: Option<TensorDesc>,
    pub ffn_norm_bias: Option<TensorDesc>,
    pub ffn_gate: Option<TensorDesc>,
    pub ffn_up: Option<TensorDesc>,
    pub ffn_up_bias: Option<TensorDesc>,
    pub ffn_down: Option<TensorDesc>,
    pub ffn_down_bias: Option<TensorDesc>,
    /// Gemma-family FFN gate activation: tanh-approximate GELU (tanh-GELU) instead
    /// of SiLU. Set from the GGUF hyperparams after parsing;
    /// default `false` preserves the SiLU convention unchanged for every other arch.
    pub ffn_glu_tanh: bool,
    /// Gemma-family sandwich norms: RMSNorm applied to the attention output
    /// projection BEFORE the residual add, and to the FFN down output likewise
    /// (`post_attention_norm.weight` / `post_ffw_norm.weight`; Gemma2/3 dual-sandwich
    /// residual architecture). `None` for every other architecture.
    pub attn_post_norm: Option<TensorDesc>,
    pub attn_post_norm_bias: Option<TensorDesc>,
    pub ffn_post_norm: Option<TensorDesc>,
    pub ffn_post_norm_bias: Option<TensorDesc>,

    /// Additional named tensors present in this layer (e.g. bias, adapter weights).
    pub other_tensors: HashMap<String, TensorDesc>,
}

impl LayerBlock {
    /// Retrieves a reference to a tensor within this layer block by its full canonical name.
    pub fn get_tensor(&self, name: &str) -> Option<&TensorDesc> {
        let candidates = [
            &self.attn_norm,
            &self.attn_norm_bias,
            &self.attn_q,
            &self.attn_q_bias,
            &self.attn_k,
            &self.attn_k_bias,
            &self.attn_v,
            &self.attn_v_bias,
            &self.attn_q_norm,
            &self.attn_k_norm,
            &self.attn_output,
            &self.attn_output_bias,
            &self.ffn_norm,
            &self.ffn_norm_bias,
            &self.ffn_gate,
            &self.ffn_up,
            &self.ffn_up_bias,
            &self.ffn_down,
            &self.ffn_down_bias,
            &self.attn_post_norm,
            &self.attn_post_norm_bias,
            &self.ffn_post_norm,
            &self.ffn_post_norm_bias,
        ];
        for c in candidates.into_iter().flatten() {
            if c.name == name {
                return Some(c);
            }
        }
        self.other_tensors.get(name)
    }
}

/// Fully parsed GGUF model container providing metadata, hyperparameters, and tensor directories.
#[derive(Debug, Clone)]
pub struct GgufModel {
    pub metadata: GgufMetadata,
    pub hyperparams: ModelHyperparams,
    pub global_tensors: GlobalTensors,
    pub layers: Vec<LayerBlock>,
    pub tensor_data_base_offset: u64,
    pub tensors_by_name: HashMap<String, TensorDesc>,
}

impl GgufModel {
    /// Loads and parses an unmodified GGUF v2/v3 OR standalone `.geru` (`v0.1`) model file from a path.
    pub fn load<P: AsRef<std::path::Path>>(path: P) -> Result<Self, GeruError> {
        let p = path.as_ref();
        let mut file = crate::fs_util::exclusive_read_open(p).map_err(GeruError::IoError)?;
        let mut magic8 = [0u8; 8];
        if file.read_exact(&mut magic8).is_ok() && magic8 == geru_format::HEADER_MAGIC {
            // SAFETY: read-only memory map over an exclusively read-opened file handle.
            let mmap = unsafe { memmap2::MmapOptions::new().map(&file).map_err(GeruError::IoError)? };
            let view = geru_format::GeruContainerView::parse_and_validate(&mmap[..])
                .map_err(|e| GeruError::Custom(format!("[GERU-SECURITY] {}", e)))?;
            return Self::from_geru_view_with_options(&view, true);
        }
        file.seek(std::io::SeekFrom::Start(0))?;
        let reader = std::io::BufReader::with_capacity(1 << 20, file);
        Self::parse(reader)
    }

    /// Builds a `GgufModel` descriptor directory directly from a validated standalone `.geru` container view.
    pub fn from_geru_view(view: &geru_format::GeruContainerView) -> Result<Self, GeruError> {
        Self::from_geru_view_with_options(view, false)
    }

    /// Builds a `GgufModel` from a validated `.geru` container view, optionally mirroring
    /// `tokenizer.*` arrays into `GgufMetadata` for standalone `GgufModel::load` consumers.
    pub fn from_geru_view_with_options(
        view: &geru_format::GeruContainerView,
        mirror_tokenizer_kv: bool,
    ) -> Result<Self, GeruError> {
        use geru_format::{
            keys, GeneralMetadataSpec, ModalityDomain, StorageEncoding, TensorRole,
            TextModalitySpec, TokenizerMetadataSpec,
        };

        let kv = view.kv();
        let general = GeneralMetadataSpec::from_kv_map(kv)
            .map_err(|e| GeruError::Custom(format!("standalone .geru general metadata error: {}", e)))?;
        let text = TextModalitySpec::from_kv_map(kv)
            .map_err(|e| GeruError::Custom(format!("standalone .geru text metadata error: {}", e)))?;

        let architecture = general.architecture.clone();
        let block_count = text.layer_count as usize;
        let embedding_length = text.hidden_size as usize;
        let feed_forward_length = text.ffn_size as usize;
        let head_count = text.head_count as usize;
        let head_count_kv = text.kv_head_count as usize;
        let head_dim = text.head_dim as usize;
        let rms_norm_eps = text.rms_norm_eps;
        let rope_freq_base = text.rope_theta;
        let context_length = text.context_length as usize;

        validate_model_hyperparams(
            block_count,
            embedding_length,
            feed_forward_length,
            head_count,
            head_count_kv,
            head_dim,
            context_length,
            rms_norm_eps,
            rope_freq_base,
        )?;
        if text.mrl_dims.len() > MAX_MRL_DIMS_LEN {
            return Err(GeruError::InvalidConfig(format!(
                "Invalid hyperparameter: text.mrl_dims length {} exceeds maximum {}",
                text.mrl_dims.len(),
                MAX_MRL_DIMS_LEN
            )));
        }

        let pooling_type = match text.pooling_type.to_ascii_lowercase().as_str() {
            "none" => PoolingType::None,
            "mean" => PoolingType::Mean,
            "cls" => PoolingType::Cls,
            "last" | "lasttoken" | "last_token" => PoolingType::LastToken,
            _ => {
                if architecture.contains("bert") {
                    PoolingType::Mean
                } else {
                    PoolingType::LastToken
                }
            }
        };

        let is_gemma = architecture.starts_with("gemma");
        let rope_neox = kv
            .get(keys::TEXT_ROPE_NEOX)
            .and_then(|v| v.as_bool())
            .unwrap_or_else(|| !architecture.starts_with("llama"));
        let norm_plus_one = text.norm_plus_one;
        let embed_scale = kv
            .get(keys::TEXT_EMBED_SCALE)
            .and_then(|v| v.as_f32())
            .unwrap_or_else(|| {
                if is_gemma {
                    (embedding_length as f32).sqrt()
                } else {
                    1.0
                }
            });
        if !embed_scale.is_finite() || embed_scale <= 0.0 {
            return Err(GeruError::InvalidConfig(format!(
                "Invalid hyperparameter: text.embed_scale must be finite and > 0.0, got {}",
                embed_scale
            )));
        }
        let ffn_glu_tanh = kv
            .get(keys::TEXT_FFN_GLU_TANH)
            .and_then(|v| v.as_bool())
            .unwrap_or(is_gemma);
        let arch_lc = architecture.to_ascii_lowercase();
        let is_encoder_arch = Self::is_encoder_architecture(&arch_lc);
        let kv_use_layer_norm = kv
            .get(keys::TEXT_USE_LAYER_NORM)
            .and_then(|v| v.as_bool());
        let kv_post_norm = kv
            .get(keys::TEXT_POST_NORM)
            .and_then(|v| v.as_bool());
        let kv_has_pos_embd = kv
            .get(keys::TEXT_HAS_POSITION_EMBD)
            .and_then(|v| v.as_bool());
        let kv_causal = kv
            .get(keys::TEXT_ATTENTION_CAUSAL)
            .and_then(|v| v.as_bool());

        let mut hyperparams = ModelHyperparams {
            architecture: architecture.clone(),
            block_count,
            embedding_length,
            feed_forward_length,
            head_count,
            head_count_kv,
            head_dim,
            rms_norm_eps,
            rope_freq_base,
            context_length,
            pooling_type,
            rope_neox,
            norm_plus_one,
            embed_scale,
            ffn_glu_tanh,
            use_layer_norm: kv_use_layer_norm.unwrap_or(is_encoder_arch),
            post_norm: kv_post_norm.unwrap_or(false),
            has_position_embd: kv_has_pos_embd.unwrap_or(false),
            default_causal_attention: kv_causal.unwrap_or(!is_encoder_arch),
        };

        let mut metadata = GgufMetadata::default();
        metadata
            .values
            .insert("general.architecture".into(), GgufValue::String(general.architecture));
        metadata
            .values
            .insert("general.name".into(), GgufValue::String(general.name));
        metadata
            .values
            .insert("general.task".into(), GgufValue::String(general.task));
        if !text.mrl_dims.is_empty() {
            metadata.values.insert(
                keys::TEXT_MRL_DIMS.into(),
                GgufValue::Array(text.mrl_dims.iter().copied().map(GgufValue::U32).collect()),
            );
        }
        metadata.values.insert(
            "general.pooling_type".into(),
            GgufValue::U32(match pooling_type {
                PoolingType::None => 0,
                PoolingType::Mean => 1,
                PoolingType::Cls => 2,
                PoolingType::LastToken => 3,
            }),
        );
        metadata.values.insert(
            format!("{}.block_count", architecture),
            GgufValue::U32(text.layer_count),
        );
        metadata.values.insert(
            format!("{}.embedding_length", architecture),
            GgufValue::U32(text.hidden_size),
        );
        metadata.values.insert(
            format!("{}.feed_forward_length", architecture),
            GgufValue::U32(text.ffn_size),
        );
        metadata.values.insert(
            format!("{}.attention.head_count", architecture),
            GgufValue::U32(text.head_count),
        );
        metadata.values.insert(
            format!("{}.attention.head_count_kv", architecture),
            GgufValue::U32(text.kv_head_count),
        );
        metadata.values.insert(
            format!("{}.attention.key_length", architecture),
            GgufValue::U32(text.head_dim),
        );
        if hyperparams.use_layer_norm {
            metadata.values.insert(
                format!("{}.attention.layer_norm_epsilon", architecture),
                GgufValue::F32(text.rms_norm_eps),
            );
        } else {
            metadata.values.insert(
                format!("{}.attention.layer_norm_rms_epsilon", architecture),
                GgufValue::F32(text.rms_norm_eps),
            );
        }
        metadata.values.insert(
            format!("{}.rope.freq_base", architecture),
            GgufValue::F32(text.rope_theta),
        );
        metadata.values.insert(
            format!("{}.context_length", architecture),
            GgufValue::U32(text.context_length),
        );

        if mirror_tokenizer_kv {
            if let Ok(tok) = TokenizerMetadataSpec::from_kv_map(kv) {
                metadata
                    .values
                    .insert("tokenizer.ggml.model".into(), GgufValue::String(tok.model));
                metadata.values.insert(
                    "tokenizer.ggml.pre".into(),
                    GgufValue::String(tok.pre_tokenizer),
                );
                metadata.values.insert(
                    "tokenizer.ggml.tokens".into(),
                    GgufValue::Array(tok.tokens.into_iter().map(GgufValue::String).collect()),
                );
                if !tok.merges.is_empty() {
                    metadata.values.insert(
                        "tokenizer.ggml.merges".into(),
                        GgufValue::Array(tok.merges.into_iter().map(GgufValue::String).collect()),
                    );
                }
                if !tok.scores.is_empty() {
                    metadata.values.insert(
                        "tokenizer.ggml.scores".into(),
                        GgufValue::Array(tok.scores.into_iter().map(GgufValue::F32).collect()),
                    );
                }
                if !tok.token_types.is_empty() {
                    metadata.values.insert(
                        "tokenizer.ggml.token_type".into(),
                        GgufValue::Array(tok.token_types.into_iter().map(GgufValue::I32).collect()),
                    );
                }
                if let Some(id) = tok.bos_token_id {
                    metadata
                        .values
                        .insert("tokenizer.ggml.bos_token_id".into(), GgufValue::U32(id));
                }
                if let Some(id) = tok.eos_token_id {
                    metadata
                        .values
                        .insert("tokenizer.ggml.eos_token_id".into(), GgufValue::U32(id));
                }
                if let Some(id) = tok.unk_token_id {
                    metadata
                        .values
                        .insert("tokenizer.ggml.unknown_token_id".into(), GgufValue::U32(id));
                }
                if let Some(id) = tok.pad_token_id {
                    metadata
                        .values
                        .insert("tokenizer.ggml.padding_token_id".into(), GgufValue::U32(id));
                }
                metadata
                    .values
                    .insert("tokenizer.ggml.add_bos_token".into(), GgufValue::Bool(tok.add_bos));
                metadata
                    .values
                    .insert("tokenizer.ggml.add_eos_token".into(), GgufValue::Bool(tok.add_eos));
            }
        }

        let data_base_offset = view.header.data_section_offset;
        let mut tensors_by_name = HashMap::with_capacity(view.tensors().len());
        let mut global_tensors = GlobalTensors::default();
        let mut layer_map: HashMap<usize, LayerBlock> = HashMap::new();

        for entry in view.tensors() {
            let ggml_type = match entry.encoding {
                StorageEncoding::F32 => GgmlType::F32,
                StorageEncoding::F16 => GgmlType::F16,
                StorageEncoding::BF16 => GgmlType::BF16,
                StorageEncoding::Q8_0
                | StorageEncoding::Rowq8TetradU8F32
                | StorageEncoding::Blockq8TetradU8F16
                | StorageEncoding::GpuTcI8Row
                | StorageEncoding::GpuTcI8Group128
                | StorageEncoding::UnifiedI8Row
                | StorageEncoding::UnifiedI8RowG128Aux => GgmlType::Q8_0,
            };
            let dims = entry.active_dims().to_vec();
            let desc = TensorDesc {
                name: entry.name.clone(),
                dims,
                n_dims: entry.n_dims as u32,
                ggml_type,
                rel_offset: entry.payload_offset.saturating_sub(data_base_offset),
                abs_file_offset: entry.payload_offset,
                byte_len: entry.payload_byte_len,
            };
            tensors_by_name.insert(entry.name.clone(), desc.clone());

            let make_empty_layer = |layer_idx: usize| LayerBlock {
                layer_idx,
                min_file_offset: u64::MAX,
                max_file_offset: 0,
                total_bytes: 0,
                tensor_names: Vec::new(),
                ffn_glu_tanh,
                ..Default::default()
            };

            if entry.layer_index < 0 {
                match entry.role {
                    TensorRole::TokenEmbd => global_tensors.token_embd = Some(desc),
                    TensorRole::OutputNorm => global_tensors.output_norm = Some(desc),
                    _ if Self::is_token_embd(&entry.name) => global_tensors.token_embd = Some(desc),
                    _ if Self::is_position_embd(&entry.name) => {
                        global_tensors.position_embd = Some(desc)
                    }
                    _ if Self::is_token_embd_norm(&entry.name) => {
                        global_tensors.token_embd_norm = Some(desc)
                    }
                    _ if Self::is_token_embd_norm_bias(&entry.name) => {
                        global_tensors.token_embd_norm_bias = Some(desc)
                    }
                    _ if Self::is_output_norm(&entry.name) => {
                        global_tensors.output_norm = Some(desc)
                    }
                    _ if Self::is_output_norm_bias(&entry.name) => {
                        global_tensors.output_norm_bias = Some(desc)
                    }
                    _ if Self::is_output(&entry.name) => global_tensors.output = Some(desc),
                    _ if Self::is_token_type(&entry.name) => {
                        global_tensors.token_types = Some(desc)
                    }
                    _ => {
                        if entry.modality == ModalityDomain::TextBackbone
                            || entry.modality == ModalityDomain::SharedGlobal
                        {
                            if let Some((layer_idx, suffix)) =
                                Self::extract_layer_and_suffix(&entry.name)
                            {
                                let layer = layer_map
                                    .entry(layer_idx)
                                    .or_insert_with(|| make_empty_layer(layer_idx));
                                match entry.role {
                                    TensorRole::AttnNorm => layer.attn_norm = Some(desc),
                                    TensorRole::AttnQBias => layer.attn_q_bias = Some(desc),
                                    TensorRole::AttnKBias => layer.attn_k_bias = Some(desc),
                                    TensorRole::AttnVBias => layer.attn_v_bias = Some(desc),
                                    TensorRole::AttnQNorm => layer.attn_q_norm = Some(desc),
                                    TensorRole::AttnKNorm => layer.attn_k_norm = Some(desc),
                                    TensorRole::FfnNorm => layer.ffn_norm = Some(desc),
                                    TensorRole::AttnPostNorm => layer.attn_post_norm = Some(desc),
                                    TensorRole::FfnPostNorm => layer.ffn_post_norm = Some(desc),
                                    _ if !Self::assign_layer_tensor_by_suffix(
                                        layer,
                                        suffix,
                                        desc.clone(),
                                    ) =>
                                    {
                                        global_tensors
                                            .other_tensors
                                            .insert(entry.name.clone(), desc);
                                    }
                                    _ => {}
                                }
                                continue;
                            }
                        }
                        global_tensors.other_tensors.insert(entry.name.clone(), desc);
                    }
                }
                continue;
            }

            if entry.modality != ModalityDomain::TextBackbone
                && entry.modality != ModalityDomain::SharedGlobal
            {
                global_tensors.other_tensors.insert(entry.name.clone(), desc);
                continue;
            }

            let layer_idx = entry.layer_index as usize;
            let layer = layer_map
                .entry(layer_idx)
                .or_insert_with(|| make_empty_layer(layer_idx));

            layer.min_file_offset = layer.min_file_offset.min(desc.abs_file_offset);
            let end_offset = desc
                .abs_file_offset
                .checked_add(desc.byte_len)
                .ok_or_else(|| {
                    GeruError::GgufParseError(format!(
                        "Tensor offset overflow for {}",
                        geru_format::sanitize_for_terminal(&entry.name)
                    ))
                })?;
            layer.max_file_offset = layer.max_file_offset.max(end_offset);
            layer.tensor_names.push(entry.name.clone());

            match entry.role {
                TensorRole::AttnNorm => layer.attn_norm = Some(desc),
                TensorRole::AttnQ => layer.attn_q = Some(desc),
                TensorRole::AttnQBias => layer.attn_q_bias = Some(desc),
                TensorRole::AttnK => layer.attn_k = Some(desc),
                TensorRole::AttnKBias => layer.attn_k_bias = Some(desc),
                TensorRole::AttnV => layer.attn_v = Some(desc),
                TensorRole::AttnVBias => layer.attn_v_bias = Some(desc),
                TensorRole::AttnQNorm => layer.attn_q_norm = Some(desc),
                TensorRole::AttnKNorm => layer.attn_k_norm = Some(desc),
                TensorRole::AttnOut => layer.attn_output = Some(desc),
                TensorRole::FfnNorm => layer.ffn_norm = Some(desc),
                TensorRole::FfnGate => layer.ffn_gate = Some(desc),
                TensorRole::FfnUp => layer.ffn_up = Some(desc),
                TensorRole::FfnDown => layer.ffn_down = Some(desc),
                TensorRole::AttnPostNorm => layer.attn_post_norm = Some(desc),
                TensorRole::FfnPostNorm => layer.ffn_post_norm = Some(desc),
                _ => {
                    let mapped = Self::extract_layer_and_suffix(&entry.name)
                        .is_some_and(|(_, suffix)| {
                            Self::assign_layer_tensor_by_suffix(layer, suffix, desc.clone())
                        });
                    if !mapped {
                        layer.other_tensors.insert(entry.name.clone(), desc);
                    }
                }
            }
        }

        let mut layer_indices: Vec<usize> = layer_map.keys().copied().collect();
        layer_indices.sort_unstable();
        let mut layers = Vec::with_capacity(layer_indices.len());
        for idx in layer_indices {
            let mut layer = layer_map.remove(&idx).unwrap();
            if layer.min_file_offset == u64::MAX {
                layer.min_file_offset = 0;
            }
            let span_bytes = layer.max_file_offset.saturating_sub(layer.min_file_offset);
            layer.total_bytes = usize::try_from(span_bytes).map_err(|_| {
                GeruError::GgufParseError(format!("Layer {} span {} overflows usize", idx, span_bytes))
            })?;
            layer.ffn_glu_tanh = ffn_glu_tanh;
            layers.push(layer);
        }

        Self::synthesize_split_qkv_from_fused(&mut layers, &mut tensors_by_name, &hyperparams)?;
        Self::refine_encoder_hyperparams_from_tensors(
            &mut hyperparams,
            &metadata,
            &global_tensors,
            &layers,
            &tensors_by_name,
        );
        if let Some(v) = kv_use_layer_norm {
            hyperparams.use_layer_norm = v;
        }
        if let Some(v) = kv_post_norm {
            hyperparams.post_norm = v;
        }
        if let Some(v) = kv_has_pos_embd {
            hyperparams.has_position_embd = v;
        }
        if let Some(v) = kv_causal {
            hyperparams.default_causal_attention = v;
        }

        Ok(Self {
            metadata,
            hyperparams,
            global_tensors,
            layers,
            tensor_data_base_offset: data_base_offset,
            tensors_by_name,
        })
    }

    /// Synthesizes split `ffn_gate` and `ffn_up` descriptors from interleaved `ffn_gate_up.weight`
    /// twin tensors when opening a `.geru` container on CPU (so CPU `blockq8_for` finds both
    /// matrices keyed at `twin.abs_file_offset` and `twin.abs_file_offset + 2080`).
    pub fn synthesize_cpu_gate_up_from_twins(&mut self) {
        for layer in &mut self.layers {
            if layer.ffn_gate.is_some() || layer.ffn_up.is_some() {
                continue;
            }
            let twin_opt = layer
                .other_tensors
                .iter()
                .find(|(k, _)| k.ends_with(".ffn_gate_up.weight") || k.ends_with("ffn_gate_up.weight"))
                .map(|(_, v)| v.clone());
            let Some(twin) = twin_opt else {
                continue;
            };
            if twin.dims.len() < 2
                || twin.dims[0] == 0
                || twin.dims[1] == 0
                || twin.dims[0] % 128 != 0
                || twin.dims[1] % 32 != 0
                || twin.ggml_type != GgmlType::Q8_0
            {
                continue;
            }
            let in_dim = twin.dims[0];
            let d_ffn = twin.dims[1] / 2;
            let (Ok(in_dim_usize), Ok(d_ffn_usize)) =
                (usize::try_from(in_dim), usize::try_from(d_ffn))
            else {
                continue;
            };
            let Some(min_twin_bytes) =
                crate::requant::gpu_tc_i8_group128_twin_payload_len_checked(in_dim_usize, d_ffn_usize)
                    .and_then(|v| u64::try_from(v).ok())
            else {
                continue;
            };
            if twin.byte_len < min_twin_bytes {
                continue;
            }
            let n_blocks = in_dim / 32;
            let Some(q8_byte_len) = d_ffn
                .checked_mul(n_blocks)
                .and_then(|v| v.checked_mul(34))
            else {
                continue;
            };
            let (Some(up_rel_offset), Some(up_abs_offset)) = (
                twin.rel_offset.checked_add(2080),
                twin.abs_file_offset.checked_add(2080),
            ) else {
                continue;
            };
            let gate_name = format!("blk.{}.ffn_gate.weight", layer.layer_idx);
            let up_name = format!("blk.{}.ffn_up.weight", layer.layer_idx);
            let gate_desc = TensorDesc {
                name: gate_name.clone(),
                dims: vec![in_dim, d_ffn],
                n_dims: 2,
                ggml_type: GgmlType::Q8_0,
                rel_offset: twin.rel_offset,
                abs_file_offset: twin.abs_file_offset,
                byte_len: q8_byte_len,
            };
            let up_desc = TensorDesc {
                name: up_name.clone(),
                dims: vec![in_dim, d_ffn],
                n_dims: 2,
                ggml_type: GgmlType::Q8_0,
                rel_offset: up_rel_offset,
                abs_file_offset: up_abs_offset,
                byte_len: q8_byte_len,
            };
            layer.ffn_gate = Some(gate_desc.clone());
            layer.ffn_up = Some(up_desc.clone());
            self.tensors_by_name.insert(gate_name, gate_desc);
            self.tensors_by_name.insert(up_name, up_desc);
        }
    }

    /// Validated variant of [`Self::synthesize_cpu_gate_up_from_twins`] for `.geru` containers:
    /// verifies that any `ffn_gate_up.weight` twin actually uses `GpuTcI8Group128` +
    /// `TensorRole::FfnGateUpTwin` and covers the synthesized Q8_0 bounds before creating CPU views.
    pub fn synthesize_cpu_gate_up_from_twins_for_view(
        &mut self,
        view: &geru_format::GeruContainerView<'_>,
    ) -> Result<(), GeruError> {
        for layer in &self.layers {
            if layer.ffn_gate.is_some() || layer.ffn_up.is_some() {
                continue;
            }
            let Some((twin_name, twin)) = layer
                .other_tensors
                .iter()
                .find(|(k, _)| k.ends_with(".ffn_gate_up.weight") || k.ends_with("ffn_gate_up.weight"))
            else {
                continue;
            };
            let Some(entry) = view.tensor(twin_name) else {
                continue;
            };
            if entry.encoding != geru_format::StorageEncoding::GpuTcI8Group128
                || entry.role != geru_format::TensorRole::FfnGateUpTwin
            {
                return Err(GeruError::GgufParseError(format!(
                    "Twin tensor '{}' has unsupported encoding/role ({:?}/{:?}) for CPU view synthesis",
                    geru_format::sanitize_for_terminal(twin_name),
                    entry.encoding,
                    entry.role
                )));
            }
            if twin.dims.len() < 2
                || twin.dims[0] == 0
                || twin.dims[1] == 0
                || twin.dims[0] % 128 != 0
                || twin.dims[1] % 32 != 0
            {
                return Err(GeruError::GgufParseError(format!(
                    "Twin tensor '{}' has invalid dimensions {:?} for CPU view synthesis",
                    geru_format::sanitize_for_terminal(twin_name),
                    twin.dims
                )));
            }
            let in_dim = twin.dims[0];
            let d_ffn = twin.dims[1] / 2;
            let (Ok(in_dim_usize), Ok(d_ffn_usize)) =
                (usize::try_from(in_dim), usize::try_from(d_ffn))
            else {
                return Err(GeruError::GgufParseError("Twin dimensions overflow usize".into()));
            };
            let min_twin_bytes =
                crate::requant::gpu_tc_i8_group128_twin_payload_len_checked(in_dim_usize, d_ffn_usize)
                    .and_then(|v| u64::try_from(v).ok())
                    .ok_or_else(|| GeruError::GgufParseError("Twin payload byte length overflow".into()))?;
            let _ = d_ffn
                .checked_mul(in_dim / 32)
                .and_then(|v| v.checked_mul(34))
                .ok_or_else(|| GeruError::GgufParseError("Twin Q8_0 byte length overflow".into()))?;
            let _ = twin
                .rel_offset
                .checked_add(2080)
                .and_then(|_| twin.abs_file_offset.checked_add(2080))
                .ok_or_else(|| GeruError::GgufParseError("Twin offset+length overflow".into()))?;
            if twin.byte_len < min_twin_bytes || entry.payload_byte_len < min_twin_bytes {
                return Err(GeruError::GgufParseError(format!(
                    "Twin tensor '{}' byte_len {} smaller than required minimum {}",
                    geru_format::sanitize_for_terminal(twin_name),
                    twin.byte_len.min(entry.payload_byte_len),
                    min_twin_bytes
                )));
            }
        }
        self.synthesize_cpu_gate_up_from_twins();
        Ok(())
    }

    /// Parses an unmodified GGUF v2 or v3 file directly from any stream satisfying `Read + Seek`.
    pub fn parse_from_reader<R: Read + Seek>(reader: R) -> Result<Self, GeruError> {
        Self::parse(reader)
    }

    /// Parses an unmodified GGUF v2 or v3 file directly from any stream satisfying `Read + Seek`.
    pub fn parse<R: Read + Seek>(mut reader: R) -> Result<Self, GeruError> {
        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic)?;
        if &magic != b"GGUF" {
            return Err(GeruError::GgufParseError(
                "Not a valid GGUF file (magic header mismatch, expected 'GGUF')".to_string(),
            ));
        }

        let start_pos = reader.stream_position()?;
        let file_len = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(start_pos))?;

        let version = reader.read_u32::<LittleEndian>()?;
        if version != 2 && version != 3 {
            return Err(GeruError::GgufParseError(format!(
                "Unsupported GGUF version: {} (requires v2 or v3)",
                version
            )));
        }

        let tensor_count = reader.read_u64::<LittleEndian>()?;
        let metadata_kv_count = reader.read_u64::<LittleEndian>()?;

        if tensor_count > 1_000_000 {
            return Err(GeruError::GgufParseError(format!(
                "tensor_count {} exceeds maximum allowed limit (1,000,000)",
                tensor_count
            )));
        }
        if metadata_kv_count > 1_000_000 {
            return Err(GeruError::GgufParseError(format!(
                "metadata_kv_count {} exceeds maximum allowed limit (1,000,000)",
                metadata_kv_count
            )));
        }

        // 1. Parse Metadata Key-Value pairs under strict stream-bounds and 128 MiB RAM budget
        let mut metadata = GgufMetadata::default();
        let mut meta_ram_remaining = MAX_METADATA_BYTES;
        for _ in 0..metadata_kv_count {
            let key_len_u64 = reader.read_u64::<LittleEndian>()?;
            let key_len = usize::try_from(key_len_u64).map_err(|_| {
                GeruError::GgufParseError(format!("Metadata key length {} overflows usize", key_len_u64))
            })?;
            if key_len > MAX_STRING_LEN {
                return Err(GeruError::GgufParseError(format!(
                    "Metadata key length {} exceeds maximum allowed limit ({} MB)",
                    key_len,
                    MAX_STRING_LEN / (1024 * 1024)
                )));
            }
            let cur_pos = reader.stream_position()?;
            let remaining = file_len.saturating_sub(cur_pos);
            if key_len_u64 > remaining {
                return Err(GeruError::GgufParseError(format!(
                    "Metadata key length {} exceeds remaining stream bytes {}",
                    key_len_u64, remaining
                )));
            }
            Self::consume_meta_budget(
                &mut meta_ram_remaining,
                key_len.saturating_add(std::mem::size_of::<(String, GgufValue)>() + 32),
                "metadata key",
            )?;
            let mut key_buf = vec![0u8; key_len];
            reader.read_exact(&mut key_buf)?;
            let key = String::from_utf8(key_buf).map_err(|_| {
                GeruError::GgufParseError("Metadata key contains invalid UTF-8".to_string())
            })?;

            let val_type = reader.read_u32::<LittleEndian>()?;
            let value = Self::parse_value(&mut reader, val_type, 0, file_len, &mut meta_ram_remaining)?;
            metadata.values.insert(key, value);
        }

        // 2. Parse Tensor Information Table
        let tensor_cap = usize::try_from(tensor_count).unwrap_or(4096).min(4096);
        let mut raw_tensors = Vec::with_capacity(tensor_cap);
        for _ in 0..tensor_count {
            let name_len_u64 = reader.read_u64::<LittleEndian>()?;
            let name_len = usize::try_from(name_len_u64).map_err(|_| {
                GeruError::GgufParseError(format!("Tensor name length {} overflows usize", name_len_u64))
            })?;
            if name_len > MAX_TENSOR_NAME_LEN {
                return Err(GeruError::GgufParseError(format!(
                    "Tensor name length {} exceeds maximum allowed limit ({} bytes)",
                    name_len,
                    MAX_TENSOR_NAME_LEN
                )));
            }
            let cur_pos = reader.stream_position()?;
            let remaining = file_len.saturating_sub(cur_pos);
            if name_len_u64 > remaining {
                return Err(GeruError::GgufParseError(format!(
                    "Tensor name length {} exceeds remaining stream bytes {}",
                    name_len_u64, remaining
                )));
            }
            Self::consume_meta_budget(
                &mut meta_ram_remaining,
                name_len.saturating_add(std::mem::size_of::<TensorDesc>() + 128),
                "tensor table entry",
            )?;
            let mut name_buf = vec![0u8; name_len];
            reader.read_exact(&mut name_buf)?;
            let name = String::from_utf8(name_buf).map_err(|_| {
                GeruError::GgufParseError("Tensor name contains invalid UTF-8".to_string())
            })?;

            let n_dims = reader.read_u32::<LittleEndian>()?;
            if n_dims == 0 || n_dims > 4 {
                return Err(GeruError::GgufParseError(format!(
                    "Invalid tensor dimensions {}: n_dims must be between 1 and 4",
                    n_dims
                )));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            let mut total_elements = 1usize;
            for _ in 0..n_dims {
                let d = reader.read_u64::<LittleEndian>()?;
                if d == 0 {
                    return Err(GeruError::GgufParseError(format!(
                        "Invalid zero dimension in tensor {}",
                        geru_format::sanitize_for_terminal(&name)
                    )));
                }
                let d_usize = usize::try_from(d).map_err(|_| {
                    GeruError::GgufParseError(format!(
                        "Dimension overflow in tensor {}",
                        geru_format::sanitize_for_terminal(&name)
                    ))
                })?;
                dims.push(d);
                total_elements = total_elements.checked_mul(d_usize).ok_or_else(|| {
                    GeruError::GgufParseError(format!(
                        "Dimension overflow in tensor {}",
                        geru_format::sanitize_for_terminal(&name)
                    ))
                })?;
            }

            let type_id = reader.read_u32::<LittleEndian>()?;
            let ggml_type = GgmlType::from_u32(type_id)?;
            let rel_offset = reader.read_u64::<LittleEndian>()?;
            let byte_len = ggml_type
                .checked_byte_size_for_elements(total_elements)
                .ok_or_else(|| {
                    GeruError::GgufParseError(format!(
                        "Byte size overflow in tensor {}",
                        geru_format::sanitize_for_terminal(&name)
                    ))
                })? as u64;

            raw_tensors.push((name, dims, n_dims, ggml_type, rel_offset, byte_len));
        }

        // Align current reader position to data alignment boundary (default 32 bytes)
        let alignment = metadata.get_u64("general.alignment").unwrap_or(32);
        if !alignment.is_power_of_two() || alignment > 1_048_576 {
            return Err(GeruError::GgufParseError(format!(
                "Invalid alignment {}: must be a power of two and <= 1,048,576",
                alignment
            )));
        }
        let curr_pos = reader.stream_position()?;
        let data_base_offset = curr_pos
            .checked_add(alignment - 1)
            .map(|v| v & !(alignment - 1))
            .ok_or_else(|| GeruError::GgufParseError("Data base offset overflow".to_string()))?;
        if !raw_tensors.is_empty() && data_base_offset > file_len {
            return Err(GeruError::GgufParseError(format!(
                "Data base offset {} exceeds stream length {}",
                data_base_offset, file_len
            )));
        }

        // 3. Resolve Tensor Descriptors and group by Global vs Per-Layer
        let mut tensors_by_name = HashMap::with_capacity(raw_tensors.len().min(4096));
        let mut global_tensors = GlobalTensors::default();
        let mut layer_map: HashMap<usize, LayerBlock> = HashMap::new();

        for (name, dims, n_dims, ggml_type, rel_offset, byte_len) in raw_tensors {
            if tensors_by_name.contains_key(&name) {
                return Err(GeruError::GgufParseError(format!(
                    "Duplicate tensor name '{}' in GGUF tensor table",
                    geru_format::sanitize_for_terminal(&name)
                )));
            }
            let abs_file_offset = data_base_offset
                .checked_add(rel_offset)
                .ok_or_else(|| {
                    GeruError::GgufParseError(format!(
                        "Offset overflow for tensor {}",
                        geru_format::sanitize_for_terminal(&name)
                    ))
                })?;
            let end_offset = abs_file_offset
                .checked_add(byte_len)
                .ok_or_else(|| {
                    GeruError::GgufParseError(format!(
                        "End offset overflow for tensor {}",
                        geru_format::sanitize_for_terminal(&name)
                    ))
                })?;
            if end_offset > file_len {
                return Err(GeruError::GgufParseError(format!(
                    "Tensor '{}' span [{}..{}) exceeds stream length {}",
                    geru_format::sanitize_for_terminal(&name),
                    abs_file_offset,
                    end_offset,
                    file_len
                )));
            }
            let desc = TensorDesc {
                name: name.clone(),
                dims,
                n_dims,
                ggml_type,
                rel_offset,
                abs_file_offset,
                byte_len,
            };

            tensors_by_name.insert(name.clone(), desc.clone());

            // Check if this is a global tensor
            if Self::is_token_embd(&name) {
                global_tensors.token_embd = Some(desc.clone());
            } else if Self::is_position_embd(&name) {
                global_tensors.position_embd = Some(desc.clone());
            } else if Self::is_token_embd_norm(&name) {
                global_tensors.token_embd_norm = Some(desc.clone());
            } else if Self::is_token_embd_norm_bias(&name) {
                global_tensors.token_embd_norm_bias = Some(desc.clone());
            } else if Self::is_output_norm(&name) {
                global_tensors.output_norm = Some(desc.clone());
            } else if Self::is_output_norm_bias(&name) {
                global_tensors.output_norm_bias = Some(desc.clone());
            } else if Self::is_output(&name) {
                global_tensors.output = Some(desc.clone());
            } else if Self::is_token_type(&name) {
                global_tensors.token_types = Some(desc.clone());
            }

            // Check if this tensor belongs to a layer block
            if let Some((layer_idx, suffix)) = Self::extract_layer_and_suffix(&name) {
                let layer = layer_map.entry(layer_idx).or_insert_with(|| LayerBlock {
                    layer_idx,
                    min_file_offset: u64::MAX,
                    max_file_offset: 0,
                    total_bytes: 0,
                    tensor_names: Vec::new(),
                    ..Default::default()
                });

                layer.min_file_offset = layer.min_file_offset.min(abs_file_offset);
                layer.max_file_offset = layer.max_file_offset.max(end_offset);
                layer.tensor_names.push(name.clone());

                if !Self::assign_layer_tensor_by_suffix(layer, suffix, desc.clone()) {
                    layer.other_tensors.insert(name.clone(), desc);
                }
            } else if !Self::is_global_tensor(&name) {
                global_tensors.other_tensors.insert(name.clone(), desc);
            }
        }

        // Reject overlapping tensor byte spans in O(N log N) without cloning tensor names.
        let mut tensor_spans: Vec<(u64, u64, &str)> = tensors_by_name
            .values()
            .map(|d| (d.abs_file_offset, d.abs_file_offset + d.byte_len, d.name.as_str()))
            .collect();
        tensor_spans.sort_unstable_by_key(|&(start, end, _)| (start, end));
        for win in tensor_spans.windows(2) {
            let (s1, e1, n1) = win[0];
            let (s2, _e2, n2) = win[1];
            if s2 < e1 {
                return Err(GeruError::GgufParseError(format!(
                    "Overlapping tensor byte spans: '{}' [{}..{}) overlaps '{}' at {}",
                    geru_format::sanitize_for_terminal(n1),
                    s1,
                    e1,
                    geru_format::sanitize_for_terminal(n2),
                    s2
                )));
            }
        }

        // Finalize layer blocks in ascending order of layer_idx
        let mut layer_indices: Vec<usize> = layer_map.keys().copied().collect();
        layer_indices.sort_unstable();

        let mut layers = Vec::with_capacity(layer_indices.len().min(4096));
        for idx in layer_indices {
            let mut layer = layer_map.remove(&idx).unwrap();
            if layer.min_file_offset == u64::MAX {
                layer.min_file_offset = 0;
            }
            let span_bytes = layer.max_file_offset.saturating_sub(layer.min_file_offset);
            layer.total_bytes = usize::try_from(span_bytes).map_err(|_| {
                GeruError::GgufParseError(format!("Layer {} span {} overflows usize", idx, span_bytes))
            })?;
            layers.push(layer);
        }

        // 4. Resolve Model Hyperparameters
        let mut hyperparams = Self::extract_hyperparams(&metadata, layers.len())?;
        Self::synthesize_split_qkv_from_fused(&mut layers, &mut tensors_by_name, &hyperparams)?;
        Self::refine_encoder_hyperparams_from_tensors(
            &mut hyperparams,
            &metadata,
            &global_tensors,
            &layers,
            &tensors_by_name,
        );

        // Propagate the arch-conditional FFN gate activation to every
        // layer block (kernel-level epilogue dispatch reads this per layer).
        let ffn_glu_tanh = hyperparams.ffn_glu_tanh;
        for layer in &mut layers {
            layer.ffn_glu_tanh = ffn_glu_tanh;
        }

        Ok(Self {
            metadata,
            hyperparams,
            global_tensors,
            layers,
            tensor_data_base_offset: data_base_offset,
            tensors_by_name,
        })
    }

    /// Extracts and validates canonical model hyperparameters from GGUF metadata.
    pub fn extract_hyperparams(metadata: &GgufMetadata, discovered_layer_count: usize) -> Result<ModelHyperparams, GeruError> {
        let architecture = metadata
            .get_str("general.architecture")
            .unwrap_or("qwen2")
            .to_string();

        let block_count = metadata
            .get_usize(&format!("{}.block_count", architecture))
            .or_else(|| metadata.get_usize("general.block_count"))
            .unwrap_or(if discovered_layer_count > 0 { discovered_layer_count } else { 36 });

        let embedding_length = metadata
            .get_usize(&format!("{}.embedding_length", architecture))
            .or_else(|| metadata.get_usize("general.embedding_length"))
            .unwrap_or(2560);

        let feed_forward_length = match metadata
            .get_usize(&format!("{}.feed_forward_length", architecture))
            .or_else(|| metadata.get_usize("general.feed_forward_length"))
        {
            Some(v) => v,
            None => embedding_length
                .checked_mul(8)
                .ok_or_else(|| {
                    GeruError::InvalidConfig(
                        "Invalid hyperparameter: embedding_length * 8 overflows usize".to_string(),
                    )
                })?
                / 3,
        };

        let head_count = metadata
            .get_usize(&format!("{}.attention.head_count", architecture))
            .or_else(|| metadata.get_usize("general.attention.head_count"))
            .unwrap_or_else(|| {
                if architecture.starts_with("qwen3") {
                    32
                } else if embedding_length.is_multiple_of(128) {
                    (embedding_length / 128).max(1)
                } else {
                    (embedding_length / 64).max(1)
                }
            });

        let head_count_kv = metadata
            .get_usize(&format!("{}.attention.head_count_kv", architecture))
            .or_else(|| metadata.get_usize("general.attention.head_count_kv"))
            .unwrap_or(head_count);

        let head_dim = metadata
            .get_usize(&format!("{}.attention.key_length", architecture))
            .or_else(|| metadata.get_usize(&format!("{}.attention.head_dim", architecture)))
            .unwrap_or_else(|| {
                if architecture.starts_with("qwen3") {
                    128
                } else if head_count > 0 && embedding_length.is_multiple_of(head_count) {
                    embedding_length / head_count
                } else {
                    128
                }
            });

        let rms_norm_eps = metadata
            .get_f32(&format!("{}.attention.layer_norm_rms_epsilon", architecture))
            .or_else(|| metadata.get_f32(&format!("{}.attention.layer_norm_epsilon", architecture)))
            .unwrap_or(1e-6);

        let rope_freq_base = metadata
            .get_f32(&format!("{}.rope.freq_base", architecture))
            .unwrap_or_else(|| {
                if architecture.starts_with("qwen") {
                    1_000_000.0
                } else {
                    10_000.0
                }
            });

        let context_length = metadata
            .get_usize(&format!("{}.context_length", architecture))
            .unwrap_or(32768);

        let pooling_type = match metadata
            .get_u32("general.pooling_type")
            .or_else(|| metadata.get_u32(&format!("{}.pooling_type", architecture)))
        {
            Some(0) => PoolingType::None,
            Some(1) => PoolingType::Mean,
            Some(2) => PoolingType::Cls,
            Some(3) => PoolingType::LastToken,
            _ => {
                if Self::is_encoder_architecture(&architecture.to_ascii_lowercase()) {
                    PoolingType::Mean
                } else {
                    PoolingType::LastToken
                }
            }
        };

        let rope_neox = metadata
            .get_bool(&format!("{}.rope.neox", architecture))
            .or_else(|| metadata.get_bool("general.rope.neox"))
            .unwrap_or_else(|| {
                if architecture.starts_with("qwen") {
                    true
                } else if architecture.starts_with("llama") {
                    false
                } else {
                    true
                }
            });

        // Model hyperparameter validation
        let d_model = embedding_length;
        let ffn_dim = feed_forward_length;
        let n_heads = head_count;
        let n_kv_heads = head_count_kv;

        validate_model_hyperparams(
            block_count,
            d_model,
            ffn_dim,
            n_heads,
            n_kv_heads,
            head_dim,
            context_length,
            rms_norm_eps,
            rope_freq_base,
        )?;

        // Arch-conditional Gemma-family semantics. ONLY the `gemma*`
        // architecture string turns these on; Qwen3/LLaMA/BERT paths are untouched
        // so the F16 / Q8R / 0.6B / 4B kernels keep byte-identical behavior.
        let is_gemma = architecture.starts_with("gemma");
        let norm_plus_one = is_gemma;
        let embed_scale = if is_gemma {
            (d_model as f32).sqrt()
        } else {
            1.0
        };
        let ffn_glu_tanh = is_gemma;

        let arch_lc = architecture.to_ascii_lowercase();
        let is_encoder_arch = Self::is_encoder_architecture(&arch_lc);
        let default_causal_attention = metadata
            .get_bool(&format!("{}.attention.causal", architecture))
            .or_else(|| metadata.get_bool("general.attention.causal"))
            .unwrap_or(!is_encoder_arch);

        Ok(ModelHyperparams {
            architecture,
            block_count,
            embedding_length,
            feed_forward_length,
            head_count,
            head_count_kv,
            head_dim,
            rms_norm_eps,
            rope_freq_base,
            context_length,
            pooling_type,
            rope_neox,
            norm_plus_one,
            embed_scale,
            ffn_glu_tanh,
            use_layer_norm: is_encoder_arch && !arch_lc.contains("nomic"),
            post_norm: false,
            has_position_embd: false,
            default_causal_attention,
        })
    }

    /// Resolves canonical model hyperparameters from GGUF metadata with safe defaults.
    pub fn resolve_hyperparams(metadata: &GgufMetadata, discovered_layer_count: usize) -> ModelHyperparams {
        Self::extract_hyperparams(metadata, discovered_layer_count).unwrap_or_else(|_| ModelHyperparams {
            architecture: "qwen2".to_string(),
            block_count: discovered_layer_count.max(1),
            embedding_length: 2560,
            feed_forward_length: 6826,
            head_count: 20,
            head_count_kv: 4,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rope_freq_base: 1_000_000.0,
            context_length: 32768,
            pooling_type: PoolingType::LastToken,
            rope_neox: true,
            norm_plus_one: false,
            embed_scale: 1.0,
            ffn_glu_tanh: false,
            use_layer_norm: false,
            post_norm: false,
            has_position_embd: false,
            default_causal_attention: true,
        })
    }

    #[inline]
    fn is_encoder_architecture(arch_lc: &str) -> bool {
        arch_lc.contains("bert")
            || arch_lc.starts_with("bge")
            || arch_lc.contains("roberta")
            || arch_lc.contains("xlm-roberta")
    }

    fn refine_encoder_hyperparams_from_tensors(
        hp: &mut ModelHyperparams,
        metadata: &GgufMetadata,
        global_tensors: &GlobalTensors,
        layers: &[LayerBlock],
        tensors_by_name: &HashMap<String, TensorDesc>,
    ) {
        hp.has_position_embd = global_tensors.position_embd.is_some();
        let has_norm_bias = global_tensors.token_embd_norm_bias.is_some()
            || global_tensors.output_norm_bias.is_some()
            || layers.iter().any(|l| {
                l.attn_norm_bias.is_some()
                    || l.ffn_norm_bias.is_some()
                    || l.attn_post_norm_bias.is_some()
                    || l.ffn_post_norm_bias.is_some()
            });
        let arch = &hp.architecture;
        let arch_lc = arch.to_ascii_lowercase();
        let has_rms_eps = metadata
            .get_f32(&format!("{}.attention.layer_norm_rms_epsilon", arch))
            .is_some();
        let has_ln_eps = metadata
            .get_f32(&format!("{}.attention.layer_norm_epsilon", arch))
            .is_some();
        hp.use_layer_norm = metadata
            .get_bool(&format!("{}.use_layer_norm", arch))
            .unwrap_or_else(|| {
                has_norm_bias
                    || global_tensors.token_embd_norm.is_some()
                    || (Self::is_encoder_architecture(&arch_lc) && (!has_rms_eps || has_ln_eps))
            });
        let has_post_norm_names = tensors_by_name
            .keys()
            .any(|k| k.ends_with("attn_output_norm.weight") || k.ends_with("layer_output_norm.weight"));
        hp.post_norm = metadata
            .get_bool(&format!("{}.post_norm", arch))
            .unwrap_or_else(|| {
                has_post_norm_names
                    || (Self::is_encoder_architecture(&arch_lc) && global_tensors.token_embd_norm.is_some())
            });
    }

    fn is_fused_qkv_weight_suffix(suffix: &str) -> bool {
        matches!(
            suffix,
            "attn_qkv.weight"
                | "attention.wqkv.weight"
                | "attn.Wqkv.weight"
                | "self_attn.qkv_proj.weight"
        )
    }

    fn is_fused_qkv_bias_suffix(suffix: &str) -> bool {
        matches!(
            suffix,
            "attn_qkv.bias"
                | "attention.wqkv.bias"
                | "attn.Wqkv.bias"
                | "self_attn.qkv_proj.bias"
        )
    }

    /// Splits fused Nomic-BERT / community `attn_qkv.weight` (`[d_model, q_dim + 2*kv_dim]`)
    /// and `attn_qkv.bias` (`[q_dim + 2*kv_dim]`) tensors into disjoint `TensorDesc` sub-slices
    /// for `attn_q`, `attn_k`, `attn_v` (and corresponding biases) so all CPU/CUDA/Vulkan paths
    /// consume them uniformly without double-counting layer bytes.
    fn synthesize_split_qkv_from_fused(
        layers: &mut [LayerBlock],
        tensors_by_name: &mut HashMap<String, TensorDesc>,
        hp: &ModelHyperparams,
    ) -> Result<(), GeruError> {
        let d_model = hp.embedding_length;
        let q_dim = hp.head_count.checked_mul(hp.head_dim).ok_or_else(|| {
            GeruError::InvalidConfig("q_dim overflow in fused QKV check".to_string())
        })?;
        let kv_dim = hp.head_count_kv.checked_mul(hp.head_dim).ok_or_else(|| {
            GeruError::InvalidConfig("kv_dim overflow in fused QKV check".to_string())
        })?;
        let qkv_out_dim = kv_dim
            .checked_mul(2)
            .and_then(|v| q_dim.checked_add(v))
            .ok_or_else(|| {
                GeruError::InvalidConfig("qkv_out_dim overflow in fused QKV check".to_string())
            })?;

        for layer in layers.iter_mut() {
            if layer.attn_q.is_none() && layer.attn_k.is_none() && layer.attn_v.is_none() {
                let fused_w_key = layer
                    .other_tensors
                    .keys()
                    .find(|k| {
                        Self::extract_layer_and_suffix(k)
                            .is_some_and(|(_, suf)| Self::is_fused_qkv_weight_suffix(suf))
                    })
                    .cloned();
                if let Some(fkey) = fused_w_key {
                    let fused = layer.other_tensors.remove(&fkey).unwrap();
                    if fused.dims.len() != 2
                        || fused.dims[0] != d_model as u64
                        || fused.dims[1] != qkv_out_dim as u64
                    {
                        return Err(GeruError::GgufParseError(format!(
                            "Layer {} fused QKV weight '{}' has dims {:?}, expected [{}, {}]",
                            layer.layer_idx,
                            geru_format::sanitize_for_terminal(&fkey),
                            fused.dims,
                            d_model,
                            qkv_out_dim
                        )));
                    }
                    let blk_elems = fused.ggml_type.block_elements();
                    if !d_model.is_multiple_of(blk_elems) {
                        return Err(GeruError::GgufParseError(format!(
                            "Layer {} fused QKV weight '{}' d_model={} not divisible by {:?} block size {}",
                            layer.layer_idx,
                            geru_format::sanitize_for_terminal(&fkey),
                            d_model,
                            fused.ggml_type,
                            blk_elems
                        )));
                    }
                    let q_bytes = fused
                        .ggml_type
                        .checked_byte_size_for_elements(d_model.saturating_mul(q_dim))
                        .ok_or_else(|| {
                            GeruError::GgufParseError(format!(
                                "Q slice byte size overflow for {}",
                                geru_format::sanitize_for_terminal(&fkey)
                            ))
                        })? as u64;
                    let k_bytes = fused
                        .ggml_type
                        .checked_byte_size_for_elements(d_model.saturating_mul(kv_dim))
                        .ok_or_else(|| {
                            GeruError::GgufParseError(format!(
                                "K slice byte size overflow for {}",
                                geru_format::sanitize_for_terminal(&fkey)
                            ))
                        })? as u64;
                    let v_bytes = fused
                        .ggml_type
                        .checked_byte_size_for_elements(d_model.saturating_mul(kv_dim))
                        .ok_or_else(|| {
                            GeruError::GgufParseError(format!(
                                "V slice byte size overflow for {}",
                                geru_format::sanitize_for_terminal(&fkey)
                            ))
                        })? as u64;
                    let total_needed = q_bytes.saturating_add(k_bytes).saturating_add(v_bytes);
                    if total_needed > fused.byte_len {
                        return Err(GeruError::GgufParseError(format!(
                            "Layer {} fused QKV weight '{}' byte_len {} < expected split size {}",
                            layer.layer_idx,
                            geru_format::sanitize_for_terminal(&fkey),
                            fused.byte_len,
                            total_needed
                        )));
                    }

                    let q_name = format!("blk.{}.attn_q.weight", layer.layer_idx);
                    let k_name = format!("blk.{}.attn_k.weight", layer.layer_idx);
                    let v_name = format!("blk.{}.attn_v.weight", layer.layer_idx);
                    let q_desc = TensorDesc {
                        name: q_name.clone(),
                        dims: vec![d_model as u64, q_dim as u64],
                        n_dims: 2,
                        ggml_type: fused.ggml_type,
                        rel_offset: fused.rel_offset,
                        abs_file_offset: fused.abs_file_offset,
                        byte_len: q_bytes,
                    };
                    let k_desc = TensorDesc {
                        name: k_name.clone(),
                        dims: vec![d_model as u64, kv_dim as u64],
                        n_dims: 2,
                        ggml_type: fused.ggml_type,
                        rel_offset: fused.rel_offset + q_bytes,
                        abs_file_offset: fused.abs_file_offset + q_bytes,
                        byte_len: k_bytes,
                    };
                    let v_desc = TensorDesc {
                        name: v_name.clone(),
                        dims: vec![d_model as u64, kv_dim as u64],
                        n_dims: 2,
                        ggml_type: fused.ggml_type,
                        rel_offset: fused.rel_offset + q_bytes + k_bytes,
                        abs_file_offset: fused.abs_file_offset + q_bytes + k_bytes,
                        byte_len: v_bytes,
                    };
                    layer.attn_q = Some(q_desc.clone());
                    layer.attn_k = Some(k_desc.clone());
                    layer.attn_v = Some(v_desc.clone());
                    tensors_by_name.insert(q_name, q_desc);
                    tensors_by_name.insert(k_name, k_desc);
                    tensors_by_name.insert(v_name, v_desc);
                }
            }

            if layer.attn_q_bias.is_none()
                && layer.attn_k_bias.is_none()
                && layer.attn_v_bias.is_none()
            {
                let fused_b_key = layer
                    .other_tensors
                    .keys()
                    .find(|k| {
                        Self::extract_layer_and_suffix(k)
                            .is_some_and(|(_, suf)| Self::is_fused_qkv_bias_suffix(suf))
                    })
                    .cloned();
                if let Some(bkey) = fused_b_key {
                    let fused_b = layer.other_tensors.remove(&bkey).unwrap();
                    if fused_b.num_elements() != qkv_out_dim {
                        return Err(GeruError::GgufParseError(format!(
                            "Layer {} fused QKV bias '{}' has {} elements, expected {}",
                            layer.layer_idx,
                            geru_format::sanitize_for_terminal(&bkey),
                            fused_b.num_elements(),
                            qkv_out_dim
                        )));
                    }
                    let blk_elems = fused_b.ggml_type.block_elements();
                    if !q_dim.is_multiple_of(blk_elems) || !kv_dim.is_multiple_of(blk_elems) {
                        return Err(GeruError::GgufParseError(format!(
                            "Layer {} fused QKV bias '{}' dims ({}, {}) not divisible by {:?} block size {}",
                            layer.layer_idx,
                            geru_format::sanitize_for_terminal(&bkey),
                            q_dim,
                            kv_dim,
                            fused_b.ggml_type,
                            blk_elems
                        )));
                    }
                    let qb_bytes = fused_b
                        .ggml_type
                        .checked_byte_size_for_elements(q_dim)
                        .ok_or_else(|| {
                            GeruError::GgufParseError(format!(
                                "Q bias slice overflow for {}",
                                geru_format::sanitize_for_terminal(&bkey)
                            ))
                        })? as u64;
                    let kb_bytes = fused_b
                        .ggml_type
                        .checked_byte_size_for_elements(kv_dim)
                        .ok_or_else(|| {
                            GeruError::GgufParseError(format!(
                                "K bias slice overflow for {}",
                                geru_format::sanitize_for_terminal(&bkey)
                            ))
                        })? as u64;
                    let vb_bytes = fused_b
                        .ggml_type
                        .checked_byte_size_for_elements(kv_dim)
                        .ok_or_else(|| {
                            GeruError::GgufParseError(format!(
                                "V bias slice overflow for {}",
                                geru_format::sanitize_for_terminal(&bkey)
                            ))
                        })? as u64;
                    let total_b = qb_bytes.saturating_add(kb_bytes).saturating_add(vb_bytes);
                    if total_b > fused_b.byte_len {
                        return Err(GeruError::GgufParseError(format!(
                            "Layer {} fused QKV bias '{}' byte_len {} < expected split size {}",
                            layer.layer_idx,
                            geru_format::sanitize_for_terminal(&bkey),
                            fused_b.byte_len,
                            total_b
                        )));
                    }

                    let qb_name = format!("blk.{}.attn_q.bias", layer.layer_idx);
                    let kb_name = format!("blk.{}.attn_k.bias", layer.layer_idx);
                    let vb_name = format!("blk.{}.attn_v.bias", layer.layer_idx);
                    let qb_desc = TensorDesc {
                        name: qb_name.clone(),
                        dims: vec![q_dim as u64],
                        n_dims: 1,
                        ggml_type: fused_b.ggml_type,
                        rel_offset: fused_b.rel_offset,
                        abs_file_offset: fused_b.abs_file_offset,
                        byte_len: qb_bytes,
                    };
                    let kb_desc = TensorDesc {
                        name: kb_name.clone(),
                        dims: vec![kv_dim as u64],
                        n_dims: 1,
                        ggml_type: fused_b.ggml_type,
                        rel_offset: fused_b.rel_offset + qb_bytes,
                        abs_file_offset: fused_b.abs_file_offset + qb_bytes,
                        byte_len: kb_bytes,
                    };
                    let vb_desc = TensorDesc {
                        name: vb_name.clone(),
                        dims: vec![kv_dim as u64],
                        n_dims: 1,
                        ggml_type: fused_b.ggml_type,
                        rel_offset: fused_b.rel_offset + qb_bytes + kb_bytes,
                        abs_file_offset: fused_b.abs_file_offset + qb_bytes + kb_bytes,
                        byte_len: vb_bytes,
                    };
                    layer.attn_q_bias = Some(qb_desc.clone());
                    layer.attn_k_bias = Some(kb_desc.clone());
                    layer.attn_v_bias = Some(vb_desc.clone());
                    tensors_by_name.insert(qb_name, qb_desc);
                    tensors_by_name.insert(kb_name, kb_desc);
                    tensors_by_name.insert(vb_name, vb_desc);
                }
            }
        }
        Ok(())
    }

    fn assign_layer_tensor_by_suffix(
        layer: &mut LayerBlock,
        suffix: &str,
        desc: TensorDesc,
    ) -> bool {
        match suffix {
            "attn_norm.weight"
            | "input_layernorm.weight"
            | "attention_norm.weight"
            | "attn_output_norm.weight" => layer.attn_norm = Some(desc),
            "attn_norm.bias"
            | "input_layernorm.bias"
            | "attention_norm.bias"
            | "attn_output_norm.bias" => layer.attn_norm_bias = Some(desc),
            "attn_q.weight" | "attention.wq.weight" | "self_attn.q_proj.weight" => {
                layer.attn_q = Some(desc)
            }
            "attn_q.bias" | "attention.wq.bias" | "self_attn.q_proj.bias" => {
                layer.attn_q_bias = Some(desc)
            }
            "attn_k.weight" | "attention.wk.weight" | "self_attn.k_proj.weight" => {
                layer.attn_k = Some(desc)
            }
            "attn_k.bias" | "attention.wk.bias" | "self_attn.k_proj.bias" => {
                layer.attn_k_bias = Some(desc)
            }
            "attn_v.weight" | "attention.wv.weight" | "self_attn.v_proj.weight" => {
                layer.attn_v = Some(desc)
            }
            "attn_v.bias" | "attention.wv.bias" | "self_attn.v_proj.bias" => {
                layer.attn_v_bias = Some(desc)
            }
            "attn_q_norm.weight" | "attention.q_norm.weight" | "self_attn.q_norm.weight" => {
                layer.attn_q_norm = Some(desc)
            }
            "attn_k_norm.weight" | "attention.k_norm.weight" | "self_attn.k_norm.weight" => {
                layer.attn_k_norm = Some(desc)
            }
            "attn_output.weight" | "attention.wo.weight" | "self_attn.o_proj.weight" => {
                layer.attn_output = Some(desc)
            }
            "attn_output.bias" | "attention.wo.bias" | "self_attn.o_proj.bias" => {
                layer.attn_output_bias = Some(desc)
            }
            "ffn_norm.weight"
            | "post_attention_layernorm.weight"
            | "layer_output_norm.weight" => layer.ffn_norm = Some(desc),
            "ffn_norm.bias" | "post_attention_layernorm.bias" | "layer_output_norm.bias" => {
                layer.ffn_norm_bias = Some(desc)
            }
            "ffn_gate.weight" | "feed_forward.w1.weight" | "mlp.gate_proj.weight" => {
                layer.ffn_gate = Some(desc)
            }
            "ffn_up.weight" | "feed_forward.w3.weight" | "mlp.up_proj.weight" => {
                layer.ffn_up = Some(desc)
            }
            "ffn_up.bias" | "feed_forward.w3.bias" | "mlp.up_proj.bias" => {
                layer.ffn_up_bias = Some(desc)
            }
            "ffn_down.weight" | "feed_forward.w2.weight" | "mlp.down_proj.weight" => {
                layer.ffn_down = Some(desc)
            }
            "ffn_down.bias" | "feed_forward.w2.bias" | "mlp.down_proj.bias" => {
                layer.ffn_down_bias = Some(desc)
            }
            "post_attention_norm.weight" => layer.attn_post_norm = Some(desc),
            "post_attention_norm.bias" => layer.attn_post_norm_bias = Some(desc),
            "post_ffw_norm.weight" | "post_feedforward_layernorm.weight" => {
                layer.ffn_post_norm = Some(desc)
            }
            "post_ffw_norm.bias" | "post_feedforward_layernorm.bias" => {
                layer.ffn_post_norm_bias = Some(desc)
            }
            _ => return false,
        }
        true
    }

    /// Identifies the layer index and tensor suffix from standard GGUF naming schemes.
    /// Handles `blk.{i}.*`, `layers.{i}.*`, and `model.layers.{i}.*`.
    fn extract_layer_and_suffix(name: &str) -> Option<(usize, &str)> {
        let max_layer = geru_format::MAX_LAYER_INDEX as usize;
        if let Some(pos) = name.find("blk.") {
            let sub = &name[pos + 4..];
            if let Some(dot) = sub.find('.') {
                if let Ok(idx) = sub[..dot].parse::<usize>() {
                    if idx <= max_layer {
                        return Some((idx, &sub[dot + 1..]));
                    }
                }
            }
        }
        if let Some(pos) = name.find("layers.") {
            let sub = &name[pos + 7..];
            if let Some(dot) = sub.find('.') {
                if let Ok(idx) = sub[..dot].parse::<usize>() {
                    if idx <= max_layer {
                        return Some((idx, &sub[dot + 1..]));
                    }
                }
            }
        }
        None
    }

    fn is_token_embd(name: &str) -> bool {
        name == "token_embd.weight"
            || name == "model.embed_tokens.weight"
            || name == "embeddings.word_embeddings.weight"
            || name == "bert.embeddings.word_embeddings.weight"
    }

    fn is_output_norm(name: &str) -> bool {
        name == "output_norm.weight"
            || name == "model.norm.weight"
            || name == "cls.predictions.transform.LayerNorm.weight"
    }

    fn is_output_norm_bias(name: &str) -> bool {
        name == "output_norm.bias"
            || name == "model.norm.bias"
            || name == "cls.predictions.transform.LayerNorm.bias"
    }

    fn is_position_embd(name: &str) -> bool {
        name == "position_embd.weight"
            || name == "embeddings.position_embeddings.weight"
            || name == "bert.embeddings.position_embeddings.weight"
    }

    fn is_token_embd_norm(name: &str) -> bool {
        name == "token_embd_norm.weight"
            || name == "embeddings.LayerNorm.weight"
            || name == "bert.embeddings.LayerNorm.weight"
    }

    fn is_token_embd_norm_bias(name: &str) -> bool {
        name == "token_embd_norm.bias"
            || name == "embeddings.LayerNorm.bias"
            || name == "bert.embeddings.LayerNorm.bias"
    }

    fn is_output(name: &str) -> bool {
        name == "output.weight" || name == "lm_head.weight"
    }

    fn is_token_type(name: &str) -> bool {
        name == "token_type_embd.weight"
            || name == "token_types.weight"
            || name == "embeddings.token_type_embeddings.weight"
            || name == "bert.embeddings.token_type_embeddings.weight"
    }

    fn is_global_tensor(name: &str) -> bool {
        Self::is_token_embd(name)
            || Self::is_position_embd(name)
            || Self::is_token_embd_norm(name)
            || Self::is_token_embd_norm_bias(name)
            || Self::is_output_norm(name)
            || Self::is_output_norm_bias(name)
            || Self::is_output(name)
            || Self::is_token_type(name)
    }

    fn consume_meta_budget(remaining: &mut usize, bytes: usize, what: &str) -> Result<(), GeruError> {
        *remaining = remaining.checked_sub(bytes).ok_or_else(|| {
            GeruError::GgufParseError(format!(
                "GGUF aggregate metadata memory budget ({} MiB) exceeded while reading {}",
                MAX_METADATA_BYTES / (1024 * 1024),
                what
            ))
        })?;
        Ok(())
    }

    fn min_element_disk_bytes(val_type: u32) -> Result<u64, GeruError> {
        match val_type {
            0 | 1 | 7 => Ok(1),
            2 | 3 => Ok(2),
            4 | 5 | 6 => Ok(4),
            8 | 10 | 11 | 12 => Ok(8),
            9 => Ok(12),
            _ => Err(GeruError::GgufParseError(format!(
                "Unknown GGUF metadata value type: {}",
                val_type
            ))),
        }
    }

    /// Recursively parses a single typed GGUF metadata value from the stream.
    ///
    /// Limits array nesting depth to at most 1 (flat arrays only) and bounds all
    /// heap allocations by remaining stream bytes and the aggregate 128 MiB budget.
    fn parse_value<R: Read + Seek>(
        reader: &mut R,
        val_type: u32,
        depth: usize,
        file_len: u64,
        meta_ram_remaining: &mut usize,
    ) -> Result<GgufValue, GeruError> {
        if depth > 1 || (depth >= 1 && val_type == 9) {
            return Err(GeruError::GgufParseError(format!(
                "Metadata nesting depth {} exceeds maximum limit (1)",
                depth + usize::from(val_type == 9 && depth >= 1)
            )));
        }

        match val_type {
            0 => Ok(GgufValue::U8(reader.read_u8()?)),
            1 => Ok(GgufValue::I8(reader.read_i8()?)),
            2 => Ok(GgufValue::U16(reader.read_u16::<LittleEndian>()?)),
            3 => Ok(GgufValue::I16(reader.read_i16::<LittleEndian>()?)),
            4 => Ok(GgufValue::U32(reader.read_u32::<LittleEndian>()?)),
            5 => Ok(GgufValue::I32(reader.read_i32::<LittleEndian>()?)),
            6 => Ok(GgufValue::F32(reader.read_f32::<LittleEndian>()?)),
            7 => Ok(GgufValue::Bool(reader.read_u8()? != 0)),
            8 => {
                let s_len_u64 = reader.read_u64::<LittleEndian>()?;
                let s_len = usize::try_from(s_len_u64).map_err(|_| {
                    GeruError::GgufParseError(format!("Metadata string length {} overflows usize", s_len_u64))
                })?;
                if s_len > MAX_STRING_LEN {
                    return Err(GeruError::GgufParseError(format!(
                        "Metadata string length {} exceeds maximum allowed limit ({} MB)",
                        s_len,
                        MAX_STRING_LEN / (1024 * 1024)
                    )));
                }
                let cur_pos = reader.stream_position()?;
                let remaining = file_len.saturating_sub(cur_pos);
                if s_len_u64 > remaining {
                    return Err(GeruError::GgufParseError(format!(
                        "Metadata string length {} exceeds remaining stream bytes {}",
                        s_len_u64, remaining
                    )));
                }
                Self::consume_meta_budget(meta_ram_remaining, s_len, "metadata string")?;
                let mut buf = vec![0u8; s_len];
                reader.read_exact(&mut buf)?;
                let s = String::from_utf8(buf).map_err(|_| {
                    GeruError::GgufParseError("Metadata string contains invalid UTF-8".to_string())
                })?;
                Ok(GgufValue::String(s))
            }
            9 => {
                let item_type = reader.read_u32::<LittleEndian>()?;
                if item_type == 9 {
                    return Err(GeruError::GgufParseError(
                        "Nested metadata arrays (depth > 1) are not permitted".to_string(),
                    ));
                }
                let elem_min_bytes = Self::min_element_disk_bytes(item_type)?;
                let arr_len_u64 = reader.read_u64::<LittleEndian>()?;
                let arr_len = usize::try_from(arr_len_u64).map_err(|_| {
                    GeruError::GgufParseError(format!("Metadata array length {} overflows usize", arr_len_u64))
                })?;
                if arr_len > MAX_ARRAY_LEN {
                    return Err(GeruError::GgufParseError(format!(
                        "Metadata array length {} exceeds maximum allowed limit ({} elements)",
                        arr_len,
                        MAX_ARRAY_LEN
                    )));
                }
                let min_disk_bytes = arr_len_u64.checked_mul(elem_min_bytes).ok_or_else(|| {
                    GeruError::GgufParseError("Metadata array disk byte length overflow".to_string())
                })?;
                let cur_pos = reader.stream_position()?;
                let remaining = file_len.saturating_sub(cur_pos);
                if min_disk_bytes > remaining {
                    return Err(GeruError::GgufParseError(format!(
                        "Metadata array of {} elements (min {} bytes) exceeds remaining stream bytes {}",
                        arr_len, min_disk_bytes, remaining
                    )));
                }
                let vec_ram = arr_len
                    .checked_mul(std::mem::size_of::<GgufValue>())
                    .ok_or_else(|| {
                        GeruError::GgufParseError("Metadata array RAM size overflow".to_string())
                    })?;
                Self::consume_meta_budget(meta_ram_remaining, vec_ram, "metadata array")?;
                let mut arr = Vec::with_capacity(arr_len);
                for _ in 0..arr_len {
                    arr.push(Self::parse_value(
                        reader,
                        item_type,
                        depth + 1,
                        file_len,
                        meta_ram_remaining,
                    )?);
                }
                Ok(GgufValue::Array(arr))
            }
            10 => Ok(GgufValue::U64(reader.read_u64::<LittleEndian>()?)),
            11 => Ok(GgufValue::I64(reader.read_i64::<LittleEndian>()?)),
            12 => Ok(GgufValue::F64(reader.read_f64::<LittleEndian>()?)),
            _ => Err(GeruError::GgufParseError(format!(
                "Unknown GGUF metadata value type: {}",
                val_type
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use byteorder::WriteBytesExt;

    fn write_kv_str<W: std::io::Write>(w: &mut W, key: &str, val: &str) {
        w.write_u64::<LittleEndian>(key.len() as u64).unwrap();
        w.write_all(key.as_bytes()).unwrap();
        w.write_u32::<LittleEndian>(8).unwrap(); // string type
        w.write_u64::<LittleEndian>(val.len() as u64).unwrap();
        w.write_all(val.as_bytes()).unwrap();
    }

    fn write_kv_u32<W: std::io::Write>(w: &mut W, key: &str, val: u32) {
        w.write_u64::<LittleEndian>(key.len() as u64).unwrap();
        w.write_all(key.as_bytes()).unwrap();
        w.write_u32::<LittleEndian>(4).unwrap(); // u32 type
        w.write_u32::<LittleEndian>(val).unwrap();
    }

    fn write_kv_f32<W: std::io::Write>(w: &mut W, key: &str, val: f32) {
        w.write_u64::<LittleEndian>(key.len() as u64).unwrap();
        w.write_all(key.as_bytes()).unwrap();
        w.write_u32::<LittleEndian>(6).unwrap(); // f32 type
        w.write_f32::<LittleEndian>(val).unwrap();
    }

    #[test]
    fn test_parse_synthetic_canonical_gguf_v3() {
        let mut buffer = Vec::new();

        // 1. Magic + Version
        buffer.extend_from_slice(b"GGUF");
        buffer.write_u32::<LittleEndian>(3).unwrap();

        // 2. Counts: 11 tensors (2 global + 9 layer-0), 8 metadata keys
        buffer.write_u64::<LittleEndian>(11).unwrap();
        buffer.write_u64::<LittleEndian>(8).unwrap();

        // Metadata
        write_kv_str(&mut buffer, "general.architecture", "qwen3");
        write_kv_u32(&mut buffer, "qwen3.block_count", 1);
        write_kv_u32(&mut buffer, "qwen3.embedding_length", 2560);
        write_kv_u32(&mut buffer, "qwen3.feed_forward_length", 9728);
        write_kv_u32(&mut buffer, "qwen3.attention.head_count", 32);
        write_kv_u32(&mut buffer, "qwen3.attention.head_count_kv", 8);
        write_kv_u32(&mut buffer, "qwen3.attention.key_length", 128);
        write_kv_f32(&mut buffer, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);

        // Global & Layer 0 tensors with valid non-overlapping spans inside the synthetic stream
        let tensor_specs = [
            ("token_embd.weight", vec![32u64, 16], 1u32),     // F16: 1024 B
            ("output_norm.weight", vec![32u64], 0u32),        // F32: 128 B
            ("blk.0.attn_norm.weight", vec![32u64], 0u32),    // F32: 128 B
            ("blk.0.attn_q.weight", vec![32u64, 32], 1u32),   // F16: 2048 B
            ("blk.0.attn_k.weight", vec![32u64, 16], 1u32),   // F16: 1024 B
            ("blk.0.attn_v.weight", vec![32u64, 16], 1u32),   // F16: 1024 B
            ("blk.0.attn_q_norm.weight", vec![32u64], 0u32),  // F32: 128 B
            ("blk.0.attn_k_norm.weight", vec![32u64], 0u32),  // F32: 128 B
            ("blk.0.attn_output.weight", vec![32u64, 32], 1u32), // F16: 2048 B
            ("blk.0.ffn_norm.weight", vec![32u64], 0u32),     // F32: 128 B
            ("blk.0.ffn_gate.weight", vec![32u64, 64], 1u32), // F16: 4096 B
        ];

        let mut next_offset = 0u64;
        for (name, dims, type_id) in &tensor_specs {
            let elems: u64 = dims.iter().product();
            let elem_bytes = if *type_id == 0 { 4 } else { 2 };
            let byte_len = elems * elem_bytes;
            let offset = next_offset;
            next_offset = (next_offset + byte_len + 31) & !31;

            buffer.write_u64::<LittleEndian>(name.len() as u64).unwrap();
            buffer.extend_from_slice(name.as_bytes());
            buffer.write_u32::<LittleEndian>(dims.len() as u32).unwrap();
            for d in dims {
                buffer.write_u64::<LittleEndian>(*d).unwrap();
            }
            buffer.write_u32::<LittleEndian>(*type_id).unwrap();
            buffer.write_u64::<LittleEndian>(offset).unwrap();
        }

        // Align to 32 bytes and size buffer to cover full tensor data section
        let cur_len = buffer.len();
        let aligned = (cur_len + 31) & !31;
        buffer.resize(aligned + next_offset as usize, 0u8);

        // Parse with GgufModel
        let model = GgufModel::parse(Cursor::new(buffer)).expect("Failed to parse valid GGUF v3");

        // Assert hyperparameters
        assert_eq!(model.hyperparams.architecture, "qwen3");
        assert_eq!(model.hyperparams.block_count, 1);
        assert_eq!(model.hyperparams.embedding_length, 2560);
        assert_eq!(model.hyperparams.feed_forward_length, 9728);
        assert_eq!(model.hyperparams.head_count, 32);
        assert_eq!(model.hyperparams.head_count_kv, 8);
        assert_eq!(model.hyperparams.head_dim, 128);
        assert_eq!(model.hyperparams.pooling_type, PoolingType::LastToken);

        // Assert global tensors
        assert!(model.global_tensors.token_embd.is_some());
        assert_eq!(model.global_tensors.token_embd.as_ref().unwrap().name, "token_embd.weight");
        assert!(model.global_tensors.output_norm.is_some());

        // Assert layer 0
        assert_eq!(model.layers.len(), 1);
        let l0 = &model.layers[0];
        assert_eq!(l0.layer_idx, 0);
        assert!(l0.attn_norm.is_some());
        assert!(l0.attn_q.is_some());
        assert!(l0.attn_k.is_some());
        assert!(l0.attn_v.is_some());
        assert!(l0.attn_q_norm.is_some());
        assert!(l0.attn_k_norm.is_some());
        assert!(l0.attn_output.is_some());
        assert!(l0.ffn_norm.is_some());
        assert!(l0.ffn_gate.is_some());

        assert!(l0.min_file_offset > 0);
        assert!(l0.max_file_offset > l0.min_file_offset);
    }

    #[test]
    fn synthesize_cpu_gate_up_from_twins_validates_geometry_and_encoding() {
        let mut twin_layer = LayerBlock::default();
        // Undersized / non-32-aligned twin must not synthesize fake Q8_0 descriptors.
        twin_layer.other_tensors.insert(
            "blk.0.ffn_gate_up.weight".to_string(),
            TensorDesc {
                name: "blk.0.ffn_gate_up.weight".to_string(),
                dims: vec![128, 32],
                n_dims: 2,
                ggml_type: GgmlType::Q8_0,
                rel_offset: 0,
                abs_file_offset: 4096,
                byte_len: 100,
            },
        );
        let mut model = GgufModel {
            metadata: GgufMetadata {
                values: HashMap::new(),
            },
            hyperparams: ModelHyperparams {
                architecture: "qwen3".to_string(),
                block_count: 1,
                embedding_length: 128,
                feed_forward_length: 64,
                head_count: 2,
                head_count_kv: 2,
                head_dim: 64,
                rms_norm_eps: 1e-6,
                rope_freq_base: 10000.0,
                context_length: 64,
                pooling_type: PoolingType::LastToken,
                rope_neox: true,
                norm_plus_one: false,
                embed_scale: 1.0,
                ffn_glu_tanh: false,
                use_layer_norm: false,
                post_norm: false,
                has_position_embd: false,
                default_causal_attention: true,
            },
            global_tensors: GlobalTensors::default(),
            layers: vec![twin_layer],
            tensor_data_base_offset: 0,
            tensors_by_name: HashMap::new(),
        };
        model.synthesize_cpu_gate_up_from_twins();
        assert!(model.layers[0].ffn_gate.is_none());
        assert!(model.layers[0].ffn_up.is_none());

        // Non-GpuTcI8Group128 twin in a .geru container must be rejected explicitly.
        let dir = std::env::temp_dir().join(format!("geru_twin_check_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let geru_path = dir.join("bad_twin.geru");
        let mut kv = std::collections::BTreeMap::new();
        for (k, v) in (geru_format::GeneralMetadataSpec {
            architecture: "qwen3".into(),
            name: "twin-check".into(),
            task: "embedding".into(),
            source_format: "unit".into(),
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        for (k, v) in (geru_format::TextModalitySpec {
            hidden_size: 128,
            layer_count: 1,
            head_count: 2,
            kv_head_count: 2,
            head_dim: 64,
            ffn_size: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            context_length: 64,
            pooling_type: "last".into(),
            mrl_dims: Vec::new(),
            norm_plus_one: false,
        })
        .to_kv_entries()
        {
            kv.insert(k, v);
        }
        let plans = vec![geru_format::GeruTensorPlan {
            name: "blk.0.ffn_gate_up.weight".into(),
            modality: geru_format::ModalityDomain::TextBackbone,
            role: geru_format::TensorRole::FfnGateUpTwin,
            layer_index: 0,
            encoding: geru_format::StorageEncoding::Rowq8TetradU8F32,
            shape: vec![128, 128],
        }];
        let mut writer = geru_format::GeruStreamingWriter::begin(
            &geru_path,
            geru_format::FLAG_TEXT_BACKBONE,
            geru_format::MODALITY_TEXT,
            [0u8; 32],
            &kv,
            &plans,
        )
        .unwrap();
        writer
            .write_next_tensor("blk.0.ffn_gate_up.weight", &vec![0u8; 128 * 128 + 128 * 4])
            .unwrap();
        writer.finish().unwrap();

        let bytes = std::fs::read(&geru_path).unwrap();
        let view = geru_format::GeruContainerView::parse_and_validate(&bytes).unwrap();
        model.layers[0]
            .other_tensors
            .get_mut("blk.0.ffn_gate_up.weight")
            .unwrap()
            .byte_len = 128 * 128 + 128 * 4;
        let err = model.synthesize_cpu_gate_up_from_twins_for_view(&view).unwrap_err();
        assert!(
            err.to_string().contains("unsupported encoding/role"),
            "expected encoding/role rejection, got: {err}"
        );

        // A valid minimal [128, 32] GpuTcI8Group128 twin is 4160 bytes (< Q8_0 2176 + 2080 = 4256).
        let valid_twin_path = dir.join("valid_min_twin.geru");
        let valid_plans = vec![geru_format::GeruTensorPlan {
            name: "blk.0.ffn_gate_up.weight".into(),
            modality: geru_format::ModalityDomain::TextBackbone,
            role: geru_format::TensorRole::FfnGateUpTwin,
            layer_index: 0,
            encoding: geru_format::StorageEncoding::GpuTcI8Group128,
            shape: vec![128, 32],
        }];
        let mut valid_writer = geru_format::GeruStreamingWriter::begin(
            &valid_twin_path,
            geru_format::FLAG_TEXT_BACKBONE,
            geru_format::MODALITY_TEXT,
            [0u8; 32],
            &kv,
            &valid_plans,
        )
        .unwrap();
        valid_writer
            .write_next_tensor("blk.0.ffn_gate_up.weight", &vec![0u8; 4160])
            .unwrap();
        valid_writer.finish().unwrap();

        let valid_bytes = std::fs::read(&valid_twin_path).unwrap();
        let valid_view = geru_format::GeruContainerView::parse_and_validate(&valid_bytes).unwrap();
        let entry = valid_view.tensor("blk.0.ffn_gate_up.weight").unwrap();
        let mut min_twin_layer = LayerBlock::default();
        min_twin_layer.other_tensors.insert(
            "blk.0.ffn_gate_up.weight".to_string(),
            TensorDesc {
                name: "blk.0.ffn_gate_up.weight".to_string(),
                dims: vec![128, 32],
                n_dims: 2,
                ggml_type: GgmlType::Q8_0,
                rel_offset: 0,
                abs_file_offset: entry.payload_offset,
                byte_len: entry.payload_byte_len,
            },
        );
        let mut min_model = GgufModel {
            metadata: GgufMetadata {
                values: HashMap::new(),
            },
            hyperparams: model.hyperparams.clone(),
            global_tensors: GlobalTensors::default(),
            layers: vec![min_twin_layer],
            tensor_data_base_offset: 0,
            tensors_by_name: HashMap::new(),
        };
        min_model
            .synthesize_cpu_gate_up_from_twins_for_view(&valid_view)
            .expect("valid 4160-byte [128, 32] GpuTcI8Group128 twin must synthesize gate/up");
        assert!(min_model.layers[0].ffn_gate.is_some());
        assert!(min_model.layers[0].ffn_up.is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
