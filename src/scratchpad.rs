//! # Zero-RAM Vocab Gather, Hot-2048 Cache & Ephemeral KV Scratchpad
//!
//! Provides zero-RAM vocabulary row embedding gathers directly from memory-mapped storage
//! with optional Hot Top-2,048 token caching (`VocabEmbedder`), and a reusable single-layer
//! Ephemeral KV Scratchpad with pre-allocated activation buffers for allocation-free inference.

use std::collections::HashMap;
use crate::error::GeruError;
use crate::memory::MemoryMappedModel;
use crate::quant::dequantize_row_to_f32;
use crate::types::TensorDesc;

/// Byte budget (`8 MiB`) of cold vocabulary row gathers accumulated when bounded trimming is enabled
/// before issuing a single coalesced file-mapping working-set trim over `token_embd`.
const VOCAB_TRIM_THRESHOLD_BYTES: usize = 8 * 1024 * 1024;

/// On-demand vocabulary lookup engine with Hot Top-2,048 token cache.
#[derive(Debug, Clone)]
pub struct VocabEmbedder {
    /// Descriptor for `token_embd.weight`.
    pub token_embd: TensorDesc,
    /// Hot Top-2,048 tokens cached in physical DRAM.
    pub hot_cache: HashMap<u32, Vec<f32>>,
    /// Whether hot caching is enabled.
    pub hot_cache_enabled: bool,
    /// Whether cold vocabulary pages should be trimmed in 8 MiB coalesced spans.
    pub trim_cold_pages: bool,
    /// Gemma-family token-embedding input scale applied to every gathered row
    /// (`sqrt(embedding_length)` for `gemma*` archs, `1.0` otherwise).
    pub embed_scale: f32,
    /// Accumulated cold-gathered bytes since last coalesced vocabulary trim.
    strict_touched_bytes: usize,
    strict_min_offset: usize,
    strict_max_offset: usize,
}

impl VocabEmbedder {
    /// Creates a new `VocabEmbedder` managing row gathers from `token_embd`.
    pub fn new(token_embd: TensorDesc, enable_hot_cache: bool) -> Self {
        Self::new_with_trim(token_embd, enable_hot_cache, false)
    }

    /// Creates a new `VocabEmbedder` with explicit cold-page trimming behavior.
    pub fn new_with_trim(
        token_embd: TensorDesc,
        enable_hot_cache: bool,
        trim_cold_pages: bool,
    ) -> Self {
        Self {
            token_embd,
            hot_cache: HashMap::with_capacity(if enable_hot_cache { 2048 } else { 0 }),
            hot_cache_enabled: enable_hot_cache,
            trim_cold_pages,
            embed_scale: 1.0,
            strict_touched_bytes: 0,
            strict_min_offset: usize::MAX,
            strict_max_offset: 0,
        }
    }

    /// Gathers embedding representations for a sequence of token IDs directly into `out_hidden` (`[seq_len, d_model]`).
    ///
    /// When `trim_cold_pages` is enabled, tracks the touched byte span without heap allocations and trims
    /// `token_embd` in a single coalesced OS call once accumulated gathers reach `8 MiB`, preventing
    /// per-4KB syscall storms while keeping vocabulary residency strictly bounded.
    pub fn gather_embeddings(
        &mut self,
        token_ids: &[u32],
        mmap: &MemoryMappedModel,
        out_hidden: &mut [f32],
        d_model: usize,
    ) -> Result<(), GeruError> {
        let seq_len = token_ids.len();
        let expected_elements = seq_len.saturating_mul(d_model);
        if out_hidden.len() < expected_elements {
            return Err(GeruError::DimensionMismatch {
                expected: vec![expected_elements as u64],
                actual: vec![out_hidden.len() as u64],
                context: "VocabEmbedder::gather_embeddings output slice too small".to_string(),
            });
        }

        let raw_weights = mmap.global_tensor_slice(&self.token_embd)?;
        let row_bytes = self
            .token_embd
            .ggml_type
            .checked_byte_size_for_elements(d_model)
            .ok_or_else(|| {
                GeruError::Custom("VocabEmbedder row_bytes arithmetic overflow".to_string())
            })?;
        let track_trim = self.trim_cold_pages;

        let num_rows = self.token_embd.dims.get(1).copied().unwrap_or(0) as usize;

        for (p, &token_id) in token_ids.iter().enumerate() {
            let dest_slice = &mut out_hidden[p * d_model..(p + 1) * d_model];

            // 1. Check Hot Top-2,048 Cache
            if self.hot_cache_enabled {
                if let Some(cached) = self.hot_cache.get(&token_id) {
                    dest_slice.copy_from_slice(cached);
                    continue;
                }
            }

            let row_id = token_id as usize;
            // Out-of-vocabulary token IDs must never be silently modulo-wrapped
            // (that silently corrupts the produced embedding); reject them explicitly.
            if num_rows > 0 && row_id >= num_rows {
                return Err(GeruError::TokenOutOfVocabulary {
                    token_id,
                    vocab_size: num_rows as u64,
                });
            }

            // 2. Cold on-demand dequantization directly from mmap
            if self.token_embd.ggml_type == crate::types::GgmlType::BF16 {
                let row_off = row_id.checked_mul(row_bytes).ok_or_else(|| {
                    GeruError::InvalidTensorBounds {
                        name: format!("row_{}", row_id),
                        offset: u64::MAX,
                        size: row_bytes as u64,
                        file_size: raw_weights.len() as u64,
                    }
                })?;
                let row_end = row_off.saturating_add(row_bytes);
                let row_slice = raw_weights.get(row_off..row_end).ok_or_else(|| {
                    GeruError::InvalidTensorBounds {
                        name: format!("row_{}", row_id),
                        offset: row_off as u64,
                        size: row_bytes as u64,
                        file_size: raw_weights.len() as u64,
                    }
                })?;
                crate::kernels::decode_bf16_row_to_f32(row_slice, &mut dest_slice[..d_model]);
            } else {
                dequantize_row_to_f32(
                    raw_weights,
                    self.token_embd.ggml_type,
                    row_id,
                    d_model,
                    dest_slice,
                )?;
            }

            // Gemma input-normalizer scale (`sqrt(hidden_size)`), applied before
            // the hot cache so cached rows already carry the scale. Scalar-identical
            // to llama.cpp's ggml_scale.
            if self.embed_scale != 1.0 {
                for v in dest_slice.iter_mut() {
                    *v *= self.embed_scale;
                }
            }

            // 3. Cache token if under 2,048 entries
            if self.hot_cache_enabled && self.hot_cache.len() < 2048 {
                self.hot_cache.insert(token_id, dest_slice.to_vec());
            }

            // 4. Zero-allocation span accounting for amortised cold-vocab trim
            if track_trim {
                let row_offset = (self.token_embd.abs_file_offset as usize)
                    .saturating_add(row_id.saturating_mul(row_bytes));
                self.strict_min_offset = self.strict_min_offset.min(row_offset);
                self.strict_max_offset = self
                    .strict_max_offset
                    .max(row_offset.saturating_add(row_bytes));
                self.strict_touched_bytes = self.strict_touched_bytes.saturating_add(row_bytes);
            }
        }

        if track_trim
            && self.strict_touched_bytes >= VOCAB_TRIM_THRESHOLD_BYTES
            && self.strict_min_offset < self.strict_max_offset
        {
            mmap.trim_mapped_file_span(
                self.strict_min_offset,
                self.strict_max_offset - self.strict_min_offset,
            );
            self.strict_touched_bytes = 0;
            self.strict_min_offset = usize::MAX;
            self.strict_max_offset = 0;
        }

        Ok(())
    }
}

/// Pre-allocated, reusable 1-Layer Ephemeral KV Scratchpad and activation ping-pong buffers.
///
/// Pre-allocates working memory for `[max_seq_len, d_model]` once at startup so that
/// the entire 36-layer Transformer forward pass executes with zero dynamic heap allocations.
#[derive(Debug, Clone)]
pub struct EphemeralKvScratchpad {
    pub max_seq_len: usize,
    pub d_model: usize,
    pub d_ffn: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub kv_dim: usize,
    pub q_dim: usize,

    // Reusable single-layer KV cache
    pub k_cache: Vec<f32>,
    pub v_cache: Vec<f32>,

    // Pre-allocated register/L1-resident activation buffers
    pub hidden: Vec<f32>,
    pub normed: Vec<f32>,
    pub q_buf: Vec<f32>,
    pub attn_out: Vec<f32>,
    /// Two disjoint quantization regions inside `q8_1_scratch`:
    ///
    /// * region A -- `[0, rows * d_model/32)` -- the pre-FFN normalized
    ///   activations, quantized once per FFN stage and read by the Gate/Up
    ///   GEMM tiles;
    /// * region B -- `[rows * d_model/32, rows * (d_model + d_ffn)/32)` -- the
    ///   fused `SiLU(gate)*up` outputs, quantized in-register by the SwiGLU
    ///   tiles and read by the W_down GEMM.
    ///
    /// The regions coexist during the two-stage fused SwiGLU, so
    /// the capacity is the *sum* of both per-token block counts.
    pub q8_1_scratch: Vec<crate::kernels::BlockQ8_1>,
    /// Dedicated per-token zero-point correction scratchpad for ROWQ8 ukernels.
    /// Sized to `max_seq_len * 2` to comfortably hold both Region A and Region B tokens simultaneously.
    pub corr_scratch: Vec<f32>,
}

impl EphemeralKvScratchpad {
    /// Allocates an empty scratchpad recording dims without backing heap vectors.
    /// Used on GPU-only engine initialization so unused CPU scratch buffers take 0 bytes;
    /// lazily grown on first CPU pass.
    pub fn empty_with_dims(
        d_model: usize,
        d_ffn: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        Self {
            max_seq_len: 0,
            d_model,
            d_ffn,
            n_heads,
            n_kv_heads,
            head_dim,
            kv_dim: n_kv_heads * head_dim,
            q_dim: n_heads * head_dim,
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            hidden: Vec::new(),
            normed: Vec::new(),
            q_buf: Vec::new(),
            attn_out: Vec::new(),
            q8_1_scratch: Vec::new(),
            corr_scratch: Vec::new(),
        }
    }

    /// Computes the `normed` arena length in `f32` elements, ensuring sufficient space both
    /// for `tokens * d_model` and for the zero-extra-RAM HM-BF16 / HM-F32 attention sub-buffer splits.
    #[inline]
    pub fn normed_f32_capacity(
        tokens: usize,
        d_model: usize,
        q_dim: usize,
        kv_dim: usize,
        head_dim: usize,
    ) -> usize {
        let base = tokens.saturating_mul(d_model);
        if head_dim == 128 && tokens > 0 {
            base.max(crate::attention::hm_bf16_required_f32(tokens, tokens, q_dim, kv_dim))
                .max(crate::attention::hm_f32_required_f32(tokens, kv_dim))
        } else {
            base
        }
    }

    /// Estimates the CPU heap byte footprint of `EphemeralKvScratchpad::new(max_seq_len, ...)` + `attn_proj`.
    pub fn estimated_ram_bytes(
        max_seq_len: usize,
        d_model: usize,
        d_ffn: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> u64 {
        let kv_dim = n_kv_heads.saturating_mul(head_dim);
        let q_dim = n_heads.saturating_mul(head_dim);
        let is_pair_supported = crate::kernels::pair_q8_1_supported();
        let q8_1_tokens = if is_pair_supported { 1 } else { max_seq_len };
        let normed_elems = Self::normed_f32_capacity(max_seq_len, d_model, q_dim, kv_dim, head_dim);
        let checked_bytes = (|| -> Option<u64> {
            let kv_elems = max_seq_len.checked_mul(kv_dim)?.checked_mul(2)?;
            let hidden_elems = max_seq_len.checked_mul(d_model)?;
            let q_elems = max_seq_len.checked_mul(q_dim)?;
            let attn_elems = max_seq_len.checked_mul(q_dim.max(d_model))?;
            let corr_elems = max_seq_len
                .div_ceil(8)
                .checked_mul(d_model.div_ceil(32))?
                .checked_mul(8)?
                .max(max_seq_len.checked_mul(2)?);
            let attn_proj_elems = if is_pair_supported { 0 } else { hidden_elems };
            let f32_elems = kv_elems
                .checked_add(hidden_elems)?
                .checked_add(normed_elems)?
                .checked_add(q_elems)?
                .checked_add(attn_elems)?
                .checked_add(corr_elems)?
                .checked_add(attn_proj_elems)?;
            let q8_1_elems = q8_1_tokens.checked_mul(d_model.div_ceil(32).checked_add(d_ffn.div_ceil(32))?)?;
            let max_pairs = max_seq_len
                .div_ceil(2)
                .checked_mul(d_model.max(d_ffn.saturating_mul(2)) / 32)?;
            let b0 = (f32_elems as u64).checked_mul(4)?;
            let b1 = (q8_1_elems as u64).checked_mul(std::mem::size_of::<crate::kernels::BlockQ8_1>() as u64)?;
            let b2 = (max_pairs as u64).checked_mul(std::mem::size_of::<crate::kernels::BlockQ8_1Pair>() as u64)?;
            b0.checked_add(b1)?.checked_add(b2)
        })();
        checked_bytes.unwrap_or(u64::MAX)
    }

    /// Pre-allocates all activation and KV cache scratchpad buffers for the given geometry.
    pub fn new(
        max_seq_len: usize,
        d_model: usize,
        d_ffn: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        let kv_dim = n_kv_heads.checked_mul(head_dim).expect("kv_dim overflow");
        let q_dim = n_heads.checked_mul(head_dim).expect("q_dim overflow");

        // Initialize normed to full capacity (including HM-BF16
        // attention scratch reuse) so neither ensure_normed_capacity nor
        // split_normed_for_hm_bf16 resizes or falls back mid-pass.
        let is_pair_supported = crate::kernels::pair_q8_1_supported();
        let normed_elems = Self::normed_f32_capacity(max_seq_len, d_model, q_dim, kv_dim, head_dim);
        let q8_1_tokens = if is_pair_supported { 1 } else { max_seq_len };
        let kv_elems = max_seq_len.checked_mul(kv_dim).expect("kv buffer size overflow");
        let hidden_elems = max_seq_len.checked_mul(d_model).expect("hidden buffer size overflow");
        let q_elems = max_seq_len.checked_mul(q_dim).expect("q_buf size overflow");
        let attn_elems = max_seq_len.checked_mul(q_dim.max(d_model)).expect("attn_out size overflow");
        let q8_1_elems = q8_1_tokens
            .checked_mul(d_model.div_ceil(32).checked_add(d_ffn.div_ceil(32)).expect("q8_1 block sum overflow"))
            .expect("q8_1_scratch size overflow");
        let corr_elems = max_seq_len
            .div_ceil(8)
            .checked_mul(d_model.div_ceil(32))
            .and_then(|x| x.checked_mul(8))
            .and_then(|x| Some(x.max(max_seq_len.checked_mul(2)?)))
            .expect("corr_scratch size overflow");

        Self {
            max_seq_len,
            d_model,
            d_ffn,
            n_heads,
            n_kv_heads,
            head_dim,
            kv_dim,
            q_dim,

            k_cache: vec![0.0f32; kv_elems],
            v_cache: vec![0.0f32; kv_elems],

            hidden: vec![0.0f32; hidden_elems],
            normed: vec![0.0f32; normed_elems],
            q_buf: vec![0.0f32; q_elems],
            attn_out: vec![0.0f32; attn_elems],
            q8_1_scratch: vec![
                crate::kernels::BlockQ8_1::default();
                q8_1_elems
            ],
            corr_scratch: vec![
                0.0f32;
                corr_elems
            ],
        }
    }

    /// Resets only the active token slices of activation working areas for the specified sequence length.
    ///
    /// The clearing memset (~40 MB per inference pass at 512 tokens) is
    /// **opt-in** because every cleared buffer (`k_cache`, `v_cache`, `q_buf`, `normed`,
    /// `attn_out`) is unconditionally overwritten by the layer pipeline
    /// (QKV projection / GQA attention / SwiGLU FFN) before it is ever read, and none of
    /// them retain state across layers or entrypoints. Production forward passes therefore
    /// pass `clear_buffers = false` and never pay for the redundant zeroing; only callers
    /// (or tests) that rely on the documented zero-initialized pre-pass state pass `true`.
    pub fn reset_layer_for_seq_len(&mut self, active_seq_len: usize, clear_buffers: bool) {
        if !clear_buffers {
            return;
        }
        let active_seq = active_seq_len.min(self.max_seq_len);
        self.k_cache[..active_seq * self.kv_dim].fill(0.0);
        self.v_cache[..active_seq * self.kv_dim].fill(0.0);
        self.q_buf[..active_seq * self.q_dim].fill(0.0);
        let normed_len = (active_seq * self.d_model).min(self.normed.len());
        self.normed[..normed_len].fill(0.0);
        self.attn_out[..active_seq * self.q_dim.max(self.d_model)].fill(0.0);
    }

    pub fn ensure_normed_capacity(&mut self, tokens: usize) {
        let needed = Self::normed_f32_capacity(
            tokens,
            self.d_model,
            self.q_dim,
            self.kv_dim,
            self.head_dim,
        );
        if self.normed.len() < needed {
            self.normed.resize(needed, 0.0);
        }
    }

    pub fn ensure_q8_1_capacity(&mut self, tokens: usize) {
        let blocks_per_tok = self
            .d_model
            .div_ceil(32)
            .checked_add(self.d_ffn.div_ceil(32))
            .expect("q8_1 block sum overflow");
        let needed = tokens
            .checked_mul(blocks_per_tok)
            .expect("q8_1 scratch overflow");
        if self.q8_1_scratch.len() < needed {
            self.q8_1_scratch
                .resize(needed, crate::kernels::BlockQ8_1::default());
        }
    }

    /// Resets the layer-specific activation working areas before advancing to the next layer.
    ///
    /// Convenience wrapper that clears the buffers (conservative zero-initialization);
    /// see [`Self::reset_layer_for_seq_len`].
    pub fn reset_layer(&mut self) {
        self.reset_layer_for_seq_len(self.max_seq_len, true);
    }

    /// Returns the total active RAM allocated by all scratchpad buffers in bytes.
    pub fn total_ram_bytes(&self) -> usize {
        let total_floats = self.hidden.capacity()
            + self.normed.capacity()
            + self.q_buf.capacity()
            + self.k_cache.capacity()
            + self.v_cache.capacity()
            + self.attn_out.capacity()
            + self.corr_scratch.capacity();
        total_floats * std::mem::size_of::<f32>()
            + self.q8_1_scratch.capacity() * std::mem::size_of::<crate::kernels::BlockQ8_1>()
    }

    // Slicing Accessors

    #[inline]
    pub fn k_slice_mut(&mut self, token_idx: usize, kv_head: usize) -> &mut [f32] {
        let kv_dim = self.n_kv_heads * self.head_dim;
        let start = token_idx * kv_dim + kv_head * self.head_dim;
        &mut self.k_cache[start..start + self.head_dim]
    }

    #[inline]
    pub fn k_slice(&self, token_idx: usize, kv_head: usize) -> &[f32] {
        let kv_dim = self.n_kv_heads * self.head_dim;
        let start = token_idx * kv_dim + kv_head * self.head_dim;
        &self.k_cache[start..start + self.head_dim]
    }

    #[inline]
    pub fn v_slice_mut(&mut self, token_idx: usize, kv_head: usize) -> &mut [f32] {
        let kv_dim = self.n_kv_heads * self.head_dim;
        let start = token_idx * kv_dim + kv_head * self.head_dim;
        &mut self.v_cache[start..start + self.head_dim]
    }

    #[inline]
    pub fn v_slice(&self, token_idx: usize, kv_head: usize) -> &[f32] {
        let kv_dim = self.n_kv_heads * self.head_dim;
        let start = token_idx * kv_dim + kv_head * self.head_dim;
        &self.v_cache[start..start + self.head_dim]
    }

    #[inline]
    pub fn q_slice_mut(&mut self, token_idx: usize, q_head: usize) -> &mut [f32] {
        let q_dim = self.n_heads * self.head_dim;
        let start = token_idx * q_dim + q_head * self.head_dim;
        &mut self.q_buf[start..start + self.head_dim]
    }

    #[inline]
    pub fn q_slice(&self, token_idx: usize, q_head: usize) -> &[f32] {
        let q_dim = self.n_heads * self.head_dim;
        let start = token_idx * q_dim + q_head * self.head_dim;
        &self.q_buf[start..start + self.head_dim]
    }

    #[inline]
    pub fn hidden_row_mut(&mut self, token_idx: usize) -> &mut [f32] {
        let start = token_idx * self.d_model;
        &mut self.hidden[start..start + self.d_model]
    }

    #[inline]
    pub fn hidden_row(&self, token_idx: usize) -> &[f32] {
        let start = token_idx * self.d_model;
        &self.hidden[start..start + self.d_model]
    }

    #[inline]
    pub fn normed_row_mut(&mut self, token_idx: usize) -> &mut [f32] {
        let start = token_idx * self.d_model;
        &mut self.normed[start..start + self.d_model]
    }

    #[inline]
    pub fn normed_row(&self, token_idx: usize) -> &[f32] {
        let start = token_idx * self.d_model;
        &self.normed[start..start + self.d_model]
    }
}
