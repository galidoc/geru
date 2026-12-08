//! # Pinned Causal Instruction-Prefix KV-Cache
//!
//! Pre-computes and pins the `L`-layer Key and Value tensors for static instruction prefixes
//! (e.g. `"Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"`,
//! ~15-25 tokens, `<4.5 MB` in physical DRAM across all 36 layers).
//!
//! During inference, query suffix tokens `p in N_prefix..N` attend causally over
//! the combined `0..=N` KV sequence with zero Transformer re-computation on prefix tokens.

use std::io::{Cursor, Read};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};

use crate::error::GeruError;
use crate::scratchpad::EphemeralKvScratchpad;

const CACHE_MAGIC: &[u8; 4] = b"GERP"; // GERu Pinned KV
const CACHE_VERSION: u32 = 1;

/// Pre-computed and pinned Layer `0..L` KV tensors for static instruction prefixes.
#[derive(Debug, Clone, PartialEq)]
pub struct PinnedPrefixKvCache {
    /// Original text of the instruction prefix.
    pub prefix_text: String,
    /// Token IDs corresponding to the prefix text.
    pub prefix_token_ids: Vec<u32>,
    /// Number of tokens in the prefix (`N_prefix`).
    pub prefix_len: usize,
    /// Number of Transformer layers (`L`).
    pub n_layers: usize,
    /// Number of KV heads (`H_kv`).
    pub n_kv_heads: usize,
    /// Head dimension (`d_head`).
    pub head_dim: usize,
    /// Layer-indexed pre-computed Key tensors: `[n_layers][prefix_len * n_kv_heads * head_dim]`.
    pub per_layer_k: Vec<Vec<f32>>,
    /// Layer-indexed pre-computed Value tensors: `[n_layers][prefix_len * n_kv_heads * head_dim]`.
    pub per_layer_v: Vec<Vec<f32>>,
}

impl PinnedPrefixKvCache {
    /// Creates a new allocated `PinnedPrefixKvCache` for the given prefix text and geometry.
    pub fn new(
        prefix_text: &str,
        token_ids: &[u32],
        n_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        let prefix_len = token_ids.len();
        let kv_dim = n_kv_heads
            .checked_mul(head_dim)
            .expect("PinnedPrefixKvCache kv_dim overflow");
        let layer_kv_elements = prefix_len
            .checked_mul(kv_dim)
            .expect("PinnedPrefixKvCache element count overflow");

        Self {
            prefix_text: prefix_text.to_string(),
            prefix_token_ids: token_ids.to_vec(),
            prefix_len,
            n_layers,
            n_kv_heads,
            head_dim,
            per_layer_k: vec![vec![0.0f32; layer_kv_elements]; n_layers],
            per_layer_v: vec![vec![0.0f32; layer_kv_elements]; n_layers],
        }
    }

    /// Stores pre-computed Key and Value vectors for layer `layer_idx`.
    pub fn store_layer_kv(
        &mut self,
        layer_idx: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), GeruError> {
        if layer_idx >= self.n_layers {
            return Err(GeruError::Custom(format!(
                "Layer index {} exceeds cache layer count {}",
                layer_idx, self.n_layers
            )));
        }

        let expected_elements = self.prefix_len * self.n_kv_heads * self.head_dim;
        if k.len() < expected_elements || v.len() < expected_elements {
            return Err(GeruError::DimensionMismatch {
                expected: vec![expected_elements as u64],
                actual: vec![k.len().min(v.len()) as u64],
                context: format!("store_layer_kv buffer too small for layer {}", layer_idx),
            });
        }

        self.per_layer_k[layer_idx].copy_from_slice(&k[..expected_elements]);
        self.per_layer_v[layer_idx].copy_from_slice(&v[..expected_elements]);
        Ok(())
    }

    /// Injects this layer's pinned K and V vectors into token positions `[0..prefix_len]` of `scratchpad`.
    pub fn inject_into_scratchpad(
        &self,
        layer_idx: usize,
        scratchpad: &mut EphemeralKvScratchpad,
    ) -> Result<(), GeruError> {
        if layer_idx >= self.n_layers {
            return Err(GeruError::Custom(format!(
                "Layer index {} exceeds cache layer count {}",
                layer_idx, self.n_layers
            )));
        }

        if scratchpad.max_seq_len < self.prefix_len {
            return Err(GeruError::DimensionMismatch {
                expected: vec![self.prefix_len as u64],
                actual: vec![scratchpad.max_seq_len as u64],
                context: "Scratchpad max_seq_len smaller than pinned prefix length".to_string(),
            });
        }

        if scratchpad.n_kv_heads != self.n_kv_heads || scratchpad.head_dim != self.head_dim {
            return Err(GeruError::DimensionMismatch {
                expected: vec![self.n_kv_heads as u64, self.head_dim as u64],
                actual: vec![scratchpad.n_kv_heads as u64, scratchpad.head_dim as u64],
                context: "Scratchpad KV geometry mismatch with pinned cache".to_string(),
            });
        }

        let k_layer = &self.per_layer_k[layer_idx];
        let v_layer = &self.per_layer_v[layer_idx];

        for t in 0..self.prefix_len {
            for kv in 0..self.n_kv_heads {
                let start = (t * self.n_kv_heads + kv) * self.head_dim;
                let src_k = &k_layer[start..start + self.head_dim];
                scratchpad.k_slice_mut(t, kv).copy_from_slice(src_k);

                let src_v = &v_layer[start..start + self.head_dim];
                scratchpad.v_slice_mut(t, kv).copy_from_slice(src_v);
            }
        }

        Ok(())
    }

    /// Returns the exact memory footprint of this cache in bytes.
    pub fn ram_bytes(&self) -> usize {
        let text_bytes = self.prefix_text.len();
        let token_bytes = self.prefix_token_ids.len() * std::mem::size_of::<u32>();
        let kv_elements_per_layer = self.prefix_len * self.n_kv_heads * self.head_dim;
        let float_bytes = self.n_layers * kv_elements_per_layer * std::mem::size_of::<f32>() * 2;
        let structs_overhead = std::mem::size_of::<Self>()
            + (self.n_layers * std::mem::size_of::<Vec<f32>>() * 2);

        text_bytes + token_bytes + float_bytes + structs_overhead
    }

    /// Serializes the entire cache into a compact binary buffer.
    pub fn save_to_bytes(&self) -> Vec<u8> {
        let mut buffer = Vec::with_capacity(self.ram_bytes());

        buffer.extend_from_slice(CACHE_MAGIC);
        buffer.write_u32::<LittleEndian>(CACHE_VERSION).unwrap();

        buffer.write_u32::<LittleEndian>(self.n_layers as u32).unwrap();
        buffer.write_u32::<LittleEndian>(self.n_kv_heads as u32).unwrap();
        buffer.write_u32::<LittleEndian>(self.head_dim as u32).unwrap();
        buffer.write_u32::<LittleEndian>(self.prefix_len as u32).unwrap();

        let text_bytes = self.prefix_text.as_bytes();
        buffer.write_u32::<LittleEndian>(text_bytes.len() as u32).unwrap();
        buffer.extend_from_slice(text_bytes);

        for &tid in &self.prefix_token_ids {
            buffer.write_u32::<LittleEndian>(tid).unwrap();
        }

        for l in 0..self.n_layers {
            for &k_val in &self.per_layer_k[l] {
                buffer.write_f32::<LittleEndian>(k_val).unwrap();
            }
            for &v_val in &self.per_layer_v[l] {
                buffer.write_f32::<LittleEndian>(v_val).unwrap();
            }
        }

        buffer
    }

    /// Deserializes a `PinnedPrefixKvCache` from a binary buffer.
    pub fn load_from_bytes(bytes: &[u8]) -> Result<Self, GeruError> {
        let mut reader = Cursor::new(bytes);

        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic)?;
        if &magic != CACHE_MAGIC {
            return Err(GeruError::Custom("Invalid PinnedPrefixKvCache magic".to_string()));
        }

        let version = reader.read_u32::<LittleEndian>()?;
        if version != CACHE_VERSION {
            return Err(GeruError::Custom(format!(
                "Unsupported PinnedPrefixKvCache version: {}",
                version
            )));
        }

        let n_layers = reader.read_u32::<LittleEndian>()? as usize;
        let n_kv_heads = reader.read_u32::<LittleEndian>()? as usize;
        let head_dim = reader.read_u32::<LittleEndian>()? as usize;
        let prefix_len = reader.read_u32::<LittleEndian>()? as usize;

        if n_layers > 512 || n_kv_heads > 512 || head_dim > 2048 {
            return Err(GeruError::Custom(format!(
                "Invalid cache geometry: n_layers={}, n_kv_heads={}, head_dim={}",
                n_layers, n_kv_heads, head_dim
            )));
        }
        if prefix_len > 1_000_000 {
            return Err(GeruError::Custom(format!(
                "Prefix length {} exceeds maximum allowed (1,000,000 tokens)",
                prefix_len
            )));
        }

        let text_len = reader.read_u32::<LittleEndian>()? as usize;
        if text_len > 64 * 1024 * 1024 {
            return Err(GeruError::Custom(format!(
                "Prefix text length {} exceeds maximum allowed (64 MB)",
                text_len
            )));
        }
        let rem_after_text_len = bytes.len().saturating_sub(reader.position() as usize);
        if text_len > rem_after_text_len {
            return Err(GeruError::Custom(format!(
                "Prefix text length {} exceeds remaining cache bytes {}",
                text_len, rem_after_text_len
            )));
        }
        let mut text_buf = vec![0u8; text_len];
        reader.read_exact(&mut text_buf)?;
        let prefix_text = String::from_utf8(text_buf)
            .map_err(|e| GeruError::Custom(format!("Invalid UTF-8 prefix text: {}", e)))?;

        let rem_before_tokens = bytes.len().saturating_sub(reader.position() as usize);
        let token_bytes = prefix_len
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| GeruError::Custom("Prefix token byte size overflow".to_string()))?;
        if token_bytes > rem_before_tokens {
            return Err(GeruError::Custom(format!(
                "Prefix token byte size {} exceeds remaining cache bytes {}",
                token_bytes, rem_before_tokens
            )));
        }
        let mut prefix_token_ids = Vec::with_capacity(prefix_len);
        for _ in 0..prefix_len {
            prefix_token_ids.push(reader.read_u32::<LittleEndian>()?);
        }

        let layer_kv_elements = prefix_len
            .checked_mul(n_kv_heads)
            .and_then(|x| x.checked_mul(head_dim))
            .ok_or_else(|| GeruError::Custom("Cache element count overflow".to_string()))?;
        let layer_kv_bytes = layer_kv_elements
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| GeruError::Custom("Cache layer byte size overflow".to_string()))?;
        let total_kv_bytes = n_layers
            .checked_mul(layer_kv_bytes)
            .and_then(|x| x.checked_mul(2))
            .ok_or_else(|| GeruError::Custom("Cache total byte size overflow".to_string()))?;
        let rem_before_kv = bytes.len().saturating_sub(reader.position() as usize);
        if total_kv_bytes > rem_before_kv {
            return Err(GeruError::Custom(format!(
                "Invalid cache file: total required KV bytes ({}) exceeds remaining buffer size ({})",
                total_kv_bytes, rem_before_kv
            )));
        }

        let mut per_layer_k = Vec::with_capacity(n_layers);
        let mut per_layer_v = Vec::with_capacity(n_layers);

        for layer_idx in 0..n_layers {
            let mut k_layer = vec![0.0f32; layer_kv_elements];
            for (elem_idx, k_item) in k_layer.iter_mut().enumerate() {
                let val = reader.read_f32::<LittleEndian>()?;
                if !val.is_finite() {
                    return Err(GeruError::Custom(format!(
                        "[GERU-SECURITY] non-finite K cache value at layer {} index {}",
                        layer_idx, elem_idx
                    )));
                }
                *k_item = val;
            }
            per_layer_k.push(k_layer);

            let mut v_layer = vec![0.0f32; layer_kv_elements];
            for (elem_idx, v_item) in v_layer.iter_mut().enumerate() {
                let val = reader.read_f32::<LittleEndian>()?;
                if !val.is_finite() {
                    return Err(GeruError::Custom(format!(
                        "[GERU-SECURITY] non-finite V cache value at layer {} index {}",
                        layer_idx, elem_idx
                    )));
                }
                *v_item = val;
            }
            per_layer_v.push(v_layer);
        }

        Ok(Self {
            prefix_text,
            prefix_token_ids,
            prefix_len,
            n_layers,
            n_kv_heads,
            head_dim,
            per_layer_k,
            per_layer_v,
        })
    }
}
