//! # Canonical GGUF v3 Model Generator
//!
//! Provides mathematically authentic synthetic GGUF v3 model file generation for
//! Qwen3, Qwen2.5, and lightweight unit testing architectures.
//!
//! Generates valid GGUF headers, complete metadata key-value tables (including architecture,
//! hyper-parameters, and embedded BPE vocabulary), canonical global tensors (`token_embd.weight`,
//! `output_norm.weight`, `output.weight`), and all 11 standard per-layer Transformer tensors
//! (`attn_norm`, `attn_q`, `attn_k`, `attn_v`, `attn_q_norm`, `attn_k_norm`, `attn_output`,
//! `ffn_norm`, `ffn_gate`, `ffn_up`, `ffn_down`) aligned to 32-byte boundaries with deterministic
//! non-zero float values.

use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Seek, Write};
use std::path::Path;
use byteorder::{LittleEndian, WriteBytesExt};

use crate::error::GeruError;
use crate::quant::f32_to_f16;
use crate::tokenizer::{TOKEN_EOS_QWEN, TOKEN_IM_END, TOKEN_IM_START};

// Model Architecture Presets

/// Architecture presets for canonical GGUF v3 generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArchPreset {
    /// Qwen3-0.6B: 28 layers, d_model = 1024, d_ffn = 3072, n_heads = 16, n_kv_heads = 8, head_dim = 128
    Qwen3_0_6B,
    /// Qwen3-4B: 36 layers, d_model = 2560, d_ffn = 9728, n_heads = 32, n_kv_heads = 8, head_dim = 128 (q_dim = 4096)
    Qwen3_4B,
    /// Qwen2.5-0.5B: 24 layers, d_model = 896, d_ffn = 4864, n_heads = 14, n_kv_heads = 2, head_dim = 64
    Qwen2_5_0_5B,
    /// Qwen2.5-1.5B: 28 layers, d_model = 1536, d_ffn = 8960, n_heads = 12, n_kv_heads = 2, head_dim = 128
    Qwen2_5_1_5B,
    /// MiniTest: 2 layers, d_model = 128, d_ffn = 384, n_heads = 4, n_kv_heads = 2, head_dim = 32, vocab_size = 256
    MiniTest,
}

impl ModelArchPreset {
    /// Returns the canonical architecture name (e.g. `"qwen3"` or `"qwen2"`).
    pub fn arch_name(&self) -> &'static str {
        match self {
            ModelArchPreset::Qwen3_0_6B | ModelArchPreset::Qwen3_4B | ModelArchPreset::MiniTest => {
                "qwen3"
            }
            ModelArchPreset::Qwen2_5_0_5B | ModelArchPreset::Qwen2_5_1_5B => "qwen2",
        }
    }

    /// Number of Transformer layers.
    pub fn block_count(&self) -> usize {
        match self {
            ModelArchPreset::Qwen3_0_6B => 28,
            ModelArchPreset::Qwen3_4B => 36,
            ModelArchPreset::Qwen2_5_0_5B => 24,
            ModelArchPreset::Qwen2_5_1_5B => 28,
            ModelArchPreset::MiniTest => 2,
        }
    }

    /// Model embedding dimension (`d_model`).
    pub fn embedding_length(&self) -> usize {
        match self {
            ModelArchPreset::Qwen3_0_6B => 1024,
            ModelArchPreset::Qwen3_4B => 2560,
            ModelArchPreset::Qwen2_5_0_5B => 896,
            ModelArchPreset::Qwen2_5_1_5B => 1536,
            ModelArchPreset::MiniTest => 128,
        }
    }

    /// Feed-forward intermediate dimension (`d_ffn`).
    pub fn feed_forward_length(&self) -> usize {
        match self {
            ModelArchPreset::Qwen3_0_6B => 3072,
            ModelArchPreset::Qwen3_4B => 9728,
            ModelArchPreset::Qwen2_5_0_5B => 4864,
            ModelArchPreset::Qwen2_5_1_5B => 8960,
            ModelArchPreset::MiniTest => 384,
        }
    }

    /// Number of attention query heads (`H_q`).
    pub fn head_count(&self) -> usize {
        match self {
            ModelArchPreset::Qwen3_0_6B => 16,
            ModelArchPreset::Qwen3_4B => 32,
            ModelArchPreset::Qwen2_5_0_5B => 14,
            ModelArchPreset::Qwen2_5_1_5B => 12,
            ModelArchPreset::MiniTest => 4,
        }
    }

    /// Number of attention key/value heads (`H_kv`).
    pub fn head_count_kv(&self) -> usize {
        match self {
            ModelArchPreset::Qwen3_0_6B => 8,
            ModelArchPreset::Qwen3_4B => 8,
            ModelArchPreset::Qwen2_5_0_5B => 2,
            ModelArchPreset::Qwen2_5_1_5B => 2,
            ModelArchPreset::MiniTest => 2,
        }
    }

    /// Dimension of each attention head (`d_head`).
    pub fn head_dim(&self) -> usize {
        match self {
            ModelArchPreset::Qwen3_0_6B => 128,
            ModelArchPreset::Qwen3_4B => 128,
            ModelArchPreset::Qwen2_5_0_5B => 64,
            ModelArchPreset::Qwen2_5_1_5B => 128,
            ModelArchPreset::MiniTest => 32,
        }
    }

    /// Default vocabulary size for this preset.
    pub fn default_vocab_size(&self) -> usize {
        match self {
            ModelArchPreset::MiniTest => 256,
            _ => 1024, // Compact default for fast synthetic generation
        }
    }
}

// GGUF Metadata Serialization Helpers

fn write_str<W: Write>(w: &mut W, s: &str) -> std::io::Result<()> {
    w.write_u64::<LittleEndian>(s.len() as u64)?;
    w.write_all(s.as_bytes())?;
    Ok(())
}

fn write_meta_str<W: Write>(w: &mut W, key: &str, val: &str) -> std::io::Result<()> {
    write_str(w, key)?;
    w.write_u32::<LittleEndian>(8)?; // GGUF type 8 = String
    write_str(w, val)?;
    Ok(())
}

fn write_meta_u32<W: Write>(w: &mut W, key: &str, val: u32) -> std::io::Result<()> {
    write_str(w, key)?;
    w.write_u32::<LittleEndian>(4)?; // GGUF type 4 = U32
    w.write_u32::<LittleEndian>(val)?;
    Ok(())
}

fn write_meta_f32<W: Write>(w: &mut W, key: &str, val: f32) -> std::io::Result<()> {
    write_str(w, key)?;
    w.write_u32::<LittleEndian>(6)?; // GGUF type 6 = F32
    w.write_f32::<LittleEndian>(val)?;
    Ok(())
}

fn write_meta_bool<W: Write>(w: &mut W, key: &str, val: bool) -> std::io::Result<()> {
    write_str(w, key)?;
    w.write_u32::<LittleEndian>(7)?; // GGUF type 7 = Bool
    w.write_u8(if val { 1 } else { 0 })?;
    Ok(())
}

fn write_meta_string_array<W: Write>(w: &mut W, key: &str, arr: &[String]) -> std::io::Result<()> {
    write_str(w, key)?;
    w.write_u32::<LittleEndian>(9)?; // GGUF type 9 = Array
    w.write_u32::<LittleEndian>(8)?; // Item type 8 = String
    w.write_u64::<LittleEndian>(arr.len() as u64)?;
    for s in arr {
        write_str(w, s)?;
    }
    Ok(())
}

// Canonical GGUF Generator

struct TensorSpec {
    name: String,
    dims: Vec<u64>,
    type_id: u32, // 0 = F32, 1 = F16
    rel_offset: u64,
    byte_len: u64,
}

/// Generates an architecturally authentic canonical GGUF v3 model file on disk.
///
/// Encodes:
/// - GGUF v3 magic and version header.
/// - Full metadata table (`general.architecture`, `{arch}.block_count`, `{arch}.embedding_length`,
///   `{arch}.feed_forward_length`, `{arch}.attention.head_count`, `{arch}.attention.head_count_kv`,
///   `{arch}.attention.key_length`, `{arch}.rope.freq_base`, `{arch}.context_length`,
///   `tokenizer.ggml.model`, `tokenizer.ggml.tokens`, `tokenizer.ggml.bos_token_id`, `eos_token_id`).
/// - All 3 global tensors (`token_embd.weight`, `output_norm.weight`, `output.weight`).
/// - All 11 canonical per-layer tensors (`attn_norm.weight`, `attn_q.weight`, `attn_k.weight`,
///   `attn_v.weight`, `attn_q_norm.weight`, `attn_k_norm.weight`, `attn_output.weight`,
///   `ffn_norm.weight`, `ffn_gate.weight`, `ffn_up.weight`, `ffn_down.weight`) per block.
/// - 32-byte alignment for all tensor payloads.
/// - Deterministic non-zero float values.
///
/// Returns the total bytes written to the file.
pub fn generate_canonical_gguf_v3(
    output_path: &Path,
    preset: ModelArchPreset,
    num_layers_override: Option<usize>,
    vocab_size_override: Option<usize>,
) -> Result<u64, GeruError> {
    generate_canonical_gguf_v3_with_context_length(
        output_path,
        preset,
        num_layers_override,
        vocab_size_override,
        None,
    )
}

/// Same generator surface as [`generate_canonical_gguf_v3`] plus an optional
/// `{arch}.context_length` override (test helper: lets a test craft a
/// model whose trained-position bound is small enough for the per-doc
/// `L_b <= context_length` correctness fence to be observed cheaply, instead
/// of the preset's hardcoded 32768 tokens). `None` keeps the preset value --
/// byte-identical to the default output.
pub fn generate_canonical_gguf_v3_with_context_length(
    output_path: &Path,
    preset: ModelArchPreset,
    num_layers_override: Option<usize>,
    vocab_size_override: Option<usize>,
    context_length_override: Option<u32>,
) -> Result<u64, GeruError> {
    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent)?;
    }

    let arch = preset.arch_name();
    let context_length = context_length_override.unwrap_or(32768u32);
    let layers = num_layers_override.unwrap_or_else(|| preset.block_count());
    let vocab_size = vocab_size_override.unwrap_or_else(|| preset.default_vocab_size());
    let d_model = preset.embedding_length();
    let d_ffn = preset.feed_forward_length();
    let n_heads = preset.head_count();
    let n_kv_heads = preset.head_count_kv();
    let head_dim = preset.head_dim();

    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;

    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(output_path)?;

    let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);

    // 1. Build Vocabulary Array & Special Token IDs
    let (eos_id, bos_id) = if vocab_size >= 151646 {
        (151643u32, 151643u32)
    } else if vocab_size == 0 {
        return Err(GeruError::InvalidConfig(
            "vocab_size must be > 0".to_string(),
        ));
    } else {
        let last = (vocab_size - 1) as u32;
        (last, last)
    };

    let mut tokens: Vec<String> = Vec::with_capacity(vocab_size);
    for i in 0..vocab_size {
        if i as u32 == eos_id {
            tokens.push(TOKEN_EOS_QWEN.to_string());
        } else if vocab_size >= 151646 && i == 151644 {
            tokens.push(TOKEN_IM_START.to_string());
        } else if vocab_size >= 151646 && i == 151645 {
            tokens.push(TOKEN_IM_END.to_string());
        } else if vocab_size < 151646 && i as u32 + 2 == eos_id {
            tokens.push(TOKEN_IM_START.to_string());
        } else if vocab_size < 151646 && i as u32 + 1 == eos_id {
            tokens.push(TOKEN_IM_END.to_string());
        } else if i < 128 {
            let ch = i as u8 as char;
            if ch.is_ascii_graphic() {
                tokens.push(ch.to_string());
            } else {
                tokens.push(format!("<0x{:02X}>", i));
            }
        } else {
            tokens.push(format!("token_{}", i));
        }
    }

    let mut merges: Vec<String> = Vec::new();
    if vocab_size >= 4 {
        for i in 0..(vocab_size.min(64) / 2) {
            let t0 = &tokens[i * 2];
            let t1 = &tokens[i * 2 + 1];
            if !t0.contains(' ') && !t1.contains(' ') {
                merges.push(format!("{} {}", t0, t1));
            }
        }
    }

    // 2. Plan Tensor Descriptors
    let mut tensor_specs: Vec<TensorSpec> = Vec::with_capacity(3 + layers * 11);
    let mut running_offset = 0u64;

    let add_tensor = |name: String, dims: Vec<u64>, type_id: u32, specs: &mut Vec<TensorSpec>, offset: &mut u64| {
        let num_elements: u64 = dims.iter().product();
        let bytes_per_elem = if type_id == 0 { 4u64 } else { 2u64 };
        let byte_len = num_elements * bytes_per_elem;

        // Align running offset to 32 bytes
        let aligned_offset = (*offset + 31) & !31;
        specs.push(TensorSpec {
            name,
            dims,
            type_id,
            rel_offset: aligned_offset,
            byte_len,
        });
        *offset = aligned_offset + byte_len;
    };

    // Global Tensors:
    // token_embd.weight: [d_model, vocab_size] (F16)
    add_tensor(
        "token_embd.weight".to_string(),
        vec![d_model as u64, vocab_size as u64],
        1,
        &mut tensor_specs,
        &mut running_offset,
    );
    // output_norm.weight: [d_model] (F32)
    add_tensor(
        "output_norm.weight".to_string(),
        vec![d_model as u64],
        0,
        &mut tensor_specs,
        &mut running_offset,
    );
    // output.weight: [d_model, vocab_size] (F16)
    add_tensor(
        "output.weight".to_string(),
        vec![d_model as u64, vocab_size as u64],
        1,
        &mut tensor_specs,
        &mut running_offset,
    );

    // Per-layer Tensors:
    for l in 0..layers {
        // blk.{l}.attn_norm.weight: [d_model] (F32)
        add_tensor(
            format!("blk.{}.attn_norm.weight", l),
            vec![d_model as u64],
            0,
            &mut tensor_specs,
            &mut running_offset,
        );
        // blk.{l}.attn_q.weight: [d_model, q_dim] (F16)
        add_tensor(
            format!("blk.{}.attn_q.weight", l),
            vec![d_model as u64, q_dim as u64],
            1,
            &mut tensor_specs,
            &mut running_offset,
        );
        // blk.{l}.attn_k.weight: [d_model, kv_dim] (F16)
        add_tensor(
            format!("blk.{}.attn_k.weight", l),
            vec![d_model as u64, kv_dim as u64],
            1,
            &mut tensor_specs,
            &mut running_offset,
        );
        // blk.{l}.attn_v.weight: [d_model, kv_dim] (F16)
        add_tensor(
            format!("blk.{}.attn_v.weight", l),
            vec![d_model as u64, kv_dim as u64],
            1,
            &mut tensor_specs,
            &mut running_offset,
        );
        // blk.{l}.attn_q_norm.weight: [head_dim] (F32)
        add_tensor(
            format!("blk.{}.attn_q_norm.weight", l),
            vec![head_dim as u64],
            0,
            &mut tensor_specs,
            &mut running_offset,
        );
        // blk.{l}.attn_k_norm.weight: [head_dim] (F32)
        add_tensor(
            format!("blk.{}.attn_k_norm.weight", l),
            vec![head_dim as u64],
            0,
            &mut tensor_specs,
            &mut running_offset,
        );
        // blk.{l}.attn_output.weight: [q_dim, d_model] (F16)
        add_tensor(
            format!("blk.{}.attn_output.weight", l),
            vec![q_dim as u64, d_model as u64],
            1,
            &mut tensor_specs,
            &mut running_offset,
        );
        // blk.{l}.ffn_norm.weight: [d_model] (F32)
        add_tensor(
            format!("blk.{}.ffn_norm.weight", l),
            vec![d_model as u64],
            0,
            &mut tensor_specs,
            &mut running_offset,
        );
        // blk.{l}.ffn_gate.weight: [d_model, d_ffn] (F16)
        add_tensor(
            format!("blk.{}.ffn_gate.weight", l),
            vec![d_model as u64, d_ffn as u64],
            1,
            &mut tensor_specs,
            &mut running_offset,
        );
        // blk.{l}.ffn_up.weight: [d_model, d_ffn] (F16)
        add_tensor(
            format!("blk.{}.ffn_up.weight", l),
            vec![d_model as u64, d_ffn as u64],
            1,
            &mut tensor_specs,
            &mut running_offset,
        );
        // blk.{l}.ffn_down.weight: [d_ffn, d_model] (F16)
        add_tensor(
            format!("blk.{}.ffn_down.weight", l),
            vec![d_ffn as u64, d_model as u64],
            1,
            &mut tensor_specs,
            &mut running_offset,
        );
    }

    // 3. Write GGUF Header
    writer.write_all(b"GGUF")?;
    writer.write_u32::<LittleEndian>(3)?; // GGUF Version 3
    writer.write_u64::<LittleEndian>(tensor_specs.len() as u64)?;
    let metadata_kv_count = 17u64;
    writer.write_u64::<LittleEndian>(metadata_kv_count)?;

    // 4. Write Metadata Table
    write_meta_str(&mut writer, "general.architecture", arch)?;
    write_meta_u32(&mut writer, &format!("{}.block_count", arch), layers as u32)?;
    write_meta_u32(&mut writer, &format!("{}.embedding_length", arch), d_model as u32)?;
    write_meta_u32(&mut writer, &format!("{}.feed_forward_length", arch), d_ffn as u32)?;
    write_meta_u32(&mut writer, &format!("{}.attention.head_count", arch), n_heads as u32)?;
    write_meta_u32(&mut writer, &format!("{}.attention.head_count_kv", arch), n_kv_heads as u32)?;
    write_meta_u32(&mut writer, &format!("{}.attention.key_length", arch), head_dim as u32)?;
    write_meta_f32(&mut writer, &format!("{}.attention.layer_norm_rms_epsilon", arch), 1e-6)?;
    write_meta_f32(&mut writer, &format!("{}.rope.freq_base", arch), 1_000_000.0)?;
    write_meta_u32(&mut writer, &format!("{}.context_length", arch), context_length)?;
    write_meta_u32(&mut writer, "general.alignment", 32u32)?;
    write_meta_str(&mut writer, "tokenizer.ggml.model", "gpt2")?;
    write_meta_string_array(&mut writer, "tokenizer.ggml.tokens", &tokens)?;
    write_meta_string_array(&mut writer, "tokenizer.ggml.merges", &merges)?;
    write_meta_u32(&mut writer, "tokenizer.ggml.bos_token_id", bos_id)?;
    write_meta_u32(&mut writer, "tokenizer.ggml.eos_token_id", eos_id)?;
    write_meta_bool(&mut writer, "tokenizer.ggml.add_eos_token", arch.starts_with("qwen3"))?;

    // 5. Write Tensor Information Table
    for spec in &tensor_specs {
        write_str(&mut writer, &spec.name)?;
        writer.write_u32::<LittleEndian>(spec.dims.len() as u32)?;
        for &d in &spec.dims {
            writer.write_u64::<LittleEndian>(d)?;
        }
        writer.write_u32::<LittleEndian>(spec.type_id)?;
        writer.write_u64::<LittleEndian>(spec.rel_offset)?;
    }

    // 6. Align Writer to Data Base Offset
    let header_pos = writer.stream_position()?;
    let data_base_offset = (header_pos + 31) & !31;
    let padding_before_data = (data_base_offset - header_pos) as usize;
    if padding_before_data > 0 {
        writer.write_all(&vec![0u8; padding_before_data])?;
    }

    // 7. Write Tensor Data Buffers
    // Prepare reusable deterministic float patterns
    let f16_pattern: Vec<u8> = {
        let mut buf = Vec::with_capacity(512);
        for i in 0..256 {
            let val = ((i as f32 * 0.137).sin() * 0.25).clamp(-1.0, 1.0);
            let h = f32_to_f16(val);
            buf.push((h & 0xFF) as u8);
            buf.push(((h >> 8) & 0xFF) as u8);
        }
        buf
    };

    let f32_norm_pattern: Vec<u8> = {
        let mut buf = Vec::with_capacity(512);
        for _ in 0..128 {
            let bytes = 1.0f32.to_le_bytes();
            buf.extend_from_slice(&bytes);
        }
        buf
    };

    let mut current_offset = 0u64;

    for spec in &tensor_specs {
        // Write inter-tensor padding if necessary
        if spec.rel_offset > current_offset {
            let pad = (spec.rel_offset - current_offset) as usize;
            writer.write_all(&vec![0u8; pad])?;
            current_offset = spec.rel_offset;
        }

        let pattern = if spec.type_id == 0 {
            &f32_norm_pattern
        } else {
            &f16_pattern
        };

        let mut written_for_tensor = 0u64;
        while written_for_tensor < spec.byte_len {
            let remaining = (spec.byte_len - written_for_tensor) as usize;
            let to_write = remaining.min(pattern.len());
            writer.write_all(&pattern[..to_write])?;
            written_for_tensor += to_write as u64;
        }

        current_offset += spec.byte_len;
    }

    writer.flush()?;
    let total_written = writer.stream_position()?;
    Ok(total_written)
}
