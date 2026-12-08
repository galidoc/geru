//! # Error Types for GERu
//!
//! Provides descriptive, panic-free error handling across GGUF parsing, OS memory operations,
//! tensor dimension matching, and hardware-accelerated compute execution.

use std::fmt;

/// Primary error enumeration for all GERu runtime, memory, and parsing operations.
#[derive(Debug)]
pub enum GeruError {
    /// Failure during GGUF binary format parsing (e.g. invalid magic, malformed metadata).
    GgufParseError(String),
    /// Standard I/O error during file read, seek, or memory-mapping.
    IoError(std::io::Error),
    /// Failure in OS kernel virtual memory APIs (PrefetchVirtualMemory, DiscardVirtualMemory, madvise).
    OsMemoryError(String),
    /// Incompatible tensor dimensions or shape mismatch during compute.
    DimensionMismatch {
        expected: Vec<u64>,
        actual: Vec<u64>,
        context: String,
    },
    /// Unsupported or unrecognized GGML numerical quantization type.
    UnsupportedType(u32),
    /// A required tensor (e.g. `token_embd.weight`, `output_norm.weight`) is missing.
    MissingTensor(String),
    /// A required metadata key (e.g. `{arch}.block_count`, `{arch}.embedding_length`) is missing.
    MissingMetadata(String),
    /// Tensor byte envelope extends beyond file boundary.
    InvalidTensorBounds {
        name: String,
        offset: u64,
        size: u64,
        file_size: u64,
    },
    /// Invalid model configuration or hyperparameter geometry.
    InvalidConfig(String),
    /// A token ID is outside the vocabulary size of the embedding table (no modulo wrapping).
    TokenOutOfVocabulary {
        /// The offending token id provided by the caller.
        token_id: u32,
        /// Number of embedding rows (vocabulary size) in the table.
        vocab_size: u64,
    },
    /// Generic or context-specific runtime error.
    Custom(String),
}

impl fmt::Display for GeruError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GeruError::GgufParseError(msg) => write!(f, "GGUF parse error: {}", msg),
            GeruError::IoError(err) => write!(f, "I/O error: {}", err),
            GeruError::OsMemoryError(msg) => write!(f, "OS virtual memory error: {}", msg),
            GeruError::DimensionMismatch { expected, actual, context } => {
                write!(
                    f,
                    "Dimension mismatch in {}: expected {:?}, got {:?}",
                    context, expected, actual
                )
            }
            GeruError::UnsupportedType(t) => write!(f, "Unsupported GGML tensor type: {}", t),
            GeruError::MissingTensor(name) => write!(f, "Missing required tensor: {}", name),
            GeruError::MissingMetadata(key) => write!(f, "Missing required metadata key: {}", key),
            GeruError::InvalidTensorBounds { name, offset, size, file_size } => {
                write!(
                    f,
                    "Tensor '{}' out of bounds: offset {} + size {} > file_size {}",
                    name, offset, size, file_size
                )
            }
            GeruError::InvalidConfig(msg) => write!(f, "Invalid model configuration: {}", msg),
            GeruError::TokenOutOfVocabulary { token_id, vocab_size } => {
                write!(
                    f,
                    "Token id {} out of vocabulary: embedding table has {} rows",
                    token_id, vocab_size
                )
            }
            GeruError::Custom(msg) => write!(f, "{}", msg),
        }
    }
}

impl std::error::Error for GeruError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            GeruError::IoError(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for GeruError {
    fn from(err: std::io::Error) -> Self {
        GeruError::IoError(err)
    }
}

impl From<String> for GeruError {
    fn from(msg: String) -> Self {
        GeruError::Custom(msg)
    }
}

impl From<&str> for GeruError {
    fn from(msg: &str) -> Self {
        GeruError::Custom(msg.to_string())
    }
}
