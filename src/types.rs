//! # Core Numerical Types & Tensor Descriptors for GERu
//!
//! Defines standard GGML binary quantization types, block-level geometry, and tensor descriptors
//! matching the standard GGUF v2/v3 specification.

use crate::error::GeruError;

/// Numerical precision and quantization format identifiers defined in GGML / GGUF v2/v3.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GgmlType {
    /// 32-bit single-precision floating point (4 bytes per element)
    F32 = 0,
    /// 16-bit IEEE 754 half-precision floating point (2 bytes per element)
    F16 = 1,
    /// 4-bit quantization, symmetric (32 elements per block, 18 bytes)
    Q4_0 = 2,
    /// 4-bit quantization, asymmetric (32 elements per block, 20 bytes)
    Q4_1 = 3,
    /// 8-bit quantization, symmetric (32 elements per block, 34 bytes)
    Q8_0 = 8,
    /// k-quant 4-bit quantization (256 elements per block, 144 bytes)
    Q4_K = 12,
    /// k-quant 6-bit quantization (256 elements per block, 210 bytes)
    Q6_K = 14,
    /// 8-bit signed integer (1 byte per element)
    I8 = 24,
    /// 16-bit signed integer (2 bytes per element)
    I16 = 25,
    /// 32-bit signed integer (4 bytes per element)
    I32 = 26,
    /// 16-bit Brain Floating Point (2 bytes per element)
    BF16 = 30,
}

impl GgmlType {
    /// Converts a raw uint32 type identifier from a GGUF tensor info table into a `GgmlType`.
    ///
    /// Accepts both canonical 30 and legacy 29 for `BF16` to ensure complete backwards compatibility.
    pub fn from_u32(val: u32) -> Result<Self, GeruError> {
        match val {
            0 => Ok(GgmlType::F32),
            1 => Ok(GgmlType::F16),
            2 => Ok(GgmlType::Q4_0),
            3 => Ok(GgmlType::Q4_1),
            8 => Ok(GgmlType::Q8_0),
            12 => Ok(GgmlType::Q4_K),
            14 => Ok(GgmlType::Q6_K),
            24 => Ok(GgmlType::I8),
            25 => Ok(GgmlType::I16),
            26 => Ok(GgmlType::I32),
            29 | 30 => Ok(GgmlType::BF16),
            other => Err(GeruError::UnsupportedType(other)),
        }
    }

    /// Number of logical scalar elements packed inside a single quantization block.
    ///
    /// For unquantized types (`F32`, `F16`, `BF16`, integer types), this is `1`.
    /// For legacy quantizations (`Q4_0`, `Q4_1`, `Q8_0`), this is `32`.
    /// For k-quants (`Q4_K`, `Q6_K`), this is `256`.
    pub fn block_elements(&self) -> usize {
        match self {
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 |
            GgmlType::I8 | GgmlType::I16 | GgmlType::I32 => 1,
            GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q8_0 => 32,
            GgmlType::Q4_K | GgmlType::Q6_K => 256,
        }
    }

    /// Total binary byte size of a single quantization block.
    pub fn block_bytes(&self) -> usize {
        match self {
            GgmlType::F32 => 4,
            GgmlType::F16 => 2,
            GgmlType::BF16 => 2,
            GgmlType::I8 => 1,
            GgmlType::I16 => 2,
            GgmlType::I32 => 4,
            GgmlType::Q4_0 => 18,   // 2 bytes f16 delta + 16 bytes quantized nibbles
            GgmlType::Q4_1 => 20,   // 2 bytes f16 delta + 2 bytes f16 min + 16 bytes quantized nibbles
            GgmlType::Q8_0 => 34,   // 2 bytes f16 delta + 32 bytes i8 quants
            GgmlType::Q4_K => 144,  // 2 bytes f16 d + 2 bytes f16 dmin + 12 bytes scales + 128 bytes qs
            GgmlType::Q6_K => 210,  // 128 bytes ql + 64 bytes qh + 16 bytes scales + 2 bytes f16 d
        }
    }

    /// Calculates the exact byte buffer size needed to store `n_elements` of this type.
    ///
    /// Handles partial-block rounding up if elements do not align to block boundaries.
    /// Uses checked multiplication to prevent integer overflow.
    pub fn byte_size_for_elements(&self, n_elements: usize) -> usize {
        self.checked_byte_size_for_elements(n_elements)
            .expect("byte_size_for_elements: integer overflow")
    }

    /// Checked variant of `byte_size_for_elements`, returning `None` on integer overflow.
    pub fn checked_byte_size_for_elements(&self, n_elements: usize) -> Option<usize> {
        let blk_elems = self.block_elements();
        let blk_bytes = self.block_bytes();
        let n_blocks = n_elements.div_ceil(blk_elems);
        n_blocks.checked_mul(blk_bytes)
    }
}

/// Metadata descriptor for a single weight tensor inside a GGUF container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorDesc {
    /// Canonical tensor name (e.g. `blk.0.attn_q.weight`, `token_embd.weight`).
    pub name: String,
    /// Tensor dimension sizes. GGUF stores dimensions in column-major order:
    /// `dims[0]` is columns (contiguous inner dimension), `dims[1]` is rows (outer dimension).
    pub dims: Vec<u64>,
    /// Number of dimensions (`dims.len()`).
    pub n_dims: u32,
    /// GGML numerical data type.
    pub ggml_type: GgmlType,
    /// Relative offset from the GGUF tensor data section base.
    pub rel_offset: u64,
    /// Absolute byte offset within the physical file on disk.
    pub abs_file_offset: u64,
    /// Total binary byte size occupied by this tensor.
    pub byte_len: u64,
}

impl TensorDesc {
    /// Total number of logical elements in the tensor (product of all dimensions).
    pub fn num_elements(&self) -> usize {
        if self.dims.is_empty() {
            0
        } else {
            self.dims
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(usize::MAX)
        }
    }

    /// Number of columns / contiguous dimension (inner dimension `dims[0]`).
    /// Returns 0 if dimensions are empty.
    pub fn cols(&self) -> usize {
        self.dims.first().copied().unwrap_or(0) as usize
    }

    /// Number of rows / outer dimension (dimension `dims[1]`).
    /// Returns 1 for 1D vectors and 0 if dimensions are empty.
    pub fn rows(&self) -> usize {
        if self.dims.is_empty() {
            0
        } else if self.dims.len() == 1 {
            1
        } else {
            self.dims[1] as usize
        }
    }

    /// Returns the dimension at the specified index, or 1 if index >= `dims.len()`.
    pub fn dim(&self, index: usize) -> usize {
        self.dims.get(index).copied().unwrap_or(1) as usize
    }
}

/// Compute execution device preference (`--device auto|gpu|cuda|vulkan|cpu` or `GERU_DEVICE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DevicePreference {
    /// Auto-detect CUDA / Vulkan GPU when present; fall back cleanly to CPU otherwise.
    #[default]
    Auto,
    /// Require GPU acceleration (CUDA PTX on `.geru` or Vulkan); return an explicit error if unavailable.
    Gpu,
    /// Require the native CUDA PTX backend without silent Vulkan or CPU fallback.
    Cuda,
    /// Require the bare-metal Vulkan GPU backend without CUDA selection or CPU fallback.
    Vulkan,
    /// Force pure CPU SIMD execution without touching GPU backends.
    Cpu,
}

impl DevicePreference {
    /// Parses CLI / `GERU_DEVICE` string values (`auto`, `gpu`, `cuda`, `vulkan`, `cpu`).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "gpu" => Ok(Self::Gpu),
            "vulkan" => Ok(Self::Vulkan),
            "cuda" => Ok(Self::Cuda),
            "cpu" => Ok(Self::Cpu),
            other => Err(format!(
                "Invalid device preference '{}'; expected auto|gpu|cuda|vulkan|cpu",
                other
            )),
        }
    }

    /// Canonical lowercase label for logs and telemetry.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gpu => "gpu",
            Self::Cuda => "cuda",
            Self::Vulkan => "vulkan",
            Self::Cpu => "cpu",
        }
    }
}

impl std::fmt::Display for DevicePreference {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for DevicePreference {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// Canonical GPU adapter selector (`--gpu-device <index|uuid>` / `GERU_GPU_DEVICE`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum GpuDeviceSelector {
    #[default]
    Auto,
    Ordinal(usize),
    Uuid([u8; 16]),
    /// Lowercase normalized hex prefix (4..32 chars) for convenient `GPU-<prefix>` selection.
    UuidPrefix(String),
}

/// Formats a 16-byte GPU hardware UUID in NVIDIA canonical lowercase `GPU-...` form.
pub fn format_gpu_uuid(uuid: &[u8; 16]) -> String {
    format!(
        "GPU-{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        uuid[0], uuid[1], uuid[2], uuid[3],
        uuid[4], uuid[5],
        uuid[6], uuid[7],
        uuid[8], uuid[9],
        uuid[10], uuid[11], uuid[12], uuid[13], uuid[14], uuid[15]
    )
}

/// Formats a compact UUID prefix (`GPU-xxxxxxxx`) for 1-line startup telemetry.
pub fn format_gpu_uuid_short(uuid: &[u8; 16]) -> String {
    format!(
        "GPU-{:02x}{:02x}{:02x}{:02x}",
        uuid[0], uuid[1], uuid[2], uuid[3]
    )
}

/// Parses 32-hex / dashed / `GPU-`-prefixed UUID string into raw 16-byte representation.
pub fn parse_gpu_uuid_bytes(raw: &str) -> Option<[u8; 16]> {
    let hex = strip_gpu_uuid_syntax(raw)?;
    if hex.len() != 32 {
        return None;
    }
    let mut out = [0u8; 16];
    for (idx, chunk) in out.iter_mut().enumerate() {
        *chunk = u8::from_str_radix(&hex[idx * 2..idx * 2 + 2], 16).ok()?;
    }
    Some(out)
}

fn strip_gpu_uuid_syntax(raw: &str) -> Option<String> {
    let mut s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if s.as_bytes()
        .get(..4)
        .is_some_and(|p| p.eq_ignore_ascii_case(b"gpu-"))
    {
        s = &s[4..];
    }
    s = s.trim_start_matches('{').trim_end_matches('}');
    let mut hex = String::with_capacity(32);
    for ch in s.chars() {
        if ch == '-' {
            continue;
        }
        if !ch.is_ascii_hexdigit() {
            return None;
        }
        hex.push(ch.to_ascii_lowercase());
    }
    if hex.is_empty() {
        None
    } else {
        Some(hex)
    }
}

impl GpuDeviceSelector {
    /// Parses `auto`, non-negative integer ordinal (`0`, `1`, ...), full `GPU-<uuid>`, or hex prefix (`>= 4` hex digits).
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if trimmed.len() <= 3 && trimmed.chars().all(|c| c.is_ascii_digit()) {
            let ord = trimmed.parse::<usize>().map_err(|e| {
                format!("Invalid --gpu-device ordinal '{}': {}", trimmed, e)
            })?;
            return Ok(Self::Ordinal(ord));
        }
        if let Some(bytes) = parse_gpu_uuid_bytes(trimmed) {
            return Ok(Self::Uuid(bytes));
        }
        let has_uuid_hint = trimmed
            .as_bytes()
            .get(..4)
            .is_some_and(|p| p.eq_ignore_ascii_case(b"gpu-"))
            || trimmed.contains('-');
        if let Some(hex) = strip_gpu_uuid_syntax(trimmed) {
            if (has_uuid_hint && hex.len() >= 4 && hex.len() < 32)
                || (hex.len() >= 6 && hex.len() < 32)
            {
                return Ok(Self::UuidPrefix(hex));
            }
        }
        Err(format!(
            "Invalid --gpu-device '{}': expected 'auto', integer index, 'GPU-<uuid>', or hex UUID prefix",
            geru_format::sanitize_for_terminal(trimmed)
        ))
    }

    #[inline]
    pub fn is_auto(&self) -> bool {
        matches!(self, Self::Auto)
    }

    /// Returns `true` when `uuid` satisfies an explicit UUID/prefix selector (`Uuid` or `UuidPrefix`).
    pub fn matches_uuid(&self, uuid: &[u8; 16]) -> bool {
        match self {
            Self::Uuid(target) => uuid == target,
            Self::UuidPrefix(pfx) => {
                let mut hex = String::with_capacity(32);
                for b in uuid {
                    use std::fmt::Write;
                    let _ = write!(hex, "{:02x}", b);
                }
                hex.starts_with(pfx.as_str())
            }
            Self::Auto | Self::Ordinal(_) => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ggml_type_from_u32() {
        assert_eq!(GgmlType::from_u32(0).unwrap(), GgmlType::F32);
        assert_eq!(GgmlType::from_u32(1).unwrap(), GgmlType::F16);
        assert_eq!(GgmlType::from_u32(2).unwrap(), GgmlType::Q4_0);
        assert_eq!(GgmlType::from_u32(3).unwrap(), GgmlType::Q4_1);
        assert_eq!(GgmlType::from_u32(8).unwrap(), GgmlType::Q8_0);
        assert_eq!(GgmlType::from_u32(12).unwrap(), GgmlType::Q4_K);
        assert_eq!(GgmlType::from_u32(14).unwrap(), GgmlType::Q6_K);
        assert_eq!(GgmlType::from_u32(24).unwrap(), GgmlType::I8);
        assert_eq!(GgmlType::from_u32(25).unwrap(), GgmlType::I16);
        assert_eq!(GgmlType::from_u32(26).unwrap(), GgmlType::I32);
        assert_eq!(GgmlType::from_u32(29).unwrap(), GgmlType::BF16);
        assert_eq!(GgmlType::from_u32(30).unwrap(), GgmlType::BF16);

        // Unknown type returns error
        assert!(GgmlType::from_u32(999).is_err());
    }

    #[test]
    fn test_block_sizing_exact() {
        // Unquantized types
        assert_eq!(GgmlType::F32.block_elements(), 1);
        assert_eq!(GgmlType::F32.block_bytes(), 4);
        assert_eq!(GgmlType::F32.byte_size_for_elements(100), 400);

        assert_eq!(GgmlType::F16.block_elements(), 1);
        assert_eq!(GgmlType::F16.block_bytes(), 2);
        assert_eq!(GgmlType::F16.byte_size_for_elements(100), 200);

        assert_eq!(GgmlType::BF16.block_elements(), 1);
        assert_eq!(GgmlType::BF16.block_bytes(), 2);
        assert_eq!(GgmlType::BF16.byte_size_for_elements(100), 200);

        // Q4_0: 32 elements per 18 bytes
        assert_eq!(GgmlType::Q4_0.block_elements(), 32);
        assert_eq!(GgmlType::Q4_0.block_bytes(), 18);
        assert_eq!(GgmlType::Q4_0.byte_size_for_elements(32), 18);
        assert_eq!(GgmlType::Q4_0.byte_size_for_elements(64), 36);
        // Partial block rounds up to 2 blocks (36 bytes)
        assert_eq!(GgmlType::Q4_0.byte_size_for_elements(33), 36);

        // Q4_1: 32 elements per 20 bytes
        assert_eq!(GgmlType::Q4_1.block_elements(), 32);
        assert_eq!(GgmlType::Q4_1.block_bytes(), 20);
        assert_eq!(GgmlType::Q4_1.byte_size_for_elements(32), 20);

        // Q8_0: 32 elements per 34 bytes
        assert_eq!(GgmlType::Q8_0.block_elements(), 32);
        assert_eq!(GgmlType::Q8_0.block_bytes(), 34);
        assert_eq!(GgmlType::Q8_0.byte_size_for_elements(32), 34);
        assert_eq!(GgmlType::Q8_0.byte_size_for_elements(2560), (2560 / 32) * 34);

        // Q4_K: 256 elements per 144 bytes
        assert_eq!(GgmlType::Q4_K.block_elements(), 256);
        assert_eq!(GgmlType::Q4_K.block_bytes(), 144);
        assert_eq!(GgmlType::Q4_K.byte_size_for_elements(256), 144);
        assert_eq!(GgmlType::Q4_K.byte_size_for_elements(512), 288);

        // Q6_K: 256 elements per 210 bytes
        assert_eq!(GgmlType::Q6_K.block_elements(), 256);
        assert_eq!(GgmlType::Q6_K.block_bytes(), 210);
        assert_eq!(GgmlType::Q6_K.byte_size_for_elements(256), 210);
        assert_eq!(GgmlType::Q6_K.byte_size_for_elements(512), 420);
    }

    #[test]
    fn test_tensor_desc_geometry() {
        // 2D Weight Matrix: [cols = 2560, rows = 9728] (e.g. ffn_gate)
        let desc_2d = TensorDesc {
            name: "blk.0.ffn_gate.weight".to_string(),
            dims: vec![2560, 9728],
            n_dims: 2,
            ggml_type: GgmlType::F16,
            rel_offset: 0,
            abs_file_offset: 1024,
            byte_len: 2560 * 9728 * 2,
        };

        assert_eq!(desc_2d.num_elements(), 2560 * 9728);
        assert_eq!(desc_2d.cols(), 2560);
        assert_eq!(desc_2d.rows(), 9728);
        assert_eq!(desc_2d.dim(0), 2560);
        assert_eq!(desc_2d.dim(1), 9728);
        assert_eq!(desc_2d.dim(2), 1);

        // 1D Vector: [cols = 2560] (e.g. attn_norm)
        let desc_1d = TensorDesc {
            name: "blk.0.attn_norm.weight".to_string(),
            dims: vec![2560],
            n_dims: 1,
            ggml_type: GgmlType::F32,
            rel_offset: 50000,
            abs_file_offset: 51024,
            byte_len: 2560 * 4,
        };

        assert_eq!(desc_1d.num_elements(), 2560);
        assert_eq!(desc_1d.cols(), 2560);
        assert_eq!(desc_1d.rows(), 1);
    }

    #[test]
    fn test_gpu_device_selector_parse_and_uuid_matching() {
        assert_eq!(GpuDeviceSelector::parse("auto").unwrap(), GpuDeviceSelector::Auto);
        assert_eq!(GpuDeviceSelector::parse("").unwrap(), GpuDeviceSelector::Auto);
        assert_eq!(GpuDeviceSelector::parse("0").unwrap(), GpuDeviceSelector::Ordinal(0));
        assert_eq!(GpuDeviceSelector::parse(" 2 ").unwrap(), GpuDeviceSelector::Ordinal(2));

        let expected: [u8; 16] = [
            0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef,
            0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10,
        ];
        assert_eq!(
            format_gpu_uuid(&expected),
            "GPU-01234567-89ab-cdef-fedc-ba9876543210"
        );
        assert_eq!(format_gpu_uuid_short(&expected), "GPU-01234567");
        for spec in [
            "GPU-01234567-89ab-cdef-fedc-ba9876543210",
            "gpu-01234567-89AB-CDEF-FEDC-BA9876543210",
            "01234567-89ab-cdef-fedc-ba9876543210",
            "0123456789abcdeffedcba9876543210",
            "{01234567-89ab-cdef-fedc-ba9876543210}",
        ] {
            let sel = GpuDeviceSelector::parse(spec).unwrap();
            assert_eq!(sel, GpuDeviceSelector::Uuid(expected));
            assert!(sel.matches_uuid(&expected));
        }

        let pfx = GpuDeviceSelector::parse("GPU-01234567").unwrap();
        assert_eq!(pfx, GpuDeviceSelector::UuidPrefix("01234567".to_string()));
        assert!(pfx.matches_uuid(&expected));
        let mut other = expected;
        other[0] = 0xff;
        assert!(!pfx.matches_uuid(&other));

        assert!(GpuDeviceSelector::parse("not_a_uuid_or_idx").is_err());
        assert!(GpuDeviceSelector::parse("GPU-zz").is_err());
    }
}
