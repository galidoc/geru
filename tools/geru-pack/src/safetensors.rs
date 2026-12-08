// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Strictly Validated HuggingFace `Safetensors` (`BF16`/`F16`/`F32`) Single-File & Sharded Reader.
//!
//! Security & Structural Invariants:
//! - Refuses symlinks/reparse points on the directory, config JSONs, index JSON, and shard files.
//! - Opens shards exclusively via `geru_rt::fs_util::exclusive_read_open` + read-only `Mmap`.
//! - Caps `header_len <= 64 MiB` and validates `8 + header_len <= file_len` with checked `u64` math.
//! - Validates `dtype` (`"BF16"`, `"F16"`, `"F32"`), overflow-checked `prod(shape) * dtype_bytes`,
//!   exact match against `data_offsets[1] - data_offsets[0]`, and `8 + header_len + off1 <= file_len`.
//! - Enforces `O(N log N)` sorted pairwise disjointness of `[data_offsets[0], data_offsets[1])` per shard.
//! - Computes deterministic domain-separated `source_manifest_sha256` binding configs, index, and shards.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Path, PathBuf};

use geru_format::{reject_if_symlink, sanitize_for_terminal, sha256, Sha256Hasher};
use serde::Deserialize;

/// Parses JSON while strictly rejecting any duplicate object keys at any nesting depth.
pub fn parse_json_no_dup_keys(bytes: &[u8], context: &str) -> Result<serde_json::Value, String> {
    struct NoDupJson(serde_json::Value);
    impl<'de> serde::Deserialize<'de> for NoDupJson {
        fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            struct V;
            impl<'de> serde::de::Visitor<'de> for V {
                type Value = NoDupJson;
                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                    f.write_str("valid JSON value without duplicate object keys")
                }
                fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<Self::Value, E> {
                    Ok(NoDupJson(serde_json::Value::Bool(v)))
                }
                fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
                    Ok(NoDupJson(serde_json::Value::from(v)))
                }
                fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                    Ok(NoDupJson(serde_json::Value::from(v)))
                }
                fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
                    serde_json::Number::from_f64(v)
                        .map(|n| NoDupJson(serde_json::Value::Number(n)))
                        .ok_or_else(|| E::custom("non-finite JSON number"))
                }
                fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                    Ok(NoDupJson(serde_json::Value::String(v.to_owned())))
                }
                fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
                    Ok(NoDupJson(serde_json::Value::String(v)))
                }
                fn visit_none<E: serde::de::Error>(self) -> Result<Self::Value, E> {
                    Ok(NoDupJson(serde_json::Value::Null))
                }
                fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
                    Ok(NoDupJson(serde_json::Value::Null))
                }
                fn visit_some<D2: serde::Deserializer<'de>>(
                    self,
                    d: D2,
                ) -> Result<Self::Value, D2::Error> {
                    NoDupJson::deserialize(d)
                }
                fn visit_seq<A: serde::de::SeqAccess<'de>>(
                    self,
                    mut seq: A,
                ) -> Result<Self::Value, A::Error> {
                    let mut vec = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(4096));
                    while let Some(elem) = seq.next_element::<NoDupJson>()? {
                        vec.push(elem.0);
                    }
                    Ok(NoDupJson(serde_json::Value::Array(vec)))
                }
                fn visit_map<A: serde::de::MapAccess<'de>>(
                    self,
                    mut map: A,
                ) -> Result<Self::Value, A::Error> {
                    let mut obj = serde_json::Map::new();
                    while let Some((k, v)) = map.next_entry::<String, NoDupJson>()? {
                        if obj.insert(k.clone(), v.0).is_some() {
                            return Err(serde::de::Error::custom(format!(
                                "duplicate JSON key '{}'",
                                sanitize_for_terminal(&k)
                            )));
                        }
                    }
                    Ok(NoDupJson(serde_json::Value::Object(obj)))
                }
            }
            deserializer.deserialize_any(V)
        }
    }

    let mut de = serde_json::Deserializer::from_slice(bytes);
    let parsed = NoDupJson::deserialize(&mut de)
        .map_err(|e| format!("[GERU-SECURITY] invalid JSON in {}: {}", sanitize_for_terminal(context), e))?;
    de.end()
        .map_err(|e| format!("[GERU-SECURITY] trailing JSON data in {}: {}", sanitize_for_terminal(context), e))?;
    Ok(parsed.0)
}

/// Maximum permitted `Safetensors` JSON header length (`64 MiB`).
pub const MAX_SAFETENSORS_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum permitted config/tokenizer JSON file byte size (`128 MiB`).
pub const MAX_JSON_CONFIG_BYTES: u64 = 128 * 1024 * 1024;

/// Supported source `Safetensors` tensor element types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafetensorsDtype {
    BF16,
    F16,
    F32,
}

impl SafetensorsDtype {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "BF16" => Ok(Self::BF16),
            "F16" => Ok(Self::F16),
            "F32" => Ok(Self::F32),
            other => Err(format!(
                "[GERU-SECURITY] unsupported Safetensors dtype '{}' (expected BF16, F16, or F32)",
                sanitize_for_terminal(other)
            )),
        }
    }

    #[inline]
    pub const fn bytes_per_elem(self) -> u64 {
        match self {
            Self::BF16 | Self::F16 => 2,
            Self::F32 => 4,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BF16 => "BF16",
            Self::F16 => "F16",
            Self::F32 => "F32",
        }
    }
}

/// Validated zero-copy tensor descriptor pointing into one mapped `Safetensors` shard.
#[derive(Debug, Clone)]
pub struct SafetensorsEntry {
    pub name: String,
    pub shard_idx: usize,
    pub dtype: SafetensorsDtype,
    /// PyTorch row-major shape (e.g., `[rows, cols]` for 2D linear weights, `[dim]` for 1D norms).
    pub shape: Vec<u64>,
    pub abs_start: usize,
    pub byte_len: usize,
}

#[derive(Debug, Deserialize)]
struct RawTensorHeader {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndexJson {
    weight_map: BTreeMap<String, String>,
}

/// Strictly validated read-only mapped HuggingFace `Safetensors` checkpoint directory.
pub struct SafetensorsBundle {
    pub root_dir: PathBuf,
    pub shards: Vec<(String, memmap2::Mmap)>,
    pub tensors: BTreeMap<String, SafetensorsEntry>,
    pub source_manifest_sha256: [u8; 32],
    /// Guarded, manifest-bound configuration & tokenizer JSON bytes retained in memory
    /// so downstream parsers never re-read from disk (closing post-manifest TOCTOU).
    pub config_bytes: BTreeMap<String, Vec<u8>>,
}

impl SafetensorsBundle {
    /// Opens and validates a HuggingFace checkpoint directory (either single `model.safetensors`
    /// or sharded `model.safetensors.index.json`), or a direct path to `model.safetensors`.
    pub fn open(path: &Path) -> Result<Self, String> {
        reject_if_symlink(path).map_err(|e| format!("[GERU-SECURITY] {}", e))?;

        let (root_dir, explicit_single_shard) = if path.is_file() {
            let parent = path.parent().ok_or_else(|| {
                format!(
                    "cannot determine parent directory for Safetensors file '{}'",
                    sanitize_for_terminal(&path.to_string_lossy())
                )
            })?;
            reject_if_symlink(parent).map_err(|e| format!("[GERU-SECURITY] {}", e))?;
            let fname = path
                .file_name()
                .and_then(|s| s.to_str())
                .ok_or_else(|| "invalid UTF-8 Safetensors filename".to_string())?
                .to_owned();
            (parent.to_path_buf(), Some(fname))
        } else if path.is_dir() {
            (path.to_path_buf(), None)
        } else {
            return Err(format!(
                "HuggingFace source path '{}' does not exist",
                sanitize_for_terminal(&path.to_string_lossy())
            ));
        };

        let index_path = root_dir.join("model.safetensors.index.json");
        let single_path = root_dir.join("model.safetensors");

        let mut cached_index_bytes: Option<Vec<u8>> = None;
        let (shard_filenames, expected_weight_map): (Vec<String>, Option<BTreeMap<String, String>>) =
            if let Some(fname) = explicit_single_shard {
                validate_safe_rel_filename(&fname)?;
                (vec![fname], None)
            } else if index_path.exists() {
                let raw_idx = read_guarded_file_bytes(&index_path, MAX_JSON_CONFIG_BYTES)?;
                let idx_val = parse_json_no_dup_keys(&raw_idx, "model.safetensors.index.json")?;
                let parsed: SafetensorsIndexJson = serde_json::from_value(idx_val)
                    .map_err(|e| format!("invalid model.safetensors.index.json: {}", e))?;
                if parsed.weight_map.is_empty() {
                    return Err("model.safetensors.index.json weight_map is empty".into());
                }
                let mut unique_shards = BTreeSet::new();
                for shard_name in parsed.weight_map.values() {
                    validate_safe_rel_filename(shard_name)?;
                    unique_shards.insert(shard_name.clone());
                }
                cached_index_bytes = Some(raw_idx);
                (unique_shards.into_iter().collect(), Some(parsed.weight_map))
            } else if single_path.exists() {
                (vec!["model.safetensors".to_owned()], None)
            } else {
                return Err(format!(
                    "neither model.safetensors nor model.safetensors.index.json found in '{}'",
                    sanitize_for_terminal(&root_dir.to_string_lossy())
                ));
            };

        let mut shards: Vec<(String, memmap2::Mmap)> = Vec::with_capacity(shard_filenames.len());
        let mut shard_header_digests: Vec<(String, u64, u64, [u8; 32])> =
            Vec::with_capacity(shard_filenames.len());
        let mut tensors: BTreeMap<String, SafetensorsEntry> = BTreeMap::new();

        for (shard_idx, shard_name) in shard_filenames.iter().enumerate() {
            let shard_path = root_dir.join(shard_name);
            let sname_safe = sanitize_for_terminal(shard_name);
            let file = geru_rt::fs_util::exclusive_read_open(&shard_path)
                .map_err(|e| format!("[GERU-SECURITY] failed opening '{}': {}", sname_safe, e))?;
            let file_len = file
                .metadata()
                .map_err(|e| format!("stat failed on '{}': {}", sname_safe, e))?
                .len();
            if file_len < 8 {
                return Err(format!(
                    "[GERU-SECURITY] truncated Safetensors shard '{}' ({} B < 8 B)",
                    sname_safe, file_len
                ));
            }
            // SAFETY: read-only mapping over exclusively read-locked shard file handle.
            let mmap = unsafe {
                memmap2::MmapOptions::new()
                    .map(&file)
                    .map_err(|e| format!("mmap failed on '{}': {}", sname_safe, e))?
            };
            let (header_len, header_sha, shard_entries) =
                parse_and_validate_shard(&mmap[..], shard_idx, shard_name)?;
            shard_header_digests.push((shard_name.clone(), file_len, header_len, header_sha));

            for entry in shard_entries {
                if tensors.contains_key(&entry.name) {
                    return Err(format!(
                        "[GERU-SECURITY] duplicate tensor '{}' across Safetensors shards",
                        sanitize_for_terminal(&entry.name)
                    ));
                }
                tensors.insert(entry.name.clone(), entry);
            }
            shards.push((shard_name.clone(), mmap));
        }

        if let Some(ref wmap) = expected_weight_map {
            for (tname, expected_shard) in wmap {
                let Some(entry) = tensors.get(tname) else {
                    return Err(format!(
                        "[GERU-SECURITY] index weight_map tensor '{}' missing from shard '{}'",
                        sanitize_for_terminal(tname),
                        sanitize_for_terminal(expected_shard)
                    ));
                };
                let actual_shard = &shards[entry.shard_idx].0;
                if actual_shard != expected_shard {
                    return Err(format!(
                        "[GERU-SECURITY] tensor '{}' found in '{}' instead of index-declared '{}'",
                        sanitize_for_terminal(tname),
                        sanitize_for_terminal(actual_shard),
                        sanitize_for_terminal(expected_shard)
                    ));
                }
            }
        }

        let config_bytes = collect_guarded_hf_configs(&root_dir, cached_index_bytes)?;
        let source_manifest_sha256 =
            hash_hf_source_manifest(&config_bytes, &shard_header_digests);

        Ok(Self {
            root_dir,
            shards,
            tensors,
            source_manifest_sha256,
            config_bytes,
        })
    }

    /// Returns the zero-copy raw byte slice for `entry`.
    #[inline]
    pub fn tensor_bytes(&self, entry: &SafetensorsEntry) -> Result<&[u8], String> {
        let (_, mmap) = self
            .shards
            .get(entry.shard_idx)
            .ok_or_else(|| format!("invalid shard_idx {} for '{}'", entry.shard_idx, entry.name))?;
        let end = entry
            .abs_start
            .checked_add(entry.byte_len)
            .ok_or_else(|| format!("slice end overflow for '{}'", entry.name))?;
        mmap.get(entry.abs_start..end).ok_or_else(|| {
            format!(
                "[GERU-SECURITY] out-of-bounds slice [{}..{}] on shard '{}'",
                entry.abs_start, end, self.shards[entry.shard_idx].0
            )
        })
    }

    /// Total byte size across all mapped `Safetensors` shards.
    pub fn total_shards_bytes(&self) -> u64 {
        self.shards.iter().map(|(_, m)| m.len() as u64).sum()
    }
}

/// Validates a single `Safetensors` buffer (`header_len`, JSON schema, `shape * dtype_bytes`,
/// bounds within `[8 + header_len .. file_len]`, and `O(N log N)` pairwise disjoint intervals).
pub fn parse_and_validate_shard(
    bytes: &[u8],
    shard_idx: usize,
    shard_label: &str,
) -> Result<(u64, [u8; 32], Vec<SafetensorsEntry>), String> {
    let safe_shard = sanitize_for_terminal(shard_label);
    let file_len = bytes.len() as u64;
    if file_len < 8 {
        return Err(format!(
            "[GERU-SECURITY] Safetensors '{}' truncated ({} B < 8 B)",
            safe_shard, file_len
        ));
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
    if header_len == 0 {
        return Err(format!(
            "[GERU-SECURITY] Safetensors '{}' has zero header_len",
            safe_shard
        ));
    }
    if header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(format!(
            "[GERU-SECURITY] Safetensors '{}' header_len {} exceeds 64 MiB DoS cap ({})",
            safe_shard, header_len, MAX_SAFETENSORS_HEADER_BYTES
        ));
    }
    let data_base = 8u64.checked_add(header_len).ok_or_else(|| {
        format!(
            "[GERU-SECURITY] Safetensors '{}' 8 + header_len u64 overflow",
            safe_shard
        )
    })?;
    if data_base > file_len {
        return Err(format!(
            "[GERU-SECURITY] Safetensors '{}' truncated header: 8 + header_len ({}) > file_len ({})",
            safe_shard, data_base, file_len
        ));
    }
    let data_base_usize = usize::try_from(data_base)
        .map_err(|_| format!("[GERU-SECURITY] '{}' data_base overflows usize", safe_shard))?;
    let header_slice = &bytes[8..data_base_usize];
    let header_sha = sha256(header_slice);

    let root_val = parse_json_no_dup_keys(header_slice, shard_label)?;
    let root = root_val.as_object().cloned().ok_or_else(|| {
        format!(
            "[GERU-SECURITY] Safetensors '{}' header JSON must be an object",
            sanitize_for_terminal(shard_label)
        )
    })?;

    let mut entries = Vec::with_capacity(root.len());
    let mut intervals: Vec<(u64, u64, usize)> = Vec::with_capacity(root.len());

    for (name, val) in root {
        if name == "__metadata__" {
            continue;
        }
        if name.is_empty() || name.len() > 256 {
            return Err(format!(
                "[GERU-SECURITY] invalid Safetensors tensor name length ({}) in '{}'",
                name.len(),
                sanitize_for_terminal(shard_label)
            ));
        }
        let raw: RawTensorHeader = serde_json::from_value(val).map_err(|e| {
            format!(
                "[GERU-SECURITY] malformed tensor descriptor '{}' in '{}': {}",
                sanitize_for_terminal(&name),
                sanitize_for_terminal(shard_label),
                e
            )
        })?;
        let dtype = SafetensorsDtype::parse(&raw.dtype)?;
        if raw.shape.is_empty() || raw.shape.len() > 6 {
            return Err(format!(
                "[GERU-SECURITY] tensor '{}' in '{}' has unsupported rank {} (must be 1..=6)",
                sanitize_for_terminal(&name),
                sanitize_for_terminal(shard_label),
                raw.shape.len()
            ));
        }
        let mut elems = 1u64;
        for &d in &raw.shape {
            if d == 0 {
                return Err(format!(
                    "[GERU-SECURITY] tensor '{}' in '{}' has zero dimension in shape {:?}",
                    sanitize_for_terminal(&name),
                    sanitize_for_terminal(shard_label),
                    raw.shape
                ));
            }
            elems = elems.checked_mul(d).ok_or_else(|| {
                format!(
                    "[GERU-SECURITY] tensor '{}' in '{}' shape product overflow ({:?})",
                    sanitize_for_terminal(&name),
                    sanitize_for_terminal(shard_label),
                    raw.shape
                )
            })?;
        }
        let expected_bytes = elems.checked_mul(dtype.bytes_per_elem()).ok_or_else(|| {
            format!(
                "[GERU-SECURITY] tensor '{}' in '{}' byte size overflow",
                sanitize_for_terminal(&name),
                sanitize_for_terminal(shard_label)
            )
        })?;

        let [off0, off1] = raw.data_offsets;
        if off0 > off1 {
            return Err(format!(
                "[GERU-SECURITY] tensor '{}' in '{}' inverted data_offsets [{}, {}]",
                sanitize_for_terminal(&name),
                sanitize_for_terminal(shard_label),
                off0,
                off1
            ));
        }
        let declared_bytes = off1 - off0;
        if declared_bytes != expected_bytes {
            return Err(format!(
                "[GERU-SECURITY] tensor '{}' in '{}' data_offsets span {} B != shape {:?} * {} ({} B)",
                sanitize_for_terminal(&name),
                sanitize_for_terminal(shard_label),
                declared_bytes,
                raw.shape,
                dtype.as_str(),
                expected_bytes
            ));
        }

        let abs_start_u64 = data_base.checked_add(off0).ok_or_else(|| {
            format!(
                "[GERU-SECURITY] tensor '{}' in '{}' abs_start overflow",
                sanitize_for_terminal(&name),
                sanitize_for_terminal(shard_label)
            )
        })?;
        let abs_end_u64 = data_base.checked_add(off1).ok_or_else(|| {
            format!(
                "[GERU-SECURITY] tensor '{}' in '{}' abs_end overflow",
                sanitize_for_terminal(&name),
                sanitize_for_terminal(shard_label)
            )
        })?;
        if abs_end_u64 > file_len {
            return Err(format!(
                "[GERU-SECURITY] tensor '{}' in '{}' truncated payload: end {} > shard file_len {}",
                sanitize_for_terminal(&name),
                sanitize_for_terminal(shard_label),
                abs_end_u64,
                file_len
            ));
        }
        let abs_start = usize::try_from(abs_start_u64).map_err(|_| {
            format!(
                "[GERU-SECURITY] tensor '{}' abs_start exceeds usize",
                sanitize_for_terminal(&name)
            )
        })?;
        let byte_len = usize::try_from(declared_bytes).map_err(|_| {
            format!(
                "[GERU-SECURITY] tensor '{}' byte_len exceeds usize",
                sanitize_for_terminal(&name)
            )
        })?;

        let idx = entries.len();
        intervals.push((off0, off1, idx));
        entries.push(SafetensorsEntry {
            name,
            shard_idx,
            dtype,
            shape: raw.shape,
            abs_start,
            byte_len,
        });
    }

    // O(N log N) pairwise disjointness enforcement on `[off0, off1)`
    intervals.sort_unstable_by_key(|&(s, e, _)| (s, e));
    for w in intervals.windows(2) {
        let (s0, e0, i0) = w[0];
        let (s1, e1, i1) = w[1];
        if e0 > s1 {
            return Err(format!(
                "[GERU-SECURITY] overlapping Safetensors data_offsets in '{}': '{}' [{}, {}) overlaps '{}' [{}, {})",
                sanitize_for_terminal(shard_label),
                sanitize_for_terminal(&entries[i0].name),
                s0,
                e0,
                sanitize_for_terminal(&entries[i1].name),
                s1,
                e1
            ));
        }
    }

    Ok((header_len, header_sha, entries))
}

/// Validates that a shard name from `model.safetensors.index.json` cannot escape `root_dir`
/// or resolve to Windows DOS device names, control characters, or trailing dots/spaces.
pub fn validate_safe_rel_filename(name: &str) -> Result<(), String> {
    let stem = name.split('.').next().unwrap_or(name).trim_end_matches([' ', '.']);
    let is_win_reserved = matches!(
        stem.to_ascii_uppercase().as_str(),
        "CON"
            | "CONIN$"
            | "CONOUT$"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM0"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT0"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    );
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains("..")
        || name.contains('/')
        || name.contains('\\')
        || name.contains(':')
        || name.bytes().any(|b| b == 0 || b.is_ascii_control())
        || name.ends_with('.')
        || name.ends_with(' ')
        || is_win_reserved
    {
        return Err(format!(
            "[GERU-SECURITY] unsafe shard filename '{}' in index",
            sanitize_for_terminal(name)
        ));
    }
    Ok(())
}

/// Reads a guarded non-symlink file (`<= max_bytes`) via `exclusive_read_open`.
pub fn read_guarded_file_bytes(path: &Path, max_bytes: u64) -> Result<Vec<u8>, String> {
    let safe_path = sanitize_for_terminal(&path.to_string_lossy());
    let file = geru_rt::fs_util::exclusive_read_open(path)
        .map_err(|e| format!("[GERU-SECURITY] failed opening '{}': {}", safe_path, e))?;
    let len = file
        .metadata()
        .map_err(|e| format!("metadata failed on '{}': {}", safe_path, e))?
        .len();
    if len > max_bytes {
        return Err(format!(
            "[GERU-SECURITY] file '{}' length {} exceeds cap {}",
            safe_path,
            len,
            max_bytes
        ));
    }
    let len_usize = usize::try_from(len)
        .map_err(|_| format!("[GERU-SECURITY] file '{}' length {} overflows usize", safe_path, len))?;
    let mut buf = Vec::with_capacity(len_usize);
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| format!("read failed on '{}': {}", safe_path, e))?;
    if (buf.len() as u64) != len {
        return Err(format!(
            "[GERU-SECURITY] concurrent size change while reading '{}'",
            safe_path
        ));
    }
    Ok(buf)
}

const MANIFEST_CONFIG_FILES: &[&str] = &[
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "added_tokens.json",
    "special_tokens_map.json",
    "1_Pooling/config.json",
    "model.safetensors.index.json",
];

fn collect_guarded_hf_configs(
    root_dir: &Path,
    mut pre_read_index: Option<Vec<u8>>,
) -> Result<BTreeMap<String, Vec<u8>>, String> {
    let mut out = BTreeMap::new();
    for &rel in MANIFEST_CONFIG_FILES {
        if rel == "model.safetensors.index.json" {
            if let Some(raw) = pre_read_index.take() {
                out.insert(rel.to_owned(), raw);
                continue;
            }
        }
        let p = root_dir.join(rel);
        if rel == "1_Pooling/config.json" {
            let pool_dir = root_dir.join("1_Pooling");
            if pool_dir.exists() {
                reject_if_symlink(&pool_dir).map_err(|e| format!("[GERU-SECURITY] {}", e))?;
            }
        }
        if p.exists() {
            let raw = read_guarded_file_bytes(&p, MAX_JSON_CONFIG_BYTES)?;
            out.insert(rel.to_owned(), raw);
        }
    }
    Ok(out)
}

fn hash_hf_source_manifest(
    config_bytes: &BTreeMap<String, Vec<u8>>,
    shard_header_digests: &[(String, u64, u64, [u8; 32])],
) -> [u8; 32] {
    let mut hasher = Sha256Hasher::new();
    hasher.update(b"GERU_HF_MANIFEST_V1\0");

    for &rel in MANIFEST_CONFIG_FILES {
        if let Some(raw) = config_bytes.get(rel) {
            let digest = sha256(raw);
            hasher.update(b"CFG\0");
            hasher.update(&(rel.len() as u32).to_le_bytes());
            hasher.update(rel.as_bytes());
            hasher.update(&(raw.len() as u64).to_le_bytes());
            hasher.update(&digest);
        }
    }

    let mut sorted_shards = shard_header_digests.to_vec();
    sorted_shards.sort_by(|a, b| a.0.cmp(&b.0));
    for (fname, flen, hlen, hsha) in &sorted_shards {
        hasher.update(b"SHD\0");
        hasher.update(&(fname.len() as u32).to_le_bytes());
        hasher.update(fname.as_bytes());
        hasher.update(&flen.to_le_bytes());
        hasher.update(&hlen.to_le_bytes());
        hasher.update(hsha);
    }

    hasher.finalize()
}

/// Computes deterministic `source_manifest_sha256` over canonical HF config files and shard headers.
pub fn compute_hf_source_manifest(
    root_dir: &Path,
    shard_header_digests: &[(String, u64, u64, [u8; 32])],
) -> Result<[u8; 32], String> {
    let config_bytes = collect_guarded_hf_configs(root_dir, None)?;
    Ok(hash_hf_source_manifest(&config_bytes, shard_header_digests))
}
