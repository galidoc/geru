//! F16 / BF16 GGUF in-RAM requant auto-dispatch + zero-copy `.geru` container loader.
//!
//! Quant-class detection is byte-verified at engine open: every 2-D GEMM
//! weight tensor stored as GGML F16 or BF16 is requantized in RAM ONCE at open
//! into the engine-native Q8_0 / Rowq8 / Blockq8 tetrad panel format and its
//! `TensorDesc` is presented to the pipeline as a Q8_0 tensor backed by the
//! requant cache. This routes execution into the tuned Q8_0 x Q8_1 AVX-512
//! VNNI family (pair ukernel, zero-padded dispatch, fused SwiGLU, fused QKV,
//! in-place residual) instead of the convert-based F16 GEMM -- halving
//! per-pass weight bytes while keeping full numerical parity.
//!
//! Pre-packed `.geru` containers (`geru-pack`) persist Rowq8/Blockq8 panels and
//! canonical metadata directly in a single zero-copy mmap'd file (`0` runtime
//! requantization, `0` companion sidecar files). `Q8_0.gguf` files run natively
//! zero-copy without touching this cache unless Rowq8/Blockq8 packing is used.
//!
//! BF16 decodes EXACTLY into f32 (pure exponent-range truncation of f32, no
//! f16-style exponent-rerange), so canonical `amax/127` + `roundf` + clamp
//! runs on exact data without bf16->f16 pre-conversion.
//!
//! Env summary:
//! * `GERU_F16_REQUANT=0` / `EngineConfig::f16_requant = Some(false)`: keep
//!   the native convert-based 16-bit path (per-engine override available).
//! * `GERU_F16_REQUANT_FIELDS`: tensor-family scope selector (`attn`, `ffn`, etc.).
//!
//! Decode contract (max-scaled symmetric i8): element value == (qs as i8) * d
//! with `d = block_amax / 127` stored as f16; encode clamps to [-127, 127]
//! so no wrap-around ambiguity exists at any magnitude.

use crate::gguf::GgufModel;
use crate::quant::{f16_to_f32, f32_to_f16};
use crate::types::{GgmlType, TensorDesc};
use std::collections::HashMap;
use std::sync::Arc;

/// Design note on the i8 magnitude budget.
///
/// The engine's Q8_0 decode is `value = (qs as i8) * d`, so an encode that
/// saturates at 127 guarantees representability for both signs and removes
/// any dependence on implementation-defined i8 cast overflow (a llama.cpp-
/// style `amax / -128` scale can ask for q = +128 on blocks whose extreme
/// element is negative, which wraps and decodes sign-flipped).
const Q8_MAX: f32 = 127.0;

/// Prefix length (64 KiB) hashed into deterministic source-manifest fingerprints.
pub const SOURCE_DIGEST_PREFIX_BYTES: usize = 65_536;

/// `1.0 / sqrt(128.0)` scaling factor for orthogonal `H_128 / sqrt(128)` Walsh-Hadamard blocks.
const INV_SQRT_128_F64: f64 = 0.08838834764831844;

/// Optional offline linear-input equivalence transform applied in `f64` before `i8` packing.
#[derive(Debug, Clone, Copy, Default)]
pub struct GpuWeightTransform<'a> {
    pub gamma: Option<&'a [f32]>,
    pub hadamard_128: bool,
    pub hadamard_2pass: bool,
}

/// Applies in-place 128-point orthogonal Sylvester Walsh-Hadamard transform in `f64`
/// (`x <- H_128 x / sqrt(128)`). Symmetric orthogonal (`Q^T = Q`, `Q^2 = I`).
#[inline]
pub fn fwht_128_f64_in_place(buf: &mut [f64; 128]) {
    let mut h = 1usize;
    while h < 128 {
        for start in (0..128).step_by(h * 2) {
            for i in start..start + h {
                let a = buf[i];
                let b = buf[i + h];
                buf[i] = a + b;
                buf[i + h] = a - b;
            }
        }
        h *= 2;
    }
    for v in buf.iter_mut() {
        *v *= INV_SQRT_128_F64;
    }
}

/// Applies exact orthogonal 2-pass transposed `H_128` (`Q = (I_B kron H_128) * P_[B,128->128,B] * (I_B kron H_128)`)
/// in `f64` along a row vector (`row.len() >= 256 && row.len() % 128 == 0`).
#[inline]
pub fn fwht_128_2pass_f64_in_place(row: &mut [f64]) {
    debug_assert!(row.len() >= 256 && row.len().is_multiple_of(128));
    let n_blocks = row.len() / 128;
    for chunk in row.chunks_exact_mut(128) {
        let blk: &mut [f64; 128] = chunk.try_into().expect("128-element chunk");
        fwht_128_f64_in_place(blk);
    }
    let mut scratch = vec![0.0f64; row.len()];
    for b in 0..n_blocks {
        let src_base = b * 128;
        for j in 0..128 {
            scratch[j * n_blocks + b] = row[src_base + j];
        }
    }
    for (idx, chunk) in scratch.chunks_exact_mut(128).enumerate() {
        let blk: &mut [f64; 128] = chunk.try_into().expect("128-element chunk");
        fwht_128_f64_in_place(blk);
        row[idx * 128..(idx + 1) * 128].copy_from_slice(blk);
    }
}

/// Applies exact inverse of [`fwht_128_2pass_f64_in_place`] (`Q^T = H P^T H`) in `f64`.
#[inline]
pub fn inverse_fwht_128_2pass_f64_in_place(row: &mut [f64]) {
    debug_assert!(row.len() >= 256 && row.len().is_multiple_of(128));
    let n_blocks = row.len() / 128;
    let mut scratch = vec![0.0f64; row.len()];
    for (idx, chunk) in row.chunks_exact_mut(128).enumerate() {
        let blk: &mut [f64; 128] = chunk.try_into().expect("128-element chunk");
        fwht_128_f64_in_place(blk);
        scratch[idx * 128..(idx + 1) * 128].copy_from_slice(blk);
    }
    for b in 0..n_blocks {
        let dst_base = b * 128;
        for j in 0..128 {
            row[dst_base + j] = scratch[j * n_blocks + b];
        }
    }
    for chunk in row.chunks_exact_mut(128) {
        let blk: &mut [f64; 128] = chunk.try_into().expect("128-element chunk");
        fwht_128_f64_in_place(blk);
    }
}

/// Applies optional elementwise `gamma` folding then either single-pass `H_128`
/// (`hadamard_128 && !hadamard_2pass`) or 2-pass transposed `H_128` (`hadamard_2pass`)
/// in `f64` along a full row vector.
#[inline]
pub fn transform_row_gamma_hadamard_ex_f64(
    row: &mut [f64],
    gamma: Option<&[f32]>,
    hadamard_128: bool,
    hadamard_2pass: bool,
) {
    if let Some(g) = gamma {
        debug_assert_eq!(g.len(), row.len());
        for (v, &gk) in row.iter_mut().zip(g.iter()) {
            *v *= gk as f64;
        }
    }
    if hadamard_2pass {
        fwht_128_2pass_f64_in_place(row);
    } else if hadamard_128 {
        debug_assert_eq!(row.len() % 128, 0);
        for chunk in row.chunks_exact_mut(128) {
            let blk: &mut [f64; 128] = chunk.try_into().expect("128-element chunk");
            fwht_128_f64_in_place(blk);
        }
    }
}

/// Applies optional elementwise `gamma` folding then block-diagonal `H_128 / sqrt(128)`
/// rotation in `f64` along a full row vector (`row.len() % 128 == 0` when `hadamard_128`).
#[inline]
pub fn transform_row_gamma_hadamard_f64(
    row: &mut [f64],
    gamma: Option<&[f32]>,
    hadamard_128: bool,
) {
    transform_row_gamma_hadamard_ex_f64(row, gamma, hadamard_128, false);
}

/// Names of the per-layer GEMM weight tensors eligible for requantization.
const GEMM_TENSOR_FIELDS: [&str; 7] = [
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
];

/// Experimental field-scope selector for the exec-gap localization probes:
/// `GERU_F16_REQUANT_FIELDS=attn|ffn` restricts the candidate set by family,
/// `=attn_q,ffn_down` by exact field names (comma-separated; "attn"/"ffn"
/// expand to their five/three members), default (unset) = ALL seven GEMM
/// tensor fields. Unrecognized tokens are ignored unless the whole value is
/// unrecognized, in which case the full scope applies.
fn field_scope_enabled(field: &str) -> bool {
    match crate::geru_env::var_guess("GERU_F16_REQUANT_FIELDS").as_deref() {
        Some("attn") => field.starts_with("attn"),
        Some("ffn") => field.starts_with("ffn"),
        Some("all") | None => true,
        Some(list) => {
            // Positive list ("attn_q,ffn") = requantize only the listed fields;
            // negation list ("-attn_q") = full scope minus the listed fields.
            let negation_mode = list.split(',').any(|t| t.trim_start().starts_with('-'));
            let mut matched = negation_mode;
            for tok in list.split(',') {
                let stripped = tok.trim().strip_prefix('-').unwrap_or(tok.trim());
                let excluded = tok.trim().starts_with('-');
                if stripped == field {
                    matched = !excluded;
                } else if !negation_mode {
                    matched = matched
                        || (stripped == "attn" && field.starts_with("attn"))
                        || (stripped == "ffn" && field.starts_with("ffn"));
                }
            }
            matched
        }
    }
}

/// Backing store of the requant cache: one contiguous immutable payload.
enum RequantBacking {
    /// Built this open in RAM (for uncompressed F16/BF16 GGUF inputs).
    Ram(Arc<Vec<u8>>),
    /// Read-only mmap of a `.geru` container file.
    File(Arc<memmap2::Mmap>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RequantScaleKind {
    Rowq8F32,
    Blockq8F16,
    Q8_0Blocks,
    GpuTcI8RowInline { in_dim: usize, out_dim: usize },
    GpuTcI8Group128Inline { in_dim: usize, out_dim: usize },
    UnifiedI8RowInline {
        in_dim: usize,
        out_dim: usize,
        panel_len: usize,
        g128_aux: bool,
    },
}

#[derive(Clone, Debug)]
struct RequantScaleSpan {
    name: String,
    start: usize,
    len: usize,
    kind: RequantScaleKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GpuTcCpuKind {
    Row,
    Group128,
    Group128TwinGate,
    Group128TwinUp,
}

#[derive(Debug, Clone, Copy)]
struct GpuTcI8CpuSpec {
    pstart: usize,
    plen: usize,
    in_dim: usize,
    out_dim: usize,
    kind: GpuTcCpuKind,
    twin_base_offset: u64,
}

/// Immutable requantized weight cache keyed by (absolute) tensor file offset.
///
/// Ownership: the cache bytes outlive every layer guard (engine-owned), and
/// entries are immutable once built, so guard borrow lifetimes stay safe.
pub struct RequantCache {
    backing: RequantBacking,
    /// `abs_file_offset -> (payload_start, payload_len)` in `backing`.
    entries: HashMap<u64, (usize, usize)>,
    /// Zero-copy `Rowq8PairWeights` views backed directly by `backing`, keyed by `abs_file_offset`.
    rowq8_views: HashMap<u64, Arc<crate::kernels::Rowq8PairWeights>>,
    /// Zero-copy `Blockq8PanelWeights` views (`ffn_gate` / `ffn_up`) backed directly by `backing`.
    blockq8_views: HashMap<u64, Arc<crate::kernels::Blockq8PanelWeights>>,
    /// Zero-copy `UnifiedI8RowWeights` views (`UnifiedI8Row` / `UnifiedI8RowG128Aux`) backed directly by `backing`.
    unified_views: HashMap<u64, Arc<crate::kernels::UnifiedI8RowWeights>>,
    /// Deferred per-tensor metadata for lazy layer-bounded CPU repacking of `GpuTcI8*` GPU containers
    /// (`--max-ram-mb`), keyed by `abs_file_offset`.
    gpu_tc_cpu_specs: HashMap<u64, GpuTcI8CpuSpec>,
    /// Per-tensor scale sanitization metadata keyed by `abs_file_offset`.
    scale_spans: HashMap<u64, RequantScaleSpan>,
    /// Fast global flag set once 100% of scales in `backing` have been verified finite (`W == 0` or RAM build).
    all_scales_validated: std::sync::atomic::AtomicBool,
    /// Lock-free per-layer validation bitset (`1024` layers inline, `0` heap allocs) for `W > 0` streaming.
    layer_validated_bits: [std::sync::atomic::AtomicU64; 16],
    /// Optional sub-span `(offset, len)` inside `backing` to lock when `W == 0`
    /// (in standalone `.geru`, locks ONLY `layers_region`, never `token_embd.weight`).
    lock_span: Option<(usize, usize)>,
    /// True when backed directly by a standalone `.geru` container.
    standalone_mode: bool,
    /// Measured wall time of build or load, milliseconds (telemetry/log).
    build_ms: u128,
    /// Payload provenance string for the open log line.
    pub provenance: String,
}

impl RequantCache {
    /// Cached requantized bytes for the tensor at `abs_file_offset`.
    #[inline]
    pub fn lookup(&self, abs_file_offset: u64) -> Option<&[u8]> {
        let &(start, len) = self.entries.get(&abs_file_offset)?;
        let end = start.checked_add(len)?;
        match &self.backing {
            RequantBacking::Ram(v) => v.get(start..end),
            RequantBacking::File(m) => m.get(start..end),
        }
    }

    #[inline]
    fn backing_slice(&self) -> &[u8] {
        match &self.backing {
            RequantBacking::Ram(v) => v.as_slice(),
            RequantBacking::File(m) => &m[..],
        }
    }

    /// Fast lock-free check whether all scales across the entire `.geru` backing are already validated.
    #[inline]
    pub fn are_all_scales_validated(&self) -> bool {
        self.all_scales_validated
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Validates finite scales (`NaN`/`±Inf` poisoning defense) across 100% of tensors in `backing`
    /// (`W == 0` resident open, RAM build, or offline verification).
    pub fn validate_all_scales(&self) -> Result<(), crate::error::GeruError> {
        if self.are_all_scales_validated() {
            return Ok(());
        }
        let slice = self.backing_slice();
        let mut specs: Vec<&RequantScaleSpan> = self.scale_spans.values().collect();
        specs.sort_unstable_by_key(|s| s.start);
        let pool = crate::kernels::global_thread_pool();
        let n_threads = pool.size().min(specs.len());
        if n_threads > 1 && specs.len() >= 16 {
            let first_err: std::sync::Mutex<Option<crate::error::GeruError>> =
                std::sync::Mutex::new(None);
            let aborted = std::sync::atomic::AtomicBool::new(false);
            let chunk = specs.len().div_ceil(n_threads);
            let mut tasks = Vec::with_capacity(n_threads);
            for part in specs.chunks(chunk) {
                let first_err_ref = &first_err;
                let aborted_ref = &aborted;
                tasks.push(move || {
                    for &spec in part {
                        if aborted_ref.load(std::sync::atomic::Ordering::Relaxed) {
                            break;
                        }
                        if let Err(e) = validate_requant_scale_span(slice, spec) {
                            aborted_ref.store(true, std::sync::atomic::Ordering::Release);
                            let mut g = first_err_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                            break;
                        }
                    }
                });
            }
            pool.execute_batch_scoped(tasks)?;
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(e);
            }
        } else {
            for &spec in &specs {
                validate_requant_scale_span(slice, spec)?;
            }
        }
        self.all_scales_validated
            .store(true, std::sync::atomic::Ordering::Release);
        Ok(())
    }

    /// Marks all scale spans as validated once every layer's scales have been verified individually
    /// (for instance during chunked resident GPU upload).
    #[inline]
    pub fn mark_all_scales_validated(&self) {
        self.all_scales_validated
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// Validates finite scales for `layer`'s requantized GEMM tensors **once** on first streaming
    /// slot bring-in (`W > 0`), after `WindowStreamingEngine` has faulted `layer`'s pages into L3/DRAM.
    /// Subsequent passes take `0 ns` (single atomic bit test) and `0` extra Peak RAM!
    #[inline]
    pub fn validate_layer_scales_once(
        &self,
        layer: &crate::gguf::LayerBlock,
    ) -> Result<(), crate::error::GeruError> {
        use std::sync::atomic::Ordering;
        if self.all_scales_validated.load(Ordering::Relaxed) {
            return Ok(());
        }
        let word_idx = layer.layer_idx / 64;
        let bit_mask = 1u64 << (layer.layer_idx % 64);
        if word_idx < self.layer_validated_bits.len()
            && (self.layer_validated_bits[word_idx].load(Ordering::Acquire) & bit_mask) != 0
        {
            return Ok(());
        }
        self.validate_layer_scales_cold(layer, word_idx, bit_mask)
    }

    #[cold]
    fn validate_layer_scales_cold(
        &self,
        layer: &crate::gguf::LayerBlock,
        word_idx: usize,
        bit_mask: u64,
    ) -> Result<(), crate::error::GeruError> {
        let slice = self.backing_slice();
        let slots = [
            layer.attn_q.as_ref(),
            layer.attn_k.as_ref(),
            layer.attn_v.as_ref(),
            layer.attn_output.as_ref(),
            layer.ffn_gate.as_ref(),
            layer.ffn_up.as_ref(),
            layer.ffn_down.as_ref(),
        ];
        for desc in slots.into_iter().flatten().chain(layer.other_tensors.values()) {
            if let Some(spec) = self.scale_spans.get(&desc.abs_file_offset) {
                validate_requant_scale_span(slice, spec)?;
            }
        }
        if word_idx < self.layer_validated_bits.len() {
            self.layer_validated_bits[word_idx]
                .fetch_or(bit_mask, std::sync::atomic::Ordering::Release);
        }
        Ok(())
    }

    /// Zero-copy `Rowq8PairWeights` view for the tensor at `abs_file_offset` (if stored in Rowq8 panel format).
    #[inline]
    pub fn lookup_rowq8(&self, abs_file_offset: u64) -> Option<&Arc<crate::kernels::Rowq8PairWeights>> {
        self.rowq8_views.get(&abs_file_offset)
    }

    /// Zero-copy `Blockq8PanelWeights` view for the tensor at `abs_file_offset` (if stored in Blockq8 panel format).
    #[inline]
    pub fn lookup_blockq8(&self, abs_file_offset: u64) -> Option<&Arc<crate::kernels::Blockq8PanelWeights>> {
        self.blockq8_views.get(&abs_file_offset)
    }

    /// Zero-copy `UnifiedI8RowWeights` view for the tensor at `abs_file_offset` (`UnifiedI8Row` / `UnifiedI8RowG128Aux`).
    #[inline]
    pub fn lookup_unified(&self, abs_file_offset: u64) -> Option<&Arc<crate::kernels::UnifiedI8RowWeights>> {
        self.unified_views.get(&abs_file_offset)
    }

    /// Count of zero-copy `UnifiedI8RowWeights` views mapped in this cache.
    #[inline]
    pub fn unified_view_count(&self) -> usize {
        self.unified_views.len()
    }

    /// Returns `(rowq8_views, blockq8_views, gpu_tc_cpu_specs)` counts (for testing zero-heap-repack).
    #[inline]
    pub fn view_and_spec_counts(&self) -> (usize, usize, usize) {
        (
            self.rowq8_views.len(),
            self.blockq8_views.len(),
            self.gpu_tc_cpu_specs.len(),
        )
    }

    /// Returns whether `abs_file_offset` points to a lazily repackable `GpuTcI8Row` CPU tensor.
    #[inline]
    pub fn has_gpu_tc_rowq8_spec(&self, abs_file_offset: u64) -> bool {
        self.gpu_tc_cpu_specs
            .get(&abs_file_offset)
            .is_some_and(|s| s.kind == GpuTcCpuKind::Row)
    }

    /// Returns whether `abs_file_offset` points to a lazily repackable `GpuTcI8Group128` CPU tensor.
    #[inline]
    pub fn has_gpu_tc_blockq8_spec(&self, abs_file_offset: u64) -> bool {
        self.gpu_tc_cpu_specs.get(&abs_file_offset).is_some_and(|s| {
            matches!(
                s.kind,
                GpuTcCpuKind::Group128
                    | GpuTcCpuKind::Group128TwinGate
                    | GpuTcCpuKind::Group128TwinUp
            )
        })
    }

    /// Lazily repacks a single `GpuTcI8Row` tensor on CPU (used when `--max-ram-mb` bounds CPU residency).
    pub fn repack_gpu_tc_rowq8_for_cpu(
        &self,
        abs_file_offset: u64,
    ) -> Result<Option<Arc<crate::kernels::Rowq8PairWeights>>, crate::error::GeruError> {
        let Some(spec) = self.gpu_tc_cpu_specs.get(&abs_file_offset) else {
            return Ok(None);
        };
        if spec.kind != GpuTcCpuKind::Row {
            return Ok(None);
        }
        let backing_slice = match &self.backing {
            RequantBacking::Ram(v) => &v[..],
            RequantBacking::File(m) => &m[..],
        };
        let payload = backing_slice
            .get(spec.pstart..spec.pstart + spec.plen)
            .ok_or_else(|| {
                crate::error::GeruError::Custom(format!(
                    "GpuTcI8Row payload out of bounds for offset {abs_file_offset}"
                ))
            })?;
        Ok(Some(repack_gpu_tc_i8_row_to_cpu_rowq8(
            payload,
            spec.in_dim,
            spec.out_dim,
            false,
        )?))
    }

    /// Lazily repacks a single `GpuTcI8Group128` (or `FfnGateUpTwin`) tensor on CPU
    /// (used when `--max-ram-mb` bounds CPU residency).
    #[allow(clippy::type_complexity)]
    pub fn repack_gpu_tc_blockq8_for_cpu(
        &self,
        abs_file_offset: u64,
    ) -> Result<
        Option<(
            Arc<crate::kernels::Blockq8PanelWeights>,
            Option<(u64, Arc<crate::kernels::Blockq8PanelWeights>)>,
        )>,
        crate::error::GeruError,
    > {
        let Some(spec) = self.gpu_tc_cpu_specs.get(&abs_file_offset) else {
            return Ok(None);
        };
        let backing_slice = match &self.backing {
            RequantBacking::Ram(v) => &v[..],
            RequantBacking::File(m) => &m[..],
        };
        let payload = backing_slice
            .get(spec.pstart..spec.pstart + spec.plen)
            .ok_or_else(|| {
                crate::error::GeruError::Custom(format!(
                    "GpuTcI8Group128 payload out of bounds for offset {abs_file_offset}"
                ))
            })?;
        match spec.kind {
            GpuTcCpuKind::Group128 => Ok(Some((
                repack_gpu_tc_i8_group128_to_cpu_blockq8(payload, spec.in_dim, spec.out_dim, false)?,
                None,
            ))),
            GpuTcCpuKind::Group128TwinGate => {
                let (gate_w, up_w) = repack_gpu_tc_i8_group128_twin_to_cpu_blockq8(
                    payload,
                    spec.in_dim,
                    spec.out_dim,
                    false,
                )?;
                Ok(Some((
                    gate_w,
                    Some((spec.twin_base_offset.saturating_add(2080), up_w)),
                )))
            }
            GpuTcCpuKind::Group128TwinUp => {
                let (gate_w, up_w) = repack_gpu_tc_i8_group128_twin_to_cpu_blockq8(
                    payload,
                    spec.in_dim,
                    spec.out_dim,
                    false,
                )?;
                Ok(Some((up_w, Some((spec.twin_base_offset, gate_w)))))
            }
            GpuTcCpuKind::Row => Ok(None),
        }
    }

    /// Returns whether the tensor at `abs_file_offset` is recorded in the cache.
    #[inline]
    pub fn contains_offset(&self, abs_file_offset: u64) -> bool {
        self.entries.contains_key(&abs_file_offset)
    }

    /// Returns whether the backing store is a memory-mapped file (`true`) or owned RAM (`false`).
    #[inline]
    pub fn is_file_backed(&self) -> bool {
        matches!(self.backing, RequantBacking::File(_))
    }

    /// Returns whether this cache is bound to a standalone `.geru` container.
    #[inline]
    pub fn is_standalone(&self) -> bool {
        self.standalone_mode
    }

    /// `(start_ptr, len)` of the contiguous backing store, for streaming span resolution.
    /// The backing is immutable once returned (engine-owned lifetime).
    pub fn payload_span(&self) -> Option<(*const u8, usize)> {
        match &self.backing {
            RequantBacking::Ram(v) => Some((v.as_ptr(), v.len())),
            RequantBacking::File(m) => Some((m.as_ptr(), m.len())),
        }
    }

    /// `(start_ptr, len)` to touch and `VirtualLock` / `madvise(MADV_WILLNEED)` when `W == 0`.
    /// For standalone `.geru`, returns strictly `[layers_region_offset .. +layers_region_byte_len)`
    /// so `token_embd.weight` (`~776.5 MiB` in Qwen3-4B) is never pre-touched or locked.
    pub fn lock_payload_span(&self) -> Option<(*const u8, usize)> {
        let (base_ptr, total_len) = self.payload_span()?;
        if let Some((off, len)) = self.lock_span {
            if len == 0 || off.saturating_add(len) > total_len {
                return None;
            }
            // SAFETY: `off + len <= total_len` within the live immutable backing slice.
            Some((unsafe { base_ptr.add(off) }, len))
        } else {
            Some((base_ptr, total_len))
        }
    }

    /// Constructs a zero-copy `RequantCache` sharing `mmap` directly over a validated
    /// Maps pre-packed `Rowq8TetradU8F32`, `Blockq8TetradU8F16`, `Q8_0`, `GpuTcI8Row`,
    /// and `GpuTcI8Group128` layer tensors directly out of a read-only memory-mapped
    /// standalone `.geru` container (`0` copies, `< 1 ms` when `build_cpu_views == false`).
    pub fn from_standalone_geru(
        mmap: Arc<memmap2::Mmap>,
        view: &geru_format::GeruContainerView,
        open_ms: u128,
    ) -> Result<Self, crate::error::GeruError> {
        Self::from_standalone_geru_with_options(mmap, view, open_ms, true)
    }

    /// Opens a standalone `.geru` container's quantized tensor index, optionally building CPU
    /// `Rowq8PairWeights` / `Blockq8PanelWeights` views (`build_cpu_views == true` for CPU
    /// execution, `false` on GPU so `0` extra RAM / CPU repacking happens).
    pub fn from_standalone_geru_with_options(
        mmap: Arc<memmap2::Mmap>,
        view: &geru_format::GeruContainerView,
        open_ms: u128,
        build_cpu_views: bool,
    ) -> Result<Self, crate::error::GeruError> {
        Self::from_standalone_geru_with_residency(mmap, view, open_ms, build_cpu_views, build_cpu_views)
    }

    pub fn from_standalone_geru_with_residency(
        mmap: Arc<memmap2::Mmap>,
        view: &geru_format::GeruContainerView,
        open_ms: u128,
        build_cpu_views: bool,
        eager_repack_gpu_tc_i8: bool,
    ) -> Result<Self, crate::error::GeruError> {
        use geru_format::{StorageEncoding, TensorRole};

        let backing_slice: &[u8] = &mmap[..];
        let tspec = geru_format::GpuTransformSpec::from_kv_map(view.kv())
            .map_err(|e| crate::error::GeruError::Custom(e.to_string()))?;
        let mut entries = HashMap::with_capacity(view.tensors().len());
        let mut rowq8_views = HashMap::new();
        let mut blockq8_views = HashMap::new();
        let mut unified_views = HashMap::new();
        let mut gpu_tc_cpu_specs = HashMap::new();
        let mut scale_spans = HashMap::new();

        for entry in view.tensors() {
            if entry.layer_index < 0 {
                continue;
            }
            let pstart = usize::try_from(entry.payload_offset).map_err(|_| {
                crate::error::GeruError::Custom(format!(
                    "standalone .geru payload_offset overflow for '{}'",
                    entry.name
                ))
            })?;
            let plen = usize::try_from(entry.payload_byte_len).map_err(|_| {
                crate::error::GeruError::Custom(format!(
                    "standalone .geru payload_byte_len overflow for '{}'",
                    entry.name
                ))
            })?;
            let srel = usize::try_from(entry.scales_rel_offset).map_err(|_| {
                crate::error::GeruError::Custom(format!(
                    "standalone .geru scales_rel_offset overflow for '{}'",
                    entry.name
                ))
            })?;
            let slen = usize::try_from(entry.scales_byte_len).map_err(|_| {
                crate::error::GeruError::Custom(format!(
                    "standalone .geru scales_byte_len overflow for '{}'",
                    entry.name
                ))
            })?;

            match entry.encoding {
                StorageEncoding::Rowq8TetradU8F32 => {
                    let in_dim = usize::try_from(entry.dims[0]).map_err(|_| {
                        crate::error::GeruError::Custom("Rowq8 in_dim overflow".into())
                    })?;
                    let out_dim = usize::try_from(entry.dims[1]).map_err(|_| {
                        crate::error::GeruError::Custom("Rowq8 out_dim overflow".into())
                    })?;
                    let panel_len = srel;
                    let scales_start = pstart.checked_add(srel).ok_or_else(|| {
                        crate::error::GeruError::Custom("Rowq8 scales_start overflow".into())
                    })?;
                    let scales_end = scales_start.checked_add(slen).ok_or_else(|| {
                        crate::error::GeruError::Custom("Rowq8 scales_end overflow".into())
                    })?;
                    entries.insert(entry.payload_offset, (pstart, plen));
                    if build_cpu_views {
                        let scales_bytes =
                            backing_slice.get(scales_start..scales_end).ok_or_else(|| {
                                crate::error::GeruError::Custom(format!(
                                    "Rowq8 scales out of bounds for '{}'",
                                    entry.name
                                ))
                            })?;
                        let row_scales =
                            crate::kernels::Rowq8Scales::from_mmap_bytes(
                                Arc::clone(&mmap),
                                scales_start,
                                out_dim,
                            )
                            .unwrap_or_else(|| {
                                let mut scales = Vec::with_capacity(out_dim);
                                for r in 0..out_dim {
                                    let b = &scales_bytes[r * 4..(r + 1) * 4];
                                    scales.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                                }
                                crate::kernels::Rowq8Scales::from_owned(scales)
                            });
                        let tetrad_panel = crate::kernels::Rowq8TetradPanel::MmapSlice {
                            mmap: Arc::clone(&mmap),
                            start: pstart,
                            len: panel_len,
                        };
                        rowq8_views.insert(
                            entry.payload_offset,
                            Arc::new(crate::kernels::Rowq8PairWeights {
                                in_dim,
                                out_dim,
                                bytes: crate::kernels::Rowq8Bytes::from_ram(Vec::new()),
                                row_scales,
                                format: crate::kernels::CanonicalFormat::U8128,
                                tetrad_panel: Some(tetrad_panel),
                            }),
                        );
                    }
                    scale_spans.insert(
                        entry.payload_offset,
                        RequantScaleSpan {
                            name: entry.name.clone(),
                            start: scales_start,
                            len: slen,
                            kind: RequantScaleKind::Rowq8F32,
                        },
                    );
                }
                StorageEncoding::Blockq8TetradU8F16 => {
                    let in_dim = usize::try_from(entry.dims[0]).map_err(|_| {
                        crate::error::GeruError::Custom("Blockq8 in_dim overflow".into())
                    })?;
                    let out_dim = usize::try_from(entry.dims[1]).map_err(|_| {
                        crate::error::GeruError::Custom("Blockq8 out_dim overflow".into())
                    })?;
                    let panel_len = srel;
                    let scales_start = pstart.checked_add(srel).ok_or_else(|| {
                        crate::error::GeruError::Custom("Blockq8 scales_start overflow".into())
                    })?;
                    entries.insert(entry.payload_offset, (pstart, plen));
                    if build_cpu_views {
                        let tetrad_panel = crate::kernels::Rowq8TetradPanel::MmapSlice {
                            mmap: Arc::clone(&mmap),
                            start: pstart,
                            len: panel_len,
                        };
                        let block_scales = crate::kernels::Rowq8TetradPanel::MmapSlice {
                            mmap: Arc::clone(&mmap),
                            start: scales_start,
                            len: slen,
                        };
                        blockq8_views.insert(
                            entry.payload_offset,
                            Arc::new(crate::kernels::Blockq8PanelWeights {
                                in_dim,
                                out_dim,
                                tetrad_panel,
                                block_scales,
                            }),
                        );
                    }
                    scale_spans.insert(
                        entry.payload_offset,
                        RequantScaleSpan {
                            name: entry.name.clone(),
                            start: scales_start,
                            len: slen,
                            kind: RequantScaleKind::Blockq8F16,
                        },
                    );
                }
                StorageEncoding::Q8_0 => {
                    entries.insert(entry.payload_offset, (pstart, plen));
                    scale_spans.insert(
                        entry.payload_offset,
                        RequantScaleSpan {
                            name: entry.name.clone(),
                            start: pstart,
                            len: plen,
                            kind: RequantScaleKind::Q8_0Blocks,
                        },
                    );
                }
                StorageEncoding::GpuTcI8Row => {
                    let in_dim = usize::try_from(entry.dims[0]).map_err(|_| {
                        crate::error::GeruError::Custom("GpuTcI8Row in_dim overflow".into())
                    })?;
                    let out_dim = usize::try_from(entry.dims[1]).map_err(|_| {
                        crate::error::GeruError::Custom("GpuTcI8Row out_dim overflow".into())
                    })?;
                    entries.insert(entry.payload_offset, (pstart, plen));
                    scale_spans.insert(
                        entry.payload_offset,
                        RequantScaleSpan {
                            name: entry.name.clone(),
                            start: pstart,
                            len: plen,
                            kind: RequantScaleKind::GpuTcI8RowInline { in_dim, out_dim },
                        },
                    );
                    if build_cpu_views && eager_repack_gpu_tc_i8 {
                        let payload = backing_slice.get(pstart..pstart + plen).ok_or_else(|| {
                            crate::error::GeruError::Custom(format!(
                                "GpuTcI8Row payload out of bounds for '{}'",
                                entry.name
                            ))
                        })?;
                        let inv_h128 = false; // Keep Hadamard-rotated quantized weights intact; engine applies fwht_128 on activations
                        let _ = &tspec;
                        rowq8_views.insert(
                            entry.payload_offset,
                            repack_gpu_tc_i8_row_to_cpu_rowq8(payload, in_dim, out_dim, inv_h128)?,
                        );
                    } else if build_cpu_views {
                        gpu_tc_cpu_specs.insert(
                            entry.payload_offset,
                            GpuTcI8CpuSpec {
                                pstart,
                                plen,
                                in_dim,
                                out_dim,
                                kind: GpuTcCpuKind::Row,
                                twin_base_offset: entry.payload_offset,
                            },
                        );
                    }
                }
                StorageEncoding::UnifiedI8Row | StorageEncoding::UnifiedI8RowG128Aux => {
                    let in_dim = usize::try_from(entry.dims[0]).map_err(|_| {
                        crate::error::GeruError::Custom("UnifiedI8Row in_dim overflow".into())
                    })?;
                    let out_dim = usize::try_from(entry.dims[1]).map_err(|_| {
                        crate::error::GeruError::Custom("UnifiedI8Row out_dim overflow".into())
                    })?;
                    let panel_len = srel;
                    if panel_len.checked_add(slen) != Some(plen) {
                        return Err(crate::error::GeruError::Custom(format!(
                            "UnifiedI8Row payload geometry mismatch for '{}'",
                            entry.name
                        )));
                    }
                    entries.insert(entry.payload_offset, (pstart, plen));
                    scale_spans.insert(
                        entry.payload_offset,
                        RequantScaleSpan {
                            name: entry.name.clone(),
                            start: pstart,
                            len: plen,
                            kind: RequantScaleKind::UnifiedI8RowInline {
                                in_dim,
                                out_dim,
                                panel_len,
                                g128_aux: entry.encoding == StorageEncoding::UnifiedI8RowG128Aux,
                            },
                        },
                    );
                    if build_cpu_views {
                        if pstart.checked_add(plen).is_none_or(|end| end > backing_slice.len()) {
                            return Err(crate::error::GeruError::Custom(format!(
                                "UnifiedI8Row payload out of bounds for '{}'",
                                entry.name
                            )));
                        }
                        let aux_kind = if entry.encoding == StorageEncoding::UnifiedI8RowG128Aux {
                            crate::kernels::UnifiedAuxKind::Group128I16
                        } else {
                            crate::kernels::UnifiedAuxKind::RowI32
                        };
                        let panel = crate::kernels::Rowq8TetradPanel::MmapSlice {
                            mmap: Arc::clone(&mmap),
                            start: pstart,
                            len: panel_len,
                        };
                        let aux = crate::kernels::Rowq8TetradPanel::MmapSlice {
                            mmap: Arc::clone(&mmap),
                            start: pstart + panel_len,
                            len: slen,
                        };
                        unified_views.insert(
                            entry.payload_offset,
                            Arc::new(crate::kernels::UnifiedI8RowWeights {
                                in_dim,
                                out_dim,
                                aux_kind,
                                panel,
                                aux,
                            }),
                        );
                    }
                }
                StorageEncoding::GpuTcI8Group128 => {
                    let in_dim = usize::try_from(entry.dims[0]).map_err(|_| {
                        crate::error::GeruError::Custom("GpuTcI8Group128 in_dim overflow".into())
                    })?;
                    let out_dim = usize::try_from(entry.dims[1]).map_err(|_| {
                        crate::error::GeruError::Custom("GpuTcI8Group128 out_dim overflow".into())
                    })?;
                    entries.insert(entry.payload_offset, (pstart, plen));
                    scale_spans.insert(
                        entry.payload_offset,
                        RequantScaleSpan {
                            name: entry.name.clone(),
                            start: pstart,
                            len: plen,
                            kind: RequantScaleKind::GpuTcI8Group128Inline { in_dim, out_dim },
                        },
                    );
                    if build_cpu_views && eager_repack_gpu_tc_i8 {
                        let payload = backing_slice.get(pstart..pstart + plen).ok_or_else(|| {
                            crate::error::GeruError::Custom(format!(
                                "GpuTcI8Group128 payload out of bounds for '{}'",
                                entry.name
                            ))
                        })?;
                        let inv_h128 = false; // Keep Hadamard-rotated quantized weights intact; engine applies fwht_128 on activations
                        let _ = &tspec;
                        if entry.role == TensorRole::FfnGateUpTwin {
                            let (gate_w, up_w) = repack_gpu_tc_i8_group128_twin_to_cpu_blockq8(
                                payload, in_dim, out_dim, inv_h128,
                            )?;
                            blockq8_views.insert(entry.payload_offset, gate_w);
                            blockq8_views
                                .insert(entry.payload_offset.saturating_add(2080), up_w);
                        } else {
                            blockq8_views.insert(
                                entry.payload_offset,
                                repack_gpu_tc_i8_group128_to_cpu_blockq8(
                                    payload, in_dim, out_dim, inv_h128,
                                )?,
                            );
                        }
                    } else if build_cpu_views {
                        if entry.role == TensorRole::FfnGateUpTwin {
                            gpu_tc_cpu_specs.insert(
                                entry.payload_offset,
                                GpuTcI8CpuSpec {
                                    pstart,
                                    plen,
                                    in_dim,
                                    out_dim,
                                    kind: GpuTcCpuKind::Group128TwinGate,
                                    twin_base_offset: entry.payload_offset,
                                },
                            );
                            gpu_tc_cpu_specs.insert(
                                entry.payload_offset.saturating_add(2080),
                                GpuTcI8CpuSpec {
                                    pstart,
                                    plen,
                                    in_dim,
                                    out_dim,
                                    kind: GpuTcCpuKind::Group128TwinUp,
                                    twin_base_offset: entry.payload_offset,
                                },
                            );
                        } else {
                            gpu_tc_cpu_specs.insert(
                                entry.payload_offset,
                                GpuTcI8CpuSpec {
                                    pstart,
                                    plen,
                                    in_dim,
                                    out_dim,
                                    kind: GpuTcCpuKind::Group128,
                                    twin_base_offset: entry.payload_offset,
                                },
                            );
                        }
                    }
                }
                _ => {}
            }
        }

        let hdr = view.header();
        let lock_span = if hdr.layers_region_byte_len > 0 {
            let off = usize::try_from(hdr.layers_region_offset)
                .map_err(|_| crate::error::GeruError::Custom("layers_region_offset usize".into()))?;
            let len = usize::try_from(hdr.layers_region_byte_len)
                .map_err(|_| crate::error::GeruError::Custom("layers_region_byte_len usize".into()))?;
            Some((off, len))
        } else {
            None
        };

        let layers_mib = hdr.layers_region_byte_len / (1024 * 1024);
        let count = entries.len();
        Ok(Self {
            backing: RequantBacking::File(mmap),
            entries,
            rowq8_views,
            blockq8_views,
            unified_views,
            gpu_tc_cpu_specs,
            scale_spans,
            all_scales_validated: std::sync::atomic::AtomicBool::new(false),
            layer_validated_bits: fresh_layer_validated_bits(),
            lock_span,
            standalone_mode: true,
            build_ms: open_ms.max(1),
            provenance: format!(
                "standalone .geru v{}.{} zero-copy mmap ({} quantized layer tensors, {} MiB layers_region, {} ms)",
                hdr.version_major, hdr.version_minor, count, layers_mib, open_ms.max(1)
            ),
        })
    }

    /// Returns `(base_ptr, min_start_offset, span_len)` inside `backing` covering all
    /// requantized GEMM weight tensors of `layer`, for rolling-window page eviction.
    pub fn layer_payload_span(&self, layer: &crate::gguf::LayerBlock) -> Option<(*const u8, usize, usize)> {
        let (base_ptr, backing_len) = self.payload_span()?;
        let slots = [
            layer.attn_q.as_ref(),
            layer.attn_k.as_ref(),
            layer.attn_v.as_ref(),
            layer.attn_output.as_ref(),
            layer.ffn_gate.as_ref(),
            layer.ffn_up.as_ref(),
            layer.ffn_down.as_ref(),
        ];
        let mut min_start = usize::MAX;
        let mut max_end = 0usize;
        for desc in slots.into_iter().flatten().chain(layer.other_tensors.values()) {
            if let Some(&(start, len)) = self.entries.get(&desc.abs_file_offset) {
                min_start = min_start.min(start);
                max_end = max_end.max(start.saturating_add(len));
            }
        }
        if min_start < max_end && max_end <= backing_len {
            Some((base_ptr, min_start, max_end - min_start))
        } else {
            None
        }
    }

    /// `(tensor_count, cache_bytes, build_ms)` telemetry triple for log lines
    /// (needed by the mining-engine open banner; kept for API stability).
    pub fn stats(&self) -> (usize, u64, u128) {
        (
            self.entries.len(),
            self.entries.values().map(|(_, l)| *l as u64).sum(),
            self.build_ms,
        )
    }
}

/// Whether requant is enabled for this open -- explicit config override first,
/// else the `GERU_F16_REQUANT` env (any value other than "0" enables; unset
/// defaults to **on** for F16 models -- auto-dispatch by model type).
pub fn f16_requant_enabled(config_override: Option<bool>) -> bool {
    match config_override {
        Some(v) => v,
        None => crate::geru_env::flag_unset_means_on("GERU_F16_REQUANT"),
    }
}

#[derive(Clone, Debug)]
struct RequantRecord {
    name: String,
    abs_file_offset: u64,
    payload_start: usize,
    payload_len: usize,
    scale_kind: RequantScaleKind,
    scales_rel_offset: usize,
    scales_byte_len: usize,
}

/// True if this tensor is a 2-D F16 OR BF16 weight whose contiguous inner
/// dimension (GGUF `ne[0]`, the GEMM in_dim) is a whole 32-element block
/// multiple AND whose payload is large enough that requantization can pay for
/// itself.
///
/// The size floor (1 MiB source payload => >= 512 K elements) excludes
/// micro-weights (e.g. synthetic test models): the tuned VNNI pipeline and
/// the 1.06 B/elem byte win only matter for GEMM-sized tensors, so tiny
/// tensors stay on their native convert path with zero behavior change.
/// Both 16-bit float sources are 2 B/elem with exact f32 decode, so the
/// shared F16/BF16 shape check is byte-verified per type.
fn is_requant_candidate(desc: &TensorDesc) -> bool {
    matches!(desc.ggml_type, GgmlType::F16 | GgmlType::BF16)
        && desc.dims.len() == 2
        && desc.dims[0] % 32 == 0
        && desc.dims[0] > 0
        && desc.dims[1] > 0
        && desc.byte_len >= (1 << 20)
}

/// Overflow-checked Q8_0 payload length for a `[in_dim, rows]` tensor requantized from F16/BF16.
#[inline]
pub fn q8_0_payload_len_checked(in_dim: usize, rows: usize) -> Option<usize> {
    let blocks_per_row = in_dim.div_ceil(32);
    rows.checked_mul(blocks_per_row)?.checked_mul(34)
}

#[cfg(test)]
fn q8_0_payload_len(in_dim: usize, rows: usize) -> usize {
    q8_0_payload_len_checked(in_dim, rows).expect("requant Q8_0 payload overflow")
}

/// Overflow-checked Rowq8 tetrad panel + `row_scales` payload length for a `[in_dim, rows]` tensor.
/// Panel is `rows * (in_dim / 32) * 32` bytes (128 bytes per 4-row tetrad block),
/// followed by `rows * 4` bytes of `f32` row scales.
#[inline]
pub fn rowq8_payload_len_checked(in_dim: usize, rows: usize) -> Option<usize> {
    let n_blocks = in_dim.div_ceil(32);
    let panel_bytes = rows
        .checked_mul(n_blocks)?
        .checked_mul(crate::kernels::ROWQ8_PANEL_REC_BYTES)?;
    let scales_bytes = rows.checked_mul(4)?;
    panel_bytes.checked_add(scales_bytes)
}

#[cfg(test)]
fn rowq8_payload_len(in_dim: usize, rows: usize) -> usize {
    rowq8_payload_len_checked(in_dim, rows).expect("requant Rowq8 payload overflow")
}

/// Overflow-checked `GpuTcI8Row` payload length for `[in_dim, rows]`
/// (`rows / 16` tiles of `64 B` inline `[f32; 16]` scales + `(in_dim / 32) * 512 B` signed `i8` K-tiles).
#[inline]
pub fn gpu_tc_i8_row_payload_len_checked(in_dim: usize, rows: usize) -> Option<usize> {
    if in_dim % 32 != 0 || rows % 16 != 0 {
        return None;
    }
    let n_tiles = rows / 16;
    let tile_stride = in_dim.checked_mul(16)?.checked_add(64)?;
    n_tiles.checked_mul(tile_stride)
}

/// Overflow-checked `UnifiedI8Row` (`10`) payload length for `[in_dim, rows]`
/// (`GpuTcI8Row` panel + `[i32; rows]` LE per-row weight sums).
#[inline]
pub fn unified_i8_row_payload_len_checked(in_dim: usize, out_dim: usize) -> Option<usize> {
    let panel_len = gpu_tc_i8_row_payload_len_checked(in_dim, out_dim)?;
    let aux_len = out_dim.checked_mul(4)?;
    panel_len.checked_add(aux_len)
}

/// Overflow-checked `UnifiedI8RowG128Aux` (`11`) payload length for `[in_dim, rows]`
/// (`GpuTcI8Row` panel + `[i16; rows * (in_dim / 128)]` LE row-major group128 sums).
#[inline]
pub fn unified_i8_row_g128_aux_payload_len_checked(in_dim: usize, out_dim: usize) -> Option<usize> {
    if in_dim % 128 != 0 {
        return None;
    }
    let panel_len = gpu_tc_i8_row_payload_len_checked(in_dim, out_dim)?;
    let k_groups = in_dim / 128;
    let aux_len = out_dim.checked_mul(k_groups)?.checked_mul(2)?;
    panel_len.checked_add(aux_len)
}

/// Overflow-checked `GpuTcI8Group128` payload length for `[in_dim, rows]`
/// (`(rows / 16) * (in_dim / 128)` super-tiles of `2080 B`: `32 B` inline `[f16; 16]` + `2048 B` `i8`).
#[inline]
pub fn gpu_tc_i8_group128_payload_len_checked(in_dim: usize, rows: usize) -> Option<usize> {
    if in_dim % 128 != 0 || rows % 16 != 0 {
        return None;
    }
    let n_tiles = rows / 16;
    let k_groups = in_dim / 128;
    n_tiles.checked_mul(k_groups)?.checked_mul(2080)
}

/// Overflow-checked `FfnGateUpTwin` (`GpuTcI8Group128`, `dims = [in_dim, 2 * d_ffn]`) payload length.
#[inline]
pub fn gpu_tc_i8_group128_twin_payload_len_checked(in_dim: usize, d_ffn: usize) -> Option<usize> {
    let double_ffn = d_ffn.checked_mul(2)?;
    gpu_tc_i8_group128_payload_len_checked(in_dim, double_ffn)
}

/// Supported source tensor storage formats that can be unpacked/repacked on-load into `GpuTcI8*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuRepackSrcKind {
    F16,
    BF16,
    F32,
    Q8_0,
    Rowq8TetradU8F32,
    Blockq8TetradU8F16,
}

impl GpuRepackSrcKind {
    pub fn from_ggml_type(ty: GgmlType) -> Result<Self, crate::error::GeruError> {
        match ty {
            GgmlType::F16 => Ok(Self::F16),
            GgmlType::BF16 => Ok(Self::BF16),
            GgmlType::F32 => Ok(Self::F32),
            GgmlType::Q8_0 => Ok(Self::Q8_0),
            other => Err(crate::error::GeruError::Custom(format!(
                "GpuTcI8 repack: unsupported GgmlType {:?}",
                other
            ))),
        }
    }

    pub fn from_storage_encoding(enc: geru_format::StorageEncoding) -> Result<Self, crate::error::GeruError> {
        match enc {
            geru_format::StorageEncoding::F16 => Ok(Self::F16),
            geru_format::StorageEncoding::BF16 => Ok(Self::BF16),
            geru_format::StorageEncoding::F32 => Ok(Self::F32),
            geru_format::StorageEncoding::Q8_0 => Ok(Self::Q8_0),
            geru_format::StorageEncoding::Rowq8TetradU8F32 => Ok(Self::Rowq8TetradU8F32),
            geru_format::StorageEncoding::Blockq8TetradU8F16 => Ok(Self::Blockq8TetradU8F16),
            other => Err(crate::error::GeruError::Custom(format!(
                "GpuTcI8 repack: unsupported StorageEncoding {:?}",
                other
            ))),
        }
    }

    pub fn expected_byte_len(self, in_dim: usize, rows: usize) -> Option<usize> {
        match self {
            Self::F16 | Self::BF16 => rows.checked_mul(in_dim)?.checked_mul(2),
            Self::F32 => rows.checked_mul(in_dim)?.checked_mul(4),
            Self::Q8_0 => q8_0_payload_len_checked(in_dim, rows),
            Self::Rowq8TetradU8F32 => rowq8_payload_len_checked(in_dim, rows),
            Self::Blockq8TetradU8F16 => {
                let n_blocks = in_dim.div_ceil(32);
                let panel_len = rows
                    .checked_mul(n_blocks)?
                    .checked_mul(crate::kernels::ROWQ8_PANEL_REC_BYTES)?;
                let scales_len = rows.checked_mul(n_blocks)?.checked_mul(2)?;
                panel_len.checked_add(scales_len)
            }
        }
    }
}

#[derive(Clone, Copy)]
enum QuantSrc<'a> {
    F16 { data: &'a [u8], in_dim: usize },
    BF16 { data: &'a [u8], in_dim: usize },
    F32 { data: &'a [u8], in_dim: usize },
    Q8_0 { data: &'a [u8], in_dim: usize },
    Rowq8 { data: &'a [u8], in_dim: usize, panel_len: usize },
    Blockq8 { data: &'a [u8], in_dim: usize, panel_len: usize },
}

impl<'a> QuantSrc<'a> {
    fn from_ggml_type(
        src_ty: GgmlType,
        bytes: &'a [u8],
        in_dim: usize,
        rows: usize,
    ) -> Result<Self, crate::error::GeruError> {
        let kind = GpuRepackSrcKind::from_ggml_type(src_ty)?;
        Self::from_kind(kind, bytes, in_dim, rows)
    }

    fn from_kind(
        kind: GpuRepackSrcKind,
        bytes: &'a [u8],
        in_dim: usize,
        rows: usize,
    ) -> Result<Self, crate::error::GeruError> {
        let expected = kind.expected_byte_len(in_dim, rows).ok_or_else(|| {
            crate::error::GeruError::Custom("GpuTcI8 repack: source geometry overflow".into())
        })?;
        if bytes.len() < expected {
            return Err(crate::error::GeruError::Custom(format!(
                "GpuTcI8 repack: source slice {} B < expected {} B for {:?}",
                bytes.len(),
                expected,
                kind
            )));
        }
        let panel_len = rows
            .checked_mul(in_dim.div_ceil(32))
            .and_then(|v| v.checked_mul(crate::kernels::ROWQ8_PANEL_REC_BYTES))
            .filter(|&v| v <= expected)
            .ok_or_else(|| {
                crate::error::GeruError::Custom("GpuTcI8 repack: panel_len geometry overflow".into())
            })?;
        let scale_violation = match kind {
            GpuRepackSrcKind::Q8_0 => geru_format::validate_q8_0_blocks_scales(&bytes[..expected]).err(),
            GpuRepackSrcKind::Rowq8TetradU8F32 => {
                geru_format::validate_f32_scales_bytes(&bytes[panel_len..expected]).err()
            }
            GpuRepackSrcKind::Blockq8TetradU8F16 => {
                geru_format::validate_f16_scales_bytes(&bytes[panel_len..expected]).err()
            }
            GpuRepackSrcKind::F16 => geru_format::validate_f16_scales_bytes(&bytes[..expected]).err(),
            GpuRepackSrcKind::BF16 => geru_format::validate_bf16_scales_bytes(&bytes[..expected]).err(),
            GpuRepackSrcKind::F32 => geru_format::validate_f32_scales_bytes(&bytes[..expected]).err(),
        };
        if let Some(v) = scale_violation {
            return Err(crate::error::GeruError::Custom(format!(
                "[GERU-SECURITY] non-finite quantization scale in {:?} tensor at element {} (bits={:#010x})",
                kind, v.element_index, v.raw_bits
            )));
        }
        Ok(match kind {
            GpuRepackSrcKind::F16 => Self::F16 { data: bytes, in_dim },
            GpuRepackSrcKind::BF16 => Self::BF16 { data: bytes, in_dim },
            GpuRepackSrcKind::F32 => Self::F32 { data: bytes, in_dim },
            GpuRepackSrcKind::Q8_0 => Self::Q8_0 { data: bytes, in_dim },
            GpuRepackSrcKind::Rowq8TetradU8F32 => Self::Rowq8 {
                data: bytes,
                in_dim,
                panel_len,
            },
            GpuRepackSrcKind::Blockq8TetradU8F16 => Self::Blockq8 {
                data: bytes,
                in_dim,
                panel_len,
            },
        })
    }

    #[inline(always)]
    fn read_block32_f32(self, row: usize, b_idx: usize, dst: &mut [f32; 32]) {
        match self {
            Self::F16 { data, in_dim } => {
                let base = (row * in_dim + b_idx * 32) * 2;
                crate::kernels::decode_f16_bytes_to_f32(&data[base..base + 64], dst);
            }
            Self::BF16 { data, in_dim } => {
                let base = (row * in_dim + b_idx * 32) * 2;
                crate::kernels::decode_bf16_row_to_f32(&data[base..base + 64], dst);
            }
            Self::F32 { data, in_dim } => {
                let base = (row * in_dim + b_idx * 32) * 4;
                for e in 0..32 {
                    let o = base + e * 4;
                    dst[e] = f32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
                }
            }
            Self::Q8_0 { data, in_dim } => {
                let n_blocks = in_dim / 32;
                let blk_off = (row * n_blocks + b_idx) * 34;
                crate::kernels::dequantize_q8_0_row_to_f32(&data[blk_off..blk_off + 34], 32, dst);
            }
            Self::Rowq8 {
                data,
                in_dim,
                panel_len,
            } => {
                let n_blocks = in_dim / 32;
                let t = row >> 2;
                let lane = row & 3;
                let p_off = (t * n_blocks + b_idx) * 128 + lane * 32;
                let s_off = panel_len + row * 4;
                let d = f32::from_le_bytes([
                    data[s_off],
                    data[s_off + 1],
                    data[s_off + 2],
                    data[s_off + 3],
                ]);
                let qs = &data[p_off..p_off + 32];
                for e in 0..32 {
                    dst[e] = ((qs[e] as i32) - 128) as f32 * d;
                }
            }
            Self::Blockq8 {
                data,
                in_dim,
                panel_len,
            } => {
                let n_blocks = in_dim / 32;
                let t = row >> 2;
                let lane = row & 3;
                let p_off = (t * n_blocks + b_idx) * 128 + lane * 32;
                let s_off = panel_len + (t * n_blocks + b_idx) * 8 + lane * 2;
                let d = f16_to_f32(u16::from_le_bytes([data[s_off], data[s_off + 1]]));
                let qs = &data[p_off..p_off + 32];
                for e in 0..32 {
                    dst[e] = ((qs[e] as i32) - 128) as f32 * d;
                }
            }
        }
    }

    #[inline(always)]
    fn read_block128_f32(self, row: usize, k_group: usize, dst: &mut [f32; 128]) {
        match self {
            Self::F16 { data, in_dim } => {
                let base = (row * in_dim + k_group * 128) * 2;
                crate::kernels::decode_f16_bytes_to_f32(&data[base..base + 256], dst);
            }
            Self::BF16 { data, in_dim } => {
                let base = (row * in_dim + k_group * 128) * 2;
                crate::kernels::decode_bf16_row_to_f32(&data[base..base + 256], dst);
            }
            Self::Q8_0 { data, in_dim } => {
                let n_blocks = in_dim / 32;
                let blk_off = (row * n_blocks + k_group * 4) * 34;
                crate::kernels::dequantize_q8_0_row_to_f32(&data[blk_off..blk_off + 136], 128, dst);
            }
            _ => {
                let blk_base = k_group * 4;
                let mut blk32 = [0.0f32; 32];
                for sub in 0..4 {
                    self.read_block32_f32(row, blk_base + sub, &mut blk32);
                    dst[sub * 32..(sub + 1) * 32].copy_from_slice(&blk32);
                }
            }
        }
    }

    #[inline(always)]
    fn read_row_f32(self, row: usize, in_dim: usize, dst: &mut [f32]) {
        let out = &mut dst[..in_dim];
        match self {
            Self::F16 { data, .. } => {
                let base = row * in_dim * 2;
                crate::kernels::decode_f16_bytes_to_f32(&data[base..base + in_dim * 2], out);
            }
            Self::BF16 { data, .. } => {
                let base = row * in_dim * 2;
                crate::kernels::decode_bf16_row_to_f32(&data[base..base + in_dim * 2], out);
            }
            Self::Q8_0 { data, .. } => {
                let row_bytes = (in_dim / 32) * 34;
                let base = row * row_bytes;
                crate::kernels::dequantize_q8_0_row_to_f32(&data[base..base + row_bytes], in_dim, out);
            }
            _ => {
                let n_blocks = in_dim / 32;
                let mut blk = [0.0f32; 32];
                for b in 0..n_blocks {
                    self.read_block32_f32(row, b, &mut blk);
                    out[b * 32..(b + 1) * 32].copy_from_slice(&blk);
                }
            }
        }
    }

    #[inline(always)]
    fn read_row_f64(self, row: usize, in_dim: usize, dst: &mut [f64], scratch_f32: &mut [f32]) {
        self.read_row_f32(row, in_dim, scratch_f32);
        for (d, &s) in dst[..in_dim].iter_mut().zip(&scratch_f32[..in_dim]) {
            *d = s as f64;
        }
    }
}

enum UnifiedAuxOut<'a> {
    None,
    RowI32(&'a mut [u8]),
    Group128I16 { buf: &'a mut [u8], k_groups: usize },
}

fn pack_gpu_tc_i8_row_impl(
    src: QuantSrc<'_>,
    in_dim: usize,
    rows: usize,
    num_threads: usize,
    xform: GpuWeightTransform<'_>,
    out: &mut [u8],
    aux_mode: Option<bool>,
) -> Result<(), crate::error::GeruError> {
    let g128_aux = matches!(aux_mode, Some(true));
    let label = match aux_mode {
        None => "GpuTcI8Row",
        Some(false) => "UnifiedI8Row",
        Some(true) => "UnifiedI8RowG128Aux",
    };
    if in_dim % 32 != 0 || rows % 16 != 0 || (g128_aux && in_dim % 128 != 0) {
        return Err(crate::error::GeruError::Custom(format!(
            "requant {}: requires in_dim % {} == 0 && rows % 16 == 0 (got [{}, {}])",
            label,
            if g128_aux { 128 } else { 32 },
            in_dim,
            rows
        )));
    }
    if let Some(g) = xform.gamma {
        if g.len() != in_dim {
            return Err(crate::error::GeruError::Custom(format!(
                "requant {}: gamma len {} != in_dim {}",
                label,
                g.len(),
                in_dim
            )));
        }
    }
    if (xform.hadamard_128 || xform.hadamard_2pass) && in_dim % 128 != 0 {
        return Err(crate::error::GeruError::Custom(format!(
            "requant {}: Hadamard-128 requires in_dim % 128 == 0 (got {})",
            label, in_dim
        )));
    }
    if xform.hadamard_2pass && in_dim < 256 {
        return Err(crate::error::GeruError::Custom(format!(
            "requant {}: 2-pass Hadamard-128 requires in_dim >= 256 (got {})",
            label, in_dim
        )));
    }
    let panel_len = gpu_tc_i8_row_payload_len_checked(in_dim, rows).ok_or_else(|| {
        crate::error::GeruError::Custom(format!("requant {}: panel length overflow", label))
    })?;
    let total_len = match aux_mode {
        None => panel_len,
        Some(false) => unified_i8_row_payload_len_checked(in_dim, rows).ok_or_else(|| {
            crate::error::GeruError::Custom("requant UnifiedI8Row: output length overflow".into())
        })?,
        Some(true) => unified_i8_row_g128_aux_payload_len_checked(in_dim, rows).ok_or_else(|| {
            crate::error::GeruError::Custom(
                "requant UnifiedI8RowG128Aux: output length overflow".into(),
            )
        })?,
    };
    if out.len() < total_len {
        return Err(crate::error::GeruError::Custom(format!(
            "requant {}: output slice {} B < expected {} B",
            label,
            out.len(),
            total_len
        )));
    }
    if rows == 0 || in_dim == 0 {
        return Ok(());
    }

    let n_tiles = rows / 16;
    let n_blocks = in_dim / 32;
    let tile_stride = 64 + 16 * in_dim;
    let use_xform = xform.gamma.is_some() || xform.hadamard_128 || xform.hadamard_2pass;
    let workers = num_threads.clamp(1, n_tiles);
    let tiles_per_worker = n_tiles.div_ceil(workers);
    let mut tasks: Vec<Box<dyn FnOnce() + Send + '_>> = Vec::with_capacity(workers);
    let mut tile_base = 0usize;
    let (panel_slice, aux_slice) = out[..total_len].split_at_mut(panel_len);
    let mut rest = panel_slice;
    let mut aux_rest = match aux_mode {
        None => UnifiedAuxOut::None,
        Some(false) => UnifiedAuxOut::RowI32(aux_slice),
        Some(true) => UnifiedAuxOut::Group128I16 {
            buf: aux_slice,
            k_groups: in_dim / 128,
        },
    };

    while tile_base < n_tiles {
        let count = (n_tiles - tile_base).min(tiles_per_worker);
        let (chunk_out, next_rest) = rest.split_at_mut(count * tile_stride);
        rest = next_rest;
        let chunk_aux = match aux_rest {
            UnifiedAuxOut::None => {
                aux_rest = UnifiedAuxOut::None;
                UnifiedAuxOut::None
            }
            UnifiedAuxOut::RowI32(s) => {
                let (h, t) = s.split_at_mut(count * 16 * 4);
                aux_rest = UnifiedAuxOut::RowI32(t);
                UnifiedAuxOut::RowI32(h)
            }
            UnifiedAuxOut::Group128I16 { buf, k_groups } => {
                let (h, t) = buf.split_at_mut(count * 16 * k_groups * 2);
                aux_rest = UnifiedAuxOut::Group128I16 { buf: t, k_groups };
                UnifiedAuxOut::Group128I16 { buf: h, k_groups }
            }
        };
        let t0 = tile_base;
        tasks.push(Box::new(move || {
            let mut chunk_aux = chunk_aux;
            let mut row_f64 = if use_xform {
                vec![0.0f64; in_dim]
            } else {
                Vec::new()
            };
            let mut row_f32 = vec![0.0f32; in_dim];
            for local_t in 0..count {
                let n_tile = t0 + local_t;
                let dst_tile = &mut chunk_out[local_t * tile_stride..(local_t + 1) * tile_stride];
                let (hdr_scales, body) = dst_tile.split_at_mut(64);
                for r_in_tile in 0..16 {
                    let row = n_tile * 16 + r_in_tile;
                    let amax = if use_xform {
                        src.read_row_f64(row, in_dim, &mut row_f64, &mut row_f32);
                        transform_row_gamma_hadamard_ex_f64(
                            &mut row_f64,
                            xform.gamma,
                            xform.hadamard_128,
                            xform.hadamard_2pass,
                        );
                        let mut mx = 0.0f32;
                        for &v in &row_f64 {
                            let a = (v as f32).abs();
                            if a > mx {
                                mx = a;
                            }
                        }
                        mx
                    } else {
                        src.read_row_f32(row, in_dim, &mut row_f32);
                        let mut mx = 0.0f32;
                        for &v in &row_f32 {
                            let a = v.abs();
                            if a > mx {
                                mx = a;
                            }
                        }
                        mx
                    };
                    let dr = amax / Q8_MAX;
                    let dr_clean = if dr.is_finite() { dr } else { 0.0f32 };
                    hdr_scales[r_in_tile * 4..(r_in_tile + 1) * 4]
                        .copy_from_slice(&dr_clean.to_le_bytes());

                    if dr_clean == 0.0 {
                        for b in 0..n_blocks {
                            let dst_r =
                                &mut body[b * 512 + r_in_tile * 32..b * 512 + (r_in_tile + 1) * 32];
                            dst_r.fill(0);
                        }
                        match &mut chunk_aux {
                            UnifiedAuxOut::None => {}
                            UnifiedAuxOut::RowI32(aux) => {
                                let row_off = (local_t * 16 + r_in_tile) * 4;
                                aux[row_off..row_off + 4].fill(0);
                            }
                            UnifiedAuxOut::Group128I16 { buf, k_groups } => {
                                let kg = *k_groups;
                                let row_off = (local_t * 16 + r_in_tile) * kg * 2;
                                buf[row_off..row_off + kg * 2].fill(0);
                            }
                        }
                    } else {
                        let idr = 1.0f32 / dr_clean;
                        match &mut chunk_aux {
                            UnifiedAuxOut::None => {
                                for b in 0..n_blocks {
                                    let col_base = b * 32;
                                    let dst_r = &mut body
                                        [b * 512 + r_in_tile * 32..b * 512 + (r_in_tile + 1) * 32];
                                    for e in 0..32 {
                                        let v = if use_xform {
                                            row_f64[col_base + e] as f32
                                        } else {
                                            row_f32[col_base + e]
                                        };
                                        let q = (v * idr).round().clamp(-Q8_MAX, Q8_MAX) as i8;
                                        dst_r[e] = q as u8;
                                    }
                                }
                            }
                            UnifiedAuxOut::RowI32(aux) => {
                                let mut row_sum = 0i32;
                                for b in 0..n_blocks {
                                    let col_base = b * 32;
                                    let dst_r = &mut body
                                        [b * 512 + r_in_tile * 32..b * 512 + (r_in_tile + 1) * 32];
                                    for e in 0..32 {
                                        let v = if use_xform {
                                            row_f64[col_base + e] as f32
                                        } else {
                                            row_f32[col_base + e]
                                        };
                                        let q = (v * idr).round().clamp(-Q8_MAX, Q8_MAX) as i8;
                                        dst_r[e] = q as u8;
                                        row_sum += q as i32;
                                    }
                                }
                                let row_off = (local_t * 16 + r_in_tile) * 4;
                                aux[row_off..row_off + 4]
                                    .copy_from_slice(&row_sum.to_le_bytes());
                            }
                            UnifiedAuxOut::Group128I16 { buf, k_groups } => {
                                let kg = *k_groups;
                                let row_off = (local_t * 16 + r_in_tile) * kg * 2;
                                for g in 0..kg {
                                    let mut g_sum = 0i16;
                                    for sub in 0..4 {
                                        let b = g * 4 + sub;
                                        let col_base = b * 32;
                                        let dst_r = &mut body[b * 512 + r_in_tile * 32
                                            ..b * 512 + (r_in_tile + 1) * 32];
                                        for e in 0..32 {
                                            let v = if use_xform {
                                                row_f64[col_base + e] as f32
                                            } else {
                                                row_f32[col_base + e]
                                            };
                                            let q = (v * idr).round().clamp(-Q8_MAX, Q8_MAX) as i8;
                                            dst_r[e] = q as u8;
                                            g_sum += q as i16;
                                        }
                                    }
                                    let goff = row_off + g * 2;
                                    buf[goff..goff + 2].copy_from_slice(&g_sum.to_le_bytes());
                                }
                            }
                        }
                    }
                }
            }
        }));
        tile_base += count;
    }

    crate::kernels::global_thread_pool().execute_batch_scoped(tasks)
}

#[inline]
fn write_group128_super_tile(
    src: QuantSrc<'_>,
    n_tile: usize,
    k_group: usize,
    xform: GpuWeightTransform<'_>,
    dst_st: &mut [u8],
) {
    debug_assert_eq!(dst_st.len(), 2080);
    let (hdr_scales, body) = dst_st.split_at_mut(32);
    let col_base = k_group * 128;
    let use_xform = xform.gamma.is_some() || xform.hadamard_128 || xform.hadamard_2pass;
    let mut vals_f64 = [0.0f64; 128];
    let mut vals_f32 = [0.0f32; 128];
    for r_in_tile in 0..16 {
        let row = n_tile * 16 + r_in_tile;
        let mut amax = 0.0f32;
        src.read_block128_f32(row, k_group, &mut vals_f32);
        if use_xform {
            for i in 0..128 {
                vals_f64[i] = vals_f32[i] as f64;
            }
            if let Some(g) = xform.gamma {
                let g_sub = &g[col_base..col_base + 128];
                for i in 0..128 {
                    vals_f64[i] *= g_sub[i] as f64;
                }
            }
            if xform.hadamard_128 {
                fwht_128_f64_in_place(&mut vals_f64);
            }
            for i in 0..128 {
                let vf = vals_f64[i] as f32;
                vals_f32[i] = vf;
                let a = vf.abs();
                if a > amax {
                    amax = a;
                }
            }
        } else {
            for &v in &vals_f32 {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
        }
        if amax == 0.0 || !amax.is_finite() {
            hdr_scales[r_in_tile * 2] = 0;
            hdr_scales[r_in_tile * 2 + 1] = 0;
            for sub in 0..4 {
                let d_off = sub * 512 + r_in_tile * 32;
                body[d_off..d_off + 32].fill(0);
            }
        } else {
            let d = (amax / Q8_MAX).min(65504.0f32);
            let id = 1.0f32 / d;
            let d_bits = f32_to_f16(d);
            hdr_scales[r_in_tile * 2] = (d_bits & 0xFF) as u8;
            hdr_scales[r_in_tile * 2 + 1] = (d_bits >> 8) as u8;
            for sub in 0..4 {
                let d_off = sub * 512 + r_in_tile * 32;
                let dst_sub = &mut body[d_off..d_off + 32];
                for e in 0..32 {
                    let q = (vals_f32[sub * 32 + e] * id).round().clamp(-Q8_MAX, Q8_MAX) as i8;
                    dst_sub[e] = q as u8;
                }
            }
        }
    }
}

fn validate_group128_xform(in_dim: usize, xform: GpuWeightTransform<'_>) -> Result<(), crate::error::GeruError> {
    if xform.hadamard_2pass {
        return Err(crate::error::GeruError::Custom(
            "requant GpuTcI8Group128: hadamard_2pass is not supported for Group128".to_string(),
        ));
    }
    if let Some(g) = xform.gamma {
        if g.len() != in_dim {
            return Err(crate::error::GeruError::Custom(format!(
                "requant GpuTcI8Group128: gamma len {} != in_dim {}",
                g.len(),
                in_dim
            )));
        }
    }
    Ok(())
}

fn pack_gpu_tc_i8_group128_impl(
    src: QuantSrc<'_>,
    in_dim: usize,
    rows: usize,
    num_threads: usize,
    xform: GpuWeightTransform<'_>,
    out: &mut [u8],
) -> Result<(), crate::error::GeruError> {
    if in_dim % 128 != 0 || rows % 16 != 0 {
        return Err(crate::error::GeruError::Custom(format!(
            "requant GpuTcI8Group128: requires in_dim % 128 == 0 && rows % 16 == 0 (got [{}, {}])",
            in_dim, rows
        )));
    }
    validate_group128_xform(in_dim, xform)?;
    let out_len = gpu_tc_i8_group128_payload_len_checked(in_dim, rows).ok_or_else(|| {
        crate::error::GeruError::Custom("requant GpuTcI8Group128: output overflow".into())
    })?;
    if out.len() < out_len {
        return Err(crate::error::GeruError::Custom(format!(
            "requant GpuTcI8Group128: output slice {} B < expected {} B",
            out.len(),
            out_len
        )));
    }
    if rows == 0 || in_dim == 0 {
        return Ok(());
    }

    let n_tiles = rows / 16;
    let k_groups = in_dim / 128;
    let tile_stride = k_groups * 2080;
    let workers = num_threads.clamp(1, n_tiles);
    let tiles_per_worker = n_tiles.div_ceil(workers);
    let mut tasks: Vec<Box<dyn FnOnce() + Send + '_>> = Vec::with_capacity(workers);
    let mut tile_base = 0usize;
    let mut rest = &mut out[..out_len];

    while tile_base < n_tiles {
        let count = (n_tiles - tile_base).min(tiles_per_worker);
        let (chunk_out, next_rest) = rest.split_at_mut(count * tile_stride);
        rest = next_rest;
        let t0 = tile_base;
        tasks.push(Box::new(move || {
            for local_t in 0..count {
                let n_tile = t0 + local_t;
                let dst_tile = &mut chunk_out[local_t * tile_stride..(local_t + 1) * tile_stride];
                for k_g in 0..k_groups {
                    write_group128_super_tile(
                        src,
                        n_tile,
                        k_g,
                        xform,
                        &mut dst_tile[k_g * 2080..(k_g + 1) * 2080],
                    );
                }
            }
        }));
        tile_base += count;
    }

    crate::kernels::global_thread_pool().execute_batch_scoped(tasks)
}

fn pack_gpu_tc_i8_group128_twin_impl(
    gate_src: QuantSrc<'_>,
    up_src: QuantSrc<'_>,
    in_dim: usize,
    d_ffn: usize,
    num_threads: usize,
    xform: GpuWeightTransform<'_>,
    out: &mut [u8],
) -> Result<(), crate::error::GeruError> {
    if in_dim % 128 != 0 || d_ffn % 16 != 0 {
        return Err(crate::error::GeruError::Custom(format!(
            "requant FfnGateUpTwin: requires in_dim % 128 == 0 && d_ffn % 16 == 0 (got [{}, {}])",
            in_dim, d_ffn
        )));
    }
    validate_group128_xform(in_dim, xform)?;
    let out_len = gpu_tc_i8_group128_twin_payload_len_checked(in_dim, d_ffn).ok_or_else(|| {
        crate::error::GeruError::Custom("requant FfnGateUpTwin: output overflow".into())
    })?;
    if out.len() < out_len {
        return Err(crate::error::GeruError::Custom(format!(
            "requant FfnGateUpTwin: output slice {} B < expected {} B",
            out.len(),
            out_len
        )));
    }
    if d_ffn == 0 || in_dim == 0 {
        return Ok(());
    }

    let n_tiles = d_ffn / 16;
    let k_groups = in_dim / 128;
    let twin_tile_stride = k_groups * 4160;
    let workers = num_threads.clamp(1, n_tiles);
    let tiles_per_worker = n_tiles.div_ceil(workers);
    let mut tasks: Vec<Box<dyn FnOnce() + Send + '_>> = Vec::with_capacity(workers);
    let mut tile_base = 0usize;
    let mut rest = &mut out[..out_len];

    while tile_base < n_tiles {
        let count = (n_tiles - tile_base).min(tiles_per_worker);
        let (chunk_out, next_rest) = rest.split_at_mut(count * twin_tile_stride);
        rest = next_rest;
        let t0 = tile_base;
        tasks.push(Box::new(move || {
            for local_t in 0..count {
                let n_tile = t0 + local_t;
                let dst_tile = &mut chunk_out
                    [local_t * twin_tile_stride..(local_t + 1) * twin_tile_stride];
                for k_g in 0..k_groups {
                    let twin_st = &mut dst_tile[k_g * 4160..(k_g + 1) * 4160];
                    let (dst_gate, dst_up) = twin_st.split_at_mut(2080);
                    write_group128_super_tile(gate_src, n_tile, k_g, xform, dst_gate);
                    write_group128_super_tile(up_src, n_tile, k_g, xform, dst_up);
                }
            }
        }));
        tile_base += count;
    }

    crate::kernels::global_thread_pool().execute_batch_scoped(tasks)
}

/// Parallel `GpuRepackSrcKind` (`F16` | `BF16` | `F32` | `Q8_0` | `Rowq8` | `Blockq8`) -> `GpuTcI8Row`.
pub fn requant_slice_to_gpu_tc_i8_row_into(
    bytes: &[u8],
    kind: GpuRepackSrcKind,
    in_dim: usize,
    rows: usize,
    num_threads: usize,
    xform: GpuWeightTransform<'_>,
    out: &mut [u8],
) -> Result<(), crate::error::GeruError> {
    let src = QuantSrc::from_kind(kind, bytes, in_dim, rows)?;
    pack_gpu_tc_i8_row_impl(src, in_dim, rows, num_threads, xform, out, None)
}

/// Parallel `GpuRepackSrcKind` -> `UnifiedI8Row` (`10`): `[0..panel_len)` bit-identical to
/// `GpuTcI8Row`, followed by LE `[i32; out_dim]` per-row weight sums.
pub fn requant_slice_to_unified_i8_row_into(
    bytes: &[u8],
    kind: GpuRepackSrcKind,
    in_dim: usize,
    out_dim: usize,
    num_threads: usize,
    xform: GpuWeightTransform<'_>,
    out: &mut [u8],
) -> Result<(), crate::error::GeruError> {
    let src = QuantSrc::from_kind(kind, bytes, in_dim, out_dim)?;
    pack_gpu_tc_i8_row_impl(src, in_dim, out_dim, num_threads, xform, out, Some(false))
}

/// Parallel `GpuRepackSrcKind` -> `UnifiedI8RowG128Aux` (`11`): `[0..panel_len)` bit-identical to
/// `GpuTcI8Row`, followed by LE `[i16; out_dim * (in_dim / 128)]` row-major per-group128 weight sums.
pub fn requant_slice_to_unified_i8_row_g128_aux_into(
    bytes: &[u8],
    kind: GpuRepackSrcKind,
    in_dim: usize,
    out_dim: usize,
    num_threads: usize,
    xform: GpuWeightTransform<'_>,
    out: &mut [u8],
) -> Result<(), crate::error::GeruError> {
    let src = QuantSrc::from_kind(kind, bytes, in_dim, out_dim)?;
    pack_gpu_tc_i8_row_impl(src, in_dim, out_dim, num_threads, xform, out, Some(true))
}

/// Parallel `GpuRepackSrcKind` -> `GpuTcI8Group128`.
pub fn requant_slice_to_gpu_tc_i8_group128_into(
    bytes: &[u8],
    kind: GpuRepackSrcKind,
    in_dim: usize,
    rows: usize,
    num_threads: usize,
    xform: GpuWeightTransform<'_>,
    out: &mut [u8],
) -> Result<(), crate::error::GeruError> {
    let src = QuantSrc::from_kind(kind, bytes, in_dim, rows)?;
    pack_gpu_tc_i8_group128_impl(src, in_dim, rows, num_threads, xform, out)
}

/// Parallel `GpuRepackSrcKind` -> `FfnGateUpTwin` (`GpuTcI8Group128`).
pub fn requant_slices_to_gpu_tc_i8_group128_twin_into(
    gate_bytes: &[u8],
    gate_kind: GpuRepackSrcKind,
    up_bytes: &[u8],
    up_kind: GpuRepackSrcKind,
    in_dim: usize,
    d_ffn: usize,
    num_threads: usize,
    xform: GpuWeightTransform<'_>,
    out: &mut [u8],
) -> Result<(), crate::error::GeruError> {
    let gate_src = QuantSrc::from_kind(gate_kind, gate_bytes, in_dim, d_ffn)?;
    let up_src = QuantSrc::from_kind(up_kind, up_bytes, in_dim, d_ffn)?;
    pack_gpu_tc_i8_group128_twin_impl(gate_src, up_src, in_dim, d_ffn, num_threads, xform, out)
}

/// Parallel 16-bit (`F16` | `BF16`) -> `GpuTcI8Row` (`64 B` inline `[f32; 16]` + `K/32 x [16x32] i8`) packer.
pub fn requant_16bit_tensor_to_gpu_tc_i8_row_into(
    bytes: &[u8],
    src_ty: GgmlType,
    in_dim: usize,
    rows: usize,
    num_threads: usize,
    out: &mut [u8],
) -> Result<(), crate::error::GeruError> {
    let src = QuantSrc::from_ggml_type(src_ty, bytes, in_dim, rows)?;
    pack_gpu_tc_i8_row_impl(
        src,
        in_dim,
        rows,
        num_threads,
        GpuWeightTransform::default(),
        out,
        None,
    )
}

/// Parallel `16-bit`/`F32`/`Q8_0` -> `GpuTcI8Row` packer with optional offline `gamma` + `H_128` equivalence transform.
pub fn requant_tensor_to_gpu_tc_i8_row_transformed_into(
    bytes: &[u8],
    src_ty: GgmlType,
    in_dim: usize,
    rows: usize,
    num_threads: usize,
    xform: GpuWeightTransform<'_>,
    out: &mut [u8],
) -> Result<(), crate::error::GeruError> {
    let src = QuantSrc::from_ggml_type(src_ty, bytes, in_dim, rows)?;
    pack_gpu_tc_i8_row_impl(src, in_dim, rows, num_threads, xform, out, None)
}

/// Parallel `F32` -> `GpuTcI8Row` packer.
pub fn requant_f32_tensor_to_gpu_tc_i8_row_into(
    bytes: &[u8],
    in_dim: usize,
    rows: usize,
    num_threads: usize,
    out: &mut [u8],
) -> Result<(), crate::error::GeruError> {
    requant_tensor_to_gpu_tc_i8_row_transformed_into(
        bytes,
        GgmlType::F32,
        in_dim,
        rows,
        num_threads,
        GpuWeightTransform::default(),
        out,
    )
}

/// Parallel 16-bit (`F16` | `BF16`) -> `GpuTcI8Group128` (`2080 B` super-tile) packer.
pub fn requant_16bit_tensor_to_gpu_tc_i8_group128_into(
    bytes: &[u8],
    src_ty: GgmlType,
    in_dim: usize,
    rows: usize,
    num_threads: usize,
    out: &mut [u8],
) -> Result<(), crate::error::GeruError> {
    let src = QuantSrc::from_ggml_type(src_ty, bytes, in_dim, rows)?;
    pack_gpu_tc_i8_group128_impl(
        src,
        in_dim,
        rows,
        num_threads,
        GpuWeightTransform::default(),
        out,
    )
}

/// Parallel `16-bit`/`F32`/`Q8_0` -> `GpuTcI8Group128` packer with optional offline `gamma` + `H_128` transform.
pub fn requant_tensor_to_gpu_tc_i8_group128_transformed_into(
    bytes: &[u8],
    src_ty: GgmlType,
    in_dim: usize,
    rows: usize,
    num_threads: usize,
    xform: GpuWeightTransform<'_>,
    out: &mut [u8],
) -> Result<(), crate::error::GeruError> {
    let src = QuantSrc::from_ggml_type(src_ty, bytes, in_dim, rows)?;
    pack_gpu_tc_i8_group128_impl(src, in_dim, rows, num_threads, xform, out)
}

/// Parallel `F32` -> `GpuTcI8Group128` (`2080 B` super-tile) packer.
pub fn requant_f32_tensor_to_gpu_tc_i8_group128_into(
    bytes: &[u8],
    in_dim: usize,
    rows: usize,
    num_threads: usize,
    out: &mut [u8],
) -> Result<(), crate::error::GeruError> {
    requant_tensor_to_gpu_tc_i8_group128_transformed_into(
        bytes,
        GgmlType::F32,
        in_dim,
        rows,
        num_threads,
        GpuWeightTransform::default(),
        out,
    )
}

/// Parallel 16-bit/32-bit (`F16` | `BF16` | `F32` | `Q8_0`) fused Gate+Up twin -> `FfnGateUpTwin` (`GpuTcI8Group128`) packer.
pub fn requant_16bit_tensors_to_gpu_tc_i8_group128_twin_into(
    gate_bytes: &[u8],
    gate_ty: GgmlType,
    up_bytes: &[u8],
    up_ty: GgmlType,
    in_dim: usize,
    d_ffn: usize,
    num_threads: usize,
    out: &mut [u8],
) -> Result<(), crate::error::GeruError> {
    let gate_src = QuantSrc::from_ggml_type(gate_ty, gate_bytes, in_dim, d_ffn)?;
    let up_src = QuantSrc::from_ggml_type(up_ty, up_bytes, in_dim, d_ffn)?;
    pack_gpu_tc_i8_group128_twin_impl(
        gate_src,
        up_src,
        in_dim,
        d_ffn,
        num_threads,
        GpuWeightTransform::default(),
        out,
    )
}

/// Parallel `16-bit`/`F32`/`Q8_0` fused Gate+Up twin packer with optional offline `gamma` + `H_128` transform.
pub fn requant_tensors_to_gpu_tc_i8_group128_twin_transformed_into(
    gate_bytes: &[u8],
    gate_ty: GgmlType,
    up_bytes: &[u8],
    up_ty: GgmlType,
    in_dim: usize,
    d_ffn: usize,
    num_threads: usize,
    xform: GpuWeightTransform<'_>,
    out: &mut [u8],
) -> Result<(), crate::error::GeruError> {
    let gate_src = QuantSrc::from_ggml_type(gate_ty, gate_bytes, in_dim, d_ffn)?;
    let up_src = QuantSrc::from_ggml_type(up_ty, up_bytes, in_dim, d_ffn)?;
    pack_gpu_tc_i8_group128_twin_impl(gate_src, up_src, in_dim, d_ffn, num_threads, xform, out)
}

fn repack_gpu_tc_i8_row_to_cpu_rowq8(
    payload: &[u8],
    in_dim: usize,
    out_dim: usize,
    inverse_hadamard_128: bool,
) -> Result<Arc<crate::kernels::Rowq8PairWeights>, crate::error::GeruError> {
    let expected = gpu_tc_i8_row_payload_len_checked(in_dim, out_dim).ok_or_else(|| {
        crate::error::GeruError::Custom(format!(
            "GpuTcI8Row CPU repack invalid dims [{}, {}]",
            in_dim, out_dim
        ))
    })?;
    if payload.len() < expected {
        return Err(crate::error::GeruError::Custom(format!(
            "GpuTcI8Row CPU repack slice {} B < expected {} B",
            payload.len(),
            expected
        )));
    }
    if inverse_hadamard_128 && in_dim % 128 != 0 {
        return Err(crate::error::GeruError::Custom(format!(
            "GpuTcI8Row CPU inverse Hadamard requires in_dim % 128 == 0 (got {})",
            in_dim
        )));
    }
    let n_blocks = in_dim / 32;
    let n_tiles = out_dim / 16;
    let tile_stride = 64 + 16 * in_dim;
    let panel_len = out_dim * n_blocks * crate::kernels::ROWQ8_PANEL_REC_BYTES;
    let mut panel_buf = vec![0u8; panel_len];
    let mut scales_vec = vec![0.0f32; out_dim];
    let mut row_f64 = if inverse_hadamard_128 {
        vec![0.0f64; in_dim]
    } else {
        Vec::new()
    };

    for t in 0..n_tiles {
        let src_tile = &payload[t * tile_stride..(t + 1) * tile_stride];
        for r in 0..16 {
            let o = r * 4;
            scales_vec[t * 16 + r] =
                f32::from_le_bytes([src_tile[o], src_tile[o + 1], src_tile[o + 2], src_tile[o + 3]]);
        }
        let body = &src_tile[64..];
        for sub_t in 0..4 {
            let tet = t * 4 + sub_t;
            for lane in 0..4 {
                let r_in_tile = sub_t * 4 + lane;
                if inverse_hadamard_128 {
                    let row_idx = t * 16 + r_in_tile;
                    let sa = scales_vec[row_idx] as f64;
                    for b in 0..n_blocks {
                        let src_k = &body[b * 512..(b + 1) * 512];
                        let src_r = &src_k[r_in_tile * 32..(r_in_tile + 1) * 32];
                        for e in 0..32 {
                            row_f64[b * 32 + e] = ((src_r[e] as i8) as f64) * sa;
                        }
                    }
                    transform_row_gamma_hadamard_f64(&mut row_f64, None, true);
                    let mut amax = 0.0f32;
                    for &v in &row_f64 {
                        let a = (v as f32).abs();
                        if a > amax {
                            amax = a;
                        }
                    }
                    let dr = amax / Q8_MAX;
                    let dr_clean = if dr.is_finite() { dr } else { 0.0f32 };
                    scales_vec[row_idx] = dr_clean;
                    let idr = if dr_clean > 0.0 { 1.0f32 / dr_clean } else { 0.0f32 };
                    for b in 0..n_blocks {
                        let dst_tet =
                            (tet * n_blocks + b) * crate::kernels::ROWQ8_PANEL_LANE_STEP_BYTES;
                        let dst_r = &mut panel_buf[dst_tet + lane * 32..dst_tet + (lane + 1) * 32];
                        for e in 0..32 {
                            let q = ((row_f64[b * 32 + e] as f32) * idr)
                                .round()
                                .clamp(-Q8_MAX, Q8_MAX) as i8;
                            dst_r[e] = (q as u8) ^ 0x80;
                        }
                    }
                } else {
                    for b in 0..n_blocks {
                        let src_k = &body[b * 512..(b + 1) * 512];
                        let dst_tet =
                            (tet * n_blocks + b) * crate::kernels::ROWQ8_PANEL_LANE_STEP_BYTES;
                        let src_r = &src_k[r_in_tile * 32..(r_in_tile + 1) * 32];
                        let dst_r = &mut panel_buf[dst_tet + lane * 32..dst_tet + (lane + 1) * 32];
                        for e in 0..32 {
                            dst_r[e] = src_r[e] ^ 0x80;
                        }
                    }
                }
            }
        }
    }

    let ram = Arc::new(panel_buf);
    let tetrad_panel = crate::kernels::Rowq8TetradPanel::RamSlice {
        ram,
        start: 0,
        len: panel_len,
    };
    Ok(Arc::new(crate::kernels::Rowq8PairWeights {
        in_dim,
        out_dim,
        bytes: crate::kernels::Rowq8Bytes::from_ram(Vec::new()),
        row_scales: crate::kernels::Rowq8Scales::from_owned(scales_vec),
        format: crate::kernels::CanonicalFormat::U8128,
        tetrad_panel: Some(tetrad_panel),
    }))
}

#[inline]
fn decode_super_tile_to_blockq8(
    st: &[u8],
    n_tile: usize,
    k_group: usize,
    n_blocks: usize,
    inverse_hadamard_128: bool,
    panel_buf: &mut [u8],
    scales_buf: &mut [u8],
) {
    let hdr = &st[0..32];
    let body = &st[32..2080];
    if inverse_hadamard_128 {
        let mut buf = [0.0f64; 128];
        for sub_t in 0..4 {
            let tet = n_tile * 4 + sub_t;
            for lane in 0..4 {
                let r_in_tile = sub_t * 4 + lane;
                let u_d = u16::from_le_bytes([hdr[r_in_tile * 2], hdr[r_in_tile * 2 + 1]]);
                let d = f16_to_f32(u_d) as f64;
                for sub in 0..4 {
                    let src_r = &body[sub * 512 + r_in_tile * 32..sub * 512 + (r_in_tile + 1) * 32];
                    for e in 0..32 {
                        buf[sub * 32 + e] = ((src_r[e] as i8) as f64) * d;
                    }
                }
                fwht_128_f64_in_place(&mut buf);
                for sub in 0..4 {
                    let b = k_group * 4 + sub;
                    let dst_p_tet =
                        (tet * n_blocks + b) * crate::kernels::ROWQ8_PANEL_LANE_STEP_BYTES;
                    let dst_s_tet =
                        (tet * n_blocks + b) * crate::kernels::BLOCKQ8_SCALES_STEP_BYTES;
                    let mut amax = 0.0f32;
                    for e in 0..32 {
                        let a = (buf[sub * 32 + e] as f32).abs();
                        if a > amax {
                            amax = a;
                        }
                    }
                    if amax == 0.0 || !amax.is_finite() {
                        scales_buf[dst_s_tet + lane * 2] = 0;
                        scales_buf[dst_s_tet + lane * 2 + 1] = 0;
                        let dst_r =
                            &mut panel_buf[dst_p_tet + lane * 32..dst_p_tet + (lane + 1) * 32];
                        dst_r.fill(0x80);
                    } else {
                        let d_new = amax / Q8_MAX;
                        let d_bits = f32_to_f16(d_new);
                        scales_buf[dst_s_tet + lane * 2] = (d_bits & 0xFF) as u8;
                        scales_buf[dst_s_tet + lane * 2 + 1] = (d_bits >> 8) as u8;
                        let id = 1.0f32 / f16_to_f32(d_bits);
                        let dst_r =
                            &mut panel_buf[dst_p_tet + lane * 32..dst_p_tet + (lane + 1) * 32];
                        for e in 0..32 {
                            let q = ((buf[sub * 32 + e] as f32) * id)
                                .round()
                                .clamp(-Q8_MAX, Q8_MAX) as i8;
                            dst_r[e] = (q as u8) ^ 0x80;
                        }
                    }
                }
            }
        }
        return;
    }

    for sub in 0..4 {
        let b = k_group * 4 + sub;
        let src_k = &body[sub * 512..(sub + 1) * 512];
        for sub_t in 0..4 {
            let tet = n_tile * 4 + sub_t;
            let dst_p_tet =
                (tet * n_blocks + b) * crate::kernels::ROWQ8_PANEL_LANE_STEP_BYTES;
            let dst_s_tet =
                (tet * n_blocks + b) * crate::kernels::BLOCKQ8_SCALES_STEP_BYTES;
            for lane in 0..4 {
                let r_in_tile = sub_t * 4 + lane;
                scales_buf[dst_s_tet + lane * 2] = hdr[r_in_tile * 2];
                scales_buf[dst_s_tet + lane * 2 + 1] = hdr[r_in_tile * 2 + 1];
                let src_r = &src_k[r_in_tile * 32..(r_in_tile + 1) * 32];
                let dst_r = &mut panel_buf[dst_p_tet + lane * 32..dst_p_tet + (lane + 1) * 32];
                for e in 0..32 {
                    dst_r[e] = src_r[e] ^ 0x80;
                }
            }
        }
    }
}

fn repack_gpu_tc_i8_group128_to_cpu_blockq8(
    payload: &[u8],
    in_dim: usize,
    out_dim: usize,
    inverse_hadamard_128: bool,
) -> Result<Arc<crate::kernels::Blockq8PanelWeights>, crate::error::GeruError> {
    let expected = gpu_tc_i8_group128_payload_len_checked(in_dim, out_dim).ok_or_else(|| {
        crate::error::GeruError::Custom(format!(
            "GpuTcI8Group128 CPU repack invalid dims [{}, {}]",
            in_dim, out_dim
        ))
    })?;
    if payload.len() < expected {
        return Err(crate::error::GeruError::Custom(format!(
            "GpuTcI8Group128 CPU repack slice {} B < expected {} B",
            payload.len(),
            expected
        )));
    }
    let n_tiles = out_dim / 16;
    let k_groups = in_dim / 128;
    let n_blocks = in_dim / 32;
    let panel_len = out_dim * n_blocks * crate::kernels::ROWQ8_PANEL_REC_BYTES;
    let scales_len = out_dim * n_blocks * 2;
    let mut buf = vec![0u8; panel_len + scales_len];
    let (panel_buf, scales_buf) = buf.split_at_mut(panel_len);
    for t in 0..n_tiles {
        for kg in 0..k_groups {
            let off = (t * k_groups + kg) * 2080;
            decode_super_tile_to_blockq8(
                &payload[off..off + 2080],
                t,
                kg,
                n_blocks,
                inverse_hadamard_128,
                panel_buf,
                scales_buf,
            );
        }
    }
    let ram = Arc::new(buf);
    Ok(Arc::new(crate::kernels::Blockq8PanelWeights {
        in_dim,
        out_dim,
        tetrad_panel: crate::kernels::Rowq8TetradPanel::RamSlice {
            ram: Arc::clone(&ram),
            start: 0,
            len: panel_len,
        },
        block_scales: crate::kernels::Rowq8TetradPanel::RamSlice {
            ram,
            start: panel_len,
            len: scales_len,
        },
    }))
}

fn repack_gpu_tc_i8_group128_twin_to_cpu_blockq8(
    payload: &[u8],
    in_dim: usize,
    double_ffn: usize,
    inverse_hadamard_128: bool,
) -> Result<
    (
        Arc<crate::kernels::Blockq8PanelWeights>,
        Arc<crate::kernels::Blockq8PanelWeights>,
    ),
    crate::error::GeruError,
> {
    if double_ffn % 32 != 0 {
        return Err(crate::error::GeruError::Custom(format!(
            "FfnGateUpTwin CPU repack requires even 16-row d_ffn, got 2*d_ffn={}",
            double_ffn
        )));
    }
    let d_ffn = double_ffn / 2;
    let expected = gpu_tc_i8_group128_twin_payload_len_checked(in_dim, d_ffn).ok_or_else(|| {
        crate::error::GeruError::Custom(format!(
            "FfnGateUpTwin CPU repack invalid dims [{}, {}]",
            in_dim, d_ffn
        ))
    })?;
    if payload.len() < expected {
        return Err(crate::error::GeruError::Custom(format!(
            "FfnGateUpTwin CPU repack slice {} B < expected {} B",
            payload.len(),
            expected
        )));
    }
    let n_tiles = d_ffn / 16;
    let k_groups = in_dim / 128;
    let n_blocks = in_dim / 32;
    let panel_len = d_ffn * n_blocks * crate::kernels::ROWQ8_PANEL_REC_BYTES;
    let scales_len = d_ffn * n_blocks * 2;
    let mut gate_buf = vec![0u8; panel_len + scales_len];
    let mut up_buf = vec![0u8; panel_len + scales_len];
    let (gate_panel, gate_scales) = gate_buf.split_at_mut(panel_len);
    let (up_panel, up_scales) = up_buf.split_at_mut(panel_len);

    for t in 0..n_tiles {
        for kg in 0..k_groups {
            let off = (t * k_groups + kg) * 4160;
            decode_super_tile_to_blockq8(
                &payload[off..off + 2080],
                t,
                kg,
                n_blocks,
                inverse_hadamard_128,
                gate_panel,
                gate_scales,
            );
            decode_super_tile_to_blockq8(
                &payload[off + 2080..off + 4160],
                t,
                kg,
                n_blocks,
                inverse_hadamard_128,
                up_panel,
                up_scales,
            );
        }
    }

    let gate_ram = Arc::new(gate_buf);
    let up_ram = Arc::new(up_buf);
    let gate_w = Arc::new(crate::kernels::Blockq8PanelWeights {
        in_dim,
        out_dim: d_ffn,
        tetrad_panel: crate::kernels::Rowq8TetradPanel::RamSlice {
            ram: Arc::clone(&gate_ram),
            start: 0,
            len: panel_len,
        },
        block_scales: crate::kernels::Rowq8TetradPanel::RamSlice {
            ram: gate_ram,
            start: panel_len,
            len: scales_len,
        },
    });
    let up_w = Arc::new(crate::kernels::Blockq8PanelWeights {
        in_dim,
        out_dim: d_ffn,
        tetrad_panel: crate::kernels::Rowq8TetradPanel::RamSlice {
            ram: Arc::clone(&up_ram),
            start: 0,
            len: panel_len,
        },
        block_scales: crate::kernels::Rowq8TetradPanel::RamSlice {
            ram: up_ram,
            start: panel_len,
            len: scales_len,
        },
    });
    Ok((gate_w, up_w))
}

fn is_gate_or_up_name(name: &str) -> bool {
    name.contains("ffn_gate")
        || name.contains("ffn_up")
        || name.contains("feed_forward.w1")
        || name.contains("feed_forward.w3")
        || name.contains("gate_proj")
        || name.contains("up_proj")
}

/// True when `desc` is one of the 5 Rowq8-target GEMM tensors (`attn_q`, `attn_k`,
/// `attn_v`, `attn_output`, `ffn_down`) eligible to be persisted directly as a
/// 128-byte Rowq8 tetrad panel + `row_scales` inside `<model>.geru`.
fn is_rowq8_panel_target(desc: &TensorDesc) -> bool {
    !is_gate_or_up_name(&desc.name)
        && desc.dims.len() == 2
        && desc.dims[0] % 32 == 0
        && desc.dims[0] > 0
        && desc.dims[1] % 4 == 0
        && desc.dims[1] > 0
        && desc.byte_len >= (1 << 20)
        && crate::geru_env::rowq8_enabled()
}

/// True when `desc` is an `ffn_gate` or `ffn_up` tensor eligible to be persisted
/// as a 128-byte pre-biased `Blockq8` tetrad panel + `[u16; 4]` `f16` block-scale stream
/// inside `<model>.geru` (exact per-32-element `Q8_0` `f16` scales).
fn is_blockq8_panel_target(desc: &TensorDesc) -> bool {
    is_gate_or_up_name(&desc.name)
        && desc.dims.len() == 2
        && desc.dims[0] % 32 == 0
        && desc.dims[0] > 0
        && desc.dims[1] % 4 == 0
        && desc.dims[1] > 0
        && desc.byte_len >= (1 << 20)
        && crate::geru_env::rowq8_enabled()
}

fn expected_scale_layout_for(desc: &TensorDesc) -> Option<(RequantScaleKind, usize, usize, usize)> {
    if desc.dims.len() < 2 {
        return None;
    }
    let in_dim = usize::try_from(desc.dims[0]).ok()?;
    let rows = usize::try_from(desc.dims[1]).ok()?;
    if in_dim == 0 || rows == 0 || in_dim % 32 != 0 {
        return None;
    }
    let n_blocks = in_dim / 32;
    if is_rowq8_panel_target(desc) {
        let panel_len = rows
            .checked_mul(n_blocks)?
            .checked_mul(crate::kernels::ROWQ8_PANEL_REC_BYTES)?;
        let scales_len = rows.checked_mul(4)?;
        let total = panel_len.checked_add(scales_len)?;
        Some((RequantScaleKind::Rowq8F32, total, panel_len, scales_len))
    } else if is_blockq8_panel_target(desc) {
        let panel_len = rows
            .checked_mul(n_blocks)?
            .checked_mul(crate::kernels::ROWQ8_PANEL_REC_BYTES)?;
        let scales_len = rows.checked_mul(n_blocks)?.checked_mul(2)?;
        let total = panel_len.checked_add(scales_len)?;
        Some((RequantScaleKind::Blockq8F16, total, panel_len, scales_len))
    } else {
        let total = q8_0_payload_len_checked(in_dim, rows)?;
        Some((RequantScaleKind::Q8_0Blocks, total, 0, total))
    }
}

fn expected_payload_len_for(desc: &TensorDesc) -> Option<usize> {
    expected_scale_layout_for(desc).map(|(_, total, _, _)| total)
}

/// Quantizes ONE 32-element F16 block into the 34-byte Q8_0 block layout
/// (2-byte f16 scale LE + 32 i8). Byte-faithful to the canonical GGUF
/// `quantize_row_q8_0_ref` (llama.cpp ggml-quants.c): `d = amax / 127` in
/// f32, `qs = roundf(x * (1.0f/d))` computed against the FULL f32 scale
/// (not its f16-decoded value) -- a reciprocal multiply over a direct divide
/// changes 1-ulp tie decisions on ~20% of blocks and measurably degrades the
/// cross-engine cosine gate (measured 0.99626 reciprocal-vs 0.99808 on the
/// 4B embedding model). No clamp: `x = +/-amax` maps to exactly `roundf(127.00...)` = +/-127.
#[inline]
pub fn quantize_f16_block_to_q8_0(src_u16: &[u16; 32], dst34: &mut [u8; 34]) {
    crate::kernels::quantize_f16_u16_block_to_q8_0(src_u16, dst34);
}

/// BF16 variant of [`quantize_f16_block_to_q8_0`]: identical canonical
/// protocol (`d = amax / 127` full-f32, `roundf(x * 1/d)`, clamp ±127). The
/// only difference is the decode -- BF16 -> f32 is EXACT (the stored 16-bit
/// pattern is the top half of the f32 word, mantissa zero-filled), so the
/// encode decisions run on exact source values and bf16's full exponent
/// range lives through into the scale computation. No bf16->f16
/// pre-conversion is applied anywhere (an f16 reknit would lose exponent
/// range headroom that the direct quantize never spends).
#[inline]
pub fn quantize_bf16_block_to_q8_0(src_u16: &[u16; 32], dst34: &mut [u8; 34]) {
    let mut amax = 0.0f32;
    let mut vals = [0f32; 32];
    for (i, &h) in src_u16.iter().enumerate() {
        let v = crate::quant::bf16_to_f32(h);
        vals[i] = v;
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }

    if amax == 0.0f32 {
        // All-zero block: d = 0, qs = 0 (decode is exact).
        *dst34 = [0u8; 34];
        return;
    }

    let d = amax / Q8_MAX;
    let id = 1.0f32 / d;
    let d_bits = f32_to_f16(d);

    dst34[0] = (d_bits & 0xFF) as u8;
    dst34[1] = (d_bits >> 8) as u8;

    for i in 0..32 {
        let q = (vals[i] * id).round();
        let q = q.clamp(-Q8_MAX, Q8_MAX) as i8;
        dst34[2 + i] = q as u8;
    }
}

/// F32 variant of [`quantize_f16_block_to_q8_0`]: quantizes 32 IEEE-754 `f32` elements
/// directly into canonical 34-byte `Q8_0` (`f16` RTNE scale + `32 x i8`).
#[inline]
pub fn quantize_f32_block_to_q8_0(vals: &[f32; 32], dst34: &mut [u8; 34]) {
    let mut amax = 0.0f32;
    for &v in vals {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0f32 || !amax.is_finite() {
        *dst34 = [0u8; 34];
        return;
    }
    let d = amax / Q8_MAX;
    let id = 1.0f32 / d;
    let d_bits = f32_to_f16(d);
    dst34[0] = (d_bits & 0xFF) as u8;
    dst34[1] = (d_bits >> 8) as u8;
    for i in 0..32 {
        let q = (vals[i] * id).round();
        let q = q.clamp(-Q8_MAX, Q8_MAX) as i8;
        dst34[2 + i] = q as u8;
    }
}

/// Fused 32-bit `F32` -> 128-byte pre-biased `Rowq8` tetrad panel + `f32` `row_scales` packer.
pub fn requant_f32_tensor_to_rowq8_panel_into(
    bytes: &[u8],
    in_dim: usize,
    rows: usize,
    num_threads: usize,
    out: &mut [u8],
) -> Result<(), crate::error::GeruError> {
    if in_dim % 32 != 0 || rows % 4 != 0 {
        return Err(crate::error::GeruError::Custom(format!(
            "requant f32 rowq8: requires in_dim % 32 == 0 && rows % 4 == 0 (got [{}, {}])",
            in_dim, rows
        )));
    }
    let expected_src_bytes = rows
        .checked_mul(in_dim)
        .and_then(|e| e.checked_mul(4))
        .ok_or_else(|| {
            crate::error::GeruError::Custom("requant f32 rowq8: source byte overflow".into())
        })?;
    if bytes.len() < expected_src_bytes {
        return Err(crate::error::GeruError::Custom(format!(
            "requant f32 rowq8: tensor slice {} B < expected {} B",
            bytes.len(),
            expected_src_bytes
        )));
    }
    let n_blocks = in_dim / 32;
    let panel_len = rows
        .checked_mul(n_blocks)
        .and_then(|v| v.checked_mul(crate::kernels::ROWQ8_PANEL_REC_BYTES))
        .ok_or_else(|| {
            crate::error::GeruError::Custom("requant f32 rowq8: panel_len overflow".into())
        })?;
    let out_len = rowq8_payload_len_checked(in_dim, rows).ok_or_else(|| {
        crate::error::GeruError::Custom("requant f32 rowq8: payload_len overflow".into())
    })?;
    if out.len() < out_len {
        return Err(crate::error::GeruError::Custom(format!(
            "requant f32 rowq8: output {} B < expected {} B",
            out.len(),
            out_len
        )));
    }
    if rows == 0 || in_dim == 0 {
        return Ok(());
    }
    let tetrads = rows / 4;
    let chunk_tetrads = tetrads.div_ceil(num_threads.max(1));
    let panel_addr = out.as_mut_ptr() as usize;
    let scales_addr = panel_addr + panel_len;
    let mut tasks: Vec<Box<dyn FnOnce() + Send>> = Vec::new();
    let mut t0 = 0usize;
    while t0 < tetrads {
        let t1 = (t0 + chunk_tetrads).min(tetrads);
        let src_base = bytes;
        tasks.push(Box::new(move || {
            for t in t0..t1 {
                let dst_tet = (t * n_blocks) * crate::kernels::ROWQ8_PANEL_LANE_STEP_BYTES;
                for lane in 0..4 {
                    let r = t * 4 + lane;
                    let src = &src_base[(r * in_dim) * 4..((r + 1) * in_dim) * 4];
                    let mut amax_row = 0.0f32;
                    for chunk in src.chunks_exact(4) {
                        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]).abs();
                        if v > amax_row {
                            amax_row = v;
                        }
                    }
                    let dr = amax_row / 127.0;
                    let dr_clean = if dr.is_finite() { dr } else { 0.0 };
                    // SAFETY: disjoint 4-byte scale slot per row `r`.
                    let scale_dst = unsafe {
                        std::slice::from_raw_parts_mut((scales_addr + r * 4) as *mut u8, 4)
                    };
                    scale_dst.copy_from_slice(&dr_clean.to_le_bytes());

                    let dst_lane_base =
                        panel_addr + dst_tet + lane * crate::kernels::ROWQ8_PANEL_REC_BYTES;
                    if dr_clean == 0.0 {
                        for b in 0..n_blocks {
                            // SAFETY: disjoint 32-byte lane record inside `panel`.
                            let dstrec = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (dst_lane_base + b * crate::kernels::ROWQ8_PANEL_LANE_STEP_BYTES)
                                        as *mut u8,
                                    crate::kernels::ROWQ8_PANEL_REC_BYTES,
                                )
                            };
                            dstrec.fill(128);
                        }
                    } else {
                        let idr = 1.0 / dr_clean;
                        let mut blk32 = [0u8; 32];
                        for b in 0..n_blocks {
                            let s = &src[b * 128..(b + 1) * 128];
                            for e in 0..32 {
                                let v = f32::from_le_bytes([
                                    s[e * 4],
                                    s[e * 4 + 1],
                                    s[e * 4 + 2],
                                    s[e * 4 + 3],
                                ]);
                                let qi = (v * idr).round() as i32;
                                blk32[e] = (qi.clamp(-127, 127) + 128) as u8;
                            }
                            // SAFETY: disjoint 32-byte lane record inside `panel`.
                            let dstrec = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (dst_lane_base + b * crate::kernels::ROWQ8_PANEL_LANE_STEP_BYTES)
                                        as *mut u8,
                                    crate::kernels::ROWQ8_PANEL_REC_BYTES,
                                )
                            };
                            dstrec.copy_from_slice(&blk32);
                        }
                    }
                }
            }
        }));
        t0 = t1;
    }
    crate::kernels::global_thread_pool().execute_batch_scoped(tasks)?;
    Ok(())
}

/// Fused 32-bit `F32` -> 128-byte pre-biased `Blockq8` tetrad panel + `[u16; 4]` `f16` block scales packer.
pub fn requant_f32_tensor_to_blockq8_panel_into(
    bytes: &[u8],
    in_dim: usize,
    rows: usize,
    num_threads: usize,
    out: &mut [u8],
) -> Result<(), crate::error::GeruError> {
    if in_dim % 32 != 0 || rows % 4 != 0 {
        return Err(crate::error::GeruError::Custom(format!(
            "requant f32 blockq8: requires in_dim % 32 == 0 && rows % 4 == 0 (got [{}, {}])",
            in_dim, rows
        )));
    }
    let expected_src_bytes = rows
        .checked_mul(in_dim)
        .and_then(|e| e.checked_mul(4))
        .ok_or_else(|| {
            crate::error::GeruError::Custom("requant f32 blockq8: source byte overflow".into())
        })?;
    if bytes.len() < expected_src_bytes {
        return Err(crate::error::GeruError::Custom(format!(
            "requant f32 blockq8: tensor slice {} B < expected {} B",
            bytes.len(),
            expected_src_bytes
        )));
    }
    let n_blocks = in_dim / 32;
    let panel_len = rows
        .checked_mul(n_blocks)
        .and_then(|v| v.checked_mul(crate::kernels::ROWQ8_PANEL_REC_BYTES))
        .ok_or_else(|| {
            crate::error::GeruError::Custom("requant f32 blockq8: panel_len overflow".into())
        })?;
    let total_len = q8_0_payload_len_checked(in_dim, rows).ok_or_else(|| {
        crate::error::GeruError::Custom("requant f32 blockq8: payload_len overflow".into())
    })?;
    if out.len() < total_len {
        return Err(crate::error::GeruError::Custom(format!(
            "requant f32 blockq8: output {} B < expected {} B",
            out.len(),
            total_len
        )));
    }
    if rows == 0 || in_dim == 0 {
        return Ok(());
    }
    let tetrads = rows / 4;
    let bytes_per_row = in_dim * 4;
    let workers = num_threads.clamp(1, tetrads);
    let tetrads_per_worker = tetrads.div_ceil(workers);
    let panel_addr = out.as_mut_ptr() as usize;
    let scales_addr = panel_addr + panel_len;
    let mut tasks: Vec<Box<dyn FnOnce() + Send>> = Vec::with_capacity(workers);
    let mut t_start = 0usize;
    while t_start < tetrads {
        let t_end = (t_start + tetrads_per_worker).min(tetrads);
        let t0 = t_start;
        let t1 = t_end;
        tasks.push(Box::new(move || {
            let panel_ptr = panel_addr as *mut u8;
            let scales_ptr = scales_addr as *mut u8;
            let mut vals = [0.0f32; 32];
            let mut dst34 = [0u8; 34];
            for t in t0..t1 {
                for lane in 0..4 {
                    let row = t * 4 + lane;
                    let src = &bytes[row * bytes_per_row..(row + 1) * bytes_per_row];
                    for blk in 0..n_blocks {
                        let s = &src[blk * 128..(blk + 1) * 128];
                        for e in 0..32 {
                            vals[e] = f32::from_le_bytes([
                                s[e * 4],
                                s[e * 4 + 1],
                                s[e * 4 + 2],
                                s[e * 4 + 3],
                            ]);
                        }
                        quantize_f32_block_to_q8_0(&vals, &mut dst34);
                        let p_off = (t * n_blocks + blk) * crate::kernels::ROWQ8_PANEL_LANE_STEP_BYTES
                            + lane * crate::kernels::ROWQ8_PANEL_REC_BYTES;
                        let s_off = (t * n_blocks + blk) * crate::kernels::BLOCKQ8_SCALES_STEP_BYTES
                            + lane * 2;
                        // SAFETY: disjoint tetrad/lane/block slots per worker.
                        unsafe {
                            *scales_ptr.add(s_off) = dst34[0];
                            *scales_ptr.add(s_off + 1) = dst34[1];
                            let p_dst = panel_ptr.add(p_off);
                            for k in 0..32 {
                                *p_dst.add(k) = dst34[2 + k] ^ 0x80;
                            }
                        }
                    }
                }
            }
        }));
        t_start = t_end;
    }
    crate::kernels::global_thread_pool().execute_batch_scoped(tasks)?;
    Ok(())
}

/// One rebuilt requant tensor's output range within the contiguous payload.
pub type PayloadRange = (usize, usize);

/// Requantizes ALL candidate tensors sequentially in layer order into ONE
/// contiguous heap buffer (parallel over row chunks inside each tensor via
/// the shared engine thread pool). Returns the payload + record table.
///
/// Layer order matters for page-cache friendliness: the source F16 pages are
/// streamed exactly once, in file order.
fn build_contiguous(
    targets: &[TensorDesc],
    data: &[u8],
    num_threads: usize,
) -> Result<(Vec<u8>, Vec<PayloadRange>), crate::error::GeruError> {
    const PAGE_ALIGN: usize = 4096;
    let mut total_payload_bytes: usize = 0;
    for desc in targets {
        let tlen = expected_payload_len_for(desc).ok_or_else(|| {
            crate::error::GeruError::Custom(format!(
                "requant: payload geometry overflow or invalid dims for {}",
                desc.name
            ))
        })?;
        total_payload_bytes = total_payload_bytes
            .checked_add(tlen)
            .and_then(|s| s.checked_add(PAGE_ALIGN))
            .ok_or_else(|| {
                crate::error::GeruError::Custom(
                    "requant: total contiguous payload capacity overflow".into(),
                )
            })?;
    }
    let mut payload = Vec::with_capacity(total_payload_bytes);
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(targets.len());
    for desc in targets {
        let abs_start = usize::try_from(desc.abs_file_offset).map_err(|_| {
            crate::error::GeruError::InvalidTensorBounds {
                name: desc.name.clone(),
                offset: desc.abs_file_offset,
                size: desc.byte_len,
                file_size: data.len() as u64,
            }
        })?;
        let src_len = usize::try_from(desc.byte_len).map_err(|_| {
            crate::error::GeruError::InvalidTensorBounds {
                name: desc.name.clone(),
                offset: desc.abs_file_offset,
                size: desc.byte_len,
                file_size: data.len() as u64,
            }
        })?;
        let abs_end = abs_start.checked_add(src_len).ok_or_else(|| {
            crate::error::GeruError::InvalidTensorBounds {
                name: desc.name.clone(),
                offset: desc.abs_file_offset,
                size: desc.byte_len,
                file_size: data.len() as u64,
            }
        })?;
        if abs_end > data.len() {
            return Err(crate::error::GeruError::InvalidTensorBounds {
                name: desc.name.clone(),
                offset: desc.abs_file_offset,
                size: desc.byte_len,
                file_size: data.len() as u64,
            });
        }
        let in_dim = usize::try_from(desc.dims[0]).map_err(|_| {
            crate::error::GeruError::Custom(format!("requant: dims[0] overflow for {}", desc.name))
        })?;
        let rows = usize::try_from(desc.dims[1]).map_err(|_| {
            crate::error::GeruError::Custom(format!("requant: dims[1] overflow for {}", desc.name))
        })?;
        let aligned_start = payload
            .len()
            .div_ceil(PAGE_ALIGN)
            .checked_mul(PAGE_ALIGN)
            .ok_or_else(|| crate::error::GeruError::Custom("requant: page align overflow".into()))?;
        if aligned_start > payload.len() {
            payload.resize(aligned_start, 0);
        }
        let start = payload.len();
        let target_len = expected_payload_len_for(desc).ok_or_else(|| {
            crate::error::GeruError::Custom(format!(
                "requant: payload geometry overflow for {}",
                desc.name
            ))
        })?;
        let end = start.checked_add(target_len).ok_or_else(|| {
            crate::error::GeruError::Custom("requant: payload buffer end overflow".into())
        })?;
        payload.resize(end, 0);
        if is_rowq8_panel_target(desc) {
            requant_16bit_tensor_to_rowq8_panel_into(
                &data[abs_start..abs_end],
                desc.ggml_type,
                in_dim,
                rows,
                num_threads,
                &mut payload[start..end],
            )?;
        } else if is_blockq8_panel_target(desc) {
            requant_16bit_tensor_to_blockq8_panel_into(
                &data[abs_start..abs_end],
                desc.ggml_type,
                in_dim,
                rows,
                num_threads,
                &mut payload[start..end],
            )?;
        } else {
            requant_16bit_tensor_into(
                &data[abs_start..abs_end],
                desc.ggml_type,
                in_dim,
                rows,
                num_threads,
                &mut payload[start..end],
            )?;
        }
        ranges.push((start, target_len));
    }
    let final_aligned = payload
        .len()
        .div_ceil(PAGE_ALIGN)
        .checked_mul(PAGE_ALIGN)
        .ok_or_else(|| crate::error::GeruError::Custom("requant: final page align overflow".into()))?;
    if final_aligned > payload.len() {
        payload.resize(final_aligned, 0);
    }
    payload.shrink_to_fit();
    Ok((payload, ranges))
}

/// Fused 16-bit (F16 | BF16) -> 128-byte Rowq8 tetrad panel + row_scales packer.
/// Produces bit-for-bit identical output to running `requant_16bit_tensor_into`
/// followed by `requant_q8_0_to_rowq8_panel`, writing `panel_len = rows * (in_dim / 32) * 32`
/// bytes of 128-byte tetrad panel followed by `rows * 4` bytes of `f32` LE `row_scales`.
pub fn requant_16bit_tensor_to_rowq8_panel_into(
    bytes: &[u8],
    src_ty: GgmlType,
    in_dim: usize,
    rows: usize,
    num_threads: usize,
    out: &mut [u8],
) -> Result<(), crate::error::GeruError> {
    debug_assert!(matches!(src_ty, GgmlType::F16 | GgmlType::BF16));
    if in_dim % 32 != 0 || rows % 4 != 0 {
        return Err(crate::error::GeruError::Custom(format!(
            "requant rowq8: requires in_dim % 32 == 0 && rows % 4 == 0 (got [{}, {}])",
            in_dim, rows
        )));
    }
    let expected = rows.checked_mul(in_dim).and_then(|e| e.checked_mul(2));
    let Some(expected_src_bytes) = expected else {
        return Err(crate::error::GeruError::Custom(format!(
            "requant rowq8: source byte geometry overflow ([{}, {}])",
            in_dim, rows
        )));
    };
    if bytes.len() < expected_src_bytes {
        return Err(crate::error::GeruError::Custom(format!(
            "requant rowq8: {:?} tensor slice {} B < expected {} B ([{}, {}])",
            src_ty,
            bytes.len(),
            expected_src_bytes,
            in_dim,
            rows
        )));
    }
    let n_blocks = in_dim / 32;
    let panel_len = rows
        .checked_mul(n_blocks)
        .and_then(|v| v.checked_mul(crate::kernels::ROWQ8_PANEL_REC_BYTES))
        .ok_or_else(|| {
            crate::error::GeruError::Custom("requant rowq8: panel length overflow".into())
        })?;
    let out_len = rowq8_payload_len_checked(in_dim, rows).ok_or_else(|| {
        crate::error::GeruError::Custom("requant rowq8: payload length overflow".into())
    })?;
    if out.len() < out_len {
        return Err(crate::error::GeruError::Custom(format!(
            "requant rowq8: output slice {} B < expected {} B",
            out.len(),
            out_len
        )));
    }
    if rows == 0 || in_dim == 0 {
        return Ok(());
    }

    let tetrads = rows / 4;
    let chunk_tetrads = tetrads.div_ceil(num_threads.max(1));
    let mut t0 = 0usize;
    let mut tasks: Vec<Box<dyn FnOnce() + Send>> = Vec::new();
    let panel_addr = out.as_mut_ptr() as usize;
    let scales_addr = panel_addr + panel_len;

    while t0 < tetrads {
        let t1 = (t0 + chunk_tetrads).min(tetrads);
        let chunk_t0 = t0;
        let chunk_t1 = t1;
        let src_base = bytes;
        tasks.push(Box::new(move || {
            for t in chunk_t0..chunk_t1 {
                let dst_tet = (t * n_blocks) * crate::kernels::ROWQ8_PANEL_LANE_STEP_BYTES;
                // SAFETY: disjoint tetrad panel range `[dst_tet .. dst_tet + n_blocks * 128]` inside `out`.
                let panel_tetrad = unsafe {
                    std::slice::from_raw_parts_mut(
                        (panel_addr + dst_tet) as *mut u8,
                        n_blocks * crate::kernels::ROWQ8_PANEL_LANE_STEP_BYTES,
                    )
                };
                for lane in 0..4 {
                    let r = t * 4 + lane;
                    let src = &src_base[(r * in_dim) * 2..((r + 1) * in_dim) * 2];
                    let amax_row = match src_ty {
                        GgmlType::BF16 => {
                            let mut mx = 0.0f32;
                            for blk in 0..n_blocks {
                                let s = &src[blk * 64..(blk + 1) * 64];
                                for e in 0..32 {
                                    let u = u16::from_le_bytes([s[e * 2], s[e * 2 + 1]]);
                                    let v = crate::quant::bf16_to_f32(u).abs();
                                    if v > mx {
                                        mx = v;
                                    }
                                }
                            }
                            mx
                        }
                        _ => crate::kernels::amax_f16_bytes(src),
                    };

                    let dr = amax_row / 127.0;
                    let dr_clean = if dr.is_finite() { dr } else { 0.0 };
                    // SAFETY: disjoint 4-byte scale slot for row `r` inside `scales_out`.
                    let scale_dst = unsafe {
                        std::slice::from_raw_parts_mut((scales_addr + r * 4) as *mut u8, 4)
                    };
                    scale_dst.copy_from_slice(&dr_clean.to_le_bytes());

                    if dr_clean == 0.0 {
                        for b in 0..n_blocks {
                            let off = b * crate::kernels::ROWQ8_PANEL_LANE_STEP_BYTES
                                + lane * crate::kernels::ROWQ8_PANEL_REC_BYTES;
                            panel_tetrad[off..off + crate::kernels::ROWQ8_PANEL_REC_BYTES].fill(128);
                        }
                    } else {
                        let idr = 1.0 / dr_clean;
                        match src_ty {
                            GgmlType::BF16 => {
                                let mut blk32 = [0u8; 32];
                                for b in 0..n_blocks {
                                    let s = &src[b * 64..(b + 1) * 64];
                                    for e in 0..32 {
                                        let u = u16::from_le_bytes([s[e * 2], s[e * 2 + 1]]);
                                        let v = crate::quant::bf16_to_f32(u);
                                        let qi = (v * idr).round() as i32;
                                        blk32[e] = (qi.clamp(-127, 127) + 128) as u8;
                                    }
                                    let off = b * crate::kernels::ROWQ8_PANEL_LANE_STEP_BYTES
                                        + lane * crate::kernels::ROWQ8_PANEL_REC_BYTES;
                                    panel_tetrad[off..off + 32].copy_from_slice(&blk32);
                                }
                            }
                            _ => {
                                crate::kernels::requant_f16_row_to_rowq8_panel_lane(
                                    src,
                                    n_blocks,
                                    idr,
                                    panel_tetrad,
                                    lane,
                                );
                            }
                        }
                    }
                }
            }
        }));
        t0 = t1;
    }

    crate::kernels::global_thread_pool().execute_batch_scoped(tasks)?;
    Ok(())
}

/// Requantizes ONE `[in_dim, rows]` F16 tensor (row-major, `ne[0] = in_dim`)
/// into a SLICE of a preallocated output buffer. `num_threads` drives the
/// shared engine thread pool over row chunks.
pub fn requant_f16_tensor_into(
    bytes: &[u8],
    in_dim: usize,
    rows: usize,
    num_threads: usize,
    out: &mut [u8],
) -> Result<(), crate::error::GeruError> {
    requant_16bit_tensor_into(bytes, GgmlType::F16, in_dim, rows, num_threads, out)
}

/// BF16-source variant of [`requant_f16_tensor_into`] (same byte geometry:
/// both sources are 2 B/elem; only the decode differs).
pub fn requant_bf16_tensor_into(
    bytes: &[u8],
    in_dim: usize,
    rows: usize,
    num_threads: usize,
    out: &mut [u8],
) -> Result<(), crate::error::GeruError> {
    requant_16bit_tensor_into(bytes, GgmlType::BF16, in_dim, rows, num_threads, out)
}

/// Shared 16-bit-float (F16 | BF16) requant body. `src_ty` selects the
/// per-block decode; the encode protocol, byte geometry (2 B/elem source,
/// 34 B/32-elem Q8_0 target) and row-parallel tiling are identical.
pub fn requant_16bit_tensor_into(
    bytes: &[u8],
    src_ty: GgmlType,
    in_dim: usize,
    rows: usize,
    num_threads: usize,
    out: &mut [u8],
) -> Result<(), crate::error::GeruError> {
    debug_assert!(matches!(src_ty, GgmlType::F16 | GgmlType::BF16));
    if in_dim % 32 != 0 {
        return Err(crate::error::GeruError::Custom(format!(
            "requant: requires in_dim % 32 == 0 (got [{}, {}])",
            in_dim, rows
        )));
    }
    let expected = rows.checked_mul(in_dim).and_then(|e| e.checked_mul(2));
    let Some(expected_src_bytes) = expected else {
        return Err(crate::error::GeruError::Custom(format!(
            "requant: source byte geometry overflow ([{}, {}])",
            in_dim, rows
        )));
    };
    if bytes.len() < expected_src_bytes {
        return Err(crate::error::GeruError::Custom(format!(
            "requant: {:?} tensor slice {} B < expected {} B ([{}, {}])",
            src_ty,
            bytes.len(),
            expected_src_bytes,
            in_dim,
            rows
        )));
    }
    let out_len = q8_0_payload_len_checked(in_dim, rows).ok_or_else(|| {
        crate::error::GeruError::Custom("requant: Q8_0 output length overflow".into())
    })?;
    if out.len() < out_len {
        return Err(crate::error::GeruError::Custom(format!(
            "requant: output slice {} B < expected {} B",
            out.len(),
            out_len
        )));
    }
    if rows == 0 || in_dim == 0 {
        return Ok(());
    }

    let row_chunks = rows.div_ceil(num_threads.max(1));
    let mut start = 0usize;
    let mut tasks: Vec<Box<dyn FnOnce() + Send>> = Vec::new();
    let out_addr = out.as_mut_ptr() as usize;
    while start < rows {
        let end = (start + row_chunks).min(rows);
        let chunk_start = start;
        let chunk_end = end;
        let src_base = bytes;
        tasks.push(Box::new(move || {
            // Rows within this chunk: read 2B/elem F16, write 34B/32elem Q8_0.
            let out_ptr = out_addr as *mut u8;
            let bytes_per_row = in_dim / 32 * 34;
            let n_blocks = in_dim / 32;
            for row in chunk_start..chunk_end {
                let src = &src_base[(row * in_dim) * 2..((row + 1) * in_dim) * 2];
                // SAFETY: raw pointer arithmetic over Rust-owned buffer contents whose element counts are established by the surrounding safe code; no pointer escapes the block.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(out_ptr.add(row * bytes_per_row), bytes_per_row)
                };
                match src_ty {
                    GgmlType::BF16 => {
                        let mut src_u16 = [0u16; 32];
                        let mut dst34 = [0u8; 34];
                        for blk in 0..n_blocks {
                            let s = &src[blk * 64..(blk + 1) * 64];
                            for e in 0..32 {
                                src_u16[e] = u16::from_le_bytes([s[e * 2], s[e * 2 + 1]]);
                            }
                            quantize_bf16_block_to_q8_0(&src_u16, &mut dst34);
                            let o = blk * 34;
                            dst[o..o + 34].copy_from_slice(&dst34);
                        }
                    }
                    _ => {
                        crate::kernels::requant_f16_row_to_q8_0(src, dst, n_blocks);
                    }
                }
            }
        }));
        start = end;
    }
    crate::kernels::global_thread_pool().execute_batch_scoped(tasks)?;
    Ok(())
}

/// Rewrites every requantized tensor's `ggml_type`/`byte_len` to the Q8_0
/// cache layout everywhere the parse stored it (layer fields + name index).
fn rewrite_descs(model: &mut GgufModel, records: &[RequantRecord]) {
    for rec in records {
        for layer in &mut model.layers {
            let slots = [
                layer.attn_q.as_mut(),
                layer.attn_k.as_mut(),
                layer.attn_v.as_mut(),
                layer.attn_output.as_mut(),
                layer.ffn_gate.as_mut(),
                layer.ffn_up.as_mut(),
                layer.ffn_down.as_mut(),
            ];
            for d in slots.into_iter().flatten() {
                if d.name == rec.name {
                    d.ggml_type = GgmlType::Q8_0;
                    d.byte_len = rec.payload_len as u64;
                }
            }
        }
        if let Some(d) = model.tensors_by_name.get_mut(&rec.name) {
            d.ggml_type = GgmlType::Q8_0;
            d.byte_len = rec.payload_len as u64;
        }
    }
}

fn build_rowq8_views(
    backing: &RequantBacking,
    targets: &[TensorDesc],
    records: &[RequantRecord],
) -> HashMap<u64, Arc<crate::kernels::Rowq8PairWeights>> {
    let mut views = HashMap::with_capacity(records.len());
    let by_offset: HashMap<u64, &RequantRecord> =
        records.iter().map(|r| (r.abs_file_offset, r)).collect();
    let backing_slice: &[u8] = match backing {
        RequantBacking::Ram(v) => v.as_slice(),
        RequantBacking::File(m) => &m[..],
    };

    for desc in targets {
        let Some(rec) = by_offset.get(&desc.abs_file_offset) else {
            continue;
        };
        if desc.dims.len() != 2 {
            continue;
        }
        let (Ok(in_dim), Ok(out_dim)) = (
            usize::try_from(desc.dims[0]),
            usize::try_from(desc.dims[1]),
        ) else {
            continue;
        };
        if in_dim == 0 || out_dim == 0 || in_dim % 32 != 0 || out_dim % 4 != 0 {
            continue;
        }
        let Some(panel_len) = out_dim
            .checked_mul(in_dim / 32)
            .and_then(|v| v.checked_mul(crate::kernels::ROWQ8_PANEL_REC_BYTES))
        else {
            continue;
        };
        let Some(rq_len) = rowq8_payload_len_checked(in_dim, out_dim) else {
            continue;
        };
        if rec.payload_len != rq_len {
            continue;
        }
        let (Some(scales_start), Some(scales_end)) = (
            rec.payload_start.checked_add(panel_len),
            rec.payload_start.checked_add(rq_len),
        ) else {
            continue;
        };
        let Some(scales_bytes) = backing_slice.get(scales_start..scales_end) else {
            continue;
        };
        let row_scales = match backing {
            RequantBacking::File(m) => {
                crate::kernels::Rowq8Scales::from_mmap_bytes(Arc::clone(m), scales_start, out_dim)
            }
            RequantBacking::Ram(v) => {
                crate::kernels::Rowq8Scales::from_ram_bytes(Arc::clone(v), scales_start, out_dim)
            }
        }
        .unwrap_or_else(|| {
            let mut scales = Vec::with_capacity(out_dim);
            for r in 0..out_dim {
                let b = &scales_bytes[r * 4..(r + 1) * 4];
                scales.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            }
            crate::kernels::Rowq8Scales::from_owned(scales)
        });
        let tetrad_panel = match backing {
            RequantBacking::File(m) => crate::kernels::Rowq8TetradPanel::MmapSlice {
                mmap: Arc::clone(m),
                start: rec.payload_start,
                len: panel_len,
            },
            RequantBacking::Ram(v) => crate::kernels::Rowq8TetradPanel::RamSlice {
                ram: Arc::clone(v),
                start: rec.payload_start,
                len: panel_len,
            },
        };
        views.insert(
            desc.abs_file_offset,
            Arc::new(crate::kernels::Rowq8PairWeights {
                in_dim,
                out_dim,
                bytes: crate::kernels::Rowq8Bytes::from_ram(Vec::new()),
                row_scales,
                format: crate::kernels::CanonicalFormat::U8128,
                tetrad_panel: Some(tetrad_panel),
            }),
        );
    }
    views
}

/// Fused 16-bit (`F16 | BF16`) -> 128-byte pre-biased `Blockq8` tetrad panel + `[u16; 4]` `f16`
/// block-scale stream (`Geru` panel format).
///
/// Preserves 100% bit-identical per-32-element `f16` block scales and quantized integers
/// to canonical `Q8_0` (`quantize_f16_block_to_q8_0` / `quantize_bf16_block_to_q8_0`),
/// writing `panel_len = rows * (in_dim / 32) * 32` bytes of 64B-aligned `qs ^ 0x80` (`u8 + 128`)
/// 4-row tetrad panels followed by `scales_len = rows * (in_dim / 32) * 2` bytes of contiguous
/// `[d0, d1, d2, d3]` LE `f16` scales (`total = rows * (in_dim / 32) * 34` bytes == `Q8_0` size).
pub fn requant_16bit_tensor_to_blockq8_panel_into(
    bytes: &[u8],
    src_ty: GgmlType,
    in_dim: usize,
    rows: usize,
    num_threads: usize,
    out: &mut [u8],
) -> Result<(), crate::error::GeruError> {
    debug_assert!(matches!(src_ty, GgmlType::F16 | GgmlType::BF16));
    if in_dim % 32 != 0 || rows % 4 != 0 {
        return Err(crate::error::GeruError::Custom(format!(
            "requant blockq8: requires in_dim % 32 == 0 && rows % 4 == 0 (got [{}, {}])",
            in_dim, rows
        )));
    }
    let expected = rows.checked_mul(in_dim).and_then(|e| e.checked_mul(2));
    let Some(expected_src_bytes) = expected else {
        return Err(crate::error::GeruError::Custom(format!(
            "requant blockq8: source byte geometry overflow ([{}, {}])",
            in_dim, rows
        )));
    };
    if bytes.len() < expected_src_bytes {
        return Err(crate::error::GeruError::Custom(format!(
            "requant blockq8: {:?} tensor slice {} B < expected {} B ([{}, {}])",
            src_ty,
            bytes.len(),
            expected_src_bytes,
            in_dim,
            rows
        )));
    }
    let n_blocks = in_dim / 32;
    let panel_len = rows
        .checked_mul(n_blocks)
        .and_then(|v| v.checked_mul(crate::kernels::ROWQ8_PANEL_REC_BYTES))
        .ok_or_else(|| {
            crate::error::GeruError::Custom("requant blockq8: panel length overflow".into())
        })?;
    let total_len = q8_0_payload_len_checked(in_dim, rows).ok_or_else(|| {
        crate::error::GeruError::Custom("requant blockq8: payload length overflow".into())
    })?;
    if out.len() < total_len {
        return Err(crate::error::GeruError::Custom(format!(
            "requant blockq8: output buffer {} B < expected {} B",
            out.len(),
            total_len
        )));
    }
    if rows == 0 || in_dim == 0 {
        return Ok(());
    }

    let tetrads = rows / 4;
    let bytes_per_f16_row = in_dim * 2;
    let workers = num_threads.clamp(1, tetrads);
    let tetrads_per_worker = tetrads.div_ceil(workers);
    let panel_addr = out.as_mut_ptr() as usize;
    // SAFETY: `panel_len <= out.len()` was validated before calling; computes end-of-panel base address within `out`.
    let scales_addr = unsafe { out.as_mut_ptr().add(panel_addr_offset(panel_len)) } as usize;

    #[inline(always)]
    const fn panel_addr_offset(panel_len: usize) -> usize {
        panel_len
    }

    let mut tasks: Vec<Box<dyn FnOnce() + Send>> = Vec::with_capacity(workers);
    let mut t_start = 0usize;
    while t_start < tetrads {
        let t_end = (t_start + tetrads_per_worker).min(tetrads);
        let t0 = t_start;
        let t1 = t_end;
        tasks.push(Box::new(move || {
            let panel_ptr = panel_addr as *mut u8;
            let scales_ptr = scales_addr as *mut u8;
            match src_ty {
                GgmlType::BF16 => {
                    let mut src_u16 = [0u16; 32];
                    let mut dst34 = [0u8; 34];
                    for t in t0..t1 {
                        for lane in 0..4 {
                            let row = t * 4 + lane;
                            let src = &bytes[row * bytes_per_f16_row..(row + 1) * bytes_per_f16_row];
                            for blk in 0..n_blocks {
                                let s = &src[blk * 64..(blk + 1) * 64];
                                for e in 0..32 {
                                    src_u16[e] = u16::from_le_bytes([s[e * 2], s[e * 2 + 1]]);
                                }
                                quantize_bf16_block_to_q8_0(&src_u16, &mut dst34);
                                let p_off = (t * n_blocks + blk) * crate::kernels::ROWQ8_PANEL_LANE_STEP_BYTES
                                    + lane * crate::kernels::ROWQ8_PANEL_REC_BYTES;
                                let s_off = (t * n_blocks + blk) * crate::kernels::BLOCKQ8_SCALES_STEP_BYTES
                                    + lane * 2;
                                // SAFETY: each worker owns exclusive tetrad indices `t0..t1`; `lane` in `0..4` and `blk` in `0..n_blocks` are disjoint.
                                unsafe {
                                    *scales_ptr.add(s_off) = dst34[0];
                                    *scales_ptr.add(s_off + 1) = dst34[1];
                                    let p_dst = panel_ptr.add(p_off);
                                    for k in 0..32 {
                                        *p_dst.add(k) = dst34[2 + k] ^ 0x80;
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {
                    let tetrad_f16_bytes = 4 * bytes_per_f16_row;
                    let tetrad_panel_bytes = n_blocks * crate::kernels::ROWQ8_PANEL_LANE_STEP_BYTES;
                    let tetrad_scale_bytes = n_blocks * crate::kernels::BLOCKQ8_SCALES_STEP_BYTES;
                    for t in t0..t1 {
                        let src_tetrad = &bytes[t * tetrad_f16_bytes..(t + 1) * tetrad_f16_bytes];
                        // SAFETY: each worker owns exclusive tetrad indices `t0..t1` inside pre-validated panel and scales buffers.
                        let panel_tetrad = unsafe {
                            std::slice::from_raw_parts_mut(
                                panel_ptr.add(t * tetrad_panel_bytes),
                                tetrad_panel_bytes,
                            )
                        };
                        // SAFETY: each worker owns exclusive tetrad indices `t0..t1` inside pre-validated scales buffer.
                        let scales_tetrad = unsafe {
                            std::slice::from_raw_parts_mut(
                                scales_ptr.add(t * tetrad_scale_bytes),
                                tetrad_scale_bytes,
                            )
                        };
                        crate::kernels::requant_f16_tetrad_to_blockq8(
                            src_tetrad,
                            n_blocks,
                            panel_tetrad,
                            scales_tetrad,
                        );
                    }
                }
            }
        }));
        t_start = t_end;
    }
    crate::kernels::global_thread_pool().execute_batch_scoped(tasks)?;
    Ok(())
}

fn build_blockq8_views(
    backing: &RequantBacking,
    targets: &[TensorDesc],
    records: &[RequantRecord],
) -> HashMap<u64, Arc<crate::kernels::Blockq8PanelWeights>> {
    let mut views = HashMap::new();
    if !crate::geru_env::rowq8_enabled() {
        return views;
    }
    let by_offset: HashMap<u64, &RequantRecord> =
        records.iter().map(|r| (r.abs_file_offset, r)).collect();
    let backing_slice: &[u8] = match backing {
        RequantBacking::Ram(v) => v.as_slice(),
        RequantBacking::File(m) => &m[..],
    };

    for desc in targets {
        if !is_blockq8_panel_target(desc) {
            continue;
        }
        let Some(rec) = by_offset.get(&desc.abs_file_offset) else {
            continue;
        };
        let (Ok(in_dim), Ok(out_dim)) = (
            usize::try_from(desc.dims[0]),
            usize::try_from(desc.dims[1]),
        ) else {
            continue;
        };
        if in_dim == 0 || out_dim == 0 || in_dim % 32 != 0 || out_dim % 4 != 0 {
            continue;
        }
        let n_blocks = in_dim / 32;
        let Some(panel_len) = out_dim
            .checked_mul(n_blocks)
            .and_then(|v| v.checked_mul(crate::kernels::ROWQ8_PANEL_REC_BYTES))
        else {
            continue;
        };
        let Some(scales_len) = out_dim.checked_mul(n_blocks).and_then(|v| v.checked_mul(2)) else {
            continue;
        };
        let Some(expected_len) = panel_len.checked_add(scales_len) else {
            continue;
        };
        let Some(scales_start) = rec.payload_start.checked_add(panel_len) else {
            continue;
        };
        let Some(payload_end) = rec.payload_start.checked_add(expected_len) else {
            continue;
        };
        if rec.payload_len != expected_len || payload_end > backing_slice.len() {
            continue;
        }
        let tetrad_panel = match backing {
            RequantBacking::File(m) => crate::kernels::Rowq8TetradPanel::MmapSlice {
                mmap: Arc::clone(m),
                start: rec.payload_start,
                len: panel_len,
            },
            RequantBacking::Ram(v) => crate::kernels::Rowq8TetradPanel::RamSlice {
                ram: Arc::clone(v),
                start: rec.payload_start,
                len: panel_len,
            },
        };
        let block_scales = match backing {
            RequantBacking::File(m) => crate::kernels::Rowq8TetradPanel::MmapSlice {
                mmap: Arc::clone(m),
                start: scales_start,
                len: scales_len,
            },
            RequantBacking::Ram(v) => crate::kernels::Rowq8TetradPanel::RamSlice {
                ram: Arc::clone(v),
                start: scales_start,
                len: scales_len,
            },
        };
        views.insert(
            desc.abs_file_offset,
            Arc::new(crate::kernels::Blockq8PanelWeights {
                in_dim,
                out_dim,
                tetrad_panel,
                block_scales,
            }),
        );
    }
    views
}

fn validate_requant_scale_span(
    backing: &[u8],
    spec: &RequantScaleSpan,
) -> Result<(), crate::error::GeruError> {
    let end = spec.start.checked_add(spec.len).ok_or_else(|| {
        crate::error::GeruError::Custom(format!(
            "[GERU-SECURITY] scale span overflow for '{}'",
            spec.name
        ))
    })?;
    let sub = backing.get(spec.start..end).ok_or_else(|| {
        crate::error::GeruError::Custom(format!(
            "[GERU-SECURITY] scale span [{}..{}] out of bounds (backing {} B) for '{}'",
            spec.start,
            end,
            backing.len(),
            spec.name
        ))
    })?;
    let fmt_err = |idx: usize, bits: u32| {
        crate::error::GeruError::Custom(format!(
            "[GERU-SECURITY] non-finite quantization scale in '{}' at element {} (bits={:#010x})",
            spec.name, idx, bits
        ))
    };
    match spec.kind {
        RequantScaleKind::Rowq8F32 => {
            geru_format::validate_f32_scales_bytes(sub)
                .map_err(|v| fmt_err(v.element_index, v.raw_bits))?;
        }
        RequantScaleKind::Blockq8F16 => {
            geru_format::validate_f16_scales_bytes(sub)
                .map_err(|v| fmt_err(v.element_index, v.raw_bits))?;
        }
        RequantScaleKind::Q8_0Blocks => {
            geru_format::validate_q8_0_blocks_scales(sub)
                .map_err(|v| fmt_err(v.element_index, v.raw_bits))?;
        }
        RequantScaleKind::GpuTcI8RowInline { in_dim, out_dim } => {
            let n_tiles = out_dim / 16;
            let block_stride = 64 + 16 * in_dim;
            for t in 0..n_tiles {
                let off = t * block_stride;
                let Some(hdr) = sub.get(off..off + 64) else {
                    return Err(crate::error::GeruError::Custom(format!(
                        "[GERU-SECURITY] GpuTcI8Row tile header {} out of bounds for '{}'",
                        t, spec.name
                    )));
                };
                if let Err(v) = geru_format::validate_f32_scales_bytes(hdr) {
                    return Err(fmt_err(t * 16 + v.element_index, v.raw_bits));
                }
            }
        }
        RequantScaleKind::GpuTcI8Group128Inline { in_dim, out_dim } => {
            let n_super_tiles = (out_dim / 16) * (in_dim / 128);
            for st in 0..n_super_tiles {
                let off = st * 2080;
                let Some(hdr) = sub.get(off..off + 32) else {
                    return Err(crate::error::GeruError::Custom(format!(
                        "[GERU-SECURITY] GpuTcI8Group128 super-tile header {} out of bounds for '{}'",
                        st, spec.name
                    )));
                };
                if let Err(v) = geru_format::validate_f16_scales_bytes(hdr) {
                    return Err(fmt_err(st * 16 + v.element_index, v.raw_bits));
                }
            }
        }
        RequantScaleKind::UnifiedI8RowInline {
            in_dim,
            out_dim,
            panel_len,
            g128_aux,
        } => {
            let n_tiles = out_dim / 16;
            let block_stride = 64 + 16 * in_dim;
            let Some(panel_sub) = sub.get(..panel_len) else {
                return Err(crate::error::GeruError::Custom(format!(
                    "[GERU-SECURITY] UnifiedI8Row panel out of bounds for '{}'",
                    spec.name
                )));
            };
            if panel_sub.len() < n_tiles.saturating_mul(block_stride) {
                return Err(crate::error::GeruError::Custom(format!(
                    "[GERU-SECURITY] UnifiedI8Row tile header {} out of bounds for '{}'",
                    panel_sub.len() / block_stride.max(1),
                    spec.name
                )));
            }
            // Branchless IEEE-754 finite check across all 16 f32 tile scales:
            // `(b & 0x7F80_0000) == 0x7F80_0000` iff `((b & 0x7F80_0000).wrapping_add(0x0080_0000))` sets bit 31.
            let p_ptr = panel_sub.as_ptr();
            for t in 0..n_tiles {
                // SAFETY: `t < n_tiles` and `n_tiles * block_stride == panel_sub.len()`, so `hdr_ptr` points to 16 f32 scales (`64` bytes).
                let hdr_ptr = unsafe { p_ptr.add(t * block_stride) };
                let mut bad_mask = 0u32;
                for k in 0..16 {
                    // SAFETY: Unaligned read within the 64-byte header at `hdr_ptr`.
                    let b = u32::from_le(unsafe { (hdr_ptr as *const u32).add(k).read_unaligned() });
                    bad_mask |= (b & 0x7F80_0000).wrapping_add(0x0080_0000);
                }
                if (bad_mask & 0x8000_0000) != 0 {
                    let hdr = &panel_sub[t * block_stride..t * block_stride + 64];
                    if let Err(v) = geru_format::validate_f32_scales_bytes(hdr) {
                        return Err(fmt_err(t * 16 + v.element_index, v.raw_bits));
                    }
                }
            }
            let aux = &sub[panel_len..];
            if g128_aux {
                let expected_i16 = out_dim * (in_dim / 128);
                if aux.len() != expected_i16 * 2 {
                    return Err(crate::error::GeruError::Custom(format!(
                        "[GERU-SECURITY] UnifiedI8RowG128Aux aux len mismatch for '{}'",
                        spec.name
                    )));
                }
                let a_ptr = aux.as_ptr() as *const u16;
                let mut any_bad = false;
                for idx in 0..expected_i16 {
                    // SAFETY: `aux.len() == expected_i16 * 2` was checked above, so `a_ptr.add(idx)` is in bounds.
                    let v = i16::from_le(unsafe { a_ptr.add(idx).read_unaligned() } as i16);
                    if (v.wrapping_add(16_256) as u16) > 32_512 {
                        any_bad = true;
                        break;
                    }
                }
                if any_bad {
                    for (idx, chunk) in aux.chunks_exact(2).enumerate() {
                        let v = i16::from_le_bytes([chunk[0], chunk[1]]) as i64;
                        if v.unsigned_abs() > 16_256 {
                            return Err(crate::error::GeruError::Custom(format!(
                                "[GERU-SECURITY] UnifiedI8RowG128Aux out-of-range sum {} at {} for '{}'",
                                v, idx, spec.name
                            )));
                        }
                    }
                }
            } else {
                if aux.len() != out_dim * 4 {
                    return Err(crate::error::GeruError::Custom(format!(
                        "[GERU-SECURITY] UnifiedI8Row aux len mismatch for '{}'",
                        spec.name
                    )));
                }
                let max_abs = (in_dim as u64) * 127;
                for (idx, chunk) in aux.chunks_exact(4).enumerate() {
                    let v = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as i64;
                    if v.unsigned_abs() > max_abs {
                        return Err(crate::error::GeruError::Custom(format!(
                            "[GERU-SECURITY] UnifiedI8Row out-of-range sum {} at {} for '{}'",
                            v, idx, spec.name
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

fn build_scale_spans(records: &[RequantRecord]) -> HashMap<u64, RequantScaleSpan> {
    let mut map = HashMap::with_capacity(records.len());
    for rec in records {
        if let Some(start) = rec.payload_start.checked_add(rec.scales_rel_offset) {
            map.insert(
                rec.abs_file_offset,
                RequantScaleSpan {
                    name: rec.name.clone(),
                    start,
                    len: rec.scales_byte_len,
                    kind: rec.scale_kind,
                },
            );
        }
    }
    map
}

fn fresh_layer_validated_bits() -> [std::sync::atomic::AtomicU64; 16] {
    std::array::from_fn(|_| std::sync::atomic::AtomicU64::new(0))
}

// Open-time entry point

/// Open-time auto-dispatch: scans every layer's GEMM weight tensors
/// byte-verified from the parser (not filenames), requantizes eligible F16/BF16
/// 2-D ones in RAM into engine-native Rowq8/Blockq8/Q8_0 blocks, rewrites their
/// `TensorDesc`s to `Q8_0` (both in layer blocks and the name index), and returns
/// the in-memory `RequantCache`.
pub fn plan_and_build_requant(
    model: &mut GgufModel,
    data: &[u8],
    num_threads: usize,
    enabled: bool,
) -> Result<Option<RequantCache>, crate::error::GeruError> {
    plan_and_build_requant_inner(model, data, num_threads, enabled, true)
}

/// Offline-audit variant of [`plan_and_build_requant`] that builds the canonical
/// `Rowq8`/`Blockq8` panel cache from F16/BF16 GGUF inputs regardless of host CPU VNNI
/// instructions (so `geru-pack compare` works on AVX2-only hosts such as AMD Zen 2).
pub fn plan_and_build_requant_force(
    model: &mut GgufModel,
    data: &[u8],
    num_threads: usize,
) -> Result<Option<RequantCache>, crate::error::GeruError> {
    plan_and_build_requant_inner(model, data, num_threads, true, false)
}

fn plan_and_build_requant_inner(
    model: &mut GgufModel,
    data: &[u8],
    num_threads: usize,
    enabled: bool,
    require_vnni: bool,
) -> Result<Option<RequantCache>, crate::error::GeruError> {
    if !enabled {
        return Ok(None);
    }
    if require_vnni && !crate::kernels::has_vnni() {
        return Ok(None);
    }

    // 1. Collect targets byte-verified (type + geometry) from the parser.
    let mut candidate_descs: Vec<TensorDesc> = Vec::new();
    for layer in &model.layers {
        for field in GEMM_TENSOR_FIELDS {
            if !field_scope_enabled(field) {
                continue;
            }
            let desc = match field {
                "attn_q" => layer.attn_q.as_ref(),
                "attn_k" => layer.attn_k.as_ref(),
                "attn_v" => layer.attn_v.as_ref(),
                "attn_output" => layer.attn_output.as_ref(),
                "ffn_gate" => layer.ffn_gate.as_ref(),
                "ffn_up" => layer.ffn_up.as_ref(),
                "ffn_down" => layer.ffn_down.as_ref(),
                _ => continue,
            };
            if let Some(desc) = desc {
                if is_requant_candidate(desc) {
                    candidate_descs.push(desc.clone());
                }
            }
        }
    }
    if candidate_descs.is_empty() {
        return Ok(None);
    }

    let t0 = std::time::Instant::now();

    // 2. Build in RAM (contiguous), verify finite scales, then rewrite descs.
    let (mut payload, ranges) = build_contiguous(&candidate_descs, data, num_threads)?;
    let mut records: Vec<RequantRecord> = Vec::with_capacity(candidate_descs.len());
    for (d, &(s, l)) in candidate_descs.iter().zip(ranges.iter()) {
        let (scale_kind, expect_len, srel, slen) =
            expected_scale_layout_for(d).ok_or_else(|| {
                crate::error::GeruError::Custom(format!(
                    "requant: scale layout overflow for '{}'",
                    d.name
                ))
            })?;
        debug_assert_eq!(l, expect_len);
        records.push(RequantRecord {
            name: d.name.clone(),
            abs_file_offset: d.abs_file_offset,
            payload_start: s,
            payload_len: l,
            scale_kind,
            scales_rel_offset: srel,
            scales_byte_len: slen,
        });
    }
    let ram_scale_spans = build_scale_spans(&records);
    for spec in ram_scale_spans.values() {
        validate_requant_scale_span(&payload, spec)?;
    }

    let build_ms = t0.elapsed().as_millis().max(1);

    rewrite_descs(model, &records);
    let bytes = payload.len();
    let entries = records_to_entries(&records);
    payload.shrink_to_fit();
    let backing = RequantBacking::Ram(Arc::new(payload));
    let rowq8_views = build_rowq8_views(&backing, &candidate_descs, &records);
    let blockq8_views = build_blockq8_views(&backing, &candidate_descs, &records);
    Ok(Some(RequantCache {
        backing,
        entries,
        rowq8_views,
        blockq8_views,
        unified_views: HashMap::new(),
        gpu_tc_cpu_specs: HashMap::new(),
        scale_spans: ram_scale_spans,
        all_scales_validated: std::sync::atomic::AtomicBool::new(true),
        layer_validated_bits: fresh_layer_validated_bits(),
        lock_span: None,
        standalone_mode: false,
        build_ms,
        provenance: format!(
            "built in-RAM at open ({} tensors, {} MiB, {} ms)",
            records.len(),
            bytes / (1024 * 1024),
            build_ms
        ),
    }))
}

fn records_to_entries(records: &[RequantRecord]) -> HashMap<u64, (usize, usize)> {
    records
        .iter()
        .map(|r| (r.abs_file_offset, (r.payload_start, r.payload_len)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Round-trip a synthetic F16 row through the requant builder and the
    /// ENGINE's own Q8_0 decode (f16 scale x i8), asserting max element error
    /// <= d/2 + f16 scale storage slack on every block.
    #[test]
    fn requant_roundtrip_error_within_half_scale() {
        // 64-element row: mixture of near-zero and full-scale values across
        // wildly different magnitudes within and across blocks.
        let mut row: Vec<u16> = Vec::with_capacity(64);
        // Block 0: linear ramp [-2.0 .. 2.0] (row range ~ 4)
        for i in 0..32 {
            let v = -2.0 + 4.0 * (i as f32) / 31.0;
            row.push(f32_to_f16(v));
        }
        // Block 1: values 1e-4 apart under a single 0.5-max outlier
        row.push(f32_to_f16(0.5));
        for i in 1..32 {
            row.push(f32_to_f16(1e-4 * (i as f32)));
        }

        let mut bytes = Vec::with_capacity(row.len() * 2);
        for &h in &row {
            bytes.extend_from_slice(&h.to_le_bytes());
        }

        let out = vec![0u8; q8_0_payload_len(64, 1)];
        let mut out = out;
        requant_f16_tensor_into(&bytes, 64, 1, 1, &mut out).expect("build");
        assert_eq!(out.len(), 2 * 34);

        // Decode both blocks the way the engine does and compare.
        let mut worst = 0.0f32;
        for b in 0..2 {
            let blk = &out[b * 34..(b + 1) * 34];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for e in 0..32 {
                let q = blk[2 + e] as i8 as f32;
                let decoded = q * d;
                let orig = f16_to_f32(row[b * 32 + e]);
                worst = worst.max((decoded - orig).abs());
            }
        }
        // Max block amax = 2.0 -> d = 2.0/127 = 0.015748; half-step = d/2;
        // plus d's own f16 storage error (<= 2^-12 relative). Bound 0.01 abs.
        assert!(
            worst <= 0.01,
            "worst decode error {} exceeds bound",
            worst
        );
    }

    /// All-zero F16 block requantizes to the exact zero Q8_0 block (no NaN,
    /// no div-by-zero panic, decode-exact).
    #[test]
    fn zero_block_is_exact() {
        let src_u16 = [0u16; 32];
        let mut dst = [0u8; 34];
        quantize_f16_block_to_q8_0(&src_u16, &mut dst);
        assert_eq!(dst, [0u8; 34]);
    }

    /// Round-trip a synthetic BF16 row through the BF16 requant arm and the
    /// ENGINE's own Q8_0 decode (f16 scale x i8), asserting max element error
    /// <= d/2 + f16 scale storage slack on every block. Same shape as the F16
    /// roundtrip test; bf16 values are exact f32 powers chosen to exercise the
    /// wider exponent range (1e-4-class small values under a full-scale
    /// outlier -- exponent range bf16 keeps and f16 would lose).
    #[test]
    fn bf16_requant_roundtrip_error_within_half_scale() {
        use crate::quant::{bf16_to_f32, f32_to_bf16};

        let mut row: Vec<u16> = Vec::with_capacity(64);
        // Block 0: linear ramp [-2.0 .. 2.0] (every value bf16-exact).
        for i in 0..32 {
            row.push(f32_to_bf16(-2.0 + 4.0 * (i as f32) / 31.0));
        }
        // Block 1: values 1e-4 apart under a single 0.5-max outlier
        // (wide relative range: bf16's 8-bit exponent keeps these tiny
        // values representable without denormal collapse).
        row.push(f32_to_bf16(0.5));
        for i in 1..32 {
            row.push(f32_to_bf16(1e-4 * (i as f32)));
        }

        let mut bytes = Vec::with_capacity(row.len() * 2);
        for &h in &row {
            bytes.extend_from_slice(&h.to_le_bytes());
        }

        let out = vec![0u8; q8_0_payload_len(64, 1)];
        let mut out = out;
        requant_bf16_tensor_into(&bytes, 64, 1, 1, &mut out).expect("build");
        assert_eq!(out.len(), 2 * 34);

        let mut worst = 0.0f32;
        for b in 0..2 {
            let blk = &out[b * 34..(b + 1) * 34];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for e in 0..32 {
                let q = blk[2 + e] as i8 as f32;
                let decoded = q * d;
                let orig = bf16_to_f32(row[b * 32 + e]);
                worst = worst.max((decoded - orig).abs());
            }
        }
        assert!(
            worst <= 0.01,
            "worst decode error {} exceeds bound",
            worst
        );
    }

    /// All-zero BF16 block requantizes to the exact zero Q8_0 block.
    #[test]
    fn bf16_zero_block_is_exact() {
        let src_u16 = [0u16; 32];
        let mut dst = [0u8; 34];
        quantize_bf16_block_to_q8_0(&src_u16, &mut dst);
        assert_eq!(dst, [0u8; 34]);
    }

    /// Quant-class selection: Q8_0 descs are never candidates, F16 2-D GEMM
    /// tensors are, F16 1-D/odd-geometry/micro-size tensors are not.
    #[test]
    fn classification_is_type_and_geometry_verified() {
        let mk = |ty: GgmlType, dims: Vec<u64>, byte_len: u64| {
            let n_dims = dims.len() as u32;
            TensorDesc {
                name: "t".into(),
                dims,
                n_dims,
                ggml_type: ty,
                rel_offset: 0,
                abs_file_offset: 0,
                byte_len,
            }
        };
        let big = 21_000_000u64; // real GEMM-tensor scale (>= 1 MiB floor)
        assert!(!is_requant_candidate(&mk(GgmlType::Q8_0, vec![2560, 4096], big)));
        assert!(is_requant_candidate(&mk(GgmlType::F16, vec![2560, 4096], big)));
        assert!(is_requant_candidate(&mk(GgmlType::BF16, vec![2560, 4096], big)));
        assert!(!is_requant_candidate(&mk(GgmlType::BF16, vec![700, 1], big))); // dims[0] % 32 != 0
        assert!(!is_requant_candidate(&mk(GgmlType::BF16, vec![128], big))); // 1-D (norm)
        assert!(!is_requant_candidate(&mk(GgmlType::F32, vec![2560, 4096], big)));
        // Size floor: micro-tensors stay native (synthetic/test models).
        assert!(!is_requant_candidate(&mk(GgmlType::BF16, vec![2560, 4096], 1000)));
    }

    /// Every tensor in `build_contiguous` must start on a 4096-byte page boundary
    /// (`range.0 % 4096 == 0`), even when a preceding Rowq8 tensor's `rowq8_payload_len`
    /// is `2048 (mod 4096)`.
    #[test]
    fn test_rowq8_build_4096_page_alignment() {
        use crate::types::{GgmlType, TensorDesc};

        // Choose dimensions >= 1 MiB F16 source where rowq8_payload_len % 4096 == 2048:
        // in_dim = 1024, rows = 512 => F16 byte_len = 1024 * 512 * 2 = 1,048,576 (1 MiB).
        // q8_0_payload_len = 32 * 34 * 512 = 557,056 (0 mod 4096).
        // rows * 4 = 2048 => rowq8_payload_len = 559,104 (2048 mod 4096).
        let in_dim = 1024usize;
        let rows = 512usize;
        let f16_bytes = in_dim * rows * 2;
        assert_eq!(f16_bytes, 1 << 20);
        assert_eq!(rowq8_payload_len(in_dim, rows) % 4096, 2048);

        let t0 = TensorDesc {
            name: "blk.0.attn_k.weight".into(),
            dims: vec![in_dim as u64, rows as u64],
            n_dims: 2,
            ggml_type: GgmlType::F16,
            rel_offset: 0,
            abs_file_offset: 0,
            byte_len: f16_bytes as u64,
        };
        let t1 = TensorDesc {
            name: "blk.0.attn_v.weight".into(),
            dims: vec![in_dim as u64, rows as u64],
            n_dims: 2,
            ggml_type: GgmlType::F16,
            rel_offset: f16_bytes as u64,
            abs_file_offset: f16_bytes as u64,
            byte_len: f16_bytes as u64,
        };
        let targets = vec![t0, t1];
        let data = vec![0u8; f16_bytes * 2];

        let (payload, ranges) = build_contiguous(&targets, &data, 2).expect("build_contiguous");
        assert_eq!(ranges.len(), 2);
        for (idx, (desc, &(start, len))) in targets.iter().zip(ranges.iter()).enumerate() {
            assert_eq!(
                start % 4096,
                0,
                "tensor {} ({}) start {} must be 4096-byte page aligned",
                idx,
                desc.name,
                start
            );
            assert_eq!(
                len,
                expected_payload_len_for(desc).expect("expected payload len"),
                "tensor {} ({}) len {} must equal unpadded expected_payload_len_for",
                idx,
                desc.name,
                len
            );
        }
        assert_eq!(payload.len() % 4096, 0, "final payload length must be 4096-byte aligned");
    }

    #[test]
    fn blockq8_panel_matches_canonical_q8_0_gemm_and_gemv() {
        let in_dim = 128usize;
        let out_dim = 64usize;
        let seq_len = 16usize;
        let mut f16_bytes = Vec::with_capacity(out_dim * in_dim * 2);
        for r in 0..out_dim {
            for c in 0..in_dim {
                // Deliberately vary dynamic range wildly across 32-element blocks so
                // per-row Rowq8 would fail while per-block Blockq8 stays exact!
                let blk = c / 32;
                let scale = match blk {
                    0 => 8.0f32,
                    1 => 0.02f32,
                    2 => 1.5f32,
                    _ => 0.25f32,
                };
                let v = (((r * 31 + c * 17) as f32).sin() * scale) - 0.1 * scale;
                let bits = f32_to_f16(v);
                f16_bytes.extend_from_slice(&bits.to_le_bytes());
            }
        }

        let mut q8_0_buf = vec![0u8; q8_0_payload_len(in_dim, out_dim)];
        requant_16bit_tensor_into(&f16_bytes, GgmlType::F16, in_dim, out_dim, 2, &mut q8_0_buf)
            .expect("q8_0");

        let mut bq_buf = vec![0u8; q8_0_payload_len(in_dim, out_dim)];
        requant_16bit_tensor_to_blockq8_panel_into(
            &f16_bytes,
            GgmlType::F16,
            in_dim,
            out_dim,
            2,
            &mut bq_buf,
        )
        .expect("blockq8");

        let panel_len = out_dim * (in_dim / 32) * crate::kernels::ROWQ8_PANEL_REC_BYTES;
        let scales_len = out_dim * (in_dim / 32) * 2;
        let ram = Arc::new(bq_buf);
        let bq = crate::kernels::Blockq8PanelWeights {
            in_dim,
            out_dim,
            tetrad_panel: crate::kernels::Rowq8TetradPanel::RamSlice {
                ram: Arc::clone(&ram),
                start: 0,
                len: panel_len,
            },
            block_scales: crate::kernels::Rowq8TetradPanel::RamSlice {
                ram,
                start: panel_len,
                len: scales_len,
            },
        };

        let mut x = vec![0.0f32; seq_len * in_dim];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.137).cos() * 1.7 - 0.2;
        }

        // 1. Pair-mode 8-token GEMM comparison against canonical Q8_0
        if crate::kernels::pair_q8_1_supported() {
            let mut pairs = vec![crate::kernels::BlockQ8_1Pair::default(); (seq_len / 2) * (in_dim / 32)];
            crate::kernels::quantize_matrix_q8_1_pairs(&x, in_dim, &mut pairs, 2).unwrap();
            let mut out_q8 = vec![0.0f32; seq_len * out_dim];
            let mut out_bq = vec![0.0f32; seq_len * out_dim];
            crate::kernels::matmul_row_tiled_q8_1_pairs(
                &q8_0_buf,
                GgmlType::Q8_0,
                in_dim,
                out_dim,
                &pairs,
                seq_len,
                &mut out_q8,
                None,
                "test_q8",
                2,
            )
            .unwrap();
            crate::kernels::matmul_row_tiled_q8_1_pairs_blockq8(
                &bq,
                in_dim,
                out_dim,
                &pairs,
                seq_len,
                &mut out_bq,
                None,
                "test_bq",
                2,
            )
            .unwrap();
            for i in 0..out_q8.len() {
                let diff = (out_q8[i] - out_bq[i]).abs();
                assert!(
                    diff < 2e-4,
                    "pair GEMM mismatch at {}: q8={} vs bq={} (diff={})",
                    i,
                    out_q8[i],
                    out_bq[i],
                    diff
                );
            }
        }

        // 2. Token-major N=1 GEMV comparison against canonical Q8_0
        let mut q1 = vec![crate::kernels::BlockQ8_1::default(); in_dim / 32];
        crate::kernels::quantize_matrix_q8_1(&x[..in_dim], in_dim, &mut q1, 1).unwrap();
        let mut out_q8_1t = vec![0.0f32; out_dim];
        let mut out_bq_1t = vec![0.0f32; out_dim];
        crate::kernels::matmul_row_tiled_with_q8_1(
            &q8_0_buf,
            GgmlType::Q8_0,
            in_dim,
            out_dim,
            &x[..in_dim],
            Some(&q1),
            &mut out_q8_1t,
            None,
            1,
        )
        .unwrap();
        crate::kernels::matmul_row_tiled_q8_1_blockq8(
            &bq,
            in_dim,
            out_dim,
            &q1,
            1,
            &mut out_bq_1t,
            None,
            false,
            None,
            1,
        )
        .unwrap();
        for i in 0..out_dim {
            let b_offset_row = i * (in_dim / 32) * 34;
            let mut ref_dot = 0.0f32;
            for b in 0..(in_dim / 32) {
                let bo = b_offset_row + b * 34;
                let dw = f16_to_f32(u16::from_le_bytes([q8_0_buf[bo], q8_0_buf[bo + 1]]));
                let dx = q1[b].d;
                let mut sum_i = 0i32;
                for k in 0..32 {
                    sum_i += (q8_0_buf[bo + 2 + k] as i8 as i32) * (q1[b].qs[k] as i32);
                }
                ref_dot += (dw * dx) * (sum_i as f32);
            }
            let diff_ref_q8 = (out_q8_1t[i] - ref_dot).abs();
            assert!(
                diff_ref_q8 < 1e-4,
                "N=1 GEMV Q8_0 vs FP32-ref mismatch at {}: q8={} vs ref={} (diff={})",
                i,
                out_q8_1t[i],
                ref_dot,
                diff_ref_q8
            );
            let diff = (out_q8_1t[i] - out_bq_1t[i]).abs();
            assert!(
                diff < 1e-4,
                "N=1 GEMV mismatch at {}: q8={} vs bq={} (diff={})",
                i,
                out_q8_1t[i],
                out_bq_1t[i],
                diff
            );
        }
    }

    #[test]
    fn fwht_128_orthogonality_and_weight_transform_roundtrip() {
        // 1. Verify Q_128 = H_128 / sqrt(128) is an exact symmetric orthogonal involution
        // and smooths a severe single-channel outlier evenly across all 128 coordinates.
        let mut x = [0.0f64; 128];
        let mut y = [0.0f64; 128];
        for i in 0..128 {
            x[i] = ((i as f64) * 0.37).sin() * 0.25;
            y[i] = ((i as f64) * 0.61 + 0.5).cos() * 1.1;
        }
        x[17] += 100.0;
        let orig_dot: f64 = x.iter().zip(y.iter()).map(|(a, b)| a * b).sum();
        let orig_x = x;

        let mut x_hat = x;
        let mut y_hat = y;
        fwht_128_f64_in_place(&mut x_hat);
        fwht_128_f64_in_place(&mut y_hat);

        let rot_dot: f64 = x_hat.iter().zip(y_hat.iter()).map(|(a, b)| a * b).sum();
        assert!(
            (orig_dot - rot_dot).abs() < 1e-11,
            "inner product not preserved: {} vs {}",
            orig_dot,
            rot_dot
        );
        let amax_after = x_hat.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        assert!(
            amax_after < 12.0,
            "expected outlier smoothed from >100 to <12, got {}",
            amax_after
        );

        fwht_128_f64_in_place(&mut x_hat);
        let inv_err = x_hat
            .iter()
            .zip(orig_x.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(inv_err < 1e-12, "fwht_128 not an involution: max_err={}", inv_err);

        // 2. Verify GpuWeightTransform (gamma fold + H_128) + GpuTcI8Row / Twin CPU repack preserves exact math
        let out_dim = 32usize;
        let in_dim = 256usize;
        let gamma: Vec<f32> = (0..in_dim)
            .map(|k| if k % 64 == 5 { 14.0 } else { 0.4 + (k % 11) as f32 * 0.05 })
            .collect();
        let make_bf16_w = |salt: usize| -> (Vec<f32>, Vec<u8>) {
            let vals: Vec<f32> = (0..out_dim * in_dim)
                .map(|i| crate::quant::bf16_to_f32(crate::quant::f32_to_bf16((((i * 29 + salt) % 83) as f32 - 41.0) * 0.03)))
                .collect();
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            for &v in &vals {
                bytes.extend_from_slice(&crate::quant::f32_to_bf16(v).to_le_bytes());
            }
            (vals, bytes)
        };
        let (w_f32, w_bf16) = make_bf16_w(3);
        let (wu_f32, wu_bf16) = make_bf16_w(19);

        let xform = GpuWeightTransform {
            gamma: Some(&gamma),
            hadamard_128: true,
            hadamard_2pass: false,
        };
        let mut packed_row =
            vec![0u8; gpu_tc_i8_row_payload_len_checked(in_dim, out_dim).unwrap()];
        requant_tensor_to_gpu_tc_i8_row_transformed_into(
            &w_bf16,
            GgmlType::BF16,
            in_dim,
            out_dim,
            1,
            xform,
            &mut packed_row,
        )
        .unwrap();
        let cpu_rowq8 =
            repack_gpu_tc_i8_row_to_cpu_rowq8(&packed_row, in_dim, out_dim, true).unwrap();

        let mut packed_twin =
            vec![0u8; gpu_tc_i8_group128_twin_payload_len_checked(in_dim, out_dim).unwrap()];
        requant_tensors_to_gpu_tc_i8_group128_twin_transformed_into(
            &w_bf16,
            GgmlType::BF16,
            &wu_bf16,
            GgmlType::BF16,
            in_dim,
            out_dim,
            1,
            xform,
            &mut packed_twin,
        )
        .unwrap();
        let (cpu_gate_bq, cpu_up_bq) =
            repack_gpu_tc_i8_group128_twin_to_cpu_blockq8(&packed_twin, in_dim, out_dim * 2, true)
                .unwrap();

        // Activation after RMSNorm (before gamma): dot with (x_norm * gamma) == (W * gamma) . x_norm
        let x_norm: Vec<f32> = (0..in_dim).map(|k| ((k as f32) * 0.23).sin() * 0.8).collect();
        let mut x_q8_1 = vec![crate::kernels::BlockQ8_1::default(); in_dim / 32];
        crate::kernels::quantize_matrix_q8_1(&x_norm, in_dim, &mut x_q8_1, 1).unwrap();
        let mut cpu_out_row = vec![0.0f32; out_dim];
        crate::kernels::matmul_row_tiled_q8_1_rowq8(
            &cpu_rowq8,
            in_dim,
            out_dim,
            &x_q8_1,
            1,
            &mut cpu_out_row,
            None,
            false,
            None,
            1,
        )
        .unwrap();
        let mut cpu_out_up = vec![0.0f32; out_dim];
        crate::kernels::matmul_row_tiled_q8_1_blockq8(
            &cpu_up_bq,
            in_dim,
            out_dim,
            &x_q8_1,
            1,
            &mut cpu_out_up,
            None,
            false,
            None,
            1,
        )
        .unwrap();
        assert_eq!(cpu_gate_bq.out_dim, out_dim);
        // Verify cosine similarity & dot product accuracy across all rows (Blockq8 preserves per-32 accuracy even with 14x gamma spike; Rowq8 uses 1 scale per 256 cols)
        let mut dot_r = 0.0f64;
        let mut na_r = 0.0f64;
        let mut nb_r = 0.0f64;
        let mut dot_u = 0.0f64;
        let mut na_u = 0.0f64;
        let mut nb_u = 0.0f64;
        for r in 0..out_dim {
            let mut ref_row = 0.0f64;
            let mut ref_up = 0.0f64;
            for k in 0..in_dim {
                let xg = f64::from(x_norm[k]) * f64::from(gamma[k]);
                ref_row += f64::from(w_f32[r * in_dim + k]) * xg;
                ref_up += f64::from(wu_f32[r * in_dim + k]) * xg;
            }
            let got_r = f64::from(cpu_out_row[r]);
            let got_u = f64::from(cpu_out_up[r]);
            dot_r += got_r * ref_row;
            na_r += got_r * got_r;
            nb_r += ref_row * ref_row;
            dot_u += got_u * ref_up;
            na_u += got_u * got_u;
            nb_u += ref_up * ref_up;
        }
        let cos_r = dot_r / (na_r.sqrt() * nb_r.sqrt());
        let cos_u = dot_u / (na_u.sqrt() * nb_u.sqrt());
        assert!(cos_r > 0.9995, "rowq8 inv-fwht cos={} <= 0.9995", cos_r);
        assert!(cos_u > 0.9999, "twin blockq8 inv-fwht cos={} <= 0.9999", cos_u);
    }

    #[test]
    fn write_group128_clamps_extreme_outlier_f16_scale() {
        let in_dim = 128usize;
        let rows = 16usize;
        let mut weights = vec![0.25f32; in_dim * rows];
        weights[0] = 1.0e8f32; // exceeds 65504 * 127 without clamp -> would overflow f16 to +Inf
        weights[in_dim + 7] = -9.5e6f32;
        let mut raw_f32 = Vec::with_capacity(weights.len() * 4);
        for &w in &weights {
            raw_f32.extend_from_slice(&w.to_le_bytes());
        }
        let mut out = vec![0u8; gpu_tc_i8_group128_payload_len_checked(in_dim, rows).unwrap()];
        requant_f32_tensor_to_gpu_tc_i8_group128_into(
            &raw_f32,
            in_dim,
            rows,
            1,
            &mut out,
        )
        .unwrap();
        geru_format::validate_f16_scales_bytes(&out[..32]).expect("all f16 scales must stay finite");
        let s0 = f16_to_f32(u16::from_le_bytes([out[0], out[1]]));
        let s1 = f16_to_f32(u16::from_le_bytes([out[2], out[3]]));
        assert_eq!(s0, 65504.0f32);
        assert_eq!(s1, 65504.0f32);
        assert_eq!(out[32] as i8, 127);
        assert_eq!(out[32 + 32 + 7] as i8, -127);
    }

    #[test]
    fn unified_i8_row_prefix_bit_identical_and_exact_aux_sums() {
        let in_dim = 256usize;
        let out_dim = 32usize;
        assert_eq!(unified_i8_row_payload_len_checked(96, 32), Some(32 / 16 * (64 + 16 * 96) + 32 * 4));
        assert_eq!(unified_i8_row_g128_aux_payload_len_checked(96, 32), None);

        let panel_len = gpu_tc_i8_row_payload_len_checked(in_dim, out_dim).unwrap();
        let u10_len = unified_i8_row_payload_len_checked(in_dim, out_dim).unwrap();
        let u11_len = unified_i8_row_g128_aux_payload_len_checked(in_dim, out_dim).unwrap();
        assert_eq!(u10_len, panel_len + out_dim * 4);
        assert_eq!(u11_len, panel_len + out_dim * (in_dim / 128) * 2);

        let mut weights = Vec::with_capacity(in_dim * out_dim);
        for r in 0..out_dim {
            for k in 0..in_dim {
                if r == 17 {
                    weights.push(0.0f32);
                } else {
                    let v = (((r * 131 + k * 17) as f32) * 0.037).sin() * 2.5;
                    weights.push(v);
                }
            }
        }
        let mut raw_f32 = Vec::with_capacity(weights.len() * 4);
        for &w in &weights {
            raw_f32.extend_from_slice(&w.to_le_bytes());
        }
        let gamma: Vec<f32> = (0..in_dim).map(|k| 0.7 + (k as f32) * 0.005).collect();
        let xform = GpuWeightTransform {
            gamma: Some(&gamma),
            hadamard_128: true,
            hadamard_2pass: false,
        };

        let mut ref_gpu = vec![0u8; panel_len];
        let mut out_u10 = vec![0xAAu8; u10_len];
        let mut out_u11 = vec![0x55u8; u11_len];
        requant_slice_to_gpu_tc_i8_row_into(
            &raw_f32,
            GpuRepackSrcKind::F32,
            in_dim,
            out_dim,
            2,
            xform,
            &mut ref_gpu,
        )
        .unwrap();
        requant_slice_to_unified_i8_row_into(
            &raw_f32,
            GpuRepackSrcKind::F32,
            in_dim,
            out_dim,
            2,
            xform,
            &mut out_u10,
        )
        .unwrap();
        requant_slice_to_unified_i8_row_g128_aux_into(
            &raw_f32,
            GpuRepackSrcKind::F32,
            in_dim,
            out_dim,
            2,
            xform,
            &mut out_u11,
        )
        .unwrap();

        assert_eq!(&out_u10[..panel_len], &ref_gpu[..]);
        assert_eq!(&out_u11[..panel_len], &ref_gpu[..]);

        // Verify exact row & group128 sums directly against tile i8 payloads
        let n_blocks = in_dim / 32;
        let k_groups = in_dim / 128;
        let tile_stride = 64 + 16 * in_dim;
        for r in 0..out_dim {
            let t = r / 16;
            let r_in = r % 16;
            let body = &out_u10[t * tile_stride + 64..(t + 1) * tile_stride];
            let mut expected_row_sum = 0i32;
            for g in 0..k_groups {
                let mut expected_g_sum = 0i16;
                for sub in 0..4 {
                    let b = g * 4 + sub;
                    let q_slice = &body[b * 512 + r_in * 32..b * 512 + (r_in + 1) * 32];
                    for &qb in q_slice {
                        let q = qb as i8;
                        expected_row_sum += q as i32;
                        expected_g_sum += q as i16;
                    }
                }
                let g_off = panel_len + (r * k_groups + g) * 2;
                let got_g = i16::from_le_bytes([out_u11[g_off], out_u11[g_off + 1]]);
                assert_eq!(got_g, expected_g_sum, "r={}, g={}", r, g);
            }
            let r_off = panel_len + r * 4;
            let got_r = i32::from_le_bytes([
                out_u10[r_off],
                out_u10[r_off + 1],
                out_u10[r_off + 2],
                out_u10[r_off + 3],
            ]);
            assert_eq!(got_r, expected_row_sum, "r={}, n_blocks={}", r, n_blocks);
            if r == 17 {
                assert_eq!(got_r, 0);
            }
        }

        // Verify temporary CPU view compatibility on [..panel_len]
        let cpu_rowq8 =
            repack_gpu_tc_i8_row_to_cpu_rowq8(&out_u10[..panel_len], in_dim, out_dim, false)
                .unwrap();
        assert_eq!(cpu_rowq8.out_dim, out_dim);
    }

    #[test]
    fn fwht_128_2pass_exact_orthogonal_and_inverse_across_dims() {
        for &k in &[1024usize, 2560, 4096] {
            let x: Vec<f64> = (0..k)
                .map(|i| (((i * 37 + 11) as f64) * 0.013).sin() * if i == 397 { 180.0 } else { 1.0 })
                .collect();
            let w: Vec<f64> = (0..k)
                .map(|i| (((i * 53 + 7) as f64) * 0.021).cos() * 0.5)
                .collect();
            let dot_orig: f64 = x.iter().zip(&w).map(|(&a, &b)| a * b).sum();
            let norm2_orig: f64 = x.iter().map(|&a| a * a).sum();

            let mut x_2p = x.clone();
            let mut w_2p = w.clone();
            fwht_128_2pass_f64_in_place(&mut x_2p);
            fwht_128_2pass_f64_in_place(&mut w_2p);

            let dot_2p: f64 = x_2p.iter().zip(&w_2p).map(|(&a, &b)| a * b).sum();
            let norm2_2p: f64 = x_2p.iter().map(|&a| a * a).sum();
            let rel_dot_err = (dot_2p - dot_orig).abs() / dot_orig.abs().max(1.0);
            let rel_norm_err = (norm2_2p - norm2_orig).abs() / norm2_orig.max(1.0);
            assert!(
                rel_dot_err < 1e-12 && rel_norm_err < 1e-12,
                "k={} rel_dot_err={:e} rel_norm_err={:e}",
                k,
                rel_dot_err,
                rel_norm_err
            );

            // Verify 2-pass spreads the huge single-block spike across ALL 128-element blocks.
            let mut blk_rms = Vec::with_capacity(k / 128);
            for blk in x_2p.chunks_exact(128) {
                let s: f64 = blk.iter().map(|&v| v * v).sum();
                blk_rms.push((s / 128.0).sqrt());
            }
            let ratio = blk_rms.iter().copied().fold(0.0f64, f64::max)
                / blk_rms.iter().copied().fold(f64::INFINITY, f64::min);
            assert!(ratio < 2.0, "k={} cross-block RMS ratio too high: {}", k, ratio);

            let mut x_rec = x_2p.clone();
            inverse_fwht_128_2pass_f64_in_place(&mut x_rec);
            let max_rec_err = x
                .iter()
                .zip(&x_rec)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(max_rec_err < 1e-11, "k={} max_rec_err={:e}", k, max_rec_err);
        }
    }

    #[test]
    fn dense_f16_bf16_f32_non_finite_rejected_before_repack() {
        let in_dim = 32usize;
        let out_dim = 16usize;
        let elems = in_dim * out_dim;
        let mut out_unified = vec![0u8; unified_i8_row_payload_len_checked(in_dim, out_dim).unwrap()];
        let xform = GpuWeightTransform::default();

        // F32 NaN
        let mut f32_bytes = vec![0u8; elems * 4];
        f32_bytes[12..16].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(requant_slice_to_unified_i8_row_into(
            &f32_bytes,
            GpuRepackSrcKind::F32,
            in_dim,
            out_dim,
            1,
            xform,
            &mut out_unified,
        )
        .is_err());

        // F16 +Inf (0x7C00)
        let mut f16_bytes = vec![0u8; elems * 2];
        f16_bytes[6..8].copy_from_slice(&0x7C00u16.to_le_bytes());
        assert!(requant_slice_to_unified_i8_row_into(
            &f16_bytes,
            GpuRepackSrcKind::F16,
            in_dim,
            out_dim,
            1,
            xform,
            &mut out_unified,
        )
        .is_err());

        // BF16 -Inf (0xFF80)
        let mut bf16_bytes = vec![0u8; elems * 2];
        bf16_bytes[10..12].copy_from_slice(&0xFF80u16.to_le_bytes());
        assert!(requant_slice_to_unified_i8_row_into(
            &bf16_bytes,
            GpuRepackSrcKind::BF16,
            in_dim,
            out_dim,
            1,
            xform,
            &mut out_unified,
        )
        .is_err());
    }
}
