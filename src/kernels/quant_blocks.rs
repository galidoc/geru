// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! RowQ8 and BlockQ8 weight layouts, canonical format tags, and requantization.

use std::sync::Arc;
use std::sync::Mutex;
use crate::error::GeruError;

use super::fused_norm::{MAX_STACK_TASKS};
use super::thread_pool::{global_thread_pool};

// ROWQ8: per-row requantized u8+128 weight format for the
// pair ukernel -- env-gated GERU_ROWQ8=1, off by default.

/// Per-row requantized weights in the u8+128 encoding, byte-count-neutral with
/// the source Q8_0 tensor (34-byte BlockQ8_0 row stride, 32 `qs` bytes per
/// block) so the pair ukernel's row iteration and prefetch distances are
/// unchanged.
///
/// Per weight row `r`:
/// * `row_scales[r] = dr = max_b(amax_b) / 127` (f32; the fp32 dequant of every
///   Q8_0 block `d_b` and `q_b` is exact, so `amax` is computed on exact data),
/// * `bytes[r * row_len + b * 34 + 2 + k] = round(d_b * q_b / dr) + 128` as u8
///   (values 1..=255 by construction; a zero row requants to all-128 with
///   `dr == 0`),
/// * the 2-byte f16 `d` slot per block is PRESERVED VERBATIM from the source
///   tensor but is NOT consumed by any rowq8 consumer -- it exists only to keep
///   the byte layout bit-compatible with BlockQ8_0 indexing (nothing reads it
///   as a scale, so no stale-scale hazard).
///
/// Only WEIGHT rows are requantized here. Activations keep per-BLOCK Q8_1 scales
/// (`BlockQ8_1Pair.dx_pair`) unchanged -- per-token/proxied activation requant
/// is precision-unsound on this model and is NOT used.
///
/// Kernel op-economy motivation: the pair ukernel's fp chain
/// (16 cvt + 16 mul + 16 fma = 48 fp ZMM ops/block) binds; with a row-constant
/// `dr` the `mul(dw_b, dx)` per (row, pair) block collapses into ONE final
/// scalar multiply by `dr` per (row, pair) -- 32 fp ops/block -- and the 4
/// `xor`s per block vanish because the bytes are already in the u8+128 view
/// that the XOR used to produce. The `nc` bias correction is byte-identical in
/// BOTH encodings (u8+128 byte == XOR-view byte for every q' in [-127,127]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CanonicalFormat {
    /// u8+128, 34 B per 32-elem block (per-row f32 scale, fp-chain collapsed
    /// pair ukernel); canonical 8-bit form.
    U8128,
}

/// Format footprint summary: `U8128` = 1.0625 B/elem payload block layout.
#[derive(Debug)]
pub struct Rowq8PairWeights {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Per-row requant bytes; `U8128`: `len() == out_dim * (in_dim / 32) * 34`
    /// (u8+128 block layout, d slots dead).
    pub bytes: Rowq8Bytes,
    /// Per-row f32 scales (`out_dim` entries).
    pub row_scales: Rowq8Scales,
    /// Cache flavor (dispatch key for the pair ukernel variant).
    pub format: CanonicalFormat,
    /// Compact 128-byte tetrad panel (`Rowq8`): optional per-TETRAD
    /// contiguous relocation of the `U8128` `qs` payload (dead 2-byte `f16` `d`
    /// slot stripped). Layout, per 4-row tetrad `t` (an independent contiguous
    /// region of `n_blocks * 128` bytes; tetrads themselves may be laid back to
    /// back in one allocation):
    ///   dst[(t * n_blocks + b) * 128 + lane * 32 .. +32] == src[row 4t+lane,
    ///   block b's 32-byte qs payload]
    /// i.e. block(b)-var-major inside the tetrad: all four rows' block-b
    /// records lie 128 bytes back to back (exact 2 cache lines, 0% split loads),
    /// so the ukernel's 4 lane loads per block come from one sequential run
    /// instead of 4 strided rows (restores the stream prefetcher's per-tetrad
    /// linearity). Every loaded `qs` byte is a verbatim relocation of the
    /// row-major record, so the panel kernel loads the identical bytes into the
    /// identical registers -> bit-identical output (asserted by the committed
    /// parity test). `None` = unpacked; the rowq8 pair dispatch falls back to
    /// the 4-pointer ukernel. Engine view assembly packs the panel exactly once
    /// per cached weight entry (weights-prep), so no interior mutability is
    /// needed here.
    pub tetrad_panel: Option<Rowq8TetradPanel>,
}

/// Backing store for pre-packed tetrad panels in heap RAM or zero-copy `.geru` mmap/RAM slices.
#[derive(Debug, Clone)]
pub enum Rowq8TetradPanel {
    Ram(std::sync::Arc<Vec<u8>>),
    MmapSlice {
        mmap: std::sync::Arc<memmap2::Mmap>,
        start: usize,
        len: usize,
    },
    RamSlice {
        ram: std::sync::Arc<Vec<u8>>,
        start: usize,
        len: usize,
    },
}

impl Rowq8TetradPanel {
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Ram(v) => v.as_slice(),
            Self::MmapSlice { mmap, start, len } => &mmap[*start..*start + *len],
            Self::RamSlice { ram, start, len } => &ram[*start..*start + *len],
        }
    }
}

/// Pre-biased (`qs + 128` `u8`) 4-row tetrad panel with exact per-32-element `f16` block scales
/// (`Blockq8`), persisted in `<model>.geru` for `ffn_gate` and `ffn_up`.
///
/// Layout for `[in_dim, out_dim]` (`n_blocks = in_dim / 32`, `tetrads = out_dim / 4`):
/// - `tetrad_panel` (`tetrads * n_blocks * 128` bytes, 4096B page-aligned -> 64B cacheline-aligned):
///   `panel[(t * n_blocks + b) * 128 + lane * 32 .. +32]` holds `(q_i8 + 128) as u8`.
/// - `block_scales` (`tetrads * n_blocks * 8` bytes, 8B-aligned immediately after `tetrad_panel`):
///   `scales[(t * n_blocks + b) * 8 .. +8]` holds `[d0_f16, d1_f16, d2_f16, d3_f16]: [u16; 4]` LE.
///
/// Total byte footprint = `out_dim * n_blocks * 34` bytes (100% byte-size-identical to `Q8_0`).
#[derive(Debug, Clone)]
pub struct Blockq8PanelWeights {
    pub in_dim: usize,
    pub out_dim: usize,
    pub tetrad_panel: Rowq8TetradPanel,
    pub block_scales: Rowq8TetradPanel,
}

/// One tetrad's block-scale step in `Blockq8PanelWeights::block_scales`: 4 `f16` scales = 8 bytes.
pub const BLOCKQ8_SCALES_STEP_BYTES: usize = 8;

impl Blockq8PanelWeights {
    #[inline]
    pub fn n_blocks(&self) -> usize {
        self.in_dim.div_ceil(32)
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.in_dim.div_ceil(32) * 34
    }

    #[inline]
    pub fn panel_bytes(&self) -> &[u8] {
        self.tetrad_panel.as_slice()
    }

    #[inline]
    pub fn scales_bytes(&self) -> &[u8] {
        self.block_scales.as_slice()
    }
}

/// Auxiliary precomputed signed `i8` weight-sum layout appended after `UnifiedI8Row` (`10`)
/// or `UnifiedI8RowG128Aux` (`11`) 16x32 GPU/CPU unified weight tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnifiedAuxKind {
    /// `[i32; out_dim]` LE per-row weight sums (`UnifiedI8Row`, encoding `10`).
    RowI32,
    /// `[i16; out_dim * (in_dim / 128)]` LE row-major group-128 weight sums (`UnifiedI8RowG128Aux`, encoding `11`).
    Group128I16,
}

/// Zero-copy CPU+GPU unified quantized weight view backed directly by `.geru` mmap slices (`0` copies).
///
/// Layout per 16-row tile (`tile_stride = 64 + 16 * in_dim`, `n_tiles = out_dim / 16`):
/// - `tile[0..64]`: `[f32; 16]` LE per-row scales.
/// - `tile[64..tile_stride]`: `(in_dim / 32)` blocks of `512 B` (`16` rows x `32` signed `i8`),
///   so any 4-row tetrad `sub_t in 0..4` inside block `b` occupies `128` contiguous bytes at
///   `tile_body + b * 512 + sub_t * 128`.
#[derive(Debug, Clone)]
pub struct UnifiedI8RowWeights {
    pub in_dim: usize,
    pub out_dim: usize,
    pub aux_kind: UnifiedAuxKind,
    pub panel: Rowq8TetradPanel,
    pub aux: Rowq8TetradPanel,
}

impl UnifiedI8RowWeights {
    #[inline]
    pub fn tile_stride(&self) -> usize {
        64 + 16 * self.in_dim
    }

    #[inline]
    pub fn n_blocks(&self) -> usize {
        self.in_dim / 32
    }

    #[inline]
    pub fn k_groups(&self) -> usize {
        self.in_dim / 128
    }

    #[inline]
    pub fn panel_bytes(&self) -> &[u8] {
        self.panel.as_slice()
    }

    #[inline]
    pub fn aux_bytes(&self) -> &[u8] {
        self.aux.as_slice()
    }

    /// Returns a pointer to tile `tile_idx`'s 64-byte inline `[f32; 16]` row scales.
    ///
    /// # Safety
    /// Caller must ensure `tile_idx < self.out_dim / 16` and `self.panel_bytes().len() >= (tile_idx + 1) * self.tile_stride()`.
    #[inline]
    pub unsafe fn tile_scales_ptr(&self, tile_idx: usize) -> *const f32 {
        debug_assert!(tile_idx < self.out_dim / 16);
        // SAFETY: caller guarantees `tile_idx` is in bounds of `self.panel_bytes()`.
        unsafe { self.panel_bytes().as_ptr().add(tile_idx * self.tile_stride()) as *const f32 }
    }

    /// Returns a pointer to tile `tile_idx`'s signed `i8` K-block body (`panel + tile_idx * tile_stride + 64`).
    ///
    /// # Safety
    /// Caller must ensure `tile_idx < self.out_dim / 16` and `self.panel_bytes().len() >= (tile_idx + 1) * self.tile_stride()`.
    #[inline]
    pub unsafe fn tile_body_ptr(&self, tile_idx: usize) -> *const u8 {
        debug_assert!(tile_idx < self.out_dim / 16);
        // SAFETY: caller guarantees `tile_idx` is in bounds of `self.panel_bytes()`.
        unsafe { self.panel_bytes().as_ptr().add(tile_idx * self.tile_stride() + 64) }
    }

    /// Returns `[i32; out_dim]` zero-copy slice if `aux` is `RowI32` and 4-byte aligned on LE host.
    #[inline]
    pub fn row_sums_i32(&self) -> Option<&[i32]> {
        if self.aux_kind != UnifiedAuxKind::RowI32 || !cfg!(target_endian = "little") {
            return None;
        }
        let aux = self.aux_bytes();
        if aux.len() < self.out_dim.checked_mul(4)? {
            return None;
        }
        if aux.as_ptr().align_offset(std::mem::align_of::<i32>()) != 0 {
            return None;
        }
        // SAFETY: alignment, length, and little-endianness verified above.
        Some(unsafe { std::slice::from_raw_parts(aux.as_ptr() as *const i32, self.out_dim) })
    }

    /// Returns `[i16; out_dim * k_groups]` zero-copy slice if `aux` is `Group128I16` and 2-byte aligned on LE host.
    #[inline]
    pub fn group_sums_i16(&self) -> Option<&[i16]> {
        if self.aux_kind != UnifiedAuxKind::Group128I16 || !cfg!(target_endian = "little") {
            return None;
        }
        let n_elems = self.out_dim.checked_mul(self.k_groups())?;
        let aux = self.aux_bytes();
        if aux.len() < n_elems.checked_mul(2)? {
            return None;
        }
        if aux.as_ptr().align_offset(std::mem::align_of::<i16>()) != 0 {
            return None;
        }
        // SAFETY: alignment, length, and little-endianness verified above.
        Some(unsafe { std::slice::from_raw_parts(aux.as_ptr() as *const i16, n_elems) })
    }

    /// Reads 4 consecutive row scales (`sub_t * 4 .. sub_t * 4 + 4`) inside tile `tile_idx` safely regardless of alignment.
    #[inline]
    pub fn tile_row_scales_4(&self, tile_idx: usize, sub_t: usize) -> [f32; 4] {
        let base = tile_idx * self.tile_stride() + sub_t * 16;
        let b = &self.panel_bytes()[base..base + 16];
        [
            f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            f32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            f32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            f32::from_le_bytes([b[12], b[13], b[14], b[15]]),
        ]
    }

    /// Reads 4 consecutive `i32` row sums (`row_base .. row_base + 4`) safely regardless of alignment.
    #[inline]
    pub fn row_sums_4(&self, row_base: usize) -> [i32; 4] {
        if let Some(s) = self.row_sums_i32() {
            return [s[row_base], s[row_base + 1], s[row_base + 2], s[row_base + 3]];
        }
        let aux = self.aux_bytes();
        let off = row_base * 4;
        [
            i32::from_le_bytes([aux[off], aux[off + 1], aux[off + 2], aux[off + 3]]),
            i32::from_le_bytes([aux[off + 4], aux[off + 5], aux[off + 6], aux[off + 7]]),
            i32::from_le_bytes([aux[off + 8], aux[off + 9], aux[off + 10], aux[off + 11]]),
            i32::from_le_bytes([aux[off + 12], aux[off + 13], aux[off + 14], aux[off + 15]]),
        ]
    }

    /// Reads one `i16` group128 sum `(row, g)` safely regardless of alignment.
    #[inline]
    pub fn group_sum_i16(&self, row: usize, g: usize) -> i16 {
        let kg = self.k_groups();
        if let Some(s) = self.group_sums_i16() {
            return s[row * kg + g];
        }
        let aux = self.aux_bytes();
        let off = (row * kg + g) * 2;
        i16::from_le_bytes([aux[off], aux[off + 1]])
    }
}

/// Panel geometry constants (`CanonicalFormat::U8128` block records).
/// Compact 128-byte aligned tetrad panels: exactly 32 bytes per lane
/// (dead 2-byte f16 scale stripped), 128 bytes per 4-row tetrad block (0% split cachelines).
pub const ROWQ8_PANEL_REC_BYTES: usize = 32;

/// One tetrad's block step in the panel: 4 rows' 32-byte records back to back (128 bytes = 2 cache lines).
pub const ROWQ8_PANEL_LANE_STEP_BYTES: usize = 4 * ROWQ8_PANEL_REC_BYTES;

impl Rowq8PairWeights {
    /// Weight-row stride within `bytes` for this format.
    pub fn row_bytes(&self) -> usize {
        match self.format {
            CanonicalFormat::U8128 => self.in_dim.div_ceil(32) * 34,
        }
    }

    /// Per-row requant scale `dr` (row-scale multiplier of the collapsed fp
    /// chain epilogue).
    #[inline]
    pub fn row_dr(&self, row: usize) -> f32 {
        match self.format {
            CanonicalFormat::U8128 => self.row_scales.as_slice()[row],
        }
    }

    /// Byte length of the per-row scale side table (persisted payload).
    pub fn scales_bytes(&self) -> usize {
        4 * self.scale_floats()
    }

    /// Number of f32 entries in the per-row scale side table.
    pub fn scale_floats(&self) -> usize {
        match self.format {
            CanonicalFormat::U8128 => self.out_dim,
        }
    }

    /// Byte length of the packed tetrad panel for the entry (`None`-shaped
    /// when the format / geometry is not panel-eligible).
    pub fn tetrad_panel_len(&self) -> Option<usize> {
        if self.format != CanonicalFormat::U8128 || self.in_dim % 32 != 0 || self.out_dim % 4 != 0 {
            return None;
        }
        let n_blocks = self.in_dim / 32;
        (self.out_dim / 4)
            .checked_mul(n_blocks)?
            .checked_mul(ROWQ8_PANEL_LANE_STEP_BYTES)
    }

    /// Pack ONCE (weights-prep): relocates every `U8128` block record of
    /// `bytes` into the per-tetrad contiguous panel (see the field docs).
    /// Parallel over tetrad chunks on the global thread pool (the same
    /// task protocol as [`requant_q8_0_to_rowq8`]); idempotent; a no-op
    /// `Ok(())` for ineligible geometries (panel stays `None`
    /// and dispatch keeps the 4-pointer ukernel).
    pub fn pack_tetrad_panel(&mut self, num_threads: usize) -> Result<(), GeruError> {
        if self.tetrad_panel.is_some() {
            return Ok(());
        }
        let Some(panel_len) = self.tetrad_panel_len() else {
            // Ineligible geometry: keep the 4-pointer fallback.
            return Ok(());
        };
        let n_blocks = self.in_dim / 32;
        let row_bytes = self.row_bytes();
        let expected_src_bytes = self
            .out_dim
            .checked_mul(row_bytes)
            .ok_or_else(|| GeruError::Custom("Rowq8PairWeights::pack_tetrad_panel size overflow".into()))?;
        if self.bytes.as_slice().len() < expected_src_bytes {
            return Err(GeruError::DimensionMismatch {
                expected: vec![expected_src_bytes as u64],
                actual: vec![self.bytes.as_slice().len() as u64],
                context: "Rowq8PairWeights::pack_tetrad_panel source bytes too short".to_string(),
            });
        }
        let src = self.bytes.as_slice().as_ptr() as usize;
        let mut panel: Vec<u8> = vec![0u8; panel_len];
        let dst_ptr = panel.as_mut_ptr() as usize;

        let num_threads = global_thread_pool().effective_worker_count(num_threads).min(MAX_STACK_TASKS);
        let tetrads = self.out_dim / 4;
        let chunk_tetrads = tetrads.div_ceil(num_threads);
        let mut tasks: [Option<_>; MAX_STACK_TASKS] = std::array::from_fn(|_| None);
        let mut task_count = 0usize;
        for t_i in 0..num_threads {
            let t0 = t_i * chunk_tetrads;
            let t1 = (t0 + chunk_tetrads).min(tetrads);
            if t0 >= t1 {
                break;
            }
            tasks[task_count] = Some(move || {
                for t in t0..t1 {
                    let dst_tet = (t * n_blocks) * ROWQ8_PANEL_LANE_STEP_BYTES;
                    for lane in 0..4 {
                        let src_row = src + (t * 4 + lane) * row_bytes;
                        let dst_row = dst_ptr + dst_tet + lane * ROWQ8_PANEL_REC_BYTES;
                        for b in 0..n_blocks {
                            // SAFETY: raw slice-derived pointers into the
                            // caller-owned source payload and the locally
                            // owned panel; every block record index is within
                            // the bounds established above, the tasks write
                            // disjoint record windows, and the panel Vec
                            // outlives the synchronous task batch.
                            let srcrec = unsafe {
                                std::slice::from_raw_parts(
                                    (src_row + b * 34 + 2) as *const u8,
                                    ROWQ8_PANEL_REC_BYTES,
                                )
                            };
                            // SAFETY: `dst_row + b * ROWQ8_PANEL_LANE_STEP_BYTES` lies within an owned disjoint output panel slice.
                            let dstrec = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (dst_row + b * ROWQ8_PANEL_LANE_STEP_BYTES) as *mut u8,
                                    ROWQ8_PANEL_REC_BYTES,
                                )
                            };
                            dstrec.copy_from_slice(srcrec);
                        }
                    }
                }
            });
            task_count += 1;
        }
        global_thread_pool().execute_batch_scoped_slice(&mut tasks[..task_count])?;
        self.tetrad_panel = Some(Rowq8TetradPanel::Ram(std::sync::Arc::new(panel)));
        self.bytes = Rowq8Bytes::from_ram(Vec::new());
        Ok(())
    }

    /// Accessor mirroring `bytes`: the packed panel slice when present.
    pub fn tetrad_panel_bytes(&self) -> Option<&[u8]> {
        self.tetrad_panel.as_ref().map(|v| v.as_slice())
    }

    /// Active weight payload slice (`tetrad_panel` when packed, otherwise `bytes`).
    #[inline]
    pub fn payload_bytes(&self) -> &[u8] {
        self.tetrad_panel_bytes().unwrap_or_else(|| self.bytes.as_slice())
    }
}

/// Co-owned requant weight/scale views built in RAM heap.
/// A `Rowq8PairWeights` handed to the pair ukernel borrows NOTHING: the
/// `Arc` backing lives inside the view, so cache-to-ukernel lifetimes stay
/// trivially sound.
#[derive(Debug)]
pub enum Rowq8Backing {
    /// Built this process (owned heap allocation).
    Ram(Arc<Vec<u8>>),
}

impl Rowq8Backing {
    /// Raw byte slice of the whole backing.
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Rowq8Backing::Ram(v) => v.as_slice(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Rowq8Bytes {
    payload: std::sync::Arc<Rowq8Backing>,
    start: usize,
    len: usize,
}

#[derive(Debug, Clone)]
enum Rowq8ScalesInner {
    Owned(std::sync::Arc<Vec<f32>>),
    MmapSlice {
        mmap: std::sync::Arc<memmap2::Mmap>,
        byte_offset: usize,
        len: usize,
    },
    RamSlice {
        ram: std::sync::Arc<Vec<u8>>,
        byte_offset: usize,
        len: usize,
    },
}

/// Safe encapsulated scale storage for `Rowq8PairWeights` (zero-copy `mmap`/RAM or owned `Vec<f32>`).
#[derive(Debug, Clone)]
pub struct Rowq8Scales {
    inner: Rowq8ScalesInner,
}

impl Rowq8Scales {
    /// Owned-heap variant (fresh build).
    pub fn from_owned(v: Vec<f32>) -> Self {
        Self {
            inner: Rowq8ScalesInner::Owned(std::sync::Arc::new(v)),
        }
    }

    /// Validated zero-copy `f32` view over `mmap[byte_offset .. byte_offset + len * 4]`.
    pub(crate) fn from_mmap_bytes(
        mmap: std::sync::Arc<memmap2::Mmap>,
        byte_offset: usize,
        len: usize,
    ) -> Option<Self> {
        let byte_len = len.checked_mul(std::mem::size_of::<f32>())?;
        let end = byte_offset.checked_add(byte_len)?;
        let slice = mmap.get(byte_offset..end)?;
        if slice.as_ptr().align_offset(std::mem::align_of::<f32>()) != 0 {
            return None;
        }
        Some(Self {
            inner: Rowq8ScalesInner::MmapSlice {
                mmap,
                byte_offset,
                len,
            },
        })
    }

    /// Validated zero-copy `f32` view over `ram[byte_offset .. byte_offset + len * 4]`.
    pub(crate) fn from_ram_bytes(
        ram: std::sync::Arc<Vec<u8>>,
        byte_offset: usize,
        len: usize,
    ) -> Option<Self> {
        let byte_len = len.checked_mul(std::mem::size_of::<f32>())?;
        let end = byte_offset.checked_add(byte_len)?;
        let slice = ram.get(byte_offset..end)?;
        if slice.as_ptr().align_offset(std::mem::align_of::<f32>()) != 0 {
            return None;
        }
        Some(Self {
            inner: Rowq8ScalesInner::RamSlice {
                ram,
                byte_offset,
                len,
            },
        })
    }

    pub fn as_slice(&self) -> &[f32] {
        match &self.inner {
            Rowq8ScalesInner::Owned(v) => v.as_slice(),
            Rowq8ScalesInner::MmapSlice {
                mmap,
                byte_offset,
                len,
            } => {
                if *len == 0 {
                    return &[];
                }
                // SAFETY: `from_mmap_bytes` verified `[byte_offset .. byte_offset + len * 4]`
                // bounds and `align_of::<f32>()` alignment against the immutable `Arc<Mmap>`.
                unsafe {
                    std::slice::from_raw_parts(
                        mmap.as_ptr().add(*byte_offset) as *const f32,
                        *len,
                    )
                }
            }
            Rowq8ScalesInner::RamSlice {
                ram,
                byte_offset,
                len,
            } => {
                if *len == 0 {
                    return &[];
                }
                // SAFETY: `from_ram_bytes` verified `[byte_offset .. byte_offset + len * 4]`
                // bounds and `align_of::<f32>()` alignment against the immutable `Arc<Vec<u8>>`.
                unsafe {
                    std::slice::from_raw_parts(
                        ram.as_ptr().add(*byte_offset) as *const f32,
                        *len,
                    )
                }
            }
        }
    }
}

impl Rowq8Bytes {
    /// Owned-heap variant (fresh build).
    pub fn from_ram(v: Vec<u8>) -> Self {
        let len = v.len();
        Rowq8Bytes { payload: std::sync::Arc::new(Rowq8Backing::Ram(Arc::new(v))), start: 0, len }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn as_slice(&self) -> &[u8] {
        match self.payload.as_ref() {
            Rowq8Backing::Ram(v) => &v[self.start..self.start + self.len],
        }
    }
}

/// Requantizes a Q8_0 weight tensor `w_bytes` (`out_dim` rows x `in_dim`
/// columns) into [`Rowq8PairWeights`]. Parallel over rows using the global
/// thread pool (same disjoint row-range protocol as `quantize_matrix_q8_1`).
pub fn requant_q8_0_to_rowq8(
    w_bytes: &[u8],
    in_dim: usize,
    out_dim: usize,
    weight_name: &str,
    num_threads: usize,
) -> Result<Rowq8PairWeights, GeruError> {
    if in_dim == 0 || out_dim == 0 || in_dim % 32 != 0 {
        return Err(GeruError::Custom(format!(
            "requant_q8_0_to_rowq8: unsupported dims in_dim={in_dim} out_dim={out_dim}"
        )));
    }
    let n_blocks = in_dim.div_ceil(32);
    let row_len = n_blocks
        .checked_mul(34)
        .ok_or_else(|| GeruError::Custom(format!("requant_q8_0_to_rowq8({weight_name}): row_len overflow")))?;
    let total_w_bytes = out_dim
        .checked_mul(row_len)
        .ok_or_else(|| GeruError::Custom(format!("requant_q8_0_to_rowq8({weight_name}): total_w_bytes overflow")))?;
    if w_bytes.len() < total_w_bytes {
        return Err(GeruError::Custom(format!(
            "requant_q8_0_to_rowq8({weight_name}): bytes too short ({} < {})",
            w_bytes.len(),
            total_w_bytes
        )));
    }

    let mut bytes = vec![0u8; total_w_bytes];
    let mut row_scales = vec![0.0f32; out_dim];

    let num_threads = global_thread_pool().effective_worker_count(num_threads).min(MAX_STACK_TASKS);
    let chunk_rows = out_dim.div_ceil(num_threads);
    let mut tasks: [Option<_>; MAX_STACK_TASKS] = std::array::from_fn(|_| None);
    let mut task_count = 0usize;
    let err_slot = Mutex::new(None::<GeruError>);
    let in_ptr = w_bytes.as_ptr() as usize;
    let out_ptr = bytes.as_mut_ptr() as usize;
    let scales_ptr = row_scales.as_mut_ptr() as usize;
    for t in 0..num_threads {
        let r0 = t * chunk_rows;
        let r1 = (r0 + chunk_rows).min(out_dim);
        if r0 >= r1 {
            break;
        }
        let err_ref = &err_slot;
        tasks[task_count] = Some(move || {
            let chunk_len = r1 - r0;
            // SAFETY: disjoint `[r0..r1)` row subranges across worker threads.
            let in_rows = unsafe {
                std::slice::from_raw_parts((in_ptr as *const u8).add(r0 * row_len), chunk_len * row_len)
            };
            // SAFETY: disjoint `[r0..r1)` output row subranges across worker threads.
            let out_rows = unsafe {
                std::slice::from_raw_parts_mut((out_ptr as *mut u8).add(r0 * row_len), chunk_len * row_len)
            };
            // SAFETY: disjoint `[r0..r1)` scale subranges across worker threads.
            let out_scales = unsafe {
                std::slice::from_raw_parts_mut((scales_ptr as *mut f32).add(r0), chunk_len)
            };
            for local_r in 0..chunk_len {
                if err_ref.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_some() {
                    return;
                }
                out_scales[local_r] = requant_q8_0_row(
                    &in_rows[local_r * row_len..(local_r + 1) * row_len],
                    &mut out_rows[local_r * row_len..(local_r + 1) * row_len],
                    row_len,
                );
            }
        });
        task_count += 1;
    }
    global_thread_pool().execute_batch_scoped_slice(&mut tasks[..task_count])?;
    if let Some(err) = err_slot.into_inner().unwrap_or_else(|p| p.into_inner()) {
        return Err(err);
    }

    Ok(Rowq8PairWeights {
        in_dim,
        out_dim,
        bytes: Rowq8Bytes::from_ram(bytes),
        row_scales: Rowq8Scales::from_owned(row_scales),
        format: CanonicalFormat::U8128,
        tetrad_panel: None,
    })
}

/// Requantizes a Q8_0 weight tensor `w_bytes` (`out_dim` rows x `in_dim` columns)
/// directly into a packed 4-row tetrad panel [`Rowq8PairWeights`] in a single pass
/// when `out_dim % 4 == 0`, avoiding the intermediate `rq.bytes` heap allocation.
pub fn requant_q8_0_to_rowq8_panel(
    w_bytes: &[u8],
    in_dim: usize,
    out_dim: usize,
    weight_name: &str,
    num_threads: usize,
) -> Result<Rowq8PairWeights, GeruError> {
    if in_dim == 0 || out_dim == 0 || in_dim % 32 != 0 {
        return Err(GeruError::Custom(format!(
            "requant_q8_0_to_rowq8_panel: unsupported dims in_dim={in_dim} out_dim={out_dim}"
        )));
    }
    if out_dim % 4 != 0 {
        return requant_q8_0_to_rowq8(w_bytes, in_dim, out_dim, weight_name, num_threads);
    }
    let n_blocks = in_dim / 32;
    let row_len = n_blocks
        .checked_mul(34)
        .ok_or_else(|| GeruError::Custom(format!("requant_q8_0_to_rowq8_panel({weight_name}): row_len overflow")))?;
    let total_w_bytes = out_dim
        .checked_mul(row_len)
        .ok_or_else(|| GeruError::Custom(format!("requant_q8_0_to_rowq8_panel({weight_name}): total_w_bytes overflow")))?;
    if w_bytes.len() < total_w_bytes {
        return Err(GeruError::Custom(format!(
            "requant_q8_0_to_rowq8_panel({weight_name}): bytes too short ({} < {})",
            w_bytes.len(),
            total_w_bytes
        )));
    }

    let tetrads = out_dim / 4;
    let panel_len = tetrads
        .checked_mul(n_blocks)
        .and_then(|v| v.checked_mul(ROWQ8_PANEL_LANE_STEP_BYTES))
        .ok_or_else(|| GeruError::Custom(format!("requant_q8_0_to_rowq8_panel({weight_name}): panel_len overflow")))?;
    let mut panel = vec![0u8; panel_len];
    let mut row_scales = vec![0.0f32; out_dim];

    let num_threads = global_thread_pool().effective_worker_count(num_threads).min(MAX_STACK_TASKS);
    let chunk_tetrads = tetrads.div_ceil(num_threads);
    let mut tasks: [Option<_>; MAX_STACK_TASKS] = std::array::from_fn(|_| None);
    let mut task_count = 0usize;
    let in_ptr = w_bytes.as_ptr() as usize;
    let panel_ptr = panel.as_mut_ptr() as usize;
    let scales_ptr = row_scales.as_mut_ptr() as usize;

    for t_i in 0..num_threads {
        let t0 = t_i * chunk_tetrads;
        let t1 = (t0 + chunk_tetrads).min(tetrads);
        if t0 >= t1 {
            break;
        }
        tasks[task_count] = Some(move || {
            let chunk_tetrads_n = t1 - t0;
            let row0 = t0 * 4;
            let chunk_rows = chunk_tetrads_n * 4;
            // SAFETY: disjoint tetrad and row-scale subranges `[t0..t1)` across worker threads.
            let in_rows = unsafe {
                std::slice::from_raw_parts((in_ptr as *const u8).add(row0 * row_len), chunk_rows * row_len)
            };
            // SAFETY: disjoint `[row0..row0 + chunk_rows)` scale subranges across worker threads.
            let out_scales = unsafe {
                std::slice::from_raw_parts_mut((scales_ptr as *mut f32).add(row0), chunk_rows)
            };
            for t in t0..t1 {
                let dst_tet = (t * n_blocks) * ROWQ8_PANEL_LANE_STEP_BYTES;
                // SAFETY: disjoint tetrad window `[dst_tet .. dst_tet + n_blocks * 128]` inside `panel`.
                let panel_tetrad = unsafe {
                    std::slice::from_raw_parts_mut(
                        (panel_ptr + dst_tet) as *mut u8,
                        n_blocks * ROWQ8_PANEL_LANE_STEP_BYTES,
                    )
                };
                for lane in 0..4 {
                    let local_r = (t - t0) * 4 + lane;
                    let row_in = &in_rows[local_r * row_len..(local_r + 1) * row_len];
                    let amax_row = super::quant_dequant::amax_q8_0_row(row_in, n_blocks);
                    let dr = amax_row / 127.0;
                    out_scales[local_r] = if dr.is_finite() { dr } else { 0.0 };
                    if dr == 0.0 || !dr.is_finite() {
                        for b in 0..n_blocks {
                            let off = b * ROWQ8_PANEL_LANE_STEP_BYTES + lane * ROWQ8_PANEL_REC_BYTES;
                            panel_tetrad[off..off + ROWQ8_PANEL_REC_BYTES].fill(128);
                        }
                    } else {
                        let idr = 1.0 / dr;
                        super::quant_dequant::requant_q8_0_row_to_panel_lane(
                            row_in,
                            n_blocks,
                            idr,
                            panel_tetrad,
                            lane,
                        );
                    }
                }
            }
        });
        task_count += 1;
    }
    global_thread_pool().execute_batch_scoped_slice(&mut tasks[..task_count])?;

    Ok(Rowq8PairWeights {
        in_dim,
        out_dim,
        bytes: Rowq8Bytes::from_ram(Vec::new()),
        row_scales: Rowq8Scales::from_owned(row_scales),
        format: CanonicalFormat::U8128,
        tetrad_panel: Some(Rowq8TetradPanel::Ram(std::sync::Arc::new(panel))),
    })
}

/// Requantizes ONE weight row in place. Returns the row scale `dr`.
/// Byte-math (matches the user-facing error bound asserted in the tests):
/// for every element, decoded `dr * q'` differs from the exact `d_b * q_b` by
/// at most `dr / 2 + dr * 1e-6` (round-to-nearest of the exact f32 quotient).
#[inline]
fn requant_q8_0_row(row_in: &[u8], row_out: &mut [u8], row_len: usize) -> f32 {
    let n_blocks = row_len / 34;
    let amax_row = super::quant_dequant::amax_q8_0_row(row_in, n_blocks);
    let dr = amax_row / 127.0;
    if dr == 0.0 || !dr.is_finite() {
        row_out[..row_len].copy_from_slice(&row_in[..row_len]);
        for b in 0..n_blocks {
            let off = b * 34 + 2;
            row_out[off..off + 32].fill(128);
        }
        return if dr.is_finite() { dr } else { 0.0 };
    }
    super::quant_dequant::requant_q8_0_row_with_inv_scale(row_in, row_out, n_blocks, 1.0 / dr);
    dr
}
