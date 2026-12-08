//! # Unified Byte-Ceiling Residency Solver (`--max-ram-mb` & `--max-vram-mb`)
//!
//! Converts user-facing byte ceilings (`Option<u64>` MiB, where `None` = `auto`)
//! into deterministic whole-layer residency plans across CPU and GPU:
//! - Strict `floor` whole-layer residency (never partial/fractional layers).
//! - Minimum-viable floor validation (`fixed + 1 * max_layer`) with clear MiB breakdown.
//! - Explicit synchronous 1-slot warning when `1.0 <= space < 2.0` layers.
//! - Inverse budget helpers (`budget_mb_for_target_cpu_layers` / `budget_mb_for_target_gpu_layers`)
//!   so benchmarks and parity verification drive bounded streaming exclusively via MiB ceilings.

use crate::gguf::LayerBlock;
use crate::memory::MAX_STREAM_SLOTS;
use crate::types::GgmlType;

const MIB: u64 = 1024 * 1024;

/// Maximum OS headroom reserved in `auto` CPU mode (capped at 25% of free RAM so small hosts
/// retain 75%+ of available memory).
pub const OS_RAM_HEADROOM_BYTES: u64 = 1024 * 1024 * 1024;

/// Fixed CPU runtime overhead (binary/code, tokenizer tables, thread-pool stacks, runtime structs).
pub const CPU_RUNTIME_BASE_BYTES: u64 = 32 * 1024 * 1024;

/// Fixed Host RAM overhead when running on GPU (tokenizer tables, pinned 1D norms, driver structs),
/// added to actual GPU pinned I/O + upload staging buffers.
pub const GPU_HOST_BASE_OVERHEAD_BYTES: u64 = 48 * 1024 * 1024;

/// Environment hard-off override (`GERU_STREAM=0`) disabling background SMT prefetch threads
/// for synchronous ablation. Default (unset / `1`) keeps async prefetch enabled.
#[inline]
pub fn stream_env_enabled() -> bool {
    crate::geru_env::flag_unset_means_on("GERU_STREAM")
}

#[inline]
fn align_up_4k(v: u64) -> u64 {
    v.saturating_add(4095) & !4095
}

/// Estimates fixed CPU Host RAM overhead from measured scratchpad, pinned 1D norms, and active
/// `token_embd` working pages (capped at 16 MiB for cold vocab row gathers).
#[inline]
pub fn estimate_cpu_fixed_ram_bytes(
    scratch_bytes: u64,
    pinned_norms_bytes: u64,
    token_embd_bytes: u64,
) -> u64 {
    CPU_RUNTIME_BASE_BYTES
        .saturating_add(scratch_bytes)
        .saturating_add(pinned_norms_bytes)
        .saturating_add(token_embd_bytes.min(16 * MIB))
}

/// Solved deterministic whole-layer residency plan for CPU execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuResidencyPlan {
    pub num_layers: usize,
    pub is_full_resident: bool,
    pub pinned_layers: usize,
    pub stream_slots: usize,
    /// `num_layers` when `is_full_resident`; otherwise `pinned_layers + stream_slots`.
    pub resident_layer_cap: usize,
    pub effective_budget_bytes: u64,
    pub fixed_overhead_bytes: u64,
    pub estimated_peak_ram_bytes: u64,
    pub min_viable_bytes: u64,
    pub min_async_bytes: u64,
    pub full_resident_bytes: u64,
    /// True when available memory only accommodates 1 synchronous layer slot (`stream_slots == 1`).
    pub sync_single_slot_warning: bool,
}

impl CpuResidencyPlan {
    /// Returns the argument to `MemoryMappedModel::set_resident_layer_cap` (`0` = all resident,
    /// `N > 0` = bounded `N`-layer streaming residency).
    #[inline]
    pub fn mmap_layer_cap(&self) -> usize {
        if self.is_full_resident {
            0
        } else {
            self.resident_layer_cap
        }
    }
}

/// Solves a deterministic whole-layer CPU residency plan from `max_ram_mb` (`None` = `auto`).
///
/// - Rejects any budget below `fixed_overhead_bytes + max_layer_bytes` (`min_viable_bytes`).
/// - Strictly floors partial space (e.g. `2.5` layers -> `2` whole layers = `0` pinned + `2` async).
/// - Emits `sync_single_slot_warning = true` when `1.0 <= space < 2.0` layers.
pub fn plan_cpu_layer_residency(
    max_ram_mb: Option<u64>,
    layer_bytes: &[u64],
    fixed_overhead_bytes: u64,
    stream_slots_cfg: usize,
    free_ram_bytes: u64,
) -> Result<CpuResidencyPlan, String> {
    let num_layers = layer_bytes.len();
    let aligned: Vec<u64> = layer_bytes
        .iter()
        .map(|&b| align_up_4k(b.max(4096)))
        .collect();
    let total_layer_bytes: u64 = aligned.iter().copied().fold(0u64, u64::saturating_add);
    let max_layer_bytes = aligned.iter().copied().max().unwrap_or(0);

    let min_viable_bytes = fixed_overhead_bytes.saturating_add(max_layer_bytes);
    let min_async_bytes = if num_layers <= 1 {
        min_viable_bytes
    } else {
        fixed_overhead_bytes.saturating_add(max_layer_bytes.saturating_mul(2))
    };
    let full_resident_bytes = fixed_overhead_bytes.saturating_add(total_layer_bytes);

    let mib_f = MIB as f64;

    if num_layers == 0 {
        let eff = match max_ram_mb {
            Some(0) => {
                return Err(
                    "--max-ram-mb must be a positive integer MiB value or 'auto' (got 0)"
                        .to_string(),
                );
            }
            Some(cap_mb) => {
                let cap_bytes = cap_mb.saturating_mul(MIB);
                if cap_bytes < fixed_overhead_bytes {
                    return Err(format!(
                        "--max-ram-mb {} MiB is below the minimum {:.1} MiB fixed CPU runtime/scratch RAM required.",
                        cap_mb,
                        fixed_overhead_bytes as f64 / mib_f,
                    ));
                }
                cap_bytes
            }
            None => {
                if free_ram_bytes > 0 {
                    let headroom = (free_ram_bytes / 4).min(OS_RAM_HEADROOM_BYTES);
                    free_ram_bytes.saturating_sub(headroom)
                } else {
                    fixed_overhead_bytes
                }
            }
        };
        return Ok(CpuResidencyPlan {
            num_layers: 0,
            is_full_resident: true,
            pinned_layers: 0,
            stream_slots: 0,
            resident_layer_cap: 0,
            effective_budget_bytes: eff,
            fixed_overhead_bytes,
            estimated_peak_ram_bytes: fixed_overhead_bytes,
            min_viable_bytes: fixed_overhead_bytes,
            min_async_bytes: fixed_overhead_bytes,
            full_resident_bytes: fixed_overhead_bytes,
            sync_single_slot_warning: false,
        });
    }

    let effective_budget_bytes = match max_ram_mb {
        Some(0) => {
            return Err(
                "--max-ram-mb must be a positive integer MiB value or 'auto' (got 0)".to_string(),
            );
        }
        Some(cap_mb) => {
            let cap_bytes = cap_mb.saturating_mul(MIB);
            if cap_bytes < min_viable_bytes {
                return Err(format!(
                    "--max-ram-mb {} MiB is below the minimum viable CPU working set:\n  \
                     Minimum viable (1 sync slot)  : {:.1} MiB ({:.1} MiB fixed runtime/scratch + {:.1} MiB largest layer)\n  \
                     Recommended async (2 slots)   : {:.1} MiB\n  \
                     Full resident (peak speed)    : {:.1} MiB (all {} layers)",
                    cap_mb,
                    min_viable_bytes as f64 / mib_f,
                    fixed_overhead_bytes as f64 / mib_f,
                    max_layer_bytes as f64 / mib_f,
                    min_async_bytes as f64 / mib_f,
                    full_resident_bytes as f64 / mib_f,
                    num_layers,
                ));
            }
            cap_bytes
        }
        None => {
            if free_ram_bytes > 0 {
                let headroom = (free_ram_bytes / 4).min(OS_RAM_HEADROOM_BYTES);
                let avail_auto = free_ram_bytes.saturating_sub(headroom);
                if avail_auto < min_viable_bytes {
                    return Err(format!(
                        "Available host RAM ({:.1} MiB free, {:.1} MiB after OS headroom) is below the minimum {:.1} MiB required for 1 streaming layer ({:.1} MiB fixed + {:.1} MiB layer).",
                        free_ram_bytes as f64 / mib_f,
                        avail_auto as f64 / mib_f,
                        min_viable_bytes as f64 / mib_f,
                        fixed_overhead_bytes as f64 / mib_f,
                        max_layer_bytes as f64 / mib_f,
                    ));
                }
                avail_auto
            } else {
                full_resident_bytes
            }
        }
    };

    let avail_for_layers = effective_budget_bytes.saturating_sub(fixed_overhead_bytes);
    if total_layer_bytes <= avail_for_layers {
        return Ok(CpuResidencyPlan {
            num_layers,
            is_full_resident: true,
            pinned_layers: num_layers,
            stream_slots: 0,
            resident_layer_cap: num_layers,
            effective_budget_bytes,
            fixed_overhead_bytes,
            estimated_peak_ram_bytes: full_resident_bytes,
            min_viable_bytes,
            min_async_bytes,
            full_resident_bytes,
            sync_single_slot_warning: false,
        });
    }

    let mut chosen_slots = stream_slots_cfg.clamp(2, MAX_STREAM_SLOTS).min(num_layers);
    while chosen_slots > 1
        && (chosen_slots as u64).saturating_mul(max_layer_bytes) > avail_for_layers
    {
        chosen_slots -= 1;
    }
    let ring_bytes = (chosen_slots as u64).saturating_mul(max_layer_bytes);
    let avail_pinned = avail_for_layers.saturating_sub(ring_bytes);

    let mut pinned_used = 0u64;
    let mut fit_k = 0usize;
    while fit_k < num_layers {
        let next = aligned[fit_k];
        if pinned_used.saturating_add(next) <= avail_pinned {
            pinned_used = pinned_used.saturating_add(next);
            fit_k += 1;
        } else {
            break;
        }
    }

    let overflow = num_layers.saturating_sub(fit_k);
    let stream_slots = chosen_slots.min(overflow.max(1));
    let resident_layer_cap = fit_k + stream_slots;
    let estimated_peak_ram_bytes = fixed_overhead_bytes
        .saturating_add(pinned_used)
        .saturating_add((stream_slots as u64).saturating_mul(max_layer_bytes));
    let sync_single_slot_warning = stream_slots == 1;

    Ok(CpuResidencyPlan {
        num_layers,
        is_full_resident: false,
        pinned_layers: fit_k,
        stream_slots,
        resident_layer_cap,
        effective_budget_bytes,
        fixed_overhead_bytes,
        estimated_peak_ram_bytes,
        min_viable_bytes,
        min_async_bytes,
        full_resident_bytes,
        sync_single_slot_warning,
    })
}

/// Computes the exact `--max-ram-mb` ceiling (in MiB) that makes [`plan_cpu_layer_residency`]
/// target `target_layers` resident layers (`>= num_layers` => full resident).
pub fn budget_mb_for_target_cpu_layers(
    layer_bytes: &[u64],
    fixed_overhead_bytes: u64,
    target_layers: usize,
    stream_slots_cfg: usize,
) -> u64 {
    let num_layers = layer_bytes.len();
    if num_layers == 0 {
        return fixed_overhead_bytes.div_ceil(MIB).max(1);
    }
    let aligned: Vec<u64> = layer_bytes
        .iter()
        .map(|&b| align_up_4k(b.max(4096)))
        .collect();
    let total_layer_bytes: u64 = aligned.iter().copied().fold(0u64, u64::saturating_add);
    let max_layer_bytes = aligned.iter().copied().max().unwrap_or(0);

    let layer_budget = if target_layers == 0 || target_layers >= num_layers {
        total_layer_bytes
    } else if target_layers == 1 {
        max_layer_bytes
    } else {
        let slots = stream_slots_cfg
            .clamp(2, MAX_STREAM_SLOTS)
            .min(target_layers)
            .min(num_layers);
        let pinned = target_layers.saturating_sub(slots);
        let pinned_sum: u64 = aligned[..pinned].iter().copied().fold(0u64, u64::saturating_add);
        pinned_sum.saturating_add((slots as u64).saturating_mul(max_layer_bytes))
    };

    fixed_overhead_bytes
        .saturating_add(layer_budget)
        .div_ceil(MIB)
        .max(1)
}

/// Computes the exact `--max-vram-mb` ceiling (in MiB) that makes `plan_gpu_layer_residency`
/// target `target_layers` VRAM-resident+ring layers (`0` or `>= num_layers` => full resident).
pub fn budget_mb_for_target_gpu_layers(
    layer_bytes: &[u64],
    non_layer_vram_bytes: u64,
    target_layers: usize,
    stream_slots_cfg: usize,
    allow_interleaved: bool,
) -> u64 {
    let num_layers = layer_bytes.len();
    if num_layers == 0 {
        return non_layer_vram_bytes.div_ceil(MIB).max(1);
    }
    let aligned: Vec<u64> = layer_bytes
        .iter()
        .map(|&b| align_up_4k(b.max(4096)))
        .collect();
    let total_aligned: u64 = aligned.iter().copied().fold(0u64, u64::saturating_add);
    let slot_stride = aligned.iter().copied().max().unwrap_or(4096);

    let needed_layer_vram = if target_layers == 0 || target_layers >= num_layers {
        total_aligned
    } else if target_layers == 1 {
        slot_stride
    } else {
        let slots = stream_slots_cfg
            .clamp(2, MAX_STREAM_SLOTS)
            .min(target_layers)
            .min(num_layers);
        let pinned = target_layers.saturating_sub(slots);
        let (is_pinned, _) =
            crate::gpu::build_layer_residency_schedule(num_layers, pinned, allow_interleaved);
        let pinned_sum: u64 = (0..num_layers)
            .filter(|&i| is_pinned[i])
            .map(|i| aligned[i])
            .fold(0u64, u64::saturating_add);
        pinned_sum.saturating_add((slots as u64).saturating_mul(slot_stride))
    };

    let graph_reserve_for = |cap_bytes: u64| -> u64 {
        (cap_bytes / 64)
            .clamp(16 * MIB, 32 * MIB)
            .min(cap_bytes / 8)
    };
    let fits_cap = |cap_mb: u64| -> bool {
        let cap_bytes = cap_mb.saturating_mul(MIB);
        let reserve = if target_layers == 0 || target_layers >= num_layers {
            graph_reserve_for(cap_bytes)
        } else {
            graph_reserve_for(cap_bytes)
        };
        cap_bytes
            .saturating_sub(non_layer_vram_bytes)
            .saturating_sub(reserve)
            >= needed_layer_vram
    };

    let mut mb = non_layer_vram_bytes
        .saturating_add(needed_layer_vram)
        .saturating_add(32 * MIB)
        .div_ceil(MIB)
        .max(1);
    let max_mb = u64::MAX / MIB;
    while mb < max_mb && !fits_cap(mb) {
        mb = mb.saturating_add(1);
    }
    while mb > 1 && fits_cap(mb - 1) {
        mb -= 1;
    }
    mb
}

// Per-layer mass bookkeeping (tensor-desc measured, deduped by range union)

fn span_union_total(mut spans: Vec<(u64, u64)>) -> u64 {
    spans.sort_unstable();
    let mut total = 0u64;
    let mut cur: Option<(u64, u64)> = None;
    for (lo, hi) in spans {
        if lo >= hi {
            continue;
        }
        match cur {
            None => cur = Some((lo, hi)),
            Some((clo, chi)) => {
                if lo > chi {
                    total = total.saturating_add(chi - clo);
                    cur = Some((lo, hi));
                } else if hi > chi {
                    cur = Some((clo, hi));
                }
            }
        }
    }
    if let Some((clo, chi)) = cur {
        total = total.saturating_add(chi - clo);
    }
    total
}

/// One layer block's measured mass: union of that block's own spans.
pub fn layer_block_bytes(layer: &LayerBlock) -> u64 {
    span_union_total(vec![(
        layer.min_file_offset,
        layer.min_file_offset.saturating_add(layer.total_bytes as u64),
    )])
}

fn tensor_element_estimate(byte_len: u64, ty: GgmlType) -> u64 {
    let block_bytes = ty.block_bytes() as u64;
    let block_elems = ty.block_elements() as u64;
    if block_bytes == 0 || block_elems == 0 {
        return 0;
    }
    (byte_len / block_bytes).saturating_mul(block_elems)
}

fn layer_block_elements(layer: &LayerBlock) -> u64 {
    let descs: Vec<(&u64, GgmlType)> = [
        layer.attn_q.as_ref(),
        layer.attn_k.as_ref(),
        layer.attn_v.as_ref(),
        layer.attn_output.as_ref(),
        layer.ffn_gate.as_ref(),
        layer.ffn_up.as_ref(),
        layer.ffn_down.as_ref(),
    ]
    .iter()
    .flatten()
    .map(|d| (&d.byte_len, d.ggml_type))
    .chain(layer.other_tensors.values().map(|d| (&d.byte_len, d.ggml_type)))
    .collect();

    descs
        .iter()
        .map(|(len, ty)| tensor_element_estimate(**len, *ty))
        .fold(0u64, u64::saturating_add)
}

/// Per-layer mass table derived from tensor descriptors (deduped by range union).
#[derive(Debug, Clone, Default)]
pub struct LayerMassTable {
    pub layer_masses: Vec<u64>,
    pub layer_elements: Vec<u64>,
    pub prefix_bytes: Vec<u64>,
    pub suffix_bytes: Vec<u64>,
    pub model_elements: u64,
    pub model_bytes: u64,
}

impl LayerMassTable {
    pub fn build(layers: &[LayerBlock]) -> Self {
        let layer_masses: Vec<u64> = layers.iter().map(layer_block_bytes).collect();
        let layer_elements: Vec<u64> = layers.iter().map(layer_block_elements).collect();

        let all_spans: Vec<(u64, u64)> = layers
            .iter()
            .map(|l| {
                (
                    l.min_file_offset,
                    l.min_file_offset.saturating_add(l.total_bytes as u64),
                )
            })
            .collect();
        let model_bytes = span_union_total(all_spans.clone());

        let mut prefix_bytes = Vec::with_capacity(layers.len() + 1);
        let mut suffix_bytes = Vec::with_capacity(layers.len() + 1);
        prefix_bytes.push(0);
        suffix_bytes.push(model_bytes);
        for k in 1..=layers.len() {
            let rest: Vec<(u64, u64)> = all_spans.iter().skip(k).copied().collect();
            prefix_bytes.push(model_bytes - span_union_total(rest.clone()));
            suffix_bytes.push(span_union_total(rest));
        }

        let model_elements: u64 = layer_elements.iter().copied().fold(0u64, u64::saturating_add);
        Self {
            layer_masses,
            layer_elements,
            prefix_bytes,
            suffix_bytes,
            model_elements,
            model_bytes,
        }
    }
}

/// Parses Linux `/proc/meminfo` text preferring `MemAvailable:` over legacy `MemFree:`
/// (in Linux `/proc/meminfo`, `MemFree:` appears on line 2 *before* `MemAvailable:` on line 3,
/// so a first-line-wins match ignores reclaimable page cache).
#[cfg(any(target_os = "linux", test))]
fn parse_linux_meminfo_available_bytes(content: &str) -> Option<u64> {
    let parse_kib = |key: &str| -> Option<u64> {
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix(key) {
                let kb = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<u64>().ok())?;
                return Some(kb.saturating_mul(1024));
            }
        }
        None
    };
    parse_kib("MemAvailable:").or_else(|| parse_kib("MemFree:"))
}

/// Probes actual free physical RAM via OS APIs (never assumed). Returns bytes, or `0` on failure.
pub fn probe_free_ram() -> u64 {
    #[cfg(windows)]
    // SAFETY: Win32 `GlobalMemoryStatusEx` writes a single `MEMORYSTATUSEX` struct.
    unsafe {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut status = MEMORYSTATUSEX {
            dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
            ..std::mem::zeroed()
        };
        if GlobalMemoryStatusEx(&mut status) != 0 {
            return status.ullAvailPhys;
        }
        0
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(content) = std::fs::read_to_string("/proc/meminfo") {
            if let Some(bytes) = parse_linux_meminfo_available_bytes(&content) {
                return bytes;
            }
        }
        // SAFETY: `libc::sysinfo` is a plain C struct initialized before syscall writes into `&mut info`.
        unsafe {
            let mut info: libc::sysinfo = std::mem::zeroed();
            if libc::sysinfo(&mut info) == 0 {
                return (info.freeram as u64).saturating_mul(info.mem_unit as u64);
            }
        }
        0
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1024 * 1024;
    const GB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn cpu_residency_floor_and_fractional_layer_semantics() {
        let layers = vec![100 * MB; 10];
        let fixed = 200 * MB;

        // 1) Below 1 layer (< 300 MiB) -> Err with exact breakdown
        let err = plan_cpu_layer_residency(Some(299), &layers, fixed, 2, 16 * GB)
            .expect_err("must reject <1 layer");
        assert!(err.contains("Minimum viable"));
        assert!(err.contains("300.0 MiB"));

        // 2) Zero cap -> Err
        assert!(plan_cpu_layer_residency(Some(0), &layers, fixed, 2, 16 * GB).is_err());

        // 3) 1.5 layers (200 + 150 = 350 MiB) -> strictly 1 sync slot + warning
        let p_15 = plan_cpu_layer_residency(Some(350), &layers, fixed, 2, 16 * GB)
            .expect("1.5 layers fits 1 sync slot");
        assert!(!p_15.is_full_resident);
        assert_eq!(p_15.pinned_layers, 0);
        assert_eq!(p_15.stream_slots, 1);
        assert_eq!(p_15.resident_layer_cap, 1);
        assert!(p_15.sync_single_slot_warning);

        // 4) 2.5 layers (200 + 250 = 450 MiB) -> strictly 2 whole layers = 0 pinned + 2 async slots
        let p_25 = plan_cpu_layer_residency(Some(450), &layers, fixed, 2, 16 * GB)
            .expect("2.5 layers fits 2 async slots");
        assert!(!p_25.is_full_resident);
        assert_eq!(p_25.pinned_layers, 0);
        assert_eq!(p_25.stream_slots, 2);
        assert_eq!(p_25.resident_layer_cap, 2);
        assert!(!p_25.sync_single_slot_warning);

        // 5) 3.5 layers (200 + 350 = 550 MiB) -> 1 pinned + 2 async slots = 3 total
        let p_35 = plan_cpu_layer_residency(Some(550), &layers, fixed, 2, 16 * GB)
            .expect("3.5 layers fits 1 pinned + 2 async");
        assert!(!p_35.is_full_resident);
        assert_eq!(p_35.pinned_layers, 1);
        assert_eq!(p_35.stream_slots, 2);
        assert_eq!(p_35.resident_layer_cap, 3);

        // 6) 8.0 layers (200 + 800 = 1000 MiB) -> 6 pinned + 2 async slots = 8 total
        let p_8 = plan_cpu_layer_residency(Some(1000), &layers, fixed, 2, 16 * GB)
            .expect("8 layers");
        assert!(!p_8.is_full_resident);
        assert_eq!(p_8.pinned_layers, 6);
        assert_eq!(p_8.stream_slots, 2);
        assert_eq!(p_8.resident_layer_cap, 8);

        // 7) Full fit (200 + 1000 = 1200 MiB) -> all 10 resident, 0 ring slots
        let p_all = plan_cpu_layer_residency(Some(1200), &layers, fixed, 2, 16 * GB)
            .expect("full fit");
        assert!(p_all.is_full_resident);
        assert_eq!(p_all.pinned_layers, 10);
        assert_eq!(p_all.stream_slots, 0);
        assert_eq!(p_all.mmap_layer_cap(), 0);
    }

    #[test]
    fn cpu_uneven_moe_layers_and_inverse_roundtrip() {
        // Uneven MoE-like layer sizes: [16, 16, 256, 16, 128] MiB
        let layers = vec![16 * MB, 16 * MB, 256 * MB, 16 * MB, 128 * MB];
        let fixed = 64 * MB;

        // 2 async slots require 2 * max(256 MiB) = 512 MiB + 64 = 576 MiB.
        // At 330 MiB (330 - 64 - 256 = 10 < 16 MiB), 0 layers pin + 1 sync slot.
        let p_sync0 = plan_cpu_layer_residency(Some(330), &layers, fixed, 2, 16 * GB).unwrap();
        assert_eq!(p_sync0.stream_slots, 1);
        assert_eq!(p_sync0.pinned_layers, 0);
        assert!(p_sync0.sync_single_slot_warning);

        // At 400 MiB (400 - 64 - 256 = 80 MiB), small leading [16, 16] layers still pin
        // alongside the 1 sync slot (2 pinned + 1 sync slot).
        let p_sync = plan_cpu_layer_residency(Some(400), &layers, fixed, 2, 16 * GB).unwrap();
        assert_eq!(p_sync.stream_slots, 1);
        assert_eq!(p_sync.pinned_layers, 2);
        assert!(p_sync.sync_single_slot_warning);

        // Round-trip target=3 layers on uniform 96 MiB 36L model
        let qwen_layers = vec![96 * MB; 36];
        let mb_8 = budget_mb_for_target_cpu_layers(&qwen_layers, 128 * MB, 8, 2);
        let solved = plan_cpu_layer_residency(Some(mb_8), &qwen_layers, 128 * MB, 2, 32 * GB).unwrap();
        assert!(!solved.is_full_resident);
        assert_eq!(solved.resident_layer_cap, 8);
        assert_eq!(solved.pinned_layers, 6);
        assert_eq!(solved.stream_slots, 2);

        // Round-trip full fit
        let mb_all = budget_mb_for_target_cpu_layers(&qwen_layers, 128 * MB, 36, 2);
        let solved_all =
            plan_cpu_layer_residency(Some(mb_all), &qwen_layers, 128 * MB, 2, 32 * GB).unwrap();
        assert!(solved_all.is_full_resident);
    }

    #[test]
    fn auto_mode_respects_free_ram_and_headroom() {
        let layers = vec![100 * MB; 10]; // 1000 MiB
        let fixed = 100 * MB;
        // 16 GiB free -> plenty -> full resident
        let p_big = plan_cpu_layer_residency(None, &layers, fixed, 2, 16 * GB).unwrap();
        assert!(p_big.is_full_resident);

        // 800 MiB free -> headroom 200 MiB -> 600 MiB allowed -> 500 MiB for layers -> 3 pinned + 2 async
        let p_tight = plan_cpu_layer_residency(None, &layers, fixed, 2, 800 * MB).unwrap();
        assert!(!p_tight.is_full_resident);
        assert_eq!(p_tight.resident_layer_cap, 5);
        assert_eq!(p_tight.pinned_layers, 3);
        assert_eq!(p_tight.stream_slots, 2);

        // 150 MiB free -> headroom 37.5 MiB -> 112.5 MiB < 200 MiB min -> Err
        assert!(plan_cpu_layer_residency(None, &layers, fixed, 2, 150 * MB).is_err());
    }

    #[test]
    fn linux_meminfo_prefers_mem_available_over_mem_free() {
        // Real Linux `/proc/meminfo` places `MemFree:` before `MemAvailable:`.
        let proc_meminfo = "\
MemTotal:       32083244 kB
MemFree:         5767168 kB
MemAvailable:   31247564 kB
Buffers:           64000 kB
Cached:         25000000 kB
";
        assert_eq!(
            parse_linux_meminfo_available_bytes(proc_meminfo),
            Some(31_247_564 * 1024)
        );

        // Fallback to `MemFree:` only when `MemAvailable:` is absent.
        let legacy = "MemTotal:       8192000 kB\nMemFree:         2048000 kB\n";
        assert_eq!(
            parse_linux_meminfo_available_bytes(legacy),
            Some(2_048_000 * 1024)
        );

        assert_eq!(parse_linux_meminfo_available_bytes("MemTotal: 100 kB\n"), None);
    }

    #[test]
    fn budget_mb_for_target_gpu_layers_terminates_on_extreme_u64() {
        let huge = [u64::MAX / 2, u64::MAX / 2];
        let mb = budget_mb_for_target_gpu_layers(&huge, 1, 2, 0, true);
        assert!(mb >= 1);
    }
}
