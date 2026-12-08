// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Backend-agnostic numerical parity harness, deterministic bit-exact synthetic
//! generators (zero `libm` calls), math-keyed precision profiles, and strict
//! `PARITY_REQUIRE_TIERS` anti-silent-fallback enforcement.

// 1. Pure-Integer Bit-Exact PRNG (SplitMix64 + Irwin-Hall Normal)

#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f32` in `[0.0, 1.0)` using 24 exact mantissa bits.
    #[inline]
    pub fn next_f32_unit_01(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    /// Uniform `f32` in `[-1.0, 1.0)`.
    #[inline]
    pub fn next_f32_signed(&mut self) -> f32 {
        self.next_f32_unit_01() * 2.0 - 1.0
    }

    /// Approximate standard normal (`mean = 0`, `std = 1`) via Irwin-Hall sum
    /// of 12 `[0, 1)` uniforms minus `6.0` (zero `libm` calls, bit-exact across OS/ISA).
    #[inline]
    pub fn next_f32_std_normal(&mut self) -> f32 {
        let mut sum = 0.0f32;
        for _ in 0..12 {
            sum += self.next_f32_unit_01();
        }
        sum - 6.0
    }
}

// 2. Deterministic Digests

pub fn fnv1a_f32_slice(xs: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in xs {
        for b in x.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

pub fn fnv1a_i8_slice(xs: &[i8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in xs {
        h ^= (x as u8) as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

// 3. Synthetic Input Families & Boundary Shapes

pub const BOUNDARY_SEQ_LENS: &[usize] = &[1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33];
pub const BOUNDARY_RMS_DIMS: &[usize] = &[4, 7, 8, 12, 15, 16, 31, 32, 64, 128, 256];

pub fn gen_biased_normal(seed: u64, len: usize, mean: f32, std: f32) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(mean + std * rng.next_f32_std_normal());
    }
    out
}

#[derive(Debug, Clone, Copy)]
pub struct SotaOutlierProfile {
    pub outlier_channel_stride: usize,
    pub outlier_scale: f32,
    pub mean_bias: f32,
    pub base_std: f32,
    pub dead_channel_stride: usize,
}

impl SotaOutlierProfile {
    /// ~2% outlier channels at `45.0x`, `mean_bias = 0.25`, `base_std = 0.8`, occasional near-zero channels.
    pub const fn qwen3_activations() -> Self {
        Self {
            outlier_channel_stride: 50,
            outlier_scale: 45.0,
            mean_bias: 0.25,
            base_std: 0.8,
            dead_channel_stride: 37,
        }
    }

    /// Moderate heavy tails `8.0x` on 1% channels, `mean_bias = 0.05`, `base_std = 0.04`.
    pub const fn harrier_weights() -> Self {
        Self {
            outlier_channel_stride: 100,
            outlier_scale: 8.0,
            mean_bias: 0.05,
            base_std: 0.04,
            dead_channel_stride: 0,
        }
    }

    /// Sink token at position 0 boosted by `+28.0`, sharp secondary peak, non-zero baseline.
    pub const fn peaked_attention_logits() -> Self {
        Self {
            outlier_channel_stride: 32,
            outlier_scale: 28.0,
            mean_bias: 0.5,
            base_std: 1.5,
            dead_channel_stride: 0,
        }
    }
}

pub fn gen_sota_outlier_matrix(
    seed: u64,
    rows: usize,
    cols: usize,
    profile: SotaOutlierProfile,
) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed);
    let mut out = Vec::with_capacity(rows * cols);
    for _r in 0..rows {
        for c in 0..cols {
            let z = rng.next_f32_std_normal();
            let mut v = profile.mean_bias + profile.base_std * z;
            if profile.dead_channel_stride > 0
                && c % profile.dead_channel_stride == profile.dead_channel_stride / 2
            {
                v *= 1e-4;
            } else if profile.outlier_channel_stride > 0 && c % profile.outlier_channel_stride == 0
            {
                if c == 0 && profile.mean_bias >= 0.4 {
                    v += profile.outlier_scale;
                } else if profile.mean_bias >= 0.4 {
                    // Sharp secondary peak for peaked attention logits
                    v += profile.outlier_scale * 0.6;
                } else {
                    v = profile.mean_bias + profile.base_std * profile.outlier_scale * z;
                }
            }
            out.push(v);
        }
    }
    out
}

/// Generates aligned `+-127` blocks + alternating sign flips to trap `i16` saturation.
pub fn gen_adversarial_saturation_i8(seed: u64, len: usize) -> Vec<i8> {
    let mut rng = SplitMix64::new(seed);
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let blk = i / 32;
        let phase = blk % 4;
        let v = match phase {
            0 => 127i8,
            1 => -127i8,
            2 => {
                if i % 2 == 0 {
                    127
                } else {
                    -127
                }
            }
            _ => {
                let r = (rng.next_u64() & 1) as i8;
                if r == 0 { 127 } else { -126 }
            }
        };
        out.push(v);
    }
    out
}

/// Generates IEEE-754 extremes: cancellation pairs `(+1e4, -1e4, +1e-2)`, `0.0`, `-0.0`,
/// subnormals `1e-38`, and large `+-60.0` values interleaved with seeded normals.
pub fn gen_adversarial_f32_extremes(seed: u64, len: usize) -> Vec<f32> {
    const PATTERN: [f32; 8] = [1e4, -1e4, 1e-2, 0.0, -0.0, 1e-38, 60.0, -60.0];
    let mut rng = SplitMix64::new(seed);
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        if i % 16 < PATTERN.len() {
            out.push(PATTERN[i % 16]);
        } else {
            out.push(0.25 + 1.5 * rng.next_f32_std_normal());
        }
    }
    out
}

// 4. Math-Keyed PrecisionProfile & Unified assert_parity

#[derive(Debug, Clone, Copy)]
pub enum PrecisionProfile {
    ExactInt32,
    Fp32Reordered {
        k: usize,
    },
    Int8SameMath {
        k: usize,
    },
    FastTranscendental {
        atol: f32,
        rtol: f32,
        max_rel_l2: f64,
        min_cos: f64,
    },
    QuantizedVsFp32 {
        max_rel_l2: f64,
        min_cos: f64,
        atol: f32,
        rtol: f32,
    },
    EndToEndCrossBackend {
        max_rel_l2: f64,
        min_cos: f64,
        max_abs: f32,
    },
}

#[derive(Debug, Clone, Copy)]
pub struct ParityReport {
    pub max_abs: f32,
    pub max_rel: f32,
    pub worst_idx: usize,
    pub worst_got: f32,
    pub worst_ref: f32,
    pub rel_l2: f64,
    pub cosine: f64,
    pub all_finite: bool,
}

pub fn compute_parity_report(got: &[f32], reference: &[f32]) -> ParityReport {
    assert_eq!(
        got.len(),
        reference.len(),
        "parity slice length mismatch: got={} vs ref={}",
        got.len(),
        reference.len()
    );

    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut worst_idx = 0usize;
    let mut worst_got = got.first().copied().unwrap_or(0.0);
    let mut worst_ref = reference.first().copied().unwrap_or(0.0);

    let mut diff_sq = 0.0f64;
    let mut got_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    let mut dot = 0.0f64;
    let mut all_finite = true;

    for (idx, (&g, &r)) in got.iter().zip(reference.iter()).enumerate() {
        if !g.is_finite() || !r.is_finite() {
            all_finite = false;
        }
        let abs = (g - r).abs();
        let denom = g.abs().max(r.abs());
        let rel = if g == r {
            0.0
        } else if denom > 0.0 {
            abs / denom
        } else {
            abs
        };
        if abs > max_abs || !abs.is_finite() {
            max_abs = abs;
            worst_idx = idx;
            worst_got = g;
            worst_ref = r;
        }
        if rel > max_rel {
            max_rel = rel;
        }
        let gf = f64::from(g);
        let rf = f64::from(r);
        let df = gf - rf;
        diff_sq += df * df;
        got_sq += gf * gf;
        ref_sq += rf * rf;
        dot += gf * rf;
    }

    let rel_l2 = if ref_sq == 0.0 && got_sq == 0.0 {
        0.0
    } else if ref_sq == 0.0 {
        diff_sq.sqrt()
    } else {
        (diff_sq / ref_sq).sqrt()
    };

    let cosine = if ref_sq == 0.0 && got_sq == 0.0 {
        1.0
    } else if ref_sq == 0.0 || got_sq == 0.0 {
        0.0
    } else {
        (dot / (got_sq.sqrt() * ref_sq.sqrt())).clamp(-1.0, 1.0)
    };

    ParityReport {
        max_abs,
        max_rel,
        worst_idx,
        worst_got,
        worst_ref,
        rel_l2,
        cosine,
        all_finite,
    }
}

pub fn assert_parity(
    context: &str,
    got: &[f32],
    reference: &[f32],
    profile: PrecisionProfile,
) -> ParityReport {
    let report = compute_parity_report(got, reference);

    let (atol, rtol, max_rel_l2, min_cos) = match profile {
        PrecisionProfile::ExactInt32 => (0.0f32, 0.0f32, 0.0f64, 1.0f64),
        PrecisionProfile::Fp32Reordered { k } => {
            let rtol = 1e-5 * ((k.max(64) as f32) / 64.0).sqrt();
            (1e-5, rtol, 1e-4, 0.999999)
        }
        PrecisionProfile::Int8SameMath { k } => {
            let rtol = 2e-4 * ((k.max(128) as f32) / 128.0).sqrt();
            (5e-4, rtol, 2e-4, 0.999995)
        }
        PrecisionProfile::FastTranscendental {
            atol,
            rtol,
            max_rel_l2,
            min_cos,
        } => (atol, rtol, max_rel_l2, min_cos),
        PrecisionProfile::QuantizedVsFp32 {
            max_rel_l2,
            min_cos,
            atol,
            rtol,
        } => (atol, rtol, max_rel_l2, min_cos),
        PrecisionProfile::EndToEndCrossBackend {
            max_rel_l2,
            min_cos,
            max_abs,
        } => (max_abs, 0.0, max_rel_l2, min_cos),
    };

    assert!(
        report.all_finite,
        "[{context}] non-finite value detected ({profile:?}): worst_idx={} got={} ref={}",
        report.worst_idx,
        report.worst_got,
        report.worst_ref
    );

    for (idx, (&g, &r)) in got.iter().zip(reference.iter()).enumerate() {
        let diff = (g - r).abs();
        let limit = atol + rtol * g.abs().max(r.abs());
        assert!(
            diff <= limit,
            "[{context}] elementwise parity failure ({profile:?}) at idx={idx}: got={g}, ref={r}, \
             abs={diff:.6e} > limit={limit:.6e} (atol={atol:.2e}, rtol={rtol:.2e}), \
             rel_l2={:.6e}, cos={:.8}",
            report.rel_l2,
            report.cosine
        );
    }

    assert!(
        report.rel_l2 <= max_rel_l2,
        "[{context}] rel_l2={:.6e} > max_rel_l2={:.6e} ({profile:?}), max_abs={:.6e} at idx={} (got={}, ref={}), cos={:.8}",
        report.rel_l2,
        max_rel_l2,
        report.max_abs,
        report.worst_idx,
        report.worst_got,
        report.worst_ref,
        report.cosine
    );

    assert!(
        report.cosine >= min_cos,
        "[{context}] cosine={:.8} < min_cos={:.8} ({profile:?}), rel_l2={:.6e}, max_abs={:.6e} at idx={} (got={}, ref={})",
        report.cosine,
        min_cos,
        report.rel_l2,
        report.max_abs,
        report.worst_idx,
        report.worst_got,
        report.worst_ref
    );

    report
}

// 5. Closed Exhaustive Tier Registry + PARITY_REQUIRE_TIERS Strict Guard

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuIsaTier {
    Scalar,
    Avx2,
    AvxVnni,
    Avx512Vnni,
    Neon,
    NeonDotProd,
    NeonI8mm,
}

impl CpuIsaTier {
    pub const ALL: &'static [Self] = &[
        Self::Scalar,
        Self::Avx2,
        Self::AvxVnni,
        Self::Avx512Vnni,
        Self::Neon,
        Self::NeonDotProd,
        Self::NeonI8mm,
    ];

    pub const fn as_tag(&self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Avx2 => "avx2",
            Self::AvxVnni => "avxvnni",
            Self::Avx512Vnni => "avx512vnni",
            Self::Neon => "neon",
            Self::NeonDotProd => "neon_dotprod",
            Self::NeonI8mm => "neon_i8mm",
        }
    }

    pub fn is_supported_on_host(&self) -> bool {
        match self {
            Self::Scalar => true,
            Self::Avx2 => {
                cfg!(target_arch = "x86_64")
                    && geru_rt::kernels::has_avx2()
                    && geru_rt::kernels::has_fma()
            }
            Self::AvxVnni => {
                cfg!(target_arch = "x86_64")
                    && geru_rt::kernels::has_avxvnni()
                    && geru_rt::kernels::has_avx2()
            }
            Self::Avx512Vnni => {
                cfg!(target_arch = "x86_64")
                    && geru_rt::kernels::has_avx512vnni_vl()
                    && geru_rt::kernels::has_fma()
            }
            Self::Neon => {
                #[cfg(target_arch = "aarch64")]
                {
                    true
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    false
                }
            }
            Self::NeonDotProd => {
                #[cfg(target_arch = "aarch64")]
                {
                    std::arch::is_aarch64_feature_detected!("dotprod")
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    false
                }
            }
            Self::NeonI8mm => {
                #[cfg(target_arch = "aarch64")]
                {
                    std::arch::is_aarch64_feature_detected!("i8mm")
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    false
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuBackendTier {
    Cuda,
    Vulkan,
}

impl GpuBackendTier {
    pub const ALL: &'static [Self] = &[Self::Cuda, Self::Vulkan];

    pub const fn as_tag(&self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Vulkan => "vulkan",
        }
    }

    pub fn from_gpu_engine(engine: &geru_rt::gpu::GpuEngine) -> Self {
        match engine {
            geru_rt::gpu::GpuEngine::Cuda(_) => Self::Cuda,
            geru_rt::gpu::GpuEngine::Vulkan(_) => Self::Vulkan,
        }
    }
}

pub fn all_known_tier_tags() -> Vec<&'static str> {
    let mut tags: Vec<&'static str> = CpuIsaTier::ALL.iter().map(|t| t.as_tag()).collect();
    tags.extend(GpuBackendTier::ALL.iter().map(|t| t.as_tag()));
    tags
}

pub fn check_required_tiers(
    required_csv: &str,
    domain_tags: &[&str],
    executed: &[&str],
) -> Result<(), String> {
    let known = all_known_tier_tags();
    let mut missing = Vec::new();
    for raw in required_csv.split(',') {
        let tag = raw.trim();
        if tag.is_empty() {
            continue;
        }
        if !known.contains(&tag) {
            return Err(format!(
                "Unknown PARITY_REQUIRE_TIERS tag '{tag}'; valid tags: {known:?}"
            ));
        }
        if domain_tags.contains(&tag) && !executed.contains(&tag) {
            missing.push(tag.to_string());
        }
    }
    if !missing.is_empty() {
        return Err(format!(
            "Required tiers skipped or missing from executed={executed:?}: {missing:?}"
        ));
    }
    Ok(())
}

pub fn check_required_tiers_for_domain(
    suite_name: &str,
    domain_tags: &[&str],
    executed: &[&str],
    skipped: &[&str],
) -> Result<(), String> {
    eprintln!(
        "[parity-matrix][{suite_name}] executed={executed:?} skipped_unsupported={skipped:?}"
    );
    let csv = std::env::var("PARITY_REQUIRE_TIERS").unwrap_or_default();
    check_required_tiers(&csv, domain_tags, executed)
}

pub fn enforce_required_tiers(
    suite_name: &str,
    domain_tags: &[&str],
    executed: &[&str],
    skipped: &[&str],
) {
    if let Err(err) = check_required_tiers_for_domain(suite_name, domain_tags, executed, skipped) {
        panic!("[parity-matrix][{suite_name}] {err}");
    }
}
