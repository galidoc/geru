// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Shared SIMD dispatch macro for CPU kernel wrappers.

/// Dispatches a `#[target_feature]` SIMD kernel behind its run-time CPU-feature
/// gate: the boilerplate every `vec_dot_*` / `gemm_ukernel_*` / `fused_*`
/// dispatcher repeats (safe wrapper + `#[cfg(x86_64)]` + `if <gate>` +
/// `return unsafe { kern(args) };`). Expansion is exactly that statement
/// sequence: one inlined gated call, no per-call overhead. SAFETY: the
/// wrapper's `$gate` pins all CPU features the kernel's own
/// `#[target_feature(enable = ...)]` attribute declares, and the slice-length
/// invariants stated on the variant's `// SAFETY:` doc hold; that is what
/// made the old hand-expanded dispatch site sound, now stated once here.
// Lint policy: `macro_metavars_in_unsafe` fires on every macro whose body is an
// unsafe call site regardless of argument content; each expanded `$argv` here is
// a plain pre-gated expression (slice refs), evaluated by the wrapper before the
// call, so the mechanism this lint guards ("macro user writes unsafe code
// outside an unsafe block") does not apply. Scoped allow only at this definition
// (clippy:: lint; fires on any macro whose expansion body is an unsafe call).
#[allow(clippy::macro_metavars_in_unsafe)]
#[macro_export]
macro_rules! simd_dispatch {
    ($gate:expr, $kern:ident ( $($argv:expr),+ $(,)? )) => {{
        if $gate {
            // Each expanded `$argv` is a plain pre-gated expression (slice refs)
            // evaluated before the call; the lint's mechanism ("macro user
            // writes unsafe code outside an unsafe block") cannot apply, and it
            // fires structurally on any unsafe-fn call inside a macro body.
            #[allow(clippy::macro_metavars_in_unsafe)]
            // SAFETY: `$gate` verified required CPU features and caller validated slice/record bounds.
            return unsafe { $kern( $($argv),+ ) };
        }
    }};
}
