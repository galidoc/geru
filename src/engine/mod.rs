// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Full Transformer forward pass and Layer-N graph slicing execution engine.

pub use crate::types::DevicePreference;

mod config;
mod open;
mod forward;
mod encoder;
mod batch;
mod prefix_cache;
mod rerank;
mod matmul_ops;

pub use config::{EngineConfig, FlopCounter, PinnedLayerNorms, GeruEngine, validate_container_layout_compat};
pub use encoder::{PinnedEncoderGlobals, extract_all_pinned_norms_and_encoder_globals};
#[allow(unused_imports)]
pub(crate) use encoder::{extract_gamma_from_bytes};

#[cfg(test)]
mod tests;
