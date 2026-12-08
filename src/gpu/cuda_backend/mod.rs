// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Bare-metal CUDA Driver API GPU backend using runtime PTX kernels and CUDA graph caching.

mod buffers;
mod context;
mod engine;
mod entrypoints;
mod forward_layer;
mod forward_pass;
mod functions;
mod launch;
mod staging;

pub(crate) const CUDA_CAUSAL_CHUNK_TOKENS: usize = 512;

pub use super::ptx_kernels::CudaArchProfile;
pub use context::{cuda_device_supports_imma, CudaContext};
pub use engine::{
    choose_split_k_for_arch, plan_l2_access_policy, prefer_m128n64_tile,
    prefer_swiglu_m64n128_tile, splitk_partial_buf_bytes_for_arch, CudaGpuEngine,
    CudaL2AccessPlan,
};
pub use functions::{
    CudaAuxFunctions, CudaClockFunctions, CudaCoreFunctions, CudaFunctions,
};

// Re-export sibling `crate::gpu` modules/items referenced as `super::...` inside submodules.
#[allow(unused_imports)]
use crate::gpu::{format_startup_residency_banner, profiler, repack, VulkanGpuEngine};

#[cfg(test)]
#[allow(unused_imports)]
use buffers::*;
#[cfg(test)]
#[allow(unused_imports)]
use context::CUDA_CONTEXT_REGISTRY;
#[cfg(test)]
#[allow(unused_imports)]
use crate::gpu::cuda_sys::*;
#[cfg(test)]
#[allow(unused_imports)]
use crate::gpu::memory::*;
#[cfg(test)]
#[allow(unused_imports)]
use crate::gpu::ptx_kernels::*;
#[cfg(test)]
#[allow(unused_imports)]
use crate::gpu::*;
#[cfg(test)]
#[allow(unused_imports)]
use crate::engine::PinnedLayerNorms;
#[cfg(test)]
#[allow(unused_imports)]
use crate::memory::MemoryMappedModel;
#[cfg(test)]
#[allow(unused_imports)]
use crate::types::GpuDeviceSelector;
#[cfg(test)]
#[allow(unused_imports)]
use std::ffi::c_void;
#[cfg(test)]
#[allow(unused_imports)]
use std::ptr;
#[cfg(test)]
#[allow(unused_imports)]
use std::sync::atomic::Ordering;
#[cfg(test)]
#[allow(unused_imports)]
use std::sync::Arc;

#[cfg(test)]
mod tests;
