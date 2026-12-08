// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Integration test suite for bare-metal CUDA and Vulkan GPU backends.

#[path = "../common/mod.rs"]
mod common;
mod helpers;

mod cuda_graphs_prefix_and_residency;
mod cuda_ptx_isa_and_flash_attn;
mod cuda_tiles_streamk_and_qkv;
mod encoder_rerank_and_causal_parity;
mod per_row_norm_and_ptx_cli;
mod smoothquant_warp32_and_dispatch_parity;
mod streaming_nvme_and_hadamard;
mod vulkan_discovery_and_coopmat;
