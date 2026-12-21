// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Model opening, residency planning, device queries, and scratchpad lifecycle.

use std::path::Path;
use crate::attention::AttentionMask;
use crate::attention::RopeTable;
use crate::attention::DEFAULT_ROPE_THETA;
use crate::embedding::MultiResEmbedding;
use crate::error::GeruError;
use crate::gguf::GgufModel;
use crate::memory::MemoryMappedModel;
use crate::scratchpad::EphemeralKvScratchpad;
use crate::scratchpad::VocabEmbedder;
use crate::telemetry::LayerCycleProfile;
use crate::tokenizer::GgufTokenizer;
use crate::types::DevicePreference;

use super::config::{EngineConfig, FlopCounter, GeruEngine, PinnedLayerNorms, compute_cpu_layer_bytes, enc_globals_f32_elems, estimate_pinned_norms_ram_bytes, rowq8_enabled, rowq8_for, validate_container_layout_compat};
use super::encoder::{extract_all_pinned_norms_and_encoder_globals_with_cap};

fn validate_cpu_hadamard_2pass(
    gpu_transform: &geru_format::GpuTransformSpec,
    hp: &crate::gguf::ModelHyperparams,
) -> Result<(), GeruError> {
    if gpu_transform.has_hadamard_2pass_role("wdown") {
        return Err(GeruError::InvalidConfig(
            "2-pass Hadamard W_down .geru containers require CUDA (CPU fallback is not supported for gpu.hadamard_2pass_roles containing 'wdown')"
                .to_string(),
        ));
    }
    let d_model = hp.embedding_length;
    let q_dim = hp.head_count.saturating_mul(hp.head_dim);
    let fwht_qkv_2p = gpu_transform.has_hadamard_2pass_role("qkv");
    let fwht_wo_2p = gpu_transform.has_hadamard_2pass_role("wo");
    let fwht_gu_2p = gpu_transform.has_hadamard_2pass_role("gate_up");
    if (fwht_qkv_2p || fwht_gu_2p) && hp.use_layer_norm {
        return Err(GeruError::InvalidConfig(
            "2-pass Hadamard on 'qkv'/'gate_up' is unsupported with LayerNorm".to_string(),
        ));
    }
    if (fwht_qkv_2p || fwht_gu_2p) && (!(256..=4096).contains(&d_model) || !d_model.is_multiple_of(128))
    {
        return Err(GeruError::InvalidConfig(format!(
            "2-pass Hadamard on 'qkv'/'gate_up' requires 256 <= d_model <= 4096 and d_model % 128 == 0, got {}",
            d_model
        )));
    }
    if fwht_wo_2p
        && (!hp.head_dim.is_multiple_of(128)
            || !(256..=4096).contains(&q_dim)
            || !q_dim.is_multiple_of(128))
    {
        return Err(GeruError::InvalidConfig(format!(
            "2-pass Hadamard on 'wo' requires head_dim % 128 == 0 and 256 <= q_dim <= 4096 (q_dim % 128 == 0), got head_dim={} q_dim={}",
            hp.head_dim, q_dim
        )));
    }
    Ok(())
}

impl GeruEngine {
    /// Opens an unmodified GGUF or standalone `.geru` model file and initializes all runtime buffers and tables.
    pub fn open<P: AsRef<Path>>(model_path: P, config: EngineConfig) -> Result<Self, GeruError> {
        config.validate_flags()?;
        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::OpenModel);
        crate::diagnostics::set_backend_from_str(config.effective_device().as_str());
        let path = model_path.as_ref();
        // Exclusive share-mode open of the engine backing file (`.geru` or `.gguf`)
        // through `exclusive_read_open`. After this open, every structural guarantee is
        // pinned by TOC / container validation; the payload rides OS-level trust post-open
        // (DAC/MAC + the exclusive handle refusing later writers).
        let file = crate::fs_util::exclusive_read_open(path).map_err(GeruError::IoError)?;

        let mut mmap = MemoryMappedModel::from_file(&file).map_err(GeruError::IoError)?;
        let effective_slots = config.effective_stream_slots();
        mmap.set_layers(0);
        mmap.set_stream_slots(effective_slots);

        if mmap.data().get(0..8) == Some(&geru_format::HEADER_MAGIC) {
            return Self::open_standalone_geru(path, &file, mmap, config);
        }

        let effective_device = config.effective_device();
        let effective_strict_cuda = config.effective_strict_cuda();
        let effective_gpu_device = config.effective_gpu_device().map_err(GeruError::Custom)?;
        let fast_per_row = config.effective_fast_per_row();
        let smooth_wdown = config.effective_smooth_wdown();
        let effective_max_vram_mb = config.effective_max_vram_mb();
        let effective_max_ram_mb = config.effective_max_ram_mb();

        let mut model = GgufModel::parse(std::io::Cursor::new(mmap.data()))?;

        let requant_enabled = match config.f16_requant {
            Some(v) => v,
            None => crate::geru_env::flag_unset_means_on("GERU_F16_REQUANT"),
        };
        let backend_ovr = crate::geru_env::gpu_backend_override();
        let cuda_handles_gguf = effective_device != DevicePreference::Cpu
            && effective_device != DevicePreference::Vulkan
            && crate::geru_env::gpu_imma_enabled()
            && !matches!(backend_ovr.as_deref(), Some("vulkan"))
            && crate::gpu::cuda_backend::CudaGpuEngine::supports_model(&model, None)
            && crate::gpu::cuda_backend::CudaContext::probe_available(&effective_gpu_device);
        let skip_eager_cpu_requant = cuda_handles_gguf;

        let mut requant_cache = if skip_eager_cpu_requant {
            None
        } else {
            if config.f16_requant == Some(true) {
                crate::requant::plan_and_build_requant_force(
                    &mut model,
                    mmap.data(),
                    config.num_threads,
                )
            } else {
                crate::requant::plan_and_build_requant(
                    &mut model,
                    mmap.data(),
                    config.num_threads,
                    requant_enabled,
                )
            }
            .map(|c| c.map(std::sync::Arc::new))
            .map_err(|e| {
                GeruError::Custom(format!("[GERU-F16] requant auto-dispatch build failed: {}", e))
            })?
        };
        let mut requant_engaged = requant_cache.is_some();
        if let Some(cache) = &requant_cache {
            let (n, bytes, ms) = cache.stats();
            eprintln!(
                "[GERU-F16] requant auto-dispatch engaged: {} 16-bit (F16/BF16) GEMM tensors requantized to Q8_0/Rowq8 panels; cache {} MiB; open build {} ms; source file untouched, raw 16-bit pages never pinned/prefetched/executed",
                n,
                bytes / (1024 * 1024),
                ms
            );
        }

        let tokenizer = GgufTokenizer::from_metadata(&model.metadata)?;

        let d_model = model.hyperparams.embedding_length.max(64);
        let mrl_upper_bound = if model.hyperparams.embedding_length > 0 {
            model.hyperparams.embedding_length
        } else {
            d_model
        };
        EngineConfig::resolve_mrl_dim(config.mrl_dim, mrl_upper_bound)?;
        crate::diagnostics::set_model_context(model.layers.len(), d_model, config.num_threads);
        let d_ffn = model.hyperparams.feed_forward_length.max(128);
        let n_heads = model.hyperparams.head_count.max(1);
        let n_kv_heads = model.hyperparams.head_count_kv.max(1);
        let head_dim = model.hyperparams.head_dim.max(16);
        let q_dim = n_heads
            .checked_mul(head_dim)
            .ok_or_else(|| GeruError::InvalidConfig("q_dim overflows usize".to_string()))?;
        let kv_dim = n_kv_heads
            .checked_mul(head_dim)
            .ok_or_else(|| GeruError::InvalidConfig("kv_dim overflows usize".to_string()))?;
        let rope_theta = if model.hyperparams.rope_freq_base > 0.0 {
            model.hyperparams.rope_freq_base
        } else {
            DEFAULT_ROPE_THETA
        };

        let max_seq_len = model.hyperparams.context_length.min(2048).max(128);
        if let Some(cap_mb) = effective_max_ram_mb {
            let cap_bytes = cap_mb.saturating_mul(1024 * 1024);
            let est_rope_bytes = (max_seq_len as u64)
                .saturating_mul((head_dim / 2) as u64)
                .saturating_mul(8);
            let est_norms_bytes = (model.layers.len() as u64)
                .saturating_mul(d_model as u64)
                .saturating_mul(8);
            if est_rope_bytes.saturating_add(est_norms_bytes) > cap_bytes {
                return Err(GeruError::InvalidConfig(format!(
                    "--max-ram-mb {} MiB is below estimated RoPE + pinned-norm metadata footprint ({:.1} MiB)",
                    cap_mb,
                    est_rope_bytes.saturating_add(est_norms_bytes) as f64 / (1024.0 * 1024.0),
                )));
            }
        }

        // Resolve token_embd descriptor
        let token_embd = model
            .global_tensors
            .token_embd
            .clone()
            .ok_or_else(|| GeruError::MissingTensor("token_embd.weight".into()))?;
        let token_embd_bytes = token_embd.byte_len;

        let mut vocab_embedder = VocabEmbedder::new_with_trim(token_embd, false, false);
        // Gemma scales token embeddings by sqrt(hidden_size) at the model input
        // (arch-conditional; 1.0 leaves every other arch untouched).
        vocab_embedder.embed_scale = model.hyperparams.embed_scale;
        let rope_table = RopeTable::try_new_with_neox(
            max_seq_len,
            head_dim,
            rope_theta,
            model.hyperparams.rope_neox,
        )?;
        // Defer CPU `EphemeralKvScratchpad` & `attn_proj` allocations until first CPU pass
        // so GPU-only runs allocate 0 bytes of unused CPU activation scratchpads.
        let scratchpad = EphemeralKvScratchpad::empty_with_dims(
            d_model,
            d_ffn,
            n_heads,
            n_kv_heads,
            head_dim,
        );
        let attn_proj = Vec::new();

        let (pinned_norms, pinned_output_norm, enc_globals) =
            extract_all_pinned_norms_and_encoder_globals_with_cap(
                &model,
                mmap.data(),
                d_model,
                d_ffn,
                q_dim,
                kv_dim,
                head_dim,
                false,
                effective_max_ram_mb,
            )?;

        if effective_device != DevicePreference::Cpu {
            MemoryMappedModel::trim_working_set();
        }

        let effective_allow_shared_vram = config.effective_allow_shared_vram();
        if effective_device != DevicePreference::Cpu {
            crate::diagnostics::set_stage(crate::diagnostics::ExecStage::InitGpu);
        }
        let gpu = match effective_device {
            DevicePreference::Cpu => None,
            DevicePreference::Gpu | DevicePreference::Cuda | DevicePreference::Vulkan => {
                let gpu_engine = crate::gpu::GpuEngine::try_new_with_options_ex(
                    &model,
                    &mmap,
                    Some(path),
                    None,
                    &pinned_norms,
                    &pinned_output_norm,
                    &rope_table,
                    requant_cache.as_deref(),
                    effective_max_vram_mb,
                    effective_max_ram_mb,
                    effective_slots,
                    config.mrl_dim,
                    effective_device,
                    effective_allow_shared_vram,
                    &effective_gpu_device,
                    effective_strict_cuda,
                    config.num_threads,
                    fast_per_row,
                    smooth_wdown,
                )
                .map_err(|e| {
                    if crate::gpu::is_gpu_budget_error(&e) {
                        GeruError::InvalidConfig(crate::gpu::strip_gpu_budget_tag(&e).to_string())
                    } else {
                        GeruError::Custom(format!(
                            "[GERU-GPU] GPU initialization failed for device={}: {}",
                            effective_device.as_str(),
                            e
                        ))
                    }
                })?;
                Some(gpu_engine)
            }
            DevicePreference::Auto => {
                match crate::gpu::GpuEngine::try_new_with_options_ex(
                    &model,
                    &mmap,
                    Some(path),
                    None,
                    &pinned_norms,
                    &pinned_output_norm,
                    &rope_table,
                    requant_cache.as_deref(),
                    effective_max_vram_mb,
                    effective_max_ram_mb,
                    effective_slots,
                    config.mrl_dim,
                    effective_device,
                    effective_allow_shared_vram,
                    &effective_gpu_device,
                    effective_strict_cuda,
                    config.num_threads,
                    fast_per_row,
                    smooth_wdown,
                ) {
                    Ok(g) => Some(g),
                    Err(e) => {
                        if crate::gpu::is_gpu_budget_error(&e) {
                            return Err(GeruError::InvalidConfig(
                                crate::gpu::strip_gpu_budget_tag(&e).to_string(),
                            ));
                        }
                        if effective_strict_cuda {
                            return Err(GeruError::Custom(format!(
                                "[GERU-GPU] --strict-cuda refused fallback after CUDA failure: {}",
                                e
                            )));
                        }
                        if effective_max_vram_mb.is_some() {
                            eprintln!(
                                "[GERU] No compatible GPU active; enforcing --max-ram-mb on CPU (--max-vram-mb ignored)."
                            );
                        }
                        if crate::geru_env::gpu_verbose() {
                            eprintln!("[GERU-GPU] Auto fallback to CPU ({})", e);
                        }
                        if !requant_engaged {
                            let build_res = if config.f16_requant == Some(true) {
                                crate::requant::plan_and_build_requant_force(
                                    &mut model,
                                    mmap.data(),
                                    config.num_threads,
                                )
                            } else {
                                crate::requant::plan_and_build_requant(
                                    &mut model,
                                    mmap.data(),
                                    config.num_threads,
                                    requant_enabled,
                                )
                            };
                            if let Ok(Some(cpu_cache)) = build_res {
                                let arc_c = std::sync::Arc::new(cpu_cache);
                                mmap.set_requant_cache(Some(std::sync::Arc::clone(&arc_c)));
                                requant_cache = Some(arc_c);
                                requant_engaged = true;
                            }
                        }
                        None
                    }
                }
            }
        };

        let mut warm_ahead = None;
        let mut cpu_residency = None;
        let mut cpu_scratch_reserved_bytes = 0u64;
        if let Some(ref g) = gpu {
            crate::diagnostics::set_backend_from_str(g.active_backend_name());
        } else {
            crate::diagnostics::set_stage(crate::diagnostics::ExecStage::PlanResidency);
            crate::diagnostics::set_backend_from_str("CPU");
            let layer_bytes = compute_cpu_layer_bytes(&model.layers, requant_cache.as_deref());
            let scratch_bytes = EphemeralKvScratchpad::estimated_ram_bytes(
                max_seq_len,
                d_model,
                d_ffn,
                n_heads,
                n_kv_heads,
                head_dim,
            );
            let pinned_norms_bytes = estimate_pinned_norms_ram_bytes(
                &pinned_norms,
                &pinned_output_norm,
                enc_globals_f32_elems(&enc_globals),
            )
            .saturating_add(rope_table.ram_bytes());
            let fixed_cpu_ram = crate::budget::estimate_cpu_fixed_ram_bytes(
                scratch_bytes,
                pinned_norms_bytes,
                token_embd_bytes,
            );
            let plan = crate::budget::plan_cpu_layer_residency(
                effective_max_ram_mb,
                &layer_bytes,
                fixed_cpu_ram,
                effective_slots,
                crate::budget::probe_free_ram(),
            )
            .map_err(GeruError::InvalidConfig)?;

            if plan.sync_single_slot_warning {
                eprintln!(
                    "[WARN] Host RAM budget only fits 1 synchronous layer slot (high I/O stall latency). Raise --max-ram-mb >= {:.1} MiB for async 2-slot streaming.",
                    plan.min_async_bytes as f64 / (1024.0 * 1024.0),
                );
            }
            vocab_embedder.trim_cold_pages =
                !plan.is_full_resident || effective_max_ram_mb.is_some();
            if !plan.is_full_resident {
                MemoryMappedModel::trim_working_set();
            }
            mmap.apply_cpu_residency_plan(&plan, &model.layers, config.num_threads);
            mmap.set_requant_cache(requant_cache.clone());
            if plan.is_full_resident {
                if let Some(ref cache) = requant_cache {
                    cache.validate_all_scales()?;
                }
                if !requant_engaged {
                    warm_ahead = crate::warm_ahead::spawn_warm_ahead(
                        &file,
                        mmap.file_size,
                        crate::warm_ahead::budget_for_ram_cap(mmap.file_size, effective_max_ram_mb),
                    );
                }
            }
            cpu_residency = Some(plan);
            cpu_scratch_reserved_bytes = scratch_bytes;
        }

        Ok(Self {
            model,
            mmap,
            tokenizer,
            vocab_embedder,
            rope_table,
            scratchpad,
            config,
            attn_proj,
            pinned_norms,
            pinned_output_norm,
            pinned_output_norm_bias: enc_globals.output_norm_bias,
            pinned_token_embd_norm: enc_globals.token_embd_norm,
            pinned_token_embd_norm_bias: enc_globals.token_embd_norm_bias,
            pinned_position_embd: enc_globals.position_embd,
            position_embd_rows: enc_globals.position_embd_rows,
            pinned_token_types: enc_globals.token_types,
            token_types_rows: enc_globals.token_types_rows,
            tensor_tracker: crate::telemetry::TensorTouchTracker::new(),
            warm_ahead,
            cpu_residency,
            cpu_scratch_reserved_bytes,
            // Lazy: sized on the first pair-eligible pass by the safe matmul
            // helpers (an empty Vec costs no RAM on non-AVX512VNNI machines).
            q8_1_pair_scratch: Vec::new(),
            unified_scratch: crate::kernels::UnifiedActScratch::default(),
            requant_cache,
            requant_engaged,
            gpu,
            gpu_transform: geru_format::GpuTransformSpec::default(),
        })
    }
    /// Strictly validated standalone `.geru` v0.1 engine initializer:
    /// - Single file descriptor, single `Arc<Mmap>`, zero GGUF or JSON dependency.
    /// - Authenticates preamble + binary KV + TOC via `CRC32C` AND `SHA-256` before parsing.
    /// - Under `W == 0`: touches and `VirtualLock`s ONLY `layers_region` (never `token_embd.weight`),
    ///   then validates 100% of quantization scales.
    /// - Under `W > 0` (`W = 8`): faults zero GEMM pages at open, configures `(W - 2) + 2`
    ///   double-buffered layer streaming over `.geru` `layers_region` spans, and validates
    ///   layer scales lazily once per layer on first slot bring-in.
    fn open_standalone_geru(
        path: &Path,
        file: &std::fs::File,
        mut mmap: MemoryMappedModel,
        config: EngineConfig,
    ) -> Result<Self, GeruError> {
        let t0 = std::time::Instant::now();
        let effective_max_vram_mb = config.effective_max_vram_mb();
        let effective_max_ram_mb = config.effective_max_ram_mb();
        let effective_device = config.effective_device();
        let effective_strict_cuda = config.effective_strict_cuda();
        let effective_gpu_device = config.effective_gpu_device().map_err(GeruError::Custom)?;
        let fast_per_row = config.effective_fast_per_row();
        let smooth_wdown = config.effective_smooth_wdown();
        let effective_allow_shared_vram = config.effective_allow_shared_vram();
        let build_cpu_views = effective_device == DevicePreference::Cpu;
        let effective_slots = config.effective_stream_slots();

        let (
            model,
            tokenizer,
            cache_opt,
            requant_engaged,
            gpu_transform,
            warm_ahead,
            mut vocab_embedder,
            rope_table,
            scratchpad,
            attn_proj,
            mut pinned_norms,
            pinned_output_norm,
            enc_globals,
            gpu,
            cpu_residency,
            cpu_scratch_reserved_bytes,
        ) = {
            let view = geru_format::GeruContainerView::parse_and_validate(mmap.data())
                .map_err(|e| GeruError::Custom(format!("[GERU-SECURITY] {}", e)))?;
            let container_layout = validate_container_layout_compat(
                view.kv().get(geru_format::keys::GERU_LAYOUT),
                config.no_fast_per_row,
                path,
            )?;
            let fast_per_row = !config.no_fast_per_row
                && (fast_per_row
                    || matches!(
                        container_layout.as_str(),
                        geru_format::LAYOUT_UNIFIED_FAST_ROW
                            | geru_format::LAYOUT_GPU_FAST_ROW
                            | geru_format::LAYOUT_GPU_FAST_ROW_SMOOTH
                    )
                    || view
                        .kv()
                        .get(geru_format::keys::GPU_FAST_PER_ROW)
                        .and_then(geru_format::GeruKvValue::as_bool)
                        .unwrap_or(false));
            let ver_major = view.header().version_major;
            let ver_minor = view.header().version_minor;
            let lr_off = view.header().layers_region_offset as usize;
            let lr_len = view.header().layers_region_byte_len as usize;
            let gpu_transform = geru_format::GpuTransformSpec::from_kv_map(view.kv())
                .map_err(|e| GeruError::Custom(format!("[GERU-SECURITY] {}", e)))?;
            let mut model = GgufModel::from_geru_view(&view)?;
            if effective_device == DevicePreference::Cpu {
                validate_cpu_hadamard_2pass(&gpu_transform, &model.hyperparams)?;
            }
            if build_cpu_views {
                model.synthesize_cpu_gate_up_from_twins_for_view(&view)?;
            }
            let tokenizer = match geru_format::TokenizerMetadataSpec::from_kv_map(view.kv()) {
                Ok(spec) => GgufTokenizer::from_geru_metadata(&spec, &model.hyperparams.architecture)?,
                Err(_) => GgufTokenizer::from_metadata(&model.metadata)?,
            };

            let d_model = model.hyperparams.embedding_length.max(64);
            let mrl_upper_bound = if model.hyperparams.embedding_length > 0 {
                model.hyperparams.embedding_length
            } else {
                d_model
            };
            EngineConfig::resolve_mrl_dim(config.mrl_dim, mrl_upper_bound)?;
            crate::diagnostics::set_model_context(model.layers.len(), d_model, config.num_threads);
            let d_ffn = model.hyperparams.feed_forward_length.max(128);
            let n_heads = model.hyperparams.head_count.max(1);
            let n_kv_heads = model.hyperparams.head_count_kv.max(1);
            let head_dim = model.hyperparams.head_dim.max(16);
            let q_dim = n_heads
                .checked_mul(head_dim)
                .ok_or_else(|| GeruError::InvalidConfig("q_dim overflows usize".to_string()))?;
            let kv_dim = n_kv_heads
                .checked_mul(head_dim)
                .ok_or_else(|| GeruError::InvalidConfig("kv_dim overflows usize".to_string()))?;
            let rope_theta = if model.hyperparams.rope_freq_base > 0.0 {
                model.hyperparams.rope_freq_base
            } else {
                DEFAULT_ROPE_THETA
            };
            let max_seq_len = model.hyperparams.context_length.min(2048).max(128);
            if let Some(cap_mb) = effective_max_ram_mb {
                let cap_bytes = cap_mb.saturating_mul(1024 * 1024);
                let est_rope_bytes = (max_seq_len as u64)
                    .saturating_mul((head_dim / 2) as u64)
                    .saturating_mul(8);
                let est_norms_bytes = (model.layers.len() as u64)
                    .saturating_mul(d_model as u64)
                    .saturating_mul(8);
                if est_rope_bytes.saturating_add(est_norms_bytes) > cap_bytes {
                    return Err(GeruError::InvalidConfig(format!(
                        "--max-ram-mb {} MiB is below estimated RoPE + pinned-norm metadata footprint ({:.1} MiB)",
                        cap_mb,
                        est_rope_bytes.saturating_add(est_norms_bytes) as f64 / (1024.0 * 1024.0),
                    )));
                }
            }

            let token_embd = model
                .global_tensors
                .token_embd
                .clone()
                .ok_or_else(|| GeruError::MissingTensor("token_embd.weight".into()))?;
            let token_embd_bytes = token_embd.byte_len;

            let mut vocab_embedder = VocabEmbedder::new_with_trim(token_embd, false, false);
            vocab_embedder.embed_scale = model.hyperparams.embed_scale;
            let rope_table = RopeTable::try_new_with_neox(
                max_seq_len,
                head_dim,
                rope_theta,
                model.hyperparams.rope_neox,
            )?;
            let scratchpad = EphemeralKvScratchpad::empty_with_dims(
                d_model,
                d_ffn,
                n_heads,
                n_kv_heads,
                head_dim,
            );
            let attn_proj = Vec::new();

            let (pinned_norms, pinned_output_norm, enc_globals) =
                extract_all_pinned_norms_and_encoder_globals_with_cap(
                    &model,
                    mmap.data(),
                    d_model,
                    d_ffn,
                    q_dim,
                    kv_dim,
                    head_dim,
                    true,
                    effective_max_ram_mb,
                )?;

            let scratch_bytes = EphemeralKvScratchpad::estimated_ram_bytes(
                max_seq_len,
                d_model,
                d_ffn,
                n_heads,
                n_kv_heads,
                head_dim,
            );
            let pinned_norms_bytes = estimate_pinned_norms_ram_bytes(
                &pinned_norms,
                &pinned_output_norm,
                enc_globals_f32_elems(&enc_globals),
            )
            .saturating_add(rope_table.ram_bytes());
            let fixed_cpu_ram = crate::budget::estimate_cpu_fixed_ram_bytes(
                scratch_bytes,
                pinned_norms_bytes,
                token_embd_bytes,
            );

            let solve_cpu_plan = |layers: &[crate::gguf::LayerBlock],
                                  rc: Option<&crate::requant::RequantCache>|
             -> Result<crate::budget::CpuResidencyPlan, GeruError> {
                let layer_bytes = compute_cpu_layer_bytes(layers, rc);
                let plan = crate::budget::plan_cpu_layer_residency(
                    effective_max_ram_mb,
                    &layer_bytes,
                    fixed_cpu_ram,
                    effective_slots,
                    crate::budget::probe_free_ram(),
                )
                .map_err(GeruError::InvalidConfig)?;
                if plan.sync_single_slot_warning {
                    eprintln!(
                        "[WARN] Host RAM budget only fits 1 synchronous layer slot (high I/O stall latency). Raise --max-ram-mb >= {:.1} MiB for async 2-slot streaming.",
                        plan.min_async_bytes as f64 / (1024.0 * 1024.0),
                    );
                }
                Ok(plan)
            };

            let mut pre_cpu_plan = if build_cpu_views {
                crate::diagnostics::set_stage(crate::diagnostics::ExecStage::PlanResidency);
                Some(solve_cpu_plan(&model.layers, None)?)
            } else {
                None
            };
            let eager_repack_gpu_tc_i8 =
                pre_cpu_plan.as_ref().is_some_and(|p| p.is_full_resident);

            let open_ms = t0.elapsed().as_millis();
            let cache = crate::requant::RequantCache::from_standalone_geru_with_residency(
                mmap.mmap_arc(),
                &view,
                open_ms,
                build_cpu_views,
                eager_repack_gpu_tc_i8,
            )?;
            let requant_cache = std::sync::Arc::new(cache);
            let (quant_count, quant_bytes, build_ms) = requant_cache.stats();
            let requant_engaged = quant_count > 0;
            let mut cache_opt = if requant_engaged {
                eprintln!(
                    "[GERU-STANDALONE] opened v{}.{} .geru container: {} quantized layer tensors ({} MiB layers_region) mapped zero-copy in {} ms (vram_cap={}, ram_cap={}, slots={})",
                    ver_major,
                    ver_minor,
                    quant_count,
                    quant_bytes / (1024 * 1024),
                    build_ms,
                    crate::geru_env::format_memory_budget_label(effective_max_vram_mb),
                    crate::geru_env::format_memory_budget_label(effective_max_ram_mb),
                    effective_slots
                );
                Some(std::sync::Arc::clone(&requant_cache))
            } else {
                None
            };

            if effective_device != DevicePreference::Cpu && lr_len > 0 {
                crate::gpu::memory::evict_unpinned_mmap_range(&mmap, lr_off, lr_len);
            }
            if effective_device != DevicePreference::Cpu {
                MemoryMappedModel::trim_working_set();
                crate::diagnostics::set_stage(crate::diagnostics::ExecStage::InitGpu);
            }

            let gpu = match effective_device {
                DevicePreference::Cpu => None,
                DevicePreference::Gpu | DevicePreference::Cuda | DevicePreference::Vulkan => {
                    let gpu_engine = crate::gpu::GpuEngine::try_new_with_options_ex(
                        &model,
                        &mmap,
                        Some(path),
                        Some(&view),
                        &pinned_norms,
                        &pinned_output_norm,
                        &rope_table,
                        cache_opt.as_deref(),
                        effective_max_vram_mb,
                        effective_max_ram_mb,
                        effective_slots,
                        config.mrl_dim,
                        effective_device,
                        effective_allow_shared_vram,
                        &effective_gpu_device,
                        effective_strict_cuda,
                        config.num_threads,
                        fast_per_row,
                        smooth_wdown,
                    )
                    .map_err(|e| {
                        if crate::gpu::is_gpu_budget_error(&e) {
                            GeruError::InvalidConfig(
                                crate::gpu::strip_gpu_budget_tag(&e).to_string(),
                            )
                        } else {
                            GeruError::Custom(format!(
                                "[GERU-GPU] GPU initialization failed for device={}: {}",
                                effective_device.as_str(),
                                e
                            ))
                        }
                    })?;
                    Some(gpu_engine)
                }
                DevicePreference::Auto => {
                    match crate::gpu::GpuEngine::try_new_with_options_ex(
                        &model,
                        &mmap,
                        Some(path),
                        Some(&view),
                        &pinned_norms,
                        &pinned_output_norm,
                        &rope_table,
                        cache_opt.as_deref(),
                        effective_max_vram_mb,
                        effective_max_ram_mb,
                        effective_slots,
                        config.mrl_dim,
                        effective_device,
                        effective_allow_shared_vram,
                        &effective_gpu_device,
                        effective_strict_cuda,
                        config.num_threads,
                        fast_per_row,
                        smooth_wdown,
                    ) {
                        Ok(g) => Some(g),
                        Err(e) => {
                            if crate::gpu::is_gpu_budget_error(&e) {
                                return Err(GeruError::InvalidConfig(
                                    crate::gpu::strip_gpu_budget_tag(&e).to_string(),
                                ));
                            }
                            if effective_strict_cuda {
                                return Err(GeruError::Custom(format!(
                                    "[GERU-GPU] --strict-cuda refused fallback after CUDA failure: {}",
                                    e
                                )));
                            }
                            if effective_max_vram_mb.is_some() {
                                eprintln!(
                                    "[GERU] No compatible GPU active; enforcing --max-ram-mb on CPU (--max-vram-mb ignored)."
                                );
                            }
                            if crate::geru_env::gpu_verbose() {
                                eprintln!("[GERU-GPU] Auto fallback to CPU for .geru ({})", e);
                            }
                            validate_cpu_hadamard_2pass(&gpu_transform, &model.hyperparams)?;
                            model.synthesize_cpu_gate_up_from_twins_for_view(&view)?;
                            let cpu_plan = solve_cpu_plan(&model.layers, cache_opt.as_deref())?;
                            let cpu_cache =
                                crate::requant::RequantCache::from_standalone_geru_with_residency(
                                    mmap.mmap_arc(),
                                    &view,
                                    t0.elapsed().as_millis(),
                                    true,
                                    cpu_plan.is_full_resident,
                                )?;
                            let (qc, _, _) = cpu_cache.stats();
                            cache_opt = if qc > 0 {
                                Some(std::sync::Arc::new(cpu_cache))
                            } else {
                                None
                            };
                            pre_cpu_plan = Some(cpu_plan);
                            None
                        }
                    }
                }
            };

            let warm_ahead = if gpu.is_none()
                && !requant_engaged
                && pre_cpu_plan.as_ref().is_some_and(|p| p.is_full_resident)
            {
                crate::warm_ahead::spawn_warm_ahead(
                    file,
                    mmap.file_size,
                    crate::warm_ahead::budget_for_ram_cap(mmap.file_size, effective_max_ram_mb),
                )
            } else {
                None
            };

            let cpu_scratch_reserved_bytes = if gpu.is_none() { scratch_bytes } else { 0 };
            (
                model,
                tokenizer,
                cache_opt,
                requant_engaged,
                gpu_transform,
                warm_ahead,
                vocab_embedder,
                rope_table,
                scratchpad,
                attn_proj,
                pinned_norms,
                pinned_output_norm,
                enc_globals,
                gpu,
                pre_cpu_plan,
                cpu_scratch_reserved_bytes,
            )
        };

        crate::diagnostics::set_backend_from_str(
            gpu.as_ref().map_or("CPU", |g| g.active_backend_name()),
        );
        if let Some(ref plan) = cpu_residency {
            crate::diagnostics::set_stage(crate::diagnostics::ExecStage::PlanResidency);
            vocab_embedder.trim_cold_pages =
                !plan.is_full_resident || effective_max_ram_mb.is_some();
            if !plan.is_full_resident {
                MemoryMappedModel::trim_working_set();
            }
            mmap.apply_cpu_residency_plan(plan, &model.layers, config.num_threads);
            mmap.set_requant_cache(cache_opt.clone());
            if plan.is_full_resident {
                if let Some(ref cache) = cache_opt {
                    if let Err(e) = cache.validate_all_scales() {
                        mmap.set_requant_cache(None);
                        return Err(e);
                    }
                }
            }
        }

        let fold_attn = gpu_transform.has_gamma_folded_role("attn");
        let fold_ffn = gpu_transform.has_gamma_folded_role("ffn");
        if fold_attn || fold_ffn {
            for pn in &mut pinned_norms {
                if fold_attn && !pn.attn_norm.is_empty() {
                    pn.attn_norm.fill(1.0);
                }
                if fold_ffn && !pn.ffn_norm.is_empty() {
                    pn.ffn_norm.fill(1.0);
                }
            }
        }

        Ok(Self {
            model,
            mmap,
            tokenizer,
            vocab_embedder,
            rope_table,
            scratchpad,
            config,
            attn_proj,
            pinned_norms,
            pinned_output_norm,
            pinned_output_norm_bias: enc_globals.output_norm_bias,
            pinned_token_embd_norm: enc_globals.token_embd_norm,
            pinned_token_embd_norm_bias: enc_globals.token_embd_norm_bias,
            pinned_position_embd: enc_globals.position_embd,
            position_embd_rows: enc_globals.position_embd_rows,
            pinned_token_types: enc_globals.token_types,
            token_types_rows: enc_globals.token_types_rows,
            tensor_tracker: crate::telemetry::TensorTouchTracker::new(),
            warm_ahead,
            cpu_residency,
            cpu_scratch_reserved_bytes,
            q8_1_pair_scratch: Vec::new(),
            unified_scratch: crate::kernels::UnifiedActScratch::default(),
            requant_cache: cache_opt,
            requant_engaged,
            gpu,
            gpu_transform,
        })
    }
    /// Returns the active execution backend name (`"CUDA"`, `"Vulkan"`, or `"CPU"`).
    #[inline]
    pub fn active_backend(&self) -> &'static str {
        self.gpu
            .as_ref()
            .map_or("CPU", |g| g.active_backend_name())
    }
    /// Returns discovered Vulkan device properties when running on GPU.
    #[inline]
    pub fn gpu_device_info(&self) -> Option<&crate::gpu::GpuDeviceInfo> {
        self.gpu.as_ref().map(|g| g.device_info())
    }
    /// Returns whether the active CUDA GPU engine uses SmoothQuant `W_down`
    /// (`false` under baseline fast-per-row, `true` under opt-in smooth-wdown or a `gpu.smooth_wdown=true` container).
    #[inline]
    pub fn gpu_smooth_wdown(&self) -> Option<bool> {
        self.gpu.as_ref().and_then(|g| g.cuda_smooth_wdown())
    }
    /// Returns per-layer `W_down` weight kinds when running on GPU.
    #[inline]
    pub fn gpu_down_weight_kinds(&self) -> Option<Vec<crate::gpu::memory::GpuWeightKind>> {
        self.gpu.as_ref().map(|g| g.down_weight_kinds())
    }
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub(crate) fn split_gpu_cuda_for_test(
        &mut self,
    ) -> Option<(
        &mut crate::gpu::cuda_backend::CudaGpuEngine,
        &mut VocabEmbedder,
        &MemoryMappedModel,
        &AttentionMask,
    )> {
        let cuda = self.gpu.as_mut()?.cuda_mut()?;
        Some((
            cuda,
            &mut self.vocab_embedder,
            &self.mmap,
            &self.config.attention_mask,
        ))
    }
    /// Samples current VRAM usage and resident/streaming DMA stats when running on GPU.
    #[inline]
    pub fn gpu_memory_stats(&mut self) -> Option<crate::gpu::GpuMemoryStats> {
        self.gpu.as_mut().map(|g| g.memory_stats())
    }
    /// Returns the most recent GPU deep sub-stage, boundary, dispatch, clock, and ISA profile when running on GPU.
    #[inline]
    pub fn gpu_detailed_profile(&self) -> Option<&crate::gpu::profiler::GpuDetailedProfile> {
        self.gpu.as_ref().and_then(|g| g.last_detailed_profile())
    }
    /// Enables or disables opt-in `VK_KHR_shader_clock` intra-kernel instrumentation on GPU.
    #[inline]
    pub fn set_gpu_shader_clock(&mut self, enabled: bool) {
        if let Some(ref mut g) = self.gpu {
            g.set_shader_clock(enabled);
        }
    }
    /// Inspects per-pipeline hardware ISA metadata via CUDA (`cuFuncGetAttribute`) or Vulkan (`VK_KHR_pipeline_executable_properties`).
    #[inline]
    pub fn inspect_gpu_isa(
        &self,
    ) -> Option<Result<&[crate::gpu::pipelines::PipelineIsaStats], String>> {
        self.gpu.as_ref().map(|g| g.inspect_pipeline_isa())
    }
    /// Returns the solved CPU layer residency plan (`None` when GPU handles inference).
    #[inline]
    pub fn cpu_residency_plan(&self) -> Option<&crate::budget::CpuResidencyPlan> {
        self.cpu_residency.as_ref()
    }
    /// Encodes arbitrary input text into a normalized `MultiResEmbedding` and returns real executed FLOPs.
    pub fn embed(&mut self, text: &str) -> Result<(MultiResEmbedding, FlopCounter), GeruError> {
        self.embed_with_options(text, false)
    }
    /// Evaluates Stage-2 Cross-Encoder reranking relevance probability P(relevant | instruct, query, doc) in (0.0, 1.0) for a single document.
    pub fn rerank_single(&mut self, instruct: &str, query: &str, doc: &str) -> Result<f32, GeruError> {
        let (results, _) = self.rerank(instruct, query, &[doc])?;
        if let Some(first) = results.first() {
            Ok(first.score)
        } else {
            Ok(0.5)
        }
    }
    /// Encodes input text with an option to bypass final-layer single-token (`N=1`) slicing for mathematical equivalence testing.
    pub fn embed_with_options(
        &mut self,
        text: &str,
        force_full_final_layer: bool,
    ) -> Result<(MultiResEmbedding, FlopCounter), GeruError> {
        crate::diagnostics::set_mode_from_str("embed");
        crate::diagnostics::set_backend_from_str(self.active_backend());
        crate::diagnostics::set_stage(crate::diagnostics::ExecStage::Tokenize);
        let token_ids = self.tokenizer.encode(text, true);
        self.embed_tokens(&token_ids, force_full_final_layer)
    }
    /// Executes the full Transformer forward pass over pre-tokenized token IDs.
    pub fn embed_tokens(
        &mut self,
        token_ids: &[u32],
        force_full_final_layer: bool,
    ) -> Result<(MultiResEmbedding, FlopCounter), GeruError> {
        let (emb, flops, _) = self.embed_tokens_with_profile(token_ids, force_full_final_layer)?;
        Ok((emb, flops))
    }
    /// Resets hardware telemetry counters in the global thread pool.
    ///
    /// Also enables the per-task rdtsc/counter overhead gate in the pool worker
    /// loop and resets the tensor touch tracker so every deep profile reports
    /// the touches of its own profiling session.
    pub fn reset_deep_profiler(&self) {
        crate::telemetry::set_telemetry_enabled(true);
        self.tensor_tracker.reset();
        crate::kernels::global_thread_pool().reset_telemetry();
    }
    /// Generates a hardware deep profiling report across all worker threads.
    ///
    /// Wires in `TensorTouchTracker` and `DisjointMemoryAuditor` so every profiled
    /// run verifies that the model file mapping, all scratchpad activation buffers,
    /// the working projection buffers, and the pinned norm/bias vectors are pairwise
    /// disjoint (no aliasing), and reports which tensors each pipeline stage touched.
    pub fn generate_deep_profile_report(&self, nominal_freq_ghz: f64) -> crate::telemetry::DeepProfileReport {
        // Disjoint-memory audit: register every live compute buffer and verify that
        // no two ranges alias.
        let mut auditor = crate::telemetry::DisjointMemoryAuditor::new();
        let mmap_data = self.mmap.data();
        auditor.register_range("model_mmap", mmap_data.as_ptr(), mmap_data.len());
        let f4 = std::mem::size_of::<f32>();
        let sp = &self.scratchpad;
        if sp.max_seq_len > 0 {
            auditor.register_range("hidden", sp.hidden.as_ptr().cast(), sp.hidden.len() * f4);
            auditor.register_range("normed", sp.normed.as_ptr().cast(), sp.normed.len() * f4);
            auditor.register_range("q_buf", sp.q_buf.as_ptr().cast(), sp.q_buf.len() * f4);
            auditor.register_range("k_cache", sp.k_cache.as_ptr().cast(), sp.k_cache.len() * f4);
            auditor.register_range("v_cache", sp.v_cache.as_ptr().cast(), sp.v_cache.len() * f4);
            auditor.register_range("attn_out", sp.attn_out.as_ptr().cast(), sp.attn_out.len() * f4);
            auditor.register_range(
                "q8_1_scratch",
                sp.q8_1_scratch.as_ptr().cast(),
                sp.q8_1_scratch.len() * std::mem::size_of::<crate::kernels::BlockQ8_1>(),
            );
        }
        if !self.attn_proj.is_empty() {
            auditor.register_range("attn_proj", self.attn_proj.as_ptr().cast(), self.attn_proj.len() * f4);
        }
        auditor.register_range(
            "pinned_norms",
            self.pinned_norms.as_ptr().cast(),
            self.pinned_norms.len() * std::mem::size_of::<PinnedLayerNorms>(),
        );
        auditor.register_range("pinned_output_norm", self.pinned_output_norm.as_ptr().cast(), self.pinned_output_norm.len() * f4);

        let (disjoint_audit, disjoint_overlap) = match auditor.verify_disjoint() {
            Ok(result) => (Some(result), None),
            Err(e) => {
                eprintln!("[PROFILER WARN] {}", e);
                (None, Some(e))
            }
        };

        let tensor_audit = Some(self.tensor_tracker.generate_report());

        let mut report = crate::kernels::global_thread_pool().generate_deep_profile_report(
            nominal_freq_ghz,
            tensor_audit,
            disjoint_audit,
        );
        report.disjoint_overlap = disjoint_overlap;
        // Profiling session complete: disable per-task overhead collection so
        // un-profiled forward passes skip the worker-loop timing gate.
        crate::telemetry::set_telemetry_enabled(false);
        report
    }
    /// Encodes input text and returns embeddings, FLOPs, and detailed RDTSC LayerCycleProfiles.
    ///
    /// Stage timers inside `embed_tokens_with_profile` are gated behind the
    /// deep-profiling flag (zero overhead for the production `embed_tokens` path), so this
    /// entry point enables the gate for the duration of the call unless a deep-profiling
    /// session is already active -- otherwise the returned profiles would be zero-valued.
    pub fn embed_with_profile(
        &mut self,
        text: &str,
    ) -> Result<(MultiResEmbedding, FlopCounter, Vec<LayerCycleProfile>), GeruError> {
        let token_ids = self.tokenizer.encode(text, true);
        let session_active = crate::telemetry::is_telemetry_enabled();
        if !session_active {
            crate::telemetry::set_telemetry_enabled(true);
        }
        let result = self.embed_tokens_with_profile(&token_ids, false);
        if !session_active {
            crate::telemetry::set_telemetry_enabled(false);
        }
        result
    }
    /// Dynamically re-solves and applies a new Host System RAM cap (`max_ram_mb`,
    /// where `None` = `auto`) for CPU execution, trimming cached layer weights if needed.
    pub fn set_max_ram_mb(&mut self, max_ram_mb: Option<u64>) -> Result<(), GeruError> {
        if self.gpu.is_some() {
            self.config.max_ram_mb = max_ram_mb;
            return Ok(());
        }
        let max_seq_len = self.scratchpad.max_seq_len.max(
            self.model.hyperparams.context_length.min(2048).max(128),
        );
        let scratch_bytes = EphemeralKvScratchpad::estimated_ram_bytes(
            max_seq_len,
            self.scratchpad.d_model,
            self.scratchpad.d_ffn,
            self.scratchpad.n_heads,
            self.scratchpad.n_kv_heads,
            self.scratchpad.head_dim,
        );
        let extra_enc_elems = self.pinned_output_norm_bias.as_ref().map_or(0, Vec::len)
            + self.pinned_token_embd_norm.len()
            + self.pinned_token_embd_norm_bias.as_ref().map_or(0, Vec::len)
            + self.pinned_position_embd.len()
            + self.pinned_token_types.len();
        let pinned_norms_bytes = estimate_pinned_norms_ram_bytes(
            &self.pinned_norms,
            &self.pinned_output_norm,
            extra_enc_elems,
        );
        let fixed_cpu_ram = crate::budget::estimate_cpu_fixed_ram_bytes(
            scratch_bytes,
            pinned_norms_bytes,
            self.vocab_embedder.token_embd.byte_len,
        );
        let layer_bytes =
            compute_cpu_layer_bytes(&self.model.layers, self.requant_cache.as_deref());
        let plan = crate::budget::plan_cpu_layer_residency(
            max_ram_mb,
            &layer_bytes,
            fixed_cpu_ram,
            self.config.effective_stream_slots(),
            crate::budget::probe_free_ram(),
        )
        .map_err(GeruError::InvalidConfig)?;

        self.config.max_ram_mb = max_ram_mb;
        self.vocab_embedder.trim_cold_pages = !plan.is_full_resident || max_ram_mb.is_some();
        self.mmap
            .apply_cpu_residency_plan(&plan, &self.model.layers, self.config.num_threads);
        if !plan.is_full_resident {
            MemoryMappedModel::trim_working_set();
        }
        self.cpu_residency = Some(plan);
        self.cpu_scratch_reserved_bytes = self.cpu_scratch_reserved_bytes.max(scratch_bytes);
        Ok(())
    }
    /// Updates the ring-buffer lookahead slot count (`[2, MAX_STREAM_SLOTS]`) for bounded streaming.
    pub fn set_stream_slots(&mut self, slots: usize) {
        self.config.stream_slots = Some(slots.clamp(2, crate::memory::MAX_STREAM_SLOTS));
        self.mmap.set_stream_slots(slots);
    }
    /// Preloads and pre-packs GEMM weight tensors for `layer_idx` into `rowq8_cache`.
    pub fn preload_layer_weights(&self, layer_idx: usize, num_threads: usize) -> Result<(), GeruError> {
        let Some(layer) = self.model.layers.get(layer_idx) else {
            return Ok(());
        };
        let guard = self.mmap.acquire_layer_guard(layer, None)?;
        if !rowq8_enabled() {
            return Ok(());
        }
        let d_model = self.scratchpad.d_model;
        let d_ffn = self.scratchpad.d_ffn;
        let n_heads = self.scratchpad.n_heads;
        let n_kv_heads = self.scratchpad.n_kv_heads;
        let head_dim = self.scratchpad.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;

        if let Some(desc) = &layer.attn_q {
            let _ = rowq8_for(&guard, desc, d_model, q_dim, num_threads)?;
        }
        if let Some(desc) = &layer.attn_k {
            let _ = rowq8_for(&guard, desc, d_model, kv_dim, num_threads)?;
        }
        if let Some(desc) = &layer.attn_v {
            let _ = rowq8_for(&guard, desc, d_model, kv_dim, num_threads)?;
        }
        if let Some(desc) = &layer.attn_output {
            let _ = rowq8_for(&guard, desc, q_dim, d_model, num_threads)?;
        }
        if let Some(desc) = &layer.ffn_down {
            let _ = rowq8_for(&guard, desc, d_ffn, d_model, num_threads)?;
        }
        Ok(())
    }
    #[inline]
    pub fn ensure_attn_proj_capacity(&mut self, tokens: usize) {
        let needed = tokens
            .checked_mul(self.scratchpad.d_model)
            .expect("attn_proj buffer capacity overflow");
        if self.attn_proj.len() < needed {
            self.attn_proj.resize(needed, 0.0);
        }
    }
    pub(super) fn ensure_cpu_scratchpad_capacity(
        &mut self,
        req_tokens: usize,
        req_rope_tokens: usize,
        req_attn_proj_tokens: usize,
        force_attn_proj: bool,
    ) -> Result<(), GeruError> {
        let is_enc = self.is_encoder_style();
        let is_gated_enc = is_enc
            && self.model.layers.iter().any(|l| {
                l.ffn_gate.is_some()
                    || l.other_tensors
                        .keys()
                        .any(|k| k.ends_with("ffn_gate_up.weight"))
            });
        let enc_ffn_bytes_per_elem: u64 = if is_gated_enc { 8 } else { 4 };
        let encoder_ffn_bytes = |tokens: usize| -> Result<u64, GeruError> {
            if is_enc {
                (tokens as u64)
                    .checked_mul(self.scratchpad.d_ffn as u64)
                    .and_then(|v| v.checked_mul(enc_ffn_bytes_per_elem))
                    .ok_or_else(|| {
                        GeruError::InvalidConfig("Encoder FFN scratchpad size overflow".to_string())
                    })
            } else {
                Ok(0)
            }
        };
        if req_tokens > self.scratchpad.max_seq_len {
            let new_cap = req_tokens.next_power_of_two();
            let current_scratch_bytes = if self.scratchpad.max_seq_len > 0 {
                EphemeralKvScratchpad::estimated_ram_bytes(
                    self.scratchpad.max_seq_len,
                    self.scratchpad.d_model,
                    self.scratchpad.d_ffn,
                    self.scratchpad.n_heads,
                    self.scratchpad.n_kv_heads,
                    self.scratchpad.head_dim,
                )
                .saturating_add(encoder_ffn_bytes(self.scratchpad.max_seq_len)?)
            } else {
                0
            };
            let old_scratch_bytes = self.cpu_scratch_reserved_bytes.max(current_scratch_bytes);
            let new_scratch_bytes = EphemeralKvScratchpad::estimated_ram_bytes(
                new_cap,
                self.scratchpad.d_model,
                self.scratchpad.d_ffn,
                self.scratchpad.n_heads,
                self.scratchpad.n_kv_heads,
                self.scratchpad.head_dim,
            )
            .checked_add(encoder_ffn_bytes(req_tokens)?)
            .ok_or_else(|| GeruError::InvalidConfig("CPU scratchpad size overflow".to_string()))?;
            if new_scratch_bytes > old_scratch_bytes {
                if let (Some(cap_mb), Some(plan)) =
                    (self.config.effective_max_ram_mb(), self.cpu_residency.as_ref())
                {
                    let cap_bytes = cap_mb.saturating_mul(1024 * 1024);
                    let projected_peak = plan
                        .estimated_peak_ram_bytes
                        .saturating_sub(old_scratch_bytes)
                        .saturating_add(new_scratch_bytes);
                    if projected_peak > cap_bytes {
                        return Err(GeruError::InvalidConfig(format!(
                            "Input sequence length ({req_tokens} tokens) expands CPU KV scratchpad to {:.1} MiB peak RAM, exceeding --max-ram-mb {cap_mb} MiB",
                            projected_peak as f64 / (1024.0 * 1024.0),
                        )));
                    }
                }
            }
            self.scratchpad = EphemeralKvScratchpad::new(
                new_cap,
                self.scratchpad.d_model,
                self.scratchpad.d_ffn,
                self.scratchpad.n_heads,
                self.scratchpad.n_kv_heads,
                self.scratchpad.head_dim,
            );
            if new_scratch_bytes > old_scratch_bytes {
                self.cpu_scratch_reserved_bytes = new_scratch_bytes;
                if let Some(plan) = self.cpu_residency.as_mut() {
                    plan.estimated_peak_ram_bytes = plan
                        .estimated_peak_ram_bytes
                        .saturating_sub(old_scratch_bytes)
                        .saturating_add(new_scratch_bytes);
                }
            }
            if force_attn_proj || !crate::kernels::pair_q8_1_supported() {
                let attn_proj_elems = new_cap
                    .checked_mul(self.scratchpad.d_model)
                    .ok_or_else(|| {
                        GeruError::InvalidConfig("attn_proj buffer size overflow".to_string())
                    })?;
                self.attn_proj = vec![0.0f32; attn_proj_elems];
            }
        } else if is_enc {
            let enc_bytes = encoder_ffn_bytes(req_tokens)?;
            let base_bytes = EphemeralKvScratchpad::estimated_ram_bytes(
                self.scratchpad.max_seq_len,
                self.scratchpad.d_model,
                self.scratchpad.d_ffn,
                self.scratchpad.n_heads,
                self.scratchpad.n_kv_heads,
                self.scratchpad.head_dim,
            );
            let new_scratch_bytes = base_bytes
                .checked_add(enc_bytes)
                .ok_or_else(|| GeruError::InvalidConfig("CPU encoder scratchpad size overflow".to_string()))?;
            let old_scratch_bytes = self.cpu_scratch_reserved_bytes.max(base_bytes);
            if new_scratch_bytes > old_scratch_bytes {
                if let (Some(cap_mb), Some(plan)) =
                    (self.config.effective_max_ram_mb(), self.cpu_residency.as_ref())
                {
                    let cap_bytes = cap_mb.saturating_mul(1024 * 1024);
                    let projected_peak = plan
                        .estimated_peak_ram_bytes
                        .saturating_sub(old_scratch_bytes)
                        .saturating_add(new_scratch_bytes);
                    if projected_peak > cap_bytes {
                        return Err(GeruError::InvalidConfig(format!(
                            "Encoder FFN buffer ({req_tokens} tokens) expands CPU RAM to {:.1} MiB peak, exceeding --max-ram-mb {cap_mb} MiB",
                            projected_peak as f64 / (1024.0 * 1024.0),
                        )));
                    }
                }
                self.cpu_scratch_reserved_bytes = new_scratch_bytes;
                if let Some(plan) = self.cpu_residency.as_mut() {
                    plan.estimated_peak_ram_bytes = plan
                        .estimated_peak_ram_bytes
                        .saturating_sub(old_scratch_bytes)
                        .saturating_add(new_scratch_bytes);
                }
            }
        }
        if req_rope_tokens > self.rope_table.max_seq_len {
            self.rope_table = RopeTable::try_new_with_neox(
                req_rope_tokens.next_power_of_two(),
                self.rope_table.head_dim,
                self.rope_table.rope_theta,
                self.rope_table.rope_neox,
            )?;
        }
        if force_attn_proj || !crate::kernels::pair_q8_1_supported() {
            self.ensure_attn_proj_capacity(req_attn_proj_tokens);
        }
        self.scratchpad.ensure_normed_capacity(req_tokens);
        Ok(())
    }
    /// Executes the full Transformer forward pass over pre-tokenized token IDs,
    /// collecting high-precision CPU hardware Time Stamp Counter (RDTSC) LayerCycleProfiles.
    ///
    /// Stage profiles are only collected while deep profiling is enabled (see
    /// [`Self::reset_deep_profiler`] or [`Self::embed_with_profile`]); the production
    /// [`Self::embed_tokens`] path delegates here with the gate closed and discards the
    /// zero-valued profiles, carrying no rdtsc overhead.
    #[inline]
    pub fn effective_attention_mask(&self) -> AttentionMask {
        if !self.model.hyperparams.default_causal_attention
            && matches!(self.config.attention_mask, AttentionMask::Causal)
        {
            AttentionMask::Bidirectional
        } else {
            self.config.attention_mask.clone()
        }
    }
    #[inline]
    pub(super) fn is_encoder_style(&self) -> bool {
        let hp = &self.model.hyperparams;
        hp.use_layer_norm
            || hp.post_norm
            || hp.has_position_embd
            || !self.pinned_token_embd_norm.is_empty()
            || !self.pinned_token_types.is_empty()
            || self.model.layers.iter().any(|l| {
                l.ffn_gate.is_none()
                    && l.other_tensors
                        .keys()
                        .all(|k| !k.ends_with("ffn_gate_up.weight"))
            })
    }
    pub fn embed_tokens_with_segment_ids(
        &mut self,
        token_ids: &[u32],
        token_type_ids: Option<&[u32]>,
        force_full_final_layer: bool,
    ) -> Result<(MultiResEmbedding, FlopCounter), GeruError> {
        let (emb, flops, _) = self.embed_tokens_with_profile_and_segments(
            token_ids,
            token_type_ids,
            force_full_final_layer,
        )?;
        Ok((emb, flops))
    }
    pub fn embed_tokens_with_profile(
        &mut self,
        token_ids: &[u32],
        force_full_final_layer: bool,
    ) -> Result<(MultiResEmbedding, FlopCounter, Vec<LayerCycleProfile>), GeruError> {
        self.embed_tokens_with_profile_and_segments(token_ids, None, force_full_final_layer)
    }
}
