// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Standalone binary entrypoint for `geru-server`.

#![forbid(unsafe_code)]

use std::path::Path;
use std::time::Duration;

use geru_format::sanitize_for_terminal;
use geru_rt::diagnostics::redact_path_to_basename;
use geru_rt::engine::{EngineConfig, GeruEngine};
use geru_rt::fs_util::{harden_cli_dll_search_order, resolve_default_geru_model};

use geru_server::cli::{
    parse_cli_args, resolve_model_name, startup_bind_warning, ParseOutcome,
};
use geru_server::server::{bind_server, ServerRuntimeOptions};

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        match signal(SignalKind::terminate()) {
            Ok(mut sigterm) => {
                let _ = geru_server::server::race2(tokio::signal::ctrl_c(), sigterm.recv()).await;
            }
            Err(_) => {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

fn run() -> Result<i32, String> {
    let cfg = match parse_cli_args() {
        Ok(ParseOutcome::ExitInfo(msg)) => {
            println!("{msg}");
            return Ok(0);
        }
        Ok(ParseOutcome::Run(cfg)) => cfg,
        Err(err) => {
            eprintln!("[ERROR] {}", sanitize_for_terminal(&err));
            return Ok(3);
        }
    };

    let model_path = cfg.model_path.clone().unwrap_or_else(|| {
        resolve_default_geru_model()
            .to_string_lossy()
            .into_owned()
    });

    let mut engine_cfg = EngineConfig {
        device: cfg.device,
        max_ram_mb: cfg.max_ram_mb,
        max_vram_mb: cfg.max_vram_mb,
        ..EngineConfig::default()
    };
    if let Some(threads) = cfg.threads {
        engine_cfg.num_threads = threads;
    }
    engine_cfg
        .validate_flags()
        .map_err(|e| format!("Invalid engine configuration: {}", sanitize_for_terminal(&e.to_string())))?;

    let engine = GeruEngine::open(&model_path, engine_cfg).map_err(|e| {
        let model_label = redact_path_to_basename(&model_path);
        format!(
            "Failed to open model '{}': {}",
            sanitize_for_terminal(&model_label),
            sanitize_for_terminal(&e.to_string())
        )
    })?;

    let model_name = resolve_model_name(
        cfg.model_name.as_deref(),
        engine.model.metadata.get_str("general.name"),
        Path::new(&model_path),
    );
    let backend_name = engine.active_backend();
    let d_model = engine.model.hyperparams.embedding_length;

    if let Some(warn) = startup_bind_warning(&cfg.host, cfg.api_key.is_some()) {
        eprintln!("{warn}");
    }

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("Failed to initialize async runtime: {e}"))?;

    let opts = ServerRuntimeOptions {
        host: cfg.host.clone(),
        port: cfg.port,
        model_name: model_name.clone(),
        api_key: cfg.api_key.clone(),
        max_body_bytes: cfg.max_body_bytes(),
        max_queue: cfg.max_queue,
        request_timeout: Duration::from_secs(cfg.request_timeout_secs),
    };

    rt.block_on(async move {
        let server = bind_server(engine, opts).await?;
        eprintln!(
            "[GERU-SERVER] Listening on http://{} (model='{}', d_model={}, backend={}, auth={}, max_queue={}, max_body_mb={}, timeout_secs={})",
            server.local_addr(),
            model_name,
            d_model,
            backend_name,
            cfg.api_key.is_some(),
            cfg.max_queue,
            cfg.max_body_mb,
            cfg.request_timeout_secs
        );
        server
            .serve_until(shutdown_signal())
            .await
            .map_err(|e| format!("Server error: {e}"))
    })?;

    Ok(0)
}

fn main() {
    harden_cli_dll_search_order();
    match run() {
        Ok(code) => {
            if code != 0 {
                std::process::exit(code);
            }
        }
        Err(err) => {
            eprintln!("[ERROR] {}", sanitize_for_terminal(&err));
            std::process::exit(1);
        }
    }
}
