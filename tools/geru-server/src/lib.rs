// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! OpenAI-compatible HTTP/1.1 embeddings server library for GERu.

#![forbid(unsafe_code)]

pub mod auth;
pub mod cli;
pub mod http;
pub mod server;
pub mod worker;

pub use cli::{
    is_loopback_host, parse_args_with_env, parse_cli_args, resolve_model_name,
    startup_bind_warning, ParseOutcome, ServerConfig,
};
pub use server::{bind_server, BoundServer, ServerRuntimeOptions};
pub use worker::{spawn_worker, EmbedWorkerBackend, WorkerClient, WorkerThread};
