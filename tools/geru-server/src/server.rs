// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! TCP listener, Hyper HTTP/1.1 connection loop, and graceful shutdown.

use std::convert::Infallible;
use std::future::Future;
use std::net::SocketAddr;
use std::pin::pin;
use std::sync::Arc;
use std::task::Poll;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::{TokioIo, TokioTimer};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tokio::task::JoinSet;

use crate::http::{handle_request, AppState};
use crate::worker::{spawn_worker, EmbedWorkerBackend, WorkerThread};

/// Result of racing two futures to first completion.
pub enum RaceOutcome<A, B> {
    First(A),
    Second(B),
}

/// Polls two futures concurrently until either completes first.
pub async fn race2<F1, F2>(f1: F1, f2: F2) -> RaceOutcome<F1::Output, F2::Output>
where
    F1: Future,
    F2: Future,
{
    let mut f1 = pin!(f1);
    let mut f2 = pin!(f2);
    std::future::poll_fn(|cx| {
        if let Poll::Ready(v) = f1.as_mut().poll(cx) {
            return Poll::Ready(RaceOutcome::First(v));
        }
        if let Poll::Ready(v) = f2.as_mut().poll(cx) {
            return Poll::Ready(RaceOutcome::Second(v));
        }
        Poll::Pending
    })
    .await
}

/// Runtime options for binding and running the HTTP server.
pub struct ServerRuntimeOptions {
    pub host: String,
    pub port: u16,
    pub model_name: String,
    pub api_key: Option<String>,
    pub max_body_bytes: usize,
    pub max_queue: usize,
    pub request_timeout: Duration,
}

/// Bound TCP listener paired with an initialized inference worker ready to serve.
pub struct BoundServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    state: Arc<AppState>,
    worker_thread: WorkerThread,
}

impl BoundServer {
    /// Returns the actual bound socket address (useful when binding to port `0`).
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Runs the HTTP/1.1 accept loop until `shutdown` resolves, then drains connections and joins the worker.
    pub async fn serve_until<F>(self, shutdown: F) -> std::io::Result<()>
    where
        F: Future<Output = ()>,
    {
        self.serve_until_with_drain_timeout(shutdown, Duration::from_secs(5))
            .await
    }

    /// Runs the HTTP/1.1 accept loop until `shutdown` resolves, draining active connections up to `drain_timeout`.
    pub async fn serve_until_with_drain_timeout<F>(
        self,
        shutdown: F,
        drain_timeout: Duration,
    ) -> std::io::Result<()>
    where
        F: Future<Output = ()>,
    {
        let BoundServer {
            listener,
            local_addr: _,
            state,
            worker_thread,
        } = self;

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let mut join_set = JoinSet::new();

        let mut shutdown = pin!(shutdown);

        loop {
            while join_set.try_join_next().is_some() {}

            let accept_res = match race2(shutdown.as_mut(), listener.accept()).await {
                RaceOutcome::First(()) => break,
                RaceOutcome::Second(res) => res,
            };
            let (stream, _peer) = match accept_res {
                Ok(pair) => pair,
                Err(err) => {
                    eprintln!(
                        "[WARN] TCP accept failed: {}",
                        geru_format::sanitize_for_terminal(&err.to_string())
                    );
                    continue;
                }
            };
            let _ = stream.set_nodelay(true);
            let io = TokioIo::new(stream);
            let conn_state = Arc::clone(&state);
            let mut conn_shutdown = shutdown_rx.clone();

            join_set.spawn(async move {
                let header_timeout = conn_state
                    .request_timeout
                    .min(Duration::from_secs(31_536_000));
                let service = service_fn(move |req| {
                    let req_state = Arc::clone(&conn_state);
                    async move { Ok::<_, Infallible>(handle_request(req_state, req).await) }
                });
                let conn = http1::Builder::new()
                    .timer(TokioTimer::new())
                    .header_read_timeout(header_timeout)
                    .keep_alive(true)
                    .pipeline_flush(true)
                    .writev(false)
                    .serve_connection(io, service);
                let mut conn = pin!(conn);

                if let RaceOutcome::Second(_) =
                    race2(conn.as_mut(), conn_shutdown.changed()).await
                {
                    conn.as_mut().graceful_shutdown();
                    let _ = conn.await;
                }
            });
        }

        // Notify active keep-alive connections to finish any in-flight request and close.
        let _ = shutdown_tx.send(true);
        drop(listener);
        drop(state);

        // Drain spawned connection tasks; abort any stragglers before joining `"geru-infer"`
        // so every `WorkerClient` sender clone is dropped even on a `current_thread` runtime.
        if tokio::time::timeout(drain_timeout, async {
            while join_set.join_next().await.is_some() {}
        })
        .await
        .is_err()
        {
            join_set.abort_all();
            while join_set.join_next().await.is_some() {}
        }

        worker_thread.join();
        Ok(())
    }
}

/// Binds the TCP socket and spawns the dedicated `"geru-infer"` blocking worker thread.
pub async fn bind_server<B: EmbedWorkerBackend>(
    backend: B,
    opts: ServerRuntimeOptions,
) -> Result<BoundServer, String> {
    let bind_addr = format_bind_addr(&opts.host, opts.port);
    let listener = TcpListener::bind(&bind_addr).await.map_err(|e| {
        format!(
            "Failed to bind {}: {}",
            geru_format::sanitize_for_terminal(&bind_addr),
            geru_format::sanitize_for_terminal(&e.to_string())
        )
    })?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| format!("Failed to read bound socket address: {}", e))?;

    let (worker, worker_thread) = spawn_worker(backend, opts.max_queue)
        .map_err(|e| format!("Failed to spawn inference worker thread: {}", e))?;

    let created_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let state = Arc::new(AppState::new(
        opts.model_name,
        opts.api_key,
        opts.max_body_bytes,
        opts.request_timeout,
        worker,
        created_unix,
    ));

    Ok(BoundServer {
        listener,
        local_addr,
        state,
        worker_thread,
    })
}

fn format_bind_addr(host: &str, port: u16) -> String {
    let trimmed = host.trim();
    if trimmed.contains(':') && !trimmed.starts_with('[') {
        format!("[{trimmed}]:{port}")
    } else {
        format!("{trimmed}:{port}")
    }
}
