// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Live loopback HTTP/1.1 integration tests for `geru-server`.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use base64::Engine as _;
use geru_rt::engine::{EngineConfig, GeruEngine};
use geru_rt::error::GeruError;
use geru_rt::generator::{generate_canonical_gguf_v3, ModelArchPreset};
use geru_rt::types::DevicePreference;
use tokio::sync::oneshot;

use geru_server::http::{EmbeddingsResponse, ModelsListResponse, OpenAiErrorEnvelope};
use geru_server::server::{bind_server, ServerRuntimeOptions};
use geru_server::worker::EmbedWorkerBackend;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempModelGuard {
    path: PathBuf,
}

impl TempModelGuard {
    fn new_mini_test(tag: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "geru_server_test_{}_{}_{}.gguf",
            std::process::id(),
            tag,
            seq
        ));
        let _ = std::fs::remove_file(&path);
        let written = generate_canonical_gguf_v3(&path, ModelArchPreset::MiniTest, Some(1), None)
            .expect("generate MiniTest 1L GGUF");
        assert!(written > 0);
        Self { path }
    }
}

impl Drop for TempModelGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

struct TestServerHandle {
    addr: SocketAddr,
    shutdown_tx: Option<oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl TestServerHandle {
    fn spawn_with_drain_timeout<B: EmbedWorkerBackend>(
        backend: B,
        opts: ServerRuntimeOptions,
        drain_timeout: Duration,
    ) -> Self {
        let (addr_tx, addr_rx) = std::sync::mpsc::channel::<Result<SocketAddr, String>>();
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

        let thread = std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("build test tokio runtime");
            rt.block_on(async move {
                match bind_server(backend, opts).await {
                    Ok(bound) => {
                        let addr = bound.local_addr();
                        let _ = addr_tx.send(Ok(addr));
                        let _ = bound
                            .serve_until_with_drain_timeout(
                                async move {
                                    let _ = shutdown_rx.await;
                                },
                                drain_timeout,
                            )
                            .await;
                    }
                    Err(e) => {
                        let _ = addr_tx.send(Err(e));
                    }
                }
            });
        });

        let addr = addr_rx
            .recv()
            .expect("receive bound address")
            .expect("bind server");
        Self {
            addr,
            shutdown_tx: Some(shutdown_tx),
            thread: Some(thread),
        }
    }

    fn spawn<B: EmbedWorkerBackend>(backend: B, opts: ServerRuntimeOptions) -> Self {
        Self::spawn_with_drain_timeout(backend, opts, Duration::from_secs(5))
    }

    fn shutdown(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for TestServerHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct HttpResponse {
    status: u16,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

impl HttpResponse {
    fn body_str(&self) -> &str {
        std::str::from_utf8(&self.body).expect("utf-8 body")
    }
}

fn send_raw_request(
    stream: &mut TcpStream,
    raw_http: &[u8],
) -> HttpResponse {
    stream.write_all(raw_http).expect("write HTTP request");
    stream.flush().expect("flush HTTP request");
    read_http_response(stream)
}

fn send_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> HttpResponse {
    let mut stream = TcpStream::connect(addr).expect("connect loopback server");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("set read timeout");
    let raw = build_http_request(addr, method, path, headers, body, true);
    send_raw_request(&mut stream, &raw)
}

fn build_http_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &[u8],
    close_conn: bool,
) -> Vec<u8> {
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\n");
    if close_conn {
        req.push_str("Connection: close\r\n");
    } else {
        req.push_str("Connection: keep-alive\r\n");
    }
    let has_content_len = headers
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("content-length"));
    let has_transfer_enc = headers
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("transfer-encoding"));
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    if !body.is_empty() && !has_content_len && !has_transfer_enc {
        req.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    req.push_str("\r\n");
    let mut out = req.into_bytes();
    out.extend_from_slice(body);
    out
}

fn read_http_response(stream: &mut TcpStream) -> HttpResponse {
    let mut reader = BufReader::new(stream.try_clone().expect("clone TcpStream"));
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .expect("read HTTP status line");
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .expect("parse HTTP status code");

    let mut headers = HashMap::new();
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).expect("read header line");
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let content_len = headers
        .get("content-length")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body).expect("read HTTP body");
    }

    HttpResponse {
        status,
        headers,
        body,
    }
}

fn open_cpu_mini_engine(path: &std::path::Path) -> GeruEngine {
    let cfg = EngineConfig {
        device: DevicePreference::Cpu,
        num_threads: 2,
        ..EngineConfig::default()
    };
    GeruEngine::open(path, cfg).expect("open MiniTest GeruEngine")
}

fn default_opts(model_name: &str) -> ServerRuntimeOptions {
    ServerRuntimeOptions {
        host: "127.0.0.1".to_string(),
        port: 0,
        model_name: model_name.to_string(),
        api_key: None,
        max_body_bytes: 1024 * 1024,
        max_queue: 16,
        request_timeout: Duration::from_secs(10),
    }
}

fn assert_vec_close(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len(), "dimension mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (a - e).abs();
        assert!(
            diff < tol,
            "index {i} differs by {diff} (actual={a}, expected={e}, tol={tol})"
        );
    }
}

#[test]
fn integration_health_models_embeddings_parity_mrl_base64_and_keepalive() {
    let model = TempModelGuard::new_mini_test("parity");
    let server_engine = open_cpu_mini_engine(&model.path);
    let mut ref_engine = open_cpu_mini_engine(&model.path);

    let srv = TestServerHandle::spawn(server_engine, default_opts("mini-test-embed"));

    // Health endpoint check
    let health = send_request(srv.addr, "GET", "/health", &[], b"");
    assert_eq!(health.status, 200);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(health.body_str()).unwrap()["status"],
        "ok"
    );

    // Models listing check
    let models = send_request(srv.addr, "GET", "/v1/models", &[], b"");
    assert_eq!(models.status, 200);
    let models_json: ModelsListResponse = serde_json::from_slice(&models.body).unwrap();
    assert_eq!(models_json.object, "list");
    assert_eq!(models_json.data.len(), 1);
    assert_eq!(models_json.data[0].id, "mini-test-embed");
    assert_eq!(models_json.data[0].owned_by, "geru");

    // Single string float embedding and numerical parity (< 1e-6)
    let prompt_a = "Hello GERu local server";
    let (ref_a, _) = ref_engine.embed(prompt_a).expect("ref embed A");
    let req_a = serde_json::json!({
        "model": "mini-test-embed",
        "input": prompt_a
    })
    .to_string();
    let resp_a = send_request(
        srv.addr,
        "POST",
        "/v1/embeddings",
        &[("Content-Type", "application/json")],
        req_a.as_bytes(),
    );
    assert_eq!(resp_a.status, 200);
    let parsed_a: EmbeddingsResponse = serde_json::from_slice(&resp_a.body).unwrap();
    assert_eq!(parsed_a.object, "list");
    assert_eq!(parsed_a.model, "mini-test-embed");
    assert_eq!(parsed_a.data.len(), 1);
    assert_eq!(parsed_a.data[0].index, 0);
    assert_eq!(
        parsed_a.usage.prompt_tokens,
        ref_engine.tokenizer.encode(prompt_a, true).len()
    );
    assert_eq!(parsed_a.usage.total_tokens, parsed_a.usage.prompt_tokens);
    match &parsed_a.data[0].embedding {
        geru_server::http::EmbeddingValue::Float(vec) => {
            assert_eq!(vec.len(), 128);
            assert_vec_close(vec, &ref_a.fp32, 1e-6);
        }
        _ => panic!("expected float embedding"),
    }

    // Base64 LE IEEE-754 f32 bit-exact parity
    let req_b64 = serde_json::json!({
        "input": prompt_a,
        "encoding_format": "base64"
    })
    .to_string();
    let resp_b64 = send_request(
        srv.addr,
        "POST",
        "/v1/embeddings",
        &[("Content-Type", "application/json")],
        req_b64.as_bytes(),
    );
    assert_eq!(resp_b64.status, 200);
    let parsed_b64: EmbeddingsResponse = serde_json::from_slice(&resp_b64.body).unwrap();
    match &parsed_b64.data[0].embedding {
        geru_server::http::EmbeddingValue::Base64(b64) => {
            let raw = BASE64_STANDARD.decode(b64).expect("decode base64");
            assert_eq!(raw.len(), 128 * 4);
            let decoded: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            for (i, (&d, &r)) in decoded.iter().zip(ref_a.fp32.iter()).enumerate() {
                assert_eq!(
                    d.to_bits(),
                    r.to_bits(),
                    "base64 bit mismatch at index {i}"
                );
            }
        }
        _ => panic!("expected base64 embedding"),
    }

    // MRL dimensions=64 parity; the batch call below verifies restored d_model=128
    ref_engine.config.mrl_dim = Some(64);
    let (ref_mrl, _) = ref_engine.embed(prompt_a).expect("ref embed MRL 64");
    ref_engine.config.mrl_dim = None;

    let req_mrl = serde_json::json!({
        "input": prompt_a,
        "dimensions": 64
    })
    .to_string();
    let resp_mrl = send_request(
        srv.addr,
        "POST",
        "/v1/embeddings",
        &[("Content-Type", "application/json")],
        req_mrl.as_bytes(),
    );
    assert_eq!(resp_mrl.status, 200);
    let parsed_mrl: EmbeddingsResponse = serde_json::from_slice(&resp_mrl.body).unwrap();
    match &parsed_mrl.data[0].embedding {
        geru_server::http::EmbeddingValue::Float(vec) => {
            assert_eq!(vec.len(), 64);
            assert_vec_close(vec, &ref_mrl.fp32, 1e-6);
        }
        _ => panic!("expected float embedding"),
    }

    // Batch Vec<String> ordering, restored d_model parity, and HTTP/1.1 Keep-Alive reuse
    let prompt_b = "Second batch item";
    let (ref_b, _) = ref_engine.embed(prompt_b).expect("ref embed B");
    let expected_tokens = ref_engine.tokenizer.encode(prompt_a, true).len()
        + ref_engine.tokenizer.encode(prompt_b, true).len();

    let mut ka_stream = TcpStream::connect(srv.addr).expect("connect keep-alive");
    ka_stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();

    let batch_req = serde_json::json!({
        "input": [prompt_a, prompt_b]
    })
    .to_string();
    let raw_batch = build_http_request(
        srv.addr,
        "POST",
        "/v1/embeddings",
        &[("Content-Type", "application/json")],
        batch_req.as_bytes(),
        false,
    );
    let resp_batch = send_raw_request(&mut ka_stream, &raw_batch);
    assert_eq!(resp_batch.status, 200);
    let parsed_batch: EmbeddingsResponse = serde_json::from_slice(&resp_batch.body).unwrap();
    assert_eq!(parsed_batch.data.len(), 2);
    assert_eq!(parsed_batch.data[0].index, 0);
    assert_eq!(parsed_batch.data[1].index, 1);
    assert_eq!(parsed_batch.usage.prompt_tokens, expected_tokens);
    match &parsed_batch.data[0].embedding {
        geru_server::http::EmbeddingValue::Float(v) => assert_vec_close(v, &ref_a.fp32, 1e-6),
        _ => panic!("expected float"),
    }
    match &parsed_batch.data[1].embedding {
        geru_server::http::EmbeddingValue::Float(v) => assert_vec_close(v, &ref_b.fp32, 1e-6),
        _ => panic!("expected float"),
    }

    // Reuse the exact same TCP connection for a second Keep-Alive request (GET /health)
    let raw_health_ka = build_http_request(srv.addr, "GET", "/health", &[], b"", true);
    let resp_health_ka = send_raw_request(&mut ka_stream, &raw_health_ka);
    assert_eq!(resp_health_ka.status, 200);
}

#[test]
fn integration_bearer_auth_and_error_envelopes_and_prompt_non_leakage() {
    let model = TempModelGuard::new_mini_test("auth_errors");
    let engine = open_cpu_mini_engine(&model.path);
    let mut opts = default_opts("auth-model");
    opts.api_key = Some("top-secret-key-42".to_string());
    opts.max_body_bytes = 256;

    let srv = TestServerHandle::spawn(engine, opts);

    // /health remains open without Bearer auth
    let health = send_request(srv.addr, "GET", "/health", &[], b"");
    assert_eq!(health.status, 200);

    // /v1/models requires Bearer auth
    let models_unauth = send_request(srv.addr, "GET", "/v1/models", &[], b"");
    assert_eq!(models_unauth.status, 401);
    assert_eq!(
        models_unauth
            .headers
            .get("www-authenticate")
            .map(String::as_str),
        Some("Bearer")
    );
    let err_env: OpenAiErrorEnvelope = serde_json::from_slice(&models_unauth.body).unwrap();
    assert_eq!(err_env.error.code, "invalid_api_key");

    // Wrong Bearer token rejected on /v1/embeddings
    let emb_bad_key = send_request(
        srv.addr,
        "POST",
        "/v1/embeddings",
        &[
            ("Authorization", "Bearer wrong-key"),
            ("Content-Type", "application/json"),
        ],
        br#"{"input":"hello"}"#,
    );
    assert_eq!(emb_bad_key.status, 401);

    // Duplicate Authorization headers must be rejected rather than trusting the first entry
    let models_dup_auth = send_request(
        srv.addr,
        "GET",
        "/v1/models",
        &[
            ("Authorization", "Bearer top-secret-key-42"),
            ("Authorization", "Bearer wrong-key"),
        ],
        b"",
    );
    assert_eq!(models_dup_auth.status, 401);

    // Valid Bearer token succeeds on /v1/models and /v1/embeddings
    let models_ok = send_request(
        srv.addr,
        "GET",
        "/v1/models",
        &[("Authorization", "Bearer top-secret-key-42")],
        b"",
    );
    assert_eq!(models_ok.status, 200);

    let auth_hdr = ("Authorization", "Bearer top-secret-key-42");

    // 400 checks: empty array, dimensions=0, dimensions>d_model, invalid encoding_format, malformed JSON
    // Include a unique prompt sentinel and verify it never leaks into any error body.
    let sentinel = "SENTINEL_CONFIDENTIAL_PROMPT_998877";
    let bad_payloads = vec![
        serde_json::json!({ "input": [] }).to_string(),
        serde_json::json!({ "input": sentinel, "dimensions": 0 }).to_string(),
        serde_json::json!({ "input": sentinel, "dimensions": 129 }).to_string(),
        serde_json::json!({ "input": sentinel, "encoding_format": "int8" }).to_string(),
        format!(r#"{{"input": "{sentinel}", bad_json"#),
        serde_json::json!({ "input": 12345 }).to_string(),
    ];

    for payload in bad_payloads {
        let resp = send_request(
            srv.addr,
            "POST",
            "/v1/embeddings",
            &[auth_hdr, ("Content-Type", "application/json")],
            payload.as_bytes(),
        );
        assert_eq!(resp.status, 400, "expected 400 for payload {payload}");
        let body = resp.body_str();
        assert!(
            !body.contains(sentinel),
            "sentinel leaked into 400 error body: {body}"
        );
        let env: OpenAiErrorEnvelope = serde_json::from_slice(&resp.body).unwrap();
        assert_eq!(env.error.error_type, "invalid_request_error");
    }

    // 404 and 405 OpenAI envelopes
    let not_found = send_request(srv.addr, "GET", "/v1/does-not-exist", &[auth_hdr], b"");
    assert_eq!(not_found.status, 404);
    let nf_env: OpenAiErrorEnvelope = serde_json::from_slice(&not_found.body).unwrap();
    assert_eq!(nf_env.error.code, "not_found");

    let wrong_method = send_request(srv.addr, "GET", "/v1/embeddings", &[auth_hdr], b"");
    assert_eq!(wrong_method.status, 405);
    let wm_env: OpenAiErrorEnvelope = serde_json::from_slice(&wrong_method.body).unwrap();
    assert_eq!(wm_env.error.code, "method_not_allowed");

    // 413 body limit via Content-Length fast-path
    let oversized_body = serde_json::json!({ "input": "x".repeat(400) }).to_string();
    let too_large = send_request(
        srv.addr,
        "POST",
        "/v1/embeddings",
        &[auth_hdr, ("Content-Type", "application/json")],
        oversized_body.as_bytes(),
    );
    assert_eq!(too_large.status, 413);
    let tl_env: OpenAiErrorEnvelope = serde_json::from_slice(&too_large.body).unwrap();
    assert_eq!(tl_env.error.code, "payload_too_large");

    // 413 body limit via Transfer-Encoding: chunked (no Content-Length header)
    let chunk_data = format!("{:x}\r\n{}\r\n0\r\n\r\n", oversized_body.len(), oversized_body);
    let chunked_resp = send_request(
        srv.addr,
        "POST",
        "/v1/embeddings",
        &[
            auth_hdr,
            ("Content-Type", "application/json"),
            ("Transfer-Encoding", "chunked"),
        ],
        chunk_data.as_bytes(),
    );
    assert_eq!(chunked_resp.status, 413);
}

struct GateState {
    in_flight: bool,
    released: bool,
}

struct SlowMockBackend {
    gate: Arc<(Mutex<GateState>, Condvar)>,
}

impl EmbedWorkerBackend for SlowMockBackend {
    fn d_model(&self) -> usize {
        4
    }

    fn embed_single(
        &mut self,
        _text: &str,
        _mrl_dim: Option<usize>,
    ) -> Result<(Vec<f32>, usize), GeruError> {
        let (lock, cvar) = &*self.gate;
        let mut st = lock.lock().unwrap();
        st.in_flight = true;
        cvar.notify_all();
        while !st.released {
            st = cvar.wait(st).unwrap();
        }
        Ok((vec![0.5, 0.5, 0.5, 0.5], 2))
    }
}

#[test]
fn integration_queue_backpressure_returns_503_with_retry_after() {
    let gate = Arc::new((
        Mutex::new(GateState {
            in_flight: false,
            released: false,
        }),
        Condvar::new(),
    ));
    let backend = SlowMockBackend {
        gate: Arc::clone(&gate),
    };
    let mut opts = default_opts("slow-mock");
    opts.max_queue = 1;

    let srv = TestServerHandle::spawn(backend, opts);
    let addr = srv.addr;

    // Request 1 enters the worker thread and blocks on `gate`.
    let t1 = std::thread::spawn(move || {
        send_request(
            addr,
            "POST",
            "/v1/embeddings",
            &[("Content-Type", "application/json")],
            br#"{"input":"req-1"}"#,
        )
    });

    // Wait until Request 1 is actively executing inside SlowMockBackend::embed_single.
    {
        let (lock, cvar) = &*gate;
        let mut st = lock.lock().unwrap();
        while !st.in_flight {
            st = cvar.wait(st).unwrap();
        }
    }

    // Request 2 fills the bounded queue (capacity = 1).
    let t2 = std::thread::spawn(move || {
        send_request(
            addr,
            "POST",
            "/v1/embeddings",
            &[("Content-Type", "application/json")],
            br#"{"input":"req-2"}"#,
        )
    });

    // Give Request 2 a brief moment to enter the mpsc queue before firing Request 3.
    std::thread::sleep(Duration::from_millis(50));

    // Request 3 must fail immediately with 503 + Retry-After: 1.
    let resp3 = send_request(
        addr,
        "POST",
        "/v1/embeddings",
        &[("Content-Type", "application/json")],
        br#"{"input":"req-3"}"#,
    );
    assert_eq!(resp3.status, 503);
    assert_eq!(resp3.headers.get("retry-after").map(String::as_str), Some("1"));
    let err3: OpenAiErrorEnvelope = serde_json::from_slice(&resp3.body).unwrap();
    assert_eq!(err3.error.code, "queue_full");

    // Release the slow mock so Requests 1 and 2 finish cleanly.
    {
        let (lock, cvar) = &*gate;
        let mut st = lock.lock().unwrap();
        st.released = true;
        cvar.notify_all();
    }

    assert_eq!(t1.join().unwrap().status, 200);
    assert_eq!(t2.join().unwrap().status, 200);
}

#[test]
fn integration_request_timeout_returns_504() {
    let gate = Arc::new((
        Mutex::new(GateState {
            in_flight: false,
            released: false,
        }),
        Condvar::new(),
    ));
    let backend = SlowMockBackend {
        gate: Arc::clone(&gate),
    };
    let mut opts = default_opts("timeout-mock");
    opts.request_timeout = Duration::from_millis(50);

    let srv = TestServerHandle::spawn(backend, opts);
    let resp = send_request(
        srv.addr,
        "POST",
        "/v1/embeddings",
        &[("Content-Type", "application/json")],
        br#"{"input":"slow-request"}"#,
    );
    assert_eq!(resp.status, 504);
    let err: OpenAiErrorEnvelope = serde_json::from_slice(&resp.body).unwrap();
    assert_eq!(err.error.code, "request_timeout");

    // Release worker so TestServerHandle::drop joins cleanly without blocking.
    let (lock, cvar) = &*gate;
    let mut st = lock.lock().unwrap();
    st.released = true;
    cvar.notify_all();
}

struct NonFiniteMockBackend;

impl EmbedWorkerBackend for NonFiniteMockBackend {
    fn d_model(&self) -> usize {
        4
    }

    fn embed_single(
        &mut self,
        _text: &str,
        _mrl_dim: Option<usize>,
    ) -> Result<(Vec<f32>, usize), GeruError> {
        Ok((vec![0.5, f32::NAN, 0.25, f32::INFINITY], 3))
    }
}

#[test]
fn integration_non_finite_embedding_returns_500_openai_error() {
    let srv = TestServerHandle::spawn(NonFiniteMockBackend, default_opts("nan-mock"));
    let resp = send_request(
        srv.addr,
        "POST",
        "/v1/embeddings",
        &[("Content-Type", "application/json")],
        br#"{"input":"trigger-nan"}"#,
    );
    assert_eq!(resp.status, 500);
    let env: OpenAiErrorEnvelope = serde_json::from_slice(&resp.body).unwrap();
    assert_eq!(env.error.error_type, "server_error");
    assert_eq!(env.error.code, "serialization_error");
}

#[test]
fn integration_shutdown_aborts_stalled_connection_without_deadlock() {
    let mut srv = TestServerHandle::spawn_with_drain_timeout(
        NonFiniteMockBackend,
        default_opts("drain-mock"),
        Duration::from_millis(50),
    );
    let addr = srv.addr;

    // Hold an incomplete POST request open so hyper graceful shutdown waits on the client
    // past the 50ms drain timeout on a single-threaded Tokio runtime.
    let mut stalled = TcpStream::connect(addr).expect("connect stalled client");
    let partial = format!(
        "POST /v1/embeddings HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: 1024\r\n\r\n{{\"input\":\"stalled"
    );
    stalled
        .write_all(partial.as_bytes())
        .expect("write partial request");
    stalled.flush().expect("flush partial request");

    std::thread::sleep(Duration::from_millis(30));

    let tx = srv.shutdown_tx.take().expect("shutdown_tx");
    let handle = srv.thread.take().expect("server thread");
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let waiter = std::thread::spawn(move || {
        let _ = handle.join();
        let _ = done_tx.send(());
    });

    let start = std::time::Instant::now();
    let _ = tx.send(());
    done_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("server shutdown deadlocked while draining stalled connection");
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "shutdown took too long: {:?}",
        start.elapsed()
    );
    let _ = waiter.join();
    drop(stalled);
}

#[test]
fn integration_slowloris_header_and_body_timeout() {
    let mut opts = default_opts("slowloris-mock");
    opts.request_timeout = Duration::from_millis(80);

    let srv = TestServerHandle::spawn(NonFiniteMockBackend, opts);

    // Stalled request body must return 408 Request Timeout instead of hanging indefinitely.
    let mut body_stalled = TcpStream::connect(srv.addr).expect("connect body-stalled client");
    body_stalled
        .set_read_timeout(Some(Duration::from_secs(2)))
        .expect("set read timeout");
    let partial_body_req = format!(
        "POST /v1/embeddings HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: 1024\r\n\r\n{{\"input\":\"slow",
        srv.addr
    );
    let resp = send_raw_request(&mut body_stalled, partial_body_req.as_bytes());
    assert_eq!(resp.status, 408);
    let err: OpenAiErrorEnvelope = serde_json::from_slice(&resp.body).unwrap();
    assert_eq!(err.error.error_type, "timeout_error");
    assert_eq!(err.error.code, "request_timeout");

    // Stalled HTTP headers must be closed by Hyper's header_read_timeout.
    let mut hdr_stalled = TcpStream::connect(srv.addr).expect("connect hdr-stalled client");
    hdr_stalled
        .set_read_timeout(Some(Duration::from_secs(2)))
        .expect("set read timeout");
    let partial_hdr = format!("POST /v1/embeddings HTTP/1.1\r\nHost: {}\r\n", srv.addr);
    hdr_stalled
        .write_all(partial_hdr.as_bytes())
        .expect("write partial headers");
    hdr_stalled.flush().expect("flush partial headers");

    let mut buf = [0u8; 256];
    let n = hdr_stalled
        .read(&mut buf)
        .expect("stalled header connection should close rather than hang past 2s");
    assert_eq!(n, 0, "expected EOF on timed-out header connection");
}


