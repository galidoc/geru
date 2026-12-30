// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! HTTP/1.1 request routing, OpenAI-compatible JSON schemas, and error handling.

use std::borrow::Cow;
use std::sync::Arc;
use std::time::Duration;

use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use base64::Engine as _;
use bytes::Bytes;
use http::{header, Method, Request, Response, StatusCode};
use http_body_util::{BodyExt as _, Full, LengthLimitError, Limited};
use hyper::body::Incoming;
use serde::de::IgnoredAny;
use serde::{Deserialize, Serialize};

use crate::auth::authorize_bearer;
use crate::worker::{JobEmbeddings, JobInputs, QueueSubmitError, WorkerClient, WorkerExecError};

#[derive(Clone)]
struct CachedResponse {
    status: StatusCode,
    body: Bytes,
    extra_header: Option<(header::HeaderName, header::HeaderValue)>,
}

impl CachedResponse {
    fn from_json<T: Serialize>(
        status: StatusCode,
        body: &T,
        extra_header: Option<(header::HeaderName, header::HeaderValue)>,
    ) -> Self {
        match serialize_json_bytes(body, 256) {
            Ok(bytes) => Self {
                status,
                body: Bytes::from(bytes),
                extra_header,
            },
            Err(_) => Self {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                body: Bytes::from_static(
                    br#"{"error":{"message":"Response serialization failed","type":"server_error","code":"serialization_error"}}"#,
                ),
                extra_header: None,
            },
        }
    }

    fn error(
        status: StatusCode,
        message: &str,
        error_type: &str,
        code: &str,
        extra_header: Option<(header::HeaderName, header::HeaderValue)>,
    ) -> Self {
        let env = BorrowedErrorEnvelope {
            error: BorrowedErrorBody {
                message,
                error_type,
                code,
            },
        };
        Self::from_json(status, &env, extra_header)
    }

    fn to_response(&self) -> Response<Full<Bytes>> {
        let mut resp = Response::new(Full::new(self.body.clone()));
        *resp.status_mut() = self.status;
        let headers = resp.headers_mut();
        headers.insert(
            header::CONTENT_TYPE,
            header::HeaderValue::from_static("application/json"),
        );
        if let Some((name, val)) = &self.extra_header {
            headers.insert(name.clone(), val.clone());
        }
        resp
    }
}

struct CachedResponses {
    health_ok: CachedResponse,
    models_ok: CachedResponse,
    method_not_allowed_health: CachedResponse,
    method_not_allowed_models: CachedResponse,
    method_not_allowed_embeddings: CachedResponse,
    not_found: CachedResponse,
    unauthorized: CachedResponse,
    service_unavailable: CachedResponse,
    body_read_timeout: CachedResponse,
    request_timeout: CachedResponse,
    worker_dropped: CachedResponse,
    serialization_error: CachedResponse,
    invalid_content_length: CachedResponse,
    payload_too_large: CachedResponse,
    invalid_body: CachedResponse,
    invalid_json: CachedResponse,
    empty_input: CachedResponse,
    invalid_dimensions: CachedResponse,
    invalid_encoding_format: CachedResponse,
}

impl CachedResponses {
    fn new(model_name: &str, created_unix: u64, max_body_bytes: usize, d_model: usize) -> Self {
        let health_ok = CachedResponse::from_json(
            StatusCode::OK,
            &HealthResponse {
                status: "ok".to_string(),
            },
            None,
        );
        let models_ok = CachedResponse::from_json(
            StatusCode::OK,
            &ModelsListResponse {
                object: "list".to_string(),
                data: vec![ModelCard {
                    id: model_name.to_string(),
                    object: "model".to_string(),
                    created: created_unix,
                    owned_by: "geru".to_string(),
                }],
            },
            None,
        );

        let too_large_msg = format!("Request body exceeds maximum size of {max_body_bytes} bytes");
        let invalid_dim_msg = format!("Field 'dimensions' must be in 1..={d_model}");

        Self {
            health_ok,
            models_ok,
            method_not_allowed_health: CachedResponse::error(
                StatusCode::METHOD_NOT_ALLOWED,
                "Method not allowed for /health; expected GET",
                "invalid_request_error",
                "method_not_allowed",
                None,
            ),
            method_not_allowed_models: CachedResponse::error(
                StatusCode::METHOD_NOT_ALLOWED,
                "Method not allowed for /v1/models; expected GET",
                "invalid_request_error",
                "method_not_allowed",
                None,
            ),
            method_not_allowed_embeddings: CachedResponse::error(
                StatusCode::METHOD_NOT_ALLOWED,
                "Method not allowed for /v1/embeddings; expected POST",
                "invalid_request_error",
                "method_not_allowed",
                None,
            ),
            not_found: CachedResponse::error(
                StatusCode::NOT_FOUND,
                "Unknown endpoint",
                "invalid_request_error",
                "not_found",
                None,
            ),
            unauthorized: CachedResponse::error(
                StatusCode::UNAUTHORIZED,
                "Invalid or missing Bearer API key",
                "authentication_error",
                "invalid_api_key",
                Some((
                    header::WWW_AUTHENTICATE,
                    header::HeaderValue::from_static("Bearer"),
                )),
            ),
            service_unavailable: CachedResponse::error(
                StatusCode::SERVICE_UNAVAILABLE,
                "Server inference queue is full; please retry later",
                "rate_limit_error",
                "queue_full",
                Some((header::RETRY_AFTER, header::HeaderValue::from_static("1"))),
            ),
            body_read_timeout: CachedResponse::error(
                StatusCode::REQUEST_TIMEOUT,
                "Request body read timed out",
                "timeout_error",
                "request_timeout",
                None,
            ),
            request_timeout: CachedResponse::error(
                StatusCode::GATEWAY_TIMEOUT,
                "Embedding request timed out",
                "timeout_error",
                "request_timeout",
                None,
            ),
            worker_dropped: CachedResponse::error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Inference worker terminated unexpectedly",
                "server_error",
                "worker_dropped",
                None,
            ),
            serialization_error: CachedResponse::error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Response serialization failed",
                "server_error",
                "serialization_error",
                None,
            ),
            invalid_content_length: CachedResponse::error(
                StatusCode::BAD_REQUEST,
                "Invalid Content-Length header",
                "invalid_request_error",
                "invalid_header",
                None,
            ),
            payload_too_large: CachedResponse::error(
                StatusCode::PAYLOAD_TOO_LARGE,
                &too_large_msg,
                "invalid_request_error",
                "payload_too_large",
                None,
            ),
            invalid_body: CachedResponse::error(
                StatusCode::BAD_REQUEST,
                "Failed to read HTTP request body",
                "invalid_request_error",
                "invalid_request_body",
                None,
            ),
            invalid_json: CachedResponse::error(
                StatusCode::BAD_REQUEST,
                "Invalid JSON request body; expected 'input' as a string or non-empty array of strings",
                "invalid_request_error",
                "invalid_json",
                None,
            ),
            empty_input: CachedResponse::error(
                StatusCode::BAD_REQUEST,
                "Field 'input' must not be an empty array",
                "invalid_request_error",
                "empty_input",
                None,
            ),
            invalid_dimensions: CachedResponse::error(
                StatusCode::BAD_REQUEST,
                &invalid_dim_msg,
                "invalid_request_error",
                "invalid_dimensions",
                None,
            ),
            invalid_encoding_format: CachedResponse::error(
                StatusCode::BAD_REQUEST,
                "Field 'encoding_format' must be 'float' or 'base64'",
                "invalid_request_error",
                "invalid_encoding_format",
                None,
            ),
        }
    }
}

/// Shared server state passed to every HTTP connection task.
pub struct AppState {
    pub model_name: String,
    pub model_name_json: String,
    pub api_key: Option<String>,
    pub max_body_bytes: usize,
    pub request_timeout: Duration,
    pub worker: WorkerClient,
    pub created_unix: u64,
    cached: CachedResponses,
}

impl AppState {
    /// Builds shared server state and pre-serializes static HTTP responses.
    pub fn new(
        model_name: String,
        api_key: Option<String>,
        max_body_bytes: usize,
        request_timeout: Duration,
        worker: WorkerClient,
        created_unix: u64,
    ) -> Self {
        let d_model = worker.d_model();
        let cached = CachedResponses::new(&model_name, created_unix, max_body_bytes, d_model);
        let model_name_json =
            serde_json::to_string(&model_name).unwrap_or_else(|_| "\"geru-model\"".to_string());
        Self {
            model_name,
            model_name_json,
            api_key,
            max_body_bytes,
            request_timeout,
            worker,
            created_unix,
            cached,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    Single(String),
    Batch(Vec<String>),
}

#[derive(Debug, Deserialize)]
pub struct EmbeddingRequest {
    #[allow(dead_code)]
    pub model: Option<String>,
    pub input: EmbeddingInput,
    pub dimensions: Option<usize>,
    pub encoding_format: Option<String>,
}

#[derive(Deserialize)]
struct BorrowedEmbeddingRequest<'a> {
    #[allow(dead_code)]
    model: Option<IgnoredAny>,
    input: EmbeddingInput,
    dimensions: Option<usize>,
    encoding_format: Option<Cow<'a, str>>,
}

#[derive(Serialize)]
struct BorrowedErrorBody<'a> {
    message: &'a str,
    #[serde(rename = "type")]
    error_type: &'a str,
    code: &'a str,
}

#[derive(Serialize)]
struct BorrowedErrorEnvelope<'a> {
    error: BorrowedErrorBody<'a>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodingFormat {
    Float,
    Base64,
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum EmbeddingValue {
    Float(Vec<f32>),
    Base64(String),
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct EmbeddingItem {
    pub object: String,
    pub index: usize,
    pub embedding: EmbeddingValue,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct EmbeddingUsage {
    pub prompt_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct EmbeddingsResponse {
    pub object: String,
    pub data: Vec<EmbeddingItem>,
    pub model: String,
    pub usage: EmbeddingUsage,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelCard {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelsListResponse {
    pub object: String,
    pub data: Vec<ModelCard>,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct HealthResponse {
    pub status: String,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct OpenAiErrorBody {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
    pub code: String,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct OpenAiErrorEnvelope {
    pub error: OpenAiErrorBody,
}

/// Appends standard Base64 over little-endian IEEE-754 bytes directly into `out`.
fn write_f32_le_base64(out: &mut Vec<u8>, values: &[f32]) {
    const CHUNK_FLOATS: usize = 192; // 192 * 4 = 768 bytes (divisible by 3 -> 1024 base64 bytes)
    const CHUNK_RAW_BYTES: usize = CHUNK_FLOATS * 4;
    const CHUNK_B64_BYTES: usize = 1024;

    if values.is_empty() {
        return;
    }

    let total_raw_bytes = values.len().saturating_mul(4);
    let total_b64_bytes = total_raw_bytes.div_ceil(3).saturating_mul(4);
    let start = out.len();
    out.resize(start + total_b64_bytes, 0);

    let mut raw_buf = [0u8; CHUNK_RAW_BYTES];
    let mut out_pos = start;

    let (chunks, rem) = values.as_chunks::<CHUNK_FLOATS>();
    for chunk in chunks {
        for (idx, &v) in chunk.iter().enumerate() {
            let off = idx * 4;
            raw_buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        let written = BASE64_STANDARD
            .encode_slice(raw_buf, &mut out[out_pos..out_pos + CHUNK_B64_BYTES])
            .expect("base64 chunk capacity");
        out_pos += written;
    }

    if !rem.is_empty() {
        let rem_raw_bytes = rem.len() * 4;
        for (idx, &v) in rem.iter().enumerate() {
            let off = idx * 4;
            raw_buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        let written = BASE64_STANDARD
            .encode_slice(&raw_buf[..rem_raw_bytes], &mut out[out_pos..])
            .expect("base64 tail capacity");
        out_pos += written;
    }

    debug_assert_eq!(out_pos, start + total_b64_bytes);
    out.truncate(out_pos);
}

/// Encodes an `f32` vector into standard Base64 over little-endian IEEE-754 bytes.
pub fn encode_f32_le_base64(values: &[f32]) -> String {
    let mut out = Vec::new();
    write_f32_le_base64(&mut out, values);
    String::from_utf8(out).expect("base64 output is valid ASCII")
}

/// Routes and serves a single HTTP/1.1 request.
///
/// Error responses never echo user prompt text, raw JSON payloads, or secret tokens.
pub async fn handle_request(state: Arc<AppState>, req: Request<Incoming>) -> Response<Full<Bytes>> {
    let path = req.uri().path();

    if path == "/health" {
        return if *req.method() == Method::GET {
            state.cached.health_ok.to_response()
        } else {
            state.cached.method_not_allowed_health.to_response()
        };
    }

    if path == "/v1" || path.starts_with("/v1/") {
        if let Some(expected_key) = state.api_key.as_deref() {
            let mut auth_vals = req.headers().get_all(header::AUTHORIZATION).iter();
            let auth_header = match (auth_vals.next(), auth_vals.next()) {
                (Some(val), None) => val.to_str().ok(),
                _ => None,
            };
            if !authorize_bearer(Some(expected_key), auth_header) {
                return state.cached.unauthorized.to_response();
            }
        }
    }

    match (req.method(), path) {
        (&Method::GET, "/v1/models") => state.cached.models_ok.to_response(),
        (_, "/v1/models") => state.cached.method_not_allowed_models.to_response(),
        (&Method::POST, "/v1/embeddings") => handle_embeddings(state, req).await,
        (_, "/v1/embeddings") => state.cached.method_not_allowed_embeddings.to_response(),
        _ => state.cached.not_found.to_response(),
    }
}

async fn handle_embeddings(state: Arc<AppState>, req: Request<Incoming>) -> Response<Full<Bytes>> {
    if let Some(cl_val) = req.headers().get(header::CONTENT_LENGTH) {
        let Ok(cl_str) = cl_val.to_str() else {
            return state.cached.invalid_content_length.to_response();
        };
        let Ok(content_len) = cl_str.trim().parse::<usize>() else {
            return state.cached.invalid_content_length.to_response();
        };
        if content_len > state.max_body_bytes {
            return state.cached.payload_too_large.to_response();
        }
    }

    let body_bytes = match tokio::time::timeout(
        state.request_timeout,
        Limited::new(req.into_body(), state.max_body_bytes).collect(),
    )
    .await
    {
        Ok(Ok(collected)) => collected.to_bytes(),
        Ok(Err(err)) => {
            if err.is::<LengthLimitError>() {
                return state.cached.payload_too_large.to_response();
            }
            return state.cached.invalid_body.to_response();
        }
        Err(_) => {
            return state.cached.body_read_timeout.to_response();
        }
    };

    // Never include serde_json::Error::to_string() in the response because it may quote user input.
    let parsed: BorrowedEmbeddingRequest<'_> = match serde_json::from_slice(&body_bytes) {
        Ok(v) => v,
        Err(_) => {
            return state.cached.invalid_json.to_response();
        }
    };

    let inputs = match parsed.input {
        EmbeddingInput::Single(s) => JobInputs::Single(s),
        EmbeddingInput::Batch(v) => {
            if v.is_empty() {
                return state.cached.empty_input.to_response();
            }
            JobInputs::Batch(v)
        }
    };

    let d_model = state.worker.d_model();
    if let Some(dim) = parsed.dimensions {
        if dim == 0 || dim > d_model {
            return state.cached.invalid_dimensions.to_response();
        }
    }

    let encoding_format = match parsed.encoding_format.as_deref() {
        None | Some("float") => EncodingFormat::Float,
        Some("base64") => EncodingFormat::Base64,
        Some(_) => {
            return state.cached.invalid_encoding_format.to_response();
        }
    };

    let rx = match state.worker.try_submit(inputs, parsed.dimensions) {
        Ok(rx) => rx,
        Err(QueueSubmitError::Full | QueueSubmitError::Closed) => {
            return state.cached.service_unavailable.to_response();
        }
    };

    let worker_res = match tokio::time::timeout(state.request_timeout, rx).await {
        Ok(Ok(res)) => res,
        Ok(Err(_)) => {
            return state.cached.worker_dropped.to_response();
        }
        Err(_) => {
            return state.cached.request_timeout.to_response();
        }
    };

    let output = match worker_res {
        Ok(out) => out,
        Err(WorkerExecError::InvalidInput(msg)) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                &msg,
                "invalid_request_error",
                "invalid_input",
            );
        }
        Err(WorkerExecError::Engine(msg)) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &msg,
                "server_error",
                "engine_error",
            );
        }
    };

    match write_embeddings_json(
        &state.model_name_json,
        &output.embeddings,
        output.prompt_tokens,
        encoding_format,
    ) {
        Ok(body) => bytes_json_response(StatusCode::OK, Bytes::from(body)),
        Err(_) => state.cached.serialization_error.to_response(),
    }
}

fn push_usize(out: &mut Vec<u8>, mut n: usize) {
    if n < 10 {
        out.push(b'0' + n as u8);
        return;
    }
    let mut tmp = [0u8; 20];
    let mut pos = tmp.len();
    while n > 0 {
        pos -= 1;
        tmp[pos] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    out.extend_from_slice(&tmp[pos..]);
}

fn write_embedding_item(
    out: &mut Vec<u8>,
    index: usize,
    vec: &[f32],
    encoding_format: EncodingFormat,
) -> Result<(), serde_json::Error> {
    if index > 0 {
        out.push(b',');
    }
    out.extend_from_slice(br#"{"object":"embedding","index":"#);
    push_usize(out, index);
    out.extend_from_slice(br#","embedding":"#);
    match encoding_format {
        EncodingFormat::Float => {
            if vec.iter().any(|v| !v.is_finite()) {
                return Err(<serde_json::Error as serde::ser::Error>::custom(
                    "non-finite float in embedding",
                ));
            }
            serde_json::to_writer(&mut *out, vec)?;
        }
        EncodingFormat::Base64 => {
            out.push(b'"');
            write_f32_le_base64(out, vec);
            out.push(b'"');
        }
    }
    out.push(b'}');
    Ok(())
}

fn write_embeddings_json(
    model_name_json: &str,
    embeddings: &JobEmbeddings,
    prompt_tokens: usize,
    encoding_format: EncodingFormat,
) -> Result<Vec<u8>, serde_json::Error> {
    let (count, dim_est) = match embeddings {
        JobEmbeddings::Single(v) => (1usize, v.len()),
        JobEmbeddings::Batch(vs) => (vs.len(), vs.first().map_or(0, Vec::len)),
    };
    let cap_hint = match encoding_format {
        EncodingFormat::Float => 128usize
            .saturating_add(model_name_json.len())
            .saturating_add(count.saturating_mul(34usize.saturating_add(dim_est.saturating_mul(15)))),
        EncodingFormat::Base64 => {
            let b64_len = dim_est.saturating_mul(4).div_ceil(3).saturating_mul(4);
            128usize
                .saturating_add(model_name_json.len())
                .saturating_add(count.saturating_mul(36usize.saturating_add(b64_len)))
        }
    };

    let mut out = Vec::with_capacity(cap_hint);
    out.extend_from_slice(br#"{"object":"list","data":["#);

    match embeddings {
        JobEmbeddings::Single(vec) => write_embedding_item(&mut out, 0, vec, encoding_format)?,
        JobEmbeddings::Batch(vecs) => {
            for (index, vec) in vecs.iter().enumerate() {
                write_embedding_item(&mut out, index, vec, encoding_format)?;
            }
        }
    }

    out.extend_from_slice(br#"],"model":"#);
    out.extend_from_slice(model_name_json.as_bytes());
    out.extend_from_slice(br#","usage":{"prompt_tokens":"#);
    push_usize(&mut out, prompt_tokens);
    out.extend_from_slice(br#","total_tokens":"#);
    push_usize(&mut out, prompt_tokens);
    out.extend_from_slice(b"}}");
    Ok(out)
}

fn bytes_json_response(status: StatusCode, body: Bytes) -> Response<Full<Bytes>> {
    let mut resp = Response::new(Full::new(body));
    *resp.status_mut() = status;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        header::HeaderValue::from_static("application/json"),
    );
    resp
}

fn serialize_json_bytes<T: Serialize>(
    body: &T,
    cap_hint: usize,
) -> Result<Vec<u8>, serde_json::Error> {
    let mut bytes = Vec::with_capacity(cap_hint);
    serde_json::to_writer(&mut bytes, body)?;
    Ok(bytes)
}

fn json_response_with_capacity<T: Serialize>(
    status: StatusCode,
    body: &T,
    cap_hint: usize,
) -> Response<Full<Bytes>> {
    match serialize_json_bytes(body, cap_hint) {
        Ok(bytes) => bytes_json_response(status, Bytes::from(bytes)),
        Err(_) => bytes_json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            Bytes::from_static(
                br#"{"error":{"message":"Response serialization failed","type":"server_error","code":"serialization_error"}}"#,
            ),
        ),
    }
}

fn error_response(
    status: StatusCode,
    message: &str,
    error_type: &str,
    code: &str,
) -> Response<Full<Bytes>> {
    let env = BorrowedErrorEnvelope {
        error: BorrowedErrorBody {
            message,
            error_type,
            code,
        },
    };
    json_response_with_capacity(status, &env, 192)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_encodes_little_endian_f32_bytes() {
        let vals = [1.0f32, -0.5f32, 0.25f32, 0.0f32];
        let encoded = encode_f32_le_base64(&vals);
        let decoded = BASE64_STANDARD.decode(&encoded).unwrap();
        assert_eq!(decoded.len(), vals.len() * 4);
        for (idx, &expected) in vals.iter().enumerate() {
            let chunk: [u8; 4] = decoded[idx * 4..idx * 4 + 4].try_into().unwrap();
            assert_eq!(f32::from_le_bytes(chunk).to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn embeddings_response_serializes_float_and_base64_schemas() {
        let float_resp = EmbeddingsResponse {
            object: "list".to_string(),
            data: vec![EmbeddingItem {
                object: "embedding".to_string(),
                index: 0,
                embedding: EmbeddingValue::Float(vec![0.6, 0.8]),
            }],
            model: "test-model".to_string(),
            usage: EmbeddingUsage {
                prompt_tokens: 4,
                total_tokens: 4,
            },
        };
        let v: serde_json::Value = serde_json::to_value(&float_resp).unwrap();
        assert_eq!(v["object"], "list");
        assert_eq!(v["model"], "test-model");
        assert_eq!(v["usage"]["prompt_tokens"], 4);
        assert_eq!(v["usage"]["total_tokens"], 4);
        assert_eq!(v["data"][0]["object"], "embedding");
        assert_eq!(v["data"][0]["index"], 0);
        assert!(v["data"][0]["embedding"].is_array());

        let b64_resp = EmbeddingsResponse {
            object: "list".to_string(),
            data: vec![EmbeddingItem {
                object: "embedding".to_string(),
                index: 0,
                embedding: EmbeddingValue::Base64(encode_f32_le_base64(&[0.6, 0.8])),
            }],
            model: "test-model".to_string(),
            usage: EmbeddingUsage {
                prompt_tokens: 4,
                total_tokens: 4,
            },
        };
        let vb: serde_json::Value = serde_json::to_value(&b64_resp).unwrap();
        assert!(vb["data"][0]["embedding"].is_string());
    }

    #[test]
    fn base64_chunked_encoding_matches_reference_across_boundaries() {
        for len in [0usize, 1, 2, 3, 191, 192, 193, 256, 384, 1024] {
            let vals: Vec<f32> = (0..len).map(|i| (i as f32) * 0.125 - 4.5).collect();
            let mut ref_bytes = Vec::with_capacity(len * 4);
            for &v in &vals {
                ref_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let expected = BASE64_STANDARD.encode(&ref_bytes);
            assert_eq!(encode_f32_le_base64(&vals), expected, "len={len}");
        }
    }

    #[test]
    fn direct_json_writer_round_trips_single_and_batch_schemas() {
        let model_json = serde_json::to_string("model-\"quoted\"").unwrap();
        let single = JobEmbeddings::Single(vec![0.5, -0.25, 1.0]);
        for fmt in [EncodingFormat::Float, EncodingFormat::Base64] {
            let bytes = write_embeddings_json(&model_json, &single, 7, fmt).unwrap();
            let parsed: EmbeddingsResponse = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(parsed.object, "list");
            assert_eq!(parsed.model, "model-\"quoted\"");
            assert_eq!(parsed.data.len(), 1);
            assert_eq!(parsed.data[0].index, 0);
            assert_eq!(parsed.usage.prompt_tokens, 7);
            assert_eq!(parsed.usage.total_tokens, 7);
        }

        let batch = JobEmbeddings::Batch(vec![vec![0.25, 0.75], vec![-1.0, 0.0]]);
        for fmt in [EncodingFormat::Float, EncodingFormat::Base64] {
            let bytes = write_embeddings_json(&model_json, &batch, 15, fmt).unwrap();
            let parsed: EmbeddingsResponse = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(parsed.data.len(), 2);
            assert_eq!(parsed.data[0].index, 0);
            assert_eq!(parsed.data[1].index, 1);
            assert_eq!(parsed.usage.prompt_tokens, 15);
        }
    }

    #[test]
    fn non_finite_float_embeddings_fail_json_serialization() {
        let model_json = serde_json::to_string("test-model").unwrap();
        for bad in [
            JobEmbeddings::Single(vec![0.1, f32::NAN]),
            JobEmbeddings::Single(vec![f32::INFINITY, 0.2]),
            JobEmbeddings::Batch(vec![vec![0.1, 0.2], vec![f32::NEG_INFINITY, 0.3]]),
        ] {
            assert!(
                write_embeddings_json(&model_json, &bad, 2, EncodingFormat::Float).is_err(),
                "expected serialization error for non-finite float embedding"
            );
        }

        struct FailingSerialize;
        impl Serialize for FailingSerialize {
            fn serialize<S: serde::Serializer>(&self, _serializer: S) -> Result<S::Ok, S::Error> {
                Err(serde::ser::Error::custom("forced failure"))
            }
        }

        assert!(serialize_json_bytes(&FailingSerialize, 32).is_err());
        let resp = json_response_with_capacity(StatusCode::OK, &FailingSerialize, 32);
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    }
}
