// Copyright 2026 Irsyad Aminuddin
// SPDX-License-Identifier: MPL-2.0

//! Dedicated blocking inference worker thread and bounded request queue.

use tokio::sync::{mpsc, oneshot};

use geru_rt::engine::GeruEngine;
use geru_rt::error::GeruError;

/// Abstraction over an inference engine owned exclusively by the `"geru-infer"` worker thread.
pub trait EmbedWorkerBackend: Send + 'static {
    /// Returns the model's native embedding dimension (`d_model`).
    fn d_model(&self) -> usize;

    /// Computes a single L2-normalized embedding and returns `(fp32_vector, prompt_tokens)`.
    fn embed_single(
        &mut self,
        text: &str,
        mrl_dim: Option<usize>,
    ) -> Result<(Vec<f32>, usize), GeruError>;
}

impl EmbedWorkerBackend for GeruEngine {
    fn d_model(&self) -> usize {
        self.model.hyperparams.embedding_length
    }

    fn embed_single(
        &mut self,
        text: &str,
        mrl_dim: Option<usize>,
    ) -> Result<(Vec<f32>, usize), GeruError> {
        let d_model = self.model.hyperparams.embedding_length;
        if let Some(d) = mrl_dim {
            if d == 0 || d > d_model {
                return Err(GeruError::InvalidConfig(format!(
                    "Requested dimensions ({d}) must be in 1..={d_model}"
                )));
            }
        }
        let saved_mrl = self.config.mrl_dim;
        self.config.mrl_dim = mrl_dim;
        let token_ids = self.tokenizer.encode(text, true);
        let prompt_tokens = token_ids.len();
        let res = self.embed_tokens(&token_ids, false);
        self.config.mrl_dim = saved_mrl;
        res.map(|(emb, _flops)| (emb.fp32, prompt_tokens))
    }
}

/// Input payload sent to the inference worker (`Single` avoids an outer `Vec` on `B=1`).
#[derive(Debug, Clone)]
pub enum JobInputs {
    Single(String),
    Batch(Vec<String>),
}

/// Output embeddings returned from the inference worker (`Single` avoids an outer `Vec` on `B=1`).
#[derive(Debug, Clone)]
pub enum JobEmbeddings {
    Single(Vec<f32>),
    Batch(Vec<Vec<f32>>),
}

/// Completed embedding batch output returned from the worker thread.
#[derive(Debug, Clone)]
pub struct EmbedJobOutput {
    pub embeddings: JobEmbeddings,
    pub prompt_tokens: usize,
}

/// Error returned by the inference worker without leaking input prompt text.
#[derive(Debug, Clone)]
pub enum WorkerExecError {
    InvalidInput(String),
    Engine(String),
}

/// Error when attempting to enqueue a job onto the bounded worker channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueSubmitError {
    Full,
    Closed,
}

struct EmbedJob {
    inputs: JobInputs,
    dimensions: Option<usize>,
    reply: oneshot::Sender<Result<EmbedJobOutput, WorkerExecError>>,
}

/// Cloneable handle used by HTTP connection tasks to submit work to the worker thread.
#[derive(Clone)]
pub struct WorkerClient {
    tx: mpsc::Sender<EmbedJob>,
    d_model: usize,
}

impl WorkerClient {
    /// Returns the model's native embedding dimension (`d_model`).
    pub fn d_model(&self) -> usize {
        self.d_model
    }

    /// Attempts to enqueue an embedding batch without waiting (`503` on full queue).
    pub fn try_submit(
        &self,
        inputs: JobInputs,
        dimensions: Option<usize>,
    ) -> Result<oneshot::Receiver<Result<EmbedJobOutput, WorkerExecError>>, QueueSubmitError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        let job = EmbedJob {
            inputs,
            dimensions,
            reply: reply_tx,
        };
        match self.tx.try_send(job) {
            Ok(()) => Ok(reply_rx),
            Err(mpsc::error::TrySendError::Full(_)) => Err(QueueSubmitError::Full),
            Err(mpsc::error::TrySendError::Closed(_)) => Err(QueueSubmitError::Closed),
        }
    }
}

/// Owns the `"geru-infer"` OS thread handle for deterministic shutdown joining.
pub struct WorkerThread {
    join_handle: Option<std::thread::JoinHandle<()>>,
}

impl WorkerThread {
    /// Waits for the `"geru-infer"` thread to exit after all `WorkerClient` clones are dropped.
    pub fn join(mut self) {
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for WorkerThread {
    fn drop(&mut self) {
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

/// Spawns the single dedicated blocking OS worker thread (`"geru-infer"`) that owns `backend`.
pub fn spawn_worker<B: EmbedWorkerBackend>(
    mut backend: B,
    max_queue: usize,
) -> Result<(WorkerClient, WorkerThread), std::io::Error> {
    let d_model = backend.d_model();
    let bounded_cap = max_queue.clamp(1, tokio::sync::Semaphore::MAX_PERMITS);
    let (tx, mut rx) = mpsc::channel::<EmbedJob>(bounded_cap);

    let join_handle = std::thread::Builder::new()
        .name("geru-infer".to_string())
        .spawn(move || {
            while let Some(job) = rx.blocking_recv() {
                if job.reply.is_closed() {
                    continue;
                }
                let result = execute_job(&mut backend, &job.inputs, job.dimensions, &job.reply);
                let _ = job.reply.send(result);
            }
        })?;

    Ok((
        WorkerClient { tx, d_model },
        WorkerThread {
            join_handle: Some(join_handle),
        },
    ))
}

fn execute_job<B: EmbedWorkerBackend>(
    backend: &mut B,
    inputs: &JobInputs,
    dimensions: Option<usize>,
    reply: &oneshot::Sender<Result<EmbedJobOutput, WorkerExecError>>,
) -> Result<EmbedJobOutput, WorkerExecError> {
    match inputs {
        JobInputs::Single(text) => {
            if reply.is_closed() {
                return Err(WorkerExecError::Engine("Request cancelled".to_string()));
            }
            match backend.embed_single(text, dimensions) {
                Ok((vec, tokens)) => Ok(EmbedJobOutput {
                    embeddings: JobEmbeddings::Single(vec),
                    prompt_tokens: tokens,
                }),
                Err(err) => Err(classify_engine_error(&err)),
            }
        }
        JobInputs::Batch(batch) => {
            let mut embeddings = Vec::with_capacity(batch.len());
            let mut total_tokens = 0usize;

            for text in batch {
                if reply.is_closed() {
                    return Err(WorkerExecError::Engine("Request cancelled".to_string()));
                }
                match backend.embed_single(text, dimensions) {
                    Ok((vec, tokens)) => {
                        embeddings.push(vec);
                        total_tokens = total_tokens.saturating_add(tokens);
                    }
                    Err(err) => {
                        return Err(classify_engine_error(&err));
                    }
                }
            }

            Ok(EmbedJobOutput {
                embeddings: JobEmbeddings::Batch(embeddings),
                prompt_tokens: total_tokens,
            })
        }
    }
}

fn classify_engine_error(err: &GeruError) -> WorkerExecError {
    match err {
        GeruError::InvalidConfig(msg) => WorkerExecError::InvalidInput(msg.clone()),
        GeruError::Custom(msg) if msg == "Empty token sequence" => {
            WorkerExecError::InvalidInput("Input produced an empty token sequence".to_string())
        }
        GeruError::TokenOutOfVocabulary { token_id, vocab_size } => {
            WorkerExecError::InvalidInput(format!(
                "Token id {token_id} out of vocabulary ({vocab_size} rows)"
            ))
        }
        other => {
            let sanitized = geru_format::sanitize_for_terminal(&other.to_string());
            WorkerExecError::Engine(sanitized)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyBackend;

    impl EmbedWorkerBackend for DummyBackend {
        fn d_model(&self) -> usize {
            4
        }

        fn embed_single(
            &mut self,
            _text: &str,
            _mrl_dim: Option<usize>,
        ) -> Result<(Vec<f32>, usize), GeruError> {
            Ok((vec![1.0, 0.0, 0.0, 0.0], 1))
        }
    }

    #[test]
    fn spawn_worker_clamps_extreme_queue_capacities_without_panicking() {
        for cap in [0usize, usize::MAX] {
            let (client, thread) = spawn_worker(DummyBackend, cap).expect("spawn_worker");
            drop(client);
            thread.join();
        }
    }
}
