"""Custom 11-task MTEB (MTEB-11) parity harness comparing runtimes against PyTorch.

Evaluates `microsoft/harrier-oss-v1-0.6b`, `Qwen/Qwen3-Embedding-4B`, and
`Qwen/Qwen3-Embedding-8B` across a custom 11-task subset of official `mteb` tasks covering 7 MTEB categories:
  1. Retrieval: `SciFact`, `NFCorpus`, `ArguAna`, `CosQA`
  2. STS: `STSBenchmark`, `STS17`
  3. Reranking: `AskUbuntuDupQuestions`
  4. Classification: `Banking77Classification`
  5. Clustering: `BiorxivClusteringS2S.v2`
  6. Pair Classification: `TwitterURLCorpus`
  7. Bitext Mining: `BUCC.v2`

Wraps PyTorch (`AutoModel`, `last_token_pool`, L2 norm), `geru-parity --embed-jsonl`,
and HTTP adapters (`llama.cpp`, `TEI`, `vLLM`) as `mteb` `AbsEncoder` models, enforces exact
model-card prompt formatting, caches unique text embeddings per `(model, backend, task)`,
and computes:
  - Per-task `mteb` score, `Delta vs. PyTorch`, unweighted 11-task Suite Mean,
    Category Summary, and paired bootstrap 95% CIs (`B=2000`) on STS and Retrieval.
  - Vector-Space Cosine Fidelity vs PyTorch BF16 (`Mean`, `Std`,
    `p50`, `p05`, `p01`, `p001`, `Min`), `Raw Norm Max Error`, and `NaN/Inf Count`.
  - Cross-Index Retrieval (`Self-Retrieval@1` candidate <-> PyTorch BF16 and
    Asymmetric `Queries=candidate -> Corpus=PyTorch BF16` `nDCG@10`).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import http.client
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytrec_eval
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from transformers import AutoConfig, AutoModel, AutoTokenizer

import mteb
from mteb._evaluators.retrieval_metrics import calculate_retrieval_scores
from mteb.abstasks.abstask import get_abstask_prompt
from mteb.abstasks.retrieval import _retrieval_texts
from mteb.cache import ResultCache
from mteb.models import ModelMeta
from mteb.models.abs_encoder import AbsEncoder
from mteb.types import PromptType

from common import (
    BENCHMARKS_DIR,
    CACHE_DIR,
    REPO_ROOT,
    child_env,
    detect_geru_version,
    display_repo_relative,
    exe_name,
    load_manifest,
    load_versions_manifest,
    release_bin,
    resolve_hf_model_dir,
    resolve_llamacpp_cuda_dir,
    resolve_llamacpp_dir,
    resolve_models_dir,
    scrub_payload,
    scrub_text,
)
from run_linux_bench import (
    _probe_http_server_ready,
    resolve_tei_bin,
    resolve_vllm_python,
)

if TYPE_CHECKING:
    from torch import Tensor
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput


MTEB_11_SPECS: list[tuple[str, str, str]] = [
    ("SciFact", "Retrieval", "ndcg_at_10"),
    ("NFCorpus", "Retrieval", "ndcg_at_10"),
    ("ArguAna", "Retrieval", "ndcg_at_10"),
    ("CosQA", "Retrieval", "ndcg_at_10"),
    ("STSBenchmark", "STS", "cosine_spearman"),
    ("STS17", "STS", "cosine_spearman"),
    ("AskUbuntuDupQuestions", "Reranking", "map_at_1000"),
    ("Banking77Classification", "Classification", "accuracy"),
    ("BiorxivClusteringS2S.v2", "Clustering", "v_measure"),
    ("TwitterURLCorpus", "PairClassification", "max_ap"),
    ("BUCC.v2", "BitextMining", "f1"),
]

TASK_ALIASES: dict[str, str] = {
    "cosqa": "CosQA",
    "scifact": "SciFact",
    "nfcorpus": "NFCorpus",
    "arguana": "ArguAna",
    "stsbenchmark": "STSBenchmark",
    "sts17": "STS17",
    "askubuntudupquestions": "AskUbuntuDupQuestions",
    "banking77classification": "Banking77Classification",
    "biorxivclusterings2s.v2": "BiorxivClusteringS2S.v2",
    "twitterurlcorpus": "TwitterURLCorpus",
    "bucc.v2": "BUCC.v2",
}

SMOKE_TASKS = ["STSBenchmark", "Banking77Classification"]
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 20261111


def canonicalize_task_name(name: str) -> str:
    """Resolve case variants like `CoSQA` to canonical MTEB task names."""
    stripped = name.strip()
    return TASK_ALIASES.get(stripped.lower(), stripped)


def parse_task_list(args: argparse.Namespace) -> list[str]:
    """Resolve the ordered list of MTEB task names from CLI arguments."""
    if args.tasks:
        return [canonicalize_task_name(t) for t in args.tasks.split(",") if t.strip()]
    if args.smoke:
        return list(SMOKE_TASKS)
    if args.suite == "mteb11":
        return [name for name, _, _ in MTEB_11_SPECS]
    raise ValueError(f"Unknown suite: {args.suite}")


def load_harrier_eval_prompts(models_dir: Path, spec: dict[str, Any]) -> dict[str, str]:
    """Load `mteb_v2_eval_prompts.json` from the local Harrier HuggingFace directory."""
    hf_dir = resolve_hf_model_dir(spec["hf_subdir"], models_dir=models_dir)
    prompt_path = hf_dir / "mteb_v2_eval_prompts.json"
    if not prompt_path.is_file():
        raise FileNotFoundError(
            f"Missing {display_repo_relative(prompt_path)}; run `pixi run prepare-models --only harrier` first."
        )
    return json.loads(prompt_path.read_text(encoding="utf-8"))


def resolve_task_instruction(
    model_key: str,
    task_metadata: TaskMetadata,
    prompt_type: PromptType | None,
    harrier_prompts: dict[str, str] | None = None,
) -> str:
    """Resolve raw instruction string (without `Instruct:` wrapper) for `(model_key, task, prompt_type)`."""
    if prompt_type == PromptType.document:
        return ""

    task_name = task_metadata.name
    if model_key == "harrier" and harrier_prompts:
        if prompt_type == PromptType.query and f"{task_name}-query" in harrier_prompts:
            return harrier_prompts[f"{task_name}-query"]
        if task_name in harrier_prompts:
            return harrier_prompts[task_name]
        if task_metadata.type and task_metadata.type in harrier_prompts:
            return harrier_prompts[task_metadata.type]

    md_prompt = task_metadata.prompt
    if isinstance(md_prompt, dict):
        if prompt_type and prompt_type.value in md_prompt:
            return md_prompt[prompt_type.value]
        if md_prompt:
            return next(iter(md_prompt.values()))
    elif isinstance(md_prompt, str) and md_prompt:
        return md_prompt

    return get_abstask_prompt(task_name)


def format_prompt_prefix(model_key: str, instruction: str, prompt_type: PromptType | None) -> str:
    """Apply exact model-card instruction prefix (`Query: ` for Harrier, `Query:` for Qwen3-4B/8B)."""
    if not instruction or prompt_type == PromptType.document:
        return ""
    sep = " " if model_key == "harrier" else ""
    return f"Instruct: {instruction}\nQuery:{sep}"


def apply_prompt_to_texts(
    texts: list[str],
    model_key: str,
    task_metadata: TaskMetadata,
    prompt_type: PromptType | None,
    harrier_prompts: dict[str, str] | None = None,
) -> tuple[list[str], str]:
    """Return `(formatted_texts, prefix)` using identical logic for PyTorch and GERu."""
    instruction = resolve_task_instruction(model_key, task_metadata, prompt_type, harrier_prompts)
    prefix = format_prompt_prefix(model_key, instruction, prompt_type)
    if not prefix:
        return list(texts), ""
    return [f"{prefix}{t}" for t in texts], prefix


def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    """Official last-token EOS pooling from Harrier and Qwen3-Embedding model cards."""
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device),
        sequence_lengths,
    ]


def select_torch_device(requested: str, model_key: str) -> str:
    """Resolve PyTorch device (`cuda` or `cpu`) with VRAM guard for `auto`."""
    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--torch-device cuda requested, but torch.cuda.is_available() is False.")
        return "cuda"
    if not torch.cuda.is_available():
        return "cpu"
    try:
        free_bytes, _ = torch.cuda.mem_get_info()
    except Exception:
        return "cpu"
    min_gib = 4.0 if model_key == "harrier" else (18.0 if model_key == "qwen3_8b" else 12.0)
    free_gib = free_bytes / (1024 ** 3)
    if free_gib >= min_gib:
        return "cuda"
    print(
        f"[MTEB-PARITY] PyTorch auto-device fallback to CPU for {model_key}: "
        f"free CUDA VRAM {free_gib:.2f} GiB < {min_gib:.1f} GiB.",
        flush=True,
    )
    return "cpu"


def resolve_geru_model_path(spec: dict[str, Any], models_dir: Path, lane: str) -> Path:
    """Resolve `.geru` (preferred unless `f16_native`) or `-q8_0.gguf` path."""
    geru_cand = models_dir / spec["geru_filename"]
    gguf_cand = models_dir / spec["q8_0_gguf_filename"]
    if lane != "f16_native" and geru_cand.is_file():
        return geru_cand
    if gguf_cand.is_file():
        return gguf_cand
    raise FileNotFoundError(
        f"Missing GERu/GGUF model in {display_repo_relative(models_dir)} for {spec['display_name']}."
    )


def compute_vector_health(embs: np.ndarray) -> tuple[float, int]:
    """Compute `(max_unit_norm_err, non_finite_count)` matching `geru_parity.rs`."""
    if embs.size == 0:
        return 0.0, 0
    non_finite = int(np.sum(~np.all(np.isfinite(embs), axis=1)))
    finite_mask = np.all(np.isfinite(embs), axis=1)
    if not np.any(finite_mask):
        return 0.0, non_finite
    norms = np.linalg.norm(embs[finite_mask].astype(np.float64), axis=1)
    max_err = float(np.max(np.abs(norms - 1.0)))
    return max_err, non_finite


class PyTorchBackendRunner:
    """Reusable HuggingFace PyTorch encoder runner for a single `(model_key, dtype)`."""

    def __init__(
        self,
        hf_dir: Path,
        dtype: torch.dtype,
        device: str,
        batch_size: int,
        max_seq_len: int | None,
    ) -> None:
        self.hf_dir = hf_dir
        self.dtype = dtype
        self.device = device
        self.batch_size = max(1, batch_size)
        self.tokenizer: Any = None
        self.model: Any = None
        cfg = AutoConfig.from_pretrained(str(hf_dir))
        self.dim = int(cfg.hidden_size)
        model_max = int(getattr(cfg, "max_position_embeddings", 32768))
        self.max_len = min(max_seq_len, model_max) if max_seq_len else model_max

    def _ensure_loaded(self) -> None:
        if self.model is not None and self.tokenizer is not None:
            return
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.hf_dir), padding_side="left")
        try:
            self.model = AutoModel.from_pretrained(
                str(self.hf_dir),
                dtype=self.dtype,
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
            )
        except (TypeError, ValueError, RuntimeError):
            self.model = AutoModel.from_pretrained(
                str(self.hf_dir),
                dtype=self.dtype,
                low_cpu_mem_usage=True,
            )
        self.model = self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode_unique(self, texts: list[str]) -> tuple[np.ndarray, dict[str, Any]]:
        """Encode unique formatted strings sorted by token length with left padding."""
        t0 = time.perf_counter()
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32), {
                "exec_seconds": 0.0,
                "truncated_count": 0,
                "raw_norm_err": 0.0,
                "non_finite_count": 0,
            }

        self._ensure_loaded()

        tokenized: list[list[int]] = []
        truncated_count = 0
        eos_id = self.tokenizer.eos_token_id
        special_ids = set(getattr(self.tokenizer, "all_special_ids", []) or [])
        for t in texts:
            ids = self.tokenizer.encode(t, add_special_tokens=True)
            if len(ids) > self.max_len:
                truncated_count += 1
                tail_tok = ids[-1] if ids and ids[-1] in special_ids else eos_id
                if tail_tok is not None and self.max_len >= 1:
                    ids = ids[: self.max_len - 1] + [int(tail_tok)]
                else:
                    ids = ids[: self.max_len]
            tokenized.append(ids)

        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = eos_id if eos_id is not None else 0

        order = sorted(range(len(tokenized)), key=lambda i: len(tokenized[i]))
        out = np.zeros((len(texts), self.dim), dtype=np.float32)

        idx_pos = 0
        while idx_pos < len(order):
            first_len = len(tokenized[order[idx_pos]])
            eff_bs = 1 if first_len > 512 else self.batch_size
            batch_indices = order[idx_pos : idx_pos + eff_bs]
            # Keep long sequences (>512) strictly B=1; shorter sequences may grow slightly within batch
            while len(batch_indices) > 1 and len(tokenized[batch_indices[-1]]) > 512:
                batch_indices.pop()
            idx_pos += len(batch_indices)

            max_t = max(len(tokenized[i]) for i in batch_indices)
            input_ids = torch.full((len(batch_indices), max_t), pad_id, dtype=torch.long)
            attention_mask = torch.zeros((len(batch_indices), max_t), dtype=torch.long)
            for row_i, orig_i in enumerate(batch_indices):
                seq = tokenized[orig_i]
                pad_n = max_t - len(seq)
                input_ids[row_i, pad_n:] = torch.tensor(seq, dtype=torch.long)
                attention_mask[row_i, pad_n:] = 1

            input_ids = input_ids.to(self.device)
            attention_mask = attention_mask.to(self.device)
            try:
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                pooled = last_token_pool(outputs.last_hidden_state, attention_mask)
                normed = F.normalize(pooled.to(torch.float32), p=2, dim=-1).cpu().numpy()
            except torch.cuda.OutOfMemoryError as exc:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise RuntimeError(
                    f"CUDA out of memory during PyTorch MTEB encode on {self.device}; "
                    "retry with `--torch-device cpu` or smaller `--torch-batch-size`."
                ) from exc
            out[batch_indices] = normed

        max_err, non_finite = compute_vector_health(out)
        return out, {
            "exec_seconds": round(time.perf_counter() - t0, 3),
            "truncated_count": truncated_count,
            "raw_norm_err": max_err,
            "non_finite_count": non_finite,
            "device": self.device,
            "dtype": str(self.dtype),
        }

    def close(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        gc.collect()
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()


@dataclass
class GeruCliConfig:
    geru_bin: Path
    model_path: Path
    dim: int
    lane: str
    threads: int
    device: str
    gpu_device: str | None
    strict_cuda: bool
    single_doc: bool
    batch_size: int
    token_cap: int
    max_seq_len: int | None


class GeruBackendRunner:
    """Invoke `geru-parity --embed-jsonl` to encode unique texts."""

    def __init__(self, cfg: GeruCliConfig) -> None:
        self.cfg = cfg

    def encode_unique(self, texts: list[str], work_dir: Path) -> tuple[np.ndarray, dict[str, Any]]:
        if not texts:
            return np.zeros((0, self.cfg.dim), dtype=np.float32), {
                "exec_seconds": 0.0,
                "truncated_count": 0,
                "raw_norm_err": 0.0,
                "non_finite_count": 0,
            }
        if not self.cfg.geru_bin.is_file():
            raise FileNotFoundError(
                f"Missing GERu binary at {display_repo_relative(self.cfg.geru_bin)}; "
                "build with `cargo build --workspace --release` or pass `--geru-bin`."
            )
        work_dir.mkdir(parents=True, exist_ok=True)
        in_jsonl = work_dir / "batch_inputs.jsonl"
        out_f32 = work_dir / "batch_outputs.f32"
        meta_path = out_f32.with_suffix(".meta.json")

        with open(in_jsonl, "w", encoding="utf-8") as f:
            for t in texts:
                f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")

        cmd = [
            str(self.cfg.geru_bin),
            "--model",
            str(self.cfg.model_path),
            "--embed-jsonl",
            str(in_jsonl),
            "--output-f32",
            str(out_f32),
            "--lane",
            self.cfg.lane,
            "--threads",
            str(self.cfg.threads),
            "--device",
            self.cfg.device,
        ]
        if self.cfg.gpu_device:
            cmd.extend(["--gpu-device", self.cfg.gpu_device])
        if self.cfg.strict_cuda:
            cmd.append("--strict-cuda")
        if self.cfg.single_doc:
            cmd.append("--single-doc")
        else:
            cmd.extend(
                [
                    "--batch-size",
                    str(self.cfg.batch_size),
                    "--batch-token-cap",
                    str(self.cfg.token_cap),
                ]
            )
        if self.cfg.max_seq_len is not None:
            cmd.extend(["--truncate-tokens", str(self.cfg.max_seq_len)])

        res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=child_env(), capture_output=True, text=True)
        if res.returncode != 0:
            combined = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
            if "out of memory" in combined.lower() or "outofmemory" in combined.lower():
                raise MemoryError(combined[-400:])
            raise RuntimeError(f"geru-parity exited {res.returncode}: {combined[-600:]}")
        raw = np.fromfile(out_f32, dtype="<f4")
        embs = raw.reshape(len(texts), self.cfg.dim).copy()
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        max_err, non_finite = compute_vector_health(embs)
        meta.setdefault("raw_norm_err", max_err)
        meta.setdefault("non_finite_count", non_finite)
        return embs, meta


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _extract_http_vectors(
    body: bytes, endpoint: str, expected_count: int, expected_dim: int
) -> np.ndarray:
    parsed = json.loads(body.decode("utf-8"))
    if endpoint == "/embed":
        if not isinstance(parsed, list) or len(parsed) != expected_count:
            raise ValueError(f"Expected {expected_count} TEI vectors, got {type(parsed).__name__}")
        vecs = parsed
    else:
        data = parsed.get("data") if isinstance(parsed, dict) else None
        if not isinstance(data, list) or len(data) != expected_count:
            raise ValueError(f"Expected {expected_count} OpenAI embedding items")
        ordered = sorted(enumerate(data), key=lambda pair: int(pair[1].get("index", pair[0])))
        vecs = [item["embedding"] for _, item in ordered]
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.shape != (expected_count, expected_dim):
        raise ValueError(f"Unexpected embedding matrix shape {arr.shape}, expected {(expected_count, expected_dim)}")
    return arr


@dataclass
class HttpServerConfig:
    backend_id: str
    runtime_kind: str  # llamacpp | tei | vllm
    cmd: list[str]
    env: dict[str, str]
    host: str
    port: int
    endpoint: str
    model_name: str
    dim: int
    batch_size: int
    docker_cid: str | None = None
    log_path: Path | None = None


class HttpBackendRunner:
    """HTTP Keep-Alive encoder adapter for `llama-server`, `TEI`, and `vLLM`."""

    def __init__(self, cfg: HttpServerConfig) -> None:
        self.cfg = cfg
        self._proc: subprocess.Popen[Any] | None = None
        self._conn: http.client.HTTPConnection | None = None
        self._log_fh: Any = None

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None and self._conn is not None:
            return
        if self.cfg.docker_cid:
            subprocess.run(["docker", "rm", "-f", self.cfg.docker_cid], capture_output=True)
        log_path = self.cfg.log_path
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = open(log_path, "w", encoding="utf-8")
            out_target = self._log_fh
        else:
            out_target = subprocess.DEVNULL
        self._proc = subprocess.Popen(
            self.cfg.cmd,
            cwd=str(REPO_ROOT),
            env=self.cfg.env,
            stdout=out_target,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self._conn = _probe_http_server_ready(
            proc=self._proc,
            health_url=f"http://{self.cfg.host}:{self.cfg.port}/health",
            timeout_s=300,
            log_path=log_path,
            return_conn=True,
        )

    def _post_batch(self, batch_texts: list[str]) -> np.ndarray:
        assert self._conn is not None
        payload = (
            {"input": batch_texts, "model": self.cfg.model_name}
            if self.cfg.endpoint == "/v1/embeddings"
            else {"inputs": batch_texts}
        )
        body_bytes = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
        last_exc: Exception | None = None
        for _ in range(2):
            try:
                self._conn.request("POST", self.cfg.endpoint, body=body_bytes, headers=headers)
                resp = self._conn.getresponse()
                raw = resp.read()
                if resp.status < 200 or resp.status >= 300:
                    msg = raw.decode("utf-8", errors="replace")[:400]
                    if "out of memory" in msg.lower() or "outofmemory" in msg.lower():
                        raise MemoryError(msg)
                    raise RuntimeError(f"HTTP {resp.status} {self.cfg.endpoint}: {msg}")
                return _extract_http_vectors(raw, self.cfg.endpoint, len(batch_texts), self.cfg.dim)
            except (http.client.HTTPException, OSError, BrokenPipeError) as exc:
                last_exc = exc
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = http.client.HTTPConnection(self.cfg.host, self.cfg.port, timeout=180)
        raise RuntimeError(f"HTTP request failed for {self.cfg.backend_id}: {last_exc}") from last_exc

    def encode_unique(self, texts: list[str]) -> tuple[np.ndarray, dict[str, Any]]:
        t0 = time.perf_counter()
        if not texts:
            return np.zeros((0, self.cfg.dim), dtype=np.float32), {
                "exec_seconds": 0.0,
                "truncated_count": 0,
                "raw_norm_err": 0.0,
                "non_finite_count": 0,
            }
        self._ensure_started()
        out = np.zeros((len(texts), self.cfg.dim), dtype=np.float32)
        bs = max(1, self.cfg.batch_size)
        for start in range(0, len(texts), bs):
            chunk = texts[start : start + bs]
            try:
                vecs = self._post_batch(chunk)
                out[start : start + len(chunk)] = vecs
            except RuntimeError:
                if len(chunk) == 1:
                    raise
                for off, single in enumerate(chunk):
                    out[start + off : start + off + 1] = self._post_batch([single])

        max_err, non_finite = compute_vector_health(out)
        return out, {
            "exec_seconds": round(time.perf_counter() - t0, 3),
            "truncated_count": 0,
            "raw_norm_err": max_err,
            "non_finite_count": non_finite,
        }

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
        if self.cfg.docker_cid:
            subprocess.run(["docker", "rm", "-f", self.cfg.docker_cid], capture_output=True, timeout=15)
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)
        self._proc = None
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None


def _build_http_backend_runner(
    *,
    backend_id: str,
    model_meta: dict[str, Any],
    models_dir: Path,
    args: argparse.Namespace,
    output_dir: Path,
) -> HttpBackendRunner:
    versions = load_versions_manifest()
    dim = int(model_meta["hidden_size"])
    hf_dir = resolve_hf_model_dir(model_meta["hf_subdir"], models_dir=models_dir)
    q8_path = models_dir / model_meta["q8_0_gguf_filename"]
    port = _find_free_port()
    env = child_env()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    max_len = int(args.mteb_max_model_len)
    bs = int(args.http_batch_size)
    log_path = output_dir / "logs" / f"mteb_{backend_id}_{model_meta['oracle_subdir']}.log"

    if backend_id in ("llamacpp", "llamacpp_q8_0"):
        is_cpu = args.geru_device == "cpu"
        lcpp_dir = args.llamacpp_dir
        if lcpp_dir is None:
            lcpp_dir = (
                resolve_llamacpp_dir()
                if is_cpu
                else (resolve_llamacpp_cuda_dir() or resolve_llamacpp_dir())
            )
        if lcpp_dir is None:
            raise FileNotFoundError("llama.cpp binaries not found; run pixi run setup or pass --llamacpp-dir")
        srv_bin = lcpp_dir / exe_name("llama-server")
        if not srv_bin.is_file():
            raise FileNotFoundError(f"Missing llama-server binary: {srv_bin}")
        if sys.platform.startswith("linux"):
            cur_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{lcpp_dir}:{cur_ld}" if cur_ld else str(lcpp_dir)
        if not is_cpu and args.geru_gpu_device:
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = str(args.geru_gpu_device)
        ngl = "0" if is_cpu else "99"
        cmd = [
            str(srv_bin),
            "-m",
            str(q8_path),
            "-ngl",
            ngl,
            "-fa",
            "on",
            "-t",
            str(args.geru_threads),
            "--embedding",
            "--pooling",
            "last",
            "-np",
            "1",
            "-c",
            str(max_len),
            "-b",
            str(max_len),
            "-ub",
            str(max_len),
            "--no-cache-prompt",
            "--cache-ram",
            "0",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        return HttpBackendRunner(
            HttpServerConfig(
                backend_id=backend_id,
                runtime_kind="llamacpp",
                cmd=cmd,
                env=env,
                host="127.0.0.1",
                port=port,
                endpoint="/v1/embeddings",
                model_name=str(q8_path),
                dim=dim,
                batch_size=min(bs, 8),
                log_path=log_path,
            )
        )

    exec_mode = args.exec_mode
    if exec_mode == "auto":
        in_ctr = Path("/.dockerenv").is_file() or Path("/run/.containerenv").is_file()
        has_docker = shutil.which("docker") is not None
        exec_mode = "native" if (in_ctr or not has_docker) else "docker"

    if backend_id in ("tei", "tei_fp16"):
        tei_dtype = "float32" if args.geru_device == "cpu" else "float16"
        if exec_mode == "docker":
            cid = f"geru-mteb-tei-{os.getpid()}-{port}"
            img = args.tei_image or str(
                versions.get("tei", {}).get(
                    "cpu_image" if args.geru_device == "cpu" else "default_gpu_image",
                    "ghcr.io/huggingface/text-embeddings-inference:89-1.10.1",
                )
            )
            cmd = [
                "docker",
                "run",
                "--rm",
                "--name",
                cid,
                "--network",
                "host",
                "-v",
                f"{models_dir.resolve().as_posix()}:/models:ro",
                "-v",
                f"{CACHE_DIR.resolve().as_posix()}:/cache:ro",
                "-e",
                "HOME=/tmp",
                "-e",
                "HF_HUB_OFFLINE=1",
                "-e",
                "TRANSFORMERS_OFFLINE=1",
                "-e",
                "HF_HOME=/cache/hf",
            ]
            if args.geru_device != "cpu":
                gpu_arg = f"device={args.geru_gpu_device}" if args.geru_gpu_device else "all"
                cmd.extend(["--gpus", gpu_arg, "-e", "CUDA_VISIBLE_DEVICES=0"])
            cmd.extend(
                [
                    img,
                    "--model-id",
                    f"/models/hf_official/{model_meta['hf_subdir']}",
                    "--dtype",
                    tei_dtype,
                    "--pooling",
                    "last-token",
                    "--max-client-batch-size",
                    str(bs),
                    "--max-batch-tokens",
                    str(max_len),
                    "--hostname",
                    "127.0.0.1",
                    "--port",
                    str(port),
                ]
            )
            return HttpBackendRunner(
                HttpServerConfig(
                    backend_id=backend_id,
                    runtime_kind="tei",
                    cmd=cmd,
                    env=env,
                    host="127.0.0.1",
                    port=port,
                    endpoint="/embed",
                    model_name=f"/models/hf_official/{model_meta['hf_subdir']}",
                    dim=dim,
                    batch_size=bs,
                    docker_cid=cid,
                    log_path=log_path,
                )
            )

        tei_bin = resolve_tei_bin(args.tei_bin)
        if tei_bin is None or not tei_bin.is_file():
            raise FileNotFoundError("TEI router binary not found; pass --tei-bin or use --exec-mode docker")
        cmd = [
            str(tei_bin),
            "--model-id",
            str(hf_dir),
            "--dtype",
            tei_dtype,
            "--pooling",
            "last-token",
            "--max-client-batch-size",
            str(bs),
            "--max-batch-tokens",
            str(max_len),
            "--hostname",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        return HttpBackendRunner(
            HttpServerConfig(
                backend_id=backend_id,
                runtime_kind="tei",
                cmd=cmd,
                env=env,
                host="127.0.0.1",
                port=port,
                endpoint="/embed",
                model_name=str(hf_dir),
                dim=dim,
                batch_size=bs,
                log_path=log_path,
            )
        )

    if backend_id in ("vllm", "vllm_bf16", "vllm_fp16", "vllm_fp8"):
        vllm_dtype = "float16" if backend_id == "vllm_fp16" else "bfloat16"
        vllm_quant_args = ["--quantization", "fp8"] if backend_id == "vllm_fp8" else []
        if exec_mode == "docker":
            cid = f"geru-mteb-vllm-{os.getpid()}-{port}"
            img = args.vllm_image or str(
                versions.get("vllm", {}).get("docker_image", "vllm/vllm-openai:v0.34.0")
            )
            gpu_arg = f"device={args.geru_gpu_device}" if args.geru_gpu_device else "all"
            cmd = [
                "docker",
                "run",
                "--rm",
                "--name",
                cid,
                "--network",
                "host",
                "--ipc=host",
                "--gpus",
                gpu_arg,
                "-v",
                f"{models_dir.resolve().as_posix()}:/models:ro",
                "-v",
                f"{CACHE_DIR.resolve().as_posix()}:/cache:ro",
                "-e",
                "HOME=/tmp",
                "-e",
                "CUDA_VISIBLE_DEVICES=0",
                "-e",
                "HF_HUB_OFFLINE=1",
                "-e",
                "TRANSFORMERS_OFFLINE=1",
                "-e",
                "HF_HOME=/cache/hf",
                img,
                "--model",
                f"/models/hf_official/{model_meta['hf_subdir']}",
                "--runner",
                "pooling",
                "--convert",
                "embed",
                "--dtype",
                vllm_dtype,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--max-model-len",
                str(max_len),
                "--gpu-memory-utilization",
                str(args.vllm_gpu_memory_utilization),
                "--no-enable-prefix-caching",
                *vllm_quant_args,
            ]
            return HttpBackendRunner(
                HttpServerConfig(
                    backend_id=backend_id,
                    runtime_kind="vllm",
                    cmd=cmd,
                    env=env,
                    host="127.0.0.1",
                    port=port,
                    endpoint="/v1/embeddings",
                    model_name=f"/models/hf_official/{model_meta['hf_subdir']}",
                    dim=dim,
                    batch_size=bs,
                    docker_cid=cid,
                    log_path=log_path,
                )
            )

        vllm_py = resolve_vllm_python(args.vllm_python)
        if vllm_py is None or not vllm_py.is_file():
            raise FileNotFoundError("vLLM Python interpreter not found; pass --vllm-python or use --exec-mode docker")
        cmd = [
            str(vllm_py),
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            str(hf_dir),
            "--runner",
            "pooling",
            "--convert",
            "embed",
            "--dtype",
            vllm_dtype,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--max-model-len",
            str(max_len),
            "--gpu-memory-utilization",
            str(args.vllm_gpu_memory_utilization),
            "--no-enable-prefix-caching",
            *vllm_quant_args,
        ]
        return HttpBackendRunner(
            HttpServerConfig(
                backend_id=backend_id,
                runtime_kind="vllm",
                cmd=cmd,
                env=env,
                host="127.0.0.1",
                port=port,
                endpoint="/v1/embeddings",
                model_name=str(hf_dir),
                dim=dim,
                batch_size=bs,
                log_path=log_path,
            )
        )

    raise ValueError(f"Unsupported HTTP backend '{backend_id}'")


def build_mteb_model_meta(repo_id: str, backend: str, dim: int) -> ModelMeta:
    """Build a valid MTEB `ModelMeta` tagged distinctly per `(repo_id, backend)`."""
    try:
        base_meta = mteb.get_model_meta(repo_id)
        return base_meta.model_copy(
            update={
                "name": f"{repo_id}__{backend}",
                "revision": backend,
            }
        )
    except Exception:
        return ModelMeta(
            loader=None,
            name=f"{repo_id}__{backend}",
            revision=backend,
            release_date="2026-11-01",
            languages=["eng-Latn"],
            n_parameters=0,
            memory_usage_mb=0,
            max_tokens=32768,
            embed_dim=dim,
            license="apache-2.0",
            open_weights=True,
            public_training_code=None,
            public_training_data=None,
            framework=["PyTorch" if backend.startswith("pytorch") else "Sentence Transformers"],
            similarity_fn_name="cosine",
            use_instructions=True,
            training_datasets=set(),
        )


class ParityMtebEncoder(AbsEncoder):
    """`mteb` `AbsEncoder` wrapper that caches unique text embeddings per task."""

    def __init__(
        self,
        *,
        model_key: str,
        repo_id: str,
        backend: str,
        dim: int,
        runner: PyTorchBackendRunner | GeruBackendRunner | HttpBackendRunner,
        cache_root: Path,
        harrier_prompts: dict[str, str] | None,
        force: bool = False,
    ) -> None:
        self.model_key = model_key
        self.backend = backend
        self.dim = dim
        self.runner = runner
        self.cache_root = cache_root
        self.harrier_prompts = harrier_prompts
        self.force = force
        self.mteb_model_meta = build_mteb_model_meta(repo_id, backend, dim)
        self.task_caches: dict[str, dict[str, Any]] = {}
        self.prompt_audit: dict[str, dict[str, str]] = {}

    def _task_cache_dir(self, task_name: str) -> Path:
        return self.cache_root / self.model_key / self.backend / task_name

    def _load_or_init_task_cache(self, task_name: str) -> dict[str, Any]:
        if task_name in self.task_caches:
            return self.task_caches[task_name]

        tdir = self._task_cache_dir(task_name)
        texts_path = tdir / "texts.json"
        embs_path = tdir / "embs.f32"
        stats_path = tdir / "stats.json"

        if not self.force and texts_path.is_file() and embs_path.is_file():
            texts: list[str] = json.loads(texts_path.read_text(encoding="utf-8"))
            embs = np.fromfile(embs_path, dtype="<f4").reshape(len(texts), self.dim).copy()
            text_to_idx = {t: i for i, t in enumerate(texts)}
            stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}
            state = {"texts": texts, "text_to_idx": text_to_idx, "embs": embs, "stats": stats}
        else:
            state = {
                "texts": [],
                "text_to_idx": {},
                "embs": np.zeros((0, self.dim), dtype=np.float32),
                "stats": {"batches": [], "raw_norm_err": 0.0, "non_finite_count": 0, "exec_seconds": 0.0},
            }
        self.task_caches[task_name] = state
        return state

    def _persist_task_cache(self, task_name: str, state: dict[str, Any]) -> None:
        tdir = self._task_cache_dir(task_name)
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "texts.json").write_text(json.dumps(state["texts"], ensure_ascii=False), encoding="utf-8")
        state["embs"].astype("<f4").tofile(tdir / "embs.f32")
        (tdir / "stats.json").write_text(json.dumps(state["stats"], indent=2), encoding="utf-8")

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Any,
    ) -> Array:
        task_name = task_metadata.name
        raw_texts = [text for batch in inputs for text in batch["text"]]
        formatted_texts, prefix = apply_prompt_to_texts(
            raw_texts,
            self.model_key,
            task_metadata,
            prompt_type,
            self.harrier_prompts,
        )
        ptype_label = prompt_type.value if prompt_type is not None else "none"
        self.prompt_audit.setdefault(task_name, {})[ptype_label] = prefix

        state = self._load_or_init_task_cache(task_name)
        text_to_idx: dict[str, int] = state["text_to_idx"]
        missing_texts: list[str] = []
        for ft in formatted_texts:
            if ft not in text_to_idx:
                text_to_idx[ft] = len(state["texts"]) + len(missing_texts)
                missing_texts.append(ft)

        if missing_texts:
            if isinstance(self.runner, GeruBackendRunner):
                work_dir = self._task_cache_dir(task_name) / "_geru_tmp"
                new_embs, bstats = self.runner.encode_unique(missing_texts, work_dir)
            else:
                new_embs, bstats = self.runner.encode_unique(missing_texts)

            state["texts"].extend(missing_texts)
            if state["embs"].shape[0] == 0:
                state["embs"] = new_embs
            else:
                state["embs"] = np.vstack([state["embs"], new_embs])

            stats = state["stats"]
            stats.setdefault("batches", []).append(
                {
                    "hf_split": hf_split,
                    "hf_subset": hf_subset,
                    "prompt_type": ptype_label,
                    "new_unique": len(missing_texts),
                    **bstats,
                }
            )
            stats["raw_norm_err"] = max(
                float(stats.get("raw_norm_err", 0.0)),
                float(bstats.get("raw_norm_err", 0.0)),
            )
            stats["non_finite_count"] = int(stats.get("non_finite_count", 0)) + int(
                bstats.get("non_finite_count", 0)
            )
            stats["exec_seconds"] = round(
                float(stats.get("exec_seconds", 0.0)) + float(bstats.get("exec_seconds", 0.0)),
                3,
            )
            self._persist_task_cache(task_name, state)

        indices = [text_to_idx[ft] for ft in formatted_texts]
        return state["embs"][indices]


def load_cached_task_vectors(
    cache_root: Path, model_key: str, backend: str, task_name: str, dim: int
) -> tuple[dict[str, int], np.ndarray, dict[str, Any]] | None:
    """Load persisted `(text -> row_idx, embeddings[N, dim], stats)` from cache."""
    tdir = cache_root / model_key / backend / task_name
    texts_path = tdir / "texts.json"
    embs_path = tdir / "embs.f32"
    stats_path = tdir / "stats.json"
    if not texts_path.is_file() or not embs_path.is_file():
        return None
    texts = json.loads(texts_path.read_text(encoding="utf-8"))
    embs = np.fromfile(embs_path, dtype="<f4").reshape(len(texts), dim)
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}
    return {t: i for i, t in enumerate(texts)}, embs, stats


def summarize_cosines(cos: np.ndarray, raw_norm_err: float, non_finite_count: int) -> dict[str, Any]:
    """Summarize empirical cosine similarity distribution matching Pillar 2 reporting."""
    if cos.size == 0:
        return {"count": 0}
    safe_raw_err = float(raw_norm_err) if np.isfinite(raw_norm_err) else 0.0
    cos_fin = cos[np.isfinite(cos)]
    if cos_fin.size == 0:
        return {
            "count": int(cos.size),
            "raw_norm_max_err": safe_raw_err,
            "max_unit_norm_error": safe_raw_err,
            "non_finite_count": int(non_finite_count),
            "nan_inf_count": int(non_finite_count),
        }
    sd_val = float(np.std(cos_fin, ddof=1)) if cos_fin.size >= 2 else None
    return {
        "count": int(cos.size),
        "cosine_mean": float(np.mean(cos_fin)),
        "cosine_std": sd_val if sd_val is not None else 0.0,
        "cosine_sd": sd_val,
        "cosine_p50": float(np.percentile(cos_fin, 50.0)),
        "cosine_p05": float(np.percentile(cos_fin, 5.0)),
        "cosine_p01": float(np.percentile(cos_fin, 1.0)),
        "cosine_p001": float(np.percentile(cos_fin, 0.1)),
        "cosine_min": float(np.min(cos_fin)),
        "raw_norm_max_err": safe_raw_err,
        "max_unit_norm_error": safe_raw_err,
        "non_finite_count": int(non_finite_count),
        "nan_inf_count": int(non_finite_count),
    }


def compute_sts_bootstrap_ci(
    task: Any,
    oracle_pred_path: Path,
    cand_pred_path: Path,
    n_boot: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any] | None:
    """Paired bootstrap 95% CI on `Delta(cosine_spearman * 100)` across STS subsets."""
    if not oracle_pred_path.is_file() or not cand_pred_path.is_file():
        return None
    if not task.data_loaded:
        task.load_data()
    opred = json.loads(oracle_pred_path.read_text(encoding="utf-8"))
    cpred = json.loads(cand_pred_path.read_text(encoding="utf-8"))

    split = task.metadata.eval_splits[0]
    subsets = list(task.hf_subsets)
    subset_data: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for subset in subsets:
        if subset not in opred or split not in opred[subset] or subset not in cpred or split not in cpred[subset]:
            continue
        ds = task.dataset[subset][split] if subset in task.dataset else task.dataset[split]
        y_true = np.asarray(ds["score"], dtype=np.float64)
        o_cos = np.asarray(opred[subset][split]["cosine_scores"], dtype=np.float64)
        c_cos = np.asarray(cpred[subset][split]["cosine_scores"], dtype=np.float64)
        if len(y_true) != len(o_cos) or len(y_true) != len(c_cos):
            continue
        subset_data.append((y_true, o_cos, c_cos))

    if not subset_data:
        return None

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sub_deltas = []
        for y_true, o_cos, c_cos in subset_data:
            idx = rng.integers(0, len(y_true), size=len(y_true))
            o_sp = float(spearmanr(y_true[idx], o_cos[idx])[0])
            c_sp = float(spearmanr(y_true[idx], c_cos[idx])[0])
            sub_deltas.append((c_sp - o_sp) * 100.0)
        deltas[b] = float(np.mean(sub_deltas))

    deltas_valid = deltas[np.isfinite(deltas)]
    if deltas_valid.size == 0:
        return None
    return {
        "n_subsets": len(subset_data),
        "n_pairs_total": sum(len(s[0]) for s in subset_data),
        "boot_mean_delta": float(np.mean(deltas_valid)),
        "ci95_lo": float(np.percentile(deltas_valid, 2.5)),
        "ci95_hi": float(np.percentile(deltas_valid, 97.5)),
    }


def _per_query_ndcg10(
    qrels: dict[str, dict[str, int]],
    results: dict[str, dict[str, float]],
    ignore_identical_ids: bool,
) -> dict[str, float]:
    cleaned: dict[str, dict[str, float]] = {}
    for qid, rels in results.items():
        if ignore_identical_ids:
            filtered = {d: float(s) for d, s in rels.items() if d != qid}
        else:
            filtered = {d: float(s) for d, s in rels.items()}
        cleaned[qid] = filtered
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"})
    scores = evaluator.evaluate(cleaned)
    return {qid: float(vals["ndcg_cut_10"]) for qid, vals in scores.items()}


def compute_retrieval_bootstrap_ci(
    task: Any,
    oracle_pred_path: Path,
    cand_pred_path: Path,
    n_boot: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any] | None:
    """Paired bootstrap 95% CI on `Delta(nDCG@10 * 100)` across retrieval queries."""
    if not oracle_pred_path.is_file() or not cand_pred_path.is_file():
        return None
    if not task.data_loaded:
        task.load_data()
    task.convert_v1_dataset_format_to_v2(num_proc=None)

    opred = json.loads(oracle_pred_path.read_text(encoding="utf-8"))
    cpred = json.loads(cand_pred_path.read_text(encoding="utf-8"))
    split = task.metadata.eval_splits[0]
    ignore_identical = bool(getattr(task, "ignore_identical_ids", False))

    subset_deltas: list[np.ndarray] = []
    for subset in task.hf_subsets:
        if subset not in opred or split not in opred[subset] or subset not in cpred or split not in cpred[subset]:
            continue
        split_data = task.dataset[subset][split] if subset in task.dataset else task.dataset["default"][split]
        qrels = split_data["relevant_docs"]
        o_q = _per_query_ndcg10(qrels, opred[subset][split], ignore_identical)
        c_q = _per_query_ndcg10(qrels, cpred[subset][split], ignore_identical)
        qids = sorted(set(o_q.keys()) & set(c_q.keys()))
        if not qids:
            continue
        arr = np.array([(c_q[q] - o_q[q]) * 100.0 for q in qids], dtype=np.float64)
        subset_deltas.append(arr)

    if not subset_deltas:
        return None

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        means = []
        for arr in subset_deltas:
            idx = rng.integers(0, len(arr), size=len(arr))
            means.append(float(np.mean(arr[idx])))
        deltas[b] = float(np.mean(means))

    return {
        "n_subsets": len(subset_deltas),
        "n_queries_total": sum(len(a) for a in subset_deltas),
        "boot_mean_delta": float(np.mean(deltas)),
        "ci95_lo": float(np.percentile(deltas, 2.5)),
        "ci95_hi": float(np.percentile(deltas, 97.5)),
    }


def _chunked_self_retrieval_at_1(
    src_embs: np.ndarray,
    dst_embs: np.ndarray,
    chunk_size: int = 1024,
) -> float:
    """Compute fraction of rows `i` whose top-1 cosine neighbor in `dst_embs` is `i`."""
    n = src_embs.shape[0]
    if n == 0:
        return 0.0
    hits = 0
    dst_t = dst_embs.T
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sims = src_embs[start:end] @ dst_t
        top1 = np.argmax(sims, axis=1)
        expected = np.arange(start, end)
        hits += int(np.sum(top1 == expected))
    return (hits / n) * 100.0


def compute_cross_index_retrieval(
    task: Any,
    model_key: str,
    dim: int,
    cache_root: Path,
    oracle_backend: str,
    cand_backend: str,
    harrier_prompts: dict[str, str] | None,
) -> dict[str, Any] | None:
    """Compute Self-Retrieval@1 (`cand <-> oracle`) and Asymmetric Retrieval (`Q=cand -> C=oracle`)."""
    task_name = task.metadata.name
    oracle_cache = load_cached_task_vectors(cache_root, model_key, oracle_backend, task_name, dim)
    cand_cache = load_cached_task_vectors(cache_root, model_key, cand_backend, task_name, dim)
    if oracle_cache is None or cand_cache is None:
        return None

    o_map, o_embs, _ = oracle_cache
    c_map, c_embs, _ = cand_cache
    if not task.data_loaded:
        task.load_data()
    task.convert_v1_dataset_format_to_v2(num_proc=None)

    split = task.metadata.eval_splits[0]
    ignore_identical = bool(getattr(task, "ignore_identical_ids", False))
    k_values = list(getattr(task, "k_values", [1, 3, 5, 10, 20, 100, 1000]))
    top_k = max(k_values) + (1 if ignore_identical else 0)

    sr_cand_to_oracle: list[float] = []
    sr_oracle_to_cand: list[float] = []
    asym_ndcg10: list[float] = []

    for subset in task.hf_subsets:
        split_data = task.dataset[subset][split] if subset in task.dataset else task.dataset["default"][split]
        corpus = split_data["corpus"]
        queries = split_data["queries"]
        qrels = split_data["relevant_docs"]

        raw_docs = _retrieval_texts(corpus, PromptType.document)
        doc_ids = list(corpus["id"])
        fmt_docs, _ = apply_prompt_to_texts(
            raw_docs, model_key, task.metadata, PromptType.document, harrier_prompts
        )

        raw_queries = _retrieval_texts(queries, PromptType.query)
        query_ids = list(queries["id"])
        fmt_queries, _ = apply_prompt_to_texts(
            raw_queries, model_key, task.metadata, PromptType.query, harrier_prompts
        )

        if not all(d in o_map and d in c_map for d in fmt_docs):
            continue
        if not all(q in c_map for q in fmt_queries):
            continue

        o_doc_idx = [o_map[d] for d in fmt_docs]
        c_doc_idx = [c_map[d] for d in fmt_docs]
        c_qry_idx = [c_map[q] for q in fmt_queries]

        o_doc_vecs = o_embs[o_doc_idx]
        c_doc_vecs = c_embs[c_doc_idx]
        c_qry_vecs = c_embs[c_qry_idx]

        # Deduplicate doc texts for Self-Retrieval@1 so duplicate passages do not create false ambiguity
        uniq_doc_indices: list[int] = []
        seen_doc_texts: set[str] = set()
        for pos, ft in enumerate(fmt_docs):
            if ft not in seen_doc_texts:
                seen_doc_texts.add(ft)
                uniq_doc_indices.append(pos)

        sr_c2o = _chunked_self_retrieval_at_1(c_doc_vecs[uniq_doc_indices], o_doc_vecs[uniq_doc_indices])
        sr_o2c = _chunked_self_retrieval_at_1(o_doc_vecs[uniq_doc_indices], c_doc_vecs[uniq_doc_indices])
        sr_cand_to_oracle.append(sr_c2o)
        sr_oracle_to_cand.append(sr_o2c)

        # Asymmetric search: Queries=candidate, Corpus=oracle
        results: dict[str, dict[str, float]] = {}
        eff_top_k = min(top_k, len(doc_ids))
        o_doc_t = o_doc_vecs.T
        for q_start in range(0, len(query_ids), 256):
            q_end = min(q_start + 256, len(query_ids))
            sims = c_qry_vecs[q_start:q_end] @ o_doc_t
            if eff_top_k < sims.shape[1]:
                part_idx = np.argpartition(-sims, eff_top_k - 1, axis=1)[:, :eff_top_k]
            else:
                part_idx = np.broadcast_to(np.arange(sims.shape[1]), sims.shape)
            for row_offset, qid in enumerate(query_ids[q_start:q_end]):
                if qid not in qrels:
                    continue
                idxs = part_idx[row_offset]
                row_scores = sims[row_offset, idxs]
                order = np.argsort(-row_scores)
                q_res: dict[str, float] = {}
                for k_pos in order:
                    did = doc_ids[int(idxs[k_pos])]
                    if ignore_identical and did == qid:
                        continue
                    q_res[did] = float(row_scores[k_pos])
                    if len(q_res) >= max(k_values):
                        break
                results[qid] = q_res

        _, ndcg, *_ = calculate_retrieval_scores(results, qrels, k_values, False)
        ndcg10_val = ndcg.get("NDCG@10", ndcg.get("ndcg_at_10"))
        if ndcg10_val is None:
            raise KeyError(f"Expected NDCG@10 or ndcg_at_10 in {list(ndcg.keys())}")
        asym_ndcg10.append(float(ndcg10_val) * 100.0)

    if not asym_ndcg10:
        return None

    return {
        "self_retrieval_at_1_cand_to_oracle_pct": float(np.mean(sr_cand_to_oracle)),
        "self_retrieval_at_1_oracle_to_cand_pct": float(np.mean(sr_oracle_to_cand)),
        "asymmetric_q_cand_c_oracle_ndcg10": float(np.mean(asym_ndcg10)),
    }


_BACKEND_DISPLAY_LABELS: dict[str, str] = {
    "pytorch_bf16": "PyTorch BF16",
    "pytorch_fp32": "PyTorch FP32",
    "geru": "GERu INT8",
    "llamacpp": "llama.cpp Q8_0",
    "llamacpp_q8_0": "llama.cpp Q8_0",
    "tei": "TEI FP16",
    "tei_fp16": "TEI FP16",
    "vllm": "vLLM BF16",
    "vllm_bf16": "vLLM BF16",
    "vllm_fp16": "vLLM FP16",
    "vllm_fp8": "vLLM FP8",
}


def _backend_display_label(backend_id: str) -> str:
    return _BACKEND_DISPLAY_LABELS.get(backend_id, backend_id)


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render concise Markdown MTEB-11 parity report."""
    utc_ts = report.get("timestamp_utc") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    os_label = report.get("os") or f"{platform.system()} {platform.release()} ({platform.machine()})"
    dev_label = report.get("device") or "CPU / GPU"
    oracle_id = str(report["oracle_backend"])
    oracle_lbl = _backend_display_label(oracle_id)
    backends_lbl = ", ".join(_backend_display_label(b) for b in report["backends"])
    n_tasks = len(report["tasks"])

    lines: list[str] = [
        "# GERu MTEB-11 Parity Report",
        "",
        f"- **Timestamp:** {utc_ts}",
        f"- **OS & Device:** {os_label} ({dev_label})",
        f"- **GERu version:** `{report.get('geru_version', 'unknown')}`",
        f"- **mteb version:** `{report['mteb_version']}`",
        f"- **Suite:** `{report['suite']}` ({n_tasks} tasks across 7 MTEB categories)",
        f"- **Backends:** {backends_lbl}",
        f"- **Oracle reference:** {oracle_lbl}",
        "",
        f"*Custom unweighted {n_tasks}-task subset across 7 MTEB categories (mixed task metrics; not a full MTEB leaderboard score).*",
        "",
    ]

    for model_key, mdata in report["models"].items():
        lines.append(f"## Model: `{mdata['display_name']}` (`{mdata['repo_id']}`)")
        lines.append("")

        lines.append("### Per-Task MTEB-11 Scores (0-100 scale)")
        lines.append("")
        cand_backends = [b for b in report["backends"] if b != oracle_id]
        header_cols = ["Task", "Category", "Metric", f"Oracle ({oracle_lbl})"]
        for cb in cand_backends:
            cb_lbl = _backend_display_label(cb)
            header_cols.extend([cb_lbl, f"Delta ({cb_lbl})", f"95% CI (B={BOOTSTRAP_SAMPLES})"])
        lines.append("| " + " | ".join(header_cols) + " |")
        lines.append("| " + " | ".join([":---"] * 3 + ["---:"] * (len(header_cols) - 3)) + " |")

        for tname in report["tasks"]:
            tinfo = mdata["tasks"][tname]
            oscore = tinfo["scores"].get(oracle_id)
            row = [
                f"`{tname}`",
                tinfo["category"],
                f"`{tinfo['main_score_name']}`",
                f"{oscore:.2f}" if oscore is not None else "-",
            ]
            for cb in cand_backends:
                cscore = tinfo["scores"].get(cb)
                delta = tinfo["deltas_vs_oracle"].get(cb)
                ci = tinfo["bootstrap_ci_95"].get(cb)
                row.append(f"{cscore:.2f}" if cscore is not None else "-")
                row.append(f"{delta:+.3f}" if delta is not None else "-")
                if ci is not None:
                    row.append(f"[{ci['ci95_lo']:+.3f}, {ci['ci95_hi']:+.3f}]")
                else:
                    row.append("-")
            lines.append("| " + " | ".join(row) + " |")

        # Suite Mean row
        sm = mdata["suite_mean"]
        srow = ["Suite Mean", "All", "Unweighted", f"{sm[oracle_id]:.2f}" if oracle_id in sm else "-"]
        for cb in cand_backends:
            cmean = sm.get(cb)
            dmean = mdata["suite_mean_delta"].get(cb)
            srow.append(f"{cmean:.2f}" if cmean is not None else "-")
            srow.append(f"{dmean:+.3f}" if dmean is not None else "-")
            srow.append("-")
        lines.append("| " + " | ".join(srow) + " |")
        lines.append("")

        # Category Summary
        lines.append("#### Per-Category Summary")
        lines.append("")
        cat_hdr = ["Category", f"Oracle ({oracle_lbl})"]
        for cb in cand_backends:
            cb_lbl = _backend_display_label(cb)
            cat_hdr.extend([cb_lbl, f"Delta ({cb_lbl})"])
        lines.append("| " + " | ".join(cat_hdr) + " |")
        lines.append("| " + " | ".join([":---"] + ["---:"] * (len(cat_hdr) - 1)) + " |")
        for cat, cvals in mdata["category_summary"].items():
            ov = cvals.get(oracle_id)
            crow = [cat, f"{ov:.2f}" if ov is not None else "-"]
            for cb in cand_backends:
                cv = cvals.get(cb)
                dv = (cv - ov) if (cv is not None and ov is not None) else None
                crow.append(f"{cv:.2f}" if cv is not None else "-")
                crow.append(f"{dv:+.3f}" if dv is not None else "-")
            lines.append("| " + " | ".join(crow) + " |")
        lines.append("")

        if mdata["cosine_fidelity"]:
            lines.append(f"### Vector Cosine Similarity (vs. {oracle_lbl})")
            lines.append("")
            for cb, cdata in mdata["cosine_fidelity"].items():
                lines.append(f"#### Candidate: {_backend_display_label(cb)}")
                lines.append("")
                lines.append("| Task | N Unique | Mean | Std | p50 | p05 | p01 | p001 | Min | Raw Norm Max Err | NaN/Inf |")
                lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
                for tname in report["tasks"]:
                    g = cdata["per_task"].get(tname)
                    if not g or g.get("count", 0) == 0 or g.get("cosine_mean") is None:
                        continue
                    lines.append(
                        f"| `{tname}` | {g['count']:,} | {g['cosine_mean']:.6f} | {g['cosine_std']:.6f} | "
                        f"{g['cosine_p50']:.6f} | {g['cosine_p05']:.6f} | {g['cosine_p01']:.6f} | "
                        f"{g['cosine_p001']:.6f} | {g['cosine_min']:.6f} | {g['raw_norm_max_err']:.2e} | {g['non_finite_count']} |"
                    )
                ov = cdata.get("overall", {})
                if ov.get("count", 0) > 0 and ov.get("cosine_mean") is not None:
                    lines.append(
                        f"| Overall | {ov['count']:,} | {ov['cosine_mean']:.6f} | {ov['cosine_std']:.6f} | "
                        f"{ov['cosine_p50']:.6f} | {ov['cosine_p05']:.6f} | {ov['cosine_p01']:.6f} | "
                        f"{ov['cosine_p001']:.6f} | {ov['cosine_min']:.6f} | {ov['raw_norm_max_err']:.2e} | {ov['non_finite_count']} |"
                    )
                lines.append("")

        if mdata["cross_index_retrieval"]:
            lines.append(f"### Cross-Index Retrieval ({oracle_lbl} vs. Candidate)")
            lines.append("")
            lines.append("| Candidate | Retrieval Task | Self-Ret@1 (Cand -> Oracle) | Self-Ret@1 (Oracle -> Cand) | Asym nDCG@10 (Q=Cand, C=Oracle) | Delta vs. Sym Oracle |")
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: |")
            for cb, tasks_map in mdata["cross_index_retrieval"].items():
                cb_lbl = _backend_display_label(cb)
                for tname, rvals in tasks_map.items():
                    oscore = mdata["tasks"][tname]["scores"].get(oracle_id)
                    asym = rvals["asymmetric_q_cand_c_oracle_ndcg10"]
                    asym_delta = (asym - oscore) if oscore is not None else None
                    lines.append(
                        f"| {cb_lbl} | `{tname}` | {rvals['self_retrieval_at_1_cand_to_oracle_pct']:.2f}% | "
                        f"{rvals['self_retrieval_at_1_oracle_to_cand_pct']:.2f}% | {asym:.2f} | "
                        f"{asym_delta:+.3f} |" if asym_delta is not None else
                        f"| {cb_lbl} | `{tname}` | {rvals['self_retrieval_at_1_cand_to_oracle_pct']:.2f}% | "
                        f"{rvals['self_retrieval_at_1_oracle_to_cand_pct']:.2f}% | {asym:.2f} | - |"
                    )
            lines.append("")

        # Prompt audit
        if mdata.get("prompt_audit"):
            lines.append("### Verified Model-Card Prompt Mapping")
            lines.append("")
            lines.append("| Task | Prompt Type | Exact Prefix Applied |")
            lines.append("| :--- | :--- | :--- |")
            for tname, pmap in mdata["prompt_audit"].items():
                for ptype, prefix in pmap.items():
                    shown = f"`{prefix!r}`" if prefix else "(none / raw)"
                    lines.append(f"| `{tname}` | `{ptype}` | {shown} |")
            lines.append("")

    return "\n".join(lines)


def verify_and_list_tasks(
    task_names: list[str],
    models: list[str],
    models_manifest: dict[str, Any],
    models_dir: Path,
    verify: bool,
) -> None:
    """Print task metadata and verified prompt strings for `--list-tasks` / `--verify-tasks`."""
    print(f"mteb version: {mteb.__version__}")
    tasks = mteb.get_tasks(tasks=task_names)
    harrier_prompts = load_harrier_eval_prompts(models_dir, models_manifest["harrier"]) if "harrier" in models else None

    print(f"\nVerified {len(tasks)} MTEB task(s):")
    for t in tasks:
        md = t.metadata
        print(
            f"  - {md.name:24s} | category={md.type:18s} | main_score={md.main_score:16s} "
            f"| splits={md.eval_splits} | subsets={len(t.hf_subsets)}"
        )
        if verify:
            for mk in models:
                hp = harrier_prompts if mk == "harrier" else None
                for pt in (PromptType.query, PromptType.document, None):
                    if md.type in ("Retrieval", "Reranking") and pt is None:
                        continue
                    if md.type not in ("Retrieval", "Reranking") and pt is not None:
                        continue
                    instr = resolve_task_instruction(mk, md, pt, hp)
                    pref = format_prompt_prefix(mk, instr, pt)
                    pt_label = pt.value if pt else "none"
                    print(f"      [{mk:8s} | {pt_label:8s}] prefix={pref!r}")


def run_self_test() -> int:
    """Offline self-test verifying HTTP adapter vector parsing, cosine ddof=1 stats, and --no-markdown."""
    openai_body = json.dumps(
        {
            "data": [
                {"index": 1, "embedding": [0.0, 1.0, 0.0, 0.0]},
                {"index": 0, "embedding": [1.0, 0.0, 0.0, 0.0]},
            ]
        }
    ).encode("utf-8")
    v_oa = _extract_http_vectors(openai_body, "/v1/embeddings", 2, 4)
    assert v_oa.shape == (2, 4) and float(v_oa[0, 0]) == 1.0 and float(v_oa[1, 1]) == 1.0

    tei_body = json.dumps([[0.6, 0.8, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]).encode("utf-8")
    v_tei = _extract_http_vectors(tei_body, "/embed", 2, 4)
    assert v_tei.shape == (2, 4) and abs(float(v_tei[0, 1]) - 0.8) < 1e-6

    cos_arr = np.array([0.9990, 0.9995, 1.0000], dtype=np.float64)
    csum = summarize_cosines(cos_arr, 1.5e-5, 0)
    assert abs(csum["cosine_sd"] - float(np.std(cos_arr, ddof=1))) < 1e-12
    assert csum["max_unit_norm_error"] == 1.5e-5
    assert csum["nan_inf_count"] == 0

    cos_nan = np.array([0.9990, np.nan, 1.0000], dtype=np.float64)
    csum_nan = summarize_cosines(cos_nan, 1.5e-5, 1)
    assert csum_nan["count"] == 3 and csum_nan["non_finite_count"] == 1
    assert np.isfinite(csum_nan["cosine_mean"]) and abs(csum_nan["cosine_mean"] - 0.9995) < 1e-12

    task_names_11 = [
        ("SciFact", "Retrieval", "ndcg_at_10"),
        ("NFCorpus", "Retrieval", "ndcg_at_10"),
        ("ArguAna", "Retrieval", "ndcg_at_10"),
        ("CosQA", "Retrieval", "ndcg_at_10"),
        ("STSBenchmark", "STS", "cosine_spearman"),
        ("STS17", "STS", "cosine_spearman"),
        ("AskUbuntuDupQuestions", "Reranking", "map_at_1000"),
        ("Banking77Classification", "Classification", "accuracy"),
        ("BiorxivClusteringS2S.v2", "Clustering", "v_measure"),
        ("TwitterURLCorpus", "PairClassification", "max_ap"),
        ("BUCC.v2", "BitextMining", "f1"),
    ]
    sample_tasks = {
        tn: {
            "category": tc,
            "main_score_name": tm,
            "scores": {"pytorch_bf16": 75.0, "geru": 74.95},
            "deltas_vs_oracle": {"geru": -0.05},
            "bootstrap_ci_95": {"geru": {"ci95_lo": -0.1, "ci95_hi": 0.0}} if tc in ("Retrieval", "STS") else {},
        }
        for tn, tc, tm in task_names_11
    }
    sample_report = {
        "timestamp_utc": "2026-12-06 00:00 UTC",
        "os": "Linux 6.8 (x86_64)",
        "device": "torch=cpu, geru=cpu",
        "geru_version": "0.1.0",
        "mteb_version": "2.1.0",
        "suite": "mteb11",
        "tasks": [tn for tn, _, _ in task_names_11],
        "backends": ["pytorch_bf16", "geru"],
        "oracle_backend": "pytorch_bf16",
        "models": {
            "harrier": {
                "display_name": "Harrier-OSS-v1-0.6B",
                "repo_id": "microsoft/harrier-oss-v1-0.6b",
                "suite_mean": {"pytorch_bf16": 75.0, "geru": 74.95},
                "suite_mean_delta": {"geru": -0.05},
                "category_summary": {"Retrieval": {"pytorch_bf16": 75.0, "geru": 74.95}},
                "tasks": sample_tasks,
                "cosine_fidelity": {
                    "geru": {
                        "per_task": {
                            "SciFact": {
                                "count": 5000,
                                "cosine_mean": 0.9996,
                                "cosine_std": 0.0001,
                                "cosine_p50": 0.9996,
                                "cosine_p05": 0.9994,
                                "cosine_p01": 0.9992,
                                "cosine_p001": 0.9990,
                                "cosine_min": 0.9988,
                                "raw_norm_max_err": 1e-5,
                                "non_finite_count": 0,
                            }
                        },
                        "overall": {
                            "count": 5000,
                            "cosine_mean": 0.9996,
                            "cosine_std": 0.0001,
                            "cosine_p50": 0.9996,
                            "cosine_p05": 0.9994,
                            "cosine_p01": 0.9992,
                            "cosine_p001": 0.9990,
                            "cosine_min": 0.9988,
                            "raw_norm_max_err": 1e-5,
                            "non_finite_count": 0,
                        },
                    }
                },
                "cross_index_retrieval": {
                    "geru": {
                        "SciFact": {
                            "self_retrieval_at_1_cand_to_oracle_pct": 100.0,
                            "self_retrieval_at_1_oracle_to_cand_pct": 100.0,
                            "asymmetric_q_cand_c_oracle_ndcg10": 74.98,
                        }
                    }
                },
                "prompt_audit": {
                    "SciFact": {"query": "Instruct: ...\nQuery: ", "document": ""},
                },
            }
        },
    }
    md_out = render_markdown_report(sample_report)
    assert "\u2014" not in md_out and "\u2013" not in md_out, "MTEB report contains forbidden em/en-dash"
    assert "# GERu MTEB-11 Parity Report" in md_out
    assert "Headline Metric" not in md_out
    assert (
        "Custom unweighted 11-task subset across 7 MTEB categories (mixed task metrics; not a full MTEB leaderboard score)."
        in md_out
    )
    assert "(none / raw)" in md_out and "``" not in md_out
    assert "PyTorch BF16" in md_out and "GERu INT8" in md_out
    assert "- **GERu version:** `0.1.0`" in md_out
    assert "2026-12-06 00:00 UTC" in md_out
    assert "**Suite Mean**" not in md_out and "**Overall**" not in md_out and "**75.00**" not in md_out

    print("[MTEB-PARITY SELF-TEST PASS] Verified HTTP adapters, ddof=1 cosine stats, Markdown rendering, and schema fields.", flush=True)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Custom 11-task MTEB (MTEB-11) parity harness using the official Python mteb package.")
    parser.add_argument("--suite", choices=["mteb11"], default="mteb11")
    parser.add_argument("--tasks", default=None, help="Comma-separated MTEB task names (overrides --suite).")
    parser.add_argument("--smoke", action="store_true", help="Run 2-task smoke subset (STSBenchmark,Banking77Classification).")
    parser.add_argument("--list-tasks", action="store_true", help="List tasks and exit.")
    parser.add_argument("--verify-tasks", action="store_true", help="Verify tasks and prompt mappings via mteb.get_tasks and exit.")
    parser.add_argument("--models", default="harrier,qwen3_4b", help="Comma-separated model keys (e.g. harrier,qwen3_4b,qwen3_8b; default: harrier,qwen3_4b).")
    parser.add_argument(
        "--backends",
        default="pytorch_bf16,geru",
        help="Comma-separated backends (pytorch_bf16,pytorch_fp32,geru,llamacpp,llamacpp_q8_0,tei,tei_fp16,vllm,vllm_bf16,vllm_fp16,vllm_fp8).",
    )
    parser.add_argument("--torch-device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--torch-batch-size", type=int, default=16)
    parser.add_argument("--geru-device", choices=["auto", "cuda", "vulkan", "cpu"], default="auto")
    parser.add_argument("--geru-gpu-device", default=None, help="Explicit GPU device selector for GERu (--gpu-device).")
    parser.add_argument("--geru-strict-cuda", action="store_true")
    parser.add_argument("--geru-single-doc", action="store_true")
    parser.add_argument("--geru-batch-size", type=int, default=32)
    parser.add_argument("--geru-token-cap", type=int, default=1024)
    parser.add_argument("--geru-threads", type=int, default=8)
    parser.add_argument("--geru-lane", choices=["rowq8", "q8_0", "f16_native"], default="rowq8")
    parser.add_argument("--geru-bin", type=Path, default=None, help="Override path to geru-parity binary.")
    parser.add_argument("--exec-mode", choices=["auto", "native", "docker"], default="auto")
    parser.add_argument("--llamacpp-dir", type=Path, default=None)
    parser.add_argument("--tei-bin", type=Path, default=None)
    parser.add_argument("--tei-image", default=None)
    parser.add_argument("--vllm-python", type=Path, default=None)
    parser.add_argument("--vllm-image", default=None)
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--http-batch-size", type=int, default=16)
    parser.add_argument("--mteb-max-model-len", type=int, default=8192)
    parser.add_argument("--max-seq-len", default="none", help="Optional integer token cap or 'none' (default: none).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BENCHMARKS_DIR / "logs" / "mteb_parity",
        help="Output directory for caches, predictions, and reports.",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional explicit output JSON path.")
    parser.add_argument(
        "--no-markdown",
        "--json-only",
        dest="no_markdown",
        action="store_true",
        help="Write structured JSON and logs only (do not write mteb_parity_report.md).",
    )
    parser.add_argument("--force", action="store_true", help="Ignore cached vectors/MTEB results and recompute.")
    parser.add_argument("--self-test", action="store_true", help="Run offline self-test and exit 0.")
    args = parser.parse_args()

    if args.self_test:
        raise SystemExit(run_self_test())

    task_names = parse_task_list(args)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    valid_backends = {
        "pytorch_bf16",
        "pytorch_fp32",
        "geru",
        "llamacpp",
        "llamacpp_q8_0",
        "tei",
        "tei_fp16",
        "vllm",
        "vllm_bf16",
        "vllm_fp16",
        "vllm_fp8",
    }
    for b in backends:
        if b not in valid_backends:
            raise ValueError(f"Unsupported backend '{b}'; expected one of {sorted(valid_backends)}")

    max_seq_len: int | None = None
    if str(args.max_seq_len).strip().lower() not in ("", "none", "null"):
        max_seq_len = int(args.max_seq_len)
        if max_seq_len <= 0:
            raise ValueError("--max-seq-len must be positive or 'none'.")

    models_manifest = load_manifest()["models"]
    for mk in models:
        if mk not in models_manifest:
            raise ValueError(f"Unknown model key '{mk}'; expected one of {sorted(models_manifest.keys())}")

    models_dir = resolve_models_dir()
    if args.list_tasks or args.verify_tasks:
        verify_and_list_tasks(task_names, models, models_manifest, models_dir, verify=args.verify_tasks)
        return

    oracle_backend = "pytorch_bf16" if "pytorch_bf16" in backends else ("pytorch_fp32" if "pytorch_fp32" in backends else backends[0])
    output_dir: Path = args.output_dir
    cache_root = output_dir / "cache"
    mteb_cache_dir = output_dir / "mteb_results_cache"
    pred_root = output_dir / "predictions"
    output_dir.mkdir(parents=True, exist_ok=True)
    geru_bin = args.geru_bin if args.geru_bin is not None else release_bin("geru-parity")

    tasks = list(mteb.get_tasks(tasks=task_names))
    tasks_by_name = {t.metadata.name: t for t in tasks}
    mteb_cache = ResultCache(cache_path=mteb_cache_dir)
    overwrite_strategy = "always" if args.force else "only-missing"

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "device": f"torch={args.torch_device}, geru={args.geru_device}",
        "geru_version": detect_geru_version(geru_bin_dir=geru_bin.parent),
        "mteb_version": mteb.__version__,
        "suite": "custom" if args.tasks else ("smoke" if args.smoke else args.suite),
        "tasks": [t.metadata.name for t in tasks],
        "backends": backends,
        "oracle_backend": oracle_backend,
        "max_seq_len": max_seq_len,
        "models": {},
    }

    for mk in models:
        spec = models_manifest[mk]
        dim = int(spec["hidden_size"])
        hf_dir = resolve_hf_model_dir(spec["hf_subdir"], models_dir=models_dir)
        harrier_prompts = load_harrier_eval_prompts(models_dir, spec) if mk == "harrier" else None

        scores_by_task: dict[str, dict[str, float]] = {t.metadata.name: {} for t in tasks}
        prompt_audit: dict[str, dict[str, str]] = {}
        backend_status: dict[str, str] = {}

        for backend in backends:
            print(f"\n=== Evaluating {mk} [{backend}] on {len(tasks)} MTEB tasks ===", flush=True)
            runner: PyTorchBackendRunner | GeruBackendRunner | HttpBackendRunner | None = None
            pred_folder = pred_root / mk / backend
            # Instantiate fresh task objects per (model, backend) so mutable task.rng_state
            # (e.g. BiorxivClusteringS2S.v2 subsampling) resets to canonical seed=42 identically.
            eval_tasks = list(mteb.get_tasks(tasks=task_names))
            try:
                if backend in ("pytorch_bf16", "pytorch_fp32"):
                    dtype = torch.bfloat16 if backend == "pytorch_bf16" else torch.float32
                    tdev = select_torch_device(args.torch_device, mk)
                    runner = PyTorchBackendRunner(
                        hf_dir=hf_dir,
                        dtype=dtype,
                        device=tdev,
                        batch_size=args.torch_batch_size,
                        max_seq_len=max_seq_len,
                    )
                elif backend == "geru":
                    geru_model_path = resolve_geru_model_path(spec, models_dir, args.geru_lane)
                    runner = GeruBackendRunner(
                        GeruCliConfig(
                            geru_bin=geru_bin,
                            model_path=geru_model_path,
                            dim=dim,
                            lane=args.geru_lane,
                            threads=args.geru_threads,
                            device=args.geru_device,
                            gpu_device=args.geru_gpu_device,
                            strict_cuda=args.geru_strict_cuda,
                            single_doc=args.geru_single_doc,
                            batch_size=args.geru_batch_size,
                            token_cap=args.geru_token_cap,
                            max_seq_len=max_seq_len,
                        )
                    )
                else:
                    runner = _build_http_backend_runner(
                        backend_id=backend,
                        model_meta=spec,
                        models_dir=models_dir,
                        args=args,
                        output_dir=output_dir,
                    )

                encoder = ParityMtebEncoder(
                    model_key=mk,
                    repo_id=spec["repo_id"],
                    backend=backend,
                    dim=dim,
                    runner=runner,
                    cache_root=cache_root,
                    harrier_prompts=harrier_prompts,
                    force=args.force,
                )
                failed_tasks: dict[str, str] = {}
                for single_task in eval_tasks:
                    st_name = single_task.metadata.name
                    try:
                        model_res = mteb.evaluate(
                            encoder,
                            [single_task],
                            cache=mteb_cache,
                            overwrite_strategy=overwrite_strategy,
                            prediction_folder=pred_folder,
                            show_progress_bar=True,
                        )
                        for tres in model_res.task_results:
                            sc_val = float(tres.get_score()) * 100.0
                            if not np.isfinite(sc_val):
                                raise ValueError(f"Non-finite MTEB score for {tres.task_name}")
                            scores_by_task[tres.task_name][backend] = sc_val
                    except ValueError as exc:
                        err_s = f"ERROR: {str(exc)[:180]}"
                        failed_tasks[st_name] = err_s
                        print(f"[MTEB-PARITY WARN] {mk} [{backend}] {st_name} -> {err_s}", flush=True)
                for tname, pmap in encoder.prompt_audit.items():
                    prompt_audit.setdefault(tname, {}).update(pmap)
                backend_status[backend] = (
                    "OK"
                    if not failed_tasks
                    else "PARTIAL_ERROR: " + "; ".join(f"{k}: {v}" for k, v in failed_tasks.items())
                )
            except (MemoryError, RuntimeError, FileNotFoundError) as exc:
                msg = str(exc)
                if "out of memory" in msg.lower() or "outofmemory" in msg.lower() or isinstance(exc, MemoryError):
                    backend_status[backend] = "OOM"
                else:
                    backend_status[backend] = f"ERROR: {msg[:200]}"
                print(f"[MTEB-PARITY WARN] {mk} [{backend}] -> {backend_status[backend]}", flush=True)
            finally:
                if isinstance(runner, (PyTorchBackendRunner, HttpBackendRunner)):
                    runner.close()

        # Ensure prompt_audit is populated for every evaluated task even if served from cache
        for t in tasks:
            tname = t.metadata.name
            if tname not in prompt_audit:
                ptypes = (PromptType.query, PromptType.document) if t.metadata.type in ("Retrieval", "Reranking") else (None,)
                pmap: dict[str, str] = {}
                for pt in ptypes:
                    instr = resolve_task_instruction(mk, t.metadata, pt, harrier_prompts)
                    pref = format_prompt_prefix(mk, instr, pt)
                    pmap[pt.value if pt is not None else "none"] = pref
                prompt_audit[tname] = pmap

        # Post-evaluation MTEB scores, cosine fidelity, and cross-index retrieval
        cand_backends = [b for b in backends if b != oracle_backend]
        tasks_out: dict[str, Any] = {}
        total_n_unique = 0
        for t in tasks:
            tname = t.metadata.name
            oc_task = load_cached_task_vectors(cache_root, mk, oracle_backend, tname, dim)
            task_n_unique = len(oc_task[0]) if oc_task is not None else 0
            total_n_unique += task_n_unique
            oscore = scores_by_task[tname].get(oracle_backend)
            deltas: dict[str, float] = {}
            boot_cis: dict[str, Any] = {}
            for cb in cand_backends:
                cscore = scores_by_task[tname].get(cb)
                if oscore is not None and cscore is not None:
                    deltas[cb] = cscore - oscore
                opred_path = pred_root / mk / oracle_backend / t.prediction_file_name
                cpred_path = pred_root / mk / cb / t.prediction_file_name
                if t.metadata.type == "STS":
                    ci = compute_sts_bootstrap_ci(t, opred_path, cpred_path)
                    if ci is not None:
                        boot_cis[cb] = ci
                elif t.metadata.type == "Retrieval":
                    ci = compute_retrieval_bootstrap_ci(t, opred_path, cpred_path)
                    if ci is not None:
                        boot_cis[cb] = ci

            tasks_out[tname] = {
                "category": t.metadata.type,
                "main_score_name": t.metadata.main_score,
                "task_n_unique": task_n_unique,
                "scores": scores_by_task[tname],
                "deltas_vs_oracle": deltas,
                "bootstrap_ci_95": boot_cis,
            }

        suite_mean: dict[str, float] = {}
        for b in backends:
            vals = [scores_by_task[t.metadata.name][b] for t in tasks if b in scores_by_task[t.metadata.name]]
            if len(vals) == len(tasks) and vals:
                suite_mean[b] = float(np.mean(vals))
        suite_mean_delta = {
            cb: suite_mean[cb] - suite_mean[oracle_backend]
            for cb in cand_backends
            if cb in suite_mean and oracle_backend in suite_mean
        }

        category_summary: dict[str, dict[str, float]] = {}
        categories_seen = []
        for t in tasks:
            if t.metadata.type not in categories_seen:
                categories_seen.append(t.metadata.type)
        for cat in categories_seen:
            cat_tasks = [t.metadata.name for t in tasks if t.metadata.type == cat]
            category_summary[cat] = {}
            for b in backends:
                vals = [scores_by_task[tn][b] for tn in cat_tasks if b in scores_by_task[tn]]
                if len(vals) == len(cat_tasks) and vals:
                    category_summary[cat][b] = float(np.mean(vals))

        # Vector-Space Cosine Fidelity vs oracle_backend
        cosine_fidelity: dict[str, Any] = {}
        for cb in cand_backends:
            per_task_fid: dict[str, Any] = {}
            all_cos: list[np.ndarray] = []
            max_raw_err = 0.0
            total_non_finite = 0
            for t in tasks:
                tname = t.metadata.name
                oc = load_cached_task_vectors(cache_root, mk, oracle_backend, tname, dim)
                cc = load_cached_task_vectors(cache_root, mk, cb, tname, dim)
                if oc is None or cc is None:
                    continue
                o_map, o_embs, _ = oc
                c_map, c_embs, c_stats = cc
                common_texts = [txt for txt in o_map.keys() if txt in c_map]
                if not common_texts:
                    continue
                o_idx = [o_map[txt] for txt in common_texts]
                c_idx = [c_map[txt] for txt in common_texts]
                cos = np.sum(o_embs[o_idx] * c_embs[c_idx], axis=1)
                raw_err = float(c_stats.get("raw_norm_err", 0.0))
                non_fin = int(c_stats.get("non_finite_count", 0))
                per_task_fid[tname] = summarize_cosines(cos, raw_err, non_fin)
                all_cos.append(cos)
                max_raw_err = max(max_raw_err, raw_err)
                total_non_finite += non_fin

            overall_fid = (
                summarize_cosines(np.concatenate(all_cos), max_raw_err, total_non_finite)
                if all_cos
                else {"count": 0}
            )
            cosine_fidelity[cb] = {
                "per_task": per_task_fid,
                "overall": overall_fid,
            }

        # Cross-Index Retrieval
        cross_index_retrieval: dict[str, dict[str, Any]] = {}
        retrieval_tasks = [t for t in tasks if t.metadata.type == "Retrieval"]
        if retrieval_tasks:
            for cb in cand_backends:
                cb_map: dict[str, Any] = {}
                for t in retrieval_tasks:
                    cir = compute_cross_index_retrieval(
                        t,
                        mk,
                        dim,
                        cache_root,
                        oracle_backend,
                        cb,
                        harrier_prompts,
                    )
                    if cir is not None:
                        sym_score = scores_by_task[t.metadata.name].get(oracle_backend)
                        asym_score = cir.get("asymmetric_q_cand_c_oracle_ndcg10")
                        cir["symmetric_oracle_ndcg10"] = sym_score
                        cir["asymmetric_delta_vs_symmetric"] = (
                            (asym_score - sym_score)
                            if (asym_score is not None and sym_score is not None)
                            else None
                        )
                        cb_map[t.metadata.name] = cir
                if cb_map:
                    cross_index_retrieval[cb] = cb_map

        report["models"][mk] = {
            "display_name": spec["display_name"],
            "repo_id": spec["repo_id"],
            "dim": dim,
            "total_n_unique": total_n_unique,
            "backend_status": backend_status,
            "tasks": tasks_out,
            "suite_mean": suite_mean,
            "suite_mean_delta": suite_mean_delta,
            "category_summary": category_summary,
            "cosine_fidelity": cosine_fidelity,
            "cross_index_retrieval": cross_index_retrieval,
            "prompt_audit": prompt_audit,
        }

    clean_report = scrub_payload(report)
    json_path = args.json_out if args.json_out is not None else (output_dir / "mteb_parity_report.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(clean_report, indent=2, allow_nan=False), encoding="utf-8")
    if args.no_markdown:
        print(f"\n[MTEB-PARITY] Wrote {display_repo_relative(json_path)} (--no-markdown)", flush=True)
    else:
        md_path = output_dir / "mteb_parity_report.md"
        md_text = scrub_text(render_markdown_report(clean_report))
        md_path.write_text(md_text, encoding="utf-8")
        print(f"\n[MTEB-PARITY] Wrote {display_repo_relative(md_path)} and {display_repo_relative(json_path)}", flush=True)


if __name__ == "__main__":
    main()
