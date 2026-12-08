"""Build the deterministic 5-pillar benchmark corpus (`suite_spec.json`) for Golden Oracle verification.

Covers:
1. Upstream README sanity anchors (2x2 query-doc matrix per model)
2. Pillar 1: Tokenizer edge-case & adversarial stress probes (36 items across 6 categories)
3. Pillar 2: Stratified length (8-32, 64-128, 256-512 tokens) x 5 domains (45 items)
4. Pillar 3: MTEB `mteb/stsbenchmark-sts` (`test` split, 90 stratified pairs across 5 quintiles)
5. Pillar 4: BEIR `mteb/scifact` (`test` split, 40 queries + 140 <=512t corpus docs)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from tokenizers import Tokenizer

from common import (
    load_manifest,
    resolve_datasets_dir,
    resolve_hf_model_dir,
    resolve_models_dir,
    resolve_oracle_dir,
)
from prepare_datasets import ensure_datasets

SEED = 20261111


def ensure_raw_datasets(data_dir: Path) -> Path:
    """Download and SHA-256 verify MTEB STSBenchmark and BEIR SciFact JSONL splits."""
    return ensure_datasets(data_dir=data_dir)


def load_jsonl(path: Path) -> list[dict]:
    items: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def build_edge_cases() -> list[dict]:
    """Return 36 curated tokenizer edge cases across 6 adversarial categories."""
    cases = [
        ("ascii_contractions_nums", "ec_01", "Don't say we're done; they've said it'll work and I'm sure he'd agree."),
        ("ascii_contractions_nums", "ec_02", "UPPERCASE CONTRACTIONS: IT'S, WE'RE, THEY'VE, WON'T, SHOULDN'T'VE!"),
        ("ascii_contractions_nums", "ec_03", "Curly apostrophes: John\u2019s model achieved 99.984% cosine parity in 2026."),
        ("ascii_contractions_nums", "ec_04", "Pi = 3.14159265358979323846, Avogadro = 6.02214076e23, int64_max = 9223372036854775807."),
        ("ascii_contractions_nums", "ec_05", "Release v2.14.0-rc3+build.20261110 fixes CVE-2026-40960 on x86_64-pc-windows-msvc."),
        ("ascii_contractions_nums", "ec_06", "Single character and short tokens: a I 0 9 ? ! ~"),
        ("punct_prefix_regex", "ec_07", "/usr/local/bin/geru-parity --model ./models/Qwen3-Embedding-4B.geru --threads 8"),
        ("punct_prefix_regex", "ec_08", "State-of-the-art pre-tokenization handles multi-hyphenated cross-encoder pipelines."),
        ("punct_prefix_regex", "ec_09", "\"Quoted\" (parenthesized) [bracketed] {braced} <angled> 'single-quoted' identifiers."),
        ("punct_prefix_regex", "ec_10", "snake_case_identifier camelCaseIdentifier PascalCaseStruct SCREAMING_SNAKE_CONST_V2"),
        ("punct_prefix_regex", "ec_11", "Contact @research_team via #vector-search or export $GERU_ROWQ8=1 & %USERPROFILE%\\models."),
        ("punct_prefix_regex", "ec_12", "Ellipsis...and--double-dash---em-dash\u2014attached directly to words!Right?Yes;Indeed:True."),
        ("multilingual_scripts", "ec_13", "向量检索与语义嵌入模型在低内存CPU设备上的零拷贝高吞吐推理优化。"),
        ("multilingual_scripts", "ec_14", "大規模言語モデルの埋め込み表現（Embedding）における量子化誤差の厳密な統計評価。"),
        ("multilingual_scripts", "ec_15", "고성능 CPU 벡터 검색 엔진을 위한 AVX-512 VNNI 행렬 곱셈 커널 최적화 연구."),
        ("multilingual_scripts", "ec_16", "تُستخدم نماذج التضمين الدلالي لاسترجاع المعلومات الدقيقة عبر اللغات المتعددة بكفاءة عالية."),
        ("multilingual_scripts", "ec_17", "उच्च-आयामी सदिश खोज और भाषा मॉडल के संख्यात्मक सटीकता का मूल्यांकन।"),
        ("multilingual_scripts", "ec_18", "Tiếng Việt có dấu thanh phức tạp; русский язык и греческий αβγδεζ; Straße München Größe."),
        ("emoji_zwj_unicode", "ec_19", "Rocket science 🚀🔥🧠 meets fast CPU vector search ⚡🦀💯!"),
        ("emoji_zwj_unicode", "ec_20", "Complex ZWJ clusters: woman technologist 👩\u200d💻, family 👨‍👩‍👧‍👦, rainbow flag 🏳️\u200d🌈, keycap 1️⃣."),
        ("emoji_zwj_unicode", "ec_21", "NFC caf\u00e9 na\u00efve r\u00e9sum\u00e9 versus NFD cafe\u0301 nai\u0308ve re\u0301sume\u0301 normalization."),
        ("emoji_zwj_unicode", "ec_22", "Fullwidth CJK ASCII: Ｈｅｌｌｏ　Ｗｏｒｌｄ　１２３４５　［ＧＥＲｕ］！"),
        ("emoji_zwj_unicode", "ec_23", "Mathematical Unicode symbols: ∀x ∈ ℝⁿ, ‖x̂ − x‖₂ ≤ ε · √d, 𝕏 ⊗ 𝕐 → ℤ."),
        ("emoji_zwj_unicode", "ec_24", "Zero-width non-joiner a\u200cb, soft hyphen pre\u00adfix, non-breaking space foo\u00a0bar."),
        ("code_json_latex", "ec_25", "pub unsafe fn dot_vnni(a: *const u8, b: *const i8, n: usize) -> i32 { core::arch::x86_64::_mm512_dpbusd_epi32(z, x, y) }"),
        ("code_json_latex", "ec_26", "{\"id\": \"doc_42\", \"scores\": [0.9994, -0.0312, 1.0e-6], \"meta\": {\"valid\": true, \"tag\": null}}"),
        ("code_json_latex", "ec_27", "$$\\text{nDCG}_k = \\frac{1}{\\text{IDCG}_k} \\sum_{i=1}^{k} \\frac{2^{\\text{rel}_i} - 1}{\\log_2(i + 1)}$$"),
        ("code_json_latex", "ec_28", "SELECT d.doc_id, 1 - (d.emb <=> $1::vector(1024)) AS cos_sim FROM docs d ORDER BY d.emb <=> $1 LIMIT 10;"),
        ("code_json_latex", "ec_29", "def last_token_pool(h: Tensor, m: Tensor) -> Tensor:\n    idx = m.sum(dim=1) - 1\n    return F.normalize(h[torch.arange(h.size(0)), idx], p=2, dim=-1)"),
        ("code_json_latex", "ec_30", "| Runtime | Precision | Cosine |\n|:---|:---:|---:|\n| HF Safetensors | BF16 | 1.0000 |\n| GERu | Rowq8 | 0.9994 |"),
        ("whitespace_special", "ec_31", "   Leading triple space and trailing quadruple space    "),
        ("whitespace_special", "ec_32", "Multiple    internal     spaces\tand\t\ttabs\r\nwith CRLF\n\nand blank lines."),
        ("whitespace_special", "ec_33", "Literal special lookalike: <|im_start|>user\nHello<|im_end|> and <|object_ref_start|>ref<|object_ref_end|>."),
        ("whitespace_special", "ec_34", "Pseudo-tags that are NOT special: <custom_tag>, <|not_a_token|>, [CLS], [SEP], <s>, </s>, <0x41>."),
        ("whitespace_special", "ec_35", "Qwen reasoning & tool tokens in raw text: <think>internal chain</think> <tool_call>{\"name\":\"search\"}</tool_call>"),
        ("whitespace_special", "ec_36", "Embedded <|endoftext|> inside middle of a sentence before final token"),
    ]
    return [{"id": cid, "category": cat, "text": txt} for (cat, cid, txt) in cases]


def calibrate_to_band(tk: Tokenizer, base_text: str, min_tok: int, max_tok: int, pad_unit: str) -> str:
    """Ensure `base_text` tokenizes within `[min_tok, max_tok]` under `add_special_tokens=True`."""
    text = base_text.strip()
    ids = tk.encode(text, add_special_tokens=True).ids
    while len(ids) < min_tok:
        text = f"{text} {pad_unit}"
        ids = tk.encode(text, add_special_tokens=True).ids
    if len(ids) > max_tok:
        words = text.split(" ")
        if len(words) > 4:
            while len(ids) > max_tok and len(words) > 1:
                words.pop()
                text = " ".join(words)
                ids = tk.encode(text, add_special_tokens=True).ids
        while len(ids) > max_tok and len(text) > 4:
            text = text[:-4].rstrip()
            ids = tk.encode(text, add_special_tokens=True).ids
    assert min_tok <= len(ids) <= max_tok, f"Failed band [{min_tok}, {max_tok}]: got {len(ids)}"
    return text


def build_stratified_length_domain(tk: Tokenizer, scifact_corpus: list[dict]) -> list[dict]:
    """Generate 45 items = 3 length strata (8-32, 64-128, 256-512) x 5 domains x 3 items."""
    raw_seeds = {
        "natural_language": {
            "short": [
                "Dense vector representations map semantically equivalent phrases to nearby points on the unit hypersphere.",
                "Modern information retrieval combines lexical BM25 scoring with neural bi-encoder passage embeddings.",
                "Consumers expect instant local search across tens of thousands of personal notes without cloud latency.",
            ],
            "medium": [
                (
                    "Semantic search engines index documents by projecting text passages through a pretrained transformer "
                    "backbone and applying last-token or mean pooling followed by L2 normalization. At query time, an "
                    "asymmetric task instruction guides the query encoder toward passages that directly answer the user "
                    "information need, outperforming keyword matching whenever terminology differs between query and source."
                ),
                (
                    "Memory-mapped weight containers allow desktop applications to cold-start multi-billion-parameter "
                    "models in milliseconds by delegating page residency to the operating system virtual memory manager. "
                    "Instead of deserializing heap buffers on startup, aligned weight panels are read directly by SIMD "
                    "execution units across physical CPU cores."
                ),
                (
                    "Evaluating embedding runtime fidelity requires more than checking a single toy prompt. Quantization "
                    "noise, activation clipping, rotary position trigonometry, and subword pre-tokenization rules can "
                    "interact across sequence lengths, making stratified statistical benchmarking essential before "
                    "shipping a custom inference kernel to production."
                ),
            ],
            "long": [
                (
                    "Over the past decade, information retrieval has transitioned from sparse bag-of-words term weighting "
                    "schemes toward dense neural representations learned via contrastive noise-contrastive estimation over "
                    "billions of query-passage pairs. Early dual-encoder architectures relied on bidirectional BERT encoders "
                    "with 512-token context bands and mean pooling over output hidden states. More recently, decoder-only "
                    "foundation models adapted with causal attention, grouped-query attention, rotary position embeddings, "
                    "and last-token EOS pooling have set new state-of-the-art records across multilingual MTEB and BEIR "
                    "benchmarks. Because causal self-attention routes full sequence context into the final end-of-text "
                    "token representation, inference runtimes built specifically for embedding extraction can slice the "
                    "final transformer layer to project only that terminal token through the attention output and SwiGLU "
                    "feed-forward matrices. Combined with symmetric 8-bit block quantization and Matryoshka representation "
                    "learning, this architectural specialization enables laptop processors to index rich knowledge bases "
                    "locally while preserving human-level semantic ranking accuracy across diverse domains and languages. "
                    "Additional empirical validation across retrieval corpora confirms that sub-milliradian angular drift "
                    "in high-dimensional unit vectors leaves top-k nearest-neighbor recall virtually indistinguishable from "
                    "unquantized floating-point reference execution on datacenter accelerators."
                ),
                (
                    "Distributed storage engines and local desktop knowledge managers face fundamentally different systems "
                    "constraints when integrating neural search. In a multi-tenant cloud cluster, high-bandwidth HBM memory "
                    "and large dynamic request batches amortize weight movement across hundreds of concurrent queries per "
                    "millisecond. On a thin-and-light consumer laptop equipped with sixteen gigabytes of shared LPDDR5x "
                    "memory, however, loading an eight-gigabyte sixteen-bit model alongside a browser, compiler toolchain, "
                    "and operating system cache risks exhausting physical RAM and triggering severe pagefile thrashing. "
                    "To eliminate this bottleneck without sacrificing retrieval precision to aggressive four-bit weight "
                    "quantization, modern CPU runtimes pack weights into cacheline-aligned eight-bit panels and fuse "
                    "normalization, activation quantization, and matrix multiplication inside L1 data cache tiles. "
                    "Furthermore, bounding peak resident working set size via rolling layer residency caps allows large "
                    "embedding backbones to run comfortably within tight memory budgets while maintaining deterministic "
                    "latency, reproducible numerical outputs, and clean coexistence with interactive foreground apps. "
                    "Careful thread affinity pinning onto physical processor cores avoids simultaneous multithreading "
                    "contention over shared vector execution pipelines and level-two cache bandwidth."
                ),
                (
                    "Benchmarking methodology plays a decisive role in distinguishing genuine algorithmic progress from "
                    "measurement artifacts in systems machine learning. Wall-clock latency on modern mobile and desktop "
                    "processors fluctuates with dynamic boost clocks, package power limits, ambient thermal dissipation, "
                    "and background operating system interrupts. Similarly, accuracy claims based solely on synthetic "
                    "micro-prompts can mask systematic failures on real-world punctuation, Unicode scripts, long context "
                    "positions, or domain-specific technical jargon. Industry-standard parity verification therefore pairs "
                    "controlled token-ID-locked numerical oracle comparisons against upstream Safetensors weights with "
                    "end-to-end human-annotated semantic textual similarity datasets and ground-truth information retrieval "
                    "relevance judgments. Reporting full empirical distributions—including mean, standard deviation, median, "
                    "tail percentiles, worst-case minimum cosine similarity, Spearman rank correlation deltas, and top-k "
                    "nearest-neighbor overlap—gives practitioners transparent, reproducible evidence of whether an optimized "
                    "runtime is truly drop-in compatible with the upstream model creator's reference implementation. "
                    "Persisting cryptographic hashes of both upstream weights and golden reference vectors guarantees "
                    "long-term auditability across compiler upgrades and hardware generations."
                ),
            ],
        },
        "source_code": {
            "short": [
                "pub fn l2_normalize(v: &mut [f32]) { let inv = 1.0 / v.iter().map(|x| x * x).sum::<f32>().sqrt(); v.iter_mut().for_each(|x| *x *= inv); }",
                "SELECT doc_id, title FROM scifact_corpus WHERE token_count BETWEEN 64 AND 512 ORDER BY doc_id ASC LIMIT 50;",
                "const cosine = (a: Float32Array, b: Float32Array): number => a.reduce((s, x, i) => s + x * b[i], 0.0);",
            ],
            "medium": [
                (
                    "pub fn rmsnorm_f32(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {\n"
                    "    assert_eq!(x.len(), weight.len());\n"
                    "    assert_eq!(x.len(), out.len());\n"
                    "    let mean_sq = x.iter().fold(0.0f32, |acc, &v| acc + v * v) / (x.len() as f32);\n"
                    "    let scale = 1.0f32 / (mean_sq + eps).sqrt();\n"
                    "    for ((o, &val), &w) in out.iter_mut().zip(x.iter()).zip(weight.iter()) {\n"
                    "        *o = val * scale * w;\n"
                    "    }\n"
                    "}"
                ),
                (
                    "def compute_ndcg_at_k(ranked_doc_ids: list[str], qrels: dict[str, int], k: int = 10) -> float:\n"
                    "    dcg = 0.0\n"
                    "    for rank_idx, doc_id in enumerate(ranked_doc_ids[:k]):\n"
                    "        rel = qrels.get(doc_id, 0)\n"
                    "        if rel > 0:\n"
                    "            dcg += (2**rel - 1) / math.log2(rank_idx + 2)\n"
                    "    ideal_rels = sorted(qrels.values(), reverse=True)[:k]\n"
                    "    idcg = sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(ideal_rels) if r > 0)\n"
                    "    return dcg / idcg if idcg > 0.0 else 0.0"
                ),
                (
                    "export async function queryVectorIndex(endpoint: string, query: string, topK = 10): Promise<SearchHit[]> {\n"
                    "  const resp = await fetch(`${endpoint}/v1/search`, {\n"
                    "    method: 'POST',\n"
                    "    headers: { 'Content-Type': 'application/json' },\n"
                    "    body: JSON.stringify({ query, top_k: topK, normalize: true }),\n"
                    "  });\n"
                    "  if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);\n"
                    "  return (await resp.json()).hits as SearchHit[];\n"
                    "}"
                ),
            ],
            "long": [
                (
                    "use std::cmp::Ordering;\n"
                    "use std::collections::BinaryHeap;\n\n"
                    "#[derive(Debug, Clone, Copy, PartialEq)]\n"
                    "pub struct ScoredNeighbor {\n"
                    "    pub doc_idx: usize,\n"
                    "    pub score: f32,\n"
                    "}\n\n"
                    "impl Eq for ScoredNeighbor {}\n\n"
                    "impl Ord for ScoredNeighbor {\n"
                    "    fn cmp(&self, other: &Self) -> Ordering {\n"
                    "        other.score.total_cmp(&self.score).then_with(|| self.doc_idx.cmp(&other.doc_idx))\n"
                    "    }\n"
                    "}\n\n"
                    "impl PartialOrd for ScoredNeighbor {\n"
                    "    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {\n"
                    "        Some(self.cmp(other))\n"
                    "    }\n"
                    "}\n\n"
                    "pub fn exact_topk_cosine(query: &[f32], corpus: &[f32], dim: usize, k: usize) -> Vec<ScoredNeighbor> {\n"
                    "    assert_eq!(query.len(), dim);\n"
                    "    assert_eq!(corpus.len() % dim, 0);\n"
                    "    let n_docs = corpus.len() / dim;\n"
                    "    let mut heap: BinaryHeap<ScoredNeighbor> = BinaryHeap::with_capacity(k + 1);\n"
                    "    for doc_idx in 0..n_docs {\n"
                    "        let row = &corpus[doc_idx * dim..(doc_idx + 1) * dim];\n"
                    "        let mut dot = 0.0f32;\n"
                    "        for i in 0..dim {\n"
                    "            dot = row[i].mul_add(query[i], dot);\n"
                    "        }\n"
                    "        if heap.len() < k {\n"
                    "            heap.push(ScoredNeighbor { doc_idx, score: dot });\n"
                    "        } else if let Some(&worst) = heap.peek() {\n"
                    "            if dot > worst.score {\n"
                    "                heap.pop();\n"
                    "                heap.push(ScoredNeighbor { doc_idx, score: dot });\n"
                    "            }\n"
                    "        }\n"
                    "    }\n"
                    "    let mut out: Vec<ScoredNeighbor> = heap.into_vec();\n"
                    "    out.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.doc_idx.cmp(&b.doc_idx)));\n"
                    "    out\n"
                    "}"
                ),
                (
                    "import hashlib\n"
                    "import json\n"
                    "from pathlib import Path\n"
                    "import numpy as np\n"
                    "import torch\n"
                    "import torch.nn.functional as F\n\n"
                    "class GoldenOracleVerifier:\n"
                    "    def __init__(self, oracle_dir: Path, dim: int) -> None:\n"
                    "        self.oracle_dir = oracle_dir\n"
                    "        self.dim = dim\n"
                    "        manifest_path = oracle_dir / 'manifest.json'\n"
                    "        with open(manifest_path, 'r', encoding='utf-8') as f:\n"
                    "            self.manifest = json.load(f)\n"
                    "        emb_path = oracle_dir / self.manifest['primary_oracle_file']\n"
                    "        actual_sha = hashlib.sha256(emb_path.read_bytes()).hexdigest()\n"
                    "        if actual_sha != self.manifest['primary_oracle_sha256']:\n"
                    "            raise ValueError(f'Checksum mismatch: {actual_sha}')\n"
                    "        raw = np.fromfile(emb_path, dtype=np.float32)\n"
                    "        self.ref_embeddings = raw.reshape(-1, dim)\n\n"
                    "    def evaluate_candidate(self, candidate: np.ndarray) -> dict[str, float]:\n"
                    "        if candidate.shape != self.ref_embeddings.shape:\n"
                    "            raise ValueError(f'Shape mismatch: {candidate.shape} vs {self.ref_embeddings.shape}')\n"
                    "        ref_norm = self.ref_embeddings / np.linalg.norm(self.ref_embeddings, axis=1, keepdims=True)\n"
                    "        cand_norm = candidate / np.linalg.norm(candidate, axis=1, keepdims=True)\n"
                    "        cos = np.sum(ref_norm * cand_norm, axis=1)\n"
                    "        clipped = np.clip(cos, -1.0, 1.0)\n"
                    "        angles_deg = np.degrees(np.arccos(clipped))\n"
                    "        l2_dist = np.linalg.norm(ref_norm - cand_norm, axis=1)\n"
                    "        max_abs = np.max(np.abs(ref_norm - cand_norm), axis=1)\n"
                    "        return {\n"
                    "            'cos_mean': float(np.mean(cos)),\n"
                    "            'cos_p01': float(np.percentile(cos, 1)),\n"
                    "            'cos_min': float(np.min(cos)),\n"
                    "            'angle_mean_deg': float(np.mean(angles_deg)),\n"
                    "            'l2_rmse': float(np.sqrt(np.mean(l2_dist ** 2))),\n"
                    "            'linf_max': float(np.max(max_abs)),\n"
                    "        }"
                ),
                (
                    "// Half-split NeoX Rotary Position Embedding (RoPE) reference kernel\n"
                    "pub fn apply_rope_neox_in_place(\n"
                    "    vec: &mut [f32],\n"
                    "    n_heads: usize,\n"
                    "    head_dim: usize,\n"
                    "    position: usize,\n"
                    "    rope_theta: f32,\n"
                    ") {\n"
                    "    assert_eq!(vec.len(), n_heads * head_dim);\n"
                    "    assert_eq!(head_dim % 2, 0);\n"
                    "    let half = head_dim / 2;\n"
                    "    let pos_f = position as f32;\n"
                    "    for h in 0..n_heads {\n"
                    "        let base = h * head_dim;\n"
                    "        for i in 0..half {\n"
                    "            let exponent = (2 * i) as f32 / (head_dim as f32);\n"
                    "            let inv_freq = rope_theta.powf(-exponent);\n"
                    "            let angle = pos_f * inv_freq;\n"
                    "            let (sin_a, cos_a) = angle.sin_cos();\n"
                    "            let x0 = vec[base + i];\n"
                    "            let x1 = vec[base + half + i];\n"
                    "            vec[base + i] = x0 * cos_a - x1 * sin_a;\n"
                    "            vec[base + half + i] = x1 * cos_a + x0 * sin_a;\n"
                    "        }\n"
                    "    }\n"
                    "}\n\n"
                    "#[cfg(test)]\n"
                    "mod tests {\n"
                    "    use super::*;\n"
                    "    #[test]\n"
                    "    fn rope_preserves_l2_norm() {\n"
                    "        let mut q = vec![0.25f32; 16 * 128];\n"
                    "        let before: f32 = q.iter().map(|v| v * v).sum();\n"
                    "        apply_rope_neox_in_place(&mut q, 16, 128, 37, 1_000_000.0);\n"
                    "        let after: f32 = q.iter().map(|v| v * v).sum();\n"
                    "        assert!((before - after).abs() < 1e-4);\n"
                    "    }\n"
                    "}"
                ),
            ],
        },
        "scientific_biomedical": {
            "short": [
                "mRNA vaccines elicit neutralizing antibody titers and antigen-specific CD8+ T-cell responses against viral spike glycoproteins.",
                "Symmetric block quantization bounds per-weight rounding error within half a least significant step of the local block scale.",
                "CRISPR-Cas9 ribonucleoprotein complexes introduce targeted double-strand breaks guided by twenty-nucleotide spacer sequences.",
            ],
            "medium": [
                f"{scifact_corpus[0]['title']}. {scifact_corpus[0]['text']}",
                f"{scifact_corpus[3]['title']}. {scifact_corpus[3]['text']}",
                (
                    "In grouped-query attention transformers, partitioning query heads into shared key-value groups reduces "
                    "autoregressive and prefill key-value cache footprints proportionally while preserving multi-head "
                    "representational subspace diversity. Applying per-head root-mean-square normalization prior to rotary "
                    "phase rotation stabilizes attention logit magnitudes across tens of thousands of tokens."
                ),
            ],
            "long": [
                f"{scifact_corpus[1]['title']}. {scifact_corpus[1]['text']} {scifact_corpus[2]['text']}",
                f"{scifact_corpus[5]['title']}. {scifact_corpus[5]['text']} {scifact_corpus[6]['text']}",
                f"{scifact_corpus[8]['title']}. {scifact_corpus[8]['text']} {scifact_corpus[9]['text']}",
            ],
        },
        "multilingual": {
            "short": [
                "La recherche sémantique vectorielle permet de retrouver des documents pertinents indépendamment du vocabulaire exact.",
                "多言語テキスト埋め込みモデルは、異なる言語間の意味的類似性を同一の単位球面上に写像します。",
                "Die Quantisierung neuronaler Gewichte auf acht Bit halbiert den Speicherbedarf bei minimalem Genauigkeitsverlust.",
            ],
            "medium": [
                (
                    "在现代信息检索系统中，稠密向量嵌入模型通过对比学习在大规模多语言语料库上进行训练，"
                    "能够将不同语言但含义相同的查询与文档映射到高维单位超球面上的相邻区域。"
                    "结合Matryoshka嵌套维度截断技术，开发者可以在存储开销与检索精度之间灵活权衡。"
                ),
                (
                    "Los modelos de codificación neuronal basados en transformadores permiten indexar colecciones "
                    "documentales científicas, jurídicas y técnicas en múltiples idiomas simultáneamente. Al normalizar "
                    "los vectores de salida mediante la norma euclidiana L2, el producto escalar coincide exactamente con "
                    "la similitud del coseno utilizada por los motores de búsqueda aproximada de vecinos más cercanos."
                ),
                (
                    "Современные мультиязычные модели векторных представлений текста используют архитектуру декодера с "
                    "механизмом группового внимания и ротационными позиционными кодировками. Извлечение финального токена "
                    "последовательности обеспечивает агрегацию полного контекста документа без накладных расходов генерации."
                ),
            ],
            "long": [
                (
                    "多言語埋め込みモデルの評価においては、英語のベンチマークだけでなく、中国語、日本語、韓国語、"
                    "アラビア語、ドイツ語、フランス語、スペイン語、ロシア語など多様な文字体系と言語構造を含むデータセットで"
                    "検証することが不可欠です。特にバイトレベルBPEトークナイザでは、ラテン文字とCJK統合漢字や絵文字とで"
                    "1文字あたりのトークン分割数が大きく異なるため、短いクエリから数百トークンの長文パッセージまで層別化した"
                    "コサイン類似度分布、角度誤差、および検索ランキング指標（nDCG@10やMRR@10）を計測する必要があります。"
                    "さらに、浮動小数点16ビット表現から8ビット対称量子化パネルへ変換した際の数値誤差が、言語ごとに偏りなく"
                    "許容範囲内に収まっていることを確認することで、グローバルな本番環境への安全なデプロイが可能となります。"
                    "本ベンチマークスイートは、公式Safetensors重みから生成されたゴールデンオラクルを用いて、すべての言語層で"
                    "再現性の高いパリティ検証を数十秒以内に実行できるよう設計されています。"
                ),
                (
                    "L'évaluation rigoureuse d'un moteur d'inférence CPU dédié aux plongements lexicaux et documentaires "
                    "repose sur une méthodologie expérimentale reproductible. Premièrement, l'audit du segmenteur lexical "
                    "vérifie que chaque chaîne Unicode est convertie exactement en la même séquence d'identifiants numériques "
                    "que l'implémentation de référence HuggingFace Transformers, y compris les jetons spéciaux de fin de "
                    "séquence. Deuxièmement, l'analyse géométrique mesure la fidélité angulaire et la distance euclidienne "
                    "sur des textes courts, moyens et longs issus de domaines variés tels que la littérature scientifique, "
                    "le code source informatique et les données structurées. Troisièmement, la corrélation de rang de "
                    "Spearman sur STSBenchmark quantifie l'accord avec les jugements humains de similarité sémantique. "
                    "Enfin, l'évaluation sur un corpus de recherche documentaire scientifique valide que l'ordre des plus "
                    "proches voisins retournés par une base vectorielle demeure pratiquement invariant sous quantification."
                ),
                (
                    "跨语言神经信息检索技术在企业知识库、学术文献发现与本地个人笔记软件中扮演着核心角色。"
                    "传统的倒排索引依赖精确的词项匹配与启发式分词规则，面对同义词替换、专业术语缩写或跨语种提问时往往召回率不足。"
                    "相比之下，基于深度Transformer架构的双塔语义编码器通过在大规模平行语料与困难负样本上进行对比学习，"
                    "能够捕捉句子深层的逻辑关系与上下文语义。当模型部署在仅有16GB内存的轻薄笔记本电脑上时，"
                    "推理引擎必须兼顾数值精度、多线程SIMD吞吐量与物理内存占用。通过将FP16权重无损重排为缓存行对齐的"
                    "8位量化张量块，并在最后一层仅对末尾汇聚词元执行前馈网络投影，系统不仅大幅降低了内存带宽压力，"
                    "还能在保持与官方PyTorch参考实现超过0.998以上余弦相似度的同时，实现数倍的端到端延迟加速。"
                    "这种软硬件协同设计为终端设备上的隐私安全型智能搜索奠定了坚实基础。"
                ),
            ],
        },
        "structured_json_markdown": {
            "short": [
                "{\"model\": \"harrier-oss-v1-0.6b\", \"dim\": 1024, \"pooling\": \"last_token\", \"normalize\": true}",
                "| Metric | Target | Status |\n|---|---|---|\n| Cosine p01 | >= 0.995 | PASS |",
                "[engine]\nthreads = 8\nlayers = all\nmrl_dim = 1024\nrowq8 = true",
            ],
            "medium": [
                (
                    "{\n"
                    "  \"benchmark\": \"geru-parity-v1\",\n"
                    "  \"hardware\": {\"cpu\": \"desktop-avx512\", \"cores\": 8, \"ram_gb\": 16},\n"
                    "  \"pillars\": [\"tokenizer_audit\", \"geometric_fidelity\", \"mteb_sts\", \"beir_scifact\", \"golden_oracle\"],\n"
                    "  \"mrl_dims\": [128, 256, 512, 1024]\n"
                    "}"
                ),
                (
                    "### Embedding Service SLA Specification\n"
                    "- **Endpoint:** `POST /v1/embeddings`\n"
                    "- **Max Sequence Length:** `512` tokens (batch) / `32768` tokens (single)\n"
                    "- **Quantization Acceptance Gate:** `|ΔSpearman| < 0.20` pts on STSBenchmark & `|ΔnDCG@10| < 0.005` on SciFact"
                ),
                (
                    "apiVersion: inference.galidoc.com/v1\n"
                    "kind: EmbeddingRuntimeProfile\n"
                    "metadata:\n"
                    "  name: zen4-avx512-vnni-8t\n"
                    "spec:\n"
                    "  modelFormat: standalone-geru-v1\n"
                    "  poolingStrategy: LastTokenEos\n"
                    "  l2Normalize: true\n"
                    "  maxResidentLayers: 8"
                ),
            ],
            "long": [
                (
                    "{\n"
                    "  \"schema_version\": \"2026.11.1\",\n"
                    "  \"service\": \"galidoc-semantic-index\",\n"
                    "  \"index_config\": {\n"
                    "    \"metric\": \"cosine\",\n"
                    "    \"dimensions\": 1024,\n"
                    "    \"mrl_truncation_tiers\": [128, 256, 512, 1024],\n"
                    "    \"hnsw\": {\"m\": 32, \"ef_construction\": 200, \"ef_search\": 128},\n"
                    "    \"quantization\": {\"storage\": \"rowq8\", \"rescore\": \"fp32\"}\n"
                    "  },\n"
                    "  \"models\": [\n"
                    "    {\n"
                    "      \"id\": \"microsoft/harrier-oss-v1-0.6b\",\n"
                    "      \"layers\": 28,\n"
                    "      \"hidden_size\": 1024,\n"
                    "      \"eos_token_id\": 151643,\n"
                    "      \"query_template\": \"Instruct: {task}\\nQuery: {query}\"\n"
                    "    },\n"
                    "    {\n"
                    "      \"id\": \"Qwen/Qwen3-Embedding-4B\",\n"
                    "      \"layers\": 36,\n"
                    "      \"hidden_size\": 2560,\n"
                    "      \"eos_token_id\": 151643,\n"
                    "      \"query_template\": \"Instruct: {task}\\nQuery:{query}\"\n"
                    "    }\n"
                    "  ],\n"
                    "  \"acceptance_thresholds\": {\n"
                    "    \"min_mean_cosine\": 0.998,\n"
                    "    \"hard_floor_cosine\": 0.990,\n"
                    "    \"max_sts_spearman_delta_pts\": 0.20,\n"
                    "    \"min_top10_neighbor_overlap\": 0.95\n"
                    "  }\n"
                    "}"
                ),
                (
                    "# Technical Architecture Summary: Out-of-Core & Panel-Packed CPU Prefill\n\n"
                    "| Pipeline Stage | Input Representation | Weight Layout | SIMD Instruction Family | Output Precision |\n"
                    "| :--- | :--- | :--- | :--- | :--- |\n"
                    "| Token Embedding | `u32` Token IDs | `F16` Row-Major | Scalar / AVX2 Gather | `FP32` `[T, D]` |\n"
                    "| Pre-Attn Norm | `FP32` `[T, D]` | `FP32` Pinned Gamma | AVX2 / AVX-512 FMA | `Q8_1` Paired `[T, D]` |\n"
                    "| QKV Projection | `Q8_1` Paired | `Rowq8` 4x32 Tetrad | AVX-512 VNNI `vpdpbusd` | `FP32` `[T, Q+2KV]` |\n"
                    "| QK Norm + RoPE | `FP32` Per-Head | Precomputed Cos/Sin | AVX2 / AVX-512 FMA | `FP32` Rotated |\n"
                    "| Causal GQA | `FP32` Query | `BF16` / `FP32` KV | AVX-512 Dot + Online Softmax | `FP32` `[T, Q]` |\n"
                    "| Final Layer `L-1` | Sliced `N=1` Last Token | `Rowq8` 4x32 Tetrad | AVX-512 VNNI `vpdpbusd` | `FP32` `[1, D]` |\n"
                    "| Output Epilogue | `FP32` `[1, D]` | `FP32` Output Gamma | Fused RMSNorm + MRL L2 Norm | Unit `FP32` |\n\n"
                    "> **Key Invariant:** Because causal attention masks prohibit token `t < T-1` from attending to `T-1`, "
                    "evaluating only row `T-1` in layer `L-1` after projecting full-sequence keys and values is algebraically "
                    "exact while eliminating `(T-1)/T` of final-layer output and SwiGLU FFN floating-point operations."
                ),
                (
                    "[[benchmarks.suite]]\n"
                    "name = \"pillar2_stratified_geometry\"\n"
                    "strata = [\"short_8_32\", \"medium_64_128\", \"long_256_512\"]\n"
                    "domains = [\"natural_language\", \"source_code\", \"scientific_biomedical\", \"multilingual\", \"structured_json_markdown\"]\n"
                    "metrics = [\"cosine_mean\", \"cosine_std\", \"cosine_p50\", \"cosine_p05\", \"cosine_p01\", \"cosine_min\", \"angular_deg\", \"l2_rmse\", \"linf_max\"]\n\n"
                    "[[benchmarks.suite]]\n"
                    "name = \"pillar3_mteb_stsbenchmark\"\n"
                    "dataset = \"mteb/stsbenchmark-sts\"\n"
                    "split = \"test\"\n"
                    "stratification = \"5_human_score_quintiles\"\n"
                    "metrics = [\"spearman_rho_x100\", \"pearson_r_x100\", \"delta_spearman\", \"pairwise_matrix_spearman\", \"max_pairwise_cosine_drift\"]\n\n"
                    "[[benchmarks.suite]]\n"
                    "name = \"pillar4_beir_scifact_retrieval\"\n"
                    "dataset = \"mteb/scifact\"\n"
                    "split = \"test\"\n"
                    "metrics = [\"ndcg_at_10\", \"mrr_at_10\", \"recall_at_10\", \"recall_at_50\", \"top1_exact_match\", \"top10_ann_overlap\", \"self_retrieval_at_1\"]"
                ),
            ],
        },
    }

    pad_units = {
        "natural_language": "Semantic vector similarity remains stable across normalized high-dimensional subspaces.",
        "source_code": "// Verify alignment and deterministic accumulator reduction across SIMD lanes.",
        "scientific_biomedical": "Statistical significance was assessed using non-parametric rank correlation tests across independent cohorts.",
        "multilingual": "高精度な多言語ベクトル検索と数値パリティの検証を継続的に実施します。",
        "structured_json_markdown": "<!-- deterministic schema padding comment for exact token stratum calibration -->",
    }

    bands = [("short", 8, 32), ("medium", 64, 128), ("long", 256, 512)]
    items: list[dict] = []
    for stratum_name, lo, hi in bands:
        for domain in (
            "natural_language",
            "source_code",
            "scientific_biomedical",
            "multilingual",
            "structured_json_markdown",
        ):
            for cell_i, seed_txt in enumerate(raw_seeds[domain][stratum_name]):
                cal_txt = calibrate_to_band(tk, seed_txt, lo, hi, pad_units[domain])
                n_tok = len(tk.encode(cal_txt, add_special_tokens=True).ids)
                items.append(
                    {
                        "id": f"p2_{stratum_name}_{domain}_{cell_i+1}",
                        "stratum": stratum_name,
                        "band": f"{lo}-{hi}",
                        "domain": domain,
                        "hf_tokens": n_tok,
                        "text": cal_txt,
                    }
                )
    return items


def build_long_context_items(tk: Tokenizer, scifact_corpus: list[dict]) -> list[dict]:
    """Generate 9 deterministic long-context items (3 each in 960-1024, 1920-2048, 3840-4096)."""
    if len(scifact_corpus) <= 15:
        raise RuntimeError(f"Expected >15 scifact_corpus items, got {len(scifact_corpus)}")
    pool = list(scifact_corpus[11:])
    rng = random.Random(SEED + 4096)
    rng.shuffle(pool)

    cursor = 0

    def next_abstract() -> str:
        nonlocal cursor
        doc = pool[cursor % len(pool)]
        cursor += 1
        title = doc.get("title", "").strip()
        body = doc.get("text", "").strip()
        return f"{title}. {body}".strip() if title else body

    bands = [
        ("long_1024", 960, 1024),
        ("long_2048", 1920, 2048),
        ("long_4096", 3840, 4096),
    ]
    items: list[dict] = []
    for stratum_name, lo, hi in bands:
        for cell_i in range(3):
            parts = [next_abstract()]
            while len(tk.encode("\n\n".join(parts), add_special_tokens=True).ids) < lo:
                parts.append(next_abstract())
            combined = "\n\n".join(parts)
            pad_source = next_abstract()
            pad_unit = pad_source.split(".")[0].strip() + "."
            cal_txt = calibrate_to_band(tk, combined, lo, hi, pad_unit)
            n_tok = len(tk.encode(cal_txt, add_special_tokens=True).ids)
            items.append(
                {
                    "id": f"p2_longctx_{stratum_name}_{cell_i + 1}",
                    "stratum": stratum_name,
                    "band": f"{lo}-{hi}",
                    "domain": "scientific_biomedical",
                    "hf_tokens": n_tok,
                    "text": cal_txt,
                }
            )
    return items


def build_sts_sample(data_dir: Path, rng: random.Random, n_per_bin: int = 18) -> list[dict]:
    """90 deterministic stratified STSBenchmark test pairs (18 per quintile)."""
    rows = load_jsonl(data_dir / "stsbenchmark_test.jsonl")
    bins: list[list[dict]] = [[] for _ in range(5)]
    for i, r in enumerate(rows):
        score = float(r["score"])
        b = min(int(score), 4)
        bins[b].append(
            {
                "pair_id": f"stsb_test_{i:04d}",
                "sentence1": r["sentence1"].strip(),
                "sentence2": r["sentence2"].strip(),
                "score": score,
                "quintile": b,
            }
        )
    selected: list[dict] = []
    for b in range(5):
        pool = list(bins[b])
        rng.shuffle(pool)
        selected.extend(sorted(pool[:n_per_bin], key=lambda x: x["pair_id"]))
    return selected


def build_scifact_sample(
    data_dir: Path, tk: Tokenizer, rng: random.Random, n_queries: int = 40, target_corpus: int = 140
) -> dict:
    """40 BEIR SciFact test queries + 140 natural <=512t corpus docs."""
    corpus_rows = load_jsonl(data_dir / "scifact_corpus.jsonl")
    query_rows = load_jsonl(data_dir / "scifact_queries.jsonl")
    qrel_rows = load_jsonl(data_dir / "scifact_qrels_test.jsonl")

    corpus_by_id: dict[str, dict] = {}
    for c in corpus_rows:
        cid = str(c["_id"])
        full_text = f"{c.get('title', '').strip()} {c.get('text', '').strip()}".strip()
        n_tok = len(tk.encode(full_text, add_special_tokens=True).ids)
        if 16 <= n_tok <= 512:
            corpus_by_id[cid] = {
                "doc_id": cid,
                "title": c.get("title", "").strip(),
                "text": full_text,
                "hf_tokens": n_tok,
            }

    queries_by_id = {str(q["_id"]): q["text"].strip() for q in query_rows}
    qrels_by_q: dict[str, dict[str, int]] = {}
    for qr in qrel_rows:
        qid = str(qr["query-id"])
        cid = str(qr["corpus-id"])
        score = int(qr["score"])
        if score > 0 and qid in queries_by_id:
            qrels_by_q.setdefault(qid, {})[cid] = score

    eligible_qids = sorted(
        qid for qid, rels in qrels_by_q.items() if all(cid in corpus_by_id for cid in rels.keys())
    )
    rng.shuffle(eligible_qids)
    chosen_qids = sorted(eligible_qids[:n_queries], key=lambda x: int(x) if x.isdigit() else x)

    pos_doc_ids: set[str] = set()
    filtered_qrels: dict[str, dict[str, int]] = {}
    chosen_queries: list[dict] = []
    for qid in chosen_qids:
        filtered_qrels[qid] = qrels_by_q[qid]
        pos_doc_ids.update(qrels_by_q[qid].keys())
        chosen_queries.append({"query_id": qid, "raw_query": queries_by_id[qid]})

    query_vocab = {
        w
        for q in chosen_queries
        for w in re.findall(r"[a-zA-Z]{4,}", q["raw_query"].lower())
    }
    neg_candidates = []
    for cid, cdoc in corpus_by_id.items():
        if cid in pos_doc_ids:
            continue
        doc_words = set(
            re.findall(r"[a-zA-Z]{4,}", cdoc["title"].lower() + " " + cdoc["text"][:300].lower())
        )
        neg_candidates.append((len(query_vocab & doc_words), cid))
    neg_candidates.sort(key=lambda x: (-x[0], x[1]))
    hard_neg_ids = [cid for _, cid in neg_candidates[: max(0, target_corpus - len(pos_doc_ids))]]
    all_doc_ids = sorted(list(pos_doc_ids) + hard_neg_ids, key=lambda x: int(x) if x.isdigit() else x)

    return {
        "queries": chosen_queries,
        "corpus": [corpus_by_id[cid] for cid in all_doc_ids],
        "qrels": filtered_qrels,
        "num_positive_docs": len(pos_doc_ids),
        "num_hard_negative_docs": len(hard_neg_ids),
    }


def format_for_model(model_key: str, role: str, raw_text: str) -> str:
    """Apply official model-card prompt templates."""
    if role == "raw":
        return raw_text
    sep = " " if model_key == "harrier" else ""
    templates = {
        "web_query": f"Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:{sep}{raw_text}",
        "sts": f"Instruct: Retrieve semantically similar text\nQuery:{sep}{raw_text}",
        "scifact_query": f"Instruct: Given a scientific claim, retrieve documents that support or refute the claim\nQuery:{sep}{raw_text}",
    }
    if role not in templates:
        raise ValueError(f"Unknown prompt role: {role}")
    return templates[role]


def build_model_pack(
    model_key: str,
    tk: Tokenizer,
    edge_cases: list[dict],
    p2_items: list[dict],
    sts_pairs: list[dict],
    scifact: dict,
    long_ctx_items: list[dict] | None = None,
) -> dict:
    """Deduplicate formatted texts for `model_key` and attach HF tokenizer ground-truth IDs."""
    text_to_idx: dict[str, int] = {}
    texts: list[str] = []
    text_roles: list[str] = []

    def intern(formatted: str, role_tag: str) -> int:
        if formatted in text_to_idx:
            return text_to_idx[formatted]
        idx = len(texts)
        text_to_idx[formatted] = idx
        texts.append(formatted)
        text_roles.append(role_tag)
        return idx

    if model_key == "harrier":
        sanity_queries = ["how much protein should a female eat", "summit define"]
        sanity_docs = [
            "As a general guideline, the CDC's average requirement of protein for women ages 19 to 70 is 46 grams per day. But, as you can see from this chart, you'll need to increase that if you're expecting or training for a marathon. Check out the chart below to see how much protein you should be eating each day.",
            "Definition of summit for English Language Learners. : 1  the highest point of a mountain : the top of a mountain. : 2  the highest level. : 3  a meeting or series of meetings between the leaders of two or more governments.",
        ]
        published_scores = None
    else:
        sanity_queries = ["What is the capital of China?", "Explain gravity"]
        sanity_docs = [
            "The capital of China is Beijing.",
            "Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and is responsible for the movement of planets around the sun.",
        ]
        if model_key == "qwen3_8b":
            published_scores = [
                [0.7493016123771667, 0.0750647559762001],
                [0.08795969933271408, 0.6318399906158447],
            ]
        else:
            published_scores = [
                [0.7534257769584656, 0.1146894246339798],
                [0.03198453038930893, 0.6258305311203003],
            ]

    sanity_q_idx = [intern(format_for_model(model_key, "web_query", q), "sanity_query") for q in sanity_queries]
    sanity_d_idx = [intern(format_for_model(model_key, "raw", d), "sanity_doc") for d in sanity_docs]
    edge_records = [{**ec, "text_idx": intern(ec["text"], f"edge_{ec['category']}")} for ec in edge_cases]
    p2_records = [{**it, "text_idx": intern(it["text"], f"p2_{it['stratum']}_{it['domain']}")} for it in p2_items]
    long_ctx_records = [
        {**it, "text_idx": intern(it["text"], f"p2_longctx_{it['stratum']}")}
        for it in (long_ctx_items or [])
    ]
    sts_records = [
        {
            **sp,
            "idx1": intern(format_for_model(model_key, "sts", sp["sentence1"]), "sts_sent"),
            "idx2": intern(format_for_model(model_key, "sts", sp["sentence2"]), "sts_sent"),
        }
        for sp in sts_pairs
    ]
    beir_queries = [
        {**q, "text_idx": intern(format_for_model(model_key, "scifact_query", q["raw_query"]), "beir_query")}
        for q in scifact["queries"]
    ]
    beir_corpus = [{**d, "text_idx": intern(d["text"], "beir_doc")} for d in scifact["corpus"]]

    token_ids = [tk.encode(t, add_special_tokens=True).ids for t in texts]
    max_seq_tokens = max(len(ids) for ids in token_ids)
    assert max_seq_tokens <= 4096, f"max_seq_tokens={max_seq_tokens} exceeds 4096 for {model_key}"
    return {
        "model_key": model_key,
        "num_unique_texts": len(texts),
        "total_hf_tokens": sum(len(ids) for ids in token_ids),
        "max_seq_tokens": max_seq_tokens,
        "texts": texts,
        "text_roles": text_roles,
        "hf_token_ids": token_ids,
        "sanity_anchor": {
            "query_indices": sanity_q_idx,
            "doc_indices": sanity_d_idx,
            "published_scores": published_scores,
        },
        "pillar1_edge_cases": edge_records,
        "pillar2_stratified": p2_records,
        "pillar2_long_context": long_ctx_records,
        "pillar3_sts": sts_records,
        "pillar4_beir": {
            "queries": beir_queries,
            "corpus": beir_corpus,
            "qrels": scifact["qrels"],
            "num_positive_docs": scifact["num_positive_docs"],
            "num_hard_negative_docs": scifact["num_hard_negative_docs"],
        },
    }


def build_for_models(
    only: str = "all",
    force: bool = False,
    output_dir: Path | None = None,
) -> None:
    """Build missing `suite_spec.json` files for selected models."""
    manifest = load_manifest()["models"]
    oracle_dir = output_dir if output_dir is not None else resolve_oracle_dir()
    models_dir = resolve_models_dir()
    data_dir = resolve_datasets_dir()
    targets = [k for k in manifest.keys() if k in ("harrier", "qwen3_4b", "qwen3_8b")] if only == "all" else [only]

    if not force and all((oracle_dir / k / "suite_spec.json").is_file() for k in targets):
        print(f"[CORPUS] Existing suite_spec.json found for {', '.join(targets)} in {oracle_dir}", flush=True)
        return

    ensure_raw_datasets(data_dir)
    harrier_tok_path = resolve_hf_model_dir(manifest["harrier"]["hf_subdir"], models_dir) / "tokenizer.json"
    if not harrier_tok_path.is_file():
        raise FileNotFoundError(f"Missing {harrier_tok_path}; run `pixi run prepare-models` first.")

    tk_harrier = Tokenizer.from_file(str(harrier_tok_path))
    rng = random.Random(SEED)
    scifact_raw_corpus = load_jsonl(data_dir / "scifact_corpus.jsonl")
    edge_cases = build_edge_cases()
    p2_items = build_stratified_length_domain(tk_harrier, scifact_raw_corpus)
    long_ctx_items = build_long_context_items(tk_harrier, scifact_raw_corpus)
    sts_pairs = build_sts_sample(data_dir, rng, n_per_bin=18)
    scifact = build_scifact_sample(data_dir, tk_harrier, rng, n_queries=40, target_corpus=140)

    for key in targets:
        tok_path = resolve_hf_model_dir(manifest[key]["hf_subdir"], models_dir) / "tokenizer.json"
        if not tok_path.is_file():
            raise FileNotFoundError(f"Missing {tok_path}; run `pixi run prepare-models --only {key}` first.")
        tk = tk_harrier if key == "harrier" else Tokenizer.from_file(str(tok_path))
        pack = build_model_pack(
            key,
            tk,
            edge_cases,
            p2_items,
            sts_pairs,
            scifact,
            long_ctx_items=long_ctx_items,
        )
        out_path = oracle_dir / key / "suite_spec.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        spec_bytes = json.dumps(pack, ensure_ascii=False, indent=2).encode("utf-8")
        out_path.write_bytes(spec_bytes)
        sha = hashlib.sha256(spec_bytes).hexdigest()
        print(
            f"[CORPUS] Built {key}: {pack['num_unique_texts']} texts, "
            f"{pack['total_hf_tokens']} tokens (max_seq={pack['max_seq_tokens']}, SHA256={sha[:16]}...) -> {out_path}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deterministic 5-pillar corpus suite_spec.json files.")
    parser.add_argument("--only", choices=["harrier", "qwen3_4b", "qwen3_8b", "all"], default="all")
    parser.add_argument("--force", action="store_true", help="Overwrite existing suite_spec.json files.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Target oracle directory (default: benchmarks/.cache/oracle).",
    )
    args = parser.parse_args()
    build_for_models(only=args.only, force=args.force, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
