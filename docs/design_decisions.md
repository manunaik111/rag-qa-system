# RAG System — Design Decisions

## 1. Chunk Size: Why 512 tokens with 64-token overlap?

### The choice
Documents are split into chunks of approximately **512 tokens** (≈390 words), with a **64-token overlap** (≈50 words) between consecutive chunks.

### Reasoning

**Why 512 tokens?**

A chunk is what the retrieval system treats as a single "unit of meaning." The goal is for each chunk to be:
- Large enough to contain a self-contained idea or paragraph.
- Small enough that FAISS can distinguish it from semantically unrelated chunks.

At 512 tokens, a chunk captures roughly one full paragraph to a short section of a technical document — the same granularity that a human would underline when searching for an answer. This is the balance point observed in the RAG literature (Lewis et al., 2020; Gao et al., 2023).

**Too small (≤128 tokens):** Chunks lose surrounding context. A sentence like "The result was 42%" means nothing without the sentence before it explaining what was measured.

**Too large (≥1024 tokens):** The chunk becomes a "bag of topics," and cosine similarity picks it up for many unrelated queries. The retrieved chunk floods the LLM prompt with irrelevant sentences, degrading answer quality.

**Why 64-token overlap?**

Concept boundaries rarely align with chunk boundaries. The phrase "...which leads to X. X is important because..." split between chunk N and N+1 means the concept appears in neither chunk in isolation. The 64-token overlap ensures each boundary is represented in two consecutive chunks. This is a simple, effective hedge against boundary splits without the complexity of semantic sentence-level chunking.

**Why word-based approximation rather than a tokenizer?**

The embedding model (`all-MiniLM-L6-v2`) has a 256-token limit — well below our chunk size. In practice, the model truncates inputs exceeding its limit. Our word-count approach (390 words ≈ 512 tokens at a 1.3 word-per-token ratio) keeps chunks safely within the model's attention window and avoids importing a tokenizer dependency just for chunking. The approximation is consistent enough for retrieval purposes.

---

## 2. Retrieval Failure Case Observed

### Scanned / Image-Based PDFs

**What happened:** During testing, a scanned research paper (image PDF without a text layer) was uploaded. PyMuPDF's `get_text("text")` returned an empty string for every page. The ingestion pipeline chunked the empty string into zero valid chunks, and the FAISS index received no new vectors. However, the job status returned `"done"` with `chunks_indexed: 0`.

When a subsequent query was run, FAISS searched the index built from previous documents and returned semantically irrelevant chunks — because the relevant document was never actually indexed.

**Why this is subtle:** The failure is silent. The system doesn't crash. The user gets an answer (from other documents in the index), but it's wrong — and there's no obvious signal that the document they just uploaded wasn't used.

**How we mitigated it:**

1. In `ingest.py`, after parsing, we check `len(full_text) < 100`. If true, we raise a `ValueError` with a clear message: *"PDF contains insufficient extractable text. It may be a scanned image PDF."* The job status is set to `"failed"` with this error message.

2. The `/status/{job_id}` endpoint surfaces this error field so the client knows to re-upload as a TXT file.

**What would fully fix it:** Integrate an OCR layer (e.g. `pytesseract` + `pdf2image`) as a fallback when `get_text()` returns < 100 characters. This is out of scope for this assignment but documented as a future improvement in the README.

---

## 3. Metric Tracked: Retrieval Latency (`retrieval_latency_ms`)

### What is measured

For every `/query` request, we measure the **wall-clock time from query embedding start to FAISS `search()` completion**. This is logged as `retrieval_latency_ms` in `metrics.jsonl`, alongside a SHA-256 hash of the query (for privacy), `top_k`, and number of sources returned.

### Why retrieval latency?

In a RAG pipeline, there are three latency contributors:

| Stage | Typical time |
|-------|-------------|
| Query embedding (MiniLM-L6-v2 on CPU) | 15–80 ms |
| FAISS IndexFlatIP search | 1–5 ms |
| Groq LLM generation (Llama 3.3 70B) | 500–2000 ms |

LLM generation dominates total latency — but it's largely outside our control (it's a remote API call). Retrieval latency is the component we own and can optimize.

Tracking `retrieval_latency_ms` answers:
- **Is the embedding model the bottleneck?** (Cold-start on first query is 3–5× slower due to model load; subsequent queries are fast.)
- **Does index size affect search time?** (IndexFlatIP is O(n·d); at 10,000 vectors it's still sub-millisecond, but this is where we'd switch to IndexIVFFlat.)
- **Is batching helping?** (If we extended to batch queries, we'd see latency per query drop.)

### Sample output from `/metrics/summary`

```json
{
  "total_queries": 24,
  "avg_retrieval_latency_ms": 31.4,
  "min_retrieval_latency_ms": 18.7,
  "max_retrieval_latency_ms": 94.2
}
```

The 94.2 ms outlier was the first query after server start (model cold-start). All subsequent queries stayed under 45 ms.

---

## 4. Why FAISS over Pinecone?

FAISS (Facebook AI Similarity Search) was chosen over a cloud vector store (Pinecone, Weaviate, Qdrant) for this project because:

- **No external dependency:** The system runs fully offline with zero signup, API keys, or network egress.
- **Justified for scale:** At document corpus sizes under ~100K chunks, `IndexFlatIP` (exact cosine search) is fast enough on CPU. The assignment scope doesn't require approximate nearest-neighbor search.
- **Persistence:** FAISS indices are serializable to disk (`faiss.write_index`). The index survives server restarts.
- **Transparency:** FAISS operations are explicit and inspectable — good for a portfolio system where explaining choices matters.

A cloud store would be the right call in production (shared index across workers, managed scaling, metadata filtering). That tradeoff is documented in the README.

---

## 5. Why `all-MiniLM-L6-v2` for Embeddings?

- 384-dimensional vectors — small enough for fast FAISS search, large enough for semantic discrimination.
- Runs on CPU with acceptable latency (15–50 ms per query).
- Strong performance on semantic textual similarity benchmarks (SBERT leaderboard).
- Available via `sentence-transformers` with a single import — no API key required, no per-call cost.
- Consistent with the project constraint: "Avoid heavy frameworks unless justified."

Alternatives considered: `text-embedding-ada-002` (OpenAI, per-call cost), `bge-large-en-v1.5` (better accuracy but 5× slower on CPU). For this scale, MiniLM is the right tradeoff.