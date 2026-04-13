import json
import time
import logging
from typing import Optional
import hashlib

logger = logging.getLogger(__name__)

METRICS_PATH = "metrics.jsonl"


def log_metric(
    query: str,
    top_k: int,
    retrieval_latency_ms: float,
    num_sources: int,
    extra: Optional[dict] = None,
):
    """
    Append a single metric record to metrics.jsonl.

    Tracked metric: retrieval_latency_ms
    ─────────────────────────────────────
    We measure the wall-clock time from query embedding start to FAISS
    top-k results returned. This captures:
      1. Embedding inference time (SentenceTransformer encode)
      2. FAISS index search time (normalize + IndexFlatIP.search)

    Why retrieval latency?
    Retrieval is the critical path in any RAG system. If retrieval is slow,
    the entire query pipeline is slow — LLM generation is async and fast
    with Groq's inference API. Tracking this lets us detect embedding model
    bottlenecks, FAISS index size growth impact, and cold-start delays.

    We hash the query (SHA256 prefix) rather than storing it raw,
    to avoid logging potentially sensitive user input.
    """
    query_hash = hashlib.sha256(query.encode()).hexdigest()[:12]
    record = {
        "timestamp": time.time(),
        "query_hash": query_hash,
        "top_k": top_k,
        "retrieval_latency_ms": retrieval_latency_ms,
        "num_sources": num_sources,
    }
    if extra:
        record.update(extra)

    try:
        with open(METRICS_PATH, "a") as f:
            f.write(json.dumps(record) + "\n")
    except Exception as e:
        logger.warning(f"Failed to write metric: {e}")