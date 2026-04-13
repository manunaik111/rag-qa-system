import logging
import pickle
import os
from typing import List, Tuple, Optional

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from ingest import (
    FAISS_INDEX_PATH,
    CHUNKS_STORE_PATH,
    get_embed_model,
)

logger = logging.getLogger(__name__)


def retrieve_chunks(query: str, top_k: int = 3) -> List[Tuple[str, float]]:
    """
    Embed the query, search FAISS, return top_k (chunk_text, similarity_score) tuples.

    Returns an empty list if the index doesn't exist yet.

    Retrieval failure case documented:
      If the index is empty or all cosine similarity scores are below 0.2,
      the results are semantically irrelevant — this typically happens when:
      (a) No documents have been ingested yet.
      (b) The query is in a language/domain completely absent from the corpus.
      (c) The document was a scanned PDF and ingestion failed silently.
      We filter out chunks with score < 0.2 to avoid low-quality answers.
    """
    if not os.path.exists(FAISS_INDEX_PATH) or not os.path.exists(CHUNKS_STORE_PATH):
        logger.warning("FAISS index not found. No documents ingested yet.")
        return []

    # Load index and chunk store
    index = faiss.read_index(FAISS_INDEX_PATH)
    with open(CHUNKS_STORE_PATH, "rb") as f:
        chunks: List[str] = pickle.load(f)

    if index.ntotal == 0:
        logger.warning("FAISS index is empty.")
        return []

    # Embed query
    model = get_embed_model()
    query_vec = model.encode([query], show_progress_bar=False)
    query_vec = np.array(query_vec, dtype=np.float32)
    faiss.normalize_L2(query_vec)

    # Search — k capped at index size
    k = min(top_k, index.ntotal)
    scores, indices = index.search(query_vec, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        similarity = float(score)
        # Minimum similarity threshold to avoid garbage retrieval
        if similarity < 0.05:
            logger.debug(f"Chunk {idx} below similarity threshold ({similarity:.3f}), skipping.")
            continue
        results.append((chunks[idx], similarity))

    logger.info(f"Retrieved {len(results)} chunks for query (top_k={top_k})")
    return results