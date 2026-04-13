import os
import re
import logging
import pickle
from typing import Dict, Any, List, Optional

import fitz  # PyMuPDF
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# ── In-memory job store (use Redis in production) ──
JOB_STORE: Dict[str, Dict[str, Any]] = {}

# ── Paths ──
FAISS_INDEX_PATH = "vector_store/index.faiss"
CHUNKS_STORE_PATH = "vector_store/chunks.pkl"

# ── Embedding model (loaded once at import time) ──
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
_embed_model: Optional[SentenceTransformer] = None

def get_embed_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        logger.info(f"Loading embedding model: {EMBED_MODEL_NAME}")
        _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model


# ── Chunking ──────────────────────────────────────────────────────────────────
# Chunk size: 512 tokens (~400 words) with 64-token overlap (~50 words).
# Rationale: 512 captures one coherent paragraph/section of a technical doc.
# Values below 128 lose too much context; values above 1024 dilute retrieval
# signal. The 64-token overlap ensures concepts split at chunk boundaries
# aren't lost entirely — each boundary appears in two consecutive chunks.
# We approximate tokens as whitespace-split words (1 word ≈ 1.3 tokens).
CHUNK_SIZE_WORDS = 390   # ≈ 512 tokens
OVERLAP_WORDS    = 50    # ≈ 64 tokens


def chunk_text(text: str) -> List[str]:
    """
    Split text into overlapping word-based chunks.
    Returns list of non-empty chunk strings.
    """
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + CHUNK_SIZE_WORDS, len(words))
        chunk = " ".join(words[start:end]).strip()
        if len(chunk) > 50:  # discard near-empty tail chunks
            chunks.append(chunk)
        if end == len(words):
            break
        start += CHUNK_SIZE_WORDS - OVERLAP_WORDS

    return chunks


# ── Parsers ───────────────────────────────────────────────────────────────────

def parse_pdf(path: str) -> str:
    """
    Extract text from a PDF using PyMuPDF.
    Raises ValueError if the PDF has no extractable text (e.g. scanned image PDF).
    This is a known retrieval failure case — see docs/design_decisions.md.
    """
    doc = fitz.open(path)
    pages_text = []
    for page in doc:
        pages_text.append(page.get_text("text"))
    doc.close()

    full_text = "\n".join(pages_text).strip()
    # Reject scanned / image-only PDFs
    if len(full_text) < 100:
        raise ValueError(
            "PDF contains insufficient extractable text. "
            "It may be a scanned image PDF without a text layer. "
            "Please provide a text-based PDF or a TXT file."
        )
    return full_text


def parse_txt(path: str) -> str:
    """Read a plain text file with UTF-8 fallback to latin-1."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except UnicodeDecodeError:
        with open(path, "r", encoding="latin-1") as f:
            return f.read().strip()


# ── FAISS helpers ─────────────────────────────────────────────────────────────

def load_faiss_index():
    """Load existing FAISS index and chunk store, or return empty ones."""
    if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(CHUNKS_STORE_PATH):
        index = faiss.read_index(FAISS_INDEX_PATH)
        with open(CHUNKS_STORE_PATH, "rb") as f:
            chunks = pickle.load(f)
        return index, chunks
    return None, []


def save_faiss_index(index, chunks: List[str]):
    """Persist FAISS index and chunk metadata to disk."""
    os.makedirs("vector_store", exist_ok=True)
    faiss.write_index(index, FAISS_INDEX_PATH)
    with open(CHUNKS_STORE_PATH, "wb") as f:
        pickle.dump(chunks, f)


def build_or_update_index(new_chunks: List[str], new_embeddings: np.ndarray):
    """
    Add new embeddings to the FAISS flat IP index.
    Creates the index if it doesn't exist yet.
    """
    index, existing_chunks = load_faiss_index()
    dim = new_embeddings.shape[1]

    if index is None:
        # IndexFlatIP = inner product (cosine similarity on normalised vectors)
        index = faiss.IndexFlatIP(dim)

    # Normalise for cosine similarity
    faiss.normalize_L2(new_embeddings)
    index.add(new_embeddings)

    all_chunks = existing_chunks + new_chunks
    save_faiss_index(index, all_chunks)
    return len(all_chunks)


# ── Main ingestion task ───────────────────────────────────────────────────────

def ingest_document(job_id: str, file_path: str, ext: str):
    """
    Background task: parse → chunk → embed → FAISS upsert.
    Updates JOB_STORE with live status.
    """
    try:
        JOB_STORE[job_id]["status"] = "processing"
        logger.info(f"[{job_id}] Starting ingestion of {file_path}")

        # 1. Parse
        if ext == ".pdf":
            text = parse_pdf(file_path)
        elif ext == ".txt":
            text = parse_txt(file_path)
        else:
            raise ValueError(f"Unsupported extension: {ext}")

        logger.info(f"[{job_id}] Parsed {len(text)} characters")

        # 2. Chunk
        chunks = chunk_text(text)
        if not chunks:
            raise ValueError("Document produced zero chunks after parsing.")
        logger.info(f"[{job_id}] Produced {len(chunks)} chunks")

        # 3. Embed
        model = get_embed_model()
        embeddings = model.encode(chunks, show_progress_bar=False, batch_size=32)
        embeddings = np.array(embeddings, dtype=np.float32)
        logger.info(f"[{job_id}] Generated embeddings shape={embeddings.shape}")

        # 4. Store in FAISS
        total = build_or_update_index(chunks, embeddings)
        logger.info(f"[{job_id}] FAISS index now has {total} vectors")

        JOB_STORE[job_id]["status"] = "done"
        JOB_STORE[job_id]["chunks"] = len(chunks)

    except Exception as e:
        logger.error(f"[{job_id}] Ingestion failed: {e}")
        JOB_STORE[job_id]["status"] = "failed"
        JOB_STORE[job_id]["error"] = str(e)
    finally:
        # Clean up uploaded file
        if os.path.exists(file_path):
            os.remove(file_path)


def get_job_status(job_id: str) -> Optional[Dict[str, Any]]:
    return JOB_STORE.get(job_id)