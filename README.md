# RAG-Based Question Answering System

A production-ready Retrieval-Augmented Generation (RAG) API that lets you upload documents (PDF or TXT) and ask natural language questions answered strictly from your uploaded content.

Built with **FastAPI**, **FAISS**, **sentence-transformers**, and **Groq (Llama 3.3 70B)**.

---

## Features

- **Two document formats supported:** PDF (text-based) and TXT
- **Async background ingestion** via FastAPI `BackgroundTasks`
- **Sliding-window chunking** — 512 tokens with 64-token overlap
- **Local vector store** — FAISS `IndexFlatIP` (cosine similarity), persisted to disk
- **Embeddings** — `all-MiniLM-L6-v2` via `sentence-transformers` (CPU, no API key)
- **LLM generation** — Groq API (Llama 3.3 70B), temperature 0.1 for factual answers
- **Web Frontend** — Complete local HTML/JS/CSS frontend out-of-the-box
- **Rate limiting** — `slowapi` (10 req/min on `/ingest`, 20 req/min on `/query`)
- **CORS enabled** — Automatically accepts local frontend requests
- **Metrics tracking** — `retrieval_latency_ms` logged to `metrics.jsonl` per query
- **Job status polling** — track ingestion progress via `GET /status/{job_id}`

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   INGESTION PIPELINE                    │
│                                                         │
│  Client ──POST /ingest──► FastAPI ──► BackgroundTask    │
│                                           │             │
│                                    Parse (PDF/TXT)      │
│                                           │             │
│                                    Chunk (512t/64lap)   │
│                                           │             │
│                                    Embed (MiniLM)       │
│                                           │             │
│                                    FAISS IndexFlatIP    │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│                    QUERY PIPELINE                       │
│                                                         │
│  Client ──POST /query──► FastAPI (rate-limited)         │
│                               │                         │
│                         Embed query (MiniLM)            │
│                               │                         │
│                         FAISS search (top-k)            │
│                               │                         │
│                         Build RAG prompt                │
│                               │                         │
│                         Groq LLM (Llama 3.3 70B)        │
│                               │                         │
│                    ◄── AnswerResponse ──────────────    │
└─────────────────────────────────────────────────────────┘
```

See `docs/design_decisions.md` for detailed explanations of chunking strategy, retrieval failure cases, and metric choices.

---

## Setup

### Prerequisites

- Python 3.10+
- A [Groq API key](https://console.groq.com) (free tier available)

### 1. Clone the repository

```bash
git clone https://github.com/manunaik111/rag-qa-system.git
cd rag-qa-system
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

> ⚠️ Never commit your `.env` file. It is listed in `.gitignore`.

### 5. Run the server

```bash
python main.py
```
*(This automatically runs Uvicorn on host `0.0.0.0` port `8000` and automatically loads the `.env` file via `python-dotenv`.)*

The API is now running at `http://localhost:8000`.

Interactive docs: `http://localhost:8000/docs`

### 6. Open the Frontend

Simply double-click the **`frontend.html`** file in your project folder to open the beautiful local interface, or drag it into your browser. Since CORS is enabled, it will seamlessly connect to your locally running API!

---

## Usage

### 1. Ingest a document

```bash
# Upload a PDF
curl -X POST http://localhost:8000/ingest \
  -F "file=@your_document.pdf"

# Upload a TXT file
curl -X POST http://localhost:8000/ingest \
  -F "file=@notes.txt"
```

**Response:**
```json
{
  "job_id": "3f8a2c1d-...",
  "status": "queued",
  "filename": "your_document.pdf"
}
```

### 2. Check ingestion status

```bash
curl http://localhost:8000/status/3f8a2c1d-...
```

**Response (when done):**
```json
{
  "job_id": "3f8a2c1d-...",
  "status": "done",
  "filename": "your_document.pdf",
  "chunks_indexed": 47,
  "error": null
}
```

### 3. Ask a question

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the main findings of the report?", "top_k": 3}'
```

**Response:**
```json
{
  "answer": "According to the uploaded documents, the main findings are...",
  "sources": [
    "...relevant chunk excerpt 1...",
    "...relevant chunk excerpt 2...",
    "...relevant chunk excerpt 3..."
  ],
  "retrieval_latency_ms": 28.4
}
```

### 4. View metrics summary

```bash
curl http://localhost:8000/metrics/summary
```

**Response:**
```json
{
  "total_queries": 15,
  "avg_retrieval_latency_ms": 31.2,
  "min_retrieval_latency_ms": 18.9,
  "max_retrieval_latency_ms": 94.1
}
```

---

## API Reference

| Method | Endpoint | Rate Limit | Description |
|--------|----------|------------|-------------|
| GET | `/` | — | Health check |
| POST | `/ingest` | 10/min | Upload PDF or TXT document |
| GET | `/status/{job_id}` | — | Poll ingestion job status |
| POST | `/query` | 20/min | Ask a question against ingested docs |
| GET | `/metrics/summary` | — | Aggregated retrieval latency stats |

Full interactive documentation available at `/docs` (Swagger UI) and `/redoc`.

---

## Project Structure

```
rag-qa-system/
├── main.py                  # FastAPI app, CORS setup, and uvicorn runner
├── frontend.html            # Web UI for ingestion, query, and metrics
├── models.py                # Pydantic v2 request/response schemas
├── ingest.py                # Parse → chunk → embed → FAISS upsert
├── retriever.py             # Query embed + FAISS search (0.05 threshold)
├── generator.py             # RAG prompt builder + Groq API call
├── metrics.py               # Retrieval latency logger
├── requirements.txt         # Dependencies (includes python-dotenv)
├── .env                     # (not committed) GROQ_API_KEY
├── .gitignore
├── vector_store/            # FAISS index files (auto-created, gitignored)
│   ├── index.faiss
│   └── chunks.pkl
├── uploads/                 # Temp upload dir (auto-created, gitignored)
├── metrics.jsonl            # Per-query metric log (auto-created)
└── docs/
    └── design_decisions.md  # Chunking strategy, failure case, metrics
```

---

## Design Decisions (Summary)

See `docs/design_decisions.md` for the full explanation. Key choices:

| Decision | Choice | Why |
|----------|--------|-----|
| Chunk size | 512 tokens / 64 overlap | Paragraph-level context, boundary coverage |
| Vector store | FAISS IndexFlatIP | Local, no signup, exact cosine, serializable |
| Embedding model | all-MiniLM-L6-v2 | Fast CPU, 384-dim, no API key, strong SBERT scores |
| LLM | Groq Llama 3.3 70B | Fast inference, free tier, used across portfolio |
| Background jobs | FastAPI BackgroundTasks | No Celery overhead, sufficient for single-worker |
| Rate limiting | slowapi | FastAPI-native, decorator-based, minimal setup |
| Metric tracked | `retrieval_latency_ms` | Bottleneck we own; LLM latency is external |

**Retrieval Fallback Threshold:** 
The FAISS cosine similarity minimum threshold is set low (`0.05` instead of strict boundaries like `0.20-0.40`). This ensures we don't return an abrupt `404 Not Found` API error if the user queries something missing from the text. Instead, we let the context pass to the LLaMA 3.3 LLM and allow it to gracefully reply: *"I don't have enough information in the uploaded documents to answer this question."*

**Known retrieval failure case:** Scanned/image PDFs return empty text from PyMuPDF. The system detects this (< 100 characters extracted) and returns a `failed` job status with a descriptive error. See `docs/design_decisions.md §2` for full analysis.

---

## Limitations & Future Work

- **Scanned PDFs:** OCR support (pytesseract + pdf2image) is a natural next step.
- **Multi-worker:** FAISS index is file-based; switch to Qdrant or Weaviate for distributed deployments.
- **Persistence:** Job store is in-memory; use Redis for production.
- **Auth:** No authentication on endpoints; add API key middleware for production.
- **Metadata filtering:** Currently no per-document filtering (all docs share one index). A production version would namespace by user/session.

---

## Tech Stack

| Component | Library | Version |
|-----------|---------|---------|
| API framework | FastAPI | 0.115.5 |
| ASGI server | Uvicorn | 0.32.1 |
| Validation | Pydantic v2 | 2.10.3 |
| Rate limiting | slowapi | 0.1.9 |
| Vector store | faiss-cpu | 1.9.0 |
| Embeddings | sentence-transformers | 3.3.1 |
| PDF parsing | PyMuPDF | 1.25.1 |
| LLM | Groq SDK | 0.13.0 |

---

