import os
from dotenv import load_dotenv
load_dotenv()
import time
import uuid
import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from models import QueryRequest, AnswerResponse, IngestResponse, StatusResponse
from ingest import ingest_document, get_job_status, JOB_STORE
from retriever import retrieve_chunks
from generator import generate_answer
from metrics import log_metric

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

limiter = Limiter(key_func=get_remote_address)

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("RAG QA System starting up...")
    os.makedirs("uploads", exist_ok=True)
    os.makedirs("vector_store", exist_ok=True)
    yield
    logger.info("RAG QA System shutting down...")

app = FastAPI(
    title="RAG-Based Question Answering System",
    description="Upload documents (PDF/TXT) and ask questions answered via Retrieval-Augmented Generation.",
    version="1.0.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Allow the local frontend (file://) and any localhost port to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # fine for local dev
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_model=StatusResponse)
def root():
    """Health check endpoint."""
    return StatusResponse(status="ok", message="RAG QA System is running.")


@app.post("/ingest", response_model=IngestResponse, status_code=202)
@limiter.limit("10/minute")
async def ingest(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    """
    Upload a PDF or TXT document for ingestion.
    Processing happens asynchronously in the background.
    Returns a job_id to track progress via GET /status/{job_id}.
    """
    allowed_types = {"application/pdf", "text/plain"}
    allowed_extensions = {".pdf", ".txt"}

    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported file type '{ext}'. Only .pdf and .txt are accepted.",
        )

    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=422, detail="Uploaded file is empty.")
    if len(content) > 20 * 1024 * 1024:  # 20 MB limit
        raise HTTPException(status_code=413, detail="File too large. Max size is 20 MB.")

    job_id = str(uuid.uuid4())
    save_path = f"uploads/{job_id}{ext}"

    with open(save_path, "wb") as f:
        f.write(content)

    JOB_STORE[job_id] = {"status": "queued", "filename": file.filename, "chunks": 0}
    background_tasks.add_task(ingest_document, job_id, save_path, ext)

    logger.info(f"Ingestion queued: job_id={job_id}, file={file.filename}")
    return IngestResponse(job_id=job_id, status="queued", filename=file.filename)


@app.get("/status/{job_id}", response_model=IngestResponse)
def job_status(job_id: str):
    """Check the status of a document ingestion job."""
    info = get_job_status(job_id)
    if info is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return IngestResponse(
        job_id=job_id,
        status=info["status"],
        filename=info.get("filename", ""),
        chunks_indexed=info.get("chunks", 0),
        error=info.get("error"),
    )


@app.post("/query", response_model=AnswerResponse)
@limiter.limit("20/minute")
async def query(request: Request, body: QueryRequest):
    """
    Ask a question. The system retrieves relevant document chunks
    and generates an answer using the Groq LLM.
    """
    if not body.query.strip():
        raise HTTPException(status_code=422, detail="Query cannot be empty.")

    t0 = time.time()
    chunks = retrieve_chunks(body.query, top_k=body.top_k)
    retrieval_latency_ms = round((time.time() - t0) * 1000, 2)

    if not chunks:
        raise HTTPException(
            status_code=404,
            detail="No relevant documents found. Please ingest documents first.",
        )

    answer, sources = generate_answer(body.query, chunks)

    log_metric(
        query=body.query,
        top_k=body.top_k,
        retrieval_latency_ms=retrieval_latency_ms,
        num_sources=len(sources),
    )

    logger.info(f"Query answered in {retrieval_latency_ms}ms | sources={len(sources)}")

    return AnswerResponse(
        answer=answer,
        sources=sources,
        retrieval_latency_ms=retrieval_latency_ms,
    )


@app.get("/metrics/summary")
def metrics_summary():
    """Return a summary of tracked retrieval latency metrics."""
    import json

    metrics_path = "metrics.jsonl"
    if not os.path.exists(metrics_path):
        return {"message": "No metrics recorded yet.", "total_queries": 0}

    records = []
    with open(metrics_path) as f:
        for line in f:
            try:
                records.append(json.loads(line.strip()))
            except Exception:
                pass

    if not records:
        return {"message": "No metrics recorded yet.", "total_queries": 0}

    latencies = [r["retrieval_latency_ms"] for r in records if "retrieval_latency_ms" in r]
    return {
        "total_queries": len(records),
        "avg_retrieval_latency_ms": round(sum(latencies) / len(latencies), 2),
        "min_retrieval_latency_ms": min(latencies),
        "max_retrieval_latency_ms": max(latencies),
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)