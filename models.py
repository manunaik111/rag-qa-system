from pydantic import BaseModel, Field, field_validator
from typing import Optional, List


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000, description="The question to answer.")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of chunks to retrieve.")

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Query must not be blank or whitespace.")
        return v.strip()

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"query": "What is the main topic of the uploaded document?", "top_k": 3}
            ]
        }
    }


class AnswerResponse(BaseModel):
    answer: str = Field(..., description="LLM-generated answer based on retrieved chunks.")
    sources: List[str] = Field(..., description="Source chunk excerpts used for the answer.")
    retrieval_latency_ms: float = Field(..., description="Time taken for vector retrieval in milliseconds.")


class IngestResponse(BaseModel):
    job_id: str = Field(..., description="Unique ID to track this ingestion job.")
    status: str = Field(..., description="One of: queued, processing, done, failed.")
    filename: Optional[str] = Field(default=None, description="Original uploaded filename.")
    chunks_indexed: Optional[int] = Field(default=0, description="Number of chunks added to vector store.")
    error: Optional[str] = Field(default=None, description="Error message if status is failed.")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "job_id": "abc123",
                    "status": "done",
                    "filename": "report.pdf",
                    "chunks_indexed": 42,
                    "error": None,
                }
            ]
        }
    }


class StatusResponse(BaseModel):
    status: str
    message: str