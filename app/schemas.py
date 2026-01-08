from pydantic import BaseModel, Field
from typing import List, Optional

class SearchRequest(BaseModel):
    topic: str
    language: Optional[str] = None       # e.g. "en", "ko"
    max_results: int = Field(default=20, ge=1, le=50)
    published_after: Optional[str] = None   # RFC3339 e.g. "2025-01-01T00:00:00Z"

class SearchResponse(BaseModel):
    items: List[dict]

class VideoMeta(BaseModel):
    video_id: str
    title: str = ""
    channel: str = ""
    url: str = ""
    published_at: Optional[str] = None
    language: Optional[str] = None

class IngestRequest(BaseModel):
    vidoe_ids: List[VideoMeta]
    language: Optional[str] = None
    topic: Optional[str] = None
    whisper_model: str = "base"
    chunk_max_seconds: int = 30
    chunk_overlap_seconds: int = 5

class IngestResponse(BaseModel):
    ingested_vidoes: int
    ingested_chunks: int

# class QueryRequest(BaseModel):
#     query: str
#     topic: Optional[str] = None
#     top_k: int = Field(default=8, ge=1, le=30)
#     language: Optional[str] = None
#     use_llm: bool = False

class QueryRequest(BaseModel):
    query: str
    topic: Optional[str] = None
    top_k: int = Field(default=8, ge=1, le=30)
    language: Optional[str] = None

class QueryHit(BaseModel):
    score: float
    vidoe_id: str
    title: str
    channel: str
    start_sec: int
    end_sec: int
    url: str
    text: str

class QueryResponse(BaseModel):
    hits: List[QueryHit]
    answer: Optional[str] = None