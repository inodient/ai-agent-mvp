from fastapi import FastAPI
from pathlib import Path
from typing import List
import hashlib

from .schemas import (
    SearchRequest, SearchResponse,
    VideoMeta, IngestRequest, IngestResponse,
    QueryRequest, QueryResponse, QueryHit
)
from .services.youtube_search import search_videos
from .services.audio_download import download_audio
from .services.transcribe import transcribe_with_whisper
from .services.chunking import build_time_chunks
from .services.embed import embed_texts, embed_query, get_embedder
from .services.vectordb_qdrant import ensure_collection, upsert_chunks, search as q_search
from .services.llm_optional import llm_answer
from .agent.ingest_graph import build_ingest_graph
from .agent.query_graph import build_query_graph
from .agent.query_agent import build_query_agent

app = FastAPI(title="YouTube Whisper RAG Agent (MVP)")

QUERY_AGENT = build_query_agent()

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
AUDIO_DIR = DATA_DIR / "audio"

def stable_point_id(video_id: str, start_sec: int, end_sec: int, text: str) -> int:
    # Qdrant point id can be int; create stable hash -> int
    raw = f"{video_id}|{start_sec}|{end_sec}|{text}".encode("utf-8")
    h = hashlib.sha1(raw).hexdigest()[:16]
    return int(h, 16)

@app.on_event("startup")
def startup():
    # initialize embedder and ensure collection with correct dim
    model = get_embedder()
    dim = model.get_sentence_embedding_dimension()
    ensure_collection(dim) # type: ignore

@app.post("/ingest/search", response_model=SearchResponse)
def api_search(req: SearchRequest):
    items = search_videos(
        topic=req.topic,
        max_results=req.max_results,
        language=req.language,
        published_after=req.published_after,
    )
    return {"items": items}


@app.post("/ingest/run", response_model=IngestResponse)
def api_ingest(req: IngestRequest):
    ingested_chunks = 0
    ingested_videos = 0

    for v in req.videos: # type: ignore
        vid = v.video_id
        audio_path = download_audio(vid, AUDIO_DIR)

        tr = transcribe_with_whisper(audio_path, model_name=req.whisper_model, language=v.language)
        segments = tr.get("segments", [])

        chunks = build_time_chunks(
            segments,
            max_seconds=req.chunk_max_seconds,
            overlap_seconds=req.chunk_overlap_seconds
        )
        if not chunks:
            continue

        texts = [c["text"] for c in chunks]
        vectors = embed_texts(texts)

        points = []
        for i, c in enumerate(chunks):
            start_sec = int(c["start"])
            end_sec = int(c["end"])
            url = v.url or f"https://www.youtube.com/watch?v={vid}"
            deeplink = f"{url}&t={start_sec}s" if "?" in url else f"{url}?t={start_sec}s"

            payload = {
                "video_id": vid,
                "title": v.title,
                "channel": v.channel,
                "published_at": v.published_at,
                "language": v.language or tr.get("language", None),
                "topic": req.topic,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "url": deeplink,
                "text": c["text"],
            }

            pid = stable_point_id(vid, start_sec, end_sec, c["text"])
            points.append({"id": pid, "vector": vectors[i].tolist(), "payload": payload})

        upsert_chunks(points)
        ingested_chunks += len(points)
        ingested_videos += 1

    return {"ingested_videos": ingested_videos, "ingested_chunks": ingested_chunks}


# @app.post("/ingest/run", response_model=IngestResponse)
# def api_ingest(req: IngestRequest):
#     ingested_chunks = 0
#     ingested_videos = 0

#     for vid in req.video_ids:
#         # 1) download audio
#         audio_path = download_audio(vid, AUDIO_DIR)

#         # 2) transcribe
#         tr = transcribe_with_whisper(audio_path, model_name=req.whisper_model, language=req.language)
#         segments = tr.get("segments", [])

#         # 3) chunk
#         chunks = build_time_chunks(segments, max_seconds=req.chunk_max_seconds, overlap_seconds=req.chunk_overlap_seconds)
#         if not chunks:
#             continue

#         # 4) embed
#         texts = [c["text"] for c in chunks]
#         vectors = embed_texts(texts)

#         # 5) upsert to qdrant (vector + payload)
#         points = []
#         for i, c in enumerate(chunks):
#             start_sec = int(c["start"])
#             end_sec = int(c["end"])
#             url = f"https://www.youtube.com/watch?v={vid}&t={start_sec}s"

#             payload = {
#                 "video_id": vid,
#                 "title": tr.get("text", "")[:1] and "" or "",  # placeholder (아래에서 title/channel은 검색 단계에서 넣는 걸 권장)
#                 "channel": "",
#                 "language": req.language or tr.get("language", None),
#                 "topic": req.topic,
#                 "start_sec": start_sec,
#                 "end_sec": end_sec,
#                 "url": url,
#                 "text": c["text"],
#             }

#             pid = stable_point_id(vid, start_sec, end_sec, c["text"])
#             points.append({"id": pid, "vector": vectors[i].tolist(), "payload": payload})

#         upsert_chunks(points)
#         ingested_chunks += len(points)
#         ingested_videos += 1

#     return {"ingested_videos": ingested_videos, "ingested_chunks": ingested_chunks}

# @app.post("/query", response_model=QueryResponse)
# def api_query(req: QueryRequest):
#     qv = embed_query(req.query).tolist()
#     res = q_search(qv, top_k=req.top_k, language=req.language, topic=req.topic) # type: ignore

#     hits = []
#     for r in res:
#         p = r.payload or {}
#         hits.append({
#             "score": float(r.score),
#             "video_id": p.get("video_id", ""),
#             "title": p.get("title", ""),
#             "channel": p.get("channel", ""),
#             "start_sec": int(p.get("start_sec", 0)),
#             "end_sec": int(p.get("end_sec", 0)),
#             "url": p.get("url", ""),
#             "text": p.get("text", ""),
#         })

#     answer = None
#     if req.use_llm:
#         answer = llm_answer(req.query, hits) or None

#     return {"hits": hits, "answer": answer}


@app.post("/agent/ingest/run")
def agent_ingest_run(topic: str, language: str = "en", max_results: int = 5):
    graph = build_ingest_graph()
    state = graph.invoke({
        "topic": topic,
        "language": language,
        "max_results": max_results,
        "whisper_model": "base",
        "chunk_max_seconds": 30,
        "chunk_overlap_seconds": 5
    })
    return {
        "ingested_videos": state.get("ingested_videos", 0),
        "ingested_chunks": state.get("ingested_chunks", 0)
    }

# @app.post("/agent/query")
# def agent_query(req: QueryRequest):
#     graph = build_query_graph()
#     state = graph.invoke({
#         "query": req.query,
#         "top_k": req.top_k,
#         "language": req.language,
#         "topic": req.topic, # type: ignore
#         "use_llm": req.use_llm
#     })
#     return {"hits": state.get("merged_hits", state.get("hits", [])), "answer": state.get("answer")}


# @app.post("/agent/query")
# def agent_query(req: QueryRequest):
#     graph = build_query_graph()
#     state = graph.invoke({
#         "query": req.query,
#         "top_k": req.top_k,
#         "language": req.language,
#         "topic": req.topic, # type: ignore
#         "use_llm": req.use_llm
#     })
#     return {"hits": state.get("merged_hits", state.get("hits", [])), "answer": state.get("answer")}


@app.post("/agent/query")
def agent_query(req: QueryRequest):
    out = QUERY_AGENT.invoke({
        "user_query": req.query,
        "top_k": req.top_k,
        "language": req.language,
        "topic": getattr(req, "topic", None),  # topic 필드 없을 수도 있으니 방어
    })

    # 결과 hits는 reranked 기준으로 반환
    hits = out.get("reranked_hits") or out.get("merged_hits") or out.get("hits") or []
    return {
        "answer": out.get("answer"),
        "hits": hits
    }
