from typing import TypedDict, List, Dict, Any, Optional
from langgraph.graph import StateGraph, END

from ..services.youtube_search import search_videos
from ..services.audio_download import download_audio
from ..services.transcribe import transcribe_with_whisper
from ..services.chunking import build_time_chunks
from ..services.embed import embed_texts, get_embedder
from ..services.vectordb_qdrant import ensure_collection, upsert_chunks
from pathlib import Path
import hashlib

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
AUDIO_DIR = DATA_DIR / "audio"

def stable_point_id(video_id: str, start_sec: int, end_sec: int, text: str) -> int:
    raw = f"{video_id}|{start_sec}|{end_sec}|{text}".encode("utf-8")
    h = hashlib.sha1(raw).hexdigest()[:16]
    return int(h, 16)

class IngestState(TypedDict, total=False):
    topic: str
    language: Optional[str]
    max_results: int
    whisper_model: str
    chunk_max_seconds: int
    chunk_overlap_seconds: int

    videos: List[Dict[str, Any]]       # video_id/title/channel/url...
    current_video: Dict[str, Any]
    segments: List[Dict[str, Any]]
    chunks: List[Dict[str, Any]]
    points: List[Dict[str, Any]]

    ingested_videos: int
    ingested_chunks: int

def node_search(state: IngestState) -> IngestState:
    items = search_videos(
        topic=state["topic"], # type: ignore
        max_results=state.get("max_results", 20),
        language=state.get("language")
    )
    state["videos"] = items
    state["ingested_videos"] = 0
    state["ingested_chunks"] = 0
    return state

def node_prepare_collection(state: IngestState) -> IngestState:
    model = get_embedder()
    ensure_collection(model.get_sentence_embedding_dimension()) # type: ignore
    return state

def node_next_video(state: IngestState) -> IngestState:
    videos = state.get("videos", [])
    if not videos:
        state["current_video"] = {}
        return state
    state["current_video"] = videos.pop(0)
    state["videos"] = videos
    return state

def node_download(state: IngestState) -> IngestState:
    v = state["current_video"] # type: ignore
    audio_path = download_audio(v["video_id"], AUDIO_DIR)
    v["audio_path"] = str(audio_path)
    state["current_video"] = v
    return state

def node_transcribe(state: IngestState) -> IngestState:
    v = state["current_video"] # type: ignore
    tr = transcribe_with_whisper(
        Path(v["audio_path"]),
        model_name=state.get("whisper_model", "base"),
        language=state.get("language")
    )
    state["segments"] = tr.get("segments", [])
    v["detected_language"] = tr.get("language")
    state["current_video"] = v
    return state

def node_chunk_embed(state: IngestState) -> IngestState:
    v = state["current_video"] # type: ignore
    chunks = build_time_chunks(
        state.get("segments", []),
        max_seconds=state.get("chunk_max_seconds", 30),
        overlap_seconds=state.get("chunk_overlap_seconds", 5)
    )
    state["chunks"] = chunks
    if not chunks:
        state["points"] = []
        return state

    vectors = embed_texts([c["text"] for c in chunks])
    points = []
    for i, c in enumerate(chunks):
        start_sec = int(c["start"])
        end_sec = int(c["end"])
        url = v.get("url") or f"https://www.youtube.com/watch?v={v['video_id']}"
        deeplink = f"{url}&t={start_sec}s" if "?" in url else f"{url}?t={start_sec}s"

        payload = {
            "video_id": v["video_id"],
            "title": v.get("title", ""),
            "channel": v.get("channel", ""),
            "language": state.get("language") or v.get("detected_language"),
            "topic": state.get("topic"),
            "start_sec": start_sec,
            "end_sec": end_sec,
            "url": deeplink,
            "text": c["text"],
        }
        pid = stable_point_id(v["video_id"], start_sec, end_sec, c["text"])
        points.append({"id": pid, "vector": vectors[i].tolist(), "payload": payload})

    state["points"] = points
    return state

def node_upsert(state: IngestState) -> IngestState:
    points = state.get("points", [])
    if points:
        upsert_chunks(points)
        state["ingested_chunks"] = state.get("ingested_chunks", 0) + len(points)
        state["ingested_videos"] = state.get("ingested_videos", 0) + 1
    return state

def should_continue(state: IngestState) -> str:
    # videos 리스트가 남아있으면 계속
    return "continue" if state.get("videos") else "done"

def build_ingest_graph():
    g = StateGraph(IngestState)
    g.add_node("search", node_search)
    g.add_node("prepare_collection", node_prepare_collection)
    g.add_node("next_video", node_next_video)
    g.add_node("download", node_download)
    g.add_node("transcribe", node_transcribe)
    g.add_node("chunk_embed", node_chunk_embed)
    g.add_node("upsert", node_upsert)

    g.set_entry_point("search")
    g.add_edge("search", "prepare_collection")
    g.add_edge("prepare_collection", "next_video")
    g.add_edge("next_video", "download")
    g.add_edge("download", "transcribe")
    g.add_edge("transcribe", "chunk_embed")
    g.add_edge("chunk_embed", "upsert")

    g.add_conditional_edges("upsert", should_continue, {
        "continue": "next_video",
        "done": END
    })
    return g.compile()
