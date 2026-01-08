from __future__ import annotations
from typing import TypedDict, Optional, List, Dict, Any
from langgraph.graph import StateGraph, END

from ..services.embed import embed_query
from ..services.vectordb_qdrant import search as q_search
from ..services.__rag_refine import rewrite_query, llm_rerank
from ..services.internal_LLM import chat

class QueryState(TypedDict, total=False):
    user_query: str
    top_k: int
    language: Optional[str]
    topic: Optional[str]

    rewritten_query: str
    hits: List[Dict[str, Any]]
    merged_hits: List[Dict[str, Any]]
    reranked_hits: List[Dict[str, Any]]
    answer: Optional[str]

def node_rewrite(state: QueryState) -> QueryState:
    # 선택: rewrite 꺼도 됨 (그냥 user_query 그대로 써도 됨)
    data = rewrite_query(state["user_query"]) # type: ignore
    state["rewritten_query"] = data["rewritten_query"]
    return state

def node_retrieve(state: QueryState) -> QueryState:
    q = state.get("rewritten_query") or state["user_query"] # type: ignore
    qv = embed_query(q).tolist()
    res = q_search(
        qv,
        top_k=state.get("top_k", 8),
        language=state.get("language"),
        topic=state.get("topic"),
    )

    hits: List[Dict[str, Any]] = []
    for r in res:
        p = r.payload or {}
        hits.append({
            "score": float(r.score),
            "video_id": p.get("video_id", ""),
            "title": p.get("title", ""),
            "channel": p.get("channel", ""),
            "start_sec": int(p.get("start_sec", 0)),
            "end_sec": int(p.get("end_sec", 0)),
            "url": p.get("url", ""),
            "text": p.get("text", ""),
            "topic": p.get("topic"),
            "language": p.get("language"),
        })
    state["hits"] = hits
    return state

def node_merge_close_segments(state: QueryState) -> QueryState:
    # 같은 video_id에서 시간적으로 가까우면 병합(가독성 ↑, LLM 컨텍스트 최적화)
    hits = sorted(state.get("hits", []), key=lambda x: (x["video_id"], x["start_sec"]))
    merged: List[Dict[str, Any]] = []

    for h in hits:
        if not merged:
            merged.append(h); continue
        last = merged[-1]
        if h["video_id"] == last["video_id"] and (h["start_sec"] - last["end_sec"]) <= 15:
            last["end_sec"] = max(last["end_sec"], h["end_sec"])
            last["text"] = (last["text"] + " " + h["text"]).strip()
            last["score"] = max(last["score"], h["score"])
            merged[-1] = last
        else:
            merged.append(h)

    state["merged_hits"] = merged
    return state

def node_rerank(state: QueryState) -> QueryState:
    # 옵션: LLM rerank (정교 검색)
    merged = state.get("merged_hits", state.get("hits", []))
    state["reranked_hits"] = llm_rerank(state["user_query"], merged, k=min(5, len(merged))) # type: ignore
    return state

def node_answer_generate(state: QueryState) -> QueryState:
    hits = state.get("reranked_hits") or state.get("merged_hits") or state.get("hits") or []
    # 컨텍스트를 “짧고 증거 중심”으로 제공
    ctx_lines = []
    for i, h in enumerate(hits, 1):
        ctx_lines.append(
            f"[{i}] {h.get('title','')} | {h.get('channel','')} | "
            f"{h.get('url')} | {h.get('start_sec')}~{h.get('end_sec')}s\n"
            f"{h.get('text','')}"
        )
    context = "\n\n".join(ctx_lines)

    system = (
        "You are an assistant answering using ONLY the provided video transcript segments.\n"
        "Rules:\n"
        "1) If info is insufficient, say what is missing.\n"
        "2) Provide a short answer first.\n"
        "3) Then list recommended timestamps as bullet points with the provided URLs.\n"
        "4) Do NOT invent sources. Use the URLs given.\n"
    )

    user = f"Question: {state['user_query']}\n\nSegments:\n{context}" # type: ignore

    ans = chat(
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.2,
    )
    state["answer"] = ans
    return state

def build_query_agent():
    g = StateGraph(QueryState)

    # ⚠️ 노드명은 state key와 겹치면 안 됨
    g.add_node("rewrite_node", node_rewrite)
    g.add_node("retrieve_node", node_retrieve)
    g.add_node("merge_node", node_merge_close_segments)
    g.add_node("rerank_node", node_rerank)
    g.add_node("answer_node", node_answer_generate)

    g.set_entry_point("rewrite_node")
    g.add_edge("rewrite_node", "retrieve_node")
    g.add_edge("retrieve_node", "merge_node")
    g.add_edge("merge_node", "rerank_node")
    g.add_edge("rerank_node", "answer_node")
    g.add_edge("answer_node", END)

    return g.compile()
