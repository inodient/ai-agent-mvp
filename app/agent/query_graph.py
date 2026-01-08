from typing import TypedDict, List, Dict, Any, Optional
from langgraph.graph import StateGraph, END
from ..services.embed import embed_query
from ..services.vectordb_qdrant import search as q_search
from ..services.llm_optional import llm_answer

class QueryState(TypedDict, total=False):
    query: str
    top_k: int
    language: Optional[str]
    topic: Optional[str]
    use_llm: bool

    hits: List[Dict[str, Any]]
    merged_hits: List[Dict[str, Any]]
    answer: Optional[str]

def node_retrieve(state: QueryState) -> QueryState:
    qv = embed_query(state["query"]).tolist() # type: ignore
    res = q_search(qv, top_k=state.get("top_k", 8), language=state.get("language"), topic=state.get("topic"))
    hits = []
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
        })
    state["hits"] = hits
    return state

def node_rerank_merge(state: QueryState) -> QueryState:
    # 규칙 기반: 같은 video_id에서 start가 15초 이내로 붙어있으면 하나로 병합
    hits = sorted(state.get("hits", []), key=lambda x: (x["video_id"], x["start_sec"]))
    merged = []
    for h in hits:
        if not merged:
            merged.append(h)
            continue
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

def node_answer(state: QueryState) -> QueryState:
    if state.get("use_llm"):
        state["answer"] = llm_answer(state["query"], state.get("merged_hits") or state.get("hits") or []) # type: ignore
    else:
        state["answer"] = None
    return state

def build_query_graph():
    g = StateGraph(QueryState)
    g.add_node("retrieve", node_retrieve)
    g.add_node("rerank_merge", node_rerank_merge)
    g.add_node("answer_node", node_answer)

    g.set_entry_point("retrieve")
    g.add_edge("retrieve", "rerank_merge")
    g.add_edge("rerank_merge", "answer_node")
    g.add_edge("answer_node", END)
    return g.compile()
