from __future__ import annotations
from typing import Dict, Any, List
from .internal_LLM import chat

def rewrite_query(user_query: str) -> Dict[str, Any]:
    """
    반환:
      - rewritten_query: 검색에 최적화된 질의
      - filters: (선택) topic/language 같은 힌트
      - keywords: (선택) 핵심 키워드
    """
    system = (
        "You are a search query optimizer for a vector search RAG system. "
        "Rewrite the user question into a concise search query. "
        "Return JSON ONLY with keys: rewritten_query, keywords (list). "
        "Do not include markdown."
    )
    user = f"User question: {user_query}"

    out = chat(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.0,
    )

    # JSON 파싱이 실패할 수 있으므로 방어적으로 처리
    import json
    try:
        data = json.loads(out)
        rq = (data.get("rewritten_query") or user_query).strip()
        kw = data.get("keywords") or []
        return {"rewritten_query": rq, "keywords": kw}
    except Exception:
        # 실패하면 원문 그대로
        return {"rewritten_query": user_query, "keywords": []}

def llm_rerank(user_query: str, hits: List[Dict[str, Any]], k: int = 5) -> List[Dict[str, Any]]:
    """
    LLM으로 top-k 재정렬. (비용/시간 고려해 옵션으로 사용)
    hits: [{"title","url","start_sec","end_sec","text","score",...}, ...]
    """
    # 후보가 적으면 그대로
    if len(hits) <= k:
        return hits

    system = (
        "You are a reranker. Select the most relevant segments to answer the question. "
        "Return a JSON array of indices (0-based) in best-to-worst order, max length k. "
        "JSON ONLY. No markdown."
    )

    lines = []
    for i, h in enumerate(hits):
        lines.append(
            f"[{i}] title={h.get('title','')} start={h.get('start_sec')} end={h.get('end_sec')} "
            f"url={h.get('url')} text={h.get('text','')[:300]}"
        )

    user = f"Question: {user_query}\n\nCandidates:\n" + "\n".join(lines)

    out = chat(
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.0,
    )

    import json
    try:
        idxs = json.loads(out)
        picked = []
        for idx in idxs[:k]:
            if isinstance(idx, int) and 0 <= idx < len(hits):
                picked.append(hits[idx])
        return picked if picked else hits[:k]
    except Exception:
        return hits[:k]
