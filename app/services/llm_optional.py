from typing import List, Dict
from ..settings import settings

def llm_answer(query: str, hits: List[Dict]) -> str:
    """
    Optional: OpenAI API key가 있을 때만 사용.
    """
    if not settings.OPENAI_API_KEY:
        return ""

    from openai import OpenAI
    client = OpenAI(api_key=settings.OPENAI_API_KEY)

    context_lines = []
    for i, h in enumerate(hits, 1):
        context_lines.append(
            f"[{i}] title={h['title']} start={h['start_sec']} end={h['end_sec']} url={h['url']}\ntext={h['text']}"
        )
    context = "\n\n".join(context_lines)

    prompt = f"""You are a helpful assistant. Use ONLY the given segments to answer.
Return a short answer in Korean, and include recommended timestamp links.

User question: {query}

Segments:
{context}
"""
    resp = client.chat.completions.create(
        model=settings.OPENAI_MODEL,
        messages=[{"role":"user","content":prompt}],
        temperature=0.2
    )
    return resp.choices[0].message.content.strip() # type: ignore
