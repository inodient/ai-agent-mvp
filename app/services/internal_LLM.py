from __future__ import annotations
import os
import httpx
from typing import List, Dict, Any, Optional
import requests

BASE_URL = os.getenv("INTERNAL_LLM_BASE_URL", "").rstrip("/")
API_KEY = os.getenv("INTERNAL_LLM_API_KEY", "")
MODEL = os.getenv("INTERNAL_LLM_MODEL", "gpt-4o-mini")
TIMEOUT = float(os.getenv("INTERNAL_LLM_TIMEOUT", "60"))

class InternalLLMError(RuntimeError):
    pass

def _headers() -> Dict[str, str]:

    print( "API_KEY:", API_KEY )

    h = {"Content-Type": "application/json"}
    if API_KEY:
        h["Authorization"] = f"Bearer {API_KEY}"
    return h

# def chat(messages: List[Dict[str, str]], model: Optional[str] = None, temperature: float = 0.2) -> str:
#     """
#     OpenAI-compatible: POST {BASE_URL}/v1/chat/completions
#     """
#     if not BASE_URL:
#         raise InternalLLMError("INTERNAL_LLM_BASE_URL is not set")

#     payload: Dict[str, Any] = {
#         "model": model or MODEL,
#         "messages": messages,
#         "temperature": temperature,
#     }

#     url = f"{BASE_URL}/v1/chat/completions"
#     with httpx.Client(timeout=TIMEOUT) as client:
#         r = client.post(url, headers=_headers(), json=payload)
#         if r.status_code >= 400:
#             raise InternalLLMError(f"LLM HTTP {r.status_code}: {r.text[:500]}")
#         data = r.json()

#     # OpenAI-like response
#     try:
#         return data["choices"][0]["message"]["content"].strip()
#     except Exception as e:
#         raise InternalLLMError(f"Unexpected LLM response shape: {e}; body={str(data)[:500]}")

def chat(messages: List[Dict[str, str]], model: Optional[str] = None, temperature: float = 0.2) -> str:
# def chat(user_message, system_prompt=None, temperature=0.2, max_tokens=512, model=MODEL, timeout=60):
    # messages = []
    # if system_prompt:
    #     messages.append({"role": "system", "content": system_prompt})
    # messages.append({"role": "user", "content": user_message})

    payload: Dict[str, Any] = {
        "model": model or MODEL,
        "messages": messages,
        "temperature": temperature,
    }

    resp = requests.post( BASE_URL, headers=_headers(), json=payload, timeout=TIMEOUT )
    resp.raise_for_status()
    data = resp.json()

    try:
        return data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        raise InternalLLMError(f"Unexpected LLM response shape: {e}; body={str(data)[:500]}")