from sentence_transformers import SentenceTransformer
import numpy as np
from ..settings import settings

_model = None

def get_embedder() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(settings.EMBED_MODEL_NAME)
    return _model

def embed_texts(texts: list[str]) -> np.ndarray:
    model = get_embedder()
    # returns (n, dim)
    return model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)

def embed_query(text: str) -> np.ndarray:
    return embed_texts([text])[0]
