from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.http import models
from ..settings import settings

def get_client() -> QdrantClient:
    return QdrantClient(url=settings.QDRANT_URL)

def ensure_collection(vector_size: int):
    client = get_client()
    collection = settings.QDRANT_COLLECTION
    exists = False
    try:
        client.get_collection(collection)
        exists = True
    except Exception:
        exists = False

    if not exists:
        client.create_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
        )

def upsert_chunks(points: List[Dict[str, Any]]):
    """
    points: [{id:int, vector:list[float], payload:dict}]
    """
    client = get_client()
    collection = settings.QDRANT_COLLECTION
    q_points = [
        models.PointStruct(id=p["id"], vector=p["vector"], payload=p["payload"])
        for p in points
    ]
    client.upsert(collection_name=collection, points=q_points)

def search(query_vector: List[float], top_k: int = 8, language: Optional[str] = None, topic: Optional[str] = None):
    client = get_client()
    collection = settings.QDRANT_COLLECTION

    must = []
    if language:
        must.append(models.FieldCondition(key="language", match=models.MatchValue(value=language)))
    if topic:
        must.append(models.FieldCondition(key="topic", match=models.MatchValue(value=topic)))

    query_filter = models.Filter(must=must) if must else None

    res = client.search(
        collection_name=collection,
        query_vector=query_vector,
        limit=top_k,
        query_filter=query_filter,
        with_payload=True,
        with_vectors=False,
    )
    return res
