import requests
from typing import Optional, List, Dict
from ..settings import settings

YOUTUBE_SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"
YOUTUBE_VIDEOS_URL = "https://www.googleapis.com/youtube/v3/videos"

def search_videos(topic: str, max_results: int = 20, language: Optional[str] = None, published_after: Optional[str] = None) -> List[Dict]:
    if not settings.YOUTUBE_API_KEY:
        raise ValueError("YOUTUBE_API_KEY is missing in .env")

    params = {
        "key": settings.YOUTUBE_API_KEY,
        "part": "snippet",
        "q": topic,
        "type": "video",
        "maxResults": max_results,
        "safeSearch": "none",
    }
    if language:
        params["relevanceLanguage"] = language
    if published_after:
        params["publishedAfter"] = published_after

    r = requests.get(YOUTUBE_SEARCH_URL, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()

    video_ids = [item["id"]["videoId"] for item in data.get("items", []) if item.get("id", {}).get("videoId")]
    if not video_ids:
        return []

    # Fetch video details for title/channel (snippet)
    params2 = {
        "key": settings.YOUTUBE_API_KEY,
        "part": "snippet,contentDetails",
        "id": ",".join(video_ids),
        "maxResults": len(video_ids),
    }
    r2 = requests.get(YOUTUBE_VIDEOS_URL, params=params2, timeout=30)
    r2.raise_for_status()
    details = r2.json()

    out = []
    for item in details.get("items", []):
        sn = item.get("snippet", {})
        out.append({
            "video_id": item["id"],
            "title": sn.get("title", ""),
            "channel": sn.get("channelTitle", ""),
            "published_at": sn.get("publishedAt", ""),
            "language_hint": language,
            "url": f"https://www.youtube.com/watch?v={item['id']}"
        })
    return out
