from typing import List, Dict, Any

def build_time_chunks(segments: List[Dict[str, Any]], max_seconds: int = 30, overlap_seconds: int = 5) -> List[Dict[str, Any]]:
    """
    Whisper segments -> time-based chunks preserving start/end.
    """
    if not segments:
        return []

    chunks = []
    cur_text = []
    cur_start = segments[0]["start"]
    cur_end = segments[0]["end"]

    def flush():
        nonlocal cur_text, cur_start, cur_end
        text = " ".join([t.strip() for t in cur_text if t.strip()]).strip()
        if text:
            chunks.append({"start": int(cur_start), "end": int(cur_end), "text": text})
        cur_text = []

    for seg in segments:
        s, e, t = seg["start"], seg["end"], seg.get("text", "")
        # if adding this segment exceeds max window -> flush
        if (e - cur_start) > max_seconds and cur_text:
            flush()
            # overlap: start slightly before current segment
            cur_start = max(0, int(s) - overlap_seconds)
        if not cur_text:
            cur_start = cur_start if cur_start is not None else s
        cur_end = e
        cur_text.append(t)

    flush()
    return chunks
