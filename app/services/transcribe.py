from pathlib import Path
from typing import Dict, Any, Optional
import whisper

def transcribe_with_whisper(audio_path: Path, model_name: str = "base", language: Optional[str] = None) -> Dict[str, Any]:
    model = whisper.load_model(model_name)
    # fp16=False는 CPU에서도 안정적으로 동작
    result = model.transcribe(str(audio_path), fp16=False, language=language)
    return result  # contains "segments": [{start,end,text}, ...]
