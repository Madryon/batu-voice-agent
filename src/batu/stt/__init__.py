"""Lazy-loaded INT8 faster-whisper STT engine and SymSpell + SQLite autocorrect pipeline."""
from .autocorrect import AutocorrectPipeline
from .engine import TranscriptResult, WhisperInt8Engine, is_hallucination

__all__ = [
    "AutocorrectPipeline",
    "TranscriptResult",
    "WhisperInt8Engine",
    "is_hallucination",
]
