"""Lazy-loaded INT8 faster-whisper STT engine, fumble recovery, voice trainer & autocorrect."""
from .autocorrect import AutocorrectPipeline
from .engine import TranscriptResult, WhisperInt8Engine, is_hallucination
from .fumble_recovery import (
    apply_voice_phonetics,
    clean_fumbles,
    normalize_word_count,
    parse_spoken_repair,
)
from .trainer import DEFAULT_TRAINING_PHRASES, PhraseAdaptationResult, VoiceAdaptationTrainer, measure_noise_floor_rms

__all__ = [
    "AutocorrectPipeline",
    "DEFAULT_TRAINING_PHRASES",
    "PhraseAdaptationResult",
    "TranscriptResult",
    "VoiceAdaptationTrainer",
    "WhisperInt8Engine",
    "apply_voice_phonetics",
    "clean_fumbles",
    "is_hallucination",
    "measure_noise_floor_rms",
    "normalize_word_count",
    "parse_spoken_repair",
]
