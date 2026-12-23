"""Lazy-loaded INT8 faster-whisper STT engine, fumble recovery, voice trainer & autocorrect."""
from .autocorrect import AutocorrectPipeline
from .cloud_stt import GeminiAudioSTT, HybridSTTEngine, pcm_f32_to_wav_bytes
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
    "GeminiAudioSTT",
    "HybridSTTEngine",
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
    "pcm_f32_to_wav_bytes",
]
