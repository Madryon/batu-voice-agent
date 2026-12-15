"""Whisper-sensitive audio capture, ONNX wake word, and Silero ONNX VAD."""
from .capture import AudioCaptureStream, HighPassFilter, rms_soft_limit_agc
from .vad import SileroOnnxVAD, SpeechSegmenter
from .wake_word import MediaPlaybackGuard, WakeWordDetector

__all__ = [
    "AudioCaptureStream",
    "HighPassFilter",
    "MediaPlaybackGuard",
    "SileroOnnxVAD",
    "SpeechSegmenter",
    "WakeWordDetector",
    "rms_soft_limit_agc",
]
