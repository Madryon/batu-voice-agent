#!/usr/bin/env python3
"""Usage: python tests/benchmark_stt.py WAV_DIR MODEL_DIR [--language auto|en|hi] [--beam 1]
WAV_DIR holds 16 kHz mono 16-bit files, each with a same-named .txt of the expected words."""
import argparse
import logging
import sys
import time
import wave
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import voice_agent as va
from rapidfuzz import fuzz

ap = argparse.ArgumentParser()
ap.add_argument("wav_dir", type=Path)
ap.add_argument("model_dir", type=Path)
ap.add_argument("--language", default="auto", choices=("auto", "en", "hi"))
ap.add_argument("--beam", type=int, default=1)
a = ap.parse_args()

cfg = va.AgentConfig()
stt = va.WhisperSTT(a.model_dir, replace(cfg.stt, beam_size=a.beam), logging.getLogger("bench"))
scores, times = [], []
for path in sorted(a.wav_dir.glob("*.wav")):
    expected = path.with_suffix(".txt")
    if not expected.is_file():
        continue
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
            print("skip (need 16 kHz mono 16-bit):", path.name)
            continue
        pcm = w.readframes(w.getnframes())
    t0 = time.perf_counter()
    res = stt.transcribe(pcm, a.language)
    times.append(time.perf_counter() - t0)
    want = va.normalize_hinglish(expected.read_text(encoding="utf-8").strip())
    scores.append(fuzz.ratio(want, va.normalize_hinglish(res.text)))
    print(f"{path.name}: {times[-1]:.2f}s  {scores[-1]:.0f}%  {res.text!r}")
if not scores:
    sys.exit("No usable .wav + .txt pairs found.")
print(f"\nFiles: {len(scores)} | match: {sum(scores) / len(scores):.1f}% | avg: {sum(times) / len(times):.2f}s")
