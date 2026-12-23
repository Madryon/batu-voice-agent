#!/usr/bin/env python3
"""Interactive offline voice calibration & personal correction trainer for Batu.

Usage:
  python scripts/train_voice.py [--model base.en|small.en|small] [--mock]

1. Measures your ambient room/mic noise floor for 1.5 s (stopping fan hiss hallucinations).
2. Prompts you to speak 15 high-frequency commands & dictation phrases into your mic.
3. Saves every mishearing automatically into SQLite `data/batu_memory.db` (`corrections`),
   which Batu applies both BEFORE command routing and during dictation + Whisper hotwords.
"""
from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from batu.audio import AudioCaptureStream, SileroOnnxVAD, SpeechSegmenter  # noqa: E402
from batu.config import BatuConfig, load_config, resolve_runtime_profile  # noqa: E402
from batu.core import MemoryStore  # noqa: E402
from batu.stt import (  # noqa: E402
    DEFAULT_TRAINING_PHRASES,
    AutocorrectPipeline,
    VoiceAdaptationTrainer,
    WhisperInt8Engine,
    measure_noise_floor_rms,
)


def run_interactive_training(
    *,
    cfg: Optional[BatuConfig] = None,
    model_name: Optional[str] = None,
    use_mock: bool = False,
    seed_defaults: bool = False,
) -> int:
    conf = cfg or load_config(ROOT / "config.yaml")
    runtime = resolve_runtime_profile(conf)
    chosen_model = model_name or runtime.stt_model_name
    mem = MemoryStore(conf.paths.db_path)
    autocorrect = AutocorrectPipeline(memory=mem, whitelist=conf.hotwords, use_bundled_dicts=not use_mock)
    trainer = VoiceAdaptationTrainer(memory=mem, autocorrect=autocorrect)

    try:
        if seed_defaults:
            added = trainer.seed_common_repairs()
            print(f"[Seeded Repairs] Added {added} log-verified voice repairs in {conf.paths.db_path}.")
            return 0
        if use_mock:
            t = np.arange(1600, dtype=np.float32) / 16000.0
            sample = (0.0014 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
            floor = measure_noise_floor_rms(sample)
            trainer.save_noise_floor(floor)
            res = trainer.adapt_phrase("open youtube", "open you do")
            print(f"[Mock Trainer] Noise floor={floor:.6f} | Adapted={res.learned} ('{res.heard}' -> '{res.target}')")
            return 0

        model_dir = conf.paths.models_dir / chosen_model
        if not (model_dir / "model.bin").is_file():
            print(
                f"STT model '{chosen_model}' not found in {model_dir}.\n"
                f"Download first: python scripts/download_models.py --models {chosen_model}",
                file=sys.stderr,
            )
            return 2

        audio = AudioCaptureStream(conf.audio)
        vad = SileroOnnxVAD(
            conf.paths.models_dir / "silero_vad.onnx",
            threshold=conf.vad.threshold,
            whisper_threshold=conf.vad.whisper_threshold,
            sample_rate=conf.audio.sample_rate,
            intra_op_threads=conf.hardware.onnx_intra_op_threads,
            inter_op_threads=conf.hardware.onnx_inter_op_threads,
        )
        seg = SpeechSegmenter(
            vad,
            sample_rate=conf.audio.sample_rate,
            chunk_samples=conf.audio.chunk_samples,
            preroll_ms=conf.audio.preroll_ms,
            silence_ms=conf.vad.silence_ms,
            min_speech_ms=conf.vad.min_speech_ms,
            max_utterance_s=conf.vad.max_utterance_s,
        )
        stt = WhisperInt8Engine(conf.paths.models_dir, chosen_model, conf.stt, conf.hardware)

        audio.start()
        try:
            print(f"\n[1/2] Calibrating mic '{audio.device_name}' — stay quiet for ~1.5 seconds...", flush=True)
            stop_cal = threading.Event()
            silent_chunks: list[np.ndarray] = []
            for chunk in audio.read_chunks(stop_cal, timeout=0.3):
                silent_chunks.append(chunk)
                if sum(c.size for c in silent_chunks) >= int(conf.audio.sample_rate * 1.5):
                    stop_cal.set()
                    break
            floor = measure_noise_floor_rms(np.concatenate(silent_chunks)) if silent_chunks else 0.00020
            trainer.save_noise_floor(floor)
            audio.set_noise_floor(floor)
            print(f"    Saved personal mic noise floor: {floor:.6f}\n", flush=True)

            print("[2/2] Voice Phrase Adaptation (press Enter when ready for each phrase, or type 'skip'/'quit'):")
            print(f"    Using offline model: {chosen_model} | INT8\n", flush=True)

            def _listen(target_phrase: str) -> str:
                cmd = input(f"  Press Enter and speak: \"{target_phrase}\"  (or skip/quit)> ").strip().lower()
                if cmd in ("skip", "quit", "exit"):
                    return cmd
                seg.reset()
                audio.flush()
                print("    Listening...", flush=True)
                stop_utt = threading.Event()
                for chunk in audio.read_chunks(stop_utt, timeout=0.3):
                    utt = seg.accept_chunk(chunk)
                    if utt is not None:
                        stop_utt.set()
                        out = stt.transcribe(utt, extra_hotwords=[*conf.hotwords, target_phrase])
                        return out.text or ""
                return ""

            results = trainer.run_session(
                _listen,
                DEFAULT_TRAINING_PHRASES,
                on_step=lambda r: print(
                    f"    -> Heard: {r.heard!r} | "
                    + (f"LEARNED '{r.heard}' -> '{r.target}'" if r.learned else "Exact match!"),
                    flush=True,
                ),
            )
            learned_cnt = sum(1 for r in results if r.learned)
            print(f"\nDone! Tested {len(results)} phrases, learned {learned_cnt} personal voice mappings in {conf.paths.db_path}.")
            return 0
        finally:
            audio.stop()
            stt.unload()
    finally:
        autocorrect.unload()
        mem.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Batu Personal Voice Calibration & Correction Trainer")
    ap.add_argument("--model", type=str, default=None, help="Whisper model dir (tiny.en, base.en, small.en, small)")
    ap.add_argument("--mock", action="store_true", help="Run non-interactive CI check")
    ap.add_argument("--seed-defaults", action="store_true", help="Seed common log-verified repairs (new tab, close tab, etc.) into SQLite without mic")
    args = ap.parse_args(argv)
    return run_interactive_training(model_name=args.model, use_mock=args.mock, seed_defaults=args.seed_defaults)


if __name__ == "__main__":
    raise SystemExit(main())
