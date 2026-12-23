#!/usr/bin/env python3
"""Offline RTF, idle vs active RSS RAM, CPU%, and repeated-cycle leak profiler for Batu."""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from batu.audio import HighPassFilter, rms_soft_limit_agc  # noqa: E402
from batu.config import load_config, resolve_runtime_profile  # noqa: E402
from batu.core import MemoryStore  # noqa: E402
from batu.router import CommandRouter  # noqa: E402
from batu.stt import AutocorrectPipeline, WhisperInt8Engine  # noqa: E402


def _rss_mb() -> float:
    return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)


def run_benchmark(
    cycles: int = 5,
    duration_s: float = 2.0,
    use_mock: bool = False,
    assert_budget: bool = False,
) -> dict[str, float]:
    """Measure SLEEP baseline, active DSP+STT+Router latency (RTF), unload RAM, and leak delta."""
    cfg = load_config(ROOT / "config.yaml")
    runtime = resolve_runtime_profile(cfg)
    model_dir = cfg.paths.models_dir / runtime.stt_model_name
    auto_mock = use_mock or not (model_dir / "model.bin").is_file()

    proc = psutil.Process()
    proc.cpu_percent(interval=None)
    gc.collect()
    idle_sleep_mb = _rss_mb()

    factory = None
    if auto_mock:
        class _MockSeg:
            text = "open chrome"
            avg_logprob = -0.25
            no_speech_prob = 0.05

        factory = lambda *_a, **_kw: SimpleNamespace(
            transcribe=lambda *_x, **_y: ([_MockSeg()], SimpleNamespace(language="en"))
        )

    stt = WhisperInt8Engine(
        cfg.paths.models_dir,
        runtime.stt_model_name,
        cfg.stt,
        cfg.hardware,
        auto_unload_s=runtime.stt_auto_unload_s,
        model_factory=factory,
    )
    mem = MemoryStore(":memory:")
    autocorrect = AutocorrectPipeline(memory=mem, whitelist=cfg.hotwords, use_bundled_dicts=not auto_mock)
    router = CommandRouter()
    hpf = HighPassFilter(cfg.audio.highpass_hz, cfg.audio.sample_rate)

    sample_n = int(cfg.audio.sample_rate * duration_s)
    rng = np.random.default_rng(42)
    synthetic = (0.012 * rng.standard_normal(sample_n)).astype(np.float32)

    # Warm cold load once so steady-state RTF reflects real speech latency separately from init
    t_warm = time.perf_counter()
    res_warm = stt.transcribe(synthetic, extra_hotwords=cfg.hotwords)
    if res_warm.text:
        autocorrect.correct(res_warm.text)
    cold_load_s = time.perf_counter() - t_warm

    tracemalloc.start()
    snap_start = tracemalloc.take_snapshot()
    rtfs: list[float] = []
    peak_active_mb = _rss_mb()

    try:
        for _ in range(max(1, cycles)):
            t0 = time.perf_counter()
            filtered = hpf.process(synthetic)
            boosted = rms_soft_limit_agc(filtered, cfg.audio.target_rms, cfg.audio.normal_max_gain)
            res = stt.transcribe(boosted, extra_hotwords=cfg.hotwords)
            if res.text:
                fixed = autocorrect.correct(res.text)
                router.route(fixed)
            elapsed = time.perf_counter() - t0
            rtfs.append(elapsed / duration_s)
            peak_active_mb = max(peak_active_mb, _rss_mb())

        stt.unload()
        autocorrect.unload()
        gc.collect()
        post_unload_mb = _rss_mb()
        snap_end = tracemalloc.take_snapshot()
        diffs = snap_end.compare_to(snap_start, "lineno")
        py_leak_kb = sum(d.size_diff for d in diffs if d.size_diff > 0) / 1024.0
        cpu_pct = float(proc.cpu_percent(interval=0.1))
    finally:
        tracemalloc.stop()
        mem.close()

    avg_rtf = sum(rtfs) / len(rtfs)
    stats = {
        "mode_mock": 1.0 if auto_mock else 0.0,
        "idle_sleep_mb": round(idle_sleep_mb, 2),
        "cold_load_s": round(cold_load_s, 3),
        "peak_active_mb": round(peak_active_mb, 2),
        "post_unload_mb": round(post_unload_mb, 2),
        "avg_rtf": round(avg_rtf, 4),
        "cpu_percent": round(cpu_pct, 2),
        "python_heap_growth_kb": round(py_leak_kb, 1),
    }
    print(
        f"Batu Benchmark ({'mock' if auto_mock else runtime.stt_model_name}, cycles={cycles}) | "
        f"Idle={stats['idle_sleep_mb']} MB | ColdLoad={stats['cold_load_s']}s | "
        f"Peak={stats['peak_active_mb']} MB | Post-Unload={stats['post_unload_mb']} MB | "
        f"Steady RTF={stats['avg_rtf']:.4f} | CPU={stats['cpu_percent']}% | Heap Delta={stats['python_heap_growth_kb']} KB"
    )
    if assert_budget:
        assert stats["idle_sleep_mb"] < 80.0, f"Idle RAM exceeded 80 MB: {stats['idle_sleep_mb']}"
        assert stats["peak_active_mb"] < 550.0, f"Peak RAM exceeded 550 MB: {stats['peak_active_mb']}"
        assert stats["avg_rtf"] < 0.30, f"RTF exceeded 0.30 target: {stats['avg_rtf']}"
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Batu 8 GB RAM / RTF / Leak Benchmark")
    ap.add_argument("--cycles", type=int, default=5, help="Repeated cycle count")
    ap.add_argument("--duration", type=float, default=2.0, help="Synthetic utterance length in seconds")
    ap.add_argument("--mock", action="store_true", help="Force mocked STT (CI / no downloaded weights)")
    ap.add_argument("--assert-budget", action="store_true", help="Exit non-zero if RAM/RTF budgets fail")
    args = ap.parse_args(argv)
    run_benchmark(cycles=args.cycles, duration_s=args.duration, use_mock=args.mock, assert_budget=args.assert_budget)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
