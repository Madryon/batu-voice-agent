"""Tests for Freefall-adapted UserInputMonitor, double-Esc kill & early speech/barge-in."""
from __future__ import annotations

import numpy as np

from batu.audio import ESC_KEYCODE, EarlyPauseDetector, UserInputMonitor, clean_transcript, is_barge_stop
from batu.core import KillSwitch


def test_user_input_monitor_yields_to_human_and_ignores_tagged_agent_events() -> None:
    clk = [100.0]
    kills: list[str] = []
    seen: list[tuple[str, int | None]] = []
    ks = KillSwitch(window_s=1.0)
    mon = UserInputMonitor(
        killswitch=ks,
        on_user_input=lambda kind, code, _t: seen.append((kind, code)),
        on_kill=lambda: kills.append("killed"),
        time_fn=lambda: clk[0],
    )

    assert mon.idle_for() == float("inf")
    assert mon.user_recently_active(1.5) is False

    # Tagged events injected by Batu itself are ignored cleanly
    assert mon.handle("mouse_down", None, tagged=True, now=100.0) is False
    assert mon.user_events == 0

    # Real user mouse move yields control
    assert mon.handle("mouse_move", None, tagged=False, now=100.0) is True
    assert mon.user_events == 1
    assert mon.user_recently_active(1.5) is True
    clk[0] = 102.0
    assert mon.user_recently_active(1.5) is False

    # Double Esc triggers killswitch callback
    mon.handle("key_down", ESC_KEYCODE, tagged=False, now=102.0)
    assert ks.stopped is False
    mon.handle("key_down", ESC_KEYCODE, tagged=False, now=102.4)
    assert ks.stopped is True
    assert kills == ["killed"]


def test_clean_transcript_barge_stop_and_early_pause_detector() -> None:
    assert clean_transcript("[BLANK_AUDIO] (coughing) ♪") == ""
    assert clean_transcript(" [Music]  open   youtube *laughs* ") == "open youtube"

    assert is_barge_stop("stop it!") is True
    assert is_barge_stop("रुको") is True
    assert is_barge_stop("band karo") is True
    assert is_barge_stop("stop the timer") is False

    det = EarlyPauseDetector(sample_rate=16000, pause_ms=250)
    voiced = np.full(512, 0.2, dtype=np.float32)
    quiet = np.zeros(512, dtype=np.float32)
    total = 0
    for _ in range(4):
        total += 512
        assert det.accept_chunk(voiced, total) is None
    snap = None
    for _ in range(10):
        total += 512
        res = det.accept_chunk(quiet, total)
        if res is not None:
            snap = res
    assert snap == 4 * 512
    assert det.stats.triggers == 1

    # Speaking again invalidates the early snapshot cleanly
    total += 512
    det.accept_chunk(voiced, total)
    assert det.stats.invalidations == 1

