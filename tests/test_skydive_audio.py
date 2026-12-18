"""Tests for Freefall-adapted UserInputMonitor, double-Esc kill & early speech/barge-in."""
from __future__ import annotations

from batu.audio import ESC_KEYCODE, UserInputMonitor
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
