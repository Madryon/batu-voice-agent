"""Commit 2 tests: EventBus, StateMachine, SQLite FTS5 Memory, and 3-Tier Safety Gate."""
from __future__ import annotations

from pathlib import Path

from batu.core import (
    AgentState,
    EventBus,
    MemoryStore,
    RiskTier,
    StateMachine,
    ToolRegistry,
    ToolResult,
)


class _Clock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def test_event_bus_pub_sub_and_clean_stop() -> None:
    bus = EventBus()
    seen: list[str] = []
    bus.subscribe("ping", lambda ev: seen.append(str(ev.payload)))
    bus.start()
    try:
        bus.publish("ping", "hello")
        bus.publish_sync("ping", "sync")
    finally:
        bus.stop(timeout=2.0)
    assert "sync" in seen


def test_state_machine_transitions_and_timeouts() -> None:
    clk = _Clock(1000.0)
    transitions: list[tuple[AgentState, AgentState]] = []
    sm = StateMachine(
        command_idle_timeout_s=15.0,
        confirm_timeout_s=5.0,
        initial_state=AgentState.SLEEP,
        time_fn=clk,
        on_change=lambda a, b: transitions.append((a, b)),
    )
    assert sm.state == AgentState.SLEEP
    assert sm.wake() == AgentState.COMMAND
    assert sm.enter_dictation() == AgentState.DICTATION
    assert sm.exit_dictation() == AgentState.COMMAND

    # Drops back to SLEEP after 15s inactivity in COMMAND
    clk.now += 16.0
    assert sm.state == AgentState.SLEEP

    # Mute preserves clean transition back on unmute
    sm.wake()
    assert sm.set_muted(True) == AgentState.MUTED
    assert sm.set_muted(False) == AgentState.COMMAND

    # Confirmation expires cleanly after 5s
    sm.request_confirmation("shutdown_pc", {}, "Shut down PC?")
    assert sm.state == AgentState.AWAITING_CONFIRM
    clk.now += 6.0
    assert sm.state == AgentState.COMMAND
    assert sm.pending_confirmation is None
    assert (AgentState.SLEEP, AgentState.COMMAND) in transitions


def test_memory_store_corrections_and_fts5_search(tmp_path: Path) -> None:
    mem = MemoryStore(":memory:")
    try:
        mem.add_correction("crome", "Chrome")
        mem.add_correction("open you do", "open youtube")
        fixed = mem.apply_corrections("please crome and open you do")
        assert fixed == "please Chrome and open youtube"

        (tmp_path / "notes_meeting.md").write_text("todo", encoding="utf-8")
        sub = tmp_path / "subproj"
        sub.mkdir()
        (sub / "report_2026.pdf").write_bytes(b"%PDF")
        count = mem.index_directories([tmp_path], max_files=100)
        assert count == 2
        hits = mem.search_files("report")
        assert any(p.name == "report_2026.pdf" for p in hits)
    finally:
        mem.close()


def test_three_tier_safety_gate_blocks_destructive_until_confirm() -> None:
    clk = _Clock(500.0)
    sm = StateMachine(command_idle_timeout_s=15.0, confirm_timeout_s=5.0, initial_state=AgentState.COMMAND, time_fn=clk)
    mem = MemoryStore(":memory:")
    reg = ToolRegistry(memory=mem)
    calls: list[str] = []

    reg.register("safe_open", "open calculator", RiskTier.SAFE, lambda a: (calls.append("safe"), ToolResult(True, "ok"))[1])
    reg.register("close_tab", "close tab", RiskTier.STATE_CHANGING, lambda a: ToolResult(True, "closed", undo_hint="Ctrl+Shift+T"))
    reg.register("power_off", "shut down PC", RiskTier.DESTRUCTIVE, lambda a: (calls.append("power"), ToolResult(True, "bye"))[1])

    r1 = reg.execute_or_gate("safe_open", {}, sm)
    assert r1.ok is True and calls == ["safe"]

    r2 = reg.execute_or_gate("close_tab", {}, sm)
    assert r2.ok is True and r2.undo_hint == "Ctrl+Shift+T"

    r3 = reg.execute_or_gate("power_off", {}, sm)
    assert r3.ok is False
    assert sm.state == AgentState.AWAITING_CONFIRM
    assert "power" not in calls

    r_ok = reg.confirm_pending(sm)
    assert r_ok.ok is True
    assert calls == ["safe", "power"]
    assert sm.state == AgentState.COMMAND
    assert len(mem.recent_logs()) == 3
    mem.close()
