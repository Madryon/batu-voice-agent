"""Freefall/Opensky Skydive tools wired into Batu ToolRegistry (screen, numbers, annotate, routines)."""
from __future__ import annotations

from typing import Any, Callable, Mapping, Optional

from ..core.registry import RiskTier, ToolRegistry, ToolResult
from ..core.routines import RoutineManager, RoutineValidationError
from ..core.state_machine import AgentState
from .screen_inspect import ScreenInspector, ScreenSnapshot


def register_skydive_tools(
    registry: ToolRegistry,
    inspector: ScreenInspector,
    routines: RoutineManager,
    *,
    on_overlay: Optional[Callable[[str, Any], None]] = None,
    dry_run_getter: Optional[Callable[[], bool]] = None,
) -> None:
    """Register active window inspection, numbered overlay, pointing, clicking & voice routines."""

    def _emit_overlay(kind: str, payload: Any) -> None:
        if on_overlay is not None:
            on_overlay(kind, payload)

    def _screen_inspect(_args: Mapping[str, Any]) -> ToolResult:
        snap = inspector.inspect()
        return ToolResult(True, snap.to_compact_text(max_items=12), data=snap)

    def _screen_numbers(args: Mapping[str, Any]) -> ToolResult:
        show = bool(args.get("show", True))
        if not show:
            _emit_overlay("clear", None)
            return ToolResult(True, "Cleared numbered control overlay.")
        snap: ScreenSnapshot = inspector.inspect()
        _emit_overlay("numbers", snap.elements)
        if not snap.elements:
            return ToolResult(True, f"No clickable controls exposed in '{snap.window_title}'.", data=snap)
        return ToolResult(
            True,
            f"Showing {len(snap.elements)} numbered controls for '{snap.window_title}'. Say 'click <number>'.",
            data=snap,
        )

    def _screen_annotate(args: Mapping[str, Any]) -> ToolResult:
        target = str(args.get("target", "")).strip()
        if not target:
            _emit_overlay("clear", None)
            return ToolResult(True, "Cleared screen highlight.")
        el = inspector.resolve_target(target)
        if el is None:
            return ToolResult(False, f"Could not locate '{target}' on screen.")
        _emit_overlay("highlight", el)
        cx, cy = el.center
        return ToolResult(True, f"Pointing at #{el.index} '{el.safe_name}' at ({cx}, {cy}).", data=el)

    def _screen_click(args: Mapping[str, Any]) -> ToolResult:
        target = str(args.get("target", "")).strip()
        if not target:
            return ToolResult(False, "Specify a button name or number, e.g. 'click 2' or 'click Search'.")
        dry_run = bool(args.get("dry_run", dry_run_getter() if dry_run_getter is not None else False))
        confirmed = bool(args.get("_confirmed", False))
        ok, msg, el, verdict = inspector.perform_pointer("click", target, dry_run=dry_run, confirmed=confirmed)
        if not ok and verdict is not None and verdict.needs_confirm and not confirmed and not dry_run:
            return ToolResult(
                False,
                msg,
                mode_delta=AgentState.AWAITING_CONFIRM,
                data={"needs_confirm": True, "confirm_args": {"target": el.safe_name if el else target, "_confirmed": True}},
            )
        if ok and dry_run:
            _emit_overlay("preview", msg)
        return ToolResult(ok, msg, data=el)

    def _routine_save(args: Mapping[str, Any]) -> ToolResult:
        name = str(args.get("name", "")).strip()
        raw_steps = args.get("commands") or args.get("steps", "")
        if not name or not raw_steps:
            return ToolResult(False, "Say 'save routine <name> as <step1> and then <step2>'.")
        try:
            saved = routines.save(name, raw_steps)
        except RoutineValidationError as exc:
            return ToolResult(False, str(exc))
        return ToolResult(True, f"Saved routine '{saved.name}' ({len(saved.commands)} steps).", data=saved.to_payload())

    def _routine_run(args: Mapping[str, Any]) -> ToolResult:
        name = str(args.get("name", "")).strip()
        if not name:
            names = routines.list_names()
            return ToolResult(True, f"Saved routines: {', '.join(names) if names else 'none yet.'}", data=names)
        routine = routines.get(name)
        if routine is None:
            return ToolResult(False, f"No saved routine named '{name}'.")
        return ToolResult(
            True,
            f"Running routine '{routine.name}' ({len(routine.commands)} steps).",
            data={"routine": routine.name, "commands": list(routine.commands)},
        )

    def _routine_list(_args: Mapping[str, Any]) -> ToolResult:
        names = routines.list_names()
        return ToolResult(True, f"Routines ({len(names)}): {', '.join(names) if names else 'none'}.", data=names)

    def _routine_delete(args: Mapping[str, Any]) -> ToolResult:
        name = str(args.get("name", "")).strip()
        if not name:
            return ToolResult(False, "Specify a routine name to delete.")
        removed = routines.delete(name)
        return ToolResult(removed, f"Deleted routine '{name}'." if removed else f"Routine '{name}' not found.")

    registry.register(
        "screen_inspect",
        "Inspect visible UI controls of foreground window (passwords redacted)",
        RiskTier.SAFE,
        _screen_inspect,
    )
    registry.register(
        "screen_numbers",
        "Show or hide numbered UI control overlay on the active window",
        RiskTier.SAFE,
        _screen_numbers,
        arg_keys=("show",),
    )
    registry.register(
        "screen_annotate",
        "Highlight or point to a UI control without clicking",
        RiskTier.SAFE,
        _screen_annotate,
        arg_keys=("target",),
    )
    registry.register(
        "screen_click_target",
        "Click a numbered (#N) or named UI control with SafetyGate check",
        RiskTier.STATE_CHANGING,
        _screen_click,
        arg_keys=("target", "dry_run"),
    )
    registry.register(
        "routine_save",
        "Save validated multi-step voice workflow in SQLite",
        RiskTier.SAFE,
        _routine_save,
        arg_keys=("name", "commands"),
    )
    registry.register(
        "routine_run",
        "Replay a saved reusable voice routine",
        RiskTier.SAFE,
        _routine_run,
        arg_keys=("name",),
    )
    registry.register(
        "routine_list",
        "List saved reusable voice routines",
        RiskTier.SAFE,
        _routine_list,
    )
    registry.register(
        "routine_delete",
        "Delete a saved voice routine",
        RiskTier.STATE_CHANGING,
        _routine_delete,
        arg_keys=("name",),
    )
