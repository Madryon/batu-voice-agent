"""Zero-latency local FastDecider (Freefall decide/ + Skydive Chat-Supervisor tier).

Separates quick screen targeting, number selection, and risk gating (0 ms offline) from
heavier multi-step reasoning handled by Ollama or OpenAI/Gemini Supervisor models.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from ..core.safety_gate import SafetyGate
from ..tools.screen_inspect import ScreenInspector, ScreenSnapshot
from .command_router import ParsedStep

_SHOW_NUMS_RE = re.compile(r"^(?:show\s+numbers|numbers\s+dikhao|label\s+(?:controls|screen|buttons))$", re.I)
_HIDE_NUMS_RE = re.compile(r"^(?:hide\s+numbers|clear\s+(?:numbers|drawings|annotations|labels)|numbers\s+hatao)$", re.I)
_CLICK_NUM_RE = re.compile(r"^(?:click|press|tap|select)\s+(?:number\s+|num\s+|#)?(?P<idx>\d+)$", re.I)
_CLICK_TARGET_RE = re.compile(
    r"^(?:click(?:\s+on)?(?:\s+the)?|tap(?:\s+on)?)\s+(?P<target>.+?)(?:\s+button|\s+link)?$"
    r"|^(?P<hi_target>.+?)\s+(?:pe|par)\s+click\s+karo$",
    re.I,
)
_POINT_RE = re.compile(
    r"^(?:point\s+to|highlight|locate|find\s+button|show\s+where(?:\s+is)?)\s+(?P<target>.+?)(?:\s+button)?$",
    re.I,
)
_READ_SCREEN_RE = re.compile(
    r"^(?:inspect\s+screen|what\s+is\s+on\s+screen|read\s+screen|screen\s+padho|screen\s+dikhao)$",
    re.I,
)


@dataclass(frozen=True)
class FastDecision:
    handled: bool
    step: Optional[ParsedStep] = None
    needs_confirm: bool = False
    reason: str = ""


class FastDecider:
    """0-ms local screen & safety decider ahead of LLM planners."""

    def __init__(
        self,
        inspector: Optional[ScreenInspector] = None,
        safety_gate: Optional[SafetyGate] = None,
    ) -> None:
        self._inspector = inspector
        self._gate = safety_gate or SafetyGate()

    def decide_screen(
        self,
        text: str,
        snapshot: Optional[ScreenSnapshot] = None,
    ) -> Optional[FastDecision]:
        clean = " ".join((text or "").strip(" .!?,").split())
        if not clean:
            return None

        if _SHOW_NUMS_RE.match(clean):
            return FastDecision(True, ParsedStep("screen_numbers", {"show": True}, raw=text))
        if _HIDE_NUMS_RE.match(clean):
            return FastDecision(True, ParsedStep("screen_numbers", {"show": False}, raw=text))
        if _READ_SCREEN_RE.match(clean):
            return FastDecision(True, ParsedStep("screen_inspect", {}, raw=text))

        m_num = _CLICK_NUM_RE.match(clean)
        if m_num:
            idx_str = m_num.group("idx")
            verdict = self._gate.check_target_action("click", target_name=f"#{idx_str}")
            el_name = ""
            if snapshot is not None:
                for el in snapshot.elements:
                    if str(el.index) == idx_str:
                        verdict = self._gate.check_target_action(
                            "click",
                            target_name=el.safe_name,
                            is_password=el.is_password,
                        )
                        el_name = el.safe_name
                        break
            return FastDecision(
                True,
                ParsedStep("screen_click_target", {"target": f"#{idx_str}", "label": el_name}, raw=text),
                needs_confirm=verdict.needs_confirm,
                reason=verdict.reason,
            )

        m_pt = _POINT_RE.match(clean)
        if m_pt:
            target = m_pt.group("target").strip()
            return FastDecision(True, ParsedStep("screen_annotate", {"target": target}, raw=text))

        m_clk = _CLICK_TARGET_RE.match(clean)
        if m_clk:
            target = (m_clk.group("target") or m_clk.group("hi_target") or "").strip()
            if not target:
                return None
            if self._inspector is not None:
                snap = snapshot or self._inspector.last_snapshot
                el = self._inspector.resolve_target(target, snapshot=snap) if snap is not None else None
                if el is not None:
                    v = self._inspector.evaluate_click_safety(el)
                    return FastDecision(
                        True,
                        ParsedStep("screen_click_target", {"target": target, "label": el.safe_name}, raw=text),
                        needs_confirm=v.needs_confirm,
                        reason=v.reason,
                    )
            v = self._gate.check_target_action("click", target_name=target)
            return FastDecision(
                True,
                ParsedStep("screen_click_target", {"target": target}, raw=text),
                needs_confirm=v.needs_confirm,
                reason=v.reason,
            )
        return None
