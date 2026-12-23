"""Tier-2 Hybrid Brain: offline STT recovery + local Ollama & optional cloud LLM tool planner."""
from __future__ import annotations

import json
import logging
import platform
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

from rapidfuzz import fuzz, process

from ..config import APIConfig
from ..core.redact import redact
from ..core.registry import ToolRegistry
from ..stt.fumble_recovery import apply_voice_phonetics
from .command_router import CommandRouter, ParsedStep
from .fast_decider import FastDecider

_NOISY_LEAD_RE = re.compile(
    r"^(?:with|and|then|so|but|wait|actually|hey|hi|ok(?:ay)?|well|search|for|the|my)[,\s]+",
    re.IGNORECASE,
)

_SYS_APPS = (
    "whatsapp", "whatsapp web", "youtube", "gemini", "claude", "brave", "chrome",
    "edge", "browser", "vscode", "vs code", "antigravity", "settings", "notepad",
    "calculator", "terminal", "explorer",
)

_PHONETIC_APPS: Mapping[str, str] = {
    "breva": "brave",
    "brava": "brave",
    "breeva": "brave",
    "grave": "brave",
    "graves": "brave",
    "jamini": "gemini",
    "jamminite": "gemini",
    "jammy": "gemini",
    "jamming": "gemini",
    "cloud": "claude",
    "claud": "claude",
}


@dataclass(frozen=True)
class BrainDecision:
    kind: str  # plan | answer | none
    steps: tuple[ParsedStep, ...] = ()
    say: str = ""
    provider: str = ""


class HybridBrain:
    """OpenJarvis/OpenUltron-style Tier-2 fallback planner using local recovery + Ollama/Cloud JSON."""

    def __init__(
        self,
        api_cfg: APIConfig,
        router: CommandRouter,
        app_aliases: Mapping[str, str] = (),  # type: ignore[assignment]
        logger: Optional[logging.Logger] = None,
        http_post_fn: Optional[Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]]] = None,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._cfg = api_cfg
        self._router = router
        self._app_vocab = sorted({*_SYS_APPS, *(str(k).lower() for k in app_aliases)})
        self._log = logger or logging.getLogger(__name__)
        self._http_post = http_post_fn or self._default_post
        self._time = time_fn
        self._ollama_down_until = 0.0
        self._cloud_down_until = 0.0
        self._openai_idx = 0
        self._gemini_idx = 0
        self._groq_idx = 0
        self._xai_idx = 0
        self._or_idx = 0
        self._fast_decider = FastDecider()

    @staticmethod
    def _default_post(url: str, payload: dict[str, Any], headers: dict[str, str], timeout_s: float) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req_headers = {"Content-Type": "application/json", **headers}
        req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    def _normalize_app_target(self, target: str) -> str:
        low = target.strip().lower()
        if low in self._app_vocab or low in ("it", "that", "this", ""):
            return target
        if low in _PHONETIC_APPS:
            return _PHONETIC_APPS[low]
        hit = process.extractOne(low, self._app_vocab, scorer=fuzz.ratio, score_cutoff=74.0)
        return hit[0] if hit is not None else target

    def local_recover(self, text: str) -> Optional[BrainDecision]:
        """Fast 0-ms offline recovery for noisy STT edges, fumbles, phonetics & fuzzy app commands."""
        trimmed = apply_voice_phonetics(text.strip(" ,.!?")) or text.strip(" ,.!?")
        for _ in range(3):
            nxt = _NOISY_LEAD_RE.sub("", trimmed).strip(" ,.!?")
            if nxt:
                trimmed = nxt
            routed = self._router.route(trimmed)
            if routed.kind == "steps" and routed.steps:
                fixed_steps = tuple(
                    ParsedStep(
                        tool=s.tool,
                        args={**s.args, "name": self._normalize_app_target(str(s.args.get("name", "")))}
                        if s.tool in ("open_app", "close_app") and "name" in s.args
                        else s.args,
                        raw=s.raw,
                    )
                    for s in routed.steps
                )
                return BrainDecision(kind="plan", steps=fixed_steps, provider="local-recover")
            if not nxt or nxt == trimmed:
                break

        m = re.match(r"^(?P<verb>open|launch|close|exit|quit)\s+(?P<target>.+)$", trimmed, re.IGNORECASE)
        if m:
            verb = m.group("verb").lower()
            raw_target = m.group("target").strip()
            fixed_name = self._normalize_app_target(raw_target)
            if fixed_name.lower() in self._app_vocab:
                tool = "open_app" if verb in ("open", "launch") else "close_app"
                return BrainDecision(
                    kind="plan",
                    steps=(ParsedStep(tool=tool, args={"name": fixed_name}, raw=text),),
                    provider="local-fuzzy",
                )
        return None

    def _build_prompt(
        self,
        text: str,
        registry: ToolRegistry,
        history: Sequence[str],
        screen_context: str = "",
    ) -> str:
        specs = registry.list_tools()
        tools_desc = "\n".join(
            f"- {t.name}({', '.join(t.arg_keys)}): {t.description}" for t in specs
        )
        hist = "\n".join(history[-4:]) if history else "(none)"
        scr = f"\nActive screen context:\n{redact(screen_context)}\n" if screen_context.strip() else ""
        return (
            f"You are Batu, a cross-platform ({platform.system()}) desktop voice agent.\n"
            f"Available tools:\n{tools_desc}\n"
            f"{scr}\n"
            f"Recent turns:\n{hist}\n\n"
            f"User request: {text!r}\n\n"
            'Respond STRICTLY with JSON: {"steps": [{"tool": "...", "args": {...}}], "say": "short reply"}.\n'
            "Use steps=[] and fill 'say' concisely for general questions. Max 5 steps. Never invent tool names."
        )

    @staticmethod
    def _parse_json_reply(raw_text: str) -> Optional[dict[str, Any]]:
        clean = raw_text.strip()
        if clean.startswith("```"):
            clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", clean, flags=re.IGNORECASE | re.DOTALL).strip()
        m = re.search(r"\{.*\}", clean, flags=re.DOTALL)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None

    def _validate_decision(self, data: dict[str, Any], raw_text: str, provider: str, registry: ToolRegistry) -> BrainDecision:
        say = str(data.get("say", "")).strip()
        raw_steps = data.get("steps")
        steps: list[ParsedStep] = []
        if isinstance(raw_steps, list):
            for item in raw_steps[:5]:
                if not isinstance(item, Mapping):
                    continue
                tname = str(item.get("tool", "")).strip()
                if not tname or registry.get(tname) is None:
                    continue
                args = item.get("args")
                clean_args = dict(args) if isinstance(args, Mapping) else {}
                steps.append(ParsedStep(tool=tname, args=clean_args, raw=raw_text))
        if steps:
            return BrainDecision(kind="plan", steps=tuple(steps), say=say, provider=provider)
        if say:
            return BrainDecision(kind="answer", say=say, provider=provider)
        return BrainDecision(kind="none")

    def _query_ollama(self, prompt: str) -> Optional[dict[str, Any]]:
        now = self._time()
        if not self._cfg.local_llm_url or now < self._ollama_down_until:
            return None
        url = f"{self._cfg.local_llm_url}/api/chat"
        payload = {
            "model": self._cfg.local_llm_model,
            "messages": [{"role": "user", "content": prompt}],
            "format": "json",
            "stream": False,
        }
        try:
            resp = self._http_post(url, payload, {}, min(3.0, self._cfg.timeout_s))
            content = str(((resp.get("message") or {}) if isinstance(resp, dict) else {}).get("content", ""))
            return self._parse_json_reply(content)
        except Exception as exc:
            self._log.debug("Ollama skipped (%s); backing off.", redact(str(exc)))
            self._ollama_down_until = now + self._cfg.cloud_backoff_s
            return None

    def _query_openai_compat(self, url: str, key: str, model: str, prompt: str) -> Optional[dict[str, Any]]:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "max_tokens": 350,
            "response_format": {"type": "json_object"},
        }
        resp = self._http_post(url, payload, {"Authorization": f"Bearer {key}"}, self._cfg.timeout_s)
        choices = resp.get("choices") or []
        if not choices:
            return None
        msg = choices[0].get("message") or {}
        return self._parse_json_reply(str(msg.get("content", "")))

    def _query_gemini(self, key: str, prompt: str) -> Optional[dict[str, Any]]:
        model = (self._cfg.gemini_chat_model or "gemini-2.5-flash").strip()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
        }
        resp = self._http_post(url, payload, {"x-goog-api-key": key}, self._cfg.timeout_s)
        cands = resp.get("candidates") or []
        if not cands:
            return None
        parts = ((cands[0].get("content") or {}).get("parts")) or []
        text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, Mapping))
        return self._parse_json_reply(text)

    def _query_cloud(self, prompt: str) -> tuple[Optional[dict[str, Any]], str]:
        now = self._time()
        if self._cfg.offline_mode or now < self._cloud_down_until:
            return (None, "")

        # 1. Groq (ultra-low latency)
        if self._cfg.groq_keys:
            for _ in range(len(self._cfg.groq_keys)):
                key = self._cfg.groq_keys[self._groq_idx % len(self._cfg.groq_keys)]
                self._groq_idx += 1
                try:
                    parsed = self._query_openai_compat(
                        "https://api.groq.com/openai/v1/chat/completions",
                        key,
                        "llama-3.1-8b-instant",
                        prompt,
                    )
                    if parsed:
                        return (parsed, "groq")
                except urllib.error.HTTPError as exc:
                    if exc.code == 429:
                        continue
                    self._log.debug("Groq HTTP %s", exc.code)
                except OSError:
                    self._cloud_down_until = now + self._cfg.cloud_backoff_s
                    return (None, "")

        # 2. OpenAI Supervisor (ChatGPT API key when provided)
        if self._cfg.openai_keys:
            for _ in range(len(self._cfg.openai_keys)):
                key = self._cfg.openai_keys[self._openai_idx % len(self._cfg.openai_keys)]
                self._openai_idx += 1
                try:
                    parsed = self._query_openai_compat(
                        "https://api.openai.com/v1/chat/completions",
                        key,
                        self._cfg.openai_chat_model or "gpt-4o-mini",
                        prompt,
                    )
                    if parsed:
                        return (parsed, "openai")
                except urllib.error.HTTPError as exc:
                    if exc.code == 429:
                        continue
                    self._log.debug("OpenAI HTTP %s", exc.code)
                except OSError:
                    self._cloud_down_until = now + self._cfg.cloud_backoff_s
                    return (None, "")

        # 3. xAI Grok (api.x.ai OpenAI-compatible)
        if self._cfg.xai_keys:
            for _ in range(len(self._cfg.xai_keys)):
                key = self._cfg.xai_keys[self._xai_idx % len(self._cfg.xai_keys)]
                self._xai_idx += 1
                try:
                    parsed = self._query_openai_compat(
                        "https://api.x.ai/v1/chat/completions",
                        key,
                        self._cfg.xai_model or "grok-4.3",
                        prompt,
                    )
                    if parsed:
                        return (parsed, "xai")
                except urllib.error.HTTPError as exc:
                    if exc.code == 429:
                        continue
                    self._log.debug("xAI HTTP %s", exc.code)
                except OSError:
                    self._cloud_down_until = now + self._cfg.cloud_backoff_s
                    return (None, "")

        # 4. Gemini (key rotation)
        if self._cfg.gemini_keys:
            for _ in range(len(self._cfg.gemini_keys)):
                key = self._cfg.gemini_keys[self._gemini_idx % len(self._cfg.gemini_keys)]
                self._gemini_idx += 1
                try:
                    parsed = self._query_gemini(key, prompt)
                    if parsed:
                        return (parsed, "gemini")
                except urllib.error.HTTPError as exc:
                    if exc.code == 429:
                        continue
                    self._log.debug("Gemini HTTP %s", exc.code)
                except OSError:
                    self._cloud_down_until = now + self._cfg.cloud_backoff_s
                    return (None, "")

        # 3. OpenRouter (free-tier models)
        if self._cfg.openrouter_keys:
            for _ in range(len(self._cfg.openrouter_keys)):
                key = self._cfg.openrouter_keys[self._or_idx % len(self._cfg.openrouter_keys)]
                self._or_idx += 1
                try:
                    parsed = self._query_openai_compat(
                        "https://openrouter.ai/api/v1/chat/completions",
                        key,
                        "meta-llama/llama-3.1-8b-instruct:free",
                        prompt,
                    )
                    if parsed:
                        return (parsed, "openrouter")
                except urllib.error.HTTPError as exc:
                    if exc.code == 429:
                        continue
                except OSError:
                    self._cloud_down_until = now + self._cfg.cloud_backoff_s
                    return (None, "")
        return (None, "")

    def resolve(
        self,
        text: str,
        registry: ToolRegistry,
        history: Sequence[str] = (),
        offline_override: bool = False,
        screen_context: str = "",
    ) -> BrainDecision:
        """Attempt 0-ms fast screen/STT recovery, then Ollama, then configured Supervisors."""
        local_hit = self.local_recover(text)
        if local_hit is not None:
            return local_hit
        fast_hit = self._fast_decider.decide_screen(text)
        if fast_hit is not None and fast_hit.handled and fast_hit.step is not None and registry.get(fast_hit.step.tool) is not None:
            return BrainDecision(kind="plan", steps=(fast_hit.step,), provider="fast-decider")
        if not self._cfg.hybrid_enabled or offline_override:
            return BrainDecision(kind="none")

        prompt = self._build_prompt(text, registry, history, screen_context=screen_context)
        ollama_json = self._query_ollama(prompt)
        if ollama_json is not None:
            dec = self._validate_decision(ollama_json, text, "ollama", registry)
            if dec.kind != "none":
                return dec

        if not self._cfg.offline_mode:
            cloud_json, prov = self._query_cloud(prompt)
            if cloud_json is not None:
                dec = self._validate_decision(cloud_json, text, prov, registry)
                if dec.kind != "none":
                    return dec
        return BrainDecision(kind="none")
