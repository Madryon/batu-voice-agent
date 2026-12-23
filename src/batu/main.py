"""Batu portable voice agent entrypoint with Eco Mode, HybridBrain & graceful shutdown.

Copyright (c) 2026 Ankit (@Madryon). All Rights Reserved.
Created by Ankit (@Madryon) — please obtain permission from the author before
modifying or redistributing this repository (see LICENSE and NOTICE).
"""
from __future__ import annotations

import argparse
import logging
import logging.handlers
import platform
import queue
import re
import signal
import sys
import threading
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from rapidfuzz import fuzz

from .audio import (
    AudioCaptureStream,
    EarlyPauseDetector,
    MediaPlaybackGuard,
    SileroOnnxVAD,
    SpeechSegmenter,
    UserInputMonitor,
    WakeWordDetector,
    clean_transcript,
    is_barge_stop,
)
from .config import BatuConfig, RuntimeProfile, load_config, resolve_runtime_profile
from .core import (
    AgentState,
    EventBus,
    KillSwitch,
    MemoryStore,
    PeerBridgeServer,
    PeerClient,
    RiskTier,
    SafetyGate,
    StateMachine,
    ToolRegistry,
    ToolResult,
    redact,
)
from .router import CommandRouter, FastDecider, HybridBrain
from .stt import (
    AutocorrectPipeline,
    GeminiAudioSTT,
    HybridSTTEngine,
    VoiceAdaptationTrainer,
    WhisperInt8Engine,
    clean_fumbles,
    parse_spoken_repair,
)
from .tools import ClipboardTyper, ToolSuite, register_all_tools
from .ui import ChimePlayer, SpeechSpeaker, StatusOrb, TrayController

_STOP = object()

_ONES = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
}
_TEENS = {
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_BATU_PHONETICS = frozenset((
    "batu", "bato", "batto", "bathu", "bhatu", "botu", "vatu", "patu", "pattu", "battoo",
))
_NON_BATU_WORDS = frozenset(("you", "jarvis", "siri", "alexa", "google", "there", "bro", "mate"))


def _extract_spoken_digits(text: str) -> str:
    """Convert spoken/numeric passcodes ('1828', '18 28', 'eighteen twenty eight', 'one eight two eight') to digits."""
    tokens = re.findall(r"[a-z0-9]+", text.lower().replace("-", " "))
    parts: list[str] = []
    acc = 0
    has_acc = False
    scaled = False

    def _flush() -> None:
        nonlocal acc, has_acc, scaled
        if has_acc:
            parts.append(str(acc))
        acc = 0
        has_acc = False
        scaled = False

    for tok in tokens:
        if tok.isdigit():
            _flush()
            parts.append(tok)
        elif tok in _ONES:
            if has_acc and (scaled or (acc in _TENS.values())):
                acc += _ONES[tok]
            else:
                _flush()
                acc = _ONES[tok]
                has_acc = True
        elif tok in _TEENS:
            if has_acc and scaled:
                acc += _TEENS[tok]
            else:
                _flush()
                acc = _TEENS[tok]
                has_acc = True
        elif tok in _TENS:
            if has_acc and scaled:
                acc += _TENS[tok]
            else:
                _flush()
                acc = _TENS[tok]
                has_acc = True
        elif tok == "hundred" and has_acc:
            acc *= 100
            scaled = True
        elif tok == "thousand" and has_acc:
            acc *= 1000
            scaled = True
        elif tok == "and" and has_acc:
            continue
        else:
            _flush()
    _flush()
    return "".join(parts)


def _match_wake_phrase(text: str, configured_phrase: str) -> tuple[bool, str]:
    """Check wake phrase ('hey batu' + phonetics) without matching 'hey jarvis' unless configured."""
    phrase_clean = re.sub(r"\s+", " ", configured_phrase.replace("_", " ").lower()).strip()
    cleaned = re.sub(r"^(?:uh+|um+|oh+|ok(?:ay)?|well|like)[,\s]+", "", text.strip(), flags=re.I)
    low = re.sub(r"\s+", " ", cleaned.lower()).strip(" .!?,")
    if not low:
        return (False, "")
    if phrase_clean != "hey jarvis" and "hey jarvis" in low:
        return (False, "")

    if phrase_clean == "hey batu":
        words = low.split()
        if len(words) >= 2 and words[0].strip(",.") in ("hey", "hi", "hello", "ok", "okay", "a"):
            second = words[1].strip(",.!?")
            if second not in _NON_BATU_WORDS and (
                second in _BATU_PHONETICS or fuzz.ratio(second, "batu") >= 75.0
            ):
                rem = " ".join(words[2:]).strip(" ,.!?")
                return (True, rem)
        for pat in ("hey batu", "hello batu", "hi batu", "hey batto", "hey bato", "hey bathu"):
            m = re.search(rf"\b{re.escape(pat)}\b[,:\s]*(.*)$", low)
            if m:
                return (True, m.group(1).strip(" ,.!?"))
        return (False, "")

    if phrase_clean and phrase_clean in low:
        idx = low.find(phrase_clean)
        rem = low[idx + len(phrase_clean):].strip(" ,.!?")
        return (True, rem)
    return (False, "")


def apply_thermal_process_priority(
    below_normal: bool = True,
    process_obj: Optional[Any] = None,
    system_name: Optional[str] = None,
) -> bool:
    """Lower process scheduling priority so VS Code/browser never lag on 8 GB laptops."""
    if not below_normal:
        return False
    try:
        import psutil
        proc = process_obj or psutil.Process()
        sys_nm = system_name or platform.system()
        if sys_nm == "Windows":
            proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            proc.nice(10)
        return True
    except Exception:
        return False


def _setup_logging(log_dir: Path, level: str = "INFO") -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("batu")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        fh = logging.handlers.RotatingFileHandler(
            log_dir / "batu.log", maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        if sys.stdout is not None:
            sh = logging.StreamHandler(sys.stdout)
            sh.setFormatter(fmt)
            logger.addHandler(sh)
    return logger


class BatuDaemon:
    """Coordinates audio capture, ONNX wake word, Silero VAD, lazy INT8 STT, router & UI."""

    def __init__(
        self,
        cfg: BatuConfig,
        runtime: Optional[RuntimeProfile] = None,
        headless: bool = False,
        logger: Optional[logging.Logger] = None,
        memory: Optional[MemoryStore] = None,
        bus: Optional[EventBus] = None,
        stt: Optional[WhisperInt8Engine] = None,
        audio: Optional[AudioCaptureStream] = None,
        media_guard: Optional[MediaPlaybackGuard] = None,
        wake_detector: Optional[WakeWordDetector] = None,
        vad: Optional[SileroOnnxVAD] = None,
        router: Optional[CommandRouter] = None,
        typer: Optional[ClipboardTyper] = None,
        chimes: Optional[ChimePlayer] = None,
        speaker: Optional[SpeechSpeaker] = None,
        brain: Optional[HybridBrain] = None,
        orb: Optional[StatusOrb] = None,
        tray: Optional[TrayController] = None,
        offline: bool = False,
        serve_peer: bool = False,
        dry_run: Optional[bool] = None,
        input_monitor: Optional[UserInputMonitor] = None,
        gemini_stt: Optional[bool] = None,
    ) -> None:
        self.cfg = cfg
        self.offline_override = bool(offline)
        self._headless = bool(headless)
        self.dry_run = bool(cfg.safety.dry_run_actions if dry_run is None else dry_run)
        self.runtime = runtime or resolve_runtime_profile(cfg)
        self.log = logger or logging.getLogger("batu.daemon")
        self.stop_event = threading.Event()
        self.bus = bus or EventBus(logger=self.log)
        self.memory = memory or MemoryStore(cfg.paths.db_path)
        self.killswitch = KillSwitch(window_s=1.0)
        self.safety_gate = SafetyGate()
        self.early_pause = EarlyPauseDetector(sample_rate=cfg.audio.sample_rate)
        self.input_monitor = input_monitor or UserInputMonitor(
            killswitch=self.killswitch,
            on_kill=self._on_killswitch,
        )
        self.chimes = chimes or ChimePlayer(enabled=cfg.ui.chimes_enabled and not headless)
        self.speaker = speaker or SpeechSpeaker(enabled=cfg.ui.voice_feedback and not headless, logger=self.log)

        self.media_guard = media_guard or MediaPlaybackGuard(
            use_pycaw=cfg.wake_word.media_guard_pycaw,
            pause_during_media=cfg.wake_word.pause_during_media,
        )
        self.audio = audio or AudioCaptureStream(cfg.audio, logger=self.log)
        self.vad = vad or SileroOnnxVAD(
            cfg.paths.models_dir / "silero_vad.onnx",
            threshold=cfg.vad.threshold,
            whisper_threshold=cfg.vad.whisper_threshold,
            sample_rate=cfg.audio.sample_rate,
            intra_op_threads=cfg.hardware.onnx_intra_op_threads,
            inter_op_threads=cfg.hardware.onnx_inter_op_threads,
            logger=self.log,
        )
        self.segmenter = SpeechSegmenter(
            self.vad,
            sample_rate=cfg.audio.sample_rate,
            chunk_samples=cfg.audio.chunk_samples,
            preroll_ms=cfg.audio.preroll_ms,
            silence_ms=cfg.vad.silence_ms,
            min_speech_ms=cfg.vad.min_speech_ms,
            max_utterance_s=cfg.vad.max_utterance_s,
        )
        self.wake = wake_detector or WakeWordDetector(
            cfg.wake_word,
            cfg.paths.models_dir,
            media_guard=self.media_guard,
            logger=self.log,
        )
        local_stt = stt or WhisperInt8Engine(
            cfg.paths.models_dir,
            self.runtime.stt_model_name,
            cfg.stt,
            cfg.hardware,
            auto_unload_s=self.runtime.stt_auto_unload_s,
            logger=self.log,
        )
        use_gemini_stt = (cfg.api.gemini_stt_enabled if gemini_stt is None else bool(gemini_stt)) and not self.offline_override
        if stt is None and use_gemini_stt and cfg.api.gemini_keys:
            cloud_stt = GeminiAudioSTT(
                cfg.api.gemini_keys,
                model=cfg.api.gemini_stt_model,
                timeout_s=cfg.api.timeout_s,
                backoff_s=cfg.api.cloud_backoff_s,
                sample_rate=cfg.audio.sample_rate,
                logger=self.log,
            )
            self.stt: Any = HybridSTTEngine(
                local_stt,
                cloud_stt,
                enabled=True,
                offline_mode=self.offline_override,
                logger=self.log,
            )
        else:
            self.stt = local_stt
        self.autocorrect = AutocorrectPipeline(memory=self.memory, whitelist=cfg.hotwords, logger=self.log)
        self.trainer = VoiceAdaptationTrainer(memory=self.memory, autocorrect=self.autocorrect, logger=self.log)
        saved_floor = self.trainer.load_noise_floor(default=self.audio.noise_floor_rms)
        self.audio.set_noise_floor(saved_floor)
        self.router = router or CommandRouter()
        self.brain = brain or HybridBrain(cfg.api, self.router, cfg.app_aliases, logger=self.log)
        self.registry = ToolRegistry(memory=self.memory, bus=self.bus)
        self.typer = typer or ClipboardTyper()
        self.tools: ToolSuite = register_all_tools(
            self.registry,
            cfg,
            memory=self.memory,
            autocorrect=self.autocorrect,
            typer=self.typer,
            on_overlay=self._handle_overlay,
            dry_run_getter=lambda: self.dry_run,
        )
        self.fast_decider = FastDecider(inspector=self.tools.inspector, safety_gate=self.safety_gate)
        self.peer_client = PeerClient(cfg.peer.peers, token=cfg.peer.token)
        self.registry.register(
            "send_peer",
            "Forward a voice/text command to another configured Batu PC over LAN",
            RiskTier.STATE_CHANGING,
            lambda a: (
                lambda ok, msg: ToolResult(ok, msg)
            )(*self.peer_client.send_command(str(a.get("peer", "")), str(a.get("cmd", "")))),
            arg_keys=("peer", "cmd"),
        )
        self._history: list[str] = []
        self._last_heard_raw: str = ""
        self.peer_server: Optional[PeerBridgeServer] = None
        if cfg.peer.enabled or serve_peer:
            self.peer_server = PeerBridgeServer(
                on_command=self.handle_transcript,
                get_status=lambda: {"state": self.state_machine.state.value, "model": self.runtime.stt_model_name},
                bind_host=cfg.peer.bind_host,
                port=cfg.peer.port,
                token=cfg.peer.token,
                logger=self.log,
            )

        init_state = (
            AgentState.SLEEP
            if (cfg.wake_word.start_asleep and self.wake.available)
            else AgentState.COMMAND
        )
        self.state_machine = StateMachine(
            command_idle_timeout_s=cfg.stt.command_idle_timeout_s,
            confirm_timeout_s=cfg.safety.confirm_timeout_s,
            initial_state=init_state,
            on_change=self._on_state_change,
        )
        self.orb = orb or StatusOrb(
            enabled=cfg.ui.orb_enabled and not headless,
            logger=self.log,
            initial_state=init_state,
            on_command=self.submit_ui_command,
            on_wake=self._wake_from_ui,
            on_toggle_whisper=self._toggle_whisper_from_ui,
            on_toggle_mute=self._toggle_mute_from_ui,
            on_exit=self.request_stop,
        )
        self.tray: Optional[TrayController] = tray
        if self.tray is None:
            self.tray = TrayController(
                get_state=lambda: self.state_machine.state,
                on_toggle_mute=self._toggle_mute_from_ui,
                is_whisper_mode=lambda: self.audio.whisper_mode,
                on_toggle_whisper=self._toggle_whisper_from_ui,
                is_media_pause=lambda: self.media_guard.manual_pause,
                on_toggle_media_pause=self._toggle_media_pause_from_ui,
                on_exit=self.request_stop,
                on_wake=self._wake_from_ui,
                on_toggle_hud=self.orb.toggle_expand,
                is_voice_feedback=lambda: self.speaker.enabled,
                on_toggle_voice_feedback=self._toggle_voice_feedback_from_ui,
                is_dry_run=lambda: self.dry_run,
                on_toggle_dry_run=self._toggle_dry_run,
                enabled=cfg.ui.tray_enabled and not headless,
                logger=self.log,
            )
        self._utt_q: "queue.Queue[Any]" = queue.Queue(maxsize=16)

    def _on_state_change(self, prev: AgentState, curr: AgentState) -> None:
        self.orb.set_state(curr)
        if self.tray is not None:
            self.tray.refresh()
        self.bus.publish("state.changed", {"from": prev.value, "to": curr.value})
        if curr == AgentState.SLEEP and prev != AgentState.SLEEP:
            self.chimes.play("sleep")
            self.autocorrect.unload()

    def _toggle_mute_from_ui(self) -> None:
        st = self.state_machine.toggle_mute()
        self.orb.set_feedback(output="Muted." if st == AgentState.MUTED else f"Resumed in {st.value}.")

    def _wake_from_ui(self) -> None:
        self.state_machine.set_muted(False)
        self.state_machine.wake()
        self.chimes.play("wake")
        self.speaker.say("I am listening")
        self.orb.set_feedback(heard="(manual wake)", output="I am listening.")

    def _toggle_voice_feedback_from_ui(self) -> None:
        new_val = not self.speaker.enabled
        self.speaker.set_enabled(new_val)
        if new_val:
            self.speaker.say("Voice feedback on")
        self.orb.set_feedback(output="Voice feedback ON." if new_val else "Voice feedback OFF.")
        if self.tray is not None:
            self.tray.refresh()

    def submit_ui_command(self, text: str) -> None:
        """Run a typed command from the HUD window off the Tkinter thread."""
        clean = text.strip()
        if not clean:
            return

        def _worker() -> None:
            if self.state_machine.state == AgentState.SLEEP:
                self.state_machine.wake()
            self.orb.set_feedback(heard=clean, output="Running...")
            out = self.handle_transcript(clean)
            self.orb.set_feedback(heard=clean, output=out or "Done.")

        threading.Thread(target=_worker, name="batu-ui-cmd", daemon=True).start()

    def set_whisper_mode(self, enabled: bool) -> None:
        self.audio.set_whisper_mode(enabled)
        self.vad.set_whisper_mode(enabled)
        self.bus.publish("whisper_mode.changed", {"enabled": enabled})

    def _toggle_whisper_from_ui(self) -> None:
        self.set_whisper_mode(not self.audio.whisper_mode)
        if self.tray is not None:
            self.tray.refresh()

    def _toggle_media_pause_from_ui(self) -> None:
        self.media_guard.set_manual_pause(not self.media_guard.manual_pause)
        if self.tray is not None:
            self.tray.refresh()

    def _toggle_dry_run(self) -> None:
        self.dry_run = not self.dry_run
        self.orb.set_feedback(output="Dry-Run Click Preview ON." if self.dry_run else "Live Click Mode ON.")
        if self.tray is not None:
            self.tray.refresh()

    def _handle_overlay(self, kind: str, payload: Any) -> None:
        self.orb.show_overlay(kind, payload)

    def _on_killswitch(self) -> None:
        self.speaker.interrupt()
        self.registry.cancel_pending(self.state_machine)
        self.chimes.play("sleep")
        self.bus.publish("safety.killswitch", {"reason": self.killswitch.reason or "Esc x2"})
        self.orb.set_feedback(output="Kill switch (Esc x2) — paused.")

    def request_stop(self) -> None:
        self.stop_event.set()
        try:
            self._utt_q.put_nowait(_STOP)
        except queue.Full:
            pass

    def handle_transcript(self, raw_text: str) -> str:
        """Process one transcribed or typed phrase across SLEEP / COMMAND / DICTATION / AWAITING_CONFIRM."""
        text = clean_transcript(raw_text.strip()) if raw_text else ""
        if not text:
            return ""
        if self.killswitch.stopped:
            self.killswitch.reset()
        state = self.state_machine.state
        if state == AgentState.MUTED:
            return ""

        if state == AgentState.SLEEP:
            woke, remainder = _match_wake_phrase(text, self.cfg.wake_word.phrase)
            if woke:
                self.state_machine.wake()
                self.chimes.play("wake")
                if remainder:
                    res_msg = self.handle_transcript(remainder)
                    return res_msg or "I am listening."
                self.speaker.say("I am listening")
                return "I am listening."
            return ""

        # Handle interactive voice repair ("no, I said open youtube") before overwriting _last_heard_raw
        if state != AgentState.DICTATION and state != AgentState.AWAITING_CONFIRM:
            repaired_target = parse_spoken_repair(text)
            if repaired_target is not None:
                prev_heard = self._last_heard_raw
                if prev_heard and prev_heard.lower().strip(" .!?,") != repaired_target.lower().strip(" .!?,"):
                    self.trainer.adapt_phrase(repaired_target, prev_heard)
                exec_out = self.handle_transcript(repaired_target)
                learned_note = f"Learned '{prev_heard}' -> '{repaired_target}'. " if prev_heard else ""
                return f"{learned_note}{exec_out}".strip()

        raw_snapshot = text
        if not text.lower().lstrip().startswith("replace "):
            corrected_cmd = self.memory.apply_corrections(text)
            if corrected_cmd != text:
                text = corrected_cmd
            else:
                text = clean_fumbles(text)
                if not text:
                    return ""

        if state == AgentState.AWAITING_CONFIRM:
            pending = self.state_machine.pending_confirmation
            routed_confirm = self.router.route(text)
            if routed_confirm.kind == "cancel":
                res = self.registry.cancel_pending(self.state_machine)
                self.chimes.play("done")
                self.speaker.say("Cancelled")
                return res.message

            passcode = self.cfg.safety.shutdown_passcode.strip()
            needs_passcode = (
                bool(passcode)
                and pending is not None
                and pending.tool == "system_power"
                and str(pending.args.get("action", "")).lower() in ("shutdown", "restart")
            )
            if needs_passcode:
                spoken_digits = _extract_spoken_digits(text)
                if spoken_digits == passcode:
                    res = self.registry.confirm_pending(self.state_machine)
                    self.chimes.play("confirm" if res.ok else "error")
                    if res.ok:
                        self.speaker.say("Passcode accepted. Shutting down PC.")
                    return res.message
                if spoken_digits:
                    self.registry.cancel_pending(self.state_machine)
                    self.chimes.play("error")
                    self.speaker.say("Wrong passcode. Cancelled.")
                    return "Incorrect passcode. Shutdown cancelled."
                if routed_confirm.kind == "confirm" and pending is not None:
                    self.state_machine.request_confirmation(pending.tool, pending.args, pending.prompt)
                    self.chimes.play("wake")
                    self.speaker.say("Say your shutdown passcode to confirm")
                    return "Say your shutdown passcode to confirm, or cancel."
                # Unrelated utterance aborts confirmation safely and falls through as new command
                self.registry.cancel_pending(self.state_machine)
            else:
                if routed_confirm.kind == "confirm":
                    res = self.registry.confirm_pending(self.state_machine)
                    self.chimes.play("confirm" if res.ok else "error")
                    return res.message
                # Unrelated utterance aborts confirmation safely and falls through as new command
                self.registry.cancel_pending(self.state_machine)

        self._last_heard_raw = raw_snapshot
        if state != AgentState.DICTATION and is_barge_stop(text):
            self.speaker.interrupt()
            self.registry.cancel_pending(self.state_machine)
            self.chimes.play("sleep")
            return "Stopped."

        routed = self.router.route(text)
        if self.state_machine.state == AgentState.DICTATION:
            if routed.kind == "mode" and routed.mode_delta in ("COMMAND", "SLEEP"):
                if routed.mode_delta == "SLEEP":
                    self.state_machine.sleep()
                else:
                    self.state_machine.exit_dictation()
                self.chimes.play("dictation_off")
                return routed.reply
            if routed.kind == "whisper" and routed.whisper_delta is not None:
                self.set_whisper_mode(routed.whisper_delta)
                self.chimes.play("done")
                return routed.reply
            if routed.kind == "steps" and len(routed.steps) == 1 and routed.steps[0].tool == "dictation_edit":
                res = self.registry.execute_or_gate("dictation_edit", routed.steps[0].args, self.state_machine)
                self.chimes.play("done" if res.ok else "error")
                return res.message
            corrected = self.autocorrect.correct(text)
            pasted = self.typer.paste_text(f"{corrected} ")
            self.state_machine.touch_activity()
            self.chimes.play("done" if pasted else "error")
            return f"Dictated: {corrected}"

        if routed.kind == "exit":
            self.chimes.play("sleep")
            self.orb.set_feedback(heard=text, output=routed.reply)
            self.request_stop()
            return routed.reply

        if routed.kind == "help":
            self.chimes.play("done")
            self.orb.set_feedback(heard=text, output=routed.reply)
            return routed.reply

        if routed.kind == "dry_run" and routed.whisper_delta is not None:
            self.dry_run = bool(routed.whisper_delta)
            if self.tray is not None:
                self.tray.refresh()
            self.chimes.play("done")
            return routed.reply

        if routed.kind == "mode":
            if routed.mode_delta == "DICTATION":
                self.state_machine.enter_dictation()
                self.chimes.play("dictation_on")
                self.speaker.say("Ready to type on screen")
            elif routed.mode_delta == "SLEEP":
                self.state_machine.sleep()
            else:
                self.state_machine.exit_dictation()
                if routed.reply.startswith("Listening"):
                    self.chimes.play("wake")
                    self.speaker.say("I am listening")
            return routed.reply

        if routed.kind == "whisper" and routed.whisper_delta is not None:
            self.set_whisper_mode(routed.whisper_delta)
            self.chimes.play("done")
            return routed.reply

        if routed.kind == "voice_feedback" and routed.whisper_delta is not None:
            self.speaker.set_enabled(routed.whisper_delta)
            if self.tray is not None:
                self.tray.refresh()
            if routed.whisper_delta:
                self.speaker.say("Voice feedback on")
            self.chimes.play("done")
            return routed.reply

        if routed.kind == "ping":
            self.chimes.play("wake")
            self.speaker.say("Yes, I am listening")
            return routed.reply

        if routed.kind != "steps":
            screen_ctx = ""
            if self.cfg.api.hybrid_enabled and not self.offline_override and self.tools.inspector.last_snapshot is not None:
                screen_ctx = self.tools.inspector.last_snapshot.to_compact_text(max_items=12)
            dec = self.brain.resolve(
                text,
                self.registry,
                history=self._history,
                offline_override=self.offline_override,
                screen_context=screen_ctx,
            )
            if dec.kind == "answer" and dec.say:
                self.chimes.play("done")
                self.speaker.say(dec.say)
                self._history.extend((f"User: {text}", f"Batu: {dec.say}"))
                self._history = self._history[-8:]
                return dec.say
            if dec.kind == "plan" and dec.steps:
                routed_steps = dec.steps
                planned_say = dec.say
            else:
                self.chimes.play("error")
                return routed.reply
        else:
            routed_steps = routed.steps
            planned_say = ""

        messages: list[str] = []
        speak_tools = frozenset((
            "sys_info", "tell_time", "list_notes", "take_note", "read_clipboard",
            "take_screenshot", "screen_inspect", "routine_list",
        ))
        for step in routed_steps:
            if self.killswitch.stopped or self.stop_event.is_set():
                messages.append("Stopped by kill switch.")
                break
            if (
                step.tool == "screen_click_target"
                and self.cfg.safety.input_interrupt_yield
                and self.input_monitor.user_recently_active(0.4)
            ):
                messages.append("Paused: user mouse/keyboard active.")
                break

            res = self.registry.execute_or_gate(step.tool, step.args, self.state_machine)
            self.chimes.play("done" if res.ok else "error")

            if (
                res.mode_delta == AgentState.AWAITING_CONFIRM
                and self.state_machine.state != AgentState.AWAITING_CONFIRM
                and isinstance(res.data, dict)
                and res.data.get("needs_confirm")
            ):
                conf_args = dict(res.data.get("confirm_args") or step.args)
                self.state_machine.request_confirmation(step.tool, conf_args, res.message)

            if self.state_machine.state == AgentState.AWAITING_CONFIRM:
                if step.tool == "system_power" and self.cfg.safety.shutdown_passcode.strip():
                    act = str(step.args.get("action", "shutdown"))
                    prompt = f"Confirm PC {act}? Say passcode or cancel."
                    self.speaker.say("Confirm turn off. Say your shutdown passcode, or cancel.")
                    messages.append(prompt)
                else:
                    self.speaker.say(res.message)
                    messages.append(res.message)
                break

            if step.tool == "routine_run" and res.ok and isinstance(res.data, dict) and res.data.get("commands"):
                sub_msgs = [self.handle_transcript(cmd) for cmd in res.data["commands"]]
                messages.extend(m for m in sub_msgs if m)
                continue
            if step.tool == "cancel_shutdown" and res.ok:
                self.speaker.say("Shutdown cancelled")
            elif step.tool in speak_tools and res.ok:
                self.speaker.say(res.message)
            messages.append(res.message)
        combined = redact(" | ".join(messages))
        if planned_say and all("failed" not in m.lower() for m in messages):
            self.speaker.say(planned_say)
        self._history.extend((f"User: {redact(text)}", f"Batu: {combined}"))
        self._history = self._history[-8:]
        return combined

    def _audio_loop(self) -> None:
        try:
            for chunk in self.audio.read_chunks(self.stop_event, timeout=0.3):
                state = self.state_machine.state
                if state == AgentState.MUTED:
                    continue
                if self.speaker.is_speaking:
                    self.segmenter.reset()
                    continue
                if state == AgentState.SLEEP:
                    if self.wake.available:
                        if self.wake.accept_chunk(chunk):
                            self.segmenter.reset()
                            self.state_machine.wake()
                            self.chimes.play("wake")
                            self.speaker.say("I am listening")
                            self.orb.set_feedback(heard="(wake word)", output="I am listening.")
                        continue
                utt = self.segmenter.accept_chunk(chunk)
                if utt is not None:
                    self.early_pause.reset()
                    self.orb.set_feedback(heard="Transcribing speech...", output=None)
                    if self._utt_q.full():
                        try:
                            self._utt_q.get_nowait()
                        except queue.Empty:
                            pass
                    self._utt_q.put(utt)
                elif state == AgentState.COMMAND:
                    self.early_pause.accept_chunk(chunk, chunk.size)
        except Exception:
            self.log.exception("Audio loop failed")
        finally:
            try:
                self._utt_q.put_nowait(_STOP)
            except queue.Full:
                pass

    def _stt_worker(self) -> None:
        while not self.stop_event.is_set():
            try:
                item = self._utt_q.get(timeout=2.0)
            except queue.Empty:
                self.state_machine.check_timeouts()
                self.stt.unload_if_idle()
                continue
            if item is _STOP:
                break
            try:
                learned_hotwords = list(self.cfg.hotwords)
                for target_phrase in self.memory.get_corrections().values():
                    if target_phrase not in learned_hotwords:
                        learned_hotwords.append(target_phrase)
                res = self.stt.transcribe(np.asarray(item, dtype=np.float32), extra_hotwords=learned_hotwords)
                if res.text:
                    reply = self.handle_transcript(res.text)
                    shown_out = reply or (
                        "Sleeping — say 'Hey Batu'"
                        if self.state_machine.state == AgentState.SLEEP
                        else "Done."
                    )
                    self.orb.set_feedback(heard=res.text, output=shown_out)
                    if reply:
                        self.log.info("[STT -> %s] %s", redact(res.text), redact(reply))
                else:
                    self.log.info("[STT filtered] reason=%s", res.filtered_reason)
                    self.orb.set_feedback(heard=f"(ignored: {res.filtered_reason})", output=None)
            except Exception as exc:
                msg = redact(str(exc))
                self.log.warning("STT execution error: %s", msg)
                self.orb.set_feedback(output=f"STT error: {msg}")
                self.chimes.play("error")

    def run_voice(self) -> None:
        """Start UI, optional PeerBridge, input monitor, audio stream, and STT worker."""
        apply_thermal_process_priority(self.cfg.hardware.below_normal_priority)
        self.bus.start()
        if not self._headless and self.cfg.safety.input_interrupt_yield:
            self.input_monitor.start()
        if self.peer_server is not None:
            try:
                p_port = self.peer_server.start()
                self.log.info("PeerBridge listening on %s:%d", self.cfg.peer.bind_host, p_port)
            except Exception as exc:
                self.log.warning("PeerBridge unavailable: %s", exc)
        self.orb.start()
        if self.tray is not None:
            self.tray.start()
        threads: tuple[threading.Thread, ...] = ()
        try:
            mic_ok = False
            try:
                self.audio.start()
                mic_ok = True
            except Exception as exc:
                self.log.error("%s", exc)
                self.orb.set_feedback(
                    heard="Mic unavailable — type a command below or enable Windows Mic Privacy",
                    output=str(exc),
                )
            if mic_ok:
                audio_t = threading.Thread(target=self._audio_loop, name="batu-audio", daemon=True)
                stt_t = threading.Thread(target=self._stt_worker, name="batu-stt", daemon=True)
                threads = (audio_t, stt_t)
                audio_t.start()
                stt_t.start()
                if self.state_machine.state == AgentState.COMMAND:
                    def _warm_stt() -> None:
                        try:
                            if not self.stop_event.is_set():
                                self.stt._ensure_loaded()
                        except Exception:
                            pass
                    threading.Thread(target=_warm_stt, name="batu-stt-warm", daemon=True).start()
                    self.speaker.say("I am listening")
                self.chimes.play("wake")
                self.orb.set_feedback(
                    heard=f"Mic ready: {self.audio.device_name}",
                    output=f"I am listening ({self.state_machine.state.value} mode).",
                )
            self.log.info(
                "Batu ready (eco=%s, model=%s, free_ram=%.2f GB, unload=%ds, mic=%s)",
                self.runtime.eco_mode, self.runtime.stt_model_name,
                self.runtime.free_ram_gb, self.runtime.stt_auto_unload_s, mic_ok,
            )
            while not self.stop_event.is_set():
                self.stop_event.wait(0.5)
        finally:
            self.shutdown(threads=threads)

    def run_text(self) -> None:
        """Interactive stdin mode for quick testing without a microphone."""
        print("Batu Voice Agent — Created by Ankit (@Madryon). Permission required to modify/redistribute.", flush=True)
        self.bus.start()
        self.state_machine.wake()
        try:
            while not self.stop_event.is_set():
                try:
                    line = input(f"batu[{self.state_machine.state.value}]> ")
                except EOFError:
                    break
                if line.strip().lower() in ("exit", "quit"):
                    break
                out = self.handle_transcript(line)
                if out:
                    print(out, flush=True)
        finally:
            self.shutdown()

    def shutdown(self, threads: Sequence[threading.Thread] = ()) -> None:
        self.request_stop()
        self.input_monitor.stop()
        for t in threads:
            t.join(timeout=2.0)
        self.audio.stop()
        if self.peer_server is not None:
            self.peer_server.stop()
        self.speaker.stop()
        self.stt.unload()
        self.autocorrect.unload()
        if self.tray is not None:
            self.tray.stop()
        self.orb.stop()
        self.bus.stop()
        self.memory.close()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="batu", description="100% offline low-RAM PC voice agent.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    parser.add_argument("--text", action="store_true", help="Interactive text prompt without mic/UI")
    parser.add_argument("--headless", action="store_true", help="Disable tray/orb/chimes UI")
    parser.add_argument("--offline", action="store_true", help="Disable cloud LLM fallback (offline STT + local rules/Ollama only)")
    parser.add_argument("--serve-peer", action="store_true", help="Expose token-authenticated PeerBridge HTTP server")
    parser.add_argument("--dry-run-actions", action="store_true", help="Preview UI clicks instead of clicking live")
    parser.add_argument("--realtime", action="store_true", help="Enable OpenAI Realtime WS bridge when key is present")
    parser.add_argument("--gemini-stt", action="store_true", help="Use Gemini Audio inline-WAV STT when GEMINI_API_KEY is set (falls back to offline Whisper)")
    parser.add_argument("--stt-model", type=str, default=None, help="Override STT model dir (e.g. tiny.en, base.en, small.en, small)")
    parser.add_argument("--train-voice", action="store_true", help="Calibrate microphone & train personal voice corrections into SQLite")
    parser.add_argument("--dry-check", action="store_true", help="Check hardware budget, portable paths & model readiness")
    return parser.parse_args(argv)


def _acquire_single_instance_mutex() -> Any:
    """Prevent duplicate start_batu.cmd instances fighting over the microphone on Windows."""
    if platform.system() != "Windows":
        return None
    try:
        import ctypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
        k32.CreateMutexW.restype = ctypes.c_void_p
        handle = k32.CreateMutexW(None, 0, "Local\\BatuOfflineVoiceAgentMutex")
        if handle and k32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
            k32.CloseHandle(handle)
            return False
        return handle
    except Exception:
        return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    log = _setup_logging(cfg.paths.log_dir)
    runtime = resolve_runtime_profile(cfg)
    if args.stt_model:
        runtime = RuntimeProfile(
            eco_mode=runtime.eco_mode,
            free_ram_gb=runtime.free_ram_gb,
            stt_model_name=str(args.stt_model).strip(),
            stt_auto_unload_s=runtime.stt_auto_unload_s,
        )

    if args.train_voice:
        from scripts.train_voice import run_interactive_training  # type: ignore[import-not-found]
        return int(run_interactive_training(cfg=cfg, model_name=runtime.stt_model_name))

    if args.dry_check:
        model_dir = cfg.paths.models_dir / runtime.stt_model_name
        silero_ok = (cfg.paths.models_dir / "silero_vad.onnx").is_file()
        stt_ok = (model_dir / "model.bin").is_file()
        cloud_tags = [
            name for name, keys in (
                ("openai", cfg.api.openai_keys),
                ("groq", cfg.api.groq_keys),
                ("xai", cfg.api.xai_keys),
                ("gemini", cfg.api.gemini_keys),
                ("openrouter", cfg.api.openrouter_keys),
            ) if keys
        ]
        gem_stt_ready = bool((cfg.api.gemini_stt_enabled or args.gemini_stt) and cfg.api.gemini_keys and not args.offline)
        print(
            f"Batu Dry-Check (by Ankit / @Madryon — Permission required to modify/redistribute) | "
            f"OS: {platform.system()} | Free RAM: {runtime.free_ram_gb:.2f} GB | Eco: {runtime.eco_mode} | "
            f"STT: {runtime.stt_model_name} (present={stt_ok}, unload={runtime.stt_auto_unload_s}s, gemini_stt={gem_stt_ready}) | "
            f"Silero ONNX: {silero_ok} | Skydive Safety+UI+MCP: ready | Cloud keys: {', '.join(cloud_tags) or 'none'} | Ollama: {cfg.api.local_llm_url}"
        )
        return 0

    mutex_handle = None
    if not args.text and not args.headless:
        mutex_handle = _acquire_single_instance_mutex()
        if mutex_handle is False:
            msg = "Batu is already running. Check the Batu window or System Tray (^ near clock)."
            log.info(msg)
            if platform.system() == "Windows":
                try:
                    import ctypes
                    ctypes.windll.user32.MessageBoxW(None, msg, "Batu Voice Agent", 0x40)
                except Exception:
                    pass
            return 0

    daemon = BatuDaemon(
        cfg,
        runtime=runtime,
        headless=bool(args.headless or args.text),
        logger=log,
        offline=bool(args.offline),
        serve_peer=bool(args.serve_peer),
        dry_run=bool(args.dry_run_actions or cfg.safety.dry_run_actions),
        gemini_stt=True if args.gemini_stt else None,
    )

    def _sig_handler(_signum: int, _frame: Any) -> None:
        daemon.request_stop()

    for sig in (signal.SIGINT, getattr(signal, "SIGTERM", signal.SIGINT)):
        try:
            signal.signal(sig, _sig_handler)
        except Exception:
            pass

    try:
        if args.text:
            daemon.run_text()
        else:
            daemon.run_voice()
    finally:
        if mutex_handle and platform.system() == "Windows":
            try:
                import ctypes
                ctypes.WinDLL("kernel32").CloseHandle(mutex_handle)
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
