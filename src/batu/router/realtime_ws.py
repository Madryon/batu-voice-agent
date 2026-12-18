"""Freefall StreamGuard & zero-dependency RFC-6455 OpenAI Realtime WebSocket client (MIT adapted).

Supports both offline/local testing (loopback ws://) and OpenAI Realtime Voice Agent
API (wss://api.openai.com/v1/realtime) with server VAD barge-in & function calling,
using Python stdlib only (no external websocket dependency required).
"""
from __future__ import annotations

import array
import asyncio
import base64
import hashlib
import json
import os
import ssl
import struct
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Mapping, Optional, Sequence
from urllib.parse import urlencode, urlsplit

from ..core.redact import redact

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0C85B11B"
MAX_PENDING_CHUNKS = 256


class StreamDelta(str):
    """Streamed text slice carrying byte/char offset and retry attempt number."""

    offset: int
    attempt: int

    def __new__(cls, text: str, *, offset: int = 0, attempt: int = 0) -> "StreamDelta":
        obj = super().__new__(cls, text)
        obj.offset = int(offset)
        obj.attempt = int(attempt)
        return obj


class StreamGuard:
    """Emit each streamed command/reply chunk strictly once in order across reconnect retries."""

    def __init__(self) -> None:
        self.text: str = ""
        self.attempt: int = 0
        self._got: str = ""
        self._pending: dict[int, str] = {}
        self.repeats: int = 0
        self.reordered: int = 0
        self.restarts: int = 0
        self.diverged: Optional[str] = None

    @property
    def missing(self) -> int:
        return len(self._pending)

    def _stop(self, reason: str) -> str:
        self.diverged = reason
        return ""

    def _drain(self) -> None:
        while self._pending:
            have = len(self._got)
            ready = [o for o in self._pending if o <= have]
            if not ready:
                return
            for o in sorted(ready):
                s = self._pending.pop(o)
                if o + len(s) <= len(self._got):
                    if self._got[o : o + len(s)] != s:
                        self._stop("duplicate offset collided with different text")
                        return
                    continue
                if self._got[o:] != s[: len(self._got) - o]:
                    self._stop("overlapping chunk disagreed with emitted text")
                    return
                self._got += s[len(self._got) - o :]

    def _emit(self) -> str:
        if self.diverged is not None:
            return ""
        n = len(self.text)
        if len(self._got) <= n:
            if self.text[: len(self._got)] != self._got:
                return self._stop("restarted attempt diverged from committed prefix")
            return ""
        if self._got[:n] != self.text:
            return self._stop("restarted attempt diverged from committed prefix")
        new = self._got[n:]
        self.text = self._got
        return new

    def feed(self, chunk: str) -> str:
        if self.diverged is not None:
            return ""
        if not isinstance(chunk, StreamDelta):
            self._got += chunk
            return self._emit()
        if chunk.attempt < self.attempt:
            self.repeats += 1
            return ""
        if chunk.attempt > self.attempt:
            self.attempt = chunk.attempt
            self.restarts += 1
            self._got = ""
            self._pending.clear()
        o, s = chunk.offset, str(chunk)
        if o < 0:
            return self._stop("negative chunk offset")
        end = o + len(s)
        have = len(self._got)
        if end <= have:
            if self._got[o:end] != s:
                return self._stop("chunk disagreed with earlier text")
            self.repeats += 1
            return ""
        if o > have:
            if self._pending.get(o, s) != s:
                return self._stop("pending chunk disagreed at same offset")
            if o in self._pending:
                self.repeats += 1
                return ""
            if len(self._pending) >= MAX_PENDING_CHUNKS:
                return self._stop("too many out-of-order chunks")
            self._pending[o] = s
            self.reordered += 1
            return ""
        if self._got[o:] != s[: have - o]:
            return self._stop("partial overlap disagreed")
        self._got += s[have - o :]
        self._drain()
        return self._emit()


def resample_pcm16(pcm: bytes, src: int, dst: int) -> bytes:
    """Linear resample mono 16-bit PCMLE between sample rates (e.g. 16 kHz -> 24 kHz)."""
    if src == dst or not pcm or src <= 0 or dst <= 0:
        return pcm
    arr = array.array("h")
    arr.frombytes(pcm[: (len(pcm) // 2) * 2])
    n = len(arr)
    if n == 0:
        return b""
    m = max(1, int(n * dst / src))
    out = array.array("h", [0]) * m
    ratio = src / dst
    for i in range(m):
        x = i * ratio
        j = int(x)
        frac = x - j
        s0 = arr[j] if j < n else arr[-1]
        s1 = arr[j + 1] if (j + 1) < n else s0
        out[i] = int(s0 + (s1 - s0) * frac)
    return out.tobytes()


class MinimalWebSocket:
    """Lightweight stdlib RFC-6455 asyncio WebSocket client (ws:// loopback or wss:// TLS)."""

    def __init__(self) -> None:
        self._reader: Optional[asyncio.StreamReader] = None
        self._writer: Optional[asyncio.StreamWriter] = None
        self._lock = asyncio.Lock()
        self.closed = False

    async def connect(
        self,
        url: str,
        *,
        headers: Optional[Mapping[str, str]] = None,
        timeout_s: float = 10.0,
    ) -> None:
        parts = urlsplit(url)
        scheme = parts.scheme.lower()
        if scheme not in ("ws", "wss"):
            raise ValueError(f"Unsupported WebSocket scheme: {scheme!r}")
        host = parts.hostname or "127.0.0.1"
        port = parts.port or (443 if scheme == "wss" else 80)
        path = parts.path or "/"
        if parts.query:
            path += f"?{parts.query}"

        ssl_ctx = ssl.create_default_context() if scheme == "wss" else None
        self._reader, self._writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, ssl=ssl_ctx, limit=8 << 20),
            timeout=timeout_s,
        )
        key_b64 = base64.b64encode(os.urandom(16)).decode("ascii")
        expected_accept = base64.b64encode(hashlib.sha1((key_b64 + _WS_GUID).encode("ascii")).digest()).decode("ascii")

        req_lines = [
            f"GET {path} HTTP/1.1",
            f"Host: {host}:{port}" if parts.port else f"Host: {host}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {key_b64}",
            "Sec-WebSocket-Version: 13",
        ]
        for k, v in (headers or {}).items():
            req_lines.append(f"{k}: {v}")
        raw_req = ("\r\n".join(req_lines) + "\r\n\r\n").encode("utf-8")
        self._writer.write(raw_req)
        await self._writer.drain()

        status_line = await asyncio.wait_for(self._reader.readline(), timeout=timeout_s)
        if b"101" not in status_line:
            await self.close()
            raise ConnectionError(f"WebSocket handshake failed: {status_line.decode(errors='replace').strip()}")
        resp_headers: dict[str, str] = {}
        while True:
            hdr = await asyncio.wait_for(self._reader.readline(), timeout=timeout_s)
            if hdr in (b"\r\n", b"\n", b""):
                break
            if b":" in hdr:
                hk, hv = hdr.decode("latin1").split(":", 1)
                resp_headers[hk.strip().lower()] = hv.strip()
        if resp_headers.get("sec-websocket-accept") != expected_accept:
            await self.close()
            raise ConnectionError("Invalid Sec-WebSocket-Accept header")
        self.closed = False

    async def _write_frame(self, opcode: int, data: bytes) -> None:
        if self._writer is None or self.closed:
            raise ConnectionError("WebSocket is closed")
        length = len(data)
        header = bytearray([0x80 | (opcode & 0x0F)])
        if length < 126:
            header.append(0x80 | length)
        elif length <= 0xFFFF:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        mask = os.urandom(4)
        header.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
        async with self._lock:
            self._writer.write(bytes(header) + masked)
            await self._writer.drain()

    async def send_text(self, text: str) -> None:
        await self._write_frame(0x1, text.encode("utf-8"))

    async def recv_text(self) -> Optional[str]:
        if self._reader is None or self.closed:
            return None
        while True:
            try:
                b1b2 = await self._reader.readexactly(2)
            except asyncio.IncompleteReadError:
                self.closed = True
                return None
            opcode = b1b2[0] & 0x0F
            masked = bool(b1b2[1] & 0x80)
            length = b1b2[1] & 0x7F
            if length == 126:
                length = struct.unpack("!H", await self._reader.readexactly(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", await self._reader.readexactly(8))[0]
            mask = await self._reader.readexactly(4) if masked else b""
            payload = await self._reader.readexactly(length) if length else b""
            if masked:
                payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
            if opcode == 0x8:  # Close
                self.closed = True
                return None
            if opcode == 0x9:  # Ping -> Pong
                await self._write_frame(0xA, payload)
                continue
            if opcode in (0x1, 0x0):
                return payload.decode("utf-8", errors="replace")

    async def close(self) -> None:
        if self._writer is not None and not self.closed:
            try:
                await self._write_frame(0x8, b"")
            except Exception:
                pass
        self.closed = True
        if self._writer is not None:
            try:
                self._writer.close()
            except Exception:
                pass
            self._writer = None


@dataclass
class LiveEvent:
    """Normalized OpenAI/Gemini Realtime event consumed by Batu."""

    kind: str  # transcript_in | transcript_out | tool_call | interrupted | turn_complete | error | closed
    text: str = ""
    final: bool = False
    call_id: str = ""
    name: str = ""
    args: dict[str, Any] = field(default_factory=dict)


DEFAULT_REALTIME_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "type": "function",
        "name": "batu_command",
        "description": "Execute a Batu desktop/browser voice command cleanly.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "Natural command such as 'open brave'."}},
            "required": ["command"],
        },
    },
    {
        "type": "function",
        "name": "click_target",
        "description": "Click a numbered (#2) or named button on the active window.",
        "parameters": {
            "type": "object",
            "properties": {"target": {"type": "string"}},
            "required": ["target"],
        },
    },
    {
        "type": "function",
        "name": "inspect_screen",
        "description": "Inspect visible controls on the active window (passwords redacted).",
        "parameters": {"type": "object", "properties": {}},
    },
)


class OpenAIRealtimeClient:
    """Stateful OpenAI Realtime (`gpt-realtime-2.1`) session with server VAD barge-in."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "gpt-realtime-2.1",
        base_url: str = "https://api.openai.com/v1",
        silence_ms: int = 350,
        transcribe_model: str = "gpt-4o-mini-transcribe",
        ws_factory: Optional[Any] = None,
    ) -> None:
        if not api_key:
            raise ValueError("OpenAIRealtimeClient requires a non-empty API key.")
        self._key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.silence_ms = max(150, int(silence_ms))
        self.transcribe_model = transcribe_model
        self._ws_factory = ws_factory or MinimalWebSocket
        self._ws: Any = None
        self.stream_guard = StreamGuard()

    def build_url(self) -> str:
        ws_base = self.base_url.replace("https://", "wss://", 1).replace("http://", "ws://", 1)
        return f"{ws_base}/realtime?{urlencode({'model': self.model})}"

    def build_session_update(
        self,
        instructions: str,
        tools: Sequence[Mapping[str, Any]] = DEFAULT_REALTIME_TOOLS,
    ) -> dict[str, Any]:
        return {
            "type": "session.update",
            "session": {
                "type": "realtime",
                "instructions": instructions,
                "output_modalities": ["text"],
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": 24000},
                        "transcription": {"model": self.transcribe_model},
                        "turn_detection": {
                            "type": "server_vad",
                            "silence_duration_ms": self.silence_ms,
                            "create_response": True,
                            "interrupt_response": True,
                        },
                    }
                },
                "tools": list(tools),
                "tool_choice": "auto",
            },
        }

    async def connect(
        self,
        instructions: str = "You are Batu, a fast helpful desktop voice agent. Keep answers concise.",
        tools: Sequence[Mapping[str, Any]] = DEFAULT_REALTIME_TOOLS,
    ) -> None:
        self._ws = self._ws_factory()
        await self._ws.connect(
            self.build_url(),
            headers={"Authorization": f"Bearer {self._key}"},
        )
        await self._send_json(self.build_session_update(instructions, tools))

    async def _send_json(self, payload: Mapping[str, Any]) -> None:
        if self._ws is None:
            raise ConnectionError("Realtime WebSocket not connected.")
        await self._ws.send_text(json.dumps(payload))

    async def send_audio(self, pcm16: bytes, sample_rate: int = 16000) -> None:
        pcm24 = resample_pcm16(pcm16, sample_rate, 24000)
        await self._send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm24).decode("ascii")})

    async def send_text(self, text: str) -> None:
        await self._send_json(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": text}],
                },
            }
        )
        await self._send_json({"type": "response.create"})

    async def send_tool_result(self, call_id: str, output: Mapping[str, Any]) -> None:
        await self._send_json(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": json.dumps(output),
                },
            }
        )
        await self._send_json({"type": "response.create"})

    async def cancel_response(self) -> None:
        """Issue immediate barge-in cancellation on the server stream."""
        await self._send_json({"type": "response.cancel"})

    async def events(self) -> AsyncIterator[LiveEvent]:
        if self._ws is None:
            return
        while True:
            raw = await self._ws.recv_text()
            if raw is None:
                yield LiveEvent(kind="closed")
                return
            try:
                ev = json.loads(raw)
            except json.JSONDecodeError:
                continue
            etype = str(ev.get("type", ""))
            if etype == "input_audio_buffer.speech_started":
                yield LiveEvent(kind="interrupted")
            elif etype == "conversation.item.input_audio_transcription.completed":
                yield LiveEvent(kind="transcript_in", text=str(ev.get("transcript", "")), final=True)
            elif etype == "response.output_text.delta":
                delta = str(ev.get("delta", ""))
                emitted = self.stream_guard.feed(delta)
                if emitted:
                    yield LiveEvent(kind="transcript_out", text=emitted, final=False)
            elif etype == "response.output_item.done":
                item = ev.get("item") or {}
                if isinstance(item, Mapping) and item.get("type") == "function_call":
                    raw_args = str(item.get("arguments", "") or "{}")
                    try:
                        parsed = json.loads(raw_args)
                    except json.JSONDecodeError:
                        parsed = {}
                    yield LiveEvent(
                        kind="tool_call",
                        call_id=str(item.get("call_id", "")),
                        name=str(item.get("name", "")),
                        args=dict(parsed) if isinstance(parsed, Mapping) else {},
                        final=True,
                    )
            elif etype == "response.done":
                self.stream_guard = StreamGuard()
                yield LiveEvent(kind="turn_complete", final=True)
            elif etype == "error":
                err = ev.get("error") or {}
                msg = redact(str(err.get("message", "Realtime API error")) if isinstance(err, Mapping) else str(err))
                yield LiveEvent(kind="error", text=msg)

    async def close(self) -> None:
        if self._ws is not None:
            await self._ws.close()
            self._ws = None
