"""Tests for Freefall StreamGuard, PCM resampling & stdlib OpenAIRealtimeClient loopback WS."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import struct

from batu.router.realtime_ws import OpenAIRealtimeClient, StreamDelta, StreamGuard, resample_pcm16

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0C85B11B"


def test_stream_guard_reorders_dedups_and_catches_divergence() -> None:
    guard = StreamGuard()
    assert guard.feed(StreamDelta("open ", offset=0, attempt=0)) == "open "
    assert guard.feed(StreamDelta("youtube", offset=5, attempt=0)) == "youtube"
    # Duplicate chunk ignored cleanly
    assert guard.feed(StreamDelta("open ", offset=0, attempt=0)) == ""
    assert guard.repeats == 1

    # Out-of-order chunk drains cleanly once gap arrives
    g2 = StreamGuard()
    assert g2.feed(StreamDelta("brave", offset=5, attempt=0)) == ""
    assert g2.reordered == 1
    assert g2.feed(StreamDelta("open ", offset=0, attempt=0)) == "open brave"

    # Restart attempt agreeing with prefix emits only new suffix
    assert g2.feed(StreamDelta("open brave!", offset=0, attempt=1)) == "!"
    assert g2.restarts == 1

    # Restart attempt disagreeing with already-emitted text flags divergence
    assert g2.feed(StreamDelta("close", offset=0, attempt=2)) == ""
    assert g2.diverged is not None


def test_resample_pcm16_16k_to_24k_scales_samples() -> None:
    pcm_in = struct.pack("<160h", *([1000] * 160))
    pcm_out = resample_pcm16(pcm_in, 16000, 24000)
    assert len(pcm_out) == 240 * 2


def test_openai_realtime_client_loopback_ws_session_and_barge_in() -> None:
    received_client_msgs: list[dict] = []

    async def _send_ws_frame(writer: asyncio.StreamWriter, text: str) -> None:
        raw = text.encode("utf-8")
        hdr = bytearray([0x81])
        if len(raw) < 126:
            hdr.append(len(raw))
        else:
            hdr.append(126)
            hdr.extend(struct.pack("!H", len(raw)))
        writer.write(bytes(hdr) + raw)
        await writer.drain()

    async def _recv_ws_frame(reader: asyncio.StreamReader) -> dict | None:
        try:
            b1, b2 = await reader.readexactly(2)
        except asyncio.IncompleteReadError:
            return None
        if (b1 & 0x0F) == 0x8:
            return None
        ln = b2 & 0x7F
        if ln == 126:
            ln = struct.unpack("!H", await reader.readexactly(2))[0]
        elif ln == 127:
            ln = struct.unpack("!Q", await reader.readexactly(8))[0]
        mask = await reader.readexactly(4) if (b2 & 0x80) else b""
        data = await reader.readexactly(ln)
        if mask:
            data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
        return json.loads(data.decode("utf-8"))

    async def _run() -> list[str]:
        async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            headers: dict[str, str] = {}
            while True:
                line = await reader.readline()
                if line in (b"\r\n", b"\n", b""):
                    break
                if b":" in line:
                    k, v = line.decode("latin1").split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            acc = base64.b64encode(
                hashlib.sha1((headers["sec-websocket-key"] + _WS_GUID).encode("ascii")).digest()
            ).decode("ascii")
            writer.write(
                (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {acc}\r\n\r\n"
                ).encode("ascii")
            )
            await writer.drain()

            msg1 = await _recv_ws_frame(reader)
            if msg1:
                received_client_msgs.append(msg1)
            await _send_ws_frame(writer, json.dumps({"type": "response.output_text.delta", "delta": "Opening "}))
            await _send_ws_frame(writer, json.dumps({
                "type": "response.output_item.done",
                "item": {"type": "function_call", "call_id": "c1", "name": "batu_command", "arguments": '{"command":"open youtube"}'},
            }))
            await _send_ws_frame(writer, json.dumps({"type": "input_audio_buffer.speech_started"}))
            await _send_ws_frame(writer, json.dumps({"type": "response.done"}))
            writer.close()

        srv = await asyncio.start_server(_handle, "127.0.0.1", 0)
        port = srv.sockets[0].getsockname()[1]
        client = OpenAIRealtimeClient("sk-test-fake-key-12345678", base_url=f"http://127.0.0.1:{port}")
        seen_kinds: list[str] = []
        async with srv:
            await client.connect()
            async for ev in client.events():
                seen_kinds.append(ev.kind)
                if ev.kind == "tool_call":
                    assert ev.name == "batu_command"
                    assert ev.args == {"command": "open youtube"}
                if ev.kind in ("closed", "turn_complete"):
                    if ev.kind == "closed":
                        break
            await client.close()
        return seen_kinds

    kinds = asyncio.run(_run())
    assert received_client_msgs and received_client_msgs[0]["type"] == "session.update"
    assert "transcript_out" in kinds
    assert "tool_call" in kinds
    assert "interrupted" in kinds
