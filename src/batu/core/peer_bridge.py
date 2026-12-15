"""Token-authenticated stdlib HTTP JSON relay for cross-PC pen-drive control."""
from __future__ import annotations

import hmac
import json
import logging
import platform
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Mapping, Optional
from urllib.parse import urlparse


class PeerBridgeServer:
    """Lightweight authenticated HTTP JSON bridge so Batu instances can talk across PCs."""

    def __init__(
        self,
        on_command: Callable[[str], str],
        get_status: Callable[[], dict[str, Any]],
        bind_host: str = "127.0.0.1",
        port: int = 8765,
        token: str = "",
        logger: Optional[logging.Logger] = None,
    ) -> None:
        if bind_host not in ("127.0.0.1", "localhost", "::1") and not token:
            raise ValueError("Refusing non-loopback PeerBridgeServer without BATU_PEER_TOKEN.")
        self._on_command = on_command
        self._get_status = get_status
        self._bind_host = bind_host
        self._req_port = int(port)
        self._token = token
        self._log = logger or logging.getLogger(__name__)
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.port: int = self._req_port

    def start(self) -> int:
        if self._server is not None:
            return self.port
        srv_ref = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                srv_ref._log.debug("peer: " + format, *args)

            def _send_json(self, code: int, payload: Mapping[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _authorized(self) -> bool:
                origin = self.headers.get("Origin")
                if origin:
                    return False
                if not srv_ref._token:
                    return srv_ref._bind_host in ("127.0.0.1", "localhost", "::1")
                supplied = self.headers.get("X-Batu-Token", "")
                return hmac.compare_digest(supplied.encode("utf-8"), srv_ref._token.encode("utf-8"))

            def do_GET(self) -> None:
                if not self._authorized():
                    self._send_json(403, {"ok": False, "error": "Forbidden"})
                    return
                if self.path == "/api/ping":
                    info = srv_ref._get_status()
                    info.update({"ok": True, "os": platform.system(), "host": platform.node()})
                    self._send_json(200, info)
                    return
                self._send_json(404, {"ok": False, "error": "Not found"})

            def do_POST(self) -> None:
                ctype = self.headers.get("Content-Type", "")
                if not self._authorized() or not ctype.startswith("application/json"):
                    self._send_json(403, {"ok": False, "error": "Forbidden"})
                    return
                if self.path != "/api/command":
                    self._send_json(404, {"ok": False, "error": "Not found"})
                    return
                try:
                    n = min(16384, max(0, int(self.headers.get("Content-Length", "0"))))
                    raw_body = self.rfile.read(n).decode("utf-8", errors="replace")
                    data = json.loads(raw_body or "{}")
                    cmd_text = str(data.get("text", "")).strip()
                except Exception:
                    self._send_json(400, {"ok": False, "error": "Invalid JSON"})
                    return
                if not cmd_text:
                    self._send_json(400, {"ok": False, "error": "Empty command"})
                    return
                reply = srv_ref._on_command(cmd_text)
                self._send_json(200, {"ok": True, "reply": reply})

        self._server = ThreadingHTTPServer((self._bind_host, self._req_port), _Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, name="batu-peer", daemon=True)
        self._thread.start()
        return self.port

    def stop(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None


class PeerClient:
    """Send authenticated commands cleanly to peer Batu nodes configured in config.yaml."""

    def __init__(self, peers: Mapping[str, str], token: str = "", timeout_s: float = 5.0) -> None:
        self._peers = {k.lower().strip(): v.rstrip("/") for k, v in peers.items() if v.strip()}
        self._token = token
        self._timeout = float(timeout_s)

    def send_command(self, peer_name: str, command_text: str) -> tuple[bool, str]:
        key = peer_name.lower().strip()
        base = self._peers.get(key)
        if base is None:
            return (False, f"Unknown peer '{peer_name}'. Configured peers: {', '.join(sorted(self._peers)) or 'none'}.")
        parsed = urlparse(base)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return (False, f"Invalid peer URL for '{peer_name}'.")
        payload = json.dumps({"text": command_text}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._token:
            headers["X-Batu-Token"] = self._token
        req = urllib.request.Request(f"{base}/api/command", data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            return (bool(data.get("ok", True)), f"[{peer_name}] {data.get('reply', 'Done.')}")
        except Exception as exc:
            return (False, f"Peer '{peer_name}' unreachable: {exc}")
