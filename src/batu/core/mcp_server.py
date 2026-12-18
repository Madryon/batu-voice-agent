"""Zero-dependency stdio MCP server exposing safe Batu capabilities to external agent IDEs.

Adapted from audited walidboulanouar/freefall (mcp/__init__.py & safety/egress.py, MIT).
Enforces Freefall SafetyGate & non-escalation policy: MCP callers cannot run blocked shell
commands, initiate OS shutdown/restart, or view secrets/passwords.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, TextIO

from .redact import redact
from .registry import RiskTier, ToolRegistry
from .safety_gate import SafetyGate
from .state_machine import AgentState, StateMachine

_MCP_DENIED_TOOLS = frozenset({"system_power", "raw_cli"})


@dataclass
class MCPBridgeServer:
    """JSON-RPC 2.0 stdio MCP server backed by Batu ToolRegistry & SafetyGate."""

    registry: ToolRegistry
    state_machine: StateMachine
    safety_gate: SafetyGate
    inspect_screen_fn: Callable[[], str]
    command_fn: Optional[Callable[[str], str]] = None

    def tool_definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "batu_status",
                "description": "Report Batu state, safety gate status, and active mode.",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "batu_list_tools",
                "description": "List registered Batu desktop/browser tools and risk tiers.",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "batu_inspect_screen",
                "description": "Inspect active foreground window controls (password fields redacted).",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "batu_run_command",
                "description": "Execute a safe non-destructive Batu voice/text command.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        ]

    def call_tool(self, name: str, args: Mapping[str, Any]) -> dict[str, Any]:
        if name == "batu_status":
            payload = {
                "state": self.state_machine.state.value,
                "tools_count": len(self.registry.list_tools()),
                "safe_policy": "non-destructive MCP policy active",
            }
            return {"content": [{"type": "text", "text": json.dumps(payload)}], "isError": False}

        if name == "batu_list_tools":
            rows = [{"name": t.name, "risk": t.risk_tier.name, "description": t.description} for t in self.registry.list_tools()]
            return {"content": [{"type": "text", "text": json.dumps(rows)}], "isError": False}

        if name == "batu_inspect_screen":
            txt = redact(self.inspect_screen_fn())
            return {"content": [{"type": "text", "text": txt}], "isError": False}

        if name == "batu_run_command":
            cmd = str(args.get("command", "")).strip()
            if not cmd:
                return {"content": [{"type": "text", "text": "Empty command."}], "isError": True}
            verdict = self.safety_gate.check_shell_command(cmd)
            if verdict.denied:
                return {"content": [{"type": "text", "text": verdict.reason}], "isError": True}
            verdict_act = self.safety_gate.check_target_action("mcp_command", target_name=cmd, text=cmd)
            if verdict_act.needs_confirm:
                return {
                    "content": [{"type": "text", "text": f"Refused over MCP: {verdict_act.reason}"}],
                    "isError": True,
                }
            if any(tok in cmd.lower() for tok in ("shut down", "shutdown", "restart pc", "reboot", "run command")):
                return {
                    "content": [{"type": "text", "text": "MCP callers cannot trigger power shutdown or raw CLI."}],
                    "isError": True,
                }
            if self.command_fn is not None:
                out = redact(self.command_fn(cmd))
                return {"content": [{"type": "text", "text": out}], "isError": False}
            return {"content": [{"type": "text", "text": "No command runner wired."}], "isError": True}

        return {"content": [{"type": "text", "text": f"Unknown tool: {name}"}], "isError": True}

    def handle_request(self, req: Mapping[str, Any]) -> Optional[dict[str, Any]]:
        method = str(req.get("method", ""))
        req_id = req.get("id")
        params = req.get("params") if isinstance(req.get("params"), Mapping) else {}

        if method == "notifications/initialized":
            return None
        if method == "initialize":
            res = {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "batu-mcp", "version": "2.1.0"},
            }
            return {"jsonrpc": "2.0", "id": req_id, "result": res}
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.tool_definitions()}}
        if method == "tools/call":
            tname = str(params.get("name", ""))
            targs = params.get("arguments") if isinstance(params.get("arguments"), Mapping) else {}
            res = self.call_tool(tname, targs)
            return {"jsonrpc": "2.0", "id": req_id, "result": res}
        if req_id is None:
            return None
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

    def serve_streams(self, infile: TextIO = sys.stdin, outfile: TextIO = sys.stdout) -> int:
        for line in infile:
            raw = line.strip()
            if not raw:
                continue
            try:
                req = json.loads(raw)
                if not isinstance(req, dict):
                    raise ValueError("Request must be JSON object")
                resp = self.handle_request(req)
            except Exception as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": redact(str(exc))}}
            if resp is not None:
                outfile.write(json.dumps(resp, ensure_ascii=False) + "\n")
                outfile.flush()
        return 0
