"""Lightweight stdio MCP server CLI for Batu (`python -m batu.mcp_server`)."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from .config import load_config
from .core import AgentState, MCPBridgeServer, MemoryStore, SafetyGate, StateMachine, ToolRegistry
from .router import CommandRouter
from .tools import register_all_tools


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="batu-mcp", description="Batu lightweight stdio MCP server.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    mem = MemoryStore(cfg.paths.db_path)
    reg = ToolRegistry(memory=mem)
    sm = StateMachine(initial_state=AgentState.COMMAND)
    suite = register_all_tools(reg, cfg, memory=mem)
    router = CommandRouter()

    def _run_cmd(cmd: str) -> str:
        routed = router.route(cmd)
        if routed.kind != "steps":
            return routed.reply or f"Cannot safely execute '{cmd}' over MCP."
        outs: list[str] = []
        for step in routed.steps:
            if step.tool in ("system_power", "raw_cli"):
                return "Blocked destructive power/CLI command over MCP."
            res = reg.execute_or_gate(step.tool, step.args, sm)
            outs.append(res.message)
        return " | ".join(outs)

    srv = MCPBridgeServer(
        registry=reg,
        state_machine=sm,
        safety_gate=SafetyGate(),
        inspect_screen_fn=lambda: suite.inspector.inspect().to_compact_text(max_items=15),
        command_fn=_run_cmd,
    )
    try:
        return srv.serve_streams()
    finally:
        mem.close()


if __name__ == "__main__":
    raise SystemExit(main())
