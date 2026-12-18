"""Unified registration helper wiring all Batu hands-free PC tools."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..config import BatuConfig
from ..core.memory import MemoryStore
from ..core.registry import RiskTier, ToolRegistry, ToolResult
from ..core.routines import RoutineManager
from ..stt.autocorrect import AutocorrectPipeline
from .apps_web import AppsWebToolkit, register_app_web_tools
from .dictation import ClipboardTyper, register_dictation_tools
from .filesystem import FilesystemNavigator, register_filesystem_tools
from .screen_inspect import ScreenInspector, ScreenSnapshot, UIElement
from .skydive_tools import register_skydive_tools
from .system_cli import SystemCLIToolkit, register_system_cli_tools


@dataclass
class ToolSuite:
    typer: ClipboardTyper
    apps_web: AppsWebToolkit
    navigator: FilesystemNavigator
    system_cli: SystemCLIToolkit
    inspector: ScreenInspector
    routines: RoutineManager


def register_all_tools(
    registry: ToolRegistry,
    cfg: BatuConfig,
    memory: Optional[MemoryStore] = None,
    autocorrect: Optional[AutocorrectPipeline] = None,
    typer: Optional[ClipboardTyper] = None,
    apps_web: Optional[AppsWebToolkit] = None,
    navigator: Optional[FilesystemNavigator] = None,
    system_cli: Optional[SystemCLIToolkit] = None,
    inspector: Optional[ScreenInspector] = None,
    routines: Optional[RoutineManager] = None,
    on_overlay: Optional[Any] = None,
    dry_run_getter: Optional[Any] = None,
) -> ToolSuite:
    """Instantiate and register dictation, apps/web, filesystem, screen, routines & CLI tools."""
    typer_obj = typer or ClipboardTyper()
    apps_obj = apps_web or AppsWebToolkit(cfg.app_aliases)
    nav_obj = navigator or FilesystemNavigator(
        memory=memory,
        index_roots=cfg.filesystem.index_roots,
        max_index_files=cfg.filesystem.max_index_files,
    )
    cli_obj = system_cli or SystemCLIToolkit(
        nav_obj,
        memory=memory,
        screenshots_dir=cfg.paths.screenshots_dir,
    )
    ins_obj = inspector or ScreenInspector()
    rt_obj = routines or RoutineManager(memory=memory)

    register_dictation_tools(registry, typer_obj)
    register_app_web_tools(registry, apps_obj)
    register_filesystem_tools(registry, nav_obj)
    register_system_cli_tools(registry, cli_obj)
    register_skydive_tools(
        registry,
        ins_obj,
        rt_obj,
        on_overlay=on_overlay,
        dry_run_getter=dry_run_getter,
    )

    def _learn(args: dict[str, object]) -> ToolResult:
        wrong = str(args.get("wrong", "")).strip()
        right = str(args.get("right", "")).strip()
        if not wrong or not right:
            return ToolResult(False, "Usage: replace <wrong> with <right>")
        if autocorrect is not None:
            autocorrect.teach(wrong, right)
        elif memory is not None:
            memory.add_correction(wrong, right)
        return ToolResult(True, f"Learned replacement: '{wrong}' -> '{right}'.")

    registry.register(
        "learn_correction",
        "Save personal word/phrase autocorrect mapping in SQLite",
        RiskTier.SAFE,
        _learn,
        arg_keys=("wrong", "right"),
    )
    return ToolSuite(
        typer=typer_obj,
        apps_web=apps_obj,
        navigator=nav_obj,
        system_cli=cli_obj,
        inspector=ins_obj,
        routines=rt_obj,
    )
