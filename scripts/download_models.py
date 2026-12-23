#!/usr/bin/env python3
"""One-time offline model setup for Batu (saves everything under ./models/, zero PyTorch)."""
from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = ROOT / "models"

WHISPER_REPOS: dict[str, tuple[str, str, int]] = {
    "tiny.en": ("Systran/faster-whisper-tiny.en", "tiny.en INT8", 40),
    "base.en": ("Systran/faster-whisper-base.en", "base.en INT8", 75),
    "small.en": ("Systran/faster-whisper-small.en", "small.en INT8 (higher English accuracy)", 244),
    "small": ("Systran/faster-whisper-small", "small INT8 (multilingual EN+HI)", 244),
}

SILERO_ONNX_URL = (
    "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
)

WAKEWORD_ONNX_URLS: dict[str, str] = {
    "melspectrogram.onnx": (
        "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/melspectrogram.onnx"
    ),
    "embedding_model.onnx": (
        "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/embedding_model.onnx"
    ),
    "hey_jarvis_v0.1.onnx": (
        "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/hey_jarvis_v0.1.onnx"
    ),
}


def plan_downloads(models_dir: Path, stt_models: Iterable[str]) -> list[dict[str, str]]:
    """Build deterministic download plan showing targets and approximate disk footprint."""
    plan: list[dict[str, str]] = []
    for name in stt_models:
        if name not in WHISPER_REPOS:
            raise ValueError(f"Unsupported STT model '{name}'. Choose from: {', '.join(WHISPER_REPOS)}")
        repo, desc, mb = WHISPER_REPOS[name]
        dest = models_dir / name
        plan.append({
            "kind": "whisper",
            "name": name,
            "source": repo,
            "dest": str(dest),
            "approx_mb": str(mb),
            "status": "present" if (dest / "model.bin").is_file() else "download",
            "desc": desc,
        })
    silero_dest = models_dir / "silero_vad.onnx"
    plan.append({
        "kind": "vad",
        "name": "silero_vad.onnx",
        "source": SILERO_ONNX_URL,
        "dest": str(silero_dest),
        "approx_mb": "2",
        "status": "present" if silero_dest.is_file() else "download",
        "desc": "Silero VAD ONNX (~2 MB)",
    })
    ww_dir = models_dir / "wakeword"
    for fname, url in WAKEWORD_ONNX_URLS.items():
        fpath = ww_dir / fname
        plan.append({
            "kind": "wakeword",
            "name": fname,
            "source": url,
            "dest": str(fpath),
            "approx_mb": "4",
            "status": "present" if fpath.is_file() else "download",
            "desc": "openWakeWord ONNX feature/model",
        })
    return plan


def _find_bundled_silero() -> Path | None:
    """Reuse Silero ONNX bundled with faster-whisper when installed to avoid extra downloads."""
    spec = importlib.util.find_spec("faster_whisper")
    if spec is None or not spec.origin:
        return None
    assets = Path(spec.origin).resolve().parent / "assets"
    for cand in ("silero_vad_v6.onnx", "silero_vad.onnx"):
        p = assets / cand
        if p.is_file():
            return p
    return None


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "batu-offline-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)


def download_all(models_dir: Path, stt_models: list[str], force: bool = False, dry_run: bool = False) -> int:
    """Execute or preview model downloads into local ./models/ directory."""
    models_dir.mkdir(parents=True, exist_ok=True)
    plan = plan_downloads(models_dir, stt_models)
    total_mb = sum(int(item["approx_mb"]) for item in plan)
    print(f"Target directory: {models_dir}")
    print(f"Estimated total storage: ~{total_mb} MB (target < 250 MB)")
    for item in plan:
        flag = "SKIP" if (item["status"] == "present" and not force) else "FETCH"
        print(f"  [{flag}] {item['name']:<22} -> {item['dest']} (~{item['approx_mb']} MB)")

    if dry_run:
        return 0

    for item in plan:
        dest = Path(item["dest"])
        if dest.exists() and not force and (item["kind"] != "whisper" or (dest / "model.bin").is_file()):
            continue
        if item["kind"] == "whisper":
            try:
                from huggingface_hub import snapshot_download
            except ImportError as exc:
                print("Missing huggingface-hub. Run: pip install huggingface-hub", file=sys.stderr)
                raise SystemExit(2) from exc
            print(f"Downloading {item['source']} -> {dest}...")
            snapshot_download(repo_id=item["source"], local_dir=str(dest))
        elif item["kind"] == "vad":
            bundled = _find_bundled_silero()
            if bundled is not None and not force:
                print(f"Copying bundled Silero ONNX {bundled.name} -> {dest}...")
                shutil.copy2(bundled, dest)
            else:
                print(f"Downloading {item['name']} -> {dest}...")
                _download_file(item["source"], dest)
        elif item["kind"] == "wakeword":
            print(f"Downloading {item['name']} -> {dest}...")
            _download_file(item["source"], dest)
    print("All models ready for 100% offline execution (`local_files_only=True`).")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="One-time offline model downloader for Batu.")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR,
                        help="Destination folder (default: ./models)")
    parser.add_argument("--models", default="tiny.en,base.en",
                        help="Comma-separated Whisper INT8 models (tiny.en,base.en)")
    parser.add_argument("--force", action="store_true", help="Re-download existing models")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without downloading")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    chosen = [m.strip() for m in args.models.split(",") if m.strip()]
    return download_all(args.models_dir.resolve(), chosen, force=args.force, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
