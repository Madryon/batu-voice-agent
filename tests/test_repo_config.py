"""Commit 1 tests: repository config, lightweight dependencies, gitignore, and downloader."""
from __future__ import annotations

from pathlib import Path

from batu.config import REPO_ROOT, load_config, resolve_runtime_profile
from scripts.download_models import main as download_main, plan_downloads


def test_config_yaml_loads_offline_and_thermal_caps() -> None:
    cfg = load_config(REPO_ROOT / "config.yaml")
    assert cfg.stt.local_files_only is True
    assert cfg.stt.compute_type == "int8"
    assert cfg.stt.default_model == "base.en"
    assert cfg.stt.eco_model == "tiny.en"
    assert cfg.stt.auto_unload_s == 150
    assert cfg.stt.eco_auto_unload_s == 90
    assert cfg.hardware.cpu_threads == 2
    assert cfg.hardware.num_workers == 1
    assert cfg.hardware.onnx_intra_op_threads == 2
    assert cfg.audio.preroll_ms >= 400
    assert cfg.vad.threshold == 0.30
    assert cfg.vad.whisper_threshold == 0.22


def test_eco_mode_selection_from_ram_budget() -> None:
    cfg = load_config(REPO_ROOT / "config.yaml")
    low = resolve_runtime_profile(cfg, available_ram_gb=1.4)
    assert low.eco_mode is True
    assert low.stt_model_name == "tiny.en"
    assert low.stt_auto_unload_s == 90

    high = resolve_runtime_profile(cfg, available_ram_gb=3.5)
    assert high.eco_mode is False
    assert high.stt_model_name == "base.en"
    assert high.stt_auto_unload_s == 150


def test_requirements_has_no_heavy_ml_bloat() -> None:
    req = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    active_lines = [ln.strip() for ln in req.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    joined = "\n".join(active_lines)
    for forbidden in ("torch", "torchaudio", "tensorflow", "tflite"):
        assert forbidden not in joined


def test_gitignore_blocks_models_venv_pycache_and_db() -> None:
    gi = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for entry in ("models/", ".venv/", "__pycache__/", "*.db"):
        assert entry in gi


def test_download_models_dry_run_under_250mb(tmp_path: Path) -> None:
    plan = plan_downloads(tmp_path, ["tiny.en", "base.en"])
    assert any(item["name"] == "silero_vad.onnx" for item in plan)
    assert any(item["name"] == "hey_jarvis_v0.1.onnx" for item in plan)
    total_mb = sum(int(item["approx_mb"]) for item in plan)
    assert total_mb < 250
    rc = download_main(["--models-dir", str(tmp_path), "--models", "tiny.en", "--dry-run"])
    assert rc == 0


def test_ownership_license_notice_and_codeowners_present() -> None:
    import batu

    assert "Ankit" in batu.__author__
    assert "Ankit" in (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "permission" in (REPO_ROOT / "LICENSE").read_text(encoding="utf-8").lower()
    assert "Ankit" in (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "@Madryon" in (REPO_ROOT / ".github" / "CODEOWNERS").read_text(encoding="utf-8")
    assert (REPO_ROOT / "CONTRIBUTING.md").is_file()
    assert (REPO_ROOT / "SECURITY.md").is_file()
    assert (REPO_ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md").is_file()
