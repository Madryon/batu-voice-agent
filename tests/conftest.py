"""Ensure both repo root and src/ are importable during pytest runs."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
for entry in (str(SRC_DIR), str(ROOT_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)
