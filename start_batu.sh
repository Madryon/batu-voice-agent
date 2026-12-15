#!/usr/bin/env bash
# Batu Voice Agent — Created by Ankit (@Madryon). All Rights Reserved.
# Notice: Please take permission from Ankit before modifying or redistributing this repository.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export BATU_HOME="$SCRIPT_DIR"
export PYTHONPATH="$SCRIPT_DIR/src"

OS_TAG="$(uname -s | tr '[:upper:]' '[:lower:]')"
LOCAL_VENV="$HOME/.batu_runtime/${OS_TAG}"

if [ -x "$SCRIPT_DIR/.venv-${OS_TAG}/bin/python" ]; then
    PY="$SCRIPT_DIR/.venv-${OS_TAG}/bin/python"
elif [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
    PY="$SCRIPT_DIR/.venv/bin/python"
elif [ -x "$LOCAL_VENV/bin/python" ]; then
    PY="$LOCAL_VENV/bin/python"
else
    echo "[Batu USB] First-time ${OS_TAG} setup into $LOCAL_VENV (data & models stay on USB drive)..."
    mkdir -p "$HOME/.batu_runtime"
    if command -v uv >/dev/null 2>&1; then
        uv venv "$LOCAL_VENV"
        uv pip install --python "$LOCAL_VENV/bin/python" -r "$SCRIPT_DIR/requirements.txt"
    else
        python3 -m venv "$LOCAL_VENV"
        "$LOCAL_VENV/bin/python" -m pip install -r "$SCRIPT_DIR/requirements.txt"
    fi
    PY="$LOCAL_VENV/bin/python"
fi

cd "$SCRIPT_DIR"
exec "$PY" -m batu.main "$@"
