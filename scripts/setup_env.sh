#!/usr/bin/env bash
# Create the isolated environment and download pose models.
# Usage: scripts/setup_env.sh [--lock]   (--lock installs the exact transitive lock)
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python3}
"$PY" -c 'import sys; assert sys.version_info >= (3, 10), "Python >= 3.10 required"'
command -v ffprobe >/dev/null || echo "WARNING: ffprobe not found (apt install ffmpeg); VFR timing and rotation will be less reliable"

[ -d .venv ] || "$PY" -m venv .venv
# Ignore user/global pip config (e.g. unreachable extra indexes) for reproducibility.
export PIP_CONFIG_FILE=/dev/null
.venv/bin/python -m pip install --upgrade pip
if [ "${1:-}" = "--lock" ]; then
    .venv/bin/pip install -r requirements.lock
else
    .venv/bin/pip install -r requirements.txt
fi
scripts/download_models.sh
echo "Done. Activate with: source .venv/bin/activate"
