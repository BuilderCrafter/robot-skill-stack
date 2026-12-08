#!/usr/bin/env bash
# Install only in the dedicated desktop interpreter, outside Isaac and its .deps.
set -euo pipefail
cd "$(dirname "$0")/.."
python="${SHOWCASE_PYTHON:-python3.11}"
if [[ -z "${SHOWCASE_PYTHON:-}" ]] && ! command -v python3.11 >/dev/null && command -v uv >/dev/null; then
    python="$(uv python find 3.11)"
fi
"$python" -c 'import sys; assert sys.version_info[:2] == (3, 11), "Use desktop Python 3.11"'
"$python" -m venv .venv/showcase
.venv/showcase/bin/python -m pip install -r requirements-showcase.txt
.venv/showcase/bin/python -c 'import cv2, numpy, open3d; print("Showcase ready:", cv2.__version__, numpy.__version__, open3d.__version__)'
