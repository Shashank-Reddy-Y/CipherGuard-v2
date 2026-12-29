#!/usr/bin/env bash
# One-time setup on an Apple-silicon Mac: creates .venv/ with the project pins plus MLX and Jupyter.
# Usage (from the repository folder): bash scripts/setup_mac.sh
set -euo pipefail
cd "$(dirname "$0")/.."
[ "$(uname -m)" = "arm64" ] || { echo "Needs an Apple-silicon Mac"; exit 1; }
PY="${PYTHON:-python3.11}"
command -v "$PY" >/dev/null || { echo "Python 3.11 not found: brew install python@3.11"; exit 1; }
"$PY" -m venv .venv
# Same pins as the other runs, without the PII section and with the macOS build of torch.
sed -n '/Stage 1b/q;p' requirements.txt | sed 's/+cpu//' > .venv/req_mac.txt
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/pip install -r .venv/req_mac.txt
.venv/bin/pip install -e .
.venv/bin/pip install agentdojo==0.1.35 mlx==0.29.3 mlx-lm==0.29.1 jupyterlab -c .venv/req_mac.txt
echo
echo "Setup done. Start the notebook with:"
echo "  caffeinate -i .venv/bin/jupyter lab notebooks/mac_agentdojo_live_phase12.ipynb"
