#!/usr/bin/env bash
# Create the Python 3.11 environment used for the reported results (WSL2 Ubuntu 24.04 / any Linux).
# Usage: bash tools/setup_wsl.sh [venv_dir]
set -euo pipefail
VENV="${1:-$HOME/dl-venv}"
HERE="$(cd "$(dirname "$0")" && pwd)"
export DEBIAN_FRONTEND=noninteractive
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  apt-get update -qq && apt-get install -y -qq python3-pip python3-venv libsndfile1 >/dev/null
  python3 -m pip install --user --break-system-packages -q uv
fi
uv python install 3.11
[ -x "$VENV/bin/python" ] || uv venv --python 3.11 "$VENV"
uv pip install --python "$VENV/bin/python" torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124
uv pip install --python "$VENV/bin/python" -r "$HERE/../requirements.txt"
"$VENV/bin/python" -m ipykernel install --user --name python3 --display-name "Python 3 (dl-venv)"
"$VENV/bin/python" -c "import torch,numpy,datasets,librosa;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'numpy',numpy.__version__)"
