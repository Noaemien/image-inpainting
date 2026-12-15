#!/usr/bin/env bash
# ---------------------------------------------------------------------------
#  macOS / Linux setup for the inpainting hackathon starter kit.
#    bash setup_env.sh
#
#  - If conda (Anaconda / Miniconda / Miniforge) is installed, it creates the
#    conda environment "hackathon" from environment.yml.
#  - Otherwise it creates a local Python environment in .venv from requirements.txt.
#  Then it registers the Jupyter kernel and runs check_setup.py.
#  Force the .venv route even if conda exists:  USE_VENV=1 bash setup_env.sh
# ---------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")"

if command -v conda >/dev/null 2>&1 && [ "${USE_VENV:-0}" != "1" ]; then
    echo "=== Using conda: environment \"hackathon\" ==="
    if conda env list | grep -q "^hackathon "; then
        conda env update -n hackathon -f environment.yml --prune
    else
        conda env create -f environment.yml
    fi
    conda run -n hackathon python -m ipykernel install --user --name hackathon \
        --display-name "Python (hackathon)"
    conda run -n hackathon python check_setup.py
    echo
    echo "Done. Every time you work on the project, first run:  conda activate hackathon"
    echo "Then start Jupyter with:                               jupyter lab"
else
    PY=""
    for c in python3.11 python3.12 python3.10 python3 python; do
        if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
    done
    if [ -z "$PY" ]; then
        echo "[ERROR] Neither conda nor Python was found."
        echo "Install Miniforge (https://github.com/conda-forge/miniforge) or Python 3.11, then run this again."
        exit 1
    fi
    echo "=== Creating a local environment in .venv with $PY ($($PY --version)) ==="
    [ -d .venv ] || "$PY" -m venv .venv
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python -m ipykernel install --user --name hackathon --display-name "Python (hackathon)"
    .venv/bin/python check_setup.py
    echo
    echo "Done. Every time you work on the project, first run:  source .venv/bin/activate"
    echo "Then start Jupyter with:                               jupyter lab"
fi
