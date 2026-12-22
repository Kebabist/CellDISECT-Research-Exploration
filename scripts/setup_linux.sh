#!/usr/bin/env bash
# Setup script for the Linux GPU machine. Run from the repository root: bash scripts/setup_linux.sh
# Needs: NVIDIA driver with CUDA 12 support, Miniconda3/Anaconda (conda on PATH), ~14 GB free disk.
set -euo pipefail
ENV_NAME="${ENV_NAME:-celldisect}"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found. Install Miniconda3 first: https://docs.anaconda.com/miniconda/"
  exit 1
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "== env $ENV_NAME already exists; reuse it =="
else
  echo "== create env: $ENV_NAME (python 3.10, conda-forge) =="
  conda create -y -n "$ENV_NAME" --override-channels -c conda-forge python=3.10 pip "setuptools<81"
fi
conda activate "$ENV_NAME"

echo "== torch 2.1.2 + CUDA 12.1 wheels =="
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121

echo "== python packages (locked; includes jax 0.4.23 on CPU) =="
if [ -f requirements-lock.txt ]; then
  python -m pip install -r requirements-lock.txt
else
  # typing_extensions < 4.6 (celldisect pin) requires IPython 8.12.3 / ipykernel 6.25.0
  python -m pip install "celldisect==0.1.7" jupyter "ipykernel==6.25.0" "ipython==8.12.3" nbconvert nbformat pytest
fi

# JAX stays on CPU. CellDISECT imports optax only for type hints and runs no JAX compute.
# Do NOT run: pip install -U "jax[cuda12_pip]==0.4.23"
# That command has two bugs:
#   1. pip reads the extra name as "cuda12-pip"; jax 0.4.23 defines "cuda12_pip".
#   2. -U upgrades numpy to 2.x and scipy to 1.15, and installs cuDNN 9 with a jaxlib built for cuDNN 8.9.
#      This breaks the pinned environment (numpy 1.26.4, scipy 1.12.0, anndata 0.10.8).
echo "== JAX: CPU only (no CUDA JAX) =="

echo "== verify environment =="
python tools/verify_env.py

echo "== next steps =="
echo "1. Download data:  python src/download_data.py --data-dir data"
echo "2. Inspect data:   python src/data_inspection.py --data-dir data"
echo "3. Tests:          python -m pytest tests -q"
echo "4. Notebook runs and analysis: see docs/reproducibility.md"
