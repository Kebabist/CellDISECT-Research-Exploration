#!/usr/bin/env bash
# Setup script for the Linux GPU machine. Run from the repository root: bash scripts/setup_linux.sh
# Needs: NVIDIA driver with CUDA 12 support, Miniconda3/Anaconda (conda on PATH), ~10 GB free disk.
set -euo pipefail
ENV_NAME="${ENV_NAME:-celldisect}"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found. Install Miniconda3 first: https://docs.anaconda.com/miniconda/"
  exit 1
fi

echo "== create env: $ENV_NAME (python 3.10, conda-forge) =="
conda create -y -n "$ENV_NAME" --override-channels -c conda-forge python=3.10 pip "setuptools<81"

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

echo "== torch 2.1.2 + CUDA 12.1 wheels =="
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121

echo "== python packages (locked) =="
if [ -f requirements-lock.txt ]; then
  python -m pip install -r requirements-lock.txt
else
  # typing_extensions < 4.6 (celldisect pin) requires IPython 8.12.3 / ipykernel 6.25.0
  python -m pip install "celldisect==0.1.7" jupyter "ipykernel==6.25.0" "ipython==8.12.3" nbconvert nbformat pytest
fi

echo "== CUDA JAX for CellDISECT optimization steps (optional, falls back to CPU) =="
python -m pip install -U "jax[cuda12_pip]==0.4.23" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html || \
  echo "JAX CUDA install failed. CellDISECT still runs; JAX will use CPU."

echo "== verify environment =="
python tools/verify_env.py

echo "== next steps =="
echo "1. Download data:  python src/download_data.py --data-dir data"
echo "2. Inspect data:   python src/data_inspection.py --data-dir data"
echo "3. Smoke test:     see README.md (Phase 4)"
