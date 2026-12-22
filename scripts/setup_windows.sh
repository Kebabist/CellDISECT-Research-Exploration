#!/usr/bin/env bash
# Project-local environment setup on Windows (run from Git Bash). No admin, no system Python change.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
export CONDA_PKGS_DIRS="$ROOT/tools/conda-pkgs"
export PIP_CACHE_DIR="$ROOT/tools/pip-cache"
export TMP="$ROOT/tmp"
export TEMP="$(cygpath -w "$ROOT/tmp")"
export TMPDIR="$ROOT/tmp"
mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$TMP" "$ROOT/tools/envs"

CONDA="$ROOT/tools/miniconda3/Scripts/conda.exe"
ENVP="$ROOT/tools/envs/celldisect"
PY="$ENVP/python.exe"

echo "== conda create (python 3.10) =="
"$CONDA" create -y -p "$ENVP" --override-channels -c conda-forge python=3.10 pip setuptools=80
echo "conda_create_exit=$?"
if [ ! -x "$PY" ]; then echo "NO_ENV_PYTHON"; echo "SETUP_FAILED"; exit 1; fi
"$PY" --version

echo "== torch 2.1.2 + cu121 =="
"$PY" -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
echo "torch_install_exit=$?"

echo "== celldisect 0.1.7 =="
"$PY" -m pip install "celldisect==0.1.7"
echo "celldisect_install_exit=$?"

echo "== notebook + test tools =="
# celldisect 0.1.7 pins typing_extensions < 4.6; IPython >= 8.23 needs typing_extensions.TypeAliasType,
# so pin IPython 8.12.3 and ipykernel 6.25.0 (compatible with typing_extensions 4.5.0).
"$PY" -m pip install jupyter ipykernel==6.25.0 ipython==8.12.3 nbconvert nbformat pytest
echo "extras_install_exit=$?"

# scvi-tools 0.20.3 (via lightning_fabric) imports pkg_resources; setuptools >= 81 removed it.
echo "== setuptools < 81 (pkg_resources for scvi-tools 0.20.3) =="
"$PY" -m pip install "setuptools<81"
echo "setuptools_install_exit=$?"

echo "== freeze =="
"$PY" -m pip freeze > "$ROOT/tools/pip-freeze.txt"
echo "freeze_lines=$(wc -l < "$ROOT/tools/pip-freeze.txt")"
echo "SETUP_DONE"
