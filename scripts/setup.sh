#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

venv_dir="${VENV_DIR:-.venv}"
"${PYTHON:-python3.12}" -m venv "$venv_dir"
venv_python="$venv_dir/bin/python"
case "${CUDA_WHEEL:-cu132}" in
  cu132)
    "$venv_python" -m pip install 'torch==2.15.0+cu132' --index-url https://download.pytorch.org/whl/cu132
    ;;
  cu126)
    "$venv_python" -m pip install 'torch==2.14.1+cu126' --index-url https://download.pytorch.org/whl/cu126
    ;;
  cpu)
    if [[ "$(uname -s)" == Darwin ]]; then
      "$venv_python" -m pip install 'torch==2.15.0'
    else
      "$venv_python" -m pip install 'torch==2.15.0+cpu' --index-url https://download.pytorch.org/whl/cpu
    fi
    ;;
  *)
    echo "CUDA_WHEEL must be cu132, cu126, or cpu" >&2
    exit 2
    ;;
esac
"$venv_python" -m pip install -r requirements.txt
"$venv_python" -m pip check
