#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python_bin="${PYTHON:-python3}"
wheel="${CUDA_WHEEL:-cu132}"
case "$wheel" in
  cu132|cpu)
    torch_version=2.15.0
    vision_version=0.29.2
    ;;
  cu126)
    torch_version=2.14.1
    vision_version=0.29.1
    ;;
  *)
    echo "CUDA_WHEEL must be cu132, cu126, or cpu" >&2
    exit 2
    ;;
esac

suffix="+$wheel"
if [[ "$wheel" == cpu && "$(uname -s)" == Darwin ]]; then
  suffix=""
fi
packages=("torch==$torch_version$suffix")
# Transformers imports torchvision if the active environment already has it.
if "$python_bin" -m pip show torchvision >/dev/null 2>&1; then
  packages+=("torchvision==$vision_version$suffix")
fi

if [[ -n "$suffix" ]]; then
  "$python_bin" -m pip install "${packages[@]}" --index-url "https://download.pytorch.org/whl/$wheel"
else
  "$python_bin" -m pip install "${packages[@]}"
fi
"$python_bin" -m pip install -r requirements.txt
"$python_bin" -c 'from retrieval.models import DenseEncoder; import wandb'
