#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

model=${1:?Usage: scripts/train.sh MODEL [training options]}
shift
python_bin="${PYTHON:-python3}"
gpus="${GPUS:-2}"
export TOKENIZERS_PARALLELISM=false
args=("$model" --output "${RUN_DIR:-runs/$model}" "$@")
if [[ "$gpus" == 1 ]]; then
  exec "$python_bin" -m retrieval.train "${args[@]}"
fi
exec "$python_bin" -m torch.distributed.run --standalone --local-addr=127.0.0.1 \
  --nproc-per-node="$gpus" --module retrieval.train "${args[@]}"
