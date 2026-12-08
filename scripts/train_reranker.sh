#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

model=${1:?Usage: scripts/train_reranker.sh MODEL [training options]}
shift
python_bin="${PYTHON:-python3}"
gpus="${GPUS:-2}"
export TOKENIZERS_PARALLELISM=false

args=(--output "${RUN_DIR:-runs/$model}" --device cuda --epochs 10 --max-length 512)
case "$model" in
  mmarco-minilm) ;;
  bge-reranker-v2-m3)
    args+=(--init-from BAAI/bge-reranker-v2-m3 --batch-size 8 --gradient-accumulation-steps 2 --val-batch-size 8)
    ;;
  *)
    echo "Unknown reranker $model. Choose mmarco-minilm or bge-reranker-v2-m3." >&2
    exit 2
    ;;
esac
args+=("$@")

if [[ "$gpus" == 1 ]]; then
  visible_devices="${CUDA_VISIBLE_DEVICES-0}"
  export CUDA_VISIBLE_DEVICES="${visible_devices%%,*}"
  exec "$python_bin" -m reranking.train "${args[@]}"
fi
exec "$python_bin" -m torch.distributed.run --standalone --local-addr=127.0.0.1 \
  --nproc-per-node="$gpus" --module reranking.train "${args[@]}"
