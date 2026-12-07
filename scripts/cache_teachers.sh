#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

teacher="${1:-all}"
if [[ $# -gt 0 ]]; then shift; fi
case "$teacher" in
  all) models=(me5-large bge-m3 qwen3-0.6b) ;;
  me5-large|bge-m3|qwen3-0.6b) models=("$teacher") ;;
  *) echo "Unknown teacher $teacher" >&2; exit 2 ;;
esac

for model in "${models[@]}"; do
  if [[ "$model" == qwen3-0.6b ]]; then
    "${PYTHON:-python3}" -m retrieval.distillation "$model" \
      --output "${TEACHER_CACHE_DIR:-data/teachers}/$model.pt" "$@"
  else
    "${PYTHON:-python3}" -m retrieval.distillation "$model" \
      --checkpoint "${TEACHER_RUNS_DIR:-runs}/$model/best" \
      --output "${TEACHER_CACHE_DIR:-data/teachers}/$model.pt" "$@"
  fi
done
