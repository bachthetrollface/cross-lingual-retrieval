#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

student=${1:?Usage: scripts/distill.sh STUDENT TEACHER [training options]}
teacher=${2:?Select me5-large, bge-m3, qwen3-0.6b, or ensemble}
shift 2
case "$teacher" in
  ensemble) models=(me5-large bge-m3 qwen3-0.6b) ;;
  me5-large|bge-m3|qwen3-0.6b) models=("$teacher") ;;
  *) echo "Unknown teacher $teacher" >&2; exit 2 ;;
esac

args=()
for model in "${models[@]}"; do
  args+=(--teacher-cache "${TEACHER_CACHE_DIR:-data/teachers}/$model.pt")
done
export RUN_DIR="${RUN_DIR:-runs/$student-distill-$teacher}"
exec bash scripts/train.sh "$student" "${args[@]}" "$@"
