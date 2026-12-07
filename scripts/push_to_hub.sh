#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

exec "${PYTHON:-python3}" -m retrieval.push_to_hub "$@"
