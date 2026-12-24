#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo '容器內：./setup.sh [--env-only] [intel|nvidia]，預設讀取 APP_PLATFORM 或既有環境標記。host：./start.sh --setup。'
  exit 0
fi
exec bash "$root/applications/few_shot_detection/scripts/setup.sh" "$@"
