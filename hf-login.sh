#!/usr/bin/env bash
set -euo pipefail
if (( $# )); then
  echo '請直接執行 ./hf-login.sh，依官方介面提示登入，請勿將 Token 當作參數。' >&2
  exit 2
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ ! -f /.dockerenv && ! -f /run/.containerenv ]]; then
  export HOST_WORKSPACE="${HOST_WORKSPACE:-$PWD}"
  compose=(docker compose -f compose.yaml -f compose.nvidia.yaml)
  if [[ -z "$("${compose[@]}" ps --status running -q isaac-ros)" ]]; then
    ./start.sh --platform nvidia --detach
  fi
  exec "${compose[@]}" exec --user admin isaac-ros ./hf-login.sh
fi

hf="${DINOV3_VENV:-applications/few_shot_detection/.venv}/bin/hf"
if [[ ! -x "$hf" ]]; then
  echo '請先在主機執行 ./start.sh --platform nvidia --setup' >&2
  exit 1
fi
exec "$hf" auth login
