#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export APP_PLATFORM="${APP_PLATFORM:-intel}"
source "$root/applications/few_shot_detection/scripts/runtime_env.sh"
if [[ "$APP_PLATFORM" != intel ]]; then
  echo '請在 Intel 容器中執行，NVIDIA 請使用 ./build_nvidia_models.sh。' >&2
  exit 2
fi
if [[ ! -x "$VIRTUAL_ENV/bin/python" ]]; then
  echo '找不到 Intel Python 環境，請先執行 ./setup.sh intel。' >&2
  exit 1
fi
exec "$VIRTUAL_ENV/bin/python" "$app_dir/build_intel_models.py" "$@"
