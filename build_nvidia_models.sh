#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$root/applications/few_shot_detection/scripts/runtime_env.sh"
if [[ "$APP_PLATFORM" != nvidia ]]; then
  echo '請在 NVIDIA 容器中執行，Intel 請使用 ./build_intel_models.sh。' >&2
  exit 2
fi
exec "$VIRTUAL_ENV/bin/python" "$app_dir/build_models.py" "$@"
