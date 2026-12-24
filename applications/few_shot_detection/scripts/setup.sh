#!/usr/bin/env bash
set -euo pipefail
env_only=false
if [[ "${1:-}" == --env-only ]]; then
  env_only=true
  shift
fi
if (( $# > 1 )); then echo '只接受一個平台參數。' >&2; exit 2; fi
APP_PLATFORM="${1:-${APP_PLATFORM:-}}"
source "$(dirname -- "${BASH_SOURCE[0]}")/platform_env.sh" || exit 2
bash "$app_dir/src/dinov3_cases/dinov3_cases/platforms/$APP_PLATFORM/setup_env.sh"
if [[ "$env_only" == false && "$APP_PLATFORM" == nvidia ]]; then
  echo 'Checking CPU KCF support...'
  "$DINOV3_VENV/bin/python" -c 'from dinov3_cases.tracking.kcf import check_kcf; check_kcf()'
fi
