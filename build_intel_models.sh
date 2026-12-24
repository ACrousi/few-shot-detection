#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$root/applications/few_shot_detection/scripts/runtime_env.sh"
exec "$VIRTUAL_ENV/bin/python" "$root/applications/few_shot_detection/build_intel_models.py" "$@"
