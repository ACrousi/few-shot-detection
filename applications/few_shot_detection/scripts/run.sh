#!/usr/bin/env bash
set -eo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/ros_env.sh"
set -u
source "$script_dir/runtime_env.sh"
if [[ ! -x "$VIRTUAL_ENV/bin/python" ]]; then
  printf '%s\n' 'Python environment missing. Run ./setup.sh first.' >&2
  exit 1
fi
configure_local_ros_discovery
exec "$VIRTUAL_ENV/bin/python" "$app_dir/launch_pipeline.py" "$@"
