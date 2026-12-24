#!/usr/bin/env bash
set -eo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/ros_env.sh"
if [[ -n "${ORBBEC_SETUP:-}" ]]; then
  source "$ORBBEC_SETUP"
elif ! ros2 pkg prefix orbbec_camera >/dev/null 2>&1; then
  # The amd64 packages include the matching diagnostic_updater ABI.
  driver_dir="$app_dir/../../drivers/orbbec"
  if [[ "$(uname -m)" == x86_64 && -r "$driver_dir/binary-install/setup.bash" ]]; then
    source "$driver_dir/binary-install/setup.bash"
  elif [[ -r "$driver_dir/install/setup.bash" ]]; then
    source "$driver_dir/install/setup.bash"
  fi
fi
if ! ros2 pkg prefix orbbec_camera >/dev/null 2>&1; then
  printf '%s\n' 'orbbec_camera is not installed in this ROS environment. Set ORBBEC_SETUP to its install/setup.bash.' >&2
  exit 1
fi
configure_local_ros_discovery
exec ros2 launch orbbec_camera gemini_330_series.launch.py \
  enable_color:=true enable_depth:=true \
  enable_left_ir:=false enable_right_ir:=false \
  color_width:=1920 color_height:=1080 color_fps:=30 \
  depth_width:=1280 depth_height:=720 depth_fps:=30 \
  depth_registration:=true enumerate_net_device:=false \
  "$@"
