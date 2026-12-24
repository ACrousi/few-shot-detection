# Source before enabling nounset because ROS setup scripts read unset variables.
app_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# Use the same large-image transport in camera and inference processes.
# Keep explicit caller-provided DDS profiles.
if [[ -z "${FASTDDS_DEFAULT_PROFILES_FILE:-}" && -z "${FASTRTPS_DEFAULT_PROFILES_FILE:-}" ]]; then
  export FASTRTPS_DEFAULT_PROFILES_FILE="$app_dir/config/fastdds_rgbd.xml"
fi

source /opt/ros/jazzy/setup.bash

# Apply after loading any camera driver overlay.
configure_local_ros_discovery() {
  export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
  unset ROS_STATIC_PEERS ROS_DISCOVERY_SERVER ROS_LOCALHOST_ONLY
}
