#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'HELP'
用法：./start.sh [--platform auto|intel|nvidia] [--setup|--build|--detach|--down|--logs|--config]
  無參數      建立／啟動容器並進入 admin Bash
  --setup     啟動容器並安裝所選平台的 Python 環境
  --build     重建映像並啟動容器
  --detach    只啟動容器
  --down      停止並移除容器（保留專案與 .venv）
  --logs      查看日誌
  --config    檢查 Compose 設定，不連線 daemon
auto 在 Jetson 選 nvidia，其餘 Linux 選 intel（OpenVINO）。舊參數 jetson、linux 仍可用。
環境變數：HOST_WORKSPACE、HOST_USER_UID、HOST_USER_GID、COMPOSE_PROJECT_NAME、CONTAINER_PLATFORM、APP_PLATFORM
host 只需 Docker/Compose；ROS 與系統依賴放在容器，venv 由容器建立於掛載的專案內。
HELP
}

mode=shell
platform="${CONTAINER_PLATFORM:-auto}"
while (( $# )); do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --platform)
      if (( $# < 2 )); then usage >&2; exit 2; fi
      platform="$2"; shift 2; continue ;;
    --detach|--build|--setup|--down|--logs|--config)
      if [[ "$mode" != shell ]]; then usage >&2; exit 2; fi
      mode="$1" ;;
    *) usage >&2; exit 2 ;;
  esac
  shift
done
case "$platform" in
  auto)
    if [[ -f /etc/nv_tegra_release ]]; then platform=nvidia; else platform=intel; fi
    ;;
  intel|linux) platform=intel ;;
  nvidia|jetson) platform=nvidia ;;
  qualcomm) echo 'Qualcomm 部署尚未實作。' >&2; exit 2 ;;
  *) usage >&2; exit 2 ;;
esac
if [[ -n "${APP_PLATFORM:-}" && "$APP_PLATFORM" != "$platform" ]]; then
  echo "APP_PLATFORM=$APP_PLATFORM 與所選平台 $platform 不符。Intel OpenVINO 請使用 intel。" >&2
  exit 2
fi
if [[ -f /.dockerenv || -f /run/.containerenv ]] && [[ -z "${HOST_WORKSPACE:-}" ]]; then
  echo '從容器控制 host Docker 時必須指定 daemon host 上的 HOST_WORKSPACE。' >&2; exit 1
fi
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export HOST_WORKSPACE="${HOST_WORKSPACE:-$script_dir}"
if [[ "$HOST_WORKSPACE" != /* ]]; then
  echo "HOST_WORKSPACE 必須是已存在的 host 絕對路徑：$HOST_WORKSPACE" >&2
  exit 1
fi
export HOST_USER_UID="${HOST_USER_UID:-${SUDO_UID:-$(id -u)}}"
export HOST_USER_GID="${HOST_USER_GID:-${SUDO_GID:-$(id -g)}}"
if [[ ! "$HOST_USER_UID" =~ ^[0-9]+$ || ! "$HOST_USER_GID" =~ ^[0-9]+$ || "$HOST_USER_UID" -eq 0 ]]; then
  echo '請以一般 host 使用者執行，或指定非 root 的 HOST_USER_UID 與 HOST_USER_GID。' >&2
  exit 1
fi
if ! docker compose version >/dev/null 2>&1; then
  echo '找不到 Docker Compose v2；請先在 host 安裝 Docker Compose plugin。' >&2
  exit 1
fi

if [[ "$mode" != --config ]] && ! docker info >/dev/null 2>&1; then
  echo '無法存取 Docker daemon；請確認服務與 socket 權限。' >&2; exit 1
fi
# Optional host resources must not become empty directories when absent.
override_file="$(mktemp "${TMPDIR:-/tmp}/isaac-ros-compose.XXXXXX.yaml")"
trap 'rm -f -- "$override_file"' EXIT
printf 'services:\n  isaac-ros:\n    volumes: []\n' > "$override_file"
mount_count=0
yaml_quote() {
  local value="${1//\'/\'\'}"
  printf "'%s'" "$value"
}
add_mount() {
  local source="$1" target="$2" read_only="${3:-true}"
  [[ -e "$source" ]] || return 0
  if (( mount_count == 0 )); then
    printf 'services:\n  isaac-ros:\n    volumes:\n' > "$override_file"
  fi
  {
    printf '      - type: bind\n        source: '
    yaml_quote "$source"
    printf '\n        target: '
    yaml_quote "$target"
    printf '\n        read_only: %s\n        bind:\n          create_host_path: false\n' "$read_only"
  } >> "$override_file"
  mount_count=$((mount_count + 1))
}

add_mount /etc/localtime /etc/localtime
add_mount /tmp/.X11-unix /tmp/.X11-unix
host_home="${HOME}"
if [[ -n "${SUDO_USER:-}" ]]; then
  host_home="$(getent passwd "$SUDO_USER" | cut -d: -f6)"
fi
add_mount "${XAUTHORITY:-$host_home/.Xauthority}" /home/admin/.Xauthority
add_mount /dev/bus/usb /dev/bus/usb false
if [[ "$platform" == nvidia ]]; then
  add_mount /etc/nv_tegra_release /etc/nv_tegra_release
  add_mount /usr/bin/tegrastats /usr/bin/tegrastats
  add_mount /usr/share/vpi3 /usr/share/vpi3
  add_mount /usr/src/jetson_multimedia_api /usr/src/jetson_multimedia_api
  add_mount /usr/src/jetson_sipl_api /usr/src/jetson_sipl_api
  add_mount /run/jtop.sock /run/jtop.sock false
else
  add_mount /dev/dri /dev/dri false
  device_gids=()
  # The host udev rule grants Gemini USB access to the orbbec group.
  # Resolve by name so USB re-enumeration does not change the configuration.
  if orbbec_group="$(getent group orbbec)"; then
    IFS=: read -r _ _ orbbec_gid _ <<< "$orbbec_group"
    if [[ "$orbbec_gid" =~ ^[1-9][0-9]*$ ]]; then device_gids+=("$orbbec_gid"); fi
  fi
  for device in /dev/dri/renderD* /dev/dri/card*; do
    [[ -c "$device" ]] || continue
    gid="$(stat -c '%g' "$device")"
    if [[ " ${device_gids[*]:-} " != *" $gid "* ]]; then device_gids+=("$gid"); fi
  done
  if (( ${#device_gids[@]} )); then
    printf '    group_add:\n' >> "$override_file"
    for gid in "${device_gids[@]}"; do printf '      - "%s"\n' "$gid" >> "$override_file"; done
  fi
fi

compose=(docker compose --project-directory "$script_dir"
  -f "$script_dir/compose.yaml" -f "$script_dir/compose.$platform.yaml" -f "$override_file")
case "$mode" in
  --config) "${compose[@]}" config ;;
  --down) "${compose[@]}" down ;;
  --logs) "${compose[@]}" logs --follow isaac-ros ;;
  shell|--detach|--build|--setup)
    build_args=()
    if [[ "$mode" == --build || "$mode" == --setup ]]; then build_args=(--build); fi
    "${compose[@]}" up "${build_args[@]}" -d --wait --wait-timeout 90 isaac-ros
    if [[ "$mode" == --setup ]]; then
      "${compose[@]}" exec -T --user admin isaac-ros bash ./setup.sh "$platform"
    fi
    if [[ "$mode" == shell ]]; then
      tty_args=()
      if [[ ! -t 0 || ! -t 1 ]]; then tty_args=(-T); fi
      # Intel already runs as admin. Inherit the service's additional groups.
      if [[ "$platform" == nvidia ]]; then tty_args+=(--user admin); fi
      "${compose[@]}" exec "${tty_args[@]}" isaac-ros bash
    fi
    ;;
esac
