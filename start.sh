#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'HELP'
用法：./start.sh [--platform auto|intel|nvidia] [--setup [--restart-docker] [--profile standard|efficient]|--build|--detach|--down|--logs|--config]
  無參數      建立／啟動容器並進入 admin Bash
  --setup     啟動容器並安裝所選平台的 Python 環境
  --restart-docker  僅搭配 NVIDIA --setup。若缺少 nvidia runtime，允許重啟本機 Docker 一次，可能中斷其他容器
  --profile   --setup 後下載並建置模型。Intel 的 efficient 使用 EfficientSAM3 + Meta DINOv3
              NVIDIA 的 standard 使用 SAM3 + Cat2Real，efficient 使用 SAM3 + Meta DINOv3
              只在模型建置時將已匯出的 HF_TOKEN 傳入容器。省略 --profile 不下載模型。
  --build     重建映像並啟動容器
  --detach    只啟動容器
  --down      停止並移除容器（保留專案與 .venv）
  --logs      查看日誌
  --config    檢查 Compose 設定，不連線 daemon
auto 在 Jetson 選 nvidia，其餘 Linux 選 intel（OpenVINO）。舊參數 jetson、linux 仍可用。
環境變數：HOST_WORKSPACE、HOST_USER_UID、HOST_USER_GID、COMPOSE_PROJECT_NAME、CONTAINER_PLATFORM、APP_PLATFORM
host 需 Docker/Compose，Jetson 另需 NVIDIA Container Toolkit。
HELP
}

mode=shell
restart_docker=false
profile=""
platform="${CONTAINER_PLATFORM:-auto}"
while (( $# )); do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --restart-docker) restart_docker=true ;;
    --profile)
      case "${2:-}" in
        standard|efficient) profile="$2"; shift 2; continue ;;
        *) usage >&2; exit 2 ;;
      esac ;;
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
if [[ "$restart_docker" == true && ( "$mode" != --setup || "$platform" != nvidia ) ]]; then
  echo '--restart-docker 僅支援 NVIDIA 平台的 --setup。' >&2
  exit 2
fi
if [[ -n "$profile" && "$mode" != --setup ]]; then
  echo '--profile 需要搭配 --setup。' >&2
  exit 2
fi
if [[ "$platform" == intel && "$profile" == standard ]]; then
  echo 'Intel 請使用 --profile efficient。' >&2
  exit 2
fi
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

restart_local_docker() {
  local endpoint
  # Never restart a local service on behalf of a different Docker engine.
  if ! endpoint="$(docker context inspect --format '{{.Endpoints.docker.Host}}')" ||
     [[ "$endpoint" != unix:///var/run/docker.sock && "$endpoint" != unix:///run/docker.sock ]] ||
     ! command -v systemd-detect-virt >/dev/null || systemd-detect-virt --quiet --container ||
     ! systemctl is-active --quiet docker.service; then
    echo '無法確認使用本機 systemd Docker，未重啟。請在 Docker 主機上檢查 nvidia runtime。' >&2
    return 1
  fi
  echo '未載入 nvidia runtime，正在重啟 Docker，可能中斷其他容器。' >&2
  sudo systemctl restart docker
}

check_nvidia_runtime() {
  local runtimes attempt
  local format='{{range $name, $_ := .Runtimes}}{{println $name}}{{end}}'
  if ! runtimes="$(docker info --format "$format")"; then
    echo '無法讀取 Docker runtime 清單，請確認 daemon 與 socket 權限。' >&2
    return 1
  fi
  if grep -Fxq nvidia <<< "$runtimes"; then return 0; fi

  if [[ "$restart_docker" == true ]]; then
    restart_local_docker || return 1
    for attempt in {1..10}; do
      if runtimes="$(docker info --format "$format" 2>/dev/null)"; then
        if grep -Fxq nvidia <<< "$runtimes"; then return 0; fi
        break
      fi
      if (( attempt == 10 )); then
        echo '重啟後仍無法連線 Docker，請檢查 systemctl status docker。' >&2
        return 1
      fi
      sleep 1
    done
  else
    echo '若已設定 NVIDIA Container Toolkit，可在本機執行 ./start.sh --platform nvidia --setup --restart-docker（可能中斷其他容器）。' >&2
  fi
  cat >&2 <<'HELP'
Docker 尚未載入 nvidia runtime。請在 Docker 主機確認已安裝 NVIDIA Container Toolkit。
若尚未設定，請在主機執行以下指令，確認可中斷其他容器後再重啟 Docker。
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
完成後重新執行原指令。
HELP
  return 1
}

if [[ "$platform" == nvidia && "$mode" != --config && "$mode" != --logs && "$mode" != --down ]]; then
  check_nvidia_runtime
elif [[ "$mode" != --config ]] && ! docker info >/dev/null 2>&1; then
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
      if [[ -n "$profile" ]]; then
        auth=()
        if [[ -n "${HF_TOKEN:-}" ]]; then auth=(-e HF_TOKEN); fi
        "${compose[@]}" exec -T --user admin "${auth[@]}" isaac-ros "./build_${platform}_models.sh" --profile "$profile" --download
        echo "建置完成，請在容器內執行 ./run.sh --profile $profile"
      fi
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
