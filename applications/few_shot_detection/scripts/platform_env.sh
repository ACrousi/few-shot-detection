# Shared by installation and runtime. Keep the host Python search path intact here.
app_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
repo_dir="$(cd -- "$app_dir/../.." && pwd)"

# Existing Intel installs have a platform marker. Unmarked Jetson installs use the app venv.
if [[ -z "${DINOV3_VENV:-}" ]]; then
  if [[ "${APP_PLATFORM:-}" == intel || ( -z "${APP_PLATFORM:-}" && -f "$repo_dir/.venv/few-shot-platform" ) ]]; then
    DINOV3_VENV="$repo_dir/.venv"
  else
    DINOV3_VENV="$app_dir/.venv"
  fi
fi
installed_platform=""
if [[ -f "$DINOV3_VENV/few-shot-platform" ]]; then
  installed_platform="$(<"$DINOV3_VENV/few-shot-platform")" || return 1
  if [[ -z "$installed_platform" ]]; then
    echo "平台標記為空：$DINOV3_VENV/few-shot-platform" >&2
    return 1
  fi
fi
APP_PLATFORM="${APP_PLATFORM:-${installed_platform:-nvidia}}"
case "$APP_PLATFORM" in
  intel|nvidia) ;;
  qualcomm) echo 'Qualcomm 部署尚未實作。' >&2; return 2 ;;
  *) echo "不支援 APP_PLATFORM=$APP_PLATFORM，請使用 intel（OpenVINO）或 nvidia。" >&2; return 1 ;;
esac
if [[ -n "$installed_platform" && "$installed_platform" != "$APP_PLATFORM" ]]; then
  echo 'APP_PLATFORM 與此 venv 安裝平台不一致，請使用對應環境或設定 DINOV3_VENV。' >&2
  return 1
fi
export APP_PLATFORM DINOV3_VENV
