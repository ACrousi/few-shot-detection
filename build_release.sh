#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

profile=efficient
check=false
while (( $# )); do
  case "$1" in
    --profile) profile="${2:?請指定 efficient 或 standard}"; shift 2 ;;
    --check) check=true; shift ;;
    -h|--help) echo '用法：./build_release.sh [--profile efficient|standard] [--check]'; exit ;;
    *) echo "不支援的參數：$1" >&2; exit 2 ;;
  esac
done
case "$profile" in
  efficient) dino=dinov3-s ;;
  standard) dino=cat2real-dinov3-384 ;;
  *) echo "不支援的模型組合：$profile" >&2; exit 2 ;;
esac

app=applications/few_shot_detection
for file in sam3/source/{config.json,model.safetensors,vocab.json,merges.txt,tokenizer_config.json} \
            "$dino"/source/{config.json,model.safetensors,preprocessor_config.json}; do
  path="$app/artifacts/$file"
  if [[ ! -s "$path" || -L "$path" ]]; then
    echo "缺少本機權重或設定檔，請先準備完整的實體檔案：$path" >&2
    exit 1
  fi
done
echo "已找到 $profile 的本機權重和設定檔。映像會包含 data/gallery 內的圖庫。"
if "$check"; then exit 0; fi

out="dist/release-$profile"
mkdir -p "$app/data/gallery" "$out"
docker build --network host -f deployment/docker/Dockerfile.isaac-ros \
  -t few-shot-detection:release-base deployment/docker
docker build --network host -f deployment/docker/Dockerfile.release \
  --build-arg "PROFILE=$profile" --build-arg "DINO_DIR=$dino" \
  -t few-shot-detection:release .
archive="$(mktemp "$out/image.tar.gz.XXXXXX")"
trap 'rm -f -- "$archive"' EXIT
docker image save few-shot-detection:release | gzip -1 > "$archive"
mv "$archive" "$out/image.tar.gz"
cp compose.release.yaml "$out/compose.yaml"
echo "離線部署檔案已存到 $out/"
