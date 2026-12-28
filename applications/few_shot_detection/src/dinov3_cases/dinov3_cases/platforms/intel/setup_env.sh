#!/usr/bin/env bash
set -euo pipefail
app="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
root="$(cd "$app/../.." && pwd)"
venv_dir="${DINOV3_VENV:-$root/.venv}"
python_bin="${PYTHON_BIN:-python3.12}"
# ROS and cv_bridge remain apt-managed in the container. The venv uses the
# matching system interpreter and can access its system Python dependencies.
"$python_bin" -I -m venv --system-site-packages "$venv_dir"
"$venv_dir/bin/python" -I -m pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cpu
"$venv_dir/bin/python" -I -m pip install -r "$app/requirements-intel.txt" \
  -e "$root/packages/robotic_inference_sdk[test]" -e "$root/tools/rsctl" -e "$app"
"$venv_dir/bin/python" -I -m pip check
"$venv_dir/bin/python" -I -c 'import torch; from transformers import AutoModel, AutoImageProcessor; assert torch.version.cuda is None, "OpenVINO export requires a CPU torch wheel"'
"$venv_dir/bin/python" -I -c 'import openvino as ov; print("OpenVINO devices:", ov.Core().available_devices)'
printf '%s\n' intel > "$venv_dir/few-shot-platform"
echo "Intel 環境已安裝於 $venv_dir。首次建置請執行 ./build_intel_models.sh --download。"
