# few-shot-detection

Intel 使用 OpenVINO 執行 EfficientSAM3 偵測、DINOv3 圖庫辨識和 NanoTrack v3 追蹤。
NVIDIA 使用 Torch-TensorRT 執行 SAM3 與 Cat2Real，搭配 CPU KCF 追蹤。
兩者共用 RGB-D 3D 框、ROS 2 和 HTTP/MJPEG 介面。

要[更換 DINOv3 模型](applications/few_shot_detection/BUILD_GUIDE.md#更換-dinov3-模型)，請修改平台 YAML 的 `models.dinov3.model_id`，再執行該平台的下載與建置指令。

| 入口 | 用途 |
|---|---|
| `./start.sh --setup` | 在 host 建置容器並安裝所選平台的 Python 環境 |
| `./start.sh` | 啟動並進入容器 |
| `./setup.sh [intel\|nvidia]` | 在容器內安裝環境。使用 `./setup.sh --env-only nvidia` 可略過 KCF 檢查 |
| `./download_models.sh` | 下載 Intel 的 EfficientSAM3 IR、DINOv3 權重與 NanoTrack 模型 |
| `./build_intel_models.sh` | 匯出 DINOv3 和 NanoTrack 的 FP16 OpenVINO IR |
| `./run_camera.sh` | 發布 RGB-D 相機資料 |
| `./run.sh` | 啟動 ROS 即時辨識、追蹤、3D 框與 Web |
| `./infer.sh` | 單張影像推論並輸出 JSON |
| `./verify.sh` | 執行回歸測試，加上 `--hardware` 可驗證目前平台的模型載入 |

根目錄指令呼叫 [應用腳本](applications/few_shot_detection/scripts/)。安裝與執行共用 `platform_env.sh` 選擇平台和 Python 環境。Intel 預設使用根目錄的 `.venv`，NVIDIA 使用 `applications/few_shot_detection/.venv`。可用 `DINOV3_VENV` 指定其他環境。

## 容器啟動

在 host 執行 `./start.sh` 會自動選擇平台。Jetson 使用 `nvidia`，其餘 Linux 使用 `intel`。
也可以用 `--platform intel` 或 `--platform nvidia` 指定。舊參數 `linux` 和 `jetson` 仍可用。
`--config` 可檢查合併後的設定，無需啟動容器。

```bash
./start.sh --platform intel --config
./start.sh --platform nvidia --config
```

`start.sh` 會依序載入 `compose.yaml`、對應平台的 Compose 檔和主機可用的裝置掛載。
共用檔需搭配平台檔使用。兩個平台沿用既有的 Compose 專案名稱及 `isaac-ros` 服務名稱。

## Intel Linux 部署

host 需安裝 Docker Compose v2。使用 GPU 時需安裝 Intel GPU 驅動並提供 `/dev/dri`。
Intel 容器提供 ROS Jazzy 和 OpenCL，並在專案根目錄建立 `.venv`。

```bash
# host
./start.sh --platform intel --setup
./start.sh --platform intel

# 容器內，需先取得 Meta DINOv3 的 Hugging Face 存取權
.venv/bin/hf auth login
./download_models.sh
./build_intel_models.sh
mkdir -p applications/few_shot_detection/data/gallery
# 將參考圖依類別放入 data/gallery/<類別>/
./run.sh
```

預設使用 `config/platforms/intel-gpu.yaml`。沒有 GPU 時可在容器中明確選擇 CPU，
執行 `./run.sh -p platform_config:=config/platforms/intel.yaml`。
Intel 單張推論預設讀取 `config/native-intel.yaml`。若要用 CPU，將該檔的 `platform_config` 改成 `platforms/intel.yaml`。模型和裝置設定見[平台架構](docs/platform-architecture.md)。

## 相機與即時辨識

相機驅動需另行安裝，也可使用外部 ROS 相機節點。未安裝 Isaac AprilTag 訊息套件時，
仍會發布標準 2D 和 3D 偵測結果。

```bash
cd /workspaces/few-shot-detection
# 終端機 1：RGB-D 相機
./run_camera.sh
# 終端機 2：辨識、追蹤、3D 與 Web
./run.sh
```

開啟 http://127.0.0.1:8090 。首頁可切換相機／上傳影像，`/images` 管理各類別參考圖。
點選頁面上方的 **Export Library**，即可下載所有標籤資料夾和圖庫圖片，包含空資料夾，無需先選取標籤。
點選旁邊的 **Import Library** 並選取匯出的 ZIP 即可合併圖庫。同一標籤下的同名檔案會跳過，既有圖片不會被覆蓋。匯入上限為 2 GiB、解壓後 2 GiB、共 50,000 個檔案與資料夾。
網頁的即時調整不會寫回設定檔。按 Ctrl-C 停止各程序。
既有 ROS node/package 名稱與 `/medicine_recognition/*` topics 保留，以相容原使用端。
若與其他實例並行，請給相機及推論相同且獨立的 `ROS_DOMAIN_ID`，並以 `./run.sh -p port:=8091` 選擇不同 HTTP port。

單張推論可直接使用自己的圖片，無需啟動 ROS。

```bash
./infer.sh --image /path/to/image.jpg \
  --prompt person --output validation/standalone.json
```

換成自己的圖庫時，每類放一個目錄：`data/gallery/<類別>/*.png`，或設定對應單張推論 YAML 的 `gallery`。
輸出含原圖 pixel XYXY、SAM3 detection score、類別、DINO cosine、Lab 相似度、拒識原因與參考影像。
相似度不是校準機率。

## 專案結構與設定

- `packages/robotic_inference_sdk`、`tools/rsctl`：原 Suite 共用 SDK／CLI；維持通用。
- `applications/few_shot_detection/src/few_shot_detection`：無 ROS pipeline 與 CLI。
- `applications/few_shot_detection/src/dinov3_cases/dinov3_cases`：保留既有模型 adapters (`inference`)、辨識、追蹤、幾何、ROS 與 API；不依賴來源 checkout。
- `applications/few_shot_detection/config/native.yaml`：無 ROS 應用設定；不是 `rsctl validate` 的 tensor schema。
- `applications/few_shot_detection/config/dinov3_cases.yaml`：相機／ROS／3D／偵測與追蹤部署設定。
- `applications/few_shot_detection/artifacts`、`data/gallery`、`.venv`：此機器已複製的獨立資產／資料／環境；不納入 Git。
- `drivers/orbbec`：相機驅動來源與此機器已安裝的 runtime。
- `compose.yaml` 共用網路、ROS 環境、工作目錄和健康檢查。
- `compose.intel.yaml` 設定 OpenVINO 容器與裝置權限，`compose.nvidia.yaml` 設定 Jetson 的 Isaac ROS 容器。

模型 native GPU tensor 路徑留在應用層，不強迫經過 SDK 的 CPU NumPy 介面。
ROS 節點負責非同步排程、topic 與發布；單張 CLI 重用所選平台的模型和圖庫比對。
可設定 `FEW_SHOT_HOME` 指定已安裝應用的設定／模型／資料根目錄；預設為本 checkout 的 application 目錄。

## Jetson／Thor 部署

本機複製的環境和 TensorRT engine 僅驗證於 NVIDIA Thor / ARM64；不同 GPU 必須重新建置模型。

```bash
# Jetson host
./start.sh --platform nvidia --setup
./start.sh --platform nvidia
# 容器內
bash drivers/orbbec/build.sh
applications/few_shot_detection/.venv/bin/python applications/few_shot_detection/build_models.py --download
```

SAM3 下載需已取得 Hugging Face 存取權。詳細版本／模型建置請見
[BUILD_GUIDE](applications/few_shot_detection/BUILD_GUIDE.md)。相機可用 `ORBBEC_SETUP=/path/to/install/setup.bash` 指定其他安裝。
新機器需自行準備圖庫。pip 安裝入口：`python -m pip install -e packages/robotic_inference_sdk -e tools/rsctl -e applications/few_shot_detection`。

## 驗證

```bash
./verify.sh             # SDK + application regression（需已安裝測試依賴及 ROS）
./verify.sh --hardware  # Intel 載入三組 GPU 設定的模型，NVIDIA 執行實機整合測試
```

驗證證據與限制見 [本次移入驗證](docs/few-shot-validation.md)。Suite 原始說明見 [suite-readme](docs/suite-readme.md)。

Intel 與 NVIDIA 的執行流程見[平台架構](docs/platform-architecture.md)，NVIDIA 追蹤參數見 [KCF 說明](docs/kcf-tracking.md)。
