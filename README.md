# few-shot-detection

Intel 使用 OpenVINO 執行 EfficientSAM3 偵測、DINOv3 圖庫辨識和 NanoTrack v3 追蹤。
NVIDIA 使用 SAM3 偵測，預設搭配 Cat2Real，也可選擇 Meta DINOv3。兩組都用 DeepStream NvDCF 追蹤。
兩者共用 RGB-D 3D 框、ROS 2 和 HTTP/MJPEG 介面。

要[更換 DINOv3 模型](applications/few_shot_detection/BUILD_GUIDE.md#更換-dinov3-模型)，請修改平台 YAML 的 `models.dinov3.model_id`，再執行該平台的下載與建置指令。

| 入口 | 用途 |
|---|---|
| `./start.sh --setup` | 在 host 建置容器並安裝所選平台的 Python 環境 |
| `./start.sh` | 啟動並進入容器 |
| `./setup.sh [intel\|nvidia]` | 在容器內安裝環境。使用 `./setup.sh --env-only nvidia` 可略過 NvDCF 編譯與檢查 |
| `./build_intel_models.sh --download` | 在 Intel 容器下載並驗證 EfficientSAM3 IR，下載 DINOv3 與 NanoTrack 並匯出 FP16 OpenVINO IR |
| `./build_nvidia_models.sh --profile standard\|efficient --download` | 在 NVIDIA 容器下載、建置並驗證所選的模型組合 |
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

如果已取得 Meta DINOv3 存取權並在主機匯出 `HF_TOKEN`，可一次完成環境安裝和模型建置。

```bash
./start.sh --platform intel --setup --profile efficient
```

也可以分階段安裝。省略 `--profile` 時，`--setup` 只安裝環境。

```bash
# host
./start.sh --platform intel --setup
./start.sh --platform intel

# 容器內，需先取得 Meta DINOv3 的 Hugging Face 存取權
.venv/bin/hf auth login
./build_intel_models.sh --download
mkdir -p applications/few_shot_detection/data/gallery
# 將參考圖依類別放入 data/gallery/<類別>/
./run.sh
```

已有完整的本機權重時，用 `./build_intel_models.sh` 離線重建。單一模型的指令見[建置指南](applications/few_shot_detection/BUILD_GUIDE.md#intelopenvino-環境與模型)。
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

Jetson 主機需先安裝 Docker Compose v2 和 NVIDIA Container Toolkit。
如果已設定 Toolkit，但 Docker 還沒載入 `nvidia` runtime，可用以下指令一次完成安裝。

```bash
# Jetson host
./start.sh --platform nvidia --setup --restart-docker
./start.sh --platform nvidia
# 容器內
bash drivers/orbbec/build.sh
# 模型建置請選用下方其中一組
```

`--restart-docker` 只在缺少 `nvidia` 時執行一次 `sudo systemctl restart docker`，
**可能中斷主機上其他容器**。此選項僅適用於本機 systemd 管理的 Docker 預設 socket。
腳本確認 runtime 可用後，才會建置 `few-shot-detection-nvdcf:local`、啟動 `isaac-ros` 並執行容器內的 `./setup.sh nvidia`。
此映像包含 DeepStream 9.1。安裝腳本會編譯 NvDCF 橋接程式，原有 SAM3 與 DINO 引擎可沿用。

若要自行安排重啟時間，或重啟後仍出現 `invalid runtime name: nvidia`，可在 Jetson 主機分階段執行。

```bash
# 首次註冊 runtime 時執行，已設定可略過
sudo nvidia-ctk runtime configure --runtime=docker
# 確認其他容器可以中斷後再重啟
sudo systemctl restart docker
./start.sh --platform nvidia --setup
```

不加 `--restart-docker` 時，腳本只檢查 runtime，不會重啟 Docker 或修改主機設定。

### 選擇 NVIDIA 模型

| `--profile` | 設定檔 | 偵測 | 圖庫辨識 |
|---|---|---|---|
| `standard`（預設） | [nvidia.yaml](applications/few_shot_detection/config/platforms/nvidia.yaml) | SAM3，TensorRT + PyTorch | Cat2Real，TensorRT FP32，384×384 |
| `efficient` | [nvidia-efficient.yaml](applications/few_shot_detection/config/platforms/nvidia-efficient.yaml) | SAM3，TensorRT + PyTorch | `facebook/dinov3-vits16-pretrain-lvd1689m`，TensorRT FP32，512×512 |

首次下載需先取得對應的 Hugging Face 存取權。若主機已匯出 `HF_TOKEN`，可在 Jetson 主機用一個指令完成環境安裝和模型建置。
腳本只將該變數傳給容器內的模型建置程序。省略 `--profile` 的 `--setup` 只安裝環境。

```bash
./start.sh --platform nvidia --setup --restart-docker --profile efficient
```

也可分階段執行。以下指令在 NVIDIA 容器內執行，首次下載需取得 SAM3 和所選辨識模型的 Hugging Face 存取權。

```bash
# 互動式終端機若沒有 Hugging Face 憑證，--download 會自動開啟 hf auth login 原生登入介面。
# 非互動式執行請先登入或設定 HF_TOKEN。
./build_nvidia_models.sh --profile efficient --download
./run.sh --profile efficient
# 單張推論
./infer.sh --profile efficient --image /path/to/image.jpg --prompt person
```

改用原組合時，把建置和執行指令中的 `efficient` 換成 `standard`。兩組可並存，建置不會改寫啟動預設值。
兩組共用 SAM3 引擎與原始權重。已有可用的 SAM3 時，可加上 `--target dinov3` 只建置辨識模型。切換辨識模型後，建議依實際圖庫重新確認辨識門檻。

詳細版本／模型建置請見
[BUILD_GUIDE](applications/few_shot_detection/BUILD_GUIDE.md)。相機可用 `ORBBEC_SETUP=/path/to/install/setup.bash` 指定其他安裝。
新機器需自行準備圖庫。pip 安裝入口：`python -m pip install -e packages/robotic_inference_sdk -e tools/rsctl -e applications/few_shot_detection`。

## 驗證

```bash
./verify.sh             # SDK + application regression（需已安裝測試依賴及 ROS）
./verify.sh --hardware  # Intel 載入三組 GPU 設定的模型，NVIDIA 執行實機整合測試
```

驗證證據與限制見 [本次移入驗證](docs/few-shot-validation.md)。Suite 原始說明見 [suite-readme](docs/suite-readme.md)。

Intel 與 NVIDIA 的執行流程見[平台架構](docs/platform-architecture.md)，NVIDIA 追蹤參數見 [NvDCF 說明](docs/nvdcf-tracking.md)。
