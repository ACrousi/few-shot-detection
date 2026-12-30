# few-shot-detection

用文字指定要找的物件，再用少量參考圖辨識類別。可直接上傳圖片，或接上 RGB-D 相機做即時追蹤與 3D 框量測。結果可從網頁、ROS 2 或單張推論的 JSON 讀取。

| 執行環境 | 偵測 | 圖庫辨識 | 追蹤 |
| --- | --- | --- | --- |
| Intel Linux（OpenVINO） | EfficientSAM3 | Meta DINOv3 | NanoTrack v3 |
| Jetson Thor（TensorRT + PyTorch） | SAM3 | Cat2Real 或 Meta DINOv3 | DeepStream NvDCF |

**Jetson Thor 離線部署**

- 製作部署包時，先用 `./build_release.sh --check` 檢查權重，再執行 [`./build_release.sh`](docs/jetson-release.md#建置端打包)。預設使用 `efficient`。
- 已收到部署包可直接從[目標機啟動](docs/jetson-release.md#目標機啟動)開始。首次啟動會在目標機建置引擎。

## 首次執行

以下使用開發容器和各平台的預設模型。請先安裝 Docker Compose v2，並取得對應模型的 Hugging Face 存取權。主機已匯出 `HF_TOKEN` 可用[一鍵安裝](docs/getting_started.md#一鍵安裝)。

| 平台 | 主機需求 | 需申請存取的模型 |
| --- | --- | --- |
| Intel | Intel GPU 驅動與 `/dev/dri`，或[指定 CPU](docs/getting_started.md#intel-cpu) | `facebook/dinov3-vits16-pretrain-lvd1689m` |
| Jetson Thor | NVIDIA Container Toolkit 已[註冊到 Docker](docs/getting_started.md#docker-找不到-nvidia-runtime) | `facebook/sam3` |

### 1. 在主機建立並進入容器

從專案根目錄執行。Jetson 自動選用 NVIDIA，其他 Linux 選用 Intel。

```bash
./start.sh --setup
./start.sh
```

### 2. 在容器內建置模型（依平台擇一）

**Intel** 使用 `efficient`。若使用 CPU，請改用 [CPU 建置與啟動指令](docs/getting_started.md#intel-cpu)。

```bash
.venv/bin/hf auth login
./build_intel_models.sh --download
```

**Jetson Thor** 預設使用 `standard`。若要改用 Meta DINOv3，請依[模型選擇指南](docs/getting_started.md#nvidia-模型選擇)建置與啟動。

```bash
./hf-login.sh
./build_nvidia_models.sh --download
```

### 3. 在容器內啟動辨識

```bash
mkdir -p applications/few_shot_detection/data/gallery
./run.sh
```

1. 開啟 [Web 首頁](http://127.0.0.1:8090)，上傳一張有盒子或罐子的圖片。預設提示詞為 `box, can.`，無需相機。
2. 空圖庫仍可偵測物件，類別會顯示為 `unknown`。到[圖庫](http://127.0.0.1:8090/images)建立類別（例如 `green_tea`），加入該物件的參考圖，再試一次辨識。

按 Ctrl+C 停止服務。下次使用預設模型時，在主機執行 `./start.sh`，進入容器後執行 `./run.sh`。

## 其他操作

- [單張推論](docs/getting_started.md#單張推論) · [接上相機](docs/getting_started.md#相機與即時辨識) · [備份圖庫](docs/getting_started.md#管理與備份圖庫) · [管理容器](docs/getting_started.md#容器管理)
- [建置模型與更換 DINOv3](applications/few_shot_detection/BUILD_GUIDE.md) · [即時辨識參數](applications/few_shot_detection/BUILD_GUIDE.md#設定與排程)
- [平台架構](docs/platform-architecture.md) · [NvDCF 追蹤](docs/nvdcf-tracking.md) · [程式導覽](applications/few_shot_detection/src/dinov3_cases/README.md)
- [測試與診斷](applications/few_shot_detection/tests/README.md) · [Robotic Suite 開發工具](docs/suite-readme.md)
