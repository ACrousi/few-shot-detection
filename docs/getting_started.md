# 開發容器與日常操作

[首次安裝](../README.md#首次執行) · [Jetson 離線部署](jetson-release.md) · [Robotic Suite 範例](suite-readme.md)

指令從專案根目錄執行。主機用 `./start.sh` 進入容器，容器內的工作目錄為 `/workspaces/few-shot-detection`。

[單張推論](#單張推論) · [相機](#相機與即時辨識) · [圖庫](#管理與備份圖庫) · [模型選擇](#nvidia-模型選擇) · [Intel CPU](#intel-cpu) · [容器管理](#容器管理)

## 單張推論

模型建好後，在容器內執行。把待測圖片放在專案根目錄，將檔名與提示詞換成自己的內容。無需啟動 ROS 或相機。

```bash
mkdir -p applications/few_shot_detection/data/gallery
./infer.sh --image ./sample.jpg --prompt person --output validation/standalone.json
```

結果會印在終端機並寫入指定檔案。`detections` 空陣列表示沒有候選框。若有框，`bbox` 是原圖像素座標 `[x0, y0, x1, y1]`，`detection_score` 是偵測分數。圖庫比對另有 `label`、DINO 與 Lab 相似度、參考圖及拒識原因 `reason`。相似度未經機率校準。

修改單張推論預設值請用 [native-intel.yaml](../applications/few_shot_detection/config/native-intel.yaml) 或 [native.yaml](../applications/few_shot_detection/config/native.yaml)。`gallery` 和 `platform_config` 的相對路徑都從該設定檔所在目錄算起。

## 相機與即時辨識

使用 Orbbec Gemini 330 系列時，先在容器安裝 `orbbec_camera`。若已安裝在其他工作區，在相機終端執行 `export ORBBEC_SETUP=/path/to/install/setup.bash`。也可用同一主機上的外部 ROS 2 節點發布 [RGB、對齊深度和 CameraInfo](../applications/few_shot_detection/config/dinov3_cases.yaml)，略過相機指令。

在主機開兩個終端，各用 `./start.sh` 進入同一個容器，以同一位使用者執行。

```bash
# 終端 1
./run_camera.sh
```

```bash
# 終端 2
./run.sh
```

開啟 [Web 首頁](http://127.0.0.1:8090) 選擇相機。網頁調整只在當次服務生效，永久設定請修改 [dinov3_cases.yaml](../applications/few_shot_detection/config/dinov3_cases.yaml) 後重啟。各終端按 Ctrl+C 停止。

- 相機與推論使用相同的 `ROS_DOMAIN_ID`。多組服務並行時，每組用不同的 ID 和 HTTP 連接埠，例如 `./run.sh -p port:=8091`。
- 相機腳本停用區網相機列舉。兩個腳本都把 `ROS_AUTOMATIC_DISCOVERY_RANGE` 設為 `LOCALHOST`，並清除 `ROS_STATIC_PEERS`、`ROS_DISCOVERY_SERVER` 和 `ROS_LOCALHOST_ONLY`。訂閱使用 RELIABLE、KEEP_LAST、depth=1。若自訂 Fast DDS 設定，請保留本機網路介面限制與共享記憶體傳輸。詳見[影像介面](../applications/few_shot_detection/src/dinov3_cases/docs/runtime.md#共用-ros-image-即時影像)。
- ROS 沿用 `/medicine_recognition/*` 主題。缺少 Isaac AprilTag 訊息套件時仍會發布標準 2D 與 3D 偵測結果。

## 管理與備份圖庫

開啟[圖庫頁面](http://127.0.0.1:8090/images)，或把圖片依類別放到 `applications/few_shot_detection/data/gallery/<類別>/`。類別名稱限 1–80 個英文字母、數字、底線或連字號。例如 `data/gallery/green_tea/front.png` 和 `data/gallery/green_tea/back.png` 屬於同一類。

- **Export Library** 下載所有類別與圖片的 ZIP，包含空資料夾，無需先選取標籤。
- **Import Library** 合併 ZIP。同類別下的同名檔案會跳過。壓縮檔和解壓後各限 2 GiB，檔案與資料夾合計最多 50,000 個。

## 一鍵安裝

主機已匯出具備模型存取權的 `HF_TOKEN` 時，依平台擇一執行。完成後用 `./start.sh` 進入容器，接著[啟動辨識](../README.md#3-在容器內啟動辨識)。

```bash
# Intel
./start.sh --platform intel --setup --profile efficient

# Jetson Thor
./start.sh --platform nvidia --setup --profile standard
```

`--setup` 只有搭配 `--profile` 才會下載和建置模型。腳本只在建置模型時將 `HF_TOKEN` 傳給該程序。已有完整本機權重時，可分階段安裝並省略建置指令的 `--download`。

## NVIDIA 模型選擇

開發容器預設用 `standard`，[離線部署包](jetson-release.md)預設用 `efficient`。兩組共用 SAM3 與 NvDCF，可同時保留。

| 組合 | 辨識模型 | 解析度與精度 | 平台設定 |
| --- | --- | --- | --- |
| `standard` | Cat2Real DINOv3 | 384×384 FP32 | [nvidia.yaml](../applications/few_shot_detection/config/platforms/nvidia.yaml) |
| `efficient` | Meta DINOv3 ViT-S/16 | 512×512 FP16 | [nvidia-efficient.yaml](../applications/few_shot_detection/config/platforms/nvidia-efficient.yaml) |

使用 `efficient` 需另取得 `facebook/dinov3-vits16-pretrain-lvd1689m` 存取權。以下是容器內的建置與兩種執行方式。**建置不會更改預設值**，每次啟動都要指定同一組合。首次使用前請先建立[圖庫目錄](#管理與備份圖庫)。

```bash
./build_nvidia_models.sh --profile efficient --download
mkdir -p applications/few_shot_detection/data/gallery
./run.sh --profile efficient
# 或單張推論
./infer.sh --profile efficient --image ./sample.jpg --prompt person
```

互動式下載若缺少憑證會提示登入。已有 SAM3 可加 `--target dinov3` 只建置辨識模型。換 GPU 時請在目標機重建 TensorRT 引擎，換辨識模型後請用實際圖庫重新確認門檻。

## Intel CPU

Intel 預設用 [intel-gpu.yaml](../applications/few_shot_detection/config/platforms/intel-gpu.yaml)。沒有 GPU 時，請在容器內指定 [intel.yaml](../applications/few_shot_detection/config/platforms/intel.yaml)。首次下載前先登入有模型存取權的帳號。

```bash
.venv/bin/hf auth login
./build_intel_models.sh --config applications/few_shot_detection/config/platforms/intel.yaml --download
mkdir -p applications/few_shot_detection/data/gallery
./run.sh -p platform_config:=config/platforms/intel.yaml
```

單張推論請把 [native-intel.yaml](../applications/few_shot_detection/config/native-intel.yaml) 的 `platform_config` 改成 `platforms/intel.yaml`，執行 `./infer.sh` 時省略 `--profile`，以免覆寫回 GPU 設定。

## 容器管理

主機的 `start.sh` 合併共用與平台 Compose 檔，再掛載可用的裝置。服務名為 `isaac-ros`。可加 `--platform intel` 或 `--platform nvidia` 指定平台，舊名稱 `linux`、`jetson` 仍可用。

| 主機指令 | 用途 |
| --- | --- |
| `./start.sh --config` | 檢查合併後的 Compose 設定，無需連線 Docker daemon |
| `./start.sh --build` | 重建映像並啟動容器 |
| `./start.sh --detach` | 在背景啟動容器 |
| `./start.sh --logs` | 查看容器日誌 |
| `./start.sh --down` | 停止並移除容器，保留主機專案、圖庫和虛擬環境 |

容器內可用 `./setup.sh intel` 或 `./setup.sh nvidia` 更新環境。`./setup.sh --env-only nvidia` 會略過 NvDCF 編譯與檢查。Intel 的虛擬環境在專案根目錄的 `.venv`，NVIDIA 在 `applications/few_shot_detection/.venv`。可用 `DINOV3_VENV` 指定其他位置。

## Docker 找不到 NVIDIA runtime

若 Jetson 回報 `invalid runtime name: nvidia`，先確認已安裝 NVIDIA Container Toolkit。預設的 `--setup` 只會檢查 runtime。**重啟 Docker 可能中斷其他容器**，請先確認可中斷，再於主機執行。

```bash
# 已註冊 runtime 可略過第一行
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
./start.sh --platform nvidia --setup
```

若已註冊且使用本機 systemd 管理的預設 Docker socket，也可用 `./start.sh --platform nvidia --setup --restart-docker`。只有在 Docker 尚未載入 `nvidia` 時，腳本才會嘗試重啟一次。
