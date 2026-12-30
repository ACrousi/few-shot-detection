# Jetson Thor 離線部署

若已收到 `image.tar.gz` 與 `compose.yaml`，可直接跳到[目標機啟動](#目標機啟動)。需要修改程式時，請使用[開發容器](../README.md#首次執行)。

部署版在建置端準備 Isaac ROS、DeepStream 9.1、Python 環境、應用程式、初始圖庫和一組原始模型權重。目標機只需要部署包與相容的 JetPack、GPU 驅動、Docker Compose v2、已註冊的 NVIDIA Container Runtime。無需原始碼目錄、Hugging Face 帳號或網路下載。

此版本沿用專案的 Thor ARM64、CUDA 13、SM110 設定。更換硬體時，除了模型引擎外，還需確認基底映像、JetPack 和 NvDCF 的 CUDA 架構支援。

## 只檢查，不打包

在專案根目錄執行。依模型組合選一個指令，確認必要檔案存在且非空。檢查會拒絕符號連結，全程不啟動 Docker 或驗證模型數值。

```bash
./build_release.sh --check
./build_release.sh --profile standard --check
```

打包預設使用 `efficient`，開發容器預設使用 `standard`。若缺少權重，請先在 NVIDIA 開發容器[下載對應組合](getting_started.md#nvidia-模型選擇)。兩種組合共用 `applications/few_shot_detection/artifacts/sam3/source/` 的權重和 tokenizer。辨識模型擇一打包。

| 組合 | 辨識模型 | 相對於 artifacts 的權重目錄 |
| --- | --- | --- |
| `efficient` | Meta DINOv3 ViT-S/16 | `dinov3-s/source/` |
| `standard` | Cat2Real DINOv3 | `cat2real-dinov3-384/source/` |

## 建置端打包

在建置端主機的專案根目錄執行。建置端使用 Docker BuildKit，需要取得基底映像、系統套件和 Python 套件。先確認所選權重及 `applications/few_shot_detection/data/gallery/<類別>/` 的圖片適合交付。打包格式包含 PNG、JPG、JPEG、WebP 和 BMP，詳見[打包規則](../deployment/docker/Dockerfile.release.dockerignore)。若沒有圖庫，腳本會建立空目錄。既有的 TensorRT 引擎、主機虛擬環境和 Hugging Face 快取均不會複製進映像。

```bash
./build_release.sh --profile efficient
```

改用 Cat2Real 時將參數改為 `--profile standard`。將 `dist/release-efficient/` 或 `dist/release-standard/` 裡的 `image.tar.gz` 和 `compose.yaml` 一起交付。兩種組合使用相同的本機映像標籤 `few-shot-detection:release`，以最後一次載入的版本為準。

## 目標機啟動

在交付的兩個檔案所在目錄執行。這份 `compose.yaml` 由專案的 `compose.release.yaml` 複製而來。請勿與開發版的 Compose 檔合併使用。

```bash
docker load -i image.tar.gz
docker compose up -d
docker compose logs -f detection
```

開啟目標機的 [http://127.0.0.1:8090](http://127.0.0.1:8090)。啟動頁會顯示處理階段，之後自動切換到辨識頁。按 Ctrl-C 離開日誌不會停止背景服務。若本機已有其他程式占用 8090，請先釋放該連接埠。

1. 容器透過 CMake 準備 NvDCF 追蹤器，使用啟動時才可見的 JetPack 函式庫。
2. 分別檢查 DINOv3 和 SAM3。缺少有效快取時，使用映像內的原始權重編譯 Torch-TensorRT 引擎，重新載入並與 FP32 輸出比對。建置或驗證失敗會停止此次啟動，原因見日誌。
3. 模型就緒後自動執行相同組合的 `./run.sh`。可直接在網頁上傳影像。即時相機需要另外啟動 ROS 2 RGB-D 相機節點，使用相同的 `ROS_DOMAIN_ID`（預設 0）及[相機 topics](../applications/few_shot_detection/config/dinov3_cases.yaml)。部署包未內建 Orbbec 驅動。

## 更新與保存資料

部署版使用固定 Compose 專案名稱 `few-shot-detection-release`，兩個具名 Volume 分別保存資料。

- `engines` 保存 TensorRT 引擎、驗證記錄與 NvDCF 執行檔。每次啟動都會比對權重、模型設定、GPU、CUDA、TensorRT、PyTorch 等資料及引擎檔案雜湊。僅重建檢查未通過的模型。首次啟動與容器重建後，NvDCF 可能需要重新編譯。
- `gallery` 初次由映像中的圖庫初始化。新增、刪除與匯入的圖片會保留。更新映像不會覆蓋已有的圖庫，可從網頁[匯出 ZIP 備份](getting_started.md#管理與備份圖庫)。

升級時在新版交付目錄執行 `docker load -i image.tar.gz` 和 `docker compose up -d --force-recreate`。日誌出現「快取驗證通過」表示沿用既有模型。一般停止使用 `docker compose down`。**請勿加上 `-v`，否則引擎與圖庫都會被刪除。**
