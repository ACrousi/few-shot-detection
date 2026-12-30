# 模型建置與即時辨識設定

[首次安裝](../../README.md#首次執行) · [Intel](#intelopenvino-環境與模型) · [NVIDIA](#nvidiathor-環境與模型) · [更換 DINOv3](#更換-dinov3-模型) · [設定與排程](#設定與排程)

以下指令在開發容器的**專案根目錄**執行。模型路徑相對於 `applications/few_shot_detection/`。首次下載請先取得相應的 Hugging Face 存取權。本機權重齊全時，省略 `--download` 即可離線建置。

## Intel／OpenVINO 環境與模型

Intel 使用 `efficient`。建置時驗證預量化的 EfficientSAM3 INT8 IR，並將 NanoTrack v3 ONNX 與 DINOv3 權重轉成 OpenVINO FP16 IR。環境依賴見 [requirements-intel.txt](requirements-intel.txt)。

```bash
./build_intel_models.sh --download
```

只更新一個模型時，在指令後加上 `--target efficient-sam3`、`--target nanotrack` 或 `--target dinov3`。用 `--nanotrack-source` 或 `--dinov3-source` 指定本機來源目錄，可略過該模型的下載。

預設使用 Intel GPU。無 GPU 時請依 [Intel CPU 設定](../../docs/getting_started.md#intel-cpu)建置與啟動。實機驗證的 `./verify.sh --hardware` 固定使用 GPU 設定。

## NVIDIA／Thor 環境與模型

Jetson Thor 開發容器使用 Python 3.12、ROS 2 Jazzy、CUDA 13 與 DeepStream 9.1。系統提供 CUDA 驅動、`cv_bridge` 和 `vision_msgs`。相機驅動另行安裝。

`./setup.sh nvidia` 安裝 PyTorch、torchvision 和 [Python 依賴](requirements.txt)，使用 [Thor 版本限制](constraints-thor.txt)，再編譯並檢查 [NvDCF](../../docs/nvdcf-tracking.md)。使用容器內的一般帳號執行。可用 `PYTHON_BIN` 與 `DINOV3_VENV` 指定 Python 與虛擬環境。只更新 Python 套件可用 `./setup.sh --env-only nvidia`。

### 建置與驗證

依[模型組合](../../docs/getting_started.md#nvidia-模型選擇)選用 `standard` 或 `efficient`，以下以 Cat2Real 為例。

```bash
./build_nvidia_models.sh --profile standard --download
./build_nvidia_models.sh --profile standard --validate-only
```

- 自訂平台 YAML 時，用 `--config <路徑>` 取代 `--profile`。
- 只更新一個模型時，加上 `--target sam3` 或 `--target dinov3`。兩種組合共用 SAM3，重建會同時影響兩組。
- `--validate-only` 重新載入既有引擎與原始 FP32 權重比對，更新驗證報告。請先備份需要保留的報告。

### 模型檔案

| 用途 | 執行方式 | 本機位置 |
| --- | --- | --- |
| SAM3 vision | Torch-TensorRT FP16，1008×1008 | `artifacts/sam3/vision-fp16-native.ts` |
| SAM3 文字與 bbox head | Transformers PyTorch FP16 | `artifacts/sam3/source/` |
| Cat2Real | Torch-TensorRT FP32，384×384 | `artifacts/cat2real-dinov3-384/cat2real-fp32-batch8-trt.ts` |
| Cat2Real 原始權重 | Transformers | `artifacts/cat2real-dinov3-384/source/` |
| Meta ViT-S/16 | Torch-TensorRT FP16，512×512 | `artifacts/dinov3-models/<識別碼>/nvidia/512/dinov3-fp16-batch8-trt.ts` |
| Meta ViT-S/16 原始權重 | Transformers | `artifacts/dinov3-s/source/` |

[SAM3](src/dinov3_cases/dinov3_cases/platforms/nvidia/artifacts.py) 只編譯視覺編碼器，跳過 mask 與 SAM3 tracking。Cat2Real 在 Thor 使用 FP32，避免 FP16 產生非有限值。建置時，驗證通過才會替換引擎並寫入同名 `.json`。模型目錄的 `validation.json` 或 `*.validation.json` 保存雜湊、版本、樣本結果與測速。

## 更換 DINOv3 模型

在啟動時使用的設定檔中修改 `models.dinov3.model_id`。NVIDIA 預設使用 [nvidia.yaml](config/platforms/nvidia.yaml)，Intel 預設使用 [intel-gpu.yaml](config/platforms/intel-gpu.yaml)，Intel CPU 使用 [intel.yaml](config/platforms/intel.yaml)。

NVIDIA 的 [nvidia-efficient.yaml](config/platforms/nvidia-efficient.yaml) 使用以下 Meta ViT-S/16 參數。此模型也可選用 `precision: fp32`。NVIDIA 改用其他模型時須設為 `fp32`。Intel 使用 `fp16`。

```yaml
models:
  dinov3:
    model_id: facebook/dinov3-vits16-pretrain-lvd1689m
    input_size: 512
    precision: fp16
    max_batch_size: 8
```

省略 `input_size` 時，NVIDIA 的原始 Cat2Real 使用 384，Intel 的原始 Meta ViT-S 使用 512。其他組合自動讀取 Hugging Face 圖像處理器的裁切或縮放尺寸。可用 `input_size: auto` 明確選用處理器尺寸，或用 `input_size: 384` 指定可被 patch 大小整除的正方形邊長。每次建置固定一個解析度。NVIDIA 在 ROI 周圍補白，Intel 使用中央裁切，兩者都從處理器取得像素縮放和正規化參數。

支援 Transformers 的 RGB `dinov3_vit`、Safetensors 權重及圖像處理器設定。[兩個內建 ID](src/dinov3_cases/dinov3_cases/platforms/dinov3.py) 沿用固定版本。其他 ID 在下載時取得實際 commit，亦可在 YAML 用 `revision` 指定完整的 40 字元 commit SHA。切換到另一個 ID 時請移除或更新自訂的 `revision` 和 `artifact`。受限模型需先登入 Hugging Face 並取得存取權。

在容器內從專案根目錄執行對應平台的指令，完成後重新啟動推論服務。

```bash
# NVIDIA，依啟動設定擇一執行
./build_nvidia_models.sh --profile standard --target dinov3 --download
./build_nvidia_models.sh --profile efficient --target dinov3 --download

# Intel，OpenVINO FP16 權重
./build_intel_models.sh --target dinov3 --download
```

Intel CPU 建置時請加上 `--config applications/few_shot_detection/config/platforms/intel.yaml`，啟動時使用 `./run.sh -p platform_config:=config/platforms/intel.yaml`。兩個平台已有本機權重時都可省略 `--download`，也可用 `--dinov3-source` 指定本機 HF 模型目錄。

兩個平台共用來源權重，分別輸出部署檔。預設組合保留舊路徑，其他組合由設定推導至 `artifacts/dinov3-models/`。建置會比對來源檔案雜湊、實際版本、模型規格、精度、批次、工具版本及產物雜湊。TensorRT 另比對 GPU 與 CUDA 資訊。命中快取時跳過轉換，可用 `--force` 強制重建。舊版產物仍可載入，首次使用新版建置會重新驗證並建立快取。

轉換後會比對原始 PyTorch 輸出，驗證成功才替換部署檔。執行時讀取本機中繼資料，重新啟動後從圖庫圖片產生新特徵。更換權重或解析度後，請用實際商品影像確認 `recognition_threshold`、辨識率與延遲。

## GPU 延遲優化

NVIDIA 使用 PyTorch CUDA 裁切、置中補白和雙線性縮放，輸出 uint8 NHWC，再執行批次正規化。GPU 與 OpenCV／PIL 的插值結果可能相差一個灰階。DINOv3 每批處理同一影格的 1–8 個物件，不等待後續影格。設 `max_batch_size: 1` 可改成單筆處理。

測試其他引擎時可用獨立檔名，避免覆蓋現有檔案。測試通過後，需在 YAML 指定新路徑才會載入。

```bash
./build_nvidia_models.sh --target sam3 --artifact-suffix test
```

3D 框使用 CPU 深度連通區與 Open3D CPU RANSAC 擬合平面。疊圖也在 CPU 執行，網頁從 ROS Image 在背景轉換 JPEG。`result_fps` 只計算不同 RGB 影格的完成率。各階段計時見[執行流程](src/dinov3_cases/docs/runtime.md)。

## 設定與排程

設定以 [dinov3_cases.yaml](config/dinov3_cases.yaml) 為準。下表列出部署值，含 Intel 的 NanoTrack 預設值。

| 參數 | 目前值 | 用途 |
| --- | --- | --- |
| `grounding_prompt` | `box, can.` | 1–4 個逗號分隔類別，文字特徵按 prompt 快取 |
| `grounding_detection_interval` | 0.1 | 背景 SAM3＋DINO 工作啟動的最小間隔（秒）。0.0 在空閒且有新影格時提交，1.0 為每秒一次。追蹤始終啟用 |
| `grounding_box_threshold` | 0.6 | SAM3 偵測門檻 |
| `grounding_containment_threshold` | 0.5 | 追蹤後去除被包含的小框，0 停用 |
| `recognition_threshold` | 0.6 | DINO cosine 候選門檻，再以 Lab 色彩相似度選分類 |
| `tracker_width`／`tracker_height` | 640／384 | NvDCF 固定追蹤尺寸，寬高需為 32 的倍數 |
| `nvdcf_config` | `config/nvdcf.yaml` | DeepStream 追蹤設定，路徑相對於應用根目錄 |
| `nanotrack_score_threshold` | 0.5 | Intel 的 NanoTrack 追蹤信心門檻 |
| `tracker_max_missed_seconds` | 0.5 | 自最後可見輸出起算的失追寬限秒數，期間隱藏舊框，0.0 停用 |
| `bbox_smoothing_seconds` | 0.0 | 框移動平均時間視窗（秒），0.0 停用 |
| `pose_sync_tolerance` | 0.2 | RGB 與深度時間戳容許差（秒），0 要求完全相同 |
| `bbox3d_max_age` | 1.0 | 從來源影格接收時起算的 3D 快取期限（秒），須大於 0 |
| `bbox3d_quantile` | 0.03 | 在框的局部座標軸上裁去極端值，0 保留完整範圍 |
| `bbox_visualization_mode` | `3d` | 疊圖模式，亦可選 `2d` |

時間參數均以秒為單位，不隨 `video_fps` 改變。同步時不等待未來的深度影格，影像中斷後快取仍會到期。詳見 [3D 深度框](src/dinov3_cases/docs/depth-bbox.md)。

包含框過濾在每次追蹤更新及新舊 context 合併後，使用目前框座標計算「交集面積 ÷ 較小框面積」。達到門檻便移除小框及其追蹤身分。設定修改後需重啟服務。

背景 3D 量測對每張新處理 RGB 影格提交工作，與 SAM3 偵測間隔無關。忙碌時只保留一份最新待算輸入，相同影格重跑不重複提交。

NvDCF 追蹤信心門檻位於 `config/nvdcf.yaml` 的 `TargetManagement.minTrackerConfidence`，預設為 0.2。追蹤縮放不改變模型裁切及深度處理的原圖座標。

非同步流程先交接 SAM3 框，再更新 DINO 分類，期間前景由 NanoTrack 或 NvDCF 持續追蹤。分類只更新仍屬於該次偵測的物件，保留最新的追蹤框。NVIDIA 在 SAM3 結果交接時移除未配對的舊框，寬限內只保留身分資料供重新配對。Intel 會保留仍有效的 NanoTrack 追蹤。配對是幾何關聯，沒有長期 ReID。

`recognition_margin` 為舊 API 相容欄位，已不影響 Lab 分類，因此未列入 YAML。`score` 是所選參考圖的 DINO 分數。`margin` 回傳值是候選類別間的 Lab 分數差。
