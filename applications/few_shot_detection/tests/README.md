# 測試與診斷

在[開發容器](../../../README.md#首次執行)的專案根目錄執行。以下指令需要 ROS 2 Jazzy 和所選平台的 Python 環境。過往測試結果見[歷史驗證紀錄](../../../docs/few-shot-validation.md)。

## 回歸測試

Intel 安裝流程已包含 SDK 測試依賴。NVIDIA 首次測試前，另安裝開發依賴。

```bash
app=applications/few_shot_detection
"$app/.venv/bin/python" -m pip install -c "$app/constraints-thor.txt" -r "$app/requirements-dev.txt"
```

兩個平台都可執行以下指令，依序測試 SDK、根目錄腳本及應用程式。

```bash
./verify.sh
```

若只要執行部分測試，可載入相同環境並指定檔案。例如檢查平台選擇與模型設定。

```bash
source /opt/ros/jazzy/setup.bash
source applications/few_shot_detection/scripts/runtime_env.sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q "$app_dir/tests/test_platform_pipeline.py" "$app_dir/tests/test_dino_settings.py"
```

| 範圍 | 測試 |
| --- | --- |
| Intel 偵測、追蹤與模型轉換 | `test_efficient_sam3.py`、`test_nanotrack.py`、`test_openvino_pipeline.py`、`test_intel_build.py` |
| 啟動設定、參數邊界與 prompt 正規化 | `test_config.py` |
| NvDCF 子程序、共享記憶體、座標還原與信心門檻 | `test_nvdcf.py` |
| NvDCF 非同步交接、DINO 延後分類、失追／漏偵測與資源回收 | `test_async_tracker.py` |
| 幾何配對、公開 ID、生命週期與框平滑 | `test_tracking.py` |
| SAM3 prompt、官方前處理、原圖框與分數 | `test_sam3.py` |
| Cat2Real 前處理、patch 特徵、圖庫與 DINO／Lab 分類 | `test_cat2real.py`、`test_patches.py`、`test_reference_gallery.py`、`test_grounded.py`、`test_lab_similarity.py` |
| 單次辨識、分類沿用與節點辨識流程 | `test_tracked_recognition.py` |
| 共享影格租約、IPC 失敗／逾時與清理 | `test_frame_pool.py`、`test_grounding_ipc.py` |
| 深度、3D 框、點雲篩選及背景刷新 | `test_depth_*.py`、`test_bbox3d_fit.py`、`test_cloud_filter.py`、`test_async_bbox3d*.py` |
| ROS 訊息、疊圖、即時排程與影像串流 | `test_apriltag.py`、`test_bbox_visualization.py`、`test_realtime.py`、`test_image_stream.py`、`test_timing.py` |
| 首頁／圖庫 smoke、上傳與來源切換 | `test_web_workflow.py` |
| 圖庫管理、相機擷取與前端互動 | `test_image_manager.py`、`test_camera_capture.py`、`test_images_ui.cjs` |
| TensorRT 輸入與缺失產物處理 | `test_trt_backend.py` |

前端互動測試另外需要 Node.js，請單獨執行。

```bash
node --test applications/few_shot_detection/tests/test_*.cjs
```

## 實機驗證

```bash
./verify.sh --hardware
```

這會先執行回歸測試，再依平台追加檢查。下列路徑相對於應用目錄。

- **Intel** 使用 `config/platforms/intel-gpu.yaml` 載入三組模型。若有 `artifacts/validation/person.jpg`，再執行單張推論，輸出到專案根目錄的 `validation/intel-inference.json`。
- **NVIDIA** 需要 `standard` 模型、非空圖庫及原始驗證圖 `artifacts/validation/person.jpg`。測試會比對固定的人物框，無法用任意照片替代。請保留 ROS domain 131 供測試使用。

| NVIDIA 檢查 | 驗證內容 |
| --- | --- |
| `check_nvdcf.py` | 追蹤、遮擋與來源尺寸切換 |
| `check_platform_runtime.py` | 模型載入、CPU／GPU 裁切比對與深度框 |
| `check_official_pipeline.py` | SAM3 偵測框、多類別、Cat2Real 圖庫與子程序結果 |
| `check_grounded_trt_pipeline.py` | HTTP、ROS 與繪圖阻塞時的框發布 |
| `check_async_nvdcf_pipeline.py` | 背景模型阻塞時的前景追蹤與非同步交接 |

若只需驗證指定組合的引擎，可用 `./build_nvidia_models.sh --profile efficient --validate-only`，或將 `efficient` 換成 `standard`。此指令會更新驗證報告。

## 效能診斷

以下 NVIDIA 指令需先載入上方的 ROS 與 runtime_env.sh。GPU ROI 回歸使用 `test_gpu_acceleration.py`，直接執行 PyTorch CUDA 算子，不需原生建置。涵蓋 ROI 插值與 CPU OpenCV 的像素對照、批次順序、非連續影像、自訂 CUDA stream、空批次與輸入驗證。平面擬合由既有 Open3D 深度測試覆蓋。圖片串流測試另涵蓋真實 ROS Image→JPEG、色彩／尺寸／header、多觀看者共享及慢讀者測試。

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q applications/few_shot_detection/tests/test_gpu_acceleration.py
python applications/few_shot_detection/tests/profile_gpu_pipeline.py --samples /tmp/bbox_capture.npz --metadata /tmp/bbox_capture.json --output /tmp/gpu_stages.json --models
```

重播工具接受含 `rgb`／`depth` 的 NPZ，以及含 `info`／`detections` 的 JSON。`--baseline-depth` 可指定變更前的 `depth_bbox.py` 做相同輸入對照；報告是個別階段時間，不是相機端到端延遲。

保留的工具依問題選用，使用相同環境，執行 `--help` 查看必要參數：

- `profile_camera_input.py`：相機接收 FPS、影格年齡與 QoS。
- `profile_camera_pipeline.py`：真實相機與各模型階段耗時。
- `profile_grounding_stages.py`：儲存影像的 SAM3 worker 與共享記憶體耗時。
- `profile_live_localhost.py`：本機服務狀態與串流量測。
- `profile_depth_bbox.py`：指定基準程式與儲存深度，對照 3D 框計算。

報告輸出至 `artifacts/`。相機診斷需與服務使用相同 Linux 使用者及 QoS；目前部署使用 RELIABLE、depth=1。效能數值須配合場景與負載判讀。
