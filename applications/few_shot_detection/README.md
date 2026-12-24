# SAM3 + Cat2Real

以下為 NVIDIA 在應用目錄內的操作方式。Intel 與根目錄指令見 [專案說明](../../README.md)。

- SAM3：官方 Torch-TensorRT FP16 vision + 官方 Transformers PyTorch FP16 bbox head，支援 1–4 個文字類別。
- 追蹤：OpenCV CPU KCF；每個物件一個 tracker，SAM3 定期更新。統一安裝：`bash scripts/setup.sh nvidia`。
- Cat2Real：`zhanganyi88/Cat2Real-DINOv3-384`，官方 Torch-TensorRT FP32，384×384、1024 維 pooler 向量。
- 圖庫：`data/gallery/`；模型：`artifacts/`；Python：`.venv/`。
- 即時影像：共用 960×540 ROS Image `/medicine_recognition/image_annotated`；網頁訂閱相同 topic，透過 JPEG／MJPEG 顯示。詳見 [影像介面](src/dinov3_cases/docs/runtime.md#共用-ros-image-即時影像)。

```bash
# 在本目錄執行；現有環境與模型已遷入
bash scripts/run.sh

# 新環境：在 Isaac ROS 容器內，以工作區使用者執行
bash scripts/setup.sh nvidia

# 下載並建置模型（SAM3 需先取得存取權並登入 Hugging Face）
.venv/bin/python build_models.py --download

# 只驗證既有模型
.venv/bin/python build_models.py --validate-only
```

開啟 <http://127.0.0.1:8090>。ROS Jazzy、CUDA driver、相機驅動與 ROS 訊息套件需由系統提供；模型建置與推論不依賴相鄰的模型專案。SAM3 首次下載需要 Hugging Face 官方存取權；已有本機模型可離線執行。

`scripts/setup.sh nvidia` 安裝 Python 環境並檢查 KCF；GPU ROI 使用 PyTorch CUDA 算子，平面擬合使用 Open3D CPU，不需編譯自訂 CUDA 函式庫。單獨更新 Python 環境可執行 `bash scripts/setup.sh --env-only nvidia`。

套件清單：[requirements.txt](requirements.txt)、[Thor pins](constraints-thor.txt)。完整操作與排程說明見 [BUILD_GUIDE.md](BUILD_GUIDE.md)。

程式責任與資料流程見 [程式導覽](src/dinov3_cases/README.md)，檢查指令見 [測試說明](tests/README.md)。模型建置統一使用 `build_models.py`。

GPU ROI 的補白與縮放直接使用已安裝的 PyTorch；詳見 [GPU 前處理說明](BUILD_GUIDE.md#gpu-延遲優化)。
