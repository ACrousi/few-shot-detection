# 維護狀態與介面邊界

[回程式導覽](../README.md) · [平台架構](../../../../../docs/platform-architecture.md) · [測試與診斷](../../../tests/README.md)

## 現用流程

即時辨識入口為 `ros/node.py:main`。偵測、追蹤、分類、深度量測與 HTTP
共用節點狀態。`config.py` 定義程式預設值與啟動驗證，部署覆寫在
[config/dinov3_cases.yaml](../../../config/dinov3_cases.yaml)。網頁設定不寫回 YAML。

同步模式直接呼叫 `recognize_objects`；非同步模式由 `tracking/async_tracker.py` 負責
背景 SAM3／DINO、分類沿用及 seed ownership 綁定。診斷快照保存 seed-frame
裁切與完整舊圖庫版本，按需繪製。深度佇列使用既有 `node.lock`。

`recognition_margin`／HTTP `margin` 仍是目前 UI／API 的設定契約，會接受與驗證，
但不傳入分類函式。分類先依 DINO threshold 選候選，再選 Lab 分數最高的參考圖。
辨識輸出的 `margin` 是不同候選分類的 Lab gap，僅供診斷，與設定值不同。

## NVIDIA Cat2Real 編碼介面

- 正式介面為 `prepare_image()`、`encode_with_descriptor()` 與 `encode_regions()`。
- `encode_object()` 用於圖庫與 `profile_gpu_pipeline.py` 的單張對照；
  使用 Cat2Real 置中白色補邊與 OpenCV 雙線性縮放、pooler descriptor。
- 候選框辨識直接使用批次 `encode_regions()`；保留批次切分、順序、pooler、
  預覽與無效描述向量測試。不提供逐張後備或 patch 平均描述向量。
- `preprocess_image()`、`patch_features()` 與相似度運算同時服務正式 encoder 與測試。
- `tests/encoder_stub.py` 是共用 CPU 替身；小型 Transformers／合成資料測試不代表
  部署模型數值驗證。正式固定 384 輸入與 FP32 pooler 行為保持原樣。

## 深度與影像輸出

`geometry/depth_bbox.py` 以 Open3D CPU RANSAC 擬合主平面並計算旋轉框。測試涵蓋傾斜平面、
非平面點雲的三軸及包覆範圍、離群點、方向歧義、退化回退，以及 ROS quaternion 與繪圖一致性。

影像輸出只有 ROS Image／MJPEG；結構化 ROS 發布、疊圖、Image 發布與 JPEG
轉換在背景執行。詳細生命週期見 [runtime.md](runtime.md)。

## 維護舊版程式

- 舊版的資源監控、多平面姿態輔助模組、H.264／WebRTC、`TrackedObjectRecognizer`、`prepare_object()`、`Encoder.encode()` 與 `run_dino_image()` 已移除。
- GPU ROI 使用 PyTorch CUDA 算子，平面擬合已移除舊 CUDA RANSAC 與 ctypes 包裝。NvDCF 仍須編譯原生橋接程式，詳見 [NvDCF 安裝](../../../../../docs/nvdcf-tracking.md#安裝與更新)。
- 歷史測試數據見[移入與驗證紀錄](../../../../../docs/few-shot-validation.md)。目前的指令與實機前提見[測試說明](../../../tests/README.md)。
