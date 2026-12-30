# 平台支援範圍

| 平台 | few-shot-detection | Robotic Suite 新專案範本 |
| --- | --- | --- |
| Intel Linux | OpenVINO，預設 GPU，可[指定 CPU](getting_started.md#intel-cpu) | 提供環境設定，需實作推論 |
| NVIDIA Jetson Thor | Torch-TensorRT、PyTorch 與 NvDCF | 提供環境設定，需實作推論 |
| Qualcomm | 尚未實作 | 提供環境設定，需實作推論 |
| 通用 CPU 範例 | 請使用 Intel OpenVINO 的 CPU 設定執行實際辨識 | 僅計算 RGB 平均值的 MOCK 範例 |

[Suite 環境設定](environments.md)用來安裝依賴。若指定的裝置不可用，程式不會自動改用 CPU 或 MOCK。請在目標環境執行 `rsctl validate --config <平台設定檔> --require-runtime`，再做[實際推論測試](../applications/few_shot_detection/tests/README.md)。
