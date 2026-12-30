# Robotic Suite 開發工具

若要執行現有的辨識應用，請從 [few-shot-detection 首頁](../README.md) 開始。本頁供建立新應用或維護共用工具的開發者使用。

[SDK](../packages/robotic_inference_sdk/) 讀取 YAML 並啟動指定的 Python 模組。[rsctl](../tools/rsctl/) 提供範本、環境管理和驗證指令。每個平台自行處理模型與資料傳輸。

## 建立 CPU 範例

在 Python 虛擬環境中，從專案根目錄執行。

```bash
python -m pip install -e 'packages/robotic_inference_sdk[test]' -e tools/rsctl
rsctl init --name my_demo --destination generated
python -m pip install -e generated/my_demo
rsctl validate --config generated/my_demo/config/default.yaml
rsctl pipeline-run --config generated/my_demo/config/default.yaml
```

範例標示為 **MOCK**，只計算 RGB 平均值。範本的 Intel、NVIDIA 和 Qualcomm 入口需要自行實作。現有辨識應用已實作 Intel 與 NVIDIA，詳見[平台支援範圍](platform_support.md)。

## 開發參考

- [啟動流程與設定](architecture.md) · [開發新應用](application_development.md) · [管理部署環境](environments.md)
- [舊版 API 遷移](platform-pipelines.md) · [Suite 歷史驗證紀錄](validation.md)
