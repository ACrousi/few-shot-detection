# Robotic Suite 啟動流程

[Suite 範例](suite-readme.md) · [應用開發](application_development.md) · [few-shot-detection 平台實作](platform-architecture.md)

Suite 讀取設定檔，啟動一個平台模組。平台負責前處理、模型、後處理、記憶體、排程與資源釋放。中間張量留在平台內部，平台可自行決定是否使用子程序。

## 平台設定

SDK 需要 `platform` 和 `pipeline`。後者是會被執行的 Python 模組，請只使用可信任的設定。其他欄位由平台驗證。以下範例省略了模型與裝置設定。

```yaml
platform: nvidia
pipeline: my_app.platforms.nvidia.pipeline
```

## 指令與責任

| 指令 | 檢查或執行的內容 |
| --- | --- |
| `rsctl env check --path .envs/perception` | 檢查 Python 隔離、相依套件與架構 |
| `rsctl validate --config platform.yaml` | 呼叫平台模組的 `--check` |
| `rsctl validate --config platform.yaml --require-runtime` | 要求平台實際檢查模型和執行環境 |
| `rsctl pipeline-run --config platform.yaml -- --image sample.png` | 將 `--` 後的參數交給平台，回傳平台程序的結束碼 |

實際可用的推論參數取決於平台。模型載入、數值驗證及錯誤時的清理都由平台實作。舊版 backend 使用者請參考[遷移說明](platform-pipelines.md)。
