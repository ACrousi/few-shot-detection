# Robotic Suite 舊版 API 遷移

現行介面見[啟動流程與設定](architecture.md)。移植既有應用時，依序更新下列項目。

| 舊版用法 | 現行做法 |
| --- | --- |
| `InferenceBackend`、backend registry、ORT／OpenVINO／TensorRT／QNN／mock 封裝 | 在平台的 `pipeline.py` 載入並執行模型 |
| `TensorSpec`、`ModelConfig`、`Capabilities` 與共用張量設定 | 由平台解析 YAML，驗證輸入、模型與裝置 |
| `PlatformProfile`、`PlatformProvider` 與各階段工廠 | 以 `platform` 和 `pipeline` 選定完整的執行模組 |
| `rsctl platform-check` | 改用 `rsctl validate --config platform.yaml`，載入實機模型時加上 `--require-runtime` |

更新 import、設定與[平台入口](application_development.md)後，請在目標機重新驗證。舊架構的[測試紀錄](validation.md)僅供追溯。
