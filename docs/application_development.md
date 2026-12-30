# 開發 Robotic Suite 應用

先依 [Suite 範例](suite-readme.md) 產生專案。參考 `platforms/cpu/pipeline.py` 的封裝方式，在目標平台目錄實作完整流程。

1. **建立入口。** 模組接受 `--config PATH`、`--check` 與 `--require-runtime`。其餘參數由應用定義。遇到不支援的裝置或執行環境時，回傳非零結束碼。
2. **解析設定。** [rsctl](architecture.md) 會傳入設定檔的絕對路徑。請以設定檔所在目錄解析相對模型路徑。
3. **管理資源。** 平台自行負責模型載入、緩衝區、執行緒安全和資源釋放。若 ROS 節點與模型在同一程序，可直接載入應用的具體實作。
4. **驗證結果。** 測試最終輸出及錯誤清理。前處理、精度、量化和裝置間資料搬移應保留參考結果，並在目標硬體執行實際推論。

要替現有 few-shot-detection 增加平台，請看[應用的共用介面](platform-architecture.md#新增平台)。
