# NVIDIA DeepStream NvDCF 追蹤

NVIDIA 的 `standard` 與 `efficient` 即時流程都使用 GPU NvDCF。Intel 使用 NanoTrack。單張推論不啟動追蹤器。

## 安裝與更新

在 Jetson Thor 主機的專案根目錄執行 `./start.sh --platform nvidia --setup`。此指令會建置含 DeepStream 9.1 的 `few-shot-detection-nvdcf:local` 映像，啟動容器並執行 `./setup.sh nvidia`。已有模型可沿用。

在已有 DeepStream 9.1、CUDA 13 開發工具、CMake 3.24 以上及 C++ 編譯器的容器內，直接執行 `./setup.sh nvidia` 即可。若只修改了原生程式，可在容器內執行以下指令。

```bash
app=applications/few_shot_detection
cmake -S "$app/native" -B "$app/build/nvdcf" -DCMAKE_BUILD_TYPE=Release
cmake --build "$app/build/nvdcf" --parallel
source "$app/scripts/runtime_env.sh"
python "$app/tests/check_nvdcf.py"
```

`--env-only` 只更新 Python 環境。即時服務啟動前會檢查 `artifacts/nvdcf/nvdcf_bridge`、DeepStream 追蹤函式庫與設定檔。若缺少 SDK，請重建 NVIDIA 映像。

## 參數

路徑相對於 `applications/few_shot_detection` 或 `FEW_SHOT_HOME`。修改後重啟服務。

| 設定檔 | 參數 | 部署值 | 用途 |
| --- | --- | --- | --- |
| [dinov3_cases.yaml](../applications/few_shot_detection/config/dinov3_cases.yaml) | `nvdcf_config` | `config/nvdcf.yaml` | DeepStream OpenCV YAML 設定檔 |
| 同上 | `tracker_width`、`tracker_height` | 640 × 384 | 固定追蹤尺寸，兩者皆須為 32 到 4096 之間的 32 倍數 |
| 同上 | `tracker_max_missed_seconds` | 0.5 | 保留失追物件公開 ID 的秒數，期間隱藏舊框 |
| [nvdcf.yaml](../applications/few_shot_detection/config/nvdcf.yaml) | `TargetManagement.minTrackerConfidence` | 0.2 | 低於此值立即隱藏，與 SAM3 偵測及 DINO 辨識門檻分開設定 |
| 同上 | `TargetManagement.maxTargetsPerStream` | 150 | 每個追蹤器的原生目標容量 |
| 同上 | `TargetManagement.maxShadowTrackingAge` | 30 | 原生追蹤器保留失追目標的影格數，公開 ID 另受上述秒數限制 |

## 交接與診斷

- SAM3 偵測到物件時會建立一個多物件追蹤器。空結果會直接交接，省去建立 GPU 子程序的時間。Python 透過共享記憶體傳遞整張 RGB，獨立子程序使用 CUDA 縮放及轉換 RGBA，隔離 DeepStream 與 Python 環境的 TensorRT 函式庫。
- 前景持續追蹤，背景先將候選框補追至同一影格，再交接公開的 `track_id`。DINO 回傳時只更新對應物件的分類。原生 `tracker_id` 僅在所屬追蹤器內有效。
- SAM3 結果交接時，未配對的舊框立即消失，即使 NvDCF 仍對背景給出高信心。寬限期間只保留身分資料供 SAM3 重新配對。若 SAM3 偶爾漏偵測，框可能短暫消失。實際撤框延遲受偵測間隔和模型耗時影響。
- 邊界框映射回原圖 XYXY。追蹤輸出含 `tracker_confidence`。網頁與 ROS 耗時欄位為 `nvdcf_ms`，追蹤後端為 `nvdcf`。
- 若追蹤子程序意外中止，服務會回報錯誤並要求重新偵測。可從錯誤尾端查看原生程式的診斷訊息。

`check_nvdcf.py` 使用合成 RGB 在 GPU 檢查移動、遮擋、空偵測、重複影格與來源尺寸切換。完整驗證請在模型已就緒的容器執行 `./verify.sh --hardware`，包含 ROS／HTTP 和 SAM3／DINO 阻塞時的追蹤交接。
