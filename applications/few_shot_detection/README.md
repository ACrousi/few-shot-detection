# Few-shot detection 應用程式

[首次執行](../../README.md) · [日常操作](../../docs/getting_started.md) · [模型建置](BUILD_GUIDE.md) · [測試與診斷](tests/README.md)

專案根目錄的指令會載入本應用的 [scripts](scripts/) 與平台環境。下表路徑相對於 `applications/few_shot_detection/`。

| 修改目的 | 位置 |
| --- | --- |
| 單張推論與 JSON 輸出 | [src/few_shot_detection](src/few_shot_detection/) |
| 單張推論的提示詞、門檻與圖庫 | [Intel](config/native-intel.yaml) · [NVIDIA](config/native.yaml) |
| 變更模型、裝置與執行方式 | [config/platforms](config/platforms/) · [平台架構](../../docs/platform-architecture.md) |
| 調整相機、ROS、偵測、追蹤與 3D 框 | [dinov3_cases.yaml](config/dinov3_cases.yaml) · [NvDCF](../../docs/nvdcf-tracking.md) |
| 修改圖庫比對、排程、ROS 或 Web | [程式導覽](src/dinov3_cases/README.md) |
| 下載與轉換模型 | [build_intel_models.py](build_intel_models.py) · [build_models.py](build_models.py) |

模型放在 `artifacts/`，參考圖放在 `data/gallery/<類別>/`。兩者均不納入 Git。安裝後可用 `FEW_SHOT_HOME` 指定設定、模型和圖庫的根目錄，預設為本應用目錄。

若要在已有相依套件的 Python 環境安裝原始碼，從專案根目錄執行以下指令。開發容器的 `./setup.sh` 已包含這一步。

```bash
python -m pip install -e packages/robotic_inference_sdk -e tools/rsctl -e applications/few_shot_detection
```
