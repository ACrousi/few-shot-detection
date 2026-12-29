# dinov3_cases 程式導覽

目前部署入口是 `ros/node.py:main`，使用 SAM3 找候選物件，再以 DINOv3 特徵與 Lab 色彩直方圖比對圖庫。HTTP 網頁與 ROS 訂閱共用同一個節點狀態。

平台選擇、介面與 YAML 設定見[平台架構](../../../../docs/platform-architecture.md)。

## 資料流程

1. `ros/node.py` 依 `platform_config` 選定平台，宣告該平台的追蹤參數，再呼叫 `run_live()`。單張辨識透過 `configure()` 與 `infer()` 執行。
2. `ros/live_inference.py` 排程偵測與辨識。NVIDIA 使用 SAM3 子程序和 Cat2Real，Intel 在同一程序中執行 EfficientSAM3 與 DINOv3。
3. `tracking/async_tracker.py` 依 `grounding_detection_interval` 控制背景偵測。設為 0 時，每當背景空閒且有新影格就能啟動。前景持續追蹤，NVIDIA 使用 NvDCF，Intel 使用 NanoTrack。背景在偵測原圖初始化追蹤器，補追到共同影格後先交接框，DINO 稍後更新仍屬於該次偵測的物件標籤。
4. `tracking/identities.py` 平滑候選框並在共同影格關聯公開身分。追蹤器內部的 `tracker_id` 用來綁定分類，公開的 `track_id` 則延續跨偵測回合的幾何關聯。
5. `recognition/gallery_matching.py` 使用平台提供的特徵運算建立圖庫，先以 `recognition_threshold` 篩選 DINO cosine 分數，再選取 Lab 相似度最高的合格參考圖。沒有合格參考圖時標記為 `unknown`。
6. `geometry/async_bbox3d.py` 獨立排程背景深度工作，透過 `geometry/depth_bbox.py` 計算中心、尺寸與旋轉；每張新處理的 RGB 影格都提交背景量測，忙碌時只保留一份最新待算輸入；同一影格重跑不重複提交。ROS 發布和疊圖各用獨立 worker，待處理輸出只保留最新一份；共享影格池滿時，先釋放尚未開始的舊疊圖工作，讓新推論繼續。
7. `recognition/diagnostics.py` 在網頁要求時才產生物件診斷圖；`api/visualization.py` 負責 2D／3D 疊圖。

## 修改位置

### SAM3 區域過濾

`config/dinov3_cases.yaml` 的 `sam3_roi_width`、`sam3_roi_height`、
`sam3_roi_center_x`、`sam3_roi_center_y` 指定相機原圖像素範圍。
寬／高 `0` 代表該軸不限，兩者皆 `0` 停用過濾；中心 `-1` 跟隨畫面中點，
中心 `0` 為有效的左／上邊座標。超出畫面的區域取與原圖的交集。
SAM3 bbox 必須完整位於區域內才交給後續辨識；追蹤框移出區域後也不輸出。
完整影像、2D bbox 原圖座標、3D 深度與影像輸出皆維持原樣，上傳目標圖片不套用相機區域。

網頁 **Recognition settings → SAM3 region** 可即時調整四個參數，
按 **Apply region** 生效並清除舊結果；重啟後使用 YAML 初始值。
**Preview crop area** 只在目前瀏覽器的完整相機辨識畫面上疊半透明框，保留 bbox。
輸入時可先預覽尚未套用的值。預覽依原始相機尺寸、輸出影像尺寸和
`object-fit: contain` 留白換算位置，視窗改變大小時同步更新；不修改 ROS 影像或其他觀看者的畫面。

| 要修改的功能 | 主要檔案 |
| --- | --- |
| ROS 共用參數與驗證 | `config.py` |
| ROS 輸入、排程、發布 | `ros/node.py`、`ros/live_inference.py` |
| 網頁設定／來源切換與結果失效 | `live_state.py` |
| 分類分數、unknown 規則、單次辨識 | `recognition/gallery_matching.py` |
| 平台模型、追蹤器選擇與參數 | `platforms/intel/pipeline.py`、`platforms/nvidia/pipeline.py` |
| 偵測間隔、背景補追與交接 | `tracking/async_tracker.py` |
| 平台追蹤實作 | `platforms/nvidia/nvdcf.py`、`platforms/intel/nanotrack.py` |
| 背景 3D 框間隔、快取、深度與旋轉 | `geometry/async_bbox3d.py`、`geometry/depth_bbox.py` |
| 圖庫路徑驗證、支援格式、檔案列舉、讀圖 | `recognition/gallery_files.py` |
| HTTP 狀態與辨識操作 | `api/routes.py` |
| 圖庫上傳、相機裁切、HSV 去背 | `api/image_manager.py`、`recognition/images.py` |
| 診斷圖與比較參考圖 | `recognition/diagnostics.py` |
| 網頁互動與外觀 | `api/static/`、`api/templates/` |


測試命令見 [測試說明](../../tests/README.md)。

## 詳細說明

- [執行流程、生命週期、計時與 ROS Image／MJPEG](docs/runtime.md)
- [3D 深度框、點雲篩選、2D 邊界擬合與背景量測](docs/depth-bbox.md)
- [維護狀態與相容性](docs/maintenance.md)

`live_state.py` 集中網頁造成的辨識狀態更新；呼叫端必須持有
`node.lock`，並在更新前完成參數驗證或圖片解碼。更新設定／來源與
遞增 `generation` 必須在同一個鎖定區段內完成，避免發布舊工作的結果。


編碼介面統一為 `prepare_image()`、`encode_with_descriptor()` 與
`encode_regions()`。圖庫與單張效能診斷仍使用 `encode_object()`；
候選框辨識直接使用批次 `encode_regions()`。前處理使用 Cat2Real 置中補白與
OpenCV 雙線性縮放，分類描述向量使用 pooler 輸出；不再支援舊 `encode()`、
patch 平均向量後備路徑、`prepare_object()` 或 `run_dino_image()`。
