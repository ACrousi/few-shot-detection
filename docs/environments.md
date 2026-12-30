# Robotic Suite 部署環境

[Suite 範例](suite-readme.md) · [平台支援](platform_support.md) · [few-shot-detection 開發容器](getting_started.md)

本頁示範用 `rsctl` 管理新應用。每個應用註冊一個 Python 虛擬環境，同一應用內的模型共用依賴。若模型需要互相衝突的版本，請拆成獨立環境與程序。

## 安裝工具

在專案根目錄執行一次。工具環境與應用環境分開，新終端需重新設定 `PATH`。

```bash
python3 -m venv .tools-venv
.tools-venv/bin/python -m pip install ./packages/robotic_inference_sdk ./tools/rsctl
export PATH="$PWD/.tools-venv/bin:$PATH"
```

以下兩種方式擇一。兩者都用 `--mock` 安裝 CPU 範例的依賴，此選項不會改寫應用的模型設定。

## 方式一：純 Python

```bash
rsctl init --name my_perception_demo --destination generated
rsctl env create --platform intel --path .envs/perception --sdk packages/robotic_inference_sdk --mock
rsctl install my_perception_demo --venv .envs/perception --source generated/my_perception_demo
rsctl env check --path .envs/perception
rsctl run my_perception_demo --venv .envs/perception -- --config "$PWD/generated/my_perception_demo/config/default.yaml"
```

## 方式二：ROS 2 工作區

使用與 ROS 相容的系統 Python。`rosdep` 處理系統依賴，`rsctl install --ros-workspace` 呼叫系統的 colcon 建置套件，並將安裝路徑註冊到應用環境。

```bash
source /opt/ros/jazzy/setup.bash
rsctl init --name my_perception_demo --destination robot_ws/src
rosdep install --from-paths robot_ws/src --ignore-src -r -y
rsctl env create --platform intel --path .envs/perception --python /usr/bin/python3 --sdk packages/robotic_inference_sdk --mock
rsctl install my_perception_demo --venv .envs/perception --ros-workspace robot_ws
rsctl run my_perception_demo --venv .envs/perception -- --config "$PWD/robot_ws/src/my_perception_demo/config/default.yaml"
```

註冊時，工作區必須只有一個符合名稱的來源套件，並含有可執行的 `__main__.py`。請保留 colcon 預設的獨立安裝目錄，合併安裝目錄目前不受支援。

也可透過 ROS launch 指定解譯器。此範例印出一次 MOCK 結果後結束。若需要在 ROS 節點內執行，另見 `perception_node.launch.py`，需自行確認 Python 與 ROS 函式庫相容。

```bash
source robot_ws/install/setup.bash
ros2 launch my_perception_demo perception.launch.py venv_python:="$PWD/.envs/perception/bin/python"
```

`rsctl run` 使用虛擬環境的 `python -I`，忽略外部 `PYTHONPATH` 和使用者套件，並載入已註冊的 colcon 安裝路徑。應用參數放在 `--` 後面，結束碼由應用決定。直接執行 Python 則會繼承目前終端的搜尋路徑。

## 改用目標平台

建立實際的 Intel 環境時，省略 `--mock` 並選用新路徑。

```bash
rsctl env create --platform intel --path .envs/intel-app --python /usr/bin/python3 --sdk packages/robotic_inference_sdk
```

- `--platform` 選擇[依賴清單](../deployment/requirements/)。Intel 會安裝 OpenVINO。NVIDIA 的 JetPack、CUDA、TensorRT 與 Qualcomm 的 QNN／QAIRT 需另外準備。
- `--requirements` 可指定目標機驗證過的依賴檔，內含的相對路徑以原始檔案位置為準。
- `--sdk` 接受本機 SDK 原始碼目錄或 wheel。`--python` 指定的解譯器需符合平台的最低版本。
- `rsctl env check` 檢查 Python 隔離、依賴和架構。檢查失敗回傳 1，指令或設定錯誤回傳 2。實際模型需在應用環境執行[平台驗證](architecture.md#指令與責任)。

## 保存與重建

`env create` 不覆寫既有目錄。建立失敗時會留下未完成的環境供檢查，排除問題後請改用新路徑。交付前可另存環境資料和套件清單。

```bash
mkdir -p deployment-locks/perception
cp .envs/perception/{requirements.lock.txt,requirements.requested.txt,robotic-suite-env.json} deployment-locks/perception/
```

`requirements.lock.txt` 來自 `pip freeze --all`，可能含有本機來源路徑。請一併保存對應平台的 wheel，重建前更新路徑。`rsctl` 會拒絕搬移過的環境，請在目標機重建。驅動、系統函式庫與硬體 SDK 仍由主機管理。

延伸閱讀可參考 [Python venv](https://docs.python.org/3.12/library/venv.html) 與 [ROS 2 Python 套件指南](https://docs.ros.org/en/jazzy/How-To-Guides/Using-Python-Packages.html)。
