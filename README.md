# ROS2 + MUJOCO + LeRobot + SmolVLA

ROS2を使ってMUJOCO上でSO-101をSmolVLAで動かす (on Mac)

1. pixiのインストール
    ```
    brew install pixi
    ```
1. リポジトリのクローン
    ```shell
    git clone https://github.com/FumitakaIwaki/ros2-so101-mujoco.git
    ```
1. lerobotをクローン
    ```shell
    git clone https://github.com/huggingface/lerobot.git
    ```
1. lerobotの `pyproject.toml` から `rerun-sdk` を削除
    ```shell
    ...
    "draccus==0.10.0", # TODO: Remove ==
    "gymnasium>=1.1.1,<2.0.0",
    # "rerun-sdk>=0.24.0,<0.27.0", <-- ここをコメントアウト
    ...
    ```
1. pixi install
    ```shell
    pixi install
    ```
1. ビルド
    ```
    pixi run build 
    ```
1. MUJOCOノードの起動
    ```
    pixi run launch-mujoco
    ```
1. SmolVLAノードの起動
    ```
    pixi run launch-vla
    ```