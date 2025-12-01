# MUJOCO上でROS2を使ってSO-101をVLAで動かす

1. pixi環境の初期化
    ```
    pixi init ros2-so101
    ```
1. `pixi.toml` の編集
1. lerobotをクローン
    ```
    git clone https://github.com/huggingface/lerobot.git
    ```
1. lerobotの `pyproject.toml` から `rerun-sdk` を削除
<!-- 1. `https://github.com/Pavankv92/lerobot_ws.git` をクローン
    ```
    git clone https://github.com/Pavankv92/lerobot_ws.git
    ``` -->
1. pixi install
    ```
    pixi install
    ```
1. `lerobot_ws/src/lerobot_mujoco/` を作成
1. 