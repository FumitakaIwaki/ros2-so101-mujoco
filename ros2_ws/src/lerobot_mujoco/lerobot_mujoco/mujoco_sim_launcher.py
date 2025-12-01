#!/usr/bin/env python3

import os
import sys
from pathlib import Path
import shutil

# スクリプトのディレクトリを取得
SCRIPT_DIR = Path(__file__).resolve().parent

# mjpythonのパスを検索
WORKSPACE_ROOT = None
CURRENT_DIR = Path.cwd()
while CURRENT_DIR != Path("/"):
    if (CURRENT_DIR / ".pixi").is_dir():
        WORKSPACE_ROOT = CURRENT_DIR
        break
    CURRENT_DIR = CURRENT_DIR.parent

# mjpythonを探す（優先順位順）
MJPYTHON = None
if WORKSPACE_ROOT and (WORKSPACE_ROOT / ".pixi" / "envs" / "default" / "bin" / "mjpython").is_file():
    MJPYTHON = str(WORKSPACE_ROOT / ".pixi" / "envs" / "default" / "bin" / "mjpython")
elif shutil.which("mjpython"):
    MJPYTHON = "mjpython"
elif (Path.home() / ".pixi" / "envs" / "default" / "bin" / "mjpython").is_file():
    MJPYTHON = str(Path.home() / ".pixi" / "envs" / "default" / "bin" / "mjpython")
else:
    print("❌ エラー: mjpythonが見つかりません")
    print("   MuJoCoがインストールされているか確認してください")
    print(f"   現在のディレクトリ: {Path.cwd()}")
    print(f"   ワークスペースルート: {WORKSPACE_ROOT}")
    sys.exit(1)

print("🚀 MuJoCo Simulationを起動中...")
print(f"   mjpython: {MJPYTHON}")
print(f"   script: {SCRIPT_DIR / 'mujoco_sim.py'}")
print("")

# mjpythonでスクリプトを実行
script_path = str(SCRIPT_DIR / "mujoco_sim.py")
os.execv(MJPYTHON, [MJPYTHON, script_path] + sys.argv[1:])

