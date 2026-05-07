#!/usr/bin/env python3
"""
验证相机与关键配置（实机端电脑运行；不控制机器人动作）。

## 功能
1) 配置完整性检查（快速发现“还没填”的占位符）
   - camera serial 是否仍包含 `TODO_REPLACE`
   - checkpoint_dir 是否仍是模板路径
   - task_prompt 是否为空
2) 相机可用性检查
   - 启动相机，读取一帧
   - 必须能读到 `front_view` 与 `wrist_view`

## 输入/输出格式

### 命令行输入（核心参数）
- `--camera-config`：相机配置 json 路径（覆盖 deploy_config 默认）
- `--checkpoint-dir`：用于占位符检查（不加载模型）
- `--ssh-host`：用于占位符检查（提示你是否仍在用默认值）
- `--task-prompt`：用于占位符检查

### 输出（stdout）
- `[WARN]`：发现可能未配置项
- `[PASS]`：相机成功读帧并输出 shape

## 举例
  python validate_cameras_and_config.py \\
    --camera-config ./robot_inference/control/cameras/camera_config.json \\
    --checkpoint-dir /abs/path/to/checkpoint \\
    --task-prompt "Pick up the orange and put it into the bowl."

## 实现步骤/思路
1) 解析 CLI 参数，并读取 camera-config（若提供）
2) 对关键字段做字符串级快速检查（占位符）
3) 通过 `CameraManager` 启动相机并读取一帧
4) 校验 `front_view/wrist_view` 均非 None
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEPLOY_ROOT = Path(__file__).resolve().parents[1]
if str(DEPLOY_ROOT) not in sys.path:
    sys.path.insert(0, str(DEPLOY_ROOT))
if str(DEPLOY_ROOT / "robot_inference" / "control") not in sys.path:
    sys.path.insert(0, str(DEPLOY_ROOT / "robot_inference" / "control"))

from deploy_config import CAMERA_CONFIG, CHECKPOINT_DIR, SSH_HOST, TASK_PROMPT  # noqa: E402
from cameras import CameraManager  # noqa: E402


def _check_placeholders(checkpoint_dir: str, ssh_host: str, task_prompt: str, camera_config_str: str):
    issues = []
    if "TODO_REPLACE" in camera_config_str:
        issues.append("CAMERA_CONFIG serial_number still contains TODO_REPLACE_*")
    if checkpoint_dir.strip() == "/path/to/your/pi05_double_lora/checkpoint":
        issues.append("CHECKPOINT_DIR not configured")
    if ssh_host.strip() == "115.190.134.186":
        issues.append("SSH_HOST still default, confirm this is correct")
    if not task_prompt.strip():
        issues.append("TASK_PROMPT is empty")
    return issues


def main():
    parser = argparse.ArgumentParser(description="Validate camera streams and config placeholders")
    parser.add_argument("--camera-config", type=str, default=None, help="Path to camera config json")
    parser.add_argument("--checkpoint-dir", type=str, default=CHECKPOINT_DIR)
    parser.add_argument("--ssh-host", type=str, default=SSH_HOST)
    parser.add_argument("--task-prompt", type=str, default=TASK_PROMPT)
    args = parser.parse_args()

    if args.camera_config:
        import json

        with open(args.camera_config, "r", encoding="utf-8") as f:
            obj = json.load(f)
        cam_cfg = obj["cameras"] if isinstance(obj, dict) and "cameras" in obj else obj
    else:
        cam_cfg = CAMERA_CONFIG

    issues = _check_placeholders(
        checkpoint_dir=args.checkpoint_dir,
        ssh_host=args.ssh_host,
        task_prompt=args.task_prompt,
        camera_config_str=str(cam_cfg),
    )
    if issues:
        print("[WARN] config issues detected:")
        for x in issues:
            print(f"  - {x}")
    else:
        print("[PASS] basic config placeholders check passed")

    cam_mgr = CameraManager(cameras_config=cam_cfg)
    ret = cam_mgr.start_all()
    print(f"[INFO] camera start result: {ret}")
    frames = cam_mgr.read_all_frames(parallel=True)
    cam_mgr.stop_all()

    for name in ("front_view", "wrist_view"):
        color = frames.get(name, {}).get("color")
        if color is None:
            raise RuntimeError(f"[FAIL] {name} frame is None")
        print(f"[PASS] {name} frame shape={tuple(color.shape)}")


if __name__ == "__main__":
    main()
