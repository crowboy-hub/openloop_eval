#!/usr/bin/env python3
"""
验证机器人接口（实机端电脑运行；不发送控制命令）。

## 功能
- 验证左右臂 Polymetis 端口是否可连
- 验证是否能读取左右臂末端位姿（position + quaternion）
- 若配置了夹爪端口：验证是否能读取夹爪宽度

## 输入/输出格式

### 命令行输入（核心参数）
- `--robot-ip`：Polymetis 服务地址（同机一般 `localhost`）
- `--robot-port-left/right`：左右臂端口
- `--gripper-port-left/right`：左右夹爪端口（无夹爪可不关心结果）

### 输出（stdout）
- 打印 `[PASS]` / `[WARN]`，并输出左右臂位姿与夹爪宽度

## 举例
  python validate_robot_interfaces.py \\
    --robot-ip localhost \\
    --robot-port-left 50051 --robot-port-right 50053 \\
    --gripper-port-left 50052 --gripper-port-right 50054

## 实现步骤/思路
1) 解析 CLI 参数
2) 创建 `RobotInterface`（左右各一）
3) 调用 `get_ee_pose()` 读取位姿并打印
4) 若配置夹爪端口：创建 `GripperInterface` 并读取 width
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEPLOY_ROOT = Path(__file__).resolve().parents[1]
if str(DEPLOY_ROOT) not in sys.path:
    sys.path.insert(0, str(DEPLOY_ROOT))

from deploy_config import (  # noqa: E402
    GRIPPER_PORT_LEFT,
    GRIPPER_PORT_RIGHT,
    ROBOT_IP,
    ROBOT_PORT_LEFT,
    ROBOT_PORT_RIGHT,
)

try:
    from polymetis import GripperInterface, RobotInterface
except ImportError as e:
    raise RuntimeError(f"Polymetis import failed: {e}") from e


def main():
    parser = argparse.ArgumentParser(description="Validate robot interfaces without motion")
    parser.add_argument("--robot-ip", type=str, default=ROBOT_IP)
    parser.add_argument("--robot-port-left", type=int, default=ROBOT_PORT_LEFT)
    parser.add_argument("--robot-port-right", type=int, default=ROBOT_PORT_RIGHT)
    parser.add_argument("--gripper-port-left", type=int, default=GRIPPER_PORT_LEFT)
    parser.add_argument("--gripper-port-right", type=int, default=GRIPPER_PORT_RIGHT)
    args = parser.parse_args()

    robot_l = RobotInterface(ip_address=args.robot_ip, port=args.robot_port_left)
    robot_r = RobotInterface(ip_address=args.robot_ip, port=args.robot_port_right)

    l_pos, l_quat = robot_l.get_ee_pose()
    r_pos, r_quat = robot_r.get_ee_pose()
    print("[PASS] dual arm connected")
    print(f"[INFO] left pose pos={l_pos.cpu().numpy().tolist()} quat={l_quat.cpu().numpy().tolist()}")
    print(f"[INFO] right pose pos={r_pos.cpu().numpy().tolist()} quat={r_quat.cpu().numpy().tolist()}")

    if args.gripper_port_left is not None:
        try:
            gl = GripperInterface(ip_address=args.robot_ip, port=args.gripper_port_left)
            print(f"[PASS] left gripper width={float(gl.get_state().width):.4f}")
        except Exception as e:
            print(f"[WARN] left gripper failed: {e}")

    if args.gripper_port_right is not None:
        try:
            gr = GripperInterface(ip_address=args.robot_ip, port=args.gripper_port_right)
            print(f"[PASS] right gripper width={float(gr.get_state().width):.4f}")
        except Exception as e:
            print(f"[WARN] right gripper failed: {e}")


if __name__ == "__main__":
    main()
