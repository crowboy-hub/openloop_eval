#!/usr/bin/env python3
"""
验证“实机 -> 服务器”数据上行（实机端电脑运行；不执行机器人动作）。

## 功能
- 从实机读取：
  - 双臂末端位姿（position + quaternion）
  - 夹爪状态（宽度阈值转 0/1；无夹爪则忽略）
  - 两路相机图像（front_view / wrist_view）
- 将两路图像 JPEG 压缩并做 base64 编码
- 组装 `observation` JSON 并通过 socket 发送到推理 server

## 输入/输出格式

### 命令行输入（核心参数）
- 连接 server：
  - `--mode {local,ssh}`
  - `--server-host/--server-port`
  - `--timeout`
  - `--ssh-host/--ssh-user/--ssh-port/--ssh-key-path/--local-tunnel-port`（ssh 模式）
- 连接机器人：
  - `--robot-ip`
  - `--robot-port-left/right`
  - `--gripper-port-left/right`
- 相机与编码：
  - `--camera-config`（可选，覆盖默认 CAMERA_CONFIG）
  - `--image-quality`（JPEG 压缩质量）

### 发送给 server 的 JSON（逐行，以 '\\n' 分隔）
`observation` 格式：
  {
    "type": "observation",
    "images": {"front_view": "<b64_jpg>", "wrist_view": "<b64_jpg>"},
    "poses_left":  [[x,y,z,qx,qy,qz,qw]],
    "grippers_left": [[g]],
    "poses_right": [[x,y,z,qx,qy,qz,qw]],
    "grippers_right": [[g]]
  }

### 输出（stdout）
- 打印 `[PASS] observation sent`，并输出发送字节数与 base64 字符长度

## 举例（SSH 模式）
  python validate_robot_to_server_upload.py --mode ssh \\
    --server-port 8007 --ssh-host <GPU_IP> --ssh-user <USER> --ssh-key-path <KEY> \\
    --robot-ip localhost --robot-port-left 50051 --robot-port-right 50053

## 实现步骤/思路
1) 解析 CLI 参数
2) 如为 ssh：建立 `ssh -L` 隧道
3) 连接 Polymetis（读取双臂位姿/夹爪）
4) 通过 `CameraManager` 启动相机并抓取一帧
5) JPEG+base64 编码，组装 observation
6) socket 发送 observation（本脚本不接收动作，也不执行动作）
7) 清理资源：关闭 socket/停止隧道/停止相机
"""

from __future__ import annotations

import argparse
import base64
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

DEPLOY_ROOT = Path(__file__).resolve().parents[1]
if str(DEPLOY_ROOT) not in sys.path:
    sys.path.insert(0, str(DEPLOY_ROOT))
if str(DEPLOY_ROOT / "robot_inference") not in sys.path:
    sys.path.insert(0, str(DEPLOY_ROOT / "robot_inference"))
if str(DEPLOY_ROOT / "robot_inference" / "control") not in sys.path:
    sys.path.insert(0, str(DEPLOY_ROOT / "robot_inference" / "control"))

from deploy_config import (  # noqa: E402
    BUFFER_SIZE,
    CAMERA_CONFIG,
    ENCODING,
    GRIPPER_PORT_LEFT,
    GRIPPER_PORT_RIGHT,
    IMAGE_QUALITY,
    ROBOT_IP,
    ROBOT_PORT_LEFT,
    ROBOT_PORT_RIGHT,
    RUN_MODE,
    SERVER_PORT,
    SOCKET_TIMEOUT,
    SSH_HOST,
    SSH_KEY_NAME,
    SSH_PORT,
    SSH_USER,
)
from cameras import CameraManager  # noqa: E402

try:
    from polymetis import GripperInterface, RobotInterface
except ImportError as e:
    raise RuntimeError(f"Polymetis import failed: {e}") from e


def _default_ssh_key_path() -> str:
    p = DEPLOY_ROOT / "robot_inference" / "keys" / SSH_KEY_NAME
    if not p.exists():
        raise FileNotFoundError(f"SSH key not found: {p}")
    return str(p)


class SSHTunnel:
    def __init__(self, ssh_host: str, ssh_user: str, ssh_port: int, ssh_key_path: str, remote_port: int, local_port: int):
        self.ssh_host = ssh_host
        self.ssh_user = ssh_user
        self.ssh_port = ssh_port
        self.ssh_key_path = ssh_key_path
        self.remote_port = remote_port
        self.local_port = local_port
        self.proc: Optional[subprocess.Popen] = None

    def start(self):
        cmd = [
            "ssh",
            "-i",
            self.ssh_key_path,
            "-p",
            str(self.ssh_port),
            "-L",
            f"{self.local_port}:127.0.0.1:{self.remote_port}",
            "-N",
            f"{self.ssh_user}@{self.ssh_host}",
        ]
        self.proc = subprocess.Popen(cmd)
        time.sleep(1.2)

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            self.proc.wait(timeout=5)
            self.proc = None


def _read_state(robot: RobotInterface, gripper: Optional[GripperInterface]):
    pos, quat = robot.get_ee_pose()
    pos = pos.cpu().numpy().astype(np.float32)
    quat = quat.cpu().numpy().astype(np.float32)
    grip = 1.0
    if gripper is not None:
        try:
            width = float(gripper.get_state().width)
            grip = 1.0 if width > 0.04 else 0.0
        except Exception:
            grip = 1.0
    return np.concatenate([pos, quat]).tolist(), [grip]


def _load_camera_config(camera_config_path: Optional[str]):
    if not camera_config_path:
        return CAMERA_CONFIG
    import json

    with open(camera_config_path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    return obj["cameras"] if isinstance(obj, dict) and "cameras" in obj else obj


def _make_observation(args) -> dict:
    robot_l = RobotInterface(ip_address=args.robot_ip, port=args.robot_port_left)
    robot_r = RobotInterface(ip_address=args.robot_ip, port=args.robot_port_right)

    grip_l = None
    grip_r = None
    try:
        grip_l = GripperInterface(ip_address=args.robot_ip, port=args.gripper_port_left)
    except Exception:
        pass
    try:
        grip_r = GripperInterface(ip_address=args.robot_ip, port=args.gripper_port_right)
    except Exception:
        pass

    cam_cfg = _load_camera_config(args.camera_config)
    cam_mgr = CameraManager(cameras_config=cam_cfg)
    start_ret = cam_mgr.start_all()
    if not any(start_ret.values()):
        raise RuntimeError(f"All cameras failed to start: {start_ret}")
    frames = cam_mgr.read_all_frames(parallel=True)
    cam_mgr.stop_all()

    if "front_view" not in frames or "wrist_view" not in frames:
        raise RuntimeError("camera names must include front_view and wrist_view")
    front = frames["front_view"]["color"]
    wrist = frames["wrist_view"]["color"]
    if front is None or wrist is None:
        raise RuntimeError("front/wrist frame is None")

    _, front_jpg = cv2.imencode(".jpg", front, [cv2.IMWRITE_JPEG_QUALITY, args.image_quality])
    _, wrist_jpg = cv2.imencode(".jpg", wrist, [cv2.IMWRITE_JPEG_QUALITY, args.image_quality])

    pose_l, g_l = _read_state(robot_l, grip_l)
    pose_r, g_r = _read_state(robot_r, grip_r)
    return {
        "type": "observation",
        "images": {
            "front_view": base64.b64encode(front_jpg).decode("utf-8"),
            "wrist_view": base64.b64encode(wrist_jpg).decode("utf-8"),
        },
        "poses_left": [pose_l],
        "grippers_left": [g_l],
        "poses_right": [pose_r],
        "grippers_right": [g_r],
    }


def main():
    parser = argparse.ArgumentParser(description="Validate robot->server observation upload")
    parser.add_argument("--mode", choices=["local", "ssh"], default=RUN_MODE)
    parser.add_argument("--timeout", type=float, default=SOCKET_TIMEOUT)
    parser.add_argument("--server-host", type=str, default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=SERVER_PORT)
    parser.add_argument("--robot-ip", type=str, default=ROBOT_IP)
    parser.add_argument("--robot-port-left", type=int, default=ROBOT_PORT_LEFT)
    parser.add_argument("--robot-port-right", type=int, default=ROBOT_PORT_RIGHT)
    parser.add_argument("--gripper-port-left", type=int, default=GRIPPER_PORT_LEFT)
    parser.add_argument("--gripper-port-right", type=int, default=GRIPPER_PORT_RIGHT)
    parser.add_argument("--image-quality", type=int, default=IMAGE_QUALITY)
    parser.add_argument("--camera-config", type=str, default=None, help="Path to camera config json")
    parser.add_argument("--ssh-host", type=str, default=SSH_HOST)
    parser.add_argument("--ssh-user", type=str, default=SSH_USER)
    parser.add_argument("--ssh-port", type=int, default=SSH_PORT)
    parser.add_argument("--ssh-key-path", type=str, default=None)
    parser.add_argument("--local-tunnel-port", type=int, default=None)
    args = parser.parse_args()

    tunnel = None
    target_host = args.server_host
    target_port = args.server_port
    if args.mode == "ssh":
        ssh_key_path = args.ssh_key_path or _default_ssh_key_path()
        local_tunnel_port = args.local_tunnel_port or args.server_port
        tunnel = SSHTunnel(
            ssh_host=args.ssh_host,
            ssh_user=args.ssh_user,
            ssh_port=args.ssh_port,
            ssh_key_path=ssh_key_path,
            remote_port=args.server_port,
            local_port=local_tunnel_port,
        )
        target_host = "127.0.0.1"
        target_port = local_tunnel_port
        print(f"[INFO] start ssh tunnel localhost:{local_tunnel_port} -> {args.ssh_host}:{args.server_port}")
        tunnel.start()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(args.timeout)
    try:
        sock.connect((target_host, target_port))
        obs = _make_observation(args)
        payload = (json.dumps(obs) + "\n").encode(ENCODING)
        sock.sendall(payload)
        print(
            "[PASS] observation sent,"
            f" bytes={len(payload)}, front_b64={len(obs['images']['front_view'])},"
            f" wrist_b64={len(obs['images']['wrist_view'])}"
        )
    finally:
        sock.close()
        if tunnel is not None:
            tunnel.stop()


if __name__ == "__main__":
    main()
