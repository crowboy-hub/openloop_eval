#!/usr/bin/env python3
"""
验证“服务器 -> 实机客户端”下行能力（实机端电脑运行；严格不执行动作）。

## 功能
- 采集一帧真实 observation（相机 + 双臂位姿/夹爪）
- 发送到推理 server
- 接收 `action_sequence`（14D chunk）
- 仅打印动作统计信息（shape / 第一帧 action），**不调用任何机器人运动控制接口**

## 输入/输出格式

### 命令行输入（核心参数）
- 连接 server：
  - `--mode {local,ssh}`
  - `--server-host/--server-port`
  - `--timeout`
  - `--ssh-host/--ssh-user/--ssh-port/--ssh-key-path/--local-tunnel-port`（ssh 模式）
- 连接机器人/相机（用于生成真实 observation）：
  - `--robot-ip`
  - `--robot-port-left/right`
  - `--gripper-port-left/right`
  - `--camera-config`
  - `--image-quality`

### 发送给 server 的 JSON（逐行，以 '\\n' 分隔）
`observation`：
  {
    "type": "observation",
    "images": {"front_view": "<b64_jpg>", "wrist_view": "<b64_jpg>"},
    "poses_left":  [[x,y,z,qx,qy,qz,qw]],
    "grippers_left": [[g]],
    "poses_right": [[x,y,z,qx,qy,qz,qw]],
    "grippers_right": [[g]]
  }

### 从 server 接收的 JSON
`action_sequence`：
  {"type": "action_sequence", "actions": [[...14 floats...], ...]}

### 输出（stdout）
- `[PASS] action_sequence received ...`
- `actions shape=(T,14)` 等信息
- `[SAFE] no motion command has been sent to robot`

## 举例（SSH 模式）
  python validate_server_to_robot_no_motion.py --mode ssh \\
    --server-port 8007 --ssh-host <GPU_IP> --ssh-user <USER> --ssh-key-path <KEY> \\
    --robot-ip localhost --robot-port-left 50051 --robot-port-right 50053

## 实现步骤/思路
1) 解析 CLI 参数
2) 如为 ssh：建立 `ssh -L` 隧道
3) 读取相机帧与双臂位姿，构造 observation（JPEG+base64）
4) socket 发送 observation，等待并解析 action_sequence
5) 打印动作信息并退出（不执行动作）
6) 清理：关闭 socket/停止隧道/停止相机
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

    front = frames.get("front_view", {}).get("color")
    wrist = frames.get("wrist_view", {}).get("color")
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


def _recv_json(sock: socket.socket, timeout: float) -> Optional[dict]:
    sock.settimeout(timeout)
    buf = b""
    while True:
        chunk = sock.recv(BUFFER_SIZE)
        if not chunk:
            return None
        buf += chunk
        if b"\n" in buf:
            line, _ = buf.split(b"\n", 1)
            return json.loads(line.decode(ENCODING))


def main():
    parser = argparse.ArgumentParser(description="Validate server->robot response without motion")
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
        t0 = time.time()
        sock.sendall((json.dumps(obs) + "\n").encode(ENCODING))
        resp = _recv_json(sock, timeout=args.timeout)
        dt_ms = (time.time() - t0) * 1000.0
        if not resp or resp.get("type") != "action_sequence":
            raise RuntimeError(f"Unexpected response: {resp}")
        actions = np.asarray(resp.get("actions", []), dtype=np.float32)
        print(f"[PASS] action_sequence received in {dt_ms:.1f} ms")
        print(f"[INFO] actions shape={actions.shape}, dtype={actions.dtype}")
        if actions.size > 0:
            print(f"[INFO] first action(left7+right7)={actions[0].tolist()}")
        print("[SAFE] no motion command has been sent to robot")
    finally:
        sock.close()
        if tunnel is not None:
            tunnel.stop()


if __name__ == "__main__":
    main()
