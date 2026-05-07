#!/usr/bin/env python3
"""
本地在线推理客户端（模拟观测版）。

用途：
1) 在没有真实相机数据流时，构造与 pi0.5 部署协议一致的 observation；
2) 通过本地直连或 SSH 隧道发送到远端推理服务；
3) 接收 action_sequence；
4) 可选将动作下发到实机（默认仅位置更新，更安全）。
"""

from __future__ import annotations

import argparse
import base64
import json
import math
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

from deploy_config import (  # noqa: E402
    ACTION_SCALE,
    BUFFER_SIZE,
    ENCODING,
    INFERENCE_FREQ,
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
    STEPS_PER_INFERENCE,
    TASK_PROMPT,
)


def _default_ssh_key_path() -> str:
    """从 deploy_config 的 SSH_KEY_NAME 推导默认私钥路径。"""
    p = DEPLOY_ROOT / "robot_inference" / "keys" / SSH_KEY_NAME
    if not p.exists():
        raise FileNotFoundError(f"SSH key not found: {p}")
    return str(p)


class SSHTunnel:
    """管理 ssh -L 端口转发生命周期。"""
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
        print(f"[INFO] ssh tunnel started localhost:{self.local_port} -> {self.ssh_host}:{self.remote_port}")

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            self.proc.wait(timeout=5)
            self.proc = None
            print("[INFO] ssh tunnel stopped")


class SocketClient:
    """逐行 JSON（\\n 分隔）socket 客户端。"""
    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self.sock: Optional[socket.socket] = None

    def connect(self, timeout: float):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.settimeout(timeout)
        self.sock.connect((self.host, self.port))
        print(f"[INFO] connected to {self.host}:{self.port}")

    def send_json(self, data: dict):
        assert self.sock is not None
        self.sock.sendall((json.dumps(data) + "\n").encode(ENCODING))

    def recv_json(self, timeout: float) -> Optional[dict]:
        assert self.sock is not None
        self.sock.settimeout(timeout)
        buf = b""
        while True:
            chunk = self.sock.recv(BUFFER_SIZE)
            if not chunk:
                return None
            buf += chunk
            if b"\n" in buf:
                line, _ = buf.split(b"\n", 1)
                return json.loads(line.decode(ENCODING))

    def close(self):
        if self.sock is not None:
            self.sock.close()
            self.sock = None


def _make_demo_image(h: int, w: int, t: float, view: str) -> np.ndarray:
    """生成可视化测试图：随时间变化的渐变图，用于验证图像链路。"""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Deterministic moving gradient pattern, useful for basic transport checks.
    x = np.linspace(0, 255, w, dtype=np.float32)
    y = np.linspace(0, 255, h, dtype=np.float32)[:, None]
    phase = int((math.sin(t) * 0.5 + 0.5) * 255)
    if view == "front":
        img[..., 0] = ((x[None, :] + phase) % 255).astype(np.uint8)
        img[..., 1] = ((y + 80) % 255).astype(np.uint8)
    else:
        img[..., 1] = ((x[None, :] + phase) % 255).astype(np.uint8)
        img[..., 2] = ((y + 40) % 255).astype(np.uint8)
    cv2.putText(img, f"{view}_view t={t:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img


def _simulate_pose(side: str, step: int, dt: float) -> list[float]:
    """生成左右臂 7D pose（xyz + xyzw），用于替代真实机器人状态。"""
    t = step * dt
    base_y = -0.25 if side == "left" else 0.25
    x = 0.45 + 0.03 * math.sin(t)
    y = base_y + 0.02 * math.cos(t * 0.7)
    z = 0.20 + 0.01 * math.sin(t * 1.3)
    qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
    return [x, y, z, qx, qy, qz, qw]


def _make_observation(step: int, dt: float, width: int, height: int, jpeg_quality: int, prompt: str) -> dict:
    """构造与远端 server 协议一致的 observation。"""
    t = step * dt
    front = _make_demo_image(height, width, t, "front")
    wrist = _make_demo_image(height, width, t, "wrist")
    _, front_jpg = cv2.imencode(".jpg", front, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    _, wrist_jpg = cv2.imencode(".jpg", wrist, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])

    l_pose = _simulate_pose("left", step, dt)
    r_pose = _simulate_pose("right", step, dt)
    l_grip = [1.0 if (step // 6) % 2 == 0 else 0.0]
    r_grip = [1.0 if (step // 8) % 2 == 0 else 0.0]
    return {
        "type": "observation",
        "prompt": prompt,
        "images": {
            "front_view": base64.b64encode(front_jpg).decode("utf-8"),
            "wrist_view": base64.b64encode(wrist_jpg).decode("utf-8"),
        },
        "poses_left": [l_pose],
        "grippers_left": [l_grip],
        "poses_right": [r_pose],
        "grippers_right": [r_grip],
    }


class RobotExecutor:
    """可选的实机动作执行器（仅在 --execute-on-robot 时启用）。"""
    def __init__(self, robot_ip: str, left_port: int, right_port: int, action_scale: float):
        self.robot_ip = robot_ip
        self.left_port = left_port
        self.right_port = right_port
        self.action_scale = float(action_scale)
        self.robot_left = None
        self.robot_right = None

    def init(self):
        """延迟导入 polymetis，避免纯模拟模式下的环境依赖。"""
        from polymetis import RobotInterface  # lazy import
        import torch

        self._torch = torch
        self.robot_left = RobotInterface(ip_address=self.robot_ip, port=self.left_port)
        self.robot_right = RobotInterface(ip_address=self.robot_ip, port=self.right_port)
        print("[INFO] robot executer initialized (position-only mode)")

    def apply_action_step(self, action14: np.ndarray):
        """
        应用单步 14D 动作（left7 + right7）。

        当前策略：
        - 位置按 action_scale 插值；
        - 姿态保持当前值（避免 axis-angle -> quat 映射不一致带来的风险）。
        """
        left = np.asarray(action14[:7], dtype=np.float32)
        right = np.asarray(action14[7:14], dtype=np.float32)

        lpos_cur, lquat_cur = self.robot_left.get_ee_pose()
        rpos_cur, rquat_cur = self.robot_right.get_ee_pose()
        lpos_cur = lpos_cur.cpu().numpy()
        rpos_cur = rpos_cur.cpu().numpy()
        lquat_cur = lquat_cur.cpu().numpy()
        rquat_cur = rquat_cur.cpu().numpy()

        lpos = lpos_cur + (left[:3] - lpos_cur) * self.action_scale
        rpos = rpos_cur + (right[:3] - rpos_cur) * self.action_scale

        # Safety default: keep current quaternion, only update position.
        self.robot_left.update_desired_ee_pose(
            position=self._torch.from_numpy(lpos.astype(np.float32)),
            orientation=self._torch.from_numpy(lquat_cur.astype(np.float32)),
        )
        self.robot_right.update_desired_ee_pose(
            position=self._torch.from_numpy(rpos.astype(np.float32)),
            orientation=self._torch.from_numpy(rquat_cur.astype(np.float32)),
        )


def main():
    """主流程：建链路 -> reset 握手 -> 循环发送模拟 observation 并接收动作。"""
    parser = argparse.ArgumentParser(description="Simulate observations, call remote dual-arm inference, receive actions")
    parser.add_argument("--mode", choices=["local", "ssh"], default=RUN_MODE)
    parser.add_argument("--timeout", type=float, default=SOCKET_TIMEOUT)
    parser.add_argument("--server-host", type=str, default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=SERVER_PORT)
    parser.add_argument("--ssh-host", type=str, default=SSH_HOST)
    parser.add_argument("--ssh-user", type=str, default=SSH_USER)
    parser.add_argument("--ssh-port", type=int, default=SSH_PORT)
    parser.add_argument("--ssh-key-path", type=str, default=None)
    parser.add_argument("--local-tunnel-port", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--interval", type=float, default=1.0 / max(INFERENCE_FREQ, 1e-6))
    parser.add_argument("--image-width", type=int, default=224)
    parser.add_argument("--image-height", type=int, default=224)
    parser.add_argument("--image-quality", type=int, default=80)
    parser.add_argument("--prompt", type=str, default=TASK_PROMPT)
    parser.add_argument("--execute-on-robot", action="store_true")
    parser.add_argument("--robot-ip", type=str, default=ROBOT_IP)
    parser.add_argument("--robot-port-left", type=int, default=ROBOT_PORT_LEFT)
    parser.add_argument("--robot-port-right", type=int, default=ROBOT_PORT_RIGHT)
    parser.add_argument("--steps-per-inference", type=int, default=STEPS_PER_INFERENCE)
    parser.add_argument("--action-scale", type=float, default=ACTION_SCALE)
    args = parser.parse_args()

    # 1) 连接准备：local 直连或 ssh 隧道。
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
        tunnel.start()

    # 2) 可选启用实机执行。
    executor = None
    if args.execute_on_robot:
        executor = RobotExecutor(
            robot_ip=args.robot_ip,
            left_port=args.robot_port_left,
            right_port=args.robot_port_right,
            action_scale=args.action_scale,
        )
        executor.init()

    # 3) 主通信循环。
    client = SocketClient(target_host, target_port)
    try:
        client.connect(timeout=args.timeout)
        # 先做协议握手，确保端到端链路和协议都一致。
        client.send_json({"type": "reset"})
        ack = client.recv_json(timeout=args.timeout)
        if not ack or ack.get("type") != "reset_ack":
            raise RuntimeError(f"reset handshake failed: {ack}")
        print("[PASS] reset handshake OK")

        for step in range(args.iterations):
            t0 = time.time()
            # 发送模拟观测：与真实部署字段结构对齐。
            obs = _make_observation(
                step=step,
                dt=args.interval,
                width=args.image_width,
                height=args.image_height,
                jpeg_quality=args.image_quality,
                prompt=args.prompt,
            )
            client.send_json(obs)
            resp = client.recv_json(timeout=args.timeout)
            if not resp or resp.get("type") != "action_sequence":
                raise RuntimeError(f"unexpected response: {resp}")
            actions = np.asarray(resp.get("actions", []), dtype=np.float32)
            print(f"[INFO] step={step:03d}, actions_shape={actions.shape}")
            if actions.size > 0:
                print(f"[INFO] first_action={actions[0].tolist()}")
            # 若开启实机执行，则消费返回动作前 N 步。
            if executor is not None and actions.size > 0:
                n = min(len(actions), max(1, args.steps_per_inference))
                for i in range(n):
                    executor.apply_action_step(actions[i])
                    time.sleep(args.interval)
            elapsed = time.time() - t0
            remain = args.interval - elapsed
            if remain > 0:
                time.sleep(remain)
    finally:
        # 统一清理连接资源，避免残留隧道进程。
        client.close()
        if tunnel is not None:
            tunnel.stop()


if __name__ == "__main__":
    main()

