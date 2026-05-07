#!/usr/bin/env python3
"""
双臂推理客户端（实机端电脑运行，14D: left7 + right7）。

## 功能
- 连接双臂 Polymetis（左右各一套 `RobotInterface`，可选 `GripperInterface`）
- 启动两路相机采集（必须命名为 `front_view` / `wrist_view`）
- 按固定频率采集 observation 并发给推理 server
- 接收 server 返回的动作序列 `action_sequence`，并执行前 `STEPS_PER_INFERENCE` 步

## 与 server 的输入/输出格式（逐行 JSON，以 '\\n' 分隔）

### 发送（client -> server）：observation
- `type`: `"observation"`
- `images`:
  - `front_view`: base64(JPEG(bytes))
  - `wrist_view`: base64(JPEG(bytes))
- `poses_left/right`: `[[x,y,z,qx,qy,qz,qw]]`（当前只发 1 帧，server 取最后一帧）
- `grippers_left/right`: `[[g]]`

示例（省略图像真实内容）：
  {
    "type": "observation",
    "images": {"front_view": "<b64_jpg>", "wrist_view": "<b64_jpg>"},
    "poses_left":  [[0.4, -0.2, 0.2, 0,0,0,1]],
    "grippers_left": [[1.0]],
    "poses_right": [[0.4,  0.2, 0.2, 0,0,0,1]],
    "grippers_right": [[1.0]]
  }

### 接收（server -> client）：action_sequence
- `type`: `"action_sequence"`
- `actions`: list[list[14]]
  - 14D 布局：`[left(x,y,z,ax,ay,az,grip), right(x,y,z,ax,ay,az,grip)]`

示例：
  {"type": "action_sequence", "actions": [[...14 floats...], [...]]}

## 动作执行与安全策略（当前实现）
`_apply_action_step()` 里：
- 模型旋转输出是 axis-angle，但 Polymetis 需要 quaternion
- 为降低风险：当前实现**仅执行位置（pos）更新**，姿态沿用当前姿态（quat_cur）
- `ACTION_SCALE` 对位置更新做插值缩放，防止动作过激

## 实现步骤/思路（对应代码结构）
1) 连接方式初始化：
   - `LocalSocketClient`：直连 `host:port`
   - `SSHTunnelClient`：通过 `ssh -L` 建立本地端口转发，再连接 localhost
2) `_init_robot()`：连接左右臂与夹爪，启动笛卡尔阻抗控制
3) `_init_cameras()`：启动相机并确认 `front_view/wrist_view` 可读
4) 循环：
   - `_collect_observation()`：采集图像、读取双臂末端位姿与夹爪状态，编码为 JSON
   - `send_json()` -> `recv_json()`：收发逐行 JSON
   - 若收到 `action_sequence`：执行前 `STEPS_PER_INFERENCE` 步（位置插值）
5) 退出清理：停止相机、关闭 socket、关闭 SSH tunnel
"""

from __future__ import annotations

import argparse
import base64
import json
import socket
import subprocess
import time
from threading import Lock, Thread
from typing import Dict, Optional

import cv2
import numpy as np
import torch

import _path_setup

try:
    from polymetis import GripperInterface, RobotInterface
except ImportError as e:
    raise RuntimeError(f"Polymetis import failed: {e}") from e

# 相机模块优先从新目录导入；找不到则由 _path_setup 回退到 legacy 目录
from cameras import CameraManager
from deploy_config import (
    ACTION_SCALE,
    BUFFER_SIZE,
    CAMERA_CONFIG,
    CARTESIAN_KX,
    CARTESIAN_KXD,
    ENCODING,
    GRIPPER_PORT_LEFT,
    GRIPPER_PORT_RIGHT,
    IMAGE_QUALITY,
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
)


class LocalSocketClient:
    def __init__(self, host: str, port: int, encoding="utf-8", buf_size=65536):
        self.host = host
        self.port = port
        self.encoding = encoding
        self.buf_size = buf_size
        self.sock: Optional[socket.socket] = None

    def connect(self, timeout=5.0):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.settimeout(timeout)
        self.sock.connect((self.host, self.port))
        print(f"[Client] connected to {self.host}:{self.port}")

    def send_json(self, data: dict):
        msg = (json.dumps(data) + "\n").encode(self.encoding)
        self.sock.sendall(msg)

    def recv_json(self, timeout=5.0):
        self.sock.settimeout(timeout)
        buf = b""
        while True:
            chunk = self.sock.recv(self.buf_size)
            if not chunk:
                return None
            buf += chunk
            if b"\n" in buf:
                line, _ = buf.split(b"\n", 1)
                return json.loads(line.decode(self.encoding))

    def close(self):
        if self.sock:
            self.sock.close()
            self.sock = None


class SSHTunnelClient(LocalSocketClient):
    def __init__(self, ssh_host, ssh_user, ssh_key, ssh_port, remote_port, local_port, encoding="utf-8", buf_size=65536):
        super().__init__("localhost", local_port, encoding=encoding, buf_size=buf_size)
        self.ssh_host = ssh_host
        self.ssh_user = ssh_user
        self.ssh_key = ssh_key
        self.ssh_port = ssh_port
        self.remote_port = remote_port
        self.local_port = local_port
        self.proc: Optional[subprocess.Popen] = None

    def start_tunnel(self):
        cmd = [
            "ssh", "-i", self.ssh_key, "-p", str(self.ssh_port),
            "-L", f"{self.local_port}:127.0.0.1:{self.remote_port}",
            "-N", f"{self.ssh_user}@{self.ssh_host}",
        ]
        self.proc = subprocess.Popen(cmd)
        time.sleep(1.5)
        print(f"[SSH] tunnel started localhost:{self.local_port} -> {self.ssh_host}:{self.remote_port}")

    def stop_tunnel(self):
        if self.proc is not None:
            self.proc.terminate()
            self.proc.wait(timeout=5)
            self.proc = None
            print("[SSH] tunnel stopped")


class DualArmClient:
    def __init__(self, mode: str):
        self.mode = mode
        if mode == "local":
            self.client = LocalSocketClient("127.0.0.1", SERVER_PORT, ENCODING, BUFFER_SIZE)
        else:
            ssh_key = _path_setup.get_ssh_key_path(SSH_KEY_NAME)
            self.client = SSHTunnelClient(
                ssh_host=SSH_HOST,
                ssh_user=SSH_USER,
                ssh_key=ssh_key,
                ssh_port=SSH_PORT,
                remote_port=SERVER_PORT,
                local_port=SERVER_PORT,
                encoding=ENCODING,
                buf_size=BUFFER_SIZE,
            )

        self.socket_timeout = SOCKET_TIMEOUT
        self.robot_ip = ROBOT_IP
        self.robot_port_left = ROBOT_PORT_LEFT
        self.robot_port_right = ROBOT_PORT_RIGHT
        self.gripper_port_left = GRIPPER_PORT_LEFT
        self.gripper_port_right = GRIPPER_PORT_RIGHT
        self.cartesian_kx = CARTESIAN_KX
        self.cartesian_kxd = CARTESIAN_KXD
        self.inference_freq = INFERENCE_FREQ
        self.steps_per_inference = STEPS_PER_INFERENCE
        self.action_scale = float(ACTION_SCALE)
        self.image_quality = IMAGE_QUALITY
        self.cameras_config = CAMERA_CONFIG

        self.robot_left = None
        self.robot_right = None
        self.gripper_left = None
        self.gripper_right = None
        self.camera_mgr = None

        self.running = False
        self.target_lock = Lock()
        self.target_left = None
        self.target_right = None

    def _init_robot(self):
        self.robot_left = RobotInterface(ip_address=self.robot_ip, port=self.robot_port_left)
        self.robot_right = RobotInterface(ip_address=self.robot_ip, port=self.robot_port_right)

        try:
            self.gripper_left = GripperInterface(ip_address=self.robot_ip, port=self.gripper_port_left)
        except Exception:
            self.gripper_left = None
        try:
            self.gripper_right = GripperInterface(ip_address=self.robot_ip, port=self.gripper_port_right)
        except Exception:
            self.gripper_right = None

        self.robot_left.start_cartesian_impedance(
            Kx=torch.Tensor(self.cartesian_kx), Kxd=torch.Tensor(self.cartesian_kxd)
        )
        self.robot_right.start_cartesian_impedance(
            Kx=torch.Tensor(self.cartesian_kx), Kxd=torch.Tensor(self.cartesian_kxd)
        )
        print("[Client] dual arms initialized")

    def _init_cameras(self):
        self.camera_mgr = CameraManager(cameras_config=self.cameras_config)
        results = self.camera_mgr.start_all()
        if not any(results.values()):
            raise RuntimeError("all cameras failed to start")
        print(f"[Client] cameras started: {self.camera_mgr.camera_names}")

    def _get_arm_state(self, robot: RobotInterface, gripper: Optional[GripperInterface]):
        pos, quat = robot.get_ee_pose()
        pos = pos.cpu().numpy().astype(np.float32)
        quat = quat.cpu().numpy().astype(np.float32)  # xyzw
        grip = 1.0
        if gripper is not None:
            try:
                width = float(gripper.get_state().width)
                grip = 1.0 if width > 0.04 else 0.0
            except Exception:
                grip = 1.0
        return np.concatenate([pos, quat]), np.array([grip], dtype=np.float32)

    def _collect_observation(self) -> Dict:
        frames = self.camera_mgr.read_all_frames(parallel=True)
        if "front_view" not in frames or "wrist_view" not in frames:
            raise RuntimeError("camera names must include front_view and wrist_view")

        front = frames["front_view"]["color"]
        wrist = frames["wrist_view"]["color"]
        if front is None or wrist is None:
            raise RuntimeError("front/wrist frame is None")

        _, front_jpg = cv2.imencode(".jpg", front, [cv2.IMWRITE_JPEG_QUALITY, self.image_quality])
        _, wrist_jpg = cv2.imencode(".jpg", wrist, [cv2.IMWRITE_JPEG_QUALITY, self.image_quality])

        pose_l, grip_l = self._get_arm_state(self.robot_left, self.gripper_left)
        pose_r, grip_r = self._get_arm_state(self.robot_right, self.gripper_right)

        return {
            "type": "observation",
            "images": {
                "front_view": base64.b64encode(front_jpg).decode("utf-8"),
                "wrist_view": base64.b64encode(wrist_jpg).decode("utf-8"),
            },
            "poses_left": [pose_l.tolist()],
            "grippers_left": [grip_l.tolist()],
            "poses_right": [pose_r.tolist()],
            "grippers_right": [grip_r.tolist()],
        }

    def _apply_action_step(self, action14: np.ndarray):
        # 14D = left7 + right7, each 7D = [x,y,z,ax,ay,az,grip]
        left = np.asarray(action14[:7], dtype=np.float32)
        right = np.asarray(action14[7:14], dtype=np.float32)

        # NOTE:
        # 模型动作是 axis-angle；Polymetis 需要 quaternion。
        # 这里直接复用当前姿态，仅做位置更新，避免错误旋转映射造成风险。
        # TODO: 你确认双臂姿态映射后，把 axis-angle -> quat 转换补上。
        lpos_cur, lquat_cur = self.robot_left.get_ee_pose()
        rpos_cur, rquat_cur = self.robot_right.get_ee_pose()
        lpos_cur = lpos_cur.cpu().numpy()
        rpos_cur = rpos_cur.cpu().numpy()
        lquat_cur = lquat_cur.cpu().numpy()
        rquat_cur = rquat_cur.cpu().numpy()

        lpos = lpos_cur + (left[:3] - lpos_cur) * self.action_scale
        rpos = rpos_cur + (right[:3] - rpos_cur) * self.action_scale

        with self.target_lock:
            self.target_left = (lpos, lquat_cur, left[6])
            self.target_right = (rpos, rquat_cur, right[6])

    def _control_loop(self):
        rate = 1.0 / 50.0
        while self.running:
            st = time.time()
            with self.target_lock:
                lt = self.target_left
                rt = self.target_right
            if lt is not None:
                self.robot_left.update_desired_ee_pose(
                    position=torch.from_numpy(np.asarray(lt[0], dtype=np.float32)),
                    orientation=torch.from_numpy(np.asarray(lt[1], dtype=np.float32)),
                )
            if rt is not None:
                self.robot_right.update_desired_ee_pose(
                    position=torch.from_numpy(np.asarray(rt[0], dtype=np.float32)),
                    orientation=torch.from_numpy(np.asarray(rt[1], dtype=np.float32)),
                )
            dt = rate - (time.time() - st)
            if dt > 0:
                time.sleep(dt)

    def run(self):
        if isinstance(self.client, SSHTunnelClient):
            self.client.start_tunnel()
        self.client.connect(timeout=self.socket_timeout)
        self._init_robot()
        self._init_cameras()

        self.running = True
        t = Thread(target=self._control_loop, daemon=True)
        t.start()

        interval = 1.0 / self.inference_freq
        print("[Client] running dual-arm loop")
        try:
            while True:
                st = time.time()
                obs = self._collect_observation()
                self.client.send_json(obs)
                resp = self.client.recv_json(timeout=self.socket_timeout)
                if resp and resp.get("type") == "action_sequence":
                    actions = np.asarray(resp.get("actions", []), dtype=np.float32)
                    n = min(len(actions), self.steps_per_inference)
                    for i in range(n):
                        self._apply_action_step(actions[i])
                        time.sleep(interval)
                sl = interval - (time.time() - st)
                if sl > 0:
                    time.sleep(sl)
        except KeyboardInterrupt:
            print("[Client] interrupted")
        finally:
            self.running = False
            if self.camera_mgr is not None:
                self.camera_mgr.stop_all()
            self.client.close()
            if isinstance(self.client, SSHTunnelClient):
                self.client.stop_tunnel()


def main():
    parser = argparse.ArgumentParser(description="Dual-arm inference client")
    parser.add_argument("--mode", choices=["local", "ssh"], default=RUN_MODE)
    args = parser.parse_args()
    DualArmClient(mode=args.mode).run()


if __name__ == "__main__":
    main()

