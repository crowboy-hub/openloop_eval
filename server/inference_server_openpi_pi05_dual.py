#!/usr/bin/env python3
"""
OpenPI Pi0.5 双臂推理服务器（GPU 服务器端运行）。

## 功能
- 监听 TCP socket，接收客户端发送的观测（observation）
- 调用 OpenPI policy 进行推理
- 返回动作序列（action_sequence，14D: left7 + right7）
- 对推理动作做安全处理（可选）：
  - 工作空间裁剪（SAFE_WORKSPACE_LEFT/RIGHT）
  - 单步最大位移/旋转限幅（MAX_POS_DELTA_PER_STEP / MAX_ROT_DELTA_PER_STEP）
  - 动作放大系数（ACTION_AMPLIFY_POS / ACTION_AMPLIFY_ROT）

## 输入/输出协议（逐行 JSON，以 '\\n' 分隔）

### 输入：reset（可选，用于连通性握手）
输入：
  {"type": "reset"}
输出：
  {"type": "reset_ack"}

### 输入：observation（核心）
- `type`: 固定为 `"observation"`
- `images`: dict，必须包含两路 key：`front_view`、`wrist_view`
  - value 为 base64 编码的 JPEG 字节串（也兼容 list，取最后一帧）
- `poses_left` / `poses_right`: list[list[7]]
  - 每个 pose 为 `[x,y,z,qx,qy,qz,qw]`（quat 为 xyzw）
  - 当前实现取最后一个元素作为当前状态
- `grippers_left` / `grippers_right`: list[list[1]]
  - 每个元素为 `[g]`，通常用 0/1 表示开合状态
- `prompt`（可选）：任务文本指令，不提供则用 `TASK_PROMPT`

示例（字段缩写展示）：
  {
    "type": "observation",
    "prompt": "Pick up the orange and put it into the bowl.",
    "images": {"front_view": "<b64_jpg>", "wrist_view": "<b64_jpg>"},
    "poses_left":  [[0.4, -0.2, 0.2, 0,0,0,1]],
    "grippers_left": [[1.0]],
    "poses_right": [[0.4,  0.2, 0.2, 0,0,0,1]],
    "grippers_right": [[1.0]]
  }

### 输出：action_sequence
- `type`: 固定为 `"action_sequence"`
- `actions`: list[list[14]]
  - 14D 布局：`[left(x,y,z,ax,ay,az,grip), right(x,y,z,ax,ay,az,grip)]`
  - 其中旋转部分为 axis-angle（rotvec）
  - 推理输出会被截断为最多 `TARGET_CHUNK_SIZE` 步

示例：
  {"type": "action_sequence", "actions": [[...14 floats...], [...]]}

## 实现步骤/思路（对应代码结构）
1) `_load_policy()`：读取训练配置与 checkpoint，创建 policy 并 warmup
2) `serve()`：建立 TCP server，accept 客户端连接，按 '\\n' 切分逐条 JSON
3) `_handle_observation()`：
   - `_decode_images()`：base64->jpg->RGB ndarray
   - `_build_state14()`：将双臂 pose+grip 转为 14D state（pos + rotvec + grip）
   - `policy.infer()`：得到动作 chunk
   - `_apply_limits()`：按安全边界裁剪与限幅
4) 将 `action_sequence` 编码为 JSON 逐行返回
"""

from __future__ import annotations

import base64
import json
import os
import socket
import sys
from typing import Dict, List

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from server_config_openpi_pi05_dual import (  # noqa: E402
    ACTION_AMPLIFY_POS,
    ACTION_AMPLIFY_ROT,
    BUFFER_SIZE,
    CHECKPOINT_DIR,
    CONFIG_NAME,
    DEVICE,
    ENCODING,
    ENABLE_ACTION_LIMIT,
    MAX_CLIENTS,
    MAX_POS_DELTA_PER_STEP,
    MAX_ROT_DELTA_PER_STEP,
    SAFE_WORKSPACE_LEFT,
    SAFE_WORKSPACE_RIGHT,
    SERVER_IP,
    SERVER_PORT,
    SOCKET_TIMEOUT,
    TARGET_CHUNK_SIZE,
    TASK_PROMPT,
    VERBOSE,
)


def quat_to_axis(q_xyzw: np.ndarray) -> np.ndarray:
    return R.from_quat(q_xyzw).as_rotvec().astype(np.float32)


def pose7quat_grip_to_state7aa(pose7: np.ndarray, grip: float) -> np.ndarray:
    pos = pose7[:3]
    quat = pose7[3:7]
    rotvec = quat_to_axis(quat)
    return np.concatenate([pos, rotvec, [grip]]).astype(np.float32)


def clip_workspace(arm_action: np.ndarray, ws: Dict[str, List[float]]) -> np.ndarray:
    arm_action[:, 0] = np.clip(arm_action[:, 0], ws["x"][0], ws["x"][1])
    arm_action[:, 1] = np.clip(arm_action[:, 1], ws["y"][0], ws["y"][1])
    arm_action[:, 2] = np.clip(arm_action[:, 2], ws["z"][0], ws["z"][1])
    return arm_action


class DualPi05Server:
    def __init__(self):
        self.verbose = VERBOSE
        self.policy = None
        self._load_policy()

    def _load_policy(self):
        from openpi.training import config as _config
        from openpi.policies import policy_config

        print(f"[DualServer] config={CONFIG_NAME}")
        print(f"[DualServer] checkpoint={CHECKPOINT_DIR}")
        train_config = _config.get_config(CONFIG_NAME)
        self.policy = policy_config.create_trained_policy(
            train_config,
            CHECKPOINT_DIR,
            default_prompt=TASK_PROMPT,
        )

        dummy_obs = {
            "observation/front_image": np.zeros((224, 224, 3), dtype=np.uint8),
            "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
            "observation/state": np.zeros(14, dtype=np.float32),
            "prompt": TASK_PROMPT,
        }
        _ = self.policy.infer(dummy_obs)
        print("[DualServer] policy loaded and warmed up")

    def _decode_images(self, images_b64):
        desired_keys = ["front_view", "wrist_view"]
        out = {}
        for key in desired_keys:
            if key not in images_b64:
                raise KeyError(f"missing image key: {key}")
            img_b64 = images_b64[key]
            if isinstance(img_b64, list) and img_b64:
                img_b64 = img_b64[-1]
            img = cv2.imdecode(np.frombuffer(base64.b64decode(img_b64), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"decode failed: {key}")
            out[key] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return out["front_view"], out["wrist_view"]

    def _build_state14(self, data: dict) -> np.ndarray:
        poses_left = np.asarray(data["poses_left"], dtype=np.float32)
        grips_left = np.asarray(data["grippers_left"], dtype=np.float32)
        poses_right = np.asarray(data["poses_right"], dtype=np.float32)
        grips_right = np.asarray(data["grippers_right"], dtype=np.float32)

        l_pose = poses_left[-1]
        l_grip = float(np.asarray(grips_left[-1]).reshape(-1)[0])
        r_pose = poses_right[-1]
        r_grip = float(np.asarray(grips_right[-1]).reshape(-1)[0])

        l_state = pose7quat_grip_to_state7aa(l_pose, l_grip)
        r_state = pose7quat_grip_to_state7aa(r_pose, r_grip)
        return np.concatenate([l_state, r_state]).astype(np.float32)

    def _apply_limits(self, action14: np.ndarray, state14: np.ndarray) -> np.ndarray:
        out = action14.copy()
        if ACTION_AMPLIFY_POS != 1.0 or ACTION_AMPLIFY_ROT != 1.0:
            for arm_start in (0, 7):
                out[:, arm_start:arm_start + 3] = state14[arm_start:arm_start + 3] + (
                    out[:, arm_start:arm_start + 3] - state14[arm_start:arm_start + 3]
                ) * ACTION_AMPLIFY_POS
                out[:, arm_start + 3:arm_start + 6] = state14[arm_start + 3:arm_start + 6] + (
                    out[:, arm_start + 3:arm_start + 6] - state14[arm_start + 3:arm_start + 6]
                ) * ACTION_AMPLIFY_ROT

        if not ENABLE_ACTION_LIMIT:
            return out

        left = out[:, :7]
        right = out[:, 7:14]
        left = clip_workspace(left, SAFE_WORKSPACE_LEFT)
        right = clip_workspace(right, SAFE_WORKSPACE_RIGHT)

        for i in range(len(out)):
            for arm_start in (0, 7):
                dpos = out[i, arm_start:arm_start + 3] - state14[arm_start:arm_start + 3]
                dn = np.linalg.norm(dpos)
                if dn > MAX_POS_DELTA_PER_STEP and dn > 1e-8:
                    out[i, arm_start:arm_start + 3] = (
                        state14[arm_start:arm_start + 3] + dpos * (MAX_POS_DELTA_PER_STEP / dn)
                    )
                drot = out[i, arm_start + 3:arm_start + 6] - state14[arm_start + 3:arm_start + 6]
                rn = np.linalg.norm(drot)
                if rn > MAX_ROT_DELTA_PER_STEP and rn > 1e-8:
                    out[i, arm_start + 3:arm_start + 6] = (
                        state14[arm_start + 3:arm_start + 6] + drot * (MAX_ROT_DELTA_PER_STEP / rn)
                    )
        return out

    def _handle_observation(self, data: dict) -> dict:
        front_img, wrist_img = self._decode_images(data["images"])
        state14 = self._build_state14(data)
        obs = {
            "observation/front_image": front_img,
            "observation/wrist_image": wrist_img,
            "observation/state": state14,
            "prompt": data.get("prompt", TASK_PROMPT),
        }
        result = self.policy.infer(obs)
        actions = np.asarray(result["actions"], dtype=np.float32)
        if len(actions) > TARGET_CHUNK_SIZE:
            actions = actions[:TARGET_CHUNK_SIZE]
        actions = self._apply_limits(actions, state14)
        return {"type": "action_sequence", "actions": actions.tolist()}

    def serve(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((SERVER_IP, SERVER_PORT))
        s.listen(MAX_CLIENTS)
        print(f"[DualServer] listening on {SERVER_IP}:{SERVER_PORT} (device={DEVICE})")
        while True:
            conn, addr = s.accept()
            print(f"[DualServer] client connected: {addr}")
            conn.settimeout(SOCKET_TIMEOUT)
            buf = b""
            try:
                while True:
                    chunk = conn.recv(BUFFER_SIZE)
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        if not line.strip():
                            continue
                        data = json.loads(line.decode(ENCODING))
                        mtype = data.get("type")
                        if mtype == "reset":
                            conn.sendall((json.dumps({"type": "reset_ack"}) + "\n").encode(ENCODING))
                            continue
                        if mtype != "observation":
                            continue
                        resp = self._handle_observation(data)
                        conn.sendall((json.dumps(resp) + "\n").encode(ENCODING))
            except Exception as e:
                print(f"[DualServer] client error: {e}")
            finally:
                conn.close()
                print("[DualServer] client disconnected")


if __name__ == "__main__":
    DualPi05Server().serve()

