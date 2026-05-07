#!/usr/bin/env python3
"""
远端在线推理服务（双臂 pi0.5）。

协议：
- 输入 {"type":"reset"}      -> 输出 {"type":"reset_ack"}
- 输入 {"type":"observation", ...}
- 输出 {"type":"action_sequence","actions":[[...14...], ...]}
"""

from __future__ import annotations

import argparse
import base64
import json
import socket
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

DEPLOY_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = DEPLOY_ROOT.parent / "src"
if str(DEPLOY_ROOT) not in sys.path:
    sys.path.insert(0, str(DEPLOY_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from deploy_config import (  # noqa: E402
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
    """xyzw 四元数 -> 旋转向量（axis-angle, rotvec）。"""
    return R.from_quat(q_xyzw).as_rotvec().astype(np.float32)


def pose7quat_grip_to_state7aa(pose7: np.ndarray, grip: float) -> np.ndarray:
    """将 [xyz,xyzw] + grip 映射为 7D [xyz,rotvec,grip]。"""
    pos = pose7[:3]
    quat = pose7[3:7]
    rotvec = quat_to_axis(quat)
    return np.concatenate([pos, rotvec, [grip]]).astype(np.float32)


def clip_workspace(arm_action: np.ndarray, ws: Dict[str, List[float]]) -> np.ndarray:
    """按配置工作空间边界裁剪位置分量（x,y,z）。"""
    arm_action[:, 0] = np.clip(arm_action[:, 0], ws["x"][0], ws["x"][1])
    arm_action[:, 1] = np.clip(arm_action[:, 1], ws["y"][0], ws["y"][1])
    arm_action[:, 2] = np.clip(arm_action[:, 2], ws["z"][0], ws["z"][1])
    return arm_action


class RemoteDualInferenceServer:
    """负责加载 policy、解析 observation、返回 action_sequence。"""
    def __init__(self):
        self.verbose = VERBOSE
        self.policy = None
        self._load_policy()

    def _load_policy(self):
        """使用 deploy_config 的 checkpoint/config 加载并预热 policy。"""
        from openpi.training import config as _config
        from openpi.policies import policy_config

        print(f"[Server] config={CONFIG_NAME}")
        print(f"[Server] checkpoint={CHECKPOINT_DIR}")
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
        print("[Server] policy loaded and warmed up")

    def _decode_images(self, images_b64):
        """解析 front/wrist 的 base64 JPEG，转换为 RGB numpy。"""
        needed = ["front_view", "wrist_view"]
        out = {}
        for key in needed:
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
        """从消息中提取双臂状态并拼接为 14D 状态向量。"""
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
        """
        动作后处理：
        1) 按配置放大/缩小位置与旋转变化；
        2) 工作空间裁剪；
        3) 单步位置/旋转变化限幅。
        """
        out = action14.copy()
        if ACTION_AMPLIFY_POS != 1.0 or ACTION_AMPLIFY_ROT != 1.0:
            for arm_start in (0, 7):
                out[:, arm_start : arm_start + 3] = state14[arm_start : arm_start + 3] + (
                    out[:, arm_start : arm_start + 3] - state14[arm_start : arm_start + 3]
                ) * ACTION_AMPLIFY_POS
                out[:, arm_start + 3 : arm_start + 6] = state14[arm_start + 3 : arm_start + 6] + (
                    out[:, arm_start + 3 : arm_start + 6] - state14[arm_start + 3 : arm_start + 6]
                ) * ACTION_AMPLIFY_ROT

        if not ENABLE_ACTION_LIMIT:
            return out

        left = out[:, :7]
        right = out[:, 7:14]
        left = clip_workspace(left, SAFE_WORKSPACE_LEFT)
        right = clip_workspace(right, SAFE_WORKSPACE_RIGHT)

        for i in range(len(out)):
            for arm_start in (0, 7):
                dpos = out[i, arm_start : arm_start + 3] - state14[arm_start : arm_start + 3]
                dn = np.linalg.norm(dpos)
                if dn > MAX_POS_DELTA_PER_STEP and dn > 1e-8:
                    out[i, arm_start : arm_start + 3] = state14[arm_start : arm_start + 3] + dpos * (
                        MAX_POS_DELTA_PER_STEP / dn
                    )
                drot = out[i, arm_start + 3 : arm_start + 6] - state14[arm_start + 3 : arm_start + 6]
                rn = np.linalg.norm(drot)
                if rn > MAX_ROT_DELTA_PER_STEP and rn > 1e-8:
                    out[i, arm_start + 3 : arm_start + 6] = state14[arm_start + 3 : arm_start + 6] + drot * (
                        MAX_ROT_DELTA_PER_STEP / rn
                    )
        return out

    def _handle_observation(self, data: dict) -> dict:
        """单条 observation 的完整推理过程。"""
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

    def serve(self, host: str, port: int):
        """TCP 循环：处理 reset 和 observation 两类请求。"""
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, port))
        s.listen(MAX_CLIENTS)
        print(f"[Server] listening on {host}:{port} (device={DEVICE})")
        while True:
            conn, addr = s.accept()
            print(f"[Server] client connected: {addr}")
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
                            # 最小链路握手，用于连通性验证。
                            conn.sendall((json.dumps({"type": "reset_ack"}) + "\n").encode(ENCODING))
                            continue
                        if mtype != "observation":
                            # 明确返回错误，便于客户端排查消息类型问题。
                            conn.sendall((json.dumps({"type": "error", "message": f"unsupported type={mtype}"}) + "\n").encode(ENCODING))
                            continue
                        resp = self._handle_observation(data)
                        conn.sendall((json.dumps(resp) + "\n").encode(ENCODING))
            except Exception as e:
                print(f"[Server] client error: {e}")
            finally:
                conn.close()
                print("[Server] client disconnected")


def main():
    """入口：读取 host/port 后启动服务。"""
    parser = argparse.ArgumentParser(description="Remote online inference server for dual-arm deployment")
    parser.add_argument("--host", type=str, default=SERVER_IP)
    parser.add_argument("--port", type=int, default=SERVER_PORT)
    args = parser.parse_args()
    RemoteDualInferenceServer().serve(args.host, args.port)


if __name__ == "__main__":
    main()

