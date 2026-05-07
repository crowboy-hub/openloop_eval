#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import json
import os
import socket
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def load_episode_parquet(dataset_dir: str, episode_id: int) -> pd.DataFrame:
    """读取指定 episode 的 parquet 表格数据。"""
    parquet_path = os.path.join(dataset_dir, "data", "chunk-000", f"episode_{episode_id:06d}.parquet")
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"Parquet not found: {parquet_path}")
    return pd.read_parquet(parquet_path)


class VideoFrameReader:
    """按帧号随机读取视频帧并返回 RGB 图像。"""

    def __init__(self, video_path: str):
        """打开视频文件并初始化 OpenCV 句柄。"""
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        self.path = video_path

    def read_frame(self, frame_idx: int) -> np.ndarray:
        """读取给定帧号，返回 RGB ndarray。"""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self.cap.read()
        if not ret:
            raise RuntimeError(f"Read frame failed: idx={frame_idx}, path={self.path}")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def close(self):
        """释放视频资源。"""
        self.cap.release()


def checkpoint_output_slug(checkpoint_dir: str) -> str:
    """将 checkpoint 路径转成安全文件名片段，用于输出文件命名。"""
    norm = os.path.abspath(checkpoint_dir).rstrip(os.sep)
    tail = os.path.basename(norm) or "checkpoint"
    parent = os.path.basename(os.path.dirname(norm))
    slug = f"{parent}_{tail}" if parent else tail
    for ch in (os.sep, os.altsep):
        if ch:
            slug = slug.replace(ch, "_")
    return slug


def state14_to_state20(state14: np.ndarray) -> np.ndarray:
    """将双臂 14D 状态转换为双臂 20D 状态（rotvec -> rot6d）。"""
    s = np.asarray(state14, dtype=np.float32).reshape(14)

    def arm7_to_arm10(arm7: np.ndarray) -> np.ndarray:
        pos = arm7[:3]
        rotvec = arm7[3:6]
        grip = arm7[6]
        rotm = Rotation.from_rotvec(rotvec).as_matrix().astype(np.float32)
        rot6d = np.concatenate([rotm[:, 0], rotm[:, 1]]).astype(np.float32)
        return np.concatenate([pos, rot6d, [grip]]).astype(np.float32)

    return np.concatenate([arm7_to_arm10(s[:7]), arm7_to_arm10(s[7:14])]).astype(np.float32)


def state20_to_state14(state20: np.ndarray) -> np.ndarray:
    """将双臂 20D 状态转换为双臂 14D 状态（rot6d -> rotvec）。"""
    s = np.asarray(state20, dtype=np.float32).reshape(20)

    def arm10_to_arm7(arm10: np.ndarray) -> np.ndarray:
        pos = arm10[:3]
        rot6d = arm10[3:9]
        grip = arm10[9]
        col1 = rot6d[:3]
        col2 = rot6d[3:6]
        col1 = col1 / (np.linalg.norm(col1) + 1e-8)
        col2 = col2 - float(np.dot(col1, col2)) * col1
        col2 = col2 / (np.linalg.norm(col2) + 1e-8)
        col3 = np.cross(col1, col2)
        rotm = np.stack([col1, col2, col3], axis=1)
        rotvec = Rotation.from_matrix(rotm).as_rotvec().astype(np.float32)
        return np.concatenate([pos, rotvec, [grip]]).astype(np.float32)

    return np.concatenate([arm10_to_arm7(s[:10]), arm10_to_arm7(s[10:20])]).astype(np.float32)


def actions14_to_actions20(actions14: np.ndarray) -> np.ndarray:
    """批量将动作序列从 14D 映射到 20D。"""
    a = np.asarray(actions14, dtype=np.float32)
    if a.ndim == 1:
        a = a[None, :]
    return np.stack([state14_to_state20(step) for step in a], axis=0).astype(np.float32)


def actions20_to_actions14(actions20: np.ndarray) -> np.ndarray:
    """批量将动作序列从 20D 映射到 14D。"""
    a = np.asarray(actions20, dtype=np.float32)
    if a.ndim == 1:
        a = a[None, :]
    return np.stack([state20_to_state14(step) for step in a], axis=0).astype(np.float32)


def encode_rgb_to_jpeg_b64(rgb: np.ndarray) -> str:
    """将 RGB 图像编码为 JPEG 后再做 base64，用于网络传输。"""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr)
    if not ok:
        raise RuntimeError("Failed to encode image")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def obs_to_server_payload(obs: dict, prompt: str) -> dict:
    """把本地观测打包为远端策略服务需要的 JSON 结构。"""
    state20 = state14_to_state20(obs["state14"])
    left = state20[:10]
    right = state20[10:20]
    payload = {
        "type": "observation",
        "poses_left": [left[:9].tolist()],
        "grippers_left": [float(left[9])],
        "poses_right": [right[:9].tolist()],
        "grippers_right": [float(right[9])],
        "images": {
            "head_fpv": encode_rgb_to_jpeg_b64(obs["front_image"]),
            "third_front": encode_rgb_to_jpeg_b64(obs["wrist_image"]),
        },
        "prompt": prompt,
        "upstream_timestamp_start": float(time.time()),
    }
    return payload


class RemotePolicyClient:
    """远端策略服务客户端，负责 socket 连接、请求发送与动作解析。"""

    def __init__(self, host: str, port: int, timeout_s: float):
        """保存连接参数并初始化接收缓冲区。"""
        self.host = host
        self.port = port
        self.timeout_s = timeout_s
        self.sock: socket.socket | None = None
        self.buf = b""

    def connect(self):
        """建立 TCP 连接并设置读写超时。"""
        self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        self.sock.settimeout(self.timeout_s)

    def close(self):
        """关闭当前 socket 连接。"""
        if self.sock is not None:
            self.sock.close()
            self.sock = None

    def reconnect(self):
        """断开并重新连接，用于请求失败后的恢复。"""
        self.close()
        self.connect()

    def _send_and_recv_line(self, payload: dict) -> dict:
        """发送一行 JSON，并读取一行 JSON 响应。"""
        if self.sock is None:
            raise RuntimeError("Socket is not connected")
        raw = (json.dumps(payload) + "\n").encode("utf-8")
        self.sock.sendall(raw)
        while b"\n" not in self.buf:
            try:
                chunk = self.sock.recv(1024 * 1024)
            except TimeoutError as exc:
                raise TimeoutError(
                    f"Timed out waiting server response after {self.timeout_s:.1f}s "
                    f"(host={self.host}, port={self.port})."
                ) from exc
            if not chunk:
                raise RuntimeError("Server closed connection")
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return json.loads(line.decode("utf-8"))

    def infer(self, obs: dict, prompt: str, rtc_enabled: bool, old_chunk14: np.ndarray | None, d: int, s: int) -> tuple[np.ndarray, dict]:
        """发起一次推理请求，返回 14D 动作块与原始响应。"""
        # 把状态、图像、prompt 打包成服务端协议格式。
        payload = obs_to_server_payload(obs, prompt)
        # 构造enabled: 是否开启 RTC 模式。
            # d: 估计延迟步数（delay）。
            # s: 当前已执行步数（用于服务端对齐旧块）。
        rtc_payload = {"enabled": bool(rtc_enabled), "d": int(d), "s": int(s)}
        if old_chunk14 is not None and len(old_chunk14) > 0:
            # 当 old_chunk14 非空时，把它从 14D 转成 20D（actions14_to_actions20）放进请求。
            rtc_payload["old_chunk"] = actions14_to_actions20(old_chunk14).tolist()
        # 把 rtc_payload 挂到总请求 payload["rtc"]。
        payload["rtc"] = rtc_payload
        # 最多 2 次请求尝试
        attempts = 2
        last_err: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                # 发送一行 JSON 并等一行 JSON 响应。
                response = self._send_and_recv_line(payload)
                break
            except (TimeoutError, ConnectionError, OSError, RuntimeError) as exc:
                last_err = exc
                if attempt >= attempts:
                    raise RuntimeError(
                        f"Inference request failed after {attempts} attempts: {exc}"
                    ) from exc
                self.reconnect()
                self.buf = b""
        else:
            assert last_err is not None
            raise RuntimeError(f"Inference request failed: {last_err}") from last_err

        # 校验响应类型
        # 要求 response["type"] == "action_sequence"，否则报错
        if response.get("type") != "action_sequence":
            raise RuntimeError(f"Unexpected server response: {response}")
        # 读 response["actions"] 为 actions20（float32）。
        # 用 actions20_to_actions14 转成本地使用的 14D 动作序列。
        actions20 = np.asarray(response["actions"], dtype=np.float32)
        actions14 = actions20_to_actions14(actions20)
        return actions14, response


@dataclass
class SharedState:
    """主线程与推理线程共享的状态容器。"""

    # 互斥锁：保护 Acur/Ocur/t/stopped 这组共享变量，避免主线程与推理线程并发读写冲突。
    lock: threading.Lock
    # 条件变量：让推理线程在“数据未准备好”时等待，主线程更新观测后再唤醒。
    # cond 绑定同一把 lock，wait/notify 都要求在持锁状态下调用。
    cond: threading.Condition
    # 当前动作块（shape: [chunk_len, 14]），主线程按 t 取动作，推理线程会整块替换。
    Acur: np.ndarray
    # 最新观测（state + 图像），主线程更新，推理线程读取。
    Ocur: dict | None
    # 当前动作块已推进的控制 tick 计数。
    t: int
    # 停止标记：主线程结束时置 True，通知推理线程退出循环。
    stopped: bool


def get_action(shared: SharedState, onext: dict) -> tuple[np.ndarray, int, int]:
    """控制线程推进一步并从当前动作块中取出本 tick 动作。"""
    # ---- 上锁开始 ----
    # 主线程每个控制 tick 都会进入这里：
    # 1) 推进 t
    # 2) 更新最新观测 Ocur
    # 3) 从当前动作块 Acur 中取本 tick 的动作
    # 这些操作必须原子化，避免与推理线程同时修改 Acur/t。
    with shared.lock:
        shared.t += 1
        shared.Ocur = onext
        # 在持锁状态下通知推理线程：有新观测了，且 t 变大了。
        shared.cond.notify_all()
        idx = max(0, min(shared.t - 1, shared.Acur.shape[0] - 1))
        t_cur = int(shared.t)
        # 返回动作副本，避免锁外使用时受后续并发写影响。
        return np.asarray(shared.Acur[idx], dtype=np.float32), idx, t_cur
    # ---- 解锁发生在 with 块退出时（自动） ----


def inference_loop(
    shared: SharedState,
    client: RemotePolicyClient,
    mode: str,
    prompt: str,
    smin: int,
    dinit: int,
    control_dt: float,
    delay_buffer_size: int,
    inference_records: list[dict],
):
    """后台推理线程：满足条件时请求新动作块并更新共享状态。"""
    delay_q = deque([int(dinit)], maxlen=max(1, int(delay_buffer_size)))
    while True:
        # ---- 上锁开始 ----
        # 推理线程先拿锁检查“是否满足推理触发条件”并抓取一份快照数据。
        # 注意：网络推理很慢，不能在持锁状态执行，否则会长时间阻塞主线程控制循环。
        with shared.lock:
            # 条件不满足时等待：
            # - Ocur is None: 还没有有效观测
            # - t < smin: 已执行步数不足，不触发新一轮推理
            # cond.wait 会“先释放锁再睡眠”，被唤醒后会“重新抢锁”再继续往下执行。
            while not shared.stopped and (shared.Ocur is None or shared.t < smin):
                shared.cond.wait(timeout=0.1)
            if shared.stopped:
                return
            # 以下变量在锁内读取，形成一次一致性快照。
            t_start = int(shared.t)
            s = int(shared.t)
            d = int(max(delay_q))
            ocur = shared.Ocur
            # Keep old_chunk shape stable across requests to avoid JAX recompiles.
            # executed step count is already carried by s.
            aprev = np.asarray(shared.Acur, dtype=np.float32)
        # ---- 解锁发生在 with 块退出时（自动） ----
        # 此后进行网络请求，不持锁，避免阻塞主线程。
        print(
            f"[开始推理] mode={mode} t={t_start} smin={int(smin)} d={d} "
            f"s={s} old_chunk_len={int(len(aprev))}",
            flush=True,
        )

        infer_t0 = time.time()
        rtc_enabled = mode == "rtc"
        anew, _ = client.infer(ocur, prompt=prompt, rtc_enabled=rtc_enabled, old_chunk14=aprev, d=d, s=s)
        infer_sec = max(0.0, time.time() - infer_t0)

        # ---- 上锁开始 ----
        # 推理完成后再次拿锁，把新动作块写回共享状态。
        # 这里必须持锁，避免与主线程同时读写 Acur/t。
        with shared.lock:
            t_current = int(shared.t)
            shared.Acur = np.asarray(anew, dtype=np.float32)
            if mode == "rtc":
                # RTC：按请求时的 s 回退时间基准（通常回到 0），
                # 让后续控制从新块前部重新对齐执行。
                shared.t = max(0, shared.t - s)
            else:
                # baseline：每次新块都从头开始消费。
                shared.t = 0
            t_after = int(shared.t)
            inference_records.append(
                {
                    "mode": mode,
                    "s": int(s),
                    "d": int(d),
                    "inference_sec": float(infer_sec),
                    "new_chunk_len": int(len(anew)),
                    "time_after_update": t_after,
                }
            )
        # ---- 解锁发生在 with 块退出时（自动） ----
        print(
            f"[推理完成] mode={mode} s={s} t_current={t_current} t_after={t_after} "
            f"new_chunk_len={int(len(anew))} 本地推理耗时={infer_sec:.3f}s",
            flush=True,
        )

        delay_steps = max(1, int(round(infer_sec / control_dt)))
        delay_q.append(delay_steps)


def build_obs(states: np.ndarray, front_reader: VideoFrameReader, wrist_reader: VideoFrameReader, step_idx: int) -> dict:
    """构建给策略使用的一步观测：状态 + 双目图像。"""
    return {
        "state14": np.asarray(states[step_idx], dtype=np.float32),
        "front_image": front_reader.read_frame(step_idx),
        "wrist_image": wrist_reader.read_frame(step_idx),
        "step_idx": int(step_idx),
    }


def parse_args() -> argparse.Namespace:
    """定义并解析命令行参数。"""
    parser = argparse.ArgumentParser(description="Dual-arm RTC open-loop evaluation on dataset")
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--episode_id", type=int, default=0)
    parser.add_argument("--prompt", type=str, default="Pick up the orange and put it into the bowl.")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--mode", type=str, choices=("rtc", "baseline"), default="rtc")
    parser.add_argument("--control_dt", type=float, default=0.05)
    parser.add_argument("--smin", type=int, default=5)
    parser.add_argument("--dinit", type=int, default=4)
    parser.add_argument("--delay_buffer_size", type=int, default=10)
    parser.add_argument("--server_host", type=str, default="127.0.0.1")
    parser.add_argument("--server_port", type=int, default=5555)
    parser.add_argument("--socket_timeout", type=float, default=20.0)
    parser.add_argument("--sleep_control", action="store_true", help="Sleep by control_dt between controller ticks")
    return parser.parse_args()


def main():
    """脚本入口：执行离线 open-loop 评估并保存 JSON/曲线图。"""
    args = parse_args()
    if args.control_dt <= 0:
        raise ValueError(f"control_dt must be > 0, got {args.control_dt}")
    args.dataset_dir = os.path.abspath(args.dataset_dir)
    args.output_dir = os.path.abspath(args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True)

    df = load_episode_parquet(args.dataset_dir, args.episode_id)
    states = np.asarray(df["state"].tolist(), dtype=np.float32)
    actions_gt = np.asarray(df["actions"].tolist(), dtype=np.float32)
    total_steps = len(states)
    if total_steps < 2:
        raise ValueError("Episode too short")
    if states.shape[1] != 14 or actions_gt.shape[1] != 14:
        raise ValueError(f"Expected state/actions 14D, got {states.shape} / {actions_gt.shape}")

    front_video_path = os.path.join(args.dataset_dir, "videos", "chunk-000", "front_view", f"episode_{args.episode_id:06d}.mp4")
    wrist_video_path = os.path.join(args.dataset_dir, "videos", "chunk-000", "wrist_view", f"episode_{args.episode_id:06d}.mp4")
    front_reader = VideoFrameReader(front_video_path)
    wrist_reader = VideoFrameReader(wrist_video_path)

    client = RemotePolicyClient(args.server_host, args.server_port, args.socket_timeout)
    client.connect()

    initial_obs = build_obs(states, front_reader, wrist_reader, 0)
    ainit, _ = client.infer(initial_obs, prompt=args.prompt, rtc_enabled=False, old_chunk14=None, d=args.dinit, s=0)
    if ainit.ndim != 2 or ainit.shape[1] != 14:
        raise ValueError(f"Initial chunk shape invalid: {ainit.shape}")

    shared_lock = threading.Lock()
    shared = SharedState(lock=shared_lock, cond=threading.Condition(shared_lock), Acur=ainit, Ocur=initial_obs, t=0, stopped=False)
    inference_records: list[dict] = []
    executed_actions: list[list[float]] = []
    executed_indices: list[int] = []
    chunk_indices: list[int] = []

    # 启动后台推理线程
    # 创建 worker 线程，目标函数是 inference_loop(...)。
    # 通过 kwargs 把推理所需参数都传进去（模式、prompt、控制周期、延迟缓冲等）。
    # daemon=True：主程序退出时，这个线程不会阻止进程结束。
    # worker.start()：正式启动推理线程。
    worker = threading.Thread(
        target=inference_loop,
        kwargs={
            "shared": shared,
            "client": client,
            "mode": args.mode,
            "prompt": args.prompt,
            "smin": args.smin,
            "dinit": args.dinit,
            "control_dt": args.control_dt,
            "delay_buffer_size": args.delay_buffer_size,
            "inference_records": inference_records,
        },
        daemon=True,
    )
    worker.start()

    control_t0 = time.time()
    try:
        for step in range(1, total_steps):
            onext = build_obs(states, front_reader, wrist_reader, step)
            action, action_idx, t_cur = get_action(shared, onext)
            obs_state = np.asarray(onext["state14"], dtype=np.float32)
            obs_l_xyz = obs_state[:3]
            obs_r_xyz = obs_state[7:10]
            act_l_xyz = action[:3]
            act_r_xyz = action[7:10]
            print(
                "[控制] "
                f"step={step} use_chunk_t={t_cur} "
                f"obs_L_xyz=({obs_l_xyz[0]:.6f},{obs_l_xyz[1]:.6f},{obs_l_xyz[2]:.6f}) "
                f"obs_R_xyz=({obs_r_xyz[0]:.6f},{obs_r_xyz[1]:.6f},{obs_r_xyz[2]:.6f}) "
                f"act_L_xyz=({act_l_xyz[0]:.6f},{act_l_xyz[1]:.6f},{act_l_xyz[2]:.6f}) "
                f"act_R_xyz=({act_r_xyz[0]:.6f},{act_r_xyz[1]:.6f},{act_r_xyz[2]:.6f}) "
                f"chunk_idx={action_idx}",
                flush=True,
            )
            #记录数据
            executed_actions.append(action.tolist())
            executed_indices.append(step)
            chunk_indices.append(action_idx)
            if args.sleep_control:
                elapsed = time.time() - control_t0
                target = step * args.control_dt
                if target > elapsed:
                    time.sleep(target - elapsed)
    finally:
        # ---- 上锁开始 ----
        # 主线程结束时设置 stopped=True，并通知推理线程从 wait 中醒来退出。
        with shared.lock:
            shared.stopped = True
            shared.cond.notify_all()
        # ---- 解锁发生在 with 块退出时（自动） ----
        worker.join(timeout=5.0)
        client.close()
        front_reader.close()
        wrist_reader.close()

    executed_arr = np.asarray(executed_actions, dtype=np.float32)
    gt_arr = actions_gt[1 : 1 + len(executed_arr)]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = checkpoint_output_slug(args.checkpoint_dir)

    json_path = os.path.join(args.output_dir, f"episode_{args.episode_id}_{slug}_{args.mode}_{timestamp}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "mode": args.mode,
                "episode_id": args.episode_id,
                "dataset_dir": args.dataset_dir,
                "checkpoint_dir": args.checkpoint_dir,
                "prompt": args.prompt,
                "control_dt": args.control_dt,
                "smin": args.smin,
                "dinit": args.dinit,
                "delay_buffer_size": args.delay_buffer_size,
                "executed_indices": executed_indices,
                "chunk_indices": chunk_indices,
                "executed_actions14": executed_actions,
                "gt_actions14": gt_arr.tolist(),
                "inference_records": inference_records,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    dim_names = [
        "L_x",
        "L_y",
        "L_z",
        "L_ax",
        "L_ay",
        "L_az",
        "L_grip",
        "R_x",
        "R_y",
        "R_z",
        "R_ax",
        "R_ay",
        "R_az",
        "R_grip",
    ]
    fig, axes = plt.subplots(14, 1, figsize=(14, 30), sharex=True)
    x_axis = np.arange(len(executed_arr))
    for i, ax in enumerate(axes):
        ax.plot(x_axis, gt_arr[:, i], label="GT", color="tab:blue", linewidth=1.0)
        ax.plot(x_axis, executed_arr[:, i], label="Executed", color="tab:orange", linewidth=1.0)
        ax.set_ylabel(dim_names[i])
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(loc="upper right")
    axes[-1].set_xlabel("Control Tick")
    fig.suptitle(
        f"RTC Open-loop Executed vs GT (episode {args.episode_id}, mode={args.mode})",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.98])
    png_path = os.path.join(args.output_dir, f"episode_{args.episode_id}_{slug}_{args.mode}_{timestamp}.png")
    fig.savefig(png_path, dpi=150)
    print(f"[OK] json={json_path}")
    print(f"[OK] png={png_path}")


if __name__ == "__main__":
    main()
