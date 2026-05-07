#!/usr/bin/env python3
"""
双臂 OpenPI Pi0.5 离线开环评估（通常在 GPU 服务器运行，14D）。

## 功能
- 从 LeRobot 数据集读取：
  - parquet（state/action 序列）
  - mp4（front_view / wrist_view 视频帧）
- 按步长策略进行推理（每隔 N 步推理一次，取 chunk 前 N 个动作填回时间轴）
- 将预测动作与 GT 动作进行逐维对比并可视化
- 输出每个 episode 的 JSON 与曲线图（png）

## 输入/输出（命令行参数）

### 输入（必传）
- `--checkpoint_dir`：OpenPI checkpoint 目录（服务器端路径）
- `--dataset_dir`：LeRobot 数据集目录
- `--output_dir`：输出目录

### 输入（常用）
- `--episode_id`：评估哪一段 episode
- `-N/--infer_steps`：每 N 步推理一次，且每次取前 N 个动作回填
- `--prompt`：任务文本指令（与训练/部署一致）

### 输出
- `<output_dir>/episode_<id>_<checkpoint_parent>_<checkpoint_step>_<YYYYMMDD_HHMMSS>.json`
- `<output_dir>/episode_<id>_<checkpoint_parent>_<checkpoint_step>_<YYYYMMDD_HHMMSS>.png`
  其中 `<checkpoint_parent>_<checkpoint_step>` 由 `--checkpoint_dir` 的最后两级目录名拼接
  （例如 `.../double_orange_lora_v6/5000` → `double_orange_lora_v6_5000`）。

## 数据/动作格式说明
- 14D 动作布局（与 `pi05_double_lora` 一致）：
  `[left(x,y,z,ax,ay,az,grip), right(x,y,z,ax,ay,az,grip)]`
- 图像输入来自 mp4 帧：
  - `front_view`：前视相机 RGB
  - `wrist_view`：腕部相机 RGB

## 运行示例
  python eval_on_dataset_openpi_dual.py \\
    --checkpoint_dir /abs/path/to/checkpoint \\
    --dataset_dir /abs/path/to/lerobot_dataset \\
    --output_dir /abs/path/to/out \\
    --episode_id 0 -N 4

## 实现步骤/思路（对应代码结构）
1) 解析参数并规范化路径（转绝对路径，创建输出目录）
2) 读取 parquet（state/action 序列），并构造视频读取器按 step 索引取帧
3) 创建并 warmup policy（兼容性处理：`patch_jax_layout_compat()`）
4) 按时间轴循环：
   - 每隔 N step 组一次 observation（front/wrist 图像 + 14D state + prompt）
   - 调用 `policy.infer()` 得到动作 chunk
   - 将 chunk 前 N 个动作写回预测时间轴
5) 与 GT 对齐计算误差/统计，输出 JSON 与 png 可视化
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import time
import vlalab

from scipy.spatial.transform import Rotation

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def load_episode_parquet(dataset_dir: str, episode_id: int) -> pd.DataFrame:
    # 约定的数据组织：每个 episode 对应一个 parquet，存储 state/actions 序列。
    parquet_path = os.path.join(dataset_dir, "data", "chunk-000", f"episode_{episode_id:06d}.parquet")
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"Parquet not found: {parquet_path}")
    return pd.read_parquet(parquet_path)


class VideoFrameReader:
    # 轻量视频读取器：按索引随机读帧，避免一次性解码整段视频占内存。
    def __init__(self, video_path: str):
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.path = video_path

    def read_frame(self, frame_idx: int) -> np.ndarray:
        # 与数据集 step 对齐：直接 seek 到指定帧，再读取单帧作为观测输入。
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self.cap.read()
        if not ret:
            raise RuntimeError(f"Read frame failed: idx={frame_idx}, total={self.total_frames}, path={self.path}")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def close(self):
        self.cap.release()


def state14_to_pose_and_gripper(state14: np.ndarray, arm: str) -> tuple[list[float], float]:
    """从 14D 双臂 state 中取一侧，映射为 vlalab 单臂 pose(xyz+quat) 与标量 gripper（0..1）。"""
    if arm not in ("left", "right"):
        raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")
    s = np.asarray(state14, dtype=np.float64).reshape(14)
    if arm == "right":
        xyz, aa, gi = s[7:10], s[10:13], s[13]
    else:
        xyz, aa, gi = s[0:3], s[3:6], s[6]
    qx, qy, qz, qw = Rotation.from_rotvec(aa).as_quat()
    pose = [float(xyz[0]), float(xyz[1]), float(xyz[2]), float(qx), float(qy), float(qz), float(qw)]
    grip = float(np.clip(float(gi), 0.0, 1.0))
    return pose, grip


def checkpoint_output_slug(checkpoint_dir: str) -> str:
    """
    从 checkpoint 绝对路径提取用于输出文件名的短标签。

    典型目录形如：.../double_orange_lora_v6/5000
    - 倒数第二级：含版本标识的目录名（如 double_orange_lora_v6）
    - 最后一级：步数或子目录名（如 5000）

    若路径只有一层，则仅使用最后一级目录名。
    """
    norm = os.path.abspath(checkpoint_dir).rstrip(os.sep)
    tail = os.path.basename(norm) or "checkpoint"
    parent = os.path.basename(os.path.dirname(norm))
    if parent:
        slug = f"{parent}_{tail}"
    else:
        slug = tail
    # 文件名安全：去掉路径分隔符等（basename 通常已无）
    for ch in (os.sep, os.altsep):
        if ch:
            slug = slug.replace(ch, "_")
    return slug


def patch_jax_layout_compat() -> None:
    """Compatibility shim for mismatched jax/orbax versions in inference-only runs.

    Some orbax versions reference `jax.experimental.layout.DeviceLocalLayout` during
    module import. If the current jax does not expose this symbol, we inject a minimal
    placeholder so import can continue.
    """
    try:
        import jax.experimental.layout as jax_layout
    except Exception:
        return

    if hasattr(jax_layout, "DeviceLocalLayout"):
        return

    class DeviceLocalLayout:  # noqa: N801
        pass

    jax_layout.DeviceLocalLayout = DeviceLocalLayout


def main():
    # ===== 1) 参数与运行上下文 =====
    # 目标：控制评估配置（模型、数据、步长策略、输出目录等）。
    parser = argparse.ArgumentParser(description="Dual-arm OpenPI offline open-loop evaluation")
    parser.add_argument("--checkpoint_dir", type=str, required=True, help="OpenPI checkpoint directory")
    parser.add_argument("--config_name", type=str, default="pi05_double_lora", help="Train config name")
    parser.add_argument(
        "--dataset_dir",
        type=str,
        required=True,
        help="LeRobot dataset directory",
    )
    parser.add_argument("--episode_id", type=int, default=0, help="Episode index")
    parser.add_argument("--step_stride", type=int, default=1, help="Inference stride (overridden by -N)")
    parser.add_argument("--chunk_take", type=int, default=1, help="Take first K chunk actions (overridden by -N)")
    parser.add_argument("-N", "--infer_steps", type=int, default=1, help="Infer every N steps and take first N actions")
    parser.add_argument(
        "--prompt",
        type=str,
        default="Pick up the orange and put it into the bowl.",
        help="Task prompt",
    )
    parser.add_argument(
        "--obs_front_key",
        type=str,
        default="observation/front_image",
        help="Observation key used for front/head image in policy.infer inputs",
    )
    parser.add_argument(
        "--obs_wrist_key",
        type=str,
        default="observation/wrist_image",
        help="Observation key used for wrist/third-front image in policy.infer inputs",
    )
    parser.add_argument(
        "--obs_state_key",
        type=str,
        default="observation/state",
        help="Observation key used for state vector in policy.infer inputs",
    )
    parser.add_argument(
        "--obs_prompt_key",
        type=str,
        default="prompt",
        help="Observation key used for prompt text in policy.infer inputs",
    )
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument(
        "--vlalab_pose_arm",
        type=str,
        choices=("left", "right"),
        default="left",
        help="vlalab.log 中 pose/gripper 对应左臂(0..6)或右臂(7..13)；完整 14D 仍在 state",
    )
    args = parser.parse_args()

    # 路径采用显式传参后，这里统一转绝对路径，便于日志与输出稳定复现。
    args.checkpoint_dir = os.path.abspath(args.checkpoint_dir)
    args.dataset_dir = os.path.abspath(args.dataset_dir)
    args.output_dir = os.path.abspath(args.output_dir)

    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_slug = checkpoint_output_slug(args.checkpoint_dir)

    print(f"[Config] config_name={args.config_name}")
    print(f"[Config] checkpoint_dir={args.checkpoint_dir}")
    print(f"[Config] output_name_slug={ckpt_slug}")
    print(f"[Config] dataset_dir={args.dataset_dir}")
    print(f"[Config] episode_id={args.episode_id}")
    print(f"[Config] vlalab_pose_arm={args.vlalab_pose_arm}")
    print(
        "[Config] observation_keys="
        f"front={args.obs_front_key}, wrist={args.obs_wrist_key}, "
        f"state={args.obs_state_key}, prompt={args.obs_prompt_key}"
    )

    # ===== 2) 读取离线数据（状态/动作 + 双路视频）=====
    # state/actions 来自 parquet；图像观测来自 front/wrist 两路视频，按 step 对齐读取。
    df = load_episode_parquet(args.dataset_dir, args.episode_id)
    total_steps = len(df)
    if total_steps < 2:
        raise ValueError(f"Episode too short: {total_steps}")
    print(f"[Dataset] episode={args.episode_id}, steps={total_steps}")

    front_video_path = os.path.join(
        args.dataset_dir, "videos", "chunk-000", "front_view", f"episode_{args.episode_id:06d}.mp4"
    )
    wrist_video_path = os.path.join(
        args.dataset_dir, "videos", "chunk-000", "wrist_view", f"episode_{args.episode_id:06d}.mp4"
    )
    front_reader = VideoFrameReader(front_video_path)
    wrist_reader = VideoFrameReader(wrist_video_path)

    states = np.asarray(df["state"].tolist(), dtype=np.float32)        # (T, 14)
    actions_gt = np.asarray(df["actions"].tolist(), dtype=np.float32)  # (T, 14)
    if states.shape[1] != 14 or actions_gt.shape[1] != 14:
        raise ValueError(f"Expected 14D state/actions, got state={states.shape}, actions={actions_gt.shape}")

    # gt_state 作为对比基准；pred_state 先填 NaN，后续按推理结果“回填”时间轴。
    gt_state = np.array(actions_gt, copy=True)
    pred_state = np.full_like(gt_state, fill_value=np.nan)

    # ===== 3) 加载策略并预热 =====
    # 先跑一次 dummy infer 触发模型初始化，减少首次真实推理抖动/延迟。
    # 兼容某些环境下 jax/orbax 版本不匹配导致的导入错误。
    patch_jax_layout_compat()
    from openpi.training import config as _config
    from openpi.policies import policy_config

    train_config = _config.get_config(args.config_name)
    policy = policy_config.create_trained_policy(
        train_config,
        args.checkpoint_dir,
        default_prompt=args.prompt,
    )
    print("[Policy] loaded")

    #进行预热，因为第一次推理会触发显存分配等，耗时明显长于稳定后的调用。
    dummy_obs = {
        args.obs_front_key: np.zeros((224, 224, 3), dtype=np.uint8),
        args.obs_wrist_key: np.zeros((224, 224, 3), dtype=np.uint8),
        args.obs_state_key: np.zeros(14, dtype=np.float32),
        args.obs_prompt_key: args.prompt,
    }
    _ = policy.infer(dummy_obs)
    print("[Policy] warmed up")

    # ===== 4) 设定开环推理策略 =====
    # 当 N>1：每 N 步推一次，并取 chunk 前 N 个动作回填；
    # 当 N=1：使用 step_stride/chunk_take 的细粒度配置。
    N = args.infer_steps
    infer_stride = N if N > 1 else args.step_stride   #两次推理之间在时间轴上隔多少步
    chunk_take = N if N > 1 else args.chunk_take      #
    infer_points = []    #记录每一次是在哪个时间步 t 触发了推理
    chunk_records = []   #每次推理存一条结构化信息（如 start_step、fill_len、当时的 state、截断后的 pred_chunk 等），方便复现和分析


    run=vlalab.init(project="pi5_open_loop_eval",
                config={
                    "model": "pi05_double_lora",
                    "checkpoint": args.checkpoint_dir,
                    "task_prompt": args.prompt,
                    "inference_freq": 1.0,
                    "action_dim": 14,
                    "num_images": 2,
                    "action_type": "delta",
                    "vlalab_pose_arm": args.vlalab_pose_arm,
                }
                )


    # ===== 5) 主循环：按 stride 采样观测 -> 推理 chunk -> 回填预测 =====
    # 这里是“开环”评估：每次推理仅依赖当前观测，不使用未来 GT 纠偏。
    for t in range(0, total_steps - 1, infer_stride):
        t_read0 = time.time()
        front_img = front_reader.read_frame(t)
        wrist_img = wrist_reader.read_frame(t)
        video_read_ms = (time.time() - t_read0) * 1000.0

        obs = {
            args.obs_front_key: front_img,
            args.obs_wrist_key: wrist_img,
            args.obs_state_key: states[t],
            args.obs_prompt_key: args.prompt,
        }
        t_infer0 = time.time()
        result = policy.infer(obs)
        inference_latency_ms = (time.time() - t_infer0) * 1000.0

        pred_chunk = np.asarray(result["actions"], dtype=np.float32)  # (10, 14)
        print("pred_chunk.shape", pred_chunk.shape)# (10, 14)
        print("chunk_take", chunk_take)#10
        # fill_len 受三者约束：期望回填长度、模型 chunk 实际长度、剩余时间步。
        #每次推理用chunk_take个动作，但是模型可能返回的比chunk_take多，所以需要截断。
        fill_len = min(chunk_take, len(pred_chunk), total_steps - t)

        pred_state[t:t + fill_len] = pred_chunk[:fill_len]

        st = states[t]
        pose, gripper = state14_to_pose_and_gripper(st, args.vlalab_pose_arm)
        # action 与 pred_state 回填一致：用 fill_len，而非 chunk_take（末尾步可能更短）。
        vlalab.log(
            {
                "state": st.tolist(),
                "pose": pose,
                "gripper": gripper,
                "action": pred_chunk[:fill_len].tolist(),
                "images": {
                    "front": front_img,
                    "wrist": wrist_img,
                },
                "inference_latency_ms": inference_latency_ms,
                "transport_latency_ms": 0.0,
                "custom_metric_ms": video_read_ms,
            }
        )
            
        infer_points.append(t)
        chunk_records.append(
            {
                "start_step": int(t),
                "fill_len": int(fill_len),
                "prompt": args.prompt,
                "state14": states[t].tolist(),
                "pred_chunk14": pred_chunk[:chunk_take].tolist(),
            }
        )
        if t % 50 == 0:
            print(f"[Progress] {t}/{total_steps}")

    # 释放视频句柄，避免资源泄漏。
    front_reader.close()
    wrist_reader.close()
    print(f"[Done] num_inferences={len(infer_points)}")

    # ===== 6) 保存结构化结果（JSON）=====
    # 记录配置、全序列 GT/Pred、推理触发点和每次 chunk 细节，便于复现实验与二次分析。
    json_path = os.path.join(args.output_dir, f"episode_{args.episode_id}_{ckpt_slug}_{timestamp}.json")
    payload = {
        "episode_id": args.episode_id,
        "dataset_dir": args.dataset_dir,
        "config_name": args.config_name,
        "checkpoint_dir": args.checkpoint_dir,
        "action_format": "14D_axis_angle_dual",
        "layout": "left7+right7",
        "infer_steps": N,
        "infer_stride": infer_stride,
        "chunk_take": chunk_take,
        "num_inferences": len(infer_points),
        "prompt": args.prompt,
        "obs_front_key": args.obs_front_key,
        "obs_wrist_key": args.obs_wrist_key,
        "obs_state_key": args.obs_state_key,
        "obs_prompt_key": args.obs_prompt_key,
        "timestamp": timestamp,
        "gt_state": gt_state.tolist(),
        "pred_state": pred_state.tolist(),
        "infer_points": infer_points,
        "chunk_records": chunk_records,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[OK] json={json_path}")



    vlalab.finish()
    # ===== 7) 可视化 14 维动作轨迹 =====
    # 每一维单独子图，对比 GT 与 Pred；N>1 时额外标出推理触发点。
    dim_names = [
        "L_x", "L_y", "L_z", "L_ax", "L_ay", "L_az", "L_grip",
        "R_x", "R_y", "R_z", "R_ax", "R_ay", "R_az", "R_grip",
    ]
    fig, axes = plt.subplots(14, 1, figsize=(14, 30), sharex=True)
    x_axis = np.arange(total_steps)

    for i, ax in enumerate(axes):
        if N > 1:
            for ip in infer_points:
                ax.axvline(x=ip, color="red", linestyle=":", linewidth=0.5, alpha=0.35)
        ax.plot(x_axis, gt_state[:, i], label="GT", color="tab:blue", linewidth=1.0)
        ax.plot(x_axis, pred_state[:, i], label="Pred", color="tab:orange", linewidth=1.0)
        ax.set_ylabel(dim_names[i])
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(loc="upper right")

    axes[-1].set_xlabel("Step")
    fig.suptitle(
        f"OpenPI Dual-arm Inference vs GT (episode {args.episode_id})\n"
        f"14D axis-angle, N={N}, num_inferences={len(infer_points)}",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.98])
    png_path = os.path.join(args.output_dir, f"episode_{args.episode_id}_{ckpt_slug}_{timestamp}.png")
    fig.savefig(png_path, dpi=150)
    print(f"[OK] figure={png_path}")


if __name__ == "__main__":
    main()

