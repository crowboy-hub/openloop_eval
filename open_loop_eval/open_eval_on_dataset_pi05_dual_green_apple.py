#!/usr/bin/env python3
"""
Dual-arm OpenPI Pi0.5 green-apple-pass offline open-loop evaluation (14D).

This is a standalone evaluator for the green-apple task. It does not reuse
the legacy front/wrist wrapper path. Policy observations are built directly
with task-specific keys:
  - image: --obs_head_key / --obs_third_key
  - state: --obs_state_key
  - prompt: --obs_prompt_key
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
    parquet_path = os.path.join(dataset_dir, "data", "chunk-000", f"episode_{episode_id:06d}.parquet")
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"Parquet not found: {parquet_path}")
    return pd.read_parquet(parquet_path)


class VideoFrameReader:
    def __init__(self, video_path: str):
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.path = video_path

    def read_frame(self, frame_idx: int) -> np.ndarray:
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self.cap.read()
        if not ret:
            raise RuntimeError(f"Read frame failed: idx={frame_idx}, total={self.total_frames}, path={self.path}")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        self.cap.release()


def state14_to_pose_and_gripper(state14: np.ndarray, arm: str) -> tuple[list[float], float]:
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
    norm = os.path.abspath(checkpoint_dir).rstrip(os.sep)
    tail = os.path.basename(norm) or "checkpoint"
    parent = os.path.basename(os.path.dirname(norm))
    slug = f"{parent}_{tail}" if parent else tail
    for ch in (os.sep, os.altsep):
        if ch:
            slug = slug.replace(ch, "_")
    return slug


def patch_jax_layout_compat() -> None:
    try:
        import jax.experimental.layout as jax_layout
    except Exception:
        return
    if hasattr(jax_layout, "DeviceLocalLayout"):
        return

    class DeviceLocalLayout:  # noqa: N801
        pass

    jax_layout.DeviceLocalLayout = DeviceLocalLayout


def main() -> None:
    parser = argparse.ArgumentParser(description="Dual-arm OpenPI green-apple offline open-loop evaluation")
    parser.add_argument("--checkpoint_dir", type=str, required=True, help="OpenPI checkpoint directory")
    parser.add_argument("--config_name", type=str, default="pi05_dual_green_apple_pass", help="Train config name")
    parser.add_argument("--dataset_dir", type=str, required=True, help="LeRobot dataset directory")
    parser.add_argument("--episode_id", type=int, default=0, help="Episode index")
    parser.add_argument("--step_stride", type=int, default=1, help="Inference stride (used when -N=1)")
    parser.add_argument("--chunk_take", type=int, default=1, help="Take first K chunk actions (used when -N=1)")
    parser.add_argument("-N", "--infer_steps", type=int, default=1, help="Infer every N steps and take first N actions")
    parser.add_argument("--prompt", type=str, default="Pass the green apple between both arms safely.", help="Task prompt")
    parser.add_argument("--obs_head_key", type=str, default="head_fpv", help="Observation key for head camera image")
    parser.add_argument("--obs_third_key", type=str, default="third_front", help="Observation key for third camera image")
    parser.add_argument("--obs_state_key", type=str, default="state", help="Observation key for state vector")
    parser.add_argument("--obs_prompt_key", type=str, default="prompt", help="Observation key for prompt text")
    parser.add_argument(
        "--video_head_dirname",
        type=str,
        default="head_fpv",
        help="Dataset videos/chunk-000/<name>/episode_xxxxxx.mp4 directory for head camera",
    )
    parser.add_argument(
        "--video_third_dirname",
        type=str,
        default="third_front",
        help="Dataset videos/chunk-000/<name>/episode_xxxxxx.mp4 directory for third camera",
    )
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument(
        "--vlalab_pose_arm",
        type=str,
        choices=("left", "right"),
        default="right",
        help="vlalab pose/gripper arm selection from 14D state",
    )
    args = parser.parse_args()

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
        f"head={args.obs_head_key}, third={args.obs_third_key}, "
        f"state={args.obs_state_key}, prompt={args.obs_prompt_key}"
    )
    print(
        "[Config] video_dirs="
        f"head={args.video_head_dirname}, third={args.video_third_dirname}"
    )

    df = load_episode_parquet(args.dataset_dir, args.episode_id)
    total_steps = len(df)
    if total_steps < 2:
        raise ValueError(f"Episode too short: {total_steps}")
    print(f"[Dataset] episode={args.episode_id}, steps={total_steps}")

    head_video_path = os.path.join(
        args.dataset_dir, "videos", "chunk-000", args.video_head_dirname, f"episode_{args.episode_id:06d}.mp4"
    )
    third_video_path = os.path.join(
        args.dataset_dir, "videos", "chunk-000", args.video_third_dirname, f"episode_{args.episode_id:06d}.mp4"
    )
    head_reader = VideoFrameReader(head_video_path)
    third_reader = VideoFrameReader(third_video_path)

    states = np.asarray(df["state"].tolist(), dtype=np.float32)
    actions_gt = np.asarray(df["actions"].tolist(), dtype=np.float32)
    if states.shape[1] != 14 or actions_gt.shape[1] != 14:
        raise ValueError(f"Expected 14D state/actions, got state={states.shape}, actions={actions_gt.shape}")

    gt_state = np.array(actions_gt, copy=True)
    pred_state = np.full_like(gt_state, fill_value=np.nan)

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

    dummy_obs = {
        args.obs_head_key: np.zeros((224, 224, 3), dtype=np.uint8),
        args.obs_third_key: np.zeros((224, 224, 3), dtype=np.uint8),
        args.obs_state_key: np.zeros(14, dtype=np.float32),
        args.obs_prompt_key: args.prompt,
    }
    _ = policy.infer(dummy_obs)
    print("[Policy] warmed up")

    n_steps = args.infer_steps
    infer_stride = n_steps if n_steps > 1 else args.step_stride
    chunk_take = n_steps if n_steps > 1 else args.chunk_take
    infer_points: list[int] = []
    chunk_records: list[dict] = []

    run = vlalab.init(
        project="pi5_open_loop_eval",
        config={
            "model": args.config_name,
            "checkpoint": args.checkpoint_dir,
            "task_prompt": args.prompt,
            "inference_freq": 1.0,
            "action_dim": 14,
            "num_images": 2,
            "action_type": "delta",
            "vlalab_pose_arm": args.vlalab_pose_arm,
            "obs_head_key": args.obs_head_key,
            "obs_third_key": args.obs_third_key,
        },
    )
    _ = run

    for t in range(0, total_steps - 1, infer_stride):
        t_read0 = time.time()
        head_img = head_reader.read_frame(t)
        third_img = third_reader.read_frame(t)
        video_read_ms = (time.time() - t_read0) * 1000.0

        obs = {
            args.obs_head_key: head_img,
            args.obs_third_key: third_img,
            args.obs_state_key: states[t],
            args.obs_prompt_key: args.prompt,
        }
        t_infer0 = time.time()
        result = policy.infer(obs)
        inference_latency_ms = (time.time() - t_infer0) * 1000.0

        pred_chunk = np.asarray(result["actions"], dtype=np.float32)
        fill_len = min(chunk_take, len(pred_chunk), total_steps - t)
        pred_state[t : t + fill_len] = pred_chunk[:fill_len]

        st = states[t]
        pose, gripper = state14_to_pose_and_gripper(st, args.vlalab_pose_arm)
        vlalab.log(
            {
                "state": st.tolist(),
                "pose": pose,
                "gripper": gripper,
                "action": pred_chunk[:fill_len].tolist(),
                "images": {
                    "head_fpv": head_img,
                    "third_front": third_img,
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

    head_reader.close()
    third_reader.close()
    print(f"[Done] num_inferences={len(infer_points)}")

    json_path = os.path.join(args.output_dir, f"episode_{args.episode_id}_{ckpt_slug}_{timestamp}.json")
    payload = {
        "episode_id": args.episode_id,
        "dataset_dir": args.dataset_dir,
        "config_name": args.config_name,
        "checkpoint_dir": args.checkpoint_dir,
        "action_format": "14D_axis_angle_dual",
        "layout": "left7+right7",
        "infer_steps": n_steps,
        "infer_stride": infer_stride,
        "chunk_take": chunk_take,
        "num_inferences": len(infer_points),
        "prompt": args.prompt,
        "obs_head_key": args.obs_head_key,
        "obs_third_key": args.obs_third_key,
        "obs_state_key": args.obs_state_key,
        "obs_prompt_key": args.obs_prompt_key,
        "video_head_dirname": args.video_head_dirname,
        "video_third_dirname": args.video_third_dirname,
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
    x_axis = np.arange(total_steps)

    for i, ax in enumerate(axes):
        if n_steps > 1:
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
        f"OpenPI Dual-arm Green-Apple Eval vs GT (episode {args.episode_id})\n"
        f"14D axis-angle, N={n_steps}, num_inferences={len(infer_points)}",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.98])
    png_path = os.path.join(args.output_dir, f"episode_{args.episode_id}_{ckpt_slug}_{timestamp}.png")
    fig.savefig(png_path, dpi=150)
    print(f"[OK] figure={png_path}")


if __name__ == "__main__":
    main()
