#!/usr/bin/env bash
set -euo pipefail

# =========================
# Project paths
# =========================
PROJECT_ROOT="/data2/liteng/project/yinmenghao_pi05"
SCRIPT_PATH="${PROJECT_ROOT}/double_real_deploy/open_loop_eval/open_eval_on_dataset_pi05_dual_green_apple.py"

# Update these to your checkpoint and dataset locations.
CHECKPOINT_ROOT="${PROJECT_ROOT}/checkpoints/dual_green_apple_pass_lora/pi05_dual_green_apple_pass"
CHECKPOINT_DIR="${CHECKPOINT_ROOT}/dual_green_apple_pass_lora_v1/19999"
DATASET_DIR="/data2/liteng/data/PI/dual_green_apple_pass"
OUTPUT_DIR="${PROJECT_ROOT}/double_real_deploy/open_loop_eval/outputs/dual_green_apple_pass"

# =========================
# Evaluation settings
# =========================
CONFIG_NAME="pi05_dual_green_apple_pass"
EPISODE_ID=75
INFER_STEPS=1
PROMPT="Put the apple in the bowl."
# If CUDA_VISIBLE_DEVICES is already set by caller, keep it.
# Otherwise default to a single device id here.
CUDA_DEVICE=4
VLALAB_POSE_ARM="right"

# policy.infer() observation keys for DualGreenApplePassInputs
OBS_HEAD_KEY="head_fpv"
OBS_THIRD_KEY="third_front"
OBS_STATE_KEY="state"
OBS_PROMPT_KEY="prompt"
VIDEO_HEAD_DIRNAME="head_fpv"
VIDEO_THIRD_DIRNAME="third_front"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${CUDA_DEVICE}}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
# JAX/XLA memory behavior defaults (override from shell if needed).
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.70}"
export XLA_PYTHON_CLIENT_ALLOCATOR="${XLA_PYTHON_CLIENT_ALLOCATOR:-platform}"
echo "[Runtime] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[Runtime] XLA_PYTHON_CLIENT_PREALLOCATE=${XLA_PYTHON_CLIENT_PREALLOCATE}"
echo "[Runtime] XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export CUDA_HOME="${CONDA_PREFIX}"
  export PATH="${CONDA_PREFIX}/bin:${PATH}"
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

cd "${PROJECT_ROOT}"

uv run --with vlalab python "${SCRIPT_PATH}" \
  --checkpoint_dir "${CHECKPOINT_DIR}" \
  --config_name "${CONFIG_NAME}" \
  --dataset_dir "${DATASET_DIR}" \
  --episode_id "${EPISODE_ID}" \
  -N "${INFER_STEPS}" \
  --prompt "${PROMPT}" \
  --output_dir "${OUTPUT_DIR}" \
  --obs_head_key "${OBS_HEAD_KEY}" \
  --obs_third_key "${OBS_THIRD_KEY}" \
  --obs_state_key "${OBS_STATE_KEY}" \
  --obs_prompt_key "${OBS_PROMPT_KEY}" \
  --video_head_dirname "${VIDEO_HEAD_DIRNAME}" \
  --video_third_dirname "${VIDEO_THIRD_DIRNAME}" \
  --vlalab_pose_arm "${VLALAB_POSE_ARM}"
