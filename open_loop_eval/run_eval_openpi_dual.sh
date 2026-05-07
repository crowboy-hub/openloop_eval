#!/usr/bin/env bash
set -euo pipefail

# =========================
# 项目根目录与脚本路径（显式指定）
# =========================
PROJECT_ROOT="/home/liteng/project/yinmenghao_pi05"
CHECKPOINT_ROOT="/home/liteng/project/yinmenghao_pi05/checkpoints/double_orange_lora/pi05_double_lora"
SCRIPT_PATH="${PROJECT_ROOT}/double_real_deploy/open_loop_eval/eval_on_dataset_openpi_dual.py"
CHECKPOINT_DIR="${CHECKPOINT_ROOT}/double_orange_lora_v6/13332"
DATASET_DIR="/data2/liteng/data/PI/double_test"
OUTPUT_DIR="${PROJECT_ROOT}/double_real_deploy/open_loop_eval/outputs"

# =========================
# 评估参数（可按需修改）
# =========================
CONFIG_NAME="pi05_double_lora"
EPISODE_ID=0
INFER_STEPS=1
PROMPT="Pick up the orange and put it into the bowl."
CUDA_DEVICE=4
VLALAB_POSE_ARM="right"
# policy.infer() observation keys (switch these for different input transforms)
OBS_FRONT_KEY="observation/front_image"
OBS_WRIST_KEY="observation/wrist_image"
OBS_STATE_KEY="observation/state"
OBS_PROMPT_KEY="prompt"

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export CUDA_HOME="${CONDA_PREFIX}"
  export PATH="${CONDA_PREFIX}/bin:${PATH}"
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

cd "${PROJECT_ROOT}"

# 与训练脚本一致：通过 uv run 使用项目环境解析依赖。
# vlalab 通常装在 conda/本机环境而不在项目 pyproject 里，故用 --with 注入，避免与「python -c import vlalab」用的解释器不一致。
uv run --with vlalab python "${SCRIPT_PATH}" \
  --checkpoint_dir "${CHECKPOINT_DIR}" \
  --config_name "${CONFIG_NAME}" \
  --dataset_dir "${DATASET_DIR}" \
  --episode_id "${EPISODE_ID}" \
  -N "${INFER_STEPS}" \
  --prompt "${PROMPT}" \
  --output_dir "${OUTPUT_DIR}" \
  --obs_front_key "${OBS_FRONT_KEY}" \
  --obs_wrist_key "${OBS_WRIST_KEY}" \
  --obs_state_key "${OBS_STATE_KEY}" \
  --obs_prompt_key "${OBS_PROMPT_KEY}" \
  --vlalab_pose_arm "${VLALAB_POSE_ARM}"
