#!/usr/bin/env bash
set -euo pipefail

# =========================
# 项目根目录与脚本路径（显式指定）
# =========================
PROJECT_ROOT="/data2/liteng/project/yinmenghao_pi05"
CHECKPOINT_ROOT="/data2/liteng/project/yinmenghao_pi05/checkpoints/double_orange_lora/pi05_double_lora"
SCRIPT_PATH="${PROJECT_ROOT}/double_real_deploy/rtc_open_loop_eval/eval_on_dataset_openpi_dual_rtc.py"
CHECKPOINT_DIR="${CHECKPOINT_ROOT}/double_orange_lora_v6/13332"
DATASET_DIR="/data2/liteng/data/PI/double_test"
OUTPUT_DIR="${PROJECT_ROOT}/double_real_deploy/rtc_open_loop_eval/outputs"
EXTRA_ARGS=("$@")

# =========================
# 评估参数（可按需修改）
# =========================
EPISODE_ID=0
MODE="rtc"   # rtc | baseline
# MODE="baseline"   # rtc | baseline
SMIN=6
# SMIN=5
DINIT=4
DELAY_BUFFER_SIZE=10
# CONTROL_DT=0.075
CONTROL_DT=0.15
# CONTROL_DT=0.05
PROMPT="Pick up the orange and put it into the bowl."
CUDA_DEVICE=4
SERVER_HOST="127.0.0.1"
SERVER_PORT=8017
SOCKET_TIMEOUT=60

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export CUDA_HOME="${CONDA_PREFIX}"
  export PATH="${CONDA_PREFIX}/bin:${PATH}"
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

cd "${PROJECT_ROOT}"

uv run python "${SCRIPT_PATH}" \
  --checkpoint_dir "${CHECKPOINT_DIR}" \
  --dataset_dir "${DATASET_DIR}" \
  --episode_id "${EPISODE_ID}" \
  --mode "${MODE}" \
  --smin "${SMIN}" \
  --dinit "${DINIT}" \
  --delay_buffer_size "${DELAY_BUFFER_SIZE}" \
  --control_dt "${CONTROL_DT}" \
  --server_host "${SERVER_HOST}" \
  --server_port "${SERVER_PORT}" \
  --socket_timeout "${SOCKET_TIMEOUT}" \
  --prompt "${PROMPT}" \
  --output_dir "${OUTPUT_DIR}" \
  "${EXTRA_ARGS[@]}"
