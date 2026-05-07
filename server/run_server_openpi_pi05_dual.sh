#!/usr/bin/env bash
set -euo pipefail

# =========================
# 项目根目录与脚本路径（显式指定）
# =========================
PROJECT_ROOT="/Users/yxgn-lt/Desktop/liteng/project/yinmenghao_pi05"
SCRIPT_PATH="${PROJECT_ROOT}/double_real_deploy/server/inference_server_openpi_pi05_dual.py"
CUDA_DEVICE=0

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export CUDA_HOME="${CONDA_PREFIX}"
  export PATH="${CONDA_PREFIX}/bin:${PATH}"
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

cd "${PROJECT_ROOT}"

# 与训练脚本一致：通过 uv run 使用项目环境解析依赖
uv run python "${SCRIPT_PATH}"
