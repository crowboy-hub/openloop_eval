#!/usr/bin/env bash
set -euo pipefail

# =========================
# 路径配置（按需修改）
# =========================
SCRIPT_DIR="/data2/liteng/project/yinmenghao_pi05/double_real_deploy/rtc_open_loop_eval"
PY_SCRIPT="${SCRIPT_DIR}/compare_rtc_baseline.py"

# 输入文件
RTC_JSON="${SCRIPT_DIR}/outputs/episode_0_double_orange_lora_v6_13332_rtc_20260423_161826.json"
BASELINE_JSON="${SCRIPT_DIR}/outputs/episode_0_double_orange_lora_v6_13332_baseline_20260423_162055.json"

# 输出配置
OUTPUT_DIR="${SCRIPT_DIR}/outputs"
TAG="episode0_20260423"

# 额外参数（可选，支持命令行追加覆盖）
EXTRA_ARGS=("$@")

cd "${SCRIPT_DIR}"

python "${PY_SCRIPT}" \
  --rtc_json "${RTC_JSON}" \
  --baseline_json "${BASELINE_JSON}" \
  --output_dir "${OUTPUT_DIR}" \
  --tag "${TAG}" \
  "${EXTRA_ARGS[@]}"
