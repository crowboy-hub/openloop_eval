"""
兼容层：从统一配置文件导出 server 所需常量。
请在 `double_real_deploy/deploy_config.py` 修改参数。
"""

import os
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DEPLOY_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if DEPLOY_ROOT not in sys.path:
    sys.path.insert(0, DEPLOY_ROOT)

from deploy_config import (  # noqa: E402
    ACTION_AMPLIFY_POS,
    ACTION_AMPLIFY_ROT,
    ACTION_DIM,
    BUFFER_SIZE,
    CHECKPOINT_DIR,
    CONFIG_NAME,
    DEVICE,
    ENCODING,
    ENABLE_ACTION_LIMIT,
    INFERENCE_FREQ,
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

NUM_IMAGES = 2

