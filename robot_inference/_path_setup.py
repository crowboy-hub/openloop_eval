"""
双臂部署路径工具（完全独立，不复用 realworld_deploy 代码）。
"""

from pathlib import Path
import sys

ROBOT_INFERENCE_DIR = Path(__file__).parent.resolve()
DOUBLE_DEPLOY_DIR = ROBOT_INFERENCE_DIR.parent
KEYS_DIR = ROBOT_INFERENCE_DIR / "keys"

for p in [
    DOUBLE_DEPLOY_DIR,
    ROBOT_INFERENCE_DIR,
    ROBOT_INFERENCE_DIR / "configs",
    ROBOT_INFERENCE_DIR / "control",
    ROBOT_INFERENCE_DIR / "control" / "cameras",
]:
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)


def get_keys_dir() -> Path:
    return KEYS_DIR


def get_ssh_key_path(key_name: str = "id_server") -> str:
    key_path = get_keys_dir() / key_name
    if not key_path.exists():
        raise FileNotFoundError(
            f"SSH key not found: {key_path}. "
            "请把密钥放到 double_real_deploy/robot_inference/keys/ 目录。"
        )
    return str(key_path)

