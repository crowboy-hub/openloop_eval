"""
double_real_deploy 唯一配置入口（server 与实机 client 共用的默认参数源）。

## 这个文件的定位
- 你可以把它理解成“默认值集合”：
  - server 端脚本会从这里读取：端口、checkpoint、动作安全限幅等
  - 实机端 client 会从这里读取：Polymetis 端口、相机序列号、动作缩放等
- 你也可以在运行验证脚本时用命令行覆盖（validation 脚本已支持 CLI 覆盖）：
  - 例如临时更换 `SSH_HOST`、`SERVER_PORT`、机器人端口等，不必改源码

## 关键参数分组与含义（高频使用）

### 1) 模式
- `RUN_MODE`:
  - `"ssh"`：推理在远端 GPU 服务器，实机端通过 SSH tunnel 访问
  - `"local"`：推理也在本机（仅调试）

### 2) SSH（仅 RUN_MODE=ssh）
- `SSH_HOST/SSH_USER/SSH_PORT`：用于建立 `ssh -L` 端口转发
- `SSH_KEY_NAME`：私钥文件名（路径固定在 `robot_inference/keys/`）

### 3) 推理服务（server）
- `SERVER_IP`：server 绑定地址（通常 `0.0.0.0`）
- `SERVER_PORT`：TCP 端口（client 与 validation 脚本会连接它）
- `CHECKPOINT_DIR`：必须是“GPU 服务器上”的 checkpoint 绝对路径
- `TASK_PROMPT`：默认任务指令（client/评估可覆盖）
- `TARGET_CHUNK_SIZE`/`INFERENCE_FREQ`：推理 chunk 与频率

### 4) 动作安全（server 侧限幅）
- `ENABLE_ACTION_LIMIT`：是否启用裁剪/限幅
- `SAFE_WORKSPACE_LEFT/RIGHT`：双臂工作空间边界（上线前必须按真实工作台校准）
- `MAX_POS_DELTA_PER_STEP`：单步最大位移（米）
- `MAX_ROT_DELTA_PER_STEP`：单步最大旋转变化（axis-angle 范数，弧度）

### 5) 实机端执行（robot client）
- `ROBOT_IP`：Polymetis 服务地址（同机常用 `localhost`）
- `ROBOT_PORT_LEFT/RIGHT`：左右臂端口
- `GRIPPER_PORT_LEFT/RIGHT`：左右夹爪端口（无夹爪可置为 None）
- `CARTESIAN_KX/KXD`：笛卡尔阻抗参数
- `ACTION_SCALE`：动作缩放（首次上机建议 0.3~0.5）
- `STEPS_PER_INFERENCE`：每次收到 chunk 后实际执行多少步

### 6) 相机
- `CAMERA_CONFIG`：必须包含两路且名字必须是：
  - `wrist_view`（腕部视角）
  - `front_view`（前视相机）
- `serial_number`：必须替换为真实序列号
- `IMAGE_QUALITY`：JPEG 压缩质量（带宽/清晰度权衡）

## 与其他脚本的关系（思路）
1) server 启动后监听 `SERVER_PORT`
2) 实机端 client 周期性采集（相机+双臂状态）并发 observation
3) server 返回 action_sequence（14D chunk）
4) client 按 `ACTION_SCALE` 等策略执行（可逐步加大幅度）
"""

# ==================== 模式开关 ====================
# "ssh"  : 远程 GPU 推理 + 本地双臂执行（推荐，与你当前场景一致）
# "local": 本地推理 + 本地双臂执行（仅调试用）
RUN_MODE = "ssh"


# ==================== 远程推理 SSH（RUN_MODE=ssh 时生效） ====================
# 远程推理服务器地址（GPU 机器）
SSH_HOST = "115.190.134.186"     # TODO: 改成你的远程 GPU 地址
# SSH 登录用户名
SSH_USER = "jikangye"            # TODO: 改成你的 SSH 用户名
# SSH 端口，默认 22
SSH_PORT = 22
# SSH 私钥文件名（文件应位于 double_real_deploy/robot_inference/keys/ 下）
SSH_KEY_NAME = "id_server"


# ==================== 推理服务（server） ====================
# server 监听地址，通常保持 0.0.0.0
SERVER_IP = "0.0.0.0"
# server 端口，client 会连接这个端口
SERVER_PORT = 8007
# 同时允许的客户端数量（一般 1）
MAX_CLIENTS = 1
# socket 读写超时
SOCKET_TIMEOUT = 5.0
# 单次接收缓冲区大小（字节）
BUFFER_SIZE = 65536
# JSON 编码
ENCODING = "utf-8"
# 是否打印详细日志
VERBOSE = True

# 训练配置名称：双臂使用 pi05_double_lora
CONFIG_NAME = "pi05_double_lora"
# 关键：填“远程 GPU 服务器上”的 checkpoint 绝对路径（不是你本地电脑路径）
# 例如：/home/xxx/openpi/checkpoints/.../29999
 


CHECKPOINT_DIR="/home/liteng/project/yinmenghao_pi05/checkpoints/double_orange_lora/pi05_double_lora/double_orange_lora_v1/20000"
# 推理设备，通常 cuda
DEVICE = "cuda"
# 任务文本指令（prompt）
# 依据数据集: data/PI/data/double/meta/tasks.jsonl
TASK_PROMPT = "Pick up the orange and put it into the bowl."
# 双臂动作维度固定 14（left7 + right7）
ACTION_DIM = 14
# 每次下发动作 chunk 的使用长度
TARGET_CHUNK_SIZE = 8
# 推理频率（Hz）
INFERENCE_FREQ = 10.0

# 动作放大系数（先保持 1.0，确认稳定后再微调）
ACTION_AMPLIFY_POS = 1.0
ACTION_AMPLIFY_ROT = 1.0
# 是否启用安全限幅（建议 True）
ENABLE_ACTION_LIMIT = True
# 每步最大位置变化（米）
MAX_POS_DELTA_PER_STEP = 0.03
# 每步最大旋转变化（轴角范数，弧度）
MAX_ROT_DELTA_PER_STEP = 0.08

# 左臂/右臂工作空间边界（非常重要）
# TODO: 上线前根据真实工作台范围修改，避免撞机
SAFE_WORKSPACE_LEFT = {
    "x": [0.15, 0.80],
    "y": [-0.60, 0.20],
    "z": [0.02, 0.65],
}
SAFE_WORKSPACE_RIGHT = {
    "x": [0.15, 0.80],
    "y": [-0.20, 0.60],
    "z": [0.02, 0.65],
}


# ==================== 本地双臂执行端（robot client） ====================
# 运行 Polymetis 服务的主机地址（同机通常 localhost）
ROBOT_IP = "localhost"

# 左右臂机器人控制端口
# TODO: 根据实机端口修改
ROBOT_PORT_LEFT = 50051
ROBOT_PORT_RIGHT = 50053

# 左右夹爪端口（没有夹爪可设为 None）
# TODO: 根据实机端口修改
GRIPPER_PORT_LEFT = 50052
GRIPPER_PORT_RIGHT = 50054

# 笛卡尔阻抗控制参数（越小越柔和）
CARTESIAN_KX = [250.0, 250.0, 250.0, 20.0, 20.0, 20.0]
CARTESIAN_KXD = [30.0, 30.0, 30.0, 3.0, 3.0, 3.0]

# 动作缩放（首次上机建议 0.3~0.5）
ACTION_SCALE = 0.4
# 每次推理返回 chunk 后，本地实际执行前多少步
STEPS_PER_INFERENCE = 4


# ==================== 相机（front_view + wrist_view） ====================
# 与训练保持一致：两路图像，名字必须保持 front_view / wrist_view
# 依据数据集 info.json: 分辨率 1920x1080, fps=30
CAMERA_CONFIG = [
    {
        # 腕部视角（名称不要改）
        "name": "wrist_view",
        # 常见 realsense / usb
        "type": "realsense",
        # TODO: 改为腕部相机真实序列号
        "serial_number": "TODO_REPLACE_WRIST_SERIAL",
        "width": 1920,
        "height": 1080,
        "fps": 30,
        "enable_depth": True,
        "enable_color": True,
        "align_depth_to_color": True,
    },
    {
        # 前视相机（名称不要改）
        "name": "front_view",
        "type": "realsense",
        # TODO: 改为前视相机真实序列号
        "serial_number": "TODO_REPLACE_FRONT_SERIAL",
        "width": 1920,
        "height": 1080,
        "fps": 30,
        "enable_depth": True,
        "enable_color": True,
        "align_depth_to_color": True,
    },
]
# 图像 JPEG 压缩质量（1-100，越高越清晰也越耗带宽）
IMAGE_QUALITY = 80

