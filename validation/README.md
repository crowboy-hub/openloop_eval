# double_real_deploy/validation

这个目录用于**真机部署前/部署时验证**，全部脚本均为“验证优先”，默认不下发运动控制命令。

重点：`ssh 地址/端口/机器人端口/server 端口/超时` 等参数都支持**命令行传入**，不需要改脚本源码。  
`deploy_config.py` 仅作为默认值来源。

## 通用参数（多数脚本支持）

- 网络与 server：
  - `--mode {local,ssh}`
  - `--server-host`
  - `--server-port`
  - `--timeout`
- SSH：
  - `--ssh-host`
  - `--ssh-user`
  - `--ssh-port`
  - `--ssh-key-path`
  - `--local-tunnel-port`
- 机器人：
  - `--robot-ip`
  - `--robot-port-left`
  - `--robot-port-right`
  - `--gripper-port-left`
  - `--gripper-port-right`
- 相机：
  - `--camera-config`（json 文件，支持 list 或 `{ "cameras": [...] }`）
  - `--image-quality`

## 参数注释（逐个解释）

- `--mode {local,ssh}`
  - 作用：选择连接 server 的方式。
  - `local`：直接连 `--server-host:--server-port`。
  - `ssh`：先建 SSH 隧道，再通过本地转发端口连 server。
- `--server-host`
  - 作用：server 地址（仅 `local` 模式直连时生效）。
  - 常用：`127.0.0.1`（本机）或服务器内网 IP。
- `--server-port`
  - 作用：server 监听端口（远端真实端口）。
  - 必须与 server 启动端口一致（例如 `8007`）。
- `--timeout`
  - 作用：socket 超时时间（秒）。
  - 网络较慢时可适当加大（例如 `10`）。

- `--ssh-host`
  - 作用：SSH 登录目标主机（GPU 服务器地址）。
  - 仅 `--mode ssh` 时使用。
- `--ssh-user`
  - 作用：SSH 用户名（例如 `jikangye`）。
  - 仅 `--mode ssh` 时使用。
- `--ssh-port`
  - 作用：SSH 端口，默认 `22`。
  - 仅 `--mode ssh` 时使用。
- `--ssh-key-path`
  - 作用：SSH 私钥路径（建议绝对路径，或相对当前目录）。
  - 不传时使用 `deploy_config.py` 对应默认 key 名。
- `--local-tunnel-port`
  - 作用：本地转发端口（`ssh -L <local>:127.0.0.1:<server-port>` 里的 `<local>`）。
  - 不传时默认等于 `--server-port`。
  - 当本地该端口被占用时，改成其他端口（如 `18007`）。

- `--robot-ip`
  - 作用：Polymetis 服务地址（机器人控制主机地址）。
  - 常用：`localhost`（同机部署）。
- `--robot-port-left`
  - 作用：左臂 RobotInterface 端口。
  - 示例：`50051`。
- `--robot-port-right`
  - 作用：右臂 RobotInterface 端口。
  - 示例：`50053`。
- `--gripper-port-left`
  - 作用：左夹爪 GripperInterface 端口。
  - 示例：`50052`；若无左夹爪可不配或忽略对应验证。
- `--gripper-port-right`
  - 作用：右夹爪 GripperInterface 端口。
  - 示例：`50054`；若无右夹爪可不配或忽略对应验证。

- `--camera-config`
  - 作用：相机配置 json 路径（覆盖 `deploy_config.py` 内 `CAMERA_CONFIG`）。
  - 内容要求：必须包含两路名字 `front_view` 和 `wrist_view`。
  - 支持两种格式：
    - 直接是数组：`[{"name": ...}, ...]`
    - 字典包装：`{"cameras": [{"name": ...}, ...]}`
- `--image-quality`
  - 作用：JPEG 压缩质量（1~100）。
  - 值越大图像越清晰，网络带宽占用也越高；常用 `70~90`。

- `--checkpoint-dir`（仅 `validate_cameras_and_config.py`）
  - 作用：用于占位符检查，确认 checkpoint 路径不是模板值。
  - 不会加载模型，仅做配置完整性检查。
- `--task-prompt`（仅 `validate_cameras_and_config.py`）
  - 作用：用于检查是否为空字符串，避免 server 推理时 prompt 缺失。

## 验证顺序（推荐）

### 1) 验证基础链路：能否连接 server

命令（在 `double_real_deploy` 下执行）：

```bash
uv run python validation/validate_link_connectivity.py \
  --mode ssh \
  --server-port 8007 \
  --ssh-host 115.190.134.186 \
  --ssh-user jikangye \
  --ssh-port 22 \
  --ssh-key-path ./robot_inference/keys/id_server
```

验证内容：
- 机器人端能连上 server（本地或 SSH 隧道）
- `reset -> reset_ack` 协议握手正常

---

### 2) 验证机器人接口：实机状态能否读取

命令：

```bash
uv run python validation/validate_robot_interfaces.py \
  --robot-ip localhost \
  --robot-port-left 50051 \
  --robot-port-right 50053 \
  --gripper-port-left 50052 \
  --gripper-port-right 50054
```

验证内容：
- 左右臂 Polymetis 接口可连接
- 左右臂末端位姿可读取
- 夹爪状态可读取（若配置了夹爪端口）

---

### 3) 验证相机与关键配置

命令：

```bash
uv run python validation/validate_cameras_and_config.py \
  --camera-config ./robot_inference/control/cameras/camera_config.json \
  --checkpoint-dir /path/to/checkpoint \
  --ssh-host 115.190.134.186 \
  --task-prompt "Pick up the orange and put it into the bowl."
```

验证内容：
- `deploy_config.py` 是否仍有明显占位符（例如 TODO 序列号）
- `front_view` 与 `wrist_view` 是否都能采到帧

---

### 4) 验证“实机 -> 服务器”上行

命令：

```bash
uv run python validation/validate_robot_to_server_upload.py \
  --mode ssh \
  --server-port 8007 \
  --ssh-host 115.190.134.186 \
  --ssh-user jikangye \
  --ssh-key-path ./robot_inference/keys/id_server \
  --robot-ip localhost \
  --robot-port-left 50051 \
  --robot-port-right 50053 \
  --gripper-port-left 50052 \
  --gripper-port-right 50054
```

验证内容：
- 从实机采集：
  - 双臂位姿+夹爪状态
  - front/wrist 两路图像（JPEG+base64）
- observation 能成功发送到 server（打印发送字节数）

---

### 5) 验证“服务器 -> 实机”下行（不执行动作）

命令：

```bash
uv run python validation/validate_server_to_robot_no_motion.py \
  --mode ssh \
  --server-port 8007 \
  --ssh-host 115.190.134.186 \
  --ssh-user jikangye \
  --ssh-key-path ./robot_inference/keys/id_server \
  --robot-ip localhost \
  --robot-port-left 50051 \
  --robot-port-right 50053
```

验证内容：
- server 能基于真实 observation 返回 `action_sequence`
- 客户端可收到动作数组（打印 shape 和首个 action）
- **不会调用任何机器人运动控制接口**，仅做接收验证

## 常见命令变体

- 本地模式验证（不走 ssh）：
  ```bash
  uv run python validation/validate_link_connectivity.py --mode local --server-host 127.0.0.1 --server-port 8007
  ```
- 自定义超时（弱网时）：
  ```bash
  uv run python validation/validate_server_to_robot_no_motion.py --mode ssh --timeout 10
  ```

## 你提到的两个核心问题对应脚本

- “实机能否发送数据到服务器”：`validate_robot_to_server_upload.py`
- “服务器数据能否发送到实机（不执行动作）”：`validate_server_to_robot_no_motion.py`

