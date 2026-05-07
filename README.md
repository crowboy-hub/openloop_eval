# double_real_deploy

双臂平台（14D：left7 + right7）部署目录，结构尽量对齐 `realworld_deploy`，但代码独立维护。

## 目录

- `server/` 远程 GPU 推理服务（OpenPI Pi0.5，双臂 14D）
- `robot_inference/` 本地主机双臂执行客户端
- `sync/` 同步脚本占位（可按原目录扩展）

## 你只需要修改一个文件

- `deploy_config.py`
  - 包含 server + client + SSH + 双臂端口 + 相机序列号 + 安全边界全部参数
  - 修改完后可直接启动

## 部署顺序（新手建议）

1. 先在远程 GPU 启动 `server/inference_server_openpi_pi05_dual.py`
2. 本地先确认双臂 Polymetis 服务可连接（左右端口）
3. 启动 `robot_inference/inference_client_dual.py`
4. 保守参数开始：`ACTION_SCALE <= 0.5`

