#!/usr/bin/env python3
"""
验证链路连通性（实机端电脑运行；不依赖相机/机器人）。

## 功能
1) `local`：直连 `--server-host:--server-port`
2) `ssh`：通过 `ssh -L` 建立端口转发后连 localhost
3) 发送 `{"type":"reset"}` 并检查返回 `{"type":"reset_ack"}`

## 输入/输出格式

### 命令行输入（核心参数）
- `--mode {local,ssh}`：连接方式
- `--server-host/--server-port`：server 地址与端口
- `--timeout`：socket 超时（秒）
- `--ssh-host/--ssh-user/--ssh-port/--ssh-key-path`：仅 `ssh` 模式需要
- `--local-tunnel-port`：本地转发端口（端口冲突时改）

### Socket 输入/输出（逐行 JSON，以 '\\n' 分隔）
发送：
  {"type": "reset"}
接收（期望）：
  {"type": "reset_ack"}

## 举例
SSH 模式（端口转发到本地 18007）：
  python validate_link_connectivity.py --mode ssh \\
    --server-port 8007 --local-tunnel-port 18007 \\
    --ssh-host <GPU_IP> --ssh-user <USER> --ssh-key-path <KEY>

## 实现步骤/思路
1) 解析 CLI 参数（并允许用 deploy_config 作为默认值）
2) 若 `mode=ssh`：启动 `ssh -L <local>:127.0.0.1:<server-port>` 隧道
3) 连接 socket，发送 reset，接收并校验 reset_ack
4) 退出时关闭 socket/停止隧道
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import time
from pathlib import Path
from typing import Optional

# 允许在 validation/ 目录直接运行
DEPLOY_ROOT = Path(__file__).resolve().parents[1]
import sys

if str(DEPLOY_ROOT) not in sys.path:
    sys.path.insert(0, str(DEPLOY_ROOT))

from deploy_config import (  # noqa: E402
    BUFFER_SIZE,
    ENCODING,
    RUN_MODE,
    SERVER_PORT,
    SOCKET_TIMEOUT,
    SSH_HOST,
    SSH_KEY_NAME,
    SSH_PORT,
    SSH_USER,
)


def _default_ssh_key_path() -> str:
    key_path = DEPLOY_ROOT / "robot_inference" / "keys" / SSH_KEY_NAME
    if not key_path.exists():
        raise FileNotFoundError(f"SSH key not found: {key_path}")
    return str(key_path)


class SocketClient:
    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self.sock: Optional[socket.socket] = None

    def connect(self, timeout: float):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.settimeout(timeout)
        self.sock.connect((self.host, self.port))

    def send_json(self, data: dict):
        assert self.sock is not None
        self.sock.sendall((json.dumps(data) + "\n").encode(ENCODING))

    def recv_json(self, timeout: float) -> Optional[dict]:
        assert self.sock is not None
        self.sock.settimeout(timeout)
        buf = b""
        while True:
            chunk = self.sock.recv(BUFFER_SIZE)
            if not chunk:
                return None
            buf += chunk
            if b"\n" in buf:
                line, _ = buf.split(b"\n", 1)
                return json.loads(line.decode(ENCODING))

    def close(self):
        if self.sock is not None:
            self.sock.close()
            self.sock = None


class SSHTunnel:
    def __init__(self, remote_port: int, local_port: int, ssh_host: str, ssh_user: str, ssh_port: int, ssh_key_path: str):
        self.remote_port = remote_port
        self.local_port = local_port
        self.ssh_host = ssh_host
        self.ssh_user = ssh_user
        self.ssh_port = ssh_port
        self.ssh_key_path = ssh_key_path
        self.proc: Optional[subprocess.Popen] = None

    def start(self):
        cmd = [
            "ssh",
            "-i",
            self.ssh_key_path,
            "-p",
            str(self.ssh_port),
            "-L",
            f"{self.local_port}:127.0.0.1:{self.remote_port}",
            "-N",
            f"{self.ssh_user}@{self.ssh_host}",
        ]
        self.proc = subprocess.Popen(cmd)
        time.sleep(1.2)

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            self.proc.wait(timeout=5)
            self.proc = None


def main():
    parser = argparse.ArgumentParser(description="Validate connectivity to inference server")
    parser.add_argument("--mode", choices=["local", "ssh"], default=RUN_MODE)
    parser.add_argument("--timeout", type=float, default=SOCKET_TIMEOUT)
    parser.add_argument("--server-host", type=str, default="127.0.0.1", help="Client connect host")
    parser.add_argument("--server-port", type=int, default=SERVER_PORT, help="Server listen port")
    parser.add_argument("--ssh-host", type=str, default=SSH_HOST)
    parser.add_argument("--ssh-user", type=str, default=SSH_USER)
    parser.add_argument("--ssh-port", type=int, default=SSH_PORT)
    parser.add_argument("--ssh-key-path", type=str, default=None, help="Private key absolute path")
    parser.add_argument("--local-tunnel-port", type=int, default=None, help="Local forwarded port, default=server-port")
    args = parser.parse_args()

    tunnel = None
    host = args.server_host
    port = args.server_port
    local_tunnel_port = args.local_tunnel_port or args.server_port
    ssh_key_path = args.ssh_key_path or _default_ssh_key_path()
    if args.mode == "ssh":
        tunnel = SSHTunnel(
            remote_port=args.server_port,
            local_port=local_tunnel_port,
            ssh_host=args.ssh_host,
            ssh_user=args.ssh_user,
            ssh_port=args.ssh_port,
            ssh_key_path=ssh_key_path,
        )
        host = "127.0.0.1"
        port = local_tunnel_port
        print(f"[INFO] start ssh tunnel localhost:{local_tunnel_port} -> {args.ssh_host}:{args.server_port}")
        tunnel.start()

    client = SocketClient(host=host, port=port)
    try:
        print(f"[INFO] connect {host}:{port}")
        client.connect(timeout=args.timeout)
        t0 = time.time()
        client.send_json({"type": "reset"})
        resp = client.recv_json(timeout=args.timeout)
        dt_ms = (time.time() - t0) * 1000.0
        print(f"[INFO] response in {dt_ms:.1f} ms: {resp}")
        if not resp or resp.get("type") != "reset_ack":
            raise RuntimeError("Did not receive reset_ack from server")
        print("[PASS] connectivity + protocol reset handshake OK")
    finally:
        client.close()
        if tunnel is not None:
            tunnel.stop()


if __name__ == "__main__":
    main()
