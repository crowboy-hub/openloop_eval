# open_loop_eval

双臂（14D）开环离线评估目录。

功能与 `realworld_deploy/server/eval_on_dataset_openpi.py` 对齐：
- 直接读取 LeRobot 格式离线数据（parquet + mp4）
- 按步长抽帧推理
- 将预测动作与 GT 动作对比
- 输出 JSON 结果与可视化曲线

## 入口脚本

- `eval_on_dataset_openpi_dual.py`
- `run_eval_openpi_dual.sh`
- `../server/run_server_openpi_pi05_dual.sh`

## 推荐运行方式（与训练脚本一致）

```bash
cd /Users/yxgn-lt/Desktop/liteng/project/yinmenghao_pi05/double_real_deploy/open_loop_eval
bash run_eval_openpi_dual.sh
```

`run_eval_openpi_dual.sh` 已按训练脚本模式重构：

- 在项目根目录启动（`cd <PROJECT_ROOT>`）
- 使用 `uv run python` 执行，和训练依赖解析方式一致
- 统一设置 `CUDA_VISIBLE_DEVICES` / `CUDA_HOME` / `LD_LIBRARY_PATH`（若存在 conda）

运行前请先编辑 `run_eval_openpi_dual.sh` 中的显式路径变量（都用绝对路径）：

- `PYTHON_BIN`
- `SCRIPT_PATH`
- `CHECKPOINT_DIR`
- `DATASET_DIR`
- `OUTPUT_DIR`

如需启动双臂推理 server，也建议使用同风格脚本：

```bash
cd /Users/yxgn-lt/Desktop/liteng/project/yinmenghao_pi05/double_real_deploy/server
bash run_server_openpi_pi05_dual.sh
```

`eval_on_dataset_openpi_dual.py` 中路径参数已改为显式必传：

- `--checkpoint_dir`（原本已必传）
- `--dataset_dir`（已改为必传）
- `--output_dir`（已改为必传）

## 输出文件

- `<OUTPUT_DIR>/episode_*.json`
- `<OUTPUT_DIR>/episode_*.png`

