# RTC Open-loop Eval

该目录用于基于数据集观测做 RTC 开环评估，并支持非 RTC 基线模式。

## 流程概述

- 控制主循环每 `control_dt`（默认 0.05s）调用一次 `get_action(Onext)`。
- 共享状态变量：`Acur`, `Ocur`, `t`（受同一把锁保护）。
- 推理线程等待 `t >= smin` 后触发推理：
  - `s = t`
  - `Aprev = Acur[s:H]`
  - `d = max(delay_queue)`
- 远程服务返回 `Anew` 后：
  - `rtc` 模式：`Acur = Anew`, `t = t - s`
  - `baseline` 模式：`Acur = Anew`, `t = 0`

## 运行前准备

1. 启动远程推理服务：
   - `/data2/liteng/project/yinmenghao_pi05/realworld_depoly_2/online_inference/start_server.sh`
2. 运行评估：
   - `/data2/liteng/project/yinmenghao_pi05/double_real_deploy/rtc_open_loop_eval/run_eval_openpi_dual_rtc.sh`

## 关键参数

- `--mode {rtc,baseline}`：RTC 或非 RTC 基线。
- `--smin`：最小执行步数阈值（触发推理条件 `t >= smin`）。
- `--dinit`：初始延迟步数估计。
- `--delay_buffer_size`：延迟估计队列长度。
- `--control_dt`：控制周期。
- `--sleep_control`：按 `control_dt` 实时 sleep；不加该参数则以离线速度运行。

## 输出

- JSON：每步执行动作、推理触发记录、模式与参数。
- PNG：14 维动作轨迹（Executed vs GT）。
