# RTC vs Baseline (Open-loop) Comparison

## Inputs
- rtc: `/data2/liteng/project/yinmenghao_pi05/double_real_deploy/rtc_open_loop_eval/outputs/episode_0_double_orange_lora_v6_13332_rtc_20260423_161826.json`
- baseline: `/data2/liteng/project/yinmenghao_pi05/double_real_deploy/rtc_open_loop_eval/outputs/episode_0_double_orange_lora_v6_13332_baseline_20260423_162055.json`

## Core metrics (lower is better)

| Metric | RTC | Baseline | Baseline-RTC |
|---|---:|---:|---:|
| MAE (overall) | 0.060670 | 0.061262 | 0.000592 |
| MSE (overall) | 0.089657 | 0.087366 | -0.002291 |
| Velocity L2 mean | 0.063160 | 0.034427 | -0.028732 |
| Acceleration L2 mean | 0.117618 | 0.063325 | -0.054293 |
| Inference sec mean | 0.274166 | 0.219151 | -0.055015 |

## Chunk behavior
- RTC chunk reset ratio: 0.165154
- Baseline chunk reset ratio: 0.116152
- RTC |delta chunk index| mean: 1.635209
- Baseline |delta chunk index| mean: 1.758621

## Per-dimension MAE

| Dim | RTC | Baseline | Baseline-RTC |
|---|---:|---:|---:|
| L_x | 0.026854 | 0.028310 | 0.001455 |
| L_y | 0.062657 | 0.066835 | 0.004178 |
| L_z | 0.012811 | 0.013615 | 0.000805 |
| L_ax | 0.242852 | 0.247120 | 0.004268 |
| L_ay | 0.232991 | 0.238892 | 0.005901 |
| L_az | 0.045717 | 0.041361 | -0.004356 |
| L_grip | 0.099999 | 0.099999 | 0.000000 |
| R_x | 0.005702 | 0.005797 | 0.000094 |
| R_y | 0.004382 | 0.003553 | -0.000829 |
| R_z | 0.012805 | 0.012693 | -0.000112 |
| R_ax | 0.022655 | 0.021852 | -0.000803 |
| R_ay | 0.034999 | 0.034817 | -0.000182 |
| R_az | 0.020132 | 0.018463 | -0.001669 |
| R_grip | 0.024827 | 0.024364 | -0.000463 |
