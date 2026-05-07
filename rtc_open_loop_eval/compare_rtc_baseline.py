#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np


DIM_NAMES = [
    "L_x",
    "L_y",
    "L_z",
    "L_ax",
    "L_ay",
    "L_az",
    "L_grip",
    "R_x",
    "R_y",
    "R_z",
    "R_ax",
    "R_ay",
    "R_az",
    "R_grip",
]


@dataclass
class RunData:
    mode: str
    executed: np.ndarray
    gt: np.ndarray
    chunk_indices: np.ndarray
    inference_records: list[dict]
    path: str


def load_run(path: str) -> RunData:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    executed = np.asarray(data["executed_actions14"], dtype=np.float32)
    gt = np.asarray(data["gt_actions14"], dtype=np.float32)
    if executed.ndim != 2 or gt.ndim != 2:
        raise ValueError(f"Invalid action shape in {path}: executed={executed.shape}, gt={gt.shape}")
    n = min(len(executed), len(gt))
    if n < 3:
        raise ValueError(f"Too few samples in {path}: {n}")
    chunk_indices = np.asarray(data.get("chunk_indices", []), dtype=np.int32)
    if len(chunk_indices) != len(executed):
        chunk_indices = np.full((len(executed),), -1, dtype=np.int32)
    return RunData(
        mode=str(data.get("mode", "unknown")),
        executed=executed[:n],
        gt=gt[:n],
        chunk_indices=chunk_indices[:n],
        inference_records=list(data.get("inference_records", [])),
        path=path,
    )


def l2_norm_per_step(arr: np.ndarray) -> np.ndarray:
    return np.linalg.norm(arr, axis=1)


def safe_mean(arr: np.ndarray) -> float:
    return float(np.mean(arr)) if len(arr) > 0 else 0.0


def compute_metrics(run: RunData) -> dict:
    err = run.executed - run.gt
    abs_err = np.abs(err)
    sq_err = np.square(err)

    vel = np.diff(run.executed, axis=0)
    acc = np.diff(vel, axis=0)
    vel_l2 = l2_norm_per_step(vel)
    acc_l2 = l2_norm_per_step(acc)

    chunk_diff = np.diff(run.chunk_indices)
    chunk_reset_ratio = float(np.mean(chunk_diff < 0)) if len(chunk_diff) > 0 else 0.0
    chunk_jump_mean = safe_mean(np.abs(chunk_diff))

    infer_secs = np.asarray([float(r.get("inference_sec", 0.0)) for r in run.inference_records], dtype=np.float32)
    s_vals = np.asarray([float(r.get("s", 0.0)) for r in run.inference_records], dtype=np.float32)
    d_vals = np.asarray([float(r.get("d", 0.0)) for r in run.inference_records], dtype=np.float32)

    return {
        "samples": int(len(run.executed)),
        "mae_overall": float(np.mean(abs_err)),
        "mse_overall": float(np.mean(sq_err)),
        "mae_dim": np.mean(abs_err, axis=0).tolist(),
        "mse_dim": np.mean(sq_err, axis=0).tolist(),
        "rmse_step_l2_mean": safe_mean(l2_norm_per_step(np.sqrt(sq_err))),
        "vel_l2_mean": safe_mean(vel_l2),
        "vel_l2_p95": float(np.percentile(vel_l2, 95)),
        "acc_l2_mean": safe_mean(acc_l2),
        "acc_l2_p95": float(np.percentile(acc_l2, 95)),
        "chunk_reset_ratio": chunk_reset_ratio,
        "chunk_jump_abs_mean": chunk_jump_mean,
        "infer_sec_mean": safe_mean(infer_secs),
        "infer_sec_p95": float(np.percentile(infer_secs, 95)) if len(infer_secs) > 0 else 0.0,
        "s_mean": safe_mean(s_vals),
        "d_mean": safe_mean(d_vals),
    }


def summarize_delta(rtc: dict, baseline: dict) -> dict:
    # Positive value means RTC is better for "lower is better" metrics.
    def improve(lower_metric: str) -> float:
        b = float(baseline[lower_metric])
        r = float(rtc[lower_metric])
        return b - r

    return {
        "mae_improve": improve("mae_overall"),
        "mse_improve": improve("mse_overall"),
        "vel_smooth_improve": improve("vel_l2_mean"),
        "acc_smooth_improve": improve("acc_l2_mean"),
        "infer_sec_improve": improve("infer_sec_mean"),
    }


def write_report(out_path: str, rtc_run: RunData, base_run: RunData, rtc_m: dict, base_m: dict, delta: dict) -> None:
    lines = []
    lines.append("# RTC vs Baseline (Open-loop) Comparison")
    lines.append("")
    lines.append("## Inputs")
    lines.append(f"- rtc: `{rtc_run.path}`")
    lines.append(f"- baseline: `{base_run.path}`")
    lines.append("")
    lines.append("## Core metrics (lower is better)")
    lines.append("")
    lines.append("| Metric | RTC | Baseline | Baseline-RTC |")
    lines.append("|---|---:|---:|---:|")
    lines.append(f"| MAE (overall) | {rtc_m['mae_overall']:.6f} | {base_m['mae_overall']:.6f} | {delta['mae_improve']:.6f} |")
    lines.append(f"| MSE (overall) | {rtc_m['mse_overall']:.6f} | {base_m['mse_overall']:.6f} | {delta['mse_improve']:.6f} |")
    lines.append(f"| Velocity L2 mean | {rtc_m['vel_l2_mean']:.6f} | {base_m['vel_l2_mean']:.6f} | {delta['vel_smooth_improve']:.6f} |")
    lines.append(f"| Acceleration L2 mean | {rtc_m['acc_l2_mean']:.6f} | {base_m['acc_l2_mean']:.6f} | {delta['acc_smooth_improve']:.6f} |")
    lines.append(f"| Inference sec mean | {rtc_m['infer_sec_mean']:.6f} | {base_m['infer_sec_mean']:.6f} | {delta['infer_sec_improve']:.6f} |")
    lines.append("")
    lines.append("## Chunk behavior")
    lines.append(f"- RTC chunk reset ratio: {rtc_m['chunk_reset_ratio']:.6f}")
    lines.append(f"- Baseline chunk reset ratio: {base_m['chunk_reset_ratio']:.6f}")
    lines.append(f"- RTC |delta chunk index| mean: {rtc_m['chunk_jump_abs_mean']:.6f}")
    lines.append(f"- Baseline |delta chunk index| mean: {base_m['chunk_jump_abs_mean']:.6f}")
    lines.append("")
    lines.append("## Per-dimension MAE")
    lines.append("")
    lines.append("| Dim | RTC | Baseline | Baseline-RTC |")
    lines.append("|---|---:|---:|---:|")
    for i, name in enumerate(DIM_NAMES):
        r = float(rtc_m["mae_dim"][i])
        b = float(base_m["mae_dim"][i])
        lines.append(f"| {name} | {r:.6f} | {b:.6f} | {b-r:.6f} |")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def make_plots(out_path: str, rtc: RunData, baseline: RunData) -> None:
    n = min(len(rtc.executed), len(baseline.executed))
    r_exec = rtc.executed[:n]
    b_exec = baseline.executed[:n]
    gt = rtc.gt[:n]

    r_err_l2 = l2_norm_per_step(r_exec - gt)
    b_err_l2 = l2_norm_per_step(b_exec - gt)

    r_vel_l2 = l2_norm_per_step(np.diff(r_exec, axis=0))
    b_vel_l2 = l2_norm_per_step(np.diff(b_exec, axis=0))
    r_acc_l2 = l2_norm_per_step(np.diff(np.diff(r_exec, axis=0), axis=0))
    b_acc_l2 = l2_norm_per_step(np.diff(np.diff(b_exec, axis=0), axis=0))

    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=False)

    axes[0].plot(r_err_l2, label="RTC error L2", color="tab:green", linewidth=1.0)
    axes[0].plot(b_err_l2, label="Baseline error L2", color="tab:red", linewidth=1.0, alpha=0.85)
    axes[0].set_title("Per-step tracking error (L2 to GT)")
    axes[0].set_ylabel("Error L2")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    axes[1].hist(r_vel_l2, bins=60, alpha=0.6, label="RTC vel L2", color="tab:green", density=True)
    axes[1].hist(b_vel_l2, bins=60, alpha=0.6, label="Baseline vel L2", color="tab:red", density=True)
    axes[1].set_title("Action velocity distribution (smoothness proxy)")
    axes[1].set_ylabel("Density")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    axes[2].hist(r_acc_l2, bins=60, alpha=0.6, label="RTC acc L2", color="tab:green", density=True)
    axes[2].hist(b_acc_l2, bins=60, alpha=0.6, label="Baseline acc L2", color="tab:red", density=True)
    axes[2].set_title("Action acceleration distribution (jerk proxy)")
    axes[2].set_xlabel("L2 norm")
    axes[2].set_ylabel("Density")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare RTC and baseline open-loop evaluation outputs.")
    parser.add_argument("--rtc_json", type=str, required=True, help="Path to RTC output json")
    parser.add_argument("--baseline_json", type=str, required=True, help="Path to baseline output json")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory for report and plot")
    parser.add_argument("--tag", type=str, default="rtc_vs_baseline", help="Output filename prefix")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    rtc = load_run(os.path.abspath(args.rtc_json))
    baseline = load_run(os.path.abspath(args.baseline_json))
    if rtc.mode != "rtc":
        print(f"[WARN] rtc_json mode is `{rtc.mode}` (expected `rtc`)")
    if baseline.mode != "baseline":
        print(f"[WARN] baseline_json mode is `{baseline.mode}` (expected `baseline`)")

    rtc_m = compute_metrics(rtc)
    base_m = compute_metrics(baseline)
    delta = summarize_delta(rtc_m, base_m)

    report_path = os.path.join(args.output_dir, f"{args.tag}_report.md")
    plot_path = os.path.join(args.output_dir, f"{args.tag}_comparison.png")
    json_path = os.path.join(args.output_dir, f"{args.tag}_metrics.json")

    write_report(report_path, rtc, baseline, rtc_m, base_m, delta)
    make_plots(plot_path, rtc, baseline)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"rtc": rtc_m, "baseline": base_m, "delta": delta}, f, ensure_ascii=False, indent=2)

    print(f"[OK] report={report_path}")
    print(f"[OK] plot={plot_path}")
    print(f"[OK] metrics={json_path}")


if __name__ == "__main__":
    main()
