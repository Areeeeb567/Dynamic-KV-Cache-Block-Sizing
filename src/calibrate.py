#!/usr/bin/env python3
"""Calibrate simulator.py step-latency parameters to measured RTX 4050 GPU runs.

Uses non-negative least squares (scipy.optimize.nnls) on the exact step-feature
totals from the discrete-event KV allocator against mean measured wall-clock
durations across all 9 (block_size x workload) conditions in runs.csv.
Reports transparent validation errors (MAE, MAPE, R^2) for duration, throughput,
and mean active concurrency, and saves results/calibrated_params.json.
"""
from __future__ import annotations
import argparse
import csv
import json
import pathlib
from collections import defaultdict

import numpy as np
from scipy.optimize import nnls

from simulator import StepTimingParams, evaluate_policies, simulate_workload
from workload import build_sim_workloads


def load_gpu_summary(runs_csv: pathlib.Path) -> dict[tuple[int, str], dict]:
    grouped = defaultdict(list)
    with open(runs_csv, newline="") as f:
        for row in csv.DictReader(f):
            if int(row["failed"]) > 0:
                continue
            key = (int(row["block"]), row["workload"])
            grouped[key].append({k: float(v) for k, v in row.items() if k != "workload"})
    summary = {}
    for key, rows in grouped.items():
        summary[key] = {
            "n_repeats": len(rows),
            "duration_mean": float(np.mean([r["duration_s"] for r in rows])),
            "duration_std": float(np.std([r["duration_s"] for r in rows], ddof=1))
            if len(rows) > 1
            else 0.0,
            "req_per_s_mean": float(np.mean([r["req_per_s"] for r in rows])),
            "req_per_s_std": float(np.std([r["req_per_s"] for r in rows], ddof=1))
            if len(rows) > 1
            else 0.0,
            "tok_per_s_mean": float(np.mean([r["output_tok_per_s"] for r in rows])),
            "running_mean": float(np.mean([r["running_mean"] for r in rows])),
            "preemptions_mean": float(np.mean([r["preemptions"] for r in rows])),
            "kv_usage_mean": float(np.mean([r["kv_usage_mean"] for r in rows])),
        }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--runs-csv",
        type=pathlib.Path,
        default=pathlib.Path("results/20261230-223631/runs.csv"),
    )
    a = ap.parse_args()

    gpu = load_gpu_summary(a.runs_csv)
    work = build_sim_workloads(seed=0)

    # Because discrete-event step counts and block allocations depend ONLY on
    # the block allocator (not on step wall-clock duration!), the total feature
    # vector per (block, workload) is exact and linear in StepTimingParams.
    keys = sorted(gpu.keys(), key=lambda x: (x[1], x[0]))
    X_rows = []
    y_dur = []
    weights = []
    raw_sim = {}
    for block, wname in keys:
        sim0 = simulate_workload(work[wname], block, params=StepTimingParams())
        raw_sim[(block, wname)] = sim0
        ft = sim0["features"]
        X_rows.append(
            [ft["steps"], ft["prefill"], ft["decode"], ft["kv_k"], ft["blk_h"]]
        )
        d_meas = gpu[(block, wname)]["duration_mean"]
        y_dur.append(d_meas)
        # Weight inversely by duration so relative (%) error is balanced across
        # short (65s), long (89s), and mixed (154s) workloads.
        weights.append(1.0 / d_meas)

    X = np.array(X_rows, dtype=np.float64)
    y = np.array(y_dur, dtype=np.float64)
    w = np.array(weights, dtype=np.float64)

    # Weighted non-negative least squares
    coef, _ = nnls(X * w[:, None], y * w)
    params = StepTimingParams(
        c0=float(coef[0]),
        c_prefill=float(coef[1]),
        c_decode=float(coef[2]),
        c_kv=float(coef[3]),
        c_blk=float(coef[4]),
    )

    # Validate calibrated simulator against all 9 measured GPU conditions
    validation = []
    ape_dur, ape_rps, ape_run = [], [], []
    meas_rps_all, sim_rps_all = [], []

    print(
        f"\n{'Workload':<8} {'B':>3} | {'Meas s':>7} {'Sim s':>7} {'Err%':>6} | "
        f"{'Meas r/s':>8} {'Sim r/s':>8} | {'Meas run':>8} {'Sim run':>8}"
    )
    print("-" * 76)
    for block, wname in keys:
        sim = simulate_workload(work[wname], block, params=params)
        g = gpu[(block, wname)]
        e_dur = abs(sim["duration_s"] - g["duration_mean"]) / g["duration_mean"]
        e_rps = abs(sim["req_per_s"] - g["req_per_s_mean"]) / g["req_per_s_mean"]
        e_run = abs(sim["running_mean"] - g["running_mean"]) / g["running_mean"]
        ape_dur.append(e_dur)
        ape_rps.append(e_rps)
        ape_run.append(e_run)
        meas_rps_all.append(g["req_per_s_mean"])
        sim_rps_all.append(sim["req_per_s"])
        validation.append(
            {
                "workload": wname,
                "block": block,
                "n_repeats": g["n_repeats"],
                "meas_duration_s": g["duration_mean"],
                "sim_duration_s": sim["duration_s"],
                "dur_ape": e_dur,
                "meas_req_per_s": g["req_per_s_mean"],
                "meas_req_per_s_std": g["req_per_s_std"],
                "sim_req_per_s": sim["req_per_s"],
                "rps_ape": e_rps,
                "meas_running_mean": g["running_mean"],
                "sim_running_mean": sim["running_mean"],
                "run_ape": e_run,
                "meas_preemptions": g["preemptions_mean"],
                "sim_preemptions": sim["preemptions"],
                "runtime_waste_share": sim["runtime_waste_share"],
            }
        )
        print(
            f"{wname:<8} {block:>3d} | {g['duration_mean']:>7.2f} {sim['duration_s']:>7.2f} "
            f"{e_dur*100:>5.2f}% | {g['req_per_s_mean']:>8.2f} {sim['req_per_s']:>8.2f} | "
            f"{g['running_mean']:>8.1f} {sim['running_mean']:>8.1f}"
        )

    meas_arr = np.array(meas_rps_all)
    sim_arr = np.array(sim_rps_all)
    ss_res = float(np.sum((meas_arr - sim_arr) ** 2))
    ss_tot = float(np.sum((meas_arr - np.mean(meas_arr)) ** 2))
    r2_rps = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0

    # Leave-one-out cross-validation (out-of-sample generalization error)
    loo_dur_apes, loo_rps_apes = [], []
    for i in range(len(keys)):
        mask = np.arange(len(keys)) != i
        c_loo, _ = nnls(X[mask] * w[mask, None], y[mask] * w[mask])
        pred_d = float(X[i] @ c_loo)
        block_i, wname_i = keys[i]
        meas_d = y[i]
        meas_rps = gpu[(block_i, wname_i)]["req_per_s_mean"]
        pred_rps = len(work[wname_i]) / pred_d
        loo_dur_apes.append(abs(pred_d - meas_d) / meas_d)
        loo_rps_apes.append(abs(pred_rps - meas_rps) / meas_rps)

    summary = {
        "runs_csv": str(a.runs_csv),
        "params": vars(params),
        "metrics": {
            "duration_mape": float(np.mean(ape_dur)),
            "req_per_s_mape": float(np.mean(ape_rps)),
            "running_mean_mape": float(np.mean(ape_run)),
            "req_per_s_r2": r2_rps,
            "loocv_duration_mape": float(np.mean(loo_dur_apes)),
            "loocv_req_per_s_mape": float(np.mean(loo_rps_apes)),
        },
        "validation": validation,
    }
    out_params = pathlib.Path("results/calibrated_params.json")
    out_params.write_text(json.dumps(summary, indent=2))
    print(f"\nCalibrated parameters: {params}")
    print(
        f"In-sample fit: duration MAPE = {summary['metrics']['duration_mape']:.2%}, "
        f"req/s MAPE = {summary['metrics']['req_per_s_mape']:.2%}, "
        f"R^2 = {r2_rps:.5f}, running-batch MAPE = {summary['metrics']['running_mean_mape']:.2%}"
    )
    print(
        f"Leave-one-out CV: duration MAPE = {summary['metrics']['loocv_duration_mape']:.2%}, "
        f"req/s MAPE = {summary['metrics']['loocv_req_per_s_mape']:.2%}"
    )

    # Run full policy evaluation with calibrated params
    policy_eval = evaluate_policies(work, params)
    out_pol = pathlib.Path("results/sim_policy_eval.json")
    out_pol.write_text(json.dumps(policy_eval, indent=2))
    print(f"Saved {out_params} and {out_pol}")


if __name__ == "__main__":
    main()
