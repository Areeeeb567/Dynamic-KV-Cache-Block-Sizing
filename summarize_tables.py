#!/usr/bin/env python3
"""Print exact verified summary tables from all measured & simulated results."""
import csv
import json
import pathlib
from collections import defaultdict
import numpy as np


def summarize_gpu(runs_csv: pathlib.Path):
    grouped = defaultdict(list)
    with open(runs_csv, newline="") as f:
        for row in csv.DictReader(f):
            if int(row["failed"]) == 0:
                grouped[(row["workload"], int(row["block"]))].append(
                    {k: float(v) for k, v in row.items() if k != "workload"}
                )
    print("=== GPU BENCHMARK SUMMARY (Table V) ===")
    for w in ("short", "mixed", "long"):
        base_rps = np.mean([r["req_per_s"] for r in grouped[(w, 64)]])
        base_run = np.mean([r["running_mean"] for r in grouped[(w, 64)]])
        for b in (16, 32, 64):
            rows = grouped[(w, b)]
            n = len(rows)
            ms = lambda k: (
                np.mean([r[k] for r in rows]),
                np.std([r[k] for r in rows], ddof=1) if n > 1 else 0.0,
            )
            rps, rps_s = ms("req_per_s")
            tps, tps_s = ms("output_tok_per_s")
            t50, t50_s = ms("ttft_p50")
            t99, t99_s = ms("ttft_p99")
            p50, p50_s = ms("tpot_p50")
            p99, p99_s = ms("tpot_p99")
            run, run_s = ms("running_mean")
            pre, pre_s = ms("preemptions")
            kvm, _ = ms("kv_usage_mean")
            print(
                f"{w:<6} B={b:<2} (n={n}): "
                f"req/s={rps:5.2f}±{rps_s:4.2f} ({(rps/base_rps-1)*100:+5.2f}%) | "
                f"tok/s={tps:6.1f}±{tps_s:5.1f} | "
                f"TTFT50={t50:5.2f}±{t50_s:4.2f}s p99={t99:5.2f}s | "
                f"TPOT50={p50*1000:5.1f}±{p50_s*1000:4.1f}ms p99={p99*1000:5.1f}ms | "
                f"run={run:5.1f}±{run_s:3.1f} ({(run/base_run-1)*100:+5.1f}%) | "
                f"pre={pre:5.0f}±{pre_s:4.0f} | kv={kvm*100:4.1f}%"
            )


def summarize_prefix(prefix_csv: pathlib.Path):
    if not prefix_csv.exists():
        print("\n=== PREFIX BENCHMARK: not yet available ===")
        return
    grouped = defaultdict(list)
    with open(prefix_csv, newline="") as f:
        for row in csv.DictReader(f):
            if int(row["failed"]) == 0:
                grouped[(int(row["prefix_len"]), row["config"])].append(
                    {k: float(v) for k, v in row.items() if k not in ("config", "workload")}
                )
    print("\n=== PREFIX BENCHMARK SUMMARY ===")
    for plen in sorted({p for p, _ in grouped}):
        for cfg in ("b16", "b32", "b64", "b64_pmu16"):
            rows = grouped.get((plen, cfg), [])
            if not rows:
                continue
            n = len(rows)
            ms = lambda k: (
                np.mean([r[k] for r in rows]),
                np.std([r[k] for r in rows], ddof=1) if n > 1 else 0.0,
            )
            hr, hr_s = ms("hit_rate")
            rps, rps_s = ms("req_per_s")
            t50, t50_s = ms("ttft_p50")
            t99, t99_s = ms("ttft_p99")
            print(
                f"L_sys={plen:<3} {cfg:<10} (n={n}): "
                f"hit={hr*100:5.1f}±{hr_s*100:4.1f}% | "
                f"req/s={rps:5.2f}±{rps_s:4.2f} | "
                f"TTFT50={t50*1000:6.1f}±{t50_s*1000:5.1f}ms p99={t99*1000:6.1f}ms"
            )


def summarize_sim(cal_path: pathlib.Path, pol_path: pathlib.Path):
    if cal_path.exists():
        cal = json.loads(cal_path.read_text())
        print("\n=== SIMULATOR CALIBRATION ===")
        print("Params:", cal["params"])
        print("Metrics:", cal["metrics"])
    if pol_path.exists():
        pol = json.loads(pol_path.read_text())
        print("\n=== SIMULATOR POLICY COMPARISON (Table VI) ===")
        for pname, wdict in pol["policies"].items():
            line = f"{pname:<24}"
            for w in ("short", "mixed", "long", "code"):
                r = wdict[w]
                cb = r.get("chosen_block", r["block"])
                line += f" | {w}:{r['req_per_s']:5.2f}(B={cb})"
            sh = pol["shifting"][pname]
            line += f" | shift:{sh['req_per_s']:5.2f} ({sh['chosen_blocks']})"
            print(line)
        if "online_shifting" in pol:
            print("\n=== ONLINE SLIDING-WINDOW DYNAMIC CONTROLLER ===")
            for k, v in pol["online_shifting"].items():
                sw = v.get("switch_events", [])
                print(
                    f"{k:<30} | req/s={v['req_per_s']:5.2f} | dur={v['duration_s']:6.2f}s | "
                    f"TTFT50={v['ttft_p50']:5.2f}s | pre={v['preemptions']:4d} | "
                    f"waste={v['runtime_waste_share']*100:5.2f}% | switches={len(sw)}"
                )
        if "hetero_cluster" in pol:
            print("\n=== HETEROGENEOUS 2-REPLICA LENGTH-AWARE CLUSTER ===")
            for mlabel, res in pol["hetero_cluster"].items():
                print(f"-- {mlabel} --")
                for k, v in res.items():
                    print(
                        f"  {k:<22} | req/s={v['req_per_s']:5.2f} | dur={v['duration_s']:6.2f}s | "
                        f"TTFT50={v['ttft_p50']:5.2f}s | pre={v['preemptions']:4d} | "
                        f"waste={v['runtime_waste_share']*100:5.2f}% | routed={v['routed_counts']}"
                    )


if __name__ == "__main__":
    summarize_gpu(pathlib.Path("results/20261230-223631/runs.csv"))
    cands = sorted(pathlib.Path("results").glob("prefix_*/prefix_runs.csv"))
    summarize_prefix(cands[-1] if cands else pathlib.Path("results/none"))
    summarize_sim(
        pathlib.Path("results/calibrated_params.json"),
        pathlib.Path("results/sim_policy_eval.json"),
    )
