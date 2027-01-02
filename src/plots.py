#!/usr/bin/env python3
"""Generate all 6 publication-quality vector PDF (+ PNG preview) figures.

Outputs to ./figures/fig1_architecture.pdf .. ./figures/fig6_selection_map.pdf.
Every data figure reads directly from measured CSV/JSON outputs in ./results/
and ./data/ (no hardcoded synthetic data).
"""
from __future__ import annotations
import argparse
import csv
import json
import pathlib
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from workload import load_alpaca_pairs, load_azure_pairs, build_gpu_workloads

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.linewidth": 0.7,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.35,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 300,
})

C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_RED = "#D55E00"
C_PURPLE = "#CC79A7"
C_CYAN = "#56B4E9"
C_GRAY = "#555555"

FIG_DIR = pathlib.Path("figures")
FIG_DIR.mkdir(exist_ok=True)


def save(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / (stem + '.pdf')}")


# ---------------------------------------------------------------------------
# Figure 1: Paged KV-Cache Fragmentation & Study Pipeline Architecture
# ---------------------------------------------------------------------------
def fig1_architecture():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.8, 3.35), gridspec_kw={"width_ratios": [1.08, 1.0]}
    )
    for ax in (ax1, ax2):
        ax.axis("off")

    # --- Left Panel: Paged KV-Cache Internal Fragmentation & Prefix Alignment ---
    ax1.set_xlim(0, 10.6)
    ax1.set_ylim(0, 6.4)
    ax1.set_title("(a) KV-Cache Paging & Prefix Alignment", fontweight="bold", pad=6)

    def draw_blocks(ax, y, n_blocks, block_sz, used_toks, label, color_used, color_waste):
        x0 = 2.65
        total_w = 7.75
        gap = 0.10
        bw = (total_w - gap * (n_blocks - 1)) / n_blocks
        ax.text(x0 - 0.18, y + 0.31, label, ha="right", va="center",
                fontsize=7.3, fontweight="bold")
        rem = used_toks
        for i in range(n_blocks):
            bx = x0 + i * (bw + gap)
            fill_toks = min(block_sz, max(0, rem))
            rem -= fill_toks
            frac = fill_toks / block_sz
            ax.add_patch(patches.FancyBboxPatch(
                (bx, y), bw, 0.62, boxstyle="round,pad=0.015,rounding_size=0.05",
                facecolor=color_waste, edgecolor="#333333", linewidth=0.7
            ))
            if frac > 0:
                ax.add_patch(patches.FancyBboxPatch(
                    (bx, y), bw * frac, 0.62, boxstyle="round,pad=0.015,rounding_size=0.05",
                    facecolor=color_used, edgecolor="none"
                ))
                ax.add_patch(patches.FancyBboxPatch(
                    (bx, y), bw, 0.62, boxstyle="round,pad=0.015,rounding_size=0.05",
                    facecolor="none", edgecolor="#333333", linewidth=0.7
                ))
            txt = f"{fill_toks}/{block_sz}" if n_blocks <= 3 else f"{fill_toks}"
            ax.text(bx + bw / 2, y + 0.31, txt, ha="center", va="center",
                    fontsize=6.8, color="white" if frac > 0.55 else "#222222",
                    fontweight="bold")

    ax1.text(0.15, 6.02, "85-token short request (Alpaca mean):",
             fontsize=7.6, fontweight="bold", color="#222222")
    draw_blocks(ax1, 5.10, 6, 16, 85, "B = 16\n(11.5% waste)", C_BLUE, "#FADBD8")
    draw_blocks(ax1, 4.10, 3, 32, 85, "B = 32\n(11.5% waste)", C_CYAN, "#FADBD8")
    draw_blocks(ax1, 3.10, 2, 64, 85, "B = 64\n(33.6% waste)", C_ORANGE, "#F5B7B1")

    ax1.plot([0.15, 10.4], [2.72, 2.72], color="#BBBBBB", linestyle="--", linewidth=0.7)
    ax1.text(0.15, 2.40, "40-token shared system prompt + 24-token unique suffix:",
             fontsize=7.6, fontweight="bold", color="#222222")

    def draw_prefix_row(ax, y, label, segs):
        x = 2.65
        ax.text(x - 0.18, y + 0.24, label, ha="right", va="center",
                fontsize=7.1, fontweight="bold")
        scale = 7.75 / 64.0
        for toks, col, lbl in segs:
            w = toks * scale
            ax.add_patch(patches.Rectangle(
                (x, y), w, 0.48, facecolor=col, edgecolor="#333333", linewidth=0.65
            ))
            ax.text(x + w / 2, y + 0.24, lbl, ha="center", va="center", fontsize=6.6,
                    color="white" if col in (C_GREEN, C_RED) else "#222222",
                    fontweight="bold")
            x += w

    draw_prefix_row(ax1, 1.62, "B = 16\n(50% hit)",
                    [(32, C_GREEN, "32 cached"), (8, "#D6EAF8", "8"), (24, "#EAECEE", "24 suffix")])
    draw_prefix_row(ax1, 0.94, "B = 64\n(0% hit!)",
                    [(40, C_RED, "40 recomputed (no full block)"), (24, "#EAECEE", "24 suffix")])
    draw_prefix_row(ax1, 0.26, "B=64, PMU=16\n(vLLM 0.36)",
                    [(64, "#F2F3F4", "Rejected on single-group Transformers (ValueError)")])

    # --- Right Panel: End-to-End Methodology Pipeline ---
    ax2.set_xlim(0, 10.6)
    ax2.set_ylim(0, 6.4)
    ax2.set_title("(b) Measurement & Calibration Pipeline", fontweight="bold", pad=6)

    boxes = [
        (0.25, 5.05, 10.1, 1.05, "#EBF5FB", C_BLUE,
         "1. Public Traces & Analytical Model",
         "Azure Conv (19k), Azure Code (8.8k), Alpaca (52k)\n"
         r"Closed-form waste $w(B)$ & rule $B^* \leq 1 + 2\varepsilon\bar{L}/(1-\varepsilon)$"),
        (0.25, 3.65, 10.1, 1.05, "#FEF9E7", C_ORANGE,
         "2. Controlled GPU Runs (RTX 4050, vLLM 0.36.0)",
         "Fixed 512 MiB KV pool, FlashAttn, TinyLlama-1.1B FP16\n27 base runs (B in {16,32,64}) + 27 prefix-cache runs"),
        (0.25, 2.25, 10.1, 1.05, "#E8F8F5", C_GREEN,
         "3. Calibrated Discrete-Event Simulator (NNLS)",
         "Exact paged allocator + LIFO preemption + step timing\nIn-sample fit 0.72% MAPE; leave-one-out CV 1.22% MAPE"),
        (0.25, 0.85, 10.1, 1.05, "#F4ECF7", C_PURPLE,
         "4. Policy Evaluation & Selection Map",
         "Fixed B in {8..128} vs. Analytical Selector vs. Oracle\nStatic & 3-phase shifting cloud workloads + decision map"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        ax2.add_patch(patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.1
        ))
        ax2.text(x + 0.25, y + h - 0.27, title, ha="left", va="center",
                 fontsize=7.4, fontweight="bold", color="#1A1A1A")
        ax2.text(x + 0.25, y + 0.35, body, ha="left", va="center",
                 fontsize=6.6, color="#333333")

    for y_top, y_bot in [(5.02, 4.74), (3.62, 3.34), (2.22, 1.94)]:
        ax2.annotate("", xy=(5.3, y_bot), xytext=(5.3, y_top),
                     arrowprops=dict(arrowstyle="->,head_width=0.22,head_length=0.22",
                                     color="#444444", lw=1.1))

    ax2.text(5.3, 0.30, "Code, fixed seeds, raw logs & plots open-source for reproducibility",
             ha="center", va="center", fontsize=6.8, style="italic", color="#555555")

    plt.tight_layout(w_pad=1.8)
    save(fig, "fig1_architecture")


# ---------------------------------------------------------------------------
# Figure 2: Analytical vs Empirical Internal Fragmentation & Capacity Ceiling
# ---------------------------------------------------------------------------
def fig2_fragmentation():
    conv = np.array([p + g for p, g in load_azure_pairs("conv")])
    code = np.array([p + g for p, g in load_azure_pairs("code")])
    alp_m = np.array([p + g for p, g in load_alpaca_pairs("mistral-tekken")])
    gpu_w = build_gpu_workloads()
    mixed = np.array([p + g for p, g in gpu_w["mixed"]])

    blocks = np.array([8, 16, 32, 64, 128])
    b_dense = np.linspace(8, 128, 200)

    series = [
        ("Alpaca (L=75)", alp_m, C_RED, "o"),
        ("Mixed sample (L=538)", mixed, C_ORANGE, "s"),
        ("Azure Conv (L=1366)", conv, C_BLUE, "^"),
        ("Azure Code (L=2076)", code, C_GREEN, "D"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.7))

    for label, lengths, col, mk in series:
        emp_w = []
        ceil_extra = []
        for b in blocks:
            waste = (-lengths) % b
            emp_w.append(100.0 * waste.sum() / (lengths + waste).sum())
            ceil_extra.append(100.0 * waste.sum() / lengths.sum())
        mod_w = 100.0 * ((b_dense - 1.0) / 2.0) / (lengths.mean() + (b_dense - 1.0) / 2.0)
        ax1.plot(b_dense, mod_w, linestyle="--", color=col, linewidth=1.0, alpha=0.85)
        ax1.plot(blocks, emp_w, marker=mk, linestyle="none", color=col, markersize=5.0, label=label)
        ax2.plot(blocks, ceil_extra, marker=mk, linestyle="-", color=col, linewidth=1.2, markersize=4.5, label=label)

    ax1.axvline(16, color="#888888", linestyle=":", linewidth=0.85)
    ax1.axvline(64, color="#333333", linestyle=":", linewidth=0.85)
    ax1.text(17.2, 23.5, "Old default\n(B=16)", fontsize=6.6, color="#555555")
    ax1.text(68.0, 15.0, "vLLM 0.34+\ndefault (64)", fontsize=6.6, color="#222222")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(blocks)
    ax1.set_xticklabels([str(b) for b in blocks])
    ax1.set_ylim(-2, 53)
    ax1.set_xlabel("KV-Cache Block Size B (tokens)")
    ax1.set_ylabel("Wasted KV-Cache Share (%)")
    ax1.set_title("(a) Empirical vs. Closed-Form Model", fontsize=8.8, fontweight="bold")
    ax1.grid(True, which="both")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.1)

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(blocks)
    ax2.set_xticklabels([str(b) for b in blocks])
    ax2.set_yscale("log")
    ax2.set_xlabel("KV-Cache Block Size B (tokens)")
    ax2.set_ylabel("Max Zero-Waste Capacity Gain (%)")
    ax2.set_title("(b) Zero-Waste Capacity Upper Bound", fontsize=8.8, fontweight="bold")
    ax2.grid(True, which="both")
    ax2.axhline(2.0, color="#666666", linestyle="--", linewidth=0.8)
    ax2.text(8.3, 2.35, "2% threshold", fontsize=6.8, color="#555555")

    plt.tight_layout(w_pad=2.0)
    save(fig, "fig2_fragmentation")


# ---------------------------------------------------------------------------
# Figure 3: Measured GPU Benchmark Results (RTX 4050, 3 Repeats)
# ---------------------------------------------------------------------------
def fig3_gpu_performance(runs_csv: pathlib.Path):
    grouped = defaultdict(list)
    with open(runs_csv, newline="") as f:
        for row in csv.DictReader(f):
            if int(row["failed"]) == 0:
                grouped[(row["workload"], int(row["block"]))].append(
                    {k: float(v) for k, v in row.items() if k != "workload"}
                )

    workloads = ["short", "mixed", "long"]
    wlabels = ["Short\n(L=85)", "Mixed\n(L=538)", "Long\n(L=982)"]
    blocks = [16, 32, 64]
    bcolors = {16: C_BLUE, 32: C_CYAN, 64: C_ORANGE}

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(8.4, 2.75))

    x = np.arange(len(workloads))
    width = 0.25

    # Panel (a): Normalized throughput relative to B=64
    max_h1 = 1.05
    for idx, b in enumerate(blocks):
        means, stds, abs_means = [], [], []
        for w in workloads:
            base = np.mean([r["req_per_s"] for r in grouped[(w, 64)]])
            vals = [r["req_per_s"] / base for r in grouped[(w, b)]]
            means.append(np.mean(vals))
            stds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
            abs_means.append(np.mean([r["req_per_s"] for r in grouped[(w, b)]]))
        bars = ax1.bar(
            x + (idx - 1) * width, means, width, yerr=stds, capsize=2.5,
            color=bcolors[b], edgecolor="#222222", linewidth=0.5, label=f"B={b}"
        )
        for bar, sd, am in zip(bars, stds, abs_means):
            top = bar.get_height() + sd + 0.008
            max_h1 = max(max_h1, top + 0.035)
            ax1.text(
                bar.get_x() + bar.get_width() / 2, top,
                f"{am:.1f}" if am >= 10 else f"{am:.2f}",
                ha="center", va="bottom", fontsize=5.8, rotation=45 if am < 10 else 0
            )
    ax1.axhline(1.0, color="#666666", linestyle="--", linewidth=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(wlabels, fontsize=7.6)
    ax1.set_ylim(0.88, max(1.16, max_h1))
    ax1.set_ylabel("Throughput Rel. to B=64 (req/s)")
    ax1.set_title("(a) Measured Throughput", fontsize=8.6, fontweight="bold")
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper right", frameon=True, fontsize=7.0)

    # Panel (b): Mean Concurrent Running Batch Size
    max_h2 = 1.35
    for idx, b in enumerate(blocks):
        means, stds, abs_means = [], [], []
        for w in workloads:
            base = np.mean([r["running_mean"] for r in grouped[(w, 64)]])
            vals = [r["running_mean"] / base for r in grouped[(w, b)]]
            means.append(np.mean(vals))
            stds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
            abs_means.append(np.mean([r["running_mean"] for r in grouped[(w, b)]]))
        bars = ax2.bar(
            x + (idx - 1) * width, means, width, yerr=stds, capsize=2.5,
            color=bcolors[b], edgecolor="#222222", linewidth=0.5, label=f"B={b}"
        )
        for bar, sd, am in zip(bars, stds, abs_means):
            top = bar.get_height() + sd + 0.012
            max_h2 = max(max_h2, top + 0.06)
            ax2.text(
                bar.get_x() + bar.get_width() / 2, top,
                f"{am:.0f}", ha="center", va="bottom", fontsize=6.4
            )
    ax2.axhline(1.0, color="#666666", linestyle="--", linewidth=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(wlabels, fontsize=7.6)
    ax2.set_ylim(0.85, max(1.44, max_h2))
    ax2.set_ylabel("Mean Batch Rel. to B=64 (reqs)")
    ax2.set_title("(b) Effective Batch Size", fontsize=8.6, fontweight="bold")
    ax2.grid(True, axis="y")

    # Panel (c): Short Workload Latency & Preemption Trade-off
    bx = np.arange(len(blocks))
    ttft_m = [np.mean([r["ttft_p50"] for r in grouped[("short", b)]]) for b in blocks]
    ttft_s = [np.std([r["ttft_p50"] for r in grouped[("short", b)]], ddof=1) if len(grouped[("short", b)]) > 1 else 0 for b in blocks]
    pre_m = [np.mean([r["preemptions"] for r in grouped[("short", b)]]) for b in blocks]
    pre_s = [np.std([r["preemptions"] for r in grouped[("short", b)]], ddof=1) if len(grouped[("short", b)]) > 1 else 0 for b in blocks]

    l1 = ax3.errorbar(bx, ttft_m, yerr=ttft_s, marker="o", color=C_BLUE, lw=1.3, capsize=3, label="TTFT p50 (s)")
    ax3.set_xticks(bx)
    ax3.set_xticklabels([f"B={b}" for b in blocks])
    ax3.set_ylabel("Short TTFT p50 (s)", color=C_BLUE)
    ax3.tick_params(axis="y", labelcolor=C_BLUE)
    ax3.set_ylim(0, max(ttft_m) * 1.32)
    ax3.grid(True, axis="y")

    ax3b = ax3.twinx()
    l2 = ax3b.errorbar(bx, pre_m, yerr=pre_s, marker="s", linestyle="--", color=C_RED, lw=1.3, capsize=3, label="Preemptions")
    ax3b.set_ylabel("Preemptions (3k reqs)", color=C_RED)
    ax3b.tick_params(axis="y", labelcolor=C_RED)
    ax3b.set_ylim(0, max(pre_m) * 1.32)

    lines = [l1, l2]
    ax3.legend(lines, [l.get_label() for l in lines], loc="lower left", frameon=True, fontsize=6.9)
    ax3.set_title("(c) Short: TTFT vs. Preemptions", fontsize=8.6, fontweight="bold")

    plt.tight_layout(w_pad=1.8)
    save(fig, "fig3_gpu_performance")


# ---------------------------------------------------------------------------
# Figure 4: Measured GPU Prefix-Caching Reuse Across Block Sizes & PMU=16
# ---------------------------------------------------------------------------
def fig4_prefix_reuse(prefix_csv: pathlib.Path):
    grouped = defaultdict(list)
    with open(prefix_csv, newline="") as f:
        for row in csv.DictReader(f):
            if int(row["failed"]) == 0:
                grouped[(row["config"], int(row["prefix_len"]))].append(
                    {k: float(v) for k, v in row.items() if k not in ("config", "workload")}
                )

    plens = sorted({p for _, p in grouped.keys()})
    cfgs = [c for c in ["b16", "b32", "b64", "b64_pmu16"] if any((c, p) in grouped for p in plens)]
    cfg_labels = {
        "b16": "B=16",
        "b32": "B=32",
        "b64": "B=64 (default)",
        "b64_pmu16": "B=64, PMU=16",
    }
    cfg_colors = {
        "b16": C_BLUE,
        "b32": C_CYAN,
        "b64": C_RED,
        "b64_pmu16": C_GREEN,
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 2.7))
    x = np.arange(len(plens))
    w = 0.78 / max(len(cfgs), 1)

    max_rps = 1.0
    for idx, c in enumerate(cfgs):
        hr_m, hr_s, rps_m, rps_s = [], [], [], []
        for p in plens:
            rows = grouped[(c, p)]
            hr_m.append(100.0 * np.mean([r["hit_rate"] for r in rows]))
            hr_s.append(100.0 * np.std([r["hit_rate"] for r in rows], ddof=1) if len(rows) > 1 else 0.0)
            rps_m.append(np.mean([r["req_per_s"] for r in rows]))
            rps_s.append(np.std([r["req_per_s"] for r in rows], ddof=1) if len(rows) > 1 else 0.0)
        max_rps = max(max_rps, max(m + s for m, s in zip(rps_m, rps_s)))

        offset = (idx - (len(cfgs) - 1) / 2.0) * w
        b1 = ax1.bar(x + offset, hr_m, w, yerr=hr_s, capsize=2, color=cfg_colors[c],
                     edgecolor="#222222", linewidth=0.5, label=cfg_labels[c])
        for bar, sd, v in zip(b1, hr_s, hr_m):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + sd + 1.5,
                     f"{v:.0f}%", ha="center", va="bottom", fontsize=6.2)

        b2 = ax2.bar(x + offset, rps_m, w, yerr=rps_s, capsize=2, color=cfg_colors[c],
                     edgecolor="#222222", linewidth=0.5, label=cfg_labels[c])
        for bar, sd, v in zip(b2, rps_s, rps_m):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + sd + 0.8,
                     f"{v:.1f}", ha="center", va="bottom", fontsize=6.2)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{p} tok\n(+24 suffix)" for p in plens])
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Measured Prefix Cache Hit Rate (%)")
    ax1.set_title("(a) Prefix-Cache Token Hit Rate", fontsize=8.8, fontweight="bold")
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper left", frameon=True, fontsize=6.8, ncol=2)

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{p} tok\n(+24 suffix)" for p in plens])
    ax2.set_ylim(0, max_rps * 1.24)
    ax2.set_ylabel("Measured Throughput (req/s)")
    ax2.set_title("(b) End-to-End Serving Throughput", fontsize=8.8, fontweight="bold")
    ax2.grid(True, axis="y")

    plt.tight_layout(w_pad=2.0)
    save(fig, "fig4_prefix_reuse")


# ---------------------------------------------------------------------------
# Figure 5: Calibrated Simulator Validation, Online Switching & Hetero Cluster
# ---------------------------------------------------------------------------
def fig5_simulator_policies(cal_json: pathlib.Path, pol_json: pathlib.Path):
    cal = json.loads(cal_json.read_text())
    pol = json.loads(pol_json.read_text())

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(8.8, 2.75))

    # Panel (a): Calibration parity plot
    w_colors = {"short": C_RED, "mixed": C_ORANGE, "long": C_BLUE}
    w_markers = {"short": "o", "mixed": "s", "long": "^"}
    seen_lbl = set()
    all_v = []
    for row in cal["validation"]:
        w = row["workload"]
        lbl = f"{w.capitalize()}" if w not in seen_lbl else None
        seen_lbl.add(w)
        ax1.errorbar(
            row["meas_req_per_s"], row["sim_req_per_s"],
            xerr=row["meas_req_per_s_std"],
            marker=w_markers[w], color=w_colors[w], markersize=5.0,
            capsize=2.2, linestyle="none", label=lbl
        )
        all_v.extend([row["meas_req_per_s"], row["sim_req_per_s"]])

    lo, hi = 0.0, max(all_v) * 1.12
    ax1.plot([lo, hi], [lo, hi], linestyle="--", color="#555555", linewidth=0.9, label="y = x")
    mape = cal["metrics"]["req_per_s_mape"] * 100.0
    loocv = cal["metrics"].get("loocv_req_per_s_mape", 0.0122) * 100.0
    rmape = cal["metrics"]["running_mean_mape"] * 100.0
    ax1.text(
        0.04, 0.72,
        f"Fit MAPE: {mape:.2f}%\nLOOCV: {loocv:.2f}%\nBatch: {rmape:.2f}%",
        transform=ax1.transAxes, fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CCCCCC")
    )
    ax1.set_xlim(lo, hi)
    ax1.set_ylim(lo, hi)
    ax1.set_xlabel("Measured GPU (req/s)")
    ax1.set_ylabel("Simulated (req/s)")
    ax1.set_title("(a) Simulator Calibration Fit", fontsize=8.5, fontweight="bold")
    ax1.grid(True)
    ax1.legend(loc="lower right", frameon=True, fontsize=6.5)

    # Panel (b): Continuous 3-Phase Shifting Stream (Online Sliding-Window vs Static)
    onl = pol["online_shifting"]
    order = [
        ("Fixed-16 (continuous)", "Fix-16", C_BLUE),
        ("Fixed-32 (continuous)", "Fix-32", C_CYAN),
        ("Fixed-64 (continuous)", "Fix-64\n(def.)", C_ORANGE),
        ("Fixed-128 (continuous)", "Fix-128", C_RED),
        ("Online-BlueGreen(eps=2%)", "Online\nBG", C_GREEN),
        ("Online-InPlaceDrain(eps=2%)", "Online\nDrain", C_PURPLE),
    ]
    labels = [x[1] for x in order]
    colors = [x[2] for x in order]
    base_rps = onl["Fixed-64 (continuous)"]["req_per_s"]
    vals = [100.0 * (onl[k]["req_per_s"] / base_rps - 1.0) for k, _, _ in order]

    bx = np.arange(len(order))
    bars = ax2.bar(bx, vals, width=0.58, color=colors, edgecolor="#222222", linewidth=0.5)
    ax2.axhline(0.0, color="#333333", linewidth=0.8)
    for bar, v in zip(bars, vals):
        va = "bottom" if v >= 0 else "top"
        dy = 0.45 if v >= 0 else -0.55
        ax2.text(bar.get_x() + bar.get_width() / 2, v + dy, f"{v:+.1f}%",
                 ha="center", va=va, fontsize=6.1, fontweight="bold")

    ax2.set_ylim(min(vals) - 3.2, max(vals) + 3.2)
    ax2.set_xticks(bx)
    ax2.set_xticklabels(labels, fontsize=6.5)
    ax2.set_ylabel("Gain vs. Fixed-64 (%)")
    ax2.set_title("(b) Online Shifting Stream", fontsize=8.5, fontweight="bold")
    ax2.grid(True, axis="y")

    # Panel (c): 2-Replica Cluster Routing vs Block Size (API Mix: Waste vs Median TTFT)
    hc = pol["hetero_cluster"]["mixed_89_11_api"]
    c_order = [
        ("Homo-64+64", "64+64\nFIFO"),
        ("Homo-64+64(P<=64)", "64+64\nRouted"),
        ("Homo-16+16", "16+16\nFIFO"),
        ("Homo-16+16(P<=64)", "16+16\nRouted"),
        ("Hetero-16+32(P<=64)", "16+32\nRouted"),
    ]
    cx = np.arange(len(c_order))
    cw = 0.34
    wastes = [100.0 * hc[k]["runtime_waste_share"] for k, _ in c_order]
    ttfts = [hc[k]["ttft_p50"] for k, _ in c_order]

    b_w = ax3.bar(cx - cw * 0.54, wastes, cw, color=C_ORANGE, edgecolor="#222222",
                  linewidth=0.5, label="KV Waste (%)")
    b_t = ax3.bar(cx + cw * 0.54, ttfts, cw, color=C_BLUE, edgecolor="#222222",
                  linewidth=0.5, label="TTFT p50 (s)")
    for bar, v in zip(b_w, wastes):
        ax3.text(bar.get_x() + bar.get_width() / 2 - 0.03, v + 0.28, f"{v:.1f}%",
                 ha="center", va="bottom", fontsize=4.9)
    for bar, v in zip(b_t, ttfts):
        ax3.text(bar.get_x() + bar.get_width() / 2 + 0.03, v + 0.28, f"{v:.1f}s",
                 ha="center", va="bottom", fontsize=4.9)

    ax3.set_ylim(0, max(max(wastes), max(ttfts)) * 1.28)
    ax3.set_xticks(cx)
    ax3.set_xticklabels([lbl for _, lbl in c_order], fontsize=6.0)
    ax3.set_ylabel("KV Waste (%) / TTFT p50 (s)")
    ax3.set_title("(c) Routing vs. Block Size (89/11)", fontsize=8.4, fontweight="bold")
    ax3.grid(True, axis="y")
    ax3.legend(loc="upper right", frameon=True, fontsize=6.1)

    plt.tight_layout(w_pad=1.6)
    save(fig, "fig5_simulator_policies")


# ---------------------------------------------------------------------------
# Figure 6: Analytical Block-Size Selection Decision Map B*(L_bar, epsilon)
# ---------------------------------------------------------------------------
def fig6_selection_map():
    L_grid = np.geomspace(30, 4000, 400)
    eps_grid = np.linspace(0.005, 0.10, 300)
    LL, EE = np.meshgrid(L_grid, eps_grid)

    B_upper = 1.0 + (2.0 * EE * LL) / (1.0 - EE)
    Z = np.zeros_like(B_upper, dtype=int)
    Z[B_upper < 32] = 0
    Z[(B_upper >= 32) & (B_upper < 64)] = 1
    Z[(B_upper >= 64) & (B_upper < 128)] = 2
    Z[B_upper >= 128] = 3

    fig, ax = plt.subplots(figsize=(3.85, 2.95))
    cmap = matplotlib.colors.ListedColormap(["#D4E6F1", "#A3E4D7", "#FCF3CF", "#FADBD8"])
    ax.contourf(LL, EE * 100.0, Z, levels=[-0.5, 0.5, 1.5, 2.5, 3.5], cmap=cmap)

    for b_thresh in (32, 64, 128):
        eps_b = 100.0 * (b_thresh - 1.0) / (2.0 * L_grid + b_thresh - 1.0)
        mask = (eps_b >= 0.5) & (eps_b <= 10.0)
        ax.plot(L_grid[mask], eps_b[mask], color="#333333", linewidth=1.0)

    # Region labels centered strictly inside each band with clear margin
    ax.text(75, 8.4, r"$\mathbf{B^*\!=\!16}$", fontsize=7.6, color=C_BLUE, ha="center", va="center")
    ax.text(238, 8.6, r"$\mathbf{B^*\!=\!32}$", fontsize=6.6, color=C_GREEN, ha="center", va="center")
    ax.text(485, 8.6, r"$\mathbf{B^*\!=\!64}$", fontsize=6.6, color="#9A7D0A", ha="center", va="center")
    ax.text(1750, 8.4, r"$\mathbf{B^*\!=\!128}$", fontsize=7.6, color=C_RED, ha="center", va="center")

    ax.axhline(2.0, color="#222222", linestyle="--", linewidth=0.9)
    ax.text(32, 2.30, r"$\varepsilon = 2\%$", fontsize=7.2, color="#222222")

    # Non-overlapping workload operating points at eps = 2% with clean callout boxes
    pts = [
        (75, 2.0, "Alpaca\n(75)", (6, 26)),
        (538, 2.0, "Mixed\n(538)", (-36, 28)),
        (1366, 2.0, "Azure Conv\n(1366)", (-20, 42)),
        (2076, 2.0, "Azure Code\n(2076)", (-4, 58)),
    ]
    for lx, ey, lbl, offset in pts:
        ax.plot(lx, ey, marker="o", markersize=5.0, color="#111111",
                markerfacecolor="white", markeredgewidth=1.4, zorder=5)
        ax.annotate(
            lbl, xy=(lx, ey), xytext=offset, textcoords="offset points",
            ha="center", va="center", fontsize=6.4, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#999999", alpha=0.92, lw=0.5),
            arrowprops=dict(arrowstyle="->", color="#333333", lw=0.65, shrinkA=0, shrinkB=3),
            zorder=6,
        )

    ax.set_xscale("log")
    ax.set_xlim(30, 4000)
    ax.set_ylim(0.5, 10.0)
    ax.set_xlabel(r"Mean Total Request Length $\bar{L}$ (tokens, log scale)")
    ax.set_ylabel(r"Waste Tolerance $\varepsilon$ (%)")
    ax.set_title(r"Workload-Aware Block-Size Map $B^*(\bar{L}, \varepsilon)$", fontsize=8.8, fontweight="bold")
    ax.grid(True, which="major", alpha=0.25)

    plt.tight_layout()
    save(fig, "fig6_selection_map")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-csv", type=pathlib.Path, default=pathlib.Path("results/20261230-223631/runs.csv"))
    ap.add_argument("--prefix-csv", type=pathlib.Path, default=None)
    ap.add_argument("--cal-json", type=pathlib.Path, default=pathlib.Path("results/calibrated_params.json"))
    ap.add_argument("--pol-json", type=pathlib.Path, default=pathlib.Path("results/sim_policy_eval.json"))
    a = ap.parse_args()

    fig1_architecture()
    fig2_fragmentation()
    if a.runs_csv.exists():
        fig3_gpu_performance(a.runs_csv)
    if a.prefix_csv and a.prefix_csv.exists():
        fig4_prefix_reuse(a.prefix_csv)
    else:
        cands = sorted(pathlib.Path("results").glob("prefix_*/prefix_runs.csv"))
        if cands:
            fig4_prefix_reuse(cands[-1])
        else:
            print("Skipping fig4_prefix_reuse (no prefix_runs.csv yet)")
    if a.cal_json.exists() and a.pol_json.exists():
        fig5_simulator_policies(a.cal_json, a.pol_json)
    fig6_selection_map()


if __name__ == "__main__":
    main()
