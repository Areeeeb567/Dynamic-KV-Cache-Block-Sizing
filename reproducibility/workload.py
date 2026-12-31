#!/usr/bin/env python3
"""Deterministic workload trace loader and summary statistics generator.

Loads the public Azure 2023 LLM inference traces (conversation and code) and
Stanford Alpaca dataset from ./data (downloading if absent), caches exact
token counts for both TinyLlama and Mistral-Tekken tokenizers, and exposes
seeded workload builders shared by the GPU benchmarks and simulator.
"""
from __future__ import annotations
import csv
import json
import pathlib
import random
import urllib.request

import numpy as np

AZURE_URL = (
    "https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/"
    "data/AzureLLMInferenceTrace_{}.csv"
)
ALPACA_URL = (
    "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/"
    "alpaca_data.json"
)
DATA_DIR = pathlib.Path(__file__).resolve().parent / "data"
MAX_LEN = 2048


def fetch(url: str) -> pathlib.Path:
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / url.rsplit("/", 1)[1]
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return path


def load_azure_pairs(kind: str) -> list[tuple[int, int]]:
    """Return all (prompt_tokens, output_tokens) pairs for Azure conv/code."""
    path = fetch(AZURE_URL.format(kind))
    with open(path, newline="") as f:
        return [
            (int(r["ContextTokens"]), int(r["GeneratedTokens"]))
            for r in csv.DictReader(f)
        ]


def load_alpaca_pairs(
    tokenizer: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
) -> list[tuple[int, int]]:
    """Return (prompt_tokens, output_tokens) for Alpaca, cached on disk."""
    safe = tokenizer.replace("/", "__")
    cache = DATA_DIR / f"alpaca_pairs_{safe}.json"
    if cache.exists():
        return [tuple(x) for x in json.loads(cache.read_text())]

    rows = json.loads(fetch(ALPACA_URL).read_text())
    if tokenizer == "mistral-tekken":
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        tok = MistralTokenizer.v3(is_tekken=True).instruct_tokenizer.tokenizer
        enc = lambda s: len(tok.encode(s, bos=False, eos=False))
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(tokenizer)
        enc = lambda s: len(tok.encode(s, add_special_tokens=False))

    pairs = [
        (enc((r["instruction"] + "\n" + r["input"]).strip()), enc(r["output"]))
        for r in rows
    ]
    cache.write_text(json.dumps(pairs))
    return pairs


def filter_fits(
    pairs: list[tuple[int, int]], max_len: int = MAX_LEN
) -> list[tuple[int, int]]:
    return [(p, g) for p, g in pairs if p >= 1 and g >= 1 and p + g < max_len]


def build_gpu_workloads(
    counts: dict[str, int] | None = None,
    seed: int = 0,
    tokenizer: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    max_len: int = MAX_LEN,
) -> dict[str, list[tuple[int, int]]]:
    """Return the exact (prompt_len, output_len) lists used by gpu_bench.py."""
    if counts is None:
        counts = {"short": 3000, "long": 300, "mixed": 1000}
    long_pool = filter_fits(load_azure_pairs("conv"), max_len)
    short_pool = filter_fits(load_alpaca_pairs(tokenizer), max_len)
    rng = random.Random(seed)
    work = {
        "short": rng.sample(short_pool, counts["short"]),
        "long": rng.sample(long_pool, counts["long"]),
    }
    half = counts["mixed"] // 2
    work["mixed"] = rng.sample(short_pool, half) + rng.sample(long_pool, half)
    rng.shuffle(work["mixed"])
    return work


def build_sim_workloads(
    seed: int = 0,
    tokenizer: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    max_len: int = MAX_LEN,
) -> dict[str, list[tuple[int, int]]]:
    """Workloads for policy evaluation: short, long (conv), code, mixed, shifting."""
    conv_pool = filter_fits(load_azure_pairs("conv"), max_len)
    code_pool = filter_fits(load_azure_pairs("code"), max_len)
    short_pool = filter_fits(load_alpaca_pairs(tokenizer), max_len)
    rng = random.Random(seed)
    work = build_gpu_workloads(seed=seed, tokenizer=tokenizer, max_len=max_len)
    work["code"] = rng.sample(code_pool, 300)
    # Time-varying cloud workload: 3 distinct workload phases
    # Phase 1: short burst (Alpaca, 1500 reqs)
    # Phase 2: conversational chat (Azure conv, 200 reqs)
    # Phase 3: code generation (Azure code, 200 reqs)
    rng2 = random.Random(seed + 101)
    work["shifting_phases"] = [
        ("short_phase", rng2.sample(short_pool, 1500)),
        ("conv_phase", rng2.sample(conv_pool, 200)),
        ("code_phase", rng2.sample(code_pool, 200)),
    ]
    return work


def trace_stats(name: str, pairs: list[tuple[int, int]]) -> dict:
    p = np.array([x[0] for x in pairs], dtype=np.float64)
    g = np.array([x[1] for x in pairs], dtype=np.float64)
    t = p + g
    return {
        "name": name,
        "count": len(pairs),
        "prompt_mean": float(p.mean()),
        "prompt_median": float(np.median(p)),
        "output_mean": float(g.mean()),
        "output_median": float(np.median(g)),
        "total_mean": float(t.mean()),
        "total_median": float(np.median(t)),
        "total_p95": float(np.percentile(t, 95)),
        "total_p99": float(np.percentile(t, 99)),
    }


def main():
    conv_all = load_azure_pairs("conv")
    code_all = load_azure_pairs("code")
    alpaca_mistral = load_alpaca_pairs("mistral-tekken")
    alpaca_tiny = load_alpaca_pairs("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    gpu_work = build_gpu_workloads()

    stats = [
        trace_stats("Azure Conv (full)", conv_all),
        trace_stats("Azure Conv (<=2048)", filter_fits(conv_all)),
        trace_stats("Azure Code (full)", code_all),
        trace_stats("Azure Code (<=2048)", filter_fits(code_all)),
        trace_stats("Alpaca (Mistral Tekken)", alpaca_mistral),
        trace_stats("Alpaca (TinyLlama)", alpaca_tiny),
        trace_stats("GPU Short (sample)", gpu_work["short"]),
        trace_stats("GPU Long (sample)", gpu_work["long"]),
        trace_stats("GPU Mixed (sample)", gpu_work["mixed"]),
    ]
    out = DATA_DIR / "trace_stats.json"
    out.write_text(json.dumps(stats, indent=2))
    print(f"{'Dataset':<26} {'N':>7} {'P_mean':>8} {'O_mean':>8} {'T_mean':>8} {'T_med':>7} {'T_p95':>7} {'T_p99':>7}")
    for s in stats:
        print(
            f"{s['name']:<26} {s['count']:>7d} {s['prompt_mean']:>8.1f} "
            f"{s['output_mean']:>8.1f} {s['total_mean']:>8.1f} "
            f"{s['total_median']:>7.0f} {s['total_p95']:>7.0f} {s['total_p99']:>7.0f}"
        )


if __name__ == "__main__":
    main()
