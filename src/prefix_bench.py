#!/usr/bin/env python3
"""Benchmark vLLM prefix-cache reuse across KV block sizes and prefix lengths.

Measures real prefix-cache hit rate, throughput, and TTFT on the GPU for:
  - block_size = 16 (default prefix_match_unit = 16)
  - block_size = 32 (default prefix_match_unit = 32)
  - block_size = 64 (default prefix_match_unit = 64)
  - block_size = 64 with --prefix-match-unit 16 (sub-block prefix matching)

Shared system prompts of length L_sys in {40, 80, 160} tokens are paired with
unique 24-token user suffixes and 32-token outputs. At B=64 without sub-block
matching, a 40-token system prompt cannot fill a single block and gets 0% cache
reuse; B=16 caches 32/40 tokens (80% of the prefix), and B=64 with
--prefix-match-unit 16 tests whether fine-grained hashing recovers reuse.
"""
import argparse
import asyncio
import csv
import json
import os
import pathlib
import random
import signal
import subprocess
import time
import urllib.request
from importlib import metadata

import aiohttp
import numpy as np

MAX_LEN = 2048

CONFIGS = [
    {"label": "b16", "block": 16, "pmu": None},
    {"label": "b32", "block": 32, "pmu": None},
    {"label": "b64", "block": 64, "pmu": None},
    {"label": "b64_pmu16", "block": 64, "pmu": 16},
]


def build_prefix_workloads(
    prefix_lens=(40, 80, 160),
    suffix_len=24,
    out_len=32,
    n_reqs=400,
    n_templates=1,
    seed=42,
):
    rng = random.Random(seed)
    work = {}
    for plen in prefix_lens:
        templates = [
            [rng.randrange(100, 30000) for _ in range(plen)]
            for _ in range(n_templates)
        ]
        reqs = []
        for i in range(n_reqs):
            pref = templates[i % n_templates]
            suff = [rng.randrange(100, 30000) for _ in range(suffix_len)]
            reqs.append((pref + suff, out_len))
        work[f"prefix_{plen}"] = reqs
    return work


async def one(session, url, model, prompt, out):
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": out,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    start, first, usage = time.perf_counter(), None, None
    try:
        async with session.post(url + "/v1/completions", json=body) as r:
            if r.status != 200:
                return {"error": f"HTTP {r.status}: {(await r.text())[:300]}"}
            async for line in r.content:
                if not line.startswith(b"data: ") or b"[DONE]" in line:
                    continue
                msg = json.loads(line[6:])
                if msg.get("choices") and first is None:
                    first = time.perf_counter()
                usage = msg.get("usage") or usage
        end = time.perf_counter()
        n = usage["completion_tokens"]
        return {
            "prompt": usage["prompt_tokens"],
            "output": n,
            "ttft": first - start,
            "tpot": (end - first) / max(n - 1, 1),
        }
    except Exception as e:
        return {"error": repr(e)}


async def metrics(session, url, retries=5):
    last_err = None
    for attempt in range(retries):
        try:
            async with session.get(
                url + "/metrics",
                headers={"Connection": "close"},
                timeout=aiohttp.ClientTimeout(total=10),
            ) as r:
                text = await r.text()
            out = {}
            for line in text.splitlines():
                if line.startswith("#"):
                    continue
                for key in (
                    "prefix_cache_hits_total",
                    "prefix_cache_queries_total",
                    "num_preemptions_total",
                    "kv_cache_usage_perc",
                    "num_requests_running",
                ):
                    if line.startswith("vllm:" + key):
                        out[key] = out.get(key, 0.0) + float(
                            line.rsplit(" ", 1)[1]
                        )
            return out
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as e:
            last_err = e
            await asyncio.sleep(0.25 * (attempt + 1))
    raise last_err


async def run(url, model, requests, concurrency):
    timeout = aiohttp.ClientTimeout(total=None)
    conn = aiohttp.TCPConnector(limit=0, keepalive_timeout=2)
    async with aiohttp.ClientSession(timeout=timeout, connector=conn) as s:
        # Warm-up a few requests so prefix cache is populated before timing
        for p, g in requests[:4]:
            await one(s, url, model, p, g)
        before = await metrics(s, url)
        samples, done = [], asyncio.Event()

        async def poll():
            while not done.is_set():
                try:
                    samples.append(await metrics(s, url, retries=3))
                except Exception:
                    pass
                try:
                    await asyncio.wait_for(done.wait(), timeout=0.5)
                except asyncio.TimeoutError:
                    pass

        poller = asyncio.create_task(poll())
        gate = asyncio.Semaphore(concurrency)

        async def limited(p, g):
            async with gate:
                return await one(s, url, model, p, g)

        t0 = time.perf_counter()
        res = await asyncio.gather(*(limited(p, g) for p, g in requests))
        duration = time.perf_counter() - t0
        done.set()
        await poller
        after = await metrics(s, url)
    return res, duration, before, after, samples


def start_server(a, cfg, log):
    cmd = [
        a.vllm_bin,
        "serve",
        a.model,
        "--port",
        str(a.port),
        "--block-size",
        str(cfg["block"]),
        "--max-model-len",
        str(MAX_LEN),
        "--dtype",
        "float16",
        "--attention-backend",
        "FLASH_ATTN",
        "--kv-cache-memory-bytes",
        str(a.kv_bytes),
        "--max-num-seqs",
        "1024",
        "--enable-prefix-caching",
    ]
    if cfg["pmu"] is not None:
        cmd += ["--prefix-match-unit", str(cfg["pmu"])]
    proc = subprocess.Popen(
        cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
    )
    deadline = time.time() + 600
    while time.time() < deadline:
        if proc.poll() is not None:
            return None
        try:
            urllib.request.urlopen(
                f"http://127.0.0.1:{a.port}/health", timeout=2
            )
            return proc
        except OSError:
            time.sleep(2)
    stop(proc)
    return None


def stop(proc):
    if proc is None:
        return
    for sig in (signal.SIGINT, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
            proc.wait(timeout=60)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--kv-bytes", type=int, default=512 * 1024**2)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--n-reqs", type=int, default=400)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--vllm-bin", default="vllm")
    ap.add_argument("--cooldown", type=int, default=15)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    a = ap.parse_args()

    out = a.out or (
        pathlib.Path("results") / f"prefix_{time.strftime('%Y%m%d-%H%M%S')}"
    )
    out.mkdir(parents=True, exist_ok=True)
    work = build_prefix_workloads(n_reqs=a.n_reqs)
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    meta = {
        "model": a.model,
        "repeats": a.repeats,
        "kv_bytes": a.kv_bytes,
        "concurrency": a.concurrency,
        "n_reqs": a.n_reqs,
        "configs": CONFIGS,
        "gpu": gpu,
        "vllm": metadata.version("vllm"),
    }
    (out / "config.json").write_text(json.dumps(meta, indent=2))

    url = f"http://127.0.0.1:{a.port}"
    writer = None
    with open(out / "prefix_runs.csv", "w", newline="") as f:
        for rep in range(a.repeats):
            order = random.Random(rep + 7).sample(CONFIGS, len(CONFIGS))
            for cfg in order:
                label = cfg["label"]
                print(f"repeat {rep} {label}: starting server", flush=True)
                log_path = out / f"server_{label}_r{rep}.log"
                with open(log_path, "w") as log:
                    proc = start_server(a, cfg, log)
                    if proc is None:
                        print(
                            f"  SKIP {label}: server failed to start (see {log_path})",
                            flush=True,
                        )
                        continue
                    try:
                        for name, reqs in work.items():
                            res, dur, before, after, samples = asyncio.run(
                                run(url, a.model, reqs, a.concurrency)
                            )
                            ok = [r for r in res if "error" not in r]
                            bad = [r for r in res if "error" in r]
                            col = lambda k: np.array([r[k] for r in ok])
                            hits = after.get(
                                "prefix_cache_hits_total", 0.0
                            ) - before.get("prefix_cache_hits_total", 0.0)
                            queries = after.get(
                                "prefix_cache_queries_total", 0.0
                            ) - before.get("prefix_cache_queries_total", 0.0)
                            hit_rate = hits / queries if queries > 0 else 0.0
                            row = {
                                "config": label,
                                "block": cfg["block"],
                                "pmu": cfg["pmu"] or cfg["block"],
                                "repeat": rep,
                                "workload": name,
                                "prefix_len": int(name.split("_")[1]),
                                "ok": len(ok),
                                "failed": len(bad),
                                "duration_s": dur,
                                "req_per_s": len(ok) / dur,
                                "ttft_p50": float(np.percentile(col("ttft"), 50)),
                                "ttft_p99": float(np.percentile(col("ttft"), 99)),
                                "tpot_p50": float(np.percentile(col("tpot"), 50)),
                                "prefix_hits": hits,
                                "prefix_queries": queries,
                                "hit_rate": hit_rate,
                                "preemptions": after.get(
                                    "num_preemptions_total", 0.0
                                )
                                - before.get("num_preemptions_total", 0.0),
                            }
                            if writer is None:
                                writer = csv.DictWriter(f, row.keys())
                                writer.writeheader()
                            writer.writerow(row)
                            f.flush()
                            print(
                                f"  {name}: {row['req_per_s']:.2f} req/s, "
                                f"hit_rate {hit_rate:.1%}, "
                                f"TTFT p50 {row['ttft_p50']*1000:.1f}ms, "
                                f"{dur:.1f}s",
                                flush=True,
                            )
                    finally:
                        stop(proc)
                time.sleep(a.cooldown)
    print("done:", out, flush=True)


if __name__ == "__main__":
    main()
