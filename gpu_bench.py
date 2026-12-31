#!/usr/bin/env python3
"""Benchmark vLLM at several KV block sizes with a fixed KV-cache pool.

  python gpu_bench.py --smoke    # quick end-to-end check first
  python gpu_bench.py            # full sweep

Stop any running vLLM server first. Results go to results/<timestamp>/.
"""
import argparse, asyncio, csv, json, os, pathlib, random, signal, subprocess, time
import urllib.request
from importlib import metadata

import aiohttp
import numpy as np

AZURE = ("https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/"
         "data/AzureLLMInferenceTrace_conv.csv")
ALPACA = ("https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/"
          "alpaca_data.json")
MAX_LEN = 2048


def fetch(url):
    path = pathlib.Path("data") / url.rsplit("/", 1)[1]
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return path


def fits(pairs):
    return [(p, g) for p, g in pairs if p >= 1 and g >= 1 and p + g < MAX_LEN]


def lengths(model):
    """(prompt_tokens, output_tokens) pools for short and long requests."""
    with open(fetch(AZURE), newline="") as f:
        raw = [(int(r["ContextTokens"]), int(r["GeneratedTokens"]))
               for r in csv.DictReader(f)]
    long = fits(raw)
    print(f"Azure conv: {len(long)}/{len(raw)} requests fit in {MAX_LEN} tokens")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    n = lambda s: len(tok.encode(s, add_special_tokens=False))
    rows = json.loads(fetch(ALPACA).read_text())
    short = fits([(n((r["instruction"] + "\n" + r["input"]).strip()),
                   n(r["output"])) for r in rows])
    return short, long


def build(short, long, counts, seed=0):
    """The same requests are replayed for every block size and repeat."""
    rng = random.Random(seed)
    work = {"short": rng.sample(short, counts["short"]),
            "long": rng.sample(long, counts["long"])}
    half = counts["mixed"] // 2
    work["mixed"] = rng.sample(short, half) + rng.sample(long, half)
    rng.shuffle(work["mixed"])
    # Random token ids give exact prompt lengths; prefix caching is off.
    return {k: [([rng.randrange(100, 30000) for _ in range(p)], g)
                for p, g in v] for k, v in work.items()}


async def one(session, url, model, prompt, out):
    body = {"model": model, "prompt": prompt, "max_tokens": out,
            "temperature": 0, "ignore_eos": True, "stream": True,
            "stream_options": {"include_usage": True}}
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
        return {"prompt": usage["prompt_tokens"], "output": n,
                "ttft": first - start, "tpot": (end - first) / max(n - 1, 1)}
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
                for key in ("num_preemptions_total", "kv_cache_usage_perc",
                            "num_requests_running"):
                    if line.startswith("vllm:" + key):
                        out[key] = out.get(key, 0.0) + float(line.rsplit(" ", 1)[1])
            return out
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as e:
            last_err = e
            await asyncio.sleep(0.25 * (attempt + 1))
    raise last_err


async def run(url, model, requests, concurrency):
    timeout = aiohttp.ClientTimeout(total=None)
    # Keep-alive shorter than uvicorn's 5s default prevents stale-socket
    # ServerDisconnectedError under high concurrency.
    conn = aiohttp.TCPConnector(limit=0, keepalive_timeout=2)
    async with aiohttp.ClientSession(timeout=timeout, connector=conn) as s:
        gate = asyncio.Semaphore(concurrency)

        async def limited(p, g):
            async with gate:
                return await one(s, url, model, p, g)

        await asyncio.gather(*(limited(p, g) for p, g in requests[:64]))  # warm-up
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
        t0 = time.perf_counter()
        res = await asyncio.gather(*(limited(p, g) for p, g in requests))
        duration = time.perf_counter() - t0
        done.set()
        await poller
        after = await metrics(s, url)
    return res, duration, before, after, samples


def summarise(res, duration, before, after, samples):
    ok = [r for r in res if "error" not in r]
    bad = [r for r in res if "error" in r]
    if bad:
        print(f"  WARNING: {len(bad)} failed, first: {bad[0]['error']}")
    if not ok:
        raise SystemExit("every request failed")
    col = lambda k: np.array([r[k] for r in ok])
    usage = [m.get("kv_cache_usage_perc", 0) for m in samples] or [0]
    running = [m.get("num_requests_running", 0) for m in samples] or [0]
    return {
        "ok": len(ok), "failed": len(bad), "duration_s": duration,
        "req_per_s": len(ok) / duration,
        "output_tok_per_s": col("output").sum() / duration,
        "mean_prompt": col("prompt").mean(), "mean_output": col("output").mean(),
        "ttft_p50": np.percentile(col("ttft"), 50),
        "ttft_p99": np.percentile(col("ttft"), 99),
        "tpot_p50": np.percentile(col("tpot"), 50),
        "tpot_p99": np.percentile(col("tpot"), 99),
        "preemptions": after.get("num_preemptions_total", 0)
        - before.get("num_preemptions_total", 0),
        "kv_usage_mean": float(np.mean(usage)), "kv_usage_max": max(usage),
        "running_mean": float(np.mean(running))}


def start_server(a, block, log):
    cmd = [a.vllm_bin, "serve", a.model, "--port", str(a.port),
           "--block-size", str(block), "--max-model-len", str(MAX_LEN),
           "--dtype", "float16", "--attention-backend", "FLASH_ATTN",
           "--kv-cache-memory-bytes", str(a.kv_bytes),
           "--max-num-seqs", "1024", "--no-enable-prefix-caching"]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    deadline = time.time() + 900
    while time.time() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"server exited, read {log.name}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2)
            return proc
        except OSError:
            time.sleep(3)
    stop(proc)
    raise SystemExit(f"server not ready in 15 min, read {log.name}")


def stop(proc):
    for sig in (signal.SIGINT, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
            proc.wait(timeout=60)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    ap.add_argument("--blocks", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--kv-bytes", type=int, default=512 * 1024**2)
    ap.add_argument("--concurrency", type=int, default=512)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--vllm-bin", default="vllm")
    ap.add_argument("--cooldown", type=int, default=30)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", type=pathlib.Path, default=None,
                    help="Resume an interrupted results directory")
    a = ap.parse_args()
    counts = {"short": 3000, "long": 300, "mixed": 1000}
    if a.smoke:
        a.repeats, a.blocks = 1, [16]
        counts = {"short": 100, "long": 20, "mixed": 40}
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2)
        raise SystemExit(f"a server is already on port {a.port}; stop it first")
    except OSError:
        pass

    if a.resume is not None:
        out = a.resume
        out.mkdir(parents=True, exist_ok=True)
    else:
        out = pathlib.Path("results") / time.strftime("%Y%m%d-%H%M%S")
        out.mkdir(parents=True)

    completed = set()
    existing_fields = None
    runs_csv = out / "runs.csv"
    if runs_csv.exists() and runs_csv.stat().st_size > 0:
        with open(runs_csv, newline="") as f:
            reader = csv.DictReader(f)
            existing_fields = reader.fieldnames
            for row in reader:
                if int(row.get("failed", "1")) == 0:
                    completed.add((int(row["block"]), int(row["repeat"]),
                                   row["workload"]))
        print(f"Resuming {out}: {len(completed)} completed rows found",
              flush=True)

    work = build(*lengths(a.model), counts)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version",
                          "--format=csv,noheader"], capture_output=True,
                         text=True).stdout.strip()
    meta = {**{k: (str(v) if isinstance(v, pathlib.Path) else v)
               for k, v in vars(a).items() if k != "resume"},
            "counts": counts, "gpu": gpu,
            "vllm": metadata.version("vllm")}
    if not (out / "config.json").exists():
        (out / "config.json").write_text(json.dumps(meta, indent=2))
    url = f"http://127.0.0.1:{a.port}"
    mode = "a" if existing_fields else "w"
    writer = None
    with open(runs_csv, mode, newline="") as table:
        if existing_fields:
            writer = csv.DictWriter(table, existing_fields)
        for rep in range(a.repeats):
            order = random.Random(rep).sample(a.blocks, len(a.blocks))
            for block in order:  # shuffled so heat does not favour one size
                pending = [(name, reqs) for name, reqs in work.items()
                           if (block, rep, name) not in completed]
                if not pending:
                    print(f"repeat {rep} block {block}: already complete, skipping",
                          flush=True)
                    continue
                print(f"repeat {rep} block {block}: starting server", flush=True)
                with open(out / f"server_b{block}_r{rep}.log", "w") as log:
                    proc = start_server(a, block, log)
                    try:
                        for name, reqs in pending:
                            res, *rest = asyncio.run(
                                run(url, a.model, reqs, a.concurrency))
                            row = {"block": block, "repeat": rep,
                                   "workload": name, **summarise(res, *rest)}
                            if writer is None:
                                writer = csv.DictWriter(table, row.keys())
                                writer.writeheader()
                            writer.writerow(row)
                            table.flush()
                            path = out / f"req_b{block}_r{rep}_{name}.json"
                            path.write_text(json.dumps(res))
                            print(f"  {name}: {row['req_per_s']:.2f} req/s, "
                                  f"KV max {row['kv_usage_max']:.0%}, "
                                  f"running {row['running_mean']:.0f}, "
                                  f"preempted {row['preemptions']:.0f}, "
                                  f"{row['duration_s']:.0f}s", flush=True)
                    finally:
                        stop(proc)
                time.sleep(a.cooldown)
    print("done:", out, flush=True)


if __name__ == "__main__":
    main()
