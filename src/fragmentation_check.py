#!/usr/bin/env python3
"""Step 0: share of allocated KV-cache slots lost to internal fragmentation.

Each request holds ceil(L / B) blocks of B tokens, where L = prompt + output
tokens, so it wastes (-L mod B) slots once it reaches full length.
The "model" column is the closed-form estimate (B-1)/2 / (mean_L + (B-1)/2).

Run:  pip install numpy mistral-common && python fragmentation_check.py
Data is downloaded into ./data on first run.
"""
import csv
import hashlib
import json
import pathlib
import urllib.request

import numpy as np

AZURE = ("https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/"
         "data/AzureLLMInferenceTrace_{}.csv")
ALPACA = ("https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/"
          "alpaca_data.json")
BLOCK_SIZES = [8, 16, 32, 64, 128]
DATA = pathlib.Path("data")


def fetch(url):
    DATA.mkdir(exist_ok=True)
    path = DATA / url.rsplit("/", 1)[1]
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    print(f"[data] {path.name} sha256={digest}")
    return path


def azure(kind):
    with open(fetch(AZURE.format(kind)), newline="") as f:
        rows = list(csv.DictReader(f))
    return np.array([int(r["ContextTokens"]) + int(r["GeneratedTokens"])
                     for r in rows])


def alpaca():
    # Real tokenizer (Mistral Tekken). Counts differ slightly with other models.
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    tok = MistralTokenizer.v3(is_tekken=True).instruct_tokenizer.tokenizer

    def n(text):
        return len(tok.encode(text, bos=False, eos=False))

    rows = json.loads(fetch(ALPACA).read_text())
    return np.array([n((r["instruction"] + "\n" + r["input"]).strip())
                     + n(r["output"]) for r in rows])


def report(name, length):
    print(f"\n{name}: {len(length)} requests, mean total length "
          f"{length.mean():.0f} tokens (median {np.median(length):.0f})")
    print("  block   wasted   model   max extra requests if waste were 0")
    for b in BLOCK_SIZES:
        waste = (-length) % b
        share = waste.sum() / (length + waste).sum()
        model = (b - 1) / 2 / (length.mean() + (b - 1) / 2)
        extra = waste.sum() / length.sum()
        print(f"  {b:5d}  {share:6.2%}  {model:6.2%}  {extra:6.2%}")


if __name__ == "__main__":
    report("Azure 2023 conversation", azure("conv"))
    report("Azure 2023 code", azure("code"))
    report("Alpaca (short requests)", alpaca())
