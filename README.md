# Evaluating the Impact of Dynamic KV-Cache Block Sizing on Memory Fragmentation and Resource Efficiency in Cloud LLM Serving

Reproducible artifact, raw GPU measurement logs, calibrated discrete-event simulator, plotting scripts, and IEEE Transactions LaTeX manuscript for our study of KV-cache block sizing in paged LLM serving (vLLM).

## Repository Layout

| File / Directory | Purpose |
|---|---|
| `src/fragmentation_check.py` | Computes exact internal fragmentation waste vs. closed-form analytical model on Azure 2023 Conversation, Azure 2023 Code, and Stanford Alpaca traces (Table IV). |
| `src/workload.py` | Deterministic trace loader, tokenizer caching (Mistral Tekken & TinyLlama), and dataset statistics generator (Table II). |
| `src/gpu_bench.py` | Controlled RTX 4050 GPU benchmark sweeping vLLM 0.36.0 across `block_size` $\in \{16, 32, 64\}$ with a fixed 512 MiB KV-cache pool, pinned FlashAttention backend, shuffled repeat order, and `--resume` support (Table V, Fig. 3). |
| `src/prefix_bench.py` | Controlled GPU prefix-caching benchmark testing shared system prompts ($L_{\text{sys}} \in \{40, 80, 160\}$ tokens) across `B=16`, `B=32`, `B=64`, and `B=64 --prefix-match-unit 16` (Fig. 4). |
| `src/simulator.py` | Discrete-event paged KV-cache simulator with LIFO recomputation preemption, calibrated step timing, analytical selector $B^*(\bar{L}, \varepsilon)$, online sliding-window controller (blue-green vs.\ in-place drain), and controlled 2-replica length-aware router (Table VI, Fig. 5). |
| `src/calibrate.py` | Weighted NNLS calibration and leave-one-out cross-validation (LOOCV) of `src/simulator.py` against measured GPU wall-clock runs in `results/*/runs.csv`. |
| `src/plots.py` | Generates all 6 publication-quality vector PDF figures in `figures/`. |
| `src/summarize_tables.py` | Prints exact LaTeX-ready summary statistics from all CSV/JSON artifacts. |
| `paper/` (`main.tex`, `refs.bib`, `main.pdf`) | Complete 9-page two-column IEEEtran manuscript, 40 Crossref-verified references with printed DOIs (`biblatex` IEEE style), and compiled PDF. |
| `results/` | Raw GPU measurement logs (`runs.csv`, `prefix_runs.csv`, `config.json`, per-request JSON latencies, vLLM server logs, and calibrated simulator outputs). |

## Environment Setup

Tested on Linux (EndeavourOS / Arch) with Python 3.14, CUDA 13.3, NVIDIA GeForce RTX 4050 Laptop GPU (6 GB), and `vllm==0.36.0`:

```bash
pip install vllm==0.36.0 numpy scipy aiohttp mistral-common transformers matplotlib
```

## One-Command Reproduction

```bash
# 1. Trace fragmentation analysis (Table IV)
python3 src/fragmentation_check.py

# 2. Trace & sample workload statistics (Table II)
python3 src/workload.py

# 3. Main GPU benchmark sweep (3 repeats x 3 block sizes x 3 workloads = 27 runs; Table V & Fig. 3)
python3 src/gpu_bench.py
# Or resume an interrupted sweep:
python3 src/gpu_bench.py --resume results/<timestamp>

# 4. Prefix-caching & sub-block matching GPU benchmark (Fig. 4)
python3 src/prefix_bench.py

# 5. Calibrate discrete-event simulator & evaluate policies (Table VI & Fig. 5)
python3 src/calibrate.py --runs-csv results/20261230-223631/runs.csv

# 6. Generate all 6 vector PDF figures (Figs. 1-6)
python3 src/plots.py

# 7. Print verified table values
python3 src/summarize_tables.py
```

## Compiling the Manuscript

```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
