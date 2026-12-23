# E000005 — Muon vs AdamW vs Lion on a small character-level transformer (Tiny Shakespeare)

Status: **concluded** · Concluded on: 2026-12-19 · ERS at conclusion: 2.43 · ERS at last commit: 2.43 · Total processing time: 0.5 h (all runs in `logs/runs.jsonl`, smoke tests included)

## 1. Intention and hypothesis

Muon (orthogonalized momentum for matrix parameters) and Lion (sign of interpolated momentum) are proposed as faster or better optimizers than AdamW. Independent
large-scale benchmarks report that speedups over a well-tuned AdamW are small and that unequal tuning explains many claimed gains (see References). This experiment
runs a **small-scale, fully tuned, 10-seed comparison** on a 0.84M-parameter character-level GPT at **equal step count** and **equal tuning budget**.

- **H1:** the mean test loss (nats per character) of Muon, and of Lion, differs from AdamW's by at least **0.02 nats** (two-sided; ≈ 1.3% of the expected loss of ≈ 1.5).
- **H0 (equivalence version):** a difference beyond ±0.02 nats is rejected only if TOST at α = 0.05 shows the true difference lies within ±0.02 nats; otherwise "inconclusive".
- **Ablation A1:** `muon_ns1` (1 Newton-Schulz step instead of 5) is in the same confirmatory family (3 comparisons vs AdamW).
- **Pre-registered on 2026-12-19**, by the git commit whose message starts with `E000005 pre-registration`, before any tuning or final run (a 100-step smoke test per arm may precede it; logged, counted, loss unused).

## 2. Methodology

### 2.1 Data
Tiny Shakespeare (Karpathy, char-rnn), 1 115 394 characters, character vocabulary (65), downloaded on first use by `src/data.py` from
`raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt` (about 1.1 MB). Contiguous split 90% train / 5% validation / 5% test.
Validation is used only for tuning, the test split only in final runs. Loss is cross-entropy in nats/character over non-overlapping windows of 128 characters covering the split.

### 2.2 Model
GPT, pre-LayerNorm: 4 layers, d = 128, 4 heads, context 128, GELU MLP (4×), dropout 0.1, learned positional embeddings, untied embedding and output head, no biases in linear layers, ≈ 0.84M parameters, normal(0, 0.02) init.
Identical for all arms; only the optimizer differs.

### 2.3 Optimizers (arms)
| Arm | Matrix weights of the 4 blocks (16 matrices) | Embeddings, positional embeddings, LayerNorm, output head |
|---|---|---|
| `adamw` (baseline) | AdamW (β₁ = 0.9, β₂ tuned), decoupled weight decay tuned | AdamW, no weight decay, same lr |
| `lion` | Lion (β₁ = 0.9, β₂ tuned), decoupled weight decay tuned | Lion, no weight decay, same lr |
| `muon` | Muon: Nesterov momentum 0.95, 5 Newton-Schulz steps (quintic, coefficients 3.4445 / −4.7750 / 2.0315), update scaled by max(1, rows/cols)^½, decoupled weight decay tuned | AdamW (β = (0.9, 0.95)), no decay, separate tuned lr |
| `muon_ns1` (A1) | same with 1 Newton-Schulz step | same |

Schedule for all arms: linear warm-up over 5% of steps, then cosine decay to 10% of the peak learning rate. Batch 64 × 128 characters, bf16 autocast.
**Equal budget:** every arm trains for the same number of steps and gets 12 random-search trials with 3 tuned hyperparameters (AdamW/Lion: lr, weight decay, β₂; Muon: matrix lr, weight decay, auxiliary AdamW lr).
Learning-rate ranges are centred (log scale) on each optimizer's usual value, a factor 10 either side (`configs/search_space.yaml`). Trial *i* uses the same quantile draws in every arm. Tuning: 750 steps, one seed (1000), selection by validation loss; final runs: 1 500 steps.
**What is not matched:** wall-clock time. Muon's orthogonalization costs extra per step; seconds per run are reported for every arm as a secondary result.

### 2.4 Metrics
**Primary (one):** test loss in nats/character after the last step (no early stopping, no checkpoint selection). **Secondary:** seconds per run, divergence count, tuning spread, validation loss at the end of tuning.

### 2.5 Procedure
Tune 4 arms (48 trials) → 10 final seeds (0-9) per arm with the best configuration → `scripts/analyze.py`. Diverged runs (non-finite loss) are scored at 10 nats and counted; no run is discarded; all runs are in `logs/runs.jsonl`.

### 2.6 Statistics
Per arm: mean ± std over seeds, 95% t-interval. Each other arm vs `adamw`: Welch two-sample t-test (two-sided), difference with 95% CI, Cohen's d (pooled SD). **Confirmatory family = 3 comparisons** (`lion`, `muon`, `muon_ns1` vs `adamw`), Holm-corrected at α = 0.05; TOST margin ±0.02 nats for each.
Interpretation fixed in advance: Holm-significant and |Δ| ≥ 0.02 nats → difference; TOST significant → equivalent; neither → inconclusive. Muon vs Lion and anything else are exploratory.

### 2.7 Reproduce
```bash
cd experiments/E000005-muon-adamw-lion
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.8 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0 (see `uv.lock`). Not bit-deterministic.

