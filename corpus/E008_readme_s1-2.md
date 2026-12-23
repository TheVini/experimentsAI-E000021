# E000008 — Normalization-free alternatives vs LayerNorm in a small transformer (Tiny Shakespeare)

Status: **concluded** · Concluded on: 2026-12-20 · ERS at conclusion: 2.33 · ERS at last commit: 2.33 · Total processing time: 00:23:56 (all runs in `logs/runs.jsonl`, smoke tests and the exploratory DyT runs included)

## 1. Intention and hypothesis

Dynamic Tanh (DyT) was proposed as a drop-in replacement for LayerNorm that matches or exceeds normalized Transformers, with little tuning, mostly in vision and large language models; later work argues the benefit is regime-dependent and that evidence at small scale is thin (see References).
This experiment compares three normalization-free alternatives with LayerNorm in a 0.84M-parameter character-level GPT under equal tuning, equal steps and 10 seeds.

- **H1:** the mean test loss (nats per character) of DyT, of ReZero-style gated residuals, and of fixed scaled residuals each differs from LayerNorm's by at least **0.02 nats** (two-sided).
- **H0 (equivalence version):** |difference| ≥ 0.02 nats rejected only if TOST at α = 0.05 (margin ±0.02 nats) shows equivalence; otherwise "inconclusive".
- **Confirmatory family (Holm, 3 comparisons vs `ln`):** `dyt`, `rezero`, `scaled_res`.
- **Pre-registered on 2026-12-20**, by the git commit whose message starts with `E000008 pre-registration`, before any run (a 100-step smoke test per arm may follow it; logged, counted, loss unused).

## 2. Methodology

### 2.1 Data
Tiny Shakespeare (Karpathy, char-rnn), 1 115 394 characters, vocabulary 65, downloaded on first use by `src/data.py` from `raw.githubusercontent.com/karpathy/char-rnn` (about 1.1 MB). Contiguous split 90/5/5% train/validation/test. Validation only for tuning, the test split only in final runs. Loss = cross-entropy in nats/character over non-overlapping 128-character windows covering the split.

### 2.2 Model and arms
Same GPT as E000005: 4 layers, d = 128, 4 heads, context 128, GELU MLP (4×), dropout 0.1, learned positional embeddings, untied output head, no biases in linear layers, normal(0, 0.02) init, about 0.84M parameters. Only the normalization and the residual scaling differ:

| Arm | Normalization (2 per block + final) | Residual branches |
|---|---|---|
| `ln` (baseline) | LayerNorm | added with weight 1 |
| `dyt` | Dynamic Tanh γ·tanh(αx) + β, α learnable scalar init 0.5, γ init 1, β init 0 | added with weight 1 |
| `rezero` | none | multiplied by a learnable scalar initialised at 0 |
| `scaled_res` | none | multiplied by the fixed constant 1/√(2·layers) |

### 2.3 Training and tuning
AdamW for every arm (decoupled weight decay on the 16 block matrices only), batch 64 × 128 characters, bf16 autocast, linear warm-up over 5% of steps then cosine decay to 10% of peak. Same number of steps for every arm. **Equal budget:** 12 random-search trials per arm over the same three hyperparameters: learning rate (log-U[1e-4, 1e-2]), weight decay (log-U[1e-3, 0.3]) and β₂ (U[0.9, 0.999]), trial *i* identical across arms; tuning 750 steps, one seed (1000), selection by validation loss; final runs 1 500 steps, seeds 0-9, best configuration per arm. DyT's α init and any other arm-specific hyperparameter are fixed in advance (not tuned), which is a limitation noted in the results.

### 2.4 Metrics
**Primary (one):** test loss (nats/character) after the last step (no early stopping). **Secondary:** seconds per run, divergences, tuning spread.

### 2.5 Procedure
Tune 4 arms (48 trials) → 10 final seeds per arm → `scripts/analyze.py`. Diverged runs (non-finite loss) are scored at 10 nats and counted; no run is discarded; every run is in `logs/runs.jsonl`.

### 2.6 Statistics
Per arm: mean ± std over seeds, 95% t-interval. Each other arm vs `ln`: Welch two-sample t-test (two-sided), difference with 95% CI, Cohen's d (pooled SD), Holm correction over the 3 comparisons, TOST margin ±0.02 nats. Interpretation fixed in advance: Holm-significant and |Δ| ≥ 0.02 → difference; TOST significant → equivalent; neither → inconclusive.

### 2.7 Reproduce
```bash
cd experiments/E000008-norm-free
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.8 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0 (see `uv.lock`). Not bit-deterministic.

