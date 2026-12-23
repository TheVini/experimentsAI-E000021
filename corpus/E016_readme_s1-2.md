# E000016 — Fixed scaled residual without normalization vs LayerNorm over 10 000 training steps

Status: **concluded** · Concluded on: 2026-12-21 · ERS at conclusion: 2.43 · ERS at last commit: 2.43 · Total processing time: 01:14:57 (all runs in `logs/runs.jsonl`, smoke tests included)

Follow-up of E000008, where at 1 500 steps the normalization-free transformer with a fixed residual scale 1/√(2·layers) was inconclusive against LayerNorm (+0.004 nats/char, TOST p = 0.17). `derived_from`: E000008.

## 1. Intention and hypothesis

Normalization-free variants may behave differently when training is long enough for residual-stream growth and slow instabilities to matter, which is the setting where recent work argues that efficient normalization replacements stay fragile [1]. E000008 tested only 1 500 steps, and its scaled-residual arm was inconclusive. This experiment repeats the comparison at 10 000 steps (6.7× longer) with a tuning proxy of 3 000 steps.

- **H1 (confirmatory family of 2, Holm):** the mean test loss (nats/char) of the scaled-residual network differs from the LayerNorm network at 10 000 steps by at least **0.02 nats** (two-sided); same statement for the ReZero ablation.
- **H0 (equivalence version):** a difference beyond the margin is rejected only if TOST at α = 0.05 (margin ±0.02 nats) shows the true difference lies inside it; otherwise "inconclusive".
- **Exploratory (not corrected):** comparison with E000008's 1 500-step differences (scaled residual +0.004, ReZero +0.112 nats/char), as a descriptive check on whether the gap changes with training length (different experiment, different tuning proxy).
- **Pre-registered on 2026-12-21**, by the git commit whose message starts with `E000016 pre-registration`, before any tuning or final run (a 100-step smoke test per arm may follow it; logged, counted, loss unused).

## 2. Methodology

### 2.1 Data
Tiny Shakespeare (Karpathy, char-rnn), 1 115 394 characters, vocabulary 65, downloaded on first use (about 1.1 MB). Contiguous split 90/5/5% train/validation/test. Validation only for tuning, the test split only in final runs. Loss = cross-entropy in nats/character over non-overlapping 128-character windows covering the split.

### 2.2 Model and arms
GPT of E000005/E000008: 4 layers, d = 128, 4 heads, context 128, GELU MLP (4×), dropout 0.1, learned positional embeddings, untied head, no biases in linear layers, normal(0, 0.02) init, about 0.84M parameters; batch 64 × 128 characters, bf16 autocast, AdamW with decoupled weight decay on the 16 hidden matrices, linear warm-up over 5% of steps then cosine to 10% of peak.

| Arm | Normalization and residual treatment |
|---|---|
| `ln` (baseline) | pre-LayerNorm (before attention, before MLP, and final) |
| `scaled_res` (treatment) | no normalization at all; each residual branch multiplied by the fixed constant 1/√(2·layers) |
| `rezero` (A1) | no normalization; each residual branch multiplied by a learnable scalar initialised to 0 |

### 2.3 Tuning (equal budget)
12 random-search trials per arm, trial *i* identical across arms (sampler seed 20261219): lr log-U[1e-4, 1e-2], weight decay log-U[1e-3, 0.3], β₂ U[0.9, 0.999]; **3 000 steps**, one seed (1000), selection by validation loss. Final runs: **10 000 steps**, seeds 0-9, best configuration per arm, test loss after the last step. The proxy is 30% of the final length: configurations that look best at 3 000 steps may not be best at 10 000 (a known limitation; the same for all arms).

### 2.4 Metrics
**Primary (one):** test loss (nats/char) after the last step. **Secondary:** seconds per run, divergences, tuning spread.

### 2.5 Statistics
Per arm: mean ± std, 95% t-interval. Confirmatory (treatment minus `ln`): Welch two-sided, 95% CI, Cohen's d (pooled SD), Holm over 2, TOST margin ±0.02 nats. Diverged runs are scored at 10 nats and counted; no run is discarded; every run is in `logs/runs.jsonl`. Rule fixed in advance: Holm-significant and |Δ| ≥ 0.02 → difference; TOST significant → equivalent; neither → inconclusive.

### 2.6 Reproduce
```bash
cd experiments/E000016-scaled-residual-long
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.7 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0 (see `uv.lock`). Not bit-deterministic.

