# E000015 — Muon vs AdamW at equal wall-clock with gradient clipping (small transformer, Tiny Shakespeare)

Status: **concluded** · Concluded on: 2026-12-20 · ERS at conclusion: 2.43 · ERS at last commit: 2.43 · Total processing time: 00:30:05 (all runs in `logs/runs.jsonl`, smoke tests included)

Follow-up of E000005, where Muon beat a tuned AdamW by 0.094 nats/char at equal steps but each Muon run took 2.8× longer. `derived_from`: E000005.

## 1. Intention and hypothesis

At equal steps Muon needs 2.8× the wall-clock of AdamW in our eager implementation. A fair practical comparison gives AdamW the same wall-clock: about 2.8× more steps. Independent work reports mixed results at equal time on language models [1], and gradient clipping, which interacts with both optimizers, was not studied in the sources we found. This experiment repeats E000005's comparison with global-norm gradient clipping in all arms and adds an AdamW arm with Muon's wall-clock.

- **H1 (confirmatory family of 2, Holm):** the mean test loss (nats/char) of Muon differs from (i) AdamW at equal wall-clock (4 200 steps; primary) and (ii) AdamW at equal steps (1 500 steps) by at least **0.02 nats** (two-sided).
- **H0 (equivalence version):** a difference beyond the margin is rejected only if TOST at α = 0.05 (margin ±0.02 nats) shows the true difference lies inside it; otherwise "inconclusive".
- **Pre-registered on 2026-12-20**, by the git commit whose message starts with `E000015 pre-registration`, before any tuning or final run (a 100-step smoke test per arm preceded it; logged, counted, loss unused except to check the speed ratio: Muon 3.36 s vs AdamW 1.22 s for 100 steps, 2.75×).

## 2. Methodology

### 2.1 Data
Tiny Shakespeare (Karpathy, char-rnn), 1 115 394 characters, vocabulary 65, downloaded on first use (about 1.1 MB). Contiguous split 90/5/5% train/validation/test. Validation only for tuning, the test split only in final runs. Loss = cross-entropy in nats/character over non-overlapping 128-character windows.

### 2.2 Model
GPT of E000005 (4 layers, d = 128, 4 heads, context 128, pre-LayerNorm, GELU MLP, dropout 0.1, learned positions, untied head, about 0.84M parameters), batch 64 × 128 characters, bf16 autocast, linear warm-up over 5% of steps then cosine to 10% of peak.

### 2.3 Arms
| Arm | Optimizer | Steps (tune / final) |
|---|---|---|
| `adamw` | AdamW (decoupled weight decay on the 16 block matrices), β₂ tuned | 750 / 1 500 |
| `muon` | Muon (5 Newton-Schulz steps, Nesterov 0.95, update scaled by max(1, rows/cols)^½) on the 16 block matrices; AdamW (β = 0.9, 0.95, no decay) with `aux_lr` on embeddings, LayerNorm and head | 750 / 1 500 |
| `adamw_wc` | as `adamw`, with 2.8× the steps so that its wall-clock matches Muon's (E000005: 2.8×; smoke test here: 2.75×) | 2 100 / 4 200 |

All arms clip the global gradient norm to 1.0 before each step. Seconds per run are measured and reported; the realized wall-clock ratio is reported with the results (the step ratio 2.8 is fixed here and not adjusted after seeing results).

### 2.4 Tuning (equal budget)
12 random-search trials per arm; shared sampler seed 20261219 (trial *i* has the same quantile draws in every arm). `adamw`, `adamw_wc`: lr log-U[1e-4, 1e-2], weight decay log-U[1e-3, 0.3], β₂ U[0.9, 0.999]. `muon`: lr log-U[2e-3, 0.2], weight decay log-U[1e-3, 0.3], aux_lr log-U[1e-3, 1e-2]. One seed (1000), selection by validation loss. **Known asymmetry:** the tuning proxy for `adamw_wc` uses 2 100 steps (about equal tuning wall-clock to Muon's 750), and the three arms have different hyperparameter sets (as in E000005).
Final runs: seeds 0-9, best configuration per arm, test loss after the last step.

### 2.5 Metrics
**Primary (one):** test loss (nats/char) after the last step. **Secondary:** seconds per run, divergences, tuning spread.

### 2.6 Statistics
Per arm: mean ± std, 95% t-interval. Confirmatory (Muon minus baseline): Welch two-sided, 95% CI, Cohen's d (pooled SD), Holm over 2, TOST margin ±0.02 nats. Diverged runs are scored at 10 nats and counted; no run is discarded; every run is in `logs/runs.jsonl`. Rule fixed in advance: Holm-significant and |Δ| ≥ 0.02 → difference; TOST significant → equivalent; neither → inconclusive.

### 2.7 Reproduce
```bash
cd experiments/E000015-muon-equal-wallclock
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.8 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0 (see `uv.lock`). Not bit-deterministic.

