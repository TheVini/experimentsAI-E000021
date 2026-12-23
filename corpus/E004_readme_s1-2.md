# E000004 — Learnable per-neuron activation functions vs fixed ReLU/GELU on CIFAR-10

Status: **concluded** · Concluded on: 2026-12-19 · ERS at conclusion: 1.90 · ERS at last commit: 1.90 · Total processing time: 1.7 h (all runs in `logs/runs.jsonl`, including smoke tests and the aborted `rational` trials)

## 1. Intention and hypothesis

Trainable activations (PReLU, learnable-β Swish, rational/Padé units, and many others) are well studied, and the literature often reports small gains
over ReLU with differing tuning effort and a handful of seeds (see References). This experiment asks, under one strict protocol (equal tuning
budget, 10 seeds, pre-registered statistics), whether **per-neuron learnable activations** (PReLU and learnable Swish) beat a **fixed ReLU baseline** in a small CIFAR-10 CNN, and whether a
fixed alternative (GELU) is already as good, i.e. whether the learnable ones add anything beyond choosing a better fixed activation.

- **H1:** the mean CIFAR-10 test accuracy of each of GELU, per-neuron PReLU and per-neuron learnable Swish differs from
  ReLU by at least **0.5 percentage point** (minimum effect of interest, two-sided; smaller than E000001-E000003's 1.0 pp because activation effects are expected to be small).
- **H0 (equivalence version):** a difference beyond ±0.5 pp is rejected only if TOST at α = 0.05 shows the true difference lies within ±0.5 pp; otherwise "inconclusive".
- **Pre-registered on 2026-12-19**, by the git commit whose message starts with `E000004 pre-registration`, before any tuning or final run
  (a 1-epoch smoke test may precede it; logged, counted, accuracy unused).

## 2. Methodology

### 2.1 Data
CIFAR-10 (50 000/10 000), per-channel normalization, reflect-pad-4 crop + horizontal flip. Tuning on a fixed 45 000/5 000 split (permutation seed 12345);
the test set is used only in the final runs.

### 2.2 Models
The same small CNN as E000001-E000003: conv3×3(64) - conv3×3(64)+pool - conv3×3(128)+pool - conv3×3(128)+pool - global average pool - two 256-wide
linear layers (with BN) - linear classifier. **The activation after every BN (4 conv blocks + 2 head layers) is the thing under test:**

| Arm | Activation |
|---|---|
| `relu` (baseline) | ReLU |
| `gelu` | GELU (fixed) |
| `prelu` | per-neuron PReLU: one learnable negative slope per channel/unit, init 0.25 |
| `swish_b` | per-neuron x·σ(βx), one learnable β per channel/unit, init 1 |

Parameter overhead: PReLU/Swish add 1 parameter per neuron (+896 in total, 0.25% of the 363k-parameter network). Compute overhead is
measured and reported as seconds per run. Architecture, schedule, epochs and batch size are identical across arms.

### 2.3 Parameters
AdamW, OneCycle schedule (15% warm-up), batch 256, bf16 autocast, channels-last.
**Weight decay is applied only to parameters with ≥ 2 dimensions (conv kernels, linear weights), identically in all arms; BN parameters, biases and activation parameters are not decayed.**
Tuned (same space for every arm): peak learning rate log-U[3e-4, 1e-2], weight decay log-U[1e-5, 1e-1], head-init multiplier log-U[0.1, 3].
**Equal tuning budget:** 12 random-search trials per arm, trial *i* uses the same sampled values in every arm (sampler seed 20261219), 15 epochs on the 45k/5k split, one seed (1000),
selection by validation accuracy. Final runs: 30 epochs.

### 2.4 Metrics
**Primary (one):** CIFAR-10 test accuracy (%) after the last epoch. **Secondary:** seconds per run, divergence count, tuning spread, and (exploratory) the learned activation parameters.

### 2.5 Procedure
Tune 4 arms (48 trials) → run each arm's best configuration with 10 seeds (0-9) on the full training set, test once at the end → `scripts/analyze.py`.
Diverged runs are scored at chance (10%) and counted; no run is discarded; all runs are in `logs/runs.jsonl`.

### 2.6 Statistics
Per arm: mean ± std and 95% t-interval. Each other arm vs `relu`: Welch two-sample t-test (two-sided), difference with 95% CI, Cohen's d (pooled SD). **Confirmatory family = 3 comparisons**
(`gelu`, `prelu`, `swish_b` vs `relu`), Holm-corrected at α = 0.05; TOST with margin ±0.5 pp for each (the analysis script's default margin of 1.0 pp is overridden to 0.5 pp for this experiment).
Fixed interpretation: Holm-significant and |Δ| ≥ 0.5 pp → difference; TOST significant → equivalent; neither → inconclusive. Everything else is exploratory.

### 2.7 Reproduce
```bash
cd experiments/E000004-learnable-activations
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.8 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0 (see `uv.lock`). Not bit-deterministic.

### 2.9 Deviation from the pre-registration (recorded before any final run)
The pre-registered fifth arm, `rational` (per-neuron rational activation P₅/(1+|Q₄|), numerator initialised to a polynomial fit of ReLU, denominator 0), was **dropped on 2026-12-19
after 3 of its 12 tuning trials**: each 15-epoch trial took 382 s against 30-45 s for the other arms (an unfused elementwise implementation; the remaining 9 trials and 10 final runs would have
needed ≈ 3 more hours), and all three trials ended at chance level on validation (9.66%), consistent with the unbounded polynomial initialisation being unstable. The three aborted trial files are kept in
`results/aborted_rational/` and their time is counted in `logs/runs.jsonl`. The confirmatory family is therefore **3 comparisons** (`gelu`, `prelu`, `swish_b` vs `relu`), and no claim is made about rational/Padé activations.
All other design choices are unchanged; the 4 remaining arms had 12 tuning trials each before the final stage started.

