# E000003 — KAN with Chebyshev and wavelet bases vs MLP (CIFAR-10 head and function fitting)

Status: **concluded** · Concluded on: 2026-12-19 · ERS at conclusion: 2.58 · ERS at last commit: 2.58 · Total processing time: 1.7 h (all runs in `logs/runs.jsonl`, smoke tests included)

## 1. Intention and hypothesis

Kolmogorov-Arnold Networks (KANs) put learnable univariate functions on edges. Variants with Chebyshev polynomial or wavelet bases
claim advantages over MLPs, mostly in the authors' own papers, while a controlled study with B-spline KANs under matched parameters and
FLOPs found MLPs better on most non-symbolic tasks (see References). This experiment tests the **Chebyshev and wavelet variants under
the same strict protocol** (matched parameter counts, equal tuning budget, 10 seeds, pre-registered statistics) in two domains:
(A) as the 2-layer head of a CIFAR-10 CNN, and (B) on three synthetic function-fitting tasks.

- **H1 (domain A):** mean CIFAR-10 test accuracy of the Chebyshev-KAN head differs from the MLP head by at least **1.0 pp** (two-sided).
  Same statement for the wavelet-KAN head and for the degree-2 Chebyshev ablation (confirmatory family of 3, Holm).
- **H1 (domain B, separate family):** for each of 3 tasks, the geometric-mean test nRMSE of Chebyshev-KAN (and of wavelet-KAN) differs from
  the MLP's by at least **10%** in either direction (6 comparisons, Holm).
- **H0 (equivalence version):** a difference beyond the margin is rejected only if TOST at α = 0.05 shows the true difference lies inside
  the margin (±1.0 pp accuracy; ±10% RMSE ratio); otherwise "inconclusive".
- **Pre-registered on 2026-12-19**, by the git commit whose message starts with `E000003 pre-registration`, before any tuning or final run.
  (A 1-epoch smoke test may precede it; logged, counted, accuracy unused.)

## 2. Methodology

### 2.1 Data
**A.** CIFAR-10, 50 000/10 000, normalization, reflect-pad-4 crop + flip; tuning on a fixed 45k/5k split (permutation seed 12345); test set only in final runs.
**B.** Targets on [-1, 1]^d, 5 000 train / 1 000 validation / 5 000 test points (uniform, fixed seed 777), standardized with train mean/std:
f1(x) = exp(sin(πx₁) + x₂²) (d = 2); f2(x) = exp(½[sin(π(x₁²+x₂²)) + sin(π(x₃²+x₄²))]) (d = 4); f3(x) = sin(6πx₁)cos(4πx₂) + 0.3x₁ (d = 2, oscillatory).
f1 and f2 are the standard KAN benchmark functions; f3 is added as a non-smooth-for-low-degree case.

### 2.2 Models
**A.** Same conv trunk for all arms (conv 64-64-128-128, BN/ReLU, pooling, GAP → 128 features). Head = two layers + linear classifier.

| Arm | Head layers | Head parameters (approx., incl. BN) |
|---|---|---|
| `mlp` (baseline) | Linear(256) → BN → ReLU, twice | 99.8k |
| `cheby` | BN(no affine) → tanh → Chebyshev T₀..T₄ → learnable coefficients, width 92, then BN | ~101.6k |
| `cheby_d2` (ablation A1) | same with degree 2, width 128 | ~98.8k |
| `wav` | BN(no affine) → Mexican-hat wavelet with learnable weight, scale and translation per edge, width 128, then BN | ~98.8k |

**Matching:** parameters and, to first order, multiply-accumulate operations (each KAN edge costs about as many MACs as it has parameters;
basis evaluation is not counted and is reported as measured seconds per run). Same schedule, epochs and batch size in all arms.
**B.** Two hidden layers + linear output, no BN: `mlp` width 64 (SiLU), `cheby` degree 4 width 28, `wav` width 38; all ≈ 4.2-4.8k parameters (reported exactly).

### 2.3 Parameters
**A.** AdamW, OneCycle (15% warm-up), batch 256, bf16, channels-last; 12 random-search trials per arm, identical sampled values across arms
(sampler seed 20261219): lr log-U[3e-4, 1e-2], weight decay log-U[1e-5, 1e-1], head-init multiplier log-U[0.1, 3]; 15 epochs, 45k/5k, seed 1000;
final 30 epochs. **B.** Full-batch AdamW, cosine schedule, 1 500 steps; 12 trials per (task, arm) from lr log-U[1e-3, 3e-2], wd log-U[1e-6, 1e-2],
init multiplier log-U[0.1, 3] (identical across arms), selected by validation nRMSE; 10 seeds in the final stage.

### 2.4 Metrics
**Primary A:** CIFAR-10 test accuracy (%) after the last epoch. **Primary B:** test nRMSE (RMSE of the standardized target) after the last step, analysed as log(nRMSE).
Secondary: seconds per run, divergence count, tuning spread.

### 2.5 Procedure
Tune all arms → 10 final seeds per arm (and per task) → `scripts/analyze.py`. Diverged runs are scored at chance (A) or nRMSE 10 (B), and counted; no run is discarded; all runs are in `logs/runs.jsonl`.

### 2.6 Statistics
Per arm: mean ± std, 95% t-interval. Welch two-sample t-tests vs `mlp`, Cohen's d (pooled SD), Holm correction within each family (A: 3 comparisons;
B: 6 comparisons), TOST (A: ±1.0 pp; B: ±ln 1.10 on log nRMSE). Rule: Holm-significant and beyond margin → difference; TOST significant → equivalent; else inconclusive.

### 2.7 Reproduce
```bash
cd experiments/E000003-kan-bases
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.8 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0 (see `uv.lock`). Not bit-deterministic.

